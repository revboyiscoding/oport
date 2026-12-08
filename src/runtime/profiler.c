// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Sampling profiler (ORBIS_PROFILE=1): about once a millisecond every thread of the process that ran
 * since its last sample is briefly suspended and its instruction pointer recorded (and, for threads
 * named in ORBIS_PROFILE_STACKS, a few return addresses). At the end of the run the samples are
 * written to profile.txt in the logs folder with module names, offsets and thread names;
 * looked up against the modules' symbols, they give the hottest functions per thread. Nothing
 * allocates while a thread is suspended (it could hold the heap lock). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <tlhelp32.h>
#include <timeapi.h>
#include "runtime.h"
#include "debug_util.h"
#include "common/file_util.h"

/* Threads followed. */
#define MAX_THREADS 256
/* Samples kept (later ones are counted, not stored). */
#define MAX_SAMPLES (4u << 20)
/* Return addresses kept per sample of a stack-sampled thread. */
#define STACK_DEPTH 6
/* Sampling rounds between looks for new threads. */
#define REFRESH_ROUNDS 500

/* Guest flips kept (frame boundaries for per-frame breakdowns). */
#define MAX_FLIPS (1u << 20)

/* One sample: the thread, when (microseconds since the profiler started), its instruction pointer
 * and return addresses after it. */
typedef struct {
    DWORD tid;
    uint32_t t_us;
    uint64_t rip;
    uint64_t stack[STACK_DEPTH];
} Sample;

/* One followed thread: its handle, the CPU cycles it had at the last sample, and whether its stacks
 * are sampled (-1 until decided: it may not be named yet). */
typedef struct {
    DWORD tid;
    HANDLE handle;
    ULONG64 cycles;
    int stacks;
} ProfiledThread;

/* The module of the last address written to profile.txt (samples cluster, so it is reused). */
typedef struct {
    uint64_t base, end;
    char name[MAX_PATH];
} ModuleCache;

static Sample *samples;
static volatile LONG sample_count;
static ProfiledThread threads[MAX_THREADS];
static int thread_count;
/* ORBIS_PROFILE_STACKS: comma-separated thread-name substrings ("all": every thread). */
static const char *stack_threads;
/* ORBIS_PROFILE_ONLY: comma-separated thread-name substrings ("all": every thread). */
static const char *only_threads;
/* ORBIS_PROFILE_DELAY_S: seconds to sleep before sampling. */
static int delay_s;
static volatile int running;
/* Time base for samples and flips. */
static LARGE_INTEGER t0, qpf;
/* When the game submitted each flip (sceGnmSubmitAndFlipCommandBuffers / sceVideoOutSubmitFlip). */
static uint32_t *flip_t;
static volatile LONG flip_count;

static uint32_t now_us(void)
{
    LARGE_INTEGER n;
    QueryPerformanceCounter(&n);
    return (uint32_t)((uint64_t)(n.QuadPart - t0.QuadPart) * 1000000ull / (uint64_t)qpf.QuadPart);
}

void profiler_note_guest_flip(void)
{
    if (!flip_t)
        return;
    LONG i = InterlockedIncrement(&flip_count) - 1;
    if ((DWORD)i < MAX_FLIPS)
        flip_t[i] = now_us();
}
/* The sampler thread itself (never sampled). */
static DWORD self_tid;

/* 1 when the thread's name contains one of the comma-separated `patterns` ("all": any thread);
 * 0 without patterns. */
static int match_thread_name(HANDLE h, const char *patterns)
{
    if (!patterns)
        return 0;
    char name[128];
    debug_thread_name(h, name, sizeof(name));
    if (!strcmp(patterns, "all"))
        return 1;
    char list[256];
    snprintf(list, sizeof(list), "%s", patterns);
    for (char *tok = strtok(list, ","); tok; tok = strtok(NULL, ","))
        if (*tok && strstr(name, tok))
            return 1;
    return 0;
}

/* Follows the process's threads not followed yet (up to MAX_THREADS; with ORBIS_PROFILE_ONLY only
 * matching ones), except the sampler. */
static void refresh_threads(void)
{
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE)
        return;
    THREADENTRY32 te = {.dwSize = sizeof(te)};
    DWORD pid = GetCurrentProcessId();
    for (BOOL ok = Thread32First(snap, &te); ok; ok = Thread32Next(snap, &te)) {
        if (te.th32OwnerProcessID != pid || te.th32ThreadID == self_tid)
            continue;
        int known = 0;
        for (int i = 0; i < thread_count; ++i)
            if (threads[i].tid == te.th32ThreadID) {
                known = 1;
                break;
            }
        if (known || thread_count == MAX_THREADS)
            continue;
        HANDLE h = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT |
                                  THREAD_QUERY_LIMITED_INFORMATION,
                              FALSE, te.th32ThreadID);
        if (!h)
            continue;
        if (only_threads && !match_thread_name(h, only_threads)) {
            CloseHandle(h);
            continue;
        }
        threads[thread_count].tid = te.th32ThreadID;
        threads[thread_count].handle = h;
        threads[thread_count].stacks = -1;
        thread_count++;
    }
    CloseHandle(snap);
}

/* Samples thread `t` when it ran since its last sample (a waiting thread would always show ntdll):
 * suspends it, records its instruction pointer (and return addresses when its stacks are sampled),
 * resumes it. */
static void sample_thread(ProfiledThread *t)
{
    ULONG64 cycles = 0;
    QueryThreadCycleTime(t->handle, &cycles);
    if (t->stacks < 0)
        t->stacks = match_thread_name(t->handle, stack_threads);
    if (cycles == t->cycles) {
        /* Not run since the last sample: for stack-sampled threads an idle sample (rip 0, no
         * suspend), so a per-frame breakdown also counts the time it waited. */
        if (t->stacks) {
            LONG n = InterlockedIncrement(&sample_count) - 1;
            if ((DWORD)n < MAX_SAMPLES) {
                samples[n].tid = t->tid;
                samples[n].t_us = now_us();
                samples[n].rip = 0;
                memset(samples[n].stack, 0, sizeof(samples[n].stack));
            }
        }
        return;
    }
    t->cycles = cycles;
    if (SuspendThread(t->handle) == (DWORD)-1)
        return;
    CONTEXT c = {.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER};
    if (GetThreadContext(t->handle, &c)) {
        LONG n = InterlockedIncrement(&sample_count) - 1;
        if ((DWORD)n < MAX_SAMPLES) {
            samples[n].tid = t->tid;
            samples[n].t_us = now_us();
            samples[n].rip = c.Rip;
            memset(samples[n].stack, 0, sizeof(samples[n].stack));
            if (t->stacks)
                debug_walk_stack(c, samples[n].stack, STACK_DEPTH);
        }
    }
    ResumeThread(t->handle);
}

/* The sampler thread: time-critical, 1 ms timer resolution; after the delay, samples every followed
 * thread about once a millisecond and looks for new threads every REFRESH_ROUNDS rounds. */
static DWORD WINAPI sampler(LPVOID unused)
{
    (void)unused;
    self_tid = GetCurrentThreadId();
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
    timeBeginPeriod(1);
    for (int s = 0; s < delay_s && running; ++s)
        Sleep(1000);
    uint64_t rounds = 0;
    while (running) {
        if (rounds++ % REFRESH_ROUNDS == 0)
            refresh_threads();
        for (int i = 0; i < thread_count; ++i)
            sample_thread(&threads[i]);
        Sleep(1);
    }
    return 0;
}

void profiler_start(void)
{
    const char *on = getenv("ORBIS_PROFILE");
    if (!on || on[0] != '1')
        return;
    stack_threads = getenv("ORBIS_PROFILE_STACKS");
    only_threads = getenv("ORBIS_PROFILE_ONLY");
    const char *delay = getenv("ORBIS_PROFILE_DELAY_S");
    delay_s = delay ? atoi(delay) : 0;
    QueryPerformanceFrequency(&qpf);
    QueryPerformanceCounter(&t0);
    flip_t = malloc(sizeof(uint32_t) * MAX_FLIPS);
    samples = malloc(sizeof(Sample) * MAX_SAMPLES);
    if (!samples)
        return;
    running = 1;
    CloseHandle(CreateThread(NULL, 0, sampler, NULL, 0, NULL));
    if (only_threads)
        printf("Profiler: sampling threads matching '%s' (ORBIS_PROFILE=1, ORBIS_PROFILE_ONLY=%s",
               only_threads, only_threads);
    else
        printf("Profiler: sampling all threads (ORBIS_PROFILE=1");
    if (delay_s > 0)
        printf(", ORBIS_PROFILE_DELAY_S=%d", delay_s);
    printf(")\n");
    fflush(stdout);
}

/* Sets the cache to the module holding `rip`: a guest module ("guest:<file>"), a host module (its
 * file name, size from its PE header) or none ("?", that address only). */
static void cache_module(ModuleCache *m, uint64_t rip)
{
    m->base = m->end = 0;
    strcpy(m->name, "?");
    const char *guest = guest_module_of(rip, &m->base, &m->end);
    if (guest) {
        snprintf(m->name, sizeof(m->name), "guest:%s", guest);
        return;
    }
    char host[MAX_PATH];
    uint64_t base;
    if (debug_host_module(rip, host, sizeof(host), &base)) {
        snprintf(m->name, sizeof(m->name), "%s", host);
        m->base = base;
        const IMAGE_DOS_HEADER *dos = (const IMAGE_DOS_HEADER *)(uintptr_t)base;
        const IMAGE_NT_HEADERS *nt = (const IMAGE_NT_HEADERS *)((const char *)dos + dos->e_lfanew);
        m->end = base + nt->OptionalHeader.SizeOfImage;
        return;
    }
    m->base = rip;
    m->end = rip + 1;
}

/* One profile.txt line: "<tid> <module> 0x<offset> @<us>" and " <<module>+0x<offset>" per return
 * address. */
static void write_sample(FILE *f, const Sample *s, ModuleCache *m)
{
    if (!s->rip) {
        fprintf(f, "%lu idle 0x0 @%u\n", s->tid, s->t_us);
        return;
    }
    if (s->rip < m->base || s->rip >= m->end)
        cache_module(m, s->rip);
    fprintf(f, "%lu %s 0x%llx @%u", s->tid, m->name, (unsigned long long)(s->rip - m->base),
            s->t_us);
    for (int k = 0; k < STACK_DEPTH && s->stack[k]; ++k) {
        char frame[MAX_PATH + 32];
        debug_name_address(s->stack[k], ADDRESS_PROFILE, frame, sizeof(frame));
        fprintf(f, " <%s", frame);
    }
    fputc('\n', f);
}

void profiler_dump(void)
{
    static volatile LONG done;
    if (!samples || InterlockedExchange(&done, 1))
        return;
    running = 0;
    Sleep(5);
    LONG n = sample_count < (LONG)MAX_SAMPLES ? sample_count : (LONG)MAX_SAMPLES;
    const char *logs_dir = orbis_logs_dir();
    orbis_ensure_dir(logs_dir);
    char path[1100];
    snprintf(path, sizeof(path), "%s\\profile.txt", logs_dir);
    FILE *f = fopen(path, "w");
    if (!f) {
        printf("Profiler: cannot write %s\n", path);
        return;
    }
    for (int i = 0; i < thread_count; ++i) {
        char name[128];
        debug_thread_name(threads[i].handle, name, sizeof(name));
        fprintf(f, "T %lu %s\n", threads[i].tid, name[0] ? name : "?");
    }
    /* "F <us>": a guest flip submission (frame boundary). */
    LONG nf = flip_count < (LONG)MAX_FLIPS ? flip_count : (LONG)MAX_FLIPS;
    for (LONG i = 0; flip_t && i < nf; ++i)
        fprintf(f, "F %u\n", flip_t[i]);
    ModuleCache m = {0, 0, "?"};
    for (LONG i = 0; i < n; ++i)
        write_sample(f, &samples[i], &m);
    fclose(f);
    printf("Profiler: %ld samples of %d threads written to %s\n", n, thread_count, path);
}
