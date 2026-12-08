// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Freeze report and its timed relatives, all on one watchdog thread that ticks once a second:
 *  - ORBIS_FREEZE_REPORT_S (default 10, 0 off): orbisport (2026-10-30): when the game has flipped
 *    before and then flips nothing for that many seconds, every thread's stack goes to the log once
 *    ("Freeze: ..." lines, module+offset like profile.txt, symbolized the same way). A hang
 *    (inFamous with precise readbacks froze the whole process at its first readback)
 *    then shows who waits on whom. The report repeats only after flips resume and stop again. Each
 *    thread is suspended only while its stack is walked; nothing is printed or allocated while it is
 *    suspended.
 *  - ORBIS_STATE_REPORT_S=N (orbisport, 2026-11-02, Days Gone): the same report once, N seconds after
 *    start, even while frames keep flipping (a loading screen that animates but never finishes is not
 *    a freeze to the watchdog).
 *  - ORBIS_PEEK (2026-11-13, diagnostic) and ORBIS_POKE_FILL (2026-11-16, experiment): every 5 s. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <tlhelp32.h>
#include "runtime.h"
#include "debug_util.h"
#include "gpu/orbisgpu.h"
#include "hle/libkernel/kthread.h"
#include "loader/patch_engine.h"

/* Return addresses walked per thread. */
#define FREEZE_DEPTH 24
/* Tries to catch a running thread in guest code (each a suspend/resume). */
#define GUEST_TRIES 300
/* Guest code addresses shown from the stack, and how far up the stack they are looked for. */
#define STACK_CODE_SHOWN 12
#define STACK_CODE_BYTES 0x800
/* Qwords shown at rbx. */
#define RBX_QWORDS 6
/* ORBIS_PEEK: regions, and dwords per region (default and most). */
#define MAX_PEEKS           4
#define PEEK_DEFAULT_DWORDS 16
#define PEEK_MAX_DWORDS     64
/* Peek and poke run every this many seconds. */
#define TICK_PERIOD_S 5

/* Bumped by every presented frame (runtime_note_flip). */
static volatile LONG64 flip_heartbeat;
/* Seconds without a flip before the freeze report (ORBIS_FREEZE_REPORT_S). */
static int freeze_seconds;
/* ORBIS_STATE_REPORT_S: seconds after start for the one state report; 0 off. */
static int state_report_seconds;

/* ORBIS_PEEK=<addr>[,<dwords>][;...] (hex address, "eboot+<hex>" relative to the main module, up to 4
 * regions, dwords default 16, at most 64): guest memory printed every 5 s as hex and float, with each
 * row's bytes as ASCII. Read through the backing (pages protected for GPU write tracking are fine);
 * eboot-relative ones directly (the module image is host memory). For values the game reads back
 * from the GPU each frame. */
static uint64_t peek_addrs[MAX_PEEKS];
static unsigned peek_counts[MAX_PEEKS];
static int peek_rels[MAX_PEEKS];
static int peek_n;
/* Nonzero when any peek is configured. */
static uint64_t peek_addr;

/* ORBIS_POKE_FILL=<addr>,<bytes>,<u32 value>[,<start s>] (hex, start in decimal, default 40): guest
 * memory filled with that dword every 5 s from <start s>, with plain stores (write tracking
 * re-uploads textures over it). To test which input gates a shader. */
static uint64_t poke_addr, poke_bytes;
static uint32_t poke_value;
static int poke_start = 40;

void runtime_note_flip(void)
{
    InterlockedIncrement64(&flip_heartbeat);
}

/* Prints an address as module+offset (profile style). */
static void print_address(uint64_t a)
{
    char text[MAX_PATH + 32];
    debug_name_address(a, ADDRESS_PROFILE, text, sizeof(text));
    printf("%s", text);
}

/* "Freeze: thread <tid> "<name>" (<cycles> Mcycles): <rip> < <return> < ..." for one thread,
 * suspended only while its context is read and its stack walked. */
static void print_thread_stack(HANDLE h, DWORD tid)
{
    char name[128];
    debug_thread_name(h, name, sizeof(name));
    ULONG64 cycles = 0;
    QueryThreadCycleTime(h, &cycles);
    uint64_t rip = 0, stack[FREEZE_DEPTH] = {0};
    if (SuspendThread(h) != (DWORD)-1) {
        CONTEXT c = {.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER};
        if (GetThreadContext(h, &c)) {
            rip = c.Rip;
            debug_walk_stack(c, stack, FREEZE_DEPTH);
        }
        ResumeThread(h);
    }
    printf("Freeze: thread %lu \"%s\" (%llu Mcycles): ", tid, name[0] ? name : "?",
           (unsigned long long)(cycles / 1000000));
    print_address(rip);
    for (int k = 0; k < FREEZE_DEPTH && stack[k]; ++k) {
        printf(" < ");
        print_address(stack[k]);
    }
    printf("\n");
}

/* orbisport (2026-10-31): a thread that keeps running (a spin or retry loop) passes through guest
 * code: samples it (up to GUEST_TRIES times) until it is there. 1 and its registers, which are then
 * the guest's own (e.g. the object a retry loop is stuck on), in *gc. */
static int catch_in_guest(HANDLE h, CONTEXT *gc)
{
    uint64_t b0 = 0, e0 = 0;
    for (int tries = 0; tries < GUEST_TRIES; ++tries) {
        if (SuspendThread(h) == (DWORD)-1)
            return 0;
        gc->ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
        const int found = GetThreadContext(h, gc) && guest_module_of(gc->Rip, &b0, &e0);
        ResumeThread(h);
        if (found)
            return 1;
        Sleep(0);
    }
    return 0;
}

/* 1 when [p, p + size) is committed memory with read access (read-only, read/write, execute-read,
 * execute-read/write or write-copy) inside one region. */
static int readable_data(uint64_t p, uint64_t size)
{
    MEMORY_BASIC_INFORMATION mbi;
    return VirtualQuery((void *)(uintptr_t)p, &mbi, sizeof(mbi)) && mbi.State == MEM_COMMIT &&
           (mbi.Protect & (PAGE_READONLY | PAGE_READWRITE | PAGE_EXECUTE_READ |
                           PAGE_EXECUTE_READWRITE | PAGE_WRITECOPY)) &&
           (uintptr_t)p + size <= (uintptr_t)mbi.BaseAddress + mbi.RegionSize;
}

/* "Freeze:   [rbx..rbx+0x30) ..." when rbx (above 64 KiB) points at readable guest memory. */
static void print_rbx_object(const CONTEXT *gc)
{
    if (gc->Rbx < 0x10000 || !readable_data(gc->Rbx, RBX_QWORDS * 8))
        return;
    const uint64_t *q = (const uint64_t *)(uintptr_t)gc->Rbx;
    printf("Freeze:   [rbx..rbx+0x30) %016llx %016llx %016llx %016llx %016llx %016llx\n",
           (unsigned long long)q[0], (unsigned long long)q[1], (unsigned long long)q[2],
           (unsigned long long)q[3], (unsigned long long)q[4], (unsigned long long)q[5]);
}

/* orbisport (2026-11-14): guest code addresses on the stack (likely return addresses): the stack walk
 * stops at guest frames, and a spin in a shared delay helper (GoT's eboot+0x100f870) says nothing
 * without its callers. Up to STACK_CODE_SHOWN, from [rsp, rsp+0x800) within its writable region. */
static void print_stack_guest_code(const CONTEXT *gc)
{
    MEMORY_BASIC_INFORMATION mbi;
    if (gc->Rsp < 0x10000 || !VirtualQuery((void *)(uintptr_t)gc->Rsp, &mbi, sizeof(mbi)) ||
        mbi.State != MEM_COMMIT || !(mbi.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE)))
        return;
    const uintptr_t lo = (uintptr_t)gc->Rsp;
    uintptr_t hi = lo + STACK_CODE_BYTES;
    const uintptr_t region_end = (uintptr_t)mbi.BaseAddress + mbi.RegionSize;
    if (hi > region_end)
        hi = region_end;
    int shown = 0;
    printf("Freeze:   guest code on the stack:");
    for (uintptr_t p = lo & ~(uintptr_t)7; p + 8 <= hi && shown < STACK_CODE_SHOWN; p += 8) {
        const uint64_t value = *(const uint64_t *)p;
        uint64_t mb = 0, me = 0;
        if (guest_module_of(value, &mb, &me)) {
            printf(" [rsp+0x%llx] ", (unsigned long long)(p - lo));
            print_address(value);
            ++shown;
        }
    }
    printf("\n");
}

/* For a thread caught in guest code: its registers, the object at rbx and guest code on its stack. */
static void print_guest_state(HANDLE h)
{
    CONTEXT gc = {0};
    if (!catch_in_guest(h, &gc))
        return;
    printf("Freeze:   guest registers at ");
    print_address(gc.Rip);
    printf(": rax %llx rbx %llx rcx %llx rdx %llx rsi %llx rdi %llx rbp %llx rsp %llx r8 "
           "%llx r9 %llx "
           "r12 %llx r13 %llx r14 %llx r15 %llx\n",
           gc.Rax, gc.Rbx, gc.Rcx, gc.Rdx, gc.Rsi, gc.Rdi, gc.Rbp, gc.Rsp, gc.R8, gc.R9, gc.R12,
           gc.R13, gc.R14, gc.R15);
    print_rbx_object(&gc);
    print_stack_guest_code(&gc);
}

/* The report: compute queues, call probes, every thread's stack and guest state (all threads but
 * the watchdog itself), the condition-variable waits, the call probes again and the label-gating
 * context. `seconds` without a frame (0 for the state report). */
static void freeze_report(DWORD self, int seconds)
{
    printf("Freeze: no frame for %d s; stacks of every thread follow (ORBIS_FREEZE_REPORT_S)\n",
           seconds);
    orbisgpu_report_compute_queues();
    call_probes_report();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) {
        fflush(stdout);
        return;
    }
    THREADENTRY32 te = {.dwSize = sizeof(te)};
    const DWORD pid = GetCurrentProcessId();
    for (BOOL ok = Thread32First(snap, &te); ok; ok = Thread32Next(snap, &te)) {
        if (te.th32OwnerProcessID != pid || te.th32ThreadID == self)
            continue;
        HANDLE h = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT |
                                  THREAD_QUERY_LIMITED_INFORMATION,
                              FALSE, te.th32ThreadID);
        if (!h)
            continue;
        print_thread_stack(h, te.th32ThreadID);
        print_guest_state(h);
        CloseHandle(h);
    }
    CloseHandle(snap);
    sync_dump_waits();
    call_probes_report();
    orbisgpu_label_gating_dump_context(0, 0);
    printf("Freeze: end of report\n");
    fflush(stdout);
}

/* One "Peek (<elapsed> s) 0x<addr>:" block: rows of 8 dwords as hex(float) and the row's bytes as
 * ASCII. Skipped while the memory is unmapped (or the eboot not loaded). */
static void peek_one(int elapsed, int i)
{
    const uint64_t addr = peek_addrs[i] + (peek_rels[i] ? orbis_eboot_base() : 0);
    const unsigned dwords = peek_counts[i];
    uint32_t buf[PEEK_MAX_DWORDS];
    if (peek_rels[i]) {
        if (!orbis_eboot_base())
            return;
        memcpy(buf, (const void *)(uintptr_t)addr, dwords * 4ull);
    } else {
        if (!runtime_memory_is_mapped((uintptr_t)addr, dwords * 4ull))
            return;
        runtime_memory_read_backing((uintptr_t)addr, buf, dwords * 4ull);
    }
    printf("Peek (%d s) 0x%llx:", elapsed, (unsigned long long)addr);
    for (unsigned r = 0; r < dwords; r += 8) {
        printf("\n ");
        for (unsigned j = r; j < r + 8 && j < dwords; ++j) {
            float f;
            memcpy(&f, &buf[j], 4);
            printf(" %08x(%g)", buf[j], f);
        }
        printf("  |");
        const unsigned char *b = (const unsigned char *)&buf[r];
        for (unsigned j = 0; j < 32 && r * 4 + j < dwords * 4; ++j)
            putchar(b[j] >= 32 && b[j] < 127 ? b[j] : '.');
        printf("|");
    }
    printf("\n");
}

/* Every configured peek. */
static void peek_report(int elapsed)
{
    for (int i = 0; i < peek_n; ++i)
        peek_one(elapsed, i);
    fflush(stdout);
}

/* The ORBIS_POKE_FILL store, from <start s> on, while the range is mapped. */
static void poke_fill(int elapsed)
{
    if (!poke_addr || elapsed < poke_start ||
        !runtime_memory_is_mapped((uintptr_t)poke_addr, poke_bytes))
        return;
    volatile uint32_t *p = (volatile uint32_t *)(uintptr_t)poke_addr;
    for (uint64_t i = 0; i < poke_bytes / 4; ++i)
        p[i] = poke_value;
    printf("Poke fill (%d s): %#llx +%#llx = %08x\n", elapsed, (unsigned long long)poke_addr,
           (unsigned long long)poke_bytes, poke_value);
    fflush(stdout);
}

/* The once-a-second tick of peek and poke (each every TICK_PERIOD_S seconds once configured). */
static void tick_peek_and_poke(void)
{
    static int peek_seconds, poke_seconds;
    if (peek_addr && ++peek_seconds % TICK_PERIOD_S == 0)
        peek_report(peek_seconds);
    if (poke_addr && ++poke_seconds % TICK_PERIOD_S == 0)
        poke_fill(poke_seconds);
}

/* The watchdog thread: every second, peek/poke, the state report when due, and the freeze report
 * when frames stopped for freeze_seconds after the first one (before it: loading, not a freeze). */
static DWORD WINAPI freeze_watchdog(LPVOID unused)
{
    (void)unused;
    const DWORD self = GetCurrentThreadId();
    LONG64 last = 0;
    int still = 0, reported = 0, elapsed = 0;
    for (;;) {
        Sleep(1000);
        tick_peek_and_poke();
        if (state_report_seconds && ++elapsed == state_report_seconds) {
            printf("State report: %d s after start (ORBIS_STATE_REPORT_S); frames may still be "
                   "flipping\n",
                   elapsed);
            freeze_report(self, 0);
        }
        const LONG64 now = flip_heartbeat;
        if (now != last) {
            last = now;
            still = 0;
            reported = 0;
            continue;
        }
        if (now == 0 || reported)
            continue;
        if (++still >= freeze_seconds) {
            freeze_report(self, still);
            reported = 1;
        }
    }
    return 0;
}

/* Reads ORBIS_PEEK's regions (the eboot base is added when printing). */
static void parse_peeks(const char *peek)
{
    for (const char *p = peek; p && *p && peek_n < MAX_PEEKS;) {
        char *end = NULL;
        const int rel = !strncmp(p, "eboot+", 6);
        const uint64_t a = strtoull(rel ? p + 6 : p, &end, 16);
        if (end == p)
            break;
        unsigned n = PEEK_DEFAULT_DWORDS;
        if (*end == ',')
            n = (unsigned)strtoul(end + 1, &end, 0);
        if (n > PEEK_MAX_DWORDS)
            n = PEEK_MAX_DWORDS;
        peek_addrs[peek_n] = a;
        peek_counts[peek_n] = n;
        peek_rels[peek_n] = rel;
        ++peek_n;
        peek_addr = 1;
        while (*end && *end != ';')
            ++end;
        p = *end ? end + 1 : end;
    }
}

/* Reads ORBIS_POKE_FILL (no bytes: off). */
static void parse_poke(const char *poke)
{
    if (!poke || !*poke)
        return;
    char *end = NULL;
    poke_addr = strtoull(poke, &end, 16);
    if (end && *end == ',')
        poke_bytes = strtoull(end + 1, &end, 16);
    if (end && *end == ',')
        poke_value = (uint32_t)strtoul(end + 1, &end, 16);
    if (end && *end == ',')
        poke_start = atoi(end + 1);
    if (!poke_bytes)
        poke_addr = 0;
}

void freeze_watchdog_start(void)
{
    const char *env = getenv("ORBIS_FREEZE_REPORT_S");
    freeze_seconds = env ? atoi(env) : 10;
    const char *state = getenv("ORBIS_STATE_REPORT_S");
    state_report_seconds = state ? atoi(state) : 0;
    if (state_report_seconds < 0)
        state_report_seconds = 0;
    parse_peeks(getenv("ORBIS_PEEK"));
    parse_poke(getenv("ORBIS_POKE_FILL"));
    if (freeze_seconds <= 0 && !state_report_seconds && !peek_addr && !poke_addr)
        return;
    if (freeze_seconds <= 0)
        freeze_seconds = 0x7fffffff;
    CloseHandle(CreateThread(NULL, 0, freeze_watchdog, NULL, 0, NULL));
}
