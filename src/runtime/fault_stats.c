// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Opt-in fault diagnostics (see fault_stats.h). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fault_stats.h"
#include "debug_util.h"
#include "runtime.h"
#include "common/file_util.h"
#include "gpu/orbisgpu.h"
#include "runtime/cpu_signals.h"

#ifdef _WIN32

/* Read fault sites kept (site = instruction + thread). */
#define READ_FAULT_SITES_MAX 64
/* Read fault sites printed per report. */
#define READ_FAULT_TOP 20
/* Slow fault sites kept. */
#define SLOW_SITES 32
/* Slow fault sites printed per report. */
#define SLOW_TOP 12
/* Threads counted per slow site, and printed per site. */
#define SLOW_THREADS        4
#define SLOW_REPORT_THREADS 3
/* A resolved fault slower than this is a slow fault. */
#define SLOW_FAULT_MS 1.0
/* Stack slots searched for an eboot.bin return address (slow faults in game libraries). */
#define CALLER_SLOTS 128
/* Distinct writing instructions kept by ORBIS_WATCH_WRITES. */
#define WATCH_WRITES_MAX 64
/* Stack slots searched for an eboot.bin / libc.prx frame of a watched write. */
#define WATCH_STACK_SLOTS 256
/* ORBIS_WATCH_PROTECT: stack slots searched, and guest return addresses printed, per logged write. */
#define WP_STACK_SLOTS 160
#define WP_STACK_SHOWN 6
/* A store may start before the watched field and still cover it (up to 32 bytes wide). */
#define WP_STORE_REACH 32
/* x86 trap flag: single-steps the next instruction. */
#define TRAP_FLAG 0x100u

/* One read fault site: the faulting instruction on one thread. */
typedef struct {
    uint64_t rip;
    char thread_name[32];
    uint64_t last_data;
    uint64_t count;
    /* Shader (or COPY / FILL / GDS) that last wrote the data's page; 0 unknown. */
    uint64_t shader_hash;
} ReadFaultSite;

/* Time one thread spent in slow faults at one site. */
typedef struct {
    char name[32];
    LONG count;
    double ms;
} SlowThread;

/* One slow fault site (faulting instruction) since the last report. */
typedef struct {
    uint64_t rip, data, caller;
    LONG count;
    LONG write;
    double ms;
    char page_details[256];
    SlowThread threads[SLOW_THREADS];
} SlowSite;

/* One instruction that wrote the ORBIS_WATCH_WRITES range. */
typedef struct {
    uint64_t rip;
    char rip_desc[64];
    char stack_desc[64];
    uint64_t count;
    uint64_t count_last;
} WatchWriteSite;

static ReadFaultSite rfs_sites[READ_FAULT_SITES_MAX];
static SRWLOCK rfs_lock = SRWLOCK_INIT;
/* -1 until ORBIS_READ_FAULT_SITES was read. */
static int rfs_enabled = -1;

static SlowSite slow_sites[SLOW_SITES];
static SRWLOCK slow_lock = SRWLOCK_INIT;
/* Performance-counter frequency, and the time of the last slow-site report. */
static LARGE_INTEGER slow_freq, slow_last;

static SRWLOCK s_watch_writes_lock = SRWLOCK_INIT;
static WatchWriteSite s_watch_sites[WATCH_WRITES_MAX];
static int s_watch_sites_count = 0;
static int s_watch_writes_init = 0;
static int s_watch_writes_active = 0;
static uint64_t s_watch_writes_addr = 0;
static uint64_t s_watch_writes_len = 0;
/* Set by a fatal fault: the report must not wait for its lock. */
static int s_in_handler = 0;

/* ORBIS_WATCH_PROTECT: the range (absolute once wp_rel_eboot is resolved), the stride/field filter,
 * and whether it is armed; logged writes so far. */
static uint64_t wp_addr, wp_len, wp_stride, wp_field;
static volatile LONG wp_armed, wp_logged;
/* ORBIS_WATCH_PROTECT=eboot+<hex>,...: relative to the eboot until resolved. */
static int wp_rel_eboot;
/* ORBIS_WATCH_PROTECT_MAX: logged writes (default 400). */
static LONG wp_max = 400;
/* The page opened for the single-stepped store, its address and instruction (per thread). */
static _Thread_local uint64_t wp_step_page, wp_step_addr, wp_step_rip;

/* Index of the highest score among `count` items (a negative score skips the item; on a tie the
 * first wins), or -1. */
static int best_of(int count, double (*score)(int index))
{
    int best = -1;
    double best_score = 0;
    for (int i = 0; i < count; ++i) {
        const double s = score(i);
        if (s < 0)
            continue;
        if (best < 0 || s > best_score) {
            best = i;
            best_score = s;
        }
    }
    return best;
}

/* 1 when ORBIS_READ_FAULT_SITES=1 (read once). */
static int read_fault_sites_enabled(void)
{
    if (rfs_enabled < 0) {
        const char *e = getenv("ORBIS_READ_FAULT_SITES");
        rfs_enabled = (e && e[0] == '1') ? 1 : 0;
    }
    return rfs_enabled;
}

/* Counts a read fault at `rip` on this thread (with the data address and its last GPU writer). */
static void note_read_fault_site(uint64_t rip, uint64_t data_addr)
{
    if (!read_fault_sites_enabled())
        return;
    char tname[32];
    debug_current_thread_name(tname, sizeof(tname));
    uint64_t shader = orbisgpu_get_last_writer_shader(data_addr);
    AcquireSRWLockExclusive(&rfs_lock);
    int slot = -1;
    for (int i = 0; i < READ_FAULT_SITES_MAX; ++i) {
        if (rfs_sites[i].rip == rip && strcmp(rfs_sites[i].thread_name, tname) == 0) {
            slot = i;
            break;
        }
        if (slot < 0 && !rfs_sites[i].rip)
            slot = i;
    }
    if (slot >= 0) {
        rfs_sites[slot].rip = rip;
        snprintf(rfs_sites[slot].thread_name, sizeof(rfs_sites[slot].thread_name), "%s", tname);
        rfs_sites[slot].last_data = data_addr;
        rfs_sites[slot].count++;
        if (shader)
            rfs_sites[slot].shader_hash = shader;
    }
    ReleaseSRWLockExclusive(&rfs_lock);
}

/* The GPU writer of a read fault site: COPY, FILL, GDS (memory copies and fills by the command
 * processor), a shader hash, or "none". */
static void format_writer(uint64_t hash, char *out, size_t size)
{
    if (hash == 0x434f5059ull)
        snprintf(out, size, "COPY");
    else if (hash == 0x46494c4cull)
        snprintf(out, size, "FILL");
    else if (hash == 0x47445320ull)
        snprintf(out, size, "GDS");
    else if (hash != 0)
        snprintf(out, size, "0x%016llx", (unsigned long long)hash);
    else
        snprintf(out, size, "none");
}

/* best_of score of read fault site `i`: its count (sites in use only). */
static double read_site_score(int i)
{
    return rfs_sites[i].rip ? (double)rfs_sites[i].count : -1;
}

void runtime_report_read_fault_sites(void)
{
    if (!read_fault_sites_enabled())
        return;
    AcquireSRWLockExclusive(&rfs_lock);
    int total_active = 0;
    for (int i = 0; i < READ_FAULT_SITES_MAX; ++i)
        if (rfs_sites[i].rip && rfs_sites[i].count > 0)
            total_active++;
    if (total_active == 0) {
        ReleaseSRWLockExclusive(&rfs_lock);
        return;
    }
    printf("Read fault sites (5 s):\n");
    for (int n = 0; n < READ_FAULT_TOP; ++n) {
        const int best = best_of(READ_FAULT_SITES_MAX, read_site_score);
        if (best < 0 || rfs_sites[best].count == 0)
            break;
        char where[160], shader_str[32];
        debug_name_address(rfs_sites[best].rip, ADDRESS_GUEST, where, sizeof(where));
        format_writer(rfs_sites[best].shader_hash, shader_str, sizeof(shader_str));
        printf("  [%2d] %s (thread '%s'): count %llu, last data 0x%llx, shader %s\n", n + 1, where,
               rfs_sites[best].thread_name, (unsigned long long)rfs_sites[best].count,
               (unsigned long long)rfs_sites[best].last_data, shader_str);
        rfs_sites[best].count = 0;
    }
    memset(rfs_sites, 0, sizeof(rfs_sites));
    ReleaseSRWLockExclusive(&rfs_lock);
}

/* The slow site of `rip`, or a free one; -1 when all are taken. */
static int slow_slot(uint64_t rip)
{
    int slot = -1;
    for (int i = 0; i < SLOW_SITES; ++i) {
        if (slow_sites[i].rip == rip)
            return i;
        if (slot < 0 && !slow_sites[i].rip)
            slot = i;
    }
    return slot;
}

/* Adds `ms` to this thread's share of site `s` (the first SLOW_THREADS threads are kept). */
static void note_slow_thread(SlowSite *s, double ms)
{
    char tname[32];
    debug_current_thread_name(tname, sizeof(tname));
    int tidx = -1;
    for (int k = 0; k < SLOW_THREADS; ++k) {
        if (strcmp(s->threads[k].name, tname) == 0) {
            tidx = k;
            break;
        }
        if (tidx < 0 && s->threads[k].name[0] == '\0')
            tidx = k;
    }
    if (tidx < 0)
        return;
    if (s->threads[tidx].name[0] == '\0')
        snprintf(s->threads[tidx].name, sizeof(s->threads[tidx].name), "%s", tname);
    s->threads[tidx].count++;
    s->threads[tidx].ms += ms;
}

/* orbisport (2026-10-30): a fault inside a game library (libc.prx memcpy / memset in inFamous' new
 * scene) says nothing about who copies: the first return address into eboot.bin among the top stack
 * slots is the caller. 1 and its eboot offset in *caller when `rip` is outside eboot.bin and one is
 * found. */
static int find_eboot_caller(const CONTEXT *c, uint64_t rip, uint64_t *caller)
{
    uint64_t b = 0, e = 0;
    const char *m = guest_module_of(rip, &b, &e);
    if (!m || strcmp(m, "eboot.bin") == 0)
        return 0;
    const uint64_t *sp = (const uint64_t *)(uintptr_t)c->Rsp;
    for (int k = 0; k < CALLER_SLOTS; ++k) {
        uint64_t b2 = 0, e2 = 0;
        const char *m2 = guest_module_of(sp[k], &b2, &e2);
        if (m2 && strcmp(m2, "eboot.bin") == 0) {
            *caller = sp[k] - b2;
            return 1;
        }
    }
    return 0;
}

/* Counts one slow fault at its site: time, data address, access, thread, eboot caller and the GPU
 * library's details of the page. Caller holds slow_lock. */
static void record_slow_fault(EXCEPTION_POINTERS *info, double ms)
{
    const uint64_t rip = info->ContextRecord->Rip;
    const int slot = slow_slot(rip);
    if (slot < 0)
        return;
    SlowSite *s = &slow_sites[slot];
    s->rip = rip;
    s->count++;
    s->ms += ms;
    s->data = info->ExceptionRecord->ExceptionInformation[1];
    s->write += info->ExceptionRecord->ExceptionInformation[0] == 1;
    note_slow_thread(s, ms);
    uint64_t caller;
    if (find_eboot_caller(info->ContextRecord, rip, &caller))
        s->caller = caller;
    orbisgpu_get_slow_fault_page_details(s->page_details, sizeof(s->page_details));
}

/* best_of score of slow site `i`: its total time (sites in use only). */
static double slow_site_score(int i)
{
    return slow_sites[i].rip ? slow_sites[i].ms : -1;
}

/* The indices of a site's threads, by time spent, most first. */
static void sort_threads_by_ms(const SlowSite *s, int order[SLOW_THREADS])
{
    for (int k = 0; k < SLOW_THREADS; ++k)
        order[k] = k;
    for (int a = 0; a < SLOW_THREADS - 1; ++a)
        for (int b = a + 1; b < SLOW_THREADS; ++b)
            if (s->threads[order[b]].ms > s->threads[order[a]].ms) {
                int tmp = order[a];
                order[a] = order[b];
                order[b] = tmp;
            }
}

/* "Slow fault site (5 s): ..." for one site: where, counts, time, data address, eboot caller, the
 * threads that spent the most time there, then the GPU library's page details. */
static void print_slow_site(const SlowSite *s)
{
    char where[160];
    debug_name_address(s->rip, ADDRESS_SITE, where, sizeof(where));
    printf("Slow fault site (5 s): %s: %ld faults (%ld writes), %.1f ms, last data address 0x%llx",
           where, s->count, s->write, s->ms, (unsigned long long)s->data);
    if (s->caller)
        printf(", called from guest:eboot.bin+0x%llx", (unsigned long long)s->caller);
    int order[SLOW_THREADS];
    sort_threads_by_ms(s, order);
    int printed = 0;
    for (int k = 0; k < SLOW_REPORT_THREADS; ++k) {
        const SlowThread *t = &s->threads[order[k]];
        if (!t->name[0] || t->count <= 0)
            continue;
        printf("%s", printed == 0 ? "; threads: " : ", ");
        printf("%s %.1f ms (%ld)", t->name, t->ms, t->count);
        printed++;
    }
    printf("\n");
    if (s->page_details[0])
        printf("%s\n", s->page_details);
}

/* "Slow faults (5 s): ..." over every recorded site, then the top SLOW_TOP sites; clears them.
 * Caller holds slow_lock. */
static void report_slow_sites(void)
{
    long count = 0;
    double total_ms = 0;
    int sites = 0;
    for (int i = 0; i < SLOW_SITES; ++i)
        if (slow_sites[i].rip) {
            count += slow_sites[i].count;
            total_ms += slow_sites[i].ms;
            ++sites;
        }
    printf("Slow faults (5 s): %ld faults over 1 ms at %d sites, %.1f ms in total\n", count, sites,
           total_ms);
    for (int n = 0; n < SLOW_TOP; ++n) {
        const int best = best_of(SLOW_SITES, slow_site_score);
        if (best < 0)
            break;
        print_slow_site(&slow_sites[best]);
        slow_sites[best].rip = 0;
    }
    memset(slow_sites, 0, sizeof(slow_sites));
}

/* ORBIS_FRAME_STATS=1: a resolved fault that took `ticks`; slow ones are recorded, and every 5 s the
 * slow sites are printed (module+offset; tools: llvm-symbolizer for orbisport.exe offsets). */
static void note_slow_fault(EXCEPTION_POINTERS *info, LONGLONG ticks)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("ORBIS_FRAME_STATS");
        on = e && e[0] == '1';
        QueryPerformanceFrequency(&slow_freq);
    }
    if (!on)
        return;
    const double ms = ticks * 1000.0 / (double)slow_freq.QuadPart;
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    AcquireSRWLockExclusive(&slow_lock);
    if (ms > SLOW_FAULT_MS)
        record_slow_fault(info, ms);
    if (!slow_last.QuadPart)
        slow_last = now;
    if (now.QuadPart - slow_last.QuadPart > 5 * slow_freq.QuadPart) {
        slow_last = now;
        report_slow_sites();
    }
    ReleaseSRWLockExclusive(&slow_lock);
}

/* ORBIS_FAULT_SITES=1: every fault the GPU library resolved, by instruction and access (read /
 * write): count, time, last data address and the first thread seen. The top sites every 5 s
 * (runtime_report_fault_sites), the rest summed. */
#define FAULT_SITES_MAX 512
#define FAULT_SITES_TOP 24
typedef struct {
    uint64_t rip;
    int write;
    uint64_t count;
    double ms;
    uint64_t last_data;
    char thread[32];
} FaultSite;
static FaultSite s_fault_sites[FAULT_SITES_MAX];
static SRWLOCK s_fault_sites_lock = SRWLOCK_INIT;
static int s_fault_sites_on = -1;
static LARGE_INTEGER s_fault_sites_freq;
static uint64_t s_fault_total[2], s_fault_other[2];
static double s_fault_ms[2];

/* Counts one resolved fault at its site (ORBIS_FAULT_SITES=1). */
static void note_fault_site(EXCEPTION_POINTERS *info, LONGLONG ticks)
{
    if (s_fault_sites_on < 0) {
        const char *e = getenv("ORBIS_FAULT_SITES");
        s_fault_sites_on = e && e[0] == '1';
        QueryPerformanceFrequency(&s_fault_sites_freq);
    }
    if (!s_fault_sites_on)
        return;
    const uint64_t rip = info->ContextRecord->Rip;
    const int write = info->ExceptionRecord->ExceptionInformation[0] == 1;
    const double ms = ticks * 1000.0 / (double)s_fault_sites_freq.QuadPart;
    AcquireSRWLockExclusive(&s_fault_sites_lock);
    s_fault_total[write]++;
    s_fault_ms[write] += ms;
    size_t i = (size_t)((rip * 0x9E3779B97F4A7C15ull) >> 55) % FAULT_SITES_MAX;
    for (size_t n = 0; n < FAULT_SITES_MAX; ++n, i = (i + 1) % FAULT_SITES_MAX) {
        FaultSite *s = &s_fault_sites[i];
        if (s->count && (s->rip != rip || s->write != write))
            continue;
        if (!s->count) {
            s->rip = rip;
            s->write = write;
            debug_current_thread_name(s->thread, sizeof(s->thread));
        }
        s->count++;
        s->ms += ms;
        s->last_data = (uint64_t)info->ExceptionRecord->ExceptionInformation[1];
        ReleaseSRWLockExclusive(&s_fault_sites_lock);
        return;
    }
    s_fault_other[write]++;
    ReleaseSRWLockExclusive(&s_fault_sites_lock);
}

/* best_of score of fault site `i`: its count. */
static double fault_site_score(int i)
{
    return s_fault_sites[i].count ? (double)s_fault_sites[i].count : -1;
}

void runtime_report_fault_sites(void)
{
    if (s_fault_sites_on != 1)
        return;
    AcquireSRWLockExclusive(&s_fault_sites_lock);
    printf("Fault sites (5 s): %llu writes (%.1f ms), %llu reads (%.1f ms); sites not kept: %llu "
           "writes, %llu reads\n",
           (unsigned long long)s_fault_total[1], s_fault_ms[1], (unsigned long long)s_fault_total[0],
           s_fault_ms[0], (unsigned long long)s_fault_other[1], (unsigned long long)s_fault_other[0]);
    for (int n = 0; n < FAULT_SITES_TOP; ++n) {
        const int best = best_of(FAULT_SITES_MAX, fault_site_score);
        if (best < 0)
            break;
        FaultSite *s = &s_fault_sites[best];
        char where[160];
        debug_name_address(s->rip, ADDRESS_GUEST, where, sizeof(where));
        printf("  [%2d] %s %s (thread '%s'): %llu faults, %.1f ms, last data 0x%llx\n", n + 1,
               s->write ? "W" : "R", where, s->thread, (unsigned long long)s->count, s->ms,
               (unsigned long long)s->last_data);
        s->count = 0;
    }
    memset(s_fault_sites, 0, sizeof(s_fault_sites));
    s_fault_total[0] = s_fault_total[1] = s_fault_other[0] = s_fault_other[1] = 0;
    s_fault_ms[0] = s_fault_ms[1] = 0.0;
    ReleaseSRWLockExclusive(&s_fault_sites_lock);
    fflush(stdout);
}

void fault_stats_note_resolved(EXCEPTION_POINTERS *info, LONGLONG ticks)
{
    note_fault_site(info, ticks);
    cpu_signals_note_fault(info->ContextRecord->Rip, (uint64_t)info->ExceptionRecord->ExceptionInformation[1],
                           info->ExceptionRecord->ExceptionInformation[0] == 1);
    note_slow_fault(info, ticks);
    if (info->ExceptionRecord->ExceptionInformation[0] == 0)
        note_read_fault_site(info->ContextRecord->Rip,
                             (uint64_t)info->ExceptionRecord->ExceptionInformation[1]);
}

void watch_writes_report(void)
{
    if (!s_watch_writes_active)
        return;
    if (s_in_handler) {
        if (!TryAcquireSRWLockExclusive(&s_watch_writes_lock))
            return;
    } else {
        AcquireSRWLockExclusive(&s_watch_writes_lock);
    }
    uint64_t total_delta = 0, total_faults = 0;
    for (int i = 0; i < s_watch_sites_count; ++i) {
        total_delta += s_watch_sites[i].count - s_watch_sites[i].count_last;
        total_faults += s_watch_sites[i].count;
    }
    if (s_watch_sites_count == 0 || total_delta == 0) {
        ReleaseSRWLockExclusive(&s_watch_writes_lock);
        return;
    }
    printf("Watched writes [0x%llx, +0x%llx] (5 s): %llu faults (%llu total) at %d sites:\n",
           (unsigned long long)s_watch_writes_addr, (unsigned long long)s_watch_writes_len,
           (unsigned long long)total_delta, (unsigned long long)total_faults, s_watch_sites_count);
    for (int i = 0; i < s_watch_sites_count; ++i) {
        uint64_t delta = s_watch_sites[i].count - s_watch_sites[i].count_last;
        s_watch_sites[i].count_last = s_watch_sites[i].count;
        printf("  [%2d] %s (stack: %s): %llu faults (+%llu)\n", i + 1, s_watch_sites[i].rip_desc,
               s_watch_sites[i].stack_desc, (unsigned long long)s_watch_sites[i].count,
               (unsigned long long)delta);
    }
    fflush(stdout);
    ReleaseSRWLockExclusive(&s_watch_writes_lock);
}

/* The watched-writes report every 5 s. */
static DWORD WINAPI watch_writes_worker(LPVOID unused)
{
    (void)unused;
    for (;;) {
        Sleep(5000);
        watch_writes_report();
    }
    return 0;
}

/* A number of ORBIS_WATCH_WRITES: hex, with or without a 0x prefix. */
static uint64_t parse_watch_number(const char *s, char **end)
{
    const int base = (strncmp(s, "0x", 2) == 0 || strncmp(s, "0X", 2) == 0) ? 0 : 16;
    return strtoull(s, end, base);
}

/* Reads ORBIS_WATCH_WRITES=<addr>,<len> once; a non-empty range starts the report thread. */
static void watch_writes_init(void)
{
    if (s_watch_writes_init)
        return;
    s_watch_writes_init = 1;
    const char *e = getenv("ORBIS_WATCH_WRITES");
    if (!e || !*e)
        return;
    char *endp = NULL;
    s_watch_writes_addr = parse_watch_number(e, &endp);
    while (endp && (*endp == ',' || *endp == ' ' || *endp == '\t'))
        endp++;
    if (endp && *endp)
        s_watch_writes_len = parse_watch_number(endp, NULL);
    if (s_watch_writes_len == 0)
        return;
    s_watch_writes_active = 1;
    printf("Watch writes: monitoring [0x%llx, +0x%llx] (0x%llx bytes)\n",
           (unsigned long long)s_watch_writes_addr, (unsigned long long)s_watch_writes_len,
           (unsigned long long)s_watch_writes_len);
    CloseHandle(CreateThread(NULL, 0, watch_writes_worker, NULL, 0, NULL));
}

/* The first eboot.bin or libc.prx address on the stack from `rsp` (WATCH_STACK_SLOTS slots, while
 * readable) as "<module>+0x<offset>", or "none". */
static void describe_game_frame(uint64_t rsp, char *out, size_t size)
{
    const uint64_t *sp = (const uint64_t *)(uintptr_t)rsp;
    for (int k = 0; k < WATCH_STACK_SLOTS; ++k) {
        if (!debug_readable(sp + k, 1))
            break;
        uint64_t val = sp[k], base = 0, end = 0;
        const char *mod = guest_module_of(val, &base, &end);
        if (mod && (strcmp(mod, "eboot.bin") == 0 || strcmp(mod, "libc.prx") == 0)) {
            snprintf(out, size, "%s+0x%llx", mod, (unsigned long long)(val - base));
            return;
        }
    }
    snprintf(out, size, "none");
}

/* Counts a watched write by its instruction; a new one (up to WATCH_WRITES_MAX) is named with its
 * first game frame. */
static void note_watch_write(EXCEPTION_POINTERS *info)
{
    const uint64_t rip = info->ContextRecord->Rip;
    AcquireSRWLockExclusive(&s_watch_writes_lock);
    for (int i = 0; i < s_watch_sites_count; ++i) {
        if (s_watch_sites[i].rip == rip) {
            s_watch_sites[i].count++;
            ReleaseSRWLockExclusive(&s_watch_writes_lock);
            return;
        }
    }
    if (s_watch_sites_count < WATCH_WRITES_MAX) {
        WatchWriteSite *s = &s_watch_sites[s_watch_sites_count++];
        s->rip = rip;
        s->count = 1;
        s->count_last = 0;
        debug_name_address(rip, ADDRESS_GUEST_PLAIN, s->rip_desc, sizeof(s->rip_desc));
        describe_game_frame(info->ContextRecord->Rsp, s->stack_desc, sizeof(s->stack_desc));
    }
    ReleaseSRWLockExclusive(&s_watch_writes_lock);
}

void fault_stats_note_write_fault(EXCEPTION_POINTERS *info, uint64_t fault_addr)
{
    if (!s_watch_writes_init)
        watch_writes_init();
    if (s_watch_writes_active && fault_addr >= s_watch_writes_addr &&
        fault_addr < s_watch_writes_addr + s_watch_writes_len)
        note_watch_write(info);
}

/* 1 when address `a` lies on a page of the ORBIS_WATCH_PROTECT range. */
static int wp_page_watched(uint64_t a)
{
    const uint64_t first = wp_addr & ~0xfffull, last = (wp_addr + wp_len - 1) & ~0xfffull;
    const uint64_t page = a & ~0xfffull;
    return wp_len && page >= first && page <= last;
}

/* Makes one page read-only (armed) or read/write (opened for one store). */
static void wp_protect(uint64_t page, int readonly)
{
    DWORD old;
    runtime_vprotect(VPROT_FAULT, (void *)(uintptr_t)page, 0x1000, readonly ? PAGE_READONLY : PAGE_READWRITE,
                   &old);
}

/* "eboot+<hex>": waits until the main module is loaded (its base differs between runs) and makes
 * the address absolute. */
static void wp_resolve_eboot(void)
{
    while (wp_rel_eboot) {
        const uint64_t base = orbis_eboot_base();
        if (base) {
            wp_addr += base;
            wp_rel_eboot = 0;
            printf("WatchProtect: eboot+ address resolved to 0x%llx\n",
                   (unsigned long long)wp_addr);
            fflush(stdout);
            return;
        }
        Sleep(20);
    }
}

/* 1 when every page of the range is committed. */
static int wp_range_committed(uint64_t first, uint64_t last)
{
    MEMORY_BASIC_INFORMATION mbi;
    for (uint64_t p = first; p <= last; p += 0x1000)
        if (!VirtualQuery((void *)(uintptr_t)p, &mbi, sizeof(mbi)) || mbi.State != MEM_COMMIT)
            return 0;
    return 1;
}

/* (Re)arms the range: its read/write pages become read-only, also after the range was remapped and
 * lost its protection. Logs the first arming. */
static void wp_arm(uint64_t first, uint64_t last)
{
    MEMORY_BASIC_INFORMATION mbi;
    for (uint64_t p = first; p <= last; p += 0x1000)
        if (VirtualQuery((void *)(uintptr_t)p, &mbi, sizeof(mbi)) && mbi.Protect == PAGE_READWRITE)
            wp_protect(p, 1);
    if (InterlockedExchange(&wp_armed, 1) == 0) {
        printf("WatchProtect: armed on [0x%llx, +0x%llx]\n", (unsigned long long)wp_addr,
               (unsigned long long)wp_len);
        fflush(stdout);
    }
}

/* Arms the range once it is committed, and re-arms it every 500 ms (50 ms while not committed). */
static DWORD WINAPI wp_arm_thread(LPVOID unused)
{
    (void)unused;
    wp_resolve_eboot();
    for (;;) {
        const uint64_t first = wp_addr & ~0xfffull, last = (wp_addr + wp_len - 1) & ~0xfffull;
        const int all = wp_range_committed(first, last);
        if (all)
            wp_arm(first, last);
        Sleep(all ? 500 : 50);
    }
    return 0;
}

/* orbisport (2026-11-13, diagnostic): ORBIS_WATCH_PROTECT=[eboot+]<addr>,<len>[,<stride>,<field>]
 * (hex) catches the code that writes a guest range. Once the range is committed, its pages are made
 * read-only; a write into them faults, the page is opened, the writing instruction is single-stepped
 * (trap flag), the page is protected again and the write is logged with the instruction, the offset
 * and the new value, and the guest return addresses found on the stack. With <stride>,<field> only
 * writes that touch that field of the strided entries are logged (e.g. 30,28: field +0x28 of
 * 48-byte entries). First ORBIS_WATCH_PROTECT_MAX (400) logged writes. A page shared with hot data
 * costs a fault per write while armed. Read once. */
static void wp_init(void)
{
    static volatile LONG once = 0;
    if (InterlockedExchange(&once, 1))
        return;
    const char *e = getenv("ORBIS_WATCH_PROTECT");
    if (!e || !*e)
        return;
    char *end = NULL;
    if (!_strnicmp(e, "eboot+", 6)) {
        wp_rel_eboot = 1;
        e += 6;
    }
    const char *mx = getenv("ORBIS_WATCH_PROTECT_MAX");
    if (mx && *mx)
        wp_max = (LONG)strtol(mx, NULL, 10);
    wp_addr = strtoull(e, &end, 16);
    if (end && *end == ',')
        wp_len = strtoull(end + 1, &end, 16);
    if (end && *end == ',')
        wp_stride = strtoull(end + 1, &end, 16);
    if (end && *end == ',')
        wp_field = strtoull(end + 1, &end, 16);
    if (!wp_addr || !wp_len)
        return;
    printf("WatchProtect: waiting for [0x%llx, +0x%llx] (field filter: stride 0x%llx, field "
           "+0x%llx)\n",
           (unsigned long long)wp_addr, (unsigned long long)wp_len, (unsigned long long)wp_stride,
           (unsigned long long)wp_field);
    fflush(stdout);
    CloseHandle(CreateThread(NULL, 0, wp_arm_thread, NULL, 0, NULL));
}

/* Up to WP_STACK_SHOWN guest return addresses from the stack at `rsp`, as " < <module>+0x<offset>". */
static void wp_stack_callers(uint64_t rsp, char *out, size_t size)
{
    size_t used = 0;
    out[0] = '\0';
    const uint64_t *sp = (const uint64_t *)(uintptr_t)rsp;
    int found = 0;
    for (int k = 0; k < WP_STACK_SLOTS && found < WP_STACK_SHOWN; ++k) {
        if (!debug_readable(sp + k, 8))
            break;
        uint64_t base = 0, mend = 0;
        const char *mod = guest_module_of(sp[k], &base, &mend);
        if (!mod)
            continue;
        used += (size_t)snprintf(out + used, size - used, " < %s+0x%llx", mod,
                                 (unsigned long long)(sp[k] - base));
        if (used >= size)
            break;
        ++found;
    }
}

/* Logs the single-stepped store (when it hit the range and, with a stride, the watched field): the
 * instruction, the offset (entry and offset in it), the field's new value, the thread and the
 * guest callers. */
static void wp_log(const CONTEXT *c)
{
    const uint64_t a = wp_step_addr;
    if (a < wp_addr || a >= wp_addr + wp_len)
        return;
    const uint64_t off = a - wp_addr;
    uint64_t entry = 0, in_entry = off;
    if (wp_stride) {
        entry = off / wp_stride;
        in_entry = off % wp_stride;
        if (!(in_entry <= wp_field && in_entry + WP_STORE_REACH > wp_field))
            return;
    }
    const LONG n = InterlockedIncrement(&wp_logged);
    if (n > wp_max)
        return;
    const uint64_t field_addr = wp_stride ? wp_addr + entry * wp_stride + wp_field : (a & ~7ull);
    const uint64_t value = *(const volatile uint64_t *)(uintptr_t)field_addr;
    char where[160], stack[400];
    debug_name_address(wp_step_rip, ADDRESS_CRASH, where, sizeof(where));
    wp_stack_callers(c->Rsp, stack, sizeof(stack));
    printf("WatchProtect #%ld: %s wrote +0x%llx (entry %llu, +0x%llx), field now 0x%016llx, thread "
           "%lu;%s\n",
           (long)n, where, (unsigned long long)off, (unsigned long long)entry,
           (unsigned long long)in_entry, (unsigned long long)value, GetCurrentThreadId(), stack);
    fflush(stdout);
}

int fault_stats_watch_protect(EXCEPTION_POINTERS *info)
{
    const DWORD code = info->ExceptionRecord->ExceptionCode;
    if (code == EXCEPTION_SINGLE_STEP && wp_step_page) {
        wp_protect(wp_step_page, 1);
        wp_log(info->ContextRecord);
        wp_step_page = 0;
        info->ContextRecord->EFlags &= ~TRAP_FLAG;
        return 1;
    }
    if (code == EXCEPTION_ACCESS_VIOLATION && wp_armed &&
        info->ExceptionRecord->NumberParameters >= 2 &&
        info->ExceptionRecord->ExceptionInformation[0] == 1 &&
        wp_page_watched((uint64_t)info->ExceptionRecord->ExceptionInformation[1])) {
        const uint64_t fa = (uint64_t)info->ExceptionRecord->ExceptionInformation[1];
        wp_step_page = fa & ~0xfffull;
        wp_step_addr = fa;
        wp_step_rip = info->ContextRecord->Rip;
        wp_protect(wp_step_page, 0);
        info->ContextRecord->EFlags |= TRAP_FLAG;
        return 1;
    }
    return 0;
}

void fault_stats_fault_dump(const CONTEXT *c)
{
    const char *fd = getenv("ORBIS_FAULT_DUMP");
    if (!fd || !*fd)
        return;
    char *end = NULL;
    const uint64_t a = strtoull(fd, &end, 16);
    const uint64_t n = (end && *end == ',') ? strtoull(end + 1, NULL, 16) : 0x100;
    static volatile LONG dumped = 0;
    if (InterlockedExchange(&dumped, 1) != 0 ||
        !debug_readable((const void *)(uintptr_t)a, (size_t)n))
        return;
    const char *logs_dir = orbis_logs_dir();
    orbis_ensure_dir(logs_dir);
    char dump_path[1100];
    snprintf(dump_path, sizeof(dump_path), "%s\\fault_dump.bin", logs_dir);
    FILE *f = fopen(dump_path, "wb");
    if (f) {
        fwrite((const void *)(uintptr_t)a, 1, (size_t)n, f);
        fclose(f);
    }
    printf("ORBIS_FAULT_DUMP 0x%llx, 0x%llx bytes written to %s (thread "
           "%lu, rcx 0x%llx)\n",
           (unsigned long long)a, (unsigned long long)n, dump_path, GetCurrentThreadId(),
           (unsigned long long)c->Rcx);
}

void fault_stats_init(void)
{
    watch_writes_init();
    wp_init();
}

void fault_stats_final_report(void)
{
    s_in_handler = 1;
    watch_writes_report();
}
#endif
