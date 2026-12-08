// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Unified memory fault census: see umm_census.h. */
#include "runtime/umm/umm_census.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#endif

#include "gpu/orbisgpu.h"
#include "runtime/debug_util.h"
#include "runtime/runtime.h"

const char *guest_module_of(uint64_t address, uint64_t *base, uint64_t *end); /* crash.c */
uint64_t time_monotonic_ns(void);                                              /* runtime/host.c */

#define SITES 2048
#define TOP_PERIODIC 8
#define TOP_FINAL 40
#define READBACK_EVENT_MS 8.0
#define WAITED_NS 200000ull /* a read fault that took longer waited for data */

enum { OWN_CPU_ONLY, OWN_GPU_ONLY, OWN_SHARED, OWN_UNMAPPED, OWN_COUNT };
static const char *const own_names[OWN_COUNT] = {"CPU-only", "GPU-only", "shared", "unmapped"};

typedef struct {
    uint64_t rip;     /* 0: free slot */
    int write;
    uint64_t count, ns, max_ns, slow;
    uint64_t own[OWN_COUNT];
    uint64_t in_large;
    int type;
    uint64_t sample;
    char thread[24];
    int threads; /* 1, or 2 = more than one thread */
    uint64_t writer; /* reads: the data's last GPU writer (census), 0 unknown */
    /* the same counters for the current 5 s window */
    uint64_t w_count, w_ns;
} Site;

static Site s_sites[SITES];
static uint64_t s_dropped;
#ifdef _WIN32
static SRWLOCK s_lock = SRWLOCK_INIT;
#endif
static uint64_t s_last_print_ns;

int umm_census_enabled(void)
{
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("ORBIS_UMM_CENSUS");
        on = env && env[0] == '1';
        if (on)
            puts("UMM census on (ORBIS_UMM_CENSUS): faults by instruction and owner, readback "
                 "attribution");
    }
    return on;
}

static int owner_class(int prot)
{
    const int cpu = prot & 0x07, gpu = prot & 0x30;
    if (!gpu)
        return OWN_CPU_ONLY;
    if (!(cpu & 0x03))
        return OWN_GPU_ONLY;
    return OWN_SHARED;
}

static Site *site_of(uint64_t rip, int write)
{
    const uint64_t key = rip * 2 + (uint64_t)write;
    for (uint64_t i = (key * 0x9e3779b97f4a7c15ull) >> 53, n = 0; n < SITES; ++n, i = (i + 1) % SITES) {
        Site *s = &s_sites[i];
        if (s->rip == rip && s->write == write)
            return s;
        if (!s->rip) {
            memset(s, 0, sizeof(*s));
            s->rip = rip;
            s->write = write;
            s->type = -2;
            return s;
        }
    }
    return NULL;
}

/* "eboot.bin+0x1293936" or "host 0x7ff6..." */
static void where(uint64_t rip, char *out, size_t size)
{
    uint64_t b = 0, e = 0;
    const char *mod = guest_module_of(rip, &b, &e);
    if (mod)
        snprintf(out, size, "%s+0x%llx", mod, (unsigned long long)(rip - b));
    else
        snprintf(out, size, "host 0x%llx", (unsigned long long)rip);
}

static void print_site(const Site *s, uint64_t count, uint64_t ns)
{
    char at[96];
    where(s->rip, at, sizeof(at));
    char owners[160] = "";
    size_t k = 0;
    for (int o = 0; o < OWN_COUNT; ++o)
        if (s->own[o])
            k += (size_t)snprintf(owners + k, sizeof(owners) - k, "%s%s %llu", k ? ", " : "",
                                  own_names[o], (unsigned long long)s->own[o]);
    char writer[48] = "";
    if (!s->write && s->writer)
        snprintf(writer, sizeof(writer), "; data written by %08x (%c)",
                 (unsigned)(s->writer & 0xffffffffu), (char)(s->writer >> 32));
    printf("  %s %s: %llu faults, %.1f ms (max %.2f ms, %llu over 1 ms); %s%s; owner: %s; in a "
           ">= 128 MiB binding: %llu; memory type %d; e.g. 0x%llx%s\n",
           s->write ? "write" : "read ", at, (unsigned long long)count, ns / 1e6, s->max_ns / 1e6,
           (unsigned long long)s->slow, s->thread, s->threads > 1 ? " (+ other threads)" : "",
           k ? owners : "-", (unsigned long long)s->in_large, s->type,
           (unsigned long long)s->sample, writer);
}

static int by_window(const void *a, const void *b)
{
    const Site *x = *(const Site *const *)a, *y = *(const Site *const *)b;
    return x->w_ns < y->w_ns ? 1 : x->w_ns > y->w_ns ? -1 : 0;
}

static int by_total(const void *a, const void *b)
{
    const Site *x = *(const Site *const *)a, *y = *(const Site *const *)b;
    return x->ns < y->ns ? 1 : x->ns > y->ns ? -1 : 0;
}

/* Every 5 s: the window's top sites by time. Caller holds the lock. */
static void maybe_print_window(uint64_t now)
{
    if (now - s_last_print_ns < 5000000000ull)
        return;
    s_last_print_ns = now;
    static Site *list[SITES];
    size_t n = 0;
    uint64_t total = 0, total_ns = 0;
    for (size_t i = 0; i < SITES; ++i)
        if (s_sites[i].rip && s_sites[i].w_count) {
            list[n++] = &s_sites[i];
            total += s_sites[i].w_count;
            total_ns += s_sites[i].w_ns;
        }
    if (!n)
        return;
    qsort(list, n, sizeof(*list), by_window);
    printf("UMM fault census (5 s): %llu faults at %zu sites, %.1f ms in the handler; top by time:\n",
           (unsigned long long)total, n, total_ns / 1e6);
    for (size_t i = 0; i < n && i < TOP_PERIODIC; ++i)
        print_site(list[i], list[i]->w_count, list[i]->w_ns);
    for (size_t i = 0; i < n; ++i)
        list[i]->w_count = list[i]->w_ns = 0;
    fflush(stdout);
}

void umm_census_note_fault(uint64_t rip, uint64_t addr, int is_write, uint64_t ns)
{
    if (!umm_census_enabled())
        return;
    char thread[24];
    debug_current_thread_name(thread, sizeof(thread));
    int prot = 0, type = -2;
    const int mapped = runtime_memory_owner(addr, &prot, &type);
    const int own = mapped ? owner_class(prot) : OWN_UNMAPPED;
    const int large = orbisgpu_census_in_large_binding(addr);
    uint64_t writer = 0;
    if (!is_write && ns >= WAITED_NS) {
        const double ms = ns / 1e6;
        writer = orbisgpu_census_readback(addr, rip, thread, ms);
        if (ms >= READBACK_EVENT_MS) {
            char at[96];
            where(rip, at, sizeof(at));
            printf("UMM readback wait %.1f ms: %s at %s read 0x%llx, written by %08x (%c)%s\n", ms,
                   thread, at, (unsigned long long)addr, (unsigned)(writer & 0xffffffffu),
                   writer ? (char)(writer >> 32) : '?', large ? ", inside a >= 128 MiB binding" : "");
            fflush(stdout);
        }
    }
#ifdef _WIN32
    AcquireSRWLockExclusive(&s_lock);
#endif
    Site *s = site_of(rip, is_write);
    if (s) {
        if (!s->count) {
            snprintf(s->thread, sizeof(s->thread), "%s", thread);
            s->threads = 1;
            s->sample = addr;
        } else if (s->threads == 1 && strcmp(s->thread, thread)) {
            s->threads = 2;
        }
        s->count++;
        s->ns += ns;
        s->w_count++;
        s->w_ns += ns;
        if (ns > s->max_ns)
            s->max_ns = ns;
        s->slow += ns >= 1000000ull;
        s->own[own]++;
        s->in_large += large != 0;
        s->type = type;
        if (writer)
            s->writer = writer;
    } else {
        s_dropped++;
    }
    maybe_print_window(time_monotonic_ns());
#ifdef _WIN32
    ReleaseSRWLockExclusive(&s_lock);
#endif
}

void umm_census_report(const char *why)
{
    if (!umm_census_enabled())
        return;
#ifdef _WIN32
    AcquireSRWLockExclusive(&s_lock);
#endif
    static Site *list[SITES];
    size_t n = 0;
    uint64_t total = 0, total_ns = 0, own[OWN_COUNT] = {0}, large = 0;
    for (size_t i = 0; i < SITES; ++i)
        if (s_sites[i].rip) {
            Site *s = &s_sites[i];
            list[n++] = s;
            total += s->count;
            total_ns += s->ns;
            large += s->in_large;
            for (int o = 0; o < OWN_COUNT; ++o)
                own[o] += s->own[o];
        }
    qsort(list, n, sizeof(*list), by_total);
    printf("UMM fault census (%s): %llu faults at %zu sites, %.1f ms in the handler; by owner: "
           "CPU-only %llu, GPU-only %llu, shared %llu, unmapped %llu; inside >= 128 MiB bindings "
           "%llu; %llu dropped (table full). Top sites by time:\n",
           why, (unsigned long long)total, n, total_ns / 1e6, (unsigned long long)own[0],
           (unsigned long long)own[1], (unsigned long long)own[2], (unsigned long long)own[3],
           (unsigned long long)large, (unsigned long long)s_dropped);
    for (size_t i = 0; i < n && i < TOP_FINAL; ++i)
        print_site(list[i], list[i]->count, list[i]->ns);
    fflush(stdout);
#ifdef _WIN32
    ReleaseSRWLockExclusive(&s_lock);
#endif
    orbisgpu_census_report(why);
}
