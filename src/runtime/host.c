// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Host memory primitives. Windows first; the POSIX branch keeps Linux builds possible. */
#include "runtime.h"
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#endif

/* ELF segment flags, as host_protect takes them. */
#define HOST_X 1
#define HOST_W 2
#define HOST_R 4

#ifdef _WIN32
/* The Windows page protection for ELF flags (write implies read; no flag: no access). */
static DWORD page_protection(unsigned flags)
{
    const int x = flags & HOST_X, w = flags & HOST_W, r = flags & HOST_R;
    if (x)
        return w ? PAGE_EXECUTE_READWRITE : (r ? PAGE_EXECUTE_READ : PAGE_EXECUTE);
    if (w)
        return PAGE_READWRITE;
    if (r)
        return PAGE_READONLY;
    return PAGE_NOACCESS;
}

uint8_t *host_reserve_image(uint64_t size)
{
    return VirtualAlloc(NULL, (SIZE_T)size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
}

uint8_t *host_alloc_exec(uint64_t size)
{
    return VirtualAlloc(NULL, (SIZE_T)size, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
}

/* orbisport (2026-12-01, measurement): every protection change the memory system makes is timed
 * here, per source, to see whether they compete with view maps for the process address-space lock
 * (Spider-Man loading: MapViewOfFile3 ~1000x slower than in gameplay). */
static volatile LONG64 vp_calls[VPROT_SOURCES], vp_ns[VPROT_SOURCES], vp_max[VPROT_SOURCES];

/* ORBIS_UMM_VIEW_STATS=1 turns the timing on (off: a plain VirtualProtect). */
int runtime_view_stats_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("ORBIS_UMM_VIEW_STATS");
        on = e && e[0] == '1';
    }
    return on;
}

int runtime_vprotect(int source, void *address, uint64_t size, unsigned long prot,
                     unsigned long *old_prot)
{
    if (!runtime_view_stats_on()) {
        DWORD old = 0;
        const BOOL ok = VirtualProtect(address, (SIZE_T)size, (DWORD)prot, &old);
        if (old_prot)
            *old_prot = old;
        return ok;
    }
    static double ns_per_tick;
    if (!ns_per_tick) {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        ns_per_tick = 1e9 / (double)f.QuadPart;
    }
    DWORD old = 0;
    LARGE_INTEGER a, b;
    QueryPerformanceCounter(&a);
    const BOOL ok = VirtualProtect(address, (SIZE_T)size, (DWORD)prot, &old);
    QueryPerformanceCounter(&b);
    if (old_prot)
        *old_prot = old;
    const int s = source >= 0 && source < VPROT_SOURCES ? source : VPROT_TRACKING;
    const LONG64 dt = (LONG64)((double)(b.QuadPart - a.QuadPart) * ns_per_tick);
    InterlockedIncrement64(&vp_calls[s]);
    InterlockedAdd64(&vp_ns[s], dt);
    LONG64 prev = vp_max[s];
    while (dt > prev && InterlockedCompareExchange64(&vp_max[s], dt, prev) != prev)
        prev = vp_max[s];
    return ok;
}

void runtime_vprotect_take(uint64_t calls[VPROT_SOURCES], uint64_t ns[VPROT_SOURCES],
                           uint64_t max_ns[VPROT_SOURCES])
{
    for (int s = 0; s < VPROT_SOURCES; ++s) {
        calls[s] = (uint64_t)InterlockedExchange64(&vp_calls[s], 0);
        ns[s] = (uint64_t)InterlockedExchange64(&vp_ns[s], 0);
        max_ns[s] = (uint64_t)InterlockedExchange64(&vp_max[s], 0);
    }
}

void host_protect(void *address, uint64_t size, unsigned flags)
{
    runtime_vprotect(VPROT_TRACKING, address, size, page_protection(flags), NULL);
}
#else
uint8_t *host_reserve_image(uint64_t size)
{
    void *p = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? NULL : p;
}

uint8_t *host_alloc_exec(uint64_t size)
{
    void *p =
        mmap(NULL, size, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? NULL : p;
}

void host_protect(void *address, uint64_t size, unsigned flags)
{
    int prot = (flags & HOST_X ? PROT_EXEC : 0) | (flags & HOST_W ? PROT_WRITE : 0) |
               (flags & HOST_R ? PROT_READ : 0);
    mprotect(address, size, prot);
}
#endif
