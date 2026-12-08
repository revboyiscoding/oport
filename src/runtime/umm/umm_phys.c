// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Unified memory, physical layer: see umm_phys.h. */
#include "runtime/umm/umm_phys.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>

#ifndef MEM_RESERVE_PLACEHOLDER
#define MEM_RESERVE_PLACEHOLDER 0x00040000
#endif
#ifndef MEM_REPLACE_PLACEHOLDER
#define MEM_REPLACE_PLACEHOLDER 0x00004000
#endif
#ifndef MEM_PRESERVE_PLACEHOLDER
#define MEM_PRESERVE_PLACEHOLDER 0x00000002
#endif
#ifndef MEM_COALESCE_PLACEHOLDERS
#define MEM_COALESCE_PLACEHOLDERS 0x00000001
#endif

/* The placeholder APIs (Windows 10 1803+), looked up once. */
typedef PVOID(WINAPI *VirtualAlloc2Fn)(HANDLE, PVOID, SIZE_T, ULONG, ULONG, void *, ULONG);
typedef PVOID(WINAPI *MapViewOfFile3Fn)(HANDLE, HANDLE, PVOID, ULONG64, SIZE_T, ULONG, ULONG,
                                        void *, ULONG);
typedef BOOL(WINAPI *UnmapViewOfFile2Fn)(HANDLE, PVOID, ULONG);
static VirtualAlloc2Fn p_virtual_alloc2;
static MapViewOfFile3Fn p_map_view3;
static UnmapViewOfFile2Fn p_unmap_view2;

/* Size of the anonymous arena (reserve only: commit charge grows with use). */
#define ANON_SIZE (16ULL << 30)
/* Page-table entries per committed 4 KiB table page. */
#define TAB_CHUNK 1024ULL
#define PAGE_SHIFT 14

typedef struct {
    uint64_t s, e;
} Span;

typedef struct {
    uint64_t s, e, off;
} View;

/* A growable sorted array of T (Span or View). */
#define ARR(T)                                                                                     \
    struct {                                                                                       \
        T *v;                                                                                      \
        size_t n, cap;                                                                             \
    }

static int ready;
static HANDLE section;
static uint8_t *backing;
static uint64_t umin, umax, direct_max, sec_size, anon_base;

/* Guest page (16 KiB, from umin) -> (section page + 1), 0 when unmapped. Reserved whole, committed
 * per 4 KiB table page on first use (tab_chunk flags which). */
static volatile uint32_t *tab;
static volatile uint8_t *tab_chunk;
static uint64_t tab_entries;
/* Per section page: committed (1), and how many guest views map it. */
static uint8_t *committed;
static uint16_t *alias_n;
/* Reverse map (section page -> guest pages mapping it), for aliasing: rev holds the first guest
 * page (+1), the extras table the others of pages mapped two or more times at once. */
static uint32_t *rev;
#define ALIAS_EXTRA_MAX 7
typedef struct {
    uint32_t key; /* section page + 1; 0: free slot */
    uint32_t n;
    uint32_t va_page[ALIAS_EXTRA_MAX];
} AliasExtra;
static AliasExtra *ex_tab;
static uint64_t ex_cap, ex_used;

static ARR(Span) pieces; /* free placeholders inside [umin, umax) */
static ARR(View) views;  /* mapped views, sorted by s */
static ARR(Span) anon;   /* free arena ranges (section offsets), sorted, merged */

/* Stats. */
static uint64_t st_committed, st_anon_used, st_aliased, st_remaps, st_retries, st_map_fail;

/* A re-map in progress: guest [rm_lo, rm_hi) is briefly not mapped. */
static volatile LONG rm_active;
static volatile uint64_t rm_lo, rm_hi;
/* The last re-mapped range (a fault can be handled just after the re-map finished). */
static volatile uint64_t rm_last_lo, rm_last_hi;

/* runtime/host.c: timed VirtualProtect (source 4: alias sync). */
int runtime_vprotect(int source, void *address, uint64_t size, unsigned long prot,
                     unsigned long *old_prot);

/* ---- view call timing (umm_phys_take_view_stats) ---- */
static UmmViewStats vst;
static LARGE_INTEGER vst_qpf;

int runtime_view_stats_on(void); /* runtime/host.c */

/* 0 when ORBIS_UMM_VIEW_STATS is off (nothing timed). */
static inline uint64_t vst_now(void)
{
    if (!runtime_view_stats_on())
        return 0;
    LARGE_INTEGER n;
    QueryPerformanceCounter(&n);
    if (!vst_qpf.QuadPart)
        QueryPerformanceFrequency(&vst_qpf);
    return (uint64_t)((double)n.QuadPart * 1e9 / (double)vst_qpf.QuadPart);
}

void umm_phys_take_view_stats(UmmViewStats *out)
{
    *out = vst;
    memset(&vst, 0, sizeof(vst));
}

/* ---- sorted arrays ---- */

static int grow(void **v, size_t *cap, size_t need, size_t elem)
{
    if (need <= *cap)
        return 0;
    size_t c = *cap ? *cap * 2 : 256;
    while (c < need)
        c *= 2;
    void *g = realloc(*v, c * elem);
    if (!g) {
        puts("STOP: umm: out of memory for tables");
        exit(21);
    }
    *v = g;
    *cap = c;
    return 0;
}

/* First element with e > addr (spans and views both start with s, e). */
#define FIRST_END_AFTER(arr, addr)                                                                 \
    ({                                                                                             \
        size_t lo_ = 0, hi_ = (arr).n;                                                             \
        while (lo_ < hi_) {                                                                        \
            size_t mid_ = (lo_ + hi_) / 2;                                                         \
            if ((arr).v[mid_].e <= (addr))                                                         \
                lo_ = mid_ + 1;                                                                    \
            else                                                                                   \
                hi_ = mid_;                                                                        \
        }                                                                                          \
        lo_;                                                                                       \
    })

static void span_insert_at(void *arr_v, size_t i, Span s)
{
    ARR(Span) *a = arr_v;
    grow((void **)&a->v, &a->cap, a->n + 1, sizeof(Span));
    memmove(a->v + i + 1, a->v + i, (a->n - i) * sizeof(Span));
    a->v[i] = s;
    a->n++;
}

static void span_remove(void *arr_v, size_t i, size_t count)
{
    ARR(Span) *a = arr_v;
    memmove(a->v + i, a->v + i + count, (a->n - i - count) * sizeof(Span));
    a->n -= count;
}

static void piece_add(uint64_t s, uint64_t e)
{
    size_t i = FIRST_END_AFTER(pieces, s);
    span_insert_at(&pieces, i, (Span){s, e});
}

static void view_insert(View v)
{
    size_t i = FIRST_END_AFTER(views, v.s);
    grow((void **)&views.v, &views.cap, views.n + 1, sizeof(View));
    memmove(views.v + i + 1, views.v + i, (views.n - i) * sizeof(View));
    views.v[i] = v;
    views.n++;
}

static void view_remove(size_t i)
{
    memmove(views.v + i, views.v + i + 1, (views.n - i - 1) * sizeof(View));
    views.n--;
}

/* ---- page table ---- */

static inline uint32_t tab_get(uint64_t p)
{
    if (p >= tab_entries || !tab_chunk[p / TAB_CHUNK])
        return 0;
    return tab[p];
}

/* ---- reverse map: extra guest pages of aliased section pages ---- */

static AliasExtra *ex_find(uint32_t sp, int create)
{
    if (!ex_cap) {
        if (!create)
            return NULL;
        ex_cap = 1024;
        ex_tab = calloc(ex_cap, sizeof(AliasExtra));
    }
    const uint32_t key = sp + 1;
    for (uint64_t i = (key * 2654435761u) & (ex_cap - 1);; i = (i + 1) & (ex_cap - 1)) {
        if (ex_tab[i].key == key)
            return &ex_tab[i];
        if (!ex_tab[i].key) {
            if (!create)
                return NULL;
            if (2 * (ex_used + 1) > ex_cap) { /* grow, then insert into the new table */
                AliasExtra *old = ex_tab;
                const uint64_t old_cap = ex_cap;
                ex_cap *= 2;
                ex_tab = calloc(ex_cap, sizeof(AliasExtra));
                ex_used = 0;
                for (uint64_t j = 0; j < old_cap; ++j) {
                    if (!old[j].key)
                        continue;
                    AliasExtra *dst = ex_find(old[j].key - 1, 1);
                    *dst = old[j];
                }
                free(old);
                return ex_find(sp, 1);
            }
            ex_tab[i].key = key;
            ex_tab[i].n = 0;
            ex_used++;
            return &ex_tab[i];
        }
    }
}

/* Section page sp gained guest page p. */
static void rev_add(uint64_t sp, uint64_t p)
{
    if (!rev[sp]) {
        rev[sp] = (uint32_t)(p + 1);
        return;
    }
    AliasExtra *e = ex_find((uint32_t)sp, 1);
    if (e->n < ALIAS_EXTRA_MAX)
        e->va_page[e->n++] = (uint32_t)p;
}

/* Section page sp lost guest page p. */
static void rev_remove(uint64_t sp, uint64_t p)
{
    AliasExtra *e = ex_find((uint32_t)sp, 0);
    if (rev[sp] == (uint32_t)(p + 1)) {
        if (e && e->n) {
            rev[sp] = e->va_page[--e->n] + 1;
        } else {
            rev[sp] = 0;
        }
        return;
    }
    if (!e)
        return;
    for (uint32_t i = 0; i < e->n; ++i) {
        if (e->va_page[i] == (uint32_t)p) {
            e->va_page[i] = e->va_page[--e->n];
            return;
        }
    }
}

/* Points guest [va, va + size) at section offset off (or clears it when clear). */
static void tab_set(uint64_t va, uint64_t size, uint64_t off, int clear)
{
    const uint64_t p0 = (va - umin) >> PAGE_SHIFT, n = size >> PAGE_SHIFT;
    for (uint64_t k = 0; k < n; ++k) {
        const uint64_t p = p0 + k;
        const uint64_t c = p / TAB_CHUNK;
        if (!tab_chunk[c]) {
            if (clear)
                continue;
            if (!VirtualAlloc((void *)(tab + c * TAB_CHUNK), TAB_CHUNK * sizeof(uint32_t),
                              MEM_COMMIT, PAGE_READWRITE)) {
                puts("STOP: umm: page table commit failed");
                exit(21);
            }
            tab_chunk[c] = 1;
        }
        const uint64_t sp = (off >> PAGE_SHIFT) + k;
        if (clear) {
            const uint32_t old = tab[p];
            if (old) {
                rev_remove(old - 1, p);
                if (alias_n[old - 1] && alias_n[old - 1]-- == 2)
                    st_aliased--;
            }
            tab[p] = 0;
        } else {
            tab[p] = (uint32_t)(sp + 1);
            rev_add(sp, p);
            if (++alias_n[sp] == 2)
                st_aliased++;
        }
    }
}

int umm_phys_aliases(uint64_t va, uint64_t *out, int max)
{
    if (!ready || va < umin || va >= umax || max <= 0)
        return 0;
    const uint32_t e = tab_get((va - umin) >> PAGE_SHIFT);
    if (!e)
        return 0;
    const uint64_t sp = e - 1, in_page = va & (UMM_PAGE - 1);
    int n = 0;
    if (rev[sp])
        out[n++] = umin + ((uint64_t)(rev[sp] - 1) << PAGE_SHIFT) + in_page;
    const AliasExtra *x = ex_find((uint32_t)sp, 0);
    if (x)
        for (uint32_t i = 0; i < x->n && n < max; ++i)
            out[n++] = umin + ((uint64_t)x->va_page[i] << PAGE_SHIFT) + in_page;
    return n;
}


/* ---- section commit / zero ---- */

static int commit_range(uint64_t off, uint64_t size)
{
    uint64_t p = off >> PAGE_SHIFT, end = (off + size) >> PAGE_SHIFT;
    while (p < end) {
        if (committed[p]) {
            ++p;
            continue;
        }
        uint64_t q = p;
        while (q < end && !committed[q])
            ++q;
        if (!VirtualAlloc(backing + (p << PAGE_SHIFT), (q - p) << PAGE_SHIFT, MEM_COMMIT,
                          PAGE_READWRITE)) {
            printf("umm: commit of section 0x%llx (+0x%llx) failed (error %lu)\n",
                   (unsigned long long)(p << PAGE_SHIFT), (unsigned long long)((q - p) << PAGE_SHIFT),
                   GetLastError());
            return -1;
        }
        memset(committed + p, 1, q - p);
        st_committed += (q - p) << PAGE_SHIFT;
        p = q;
    }
    return 0;
}

void umm_phys_zero(uint64_t off, uint64_t size)
{
    if (!ready || off + size > sec_size)
        return;
    uint64_t p = off >> PAGE_SHIFT, end = (off + size + UMM_PAGE - 1) >> PAGE_SHIFT;
    while (p < end) {
        if (!committed[p]) {
            ++p;
            continue;
        }
        uint64_t q = p;
        while (q < end && committed[q])
            ++q;
        memset(backing + (p << PAGE_SHIFT), 0, (q - p) << PAGE_SHIFT);
        p = q;
    }
}

/* ---- placeholders ---- */

/* Makes [a, b) exactly one free placeholder. 0, or -1 when [a, b) is not wholly free. */
static int carve(uint64_t a, uint64_t b)
{
    size_t i = FIRST_END_AFTER(pieces, a);
    if (i == pieces.n || pieces.v[i].s > a)
        return -1;
    size_t j = i;
    uint64_t u1 = pieces.v[i].e;
    while (u1 < b) {
        if (++j == pieces.n || pieces.v[j].s != u1)
            return -1;
        u1 = pieces.v[j].e;
    }
    const uint64_t u0 = pieces.v[i].s;
    const uint64_t t_carve = (j > i || u0 != a || u1 != b) ? vst_now() : 0;
    if (j > i && !VirtualFree((void *)u0, u1 - u0, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS)) {
        printf("umm: coalescing placeholders 0x%llx-0x%llx failed (error %lu)\n",
               (unsigned long long)u0, (unsigned long long)u1, GetLastError());
        return -1;
    }
    span_remove(&pieces, i, j - i + 1);
    if ((u0 != a || u1 != b) &&
        !VirtualFree((void *)a, b - a, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)) {
        printf("umm: splitting placeholder 0x%llx-0x%llx at 0x%llx-0x%llx failed (error %lu)\n",
               (unsigned long long)u0, (unsigned long long)u1, (unsigned long long)a,
               (unsigned long long)b, GetLastError());
        span_insert_at(&pieces, i, (Span){u0, u1});
        return -1;
    }
    if (t_carve) {
        vst.placeholder_calls += (j > i) + (u0 != a || u1 != b);
        vst.placeholder_ns += vst_now() - t_carve;
    }
    size_t at = i;
    if (u0 < a)
        span_insert_at(&pieces, at++, (Span){u0, a});
    if (b < u1)
        span_insert_at(&pieces, at, (Span){b, u1});
    return 0;
}

/* Maps a view into the (free) placeholder range [va, va + size). */
static int map_view(uint64_t va, uint64_t size, uint64_t off)
{
    if (carve(va, va + size))
        return -1;
    const uint64_t t0 = vst_now();
    void *p = p_map_view3(section, GetCurrentProcess(), (void *)va, off, size,
                          MEM_REPLACE_PLACEHOLDER, PAGE_EXECUTE_READWRITE, NULL, 0);
    const uint64_t dt = vst_now() - t0;
    vst.maps++;
    vst.map_ns += dt;
    vst.map_bytes += size;
    if (dt > vst.map_max_ns)
        vst.map_max_ns = dt;
    if (p != (void *)va) {
        printf("umm: view 0x%llx (+0x%llx) of section 0x%llx failed (error %lu)\n",
               (unsigned long long)va, (unsigned long long)size, (unsigned long long)off,
               GetLastError());
        piece_add(va, va + size);
        return -1;
    }
    view_insert((View){va, va + size, off});
    return 0;
}

int umm_phys_map(uint64_t va, uint64_t size, uint64_t off)
{
    if (!ready || !size || va % UMM_PAGE || size % UMM_PAGE || off % UMM_PAGE || va < umin ||
        va + size > umax || off + size > sec_size)
        return -1;
    if (commit_range(off, size) || map_view(va, size, off)) {
        st_map_fail++;
        return -1;
    }
    tab_set(va, size, off, 0);
    return 0;
}

/* Page protection runs of [a, b), for restoring after a re-map. */
typedef struct {
    uint64_t s, size;
    DWORD prot;
} ProtRun;

static size_t save_prot(uint64_t a, uint64_t b, ProtRun **out, size_t *cap, size_t n)
{
    while (a < b) {
        MEMORY_BASIC_INFORMATION mbi;
        if (!VirtualQuery((void *)a, &mbi, sizeof(mbi)))
            break;
        uint64_t end = (uint64_t)mbi.BaseAddress + mbi.RegionSize;
        if (end > b)
            end = b;
        grow((void **)out, cap, n + 1, sizeof(ProtRun));
        (*out)[n++] = (ProtRun){a, end - a, mbi.Protect};
        a = end;
    }
    return n;
}

/* orbisport (2026-12-01): before a guest view goes, its resident pages are touched once through the
 * backing view, so they stay in this process's working set. Otherwise every page the guest had
 * mapped leaves the working set with the view, dirty pages go to the modified list and the
 * modified page writer writes them to the page file; mapping or unmapping those pages again waits
 * for the writes (MiDeletePagablePteRange / MiPostInsertVad retry sleeps of 10-20 ms). WPR
 * sm_auto_20261201_031031: 345 MB written to pagefile.sys in 18 s of slow view maps, ~10x the fast
 * stretch. Only pages valid in the working set are touched (QueryWorkingSetEx), so nothing new is
 * allocated. ORBIS_UMM_KEEP_RESIDENT=0: off. */
static uint64_t st_kept_pages;

static void keep_resident(uint64_t va, uint64_t size, uint64_t off)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("ORBIS_UMM_KEEP_RESIDENT");
        on = !(e && e[0] == '0');
    }
    if (!on)
        return;
    enum { MAXP = 512 };
    static PSAPI_WORKING_SET_EX_INFORMATION info[MAXP]; /* callers hold the change lock */
    for (uint64_t base = 0; base < size; base += (uint64_t)MAXP * 4096) {
        DWORD n = 0;
        for (uint64_t p = base; p < size && n < MAXP; p += 4096)
            info[n++].VirtualAddress = (void *)(uintptr_t)(va + p);
        if (!QueryWorkingSetEx(GetCurrentProcess(), info, n * (DWORD)sizeof(info[0])))
            return;
        for (DWORD i = 0; i < n; ++i) {
            if (!info[i].VirtualAttributes.Valid)
                continue;
            const uint64_t page_off = off + ((uint64_t)(uintptr_t)info[i].VirtualAddress - va);
            (void)*(volatile const uint8_t *)(backing + page_off);
            st_kept_pages++;
        }
    }
}

void umm_phys_unmap(uint64_t a, uint64_t size)
{
    if (!ready || !size)
        return;
    const uint64_t b = a + size;
    static ProtRun *runs;
    static size_t runs_cap;
    size_t k;
    while ((k = FIRST_END_AFTER(views, a)) < views.n && views.v[k].s < b) {
        const View v = views.v[k];
        const uint64_t x = v.s > a ? v.s : a, y = v.e < b ? v.e : b;
        const int keep_left = v.s < x, keep_right = y < v.e;
        size_t nruns = 0;
        if (keep_left)
            nruns = save_prot(v.s, x, &runs, &runs_cap, nruns);
        if (keep_right)
            nruns = save_prot(y, v.e, &runs, &runs_cap, nruns);
        if (keep_left || keep_right) {
            rm_lo = v.s;
            rm_hi = v.e;
            InterlockedExchange(&rm_active, 1);
            st_remaps++;
        }
        tab_set(x, y - x, 0, 1);
        keep_resident(v.s, v.e - v.s, v.off);
        const uint64_t t0 = vst_now();
        if (!p_unmap_view2(GetCurrentProcess(), (void *)v.s, MEM_PRESERVE_PLACEHOLDER))
            printf("umm: unmapping view 0x%llx failed (error %lu)\n", (unsigned long long)v.s,
                   GetLastError());
        const uint64_t dt = vst_now() - t0;
        vst.unmaps++;
        vst.unmap_ns += dt;
        if (dt > vst.unmap_max_ns)
            vst.unmap_max_ns = dt;
        view_remove(k);
        piece_add(v.s, v.e);
        if (keep_left && map_view(v.s, x - v.s, v.off))
            printf("umm: STOP-WORTHY: re-map of 0x%llx-0x%llx failed\n", (unsigned long long)v.s,
                   (unsigned long long)x);
        if (keep_right && map_view(y, v.e - y, v.off + (y - v.s)))
            printf("umm: STOP-WORTHY: re-map of 0x%llx-0x%llx failed\n", (unsigned long long)y,
                   (unsigned long long)v.e);
        for (size_t r = 0; r < nruns; ++r) {
            DWORD old;
            if (runs[r].prot && runs[r].prot != PAGE_EXECUTE_READWRITE)
                runtime_vprotect(4 /* VPROT_ALIAS */, (void *)runs[r].s, runs[r].size, runs[r].prot, &old);
        }
        if (keep_left || keep_right) {
            rm_last_lo = v.s;
            rm_last_hi = v.e;
            InterlockedExchange(&rm_active, 0);
        }
    }
}

int umm_phys_fault_retry(uint64_t addr, int is_write)
{
    if (!ready)
        return 0;
    if (rm_active && addr >= rm_lo && addr < rm_hi) {
        while (rm_active)
            YieldProcessor();
        st_retries++;
        return 1;
    }
    if (addr >= rm_last_lo && addr < rm_last_hi) {
        MEMORY_BASIC_INFORMATION mbi;
        if (VirtualQuery((void *)addr, &mbi, sizeof(mbi)) && mbi.Type == MEM_MAPPED &&
            mbi.State == MEM_COMMIT) {
            const DWORD p = mbi.Protect & 0xff;
            const int writable = p == PAGE_READWRITE || p == PAGE_EXECUTE_READWRITE ||
                                 p == PAGE_WRITECOPY || p == PAGE_EXECUTE_WRITECOPY;
            const int readable = writable || p == PAGE_READONLY || p == PAGE_EXECUTE_READ;
            if (is_write ? writable : readable) {
                st_retries++;
                return 1;
            }
        }
    }
    return 0;
}

/* ---- anonymous arena ---- */

int umm_phys_anon_alloc(uint64_t size, uint64_t *out)
{
    if (!ready || !size || size % UMM_PAGE)
        return -1;
    for (size_t i = 0; i < anon.n; ++i) {
        if (anon.v[i].e - anon.v[i].s < size)
            continue;
        *out = anon.v[i].s;
        anon.v[i].s += size;
        if (anon.v[i].s == anon.v[i].e)
            span_remove(&anon, i, 1);
        st_anon_used += size;
        return 0;
    }
    printf("umm: anonymous arena exhausted (%llu MiB in use, %llu MiB asked)\n",
           (unsigned long long)(st_anon_used >> 20), (unsigned long long)(size >> 20));
    return -1;
}

void umm_phys_anon_free(uint64_t off, uint64_t size)
{
    if (!ready || !size || off < anon_base || off + size > sec_size)
        return;
    umm_phys_zero(off, size);
    st_anon_used -= size;
    size_t i = FIRST_END_AFTER(anon, off);
    /* merge with the left neighbour (ends at off) and the right one (starts at off + size) */
    const int left = i > 0 && anon.v[i - 1].e == off;
    const int right = i < anon.n && anon.v[i].s == off + size;
    if (left && right) {
        anon.v[i - 1].e = anon.v[i].e;
        span_remove(&anon, i, 1);
    } else if (left) {
        anon.v[i - 1].e = off + size;
    } else if (right) {
        anon.v[i].s = off;
    } else {
        span_insert_at(&anon, i, (Span){off, off + size});
    }
}

/* ---- lookups ---- */

uint8_t *umm_phys_backing(uint64_t va, uint64_t size)
{
    if (!ready || !size || va < umin || va + size > umax || va + size < va)
        return NULL;
    const uint64_t p0 = (va - umin) >> PAGE_SHIFT, p1 = (va + size - 1 - umin) >> PAGE_SHIFT;
    const uint32_t e0 = tab_get(p0);
    if (!e0)
        return NULL;
    for (uint64_t p = p0 + 1; p <= p1; ++p)
        if (tab_get(p) != e0 + (uint32_t)(p - p0))
            return NULL;
    return backing + ((uint64_t)(e0 - 1) << PAGE_SHIFT) + (va & (UMM_PAGE - 1));
}

int umm_phys_sec_of(uint64_t va, uint64_t *off)
{
    if (!ready || va < umin || va >= umax)
        return 0;
    const uint32_t e = tab_get((va - umin) >> PAGE_SHIFT);
    if (!e)
        return 0;
    *off = ((uint64_t)(e - 1) << PAGE_SHIFT) + (va & (UMM_PAGE - 1));
    return 1;
}

int umm_phys_any_alias(void)
{
    return ready && *(volatile uint64_t *)&st_aliased != 0;
}

unsigned umm_phys_alias_count(uint64_t off)
{
    if (!ready || off >= sec_size)
        return 0;
    return alias_n[off >> PAGE_SHIFT];
}

int umm_phys_ready(void)
{
    return ready;
}

uint64_t umm_phys_committed(void)
{
    return st_committed;
}

void umm_phys_report(void)
{
    if (!ready)
        return;
    printf("umm: %llu pages kept resident through the backing view at unmaps\n",
           (unsigned long long)st_kept_pages);
    printf("umm: %llu views, %llu placeholders, %llu MiB committed, arena %llu MiB used, %llu "
           "aliased pages, %llu re-maps, %llu fault retries, %llu map failures\n",
           (unsigned long long)views.n, (unsigned long long)pieces.n,
           (unsigned long long)(st_committed >> 20), (unsigned long long)(st_anon_used >> 20),
           (unsigned long long)st_aliased, (unsigned long long)st_remaps,
           (unsigned long long)st_retries, (unsigned long long)st_map_fail);
}

/* orbisport (2026-12-01): a hard minimum working set, so Windows does not trim this process below
 * it under memory pressure. Trimmed guest pages sit in transition (compression store, page file)
 * while the game streams: every view map / unmap then stalls in the memory manager's 10-20 ms retry
 * sleeps (WPR sm_auto_20261201_031031: MiPostInsertVad / MiDeletePagablePteRange waits ended by
 * timers; maps 0.003 -> 1-8 ms each while free RAM bottomed out and our working set was trimmed by
 * ~1.1 GiB). Windows then reclaims memory from background processes instead. ORBIS_WS_MIN_MB=N sets
 * the floor (0: off); default half the physical memory, at most 10 GiB. Steps down if refused. */
static void working_set_floor(void)
{
    MEMORYSTATUSEX ms = {.dwLength = sizeof(ms)};
    if (!GlobalMemoryStatusEx(&ms))
        return;
    /* Off by default to avoid inflating system commit charge on lower-RAM systems. */
    const char *env = getenv("ORBIS_WS_MIN_MB");
    const uint64_t want = env && *env ? strtoull(env, NULL, 10) << 20 : 0;
    if (!want)
        return;
    for (uint64_t floor_bytes = want; floor_bytes >= (512ull << 20); floor_bytes -= floor_bytes / 4) {
        if (SetProcessWorkingSetSizeEx(GetCurrentProcess(), (SIZE_T)floor_bytes,
                                       (SIZE_T)(ms.ullTotalPhys - (ms.ullTotalPhys >> 3)),
                                       QUOTA_LIMITS_HARDWS_MIN_ENABLE |
                                           QUOTA_LIMITS_HARDWS_MAX_DISABLE)) {
            printf("umm: working-set floor %llu MiB of %llu MiB RAM (Windows will not trim below it; "
                   "ORBIS_WS_MIN_MB)\n",
                   (unsigned long long)(floor_bytes >> 20), (unsigned long long)(ms.ullTotalPhys >> 20));
            return;
        }
    }
    printf("umm: working-set floor refused (error %lu); Windows may trim this process\n",
           GetLastError());
}

int umm_phys_init(uint64_t user_min, uint64_t user_max, uint64_t dmax)
{
    HMODULE kb = GetModuleHandleW(L"kernelbase.dll");
    if (!kb)
        kb = LoadLibraryW(L"kernelbase.dll");
    p_virtual_alloc2 = (VirtualAlloc2Fn)(void *)GetProcAddress(kb, "VirtualAlloc2");
    p_map_view3 = (MapViewOfFile3Fn)(void *)GetProcAddress(kb, "MapViewOfFile3");
    p_unmap_view2 = (UnmapViewOfFile2Fn)(void *)GetProcAddress(kb, "UnmapViewOfFile2");
    if (!p_virtual_alloc2 || !p_map_view3 || !p_unmap_view2) {
        puts("umm: placeholder APIs missing (Windows 10 1803+ needed)");
        return -1;
    }
    umin = user_min;
    umax = user_max;
    direct_max = dmax;
    anon_base = dmax;
    sec_size = dmax + ANON_SIZE;
    section = CreateFileMappingW(INVALID_HANDLE_VALUE, NULL, PAGE_EXECUTE_READWRITE | SEC_RESERVE,
                                 (DWORD)(sec_size >> 32), (DWORD)sec_size, NULL);
    if (!section) {
        printf("umm: section of %llu GiB failed (error %lu)\n",
               (unsigned long long)(sec_size >> 30), GetLastError());
        return -1;
    }
    backing = MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, sec_size);
    if (!backing) {
        printf("umm: backing view failed (error %lu)\n", GetLastError());
        CloseHandle(section);
        return -1;
    }
    void *ph = p_virtual_alloc2(GetCurrentProcess(), (void *)umin, umax - umin,
                                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, NULL, 0);
    if (ph != (void *)umin) {
        printf("umm: placeholder over 0x%llx-0x%llx failed (error %lu)\n",
               (unsigned long long)umin, (unsigned long long)umax, GetLastError());
        UnmapViewOfFile(backing);
        CloseHandle(section);
        return -1;
    }
    tab_entries = (umax - umin) >> PAGE_SHIFT;
    tab = VirtualAlloc(NULL, tab_entries * sizeof(uint32_t), MEM_RESERVE, PAGE_NOACCESS);
    tab_chunk = calloc((tab_entries + TAB_CHUNK - 1) / TAB_CHUNK, 1);
    committed = calloc(sec_size >> PAGE_SHIFT, 1);
    alias_n = calloc(sec_size >> PAGE_SHIFT, sizeof(uint16_t));
    rev = calloc(sec_size >> PAGE_SHIFT, sizeof(uint32_t));
    if (!tab || !tab_chunk || !committed || !alias_n || !rev) {
        puts("umm: page tables failed");
        return -1;
    }
    piece_add(umin, umax);
    span_insert_at(&anon, 0, (Span){anon_base, sec_size});
    ready = 1;
    working_set_floor();
    printf("umm: physical layer on: section %llu GiB (direct %llu GiB + arena %llu GiB), backing "
           "view %p, guest 0x%llx-0x%llx placeholders\n",
           (unsigned long long)(sec_size >> 30), (unsigned long long)(dmax >> 30),
           (unsigned long long)(ANON_SIZE >> 30), (void *)backing, (unsigned long long)umin,
           (unsigned long long)umax);
    return 0;
}

#else /* !_WIN32: not supported yet */
int umm_phys_init(uint64_t a, uint64_t b, uint64_t c) { (void)a; (void)b; (void)c; return -1; }
int umm_phys_ready(void) { return 0; }
int umm_phys_map(uint64_t a, uint64_t b, uint64_t c) { (void)a; (void)b; (void)c; return -1; }
void umm_phys_unmap(uint64_t a, uint64_t b) { (void)a; (void)b; }
int umm_phys_anon_alloc(uint64_t a, uint64_t *b) { (void)a; (void)b; return -1; }
void umm_phys_anon_free(uint64_t a, uint64_t b) { (void)a; (void)b; }
void umm_phys_zero(uint64_t a, uint64_t b) { (void)a; (void)b; }
uint8_t *umm_phys_backing(uint64_t a, uint64_t b) { (void)a; (void)b; return 0; }
int umm_phys_sec_of(uint64_t a, uint64_t *b) { (void)a; (void)b; return 0; }
unsigned umm_phys_alias_count(uint64_t a) { (void)a; return 0; }
int umm_phys_aliases(uint64_t a, uint64_t *b, int c) { (void)a; (void)b; (void)c; return 0; }
int umm_phys_any_alias(void) { return 0; }
int umm_phys_fault_retry(uint64_t a, int b) { (void)a; (void)b; return 0; }
void umm_phys_report(void) {}
uint64_t umm_phys_committed(void) { return 0; }
#endif
