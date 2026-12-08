// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Memory watcher: which guest memory CPU and GPU really share (see memwatch.h). */
#include "memwatch.h"
#include "memmap_log.h"
#include "runtime.h"
#include "common/file_util.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

/* 64 KiB blocks. */
#define MW_BLOCK_SHIFT 16
/* 512 Ki blocks = 32 GiB of touched memory. */
#define MW_TABLE_BITS 19
#define MW_TABLE_SIZE (1u << MW_TABLE_BITS)
/* Linear probes before a block is dropped. */
#define MW_MAX_PROBE 64
/* 256 MiB: larger ranges are cut. */
#define MW_MAX_BLOCKS_PER_CALL 4096
/* Summary per 4 GiB region of the guest address space (the first 256 GiB). */
#define MW_REGIONS 64
/* First-write sites listed per class. */
#define MW_TOP_SITES 10

/* Counters of one 64 KiB block. */
typedef struct {
    /* Block index + 1; 0 = empty slot. */
    volatile LONG64 key;
    /* CPU write faults. */
    volatile LONG cpu_wr;
    /* CPU read faults. */
    volatile LONG cpu_rd;
    /* GPU read accesses (bindings, textures). */
    volatile LONG gpu_rd;
    /* GPU write accesses (storage, render targets). */
    volatile LONG gpu_wr;
    /* CPU -> GPU copies touching the block. */
    volatile LONG up_n;
    /* GPU -> CPU copies touching the block. */
    volatile LONG dn_n;
    /* Bit per MEMWATCH_UP_*. */
    volatile LONG up_kinds;
    volatile LONG pad;
    volatile LONG64 up_bytes;
    volatile LONG64 dn_bytes;
    /* First CPU instruction that wrote the block (fault). */
    volatile LONG64 first_wr_rip;
    volatile LONG64 last_wr_rip;
} MwBlock;

/* How CPU and GPU use a block (the report's classes). */
enum {
    /* GPU writes, the CPU never touches it: VRAM only. */
    MW_GPU_ONLY,
    /* GPU reads, copied from the CPU at most once: VRAM after the first upload. */
    MW_GPU_STATIC,
    /* CPU writes / re-copied, GPU reads, never read back: the GPU could read it in place. */
    MW_UPLOAD,
    /* Both write it. */
    MW_SHARED_WRITE,
    /* GPU writes, CPU reads (faults or copies back). */
    MW_SHARED_READBACK,
    /* Copied to the GPU, no GPU access recorded. */
    MW_COPIED_UNUSED,
    /* CPU faults only (pages once used by the GPU). */
    MW_CPU_ONLY,
    MW_NUM_CLASSES
};
static const char *const kClassName[MW_NUM_CLASSES] = {
    "gpu-only",        "gpu-static",    "upload",   "shared-write",
    "shared-readback", "copied-unused", "cpu-only",
};

/* A block's first-write site with the block's class (sorted to count blocks per site). */
typedef struct {
    uint64_t rip;
    int cls;
} MwSite;

/* A first-write site and how many blocks of one class it wrote first. */
typedef struct {
    uint64_t rip;
    unsigned blocks;
} MwSiteCount;

/* Totals of one report: per class, per region and class, and the first-write sites. */
typedef struct {
    unsigned long long blocks[MW_NUM_CLASSES], up[MW_NUM_CLASSES], dn[MW_NUM_CLASSES],
        cpu_wr[MW_NUM_CLASSES];
    unsigned region_blocks[MW_REGIONS][MW_NUM_CLASSES];
    MwSite *sites;
    size_t num_sites, total;
} MwTotals;

/* Called for each touched block of a range, with the bytes of the range in that block. */
typedef void (*MwBlockVisit)(MwBlock *b, uint64_t bytes, void *context);

/* The block table (open addressing on the block index). */
static MwBlock *s_table;
/* -1 until memwatch_enabled decided, then 0 or 1. */
static volatile int s_enabled = -1;
/* Blocks not recorded: table full / probe limit. */
static volatile LONG s_dropped;
/* Ranges cut at MW_MAX_BLOCKS_PER_CALL. */
static volatile LONG s_cut;
/* One report at a time (periodic thread and exit). */
static SRWLOCK s_report_lock = SRWLOCK_INIT;
/* The TSV file the report writes. */
static char s_path[1100];
/* When the watcher started (report heading). */
static DWORD s_start_ms;
static INIT_ONCE s_init_once = INIT_ONCE_STATIC_INIT;

/* The block of `index`, created when `create` and absent; NULL when not found or the table is full
 * (counted in s_dropped when creating). */
static MwBlock *mw_find(uint64_t index, int create)
{
    const uint64_t key = index + 1;
    uint64_t h = (index * 0x9E3779B97F4A7C15ull) >> (64 - MW_TABLE_BITS);
    for (unsigned probe = 0; probe < MW_MAX_PROBE; ++probe) {
        MwBlock *b = &s_table[(h + probe) & (MW_TABLE_SIZE - 1)];
        const LONG64 k = b->key;
        if ((uint64_t)k == key)
            return b;
        if (k == 0) {
            if (!create)
                return NULL;
            const LONG64 prev = InterlockedCompareExchange64(&b->key, (LONG64)key, 0);
            if (prev == 0 || (uint64_t)prev == key)
                return b;
        }
    }
    if (create)
        InterlockedIncrement(&s_dropped);
    return NULL;
}

/* Calls `visit` for every block of [addr, addr + size) (size 0 counts as 1 byte) with the
 * overlapping byte count; at most MW_MAX_BLOCKS_PER_CALL blocks (counted in s_cut when cut). */
static void mw_for_blocks(uint64_t addr, uint64_t size, MwBlockVisit visit, void *context)
{
    const uint64_t start = addr, end = addr + (size ? size : 1);
    uint64_t first = start >> MW_BLOCK_SHIFT, last = (end - 1) >> MW_BLOCK_SHIFT;
    if (last - first >= MW_MAX_BLOCKS_PER_CALL) {
        last = first + MW_MAX_BLOCKS_PER_CALL - 1;
        InterlockedIncrement(&s_cut);
    }
    for (uint64_t i = first; i <= last; ++i) {
        MwBlock *b = mw_find(i, 1);
        if (!b)
            continue;
        const uint64_t b0 = i << MW_BLOCK_SHIFT, b1 = b0 + (1ull << MW_BLOCK_SHIFT);
        const uint64_t bytes = (end < b1 ? end : b1) - (start > b0 ? start : b0);
        visit(b, bytes, context);
    }
}

/* mw_for_blocks visitor: one GPU read or write (`context` points at is_write). */
static void count_gpu_access(MwBlock *b, uint64_t bytes, void *context)
{
    (void)bytes;
    if (*(const int *)context)
        InterlockedIncrement(&b->gpu_wr);
    else
        InterlockedIncrement(&b->gpu_rd);
}

/* mw_for_blocks visitor: one CPU -> GPU copy of `bytes` (`context` points at its MEMWATCH_UP_* kind). */
static void count_copy_to_gpu(MwBlock *b, uint64_t bytes, void *context)
{
    const int kind = *(const int *)context;
    InterlockedIncrement(&b->up_n);
    InterlockedAdd64(&b->up_bytes, (LONG64)bytes);
    if (!(b->up_kinds & (1L << kind)))
        InterlockedOr(&b->up_kinds, 1L << kind);
}

/* mw_for_blocks visitor: one GPU -> CPU copy of `bytes`. */
static void count_copy_to_cpu(MwBlock *b, uint64_t bytes, void *context)
{
    (void)context;
    InterlockedIncrement(&b->dn_n);
    InterlockedAdd64(&b->dn_bytes, (LONG64)bytes);
}

/* The class of a block from its counters (first matching rule wins). */
static int mw_classify(const MwBlock *b)
{
    const int gpu_access = b->gpu_rd || b->gpu_wr;
    if (b->gpu_wr && (b->cpu_rd || b->dn_n))
        return MW_SHARED_READBACK;
    if (b->gpu_wr && b->cpu_wr)
        return MW_SHARED_WRITE;
    if (b->gpu_wr)
        return MW_GPU_ONLY;
    if (b->gpu_rd && (b->cpu_wr || b->up_n > 1))
        return MW_UPLOAD;
    if (b->gpu_rd)
        return MW_GPU_STATIC;
    if (!gpu_access && b->up_n)
        return MW_COPIED_UNUSED;
    return MW_CPU_ONLY;
}

/* `pc` as "eboot+0x..." inside eboot.bin, "0x..." elsewhere, "-" for 0. */
static void mw_format_pc(uint64_t pc, char *out, size_t n)
{
    const uint64_t base = orbis_eboot_base(), size = orbis_eboot_size();
    if (!pc)
        snprintf(out, n, "-");
    else if (base && pc >= base && pc < base + size)
        snprintf(out, n, "eboot+0x%llx", (unsigned long long)(pc - base));
    else
        snprintf(out, n, "0x%llx", (unsigned long long)pc);
}

/* qsort order: by class, then by site. */
static int mw_site_cmp(const void *a, const void *b)
{
    const MwSite *x = (const MwSite *)a, *y = (const MwSite *)b;
    if (x->cls != y->cls)
        return x->cls < y->cls ? -1 : 1;
    return x->rip < y->rip ? -1 : x->rip > y->rip ? 1 : 0;
}

/* qsort order: most blocks first. */
static int mw_count_cmp(const void *a, const void *b)
{
    const MwSiteCount *x = (const MwSiteCount *)a, *y = (const MwSiteCount *)b;
    return x->blocks < y->blocks ? 1 : x->blocks > y->blocks ? -1 : 0;
}

/* The upload paths of a block as letters (B buffer, S stream, R ring, I image; "-" for none). */
static void format_up_paths(LONG kinds, char out[8])
{
    int p = 0;
    if (kinds & (1 << MEMWATCH_UP_BUFFER))
        out[p++] = 'B';
    if (kinds & (1 << MEMWATCH_UP_STREAM))
        out[p++] = 'S';
    if (kinds & (1 << MEMWATCH_UP_RING))
        out[p++] = 'R';
    if (kinds & (1 << MEMWATCH_UP_IMAGE))
        out[p++] = 'I';
    if (!p)
        out[p++] = '-';
    out[p] = 0;
}

/* The TSV heading line. */
static void write_header(FILE *f)
{
    fprintf(f, "block\tregion_4g\tclass\tcpu_write_faults\tcpu_read_faults\tgpu_reads\tgpu_writes\t"
               "up_bytes\tup_copies\tup_paths\tdown_bytes\tdown_copies\tfirst_write_site\tlast_"
               "write_site\t"
               "mapping\tmapping_len\tmem_type\talloc_site\n");
}

/* One TSV row: the block's counters, first and last write sites, and the guest mapping that holds
 * it (memmap_log: start, length, memory type, allocating code) or "-". */
static void write_block_row(FILE *f, const MwBlock *b, uint64_t addr, unsigned region, int cls)
{
    char first[48], last[48], alloc[48] = "-", paths[8];
    mw_format_pc((uint64_t)b->first_wr_rip, first, sizeof(first));
    mw_format_pc((uint64_t)b->last_wr_rip, last, sizeof(last));
    uint64_t map_addr = 0, map_len = 0, caller = 0;
    uint32_t mem_type = 0, nonmain = 0;
    const int mapped =
        memmap_lookup_mapping(addr, &map_addr, &map_len, &mem_type, &caller, &nonmain);
    if (mapped) {
        if (nonmain)
            snprintf(alloc, sizeof(alloc), "0x%llx", (unsigned long long)caller);
        else
            snprintf(alloc, sizeof(alloc), "eboot+0x%llx", (unsigned long long)caller);
    }
    format_up_paths(b->up_kinds, paths);
    fprintf(f, "0x%llx\t0x%x\t%s\t%ld\t%ld\t%ld\t%ld\t%lld\t%ld\t%s\t%lld\t%ld\t%s\t%s\t",
            (unsigned long long)addr, region, kClassName[cls], b->cpu_wr, b->cpu_rd, b->gpu_rd,
            b->gpu_wr, (long long)b->up_bytes, b->up_n, paths, (long long)b->dn_bytes, b->dn_n,
            first, last);
    if (mapped)
        fprintf(f, "0x%llx\t0x%llx\t%u\t%s\n", (unsigned long long)map_addr,
                (unsigned long long)map_len, mem_type, alloc);
    else
        fprintf(f, "-\t-\t-\t-\n");
}

/* Adds one block to the totals (and its first-write site, when it has one and `t->sites` exists). */
static void add_to_totals(MwTotals *t, const MwBlock *b, unsigned region, int cls)
{
    ++t->total;
    t->blocks[cls]++;
    t->up[cls] += (unsigned long long)b->up_bytes;
    t->dn[cls] += (unsigned long long)b->dn_bytes;
    t->cpu_wr[cls] += (unsigned long long)b->cpu_wr;
    if (region < MW_REGIONS)
        t->region_blocks[region][cls]++;
    if (t->sites && b->first_wr_rip) {
        t->sites[t->num_sites].rip = (uint64_t)b->first_wr_rip;
        t->sites[t->num_sites].cls = cls;
        ++t->num_sites;
    }
}

/* Walks the table: a TSV row per block into `f` (when open) and the totals. */
static void scan_blocks(FILE *f, MwTotals *t)
{
    for (unsigned i = 0; i < MW_TABLE_SIZE; ++i) {
        const MwBlock *b = &s_table[i];
        if (!b->key)
            continue;
        const uint64_t addr = (uint64_t)(b->key - 1) << MW_BLOCK_SHIFT;
        const int cls = mw_classify(b);
        const unsigned region = (unsigned)(addr >> 32);
        add_to_totals(t, b, region, cls);
        if (f)
            write_block_row(f, b, addr, region, cls);
    }
}

/* "Memwatch (N s): ..." and one line per class with its blocks, MiB copied each way and CPU write
 * faults. */
static void print_class_summary(const MwTotals *t)
{
    const double mib = 1.0 / (1024.0 * 1024.0);
    printf("Memwatch (%lu s): %zu blocks of 64 KiB (%.0f MiB) touched; table drops %ld, ranges cut "
           "%ld; file %s\n",
           (unsigned long)((GetTickCount() - s_start_ms) / 1000), t->total,
           t->total * 64.0 / 1024.0, s_dropped, s_cut, s_path);
    for (int c = 0; c < MW_NUM_CLASSES; ++c) {
        if (!t->blocks[c])
            continue;
        printf("Memwatch:   %-16s %7llu blocks %8.0f MiB  copied to GPU %9.1f MiB  back to CPU "
               "%8.1f MiB  CPU write faults %llu\n",
               kClassName[c], t->blocks[c], t->blocks[c] * 64.0 / 1024.0, t->up[c] * mib,
               t->dn[c] * mib, t->cpu_wr[c]);
    }
}

/* One line per 4 GiB region with blocks: its MiB in total and per class. */
static void print_region_summary(const MwTotals *t)
{
    for (unsigned r = 0; r < MW_REGIONS; ++r) {
        unsigned sum = 0;
        for (int c = 0; c < MW_NUM_CLASSES; ++c)
            sum += t->region_blocks[r][c];
        if (!sum)
            continue;
        char line[512];
        int n = snprintf(line, sizeof(line), "Memwatch:   region 0x%02x0000_0000: %6.0f MiB:", r,
                         sum * 64.0 / 1024.0);
        for (int c = 0; c < MW_NUM_CLASSES && n < (int)sizeof(line) - 40; ++c) {
            if (t->region_blocks[r][c])
                n += snprintf(line + n, sizeof(line) - n, " %s %.0f", kClassName[c],
                              t->region_blocks[r][c] * 64.0 / 1024.0);
        }
        printf("%s\n", line);
    }
}

/* Counts the blocks per site in sites[*i...] while the class stays `cls` (sorted by class, then
 * site) into `counts`; advances *i past them. Returns the number of sites. */
static size_t count_sites_of_class(const MwSite *sites, size_t num_sites, size_t *i, int cls,
                                   MwSiteCount *counts)
{
    size_t n = 0;
    while (*i < num_sites && sites[*i].cls == cls) {
        const uint64_t rip = sites[*i].rip;
        unsigned blocks = 0;
        while (*i < num_sites && sites[*i].cls == cls && sites[*i].rip == rip) {
            ++blocks;
            ++*i;
        }
        counts[n].rip = rip;
        counts[n].blocks = blocks;
        ++n;
    }
    return n;
}

/* Per class, the game code that wrote its blocks first (top MW_TOP_SITES by blocks): the code to
 * match the classes with. Sorts `t->sites`. */
static void print_first_write_sites(MwTotals *t)
{
    if (!t->sites || !t->num_sites)
        return;
    qsort(t->sites, t->num_sites, sizeof(MwSite), mw_site_cmp);
    MwSiteCount *counts = (MwSiteCount *)malloc(sizeof(MwSiteCount) * t->num_sites);
    size_t i = 0;
    while (counts && i < t->num_sites) {
        const int cls = t->sites[i].cls;
        const size_t n = count_sites_of_class(t->sites, t->num_sites, &i, cls, counts);
        qsort(counts, n, sizeof(MwSiteCount), mw_count_cmp);
        char line[1024];
        int len =
            snprintf(line, sizeof(line), "Memwatch:   %s first-write sites:", kClassName[cls]);
        for (size_t k = 0; k < n && k < MW_TOP_SITES && len < (int)sizeof(line) - 64; ++k) {
            char pc[48];
            mw_format_pc(counts[k].rip, pc, sizeof(pc));
            len +=
                snprintf(line + len, sizeof(line) - len, " %s (%u blocks)", pc, counts[k].blocks);
        }
        printf("%s\n", line);
    }
    free(counts);
}

/* Periodic report thread: every ORBIS_MEMWATCH_S seconds (default 30; 0 = only at exit). */
static DWORD WINAPI mw_thread(LPVOID unused)
{
    (void)unused;
    const char *e = getenv("ORBIS_MEMWATCH_S");
    DWORD period = e && *e ? (DWORD)strtoul(e, NULL, 10) : 30u;
    if (period == 0)
        return 0;
    for (;;) {
        Sleep(period * 1000u);
        memwatch_report();
    }
}

/* atexit: the final report. */
static void mw_exit(void)
{
    memwatch_report();
}

/* Allocates the table, picks the file (ORBIS_MEMWATCH_FILE, default <logs>/memwatch.tsv) and
 * starts the report thread and the exit report. The watcher stays off when the table cannot be
 * allocated. */
static void mw_init(void)
{
    s_table = (MwBlock *)VirtualAlloc(NULL, sizeof(MwBlock) * (size_t)MW_TABLE_SIZE,
                                      MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!s_table) {
        printf("Memwatch: table allocation failed, off\n");
        return;
    }
    const char *path = getenv("ORBIS_MEMWATCH_FILE");
    if (path && *path) {
        snprintf(s_path, sizeof(s_path), "%s", path);
    } else {
        const char *logs_dir = orbis_logs_dir();
        orbis_ensure_dir(logs_dir);
        snprintf(s_path, sizeof(s_path), "%s\\memwatch.tsv", logs_dir);
    }
    s_start_ms = GetTickCount();
    atexit(mw_exit);
    CreateThread(NULL, 0, mw_thread, NULL, 0, NULL);
    printf("Memwatch: on (64 KiB blocks, report every %s s and at exit to %s)\n",
           getenv("ORBIS_MEMWATCH_S") ? getenv("ORBIS_MEMWATCH_S") : "30", s_path);
    fflush(stdout);
}

/* InitOnceExecuteOnce callback: ORBIS_MEMWATCH=1 starts the watcher. */
static BOOL CALLBACK mw_init_once(PINIT_ONCE once, PVOID param, PVOID *context)
{
    (void)once;
    (void)param;
    (void)context;
    const char *e = getenv("ORBIS_MEMWATCH");
    const int on = e && e[0] == '1';
    if (on)
        mw_init();
    s_enabled = on && s_table != NULL;
    return TRUE;
}

int memwatch_enabled(void)
{
    if (s_enabled < 0)
        InitOnceExecuteOnce(&s_init_once, mw_init_once, NULL, NULL);
    return s_enabled;
}

void memwatch_cpu_fault(uint64_t addr, int is_write, uint64_t rip)
{
    if (s_enabled <= 0)
        return;
    MwBlock *b = mw_find(addr >> MW_BLOCK_SHIFT, 1);
    if (!b)
        return;
    if (is_write) {
        InterlockedIncrement(&b->cpu_wr);
        InterlockedCompareExchange64(&b->first_wr_rip, (LONG64)rip, 0);
        b->last_wr_rip = (LONG64)rip;
    } else {
        InterlockedIncrement(&b->cpu_rd);
    }
}

void memwatch_gpu_access(uint64_t addr, uint64_t size, int is_write)
{
    if (s_enabled <= 0 || !addr)
        return;
    mw_for_blocks(addr, size, count_gpu_access, &is_write);
}

void memwatch_copy_to_gpu(uint64_t addr, uint64_t size, int kind)
{
    if (s_enabled <= 0 || !addr || !size)
        return;
    mw_for_blocks(addr, size, count_copy_to_gpu, &kind);
}

void memwatch_copy_to_cpu(uint64_t addr, uint64_t size)
{
    if (s_enabled <= 0 || !addr || !size)
        return;
    mw_for_blocks(addr, size, count_copy_to_cpu, NULL);
}

void memwatch_report(void)
{
    if (s_enabled <= 0)
        return;
    AcquireSRWLockExclusive(&s_report_lock);
    FILE *f = fopen(s_path, "w");
    if (f)
        write_header(f);
    MwTotals t;
    memset(&t, 0, sizeof(t));
    t.sites = (MwSite *)malloc(sizeof(MwSite) * MW_TABLE_SIZE);
    scan_blocks(f, &t);
    if (f)
        fclose(f);
    print_class_summary(&t);
    print_region_summary(&t);
    print_first_write_sites(&t);
    free(t.sites);
    fflush(stdout);
    ReleaseSRWLockExclusive(&s_report_lock);
}
