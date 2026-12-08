// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* libkernel: PS4 virtual memory - the direct (physical) pool, flexible memory, mappings,
 * queries.
 *
 * Design (orbisport 2026-11-30, unified memory, physical layer): the PS4 user range
 * [64 GiB, 1008 GiB) is one placeholder reservation. All guest memory is one pagefile-backed
 * section (runtime/umm/umm_phys.c): direct memory at its physical address, flexible memory in an
 * anonymous arena after it. A mapping is a view of the section placed at its guest address, so
 * two mappings of one physical range share storage, and unmapped direct memory keeps its contents
 * while it stays allocated. A second, always read/write view of the whole section (the backing
 * view) is how the emulator reads and writes guest bytes past page protection. Guest addresses
 * stay below 1 TiB: GPU descriptors hold 40-bit addresses. Semantics (flags, errors, query layout)
 * follow SpartanPort's runtime_memory.c.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kthread.h"
#include "common/orbis_export.h"
#include "common/bytes.h"
#include "runtime/runtime.h"
#include "runtime/memmap_log.h"
#include "runtime/umm/umm_phys.h"
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <sys/mman.h>
#endif

ORBIS_ORIGIN("adapted:spartanport")

/* PS4 kernel page: 16 KiB. */
#define PAGE 0x4000ULL
/* The PS4 user range [64 GiB, 1008 GiB). */
#define USER_MIN 0x1000000000ULL
#define USER_MAX 0xFC00000000ULL
/* Memory pool granularity: pages committed in 64 KiB, reservations in 2 MiB. */
#define POOL_PAGE    0x10000ULL
#define POOL_RESERVE 0x200000ULL
/* The default direct memory size in MiB (SpartanPort's), and the range ORBIS_DMEM_MB accepts. */
#define DEFAULT_DIRECT_MB 5056
#define MIN_DIRECT_MB     1024
#define MAX_DIRECT_MB     16384
/* PS4 protection bits: CPU read/write/exec, GPU read/write; every valid bit. */
#define PROT_CPU_READ  0x01
#define PROT_CPU_WRITE 0x02
#define PROT_CPU_EXEC  0x04
#define PROT_GPU_READ  0x10
#define PROT_GPU_WRITE 0x20
#define PROT_VALID     0x37
/* ELF segment flags, as host_protect takes them. */
#define ELF_X 1u
#define ELF_W 2u
#define ELF_R 4u
/* Memory type of pool pages (WC_GARLIC). */
#define TYPE_WC_GARLIC 3
/* Highest memory type sceKernelAllocateDirectMemory accepts. */
#define MAX_MEMORY_TYPE 10
/* Direct memory size: ORBIS_DMEM_MB (game profiles set it; TLOU needs exactly 4608), default 5056
 * as SpartanPort's runtime. Read once, at first use (after the game profile is applied). */
static uint64_t direct_size(void)
{
    static uint64_t size;
    if (!size) {
        const char *env = getenv("ORBIS_DMEM_MB");
        uint64_t mb = env ? strtoull(env, NULL, 10) : 0;
        size = (mb >= MIN_DIRECT_MB && mb <= MAX_DIRECT_MB ? mb : DEFAULT_DIRECT_MB) << 20;
    }
    return size;
}
#define DIRECT_SIZE direct_size()
/* The flexible memory budget. */
#define FLEXIBLE_SIZE (448ULL << 20)
/* orbisport (2026-11-02, Days Gone): 4096 ran out while UE4 commits/decommits pool pages during
 * loading (each commit splits a free block); freed pieces are now merged as well. */
#define MAX_BLOCKS 32768

/* sce errors this file returns: EINVAL (22), ENOMEM (12), EACCES (13), ENOSYS (78), and E_NOSPC,
 * whose value is errno 35 (EAGAIN on FreeBSD; FreeBSD's ENOSPC is 28), as it has always been. */
#define E_INVAL ((int32_t)0x80020016)
#define E_NOMEM ((int32_t)0x8002000C)
#define E_ACCES ((int32_t)0x8002000D)
#define E_NOSPC ((int32_t)0x80020023)
#define E_NOSYS ((int32_t)0x8002004E)
/* Mapping flags: at exactly this address; fail rather than replace a mapping there. */
#define MAP_FIXED        0x10
#define MAP_NO_OVERWRITE 0x80
/* POSIX mmap flags (FreeBSD): shared, anonymous. */
#define GUEST_MAP_SHARED 0x1
#define GUEST_MAP_ANON   0x1000
/* POSIX mmap errors (FreeBSD errno). */
#define GUEST_EBADF  9
#define GUEST_ENODEV 19

/* What backs a region: direct (physical) memory, flexible memory, or nothing (a reservation). */
enum {
    KIND_DIRECT = 1,
    KIND_FLEXIBLE = 2,
    KIND_RESERVED = 3
};

/* A guest mapping or reservation (the region table keeps them sorted and non-overlapping). */
typedef struct {
    uint64_t start, end;
    int kind, prot, type;
    uint64_t phys;
    char name[32];
} Vma;

/* An allocated piece of direct memory; pooled = memory pool space (free while pooled == 1). */
typedef struct {
    uint64_t start, size;
    int type;
    int pooled;
} Block;

/* SceKernelVirtualQueryInfo. */
typedef struct {
    uint64_t start, end, offset;
    int32_t protection, memory_type;
    uint32_t flags;
    char name[32];
} VirtualQueryInfo;
_Static_assert(sizeof(VirtualQueryInfo) == 72, "PS4 SceKernelVirtualQueryInfo layout");

/* Logs a memory call (memmap_log_call) only from the outermost guarded call: nested calls inside
 * batches, mmap and the named/release wrappers would otherwise add a second entry for the same
 * range. */
static void mm_log(const char *function, uint64_t addr, uint64_t length, uint32_t mem_type,
                   uint32_t prot, uint32_t flags, int32_t result, uint64_t out_addr,
                   uint64_t caller_pc)
{
    if (memmap_depth() <= 1)
        memmap_log_call(function, addr, length, mem_type, prot, flags, result, out_addr, caller_pc);
}

/* The region table. */
/* orbisport (2026-11-30, unified memory): the region table is a gap buffer: vma_capacity slots with
 * the vma_capacity - vma_count free ones kept together at logical position vma_gap. An insert or
 * removal moves only the entries between the previous edit and this one. As a plain sorted array
 * every map / unmap moved half the table (Spider-Man keeps ~97,000 regions: ~3.5 MB per change)
 * under the exclusive lock: 15-20% of the game's main thread, and the GPU threads waited for the
 * lock behind it (profile 20261130_214058). Entries are reached by logical index through VMA(i). */
static Vma *vma_buf;
static size_t vma_count, vma_capacity, vma_gap;

static inline size_t vma_phys(size_t i)
{
    return i < vma_gap ? i : i + (vma_capacity - vma_count);
}
#define VMA(i) (vma_buf[vma_phys(i)])

/* Moves the gap to logical position `to` (only the entries in between move). */
static void vma_move_gap(size_t to)
{
    const size_t gap = vma_capacity - vma_count;
    if (gap && to < vma_gap)
        memmove(vma_buf + to + gap, vma_buf + to, (vma_gap - to) * sizeof(Vma));
    else if (gap && to > vma_gap)
        memmove(vma_buf + vma_gap, vma_buf + vma_gap + gap, (to - vma_gap) * sizeof(Vma));
    vma_gap = to;
}

/* Doubles the table (the entries after the gap go to the end). 0, or -1 when out of memory. */
static int vma_grow(void)
{
    const size_t cap = vma_capacity ? vma_capacity * 2 : 256;
    Vma *grown = realloc(vma_buf, cap * sizeof(Vma));
    if (!grown)
        return -1;
    const size_t tail = vma_count - vma_gap; /* after the gap; it was at vma_capacity - tail */
    memmove(grown + cap - tail, grown + vma_capacity - tail, tail * sizeof(Vma));
    vma_buf = grown;
    vma_capacity = cap;
    return 0;
}

/* Inserts `v` at logical index i (room for it guaranteed by the caller). */
static void vma_insert_at(size_t i, Vma v)
{
    vma_move_gap(i);
    vma_buf[i] = v;
    vma_gap = i + 1;
    vma_count++;
}

/* Removes the entry at logical index i. */
static void vma_remove_at(size_t i)
{
    vma_move_gap(i + 1);
    vma_gap = i;
    vma_count--;
}
/* Allocated direct memory. */
static Block blocks[MAX_BLOCKS];
static int block_count;
/* Flexible memory mapped, and direct memory given to the memory pool. */
static uint64_t flexible_used;
static uint64_t pool_budget;
/* Direct memory as the section lays it out: the largest size ORBIS_DMEM_MB accepts, so the
 * section does not depend on when the game profile is applied (a SEC_RESERVE section costs
 * nothing until committed). Flexible memory comes from the arena after it. */
#define SECTION_DIRECT_MAX ((uint64_t)MAX_DIRECT_MB << 20)
#ifdef _WIN32
/* Guards the region table, the direct memory blocks and the pending GPU notifications. */
static SRWLOCK lock = SRWLOCK_INIT;

/* orbisport: ORBIS_MEM_LOCK_STATS=1 measures exclusive/shared lock wait & hold time per caller
 * and region_cache hit/miss rates (printed every 5 s). */
static int mem_lock_stats_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("ORBIS_MEM_LOCK_STATS");
        on = (env && env[0] == '1') ? 1 : 0;
        if (on)
            printf("Memory: lock stats on (ORBIS_MEM_LOCK_STATS=1)\n");
    }
    return on;
}

static inline uint64_t mem_qpc_ns(void)
{
    static double ns_per_tick = 0.0;
    if (ns_per_tick == 0.0) {
        LARGE_INTEGER freq;
        QueryPerformanceFrequency(&freq);
        ns_per_tick = 1e9 / (double)freq.QuadPart;
    }
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (uint64_t)((double)now.QuadPart * ns_per_tick);
}

#define MEM_LOCK_SITES 32
typedef struct {
    const char *name;
    volatile LONG64 calls;
    volatile LONG64 wait_ns;
    volatile LONG64 hold_ns;
    volatile LONG64 max_hold_ns;
} MemLockSite;

static MemLockSite g_excl_sites[MEM_LOCK_SITES];
static MemLockSite g_shared_sites[MEM_LOCK_SITES];
static volatile LONG64 g_rc_clamp_hit, g_rc_clamp_miss;
static volatile LONG64 g_rc_region_hit, g_rc_region_miss;
static volatile LONG64 g_mem_stats_last_ns;
static SRWLOCK g_mem_stats_lock = SRWLOCK_INIT;

static MemLockSite *mem_lock_site(MemLockSite *table, const char *name)
{
    for (int i = 0; i < MEM_LOCK_SITES; ++i) {
        const char *cur = table[i].name;
        if (cur == name)
            return &table[i];
        if (!cur) {
            if (!InterlockedCompareExchangePointer((void *volatile *)&table[i].name, (void *)name,
                                                   NULL))
                return &table[i];
            if (table[i].name == name)
                return &table[i];
        }
    }
    return &table[MEM_LOCK_SITES - 1];
}

static void mem_lock_maybe_report(uint64_t now_ns)
{
    uint64_t last = (uint64_t)g_mem_stats_last_ns;
    if (!last) {
        InterlockedCompareExchange64(&g_mem_stats_last_ns, (LONG64)now_ns, 0);
        return;
    }
    if (now_ns - last < 5000000000ULL)
        return;
    if (InterlockedCompareExchange64(&g_mem_stats_last_ns, (LONG64)now_ns, (LONG64)last) !=
        (LONG64)last)
        return;

    AcquireSRWLockExclusive(&g_mem_stats_lock);
    LONG64 ch = InterlockedExchange64(&g_rc_clamp_hit, 0);
    LONG64 cm = InterlockedExchange64(&g_rc_clamp_miss, 0);
    LONG64 rh = InterlockedExchange64(&g_rc_region_hit, 0);
    LONG64 rm = InterlockedExchange64(&g_rc_region_miss, 0);
    printf("MemLock stats (5 s): clamp hit %lld miss %lld, region hit %lld miss %lld\n",
           (long long)ch, (long long)cm, (long long)rh, (long long)rm);
    for (int kind = 0; kind < 2; ++kind) {
        MemLockSite *tbl = kind == 0 ? g_excl_sites : g_shared_sites;
        const char *label = kind == 0 ? "EXCL" : "SHRD";
        for (int i = 0; i < MEM_LOCK_SITES && tbl[i].name; ++i) {
            LONG64 calls = InterlockedExchange64(&tbl[i].calls, 0);
            LONG64 wns = InterlockedExchange64(&tbl[i].wait_ns, 0);
            LONG64 hns = InterlockedExchange64(&tbl[i].hold_ns, 0);
            LONG64 mns = InterlockedExchange64(&tbl[i].max_hold_ns, 0);
            if (!calls)
                continue;
            if (wns >= 500000 || hns >= 500000 || calls >= 1000) {
                printf("  %s %-30s calls %7lld  wait %6.2f ms  hold %6.2f ms  max %6.3f ms\n",
                       label, tbl[i].name, (long long)calls, (double)wns * 1e-6,
                       (double)hns * 1e-6, (double)mns * 1e-6);
            }
        }
    }
    fflush(stdout);
    ReleaseSRWLockExclusive(&g_mem_stats_lock);
}

static _Thread_local MemLockSite *tl_excl_site;
static _Thread_local uint64_t tl_excl_t0;
static _Thread_local MemLockSite *tl_shared_site;
static _Thread_local uint64_t tl_shared_t0;

/* orbisport (2026-11-30, unified memory): the lock is split three ways so the slow Windows view
 * calls of a change no longer block lookups. map_lock serializes changes (taken first by every
 * lock_take, never by queries); `lock` guards the region table (exclusive for edits, shared for
 * queries); view_lock guards the views and the physical layer's tables while a change works on
 * them with `lock` released (exclusive), and is taken shared by the queries that touch views
 * (runtime_memory_aliases, runtime_memory_gpu_protect). A change never waits for view_lock while
 * holding `lock`, and queries never take map_lock, so no cycle. Before: an unmap of thousands of
 * views (Spider-Man streaming) held `lock` for up to 4.4 s and every GPU-side lookup
 * (runtime_memory_clamp) waited behind it (profile 20261130_215413). */
static SRWLOCK map_lock = SRWLOCK_INIT;
static SRWLOCK view_lock = SRWLOCK_INIT;
static void host_work_run(void);
static size_t host_work_pending(void);

/* Takes the lock for a change. */
static void lock_take_from(const char *func)
{
    AcquireSRWLockExclusive(&map_lock);
    if (!mem_lock_stats_on()) {
        AcquireSRWLockExclusive(&lock);
        return;
    }
    uint64_t t0 = mem_qpc_ns();
    AcquireSRWLockExclusive(&lock);
    uint64_t t1 = mem_qpc_ns();
    MemLockSite *s = mem_lock_site(g_excl_sites, func);
    InterlockedIncrement64(&s->calls);
    InterlockedAdd64(&s->wait_ns, (LONG64)(t1 - t0));
    tl_excl_site = s;
    tl_excl_t0 = t1;
}

/* After a change's table edits: its deferred view work (unmaps) with `lock` released, under
 * view_lock; then the change ends (map_lock). */
static void change_finish(void)
{
    if (host_work_pending()) {
        AcquireSRWLockExclusive(&view_lock);
        host_work_run();
        ReleaseSRWLockExclusive(&view_lock);
    }
    ReleaseSRWLockExclusive(&map_lock);
}

/* Inside a change (lock_take held): lets queries in while the change works on views. */
static void writer_host_begin(void)
{
    ReleaseSRWLockExclusive(&lock);
    AcquireSRWLockExclusive(&view_lock);
    host_work_run();
}

/* Ends writer_host_begin: the table lock again. */
static void writer_host_end(void)
{
    ReleaseSRWLockExclusive(&view_lock);
    AcquireSRWLockExclusive(&lock);
}

/* Queries that touch views or the physical layer's tables hold view_lock shared too. */
static void view_read_take(void)
{
    AcquireSRWLockShared(&view_lock);
}

static void view_read_drop(void)
{
    ReleaseSRWLockShared(&view_lock);
}

/* Releases a change's lock. */
static void lock_drop(void)
{
    if (!mem_lock_stats_on()) {
        ReleaseSRWLockExclusive(&lock);
        change_finish();
        return;
    }
    MemLockSite *s = tl_excl_site;
    uint64_t t0 = tl_excl_t0;
    tl_excl_site = NULL;
    ReleaseSRWLockExclusive(&lock);
    change_finish();
    if (s) {
        uint64_t t1 = mem_qpc_ns();
        uint64_t dt = t1 - t0;
        InterlockedAdd64(&s->hold_ns, (LONG64)dt);
        LONG64 prev = s->max_hold_ns;
        while ((LONG64)dt > prev &&
               InterlockedCompareExchange64(&s->max_hold_ns, (LONG64)dt, prev) != prev)
            prev = s->max_hold_ns;
        mem_lock_maybe_report(t1);
    }
}

/* Queries (GPU library, per draw/copy) only read the region table: shared, so they never queue
 * behind each other or behind the guest's write-tracking faults (adapted from SpartanPort). */
static void read_take_from(const char *func)
{
    if (!mem_lock_stats_on()) {
        AcquireSRWLockShared(&lock);
        return;
    }
    uint64_t t0 = mem_qpc_ns();
    AcquireSRWLockShared(&lock);
    uint64_t t1 = mem_qpc_ns();
    MemLockSite *s = mem_lock_site(g_shared_sites, func);
    InterlockedIncrement64(&s->calls);
    InterlockedAdd64(&s->wait_ns, (LONG64)(t1 - t0));
    tl_shared_site = s;
    tl_shared_t0 = t1;
}

/* Releases a query's lock. */
static void read_drop(void)
{
    if (!mem_lock_stats_on()) {
        ReleaseSRWLockShared(&lock);
        return;
    }
    MemLockSite *s = tl_shared_site;
    uint64_t t0 = tl_shared_t0;
    tl_shared_site = NULL;
    ReleaseSRWLockShared(&lock);
    if (s) {
        uint64_t t1 = mem_qpc_ns();
        uint64_t dt = t1 - t0;
        InterlockedAdd64(&s->hold_ns, (LONG64)dt);
        LONG64 prev = s->max_hold_ns;
        while ((LONG64)dt > prev &&
               InterlockedCompareExchange64(&s->max_hold_ns, (LONG64)dt, prev) != prev)
            prev = s->max_hold_ns;
        mem_lock_maybe_report(t1);
    }
}

#define lock_take() lock_take_from(__func__)
#define read_take() read_take_from(__func__)
#else
#include <pthread.h>
/* POSIX: one mutex for changes and queries. */
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

/* Takes the lock for a change. */
static void lock_take(void)
{
    pthread_mutex_lock(&lock);
}

/* Releases a change's lock. */
static void lock_drop(void)
{
    pthread_mutex_unlock(&lock);
}

/* Takes the lock for a query. */
static void read_take(void)
{
    pthread_mutex_lock(&lock);
}

/* Releases a query's lock. */
static void read_drop(void)
{
    pthread_mutex_unlock(&lock);
}

/* One mutex: view work stays inside the change. */
static void writer_host_begin(void) {}
static void writer_host_end(void) {}
static void view_read_take(void) {}
static void view_read_drop(void) {}
#endif

/* ---- GPU library notifications (orbisport: adapted from SpartanPort's runtime_memory.c) ----
 * The video core keeps GPU copies of guest memory; it is told about every mapping and unmapping.
 * Notifications are queued under the lock and delivered after it is released. */
/* A GPU library callback for a guest range. */
typedef void (*GpuRange)(uintptr_t address, uint64_t size);
static GpuRange hook_map, hook_unmap;
/* What a pending notification says. */
enum {
    HOOK_MAP,
    HOOK_UNMAP
};

/* A notification waiting for the lock to be released. */
typedef struct {
    int kind;
    uint64_t address, size;
} PendingHook;

/* Pending notifications; the queue grows (a scene switch can remap hundreds of regions at once). */
static PendingHook *pending;
static int pending_count, pending_capacity;

/* Queues a map or unmap notification (nothing before the GPU library registers); STOP (exit 21)
 * when out of memory. Caller holds the lock. */
static void queue_hook(int kind, uint64_t address, uint64_t size)
{
    GpuRange hook = kind == HOOK_MAP ? hook_map : hook_unmap;
    if (!hook)
        return;
    if (pending_count == pending_capacity) {
        int capacity = pending_capacity ? pending_capacity * 2 : 256;
        PendingHook *grown = realloc(pending, (size_t)capacity * sizeof(*pending));
        if (!grown) {
            puts("STOP: out of memory for GPU hooks");
            exit(21);
        }
        pending = grown;
        pending_capacity = capacity;
    }
    pending[pending_count].kind = kind;
    pending[pending_count].address = address;
    pending[pending_count].size = size;
    pending_count++;
}

/* Delivers the pending notifications in order, each with the lock released. */
static void flush_hooks(void)
{
    for (;;) {
        lock_take();
        if (!pending_count) {
            lock_drop();
            return;
        }
        int kind = pending[0].kind;
        uint64_t address = pending[0].address, size = pending[0].size;
        memmove(pending, pending + 1, (size_t)--pending_count * sizeof(*pending));
        GpuRange hook = kind == HOOK_MAP ? hook_map : hook_unmap;
        lock_drop();
        if (hook)
            hook((uintptr_t)address, size);
    }
}

/* 1 when `v` is a power of two. */
static int power_of_two(uint64_t v)
{
    return v && !(v & (v - 1));
}

/* ---- host side ---- */
#ifdef _WIN32
/* Per-page write-backing locks, by 4 KiB page number modulo PAGE_LOCKS. */
#define PAGE_LOCKS 256
static SRWLOCK g_page_locks[PAGE_LOCKS];
static int use_page_locks_init = 0;
static int use_page_locks = 1;

/* ORBIS_WRITE_BACKING_LOCK=0 turns the per-page write-backing locks off (read once). */
static void check_page_locks_env(void)
{
    if (!use_page_locks_init) {
        const char *env = getenv("ORBIS_WRITE_BACKING_LOCK");
        if (env && env[0] == '0') {
            use_page_locks = 0;
            printf("Memory: ORBIS_WRITE_BACKING_LOCK=0 (per-page write-backing locks OFF)\n");
        }
        use_page_locks_init = 1;
    }
}

/* Takes the write-backing lock of a page (when page locks are on). */
static inline void page_lock_acquire(uint64_t page_addr)
{
    check_page_locks_env();
    if (use_page_locks) {
        size_t idx = (page_addr >> 12) & (PAGE_LOCKS - 1);
        AcquireSRWLockExclusive(&g_page_locks[idx]);
    }
}

/* Releases the write-backing lock of a page. */
static inline void page_lock_release(uint64_t page_addr)
{
    if (use_page_locks) {
        size_t idx = (page_addr >> 12) & (PAGE_LOCKS - 1);
        ReleaseSRWLockExclusive(&g_page_locks[idx]);
    }
}
#endif

/* Sets up the unified-memory physical layer (one section, the backing view, a placeholder over the
 * user range). There is no fallback: without it guest memory cannot be shared or backed. */
void memory_init(void)
{
#ifdef _WIN32
    check_page_locks_env();
    if (umm_phys_init(USER_MIN, USER_MAX, SECTION_DIRECT_MAX)) {
        puts("STOP: unified memory: the physical layer could not be set up");
        exit(21);
    }
#endif
}

/* The ELF-style flags for host_protect of a PS4 protection: CPU or GPU read -> R, CPU or GPU
 * write -> R+W, CPU exec -> R+X. */
static unsigned host_flags(int prot)
{
    return ((prot & (PROT_CPU_READ | PROT_GPU_READ)) ? ELF_R : 0) |
           ((prot & (PROT_CPU_WRITE | PROT_GPU_WRITE)) ? (ELF_R | ELF_W) : 0) |
           ((prot & PROT_CPU_EXEC) ? (ELF_R | ELF_X) : 0);
}

/* Maps section [sec_off, sec_off + size) at `address` and sets the guest protection. Direct memory:
 * sec_off is the physical address; flexible memory: its arena offset. 0, or -1. */
static int host_commit(uint64_t address, uint64_t size, int prot, uint64_t sec_off)
{
#ifdef _WIN32
    host_work_run(); /* no new view while an unmap is still pending */
    if (umm_phys_map(address, size, sec_off))
        return -1;
#else
    (void)sec_off;
    void *p = mmap((void *)address, size, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    if (p == MAP_FAILED)
        return -1;
#endif
    host_protect((void *)address, size, host_flags(prot));
    return 0;
}

/* Unmaps a mapping's views (the section keeps the data; ranges with no view are ignored). */
static void host_release(uint64_t address, uint64_t size)
{
#ifdef _WIN32
    umm_phys_unmap(address, size);
#else
    munmap((void *)address, size);
#endif
}

#ifdef _WIN32
/* View work of the current change deferred past its table edits (see map_lock): unmaps, and the
 * flexible arena pages freed after them. Touched only by the change holding map_lock. */
typedef struct {
    uint64_t a, b, phys;
    int flexible;
} HostWork;
static HostWork *host_work;
static size_t host_work_n, host_work_cap;

static size_t host_work_pending(void)
{
    return host_work_n;
}

/* Queues an unmap of [a, b); 0, or -1 when out of memory (the caller then does it at once). */
static int host_work_add(uint64_t a, uint64_t b, int flexible, uint64_t phys)
{
    if (host_work_n == host_work_cap) {
        size_t cap = host_work_cap ? host_work_cap * 2 : 64;
        HostWork *grown = realloc(host_work, cap * sizeof(*host_work));
        if (!grown)
            return -1;
        host_work = grown;
        host_work_cap = cap;
    }
    host_work[host_work_n++] = (HostWork){a, b, phys, flexible};
    return 0;
}

/* Does the queued view work, in order. Caller: the change, with `lock` held exclusively or
 * view_lock held exclusively. */
static void host_work_run(void)
{
    for (size_t i = 0; i < host_work_n; ++i) {
        host_release(host_work[i].a, host_work[i].b - host_work[i].a);
        if (host_work[i].flexible)
            umm_phys_anon_free(host_work[i].phys, host_work[i].b - host_work[i].a);
    }
    host_work_n = 0;
}
#endif

/* ---- region table (sorted, non-overlapping) ---- */

/* The index of the first region with end > address (vma_count when none). */
static size_t vma_index(uint64_t address)
{
    size_t lo = 0, hi = vma_count;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (VMA(mid).end <= address)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

/* orbisport (2026-11-08): bumped (under the lock) on every change of the region table, so
 * runtime_memory_region can keep a per-thread copy of the last region it found. */
static uint64_t vma_gen = 1;

/* orbisport (2026-11-30, unified memory): which range each recent change touched, so a per-thread
 * region cache drops only the regions a change overlaps. With one global generation, any map or
 * unmap anywhere (Spider-Man streams pages every frame) emptied every thread's cache, and the GPU
 * threads' lookups (runtime_memory_clamp, ~4M per 5 s) fell through to the lock and waited behind
 * the mapping thread. Seqlock entries: gen 0 while being written, the change's generation once
 * written. Written under the exclusive lock (one writer); read lock-free. */
#define VMA_CHANGE_RING 1024
static struct {
    uint64_t gen, start, end;
} vma_change_ring[VMA_CHANGE_RING];

/* Marks [start, end) of the region table changed (per-thread region caches revalidate it). Caller
 * holds the lock exclusively. */
static inline void vma_changed(uint64_t start, uint64_t end)
{
    const uint64_t g = __atomic_load_n(&vma_gen, __ATOMIC_RELAXED) + 1;
    __typeof__(&vma_change_ring[0]) e = &vma_change_ring[g & (VMA_CHANGE_RING - 1)];
    __atomic_store_n(&e->gen, 0, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __atomic_store_n(&e->start, start, __ATOMIC_RELAXED);
    __atomic_store_n(&e->end, end, __ATOMIC_RELAXED);
    __atomic_store_n(&e->gen, g, __ATOMIC_RELEASE);
    __atomic_store_n(&vma_gen, g, __ATOMIC_RELEASE);
}

/* Inserts a region at its sorted place (the table grows as needed). 0, or -1 when out of memory. */
static int vma_insert(Vma v)
{
    vma_changed(v.start, v.end);
    if (vma_count == vma_capacity && vma_grow())
        return -1;
    vma_insert_at(vma_index(v.start), v);
    return 0;
}

/* orbisport (2026-11-30): the physical-contents carry (phys_save_on_unmap / phys_restore_on_map,
 * ORBIS_PHYS_CARRY) is gone. Direct memory is shared storage now (umm_phys): an unmapped page keeps
 * its contents in the section and a later mapping of the same physical page sees them, as Marvel's
 * Spider-Man needs for the mip pages it moves inside its partially resident aperture. */

/* The GPU write tracking's own page protection, kept beside the guest's: defined with the page
 * bitmaps further down (track_note), used by unmapping and sceKernelMprotect. */
static int mprotect_compose_on(void);
static void track_forget(uint64_t address, uint64_t size);
static void protect_composed(uint64_t start, uint64_t end, unsigned guest);
/* Unified memory aliasing (defined with the GPU protection further down). */
static void alias_sync_range(uint64_t address, uint64_t size);
static void alias_sync_page(uint64_t page);
static int alias_collect_others(uint64_t address, uint64_t size, uint64_t *out, int max);

/* Removes [start, end) from the table, splitting regions it cuts; unmaps the views and drops the
 * GPU tracking's wishes for them. Direct memory keeps its contents (the physical pages stay
 * allocated); the arena pages of flexible memory are zeroed and freed. */
static void drop_range(uint64_t start, uint64_t end)
{
    vma_changed(start, end);
    size_t i = vma_index(start);
    while (i < vma_count && VMA(i).start < end) {
        Vma v = VMA(i);
        uint64_t a = v.start > start ? v.start : start, b = v.end < end ? v.end : end;
        /* Aliases elsewhere may have been restricted by this range's tracking wishes. */
#ifdef _WIN32
        /* No aliasing anywhere (the common case): the views are unmapped after the table edits,
         * with the table lock released (change_finish / writer_host_begin). */
        if (!umm_phys_any_alias() &&
            !host_work_add(a, b, v.kind == KIND_FLEXIBLE, v.phys + (a - v.start))) {
            queue_hook(HOOK_UNMAP, a, b - a);
            track_forget(a, b - a);
            if (v.kind == KIND_FLEXIBLE)
                flexible_used -= b - a;
        } else
#endif
        {
            uint64_t others[256];
            const int n_others =
                v.kind == KIND_DIRECT ? alias_collect_others(a, b - a, others, 256) : 0;
            queue_hook(HOOK_UNMAP, a, b - a);
#ifdef _WIN32
            host_work_run(); /* earlier deferred unmaps first, in order */
#endif
            host_release(a, b - a);
            track_forget(a, b - a);
            for (int k = 0; k < n_others; ++k)
                alias_sync_page(others[k]);
            if (v.kind == KIND_FLEXIBLE) {
                flexible_used -= b - a;
#ifdef _WIN32
                umm_phys_anon_free(v.phys + (a - v.start), b - a);
#endif
            }
        }
        vma_remove_at(i);
        if (v.start < a) {
            Vma left = v;
            left.end = a;
            vma_insert(left);
            i++;
        }
        if (b < v.end) {
            Vma right = v;
            right.start = b;
            right.phys += b - v.start;
            vma_insert(right);
            i++;
        }
    }
}

/* 1 when any region overlaps [start, end). */
static int overlaps(uint64_t start, uint64_t end)
{
    size_t i = vma_index(start);
    return i < vma_count && VMA(i).start < end;
}

/* The first free, aligned guest range of `size` at or after `hint` (at least USER_MIN), or 0. */
static uint64_t find_free(uint64_t hint, uint64_t size, uint64_t alignment)
{
    uint64_t at = align_up(hint < USER_MIN ? USER_MIN : hint, alignment);
    for (size_t i = vma_index(at); at + size <= USER_MAX; ++i) {
        if (i == vma_count || VMA(i).start >= at + size)
            return at;
        at = align_up(VMA(i).end, alignment);
    }
    return 0;
}

#ifdef _WIN32
/* orbisport (2026-11-30, measurement): mapping churn per 5 s ("UMM views" line): Windows view calls
 * (umm_phys_take_view_stats), sceKernelBatchMap batches, and MAP_FIXED maps that change nothing
 * (the same physical memory and protection already mapped there). */
static volatile LONG64 bm_calls, bm_entries, bm_direct, bm_unmaps, bm_protects, bm_other, bm_ns,
    bm_max_ns, bm_max_entries;
static volatile LONG64 fixed_redundant, fixed_over_mapped, maps_direct;

static uint64_t mem_now_ns(void)
{
    static LARGE_INTEGER f;
    LARGE_INTEGER n;
    if (!f.QuadPart)
        QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&n);
    return (uint64_t)((double)n.QuadPart * 1e9 / (double)f.QuadPart);
}

/* orbisport: reports private memory breakdown every 30 s when ORBIS_UMM_VIEW_STATS=1, splitting
 * into C/C++ heaps (HeapSummary) and private allocations outside them (VirtualQuery over the
 * process, skipping the guest range), listing the largest allocations and their growth. */
typedef struct {
    DWORD cb;
    SIZE_T cbAllocated, cbCommitted, cbReserved, cbMaxReserve;
} OrbisHeapSummary;

static void ram_breakdown(void)
{
    typedef BOOL(WINAPI * HeapSummaryFn)(HANDLE, DWORD, OrbisHeapSummary *);
    static HeapSummaryFn heap_summary;
    static int looked_up;
    if (!looked_up) {
        heap_summary = (HeapSummaryFn)(void *)GetProcAddress(GetModuleHandleW(L"kernel32.dll"),
                                                             "HeapSummary");
        looked_up = 1;
    }
    HANDLE heaps[64];
    DWORD nh = GetProcessHeaps(64, heaps);
    if (nh > 64)
        nh = 64;
    unsigned long long heap_comm = 0, heap_alloc = 0;
    for (DWORD i = 0; heap_summary && i < nh; ++i) {
        OrbisHeapSummary hs = {.cb = sizeof(hs)};
        if (heap_summary(heaps[i], 0, &hs)) {
            heap_comm += hs.cbCommitted;
            heap_alloc += hs.cbAllocated;
        }
    }
    /* Private committed memory by allocation base. */
    enum { TOP = 10, KEEP = 64 };
    typedef struct {
        uintptr_t base;
        unsigned long long bytes;
    } Alloc;
    static Alloc prev[KEEP];
    static int nprev;
    Alloc top[KEEP];
    int ntop = 0;
    unsigned long long total = 0, n_allocs = 0, in_heaps_guess = 0;
    uintptr_t cur_base = 0;
    unsigned long long cur_bytes = 0;
    const uintptr_t guest_lo = 0x1000000000ull, guest_hi = 0xfc00000000ull;
    MEMORY_BASIC_INFORMATION mbi;
    uintptr_t a = 0x10000;
    const uintptr_t a_end = 0x7ffffffeffffull;
    while (a < a_end) {
        if (a >= guest_lo && a < guest_hi) {
            a = guest_hi;
            continue;
        }
        if (!VirtualQuery((void *)a, &mbi, sizeof(mbi)))
            break;
        const uintptr_t next = (uintptr_t)mbi.BaseAddress + mbi.RegionSize;
        if (mbi.State == MEM_COMMIT && mbi.Type == MEM_PRIVATE) {
            const uintptr_t base = (uintptr_t)mbi.AllocationBase;
            if (base != cur_base) {
                if (cur_bytes) {
                    /* finish the previous allocation */
                    int slot = ntop < KEEP ? ntop++ : -1;
                    if (slot < 0) {
                        int smallest = 0;
                        for (int k = 1; k < KEEP; ++k)
                            if (top[k].bytes < top[smallest].bytes)
                                smallest = k;
                        if (top[smallest].bytes < cur_bytes)
                            slot = smallest;
                    }
                    if (slot >= 0)
                        top[slot] = (Alloc){cur_base, cur_bytes};
                    ++n_allocs;
                }
                cur_base = base;
                cur_bytes = 0;
                for (DWORD h = 0; h < nh; ++h)
                    if ((uintptr_t)heaps[h] == base)
                        in_heaps_guess += 0; /* heap segments are counted by HeapSummary */
            }
            cur_bytes += mbi.RegionSize;
            total += mbi.RegionSize;
        }
        if (next <= a)
            break;
        a = next;
    }
    if (cur_bytes) {
        if (ntop < KEEP)
            top[ntop++] = (Alloc){cur_base, cur_bytes};
        ++n_allocs;
    }
    (void)in_heaps_guess;
    /* largest first */
    for (int i = 0; i < ntop; ++i)
        for (int j = i + 1; j < ntop; ++j)
            if (top[j].bytes > top[i].bytes) {
                Alloc t = top[i];
                top[i] = top[j];
                top[j] = t;
            }
    char list[1400];
    int at = 0;
    for (int i = 0; i < ntop && i < TOP && at < (int)sizeof(list) - 96; ++i) {
        long long delta = (long long)top[i].bytes;
        int seen = 0;
        for (int k = 0; k < nprev; ++k)
            if (prev[k].base == top[i].base) {
                delta = (long long)top[i].bytes - (long long)prev[k].bytes;
                seen = 1;
                break;
            }
        int is_heap = 0;
        for (DWORD h = 0; h < nh; ++h)
            if ((uintptr_t)heaps[h] == top[i].base)
                is_heap = 1;
        at += snprintf(list + at, sizeof(list) - at, "%s0x%llx %llu MiB (%s%+lld MiB)%s", i ? ", " : "",
                       (unsigned long long)top[i].base, top[i].bytes >> 20, seen ? "" : "new ",
                       delta / (1 << 20), is_heap ? " [heap]" : "");
    }
    memcpy(prev, top, sizeof(Alloc) * (size_t)ntop);
    nprev = ntop;
    printf("UMM RAM (30 s): C/C++ heaps (%lu): %llu MiB committed, %llu MiB allocated; private memory "
           "outside the guest range %llu MiB in %llu allocations; largest: %s\n",
           (unsigned long)nh, heap_comm >> 20, heap_alloc >> 20, total >> 20, n_allocs, list);
}

/* Prints the "UMM views" line once per 5 s (from a change's caller, after its lock is dropped). */
static void view_stats_maybe_print(void)
{
    if (!runtime_view_stats_on())
        return;
    static volatile LONG64 last_ms;
    const LONG64 now = (LONG64)GetTickCount64(), last = last_ms;
    if (now - last < 5000 || InterlockedCompareExchange64(&last_ms, now, last) != last)
        return;
    UmmViewStats v;
    lock_take();
    umm_phys_take_view_stats(&v);
    lock_drop();
    uint64_t pc[VPROT_SOURCES], pns[VPROT_SOURCES], pmax[VPROT_SOURCES];
    runtime_vprotect_take(pc, pns, pmax);
    static const char *const src_name[VPROT_SOURCES] = {"tracking", "fault handler", "GPU side",
                                                        "readback", "alias sync"};
    char prot_line[512];
    int at = 0;
    for (int k = 0; k < VPROT_SOURCES && at < (int)sizeof(prot_line) - 96; ++k)
        if (pc[k])
            at += snprintf(prot_line + at, sizeof(prot_line) - at,
                           "%s%s %llu (%.1f ms, slowest %.2f ms)", at ? ", " : "", src_name[k],
                           (unsigned long long)pc[k], pns[k] / 1e6, pmax[k] / 1e6);
    if (!at)
        snprintf(prot_line, sizeof(prot_line), "none");
    printf("UMM views (5 s): %llu maps (%.1f ms, slowest %.2f ms, %llu MiB), %llu unmaps (%.1f ms, "
           "slowest %.2f ms), %llu placeholder splits/merges (%.1f ms); sceKernelBatchMap: %lld "
           "calls, %lld entries (%lld direct maps, %lld unmaps, %lld protects, %lld other), %.1f ms "
           "in total, slowest batch %.1f ms (%lld entries); MAP_FIXED direct maps: %lld, %lld over "
           "an existing mapping, %lld of them identical (same physical memory and protection)\n",
           (unsigned long long)v.maps, v.map_ns / 1e6, v.map_max_ns / 1e6,
           (unsigned long long)(v.map_bytes >> 20), (unsigned long long)v.unmaps, v.unmap_ns / 1e6,
           v.unmap_max_ns / 1e6, (unsigned long long)v.placeholder_calls, v.placeholder_ns / 1e6,
           (long long)InterlockedExchange64(&bm_calls, 0), (long long)InterlockedExchange64(&bm_entries, 0),
           (long long)InterlockedExchange64(&bm_direct, 0), (long long)InterlockedExchange64(&bm_unmaps, 0),
           (long long)InterlockedExchange64(&bm_protects, 0), (long long)InterlockedExchange64(&bm_other, 0),
           InterlockedExchange64(&bm_ns, 0) / 1e6, InterlockedExchange64(&bm_max_ns, 0) / 1e6,
           (long long)InterlockedExchange64(&bm_max_entries, 0),
           (long long)InterlockedExchange64(&maps_direct, 0),
           (long long)InterlockedExchange64(&fixed_over_mapped, 0),
           (long long)InterlockedExchange64(&fixed_redundant, 0));
    printf("UMM protection changes (5 s): %s\n", prot_line);
    /* ORBIS_TRACE_TRIGGER=<file>: written once, the first time view maps turn slow (5 s average over
     * 0.5 ms per map, at least 50 maps), so a waiting WPR script (D:\tmp\trace) stops right after. */
    {
        static int triggered;
        const char *trigger = getenv("ORBIS_TRACE_TRIGGER");
        if (trigger && *trigger && !triggered && v.maps >= 50 && v.map_ns / v.maps > 500000) {
            triggered = 1;
            FILE *tf = fopen(trigger, "w");
            if (tf) {
                fprintf(tf, "slow view maps: %llu maps, %.3f ms each\n", (unsigned long long)v.maps,
                        v.map_ns / 1e6 / (double)v.maps);
                fclose(tf);
            }
            printf("UMM: slow view maps (%.3f ms each): trace trigger written to %s\n",
                   v.map_ns / 1e6 / (double)v.maps, trigger);
        }
    }
    {
        static int ram_every;
        if (++ram_every % 6 == 1) {
            ram_breakdown();
            void orbis_heapprof_report(void); /* src/gpu/shim/heap_profile.cpp */
            orbis_heapprof_report();
        }
    }
    /* System memory state: low free RAM or commit charge near its limit slows Windows view calls. */
    MEMORYSTATUSEX ms = {.dwLength = sizeof(ms)};
    PROCESS_MEMORY_COUNTERS_EX pm = {.cb = sizeof(pm)};
    if (GlobalMemoryStatusEx(&ms) &&
        GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *)&pm, sizeof(pm)))
    {
        /* Where this process's memory is: the guest's section, Vulkan heaps (host heap: staging,
         * readbacks, GMM host copies, driver spill), and the rest (the emulator's own heap). */
        int orbisgpu_heap_usage(uint64_t out[4]);
        uint64_t heaps[4] = {0, 0, 0, 0};
        const int have_heaps = orbisgpu_heap_usage(heaps);
        printf("UMM memory split: guest section committed %llu MiB; Vulkan device-local %llu of %llu "
               "MiB, Vulkan host %llu MiB%s\n",
               (unsigned long long)(umm_phys_committed() >> 20), (unsigned long long)(heaps[0] >> 20),
               (unsigned long long)(heaps[1] >> 20), (unsigned long long)(heaps[2] >> 20),
               have_heaps ? "" : " (no VK_EXT_memory_budget)");
    }
    if (GlobalMemoryStatusEx(&ms) &&
        GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *)&pm, sizeof(pm)))
        printf("UMM system memory: %llu of %llu MiB RAM free (%lu%% in use), commit %llu of %llu "
               "MiB, this process: working set %llu MiB (peak %llu), private %llu MiB, %lu page "
               "faults total\n",
               (unsigned long long)(ms.ullAvailPhys >> 20), (unsigned long long)(ms.ullTotalPhys >> 20),
               ms.dwMemoryLoad,
               (unsigned long long)((ms.ullTotalPageFile - ms.ullAvailPageFile) >> 20),
               (unsigned long long)(ms.ullTotalPageFile >> 20),
               (unsigned long long)(pm.WorkingSetSize >> 20),
               (unsigned long long)(pm.PeakWorkingSetSize >> 20),
               (unsigned long long)(pm.PrivateUsage >> 20), pm.PageFaultCount);
    fflush(stdout);
}
#else
static void view_stats_maybe_print(void) {}
#endif

/* Places a new mapping: at *inout with MAP_FIXED (replacing what is there, unless
 * MAP_NO_OVERWRITE), else in the first free range from *inout; the section view mapped, the region
 * recorded and the GPU notified. Direct memory maps physical `phys`; flexible memory takes fresh
 * (zero) arena pages, whose offset the region keeps in its phys field. The address into *inout.
 * Caller holds the lock. */
static int32_t place(void **inout, uint64_t size, int prot, int flags, uint64_t alignment, int kind,
                     int type, uint64_t phys)
{
    uint64_t address = (uint64_t)(uintptr_t)*inout;
    if (flags & MAP_FIXED) {
        if (!address || address % PAGE || address < USER_MIN || address + size > USER_MAX)
            return E_INVAL;
        if ((flags & MAP_NO_OVERWRITE) && overlaps(address, address + size))
            return E_NOMEM;
#ifdef _WIN32
        if (kind == KIND_DIRECT && runtime_view_stats_on()) {
            InterlockedIncrement64(&maps_direct);
            if (overlaps(address, address + size)) {
                InterlockedIncrement64(&fixed_over_mapped);
                const size_t k = vma_index(address);
                if (VMA(k).start == address && VMA(k).end == address + size &&
                    VMA(k).kind == KIND_DIRECT && VMA(k).phys == phys && VMA(k).prot == prot &&
                    VMA(k).type == type)
                    InterlockedIncrement64(&fixed_redundant);
            }
        }
#endif
        drop_range(address, address + size);
    } else {
        address = find_free(address, size, alignment);
        if (!address)
            return E_NOMEM;
    }
    /* The views are mapped with the table lock released (only this change can edit the table:
     * map_lock); lookups meanwhile see the range unmapped, as it is until this call returns. */
    writer_host_begin();
#ifdef _WIN32
    if (kind == KIND_FLEXIBLE && umm_phys_anon_alloc(size, &phys)) {
        writer_host_end();
        return E_NOMEM;
    }
#endif
    const int commit_failed = host_commit(address, size, prot, phys);
    writer_host_end();
    if (commit_failed) {
        printf("Memory: host commit of 0x%llx bytes at 0x%llx failed\n", (unsigned long long)size,
               (unsigned long long)address);
#ifdef _WIN32
        if (kind == KIND_FLEXIBLE)
            umm_phys_anon_free(phys, size);
#endif
        return E_NOMEM;
    }
    Vma v = {address, address + size, kind, prot, type, phys, {0}};
    if (vma_insert(v)) {
        host_release(address, size);
#ifdef _WIN32
        if (kind == KIND_FLEXIBLE)
            umm_phys_anon_free(phys, size);
#endif
        return E_NOMEM;
    }
    if (kind == KIND_FLEXIBLE)
        flexible_used += size;
    queue_hook(HOOK_MAP, address, size);
    *inout = (void *)(uintptr_t)address;
    return 0;
}


/* ---- direct (physical) memory ---- */

/* sceKernelGetDirectMemorySize. */
static ORBIS_ABI uint64_t get_direct_memory_size(void)
{
    return DIRECT_SIZE;
}
ORBIS_EXPORT("sceKernelGetDirectMemorySize", libkernel, get_direct_memory_size, implemented, "own")

/* The index of a block overlapping [start, start + size), or -1. */
static int block_overlap(uint64_t start, uint64_t size)
{
    for (int i = 0; i < block_count; ++i)
        if (start < blocks[i].start + blocks[i].size && blocks[i].start < start + size)
            return i;
    return -1;
}

/* The first free, aligned physical range of `size` from `low` below `end`, or UINT64_MAX when there
 * is none (or the block table is full). Caller holds the lock. */
static uint64_t find_free_phys_locked(uint64_t low, uint64_t end, uint64_t size, uint64_t alignment)
{
    uint64_t start = align_up(low, alignment);
    for (;;) {
        if (start >= end || size > end - start || block_count >= MAX_BLOCKS)
            return UINT64_MAX;
        int hit = block_overlap(start, size);
        if (hit < 0)
            return start;
        start = align_up(blocks[hit].start + blocks[hit].size, alignment);
    }
}

/* Unified memory self-test (ORBIS_UMM_SELFTEST=1), defined at the end of the file. */
static void umm_selftest_once(void);

/* sceKernelAllocateDirectMemory: `size` of direct memory of a type in [low, high), aligned (ENOSPC
 * when nothing fits); the physical address into *out. */
static ORBIS_ABI int32_t allocate_direct_memory(int64_t low, int64_t high, uint64_t size,
                                                uint64_t alignment, int type, int64_t *out)
{
    umm_selftest_once();
    uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    if (!alignment)
        alignment = PAGE;
    if (!out || low < 0 || high < 0 || !size || size % PAGE || !power_of_two(alignment) ||
        alignment < PAGE || type < 0 || type > MAX_MEMORY_TYPE) {
        memmap_log_call("sceKernelAllocateDirectMemory", (uint64_t)low, size, (uint32_t)type, 0, 0,
                        E_INVAL, 0, caller);
        return E_INVAL;
    }
    uint64_t end = (uint64_t)high < DIRECT_SIZE ? (uint64_t)high : DIRECT_SIZE;
    lock_take();
    const uint64_t start = find_free_phys_locked((uint64_t)low, end, size, alignment);
    if (start == UINT64_MAX) {
        lock_drop();
        memmap_log_call("sceKernelAllocateDirectMemory", (uint64_t)low, size, (uint32_t)type, 0, 0,
                        E_NOSPC, 0, caller);
        return E_NOSPC;
    }
    blocks[block_count++] = (Block){start, size, type, 0};
    lock_drop();
    *out = (int64_t)start;
    memmap_log_call("sceKernelAllocateDirectMemory", (uint64_t)low, size, (uint32_t)type, 0, 0, 0,
                    start, caller);
    printf("Memory: direct allocate phys 0x%llx size %llu MiB type %d\n", (unsigned long long)start,
           (unsigned long long)(size >> 20), type);
    return 0;
}
ORBIS_EXPORT("sceKernelAllocateDirectMemory", libkernel, allocate_direct_memory, implemented)

/* 1 when every page of [start, start + size) is inside some allocated block. */
static int direct_allocated(uint64_t start, uint64_t size)
{
    for (uint64_t at = start; at < start + size;) {
        int found = 0;
        for (int i = 0; i < block_count; ++i)
            if (at >= blocks[i].start && at < blocks[i].start + blocks[i].size) {
                at = blocks[i].start + blocks[i].size;
                found = 1;
                break;
            }
        if (!found)
            return 0;
    }
    return 1;
}

/* Small direct maps logged in full, and the interval after that. */
#define SMALL_MAP_LOGGED   64
#define SMALL_MAP_INTERVAL 4096

/* orbisport: whether a successful direct map is printed. Maps under 1 MiB are logged only the
 * first SMALL_MAP_LOGGED times (Marvel's Spider-Man makes ~40,000 16 KiB maps while streaming),
 * then every SMALL_MAP_INTERVAL-th. */
static int direct_map_printed(uint64_t size)
{
    static volatile LONG small_maps;
    if (size >= (1u << 20))
        return 1;
    const LONG n = InterlockedIncrement(&small_maps);
    if (n == SMALL_MAP_LOGGED)
        printf("Memory: further direct maps under 1 MiB are logged every 4096th\n");
    return !(n > SMALL_MAP_LOGGED && n % SMALL_MAP_INTERVAL);
}

/* The memory type of the block holding a physical address (the last match), or 0. */
static int phys_type(uint64_t phys)
{
    int type = 0;
    for (int i = 0; i < block_count; ++i)
        if (phys >= blocks[i].start && phys < blocks[i].start + blocks[i].size)
            type = blocks[i].type;
    return type;
}

/* Reports a direct map that made physical pages mapped twice at once (they share storage now). The
 * GPU caches are still keyed by guest address, so a CPU write through one mapping does not yet
 * invalidate GPU copies made through the other (unified memory phase 2: physical page state).
 * The first 32 are printed, then every 1024th. */
static void report_phys_alias(uint64_t va, uint64_t phys, uint64_t size)
{
#ifdef _WIN32
    static volatile LONG reported;
    for (uint64_t off = 0; off < size; off += PAGE) {
        if (umm_phys_alias_count(phys + off) < 2)
            continue;
        const LONG n = InterlockedIncrement(&reported);
        if (n <= 32 || n % 1024 == 0)
            printf("Memory: ALIAS #%ld: phys 0x%llx mapped again at 0x%llx (shared storage)\n", n,
                   (unsigned long long)(phys + off), (unsigned long long)(va + off));
        return;
    }
#else
    (void)va;
    (void)phys;
    (void)size;
#endif
}

/* sceKernelMapDirectMemory: maps allocated direct memory at `phys` (EINVAL when it is not
 * allocated), with the memory type of its block. */
static ORBIS_ABI int32_t map_direct_memory_body(void **inout, uint64_t size, int prot, int flags,
                                                int64_t phys, uint64_t alignment)
{
    uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    uint64_t in_addr = inout ? (uint64_t)(uintptr_t)*inout : 0;
    if (!alignment)
        alignment = PAGE;
    if (!inout || phys < 0 || (uint64_t)phys % PAGE || !size || size % PAGE ||
        !power_of_two(alignment) || (prot & ~PROT_VALID)) {
        mm_log("sceKernelMapDirectMemory", in_addr, size, 0, (uint32_t)prot, (uint32_t)flags,
               E_INVAL, 0, caller);
        return E_INVAL;
    }
    lock_take();
    if (!direct_allocated((uint64_t)phys, size)) {
        lock_drop();
        mm_log("sceKernelMapDirectMemory", in_addr, size, 0, (uint32_t)prot, (uint32_t)flags,
               E_INVAL, 0, caller);
        return E_INVAL;
    }
    const int type = phys_type((uint64_t)phys);
    int32_t r = place(inout, size, prot, flags, alignment, KIND_DIRECT, type, (uint64_t)phys);
    if (r == 0) {
        report_phys_alias((uint64_t)(uintptr_t)*inout, (uint64_t)phys, size);
        /* A new alias of tracked memory takes on the tracking's protection at once. */
        alias_sync_range((uint64_t)(uintptr_t)*inout, size);
    }
    lock_drop();
    flush_hooks();
    uint64_t out_addr = (r == 0 && inout) ? (uint64_t)(uintptr_t)*inout : 0;
    mm_log("sceKernelMapDirectMemory", in_addr, size, (uint32_t)type, (uint32_t)prot,
           (uint32_t)flags, r, out_addr, caller);
    if (!r && direct_map_printed(size))
        printf("Memory: direct map 0x%llx..0x%llx (%llu MiB) phys 0x%llx prot 0x%x\n",
               (unsigned long long)(uintptr_t)*inout,
               (unsigned long long)((uintptr_t)*inout + size), (unsigned long long)(size >> 20),
               (unsigned long long)phys, prot);
    return r;
}

/* map_direct_memory_body as a guarded memory call (memmap_enter / memmap_leave). */
static ORBIS_ABI int32_t map_direct_memory(void **inout, uint64_t size, int prot, int flags,
                                           int64_t phys, uint64_t alignment)
{
    memmap_enter((uint64_t)(uintptr_t)__builtin_return_address(0));
    int32_t r = map_direct_memory_body(inout, size, prot, flags, phys, alignment);
    memmap_leave();
    return r;
}
ORBIS_EXPORT("sceKernelMapDirectMemory", libkernel, map_direct_memory, implemented)

/* orbisport: GPU-visible memory for game patches (core/loader/patches.c, kind-2 buffer pool):
 * direct memory taken from the top of the direct range (the game allocates upwards from 0) and
 * mapped CPU+GPU read/write like the game's own GPU memory, so the GPU layer is told about it the
 * same way (map hook). Returns the mapped address, or 0. Call only once the GPU is up: before
 * that (no map hook yet) it returns 0, since the GPU layer would never learn of the pool. The
 * search starts 16 MiB below the top. */
uint64_t runtime_memory_map_gpu_pool(uint64_t size)
{
    if (!hook_map)
        return 0;
    size = align_up(size, POOL_PAGE);
    if (size > DIRECT_SIZE)
        return 0;
    int64_t phys = -1;
    if (allocate_direct_memory((int64_t)(DIRECT_SIZE - size - 0x1000000), (int64_t)DIRECT_SIZE,
                               size, POOL_PAGE, 0, &phys))
        return 0;
    void *address = NULL;
    if (map_direct_memory(&address, size,
                          PROT_CPU_READ | PROT_CPU_WRITE | PROT_GPU_READ | PROT_GPU_WRITE, 0, phys,
                          POOL_PAGE))
        return 0;
    return (uint64_t)(uintptr_t)address;
}

/* sceKernelMunmap: unmaps whole pages from `address` (a page multiple of `size`, rounded up). */
static ORBIS_ABI int32_t munmap_kernel_body(void *address, uint64_t size)
{
    uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    uint64_t start = (uint64_t)(uintptr_t)address;
    if (start % PAGE || !size) {
        mm_log("sceKernelMunmap", start, size, 0, 0, 0, E_INVAL, 0, caller);
        return E_INVAL;
    }
    lock_take();
    drop_range(start, start + align_up(size, PAGE));
    lock_drop();
    flush_hooks();
    view_stats_maybe_print();
    mm_log("sceKernelMunmap", start, size, 0, 0, 0, 0, 0, caller);
    return 0;
}

/* munmap_kernel_body as a guarded memory call. */
static ORBIS_ABI int32_t munmap_kernel(void *address, uint64_t size)
{
    memmap_enter((uint64_t)(uintptr_t)__builtin_return_address(0));
    int32_t r = munmap_kernel_body(address, size);
    memmap_leave();
    return r;
}
ORBIS_EXPORT("sceKernelMunmap", libkernel, munmap_kernel, implemented)

/* Unmaps every mapping of physical pages in [start, start + size) (rescanning after each drop).
 * Caller holds the lock. */
static void drop_phys_mappings_locked(uint64_t start, uint64_t size)
{
    for (size_t i = 0; i < vma_count;) {
        Vma v = VMA(i);
        uint64_t length = v.end - v.start;
        if (v.kind == KIND_DIRECT && v.phys < start + size && start < v.phys + length) {
            uint64_t a = v.phys > start ? v.phys : start,
                     b = v.phys + length < start + size ? v.phys + length : start + size;
            drop_range(v.start + (a - v.phys), v.start + (b - v.phys));
            i = 0;
            continue;
        }
        ++i;
    }
}

/* Removes [start, start + size) from the allocated blocks (the parts of a block outside it stay).
 * Caller holds the lock. */
static void release_blocks_locked(uint64_t start, uint64_t size)
{
    for (int i = 0; i < block_count;) {
        Block b = blocks[i];
        if (b.start >= start + size || start >= b.start + b.size) {
            ++i;
            continue;
        }
        uint64_t a = b.start > start ? b.start : start,
                 e = b.start + b.size < start + size ? b.start + b.size : start + size;
        blocks[i] = blocks[--block_count];
        if (a > b.start)
            blocks[block_count++] = (Block){b.start, a - b.start, b.type, b.pooled};
        if (e < b.start + b.size)
            blocks[block_count++] = (Block){e, b.start + b.size - e, b.type, b.pooled};
    }
}

/* sceKernelReleaseDirectMemory: frees allocated direct memory (EINVAL when not allocated); the
 * mappings of the released physical pages go with them. */
static ORBIS_ABI int32_t release_direct_memory(uint64_t start, uint64_t size)
{
    uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    if (start % PAGE || size % PAGE) {
        memmap_log_call("sceKernelReleaseDirectMemory", start, size, 0, 0, 0, E_INVAL, 0, caller);
        return E_INVAL;
    }
    if (!size) {
        memmap_log_call("sceKernelReleaseDirectMemory", start, size, 0, 0, 0, 0, 0, caller);
        return 0;
    }
    lock_take();
    if (!direct_allocated(start, size)) {
        lock_drop();
        memmap_log_call("sceKernelReleaseDirectMemory", start, size, 0, 0, 0, E_INVAL, 0, caller);
        return E_INVAL;
    }
    drop_phys_mappings_locked(start, size);
#ifdef _WIN32
    /* Released physical memory comes back zero when allocated again. */
    umm_phys_zero(start, size);
#endif
    release_blocks_locked(start, size);
    lock_drop();
    flush_hooks();
    memmap_log_call("sceKernelReleaseDirectMemory", start, size, 0, 0, 0, 0, 0, caller);
    return 0;
}
ORBIS_EXPORT("sceKernelReleaseDirectMemory", libkernel, release_direct_memory, implemented)

/* ---- flexible memory ---- */
/* orbisport (2026-10-31): ORBIS_FLEXIBLE_BASE=<hex address>: flexible maps without an address
 * (libc's heap among them) are placed from there instead of the bottom of the user range.
 * Marvel's Spider-Man zeroes its first 424 MiB direct map from 0x1000000000, where libc's heap
 * had landed: it wiped the heap and faulted at its end. Off (0) by default. */
static uint64_t flexible_base(void)
{
    static uint64_t base = (uint64_t)-1;
    if (base == (uint64_t)-1) {
        const char *env = getenv("ORBIS_FLEXIBLE_BASE");
        base = env ? strtoull(env, NULL, 16) : 0;
        if (base)
            printf("Memory: flexible maps without an address placed from 0x%llx "
                   "(ORBIS_FLEXIBLE_BASE)\n",
                   (unsigned long long)base);
    }
    return base;
}

/* sceKernelMapFlexibleMemory: maps flexible memory (ENOMEM past the FLEXIBLE_SIZE budget). */
static ORBIS_ABI int32_t map_flexible_memory_body(void **inout, uint64_t size, int prot, int flags)
{
    uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    uint64_t in_addr = inout ? (uint64_t)(uintptr_t)*inout : 0;
    if (!inout || !size || size % PAGE || (prot & ~PROT_VALID)) {
        mm_log("sceKernelMapFlexibleMemory", in_addr, size, 0, (uint32_t)prot, (uint32_t)flags,
               E_INVAL, 0, caller);
        return E_INVAL;
    }
    if (!(flags & MAP_FIXED) && !*inout && flexible_base())
        *inout = (void *)(uintptr_t)flexible_base();
    lock_take();
    if (flexible_used + size > FLEXIBLE_SIZE) {
        lock_drop();
        mm_log("sceKernelMapFlexibleMemory", in_addr, size, 0, (uint32_t)prot, (uint32_t)flags,
               E_NOMEM, 0, caller);
        printf("Memory: flexible map of %llu MiB refused: %llu of %llu MiB in use\n",
               (unsigned long long)(size >> 20), (unsigned long long)(flexible_used >> 20),
               (unsigned long long)(FLEXIBLE_SIZE >> 20));
        return E_NOMEM;
    }
    int32_t r = place(inout, size, prot, flags, PAGE, KIND_FLEXIBLE, 0, 0);
    lock_drop();
    flush_hooks();
    uint64_t out_addr = (r == 0 && inout) ? (uint64_t)(uintptr_t)*inout : 0;
    mm_log("sceKernelMapFlexibleMemory", in_addr, size, 0, (uint32_t)prot, (uint32_t)flags, r,
           out_addr, caller);
    if (!r)
        printf("Memory: flexible map 0x%llx (%llu MiB) prot 0x%x\n",
               (unsigned long long)(uintptr_t)*inout, (unsigned long long)(size >> 20), prot);
    return r;
}

/* map_flexible_memory_body as a guarded memory call. */
static ORBIS_ABI int32_t map_flexible_memory(void **inout, uint64_t size, int prot, int flags)
{
    memmap_enter((uint64_t)(uintptr_t)__builtin_return_address(0));
    int32_t r = map_flexible_memory_body(inout, size, prot, flags);
    memmap_leave();
    return r;
}
ORBIS_EXPORT("sceKernelMapFlexibleMemory", libkernel, map_flexible_memory, implemented)

/* sceKernelMapNamedFlexibleMemory: a flexible map whose region carries `name`. */
static ORBIS_ABI int32_t map_named_flexible_memory_body(void **inout, uint64_t size, int prot,
                                                        int flags, const char *name)
{
    uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    uint64_t in_addr = inout ? (uint64_t)(uintptr_t)*inout : 0;
    int32_t r = map_flexible_memory(inout, size, prot, flags);
    uint64_t out_addr = (r == 0 && inout) ? (uint64_t)(uintptr_t)*inout : 0;
    mm_log("sceKernelMapNamedFlexibleMemory", in_addr, size, 0, (uint32_t)prot, (uint32_t)flags, r,
           out_addr, caller);
    if (!r && name) {
        lock_take();
        size_t i = vma_index((uint64_t)(uintptr_t)*inout);
        if (i < vma_count)
            snprintf(VMA(i).name, sizeof(VMA(i).name), "%s", name);
        lock_drop();
    }
    return r;
}

/* map_named_flexible_memory_body as a guarded memory call. */
static ORBIS_ABI int32_t map_named_flexible_memory(void **inout, uint64_t size, int prot, int flags,
                                                   const char *name)
{
    memmap_enter((uint64_t)(uintptr_t)__builtin_return_address(0));
    int32_t r = map_named_flexible_memory_body(inout, size, prot, flags, name);
    memmap_leave();
    return r;
}
ORBIS_EXPORT("sceKernelMapNamedFlexibleMemory", libkernel, map_named_flexible_memory, implemented,
             "own")

/* sceKernelReleaseFlexibleMemory: as sceKernelMunmap. */
static ORBIS_ABI int32_t release_flexible_memory_body(void *address, uint64_t size)
{
    uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    int32_t r = munmap_kernel(address, size);
    mm_log("sceKernelReleaseFlexibleMemory", (uint64_t)(uintptr_t)address, size, 0, 0, 0, r, 0,
           caller);
    return r;
}

/* release_flexible_memory_body as a guarded memory call. */
static ORBIS_ABI int32_t release_flexible_memory(void *address, uint64_t size)
{
    memmap_enter((uint64_t)(uintptr_t)__builtin_return_address(0));
    int32_t r = release_flexible_memory_body(address, size);
    memmap_leave();
    return r;
}
ORBIS_EXPORT("sceKernelReleaseFlexibleMemory", libkernel, release_flexible_memory, implemented)

/* A failed mmap: errno = e, logged with result e; MAP_FAILED. */
static void *mmap_fail(int e, void *address, uint64_t size, int prot, int flags, uint64_t caller)
{
    *kernel_errno() = e;
    mm_log("mmap", (uint64_t)(uintptr_t)address, size, 0, (uint32_t)prot, (uint32_t)flags, e,
           (uint64_t)-1, caller);
    return (void *)-1;
}

/* A file mapping as a private copy: flexible memory (CPU read/write added) filled with pread from
 * `offset`; past the end of the file the rest stays zero. EBADF when a read fails (the memory is
 * unmapped again). */
static void *mmap_file(void *address, uint64_t size, int prot, int flags, int fd, int64_t offset,
                       uint64_t caller)
{
    void *out = address;
    if (map_flexible_memory(&out, align_up(size, PAGE), prot | PROT_CPU_READ | PROT_CPU_WRITE,
                            flags & MAP_FIXED))
        return mmap_fail(K_ENOMEM, address, size, prot, flags, caller);
    uint64_t done = 0;
    while (done < size) {
        const int64_t r =
            runtime_file_pread(fd, (uint8_t *)out + done, size - done, offset + (int64_t)done);
        if (r < 0) {
            munmap_kernel(out, align_up(size, PAGE));
            return mmap_fail(GUEST_EBADF, address, size, prot, flags, caller);
        }
        if (r == 0)
            break;
        done += (uint64_t)r;
    }
    printf("Memory: file mmap fd %d offset 0x%llx size 0x%llx -> %p (%llu bytes from the file, "
           "private copy)\n",
           fd, (unsigned long long)offset, (unsigned long long)size, out, (unsigned long long)done);
    mm_log("mmap", (uint64_t)(uintptr_t)address, size, 0, (uint32_t)prot, (uint32_t)flags, 0,
           (uint64_t)(uintptr_t)out, caller);
    return out;
}

/* POSIX mmap as libc uses it: anonymous memory from the flexible pool.
 * orbisport (2026-11-16): plus file mappings as a private copy (flexible memory filled with
 * pread): Unity/il2cpp maps /app0/Media/Metadata/global-metadata.dat read-only (Hollow Knight,
 * MemoryMappedFile::Map); ENODEV left it null and the runtime faulted. Writes to a MAP_SHARED
 * mapping do not reach the file (none seen so far: read-only and private only are taken).
 * Anything else that is not anonymous memory (fd -1, offset 0) is ENODEV. */
static ORBIS_ABI void *posix_mmap_body(void *address, uint64_t size, int prot, int flags, int fd,
                                       int64_t offset)
{
    uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    const int shared_write = (flags & GUEST_MAP_SHARED) && (prot & PROT_CPU_WRITE);
    if (!(flags & GUEST_MAP_ANON) && fd >= 0 && !shared_write && offset >= 0 &&
        !(offset & (PAGE - 1)) && size)
        return mmap_file(address, size, prot, flags, fd, offset, caller);
    if (!(flags & GUEST_MAP_ANON) || fd != -1 || offset)
        return mmap_fail(GUEST_ENODEV, address, size, prot, flags, caller);
    void *out = address;
    if (map_flexible_memory(&out, align_up(size, PAGE), prot, flags & MAP_FIXED))
        return mmap_fail(K_ENOMEM, address, size, prot, flags, caller);
    mm_log("mmap", (uint64_t)(uintptr_t)address, size, 0, (uint32_t)prot, (uint32_t)flags, 0,
           (uint64_t)(uintptr_t)out, caller);
    return out;
}

/* posix_mmap_body as a guarded memory call. */
static ORBIS_ABI void *posix_mmap(void *address, uint64_t size, int prot, int flags, int fd,
                                  int64_t offset)
{
    memmap_enter((uint64_t)(uintptr_t)__builtin_return_address(0));
    void *r = posix_mmap_body(address, size, prot, flags, fd, offset);
    memmap_leave();
    return r;
}
ORBIS_EXPORT("mmap", libkernel, posix_mmap, partial)

/* POSIX munmap: sceKernelMunmap with errno (EINVAL) and -1. */
static ORBIS_ABI int posix_munmap_body(void *address, uint64_t size)
{
    uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    int32_t r = munmap_kernel(address, size);
    if (r) {
        *kernel_errno() = K_EINVAL;
        mm_log("munmap", (uint64_t)(uintptr_t)address, size, 0, 0, 0, K_EINVAL, 0, caller);
        return -1;
    }
    mm_log("munmap", (uint64_t)(uintptr_t)address, size, 0, 0, 0, 0, 0, caller);
    return 0;
}

/* posix_munmap_body as a guarded memory call. */
static ORBIS_ABI int posix_munmap(void *address, uint64_t size)
{
    memmap_enter((uint64_t)(uintptr_t)__builtin_return_address(0));
    int r = posix_munmap_body(address, size);
    memmap_leave();
    return r;
}
ORBIS_EXPORT("munmap", libkernel, posix_munmap, implemented)

/* ---- queries and bookkeeping ---- */

/* SceKernelVirtualQueryInfo flags: flexible, direct, pooled, committed. */
#define VQ_FLEXIBLE  1u
#define VQ_DIRECT    2u
#define VQ_POOLED    8u
#define VQ_COMMITTED 16u
/* sceKernelVirtualQuery: with flag 1 the next region when none holds the address. */
#define VQ_FIND_NEXT 1

/* sceKernelVirtualQuery: the region holding `address` (or, with VQ_FIND_NEXT, the next one; EACCES
 * when none); reservations report protection 0 and are not committed; pool regions are pooled. */
static ORBIS_ABI int32_t virtual_query(const void *address, int flags, VirtualQueryInfo *info,
                                       uint64_t info_size)
{
    if (!info || info_size != sizeof(*info))
        return E_INVAL;
    read_take();
    size_t i = vma_index((uint64_t)(uintptr_t)address);
    if (i == vma_count ||
        (VMA(i).start > (uint64_t)(uintptr_t)address && !(flags & VQ_FIND_NEXT))) {
        read_drop();
        return E_ACCES;
    }
    Vma v = VMA(i);
    read_drop();
    memset(info, 0, sizeof(*info));
    info->start = v.start;
    info->end = v.end;
    info->offset = v.kind == KIND_DIRECT ? v.phys : 0;
    info->protection = (v.kind == KIND_RESERVED) ? 0 : v.prot;
    info->memory_type = v.type;
    info->flags =
        (v.kind == KIND_FLEXIBLE ? VQ_FLEXIBLE : 0) | (v.kind == KIND_DIRECT ? VQ_DIRECT : 0) |
        ((strcmp(v.name, "pooled") == 0 || strcmp(v.name, "pool_reserved") == 0) ? VQ_POOLED : 0) |
        (v.kind != KIND_RESERVED ? VQ_COMMITTED : 0);
    snprintf(info->name, sizeof(info->name), "%s",
             v.name[0]               ? v.name
             : v.kind == KIND_DIRECT ? "direct"
                                     : "flexible");
    return 0;
}
ORBIS_EXPORT("sceKernelVirtualQuery", libkernel, virtual_query, implemented)

/* orbisport: the mapping containing `address` and its guest protection (inFamous Second Son; as
 * a stub the outputs stayed uninitialized). */
static ORBIS_ABI int32_t query_memory_protection(const void *address, void **start, void **end,
                                                 int32_t *prot)
{
    read_take();
    size_t i = vma_index((uint64_t)(uintptr_t)address);
    if (i == vma_count || VMA(i).start > (uint64_t)(uintptr_t)address) {
        read_drop();
        return E_ACCES;
    }
    Vma v = VMA(i);
    read_drop();
    if (start)
        *start = (void *)(uintptr_t)v.start;
    if (end)
        *end = (void *)(uintptr_t)v.end;
    if (prot)
        *prot = v.prot;
    return 0;
}
ORBIS_EXPORT("sceKernelQueryMemoryProtection", libkernel, query_memory_protection, implemented)

/* Records a reservation (a region with nothing behind it): at `address` with MAP_FIXED (EINVAL
 * unless aligned to `fixed_align` and inside the user range, ENOMEM when anything is there), else
 * the first free range from `address`; the region named `name` when given. The address into *out.
 * Caller holds the lock. */
static int32_t reserve_locked(uint64_t address, uint64_t size, int flags, uint64_t alignment,
                              uint64_t fixed_align, const char *name, uint64_t *out)
{
    if (flags & MAP_FIXED) {
        if (!address || address % fixed_align || address < USER_MIN || address + size > USER_MAX)
            return E_INVAL;
        if (overlaps(address, address + size))
            return E_NOMEM;
    } else {
        address = find_free(address, size, alignment);
        if (!address)
            return E_NOMEM;
    }
    Vma v = {address, address + size, KIND_RESERVED, 0, 0, 0, {0}};
    if (name)
        snprintf(v.name, sizeof(v.name), "%s", name);
    if (vma_insert(v))
        return E_NOMEM;
    *out = address;
    return 0;
}

/* sceKernelReserveVirtualRange: reserves page-aligned address space. */
static ORBIS_ABI int32_t reserve_virtual_range(void **inout, uint64_t size, int flags,
                                               uint64_t alignment)
{
    uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    uint64_t in_addr = inout ? (uint64_t)(uintptr_t)*inout : 0;
    if (!inout || !size || size % PAGE) {
        memmap_log_call("sceKernelReserveVirtualRange", in_addr, size, 0, 0, (uint32_t)flags,
                        E_INVAL, 0, caller);
        return E_INVAL;
    }
    if (!alignment)
        alignment = PAGE;
    if (!power_of_two(alignment) || alignment < PAGE) {
        memmap_log_call("sceKernelReserveVirtualRange", in_addr, size, 0, 0, (uint32_t)flags,
                        E_INVAL, 0, caller);
        return E_INVAL;
    }
    lock_take();
    uint64_t address = 0;
    const int32_t r =
        reserve_locked((uint64_t)(uintptr_t)*inout, size, flags, alignment, PAGE, NULL, &address);
    lock_drop();
    if (r) {
        memmap_log_call("sceKernelReserveVirtualRange", in_addr, size, 0, 0, (uint32_t)flags, r, 0,
                        caller);
        return r;
    }
    *inout = (void *)(uintptr_t)address;
    memmap_log_call("sceKernelReserveVirtualRange", in_addr, size, 0, 0, (uint32_t)flags, 0,
                    address, caller);
    printf("Memory: reserved virtual range 0x%llx..0x%llx (%llu MiB)\n",
           (unsigned long long)address, (unsigned long long)(address + size),
           (unsigned long long)(size >> 20));
    return 0;
}
ORBIS_EXPORT("sceKernelReserveVirtualRange", libkernel, reserve_virtual_range, implemented)

/* sceKernelGetDirectMemoryType: the memory type of the mapping at a guest address, or of the
 * direct memory block holding a physical address; 0 when neither. */
static ORBIS_ABI int32_t get_direct_memory_type(uint64_t start, int32_t *memory_type)
{
    if (!memory_type)
        return E_INVAL;
    read_take();
    int type = 0;
    int found = 0;
    if (start >= USER_MIN) {
        size_t i = vma_index(start);
        if (i < vma_count && VMA(i).start <= start) {
            type = VMA(i).type;
            found = 1;
        }
    }
    if (!found) {
        for (int i = 0; i < block_count; ++i) {
            if (start >= blocks[i].start && start < blocks[i].start + blocks[i].size) {
                type = blocks[i].type;
                found = 1;
                break;
            }
        }
    }
    read_drop();
    *memory_type = type;
    return 0;
}
ORBIS_EXPORT("sceKernelGetDirectMemoryType", libkernel, get_direct_memory_type, implemented)

/* sceKernelMprotect: the protection of whole pages (regions cut at the range's ends), recorded and
 * applied to the host pages together with the GPU write tracking's (protect_composed; replacing
 * it with ORBIS_MPROTECT_COMPOSE=0). Logged only as the outermost guarded call. */
static ORBIS_ABI int32_t kernel_mprotect(const void *address, uint64_t size, int prot)
{
    uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    int depth = memmap_enter(caller);
    uint64_t start = (uint64_t)(uintptr_t)address;
    if (!address || start % PAGE || !size || (prot & ~PROT_VALID)) {
        if (depth == 0)
            memmap_log_call("sceKernelMprotect", start, size, 0, (uint32_t)prot, 0, E_INVAL, 0,
                            memmap_guest_caller());
        memmap_leave();
        return E_INVAL;
    }
    uint64_t end = start + align_up(size, PAGE);
    if (start < USER_MIN || end > USER_MAX) {
        if (depth == 0)
            memmap_log_call("sceKernelMprotect", start, size, 0, (uint32_t)prot, 0, E_INVAL, 0,
                            memmap_guest_caller());
        memmap_leave();
        return E_INVAL;
    }
    lock_take();
    size_t i = vma_index(start);
    while (i < vma_count && VMA(i).start < end) {
        Vma v = VMA(i);
        uint64_t a = v.start > start ? v.start : start, b = v.end < end ? v.end : end;
        vma_remove_at(i);
        if (v.start < a) {
            Vma left = v;
            left.end = a;
            vma_insert(left);
            i++;
        }
        Vma mid = v;
        mid.start = a;
        mid.end = b;
        mid.prot = prot;
        if (v.kind == KIND_DIRECT)
            mid.phys = v.phys + (a - v.start);
        vma_insert(mid);
        i++;
        if (b < v.end) {
            Vma right = v;
            right.start = b;
            if (v.kind == KIND_DIRECT)
                right.phys = v.phys + (b - v.start);
            vma_insert(right);
            i++;
        }
    }
    if (mprotect_compose_on())
        protect_composed(start, end, host_flags(prot));
    else
        host_protect((void *)start, end - start, host_flags(prot));
    lock_drop();
    if (depth == 0)
        memmap_log_call("sceKernelMprotect", start, size, 0, (uint32_t)prot, 0, 0, 0,
                        memmap_guest_caller());
    memmap_leave();
    return 0;
}
ORBIS_EXPORT("sceKernelMprotect", libkernel, kernel_mprotect, implemented)

/* orbisport (2026-10-31, Marvel's Spider-Man): memory type and protection together. The game maps
 * its 586 MiB pool read-only (prot 0x11) and opens it for writing this way; as a stub every page
 * stayed read-only and each first store went through the fault-loop healer (8 faults a page). */
static ORBIS_ABI int32_t kernel_mtypeprotect(const void *address, uint64_t size, int type, int prot)
{
    uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    int depth = memmap_enter(caller);
    int32_t r = kernel_mprotect(address, size, prot);
    if (r) {
        if (depth == 0)
            memmap_log_call("sceKernelMtypeprotect", (uint64_t)(uintptr_t)address, size,
                            (uint32_t)type, (uint32_t)prot, 0, r, 0, memmap_guest_caller());
        memmap_leave();
        return r;
    }
    uint64_t start = (uint64_t)(uintptr_t)address, end = start + align_up(size, PAGE);
    lock_take();
    vma_changed(start, end);
    for (size_t i = vma_index(start); i < vma_count && VMA(i).start < end; ++i)
        if (VMA(i).start >= start && VMA(i).end <= end)
            VMA(i).type = type;
    lock_drop();
    if (depth == 0)
        memmap_log_call("sceKernelMtypeprotect", (uint64_t)(uintptr_t)address, size, (uint32_t)type,
                        (uint32_t)prot, 0, 0, 0, memmap_guest_caller());
    memmap_leave();
    return 0;
}
ORBIS_EXPORT("sceKernelMtypeprotect", libkernel, kernel_mtypeprotect, implemented, "own")

/* ---- available memory queries ---- */

/* sceKernelAvailableDirectMemorySize: the largest free, aligned piece of direct memory in
 * [search_start, search_end) (ENOMEM when none). */
static ORBIS_ABI int32_t kernel_available_direct_memory_size(uint64_t search_start,
                                                             uint64_t search_end,
                                                             uint64_t alignment, uint64_t *phys_out,
                                                             uint64_t *size_out)
{
    uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    if (!phys_out || !size_out) {
        memmap_log_call("sceKernelAvailableDirectMemorySize", search_start, 0, 0, 0,
                        (uint32_t)alignment, E_INVAL, 0, caller);
        return E_INVAL;
    }
    if (!alignment)
        alignment = PAGE;
    if (search_start >= DIRECT_SIZE) {
        memmap_log_call("sceKernelAvailableDirectMemorySize", search_start, 0, 0, 0,
                        (uint32_t)alignment, E_NOMEM, 0, caller);
        return E_NOMEM;
    }
    if (search_end > DIRECT_SIZE)
        search_end = DIRECT_SIZE;
    if (search_start >= search_end) {
        memmap_log_call("sceKernelAvailableDirectMemorySize", search_start, 0, 0, 0,
                        (uint32_t)alignment, E_NOMEM, 0, caller);
        return E_NOMEM;
    }

    lock_take();
    uint64_t best_addr = 0;
    uint64_t best_size = 0;
    uint64_t cur = align_up(search_start, alignment);
    while (cur < search_end) {
        int hit = block_overlap(cur, PAGE);
        if (hit >= 0) {
            cur = align_up(blocks[hit].start + blocks[hit].size, alignment);
            continue;
        }
        uint64_t next_block = search_end;
        for (int i = 0; i < block_count; ++i) {
            if (blocks[i].start > cur && blocks[i].start < next_block) {
                next_block = blocks[i].start;
            }
        }
        uint64_t free_len = next_block - cur;
        if (free_len > best_size) {
            best_size = free_len;
            best_addr = cur;
        }
        cur = align_up(next_block, alignment);
    }
    lock_drop();

    if (best_size == 0) {
        memmap_log_call("sceKernelAvailableDirectMemorySize", search_start, 0, 0, 0,
                        (uint32_t)alignment, E_NOMEM, 0, caller);
        return E_NOMEM;
    }

    *phys_out = best_addr;
    *size_out = best_size;
    memmap_log_call("sceKernelAvailableDirectMemorySize", search_start, best_size, 0, 0,
                    (uint32_t)alignment, 0, best_addr, caller);
    return 0;
}
ORBIS_EXPORT("sceKernelAvailableDirectMemorySize", libkernel, kernel_available_direct_memory_size,
             implemented)

/* sceKernelAvailableFlexibleMemorySize: what is left of the flexible budget. */
static ORBIS_ABI int32_t kernel_available_flexible_memory_size(uint64_t *size_out)
{
    uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    if (!size_out) {
        memmap_log_call("sceKernelAvailableFlexibleMemorySize", 0, 0, 0, 0, 0, E_INVAL, 0, caller);
        return E_INVAL;
    }
    lock_take();
    uint64_t avail = (flexible_used < FLEXIBLE_SIZE) ? (FLEXIBLE_SIZE - flexible_used) : 0;
    lock_drop();
    *size_out = avail;
    memmap_log_call("sceKernelAvailableFlexibleMemorySize", 0, avail, 0, 0, 0, 0, 0, caller);
    return 0;
}
ORBIS_EXPORT("sceKernelAvailableFlexibleMemorySize", libkernel,
             kernel_available_flexible_memory_size, implemented)

/* ---- memory pool management ---- */

/* sceKernelMemoryPoolExpand: gives `len` of direct memory (64 KiB multiples) to the memory pool,
 * as free pooled WC_GARLIC blocks; the physical address into *phys_out. */
static ORBIS_ABI int32_t kernel_memory_pool_expand(uint64_t search_start, uint64_t search_end,
                                                   uint64_t len, uint64_t alignment,
                                                   uint64_t *phys_out)
{
    uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    if (!alignment)
        alignment = POOL_PAGE;
    if (!phys_out || !len || (len % POOL_PAGE) || !power_of_two(alignment) ||
        (alignment % POOL_PAGE)) {
        memmap_log_call("sceKernelMemoryPoolExpand", search_start, len, 3, 0, (uint32_t)alignment,
                        E_INVAL, 0, caller);
        return E_INVAL;
    }
    uint64_t end = search_end < DIRECT_SIZE ? search_end : DIRECT_SIZE;
    if (search_start >= end || len > end - search_start) {
        memmap_log_call("sceKernelMemoryPoolExpand", search_start, len, 3, 0, (uint32_t)alignment,
                        E_NOMEM, 0, caller);
        return E_NOMEM;
    }
    lock_take();
    const uint64_t start = find_free_phys_locked(search_start, end, len, alignment);
    if (start == UINT64_MAX) {
        lock_drop();
        memmap_log_call("sceKernelMemoryPoolExpand", search_start, len, TYPE_WC_GARLIC, 0,
                        (uint32_t)alignment, E_NOMEM, 0, caller);
        return E_NOMEM;
    }
    blocks[block_count++] = (Block){start, len, TYPE_WC_GARLIC, 1};
    pool_budget += len;
    lock_drop();
    *phys_out = start;
    memmap_log_call("sceKernelMemoryPoolExpand", search_start, len, TYPE_WC_GARLIC, 0,
                    (uint32_t)alignment, 0, start, caller);
    printf("Memory: memory pool expanded phys 0x%llx size %llu MiB (pool budget %llu MiB)\n",
           (unsigned long long)start, (unsigned long long)(len >> 20),
           (unsigned long long)(pool_budget >> 20));
    return 0;
}
ORBIS_EXPORT("sceKernelMemoryPoolExpand", libkernel, kernel_memory_pool_expand, implemented)

/* sceKernelMemoryPoolReserve: reserves address space for the memory pool in 2 MiB multiples (a
 * region named "pool_reserved"). */
static ORBIS_ABI int32_t kernel_memory_pool_reserve(void *addr_in, uint64_t len, uint64_t alignment,
                                                    int32_t flags, void **addr_out)
{
    uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    uint64_t in_addr = (uint64_t)(uintptr_t)addr_in;
    if (!addr_out || !len || (len % POOL_RESERVE)) {
        memmap_log_call("sceKernelMemoryPoolReserve", in_addr, len, 0, 0, (uint32_t)flags, E_INVAL,
                        0, caller);
        return E_INVAL;
    }
    if (!alignment)
        alignment = POOL_RESERVE;
    if (!power_of_two(alignment) || (alignment % POOL_RESERVE)) {
        memmap_log_call("sceKernelMemoryPoolReserve", in_addr, len, 0, 0, (uint32_t)flags, E_INVAL,
                        0, caller);
        return E_INVAL;
    }
    lock_take();
    uint64_t address = 0;
    const int32_t r =
        reserve_locked(in_addr, len, flags, alignment, POOL_RESERVE, "pool_reserved", &address);
    lock_drop();
    if (r) {
        memmap_log_call("sceKernelMemoryPoolReserve", in_addr, len, 0, 0, (uint32_t)flags, r, 0,
                        caller);
        return r;
    }
    *addr_out = (void *)(uintptr_t)address;
    memmap_log_call("sceKernelMemoryPoolReserve", in_addr, len, 0, 0, (uint32_t)flags, 0, address,
                    caller);
    printf("Memory: memory pool reserved 0x%llx..0x%llx (%llu MiB)\n", (unsigned long long)address,
           (unsigned long long)(address + len), (unsigned long long)(len >> 20));
    return 0;
}
ORBIS_EXPORT("sceKernelMemoryPoolReserve", libkernel, kernel_memory_pool_reserve, implemented)

/* Pool commit failures logged. */
#define POOL_FAILURES_LOGGED 8

/* 1 when [start, start + len) is wholly reserved space. orbisport (2026-11-02, Days Gone): it may
 * span several reserved regions: each decommit puts its range back as its own region, so a later
 * larger commit crosses region boundaries (UE4's allocator committed 0x3b0000 at 0x1072ea0000 over
 * three 0x160000 decommits and retried the EINVAL forever; run_20261102_191134). Caller holds the
 * lock. */
static int pool_range_reserved_locked(uint64_t start, uint64_t len)
{
    uint64_t at = start, end_addr = start + len;
    size_t ri = vma_index(start);
    while (at < end_addr) {
        if (ri == vma_count || VMA(ri).start > at || VMA(ri).kind != KIND_RESERVED)
            return 0;
        at = VMA(ri).end;
        ++ri;
    }
    return 1;
}

/* sceKernelMemoryPoolCommit: backs reserved pool space (64 KiB multiples, not executable) with free
 * pool blocks, each piece a "pooled" direct region (blocks split as needed; pooled 2 = committed).
 * EINVAL when the range is not reserved, ENOMEM past the pool budget; a failure part-way puts
 * everything back as it was (blocks, the reservation, pending notifications), its state saved under
 * the lock before. */
static ORBIS_ABI int32_t kernel_memory_pool_commit(void *addr, uint64_t len, int32_t type,
                                                   int32_t prot, int32_t flags)
{
    uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    int depth = memmap_enter(caller);
    uint64_t in_addr = (uint64_t)(uintptr_t)addr;
    if (!addr || (in_addr % POOL_PAGE) || !len || (len % POOL_PAGE) || (prot & PROT_CPU_EXEC)) {
        if (depth == 0)
            memmap_log_call("sceKernelMemoryPoolCommit", in_addr, len, (uint32_t)type,
                            (uint32_t)prot, (uint32_t)flags, E_INVAL, 0, memmap_guest_caller());
        memmap_leave();
        return E_INVAL;
    }
    lock_take();
    if (!pool_range_reserved_locked(in_addr, len)) {
        lock_drop();
        if (depth == 0)
            memmap_log_call("sceKernelMemoryPoolCommit", in_addr, len, (uint32_t)type,
                            (uint32_t)prot, (uint32_t)flags, E_INVAL, 0, memmap_guest_caller());
        memmap_leave();
        return E_INVAL;
    }

    if (pool_budget < len) {
        static volatile LONG budget_fails;
        if (InterlockedIncrement(&budget_fails) <= POOL_FAILURES_LOGGED)
            printf("Memory: pool commit 0x%llx (%llu KiB) refused: pool budget %llu KiB left, %d "
                   "blocks\n",
                   (unsigned long long)in_addr, (unsigned long long)(len >> 10),
                   (unsigned long long)(pool_budget >> 10), block_count);
        lock_drop();
        if (depth == 0)
            memmap_log_call("sceKernelMemoryPoolCommit", in_addr, len, (uint32_t)type,
                            (uint32_t)prot, (uint32_t)flags, E_NOMEM, 0, memmap_guest_caller());
        memmap_leave();
        return E_NOMEM;
    }

    static Block saved_blocks[MAX_BLOCKS];
    int saved_block_count = block_count;
    memcpy(saved_blocks, blocks, sizeof(Block) * (size_t)block_count);
    int initial_pending = pending_count;

    drop_range(in_addr, in_addr + len);

    uint64_t remaining = len;
    uint64_t cur_vaddr = in_addr;
    int failed = 0;
    while (remaining > 0) {
        int hit = -1;
        for (int i = 0; i < block_count; ++i) {
            if (blocks[i].pooled == 1) {
                hit = i;
                break;
            }
        }
        if (hit < 0) {
            failed = 1;
            break;
        }
        uint64_t chunk = blocks[hit].size < remaining ? blocks[hit].size : remaining;
        uint64_t phys = blocks[hit].start;

        if (chunk < blocks[hit].size) {
            if (block_count >= MAX_BLOCKS) {
                failed = 1;
                break;
            }
            blocks[hit].start += chunk;
            blocks[hit].size -= chunk;
            blocks[block_count++] = (Block){phys, chunk, type, 2};
        } else {
            blocks[hit].pooled = 2;
            blocks[hit].type = type;
        }

        if (host_commit(cur_vaddr, chunk, prot, phys)) {
            failed = 1;
            break;
        }
        Vma v = {cur_vaddr, cur_vaddr + chunk, KIND_DIRECT, prot, type, phys, "pooled"};
        vma_insert(v);
        queue_hook(HOOK_MAP, cur_vaddr, chunk);
        alias_sync_range(cur_vaddr, chunk);

        cur_vaddr += chunk;
        remaining -= chunk;
    }

    if (failed || remaining > 0) {
        static volatile LONG commit_fails;
        if (InterlockedIncrement(&commit_fails) <= POOL_FAILURES_LOGGED)
            printf("Memory: pool commit 0x%llx (%llu KiB) failed after %llu KiB: %d blocks (max "
                   "%d), budget %llu KiB\n",
                   (unsigned long long)in_addr, (unsigned long long)(len >> 10),
                   (unsigned long long)((len - remaining) >> 10), block_count, MAX_BLOCKS,
                   (unsigned long long)(pool_budget >> 10));
        if (cur_vaddr > in_addr) {
            host_release(in_addr, cur_vaddr - in_addr);
        }
        drop_range(in_addr, in_addr + len);
        Vma res = {in_addr, in_addr + len, KIND_RESERVED, 0, 0, 0, "pool_reserved"};
        vma_insert(res);
        memcpy(blocks, saved_blocks, sizeof(Block) * (size_t)saved_block_count);
        block_count = saved_block_count;
        pending_count = initial_pending;
        lock_drop();
        memmap_log_call("sceKernelMemoryPoolCommit", in_addr, len, (uint32_t)type, (uint32_t)prot,
                        (uint32_t)flags, E_NOMEM, 0, memmap_guest_caller());
        memmap_leave();
        return E_NOMEM;
    }

    pool_budget -= len;
    lock_drop();
    flush_hooks();
    memmap_log_call("sceKernelMemoryPoolCommit", in_addr, len, (uint32_t)type, (uint32_t)prot,
                    (uint32_t)flags, 0, in_addr, memmap_guest_caller());
    memmap_leave();
    return 0;
}
ORBIS_EXPORT("sceKernelMemoryPoolCommit", libkernel, kernel_memory_pool_commit, implemented)

/* Returns a physical piece to the pool's free blocks, merged with free neighbours so the block
 * table does not grow with every decommit. Called with the lock held. */
static void pool_add_free(uint64_t phys, uint64_t size)
{
    int left = -1, right = -1;
    for (int i = 0; i < block_count; ++i) {
        if (blocks[i].pooled != 1)
            continue;
        if (blocks[i].start + blocks[i].size == phys)
            left = i;
        else if (blocks[i].start == phys + size)
            right = i;
    }
    if (left >= 0 && right >= 0) {
        blocks[left].size += size + blocks[right].size;
        blocks[right] = blocks[--block_count];
    } else if (left >= 0) {
        blocks[left].size += size;
    } else if (right >= 0) {
        blocks[right].start = phys;
        blocks[right].size += size;
    } else if (block_count < MAX_BLOCKS) {
        blocks[block_count++] = (Block){phys, size, TYPE_WC_GARLIC, 1};
    }
}

/* Gives the physical piece [v_phys, v_phys + sz) of a committed pool block back to the free pool
 * (the block shrinks, splits, or goes). When the block table is full and the piece is in the middle
 * of its block, it cannot be split: the page stays committed. Caller holds the lock. */
static void pool_free_piece_locked(uint64_t v_phys, uint64_t sz)
{
    for (int k = 0; k < block_count; ++k) {
        if (blocks[k].pooled != 2 || blocks[k].start > v_phys ||
            blocks[k].start + blocks[k].size < v_phys + sz)
            continue;
        if (blocks[k].start == v_phys && blocks[k].size == sz) {
            blocks[k] = blocks[--block_count];
        } else if (blocks[k].start == v_phys) {
            blocks[k].start += sz;
            blocks[k].size -= sz;
        } else if (blocks[k].start + blocks[k].size == v_phys + sz) {
            blocks[k].size -= sz;
        } else {
            uint64_t left_sz = v_phys - blocks[k].start;
            uint64_t right_start = v_phys + sz;
            uint64_t right_sz = (blocks[k].start + blocks[k].size) - right_start;
            if (block_count >= MAX_BLOCKS)
                return;
            blocks[k].size = left_sz;
            blocks[block_count++] = (Block){right_start, right_sz, blocks[k].type, 2};
        }
#ifdef _WIN32
        /* Decommitted pool pages come back zero (as the host decommit used to give them). */
        umm_phys_zero(v_phys, sz);
#endif
        pool_add_free(v_phys, sz);
        return;
    }
}

/* sceKernelMemoryPoolDecommit: the pooled pages in the range go back to the pool (and its budget),
 * and the range becomes reserved pool space again. */
static ORBIS_ABI int32_t kernel_memory_pool_decommit(void *addr, uint64_t len, int32_t flags)
{
    uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    int depth = memmap_enter(caller);
    uint64_t start = (uint64_t)(uintptr_t)addr;
    if (!addr || start % POOL_PAGE || !len || (len % POOL_PAGE)) {
        if (depth == 0)
            memmap_log_call("sceKernelMemoryPoolDecommit", start, len, 0, 0, (uint32_t)flags,
                            E_INVAL, 0, memmap_guest_caller());
        memmap_leave();
        return E_INVAL;
    }
    lock_take();
    uint64_t end = start + len;
    for (size_t i = 0; i < vma_count; ++i) {
        if (VMA(i).start < end && VMA(i).end > start && VMA(i).kind == KIND_DIRECT &&
            strcmp(VMA(i).name, "pooled") == 0) {
            uint64_t a = VMA(i).start > start ? VMA(i).start : start;
            uint64_t b = VMA(i).end < end ? VMA(i).end : end;
            uint64_t v_phys = VMA(i).phys + (a - VMA(i).start);
            uint64_t sz = b - a;
            pool_free_piece_locked(v_phys, sz);
            pool_budget += sz;
        }
    }
    drop_range(start, end);
    Vma res = {start, end, KIND_RESERVED, 0, 0, 0, "pool_reserved"};
    vma_insert(res);
    lock_drop();
    flush_hooks();
    memmap_log_call("sceKernelMemoryPoolDecommit", start, len, 0, 0, (uint32_t)flags, 0, 0,
                    memmap_guest_caller());
    memmap_leave();
    return 0;
}
ORBIS_EXPORT("sceKernelMemoryPoolDecommit", libkernel, kernel_memory_pool_decommit, implemented)

/* SceKernelMemoryPoolBatchEntry opcodes. */
enum {
    POOL_OP_COMMIT = 1,
    POOL_OP_DECOMMIT = 2,
    POOL_OP_PROTECT = 3,
    POOL_OP_TYPE_PROTECT = 4,
    POOL_OP_MOVE = 5
};

/* SceKernelMemoryPoolBatchEntry: an opcode, its flags (0: the batch's), and its parameters. */
typedef struct {
    uint32_t opcode;
    uint32_t flags;
    union {
        struct {
            void *addr;
            uint64_t len;
            uint8_t prot;
            uint8_t type;
        } commit_params;
        struct {
            void *addr;
            uint64_t len;
        } decommit_params;
        struct {
            void *addr;
            uint64_t len;
            uint8_t prot;
        } protect_params;
        struct {
            void *addr;
            uint64_t len;
            uint8_t prot;
            uint8_t type;
        } type_protect_params;
        struct {
            void *dest_addr;
            void *src_addr;
            uint64_t len;
        } move_params;
        uintptr_t padding[3];
    };
} MemoryPoolBatchEntry;
_Static_assert(sizeof(MemoryPoolBatchEntry) == 32, "MemoryPoolBatchEntry layout");

/* Unknown batch opcodes warned about (once each). */
#define POOL_OPS_WARNED 16

/* Warns once about an unknown batch opcode (the first POOL_OPS_WARNED of them). */
static void warn_unknown_pool_op(uint32_t opcode)
{
    static uint32_t warned_opcodes[POOL_OPS_WARNED];
    static int warned_count = 0;
    for (int k = 0; k < warned_count; ++k)
        if (warned_opcodes[k] == opcode)
            return;
    if (warned_count < POOL_OPS_WARNED) {
        warned_opcodes[warned_count++] = opcode;
        printf("Memory: sceKernelMemoryPoolBatch unknown opcode %u\n", (unsigned)opcode);
    }
}

/* One batch entry, with its own flags or the batch's: commit, decommit, protect and type-protect
 * (the last two logged here); Move is not implemented (shadps4 neither: ENOSYS, warned once);
 * unknown opcodes are EINVAL. */
static int32_t run_pool_op(const MemoryPoolBatchEntry *e, int32_t batch_flags)
{
    const uint32_t flags = e->flags ? e->flags : (uint32_t)batch_flags;
    int32_t r;
    switch (e->opcode) {
    case POOL_OP_COMMIT:
        return kernel_memory_pool_commit(e->commit_params.addr, e->commit_params.len,
                                         e->commit_params.type, e->commit_params.prot,
                                         (int32_t)flags);
    case POOL_OP_DECOMMIT:
        return kernel_memory_pool_decommit(e->decommit_params.addr, e->decommit_params.len,
                                           (int32_t)flags);
    case POOL_OP_PROTECT:
        r = kernel_mprotect(e->protect_params.addr, e->protect_params.len, e->protect_params.prot);
        memmap_log_call("sceKernelMprotect", (uint64_t)(uintptr_t)e->protect_params.addr,
                        e->protect_params.len, 0, e->protect_params.prot, flags, r, 0,
                        memmap_guest_caller());
        return r;
    case POOL_OP_TYPE_PROTECT:
        r = kernel_mtypeprotect(e->type_protect_params.addr, e->type_protect_params.len,
                                e->type_protect_params.type, e->type_protect_params.prot);
        memmap_log_call("sceKernelMtypeprotect", (uint64_t)(uintptr_t)e->type_protect_params.addr,
                        e->type_protect_params.len, e->type_protect_params.type,
                        e->type_protect_params.prot, flags, r, 0, memmap_guest_caller());
        return r;
    case POOL_OP_MOVE: {
        static int warned_move = 0;
        if (!warned_move) {
            warned_move = 1;
            printf("Memory: sceKernelMemoryPoolBatch opcode Move (5) not implemented\n");
        }
        return E_NOSYS;
    }
    default:
        warn_unknown_pool_op(e->opcode);
        return E_INVAL;
    }
}

/* sceKernelMemoryPoolBatch: runs the entries in order until one fails; the number run before the
 * failure into *num_processed. Logged itself only when empty or when the first entry fails (the
 * entries log their own calls). */
static ORBIS_ABI int32_t kernel_memory_pool_batch(const MemoryPoolBatchEntry *entries,
                                                  int32_t count, int32_t *num_processed,
                                                  int32_t flags)
{
    uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    int depth = memmap_enter(caller);
    if (!entries || count < 0) {
        if (depth == 0)
            memmap_log_call("sceKernelMemoryPoolBatch", (uint64_t)(uintptr_t)entries,
                            (uint64_t)count, 0, 0, (uint32_t)flags, E_INVAL, 0,
                            memmap_guest_caller());
        memmap_leave();
        return E_INVAL;
    }
    int32_t r = 0;
    int32_t i = 0;
    for (; i < count; ++i) {
        r = run_pool_op(&entries[i], flags);
        if (r)
            break;
    }
    if (num_processed)
        *num_processed = i;
    if (count == 0 || (r != 0 && i == 0)) {
        if (depth == 0)
            memmap_log_call("sceKernelMemoryPoolBatch", (uint64_t)(uintptr_t)entries,
                            (uint64_t)count, 0, 0, (uint32_t)flags, r, (uint64_t)i,
                            memmap_guest_caller());
    }
    memmap_leave();
    return r;
}
ORBIS_EXPORT("sceKernelMemoryPoolBatch", libkernel, kernel_memory_pool_batch, implemented)

/* SceKernelMemoryPoolBlockStats (64 KiB blocks). */
typedef struct {
    int32_t available_flushed_blocks;
    int32_t available_cached_blocks;
    int32_t allocated_flushed_blocks;
    int32_t allocated_cached_blocks;
} MemoryPoolBlockStats;
_Static_assert(sizeof(MemoryPoolBlockStats) == 16, "MemoryPoolBlockStats layout");

/* sceKernelMemoryPoolGetBlockStats: the pool budget left and the committed pool memory, in 64 KiB
 * blocks (all "flushed"), copied up to `size` bytes. */
static ORBIS_ABI int32_t kernel_memory_pool_get_block_stats(MemoryPoolBlockStats *stats,
                                                            uint64_t size)
{
    if (!stats && size != 0)
        return E_INVAL;
    lock_take();
    uint64_t committed_size = 0;
    for (int i = 0; i < block_count; ++i) {
        if (blocks[i].pooled == 2)
            committed_size += blocks[i].size;
    }
    uint64_t avail_size = pool_budget;
    lock_drop();
    MemoryPoolBlockStats local;
    local.available_flushed_blocks = (int32_t)(avail_size >> 16);
    local.available_cached_blocks = 0;
    local.allocated_flushed_blocks = (int32_t)(committed_size >> 16);
    local.allocated_cached_blocks = 0;
    uint64_t copy_sz = size < sizeof(local) ? size : sizeof(local);
    if (stats && copy_sz > 0)
        memcpy(stats, &local, (size_t)copy_sz);
    return 0;
}
ORBIS_EXPORT("sceKernelMemoryPoolGetBlockStats", libkernel, kernel_memory_pool_get_block_stats,
             implemented)

/* orbisport (2026-10-31, Marvel's Spider-Man): sceKernelBatchMap(2) - a list of map, unmap and
 * protect operations done in order (as a stub it mapped nothing: the game then wrote into its
 * 256 MiB pool, built from 184 direct-map entries, and faulted). Stops at the first failure and
 * reports how many entries were done. Entry layout as the SDK's SceKernelBatchMapEntry. */
typedef struct {
    void *start;
    uint64_t offset, length;
    uint8_t protection, type;
    int16_t reserved;
    int32_t operation;
} BatchMapEntry;
_Static_assert(sizeof(BatchMapEntry) == 32, "PS4 SceKernelBatchMapEntry layout");

/* BatchMapEntry operations. */
enum {
    BATCH_MAP_DIRECT = 0,
    BATCH_UNMAP = 1,
    BATCH_PROTECT = 2,
    BATCH_MAP_FLEXIBLE = 3,
    BATCH_TYPE_PROTECT = 4
};

/* sceKernelBatchMap2: each entry logged under its operation's name; the count done into *done,
 * and a summary line with the memory mapped. */
static ORBIS_ABI int32_t kernel_batch_map2(BatchMapEntry *entries, int count, int *done, int flags)
{
    uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    int depth = memmap_enter(caller);
    if (done)
        *done = 0;
    if (!entries || count < 0) {
        if (depth == 0)
            memmap_log_call("sceKernelBatchMap2", (uint64_t)(uintptr_t)entries, (uint64_t)count, 0,
                            0, (uint32_t)flags, E_INVAL, 0, memmap_guest_caller());
        memmap_leave();
        return E_INVAL;
    }
    int32_t r = 0;
    int i = 0;
    uint64_t mapped = 0;
#ifdef _WIN32
    const int bm_on = runtime_view_stats_on();
    const uint64_t bm_t0 = bm_on ? mem_now_ns() : 0;
    for (int k = 0; bm_on && k < count; ++k) {
        const int op = entries[k].operation;
        InterlockedIncrement64(op == BATCH_MAP_DIRECT ? &bm_direct
                               : op == BATCH_UNMAP    ? &bm_unmaps
                               : (op == BATCH_PROTECT || op == BATCH_TYPE_PROTECT) ? &bm_protects
                                                                                    : &bm_other);
    }
#endif
    for (; i < count; ++i) {
        BatchMapEntry *e = &entries[i];
        void *at = e->start;
        uint64_t in_addr = (uint64_t)(uintptr_t)e->start;
        const char *op_name = "sceKernelBatchMap";
        uint32_t op_type = (uint32_t)e->type;
        uint32_t op_prot = (uint32_t)e->protection;
        uint64_t out_addr = 0;

        switch (e->operation) {
        case BATCH_MAP_DIRECT:
            op_name = "sceKernelBatchMap_map_direct";
            r = map_direct_memory(&at, e->length, e->protection, flags, (int64_t)e->offset, 0);
            mapped += e->length;
            out_addr = (r == 0) ? (uint64_t)(uintptr_t)at : 0;
            break;
        case BATCH_MAP_FLEXIBLE:
            op_name = "sceKernelBatchMap_map_flexible";
            r = map_flexible_memory(&at, e->length, e->protection, flags);
            mapped += e->length;
            out_addr = (r == 0) ? (uint64_t)(uintptr_t)at : 0;
            break;
        case BATCH_UNMAP:
            op_name = "sceKernelBatchMap_unmap";
            r = munmap_kernel(e->start, e->length);
            break;
        case BATCH_PROTECT:
            op_name = "sceKernelBatchMap_protect";
            r = kernel_mprotect(e->start, e->length, e->protection);
            break;
        case BATCH_TYPE_PROTECT:
            op_name = "sceKernelBatchMap_type_protect";
            r = kernel_mtypeprotect(e->start, e->length, e->type, e->protection);
            break;
        default:
            op_name = "sceKernelBatchMap_invalid_op";
            r = E_INVAL;
            break;
        }

        memmap_log_call(op_name, in_addr, e->length, op_type, op_prot, (uint32_t)flags, r, out_addr,
                        memmap_guest_caller());

        if (r) {
            printf("Memory: sceKernelBatchMap entry %d of %d failed (op %d at %p, 0x%llx bytes): "
                   "0x%x\n",
                   i, count, e->operation, e->start, (unsigned long long)e->length, (unsigned)r);
            break;
        }
    }
    if (done)
        *done = i;
#ifdef _WIN32
    if (bm_on) {
        const LONG64 dt = (LONG64)(mem_now_ns() - bm_t0);
        InterlockedIncrement64(&bm_calls);
        InterlockedAdd64(&bm_entries, count);
        InterlockedAdd64(&bm_ns, dt);
        LONG64 prev = bm_max_ns;
        while (dt > prev && InterlockedCompareExchange64(&bm_max_ns, dt, prev) != prev)
            prev = bm_max_ns;
        if (dt >= prev)
            InterlockedExchange64(&bm_max_entries, count);
    }
    view_stats_maybe_print();
#endif
    if (memmap_log_is_enabled())
        printf("Memory: sceKernelBatchMap %d of %d entries done (%llu MiB mapped)\n", i, count,
               (unsigned long long)(mapped >> 20));
    memmap_leave();
    return r;
}
ORBIS_EXPORT("sceKernelBatchMap2", libkernel, kernel_batch_map2, implemented, "own")

/* sceKernelBatchMap: sceKernelBatchMap2 with MAP_FIXED, as a guarded memory call. */
static ORBIS_ABI int32_t kernel_batch_map(BatchMapEntry *entries, int count, int *done)
{
    uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    memmap_enter(caller);
    int32_t r = kernel_batch_map2(entries, count, done, MAP_FIXED);
    memmap_leave();
    return r;
}
ORBIS_EXPORT("sceKernelBatchMap", libkernel, kernel_batch_map, implemented)

/* sceKernelSetVirtualRangeName: names every region that starts inside the range. */
static ORBIS_ABI int32_t set_virtual_range_name(void *address, uint64_t size, const char *name)
{
    if (!name)
        return E_INVAL;
    lock_take();
    uint64_t start = (uint64_t)(uintptr_t)address;
    for (size_t i = vma_index(start); i < vma_count && VMA(i).start < start + size; ++i)
        snprintf(VMA(i).name, sizeof(VMA(i).name), "%s", name);
    lock_drop();
    printf("Memory: range 0x%llx (%llu MiB) named '%s'\n", (unsigned long long)start,
           (unsigned long long)(size >> 20), name);
    return 0;
}
ORBIS_EXPORT("sceKernelSetVirtualRangeName", libkernel, set_virtual_range_name, implemented, "own")

/* sceKernelMlock: nothing pages out, so nothing to lock. */
static ORBIS_ABI int32_t kernel_mlock(const void *address, uint64_t size)
{
    (void)address;
    (void)size;
    return 0;
}
ORBIS_EXPORT("sceKernelMlock", libkernel, kernel_mlock, implemented, "own")

/* getpagesize: the PS4 kernel page (16 KiB). */
static ORBIS_ABI int get_page_size(void)
{
    return (int)PAGE;
}
ORBIS_EXPORT("getpagesize", libkernel, get_page_size, implemented, "own")

/* ---- runtime contract of the GPU library (gpu/shim/orbisgpu.cpp) ----
 * orbisport: semantics adapted from SpartanPort's runtime_memory.c. Not guest-visible. */
/* The GPU library registers its map and unmap callbacks; every existing mapping is replayed to it
 * as a map. The invalidate callback is accepted and never called. */
void runtime_memory_set_gpu_hooks(GpuRange map, GpuRange unmap, GpuRange invalidate)
{
    (void)invalidate;
    lock_take();
    hook_map = map;
    hook_unmap = unmap;
    for (size_t i = 0; i < vma_count; ++i)
        queue_hook(HOOK_MAP, VMA(i).start, VMA(i).end - VMA(i).start);
    lock_drop();
    flush_hooks();
}

/* orbisport (2026-11-08, upgraded 2026-11-28, 2026-11-30): per-thread cache of recent regions found
 * by runtime_memory_* queries; a change drops only the cached regions it overlaps (vma_change_ring). A 1-entry cache missed ~60% of
 * runtime_memory_clamp calls (~3.95M/5 s in Spider-Man) as draws alternate between vertex/constant/
 * descriptor regions; 8 entries also serves runtime_memory_is_mapped and runtime_memory_type. */
#define REGION_CACHE_WAYS 16
static _Thread_local struct {
    uint64_t gen;
    uint8_t next;
    uint8_t last;
    struct {
        uint64_t start, end;
        int kind, type;
        uint8_t mapped, valid;
    } e[REGION_CACHE_WAYS];
} region_cache;

/* Brings this thread's region_cache up to the current generation: drops the cached regions that
 * the changes since its last look overlap (all of them when it fell behind the change ring). */
static void region_cache_sync(void)
{
    const uint64_t cur = __atomic_load_n(&vma_gen, __ATOMIC_ACQUIRE);
    if (region_cache.gen == cur)
        return;
    int clear = cur < region_cache.gen || cur - region_cache.gen > VMA_CHANGE_RING / 2;
    for (uint64_t g = region_cache.gen + 1; !clear && g <= cur; ++g) {
        __typeof__(&vma_change_ring[0]) e = &vma_change_ring[g & (VMA_CHANGE_RING - 1)];
        const uint64_t g1 = __atomic_load_n(&e->gen, __ATOMIC_ACQUIRE);
        const uint64_t cs = __atomic_load_n(&e->start, __ATOMIC_RELAXED);
        const uint64_t ce = __atomic_load_n(&e->end, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        const uint64_t g2 = __atomic_load_n(&e->gen, __ATOMIC_RELAXED);
        if (g1 != g || g2 != g) {
            clear = 1; /* overwritten by a newer change, or being written */
            break;
        }
        for (int i = 0; i < REGION_CACHE_WAYS; ++i)
            if (region_cache.e[i].valid && cs < region_cache.e[i].end && region_cache.e[i].start < ce)
                region_cache.e[i].valid = 0;
    }
    if (clear) {
        memset(region_cache.e, 0, sizeof(region_cache.e));
        region_cache.next = 0;
    }
    region_cache.gen = cur;
}

/* Index in region_cache covering [address, address + size), or -1 on miss. */
static inline int region_cache_find(uint64_t address, uint64_t size)
{
    if (address + size < address)
        return -1;
    if (region_cache.gen != __atomic_load_n(&vma_gen, __ATOMIC_ACQUIRE))
        region_cache_sync();
    int last = region_cache.last;
    if (region_cache.e[last].valid && address >= region_cache.e[last].start &&
        address + size <= region_cache.e[last].end)
        return last;
    for (int i = 0; i < REGION_CACHE_WAYS; ++i) {
        if (i != last && region_cache.e[i].valid && address >= region_cache.e[i].start &&
            address + size <= region_cache.e[i].end) {
            region_cache.last = (uint8_t)i;
            return i;
        }
    }
    return -1;
}

/* Inserts/updates `v` in this thread's region_cache for generation `gen_locked`. */
static inline void region_cache_put(uint64_t gen_locked, const Vma *v)
{
    if (region_cache.gen != gen_locked)
        region_cache_sync(); /* under the lock: vma_gen == gen_locked */
    if (region_cache.gen != gen_locked) {
        memset(region_cache.e, 0, sizeof(region_cache.e));
        region_cache.gen = gen_locked;
        region_cache.next = 0;
    }
    for (int i = 0; i < REGION_CACHE_WAYS; ++i) {
        if (region_cache.e[i].valid && region_cache.e[i].start == v->start &&
            region_cache.e[i].end == v->end) {
            region_cache.e[i].kind = v->kind;
            region_cache.e[i].type = v->type;
            region_cache.e[i].mapped = v->kind != KIND_RESERVED;
            return;
        }
    }
    int slot = region_cache.next++ & (REGION_CACHE_WAYS - 1);
    region_cache.e[slot].start = v->start;
    region_cache.e[slot].end = v->end;
    region_cache.e[slot].kind = v->kind;
    region_cache.e[slot].type = v->type;
    region_cache.e[slot].mapped = v->kind != KIND_RESERVED;
    region_cache.e[slot].valid = 1;
}

int runtime_memory_is_mapped(uintptr_t address, uint64_t size)
{
    if (region_cache_find(address, size) >= 0)
        return 1;
    read_take();
    const uint64_t gen_locked = __atomic_load_n(&vma_gen, __ATOMIC_ACQUIRE);
    int ok = 1;
    for (uint64_t at = address, end = address + size; at < end;) {
        size_t i = vma_index(at);
        if (i == vma_count || VMA(i).start > at) {
            ok = 0;
            break;
        }
        if (at == address)
            region_cache_put(gen_locked, &VMA(i));
        at = VMA(i).end;
    }
    read_drop();
    return ok;
}

/* Length of [address, address+size) that is mapped without a gap, from address on (cached per
 * thread, see region_cache). orbisport (2026-11-02, Days Gone): reserved-only regions (the 16 GiB
 * memory-pool reservation, sceKernelReserveVirtualRange) have no memory behind them and end the
 * range. They used to count as mapped, so a 4 GiB "whole buffer" descriptor at 0x10c88a37d0 stayed
 * 4095 MiB and the GPU layer tried to make it resident: ErrorOutOfDeviceMemory
 * (run_20261102_203228.log). */
uint64_t runtime_memory_clamp(uintptr_t address, uint64_t size)
{
    int hit = region_cache_find(address, size);
    if (hit >= 0 && region_cache.e[hit].mapped) {
#ifdef _WIN32
        if (mem_lock_stats_on())
            InterlockedIncrement64(&g_rc_clamp_hit);
#endif
        return size;
    }
#ifdef _WIN32
    if (mem_lock_stats_on())
        InterlockedIncrement64(&g_rc_clamp_miss);
#endif
    read_take();
    const uint64_t gen_locked = __atomic_load_n(&vma_gen, __ATOMIC_ACQUIRE);
    const size_t first = vma_index(address);
    if (first < vma_count && VMA(first).start <= address)
        region_cache_put(gen_locked, &VMA(first));
    uint64_t length = 0;
    for (size_t i = first; i < vma_count && length < size; ++i) {
        if (VMA(i).start > address + length || VMA(i).kind == KIND_RESERVED)
            break;
        length = VMA(i).end - address;
    }
    read_drop();
    return length < size ? length : size;
}

/* The region holding `address` (mapped; a reserved-only region has no memory behind it, reads as
 * zeros, and is reported unmapped), or the gap before the next region (unmapped). orbisport
 * (2026-11-08): cached per thread, see region_cache. 0 when nothing follows. */
int runtime_memory_region(uintptr_t address, uintptr_t *start, uintptr_t *end, int *mapped)
{
    int hit = region_cache_find(address, 1);
    if (hit >= 0) {
        *start = region_cache.e[hit].start;
        *end = region_cache.e[hit].end;
        *mapped = region_cache.e[hit].mapped;
#ifdef _WIN32
        if (mem_lock_stats_on())
            InterlockedIncrement64(&g_rc_region_hit);
#endif
        return 1;
    }
#ifdef _WIN32
    if (mem_lock_stats_on())
        InterlockedIncrement64(&g_rc_region_miss);
#endif
    read_take();
    const uint64_t gen_locked = __atomic_load_n(&vma_gen, __ATOMIC_ACQUIRE);
    size_t i = vma_index(address);
    int found = i < vma_count;
    if (found && VMA(i).start <= address) {
        *start = VMA(i).start;
        *end = VMA(i).end;
        *mapped = VMA(i).kind != KIND_RESERVED;
        region_cache_put(gen_locked, &VMA(i));
    } else if (found) {
        *start = i ? VMA(i - 1).end : 0;
        *end = VMA(i).start;
        *mapped = 0;
    }
    read_drop();
    return found;
}

/* orbisport (GPU library, ORBIS_ONION_HOST): the region holding `address` and its PS4 memory
 * type (0 = WB_ONION, CPU-coherent; 3 = WC_GARLIC; ...) and whether it is direct memory. */
int runtime_memory_type(uintptr_t address, uintptr_t *start, uintptr_t *end, int *type, int *direct)
{
    int hit = region_cache_find(address, 1);
    if (hit >= 0) {
        *start = region_cache.e[hit].start;
        *end = region_cache.e[hit].end;
        *type = region_cache.e[hit].type;
        *direct = region_cache.e[hit].kind == KIND_DIRECT;
        return 1;
    }
    read_take();
    const uint64_t gen_locked = __atomic_load_n(&vma_gen, __ATOMIC_ACQUIRE);
    size_t i = vma_index(address);
    int found = i < vma_count && VMA(i).start <= address;
    if (found) {
        *start = VMA(i).start;
        *end = VMA(i).end;
        *type = VMA(i).type;
        *direct = VMA(i).kind == KIND_DIRECT;
        region_cache_put(gen_locked, &VMA(i));
    }
    read_drop();
    return found;
}

/* Pages whose host protection the GPU library restricted (runtime_memory_gpu_protect), one bit per
 * 4 KiB page in lazily allocated 1 GiB chunks (32 KiB each). Every GPU-tracking protection
 * change goes through runtime_memory_gpu_protect, so this knows them all: GPU-side writes of
 * guest memory (runtime_memory_write_backing) copy directly where no page is restricted and
 * lift only the restricted ones, without asking Windows (VirtualQuery was ~25% of the GPU
 * command thread in TLOU gameplay). */
#define RESTRICT_CHUNK_SHIFT 30
#define RESTRICT_PAGE_SHIFT  12
/* Pages per chunk of a page bitmap. */
#define BITMAP_PAGES_PER_CHUNK (1ULL << (RESTRICT_CHUNK_SHIFT - RESTRICT_PAGE_SHIFT))

/* One bit per 4 KiB page of the user range, in lazily allocated 1 GiB chunks (32 KiB each). */
typedef uint64_t *volatile PageBitmap[USER_MAX >> RESTRICT_CHUNK_SHIFT];

/* The chunk of a bitmap holding `address`: NULL past the user range, or when not yet allocated and
 * `create` is 0 (or out of memory). A new chunk is installed atomically (a racing one is freed). */
static inline uint64_t *bitmap_chunk(PageBitmap map, uint64_t address, int create)
{
    uint64_t index = address >> RESTRICT_CHUNK_SHIFT;
    if (index >= sizeof(PageBitmap) / sizeof(map[0]))
        return NULL;
    uint64_t *chunk = map[index];
    if (chunk || !create)
        return chunk;
    uint64_t *fresh = calloc(BITMAP_PAGES_PER_CHUNK / 64, sizeof(uint64_t));
    if (!fresh)
        return NULL;
    if (InterlockedCompareExchangePointer((void *volatile *)&map[index], fresh, NULL))
        free(fresh);
    return map[index];
}

/* Sets (or clears) the bits of every page of [address, address + size); clearing skips chunks never
 * allocated (nothing is marked there). */
static inline void bitmap_mark(PageBitmap map, uint64_t address, uint64_t size, int set)
{
    for (uint64_t page = address >> RESTRICT_PAGE_SHIFT,
                  last = (address + size - 1) >> RESTRICT_PAGE_SHIFT;
         page <= last; ++page) {
        uint64_t *chunk = bitmap_chunk(map, page << RESTRICT_PAGE_SHIFT, set);
        if (!chunk) {
            page |= BITMAP_PAGES_PER_CHUNK - 1;
            continue;
        }
        uint64_t bit = page & (BITMAP_PAGES_PER_CHUNK - 1);
        if (set)
            InterlockedOr64((volatile LONG64 *)&chunk[bit / 64], (LONG64)(1ULL << (bit % 64)));
        else
            InterlockedAnd64((volatile LONG64 *)&chunk[bit / 64], (LONG64) ~(1ULL << (bit % 64)));
    }
}

/* The bit of a page. */
static inline int bitmap_test(PageBitmap map, uint64_t page_address)
{
    uint64_t *chunk = bitmap_chunk(map, page_address, 0);
    if (!chunk)
        return 0;
    uint64_t bit = (page_address >> RESTRICT_PAGE_SHIFT) & (BITMAP_PAGES_PER_CHUNK - 1);
    return (chunk[bit / 64] >> (bit % 64)) & 1;
}

static PageBitmap restrict_chunks;

/* Marks pages restricted by the GPU tracking (or not). */
static void mark_restricted(uint64_t address, uint64_t size, int restricted)
{
    bitmap_mark(restrict_chunks, address, size, restricted);
}

/* 1 when the GPU tracking restricted a page. */
static int is_restricted(uint64_t page_address)
{
    return bitmap_test(restrict_chunks, page_address);
}

/* orbisport (2026-10-30): pages whose READ access the GPU tracking took away (precise readbacks:
 * GPU-written pages are no-access), same layout and ordering rules as restrict_chunks. GPU-side
 * reads of guest memory (runtime_memory_read_backing) open only these. */
static PageBitmap noread_chunks;

/* Marks pages no-read (or not). */
static void mark_noread(uint64_t address, uint64_t size, int noread)
{
    bitmap_mark(noread_chunks, address, size, noread);
}

/* 1 when the GPU tracking took a page's read access away. */
static int is_noread(uint64_t page_address)
{
    return bitmap_test(noread_chunks, page_address);
}

/* Pages the memory map log's reclassifier marked GPU-owned (runtime_memory_note_gpu_owned). Written,
 * not read at present (the write-back gate that read it was reverted). */
static PageBitmap gpu_owned_chunks;

void runtime_memory_note_gpu_owned(uint64_t address, uint64_t size, int owned)
{
    bitmap_mark(gpu_owned_chunks, address, size, owned);
}

/* 1 when the guest's own mappings allow writing all of [address, address + size). */
static int guest_writable(uint64_t address, uint64_t size)
{
    int ok = 1;
    read_take();
    for (size_t i = vma_index(address); i < vma_count && VMA(i).start < address + size; ++i)
        if (!(host_flags(VMA(i).prot) & ELF_W)) {
            ok = 0;
            break;
        }
    read_drop();
    return ok;
}

/* orbisport (2026-11-10; after Gow3KeepWritable in ravencaio/tlou-remastered-pc, GPL): ranges the
 * GPU write tracking never restricts: fiber stacks (libSceFiber). The tracking protects any guest
 * memory a buffer binding covers, and the windows synchronized for shaders that read guest memory
 * directly (Rasterizer::SyncDmaMemory, 256 KiB around each pointer of the draw) can cover the job
 * system's fiber stacks. A write-protected stack in use kills the process without a word: Windows
 * cannot push the exception frame onto it. CPU writes to these pages are not tracked (the GPU
 * never reads a stack). */
#ifdef _WIN32
#define KEEP_WRITABLE_MAX 4096
/* The kept ranges; an empty slot has start == end. */
static struct {
    uint64_t start, end;
} keep_ranges[KEEP_WRITABLE_MAX];
/* Slots ever used. */
static unsigned keep_count;
static volatile LONG keep_any;
/* Bounds of every range ever kept (quick reject). */
static uint64_t keep_lo = ~0ULL, keep_hi;
static SRWLOCK keep_lock = SRWLOCK_INIT;

/* 1 when a kept range overlaps [a, b). Caller holds keep_lock. */
static int keep_overlaps(uint64_t a, uint64_t b)
{
    if (b <= keep_lo || a >= keep_hi)
        return 0;
    for (unsigned i = 0; i < keep_count; ++i)
        if (keep_ranges[i].start < b && a < keep_ranges[i].end)
            return 1;
    return 0;
}

/* ORBIS_PROTECT_PER_PAGE=1: the GPU tracking protects page by page (read once, logged). */
static int protect_per_page(void)
{
    static int per_page = -1;
    if (per_page < 0) {
        const char *env = getenv("ORBIS_PROTECT_PER_PAGE");
        per_page = env && env[0] == '1';
        printf("Memory: GPU write tracking protects %s (ORBIS_PROTECT_PER_PAGE)\n",
               per_page ? "page by page" : "each run with one call");
    }
    return per_page;
}

/* Takes (or releases) every page lock the 4 KiB pages first..last hash to, in index order: all of
 * them for 256 pages or more, else indices first & 255 .. last & 255, the wrapped part (low indices)
 * first. Releasing goes in the same order. */
static void run_page_locks(uint64_t first, uint64_t last, int acquire)
{
    const uint64_t pages = last - first + 1;
    unsigned ranges[2][2];
    int range_count = 0;
    if (pages >= PAGE_LOCKS) {
        ranges[range_count][0] = 0;
        ranges[range_count++][1] = PAGE_LOCKS - 1;
    } else {
        const unsigned lo = (unsigned)(first & (PAGE_LOCKS - 1)),
                       hi = (unsigned)(last & (PAGE_LOCKS - 1));
        if (lo <= hi) {
            ranges[range_count][0] = lo;
            ranges[range_count++][1] = hi;
        } else {
            ranges[range_count][0] = 0;
            ranges[range_count++][1] = hi;
            ranges[range_count][0] = lo;
            ranges[range_count++][1] = PAGE_LOCKS - 1;
        }
    }
    for (int r = 0; r < range_count; ++r)
        for (unsigned k = ranges[r][0]; k <= ranges[r][1]; ++k) {
            if (acquire)
                AcquireSRWLockExclusive(&g_page_locks[k]);
            else
                ReleaseSRWLockExclusive(&g_page_locks[k]);
        }
}

/* orbisport (2026-11-10): one VirtualProtect for the whole run [a, b) instead of one per 4 KiB
 * page. Synchronizing the memory of direct memory access shaders re-protects ~180,000 pages per
 * 5 s on the TLOU title screen (~700 MB of uploads) and twice that on the street: a system call
 * each, on the draw threads (DrawRec 20-31% of its time in the kernel), where ravencaio's port
 * protects each range with one call. The page locks keep a write_backing copy from restoring a
 * stale protection over ours: every lock the run's pages hash to is held across the call, taken in
 * index order (write_backing holds one at a time, so there is no cycle). */
static void protect_run(uint64_t a, uint64_t b, unsigned prot)
{
    const uint64_t first = a >> RESTRICT_PAGE_SHIFT, last = (b - 1) >> RESTRICT_PAGE_SHIFT;
    if (use_page_locks_init == 0)
        check_page_locks_env();
    if (use_page_locks)
        run_page_locks(first, last, 1);
    host_protect((void *)(uintptr_t)a, b - a, prot);
    if (use_page_locks)
        run_page_locks(first, last, 0);
}

/* Protects [a, b) page by page, each under its page lock; with `kept` (keep_lock held), pages in a
 * kept range keep the guest's own access. */
static void protect_pages(uint64_t a, uint64_t b, unsigned guest, unsigned prot, int kept)
{
    const uint64_t page_size = 1ULL << RESTRICT_PAGE_SHIFT;
    for (uint64_t p = a; p < b; p += page_size) {
        uint64_t psz = (p + page_size < b ? page_size : b - p);
        unsigned page_prot = prot;
        if (kept && keep_overlaps(p & ~(page_size - 1), (p & ~(page_size - 1)) + page_size))
            page_prot = guest;
        page_lock_acquire(p);
        host_protect((void *)(uintptr_t)p, psz, page_prot);
        page_lock_release(p);
    }
}
#endif

/* orbisport (2026-11-25, Marvel's Spider-Man geometry collapse): what the GPU write tracking asked
 * for, per 4 KiB page, kept apart from the guest's own protection. restrict_chunks / noread_chunks
 * record only where the host protection is stricter than the guest's, so a tracking write-lock on a
 * page the guest had mapped read-only left no trace: when the game made the page writable with
 * sceKernelMprotect the lock was simply gone, its stores never faulted, the tracking never saw them
 * and the GPU kept drawing the old data. Spider-Man maps its 0x1500000000 mesh heap with prot 0x11,
 * opens it with 0x32 while it streams meshes in and seals it again: characters collapsed into balls
 * of long triangles. The same held the other way: a GPU-written (no-access) page the game
 * re-protected became readable without a read-back. With these bits the host protection is guest &
 * tracking from both sides: runtime_memory_gpu_protect already applies guest & want, and
 * sceKernelMprotect applies the new guest protection through protect_composed. The bits end with
 * the mapping (drop_range). ORBIS_MPROTECT_COMPOSE=0: the guest's protection replaces the
 * tracking's (the old behaviour). */
static PageBitmap track_nowrite_chunks;
static PageBitmap track_noread_chunks;

/* 1 (default) when sceKernelMprotect keeps the GPU tracking's protection (ORBIS_MPROTECT_COMPOSE,
 * read once, logged). */
static int mprotect_compose_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *env = getenv("ORBIS_MPROTECT_COMPOSE");
        on = !(env && env[0] == '0');
        printf("Memory: guest mprotect keeps the GPU tracking's page protection: %s "
               "(ORBIS_MPROTECT_COMPOSE)\n",
               on ? "on" : "off");
    }
    return on;
}

/* Records what the tracking wants for [address, address + size), whatever the guest allows now;
 * same meaning as runtime_memory_gpu_protect's arguments (write implies read). */
static void track_note(uint64_t address, uint64_t size, int read, int write)
{
    if (!size || !mprotect_compose_on())
        return;
    bitmap_mark(track_nowrite_chunks, address, size, !write);
    bitmap_mark(track_noread_chunks, address, size, !read && !write);
}

/* Forgets the tracking's wishes for an unmapped range (a new mapping there starts unrestricted).
 * Caller holds the lock. */
static void track_forget(uint64_t address, uint64_t size)
{
    if (!size)
        return;
    bitmap_mark(track_nowrite_chunks, address, size, 0);
    bitmap_mark(track_noread_chunks, address, size, 0);
}

/* The host flags (ELF_*) the tracking allows on one 4 KiB page; inside a fiber stack (`kept`:
 * keep_lock held) everything, as runtime_memory_gpu_protect leaves those pages alone. */
static unsigned track_allowed(uint64_t page_address, int kept)
{
#ifdef _WIN32
    if (kept && keep_overlaps(page_address, page_address + (1ULL << RESTRICT_PAGE_SHIFT)))
        return ELF_R | ELF_W | ELF_X;
#else
    (void)kept;
#endif
    if (bitmap_test(track_noread_chunks, page_address))
        return ELF_X;
    if (bitmap_test(track_nowrite_chunks, page_address))
        return ELF_R | ELF_X;
    return ELF_R | ELF_W | ELF_X;
}

/* Protects [a, b) with `prot` (the guest's `guest` limited by the tracking), keeping
 * restrict_chunks / noread_chunks in step with the host the way runtime_memory_gpu_protect does
 * (marked before restricting, cleared after opening): write_backing and read_backing rely on them. */
static void protect_composed_run(uint64_t a, uint64_t b, unsigned guest, unsigned prot)
{
    const int restricted = prot != guest;
    const int noread = (guest & ELF_R) && !(prot & ELF_R);
    if (restricted)
        mark_restricted(a, b - a, 1);
    if (noread)
        mark_noread(a, b - a, 1);
#ifdef _WIN32
    protect_run(a, b, prot);
#else
    host_protect((void *)(uintptr_t)a, b - a, prot);
#endif
    if (!restricted)
        mark_restricted(a, b - a, 0);
    if (!noread)
        mark_noread(a, b - a, 0);
}

/* Applies the guest protection `guest` (host flags) to [start, end) together with the tracking's,
 * guest & allowed, one run of pages with the same allowance at a time. Caller holds the lock
 * exclusively, the region table already carrying the new protection. */
static void protect_composed(uint64_t start, uint64_t end, unsigned guest)
{
    const uint64_t page_size = 1ULL << RESTRICT_PAGE_SHIFT;
    int kept = 0;
#ifdef _WIN32
    kept = keep_any != 0;
    if (kept)
        AcquireSRWLockShared(&keep_lock);
#endif
    for (uint64_t at = start; at < end;) {
        const unsigned allowed = track_allowed(at, kept);
        uint64_t run = at + page_size;
        while (run < end && track_allowed(run, kept) == allowed)
            run += page_size;
        if (run > end)
            run = end;
        protect_composed_run(at, run, guest, guest & allowed);
        at = run;
    }
#ifdef _WIN32
    if (kept)
        ReleaseSRWLockShared(&keep_lock);
#endif
}

/* ---- unified memory: aliasing (design 1.2, invariant I4) ----
 * With shared storage one physical page can be mapped at several guest addresses at once. The GPU
 * tracking works per guest address, so its protection is synchronised across aliases: every alias
 * of a 4 KiB page gets its own guest protection limited by the strictest tracking wish of all the
 * aliases. A CPU store through any alias then faults whenever any alias is tracked, and the fault
 * handler reports it for every alias (runtime_memory_aliases, crash.c). Nothing runs while no
 * physical page is mapped twice (umm_phys_any_alias). */
#define ALIAS_MAX 8

/* The guest protection (host flags) of the region holding `va`, or 0. Caller holds the lock. */
static unsigned guest_flags_at(uint64_t va)
{
    const size_t i = vma_index(va);
    if (i < vma_count && VMA(i).start <= va && VMA(i).kind != KIND_RESERVED)
        return host_flags(VMA(i).prot);
    return 0;
}

/* Re-composes one 4 KiB guest page from its own guest protection and the given tracking allowance.
 * Caller holds the lock. */
static void alias_apply(uint64_t page, unsigned allowed)
{
    const unsigned guest = guest_flags_at(page);
    if (!guest)
        return;
    protect_composed_run(page, page + (1ULL << RESTRICT_PAGE_SHIFT), guest, guest & allowed);
}

/* Brings every alias of the 4 KiB page `page` (itself included) to guest & the strictest tracking
 * wish among them. A page that is no longer aliased gets its own wish back. Caller holds the lock. */
static void alias_sync_page(uint64_t page)
{
    uint64_t vas[ALIAS_MAX];
    const int n = umm_phys_aliases(page, vas, ALIAS_MAX);
    if (n <= 0)
        return;
    unsigned allowed = ELF_R | ELF_W | ELF_X;
    for (int i = 0; i < n; ++i)
        allowed &= track_allowed(vas[i] & ~((1ULL << RESTRICT_PAGE_SHIFT) - 1), 0);
    for (int i = 0; i < n; ++i)
        alias_apply(vas[i] & ~((1ULL << RESTRICT_PAGE_SHIFT) - 1), allowed);
}

/* alias_sync_page for every aliased page of [address, address + size). Caller holds the lock. */
static void alias_sync_range(uint64_t address, uint64_t size)
{
    if (!umm_phys_any_alias() || !size)
        return;
    const uint64_t step = 1ULL << RESTRICT_PAGE_SHIFT;
    for (uint64_t p = address & ~(step - 1); p < address + size; p += step) {
        uint64_t sec;
        if (umm_phys_sec_of(p, &sec) && umm_phys_alias_count(sec) >= 2)
            alias_sync_page(p);
    }
}

/* The other aliases of [address, address + size), collected before it is unmapped so they can be
 * re-composed afterwards (they may have been restricted by the range's tracking wishes). Up to
 * `max` 4 KiB pages into out; the count. Caller holds the lock. */
static int alias_collect_others(uint64_t address, uint64_t size, uint64_t *out, int max)
{
    if (!umm_phys_any_alias() || !size)
        return 0;
    int n = 0;
    const uint64_t step = 1ULL << RESTRICT_PAGE_SHIFT;
    for (uint64_t p = address & ~(step - 1); p < address + size && n < max; p += step) {
        uint64_t sec, vas[ALIAS_MAX];
        if (!umm_phys_sec_of(p, &sec) || umm_phys_alias_count(sec) < 2)
            continue;
        const int k = umm_phys_aliases(p, vas, ALIAS_MAX);
        for (int i = 0; i < k && n < max; ++i)
            if (vas[i] < address || vas[i] >= address + size)
                out[n++] = vas[i] & ~(step - 1);
    }
    return n;
}

/* The guest's PS4 protection (CPU / GPU bits) and memory type of the mapping holding `va` into
 * *prot / *type; 1 when mapped. For the fault census (umm_census.c). */
int runtime_memory_owner(uint64_t va, int *prot, int *type)
{
    read_take();
    const size_t i = vma_index(va);
    const int found = i < vma_count && VMA(i).start <= va && VMA(i).kind != KIND_RESERVED;
    if (found) {
        *prot = VMA(i).prot;
        *type = VMA(i).kind == KIND_DIRECT ? VMA(i).type : -1;
    }
    read_drop();
    return found;
}

/* Every guest address mapping the same physical byte as `va` (va included), at most `max`; 0 when
 * there is no other. For the fault handler (crash.c): a fault on one alias is reported for all. */
int runtime_memory_aliases(uint64_t va, uint64_t *out, int max)
{
    if (!umm_phys_any_alias())
        return 0;
    read_take();
    view_read_take();
    uint64_t sec;
    int n = 0;
    if (umm_phys_sec_of(va, &sec) && umm_phys_alias_count(sec) >= 2)
        n = umm_phys_aliases(va, out, max);
    view_read_drop();
    read_drop();
    return n >= 2 ? n : 0;
}

/* Page protection for GPU write tracking, never beyond what the guest mapping allows (its exec bit
 * kept). The wish itself is recorded first (track_note) so a later sceKernelMprotect keeps it. The
 * restricted and no-read bitmaps may over-report a restriction for the instant a page is
 * being opened (a write_backing copy then queries and lifts a page that is already writable:
 * harmless), never under-report one while a page is being closed (the direct copy would fault on
 * the GPU thread): they are marked before restricting and cleared after opening. Fiber stacks in
 * the range keep the guest's own access (runtime_memory_keep_writable): runs with a kept page, and
 * ORBIS_PROTECT_PER_PAGE=1, go page by page; the others with one call (protect_run). */
void runtime_memory_gpu_protect(uintptr_t address, uint64_t size, int read, int write)
{
    read_take();
    view_read_take(); /* it changes view protection: not while a change works on views */
    track_note(address, size, read, write);
    for (size_t i = vma_index(address); i < vma_count && VMA(i).start < address + size; ++i) {
        uint64_t a = VMA(i).start > address ? VMA(i).start : address;
        uint64_t b = VMA(i).end < address + size ? VMA(i).end : address + size;
        unsigned guest = host_flags(VMA(i).prot);
        unsigned want = (read ? ELF_R : 0) | (write ? (ELF_R | ELF_W) : 0) | (guest & ELF_X);
        const int restricted = (guest & want) != guest;
        const int noread = (guest & ELF_R) && !(want & ELF_R);
        if (restricted)
            mark_restricted(a, b - a, 1);
        if (noread)
            mark_noread(a, b - a, 1);
#ifdef _WIN32
        int kept = 0;
        if (restricted && keep_any) {
            AcquireSRWLockShared(&keep_lock);
            kept = keep_overlaps(a, b);
            if (!kept)
                ReleaseSRWLockShared(&keep_lock);
        }
        const int per_page = protect_per_page();
        if (!kept && !per_page)
            protect_run(a, b, guest & want);
        else
            protect_pages(a, b, guest, guest & want, kept);
        if (kept)
            ReleaseSRWLockShared(&keep_lock);
#else
        host_protect((void *)(uintptr_t)a, b - a, guest & want);
#endif
        if (!restricted)
            mark_restricted(a, b - a, 0);
        if (!noread)
            mark_noread(a, b - a, 0);
    }
    alias_sync_range(address, size);
    view_read_drop();
    read_drop();
}

/* Adding a range undoes a protection set before the stack was known (GPU restrictions only); keep =
 * 0 ends it. More than KEEP_WRITABLE_MAX ranges: the rest are not kept (reported once). */
void runtime_memory_keep_writable(uint64_t address, uint64_t size, int keep)
{
#ifdef _WIN32
    if (!address || !size)
        return;
    const uint64_t start = address & ~0xfffULL, end = (address + size + 0xfffULL) & ~0xfffULL;
    int added = 0, full = 0;
    AcquireSRWLockExclusive(&keep_lock);
    unsigned found = keep_count, free_slot = keep_count;
    for (unsigned i = 0; i < keep_count; ++i) {
        if (keep_ranges[i].end > keep_ranges[i].start) {
            if (keep_ranges[i].start == start)
                found = i;
        } else if (free_slot == keep_count) {
            free_slot = i;
        }
    }
    const int existing = found < keep_count;
    if (keep) {
        const unsigned slot = existing ? found : free_slot;
        if (slot < KEEP_WRITABLE_MAX) {
            const uint64_t old_end = existing ? keep_ranges[slot].end : 0;
            keep_ranges[slot].start = start;
            keep_ranges[slot].end = end > old_end ? end : old_end;
            if (slot == keep_count)
                ++keep_count;
            if (start < keep_lo)
                keep_lo = start;
            if (keep_ranges[slot].end > keep_hi)
                keep_hi = keep_ranges[slot].end;
            InterlockedExchange(&keep_any, 1);
            added = 1;
        } else {
            full = 1;
        }
    } else if (existing) {
        keep_ranges[found].start = keep_ranges[found].end = 0;
    }
    ReleaseSRWLockExclusive(&keep_lock);
    if (full) {
        static volatile LONG reported;
        if (!InterlockedExchange(&reported, 1)) {
            printf("Memory: more than %d ranges to keep writable (fiber stacks): the rest are not "
                   "kept\n",
                   KEEP_WRITABLE_MAX);
            fflush(stdout);
        }
    }
    if (added)
        runtime_memory_gpu_protect((uintptr_t)start, end - start, 1, 1);
#else
    (void)address;
    (void)size;
    (void)keep;
#endif
}

#ifdef _WIN32
static _Thread_local int tl_in_write_backing;

int runtime_memory_in_write_backing(void)
{
    return tl_in_write_backing;
}

/* 1 for a writable Windows page protection. */
static int page_writable(DWORD protect)
{
    const DWORD p = protect & 0xFF;
    return p == PAGE_READWRITE || p == PAGE_EXECUTE_READWRITE || p == PAGE_WRITECOPY ||
           p == PAGE_EXECUTE_WRITECOPY;
}

/* Copies guest bytes [at, run_end) from `src` (which holds [address, ...)) one page at a time, each
 * page made writable for the copy under its page lock, its old protection put back afterwards (with
 * `restore_if_unwritable` only when it was not writable). 0 when a page cannot be opened. */
static int copy_lifting_pages(uint64_t at, uint64_t run_end, const uint8_t *src, uint64_t address,
                              int restore_if_unwritable)
{
    const uint64_t page_size = 1ULL << RESTRICT_PAGE_SHIFT;
    while (at < run_end) {
        const uint64_t page_addr = at & ~(page_size - 1);
        const uint64_t page_end = page_addr + page_size;
        const uint64_t n = (page_end < run_end ? page_end : run_end) - at;
        DWORD old = 0, ignored;
        page_lock_acquire(page_addr);
        if (!runtime_vprotect(VPROT_READBACK, (void *)(uintptr_t)page_addr, page_size, PAGE_READWRITE, &old)) {
            page_lock_release(page_addr);
            return 0;
        }
        memcpy((void *)(uintptr_t)at, src + (at - address), n);
        if (!restore_if_unwritable || !page_writable(old))
            runtime_vprotect(VPROT_READBACK, (void *)(uintptr_t)page_addr, page_size, old, &ignored);
        page_lock_release(page_addr);
        at += n;
    }
    return 1;
}

/* Writes guest memory region by region as VirtualQuery reports them: with `copy_writable` a
 * writable region is copied directly; the others are lifted page by page. 0 on failure. */
static int copy_by_query(uintptr_t address, const uint8_t *src, uint64_t size, int copy_writable)
{
    for (uint64_t at = address, end = address + size; at < end;) {
        MEMORY_BASIC_INFORMATION mbi;
        if (!VirtualQuery((void *)(uintptr_t)at, &mbi, sizeof(mbi)))
            return 0;
        uint64_t run_end = (uint64_t)(uintptr_t)mbi.BaseAddress + mbi.RegionSize;
        if (run_end > end)
            run_end = end;
        if (copy_writable && page_writable(mbi.Protect))
            memcpy((void *)(uintptr_t)at, src + (at - address), run_end - at);
        else if (!copy_lifting_pages(at, run_end, src, address, 0))
            return 0;
        at = run_end;
    }
    return 1;
}

/* orbisport: writes guest memory in runs of pages with the same restricted state (see
 * restrict_chunks): unrestricted runs are copied directly, without asking Windows. A restricted run
 * can mix protections (GPU-modified pages are no-access, CPU-tracked ones read-only), and
 * VirtualProtect reports only the first page's old protection: putting that back on the whole run
 * changed the other pages' tracking state (reads of GPU results without a download, stores without
 * a fault). So restricted runs go one page at a time (orbisport 2026-10-27), each page's old
 * protection from its own VirtualProtect, put back unless it was writable: no VirtualQuery, which
 * also measures the whole run of equal protection by walking page tables and in inFamous' multi-GiB
 * heaps made ~30% of the GPU thread's time go to fence and label writes of a few bytes. 0 on
 * failure. */
static int copy_by_bitmap(uintptr_t address, const uint8_t *src, uint64_t size)
{
    const uint64_t page_size = 1ULL << RESTRICT_PAGE_SHIFT;
    for (uint64_t at = address, end = address + size; at < end;) {
        const int restricted = is_restricted(at & ~(page_size - 1));
        uint64_t run_end = (at & ~(page_size - 1)) + page_size;
        while (run_end < end && is_restricted(run_end) == restricted)
            run_end += page_size;
        if (run_end > end)
            run_end = end;
        if (!restricted)
            memcpy((void *)(uintptr_t)at, src + (at - address), run_end - at);
        else if (!copy_lifting_pages(at, run_end, src, address, 1))
            return 0;
        at = run_end;
    }
    return 1;
}

/* ORBIS_FAST_WRITE_BACKING=0: write_backing asks Windows for every run (read once). */
static int fast_write_backing(void)
{
    static int fast_wb_init = 0;
    static int fast_wb = 1;
    if (!fast_wb_init) {
        const char *env = getenv("ORBIS_FAST_WRITE_BACKING");
        if (env && env[0] == '0')
            fast_wb = 0;
        fast_wb_init = 1;
    }
    return fast_wb;
}
#else
int runtime_memory_in_write_backing(void)
{
    return 0;
}
#endif

/* Copies between guest [address, address + size) and `buf` through the backing view, one physically
 * contiguous run at a time (a range can span mappings of unrelated physical memory). Never touches
 * the guest addresses themselves (design 3.10): a run that is not mapped (the game unmapped it while
 * a GPU-side copy was in flight) reads as zeros and is not written. 1 when all of it was mapped, 0
 * when some run was not; -1 when the physical layer is not up (the caller's old paths apply). */
static int backing_copy(uint64_t address, void *buf, uint64_t size, int to_guest)
{
#ifdef _WIN32
    if (!umm_phys_ready())
        return -1;
    uint8_t *p = buf;
    int all = 1;
    while (size) {
        uint64_t run = PAGE - (address & (PAGE - 1));
        if (run > size)
            run = size;
        uint8_t *b = umm_phys_backing(address, run);
        if (!b) {
            all = 0;
            if (!to_guest)
                memset(p, 0, run);
        } else if (to_guest) {
            memcpy(b, p, run);
        } else {
            memcpy(p, b, run);
        }
        address += run;
        p += run;
        size -= run;
    }
    return all;
#else
    (void)address;
    (void)buf;
    (void)size;
    (void)to_guest;
    return -1;
#endif
}

/* A GPU-side write to guest memory that must not trip the GPU's own write tracking: written
 * through the backing view (no protection change, no page lock); unmapped parts are dropped. The
 * protect-and-copy paths remain only for when the physical layer is not up. 0 on failure. */
static int write_backing_impl(uintptr_t address, const void *data, uint64_t size)
{
#ifdef _WIN32
    const int r = backing_copy(address, (void *)data, size, 1);
    if (r >= 0)
        return r;
    if (fast_write_backing()) {
        if (!guest_writable(address, size))
            return copy_by_query(address, data, size, 0);
        return copy_by_bitmap(address, data, size);
    }
    return copy_by_query(address, data, size, 1);
#else
    memcpy((void *)address, data, size);
    return 1;
#endif
}


/* A GPU-side write of mapped guest memory (0 when any of it is unmapped), marked on this thread
 * while it runs (runtime_memory_in_write_backing: a fault inside it is its own). */
int runtime_memory_write_backing(uintptr_t address, const void *data, uint64_t size)
{
    if (!runtime_memory_is_mapped(address, size))
        return 0;
#ifdef _WIN32
    tl_in_write_backing = 1;
    int res = write_backing_impl(address, data, size);
    tl_in_write_backing = 0;
    return res;
#else
    return write_backing_impl(address, data, size);
#endif
}

#ifdef _WIN32
/* Diagnostic (2026-10-30): which GPU-side copies read pages the GPU wrote (precise readbacks
 * make those pages no-access, so they are exactly the copies that open one here). In relaxed
 * mode such a copy uploads the guest's stale bytes over the GPU's newer data (inFamous renders
 * dark). Every 5 s: "GPU-side reads of GPU-written pages (5 s): ..." with the top call stacks. */
#define RB_FRAMES 10
#define RB_SITES  32
static SRWLOCK rb_lock = SRWLOCK_INIT;
static struct {
    void *frames[RB_FRAMES];
    uint64_t pages, bytes;
} rb_sites[RB_SITES];
static uint64_t rb_last_report, rb_total_pages;
/* Report interval, and the call stacks it shows. */
#define RB_REPORT_MS 5000
#define RB_SHOWN     6

/* One frame of a reported call stack: " < module+offset" (or "?+address"). */
static void rb_print_address(void *a)
{
    HMODULE mod = NULL;
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                               GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           (LPCSTR)a, &mod) &&
        mod) {
        char full[MAX_PATH] = "?";
        GetModuleFileNameA(mod, full, sizeof(full));
        const char *slash = strrchr(full, '\\');
        printf(" < %s+0x%llx", slash ? slash + 1 : full,
               (unsigned long long)((uintptr_t)a - (uintptr_t)mod));
    } else {
        printf(" < ?+0x%llx", (unsigned long long)(uintptr_t)a);
    }
}

/* The report: pages counted, then the RB_SHOWN busiest call stacks; the counts start over. Caller
 * holds rb_lock. */
static void rb_report(uint64_t now)
{
    printf("GPU-side reads of GPU-written pages (5 s): %llu pages; top call stacks:\n",
           (unsigned long long)rb_total_pages);
    for (int shown = 0; shown < RB_SHOWN; ++shown) {
        int best = -1;
        for (int i = 0; i < RB_SITES; ++i)
            if (rb_sites[i].pages && (best < 0 || rb_sites[i].pages > rb_sites[best].pages))
                best = i;
        if (best < 0)
            break;
        printf("  %llu pages, %llu KiB:", (unsigned long long)rb_sites[best].pages,
               (unsigned long long)(rb_sites[best].bytes >> 10));
        for (int k = 0; k < RB_FRAMES && rb_sites[best].frames[k]; ++k)
            rb_print_address(rb_sites[best].frames[k]);
        printf("\n");
        rb_sites[best].pages = 0;
    }
    fflush(stdout);
    memset(rb_sites, 0, sizeof(rb_sites));
    rb_total_pages = 0;
    rb_last_report = now;
}

/* Counts a no-read page opened for a GPU-side read under its caller's stack (the first RB_SITES
 * stacks), reporting every RB_REPORT_MS. */
static void rb_note(uint64_t bytes)
{
    void *frames[RB_FRAMES] = {0};
    RtlCaptureStackBackTrace(2, RB_FRAMES, frames, NULL);
    AcquireSRWLockExclusive(&rb_lock);
    ++rb_total_pages;
    int slot = -1;
    for (int i = 0; i < RB_SITES; ++i) {
        if (!rb_sites[i].pages || !memcmp(rb_sites[i].frames, frames, sizeof(frames))) {
            slot = i;
            break;
        }
    }
    if (slot >= 0) {
        if (!rb_sites[slot].pages)
            memcpy(rb_sites[slot].frames, frames, sizeof(frames));
        ++rb_sites[slot].pages;
        rb_sites[slot].bytes += bytes;
    }
    const uint64_t now = GetTickCount64();
    if (!rb_last_report)
        rb_last_report = now;
    if (now - rb_last_report >= RB_REPORT_MS)
        rb_report(now);
    ReleaseSRWLockExclusive(&rb_lock);
}
#endif

#ifdef _WIN32
/* orbisport (2026-10-30): a page can turn no-access between the bitmap check and the copy (the
 * draw recording thread marks it GPU-written while a copy thread reads it). That read fault must
 * not become a readback: the copy thread would wait for the GPU threads, which wait for its copy
 * (freeze report 11:48, precise readbacks with the draw pipe). On a read fault inside
 * runtime_memory_read_backing the page is opened read-only (runtime_memory_read_fault, called
 * first by crash.c) and closed again after the copy if the tracking still wants it closed. */
#define RB_OPENED_MAX 64
static _Thread_local int rb_active;
static _Thread_local uint64_t rb_opened[RB_OPENED_MAX];
static _Thread_local int rb_opened_count;

/* A read fault while this thread reads guest memory for the GPU (or between stale_reads_begin and
 * end): the page is opened read-only (a no-access one remembered, to close again). 1 when handled. */
int runtime_memory_read_fault(uint64_t address)
{
    if (!rb_active)
        return 0;
    const uint64_t page_size = 1ULL << RESTRICT_PAGE_SHIFT;
    const uint64_t page = address & ~(page_size - 1);
    DWORD old = 0;
    if (!runtime_vprotect(VPROT_READBACK, (void *)(uintptr_t)page, page_size, PAGE_READONLY, &old))
        return 0;
    if ((old & 0xFF) == PAGE_NOACCESS && rb_opened_count < RB_OPENED_MAX) {
        rb_opened[rb_opened_count++] = page;
    }
    return 1;
}

/* Closes the pages runtime_memory_read_fault opened that the tracking still wants no-read. */
static void rb_close_opened(void)
{
    const uint64_t page_size = 1ULL << RESTRICT_PAGE_SHIFT;
    for (int i = 0; i < rb_opened_count; ++i) {
        DWORD ignored;
        if (is_noread(rb_opened[i])) {
            runtime_vprotect(VPROT_READBACK, (void *)(uintptr_t)rb_opened[i], page_size, PAGE_NOACCESS, &ignored);
        }
    }
    rb_opened_count = 0;
}
/* Copies one no-read page's part [at, at + n) for a GPU-side read: opened read-only for the copy
 * (zeros when it cannot be opened) and counted (rb_note); a no-access page is closed again unless
 * the tracking opened it while it was copied; any other protection the bitmap over-reported (a page
 * being opened) is put back as it was. */
static void read_noread_page(uint64_t at, uint64_t n, uint8_t *out)
{
    const uint64_t page_size = 1ULL << RESTRICT_PAGE_SHIFT;
    const uint64_t page = at & ~(page_size - 1);
    DWORD old = 0, ignored;
    if (!runtime_vprotect(VPROT_READBACK, (void *)(uintptr_t)page, page_size, PAGE_READONLY, &old)) {
        memset(out, 0, n);
        return;
    }
    memcpy(out, (const void *)(uintptr_t)at, n);
    rb_note(n);
    const DWORD p = old & 0xFF;
    if (p == PAGE_NOACCESS) {
        if (is_noread(page))
            runtime_vprotect(VPROT_READBACK, (void *)(uintptr_t)page, page_size, old, &ignored);
    } else if (p != PAGE_READONLY) {
        runtime_vprotect(VPROT_READBACK, (void *)(uintptr_t)page, page_size, old, &ignored);
    }
}
#else
int runtime_memory_read_fault(uint64_t address)
{
    (void)address;
    return 0;
}
#endif

/* orbisport (2026-10-30): a GPU-side read of guest memory (buffer uploads, stream and texture
 * copies, on the GPU thread or the copy threads) that must not trip read tracking. With precise
 * readbacks GPU-written pages are no-access, and such a copy faulted into a readback: on a copy
 * thread it waited for the GPU command thread, which was waiting for that copy (freeze report
 * 03:19); on the GPU thread it was a full GPU wait per fault (0.4-16 FPS). These copies want the
 * guest's own bytes (the GPU's newer copy lives in its buffers), as relaxed mode always gave them.
 * Readable pages are copied directly; a no-access page is opened read-only for the copy (a guest
 * write still faults) and closed again if the tracking has not opened it meanwhile. Mapped memory
 * is read through the backing view (unified memory): no page needs opening. Nests inside
 * runtime_memory_stale_reads_begin. */
void runtime_memory_read_backing(uintptr_t address, void *dest, uint64_t size)
{
    uint8_t *dst = dest;
#ifdef _WIN32
    /* Unmapped parts read as zeros (design 3.10): never a fault on a copy thread. */
    if (backing_copy(address, dst, size, 0) >= 0)
        return;
    const int prev_active = rb_active;
    rb_active = 1;
    const uint64_t page_size = 1ULL << RESTRICT_PAGE_SHIFT;
    for (uint64_t at = address, end = address + size; at < end;) {
        const int noread = is_noread(at & ~(page_size - 1));
        uint64_t run_end = (at & ~(page_size - 1)) + page_size;
        while (run_end < end && is_noread(run_end) == noread)
            run_end += page_size;
        if (run_end > end)
            run_end = end;
        if (!noread) {
            memcpy(dst + (at - address), (const void *)(uintptr_t)at, run_end - at);
            if (rb_opened_count)
                rb_close_opened();
            at = run_end;
            continue;
        }
        while (at < run_end) {
            const uint64_t page = at & ~(page_size - 1);
            const uint64_t page_end = page + page_size;
            const uint64_t n = (page_end < run_end ? page_end : run_end) - at;
            read_noread_page(at, n, dst + (at - address));
            at += n;
        }
    }
    rb_active = prev_active;
    if (!prev_active && rb_opened_count)
        rb_close_opened();
#else
    memcpy(dst, (const void *)address, size);
#endif
}

/* orbisport (2026-11-15): reads of GPU-tracked pages by this thread, between begin and end, open the
 * page read-only and see what memory holds now (possibly stale) instead of starting a readback.
 * For shader translation threads: their SRT walker read a GPU-written page, the readback waited
 * for the GPU thread, which waited for the shader being translated (deadlock, runs 125224 /
 * 125722 / 135612). Returns a token for end (nesting). */
int runtime_memory_stale_reads_begin(void)
{
#ifdef _WIN32
    const int prev = rb_active;
    rb_active = 1;
    return prev;
#else
    return 0;
#endif
}

/* Ends what runtime_memory_stale_reads_begin started (its token restores the nesting); the
 * outermost end closes the pages opened meanwhile. */
void runtime_memory_stale_reads_end(int token)
{
#ifdef _WIN32
    rb_active = token;
    if (!token && rb_opened_count)
        rb_close_opened();
#else
    (void)token;
#endif
}

/* ---- unified memory self-test (ORBIS_UMM_SELFTEST=1) ----
 * Runs once, at the game's first sceKernelAllocateDirectMemory (after the game profile has set the
 * direct memory size): maps one physical range twice and checks shared storage and the aliasing
 * rules (design 1.2 / I4), which Marvel's Spider-Man never exercises. Prints "umm selftest: ..." per
 * check and a summary line. */
#ifdef _WIN32
static DWORD host_prot_at(uint64_t va)
{
    MEMORY_BASIC_INFORMATION m;
    return VirtualQuery((void *)(uintptr_t)va, &m, sizeof(m)) ? (m.Protect & 0xff) : 0;
}
#endif

static void umm_selftest_once(void)
{
#ifdef _WIN32
    static volatile LONG done;
    const char *env = getenv("ORBIS_UMM_SELFTEST");
    if (!env || env[0] != '1' || InterlockedExchange(&done, 1))
        return;
    int fails = 0;
#define UMM_CHECK(cond, what)                                                                      \
    do {                                                                                           \
        const int ok_ = (cond);                                                                    \
        printf("umm selftest: %s %s\n", ok_ ? "ok  " : "FAIL", what);                              \
        fails += !ok_;                                                                             \
    } while (0)
    const uint64_t size = 0x10000;
    const int rw = PROT_CPU_READ | PROT_CPU_WRITE | PROT_GPU_READ | PROT_GPU_WRITE;
    int64_t phys = -1;
    if (allocate_direct_memory((int64_t)(direct_size() - 0x2000000), (int64_t)direct_size(), size,
                               0x10000, 0, &phys)) {
        puts("umm selftest: FAIL allocate (skipped)");
        return;
    }
    void *a = NULL, *b = NULL;
    if (map_direct_memory(&a, size, rw, 0, phys, 0x10000) ||
        map_direct_memory(&b, size, rw, 0, phys, 0x10000)) {
        puts("umm selftest: FAIL map (skipped)");
        return;
    }
    volatile uint32_t *pa = a, *pb = b;
    pa[5] = 0x5eed1234;
    UMM_CHECK(pb[5] == 0x5eed1234, "a store through one mapping is seen through the other");
    uint64_t vas[8];
    UMM_CHECK(runtime_memory_aliases((uint64_t)(uintptr_t)a + 0x20, vas, 8) == 2,
              "the alias query finds both mappings");
    runtime_memory_gpu_protect((uintptr_t)a, 0x1000, 1, 0);
    UMM_CHECK(host_prot_at((uint64_t)(uintptr_t)b) == PAGE_READONLY,
              "write-tracking one mapping write-protects the other");
    runtime_memory_gpu_protect((uintptr_t)a, 0x1000, 0, 0);
    UMM_CHECK(host_prot_at((uint64_t)(uintptr_t)b) == PAGE_NOACCESS,
              "read-tracking one mapping read-protects the other");
    runtime_memory_gpu_protect((uintptr_t)a, 0x1000, 1, 1);
    UMM_CHECK(host_prot_at((uint64_t)(uintptr_t)b) == PAGE_READWRITE,
              "opening one mapping opens the other");
    runtime_memory_gpu_protect((uintptr_t)b, 0x1000, 1, 0);
    UMM_CHECK(host_prot_at((uint64_t)(uintptr_t)a) == PAGE_READONLY,
              "the strictest tracking of the two applies to both");
    munmap_kernel(b, size);
    UMM_CHECK(host_prot_at((uint64_t)(uintptr_t)a) == PAGE_READWRITE,
              "unmapping the restricting mapping re-opens the other");
    UMM_CHECK(pa[5] == 0x5eed1234, "data survives unmapping one mapping");
    munmap_kernel(a, size);
    void *c = NULL;
    if (!map_direct_memory(&c, size, rw, 0, phys, 0x10000)) {
        UMM_CHECK(((volatile uint32_t *)c)[5] == 0x5eed1234,
                  "direct memory keeps its contents across unmap and map");
        munmap_kernel(c, size);
    }
    release_direct_memory((uint64_t)phys, size);
    void *d = NULL;
    int64_t phys2 = -1;
    if (!allocate_direct_memory((int64_t)phys, (int64_t)phys + (int64_t)size, size, 0x10000, 0,
                                &phys2) &&
        !map_direct_memory(&d, size, rw, 0, phys2, 0x10000)) {
        UMM_CHECK(((volatile uint32_t *)d)[5] == 0, "released direct memory comes back zero");
        munmap_kernel(d, size);
        release_direct_memory((uint64_t)phys2, size);
    }
    printf("umm selftest: %s (%d failed)\n", fails ? "FAILED" : "passed", fails);
#undef UMM_CHECK
#endif
}
