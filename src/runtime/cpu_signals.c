// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "runtime/cpu_signals.h"

#ifdef _WIN32
#include <windows.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpu/orbisgpu.h"
#include "runtime/debug_util.h"
#include "runtime/runtime.h"

uint64_t time_monotonic_ns(void); /* runtime/host.c */

/* Trampoline space per hook (bytes; a wrapper's exit stub and entry take half each, ~430 bytes
 * at most with the ymm save). */
#define TRAMPOLINE_SIZE 1024
/* Nesting of wrapped functions per thread. */
#define WRAP_DEPTH 64
#define MAX_TIPS 8
/* Blocks a tip hook's writes are learned in (1 MiB), and how many are kept. */
#define TIP_BLOCK_SHIFT 20
#define MAX_TIP_BLOCKS 256
/* Bytes the save sequence puts on the stack below the red zone skip: flags, 9 registers, 16 ymm. */
#define SAVED_BYTES (8 + 9 * 8 + 16 * 32)

static int s_enabled = -1;
/* ORBIS_CPU_SIGNALS_AUDIT=1: nothing is pinned; writes that fault in what would be pinned (learned
 * tip blocks, the ring) are counted by instruction: the writers pinning would hide. */
static int s_audit = -1;
#define AUDIT_SITES 64
typedef struct AuditSite {
    uint64_t rip;
    int kind; /* 1 tip block, 2 ring */
    uint64_t count;
    uint64_t last_data;
} AuditSite;
static AuditSite s_audit_sites[AUDIT_SITES];
static volatile long s_audit_lock;
static void audit_report(void);
static int64_t s_hook_calls, s_hook_marked, s_hook_bytes, s_ring_marks, s_ring_bytes, s_tips;
static uint64_t s_report_ns;

static const CpuRingDesc *s_ring;
static uint64_t s_ring_base, s_ring_cap;
static uint32_t s_ring_prev;
static volatile long s_ring_lock;

#define MAX_BUMP_RINGS 8
#define MAX_BUMP_HALVES 4
typedef struct BumpRingState {
    uint64_t base, end, prev_cur;
    uint64_t pinned_ends[MAX_BUMP_HALVES];
    int num_pinned;
} BumpRingState;
static const CpuBumpRingDesc *s_bump_rings;
static size_t s_num_bump_rings;
static BumpRingState s_bump_state[MAX_BUMP_RINGS];

typedef struct Tip {
    uint64_t lo, hi;
    int when;
    int pinned;
} Tip;
static Tip s_tips_list[MAX_TIPS];
static int s_num_tips;

/* Blocks learned from tip hooks (block index and when they are tipped), published by count. */
static uint64_t s_tip_blocks[MAX_TIP_BLOCKS];
static int s_tip_block_when[MAX_TIP_BLOCKS];
/* Per learned block, the 4 KiB pages written since its last tip (256 bits). */
static uint64_t s_tip_dirty[MAX_TIP_BLOCKS][4];
/* Per learned block: on probation (not pinned: every write still faults, and a write fault on a
 * page the hooks did not mark since the last tip rejects the block), pinned, or rejected (another
 * writer uses it: never pinned). Pinning a block whose writers are not all hooked hid Spider-Man's
 * other vertex converters (web strands across the screen, 2026-11-28). */
enum { TIP_PROBATION = 0, TIP_PINNED = 1, TIP_REJECTED = 2 };
static int s_tip_state[MAX_TIP_BLOCKS];
static uint64_t s_tip_probation_end[MAX_TIP_BLOCKS];
static uint64_t s_submits;
static int s_num_tip_blocks;
static volatile long s_tip_block_lock;
static _Thread_local uint64_t t_last_tip_block = ~0ull;
static _Thread_local int t_last_tip_index = -1;

/* An installed hook with its counts (passed to the trampoline callbacks). */
typedef struct InstalledHook {
    const CpuWriteHook *hook;
    int64_t calls, marked;
} InstalledHook;
#define MAX_HOOKS 32
static InstalledHook s_installed[MAX_HOOKS];
static int s_num_installed;

typedef struct WrapFrame {
    uint64_t address, bytes, ret;
    InstalledHook *hook;
} WrapFrame;
static _Thread_local WrapFrame t_wrap[WRAP_DEPTH];
static _Thread_local int t_wrap_depth;

/* 1 when ORBIS_CPU_SIGNALS_AUDIT=1 (read once). */
static int audit_on(void)
{
    if (s_audit < 0) {
        const char *env = getenv("ORBIS_CPU_SIGNALS_AUDIT");
        s_audit = env && env[0] == '1';
        if (s_audit)
            printf("CPU write signals: audit mode, nothing pinned; writes into would-be pinned "
                   "memory are reported by instruction (ORBIS_CPU_SIGNALS_AUDIT)\n");
    }
    return s_audit;
}

/* Pins a range, or in audit mode only records it (the ring and tip blocks are checked by
 * cpu_signals_note_fault). */
static void pin_range(uint64_t address, uint64_t size)
{
    if (!audit_on())
        orbisgpu_cpu_pin(address, size, 1);
}

int cpu_signals_enabled(void)
{
    if (s_enabled < 0) {
        const char *env = getenv("ORBIS_CPU_SIGNALS");
        s_enabled = env && env[0] == '1';
        printf("CPU write signals (game hooks instead of write faults): %s (ORBIS_CPU_SIGNALS)\n",
               s_enabled ? "on" : "off");
    }
    return s_enabled;
}

/* Marks a range the game wrote and counts it; 1 when it needed marking. */
static int signal_range(uint64_t address, uint64_t bytes, int64_t *calls, int64_t *total)
{
    if (!bytes) {
        return 0;
    }
    __atomic_add_fetch(calls, 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(total, (int64_t)bytes, __ATOMIC_RELAXED);
    return orbisgpu_cpu_wrote(address, bytes);
}

/* The index of a learned tip block, or -1 (any thread; the count is published after the entry). */
static int tip_block_index(uint64_t block)
{
    const int n = __atomic_load_n(&s_num_tip_blocks, __ATOMIC_ACQUIRE);
    for (int i = 0; i < n; ++i) {
        if (s_tip_blocks[i] == block) {
            return i;
        }
    }
    return -1;
}

/* Sets the dirty bits of the pages of [lo, hi) in learned block `index` (lock-free). */
static void tip_mark_dirty(int index, uint64_t block, uint64_t lo, uint64_t hi)
{
    const uint64_t base = block << TIP_BLOCK_SHIFT;
    const uint64_t first = (lo > base ? lo - base : 0) >> 12;
    const uint64_t end = (hi < base + (1ull << TIP_BLOCK_SHIFT) ? hi - base : 1ull << TIP_BLOCK_SHIFT);
    const uint64_t last = (end - 1) >> 12;
    for (uint64_t page = first; page <= last; ++page) {
        uint64_t *word = &s_tip_dirty[index][page >> 6];
        const uint64_t bit = 1ull << (page & 63);
        if (!(__atomic_load_n(word, __ATOMIC_RELAXED) & bit)) {
            __atomic_fetch_or(word, bit, __ATOMIC_RELAXED);
        }
    }
}

/* Submits a learned block stays on probation (ORBIS_CPU_TIP_PROBATION, default 2000). */
static uint64_t probation_submits(void)
{
    static int64_t n = -1;
    if (n < 0) {
        const char *env = getenv("ORBIS_CPU_TIP_PROBATION");
        n = env && *env ? atoll(env) : 2000;
    }
    return (uint64_t)n;
}

/* Adds `block` to the learned blocks, on probation; its index (-1 when the table is full). */
static int tip_learn_block(uint64_t block, int when)
{
    while (__atomic_exchange_n(&s_tip_block_lock, 1, __ATOMIC_ACQUIRE)) {
    }
    int index = tip_block_index(block);
    const int n = s_num_tip_blocks;
    if (index < 0 && n < MAX_TIP_BLOCKS) {
        s_tip_blocks[n] = block;
        s_tip_block_when[n] = when;
        s_tip_state[n] = TIP_PROBATION;
        s_tip_probation_end[n] = __atomic_load_n(&s_submits, __ATOMIC_RELAXED) + probation_submits();
        __atomic_store_n(&s_num_tip_blocks, n + 1, __ATOMIC_RELEASE);
        index = n;
        printf("CPU write signals: shishi-odoshi block 0x%llx learned, on probation (%d blocks)\n",
               (unsigned long long)(block << TIP_BLOCK_SHIFT), n + 1);
    }
    __atomic_store_n(&s_tip_block_lock, 0, __ATOMIC_RELEASE);
    return index;
}

/* A tip hook's write [address, address + bytes): its 1 MiB blocks are learned and its pages set
 * dirty (marked written at the next tip once the block is pinned). 1 when every block of the range
 * is pinned (the caller then needs no mark of its own). */
static int learn_tip_blocks(uint64_t address, uint64_t bytes, int when)
{
    const uint64_t end = address + bytes;
    const uint64_t last = (end - 1) >> TIP_BLOCK_SHIFT;
    int all_pinned = 1;
    for (uint64_t block = address >> TIP_BLOCK_SHIFT; block <= last; ++block) {
        int index = block == t_last_tip_block ? t_last_tip_index : tip_block_index(block);
        if (index < 0) {
            index = tip_learn_block(block, when);
            if (index < 0) {
                all_pinned = 0;
                continue;
            }
        }
        t_last_tip_block = block;
        t_last_tip_index = index;
        tip_mark_dirty(index, block, address, end);
        all_pinned &= __atomic_load_n(&s_tip_state[index], __ATOMIC_ACQUIRE) == TIP_PINNED;
    }
    return all_pinned;
}

/* A hook's signal, counted for it and for all hooks (a tip hook learns its blocks instead). */
static void signal_hook(InstalledHook *ih, uint64_t address, uint64_t bytes)
{
    if (!bytes) {
        return;
    }
    __atomic_add_fetch(&ih->calls, 1, __ATOMIC_RELAXED);
    static int tips_on = -1; /* ORBIS_CPU_TIPS=0: tip hooks mark per call, nothing pinned (A/B) */
    if (tips_on < 0) {
        const char *env = getenv("ORBIS_CPU_TIPS");
        tips_on = !(env && env[0] == '0');
    }
    const int tip_when = ih->hook->tip & (CPU_TIP_AT_SUBMIT | CPU_TIP_AT_FLAG_RELEASE);
    if (tip_when && tips_on && learn_tip_blocks(address, bytes, tip_when) &&
        !audit_on()) {
        return;
    }
    if (signal_range(address, bytes, &s_hook_calls, &s_hook_bytes)) {
        __atomic_add_fetch(&ih->marked, 1, __ATOMIC_RELAXED);
        __atomic_add_fetch(&s_hook_marked, 1, __ATOMIC_RELAXED);
    }
}

/* The bytes a hook's count stands for (see CpuWriteHook). */
static uint64_t hook_bytes(const CpuWriteHook *hook, uint64_t count)
{
    if (!hook->unit) {
        return hook->fixed;
    }
    int64_t n = (int32_t)(uint32_t)count;
    if (n <= 0) {
        return 0;
    }
    if (hook->max_count && n > (int64_t)hook->max_count) {
        n = hook->max_count;
    }
    return (uint64_t)n * hook->unit;
}

/* Discards stale GPU pages on CPU_OVERWRITE_ALL hooks when ORBIS_CPU_OVERWRITE_DISCARD is on. */
static void maybe_discard_gpu_pages(const InstalledHook *ih, uint64_t address, uint64_t bytes)
{
    if (!(ih->hook->tip & CPU_OVERWRITE_ALL) || !bytes) {
        return;
    }
    static int discard_on = -1;
    if (discard_on < 0) {
        const char *env = getenv("ORBIS_CPU_OVERWRITE_DISCARD");
        discard_on = !(env && env[0] == '0');
        printf("CPU write signals: full-overwrite GPU page discard %s "
               "(ORBIS_CPU_OVERWRITE_DISCARD)\n",
               discard_on ? "on" : "off");
    }
    if (discard_on) {
        orbisgpu_discard_gpu_pages(address, bytes);
    }
}

/* Called by a site hook's trampoline: rcx = address, rdx = count, r8 = the installed hook. */
static void on_site(uint64_t address, uint64_t count, InstalledHook *ih)
{
    const uint64_t bytes = hook_bytes(ih->hook, count);
    maybe_discard_gpu_pages(ih, address, bytes);
    signal_hook(ih, address, bytes);
}

/* Called at a wrapped function's entry: rcx = address, rdx = count, r8 = the caller's return
 * address, r9 = the installed hook. */
static void on_wrap_enter(uint64_t address, uint64_t count, uint64_t ret, InstalledHook *ih)
{
    const int d = t_wrap_depth++;
    if (d >= WRAP_DEPTH) {
        printf("CPU write signals: wrapped functions nested deeper than %d\n", WRAP_DEPTH);
        fflush(stdout);
        abort();
    }
    t_wrap[d].address = address;
    t_wrap[d].bytes = hook_bytes(ih->hook, count);
    t_wrap[d].ret = ret;
    t_wrap[d].hook = ih;
    maybe_discard_gpu_pages(ih, address, t_wrap[d].bytes);
    signal_hook(ih, address, t_wrap[d].bytes);
}

/* Called when a wrapped function returns: marks its range again (every store is done now) and
 * returns the real return address. */
static uint64_t on_wrap_exit(void)
{
    const int d = --t_wrap_depth;
    signal_hook(t_wrap[d].hook, t_wrap[d].address, t_wrap[d].bytes);
    return t_wrap[d].ret;
}

/* ---- trampoline code (host Windows x64 calls from guest System V code) ---- */

static void emit(uint8_t *t, size_t *k, const void *bytes, size_t n)
{
    memcpy(t + *k, bytes, n);
    *k += n;
}

/* vmovdqu [rsp + 32 * i], ymm_i (store) or ymm_i, [rsp + 32 * i] (load), i = 0..15. */
static void emit_ymm(uint8_t *t, size_t *k, int load)
{
    for (int i = 0; i < 16; ++i) {
        const uint32_t disp = 32u * (uint32_t)i;
        const uint8_t op[] = {0xc5, (uint8_t)(i < 8 ? 0xfe : 0x7e), (uint8_t)(load ? 0x6f : 0x7f),
                              (uint8_t)(0x84 | ((i & 7) << 3)), 0x24,
                              (uint8_t)disp, (uint8_t)(disp >> 8), 0, 0};
        emit(t, k, op, sizeof(op));
    }
}

/* Skips the guest's red zone and saves flags, the registers a host call may change and ymm0-15. */
static void emit_save(uint8_t *t, size_t *k)
{
    static const uint8_t head[] = {0x48, 0x8d, 0x64, 0x24, 0x80, /* lea rsp, [rsp-128] */
                                   0x9c, 0x50, 0x51, 0x52, 0x56, 0x57, /* pushfq; rax rcx rdx rsi rdi */
                                   0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53, /* r8-r11 */
                                   0x48, 0x81, 0xec, 0x00, 0x02, 0x00, 0x00}; /* sub rsp, 512 */
    emit(t, k, head, sizeof(head));
    emit_ymm(t, k, 0);
}

/* Undoes emit_save. */
static void emit_restore(uint8_t *t, size_t *k)
{
    static const uint8_t tail[] = {0x48, 0x81, 0xc4, 0x00, 0x02, 0x00, 0x00, /* add rsp, 512 */
                                   0x41, 0x5b, 0x41, 0x5a, 0x41, 0x59, 0x41, 0x58, /* r11-r8 */
                                   0x5f, 0x5e, 0x5a, 0x59, 0x58, 0x9d, /* rdi rsi rdx rcx rax; popfq */
                                   0x48, 0x8d, 0xa4, 0x24, 0x80, 0x00, 0x00, 0x00}; /* lea rsp, [rsp+128] */
    emit_ymm(t, k, 1);
    emit(t, k, tail, sizeof(tail));
}

/* mov <r8 (8) or r9 (9) or r11 (11)>, imm64. */
static void emit_mov_imm(uint8_t *t, size_t *k, int reg, uint64_t value)
{
    const uint8_t op[] = {0x49, (uint8_t)(0xb8 + (reg - 8))};
    emit(t, k, op, sizeof(op));
    emit(t, k, &value, 8);
}

/* Calls fn with a 16-byte aligned stack and shadow space; upper ymm halves cleared first. */
static void emit_call(uint8_t *t, size_t *k, void *fn)
{
    static const uint8_t pre[] = {0xc5, 0xf8, 0x77, /* vzeroupper */
                                  0x55, 0x48, 0x89, 0xe5, /* push rbp; mov rbp, rsp */
                                  0x48, 0x83, 0xe4, 0xf0, 0x48, 0x83, 0xec, 0x20, /* align; shadow */
                                  0x48, 0xb8}; /* mov rax, imm64 */
    static const uint8_t post[] = {0xff, 0xd0, 0x48, 0x89, 0xec, 0x5d}; /* call rax; mov rsp, rbp; pop rbp */
    const uint64_t target = (uint64_t)(uintptr_t)fn;
    emit(t, k, pre, sizeof(pre));
    emit(t, k, &target, 8);
    emit(t, k, post, sizeof(post));
}

/* jmp [rip+0] followed by the target (14 bytes, no register changed). */
static void emit_jmp_abs(uint8_t *t, size_t *k, uint64_t target)
{
    static const uint8_t op[] = {0xff, 0x25, 0x00, 0x00, 0x00, 0x00};
    emit(t, k, op, sizeof(op));
    emit(t, k, &target, 8);
}

/* Writes `n` bytes of code at p. */
static void patch_code(uint8_t *p, const uint8_t *bytes, size_t n)
{
#ifdef _WIN32
    DWORD old_prot;
    VirtualProtect(p, n, PAGE_EXECUTE_READWRITE, &old_prot);
#endif
    memcpy(p, bytes, n);
#ifdef _WIN32
    VirtualProtect(p, n, old_prot, &old_prot);
    FlushInstructionCache(GetCurrentProcess(), p, n);
#endif
}

/* Installs a site hook (see CpuWriteHook); 1 on success. */
static int install_site(uint8_t *base, InstalledHook *ih, uint8_t *t)
{
    const CpuWriteHook *h = ih->hook;
    uint8_t *p = base + h->at;
    const size_t patch_len = h->patch_len ? h->patch_len : h->moved;
    if (patch_len < 14 || patch_len > 64 || h->moved > patch_len) {
        return 0;
    }
    size_t k = 0;
    emit_save(t, &k);
    emit(t, &k, h->args, h->args_len);
    emit_mov_imm(t, &k, 8, (uint64_t)(uintptr_t)ih);
    emit_call(t, &k, (void *)on_site);
    emit_restore(t, &k);
    emit(t, &k, p, h->moved);
    emit_jmp_abs(t, &k, (uint64_t)(uintptr_t)(base + (h->resume ? h->resume : h->at + patch_len)));
    uint8_t patch[64];
    size_t n = 0;
    emit_jmp_abs(patch, &n, (uint64_t)(uintptr_t)t);
    memset(patch + n, 0xcc, patch_len - n);
    patch_code(p, patch, patch_len);
    return 1;
}

/* Installs a function wrapper (see CpuWriteHook): an exit stub the function returns to and an
 * entry trampoline in front of the moved prologue; 1 on success. */
static int install_wrap(uint8_t *base, InstalledHook *ih, uint8_t *t)
{
    const CpuWriteHook *h = ih->hook;
    uint8_t *p = base + h->at;
    if (h->moved < 13 || h->moved > 64) {
        return 0;
    }
    uint8_t *ex = t, *en = t + TRAMPOLINE_SIZE / 2;
    static const uint8_t slot[] = {0x48, 0x83, 0xec, 0x08}; /* sub rsp, 8: the real return address */
    static const uint8_t store_ret[] = {0x48, 0x89, 0x84, 0x24, 0x00, 0x00, 0x00, 0x00};
    static const uint8_t ret[] = {0xc3}, pop_r11[] = {0x41, 0x5b}, r8_r11[] = {0x4d, 0x89, 0xd8},
                         push_r11[] = {0x41, 0x53};
    size_t k = 0;
    emit(ex, &k, slot, sizeof(slot));
    emit_save(ex, &k);
    emit_call(ex, &k, (void *)on_wrap_exit);
    const uint32_t slot_off = SAVED_BYTES + 128; /* mov [rsp + slot_off], rax */
    emit(ex, &k, store_ret, 4);
    emit(ex, &k, &slot_off, 4);
    emit_restore(ex, &k);
    emit(ex, &k, ret, sizeof(ret));
    size_t m = 0;
    emit(en, &m, pop_r11, sizeof(pop_r11)); /* the caller's return address */
    emit_save(en, &m);
    emit(en, &m, h->args, h->args_len);
    emit(en, &m, r8_r11, sizeof(r8_r11));
    emit_mov_imm(en, &m, 9, (uint64_t)(uintptr_t)ih);
    emit_call(en, &m, (void *)on_wrap_enter);
    emit_restore(en, &m);
    emit_mov_imm(en, &m, 11, (uint64_t)(uintptr_t)ex);
    emit(en, &m, push_r11, sizeof(push_r11)); /* the function returns to the exit stub */
    emit(en, &m, p, h->moved);
    emit_jmp_abs(en, &m, (uint64_t)(uintptr_t)(p + h->moved));
    uint8_t patch[64];
    size_t n = 0;
    emit_mov_imm(patch, &n, 11, (uint64_t)(uintptr_t)en);
    static const uint8_t jmp_r11[] = {0x41, 0xff, 0xe3};
    emit(patch, &n, jmp_r11, sizeof(jmp_r11));
    memset(patch + n, 0xcc, h->moved - n);
    patch_code(p, patch, h->moved);
    return 1;
}

int cpu_signals_install(uint8_t *base, const CpuWriteHook *hooks, size_t count)
{
    int installed = 0;
    for (size_t i = 0; i < count; ++i) {
        const CpuWriteHook *h = &hooks[i];
        if (h->moved > h->expected_len || memcmp(base + h->at, h->expected, h->expected_len) != 0) {
            printf("CPU write signal '%s': bytes at eboot.bin+0x%llx differ (other build?), not "
                   "installed\n", h->name, (unsigned long long)h->at);
            continue;
        }
        uint8_t *t = s_num_installed < MAX_HOOKS ? host_alloc_exec(TRAMPOLINE_SIZE) : NULL;
        InstalledHook *ih = &s_installed[s_num_installed];
        ih->hook = h;
        const int ok = t && (h->wrap ? install_wrap(base, ih, t) : install_site(base, ih, t));
        s_num_installed += ok;
        printf("CPU write signal '%s' (%s) at eboot.bin+0x%llx: %s\n", h->name,
               h->wrap ? "function wrapper: entry and return" : "site", (unsigned long long)h->at,
               ok ? "installed" : "not installed (layout)");
        installed += ok;
    }
    fflush(stdout);
    return installed;
}

void cpu_signals_register_ring(const CpuRingDesc *ring)
{
    const char *env = getenv("ORBIS_CPU_RING");
    if (!(env && env[0] == '1')) {
        printf("CPU ring: off (ORBIS_CPU_RING=1 pins the game's per-frame ring and marks it at "
               "submits)\n");
        return;
    }
    s_ring = ring;
    printf("CPU ring: registered (state at *0x%llx; ORBIS_CPU_RING)\n",
           (unsigned long long)ring->state_slot);
}

void cpu_signals_register_bump_rings(const CpuBumpRingDesc *rings, size_t count)
{
    const char *env = getenv("ORBIS_CPU_RING");
    if (!(env && env[0] == '1')) {
        printf("CPU bump rings: off (ORBIS_CPU_RING=1 pins and tracks bump pools at submits)\n");
        return;
    }
    s_bump_rings = rings;
    s_num_bump_rings = count > MAX_BUMP_RINGS ? MAX_BUMP_RINGS : count;
    printf("CPU bump rings: registered %zu pools (ORBIS_CPU_RING)\n", s_num_bump_rings);
}

void cpu_signals_add_tip(uint64_t address, uint64_t size, int when)
{
    if (s_num_tips >= MAX_TIPS || !size) {
        return;
    }
    s_tips_list[s_num_tips++] = (Tip){address, address + size, when, 0};
    printf("CPU write signals: shishi-odoshi range 0x%llx..0x%llx (marked written at %s)\n",
           (unsigned long long)address, (unsigned long long)(address + size),
           when == CPU_TIP_AT_SUBMIT ? "submits" : when == CPU_TIP_AT_FLAG_RELEASE
                                                       ? "GPU flag-wait releases"
                                                       : "submits and flag-wait releases");
}

/* The ring at a submit: pinned whole when new (or moved), else what was allocated since the
 * previous submit (plus the last allocation) is marked written. Caller holds s_ring_lock. */
static void ring_on_submit(void)
{
    const uint8_t *state = *(const uint8_t *const *)(uintptr_t)s_ring->state_slot;
    if (!state) {
        return;
    }
    const uint64_t base = *(const volatile uint64_t *)(state + s_ring->base_off);
    const uint32_t cap = *(const volatile uint32_t *)(state + s_ring->capacity_off);
    const uint32_t cur = *(const volatile uint32_t *)(state + s_ring->offset_off);
    const uint32_t last = *(const volatile uint32_t *)(state + s_ring->last_size_off);
    if (!base || !cap || cap > (1u << 30) || cur > cap) {
        return;
    }
    if (base != s_ring_base || cap != s_ring_cap) {
        s_ring_base = base;
        s_ring_cap = cap;
        s_ring_prev = cur;
        pin_range(base, cap);
        printf("CPU ring: 0x%llx..0x%llx (%.1f MiB) pinned\n", (unsigned long long)base,
               (unsigned long long)(base + cap), cap / 1048576.0);
        return;
    }
    const uint64_t end = (uint64_t)cur + last < cap ? (uint64_t)cur + last : cap;
    if (cur >= s_ring_prev) {
        signal_range(base + s_ring_prev, end - s_ring_prev, &s_ring_marks, &s_ring_bytes);
    } else {
        signal_range(base + s_ring_prev, cap - s_ring_prev, &s_ring_marks, &s_ring_bytes);
        signal_range(base, end, &s_ring_marks, &s_ring_bytes);
    }
    s_ring_prev = cur;
}

/* Marks written the pages of learned block `index` set dirty since its last tip, run by run. */
static void tip_block(int index, int64_t *bytes)
{
    const uint64_t base = s_tip_blocks[index] << TIP_BLOCK_SHIFT;
    uint64_t bits[4];
    for (int w = 0; w < 4; ++w) {
        bits[w] = __atomic_exchange_n(&s_tip_dirty[index][w], 0, __ATOMIC_ACQ_REL);
    }
    int run_start = -1;
    for (int page = 0; page <= 256; ++page) {
        const int dirty = page < 256 && ((bits[page >> 6] >> (page & 63)) & 1);
        if (dirty && run_start < 0) {
            run_start = page;
        } else if (!dirty && run_start >= 0) {
            signal_range(base + ((uint64_t)run_start << 12), (uint64_t)(page - run_start) << 12,
                         &s_tips, bytes);
            run_start = -1;
        }
    }
}

/* Tips the shishi-odoshi ranges and learned blocks marked for `when` (pinning ranges on first
 * use). */
static void tip(int when)
{
    int64_t ignored = 0;
    const int blocks = __atomic_load_n(&s_num_tip_blocks, __ATOMIC_ACQUIRE);
    for (int i = 0; i < blocks; ++i) {
        if (!(s_tip_block_when[i] & when)) {
            continue;
        }
        if (__atomic_load_n(&s_tip_state[i], __ATOMIC_ACQUIRE) == TIP_PINNED) {
            tip_block(i, &ignored);
        } else {
            for (int w = 0; w < 4; ++w) { /* the probation check counts from the last tip */
                __atomic_store_n(&s_tip_dirty[i][w], 0, __ATOMIC_RELEASE);
            }
        }
    }
    for (int i = 0; i < s_num_tips; ++i) {
        Tip *t = &s_tips_list[i];
        if (!t->pinned) {
            t->pinned = 1;
            pin_range(t->lo, t->hi - t->lo);
        }
        if (t->when & when) {
            signal_range(t->lo, t->hi - t->lo, &s_tips, &ignored);
        }
    }
}

/* Prints and clears the 5 s counts when due. */
static void maybe_report(void)
{
    const uint64_t now = time_monotonic_ns();
    if (!s_report_ns) {
        s_report_ns = now;
        return;
    }
    if (now - s_report_ns < 5000000000ull) {
        return;
    }
    s_report_ns = now;
    int states[3] = {0, 0, 0};
    const int blocks = __atomic_load_n(&s_num_tip_blocks, __ATOMIC_ACQUIRE);
    for (int i = 0; i < blocks; ++i) {
        ++states[__atomic_load_n(&s_tip_state[i], __ATOMIC_ACQUIRE)];
    }
    printf("CPU write signals (5 s): hooks %lld calls (%lld needed marking), %.1f MiB without a "
           "fault; ring %lld marks, %.1f MiB; shishi-odoshi tips %lld (blocks: %d pinned, %d on "
           "probation, %d rejected)\n",
           (long long)__atomic_exchange_n(&s_hook_calls, 0, __ATOMIC_RELAXED),
           (long long)__atomic_exchange_n(&s_hook_marked, 0, __ATOMIC_RELAXED),
           __atomic_exchange_n(&s_hook_bytes, 0, __ATOMIC_RELAXED) / 1048576.0,
           (long long)__atomic_exchange_n(&s_ring_marks, 0, __ATOMIC_RELAXED),
           __atomic_exchange_n(&s_ring_bytes, 0, __ATOMIC_RELAXED) / 1048576.0,
           (long long)__atomic_exchange_n(&s_tips, 0, __ATOMIC_RELAXED), states[TIP_PINNED],
           states[TIP_PROBATION], states[TIP_REJECTED]);
    uint64_t reads = 0, writes = 0;
    orbisgpu_take_fault_counts(&reads, &writes);
    printf("  GPU-tracked page faults (5 s): %llu writes, %llu reads; per hook (calls / needed "
           "marking):", (unsigned long long)writes, (unsigned long long)reads);
    for (int i = 0; i < s_num_installed; ++i) {
        printf(" %s %lld/%lld", s_installed[i].hook->name,
               (long long)__atomic_exchange_n(&s_installed[i].calls, 0, __ATOMIC_RELAXED),
               (long long)__atomic_exchange_n(&s_installed[i].marked, 0, __ATOMIC_RELAXED));
    }
    printf("\n");
    audit_report();
    fflush(stdout);
}

/* Pins the learned blocks whose probation ended without a foreign writer. Caller holds s_ring_lock. */
static void end_probations(void)
{
    const uint64_t submits = __atomic_add_fetch(&s_submits, 1, __ATOMIC_RELAXED);
    const int blocks = __atomic_load_n(&s_num_tip_blocks, __ATOMIC_ACQUIRE);
    for (int i = 0; i < blocks; ++i) {
        if (__atomic_load_n(&s_tip_state[i], __ATOMIC_ACQUIRE) != TIP_PROBATION ||
            submits < s_tip_probation_end[i]) {
            continue;
        }
        int expected = TIP_PROBATION;
        if (__atomic_compare_exchange_n(&s_tip_state[i], &expected, TIP_PINNED, 0, __ATOMIC_ACQ_REL,
                                        __ATOMIC_ACQUIRE)) {
            pin_range(s_tip_blocks[i] << TIP_BLOCK_SHIFT, 1ull << TIP_BLOCK_SHIFT);
            printf("CPU write signals: shishi-odoshi block 0x%llx pinned (only hooked writers seen)\n",
                   (unsigned long long)(s_tip_blocks[i] << TIP_BLOCK_SHIFT));
        }
    }
}

/* Tracks pointer-based bump pools at submits: pins + discards stale GPU pages on reset/flip. */
static void bump_rings_on_submit(void)
{
    for (size_t i = 0; i < s_num_bump_rings; ++i) {
        const CpuBumpRingDesc *r = &s_bump_rings[i];
        const uint64_t cur = *(const volatile uint64_t *)(uintptr_t)r->cur_slot;
        const uint64_t end = *(const volatile uint64_t *)(uintptr_t)r->end_slot;
        if (!cur || !end || cur > end || end - cur > (64ull << 20)) {
            continue;
        }
        BumpRingState *st = &s_bump_state[i];
        if (end != st->end || cur < st->prev_cur) {
            st->end = end;
            st->base = cur;
            st->prev_cur = cur;
            int already_pinned = 0;
            for (int h = 0; h < st->num_pinned; ++h) {
                if (st->pinned_ends[h] == end) {
                    already_pinned = 1;
                    break;
                }
            }
            if (!already_pinned) {
                if (st->num_pinned < MAX_BUMP_HALVES) {
                    st->pinned_ends[st->num_pinned++] = end;
                }
                pin_range(cur, end - cur);
                printf("CPU bump ring[%zu]: 0x%llx..0x%llx (%.1f MiB) pinned\n", i,
                       (unsigned long long)cur, (unsigned long long)end, (end - cur) / 1048576.0);
            }
            if (!audit_on()) {
                orbisgpu_discard_gpu_pages(cur, end - cur);
            }
        } else if (cur > st->prev_cur) {
            signal_range(st->prev_cur, cur - st->prev_cur, &s_ring_marks, &s_ring_bytes);
            st->prev_cur = cur;
        }
    }
}

void cpu_signals_on_submit(void)
{
    while (__atomic_exchange_n(&s_ring_lock, 1, __ATOMIC_ACQUIRE)) {
    }
    if (cpu_signals_enabled()) {
        end_probations();
        if (s_ring) {
            ring_on_submit();
        }
        if (s_num_bump_rings) {
            bump_rings_on_submit();
        }
        tip(CPU_TIP_AT_SUBMIT);
    }
    maybe_report();
    __atomic_store_n(&s_ring_lock, 0, __ATOMIC_RELEASE);
}

void cpu_signals_on_flag_release(void)
{
    if (s_enabled != 1 || (!s_num_tips && !__atomic_load_n(&s_num_tip_blocks, __ATOMIC_ACQUIRE))) {
        return;
    }
    while (__atomic_exchange_n(&s_ring_lock, 1, __ATOMIC_ACQUIRE)) {
    }
    tip(CPU_TIP_AT_FLAG_RELEASE);
    __atomic_store_n(&s_ring_lock, 0, __ATOMIC_RELEASE);
}

/* The kind of would-be pinned memory `address` is in (1 learned tip block, 2 the ring), or 0. */
static int audit_kind(uint64_t address)
{
    if (s_ring_cap && address >= s_ring_base && address < s_ring_base + s_ring_cap)
        return 2;
    return tip_block_index(address >> TIP_BLOCK_SHIFT) >= 0 ? 1 : 0;
}

/* A write fault on a block on probation: unless the hooks marked that page since the last tip,
 * another writer uses the block, and it is rejected (never pinned). */
static void probation_check(uint64_t rip, uint64_t address)
{
    const int index = tip_block_index(address >> TIP_BLOCK_SHIFT);
    if (index < 0 || __atomic_load_n(&s_tip_state[index], __ATOMIC_ACQUIRE) != TIP_PROBATION)
        return;
    const uint64_t page = (address - (s_tip_blocks[index] << TIP_BLOCK_SHIFT)) >> 12;
    if (__atomic_load_n(&s_tip_dirty[index][page >> 6], __ATOMIC_ACQUIRE) & (1ull << (page & 63)))
        return;
    int expected = TIP_PROBATION;
    if (__atomic_compare_exchange_n(&s_tip_state[index], &expected, TIP_REJECTED, 0,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        char where[128];
        debug_name_address(rip, ADDRESS_GUEST, where, sizeof(where));
        printf("CPU write signals: shishi-odoshi block 0x%llx rejected: written by %s (0x%llx), not "
               "by its hooks\n",
               (unsigned long long)(s_tip_blocks[index] << TIP_BLOCK_SHIFT), where,
               (unsigned long long)address);
    }
}

void cpu_signals_note_fault(uint64_t rip, uint64_t address, int is_write)
{
    if (!is_write)
        return;
    if (__atomic_load_n(&s_num_tip_blocks, __ATOMIC_ACQUIRE))
        probation_check(rip, address);
    if (s_audit != 1)
        return;
    const int kind = audit_kind(address);
    if (!kind)
        return;
    while (__atomic_exchange_n(&s_audit_lock, 1, __ATOMIC_ACQUIRE)) {
    }
    for (int i = 0; i < AUDIT_SITES; ++i) {
        AuditSite *a = &s_audit_sites[i];
        if (a->count && (a->rip != rip || a->kind != kind))
            continue;
        a->rip = rip;
        a->kind = kind;
        a->count++;
        a->last_data = address;
        break;
    }
    __atomic_store_n(&s_audit_lock, 0, __ATOMIC_RELEASE);
}

/* Prints and clears the audit sites (every 5 s, with the statistics). */
static void audit_report(void)
{
    if (s_audit != 1)
        return;
    while (__atomic_exchange_n(&s_audit_lock, 1, __ATOMIC_ACQUIRE)) {
    }
    printf("  Audit (5 s): writes that fault in would-be pinned memory, by instruction:");
    for (int i = 0; i < AUDIT_SITES; ++i) {
        AuditSite *a = &s_audit_sites[i];
        if (!a->count)
            continue;
        char where[128];
        debug_name_address(a->rip, ADDRESS_GUEST, where, sizeof(where));
        printf(" %s [%s] x%llu (0x%llx);", where, a->kind == 2 ? "ring" : "tip block",
               (unsigned long long)a->count, (unsigned long long)a->last_data);
    }
    printf("\n");
    memset(s_audit_sites, 0, sizeof(s_audit_sites));
    __atomic_store_n(&s_audit_lock, 0, __ATOMIC_RELEASE);
}
