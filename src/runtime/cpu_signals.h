// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* CPU write signals: the game's own code says when it wrote memory the GPU reads, instead of a
 * page-protection fault saying it. The GPU write tracking write-protects every page it uploaded
 * and learns about the next CPU store from the fault; for data the game rewrites every frame that
 * is a fault (and a draw-pipe drain) per page per frame. Here a game patch file names the places
 * where the game writes such data, and the signal marks the range CPU-modified without a fault
 * (orbisgpu_cpu_wrote: uploaded at its next GPU use):
 *
 *  - hooks (CpuWriteHook tables, per game): at a code site, or around a whole function (marked at
 *    entry and again at return, after every store), the address and size come from the guest
 *    registers there;
 *  - a per-frame ring (CpuRingDesc): the game's ring allocator state, read at every submit; the
 *    ring is pinned (never write-protected) and what was allocated since the previous submit is
 *    marked written;
 *  - shishi-odoshi: pinned memory the CPU fills freely, marked written in one go when the game says
 *    the data is ready (at a submit, or when a GPU wait on a CPU-written flag is released). Learned
 *    from a hook (`tip` in its table entry: the 1 MiB blocks its writes land in, no addresses in the
 *    game's file) or given as a fixed range (cpu_signals_add_tip).
 *
 * Correct by the label contract: the game rewrites data the GPU reads only after the GPU label of
 * its previous use, and submits the work that reads it after writing it. ORBIS_CPU_SIGNALS=1 turns
 * the hooks on (per game in its ini); ORBIS_CPU_RING=1 the ring; tips are on when a game adds them
 * and ORBIS_CPU_SIGNALS=1. Statistics every 5 s. */
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* When a shishi-odoshi range, or a tip hook's learned blocks, are marked written; CPU_OVERWRITE_ALL
 * discards GPU-modified whole pages on entry before the hook's function overwrites every byte. */
enum { CPU_TIP_AT_SUBMIT = 1, CPU_TIP_AT_FLAG_RELEASE = 2, CPU_OVERWRITE_ALL = 4 };

/* One hook site. At eboot+`at` the `expected` bytes are checked; the first `moved` of them must be
 * position independent (no rip-relative operand, no branch, nothing jumping into them).
 *  - Site hook (wrap = 0): `patch_len` bytes (0: `moved`; at least 14) are overwritten by a jump to
 *    a trampoline that runs `args`, signals, runs the moved bytes and continues at eboot+`resume`
 *    (0: at + patch_len).
 *  - Function wrapper (wrap = 1, at a function entry, r11 free there, moved >= 13): signals at entry
 *    and again when the function returns.
 * `args` is machine code that sets rcx = address and edx = count from the guest registers, which
 * are unchanged at that point. The range is rcx + [0, count * unit) with count a signed 32-bit
 * value (nothing when <= 0), clamped to max_count when set; unit 0: `fixed` bytes from rcx.
 * `tip` (CPU_TIP_AT_SUBMIT / CPU_TIP_AT_FLAG_RELEASE, 0: none): the hook feeds a shishi-odoshi
 * instead of marking each call. The 1 MiB blocks its writes land in are learned and pinned once
 * (no fault while the game writes); each call only sets the written 4 KiB pages dirty (lock-free),
 * and at every submit (or flag-wait release) the pages written since the previous tip are marked
 * written, run by run. A binding that uploads pages mid-write sees them dirty again at the next
 * tip; pages not written since are not uploaded again (marking whole blocks at every submit cost
 * Spider-Man 14.7 -> 9.4 FPS: it submits ~38 times a frame). For data the game rewrites every
 * frame and submits after writing (vertex streams). */
typedef struct CpuWriteHook {
    const char *name;
    int wrap;
    uint64_t at;
    const uint8_t *expected;
    size_t expected_len;
    size_t moved;
    size_t patch_len;
    uint64_t resume;
    const uint8_t *args;
    size_t args_len;
    uint32_t unit;
    uint32_t fixed;
    uint32_t max_count;
    int tip;
} CpuWriteHook;

/* A game's per-frame ring allocator: *state_slot points to its state, which holds the ring base
 * (u64), capacity (u32), current offset (u32) and last allocation size (u32) at these offsets. */
typedef struct CpuRingDesc {
    uint64_t state_slot;
    uint32_t base_off, capacity_off, offset_off, last_size_off;
} CpuRingDesc;

/* Pointer-based per-frame bump ring (cur <= end): at submits, pins [cur, end), discards stale GPU
 * pages on half-flip/reset, and marks [prev_cur, cur) written. */
typedef struct CpuBumpRingDesc {
    uint64_t cur_slot; /* address of uint64_t current bump pointer */
    uint64_t end_slot; /* address of uint64_t end pointer */
} CpuBumpRingDesc;

/* 1 when ORBIS_CPU_SIGNALS=1 (read once, logged). */
int cpu_signals_enabled(void);

/* Installs the hooks of a table into the module at `base` (each one checked; a mismatch is logged
 * and skipped). Returns how many were installed. */
int cpu_signals_install(uint8_t *base, const CpuWriteHook *hooks, size_t count);

/* Registers the game's per-frame ring (with ORBIS_CPU_RING=1; logged). */
void cpu_signals_register_ring(const CpuRingDesc *ring);

/* Registers pointer-based per-frame bump rings (with ORBIS_CPU_RING=1; logged). */
void cpu_signals_register_bump_rings(const CpuBumpRingDesc *rings, size_t count);

/* Adds a shishi-odoshi range (up to 8), pinned at the first submit. */
void cpu_signals_add_tip(uint64_t address, uint64_t size, int when);

/* The game submitted command buffers (graphics or async compute), on its thread. */
void cpu_signals_on_submit(void);

/* A graphics WaitRegMem on memory was released (GPU command thread). */
void cpu_signals_on_flag_release(void);

/* A fault the GPU library resolved (ORBIS_CPU_SIGNALS_AUDIT=1: writes into would-be pinned memory are
 * counted by instruction). */
void cpu_signals_note_fault(uint64_t rip, uint64_t address, int is_write);

#ifdef __cplusplus
}
#endif
