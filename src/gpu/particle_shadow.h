// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* inFamous particle shadow (ORBIS_PARTICLE_SHADOW=1).
 *
 * The engine reads each particle system's 48-byte GPU record (live count at +4, events at +0x28,
 * bbox) on the CPU one frame after the GPU wrote it, and waits ~9.5 ms for the GPU each time
 * (eboot+0x3f3eff). The shadow keeps a host copy of every record instead, filled asynchronously:
 * the game's record carve (eboot+0x3f04dc, patch) registers the record and the frame's spawn
 * count; the renderer copies the record's 48 bytes to host memory right after each dispatch that
 * binds it and stores them when the GPU is done (no wait). Later patches read the copies.
 *
 * Step 1 (this file's first version): registration + capture + a check against the value the game
 * reads (eboot+0x3f3f02, diagnostic), with no change to what the game does. */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ORBIS_PARTICLE_SHADOW=1: shadow + diagnostic only; =2: also step 3 (read once). Returns the
 * level (0, 1 or 2). */
int orbisgpu_ps_enabled(void);
/* Step 3 (level 2), eboot+0x3f3eff: replaces the live-count read of system `obj`'s record
 * `record` (last frame's). Returns an upper bound of that count without touching GPU data:
 * the previous record's true count (shadow, landed by now) + the spawns registered with this
 * record; 0xffffffff = unknown record, read the GPU's value as the game did. */
uint32_t orbisgpu_ps_bound(uint64_t obj, uint64_t record);
/* Step 2 (level 2), eboot+0x3f02ad: the frame's particle output buffer ("B out") was carved;
 * the renderer zero-fills it on the GPU before the first dispatch that binds it, so slots past
 * the real survivors read as dead particles next frame (lifetime 0). */
void orbisgpu_ps_note_bout(uint64_t obj, uint64_t va, uint32_t size);
/* Level 2, child emitters (eboot+0x3effe3, +0x3f7010): the parent system's particle count as a
 * child uses it (its spawn count and the descriptor over the parent's particles). The engine's
 * const+8 holds the bound; children need the real count (a dying parent has 0 particles while the
 * bound still counts last frame's): exact when the parent's last record already landed, else
 * min(bound, the record before); the engine's 0 stays 0. */
uint32_t orbisgpu_ps_parent_count(uint64_t parent);
/* Variant carrying the caller site (1: +0x3effe3, 2: +0x3f7010, 3: +0x3f3cbb, 4: +0x3f3cca). */
uint32_t orbisgpu_ps_parent_count_site(uint64_t parent, uint32_t site);
/* 1 when ORBIS_PS_GPU_CHILD is active (default on at ORBIS_PARTICLE_SHADOW >= 2; =0 to disable):
 * site 1 hands the upper bound to the CPU and the GPU patches child_cb+0x0c from the parent's
 * record right before each child emitter dispatch. */
int orbisgpu_ps_gpu_child_enabled(void);
/* 1 when ORBIS_PS_GPU_ONLY=1 at level 2 (2026-12-04, A/B): no CPU-side child counts at all; the
 * four child sites return the engine's own value and only the GPU child fix corrects children
 * (forces ORBIS_PS_GPU_CHILD on). */
int orbisgpu_ps_gpu_only(void);
/* The record carve: `record` (guest address) now belongs to system `obj`; `spawns` new particles
 * this frame. */
void orbisgpu_ps_note_record(uint64_t obj, uint64_t record, uint32_t spawns);
/* Diagnostic: the game just read `value` as system `obj`'s live count (its record is at
 * obj+0xf0); compared with the shadow's copy, counted in the 5 s line. */
void orbisgpu_ps_check_read(uint64_t obj, uint32_t value);

#ifdef __cplusplus
}

namespace ParticleShadow {
/* Renderer side (GPU command thread). */
bool Enabled();
/* A registered record: its 48 bytes are captured after dispatches that bind it. */
bool Watched(uint64_t va);
/* The GPU finished writing the record at `va`: `data` holds its 48 bytes. */
void OnCaptured(uint64_t va, const uint8_t* data);
/* Step 2: a registered B out starting at `va` and not filled yet: its size, and it is taken. */
bool TakeFill(uint64_t va, uint32_t* size);
/* Step 3, GPU side: for a dispatch binding the record at `record_va` (this frame's), the system's
 * constant block and the previous record, whose live count (+4) is this frame's true old count;
 * false when the engine did not use the bound this frame. The renderer copies prev+4 into the
 * bound constant block's +8 on the GPU before the dispatch, so the shaders' own bound
 * (tid < const+8 + emitted) is exact and threads past the real particles do nothing. */
bool ConstFixFor(uint64_t record_va, uint64_t* cb, uint64_t* prev_record);
void NoteConstFix(bool done);
/* GPU child fix (2026-12-04): for a child emitter dispatch binding `record_va` and the bound
 * buffer addresses `buf_vas[0..num_bufs)`, locates a bound foreign B out (parent's A in) and
 * returns the child constant block + parent record whose dword 1 (+4) holds its true count. */
struct ChildFixInfo {
    uint64_t cb = 0;            // child's constant block (+0x0c receives parent live count)
    uint64_t parent_record = 0; // parent record matching the bound parent A in buffer
    uint64_t parent_bout = 0;   // bound parent A in (B out from parent's frame)
    bool mode1 = false;         // [child_params+0x100] == 1 (const+0x10 was min(req, parent))
};
bool ChildFixFor(uint64_t record_va, const uint64_t* buf_vas, uint32_t num_bufs,
                 ChildFixInfo* out);
void NoteChildFix(bool done, bool mode1);
/* Level 2: for a dispatch binding the record at `record_va`, the B out carved with it (guest
 * address, bytes) and the particle stride (bytes). The renderer fills B out's slots past the GPU's
 * live count with copies of real particles after the dispatches that write it (child emitters
 * sample a parent's buffer over the upper bound). */
struct TailInfo {
    uint64_t bout = 0;   // B out carved with the record (guest address)
    uint32_t bytes = 0;  // its size
    uint32_t stride = 0; // particle size in bytes
    uint64_t prev_record = 0, prev_bout = 0; // the system's previous frame (0: unknown)
    uint32_t prev_bytes = 0;
};
bool TailFor(uint64_t record_va, TailInfo* out);
/* Level 2: the system's constant block (guest address) and its bytes as the CPU left them when
 * the record at `record_va` was carved (0x60 bytes). The CPU rewrites the same block every frame
 * and no longer waits for the GPU, so by the time the renderer binds this frame's copy the guest
 * memory may hold the next frame's values (emitter transforms: trails stretched); the renderer
 * writes this snapshot into the bound copy before the frame's dispatches. */
bool CbSnapshotFor(uint64_t record_va, uint64_t* cb, uint8_t* out, uint32_t* len);
void NoteCbSnap(bool applied, bool guest_changed);
/* Diagnostic (ORBIS_PS_RACE=1): guest bytes without faulting (backing view, else a checked
 * process read); false when not readable. */
bool SafeReadGuest(uint64_t va, void* out, uint32_t n);
/* A registered particle output buffer (B out; next frame's A in): GPU-written. */
bool IsBout(uint64_t va);
/* Diagnostic: one sampled input binding of a particle dispatch: the guest bytes when the dispatch
 * was recorded vs the bytes the GPU had bound right before it ran (ignore: a byte range the
 * shadow itself rewrites, e.g. const+8). Tallied per shader / binding. */
void NoteRaceCheck(uint32_t pgm_hash, uint32_t binding, uint32_t size, bool ring, const uint8_t* at_record,
                   const uint8_t* at_gpu, uint32_t ignore_lo, uint32_t ignore_hi);
/* Diagnostic (ORBIS_PS_INSTDIAG=1, any level): the previous frame's GPU live count for the system
 * owning `record_va` (~0u: unknown), to pick dispatches worth sampling. */
uint32_t PrevLive(uint64_t record_va);
/* Diagnostic: `rec` = the record's 48 bytes after a sim dispatch, `inst` = up to 64 of its render
 * instances (96 bytes each) from the instance pool; prev_live as above. Counts anomalies. */
void AnalyzeInstances(const uint8_t* rec, const uint8_t* inst, uint32_t prev_live, uint32_t pgm_hash);
/* Diagnostic: a buffer binding at `va` (any stage); counted when it is a particle constant block. */
void NoteBufferBind(uint64_t va, uint32_t pgm_hash, bool compute);
} // namespace ParticleShadow
#endif
