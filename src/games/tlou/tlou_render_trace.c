// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Option 1 Phase 2: Passive Tracer
 * Non-invasive telemetry hooks for ndgi graphics calls in The Last of Us Remastered.
 *
 * Hooks:
 *   - NdgiDrawIndexed  (eboot.bin+0x98a3c0): draws, indices, instances, callers
 *   - NdgiDispatchDirect (eboot.bin+0x98a500): compute passes, threadgroups, sync tokens
 *   - WaitOnContextDone (eboot.bin+0x9926f0): frame boundary synchronization
 *   - CreateRawBuffer  (eboot.bin+0x9a48f0): raw buffer creation, size, memory types
 *
 * All hooks preserve all register returns (unsigned __int128 -> rax/rdx).
 * Enabled by setting ORBIS_RENDER_TRACE=1.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stddef.h>
#include <inttypes.h>

#include "tlou_render_trace.h"
#include "loader/module.h"
#include "runtime/runtime.h"
#include "gpu/orbisgpu.h"

/* The monotonic clock in nanoseconds (hle/libkernel/time.c). */
uint64_t time_monotonic_ns(void);

/* Whether the tracer is installed, and the main module's base. */
static int g_trace_enabled = 0;
static unsigned char *g_main_base = NULL;

/* ---- Function Signatures and Trampoline Pointers ----
 * The hooked functions; the originals run through their trampolines. Main: (ctx, indexCount,
 * firstIndex, baseVertex); Step0/instanced: (ctx, indexCount, instanceCount, firstIndex). */
typedef unsigned __int128(ORBIS_ABI *DrawIndexedFn)(void *ctx, uint32_t a1, uint32_t a2,
                                                    uint32_t a3);
typedef unsigned __int128(ORBIS_ABI *DrawAutoFn)(void *ctx, uint32_t count, uint32_t firstIndex);
typedef unsigned __int128(ORBIS_ABI *DispatchDirectFn)(void *ctx, uint32_t gx, uint32_t gy,
                                                       uint32_t gz, void *token);
typedef unsigned __int128(ORBIS_ABI *WaitDoneFn)(void *ctx, void *arg2);
typedef unsigned __int128(ORBIS_ABI *CreateRawBufferFn)(void *buf, void *arg2, uint32_t *pHeap,
                                                        uint32_t size, uint32_t bindFlags,
                                                        uint32_t memFlags, uint64_t stack7,
                                                        uint64_t stack8);

static DrawIndexedFn orig_draw_indexed_main = NULL;
static DrawIndexedFn orig_draw_indexed_step0 = NULL;
static DrawAutoFn orig_draw_auto = NULL;
static DispatchDirectFn orig_dispatch_direct = NULL;
static WaitDoneFn orig_wait_done = NULL;
static CreateRawBufferFn orig_create_raw_buffer = NULL;

/* ---- Telemetry Counters ----
 * Counted per 5 s window (reset by the report) and for the whole run. */
typedef struct {
    atomic_uint_fast64_t frames;
    atomic_uint_fast64_t ndgi_draws;
    atomic_uint_fast64_t mesh_draws;
    atomic_uint_fast64_t sprite_draws;
    atomic_uint_fast64_t other_draws;
    atomic_uint_fast64_t total_indices;
    atomic_uint_fast64_t instanced_draws;

    atomic_uint_fast64_t ndgi_dispatches;
    atomic_uint_fast64_t synced_dispatches;
    atomic_uint_fast64_t async_dispatches;
    atomic_uint_fast64_t total_threadgroups;

    atomic_uint_fast64_t dispatch_histogram;
    atomic_uint_fast64_t dispatch_post;
    atomic_uint_fast64_t dispatch_culling;
    atomic_uint_fast64_t dispatch_skinning;
    atomic_uint_fast64_t dispatch_other;

    atomic_uint_fast64_t raw_buffers_created;
    atomic_uint_fast64_t raw_bytes_allocated;
    atomic_uint_fast64_t garlic_bytes;
    atomic_uint_fast64_t onion_bytes;
} TraceMetrics;

static TraceMetrics g_window_metrics;
static TraceMetrics g_lifetime_metrics;

/* The last report's time and PM4 totals (the cross-check). */
static uint64_t g_last_report_ns = 0;
static uint64_t g_last_pm4_draws = 0;
static uint64_t g_last_pm4_dispatches = 0;

/* Top caller tracker: the guest return offset, its count and a per-call value (indices, groups). */
#define CALLER_BUCKETS 128
typedef struct {
    atomic_uint_fast64_t offset;
    atomic_uint_fast64_t count;
    atomic_uint_fast64_t extra_val;
} CallerBucket;

static CallerBucket g_draw_callers[CALLER_BUCKETS];
static CallerBucket g_dispatch_callers[CALLER_BUCKETS];

/* Command-buffer bytes written by each NdgiDispatchDirect call (orbis_dispatch_origin). */
typedef struct {
    uint64_t begin, end, caller, caller2;
} DispatchRecord;
static DispatchRecord g_dispatch_records[16384];
static atomic_uint g_dispatch_record_index;

_Static_assert(sizeof(TraceMetrics) % sizeof(atomic_uint_fast64_t) == 0, "counters only");

/* Adds `value` to a counter (its offset in TraceMetrics, an array of counters) for the window and
 * the run. */
static void count_metric(size_t offset, uint64_t value)
{
    const size_t i = offset / sizeof(atomic_uint_fast64_t);
    atomic_fetch_add_explicit((atomic_uint_fast64_t *)&g_window_metrics + i, value,
                              memory_order_relaxed);
    atomic_fetch_add_explicit((atomic_uint_fast64_t *)&g_lifetime_metrics + i, value,
                              memory_order_relaxed);
}

/* A counter's offset in TraceMetrics. */
#define METRIC(field) offsetof(TraceMetrics, field)

/* A guest return address as an eboot offset (0 below the image). */
static uint64_t caller_offset(uint64_t ret_addr)
{
    return ret_addr >= (uint64_t)(uintptr_t)g_main_base
               ? ret_addr - (uint64_t)(uintptr_t)g_main_base
               : 0;
}

/* Counts a call per caller in a small open-addressed table (4 probes; a full neighbourhood drops
 * the call). */
static void record_caller(CallerBucket *table, uint64_t caller_off, uint64_t val)
{
    uint32_t bucket = (uint32_t)((caller_off ^ (caller_off >> 4)) % CALLER_BUCKETS);
    for (int i = 0; i < 4; ++i) {
        uint32_t idx = (bucket + i) % CALLER_BUCKETS;
        uint64_t expected = 0;
        if (atomic_compare_exchange_strong(&table[idx].offset, &expected, caller_off) ||
            atomic_load(&table[idx].offset) == caller_off) {
            atomic_fetch_add_explicit(&table[idx].count, 1, memory_order_relaxed);
            atomic_fetch_add_explicit(&table[idx].extra_val, val, memory_order_relaxed);
            return;
        }
    }
}

/* The pass a dispatch belongs to, from its caller's offset: the window counter it counts in
 * (histogram, bloom/tone/post, culling/vis, skinning/cloth/sim, other). */
static atomic_uint_fast64_t *dispatch_pass_counter(uint64_t off)
{
    if ((off >= 0x009d6000 && off <= 0x009d6fff))
        return &g_window_metrics.dispatch_histogram;
    if ((off >= 0x009d7000 && off <= 0x009d8fff) || (off >= 0x009d4000 && off <= 0x009d4fff))
        return &g_window_metrics.dispatch_post;
    if ((off >= 0x008e5000 && off <= 0x008edfff))
        return &g_window_metrics.dispatch_culling;
    if ((off >= 0x0091f000 && off <= 0x00928000) || (off >= 0x0096c000 && off <= 0x00979000) ||
        (off >= 0x00a7a000 && off <= 0x00a7bfff))
        return &g_window_metrics.dispatch_skinning;
    return &g_window_metrics.dispatch_other;
}

/* ---- Hook Implementations ---- */

/* +0x98a340 is the plain indexed draw: (ctx, indexCount, firstIndex, baseVertex). It emits
 * DRAW_INDEX_OFFSET_2(index_offset = edx, index_count = esi) and sets VGT_INDX_OFFSET
 * (context reg 0x102) to ecx when it changed. There is no instance count: the third argument
 * was read as one before (every draw with firstIndex > 1 counted as "instanced"). The
 * instanced draw (NUM_INSTANCES = edx, VGT_INSTANCE_STEP_RATE_0 = esi) is +0x98a3c0. */
static ORBIS_ABI unsigned __int128 trace_draw_indexed_main_hook(void *ctx, uint32_t indexCount,
                                                                uint32_t firstIndex,
                                                                uint32_t baseVertex)
{
    if (g_trace_enabled) {
        const uint64_t caller_off = caller_offset((uint64_t)(uintptr_t)__builtin_return_address(0));
        count_metric(METRIC(ndgi_draws), 1);
        count_metric(METRIC(total_indices), indexCount);
        count_metric(METRIC(mesh_draws), 1);
        record_caller(g_draw_callers, caller_off, indexCount);
    }
    return orig_draw_indexed_main(ctx, indexCount, firstIndex, baseVertex);
}

/* The instanced draw (+0x98a3c0): indices times instances; counted as sprites / particles. */
static ORBIS_ABI unsigned __int128 trace_draw_indexed_step0_hook(void *ctx, uint32_t indexCount,
                                                                 uint32_t instanceCount,
                                                                 uint32_t firstIndex)
{
    if (g_trace_enabled) {
        const uint64_t caller_off = caller_offset((uint64_t)(uintptr_t)__builtin_return_address(0));
        const uint64_t instances = instanceCount ? instanceCount : 1;
        const uint64_t total_idx = (uint64_t)indexCount * instances;
        count_metric(METRIC(ndgi_draws), 1);
        count_metric(METRIC(total_indices), total_idx);
        if (instanceCount > 1)
            count_metric(METRIC(instanced_draws), 1);
        count_metric(METRIC(sprite_draws), 1);
        record_caller(g_draw_callers, caller_off, total_idx);
    }
    return orig_draw_indexed_step0(ctx, indexCount, instanceCount, firstIndex);
}

/* The auto-index draw (+0x98a4a0): counted as other draws. */
static ORBIS_ABI unsigned __int128 trace_draw_auto_hook(void *ctx, uint32_t count,
                                                        uint32_t firstIndex)
{
    if (g_trace_enabled) {
        const uint64_t caller_off = caller_offset((uint64_t)(uintptr_t)__builtin_return_address(0));
        count_metric(METRIC(ndgi_draws), 1);
        count_metric(METRIC(other_draws), 1);
        count_metric(METRIC(total_indices), count);
        record_caller(g_draw_callers, caller_off, count);
    }
    return orig_draw_auto(ctx, count, firstIndex);
}

/* The return offset of the caller's caller, from the guest frame chain (this file is built with
 * frame pointers): `fp` is the hook's frame. 0 when the chain does not look like one. */
static uint64_t caller2_offset(const uint64_t *fp)
{
    const uint64_t guest_rbp = fp[0];
    if (guest_rbp > (uint64_t)(uintptr_t)fp && guest_rbp - (uint64_t)(uintptr_t)fp < (1u << 20))
        return caller_offset(((const uint64_t *)(uintptr_t)guest_rbp)[1]);
    return 0;
}

/* NdgiDispatchDirect (+0x98a500): counts the dispatch, its threadgroups, synced or async, its pass
 * and caller, and records which command-buffer bytes the call writes ([ctx+0x10] is the ndgi
 * context's write cursor, [ctx+8] the chunk end: 0xbc8340 emits DISPATCH_DIRECT there), for the GPU
 * write trace: a GPU-written binding's dispatch packet -> this call. */
static ORBIS_ABI unsigned __int128 trace_dispatch_direct_hook(void *ctx, uint32_t gx, uint32_t gy,
                                                              uint32_t gz, void *token)
{
    if (!g_trace_enabled)
        return orig_dispatch_direct(ctx, gx, gy, gz, token);
    const uint64_t caller_off = caller_offset((uint64_t)(uintptr_t)__builtin_return_address(0));
    const uint64_t groups = (uint64_t)gx * (gy ? gy : 1) * (gz ? gz : 1);
    count_metric(METRIC(ndgi_dispatches), 1);
    count_metric(METRIC(total_threadgroups), groups);
    count_metric(token ? METRIC(synced_dispatches) : METRIC(async_dispatches), 1);
    atomic_fetch_add_explicit(dispatch_pass_counter(caller_off), 1, memory_order_relaxed);
    record_caller(g_dispatch_callers, caller_off, groups);
    const uint64_t caller2 = caller2_offset((const uint64_t *)__builtin_frame_address(0));
    const uint64_t before = *(const volatile uint64_t *)((const char *)ctx + 0x10);
    const unsigned __int128 result = orig_dispatch_direct(ctx, gx, gy, gz, token);
    const uint64_t after = *(const volatile uint64_t *)((const char *)ctx + 0x10);
    if (after > before && after - before < 0x10000) {
        const uint32_t i =
            atomic_fetch_add_explicit(&g_dispatch_record_index, 1, memory_order_relaxed) & 16383;
        g_dispatch_records[i].begin = before;
        g_dispatch_records[i].end = after;
        g_dispatch_records[i].caller = caller_off;
        g_dispatch_records[i].caller2 = caller2;
    }
    return result;
}

/* GPU library (ORBIS_GPU_WRITE_TRACE with ORBIS_RENDER_TRACE): the NdgiDispatchDirect call that
 * wrote the command-buffer bytes holding `packet` (newest first). */
int orbis_dispatch_origin(uint64_t packet, uint64_t *caller, uint64_t *caller2)
{
    const uint32_t newest = atomic_load_explicit(&g_dispatch_record_index, memory_order_relaxed);
    for (uint32_t n = 0; n < 16384; ++n) {
        const DispatchRecord *r = &g_dispatch_records[(newest - 1 - n) & 16383];
        if (r->begin <= packet && packet < r->end) {
            *caller = r->caller;
            *caller2 = r->caller2;
            return 1;
        }
    }
    return 0;
}

/* CreateRawBuffer (+0x9a48f0) takes two stack arguments besides the six in registers: it reads
 * a byte at [rbp+0x10] and a qword at [rbp+0x18] and passes them on to 0x998520. A C hook
 * that declares only six parameters calls the original with its own frame where those are,
 * so they arrived as garbage while tracing; both are forwarded here as full 8-byte slots. Memory
 * flag bit 0 tells Onion (host coherent) from Garlic (GPU only). */
static ORBIS_ABI unsigned __int128 trace_create_raw_buffer_hook(void *buf, void *arg2,
                                                                uint32_t *pHeap, uint32_t size,
                                                                uint32_t bindFlags,
                                                                uint32_t memFlags, uint64_t stack7,
                                                                uint64_t stack8)
{
    if (g_trace_enabled) {
        count_metric(METRIC(raw_buffers_created), 1);
        count_metric(METRIC(raw_bytes_allocated), size);
        count_metric(memFlags & 1 ? METRIC(onion_bytes) : METRIC(garlic_bytes), size);
    }
    return orig_create_raw_buffer(buf, arg2, pHeap, size, bindFlags, memFlags, stack7, stack8);
}

/* The window's counters, taken (reset to 0). */
typedef struct {
    uint64_t frames, ndgi_draws, mesh_draws, sprite_draws, other_draws, total_indices, instanced;
    uint64_t ndgi_dispatches, synced, async, groups;
    uint64_t bufs, bytes, garlic, onion;
} WindowCounts;

/* Takes the window's counters. */
static WindowCounts take_window(void)
{
    TraceMetrics *w = &g_window_metrics;
    WindowCounts c;
    c.frames = atomic_exchange(&w->frames, 0);
    c.ndgi_draws = atomic_exchange(&w->ndgi_draws, 0);
    c.mesh_draws = atomic_exchange(&w->mesh_draws, 0);
    c.sprite_draws = atomic_exchange(&w->sprite_draws, 0);
    c.other_draws = atomic_exchange(&w->other_draws, 0);
    c.total_indices = atomic_exchange(&w->total_indices, 0);
    c.instanced = atomic_exchange(&w->instanced_draws, 0);
    c.ndgi_dispatches = atomic_exchange(&w->ndgi_dispatches, 0);
    c.synced = atomic_exchange(&w->synced_dispatches, 0);
    c.async = atomic_exchange(&w->async_dispatches, 0);
    c.groups = atomic_exchange(&w->total_threadgroups, 0);
    c.bufs = atomic_exchange(&w->raw_buffers_created, 0);
    c.bytes = atomic_exchange(&w->raw_bytes_allocated, 0);
    c.garlic = atomic_exchange(&w->garlic_bytes, 0);
    c.onion = atomic_exchange(&w->onion_bytes, 0);
    return c;
}

/* The pass breakdown for the same 5 s window (it was printed every 15 s from counters that ran for
 * 15 s but were divided by the last 5 s of frames: 3x too high); the pass counters are reset. */
static void print_pass_breakdown(double f_div)
{
    printf("  [Pass Breakdown]: Post/Bloom: %.1f/f | Histogram: %.1f/f | Culling: %.1f/f | "
           "Skin/Cloth: %.1f/f | Other: %.1f/f\n",
           (double)atomic_load(&g_window_metrics.dispatch_post) / f_div,
           (double)atomic_load(&g_window_metrics.dispatch_histogram) / f_div,
           (double)atomic_load(&g_window_metrics.dispatch_culling) / f_div,
           (double)atomic_load(&g_window_metrics.dispatch_skinning) / f_div,
           (double)atomic_load(&g_window_metrics.dispatch_other) / f_div);
    atomic_store(&g_window_metrics.dispatch_post, 0);
    atomic_store(&g_window_metrics.dispatch_histogram, 0);
    atomic_store(&g_window_metrics.dispatch_culling, 0);
    atomic_store(&g_window_metrics.dispatch_skinning, 0);
    atomic_store(&g_window_metrics.dispatch_other, 0);
}

/* Every 5 s: frame rate, draws and dispatches per frame against the PM4 packets the GPU saw (the
 * cross-check), buffer creation, then the pass breakdown. */
static void print_periodic_report(uint64_t now_ns)
{
    uint64_t delta_ns = now_ns - g_last_report_ns;
    if (delta_ns < 5000000000ull)
        return;
    const double window_sec = (double)delta_ns / 1e9;
    const WindowCounts c = take_window();
    const uint64_t cur_pm4_draws = orbisgpu_pm4_draws();
    const uint64_t cur_pm4_dispatches = orbisgpu_pm4_dispatches();
    const uint64_t pm4_draws_delta = cur_pm4_draws - g_last_pm4_draws;
    const uint64_t pm4_disp_delta = cur_pm4_dispatches - g_last_pm4_dispatches;
    g_last_pm4_draws = cur_pm4_draws;
    g_last_pm4_dispatches = cur_pm4_dispatches;
    g_last_report_ns = now_ns;
    const double fps = window_sec > 0 ? (double)c.frames / window_sec : 0.0;
    const double f_div = c.frames > 0 ? (double)c.frames : 1.0;
    const double draw_agreement =
        pm4_draws_delta > 0 ? ((double)c.ndgi_draws / (double)pm4_draws_delta) * 100.0 : 100.0;
    const double kib_per_s = (double)c.bytes / 1024.0 / window_sec;
    const double garlic_pct = c.bytes > 0 ? ((double)c.garlic / (double)c.bytes) * 100.0 : 0.0;
    const double onion_pct = c.bytes > 0 ? ((double)c.onion / (double)c.bytes) * 100.0 : 0.0;
    printf("Passive trace (5 s): %.1f FPS (%llu frames) | ndgi draws: %.1f/f (%.1f mesh, %.1f "
           "sprite, %.1f other, %.0f idx/f, %.1f inst/f) vs PM4: %.1f/f (%.1f%% match) | "
           "dispatches: %.1f/f (%.1f sync, %.1f async, %.0f grp/f) vs PM4: %.1f/f | bufs: %llu "
           "(%.1f KiB/s, %.0f%% Garlic, %.0f%% Onion)\n",
           fps, (unsigned long long)c.frames, (double)c.ndgi_draws / f_div,
           (double)c.mesh_draws / f_div, (double)c.sprite_draws / f_div,
           (double)c.other_draws / f_div, (double)c.total_indices / f_div,
           (double)c.instanced / f_div, (double)pm4_draws_delta / f_div, draw_agreement,
           (double)c.ndgi_dispatches / f_div, (double)c.synced / f_div, (double)c.async / f_div,
           (double)c.groups / f_div, (double)pm4_disp_delta / f_div, (unsigned long long)c.bufs,
           kib_per_s, garlic_pct, onion_pct);
    print_pass_breakdown(f_div);
    fflush(stdout);
}

/* WaitOnContextDone (+0x9926f0): a frame ends; the report is due every 5 s. */
static ORBIS_ABI unsigned __int128 trace_wait_done_hook(void *ctx, void *arg2)
{
    unsigned __int128 res = orig_wait_done(ctx, arg2);
    if (g_trace_enabled) {
        count_metric(METRIC(frames), 1);
        print_periodic_report(time_monotonic_ns());
    }
    return res;
}

/* Writes movabs r11, target; jmp r11 (13 bytes) at `at`. */
static void write_jump_r11(unsigned char *at, uint64_t target)
{
    at[0] = 0x49;
    at[1] = 0xbb;
    memcpy(at + 2, &target, 8);
    at[10] = 0x41;
    at[11] = 0xff;
    at[12] = 0xe3;
}

/* Hooks the function at `site`: its first `prologue_len` bytes (at least 13) move to a trampoline
 * in host memory that jumps back after them, and the site jumps to the hook (the rest padded with
 * nops). Returns the trampoline (the original function), or NULL without memory. */
static void *install_trampoline(unsigned char *site, size_t prologue_len, void *hook_fn)
{
    uint8_t *tramp = host_alloc_exec(64);
    if (!tramp)
        return NULL;
    memcpy(tramp, site, prologue_len);
    write_jump_r11(tramp + prologue_len, (uint64_t)(uintptr_t)(site + prologue_len));
    unsigned char jump[32];
    write_jump_r11(jump, (uint64_t)(uintptr_t)hook_fn);
    for (size_t i = 13; i < prologue_len; ++i)
        jump[i] = 0x90;
    memcpy(site, jump, prologue_len);
    return (void *)tramp;
}

/* ORBIS_RENDER_TRACE=1: checks the six functions' prologues (CUSA00556 v1.00) and hooks them all,
 * or none. */
void install_render_trace(Module *main)
{
    const char *env = getenv("ORBIS_RENDER_TRACE");
    if (!env || env[0] != '1')
        return;

    g_main_base = main->base;

    static const unsigned char sig_draw[14] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41,
                                               0x56, 0x41, 0x55, 0x41, 0x54, 0x53, 0x50};
    static const unsigned char sig_draw_auto[14] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41,
                                                    0x56, 0x41, 0x54, 0x53, 0x41, 0x89, 0xf6};
    static const unsigned char sig_dispatch[17] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57,
                                                   0x41, 0x56, 0x41, 0x55, 0x41, 0x54,
                                                   0x53, 0x48, 0x83, 0xec, 0x28};
    static const unsigned char sig_wait[17] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41,
                                               0x55, 0x41, 0x54, 0x53, 0x48, 0x83, 0xec, 0x18};
    static const unsigned char sig_raw_buf[17] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57,
                                                  0x41, 0x56, 0x41, 0x55, 0x41, 0x54,
                                                  0x53, 0x48, 0x83, 0xec, 0x28};

    unsigned char *site_draw_main = main->base + 0x0098a340;
    unsigned char *site_draw_step0 = main->base + 0x0098a3c0;
    unsigned char *site_draw_auto = main->base + 0x0098a4a0;
    unsigned char *site_dispatch = main->base + 0x0098a500;
    unsigned char *site_wait = main->base + 0x009926f0;
    unsigned char *site_buf = main->base + 0x009a48f0;

    if (memcmp(site_draw_main, sig_draw, sizeof(sig_draw)) != 0 ||
        memcmp(site_draw_step0, sig_draw, sizeof(sig_draw)) != 0 ||
        memcmp(site_draw_auto, sig_draw_auto, sizeof(sig_draw_auto)) != 0 ||
        memcmp(site_dispatch, sig_dispatch, sizeof(sig_dispatch)) != 0 ||
        memcmp(site_wait, sig_wait, sizeof(sig_wait)) != 0 ||
        memcmp(site_buf, sig_raw_buf, sizeof(sig_raw_buf)) != 0) {
        printf("Passive trace: function signatures did not match (unsupported executable version). "
               "Not installed.\n");
        return;
    }

    orig_draw_indexed_main = (DrawIndexedFn)install_trampoline(
        site_draw_main, sizeof(sig_draw), (void *)trace_draw_indexed_main_hook);
    orig_draw_indexed_step0 = (DrawIndexedFn)install_trampoline(
        site_draw_step0, sizeof(sig_draw), (void *)trace_draw_indexed_step0_hook);
    orig_draw_auto = (DrawAutoFn)install_trampoline(site_draw_auto, sizeof(sig_draw_auto),
                                                    (void *)trace_draw_auto_hook);
    orig_dispatch_direct = (DispatchDirectFn)install_trampoline(site_dispatch, sizeof(sig_dispatch),
                                                                (void *)trace_dispatch_direct_hook);
    orig_wait_done =
        (WaitDoneFn)install_trampoline(site_wait, sizeof(sig_wait), (void *)trace_wait_done_hook);
    orig_create_raw_buffer = (CreateRawBufferFn)install_trampoline(
        site_buf, sizeof(sig_raw_buf), (void *)trace_create_raw_buffer_hook);

    if (!orig_draw_indexed_main || !orig_draw_indexed_step0 || !orig_draw_auto ||
        !orig_dispatch_direct || !orig_wait_done || !orig_create_raw_buffer) {
        printf("Passive trace: failed to allocate trampoline memory. Not installed.\n");
        return;
    }

    g_last_report_ns = time_monotonic_ns();
    g_last_pm4_draws = orbisgpu_pm4_draws();
    g_last_pm4_dispatches = orbisgpu_pm4_dispatches();
    g_trace_enabled = 1;

    printf("Passive trace: installed on NdgiDrawIndexed (+0x98a340), NdgiDrawIndexedStep0 "
           "(+0x98a3c0), NdgiDrawIndexAuto (+0x98a4a0), NdgiDispatchDirect (+0x98a500), "
           "WaitOnContextDone (+0x9926f0), CreateRawBuffer (+0x9a48f0)\n");
    printf(
        "Passive trace: ORBIS_RENDER_TRACE=1 enabled (reports every 5 s with PM4 cross-check)\n");
}

/* The lifetime summary at exit. */
void render_trace_report(void)
{
    if (!g_trace_enabled)
        return;

    printf("\n=== OrbisPort Passive Tracer Lifetime Summary ===\n");
    printf("Total Frames:           %llu\n",
           (unsigned long long)atomic_load(&g_lifetime_metrics.frames));
    printf("Total ndgi Draws:       %llu\n",
           (unsigned long long)atomic_load(&g_lifetime_metrics.ndgi_draws));
    printf("  Mesh Geometry Draws:  %llu\n",
           (unsigned long long)atomic_load(&g_lifetime_metrics.mesh_draws));
    printf("  Sprite / Particle:    %llu\n",
           (unsigned long long)atomic_load(&g_lifetime_metrics.sprite_draws));
    printf("  Other Draws:          %llu\n",
           (unsigned long long)atomic_load(&g_lifetime_metrics.other_draws));
    printf("  Instanced Draws:      %llu\n",
           (unsigned long long)atomic_load(&g_lifetime_metrics.instanced_draws));
    printf("  Total Indices Drawn:  %llu\n",
           (unsigned long long)atomic_load(&g_lifetime_metrics.total_indices));
    printf("Total ndgi Dispatches:  %llu\n",
           (unsigned long long)atomic_load(&g_lifetime_metrics.ndgi_dispatches));
    printf("  Synced Dispatches:    %llu\n",
           (unsigned long long)atomic_load(&g_lifetime_metrics.synced_dispatches));
    printf("  Async Dispatches:     %llu\n",
           (unsigned long long)atomic_load(&g_lifetime_metrics.async_dispatches));
    printf("  Total Threadgroups:   %llu\n",
           (unsigned long long)atomic_load(&g_lifetime_metrics.total_threadgroups));
    printf("Raw Buffers Created:    %llu (%llu KiB, %llu Garlic, %llu Onion)\n",
           (unsigned long long)atomic_load(&g_lifetime_metrics.raw_buffers_created),
           (unsigned long long)(atomic_load(&g_lifetime_metrics.raw_bytes_allocated) / 1024),
           (unsigned long long)(atomic_load(&g_lifetime_metrics.garlic_bytes) / 1024),
           (unsigned long long)(atomic_load(&g_lifetime_metrics.onion_bytes) / 1024));
    printf("=================================================\n\n");
    fflush(stdout);
}
