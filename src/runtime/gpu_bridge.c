// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* The runtime side of the GPU library (gpu/): the C functions its shim calls back into (declared
 * by the shim itself: gpu/shim/orbisgpu.cpp, threads.h, orbis_overlay.cpp, orbis_toggles.h), its
 * debug switches, and its start-up. Memory hooks live in hle/libkernel/memory.c (they need its
 * region table). Contract and semantics from SpartanPort's runtime (GPL-2.0-or-later). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <x86intrin.h>
#include "runtime.h"
#include "games/tlou/tlou_render_trace.h"
#include "gpu/orbisgpu.h"
#include "hle/libkernel/kthread.h"
#include "runtime/umm/umm_phys.h"
#include "runtime/umm/umm_census.h"

ORBIS_ORIGIN("adapted:spartanport")

/* Initial window size. */
#define GPU_WINDOW_WIDTH  1920
#define GPU_WINDOW_HEIGHT 1080
/* Exit code when the GPU library cannot start. */
#define GPU_EXIT 24

/* Default GPU library options. Applied only when ORBIS_GPU_DEFAULTS=1, and only to unset
 * variables so explicit settings always win. */
static const char *const gpu_defaults[][2] = {
    /* GPU->CPU copies do not stall the GPU thread */
    {"ORBIS_DEFERRED_READBACK", "1"},
    /* CPU reads use the previous frame's copy */
    {"ORBIS_STALE_READBACK", "1"},
    /* shaders compile on worker threads */
    {"ORBIS_ASYNC_SHADERS", "1"},
    {"ORBIS_READBACK_LINEAR", "1"},
    /* stream buffers in cached system RAM */
    {"ORBIS_STREAM_MEMORY", "cached"},
    {"ORBIS_BACKGROUND_WARMUP", "1"},
    {"ORBIS_PARALLEL_WARMUP", "1"},
    {"ORBIS_PIPELINE_BINARIES", "1"},
    {"ORBIS_DISK_SHADERS", "1"},
    {"ORBIS_SHADER_PREFETCH", "1"},
    {"ORBIS_PARTIAL_HEIGHT_VIEWS", "1"},
    {"ORBIS_UPSCALER", "none"},
};

/* Debug switches the GPU library reads (gpu/shim/orbis_toggles.h: bit 1024 texture binding memo,
 * 8192 draw preparation, ...), from ORBIS_DISABLE_OPTIMIZATIONS=<mask> (decimal or 0x hex).
 * orbisport (2026-11-11): on its own cache line. The render threads read it many times per draw
 * (OrbisToggle::Disabled); a neighbour written by another thread would make every read miss. */
__attribute__((aligned(64))) uint64_t runtime_disabled_optimizations;
/* Fills the rest of that cache line. */
__attribute__((aligned(64), used)) static uint64_t runtime_disabled_optimizations_pad[8];

/* 1 from just before orbisgpu_init (page tracking starts while the rasterizer registers memory):
 * the exception handler then lets the GPU library resolve access violations first. */
int gpu_enabled;

void runtime_read_disabled_optimizations(void)
{
    const char *env = getenv("ORBIS_DISABLE_OPTIMIZATIONS");
    if (env && *env) {
        runtime_disabled_optimizations = strtoull(env, NULL, 0);
        printf("GPU: optimizations disabled by ORBIS_DISABLE_OPTIMIZATIONS: 0x%llx\n",
               (unsigned long long)runtime_disabled_optimizations);
    }
}

/* GPU timestamps in microseconds, on the guest's clock. */
uint64_t runtime_process_time_us(void)
{
    return time_monotonic_ns() / 1000;
}

/* GPU timestamp counter on the guest's clock (frequency 1e9, as the shim reports it). */
uint64_t runtime_process_time_counter(void)
{
    return time_monotonic_ns();
}

/* TSC ticks per second, for the GPU library. */
uint64_t runtime_tsc_frequency(void)
{
    return time_tsc_frequency();
}

/* The TSC, for the GPU library. */
uint64_t runtime_read_tsc(void)
{
    return __rdtsc();
}

/* GPU-side threads that call guest callbacks need a guest TCB like guest threads: attaches one. */
void runtime_thread_attach_host(const char *name)
{
    (void)name;
    thread_current();
}

/* The window was closed: the trace report and TLOU's render trace. */
void runtime_report(void)
{
    trace_report("window closed");
    render_trace_report();
    umm_phys_report();
    umm_census_report("window closed");
}

/* The overlay asked for a restart: not supported yet, so it reports and exits. */
void runtime_restart(void)
{
    puts("GPU: restart requested (not supported yet): exiting");
    trace_report("restart");
    fflush(stdout);
    exit(0);
}

/* ORBIS_COPY_GPU_BUFFERS defaults to 1. Open issue: TLOU recycles command buffers before the GPU
 * has finished them, so the GPU works on a copy made at submission (shadPS4's "copy GPU buffers"
 * option) until the completion signal it waits for is found. ORBIS_COPY_GPU_BUFFERS=0 tests
 * without. */
static void default_copy_gpu_buffers(void)
{
    if (!getenv("ORBIS_COPY_GPU_BUFFERS"))
        _putenv_s("ORBIS_COPY_GPU_BUFFERS", "1");
}

/* ORBIS_GPU_DEFAULTS=1: fills the unset gpu_defaults; anything else leaves them all unset. */
static void apply_gpu_defaults(void)
{
    const char *apply = getenv("ORBIS_GPU_DEFAULTS");
    if (!apply || apply[0] != '1')
        return;
    for (size_t i = 0; i < sizeof(gpu_defaults) / sizeof(*gpu_defaults); ++i)
        if (!getenv(gpu_defaults[i][0]))
            _putenv_s(gpu_defaults[i][0], gpu_defaults[i][1]);
}

int gpu_start(const char *title, const char *serial, const char *user_dir, uint32_t sdk,
              uint32_t attributes, const char *app_ver)
{
    orbisgpu_register_kernel();
    if (getenv("ORBIS_NO_GPU")) {
        puts("GPU: disabled (ORBIS_NO_GPU)");
        return 0;
    }
    default_copy_gpu_buffers();
    apply_gpu_defaults();
    OrbisGpuConfig config = {
        title,      serial,           user_dir,          sdk,
        attributes, GPU_WINDOW_WIDTH, GPU_WINDOW_HEIGHT, app_ver ? app_ver : "01.00"};
    gpu_enabled = 1;
    if (orbisgpu_init(&config)) {
        puts("STOP: GPU initialization failed");
        exit(GPU_EXIT);
    }
    printf("GPU: window and Vulkan presenter ready; SDK 0x%08x, %u GPU-library symbols\n", sdk,
           orbisgpu_symbol_count());
    orbisgpu_print_settings();
    return 0;
}

uintptr_t gpu_resolve(const char *nid_and_library)
{
    return orbisgpu_resolve(nid_and_library);
}
