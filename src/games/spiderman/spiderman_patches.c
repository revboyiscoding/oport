// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Marvel's Spider-Man (US CUSA02299, EU CUSA11995/CUSA11993, JP CUSA09708): game patches.
 *
 * Skip occlusion/visibility grid spin-wait at eboot+0x1304174.
 * Guest main waits during load after the logos by spinning at eboot+0x1304190 until the last cell
 * of a 384x13 float grid at [r12+0x338] changes from -1.0f (sentinel). While spinning it never runs
 * its per-frame update, which is what drains the Asset Load Thread's completion queue (0x1431d40).
 * That led to a 3-way deadlock:
 *  - Main spins on the grid and stops draining the completion queue.
 *  - Asset Load Thread fills its 128-entry completion queue and spins.
 *  - Archive Asset IO fills its data ring and sleeps.
 * Jumping directly from 0x1304174 to 0x13041d2 allows guest main to proceed, run frame updates,
 * and drain the asset loader.
 */
#ifdef _WIN32
#include <windows.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "loader/patch_engine.h"
#include "games/spiderman/spiderman_write_signals.h"

uint8_t *host_alloc_exec(uint64_t size); /* runtime/host.c */
uint64_t time_monotonic_ns(void);        /* runtime/host.c */
void orbisgpu_register_label_readback(uint64_t label_addr, uint64_t seq, uint64_t dst,
                                            uint64_t size);
void orbisgpu_register_shadow_readback(uint64_t label_addr, uint64_t seq, uint64_t dst,
                                       uint64_t size);
uint64_t orbisgpu_register_texture_label_readback(uint64_t label_addr, uint64_t seq,
                                                        uint64_t dst, const uint32_t *t_sharp);

static uint64_t s_grid_sentinel_count = 0;
static uint64_t s_grid_updated_count = 0;
static float s_grid_last_val = -1.0f;
static uint64_t s_grid_last_log_ms = 0;

static void spiderman_trace_grid(const float *grid, uint64_t count, uint32_t is_per_frame)
{
    if (!grid || count == 0 || count > 10000000)
        return;
    static int s_logged_consumer_ptr = 0;
    if (!s_logged_consumer_ptr) {
        s_logged_consumer_ptr = 1;
        printf("Spider-Man occlusion grid consumer pointer: 0x%llx\n",
               (unsigned long long)(uintptr_t)grid);
        fflush(stdout);
    }

    /* Grid dimensions: 384 * 13 = 4,992 floats. The game struct contains 16-element sub-blocks,
     * so rbx had 4992 * 16 = 79872. Clamp count to the actual 4,992 floats of the occlusion grid. */
    const uint64_t grid_floats = 384 * 13;
    if (count > grid_floats) {
        count = grid_floats;
    }

    const char *elem_addr = (const char *)grid + count * 4 - 4;
#ifdef _WIN32
    MEMORY_BASIC_INFORMATION mbi;
    if (!VirtualQuery(elem_addr, &mbi, sizeof(mbi)) || mbi.State != MEM_COMMIT) {
        return;
    }
#endif
    float val = *(const float *)elem_addr;
    uint32_t bits = 0;
    memcpy(&bits, &val, sizeof(bits));

    if (bits == 0xbf800000) { /* -1.0f sentinel */
        s_grid_sentinel_count++;
    } else {
        s_grid_updated_count++;
        s_grid_last_val = val;
    }

    uint64_t now_ms = time_monotonic_ns() / 1000000ULL;
    if (s_grid_last_log_ms == 0) {
        s_grid_last_log_ms = now_ms;
    }
    if (now_ms - s_grid_last_log_ms >= 5000) {
        uint64_t zero_count = 0;
        uint64_t sentinel_count = 0;
        uint64_t other_count = 0;
        float min_val = 0.0f;
        float max_val = 0.0f;
        int grid_valid = 0;

#ifdef _WIN32
        MEMORY_BASIC_INFORMATION grid_mbi;
        if (VirtualQuery(grid, &grid_mbi, sizeof(grid_mbi)) && grid_mbi.State == MEM_COMMIT &&
            (const char *)grid + count * sizeof(float) <=
                (const char *)grid_mbi.BaseAddress + grid_mbi.RegionSize) {
            grid_valid = 1;
        }
#else
        grid_valid = 1;
#endif
        if (grid_valid) {
            min_val = grid[0];
            max_val = grid[0];
            uint64_t nz_count = 0;
            double nz_sum = 0.0;
            float nz_max = 0.0f;
            for (uint64_t i = 0; i < count; i++) {
                float f = grid[i];
                uint32_t b = 0;
                memcpy(&b, &f, sizeof(b));
                if ((b & 0x7fffffff) == 0) {
                    zero_count++;
                } else {
                    if (b == 0xbf800000) {
                        sentinel_count++;
                    } else {
                        other_count++;
                    }
                    if (isfinite(f)) {
                        if (nz_count == 0 || f > nz_max) {
                            nz_max = f;
                        }
                        nz_sum += f;
                        nz_count++;
                    }
                }
                if (f < min_val)
                    min_val = f;
                if (f > max_val)
                    max_val = f;
            }
            double nz_avg = nz_count ? (nz_sum / (double)nz_count) : 0.0;
            printf("Spider-Man occlusion grid (5 s): [whole grid %llu floats] zero=%llu, "
                   "sentinel(-1.0f)=%llu, other=%llu, min=%.4f, max=%.4f, non-zero avg=%.4f, "
                   "max=%.4f (calls: %llu updated, %llu sentinel)\n",
                   (unsigned long long)count, (unsigned long long)zero_count,
                   (unsigned long long)sentinel_count, (unsigned long long)other_count, min_val,
                   max_val, (float)nz_avg, nz_max, (unsigned long long)s_grid_updated_count,
                   (unsigned long long)s_grid_sentinel_count);
        } else {
            printf("Spider-Man occlusion grid (5 s): last element %.4f (calls: %llu updated, %llu "
                   "sentinel)\n",
                   s_grid_last_val, (unsigned long long)s_grid_updated_count,
                   (unsigned long long)s_grid_sentinel_count);
        }
        fflush(stdout);
        s_grid_sentinel_count = 0;
        s_grid_updated_count = 0;
        s_grid_last_log_ms = now_ms;
    }
}

static void spiderman_skip_grid_wait(Module *main)
{
    static const char *name = "Spider-Man: skip occlusion grid spin-wait (deadlock fix)";

    int bypass = 1;
    const char *env_bypass = getenv("ORBIS_SPIDERMAN_GRID_BYPASS");
    if (!env_bypass)
        env_bypass = getenv("ORBIS_PATCH_SPIDERMAN_SKIP_GRID_WAIT");
    if (env_bypass && env_bypass[0] == '0') {
        bypass = 0;
    }

    int trace = 0;
    const char *env_trace = getenv("ORBIS_SPIDERMAN_GRID_TRACE");
    if (env_trace && env_trace[0] == '1') {
        trace = 1;
    }

    if (!bypass && !trace) {
        printf("Patch '%s': bypass disabled (ORBIS_SPIDERMAN_GRID_BYPASS=0)\n", name);
        return;
    }

    /* imul rbx, rax ; cmp byte ptr [rsp+0x4c], 0 ; je +0x1f ; vmovss ... */
    static const unsigned char sig[] = {0x48, 0x0f, 0xaf, 0xd8, 0x80, 0x7c, 0x24, 0x4c, 0x00, 0x74,
                                        0x1f, 0xc5, 0xfa, 0x10, 0x05, 0xa6, 0xfa, 0x90, 0x01};
    unsigned char *p = exec_find_unique(main, sig, sizeof(sig), name);
    if (!p)
        return;

    if (trace) {
        /* Hook at p - 17 (0x130415a):
         * 0x130415a: movsxd rax, dword ptr [r12 + 4]   (5 bytes: 49 63 44 24 04)
         * 0x130415f: movsxd rbx, dword ptr [r12]       (4 bytes: 49 63 1c 24)
         * 0x1304163: mov r14, qword ptr [r12 + 0x338] (8 bytes: 4d 8b b4 24 38 03 00 00)
         * Total: 17 bytes replaced with a 13-byte jump + 4 NOPs to trampoline.
         */
        uint8_t *tramp = host_alloc_exec(256);
        if (!tramp) {
            printf("Patch '%s': failed to allocate trampoline for grid trace\n", name);
            return;
        }

        size_t k = 0;
        /* Replaced instructions */
        tramp[k++] = 0x49;
        tramp[k++] = 0x63;
        tramp[k++] = 0x44;
        tramp[k++] = 0x24;
        tramp[k++] = 0x04; /* movsxd rax, [r12+4] */
        tramp[k++] = 0x49;
        tramp[k++] = 0x63;
        tramp[k++] = 0x1c;
        tramp[k++] = 0x24; /* movsxd rbx, [r12] */
        tramp[k++] = 0x4d;
        tramp[k++] = 0x8b;
        tramp[k++] = 0xb4;
        tramp[k++] = 0x24;
        tramp[k++] = 0x38;
        tramp[k++] = 0x03;
        tramp[k++] = 0x00;
        tramp[k++] = 0x00; /* mov r14, [r12+0x338] */
        tramp[k++] = 0x48;
        tramp[k++] = 0x0f;
        tramp[k++] = 0xaf;
        tramp[k++] = 0xd8; /* imul rbx, rax */

        /* Save flags and volatile registers */
        tramp[k++] = 0x9c; /* pushfq */
        tramp[k++] = 0x50; /* push rax */
        tramp[k++] = 0x51; /* push rcx */
        tramp[k++] = 0x52; /* push rdx */
        tramp[k++] = 0x56; /* push rsi */
        tramp[k++] = 0x57; /* push rdi */
        tramp[k++] = 0x41;
        tramp[k++] = 0x50; /* push r8 */
        tramp[k++] = 0x41;
        tramp[k++] = 0x51; /* push r9 */
        tramp[k++] = 0x41;
        tramp[k++] = 0x52; /* push r10 */
        tramp[k++] = 0x41;
        tramp[k++] = 0x53; /* push r11 */

        /* Setup arguments for spiderman_trace_grid */
        /* movzx r8d, byte ptr [rsp + 0x9c] (is_per_frame from original rsp + 0x4c) */
        tramp[k++] = 0x44;
        tramp[k++] = 0x0f;
        tramp[k++] = 0xb6;
        tramp[k++] = 0x84;
        tramp[k++] = 0x24;
        tramp[k++] = 0x9c;
        tramp[k++] = 0x00;
        tramp[k++] = 0x00;
        tramp[k++] = 0x00;
        /* mov rcx, r14 (grid pointer) */
        tramp[k++] = 0x48;
        tramp[k++] = 0x89;
        tramp[k++] = 0xf1;
        /* mov rdx, rbx (grid element count) */
        tramp[k++] = 0x48;
        tramp[k++] = 0x89;
        tramp[k++] = 0xda;

        /* Align stack and call */
        tramp[k++] = 0x55; /* push rbp */
        tramp[k++] = 0x48;
        tramp[k++] = 0x89;
        tramp[k++] = 0xe5; /* mov rbp, rsp */
        tramp[k++] = 0x48;
        tramp[k++] = 0x83;
        tramp[k++] = 0xe4;
        tramp[k++] = 0xf0; /* and rsp, -16 */
        tramp[k++] = 0x48;
        tramp[k++] = 0x83;
        tramp[k++] = 0xec;
        tramp[k++] = 0x20; /* sub rsp, 32 */
        tramp[k++] = 0x48;
        tramp[k++] = 0xb8; /* mov rax, trace_fn */
        const uint64_t fn = (uint64_t)(uintptr_t)spiderman_trace_grid;
        memcpy(tramp + k, &fn, 8);
        k += 8;
        tramp[k++] = 0xff;
        tramp[k++] = 0xd0; /* call rax */
        tramp[k++] = 0x48;
        tramp[k++] = 0x89;
        tramp[k++] = 0xec; /* mov rsp, rbp */
        tramp[k++] = 0x5d; /* pop rbp */

        /* Restore volatile registers and flags */
        tramp[k++] = 0x41;
        tramp[k++] = 0x5b; /* pop r11 */
        tramp[k++] = 0x41;
        tramp[k++] = 0x5a; /* pop r10 */
        tramp[k++] = 0x41;
        tramp[k++] = 0x59; /* pop r9 */
        tramp[k++] = 0x41;
        tramp[k++] = 0x58; /* pop r8 */
        tramp[k++] = 0x5f; /* pop rdi */
        tramp[k++] = 0x5e; /* pop rsi */
        tramp[k++] = 0x5a; /* pop rdx */
        tramp[k++] = 0x59; /* pop rcx */
        tramp[k++] = 0x58; /* pop rax */
        tramp[k++] = 0x9d; /* popfq */

        /* Return jump to p + 4 (0x130416f, cmp byte ptr [rsp + 0x4c], 0) */
        const uint64_t ret_target = (uint64_t)(uintptr_t)(p + 4);
        tramp[k++] = 0x49;
        tramp[k++] = 0xbb;
        memcpy(tramp + k, &ret_target, 8);
        k += 8; /* mov r11, ret_target */
        tramp[k++] = 0x41;
        tramp[k++] = 0xff;
        tramp[k++] = 0xe3; /* jmp r11 */

        /* Hook at p - 17 (17 bytes) */
        unsigned char jump[17];
        const uint64_t hook = (uint64_t)(uintptr_t)tramp;
        jump[0] = 0x49;
        jump[1] = 0xbb;
        memcpy(jump + 2, &hook, 8);
        jump[10] = 0x41;
        jump[11] = 0xff;
        jump[12] = 0xe3;
        jump[13] = 0x90;
        jump[14] = 0x90;
        jump[15] = 0x90;
        jump[16] = 0x90;
        memcpy(p - 17, jump, 17);
        printf("Diagnostic 'ORBIS_SPIDERMAN_GRID_TRACE': hook installed at eboot.bin+0x%llx\n",
               (unsigned long long)(p - 17 - main->base));
    }

    if (bypass) {
        /* Standard bypass: replace 'je +0x1f' (74 1f) at offset 9 with 'jmp +0x5c' (eb 5c) to jump straight to 0x13041d2 */
        static const unsigned char patch[2] = {0xeb, 0x5c};
        memcpy(p + 9, patch, sizeof(patch));
        printf("Patch '%s' applied at eboot.bin+0x%llx (ORBIS_SPIDERMAN_GRID_BYPASS=1)\n", name,
               (unsigned long long)(p + 9 - main->base));
    }
}

/* Prevent job sync deadlock on scene load (eboot+0x13a7a6c).
 * Guest main enters job synchronization at 0x13a7a6c where it compares completed batch jobs
 * ([rbx+0x84]) against target jobs ([rbx+0x88]). If all target jobs are done (ecx >= eax), it checks
 * [rbx+0x20] (active task reference counter). If [rbx+0x20] != 0, it jumps to a busy-spin loop at
 * 0x13a7a90 calling 0x15a7330 (20 'pause' instructions).
 * While guest main spins here, it cannot run its per-frame update loop, which is the sole caller
 * draining the 128-entry Asset Load completion queue (0x1431d40). The asset load thread fills the
 * queue and stalls, leading to a circular deadlock where scene loading never finishes.
 * NOP-ing the jne at +0x14 (0x13a7a80) and +0x3d (0x13a7aa9) lets guest main proceed as soon as
 * the target jobs complete (ecx >= eax), allowing it to continue draining asset completions.
 */
static void spiderman_fix_job_sync_deadlock(Module *main)
{
    static const char *name = "Spider-Man: prevent job sync deadlock on scene load";
    if (patch_env_off("ORBIS_PATCH_SPIDERMAN_JOB_SYNC", name))
        return;

    /* 8b 83 88 00 00 00 8b 8b 84 00 00 00 39 c1 7c 1f 83 7b 20 00 75 19 */
    static const unsigned char sig[] = {0x8b, 0x83, 0x88, 0x00, 0x00, 0x00, 0x8b, 0x8b,
                                        0x84, 0x00, 0x00, 0x00, 0x39, 0xc1, 0x7c, 0x1f,
                                        0x83, 0x7b, 0x20, 0x00, 0x75, 0x19};
    unsigned char *p = exec_find_unique(main, sig, sizeof(sig), name);
    if (!p)
        return;

    if (p[0x3d] != 0x75 || p[0x3e] != 0xe5) {
        printf("Patch '%s': unexpected bytes at +0x3d (%02x %02x)\n", name, p[0x3d], p[0x3e]);
        return;
    }

    static const unsigned char nop2[2] = {0x90, 0x90};
    memcpy(p + 0x14, nop2, sizeof(nop2));
    memcpy(p + 0x3d, nop2, sizeof(nop2));
    printf("Patch '%s' applied at eboot.bin+0x%llx\n", name, (unsigned long long)(p - main->base));
}

/* ============================================================================
 * ORBIS_SPIDERMAN_READBACK_TRACE: trace GPU-to-CPU readback submits and queries.
 * Hook 0x12aa7e0 (SubmitReadback core) and 0x1265030 (TryGetReadbackBuffer wrapper).
 * ============================================================================ */

#define MAX_READBACK_SUBMITS 64
#define MAX_READBACK_QUERIES 64
#define MAX_READBACK_DEPTH   32

typedef struct {
    uint64_t caller_rip;
    void *inner;
} SubmitStackFrame;

typedef struct {
    uint64_t caller_rip;
    void *handle;
    void *out;
    uint32_t wait_flag;
} QueryStackFrame;

static _Thread_local SubmitStackFrame tl_submit_stack[MAX_READBACK_DEPTH];
static _Thread_local int tl_submit_depth = 0;

static _Thread_local QueryStackFrame tl_query_stack[MAX_READBACK_DEPTH];
static _Thread_local int tl_query_depth = 0;

typedef struct {
    uint64_t caller_rip;
    uint32_t type;
    uint32_t val_2c;
    uint64_t label_addr;
    uint64_t last_seq;
    uint64_t dst_t1;
    uint32_t cand_24;
    uint32_t cand_28;
    uint32_t desc_size;
    uint64_t count;
    uint64_t raw_qwords[12]; /* raw 64-bit words of inner object +0x00..+0x58 */
} UniqueSubmitRecord;

typedef struct {
    uint64_t caller_rip;
    uint64_t out_ptr;
    uint32_t out_w;
    uint32_t out_h;
    uint8_t ret_al;
    uint64_t count;
} UniqueQueryRecord;

static UniqueSubmitRecord s_submits[MAX_READBACK_SUBMITS];
static size_t s_num_submits = 0;

static UniqueQueryRecord s_queries[MAX_READBACK_QUERIES];
static size_t s_num_queries = 0;

static uint64_t s_readback_last_report_ms = 0;
#ifdef _WIN32
static CRITICAL_SECTION s_readback_cs;
static int s_readback_cs_inited = 0;
#endif
static uintptr_t s_eboot_base = 0;

static int is_valid_guest_ptr(const void *p, size_t size)
{
    if (!p)
        return 0;
#ifdef _WIN32
    MEMORY_BASIC_INFORMATION mbi;
    if (!VirtualQuery(p, &mbi, sizeof(mbi)) || mbi.State != MEM_COMMIT)
        return 0;
    if ((mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0)
        return 0;
    if ((const char *)p + size > (const char *)mbi.BaseAddress + mbi.RegionSize)
        return 0;
#endif
    return 1;
}

static int safe_read_guest_mem(uint64_t addr, void *dst, size_t size)
{
    if (!addr || !dst || size == 0)
        return 0;
#ifdef _WIN32
    MEMORY_BASIC_INFORMATION mbi;
    if (!VirtualQuery((LPCVOID)(uintptr_t)addr, &mbi, sizeof(mbi)))
        return 0;
    if (mbi.State != MEM_COMMIT)
        return 0;
    if ((mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0)
        return 0;
    if ((const char *)(uintptr_t)addr + size > (const char *)mbi.BaseAddress + mbi.RegionSize)
        return 0;
    SIZE_T bytes_read = 0;
    if (ReadProcessMemory(GetCurrentProcess(), (LPCVOID)(uintptr_t)addr, dst, size, &bytes_read) &&
        bytes_read == size) {
        return 1;
    }
    return 0;
#else
    memcpy(dst, (const void *)(uintptr_t)addr, size);
    return 1;
#endif
}

static int s_exposure_trace_enabled = 0;
static uint64_t s_exposure_reads = 0;
static double s_exposure_f0_sum = 0.0;
static float s_exposure_f0_min = 0.0f;
static float s_exposure_f0_max = 0.0f;
static float s_exposure_f0_last = 0.0f;
static double s_exposure_f1_sum = 0.0;
static float s_exposure_f1_min = 0.0f;
static float s_exposure_f1_max = 0.0f;
static float s_exposure_f1_last = 0.0f;
static uint64_t s_exposure_last_report_ms = 0;
#ifdef _WIN32
static CRITICAL_SECTION s_exposure_cs;
static int s_exposure_cs_inited = 0;
#endif

typedef struct {
    uint64_t caller_rip;
    void *out;
} ExposureStackFrame;

static _Thread_local ExposureStackFrame tl_exposure_query_stack[MAX_READBACK_DEPTH];
static _Thread_local int tl_exposure_query_depth = 0;

static void spiderman_on_exposure_query_exit(uint64_t caller_rip, void *out, uint8_t ret_al)
{
    uint64_t now_ms = time_monotonic_ns() / 1000000ULL;

#ifdef _WIN32
    if (!s_exposure_cs_inited) {
        InitializeCriticalSection(&s_exposure_cs);
        s_exposure_cs_inited = 1;
    }
    EnterCriticalSection(&s_exposure_cs);
#endif

    if (s_exposure_last_report_ms == 0) {
        s_exposure_last_report_ms = now_ms;
    }

    if (ret_al == 1 && s_eboot_base && caller_rip == s_eboot_base + 0x129392a && out) {
        uint64_t out_ptr = 0;
        if (safe_read_guest_mem((uint64_t)(uintptr_t)out + 8, &out_ptr, sizeof(out_ptr)) &&
            out_ptr) {
            float f0 = 0.0f, f1 = 0.0f;
            if (safe_read_guest_mem(out_ptr + 0, &f0, sizeof(f0)) &&
                safe_read_guest_mem(out_ptr + 8, &f1, sizeof(f1))) {
                if (s_exposure_reads == 0) {
                    s_exposure_f0_min = s_exposure_f0_max = f0;
                    s_exposure_f1_min = s_exposure_f1_max = f1;
                } else {
                    if (f0 < s_exposure_f0_min)
                        s_exposure_f0_min = f0;
                    if (f0 > s_exposure_f0_max)
                        s_exposure_f0_max = f0;
                    if (f1 < s_exposure_f1_min)
                        s_exposure_f1_min = f1;
                    if (f1 > s_exposure_f1_max)
                        s_exposure_f1_max = f1;
                }
                s_exposure_f0_last = f0;
                s_exposure_f1_last = f1;
                s_exposure_f0_sum += f0;
                s_exposure_f1_sum += f1;
                s_exposure_reads++;
            }
        }
    }

    if (now_ms - s_exposure_last_report_ms >= 5000) {
        float f0_avg =
            s_exposure_reads ? (float)(s_exposure_f0_sum / (double)s_exposure_reads) : 0.0f;
        float f1_avg =
            s_exposure_reads ? (float)(s_exposure_f1_sum / (double)s_exposure_reads) : 0.0f;
        printf(
            "Exposure readback (5 s): %llu reads, f0 %.4f/%.4f/%.4f/%.4f, f1 %.4f/%.4f/%.4f/%.4f\n",
            (unsigned long long)s_exposure_reads, s_exposure_f0_min, f0_avg, s_exposure_f0_max,
            s_exposure_f0_last, s_exposure_f1_min, f1_avg, s_exposure_f1_max, s_exposure_f1_last);
        fflush(stdout);
        s_exposure_reads = 0;
        s_exposure_f0_sum = 0.0;
        s_exposure_f1_sum = 0.0;
        s_exposure_f0_min = 0.0f;
        s_exposure_f0_max = 0.0f;
        s_exposure_f1_min = 0.0f;
        s_exposure_f1_max = 0.0f;
        s_exposure_last_report_ms = now_ms;
    }

#ifdef _WIN32
    LeaveCriticalSection(&s_exposure_cs);
#endif
}

static void spiderman_exposure_on_query_entry(uint64_t caller_rip, void *handle, void *out,
                                              uint32_t wait_flag)
{
    (void)handle;
    (void)wait_flag;
    if (tl_exposure_query_depth < MAX_READBACK_DEPTH) {
        tl_exposure_query_stack[tl_exposure_query_depth].caller_rip = caller_rip;
        tl_exposure_query_stack[tl_exposure_query_depth].out = out;
        tl_exposure_query_depth++;
    }
}

static uint64_t spiderman_exposure_on_query_exit(uint64_t ret_val)
{
    if (tl_exposure_query_depth > 0) {
        tl_exposure_query_depth--;
        uint64_t orig_ret = tl_exposure_query_stack[tl_exposure_query_depth].caller_rip;
        void *out = tl_exposure_query_stack[tl_exposure_query_depth].out;
        spiderman_on_exposure_query_exit(orig_ret, out, (uint8_t)ret_val);
        return orig_ret;
    }
    printf("EXPOSURE_TRACE: return-address stack underflow (query)\n");
    fflush(stdout);
    abort();
}

static void spiderman_check_report_readbacks(uint64_t now_ms)
{
    if (s_readback_last_report_ms == 0) {
        s_readback_last_report_ms = now_ms;
        return;
    }
    if (now_ms - s_readback_last_report_ms < 5000) {
        return;
    }
    s_readback_last_report_ms = now_ms;

    printf("[Spider-Man Readback Trace (5 s)] Submits (%zu unique):\n", s_num_submits);
    for (size_t i = 0; i < s_num_submits; i++) {
        UniqueSubmitRecord *s = &s_submits[i];
        uint64_t rel_caller = (s_eboot_base && s->caller_rip >= s_eboot_base)
                                  ? s->caller_rip - s_eboot_base
                                  : s->caller_rip;
        printf("  [submit #%zu] caller=eboot+0x%llx type=%u val_2c=0x%x label=0x%llx last_seq=%llu "
               "dst_t1=0x%llx cand_24=0x%x cand_28=0x%x (desc_size=%u) count=%llu\n",
               i, (unsigned long long)rel_caller, s->type, s->val_2c,
               (unsigned long long)s->label_addr, (unsigned long long)s->last_seq,
               (unsigned long long)s->dst_t1, s->cand_24, s->cand_28, s->desc_size,
               (unsigned long long)s->count);
        printf("    raw: %016llx %016llx %016llx %016llx\n", (unsigned long long)s->raw_qwords[0],
               (unsigned long long)s->raw_qwords[1], (unsigned long long)s->raw_qwords[2],
               (unsigned long long)s->raw_qwords[3]);
        printf("         %016llx %016llx %016llx %016llx\n", (unsigned long long)s->raw_qwords[4],
               (unsigned long long)s->raw_qwords[5], (unsigned long long)s->raw_qwords[6],
               (unsigned long long)s->raw_qwords[7]);
        printf("         %016llx %016llx %016llx %016llx\n", (unsigned long long)s->raw_qwords[8],
               (unsigned long long)s->raw_qwords[9], (unsigned long long)s->raw_qwords[10],
               (unsigned long long)s->raw_qwords[11]);
        s->count = 0;
    }

    printf("[Spider-Man Readback Trace (5 s)] Queries (%zu unique):\n", s_num_queries);
    for (size_t i = 0; i < s_num_queries; i++) {
        UniqueQueryRecord *q = &s_queries[i];
        uint64_t rel_caller = (s_eboot_base && q->caller_rip >= s_eboot_base)
                                  ? q->caller_rip - s_eboot_base
                                  : q->caller_rip;
        printf(
            "  [query #%zu] caller=eboot+0x%llx out_ptr=0x%llx (w=%u, h=%u) ret_al=%u count=%llu\n",
            i, (unsigned long long)rel_caller, (unsigned long long)q->out_ptr, q->out_w, q->out_h,
            q->ret_al, (unsigned long long)q->count);
        q->count = 0;
    }
    fflush(stdout);
}

static void spiderman_record_submit(uint64_t caller_rip, void *inner)
{
    if (!inner || !is_valid_guest_ptr(inner, 0x60))
        return;

    uint64_t qwords[12];
    for (int i = 0; i < 12; i++) {
        qwords[i] = *(const uint64_t *)((const char *)inner + i * 8);
    }

    uint32_t type = *(const uint32_t *)((const char *)inner + 0x0c);
    uint32_t val_2c = *(const uint32_t *)((const char *)inner + 0x2c);
    uint64_t label_addr = (uint64_t)(uintptr_t)((const char *)inner + 0x48);
    uint64_t seq = *(const uint64_t *)((const char *)inner + 0x40);
    uint32_t cand_24 = *(const uint32_t *)((const char *)inner + 0x24);
    uint32_t cand_28 = *(const uint32_t *)((const char *)inner + 0x28);
    uint32_t desc_size = ((cand_28 >> 13) & 0x3fff) + 1;

    uint32_t w18 = *(const uint32_t *)((const char *)inner + 0x18);
    uint32_t w1c = *(const uint32_t *)((const char *)inner + 0x1c);
    uint64_t dst_t1 = (((uint64_t)(w1c & 0xfff)) << 32) | w18;

#ifdef _WIN32
    if (s_readback_cs_inited)
        EnterCriticalSection(&s_readback_cs);
#endif

    int found = 0;
    for (size_t i = 0; i < s_num_submits; i++) {
        UniqueSubmitRecord *r = &s_submits[i];
        if (r->caller_rip == caller_rip && r->type == type && r->val_2c == val_2c &&
            r->dst_t1 == dst_t1) {
            r->last_seq = seq;
            r->cand_24 = cand_24;
            r->cand_28 = cand_28;
            r->desc_size = desc_size;
            memcpy(r->raw_qwords, qwords, sizeof(qwords));
            r->count++;
            found = 1;
            break;
        }
    }
    if (!found && s_num_submits < MAX_READBACK_SUBMITS) {
        UniqueSubmitRecord *r = &s_submits[s_num_submits++];
        r->caller_rip = caller_rip;
        r->type = type;
        r->val_2c = val_2c;
        r->label_addr = label_addr;
        r->last_seq = seq;
        r->dst_t1 = dst_t1;
        r->cand_24 = cand_24;
        r->cand_28 = cand_28;
        r->desc_size = desc_size;
        memcpy(r->raw_qwords, qwords, sizeof(qwords));
        r->count = 1;
    }

    uint64_t now_ms = time_monotonic_ns() / 1000000ULL;
    spiderman_check_report_readbacks(now_ms);

#ifdef _WIN32
    if (s_readback_cs_inited)
        LeaveCriticalSection(&s_readback_cs);
#endif
}

static void spiderman_record_query(uint64_t caller_rip, void *handle, void *out, uint32_t wait_flag,
                                   uint8_t ret_al)
{
    (void)handle;
    (void)wait_flag;
    uint64_t out_ptr = 0;
    uint32_t out_w = 0, out_h = 0;
    if (out && is_valid_guest_ptr(out, 16)) {
        out_w = *(const uint32_t *)out;
        out_h = *(const uint32_t *)((const char *)out + 4);
        out_ptr = *(const uint64_t *)((const char *)out + 8);
    }

#ifdef _WIN32
    if (s_readback_cs_inited)
        EnterCriticalSection(&s_readback_cs);
#endif

    int found = 0;
    for (size_t i = 0; i < s_num_queries; i++) {
        UniqueQueryRecord *r = &s_queries[i];
        if (r->caller_rip == caller_rip && r->out_ptr == out_ptr && r->ret_al == ret_al) {
            r->out_w = out_w;
            r->out_h = out_h;
            r->count++;
            found = 1;
            break;
        }
    }
    if (!found && s_num_queries < MAX_READBACK_QUERIES) {
        UniqueQueryRecord *r = &s_queries[s_num_queries++];
        r->caller_rip = caller_rip;
        r->out_ptr = out_ptr;
        r->out_w = out_w;
        r->out_h = out_h;
        r->ret_al = ret_al;
        r->count = 1;
    }

    uint64_t now_ms = time_monotonic_ns() / 1000000ULL;
    spiderman_check_report_readbacks(now_ms);

#ifdef _WIN32
    if (s_readback_cs_inited)
        LeaveCriticalSection(&s_readback_cs);
#endif
}

/* Trampoline callbacks */
static void spiderman_on_submit_entry(uint64_t caller_rip, void *ctx, void *inner, uint64_t arg3)
{
    (void)ctx;
    (void)arg3;
    if (tl_submit_depth < MAX_READBACK_DEPTH) {
        tl_submit_stack[tl_submit_depth].caller_rip = caller_rip;
        tl_submit_stack[tl_submit_depth].inner = inner;
        tl_submit_depth++;
    }
}

static uint64_t spiderman_on_submit_exit(void)
{
    if (tl_submit_depth > 0) {
        tl_submit_depth--;
        uint64_t orig_ret = tl_submit_stack[tl_submit_depth].caller_rip;
        void *inner = tl_submit_stack[tl_submit_depth].inner;
        spiderman_record_submit(orig_ret, inner);
        return orig_ret;
    }
    printf("READBACK_TRACE: return-address stack underflow (submit)\n");
    fflush(stdout);
    abort();
}

static void spiderman_on_query_entry(uint64_t caller_rip, void *handle, void *out,
                                     uint32_t wait_flag)
{
    if (tl_query_depth < MAX_READBACK_DEPTH) {
        tl_query_stack[tl_query_depth].caller_rip = caller_rip;
        tl_query_stack[tl_query_depth].handle = handle;
        tl_query_stack[tl_query_depth].out = out;
        tl_query_stack[tl_query_depth].wait_flag = wait_flag;
        tl_query_depth++;
    }
}

static uint64_t spiderman_on_query_exit(uint64_t ret_val)
{
    if (tl_query_depth > 0) {
        tl_query_depth--;
        uint64_t orig_ret = tl_query_stack[tl_query_depth].caller_rip;
        void *handle = tl_query_stack[tl_query_depth].handle;
        void *out = tl_query_stack[tl_query_depth].out;
        uint32_t wait_flag = tl_query_stack[tl_query_depth].wait_flag;
        spiderman_record_query(orig_ret, handle, out, wait_flag, (uint8_t)ret_val);
        if (s_exposure_trace_enabled) {
            spiderman_on_exposure_query_exit(orig_ret, out, (uint8_t)ret_val);
        }
        return orig_ret;
    }
    printf("READBACK_TRACE: return-address stack underflow (query)\n");
    fflush(stdout);
    abort();
}

/* 0x1265030 TryGetReadbackBuffer wrapper full signature with mask (32 bytes, unique match in 1.00 eboot) */
static const unsigned char s_sig_query[32] = {
    0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x53,
    0x48, 0x83, 0xec, 0x20, 0x4c, 0x8b, 0x25, 0x00, 0x00, 0x00, 0x00, /* rip-relative disp */
    0x49, 0x89, 0xf6, 0xc5, 0xf8, 0x57, 0xc0, 0x48, 0x89, 0xfb};
static const unsigned char s_mask_query[32] = {
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff};

static void spiderman_install_readback_trace(Module *main)
{
    const char *env_trace = getenv("ORBIS_SPIDERMAN_READBACK_TRACE");
    if (!env_trace || env_trace[0] != '1') {
        return;
    }

    /* 0x12aa7e0 SubmitReadback core full signature with mask (30 bytes, unique match in 1.00 eboot) */
    static const unsigned char
        sig_submit[30] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
                          0x41, 0x54, 0x53, 0x48, 0x81, 0xec, 0xd8, 0x00, 0x00, 0x00,
                          0x4c, 0x8b, 0x3d, 0x00, 0x00, 0x00, 0x00, /* rip-relative disp */
                          0x49, 0x89, 0xfc};
    static const unsigned char mask_submit[30] = {
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff};

    /* using s_sig_query / s_mask_query */

    unsigned char *p_submit =
        exec_find_unique_masked(main, sig_submit, mask_submit, sizeof(sig_submit),
                                "Spider-Man: SubmitReadback core (0x12aa7e0)");
    if (!p_submit)
        return;

    unsigned char *p_query =
        exec_find_unique_masked(main, s_sig_query, s_mask_query, sizeof(s_sig_query),
                                "Spider-Man: TryGetReadbackBuffer wrapper (0x1265030)");
    if (!p_query)
        return;

    uint8_t *tramp_buf = host_alloc_exec(1024);
    if (!tramp_buf) {
        printf(
            "Diagnostic 'ORBIS_SPIDERMAN_READBACK_TRACE': failed to allocate trampoline memory\n");
        return;
    }

    s_eboot_base = (uintptr_t)main->base;

#ifdef _WIN32
    if (!s_readback_cs_inited) {
        InitializeCriticalSection(&s_readback_cs);
        s_readback_cs_inited = 1;
    }
#endif

    uint8_t *t_sub_entry = tramp_buf;
    uint8_t *t_sub_exit = tramp_buf + 160;
    uint8_t *t_que_entry = tramp_buf + 320;
    uint8_t *t_que_exit = tramp_buf + 480;

    const uint64_t fn_sub_entry = (uint64_t)(uintptr_t)spiderman_on_submit_entry;
    const uint64_t fn_sub_exit = (uint64_t)(uintptr_t)spiderman_on_submit_exit;
    const uint64_t fn_que_entry = (uint64_t)(uintptr_t)spiderman_on_query_entry;
    const uint64_t fn_que_exit = (uint64_t)(uintptr_t)spiderman_on_query_exit;

    const uint64_t addr_sub_exit = (uint64_t)(uintptr_t)t_sub_exit;
    const uint64_t addr_que_exit = (uint64_t)(uintptr_t)t_que_exit;

    const uint64_t addr_sub_cont = (uint64_t)(uintptr_t)(p_submit + 13);
    const uint64_t addr_que_cont = (uint64_t)(uintptr_t)(p_query + 15);

    /* 1. Build t_sub_entry */
    size_t k = 0;
    t_sub_entry[k++] = 0x9c; /* pushfq */
    t_sub_entry[k++] = 0x50; /* push rax */
    t_sub_entry[k++] = 0x51; /* push rcx */
    t_sub_entry[k++] = 0x52; /* push rdx */
    t_sub_entry[k++] = 0x56; /* push rsi */
    t_sub_entry[k++] = 0x57; /* push rdi */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x50; /* push r8 */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x51; /* push r9 */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x52; /* push r10 */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x53; /* push r11 */

    /* Setup arguments: rcx=[rsp+0x50], rdx=[rsp+0x20], r8=[rsp+0x28], r9=[rsp+0x30] */
    t_sub_entry[k++] = 0x48;
    t_sub_entry[k++] = 0x8b;
    t_sub_entry[k++] = 0x4c;
    t_sub_entry[k++] = 0x24;
    t_sub_entry[k++] = 0x50;
    t_sub_entry[k++] = 0x48;
    t_sub_entry[k++] = 0x8b;
    t_sub_entry[k++] = 0x54;
    t_sub_entry[k++] = 0x24;
    t_sub_entry[k++] = 0x20;
    t_sub_entry[k++] = 0x4c;
    t_sub_entry[k++] = 0x8b;
    t_sub_entry[k++] = 0x44;
    t_sub_entry[k++] = 0x24;
    t_sub_entry[k++] = 0x28;
    t_sub_entry[k++] = 0x4c;
    t_sub_entry[k++] = 0x8b;
    t_sub_entry[k++] = 0x4c;
    t_sub_entry[k++] = 0x24;
    t_sub_entry[k++] = 0x30;

    /* Align stack and call */
    t_sub_entry[k++] = 0x48;
    t_sub_entry[k++] = 0x83;
    t_sub_entry[k++] = 0xec;
    t_sub_entry[k++] = 0x28;
    t_sub_entry[k++] = 0x48;
    t_sub_entry[k++] = 0xb8;
    memcpy(t_sub_entry + k, &fn_sub_entry, 8);
    k += 8;
    t_sub_entry[k++] = 0xff;
    t_sub_entry[k++] = 0xd0; /* call rax */
    t_sub_entry[k++] = 0x48;
    t_sub_entry[k++] = 0x83;
    t_sub_entry[k++] = 0xc4;
    t_sub_entry[k++] = 0x28;

    /* Replace return address at [rsp+0x50] with t_sub_exit */
    t_sub_entry[k++] = 0x48;
    t_sub_entry[k++] = 0xb8;
    memcpy(t_sub_entry + k, &addr_sub_exit, 8);
    k += 8;
    t_sub_entry[k++] = 0x48;
    t_sub_entry[k++] = 0x89;
    t_sub_entry[k++] = 0x44;
    t_sub_entry[k++] = 0x24;
    t_sub_entry[k++] = 0x50;

    /* Restore registers */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x5b; /* pop r11 */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x5a; /* pop r10 */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x59; /* pop r9 */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x58; /* pop r8 */
    t_sub_entry[k++] = 0x5f; /* pop rdi */
    t_sub_entry[k++] = 0x5e; /* pop rsi */
    t_sub_entry[k++] = 0x5a; /* pop rdx */
    t_sub_entry[k++] = 0x59; /* pop rcx */
    t_sub_entry[k++] = 0x58; /* pop rax */
    t_sub_entry[k++] = 0x9d; /* popfq */

    /* Replaced instructions of 0x12aa7e0 (13 bytes) */
    t_sub_entry[k++] = 0x55; /* push rbp */
    t_sub_entry[k++] = 0x48;
    t_sub_entry[k++] = 0x89;
    t_sub_entry[k++] = 0xe5; /* mov rbp, rsp */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x57; /* push r15 */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x56; /* push r14 */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x55; /* push r13 */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x54; /* push r12 */
    t_sub_entry[k++] = 0x53; /* push rbx */

    /* Jump to p_submit + 13 */
    t_sub_entry[k++] = 0x49;
    t_sub_entry[k++] = 0xbb;
    memcpy(t_sub_entry + k, &addr_sub_cont, 8);
    k += 8;
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0xff;
    t_sub_entry[k++] = 0xe3; /* jmp r11 */

    /* 2. Build t_sub_exit
     * At entry from ret: rsp mod 16 == 0.
     * sub rsp, 8: rsp mod 16 == 8 (slot for orig_ret).
     * 10 pushes (80 bytes): rsp mod 16 == 8. Slot is at [rsp + 80] = [rsp + 0x50].
     * sub rsp, 0x28: rsp mod 16 == 0 (32-byte shadow store + 8 bytes padding). rsp mod 16 at call is 0.
     * call fn_sub_exit
     * add rsp, 0x28: rsp mod 16 == 8 (rsp restored to pushed frame).
     * mov [rsp + 0x50], rax: store orig_ret into slot.
     */
    k = 0;
    t_sub_exit[k++] = 0x48;
    t_sub_exit[k++] = 0x83;
    t_sub_exit[k++] = 0xec;
    t_sub_exit[k++] = 0x08; /* sub rsp, 8 */
    t_sub_exit[k++] = 0x9c;
    t_sub_exit[k++] = 0x50;
    t_sub_exit[k++] = 0x51;
    t_sub_exit[k++] = 0x52;
    t_sub_exit[k++] = 0x56;
    t_sub_exit[k++] = 0x57;
    t_sub_exit[k++] = 0x41;
    t_sub_exit[k++] = 0x50;
    t_sub_exit[k++] = 0x41;
    t_sub_exit[k++] = 0x51;
    t_sub_exit[k++] = 0x41;
    t_sub_exit[k++] = 0x52;
    t_sub_exit[k++] = 0x41;
    t_sub_exit[k++] = 0x53;

    t_sub_exit[k++] = 0x48;
    t_sub_exit[k++] = 0x83;
    t_sub_exit[k++] = 0xec;
    t_sub_exit[k++] = 0x28; /* sub rsp, 0x28: rsp mod 16 == 0 at call */
    t_sub_exit[k++] = 0x48;
    t_sub_exit[k++] = 0xb8;
    memcpy(t_sub_exit + k, &fn_sub_exit, 8);
    k += 8;
    t_sub_exit[k++] = 0xff;
    t_sub_exit[k++] = 0xd0; /* call rax */
    t_sub_exit[k++] = 0x48;
    t_sub_exit[k++] = 0x83;
    t_sub_exit[k++] = 0xc4;
    t_sub_exit[k++] = 0x28; /* add rsp, 0x28: restored to pushed frame */

    t_sub_exit[k++] = 0x48;
    t_sub_exit[k++] = 0x89;
    t_sub_exit[k++] = 0x44;
    t_sub_exit[k++] = 0x24;
    t_sub_exit[k++] = 0x50; /* mov [rsp + 0x50], rax */

    t_sub_exit[k++] = 0x41;
    t_sub_exit[k++] = 0x5b;
    t_sub_exit[k++] = 0x41;
    t_sub_exit[k++] = 0x5a;
    t_sub_exit[k++] = 0x41;
    t_sub_exit[k++] = 0x59;
    t_sub_exit[k++] = 0x41;
    t_sub_exit[k++] = 0x58;
    t_sub_exit[k++] = 0x5f;
    t_sub_exit[k++] = 0x5e;
    t_sub_exit[k++] = 0x5a;
    t_sub_exit[k++] = 0x59;
    t_sub_exit[k++] = 0x58;
    t_sub_exit[k++] = 0x9d;
    t_sub_exit[k++] = 0xc3;

    /* 3. Build t_que_entry */
    k = 0;
    t_que_entry[k++] = 0x9c;
    t_que_entry[k++] = 0x50;
    t_que_entry[k++] = 0x51;
    t_que_entry[k++] = 0x52;
    t_que_entry[k++] = 0x56;
    t_que_entry[k++] = 0x57;
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x50;
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x51;
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x52;
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x53;

    t_que_entry[k++] = 0x48;
    t_que_entry[k++] = 0x8b;
    t_que_entry[k++] = 0x4c;
    t_que_entry[k++] = 0x24;
    t_que_entry[k++] = 0x50;
    t_que_entry[k++] = 0x48;
    t_que_entry[k++] = 0x8b;
    t_que_entry[k++] = 0x54;
    t_que_entry[k++] = 0x24;
    t_que_entry[k++] = 0x20;
    t_que_entry[k++] = 0x4c;
    t_que_entry[k++] = 0x8b;
    t_que_entry[k++] = 0x44;
    t_que_entry[k++] = 0x24;
    t_que_entry[k++] = 0x28;
    t_que_entry[k++] = 0x4c;
    t_que_entry[k++] = 0x8b;
    t_que_entry[k++] = 0x4c;
    t_que_entry[k++] = 0x24;
    t_que_entry[k++] = 0x30;

    t_que_entry[k++] = 0x48;
    t_que_entry[k++] = 0x83;
    t_que_entry[k++] = 0xec;
    t_que_entry[k++] = 0x28;
    t_que_entry[k++] = 0x48;
    t_que_entry[k++] = 0xb8;
    memcpy(t_que_entry + k, &fn_que_entry, 8);
    k += 8;
    t_que_entry[k++] = 0xff;
    t_que_entry[k++] = 0xd0;
    t_que_entry[k++] = 0x48;
    t_que_entry[k++] = 0x83;
    t_que_entry[k++] = 0xc4;
    t_que_entry[k++] = 0x28;

    t_que_entry[k++] = 0x48;
    t_que_entry[k++] = 0xb8;
    memcpy(t_que_entry + k, &addr_que_exit, 8);
    k += 8;
    t_que_entry[k++] = 0x48;
    t_que_entry[k++] = 0x89;
    t_que_entry[k++] = 0x44;
    t_que_entry[k++] = 0x24;
    t_que_entry[k++] = 0x50;

    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x5b;
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x5a;
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x59;
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x58;
    t_que_entry[k++] = 0x5f;
    t_que_entry[k++] = 0x5e;
    t_que_entry[k++] = 0x5a;
    t_que_entry[k++] = 0x59;
    t_que_entry[k++] = 0x58;
    t_que_entry[k++] = 0x9d;

    /* Replaced instructions of 0x1265030 (15 bytes) */
    t_que_entry[k++] = 0x55; /* push rbp */
    t_que_entry[k++] = 0x48;
    t_que_entry[k++] = 0x89;
    t_que_entry[k++] = 0xe5; /* mov rbp, rsp */
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x57; /* push r15 */
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x56; /* push r14 */
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x54; /* push r12 */
    t_que_entry[k++] = 0x53; /* push rbx */
    t_que_entry[k++] = 0x48;
    t_que_entry[k++] = 0x83;
    t_que_entry[k++] = 0xec;
    t_que_entry[k++] = 0x20; /* sub rsp, 0x20 */

    t_que_entry[k++] = 0x49;
    t_que_entry[k++] = 0xbb;
    memcpy(t_que_entry + k, &addr_que_cont, 8);
    k += 8;
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0xff;
    t_que_entry[k++] = 0xe3;

    /* 4. Build t_que_exit
     * At entry from ret: rsp mod 16 == 0.
     * sub rsp, 8: rsp mod 16 == 8 (slot for orig_ret).
     * 10 pushes (80 bytes): rsp mod 16 == 8. Slot is at [rsp + 80] = [rsp + 0x50].
     * Saved rax is at [rsp + 64] = [rsp + 0x40].
     * rcx = [rsp + 0x40]: pass return value in rcx.
     * sub rsp, 0x28: rsp mod 16 == 0 (32-byte shadow store + 8 bytes padding). rsp mod 16 at call is 0.
     * call fn_que_exit
     * add rsp, 0x28: rsp mod 16 == 8 (rsp restored to pushed frame).
     * mov [rsp + 0x50], rax: store orig_ret into slot.
     */
    k = 0;
    t_que_exit[k++] = 0x48;
    t_que_exit[k++] = 0x83;
    t_que_exit[k++] = 0xec;
    t_que_exit[k++] = 0x08; /* sub rsp, 8 */
    t_que_exit[k++] = 0x9c;
    t_que_exit[k++] = 0x50;
    t_que_exit[k++] = 0x51;
    t_que_exit[k++] = 0x52;
    t_que_exit[k++] = 0x56;
    t_que_exit[k++] = 0x57;
    t_que_exit[k++] = 0x41;
    t_que_exit[k++] = 0x50;
    t_que_exit[k++] = 0x41;
    t_que_exit[k++] = 0x51;
    t_que_exit[k++] = 0x41;
    t_que_exit[k++] = 0x52;
    t_que_exit[k++] = 0x41;
    t_que_exit[k++] = 0x53;

    /* rcx = [rsp + 0x40] (saved rax) */
    t_que_exit[k++] = 0x48;
    t_que_exit[k++] = 0x8b;
    t_que_exit[k++] = 0x4c;
    t_que_exit[k++] = 0x24;
    t_que_exit[k++] = 0x40;
    t_que_exit[k++] = 0x48;
    t_que_exit[k++] = 0x83;
    t_que_exit[k++] = 0xec;
    t_que_exit[k++] = 0x28; /* sub rsp, 0x28: rsp mod 16 == 0 at call */
    t_que_exit[k++] = 0x48;
    t_que_exit[k++] = 0xb8;
    memcpy(t_que_exit + k, &fn_que_exit, 8);
    k += 8;
    t_que_exit[k++] = 0xff;
    t_que_exit[k++] = 0xd0; /* call rax */
    t_que_exit[k++] = 0x48;
    t_que_exit[k++] = 0x83;
    t_que_exit[k++] = 0xc4;
    t_que_exit[k++] = 0x28; /* add rsp, 0x28: restored to pushed frame */

    t_que_exit[k++] = 0x48;
    t_que_exit[k++] = 0x89;
    t_que_exit[k++] = 0x44;
    t_que_exit[k++] = 0x24;
    t_que_exit[k++] = 0x50; /* mov [rsp + 0x50], rax */

    t_que_exit[k++] = 0x41;
    t_que_exit[k++] = 0x5b;
    t_que_exit[k++] = 0x41;
    t_que_exit[k++] = 0x5a;
    t_que_exit[k++] = 0x41;
    t_que_exit[k++] = 0x59;
    t_que_exit[k++] = 0x41;
    t_que_exit[k++] = 0x58;
    t_que_exit[k++] = 0x5f;
    t_que_exit[k++] = 0x5e;
    t_que_exit[k++] = 0x5a;
    t_que_exit[k++] = 0x59;
    t_que_exit[k++] = 0x58; /* restores original rax */
    t_que_exit[k++] = 0x9d;
    t_que_exit[k++] = 0xc3;

    /* Install 13-byte jump at p_submit */
    uint8_t jmp_submit[13];
    const uint64_t target_sub = (uint64_t)(uintptr_t)t_sub_entry;
    jmp_submit[0] = 0x49;
    jmp_submit[1] = 0xbb;
    memcpy(jmp_submit + 2, &target_sub, 8);
    jmp_submit[10] = 0x41;
    jmp_submit[11] = 0xff;
    jmp_submit[12] = 0xe3;
#ifdef _WIN32
    DWORD old_prot;
    VirtualProtect(p_submit, 13, PAGE_EXECUTE_READWRITE, &old_prot);
#endif
    memcpy(p_submit, jmp_submit, 13);

    /* Install 15-byte jump at p_query */
    uint8_t jmp_query[15];
    const uint64_t target_que = (uint64_t)(uintptr_t)t_que_entry;
    jmp_query[0] = 0x49;
    jmp_query[1] = 0xbb;
    memcpy(jmp_query + 2, &target_que, 8);
    jmp_query[10] = 0x41;
    jmp_query[11] = 0xff;
    jmp_query[12] = 0xe3;
    jmp_query[13] = 0x90;
    jmp_query[14] = 0x90;
#ifdef _WIN32
    VirtualProtect(p_query, 15, PAGE_EXECUTE_READWRITE, &old_prot);
#endif
    memcpy(p_query, jmp_query, 15);

    printf("Diagnostic 'ORBIS_SPIDERMAN_READBACK_TRACE': SubmitReadback core hook installed at "
           "eboot.bin+0x%llx\n",
           (unsigned long long)(p_submit - main->base));
    printf("Diagnostic 'ORBIS_SPIDERMAN_READBACK_TRACE': TryGetReadbackBuffer wrapper hook "
           "installed at eboot.bin+0x%llx\n",
           (unsigned long long)(p_query - main->base));
}

static void spiderman_install_exposure_trace(Module *main)
{
    unsigned char *p_query =
        exec_find_unique_masked(main, s_sig_query, s_mask_query, sizeof(s_sig_query),
                                "Spider-Man: TryGetReadbackBuffer wrapper (0x1265030)");
    if (!p_query)
        return;

    uint8_t *tramp_buf = host_alloc_exec(512);
    if (!tramp_buf) {
        printf(
            "Diagnostic 'ORBIS_SPIDERMAN_EXPOSURE_TRACE': failed to allocate trampoline memory\n");
        return;
    }

    uint8_t *t_que_entry = tramp_buf;
    uint8_t *t_que_exit = tramp_buf + 200;

    const uint64_t fn_que_entry = (uint64_t)(uintptr_t)spiderman_exposure_on_query_entry;
    const uint64_t fn_que_exit = (uint64_t)(uintptr_t)spiderman_exposure_on_query_exit;

    const uint64_t addr_que_exit = (uint64_t)(uintptr_t)t_que_exit;
    const uint64_t addr_que_cont = (uint64_t)(uintptr_t)(p_query + 15);

    /* 1. Build t_que_entry */
    size_t k = 0;
    t_que_entry[k++] = 0x9c; /* pushfq */
    t_que_entry[k++] = 0x50; /* push rax */
    t_que_entry[k++] = 0x51; /* push rcx */
    t_que_entry[k++] = 0x52; /* push rdx */
    t_que_entry[k++] = 0x56; /* push rsi */
    t_que_entry[k++] = 0x57; /* push rdi */
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x50; /* push r8 */
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x51; /* push r9 */
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x52; /* push r10 */
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x53; /* push r11 */

    /* Setup arguments: rcx=[rsp+0x50] (caller_rip), rdx=[rsp+0x20] (handle), r8=[rsp+0x28] (out), r9=[rsp+0x30] (wait_flag) */
    t_que_entry[k++] = 0x48;
    t_que_entry[k++] = 0x8b;
    t_que_entry[k++] = 0x4c;
    t_que_entry[k++] = 0x24;
    t_que_entry[k++] = 0x50;
    t_que_entry[k++] = 0x48;
    t_que_entry[k++] = 0x8b;
    t_que_entry[k++] = 0x54;
    t_que_entry[k++] = 0x24;
    t_que_entry[k++] = 0x20;
    t_que_entry[k++] = 0x4c;
    t_que_entry[k++] = 0x8b;
    t_que_entry[k++] = 0x44;
    t_que_entry[k++] = 0x24;
    t_que_entry[k++] = 0x28;
    t_que_entry[k++] = 0x4c;
    t_que_entry[k++] = 0x8b;
    t_que_entry[k++] = 0x4c;
    t_que_entry[k++] = 0x24;
    t_que_entry[k++] = 0x30;

    /* Align stack and call */
    t_que_entry[k++] = 0x48;
    t_que_entry[k++] = 0x83;
    t_que_entry[k++] = 0xec;
    t_que_entry[k++] = 0x28;
    t_que_entry[k++] = 0x48;
    t_que_entry[k++] = 0xb8;
    memcpy(t_que_entry + k, &fn_que_entry, 8);
    k += 8;
    t_que_entry[k++] = 0xff;
    t_que_entry[k++] = 0xd0; /* call rax */
    t_que_entry[k++] = 0x48;
    t_que_entry[k++] = 0x83;
    t_que_entry[k++] = 0xc4;
    t_que_entry[k++] = 0x28;

    /* Replace return address at [rsp+0x50] with addr_que_exit */
    t_que_entry[k++] = 0x48;
    t_que_entry[k++] = 0xb8;
    memcpy(t_que_entry + k, &addr_que_exit, 8);
    k += 8;
    t_que_entry[k++] = 0x48;
    t_que_entry[k++] = 0x89;
    t_que_entry[k++] = 0x44;
    t_que_entry[k++] = 0x24;
    t_que_entry[k++] = 0x50;

    /* Restore registers */
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x5b; /* pop r11 */
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x5a; /* pop r10 */
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x59; /* pop r9 */
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x58; /* pop r8 */
    t_que_entry[k++] = 0x5f; /* pop rdi */
    t_que_entry[k++] = 0x5e; /* pop rsi */
    t_que_entry[k++] = 0x5a; /* pop rdx */
    t_que_entry[k++] = 0x59; /* pop rcx */
    t_que_entry[k++] = 0x58; /* pop rax */
    t_que_entry[k++] = 0x9d; /* popfq */

    /* Replaced instructions of 0x1265030 (15 bytes) */
    t_que_entry[k++] = 0x55; /* push rbp */
    t_que_entry[k++] = 0x48;
    t_que_entry[k++] = 0x89;
    t_que_entry[k++] = 0xe5; /* mov rbp, rsp */
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x57; /* push r15 */
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x56; /* push r14 */
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0x54; /* push r12 */
    t_que_entry[k++] = 0x53; /* push rbx */
    t_que_entry[k++] = 0x48;
    t_que_entry[k++] = 0x83;
    t_que_entry[k++] = 0xec;
    t_que_entry[k++] = 0x20; /* sub rsp, 0x20 */

    t_que_entry[k++] = 0x49;
    t_que_entry[k++] = 0xbb;
    memcpy(t_que_entry + k, &addr_que_cont, 8);
    k += 8;
    t_que_entry[k++] = 0x41;
    t_que_entry[k++] = 0xff;
    t_que_entry[k++] = 0xe3; /* jmp r11 */

    /* 2. Build t_que_exit */
    k = 0;
    t_que_exit[k++] = 0x48;
    t_que_exit[k++] = 0x83;
    t_que_exit[k++] = 0xec;
    t_que_exit[k++] = 0x08; /* sub rsp, 8 */
    t_que_exit[k++] = 0x9c;
    t_que_exit[k++] = 0x50;
    t_que_exit[k++] = 0x51;
    t_que_exit[k++] = 0x52;
    t_que_exit[k++] = 0x56;
    t_que_exit[k++] = 0x57;
    t_que_exit[k++] = 0x41;
    t_que_exit[k++] = 0x50;
    t_que_exit[k++] = 0x41;
    t_que_exit[k++] = 0x51;
    t_que_exit[k++] = 0x41;
    t_que_exit[k++] = 0x52;
    t_que_exit[k++] = 0x41;
    t_que_exit[k++] = 0x53;

    /* rcx = [rsp + 0x40] (saved rax) */
    t_que_exit[k++] = 0x48;
    t_que_exit[k++] = 0x8b;
    t_que_exit[k++] = 0x4c;
    t_que_exit[k++] = 0x24;
    t_que_exit[k++] = 0x40;
    t_que_exit[k++] = 0x48;
    t_que_exit[k++] = 0x83;
    t_que_exit[k++] = 0xec;
    t_que_exit[k++] = 0x28; /* sub rsp, 0x28 */
    t_que_exit[k++] = 0x48;
    t_que_exit[k++] = 0xb8;
    memcpy(t_que_exit + k, &fn_que_exit, 8);
    k += 8;
    t_que_exit[k++] = 0xff;
    t_que_exit[k++] = 0xd0; /* call rax */
    t_que_exit[k++] = 0x48;
    t_que_exit[k++] = 0x83;
    t_que_exit[k++] = 0xc4;
    t_que_exit[k++] = 0x28; /* add rsp, 0x28 */

    t_que_exit[k++] = 0x48;
    t_que_exit[k++] = 0x89;
    t_que_exit[k++] = 0x44;
    t_que_exit[k++] = 0x24;
    t_que_exit[k++] = 0x50; /* mov [rsp + 0x50], rax */

    t_que_exit[k++] = 0x41;
    t_que_exit[k++] = 0x5b;
    t_que_exit[k++] = 0x41;
    t_que_exit[k++] = 0x5a;
    t_que_exit[k++] = 0x41;
    t_que_exit[k++] = 0x59;
    t_que_exit[k++] = 0x41;
    t_que_exit[k++] = 0x58;
    t_que_exit[k++] = 0x5f;
    t_que_exit[k++] = 0x5e;
    t_que_exit[k++] = 0x5a;
    t_que_exit[k++] = 0x59;
    t_que_exit[k++] = 0x58; /* restores original rax */
    t_que_exit[k++] = 0x9d;
    t_que_exit[k++] = 0xc3;

    /* Install 15-byte jump at p_query */
    uint8_t jmp_query[15];
    const uint64_t target_que = (uint64_t)(uintptr_t)t_que_entry;
    jmp_query[0] = 0x49;
    jmp_query[1] = 0xbb;
    memcpy(jmp_query + 2, &target_que, 8);
    jmp_query[10] = 0x41;
    jmp_query[11] = 0xff;
    jmp_query[12] = 0xe3;
    jmp_query[13] = 0x90;
    jmp_query[14] = 0x90;
#ifdef _WIN32
    DWORD old_prot;
    VirtualProtect(p_query, 15, PAGE_EXECUTE_READWRITE, &old_prot);
#endif
    memcpy(p_query, jmp_query, 15);
#ifdef _WIN32
    VirtualProtect(p_query, 15, old_prot, &old_prot);
#endif

    printf("Diagnostic 'ORBIS_SPIDERMAN_EXPOSURE_TRACE': TryGetReadbackBuffer wrapper hook "
           "installed at eboot.bin+0x%llx\n",
           (unsigned long long)(p_query - main->base));
    fflush(stdout);
}

/* Production label-gated readbacks hook (ORBIS_LABEL_GATED_READBACKS=1) */
#define MAX_PROD_READBACK_DEPTH 16
typedef struct {
    uint64_t caller_rip;
    void *inner;
} ProdSubmitFrame;

static __thread ProdSubmitFrame tl_prod_submit_stack[MAX_PROD_READBACK_DEPTH];
static __thread int tl_prod_submit_depth = 0;

static void spiderman_prod_on_submit_entry(uint64_t caller_rip, void *ctx, void *inner,
                                           uint64_t arg3)
{
    (void)ctx;
    (void)arg3;
    if (tl_prod_submit_depth < MAX_PROD_READBACK_DEPTH) {
        tl_prod_submit_stack[tl_prod_submit_depth].caller_rip = caller_rip;
        tl_prod_submit_stack[tl_prod_submit_depth].inner = inner;
        tl_prod_submit_depth++;
    }
}

static uint64_t s_gate_only_callers[16];
static size_t s_gate_only_count = 0;
static int s_gate_only_active = 0;

static void spiderman_init_gate_only(void)
{
    const char *env = getenv("ORBIS_GATE_ONLY");
    if (!env || !env[0]) {
        s_gate_only_active = 0;
        return;
    }
    s_gate_only_active = 1;
    s_gate_only_count = 0;
    const char *p = env;
    while (*p && s_gate_only_count < 16) {
        while (*p == ' ' || *p == ',' || *p == ';' || *p == '	')
            p++;
        if (!*p)
            break;
        char *end = NULL;
        unsigned long long val = strtoull(p, &end, 16);
        if (end == p) {
            p++;
        } else {
            s_gate_only_callers[s_gate_only_count++] = (uint64_t)val;
            p = end;
        }
    }
    printf("Label-gated readbacks: ORBIS_GATE_ONLY active (%zu callers specified):\n",
           s_gate_only_count);
    for (size_t i = 0; i < s_gate_only_count; ++i) {
        printf("  - 0x%llx\n", (unsigned long long)s_gate_only_callers[i]);
    }
    fflush(stdout);
}

/* Unified memory shadow results (ORBIS_UMM_SHADOW=<caller>[,...], type-1 readbacks): the GPU's result
 * stays in its buffer, the guest page is never locked (the CPU keeps reading the previous result),
 * and at the completion label the bytes are copied in, then the label written. Exposure 0x1264fea. */
static uint64_t s_shadow_callers[16];
static size_t s_shadow_count = 0;

static void spiderman_init_shadow(void)
{
    const char *p = getenv("ORBIS_UMM_SHADOW");
    s_shadow_count = 0;
    while (p && *p && s_shadow_count < 16) {
        while (*p == ' ' || *p == ',' || *p == ';' || *p == '\t')
            p++;
        if (!*p)
            break;
        char *end = NULL;
        unsigned long long val = strtoull(p, &end, 16);
        if (end == p) {
            p++;
        } else {
            s_shadow_callers[s_shadow_count++] = (uint64_t)val;
            p = end;
        }
    }
    printf("UMM shadow results: %zu readback caller(s) (ORBIS_UMM_SHADOW)\n", s_shadow_count);
    for (size_t i = 0; i < s_shadow_count; ++i) {
        printf("  - 0x%llx\n", (unsigned long long)s_shadow_callers[i]);
    }
    fflush(stdout);
}

static int is_caller_shadow(uint64_t rel_caller)
{
    for (size_t i = 0; i < s_shadow_count; ++i) {
        if (s_shadow_callers[i] == rel_caller)
            return 1;
    }
    return 0;
}

static int is_caller_gate_enabled(uint64_t rel_caller)
{
    if (!s_gate_only_active)
        return 1;
    for (size_t i = 0; i < s_gate_only_count; ++i) {
        if (s_gate_only_callers[i] == rel_caller)
            return 1;
    }
    return 0;
}

struct DistinctReadbackReg {
    uint64_t caller;
    uint32_t type;
    uint64_t dst;
    uint64_t size;
};
static struct DistinctReadbackReg s_seen_readbacks[64];
static size_t s_seen_readback_count = 0;
static volatile long s_seen_lock = 0;

static void log_readback_registered_once(uint64_t caller, uint32_t type, uint64_t dst,
                                         uint64_t size)
{
#ifdef _WIN32
    while (_InterlockedCompareExchange(&s_seen_lock, 1, 0) != 0) {
        Sleep(0);
    }
#endif
    for (size_t i = 0; i < s_seen_readback_count; ++i) {
        if (s_seen_readbacks[i].caller == caller && s_seen_readbacks[i].type == type &&
            s_seen_readbacks[i].dst == dst && s_seen_readbacks[i].size == size) {
#ifdef _WIN32
            _InterlockedExchange(&s_seen_lock, 0);
#endif
            return;
        }
    }
    if (s_seen_readback_count < 64) {
        s_seen_readbacks[s_seen_readback_count].caller = caller;
        s_seen_readbacks[s_seen_readback_count].type = type;
        s_seen_readbacks[s_seen_readback_count].dst = dst;
        s_seen_readbacks[s_seen_readback_count].size = size;
        s_seen_readback_count++;
    }
#ifdef _WIN32
    _InterlockedExchange(&s_seen_lock, 0);
#endif
    printf("Readback registered: caller eboot+0x%llx, type %u, dst 0x%llx, size %llu\n",
           (unsigned long long)caller, type, (unsigned long long)dst, (unsigned long long)size);
    fflush(stdout);
}

static uint64_t spiderman_prod_on_submit_exit(void)
{
    if (tl_prod_submit_depth > 0) {
        tl_prod_submit_depth--;
        uint64_t orig_ret = tl_prod_submit_stack[tl_prod_submit_depth].caller_rip;
        const uint8_t *inner = (const uint8_t *)tl_prod_submit_stack[tl_prod_submit_depth].inner;
        if (inner) {
            uint32_t type = *(const uint32_t *)(inner + 0x0c);
            uint64_t rel_caller =
                (s_eboot_base && orig_ret >= s_eboot_base) ? orig_ret - s_eboot_base : orig_ret;
            if (type == 1 && is_caller_shadow(rel_caller)) {
                uint32_t base_lo = *(const uint32_t *)(inner + 0x18);
                uint32_t base_hi = *(const uint32_t *)(inner + 0x1c);
                uint64_t dst = ((uint64_t)(base_hi & 0xfff) << 32) | base_lo;
                uint32_t size = *(const uint32_t *)(inner + 0x28);
                uint64_t seq = *(const uint64_t *)(inner + 0x40);
                uint64_t label_addr = (uint64_t)(uintptr_t)(inner + 0x48);
                if (size != 0 && size <= 4096) {
                    orbisgpu_register_shadow_readback(label_addr, seq, dst, (uint64_t)size);
                    log_readback_registered_once(rel_caller, 100 + type, dst, (uint64_t)size);
                }
                return orig_ret;
            }
            if (!is_caller_gate_enabled(rel_caller)) {
                return orig_ret;
            }
            if (type == 1) {
                uint32_t base_lo = *(const uint32_t *)(inner + 0x18);
                uint32_t base_hi = *(const uint32_t *)(inner + 0x1c);
                uint64_t dst = ((uint64_t)(base_hi & 0xfff) << 32) | base_lo;
                uint32_t size = *(const uint32_t *)(inner + 0x28);
                uint64_t seq = *(const uint64_t *)(inner + 0x40);
                uint64_t label_addr = (uint64_t)(uintptr_t)(inner + 0x48);

                if (size == 0 || size > 65536) {
                    static int s_logged_bad_size = 0;
                    if (!s_logged_bad_size) {
                        s_logged_bad_size = 1;
                        printf("Spider-Man readback: rejected invalid size %u (dst=0x%llx, "
                               "label=0x%llx)\n",
                               size, (unsigned long long)dst, (unsigned long long)label_addr);
                        fflush(stdout);
                    }
                } else {
                    orbisgpu_register_label_readback(label_addr, seq, dst, (uint64_t)size);
                    log_readback_registered_once(rel_caller, type, dst, (uint64_t)size);
                }
            } else if (type >= 2 && type <= 4) {
                uint64_t dst = *(const uint64_t *)(inner + 0x10);
                uint64_t seq = *(const uint64_t *)(inner + 0x38);
                uint64_t label_addr = (uint64_t)(uintptr_t)(inner + 0x40);
                const uint32_t *t_sharp = (const uint32_t *)(inner + 0x18);
                uint64_t size =
                    orbisgpu_register_texture_label_readback(label_addr, seq, dst, t_sharp);
                log_readback_registered_once(rel_caller, type, dst, size);
            }
        }
        return orig_ret;
    }
    printf("LABEL_GATED_READBACKS: return-address stack underflow\n");
    fflush(stdout);
    abort();
}

static void spiderman_install_label_gated_readback(Module *main)
{
    /* 0x12aa7e0 SubmitReadback core full signature with mask (30 bytes, unique match in 1.00 eboot) */
    static const unsigned char
        sig_submit[30] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
                          0x41, 0x54, 0x53, 0x48, 0x81, 0xec, 0xd8, 0x00, 0x00, 0x00,
                          0x4c, 0x8b, 0x3d, 0x00, 0x00, 0x00, 0x00, /* rip-relative disp */
                          0x49, 0x89, 0xfc};
    static const unsigned char mask_submit[30] = {
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff};

    unsigned char *p_submit =
        exec_find_unique_masked(main, sig_submit, mask_submit, sizeof(sig_submit),
                                "Spider-Man: SubmitReadback core (0x12aa7e0)");
    if (!p_submit)
        return;

    uint8_t *tramp_buf = host_alloc_exec(512);
    if (!tramp_buf) {
        printf("Label-gated readbacks: failed to allocate trampoline memory\n");
        return;
    }

    uint8_t *t_sub_entry = tramp_buf;
    uint8_t *t_sub_exit = tramp_buf + 160;

    const uint64_t fn_sub_entry = (uint64_t)(uintptr_t)spiderman_prod_on_submit_entry;
    const uint64_t fn_sub_exit = (uint64_t)(uintptr_t)spiderman_prod_on_submit_exit;

    const uint64_t addr_sub_exit = (uint64_t)(uintptr_t)t_sub_exit;
    const uint64_t addr_sub_cont = (uint64_t)(uintptr_t)(p_submit + 13);

    /* 1. Build t_sub_entry */
    size_t k = 0;
    t_sub_entry[k++] = 0x9c; /* pushfq */
    t_sub_entry[k++] = 0x50; /* push rax */
    t_sub_entry[k++] = 0x51; /* push rcx */
    t_sub_entry[k++] = 0x52; /* push rdx */
    t_sub_entry[k++] = 0x56; /* push rsi */
    t_sub_entry[k++] = 0x57; /* push rdi */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x50; /* push r8 */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x51; /* push r9 */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x52; /* push r10 */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x53; /* push r11 */

    /* Setup arguments: rcx=[rsp+0x50], rdx=[rsp+0x20], r8=[rsp+0x28], r9=[rsp+0x30] */
    t_sub_entry[k++] = 0x48;
    t_sub_entry[k++] = 0x8b;
    t_sub_entry[k++] = 0x4c;
    t_sub_entry[k++] = 0x24;
    t_sub_entry[k++] = 0x50;
    t_sub_entry[k++] = 0x48;
    t_sub_entry[k++] = 0x8b;
    t_sub_entry[k++] = 0x54;
    t_sub_entry[k++] = 0x24;
    t_sub_entry[k++] = 0x20;
    t_sub_entry[k++] = 0x4c;
    t_sub_entry[k++] = 0x8b;
    t_sub_entry[k++] = 0x44;
    t_sub_entry[k++] = 0x24;
    t_sub_entry[k++] = 0x28;
    t_sub_entry[k++] = 0x4c;
    t_sub_entry[k++] = 0x8b;
    t_sub_entry[k++] = 0x4c;
    t_sub_entry[k++] = 0x24;
    t_sub_entry[k++] = 0x30;

    /* Align stack and call */
    t_sub_entry[k++] = 0x48;
    t_sub_entry[k++] = 0x83;
    t_sub_entry[k++] = 0xec;
    t_sub_entry[k++] = 0x28;
    t_sub_entry[k++] = 0x48;
    t_sub_entry[k++] = 0xb8;
    memcpy(t_sub_entry + k, &fn_sub_entry, 8);
    k += 8;
    t_sub_entry[k++] = 0xff;
    t_sub_entry[k++] = 0xd0; /* call rax */
    t_sub_entry[k++] = 0x48;
    t_sub_entry[k++] = 0x83;
    t_sub_entry[k++] = 0xc4;
    t_sub_entry[k++] = 0x28;

    /* Replace return address at [rsp+0x50] with t_sub_exit */
    t_sub_entry[k++] = 0x48;
    t_sub_entry[k++] = 0xb8;
    memcpy(t_sub_entry + k, &addr_sub_exit, 8);
    k += 8;
    t_sub_entry[k++] = 0x48;
    t_sub_entry[k++] = 0x89;
    t_sub_entry[k++] = 0x44;
    t_sub_entry[k++] = 0x24;
    t_sub_entry[k++] = 0x50;

    /* Restore registers */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x5b; /* pop r11 */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x5a; /* pop r10 */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x59; /* pop r9 */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x58; /* pop r8 */
    t_sub_entry[k++] = 0x5f; /* pop rdi */
    t_sub_entry[k++] = 0x5e; /* pop rsi */
    t_sub_entry[k++] = 0x5a; /* pop rdx */
    t_sub_entry[k++] = 0x59; /* pop rcx */
    t_sub_entry[k++] = 0x58; /* pop rax */
    t_sub_entry[k++] = 0x9d; /* popfq */

    /* Replaced instructions of 0x12aa7e0 (13 bytes) */
    t_sub_entry[k++] = 0x55; /* push rbp */
    t_sub_entry[k++] = 0x48;
    t_sub_entry[k++] = 0x89;
    t_sub_entry[k++] = 0xe5; /* mov rbp, rsp */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x57; /* push r15 */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x56; /* push r14 */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x55; /* push r13 */
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0x54; /* push r12 */
    t_sub_entry[k++] = 0x53; /* push rbx */

    /* Jump to p_submit + 13 */
    t_sub_entry[k++] = 0x49;
    t_sub_entry[k++] = 0xbb;
    memcpy(t_sub_entry + k, &addr_sub_cont, 8);
    k += 8;
    t_sub_entry[k++] = 0x41;
    t_sub_entry[k++] = 0xff;
    t_sub_entry[k++] = 0xe3; /* jmp r11 */

    /* 2. Build t_sub_exit
     * At entry from ret: rsp mod 16 == 0.
     * sub rsp, 8: rsp mod 16 == 8 (slot for orig_ret).
     * 10 pushes (80 bytes): rsp mod 16 == 8. Slot is at [rsp + 80] = [rsp + 0x50].
     * sub rsp, 0x28: rsp mod 16 == 0 (32-byte shadow store + 8 bytes padding). rsp mod 16 at call is 0.
     * call fn_sub_exit
     * add rsp, 0x28: rsp mod 16 == 8 (rsp restored to pushed frame).
     * mov [rsp + 0x50], rax: store orig_ret into slot.
     */
    k = 0;
    t_sub_exit[k++] = 0x48;
    t_sub_exit[k++] = 0x83;
    t_sub_exit[k++] = 0xec;
    t_sub_exit[k++] = 0x08; /* sub rsp, 8 */
    t_sub_exit[k++] = 0x9c;
    t_sub_exit[k++] = 0x50;
    t_sub_exit[k++] = 0x51;
    t_sub_exit[k++] = 0x52;
    t_sub_exit[k++] = 0x56;
    t_sub_exit[k++] = 0x57;
    t_sub_exit[k++] = 0x41;
    t_sub_exit[k++] = 0x50;
    t_sub_exit[k++] = 0x41;
    t_sub_exit[k++] = 0x51;
    t_sub_exit[k++] = 0x41;
    t_sub_exit[k++] = 0x52;
    t_sub_exit[k++] = 0x41;
    t_sub_exit[k++] = 0x53;

    t_sub_exit[k++] = 0x48;
    t_sub_exit[k++] = 0x83;
    t_sub_exit[k++] = 0xec;
    t_sub_exit[k++] = 0x28; /* sub rsp, 0x28: rsp mod 16 == 0 at call */
    t_sub_exit[k++] = 0x48;
    t_sub_exit[k++] = 0xb8;
    memcpy(t_sub_exit + k, &fn_sub_exit, 8);
    k += 8;
    t_sub_exit[k++] = 0xff;
    t_sub_exit[k++] = 0xd0; /* call rax */
    t_sub_exit[k++] = 0x48;
    t_sub_exit[k++] = 0x83;
    t_sub_exit[k++] = 0xc4;
    t_sub_exit[k++] = 0x28; /* add rsp, 0x28: restored to pushed frame */

    t_sub_exit[k++] = 0x48;
    t_sub_exit[k++] = 0x89;
    t_sub_exit[k++] = 0x44;
    t_sub_exit[k++] = 0x24;
    t_sub_exit[k++] = 0x50; /* mov [rsp + 0x50], rax */

    t_sub_exit[k++] = 0x41;
    t_sub_exit[k++] = 0x5b;
    t_sub_exit[k++] = 0x41;
    t_sub_exit[k++] = 0x5a;
    t_sub_exit[k++] = 0x41;
    t_sub_exit[k++] = 0x59;
    t_sub_exit[k++] = 0x41;
    t_sub_exit[k++] = 0x58;
    t_sub_exit[k++] = 0x5f;
    t_sub_exit[k++] = 0x5e;
    t_sub_exit[k++] = 0x5a;
    t_sub_exit[k++] = 0x59;
    t_sub_exit[k++] = 0x58;
    t_sub_exit[k++] = 0x9d;
    t_sub_exit[k++] = 0xc3;

    /* Install 13-byte jump at p_submit */
    uint8_t jmp_submit[13];
    const uint64_t target_sub = (uint64_t)(uintptr_t)t_sub_entry;
    jmp_submit[0] = 0x49;
    jmp_submit[1] = 0xbb;
    memcpy(jmp_submit + 2, &target_sub, 8);
    jmp_submit[10] = 0x41;
    jmp_submit[11] = 0xff;
    jmp_submit[12] = 0xe3;
#ifdef _WIN32
    DWORD old_prot;
    VirtualProtect(p_submit, 13, PAGE_EXECUTE_READWRITE, &old_prot);
#endif
    memcpy(p_submit, jmp_submit, 13);

    printf("Label-gated readbacks: SubmitReadback core hook installed at eboot.bin+0x%llx\n",
           (unsigned long long)(p_submit - main->base));
    fflush(stdout);
}

static void spiderman_apply(Module *main, const char *title_id)
{
    (void)title_id;
    s_eboot_base = (uintptr_t)main->base;
    spiderman_skip_grid_wait(main);
    spiderman_fix_job_sync_deadlock(main);

    const char *env_prod = getenv("ORBIS_LABEL_GATED_READBACKS");
    int prod_enabled = env_prod && env_prod[0] == '1';
    const char *env_trace = getenv("ORBIS_SPIDERMAN_READBACK_TRACE");
    int trace_enabled = env_trace && env_trace[0] == '1';
    const char *env_exposure = getenv("ORBIS_SPIDERMAN_EXPOSURE_TRACE");
    int exposure_enabled = env_exposure && env_exposure[0] == '1';

    s_exposure_trace_enabled = exposure_enabled;

    if (prod_enabled && trace_enabled) {
        printf("Warning: ORBIS_LABEL_GATED_READBACKS and ORBIS_SPIDERMAN_READBACK_TRACE both "
               "enabled; disabling trace, keeping production label-gated readbacks\n");
        trace_enabled = 0;
    }

    if (prod_enabled) {
        spiderman_init_gate_only();
        spiderman_init_shadow();
        spiderman_install_label_gated_readback(main);
    } else if (trace_enabled) {
        spiderman_install_readback_trace(main);
    }

    if (exposure_enabled && !trace_enabled) {
        spiderman_install_exposure_trace(main);
    }
    spiderman_install_write_signals((uint8_t *)main->base);
}

const GamePatchModule spiderman_patch_module = {
    "CUSA02299 CUSA11995 CUSA11993 CUSA09708",
    "Marvel's Spider-Man",
    spiderman_apply,
    NULL,
};
