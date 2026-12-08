// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Marvel's Spider-Man (US CUSA02299): CPU write signals (runtime/cpu_signals.h). The places where
 * the game writes data the GPU reads, so those writes are marked without a write fault:
 *
 *  - vertex converter eboot+0x134fb40: r8d float vertices from rsi packed to 16 bytes each at rdi
 *    (vmovntdq); its 4-vertex tail eboot+0x135b400 (rdi, edx <= 4);
 *    the converter worker's own loop at eboot+0x135dda4 (r14d vertices to [rbp-0x738]);
 *    the vertex format dispatcher eboot+0x135dc60 (rdi, edx vertices; it calls the tail and
 *    tail-jumps to the converter), wrapped: marked at entry and again at return;
 *  - per-instance records eboot+0x1371690: 256-byte matrices streamed to a per-frame ring
 *    allocation, hooked at 0x137180a after the destination add (rcx = destination,
 *    [rbx+0x5d18] = bytes);
 *  - the record decoder eboot+0x138c100 (0x1000 records of 16 bytes at rdi), wrapped: its stores
 *    accounted for most of the slow write-fault time on the job threads;
 *  - the 16-bit index writer eboot+0x134a740 (web strands and other CPU-built meshes): allocates
 *    r12 * 2 bytes itself ([rbp-0x88]) and stores 3 indices per triangle (0x134aab6, 0x134aac0,
 *    0x134aacb) into the same blocks as the vertex stream; hooked at its loop setup 0x134aa96 and
 *    fed to the same shishi-odoshi (every converter/dispatcher path writes 16 B/vertex).
 * Left out (very high call volume with few marks needed): the list append (eboot+0x11e321d) and
 * twin object record hooks (0x11e8ced, 0x11e7ea1).
 * The vertex stream hooks (converter, tail, worker loop, dispatcher) feed a shishi-odoshi tipped at
 * every submit: their output lives in 13 MiB blocks where upload bindings re-protect the buffer
 * mid-write under per-call marks.
 * The per-frame ring (*(eboot+0x4f45e80): base +0x5d08, capacity +0x5d10, offset +0x5d14, last size
 * +0x5d18) is pinned and marked at submits with ORBIS_CPU_RING=1. */
#include "games/spiderman/spiderman_write_signals.h"

#include "runtime/cpu_signals.h"
#include "runtime/umm/umm_hooks.h"

/* mov rcx, rdi */
#define RCX_RDI 0x48, 0x89, 0xf9

static const uint8_t k_converter[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
                                      0x41, 0x54, 0x53, 0x48, 0x81, 0xec, 0x28, 0x08, 0x00, 0x00};
static const uint8_t k_converter_args[] = {RCX_RDI, 0x44, 0x89, 0xc2}; /* edx = r8d */

static const uint8_t k_instances[] = {0xc5, 0xf9, 0x7f, 0x45, 0xa0, /* vmovdqa [rbp-0x60], xmm0 */
                                      0xeb, 0x2e,                   /* jmp 0x137183f */
                                      0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x2e, 0x0f, 0x1f, 0x84,
                                      0x00, 0x00, 0x00, 0x00, 0x00}; /* padding to 0x1371820 */
static const uint8_t k_instances_args[] = {0x8b, 0x93, 0x18, 0x5d, 0x00, 0x00}; /* edx = [rbx+0x5d18] */

static const uint8_t k_tail[] = {0xc5, 0xf8, 0x59, 0x0e, 0xc5, 0xf8, 0x59, 0x56, 0x30,
                                 0xc5, 0xf8, 0x59, 0x5e, 0x60, 0xc5, 0xf8, 0x59, 0x86};
static const uint8_t k_rcx_rdi[] = {RCX_RDI};

static const uint8_t k_worker[] = {0x48, 0x8b, 0x8d, 0xc8, 0xf8, 0xff, 0xff,       /* mov rcx, [rbp-0x738] */
                                   0xc5, 0xf8, 0x28, 0xa5, 0xb0, 0xf8, 0xff, 0xff, /* vmovaps xmm4, [rbp-0x750] */
                                   0x49, 0x89, 0xc2};                              /* mov r10, rax */
static const uint8_t k_worker_args[] = {0x48, 0x8b, 0x8d, 0xc8, 0xf8, 0xff, 0xff, 0x44, 0x89, 0xf2};

static const uint8_t k_decoder[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
                                    0x41, 0x54, 0x53, 0x48, 0x83, 0xe4, 0xe0};
static const uint8_t k_decoder_args[] = {RCX_RDI, 0xba, 0x00, 0x10, 0x00, 0x00}; /* edx = 0x1000 */

static const uint8_t k_dispatcher[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
                                       0x41, 0x54, 0x53, 0x48, 0x81, 0xec, 0x48, 0x07, 0x00, 0x00};

/* 16-bit index writer eboot+0x134a740, at its store loop setup 0x134aa96 (falls through from the
 * r12d >= 3 check; nothing branches into 0x134aa96..0x134aab0). The 13-byte nop up to the loop
 * head is overwritten too; resumes at the loop head 0x134aab0. */
static const uint8_t k_indices[] = {0x48, 0x8b, 0x95, 0x78, 0xff, 0xff, 0xff, /* mov rdx, [rbp-0x88] */
                                    0x49, 0x83, 0xc4, 0xfe,                   /* add r12, -2 */
                                    0x31, 0xc0,                               /* xor eax, eax */
                                    0x66, 0x66, 0x66, 0x66, 0x2e, 0x0f, 0x1f, 0x84,
                                    0x00, 0x00, 0x00, 0x00, 0x00};            /* nop to 0x134aab0 */
static const uint8_t k_indices_args[] = {0x48, 0x8b, 0x8d, 0x78, 0xff, 0xff, 0xff, /* rcx = [rbp-0x88] */
                                         0x44, 0x89, 0xe2};                        /* edx = r12d */

#define BYTES(a) a, sizeof(a)

static const CpuWriteHook k_hooks[] = {
    {"vertex converter", 0, 0x134fb40, BYTES(k_converter), 20, 0, 0, BYTES(k_converter_args), 16, 0, 0, CPU_TIP_AT_SUBMIT},
    {"instance records", 0, 0x137180a, BYTES(k_instances), 5, 22, 0x137183f, BYTES(k_instances_args), 1, 0, 0, 0},
    {"vertex tail", 0, 0x135b400, BYTES(k_tail), 14, 0, 0, BYTES(k_rcx_rdi), 16, 0, 4, CPU_TIP_AT_SUBMIT},
    {"converter worker loop", 0, 0x135dda4, BYTES(k_worker), 15, 0, 0, BYTES(k_worker_args), 16, 0, 0, CPU_TIP_AT_SUBMIT},
    {"record decoder", 1, 0x138c100, BYTES(k_decoder), 13, 0, 0, BYTES(k_decoder_args), 16, 0, 0, CPU_OVERWRITE_ALL},
    {"vertex format dispatcher", 1, 0x135dc60, BYTES(k_dispatcher), 13, 0, 0, BYTES(k_rcx_rdi), 16, 0, 0, CPU_TIP_AT_SUBMIT},
    {"index writer", 0, 0x134aa96, BYTES(k_indices), 13, 26, 0x134aab0, BYTES(k_indices_args), 2, 0, 0, CPU_TIP_AT_SUBMIT},
};

void spiderman_install_write_signals(uint8_t *eboot_base)
{
    /* config\hooks\CUSA02299.hooks, when present, holds these same hooks and the ring: it wins. */
    if (umm_hooks_file_loaded() || !cpu_signals_enabled()) {
        return;
    }
    cpu_signals_install(eboot_base, k_hooks, sizeof(k_hooks) / sizeof(k_hooks[0]));
    static CpuRingDesc ring = {0, 0x5d08, 0x5d10, 0x5d14, 0x5d18};
    ring.state_slot = (uint64_t)(uintptr_t)(eboot_base + 0x4f45e80);
    cpu_signals_register_ring(&ring);
}
