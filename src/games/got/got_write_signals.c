// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Ghost of Tsushima (CUSA13323 v2.24) CPU write signals: hooks on the game's hottest CPU writers
 * into GPU-visible buffers so OrbisPort marks pages written before the CPU touches them, avoiding
 * write-protect and stale-GPU-page read faults.
 *
 * Hook sites verified statically against ghidra-got (got-reloc.elf).
 */

#include "games/got/got_write_signals.h"
#include "runtime/cpu_signals.h"
#include "runtime/umm/umm_hooks.h"

#include <stddef.h>

/* eboot+0x00fddad0: builds render-parameter struct in param_2 (rsi, ~0x188 bytes). */
static const uint8_t k_render_params_expected[] = {
    0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56,
    0x41, 0x54, 0x53, 0x48, 0x83, 0xec, 0x20,
};
static const uint8_t k_args_rcx_rsi[] = {0x48, 0x89, 0xf1}; /* mov rcx, rsi */

/* eboot+0x00c396b4: bump-allocates a 0x40-byte frame-pool slot (rsi) before zeroing [rax]. */
static const uint8_t k_cull_slot_expected[] = {
    0x48, 0x8d, 0x46, 0x40,       /* lea rax, [rsi+0x40] */
    0x48, 0x39, 0xd0,             /* cmp rax, rdx */
    0xb8, 0x00, 0x00, 0x00, 0x00, /* mov eax, 0 */
    0x48, 0x0f, 0x46, 0xc6,       /* cmovbe rax, rsi */
};

/* eboot+0x00e1b197: writes 0x50-byte descriptor/table entry at rcx. */
static const uint8_t k_table_entry_expected[] = {
    0xc5, 0xf8, 0x11, 0x71, 0x20, /* vmovups [rcx+0x20], xmm6 */
    0xc5, 0xf8, 0x10, 0x75, 0xd0, /* vmovups xmm6, [rbp-0x30] */
    0xc5, 0xfc, 0x11, 0x29,       /* vmovups [rcx], ymm5 */
};

/* eboot+0x001b5478: writes fields on [0x18a97a0] (rcx = &DAT_018a97a0). */
static const uint8_t k_state_write_expected[] = {
    0x80, 0x38, 0x00,       /* cmp byte [rax], 0 */
    0x8a, 0x1a,             /* mov bl, [rdx] */
    0x4c, 0x8b, 0x31,       /* mov r14, [rcx] */
    0x41, 0x0f, 0x94, 0xc5, /* setz r13b */
    0x80, 0xe3, 0x01,       /* and bl, 1 */
};
static const uint8_t k_args_rcx_deref[] = {0x48, 0x8b, 0x09}; /* mov rcx, [rcx] */

static const CpuWriteHook k_hooks[] = {
    {
        "render_params_writer",
        1,
        0x00fddad0,
        k_render_params_expected,
        sizeof(k_render_params_expected),
        15,
        15,
        0x00fddadf,
        k_args_rcx_rsi,
        sizeof(k_args_rcx_rsi),
        0,
        0x190,
        0,
        0,
    },
    {
        "cull_frame_slot_0x40",
        0,
        0x00c396b4,
        k_cull_slot_expected,
        sizeof(k_cull_slot_expected),
        16,
        16,
        0x00c396c4,
        k_args_rcx_rsi,
        sizeof(k_args_rcx_rsi),
        0,
        0x40,
        0,
        CPU_OVERWRITE_ALL,
    },
    {
        "table_entry_0x50",
        0,
        0x00e1b197,
        k_table_entry_expected,
        sizeof(k_table_entry_expected),
        14,
        14,
        0x00e1b1a5,
        NULL,
        0,
        0,
        0x50,
        0,
        0,
    },
    {
        "global_state_0x40",
        0,
        0x001b5478,
        k_state_write_expected,
        sizeof(k_state_write_expected),
        15,
        15,
        0x001b5487,
        k_args_rcx_deref,
        sizeof(k_args_rcx_deref),
        0,
        0x40,
        0,
        0,
    },
};

void got_install_write_signals(uint8_t *eboot_base)
{
    /* config\hooks\CUSA13323.hooks, when present, holds these same hooks: it wins. */
    if (!eboot_base || umm_hooks_file_loaded() || !cpu_signals_enabled()) {
        return;
    }
    cpu_signals_install(eboot_base, k_hooks, sizeof(k_hooks) / sizeof(k_hooks[0]));
}
