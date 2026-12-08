// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Unified memory fault census (ORBIS_UMM_CENSUS=1, diagnostic, no behaviour change).
 *
 * Every fault the GPU tracking resolves is counted by guest instruction (read or write): count,
 * time in the handler, threads, and where the data lies - the owner of its mapping by the game's
 * own PS4 protection bits (CPU-only, GPU-only, shared), its memory type, and whether it is inside
 * a GPU binding of 128 MiB or more (a whole pool bound at once). A read that waited is also handed
 * to the GPU side's readback census (producer_trace.h ReadbackCensus: which shader wrote the data,
 * which shaders read it later); a read that waited 8 ms or more is printed at once
 * ("UMM readback wait"), so stutters can be matched to it. Every 5 s the top sites; at the end the
 * full tables. Use: find the writers to hook (config\hooks) and what kind of sharing each fault is. */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 when ORBIS_UMM_CENSUS=1 (read once). */
int umm_census_enabled(void);

/* A fault the GPU tracking resolved: guest instruction, data address, write or read, time spent. */
void umm_census_note_fault(uint64_t rip, uint64_t addr, int is_write, uint64_t ns);

/* Prints the census tables (fault sites, then the readback attribution). */
void umm_census_report(const char *why);

#ifdef __cplusplus
}
#endif
