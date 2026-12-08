// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Unified memory, physical layer (design doc: Foundation A).
 *
 * All guest memory is one pagefile-backed SEC_RESERVE section:
 *   [0, direct_max)                    direct (physical) memory, offset = PS4 physical address
 *   [direct_max, direct_max + ANON)    anonymous arena: flexible memory, mmap
 * Guest mappings are views of the section placed into placeholders at their PS4 addresses, so two
 * mappings of one physical page share storage (real aliasing) and an unmapped direct page keeps its
 * contents. One extra view of the whole section (the backing view) is always read/write and is
 * used by the emulator to read and write guest bytes without touching guest page protections.
 *
 * Every function except umm_phys_backing / umm_phys_sec_of / umm_phys_fault_retry must be called
 * with the memory lock held (libkernel/memory.c). */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Mapping granularity: the PS4 page. */
#define UMM_PAGE 0x4000ULL

/* Sets up the section, the backing view, the placeholder over [user_min, user_max) and the page
 * table. 0 on success. */
int umm_phys_init(uint64_t user_min, uint64_t user_max, uint64_t direct_max);
/* 1 once umm_phys_init succeeded. */
int umm_phys_ready(void);

/* Maps section [sec_off, sec_off + size) at guest va (the range must be unmapped); commits the
 * section pages. The view starts read/write/execute: the caller applies the guest protection. 0, or
 * -1. */
int umm_phys_map(uint64_t va, uint64_t size, uint64_t sec_off);
/* Unmaps whatever views cover [va, va + size); views cut by the range are re-mapped around it with
 * their page protections kept. Data in the section stays. */
void umm_phys_unmap(uint64_t va, uint64_t size);

/* Anonymous arena: a section range of `size` (16 KiB multiple) into *sec_off. 0, or -1. */
int umm_phys_anon_alloc(uint64_t size, uint64_t *sec_off);
/* Returns an arena range (zeroed first). */
void umm_phys_anon_free(uint64_t sec_off, uint64_t size);
/* Zeroes the committed pages of section [sec_off, sec_off + size). */
void umm_phys_zero(uint64_t sec_off, uint64_t size);

/* Lock-free: the backing-view pointer of guest [va, va + size), or NULL when the range is not
 * mapped as one physically contiguous run. */
uint8_t *umm_phys_backing(uint64_t va, uint64_t size);
/* Lock-free: the section offset of guest va into *sec_off. 1 when mapped. */
int umm_phys_sec_of(uint64_t va, uint64_t *sec_off);
/* Number of guest views currently mapping the 16 KiB section page holding sec_off. */
unsigned umm_phys_alias_count(uint64_t sec_off);
/* Every guest address mapping the same physical byte as `va` (va itself included), at most `max`,
 * into out. 0 when va is not mapped. Caller holds the memory lock (shared is enough). */
int umm_phys_aliases(uint64_t va, uint64_t *out, int max);
/* Lock-free: 1 while any section page is mapped more than once (alias work can be skipped
 * otherwise). */
int umm_phys_any_alias(void);

/* Exception handler: a fault at `addr` that hit a view being re-mapped (umm_phys_unmap of part of a
 * view). Waits for the re-map; 1 when the access should simply be retried. */
int umm_phys_fault_retry(uint64_t addr, int is_write);

/* Totals line (views, placeholders, committed, arena use, aliased pages). */
void umm_phys_report(void);

/* Windows view calls since the last take (counts, nanoseconds, the slowest single call). Caller
 * serializes with changes (the memory system's change lock). */
typedef struct {
    uint64_t maps, map_ns, map_max_ns, map_bytes;
    uint64_t unmaps, unmap_ns, unmap_max_ns;
    uint64_t placeholder_calls, placeholder_ns;
} UmmViewStats;
void umm_phys_take_view_stats(UmmViewStats *out);
/* Bytes of the guest-memory section committed (direct memory backing, flexible arena). */
uint64_t umm_phys_committed(void);

#ifdef __cplusplus
}
#endif
