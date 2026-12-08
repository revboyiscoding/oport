// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Memory map log (ORBIS_MEMMAP_LOG=1, or 2 for the per-call TSV as well): the guest's memory calls
 * and the live mappings they leave, with the CPU faults and GPU uses each mapping saw, written to
 * logs\<title>\ (see memmap_log.c). */
#ifndef ORBIS_MEMMAP_LOG_H
#define ORBIS_MEMMAP_LOG_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ORBIS_MEMMAP_LOG's level (0 off, 1 mappings, 2 also every call), read once. */
int memmap_log_is_enabled(void);
/* Starts the log (tables, folder, files, worker thread); also done by the first logged call. */
void memmap_log_init(void);

/* Entering a guarded memory call: the outermost one on a thread records its guest caller. Returns
 * the nesting before this call. */
int memmap_enter(uint64_t caller_pc);
/* Leaving a guarded memory call (the outermost one forgets the guest caller). */
void memmap_leave(void);
/* The guest code that made this thread's outermost guarded memory call, or 0. */
uint64_t memmap_guest_caller(void);
/* Nesting of guarded memory calls on this thread. */
int memmap_depth(void);

/* Part A: one memory-management call (the function's name and arguments, its result and output
 * address, the calling code); a successful map, unmap or protection change also updates Part B. */
void memmap_log_call(const char *function, uint64_t addr, uint64_t length, uint32_t mem_type,
                     uint32_t prot, uint32_t flags, int32_t result, uint64_t out_addr,
                     uint64_t caller_pc);

/* Part B: a CPU page fault in a mapping (is_write: 1 write, 0 read); it is no longer GPU-owned. */
void memmap_note_cpu_fault(uint64_t fault_addr, int is_write);

/* Part B: the GPU uses [addr, addr + length) as a buffer, a texture, a render target or a label. */
void memmap_note_gpu_buffer(uint64_t addr, uint64_t length);
void memmap_note_gpu_texture(uint64_t addr, uint64_t length);
void memmap_note_gpu_rt(uint64_t addr, uint64_t length);
void memmap_note_gpu_label(uint64_t addr, uint64_t length);

/* orbisport (2026-11-15): the live mapping containing addr (only while ORBIS_MEMMAP_LOG is on):
 * its start, length, memory type and allocation caller (eboot offset, or the absolute pc when
 * *nonmain is set). Returns 0 when unknown. Used by the memory watcher (memwatch.c). */
int memmap_lookup_mapping(uint64_t addr, uint64_t *map_addr, uint64_t *map_len, uint32_t *mem_type,
                          uint64_t *caller, uint32_t *nonmain);

/* Flushes the Part A file (also every second and at exit). */
void memmap_log_flush(void);
/* Writes the Part B usage and signature files now (also periodically and at exit). */
void memmap_usage_dump(void);
/* Set by a fatal fault: a dump then skips the mapping lock when it is busy. */
void memmap_set_in_handler(int in_handler);

#ifdef __cplusplus
}
#endif

#endif /* ORBIS_MEMMAP_LOG_H */
