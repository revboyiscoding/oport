// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#ifndef ORBIS_MEMWATCH_H
#define ORBIS_MEMWATCH_H

/* Memory watcher (ORBIS_MEMWATCH=1, observe only).
 *
 * Tracks per-64 KiB block sharing between CPU and GPU: CPU write/read faults (with the first writing
 * instruction), GPU reads and writes, and CPU<->GPU copy bytes. A report classifies each block
 * (GPU-only, upload, shared, readback, CPU-only, copied-but-unused) and writes to ORBIS_MEMWATCH_FILE
 * (TSV) plus a summary in the log every ORBIS_MEMWATCH_S seconds (default 30) and at exit.
 *
 * Limits: CPU writes are seen only on pages the GPU layer protects (pages the GPU uses); CPU reads
 * only on read-protected pages (precise readbacks). Counts are events, not bytes, except copies. */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Upload (CPU -> GPU copy) paths. */
enum {
    /* buffer cache upload (ObtainBuffer, DMA sync windows) */
    MEMWATCH_UP_BUFFER = 0,
    /* small read-only binding copied into the stream buffer */
    MEMWATCH_UP_STREAM = 1,
    /* constant ring copy on the command thread */
    MEMWATCH_UP_RING = 2,
    /* texture upload */
    MEMWATCH_UP_IMAGE = 3,
};

/* 1 when ORBIS_MEMWATCH=1 and the table could be allocated (decided once, on first call). */
int memwatch_enabled(void);

/* CPU fault on a protected page; rip = faulting instruction. */
void memwatch_cpu_fault(uint64_t addr, int is_write, uint64_t rip);
/* A GPU binding / texture / render target reads or writes [addr, addr + size). */
void memwatch_gpu_access(uint64_t addr, uint64_t size, int is_write);
/* Bytes copied from guest memory to the GPU (kind: MEMWATCH_UP_*). */
void memwatch_copy_to_gpu(uint64_t addr, uint64_t size, int kind);
/* Bytes copied from the GPU back into guest memory (readbacks, write-backs). */
void memwatch_copy_to_cpu(uint64_t addr, uint64_t size);
/* Write the report now (also periodic and at exit). */
void memwatch_report(void);

#ifdef __cplusplus
}
#endif

#endif /* ORBIS_MEMWATCH_H */
