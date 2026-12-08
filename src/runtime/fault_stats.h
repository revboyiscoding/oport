// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Opt-in fault diagnostics the exception handler (crash.c) feeds:
 *  - slow fault sites (ORBIS_FRAME_STATS=1): faults the GPU library took over 1 ms to resolve;
 *  - read fault sites (ORBIS_READ_FAULT_SITES=1);
 *  - watched writes (ORBIS_WATCH_WRITES=<addr>,<len>): who writes a range, from write faults;
 *  - write watch with single-step (ORBIS_WATCH_PROTECT=<addr>,<len>[,<stride>,<field>]);
 *  - ORBIS_FAULT_DUMP=<addr>,<bytes>: a range dumped once at a fatal fault.
 * The public reports (runtime_report_read_fault_sites, watch_writes_report) are in runtime.h. */
#ifndef ORBIS_RUNTIME_FAULT_STATS_H
#define ORBIS_RUNTIME_FAULT_STATS_H
#ifdef _WIN32
#include <stdint.h>
#include <windows.h>

/* Reads ORBIS_WATCH_WRITES and ORBIS_WATCH_PROTECT (the latter arms itself on a thread once the range
 * is committed). */
void fault_stats_init(void);

/* ORBIS_WATCH_PROTECT: the single step after a watched write (protects the page again and logs the
 * write), or a write fault on a watched page (opens it and single-steps the store). 1 when it was
 * one of these: execution continues. */
int fault_stats_watch_protect(EXCEPTION_POINTERS *info);

/* A CPU write fault at `fault_addr`, before the GPU library resolves it (ORBIS_WATCH_WRITES). */
void fault_stats_note_write_fault(EXCEPTION_POINTERS *info, uint64_t fault_addr);

/* A fault the GPU library resolved, which took `ticks` performance-counter ticks: slow fault sites
 * (printed every 5 s) and, for reads, read fault sites. */
void fault_stats_note_resolved(EXCEPTION_POINTERS *info, LONGLONG ticks);

/* ORBIS_FAULT_DUMP: once, the range to logs/fault_dump.bin (several threads may fault at once). */
void fault_stats_fault_dump(const CONTEXT *c);

/* A fatal fault: the watched-writes report, skipped when its lock is busy (the handler may have
 * interrupted the thread that holds it). */
void fault_stats_final_report(void);
#endif

#endif
