// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Helpers shared by the crash report, the fault statistics, the profiler and the freeze report:
 * naming addresses, naming threads, checking memory before reading it, and walking host stacks. */
#ifndef ORBIS_RUNTIME_DEBUG_UTIL_H
#define ORBIS_RUNTIME_DEBUG_UTIL_H
#include <stddef.h>
#include <stdint.h>
#ifdef _WIN32
#include <windows.h>
#endif

/* How debug_name_address writes an address: in a guest module (eboot.bin, libc.prx, ...), in a host
 * module (orbisport.exe, a DLL; not for every style), or neither. */
typedef enum {
    /* "<module>+0x<offset>", host "<dll>+0x<offset>", else "host 0x<address>" (crash report) */
    ADDRESS_CRASH,
    /* "guest:<module>+0x<offset>", host "<dll>+0x<offset>", else "0x<address>" (slow fault sites) */
    ADDRESS_SITE,
    /* "guest:<module>+0x<offset>", host "<dll>+0x<offset>", else "?+0x<address>" (profile, freeze) */
    ADDRESS_PROFILE,
    /* "guest:<module>+0x<offset>", else "0x<address>" (read fault sites) */
    ADDRESS_GUEST,
    /* "<module>+0x<offset>", else "0x<address>" (watched writes) */
    ADDRESS_GUEST_PLAIN,
} AddressStyle;

/* Writes `address` in `style` into out[size]. */
void debug_name_address(uint64_t address, AddressStyle style, char *out, size_t size);

/* 1 and the host module's file name (without its folder) and base when `address` lies in a module
 * of this process (orbisport.exe or a DLL); 0 otherwise (always 0 off Windows). */
int debug_host_module(uint64_t address, char *name, size_t size, uint64_t *base);

/* 1 when [p, p + size) is committed memory, neither no-access nor a guard page, inside one region. */
int debug_readable(const void *p, size_t size);

#ifdef _WIN32
/* The thread's description (SetThreadDescription) in UTF-8 into out[size]; "" when it has none or
 * it does not fit. */
void debug_thread_name(HANDLE thread, char *out, size_t size);

/* The calling thread's name (debug_thread_name into a 32-byte per-thread cache, else its id). */
void debug_current_thread_name(char *out, size_t size);

/* Return addresses of a thread's stack from context `c`, walked with the Win64 unwind tables (a
 * function without them is a leaf that returns through [rsp]), into out[0..depth). Stops at the
 * first zero return address or unreadable stack; the remaining entries are left as they are. Reads
 * only that stack and allocates nothing (safe while the thread is suspended). */
void debug_walk_stack(CONTEXT c, uint64_t *out, int depth);
#endif

#endif
