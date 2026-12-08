// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* OrbisPort: registration of HLE functions and data.
 *
 * ORBIS_EXPORT("symbolName" or "NID#library", library, host_function, status [, "origin"])
 * ORBIS_EXPORT_DATA("symbolName" or "NID#library", library, host_variable, status [, "origin"])
 *   status: implemented | partial | stub
 *   origin: where the code comes from, for credit and for the tracker:
 *     "own"               written for OrbisPort
 *     "adapted:<source>"  rewritten here, closely following a reference's logic
 *     "ported:<source>"   a reference's code brought over (with changes)
 *   <source> names the reference project: spartanport, bbport or shadps4.
 *
 * ORBIS_ORIGIN("origin") once per file sets the default for its exports; a fifth argument
 * overrides it for one function. Both only record where the code comes from (credit, and the
 * list of implemented functions) and expand to nothing.
 *
 * Each use places one OrbisExport record in a dedicated linker section; the loader walks
 * the section at start to build its NID table, and the same markers in the source list every
 * implemented function with its status and origin. One line, two jobs, so that list cannot
 * drift from what the runtime actually exports.
 *
 * Guest code calls with the System V ABI (the PS4's), also on Windows: every exported
 * function must be declared ORBIS_ABI.
 */
#ifndef ORBIS_EXPORT_H
#define ORBIS_EXPORT_H

#include <stdint.h>

/* force_align_arg_pointer: guest code may call HLE with rsp off by 8 (Days Gone's module-load
 * thunk at eboot+0x5724831 calls with no stack adjustment); MSVC CRT code (printf) then faults
 * on movdqa to the stack. Realigning on entry costs one instruction per HLE call. */
#define ORBIS_ABI __attribute__((sysv_abi, force_align_arg_pointer))

typedef struct OrbisExport {
    const char *symbol;  /* "sceKernelUsleep" or "AbCdEfGhIjK#libSceFoo"; NULL = section marker */
    const char *library; /* "libkernel" */
    void *address;       /* host function (ORBIS_ABI) or host variable */
    const char *status;  /* "implemented", "partial", "stub" */
    uint64_t is_data;
} OrbisExport;

#if defined(_WIN32)
/* PE grouped sections: .orbexp$a < .orbexp$m < .orbexp$z, merged and sorted by the linker. */
#define ORBIS_EXPORT_SECTION ".orbexp$m"
#else
/* ELF: the linker provides __start_orbis_exports / __stop_orbis_exports. */
#define ORBIS_EXPORT_SECTION "orbis_exports"
#endif

#define ORBIS_CAT_(a, b) a##b
#define ORBIS_CAT(a, b)  ORBIS_CAT_(a, b)

#define ORBIS_EXPORT_ENTRY_(symbol, library, address, status, data)                                \
    __attribute__((used, section(ORBIS_EXPORT_SECTION),                                            \
                   aligned(8))) static const OrbisExport ORBIS_CAT(orbis_export_, __LINE__) = {    \
        symbol, #library, (void *)(address), #status, data};

#define ORBIS_EXPORT(symbol, library, function, status, ...)                                       \
    ORBIS_EXPORT_ENTRY_(symbol, library, function, status, 0)
#define ORBIS_EXPORT_DATA(symbol, library, variable, status, ...)                                  \
    ORBIS_EXPORT_ENTRY_(symbol, library, variable, status, 1)
#define ORBIS_ORIGIN(origin)

/* Loader side (runtime/exports.c). */
const OrbisExport *orbis_exports_begin(void);
const OrbisExport *orbis_exports_end(void);

#endif
