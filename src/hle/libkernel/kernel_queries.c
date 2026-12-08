// SPDX-FileCopyrightText: HayatoG (iss_pc / ps4_core)
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Kernel queries and small services games ask for at startup, as iss_pc implements them
 * (HayatoG/iss_pc port/src/runtime_tlg.c, inFAMOUS Second Son; https://github.com/HayatoG/iss_pc).
 * Before these, inFamous got stub answers: 0 with its output left uninitialized. */
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include "kthread.h"
#include "common/orbis_export.h"

ORBIS_ORIGIN("ported:iss_pc")

/* Base PS4, not a PS4 Pro: the game keeps its base-console output path and memory layout. */
static ORBIS_ABI int32_t is_neo_mode(void)
{
    return 0;
}
ORBIS_EXPORT("sceKernelIsNeoMode", libkernel, is_neo_mode, implemented)

/* Partially resident texture apertures: none (index 0-2 valid, empty). */
static ORBIS_ABI int32_t prt_aperture(int32_t index, void **address, uint64_t *size)
{
    if (index < 0 || index > 2 || !address || !size)
        return sce_error(K_EINVAL);
    *address = NULL;
    *size = 0;
    return 0;
}
ORBIS_EXPORT("sceKernelGetPrtAperture", libkernel, prt_aperture, implemented)

/* ---- time zone: local time and its offset from UTC in seconds ---- */

/* The local time of `t` and its offset from UTC in seconds (Windows has no tm_gmtoff: the offset
 * is _mkgmtime of the local time minus t). 0 when the time cannot be converted. */
static int local_time(time_t t, struct tm *out, int64_t *offset)
{
#ifdef _WIN32
    if (localtime_s(out, &t))
        return 0;
    struct tm copy = *out;
    *offset = (int64_t)_mkgmtime(&copy) - (int64_t)t;
#else
    if (!localtime_r(&t, out))
        return 0;
    *offset = out->tm_gmtoff;
#endif
    return 1;
}

/* SceKernelTimesec: a UTC time, the zone's offset west and the daylight-saving offset (s). */
typedef struct {
    int64_t t;
    uint32_t west_sec, dst_sec;
} Timesec;

/* SceKernelTimezone: minutes west of UTC, and whether daylight saving is in effect. */
typedef struct {
    int32_t minutes_west, dst_time;
} Timezone;

/* sceKernelConvertUtcToLocaltime: the local time of `utc`, with the zone and daylight-saving
 * offsets (each output optional). */
static ORBIS_ABI int32_t utc_to_local(int64_t utc, int64_t *local, Timesec *ts, uint64_t *dst)
{
    struct tm tm;
    int64_t offset;
    if (!local_time((time_t)utc, &tm, &offset))
        return sce_error(K_EINVAL);
    const int64_t dst_sec = tm.tm_isdst > 0 ? 3600 : 0;
    if (local)
        *local = utc + offset;
    if (ts) {
        ts->t = utc;
        ts->west_sec = (uint32_t)(offset - dst_sec);
        ts->dst_sec = (uint32_t)dst_sec;
    }
    if (dst)
        *dst = (uint64_t)dst_sec;
    return 0;
}
ORBIS_EXPORT("sceKernelConvertUtcToLocaltime", libkernel, utc_to_local, implemented)

/* sceKernelConvertLocaltimeToUtc: the UTC time of `local`, with the zone and daylight saving
 * (each output optional; the second argument is unused). */
static ORBIS_ABI int32_t local_to_utc(int64_t local, int64_t unused, int64_t *utc, Timezone *tz,
                                      int32_t *dst)
{
    (void)unused;
    struct tm tm;
    int64_t offset;
    if (!local_time((time_t)local, &tm, &offset))
        return sce_error(K_EINVAL);
    if (utc)
        *utc = local - offset;
    if (tz) {
        tz->minutes_west = (int32_t)(-offset / 60);
        tz->dst_time = tm.tm_isdst > 0;
    }
    if (dst)
        *dst = tm.tm_isdst > 0 ? 3600 : 0;
    return 0;
}
ORBIS_EXPORT("sceKernelConvertLocaltimeToUtc", libkernel, local_to_utc, implemented)

/* ---- libc internal heap tracing: report no tracing, with valid (empty) tables ---- */

/* The heap trace info libc's internal heap asks for. */
typedef struct {
    uint64_t size;
    uint32_t flag, get_segment_info;
    uint64_t *mspace_id_mask, *mstate_table;
} HeapTraceInfo;

/* sceLibcHeapGetTraceInfo: no segment info, an empty mask and state table. */
static ORBIS_ABI int32_t libc_heap_trace_info(HeapTraceInfo *info)
{
    static uint64_t mask, table[64];
    if (!info)
        return -1;
    info->get_segment_info = 0;
    info->mspace_id_mask = &mask;
    info->mstate_table = table;
    return 0;
}
ORBIS_EXPORT("sceLibcHeapGetTraceInfo", libSceLibcInternalExt, libc_heap_trace_info, implemented)

/* ---- Process queries and arguments ---- */

/* The process arguments: the eboot's path only. */
static const char *default_argv[] = {"/app0/eboot.bin", NULL};

/* getargc: one argument. */
static ORBIS_ABI int32_t sys_getargc(void)
{
    return 1;
}

/* getargv: default_argv. */
static ORBIS_ABI const char **sys_getargv(void)
{
    return default_argv;
}
ORBIS_EXPORT("getargc", libkernel, sys_getargc, implemented)
ORBIS_EXPORT("getargv", libkernel, sys_getargv, implemented)

/* Cpumode: 5 indicates 7-core CPU mode (standard for modern PS4 titles). */
static ORBIS_ABI int32_t get_cpumode(void)
{
    return 5;
}
ORBIS_EXPORT("sceKernelGetCpumode", libkernel, get_cpumode, implemented)

/* Prospero: 0 = running on PS4 / Orbis, not PS5 / Prospero. */
static ORBIS_ABI int32_t is_prospero(void)
{
    return 0;
}
ORBIS_EXPORT("sceKernelIsProspero", libkernel, is_prospero, implemented)
