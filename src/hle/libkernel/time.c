// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* libkernel: clocks, the TSC, sleeps.
 *
 * PS4 code reads the timestamp counter with rdtsc itself and converts with
 * sceKernelGetTscFrequency, so the frequency must be the host CPU's real one: it is
 * measured against QueryPerformanceCounter at start (invariant TSC on any modern CPU).
 * timeapi.h is included for timeBeginPeriod: windows.h leaves it out under WIN32_LEAN_AND_MEAN
 * (set by the GPU library). */
#include <stdio.h>
#include <string.h>
#include <windows.h>
#include <timeapi.h>
#include <x86intrin.h>
#include "kthread.h"
#include "runtime/runtime.h"

ORBIS_ORIGIN("own")

/* 100 ns intervals from 1601-01-01 (FILETIME's zero) to 1970-01-01. */
#define FILETIME_UNIX_EPOCH 116444736000000000ull
/* Time over which the TSC frequency is measured. */
#define TSC_MEASURE_NS 50000000ull
/* CreateWaitableTimerExW: CREATE_WAITABLE_TIMER_HIGH_RESOLUTION. */
#define TIMER_HIGH_RESOLUTION 0x00000002

static LARGE_INTEGER qpc_frequency, qpc_start;
static uint64_t tsc_frequency;
/* Unix time at qpc_start, in 100 ns units. */
static uint64_t unix_start_100ns;
/* sceKernelGetProcessTimeCounter's zero. */
static uint64_t process_tsc_start;

uint64_t time_monotonic_ns(void)
{
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    uint64_t ticks = (uint64_t)(now.QuadPart - qpc_start.QuadPart);
    return ticks / (uint64_t)qpc_frequency.QuadPart * 1000000000ull +
           ticks % (uint64_t)qpc_frequency.QuadPart * 1000000000ull /
               (uint64_t)qpc_frequency.QuadPart;
}

/* TSC ticks per second: TSC ticks counted over ~50 ms of performance-counter time, rounded to MHz. */
static uint64_t measure_tsc_frequency(void)
{
    const uint64_t ns0 = time_monotonic_ns(), tsc0 = __rdtsc();
    while (time_monotonic_ns() - ns0 < TSC_MEASURE_NS) {
    }
    const uint64_t ns1 = time_monotonic_ns(), tsc1 = __rdtsc();
    const uint64_t frequency = (tsc1 - tsc0) * 1000000000ull / (ns1 - ns0);
    return (frequency + 500000) / 1000000 * 1000000;
}

void time_init(void)
{
    QueryPerformanceFrequency(&qpc_frequency);
    QueryPerformanceCounter(&qpc_start);
    FILETIME ft;
    GetSystemTimePreciseAsFileTime(&ft);
    uint64_t t = (uint64_t)ft.dwHighDateTime << 32 | ft.dwLowDateTime;
    unix_start_100ns = t - FILETIME_UNIX_EPOCH;
    timeBeginPeriod(1);
    process_tsc_start = __rdtsc();
    tsc_frequency = measure_tsc_frequency();
    printf("Time: TSC %.3f GHz\n", tsc_frequency / 1e9);
}

uint64_t time_tsc_frequency(void)
{
    return tsc_frequency;
}

/* sceKernelGetTscFrequency, and sceKernelGetProcessTimeCounterFrequency (the counter is the TSC). */
static ORBIS_ABI uint64_t get_tsc_frequency(void)
{
    return tsc_frequency;
}
ORBIS_EXPORT("sceKernelGetTscFrequency", libkernel, get_tsc_frequency, implemented)

/* The host TSC. */
static ORBIS_ABI uint64_t read_tsc(void)
{
    return __rdtsc();
}
ORBIS_EXPORT("sceKernelReadTsc", libkernel, read_tsc, implemented)

/* Process time in microseconds. */
static ORBIS_ABI uint64_t process_time(void)
{
    return time_monotonic_ns() / 1000;
}
ORBIS_EXPORT("sceKernelGetProcessTime", libkernel, process_time, implemented)

/* orbisport (2026-11-11, Ghost of Tsushima): the process time counter in TSC ticks since start, at
 * the TSC frequency (as shadPS4's time.cpp). Both were stubs returning 0. */
static ORBIS_ABI uint64_t process_time_counter(void)
{
    if (!process_tsc_start)
        process_tsc_start = __rdtsc();
    return __rdtsc() - process_tsc_start;
}
ORBIS_EXPORT("sceKernelGetProcessTimeCounter", libkernel, process_time_counter, implemented)
ORBIS_EXPORT("sceKernelGetProcessTimeCounterFrequency", libkernel, get_tsc_frequency, implemented)

/* ---- wall clock ---- */

/* Unix time now, in 100 ns units. */
static uint64_t unix_time_100ns(void)
{
    return unix_start_100ns + time_monotonic_ns() / 100ull;
}

/* The time of a FreeBSD clock: wall clock for REALTIME (0) and its PRECISE / FAST / SECOND variants
 * (9, 10, 13); monotonic for every other id (MONOTONIC 4, UPTIME 5 and their variants 7, 8, 11, 12,
 * VIRTUAL 1, PROF 2, THREAD_CPUTIME 14, PROCESS_CPUTIME 15, unknown ids). An errno, or 0. */
static int clock_get(int clock, GuestTimespec *ts)
{
    if (!ts)
        return K_EINVAL;
    if (clock == 0 || clock == 9 || clock == 10 || clock == 13) {
        const uint64_t t = unix_time_100ns();
        ts->sec = (int64_t)(t / 10000000ull);
        ts->nsec = (int64_t)(t % 10000000ull * 100);
        return 0;
    }
    const uint64_t ns = time_monotonic_ns();
    ts->sec = (int64_t)(ns / 1000000000ull);
    ts->nsec = (int64_t)(ns % 1000000000ull);
    return 0;
}

/* sceKernelClockGettime: clock_get with an sce error. */
static ORBIS_ABI int32_t sce_clock_gettime(int clock, GuestTimespec *ts)
{
    return sce_error(clock_get(clock, ts));
}
ORBIS_EXPORT("sceKernelClockGettime", libkernel, sce_clock_gettime, implemented)

/* clock_gettime: clock_get with errno and -1. */
static ORBIS_ABI int posix_clock_gettime(int clock, GuestTimespec *ts)
{
    int e = clock_get(clock, ts);
    if (e) {
        *kernel_errno() = e;
        return -1;
    }
    return 0;
}
ORBIS_EXPORT("clock_gettime", libScePosix, posix_clock_gettime, implemented)

/* The wall clock as a timeval. An errno, or 0. */
static int timeofday(GuestTimeval *tv)
{
    if (!tv)
        return K_EINVAL;
    uint64_t t = unix_time_100ns();
    tv->sec = (int64_t)(t / 10000000ull);
    tv->usec = (int64_t)(t % 10000000ull / 10);
    return 0;
}

/* gettimeofday: the wall clock (the time zone argument is ignored); -1 without `tv`. */
static ORBIS_ABI int posix_gettimeofday(GuestTimeval *tv, void *tz)
{
    (void)tz;
    return timeofday(tv) ? -1 : 0;
}
ORBIS_EXPORT("gettimeofday", libkernel, posix_gettimeofday, implemented)

/* sceKernelGettimeofday: the wall clock, with an sce error. */
static ORBIS_ABI int32_t sce_gettimeofday(GuestTimeval *tv)
{
    return sce_error(timeofday(tv));
}
ORBIS_EXPORT("sceKernelGettimeofday", libkernel, sce_gettimeofday, implemented)

/* sceKernelGettimezone: tz[0] minutes west of UTC, tz[1] 1 while daylight saving is in effect. */
static ORBIS_ABI int32_t sce_gettimezone(int32_t *tz)
{
    if (!tz)
        return sce_error(K_EINVAL);
    TIME_ZONE_INFORMATION info;
    DWORD r = GetTimeZoneInformation(&info);
    tz[0] = (int32_t)info.Bias;
    tz[1] = r == TIME_ZONE_ID_DAYLIGHT;
    return 0;
}
ORBIS_EXPORT("sceKernelGettimezone", libkernel, sce_gettimezone, implemented)

/* ---- sleeping ---- */

/* One sleep of `usec` microseconds on this thread's high-resolution waitable timer (relative due
 * time in 100 ns units); a yield for 0; Sleep in whole milliseconds when the timer fails. */
static void sleep_us_once(uint64_t usec)
{
    if (!usec) {
        SwitchToThread();
        return;
    }
    static _Thread_local HANDLE timer;
    if (!timer)
        timer = CreateWaitableTimerExW(NULL, NULL, TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    if (timer) {
        LARGE_INTEGER due;
        due.QuadPart = -(LONGLONG)(usec * 10);
        if (SetWaitableTimerEx(timer, &due, 0, NULL, NULL, NULL, 0)) {
            WaitForSingleObject(timer, INFINITE);
            return;
        }
    }
    Sleep((DWORD)((usec + 999) / 1000));
}

/* orbisport (2026-11-16): long sleeps in EXC_SLICE_MS slices, pending exception handlers run between
 * them (a raise at a sleeping thread waits for the slice; see thread.c, "exceptions"). */
static void sleep_us(uint64_t usec)
{
    const uint64_t slice = EXC_SLICE_MS * 1000ull;
    while (usec > slice) {
        sleep_us_once(slice);
        usec -= slice;
        exc_run_pending();
    }
    sleep_us_once(usec);
    exc_run_pending();
}

/* sceKernelUsleep and usleep: sleeps `usec` microseconds; 0. */
static ORBIS_ABI int32_t guest_usleep(uint32_t usec)
{
    sleep_us(usec);
    return 0;
}
ORBIS_EXPORT("sceKernelUsleep", libkernel, guest_usleep, implemented)
ORBIS_EXPORT("usleep", libScePosix, guest_usleep, implemented)

/* sleep: sleeps `seconds`; 0 (never interrupted). */
static ORBIS_ABI unsigned int posix_sleep(unsigned int seconds)
{
    sleep_us((uint64_t)seconds * 1000000ull);
    return 0;
}
ORBIS_EXPORT("sleep", libScePosix, posix_sleep, implemented)

/* nanosleep: sleeps the request (to the microsecond); the remainder is always 0. */
static ORBIS_ABI int posix_nanosleep(const GuestTimespec *request, GuestTimespec *remain)
{
    if (!request || request->nsec < 0 || request->nsec >= 1000000000) {
        *kernel_errno() = K_EINVAL;
        return -1;
    }
    sleep_us((uint64_t)request->sec * 1000000ull + (uint64_t)request->nsec / 1000);
    if (remain) {
        remain->sec = 0;
        remain->nsec = 0;
    }
    return 0;
}
ORBIS_EXPORT("nanosleep", libkernel, posix_nanosleep, implemented)
ORBIS_EXPORT("_nanosleep", libkernel, posix_nanosleep, implemented)

/* sceKernelNanosleep: nanosleep with an sce error. */
static ORBIS_ABI int32_t sce_nanosleep(const GuestTimespec *request, GuestTimespec *remain)
{
    if (posix_nanosleep(request, remain))
        return sce_error(*kernel_errno());
    return 0;
}
ORBIS_EXPORT("sceKernelNanosleep", libkernel, sce_nanosleep, implemented)
