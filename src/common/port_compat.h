// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Portability for code ported from bbport/SpartanPort (POSIX code built with the Windows C
 * runtime): the POSIX names it uses that Windows lacks, and three small host helpers. Implemented
 * in common/port_compat.c. */
#ifndef ORBIS_PORT_COMPAT_H
#define ORBIS_PORT_COMPAT_H
#include <stdint.h>
#include <time.h>
#ifdef _WIN32
/* POSIX mkdir(path, mode) on the Windows C runtime (whose mkdir takes only a path);
 * the headers that declare it come first so the macro does not rewrite them. */
#include <direct.h>
#include <io.h>
#define mkdir(path, mode) _mkdir(path)
#endif
#include <pthread.h>
/* glibc's name for the recursive mutex initializer; winpthreads spells it without _NP. */
#ifndef PTHREAD_RECURSIVE_MUTEX_INITIALIZER_NP
#define PTHREAD_RECURSIVE_MUTEX_INITIALIZER_NP PTHREAD_RECURSIVE_MUTEX_INITIALIZER
#endif
/* POSIX localtime_r on the Windows C runtime (localtime_s, with its arguments swapped). */
#if defined(_WIN32) && !defined(localtime_r)
#define localtime_r(time, out) (localtime_s((out), (time)) ? NULL : (out))
#endif

/* Local time minus UTC, in seconds: on Windows the zone's current offset (daylight saving as it is
 * now, whatever `when`), elsewhere the offset at `when`. */
long compat_utc_offset(time_t when);

/* Sleeps at least `ns` nanoseconds (on Windows in whole milliseconds, rounded up). */
void compat_sleep_ns(uint64_t ns);

/* Deletes the folder `path` and everything in it; errors are ignored. */
void compat_remove_tree(const char *path);

#endif
