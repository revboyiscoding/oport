// SPDX-FileCopyrightText: HayatoG (iss_pc / ps4_core)
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* libkernel: process management, signals, exception handling, resource queries.
 * Semantics ported from ps4_core runtime_kernel.c. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include "kthread.h"
#include "common/orbis_export.h"
#include "runtime/runtime.h"

ORBIS_ORIGIN("ported:ps4_core")

/* sigprocmask's `how` (FreeBSD). */
enum {
    GUEST_SIG_BLOCK = 1,
    GUEST_SIG_UNBLOCK = 2,
    GUEST_SIG_SETMASK = 3
};
/* getrusage's `who` (FreeBSD): the process, or the calling thread. */
enum {
    GUEST_RUSAGE_SELF = 0,
    GUEST_RUSAGE_THREAD = 1
};
/* Signals with a handler slot. */
#define GUEST_SIGNALS 128

/* _exit: ends the process at once with `status`. */
static ORBIS_ABI __attribute__((noreturn)) void hard_exit(int status)
{
    printf("Runtime: guest requested _exit(%d)\n", status);
    fflush(stdout);
    _exit(status);
}
ORBIS_EXPORT("_exit", libkernel, hard_exit, implemented)

/* A debug exception raised by the game: STOP (exit 23) with its code and argument. */
static ORBIS_ABI __attribute__((noreturn)) void debug_raise_exception(uint32_t code, uint64_t arg)
{
    fprintf(stderr, "STOP: guest raised debug exception code=0x%x arg=0x%llx\n", code,
            (unsigned long long)arg);
    fflush(NULL);
    _exit(23);
}
ORBIS_EXPORT("sceKernelDebugRaiseException", libkernel, debug_raise_exception, implemented)
ORBIS_EXPORT("sceKernelDebugRaiseExceptionOnReleaseMode", libkernel, debug_raise_exception,
             implemented)

/* Per-DSO thread-exit finalizers: nothing to run on the host. */
static ORBIS_ABI void pthread_cxa_finalize(void *dso)
{
    (void)dso;
}
ORBIS_EXPORT("__pthread_cxa_finalize", libkernel, pthread_cxa_finalize, implemented)

/* libc's thread destructor hook: accepted, not called. */
static ORBIS_ABI int32_t set_thread_dtors(void *func)
{
    (void)func;
    return 0;
}
ORBIS_EXPORT("_sceKernelSetThreadDtors", libkernel, set_thread_dtors, implemented)

/* The game asks for a backtrace: noted on stderr. */
static ORBIS_ABI int32_t print_backtrace(void)
{
    fputs("Runtime: guest requested backtrace with module info\n", stderr);
    return 0;
}
ORBIS_EXPORT("sceKernelPrintBacktraceWithModuleInfo", libkernel, print_backtrace, implemented)

/* No pc is a signal-return trampoline (unwinders ask). */
static ORBIS_ABI int32_t is_signal_return(uint64_t pc)
{
    (void)pc;
    return 0;
}
ORBIS_EXPORT("_is_signal_return", libkernel, is_signal_return, implemented)

/* A FreeBSD signal set (128 bits). */
typedef struct {
    uint32_t bits[4];
} GuestSigset;

/* Each thread's signal mask (recorded, never consulted). */
static _Thread_local GuestSigset signal_mask;
/* The handlers games install with signal() (recorded, never called). */
static uintptr_t guest_handlers[GUEST_SIGNALS];

/* signal(): records the handler of `sig` (1..127) and returns the previous one. */
static ORBIS_ABI uintptr_t guest_signal(int sig, uintptr_t handler)
{
    if (sig <= 0 || sig >= GUEST_SIGNALS) {
        *kernel_errno() = K_EINVAL;
        return (uintptr_t)-1;
    }
    uintptr_t old = guest_handlers[sig];
    guest_handlers[sig] = handler;
    return old;
}
ORBIS_EXPORT("signal", libkernel, guest_signal, implemented)

/* sigprocmask(): the old mask into `old`, then the mask blocked, unblocked or set from `set`. */
static ORBIS_ABI int32_t guest_sigprocmask(int how, const GuestSigset *set, GuestSigset *old)
{
    if (old)
        *old = signal_mask;
    if (!set)
        return 0;
    if (how != GUEST_SIG_BLOCK && how != GUEST_SIG_UNBLOCK && how != GUEST_SIG_SETMASK) {
        *kernel_errno() = K_EINVAL;
        return -1;
    }
    for (int i = 0; i < 4; ++i) {
        if (how == GUEST_SIG_BLOCK)
            signal_mask.bits[i] |= set->bits[i];
        else if (how == GUEST_SIG_UNBLOCK)
            signal_mask.bits[i] &= ~set->bits[i];
        else
            signal_mask.bits[i] = set->bits[i];
    }
    return 0;
}
ORBIS_EXPORT("_sigprocmask", libkernel, guest_sigprocmask, implemented)
ORBIS_EXPORT("sigprocmask", libkernel, guest_sigprocmask, implemented)

/* FreeBSD struct rusage: user and system time; the other counters are zero. */
typedef struct {
    GuestTimeval utime, stime;
    int64_t rest[14];
} GuestRusage;

/* A FILETIME duration (100 ns units) as a timeval. */
static GuestTimeval filetime_to_timeval(FILETIME ft)
{
    const uint64_t t100 = ((uint64_t)ft.dwHighDateTime << 32) | ft.dwLowDateTime;
    return (GuestTimeval){(int64_t)(t100 / 10000000ull), (int64_t)((t100 % 10000000ull) / 10)};
}

/* getrusage(): the user and system CPU time of the process or the calling thread. */
static ORBIS_ABI int32_t guest_getrusage(int who, GuestRusage *out)
{
    if (!out || (who != GUEST_RUSAGE_SELF && who != GUEST_RUSAGE_THREAD)) {
        *kernel_errno() = K_EINVAL;
        return -1;
    }
    memset(out, 0, sizeof(*out));
    FILETIME create_time, exit_time, kernel_time, user_time;
    const BOOL ok =
        who == GUEST_RUSAGE_THREAD
            ? GetThreadTimes(GetCurrentThread(), &create_time, &exit_time, &kernel_time, &user_time)
            : GetProcessTimes(GetCurrentProcess(), &create_time, &exit_time, &kernel_time,
                              &user_time);
    if (ok) {
        out->utime = filetime_to_timeval(user_time);
        out->stime = filetime_to_timeval(kernel_time);
    }
    return 0;
}
ORBIS_EXPORT("getrusage", libkernel, guest_getrusage, implemented)

/* No address sanitizer. */
static ORBIS_ABI uint32_t is_asan_enabled(void)
{
    return 0;
}
ORBIS_EXPORT("sceKernelIsAddressSanitizerEnabled", libkernel, is_asan_enabled, implemented)

/* Module segment info: not available (ESRCH). */
static ORBIS_ABI int32_t internal_memory_get_module_segment_info(void *a, void *b, void *c)
{
    (void)a;
    (void)b;
    (void)c;
    return sce_error(K_ESRCH);
}
ORBIS_EXPORT("sceKernelInternalMemoryGetModuleSegmentInfo", libkernel,
             internal_memory_get_module_segment_info, implemented)

/* orbisport (2026-11-02, Days Gone): libc.prx start-up and thread-exit bookkeeping. Names from
 * shadPS4 aerolib, NIDs checked by hash. Nothing to do on the host: accept and return 0. */
static ORBIS_ABI int32_t rtld_thread_atexit_increment(void *a, void *b)
{
    (void)a;
    (void)b;
    return 0;
}
ORBIS_EXPORT("_sceKernelRtldThreadAtexitIncrement", libkernel, rtld_thread_atexit_increment,
             implemented)

/* Thread-exit bookkeeping (see rtld_thread_atexit_increment): accepted. */
static ORBIS_ABI int32_t rtld_thread_atexit_decrement(void *a, void *b)
{
    (void)a;
    (void)b;
    return 0;
}
ORBIS_EXPORT("_sceKernelRtldThreadAtexitDecrement", libkernel, rtld_thread_atexit_decrement,
             implemented)

/* Thread-exit bookkeeping (see rtld_thread_atexit_increment): accepted. */
static ORBIS_ABI int32_t set_thread_atexit_count(void *func)
{
    (void)func;
    return 0;
}
ORBIS_EXPORT("_sceKernelSetThreadAtexitCount", libkernel, set_thread_atexit_count, implemented)

/* Thread-exit bookkeeping (see rtld_thread_atexit_increment): accepted. */
static ORBIS_ABI int32_t set_thread_atexit_report(void *func)
{
    (void)func;
    return 0;
}
ORBIS_EXPORT("_sceKernelSetThreadAtexitReport", libkernel, set_thread_atexit_report, implemented)

/* File system scheduler parameters: accepted. */
static ORBIS_ABI int32_t set_fsst_param(int32_t a, int32_t b, void *c)
{
    (void)a;
    (void)b;
    (void)c;
    return 0;
}
ORBIS_EXPORT("sceKernelSetFsstParam", libkernel, set_fsst_param, implemented)

/* No sanitizer runtime: no replacement allocator (NULL). */
static ORBIS_ABI void *sanitizer_malloc_replace(void)
{
    return NULL;
}
ORBIS_EXPORT("sceKernelGetSanitizerMallocReplaceExternal", libkernel, sanitizer_malloc_replace,
             implemented)

/* No sanitizer runtime: no replacement operator new (NULL). */
static ORBIS_ABI void *sanitizer_new_replace(void)
{
    return NULL;
}
ORBIS_EXPORT("sceKernelGetSanitizerNewReplaceExternal", libkernel, sanitizer_new_replace,
             implemented)
