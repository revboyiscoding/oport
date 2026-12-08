// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* libkernel internals shared by its files: errors, guest threads, interruptible waits, time, and
 * the start-up and console hooks. */
#ifndef ORBIS_KTHREAD_H
#define ORBIS_KTHREAD_H
#include <stdint.h>
#include "common/orbis_export.h"

/* FreeBSD errno values (what PS4 code expects). */
enum {
    K_EPERM = 1,
    K_ENOENT = 2,
    K_ESRCH = 3,
    K_EINTR = 4,
    K_EDEADLK = 11,
    K_ENOMEM = 12,
    K_EFAULT = 14,
    K_EBUSY = 16,
    K_EINVAL = 22,
    K_EAGAIN = 35,
    K_ETIMEDOUT = 60,
    K_ECANCELED = 85,
};

/* sce* functions return 0x8002xxxx errors; POSIX ones return the plain errno. */
static inline int32_t sce_error(int e)
{
    return e ? (int32_t)(0x80020000u | (uint32_t)e) : 0;
}

/* FreeBSD struct timespec (seconds, nanoseconds), as PS4 code passes it. */
typedef struct {
    int64_t sec, nsec;
} GuestTimespec;

/* FreeBSD struct timeval (seconds, microseconds). */
typedef struct {
    int64_t sec, usec;
} GuestTimeval;

/* Thread-specific data keys per process (scePthreadKeyCreate). */
#define KEYS_MAX 256

/* A guest thread's entry function. */
typedef ORBIS_ABI void *(*GuestThreadEntry)(void *);

/* A guest thread (ScePthread): its host thread, attributes, TCB, specific data, the fibers running
 * on it and the exceptions raised at it. */
typedef struct GuestThread {
    uint32_t magic;
    /* Windows HANDLE. */
    void *host_handle;
    unsigned long host_id;
    GuestThreadEntry entry;
    void *argument, *result;
    char name[32];
    int detached, finished, is_main;
    int prio, policy;
    uint64_t affinity, stack_size;
    uint64_t *tcb;
    void *specific[KEYS_MAX];
    /* Fibers running on this thread: the current and previous one. */
    void *fiber_current, *fiber_prev;
    /* Thread context while a fiber runs. */
    uint64_t thread_rsp;
    /* Argument handed across a fiber switch. */
    uint64_t transfer;
    uint64_t thread_stack_base, thread_stack_limit;
    /* orbisport (2026-11-16): exceptions raised at this thread (sceKernelRaiseException) that it has
     * not run yet, and the wait it sleeps in (woken by a raise; see thread.c, "exceptions").
     * Bit n = signal n (n < 64). */
    volatile int64_t exc_pending;
    /* CONDITION_VARIABLE * the thread sleeps on, or NULL. */
    void *volatile exc_wait_cv;
    /* Address the thread sleeps on (WakeByAddressAll), or NULL. */
    void *volatile exc_wait_addr;
    volatile int32_t exc_in_wait, exc_in_handler;
} GuestThread;

/* Interruptible waits: a wait marks itself (cv and/or address it sleeps on), sleeps in slices of
 * EXC_SLICE_MS at most, and runs pending exception handlers with every lock it holds released. */
#define EXC_SLICE_MS 20u
/* Marks this thread's wait (the condition variable and/or address it sleeps on). */
void exc_wait_begin(void *cv, void *addr);
/* Ends this thread's wait mark. */
void exc_wait_end(void);
/* 1 when an exception raised at this thread has not run yet. */
int exc_pending(void);
/* Runs this thread's pending exception handlers. */
void exc_run_pending(void);

/* Current guest thread; never NULL (host threads get a record on first use).
 * Defined out of line on purpose: fibers move between threads, so callers must not cache it. */
GuestThread *thread_current(void);
/* Makes the calling host thread (the one that runs the game's entry point) the guest main thread,
 * named "guest main". */
void thread_attach_main(void);

/* Guest threads created so far (the GPU library's per-frame statistics). */
uint64_t runtime_threads_created(void);

/* Time base used by sleeps and timed waits. */
uint64_t time_monotonic_ns(void);
/* TSC ticks per second, measured over ~50 ms at start-up and rounded to MHz. */
uint64_t time_tsc_frequency(void);
/* sync.c, for the freeze report: every thread asleep on a condition variable right now. */
void sync_dump_waits(void);

/* memory.c, at kernel start-up: reads the page-lock switches and sets up unified memory's physical
 * layer (one section, the backing view, a placeholder over the PS4 user range). */
void memory_init(void);
/* time.c, at kernel start-up: the clock bases (performance counter, Unix time, the process TSC
 * zero), 1 ms timer resolution, and the TSC frequency measured over ~50 ms. */
void time_init(void);
/* console.c: writes the game's console output (fds 1 and 2) with a "GAME |" prefix per line. */
int64_t console_write(int fd, const void *buffer, uint64_t size);

#endif
