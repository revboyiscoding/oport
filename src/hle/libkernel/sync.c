// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* libkernel: mutexes, condition variables, read-write locks, semaphores, event flags.
 *
 * Guest handles are pointers to host objects, created on init or lazily when the guest
 * uses a statically initialised (zero) handle. Mutexes are an SRW lock plus owner and
 * recursion count; condition variables sleep on that same SRW lock, releasing the whole
 * recursion while waiting. Non-recursive mutexes report EDEADLK on relock by the owner
 * (FreeBSD's default "error check" behaviour) rather than hanging. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include "kthread.h"
#include "runtime/runtime.h"

ORBIS_ORIGIN("own")

/* Object markers: 'MUTX', 'COND', 'RWLK', 'SEMA', 'EVF1'. A mutex attribute object uses MUTEX_MAGIC. */
#define MUTEX_MAGIC 0x4D555458u
#define COND_MAGIC  0x434F4E44u
#define RW_MAGIC    0x52574C4Bu
#define SEMA_MAGIC  0x53454D41u
#define EVF_MAGIC   0x45564631u
/* Mutex types (FreeBSD). */
enum {
    TYPE_ERRORCHECK = 1,
    TYPE_RECURSIVE = 2,
    TYPE_NORMAL = 3,
    TYPE_ADAPTIVE = 4
};
/* Spins (YieldProcessor) before a contended locker sleeps. */
#define MUTEX_SPINS 64
/* Threads that can be asleep on condition variables at once (freeze report). */
#define WAIT_SLOTS 512
/* Bytes before a condition variable handle the freeze report prints, and the lowest handle
 * address it reads them at. */
#define COND_PEEK_BYTES 0x30
#define COND_PEEK_MIN   0x10000030
/* A wait longer than this sleeps 1 ms per retry; a shorter one yields. */
#define RW_SLEEP_THRESHOLD_NS 1000000ull
/* 100 ns intervals from 1601-01-01 (FILETIME's zero) to 1970-01-01. */
#define FILETIME_UNIX_EPOCH 116444736000000000ull
/* The largest POSIX semaphore count. */
#define SEM_VALUE_MAX 0x7FFFFFFF
/* No time limit for sem_take and cond_wait. */
#define NO_TIMEOUT UINT64_MAX

/* A mutex. wl/wcv/waiters (2026-11-16): contended lockers sleep on wcv (interruptible, see
 * exc_sleep). */
typedef struct {
    uint32_t magic;
    SRWLOCK lock;
    volatile DWORD owner;
    int count, type;
    char name[32];
    SRWLOCK wl;
    CONDITION_VARIABLE wcv;
    volatile LONG waiters;
} Mutex;

/* A mutex attribute object. */
typedef struct {
    uint32_t magic;
    int type, protocol;
} MutexAttr;

/* A condition variable. orbisport (2026-10-31): signals counts, last signaller and time, waiters:
 * printed for every sleeping thread in the freeze report (sync_dump_waits), to tell a
 * never-signalled wait (missing producer) from a producer that stopped. */
typedef struct {
    uint32_t magic;
    CONDITION_VARIABLE cv;
    volatile LONG64 signals, idle_signals;
    volatile LONG waiters;
    volatile DWORD last_signal_tid;
    volatile uint64_t last_signal_ns;
    /* 2026-11-16: waiters sleep on cv with cl (the guest mutex is released normally). */
    SRWLOCK cl;
} Cond;

/* A thread asleep on a condition variable: one slot per host thread, claimed on its first wait. */
typedef struct {
    volatile DWORD tid;
    void *volatile cond_slot;
    void *volatile mutex_slot;
    Cond *volatile cond;
    volatile uint64_t since_ns;
    volatile uint64_t timeout_us;
    volatile LONG64 waits;
} WaitSlot;

/* A read-write lock and its writer. */
typedef struct {
    uint32_t magic;
    SRWLOCK lock;
    volatile DWORD writer;
} RwLock;

/* A semaphore (kernel or POSIX). */
typedef struct {
    uint32_t magic;
    SRWLOCK lock;
    CONDITION_VARIABLE cv;
    int count, max;
    char name[32];
    int init, waiters;
    /* orbisport (2026-11-16): sceKernelCancelSema. */
    uint32_t cancel_gen;
} Sema;

static WaitSlot wait_slots[WAIT_SLOTS];
static volatile LONG wait_slots_used;

/* This thread's wait slot, looked up by thread id (compiler TLS is not reliable on guest
 * threads); a new one on its first wait; NULL when all are taken. */
static WaitSlot *wait_slot_self(void)
{
    DWORD me = GetCurrentThreadId();
    LONG used = wait_slots_used < WAIT_SLOTS ? wait_slots_used : WAIT_SLOTS;
    for (LONG i = 0; i < used; ++i) {
        if (wait_slots[i].tid == me)
            return &wait_slots[i];
    }
    LONG i = InterlockedIncrement(&wait_slots_used) - 1;
    if (i >= WAIT_SLOTS)
        return NULL;
    wait_slots[i].tid = me;
    return &wait_slots[i];
}

/* A wait in microseconds as milliseconds, rounded up, below INFINITE. */
static DWORD timeout_ms(uint64_t usec)
{
    return usec >= 0xFFFFFFFEull * 1000 ? 0xFFFFFFFEu : (DWORD)((usec + 999) / 1000);
}

/* What is left of *timeout_usec after the wait that began at `start_ns` (0 when used up). */
static void update_remaining(uint32_t *timeout_usec, uint64_t start_ns)
{
    if (!timeout_usec)
        return;
    uint64_t spent = (time_monotonic_ns() - start_ns) / 1000;
    *timeout_usec = spent >= *timeout_usec ? 0 : *timeout_usec - (uint32_t)spent;
}

/* Unix time now in nanoseconds, from the system clock. */
static uint64_t sync_unix_time_ns(void)
{
    FILETIME ft;
    GetSystemTimePreciseAsFileTime(&ft);
    uint64_t t = (uint64_t)ft.dwHighDateTime << 32 | ft.dwLowDateTime;
    return (t - FILETIME_UNIX_EPOCH) * 100ull;
}

/* Microseconds from now until an absolute Unix time (0 when past) into *usec. An errno (EINVAL
 * for no time or bad nanoseconds), or 0. */
static int abstime_to_usec(const GuestTimespec *abstime, uint64_t *usec)
{
    if (!abstime || abstime->nsec < 0 || abstime->nsec >= 1000000000)
        return K_EINVAL;
    uint64_t now_ns = sync_unix_time_ns();
    uint64_t target_ns = (uint64_t)abstime->sec * 1000000000ull + (uint64_t)abstime->nsec;
    *usec = target_ns > now_ns ? (target_ns - now_ns + 999) / 1000 : 0;
    return 0;
}

/* orbisport (2026-11-16): an interruptible sleep for wait loops that re-check their condition and
 * their deadline (see kthread.h, exc_wait_begin): called and returns with `lock` held; sleeps at
 * most EXC_SLICE_MS; pending exception handlers (Unity's GC stop-the-world) run with `lock` free. */
static void exc_sleep(CONDITION_VARIABLE *cv, SRWLOCK *lock, DWORD wait)
{
    if (!exc_pending()) {
        exc_wait_begin(cv, NULL);
        if (!exc_pending())
            SleepConditionVariableSRW(cv, lock, wait < EXC_SLICE_MS ? wait : EXC_SLICE_MS, 0);
        exc_wait_end();
    }
    if (exc_pending()) {
        ReleaseSRWLockExclusive(lock);
        exc_run_pending();
        AcquireSRWLockExclusive(lock);
    }
}

/* ---- mutex ---- */

/* A new mutex of `type` (0: error-checking), optionally named; NULL when out of memory. */
static Mutex *mutex_new(int type, const char *name)
{
    Mutex *m = calloc(1, sizeof(Mutex));
    if (!m)
        return NULL;
    m->magic = MUTEX_MAGIC;
    InitializeSRWLock(&m->lock);
    m->type = type ? type : TYPE_ERRORCHECK;
    if (name)
        snprintf(m->name, sizeof(m->name), "%s", name);
    return m;
}

/* The object behind a handle; static initialisers (0, 1 = adaptive) are created on first use. */
static Mutex *mutex_get(Mutex **slot)
{
    if (!slot)
        return NULL;
    Mutex *m = *slot;
    if ((uintptr_t)m <= 1) {
        Mutex *fresh = mutex_new((uintptr_t)m == 1 ? TYPE_ADAPTIVE : TYPE_ERRORCHECK, NULL);
        Mutex *seen = InterlockedCompareExchangePointer((void *volatile *)slot, fresh, m);
        if (seen != m)
            free(fresh);
        else
            seen = fresh;
        m = seen;
    }
    return m && m->magic == MUTEX_MAGIC ? m : NULL;
}

/* The mutex attribute object a slot points at, or NULL. */
static MutexAttr *mutexattr_of(MutexAttr **slot)
{
    return slot && *slot && (*slot)->magic == MUTEX_MAGIC ? *slot : NULL;
}

/* A new mutex into *slot, of the attribute object's type (error-checking without one). An errno,
 * or 0. */
static int mutex_init(Mutex **slot, MutexAttr **attr, const char *name)
{
    if (!slot)
        return K_EINVAL;
    MutexAttr *a = mutexattr_of(attr);
    Mutex *m = mutex_new(a ? a->type : TYPE_ERRORCHECK, name);
    if (!m)
        return K_ENOMEM;
    *slot = m;
    return 0;
}

/* The SRW lock of a mutex, taken interruptibly when contended (MUTEX_SPINS tries first). */
static void mutex_acquire_raw(Mutex *m)
{
    if (TryAcquireSRWLockExclusive(&m->lock))
        return;
    for (int i = 0; i < MUTEX_SPINS; ++i) {
        YieldProcessor();
        if (TryAcquireSRWLockExclusive(&m->lock))
            return;
    }
    InterlockedIncrement(&m->waiters);
    AcquireSRWLockExclusive(&m->wl);
    while (!TryAcquireSRWLockExclusive(&m->lock))
        exc_sleep(&m->wcv, &m->wl, INFINITE);
    ReleaseSRWLockExclusive(&m->wl);
    InterlockedDecrement(&m->waiters);
}

/* Releases the SRW lock and wakes the sleeping lockers. A waiter holds wl from its failed try to
 * its sleep, so passing through wl before the wake loses no wakeup. */
static void mutex_release_raw(Mutex *m)
{
    ReleaseSRWLockExclusive(&m->lock);
    if (m->waiters) {
        AcquireSRWLockExclusive(&m->wl);
        ReleaseSRWLockExclusive(&m->wl);
        WakeAllConditionVariable(&m->wcv);
    }
}

/* The owner locks again: a recursive mutex counts it, another type answers `error`. */
static int mutex_relock(Mutex *m, int error)
{
    if (m->type == TYPE_RECURSIVE) {
        m->count++;
        return 0;
    }
    return error;
}

/* Locks a mutex (EDEADLK when the owner relocks a non-recursive one). An errno, or 0. */
static int mutex_lock(Mutex **slot)
{
    Mutex *m = mutex_get(slot);
    if (!m)
        return K_EINVAL;
    DWORD me = GetCurrentThreadId();
    if (m->owner == me)
        return mutex_relock(m, K_EDEADLK);
    mutex_acquire_raw(m);
    m->owner = me;
    m->count = 1;
    return 0;
}

/* Locks a mutex when free (EBUSY otherwise, and for an owner's relock of a non-recursive one). */
static int mutex_trylock(Mutex **slot)
{
    Mutex *m = mutex_get(slot);
    if (!m)
        return K_EINVAL;
    DWORD me = GetCurrentThreadId();
    if (m->owner == me)
        return mutex_relock(m, K_EBUSY);
    if (!TryAcquireSRWLockExclusive(&m->lock))
        return K_EBUSY;
    m->owner = me;
    m->count = 1;
    return 0;
}

/* Retries trylock (yielding) until it succeeds, fails otherwise, or `usec` passes (ETIMEDOUT). */
static int mutex_timedlock(Mutex **slot, uint64_t usec)
{
    uint64_t deadline = time_monotonic_ns() + usec * 1000;
    for (;;) {
        int e = mutex_trylock(slot);
        if (e != K_EBUSY)
            return e;
        if (time_monotonic_ns() >= deadline)
            return K_ETIMEDOUT;
        Sleep(0);
    }
}

/* Unlocks one level of the caller's mutex (EPERM when another thread owns it). */
static int mutex_unlock(Mutex **slot)
{
    Mutex *m = mutex_get(slot);
    if (!m)
        return K_EINVAL;
    if (m->owner != GetCurrentThreadId())
        return K_EPERM;
    if (--m->count == 0) {
        m->owner = 0;
        mutex_release_raw(m);
    }
    return 0;
}

/* Frees an unowned mutex (EBUSY when owned); a never-used static initialiser just clears. */
static int mutex_destroy(Mutex **slot)
{
    if (!slot)
        return K_EINVAL;
    Mutex *m = *slot;
    if ((uintptr_t)m <= 1) {
        *slot = NULL;
        return 0;
    }
    if (m->magic != MUTEX_MAGIC)
        return K_EINVAL;
    if (m->owner)
        return K_EBUSY;
    m->magic = 0;
    free(m);
    *slot = NULL;
    return 0;
}

/* scePthreadMutexInit. */
static ORBIS_ABI int32_t sce_mutex_init(Mutex **s, MutexAttr **a, const char *name)
{
    return sce_error(mutex_init(s, a, name));
}
ORBIS_EXPORT("scePthreadMutexInit", libkernel, sce_mutex_init, implemented)

/* scePthreadMutexLock. */
static ORBIS_ABI int32_t sce_mutex_lock(Mutex **s)
{
    return sce_error(mutex_lock(s));
}
ORBIS_EXPORT("scePthreadMutexLock", libkernel, sce_mutex_lock, implemented)

/* scePthreadMutexTrylock. */
static ORBIS_ABI int32_t sce_mutex_trylock(Mutex **s)
{
    return sce_error(mutex_trylock(s));
}
ORBIS_EXPORT("scePthreadMutexTrylock", libkernel, sce_mutex_trylock, implemented)

/* scePthreadMutexTimedlock. */
static ORBIS_ABI int32_t sce_mutex_timedlock(Mutex **s, uint64_t usec)
{
    return sce_error(mutex_timedlock(s, usec));
}
ORBIS_EXPORT("scePthreadMutexTimedlock", libkernel, sce_mutex_timedlock, implemented)

/* scePthreadMutexUnlock. */
static ORBIS_ABI int32_t sce_mutex_unlock(Mutex **s)
{
    return sce_error(mutex_unlock(s));
}
ORBIS_EXPORT("scePthreadMutexUnlock", libkernel, sce_mutex_unlock, implemented)

/* scePthreadMutexDestroy. */
static ORBIS_ABI int32_t sce_mutex_destroy(Mutex **s)
{
    return sce_error(mutex_destroy(s));
}
ORBIS_EXPORT("scePthreadMutexDestroy", libkernel, sce_mutex_destroy, implemented)

/* pthread_mutex_init (unnamed). */
static ORBIS_ABI int posix_mutex_init(Mutex **s, MutexAttr **a)
{
    return mutex_init(s, a, NULL);
}
ORBIS_EXPORT("pthread_mutex_init", libScePosix, posix_mutex_init, implemented)

/* pthread_mutex_lock. */
static ORBIS_ABI int posix_mutex_lock(Mutex **s)
{
    return mutex_lock(s);
}
ORBIS_EXPORT("pthread_mutex_lock", libScePosix, posix_mutex_lock, implemented)

/* pthread_mutex_unlock. */
static ORBIS_ABI int posix_mutex_unlock(Mutex **s)
{
    return mutex_unlock(s);
}
ORBIS_EXPORT("pthread_mutex_unlock", libScePosix, posix_mutex_unlock, implemented)

/* orbisport: inFamous Second Son (Havok's hkPosixCriticalSection) tries before it locks; as a stub
 * it "succeeded" without taking the mutex and the matching unlock failed the game's assert. */
static ORBIS_ABI int posix_mutex_trylock(Mutex **s)
{
    return mutex_trylock(s);
}
ORBIS_EXPORT("pthread_mutex_trylock", libScePosix, posix_mutex_trylock, implemented)

/* pthread_mutex_destroy. */
static ORBIS_ABI int posix_mutex_destroy(Mutex **s)
{
    return mutex_destroy(s);
}
ORBIS_EXPORT("pthread_mutex_destroy", libScePosix, posix_mutex_destroy, implemented)

/* ---- mutex attributes ---- */

/* A new attribute object (error-checking) into *slot. An errno, or 0. */
static int mutexattr_init(MutexAttr **slot)
{
    if (!slot)
        return K_EINVAL;
    MutexAttr *a = calloc(1, sizeof(MutexAttr));
    if (!a)
        return K_ENOMEM;
    a->magic = MUTEX_MAGIC;
    a->type = TYPE_ERRORCHECK;
    *slot = a;
    return 0;
}

/* Sets the mutex type (1..4). An errno, or 0. */
static int mutexattr_settype(MutexAttr **slot, int type)
{
    MutexAttr *a = mutexattr_of(slot);
    if (!a || type < TYPE_ERRORCHECK || type > TYPE_ADAPTIVE)
        return K_EINVAL;
    a->type = type;
    return 0;
}

/* Records the protocol (priority inheritance: recorded, not applied). An errno, or 0. */
static int mutexattr_setprotocol(MutexAttr **slot, int protocol)
{
    MutexAttr *a = mutexattr_of(slot);
    if (!a)
        return K_EINVAL;
    a->protocol = protocol;
    return 0;
}

/* Frees the attribute object. An errno, or 0. */
static int mutexattr_destroy(MutexAttr **slot)
{
    if (!mutexattr_of(slot))
        return K_EINVAL;
    free(*slot);
    *slot = NULL;
    return 0;
}

/* scePthreadMutexattrInit. */
static ORBIS_ABI int32_t sce_mutexattr_init(MutexAttr **s)
{
    return sce_error(mutexattr_init(s));
}
ORBIS_EXPORT("scePthreadMutexattrInit", libkernel, sce_mutexattr_init, implemented)

/* scePthreadMutexattrSettype. */
static ORBIS_ABI int32_t sce_mutexattr_settype(MutexAttr **s, int t)
{
    return sce_error(mutexattr_settype(s, t));
}
ORBIS_EXPORT("scePthreadMutexattrSettype", libkernel, sce_mutexattr_settype, implemented)

/* scePthreadMutexattrDestroy. */
static ORBIS_ABI int32_t sce_mutexattr_destroy(MutexAttr **s)
{
    return sce_error(mutexattr_destroy(s));
}
ORBIS_EXPORT("scePthreadMutexattrDestroy", libkernel, sce_mutexattr_destroy, implemented)

/* scePthreadMutexattrSetprotocol. */
static ORBIS_ABI int32_t sce_mutexattr_setprotocol(MutexAttr **s, int protocol)
{
    return sce_error(mutexattr_setprotocol(s, protocol));
}
ORBIS_EXPORT("scePthreadMutexattrSetprotocol", libkernel, sce_mutexattr_setprotocol, partial)

/* pthread_mutexattr_setprotocol. */
static ORBIS_ABI int posix_mutexattr_setprotocol(MutexAttr **s, int protocol)
{
    return mutexattr_setprotocol(s, protocol);
}
ORBIS_EXPORT("pthread_mutexattr_setprotocol", libScePosix, posix_mutexattr_setprotocol, partial)

/* pthread_mutexattr_init. */
static ORBIS_ABI int posix_mutexattr_init(MutexAttr **s)
{
    return mutexattr_init(s);
}
ORBIS_EXPORT("pthread_mutexattr_init", libScePosix, posix_mutexattr_init, implemented)

/* pthread_mutexattr_destroy. */
static ORBIS_ABI int posix_mutexattr_destroy(MutexAttr **s)
{
    return mutexattr_destroy(s);
}
ORBIS_EXPORT("pthread_mutexattr_destroy", libScePosix, posix_mutexattr_destroy, implemented)

/* pthread_mutexattr_settype. */
static ORBIS_ABI int posix_mutexattr_settype(MutexAttr **s, int t)
{
    return mutexattr_settype(s, t);
}
ORBIS_EXPORT("pthread_mutexattr_settype", libScePosix, posix_mutexattr_settype, implemented)

/* ---- condition variables ---- */

/* The object behind a handle; a zero handle gets a new one on first use. NULL when it is not a
 * condition variable or out of memory. */
static Cond *cond_get(Cond **slot)
{
    if (!slot)
        return NULL;
    Cond *c = *slot;
    if (!c) {
        Cond *fresh = calloc(1, sizeof(Cond));
        if (!fresh)
            return NULL;
        fresh->magic = COND_MAGIC;
        InitializeConditionVariable(&fresh->cv);
        c = InterlockedCompareExchangePointer((void *volatile *)slot, fresh, NULL);
        if (c)
            free(fresh);
        else
            c = fresh;
    }
    return c->magic == COND_MAGIC ? c : NULL;
}

/* A new condition variable into *slot. An errno, or 0. */
static int cond_init(Cond **slot)
{
    if (!slot)
        return K_EINVAL;
    *slot = NULL;
    return cond_get(slot) ? 0 : K_ENOMEM;
}

/* Records this thread's wait in its slot for the freeze report. */
static void wait_slot_begin(WaitSlot *ws, Cond **slot, Mutex **mutex_slot, Cond *c, uint64_t usec)
{
    if (!ws)
        return;
    ws->cond_slot = slot;
    ws->mutex_slot = mutex_slot;
    ws->timeout_us = usec;
    ws->since_ns = time_monotonic_ns();
    ws->waits++;
    ws->cond = c;
}

/* Sleeps on `c` with its cl held, in slices (exc_sleep's rule): a wake, a signal since the wait
 * began or a pending exception ends it with 0 (spurious wakeups are allowed); only the deadline
 * gives ETIMEDOUT. */
static int cond_sleep(Cond *c, uint64_t usec, uint64_t start, LONG64 signals_before)
{
    for (;;) {
        DWORD wait = INFINITE;
        if (usec != NO_TIMEOUT) {
            uint64_t spent = (time_monotonic_ns() - start) / 1000;
            if (spent >= usec)
                return K_ETIMEDOUT;
            wait = timeout_ms(usec - spent);
        }
        if (exc_pending())
            return 0;
        exc_wait_begin(&c->cv, NULL);
        BOOL woken =
            SleepConditionVariableSRW(&c->cv, &c->cl, wait < EXC_SLICE_MS ? wait : EXC_SLICE_MS, 0);
        exc_wait_end();
        if (woken || c->signals != signals_before || exc_pending())
            return 0;
    }
}

/* Wait with the whole recursion of `mutex` released; usec = NO_TIMEOUT waits forever. cl is taken
 * before the mutex goes, and a signaller passes through cl before waking: no lost wakeup. Pending
 * exception handlers run with no lock held before the mutex is taken back. */
static int cond_wait(Cond **slot, Mutex **mutex_slot, uint64_t usec)
{
    Cond *c = cond_get(slot);
    Mutex *m = mutex_get(mutex_slot);
    if (!c || !m)
        return K_EINVAL;
    DWORD me = GetCurrentThreadId();
    if (m->owner != me)
        return K_EPERM;
    int saved = m->count;
    m->owner = 0;
    m->count = 0;
    WaitSlot *ws = wait_slot_self();
    wait_slot_begin(ws, slot, mutex_slot, c, usec);
    InterlockedIncrement(&c->waiters);
    const uint64_t start = time_monotonic_ns();
    const LONG64 signals_before = c->signals;
    AcquireSRWLockExclusive(&c->cl);
    mutex_release_raw(m);
    const int result = cond_sleep(c, usec, start, signals_before);
    ReleaseSRWLockExclusive(&c->cl);
    InterlockedDecrement(&c->waiters);
    if (ws)
        ws->cond = NULL;
    exc_run_pending();
    mutex_acquire_raw(m);
    m->owner = me;
    m->count = saved;
    return result;
}

/* Signals one waiter (or all): counted for the freeze report, then woken after passing through cl
 * when someone waits. An errno, or 0. */
static int cond_signal(Cond **slot, int all)
{
    Cond *c = cond_get(slot);
    if (!c)
        return K_EINVAL;
    InterlockedIncrement64(&c->signals);
    if (c->waiters == 0)
        InterlockedIncrement64(&c->idle_signals);
    c->last_signal_tid = GetCurrentThreadId();
    c->last_signal_ns = time_monotonic_ns();
    if (c->waiters) {
        AcquireSRWLockExclusive(&c->cl);
        ReleaseSRWLockExclusive(&c->cl);
    }
    if (all)
        WakeAllConditionVariable(&c->cv);
    else
        WakeConditionVariable(&c->cv);
    return 0;
}

/* The COND_PEEK_BYTES bytes before an untimed waiter's cond handle: usually the state the waiter
 * checks (e.g. a ring's positions and capacity in the same object). Guest memory is mapped 1:1. */
static void print_bytes_before_cond(const WaitSlot *ws)
{
    if (ws->timeout_us != NO_TIMEOUT || (uintptr_t)ws->cond_slot < COND_PEEK_MIN)
        return;
    const uint64_t *q = (const uint64_t *)((uintptr_t)ws->cond_slot - COND_PEEK_BYTES);
    printf("Waits:   [cond-0x30..cond) %016llx %016llx %016llx %016llx %016llx %016llx\n",
           (unsigned long long)q[0], (unsigned long long)q[1], (unsigned long long)q[2],
           (unsigned long long)q[3], (unsigned long long)q[4], (unsigned long long)q[5]);
}

/* One sleeping thread: its cond and mutex (and owner), how long and how often it waited, and the
 * cond's signals, waiters and last signaller. */
static void print_wait(const WaitSlot *ws, const Cond *c, uint64_t now)
{
    Mutex *m = ws->mutex_slot ? *(Mutex *volatile *)ws->mutex_slot : NULL;
    char timeout[32] = "forever";
    if (ws->timeout_us != NO_TIMEOUT)
        snprintf(timeout, sizeof(timeout), "%llu us", (unsigned long long)ws->timeout_us);
    printf("Waits: thread %lu on cond %p (mutex %p, owner %lu) for %.0f ms (timeout %s, %lld "
           "waits); "
           "cond: %lld signals (%lld idle), %ld waiters, last by thread %lu %.0f ms ago\n",
           (unsigned long)ws->tid, ws->cond_slot, ws->mutex_slot,
           (unsigned long)(m && (uintptr_t)m > 1 ? m->owner : 0), (now - ws->since_ns) / 1e6,
           timeout, (long long)ws->waits, (long long)c->signals, (long long)c->idle_signals,
           (long)c->waiters, (unsigned long)c->last_signal_tid,
           c->last_signal_ns ? (now - c->last_signal_ns) / 1e6 : -1.0);
}

void sync_dump_waits(void)
{
    uint64_t now = time_monotonic_ns();
    LONG used = wait_slots_used < WAIT_SLOTS ? wait_slots_used : WAIT_SLOTS;
    printf("Waits: threads asleep on condition variables (signals = all signal/broadcast calls, "
           "idle = with no waiter):\n");
    for (LONG i = 0; i < used; ++i) {
        WaitSlot *ws = &wait_slots[i];
        Cond *c = ws->cond;
        if (!c)
            continue;
        print_wait(ws, c, now);
        print_bytes_before_cond(ws);
    }
}

/* Frees a condition variable (a zero or foreign handle is just cleared). An errno, or 0. */
static int cond_destroy(Cond **slot)
{
    if (!slot)
        return K_EINVAL;
    if (*slot && (*slot)->magic == COND_MAGIC) {
        (*slot)->magic = 0;
        free(*slot);
    }
    *slot = NULL;
    return 0;
}

/* scePthreadCondInit (attributes and name ignored). */
static ORBIS_ABI int32_t sce_cond_init(Cond **s, void *attr, const char *name)
{
    (void)attr;
    (void)name;
    return sce_error(cond_init(s));
}
ORBIS_EXPORT("scePthreadCondInit", libkernel, sce_cond_init, implemented)

/* scePthreadCondWait. */
static ORBIS_ABI int32_t sce_cond_wait(Cond **s, Mutex **m)
{
    return sce_error(cond_wait(s, m, NO_TIMEOUT));
}
ORBIS_EXPORT("scePthreadCondWait", libkernel, sce_cond_wait, implemented)

/* scePthreadCondTimedwait: a relative timeout in microseconds. */
static ORBIS_ABI int32_t sce_cond_timedwait(Cond **s, Mutex **m, uint32_t usec)
{
    return sce_error(cond_wait(s, m, usec));
}
ORBIS_EXPORT("scePthreadCondTimedwait", libkernel, sce_cond_timedwait, implemented)

/* scePthreadCondSignal. */
static ORBIS_ABI int32_t sce_cond_signal(Cond **s)
{
    return sce_error(cond_signal(s, 0));
}
ORBIS_EXPORT("scePthreadCondSignal", libkernel, sce_cond_signal, implemented)

/* scePthreadCondBroadcast. */
static ORBIS_ABI int32_t sce_cond_broadcast(Cond **s)
{
    return sce_error(cond_signal(s, 1));
}
ORBIS_EXPORT("scePthreadCondBroadcast", libkernel, sce_cond_broadcast, implemented)

/* scePthreadCondDestroy. */
static ORBIS_ABI int32_t sce_cond_destroy(Cond **s)
{
    return sce_error(cond_destroy(s));
}
ORBIS_EXPORT("scePthreadCondDestroy", libkernel, sce_cond_destroy, implemented)

/* pthread_cond_init (attributes ignored). */
static ORBIS_ABI int posix_cond_init(Cond **s, void *attr)
{
    (void)attr;
    return cond_init(s);
}
ORBIS_EXPORT("pthread_cond_init", libScePosix, posix_cond_init, implemented)

/* pthread_cond_wait. */
static ORBIS_ABI int posix_cond_wait(Cond **s, Mutex **m)
{
    return cond_wait(s, m, NO_TIMEOUT);
}
ORBIS_EXPORT("pthread_cond_wait", libScePosix, posix_cond_wait, implemented)

/* pthread_cond_signal. */
static ORBIS_ABI int posix_cond_signal(Cond **s)
{
    return cond_signal(s, 0);
}
ORBIS_EXPORT("pthread_cond_signal", libScePosix, posix_cond_signal, implemented)

/* pthread_cond_destroy. */
static ORBIS_ABI int posix_cond_destroy(Cond **s)
{
    return cond_destroy(s);
}
ORBIS_EXPORT("pthread_cond_destroy", libScePosix, posix_cond_destroy, implemented)

/* pthread_cond_broadcast. */
static ORBIS_ABI int posix_cond_broadcast(Cond **s)
{
    return cond_signal(s, 1);
}
ORBIS_EXPORT("pthread_cond_broadcast", libScePosix, posix_cond_broadcast, implemented)

/* pthread_cond_timedwait: an absolute Unix-time deadline. */
static ORBIS_ABI int posix_cond_timedwait(Cond **s, Mutex **m, const GuestTimespec *abstime)
{
    uint64_t usec;
    int e = abstime_to_usec(abstime, &usec);
    return e ? e : cond_wait(s, m, usec);
}
ORBIS_EXPORT("pthread_cond_timedwait", libScePosix, posix_cond_timedwait, implemented)

/* Condition attributes carry nothing we use (clock choice): a non-NULL token is enough. An errno,
 * or 0. */
static int condattr_init_token(void **slot)
{
    if (!slot)
        return K_EINVAL;
    *slot = (void *)(uintptr_t)COND_MAGIC;
    return 0;
}

/* scePthreadCondattrInit. */
static ORBIS_ABI int32_t condattr_init(void **slot)
{
    return sce_error(condattr_init_token(slot));
}
ORBIS_EXPORT("scePthreadCondattrInit", libkernel, condattr_init, implemented)

/* scePthreadCondattrDestroy: clears the token. */
static ORBIS_ABI int32_t condattr_destroy(void **slot)
{
    if (!slot)
        return sce_error(K_EINVAL);
    *slot = NULL;
    return 0;
}
ORBIS_EXPORT("scePthreadCondattrDestroy", libkernel, condattr_destroy, implemented)

/* pthread_condattr_init. */
static ORBIS_ABI int posix_condattr_init(void **slot)
{
    return condattr_init_token(slot);
}
ORBIS_EXPORT("pthread_condattr_init", libScePosix, posix_condattr_init, implemented)

/* ---- read-write locks ---- */

/* The object behind a handle; a zero handle gets a new one on first use. NULL when it is not a
 * read-write lock or out of memory. */
static RwLock *rw_get(RwLock **slot)
{
    if (!slot)
        return NULL;
    RwLock *r = *slot;
    if (!r) {
        RwLock *fresh = calloc(1, sizeof(RwLock));
        if (!fresh)
            return NULL;
        fresh->magic = RW_MAGIC;
        InitializeSRWLock(&fresh->lock);
        r = InterlockedCompareExchangePointer((void *volatile *)slot, fresh, NULL);
        if (r)
            free(fresh);
        else
            r = fresh;
    }
    return r->magic == RW_MAGIC ? r : NULL;
}

/* scePthreadRwlockInit (attributes and name ignored). */
static ORBIS_ABI int32_t rw_init(RwLock **slot, void *attr, const char *name)
{
    (void)attr;
    (void)name;
    if (!slot)
        return sce_error(K_EINVAL);
    *slot = NULL;
    return rw_get(slot) ? 0 : sce_error(K_ENOMEM);
}
ORBIS_EXPORT("scePthreadRwlockInit", libkernel, rw_init, implemented)

/* One try at the lock, shared or exclusive (the writer recorded). 1 when taken. */
static int rw_try(RwLock *r, int exclusive)
{
    if (!exclusive)
        return TryAcquireSRWLockShared(&r->lock) != 0;
    if (!TryAcquireSRWLockExclusive(&r->lock))
        return 0;
    r->writer = GetCurrentThreadId();
    return 1;
}

/* Takes the lock shared or exclusive, waiting (EDEADLK when the caller is its writer). An errno,
 * or 0. */
static int rw_lock(RwLock **slot, int exclusive)
{
    RwLock *r = rw_get(slot);
    if (!r)
        return K_EINVAL;
    if (r->writer == GetCurrentThreadId())
        return K_EDEADLK;
    if (exclusive) {
        AcquireSRWLockExclusive(&r->lock);
        r->writer = GetCurrentThreadId();
    } else {
        AcquireSRWLockShared(&r->lock);
    }
    return 0;
}

/* Releases the caller's hold: exclusive when it is the writer, else shared. An errno, or 0. */
static int rw_unlock_lock(RwLock **slot)
{
    RwLock *r = rw_get(slot);
    if (!r)
        return K_EINVAL;
    if (r->writer == GetCurrentThreadId()) {
        r->writer = 0;
        ReleaseSRWLockExclusive(&r->lock);
    } else {
        ReleaseSRWLockShared(&r->lock);
    }
    return 0;
}

/* scePthreadRwlockRdlock. */
static ORBIS_ABI int32_t rw_rdlock(RwLock **slot)
{
    return sce_error(rw_lock(slot, 0));
}
ORBIS_EXPORT("scePthreadRwlockRdlock", libkernel, rw_rdlock, implemented)

/* scePthreadRwlockWrlock. */
static ORBIS_ABI int32_t rw_wrlock(RwLock **slot)
{
    return sce_error(rw_lock(slot, 1));
}
ORBIS_EXPORT("scePthreadRwlockWrlock", libkernel, rw_wrlock, implemented)

/* scePthreadRwlockTryrdlock (EBUSY when taken). */
static ORBIS_ABI int32_t rw_tryrdlock(RwLock **slot)
{
    RwLock *r = rw_get(slot);
    if (!r)
        return sce_error(K_EINVAL);
    return rw_try(r, 0) ? 0 : sce_error(K_EBUSY);
}
ORBIS_EXPORT("scePthreadRwlockTryrdlock", libkernel, rw_tryrdlock, implemented)

/* scePthreadRwlockTrywrlock (EBUSY when taken). */
static ORBIS_ABI int32_t rw_trywrlock(RwLock **slot)
{
    RwLock *r = rw_get(slot);
    if (!r)
        return sce_error(K_EINVAL);
    return rw_try(r, 1) ? 0 : sce_error(K_EBUSY);
}
ORBIS_EXPORT("scePthreadRwlockTrywrlock", libkernel, rw_trywrlock, implemented)

/* scePthreadRwlockUnlock. */
static ORBIS_ABI int32_t rw_unlock(RwLock **slot)
{
    return sce_error(rw_unlock_lock(slot));
}
ORBIS_EXPORT("scePthreadRwlockUnlock", libkernel, rw_unlock, implemented)

/* pthread_rwlock_rdlock. */
static ORBIS_ABI int posix_rw_rdlock(RwLock **slot)
{
    return rw_lock(slot, 0);
}
ORBIS_EXPORT("pthread_rwlock_rdlock", libkernel, posix_rw_rdlock, implemented)

/* pthread_rwlock_wrlock. */
static ORBIS_ABI int posix_rw_wrlock(RwLock **slot)
{
    return rw_lock(slot, 1);
}
ORBIS_EXPORT("pthread_rwlock_wrlock", libkernel, posix_rw_wrlock, implemented)

/* pthread_rwlock_unlock. */
static ORBIS_ABI int posix_rw_unlock(RwLock **slot)
{
    return rw_unlock_lock(slot);
}
ORBIS_EXPORT("pthread_rwlock_unlock", libkernel, posix_rw_unlock, implemented)

/* scePthreadRwlockDestroy: frees the lock (a zero or foreign handle is just cleared). */
static ORBIS_ABI int32_t rw_destroy(RwLock **slot)
{
    if (!slot)
        return sce_error(K_EINVAL);
    if (*slot && (*slot)->magic == RW_MAGIC) {
        (*slot)->magic = 0;
        free(*slot);
    }
    *slot = NULL;
    return 0;
}
ORBIS_EXPORT("scePthreadRwlockDestroy", libkernel, rw_destroy, implemented)

/* Takes the lock shared or exclusive within `usec` microseconds, retrying (sleeping 1 ms while
 * more than 1 ms is left, else yielding); ETIMEDOUT at once for 0. An errno, or 0. */
static int rw_timedlock(RwLock **slot, uint32_t usec, int exclusive)
{
    RwLock *r = rw_get(slot);
    if (!r)
        return K_EINVAL;
    if (r->writer == GetCurrentThreadId())
        return K_EDEADLK;
    if (rw_try(r, exclusive))
        return 0;
    if (usec == 0)
        return K_ETIMEDOUT;
    uint64_t start = time_monotonic_ns();
    uint64_t timeout_ns = (uint64_t)usec * 1000ull;
    for (;;) {
        if (rw_try(r, exclusive))
            return 0;
        uint64_t elapsed = time_monotonic_ns() - start;
        if (elapsed >= timeout_ns)
            return K_ETIMEDOUT;
        if (timeout_ns - elapsed > RW_SLEEP_THRESHOLD_NS)
            Sleep(1);
        else
            SwitchToThread();
    }
}

/* scePthreadRwlockTimedrdlock: a relative timeout in microseconds. */
static ORBIS_ABI int32_t sce_rw_timedrdlock(RwLock **slot, uint32_t usec)
{
    return sce_error(rw_timedlock(slot, usec, 0));
}
ORBIS_EXPORT("scePthreadRwlockTimedrdlock", libkernel, sce_rw_timedrdlock, implemented)

/* scePthreadRwlockTimedwrlock: a relative timeout in microseconds. */
static ORBIS_ABI int32_t sce_rw_timedwrlock(RwLock **slot, uint32_t usec)
{
    return sce_error(rw_timedlock(slot, usec, 1));
}
ORBIS_EXPORT("scePthreadRwlockTimedwrlock", libkernel, sce_rw_timedwrlock, implemented)

/* pthread_rwlock_timedrdlock: an absolute Unix-time deadline. */
static ORBIS_ABI int posix_rw_timedrdlock(RwLock **slot, const GuestTimespec *abstime)
{
    uint64_t usec;
    int e = abstime_to_usec(abstime, &usec);
    return e ? e : rw_timedlock(slot, (uint32_t)usec, 0);
}
ORBIS_EXPORT("pthread_rwlock_timedrdlock", libScePosix, posix_rw_timedrdlock, implemented)

/* pthread_rwlock_timedwrlock: an absolute Unix-time deadline. */
static ORBIS_ABI int posix_rw_timedwrlock(RwLock **slot, const GuestTimespec *abstime)
{
    uint64_t usec;
    int e = abstime_to_usec(abstime, &usec);
    return e ? e : rw_timedlock(slot, (uint32_t)usec, 1);
}
ORBIS_EXPORT("pthread_rwlock_timedwrlock", libScePosix, posix_rw_timedwrlock, implemented)

/* ---- kernel semaphores ---- */

/* A new semaphore holding `count` of at most `max`; `init` is the count sceKernelCancelSema goes
 * back to. NULL when out of memory. */
static Sema *sema_new(int count, int max, int init, const char *name)
{
    Sema *s = calloc(1, sizeof(Sema));
    if (!s)
        return NULL;
    s->magic = SEMA_MAGIC;
    InitializeSRWLock(&s->lock);
    InitializeConditionVariable(&s->cv);
    s->count = count;
    s->max = max;
    s->init = init;
    if (name)
        snprintf(s->name, sizeof(s->name), "%s", name);
    return s;
}

/* 1 when `s` is a live semaphore. */
static int sema_valid(const Sema *s)
{
    return s && s->magic == SEMA_MAGIC;
}

/* sceKernelCreateSema (attributes and options ignored). */
static ORBIS_ABI int32_t sema_create(Sema **out, const char *name, uint32_t attr, int init, int max,
                                     const void *opt)
{
    (void)attr;
    (void)opt;
    if (!out || init < 0 || max <= 0 || init > max)
        return sce_error(K_EINVAL);
    Sema *s = sema_new(init, max, init, name);
    if (!s)
        return sce_error(K_ENOMEM);
    *out = s;
    return 0;
}
ORBIS_EXPORT("sceKernelCreateSema", libkernel, sema_create, implemented)

/* sceKernelWaitSema: waits for `need` (the remaining time back in *timeout_usec); ETIMEDOUT at the
 * deadline, ECANCELED when sceKernelCancelSema runs meanwhile, EINVAL when it is deleted. */
static ORBIS_ABI int32_t sema_wait(Sema *s, int need, uint32_t *timeout_usec)
{
    if (!sema_valid(s) || need <= 0 || need > s->max)
        return sce_error(K_EINVAL);
    uint64_t start = time_monotonic_ns();
    AcquireSRWLockExclusive(&s->lock);
    const uint32_t gen = s->cancel_gen;
    while (s->count < need) {
        DWORD wait = INFINITE;
        if (timeout_usec) {
            uint64_t spent = (time_monotonic_ns() - start) / 1000;
            if (spent >= *timeout_usec) {
                *timeout_usec = 0;
                ReleaseSRWLockExclusive(&s->lock);
                return sce_error(K_ETIMEDOUT);
            }
            wait = timeout_ms(*timeout_usec - spent);
        }
        ++s->waiters;
        exc_sleep(&s->cv, &s->lock, wait);
        --s->waiters;
        if (s->magic != SEMA_MAGIC) {
            ReleaseSRWLockExclusive(&s->lock);
            return sce_error(K_EINVAL);
        }
        if (s->cancel_gen != gen) {
            ReleaseSRWLockExclusive(&s->lock);
            return sce_error(K_ECANCELED);
        }
    }
    s->count -= need;
    ReleaseSRWLockExclusive(&s->lock);
    update_remaining(timeout_usec, start);
    return 0;
}
ORBIS_EXPORT("sceKernelWaitSema", libkernel, sema_wait, implemented)

/* sceKernelPollSema: takes `need` when available (EBUSY otherwise). */
static ORBIS_ABI int32_t sema_poll(Sema *s, int need)
{
    if (!sema_valid(s) || need <= 0)
        return sce_error(K_EINVAL);
    AcquireSRWLockExclusive(&s->lock);
    int ok = s->count >= need;
    if (ok)
        s->count -= need;
    ReleaseSRWLockExclusive(&s->lock);
    return ok ? 0 : sce_error(K_EBUSY);
}
ORBIS_EXPORT("sceKernelPollSema", libkernel, sema_poll, implemented)

/* sceKernelSignalSema: adds `count` (EINVAL past the maximum) and wakes the waiters. */
static ORBIS_ABI int32_t sema_signal(Sema *s, int count)
{
    if (!sema_valid(s) || count <= 0)
        return sce_error(K_EINVAL);
    AcquireSRWLockExclusive(&s->lock);
    if (s->count + count > s->max) {
        ReleaseSRWLockExclusive(&s->lock);
        return sce_error(K_EINVAL);
    }
    s->count += count;
    ReleaseSRWLockExclusive(&s->lock);
    WakeAllConditionVariable(&s->cv);
    return 0;
}
ORBIS_EXPORT("sceKernelSignalSema", libkernel, sema_signal, implemented)

/* orbisport (2026-11-16, Hollow Knight / Unity job system): wakes every waiter with ECANCELED and
 * sets the count to set_count (negative: back to the initial count). As a stub the main thread's
 * cancels woke nobody and Unity waited forever (no frames). */
static ORBIS_ABI int32_t sema_cancel(Sema *s, int set_count, int *num_waiters)
{
    if (!sema_valid(s) || set_count > s->max)
        return sce_error(K_EINVAL);
    AcquireSRWLockExclusive(&s->lock);
    if (num_waiters)
        *num_waiters = s->waiters;
    s->count = set_count < 0 ? s->init : set_count;
    ++s->cancel_gen;
    ReleaseSRWLockExclusive(&s->lock);
    WakeAllConditionVariable(&s->cv);
    return 0;
}
ORBIS_EXPORT("sceKernelCancelSema", libkernel, sema_cancel, implemented)

/* sceKernelDeleteSema: waiters wake and fail; the object is leaked on purpose (they may still read
 * it). */
static ORBIS_ABI int32_t sema_delete(Sema *s)
{
    if (!sema_valid(s))
        return sce_error(K_EINVAL);
    AcquireSRWLockExclusive(&s->lock);
    s->magic = 0;
    ReleaseSRWLockExclusive(&s->lock);
    WakeAllConditionVariable(&s->cv);
    return 0;
}
ORBIS_EXPORT("sceKernelDeleteSema", libkernel, sema_delete, implemented)

/* ---- POSIX semaphores (orbisport, 2026-10-31: Marvel's Spider-Man; as stubs sem_timedwait
 * returned at once, ~100 million times in 2 minutes, and nothing waited for its work) ----
 * sem_t is one pointer: the same object as a kernel semaphore. Errors return -1 and set errno. */

/* errno = e; -1. */
static int posix_fail(int e)
{
    *kernel_errno() = e;
    return -1;
}

/* The semaphore a sem_t holds, or NULL. */
static Sema *sem_get(Sema **slot)
{
    return slot && sema_valid(*slot) ? *slot : NULL;
}

/* sem_init: a semaphore holding `value` (up to SEM_VALUE_MAX); not shared between processes. */
static ORBIS_ABI int posix_sem_init(Sema **slot, int pshared, unsigned value)
{
    (void)pshared;
    if (!slot || value > SEM_VALUE_MAX)
        return posix_fail(K_EINVAL);
    Sema *s = sema_new((int)value, SEM_VALUE_MAX, 0, NULL);
    if (!s)
        return posix_fail(K_ENOMEM);
    *slot = s;
    return 0;
}
ORBIS_EXPORT("sem_init", libScePosix, posix_sem_init, implemented)

/* sem_destroy: as sceKernelDeleteSema; the sem_t is cleared. */
static ORBIS_ABI int posix_sem_destroy(Sema **slot)
{
    Sema *s = sem_get(slot);
    if (!s)
        return posix_fail(K_EINVAL);
    sema_delete(s);
    *slot = NULL;
    return 0;
}
ORBIS_EXPORT("sem_destroy", libScePosix, posix_sem_destroy, implemented)

/* Takes one, waiting at most `usec` (NO_TIMEOUT: no limit). An errno (ETIMEDOUT, or EINVAL when
 * destroyed meanwhile), or 0. */
static int sem_take(Sema *s, uint64_t usec)
{
    uint64_t start = time_monotonic_ns();
    AcquireSRWLockExclusive(&s->lock);
    while (s->count < 1) {
        DWORD wait = INFINITE;
        if (usec != NO_TIMEOUT) {
            uint64_t spent = (time_monotonic_ns() - start) / 1000;
            if (spent >= usec) {
                ReleaseSRWLockExclusive(&s->lock);
                return K_ETIMEDOUT;
            }
            wait = timeout_ms(usec - spent);
        }
        exc_sleep(&s->cv, &s->lock, wait);
        if (s->magic != SEMA_MAGIC) {
            ReleaseSRWLockExclusive(&s->lock);
            return K_EINVAL;
        }
    }
    s->count--;
    ReleaseSRWLockExclusive(&s->lock);
    return 0;
}

/* sem_wait. */
static ORBIS_ABI int posix_sem_wait(Sema **slot)
{
    Sema *s = sem_get(slot);
    if (!s)
        return posix_fail(K_EINVAL);
    int e = sem_take(s, NO_TIMEOUT);
    return e ? posix_fail(e) : 0;
}
ORBIS_EXPORT("sem_wait", libScePosix, posix_sem_wait, implemented)

/* sem_trywait (EAGAIN when none is available). */
static ORBIS_ABI int posix_sem_trywait(Sema **slot)
{
    Sema *s = sem_get(slot);
    if (!s)
        return posix_fail(K_EINVAL);
    AcquireSRWLockExclusive(&s->lock);
    int ok = s->count > 0;
    if (ok)
        s->count--;
    ReleaseSRWLockExclusive(&s->lock);
    return ok ? 0 : posix_fail(K_EAGAIN);
}
ORBIS_EXPORT("sem_trywait", libScePosix, posix_sem_trywait, implemented)

/* sem_timedwait: an absolute Unix-time deadline. */
static ORBIS_ABI int posix_sem_timedwait(Sema **slot, const GuestTimespec *abstime)
{
    Sema *s = sem_get(slot);
    if (!s)
        return posix_fail(K_EINVAL);
    uint64_t usec;
    int e = abstime_to_usec(abstime, &usec);
    if (e)
        return posix_fail(e);
    e = sem_take(s, usec);
    return e ? posix_fail(e) : 0;
}
ORBIS_EXPORT("sem_timedwait", libScePosix, posix_sem_timedwait, implemented)

/* sem_post: adds one (EAGAIN at SEM_VALUE_MAX) and wakes one waiter. */
static ORBIS_ABI int posix_sem_post(Sema **slot)
{
    Sema *s = sem_get(slot);
    if (!s)
        return posix_fail(K_EINVAL);
    AcquireSRWLockExclusive(&s->lock);
    if (s->count == SEM_VALUE_MAX) {
        ReleaseSRWLockExclusive(&s->lock);
        return posix_fail(K_EAGAIN);
    }
    s->count++;
    ReleaseSRWLockExclusive(&s->lock);
    WakeConditionVariable(&s->cv);
    return 0;
}
ORBIS_EXPORT("sem_post", libScePosix, posix_sem_post, implemented)

/* sem_getvalue. */
static ORBIS_ABI int posix_sem_getvalue(Sema **slot, int *value)
{
    Sema *s = sem_get(slot);
    if (!s || !value)
        return posix_fail(K_EINVAL);
    AcquireSRWLockShared(&s->lock);
    *value = s->count;
    ReleaseSRWLockShared(&s->lock);
    return 0;
}
ORBIS_EXPORT("sem_getvalue", libScePosix, posix_sem_getvalue, implemented)

/* ---- kernel event flags (orbisport, 2026-10-26: inFamous Second Son imports them; as stubs a
 * wait returned at once and threads ran ahead of the work they wait for) ----
 * A 64-bit pattern. Set ORs bits in, Clear ANDs with its argument (as the PS4 does), Wait blocks
 * until all (AND) or any (OR) of its bits are set, then optionally clears all bits (CLEAR_ALL) or
 * its own bits (CLEAR_PAT) and reports the pattern it saw. */
#define EVF_WAITMODE_AND       0x01
#define EVF_WAITMODE_OR        0x02
#define EVF_WAITMODE_CLEAR_ALL 0x10
#define EVF_WAITMODE_CLEAR_PAT 0x20

/* An event flag. */
typedef struct {
    uint32_t magic;
    SRWLOCK lock;
    CONDITION_VARIABLE cv;
    uint64_t pattern;
    uint32_t attr;
    int waiters;
    char name[32];
} EventFlag;

/* 1 when `e` is a live event flag. */
static int evf_valid(const EventFlag *e)
{
    return e && e->magic == EVF_MAGIC;
}

/* sceKernelCreateEventFlag: the initial pattern `init` (options ignored). */
static ORBIS_ABI int32_t evf_create(EventFlag **out, const char *name, uint32_t attr, uint64_t init,
                                    const void *opt)
{
    (void)opt;
    if (!out)
        return sce_error(K_EINVAL);
    EventFlag *e = calloc(1, sizeof(EventFlag));
    if (!e)
        return sce_error(K_ENOMEM);
    e->magic = EVF_MAGIC;
    InitializeSRWLock(&e->lock);
    InitializeConditionVariable(&e->cv);
    e->pattern = init;
    e->attr = attr;
    if (name)
        snprintf(e->name, sizeof(e->name), "%s", name);
    *out = e;
    return 0;
}
ORBIS_EXPORT("sceKernelCreateEventFlag", libkernel, evf_create, implemented)

/* 1 when the pattern satisfies a wait: all of `bits` (AND) or any of them (OR). */
static int evf_satisfied(uint64_t pattern, uint64_t bits, uint32_t mode)
{
    return (mode & EVF_WAITMODE_AND) ? (pattern & bits) == bits : (pattern & bits) != 0;
}

/* A satisfied wait: the pattern seen into *result, then the clear its mode asks for. */
static void evf_consume(EventFlag *e, uint64_t bits, uint32_t mode, uint64_t *result)
{
    if (result)
        *result = e->pattern;
    if (mode & EVF_WAITMODE_CLEAR_ALL)
        e->pattern = 0;
    else if (mode & EVF_WAITMODE_CLEAR_PAT)
        e->pattern &= ~bits;
}

/* sceKernelWaitEventFlag: waits until the pattern satisfies `bits` and `mode` (exactly one of AND
 * and OR), the remaining time back in *timeout_usec; at the deadline ETIMEDOUT with the pattern
 * seen; EINVAL when the flag is deleted meanwhile. */
static ORBIS_ABI int32_t evf_wait(EventFlag *e, uint64_t bits, uint32_t mode, uint64_t *result,
                                  uint32_t *timeout_usec)
{
    if (!evf_valid(e) || !bits || !(mode & (EVF_WAITMODE_AND | EVF_WAITMODE_OR)) ||
        (mode & EVF_WAITMODE_AND && mode & EVF_WAITMODE_OR))
        return sce_error(K_EINVAL);
    uint64_t start = time_monotonic_ns();
    AcquireSRWLockExclusive(&e->lock);
    e->waiters++;
    while (!evf_satisfied(e->pattern, bits, mode)) {
        DWORD wait = INFINITE;
        if (timeout_usec) {
            uint64_t spent = (time_monotonic_ns() - start) / 1000;
            if (spent >= *timeout_usec) {
                *timeout_usec = 0;
                if (result)
                    *result = e->pattern;
                e->waiters--;
                ReleaseSRWLockExclusive(&e->lock);
                return sce_error(K_ETIMEDOUT);
            }
            wait = timeout_ms(*timeout_usec - spent);
        }
        exc_sleep(&e->cv, &e->lock, wait);
        if (e->magic != EVF_MAGIC) {
            ReleaseSRWLockExclusive(&e->lock);
            return sce_error(K_EINVAL);
        }
    }
    e->waiters--;
    evf_consume(e, bits, mode, result);
    ReleaseSRWLockExclusive(&e->lock);
    update_remaining(timeout_usec, start);
    return 0;
}
ORBIS_EXPORT("sceKernelWaitEventFlag", libkernel, evf_wait, implemented)

/* sceKernelPollEventFlag: as a wait that does not block (EBUSY with the pattern seen). */
static ORBIS_ABI int32_t evf_poll(EventFlag *e, uint64_t bits, uint32_t mode, uint64_t *result)
{
    if (!evf_valid(e) || !bits || !(mode & (EVF_WAITMODE_AND | EVF_WAITMODE_OR)))
        return sce_error(K_EINVAL);
    AcquireSRWLockExclusive(&e->lock);
    const int ok = evf_satisfied(e->pattern, bits, mode);
    if (ok)
        evf_consume(e, bits, mode, result);
    else if (result)
        *result = e->pattern;
    ReleaseSRWLockExclusive(&e->lock);
    return ok ? 0 : sce_error(K_EBUSY);
}
ORBIS_EXPORT("sceKernelPollEventFlag", libkernel, evf_poll, implemented)

/* sceKernelSetEventFlag: ORs `bits` in and wakes the waiters. */
static ORBIS_ABI int32_t evf_set(EventFlag *e, uint64_t bits)
{
    if (!evf_valid(e))
        return sce_error(K_EINVAL);
    AcquireSRWLockExclusive(&e->lock);
    e->pattern |= bits;
    ReleaseSRWLockExclusive(&e->lock);
    WakeAllConditionVariable(&e->cv);
    return 0;
}
ORBIS_EXPORT("sceKernelSetEventFlag", libkernel, evf_set, implemented)

/* sceKernelClearEventFlag: ANDs the pattern with `bits`. */
static ORBIS_ABI int32_t evf_clear(EventFlag *e, uint64_t bits)
{
    if (!evf_valid(e))
        return sce_error(K_EINVAL);
    AcquireSRWLockExclusive(&e->lock);
    e->pattern &= bits;
    ReleaseSRWLockExclusive(&e->lock);
    return 0;
}
ORBIS_EXPORT("sceKernelClearEventFlag", libkernel, evf_clear, implemented)

/* sceKernelCancelEventFlag: sets the pattern and wakes the waiters (they re-check; not failed). */
static ORBIS_ABI int32_t evf_cancel(EventFlag *e, uint64_t pattern, int *waiting)
{
    if (!evf_valid(e))
        return sce_error(K_EINVAL);
    AcquireSRWLockExclusive(&e->lock);
    if (waiting)
        *waiting = e->waiters;
    e->pattern = pattern;
    ReleaseSRWLockExclusive(&e->lock);
    WakeAllConditionVariable(&e->cv);
    return 0;
}
ORBIS_EXPORT("sceKernelCancelEventFlag", libkernel, evf_cancel, partial)

/* sceKernelDeleteEventFlag: waiters wake and fail; leaked on purpose, as for semaphores. */
static ORBIS_ABI int32_t evf_delete(EventFlag *e)
{
    if (!evf_valid(e))
        return sce_error(K_EINVAL);
    AcquireSRWLockExclusive(&e->lock);
    e->magic = 0;
    ReleaseSRWLockExclusive(&e->lock);
    WakeAllConditionVariable(&e->cv);
    return 0;
}
ORBIS_EXPORT("sceKernelDeleteEventFlag", libkernel, evf_delete, implemented)
