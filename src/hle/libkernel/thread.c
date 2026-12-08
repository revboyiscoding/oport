// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* libkernel: guest threads (scePthread* and POSIX pthread_*), attributes, keys, once.
 *
 * Each guest thread is a host thread with a fully committed stack (guest code has no stack
 * probes, so it would skip Windows' guard page) and its own TCB/static TLS. ScePthread
 * handles are pointers to GuestThread records. Priorities and affinities are recorded and
 * reported back but not applied: PS4 core numbers mean nothing on a PC.
 * Windows only for now (POSIX host support comes with the Linux build). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include "kthread.h"
#include "loader/module.h"
#include "loader/patch_engine.h"
#include "runtime/runtime.h"

ORBIS_ORIGIN("own")

/* Record markers: 'THRD' and 'ATTR'. */
#define THREAD_MAGIC 0x54485244u
#define ATTR_MAGIC   0x41545452u
/* Smallest stack committed: HLE code (printf, drivers) runs on guest stacks too. */
#define MIN_STACK (1u << 20)
/* Defaults of a thread and an attribute object: priority 700, SCHED_FIFO, the seven game cores,
 * 64 KiB of stack, explicit scheduling (inherit 4). */
#define DEFAULT_PRIO     700
#define DEFAULT_POLICY   1
#define DEFAULT_AFFINITY 0x7f
#define DEFAULT_STACK    0x10000
#define DEFAULT_INHERIT  4
/* FreeBSD scheduling policies with a priority range, and that range. */
#define GUEST_SCHED_FIFO 1
#define GUEST_SCHED_RR   3
#define GUEST_PRIO_MAX   767
#define GUEST_PRIO_MIN   256
/* Length of a thread name buffer (scePthreadGetname). */
#define THREAD_NAME_LENGTH 32
/* Rounds of key destructors at thread exit (values set by destructors run again). */
#define KEY_DESTRUCTOR_ROUNDS 4

/* A thread attribute object (ScePthreadAttr points at one). */
typedef struct {
    uint32_t magic;
    int detached, policy, prio, inherit;
    uint64_t stack_size, affinity;
    /* Lowest stack address; filled by scePthreadAttrGet. */
    uint64_t stack_addr;
} ThreadAttr;

/* The attribute fields the shared setter writes. */
typedef enum {
    ATTR_DETACHED,
    ATTR_INHERIT,
    ATTR_POLICY,
    ATTR_PRIO,
    ATTR_STACK_SIZE,
    ATTR_AFFINITY
} AttrField;

/* A thread-specific data destructor (guest code). */
typedef ORBIS_ABI void (*KeyDestructor)(void *);

/* Guards the key table. */
static SRWLOCK registry_lock = SRWLOCK_INIT;
static _Thread_local GuestThread *current;
static KeyDestructor key_destructors[KEYS_MAX];
static uint8_t key_used[KEYS_MAX];
/* Threads created so far. */
static volatile LONG created_count;

/* orbisport 2026-11-06: for the per-frame CSV (TLOU spawns a 'DCLoader' thread per stream request). */
uint64_t runtime_threads_created(void)
{
    return (uint64_t)created_count;
}

/* A new thread record with the default attributes; STOP (exit 21) when out of memory. */
static GuestThread *new_record(void)
{
    GuestThread *t = calloc(1, sizeof(GuestThread));
    if (!t) {
        fputs("STOP: out of memory for a thread\n", stdout);
        exit(21);
    }
    t->magic = THREAD_MAGIC;
    t->prio = DEFAULT_PRIO;
    t->policy = DEFAULT_POLICY;
    t->affinity = DEFAULT_AFFINITY;
    return t;
}

/* Names the calling host thread (SetThreadDescription, when the system has it). */
static void name_host_thread(const char *name)
{
    typedef HRESULT(WINAPI * SetDescription)(HANDLE, PCWSTR);
    static SetDescription set;
    static int looked;
    if (!looked) {
        looked = 1;
        set = (SetDescription)(void *)GetProcAddress(GetModuleHandleA("kernel32.dll"),
                                                     "SetThreadDescription");
    }
    if (!set || !name)
        return;
    wchar_t wide[64];
    MultiByteToWideChar(CP_UTF8, 0, name, -1, wide, 64);
    set(GetCurrentThread(), wide);
}

/* Makes `t` the calling host thread's guest thread: TCB and TLS, and its host stack range. */
static void attach(GuestThread *t)
{
    current = t;
    t->host_id = GetCurrentThreadId();
    t->tcb = tls_attach_thread(t);
    NT_TIB *tib = (NT_TIB *)NtCurrentTeb();
    t->thread_stack_base = (uint64_t)(uintptr_t)tib->StackBase;
    t->thread_stack_limit = (uint64_t)(uintptr_t)tib->StackLimit;
}

/* A host thread calling into guest code gets a record named "host" on first use. */
__attribute__((noinline)) GuestThread *thread_current(void)
{
    if (!current) {
        GuestThread *t = new_record();
        snprintf(t->name, sizeof(t->name), "host");
        attach(t);
    }
    return current;
}

void thread_attach_main(void)
{
    GuestThread *t = new_record();
    snprintf(t->name, sizeof(t->name), "main");
    t->is_main = 1;
    attach(t);
    name_host_thread("guest main");
}

/* The thread record a handle points at, or NULL when it is not one. */
static GuestThread *valid_thread(void *handle)
{
    GuestThread *t = handle;
    return t && t->magic == THREAD_MAGIC ? t : NULL;
}

/* Runs the destructors of the thread's non-NULL key values, up to KEY_DESTRUCTOR_ROUNDS rounds. */
static void run_key_destructors(GuestThread *t)
{
    for (int round = 0; round < KEY_DESTRUCTOR_ROUNDS; ++round) {
        int any = 0;
        for (int k = 0; k < KEYS_MAX; ++k) {
            void *value = t->specific[k];
            if (value && key_used[k] && key_destructors[k]) {
                t->specific[k] = NULL;
                key_destructors[k](value);
                any = 1;
            }
        }
        if (!any)
            break;
    }
}

/* The thread ends with `result`: its key destructors run, then it is marked finished. */
static void finish(GuestThread *t, void *result)
{
    t->result = result;
    run_key_destructors(t);
    t->finished = 1;
}

/* PS4 priorities run from 256 (highest) to 767 (lowest). Job workers spin for work; on a PC with
 * as many hardware threads as the PS4 has cores they starve the GPU command processor, which is
 * our bottleneck. So the lowest guest priorities run below normal, and the game's high-priority
 * threads (sound, I/O: under 400) above normal so audio does not starve. Applied at creation;
 * later scePthreadSetprio calls stay recorded only. Adapted from SpartanPort's runtime_thread.c
 * (GoW3's spinning "WorkerThread"s: GPU 17% -> 72% busy); here by priority, not by name. */
enum {
    HIGH_GUEST_PRIO = 400,
    LOW_GUEST_PRIO = 760
};

/* orbisport (2026-11-07): ORBIS_JOB_WORKER_PRIO=below (default) | normal. The demotion above dates
 * from when the GPU command thread was the bottleneck; in TLOU it now waits ~69% of the time and
 * the job workers are the critical path (run 143341), below ~10 normal/above-normal emulator
 * threads, and their write faults take 5-13 ms each (pre-empted while holding page locks?).
 * "normal" leaves the low-priority guest threads at normal for the A/B. */
static int keep_workers_normal(void)
{
    static int value = -1;
    if (value < 0) {
        const char *env = getenv("ORBIS_JOB_WORKER_PRIO");
        value = env && strcmp(env, "normal") == 0;
        printf("Thread: low-priority guest threads (job workers) at %s priority "
               "(ORBIS_JOB_WORKER_PRIO)\n",
               value ? "normal" : "below-normal");
    }
    return value;
}

/* The calling host thread's priority from the guest priority (see HIGH_GUEST_PRIO above);
 * "WorkerThread"s count as low. */
static void set_host_priority(const GuestThread *t)
{
    int lower = t->prio >= LOW_GUEST_PRIO || strstr(t->name, "WorkerThread") != NULL;
    int higher = !lower && t->prio < HIGH_GUEST_PRIO;
    if (lower && keep_workers_normal())
        return;
    if (!lower && !higher)
        return;
    if (!SetThreadPriority(GetCurrentThread(),
                           lower ? THREAD_PRIORITY_BELOW_NORMAL : THREAD_PRIORITY_ABOVE_NORMAL))
        printf("Thread: cannot change the priority of '%s' (%lu)\n", t->name, GetLastError());
}

/* A new guest thread's host entry: attach, name, priority, then the guest entry point. */
static DWORD WINAPI thread_start(LPVOID param)
{
    GuestThread *t = param;
    attach(t);
    name_host_thread(t->name);
    set_host_priority(t);
    void *result = t->entry(t->argument);
    finish(t, result);
    return 0;
}

/* ---- attributes ---- */

/* The attribute object a slot points at, or NULL when it is not one. */
static ThreadAttr *attr_of(void *slot)
{
    ThreadAttr *a = slot ? *(ThreadAttr **)slot : NULL;
    return a && a->magic == ATTR_MAGIC ? a : NULL;
}

/* A new attribute object with the defaults into *slot. An errno, or 0. */
static int attr_init(ThreadAttr **slot)
{
    if (!slot)
        return K_EINVAL;
    ThreadAttr *a = calloc(1, sizeof(ThreadAttr));
    if (!a)
        return K_ENOMEM;
    *a = (ThreadAttr){
        ATTR_MAGIC,       0, DEFAULT_POLICY, DEFAULT_PRIO, DEFAULT_INHERIT, DEFAULT_STACK,
        DEFAULT_AFFINITY, 0};
    *slot = a;
    return 0;
}

/* scePthreadAttrInit. */
static ORBIS_ABI int32_t sce_attr_init(ThreadAttr **slot)
{
    return sce_error(attr_init(slot));
}
ORBIS_EXPORT("scePthreadAttrInit", libkernel, sce_attr_init, implemented)

/* pthread_attr_init. */
static ORBIS_ABI int posix_attr_init(ThreadAttr **slot)
{
    return attr_init(slot);
}
ORBIS_EXPORT("pthread_attr_init", libScePosix, posix_attr_init, implemented)

/* Frees the attribute object in *slot. An errno, or 0. */
static int attr_destroy(ThreadAttr **slot)
{
    ThreadAttr *a = attr_of(slot);
    if (!a)
        return K_EINVAL;
    a->magic = 0;
    free(a);
    *slot = NULL;
    return 0;
}

/* scePthreadAttrDestroy. */
static ORBIS_ABI int32_t sce_attr_destroy(ThreadAttr **slot)
{
    return sce_error(attr_destroy(slot));
}
ORBIS_EXPORT("scePthreadAttrDestroy", libkernel, sce_attr_destroy, implemented)

/* pthread_attr_destroy. */
static ORBIS_ABI int posix_attr_destroy(ThreadAttr **slot)
{
    return attr_destroy(slot);
}
ORBIS_EXPORT("pthread_attr_destroy", libScePosix, posix_attr_destroy, implemented)

/* Sets one field of the attribute object in *slot. An errno, or 0. */
static int attr_set(ThreadAttr **slot, AttrField field, uint64_t value)
{
    ThreadAttr *a = attr_of(slot);
    if (!a)
        return K_EINVAL;
    switch (field) {
    case ATTR_DETACHED:
        a->detached = (int)value;
        break;
    case ATTR_INHERIT:
        a->inherit = (int)value;
        break;
    case ATTR_POLICY:
        a->policy = (int)value;
        break;
    case ATTR_PRIO:
        a->prio = (int)value;
        break;
    case ATTR_STACK_SIZE:
        a->stack_size = value;
        break;
    case ATTR_AFFINITY:
        a->affinity = value;
        break;
    }
    return 0;
}

/* Sets the priority from a scheduling parameter (its first int). An errno, or 0. */
static int attr_set_schedparam(ThreadAttr **slot, const int *param)
{
    if (!attr_of(slot) || !param)
        return K_EINVAL;
    return attr_set(slot, ATTR_PRIO, (uint64_t)(int64_t)*param);
}

/* scePthreadAttrSetdetachstate. */
static ORBIS_ABI int32_t sce_set_detached(ThreadAttr **s, int v)
{
    return sce_error(attr_set(s, ATTR_DETACHED, (uint64_t)(int64_t)v));
}
ORBIS_EXPORT("scePthreadAttrSetdetachstate", libkernel, sce_set_detached, implemented)

/* scePthreadAttrSetinheritsched. */
static ORBIS_ABI int32_t sce_set_inherit(ThreadAttr **s, int v)
{
    return sce_error(attr_set(s, ATTR_INHERIT, (uint64_t)(int64_t)v));
}
ORBIS_EXPORT("scePthreadAttrSetinheritsched", libkernel, sce_set_inherit, implemented)

/* scePthreadAttrSetschedpolicy. */
static ORBIS_ABI int32_t sce_set_policy(ThreadAttr **s, int v)
{
    return sce_error(attr_set(s, ATTR_POLICY, (uint64_t)(int64_t)v));
}
ORBIS_EXPORT("scePthreadAttrSetschedpolicy", libkernel, sce_set_policy, implemented)

/* scePthreadAttrSetstacksize. */
static ORBIS_ABI int32_t sce_set_stacksize(ThreadAttr **s, uint64_t v)
{
    return sce_error(attr_set(s, ATTR_STACK_SIZE, v));
}
ORBIS_EXPORT("scePthreadAttrSetstacksize", libkernel, sce_set_stacksize, implemented)

/* scePthreadAttrSetaffinity. */
static ORBIS_ABI int32_t sce_set_affinity(ThreadAttr **s, uint64_t v)
{
    return sce_error(attr_set(s, ATTR_AFFINITY, v));
}
ORBIS_EXPORT("scePthreadAttrSetaffinity", libkernel, sce_set_affinity, implemented)

/* scePthreadAttrSetschedparam. */
static ORBIS_ABI int32_t sce_attr_set_schedparam(ThreadAttr **slot, const int *param)
{
    return sce_error(attr_set_schedparam(slot, param));
}
ORBIS_EXPORT("scePthreadAttrSetschedparam", libkernel, sce_attr_set_schedparam, implemented)

/* pthread_attr_setdetachstate. */
static ORBIS_ABI int posix_attr_set_detach(ThreadAttr **slot, int state)
{
    return attr_set(slot, ATTR_DETACHED, (uint64_t)(int64_t)state);
}
ORBIS_EXPORT("pthread_attr_setdetachstate", libScePosix, posix_attr_set_detach, implemented)

/* pthread_attr_setstacksize. */
static ORBIS_ABI int posix_attr_set_stacksize(ThreadAttr **s, uint64_t v)
{
    return attr_set(s, ATTR_STACK_SIZE, v);
}
ORBIS_EXPORT("pthread_attr_setstacksize", libScePosix, posix_attr_set_stacksize, implemented)

/* pthread_attr_setschedparam. */
static ORBIS_ABI int posix_attr_set_schedparam(ThreadAttr **slot, const int *param)
{
    return attr_set_schedparam(slot, param);
}
ORBIS_EXPORT("pthread_attr_setschedparam", libScePosix, posix_attr_set_schedparam, implemented)

/* scePthreadAttrGetdetachstate. */
static ORBIS_ABI int32_t sce_attr_get_detach(ThreadAttr **slot, int *out)
{
    ThreadAttr *a = attr_of(slot);
    if (!a || !out)
        return sce_error(K_EINVAL);
    *out = a->detached;
    return 0;
}
ORBIS_EXPORT("scePthreadAttrGetdetachstate", libkernel, sce_attr_get_detach, implemented)

/* orbisport: getters inFamous Second Son reads back (as stubs the outputs stayed uninitialized).
 * scePthreadAttrGetaffinity. */
static ORBIS_ABI int32_t sce_attr_get_affinity(ThreadAttr **slot, uint64_t *out)
{
    ThreadAttr *a = attr_of(slot);
    if (!a || !out)
        return sce_error(K_EINVAL);
    *out = a->affinity;
    return 0;
}
ORBIS_EXPORT("scePthreadAttrGetaffinity", libkernel, sce_attr_get_affinity, implemented)

/* scePthreadAttrGetschedparam: the priority. */
static ORBIS_ABI int32_t sce_attr_get_schedparam(ThreadAttr **slot, int *param)
{
    ThreadAttr *a = attr_of(slot);
    if (!a || !param)
        return sce_error(K_EINVAL);
    *param = a->prio;
    return 0;
}
ORBIS_EXPORT("scePthreadAttrGetschedparam", libkernel, sce_attr_get_schedparam, implemented)

/* The stack of `t` into `a`: for the calling thread its host stack (the size from the stack when
 * the record has none); for another thread its recorded stack limit, when known. */
static void fill_attr_stack(ThreadAttr *a, const GuestThread *t)
{
    a->stack_addr = 0;
    if (t == thread_current()) {
        NT_TIB *tib = (NT_TIB *)NtCurrentTeb();
        uint64_t base = (uint64_t)(uintptr_t)tib->StackBase;
        if (!a->stack_size)
            a->stack_size = base - (uint64_t)(uintptr_t)tib->StackLimit;
        a->stack_addr = base - a->stack_size;
    } else if (t->thread_stack_limit) {
        a->stack_addr = t->thread_stack_limit;
    }
}

/* scePthreadAttrGet: attributes of a running thread, into a fresh attribute object (or the one
 * *slot already holds). */
static ORBIS_ABI int32_t sce_attr_get(GuestThread *thread, ThreadAttr **slot)
{
    GuestThread *t = valid_thread(thread);
    if (!t || !slot)
        return sce_error(K_EINVAL);
    if (!attr_of(slot)) {
        int e = attr_init(slot);
        if (e)
            return sce_error(e);
    }
    ThreadAttr *a = *slot;
    a->detached = t->detached;
    a->prio = t->prio;
    a->policy = t->policy;
    a->affinity = t->affinity;
    a->stack_size = t->stack_size;
    fill_attr_stack(a, t);
    return 0;
}
ORBIS_EXPORT("scePthreadAttrGet", libkernel, sce_attr_get, implemented)

/* orbisport (2026-11-02, Days Gone): stack of an attribute filled by scePthreadAttrGet
 * (address 0 when unknown, i.e. another thread without a recorded stack). */
static ORBIS_ABI int32_t sce_attr_get_stack(ThreadAttr **slot, void **addr, uint64_t *size)
{
    ThreadAttr *a = attr_of(slot);
    if (!a || !addr || !size)
        return sce_error(K_EINVAL);
    *addr = (void *)(uintptr_t)a->stack_addr;
    *size = a->stack_size;
    return 0;
}
ORBIS_EXPORT("scePthreadAttrGetstack", libkernel, sce_attr_get_stack, implemented)

/* orbisport (2026-11-16, Hollow Knight / il2cpp GC): the two halves of scePthreadAttrGetstack.
 * scePthreadAttrGetstackaddr. */
static ORBIS_ABI int32_t sce_attr_get_stackaddr(ThreadAttr **slot, void **addr)
{
    ThreadAttr *a = attr_of(slot);
    if (!a || !addr)
        return sce_error(K_EINVAL);
    *addr = (void *)(uintptr_t)a->stack_addr;
    return 0;
}
ORBIS_EXPORT("scePthreadAttrGetstackaddr", libkernel, sce_attr_get_stackaddr, implemented)

/* scePthreadAttrGetstacksize. */
static ORBIS_ABI int32_t sce_attr_get_stacksize(ThreadAttr **slot, uint64_t *size)
{
    ThreadAttr *a = attr_of(slot);
    if (!a || !size)
        return sce_error(K_EINVAL);
    *size = a->stack_size;
    return 0;
}
ORBIS_EXPORT("scePthreadAttrGetstacksize", libkernel, sce_attr_get_stacksize, implemented)

/* ---- create / join / exit ---- */

/* The attributes of a new thread: from `a`, or the defaults without one. */
static void apply_create_attr(GuestThread *t, const ThreadAttr *a)
{
    t->detached = a ? a->detached : 0;
    t->prio = a ? a->prio : DEFAULT_PRIO;
    t->policy = a ? a->policy : DEFAULT_POLICY;
    t->affinity = a ? a->affinity : DEFAULT_AFFINITY;
    t->stack_size = a && a->stack_size ? a->stack_size : DEFAULT_STACK;
}

/* Creates a guest thread suspended, with its stack fully committed (at least MIN_STACK); the
 * handle is published in *out before it runs (it may use its own handle at once). An errno, or 0. */
static int create(GuestThread **out, ThreadAttr **attr_slot, GuestThreadEntry entry, void *arg,
                  const char *name)
{
    if (!out || !entry)
        return K_EINVAL;
    GuestThread *t = new_record();
    t->entry = entry;
    t->argument = arg;
    apply_create_attr(t, attr_of(attr_slot));
    snprintf(t->name, sizeof(t->name), "%s", name ? name : "thread");
    uint64_t commit = t->stack_size < MIN_STACK ? MIN_STACK : t->stack_size;
    DWORD id;
    HANDLE h = CreateThread(NULL, (SIZE_T)commit, thread_start, t, CREATE_SUSPENDED, &id);
    if (!h) {
        free(t);
        return K_EAGAIN;
    }
    t->host_handle = h;
    *out = t;
    InterlockedIncrement(&created_count);
    patches_on_thread_created(t->name);
    printf("Thread: created '%s' (stack %llu KiB, prio %d)\n", t->name,
           (unsigned long long)(commit >> 10), t->prio);
    ResumeThread(h);
    return 0;
}

/* scePthreadCreate. */
static ORBIS_ABI int32_t sce_create(GuestThread **out, ThreadAttr **attr, GuestThreadEntry entry,
                                    void *arg, const char *name)
{
    return sce_error(create(out, attr, entry, arg, name));
}
ORBIS_EXPORT("scePthreadCreate", libkernel, sce_create, implemented)

/* pthread_create: named "pthread". */
static ORBIS_ABI int posix_create(GuestThread **out, ThreadAttr **attr, GuestThreadEntry entry,
                                  void *arg)
{
    return create(out, attr, entry, arg, "pthread");
}
ORBIS_EXPORT("pthread_create", libScePosix, posix_create, implemented)

/* orbisport: the named POSIX variant (inFamous Second Son); as a stub no thread was started. */
static ORBIS_ABI int posix_create_name(GuestThread **out, ThreadAttr **attr, GuestThreadEntry entry,
                                       void *arg, const char *name)
{
    return create(out, attr, entry, arg, name ? name : "pthread");
}
ORBIS_EXPORT("pthread_create_name_np", libScePosix, posix_create_name, implemented)

/* Waits for a joinable thread to end, then frees it; its result into *result. An errno, or 0. */
static int join(GuestThread *thread, void **result)
{
    GuestThread *t = valid_thread(thread);
    if (!t || t->is_main)
        return K_ESRCH;
    if (t == thread_current())
        return K_EDEADLK;
    if (t->detached)
        return K_EINVAL;
    WaitForSingleObject(t->host_handle, INFINITE);
    if (result)
        *result = t->result;
    CloseHandle(t->host_handle);
    t->magic = 0;
    free(t);
    return 0;
}

/* scePthreadJoin. */
static ORBIS_ABI int32_t sce_join(GuestThread *t, void **result)
{
    return sce_error(join(t, result));
}
ORBIS_EXPORT("scePthreadJoin", libkernel, sce_join, implemented)

/* pthread_join. */
static ORBIS_ABI int posix_join(GuestThread *t, void **result)
{
    return join(t, result);
}
ORBIS_EXPORT("pthread_join", libScePosix, posix_join, implemented)

/* Marks a thread detached. An errno, or 0. */
static int detach(GuestThread *thread)
{
    GuestThread *t = valid_thread(thread);
    if (!t)
        return K_ESRCH;
    t->detached = 1;
    return 0;
}

/* scePthreadDetach. */
static ORBIS_ABI int32_t sce_detach(GuestThread *thread)
{
    return sce_error(detach(thread));
}
ORBIS_EXPORT("scePthreadDetach", libkernel, sce_detach, implemented)

/* pthread_detach. */
static ORBIS_ABI int posix_detach(GuestThread *thread)
{
    return detach(thread);
}
ORBIS_EXPORT("pthread_detach", libkernel, posix_detach, implemented)

/* The host thread id. */
static ORBIS_ABI uint64_t sce_pthread_getthreadid(void)
{
    return (uint64_t)GetCurrentThreadId();
}
ORBIS_EXPORT("scePthreadGetthreadid", libkernel, sce_pthread_getthreadid, implemented)
ORBIS_EXPORT("pthread_getthreadid_np", libkernel, sce_pthread_getthreadid, implemented)

/* Ends the calling thread with `result` (no unwinding needed: guest frames hold nothing the host
 * owns); the main thread ends the process with the trace report. */
static ORBIS_ABI __attribute__((noreturn)) void sce_exit(void *result)
{
    GuestThread *t = thread_current();
    if (t->is_main) {
        trace_report("main thread called scePthreadExit");
        fflush(stdout);
        exit(0);
    }
    finish(t, result);
    ExitThread(0);
}
ORBIS_EXPORT("scePthreadExit", libkernel, sce_exit, implemented)
ORBIS_EXPORT("pthread_exit", libScePosix, sce_exit, implemented)

/* The calling thread's handle. */
static ORBIS_ABI GuestThread *self(void)
{
    return thread_current();
}
ORBIS_EXPORT("scePthreadSelf", libkernel, self, implemented)
ORBIS_EXPORT("pthread_self", libScePosix, self, implemented)

/* 1 when two handles are the same thread. */
static ORBIS_ABI int equal(GuestThread *a, GuestThread *b)
{
    return a == b;
}
ORBIS_EXPORT("scePthreadEqual", libkernel, equal, implemented)
/* orbisport (2026-11-16, Hollow Knight): as a stub pthread_equal(self, self) returned 0 and il2cpp
 * aborted in libc (main-thread check). */
ORBIS_EXPORT("pthread_equal", libScePosix, equal, implemented)

/* orbisport (2026-11-16, Hollow Knight): running thread's policy/priority (recorded, not applied). */
static ORBIS_ABI int32_t sce_get_schedparam(GuestThread *thread, int *policy, int *param)
{
    GuestThread *t = valid_thread(thread);
    if (!t || !policy || !param)
        return sce_error(K_EINVAL);
    *policy = t->policy;
    *param = t->prio;
    return 0;
}
ORBIS_EXPORT("scePthreadGetschedparam", libkernel, sce_get_schedparam, implemented)

/* scePthreadSetschedparam: records the policy and priority. */
static ORBIS_ABI int32_t sce_set_schedparam(GuestThread *thread, int policy, const int *param)
{
    GuestThread *t = valid_thread(thread);
    if (!t || !param)
        return sce_error(K_EINVAL);
    t->policy = policy;
    t->prio = *param;
    return 0;
}
ORBIS_EXPORT("scePthreadSetschedparam", libkernel, sce_set_schedparam, implemented)

/* ---- exceptions raised at a thread (POSIX-signal-like) ----
 * orbisport (2026-11-16, Hollow Knight): Unity's GC stops the world with
 * sceKernelRaiseException(thread, 30): each thread runs the handler installed with
 * sceKernelInstallExceptionHandler, which acks and parks until the GC raises again. As stubs the
 * GC waited forever (game alive, no frames). The handler gets a FreeBSD ucontext with the
 * registers captured at the raise (GC root scanning).
 *
 * Delivery, after AnyPS5's design (github.com/boykopovar/AnyPS5 discussion #727): Windows has no
 * asynchronous signals, so
 *  - a thread asleep in one of our waits (exc_wait_begin/end, sync.c/time.c) gets the signal marked
 *    pending and its wait woken; the wait releases its locks, runs the handler on its own thread
 *    (context = the return into the wait) and waits again (POSIX: a spurious wakeup / EINTR-restart);
 *  - a thread running guest code is suspended and redirected to exc_trampoline, which runs the
 *    handler with the interrupted registers and restores them (RtlRestoreContext);
 *  - a thread in other host code is retried until it is in one of those two states.
 * Special user APCs (first try) were queued fine but never ran on threads asleep in
 * SleepConditionVariableSRW (run 021735). */

/* Signals with a handler slot; only the first 64 can be pending (one bit each). */
#define EXC_SIGNALS         128
#define EXC_PENDING_SIGNALS 64
/* Attempts to catch a thread in guest code or a wait, the first 20 without sleeping. */
#define EXC_RAISE_ATTEMPTS 500
#define EXC_SPIN_ATTEMPTS  20
/* Below an interrupted rsp: the System V red zone, then the saved context; below that the Win64
 * shadow space and a return slot for exc_trampoline. */
#define EXC_RED_ZONE     128
#define EXC_SHADOW_SPACE 32
/* PS4 ucontext size, and its mcontext offset. */
#define EXC_UCONTEXT_SIZE 0x500
#define EXC_MCONTEXT      0x40

/* An exception handler (guest code): signal number and ucontext. */
typedef ORBIS_ABI void (*ExceptionHandler)(int, void *);
static ExceptionHandler exc_handlers[EXC_SIGNALS];
/* Exception runs and raises logged. */
static volatile LONG exc_log_budget = 24;

/* sceKernelInstallExceptionHandler: one handler per signal (EAGAIN when one is installed). */
static ORBIS_ABI int32_t install_exception_handler(int signum, ExceptionHandler handler)
{
    if (signum < 0 || signum >= EXC_SIGNALS || !handler)
        return sce_error(K_EINVAL);
    if (exc_handlers[signum])
        return sce_error(K_EAGAIN);
    exc_handlers[signum] = handler;
    printf("Thread: exception handler for signal %d installed (%p)\n", signum, (void *)handler);
    return 0;
}
ORBIS_EXPORT("sceKernelInstallExceptionHandler", libkernel_unity, install_exception_handler,
             implemented)
ORBIS_EXPORT("sceKernelInstallExceptionHandler", libkernel, install_exception_handler, implemented)

/* sceKernelRemoveExceptionHandler. */
static ORBIS_ABI int32_t remove_exception_handler(int signum)
{
    if (signum < 0 || signum >= EXC_SIGNALS)
        return sce_error(K_EINVAL);
    exc_handlers[signum] = NULL;
    return 0;
}
ORBIS_EXPORT("sceKernelRemoveExceptionHandler", libkernel_unity, remove_exception_handler,
             implemented)
ORBIS_EXPORT("sceKernelRemoveExceptionHandler", libkernel, remove_exception_handler, implemented)

/* A PS4 ucontext from Windows registers: the mcontext at +0x40 (Unity's handler, PS4Util.prx+0x2a5,
 * reads rsp at +0xf8). */
static void exc_fill_ucontext(uint8_t *uc, const CONTEXT *c)
{
    const struct {
        int offset;
        uint64_t value;
    } regs[] = {
        {0x08, c->Rdi}, {0x10, c->Rsi},   {0x18, c->Rdx},    {0x20, c->Rcx}, {0x28, c->R8},
        {0x30, c->R9},  {0x38, c->Rax},   {0x40, c->Rbx},    {0x48, c->Rbp}, {0x50, c->R10},
        {0x58, c->R11}, {0x60, c->R12},   {0x68, c->R13},    {0x70, c->R14}, {0x78, c->R15},
        {0xa0, c->Rip}, {0xa8, c->SegCs}, {0xb0, c->EFlags}, {0xb8, c->Rsp}, {0xc0, c->SegSs},
    };
    uint8_t *mc = uc + EXC_MCONTEXT;
    for (size_t i = 0; i < sizeof(regs) / sizeof(*regs); ++i)
        memcpy(mc + regs[i].offset, &regs[i].value, 8);
}

/* Runs one handler for `sig` with a ucontext from `c` (the first runs logged). */
static void exc_run_handler(GuestThread *t, int sig, ExceptionHandler h, const CONTEXT *c)
{
    uint8_t uc[EXC_UCONTEXT_SIZE];
    memset(uc, 0, sizeof(uc));
    exc_fill_ucontext(uc, c);
    const int log = InterlockedDecrement(&exc_log_budget) >= 0;
    if (log) {
        printf("Thread: exception %d runs on '%s'\n", sig, t->name);
        fflush(stdout);
    }
    h(sig, uc);
    if (log) {
        printf("Thread: exception %d handler returned on '%s'\n", sig, t->name);
        fflush(stdout);
    }
}

/* Runs every pending handler on the current thread with context c, until none is pending (not
 * nested: a run inside a handler returns at once). */
static void exc_run_with(GuestThread *t, const CONTEXT *c)
{
    if (InterlockedCompareExchange((volatile LONG *)&t->exc_in_handler, 1, 0) != 0)
        return;
    for (;;) {
        LONG64 bits = InterlockedExchange64((volatile LONG64 *)&t->exc_pending, 0);
        if (!bits)
            break;
        for (int sig = 0; sig < EXC_PENDING_SIGNALS; ++sig) {
            ExceptionHandler h = exc_handlers[sig];
            if ((bits & (1ll << sig)) && h)
                exc_run_handler(t, sig, h, c);
        }
    }
    InterlockedExchange((volatile LONG *)&t->exc_in_handler, 0);
}

void exc_wait_begin(void *cv, void *addr)
{
    GuestThread *t = thread_current();
    t->exc_wait_cv = cv;
    t->exc_wait_addr = addr;
    MemoryBarrier();
    InterlockedExchange((volatile LONG *)&t->exc_in_wait, 1);
}

void exc_wait_end(void)
{
    GuestThread *t = thread_current();
    InterlockedExchange((volatile LONG *)&t->exc_in_wait, 0);
    t->exc_wait_cv = NULL;
    t->exc_wait_addr = NULL;
}

int exc_pending(void)
{
    GuestThread *t = thread_current();
    return t->exc_pending != 0 && !t->exc_in_handler;
}

void exc_run_pending(void)
{
    GuestThread *t = thread_current();
    if (!t->exc_pending || t->exc_in_handler)
        return;
    CONTEXT c;
    RtlCaptureContext(&c);
    exc_run_with(t, &c);
}

/* Entered (Windows ABI) by a thread redirected out of guest code: runs the handlers, then resumes
 * exactly where it was interrupted. */
static void exc_trampoline(CONTEXT *saved)
{
    exc_run_with(thread_current(), saved);
    RtlRestoreContext(saved, NULL);
}

/* 1 when `rip` is inside a loaded guest module. */
static int exc_rip_in_guest(uint64_t rip)
{
    int n = orbis_module_count();
    for (int i = 0; i < n; ++i) {
        Module *m = orbis_module_get(i);
        if (!m || !m->base)
            continue;
        uint64_t lo = (uint64_t)(uintptr_t)m->base, hi = lo + m->image_size;
        if (rip >= lo && rip < hi)
            return 1;
    }
    return 0;
}

/* Wakes the condition variable a thread sleeps on (all current waits use one; its wait address is
 * reserved). */
static void exc_wake(GuestThread *t)
{
    void *cv = t->exc_wait_cv;
    if (cv)
        WakeAllConditionVariable((CONDITION_VARIABLE *)cv);
}

/* With the thread suspended in guest code (context `c`): its context saved on its own stack below
 * the red zone, the thread set to enter exc_trampoline with it (Win64: rcx = the saved context,
 * shadow space and a zero return slot). 1 when set. */
static int exc_redirect(HANDLE h, const CONTEXT *c)
{
    uint64_t sp = (c->Rsp - EXC_RED_ZONE - sizeof(CONTEXT)) & ~15ull;
    CONTEXT *saved = (CONTEXT *)(uintptr_t)sp;
    *saved = *c;
    uint64_t entry_sp = sp - EXC_SHADOW_SPACE - 8;
    *(uint64_t *)(uintptr_t)entry_sp = 0;
    CONTEXT r = *c;
    r.Rip = (DWORD64)(uintptr_t)exc_trampoline;
    r.Rcx = (DWORD64)sp;
    r.Rsp = entry_sp;
    return SetThreadContext(h, &r) != 0;
}

/* One delivery attempt with the thread suspended: a thread that raced into a wait (woken after
 * the resume) or a handler (it drains pending itself) needs nothing more; one in guest code is
 * redirected. 1 when delivered; *how says which. */
static int exc_try_suspended(HANDLE h, GuestThread *t, const char **how)
{
    if (t->exc_in_wait || t->exc_in_handler) {
        *how = t->exc_in_wait ? "wait woken" : "in handler";
        return 1;
    }
    CONTEXT c;
    memset(&c, 0, sizeof(c));
    c.ContextFlags = CONTEXT_FULL;
    if (GetThreadContext(h, &c) && exc_rip_in_guest(c.Rip) && exc_redirect(h, &c)) {
        *how = "redirected";
        return 1;
    }
    return 0;
}

/* Delivers a pending exception to another thread: retried until it runs by itself, its wait is
 * woken, or it is caught suspended in guest code (EXC_RAISE_ATTEMPTS, yielding at first then
 * sleeping 1 ms). How it went, or "left pending". */
static const char *exc_deliver(HANDLE h, GuestThread *t)
{
    const char *how = "left pending";
    for (int attempt = 0; attempt < EXC_RAISE_ATTEMPTS; ++attempt) {
        if (!t->exc_pending)
            return "ran";
        if (t->exc_in_wait) {
            exc_wake(t);
            return "wait woken";
        }
        if (SuspendThread(h) == (DWORD)-1)
            break;
        const int done = exc_try_suspended(h, t, &how);
        ResumeThread(h);
        if (done) {
            if (t->exc_in_wait)
                exc_wake(t);
            break;
        }
        Sleep(attempt < EXC_SPIN_ATTEMPTS ? 0 : 1);
    }
    return how;
}

/* sceKernelRaiseException: marks `signum` pending at the thread (ignored without a handler or past
 * the 64 pending bits) and delivers it: at once on the calling thread, by waking a waiting one,
 * else through exc_deliver. */
static ORBIS_ABI int32_t raise_exception(GuestThread *thread, int signum)
{
    GuestThread *t = valid_thread(thread);
    if (!t)
        return sce_error(K_ESRCH);
    if (signum < 0 || signum >= EXC_SIGNALS)
        return sce_error(K_EINVAL);
    if (!exc_handlers[signum] || signum >= EXC_PENDING_SIGNALS)
        return 0;
    InterlockedOr64((volatile LONG64 *)&t->exc_pending, 1ll << signum);
    if (t == thread_current()) {
        exc_run_pending();
        return 0;
    }
    if (t->exc_in_wait) {
        exc_wake(t);
        return 0;
    }
    HANDLE h = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_SET_CONTEXT, FALSE,
                          t->host_id);
    if (!h)
        return sce_error(K_ESRCH);
    const char *how = exc_deliver(h, t);
    CloseHandle(h);
    if (exc_log_budget > 0)
        printf("Thread: raise exception %d at '%s': %s\n", signum, t->name, how);
    return 0;
}
ORBIS_EXPORT("sceKernelRaiseException", libkernel_unity, raise_exception, implemented)
ORBIS_EXPORT("sceKernelRaiseException", libkernel, raise_exception, implemented)

/* Cancellation is not emulated: report "enabled" as the previous state. */
static ORBIS_ABI int posix_setcancelstate(int state, int *old)
{
    (void)state;
    if (old)
        *old = 0;
    return 0;
}
ORBIS_EXPORT("pthread_setcancelstate", libScePosix, posix_setcancelstate, partial)

/* Gives up the processor (Sleep(0) when no other thread was ready). orbisport: Marvel's
 * Spider-Man spins on pthread_yield. */
static ORBIS_ABI int32_t yield(void)
{
    if (!SwitchToThread())
        Sleep(0);
    return 0;
}
ORBIS_EXPORT("scePthreadYield", libkernel, yield, implemented)
ORBIS_EXPORT("sched_yield", libkernel, yield, implemented)
ORBIS_EXPORT("pthread_yield", libScePosix, yield, implemented)

/* ---- priority and affinity (recorded, not applied) ---- */

/* scePthreadSetprio. */
static ORBIS_ABI int32_t set_prio(GuestThread *thread, int prio)
{
    GuestThread *t = valid_thread(thread);
    if (!t)
        return sce_error(K_ESRCH);
    t->prio = prio;
    return 0;
}
ORBIS_EXPORT("scePthreadSetprio", libkernel, set_prio, partial)

/* scePthreadGetprio. */
static ORBIS_ABI int32_t get_prio(GuestThread *thread, int *out)
{
    GuestThread *t = valid_thread(thread);
    if (!t || !out)
        return sce_error(K_EINVAL);
    *out = t->prio;
    return 0;
}
ORBIS_EXPORT("scePthreadGetprio", libkernel, get_prio, implemented)

/* orbisport (2026-11-11, Ghost of Tsushima): the FIFO and round-robin priority range, as shadPS4's
 * pthread.cpp (256..767; FreeBSD SCHED_FIFO 1, SCHED_RR 3); EINVAL for other policies. Was a stub
 * returning 0. */
static ORBIS_ABI int sched_priority_max(int policy)
{
    return policy == GUEST_SCHED_FIFO || policy == GUEST_SCHED_RR ? GUEST_PRIO_MAX : K_EINVAL;
}

/* The lowest priority of a policy (see sched_priority_max). */
static ORBIS_ABI int sched_priority_min(int policy)
{
    return policy == GUEST_SCHED_FIFO || policy == GUEST_SCHED_RR ? GUEST_PRIO_MIN : K_EINVAL;
}
ORBIS_EXPORT("sched_get_priority_max", libScePosix, sched_priority_max, implemented)
ORBIS_EXPORT("sched_get_priority_min", libScePosix, sched_priority_min, implemented)
ORBIS_EXPORT("sched_get_priority_max", libkernel, sched_priority_max, implemented)
ORBIS_EXPORT("sched_get_priority_min", libkernel, sched_priority_min, implemented)

/* FreeBSD struct sched_param. */
typedef struct {
    int sched_priority;
} GuestSchedParam;

/* pthread_getschedparam (each output optional). */
static ORBIS_ABI int posix_getschedparam(GuestThread *thread, int *policy, GuestSchedParam *param)
{
    GuestThread *t = valid_thread(thread);
    if (!t)
        return K_ESRCH;
    if (policy)
        *policy = t->policy;
    if (param)
        param->sched_priority = t->prio;
    return 0;
}
ORBIS_EXPORT("pthread_getschedparam", libkernel, posix_getschedparam, implemented)

/* pthread_setschedparam: the policy, and the priority when given. */
static ORBIS_ABI int posix_setschedparam(GuestThread *thread, int policy,
                                         const GuestSchedParam *param)
{
    GuestThread *t = valid_thread(thread);
    if (!t)
        return K_ESRCH;
    if (param)
        t->prio = param->sched_priority;
    t->policy = policy;
    return 0;
}
ORBIS_EXPORT("pthread_setschedparam", libkernel, posix_setschedparam, implemented)

/* scePthreadGetname: the name into a 32-byte buffer. */
static ORBIS_ABI int32_t sce_pthread_getname(GuestThread *thread, char *name)
{
    GuestThread *t = valid_thread(thread);
    if (!t || !name)
        return sce_error(K_EINVAL);
    snprintf(name, THREAD_NAME_LENGTH, "%s", t->name);
    return 0;
}
ORBIS_EXPORT("scePthreadGetname", libkernel, sce_pthread_getname, implemented)
ORBIS_EXPORT("pthread_getname_np", libkernel, sce_pthread_getname, implemented)

/* Renames a thread (the record only; the host thread keeps its name). An errno, or 0. */
static int rename_thread(GuestThread *thread, const char *name)
{
    GuestThread *t = valid_thread(thread);
    if (!t || !name)
        return K_EINVAL;
    snprintf(t->name, sizeof(t->name), "%s", name);
    return 0;
}

/* scePthreadRename. */
static ORBIS_ABI int32_t sce_rename(GuestThread *thread, const char *name)
{
    return sce_error(rename_thread(thread, name));
}
ORBIS_EXPORT("scePthreadRename", libkernel, sce_rename, implemented)

/* pthread_rename_np. */
static ORBIS_ABI int posix_rename(GuestThread *thread, const char *name)
{
    return rename_thread(thread, name);
}
ORBIS_EXPORT("pthread_rename_np", libScePosix, posix_rename, implemented)

/* scePthreadSetaffinity. */
static ORBIS_ABI int32_t set_affinity(GuestThread *thread, uint64_t mask)
{
    GuestThread *t = valid_thread(thread);
    if (!t)
        return sce_error(K_ESRCH);
    t->affinity = mask;
    return 0;
}
ORBIS_EXPORT("scePthreadSetaffinity", libkernel, set_affinity, partial)

/* scePthreadGetaffinity. */
static ORBIS_ABI int32_t get_affinity(GuestThread *thread, uint64_t *out)
{
    GuestThread *t = valid_thread(thread);
    if (!t || !out)
        return sce_error(K_EINVAL);
    *out = t->affinity;
    return 0;
}
ORBIS_EXPORT("scePthreadGetaffinity", libkernel, get_affinity, implemented)

/* ---- thread-specific data ---- */

/* scePthreadKeyCreate: the first free key (EAGAIN when all KEYS_MAX are used). */
static ORBIS_ABI int32_t key_create(int *key, KeyDestructor destructor)
{
    if (!key)
        return sce_error(K_EINVAL);
    AcquireSRWLockExclusive(&registry_lock);
    for (int k = 0; k < KEYS_MAX; ++k) {
        if (!key_used[k]) {
            key_used[k] = 1;
            key_destructors[k] = destructor;
            *key = k;
            ReleaseSRWLockExclusive(&registry_lock);
            return 0;
        }
    }
    ReleaseSRWLockExclusive(&registry_lock);
    return sce_error(K_EAGAIN);
}
ORBIS_EXPORT("scePthreadKeyCreate", libkernel, key_create, implemented)

/* scePthreadKeyDelete. */
static ORBIS_ABI int32_t key_delete(int key)
{
    if (key < 0 || key >= KEYS_MAX || !key_used[key])
        return sce_error(K_EINVAL);
    key_used[key] = 0;
    key_destructors[key] = NULL;
    return 0;
}
ORBIS_EXPORT("scePthreadKeyDelete", libkernel, key_delete, implemented)

/* scePthreadGetspecific and pthread_getspecific: this thread's value of a key (NULL when out of
 * range). */
static ORBIS_ABI void *get_specific(int key)
{
    if (key < 0 || key >= KEYS_MAX)
        return NULL;
    return thread_current()->specific[key];
}
ORBIS_EXPORT("scePthreadGetspecific", libkernel, get_specific, implemented)

/* scePthreadSetspecific. */
static ORBIS_ABI int32_t set_specific(int key, void *value)
{
    if (key < 0 || key >= KEYS_MAX || !key_used[key])
        return sce_error(K_EINVAL);
    thread_current()->specific[key] = value;
    return 0;
}
ORBIS_EXPORT("scePthreadSetspecific", libkernel, set_specific, implemented)

/* orbisport (2026-11-02, Days Gone): POSIX names of the same keys (libScePosix), plain errno
 * returns. As stubs, pthread_key_create left the key unwritten and getspecific always returned
 * NULL; the game's audio engine (SCREAM) then spun forever on its main and brbDriver threads
 * (run_20261102_193117.log, state report). */
static ORBIS_ABI int posix_key_create(int *key, KeyDestructor destructor)
{
    int32_t r = key_create(key, destructor);
    return r ? (int)(r & 0xffff) : 0;
}
ORBIS_EXPORT("pthread_key_create", libScePosix, posix_key_create, implemented)

/* pthread_key_delete. */
static ORBIS_ABI int posix_key_delete(int key)
{
    return key_delete(key) ? K_EINVAL : 0;
}
ORBIS_EXPORT("pthread_key_delete", libScePosix, posix_key_delete, implemented)
ORBIS_EXPORT("pthread_getspecific", libScePosix, get_specific, implemented)

/* pthread_setspecific. */
static ORBIS_ABI int posix_set_specific(int key, void *value)
{
    return set_specific(key, value) ? K_EINVAL : 0;
}
ORBIS_EXPORT("pthread_setspecific", libScePosix, posix_set_specific, implemented)

/* ---- once ---- */

/* FreeBSD pthread_once_t. */
typedef struct {
    volatile LONG state;
    void *mutex;
} OnceControl;

/* OnceControl.state. */
enum {
    ONCE_NEEDED = 0,
    ONCE_DONE = 1,
    ONCE_RUNNING = 2
};

/* scePthreadOnce: the first caller runs `routine`; the others yield until it is done. */
static ORBIS_ABI int32_t once(OnceControl *control, ORBIS_ABI void (*routine)(void))
{
    if (!control || !routine)
        return sce_error(K_EINVAL);
    for (;;) {
        LONG s = InterlockedCompareExchange(&control->state, ONCE_RUNNING, ONCE_NEEDED);
        if (s == ONCE_NEEDED) {
            routine();
            InterlockedExchange(&control->state, ONCE_DONE);
            return 0;
        }
        if (s == ONCE_DONE)
            return 0;
        SwitchToThread();
    }
}
ORBIS_EXPORT("scePthreadOnce", libkernel, once, implemented)

/* getpid: one process, the game. */
static ORBIS_ABI int get_pid(void)
{
    return 1;
}
ORBIS_EXPORT("getpid", libkernel, get_pid, implemented)
