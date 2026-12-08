// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* libSceFiber: cooperative fibers, the base of Naughty Dog's job system.
 *
 * A fiber runs on a stack the game provides. Switching saves the callee-saved registers
 * (System V: rbx, rbp, r12-r15) plus the x87 control word and MXCSR on the current stack,
 * stores the stack pointer, and loads another (orbis_context_switch below). A fiber that
 * never ran gets a prepared stack whose "return address" is a trampoline into its entry.
 *
 * Fibers migrate between threads (a job suspended on one worker resumes on another), so
 * every per-thread value is re-read after a switch through thread_current(), never cached.
 * A fiber's state becomes Idle only *after* its context is saved, by whoever runs next,
 * so another thread can never resume a half-saved fiber.
 *
 * Struct layout and error codes follow shadPS4's fiber.h (GPL-2.0-or-later); the switching
 * mechanism is OrbisPort's own. */
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <immintrin.h>
#include "common/orbis_export.h"
#include "../libkernel/kthread.h"
#include "runtime/runtime.h"

ORBIS_ORIGIN("own")

#define E_NULL       ((int32_t)0x80590001)
#define E_ALIGNMENT  ((int32_t)0x80590002)
#define E_RANGE      ((int32_t)0x80590003)
#define E_INVALID    ((int32_t)0x80590004)
#define E_PERMISSION ((int32_t)0x80590005)
#define E_STATE      ((int32_t)0x80590006)
/* Markers: at the start and end of a fiber, of an option parameter, and the stack canary. */
#define SIGNATURE0      0xdef1649cu
#define SIGNATURE1      0xb37592a0u
#define OPT_SIGNATURE   0xbb40e64du
#define STACK_SIGNATURE 0x7149f2ca7149f2caull
/* Fiber states. */
enum {
    STATE_RUN = 1,
    STATE_IDLE = 2,
    STATE_TERMINATED = 3
};

/* A fiber's entry function (guest code). */
typedef ORBIS_ABI void (*FiberEntry)(uint64_t arg_on_initialize, uint64_t arg_on_run);

/* SceFiber, in guest memory (at most 256 bytes). */
typedef struct {
    uint32_t magic_start;
    _Atomic uint32_t state;
    FiberEntry entry;
    uint64_t arg_on_initialize;
    uint8_t *addr_context;
    uint64_t size_context;
    char name[32];
    /* Suspended context; 0 = never ran (or running). */
    uint64_t saved_rsp;
    uint32_t flags;
    void *context_start, *context_end;
    uint32_t magic_end;
} Fiber;
_Static_assert(sizeof(Fiber) <= 256, "SceFiber is 256 bytes");

/* SceFiberInfo. */
typedef struct {
    uint64_t size;
    FiberEntry entry;
    uint64_t arg_on_initialize;
    void *addr_context;
    uint64_t size_context;
    char name[32];
    uint64_t size_context_margin;
    uint8_t pad[48];
} FiberInfo;
_Static_assert(sizeof(FiberInfo) == 128, "SceFiberInfo layout");

/* orbis_context_switch(save_rsp, new_rsp): System V, saves into *save_rsp, resumes new_rsp. */
ORBIS_ABI void orbis_context_switch(uint64_t *save_rsp, uint64_t new_rsp);
/* A new fiber's first return address: aligns the stack and calls orbis_fiber_main. */
void orbis_fiber_trampoline(void);
__asm__(".text\n.globl orbis_context_switch\norbis_context_switch:\n"
        "  push %rbp\n  push %rbx\n  push %r12\n  push %r13\n  push %r14\n  push %r15\n"
        "  sub $16, %rsp\n  stmxcsr 8(%rsp)\n  fnstcw (%rsp)\n"
        "  mov %rsp, (%rdi)\n"
        "  mov %rsi, %rsp\n"
        "  fldcw (%rsp)\n  ldmxcsr 8(%rsp)\n  add $16, %rsp\n"
        "  pop %r15\n  pop %r14\n  pop %r13\n  pop %r12\n  pop %rbx\n  pop %rbp\n"
        "  ret\n"
        ".globl orbis_fiber_trampoline\norbis_fiber_trampoline:\n"
        "  and $-16, %rsp\n  call orbis_fiber_main\n  ud2\n");

/* The thread's stack bounds in its TEB: Windows checks these for exception dispatch, so they are kept
 * on the stack actually in use. */
static void set_stack_bounds(uint64_t base, uint64_t limit)
{
    NT_TIB *tib = (NT_TIB *)NtCurrentTeb();
    tib->StackBase = (void *)(uintptr_t)base;
    tib->StackLimit = (void *)(uintptr_t)limit;
}

/* Stack bounds of a fiber's own context. */
static void enter_fiber_bounds(Fiber *f)
{
    if (f->addr_context)
        set_stack_bounds((uint64_t)(uintptr_t)(f->addr_context + f->size_context),
                         (uint64_t)(uintptr_t)f->addr_context);
}

/* Marks the fiber that just switched away as Idle: its context is saved by now. */
static void finish_switch(GuestThread *t)
{
    Fiber *prev = t->fiber_prev;
    if (prev) {
        t->fiber_prev = NULL;
        atomic_store(&prev->state, STATE_IDLE);
    }
}

/* A new fiber's first code: runs its entry; an entry that returns is a STOP (exit 23). */
ORBIS_ABI __attribute__((noreturn, used)) void orbis_fiber_main(void)
{
    GuestThread *t = thread_current();
    finish_switch(t);
    Fiber *f = t->fiber_current;
    f->entry(f->arg_on_initialize, t->transfer);
    printf("STOP: fiber '%s' returned from its entry function\n", f->name);
    trace_report("fiber entry returned");
    fflush(stdout);
    exit(23);
}

/* Stack pointer to resume `f`: its saved context, or a fresh 16-aligned frame of 10 slots at the top
 * of its context, laid out as orbis_context_switch restores it: x87 control word and MXCSR (the
 * current ones), zeros for r15 r14 r13 r12 rbx rbp, then the trampoline as return address. */
static uint64_t resume_point(Fiber *f)
{
    uint64_t rsp = f->saved_rsp;
    if (rsp) {
        f->saved_rsp = 0;
        return rsp;
    }
    uint64_t *top = (uint64_t *)(((uintptr_t)(f->addr_context + f->size_context)) & ~(uintptr_t)15);
    uint64_t *sp = top - 10;
    uint32_t mxcsr = _mm_getcsr();
    uint16_t fpucw;
    __asm__ volatile("fnstcw %0" : "=m"(fpucw));
    sp[0] = fpucw;
    sp[1] = mxcsr;
    for (int i = 2; i < 8; ++i)
        sp[i] = 0;
    sp[8] = (uint64_t)(uintptr_t)orbis_fiber_trampoline;
    sp[9] = 0;
    return (uint64_t)(uintptr_t)sp;
}

/* 1 for an aligned, initialized fiber. */
static int valid(Fiber *f)
{
    return f && !((uintptr_t)f & 7) && f->magic_start == SIGNATURE0 && f->magic_end == SIGNATURE1;
}

/* NULL, then validity: E_NULL, E_INVALID, or 0. */
static int32_t fiber_check(Fiber *f)
{
    if (!f)
        return E_NULL;
    return valid(f) ? 0 : E_INVALID;
}

/* _sceFiberInitializeImpl: a fiber on a game-provided context (a fiber without one, which would run
 * on the caller's stack, is not supported yet). The GPU write tracking must never write-protect a
 * stack in use (memory.c), so the context is kept writable; an overflow canary goes at the stack's
 * far end. */
static ORBIS_ABI int32_t fiber_initialize(Fiber *f, const char *name, FiberEntry entry,
                                          uint64_t arg, void *addr_context, uint64_t size_context,
                                          const uint32_t *opt, uint32_t build)
{
    if (!f || !name || !entry)
        return E_NULL;
    if ((uintptr_t)f & 7 || (uintptr_t)addr_context & 15 || (opt && (uintptr_t)opt & 7))
        return E_ALIGNMENT;
    if (size_context && size_context < 512)
        return E_RANGE;
    if (size_context & 15 || !addr_context != !size_context)
        return E_INVALID;
    if (opt && *opt != OPT_SIGNATURE)
        return E_INVALID;
    if (!addr_context) {
        printf("Fiber: '%s' has no context of its own (runs on the caller's stack): not supported "
               "yet\n",
               name);
        return E_INVALID;
    }
    memset(f, 0, sizeof(*f));
    snprintf(f->name, sizeof(f->name), "%s", name);
    f->entry = entry;
    f->arg_on_initialize = arg;
    f->addr_context = addr_context;
    f->size_context = size_context;
    f->context_start = addr_context;
    f->context_end = (uint8_t *)addr_context + size_context;
    runtime_memory_keep_writable((uint64_t)(uintptr_t)addr_context, size_context, 1);
    *(uint64_t *)addr_context = STACK_SIGNATURE;
    f->magic_start = SIGNATURE0;
    f->magic_end = SIGNATURE1;
    atomic_store(&f->state, STATE_IDLE);
    return 0;
}
ORBIS_EXPORT("_sceFiberInitializeImpl", libSceFiber, fiber_initialize, implemented,
             "adapted:shadps4")

/* sceFiberOptParamInitialize. */
static ORBIS_ABI int32_t opt_param_initialize(uint32_t *opt)
{
    if (!opt)
        return E_NULL;
    if ((uintptr_t)opt & 7)
        return E_ALIGNMENT;
    *opt = OPT_SIGNATURE;
    return 0;
}
ORBIS_EXPORT("sceFiberOptParamInitialize", libSceFiber, opt_param_initialize, implemented,
             "adapted:shadps4")

/* sceFiberFinalize: an idle fiber ends; its context stops being kept writable. */
static ORBIS_ABI int32_t fiber_finalize(Fiber *f)
{
    const int32_t e = fiber_check(f);
    if (e)
        return e;
    uint32_t idle = STATE_IDLE;
    if (!atomic_compare_exchange_strong(&f->state, &idle, STATE_TERMINATED))
        return E_STATE;
    if (f->addr_context)
        runtime_memory_keep_writable((uint64_t)(uintptr_t)f->addr_context, f->size_context, 0);
    return 0;
}
ORBIS_EXPORT("sceFiberFinalize", libSceFiber, fiber_finalize, implemented, "adapted:shadps4")

/* Reports a fiber whose stack canary was overwritten. */
static void check_overflow(Fiber *f)
{
    if (f && f->addr_context && *(uint64_t *)f->addr_context != STACK_SIGNATURE)
        printf("Fiber: STACK OVERFLOW in '%s' (context 0x%llx bytes)\n", f->name,
               (unsigned long long)f->size_context);
}

/* sceFiberRun: thread -> fiber. Returns when some fiber on this thread calls sceFiberReturnToThread
 * (on the same thread: only it holds thread_rsp). */
static ORBIS_ABI int32_t fiber_run(Fiber *f, uint64_t arg_on_run, uint64_t *arg_on_return)
{
    const int32_t e = fiber_check(f);
    if (e)
        return e;
    GuestThread *t = thread_current();
    if (t->fiber_current)
        return E_PERMISSION;
    uint32_t idle = STATE_IDLE;
    if (!atomic_compare_exchange_strong(&f->state, &idle, STATE_RUN))
        return E_STATE;
    t->fiber_current = f;
    t->fiber_prev = NULL;
    t->transfer = arg_on_run;
    enter_fiber_bounds(f);
    orbis_context_switch(&t->thread_rsp, resume_point(f));
    t = thread_current();
    set_stack_bounds(t->thread_stack_base, t->thread_stack_limit);
    finish_switch(t);
    t->fiber_current = NULL;
    if (arg_on_return)
        *arg_on_return = t->transfer;
    return 0;
}
ORBIS_EXPORT("sceFiberRun", libSceFiber, fiber_run, implemented)

/* sceFiberSwitch: fiber -> fiber on the same thread. Returns when this fiber is resumed (maybe
 * elsewhere). */
static ORBIS_ABI int32_t fiber_switch(Fiber *f, uint64_t arg_on_run, uint64_t *arg_on_run_out)
{
    const int32_t e = fiber_check(f);
    if (e)
        return e;
    GuestThread *t = thread_current();
    Fiber *cur = t->fiber_current;
    if (!cur)
        return E_PERMISSION;
    uint32_t idle = STATE_IDLE;
    if (!atomic_compare_exchange_strong(&f->state, &idle, STATE_RUN))
        return E_STATE;
    check_overflow(cur);
    t->fiber_prev = cur;
    t->fiber_current = f;
    t->transfer = arg_on_run;
    enter_fiber_bounds(f);
    orbis_context_switch(&cur->saved_rsp, resume_point(f));
    t = thread_current();
    finish_switch(t);
    if (arg_on_run_out)
        *arg_on_run_out = t->transfer;
    return 0;
}
ORBIS_EXPORT("sceFiberSwitch", libSceFiber, fiber_switch, implemented)

/* sceFiberReturnToThread: fiber -> the thread that ran it. Returns when this fiber is run or switched to again. */
static ORBIS_ABI int32_t fiber_return_to_thread(uint64_t arg_on_return, uint64_t *arg_on_run)
{
    GuestThread *t = thread_current();
    Fiber *cur = t->fiber_current;
    if (!cur)
        return E_PERMISSION;
    check_overflow(cur);
    t->fiber_prev = cur;
    t->transfer = arg_on_return;
    set_stack_bounds(t->thread_stack_base, t->thread_stack_limit);
    orbis_context_switch(&cur->saved_rsp, t->thread_rsp);
    t = thread_current();
    finish_switch(t);
    if (arg_on_run)
        *arg_on_run = t->transfer;
    return 0;
}
ORBIS_EXPORT("sceFiberReturnToThread", libSceFiber, fiber_return_to_thread, implemented)

/* sceFiberGetSelf. */
static ORBIS_ABI int32_t fiber_get_self(Fiber **out)
{
    if (!out)
        return E_NULL;
    Fiber *cur = thread_current()->fiber_current;
    if (!cur)
        return E_PERMISSION;
    *out = cur;
    return 0;
}
ORBIS_EXPORT("sceFiberGetSelf", libSceFiber, fiber_get_self, implemented, "adapted:shadps4")

/* sceFiberGetInfo (no margin is tracked: size_context_margin is all ones). */
static ORBIS_ABI int32_t fiber_get_info(Fiber *f, FiberInfo *info)
{
    if (!f || !info)
        return E_NULL;
    if ((uintptr_t)info & 7)
        return E_ALIGNMENT;
    if (info->size != sizeof(FiberInfo) || !valid(f))
        return E_INVALID;
    info->entry = f->entry;
    info->arg_on_initialize = f->arg_on_initialize;
    info->addr_context = f->addr_context;
    info->size_context = f->size_context;
    memcpy(info->name, f->name, sizeof(info->name));
    info->size_context_margin = (uint64_t)-1;
    return 0;
}
ORBIS_EXPORT("sceFiberGetInfo", libSceFiber, fiber_get_info, implemented, "adapted:shadps4")

/* sceFiberRename. */
static ORBIS_ABI int32_t fiber_rename(Fiber *f, const char *name)
{
    if (!name)
        return E_NULL;
    const int32_t e = fiber_check(f);
    if (e)
        return e;
    snprintf(f->name, sizeof(f->name), "%s", name);
    return 0;
}
ORBIS_EXPORT("sceFiberRename", libSceFiber, fiber_rename, implemented, "adapted:shadps4")
