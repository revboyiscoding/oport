// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* libkernel: the handful of symbols the runtime must provide before any game code can run
 * (stack protector, process parameters, program name, heap registration).
 * Behaviour follows SpartanPort's src/runtime.c (GPL-2.0-or-later, Felipe Prado et al.). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kthread.h"
#include "common/orbis_export.h"
#include "runtime/runtime.h"
#ifdef _WIN32
#include <windows.h>
#endif

ORBIS_ORIGIN("adapted:spartanport")

#ifdef _WIN32
/* The CRT's cryptographic random number (declared by stdlib.h only with _CRT_RAND_S). */
extern errno_t rand_s(unsigned int *);
#endif

/* Stack protector canary: random, low byte zero (stops string overflows reading it). */
static uint64_t stack_guard = 0x2f8a1d36c4e05b00ULL;
ORBIS_EXPORT_DATA("__stack_chk_guard", libkernel, &stack_guard, implemented)

/* The canary was overwritten: STOP (exit 22) with the trace report. */
static ORBIS_ABI __attribute__((noreturn)) void stack_chk_fail(void)
{
    fputs("STOP: guest stack protector detected corruption\n", stdout);
    trace_report("stack corruption");
    fflush(stdout);
    exit(22);
}
ORBIS_EXPORT("__stack_chk_fail", libkernel, stack_chk_fail, implemented)

/* The program name libc reports. */
static const char *progname = "eboot.bin";
ORBIS_EXPORT_DATA("__progname", libkernel, &progname, implemented)

/* SDK marker variable libSceFios2 references; its value is not interpreted. */
static int32_t need_libc_internal = 1;
ORBIS_EXPORT_DATA("Need_sceLibcInternal", libSceLibcInternal, &need_libc_internal, implemented)

/* The eboot's process parameters. */
static ORBIS_ABI void *get_proc_param(void)
{
    return g_procparam;
}
ORBIS_EXPORT("sceKernelGetProcParam", libkernel, get_proc_param, implemented)

/* libc hands the kernel its heap function table (malloc, free, ...). Kept for later use. */
void **g_application_heap_api;

/* Records libc's heap function table. */
static ORBIS_ABI void set_application_heap_api(void **api)
{
    g_application_heap_api = api;
    printf("HLE: application heap API registered at %p\n", (void *)api);
}
ORBIS_EXPORT("_sceKernelRtldSetApplicationHeapAPI", libkernel, set_application_heap_api,
             implemented)

/* errno: libc and the game read/write it through __error(), one per thread. */
static _Thread_local int32_t thread_errno;

int32_t *kernel_errno(void)
{
    return &thread_errno;
}

/* __error(): this thread's errno. */
static ORBIS_ABI int32_t *get_errno(void)
{
    return kernel_errno();
}
ORBIS_EXPORT("__error", libkernel, get_errno, implemented, "own")

void kernel_boot_init(void)
{
    memory_init();
    time_init();
#ifdef _WIN32
    unsigned int r[2] = {0, 0};
    if (!rand_s(&r[0]) && !rand_s(&r[1]))
        stack_guard = ((uint64_t)r[0] << 32 | r[1]) & ~0xFFULL;
#endif
}
