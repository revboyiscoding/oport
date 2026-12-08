// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Guest thread pointer and TLS.
 *
 * PS4 code (FreeBSD, TLS variant II) reads its thread control block with
 * `mov rax, fs:[0]`; static TLS of the executable sits just below the TCB. Windows owns no
 * usable FS base, and GS is the TEB, so - as SpartanPort does - each such instruction is
 * rewritten to `mov rax, gs:[0x1480 + 8*slot]`: the TEB's TlsSlots[slot], which holds the
 * current guest thread's TCB. Same 9-byte length, so the code layout is untouched.
 * Modules (libc, Fios2) use dynamic TLS through __tls_get_addr.
 */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "runtime.h"
#ifdef _WIN32
#include <windows.h>
#else
#include <asm/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

ORBIS_ORIGIN("adapted:spartanport")

/* Module ids 2..15 can carry dynamic TLS (0 and 1 are the executable's). */
#define TLS_MODULES 16
/* Space reserved after the static TLS for the TCB (its first fields and the thread's own data). */
#define TCB_SIZE 512
/* The PS4 thread pointer load the rewrite looks for: `mov r64, qword ptr fs:[0]`. */
#define FS_LOAD_LENGTH 9

/* The executable's TLS image: initialised bytes, total size and alignment. */
static const uint8_t *main_template;
static uint64_t main_filesz, main_memsz, main_align = 16;
/* Dynamic TLS images of the modules that have one, by module id. */
static struct {
    const void *data;
    uint64_t filesz, memsz;
} modules[TLS_MODULES];
/* This thread's copy of each module's dynamic TLS, made on its first __tls_get_addr. */
static _Thread_local uint8_t *module_blocks[TLS_MODULES];
/* The TCB's DTV pointer target: no game reads it, it only has to be valid memory. */
static uint64_t dtv_dummy[4];

/* Prints "STOP: <message>" and ends the process with exit code 21 (TLS set-up failed). */
static _Noreturn void tls_fail(const char *format, ...)
{
    va_list args;
    va_start(args, format);
    fputs("STOP: ", stderr);
    vfprintf(stderr, format, args);
    fputc('\n', stderr);
    va_end(args);
    exit(21);
}

/* `size` bytes aligned to `align` (a power of two); NULL when out of memory. */
static void *alloc_aligned(size_t size, size_t align)
{
#ifdef _WIN32
    return _aligned_malloc(size, align);
#else
    return aligned_alloc(align, (size + align - 1) & ~(align - 1));
#endif
}

#ifdef _WIN32
/* The TEB TLS slot that holds each guest thread's TCB (allocated once, below 64). */
static DWORD slot = TLS_OUT_OF_INDEXES;

uint32_t tls_tcb_displacement(void)
{
    if (slot == TLS_OUT_OF_INDEXES) {
        slot = TlsAlloc();
        if (slot >= 64)
            tls_fail("no TEB TLS slot below 64 (got %lu)", slot);
    }
    return 0x1480 + 8 * (uint32_t)slot;
}

/* Makes `tcb` this thread's guest thread pointer: the TEB slot the rewritten loads read. */
static void set_thread_pointer(void *tcb)
{
    tls_tcb_displacement();
    TlsSetValue(slot, tcb);
}
#else
uint32_t tls_tcb_displacement(void)
{
    return 0;
}

/* Makes `tcb` this thread's guest thread pointer: on Linux the GS base itself. */
static void set_thread_pointer(void *tcb)
{
    syscall(SYS_arch_prctl, ARCH_SET_GS, (unsigned long)tcb);
}
#endif

/* 1 when the 9 bytes at `p` are `mov r64, qword ptr fs:[0]`: 64 REX.W(+R) 8b ModRM(mod 00, reg any,
 * rm 100) SIB 25 disp32 0. */
static int is_fs_load(const uint8_t *p)
{
    return p[0] == 0x64 && (p[1] == 0x48 || p[1] == 0x4c) && p[2] == 0x8b &&
           (p[3] & 0xC7) == 0x04 && p[4] == 0x25 && !p[5] && !p[6] && !p[7] && !p[8];
}

uint64_t tls_patch_fs_loads(uint8_t *code, uint64_t size)
{
    uint32_t displacement = tls_tcb_displacement();
    uint64_t patched = 0;
    for (uint64_t i = 0; i + FS_LOAD_LENGTH <= size; ++i) {
        if (!is_fs_load(code + i))
            continue;
        code[i] = 0x65;
        memcpy(code + i + 5, &displacement, 4);
        patched++;
        i += FS_LOAD_LENGTH - 1;
    }
    return patched;
}

void tls_set_main_template(const void *data, uint64_t filesz, uint64_t memsz, uint64_t align)
{
    main_template = data;
    main_filesz = filesz;
    main_memsz = memsz;
    main_align = align ? align : 16;
}

void tls_set_module_template(int index, const void *data, uint64_t filesz, uint64_t memsz)
{
    if (index < 2 || index >= TLS_MODULES)
        tls_fail("TLS module id %d", index);
    modules[index].data = data;
    modules[index].filesz = filesz;
    modules[index].memsz = memsz;
}

uint64_t *tls_attach_thread(void *thread)
{
    uint64_t offset = (main_memsz + main_align - 1) & ~(main_align - 1);
    size_t total = (size_t)offset + TCB_SIZE;
    uint8_t *block = alloc_aligned(total, 64);
    if (!block)
        tls_fail("cannot allocate guest TLS");
    memset(block, 0, total);
    if (main_filesz)
        memcpy(block, main_template, main_filesz);
    uint64_t *tcb = (uint64_t *)(block + offset);
    tcb[0] = (uint64_t)(uintptr_t)tcb;
    tcb[1] = (uint64_t)(uintptr_t)dtv_dummy;
    tcb[2] = (uint64_t)(uintptr_t)thread;
    set_thread_pointer(tcb);
    return tcb;
}

/* __tls_get_addr({module, offset}): this thread's copy of a module's dynamic TLS (made on first
 * use from the module's image), plus the offset. Unknown module or offset: STOP. */
static ORBIS_ABI void *tls_get_addr(const uint64_t *index)
{
    if (!index || index[0] < 2 || index[0] >= TLS_MODULES || !modules[index[0]].data ||
        index[1] >= modules[index[0]].memsz)
        tls_fail("__tls_get_addr(%llu, %llu): unknown module/offset",
                 index ? (unsigned long long)index[0] : 0ULL,
                 index ? (unsigned long long)index[1] : 0ULL);
    uint8_t **block = &module_blocks[index[0]];
    if (!*block) {
        *block = calloc(1, (size_t)modules[index[0]].memsz);
        if (!*block)
            tls_fail("cannot allocate module TLS");
        memcpy(*block, modules[index[0]].data, (size_t)modules[index[0]].filesz);
    }
    return *block + index[1];
}
ORBIS_EXPORT("__tls_get_addr", libkernel, tls_get_addr, implemented)
