// SPDX-FileCopyrightText: HayatoG (iss_pc / ps4_core)
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* libkernel: module loading, symbol lookup, and unwinding queries.
 * Semantics ported from ps4_core runtime_kernel.c and runtime_tlg.c. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "kthread.h"
#include "common/orbis_export.h"
#include "loader/module.h"
#include "runtime/runtime.h"
#include "common/nid.h"

ORBIS_ORIGIN("ported:ps4_core")

/* ELF segment flags and the SCE read-only-after-relocation segment type. */
#ifndef PF_W
#define PF_W 2
#endif
#ifndef PF_R
#define PF_R 4
#endif
#ifndef PT_SCE_RELRO
#define PT_SCE_RELRO 0x61000010
#endif
/* PS4 segment protection bits in module info. */
enum {
    PS4_PROT_READ = 1,
    PS4_PROT_WRITE = 2,
    PS4_PROT_EXEC = 4
};
/* Segments sceKernelGetModuleInfoFromAddr reports at most. */
#define MODULE_INFO_SEGMENTS 4
/* The info functions accept flags 0..2. */
#define MODULE_INFO_MAX_FLAGS 3
/* sceKernelDlsym lookups logged. */
#define DLSYM_LOG_LIMIT 200

/* A module's start function (module_start): args, argp, and an unused third argument. */
typedef ORBIS_ABI int (*ModuleStartFn)(uint64_t, const void *, void *);

/* The file name of a module path (after the last '/'), or NULL. */
static const char *module_file_name(const char *name)
{
    const char *slash = name ? strrchr(name, '/') : NULL;
    return slash ? slash + 1 : name;
}

/* The index of the non-main module named `file` (case-insensitive), or -1. */
static int find_module_by_file(const char *file)
{
    const int count = orbis_module_count();
    for (int i = 0; file && i < count; ++i) {
        Module *m = orbis_module_get(i);
        if (m && !m->is_main && !_stricmp(m->file, file))
            return i;
    }
    return -1;
}

/* Runs a deferred module's initializer with the game's args/argp; its result. */
static int start_deferred_module(Module *m, const char *name, size_t args, const void *argp,
                                 int handle)
{
    m->started = 1;
    printf("Runtime: sceKernelLoadStartModule('%s'): starting it (args %zu, argp %p)\n", name, args,
           argp);
    fflush(stdout);
    const int result = ((ModuleStartFn)(m->base + m->init_vaddr))((uint64_t)args, argp, NULL);
    printf("Runtime: sceKernelLoadStartModule('%s'): start returned %d, handle %d\n", name, result,
           handle);
    return result;
}

/* orbisport (2026-11-11): the game's own modules are all linked at start (core/loader/main.c),
 * their initializers already ran; a load returns the handle of the loaded module with that file
 * name (handle = module index + 1). Modules not in the game are not found (ENOENT).
 * orbisport (2026-11-16): modules outside sce_module are linked at boot but not started
 * (Module.deferred_start): the first load runs their initializer here with the game's args/argp
 * and returns its result in *res, as the PS4 does (Hollow Knight's plugins read *argp). */
static ORBIS_ABI int32_t kernel_load_start_module(const char *name, size_t args, const void *argp,
                                                  uint32_t flags, void *opts, int32_t *res)
{
    (void)flags;
    (void)opts;
    if (res)
        *res = 0;
    const int index = find_module_by_file(module_file_name(name));
    if (index < 0) {
        printf("Runtime: sceKernelLoadStartModule('%s'): not found\n", name ? name : "");
        return sce_error(K_ENOENT);
    }
    Module *m = orbis_module_get(index);
    const int handle = index + 1;
    if (m->deferred_start && !m->started && m->has_init) {
        const int result = start_deferred_module(m, name, args, argp, handle);
        if (res)
            *res = result;
        return handle;
    }
    printf("Runtime: sceKernelLoadStartModule('%s'): linked at start, handle %d\n", name, handle);
    return handle;
}
ORBIS_EXPORT("sceKernelLoadStartModule", libkernel, kernel_load_start_module, implemented)

/* No module is ever unloaded: ESRCH. */
static ORBIS_ABI int32_t kernel_stop_unload_module(int32_t handle, uint64_t args, const void *argp,
                                                   uint32_t flags, const void *opt, int32_t *result)
{
    (void)args;
    (void)argp;
    (void)flags;
    (void)opt;
    (void)result;
    printf("Runtime: sceKernelStopUnloadModule(%d): no such module\n", handle);
    return sce_error(K_ESRCH);
}
ORBIS_EXPORT("sceKernelStopUnloadModule", libkernel, kernel_stop_unload_module, implemented)

/* The address of the first export of `m` with NID `nid` (0 when none, or when that export's
 * address is 0). */
static uint64_t module_export(const Module *m, const char *nid)
{
    for (int e = 0; e < m->nexports; ++e)
        if (!memcmp(m->exports[e].nid, nid, 11))
            return m->exports[e].address;
    return 0;
}

/* The first export with NID `nid` in the loaded modules other than `skip`, in load order, or 0. */
static uint64_t other_modules_export(const Module *skip, const char *nid)
{
    const int count = orbis_module_count();
    for (int i = 0; i < count; ++i) {
        Module *m = orbis_module_get(i);
        if (!m || m == skip)
            continue;
        const uint64_t address = module_export(m, nid);
        if (address)
            return address;
    }
    return 0;
}

/* The address sceKernelDlsym returns: the handle's own export first, then the HLE table, then any
 * other module's export. The HLE step is looked up with the symbol text as given (hle_find reads
 * its first 11 characters as a NID), as it always has been. */
static void *lookup_symbol(const Module *own, const char *symbol, const char *nid)
{
    if (own) {
        const uint64_t address = module_export(own, nid);
        if (address)
            return (void *)(uintptr_t)address;
    }
    const HleSymbol *h = hle_find(symbol);
    if (h && h->entry->address)
        return h->entry->address;
    return (void *)(uintptr_t)other_modules_export(own, nid);
}

/* orbisport (2026-11-16, Hollow Knight): the handle's own exports first (by the symbol's NID): Unity's
 * il2cpp resolves every DllImport into a plugin .prx this way; HLE-only lookups failed them all.
 * The first DLSYM_LOG_LIMIT lookups are logged. */
static ORBIS_ABI int32_t kernel_dlsym(int32_t handle, const char *symbol, void **addrp)
{
    if (!symbol || !addrp)
        return sce_error(K_EINVAL);
    char nid[12];
    nid_of(symbol, nid);
    const int count = orbis_module_count();
    Module *own = handle >= 1 && handle <= count ? orbis_module_get(handle - 1) : NULL;
    *addrp = lookup_symbol(own, symbol, nid);
    static volatile long logged;
    if (logged < DLSYM_LOG_LIMIT) {
        ++logged;
        printf("Runtime: sceKernelDlsym(%d '%s', '%s') -> %p\n", handle, own ? own->file : "?",
               symbol, *addrp);
    }
    return *addrp ? 0 : sce_error(K_ESRCH);
}
ORBIS_EXPORT("sceKernelDlsym", libkernel, kernel_dlsym, implemented)

/* SceKernelModuleSegmentInfo. */
typedef struct {
    uint64_t address;
    uint32_t size;
    int32_t prot;
} OrbisKernelModuleSegmentInfo;

/* SceKernelModuleInfoEx: name, id, TLS, init/fini, unwind tables, segments. */
typedef struct {
    uint64_t st_size;
    char name[256];
    int32_t id;
    uint32_t tls_index;
    uint64_t tls_init_addr;
    uint32_t tls_init_size;
    uint32_t tls_size;
    uint32_t tls_offset;
    uint32_t tls_align;
    uint64_t init_proc_addr;
    uint64_t fini_proc_addr;
    uint64_t reserved1;
    uint64_t reserved2;
    uint64_t eh_frame_hdr_addr;
    uint64_t eh_frame_addr;
    uint32_t eh_frame_hdr_size;
    uint32_t eh_frame_size;
    OrbisKernelModuleSegmentInfo segments[MODULE_INFO_SEGMENTS];
    uint32_t segment_count;
} OrbisKernelModuleInfoEx;

/* SceModuleInfoForUnwind: name, unwind tables, the first loadable segment. */
typedef struct {
    uint64_t st_size;
    char name[256];
    uint64_t eh_frame_hdr_addr;
    uint64_t eh_frame_addr;
    uint64_t eh_frame_size;
    uint64_t seg0_addr;
    uint64_t seg0_size;
} OrbisModuleInfoForUnwind;

/* The loaded module whose image holds `addr`, or NULL. */
static Module *find_module_by_address(uint64_t addr)
{
    const int count = orbis_module_count();
    for (int i = 0; i < count; ++i) {
        Module *m = orbis_module_get(i);
        if (!m || !m->base)
            continue;
        const uint64_t start = (uint64_t)(uintptr_t)m->base;
        if (addr >= start && addr < start + m->image_size)
            return m;
    }
    return NULL;
}

/* DWARF exception-header pointer encodings: format (low nibble), application (bits 4-6),
 * indirection (bit 7). */
enum {
    DW_EH_PE_ptr = 0x00,
    DW_EH_PE_uleb128 = 0x01,
    DW_EH_PE_udata2 = 0x02,
    DW_EH_PE_udata4 = 0x03,
    DW_EH_PE_udata8 = 0x04,
    DW_EH_PE_signed = 0x08,
    DW_EH_PE_sleb128 = 0x09,
    DW_EH_PE_sdata2 = 0x0A,
    DW_EH_PE_sdata4 = 0x0B,
    DW_EH_PE_sdata8 = 0x0C,
    DW_EH_PE_absptr = 0x00,
    DW_EH_PE_pcrel = 0x10,
    DW_EH_PE_textrel = 0x20,
    DW_EH_PE_datarel = 0x30,
    DW_EH_PE_funcrel = 0x40,
    DW_EH_PE_aligned = 0x50,
    DW_EH_PE_indirect = 0x80,
    DW_EH_PE_omit = 0xFF,
    DW_EH_PE_format_mask = 0x0F,
    DW_EH_PE_application_mask = 0x70,
};

/* Byte size of a fixed-size pointer format, and whether it is signed; 0 for the LEB128 and
 * unknown formats (not decoded). */
static int eh_format_size(uint8_t format, int *is_signed)
{
    *is_signed = 0;
    switch (format) {
    case DW_EH_PE_ptr:
        return (int)sizeof(uintptr_t);
    case DW_EH_PE_udata2:
        return 2;
    case DW_EH_PE_udata4:
        return 4;
    case DW_EH_PE_udata8:
        return 8;
    case DW_EH_PE_sdata2:
        *is_signed = 1;
        return 2;
    case DW_EH_PE_sdata4:
        *is_signed = 1;
        return 4;
    case DW_EH_PE_sdata8:
        *is_signed = 1;
        return 8;
    default:
        return 0;
    }
}

/* A little-endian value of `size` bytes at `p`, sign-extended when `is_signed`. */
static uint64_t read_value(const uint8_t *p, int size, int is_signed)
{
    uint64_t value = 0;
    memcpy(&value, p, (size_t)size);
    if (is_signed && size < 8) {
        const uint64_t sign = 1ull << (size * 8 - 1);
        value = (value ^ sign) - sign;
    }
    return value;
}

/* Decodes one encoded pointer at *cursor (advanced past it): 0 for DW_EH_PE_omit, an unsupported
 * format or a value past `end` (cursor unchanged); pc-relative values are relative to the value's
 * own address, data-relative ones to `datarel_base`; an indirect value is loaded from memory. */
static uint64_t decode_eh_ptr(const uint8_t **cursor, const uint8_t *end, uint8_t encoding,
                              uint64_t datarel_base)
{
    if (encoding == DW_EH_PE_omit)
        return 0;
    const uint8_t *p = *cursor;
    int is_signed;
    const int size = eh_format_size(encoding & DW_EH_PE_format_mask, &is_signed);
    if (!size || p + size > end)
        return 0;
    uint64_t result = read_value(p, size, is_signed);
    *cursor = p + size;
    switch (encoding & DW_EH_PE_application_mask) {
    case DW_EH_PE_pcrel:
        result += (uint64_t)(uintptr_t)p;
        break;
    case DW_EH_PE_datarel:
        result += datarel_base;
        break;
    default:
        break;
    }
    if ((encoding & DW_EH_PE_indirect) && result) {
        uint64_t deref = 0;
        memcpy(&deref, (const void *)(uintptr_t)result, sizeof(deref));
        result = deref;
    }
    return result;
}

/* The module's .eh_frame from its .eh_frame_hdr (version 1): its address, and its size up to the
 * header (when the header follows it) or to the end of the image. Both 0 when unknown. */
static void decode_module_eh_frame(const Module *m, uint64_t *out_eh_frame_addr,
                                   uint64_t *out_eh_frame_size)
{
    *out_eh_frame_addr = 0;
    *out_eh_frame_size = 0;
    if (!m || !m->base || !m->eh_frame_hdr_vaddr || !m->eh_frame_hdr_memsz)
        return;
    const uint8_t *start = (const uint8_t *)(m->base + m->eh_frame_hdr_vaddr);
    const uint8_t *end = start + m->eh_frame_hdr_memsz;
    if (end - start < 4 || start[0] != 1)
        return;
    const uint8_t *cursor = start + 4;
    const uint64_t eh_frame_ptr = decode_eh_ptr(&cursor, end, start[1], (uint64_t)(uintptr_t)start);
    if (!eh_frame_ptr)
        return;
    *out_eh_frame_addr = eh_frame_ptr;
    const uint64_t eh_hdr_addr = (uint64_t)(uintptr_t)start;
    const uint64_t img_end = (uint64_t)(uintptr_t)(m->base + m->image_size);
    if (eh_hdr_addr > eh_frame_ptr)
        *out_eh_frame_size = eh_hdr_addr - eh_frame_ptr;
    else if (img_end > eh_frame_ptr)
        *out_eh_frame_size = img_end - eh_frame_ptr;
}

/* The PS4 protection bits (read 1, write 2, exec 4) of ELF segment flags (R 4, W 2, X 1). */
static int32_t ps4_prot_of(uint32_t elf_flags)
{
    int32_t prot = 0;
    if (elf_flags & PF_R)
        prot |= PS4_PROT_READ;
    if (elf_flags & PF_W)
        prot |= PS4_PROT_WRITE;
    if (elf_flags & PF_X)
        prot |= PS4_PROT_EXEC;
    return prot;
}

/* The checks both module info queries make first: flags 3 and up are EINVAL (the info, when
 * given, cleared to `info_size` bytes); no info is EFAULT. 0 when the request may proceed. */
static int32_t info_request_error(int32_t flags, void *info, size_t info_size)
{
    if (flags >= MODULE_INFO_MAX_FLAGS) {
        if (info)
            memset(info, 0, info_size);
        return sce_error(K_EINVAL);
    }
    if (!info)
        return sce_error(K_EFAULT);
    return 0;
}

/* The TLS image, initializer and finalizer of `m` into its info. */
static void fill_tls_and_procs(OrbisKernelModuleInfoEx *ex, const Module *m)
{
    ex->tls_index = (uint32_t)m->tls_index;
    if (m->tls_vaddr) {
        ex->tls_init_addr = (uint64_t)(uintptr_t)(m->base + m->tls_vaddr);
        ex->tls_init_size = (uint32_t)m->tls_filesz;
        ex->tls_size = (uint32_t)m->tls_memsz;
        ex->tls_align = (uint32_t)m->tls_align;
    }
    if (m->has_init)
        ex->init_proc_addr = (uint64_t)(uintptr_t)(m->base + m->init_vaddr);
    if (m->fini_vaddr)
        ex->fini_proc_addr = (uint64_t)(uintptr_t)(m->base + m->fini_vaddr);
}

/* The unwind tables of `m` into its info: .eh_frame_hdr, and the .eh_frame it points to. */
static void fill_eh_frame(OrbisKernelModuleInfoEx *ex, const Module *m)
{
    if (!m->eh_frame_hdr_vaddr)
        return;
    ex->eh_frame_hdr_addr = (uint64_t)(uintptr_t)(m->base + m->eh_frame_hdr_vaddr);
    ex->eh_frame_hdr_size = (uint32_t)m->eh_frame_hdr_memsz;
    uint64_t eh_frame_addr = 0, eh_frame_size = 0;
    decode_module_eh_frame(m, &eh_frame_addr, &eh_frame_size);
    ex->eh_frame_addr = eh_frame_addr;
    ex->eh_frame_size = (uint32_t)eh_frame_size;
}

/* The first MODULE_INFO_SEGMENTS loadable and SCE RELRO segments of `m` into its info. */
static void fill_segments(OrbisKernelModuleInfoEx *ex, const Module *m)
{
    uint32_t seg_idx = 0;
    for (int i = 0; i < m->phnum && seg_idx < MODULE_INFO_SEGMENTS; ++i) {
        if (m->ph[i].type != PT_LOAD && m->ph[i].type != PT_SCE_RELRO)
            continue;
        ex->segments[seg_idx].address = (uint64_t)(uintptr_t)(m->base + m->ph[i].vaddr);
        ex->segments[seg_idx].size = (uint32_t)m->ph[i].memsz;
        ex->segments[seg_idx].prot = ps4_prot_of(m->ph[i].flags);
        seg_idx++;
    }
    ex->segment_count = seg_idx;
}

/* sceKernelGetModuleInfoFromAddr: the module holding `address` (ESRCH when none); id 1 for the
 * eboot, 2 for the others. */
static ORBIS_ABI int32_t kernel_get_module_info_from_addr(uint64_t address, int32_t flags,
                                                          void *info)
{
    const int32_t error = info_request_error(flags, info, sizeof(OrbisKernelModuleInfoEx));
    if (error)
        return error;
    Module *m = find_module_by_address(address);
    if (!m)
        return sce_error(K_ESRCH);
    OrbisKernelModuleInfoEx *ex = (OrbisKernelModuleInfoEx *)info;
    memset(ex, 0, sizeof(*ex));
    ex->st_size = sizeof(*ex);
    snprintf(ex->name, sizeof(ex->name), "%s", m->file);
    ex->id = m->is_main ? 1 : 2;
    fill_tls_and_procs(ex, m);
    fill_eh_frame(ex, m);
    fill_segments(ex, m);
    return 0;
}
ORBIS_EXPORT("sceKernelGetModuleInfoFromAddr", libkernel, kernel_get_module_info_from_addr,
             implemented)

/* sceKernelGetModuleInfoForUnwind: the unwind tables and first PT_LOAD segment of the module
 * holding `address` (ESRCH when none; EINVAL when the caller's st_size is too small). */
static ORBIS_ABI int32_t kernel_get_module_info_for_unwind(uintptr_t address, int32_t flags,
                                                           void *info)
{
    const int32_t error = info_request_error(flags, info, sizeof(OrbisModuleInfoForUnwind));
    if (error)
        return error;
    OrbisModuleInfoForUnwind *u = (OrbisModuleInfoForUnwind *)info;
    if (u->st_size < sizeof(OrbisModuleInfoForUnwind))
        return sce_error(K_EINVAL);
    Module *m = find_module_by_address((uint64_t)address);
    if (!m)
        return sce_error(K_ESRCH);
    memset(u, 0, sizeof(*u));
    u->st_size = sizeof(*u);
    snprintf(u->name, sizeof(u->name), "%s", m->file);
    if (m->eh_frame_hdr_vaddr) {
        u->eh_frame_hdr_addr = (uint64_t)(uintptr_t)(m->base + m->eh_frame_hdr_vaddr);
        uint64_t eh_frame_addr = 0, eh_frame_size = 0;
        decode_module_eh_frame(m, &eh_frame_addr, &eh_frame_size);
        u->eh_frame_addr = eh_frame_addr;
        u->eh_frame_size = eh_frame_size;
    }
    for (int i = 0; i < m->phnum; ++i) {
        if (m->ph[i].type == PT_LOAD) {
            u->seg0_addr = (uint64_t)(uintptr_t)(m->base + m->ph[i].vaddr);
            u->seg0_size = m->ph[i].memsz;
            break;
        }
    }
    return 0;
}
ORBIS_EXPORT("sceKernelGetModuleInfoForUnwind", libkernel, kernel_get_module_info_for_unwind,
             implemented)

/* Unwinders' program-header match: no match (0). */
static ORBIS_ABI int32_t elf_phdr_match_addr(void *info, uint64_t address)
{
    (void)info;
    (void)address;
    return 0;
}
ORBIS_EXPORT("__elf_phdr_match_addr", libkernel, elf_phdr_match_addr, implemented)

/* System module loads: every module the game needs is already linked, so 0 (and *res_out 0). */
static ORBIS_ABI int32_t sysmodule_load_module_internal_with_arg(uint32_t id, int32_t argc,
                                                                 const void *argv, uint64_t unk,
                                                                 int32_t *res_out)
{
    (void)id;
    (void)argc;
    (void)argv;
    (void)unk;
    if (res_out)
        *res_out = 0;
    return 0;
}
ORBIS_EXPORT("sceSysmoduleLoadModuleInternalWithArg", libSceSysmodule,
             sysmodule_load_module_internal_with_arg, implemented)
ORBIS_EXPORT("sceSysmoduleLoadModuleInternal", libSceSysmodule,
             sysmodule_load_module_internal_with_arg, implemented)
