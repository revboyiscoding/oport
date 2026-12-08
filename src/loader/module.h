// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* PS4 module reader and in-memory loader for SELF (plaintext or fake-signed) and ELF files:
 * parses the program headers and the dynamic linking data, maps the image, applies relocations
 * and sets the final page protections. */
#ifndef ORBIS_MODULE_H
#define ORBIS_MODULE_H

#include <stddef.h>
#include <stdint.h>

#define MAX_PHDRS 32
#define MAX_IDS   128

/* Bytes reserved right after each image for code the loader generates (SSE4a rewrite caves):
 * always within rel32 reach of the image's code. */
#define MODULE_CAVE_BYTES 0x10000

/* ELF program header types and flags used outside module.c. */
#define PT_LOAD 1
#define PF_X    1

/* One ELF program header. */
typedef struct {
    uint32_t type, flags;
    uint64_t offset, vaddr, paddr, filesz, memsz, align;
} Phdr;

/* A symbol a module exports: its NID, library and host address after loading. */
typedef struct {
    char nid[12];
    const char *library;
    uint64_t address;
    int is_data;
} Export;

/* An id-to-name entry of a module's library or module table. */
typedef struct {
    int id;
    const char *name;
} ModuleId;

/* A loaded PS4 module (eboot.bin or a .prx). */
typedef struct Module {
    /* Host path and file name ("eboot.bin", "libc.prx"). */
    char path[1024];
    char file[64];
    int is_main;

    /* The whole file and what its headers say. */
    uint8_t *data;
    size_t data_size;
    uint16_t elf_type;
    uint64_t entry;
    Phdr ph[MAX_PHDRS];
    int phnum;
    /* File bytes of each program header (NULL when it has none). */
    const uint8_t *segment[MAX_PHDRS];

    /* Dynamic linking tables: pointers into the dynlibdata segment, which is not loaded. */
    const uint8_t *dynlib;
    uint64_t dynlib_size;
    const char *strtab;
    uint64_t strsz;
    const uint8_t *symtab;
    uint64_t symtabsz;
    const uint8_t *rela;
    uint64_t relasz;
    const uint8_t *jmprel;
    uint64_t pltrelsz;
    uint64_t init_vaddr, fini_vaddr;
    int has_init;

    /* A module the game starts itself (outside sce_module): linked at boot, its initializer run
     * by sceKernelLoadStartModule with the game's arguments. */
    int deferred_start, started;

    ModuleId libs[MAX_IDS], mods[MAX_IDS];
    int nlibs, nmods;

    /* The loaded image, followed by MODULE_CAVE_BYTES of cave space. */
    uint8_t *base;
    uint64_t image_size;
    uint8_t *cave;

    /* TLS index: 1 = main (static TLS), 2.. = modules (dynamic TLS), 0 = none. */
    int tls_index;
    uint64_t tls_vaddr, tls_filesz, tls_memsz, tls_align;
    uint64_t procparam_vaddr;
    uint64_t eh_frame_hdr_vaddr, eh_frame_hdr_memsz;

    Export *exports;
    int nexports;
} Module;

/* A symbol table entry, decoded. `name` is "NID#L#M" for imports and exports. */
typedef struct {
    const char *name;
    uint8_t type, binding;
    uint16_t shndx;
    uint64_t value, size;
} Sym;

/* Host address of an undefined symbol `s` imported from `library` by module `m`. */
typedef uint64_t (*ResolveFn)(const Module *m, const Sym *s, const char *library, void *context);

/* Relocations applied, by kind. */
typedef struct {
    uint64_t relative, symbolic, imported, tls_mod, tls_off, tls_tp, weak_null, unsupported;
} RelocStats;

/* Reads and validates a SELF or ELF file. Returns 0, or prints why and returns -1. */
int module_open(Module *m, const char *path, const char *file);

/* As module_open, from a buffer (copied); `file` names it in messages. */
int module_open_memory(Module *m, const void *data, size_t size, const char *file);

/* Reserves the image (plus its cave space) and copies the loadable segments. */
int module_map(Module *m);

/* Collects the module's exported symbols (NID + library -> host address). */
void module_collect_exports(Module *m);

/* Applies the relocations; imports are bound through `resolve`. */
int module_relocate(Module *m, ResolveFn resolve, void *context, RelocStats *stats);

/* Sets the final page protections from the program headers. */
void module_protect(Module *m);

#endif
