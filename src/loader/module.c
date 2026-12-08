// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* SELF layout: a 32-byte header, one 32-byte entry per segment, then the ELF header and program
 * headers. A segment entry with the "blocked" flag holds the bytes of program header
 * (flags >> 20). Dynamic linking data lives in the PT_SCE_DYNLIBDATA segment, which is not
 * loaded into memory. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "loader/module.h"
#include "common/bytes.h"
#include "common/file_util.h"
#include "common/nid.h"
#include "runtime/runtime.h"

#define SELF_MAGIC          "\x4f\x15\x3d\x1d"
#define SELF_HEADER_SIZE    32
#define SELF_ENTRY_SIZE     32
#define SELF_SEG_ENCRYPTED  0x2
#define SELF_SEG_COMPRESSED 0x8
#define SELF_SEG_BLOCKED    0x800

#define ELF_HEADER_SIZE 64
#define ELF_MACHINE_X64 62
#define PHDR_SIZE       56
#define DYN_SIZE        16
#define SYM_SIZE        24
#define RELA_SIZE       24
#define MODULE_MIN_SIZE (ELF_HEADER_SIZE + 1)
#define IMAGE_ALIGN     0x10000
#define PAGE_SIZE       0x1000

#define PT_DYNAMIC        2
#define PT_TLS            7
#define PT_SCE_DYNLIBDATA 0x61000000
#define PT_SCE_PROCPARAM  0x61000001
#define PT_SCE_RELRO      0x61000010
#define PT_GNU_EH_FRAME   0x6474e550

#define DT_INIT              12
#define DT_FINI              13
#define DT_SCE_MODULE_INFO   0x6100000D
#define DT_SCE_NEEDED_MODULE 0x6100000F
#define DT_SCE_EXPORT_LIB    0x61000013
#define DT_SCE_IMPORT_LIB    0x61000015
#define DT_SCE_JMPREL        0x61000029
#define DT_SCE_PLTRELSZ      0x6100002D
#define DT_SCE_RELA          0x6100002F
#define DT_SCE_RELASZ        0x61000031
#define DT_SCE_STRTAB        0x61000035
#define DT_SCE_STRSZ         0x61000037
#define DT_SCE_SYMTAB        0x61000039
#define DT_SCE_SYMTABSZ      0x6100003F

#define STB_GLOBAL 1
#define STB_WEAK   2
#define STT_OBJECT 1
#define STT_FUNC   2
#define SHN_ABS    0xFFF1

#define R_X86_64_64        1
#define R_X86_64_GLOB_DAT  6
#define R_X86_64_JUMP_SLOT 7
#define R_X86_64_RELATIVE  8
#define R_X86_64_DTPMOD64  16
#define R_X86_64_DTPOFF64  17
#define R_X86_64_TPOFF64   18

/* Prints why module `m` cannot be loaded; returns -1. */
static int fail(Module *m, const char *why)
{
    fprintf(stderr, "LOADER: %s: %s\n", m->file, why);
    return -1;
}

/* Clears `m` and records its host path and file name. */
static void module_reset(Module *m, const char *path, const char *file)
{
    memset(m, 0, sizeof(*m));
    snprintf(m->path, sizeof(m->path), "%s", path);
    snprintf(m->file, sizeof(m->file), "%s", file);
}

/* The ELF header inside the file: right after the segment table of a SELF, or at the start of
 * a plain ELF. *is_self says which. NULL (reason printed) for anything else. */
static const uint8_t *locate_elf(Module *m, int *is_self)
{
    const uint8_t *d = m->data;
    *is_self = !memcmp(d, SELF_MAGIC, 4);
    if (*is_self) {
        size_t elf_offset = SELF_HEADER_SIZE + (size_t)rd_le16(d + 24) * SELF_ENTRY_SIZE;
        if (elf_offset + ELF_HEADER_SIZE > m->data_size) {
            fail(m, "truncated SELF");
            return NULL;
        }
        return d + elf_offset;
    }
    if (!memcmp(d,
                "\x7f"
                "ELF",
                4))
        return d;
    fail(m, "not a PS4 SELF or ELF");
    return NULL;
}

/* Reads the ELF header fields and the program headers. */
static int read_program_headers(Module *m, const uint8_t *elf)
{
    if (memcmp(elf,
               "\x7f"
               "ELF\x02\x01",
               6) ||
        rd_le16(elf + 18) != ELF_MACHINE_X64)
        return fail(m, "not a little-endian x86-64 ELF");
    m->elf_type = rd_le16(elf + 16);
    m->entry = rd_le64(elf + 24);
    uint64_t phoff = rd_le64(elf + 32);
    m->phnum = rd_le16(elf + 56);
    if (m->phnum <= 0 || m->phnum > MAX_PHDRS || rd_le16(elf + 54) != PHDR_SIZE)
        return fail(m, "unsupported program headers");
    if ((size_t)(elf - m->data) + phoff + (size_t)m->phnum * PHDR_SIZE > m->data_size)
        return fail(m, "program headers out of file");
    for (int i = 0; i < m->phnum; ++i) {
        const uint8_t *p = elf + phoff + (size_t)i * PHDR_SIZE;
        Phdr *h = &m->ph[i];
        h->type = rd_le32(p);
        h->flags = rd_le32(p + 4);
        h->offset = rd_le64(p + 8);
        h->vaddr = rd_le64(p + 16);
        h->paddr = rd_le64(p + 24);
        h->filesz = rd_le64(p + 32);
        h->memsz = rd_le64(p + 40);
        h->align = rd_le64(p + 48);
    }
    return 0;
}

/* File bytes of each program header of a SELF, from its segment table. Encrypted or compressed
 * segments are refused (a decrypted dump is needed). */
static int locate_self_segments(Module *m)
{
    const uint8_t *d = m->data;
    uint16_t count = rd_le16(d + 24);
    for (int i = 0; i < count; ++i) {
        const uint8_t *s = d + SELF_HEADER_SIZE + (size_t)i * SELF_ENTRY_SIZE;
        uint64_t flags = rd_le64(s), offset = rd_le64(s + 8), size = rd_le64(s + 16);
        if (!(flags & SELF_SEG_BLOCKED))
            continue;
        int index = (int)(flags >> 20);
        if (flags & SELF_SEG_ENCRYPTED)
            return fail(m, "encrypted segment (needs a decrypted dump)");
        if (flags & SELF_SEG_COMPRESSED)
            return fail(m, "compressed segment (unsupported)");
        if (index >= m->phnum || offset + size > m->data_size)
            return fail(m, "bad SELF segment");
        if (size < m->ph[index].filesz)
            return fail(m, "SELF segment shorter than its program header");
        m->segment[index] = d + offset;
    }
    return 0;
}

/* File bytes of each program header of a plain ELF: at the header's file offset. */
static void locate_elf_segments(Module *m)
{
    for (int i = 0; i < m->phnum; ++i)
        if (m->ph[i].filesz && m->ph[i].offset + m->ph[i].filesz <= m->data_size)
            m->segment[i] = m->data + m->ph[i].offset;
}

/* Records the TLS, process parameter and unwind segments, and returns the indices of the
 * dynlibdata and dynamic segments (-1 when absent). */
static void note_special_segments(Module *m, int *dynlib, int *dynamic)
{
    *dynlib = *dynamic = -1;
    for (int i = 0; i < m->phnum; ++i) {
        const Phdr *h = &m->ph[i];
        switch (h->type) {
        case PT_SCE_DYNLIBDATA:
            *dynlib = i;
            break;
        case PT_DYNAMIC:
            *dynamic = i;
            break;
        case PT_TLS:
            m->tls_vaddr = h->vaddr;
            m->tls_filesz = h->filesz;
            m->tls_memsz = h->memsz;
            m->tls_align = h->align ? h->align : 16;
            break;
        case PT_SCE_PROCPARAM:
            m->procparam_vaddr = h->vaddr;
            break;
        case PT_GNU_EH_FRAME:
            m->eh_frame_hdr_vaddr = h->vaddr;
            m->eh_frame_hdr_memsz = h->memsz;
            break;
        }
    }
}

/* Reads the string, symbol and relocation tables from the dynamic section `table` (`size`
 * bytes); their offsets are relative to the dynlibdata segment. */
static int read_dynamic_tables(Module *m, const uint8_t *table, uint64_t size)
{
    uint64_t strtab = 0, symtab = 0, rela = 0, jmprel = 0;
    for (uint64_t pos = 0; pos + DYN_SIZE <= size; pos += DYN_SIZE) {
        uint64_t tag = rd_le64(table + pos), value = rd_le64(table + pos + 8);
        if (!tag)
            break;
        switch (tag) {
        case DT_INIT:
            m->init_vaddr = value;
            m->has_init = 1;
            break;
        case DT_FINI:
            m->fini_vaddr = value;
            break;
        case DT_SCE_STRTAB:
            strtab = value;
            break;
        case DT_SCE_STRSZ:
            m->strsz = value;
            break;
        case DT_SCE_SYMTAB:
            symtab = value;
            break;
        case DT_SCE_SYMTABSZ:
            m->symtabsz = value;
            break;
        case DT_SCE_RELA:
            rela = value;
            break;
        case DT_SCE_RELASZ:
            m->relasz = value;
            break;
        case DT_SCE_JMPREL:
            jmprel = value;
            break;
        case DT_SCE_PLTRELSZ:
            m->pltrelsz = value;
            break;
        }
    }
    if (strtab + m->strsz > m->dynlib_size || symtab + m->symtabsz > m->dynlib_size ||
        rela + m->relasz > m->dynlib_size || jmprel + m->pltrelsz > m->dynlib_size)
        return fail(m, "dynamic tables out of range");
    m->strtab = (const char *)m->dynlib + strtab;
    m->symtab = m->dynlib + symtab;
    m->rela = m->dynlib + rela;
    m->jmprel = m->dynlib + jmprel;
    return 0;
}

/* Reads the library and module id tables (import and export entries both): each value holds a
 * string table offset in its low 32 bits and the id in its top 16. */
static int read_id_tables(Module *m, const uint8_t *table, uint64_t size)
{
    for (uint64_t pos = 0; pos + DYN_SIZE <= size; pos += DYN_SIZE) {
        uint64_t tag = rd_le64(table + pos), value = rd_le64(table + pos + 8);
        if (!tag)
            break;
        int is_lib = tag == DT_SCE_EXPORT_LIB || tag == DT_SCE_IMPORT_LIB;
        int is_mod = tag == DT_SCE_MODULE_INFO || tag == DT_SCE_NEEDED_MODULE;
        if (!is_lib && !is_mod)
            continue;
        uint32_t name = (uint32_t)value;
        if (name >= m->strsz)
            return fail(m, "bad library name");
        ModuleId entry = {(int)(value >> 48), m->strtab + name};
        if (is_lib && m->nlibs < MAX_IDS)
            m->libs[m->nlibs++] = entry;
        if (is_mod && m->nmods < MAX_IDS)
            m->mods[m->nmods++] = entry;
    }
    return 0;
}

/* Finds the dynamic section inside the dynlibdata segment and reads its tables. */
static int read_dynamic_linking(Module *m)
{
    int dl, dyn;
    note_special_segments(m, &dl, &dyn);
    if (dl < 0 || dyn < 0 || !m->segment[dl])
        return fail(m, "no dynamic linking data");
    m->dynlib = m->segment[dl];
    m->dynlib_size = m->ph[dl].filesz;
    uint64_t start = m->ph[dyn].offset - m->ph[dl].offset;
    if (m->ph[dyn].offset < m->ph[dl].offset || start + m->ph[dyn].filesz > m->dynlib_size)
        return fail(m, "dynamic section outside dynlibdata");
    const uint8_t *table = m->dynlib + start;
    if (read_dynamic_tables(m, table, m->ph[dyn].filesz))
        return -1;
    return read_id_tables(m, table, m->ph[dyn].filesz);
}

/* Parses the file in m->data: ELF header, program headers, segments, dynamic linking data. */
static int module_parse(Module *m)
{
    int is_self;
    const uint8_t *elf = locate_elf(m, &is_self);
    if (!elf || read_program_headers(m, elf))
        return -1;
    if (is_self) {
        if (locate_self_segments(m))
            return -1;
    } else {
        locate_elf_segments(m);
    }
    return read_dynamic_linking(m);
}

int module_open(Module *m, const char *path, const char *file)
{
    module_reset(m, path, file);
    FileReadStatus status = file_read_all(path, MODULE_MIN_SIZE, SIZE_MAX, &m->data, &m->data_size);
    if (status != FILE_READ_OK)
        return fail(m, file_read_error(status));
    return module_parse(m);
}

int module_open_memory(Module *m, const void *data, size_t size, const char *file)
{
    char path[sizeof(m->path)];
    snprintf(path, sizeof(path), "<pkg>/%s", file);
    module_reset(m, path, file);
    if (!data || size < MODULE_MIN_SIZE)
        return fail(m, "invalid module memory");
    m->data = malloc(size);
    if (!m->data)
        return fail(m, "out of memory");
    memcpy(m->data, data, size);
    m->data_size = size;
    return module_parse(m);
}

/* Symbol `index` of the symbol table, decoded. Returns 0, or -1 when out of range. */
static int module_symbol(const Module *m, uint32_t index, Sym *out)
{
    if ((uint64_t)index * SYM_SIZE + SYM_SIZE > m->symtabsz)
        return -1;
    const uint8_t *s = m->symtab + (size_t)index * SYM_SIZE;
    uint32_t name = rd_le32(s);
    out->name = name < m->strsz ? m->strtab + name : "";
    out->type = s[4] & 15;
    out->binding = s[4] >> 4;
    out->shndx = rd_le16(s + 6);
    out->value = rd_le64(s + 8);
    out->size = rd_le64(s + 16);
    return 0;
}

/* Library name of the "#L" part of a "NID#L#M" symbol name, or NULL. */
static const char *module_library_of(const Module *m, const char *symbol_name)
{
    const char *a = strchr(symbol_name, '#');
    const char *b = a ? strchr(a + 1, '#') : NULL;
    if (!b)
        return NULL;
    int id = nid_decode_id(a + 1, (size_t)(b - a - 1));
    for (int i = 0; i < m->nlibs; ++i)
        if (m->libs[i].id == id)
            return m->libs[i].name;
    return NULL;
}

/* 1 for the segment types copied into the image. */
static int is_loaded_segment(const Phdr *h)
{
    return h->type == PT_LOAD || h->type == PT_SCE_RELRO;
}

int module_map(Module *m)
{
    uint64_t end = 0;
    for (int i = 0; i < m->phnum; ++i)
        if (is_loaded_segment(&m->ph[i]) && m->ph[i].vaddr + m->ph[i].memsz > end)
            end = m->ph[i].vaddr + m->ph[i].memsz;
    if (!end || end > (uint64_t)1 << 32)
        return fail(m, "bad image size");
    m->image_size = align_up(end, IMAGE_ALIGN);
    m->base = host_reserve_image(m->image_size + MODULE_CAVE_BYTES);
    if (!m->base)
        return fail(m, "cannot reserve image memory");
    m->cave = m->base + m->image_size;
    for (int i = 0; i < m->phnum; ++i) {
        const Phdr *h = &m->ph[i];
        if (!is_loaded_segment(h))
            continue;
        if (h->filesz > h->memsz)
            return fail(m, "segment filesz > memsz");
        if (h->filesz && !m->segment[i])
            return fail(m, "loadable segment has no file data");
        if (h->filesz)
            memcpy(m->base + h->vaddr, m->segment[i], h->filesz);
    }
    return 0;
}

/* 1 for a defined global or weak function or object named "NID#L#M" (an 11-character NID). */
static int is_export(const Sym *s)
{
    if (!s->shndx || (s->binding != STB_GLOBAL && s->binding != STB_WEAK))
        return 0;
    if (s->type != STT_OBJECT && s->type != STT_FUNC)
        return 0;
    const char *hash = strchr(s->name, '#');
    return hash && hash - s->name == 11;
}

void module_collect_exports(Module *m)
{
    uint32_t count = (uint32_t)(m->symtabsz / SYM_SIZE);
    m->exports = calloc(count ? count : 1, sizeof(Export));
    for (uint32_t i = 0; i < count; ++i) {
        Sym s;
        if (module_symbol(m, i, &s) || !is_export(&s))
            continue;
        Export *e = &m->exports[m->nexports++];
        memcpy(e->nid, s.name, 11);
        e->nid[11] = 0;
        e->library = module_library_of(m, s.name);
        e->address = (uint64_t)(uintptr_t)m->base + s.value;
        e->is_data = s.type == STT_OBJECT;
    }
}

/* Value of a 64-bit symbol relocation (R_X86_64_64, GLOB_DAT, JUMP_SLOT): a symbol defined in the
 * module, 0 for a weak undefined one without a NID (module_start and the like), or an import
 * bound through `resolve`. */
static uint64_t symbol_value(Module *m, const Sym *s, int64_t addend, ResolveFn resolve,
                             void *context, RelocStats *st)
{
    uint64_t base = (uint64_t)(uintptr_t)m->base;
    if (s->shndx) {
        st->symbolic++;
        return (s->shndx == SHN_ABS ? s->value : base + s->value) + (uint64_t)addend;
    }
    if (!strchr(s->name, '#') && s->binding == STB_WEAK) {
        st->weak_null++;
        return 0;
    }
    st->imported++;
    return resolve(m, s, module_library_of(m, s->name), context) + (uint64_t)addend;
}

/* Value of one relocation of `type` into *value. Returns 0, 1 for an unsupported type (counted
 * and skipped), or -1 for a relocation that cannot be applied. TLS: DTPMOD64 names the module's
 * own TLS block (a defined symbol, or the unnamed section symbol modules use); TPOFF64 is static
 * TLS below the thread pointer, valid only in the main executable. */
static int relocation_value(Module *m, uint32_t type, const Sym *s, int64_t addend,
                            ResolveFn resolve, void *context, RelocStats *st, uint64_t *value)
{
    uint64_t tls_offset = align_up(m->tls_memsz, m->tls_align ? m->tls_align : 1);
    switch (type) {
    case R_X86_64_RELATIVE:
        st->relative++;
        *value = (uint64_t)(uintptr_t)m->base + (uint64_t)addend;
        return 0;
    case R_X86_64_64:
    case R_X86_64_GLOB_DAT:
    case R_X86_64_JUMP_SLOT:
        *value = symbol_value(m, s, addend, resolve, context, st);
        return 0;
    case R_X86_64_DTPMOD64:
        if ((s->shndx == 0 && s->name[0]) || !m->tls_index)
            return fail(m, "external TLS module reference");
        st->tls_mod++;
        *value = (uint64_t)m->tls_index;
        return 0;
    case R_X86_64_DTPOFF64:
        st->tls_off++;
        *value = s->value + (uint64_t)addend;
        return 0;
    case R_X86_64_TPOFF64:
        if (!m->is_main)
            return fail(m, "TPOFF64 outside the main executable");
        st->tls_tp++;
        *value = s->value + (uint64_t)addend - tls_offset;
        return 0;
    }
    st->unsupported++;
    return 1;
}

/* Applies one relocation table (`size` bytes of 24-byte Elf64_Rela entries). */
static int relocate_table(Module *m, const uint8_t *table, uint64_t size, ResolveFn resolve,
                          void *context, RelocStats *st)
{
    for (uint64_t pos = 0; pos + RELA_SIZE <= size; pos += RELA_SIZE) {
        uint64_t offset = rd_le64(table + pos), info = rd_le64(table + pos + 8);
        int64_t addend = (int64_t)rd_le64(table + pos + 16);
        uint32_t type = (uint32_t)info, symbol = (uint32_t)(info >> 32);
        if (offset + 8 > m->image_size)
            return fail(m, "relocation outside image");
        Sym s = {0};
        if (type != R_X86_64_RELATIVE && module_symbol(m, symbol, &s))
            return fail(m, "relocation symbol out of range");
        uint64_t value;
        int result = relocation_value(m, type, &s, addend, resolve, context, st, &value);
        if (result < 0)
            return -1;
        if (result > 0) {
            fprintf(stderr, "LOADER: %s: unsupported relocation type %u at 0x%llx\n", m->file, type,
                    (unsigned long long)offset);
            continue;
        }
        memcpy(m->base + offset, &value, 8);
    }
    return 0;
}

int module_relocate(Module *m, ResolveFn resolve, void *context, RelocStats *stats)
{
    if (relocate_table(m, m->rela, m->relasz, resolve, context, stats))
        return -1;
    return relocate_table(m, m->jmprel, m->pltrelsz, resolve, context, stats);
}

/* Only PT_LOAD segments are protected: RELRO may share pages with data, so it stays writable. */
void module_protect(Module *m)
{
    for (int i = 0; i < m->phnum; ++i) {
        const Phdr *h = &m->ph[i];
        if (h->type != PT_LOAD)
            continue;
        uint64_t start = align_down(h->vaddr, PAGE_SIZE);
        uint64_t end = align_up(h->vaddr + h->memsz, PAGE_SIZE);
        host_protect(m->base + start, end - start, h->flags & 7);
    }
}
