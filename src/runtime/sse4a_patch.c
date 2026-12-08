// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Load-time rewrite of AMD SSE4a EXTRQ (register form) on CPUs without SSE4a (all Intel CPUs).
 *
 * PS4 code is built for the Jaguar CPU and uses EXTRQ for bit-field unpacking (inFamous Second
 * Son: 96 sites, vertex and animation decoding). On Intel each one raises #UD and the exception
 * handler emulates it (runtime/crash.c): correct, but ~167,000 exceptions per second in
 * gameplay. Here each site is replaced by a jump into a small native routine (a "cave").
 *
 * Red-zone & decode safety rules:
 *  - JMP to the cave, which adjusts RSP by 128 bytes (LEA, flags untouched) before saving any
 *    registers so the x86-64 red zone is never clobbered;
 *  - a 4-byte EXTRQ needs the next instruction moved into the cave; only fully decoded,
 *    non-RIP-relative VEX instructions are relocated, and only when no relative branch targets
 *    their first byte; every other site keeps the exception path.
 * ORBIS_SSE4A_PATCH=0 disables the rewrite (all sites go through the exception handler). */
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <cpuid.h>
#include <windows.h>
#endif
#include "runtime.h"
#include "common/x86.h"
#include "loader/module.h"

#ifdef _WIN32

/* Most bytes one site's cave can take (~100 used). */
#define CAVE_MAX 128
/* EXTRQ is only looked for where 16 bytes remain (its own 4-5 and a moved VEX instruction). */
#define SITE_WINDOW 16
/* The red zone the cave steps over before it saves anything. */
#define RED_ZONE 128

/* lea rsp, [rsp-128] */
static const uint8_t cave_lea_down[] = {0x48, 0x8D, 0xA4, 0x24, 0x80, 0xFF, 0xFF, 0xFF};
/* push rax; push rcx; push rdx; pushfq */
static const uint8_t cave_save[] = {0x50, 0x51, 0x52, 0x9C};
/* rax = (rax >> idx) & mask(len) from rdx = control (idx = rdx[13:8], len = rdx[5:0], 0 = 64). */
static const uint8_t cave_extract[] = {
    /* mov rcx, rdx */
    0x48,
    0x89,
    0xD1,
    /* shr rcx, 8 */
    0x48,
    0xC1,
    0xE9,
    0x08,
    /* and ecx, 63 (idx) */
    0x83,
    0xE1,
    0x3F,
    /* shr rax, cl */
    0x48,
    0xD3,
    0xE8,
    /* and edx, 63 (len) */
    0x83,
    0xE2,
    0x3F,
    /* je +18: len 0 means all 64 bits, over the 5 masking instructions */
    0x74,
    0x12,
    /* mov ecx, edx */
    0x89,
    0xD1,
    /* mov rdx, 1 */
    0x48,
    0xC7,
    0xC2,
    0x01,
    0x00,
    0x00,
    0x00,
    /* shl rdx, cl */
    0x48,
    0xD3,
    0xE2,
    /* dec rdx */
    0x48,
    0xFF,
    0xCA,
    /* and rax, rdx */
    0x48,
    0x21,
    0xD0,
};
/* popfq; pop rdx; pop rcx; pop rax */
static const uint8_t cave_restore[] = {0x9D, 0x5A, 0x59, 0x58};
/* lea rsp, [rsp+128] */
static const uint8_t cave_lea_up[] = {0x48, 0x8D, 0xA4, 0x24, 0x80, 0x00, 0x00, 0x00};

/* One EXTRQ xmm<dst>, xmm<ctrl> (register form) found in code. */
typedef struct {
    /* 4 (66 0F 79 ModRM) or 5 (with a REX prefix) */
    size_t length;
    unsigned dst, ctrl;
} Extrq;

/* What check_site decided for one EXTRQ. */
typedef enum {
    SITE_PATCH,
    SITE_NEXT_NOT_MOVABLE,
    SITE_BRANCH_TARGET,
} SiteCheck;

/* State of rewriting one module: its cave (opened at the first rewritten site) and the counts for
 * the summary line. */
typedef struct {
    Module *m;
    uint8_t *cave, *cave_p;
    uint64_t patched5, patched4, skip_next, skip_target, skip_room;
} PatchState;

/* Disassembler-confirmed sites (image offsets) from games/<TITLE>/sse4a_safe.txt. */
static uint64_t *safe_sites;
static size_t safe_count;

/* 1 when the CPU has SSE4a (CPUID 0x80000001 ECX bit 6): nothing to rewrite then. */
static int cpu_has_sse4a(void)
{
    unsigned int eax, ebx, ecx, edx;
    if (!__get_cpuid(0x80000000, &eax, &ebx, &ecx, &edx) || eax < 0x80000001)
        return 0;
    __get_cpuid(0x80000001, &eax, &ebx, &ecx, &edx);
    return (ecx & (1u << 6)) != 0;
}

/* 0 when ORBIS_SSE4A_PATCH=0, else 1 (read once). */
static int patch_enabled(void)
{
    static int enabled = -1;
    if (enabled < 0) {
        const char *e = getenv("ORBIS_SSE4A_PATCH");
        enabled = !(e && e[0] == '0');
    }
    return enabled;
}

/* Length of a VEX-encoded instruction at p (C4/C5 prefix), or 0 when it cannot be moved safely:
 * unknown shape, or a RIP-relative memory operand (its displacement is relative to where it is).
 * vzeroupper/vzeroall (map 1, 77) have no ModRM. Immediates: every map 3 (0F3A) instruction has
 * one; in map 1 (0F) opcodes 70-73 (pshufd, shifts by an immediate), C2 (cmpps), C4/C5
 * (pinsrw/pextrw), C6 (shufps); map 2 (0F38) none. A SIB with base 101 and mod 00 has a disp32. */
static size_t vex_movable_len(const uint8_t *p)
{
    size_t at;
    unsigned map, opcode;
    if (p[0] == 0xC5) {
        map = 1;
        opcode = p[2];
        at = 3;
    } else if (p[0] == 0xC4) {
        map = p[1] & 0x1F;
        opcode = p[3];
        at = 4;
        if (map < 1 || map > 3)
            return 0;
    } else {
        return 0;
    }
    if (map == 1 && opcode == 0x77)
        return at;
    const uint8_t modrm = p[at++];
    const unsigned mod = modrm >> 6, rm = modrm & 7;
    if (mod != 3) {
        if (mod == 0 && rm == 5)
            return 0;
        if (rm == 4) {
            const uint8_t sib = p[at++];
            if (mod == 0 && (sib & 7) == 5)
                at += 4;
        }
        if (mod == 1)
            at += 1;
        else if (mod == 2)
            at += 4;
    }
    int imm = 0;
    if (map == 3)
        imm = 1;
    else if (map == 1 && ((opcode >= 0x70 && opcode <= 0x73) || opcode == 0xC2 || opcode == 0xC4 ||
                          opcode == 0xC5 || opcode == 0xC6))
        imm = 1;
    return at + (size_t)imm;
}

/* Sets bit `target` in `bits` when it lies in [0, size). */
static inline void mark_target(uint8_t *bits, uint64_t size, int64_t target)
{
    if (target >= 0 && (uint64_t)target < size)
        bits[target >> 3] |= (uint8_t)(1u << (target & 7));
}

/* Byte offsets some relative jump or call could target, over-approximated by reading every byte
 * as a possible opcode (a false hit only keeps a site on the exception path): call/jmp rel32,
 * jmp/jcc/loop rel8, jcc rel32. NULL when out of memory. */
static uint8_t *branch_targets(const uint8_t *code, uint64_t size)
{
    uint8_t *bits = calloc((size_t)(size / 8 + 1), 1);
    if (!bits)
        return NULL;
    for (uint64_t i = 0; i < size; ++i) {
        const uint8_t b = code[i];
        if ((b == X86_CALL_REL32 || b == X86_JMP_REL32) && i + 5 <= size) {
            int32_t rel;
            memcpy(&rel, code + i + 1, 4);
            mark_target(bits, size, (int64_t)i + 5 + rel);
        } else if ((b == 0xEB || (b >= 0x70 && b <= 0x7F) || (b >= 0xE0 && b <= 0xE3)) &&
                   i + 2 <= size) {
            mark_target(bits, size, (int64_t)i + 2 + (int8_t)code[i + 1]);
        }
        if (b == 0x0F && i + 6 <= size && code[i + 1] >= 0x80 && code[i + 1] <= 0x8F) {
            int32_t rel;
            memcpy(&rel, code + i + 2, 4);
            mark_target(bits, size, (int64_t)i + 6 + rel);
        }
    }
    return bits;
}

/* Opens the sse4a_safe.txt of this title into `path` (exe in build\out-a1, layout since
 * 2026-11-15: <repo>\data\games; older layout: <exe>\..\games). NULL when there is none. */
static FILE *open_safe_sites(char *path, size_t size)
{
    const DWORD n = GetModuleFileNameA(NULL, path, (DWORD)size);
    if (!n || n >= size)
        return NULL;
    char *slash = strrchr(path, '\\');
    if (!slash)
        return NULL;
    const size_t room = size - (size_t)(slash - path);
    snprintf(slash, room, "\\..\\..\\data\\games\\%s\\sse4a_safe.txt", orbis_title_id());
    FILE *f = fopen(path, "r");
    if (f)
        return f;
    snprintf(slash, room, "\\..\\games\\%s\\sse4a_safe.txt", orbis_title_id());
    return fopen(path, "r");
}

/* 1 and *offset when `line` is only a hex number (comments and blank lines are not). */
static int parse_site_line(const char *line, uint64_t *offset)
{
    size_t hex = 0;
    while (isxdigit((unsigned char)line[hex]))
        hex++;
    if (!hex || (line[hex] != '\n' && line[hex] != '\r' && line[hex] != 0))
        return 0;
    *offset = strtoull(line, NULL, 16);
    return 1;
}

/* Reads the disassembler-confirmed sites once (games/<TITLE>/sse4a_safe.txt: image offsets of the
 * sites a full disassembly found safe): the byte-pattern check over-approximates branch
 * targets, and in inFamous it kept 8 hot sites on the exception path (~1M exceptions per run,
 * stutters, 2026-10-27). */
static void load_safe_sites(void)
{
    static int loaded;
    if (loaded)
        return;
    loaded = 1;
    char path[MAX_PATH];
    FILE *f = open_safe_sites(path, sizeof(path));
    if (!f)
        return;
    char line[512];
    size_t cap = 0;
    uint64_t offset;
    while (fgets(line, sizeof(line), f)) {
        if (!parse_site_line(line, &offset))
            continue;
        if (safe_count == cap) {
            cap = cap ? cap * 2 : 128;
            uint64_t *grown = realloc(safe_sites, cap * sizeof(*safe_sites));
            if (!grown)
                break;
            safe_sites = grown;
        }
        safe_sites[safe_count++] = offset;
    }
    fclose(f);
    printf("SSE4a: %zu disassembler-checked sites from %s\n", safe_count, path);
}

/* 1 when the image offset is a disassembler-confirmed site. */
static int confirmed_safe(uint64_t offset)
{
    for (size_t i = 0; i < safe_count; ++i)
        if (safe_sites[i] == offset)
            return 1;
    return 0;
}

/* 1 and *x when an EXTRQ register form starts at p: 66 [REX] 0F 79 ModRM with mod 11. */
static int decode_extrq(const uint8_t *p, Extrq *x)
{
    if (p[0] != 0x66)
        return 0;
    size_t k = 1;
    uint8_t rex = 0;
    if ((p[k] & 0xF0) == 0x40)
        rex = p[k++];
    if (p[k] != 0x0F || p[k + 1] != 0x79 || (p[k + 2] >> 6) != 3)
        return 0;
    const uint8_t modrm = p[k + 2];
    x->length = k + 3;
    x->dst = ((modrm >> 3) & 7) | ((rex & 4) ? 8 : 0);
    x->ctrl = (modrm & 7) | ((rex & 1) ? 8 : 0);
    return 1;
}

/* Whether the EXTRQ at code[i] can be rewritten. A 5-byte one always can; a 4-byte one needs its
 * next instruction (*moved bytes) to be a movable VEX instruction that no relative branch may
 * target, unless the main module's disassembler list confirms the site. *targets is built on
 * first need. */
static SiteCheck check_site(const Module *m, const Phdr *ph, const uint8_t *code, uint64_t size,
                            uint64_t i, const Extrq *x, uint8_t **targets, size_t *moved)
{
    *moved = 0;
    if (x->length != 4)
        return SITE_PATCH;
    *moved = vex_movable_len(code + i + 4);
    if (!*moved)
        return SITE_NEXT_NOT_MOVABLE;
    if (!*targets)
        *targets = branch_targets(code, size);
    const uint64_t next = i + 4;
    if (*targets && !((*targets)[next >> 3] & (1u << (next & 7))))
        return SITE_PATCH;
    if (m->is_main)
        load_safe_sites();
    return m->is_main && confirmed_safe(ph->vaddr + i) ? SITE_PATCH : SITE_BRANCH_TARGET;
}

/* Makes the space the loader reserved after the image (module.c, MODULE_CAVE_BYTES; searching for
 * free memory nearby depended on the address-space layout and failed in some runs) writable code.
 * 0 when there is none. */
static int open_cave(PatchState *st)
{
    DWORD old;
    if (!st->m->cave ||
        !VirtualProtect(st->m->cave, MODULE_CAVE_BYTES, PAGE_EXECUTE_READWRITE, &old)) {
        printf("SSE4a: no cave space after %s; exception path only\n", st->m->file);
        return 0;
    }
    st->cave = st->cave_p = st->m->cave;
    return 1;
}

/* Appends `n` bytes at the cave cursor. */
static void emit(uint8_t **p, const uint8_t *bytes, size_t n)
{
    memcpy(*p, bytes, n);
    *p += n;
}

/* Cave body for EXTRQ xmm<dst>, xmm<ctrl>: dst[63:0] = (dst >> idx) & mask(len), len 0 = 64;
 * idx = ctrl[13:8], len = ctrl[5:0]; dst[127:64] kept (undefined per AMD). Steps RSP below the red
 * zone, saves rax/rcx/rdx and flags, movq rax <- xmm<dst> and rdx <- xmm<ctrl>, extracts,
 * pinsrq xmm<dst> <- rax (lane 0), and restores everything; nothing written above RSP - 128. */
static void emit_extrq(uint8_t **p, unsigned dst, unsigned ctrl)
{
    const uint8_t rex_dst = (uint8_t)(0x48 | ((dst >> 3) << 2)),
                  rex_ctrl = (uint8_t)(0x48 | ((ctrl >> 3) << 2));
    const uint8_t movq_rax[] = {0x66, rex_dst, 0x0F, 0x7E, (uint8_t)(0xC0 | ((dst & 7) << 3) | 0)};
    const uint8_t movq_rdx[] = {0x66, rex_ctrl, 0x0F, 0x7E,
                                (uint8_t)(0xC0 | ((ctrl & 7) << 3) | 2)};
    const uint8_t pinsrq[] = {
        0x66, rex_dst, 0x0F, 0x3A, 0x22, (uint8_t)(0xC0 | ((dst & 7) << 3) | 0), 0x00};
    emit(p, cave_lea_down, sizeof(cave_lea_down));
    emit(p, cave_save, sizeof(cave_save));
    emit(p, movq_rax, sizeof(movq_rax));
    emit(p, movq_rdx, sizeof(movq_rdx));
    emit(p, cave_extract, sizeof(cave_extract));
    emit(p, pinsrq, sizeof(pinsrq));
    emit(p, cave_restore, sizeof(cave_restore));
    emit(p, cave_lea_up, sizeof(cave_lea_up));
}

/* Rewrites the EXTRQ at `site`: the cave gets the EXTRQ body, the `moved` bytes of the displaced
 * instruction (RSP restored by then) and a jmp back after them, padded with int3 to 16 bytes; the
 * site becomes jmp cave, with int3 over the rest of the replaced bytes (never executed: nothing
 * branches there). */
static void patch_site(PatchState *st, uint8_t *site, const Extrq *x, size_t moved)
{
    uint8_t *entry = st->cave_p;
    emit_extrq(&st->cave_p, x->dst, x->ctrl);
    if (moved)
        emit(&st->cave_p, site + 4, moved);
    x86_emit_rel32(st->cave_p, X86_JMP_REL32, site + x->length + moved);
    st->cave_p += X86_REL32_LENGTH;
    while ((uintptr_t)st->cave_p & 15)
        *st->cave_p++ = X86_INT3;
    x86_emit_rel32(site, X86_JMP_REL32, entry);
    for (size_t b = X86_REL32_LENGTH; b < x->length + moved; ++b)
        site[b] = X86_INT3;
    if (x->length == 5)
        st->patched5++;
    else
        st->patched4++;
}

/* Rewrites the EXTRQ sites of one executable segment. 0 when the cave could not be opened (the
 * module then keeps the exception path everywhere). */
static int patch_segment(PatchState *st, const Phdr *ph)
{
    uint8_t *code = st->m->base + ph->vaddr;
    const uint64_t size = ph->filesz;
    uint8_t *targets = NULL;
    for (uint64_t i = 0; i + SITE_WINDOW <= size; ++i) {
        Extrq x;
        size_t moved;
        if (!decode_extrq(code + i, &x))
            continue;
        SiteCheck check = check_site(st->m, ph, code, size, i, &x, &targets, &moved);
        if (check == SITE_NEXT_NOT_MOVABLE) {
            st->skip_next++;
            continue;
        }
        if (check == SITE_BRANCH_TARGET) {
            st->skip_target++;
            continue;
        }
        if (!st->cave && !open_cave(st)) {
            free(targets);
            return 0;
        }
        if ((size_t)(st->cave_p - st->cave) + CAVE_MAX > MODULE_CAVE_BYTES) {
            st->skip_room++;
            continue;
        }
        patch_site(st, code + i, &x, moved);
        i += x.length + moved - 1;
    }
    free(targets);
    return 1;
}

/* The per-module summary line, when any EXTRQ was found. */
static void print_summary(const PatchState *st)
{
    if (!(st->patched5 + st->patched4 + st->skip_next + st->skip_target + st->skip_room))
        return;
    printf("SSE4a: %s: %llu EXTRQ rewritten (%llu with a moved instruction); left to the exception "
           "path: %llu (next instruction not movable), %llu (possible branch target), %llu "
           "(cave full)\n",
           st->m->file, (unsigned long long)(st->patched5 + st->patched4),
           (unsigned long long)st->patched4, (unsigned long long)st->skip_next,
           (unsigned long long)st->skip_target, (unsigned long long)st->skip_room);
}

uint64_t sse4a_patch_module(Module *m)
{
    if (!patch_enabled() || cpu_has_sse4a())
        return 0;
    PatchState st = {.m = m};
    for (int s = 0; s < m->phnum; ++s) {
        if (m->ph[s].type != PT_LOAD || !(m->ph[s].flags & PF_X))
            continue;
        if (!patch_segment(&st, &m->ph[s]))
            return 0;
    }
    print_summary(&st);
    if (st.cave)
        FlushInstructionCache(GetCurrentProcess(), NULL, 0);
    return st.patched5 + st.patched4;
}
#else
uint64_t sse4a_patch_module(Module *m)
{
    (void)m;
    return 0;
}
#endif
