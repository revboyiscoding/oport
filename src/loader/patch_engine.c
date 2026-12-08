// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <x86intrin.h>
#include "loader/patch_engine.h"
#include "common/bytes.h"
#include "common/env.h"
#include "common/x86.h"
#include "gpu/orbisgpu.h"
#include "runtime/runtime.h"
#include "runtime/umm/umm_hooks.h"

#define CODE_CAPACITY   192
#define MAX_CALL_PROBES 8
#define PROBE_HISTORY   16
#define GUEST_TEXT_SIZE 64

/* Machine code assembled before it is copied into a cave. `overflow` is set when a write did
 * not fit; such code is never installed. */
typedef struct {
    unsigned char bytes[CODE_CAPACITY];
    size_t size;
    int overflow;
} CodeBuffer;

/* A diagnostic probe at the entry of one function (ORBIS_CALL_PROBE). The guest-side code writes
 * these fields directly; their offsets are part of that code: last_ret +0x00, calls +0x08,
 * last_tsc +0x10, offset +0x18, last_rdi +0x20, hist_n +0x28, hist +0x30. */
typedef struct {
    volatile uint64_t last_ret, calls, last_tsc;
    uint64_t offset;
    volatile uint64_t last_rdi;
    volatile uint64_t hist_n;
    volatile uint64_t hist[PROBE_HISTORY];
} CallProbe;

/* Register whose value (or a qword at a displacement from it) a probe records in its history. */
typedef enum {
    HISTORY_RSI,
    HISTORY_R15_DISP,
    HISTORY_RDI_DISP,
    HISTORY_RSI_DISP,
} ProbeHistory;

/* One parsed entry of ORBIS_CALL_PROBE: "<hex offset>[:<forced length>][@<reg>+<hex disp>]". */
typedef struct {
    uint64_t offset;
    size_t forced_length;
    ProbeHistory history;
    uint32_t history_disp;
} ProbeSpec;

extern const GamePatchModule *const game_patch_modules[];

static unsigned char *cave_next, *cave_end;
static const GamePatchModule *active_module;
static CallProbe call_probes[MAX_CALL_PROBES];
static int call_probe_count;
static uint8_t *call_probe_base;
static uint64_t call_probe_image_end;

/* 1 for a loadable executable segment. */
static int is_code_segment(const Phdr *h)
{
    return h->type == PT_LOAD && (h->flags & PF_X);
}

/* End offset of the main module's highest loadable segment. */
static uint64_t image_end(const Module *main)
{
    uint64_t end = 0;
    for (int i = 0; i < main->phnum; ++i)
        if (main->ph[i].type == PT_LOAD && main->ph[i].vaddr + main->ph[i].memsz > end)
            end = main->ph[i].vaddr + main->ph[i].memsz;
    return end;
}

/* Appends `n` bytes to `code`. */
static void code_put(CodeBuffer *code, const void *bytes, size_t n)
{
    if (code->size + n > sizeof(code->bytes)) {
        code->overflow = 1;
        return;
    }
    memcpy(code->bytes + code->size, bytes, n);
    code->size += n;
}

/* Appends one byte to `code`. */
static void code_byte(CodeBuffer *code, unsigned char byte)
{
    code_put(code, &byte, 1);
}

/* Appends a little-endian value of `n` bytes (4 or 8) to `code`. */
static void code_value(CodeBuffer *code, uint64_t value, size_t n)
{
    code_put(code, &value, n);
}

/* Appends a rel32 instruction whose displacement is filled in once the code is in its cave;
 * returns its offset in the buffer. */
static size_t code_rel32_placeholder(CodeBuffer *code, unsigned char opcode)
{
    size_t at = code->size;
    code_byte(code, opcode);
    code_value(code, 0, 4);
    return at;
}

/* Copies `code` into a new cave; NULL (reason printed) on overflow or when no cave fits. */
static unsigned char *code_install(const CodeBuffer *code, const char *name)
{
    if (code->overflow) {
        printf("Patch '%s': generated code too long, not applied\n", name);
        return NULL;
    }
    unsigned char *cave = cave_alloc(code->size, name);
    if (cave)
        memcpy(cave, code->bytes, code->size);
    return cave;
}

/* First match of `needle` in `hay`, comparing only bytes whose `mask` byte is non-zero (every
 * byte when `mask` is NULL); *count = number of matches. */
static const unsigned char *find_signature(const unsigned char *hay, size_t hay_size,
                                           const unsigned char *needle, const unsigned char *mask,
                                           size_t n, int *count)
{
    const unsigned char *found = NULL;
    *count = 0;
    for (size_t i = 0; i + n <= hay_size; ++i) {
        int match;
        if (!mask) {
            match = hay[i] == needle[0] && !memcmp(hay + i, needle, n);
        } else {
            match = 1;
            for (size_t j = 0; j < n && match; ++j)
                match = !mask[j] || hay[i + j] == needle[j];
        }
        if (!match)
            continue;
        if (!found)
            found = hay + i;
        ++*count;
    }
    return found;
}

const unsigned char *patch_find(const unsigned char *hay, size_t hay_size,
                                const unsigned char *needle, size_t n, int *count)
{
    return find_signature(hay, hay_size, needle, NULL, n, count);
}

/* The single match of a (masked) signature over the loadable segments, or only the executable
 * ones with `code_only`; NULL (reason printed) unless there is exactly one. */
static unsigned char *find_unique(Module *main, const unsigned char *sig, const unsigned char *mask,
                                  size_t n, const char *name, int code_only)
{
    unsigned char *hit = NULL;
    int total = 0;
    for (int i = 0; i < main->phnum; ++i) {
        const Phdr *h = &main->ph[i];
        if (h->type != PT_LOAD || (code_only && !is_code_segment(h)))
            continue;
        int count;
        const unsigned char *f =
            find_signature(main->base + h->vaddr, h->filesz, sig, mask, n, &count);
        if (f && !hit)
            hit = (unsigned char *)f;
        total += count;
    }
    if (total != 1) {
        printf("Patch '%s': signature found %d times, not applied\n", name, total);
        return NULL;
    }
    return hit;
}

unsigned char *any_find_unique(Module *main, const unsigned char *sig, size_t n, const char *name)
{
    return find_unique(main, sig, NULL, n, name, 0);
}

unsigned char *exec_find_unique(Module *main, const unsigned char *sig, size_t n, const char *name)
{
    return find_unique(main, sig, NULL, n, name, 1);
}

unsigned char *exec_find_unique_masked(Module *main, const unsigned char *bytes,
                                       const unsigned char *mask, size_t size, const char *name)
{
    return find_unique(main, bytes, mask, size, name, 1);
}

unsigned char *rel32_target(unsigned char *insn)
{
    int32_t disp;
    memcpy(&disp, insn + 1, 4);
    return insn + 5 + disp;
}

void write_call(unsigned char *site, unsigned char *target, size_t nops)
{
    x86_emit_rel32(site, X86_CALL_REL32, target);
    memset(site + 5, X86_NOP, nops);
}

/* Finds the largest code cave: the bytes between the end of an executable segment's file data
 * and the end of its last page, never reaching into another segment. module_protect maps them
 * with the segment and the loader leaves them zero (TLOU 1.00 has 0xaf0 bytes there). */
static void cave_reset(Module *main)
{
    cave_next = cave_end = NULL;
    for (int i = 0; i < main->phnum; ++i) {
        const Phdr *h = &main->ph[i];
        if (!is_code_segment(h))
            continue;
        uint64_t start = align_up(h->vaddr + h->filesz, 16);
        uint64_t end = align_up(h->vaddr + h->memsz, 0x1000);
        for (int j = 0; j < main->phnum; ++j) {
            const Phdr *o = &main->ph[j];
            if (j != i && o->type == PT_LOAD && o->vaddr >= start && o->vaddr < end)
                end = align_down(o->vaddr, 0x1000);
        }
        if (end > start && (!cave_end || end - start > (uint64_t)(cave_end - cave_next))) {
            cave_next = main->base + start;
            cave_end = main->base + end;
        }
    }
}

/* Caves are separated by 4 zero bytes, so a dump of the patched code shows where each one ends. */
unsigned char *cave_alloc(size_t size, const char *name)
{
    if (!cave_next) {
        printf("Patch '%s': no code cave in this executable, not applied\n", name);
        return NULL;
    }
    unsigned char *p = (unsigned char *)align_up((uintptr_t)cave_next, 16);
    if (p + size > cave_end) {
        printf("Patch '%s': code caves full, not applied\n", name);
        return NULL;
    }
    for (size_t i = 0; i < size; ++i)
        if (p[i]) {
            printf("Patch '%s': code cave not empty, not applied\n", name);
            return NULL;
        }
    cave_next = p + size + 4;
    return p;
}

/* Memory a game allocator hands out is dead: whatever the GPU wrote there in an earlier frame
 * will never be read. The allocation caves call this after the allocator, so the game's first
 * store into such a page does not fault and wait for a readback of dead data. */
ORBIS_ABI void ring_discard(void *block, uint64_t size)
{
    orbisgpu_discard_gpu_pages((uint64_t)(uintptr_t)block, size);
}

ORBIS_ABI int guest_store_beside_gpu(void *addr, uint64_t value, uint32_t size)
{
    return orbisgpu_store_beside_gpu((uint64_t)(uintptr_t)addr, value, size);
}

/* The cave is entered by `call` (rsp = 8 mod 16): three pushes keep the allocator and host calls
 * aligned. Only volatile registers change besides the saved ones; the replaced site was a call.
 * Without `discard` it rounds the arguments and jumps to the allocator. */
unsigned char *build_alloc_cave(const char *name, int align_in_edx, unsigned char *target,
                                int discard)
{
    static const unsigned char round_size[] = {
        0x48, 0x81, 0xc7, 0xff, 0x0f, 0x00, 0x00, 0x48, 0x81, 0xe7, 0x00, 0xf0, 0xff, 0xff,
    };
    static const unsigned char save[] = {0x53, 0x41, 0x54, 0x41, 0x55, 0x48, 0x89, 0xfb};
    static const unsigned char discard_head[] = {0x49, 0x89, 0xc4, 0x48, 0x85, 0xc0, 0x74, 0x12,
                                                 0x48, 0x89, 0xc7, 0x48, 0x89, 0xde, 0x48, 0xb8};
    static const unsigned char discard_tail[] = {0xff, 0xd0, 0x4c, 0x89, 0xe0, 0x41,
                                                 0x5d, 0x41, 0x5c, 0x5b, 0xc3};
    CodeBuffer code = {0};
    code_put(&code, round_size, sizeof(round_size));
    code_byte(&code, align_in_edx ? 0xba : 0xbe);
    code_value(&code, 0x1000, 4);
    if (!discard) {
        size_t jump_at = code_rel32_placeholder(&code, X86_JMP_REL32);
        unsigned char *cave = code_install(&code, name);
        if (cave)
            x86_emit_rel32(cave + jump_at, X86_JMP_REL32, target);
        return cave;
    }
    code_put(&code, save, sizeof(save));
    size_t call_at = code_rel32_placeholder(&code, X86_CALL_REL32);
    code_put(&code, discard_head, sizeof(discard_head));
    code_value(&code, (uint64_t)(uintptr_t)ring_discard, 8);
    code_put(&code, discard_tail, sizeof(discard_tail));
    unsigned char *cave = code_install(&code, name);
    if (cave)
        x86_emit_rel32(cave + call_at, X86_CALL_REL32, target);
    return cave;
}

int patch_env_off(const char *env, const char *name)
{
    if (env_flag(env, 1))
        return 0;
    printf("Patch '%s': off (%s=0)\n", name, env);
    return 1;
}

/* Instructions recognized: push rbp (55), push reg (50-57), mov rbp, rsp (48 89 e5),
 * push r8-r15 (41 50-57). */
size_t movable_prologue(const unsigned char *f)
{
    size_t k = 0;
    while (k < 5) {
        if (f[k] >= 0x50 && f[k] <= 0x57)
            k += 1;
        else if (f[k] == 0x48 && f[k + 1] == 0x89 && f[k + 2] == 0xe5)
            k += 3;
        else if (f[k] == 0x41 && f[k + 1] >= 0x50 && f[k + 1] <= 0x57)
            k += 2;
        else
            return 0;
    }
    return k;
}

size_t hexbytes(const char *text, unsigned char *out, size_t cap)
{
    size_t n = 0;
    while (*text && n < cap) {
        while (*text == ' ')
            ++text;
        unsigned value;
        if (!text[0] || !text[1] || sscanf(text, "%2x", &value) != 1)
            break;
        out[n++] = (unsigned char)value;
        text += 2;
    }
    return n;
}

/* Applies one table patch: 1 when written, -1 when its signature is not unique or the bytes
 * differ (printed), 0 when no executable segment holds its signature. */
static int apply_table_entry(Module *main, const Patch *pt, size_t index,
                             void (*applied)(size_t index, const unsigned char *signature))
{
    for (int i = 0; i < main->phnum; ++i) {
        const Phdr *h = &main->ph[i];
        if (!is_code_segment(h))
            continue;
        int matches;
        const unsigned char *site = patch_find(main->base + h->vaddr, h->filesz, pt->signature,
                                               pt->signature_size, &matches);
        if (!site)
            continue;
        if (matches != 1) {
            printf("Patch '%s': signature found %d times, not applied\n", pt->name, matches);
            return -1;
        }
        unsigned char *at = (unsigned char *)site + pt->at;
        if (memcmp(at, pt->original, pt->size)) {
            printf("Patch '%s': unexpected bytes, not applied\n", pt->name);
            return -1;
        }
        memcpy(at, pt->replacement, pt->size);
        printf("Patch '%s' applied at eboot.bin+0x%llx\n", pt->name,
               (unsigned long long)(at - main->base));
        if (applied)
            applied(index, site);
        return 1;
    }
    return 0;
}

void patch_apply_table(Module *main, const char *title_id, const Patch *table, size_t count,
                       void (*applied)(size_t index, const unsigned char *signature))
{
    for (size_t p = 0; p < count; ++p) {
        const Patch *pt = &table[p];
        if (pt->title_id[0] && strcmp(pt->title_id, title_id))
            continue;
        const char *value = env_get(pt->env);
        if (!(value ? value[0] == '1' : pt->default_on)) {
            printf("Patch '%s': off (%s=1 applies it)\n", pt->name, pt->env);
            continue;
        }
        if (!apply_table_entry(main, pt, p, applied))
            printf("Patch '%s': signature not found (another version?), not applied\n", pt->name);
    }
}

/* Parses the next ORBIS_CALL_PROBE entry at *cursor and advances past it and one separator.
 * Returns 0 at the end of the list or on text that is not an entry. ":<len>" forces how many
 * bytes move (whole, position-independent instructions the user has checked, for probes inside
 * a function); "@r15+<hex>", "@rdi+<hex>", "@rsi+<hex>" record the qword there instead of rsi. */
static int parse_probe_spec(const char **cursor, ProbeSpec *spec)
{
    char *end = NULL;
    memset(spec, 0, sizeof(*spec));
    spec->offset = strtoull(*cursor, &end, 16);
    if (end == *cursor)
        return 0;
    if (*end == ':')
        spec->forced_length = (size_t)strtoul(end + 1, &end, 10);
    if (*end == '@') {
        if (!strncmp(end + 1, "r15+", 4))
            spec->history = HISTORY_R15_DISP;
        else if (!strncmp(end + 1, "rdi+", 4))
            spec->history = HISTORY_RDI_DISP;
        else if (!strncmp(end + 1, "rsi+", 4))
            spec->history = HISTORY_RSI_DISP;
        if (spec->history != HISTORY_RSI)
            spec->history_disp = (uint32_t)strtoul(end + 5, &end, 16);
    }
    *cursor = *end ? end + 1 : end;
    return 1;
}

/* Guest code of one probe: saves rax/rcx/rdx; records the return address, the first argument,
 * the call count, one history value and the time stamp counter into `probe`; restores the
 * registers; runs the moved prologue bytes and jumps back after them (placeholder at *back_at). */
static void assemble_probe(CodeBuffer *code, CallProbe *probe, const ProbeSpec *spec,
                           const unsigned char *moved, size_t moved_length, size_t *back_at)
{
    static const unsigned char head[] = {0x50, 0x51, 0x52, 0x48, 0x8b,
                                         0x44, 0x24, 0x18, 0x48, 0xb9};
    static const unsigned char record[] = {0x48, 0x89, 0x79, 0x20, 0x48, 0x89, 0x01,
                                           0xf0, 0x48, 0xff, 0x41, 0x08, 0x48, 0x8b,
                                           0x41, 0x28, 0x83, 0xe0, 0x0f};
    static const unsigned char store_rdx[] = {0x48, 0x89, 0x54, 0xc1, 0x30};
    static const unsigned char store_rsi[] = {0x48, 0x89, 0x74, 0xc1, 0x30};
    static const unsigned char tail[] = {0x48, 0xff, 0x41, 0x28, 0x0f, 0x31, 0x48,
                                         0xc1, 0xe2, 0x20, 0x48, 0x09, 0xd0, 0x48,
                                         0x89, 0x41, 0x10, 0x5a, 0x59, 0x58};
    code_put(code, head, sizeof(head));
    code_value(code, (uint64_t)(uintptr_t)probe, 8);
    code_put(code, record, sizeof(record));
    if (spec->history == HISTORY_RSI) {
        code_put(code, store_rsi, sizeof(store_rsi));
    } else {
        code_byte(code, spec->history == HISTORY_R15_DISP ? 0x49 : 0x48);
        code_byte(code, 0x8b);
        code_byte(code, spec->history == HISTORY_RSI_DISP ? 0x96 : 0x97);
        code_value(code, spec->history_disp, 4);
        code_put(code, store_rdx, sizeof(store_rdx));
    }
    code_put(code, tail, sizeof(tail));
    code_put(code, moved, moved_length);
    *back_at = code_rel32_placeholder(code, X86_JMP_REL32);
}

/* Installs one call probe: the function's first bytes move into a cave behind the recording
 * code and the function starts with a jump to it. */
static void install_probe(Module *main, const ProbeSpec *spec)
{
    unsigned char *f = main->base + spec->offset;
    size_t length = 0;
    if (spec->offset < call_probe_image_end)
        length = spec->forced_length >= 5 ? spec->forced_length : movable_prologue(f);
    if (!length) {
        printf("Call probe eboot.bin+0x%llx: not installed (no movable prologue)\n",
               (unsigned long long)spec->offset);
        return;
    }
    CallProbe *probe = &call_probes[call_probe_count];
    probe->offset = spec->offset;
    CodeBuffer code = {0};
    size_t back_at;
    assemble_probe(&code, probe, spec, f, length, &back_at);
    unsigned char *cave = code_install(&code, "call probe");
    if (!cave)
        return;
    x86_emit_rel32(cave + back_at, X86_JMP_REL32, f + length);
    x86_emit_rel32(f, X86_JMP_REL32, cave);
    memset(f + 5, X86_NOP, length - 5);
    ++call_probe_count;
    printf("Call probe eboot.bin+0x%llx installed (%zu prologue bytes moved)\n",
           (unsigned long long)spec->offset, length);
}

/* ORBIS_CALL_PROBE=0x1431070[,0x...]: eboot.bin offsets of functions to watch. The recording is
 * guest machine code (no host call on the hot path); the freeze report prints it: which code
 * calls a function reached only through a vtable, and whether it stopped calling it. */
static void call_probes_install(Module *main)
{
    const char *cursor = env_get("ORBIS_CALL_PROBE");
    if (!cursor)
        return;
    call_probe_base = main->base;
    call_probe_image_end = image_end(main);
    ProbeSpec spec;
    while (*cursor && call_probe_count < MAX_CALL_PROBES && parse_probe_spec(&cursor, &spec))
        install_probe(main, &spec);
}

/* 64 bytes of text at `address` into `out` (NUL terminated): from the eboot image itself when
 * `in_image`, else through the guest memory reader. */
static void read_guest_text(uint64_t address, int in_image, char out[GUEST_TEXT_SIZE + 1])
{
    memset(out, 0, GUEST_TEXT_SIZE + 1);
    if (in_image)
        memcpy(out, (const void *)(uintptr_t)address, GUEST_TEXT_SIZE);
    else
        runtime_memory_read_backing((uintptr_t)address, out, GUEST_TEXT_SIZE);
}

/* 1 when every character of `s` is printable ASCII. */
static int is_printable_text(const char *s)
{
    for (; *s; ++s)
        if ((unsigned char)*s < 32 || (unsigned char)*s > 126)
            return 0;
    return 1;
}

/* Replaces the non-printable characters of `s` with '?'. */
static void sanitize_text(char *s)
{
    for (; *s; ++s)
        if ((unsigned char)*s < 32 || (unsigned char)*s > 126)
            *s = '?';
}

/* Prints the fields of ORBIS_CALL_PROBE_FIELDS read from the object at the probe's last first
 * argument: "<hex>" a dword, "q<hex>" a qword, "s<hex>" the engine string whose pointer is the
 * qword there (its text follows a 2-byte header). */
static void print_probe_fields(const CallProbe *p, const char *fields)
{
    if (!fields || !p->last_rdi || !runtime_memory_is_mapped((uintptr_t)p->last_rdi, 0x1000))
        return;
    for (const char *f = fields; *f;) {
        const char kind = (*f == 'q' || *f == 's') ? *f++ : 'd';
        char *end = NULL;
        const uint64_t off = strtoull(f, &end, 16);
        if (end == f)
            break;
        f = *end ? end + 1 : end;
        if (kind == 'd') {
            uint32_t v = 0;
            runtime_memory_read_backing((uintptr_t)(p->last_rdi + off), &v, 4);
            printf(", [+0x%llx]=%u", (unsigned long long)off, v);
            continue;
        }
        uint64_t q = 0;
        runtime_memory_read_backing((uintptr_t)(p->last_rdi + off), &q, 8);
        if (kind == 'q') {
            printf(", [+0x%llx]=0x%llx", (unsigned long long)off, (unsigned long long)q);
        } else if (q && runtime_memory_is_mapped((uintptr_t)q, GUEST_TEXT_SIZE + 2)) {
            char text[GUEST_TEXT_SIZE + 1];
            read_guest_text(q + 2, 0, text);
            sanitize_text(text);
            printf(", str[+0x%llx]=\"%s\"", (unsigned long long)off, text);
        } else {
            printf(", str[+0x%llx]=(0x%llx)", (unsigned long long)off, (unsigned long long)q);
        }
    }
}

/* Prints the last 16 history values of a probe; a value pointing at an engine string object
 * (guest memory, or the eboot image for static strings) also shows its text. */
static void print_probe_history(const CallProbe *p)
{
    const uint64_t n = p->hist_n;
    const uint64_t image = (uint64_t)(uintptr_t)call_probe_base;
    printf(", rsi history (%llu):", (unsigned long long)n);
    for (uint64_t k = n > PROBE_HISTORY ? n - PROBE_HISTORY : 0; k < n; ++k) {
        const uint64_t v = p->hist[k % PROBE_HISTORY];
        printf(" %lld", (long long)v);
        const int in_image = image && v >= image && v + 66 <= image + call_probe_image_end;
        if (!in_image &&
            !(v > 0x100000000ull && runtime_memory_is_mapped((uintptr_t)v, GUEST_TEXT_SIZE + 2)))
            continue;
        char text[GUEST_TEXT_SIZE + 1];
        read_guest_text(v + 2, in_image, text);
        if (!text[0])
            printf("(\"\")");
        else if (is_printable_text(text))
            printf("(\"%s\")", text);
    }
}

void call_probes_report(void)
{
    const uint64_t now = __rdtsc();
    const char *fields = env_get("ORBIS_CALL_PROBE_FIELDS");
    for (int i = 0; i < call_probe_count; ++i) {
        const CallProbe *p = &call_probes[i];
        const uint64_t ret = p->last_ret;
        const uint64_t rel = ret - (uint64_t)(uintptr_t)call_probe_base;
        printf("Call probe eboot.bin+0x%llx: %llu calls, last from ", (unsigned long long)p->offset,
               (unsigned long long)p->calls);
        if (ret && rel < call_probe_image_end)
            printf("eboot.bin+0x%llx", (unsigned long long)rel);
        else
            printf("0x%llx", (unsigned long long)ret);
        printf(", %.0f Mcycles ago, rdi 0x%llx",
               p->last_tsc ? (double)(now - p->last_tsc) / 1e6 : -1.0,
               (unsigned long long)p->last_rdi);
        print_probe_fields(p, fields);
        print_probe_history(p);
        printf("\n");
    }
}

/* Writes one poke: the hex bytes `text` at eboot.bin+`offset`, logging the bytes they replace. */
static void apply_poke(Module *main, uint64_t offset, const char *text, uint64_t end)
{
    unsigned char bytes[64];
    const size_t n = hexbytes(text, bytes, sizeof(bytes));
    if (!n || offset + n > end) {
        printf("Eboot poke '%s' at 0x%llx: ignored\n", text, (unsigned long long)offset);
        return;
    }
    unsigned char *at = main->base + offset;
    printf("Eboot poke eboot.bin+0x%llx (%zu bytes): was", (unsigned long long)offset, n);
    for (size_t i = 0; i < n; ++i)
        printf(" %02x", at[i]);
    memcpy(at, bytes, n);
    printf(", now %s (ORBIS_EBOOT_POKE)\n", text);
}

/* ORBIS_EBOOT_POKE=<offset>:<hex bytes>[;<offset>:<hex bytes>...] writes bytes into the eboot
 * (executable segments are still writable here), for quick what-if runs before a real patch is
 * written (e.g. "659e3a:c5d057ed0f1f00"). */
static void eboot_pokes_apply(Module *main)
{
    const char *p = env_get("ORBIS_EBOOT_POKE");
    if (!p)
        return;
    const uint64_t end = image_end(main);
    while (*p) {
        char *after = NULL;
        const uint64_t offset = strtoull(p, &after, 16);
        if (after == p || *after != ':')
            break;
        const char *hex = after + 1;
        const char *stop = strchr(hex, ';');
        char text[129];
        size_t length = stop ? (size_t)(stop - hex) : strlen(hex);
        if (length >= sizeof(text))
            length = sizeof(text) - 1;
        memcpy(text, hex, length);
        text[length] = 0;
        apply_poke(main, offset, text, end);
        if (!stop)
            break;
        p = stop + 1;
    }
}

/* 1 when `title_id` is one of the space-separated ids in `list`. */
static int title_listed(const char *list, const char *title_id)
{
    const size_t n = strlen(title_id);
    for (const char *p = list; (p = strstr(p, title_id)) != NULL; p += n)
        if ((p == list || p[-1] == ' ') && (p[n] == 0 || p[n] == ' '))
            return 1;
    return 0;
}

void patches_apply(Module *main, const char *title_id)
{
    cave_reset(main);
    /* Unified memory: the game's hook file (config\hooks\<title>.hooks), before the game's own
     * patches (whose built-in hook tables step aside when a file was found). */
    umm_hooks_load((uint8_t *)main->base, title_id);
    active_module = NULL;
    for (size_t i = 0; game_patch_modules[i] && !active_module; ++i)
        if (title_listed(game_patch_modules[i]->title_ids, title_id))
            active_module = game_patch_modules[i];
    if (active_module) {
        printf("Game patches: %s (%s)\n", active_module->name, title_id);
        active_module->apply(main, title_id);
    } else {
        printf("Game patches: none for %s\n", title_id);
    }
    call_probes_install(main);
    eboot_pokes_apply(main);
}

void patches_on_thread_created(const char *name)
{
    if (active_module && active_module->on_thread_created)
        active_module->on_thread_created(name);
}

size_t patch_emit(unsigned char *code, size_t n, const void *bytes, size_t size)
{
    memcpy(code + n, bytes, size);
    return n + size;
}

size_t patch_emit_xmm(unsigned char *code, size_t n, int store, int reg)
{
    const uint32_t disp = (uint32_t)(reg * 16);
    code[n++] = 0xf3;
    if (reg >= 8)
        code[n++] = 0x44;
    code[n++] = 0x0f;
    code[n++] = store ? 0x7f : 0x6f;
    code[n++] = (unsigned char)(0x84 | ((reg & 7) << 3));
    code[n++] = 0x24;
    return patch_emit(code, n, &disp, 4);
}

size_t patch_emit_abs_jump(unsigned char *code, size_t n, const void *target)
{
    static const unsigned char jmp_abs[] = {0xff, 0x25, 0x00, 0x00, 0x00, 0x00};
    const uint64_t address = (uint64_t)(uintptr_t)target;
    n = patch_emit(code, n, jmp_abs, sizeof(jmp_abs));
    return patch_emit(code, n, &address, 8);
}
