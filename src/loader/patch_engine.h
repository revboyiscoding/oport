// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Patch engine: the game-independent part of OrbisPort's game patches.
 *
 * A game patch is a small, documented change to a game's own code, found by unique bytes around
 * the site (never a fixed address), checked byte for byte before it is written, and switchable by
 * an environment variable. Nothing is written unless every site of a patch is found, so another
 * executable version gets "not applied" instead of bytes in the wrong place. Each game's patches
 * live in src/games/<game>/ and register a GamePatchModule (src/games/game_modules.c). */
#ifndef ORBISPORT_PATCH_ENGINE_H
#define ORBISPORT_PATCH_ENGINE_H

#include <stddef.h>
#include <stdint.h>
#include "loader/module.h"
#include "common/orbis_export.h"

/* A table patch: `size` bytes at offset `at` inside a unique `signature` change from `original`
 * to `replacement`. `title_id` "" applies to any game; `env` 0 skips and 1 applies, otherwise
 * `default_on` decides. */
typedef struct {
    const char *title_id;
    const char *name;
    const char *env;
    int default_on;
    const char *why;
    unsigned char signature[32];
    size_t signature_size;
    size_t at;
    unsigned char original[24], replacement[24];
    size_t size;
} Patch;

/* A game's patch module: the title ids it serves (space separated), its patches, and an optional
 * hook run when a guest thread is created. */
typedef struct {
    const char *title_ids;
    const char *name;
    void (*apply)(Module *main, const char *title_id);
    void (*on_thread_created)(const char *name);
} GamePatchModule;

/* Applies the game patch module listed for `title_id`, then the diagnostic call probes and eboot
 * pokes. The main module's code must still be writable. */
void patches_apply(Module *main, const char *title_id);

/* Forwards a guest thread creation to the active game patch module. */
void patches_on_thread_created(const char *name);

/* Prints the ORBIS_CALL_PROBE statistics (freeze report). */
void call_probes_report(void);

/* Applies every entry of `table` that matches `title_id` and is switched on. `applied`, when set,
 * is called with the entry index and the signature's address for each entry written. */
void patch_apply_table(Module *main, const char *title_id, const Patch *table, size_t count,
                       void (*applied)(size_t index, const unsigned char *signature));

/* First match of `needle` (`n` bytes) in `hay`; *count = number of matches. */
const unsigned char *patch_find(const unsigned char *hay, size_t hay_size,
                                const unsigned char *needle, size_t n, int *count);

/* The single match of `sig` in the executable segments, or NULL (reason printed). */
unsigned char *exec_find_unique(Module *main, const unsigned char *sig, size_t n, const char *name);

/* As exec_find_unique, with a `mask` byte per signature byte (0x00 wildcard, 0xff must match). */
unsigned char *exec_find_unique_masked(Module *main, const unsigned char *bytes,
                                       const unsigned char *mask, size_t size, const char *name);

/* The single match of `sig` in any loadable segment (code or data), or NULL (reason printed):
 * for patches to constants and tables. */
unsigned char *any_find_unique(Module *main, const unsigned char *sig, size_t n, const char *name);

/* Target of the rel32 call or jmp at `insn` (e8/e9 xx xx xx xx). */
unsigned char *rel32_target(unsigned char *insn);

/* Writes `call target` (5 bytes) at `site`, then `nops` nop bytes. */
void write_call(unsigned char *site, unsigned char *target, size_t nops);

/* A checked code cave of `size` bytes: zero bytes past the end of the executable segment's file
 * data, inside its last page. 16-byte aligned; NULL (reason printed) if none or full. */
unsigned char *cave_alloc(size_t size, const char *name);

/* Cave for a replaced `call <allocator>` (size in rdi): rounds the size to whole pages and asks
 * for 4 KiB alignment (esi, or edx with `align_in_edx`); with `discard`, the new block's
 * GPU-written pages are dropped after the allocator returns. */
unsigned char *build_alloc_cave(const char *name, int align_in_edx, unsigned char *target,
                                int discard);

/* Code emitters for caves and host stubs: each appends to `code` at `n` and returns the new end. */
/* `size` bytes as they are. */
size_t patch_emit(unsigned char *code, size_t n, const void *bytes, size_t size);
/* movdqu [rsp + 16*reg], xmm<reg> (`store`) or movdqu xmm<reg>, [rsp + 16*reg]. */
size_t patch_emit_xmm(unsigned char *code, size_t n, int store, int reg);
/* jmp [rip+0] followed by `target`: a 14-byte absolute jump. */
size_t patch_emit_abs_jump(unsigned char *code, size_t n, const void *target);

/* 1 (and a line printed) when the switch `env` is "0". */
int patch_env_off(const char *env, const char *name);

/* Bytes of whole prologue instructions (push rbp; mov rbp,rsp; pushes) covering at least 5
 * bytes, or 0 if the function starts with something else: what an entry hook may move. */
size_t movable_prologue(const unsigned char *f);

/* Parses "48 89 e5 ..." into `out` (at most `cap` bytes); returns the byte count. */
size_t hexbytes(const char *text, unsigned char *out, size_t cap);

/* Callable from guest code: hands the GPU-written whole pages of [block, block+size) to the CPU
 * without a readback (the caller knows the old contents are dead). */
ORBIS_ABI void ring_discard(void *block, uint64_t size);

/* Callable from guest code: a CPU store beside GPU data that skips the readback. Returns 1 if
 * written directly, 0 on failure. */
ORBIS_ABI int guest_store_beside_gpu(void *addr, uint64_t value, uint32_t size);

#endif
