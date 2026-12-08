// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* The Last of Us Remastered (EU CUSA00556, US CUSA00552): every game patch for this title.
 *
 * One module, loaded only for these title ids (src/games/game_modules.c). It uses the generic
 * patch engine (src/loader/patch_engine.h) and the generic GPU-layer hooks; nothing outside this
 * folder knows about TLOU.
 *  - table patches (tlou_patch_table) and hand-written patches (tlou_* below), each with its
 *    ORBIS_PATCH_* switch;
 *  - diagnostics that search TLOU code (ORBIS_TRACE_BUFFERS, ORBIS_ALLOC_TRACE) and the ndgi
 *    render tracer (tlou_render_trace.c, ORBIS_RENDER_TRACE). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#ifdef _WIN32
#include <windows.h>
#endif
#include "gpu/orbisgpu.h"
#include "loader/patch_engine.h"
#include "runtime/runtime.h"
#include "tlou_render_trace.h"

/* Mouse look on the aiming camera (tlou_controls.c). */
void tlou_controls_apply(Module *main);

static const Patch tlou_patch_table[] = {
    /* ORBIS_PATCH_JOB_SLEEP3 (2026-11-11, from ravencaio/tlou-remastered-pc 364762f, GPL; their
     * 1.11 sites 0xC87D63 / 0xC87D96 / 0xC873E1, ours in 1.00 found by the same code): idle job
     * workers sleep without turning power save on. The power-save flag (job manager +0x59) is read
     * in three places; each now behaves as if it were on, and the flag itself stays as the game
     * sets it, so the movie player's !ndjob::IsInPowerSaveMode() assert (which stopped
     * ORBIS_PATCH_JOB_SLEEP above) never sees it. On the street the six workers took ~290% of the
     * 6-thread CPU spinning (Thread CPU lines, 11-11); their TLOU number: 35.8 -> 38.6 FPS in a
     * heavy area, no NPC jumps. Title ids "" = both TLOU versions this module loads for; the
     * signatures are unique in 1.00.
     * On by default since 2026-11-11 (street run 004340 against 003445, ~2,300 draws: 37.8-41.6
     * -> 43.7-46.3 FPS, worst frame 41-73 -> 29-40 ms; workers ~300% -> ~150% of a core,
     * process 549-572% -> 471-492% of 600%; title screen movie: no assert). NPCs looked normal
     * to the user. If NPCs ever jump or stutter, test with ORBIS_PATCH_JOB_SLEEP3=0 first: a
     * worker woken late is the likely cause. */
    {
        "",
        "idle job workers sleep: worker loop (cmp [rdi+0x59],0; jne -> jmp)",
        "ORBIS_PATCH_JOB_SLEEP3",
        1,
        "The worker's spin loop takes the sleep branch (1,000 empty spins, then the 10 ms wait) as "
        "in power save.",
        {0x80, 0x7f, 0x59, 0x00, 0x75, 0x04, 0xf3, 0x90, 0xeb, 0x59, 0x49, 0x81},
        12,
        4,
        {0x75, 0x04},
        {0xeb, 0x04},
        2,
    },
    {
        "",
        "idle job workers sleep: condition wait (cmp [rax+0x59],0; je -> nop)",
        "ORBIS_PATCH_JOB_SLEEP3",
        1,
        "The re-check before the 10 ms condition wait no longer skips the wait when power save is "
        "off.",
        {0x80, 0x78, 0x59, 0x00, 0x74, 0x22, 0x48, 0x89, 0xc7, 0x48, 0x83, 0xef},
        12,
        4,
        {0x74, 0x22},
        {0x90, 0x90},
        2,
    },
    {
        "",
        "idle job workers sleep: submit wake-up (cmp [rdi+0x59],0; je -> nop)",
        "ORBIS_PATCH_JOB_SLEEP3",
        1,
        "Every job submission wakes sleeping workers, as in power save (else they would wait out "
        "the 10 ms).",
        {0x80, 0x7f, 0x59, 0x00, 0x74, 0x2d, 0x48, 0x83, 0xc7, 0x60, 0xbe, 0xff},
        12,
        4,
        {0x74, 0x2d},
        {0x90, 0x90},
        2,
    },
    {
        "CUSA00556",
        "job workers sleep when idle",
        "ORBIS_PATCH_JOB_SLEEP",
        0,
        /* OFF: tried 2026-10-23 and rejected by the game itself - the movie player asserts
         * !ndjob::IsInPowerSaveMode() (movie-player.cpp:1610), and the title screen plays a movie.
         * Kept as the record of the finding; ORBIS_PATCH_JOB_SLEEP=1 applies it for experiments. */
        /* Naughty Dog's job system (ndjob) lets idle workers either spin (`pause` loop) or, in
         * "power save" mode, block after 1000 empty spins. The game turns power save on only
         * during loads and movies: on a PS4 each worker owns a core. On a PC with as many
         * hardware threads as workers, spinning workers starve the GPU command thread
         * (profile: ~90% of worker samples in the spin loop). The setter at 0xA90270 starts with
         * `mov eax,edi; movzx ecx,al` (the requested value); `mov al,1` makes it always pick
         * power save, the game's own blocking path. */
        "TLOU: ndjob power save always on (idle workers block instead of spinning)",
        {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x53, 0x89, 0xf8, 0x0f, 0xb6,
         0xc8},
        16,
        11,
        {0x89, 0xf8},
        {0xb0, 0x01},
        2,
    },
    {
        "CUSA00556",
        "TLOU Phase 3: BoneState page-isolation (0x9bd4f7)",
        "ORBIS_PATCH_BONE_ISOLATE",
        1,
        "TLOU Phase 3: Page-align and pad BoneState (0x9bce08) to 4 KiB in ScopedTempAllocator. "
        "Eliminates false-sharing write faults at 0x9bd4f7 (mov [rax+0x48], rsi) by placing CPU "
        "state on its own page.",
        {0x48, 0x89, 0x5d, 0xb8, 0xbf, 0x60, 0x00, 0x00, 0x00, 0xbe, 0x10, 0x00, 0x00, 0x00},
        14,
        4,
        {0xbf, 0x60, 0x00, 0x00, 0x00, 0xbe, 0x10, 0x00, 0x00, 0x00},
        {0xbf, 0x00, 0x10, 0x00, 0x00, 0xbe, 0x00, 0x10, 0x00, 0x00},
        10,
    },
    {
        "CUSA00556",
        "TLOU Phase 3: Matrix array page-align (0x9bead5)",
        "ORBIS_PATCH_MATRIX_ALIGN",
        1,
        "TLOU Phase 3: Page-align character transform matrix array (0x9bd62b) in "
        "ScopedTempAllocator. "
        "Prevents character matrix updates from false sharing with GPU-written memory.",
        {0x48, 0x0f, 0x41, 0xf8, 0xbe, 0x10, 0x00, 0x00, 0x00, 0xe8, 0x90, 0x82, 0x0e, 0x00},
        14,
        4,
        {0xbe, 0x10, 0x00, 0x00, 0x00},
        {0xbe, 0x00, 0x10, 0x00, 0x00},
        5,
    },
    {
        "CUSA00556",
        "TLOU Phase 3: Culling buffer page-align (0x8f6fb0)",
        "ORBIS_PATCH_CULL_BUFFER_ALIGN",
        1,
        "TLOU Phase 3: Page-align 64 KiB culling scratch buffer (0x8f6fb0) in tag 0x34 heap to 4 "
        "KiB boundary.",
        {0xc7, 0x45, 0xc8, 0x34, 0x00, 0x00, 0x00, 0xbf, 0x00, 0xfd, 0x00,
         0x00, 0x48, 0x8d, 0x75, 0xc8, 0xba, 0x10, 0x00, 0x00, 0x00, 0xe8},
        22,
        16,
        {0xba, 0x10, 0x00, 0x00, 0x00},
        {0xba, 0x00, 0x10, 0x00, 0x00},
        5,
    },
    {
        "CUSA00556",
        "TLOU Phase 3: Visibility query buffer isolate (0x9ad0f5)",
        "ORBIS_PATCH_CULL_QUERY_ALIGN",
        1,
        "TLOU Phase 3: Page-align and pad visibility query buffer (0x8f6fe8) to 4 KiB in tag 0x34 "
        "heap. "
        "Eliminates false-sharing write faults at 0x9ad0f5 (movb $1, (%rcx)) by placing visibility "
        "table on its own page.",
        {0xc7, 0x45, 0xc0, 0x34, 0x00, 0x00, 0x00, 0xbf, 0x00, 0x01, 0x00,
         0x00, 0x4c, 0x89, 0xf6, 0xba, 0x10, 0x00, 0x00, 0x00, 0xe8},
        21,
        7,
        {0xbf, 0x00, 0x01, 0x00, 0x00, 0x4c, 0x89, 0xf6, 0xba, 0x10, 0x00, 0x00, 0x00},
        {0xbf, 0x00, 0x10, 0x00, 0x00, 0x4c, 0x89, 0xf6, 0xba, 0x00, 0x10, 0x00, 0x00},
        13,
    },
    {
        "CUSA00556",
        "TLOU Phase 3: Visibility table 0 page-isolate (0x9ad0f5)",
        "ORBIS_PATCH_VIS_TABLE_ALIGN",
        0,
        "TLOU Phase 3: Page-align and pad primary visibility table (0x9adf7a) to 4 KiB in tag 0x37 "
        "heap. "
        "Eliminates 300-700 write faults/5s at 0x9ad0f5 (movb $1, (%rcx)) by isolating the table "
        "on its own page.",
        {0xc7, 0x45, 0xc8, 0x37, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x75, 0xc8,
         0xbf, 0x80, 0x0a, 0x00, 0x00, 0xba, 0x10, 0x00, 0x00, 0x00, 0xe8},
        22,
        11,
        {0xbf, 0x80, 0x0a, 0x00, 0x00, 0xba, 0x10, 0x00, 0x00, 0x00},
        {0xbf, 0x00, 0x10, 0x00, 0x00, 0xba, 0x00, 0x10, 0x00, 0x00},
        10,
    },
    {
        "CUSA00556",
        "TLOU Phase 3: Visibility table 1 page-isolate (0x9ad0f5)",
        "ORBIS_PATCH_VIS_TABLE1_ALIGN",
        0,
        "TLOU Phase 3: Page-align and pad secondary visibility table (0x9ae718) to 4 KiB in tag "
        "0x37 heap.",
        {0xc7, 0x45, 0xc8, 0x37, 0x00, 0x00, 0x00, 0xbf, 0x80, 0x0a, 0x00,
         0x00, 0x4c, 0x89, 0xfe, 0xba, 0x10, 0x00, 0x00, 0x00, 0xe8},
        21,
        7,
        {0xbf, 0x80, 0x0a, 0x00, 0x00, 0x4c, 0x89, 0xfe, 0xba, 0x10, 0x00, 0x00, 0x00},
        {0xbf, 0x00, 0x10, 0x00, 0x00, 0x4c, 0x89, 0xfe, 0xba, 0x00, 0x10, 0x00, 0x00},
        13,
    },
    {
        "CUSA00556",
        "TLOU Phase 3: Visibility header page-isolate (0x9adf0f)",
        "ORBIS_PATCH_VIS_HEADER_ALIGN",
        1,
        "TLOU Phase 3: Page-align and pad visibility context header (0x9adf0f) to 4 KiB in tag "
        "0x37 heap.",
        {0xc7, 0x45, 0xb0, 0x37, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x75, 0xb0,
         0xbf, 0x80, 0x02, 0x00, 0x00, 0xba, 0x10, 0x00, 0x00, 0x00, 0xe8},
        22,
        11,
        {0xbf, 0x80, 0x02, 0x00, 0x00, 0xba, 0x10, 0x00, 0x00, 0x00},
        {0xbf, 0x00, 0x10, 0x00, 0x00, 0xba, 0x00, 0x10, 0x00, 0x00},
        10,
    },
    {
        "CUSA00556",
        "TLOU Phase 3: Character sphere buffer isolate (0x9568e6)",
        "ORBIS_PATCH_SPHERE_ALIGN",
        1,
        "TLOU Phase 3: Page-align and pad character bounding sphere buffer (0x9568e6) to 4 KiB in "
        "tag 0x2f heap. "
        "Eliminates false-sharing write faults at 0x957507, 0x957f2b, and 0x9ad0fa.",
        {0xbf, 0x30, 0x03, 0x00, 0x00, 0xbe, 0x10, 0x00, 0x00, 0x00, 0xe8, 0xab, 0xef, 0x14, 0x00},
        15,
        0,
        {0xbf, 0x30, 0x03, 0x00, 0x00, 0xbe, 0x10, 0x00, 0x00, 0x00},
        {0xbf, 0x00, 0x10, 0x00, 0x00, 0xbe, 0x00, 0x10, 0x00, 0x00},
        10,
    },
    {
        "CUSA00556",
        "TLOU Phase 3: Job signal label buffer page-isolate (0x983cb2)",
        "ORBIS_PATCH_JOB_SIGNAL_ISOLATE",
        1,
        "TLOU Phase 3: Page-align and pad job signal label buffer (0x983cb2) to 4 KiB in tag 0x2e "
        "heap. "
        "Eliminates ~1,061 ms/5s write faults at 0x984766, 0x984a78, and 0x983407 by placing "
        "labels on their own page.",
        {0xc7, 0x45, 0xd0, 0x2e, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x75, 0xd0,
         0xbf, 0x00, 0x01, 0x00, 0x00, 0xba, 0x10, 0x00, 0x00, 0x00, 0xe8},
        22,
        11,
        {0xbf, 0x00, 0x01, 0x00, 0x00, 0xba, 0x10, 0x00, 0x00, 0x00},
        {0xbf, 0x00, 0x10, 0x00, 0x00, 0xba, 0x00, 0x10, 0x00, 0x00},
        10,
    },
    {
        "CUSA00556",
        "TLOU Phase 3: Enlarge RenderPool heap size (0x292540)",
        "ORBIS_PATCH_RENDERPOOL_SIZE",
        1,
        "TLOU Phase 3: Increase RenderPool heap size from 10 MiB (0x9c4000) to 16 MiB (0x1000000) "
        "at 0x292540 "
        "to accommodate page-aligned character sphere and occluder buffers without exhausting "
        "HeapArena.",
        {0x48, 0xc7, 0x05, 0x2d, 0x8c, 0x37, 0x01, 0x00, 0x40, 0x9c, 0x00},
        11,
        7,
        {0x00, 0x40, 0x9c, 0x00},
        {0x00, 0x00, 0x00, 0x01},
        4,
    },
    {
        "CUSA00556",
        "TLOU Phase 3: Allow heap enlargement in ValidateContext (0xa9ee45)",
        "ORBIS_PATCH_VALIDATE_CONTEXT",
        1,
        "TLOU Phase 3: Bypass exact heap-size match assertion in ValidateContext (0xa9ee45) by "
        "changing "
        "'cmp %r14, %rbx' to 'cmp %r14, %r14', allowing enlarged heap pools to exceed retail PS4 "
        "budgets.",
        {0x4c, 0x39, 0xf3, 0x0f, 0x84, 0xa1, 0x00, 0x00, 0x00},
        9,
        0,
        {0x4c, 0x39, 0xf3},
        {0x4d, 0x39, 0xf6},
        3,
    },
    {
        "CUSA00556",
        "TLOU Phase 3: Force Table 0 page-isolated allocation (0x9adf61)",
        "ORBIS_PATCH_FORCE_VISTABLE0_ISOLATE",
        0,
        "TLOU Phase 3: Force primary visibility table to always use page-aligned allocation path "
        "at 0x9adf6f "
        "by changing 'je 0x9adf6f' to unconditional 'jmp 0x9adf6f', bypassing unaligned operator "
        "new[] fallback.",
        {0x49, 0x39, 0xc7, 0x74, 0x0c, 0xbf, 0x80, 0x0a},
        8,
        3,
        {0x74, 0x0c},
        {0xeb, 0x0c},
        2,
    },
    {
        "CUSA00556",
        "TLOU Phase 3: Force Table 1 page-isolated allocation (0x9ae70b)",
        "ORBIS_PATCH_FORCE_VISTABLE1_ISOLATE",
        0,
        "TLOU Phase 3: Force secondary visibility table to always use page-aligned allocation path "
        "at 0x9ae718 "
        "by NOPing out 'jne 0x9ae790', bypassing unaligned operator new[] fallback.",
        {0x48, 0x39, 0xc3, 0x0f, 0x85, 0x7f, 0x00, 0x00, 0x00},
        9,
        3,
        {0x0f, 0x85, 0x7f, 0x00, 0x00, 0x00},
        {0x90, 0x90, 0x90, 0x90, 0x90, 0x90},
        6,
    },
};

/* The job manager pointer (ndjob), read from the code next to table patch ORBIS_PATCH_JOB_SLEEP's
 * site by tlou_table_applied; NULL while that patch is off. */
static uint8_t **ndjob_manager_global;

/* Power save for the ndjob workers: the game turns it on only in some transitions, so it is also
 * set directly once the job manager exists (when the first worker thread is created). Setting the
 * flag itself keeps both sides consistent: job producers read it to decide whether to wake sleeping
 * workers. */
static void tlou_on_thread_created(const char *name)
{
    static int done;
    if (done || !ndjob_manager_global || strncmp(name, "NdJobWorkerThread", 17))
        return;
    uint8_t *manager = *ndjob_manager_global;
    if (!manager)
        return;
    manager[0x59] = 1;
    done = 1;
    printf("Patch: ndjob power save set (manager %p): idle workers block instead of spinning\n",
           (void *)manager);
}

/* Writes the rel32 at code[at] (the last 4 bytes of a call, jmp or jcc) for code that will run at
 * `place`, so that it reaches `target`. */
static void set_rel32(unsigned char *code, size_t at, const unsigned char *place,
                      const unsigned char *target)
{
    const int32_t d = (int32_t)(target - (place + at + 4));
    memcpy(code + at, &d, 4);
}

/* Writes the rel8 at code[at] (a short jmp or jcc) for code that will run at `place`, so that it
 * reaches `target`. */
static void set_rel8(unsigned char *code, size_t at, const unsigned char *place,
                     const unsigned char *target)
{
    code[at] = (unsigned char)(int8_t)(target - (place + at + 1));
}

/* Writes the host address `address` into the 8-byte slot at code[at] (a movabs immediate). */
static void set_abs64(unsigned char *code, size_t at, uint64_t address)
{
    memcpy(code + at, &address, 8);
}

/* 1 when the `n` bytes at `code` match `sig` where `mask` (NULL: every byte) is 0xff; mask bytes
 * 0x00 match anything. */
static int sig_matches(const unsigned char *code, const unsigned char *sig, const unsigned char *mask,
                       size_t n)
{
    if (!mask)
        return !memcmp(code, sig, n);
    for (size_t j = 0; j < n; ++j)
        if ((code[j] ^ sig[j]) & mask[j])
            return 0;
    return 1;
}

/* Every match of `sig` (`n` bytes, `mask` as in sig_matches) in the executable segments; the first
 * `cap` are stored in `out`. Returns the number of matches. */
static int exec_find_all(Module *main, const unsigned char *sig, const unsigned char *mask, size_t n,
                         unsigned char **out, int cap)
{
    int count = 0;
    for (int i = 0; i < main->phnum; ++i) {
        if (main->ph[i].type != 1 || !(main->ph[i].flags & 1))
            continue;
        unsigned char *code = main->base + main->ph[i].vaddr;
        for (uint64_t k = 0; k + n <= main->ph[i].filesz; ++k)
            if (sig_matches(code + k, sig, mask, n)) {
                if (count < cap)
                    out[count] = code + k;
                ++count;
            }
    }
    return count;
}

/* `mov rdi, rbx; mov esi, 0x10; call <aligned new>` (eboot+0x674223 in 1.00): the first of the
 * three skeleton-matrix calls, also where the aligned allocator is found. */
static const unsigned char skeleton_call_sig1[13] = {
    0x48, 0x89, 0xdf,             /* mov rdi, rbx */
    0xbe, 0x10, 0x00, 0x00, 0x00, /* mov esi, 0x10 */
    0xe8, 0x98, 0x16, 0x43, 0x00  /* call 0xaa58c0 */
};
/* The second (eboot+0x674266) and third (+0x6742a8) skeleton-matrix calls. */
static const unsigned char skeleton_call_sig2[14] = {
    0x48, 0x8d, 0x3c, 0x9b,       /* lea rdi, [rbx+rbx*4] */
    0xbe, 0x10, 0x00, 0x00, 0x00, /* mov esi, 0x10 */
    0xe8, 0x55, 0x16, 0x43, 0x00  /* call 0xaa58c0 */
};
static const unsigned char skeleton_call_sig3[13] = {
    0x48, 0x89, 0xdf,             /* mov rdi, rbx */
    0xbe, 0x10, 0x00, 0x00, 0x00, /* mov esi, 0x10 */
    0xe8, 0x13, 0x16, 0x43, 0x00  /* call 0xaa58c0 */
};
/* The game's aligned allocation entry `void *new(size, align)` (0xaa58c0 in 1.00; 0xaa58a0 is an
 * identical copy): `lea rdx, [rip+name]` (its displacement varies), then a fixed tail at +7. */
static const unsigned char aligned_new_head[] = {0x48, 0x8d, 0x15}; /* lea rdx, [rip+...] */
static const unsigned char aligned_new_tail[] = {
    0x31, 0xc9,       /* xor ecx, ecx */
    0x49, 0x89, 0xd0, /* mov r8, rdx */
    0xe9,             /* jmp <alloc> */
};
enum {
    ALIGNED_NEW_TAIL_AT = 7
};
static unsigned char *aligned_new_cached;
static int aligned_new_looked;

/* The game's aligned allocation entry (the target of the skeleton-matrix calls), or NULL if it is
 * not found or not the expected code (reason printed). Looked up once and cached, before the
 * skeleton patch rewrites the call it is read from. */
static unsigned char *aligned_new_entry(Module *main)
{
    if (aligned_new_looked)
        return aligned_new_cached;
    aligned_new_looked = 1;
    unsigned char *site = exec_find_unique(main, skeleton_call_sig1, sizeof(skeleton_call_sig1),
                                           "aligned new lookup");
    if (!site)
        return NULL;
    unsigned char *t = rel32_target(site + 8);
    if (memcmp(t, aligned_new_head, sizeof(aligned_new_head)) ||
        memcmp(t + ALIGNED_NEW_TAIL_AT, aligned_new_tail, sizeof(aligned_new_tail))) {
        puts("Patch lookup: aligned new entry has unexpected code, dependent patches not applied");
        return NULL;
    }
    aligned_new_cached = t;
    return t;
}

/* Default OFF: tried 2026-10-26 04:08, 35 -> 25 FPS. The rings churn ~260,000 page-rounded
 * allocations per 5 s; discarding ~560,000 GPU-modified pages per 5 s (a protection change each,
 * then a re-upload when the GPU binds them) cost far more than the faults it removed, and the
 * memcpy faults it targeted did not drop (their pages share GPU outputs placed by 0x996e70, see
 * tlou_patch_uav_isolate). ORBIS_PATCH_RING_DISCARD=1 turns it on for experiments. */
static int ring_discard_enabled(void)
{
    const char *v = getenv("ORBIS_PATCH_RING_DISCARD");
    return v && v[0] == '1';
}

/* MarkVisible (eboot+0x9ad0e0 in 1.00) with the alignment padding after it, and its rewrite: the
 * store `entries[i].is_visible = 1` is made only when the byte is not 1 already. */
static const unsigned char mark_visible_orig[48] = {
    0x8b, 0x07, 0x85, 0xc0, 0x74, 0x20, 0x48, 0x8b, 0x4f, 0x08, 0x48, 0x83,
    0xc1, 0x2c, 0x31, 0xd2, 0x39, 0x71, 0xf8, 0x75, 0x07, 0xc6, 0x01, 0x01,
    0xc6, 0x47, 0x30, 0x01, 0x48, 0x83, 0xc1, 0x38, 0xff, 0xc2, 0x39, 0xc2,
    0x72, 0xea, 0xc3, 0x66, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00 /* padding */
};
static const unsigned char mark_visible_new[48] = {
    0x8b, 0x07,             /* mov eax, [rdi]            count */
    0x85, 0xc0,             /* test eax, eax */
    0x74, 0x25,             /* je ret */
    0x48, 0x8b, 0x4f, 0x08, /* mov rcx, [rdi+8]          entries */
    0x48, 0x83, 0xc1, 0x2c, /* add rcx, 0x2c             &entries[0].is_visible */
    0x31, 0xd2,             /* xor edx, edx */
    0x39, 0x71, 0xf8,       /* loop: cmp [rcx-8], esi    entries[i].id == id? */
    0x75, 0x0c,             /* jne next */
    0x80, 0x39, 0x01,       /* cmp byte [rcx], 1 */
    0x74, 0x03,             /* je any */
    0xc6, 0x01, 0x01,       /* mov byte [rcx], 1 */
    0xc6, 0x47, 0x30, 0x01, /* any: mov byte [rdi+0x30], 1 */
    0x48, 0x83, 0xc1, 0x38, /* next: add rcx, 0x38 */
    0xff, 0xc2,             /* inc edx */
    0x39, 0xc2,             /* cmp edx, eax */
    0x72, 0xe5,             /* jb loop */
    0xc3,                   /* ret */
    0x90, 0x90, 0x90, 0x90};
/* MarkAllVisible (eboot+0x9ad110) with its padding, and its rewrite (the same filter; a context
 * without entries still gets ctx->any_visible). */
static const unsigned char mark_all_visible_orig[48] = {
    0x8b, 0x07, 0x85, 0xc0, 0x74, 0x17, 0x48, 0x8b, 0x4f, 0x08, 0x48, 0x83,
    0xc1, 0x2c, 0x31, 0xd2, 0xc6, 0x01, 0x01, 0x48, 0x83, 0xc1, 0x38, 0xff,
    0xc2, 0x39, 0xc2, 0x72, 0xf3, 0xc6, 0x47, 0x30, 0x01, 0xc3, 0x66, 0x66,
    0x66, 0x66, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00 /* padding */
};
static const unsigned char mark_all_visible_new[48] = {
    0x8b, 0x07,             /* mov eax, [rdi] */
    0x85, 0xc0,             /* test eax, eax */
    0x74, 0x1c,             /* je any (count 0 still sets any_visible) */
    0x48, 0x8b, 0x4f, 0x08, /* mov rcx, [rdi+8] */
    0x48, 0x83, 0xc1, 0x2c, /* add rcx, 0x2c */
    0x31, 0xd2,             /* xor edx, edx */
    0x80, 0x39, 0x01,       /* loop: cmp byte [rcx], 1 */
    0x74, 0x03,             /* je next */
    0xc6, 0x01, 0x01,       /* mov byte [rcx], 1 */
    0x48, 0x83, 0xc1, 0x38, /* next: add rcx, 0x38 */
    0xff, 0xc2,             /* inc edx */
    0x39, 0xc2,             /* cmp edx, eax */
    0x72, 0xee,             /* jb loop */
    0xc6, 0x47, 0x30, 0x01, /* any: mov byte [rdi+0x30], 1 */
    0xc3,                   /* ret */
    0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};

/* TLOU Phase 3: Visibility write filter (0x9ad0e0 MarkVisible & 0x9ad110 MarkAllVisible).
 * The culling loop stores entries[i].is_visible = 1 every frame; a store that would not change
 * the byte is skipped (read first). Pages the GPU only reads stay write-protected and readable,
 * so skipping redundant stores avoids their write faults. (entries[i].is_visible is read by the
 * culling at 0x9aceac: the store itself must stay, only redundant ones are skipped.)
 * The rewritten functions are 9 and 14 bytes longer; they use the alignment padding after each
 * function, which is part of the signature so it is checked to be padding.
 * MarkAllVisible sets ctx->any_visible (+0x30) also when the context has no entries, as the
 * original does (the 2026-10-26 version skipped it for count 0). */
static void tlou_vis_write_filter(Module *main)
{
    static const char *name = "TLOU Phase 3: Visibility write filter (0x9ad0e0, 0x9ad110)";
    if (patch_env_off("ORBIS_PATCH_VIS_FILTER", name))
        return;
    unsigned char *s1 = exec_find_unique(main, mark_visible_orig, sizeof(mark_visible_orig), name);
    unsigned char *s2 =
        exec_find_unique(main, mark_all_visible_orig, sizeof(mark_all_visible_orig), name);
    if (!s1 || !s2)
        return;
    memcpy(s1, mark_visible_new, sizeof(mark_visible_new));
    memcpy(s2, mark_all_visible_new, sizeof(mark_all_visible_new));
    printf("Patch '%s' applied at eboot.bin+0x%llx and +0x%llx\n", name,
           (unsigned long long)(s1 - main->base), (unsigned long long)(s2 - main->base));
}

/* TLOU Phase 3: Skeleton matrix buffer page-isolation (0x674223, 0x674266, 0x6742a8).
 * Character bone matrix arrays (0x6741c0) were allocated with align 16 next to BigMalloc
 * free-list headers and job structures (faults at 0xf6c015, 0xf6b812, 0xa9d909). The three
 * calls go through a cave that rounds the size up to whole pages and asks for 4 KiB alignment:
 *   add rdi, 0xfff; and rdi, -0x1000; mov esi, 0x1000; jmp <aligned new> */
static void tlou_patch_skeleton_buffers(Module *main)
{
    static const char *name = "TLOU Phase 3: Skeleton matrix buffer page-isolation";
    if (patch_env_off("ORBIS_PATCH_SKELETON_ALIGN", name))
        return;
    unsigned char *p1 =
        exec_find_unique(main, skeleton_call_sig1, sizeof(skeleton_call_sig1), name);
    unsigned char *p2 =
        exec_find_unique(main, skeleton_call_sig2, sizeof(skeleton_call_sig2), name);
    unsigned char *p3 =
        exec_find_unique(main, skeleton_call_sig3, sizeof(skeleton_call_sig3), name);
    if (!p1 || !p2 || !p3)
        return;
    unsigned char *s1 = p1 + 8, *s2 = p2 + 9, *s3 = p3 + 8;
    unsigned char *target = rel32_target(s1);
    if (rel32_target(s2) != target || rel32_target(s3) != target ||
        target != aligned_new_entry(main)) {
        printf("Patch '%s': the three calls do not reach the aligned allocator, not applied\n",
               name);
        return;
    }
    unsigned char *tramp = build_alloc_cave(name, 0, target, ring_discard_enabled());
    if (!tramp)
        return;
    write_call(s1, tramp, 0);
    write_call(s2, tramp, 0);
    write_call(s3, tramp, 0);
    printf("Patch '%s' applied (eboot.bin+0x%llx, +0x%llx, +0x%llx via cave +0x%llx)\n", name,
           (unsigned long long)(s1 - main->base), (unsigned long long)(s2 - main->base),
           (unsigned long long)(s3 - main->base), (unsigned long long)(tramp - main->base));
}

/* ---- Small visibility arrays in host memory (ORBIS_PATCH_VIS_HOST, off by default) ----
 * 2026-10-26 04:21 run: the top slow fault (eboot+0x9ad0fa, MarkVisible's store, ~380 faults and
 * ~3.3 s of stalls per 5 s) stores into small VisibilityContext arrays (count < 16) on the same
 * 4 KiB page as tiny outputs of compute shader cb480ff9 that the GPU rewrites every frame. Those
 * outputs are not carved by the game allocator (allocator trace 2026-10-24), and the arrays
 * cannot get their own guest pages (the Particle Manager / DCLoader budgets ran out, crash on
 * Continue). The arrays are CPU-only (written at 0x9ad0fa/0x9ad110/0x9ac8de/0x9aceff, read at
 * 0x9aceac), never freed one by one (VisibilityContext::Init overwrites [ctx+8]; the owning heap
 * is reset as a whole) and only rebased when their heap block moves (0x9ac1f0 adjusts a pointer
 * only if it lies in the moved range). So they can live in host memory the GPU never maps: no
 * page sharing, no guest budget. Bump-allocated, 16-byte aligned, zeroed, never reused (a few
 * hundred bytes per context; bounded by how often the selected callers run, see the stats).
 * Callers are selected by VisibilityContext::Init's return address: ORBIS_PATCH_VIS_HOST=chars
 * hosts the character contexts (vis_host_char_callers), =all every caller (watch the stats line:
 * host memory in use; past 512 MiB the game allocates again). */
static uint8_t *vis_host_main_base;
static int vis_host_all;
/* VisibilityContext::Init's return addresses of the character contexts: eboot+0x9bdd3c (count
 * from mesh data) and +0x9bdd55 (count 4). */
static const uint64_t vis_host_char_callers[] = {0x9bdd3c, 0x9bdd55};
static volatile LONG64 vis_host_used;
#define VIS_HOST_CHUNK  (8u << 20)
#define VIS_HOST_CHUNKS 64
typedef struct {
    uint64_t caller;
    volatile LONG64 calls, bytes, hosted;
} VisHostStat;
static VisHostStat vis_host_stats[32];
static volatile LONG64 vis_host_last_print;

/* Counts one array allocation of `caller`: a new caller claims a free slot (another thread may win
 * it; the loop then finds that thread's slot). */
static void vis_host_count(uint64_t caller, uint64_t size, int hosted)
{
    for (int i = 0; i < 32; ++i) {
        if (!vis_host_stats[i].caller)
            InterlockedCompareExchange64((volatile LONG64 *)&vis_host_stats[i].caller,
                                         (LONG64)caller, 0);
        if (vis_host_stats[i].caller != caller)
            continue;
        InterlockedIncrement64(&vis_host_stats[i].calls);
        InterlockedAdd64(&vis_host_stats[i].bytes, (LONG64)size);
        if (hosted)
            InterlockedIncrement64(&vis_host_stats[i].hosted);
        break;
    }
}

/* ORBIS_FRAME_STATS=1: every 5 s one thread prints the host memory in use and each caller's
 * allocations since the last line. */
static void vis_host_print_stats(void)
{
    static int stats = -1;
    if (stats < 0) {
        const char *e = getenv("ORBIS_FRAME_STATS");
        stats = e && e[0] == '1';
    }
    if (!stats)
        return;
    const LONG64 now = (LONG64)GetTickCount64();
    const LONG64 last = vis_host_last_print;
    if (now - last < 5000 || InterlockedCompareExchange64(&vis_host_last_print, now, last) != last)
        return;
    printf(
        "Visibility arrays (5 s): host memory in use %lld KiB; by VisibilityContext::Init caller:",
        (long long)(vis_host_used >> 10));
    for (int i = 0; i < 32 && vis_host_stats[i].caller; ++i) {
        const LONG64 calls = InterlockedExchange64(&vis_host_stats[i].calls, 0);
        const LONG64 bytes = InterlockedExchange64(&vis_host_stats[i].bytes, 0);
        const LONG64 hosted = InterlockedExchange64(&vis_host_stats[i].hosted, 0);
        if (calls)
            printf(" +0x%llx %lld calls %lld B (%lld in host)",
                   (unsigned long long)vis_host_stats[i].caller, (long long)calls, (long long)bytes,
                   (long long)hosted);
    }
    printf("\n");
    fflush(stdout);
}

/* `rounded` bytes of host memory from the 8 MiB chunks, or NULL when all 64 (512 MiB) are used or a
 * chunk cannot be committed: the game then allocates. The bump offset only grows; a request that
 * would straddle a chunk's end skips the rest of that chunk. A chunk is committed on first use (a
 * thread that loses the race frees its own). */
static void *vis_host_bump(uint64_t rounded)
{
    static uint8_t *volatile chunks[VIS_HOST_CHUNKS];
    for (;;) {
        const uint64_t start =
            (uint64_t)(InterlockedAdd64(&vis_host_used, (LONG64)rounded) - (LONG64)rounded);
        const uint64_t index = start / VIS_HOST_CHUNK, offset = start % VIS_HOST_CHUNK;
        if (index >= VIS_HOST_CHUNKS)
            return NULL;
        if (offset + rounded > VIS_HOST_CHUNK)
            continue;
        uint8_t *c = chunks[index];
        if (!c) {
            uint8_t *fresh =
                VirtualAlloc(NULL, VIS_HOST_CHUNK, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            if (!fresh)
                return NULL;
            if (InterlockedCompareExchangePointer((void *volatile *)&chunks[index], fresh, NULL))
                VirtualFree(fresh, 0, MEM_RELEASE);
            c = chunks[index];
        }
        return c + offset;
    }
}

/* Called from the cave with the array size and VisibilityContext::Init's return address: host
 * memory for a selected caller's array of up to 64 KiB, or NULL to let the game allocate as
 * before. */
static ORBIS_ABI void *vis_host_alloc(uint64_t size, uint64_t return_address)
{
    const uint64_t caller = return_address - (uint64_t)(uintptr_t)vis_host_main_base;
    int selected = vis_host_all;
    for (size_t i = 0;
         i < sizeof(vis_host_char_callers) / sizeof(vis_host_char_callers[0]) && !selected; ++i)
        selected = vis_host_char_callers[i] == caller;
    void *p = selected && size && size <= 0x10000 ? vis_host_bump((size + 15) & ~15ull) : NULL;
    vis_host_count(caller, size, p != NULL);
    vis_host_print_stats();
    return p;
}

/* 1 when ORBIS_PATCH_VIS_HOST turns the host arrays on: =chars the character contexts, =all every
 * caller (tried 2026-10-26 04:35: it removed 0x99743f but the same pages then faulted at 0x9b6848,
 * more stall in total, ~5.8 vs ~3.7 s per 5 s: the first CPU store to a page the GPU wrote pays
 * the readback, whoever makes it). Off by default since 2026-10-26 15:27: the game does free these
 * arrays when an area unloads ("Trying to delete an invalid pointer b081f..." for the host
 * addresses), and with them on, the flashlight lit nothing in the next area. */
static int vis_host_setup(Module *main)
{
    const char *v = getenv("ORBIS_PATCH_VIS_HOST");
    if (!(v && (!strcmp(v, "chars") || !strcmp(v, "all")))) {
        puts("Patch 'TLOU Phase 3: Small visibility arrays in host memory': off "
             "(ORBIS_PATCH_VIS_HOST=chars to try)");
        return 0;
    }
    vis_host_main_base = main->base;
    vis_host_all = !strcmp(v, "all");
    return 1;
}

/* Cave replacing the small-array `call new(size)` inside VisibilityContext::Init (rbp is Init's
 * frame, so [rbp+8] is Init's return address; rbx is Init's and is saved here). Entered by call
 * (rsp = 8 mod 16): one push aligns the host call. vis_host_alloc goes in at VIS_HOST_FN_AT, the
 * game's `new` (rel32) at VIS_HOST_NEW_AT. */
static const unsigned char vis_host_cave_template[] = {
    0x53,                                     /*  0: push rbx */
    0x48, 0x89, 0xfb,                         /*  1: mov rbx, rdi */
    0x48, 0x8b, 0x75, 0x08,                   /*  4: mov rsi, [rbp+8] */
    0x48, 0xb8, 0,    0,    0, 0, 0, 0, 0, 0, /*  8: movabs rax, vis_host_alloc */
    0xff, 0xd0,                               /* 18: call rax */
    0x48, 0x85, 0xc0,                         /* 20: test rax, rax */
    0x75, 0x09,                               /* 23: jne done */
    0x48, 0x89, 0xdf,                         /* 25: mov rdi, rbx */
    0x5b,                                     /* 28: pop rbx */
    0xe9, 0,    0,    0,    0,                /* 29: jmp new */
    0x5b,                                     /* 34: done: pop rbx */
    0xc3,                                     /* 35: ret */
};
enum {
    VIS_HOST_FN_AT = 10,
    VIS_HOST_NEW_AT = 30
};
_Static_assert(sizeof(vis_host_cave_template) == 36, "host array cave layout");

/* The host-array cave (vis_host_cave_template) aimed at vis_host_alloc and the game's `new`, or
 * NULL (reason printed). */
static unsigned char *build_vis_host_cave(const char *name, unsigned char *plain_new)
{
    unsigned char code[sizeof(vis_host_cave_template)];
    memcpy(code, vis_host_cave_template, sizeof(code));
    set_abs64(code, VIS_HOST_FN_AT, (uint64_t)(uintptr_t)vis_host_alloc);
    unsigned char *cave = cave_alloc(sizeof(code), name);
    if (!cave)
        return NULL;
    set_rel32(code, VIS_HOST_NEW_AT, cave, plain_new);
    memcpy(cave, code, sizeof(code));
    return cave;
}

/* VisibilityContext::Init's array allocation (eboot+0x9ac07c in 1.00): the je into the tag 0x37
 * path, the general heap's `new(count * 0x38)` (align 16) with its zeroing loop, and the jmp to the
 * store of [r14+8]. */
static const unsigned char vis_array_orig[63] = {
    0x74, 0x3d,                                     /* je <tag 0x37 path> */
    0x31, 0xc0,                                     /* xor eax, eax */
    0x85, 0xdb,                                     /* test ebx, ebx */
    0x0f, 0x84, 0x81, 0x00, 0x00, 0x00,             /* je done */
    0x89, 0xd8,                                     /* mov eax, ebx */
    0x48, 0x6b, 0xd8, 0x38,                         /* imul rbx, rax, 0x38 */
    0x48, 0x89, 0xdf,                               /* mov rdi, rbx */
    0xe8, 0xaa, 0x97, 0x0f, 0x00,                   /* call new */
    0x48, 0x89, 0xc1,                               /* mov rcx, rax */
    0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00,       /* nop */
    0x48, 0xc7, 0x41, 0x08, 0x00, 0x00, 0x00, 0x00, /* loop: mov qword [rcx+8], 0 */
    0x48, 0xc7, 0x01, 0x00, 0x00, 0x00, 0x00,       /* mov qword [rcx], 0 */
    0x48, 0x83, 0xc1, 0x38,                         /* add rcx, 0x38 */
    0x48, 0x83, 0xc3, 0xc8,                         /* add rbx, -0x38 */
    0x75, 0xe7,                                     /* jne loop */
    0xeb, 0x4e,                                     /* jmp done */
};
/* The original's `call new` in the block, and the tag 0x37 path's zeroing loop after it
 * (eboot+0x9ac0df), which starts with `mov rcx, rax`. */
enum {
    VIS_ARRAY_ORIG_NEW_AT = 21,
    VIS_ARRAY_ZERO_LOOP_AT = 0x63
};
static const unsigned char vis_array_zero_loop[] = {0x48, 0x89, 0xc1}; /* mov rcx, rax */
/* The rewritten block: small arrays (count < 16) keep `new(count * 0x38)`, larger ones get whole
 * pages, 4 KiB aligned; both then zero the array in the tag 0x37 path's loop. */
static const unsigned char vis_array_template[] = {
    0x83, 0xfb, 0x10,                         /*  0: cmp ebx, 16 */
    0x7d, 0x1a,                               /*  3: jge big */
    0x31, 0xc0,                               /*  5: xor eax, eax */
    0x85, 0xdb,                               /*  7: test ebx, ebx */
    0x0f, 0x84, 0,    0,    0,    0,          /*  9: je done */
    0x89, 0xd8,                               /* 15: mov eax, ebx */
    0x48, 0x6b, 0xd8, 0x38,                   /* 17: imul rbx, rax, 0x38 */
    0x48, 0x89, 0xdf,                         /* 21: mov rdi, rbx */
    0xe8, 0,    0,    0,    0,                /* 24: call <small new> */
    0xeb, 0,                                  /* 29: jmp zero_loop */
    0x89, 0xd8,                               /* 31: big: mov eax, ebx */
    0x48, 0x6b, 0xd8, 0x38,                   /* 33: imul rbx, rax, 0x38 */
    0x48, 0x8d, 0xbb, 0xff, 0x0f, 0x00, 0x00, /* 37: lea rdi, [rbx+0xfff] */
    0x48, 0x81, 0xe7, 0x00, 0xf0, 0xff, 0xff, /* 44: and rdi, -0x1000 */
    0xbe, 0x00, 0x10, 0x00, 0x00,             /* 51: mov esi, 0x1000 */
    0xe8, 0,    0,    0,    0,                /* 56: call <aligned new> */
    0xeb, 0,                                  /* 61: jmp zero_loop */
};
enum {
    VIS_ARRAY_DONE_AT = 11,
    VIS_ARRAY_SMALL_AT = 25,
    VIS_ARRAY_LOOP1_AT = 30,
    VIS_ARRAY_ALIGNED_AT = 57,
    VIS_ARRAY_LOOP2_AT = 62
};
_Static_assert(sizeof(vis_array_template) == sizeof(vis_array_orig), "rewrite fills the block");

/* The allocator for small arrays: the host-memory cave when ORBIS_PATCH_VIS_HOST turns it on
 * (vis_host_alloc), else the game's own `new`. */
static unsigned char *vis_array_small_new(Module *main, unsigned char *plain_new)
{
    static const char *host_name = "TLOU Phase 3: Small visibility arrays in host memory";
    if (!vis_host_setup(main))
        return plain_new;
    unsigned char *cave = build_vis_host_cave(host_name, plain_new);
    if (!cave)
        return plain_new;
    printf("Patch '%s' applied (cave +0x%llx; %s)\n", host_name,
           (unsigned long long)(cave - main->base),
           vis_host_all ? "all callers" : "character contexts +0x9bdd3c, +0x9bdd55");
    return cave;
}

/* TLOU Phase 3: Visibility context array page-isolation (VisibilityContext::Init, 0x9ac07c).
 * The array ([r14+8], written at 0x9ad0fa/0x9ad110) was allocated with align 16, either from the
 * current allocator or (when that is the general heap) from tag 0x37 (Const Buffer Mgr, Onion
 * memory shared with GPU constant buffers). Rewritten (vis_array_template): always the current
 * allocator; contexts with fewer than 16 entries keep the original small allocation (DCLoader
 * Script Data and Particle Manager budgets), larger ones get whole pages, 4 KiB aligned. The tag
 * 0x37 path after the rewrite is no longer reached; its zeroing loop is. */
static void tlou_patch_visibility_array(Module *main)
{
    static const char *name = "TLOU Phase 3: Visibility context array page-isolation (count >= 16)";
    if (patch_env_off("ORBIS_PATCH_VIS_ARRAY_ISOLATE", name))
        return;
    unsigned char *site = exec_find_unique(main, vis_array_orig, sizeof(vis_array_orig), name);
    unsigned char *aligned = aligned_new_entry(main);
    if (!site || !aligned)
        return;
    unsigned char *plain_new = rel32_target(site + VIS_ARRAY_ORIG_NEW_AT);
    unsigned char *done =
        site + sizeof(vis_array_orig) + (int8_t)vis_array_orig[sizeof(vis_array_orig) - 1];
    unsigned char *zero_loop = site + VIS_ARRAY_ZERO_LOOP_AT;
    if (memcmp(zero_loop, vis_array_zero_loop, sizeof(vis_array_zero_loop))) {
        printf("Patch '%s': zeroing loop not where expected, not applied\n", name);
        return;
    }
    unsigned char *small_new = vis_array_small_new(main, plain_new);
    unsigned char repl[sizeof(vis_array_template)];
    memcpy(repl, vis_array_template, sizeof(repl));
    set_rel32(repl, VIS_ARRAY_DONE_AT, site, done);
    set_rel32(repl, VIS_ARRAY_SMALL_AT, site, small_new);
    set_rel8(repl, VIS_ARRAY_LOOP1_AT, site, zero_loop);
    set_rel32(repl, VIS_ARRAY_ALIGNED_AT, site, aligned);
    set_rel8(repl, VIS_ARRAY_LOOP2_AT, site, zero_loop);
    memcpy(site, repl, sizeof(repl));
    printf("Patch '%s' applied at eboot.bin+0x%llx\n", name,
           (unsigned long long)(site - main->base));
}

/* The entity culling loop's visibility store (eboot+0xa72f30 in 1.00): je over the load and the
 * `or`. */
static const unsigned char vis_bit_orig[10] = {
    0x74, 0x08,                   /* je +8 */
    0x49, 0x8b, 0x44, 0x24, 0x40, /* mov rax, [r12+0x40] */
    0x83, 0x08, 0x20,             /* or dword [rax], 0x20 */
};
/* Its cave: the same load, and the `or` only when the bit is clear. */
static const unsigned char vis_bit_cave[19] = {
    0x49, 0x8b, 0x44, 0x24, 0x40, /* mov rax, [r12+0x40] */
    0x48, 0x85, 0xc0,             /* test rax, rax */
    0x74, 0x08,                   /* je ret */
    0xf6, 0x00, 0x20,             /* test byte [rax], 0x20 */
    0x75, 0x03,                   /* jne ret */
    0x83, 0x08, 0x20,             /* or dword [rax], 0x20 */
    0xc3,                         /* ret */
};

/* TLOU Phase 3: Entity visibility bit check-before-write filter (0xa72f37).
 * The entity culling loop does `or dword [rax], 0x20` thousands of times per frame without
 * checking the bit; on write-protected (GPU-read) pages every one faulted. The load and the `or`
 * become a call of vis_bit_cave and 3 nops, so the je before them still jumps over both (rax ends
 * as the original leaves it; the flags after the site are not read). */
static void tlou_patch_visibility_bit_filter(Module *main)
{
    static const char *name = "TLOU Phase 3: Visibility bit check-before-write filter (0xa72f37)";
    if (patch_env_off("ORBIS_PATCH_VIS_BIT_FILTER", name))
        return;
    unsigned char *site = exec_find_unique(main, vis_bit_orig, sizeof(vis_bit_orig), name);
    if (!site)
        return;
    unsigned char *tramp = cave_alloc(sizeof(vis_bit_cave), name);
    if (!tramp)
        return;
    memcpy(tramp, vis_bit_cave, sizeof(vis_bit_cave));
    write_call(site + 2, tramp, 3);
    printf("Patch '%s' applied at eboot.bin+0x%llx via cave +0x%llx\n", name,
           (unsigned long long)(site - main->base), (unsigned long long)(tramp - main->base));
}

/* Visibility Table 0's allocation (eboot+0x9adf61 in 1.00): operator new[] or, when the current
 * allocator is the general heap, tag 0x37. */
static const unsigned char vis_table0_orig[40] = {
    0x74, 0x0c,                               /* je <tag 0x37> */
    0xbf, 0x80, 0x0a, 0x00, 0x00,             /* mov edi, 0xa80 */
    0xe8, 0xd3, 0x78, 0x0f, 0x00,             /* call operator new[] */
    0xeb, 0x1a,                               /* jmp <after the block> */
    0xc7, 0x45, 0xc8, 0x37, 0x00, 0x00, 0x00, /* mov dword [rbp-0x38], 0x37 */
    0x48, 0x8d, 0x75, 0xc8,                   /* lea rsi, [rbp-0x38] */
    0xbf, 0x80, 0x0a, 0x00, 0x00,             /* mov edi, 0xa80 */
    0xba, 0x10, 0x00, 0x00, 0x00,             /* mov edx, 0x10 */
    0xe8, 0x47, 0x7b, 0x0f, 0x00,             /* call <tagged new> */
};
/* Visibility Table 1's (eboot+0x9ae70b): jne to the operator new[] path, else tag 0x37. */
static const unsigned char vis_table1_orig[31] = {
    0x0f, 0x85, 0x7f, 0x00, 0x00, 0x00,       /* jne <operator new[]> */
    0xc7, 0x45, 0xc8, 0x37, 0x00, 0x00, 0x00, /* mov dword [rbp-0x38], 0x37 */
    0xbf, 0x80, 0x0a, 0x00, 0x00,             /* mov edi, 0xa80 */
    0x4c, 0x89, 0xfe,                         /* mov rsi, r15 */
    0xba, 0x10, 0x00, 0x00, 0x00,             /* mov edx, 0x10 */
    0xe8, 0xa6, 0x73, 0x0f, 0x00,             /* call <tagged new> */
};
/* The new size and alignment: one page each. */
static const unsigned char vis_table_size_align[10] = {
    0xbf, 0x00, 0x10, 0x00, 0x00, /* mov edi, 0x1000 */
    0xbe, 0x00, 0x10, 0x00, 0x00, /* mov esi, 0x1000 */
};

/* TLOU Phase 3: Visibility Table 0 & Table 1 heap isolation (0x9adf61 & 0x9ae70b).
 * Both tables (0xa80 bytes, written at 0x9ad0fa) were allocated in tag 0x37 (Const Buffer Mgr,
 * Onion memory with active GPU constant buffers on the same pages) when the current allocator
 * is the general heap. They now always come from the current allocator (as the original's
 * other path does), one 4 KiB page each, 4 KiB aligned. Table 0's block becomes nop, nop, the size
 * and alignment, a call of the aligned `new` and a jmp past the original tag 0x37 call (nops after
 * it); in Table 1's, the jne to the operator new[] path becomes nops, then the size and alignment
 * and the call. */
static void tlou_patch_visibility_tables(Module *main)
{
    static const char *name = "TLOU Phase 3: Visibility Table 0/1 heap isolation";
    if (patch_env_off("ORBIS_PATCH_VIS_TABLE_HEAP", name))
        return;
    unsigned char *t0 = exec_find_unique(main, vis_table0_orig, sizeof(vis_table0_orig), name);
    unsigned char *t1 = exec_find_unique(main, vis_table1_orig, sizeof(vis_table1_orig), name);
    unsigned char *aligned = aligned_new_entry(main);
    if (!t0 || !t1 || !aligned)
        return;
    unsigned char *after0 = t0 + sizeof(vis_table0_orig);
    memset(t0, 0x90, sizeof(vis_table0_orig));
    memcpy(t0 + 2, vis_table_size_align, sizeof(vis_table_size_align));
    write_call(t0 + 12, aligned, 0);
    t0[17] = 0xeb;
    set_rel8(t0, 18, t0, after0);
    memset(t1, 0x90, sizeof(vis_table1_orig));
    memcpy(t1 + 6, vis_table_size_align, sizeof(vis_table_size_align));
    write_call(t1 + 16, aligned, sizeof(vis_table1_orig) - 21);
    printf("Patch '%s' applied at eboot.bin+0x%llx and +0x%llx\n", name,
           (unsigned long long)(t0 - main->base), (unsigned long long)(t1 - main->base));
}

/* The scratch pointer's write site (eboot+0x8e8a19 in 1.00, before the call of 0x93a830) and read
 * site (+0x9e996f, before memcpy). */
static const unsigned char scratch_write_sig[] = {
    0x49, 0x8b, 0x94, 0xc6, 0x60, 0x04, 0x00, 0x00, /* mov rdx, [r14+rax*8+0x460] */
    0x4c, 0x89, 0xff,                               /* mov rdi, r15 */
    0xe8, 0x07, 0x1e, 0x05, 0x00                    /* call 0x93a830 */
};
static const unsigned char scratch_read_sig[] = {
    0x4b, 0x8b, 0xb4, 0xfd, 0x60, 0x04, 0x00, 0x00, /* mov rsi, [r13+r15*8+0x460] */
    0x4c, 0x89, 0xf7,                               /* mov rdi, r14 */
    0x48, 0x89, 0xda,                               /* mov rdx, rbx */
    0xe8                                            /* call memcpy */
};
/* Their caves: the slot's host page (slot & 15) in rdx, resp. rsi. The buffer's address goes in at
 * SCRATCH_BUF_AT. */
static const unsigned char scratch_write_cave[24] = {
    0x48, 0xba, 0,    0,    0, 0, 0, 0, 0, 0, /* movabs rdx, buf */
    0x48, 0x89, 0xc1,                         /* mov rcx, rax */
    0x83, 0xe1, 0x0f,                         /* and ecx, 15 */
    0x48, 0xc1, 0xe1, 0x0c,                   /* shl rcx, 12 */
    0x48, 0x01, 0xca,                         /* add rdx, rcx */
    0xc3                                      /* ret */
};
static const unsigned char scratch_read_cave[25] = {
    0x48, 0xbe, 0,    0,    0, 0, 0, 0, 0, 0, /* movabs rsi, buf */
    0x4d, 0x89, 0xf8,                         /* mov r8, r15 */
    0x41, 0x83, 0xe0, 0x0f,                   /* and r8d, 15 */
    0x49, 0xc1, 0xe0, 0x0c,                   /* shl r8, 12 */
    0x4c, 0x01, 0xc6,                         /* add rsi, r8 */
    0xc3                                      /* ret */
};
enum {
    SCRATCH_BUF_AT = 2
};
static uint8_t host_scratch_buffers[16 * 4096] __attribute__((aligned(4096)));

/* TLOU Phase 3: Bounding-volume scratch buffer isolation (0x93b249).
 * 0x93a830 (called at 0x8e8a24) writes a projected bounding polygon into a per-slot scratch
 * buffer ([0x1ae6730 + slot*8 + 0x460], in Game Garlic, sharing pages with GPU buffers: 5302
 * write faults), and 0x9e9920 copies count*8 bytes of it into a new GPU allocation right after.
 * The scratch is only read by that copy, so both pointer loads (0x8e8a19 and 0x9e996f) now
 * return a host page per slot (slot & 15; the table has 8 slots, +0x460..+0x49f). A box gives a
 * polygon of well under 512 floats, far below the 4 KiB slot.
 * Write site: mov rdx, [r14+rax*8+0x460] -> call cave (rcx is dead: the next call takes
 * rdi, rsi, rdx). Read site: mov rsi, [r13+r15*8+0x460] -> call cave (r8 is dead: the next call
 * is memcpy(rdi, rsi, rdx)). Flags are not read after either site. */
static void tlou_patch_scratch_buffers(Module *main)
{
    static const char *name = "TLOU Phase 3: Scratch buffer isolation (0x93b249)";
    if (patch_env_off("ORBIS_PATCH_SCRATCH_ISOLATE", name))
        return;
    unsigned char *w = exec_find_unique(main, scratch_write_sig, sizeof(scratch_write_sig), name);
    unsigned char *r = exec_find_unique(main, scratch_read_sig, sizeof(scratch_read_sig), name);
    if (!w || !r)
        return;
    unsigned char *t1 = cave_alloc(sizeof(scratch_write_cave), name);
    unsigned char *t2 = t1 ? cave_alloc(sizeof(scratch_read_cave), name) : NULL;
    if (!t1 || !t2)
        return;
    const uint64_t buf = (uint64_t)(uintptr_t)host_scratch_buffers;
    memcpy(t1, scratch_write_cave, sizeof(scratch_write_cave));
    set_abs64(t1, SCRATCH_BUF_AT, buf);
    memcpy(t2, scratch_read_cave, sizeof(scratch_read_cave));
    set_abs64(t2, SCRATCH_BUF_AT, buf);
    write_call(w, t1, 3);
    write_call(r, t2, 3);
    printf("Patch '%s' applied at eboot.bin+0x%llx and +0x%llx via caves +0x%llx, +0x%llx\n", name,
           (unsigned long long)(w - main->base), (unsigned long long)(r - main->base),
           (unsigned long long)(t1 - main->base), (unsigned long long)(t2 - main->base));
}

/* The two reset stores (eboot+0x9ac8da and +0x9acefb in 1.00). */
static const unsigned char vis_reset_sig[9] = {
    0x49, 0x8b, 0x46, 0x08,       /* mov rax, [r14+8] */
    0xc6, 0x44, 0x18, 0x2c, 0x00, /* mov byte [rax+rbx+0x2c], 0 */
};
/* Their cave: the store only when the byte is not 0. */
static const unsigned char vis_reset_cave[18] = {
    0x49, 0x8b, 0x46, 0x08,       /* mov rax, [r14+8] */
    0x80, 0x7c, 0x18, 0x2c, 0x00, /* cmp byte [rax+rbx+0x2c], 0 */
    0x74, 0x06,                   /* je skip */
    0xc6, 0x44, 0x18, 0x2c, 0x00, /* mov byte [rax+rbx+0x2c], 0 */
    0xc3,                         /* ret */
    0xc3                          /* skip: ret */
};

/* TLOU Phase 3: Visibility context reset check-before-write filter (0x9aceff & 0x9ac8da).
 * The reset stores 0 into entries[i].is_visible unconditionally; the cave stores only when the
 * byte is not 0. Both sites are `mov rax, [r14+8]; mov byte [rax+rbx+0x2c], 0` followed by code
 * that does not read the flags. */
static void tlou_patch_visibility_reset_filter(Module *main)
{
    static const char *name = "TLOU Phase 3: Visibility reset filter (0x9ac8da, 0x9aceff)";
    if (patch_env_off("ORBIS_PATCH_VIS_RESET_FILTER", name))
        return;
    unsigned char *sites[2];
    const int n = exec_find_all(main, vis_reset_sig, NULL, sizeof(vis_reset_sig), sites, 2);
    if (n != 2) {
        printf("Patch '%s': found %d sites (2 expected), not applied\n", name, n);
        return;
    }
    unsigned char *tramp = cave_alloc(sizeof(vis_reset_cave), name);
    if (!tramp)
        return;
    memcpy(tramp, vis_reset_cave, sizeof(vis_reset_cave));
    write_call(sites[0], tramp, 4);
    write_call(sites[1], tramp, 4);
    printf("Patch '%s' applied at eboot.bin+0x%llx and +0x%llx via cave +0x%llx\n", name,
           (unsigned long long)(sites[0] - main->base), (unsigned long long)(sites[1] - main->base),
           (unsigned long long)(tramp - main->base));
}

/* ---- Stores beside GPU data (ORBIS_STORE_BESIDE_GPU) ----
 * The reset filters below can make their store through guest_store_beside_gpu, which writes a CPU
 * value beside GPU data without a readback. Those caves save every caller-saved register and
 * xmm0-xmm15 around the host call (movups: no rsp alignment is assumed at the patched site). */

/* ORBIS_STORE_BESIDE_GPU as a number: 0 (unset) keeps the plain caves. */
static int store_beside_gpu_mode(void)
{
    const char *v = getenv("ORBIS_STORE_BESIDE_GPU");
    return v ? atoi(v) : 0;
}

/* A cave being built: `len` bytes written to `p`. */
typedef struct {
    uint8_t *p;
    size_t len;
} CaveEmitter;

/* Appends one byte. */
static void ce_b(CaveEmitter *e, uint8_t b)
{
    e->p[e->len++] = b;
}

/* Appends a 32-bit little-endian value. */
static void ce_u32(CaveEmitter *e, uint32_t v)
{
    memcpy(e->p + e->len, &v, 4);
    e->len += 4;
}

/* Appends a 64-bit little-endian value. */
static void ce_u64(CaveEmitter *e, uint64_t v)
{
    memcpy(e->p + e->len, &v, 8);
    e->len += 8;
}

/* Appends `n` bytes. */
static void ce_bytes(CaveEmitter *e, const void *b, size_t n)
{
    memcpy(e->p + e->len, b, n);
    e->len += n;
}

/* movups [rsp+16*i], xmm<i> (`op` 0x11) or movups xmm<i>, [rsp+16*i] (`op` 0x10) for xmm0-xmm15:
 * xmm8-15 with REX.R and a disp32, the others with no or a disp8. */
static void ce_xmm(CaveEmitter *e, uint8_t op)
{
    for (int i = 0; i < 16; ++i) {
        const uint32_t disp = (uint32_t)(i * 16);
        const uint8_t reg = (uint8_t)(i % 8);
        if (i >= 8)
            ce_b(e, 0x44);
        ce_b(e, 0x0f);
        ce_b(e, op);
        if (i >= 8) {
            ce_b(e, (uint8_t)(0x80 | (reg << 3) | 4));
            ce_b(e, 0x24);
            ce_u32(e, disp);
        } else if (disp == 0) {
            ce_b(e, (uint8_t)((reg << 3) | 4));
            ce_b(e, 0x24);
        } else {
            ce_b(e, (uint8_t)(0x40 | (reg << 3) | 4));
            ce_b(e, 0x24);
            ce_b(e, (uint8_t)disp);
        }
    }
}

/* push rax, rcx, rdx, rsi, rdi, r8-r11; sub rsp, 0x108 (the xmm area and a result slot at
 * [rsp+0x100]). */
static const uint8_t beside_push_regs[] = {
    0x50, 0x51, 0x52, 0x56, 0x57,             /* push rax; push rcx; push rdx; push rsi; push rdi */
    0x41, 0x50, 0x41, 0x51, 0x41, 0x52,       /* push r8; push r9; push r10 */
    0x41, 0x53,                               /* push r11 */
    0x48, 0x81, 0xec, 0x08, 0x01, 0x00, 0x00, /* sub rsp, 0x108 */
};
/* add rsp, 0x108; pop r11-r8, rdi, rsi, rdx, rcx (rax is popped by the caller of this). */
static const uint8_t beside_pop_regs[] = {
    0x48, 0x81, 0xc4, 0x08, 0x01, 0x00, 0x00, /* add rsp, 0x108 */
    0x41, 0x5b, 0x41, 0x5a, 0x41, 0x59,       /* pop r11; pop r10; pop r9 */
    0x41, 0x58,                               /* pop r8 */
    0x5f, 0x5e, 0x5a, 0x59,                   /* pop rdi; pop rsi; pop rdx; pop rcx */
};
/* xor esi, esi; mov edx, 8; movabs r11, <the function's address follows> */
static const uint8_t beside_call8_head[] = {0x31, 0xf6, 0xba, 0x08, 0x00, 0x00, 0x00, 0x49, 0xbb};
/* call r11; mov [rsp+0x100], eax (kept over the xmm restores) */
static const uint8_t beside_call8_keep[] = {0x41, 0xff, 0xd3, 0x89, 0x84, 0x24, 0x00, 0x01, 0x00, 0x00};
/* mov eax, [rsp+0x100] */
static const uint8_t beside_reload_eax[] = {0x8b, 0x84, 0x24, 0x00, 0x01, 0x00, 0x00};
/* test eax, eax; pop rax; jne <over the store, rel8 follows> */
static const uint8_t beside_test_pop[] = {0x85, 0xc0, 0x58, 0x75};
/* je rel32 (to be filled) */
static const uint8_t je_rel32[] = {0x0f, 0x84, 0, 0, 0, 0};
/* popfq; ret */
static const uint8_t popfq_ret[] = {0x9d, 0xc3};

/* The parts of a beside-GPU store cave that depend on the site: the compare with 0 that decides
 * whether the store is needed, the instruction that puts the store's address in rdi, and the
 * original store. */
typedef struct {
    const uint8_t *check, *addr, *store;
    size_t check_n, addr_n, store_n;
} BesideStore;

/* A check-before-write cave that makes the store through `fn` (guest_store_beside_gpu, 8 bytes of
 * 0): pushfq; check; je skip; save the registers (beside_push_regs, xmm0-15); rdi = the address;
 * call fn with esi = 0, edx = 8; restore; the original store only when fn returned 0; popfq; ret
 * (skip: popfq; ret). Returns the cave's length. */
static size_t emit_beside_store_cave(uint8_t *buf, const BesideStore *s, uint64_t fn)
{
    CaveEmitter e = {buf, 0};
    ce_b(&e, 0x9c);
    ce_bytes(&e, s->check, s->check_n);
    ce_bytes(&e, je_rel32, sizeof(je_rel32));
    const size_t skip_at = e.len - 4;
    ce_bytes(&e, beside_push_regs, sizeof(beside_push_regs));
    ce_xmm(&e, 0x11);
    ce_bytes(&e, s->addr, s->addr_n);
    ce_bytes(&e, beside_call8_head, sizeof(beside_call8_head));
    ce_u64(&e, fn);
    ce_bytes(&e, beside_call8_keep, sizeof(beside_call8_keep));
    ce_xmm(&e, 0x10);
    ce_bytes(&e, beside_reload_eax, sizeof(beside_reload_eax));
    ce_bytes(&e, beside_pop_regs, sizeof(beside_pop_regs));
    ce_bytes(&e, beside_test_pop, sizeof(beside_test_pop));
    ce_b(&e, (uint8_t)s->store_n);
    ce_bytes(&e, s->store, s->store_n);
    ce_bytes(&e, popfq_ret, sizeof(popfq_ret));
    const uint32_t skip = (uint32_t)(e.len - (skip_at + 4));
    memcpy(e.p + skip_at, &skip, 4);
    ce_bytes(&e, popfq_ret, sizeof(popfq_ret));
    return e.len;
}

/* Puts a check-before-write cave over the store at `site` (a call, then `nops` nops): the
 * ORBIS_STORE_BESIDE_GPU variant built from `beside` when that is set, else `plain`. Prints the
 * result; returns the cave, or NULL. */
static unsigned char *install_reset_cave(Module *main, const char *name, unsigned char *site,
                                         size_t nops, const unsigned char *plain, size_t plain_n,
                                         const BesideStore *beside)
{
    uint8_t code[512];
    const int on = store_beside_gpu_mode();
    const size_t n =
        on ? emit_beside_store_cave(code, beside, (uint64_t)(uintptr_t)guest_store_beside_gpu)
           : plain_n;
    unsigned char *tramp = cave_alloc(n, name);
    if (!tramp)
        return NULL;
    memcpy(tramp, on ? code : plain, n);
    write_call(site, tramp, nops);
    printf("Patch '%s' applied at eboot.bin+0x%llx via cave +0x%llx%s\n", name,
           (unsigned long long)(site - main->base), (unsigned long long)(tramp - main->base),
           on ? " (store beside GPU enabled)" : "");
    return tramp;
}

/* The object header reset (eboot+0x98475f in 1.00; the store at +7, between the compare and its
 * jb). */
static const unsigned char header_reset_sig[14] = {
    0x49, 0x8b, 0x06,                         /* mov rax, [r14] */
    0x48, 0x3b, 0x4d, 0xc0,                   /* cmp rcx, [rbp-0x40] */
    0x48, 0xc7, 0x00, 0x00, 0x00, 0x00, 0x00, /* mov qword [rax], 0 */
};
/* Its plain cave: the store only when [rax] is not 0, with the flags kept (pushfq / popfq). */
static const unsigned char header_reset_cave[18] = {
    0x9c,                                     /* pushfq */
    0x48, 0x83, 0x38, 0x00,                   /* cmp qword [rax], 0 */
    0x74, 0x09,                               /* je skip */
    0x48, 0xc7, 0x00, 0x00, 0x00, 0x00, 0x00, /* mov qword [rax], 0 */
    0x9d,                                     /* popfq */
    0xc3,                                     /* ret */
    0x9d,                                     /* skip: popfq */
    0xc3                                      /* ret */
};
static const uint8_t header_check[] = {0x48, 0x83, 0x38, 0x00};                   /* cmp qword [rax], 0 */
static const uint8_t header_addr[] = {0x48, 0x89, 0xc7};                          /* mov rdi, rax */
static const uint8_t header_store[] = {0x48, 0xc7, 0x00, 0x00, 0x00, 0x00, 0x00}; /* mov qword [rax], 0 */
static const BesideStore header_beside = {header_check, header_addr, header_store,
                                          sizeof(header_check), sizeof(header_addr),
                                          sizeof(header_store)};
/* The header reset's beside-GPU cave, shared with the label reset (the same store); NULL unless
 * ORBIS_STORE_BESIDE_GPU is set. */
static unsigned char *header_beside_cave = NULL;

/* TLOU Phase 3: Object header reset check-before-write filter (0x984766).
 * `mov qword [rax], 0` sits between `cmp rcx, [rbp-0x40]` and `jb`: the cave keeps the flags
 * with pushfq/popfq (the function has a frame, so the push is below its locals). */
static void tlou_patch_header_reset_filter(Module *main)
{
    static const char *name = "TLOU Phase 3: Header reset filter (0x984766)";
    if (patch_env_off("ORBIS_PATCH_HEADER_RESET_FILTER", name))
        return;
    unsigned char *site = exec_find_unique(main, header_reset_sig, sizeof(header_reset_sig), name);
    if (!site)
        return;
    unsigned char *tramp = install_reset_cave(main, name, site + 7, 2, header_reset_cave,
                                              sizeof(header_reset_cave), &header_beside);
    if (tramp && store_beside_gpu_mode())
        header_beside_cave = tramp;
}

/* The label reset (eboot+0x983402 in 1.00; the store at +5). */
static const unsigned char label_reset_sig[12] = {
    0x4b, 0x8b, 0x44, 0x2e, 0x28,            /* mov rax, [r14+r13+0x28] */
    0x48, 0xc7, 0x00, 0x00, 0x00, 0x00, 0x00 /* mov qword ptr [rax], 0 */
};

/* TLOU Phase 3: Label reset beside GPU (0x983407).
 * Reuses the header reset beside-cave (same `mov qword ptr [rax], 0` instruction). */
static void tlou_patch_label_reset_beside(Module *main)
{
    static const char *name = "TLOU Phase 3: Label reset beside GPU (0x983407)";
    if (store_beside_gpu_mode() < 1) {
        printf("Patch '%s': off (ORBIS_STORE_BESIDE_GPU=1 to enable)\n", name);
        return;
    }
    if (!header_beside_cave) {
        printf("Patch '%s': off (requires header reset filter cave)\n", name);
        return;
    }
    unsigned char *site = exec_find_unique(main, label_reset_sig, sizeof(label_reset_sig), name);
    if (!site)
        return;
    write_call(site + 5, header_beside_cave, 2);
    printf("Patch '%s' applied at eboot.bin+0x%llx via cave +0x%llx\n", name,
           (unsigned long long)(site + 5 - main->base),
           (unsigned long long)(header_beside_cave - main->base));
}

/* The matrix/transform reset after a call to 0xa903c0 (eboot+0xf74f1d in 1.00; the store at +12). */
static const unsigned char matrix_reset_sig[23] = {
    0x49, 0x8b, 0xbd, 0xc8, 0x0d, 0x00, 0x00, /* mov rdi, [r13+0xdc8] */
    0xe8, 0x97, 0xb4, 0xb1, 0xff,             /* call 0xa903c0 */
    0x49, 0xc7, 0x85, 0xc8, 0x0d, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, /* mov qword [r13+0xdc8], 0 */
};
/* Its plain cave: the store only when the qword is not 0. */
static const unsigned char matrix_reset_cave[23] = {
    0x49, 0x83, 0xbd, 0xc8, 0x0d, 0x00, 0x00, 0x00, /* cmp qword [r13+0xdc8], 0 */
    0x74, 0x0c,                                     /* je skip */
    0x49, 0xc7, 0x85, 0xc8, 0x0d, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, /* mov qword [r13+0xdc8], 0 */
    0xc3,             /* ret */
    0xc3              /* skip: ret */
};
static const uint8_t matrix_check[] = {0x49, 0x83, 0xbd, 0xc8, 0x0d, 0x00, 0x00, 0x00};
static const uint8_t matrix_addr[] = {0x49, 0x8d, 0xbd, 0xc8, 0x0d, 0x00, 0x00}; /* lea rdi, [r13+0xdc8] */
static const uint8_t matrix_store[] = {0x49, 0xc7, 0x85, 0xc8, 0x0d, 0x00,
                                       0x00, 0x00, 0x00, 0x00, 0x00};
static const BesideStore matrix_beside = {matrix_check, matrix_addr, matrix_store,
                                          sizeof(matrix_check), sizeof(matrix_addr),
                                          sizeof(matrix_store)};

/* TLOU Phase 3: Matrix/transform reset check-before-write filter (0xf74f29).
 * `mov qword [r13+0xdc8], 0` after a call to 0xa903c0 (part of the signature). The flags are
 * not read after the site. */
static void tlou_patch_matrix_reset_filter(Module *main)
{
    static const char *name = "TLOU Phase 3: Matrix reset filter (0xf74f29)";
    if (patch_env_off("ORBIS_PATCH_MATRIX_RESET_FILTER", name))
        return;
    unsigned char *site = exec_find_unique(main, matrix_reset_sig, sizeof(matrix_reset_sig), name);
    if (!site)
        return;
    install_reset_cave(main, name, site + 12, 6, matrix_reset_cave, sizeof(matrix_reset_cave),
                       &matrix_beside);
}

/* mov rcx, [rsp+0x140]: the saved rcx (the object) back after a host call. */
static const uint8_t reload_rcx[] = {0x48, 0x8b, 0x8c, 0x24, 0x40, 0x01, 0x00, 0x00};
/* xor esi, esi; mov edx, 4; movabs r11, <the function's address follows> */
static const uint8_t beside_call4_head[] = {0x31, 0xf6, 0xba, 0x04, 0x00, 0x00, 0x00, 0x49, 0xbb};
/* call r11; test eax, eax */
static const uint8_t beside_call4_tail[] = {0x41, 0xff, 0xd3, 0x85, 0xc0};

/* One guarded dword store of the matrix flag cave, with rcx = the object: `cmp dword [rcx+disp], 0;
 * je skip; lea rdi, [rcx+disp]; call fn (esi 0, edx 4); jnz skip; mov rcx, [rsp+0x140];
 * mov dword [rcx+disp], 0; skip:` (disp8 forms below 128, else disp32). */
static void ce_store(CaveEmitter *e, uint32_t disp, uint64_t fn)
{
    if (disp < 128) {
        const uint8_t cmp_b[] = {0x83, 0x79, (uint8_t)disp, 0x00};
        ce_bytes(e, cmp_b, 4);
    } else {
        const uint8_t cmp_b[] = {0x81, 0xb9};
        ce_bytes(e, cmp_b, 2);
        ce_u32(e, disp);
        ce_u32(e, 0);
    }
    ce_b(e, 0x74);
    const size_t je_patch = e->len++;
    if (disp < 128) {
        const uint8_t lea_b[] = {0x48, 0x8d, 0x79, (uint8_t)disp};
        ce_bytes(e, lea_b, 4);
    } else {
        const uint8_t lea_b[] = {0x48, 0x8d, 0xb9};
        ce_bytes(e, lea_b, 3);
        ce_u32(e, disp);
    }
    ce_bytes(e, beside_call4_head, sizeof(beside_call4_head));
    ce_u64(e, fn);
    ce_bytes(e, beside_call4_tail, sizeof(beside_call4_tail));
    ce_b(e, 0x75);
    const size_t jnz_patch = e->len++;
    ce_bytes(e, reload_rcx, sizeof(reload_rcx));
    if (disp < 128) {
        const uint8_t mov_d[] = {0xc7, 0x41, (uint8_t)disp, 0x00, 0x00, 0x00, 0x00};
        ce_bytes(e, mov_d, sizeof(mov_d));
    } else {
        const uint8_t mov_d[] = {0xc7, 0x81};
        ce_bytes(e, mov_d, 2);
        ce_u32(e, disp);
        ce_u32(e, 0);
    }
    e->p[je_patch] = (uint8_t)(e->len - (je_patch + 1));
    e->p[jnz_patch] = (uint8_t)(e->len - (jnz_patch + 1));
}

/* The matrix flag cave's head: pushfq; nothing to do (fast_ret) when both flags are 0 already. */
static const uint8_t matrix_flags_head[] = {
    0x9c,                                                       /* pushfq */
    0x83, 0x79, 0x10, 0x00,                                     /* cmp dword [rcx+0x10], 0 */
    0x75, 0x10,                                                 /* jne work */
    0x81, 0xb9, 0x20, 0x0d, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, /* cmp dword [rcx+0xd20], 0 */
    0x0f, 0x84, 0,    0,    0,    0,                            /* je fast_ret */
};

/* The matrix flag cave: matrix_flags_head; work: save the registers (beside_push_regs, xmm0-15);
 * the two guarded stores (ce_store, rcx reloaded between them); restore; pop rax; popfq; ret;
 * fast_ret: popfq; ret. Returns the cave's length. */
static size_t emit_matrix_flags_beside_cave(uint8_t *buf, uint64_t fn)
{
    CaveEmitter e = {buf, 0};
    ce_bytes(&e, matrix_flags_head, sizeof(matrix_flags_head));
    const size_t je_fast_patch = e.len - 4;
    ce_bytes(&e, beside_push_regs, sizeof(beside_push_regs));
    ce_xmm(&e, 0x11);
    ce_store(&e, 0x10, fn);
    ce_bytes(&e, reload_rcx, sizeof(reload_rcx));
    ce_store(&e, 0xd20, fn);
    ce_xmm(&e, 0x10);
    ce_bytes(&e, beside_pop_regs, sizeof(beside_pop_regs));
    ce_b(&e, 0x58);
    ce_bytes(&e, popfq_ret, sizeof(popfq_ret));
    const uint32_t fast_ret_rel = (uint32_t)(e.len - (je_fast_patch + 4));
    memcpy(e.p + je_fast_patch, &fast_ret_rel, 4);
    ce_bytes(&e, popfq_ret, sizeof(popfq_ret));
    return e.len;
}

/* The two matrix flag resets (the stores at +8). */
static const unsigned char matrix_flags_sig[25] = {
    0x48, 0x8b, 0x0b,                         /* mov rcx, [rbx] */
    0x4c, 0x89, 0x7c, 0x24, 0x60,             /* mov [rsp+0x60], r15 */
    0xc7, 0x41, 0x10, 0x00, 0x00, 0x00, 0x00, /* mov dword [rcx+0x10], 0 */
    0xc7, 0x81, 0x20, 0x0d, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, /* mov dword [rcx+0xd20], 0 */
};

/* TLOU Phase 3: Matrix flag resets beside GPU (0xf75a61).
 * Replaces `mov dword [rcx+0x10], 0` and `mov dword [rcx+0xd20], 0` with a call to a cave
 * (emit_matrix_flags_beside_cave). */
static void tlou_patch_matrix_flags_beside(Module *main)
{
    static const char *name = "TLOU Phase 3: Matrix flag resets beside GPU (0xf75a61)";
    if (store_beside_gpu_mode() < 1) {
        printf("Patch '%s': off (ORBIS_STORE_BESIDE_GPU=1 to enable)\n", name);
        return;
    }
    unsigned char *site = exec_find_unique(main, matrix_flags_sig, sizeof(matrix_flags_sig), name);
    if (!site)
        return;
    unsigned char code[512];
    const size_t cave_len =
        emit_matrix_flags_beside_cave(code, (uint64_t)(uintptr_t)guest_store_beside_gpu);
    unsigned char *tramp = cave_alloc(cave_len, name);
    if (!tramp)
        return;
    memcpy(tramp, code, cave_len);
    write_call(site + 8, tramp, 12);
    printf("Patch '%s' applied at eboot.bin+0x%llx via cave +0x%llx\n", name,
           (unsigned long long)(site + 8 - main->base), (unsigned long long)(tramp - main->base));
}

/* The two character transform allocations: `mov edx, 0x10; call <tagged new>` at +16 (eboot
 * +0x99737d in 1.00) and at +10 (+0x9974e6). */
static const unsigned char char_matrix_sig1[26] = {
    0x0f, 0x44, 0xd1,             /* cmove edx, ecx */
    0x89, 0x55, 0xd8,             /* mov [rbp-0x28], edx */
    0x48, 0x8d, 0x45, 0xd8,       /* lea rax, [rbp-0x28] */
    0x48, 0x89, 0xf7,             /* mov rdi, rsi */
    0x48, 0x89, 0xc6,             /* mov rsi, rax */
    0xba, 0x10, 0x00, 0x00, 0x00, /* mov edx, 0x10 */
    0xe8, 0x49, 0xe7, 0x10, 0x00, /* call <tagged new> */
};
static const unsigned char char_matrix_sig2[20] = {
    0x0f, 0x44, 0xd1,             /* cmove edx, ecx */
    0x89, 0x55, 0xf0,             /* mov [rbp-0x10], edx */
    0x48, 0x8d, 0x75, 0xf0,       /* lea rsi, [rbp-0x10] */
    0xba, 0x10, 0x00, 0x00, 0x00, /* mov edx, 0x10 */
    0xe8, 0xe0, 0xe5, 0x10, 0x00, /* call <tagged new> */
};

/* TLOU Phase 3: Character matrix & bounding box buffer page-isolation (0x99737d & 0x9974e6).
 * Character transform buffers from 0x997340 and 0x9974b0 were allocated with align 16 (tags
 * 0x33/0x44), several per page (faults at 0x9bf08c and libc.prx+0x3104e). Both `mov edx, 0x10;
 * call <tagged new>` become a call to a cave:
 *   add rdi, 0xfff; and rdi, -0x1000; mov edx, 0x1000; jmp <tagged new> */
static void tlou_patch_char_matrix_buffer_isolate(Module *main)
{
    static const char *name = "TLOU Phase 3: Character matrix buffer isolate (0x99737d, 0x9974e6)";
    if (patch_env_off("ORBIS_PATCH_CHAR_MATRIX_ISOLATE", name))
        return;
    unsigned char *p1 = exec_find_unique(main, char_matrix_sig1, sizeof(char_matrix_sig1), name);
    unsigned char *p2 = exec_find_unique(main, char_matrix_sig2, sizeof(char_matrix_sig2), name);
    if (!p1 || !p2)
        return;
    unsigned char *s1 = p1 + 16, *s2 = p2 + 10;
    unsigned char *target = rel32_target(s1 + 5);
    if (rel32_target(s2 + 5) != target) {
        printf("Patch '%s': the two calls reach different functions, not applied\n", name);
        return;
    }
    unsigned char *tramp = build_alloc_cave(name, 1, target, ring_discard_enabled());
    if (!tramp)
        return;
    write_call(s1, tramp, 5);
    write_call(s2, tramp, 5);
    printf("Patch '%s' applied at eboot.bin+0x%llx and +0x%llx via cave +0x%llx\n", name,
           (unsigned long long)(s1 - main->base), (unsigned long long)(s2 - main->base),
           (unsigned long long)(tramp - main->base));
}

/* The descriptor allocation in 0x997340 (the call at +16). */
static const unsigned char desc_alloc_sig[21] = {
    0xc7, 0x45, 0xd0, 0x44, 0x00, 0x00, 0x00, /* mov dword ptr [rbp-0x30], 0x44 */
    0x48, 0x8d, 0x75, 0xd0,                   /* lea rsi, [rbp-0x30] */
    0xbf, 0x30, 0x00, 0x00, 0x00,             /* mov edi, 0x30 */
    0xe8, 0xe4, 0xe5, 0x10, 0x00              /* call 0xaa59a0 */
};
/* Its cave: the allocation, then ring_discard(new block, 4 KiB) when it starts a page. The
 * allocator (rel32) goes in at DESC_CALL_AT, ring_discard at DESC_FN_AT. */
static const unsigned char desc_discard_template[55] = {
    0x48, 0x83, 0xec, 0x08,                      /* 0x00: sub rsp, 8 */
    0xe8, 0x00, 0x00, 0x00, 0x00,                /* 0x04: call target */
    0x48, 0x85, 0xc0,                            /* 0x09: test rax, rax */
    0x74, 0x24,                                  /* 0x0c: jz done (+36 -> 0x32) */
    0x66, 0xa9, 0xff, 0x0f,                      /* 0x0e: test ax, 0xfff */
    0x75, 0x1e,                                  /* 0x12: jnz done (+30 -> 0x32) */
    0x50,                                        /* 0x14: push rax */
    0x48, 0x83, 0xec, 0x08,                      /* 0x15: sub rsp, 8 */
    0x48, 0x89, 0xc7,                            /* 0x19: mov rdi, rax */
    0xbe, 0x00, 0x10, 0x00, 0x00,                /* 0x1c: mov esi, 0x1000 */
    0x48, 0xb8, 0,    0,    0,    0, 0, 0, 0, 0, /* 0x21: movabs rax, ring_discard */
    0xff, 0xd0,                                  /* 0x2b: call rax */
    0x48, 0x83, 0xc4, 0x08,                      /* 0x2d: add rsp, 8 */
    0x58,                                        /* 0x31: pop rax */
    0x48, 0x83, 0xc4, 0x08,                      /* 0x32: done: add rsp, 8 */
    0xc3                                         /* 0x36: ret */
};
enum {
    DESC_CALL_AT = 5,
    DESC_FN_AT = 0x23
};

/* TLOU Phase 3: Descriptor page-start discard (0x9973bf).
 * 0x997340 allocates 0x30-byte descriptors (tag 0x44) with 0xaa59a0; the first descriptor on
 * a fresh ring page is page-aligned ((rax & 0xfff) == 0). Because the ring page was previously
 * GPU-written, the store at 0x9973bf (byte ptr [rbx+0x1f], 0x7f) faults into a readback.
 * Discarding GPU tracking for the whole 4 KiB page on page-start allocations eliminates
 * the descriptor fault with ~80 calls per 5 s instead of per-allocation churn. Off by default;
 * ORBIS_PATCH_DESC_PAGE_DISCARD=1 applies it. */
static void tlou_patch_desc_page_discard(Module *main)
{
    static const char *name = "TLOU Phase 3: Descriptor page-start discard (0x9973bf)";
    const char *v = getenv("ORBIS_PATCH_DESC_PAGE_DISCARD");
    if (!(v && v[0] == '1')) {
        printf("Patch '%s': off (ORBIS_PATCH_DESC_PAGE_DISCARD=1 applies it)\n", name);
        return;
    }
    unsigned char *site = exec_find_unique(main, desc_alloc_sig, sizeof(desc_alloc_sig), name);
    if (!site)
        return;
    unsigned char *target = rel32_target(site + 16);
    unsigned char *cave = cave_alloc(sizeof(desc_discard_template), name);
    if (!cave)
        return;
    unsigned char code[sizeof(desc_discard_template)];
    memcpy(code, desc_discard_template, sizeof(code));
    set_rel32(code, DESC_CALL_AT, cave, target);
    set_abs64(code, DESC_FN_AT, (uint64_t)(uintptr_t)ring_discard);
    memcpy(cave, code, sizeof(code));
    write_call(site + 16, cave, 0);
    printf("Patch '%s' applied at eboot.bin+0x%llx via cave +0x%llx\n", name,
           (unsigned long long)(site + 16 - main->base), (unsigned long long)(cave - main->base));
}

/* ---- GPU ring blocks dropped when the ring recycles them (ORBIS_PATCH_RING_RECYCLE_DISCARD) ----
 * TLOU Phase 1 (2026-11-06). The per-frame rings (TaggedHeapAllocator, allocator-tagged-heap.cpp:
 * "Game To Gpu Ring" tag 0x31, 4 frames; "Render To Gpu Ring" 0x32, 2 frames; also 0x33/0x34) take
 * 1 MiB blocks from one TaggedHeap (0x15d7c00: +0x20 base, +0x28 block size, +0x40 512-byte bitmap
 * of blocks in use). TaggedHeapAllocator::NewFrame (0xa9fb80) frees the oldest frame slot's blocks
 * with TaggedHeap::FreeTag at 0xa9fbc4 (main thread, once per frame per ring); the worker threads
 * then take them again for the new frame. Those blocks still carried the GPU state of 2-4 frames
 * ago, so the first CPU store to each page of a reused block paid a readback of dead data (~5.5 ms;
 * the descriptors at 0x9973bf, then 0x9ad043 when that one was patched: whoever stores first pays).
 * The game reuses the slot only after its frame fence, and never reads that GPU data back,
 * so the cave drops it in bulk: it snapshots the block bitmap, runs FreeTag,
 * and discards the GPU state (no readback) of the blocks FreeTag released (bits 1 -> 0). A block
 * freed and taken again in between is simply left alone.
 * Not the per-allocation ring discard of 2026-10-26 (ORBIS_PATCH_RING_DISCARD, ~260,000 calls per
 * 5 s): one call per frame per ring; pages are discarded lazily on their first CPU store
 * (ring_recycle_read_mode).
 * Optional extra FreeTag call sites (ring_extra_sites) may run on other threads than NewFrame,
 * so the bitmap snapshot is held under a lock from pre to post.
 * Per-ring discard: NewFrame recycles three rings. Tag 0x31 "Game To Gpu Ring" (4 slots, main
 * thread BeginFrame 0x82097c) frees a slot from ~3 frames ago. Tags 0x32 "Render To Gpu Ring"
 * and 0x33 "Render Resource Ring" (2 slots, render job 0xd6cd / 0xd6f0) free frame N-2's slot
 * with zero slack on PS4 (only waiting for frame N-2's end label, WaitOnContextDone 0xe062).
 * When EOP labels are signalled at record time ahead of host GPU execution, discarding 2-slot
 * rings can drop data the GPU has not yet consumed.
 * ORBIS_RING_DISCARD_RINGS=deep: discard only rings seen with 4+ slots (frame index reaching 3);
 * other rings' freed blocks get their recycle mark cleared instead. "all" = before. Rings are told
 * apart by the FreeTag tag's subtag (tag >> 32) and their depth by the slot index (tag & 0xffffffff),
 * so no subtag numbers are hard-coded. */

/* 1 lazy (mark; discard on the first CPU store), 2 eager, 0 trace only (ring_recycle_read_mode). */
static int ring_recycle_mode;
/* Between pre and post (under ring_recycle_lock): the heap's block bitmap before FreeTag, and the
 * FreeTag argument. */
static uint64_t ring_recycle_before[64];
static uint64_t ring_recycle_tag;
static SRWLOCK ring_recycle_lock = SRWLOCK_INIT;
static volatile LONG64 ring_recycle_calls, ring_recycle_blocks, ring_recycle_pages, ring_recycle_ns;
static volatile LONG64 ring_recycle_last_print;
static int ring_recycle_stats = -1;
static int ring_recycle_deep_only = -1;
#define RING_SUBTAGS 16
/* The rings seen, by FreeTag subtag: the highest slot index (the depth - 1) and 5 s counters (reset
 * by the stats line). `used` is set once, under ring_recycle_lock. */
static struct {
    volatile LONG used;
    uint32_t subtag, max_index;
    volatile LONG64 recycles, blocks;
} ring_subtags[RING_SUBTAGS];

/* Before FreeTag (from the cave): takes ring_recycle_lock and snapshots the heap's block bitmap and
 * the tag. */
static ORBIS_ABI void ring_recycle_pre(uint64_t heap, uint64_t tag)
{
    AcquireSRWLockExclusive(&ring_recycle_lock);
    ring_recycle_tag = tag;
    memcpy(ring_recycle_before, (const void *)(uintptr_t)(heap + 0x40),
           sizeof(ring_recycle_before));
}

/* ORBIS_RING_DISCARD_RINGS: 1 for "deep" (only rings with 4+ slots are discarded), 0 for all;
 * read and printed once. */
static int ring_recycle_deep(void)
{
    if (ring_recycle_deep_only < 0) {
        const char *e = getenv("ORBIS_RING_DISCARD_RINGS");
        ring_recycle_deep_only = e && strcmp(e, "deep") == 0;
        printf("Ring recycle discard: %s (ORBIS_RING_DISCARD_RINGS=all|deep)\n",
               ring_recycle_deep_only ? "4+ slot rings only, 2-slot rings unmarked" : "all rings");
        fflush(stdout);
    }
    return ring_recycle_deep_only;
}

/* The ring_subtags entry of `subtag` (a new subtag claims a free one; called under the lock), its
 * depth and recycle count updated for this FreeTag; -1 when every entry is taken. */
static int ring_subtag_note(uint32_t subtag, uint32_t slot_index)
{
    int entry = -1;
    for (int i = 0; i < RING_SUBTAGS; ++i) {
        if (ring_subtags[i].used && ring_subtags[i].subtag == subtag) {
            entry = i;
            break;
        }
        if (!ring_subtags[i].used) {
            entry = i;
            ring_subtags[i].subtag = subtag;
            ring_subtags[i].max_index = 0;
            ring_subtags[i].used = 1;
            break;
        }
    }
    if (entry >= 0) {
        if (slot_index > ring_subtags[entry].max_index)
            ring_subtags[entry].max_index = slot_index;
        InterlockedIncrement64(&ring_subtags[entry].recycles);
    }
    return entry;
}

/* One run of consecutive freed blocks [start, start + size): traced (ORBIS_GUEST_WRITE_TRACE) and
 * noted (ORBIS_RECYCLE_DROP_READBACK), then, by mode: left alone (0), unmarked (a ring that is not
 * discarded), discarded at once (2) or marked recycled (1). Returns the GPU pages discarded. */
static LONG64 ring_recycle_run(uint64_t start, uint64_t size, int discard)
{
    orbisgpu_trace_ring_recycle(start, size, ring_recycle_tag);
    orbisgpu_note_guest_recycle(start, size);
    if (ring_recycle_mode == 0)
        return 0;
    if (!discard)
        orbisgpu_unmark_recycled(start, size);
    else if (ring_recycle_mode == 2)
        return (LONG64)orbisgpu_discard_gpu_pages(start, size);
    else
        orbisgpu_mark_recycled(start, size);
    return 0;
}

/* The blocks FreeTag released (set in the snapshot, clear in `now`), handled a run of consecutive
 * blocks at a time and counted for ring `entry`. Returns the blocks discarded; adds the GPU pages
 * discarded to *pages. */
static LONG64 ring_recycle_freed(uint64_t base, uint64_t block, const uint64_t *now, int entry,
                                 int discard, LONG64 *pages)
{
    LONG64 blocks = 0;
    for (int q = 0; q < 64; ++q) {
        uint64_t freed = ring_recycle_before[q] & ~now[q];
        while (freed) {
            const int first = __builtin_ctzll(freed);
            int last = first;
            while (last + 1 < 64 && (freed >> (last + 1) & 1))
                ++last;
            const uint64_t run = (uint64_t)(last - first + 1);
            const uint64_t start = base + ((uint64_t)q * 64 + (uint64_t)first) * block;
            *pages += ring_recycle_run(start, run * block, discard);
            if (entry >= 0)
                InterlockedAdd64(&ring_subtags[entry].blocks, (LONG64)run);
            blocks += (LONG64)(discard && ring_recycle_mode != 0) * (LONG64)run;
            freed &= (last == 63) ? 0 : ~0ull << (last + 1);
        }
    }
    return blocks;
}

/* ORBIS_FRAME_STATS=1: every 5 s one thread prints the recycles, blocks and GPU pages discarded,
 * the time spent, and each ring's depth and counts since the last line. */
static void ring_recycle_print_stats(void)
{
    if (ring_recycle_stats < 0) {
        const char *e = getenv("ORBIS_FRAME_STATS");
        ring_recycle_stats = e && e[0] == '1';
    }
    if (!ring_recycle_stats)
        return;
    const LONG64 tick = (LONG64)GetTickCount64(), last_print = ring_recycle_last_print;
    if (tick - last_print < 5000 ||
        InterlockedCompareExchange64(&ring_recycle_last_print, tick, last_print) != last_print)
        return;
    const LONG64 calls = InterlockedExchange64(&ring_recycle_calls, 0);
    const LONG64 nb = InterlockedExchange64(&ring_recycle_blocks, 0);
    const LONG64 np = InterlockedExchange64(&ring_recycle_pages, 0);
    const LONG64 ns = InterlockedExchange64(&ring_recycle_ns, 0);
    char rings[512];
    int at = 0;
    for (int i = 0; i < RING_SUBTAGS && at < (int)sizeof(rings) - 64; ++i) {
        if (!ring_subtags[i].used)
            continue;
        at += snprintf(rings + at, sizeof(rings) - (size_t)at,
                       " subtag 0x%x: %u slots, %lld recycles, %lld blocks%s;",
                       ring_subtags[i].subtag, ring_subtags[i].max_index + 1,
                       (long long)InterlockedExchange64(&ring_subtags[i].recycles, 0),
                       (long long)InterlockedExchange64(&ring_subtags[i].blocks, 0),
                       (!ring_recycle_deep_only || ring_subtags[i].max_index >= 3) ? " (discarded)"
                                                                                   : " (kept)");
    }
    rings[at] = 0;
    printf("Ring recycle discard (5 s): %lld recycles, %lld blocks of 1 MiB discarded, %lld GPU "
           "pages discarded, %.2f ms total (%.3f ms per recycle);%s\n",
           (long long)calls, (long long)nb, (long long)np, ns * 1e-6,
           calls ? ns * 1e-6 / (double)calls : 0.0, rings);
    fflush(stdout);
}

/* After FreeTag (from the cave): the released blocks' GPU state is dropped (a ring not yet seen
 * with 4 slots is only unmarked under ORBIS_RING_DISCARD_RINGS=deep, so its first frames are kept);
 * then the lock taken by ring_recycle_pre is released. Only a heap of 1 MiB blocks is handled. */
static ORBIS_ABI void ring_recycle_post(uint64_t heap)
{
    LARGE_INTEGER t0, t1, freq;
    QueryPerformanceCounter(&t0);
    const uint64_t base = *(const uint64_t *)(uintptr_t)(heap + 0x20);
    const uint64_t block = *(const uint64_t *)(uintptr_t)(heap + 0x28);
    const uint64_t *now = (const uint64_t *)(uintptr_t)(heap + 0x40);
    LONG64 blocks = 0, pages = 0;
    const int deep_only = ring_recycle_deep();
    const int entry =
        ring_subtag_note((uint32_t)(ring_recycle_tag >> 32), (uint32_t)ring_recycle_tag);
    const int discard = !deep_only || (entry >= 0 && ring_subtags[entry].max_index >= 3);
    if (base && block == 0x100000)
        blocks = ring_recycle_freed(base, block, now, entry, discard, &pages);
    ReleaseSRWLockExclusive(&ring_recycle_lock);
    QueryPerformanceCounter(&t1);
    QueryPerformanceFrequency(&freq);
    InterlockedIncrement64(&ring_recycle_calls);
    InterlockedAdd64(&ring_recycle_blocks, blocks);
    InterlockedAdd64(&ring_recycle_pages, pages);
    InterlockedAdd64(&ring_recycle_ns,
                     (LONG64)((t1.QuadPart - t0.QuadPart) * 1000000000LL / freq.QuadPart));
    ring_recycle_print_stats();
}

/* NewFrame's FreeTag call (eboot+0xa9fbbd in 1.00; the call at +7). */
static const unsigned char ring_free_tag_sig[12] = {
    0x48, 0xc1, 0xe6, 0x20,      /* shl rsi, 0x20 */
    0x48, 0x09, 0xd6,            /* or rsi, rdx */
    0xe8, 0xd7, 0xde, 0xfe, 0xff /* call 0xa8daa0 TaggedHeap::FreeTag */
};
/* Cave replacing `call TaggedHeap::FreeTag` (rdi = heap, rsi = tag), entered by call (rsp = 8 mod
 * 16): pre(heap, tag); rax = FreeTag(heap, tag); post(heap); FreeTag's rax returned. pre goes in at
 * RING_PRE_AT, post at RING_POST_AT, FreeTag (rel32) at RING_FREETAG_AT. */
static const unsigned char ring_recycle_cave_template[65] = {
    0x57,                                        /* 0x00 push rdi */
    0x56,                                        /* 0x01 push rsi */
    0x48, 0x83, 0xec, 0x08,                      /* 0x02 sub rsp, 8 */
    0x48, 0xb8, 0,    0,    0,    0, 0, 0, 0, 0, /* 0x06 movabs rax, pre */
    0xff, 0xd0,                                  /* 0x10 call rax */
    0x48, 0x8b, 0x7c, 0x24, 0x10,                /* 0x12 mov rdi, [rsp+0x10] */
    0x48, 0x8b, 0x74, 0x24, 0x08,                /* 0x17 mov rsi, [rsp+8] */
    0xe8, 0,    0,    0,    0,                   /* 0x1c call FreeTag */
    0x48, 0x89, 0x04, 0x24,                      /* 0x21 mov [rsp], rax */
    0x48, 0x8b, 0x7c, 0x24, 0x10,                /* 0x25 mov rdi, [rsp+0x10] */
    0x48, 0xb8, 0,    0,    0,    0, 0, 0, 0, 0, /* 0x2a movabs rax, post */
    0xff, 0xd0,                                  /* 0x34 call rax */
    0x48, 0x8b, 0x04, 0x24,                      /* 0x36 mov rax, [rsp] */
    0x48, 0x83, 0xc4, 0x08,                      /* 0x3a add rsp, 8 */
    0x5e,                                        /* 0x3e pop rsi */
    0x5f,                                        /* 0x3f pop rdi */
    0xc3                                         /* 0x40 ret */
};
enum {
    RING_PRE_AT = 0x08,
    RING_FREETAG_AT = 0x1d,
    RING_POST_AT = 0x2c
};

/* Additional FreeTag call sites for eboot+0x9973bf:
 * TaggedHeapAllocator::Reset 0xa9f9f5, TaggedHeap::FreeTagByName 0xa8da6d,
 * MemoryLinearizer::Deactivate 0xaa51aa, selected by the mask ORBIS_PATCH_RING_RECYCLE_EXTRA (bit
 * 1, 2, 4 in this order; default 0 = none).
 * Unlike NewFrame (frame rotation, slot retired 2-4 frames ago), these sites free memory without
 * guaranteeing the GPU has finished reading it, so they remain off by default. */
static const uint64_t ring_extra_sites[] = {0xa9f9f5, 0xa8da6d, 0xaa51aa};
static const char *const ring_extra_names[] = {"Reset", "FreeTagByName",
                                               "MemoryLinearizer::Deactivate"};

/* Points the extra FreeTag calls selected by ORBIS_PATCH_RING_RECYCLE_EXTRA (ring_extra_sites) at
 * `cave`. Each address may refer to the call or its return address, so both are checked; a site is
 * patched only if it is `call rel32` to this exact FreeTag, and never NewFrame's own `site` again. */
static void ring_recycle_extra_sites(Module *main, const char *name, unsigned char *site,
                                     unsigned char *free_tag, unsigned char *cave)
{
    unsigned extra_mask = 0;
    const char *v = getenv("ORBIS_PATCH_RING_RECYCLE_EXTRA");
    if (v && *v)
        extra_mask = (unsigned)strtoul(v, NULL, 0) & 7u;
    if (!extra_mask) {
        printf("Patch '%s': extra FreeTag sites off (ORBIS_PATCH_RING_RECYCLE_EXTRA=0)\n", name);
        return;
    }
    for (size_t i = 0; i < sizeof(ring_extra_sites) / sizeof(ring_extra_sites[0]); ++i) {
        if (!(extra_mask & (1u << i))) {
            printf("Patch '%s': extra site %s (eboot.bin+0x%llx) off "
                   "(ORBIS_PATCH_RING_RECYCLE_EXTRA=%u)\n",
                   name, ring_extra_names[i], (unsigned long long)ring_extra_sites[i], extra_mask);
            continue;
        }
        unsigned char *hit = NULL;
        for (int back = 0; back <= 5 && !hit; back += 5) {
            unsigned char *c = main->base + ring_extra_sites[i] - back;
            if (c == site)
                break;
            if (c[0] == 0xe8 && rel32_target(c) == free_tag)
                hit = c;
        }
        if (!hit) {
            printf("Patch '%s': extra site eboot.bin+0x%llx is not a call to FreeTag, skipped\n",
                   name, (unsigned long long)ring_extra_sites[i]);
            continue;
        }
        write_call(hit, cave, 0);
        printf("Patch '%s': extra FreeTag site eboot.bin+0x%llx -> cave +0x%llx\n", name,
               (unsigned long long)(hit - main->base), (unsigned long long)(cave - main->base));
    }
}

/* ORBIS_PATCH_RING_RECYCLE_DISCARD into ring_recycle_mode; 0 when the cave is not wanted at all
 * (line printed). Modes:
 *  - 1 / unset, lazy (2026-11-06 02:30): the freed blocks are only marked recycled
 *    (BufferCache::MarkRecycled, one tick per 1 MiB block); a write fault on a page the GPU has
 *    not written since is discarded alone, without a readback (TryDiscardRecycledPage).
 *  - 2, eager (02:22, run 022207): every freed block discarded at once. Write-fault readbacks
 *    ~450 -> 35-75 per 5 s, but DiscardGpuPages page by page cost ~2 s per 5 s on the main thread
 *    (~800,000 GPU pages) and the re-armed pages took ~160,000 write faults per second: 34-37 FPS.
 *  - 0, off. The cave still goes in, only recording the recycles, when ORBIS_GUEST_WRITE_TRACE=1
 *    (2026-11-07) or ORBIS_RECYCLE_DROP_READBACK (default on) needs them. */
static int ring_recycle_read_mode(const char *name)
{
    const char *v = getenv("ORBIS_PATCH_RING_RECYCLE_DISCARD");
    if (!(v && v[0] == '0')) {
        ring_recycle_mode = (v && v[0] == '2') ? 2 : 1;
        return 1;
    }
    if (!orbisgpu_gpu_write_trace_enabled() && !orbisgpu_recycle_drop_enabled()) {
        printf("Patch '%s': off (ORBIS_PATCH_RING_RECYCLE_DISCARD=0)\n", name);
        return 0;
    }
    printf("Patch '%s': discard off (ORBIS_PATCH_RING_RECYCLE_DISCARD=0); recycles only "
           "observed (ORBIS_RECYCLE_DROP_READBACK / ORBIS_GUEST_WRITE_TRACE)\n",
           name);
    ring_recycle_mode = 0;
    return 1;
}

/* TLOU Phase 1: GPU ring blocks discarded when recycled (see the section comment): NewFrame's
 * FreeTag call goes through ring_recycle_cave_template, then the extra sites if selected. */
static void tlou_patch_ring_recycle_discard(Module *main)
{
    static const char *name = "TLOU Phase 1: GPU ring blocks discarded when recycled (0xa9fbc4)";
    if (!ring_recycle_read_mode(name))
        return;
    unsigned char *p = exec_find_unique(main, ring_free_tag_sig, sizeof(ring_free_tag_sig), name);
    if (!p)
        return;
    unsigned char *site = p + 7;
    unsigned char *free_tag = rel32_target(site);
    unsigned char *cave = cave_alloc(sizeof(ring_recycle_cave_template), name);
    if (!cave)
        return;
    unsigned char code[sizeof(ring_recycle_cave_template)];
    memcpy(code, ring_recycle_cave_template, sizeof(code));
    set_abs64(code, RING_PRE_AT, (uint64_t)(uintptr_t)ring_recycle_pre);
    set_abs64(code, RING_POST_AT, (uint64_t)(uintptr_t)ring_recycle_post);
    set_rel32(code, RING_FREETAG_AT, cave, free_tag);
    memcpy(cave, code, sizeof(code));
    write_call(site, cave, 0);
    printf("Patch '%s' applied at eboot.bin+0x%llx via cave +0x%llx (FreeTag eboot.bin+0x%llx)\n",
           name, (unsigned long long)(site - main->base), (unsigned long long)(cave - main->base),
           (unsigned long long)(free_tag - main->base));
    ring_recycle_extra_sites(main, name, site, free_tag, cave);
}

/* ---- Pool for GPU-updated (kind 2) ndgi buffers (ORBIS_PATCH_GPUCOPY_ISOLATE=1) ----
 * Kind-2 buffers are rewritten by the GPU (copy kernel cb480ff9) on every update; at 64-byte
 * alignment in the game's heaps they share pages with CPU objects (the top stall group). A page
 * each ran a heap out (2026-10-26 13:37). Instead they are packed (64-byte steps) into one pool of
 * GPU-visible memory of their own, so they share pages only with each other: same memory as before,
 * no CPU object on those pages. The pool is mapped on first use (the GPU is up by then). Its free
 * lists and size table live in host memory: nothing is written into the pool by the pool itself.
 * The two release sites (0x997315, 0x98ec00: `call 0xaa5880` = free with the buffer's tag allocator)
 * hand pool addresses back here and everything else to the game. Allocations over 64 KiB, or with
 * the pool full, fall back to the game's heap as before. */
#define GPOOL_SIZE      (16ull << 20)
#define GPOOL_UNIT      64u
#define GPOOL_MAX_CLASS 1024u /* 64 KiB */
/* The pool's base and end (read by the release cave). */
static volatile uint64_t gpool_range[2];
static uint64_t gpool_next;
/* The size class of the block at each 64-byte unit. */
static uint16_t *gpool_class;
static uint64_t *gpool_free_list[GPOOL_MAX_CLASS + 1];
static uint32_t gpool_free_count[GPOOL_MAX_CLASS + 1], gpool_free_cap[GPOOL_MAX_CLASS + 1];
static SRWLOCK gpool_lock = SRWLOCK_INIT;
static int gpool_failed;
static volatile LONG64 gpool_allocs, gpool_frees, gpool_fallbacks;

/* Maps the pool (first use; gpool_lock held). Returns 0 when there is no pool yet because the GPU
 * layer is not up (the caller retries on its next allocation); otherwise 1: the pool is mapped, or,
 * when its size table cannot be allocated, given up for good (gpool_failed). */
static int gpool_map_locked(void)
{
    const uint64_t base = runtime_memory_map_gpu_pool(GPOOL_SIZE);
    gpool_class = base ? calloc(GPOOL_SIZE / GPOOL_UNIT, sizeof(uint16_t)) : NULL;
    if (!base)
        return 0;
    if (gpool_class) {
        gpool_next = base;
        gpool_range[1] = base + GPOOL_SIZE;
        gpool_range[0] = base;
        printf("GPU-updated buffer pool: %llu MiB at 0x%llx\n",
               (unsigned long long)(GPOOL_SIZE >> 20), (unsigned long long)base);
    } else {
        gpool_failed = 1;
        puts("GPU-updated buffer pool: could not map, buffers stay in the game's heaps");
    }
    fflush(stdout);
    return 1;
}

/* A block of size class `cls` (64-byte units) from its free list or the end of the carved part; 0
 * when the pool is full (gpool_lock held, the pool mapped). */
static uint64_t gpool_take_locked(uint32_t cls)
{
    uint64_t p = 0;
    if (gpool_free_count[cls])
        p = gpool_free_list[cls][--gpool_free_count[cls]];
    else if (gpool_next + (uint64_t)cls * GPOOL_UNIT <= gpool_range[1]) {
        p = gpool_next;
        gpool_next += (uint64_t)cls * GPOOL_UNIT;
    }
    if (p)
        gpool_class[(p - gpool_range[0]) / GPOOL_UNIT] = (uint16_t)cls;
    return p;
}

/* Every 5 s, one line (any thread): the pool's allocations, frees and fallbacks since the last
 * line, and `used` bytes carved. */
static void gpool_print_stats(uint64_t used)
{
    static volatile LONG64 last_print;
    const LONG64 now = (LONG64)GetTickCount64(), last = last_print;
    if (now - last < 5000 || InterlockedCompareExchange64(&last_print, now, last) != last)
        return;
    printf("GPU-updated buffer pool (5 s): %lld allocations, %lld frees, %lld left in the "
           "game's heaps; "
           "%llu KiB of %llu MiB carved\n",
           (long long)InterlockedExchange64(&gpool_allocs, 0),
           (long long)InterlockedExchange64(&gpool_frees, 0),
           (long long)InterlockedExchange64(&gpool_fallbacks, 0), (unsigned long long)(used >> 10),
           (unsigned long long)(GPOOL_SIZE >> 20));
    fflush(stdout);
}

/* Called from the UAV cave for a kind-2 buffer (rdi = size): pool memory, or 0 for the game's heap
 * (over 64 KiB, the pool full or not mapped). */
static ORBIS_ABI uint64_t gpool_alloc(uint64_t size)
{
    if (!size || size > (uint64_t)GPOOL_MAX_CLASS * GPOOL_UNIT)
        return 0;
    const uint32_t cls = (uint32_t)((size + GPOOL_UNIT - 1) / GPOOL_UNIT);
    uint64_t p = 0;
    AcquireSRWLockExclusive(&gpool_lock);
    if (!gpool_range[0] && !gpool_failed && !gpool_map_locked()) {
        ReleaseSRWLockExclusive(&gpool_lock);
        InterlockedIncrement64(&gpool_fallbacks);
        return 0;
    }
    if (gpool_range[0])
        p = gpool_take_locked(cls);
    const uint64_t used = gpool_range[0] ? gpool_next - gpool_range[0] : 0;
    ReleaseSRWLockExclusive(&gpool_lock);
    InterlockedIncrement64(p ? &gpool_allocs : &gpool_fallbacks);
    gpool_print_stats(used);
    return p;
}

/* Called from the release cave with a pool address: the block goes on its size class's free list
 * (grown by doubling; the block is dropped if that fails). */
static ORBIS_ABI void gpool_free(uint64_t p)
{
    AcquireSRWLockExclusive(&gpool_lock);
    const uint32_t cls = gpool_class[(p - gpool_range[0]) / GPOOL_UNIT];
    if (cls && cls <= GPOOL_MAX_CLASS) {
        if (gpool_free_count[cls] == gpool_free_cap[cls]) {
            const uint32_t cap = gpool_free_cap[cls] ? gpool_free_cap[cls] * 2 : 64;
            uint64_t *grown = realloc(gpool_free_list[cls], cap * sizeof(uint64_t));
            if (grown) {
                gpool_free_list[cls] = grown;
                gpool_free_cap[cls] = cap;
            }
        }
        if (gpool_free_count[cls] < gpool_free_cap[cls])
            gpool_free_list[cls][gpool_free_count[cls]++] = p;
    }
    ReleaseSRWLockExclusive(&gpool_lock);
    InterlockedIncrement64(&gpool_frees);
}

/* A release site: the game's free (`call 0xaa5880`, at GPOOL_RELEASE_CALL_AT) after the buffer's
 * tag is looked up; the mask's 0 bytes are the two calls' rel32. */
static const unsigned char gpool_release_sig[23] = {
    0x8b, 0x43, 0x20,       /* mov eax, [rbx+0x20] */
    0x89, 0x45, 0xe0,       /* mov [rbp-0x20], eax */
    0x48, 0x8d, 0x7d, 0xe0, /* lea rdi, [rbp-0x20] */
    0xe8, 0,    0,    0, 0, /* call 0xaa2a00 */
    0x4c, 0x89, 0xff,       /* mov rdi, r15 */
    0xe8, 0,    0,    0, 0, /* call 0xaa5880 */
};
static const unsigned char gpool_release_mask[23] = {
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00,
    0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00,
};
enum {
    GPOOL_RELEASE_CALL_AT = 18
};
/* The release cave (rdi = the memory): pool addresses go to gpool_free, everything else to the
 * game's free. &gpool_range goes in at GPOOL_RANGE_AT, gpool_free at GPOOL_FREE_AT, the game's free
 * (rel32) at GPOOL_GAME_FREE_AT. */
static const unsigned char gpool_release_template[47] = {
    0x48, 0xb8, 0,    0,    0, 0, 0, 0, 0, 0, /*  0: movabs rax, &gpool_range */
    0x48, 0x3b, 0x38,                         /* 10: cmp rdi, [rax]        base */
    0x72, 0x1b,                               /* 13: jb game */
    0x48, 0x3b, 0x78, 0x08,                   /* 15: cmp rdi, [rax+8]      end */
    0x73, 0x15,                               /* 19: jae game */
    0x48, 0x83, 0xec, 0x08,                   /* 21: sub rsp, 8 */
    0x48, 0xb8, 0,    0,    0, 0, 0, 0, 0, 0, /* 25: movabs rax, gpool_free */
    0xff, 0xd0,                               /* 35: call rax */
    0x48, 0x83, 0xc4, 0x08,                   /* 37: add rsp, 8 */
    0xc3,                                     /* 41: ret */
    0xe9, 0,    0,    0,    0,                /* 42: game: jmp <free> */
};
enum {
    GPOOL_RANGE_AT = 2,
    GPOOL_FREE_AT = 27,
    GPOOL_GAME_FREE_AT = 43
};

/* The two release sites call the release cave instead of the game's free. 1 when both are
 * patched (they must reach the same function). */
static int tlou_patch_gpool_free(Module *main)
{
    static const char *name = "TLOU Phase 3: GPU-updated buffer pool release (0x997315, 0x98ec00)";
    unsigned char *found[2];
    const int n = exec_find_all(main, gpool_release_sig, gpool_release_mask,
                                sizeof(gpool_release_sig), found, 2);
    if (n != 2) {
        printf("Patch '%s': found %d sites (2 expected), not applied\n", name, n);
        return 0;
    }
    unsigned char *sites[2] = {found[0] + GPOOL_RELEASE_CALL_AT, found[1] + GPOOL_RELEASE_CALL_AT};
    unsigned char *game_free = rel32_target(sites[0]);
    if (rel32_target(sites[1]) != game_free) {
        printf("Patch '%s': sites call different functions, not applied\n", name);
        return 0;
    }
    unsigned char code[sizeof(gpool_release_template)];
    memcpy(code, gpool_release_template, sizeof(code));
    set_abs64(code, GPOOL_RANGE_AT, (uint64_t)(uintptr_t)gpool_range);
    set_abs64(code, GPOOL_FREE_AT, (uint64_t)(uintptr_t)gpool_free);
    unsigned char *cave = cave_alloc(sizeof(code), name);
    if (!cave)
        return 0;
    set_rel32(code, GPOOL_GAME_FREE_AT, cave, game_free);
    memcpy(cave, code, sizeof(code));
    write_call(sites[0], cave, 0);
    write_call(sites[1], cave, 0);
    printf("Patch '%s' applied at eboot.bin+0x%llx and +0x%llx via cave +0x%llx\n", name,
           (unsigned long long)(sites[0] - main->base), (unsigned long long)(sites[1] - main->base),
           (unsigned long long)(cave - main->base));
    return 1;
}

/* 0x996e70's allocation of an ndgi buffer's memory (`mov edx, 0x40; call <tagged new>` at +27,
 * eboot+0x996f20 in 1.00). */
static const unsigned char uav_alloc_sig[] = {
    0x89, 0xc0,                                                 /* mov eax, eax */
    0x48, 0x83, 0xc0, 0x0f,                                     /* add rax, 0xf */
    0x49, 0xbe, 0xf0, 0xff, 0xff, 0xff, 0x01, 0x00, 0x00, 0x00, /* movabs r14, 0x1fffffff0 */
    0x49, 0x21, 0xc6,                                           /* and r14, rax */
    0x48, 0x8d, 0x74, 0x24, 0x38,                               /* lea rsi, [rsp+0x38]  (tag) */
    0x4c, 0x89, 0xf7,             /* mov rdi, r14         (size) */
    0xba, 0x40, 0x00, 0x00, 0x00, /* mov edx, 0x40        (align) */
    0xe8, 0xa6, 0xeb, 0x10, 0x00  /* call 0xaa5ad0        (tagged new) */
};
/* The UAV cave: unordered-access buffers get whole pages, 4 KiB aligned; kind-2 buffers the pool
 * (gpool_alloc; the game's heap when that returns 0); everything else the original 64-byte
 * alignment. gpool_alloc goes in at UAV_GPOOL_AT, the tagged `new` (rel32) at UAV_BIG_NEW_AT and
 * UAV_PLAIN_NEW_AT; without the pool, the jc at UAV_KIND_JUMP_AT becomes uav_without_pool. */
static const unsigned char uav_cave_template[] = {
    0x49, 0x0f, 0xba, 0x27, 0x27,             /*  0: bt qword [r15], 39   (UAV) */
    0x72, 0x20,                               /*  5: jc big */
    0x66, 0x41, 0x83, 0x7f, 0x08, 0x02,       /*  7: cmp word [r15+8], 2  (kind 2) */
    0x75, 0x30,                               /* 13: jne plain */
    0x57, 0x56, 0x52,                         /* 15: push rdi; push rsi; push rdx */
    0x48, 0xb8, 0,    0,    0, 0, 0, 0, 0, 0, /* 18: movabs rax, gpool_alloc (rdi = size) */
    0xff, 0xd0,                               /* 28: call rax */
    0x5a, 0x5e, 0x5f,                         /* 30: pop rdx; pop rsi; pop rdi */
    0x48, 0x85, 0xc0,                         /* 33: test rax, rax */
    0x74, 0x19,                               /* 36: je plain (pool full: the game's heap) */
    0xc3,                                     /* 38: ret (rax = pool memory) */
    0x48, 0x81, 0xc7, 0xff, 0x0f, 0x00, 0x00, /* 39: big: add rdi, 0xfff */
    0x48, 0x81, 0xe7, 0x00, 0xf0, 0xff, 0xff, /* 46: and rdi, -0x1000 */
    0xba, 0x00, 0x10, 0x00, 0x00,             /* 53: mov edx, 0x1000 */
    0xe9, 0,    0,    0,    0,                /* 58: jmp target */
    0xba, 0x40, 0x00, 0x00, 0x00,             /* 63: plain: mov edx, 0x40 */
    0xe9, 0,    0,    0,    0,                /* 68: jmp target */
};
enum {
    UAV_KIND_JUMP_AT = 5,
    UAV_GPOOL_AT = 20,
    UAV_BIG_NEW_AT = 59,
    UAV_PLAIN_NEW_AT = 69
};
/* jnc plain: without the pool, a buffer that is not UAV goes straight to the 64-byte path. */
static const unsigned char uav_without_pool[2] = {0x73, 0x38};

/* 1 when kind-2 (GPU-updated) buffers go to the packed pool: ORBIS_PATCH_GPUCOPY_ISOLATE=1 (off by
 * default: the pool, 2026-10-26 13:46, rendered almost everything black) and both release sites
 * patched (line printed otherwise). ORBIS_PATCH_GPUCOPY_ISOLATE unset or 0 keeps them in the
 * game's heaps. */
static int uav_kind2_pool(Module *main, const char *name)
{
    const char *gc = getenv("ORBIS_PATCH_GPUCOPY_ISOLATE");
    if (!(gc && gc[0] == '1'))
        return 0;
    if (tlou_patch_gpool_free(main))
        return 1;
    printf("Patch '%s': release sites not patched, kind-2 buffers stay in the game's heaps\n",
           name);
    return 0;
}

/* TLOU Phase 3: GPU-written (UAV) ndgi buffers on their own pages (0x996f20).
 * 0x996e70 allocates the memory of every ndgi buffer that has no caller-supplied memory, with a
 * hard-coded 64-byte alignment (`mov edx, 0x40; call <tagged new>` at 0x996f20), from the
 * caller's heap: tiny compute outputs end up on the same 4 KiB page as the game's CPU objects
 * (2026-10-26 GPU write trace: shader cb480ff9 outputs of 0x10-0x90 bytes, all 0x40-aligned, on
 * the pages of every slow fault at 0x9ad0fa, 0x9b6848 and the visibility reset store: ~2.5 s
 * of stalls per 5 s; 0 faults inside the GPU bytes, all "same page only").
 * The descriptor at [r15] carries the D3D11-style bind flags in bits 32..47 (the creation APIs
 * set 0x4 constant buffer at 0x99820f, 0x08 shader resource at 0x9982f3, 0x88 = 0x80 unordered
 * access at 0x9983e3). Buffers with the unordered-access bit (desc bit 39: the GPU writes them)
 * get whole pages, 4 KiB aligned; every other buffer keeps the 64-byte alignment, so only
 * GPU-written buffers cost extra memory (uav_cave_template).
 * Kind-2 buffers (word at [r15+8]) are GPU-updated: NdgiUpdateBuffer-style calls (0x997460 ->
 * 0x98a780 -> 0x988a10) dispatch the copy kernel cb480ff9 to write the new contents into the
 * buffer's own memory every time the game updates it, so they are GPU-written too (2026-10-26
 * 13:34 trace: cb480ff9 dispatched via 0x988cad < 0x98a7ca < 0x9ad088, the top stall group:
 * 0x9ad0fa / 0x99743f / 0x9b6848 on the same pages). A page per kind-2 buffer exhausted a game heap
 * (2026-10-26 13:37: "Allocation failed: 4096 bytes 4096 aligned", menu curtains missing, crash on
 * Continue), so kind 2 can go to the packed pool instead (uav_kind2_pool). */
static void tlou_patch_uav_isolate(Module *main)
{
    static const char *name = "TLOU Phase 3: GPU-written (UAV) buffers page-isolated (0x996f20)";
    if (patch_env_off("ORBIS_PATCH_UAV_ISOLATE", name))
        return;
    unsigned char *p = exec_find_unique(main, uav_alloc_sig, sizeof(uav_alloc_sig), name);
    if (!p)
        return;
    unsigned char *site = p + 27;
    unsigned char *target = rel32_target(site + 5);
    const int kind2 = uav_kind2_pool(main, name);
    unsigned char code[sizeof(uav_cave_template)];
    memcpy(code, uav_cave_template, sizeof(code));
    set_abs64(code, UAV_GPOOL_AT, (uint64_t)(uintptr_t)gpool_alloc);
    if (!kind2)
        memcpy(code + UAV_KIND_JUMP_AT, uav_without_pool, sizeof(uav_without_pool));
    unsigned char *cave = cave_alloc(sizeof(code), name);
    if (!cave)
        return;
    set_rel32(code, UAV_BIG_NEW_AT, cave, target);
    set_rel32(code, UAV_PLAIN_NEW_AT, cave, target);
    printf("Patch '%s': %s\n", name,
           kind2 ? "UAV buffers on own pages, kind-2 (GPU-updated) buffers in the packed pool"
                 : "UAV buffers only");
    memcpy(cave, code, sizeof(code));
    write_call(site, cave, 5);
    printf("Patch '%s' applied at eboot.bin+0x%llx via cave +0x%llx\n", name,
           (unsigned long long)(site - main->base), (unsigned long long)(cave - main->base));
}

/* The bounding-polygon copy's allocation in 0x9e9920 (the call at +17, eboot+0x9e9967). */
static const unsigned char copy_alloc_sig[] = {
    0x8d, 0x1c, 0xcd, 0x00, 0x00, 0x00, 0x00, /* lea ebx, [rcx*8]      (size) */
    0x48, 0x8d, 0x55, 0xd0,                   /* lea rdx, [rbp-0x30] */
    0x48, 0x89, 0xde,                         /* mov rsi, rbx */
    0x89, 0x4d, 0xcc,                         /* mov [rbp-0x34], ecx */
    0xe8, 0xd4, 0xd9, 0xfa, 0xff,             /* call 0x997340 */
    0x49, 0x89, 0xc6,                         /* mov r14, rax */
};
/* Its cave: the allocation, then ring_discard(block, size rounded up to pages). 0x997340 (rel32)
 * goes in at COPY_CALL_AT, ring_discard at COPY_FN_AT. */
static const unsigned char copy_discard_template[] = {
    0x53, 0x41, 0x54, 0x41, 0x55,                      /*  0: push rbx; push r12; push r13 */
    0x48, 0x89, 0xf3,                                  /*  5: mov rbx, rsi */
    0xe8, 0,    0,    0,    0,                         /*  8: call 0x997340 */
    0x49, 0x89, 0xc4,                                  /* 13: mov r12, rax */
    0x48, 0x85, 0xc0,                                  /* 16: test rax, rax */
    0x74, 0x1d,                                        /* 19: je done */
    0x48, 0x89, 0xc7,                                  /* 21: mov rdi, rax */
    0x48, 0x8d, 0xb3, 0xff, 0x0f, 0x00, 0x00,          /* 24: lea rsi, [rbx+0xfff] */
    0x48, 0x81, 0xe6, 0x00, 0xf0, 0xff, 0xff,          /* 31: and rsi, -0x1000 */
    0x48, 0xb8, 0,    0,    0,    0,    0,    0, 0, 0, /* 38: movabs rax, ring_discard */
    0xff, 0xd0,                                        /* 48: call rax */
    0x4c, 0x89, 0xe0,                                  /* 50: done: mov rax, r12 */
    0x41, 0x5d, 0x41, 0x5c, 0x5b,                      /* 53: pop r13; pop r12; pop rbx */
    0xc3,                                              /* 58: ret */
};
enum {
    COPY_CALL_AT = 9,
    COPY_FN_AT = 40
};

/* TLOU Phase 3: Discard the GPU's stale data in the bounding-polygon copy (0x9e9967).
 * 0x9e9920 allocates count*8 bytes with 0x997340 (tags 0x33/0x44, page-rounded by the
 * char-matrix cave) and memcpy's the polygon from the scratch buffer into all of it. Those ring
 * pages still carry GPU-modified state from an earlier frame (stale ranges of shader 697cfcc4 in
 * the 2026-10-26 GPU write trace), so the memcpy (libc.prx+0x3104e, page-aligned addresses,
 * ~1 s of stalls per 5 s) faulted into a readback of dead data. Unlike the general ring discard
 * (too many allocations), this site runs a few times per frame. The call becomes a call of
 * copy_discard_template (rdi/rsi/rdx reach 0x997340 unchanged; rbx/r12/r13 are saved; three pushes
 * keep the calls 16-byte aligned). Default OFF: 2026-10-26 04:35 run, 0 GPU-modified pages found at
 * this site (the memcpy faults come from another copy). ORBIS_PATCH_COPY_DISCARD=1 turns it on. */
static void tlou_patch_copy_discard(Module *main)
{
    static const char *name = "TLOU Phase 3: Polygon copy discard (0x9e9967)";
    const char *v = getenv("ORBIS_PATCH_COPY_DISCARD");
    if (!(v && v[0] == '1'))
        return;
    unsigned char *p = exec_find_unique(main, copy_alloc_sig, sizeof(copy_alloc_sig), name);
    if (!p)
        return;
    unsigned char *site = p + 17;
    unsigned char *target = rel32_target(site);
    unsigned char code[sizeof(copy_discard_template)];
    memcpy(code, copy_discard_template, sizeof(code));
    set_abs64(code, COPY_FN_AT, (uint64_t)(uintptr_t)ring_discard);
    unsigned char *cave = cave_alloc(sizeof(code), name);
    if (!cave)
        return;
    set_rel32(code, COPY_CALL_AT, cave, target);
    memcpy(cave, code, sizeof(code));
    write_call(site, cave, 0);
    printf("Patch '%s' applied at eboot.bin+0x%llx via cave +0x%llx\n", name,
           (unsigned long long)(site - main->base), (unsigned long long)(cave - main->base));
}

/* ---- Diagnostic recorders (ORBIS_TRACE_BUFFERS=1) ----
 * Three caves record into rings of 64-byte records that the GPU write trace (buffer_cache.cpp)
 * searches (orbis_buffer_origin, orbis_vsharp_origin, orbis_packet_origin), in guest-context asm
 * only (no host call): a slot is claimed with lock xadd on the ring's index, and return addresses
 * are taken from the rbp frame chain, followed only while the frames stay within 1 MiB above rsp
 * (the thread's stack). The pieces below are shared by the three. */

/* movabs rax, <8-byte address follows> */
static const unsigned char rec_movabs_rax[] = {0x48, 0xb8};
/* The slot claim: mov e<r>, 1; lock xadd [rax], e<r>; and e<r>, <ring size - 1>; shl r<r>, 6 (the
 * slot's offset in r<r>); for rdx with 4096 and 8192 slots, and rcx with 8192. */
static const unsigned char rec_claim_rdx_4096[] = {
    0xba, 0x01, 0x00, 0x00, 0x00,       /* mov edx, 1 */
    0xf0, 0x0f, 0xc1, 0x10,             /* lock xadd [rax], edx */
    0x81, 0xe2, 0xff, 0x0f, 0x00, 0x00, /* and edx, 4095 */
    0x48, 0xc1, 0xe2, 0x06,             /* shl rdx, 6 */
};
static const unsigned char rec_claim_rdx_8192[] = {
    0xba, 0x01, 0x00, 0x00, 0x00,       /* mov edx, 1 */
    0xf0, 0x0f, 0xc1, 0x10,             /* lock xadd [rax], edx */
    0x81, 0xe2, 0xff, 0x1f, 0x00, 0x00, /* and edx, 8191 */
    0x48, 0xc1, 0xe2, 0x06,             /* shl rdx, 6 */
};
static const unsigned char rec_claim_rcx_8192[] = {
    0xb9, 0x01, 0x00, 0x00, 0x00,       /* mov ecx, 1 */
    0xf0, 0x0f, 0xc1, 0x08,             /* lock xadd [rax], ecx */
    0x81, 0xe1, 0xff, 0x1f, 0x00, 0x00, /* and ecx, 8191 */
    0x48, 0xc1, 0xe1, 0x06,             /* shl rcx, 6 */
};
static const unsigned char rec_add_rax_rdx[] = {0x48, 0x01, 0xd0}; /* add rax, rdx */
static const unsigned char rec_add_rax_rcx[] = {0x48, 0x01, 0xc8}; /* add rax, rcx */
/* Is the frame in rdx on this stack? (rcx = rdx - rsp below 1 MiB, else jae done) */
static const unsigned char rec_frame_check[] = {
    0x48, 0x89, 0xd1,                         /* mov rcx, rdx */
    0x48, 0x29, 0xe1,                         /* sub rcx, rsp */
    0x48, 0x81, 0xf9, 0x00, 0x00, 0x10, 0x00, /* cmp rcx, 1 MiB */
    0x73, 0x00,                               /* jae done */
};
/* mov rcx, [rdx+8]; mov [rax+<disp8 follows>], rcx: the frame's return address into the record */
static const unsigned char rec_frame_ret[] = {0x48, 0x8b, 0x4a, 0x08, 0x48, 0x89, 0x48};
/* mov rdx, [rdx]: the next frame */
static const unsigned char rec_frame_next[] = {0x48, 0x8b, 0x12};

/* rax = &records[slot] for a newly claimed slot: movabs rax, `index`; the claim; movabs rax,
 * `records`; add rax, <the claim's register>. */
static size_t emit_record_slot(unsigned char *code, size_t n, uint64_t index, uint64_t records,
                               const unsigned char *claim, size_t claim_n, const unsigned char *add)
{
    n = patch_emit(code, n, rec_movabs_rax, sizeof(rec_movabs_rax));
    n = patch_emit(code, n, &index, 8);
    n = patch_emit(code, n, claim, claim_n);
    n = patch_emit(code, n, rec_movabs_rax, sizeof(rec_movabs_rax));
    n = patch_emit(code, n, &records, 8);
    return patch_emit(code, n, add, 3);
}

/* `levels` steps up the frame chain (rdx = the current frame), storing the return addresses at
 * [rax+disp], [rax+disp+8], ...; each step loads the next frame before its check (`next_first`)
 * or after its store. The offset of each step's jae (to `done`) goes to jae_at. */
static size_t emit_frame_walk(unsigned char *code, size_t n, int levels, unsigned char disp,
                              int next_first, size_t *jae_at)
{
    for (int level = 0; level < levels; ++level) {
        if (next_first)
            n = patch_emit(code, n, rec_frame_next, sizeof(rec_frame_next));
        n = patch_emit(code, n, rec_frame_check, sizeof(rec_frame_check));
        jae_at[level] = n - 1;
        n = patch_emit(code, n, rec_frame_ret, sizeof(rec_frame_ret));
        code[n++] = (unsigned char)(disp + 8 * level);
        if (!next_first)
            n = patch_emit(code, n, rec_frame_next, sizeof(rec_frame_next));
    }
    return n;
}

/* Aims the `levels` jae of emit_frame_walk at `done`. */
static void aim_frame_jumps(unsigned char *code, const size_t *jae_at, int levels, size_t done)
{
    for (int i = 0; i < levels; ++i)
        code[jae_at[i]] = (unsigned char)(done - (jae_at[i] + 1));
}

/* ---- Who creates ndgi buffers over caller-supplied memory ----
 * The tiny GPU outputs that share pages with the game's hot CPU objects (shader cb480ff9 at
 * 0x1144a7..-0x1144b5..) are not carved by the game allocator (ORBIS_ALLOC_TRACE, 2026-10-24) and
 * not allocated by 0x996e70 itself (UAV isolation did not move them). 0x996e70 also takes buffers
 * whose memory the caller supplies (kind 9: `cmp ecx, 9; mov r13, rbx; je` at 0x996eee, rbx = the
 * memory, [r15] = descriptor: size in bits 0..31, bind flags in 32..47). A cave over those two
 * instructions records (memory, descriptor, 4 guest return addresses up the frame chain) into a
 * 4096-entry ring. The GPU write trace (buffer_cache.cpp) looks up each top binding here and
 * prints its creators. */
typedef struct {
    uint64_t mem, desc, ret[4], pad[2];
} BufferRecord;
static BufferRecord buffer_records[4096] __attribute__((aligned(64)));
static volatile uint32_t buffer_record_index;
static uint8_t *buffer_trace_base;

/* GPU library (ORBIS_GPU_WRITE_TRACE): the newest recorded buffer whose memory holds `addr`.
 * ret[] are eboot.bin offsets (0 when the frame chain ended). */
int orbis_buffer_origin(uint64_t addr, uint64_t *mem, uint64_t *desc, uint64_t *ret)
{
    if (!buffer_trace_base)
        return 0;
    const uint32_t newest = buffer_record_index;
    for (uint32_t n = 0; n < 4096; ++n) {
        const BufferRecord *r = &buffer_records[(newest - 1 - n) & 4095];
        const uint64_t size = r->desc & 0xffffffffull;
        if (!r->mem || addr < r->mem || addr >= r->mem + (size ? size : 1))
            continue;
        *mem = r->mem;
        *desc = r->desc;
        for (int i = 0; i < 4; ++i) {
            const uint64_t a = r->ret[i], b = (uint64_t)(uintptr_t)buffer_trace_base;
            ret[i] = a >= b ? a - b : 0;
        }
        return 1;
    }
    return 0;
}

/* 0x996e70's kind-9 test (eboot+0x996eee in 1.00). */
static const unsigned char buffer_trace_sig[] = {
    0x83, 0xf9, 0x09,                   /* cmp ecx, 9 */
    0x49, 0x89, 0xdd,                   /* mov r13, rbx */
    0x0f, 0x84, 0xbd, 0x00, 0x00, 0x00, /* je 0x996fb7 */
};
/* The recorder's entry: the two original instructions; jne out (rel32 at BUFFER_REC_OUT_AT: the
 * recorder is long) for buffers that are not kind 9; push rax, rcx, rdx. */
static const unsigned char buffer_rec_head[] = {
    0x83, 0xf9, 0x09,             /* cmp ecx, 9 */
    0x49, 0x89, 0xdd,             /* mov r13, rbx */
    0x0f, 0x85, 0,    0,    0, 0, /* jne out */
    0x50, 0x51, 0x52,             /* push rax; push rcx; push rdx */
};
enum {
    BUFFER_REC_OUT_AT = 8
};
/* The record (rax = the slot): memory, descriptor, the older frame slots cleared (a reused slot
 * keeps no old frames), and ret[0] from 0x996e70's frame (rdx = rbp). */
static const unsigned char buffer_rec_fill[] = {
    0x48, 0x89, 0x18,       /* mov [rax], rbx        memory */
    0x49, 0x8b, 0x17,       /* mov rdx, [r15] */
    0x48, 0x89, 0x50, 0x08, /* mov [rax+8], rdx      descriptor */
    0x31, 0xc9,             /* xor ecx, ecx */
    0x48, 0x89, 0x48, 0x18, /* mov [rax+0x18], rcx */
    0x48, 0x89, 0x48, 0x20, /* mov [rax+0x20], rcx */
    0x48, 0x89, 0x48, 0x28, /* mov [rax+0x28], rcx */
    0x48, 0x89, 0xea,       /* mov rdx, rbp          0x996e70's frame */
    0x48, 0x8b, 0x4a, 0x08, /* mov rcx, [rdx+8] */
    0x48, 0x89, 0x48, 0x10, /* mov [rax+0x10], rcx   ret[0] */
};
/* done: the registers back and ZF=1 again for the je after the site; out: ret. */
static const unsigned char buffer_rec_tail[] = {
    0x5a, 0x59, 0x58, /* done: pop rdx; pop rcx; pop rax */
    0x83, 0xf9, 0x09, /* cmp ecx, 9 */
    0xc3,             /* out: ret */
};

/* Buffer creation trace (0x996eee): the kind-9 test calls the recorder (buffer_rec_head, a slot of
 * buffer_records, buffer_rec_fill, 3 more frames, buffer_rec_tail); the je after the site uses the
 * flags the cave leaves. */
static void tlou_trace_buffers(Module *main)
{
    static const char *name = "Buffer creation trace (0x996eee)";
    const char *v = getenv("ORBIS_TRACE_BUFFERS");
    if (!(v && v[0] == '1'))
        return;
    unsigned char *site = exec_find_unique(main, buffer_trace_sig, sizeof(buffer_trace_sig), name);
    if (!site)
        return;
    unsigned char code[256];
    size_t jae_at[3];
    size_t n = patch_emit(code, 0, buffer_rec_head, sizeof(buffer_rec_head));
    n = emit_record_slot(code, n, (uint64_t)(uintptr_t)&buffer_record_index,
                         (uint64_t)(uintptr_t)buffer_records, rec_claim_rdx_4096,
                         sizeof(rec_claim_rdx_4096), rec_add_rax_rdx);
    n = patch_emit(code, n, buffer_rec_fill, sizeof(buffer_rec_fill));
    n = emit_frame_walk(code, n, 3, 0x18, 1, jae_at);
    aim_frame_jumps(code, jae_at, 3, n);
    n = patch_emit(code, n, buffer_rec_tail, sizeof(buffer_rec_tail));
    set_rel32(code, BUFFER_REC_OUT_AT, code, code + n - 1);
    unsigned char *cave = cave_alloc(n, name);
    if (!cave)
        return;
    memcpy(cave, code, n);
    buffer_trace_base = main->base;
    write_call(site, cave, 1);
    printf("Patch '%s' applied at eboot.bin+0x%llx via cave +0x%llx (ORBIS_TRACE_BUFFERS=1, "
           "diagnostic)\n",
           name, (unsigned long long)(site - main->base), (unsigned long long)(cave - main->base));
}

/* ---- Diagnostic: camera depth-of-field blend (ORBIS_TRACE_DOF=1) ----
 * The CoC constants are computed at 0x9ce410 as a blend of two presets of a camera DoF object:
 * t = [obj+0xc98], preset A [obj+0xcc8..0xcfc], preset B [obj+0xd00..0xd20] (0x9ce4a6: vmovss
 * xmm3, [rax+0xc98]). Observe only: the 8-byte load jumps to a cave that stores rax (the object)
 * in orbis_dof_camera_obj, runs the load and returns. orbis_dof_trace_poll() (called by the GPU
 * side for each CoC constant copy, with ORBIS_CBUF_WATCH_PS=f8a581e7) prints t and both presets
 * whenever they change. */
volatile uint64_t orbis_dof_camera_obj;

/* Prints the DoF object's blend factor and presets when they changed since the last line, at most
 * 300 lines. Contents only are compared because the object is a per-frame copy at a new address
 * every frame. v[i] is obj + 0xc98 + 4*i: t = v[0]; A = 0xcc8.. = v[12..24]; B = 0xd00.. = v[26..34]. */
void orbis_dof_trace_poll(void)
{
    const uint64_t obj = orbis_dof_camera_obj;
    if (!obj)
        return;
    float v[0x8c / 4];
#ifdef _WIN32
    SIZE_T got = 0;
    if (!ReadProcessMemory(GetCurrentProcess(), (const void *)(uintptr_t)(obj + 0xc98), v,
                           sizeof(v), &got) ||
        got != sizeof(v))
        return;
#else
    memcpy(v, (const void *)(uintptr_t)(obj + 0xc98), sizeof(v));
#endif
    static float last[0x8c / 4];
    static int lines;
    if (lines >= 300)
        return;
    if (memcmp(last, v, sizeof(v)) == 0)
        return;
    memcpy(last, v, sizeof(v));
    ++lines;
    printf("DofCamera: obj 0x%llx t %.4g | +0xc9c..: %.4g %.4g %.4g %.4g %.4g %.4g %.4g %.4g %.4g "
           "%.4g %.4g\n"
           "    A (+0xcc8): %.4g %.4g %.4g %.4g %.4g %.4g %.4g %.4g %.4g %.4g %.4g %.4g %.4g\n"
           "    B (+0xd00): %.4g %.4g %.4g %.4g %.4g %.4g %.4g %.4g %.4g\n",
           (unsigned long long)obj, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9],
           v[10], v[11], v[12], v[13], v[14], v[15], v[16], v[17], v[18], v[19], v[20], v[21],
           v[22], v[23], v[24], v[26], v[27], v[28], v[29], v[30], v[31], v[32], v[33], v[34]);
    fflush(stdout);
}

/* The blend's first load and multiply (eboot+0x9ce4a6 in 1.00). */
static const unsigned char dof_load_sig[] = {
    0xc5, 0xfa, 0x10, 0x98, 0x98, 0x0c, 0x00, 0x00, /* vmovss xmm3, [rax+0xc98] */
    0xc5, 0xe2, 0x59, 0x80, 0x00, 0x0d, 0x00, 0x00, /* vmulss xmm0, xmm3, [rax+0xd00] */
};
/* The DoF cave: rax (the object) into orbis_dof_camera_obj, then the original load.
 * &orbis_dof_camera_obj goes in at DOF_SLOT_AT. */
static const unsigned char dof_cave_template[] = {
    0x51,                                           /*  0: push rcx */
    0x48, 0xb9, 0,    0,    0,    0, 0, 0, 0, 0,    /*  1: movabs rcx, &orbis_dof_camera_obj */
    0x48, 0x89, 0x01,                               /* 11: mov [rcx], rax */
    0x59,                                           /* 14: pop rcx */
    0xc5, 0xfa, 0x10, 0x98, 0x98, 0x0c, 0x00, 0x00, /* 15: vmovss xmm3, [rax+0xc98] (original) */
    0xc3,                                           /* 23: ret */
};
enum {
    DOF_SLOT_AT = 3
};

/* Camera DoF blend trace (0x9ce4a6): the load becomes a call of dof_cave_template and 3 nops. */
static void tlou_trace_dof(Module *main)
{
    static const char *name = "Camera DoF blend trace (0x9ce4a6)";
    const char *v = getenv("ORBIS_TRACE_DOF");
    if (!(v && v[0] == '1'))
        return;
    unsigned char *site = exec_find_unique(main, dof_load_sig, sizeof(dof_load_sig), name);
    if (!site)
        return;
    unsigned char code[sizeof(dof_cave_template)];
    memcpy(code, dof_cave_template, sizeof(code));
    set_abs64(code, DOF_SLOT_AT, (uint64_t)(uintptr_t)&orbis_dof_camera_obj);
    unsigned char *cave = cave_alloc(sizeof(code), name);
    if (!cave)
        return;
    memcpy(cave, code, sizeof(code));
    write_call(site, cave, 3);
    printf(
        "Patch '%s' applied at eboot.bin+0x%llx via cave +0x%llx (ORBIS_TRACE_DOF=1, diagnostic)\n",
        name, (unsigned long long)(site - main->base), (unsigned long long)(cave - main->base));
}

/* ---- Who sets each buffer's memory (ORBIS_TRACE_BUFFERS=1) ----
 * Every ndgi buffer gets its GPU address through one leaf, Gnm Buffer::setBaseAddress (0xbc3870 in
 * 1.00: `mov [rdi], esi; ...; ret`, 26 bytes): the allocators 0x997340/0x9974b0, the
 * caller-memory setters 0x997480/0x9974a0 (~140 callers), and a few others. The entry jumps to a
 * cave that records (address, caller, 3 frames up the rbp chain bounded to the stack) into a ring
 * and then runs the original 26 bytes. The GPU write trace prints the setter of each top binding. */
typedef struct {
    uint64_t addr, ret[4], pad[3];
} VsharpRecord;
static VsharpRecord vsharp_records[8192] __attribute__((aligned(64)));
static volatile uint32_t vsharp_record_index;
static uint8_t *vsharp_trace_base;

/* GPU library: the newest buffer address set at or below `addr` (within 1 MiB), with its setters;
 * the closest base wins, the newest among equal ones. */
int orbis_vsharp_origin(uint64_t addr, uint64_t *base, uint64_t *ret)
{
    if (!vsharp_trace_base)
        return 0;
    const uint32_t newest = vsharp_record_index;
    const VsharpRecord *best = NULL;
    for (uint32_t n = 0; n < 8192; ++n) {
        const VsharpRecord *r = &vsharp_records[(newest - 1 - n) & 8191];
        if (!r->addr || r->addr > addr || addr - r->addr >= 0x100000)
            continue;
        if (!best || r->addr > best->addr)
            best = r;
        if (r->addr == addr)
            break;
    }
    if (!best)
        return 0;
    *base = best->addr;
    const uint64_t b = (uint64_t)(uintptr_t)vsharp_trace_base;
    for (int i = 0; i < 4; ++i)
        ret[i] = best->ret[i] >= b ? best->ret[i] - b : 0;
    return 1;
}

/* Buffer::setBaseAddress, the whole function. */
static const unsigned char vsharp_setbase_body[26] = {
    0x89, 0x37,                         /* mov [rdi], esi */
    0xb8, 0x00, 0xf0, 0xff, 0xff,       /* mov eax, 0xfffff000 */
    0x23, 0x47, 0x04,                   /* and eax, [rdi+4] */
    0x48, 0xc1, 0xee, 0x20,             /* shr rsi, 0x20 */
    0x81, 0xe6, 0xff, 0x0f, 0x00, 0x00, /* and esi, 0xfff */
    0x09, 0xc6,                         /* or esi, eax */
    0x89, 0x77, 0x04,                   /* mov [rdi+4], esi */
    0xc3,                               /* ret */
};
/* The record (rax = the slot): the address, our caller, the frame slots cleared; rdx = rbp (the
 * caller's frame). */
static const unsigned char vsharp_rec_fill[] = {
    0x48, 0x89, 0x30,             /* mov [rax], rsi         address */
    0x48, 0x8b, 0x4c, 0x24, 0x10, /* mov rcx, [rsp+0x10]    our caller */
    0x48, 0x89, 0x48, 0x08,       /* mov [rax+8], rcx */
    0x31, 0xc9,                   /* xor ecx, ecx */
    0x48, 0x89, 0x48, 0x10,       /* mov [rax+0x10], rcx */
    0x48, 0x89, 0x48, 0x18,       /* mov [rax+0x18], rcx */
    0x48, 0x89, 0x48, 0x20,       /* mov [rax+0x20], rcx */
    0x48, 0x89, 0xea,             /* mov rdx, rbp           the caller's frame */
};
static const unsigned char push_rcx_rdx[] = {0x51, 0x52}; /* push rcx; push rdx */
static const unsigned char pop_rdx_rcx[] = {0x5a, 0x59};  /* pop rdx; pop rcx */

/* V# base address trace (0xbc3870): the function's entry jumps to the recorder (push rcx, rdx; a
 * slot of vsharp_records; vsharp_rec_fill; 3 frames; pop) followed by the original body, ret
 * included; the rest of the second instruction becomes nops (the cave runs the body). */
static void tlou_trace_vsharp(Module *main)
{
    static const char *name = "V# base address trace (0xbc3870)";
    const char *v = getenv("ORBIS_TRACE_BUFFERS");
    if (!(v && v[0] == '1'))
        return;
    unsigned char *site =
        exec_find_unique(main, vsharp_setbase_body, sizeof(vsharp_setbase_body), name);
    if (!site)
        return;
    unsigned char code[256];
    size_t jae_at[3];
    size_t n = patch_emit(code, 0, push_rcx_rdx, sizeof(push_rcx_rdx));
    n = emit_record_slot(code, n, (uint64_t)(uintptr_t)&vsharp_record_index,
                         (uint64_t)(uintptr_t)vsharp_records, rec_claim_rdx_8192,
                         sizeof(rec_claim_rdx_8192), rec_add_rax_rdx);
    n = patch_emit(code, n, vsharp_rec_fill, sizeof(vsharp_rec_fill));
    n = emit_frame_walk(code, n, 3, 0x10, 0, jae_at);
    aim_frame_jumps(code, jae_at, 3, n);
    n = patch_emit(code, n, pop_rdx_rcx, sizeof(pop_rdx_rcx));
    n = patch_emit(code, n, vsharp_setbase_body, sizeof(vsharp_setbase_body));
    unsigned char *cave = cave_alloc(n, name);
    if (!cave)
        return;
    memcpy(cave, code, n);
    vsharp_trace_base = main->base;
    const int32_t d = (int32_t)(cave - (site + 5));
    site[0] = 0xe9;
    memcpy(site + 1, &d, 4);
    site[5] = site[6] = 0x90;
    printf("Patch '%s' applied at eboot.bin+0x%llx via cave +0x%llx (ORBIS_TRACE_BUFFERS=1, "
           "diagnostic)\n",
           name, (unsigned long long)(site - main->base), (unsigned long long)(cave - main->base));
}

/* ---- Who writes each DISPATCH_DIRECT packet (ORBIS_TRACE_BUFFERS=1) ----
 * NdgiDispatchDirect issues only ~1/3 of the dispatches in the PM4 stream (2026-10-26 13:22): the
 * copy kernel cb480ff9 and others are written by other emitters. All four emitters in 1.00
 * (0xbc8340, 0xbc8400, 0xbdce40, 0xbdcf00) take the command buffer in rdi and write the packet
 * (`or reg, 0xc0031502`) at its cursor [rdi+0x10]. Each is found from its header instruction, its
 * prologue (push rbp; mov rbp, rsp; pushes) is moved into a cave that first records (cursor,
 * return address, 2 more frames of the rbp chain bounded to the stack), then jumps back. */
typedef struct {
    uint64_t cursor, ret[3], pad[4];
} PacketRecord;
static PacketRecord packet_records[8192] __attribute__((aligned(64)));
static volatile uint32_t packet_record_index;
static uint8_t *packet_trace_base;

/* GPU library: the emitter call whose cursor was at (or just before) `packet`, newest first.
 * ret[] are eboot.bin offsets of the caller chain (0 when unknown). */
int orbis_packet_origin(uint64_t packet, uint64_t *ret)
{
    if (!packet_trace_base)
        return 0;
    const uint32_t newest = packet_record_index;
    for (uint32_t n = 0; n < 8192; ++n) {
        const PacketRecord *r = &packet_records[(newest - 1 - n) & 8191];
        if (!r->cursor || packet < r->cursor || packet - r->cursor >= 0x40)
            continue;
        const uint64_t b = (uint64_t)(uintptr_t)packet_trace_base;
        for (int i = 0; i < 3; ++i)
            ret[i] = r->ret[i] >= b ? r->ret[i] - b : 0;
        return 1;
    }
    return 0;
}

static const unsigned char push_rax_rcx[] = {0x50, 0x51};     /* push rax; push rcx */
static const unsigned char pop_rdx_rcx_rax[] = {0x5a, 0x59, 0x58}; /* pop rdx; pop rcx; pop rax */
/* The record (rax = the slot): the cursor, our caller, the frame slots cleared; push rdx; rdx = rbp
 * (the caller's frame). */
static const unsigned char packet_rec_fill[] = {
    0x48, 0x8b, 0x4f, 0x10,       /* mov rcx, [rdi+0x10]   cursor */
    0x48, 0x89, 0x08,             /* mov [rax], rcx */
    0x48, 0x8b, 0x4c, 0x24, 0x10, /* mov rcx, [rsp+0x10]   caller */
    0x48, 0x89, 0x48, 0x08,       /* mov [rax+8], rcx */
    0x31, 0xc9,                   /* xor ecx, ecx */
    0x48, 0x89, 0x48, 0x10,       /* mov [rax+0x10], rcx */
    0x48, 0x89, 0x48, 0x18,       /* mov [rax+0x18], rcx */
    0x52,                         /* push rdx */
    0x48, 0x89, 0xea,             /* mov rdx, rbp          caller's frame */
};

/* 1 when the 6 bytes at `p` are `or r32, 0xc0031502` (81 c8+r 02 15 03 c0): a DISPATCH_DIRECT
 * header written by an emitter. */
static int is_dispatch_header(const unsigned char *p)
{
    return p[0] == 0x81 && (p[1] & 0xf8) == 0xc8 && !memcmp(p + 2, "\x02\x15\x03\xc0", 4);
}

/* The emitter function holding the header write at seg[k]: the nearest 16-byte-aligned
 * `push rbp; mov rbp, rsp` up to 0x80 bytes before it, or NULL. */
static unsigned char *packet_emitter_start(Module *main, unsigned char *seg, uint64_t k)
{
    for (uint64_t back = 0; back <= 0x80 && back <= k; ++back) {
        unsigned char *c = seg + k - back;
        if (((uintptr_t)(c - main->base) & 15) == 0 && !memcmp(c, "\x55\x48\x89\xe5", 4))
            return c;
    }
    return NULL;
}

/* Hooks emitter `f`: its first `moved` bytes (whole prologue instructions) go into a recorder cave
 * (push rax, rcx; a slot of packet_records; packet_rec_fill; 2 frames; pop; the moved prologue;
 * jmp back) and the entry becomes a jmp to it, nops after. 0 when no cave is left. */
static int hook_packet_emitter(Module *main, const char *name, unsigned char *f, size_t moved)
{
    unsigned char code[256];
    size_t jae_at[2];
    size_t n = patch_emit(code, 0, push_rax_rcx, sizeof(push_rax_rcx));
    n = emit_record_slot(code, n, (uint64_t)(uintptr_t)&packet_record_index,
                         (uint64_t)(uintptr_t)packet_records, rec_claim_rcx_8192,
                         sizeof(rec_claim_rcx_8192), rec_add_rax_rcx);
    n = patch_emit(code, n, packet_rec_fill, sizeof(packet_rec_fill));
    n = emit_frame_walk(code, n, 2, 0x10, 0, jae_at);
    aim_frame_jumps(code, jae_at, 2, n);
    n = patch_emit(code, n, pop_rdx_rcx_rax, sizeof(pop_rdx_rcx_rax));
    n = patch_emit(code, n, f, moved);
    const size_t jmp_at = n;
    code[n] = 0xe9;
    n += 5;
    unsigned char *cave = cave_alloc(n, name);
    if (!cave)
        return 0;
    set_rel32(code, jmp_at + 1, cave, f + moved);
    memcpy(cave, code, n);
    const int32_t d = (int32_t)(cave - (f + 5));
    f[0] = 0xe9;
    memcpy(f + 1, &d, 4);
    memset(f + 5, 0x90, moved - 5);
    printf("Patch '%s': emitter eboot.bin+0x%llx via cave +0x%llx\n", name,
           (unsigned long long)(f - main->base), (unsigned long long)(cave - main->base));
    return 1;
}

/* Dispatch packet trace: every function with a DISPATCH_DIRECT header write and a movable prologue
 * is hooked (one already hooked starts with a jmp and is skipped); the lookup is enabled when at
 * least one is. Stops at the first emitter left without a cave. */
static void tlou_trace_dispatch_packets(Module *main)
{
    static const char *name = "Dispatch packet trace";
    const char *v = getenv("ORBIS_TRACE_BUFFERS");
    if (!(v && v[0] == '1'))
        return;
    int hooked = 0;
    for (int s = 0; s < main->phnum; ++s) {
        if (main->ph[s].type != 1 || !(main->ph[s].flags & 1))
            continue;
        unsigned char *seg = main->base + main->ph[s].vaddr;
        const uint64_t size = main->ph[s].filesz;
        for (uint64_t k = 6; k + 6 <= size; ++k) {
            if (!is_dispatch_header(seg + k))
                continue;
            unsigned char *f = packet_emitter_start(main, seg, k);
            if (!f || f[0] == 0xe9)
                continue;
            const size_t moved = movable_prologue(f);
            if (!moved)
                continue;
            if (!hook_packet_emitter(main, name, f, moved))
                return;
            ++hooked;
        }
    }
    if (hooked)
        packet_trace_base = main->base;
}

/* The update call in VisibilityContext's flush (the call at the end, eboot+0x9ad083 in 1.00). */
static const unsigned char vis_update_sig[] = {
    0x41, 0x8b, 0x4c, 0x24, 0x0c, /* mov ecx, [r12+0xc]    size */
    0x48, 0x8d, 0x7d, 0xd0,       /* lea rdi, [rbp-0x30]   &entry handle */
    0x48, 0x8b, 0x75, 0xc0,       /* mov rsi, [rbp-0x40]   ctx */
    0x4c, 0x89, 0xfa,             /* mov rdx, r15          staging */
    0xe8                          /* call 0x997460 */
};
/* The update function 0x997460: kind 2 goes on to 0x98a780 (the jmp at its end). */
static const unsigned char vis_update_body[] = {
    0x48, 0x8b, 0x07,       /* mov rax, [rdi] */
    0x0f, 0xb7, 0x78, 0x18, /* movzx edi, word [rax+0x18] */
    0x48, 0x83, 0xf7, 0x02, /* xor rdi, 2 */
    0x75, 0x0b,             /* jne <ret> */
    0x48, 0x89, 0xf7,       /* mov rdi, rsi */
    0x48, 0x89, 0xc6,       /* mov rsi, rax */
    0xe9                    /* jmp 0x98a780 */
};
/* getBaseAddress is called at 0x98a780 + VIS_GETBASE_CALL_AT (call 0xbc41b0); memcpy at the flush's
 * own call VIS_MEMCPY_CALL_BEFORE bytes before the site (0x9ad060). */
enum {
    VIS_GETBASE_CALL_AT = 0x23,
    VIS_MEMCPY_CALL_BEFORE = 0x23
};
/* The CPU update cave: kind 2 memcpy's the staging block into the buffer's memory; any other kind
 * takes the original call. getBaseAddress (rel32) goes in at VIS_CPU_GETBASE_AT, memcpy at
 * VIS_CPU_MEMCPY_AT, 0x997460 at VIS_CPU_ORIG_AT. */
static const unsigned char vis_cpu_update_template[] = {
    0x48, 0x8b, 0x07,             /*  0: mov rax, [rdi]        buffer object */
    0x66, 0x83, 0x78, 0x18, 0x02, /*  3: cmp word [rax+0x18], 2 */
    0x75, 0x27,                   /*  8: jne orig */
    0x53, 0x41, 0x54, 0x41, 0x55, /* 10: push rbx; push r12; push r13 */
    0x48, 0x89, 0xd3,             /* 15: mov rbx, rdx          staging */
    0x41, 0x89, 0xcc,             /* 18: mov r12d, ecx         size */
    0x48, 0x89, 0xc7,             /* 21: mov rdi, rax */
    0xe8, 0,    0,    0,    0,    /* 24: call getBaseAddress */
    0x48, 0x89, 0xc7,             /* 29: mov rdi, rax          dst */
    0x48, 0x89, 0xde,             /* 32: mov rsi, rbx */
    0x44, 0x89, 0xe2,             /* 35: mov edx, r12d */
    0xe8, 0,    0,    0,    0,    /* 38: call memcpy */
    0x41, 0x5d, 0x41, 0x5c, 0x5b, /* 43: pop r13; pop r12; pop rbx */
    0xc3,                         /* 48: ret */
    0xe9, 0,    0,    0,    0,    /* 49: orig: jmp 0x997460 */
};
enum {
    VIS_CPU_GETBASE_AT = 25,
    VIS_CPU_MEMCPY_AT = 39,
    VIS_CPU_ORIG_AT = 50
};

/* TLOU Phase 3: visibility buffer updates written by the CPU (0x9ad083).
 * VisibilityContext's flush (function around 0x9acdf0) walks its entries (stride 0x38): for each,
 * it takes a staging block from the per-frame ring (0x997340, handle stored at entry+8: the
 * 0x99743f store), the CPU fills it, and 0x997460(&entry[0], ctx, staging, size) has the GPU copy
 * kernel cb480ff9 write it into the entry's persistent kind-2 buffer (0x98a780 -> 0x988a10). That
 * copy is the only GPU write onto those pages, and they are shared with the game's CPU objects:
 * the top stall group (0x9ad0fa / 0x99743f / 0x9b6848, 2026-10-26 trace). At this one call site
 * the update is done by the CPU instead (vis_cpu_update_template):
 * memcpy(getBaseAddress(buffer), staging, size). The pages then see only CPU writes, which the GPU
 * layer uploads when draws bind the buffer.
 * Difference: the GPU copy took effect at its place in the GPU stream; the CPU copy takes effect
 * when the game thread runs (a draw of the previous frame not yet processed can see the new
 * values). Buffers of another kind keep the original call (0x997460 does nothing for them).
 * Off by default since 2026-10-26 15:11: the CPU wrote the new values when the game thread ran,
 * 1-2 frames ahead of the GPU thread, so characters' motion blur used next-frame data (visible
 * lag/phasing). Replaced by vk_shader_hle.cpp (cb480ff9 executed as a copy in GPU stream order).
 * ORBIS_PATCH_VIS_CPU_UPDATE=1 turns it on for comparison. */
static void tlou_patch_vis_cpu_update(Module *main)
{
    static const char *name = "TLOU Phase 3: Visibility buffer updates by the CPU (0x9ad083)";
    const char *v = getenv("ORBIS_PATCH_VIS_CPU_UPDATE");
    if (!(v && v[0] == '1')) {
        printf("Patch '%s': off (stream-ordered copy in the GPU layer instead)\n", name);
        return;
    }
    unsigned char *p = exec_find_unique(main, vis_update_sig, sizeof(vis_update_sig), name);
    if (!p)
        return;
    unsigned char *site = p + sizeof(vis_update_sig) - 1;
    unsigned char *update = rel32_target(site);
    if (memcmp(update, vis_update_body, sizeof(vis_update_body))) {
        printf("Patch '%s': update function has unexpected code, not applied\n", name);
        return;
    }
    unsigned char *gpu_update = rel32_target(update + sizeof(vis_update_body) - 1);
    unsigned char *getbase_call = gpu_update + VIS_GETBASE_CALL_AT;
    unsigned char *memcpy_call = site - VIS_MEMCPY_CALL_BEFORE;
    if (getbase_call[0] != 0xe8 || memcpy_call[0] != 0xe8) {
        printf("Patch '%s': helper calls not where expected, not applied\n", name);
        return;
    }
    unsigned char *getbase = rel32_target(getbase_call);
    unsigned char *game_memcpy = rel32_target(memcpy_call);
    unsigned char *cave = cave_alloc(sizeof(vis_cpu_update_template), name);
    if (!cave)
        return;
    unsigned char code[sizeof(vis_cpu_update_template)];
    memcpy(code, vis_cpu_update_template, sizeof(code));
    set_rel32(code, VIS_CPU_GETBASE_AT, cave, getbase);
    set_rel32(code, VIS_CPU_MEMCPY_AT, cave, game_memcpy);
    set_rel32(code, VIS_CPU_ORIG_AT, cave, update);
    memcpy(cave, code, sizeof(code));
    write_call(site, cave, 0);
    printf("Patch '%s' applied at eboot.bin+0x%llx via cave +0x%llx\n", name,
           (unsigned long long)(site - main->base), (unsigned long long)(cave - main->base));
}

/* The cloth slot array's allocation (eboot+0x7653d6 in 1.00): imul rdi, rax, 0xf0; lea rsi, [rbp-0x58];
 * mov edx, 0x10; call <tagged new> (the call's rel32 follows the signature). */
static const char cloth_alloc_hex[] = "48 69 f8 f0 00 00 00 48 8d 75 a8 ba 10 00 00 00 e8";
/* The two carving sequences (eboot+0x765325, +0x76546c): slot i at base + i*count*0x30. */
static const char cloth_carve_a_hex[] =
    "49 89 85 b8 04 00 00 41 8b 8d b0 01 00 00 48 8d 14 49 48 c1 e2 04 "
    "48 01 c2 49 89 95 c0 04 00 00 "
    "8d 14 09 48 8d 14 52 48 c1 e2 04 48 01 c2 49 89 95 c8 04 00 00 8d "
    "14 49 48 8d 14 52 48 c1 e2 04 "
    "48 01 c2 49 89 95 d0 04 00 00 c1 e1 02 48 8d 0c 49 48 c1 e1 04 48 "
    "01 c1 49 89 8d d8 04 00 00";
static const char cloth_carve_b_hex[] =
    "49 89 85 b8 04 00 00 89 d1 48 8d 14 49 48 c1 e2 04 48 01 c2 49 89 95 c0 04 00 00 89 ca 01 "
    "ca "
    "48 8d 14 52 48 c1 e2 04 48 01 c2 49 89 95 c8 04 00 00 8d 14 49 48 8d 14 52 48 c1 e2 04 48 "
    "01 c2 "
    "49 89 95 d0 04 00 00 c1 e1 02 48 8d 0c 49 48 c1 e1 04 48 01 c1 49 89 8d d8 04 00 00";
/* The per-frame copy into slot k: its memcpy call at +25 (eboot+0x76a458 in 1.00). */
static const char cloth_copy_hex[] =
    "48 8b bc cb b8 04 00 00 8b 83 b0 01 00 00 48 c1 e0 04 48 8d 14 40 4c 89 f6 e8 23 46 8b 00";
/* The allocation cave (rax = count): the enlarged size and 4 KiB alignment, tail-calling the
 * allocator (rel32 at CLOTH_ALLOC_NEW_AT). */
static const unsigned char cloth_alloc_template[] = {
    0x48, 0x6b, 0xc0, 0x30,             /*  0: imul rax, rax, 0x30 */
    0x48, 0x05, 0xff, 0x0f, 0x00, 0x00, /*  4: add rax, 0xfff */
    0x48, 0x25, 0x00, 0xf0, 0xff, 0xff, /* 10: and rax, -0x1000 */
    0x48, 0x8d, 0x3c, 0x80,             /* 16: lea rdi, [rax+rax*4]  5 slots */
    0x48, 0x8d, 0x75, 0xa8,             /* 20: lea rsi, [rbp-0x58]   tag 0x3e */
    0xba, 0x00, 0x10, 0x00, 0x00,       /* 24: mov edx, 0x1000 */
    0xe9, 0,    0,    0,    0,          /* 29: jmp <tagged new> */
};
enum {
    CLOTH_ALLOC_NEW_AT = 30
};
/* The carving cave (rax = base, r13 = cloth body): the slots one page-rounded stride apart; leaves
 * rdx = slot 3, rcx = slot 4 like the original. */
static const unsigned char cloth_carve_cave[] = {
    0x41, 0x8b, 0x8d, 0xb0, 0x01, 0x00, 0x00, /* mov ecx, [r13+0x1b0]  count */
    0x48, 0x6b, 0xc9, 0x30,                   /* imul rcx, rcx, 0x30 */
    0x48, 0x81, 0xc1, 0xff, 0x0f, 0x00, 0x00, /* add rcx, 0xfff */
    0x48, 0x81, 0xe1, 0x00, 0xf0, 0xff, 0xff, /* and rcx, -0x1000      stride */
    0x49, 0x89, 0x85, 0xb8, 0x04, 0x00, 0x00, /* mov [r13+0x4b8], rax */
    0x48, 0x8d, 0x14, 0x08,                   /* lea rdx, [rax+rcx] */
    0x49, 0x89, 0x95, 0xc0, 0x04, 0x00, 0x00, /* mov [r13+0x4c0], rdx */
    0x48, 0x01, 0xca,                         /* add rdx, rcx */
    0x49, 0x89, 0x95, 0xc8, 0x04, 0x00, 0x00, /* mov [r13+0x4c8], rdx */
    0x48, 0x01, 0xca,                         /* add rdx, rcx */
    0x49, 0x89, 0x95, 0xd0, 0x04, 0x00, 0x00, /* mov [r13+0x4d0], rdx */
    0x48, 0x01, 0xd1,                         /* add rcx, rdx */
    0x49, 0x89, 0x8d, 0xd8, 0x04, 0x00, 0x00, /* mov [r13+0x4d8], rcx */
    0xc3,                                     /* ret */
};
/* The copy cave (rdi = slot, rdx = size): ring_discard of the slot's whole pages, then the game's
 * memcpy. ring_discard goes in at CLOTH_DISCARD_FN_AT, memcpy (rel32) at CLOTH_DISCARD_MEMCPY_AT. */
static const unsigned char cloth_discard_template[] = {
    0x57, 0x56, 0x52,                         /*  0: push rdi; push rsi; push rdx */
    0x48, 0x89, 0xd6,                         /*  3: mov rsi, rdx          size */
    0x48, 0x81, 0xc6, 0xff, 0x0f, 0x00, 0x00, /*  6: add rsi, 0xfff        whole pages: */
    0x48, 0x81, 0xe6, 0x00, 0xf0, 0xff, 0xff, /* 13: and rsi, -0x1000      the slot is padded */
    0x48, 0xb8, 0,    0,    0,    0,    0,
    0,    0,    0,                /* 20: movabs rax, ring_discard   (rdi = slot) */
    0xff, 0xd0,                   /* 30: call rax */
    0x5a, 0x5e, 0x5f,             /* 32: pop rdx; pop rsi; pop rdi */
    0xe9, 0,    0,    0,    0,    /* 35: jmp memcpy */
};
enum {
    CLOTH_DISCARD_FN_AT = 22,
    CLOTH_DISCARD_MEMCPY_AT = 36
};

/* Replaces a carving sequence at `at` (`n` bytes) with a call of the carving cave and a short jmp
 * over the rest (nops). */
static void cloth_replace_carving(unsigned char *at, size_t n, unsigned char *carve_cave)
{
    write_call(at, carve_cave, 0);
    at[5] = 0xeb;
    at[6] = (unsigned char)(n - 7);
    memset(at + 7, 0x90, n - 7);
}

/* The slot array page-isolated: the allocation (imul, lea, mov, call: 21 bytes) becomes a call of
 * the allocation cave and nops, both carving sequences calls of the carving cave. 0 when a site or
 * a cave is missing (reason printed). */
static int cloth_isolate_slots(Module *main, const char *name)
{
    unsigned char alloc_sig[32], carve_a[128], carve_b[128];
    const size_t alloc_n = hexbytes(cloth_alloc_hex, alloc_sig, sizeof(alloc_sig));
    const size_t a_n = hexbytes(cloth_carve_a_hex, carve_a, sizeof(carve_a));
    const size_t b_n = hexbytes(cloth_carve_b_hex, carve_b, sizeof(carve_b));
    unsigned char *pa = exec_find_unique(main, alloc_sig, alloc_n, name);
    unsigned char *ca = exec_find_unique(main, carve_a, a_n, name);
    unsigned char *cb = exec_find_unique(main, carve_b, b_n, name);
    if (!pa || !ca || !cb)
        return 0;
    unsigned char *tagged_new = rel32_target(pa + alloc_n - 1);
    unsigned char *acave = cave_alloc(sizeof(cloth_alloc_template), name);
    unsigned char *ccave = acave ? cave_alloc(sizeof(cloth_carve_cave), name) : NULL;
    if (!acave || !ccave)
        return 0;
    unsigned char alloc_code[sizeof(cloth_alloc_template)];
    memcpy(alloc_code, cloth_alloc_template, sizeof(alloc_code));
    set_rel32(alloc_code, CLOTH_ALLOC_NEW_AT, acave, tagged_new);
    memcpy(acave, alloc_code, sizeof(alloc_code));
    memcpy(ccave, cloth_carve_cave, sizeof(cloth_carve_cave));
    write_call(pa, acave, alloc_n + 4 - 5);
    cloth_replace_carving(ca, a_n, ccave);
    cloth_replace_carving(cb, b_n, ccave);
    printf("Patch '%s' applied (allocation eboot.bin+0x%llx, carving +0x%llx and +0x%llx, caves "
           "+0x%llx, +0x%llx)\n",
           name, (unsigned long long)(pa - main->base), (unsigned long long)(ca - main->base),
           (unsigned long long)(cb - main->base), (unsigned long long)(acave - main->base),
           (unsigned long long)(ccave - main->base));
    return 1;
}

/* With every slot alone on its pages, the CPU copy into slot k (0x76a458) overwrites all of it:
 * whatever the GPU wrote there five frames ago is dead. The slot's pages drop their GPU state
 * just before the copy (ring_discard -> BufferCache::DiscardGpuPages: no readback; skipped for a
 * page with a readback in flight or a write binding being obtained), so the copy does not
 * fault into a readback (2026-10-26 14:02: still ~1.0-1.2 s per 5 s at page starts of slots). */
static void cloth_discard_before_copy(Module *main, const char *name)
{
    unsigned char copy_sig[30];
    const size_t copy_n = hexbytes(cloth_copy_hex, copy_sig, sizeof(copy_sig));
    unsigned char *pc = exec_find_unique(main, copy_sig, copy_n, name);
    if (!pc)
        return;
    unsigned char *copy_call = pc + 25;
    unsigned char *game_memcpy = rel32_target(copy_call);
    unsigned char dcode[sizeof(cloth_discard_template)];
    memcpy(dcode, cloth_discard_template, sizeof(dcode));
    set_abs64(dcode, CLOTH_DISCARD_FN_AT, (uint64_t)(uintptr_t)ring_discard);
    unsigned char *dcave = cave_alloc(sizeof(dcode), name);
    if (!dcave)
        return;
    set_rel32(dcode, CLOTH_DISCARD_MEMCPY_AT, dcave, game_memcpy);
    memcpy(dcave, dcode, sizeof(dcode));
    write_call(copy_call, dcave, 0);
    printf(
        "Patch '%s': slot pages discarded before the copy at eboot.bin+0x%llx via cave +0x%llx\n",
        name, (unsigned long long)(copy_call - main->base),
        (unsigned long long)(dcave - main->base));
}

/* TLOU Phase 3: cloth position slots on their own pages (ndphys/cloth-body.cpp).
 * Each cloth body keeps a 5-slot ring of position buffers ([obj+0x4b8+i*8], i = frame % 5): the
 * CPU memcpy's the current positions into slot k (0x76a458) and the GPU (ClothSimulate, shader
 * 697cfcc4) simulates in place. The slots were carved back to back (slot i = base + i*count*0x30)
 * from one array (count*0xf0 bytes, tag 0x3e, align 16), so the CPU copy into slot k wrote the page
 * it shares with a neighbouring slot the GPU wrote: libc.prx+0x3104e, ~1.3-1.8 s of stalls per 5 s
 * (2026-10-26 13:54, the top site after the visibility fix).
 * Now the array is 5 * round_up(count*0x30, 4 KiB) bytes, 4 KiB aligned (0x7653d6), and both
 * carving sequences (0x765325, 0x76546c) put slot i at base + i*round_up(count*0x30, 4 KiB):
 * every slot starts on its own page (cloth_isolate_slots). Cost: < 20 KiB per cloth body. All other
 * uses go through the slot pointers. Then the slot pages are discarded before each copy
 * (cloth_discard_before_copy). ORBIS_PATCH_CLOTH_SLOTS=0 disables both,
 * ORBIS_PATCH_CLOTH_DISCARD=0 the discard. */
static void tlou_patch_cloth_slots(Module *main)
{
    static const char *name = "TLOU Phase 3: Cloth position slots page-isolated";
    const char *v = getenv("ORBIS_PATCH_CLOTH_SLOTS");
    if (v && v[0] == '0') {
        printf("Patch '%s': off (ORBIS_PATCH_CLOTH_SLOTS=0)\n", name);
        return;
    }
    if (!cloth_isolate_slots(main, name))
        return;
    const char *dv = getenv("ORBIS_PATCH_CLOTH_DISCARD");
    if (dv && dv[0] == '0') {
        printf("Patch '%s': discard before the slot copy off\n", name);
        return;
    }
    cloth_discard_before_copy(main, name);
}

/* The character matrix stores (eboot+0x9bf075 in 1.00): two calls, then at CHAR_STORES_AT 81 bytes
 * of stores (8 dwords at [rax], two of them constants) with no RIP-relative operand (r13/rbx/rax
 * only), which move into the cave unchanged. */
static const unsigned char char_matrix_block[97] = {
    0x4c, 0x89, 0xff,                         /* mov rdi, r15 */
    0xe8, 0x33, 0x84, 0xfd, 0xff,             /* call */
    0x4c, 0x89, 0xff,                         /* mov rdi, r15 */
    0xe8, 0x0b, 0x84, 0xfd, 0xff,             /* call */
    0xc4, 0xc1, 0x7a, 0x10, 0x44, 0x1d, 0x20, /* vmovss xmm0, [r13+rbx+0x20] */
    0xc5, 0xfa, 0x11, 0x00,                   /* vmovss [rax], xmm0 */
    0xc4, 0xc1, 0x7a, 0x10, 0x44, 0x1d, 0x24, /* vmovss xmm0, [r13+rbx+0x24] */
    0xc5, 0xfa, 0x11, 0x40, 0x04,             /* vmovss [rax+4], xmm0 */
    0xc4, 0xc1, 0x7a, 0x10, 0x44, 0x1d, 0x28, /* vmovss xmm0, [r13+rbx+0x28] */
    0xc5, 0xfa, 0x11, 0x40, 0x08,             /* vmovss [rax+8], xmm0 */
    0xc7, 0x40, 0x0c, 0xa0, 0x6a, 0x42, 0xc4, /* mov dword [rax+0xc], 0xc4426aa0 */
    0xc4, 0xc1, 0x7a, 0x10, 0x44, 0x1d, 0x30, /* vmovss xmm0, [r13+rbx+0x30] */
    0xc5, 0xfa, 0x11, 0x40, 0x10,             /* vmovss [rax+0x10], xmm0 */
    0x41, 0x8b, 0x4c, 0x1d, 0x34,             /* mov ecx, [r13+rbx+0x34] */
    0x89, 0x48, 0x14,                         /* mov [rax+0x14], ecx */
    0xc4, 0xc1, 0x7a, 0x10, 0x44, 0x1d, 0x38, /* vmovss xmm0, [r13+rbx+0x38] */
    0xc5, 0xfa, 0x11, 0x40, 0x18,             /* vmovss [rax+0x18], xmm0 */
    0xc7, 0x40, 0x1c, 0xa0, 0x6a, 0x42, 0x44, /* mov dword [rax+0x1c], 0x44426aa0 */
};
enum {
    CHAR_STORES_AT = 16,
    CHAR_STORES_SIZE = 81
};
_Static_assert(sizeof(char_matrix_block) == CHAR_STORES_AT + CHAR_STORES_SIZE, "stores block");
/* The cave's head: compares all 32 bytes with what the stores would write and returns when they
 * are equal; the stores (and a ret) follow. */
static const unsigned char char_matrix_check[60] = {
    0x49, 0x8b, 0x54, 0x1d, 0x20,             /* mov rdx, [r13+rbx+0x20] */
    0x48, 0x39, 0x10,                         /* cmp [rax], rdx */
    0x75, 0x32,                               /* jne write */
    0x41, 0x8b, 0x54, 0x1d, 0x28,             /* mov edx, [r13+rbx+0x28] */
    0x39, 0x50, 0x08,                         /* cmp [rax+8], edx */
    0x75, 0x28,                               /* jne write */
    0x81, 0x78, 0x0c, 0xa0, 0x6a, 0x42, 0xc4, /* cmp dword [rax+0xc], 0xc4426aa0 */
    0x75, 0x1f,                               /* jne write */
    0x49, 0x8b, 0x54, 0x1d, 0x30,             /* mov rdx, [r13+rbx+0x30] */
    0x48, 0x39, 0x50, 0x10,                   /* cmp [rax+0x10], rdx */
    0x75, 0x14,                               /* jne write */
    0x41, 0x8b, 0x54, 0x1d, 0x38,             /* mov edx, [r13+rbx+0x38] */
    0x39, 0x50, 0x18,                         /* cmp [rax+0x18], edx */
    0x75, 0x0a,                               /* jne write */
    0x81, 0x78, 0x1c, 0xa0, 0x6a, 0x42, 0x44, /* cmp dword [rax+0x1c], 0x44426aa0 */
    0x75, 0x01,                               /* jne write */
    0xc3                                      /* ret */
};

/* TLOU Phase 3: Character matrix check-before-write filter (0x9bf085).
 * Character matrix floats and bounds are stored every frame (8 dwords at [rax], two of them
 * constants); for unchanged transforms the stores only fault on write-protected pages. The 81
 * bytes of stores move to a cave behind a compare of all 32 bytes (char_matrix_check); the site
 * becomes a call and nops. rdx is used by the compare: it is dead here (the calls just before
 * clobber it, and the code after the stores is also the target of a branch taken before those
 * calls). The function has calls, so it does not use the red zone. */
static void tlou_patch_char_matrix_write_filter(Module *main)
{
    static const char *name = "TLOU Phase 3: Character matrix check-before-write filter (0x9bf085)";
    if (patch_env_off("ORBIS_PATCH_CHAR_MATRIX_WRITE_FILTER", name))
        return;
    unsigned char *p = exec_find_unique(main, char_matrix_block, sizeof(char_matrix_block), name);
    if (!p)
        return;
    unsigned char *tramp = cave_alloc(sizeof(char_matrix_check) + CHAR_STORES_SIZE + 1, name);
    if (!tramp)
        return;
    memcpy(tramp, char_matrix_check, sizeof(char_matrix_check));
    memcpy(tramp + sizeof(char_matrix_check), char_matrix_block + CHAR_STORES_AT, CHAR_STORES_SIZE);
    tramp[sizeof(char_matrix_check) + CHAR_STORES_SIZE] = 0xc3;
    unsigned char *site = p + CHAR_STORES_AT;
    write_call(site, tramp, CHAR_STORES_SIZE - 5);
    printf("Patch '%s' applied at eboot.bin+0x%llx via cave +0x%llx\n", name,
           (unsigned long long)(site - main->base), (unsigned long long)(tramp - main->base));
}

/* WaitOnContextDone's limit check: the end of vcvtsi2ss and two vaddss, then `vucomiss xmm0,
 * [rip+limit]` (its displacement at FRAME_LIMIT_DISP_AT, any value), ja and pause. */
static const unsigned char frame_timeout_sig[24] = {
    0xe1, 0xfa, 0x2a, 0xc8, /* (c4) e1 fa 2a c8: vcvtsi2ss xmm1, xmm0, rax */
    0xc5, 0xf2, 0x58, 0xc9, /* vaddss xmm1, xmm1, xmm1 */
    0xc5, 0xf2, 0x58, 0xc0, /* vaddss xmm0, xmm1, xmm0 */
    0xc5, 0xf8, 0x2e, 0x05, /* vucomiss xmm0, [rip+limit] */
    0,    0,    0,    0,    /* (the displacement) */
    0x77, 0x5a,             /* ja */
    0xf3, 0x90,             /* pause */
};
static const unsigned char frame_timeout_mask[24] = {
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff,
};
enum {
    FRAME_LIMIT_DISP_AT = 16
};

/* TLOU's GPU watchdog: ndgi-orbis-device.cpp WaitOnContextDone halts the game when a frame's GPU
 * work takes over 2 s (vucomiss xmm0,[rip+float 2.0]). On a PC the first use of a shader compiles
 * it and can pass that once; the limit becomes 60 s. Same fix as HayatoG's tlou_pc for the US 1.11
 * executable (game_tlou.c); found here by the code around the comparison, so the address inside it
 * (and the float's location) may differ between versions. The float has one reader (checked).
 * ORBIS_PATCH_FRAME_TIMEOUT=0 disables. */
static void tlou_frame_timeout(Module *main)
{
    const char *env = getenv("ORBIS_PATCH_FRAME_TIMEOUT");
    if (env && env[0] == '0') {
        puts("Patch 'frame timeout 60 s': off (ORBIS_PATCH_FRAME_TIMEOUT=0)");
        return;
    }
    unsigned char *found;
    const int count = exec_find_all(main, frame_timeout_sig, frame_timeout_mask,
                                    sizeof(frame_timeout_sig), &found, 1);
    if (!count) {
        puts("Patch 'frame timeout 60 s': code not found (another version?), not applied");
        return;
    }
    if (count != 1) {
        printf("Patch 'frame timeout 60 s': found %d times, not applied\n", count);
        return;
    }
    int32_t rel;
    memcpy(&rel, found + FRAME_LIMIT_DISP_AT, 4);
    float *limit = (float *)(found + FRAME_LIMIT_DISP_AT + 4 + rel);
    if (*limit != 2.0f) {
        printf("Patch 'frame timeout 60 s': limit is %g, not 2.0: not applied\n", *limit);
        return;
    }
    *limit = 60.0f;
    printf("Patch 'frame timeout 60 s' applied (eboot.bin+0x%llx)\n",
           (unsigned long long)((unsigned char *)limit - main->base));
}

/* ---- Diagnostic: who allocates the buffers the GPU writes (ORBIS_ALLOC_TRACE=1) ----
 * TLOU puts tiny shader outputs (0x80 bytes) on the same 4 KiB pages as objects the game writes
 * all the time (false sharing: every such store faults and waits for the GPU). Both come from
 * the game's allocation entry point (eboot.bin+0xAA1D40 in 1.00: picks the allocator on top of
 * the thread's allocator stack and calls its Allocate; operator-new-like wrappers jump to it).
 * This hook records every allocation (address, size, alignment, caller); with
 * ORBIS_GPU_WRITE_TRACE=1 the GPU library looks up each GPU-written binding and prints the game
 * code that allocated it. Those call sites can then get page-sized requests (a game patch).
 * Diagnostic only: off by default, and costs a record per allocation when on. */
typedef struct {
    uint64_t addr, caller, tag;
    uint32_t size, align;
} AllocRecord;
#define ALLOC_SLOTS (1u << 21) /* direct-mapped by address / 16; collisions keep the newest */
static AllocRecord *alloc_records;
static unsigned char *alloc_main_base;
static uint64_t alloc_main_size;
typedef void *(ORBIS_ABI *GuestAllocFn)(uint32_t size, uint32_t align, void *tag, uint32_t flags,
                                        void *tag2);
static GuestAllocFn alloc_original;

/* The hooked allocation entry: the original (through the trampoline), then a record of the result.
 * The wrappers jump here, so the return address is the game code that asked for the memory. */
static ORBIS_ABI void *alloc_hook(uint32_t size, uint32_t align, void *tag, uint32_t flags,
                                  void *tag2)
{
    const uint64_t caller = (uint64_t)(uintptr_t)__builtin_return_address(0);
    void *p = alloc_original(size, align, tag, flags, tag2);
    if (p) {
        AllocRecord *r = &alloc_records[((uint64_t)(uintptr_t)p >> 4) & (ALLOC_SLOTS - 1)];
        r->addr = (uint64_t)(uintptr_t)p;
        r->size = size;
        r->align = align;
        r->tag = (uint64_t)(uintptr_t)tag;
        r->caller = caller - (uint64_t)(uintptr_t)alloc_main_base;
    }
    return p;
}

/* GPU library (buffer_cache.cpp, ORBIS_GPU_WRITE_TRACE): the recorded allocation holding `addr`,
 * searched downwards up to 64 KiB; 0 if none (the nearest allocation below ends first), or tracing
 * is off. `caller` is an eboot.bin offset; `tag` the allocation tag pointer the game passed, handed
 * out only when it points into the eboot image (a string constant), else 0. */
int orbis_alloc_lookup(uint64_t addr, uint64_t *base, uint32_t *size, uint32_t *align,
                       uint64_t *caller, uint64_t *tag)
{
    if (!alloc_records)
        return 0;
    uint64_t a = addr & ~15ull;
    for (int n = 0; n < 4096; ++n, a -= 16) {
        const AllocRecord r = alloc_records[(a >> 4) & (ALLOC_SLOTS - 1)];
        if (r.addr != a)
            continue;
        if (addr >= r.addr + (r.size ? r.size : 1))
            return 0;
        *base = r.addr;
        *size = r.size;
        *align = r.align;
        *caller = r.caller;
        const uint64_t image = (uint64_t)(uintptr_t)alloc_main_base;
        *tag = r.tag >= image && r.tag + 48 <= image + alloc_main_size ? r.tag : 0;
        return 1;
    }
    return 0;
}

/* The allocation entry: its 14-byte prologue (replaced), then the start of the body up to its first
 * call (checked, not changed). */
static const unsigned char alloc_entry_sig[] = {
    0x55,                         /* push rbp */
    0x48, 0x89, 0xe5,             /* mov rbp, rsp */
    0x41, 0x57, 0x41, 0x56,       /* push r15; push r14 */
    0x41, 0x55, 0x41, 0x54,       /* push r13; push r12 */
    0x53, 0x50,                   /* push rbx; push rax */
    0x4d, 0x89, 0xc6,             /* mov r14, r8 */
    0x41, 0x89, 0xcf,             /* mov r15d, ecx */
    0x49, 0x89, 0xd4,             /* mov r12, rdx */
    0x41, 0x89, 0xf5,             /* mov r13d, esi */
    0xbb, 0x01, 0x00, 0x00, 0x00, /* mov ebx, 1 */
    0x85, 0xff,                   /* test edi, edi */
    0x0f, 0x45, 0xdf,             /* cmovne ebx, edi */
};
enum {
    ALLOC_PROLOGUE = 14
};

/* mov r11, `target`; jmp r11 (13 bytes at `p`; r11 is free at a System V call boundary). */
static void put_jump_r11(unsigned char *p, uint64_t target)
{
    p[0] = 0x49;
    p[1] = 0xbb;
    memcpy(p + 2, &target, 8);
    p[10] = 0x41;
    p[11] = 0xff;
    p[12] = 0xe3;
}

/* Alloc trace: the entry's prologue moves into a host trampoline (the prologue, then a jump back
 * to the body: alloc_original) and the entry becomes a jump to alloc_hook and a nop. */
static void install_alloc_trace(Module *main)
{
    const char *env = getenv("ORBIS_ALLOC_TRACE");
    if (!env || env[0] != '1')
        return;
    unsigned char *site;
    const int count =
        exec_find_all(main, alloc_entry_sig, NULL, sizeof(alloc_entry_sig), &site, 1);
    if (!count) {
        puts("Alloc trace: allocator not found (another version?), not installed");
        return;
    }
    if (count != 1) {
        printf("Alloc trace: allocator found %d times, not installed\n", count);
        return;
    }
    alloc_records = calloc(ALLOC_SLOTS, sizeof(*alloc_records));
    uint8_t *tramp = host_alloc_exec(64);
    if (!alloc_records || !tramp) {
        puts("Alloc trace: out of memory, not installed");
        return;
    }
    alloc_main_base = main->base;
    alloc_main_size = main->image_size;
    memcpy(tramp, site, ALLOC_PROLOGUE);
    put_jump_r11(tramp + ALLOC_PROLOGUE, (uint64_t)(uintptr_t)(site + ALLOC_PROLOGUE));
    alloc_original = (GuestAllocFn)(void *)tramp;
    unsigned char jump[ALLOC_PROLOGUE];
    put_jump_r11(jump, (uint64_t)(uintptr_t)alloc_hook);
    jump[13] = 0x90;
    memcpy(site, jump, ALLOC_PROLOGUE);
    printf("Alloc trace: game allocator at eboot.bin+0x%llx hooked (ORBIS_ALLOC_TRACE=1; "
           "with ORBIS_GPU_WRITE_TRACE=1 prints who allocates GPU-written buffers)\n",
           (unsigned long long)(site - main->base));
}

/* Table patch ORBIS_PATCH_JOB_SLEEP (ndjob power save; found by its switch, not its position,
 * since entries were added before it) names the job manager pointer: the setter's next
 * instruction, lea r14,[rip+disp], holds it. */
static void tlou_table_applied(size_t index, const unsigned char *site)
{
    if (strcmp(tlou_patch_table[index].env, "ORBIS_PATCH_JOB_SLEEP") != 0)
        return;
    const unsigned char *lea = site + 16;
    if (lea[0] == 0x4c && lea[1] == 0x8d && lea[2] == 0x35) {
        int32_t disp;
        memcpy(&disp, lea + 3, 4);
        ndjob_manager_global = (uint8_t **)(lea + 7 + disp);
    }
}

/* Every TLOU patch, diagnostic and table entry, then the controls (tlou_controls.c). The aligned
 * allocator is looked up before the skeleton patch rewrites the call it is read from. */
static void tlou_apply(Module *main, const char *title_id)
{
    aligned_new_cached = NULL;
    aligned_new_looked = 0;
    tlou_frame_timeout(main);
    aligned_new_entry(main);
    printf("Patch 'TLOU Phase 3: Ring discard' %s (ORBIS_PATCH_RING_DISCARD)\n",
           ring_discard_enabled() ? "on: page-rounded allocations drop the GPU's dead data"
                                  : "off");
    tlou_vis_write_filter(main);
    tlou_patch_skeleton_buffers(main);
    tlou_patch_visibility_array(main);
    tlou_patch_visibility_bit_filter(main);
    tlou_patch_visibility_tables(main);
    tlou_patch_scratch_buffers(main);
    tlou_patch_visibility_reset_filter(main);
    tlou_patch_header_reset_filter(main);
    tlou_patch_label_reset_beside(main);
    tlou_patch_matrix_reset_filter(main);
    tlou_patch_matrix_flags_beside(main);
    tlou_patch_char_matrix_buffer_isolate(main);
    tlou_patch_desc_page_discard(main);
    tlou_patch_ring_recycle_discard(main);
    tlou_patch_char_matrix_write_filter(main);
    tlou_patch_uav_isolate(main);
    tlou_patch_copy_discard(main);
    tlou_patch_vis_cpu_update(main);
    tlou_patch_cloth_slots(main);
    tlou_trace_buffers(main);
    tlou_trace_vsharp(main);
    tlou_trace_dof(main);
    tlou_trace_dispatch_packets(main);
    install_alloc_trace(main);
    install_render_trace(main);
    patch_apply_table(main, title_id, tlou_patch_table,
                      sizeof(tlou_patch_table) / sizeof(*tlou_patch_table), tlou_table_applied);
    tlou_controls_apply(main);
}

const GamePatchModule tlou_patch_module = {
    "CUSA00556 CUSA00552",
    "The Last of Us Remastered",
    tlou_apply,
    tlou_on_thread_created,
};
