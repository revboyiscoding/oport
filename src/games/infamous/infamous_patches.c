// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* inFamous Second Son (EU CUSA00004, update 1.07): game patches.
 *
 * GPU-written (UAV) buffers on their own 4 KiB pages, as TLOU's UAV isolation (tlou_patches.c).
 * On PC a CPU write to a page the GPU wrote waits for that page to be read back (~20 ms). The
 * engine's allocator (eboot.bin+0x59d50, heaps at 0xe0ca70: Onion, +0xc0: Garlic) put compute
 * outputs right next to CPU data:
 *  - shader a8b68717's 0x9c4-byte output (particle compute double buffers, tag 0xe, align 4) is
 *    followed 12 bytes later by instance records written at eboot+0x1cf99d;
 *  - shader a16fa93a's 1 MiB outputs (deferred render scratch, tag 0x25, align 0x100) end where a
 *    lock-free bump arena starts carving CPU packets (eboot+0x3ea09a).
 * Allocation-call patches:
 *  - the four 0x9c4 allocations: size 0x9c4 -> 0x1000, alignment 4 -> 0x1000 (one page each,
 *    nothing else on it; +1,596 bytes per buffer);
 *  - the Garlic deferred-render buffers: alignment 0x100 / 0x40 -> 0x1000 (sizes are already
 *    whole pages: no extra memory).
 * All sites are checked before anything is written: another executable version gets "not
 * applied". ORBIS_PATCH_INFAMOUS_UAV_ISOLATE=0 disables. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "loader/patch_engine.h"

/* A patch site: its eboot offset, the bytes expected there and their replacement. */
typedef struct {
    uint32_t offset;
    unsigned char original[10], replacement[10];
    size_t size;
} Site;

static const Site uav_sites[] = {
    /* Onion: particle compute buffers (mov esi, 0x9c4; mov edx, 4) -> (0x1000; 0x1000) */
    {0x17132a,
     {0xbe, 0xc4, 0x09, 0x00, 0x00, 0xba, 0x04, 0x00, 0x00, 0x00},
     {0xbe, 0x00, 0x10, 0x00, 0x00, 0xba, 0x00, 0x10, 0x00, 0x00},
     10},
    {0x171374,
     {0xbe, 0xc4, 0x09, 0x00, 0x00, 0xba, 0x04, 0x00, 0x00, 0x00},
     {0xbe, 0x00, 0x10, 0x00, 0x00, 0xba, 0x00, 0x10, 0x00, 0x00},
     10},
    {0x172340,
     {0xbe, 0xc4, 0x09, 0x00, 0x00, 0xba, 0x04, 0x00, 0x00, 0x00},
     {0xbe, 0x00, 0x10, 0x00, 0x00, 0xba, 0x00, 0x10, 0x00, 0x00},
     10},
    {0x172387,
     {0xbe, 0xc4, 0x09, 0x00, 0x00, 0xba, 0x04, 0x00, 0x00, 0x00},
     {0xbe, 0x00, 0x10, 0x00, 0x00, 0xba, 0x00, 0x10, 0x00, 0x00},
     10},
    /* Garlic: deferred-render buffers (mov edx, 0x100 / 0x40) -> (mov edx, 0x1000) */
    {0x3e9798, {0xba, 0x00, 0x01, 0x00, 0x00}, {0xba, 0x00, 0x10, 0x00, 0x00}, 5},
    {0x3e97b6, {0xba, 0x00, 0x01, 0x00, 0x00}, {0xba, 0x00, 0x10, 0x00, 0x00}, 5},
    {0x3e983d, {0xba, 0x00, 0x01, 0x00, 0x00}, {0xba, 0x00, 0x10, 0x00, 0x00}, 5},
    {0x168b8d, {0xba, 0x40, 0x00, 0x00, 0x00}, {0xba, 0x00, 0x10, 0x00, 0x00}, 5},
};

/* Checks every site first (another executable version gets "not applied"), then writes them all. */
static void apply_sites(Module *main, const char *name, const Site *sites, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        if (memcmp(main->base + sites[i].offset, sites[i].original, sites[i].size)) {
            printf("Patch '%s': unexpected bytes at eboot.bin+0x%x, not applied\n", name,
                   (unsigned)sites[i].offset);
            return;
        }
    }
    for (size_t i = 0; i < count; ++i)
        memcpy(main->base + sites[i].offset, sites[i].replacement, sites[i].size);
    printf("Patch '%s' applied at %zu sites\n", name, count);
}

/* Round 1 (see the file comment). */
static void infamous_uav_isolate(Module *main)
{
    static const char *name = "inFamous: GPU-written (UAV) buffers on their own pages";
    if (patch_env_off("ORBIS_PATCH_INFAMOUS_UAV_ISOLATE", name))
        return;
    apply_sites(main, name, uav_sites, sizeof(uav_sites) / sizeof(uav_sites[0]));
}

/* Round 2: Round 1's Garlic sites aligned only the outer 60 MiB block: shader a16fa93a's 1 MiB
 * buffers are carved from it by the lock-free bump arena (+0x3e9ec0) with a hard-coded 256-byte
 * alignment, and the CPU packets carved next (+0x3ea09a) shared the buffer's last page.
 *  - +0x3e9fe4: the arena's sized carve (callers pass 0x4000/0x20000 units x8: 128 KiB / 1 MiB)
 *    aligned to 4 KiB; the 1 MiB buffer is a whole number of pages, so it now ends on a page
 *    boundary and the next packet starts on a fresh page;
 *  - +0x3eeb53: the 12 MiB pre-carve of the same arena, 4 KiB aligned;
 *  - +0x4546a8: shader 47445320's GDS counter (16-byte block, 4-byte counter at +4, single caller
 *    +0x45579b) gets a page of its own: size 0x10 -> 0x1000, align 8 -> 0x1000 (848 faults);
 *  - +0x1efa1f, +0x1ef9f3, +0x1efac4, +0x1efb2a: the double-buffered Garlic/Onion arenas holding
 *    shaders 929b8015 / 5b1e2375's outputs, alignment 0x400 -> 0x1000 (530 faults).
 * Not taken: +0x3ea014 (would give EVERY 16-byte CPU packet its own page: 30 MiB per frame is
 * ~7,680 pages) and +0x3e9f93 (aligns the start of shader 434f5059's 4-byte output but cannot pad
 * its size in place, so packets would still follow it on its page; 89 faults).
 * ORBIS_PATCH_INFAMOUS_UAV_ISOLATE2=0 disables. */
static const Site uav_sites2[] = {
    {0x3e9fe4,
     {0x48, 0x8d, 0xb0, 0xff, 0x00, 0x00, 0x00, 0x48, 0x81, 0xe6},
     {0x48, 0x8d, 0xb0, 0xff, 0x0f, 0x00, 0x00, 0x48, 0x81, 0xe6},
     10},
    {0x3e9fee, {0x00, 0xff, 0xff, 0xff}, {0x00, 0xf0, 0xff, 0xff}, 4},
    {0x3eeb53,
     {0x48, 0x8d, 0x88, 0xff, 0x00, 0x00, 0x00, 0x48, 0x81, 0xe1},
     {0x48, 0x8d, 0x88, 0xff, 0x0f, 0x00, 0x00, 0x48, 0x81, 0xe1},
     10},
    {0x3eeb5d, {0x00, 0xff, 0xff, 0xff}, {0x00, 0xf0, 0xff, 0xff}, 4},
    {0x4546a8,
     {0xbe, 0x10, 0x00, 0x00, 0x00, 0xba, 0x08, 0x00, 0x00, 0x00},
     {0xbe, 0x00, 0x10, 0x00, 0x00, 0xba, 0x00, 0x10, 0x00, 0x00},
     10},
    {0x1efa1f, {0xba, 0x00, 0x04, 0x00, 0x00}, {0xba, 0x00, 0x10, 0x00, 0x00}, 5},
    {0x1ef9f3, {0xba, 0x00, 0x04, 0x00, 0x00}, {0xba, 0x00, 0x10, 0x00, 0x00}, 5},
    {0x1efac4, {0xba, 0x00, 0x04, 0x00, 0x00}, {0xba, 0x00, 0x10, 0x00, 0x00}, 5},
    {0x1efb2a, {0xba, 0x00, 0x04, 0x00, 0x00}, {0xba, 0x00, 0x10, 0x00, 0x00}, 5},
};

/* Round 2 (see above). */
static void infamous_uav_isolate2(Module *main)
{
    static const char *name = "inFamous: GPU-written buffers on their own pages, round 2";
    if (patch_env_off("ORBIS_PATCH_INFAMOUS_UAV_ISOLATE2", name))
        return;
    apply_sites(main, name, uav_sites2, sizeof(uav_sites2) / sizeof(uav_sites2[0]));
}

/* Round 3: the 16-byte indirect draw/dispatch arguments the frame arena carves once per frame
 * (+0x3e9ec0, carve 3) are written by compute shader a16fa93a and never read by the CPU, which
 * only reinitialises them at +0x3ea09a ({0, 1, 0, 0}). Each reinitialisation faulted into a
 * readback of dead data, and the arena carved other GPU outputs onto the same page.
 *  - +0x3ea014: the packet reserves a whole page (mov rbx, rax; lea rcx, [rax+0x1000]): it starts
 *    at the bump pointer, page-aligned after the 1 MiB carve before it (round 2), and nothing else
 *    is carved onto its page. (The game's bounds check still covers its 16 bytes.)
 *  - +0x3ea09a: vmovups [rax], xmm0; mov rax, [r14] -> call cave: ring_discard(packet, 0x1000),
 *    then the two instructions. The site is in the epilogue right after call 0x61e0c0: every
 *    caller-saved register is dead, rax and xmm0 are recomputed, r13/r14 survive the host call;
 *    the function has a frame (no red zone) and rsp is 16-aligned there. ring_discard only drops
 *    whole pages inside the range, so an unaligned packet (another thread carved in between)
 *    discards nothing and the normal readback happens.
 * ORBIS_PATCH_INFAMOUS_PACKET_DISCARD=0 disables. */
/* Round 3's sites: the carve as the game has it, the page-sized carve, and the packet initialisation. */
static const unsigned char packet_carve_orig[18] = {0x48, 0x8d, 0x98, 0xff, 0x00, 0x00,
                                                    0x00, 0x48, 0x81, 0xe3, 0x00, 0xff,
                                                    0xff, 0xff, 0x48, 0x8d, 0x4b, 0x10};
static const unsigned char packet_carve_repl[18] = {
    0x48, 0x89, 0xc3,                         /* mov rbx, rax */
    0x48, 0x8d, 0x88, 0x00, 0x10, 0x00, 0x00, /* lea rcx, [rax+0x1000] */
    0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};
static const unsigned char packet_init_orig[7] = {0xc5, 0xf8, 0x11, 0x00, /* vmovups [rax], xmm0 */
                                                  0x49, 0x8b, 0x06};      /* mov rax, [r14] */
/* Round 3's cave; ring_discard's address goes in at byte 14. */
static const unsigned char packet_cave_template[] = {
    0x48, 0x89, 0xc7,                            /* mov rdi, rax          (packet) */
    0xbe, 0x00, 0x10, 0x00, 0x00,                /* mov esi, 0x1000 */
    0x48, 0x83, 0xec, 0x08,                      /* sub rsp, 8            (16-aligned call) */
    0x48, 0xb8, 0,    0,    0,    0, 0, 0, 0, 0, /* movabs rax, ring_discard */
    0xff, 0xd0,                                  /* call rax */
    0x48, 0x83, 0xc4, 0x08,                      /* add rsp, 8 */
    0x49, 0x8b, 0x06,                            /* mov rax, [r14]        (packet again) */
    0xc5, 0xf8, 0x57, 0xc0,                      /* vxorps xmm0, xmm0, xmm0 */
    0xc5, 0xf8, 0x11, 0x00,                      /* vmovups [rax], xmm0   (original) */
    0x49, 0x8b, 0x06,                            /* mov rax, [r14]        (original) */
    0xc3,                                        /* ret */
};

/* Round 3 (see above). */
static void infamous_packet_discard(Module *main)
{
    static const char *name = "inFamous: indirect-args packet on its own page, dead data discarded";
    if (patch_env_off("ORBIS_PATCH_INFAMOUS_PACKET_DISCARD", name))
        return;
    unsigned char *carve = main->base + 0x3ea014, *init = main->base + 0x3ea09a;
    if (memcmp(carve, packet_carve_orig, sizeof(packet_carve_orig)) ||
        memcmp(init, packet_init_orig, sizeof(packet_init_orig))) {
        printf("Patch '%s': unexpected bytes, not applied\n", name);
        return;
    }
    unsigned char code[sizeof(packet_cave_template)];
    memcpy(code, packet_cave_template, sizeof(code));
    const uint64_t fn = (uint64_t)(uintptr_t)ring_discard;
    memcpy(code + 14, &fn, 8);
    unsigned char *cave = cave_alloc(sizeof(code), name);
    if (!cave)
        return;
    memcpy(cave, code, sizeof(code));
    memcpy(carve, packet_carve_repl, sizeof(packet_carve_repl));
    write_call(init, cave, 2);
    printf("Patch '%s' applied at eboot.bin+0x3ea014 and +0x3ea09a (cave +0x%llx)\n", name,
           (unsigned long long)(cave - main->base));
}

/* Round 5: the particle compute outputs are carved from the Garlic frame bump arena (0xf1bcd0,
 * allocator 0x1f08f0) with 4- or 16-byte alignment, and the CPU's next carve lands right behind
 * them on the same page: shader 929b8015's output (count x 12 + 4..8 bytes, from +0x16f5d0) and
 * the particle batch memcpy'd at +0x16ba4f shared pages, causing each first CPU store to fault
 * into a readback (same for shader 5b1e2375's outputs from +0x45f4d0 and fallback +0x45f380).
 * Aligning them alone is not enough (the next carve still starts on the output's last page): each
 * of the three `call 0x1f08f0` goes through a cave that rounds the size up to whole pages and
 * aligns to a page, then tail-jumps to the allocator. Their descriptors keep the game's record
 * counts; only the carve grows (~10-20 per frame, at most a few pages each, of a 30 MiB arena).
 * Cave: add esi,0xfff; and esi,-0x1000; mov edx,0x1000; jmp 0x1f08f0.
 * ORBIS_PATCH_INFAMOUS_PARTICLE_ISOLATE=0 disables. */
/* Round 5's cave; the jump's rel32 to the allocator goes in at byte 18. */
static const unsigned char particle_cave_template[] = {
    0x81, 0xc6, 0xff, 0x0f, 0x00, 0x00, /* add esi, 0xfff */
    0x81, 0xe6, 0x00, 0xf0, 0xff, 0xff, /* and esi, 0xfffff000 */
    0xba, 0x00, 0x10, 0x00, 0x00,       /* mov edx, 0x1000 */
    0xe9, 0,    0,    0,    0,          /* jmp alloc */
};

/* Round 5 (see above): every site is checked to be a call to the frame allocator first. */
static void infamous_particle_isolate(Module *main)
{
    static const char *name = "inFamous: particle compute outputs on their own pages";
    if (patch_env_off("ORBIS_PATCH_INFAMOUS_PARTICLE_ISOLATE", name))
        return;
    static const uint32_t sites[] = {0x16f8a8, 0x45f4eb, 0x45f3b7};
    unsigned char *alloc = main->base + 0x1f08f0;
    for (size_t i = 0; i < sizeof(sites) / sizeof(sites[0]); ++i) {
        unsigned char *s = main->base + sites[i];
        if (s[0] != 0xe8 || rel32_target(s) != alloc) {
            printf("Patch '%s': eboot.bin+0x%x is not a call to the frame allocator, not applied\n",
                   name, (unsigned)sites[i]);
            return;
        }
    }
    int applied = 0;
    for (size_t i = 0; i < sizeof(sites) / sizeof(sites[0]); ++i) {
        unsigned char code[sizeof(particle_cave_template)];
        memcpy(code, particle_cave_template, sizeof(code));
        unsigned char *cave = cave_alloc(sizeof(code), name);
        if (!cave)
            break;
        const int32_t d = (int32_t)(alloc - (cave + sizeof(code)));
        memcpy(code + 18, &d, 4);
        memcpy(cave, code, sizeof(code));
        write_call(main->base + sites[i], cave, 0);
        ++applied;
    }
    printf("Patch '%s' applied at %d of 3 allocator calls\n", name, applied);
}

/* Round 6: the particle emitter record queue. The manager's active arrays [obj+0x330] (stride
 * 0xB0, 2,000 records, allocated 0x55F00) and [obj+0x338] (stride 0x50, 0x27100) are
 * double-buffered via [obj+0x310/0x318] and [obj+0x320/0x328]; the flip (0x16bfe0) selects the
 * other pair and resets the append count ([obj+0x154] = 0, +0x16c02b). Job workers then append
 * records 0..count by memcpy (+0x16dd13 / +0x16dd33); readers never go past count.
 * The GPU only reads these arrays, yet their pages end up GPU-tracked, and every first append
 * into a page faulted into a readback. At the flip the newly active buffers hold nothing anyone
 * reads: ring_discard hands their whole pages to the CPU without a download (edge pages keep the
 * normal path).
 * Hook: the 10-byte `mov dword [rdi+0x154], 0` at +0x16c02b becomes `call cave` + 5 NOPs. The
 * flip function is a leaf that never touches the stack (to its ret at +0x16c153) and keeps xmm1
 * live across the site, so the cave saves rax, rcx, rdx, rsi, rdi, r8-r11 and xmm0-15 (rbx holds
 * obj across the calls), keeps rsp 16-byte aligned for the host calls, and returns.
 * ORBIS_PATCH_INFAMOUS_QUEUE_DISCARD=0 disables. */
/* Round 6's site (mov dword [rdi+0x154], 0), replayed first in the cave. */
static const unsigned char queue_site_orig[] = {0xc7, 0x87, 0x54, 0x01, 0x00,
                                                0x00, 0x00, 0x00, 0x00, 0x00};
/* Saves rax rcx rdx rsi rdi r8-r11 rbx: the entry rsp is 0 mod 16 (the site at 8 mod 16 in a leaf,
 * plus the call), and 10 pushes keep it 0 mod 16. */
static const unsigned char queue_pushes[] = {0x50, 0x51, 0x52, 0x56, 0x57, 0x41, 0x50,
                                             0x41, 0x51, 0x41, 0x52, 0x41, 0x53, 0x53};
/* sub rsp, 0x100 / add rsp, 0x100: room for xmm0-15. */
static const unsigned char queue_sub_rsp[] = {0x48, 0x81, 0xec, 0x00, 0x01, 0x00, 0x00};
static const unsigned char queue_add_rsp[] = {0x48, 0x81, 0xc4, 0x00, 0x01, 0x00, 0x00};
/* mov rbx, rdi: obj, kept across the host calls. */
static const unsigned char queue_mov_rbx_rdi[] = {0x48, 0x89, 0xfb};
/* The pushes in reverse, then ret. */
static const unsigned char queue_pops[] = {0x5b, 0x41, 0x5b, 0x41, 0x5a, 0x41, 0x59, 0x41,
                                           0x58, 0x5f, 0x5e, 0x5a, 0x59, 0x58, 0xc3};
/* The two queue buffers ([obj + field]) and the bytes handed over, page-rounded (0x56000 /
 * 0x28000): the last page of each buffer, half its tail and half the start of the sibling queue
 * buffer allocated after it (also CPU-written, GPU-read only), kept faulting when only whole pages
 * inside the allocation were discarded. */
static const struct {
    uint32_t field, size;
} queue_buffers[] = {{0x330, 0x56000}, {0x338, 0x28000}};

/* Appends ring_discard([rbx + field], size): mov rdi, [rbx + field]; mov esi, size; movabs rax,
 * ring_discard; call rax. */
static size_t emit_discard_call(unsigned char *code, size_t n, uint32_t field, uint32_t size)
{
    const uint64_t fn_addr = (uint64_t)(uintptr_t)ring_discard;
    code[n++] = 0x48;
    code[n++] = 0x8b;
    code[n++] = 0xbb;
    n = patch_emit(code, n, &field, 4);
    code[n++] = 0xbe;
    n = patch_emit(code, n, &size, 4);
    code[n++] = 0x48;
    code[n++] = 0xb8;
    n = patch_emit(code, n, &fn_addr, 8);
    code[n++] = 0xff;
    code[n++] = 0xd0;
    return n;
}

/* Round 6 (see above): the cave replays the original instruction, saves the registers and xmm0-15,
 * hands both queue buffers to the CPU, restores and returns. */
static void infamous_queue_discard(Module *main)
{
    static const char *name = "inFamous: emitter queue buffers handed to the CPU at the flip";
    if (patch_env_off("ORBIS_PATCH_INFAMOUS_QUEUE_DISCARD", name))
        return;
    unsigned char *site = main->base + 0x16c02b;
    if (memcmp(site, queue_site_orig, sizeof(queue_site_orig)) != 0) {
        printf("Patch '%s': eboot.bin+0x16c02b is not mov dword [rdi+0x154], 0, not applied\n",
               name);
        return;
    }
    unsigned char code[512];
    size_t n = 0;
    n = patch_emit(code, n, queue_site_orig, sizeof(queue_site_orig));
    n = patch_emit(code, n, queue_pushes, sizeof(queue_pushes));
    n = patch_emit(code, n, queue_sub_rsp, sizeof(queue_sub_rsp));
    for (int r = 0; r < 16; ++r)
        n = patch_emit_xmm(code, n, 1, r);
    n = patch_emit(code, n, queue_mov_rbx_rdi, sizeof(queue_mov_rbx_rdi));
    for (int b = 0; b < 2; ++b)
        n = emit_discard_call(code, n, queue_buffers[b].field, queue_buffers[b].size);
    for (int r = 0; r < 16; ++r)
        n = patch_emit_xmm(code, n, 0, r);
    n = patch_emit(code, n, queue_add_rsp, sizeof(queue_add_rsp));
    n = patch_emit(code, n, queue_pops, sizeof(queue_pops));
    unsigned char *cave = cave_alloc(n, name);
    if (!cave)
        return;
    memcpy(cave, code, n);
    write_call(site, cave, 5);
    printf("Patch '%s' applied at eboot.bin+0x16c02b (cave %zu bytes)\n", name, n);
}

/* Debug only (2026-11-11): ORBIS_ISS_NOP_CALLS=<hex offset>[,<hex offset>...] replaces the 5-byte
 * `call rel32` at each eboot offset with nops, to find which call site emits a set of draws (the
 * frame map, ORBIS_DRAW_CENSUS=2, shows what disappears). Only for calls whose result is unused. */
static void infamous_nop_calls(Module *main)
{
    const char *e = getenv("ORBIS_ISS_NOP_CALLS");
    if (!e || !*e)
        return;
    while (*e) {
        char *end = NULL;
        const unsigned long long off = strtoull(e, &end, 16);
        if (end == e)
            break;
        unsigned char *site = main->base + off;
        if (site[0] == 0xe8) {
            memset(site, 0x90, 5);
            printf("Debug: call at eboot.bin+0x%llx replaced with nops (ORBIS_ISS_NOP_CALLS)\n",
                   off);
        } else {
            printf("Debug: eboot.bin+0x%llx is not a call (byte %02x), left alone\n", off, site[0]);
        }
        e = end;
        while (*e == ',' || *e == ' ')
            ++e;
    }
}

/* Particle shadow (ORBIS_PARTICLE_SHADOW=1, src/gpu/particle_shadow.h): step 1, no change to
 * what the game does.
 *  - +0x3f04dc `mov [r12+0xf0], rax` (8 bytes): the frame's particle record is carved; r12 is the
 *    system, rax the record, r13d the frame's spawn count (set at +0x3f038b, callee-saved across
 *    the calls in between). The cave replays the store and registers the record.
 *  - +0x3f3f02 `mov rcx, [r15+0xe8]` (7 bytes), right after the live-count load at +0x3f3eff:
 *    eax is what the game read, r15 the system. The cave reports it (diagnostic: the shadow's copy
 *    should agree) and replays the load.
 * Caves: push rbp; mov rbp, rsp; the nine volatile GPRs; rsp aligned down to 16; xmm0-15 saved (the
 * host function is System V: every xmm is volatile); call; restore; pop; ret. */
#include "gpu/particle_shadow.h"

static ORBIS_ABI void ps_note_record(uint64_t obj, uint64_t record, uint32_t spawns)
{
    orbisgpu_ps_note_record(obj, record, spawns);
}

static ORBIS_ABI void ps_check_read(uint64_t obj, uint32_t value)
{
    orbisgpu_ps_check_read(obj, value);
}

/* push rbp; mov rbp, rsp; push rax rcx rdx rsi rdi r8 r9 r10 r11; and rsp, -16; sub rsp, 0x100 */
static const unsigned char ps_enter[] = {0x55, 0x48, 0x89, 0xe5, 0x50, 0x51, 0x52, 0x56, 0x57,
                                         0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53, 0x48,
                                         0x83, 0xe4, 0xf0, 0x48, 0x81, 0xec, 0x00, 0x01, 0x00, 0x00};
/* lea rsp, [rbp - 0x48]; pop r11 r10 r9 r8 rdi rsi rdx rcx rax; pop rbp */
static const unsigned char ps_leave[] = {0x48, 0x8d, 0x65, 0xb8, 0x41, 0x5b, 0x41, 0x5a, 0x41,
                                         0x59, 0x41, 0x58, 0x5f, 0x5e, 0x5a, 0x59, 0x58, 0x5d};

/* Cave: [before] + enter + args + call fn + [post] + leave + [after] + ret. `post` runs with the
 * host function's result in rax and the saved registers at [rbp - 8] (rax) ... [rbp - 0x48]. */
static unsigned char *ps_build_cave_post(const char *name, const unsigned char *before,
                                         size_t nbefore, const unsigned char *args, size_t nargs,
                                         void *fn, const unsigned char *post, size_t npost,
                                         const unsigned char *after, size_t nafter);
static unsigned char *ps_build_cave(const char *name, const unsigned char *before, size_t nbefore,
                                    const unsigned char *args, size_t nargs, void *fn,
                                    const unsigned char *after, size_t nafter)
{
    return ps_build_cave_post(name, before, nbefore, args, nargs, fn, NULL, 0, after, nafter);
}
static unsigned char *ps_build_cave_post(const char *name, const unsigned char *before,
                                         size_t nbefore, const unsigned char *args, size_t nargs,
                                         void *fn, const unsigned char *post, size_t npost,
                                         const unsigned char *after, size_t nafter)
{
    unsigned char code[512];
    size_t n = 0;
    n = patch_emit(code, n, before, nbefore);
    n = patch_emit(code, n, ps_enter, sizeof(ps_enter));
    for (int r = 0; r < 16; ++r)
        n = patch_emit_xmm(code, n, 1, r);
    n = patch_emit(code, n, args, nargs);
    const uint64_t fn_addr = (uint64_t)(uintptr_t)fn;
    code[n++] = 0x48; /* movabs rax, fn */
    code[n++] = 0xb8;
    n = patch_emit(code, n, &fn_addr, 8);
    code[n++] = 0xff; /* call rax */
    code[n++] = 0xd0;
    n = patch_emit(code, n, post, npost);
    for (int r = 0; r < 16; ++r)
        n = patch_emit_xmm(code, n, 0, r);
    n = patch_emit(code, n, ps_leave, sizeof(ps_leave));
    n = patch_emit(code, n, after, nafter);
    code[n++] = 0xc3;
    unsigned char *cave = cave_alloc(n, name);
    if (cave)
        memcpy(cave, code, n);
    return cave;
}

static const unsigned char ps_carve_site[] = {0x49, 0x89, 0x84, 0x24, 0xf0, 0x00, 0x00, 0x00};
/* mov rdi, r12; mov rsi, rax; mov edx, r13d */
static const unsigned char ps_carve_args[] = {0x4c, 0x89, 0xe7, 0x48, 0x89, 0xc6, 0x44, 0x89, 0xea};
static const unsigned char ps_read_site[] = {0x49, 0x8b, 0x8f, 0xe8, 0x00, 0x00, 0x00};
/* mov rdi, r15; mov esi, eax */
static const unsigned char ps_read_args[] = {0x4c, 0x89, 0xff, 0x89, 0xc6};

/* Level 2 (step 2 + 3):
 *  - +0x3f3eff `mov eax, [rax+4]; mov rcx, [r15+0xe8]; mov [rcx+8], eax` (13 bytes): the live-count
 *    read of last frame's record (rax; r15 the system) and its copy into the system's constant
 *    block. The cave asks the shadow for an upper bound instead (no GPU data touched; 0xffffffff:
 *    unknown record, then the original load), stores it in rax's saved slot, and replays the copy.
 *  - +0x3f02ad `mov [r12+0xf8], rcx` (8 bytes): the frame's B out was carved (rcx; rdx = its size,
 *    stride x total, from +0x3f0249). The cave replays the store and registers the zero-fill. */
static ORBIS_ABI uint32_t ps_bound(uint64_t obj, uint64_t record)
{
    return orbisgpu_ps_bound(obj, record);
}

static ORBIS_ABI void ps_note_bout(uint64_t obj, uint64_t va, uint32_t size)
{
    orbisgpu_ps_note_bout(obj, va, size);
}

static const unsigned char ps_live_site[] = {0x8b, 0x40, 0x04, 0x49, 0x8b, 0x8f, 0xe8,
                                             0x00, 0x00, 0x00, 0x89, 0x41, 0x08};
/* mov rdi, r15; mov rsi, rax */
static const unsigned char ps_live_args[] = {0x4c, 0x89, 0xff, 0x48, 0x89, 0xc6};
/* cmp eax, -1; jne +7; mov rax, [rbp-8] (record); mov eax, [rax+4]; mov [rbp-8], rax */
static const unsigned char ps_live_post[] = {0x83, 0xf8, 0xff, 0x75, 0x07, 0x48, 0x8b, 0x45, 0xf8,
                                             0x8b, 0x40, 0x04, 0x48, 0x89, 0x45, 0xf8};
/* mov rcx, [r15+0xe8]; mov [rcx+8], eax */
static const unsigned char ps_live_after[] = {0x49, 0x8b, 0x8f, 0xe8, 0x00, 0x00, 0x00,
                                              0x89, 0x41, 0x08};
static const unsigned char ps_bout_site[] = {0x49, 0x89, 0x8c, 0x24, 0xf8, 0x00, 0x00, 0x00};
/* mov rdi, r12; mov rsi, rcx; mov edx, edx */
static const unsigned char ps_bout_args[] = {0x4c, 0x89, 0xe7, 0x48, 0x89, 0xce, 0x89, 0xd2};

/* Level 2, child emitters: the parent's count as children use it (orbisgpu_ps_parent_count).
 *  - +0x3effe3 `mov rax, [rcx+0xe8]; mov r14d, [rax+8]` (11 bytes; rcx the parent): the cave
 *    returns the count in rax's saved slot, then `mov r14d, eax` (rax was dead afterwards).
 *  - +0x3f7010 `mov rcx, [rdx+0xe8]; mov ecx, [rcx+8]` (10 bytes; rdx the parent): the count goes
 *    into rcx's saved slot. */
static ORBIS_ABI uint32_t ps_parent_count_s1(uint64_t parent)
{
    return orbisgpu_ps_parent_count_site(parent, 1);
}
static ORBIS_ABI uint32_t ps_parent_count_s2(uint64_t parent)
{
    return orbisgpu_ps_parent_count_site(parent, 2);
}
static ORBIS_ABI uint32_t ps_parent_count_s3(uint64_t parent)
{
    return orbisgpu_ps_parent_count_site(parent, 3);
}
static ORBIS_ABI uint32_t ps_parent_count_s4(uint64_t parent)
{
    return orbisgpu_ps_parent_count_site(parent, 4);
}
static const unsigned char ps_child1_site[] = {0x48, 0x8b, 0x81, 0xe8, 0x00, 0x00, 0x00,
                                               0x44, 0x8b, 0x70, 0x08};
static const unsigned char ps_child1_args[] = {0x48, 0x89, 0xcf};             /* mov rdi, rcx */
static const unsigned char ps_child1_post[] = {0x48, 0x89, 0x45, 0xf8};       /* mov [rbp-8], rax */
static const unsigned char ps_child1_after[] = {0x41, 0x89, 0xc6};            /* mov r14d, eax */
static const unsigned char ps_child2_site[] = {0x48, 0x8b, 0x8a, 0xe8, 0x00, 0x00, 0x00,
                                               0x8b, 0x49, 0x08};
static const unsigned char ps_child2_args[] = {0x48, 0x89, 0xd7};             /* mov rdi, rdx */
static const unsigned char ps_child2_post[] = {0x48, 0x89, 0x45, 0xf0};       /* mov [rbp-0x10], rax */
/* +0x3f3cbb: same bytes and registers as +0x3f7010 (parent in rdx, count to ecx).
 * +0x3f3cca `mov rax, [rcx+0xe8]; mov ecx, [rax+8]` (10 bytes; parent in rcx; then x / count): the
 * cave replays the first load (rax keeps the constant block), the count goes to rcx's slot. */
static const unsigned char ps_child4_site[] = {0x48, 0x8b, 0x81, 0xe8, 0x00, 0x00, 0x00,
                                               0x8b, 0x48, 0x08};
static const unsigned char ps_child4_before[] = {0x48, 0x8b, 0x81, 0xe8, 0x00, 0x00, 0x00};
static const unsigned char ps_child4_args[] = {0x48, 0x89, 0xcf};             /* mov rdi, rcx */

/* Shared trampoline (2026-12-03: the per-site caves above carry their own register/xmm saves,
 * ~330 bytes each, and filled the cave area). Contract: arguments in rdi/rsi/rdx, the host
 * function in r11; every other volatile GPR and xmm0-15 survive; the result comes back in rax.
 *   push rbp; mov rbp, rsp; push rcx rdx rsi rdi r8 r9 r10 r11; and rsp, -16; sub rsp, 0x100;
 *   xmm saves; call r11; xmm loads; lea rsp, [rbp-0x40]; pop r11 r10 r9 r8 rdi rsi rdx rcx;
 *   pop rbp; ret */
static unsigned char *ps_tramp;

static unsigned char *ps_build_tramp(const char *name)
{
    static const unsigned char head[] = {0x55, 0x48, 0x89, 0xe5, 0x51, 0x52, 0x56, 0x57, 0x41,
                                         0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53, 0x48, 0x83,
                                         0xe4, 0xf0, 0x48, 0x81, 0xec, 0x00, 0x01, 0x00, 0x00};
    static const unsigned char tail[] = {0x48, 0x8d, 0x65, 0xc0, 0x41, 0x5b, 0x41, 0x5a, 0x41,
                                         0x59, 0x41, 0x58, 0x5f, 0x5e, 0x5a, 0x59, 0x5d, 0xc3};
    unsigned char code[512];
    size_t n = 0;
    n = patch_emit(code, n, head, sizeof(head));
    for (int r = 0; r < 16; ++r)
        n = patch_emit_xmm(code, n, 1, r);
    code[n++] = 0x41; /* call r11 */
    code[n++] = 0xff;
    code[n++] = 0xd3;
    for (int r = 0; r < 16; ++r)
        n = patch_emit_xmm(code, n, 0, r);
    n = patch_emit(code, n, tail, sizeof(tail));
    unsigned char *t = cave_alloc(n, name);
    if (t)
        memcpy(t, code, n);
    return t;
}

/* Site cave: [pre] + movabs r11, fn + call ps_tramp + [post] + ret. `pre` saves what it clobbers
 * and loads the arguments; `post` restores and applies rax (the result). */
static unsigned char *ps_build_site(const char *name, const unsigned char *pre, size_t npre,
                                    void *fn, const unsigned char *post, size_t npost)
{
    unsigned char code[256];
    size_t n = 0;
    n = patch_emit(code, n, pre, npre);
    const uint64_t fn_addr = (uint64_t)(uintptr_t)fn;
    code[n++] = 0x49; /* movabs r11, fn */
    code[n++] = 0xbb;
    n = patch_emit(code, n, &fn_addr, 8);
    const size_t call_at = n;
    code[n++] = 0xe8; /* call rel32 ps_tramp (patched below) */
    n += 4;
    n = patch_emit(code, n, post, npost);
    code[n++] = 0xc3;
    unsigned char *cave = cave_alloc(n, name);
    if (!cave)
        return NULL;
    const int32_t rel = (int32_t)(ps_tramp - (cave + call_at + 5));
    memcpy(code + call_at + 1, &rel, 4);
    memcpy(cave, code, n);
    return cave;
}

/* Site caves for level 2 (ps_build_site). Pushes/pops keep the game's registers. */
/* +0x3f04dc carve: replay the store; save rax rdi rsi rdx r11; rdi=r12, rsi=rax, edx=r13d */
static const unsigned char ps2_carve_pre[] = {0x49, 0x89, 0x84, 0x24, 0xf0, 0x00, 0x00, 0x00,
                                              0x50, 0x57, 0x56, 0x52, 0x41, 0x53,
                                              0x4c, 0x89, 0xe7, 0x48, 0x89, 0xc6, 0x44, 0x89, 0xea};
static const unsigned char ps2_carve_post[] = {0x41, 0x5b, 0x5a, 0x5e, 0x5f, 0x58};
/* +0x3f02ad B out: replay the store; save rax rdi rsi rdx r11; rdi=r12, rsi=rcx, edx=edx */
static const unsigned char ps2_bout_pre[] = {0x49, 0x89, 0x8c, 0x24, 0xf8, 0x00, 0x00, 0x00,
                                             0x50, 0x57, 0x56, 0x52, 0x41, 0x53,
                                             0x4c, 0x89, 0xe7, 0x48, 0x89, 0xce, 0x89, 0xd2};
/* +0x3f3eff live count: push rax (record) rdi rsi r11; rdi=r15, rsi=rax; after: pop r11 rsi rdi;
 * cmp eax,-1; jne +7; mov rax,[rsp]; mov eax,[rax+4]; add rsp,8; mov rcx,[r15+0xe8];
 * mov [rcx+8],eax */
static const unsigned char ps2_live_pre[] = {0x50, 0x57, 0x56, 0x41, 0x53,
                                             0x4c, 0x89, 0xff, 0x48, 0x89, 0xc6};
static const unsigned char ps2_live_post[] = {0x41, 0x5b, 0x5e, 0x5f, 0x83, 0xf8, 0xff, 0x75,
                                              0x07, 0x48, 0x8b, 0x04, 0x24, 0x8b, 0x40, 0x04,
                                              0x48, 0x83, 0xc4, 0x08, 0x49, 0x8b, 0x8f, 0xe8,
                                              0x00, 0x00, 0x00, 0x89, 0x41, 0x08};
/* +0x3effe3 child (parent rcx -> r14d; rax dead): save rdi r11; rdi=rcx; after: pop; r14d=eax */
static const unsigned char ps2_child1_pre[] = {0x57, 0x41, 0x53, 0x48, 0x89, 0xcf};
static const unsigned char ps2_child1_post[] = {0x41, 0x5b, 0x5f, 0x41, 0x89, 0xc6};
/* +0x3f7010 / +0x3f3cbb child (parent rdx -> ecx): save rax rdi r11; rdi=rdx; ecx=eax; pop rax */
static const unsigned char ps2_child2_pre[] = {0x50, 0x57, 0x41, 0x53, 0x48, 0x89, 0xd7};
static const unsigned char ps2_child2_post[] = {0x41, 0x5b, 0x5f, 0x89, 0xc1, 0x58};
/* +0x3f3cca child (parent rcx -> ecx; rax = parent's constant block): mov rax,[rcx+0xe8]; save
 * rax rdi r11; rdi=rcx; after: pop r11 rdi; ecx=eax; pop rax */
static const unsigned char ps2_child4_pre[] = {0x48, 0x8b, 0x81, 0xe8, 0x00, 0x00, 0x00,
                                               0x50, 0x57, 0x41, 0x53, 0x48, 0x89, 0xcf};

static void infamous_particle_shadow(Module *main)
{
    static const char *name = "inFamous: particle shadow (records copied to the host)";
    const int level = orbisgpu_ps_enabled();
    if (!level)
        return;
    unsigned char *carve = main->base + 0x3f04dc, *read = main->base + 0x3f3f02;
    unsigned char *live = main->base + 0x3f3eff, *bout = main->base + 0x3f02ad;
    if (memcmp(carve, ps_carve_site, sizeof(ps_carve_site)) ||
        memcmp(read, ps_read_site, sizeof(ps_read_site)) ||
        memcmp(live, ps_live_site, sizeof(ps_live_site)) ||
        memcmp(bout, ps_bout_site, sizeof(ps_bout_site))) {
        printf("Patch '%s': unexpected bytes, not applied\n", name);
        return;
    }
    if (level < 2) {
        unsigned char *c1 = ps_build_cave(name, ps_carve_site, sizeof(ps_carve_site), ps_carve_args,
                                          sizeof(ps_carve_args), (void *)ps_note_record, NULL, 0);
        unsigned char *c2 = ps_build_cave(name, NULL, 0, ps_read_args, sizeof(ps_read_args),
                                          (void *)ps_check_read, ps_read_site, sizeof(ps_read_site));
        if (!c1 || !c2)
            return;
        write_call(carve, c1, 3);
        write_call(read, c2, 2);
        printf("Patch '%s' applied at eboot.bin+0x3f04dc and +0x3f3f02 (level 1: diagnostic)\n",
               name);
        return;
    }
    /* Level 2: one shared trampoline, small site caves. */
    const char *child_env = getenv("ORBIS_PS_CHILD"); /* ORBIS_PS_CHILD=0: child readers alone */
    const int child_on = !(child_env && child_env[0] == '0');
    unsigned char *child1 = main->base + 0x3effe3, *child2 = main->base + 0x3f7010;
    unsigned char *child3 = main->base + 0x3f3cbb, *child4 = main->base + 0x3f3cca;
    if (child_on && (memcmp(child1, ps_child1_site, sizeof(ps_child1_site)) ||
                     memcmp(child2, ps_child2_site, sizeof(ps_child2_site)) ||
                     memcmp(child3, ps_child2_site, sizeof(ps_child2_site)) ||
                     memcmp(child4, ps_child4_site, sizeof(ps_child4_site)))) {
        printf("Patch '%s': child emitter sites: unexpected bytes, not applied\n", name);
        return;
    }
    ps_tramp = ps_build_tramp(name);
    if (!ps_tramp)
        return;
    unsigned char *s_carve = ps_build_site(name, ps2_carve_pre, sizeof(ps2_carve_pre),
                                           (void *)ps_note_record, ps2_carve_post,
                                           sizeof(ps2_carve_post));
    unsigned char *s_bout = ps_build_site(name, ps2_bout_pre, sizeof(ps2_bout_pre),
                                          (void *)ps_note_bout, ps2_carve_post,
                                          sizeof(ps2_carve_post));
    unsigned char *s_live = ps_build_site(name, ps2_live_pre, sizeof(ps2_live_pre),
                                          (void *)ps_bound, ps2_live_post, sizeof(ps2_live_post));
    if (!s_carve || !s_bout || !s_live)
        return;
    /* The fallback `mov eax, [rax+4]` (after `mov rax, [rsp]`): its module offset, for
     * ORBIS_UMM_STALE_EXCLUDE when ORBIS_PS_EXACT=1 makes every read take it. */
    for (int k = 0; k < 120; ++k) {
        static const unsigned char pat[] = {0x48, 0x8b, 0x04, 0x24, 0x8b, 0x40, 0x04};
        if (!memcmp(s_live + k, pat, sizeof(pat))) {
            printf("Patch '%s': live-count fallback load at eboot.bin+0x%llx\n", name,
                   (unsigned long long)(s_live + k + 4 - main->base));
            break;
        }
    }
    unsigned char *s_c1 = NULL, *s_c2 = NULL, *s_c3 = NULL, *s_c4 = NULL;
    if (child_on) {
        s_c1 = ps_build_site(name, ps2_child1_pre, sizeof(ps2_child1_pre), (void *)ps_parent_count_s1,
                             ps2_child1_post, sizeof(ps2_child1_post));
        s_c2 = ps_build_site(name, ps2_child2_pre, sizeof(ps2_child2_pre), (void *)ps_parent_count_s2,
                             ps2_child2_post, sizeof(ps2_child2_post));
        s_c3 = ps_build_site(name, ps2_child2_pre, sizeof(ps2_child2_pre), (void *)ps_parent_count_s3,
                             ps2_child2_post, sizeof(ps2_child2_post));
        s_c4 = ps_build_site(name, ps2_child4_pre, sizeof(ps2_child4_pre), (void *)ps_parent_count_s4,
                             ps2_child2_post, sizeof(ps2_child2_post));
        if (!s_c1 || !s_c2 || !s_c3 || !s_c4)
            return;
    }
    write_call(carve, s_carve, 3);
    write_call(bout, s_bout, 3);
    write_call(live, s_live, 8);
    printf("Patch '%s' applied at eboot.bin+0x3f04dc, +0x3f3eff (live count -> upper bound) and "
           "+0x3f02ad (B out registered) (level 2, shared trampoline)\n",
           name);
    if (!child_on) {
        printf("Patch '%s': child emitter parent counts off (ORBIS_PS_CHILD=0)\n", name);
        return;
    }
    write_call(child1, s_c1, 6);
    write_call(child2, s_c2, 5);
    write_call(child3, s_c3, 5);
    write_call(child4, s_c4, 5);
    printf("Patch '%s': child emitters' parent counts at eboot.bin+0x3effe3, +0x3f7010, +0x3f3cbb "
           "and +0x3f3cca\n",
           name);
}

/* Applies inFamous' patches (the debug nops first). */
static void infamous_apply(Module *main, const char *title_id)
{
    (void)title_id;
    infamous_nop_calls(main);
    infamous_uav_isolate(main);
    infamous_uav_isolate2(main);
    infamous_packet_discard(main);
    infamous_particle_isolate(main);
    infamous_queue_discard(main);
    infamous_particle_shadow(main);
    /* 2026-12-04, A/B (ORBIS_PS_NO_BBOX=1): the per-system bbox job FUN_003fed00 copies stride x
     * live bytes of the GPU particle buffer to CPU memory every frame. With true counts (particle
     * shadow) that is real GPU data, so the game thread waits for readbacks; with the stale 0 it
     * copied nothing. The 2026-12-03 live test (ret at +0x3fed00, wait mode) changed nothing
     * visible on the dash. Entry `push rbp; mov rbp, rsp` -> `xor eax, eax; ret`. */
    {
        const char *e = getenv("ORBIS_PS_NO_BBOX");
        if (e && e[0] == '1') {
            static const Site bbox_site[] = {
                {0x3fed00, {0x55, 0x48, 0x89, 0xe5}, {0x31, 0xc0, 0xc3, 0xe5}, 4},
            };
            apply_sites(main, "inFamous: particle bbox job off (ORBIS_PS_NO_BBOX)", bbox_site, 1);
        }
    }
}

/* inFamous Second Son's module. */
const GamePatchModule infamous_patch_module = {
    "CUSA00004",
    "inFamous Second Son",
    infamous_apply,
    NULL,
};
