// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Ghost of Tsushima (CUSA13323, v2.24): game patches.
 *
 * Animation output null check:
 * The add / bind job (eboot+0xc19b60) adds 48-byte entries to a table ([ctx+0xf348]) with their
 * output object (+0x28) still 0; its last worker ("last one out", lock dec [ctx+0xf2f0]) binds the
 * objects afterwards (eboot+0xc1c611). The animation job (eboot+0xc1cf30) is kicked by the frame
 * function (eboot+0xd822b0) right after the add / bind jobs and waits only for the 0x107c800 batch,
 * not for the bind pass: the order holds on a PS4 by job timing alone. On our scheduling the
 * animation sometimes meets unbound entries and writes through the null output object (guest
 * fault at eboot+0xc1d3d3, `vmovss [r8+0x168], xmm0`; also `mov [r8+0x15c], rbx` at +0xc1d311).
 * The patch adds `test r8, r8; je` after the load of the output object (eboot+0xc1d1c4), jumping
 * to where the code goes when the entry has nothing to write (+0xc1d1f0): an entry bound late is
 * animated from the next frame on. The 35 bytes from +0xc1d1cd to +0xc1d1f0 (two tests, two jumps,
 * 14 bytes of alignment padding) are rewritten in place; no code jumps into them (checked against
 * every jump and call target in the executable). ORBIS_PATCH_GOT_ANIM_NULL=0 disables. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "loader/patch_engine.h"
#include "games/got/got_write_signals.h"
#include "runtime/runtime.h"

/* eboot+0xc1d1a3 .. +0xc1d1f0 (77 bytes): from `mov edi, [r10+rcx+0x14]` to the end of the padding;
 * the bytes from +0x2a (eboot+0xc1d1cd) on are rewritten. */
static const unsigned char anim_block[] = {
    0x41, 0x8b, 0x7c, 0x0a, 0x14,       /* mov  edi, [r10+rcx+0x14] */
    0xf7, 0xc7, 0x80, 0x01, 0x00, 0x00, /* test edi, 0x180 */
    0x74, 0x40,                         /* je   +0xc1d1f0 */
    0x49, 0x8b, 0x44, 0x0a, 0x08,       /* mov  rax, [r10+rcx+8] */
    0x48, 0x8b, 0x40, 0x08,             /* mov  rax, [rax+8] */
    0x48, 0x8b, 0x50, 0x28,             /* mov  rdx, [rax+0x28] */
    0x8b, 0x72, 0x40,                   /* mov  esi, [rdx+0x40] */
    0x85, 0xf6,                         /* test esi, esi */
    0x7e, 0x2c,                         /* jle  +0xc1d1f0 */
    0x4d, 0x8b, 0x44, 0x0a, 0x28,       /* mov  r8, [r10+rcx+0x28] (output object) */
    0x4c, 0x8b, 0x48, 0x48,             /* mov  r9, [rax+0x48] */
    0xf7, 0xc7, 0x00, 0x01, 0x00, 0x00, /* +0x2a: test edi, 0x100 */
    0x0f, 0x85, 0xf8, 0x00, 0x00, 0x00, /* jne  +0xc1d2d1 */
    0x40, 0x84, 0xff,                   /* test dil, dil */
    0x0f, 0x88, 0xb8, 0x01, 0x00, 0x00, /* js   +0xc1d39a */
    0x66, 0x66, 0x66, 0x66, 0x66, 0x2e, 0x0f,
    0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, /* padding */
};
/* What the bytes from +0x2a become: the null test first, then the two tests with their jumps
 * re-aimed, and a 9-byte nop. */
static const unsigned char anim_replacement[] = {
    0x4d, 0x85, 0xc0,                                     /* test r8, r8 */
    0x74, 0x1e,                                           /* je   +0xc1d1f0 */
    0xf7, 0xc7, 0x00, 0x01, 0x00, 0x00,                   /* test edi, 0x100 */
    0x0f, 0x85, 0xf3, 0x00, 0x00, 0x00,                   /* jne  +0xc1d2d1 */
    0x40, 0x84, 0xff,                                     /* test dil, dil */
    0x0f, 0x88, 0xb3, 0x01, 0x00, 0x00,                   /* js   +0xc1d39a */
    0x66, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, /* 9-byte nop */
};
/* Where the rewritten bytes start in the block. */
enum {
    ANIM_AT = 0x2a
};
_Static_assert(sizeof(anim_block) == 77, "block covers eboot+0xc1d1a3..0xc1d1f0");
_Static_assert(sizeof(anim_replacement) == sizeof(anim_block) - ANIM_AT,
               "replacement fills to 0xc1d1f0");

/* The animation output null check (see the file comment). */
static void got_anim_null_check(Module *main)
{
    static const char *name =
        "Ghost of Tsushima: animation job skips entries without an output object";
    if (patch_env_off("ORBIS_PATCH_GOT_ANIM_NULL", name))
        return;
    unsigned char *site = exec_find_unique(main, anim_block, sizeof(anim_block), name);
    if (!site)
        return;
    memcpy(site + ANIM_AT, anim_replacement, sizeof(anim_replacement));
    printf("Patch '%s' applied at eboot.bin+0x%llx\n", name,
           (unsigned long long)(site + ANIM_AT - main->base));
}

/* ProxySetSync releases Gate 2 at most once per frame (2026-11-14, the menu / gameplay freeze).
 * ProxySetSync (eboot+0xc19440, this = rbx = 0x20ce3d0) loops: wait for a compute pipe 6 interrupt;
 * spin until cull_label[this+0x1f34] >= this+0x1f30 (a per-frame target, 0x1d, 0x1f, 0x20c, ...);
 * release Gate 2 (eboot+0x20dd630, FUN_0087e2a0 at +0xc19470). The frame arms Gate 2 once per frame
 * (lock inc at +0xd85d90) and resets it at the frame start (+0x87e11a). Every pipe 6 interrupt wakes
 * the thread, also those of the other pipe 6 queues (the flag-waiting compute job's RELEASE_MEMs);
 * when this frame's cull is already done, a woken thread releases again. Write watch on Gate 2
 * (run 025316): releases before the frame's arm and a second release drove the counter to -1, -2,
 * -3, -4; it never reached 0 again, the gate stayed shut and the main thread waited for ever
 * (eboot+0x7809c0). More interrupts (ORBIS_ASC_IRQ_EVERY, ORBIS_EQUEUE_GPU_COUNT) froze more often.
 *
 * History: 15:00 "release only while [gate+4] > 0"; 22:30 wait for the arm; 22:36 "only if
 * cull_count != 0" — all froze. Measured: a frame with no cull opens Gate 2 itself, and our
 * ProxySetSync also wakes on other pipe 6 queues' interrupts (on a PS4 each wake is one cull
 * completion; the game's loop has no guard against a second wake). Releases are now accounted (the
 * two hooks below). 2026-11-15: run 231137 froze with a frame owing its release (all gates armed,
 * cull_count 22): a completion whose label equalled the last counted one would be dropped as
 * "stray". Now an unchanged label is still counted when a frame is owed (balance < 0); it is skipped
 * only when no frame waits. Releases still never exceed the frames that owe one (no -1).
 * ORBIS_PATCH_GOT_PROXYSET_ONCE=0 disables. */

/* eboot+0xc19463 .. +0xc194a0 (61 bytes): ProxySetSync's loop head; the hook site is the 8-byte
 * `mov rdi, r14; call 0x87e2a0` at byte 13. */
static const unsigned char proxy_block[] = {
    0x4c, 0x8d, 0x2d, 0x4e, 0xd7, 0x49, 0x01, /* lea r13, [rip+...] */
    0xeb, 0x0c,                               /* jmp +0xc19478 */
    0x0f, 0x1f, 0x40, 0x00,                   /* nop */
    0x4c, 0x89, 0xf7,                         /* +0xc19470: mov rdi, r14 (Gate 2) */
    0xe8, 0x28, 0x4e, 0xc6, 0xff,             /* call 0x87e2a0 (release) */
    0xc7, 0x45, 0xd4, 0x00, 0x00, 0x00, 0x00, /* mov dword [rbp-0x2c], 0 */
    0x4c, 0x89, 0xfe,                         /* mov rsi, r15 */
    0xba, 0x01, 0x00, 0x00, 0x00,             /* mov edx, 1 */
    0x4c, 0x89, 0xe1,                         /* mov rcx, r12 */
    0x45, 0x31, 0xc0,                         /* xor r8d, r8d */
    0x48, 0x8b, 0xbb, 0x20, 0xf4, 0x00, 0x00, /* mov rdi, [rbx+0xf420] */
    0xe8, 0x27, 0xfe, 0x50, 0x00,             /* call sceKernelWaitEqueue */
    0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00, /* nop */
};
enum {
    PROXY_SITE = 13,
    PROXY_SITE_SIZE = 8
};
_Static_assert(sizeof(proxy_block) == 61, "block covers eboot+0xc19463..0xc194a0");

/* The frame's own rule (eboot+0xd860a2, in the frame function right after it arms the gates):
 * `cmp dword [cull_count], 0; jne; lea rdi, Gate 2; call release`: a frame with no cull kicked
 * opens Gate 2 itself, otherwise ProxySetSync opens it when the cull's label arrives. cull_count
 * (eboot+0x20dd6c0) can be reset (+0x77c250) before that cull completes (run 223626: Gate 2 armed,
 * cull_count 0, frozen), so it cannot be read later. The hook replaces cmp + jne + lea + call (21
 * bytes, up to the Gate 1 release). */
static const unsigned char frame_check[] = {
    0x83, 0x3d, 0x17, 0x76, 0x35, 0x01, 0x00, /* cmp dword [rip+..] (cull_count), 0 */
    0x75, 0x0c,                               /* jne +0xd860b7 */
    0x48, 0x8d, 0x3d, 0x7e, 0x75, 0x35, 0x01, /* lea rdi, [Gate 2] */
    0xe8, 0xe9, 0x81, 0xaf, 0xff,             /* call 0x87e2a0 (release) */
    0x48, 0x8d, 0x3d, 0x2a, 0x75, 0x35, 0x01, /* lea rdi, [Gate 1] */
    0xe8, 0xdd, 0x81, 0xaf, 0xff,             /* call 0x87e2a0 */
};
enum {
    FRAME_SITE_SIZE = 21
};

/* ProxySetSync's hook (site eboot+0xc19470; rax = the cull label just read, >= target): a wake
 * counts as a completion when the label differs from the last counted one, or when a frame is owed
 * (balance < 0); a counted completion adds 1 to the balance and releases Gate 2 if a frame was
 * waiting for it (balance was < 0). rcx, rdi, rax are free (the original call clobbers them).
 * &state goes in at byte 2, the release function at 44. */
static const unsigned char proxy_hook_template[] = {
    0x48, 0xb9,    0,    0,    0,    0, 0, 0, 0, 0, /*  0: movabs rcx, &state */
    0x48, 0x3b,    0x01,                            /* 10: cmp rax, [rcx]  (last label) */
    0x75, 22 - 15,                                  /* 13: jne counted (new completion) */
    0x8b, 0x51,    0x08,                            /* 15: mov edx, [rcx+8] (balance) */
    0x85, 0xd2,                                     /* 18: test edx, edx */
    0x7d, 54 - 22,                                  /* 20: jge skip (stray, nobody waits) */
    0x48, 0x89,    0x01,                            /* 22: counted: mov [rcx], rax */
    0xb8, 0x01,    0x00, 0x00, 0x00,                /* 25: mov eax, 1 */
    0xf0, 0x0f,    0xc1, 0x41, 0x08,                /* 30: lock xadd [rcx+8], eax (balance) */
    0x85, 0xc0,                                     /* 35: test eax, eax */
    0x7d, 54 - 39,                                  /* 37: jge skip (no frame owed yet) */
    0x4c, 0x89,    0xf7,                            /* 39: mov rdi, r14 (Gate 2) */
    0x48, 0xb8,    0,    0,    0,    0, 0, 0, 0, 0, /* 42: movabs rax, release */
    0xff, 0xe0,                                     /* 52: jmp rax (returns to the site) */
    0xc3,                                           /* 54: skip: ret */
};
_Static_assert(sizeof(proxy_hook_template) == 55, "ProxySetSync hook layout");

/* The frame's hook (site eboot+0xd860a2, replaces cmp/jne/lea/call; continues at the Gate 1
 * release): cull_count == 0 -> release Gate 2 (as the game does); else the frame owes a release:
 * balance -= 1, and if a completion had already arrived (balance was > 0) release now. Caller-saved
 * registers are free (the next instruction loads rdi and calls release). &cull_count goes in at
 * byte 2, Gate 2 at 18 and 64, the release function at 28 and 74, &state at 40. */
static const unsigned char frame_hook_template[] = {
    0x48, 0xb9,    0,    0,    0,    0, 0, 0, 0, 0, /*  0: movabs rcx, &cull_count */
    0x8b, 0x09,                                     /* 10: mov ecx, [rcx] */
    0x85, 0xc9,                                     /* 12: test ecx, ecx */
    0x75, 38 - 16,                                  /* 14: jne owe */
    0x48, 0xbf,    0,    0,    0,    0, 0, 0, 0, 0, /* 16: movabs rdi, Gate 2 */
    0x48, 0xb8,    0,    0,    0,    0, 0, 0, 0, 0, /* 26: movabs rax, release */
    0xff, 0xe0,                                     /* 36: jmp rax */
    0x48, 0xb9,    0,    0,    0,    0, 0, 0, 0, 0, /* 38: owe: movabs rcx, &state */
    0xb8, 0xff,    0xff, 0xff, 0xff,                /* 48: mov eax, -1 */
    0xf0, 0x0f,    0xc1, 0x41, 0x08,                /* 53: lock xadd [rcx+8], eax */
    0x85, 0xc0,                                     /* 58: test eax, eax */
    0x7e, 84 - 62,                                  /* 60: jle done (ProxySetSync releases) */
    0x48, 0xbf,    0,    0,    0,    0, 0, 0, 0, 0, /* 62: movabs rdi, Gate 2 */
    0x48, 0xb8,    0,    0,    0,    0, 0, 0, 0, 0, /* 72: movabs rax, release */
    0xff, 0xe0,                                     /* 82: jmp rax */
    0xc3,                                           /* 84: done: ret */
};
_Static_assert(sizeof(frame_hook_template) == 85, "frame hook layout");

/* The game's addresses the hooks use: the release function, cull_count and Gate 2. */
typedef struct {
    unsigned char *site, *check, *release;
    uint64_t cull_count, gate2;
} ProxySites;

/* Finds both sites and reads cull_count and Gate 2 from the frame's code; 0 (reason printed) when a
 * site is missing or the frame's call goes to another release function. */
static int got_find_proxy_sites(Module *main, const char *name, ProxySites *s)
{
    unsigned char *found = exec_find_unique(main, proxy_block, sizeof(proxy_block), name);
    if (!found)
        return 0;
    s->site = found + PROXY_SITE;
    s->release = rel32_target(s->site + 3);
    s->check = exec_find_unique(main, frame_check, sizeof(frame_check), name);
    if (!s->check)
        return 0;
    int32_t disp;
    memcpy(&disp, s->check + 2, 4);
    s->cull_count = (uint64_t)(uintptr_t)(s->check + 7 + disp);
    memcpy(&disp, s->check + 12, 4);
    s->gate2 = (uint64_t)(uintptr_t)(s->check + 16 + disp);
    if (rel32_target(s->check + 16) != s->release) {
        printf("Patch '%s': frame release target differs, not applied\n", name);
        return 0;
    }
    return 1;
}

/* Writes the two hooks into the body page: ProxySetSync's at +0, the frame's at +0x100, their
 * shared state at +0x200 ([0] last counted cull label (qword), [8] balance (dword) = cull
 * completions counted - frames that left their release to ProxySetSync). */
static void got_build_proxy_hooks(unsigned char *body, const ProxySites *s)
{
    unsigned char *state = body + 0x200;
    const uint64_t no_label = ~0ull;
    memcpy(state, &no_label, 8);
    memset(state + 8, 0, 4);
    const uint64_t state_addr = (uint64_t)(uintptr_t)state;
    const uint64_t rel_addr = (uint64_t)(uintptr_t)s->release;
    unsigned char proxy[sizeof(proxy_hook_template)];
    memcpy(proxy, proxy_hook_template, sizeof(proxy));
    memcpy(proxy + 2, &state_addr, 8);
    memcpy(proxy + 44, &rel_addr, 8);
    unsigned char frame[sizeof(frame_hook_template)];
    memcpy(frame, frame_hook_template, sizeof(frame));
    memcpy(frame + 2, &s->cull_count, 8);
    memcpy(frame + 18, &s->gate2, 8);
    memcpy(frame + 28, &rel_addr, 8);
    memcpy(frame + 40, &state_addr, 8);
    memcpy(frame + 64, &s->gate2, 8);
    memcpy(frame + 74, &rel_addr, 8);
    memcpy(body, proxy, sizeof(proxy));
    memcpy(body + 0x100, frame, sizeof(frame));
}

/* Installs the release accounting: the hooks in host memory, reached through absolute jumps in two
 * caves that the two sites call. */
static void got_proxyset_release_once(Module *main)
{
    static const char *name = "Ghost of Tsushima: ProxySetSync releases Gate 2 once per frame";
    if (patch_env_off("ORBIS_PATCH_GOT_PROXYSET_ONCE", name))
        return;
    ProxySites s;
    if (!got_find_proxy_sites(main, name, &s))
        return;
    unsigned char *body = host_alloc_exec(4096);
    unsigned char *stub = cave_alloc(14, name);
    unsigned char *frame_stub = cave_alloc(14, name);
    if (!body || !stub || !frame_stub) {
        printf("Patch '%s': no executable memory, not applied\n", name);
        return;
    }
    got_build_proxy_hooks(body, &s);
    patch_emit_abs_jump(stub, 0, body);
    patch_emit_abs_jump(frame_stub, 0, body + 0x100);
    write_call(s.site, stub, PROXY_SITE_SIZE - 5);
    write_call(s.check, frame_stub, FRAME_SITE_SIZE - 5);
    printf("Patch '%s' applied at eboot.bin+0x%llx and +0x%llx (release accounting)\n", name,
           (unsigned long long)(s.site - main->base), (unsigned long long)(s.check - main->base));
}

/* Applies Ghost of Tsushima's patches. */
static void got_apply(Module *main, const char *title_id)
{
    (void)title_id;
    got_anim_null_check(main);
    got_proxyset_release_once(main);
    got_install_write_signals(main->base);
}

/* Ghost of Tsushima's module. */
const GamePatchModule got_patch_module = {
    "CUSA13323",
    "Ghost of Tsushima",
    got_apply,
    NULL,
};
