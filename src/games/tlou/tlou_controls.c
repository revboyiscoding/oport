// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* The Last of Us Remastered: controls (mouse look on the aiming camera).
 *
 * The general mouse look (libs/libScePad/mouse_look.h) emulates the right stick unless a game hooks
 * its camera; this file is TLOU's hook (load addresses in eboot.bin; note SELF file offsets are
 * 0x6ff0 higher). PlayerAiming::UpdateCameraDirection (player-aiming-machine5.cpp), this = r15:
 *   0x46097f..0x4609e6  rate:   [+0x140] = filtered stick x [+0xb8] * speeds (max turn [+0x138],
 *                       sensitivity, curve); [+0x144] from [+0xbc] / [+0x13c]
 *   0x460a81..0x460abe  target: [+0x140] = [+0x140] * dt + base yaw [+0x184]; pitch likewise with
 *                       [+0x144] and base pitch [+0x188]
 *   0x460e7b..0x460feb  aim assist offsets, a scale, a blend toward [+0x150] / [+0x154]
 *   0x464069..0x4640ea  base follows target, at most dt * K per frame (CalculateVelocityForNextFrame)
 * Runtime (trace, 23:44): the base angles are 0 at every call (a per-frame offset; the game turns
 * the camera by target - base = rate * dt) and the PlayerAiming object changes every few frames.
 * The hook therefore adds the mouse turn to the rates in xmm1 (yaw) / xmm0 (pitch), as turn / dt,
 * right before the target step (at 0x460a93, the 8-byte `vmovss xmm2, [rbp-0x330]` that loads dt;
 * also the target of the jump at 0x460a0a, where the call now starts): the camera turns by the
 * stick's rate * dt plus exactly the mouse turn. Aim assist and scripted blends still apply on
 * top, and the game's own limits (pitch range, the base's capped follow speed) still hold. Only the
 * aiming camera runs this code: while not aiming, the mouse keeps driving the emulated stick.
 * Engine convention (assumed, flip with ORBIS_MOUSE_LOOK_INVERT_X / _Y): yaw grows to the left,
 * pitch grows upward.
 * On by default; ORBIS_PATCH_TLOU_MOUSE_AIM=0 turns it off. ORBIS_TLOU_AIM_DEG_PER_PX
 * sets the scale (degrees per pixel at 100 % menu sensitivity, default TLOU_AIM_DEG_PER_PX);
 * ORBIS_TLOU_AIM_TRACE=1 logs, =2 observes only. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include "loader/patch_engine.h"
#include "hle/libScePad/mouse_look.h"
#include "runtime/runtime.h"

/* Rates here are degrees per second (full stick, +0xb8 = 0.98, gives a yaw rate of ~65), and the
 * factor at [rbp-0x330] is 1.0: the game applies rate * frame time later. The default scale is
 * ~14,400 px per full turn at 100 % sensitivity. */
static const float TLOU_AIM_DEG_PER_PX = 0.025f;
/* The frame time's slot in the game's frame, and the saved xmm0 / xmm1 in the body's save area. */
enum {
    AIM_DT_RBP = -0x330,
    SAVED_XMM0 = 0x00,
    SAVED_XMM1 = 0x10
};

/* The scale in use (degrees per pixel at 100 % menu sensitivity). */
static float aim_deg_per_px;

/* ORBIS_TLOU_AIM_TRACE=1 (debug): per call with mouse movement, the frame time, the game's rates
 * and the rates after the mouse turn; at most 300 lines. */
static int aim_trace = -1;
static int aim_trace_lines;

/* Seconds since the previous call (the frame time the game will apply the rate over), from the
 * host's high-resolution clock; 0 on the first call or after a pause. */
static double aim_frame_seconds(void)
{
    static double last;
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    const double now = (double)ts.tv_sec + ts.tv_nsec * 1e-9;
    const double dt = last > 0.0 ? now - last : 0.0;
    last = now;
    return dt > 0.25 ? 0.0 : dt;
}

/* ORBIS_TLOU_AIM_TRACE=2: observe only. The mouse keeps driving the emulated stick; what this code
 * sees is logged (calls with a non-zero rate, and every 30th; at most 400). */
static void aim_observe(uint8_t *aiming, uint8_t *saved, uint8_t *rbp)
{
    static int lines;
    if (!aiming || !saved || !rbp || lines >= 400)
        return;
    const float r1 = *(float *)(saved + SAVED_XMM1), r0 = *(float *)(saved + SAVED_XMM0);
    if (r1 != 0.0f || r0 != 0.0f || (lines % 30) == 0) {
        const float *f = (const float *)aiming;
        printf("TLOU aim observe: obj %p factor %.4f rates yaw %+.5f pitch %+.5f; +b8 "
               "%+.4f +bc %+.4f; "
               "base %+.4f %+.4f; +150 %+.4f +154 %+.4f\n",
               (void *)aiming, *(float *)(rbp + AIM_DT_RBP), r1, r0, f[0xb8 / 4], f[0xbc / 4],
               f[0x184 / 4], f[0x188 / 4], f[0x150 / 4], f[0x154 / 4]);
        fflush(stdout);
    }
    ++lines;
}

/* Called from the hook (guest ABI): PlayerAiming (r15), the saved xmm registers (xmm i at
 * saved + 16*i: xmm1 = yaw rate, xmm0 = pitch rate, degrees per second, loaded from +0x140 /
 * +0x144 just before the hook), and rbp. The mouse turn (degrees) goes into the rates as
 * turn / frame time: the view turns by the stick's amount plus exactly the mouse movement.
 * Adding the turn directly to the base angles (+0x184 / +0x188) has no effect because they are
 * per-frame offsets that cancel in target - base; rates are in degrees per second rather than
 * radians per frame. Nothing is added on the first frame after a pause (no time to spread the turn
 * over). Yaw: mouse right turns right (opposite sign of the raw rate); pitch: matches the stick. */
static ORBIS_ABI void tlou_mouse_aim_apply(uint8_t *aiming, uint8_t *saved, uint8_t *rbp)
{
    float dx, dy;
    if (aim_trace < 0) {
        const char *e = getenv("ORBIS_TLOU_AIM_TRACE");
        aim_trace = e && e[0] == '2' ? 2 : e && e[0] == '1';
    }
    if (aim_trace == 2) {
        aim_observe(aiming, saved, rbp);
        return;
    }
    const double frame = aim_frame_seconds();
    if (!aiming || !saved || !rbp || !mouse_look_take(aim_deg_per_px, &dx, &dy))
        return;
    if (!(frame > 1.0 / 1000.0))
        return;
    float *yaw_rate = (float *)(saved + SAVED_XMM1);
    float *pitch_rate = (float *)(saved + SAVED_XMM0);
    const float add_yaw = (float)(-dx / frame), add_pitch = (float)(dy / frame);
    if (aim_trace && aim_trace_lines < 300) {
        ++aim_trace_lines;
        printf("TLOU aim: obj %p frame %.4f s; rates yaw %+.3f pitch %+.3f; mouse %+.3f %+.3f deg "
               "-> rates %+.3f %+.3f\n",
               (void *)aiming, frame, *yaw_rate, *pitch_rate, dx, dy, *yaw_rate + add_yaw,
               *pitch_rate + add_pitch);
        fflush(stdout);
    }
    *yaw_rate += add_yaw;
    *pitch_rate += add_pitch;
}

/* eboot+0x460a81 .. +0x460ac7: the target step (rate * dt + base), yaw then pitch; the hook site is
 * the 8-byte load of dt at byte 18. */
static const unsigned char aim_block[] = {
    0xc4, 0xc1, 0x7a, 0x10, 0x8f, 0x40, 0x01, 0x00, 0x00, /* vmovss xmm1, [r15+0x140] */
    0xc4, 0xc1, 0x7a, 0x10, 0x87, 0x44, 0x01, 0x00, 0x00, /* vmovss xmm0, [r15+0x144] */
    0xc5, 0xfa, 0x10, 0x95, 0xd0, 0xfc, 0xff, 0xff,       /* vmovss xmm2, [rbp-0x330]  (dt; hook) */
    0xc5, 0xf2, 0x59, 0xca,                               /* vmulss xmm1, xmm1, xmm2 */
    0xc4, 0xc1, 0x72, 0x58, 0x8f, 0x84, 0x01, 0x00, 0x00, /* vaddss xmm1, xmm1, [r15+0x184] */
    0xc4, 0xc1, 0x7a, 0x11, 0x8f, 0x40, 0x01, 0x00, 0x00, /* vmovss [r15+0x140], xmm1 */
    0xc5, 0xfa, 0x59, 0xc2,                               /* vmulss xmm0, xmm0, xmm2 */
    0xc4, 0xc1, 0x7a, 0x58, 0x87, 0x88, 0x01, 0x00, 0x00, /* vaddss xmm0, xmm0, [r15+0x188] */
    0xc4, 0xc1, 0x7a, 0x11, 0x87, 0x44, 0x01, 0x00, 0x00, /* vmovss [r15+0x144], xmm0 */
};
_Static_assert(sizeof(aim_block) == 70, "block covers eboot+0x460a81..0x460ac7");
/* The hook site in the block and the instruction it moves. */
enum {
    AIM_SITE = 18,
    AIM_SITE_SIZE = 8
};
/* The body's register save (rax rcx rdx rsi rdi r8-r11: entered by call, rsp = 8 mod 16, 9 pushes
 * realign) with room for xmm0-15, and its undoing. */
static const unsigned char aim_pushes[] = {0x50, 0x51, 0x52, 0x56, 0x57, 0x41, 0x50,
                                           0x41, 0x51, 0x41, 0x52, 0x41, 0x53};
static const unsigned char aim_sub_rsp[] = {0x48, 0x81, 0xec, 0x00, 0x01, 0x00, 0x00};
static const unsigned char aim_add_rsp[] = {0x48, 0x81, 0xc4, 0x00, 0x01, 0x00, 0x00};
static const unsigned char aim_pops[] = {0x41, 0x5b, 0x41, 0x5a, 0x41, 0x59, 0x41,
                                         0x58, 0x5f, 0x5e, 0x5a, 0x59, 0x58};
/* The call's arguments and target: apply(this = r15, the saved xmm, rbp); the address goes after
 * the movabs. */
static const unsigned char aim_call_args[] = {
    0x4c, 0x89, 0xff,       /* mov rdi, r15 */
    0x48, 0x8d, 0x34, 0x24, /* lea rsi, [rsp] (saved xmm) */
    0x48, 0x89, 0xea,       /* mov rdx, rbp */
    0x48, 0xb8,             /* movabs rax, apply */
};
static const unsigned char aim_call_rax[] = {0xff, 0xd0};

/* The hook's body (host memory): save what the guest may hold (SysV: every xmm and the volatile
 * GPRs; flags are dead here), call the apply function, restore, run the moved instruction (the
 * load of dt from `site`), return. Returns its size. */
static size_t aim_build_body(unsigned char *code, const unsigned char *site)
{
    size_t n = 0;
    n = patch_emit(code, n, aim_pushes, sizeof(aim_pushes));
    n = patch_emit(code, n, aim_sub_rsp, sizeof(aim_sub_rsp));
    for (int r = 0; r < 16; ++r)
        n = patch_emit_xmm(code, n, 1, r);
    n = patch_emit(code, n, aim_call_args, sizeof(aim_call_args));
    const uint64_t fn = (uint64_t)(uintptr_t)tlou_mouse_aim_apply;
    n = patch_emit(code, n, &fn, 8);
    n = patch_emit(code, n, aim_call_rax, sizeof(aim_call_rax));
    for (int r = 0; r < 16; ++r)
        n = patch_emit_xmm(code, n, 0, r);
    n = patch_emit(code, n, aim_add_rsp, sizeof(aim_add_rsp));
    n = patch_emit(code, n, aim_pops, sizeof(aim_pops));
    n = patch_emit(code, n, site, AIM_SITE_SIZE);
    code[n++] = 0xc3;
    return n;
}

/* Installs the mouse aim hook: the body in host memory, a 14-byte absolute jump to it in a cave
 * within rel32 of the site, and a call to the cave at the site. On by default since 2026-11-14
 * 00:00 (user confirmed it turns the view); ORBIS_PATCH_TLOU_MOUSE_AIM=0 turns it off (the mouse
 * then aims through the stick emulation); ORBIS_TLOU_AIM_TRACE=2 installs it in observe-only mode
 * (the mouse keeps the stick); ORBIS_TLOU_AIM_DEG_PER_PX sets the scale. */
static void tlou_mouse_aim(Module *main)
{
    static const char *name = "TLOU: mouse turns the aiming camera directly";
    if (patch_env_off("ORBIS_PATCH_TLOU_MOUSE_AIM", name))
        return;
    unsigned char *found = exec_find_unique(main, aim_block, sizeof(aim_block), name);
    if (!found)
        return;
    unsigned char *site = found + AIM_SITE;
    aim_deg_per_px = TLOU_AIM_DEG_PER_PX;
    const char *scale = getenv("ORBIS_TLOU_AIM_DEG_PER_PX");
    if (scale && *scale)
        aim_deg_per_px = (float)atof(scale);
    unsigned char code[512];
    const size_t n = aim_build_body(code, site);
    unsigned char *body = host_alloc_exec(4096);
    unsigned char *stub = cave_alloc(14, name);
    if (!body || !stub) {
        if (!body)
            printf("Patch '%s': no executable memory, not applied\n", name);
        return;
    }
    memcpy(body, code, n);
    patch_emit_abs_jump(stub, 0, body);
    write_call(site, stub, AIM_SITE_SIZE - 5);
    printf("Patch '%s' applied at eboot.bin+0x%llx (%.4f deg/px at 100 %%)\n", name,
           (unsigned long long)(site - main->base), aim_deg_per_px);
}

/* Every TLOU control hook (called from tlou_patches.c). */
void tlou_controls_apply(Module *main)
{
    tlou_mouse_aim(main);
}
