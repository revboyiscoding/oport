/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef ORBIS_QTE_HOOK_H
#define ORBIS_QTE_HOOK_H
#include <stddef.h>
#include <stdint.h>

/* God of War III's QTE prompts ("minigame buttons"), as SpartanPort's prompt hooks see them. A
 * prompt stores its type at +0x10 of the game's state block (0 triangle, 1 circle, 2 cross,
 * 3 square, 4 Up180CW, 5 Up180CCW, 6 Down180CW, 7 Down180CCW, 8 360CW, 9 360CCW). OrbisPort does
 * not install those hooks (the installer is SpartanPort's), so `block` stays 0 and the pad's stick
 * prompts stay off. */
enum {
    ORBIS_QTE_TYPE_OFFSET = 0x10
};

/* Shared by the hooks (game thread) and the pad (pad.c). heartbeat: the prompt update's calls (a
 * prompt is up while it moves); pass: set by the pad, the rotation hook answers 1 once and clears
 * it; block: the game's state block, 0 while the hooks are not installed. */
typedef struct {
    uint32_t heartbeat;
    uint8_t pass;
    uint8_t pad[3];
    uint64_t block;
} OrbisQteState;
#ifdef __cplusplus
static_assert(offsetof(OrbisQteState, pass) == 4, "the hooks address the fields directly");
#else
_Static_assert(offsetof(OrbisQteState, pass) == 4, "the hooks address the fields directly");
#endif
#endif
