/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef ORBIS_ACTOR_HOOK_H
#define ORBIS_ACTOR_HOOK_H
#include <stdint.h>

/* What God of War III's damage hook (SpartanPort's) records for the player (slots[0]) and the last
 * other actor hit (slots[1]): the actor, its health and maximum. Written by the game thread, read
 * by the overlay; seq changes on every hit. OrbisPort does not install the hook, so the slots stay
 * empty. */
typedef struct {
    uint64_t actor;
    float health, max_health;
    uint32_t seq, pad;
    uint64_t reserved;
} OrbisActorSlot;
#ifdef __cplusplus
static_assert(sizeof(OrbisActorSlot) == 32, "the hook uses a 32-byte stride");
#else
_Static_assert(sizeof(OrbisActorSlot) == 32, "the hook uses a 32-byte stride");
#endif
#endif
