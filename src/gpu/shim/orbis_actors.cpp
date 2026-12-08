// SPDX-License-Identifier: GPL-2.0-or-later
#include "orbis_actors.h"
#include "orbis_settings.h"
#include <cstdint>
#include "gow3/actor_hook.h" // orbisport: vendored GoW3 header

/* The player's and the last hit actor's health, written by the damage hook (not installed in
 * OrbisPort) and read by the overlay. */
alignas(64) OrbisActorSlot orbis_actor_slots[2];
