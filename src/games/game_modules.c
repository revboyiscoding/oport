// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* The per-game patch modules. Each game's patches live in src/games/<game>/ and are applied
 * only for the title ids its module lists (src/loader/patch_engine.c picks the module). A game
 * with no module runs unpatched: everything else in OrbisPort is game-independent. */
#include <stddef.h>
#include "loader/patch_engine.h"

extern const GamePatchModule tlou_patch_module;      /* tlou/tlou_patches.c */
extern const GamePatchModule gow3_patch_module;      /* gow3/gow3_patches.c */
extern const GamePatchModule infamous_patch_module;  /* infamous/infamous_patches.c */
extern const GamePatchModule spiderman_patch_module; /* spiderman/spiderman_patches.c */
extern const GamePatchModule got_patch_module;       /* got/got_patches.c */

/* Every game patch module, NULL-terminated. */
const GamePatchModule *const game_patch_modules[] = {
    &tlou_patch_module,      &gow3_patch_module, &infamous_patch_module,
    &spiderman_patch_module, &got_patch_module,  NULL,
};
