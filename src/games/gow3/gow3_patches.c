// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* God of War III Remastered (EU CUSA01715, US CUSA01623): game patches.
 *
 * Only what the game needs to run correctly on OrbisPort. Taken from SpartanPort's patch file
 * (patches/CUSA01623.xml, patches enabled there by default), found by the same unique bytes, not
 * fixed addresses.
 *  - Video Arena 1.25 -> 2.25 GiB ("Bug Fix - Texture Corruption Fix", by cuesta4): with the
 *    original size, textures streamed in during gameplay showed as striped noise on most surfaces
 *    (2026-10-26 18:48; texture-cache budget, readback queue and fast write-backing switches made
 *    no difference). Needs at least 2048 MiB of direct memory (default 5056). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "loader/patch_engine.h"

/* The Video Arena patch: in a table of floats and sizes (... 128.0f, 1.0f, <arena size
 * 0x50000000>, 0, 0x400) the arena size becomes 0x90000000 = 2.25 GiB. */
static void gow3_video_arena(Module *main)
{
    static const char *name = "GoW3: Video Arena 2.25 GiB (texture corruption fix)";
    if (patch_env_off("ORBIS_PATCH_GOW3_VIDEO_ARENA", name))
        return;
    static const unsigned char sig[] = {0x00, 0x00, 0x00, 0x43, 0x00, 0x00, 0x80, 0x3f, 0x00, 0x00,
                                        0x00, 0x50, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00};
    unsigned char *p = any_find_unique(main, sig, sizeof(sig), name);
    if (!p)
        return;
    static const unsigned char arena[4] = {0x00, 0x00, 0x00, 0x90};
    memcpy(p + 8, arena, sizeof(arena));
    printf("Patch '%s' applied at eboot.bin+0x%llx\n", name,
           (unsigned long long)(p + 8 - main->base));
}

/* Applies God of War III's patches. */
static void gow3_apply(Module *main, const char *title_id)
{
    (void)title_id;
    gow3_video_arena(main);
}

/* God of War III Remastered's module. */
const GamePatchModule gow3_patch_module = {
    "CUSA01715 CUSA01623",
    "God of War III Remastered",
    gow3_apply,
    NULL,
};
