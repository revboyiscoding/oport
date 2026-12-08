// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Direct mouse look: the general part.
 *
 * By default the mouse drives an emulated right stick (pad.c, apply_mouse_aim), which every game
 * then filters like a real stick (dead zones, curves, smoothing): a turn rate, not a turn. A game
 * module that hooks its own camera can instead take the mouse movement itself and turn the camera
 * by exactly that much (e.g. core/games/tlou/tlou_controls.c). This file knows no game.
 *
 * The game's hook calls mouse_look_take() once per camera update. While a hook keeps taking, the
 * mouse no longer drives the emulated stick (mouse_look_owned()); when the hook stops (the game
 * left the mode it hooks), the stick emulation takes over again after MOUSE_LOOK_HOLD_MS.
 *
 * General settings (per game: set them in that game's launcher, e.g. play.bat):
 *   ORBIS_MOUSE_LOOK_SCALE=<f>     multiplies every game's own radians-per-pixel (default 1)
 *   ORBIS_MOUSE_LOOK_INVERT_X=1    turn the other way left / right
 *   ORBIS_MOUSE_LOOK_INVERT_Y=1    turn the other way up / down
 * The overlay menu's mouse sensitivity (percent) applies too, as for the stick emulation. */
#ifndef ORBISPORT_MOUSE_LOOK_H
#define ORBISPORT_MOUSE_LOOK_H

#include <stdbool.h>

enum {
    MOUSE_LOOK_HOLD_MS = 150,
    MOUSE_LOOK_STALE_MS = 250
};

/* pad.c: the mouse moved (pixels, window thread). */
void mouse_look_add(float dx, float dy);

/* A game hook: the camera turn since its last call, in the game's own angle unit, from
 * `units_per_px` (the game's scale at 100 % sensitivity, e.g. degrees or radians per pixel) and
 * the settings above. dx > 0: mouse moved right; dy > 0: mouse moved down (screen directions; the
 * game maps them to its angles). False, and zeros, when there is nothing to apply, including the
 * first call after a pause (that movement drove the stick). */
bool mouse_look_take(float units_per_px, float *dx, float *dy);

/* pad.c: a game hook took the mouse within MOUSE_LOOK_HOLD_MS (the stick emulation stays off). */
bool mouse_look_owned(void);

#endif
