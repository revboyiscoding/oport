// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Direct mouse look: the general part (see mouse_look.h). */
#include "mouse_look.h"
#include "gpu/orbisgpu.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <SDL3/SDL.h>

/* x, y since the last take, in 1/16 px. */
static SDL_AtomicInt motion[2];
/* SDL_GetTicks() of the last take, low 32 bits (0 = never). */
static SDL_AtomicInt last_take;

void mouse_look_add(float dx, float dy)
{
    SDL_AddAtomicInt(&motion[0], (int)(dx * 16.0f));
    SDL_AddAtomicInt(&motion[1], (int)(dy * 16.0f));
}

/* A number from the environment, or `fallback` when unset. */
static float env_float(const char *name, float fallback)
{
    const char *v = getenv(name);
    return v && *v ? (float)atof(v) : fallback;
}

bool mouse_look_take(float units_per_px, float *dx, float *dy)
{
    static float scale_x, scale_y;
    static bool ready;
    if (!ready) {
        const float scale = env_float("ORBIS_MOUSE_LOOK_SCALE", 1.0f);
        scale_x = env_float("ORBIS_MOUSE_LOOK_INVERT_X", 0.0f) != 0.0f ? -scale : scale;
        scale_y = env_float("ORBIS_MOUSE_LOOK_INVERT_Y", 0.0f) != 0.0f ? -scale : scale;
        printf(
            "Mouse look: a game hook turns its camera directly (scale %.3f, invert x %d, y %d)\n",
            scale, scale_x < 0, scale_y < 0);
        fflush(stdout);
        ready = true;
    }
    const uint32_t now = (uint32_t)SDL_GetTicks() | 1u;
    const uint32_t previous = (uint32_t)SDL_SetAtomicInt(&last_take, (int)now);
    const float x = SDL_SetAtomicInt(&motion[0], 0) / 16.0f;
    const float y = SDL_SetAtomicInt(&motion[1], 0) / 16.0f;
    *dx = *dy = 0.0f;
    if (!previous || now - previous > MOUSE_LOOK_STALE_MS)
        return false;
    if (x == 0.0f && y == 0.0f)
        return false;
    const float k = units_per_px * (float)orbisgpu_mouse_aim_sensitivity() / 100.0f;
    *dx = x * k * scale_x;
    *dy = y * k * scale_y;
    return true;
}

bool mouse_look_owned(void)
{
    const uint32_t taken = (uint32_t)SDL_GetAtomicInt(&last_take);
    return taken && (uint32_t)SDL_GetTicks() - taken < MOUSE_LOOK_HOLD_MS;
}
