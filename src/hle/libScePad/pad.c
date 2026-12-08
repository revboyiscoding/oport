// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Ported from SpartanPort (GPL-2.0-or-later). Changes after porting are noted where they are
 * made. */
/* libScePad on SDL3 gamepads, with a keyboard fallback. SDL events are pumped
 * by the window thread (gpu/shim/window.cpp); here state is only sampled.
 *
 * Default keyboard layout (ORBIS_KEY_MAP changes the buttons, see apply_button_map):
 *   WASD left stick, arrow keys right stick, Space Cross, LShift Circle,
 *   E Square, Q Triangle, 1 L1, 3 R1, R L2, F R2, Z L3, C R3,
 *   Enter Options, Tab left touchpad (photo mode), Backspace right touchpad (pause menu),
 *   P a click on the touchpad's top-left corner (touchpad_topleft=),
 *   IJKL d-pad (I up, K down, J left, L right).
 * ORBIS_KEY_MAP also takes the mouse: Mouse Left, Mouse Right, Mouse Middle, Mouse Back,
 * Mouse Forward, Wheel Up and Wheel Down (see mouse_names).
 * Touchpad swipes (play_swipe): Page Up / Page Down / Home / End or numpad 8 / 2 / 4 / 6 swipe
 * up / down / left / right (ORBIS_KEY_MAP swipe_up= swipe_down= swipe_left= swipe_right=).
 * Mouse 4 (back button) or numpad 5 held: two fingers on the touchpad (touch_two=); a swipe key while held moves
 * both. */
#include "common/orbis_export.h"
#include "gpu/orbisgpu.h"
#include "qte_hook.h"
#include "mouse_look.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
#include <math.h>
#include <SDL3/SDL.h>
#include <sys/stat.h>

ORBIS_ORIGIN("ported:spartanport")

#define ERR_INVALID_ARG     ((int32_t)0x80920001)
#define ERR_INVALID_HANDLE  ((int32_t)0x80920003)
#define ERR_ALREADY_OPENED  ((int32_t)0x80920004)
#define ERR_NOT_INITIALIZED ((int32_t)0x80920005)
#define PAD_HANDLE          1

/* PS4 button bits, then host-only sources that never reach the game: CLICK_LEFT / CLICK_RIGHT, a
 * click on one side of the touchpad from a button or key without a touch surface (play_click turns
 * them into a touch and a click); DODGE tilts the right stick (apply_dodge); RAGE and GRAB press two
 * buttons together (apply_combos); SWIPE_* swipe one finger across the touchpad and TOUCH_TWO rests
 * two fingers on it while held (play_swipe). */
enum {
    BTN_L3 = 0x2,
    BTN_R3 = 0x4,
    BTN_OPTIONS = 0x8,
    BTN_UP = 0x10,
    BTN_RIGHT = 0x20,
    BTN_DOWN = 0x40,
    BTN_LEFT = 0x80,
    BTN_L2 = 0x100,
    BTN_R2 = 0x200,
    BTN_L1 = 0x400,
    BTN_R1 = 0x800,
    BTN_TRIANGLE = 0x1000,
    BTN_CIRCLE = 0x2000,
    BTN_CROSS = 0x4000,
    BTN_SQUARE = 0x8000,
    BTN_TOUCHPAD = 0x100000,
    CLICK_LEFT = 0x40000000,
    CLICK_RIGHT = 0x80000000,
    DODGE = 0x20000000,
    RAGE = 0x10000000,
    GRAB = 0x08000000,
    SWIPE_UP = 0x04000000,
    SWIPE_DOWN = 0x02000000,
    SWIPE_LEFT = 0x01000000,
    SWIPE_RIGHT = 0x00800000,
    SWIPE_ALL = SWIPE_UP | SWIPE_DOWN | SWIPE_LEFT | SWIPE_RIGHT,
    TOUCH_TWO = 0x00400000,
    /* Host-only: a click on the top-left corner of the touchpad (play_click; P by default). */
    CLICK_TOPLEFT = 0x00200000,
};
/* OrbisPadTouch: x 0..1919, y 0..942 (top to bottom). */
typedef struct {
    uint16_t x, y;
    uint8_t id, reserve[3];
} PadTouch;
/* OrbisPadData. */
typedef struct {
    uint32_t buttons;
    uint8_t left_x, left_y, right_x, right_y;
    uint8_t l2, r2, analog_padding[2];
    float orientation[4], acceleration[3], angular_velocity[3];
    uint8_t touch_count, touch_reserve[3];
    uint32_t touch_held_time;
    PadTouch touches[2];
    uint8_t connected, pad0[3];
    uint64_t timestamp;
    uint8_t extension[16];
    uint8_t connected_count, reserve[2], unique_length, unique[12];
} PadData;
/* OrbisPadControllerInformation. */
typedef struct {
    float pixel_density;
    uint16_t resolution_x, resolution_y;
    uint8_t dead_zone_left, dead_zone_right, connection_type, connected_count;
    uint8_t connected, pad[3];
    int32_t device_class;
    uint8_t reserve[8];
} ControllerInfo;
_Static_assert(sizeof(PadData) == 120, "OrbisPadData layout");
_Static_assert(sizeof(PadTouch) == 8, "OrbisPadTouch layout");
_Static_assert(__builtin_offsetof(PadData, touches) == 60, "OrbisPadData touch offset");
_Static_assert(__builtin_offsetof(PadData, timestamp) == 80, "OrbisPadData timestamp offset");
_Static_assert(sizeof(ControllerInfo) == 28, "OrbisPadControllerInformation layout");

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static int initialized, opened, sdl_ready;
static SDL_Gamepad *gamepad;
/* Gamepads connected so far (reported to the game). */
static uint8_t connected_count;

/* Monotonic microseconds. */
static uint64_t now_us(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000u + (uint64_t)t.tv_nsec / 1000u;
}
/* An SDL stick axis as a PS4 one (0..255, 128 centre). */
static uint8_t axis(int16_t v)
{
    int x = (v + 32768) >> 8;
    return (uint8_t)(x < 0 ? 0 : x > 255 ? 255 : x);
}
/* An SDL trigger as a PS4 one (0..255). */
static uint8_t trigger(int16_t v)
{
    int x = v >> 7;
    return (uint8_t)(x < 0 ? 0 : x > 255 ? 255 : x);
}
/* An SDL touch coordinate (0..1) as a PS4 one (0..max). */
static uint16_t touch_axis(float v, int max)
{
    return (uint16_t)(v <= 0.0f ? 0 : v >= 1.0f ? max : (int)(v * max + 0.5f));
}

/* A click without a touch surface (Back/View, Tab, Backspace, the pad file) is played like a
 * finger: the touch is reported CLICK_LEAD_US before the button, the button stays at least
 * CLICK_HOLD_US, and the touch lingers CLICK_TAIL_US after the release. SpartanPort opens
 * photo mode on the release of a left click with the finger still down, and ignores a touch
 * that comes and goes with the button. The side is chosen when the click starts and kept: the
 * right source with L1 held is a left click (photo mode on pads without a touchpad). */
enum {
    CLICK_LEAD_US = 50000,
    CLICK_HOLD_US = 50000,
    CLICK_TAIL_US = 100000
};
/* The click playing: its side (-1: none), and when it was pressed and released. */
static struct {
    int side;
    uint64_t pressed, released;
} click = {-1, 0, 0};

/* Plays the click sources of this read (a touchpad click without fingers, as from a replay, counts
 * as a left click). */
static void play_click(PadData *d)
{
    const uint64_t now = d->timestamp;
    uint32_t sources = d->buttons & (CLICK_LEFT | CLICK_RIGHT | CLICK_TOPLEFT);
    d->buttons &= ~(CLICK_LEFT | CLICK_RIGHT | CLICK_TOPLEFT);
    if ((d->buttons & BTN_TOUCHPAD) && !d->touch_count) {
        d->buttons &= ~BTN_TOUCHPAD;
        sources |= CLICK_LEFT;
    }
    /* side: 0 left, 1 right, 2 top-left corner */
    const int side = (sources & CLICK_TOPLEFT) ? 2
                     : (sources & CLICK_LEFT)  ? 0
                     : (sources & CLICK_RIGHT) ? !(d->buttons & BTN_L1)
                                               : -1;
    if (side >= 0 && (click.side < 0 || click.released)) {
        click.side = side;
        click.pressed = now;
        click.released = 0;
    } else if (side < 0 && click.side >= 0 && !click.released)
        click.released = now;
    if (click.side < 0)
        return;
    const uint64_t down = click.pressed + CLICK_LEAD_US;
    uint64_t up = down + CLICK_HOLD_US;
    if (!click.released)
        up = UINT64_MAX;
    else if (click.released > up)
        up = click.released;
    if (now >= up && now - up >= CLICK_TAIL_US) {
        click.side = -1;
        return;
    }
    if (d->touch_count < 2) {
        /* touch coordinates: x 0..1919, y 0..942 (top to bottom) */
        d->touches[d->touch_count] =
            click.side == 2 ? (PadTouch){.x = 480, .y = 200, .id = d->touch_count}
                            : (PadTouch){.x = click.side ? 1440 : 480, .y = 471, .id = d->touch_count};
        ++d->touch_count;
    }
    if (now >= down && now < up)
        d->buttons |= BTN_TOUCHPAD;
}

/* orbisport: a touchpad swipe from a key, for pads and keyboards without a touch surface
 * (inFamous Second Son prompts swipes with an arrow over the touchpad). A press plays one
 * finger without a click: down at the start point for SWIPE_LEAD_US, across the pad over
 * SWIPE_MOVE_US, still at the far edge for SWIPE_TAIL_US, then lifted. Holding the key does not
 * repeat; a press while a swipe plays is ignored. Each swipe is a new touch id, as on a DS4. */
enum {
    SWIPE_LEAD_US = 50000,
    SWIPE_MOVE_US = 250000,
    SWIPE_TAIL_US = 60000
};
/* The swipe playing (direction, start), the swipe sources held, touch ids, and the two-finger hold. */
static struct {
    int dir;
    uint64_t start;
    uint32_t held;
    uint8_t id;
    bool two;
    uint8_t two_id;
} swipe = {-1, 0, 0, 0, false, 0};

/* Stops any swipe and two-finger touch. */
static void reset_swipe(void)
{
    swipe.dir = -1;
    swipe.held = 0;
    swipe.two = false;
}
/* `v` within 0..max. */
static int clamp_touch(int v, int max)
{
    return v < 0 ? 0 : v > max ? max : v;
}
/* Plays the swipe sources of this read (start and end points in touch coordinates: x 0..1919, y
 * 0..942 top to bottom). Two fingers (touch_two held, inFamous' two-fingerprint prompts): 640 apart
 * either side of the centre, each with its own touch id for the whole hold; a swipe while held moves
 * both by half the one-finger travel. */
static void play_swipe(PadData *d)
{
    static const uint32_t bits[4] = {SWIPE_UP, SWIPE_DOWN, SWIPE_LEFT, SWIPE_RIGHT};
    static const int from[4][2] = {{960, 880}, {960, 60}, {1760, 471}, {160, 471}};
    static const int to[4][2] = {{960, 60}, {960, 880}, {160, 471}, {1760, 471}};
    const uint32_t sources = d->buttons & SWIPE_ALL;
    const bool two = (d->buttons & TOUCH_TWO) != 0;
    d->buttons &= ~(SWIPE_ALL | TOUCH_TWO);
    const uint32_t pressed = sources & ~swipe.held;
    swipe.held = sources;
    const uint64_t now = d->timestamp;
    if (two && !swipe.two) {
        swipe.two_id = (uint8_t)((swipe.id + 1) & 0x7f);
        swipe.id = (uint8_t)((swipe.id + 2) & 0x7f);
    }
    swipe.two = two;
    if (swipe.dir < 0 && pressed) {
        for (int i = 0; i < 4; ++i)
            if (pressed & bits[i]) {
                swipe.dir = i;
                break;
            }
        swipe.start = now;
        if (!two)
            swipe.id = (uint8_t)((swipe.id + 1) & 0x7f);
    }
    float f = 0.f;
    if (swipe.dir >= 0) {
        const uint64_t t = now - swipe.start;
        if (t >= SWIPE_LEAD_US + SWIPE_MOVE_US + SWIPE_TAIL_US)
            swipe.dir = -1;
        else
            f = t <= SWIPE_LEAD_US ? 0.f
                : t >= SWIPE_LEAD_US + SWIPE_MOVE_US
                    ? 1.f
                    : (float)(t - SWIPE_LEAD_US) / (float)SWIPE_MOVE_US;
    }
    if (two) {
        int cx = 960, cy = 471;
        if (swipe.dir >= 0) {
            cx += (int)((to[swipe.dir][0] - from[swipe.dir][0]) * f * 0.5f);
            cy += (int)((to[swipe.dir][1] - from[swipe.dir][1]) * f * 0.5f);
        }
        for (int k = 0; k < 2 && d->touch_count < 2; ++k) {
            d->touches[d->touch_count++] =
                (PadTouch){.x = (uint16_t)clamp_touch(cx + (k ? 320 : -320), 1919),
                           .y = (uint16_t)clamp_touch(cy, 942),
                           .id = (uint8_t)((swipe.two_id + k) & 0x7f)};
        }
        return;
    }
    if (swipe.dir < 0)
        return;
    if (d->touch_count < 2) {
        const int *a = from[swipe.dir], *b = to[swipe.dir];
        d->touches[d->touch_count++] = (PadTouch){.x = (uint16_t)(a[0] + (b[0] - a[0]) * f + 0.5f),
                                                  .y = (uint16_t)(a[1] + (b[1] - a[1]) * f + 0.5f),
                                                  .id = swipe.id};
    }
}

/* Opens the first gamepad SDL knows about; called under lock. */
static SDL_Gamepad *current_gamepad(void)
{
    if (!sdl_ready)
        sdl_ready = SDL_WasInit(SDL_INIT_GAMEPAD)         ? 1
                    : SDL_InitSubSystem(SDL_INIT_GAMEPAD) ? 1
                                                          : -1;
    if (sdl_ready < 0)
        return NULL;
    if (gamepad && !SDL_GamepadConnected(gamepad)) {
        SDL_CloseGamepad(gamepad);
        gamepad = NULL;
    }
    if (!gamepad) {
        int count = 0;
        SDL_JoystickID *ids = SDL_GetGamepads(&count);
        if (ids && count > 0) {
            gamepad = SDL_OpenGamepad(ids[0]);
            if (gamepad) {
                ++connected_count;
                printf("Runtime: gamepad connected: %s\n", SDL_GetGamepadName(gamepad));
            }
        }
        SDL_free(ids);
    }
    return gamepad;
}
/* Button sources: a host button or key and the PS4 button it presses. The defaults below can be
 * changed per PS4 button with ORBIS_PAD_MAP (gamepad) and ORBIS_KEY_MAP (keyboard), e.g.
 * ORBIS_KEY_MAP="cross=Q,square=Left Shift" or ORBIS_PAD_MAP="cross=b,circle=a": comma-separated
 * <ps4 button>=<SDL key or gamepad button name>. A mapped PS4 button loses its default sources;
 * <ps4 button>=None leaves it without any.
 * touchpad_left (alias touchpad) and touchpad_right are the two sides of the touchpad click:
 * photo mode and the pause menu. Back/View (Share on a DualSense) is the right click, and with
 * L1 held the left one. Sticks, triggers, the real touchpad click and the overlay shortcuts are
 * not remapped. */
static const struct {
    const char *name;
    uint32_t ps;
} ps_names[] = {
    {"cross", BTN_CROSS},
    {"circle", BTN_CIRCLE},
    {"square", BTN_SQUARE},
    {"triangle", BTN_TRIANGLE},
    {"l1", BTN_L1},
    {"r1", BTN_R1},
    {"l2", BTN_L2},
    {"r2", BTN_R2},
    {"l3", BTN_L3},
    {"r3", BTN_R3},
    {"options", BTN_OPTIONS},
    {"touchpad", CLICK_LEFT},
    {"touchpad_left", CLICK_LEFT},
    {"touchpad_right", CLICK_RIGHT},
    {"touchpad_topleft", CLICK_TOPLEFT},
    {"up", BTN_UP},
    {"down", BTN_DOWN},
    {"left", BTN_LEFT},
    {"right", BTN_RIGHT},
    {"dodge", DODGE},
    {"rage", RAGE},
    {"grab", GRAB},
    {"swipe_up", SWIPE_UP},
    {"swipe_down", SWIPE_DOWN},
    {"swipe_left", SWIPE_LEFT},
    {"swipe_right", SWIPE_RIGHT},
    {"touch_two", TOUCH_TWO},
};
/* Mouse sources of the keyboard map, numbered above every SDL scancode. Buttons are sampled like
 * keys; the wheel has no held state, so each notch becomes a short press (WHEEL_PRESS_US down,
 * then WHEEL_GAP_US up) that the game sees across several reads. */
enum {
    MOUSE_LEFT = 0x10000,
    MOUSE_RIGHT,
    MOUSE_MIDDLE,
    MOUSE_BACK,
    MOUSE_FORWARD,
    WHEEL_UP,
    WHEEL_DOWN
};
/* A host source and the PS4 button (or host-only source) it presses. */
typedef struct {
    int source;
    uint32_t ps;
} ButtonSource;

/* The sources of a gamepad or of the keyboard and mouse. */
typedef struct {
    ButtonSource entries[48];
    size_t count;
} ButtonMap;
static ButtonMap pad_map = {{
                                {SDL_GAMEPAD_BUTTON_SOUTH, BTN_CROSS},
                                {SDL_GAMEPAD_BUTTON_EAST, BTN_CIRCLE},
                                {SDL_GAMEPAD_BUTTON_WEST, BTN_SQUARE},
                                {SDL_GAMEPAD_BUTTON_NORTH, BTN_TRIANGLE},
                                {SDL_GAMEPAD_BUTTON_LEFT_SHOULDER, BTN_L1},
                                {SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, BTN_R1},
                                {SDL_GAMEPAD_BUTTON_LEFT_STICK, BTN_L3},
                                {SDL_GAMEPAD_BUTTON_RIGHT_STICK, BTN_R3},
                                {SDL_GAMEPAD_BUTTON_START, BTN_OPTIONS},
                                {SDL_GAMEPAD_BUTTON_BACK, CLICK_RIGHT},
                                {SDL_GAMEPAD_BUTTON_TOUCHPAD, BTN_TOUCHPAD},
                                {SDL_GAMEPAD_BUTTON_DPAD_UP, BTN_UP},
                                {SDL_GAMEPAD_BUTTON_DPAD_DOWN, BTN_DOWN},
                                {SDL_GAMEPAD_BUTTON_DPAD_LEFT, BTN_LEFT},
                                {SDL_GAMEPAD_BUTTON_DPAD_RIGHT, BTN_RIGHT},
                            },
                            15};
static ButtonMap key_map = {{
                                {SDL_SCANCODE_SPACE, BTN_CROSS},
                                {SDL_SCANCODE_LSHIFT, BTN_CIRCLE},
                                {MOUSE_LEFT, BTN_SQUARE},
                                {MOUSE_RIGHT, BTN_TRIANGLE},
                                {SDL_SCANCODE_Q, BTN_L1},
                                {SDL_SCANCODE_E, BTN_R1},
                                {SDL_SCANCODE_1, BTN_L2},
                                {SDL_SCANCODE_3, BTN_R2},
                                {SDL_SCANCODE_Z, BTN_L3},
                                {SDL_SCANCODE_X, BTN_R3},
                                {SDL_SCANCODE_ESCAPE, BTN_OPTIONS},
                                {SDL_SCANCODE_TAB, CLICK_LEFT},
                                {SDL_SCANCODE_BACKSPACE, CLICK_RIGHT},
                                {SDL_SCANCODE_I, BTN_UP},
                                {SDL_SCANCODE_K, BTN_DOWN},
                                {SDL_SCANCODE_J, BTN_LEFT},
                                {SDL_SCANCODE_L, BTN_RIGHT},
                                {SDL_SCANCODE_PAGEUP, SWIPE_UP},
                                {SDL_SCANCODE_PAGEDOWN, SWIPE_DOWN},
                                {SDL_SCANCODE_HOME, SWIPE_LEFT},
                                {SDL_SCANCODE_END, SWIPE_RIGHT},
                                {SDL_SCANCODE_KP_8, SWIPE_UP},
                                {SDL_SCANCODE_KP_2, SWIPE_DOWN},
                                {SDL_SCANCODE_KP_4, SWIPE_LEFT},
                                {SDL_SCANCODE_KP_6, SWIPE_RIGHT},
                                {MOUSE_BACK, TOUCH_TWO},
                                {SDL_SCANCODE_KP_5, TOUCH_TWO},
                                {SDL_SCANCODE_P, CLICK_TOPLEFT},
                            },
                            28};
/* The keys of each stick: up, down, left, right. */
static int lstick_scancodes[4] = {SDL_SCANCODE_W, SDL_SCANCODE_S, SDL_SCANCODE_A, SDL_SCANCODE_D};
static int rstick_scancodes[4] = {SDL_SCANCODE_UP, SDL_SCANCODE_DOWN, SDL_SCANCODE_LEFT,
                                  SDL_SCANCODE_RIGHT};

/* `text` without surrounding blanks (the end is cut in place). */
static char *trim(char *text)
{
    while (*text == ' ' || *text == '\t')
        ++text;
    char *end = text + strlen(text);
    while (end > text && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n'))
        *--end = 0;
    return text;
}

/* A wheel notch's press and gap, and the notches that may wait. */
enum {
    WHEEL_PRESS_US = 60000,
    WHEEL_GAP_US = 40000,
    WHEEL_MAX_PENDING = 4
};
/* Mouse source names for ORBIS_KEY_MAP. */
static const struct {
    const char *name;
    int source;
} mouse_names[] = {
    {"Mouse Left", MOUSE_LEFT},     {"LMB", MOUSE_LEFT},
    {"Mouse1", MOUSE_LEFT},         {"Left Mouse Button", MOUSE_LEFT},
    {"Mouse Right", MOUSE_RIGHT},   {"RMB", MOUSE_RIGHT},
    {"Mouse2", MOUSE_RIGHT},        {"Right Mouse Button", MOUSE_RIGHT},
    {"Mouse Middle", MOUSE_MIDDLE}, {"MMB", MOUSE_MIDDLE},
    {"Mouse3", MOUSE_MIDDLE},       {"Middle Mouse Button", MOUSE_MIDDLE},
    {"Mouse Back", MOUSE_BACK},     {"Mouse4", MOUSE_BACK},
    {"XButton1", MOUSE_BACK},       {"Mouse Forward", MOUSE_FORWARD},
    {"Mouse5", MOUSE_FORWARD},      {"XButton2", MOUSE_FORWARD},
    {"Wheel Up", WHEEL_UP},         {"Scroll Up", WHEEL_UP},
    {"WheelUp", WHEEL_UP},          {"Wheel Down", WHEEL_DOWN},
    {"Scroll Down", WHEEL_DOWN},    {"WheelDown", WHEEL_DOWN},
};
/* The mouse source of a name, or 0. */
static int mouse_source(const char *name)
{
    for (size_t i = 0; i < sizeof(mouse_names) / sizeof(*mouse_names); ++i)
        if (!SDL_strcasecmp(name, mouse_names[i].name))
            return mouse_names[i].source;
    return 0;
}

/* Wheel notches not yet played: 0 up, 1 down. */
static SDL_AtomicInt wheel_ticks[2];
/* Each direction's press: phase 0 idle, 1 pressed, 2 gap, until a time. */
static struct {
    int phase;
    uint64_t until;
} wheel_pulse[2];
/* x, y moved since the last read, in 1/16 px (stick prompts, aim). */
static SDL_AtomicInt mouse_motion[2];
/* Runs on the window thread for every queued event (SDL_AddEventWatch): mouse motion (also for the
 * direct mouse look, mouse_look.h) and wheel notches. */
static bool SDLCALL mouse_watch(void *userdata, SDL_Event *event)
{
    (void)userdata;
    if (event->type == SDL_EVENT_MOUSE_MOTION) {
        SDL_AddAtomicInt(&mouse_motion[0], (int)(event->motion.xrel * 16.0f));
        SDL_AddAtomicInt(&mouse_motion[1], (int)(event->motion.yrel * 16.0f));
        mouse_look_add(event->motion.xrel, event->motion.yrel);
        return true;
    }
    if (event->type != SDL_EVENT_MOUSE_WHEEL)
        return true;
    int steps = event->wheel.integer_y;
    if (event->wheel.direction == SDL_MOUSEWHEEL_FLIPPED)
        steps = -steps;
    SDL_AtomicInt *ticks = &wheel_ticks[steps < 0];
    for (int n = steps < 0 ? -steps : steps; n > 0 && SDL_GetAtomicInt(ticks) < WHEEL_MAX_PENDING;
         --n)
        SDL_AddAtomicInt(ticks, 1);
    return true;
}
/* Installs the mouse event watch once the window is up. */
static void watch_wheel(void)
{
    static bool watching;
    if (watching || !SDL_WasInit(SDL_INIT_VIDEO))
        return;
    watching = SDL_AddEventWatch(mouse_watch, NULL);
}
/* Forgets pending wheel notches and mouse motion. */
static void drop_wheel(void)
{
    for (int dir = 0; dir < 2; ++dir) {
        SDL_SetAtomicInt(&wheel_ticks[dir], 0);
        wheel_pulse[dir].phase = 0;
        SDL_SetAtomicInt(&mouse_motion[dir], 0);
    }
}
/* Whether the wheel's direction `dir` is held at `now`; call once per read for each direction. */
static bool wheel_held(int dir, uint64_t now)
{
    if (wheel_pulse[dir].phase == 1 && now >= wheel_pulse[dir].until) {
        wheel_pulse[dir].phase = 2;
        wheel_pulse[dir].until = now + WHEEL_GAP_US;
    }
    if (wheel_pulse[dir].phase == 2 && now >= wheel_pulse[dir].until)
        wheel_pulse[dir].phase = 0;
    if (wheel_pulse[dir].phase == 0 && SDL_GetAtomicInt(&wheel_ticks[dir]) > 0) {
        SDL_AddAtomicInt(&wheel_ticks[dir], -1);
        wheel_pulse[dir].phase = 1;
        wheel_pulse[dir].until = now + WHEEL_PRESS_US;
    }
    return wheel_pulse[dir].phase == 1;
}
/* Whether a keyboard-map source (a scancode or a mouse source) is down. */
static bool source_down(int source, const bool *keys, SDL_MouseButtonFlags mouse,
                        const bool wheel[2])
{
    switch (source) {
    case MOUSE_LEFT:
        return mouse & SDL_BUTTON_LMASK;
    case MOUSE_RIGHT:
        return mouse & SDL_BUTTON_RMASK;
    case MOUSE_MIDDLE:
        return mouse & SDL_BUTTON_MMASK;
    case MOUSE_BACK:
        return mouse & SDL_BUTTON_X1MASK;
    case MOUSE_FORWARD:
        return mouse & SDL_BUTTON_X2MASK;
    case WHEEL_UP:
        return wheel[0];
    case WHEEL_DOWN:
        return wheel[1];
    default:
        return source > 0 && source < SDL_SCANCODE_COUNT && keys[source];
    }
}

/* Scancode of a key name: SDL's names, plus Comma and Equals for the two keys whose own names
 * (',' and '=') are separators of ORBIS_KEY_MAP. */
static int key_source(const char *name)
{
    if (!SDL_strcasecmp(name, "Comma"))
        return SDL_SCANCODE_COMMA;
    if (!SDL_strcasecmp(name, "Equals"))
        return SDL_SCANCODE_EQUALS;
    if (!SDL_strcasecmp(name, "Esc") || !SDL_strcasecmp(name, "Escape"))
        return SDL_SCANCODE_ESCAPE;
    if (!SDL_strcasecmp(name, "Tab"))
        return SDL_SCANCODE_TAB;
    if (!SDL_strcasecmp(name, "Space"))
        return SDL_SCANCODE_SPACE;
    if (!SDL_strcasecmp(name, "Enter") || !SDL_strcasecmp(name, "Return"))
        return SDL_SCANCODE_RETURN;
    if (!SDL_strcasecmp(name, "Backspace") || !SDL_strcasecmp(name, "Back"))
        return SDL_SCANCODE_BACKSPACE;
    if (!SDL_strcasecmp(name, "LShift") || !SDL_strcasecmp(name, "Left Shift"))
        return SDL_SCANCODE_LSHIFT;
    if (!SDL_strcasecmp(name, "RShift") || !SDL_strcasecmp(name, "Right Shift"))
        return SDL_SCANCODE_RSHIFT;
    if (!SDL_strcasecmp(name, "LCtrl") || !SDL_strcasecmp(name, "Left Ctrl") ||
        !SDL_strcasecmp(name, "LeftControl"))
        return SDL_SCANCODE_LCTRL;
    if (!SDL_strcasecmp(name, "RCtrl") || !SDL_strcasecmp(name, "Right Ctrl") ||
        !SDL_strcasecmp(name, "RightControl"))
        return SDL_SCANCODE_RCTRL;
    if (!SDL_strcasecmp(name, "LAlt") || !SDL_strcasecmp(name, "Left Alt"))
        return SDL_SCANCODE_LALT;
    if (!SDL_strcasecmp(name, "RAlt") || !SDL_strcasecmp(name, "Right Alt"))
        return SDL_SCANCODE_RALT;
    return (int)SDL_GetScancodeFromName(name);
}

/* The stick direction (0 up, 1 down, 2 left, 3 right) a keyboard-map name stands for with the prefix
 * "lstick" or "rstick" (forward/up, backward/down, left, right), or -1. */
static int stick_direction(const char *button, const char *prefix)
{
    static const struct {
        const char *suffix;
        int dir;
    } names[] = {{"_forward", 0}, {"_up", 0},   {"_backward", 1},
                 {"_down", 1},    {"_left", 2}, {"_right", 3}};
    const size_t n = strlen(prefix);
    if (SDL_strncasecmp(button, prefix, n))
        return -1;
    for (size_t i = 0; i < sizeof(names) / sizeof(*names); ++i)
        if (!SDL_strcasecmp(button + n, names[i].suffix))
            return names[i].dir;
    return -1;
}

/* Drops every source of a PS4 button from a map. */
static void remove_sources(ButtonMap *map, uint32_t ps)
{
    size_t kept = 0;
    for (size_t i = 0; i < map->count; ++i)
        if (map->entries[i].ps != ps)
            map->entries[kept++] = map->entries[i];
    map->count = kept;
}

/* A keyboard stick key ("lstick_up=W"): 1 when the entry was one (used or not), with *used counted
 * when its key or mouse source is known. */
static int apply_stick_key(const char *button, const char *name, int *used)
{
    int *const sticks[2] = {lstick_scancodes, rstick_scancodes};
    static const char *const prefixes[2] = {"lstick", "rstick"};
    for (int s = 0; s < 2; ++s) {
        const int dir = stick_direction(button, prefixes[s]);
        if (dir < 0)
            continue;
        const int m = *name ? mouse_source(name) : 0;
        const int src = !*name ? -1 : m ? m : key_source(name);
        if (src > 0) {
            sticks[s][dir] = src;
            ++*used;
        }
        return 1;
    }
    return 0;
}

/* Applies a ORBIS_PAD_MAP/ORBIS_KEY_MAP value; returns how many entries were used. Bad entries are
 * logged and skipped, so their PS4 button keeps its default; "<button>=None" leaves a button without
 * any source. */
static int apply_button_map(ButtonMap *map, const char *spec, bool keyboard)
{
    if (!spec || !*spec)
        return 0;
    char copy[1024];
    snprintf(copy, sizeof(copy), "%s", spec);
    int used = 0;
    char *entry = copy;
    while (entry) {
        char *next = strchr(entry, ',');
        if (next)
            *next++ = 0;
        char *eq = strchr(entry, '=');
        if (!eq) {
            if (*trim(entry))
                printf("Runtime: pad map: ignored '%s' (expected button=name)\n", trim(entry));
            entry = next;
            continue;
        }
        *eq = 0;
        const char *button = trim(entry), *name = trim(eq + 1);
        entry = next;
        if (keyboard && apply_stick_key(button, name, &used))
            continue;
        uint32_t ps = 0;
        for (size_t i = 0; i < sizeof(ps_names) / sizeof(*ps_names); ++i)
            if (!SDL_strcasecmp(button, ps_names[i].name))
                ps = ps_names[i].ps;
        if (ps && !SDL_strcasecmp(name, "None")) {
            remove_sources(map, ps);
            ++used;
            continue;
        }
        const int mouse = keyboard && *name ? mouse_source(name) : 0;
        const int source = !*name     ? -1
                           : mouse    ? mouse
                           : keyboard ? key_source(name)
                                      : (int)SDL_GetGamepadButtonFromString(name);
        if (!ps ||
            source <= (keyboard ? (int)SDL_SCANCODE_UNKNOWN : (int)SDL_GAMEPAD_BUTTON_INVALID)) {
            printf("Runtime: pad map: ignored '%s=%s'\n", button, name);
            continue;
        }
        remove_sources(map, ps);
        if (map->count < sizeof(map->entries) / sizeof(*map->entries))
            map->entries[map->count++] = (ButtonSource){source, ps};
        ++used;
    }
    return used;
}

/* Applies ORBIS_PAD_MAP and ORBIS_KEY_MAP once. */
static void load_button_maps(void)
{
    static bool loaded;
    if (loaded)
        return;
    loaded = true;
    const int pad = apply_button_map(&pad_map, getenv("ORBIS_PAD_MAP"), false);
    const int keys = apply_button_map(&key_map, getenv("ORBIS_KEY_MAP"), true);
    if (pad || keys)
        printf("Runtime: pad map: %d gamepad and %d keyboard buttons remapped\n", pad, keys);
}

/* A stick axis from two keys: full one way or the other, or untouched when neither is held. */
static void key_axis(uint8_t *axis, bool negative, bool positive)
{
    if (negative || positive)
        *axis = (uint8_t)(128 - (negative ? 128 : 0) + (positive ? 127 : 0));
}
/* Stick prompts (ORBIS_STICK_PROMPTS; the launcher sets it with Native Translation). keyboard: while
 * the game shows a stick-rotation prompt (src/qte_hook.h), W/A/S/D stop moving the left stick and
 * the player types the prompt's keys instead; a finished sequence makes the game's own rotation
 * check pass. A key of the sequence pressed out of turn starts it again; the prompt's timer still
 * decides when the QTE is lost. ORBIS_QTE_SEQUENCES replaces sequences, e.g.
 * down180cw=D>S>A,360ccw=A>S>D>W (SDL key names joined by >). mouse: the same sequences drawn with
 * the mouse, each move of the menu's mouse prompt distance in a new direction standing for a key
 * (right D, down S, left A, up W). */
/* Prompt timeout, the first rotation prompt type, the rotations, and the longest sequence. */
enum {
    QTE_ACTIVE_US = 150000,
    QTE_FIRST_ROTATION = 4,
    QTE_ROTATIONS = 6,
    QTE_KEYS_MAX = 8
};
/* ORBIS_STICK_PROMPTS modes. */
enum {
    STICK_PROMPTS_OFF,
    STICK_PROMPTS_KEYBOARD,
    STICK_PROMPTS_MOUSE
};
/* Rotation names for ORBIS_QTE_SEQUENCES. */
static const char *const qte_names[QTE_ROTATIONS] = {"up180cw",    "up180ccw", "down180cw",
                                                     "down180ccw", "360cw",    "360ccw"};
/* As the prompts read in play (the game's Down180CW is typed D S A). */
static const char *const qte_defaults[QTE_ROTATIONS] = {"A>W>D", "D>W>A",   "D>S>A",
                                                        "A>S>D", "D>S>A>W", "A>S>D>W"};
/* Each rotation's key sequence. */
static struct {
    int keys[QTE_KEYS_MAX];
    unsigned length;
} qte_sequences[QTE_ROTATIONS];
/* The stick prompt state: mode, the rotation shown, the prompt's frame count and the last read that
 * saw it move (seen), the step reached, fresh (keys already held when the prompt appeared do not
 * count), passed, the keys held, the mouse gesture and the direction key it last stood for. */
static struct {
    int loaded, mode, rotation;
    uint32_t heartbeat;
    uint64_t seen;
    unsigned step;
    bool fresh, passed;
    bool held[SDL_SCANCODE_COUNT];
    float mouse_x, mouse_y;
    int mouse_key;
} qte;
/* Shared with the prompt hooks (qte_hook.h). */
static OrbisQteState orbis_qte;

/* The address of the shared prompt state, for the hooks. */
uintptr_t orbis_qte_state_address(void)
{
    return (uintptr_t)&orbis_qte;
}

/* "D>S>A" into scancodes: the length, or 0 when a key is unknown or the sequence too long. */
static unsigned qte_parse_sequence(const char *text, int *keys)
{
    unsigned n = 0;
    char copy[160];
    if (strlen(text) >= sizeof(copy))
        return 0;
    strcpy(copy, text);
    for (char *name = copy, *next; name; name = next) {
        next = strchr(name, '>');
        if (next)
            *next++ = 0;
        const int key = key_source(trim(name));
        if (n == QTE_KEYS_MAX || key <= SDL_SCANCODE_UNKNOWN || key >= SDL_SCANCODE_COUNT)
            return 0;
        keys[n++] = key;
    }
    return n;
}

/* ORBIS_STICK_PROMPTS and ORBIS_QTE_SEQUENCES, once (bad entries logged and skipped). */
static void qte_load(void)
{
    if (qte.loaded)
        return;
    qte.loaded = 1;
    const char *mode = getenv("ORBIS_STICK_PROMPTS");
    qte.mode = !mode                       ? STICK_PROMPTS_OFF
               : !strcmp(mode, "keyboard") ? STICK_PROMPTS_KEYBOARD
               : !strcmp(mode, "mouse")    ? STICK_PROMPTS_MOUSE
                                           : STICK_PROMPTS_OFF;
    for (unsigned i = 0; i < QTE_ROTATIONS; ++i)
        qte_sequences[i].length = qte_parse_sequence(qte_defaults[i], qte_sequences[i].keys);
    const char *value = getenv("ORBIS_QTE_SEQUENCES");
    char entries[512];
    if (value && strlen(value) < sizeof(entries)) {
        strcpy(entries, value);
        for (char *entry = entries, *next; entry; entry = next) {
            next = strchr(entry, ',');
            if (next)
                *next++ = 0;
            char *keys = strchr(entry, '=');
            unsigned i = 0;
            if (keys) {
                *keys++ = 0;
                while (i < QTE_ROTATIONS && SDL_strcasecmp(trim(entry), qte_names[i]))
                    ++i;
            }
            int parsed[QTE_KEYS_MAX];
            const unsigned n = keys && i < QTE_ROTATIONS ? qte_parse_sequence(keys, parsed) : 0;
            if (n) {
                memcpy(qte_sequences[i].keys, parsed, sizeof(parsed));
                qte_sequences[i].length = n;
            } else if (*trim(entry)) {
                printf("Runtime: stick prompts: ignored '%s'\n", trim(entry));
            }
        }
    }
    if (qte.mode != STICK_PROMPTS_OFF)
        printf("Runtime: stick prompts: %s%s\n",
               qte.mode == STICK_PROMPTS_KEYBOARD ? "keyboard" : "adaptive mouse",
               orbis_qte.block ? "" : " unavailable (prompt hooks not installed)");
}

/* A new prompt: from the first step, nothing held counts. */
static void qte_reset(void)
{
    qte.step = 0;
    qte.passed = false;
    qte.fresh = true;
    qte.rotation = -1;
    __atomic_store_n(&orbis_qte.pass, 0, __ATOMIC_RELAXED);
}

/* The rotation (0..5) the prompt on screen asks for, else -1. A prompt is up while its update
 * keeps counting frames; QTE_ACTIVE_US without a frame ends it (and resets the minigame). */
static int qte_rotation(uint64_t now)
{
    if (!orbis_qte.block)
        return -1;
    const uint32_t beat = __atomic_load_n(&orbis_qte.heartbeat, __ATOMIC_RELAXED);
    if (beat != qte.heartbeat) {
        qte.heartbeat = beat;
        qte.seen = now;
    }
    if (now - qte.seen > QTE_ACTIVE_US) {
        qte_reset();
        return -1;
    }
    const unsigned type =
        *(const volatile uint16_t *)(uintptr_t)(orbis_qte.block + ORBIS_QTE_TYPE_OFFSET);
    return type - QTE_FIRST_ROTATION < QTE_ROTATIONS ? (int)(type - QTE_FIRST_ROTATION) : -1;
}

/* A direction key (pressed or drawn) in the minigame: the next step, or back to the start. */
static void qte_advance(int key, const int *sequence, unsigned length)
{
    if (qte.passed)
        return;
    qte.step = key == sequence[qte.step] ? qte.step + 1 : key == sequence[0];
    if (qte.step == length) {
        qte.passed = true;
        __atomic_store_n(&orbis_qte.pass, 1, __ATOMIC_RELEASE);
    }
}

/* The key the mouse gesture stands for (right D, down S, left A, up W) once it has moved the mouse
 * prompt distance since its last step and turned a new way, else 0. fresh: forget older motion. */
static int qte_mouse_key(bool fresh)
{
    const float dx = SDL_SetAtomicInt(&mouse_motion[0], 0) / 16.0f,
                dy = SDL_SetAtomicInt(&mouse_motion[1], 0) / 16.0f;
    if (fresh) {
        qte.mouse_x = qte.mouse_y = 0;
        qte.mouse_key = 0;
        return 0;
    }
    qte.mouse_x += dx;
    qte.mouse_y += dy;
    const float step = (float)orbisgpu_mouse_prompt_distance();
    if (qte.mouse_x * qte.mouse_x + qte.mouse_y * qte.mouse_y < step * step)
        return 0;
    const float ax = qte.mouse_x < 0 ? -qte.mouse_x : qte.mouse_x,
                ay = qte.mouse_y < 0 ? -qte.mouse_y : qte.mouse_y;
    const int key = ax >= ay ? (qte.mouse_x > 0 ? SDL_SCANCODE_D : SDL_SCANCODE_A)
                             : (qte.mouse_y > 0 ? SDL_SCANCODE_S : SDL_SCANCODE_W);
    qte.mouse_x = qte.mouse_y = 0;
    if (key == qte.mouse_key)
        return 0;
    qte.mouse_key = key;
    return key;
}

/* One read of the stick prompts (keys: SDL's keyboard state); true while they own W/A/S/D. A key
 * listed twice in a sequence is looked at once. */
static bool qte_play(const bool *keys, uint64_t now)
{
    qte_load();
    if (qte.mode == STICK_PROMPTS_OFF)
        return false;
    const int rotation = qte_rotation(now);
    if (rotation < 0)
        return false;
    if (rotation != qte.rotation) {
        qte.rotation = rotation;
        qte.step = 0;
    }
    const int *sequence = qte_sequences[rotation].keys;
    const unsigned length = qte_sequences[rotation].length;
    if (qte.mode == STICK_PROMPTS_MOUSE) {
        const int key = qte_mouse_key(qte.fresh);
        if (key)
            qte_advance(key, sequence, length);
    } else {
        for (unsigned i = 0; i < length; ++i) {
            const int key = sequence[i];
            unsigned first = 0;
            while (sequence[first] != key)
                ++first;
            if (first < i)
                continue;
            const bool pressed = keys[key] && !qte.held[key] && !qte.fresh;
            qte.held[key] = keys[key];
            if (pressed)
                qte_advance(key, sequence, length);
        }
    }
    qte.fresh = false;
    return true;
}

/* ---- Motion sensors (orbisport, 2026-10-26; ported from HayatoG/iss_pc src/runtime_pad.c) ----
 * Orientation quaternion, acceleration in g, angular velocity in rad/s; axes as SDL's: x right,
 * y up, z toward the player. inFamous Second Son opens with a graffiti tutorial: "hold the
 * controller sideways", shake it like a spray can, aim with the motion sensors, R2 sprays. Before
 * this the pad always reported a flat, still controller and the game waited for ever.
 * A controller with sensors (DualShock 4, DualSense, Switch Pro...) reports its gyro and
 * accelerometer through SDL; the orientation integrates the gyro and leans on gravity. Without
 * sensors the tilt is simulated:
 *   keyboard: T / G hold the controller sideways (to one side / the other); while held the arrow
 *   keys aim it (not the camera), Y shakes it, F sprays (R2, as always);
 *   gamepad: "sensor mode", toggled by Share/Capture (ORBIS_MOTION_BUTTON, an SDL button name) or
 *   L3+R3 together: the controller is held on its side, either stick aims it (and stays where it
 *   was left), the bottom face button (cross / A) shakes it, R2 sprays. The sticks and that button
 *   are hidden from the game meanwhile. A notice on screen tells the mode.
 * ORBIS_MOTION=off disables real sensors (the simulation still works). */
/* A quaternion. */
typedef struct {
    float w, x, y, z;
} Quat;

/* The orientation, the simulated roll/pitch/aim, the last sample time, and the sensor settings. */
static struct {
    Quat q;
    float roll, pitch, yaw, aim_pitch;
    uint64_t last_us;
    int sensors, warned, mode, toggle_held;
} motion = {{1, 0, 0, 0}, 0, 0, 0, 0, 0, -1, 0, 0, 0};
/* a * b. */
static Quat quat_mul(Quat a, Quat b)
{
    return (Quat){a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
                  a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
                  a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                  a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}
/* q normalized (identity for zero). */
static Quat quat_norm(Quat q)
{
    float n = sqrtf(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    return n > 0 ? (Quat){q.w / n, q.x / n, q.y / n, q.z / n} : (Quat){1, 0, 0, 0};
}
/* Gravity as seen by the controller for orientation q: rotate world up (0,1,0) by q^-1. */
static void gravity_of(Quat q, float out[3])
{
    Quat c = {q.w, -q.x, -q.y, -q.z}, v = {0, 0, 1, 0};
    Quat r = quat_mul(quat_mul(c, v), q);
    out[0] = r.x;
    out[1] = r.y;
    out[2] = r.z;
}
/* The gamepad button that toggles sensor mode (ORBIS_MOTION_BUTTON, default misc1: Share/Capture). */
static int motion_button(void)
{
    static int button = -2;
    if (button == -2) {
        const char *name = getenv("ORBIS_MOTION_BUTTON");
        button = (int)SDL_GetGamepadButtonFromString(name && *name ? name : "misc1");
    }
    return button;
}
/* A stick's push (-1..1) as an aiming speed (-1..1): nothing inside the dead zone, then the square
 * of the rest, so small pushes are fine and a full one is fast. */
static float aim_curve(float v)
{
    const float dead = 0.15f, a = fabsf(v);
    if (a <= dead)
        return 0.f;
    const float t = fminf((a - dead) / (1.f - dead), 1.f);
    return v < 0 ? -t * t : t * t;
}
/* Real sensors of the gamepad (gyro in rad/s, acceleration in m/s^2), enabled on first use unless
 * ORBIS_MOTION=off. 1 when both were read. */
static int read_sensors(SDL_Gamepad *g, float gyro[3], float accel[3])
{
    if (motion.sensors < 0) {
        const char *e = getenv("ORBIS_MOTION");
        motion.sensors = !(e && !strcmp(e, "off"));
    }
    if (!g || !motion.sensors || !SDL_GamepadHasSensor(g, SDL_SENSOR_GYRO) ||
        !SDL_GamepadHasSensor(g, SDL_SENSOR_ACCEL))
        return 0;
    if (!SDL_GamepadSensorEnabled(g, SDL_SENSOR_GYRO)) {
        SDL_SetGamepadSensorEnabled(g, SDL_SENSOR_GYRO, true);
        SDL_SetGamepadSensorEnabled(g, SDL_SENSOR_ACCEL, true);
        printf("Runtime: motion sensors enabled on %s\n", SDL_GetGamepadName(g));
    }
    return SDL_GetGamepadSensorData(g, SDL_SENSOR_GYRO, gyro, 3) &&
           SDL_GetGamepadSensorData(g, SDL_SENSOR_ACCEL, accel, 3);
}

/* Keeps the simulated aim within about 80 degrees sideways and 70 up or down. */
static void clamp_aim(void)
{
    motion.yaw = fminf(fmaxf(motion.yaw, -1.4f), 1.4f);
    motion.aim_pitch = fminf(fmaxf(motion.aim_pitch, -1.2f), 1.2f);
}

/* The keyboard's simulated tilt: T / G hold the controller on its side, Y shakes it; while T or G
 * holds the can on its side, the arrow keys point it (sample_host leaves the camera alone meanwhile).
 * 1 when T or G is held. */
static int key_tilt(const bool *k, float dt, float *roll, int *shake, int *simulated)
{
    if (k && k[SDL_SCANCODE_T]) {
        *roll = 1.5708f;
        *simulated = 1;
    }
    if (k && k[SDL_SCANCODE_G]) {
        *roll = -1.5708f;
        *simulated = 1;
    }
    if (k && k[SDL_SCANCODE_Y]) {
        *shake = 1;
        *simulated = 1;
    }
    const int key_can = k && (k[SDL_SCANCODE_T] || k[SDL_SCANCODE_G]);
    if (key_can) {
        const float speed = 0.6f;
        motion.yaw -= (float)(k[SDL_SCANCODE_RIGHT] - k[SDL_SCANCODE_LEFT]) * speed * dt;
        motion.aim_pitch += (float)(k[SDL_SCANCODE_UP] - k[SDL_SCANCODE_DOWN]) * speed * dt;
        clamp_aim();
    }
    return key_can;
}

/* The gamepad's sensor mode, toggled by L3+R3 (both hidden from the game) or the motion button: the
 * can on its side, like a spray can; cross / A shakes it; either stick points it while held (a
 * rate, so the aim stays where it was left), right = turn right, up = tip up. The sticks and cross
 * are hidden from the game meanwhile. */
static void gamepad_sensor_mode(PadData *d, SDL_Gamepad *g, float dt, float *roll, int *shake,
                                int *simulated)
{
    const int sticks = SDL_GetGamepadButton(g, SDL_GAMEPAD_BUTTON_LEFT_STICK) &&
                       SDL_GetGamepadButton(g, SDL_GAMEPAD_BUTTON_RIGHT_STICK);
    const int toggle = sticks || (motion_button() >= 0 &&
                                  SDL_GetGamepadButton(g, (SDL_GamepadButton)motion_button()));
    if (toggle && !motion.toggle_held) {
        motion.mode = !motion.mode;
        orbisgpu_toast(motion.mode
                           ? "Sensor mode ON (spray can): cross/A shakes, R2 sprays, a stick aims"
                           : "Sensor mode off");
        printf("Runtime: sensor mode %s\n", motion.mode ? "on" : "off");
    }
    motion.toggle_held = toggle;
    if (sticks)
        d->buttons &= ~(uint32_t)(BTN_L3 | BTN_R3);
    if (!motion.mode)
        return;
    *roll = 1.5708f;
    if (SDL_GetGamepadButton(g, SDL_GAMEPAD_BUTTON_SOUTH))
        *shake = 1;
    float sx = (float)SDL_GetGamepadAxis(g, SDL_GAMEPAD_AXIS_LEFTX) / 32767.f;
    float sy = (float)SDL_GetGamepadAxis(g, SDL_GAMEPAD_AXIS_LEFTY) / 32767.f;
    const float rx = (float)SDL_GetGamepadAxis(g, SDL_GAMEPAD_AXIS_RIGHTX) / 32767.f;
    const float ry = (float)SDL_GetGamepadAxis(g, SDL_GAMEPAD_AXIS_RIGHTY) / 32767.f;
    if (fabsf(rx) > fabsf(sx))
        sx = rx;
    if (fabsf(ry) > fabsf(sy))
        sy = ry;
    const float speed = 1.2f;
    motion.yaw -= aim_curve(sx) * speed * dt;
    motion.aim_pitch -= aim_curve(sy) * speed * dt;
    clamp_aim();
    d->buttons &= ~(uint32_t)BTN_CROSS;
    d->left_x = d->left_y = 128;
    d->right_x = d->right_y = 128;
    *simulated = 1;
}

/* Real sensors: integrate the gyro, then pull slowly toward the measured gravity (complementary
 * filter: the error axis, measured x estimated, applied as a small rotation while the measured
 * acceleration is near 1 g). */
static void integrate_sensors(PadData *d, const float gyro[3], const float accel[3], float dt)
{
    Quat w = {0, gyro[0] * dt * 0.5f, gyro[1] * dt * 0.5f, gyro[2] * dt * 0.5f};
    const Quat dq = quat_mul(motion.q, w);
    motion.q = quat_norm(
        (Quat){motion.q.w + dq.w, motion.q.x + dq.x, motion.q.y + dq.y, motion.q.z + dq.z});
    float a[3] = {accel[0] / 9.80665f, accel[1] / 9.80665f, accel[2] / 9.80665f}, e[3];
    gravity_of(motion.q, e);
    float n = sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    if (n > 0.5f && n < 1.5f) {
        float c[3] = {a[1] * e[2] - a[2] * e[1], a[2] * e[0] - a[0] * e[2],
                      a[0] * e[1] - a[1] * e[0]},
              gain = 0.02f;
        Quat fix = {1, c[0] * gain / n, c[1] * gain / n, c[2] * gain / n};
        motion.q = quat_norm(quat_mul(motion.q, fix));
    }
    for (int i = 0; i < 3; ++i) {
        d->acceleration[i] = a[i];
        d->angular_velocity[i] = gyro[i];
    }
}

/* The shake: ~7 Hz up/down of +-2.5 g along the real vertical (gv: up in the controller's frame), so
 * a can held on its side shakes up and down too, and a wobble about the horizontal axis across the
 * controller's face. */
static void add_shake(PadData *d, const float gv[3], uint64_t now)
{
    const float t = (float)(now % 1000000u) * 1e-6f, s = sinf(t * 6.2831853f * 7.f),
                c = cosf(t * 6.2831853f * 7.f);
    for (int i = 0; i < 3; ++i)
        d->acceleration[i] += 2.5f * s * gv[i];
    const float side[3] = {gv[1], -gv[0], 0.f};
    for (int i = 0; i < 3; ++i)
        d->angular_velocity[i] += 6.f * c * side[i];
}

/* The simulated orientation: eases toward the target roll and pitch so the game sees a turning
 * motion, not a jump (the aim goes back to centre outside sensor mode and the keyboard can); roll is
 * about z (toward the player), pitch about x, turn about y (up). Acceleration is gravity in that
 * orientation, and the gyro rate the turn old^-1 * q since the last sample, in the controller's
 * frame. */
static void simulate_tilt(PadData *d, float roll, float pitch, int shake, int simulated,
                          int key_can, float dt, uint64_t now)
{
    const float rate = dt > 0 ? 1.f - expf(-dt * 12.f) : 1.f;
    const Quat old = motion.q;
    motion.roll += (roll - motion.roll) * rate;
    motion.pitch += (pitch - motion.pitch) * rate;
    if (!motion.mode && !key_can) {
        motion.yaw -= motion.yaw * rate;
        motion.aim_pitch -= motion.aim_pitch * rate;
    }
    const float up = motion.pitch + motion.aim_pitch;
    Quat qr = {cosf(motion.roll * 0.5f), 0, 0, sinf(-motion.roll * 0.5f)};
    Quat qp = {cosf(up * 0.5f), sinf(up * 0.5f), 0, 0};
    Quat qy = {cosf(motion.yaw * 0.5f), 0, sinf(motion.yaw * 0.5f), 0};
    motion.q = quat_norm(quat_mul(qy, quat_mul(qp, qr)));
    float gv[3];
    gravity_of(motion.q, gv);
    for (int i = 0; i < 3; ++i)
        d->acceleration[i] = gv[i];
    if (dt > 0) {
        const Quat dq = quat_mul((Quat){old.w, -old.x, -old.y, -old.z}, motion.q);
        const float sign = dq.w < 0 ? -2.f : 2.f;
        d->angular_velocity[0] = sign * dq.x / dt;
        d->angular_velocity[1] = sign * dq.y / dt;
        d->angular_velocity[2] = sign * dq.z / dt;
    }
    if (shake)
        add_shake(d, gv, now);
    if (simulated && !motion.warned) {
        motion.warned = 1;
        puts("Runtime: simulated controller tilt/shake in use");
    }
}

/* The motion sensors of one read: real sensors when there are some and no simulation is asked for,
 * else the simulated tilt (keyboard or the gamepad's sensor mode); then the orientation. */
static void sample_motion(PadData *d, SDL_Gamepad *g, const bool *k)
{
    const uint64_t now = now_us();
    float dt = motion.last_us ? (float)(now - motion.last_us) * 1e-6f : 0.f;
    if (dt > 0.1f)
        dt = 0.1f;
    motion.last_us = now;
    float gyro[3] = {0, 0, 0}, accel[3] = {0, 0, 0};
    const int real = read_sensors(g, gyro, accel);
    float roll = 0, pitch = 0;
    int shake = 0, simulated = 0;
    const int key_can = key_tilt(k, dt, &roll, &shake, &simulated);
    if (g)
        gamepad_sensor_mode(d, g, dt, &roll, &shake, &simulated);
    if (real && !simulated)
        integrate_sensors(d, gyro, accel, dt);
    else
        simulate_tilt(d, roll, pitch, shake, simulated, key_can, dt, now);
    d->orientation[0] = motion.q.x;
    d->orientation[1] = motion.q.y;
    d->orientation[2] = motion.q.z;
    d->orientation[3] = motion.q.w;
}

/* The gamepad's buttons (through its map), sticks, triggers (a mapped L2/R2 is full; a pulled trigger
 * presses its button) and touchpad fingers. */
static void sample_gamepad(PadData *d, SDL_Gamepad *g)
{
    for (size_t i = 0; i < pad_map.count; ++i)
        if (SDL_GetGamepadButton(g, (SDL_GamepadButton)pad_map.entries[i].source))
            d->buttons |= pad_map.entries[i].ps;
    const uint32_t mapped = d->buttons;
    d->left_x = axis(SDL_GetGamepadAxis(g, SDL_GAMEPAD_AXIS_LEFTX));
    d->left_y = axis(SDL_GetGamepadAxis(g, SDL_GAMEPAD_AXIS_LEFTY));
    d->right_x = axis(SDL_GetGamepadAxis(g, SDL_GAMEPAD_AXIS_RIGHTX));
    d->right_y = axis(SDL_GetGamepadAxis(g, SDL_GAMEPAD_AXIS_RIGHTY));
    d->l2 = trigger(SDL_GetGamepadAxis(g, SDL_GAMEPAD_AXIS_LEFT_TRIGGER));
    d->r2 = trigger(SDL_GetGamepadAxis(g, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER));
    if (d->l2 > 30)
        d->buttons |= BTN_L2;
    if (d->r2 > 30)
        d->buttons |= BTN_R2;
    if (mapped & BTN_L2)
        d->l2 = 255;
    if (mapped & BTN_R2)
        d->r2 = 255;
    if (SDL_GetNumGamepadTouchpads(g) <= 0)
        return;
    const int fingers = SDL_GetNumGamepadTouchpadFingers(g, 0);
    for (int finger = 0; finger < fingers && d->touch_count < 2; ++finger) {
        bool down = false;
        float x = 0, y = 0;
        if (SDL_GetGamepadTouchpadFinger(g, 0, finger, &down, &x, &y, NULL) && down)
            d->touches[d->touch_count++] = (PadTouch){
                .x = touch_axis(x, 1919), .y = touch_axis(y, 942), .id = (uint8_t)finger};
    }
}

/* The keyboard and mouse: their buttons add to the pad's, and a stick follows the keys only while
 * one of them is held. The stick prompts own W/A/S/D while a prompt is up; while T or G holds the
 * controller sideways the arrow keys aim the spray can, not the camera. */
static void sample_keyboard(PadData *d, const bool *k)
{
    const SDL_MouseButtonFlags mouse = SDL_GetMouseState(NULL, NULL);
    const bool wheel[2] = {wheel_held(0, d->timestamp), wheel_held(1, d->timestamp)};
    for (size_t i = 0; i < key_map.count; ++i)
        if (source_down(key_map.entries[i].source, k, mouse, wheel))
            d->buttons |= key_map.entries[i].ps;
    if (d->buttons & BTN_L2)
        d->l2 = 255;
    if (d->buttons & BTN_R2)
        d->r2 = 255;
    if (!qte_play(k, d->timestamp)) {
        key_axis(&d->left_x, source_down(lstick_scancodes[2], k, mouse, wheel),
                 source_down(lstick_scancodes[3], k, mouse, wheel));
        key_axis(&d->left_y, source_down(lstick_scancodes[0], k, mouse, wheel),
                 source_down(lstick_scancodes[1], k, mouse, wheel));
    }
    if (!k[SDL_SCANCODE_T] && !k[SDL_SCANCODE_G]) {
        key_axis(&d->right_x, source_down(rstick_scancodes[2], k, mouse, wheel),
                 source_down(rstick_scancodes[3], k, mouse, wheel));
        key_axis(&d->right_y, source_down(rstick_scancodes[0], k, mouse, wheel),
                 source_down(rstick_scancodes[1], k, mouse, wheel));
    }
}

/* One read of the host's input: neutral (centred sticks, upright, connected), then the gamepad,
 * keyboard and motion sensors. While the settings menu is open the input stays neutral. */
static void sample_host(PadData *d)
{
    memset(d, 0, sizeof(*d));
    d->left_x = d->left_y = d->right_x = d->right_y = 128;
    d->orientation[3] = 1.0f;
    d->connected = 1;
    d->connected_count = connected_count ? connected_count : 1;
    d->timestamp = now_us();
    SDL_Gamepad *g = current_gamepad();
    watch_wheel();
    if (orbisgpu_overlay_captures_input()) {
        drop_wheel();
        return;
    }
    const bool *k = SDL_WasInit(SDL_INIT_VIDEO) ? SDL_GetKeyboardState(NULL) : NULL;
    load_button_maps();
    if (g)
        sample_gamepad(d, g);
    if (k)
        sample_keyboard(d, k);
    sample_motion(d, g, k);
}

/* ORBIS_PAD_FILE=<file>: scripted input for automated runs. The file holds whitespace-separated
 * tokens, re-read when it changes: button names (cross circle square triangle l1 r1 l2 r2 l3 r3
 * options touchpad touchpad_left touchpad_right up down left right) are held while listed;
 * touchpad is the left side; lx= ly= rx= ry= (0..255) override the sticks. An empty file
 * releases everything. */
static struct {
    uint32_t buttons;
    int stick[4];
} injected = {0, {-1, -1, -1, -1}};
/* 1 while a ORBIS_PAD_REPLAY recording plays, 2 once it ended. */
static int replay_armed;
/* 0: (re)start at the next sample. */
static uint64_t replay_start;

/* Reads ORBIS_PAD_FILE when it changed (checked every 20 ms; on Windows mtimes are whole seconds, so
 * the size tells two edits within a second apart); the token "replay" starts ORBIS_PAD_REPLAY. */
static void read_inject(void)
{
    static const char *path;
    static int checked;
    static uint64_t last_check;
    static struct timespec mtime;
    if (!checked) {
        path = getenv("ORBIS_PAD_FILE");
        checked = 1;
    }
    if (!path || !*path)
        return;
    uint64_t now = now_us();
    if (now - last_check < 20000)
        return;
    last_check = now;
    struct stat st;
    if (stat(path, &st) != 0)
        return;
#ifdef _WIN32
    if (st.st_mtime == mtime.tv_sec && st.st_size == mtime.tv_nsec)
        return;
    mtime = (struct timespec){st.st_mtime, (long)st.st_size};
#else
    if (st.st_mtim.tv_sec == mtime.tv_sec && st.st_mtim.tv_nsec == mtime.tv_nsec)
        return;
    mtime = st.st_mtim;
#endif
    FILE *f = fopen(path, "r");
    if (!f)
        return;
    static const char *sticks[] = {"lx=", "ly=", "rx=", "ry="};
    injected.buttons = 0;
    for (int i = 0; i < 4; ++i)
        injected.stick[i] = -1;
    char token[64];
    while (fscanf(f, "%63s", token) == 1) {
        if (!strcmp(token, "replay") && replay_armed != 1) {
            replay_armed = 1;
            replay_start = 0;
        }
        for (size_t i = 0; i < sizeof(ps_names) / sizeof(*ps_names); ++i)
            if (!strcmp(token, ps_names[i].name))
                injected.buttons |= ps_names[i].ps;
        for (int i = 0; i < 4; ++i)
            if (!strncmp(token, sticks[i], 3)) {
                int v = atoi(token + 3);
                injected.stick[i] = v < 0 ? 0 : v > 255 ? 255 : v;
            }
    }
    fclose(f);
    printf("Runtime: pad file: buttons 0x%x sticks %d %d %d %d\n", injected.buttons,
           injected.stick[0], injected.stick[1], injected.stick[2], injected.stick[3]);
}
/* ORBIS_PAD_RECORD=<file>: F9 starts and stops recording the pad state (gamepad or keyboard) with
 * the time since F9; ORBIS_PAD_REPLAY=<file> plays such a recording back, started by the token
 * "replay" in ORBIS_PAD_FILE (scripted tests repeat a route the player ran once). Lines: ms buttons
 * lx ly rx ry l2 r2, written when the state changes. */
/* One recorded pad state. */
typedef struct {
    uint32_t ms, buttons;
    uint8_t axes[4], l2, r2;
} PadSample;

/* The recording: its file, start, and the last state written. */
static FILE *record_file;
static uint64_t record_start;
static PadSample record_last;

/* F9 starts and stops ORBIS_PAD_RECORD; while recording, a changed state is written. */
static void record_sample(const PadData *d)
{
    static const char *path;
    static int checked, f9_was_down;
    if (!checked) {
        path = getenv("ORBIS_PAD_RECORD");
        checked = 1;
    }
    if (!path || !*path || !sdl_ready)
        return;
    const bool *k = SDL_GetKeyboardState(NULL);
    const int f9 = k && k[SDL_SCANCODE_F9];
    if (f9 && !f9_was_down) {
        if (record_file) {
            fclose(record_file);
            record_file = NULL;
            printf("Runtime: pad recording stopped (%s)\n", path);
        } else if ((record_file = fopen(path, "w"))) {
            record_start = now_us();
            memset(&record_last, 0xff, sizeof(record_last));
            printf("Runtime: pad recording started (%s, F9 stops)\n", path);
        }
    }
    f9_was_down = f9;
    if (!record_file)
        return;
    PadSample s = {(uint32_t)((now_us() - record_start) / 1000),
                   d->buttons,
                   {d->left_x, d->left_y, d->right_x, d->right_y},
                   d->l2,
                   d->r2};
    if (s.buttons == record_last.buttons && !memcmp(s.axes, record_last.axes, 4) &&
        s.l2 == record_last.l2 && s.r2 == record_last.r2)
        return;
    record_last = s;
    fprintf(record_file, "%u %u %u %u %u %u %u %u\n", s.ms, s.buttons, s.axes[0], s.axes[1],
            s.axes[2], s.axes[3], s.l2, s.r2);
    fflush(record_file);
}
/* The loaded replay and the next sample. */
static PadSample *replay;
static size_t replay_count, replay_next;

/* While a replay plays: the recorded state at this time replaces the input (loaded on first use;
 * finished 500 ms after the last sample). */
static void replay_sample(PadData *d)
{
    if (!replay_armed)
        return;
    if (!replay_start) {
        static int loaded;
        if (!loaded) {
            loaded = 1;
            const char *path = getenv("ORBIS_PAD_REPLAY");
            FILE *f = path ? fopen(path, "r") : NULL;
            PadSample s;
            unsigned v[8];
            size_t cap = 0;
            while (f && fscanf(f, "%u %u %u %u %u %u %u %u", &v[0], &v[1], &v[2], &v[3], &v[4],
                               &v[5], &v[6], &v[7]) == 8) {
                s = (PadSample){v[0],
                                v[1],
                                {(uint8_t)v[2], (uint8_t)v[3], (uint8_t)v[4], (uint8_t)v[5]},
                                (uint8_t)v[6],
                                (uint8_t)v[7]};
                if (replay_count == cap &&
                    !(replay = realloc(replay, (cap = cap ? cap * 2 : 1024) * sizeof(*replay))))
                    break;
                replay[replay_count++] = s;
            }
            if (f)
                fclose(f);
            printf("Runtime: pad replay of %zu samples from %s\n", replay_count,
                   path ? path : "(unset)");
        }
        replay_start = now_us();
        replay_next = 0;
    }
    const uint32_t ms = (uint32_t)((now_us() - replay_start) / 1000);
    while (replay_next < replay_count && replay[replay_next].ms <= ms)
        ++replay_next;
    if (!replay_next)
        return;
    if (replay_next == replay_count && ms > replay[replay_count - 1].ms + 500) {
        if (replay_armed == 1) {
            puts("Runtime: pad replay finished");
            replay_armed = 2;
        }
        return;
    }
    const PadSample *s = &replay[replay_next - 1];
    d->buttons = s->buttons;
    d->left_x = s->axes[0];
    d->left_y = s->axes[1];
    d->right_x = s->axes[2];
    d->right_y = s->axes[3];
    d->l2 = s->l2;
    d->r2 = s->r2;
}
/* L2 aim (the items, e.g. the Head of Helios' light), in the menu's right stick style.
 * Relative: while L2 is held, moving the mouse pushes the right stick the way it moves, as far as
 * it moves fast (full tilt at AIM_FULL_PX_PER_MS); when the mouse stops the stick is left alone
 * again. A direction holds AIM_HOLD_US after the last movement, over the gaps between mouse reports.
 * Absolute: where the mouse was when L2 was pressed is the centre, and the stick points from it to
 * where the mouse is (full tilt AIM_RADIUS_PX away at 100 %; the offset stops there, so coming back
 * works at once). The menu's sensitivity divides both distances. Reads after the stick prompts, so a
 * prompt drawn with the mouse comes first. */
/* Aim timing and the absolute mode's radius. */
enum {
    AIM_HOLD_US = 40000,
    AIM_STEP_MIN_US = 1000,
    AIM_STEP_MAX_US = 50000,
    AIM_RADIUS_PX = 200
};
/* Mouse speed for a full tilt (relative aim). */
static const float AIM_FULL_PX_PER_MS = 1.2f;

/* The aim state: last read, last movement, the stick it set, whether aiming, and the absolute offset. */
static struct {
    uint64_t last, moved;
    int x, y;
    bool held;
    float offset_x, offset_y;
} aim;
/* The mouse aim mode: ORBIS_MOUSE_LOOK (or ORBIS_MOUSE_AIM) off -> 0, l2 / aim -> 2 (only while L2 is
 * held), else 1 (always). Read once. */
static int mouse_aim_mode(void)
{
    static int aim_mode = -1;
    if (aim_mode >= 0)
        return aim_mode;
    const char *v = getenv("ORBIS_MOUSE_LOOK");
    if (!v || !*v)
        v = getenv("ORBIS_MOUSE_AIM");
    if (v && (!SDL_strcasecmp(v, "0") || !SDL_strcasecmp(v, "off") || !SDL_strcasecmp(v, "none") ||
              !SDL_strcasecmp(v, "false")))
        aim_mode = 0;
    else if (v && (!SDL_strcasecmp(v, "l2") || !SDL_strcasecmp(v, "aim")))
        aim_mode = 2;
    else
        aim_mode = 1;
    return aim_mode;
}

/* Absolute aim: the right stick points from the centre (where aiming began) to the mouse, the offset
 * stopping at the radius. */
static void absolute_aim(PadData *d, float dx, float dy, float sensitivity)
{
    const float radius = AIM_RADIUS_PX / sensitivity;
    aim.offset_x += dx;
    aim.offset_y += dy;
    const float length = sqrtf(aim.offset_x * aim.offset_x + aim.offset_y * aim.offset_y);
    if (length > radius) {
        aim.offset_x *= radius / length;
        aim.offset_y *= radius / length;
    }
    if (aim.offset_x != 0 || aim.offset_y != 0) {
        d->right_x = (uint8_t)(128 + (int)(aim.offset_x * 127 / radius));
        d->right_y = (uint8_t)(128 + (int)(aim.offset_y * 127 / radius));
    }
}

/* Relative aim: the right stick pushed the way the mouse moved, as far as it moved fast, held
 * AIM_HOLD_US after the last movement. */
static void relative_aim(PadData *d, float dx, float dy, uint64_t step, float sensitivity)
{
    if (dx != 0 || dy != 0) {
        step = step < AIM_STEP_MIN_US   ? AIM_STEP_MIN_US
               : step > AIM_STEP_MAX_US ? AIM_STEP_MAX_US
                                        : step;
        const float scale = 127.0f * 1000.0f * sensitivity / (AIM_FULL_PX_PER_MS * (float)step);
        const float x = dx * scale, y = dy * scale;
        aim.x = x > 127 ? 127 : x < -128 ? -128 : (int)x;
        aim.y = y > 127 ? 127 : y < -128 ? -128 : (int)y;
        aim.moved = d->timestamp;
    }
    if (aim.moved && d->timestamp - aim.moved < AIM_HOLD_US) {
        d->right_x = (uint8_t)(128 + aim.x);
        d->right_y = (uint8_t)(128 + aim.y);
    }
}

/* The mouse aims the right stick (in the menu's style and sensitivity), unless it is off, a game
 * hook turns the camera with the mouse itself (mouse_look.h: no emulated stick), or in L2 mode L2 is
 * up. A new aim starts its centre where the mouse is. */
static void apply_mouse_aim(PadData *d)
{
    const float dx = SDL_SetAtomicInt(&mouse_motion[0], 0) / 16.0f,
                dy = SDL_SetAtomicInt(&mouse_motion[1], 0) / 16.0f;
    const uint64_t step = d->timestamp - aim.last;
    aim.last = d->timestamp;
    const int mode = mouse_aim_mode();
    if (mode == 0)
        return;
    if (mouse_look_owned() || (mode == 2 && !(d->buttons & BTN_L2))) {
        aim.moved = 0;
        aim.held = false;
        return;
    }
    if (!aim.held) {
        aim.held = true;
        aim.offset_x = aim.offset_y = 0;
    }
    const float sensitivity = orbisgpu_mouse_aim_sensitivity() / 100.0f;
    if (orbisgpu_mouse_aim_style() == 1)
        absolute_aim(d, dx, dy, sensitivity);
    else
        relative_aim(d, dx, dy, step, sensitivity);
}

/* The pause key (touchpad right without L1, which is photo mode) lets go of the window's mouse
 * lock while the game's pause menu is up, and takes it back (gpu/shim/window.cpp). */
static void note_pause_key(const PadData *d)
{
    static bool held;
    const bool pause = (d->buttons & CLICK_RIGHT) && !(d->buttons & BTN_L1);
    if (pause && !held)
        orbisgpu_mouse_pause_key();
    held = pause;
}

/* One source for two buttons pressed in the same read (ORBIS_KEY_MAP "rage=<key>", "grab=<key>"):
 * L3 + R3 for Rage of Sparta, L1 + Circle for the grab. */
static void apply_combos(PadData *d)
{
    static const struct {
        uint32_t action, buttons;
    } combos[] = {{RAGE, BTN_L3 | BTN_R3}, {GRAB, BTN_L1 | BTN_CIRCLE}};
    for (size_t i = 0; i < sizeof(combos) / sizeof(*combos); ++i)
        if (d->buttons & combos[i].action)
            d->buttons = (d->buttons & ~combos[i].action) | combos[i].buttons;
}

/* Dodge (ORBIS_KEY_MAP "dodge=<key>"): SpartanPort evades toward where the right stick is pushed.
 * While the dodge source is held the right stick points where the left stick does (WASD), at full
 * tilt, or straight back (toward the camera) when standing still; a tap holds it DODGE_MIN_US so
 * the game sees it. */
/* A tap's minimum hold, and the left-stick dead zone. */
enum {
    DODGE_MIN_US = 80000,
    DODGE_DEADZONE = 40
};
/* The dodge: held, held until, and its right stick. */
static struct {
    bool held;
    uint64_t until;
    uint8_t x, y;
} dodge = {false, 0, 128, 255};

/* Ends any dodge. */
static void reset_dodge(void)
{
    dodge.held = false;
    dodge.until = 0;
}
/* Plays the dodge source of this read. */
static void apply_dodge(PadData *d)
{
    const bool held = (d->buttons & DODGE) != 0;
    d->buttons &= ~DODGE;
    if (held) {
        int dx = d->left_x - 128, dy = d->left_y - 128;
        if (abs(dx) < DODGE_DEADZONE && abs(dy) < DODGE_DEADZONE) {
            dx = 0;
            dy = 127;
        }
        const int reach = abs(dx) > abs(dy) ? abs(dx) : abs(dy);
        const int x = 128 + dx * 128 / reach, y = 128 + dy * 128 / reach;
        dodge.x = (uint8_t)(x < 0 ? 0 : x > 255 ? 255 : x);
        dodge.y = (uint8_t)(y < 0 ? 0 : y > 255 ? 255 : y);
        if (!dodge.held)
            dodge.until = d->timestamp + DODGE_MIN_US;
    }
    dodge.held = held;
    if (held || d->timestamp < dodge.until) {
        d->right_x = dodge.x;
        d->right_y = dodge.y;
    }
}

/* R3 + L1 + R1 goes through the engine frame rates live (60 for spots that break at a higher
 * rate). The three stay hidden from the game until each one is released: a stray R1 grabs. */
enum {
    ENGINE_FPS_COMBO = BTN_R3 | BTN_L1 | BTN_R1
};
/* The combo buttons still hidden, and whether the combo is held. */
static uint32_t engine_fps_hidden;
static bool engine_fps_held;

/* Plays the engine frame rate combo. */
static void engine_fps_combo(PadData *d)
{
    const bool held = (d->buttons & ENGINE_FPS_COMBO) == ENGINE_FPS_COMBO;
    if (held && !engine_fps_held) {
        orbisgpu_engine_fps_cycle();
        engine_fps_hidden = ENGINE_FPS_COMBO;
    }
    engine_fps_held = held;
    engine_fps_hidden &= d->buttons;
    d->buttons &= ~engine_fps_hidden;
}
/* After the menu or the text dialog closes, buttons still held (the Cross that accepted a
 * name) stay hidden until released: the game would take them as a new press. */
static int hold_after_capture;

/* One read: the host's input, then (unless the menu captures input) the recording with the click
 * sources as they are (a replay plays them again), the pad file and replay, and the host-only
 * actions; buttons held across a menu stay hidden. */
static void sample(PadData *d)
{
    sample_host(d);
    if (orbisgpu_overlay_captures_input()) {
        hold_after_capture = 1;
        click.side = -1;
        reset_dodge();
        reset_swipe();
        return;
    }
    record_sample(d);
    read_inject();
    replay_sample(d);
    d->buttons |= injected.buttons;
    if (injected.buttons & BTN_L2)
        d->l2 = 255;
    if (injected.buttons & BTN_R2)
        d->r2 = 255;
    uint8_t *axes[4] = {&d->left_x, &d->left_y, &d->right_x, &d->right_y};
    for (int i = 0; i < 4; ++i)
        if (injected.stick[i] >= 0)
            *axes[i] = (uint8_t)injected.stick[i];
    apply_combos(d);
    apply_dodge(d);
    apply_mouse_aim(d);
    note_pause_key(d);
    engine_fps_combo(d);
    play_swipe(d);
    play_click(d);
    if (hold_after_capture) {
        if (d->buttons)
            d->buttons = 0;
        else
            hold_after_capture = 0;
    }
}

/* scePadInit. */
static ORBIS_ABI int32_t pad_init(void)
{
    pthread_mutex_lock(&lock);
    initialized = 1;
    pthread_mutex_unlock(&lock);
    return 0;
}
/* scePadOpen: user 1's standard (0) or special (2) port, once. */
static ORBIS_ABI int32_t pad_open(int32_t user, int32_t type, int32_t index, const void *param)
{
    (void)param;
    if (!initialized)
        return ERR_NOT_INITIALIZED;
    if (user != 1)
        return ERR_INVALID_ARG;
    if (type != 0 && type != 2)
        return ERR_INVALID_ARG;
    if (index)
        return ERR_INVALID_ARG;
    pthread_mutex_lock(&lock);
    int already = opened;
    opened = 1;
    pthread_mutex_unlock(&lock);
    if (already)
        return ERR_ALREADY_OPENED;
    puts("Runtime: pad opened for user 1 (SDL gamepad or keyboard)");
    return PAD_HANDLE;
}
/* 0 for the open pad's handle, else INVALID_HANDLE. */
static ORBIS_ABI int32_t pad_ok_handle(int32_t handle)
{
    return handle == PAD_HANDLE && opened ? 0 : ERR_INVALID_HANDLE;
}

/* scePadClose. */
static ORBIS_ABI int32_t pad_close(int32_t handle)
{
    if (pad_ok_handle(handle))
        return ERR_INVALID_HANDLE;
    opened = 0;
    return 0;
}
/* scePadReadState: samples the input now. */
static ORBIS_ABI int32_t pad_read_state(int32_t handle, PadData *data)
{
    if (pad_ok_handle(handle))
        return ERR_INVALID_HANDLE;
    if (!data)
        return ERR_INVALID_ARG;
    pthread_mutex_lock(&lock);
    sample(data);
    pthread_mutex_unlock(&lock);
    return 0;
}
/* scePadRead, a buffered read: the port samples once per call, so one entry is returned. */
static ORBIS_ABI int32_t pad_read(int32_t handle, PadData *data, int32_t count)
{
    if (pad_ok_handle(handle))
        return ERR_INVALID_HANDLE;
    if (!data || count < 1 || count > 64)
        return ERR_INVALID_ARG;
    pad_read_state(handle, data);
    return 1;
}
/* scePadGetControllerInformation: a DualShock 4's touchpad and dead zones. */
static ORBIS_ABI int32_t pad_info(int32_t handle, ControllerInfo *info)
{
    if (pad_ok_handle(handle))
        return ERR_INVALID_HANDLE;
    if (!info)
        return ERR_INVALID_ARG;
    memset(info, 0, sizeof(*info));
    info->pixel_density = 44.86f;
    info->resolution_x = 1920;
    info->resolution_y = 943;
    info->dead_zone_left = info->dead_zone_right = 2;
    info->connection_type = 0;
    info->connected = 1;
    info->device_class = 0;
    pthread_mutex_lock(&lock);
    current_gamepad();
    info->connected_count = connected_count ? connected_count : 1;
    pthread_mutex_unlock(&lock);
    return 0;
}
/* scePadSetVibration: the game's motors on the gamepad, scaled by the menu's vibration strength (0:
 * off). */
static ORBIS_ABI int32_t pad_vibration(int32_t handle, const uint8_t *param)
{
    if (pad_ok_handle(handle))
        return ERR_INVALID_HANDLE;
    if (!param)
        return ERR_INVALID_ARG;
    pthread_mutex_lock(&lock);
    SDL_Gamepad *g = current_gamepad();
    const unsigned percent = (unsigned)orbisgpu_vibration_percent();
    if (g)
        SDL_RumbleGamepad(g, (uint16_t)(param[0] * 257u * percent / 100u),
                          (uint16_t)(param[1] * 257u * percent / 100u), 1000);
    pthread_mutex_unlock(&lock);
    return 0;
}
/* Settings the pad accepts and ignores (a flag): 0 for the open pad. */
static ORBIS_ABI int32_t pad_ok_handle_flag(int32_t handle, uint8_t flag)
{
    (void)flag;
    return pad_ok_handle(handle);
}

/* scePadSetLightBar: accepted (the colour is not shown). */
static ORBIS_ABI int32_t pad_light_bar(int32_t handle, const uint8_t *rgb)
{
    if (pad_ok_handle(handle))
        return ERR_INVALID_HANDLE;
    (void)rgb;
    return 0;
}

/* The name of a face button label. */
static const char *label_name(SDL_GamepadButtonLabel label)
{
    switch (label) {
    case SDL_GAMEPAD_BUTTON_LABEL_A:
        return "a";
    case SDL_GAMEPAD_BUTTON_LABEL_B:
        return "b";
    case SDL_GAMEPAD_BUTTON_LABEL_X:
        return "x";
    case SDL_GAMEPAD_BUTTON_LABEL_Y:
        return "y";
    case SDL_GAMEPAD_BUTTON_LABEL_CROSS:
        return "cross";
    case SDL_GAMEPAD_BUTTON_LABEL_CIRCLE:
        return "circle";
    case SDL_GAMEPAD_BUTTON_LABEL_SQUARE:
        return "square";
    case SDL_GAMEPAD_BUTTON_LABEL_TRIANGLE:
        return "triangle";
    default:
        return "unknown";
    }
}
/* probe --gamepad: runs before any game state exists, so it uses its own SDL gamepad and leaves
 * the lock and statics above alone. Launchers parse this line; keep the format. No event loop runs
 * yet, so pads show up only after a pump: polled for about 300 ms. 1 when a gamepad was found. */
int runtime_pad_describe(void)
{
    SDL_Gamepad *g = NULL;
    const bool ready = SDL_InitSubSystem(SDL_INIT_GAMEPAD);
    for (int waited = 0; ready && !g && waited < 30; ++waited) {
        SDL_PumpEvents();
        int count = 0;
        SDL_JoystickID *ids = SDL_GetGamepads(&count);
        if (ids && count > 0)
            g = SDL_OpenGamepad(ids[0]);
        SDL_free(ids);
        if (!g)
            SDL_Delay(10);
    }
    if (!g)
        puts("Gamepad: none");
    else {
        const char *type = SDL_GetGamepadStringForType(SDL_GetGamepadType(g));
        const char *name = SDL_GetGamepadName(g);
        printf("Gamepad: type=%s south=%s east=%s west=%s north=%s name=%s\n",
               type ? type : "unknown",
               label_name(SDL_GetGamepadButtonLabel(g, SDL_GAMEPAD_BUTTON_SOUTH)),
               label_name(SDL_GetGamepadButtonLabel(g, SDL_GAMEPAD_BUTTON_EAST)),
               label_name(SDL_GetGamepadButtonLabel(g, SDL_GAMEPAD_BUTTON_WEST)),
               label_name(SDL_GetGamepadButtonLabel(g, SDL_GAMEPAD_BUTTON_NORTH)),
               name ? name : "unknown");
        SDL_CloseGamepad(g);
    }
    if (ready)
        SDL_QuitSubSystem(SDL_INIT_GAMEPAD);
    return g != NULL;
}

/* ---- exports ---- */
ORBIS_EXPORT("scePadSetLightBar", libScePad, pad_light_bar, implemented)
ORBIS_EXPORT("scePadResetLightBar", libScePad, pad_ok_handle, implemented)
ORBIS_EXPORT("scePadInit", libScePad, pad_init, implemented)
ORBIS_EXPORT("scePadOpen", libScePad, pad_open, implemented)
ORBIS_EXPORT("scePadClose", libScePad, pad_close, implemented)
ORBIS_EXPORT("scePadReadState", libScePad, pad_read_state, implemented)
ORBIS_EXPORT("scePadRead", libScePad, pad_read, implemented)
ORBIS_EXPORT("scePadGetControllerInformation", libScePad, pad_info, implemented)
ORBIS_EXPORT("scePadSetVibration", libScePad, pad_vibration, implemented)
ORBIS_EXPORT("scePadResetOrientation", libScePad, pad_ok_handle, implemented)
ORBIS_EXPORT("scePadSetAngularVelocityDeadbandState", libScePad, pad_ok_handle_flag, implemented)
ORBIS_EXPORT("scePadSetTiltCorrectionState", libScePad, pad_ok_handle_flag, implemented)
ORBIS_EXPORT("scePadSetMotionSensorState", libScePad, pad_ok_handle_flag, implemented)
