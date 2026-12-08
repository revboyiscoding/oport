// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// spartanport: SDL3 window for the Vulkan swapchain (X11 or Wayland).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <SDL3/SDL.h>
#include "common/assert.h"
#include "common/logging/log.h"
#include "sdl_window.h"
#include "orbis_overlay.h"
#include "orbis_graphics.h"
#include "orbis_settings.h"

namespace Frontend
{

/* spartanport: set by the pause key (any thread), cleared by it or a click in the window. */
static std::atomic<bool> mouse_paused{false};

/* Toggles the mouse pause (the pause key). */
void ToggleMousePause()
{
    mouse_paused.store(!mouse_paused.load(std::memory_order_relaxed), std::memory_order_relaxed);
}

/* spartanport: the display the window opens on. ORBIS_MONITOR is an index into SDL_GetDisplays()
 * (the same order a launcher's list would use); absent or empty means the primary display. An
 * invalid, negative or out-of-range value falls back to the primary with a diagnostic.
 * SDL_WINDOWPOS_CENTERED is SDL_WINDOWPOS_CENTERED_DISPLAY(0), so the primary stays the safe
 * default on every path. */
static SDL_DisplayID MonitorDisplay()
{
    const char *value = std::getenv("ORBIS_MONITOR");
    const int index = OrbisGraphics::ParseMonitor(value ? value : "");
    if (index == OrbisGraphics::PrimaryMonitor) {
        if (value && value[0]) {
            LOG_WARNING(Frontend,
                        "ORBIS_MONITOR \"{}\" is not a monitor index; using the primary display",
                        value);
        }
        return SDL_GetPrimaryDisplay();
    }
    int count = 0;
    SDL_DisplayID *displays = SDL_GetDisplays(&count);
    if (!displays || count == 0) {
        LOG_WARNING(Frontend, "No displays available; using the primary display");
        SDL_free(displays);
        return SDL_GetPrimaryDisplay();
    }
    if (index < 0 || index >= count) {
        LOG_WARNING(Frontend,
                    "ORBIS_MONITOR {} is out of range for {} display(s); using the primary display",
                    value, count);
        SDL_free(displays);
        return SDL_GetPrimaryDisplay();
    }
    const SDL_DisplayID chosen = displays[index];
    SDL_free(displays);
    return chosen;
}

/* spartanport: a window opens at the render resolution chosen in the launcher (or the in-game
 * menu), fitted to the chosen display's usable area (with room for the title bar); one too large
 * opens maximized, restoring to that size shrunk to fit. The picture is scaled to the window either
 * way. True when shrunk. */
static bool StartSize(s32 &width, s32 &height, SDL_DisplayID display)
{
    constexpr int title_room = 48;
    const std::vector<std::string> names = OrbisGraphics::ResolutionNames();
    const int index =
        std::clamp(OrbisSettings::Get().render_resolution.load(), 0, int(names.size()) - 1);
    const auto [w, h] = OrbisGraphics::ResolutionSize(names[index]);
    double scale = 1.0;
    SDL_Rect usable{};
    if (SDL_GetDisplayUsableBounds(display, &usable) && usable.w > 0 && usable.h > title_room) {
        scale = std::min({1.0, double(usable.w) / w, double(usable.h - title_room) / h});
    }
    width = std::max(320, int(w * scale));
    height = std::max(180, int(h * scale));
    return scale < 1.0;
}

/* The window system and handles of an SDL window, for the Vulkan surface (Windows, X11 or Wayland;
 * any other driver stops). */
static WindowSystemInfo ReadWindowSystemInfo(SDL_Window *window, const char *driver)
{
    WindowSystemInfo info{};
    const SDL_PropertiesID wp = SDL_GetWindowProperties(window);
#ifdef _WIN32
    if (driver && !std::strcmp(driver, "windows")) {
        info.type = WindowSystemType::Windows;
        info.render_surface =
            SDL_GetPointerProperty(wp, SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr);
        return info;
    }
#endif
    if (driver && !std::strcmp(driver, "x11")) {
        info.type = WindowSystemType::X11;
        info.display_connection =
            SDL_GetPointerProperty(wp, SDL_PROP_WINDOW_X11_DISPLAY_POINTER, nullptr);
        info.render_surface = reinterpret_cast<void *>(
            SDL_GetNumberProperty(wp, SDL_PROP_WINDOW_X11_WINDOW_NUMBER, 0));
    } else if (driver && !std::strcmp(driver, "wayland")) {
        info.type = WindowSystemType::Wayland;
        info.display_connection =
            SDL_GetPointerProperty(wp, SDL_PROP_WINDOW_WAYLAND_DISPLAY_POINTER, nullptr);
        info.render_surface =
            SDL_GetPointerProperty(wp, SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER, nullptr);
    } else {
        UNREACHABLE_MSG("Unsupported SDL video driver {}", driver ? driver : "(none)");
    }
    return info;
}

/* Opens the window on the chosen display at its start size, resizable, maximized when too large.
 * Gamepads are sampled by the pad library (pad.c); their events are pumped here with the window's.
 * spartanport: the window gets the game's own icon (ORBIS_WINDOW_ICON: sce_sys/icon0.png as a BMP,
 * SDL's built-in format); ORBIS_FULLSCREEN=1 (older launchers) still asks
 * for borderless fullscreen; the system cursor is hidden while the game runs. */
WindowSDL::WindowSDL(s32 width_, s32 height_, const char *title) : width{width_}, height{height_}
{
    if (!SDL_InitSubSystem(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD)) {
        UNREACHABLE_MSG("Failed to initialize SDL video: {}", SDL_GetError());
    }
    const SDL_DisplayID display = MonitorDisplay();
    const bool too_large = StartSize(width_, height_, display);
    SDL_PropertiesID props = SDL_CreateProperties();
    SDL_SetStringProperty(props, SDL_PROP_WINDOW_CREATE_TITLE_STRING, title);
    SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_X_NUMBER,
                          SDL_WINDOWPOS_CENTERED_DISPLAY(display));
    SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_Y_NUMBER,
                          SDL_WINDOWPOS_CENTERED_DISPLAY(display));
    SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_WIDTH_NUMBER, width_);
    SDL_SetNumberProperty(props, SDL_PROP_WINDOW_CREATE_HEIGHT_NUMBER, height_);
    SDL_SetBooleanProperty(props, SDL_PROP_WINDOW_CREATE_RESIZABLE_BOOLEAN, true);
    SDL_SetBooleanProperty(props, SDL_PROP_WINDOW_CREATE_MAXIMIZED_BOOLEAN, too_large);
    SDL_SetBooleanProperty(props, SDL_PROP_WINDOW_CREATE_VULKAN_BOOLEAN, true);
    base_title = title;
    window = SDL_CreateWindowWithProperties(props);
    SDL_DestroyProperties(props);
    ASSERT_MSG(window, "Failed to create window: {}", SDL_GetError());
    if (const char *icon_path = std::getenv("ORBIS_WINDOW_ICON")) {
        if (SDL_Surface *icon = SDL_LoadBMP(icon_path)) {
            SDL_SetWindowIcon(window, icon);
            SDL_DestroySurface(icon);
        }
    }
    const char *driver = SDL_GetCurrentVideoDriver();
    window_info = ReadWindowSystemInfo(window, driver);
    if (const char *fullscreen = std::getenv("ORBIS_FULLSCREEN");
        fullscreen && fullscreen[0] == '1' &&
        OrbisSettings::Get().display_mode == OrbisGraphics::Windowed) {
        OrbisSettings::Get().display_mode = OrbisGraphics::Borderless;
    }
    ApplyDisplayMode(OrbisSettings::Get().display_mode);
    SDL_HideCursor();
    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(window, &w, &h);
    width = w;
    height = h;
    LOG_INFO(Frontend, "Window {}x{} on {}", w, h, driver);
}

/* Windowed, borderless (desktop-sized, no mode change) or exclusive fullscreen at the desktop
 * mode. Window thread only (SDL). The swapchain follows the size events. */
void WindowSDL::ApplyDisplayMode(int mode)
{
    display_mode = mode;
    if (mode == OrbisGraphics::Windowed) {
        SDL_SetWindowFullscreen(window, false);
    } else {
        const SDL_DisplayMode *desktop = SDL_GetDesktopDisplayMode(SDL_GetDisplayForWindow(window));
        const bool exclusive = mode == OrbisGraphics::Fullscreen && desktop;
        if (!SDL_SetWindowFullscreenMode(window, exclusive ? desktop : nullptr)) {
            LOG_WARNING(Frontend, "Fullscreen mode: {}", SDL_GetError());
        }
        SDL_SetWindowFullscreen(window, true);
    }
    SDL_SyncWindow(window);
    std::printf("Window: %s\n", OrbisGraphics::DisplayModeNames[mode]);
}

/* Destroys the window. */
WindowSDL::~WindowSDL()
{
    SDL_DestroyWindow(window);
}

/* Asks for text input (any thread); the window thread starts it. */
void WindowSDL::BeginTextInput(const std::string &initial, const std::string &prompt)
{
    std::scoped_lock lock{text_mutex};
    text = initial;
    text_prompt = prompt;
    text_state = 0;
    text_requested = true;
}

/* The text so far and the state (0 typing, 1 confirmed, 2 cancelled). */
int WindowSDL::PollTextInput(std::string &out)
{
    std::scoped_lock lock{text_mutex};
    out = text;
    return text_state;
}

/* Shows the prompt and the typed text in the title bar (and the overlay's text entry). */
void WindowSDL::UpdateTextTitle()
{
    const std::string title = text_active ? base_title + " \u2014 " + text_prompt + ": " + text +
                                                "_  (Enter = OK, Esc = cancel)"
                                          : base_title;
    SDL_SetWindowTitle(window, title.c_str());
    OrbisOverlay::SetTextEntry(text_active, text_prompt, text);
}

/* Starts a text input asked for by another thread (SDL text input must be toggled from the window
 * thread). */
void WindowSDL::StartRequestedTextInput()
{
    std::scoped_lock lock{text_mutex};
    if (text_requested) {
        text_requested = false;
        text_active = true;
        SDL_StartTextInput(window);
        UpdateTextTitle();
    }
}

/* Ends the text input with a state (1 confirmed, 2 cancelled); text_mutex held. */
void WindowSDL::FinishTextLocked(int state)
{
    text_state = state;
    text_active = false;
    SDL_StopTextInput(window);
}

/* An event of the text input: typed text, Backspace (one UTF-8 code point), Enter or Escape; the
 * controller finishes it too: Cross (A) accepts, Circle (B) cancels. True when the event was the
 * text input's. */
bool WindowSDL::HandleTextEvent(const SDL_Event &event)
{
    if (!text_active) {
        return false;
    }
    if (event.type == SDL_EVENT_TEXT_INPUT || event.type == SDL_EVENT_KEY_DOWN) {
        std::scoped_lock lock{text_mutex};
        if (event.type == SDL_EVENT_TEXT_INPUT) {
            text += event.text.text;
        } else if (event.key.key == SDLK_BACKSPACE && !text.empty()) {
            size_t cut = text.size() - 1;
            while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80)
                --cut;
            text.erase(cut);
        } else if (event.key.key == SDLK_RETURN || event.key.key == SDLK_KP_ENTER ||
                   event.key.key == SDLK_ESCAPE) {
            FinishTextLocked(event.key.key == SDLK_ESCAPE ? 2 : 1);
        }
        UpdateTextTitle();
        return true;
    }
    if (event.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN &&
        (event.gbutton.button == SDL_GAMEPAD_BUTTON_SOUTH ||
         event.gbutton.button == SDL_GAMEPAD_BUTTON_EAST)) {
        std::scoped_lock lock{text_mutex};
        FinishTextLocked(event.gbutton.button == SDL_GAMEPAD_BUTTON_SOUTH ? 1 : 2);
        UpdateTextTitle();
        return true;
    }
    return false;
}

/* The window's size in pixels into width / height (only a positive size when `only_positive`). */
void WindowSDL::ReadPixelSize(bool only_positive)
{
    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(window, &w, &h);
    if (!only_positive || (w > 0 && h > 0)) {
        width = w;
        height = h;
    }
}

/* A window event: size, minimized / restored, closed; a click in the window takes the mouse back. */
void WindowSDL::HandleWindowEvent(const SDL_Event &event)
{
    switch (event.type) {
    case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
    case SDL_EVENT_WINDOW_RESIZED:
        ReadPixelSize(false);
        break;
    case SDL_EVENT_WINDOW_MINIMIZED:
    case SDL_EVENT_WINDOW_HIDDEN:
    case SDL_EVENT_WINDOW_OCCLUDED:
        is_minimized.store(true, std::memory_order_release);
        break;
    case SDL_EVENT_WINDOW_RESTORED:
    case SDL_EVENT_WINDOW_SHOWN:
    case SDL_EVENT_WINDOW_EXPOSED:
        is_minimized.store(false, std::memory_order_release);
        ReadPixelSize(true);
        break;
    case SDL_EVENT_QUIT:
    case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
        is_open = false;
        break;
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
        mouse_paused = false;
        break;
    default:
        break;
    }
}

/* spartanport: while the game has the mouse it stays in the window (relative mode: hidden, no
 * edges, so a click cannot land on another monitor); the save list, a text dialog, another
 * window or the game's pause menu (the pause key) get it back. Taken back, it starts at the
 * window's centre; let go by the pause key, the system cursor shows. */
void WindowSDL::UpdateMouseLock()
{
    const bool paused = mouse_paused.load(std::memory_order_relaxed);
    const bool lock = OrbisSettings::Get().mouse_lock.load(std::memory_order_relaxed) &&
                      !text_active && !paused && !OrbisOverlay::CapturesInput() &&
                      (SDL_GetWindowFlags(window) & SDL_WINDOW_INPUT_FOCUS);
    if (lock != mouse_locked) {
        if (lock)
            SDL_WarpMouseInWindow(window, width / 2.0f, height / 2.0f);
        if (SDL_SetWindowRelativeMouseMode(window, lock))
            mouse_locked = lock;
    }
    if (const bool show = paused && !mouse_locked; show != cursor_shown) {
        show ? SDL_ShowCursor() : SDL_HideCursor();
        cursor_shown = show;
    }
}

bool WindowSDL::PollEvents()
{
    StartRequestedTextInput();
    if (!text_active) {
        OrbisOverlay::UpdateTextInput(window);
    }
    if (const int mode = OrbisSettings::Get().display_mode; mode != display_mode) {
        ApplyDisplayMode(mode);
    }
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
        if (HandleTextEvent(event) || OrbisOverlay::HandleEvent(event)) {
            continue;
        }
        HandleWindowEvent(event);
    }
    if (window) {
        const SDL_WindowFlags flags = SDL_GetWindowFlags(window);
        const bool min =
            (flags & (SDL_WINDOW_MINIMIZED | SDL_WINDOW_HIDDEN | SDL_WINDOW_OCCLUDED)) != 0;
        const bool was_min = is_minimized.exchange(min, std::memory_order_acq_rel);
        if (was_min && !min) {
            ReadPixelSize(true);
        }
    }
    UpdateMouseLock();
    return is_open;
}

/* Minimized, hidden, occluded, or with no area. */
bool WindowSDL::IsMinimized() const
{
    if (is_minimized.load(std::memory_order_acquire)) {
        return true;
    }
    return width.load(std::memory_order_relaxed) <= 0 ||
           height.load(std::memory_order_relaxed) <= 0;
}

} // namespace Frontend
