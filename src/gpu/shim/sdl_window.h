// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// spartanport: the game window. Created by the VideoOut driver on first open; the
// event pump runs on the port's window thread (see window.cpp).
#pragma once
#include <atomic>
#include <mutex>
#include <string>
#include "common/types.h"

struct SDL_Window;
union SDL_Event;

namespace Frontend
{

/* The window system the Vulkan surface is made for. */
enum class WindowSystemType : u8 {
    Headless,
    Windows,
    X11,
    Wayland,
    Metal
};

/* What the Vulkan surface needs from the window. */
struct WindowSystemInfo {
    void *display_connection = nullptr;
    void *render_surface = nullptr;
    float render_surface_scale = 1.0f;
    WindowSystemType type = WindowSystemType::Headless;
};

/* The pause key lets go of the mouse lock while the game's pause menu is up; pressing it again or
 * clicking in the window takes it back (any thread). */
void ToggleMousePause();

/* The game window (window.cpp). */
class WindowSDL
{
  public:
    /* Creates the window. */
    WindowSDL(s32 width, s32 height, const char *title);
    /* Destroys the window. */
    ~WindowSDL();
    /* The client width. */
    s32 GetWidth() const
    {
        return width.load(std::memory_order_relaxed);
    }
    /* The client height. */
    s32 GetHeight() const
    {
        return height.load(std::memory_order_relaxed);
    }
    /* Whether the window is minimized. */
    bool IsMinimized() const;
    /* The SDL window. */
    SDL_Window *GetSDLWindow() const
    {
        return window;
    }
    /* The surface information. */
    WindowSystemInfo GetWindowInfo() const
    {
        return window_info;
    }
    /* False once the user closed the window. */
    bool IsOpen() const
    {
        return is_open.load(std::memory_order_relaxed);
    }
    /* Processes pending window events. Returns false once the user closed the window. */
    bool PollEvents();
    /* Keyboard text entry for the system IME dialog; typed text shows in the title bar. */
    void BeginTextInput(const std::string &initial, const std::string &prompt);
    /* 0 while typing, 1 confirmed (Enter), 2 cancelled (Escape); text is UTF-8. */
    int PollTextInput(std::string &text);

  private:
    std::atomic<s32> width, height;
    std::atomic<bool> is_open{true};
    std::atomic<bool> is_minimized{false};
    std::mutex text_mutex;
    bool text_requested{}, text_active{};
    /* Window thread: the OrbisSettings display mode applied, relative mouse mode on, the system
     * cursor visible. */
    int display_mode = -1;
    bool mouse_locked = false;
    bool cursor_shown = false;
    /* Applies a display mode (window thread). */
    void ApplyDisplayMode(int mode);
    int text_state{};
    std::string text, text_prompt, base_title;
    /* Shows the typed text in the title bar. */
    void UpdateTextTitle();
    /* PollEvents' steps (window.cpp). */
    void StartRequestedTextInput();
    void FinishTextLocked(int state);
    bool HandleTextEvent(const SDL_Event &event);
    void ReadPixelSize(bool only_positive);
    void HandleWindowEvent(const SDL_Event &event);
    void UpdateMouseLock();
    SDL_Window *window{};
    WindowSystemInfo window_info{};
};

} // namespace Frontend
