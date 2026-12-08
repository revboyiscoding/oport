// SPDX-License-Identifier: GPL-2.0-or-later
// spartanport: HUD overlay (Dear ImGui), drawn by the presenter into the swapchain image after the
// game frame, at display resolution (FPS counter, shader cache loading, save/IME dialogs, and
// trophy notifications). Settings live in orbis_settings.h.

#pragma once

#include <string>
#include <vector>
#include "common/types.h"
#include "orbis_png.h"
#include "video_core/renderer_vulkan/vk_common.h"

union SDL_Event;
struct SDL_Window;

namespace Vulkan
{
class Instance;
}

namespace OrbisOverlay
{

/// Present thread, once: the ImGui context and its Vulkan backend.
void Init(const Vulkan::Instance &instance, vk::Format format, u32 image_count);

/// Window thread, for every SDL event: true when the overlay consumed it.
bool HandleEvent(const SDL_Event &event);
/// Updates SDL text input state (window thread, once per poll).
void UpdateTextInput(SDL_Window *window);

/// Start-up loading screen (pipeline cache warm-up): `total` 0 shows no count.
void SetLoading(bool active, u32 done, u32 total);
/// Background cache warm-up: a small corner note while the game runs; `total` 0 hides it.
void SetBackgroundLoading(u32 done, u32 total);
/// Saved shaders read into memory at start (any thread): a lower-right note; `total` 0 hides it.
void SetShaderPrefetch(u32 done, u32 total);
/// GPU thread, when shader translations start or finish: `pending` still running, `started`
/// new since the last call. A lower-right note shows while any run and 2 s after.
void NoteShaderCompiles(u32 pending, u32 started);

/// Whether anything is drawn this frame (HUD, loading screen, or active dialog).
bool Visible();

/// Any thread: a short message in the lower right corner (a saved screenshot).
void ShowNotice(const std::string &text, int milliseconds = 3000);

/// Any thread (R3 + L1 + R1, F9): the next engine frame rate (60, 100, 120, 144, 180, 240), said on screen.
void CycleEngineFps();

/// Present thread: draws into `view` (layout ColorAttachmentOptimal).
void Render(vk::CommandBuffer cmdbuf, vk::ImageView view, vk::Extent2D extent);

/// A dialog or trophy view is shown: the game's input is held neutral.
bool CapturesInput();

/// Window thread: the game's text dialog (sceImeDialog). Shown as a box on screen until
/// `active` is false; typing goes to the window (sdl_window), the box only displays it.
void SetTextEntry(bool active, const std::string &prompt, const std::string &text);

/// The game's save list: shown until the player chooses (arrows/D-pad, Enter/Cross) or
/// cancels (Esc/Circle). `pictures`: one per item (empty = none), drawn beside its text.
/// PollChoice: -1 while open, -2 cancelled, else the chosen index.
void BeginChoice(const std::string &title, const std::vector<std::string> &items,
                 std::vector<OrbisPng::Image> pictures, int focus,
                 const std::string &preview_label = {}, OrbisPng::Image preview = {});
int PollChoice();

} // namespace OrbisOverlay
