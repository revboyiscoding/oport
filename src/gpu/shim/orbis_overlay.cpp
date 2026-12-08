// SPDX-License-Identifier: GPL-2.0-or-later
#include "orbis_overlay.h"
#include "orbis_ui_font.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <string>
#include <vector>

#include <SDL3/SDL.h>
#include "orbis_settings.h"
#include "orbis_actors.h"
#include "orbis_graphics.h"
#include "orbis_perf_stats.h"
#include "gow3/actor_hook.h" // orbisport: vendored GoW3 header

extern OrbisActorSlot orbis_actor_slots[2];
#include "imgui.h"
#include "imgui_internal.h" // RegisterUserTexture (save pictures)
#include "../orbisgpu.h"    // orbisgpu_toast_trophy, orbisgpu_trophy_setup
#include "imgui_impl_vulkan.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_frame_capture.h"
#include "video_core/renderdoc.h"

// DejaVu Sans (Cyrillic), embedded (third_party/fonts, Bitstream Vera license).
#ifdef _WIN32
asm(".section .rdata,\"dr\"\n"
    ".balign 16\n"
    ".global orbis_font_ttf\n"
    "orbis_font_ttf:\n"
    ".incbin \"" ORBIS_FONT_PATH "\"\n"
    ".global orbis_font_ttf_end\n"
    "orbis_font_ttf_end:\n"
    ".text\n");
#else
asm(".section .rodata\n"
    ".balign 16\n"
    ".hidden orbis_font_ttf\n"
    ".global orbis_font_ttf\n"
    "orbis_font_ttf:\n"
    ".incbin \"" ORBIS_FONT_PATH "\"\n"
    ".hidden orbis_font_ttf_end\n"
    ".global orbis_font_ttf_end\n"
    "orbis_font_ttf_end:\n"
    ".previous\n");
#endif
extern "C" const unsigned char orbis_font_ttf[];
extern "C" const unsigned char orbis_font_ttf_end[];

namespace OrbisOverlay
{

namespace
{
using OrbisUi::Tr;

std::mutex imgui_mutex; // the ImGui context: window thread (input) and present thread
bool initialized = false;
bool r3_down = false, r2_down = false;
std::atomic<bool> loading{false};
std::atomic<u32> loading_done{0}, loading_total{0};
std::atomic<u32> background_done{0}, background_total{0};
std::atomic<u32> prefetch_done{0}, prefetch_total{0};
std::atomic<s64> prefetch_until{0}; // "ready" stays this long after the last program
// Shader translations: in progress, and started since the note last appeared.
std::atomic<u32> compile_pending{0}, compile_count{0};
std::atomic<s64> compile_until{0};
// A short message in a corner (saved screenshot), shown until notice_until.
std::mutex notice_mutex;
std::string notice_text;
std::atomic<s64> notice_until{0}; // steady_clock milliseconds
// The game's text dialog (SetTextEntry), guarded by imgui_mutex.
bool text_entry_active = false;
std::string text_entry_prompt, text_entry_text;
// The game's save list (sceSaveDataDialog): a choice made with the arrows/D-pad.
std::atomic<bool> choice_active{false};
std::string choice_title;
std::string choice_preview_label;
std::vector<std::string> choice_items;
int choice_index = 0;
std::atomic<int> choice_result{-1}; // -1 open, -2 cancelled, else the chosen index
// Save pictures: decoded by BeginChoice, made textures on the present thread (null = none).
// Closed lists' textures wait in choice_retired until the backend has destroyed them.
std::vector<OrbisPng::Image> choice_pictures;
std::vector<ImTextureData *> choice_textures, choice_retired;
std::atomic<bool> choice_retiring{false};
float base_scale = 1.0f;

// Present rate for the FPS counter.
std::chrono::steady_clock::time_point last_present{};
float frame_ms_avg = 0.0f;

/* UI text in the UI language. */
void UiText(const char *text)
{
    ImGui::TextUnformatted(Tr(text));
}
/* Greyed UI text in the UI language. */
void DisabledText(const char *text)
{
    ImGui::TextDisabled("%s", Tr(text));
}

// Controller button names in the help text follow ORBIS_GLYPHS (xbox or nintendo, set by whoever
// starts the game); unset is PlayStation. Read once: the environment is fixed for a run.
static const char *PadText(const char *playstation, const char *xbox, const char *nintendo)
{
    static const char *style = std::getenv("ORBIS_GLYPHS");
    if (!style)
        return playstation;
    return !std::strcmp(style, "xbox")       ? xbox
           : !std::strcmp(style, "nintendo") ? nintendo
                                             : playstation;
}

/* The upscaler's name for the overlay (empty when off). */
const char *UpscalerLabel(int upscaler)
{
    switch (upscaler) {
    case OrbisSettings::UpscalerFsr3:
        return "FSR 3.1";
    case OrbisSettings::UpscalerFsr4:
        return "FSR 4";
    case OrbisSettings::UpscalerFsr411:
        return "FSR 4.1.1";
    case OrbisSettings::UpscalerTaa:
        return "TAA";
    case OrbisSettings::UpscalerDlss:
        return "DLSS";
    default:
        return "";
    }
}

const Vulkan::Instance *overlay_instance = nullptr; // for the overlay's measurements

// The performance overlay's text with the current settings.
std::string OverlayText()
{
    namespace P = OrbisPerfStats;
    const auto &s = OrbisSettings::Get();
    const unsigned items = s.overlay_items;
    if ((items & (P::Gpu | P::Cpu | P::Ram | P::Vram)) && overlay_instance) {
        P::Start(*overlay_instance);
    }
    P::Sample sample = P::Latest();
    sample.fps = frame_ms_avg > 0.0f ? 1000.0f / frame_ms_avg : 0.0f;
    sample.frame_ms = frame_ms_avg;
    sample.upscaler = UpscalerLabel(s.upscaler);
    return P::Format(sample, items, s.overlay_layout == 0);
}

/* Enemy health bar from the damage hook's records (orbis_actors.cpp). Only the copied values are
 * read, never the game's memory: an actor may be gone by now. Minimal: a thin green bar centered on
 * the screen's top edge; it shrinks toward the center so it stays symmetric, with the health in
 * numbers below. */
void HealthDisplay()
{
    struct Seen {
        uint32_t seq = 0;
        std::chrono::steady_clock::time_point at{};
    };
    static Seen seen[2];
    const auto &s = OrbisSettings::Get();
    if (!s.actor_watch_supported.load()) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    OrbisActorSlot slot[2];
    for (int i = 0; i < 2; ++i) {
        std::memcpy(&slot[i], const_cast<const OrbisActorSlot *>(&orbis_actor_slots[i]),
                    sizeof(slot[i]));
        if (slot[i].seq != seen[i].seq) {
            seen[i] = {slot[i].seq, now};
        }
    }
    const auto recent = [&](int i, int seconds) {
        return seen[i].seq != 0 && now - seen[i].at < std::chrono::seconds(seconds);
    };
    const ImGuiViewport *viewport = ImGui::GetMainViewport();
    ImDrawList *draw = ImGui::GetForegroundDrawList();
    const float scale = base_scale;
    if (s.enemy_health_bar && recent(1, 4) &&
        OrbisActors::Valid(slot[1].health, slot[1].max_health)) {
        const ImVec2 display = ImGui::GetIO().DisplaySize;
        const float width = 260.0f * scale, height = 5.0f * scale, center = display.x * 0.5f;
        const float top = 36.0f * scale;
        const float fraction = OrbisActors::Fraction(slot[1].health, slot[1].max_health);
        draw->AddRectFilled(ImVec2(center - width * 0.5f - scale, top - scale),
                            ImVec2(center + width * 0.5f + scale, top + height + scale),
                            IM_COL32(0, 0, 0, 140), 2 * scale);
        const float half = width * 0.5f * fraction;
        draw->AddRectFilled(ImVec2(center - half, top), ImVec2(center + half, top + height),
                            IM_COL32(70, 190, 80, 220), 2 * scale);
        char text[48];
        std::snprintf(text, sizeof(text), "%.0f / %.0f", std::ceil(slot[1].health),
                      slot[1].max_health);
        const float font = ImGui::GetFontSize() * 0.9f;
        const ImVec2 size = ImGui::GetFont()->CalcTextSizeA(font, FLT_MAX, 0.0f, text);
        const ImVec2 at{center - size.x * 0.5f, top + height + 4.0f * scale};
        draw->AddText(ImGui::GetFont(), font, ImVec2(at.x + scale, at.y + scale),
                      IM_COL32(0, 0, 0, 160), text);
        draw->AddText(ImGui::GetFont(), font, at, IM_COL32(225, 235, 220, 220), text);
    }
}

// The game's text dialog: what is typed, and how to finish (keyboard or controller).
void TextEntryBox()
{
    const ImGuiViewport *viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(viewport->WorkPos.x + viewport->WorkSize.x * 0.5f,
                                   viewport->WorkPos.y + viewport->WorkSize.y * 0.42f),
                            ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSizeConstraints(ImVec2(viewport->WorkSize.x * 0.32f, 0.0f),
                                        ImVec2(viewport->WorkSize.x * 0.8f, FLT_MAX));
    ImGui::SetNextWindowBgAlpha(0.92f);
    ImGui::Begin("##text_entry", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                     ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav |
                     ImGuiWindowFlags_NoFocusOnAppearing);
    ImGui::TextColored(ImVec4(0.85f, 0.72f, 0.45f, 1.0f), "%s", text_entry_prompt.c_str());
    ImGui::Separator();
    ImGui::SetWindowFontScale(1.4f);
    ImGui::Text("%s_", text_entry_text.c_str());
    ImGui::SetWindowFontScale(1.0f);
    ImGui::Separator();
    DisabledText("Keyboard: type, Backspace to erase, Enter = OK, Esc = cancel");
    DisabledText(PadText("Controller: Cross (A) = OK, Circle (B) = cancel",
                         "Controller: A = OK, B = cancel", "Controller: B = OK, A = cancel"));
    ImGui::End();
}

/* The choice box's title and, for the overwrite question, the new save's preview beside the
 * question's details (the part of the title after a blank line). */
void ChoiceHeader(const ImGuiViewport *viewport)
{
    ImGui::PushTextWrapPos(viewport->WorkSize.x * 0.7f);
    const size_t details =
        choice_preview_label.empty() ? std::string::npos : choice_title.find("\n\n");
    ImGui::TextColored(ImVec4(0.85f, 0.72f, 0.45f, 1.0f), "%.*s",
                       int(details == std::string::npos ? choice_title.size() : details),
                       choice_title.c_str());
    ImGui::PopTextWrapPos();
    ImGui::Separator();
    if (choice_preview_label.empty()) {
        return;
    }
    ImGui::BeginGroup();
    ImGui::TextUnformatted(choice_preview_label.c_str());
    const ImVec2 preview_size(228.0f * base_scale, 128.0f * base_scale);
    ImTextureData *preview =
        choice_textures.size() > choice_items.size() ? choice_textures.back() : nullptr;
    if (preview)
        ImGui::Image(preview->GetTexRef(), preview_size);
    else
        ImGui::Dummy(preview_size);
    ImGui::EndGroup();
    if (details != std::string::npos) {
        ImGui::SameLine();
        ImGui::BeginGroup();
        ImGui::PushTextWrapPos(viewport->WorkSize.x * 0.7f);
        ImGui::TextColored(ImVec4(0.85f, 0.72f, 0.45f, 1.0f), "%s",
                           choice_title.c_str() + details + 2);
        ImGui::PopTextWrapPos();
        ImGui::EndGroup();
    }
    ImGui::Separator();
}

/* The choice box's entries, the chosen one marked (and framed when there are pictures) and kept in
 * view. Save pictures are 228x128; rows without one keep the text aligned when others have one. */
void ChoiceEntries(const ImGuiViewport *viewport)
{
    const bool pictures =
        std::any_of(choice_textures.begin(),
                    choice_textures.begin() + std::min(choice_textures.size(), choice_items.size()),
                    [](ImTextureData *tex) { return tex != nullptr; });
    const ImVec2 picture_size(228.0f * base_scale, 128.0f * base_scale);
    for (int i = 0; i < int(choice_items.size()); ++i) {
        const bool selected = i == choice_index;
        ImGui::BeginGroup();
        ImTextureData *tex = i < int(choice_textures.size()) ? choice_textures[i] : nullptr;
        if (tex) {
            ImGui::Image(tex->GetTexRef(), picture_size);
        } else if (pictures) {
            ImGui::Dummy(picture_size);
        }
        if (pictures) {
            ImGui::SameLine();
        }
        ImGui::PushTextWrapPos(viewport->WorkSize.x * 0.7f);
        if (selected) {
            ImGui::TextColored(ImVec4(1.0f, 0.9f, 0.55f, 1.0f), "> %s", choice_items[i].c_str());
        } else {
            ImGui::Text("  %s", choice_items[i].c_str());
        }
        ImGui::PopTextWrapPos();
        ImGui::EndGroup();
        if (selected) {
            if (pictures) {
                const ImVec2 min = ImGui::GetItemRectMin(), max = ImGui::GetItemRectMax();
                const float pad = 3.0f * base_scale;
                ImGui::GetWindowDrawList()->AddRect(
                    ImVec2(min.x - pad, min.y - pad), ImVec2(max.x + pad, max.y + pad),
                    IM_COL32(255, 230, 140, 255), 0.0f, 0, 2.0f * base_scale);
            }
            ImGui::SetScrollHereY();
        }
    }
}

/* The game's save list (or overwrite question), centered: header, entries and the keys. */
void ChoiceBox()
{
    const ImGuiViewport *viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(viewport->WorkPos.x + viewport->WorkSize.x * 0.5f,
                                   viewport->WorkPos.y + viewport->WorkSize.y * 0.5f),
                            ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSizeConstraints(
        ImVec2(viewport->WorkSize.x * 0.36f, 0.0f),
        ImVec2(viewport->WorkSize.x * 0.8f, viewport->WorkSize.y * 0.8f));
    ImGui::SetNextWindowBgAlpha(0.94f);
    ImGui::Begin("##choice", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                     ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav |
                     ImGuiWindowFlags_NoFocusOnAppearing);
    ChoiceHeader(viewport);
    ChoiceEntries(viewport);
    ImGui::Separator();
    DisabledText(
        PadText("Up/Down or D-pad: choose   Enter or Cross (A): OK   Esc or Circle (B): cancel",
                "Up/Down or D-pad: choose   Enter or A: OK   Esc or B: cancel",
                "Up/Down or D-pad: choose   Enter or B: OK   Esc or A: cancel"));
    ImGui::End();
}

/* The loading screen: shader cache progress, or "Preparing graphics". */
void LoadingScreen()
{
    const ImGuiViewport *viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(viewport->WorkPos.x + viewport->WorkSize.x * 0.5f,
                                   viewport->WorkPos.y + viewport->WorkSize.y * 0.5f),
                            ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(viewport->WorkSize.x * 0.4f, 0.0f), ImGuiCond_Always);
    ImGui::SetNextWindowBgAlpha(0.0f);
    ImGui::Begin("##loading", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs |
                     ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoFocusOnAppearing);
    const u32 done = loading_done, total = loading_total;
    ImGui::SetWindowFontScale(1.6f);
    UiText(total ? "Loading shader cache..." : "Preparing graphics...");
    ImGui::SetWindowFontScale(1.0f);
    if (total) {
        char count[64];
        std::snprintf(count, sizeof(count), "%u / %u (%u%%)", done, total,
                      u32(u64(done) * 100 / total));
        ImGui::ProgressBar(float(done) / float(total), ImVec2(-1.0f, 0.0f), count);
    }
    DisabledText("The first start after an update takes longer.");
    ImGui::End();
}

/* The performance overlay in its corner. */
void FpsCounter()
{
    const auto &s = OrbisSettings::Get();
    const std::string text = OverlayText();
    if (text.empty()) {
        return;
    }
    const ImGuiViewport *viewport = ImGui::GetMainViewport();
    const float pad = 12.0f * base_scale;
    const int corner = s.overlay_corner;
    const bool right = corner == 1 || corner == 3, bottom = corner >= 2;
    ImGui::SetNextWindowPos(
        ImVec2(right ? viewport->WorkPos.x + viewport->WorkSize.x - pad : viewport->WorkPos.x + pad,
               bottom ? viewport->WorkPos.y + viewport->WorkSize.y - pad
                      : viewport->WorkPos.y + pad),
        ImGuiCond_Always, ImVec2(right ? 1.0f : 0.0f, bottom ? 1.0f : 0.0f));
    ImGui::SetNextWindowBgAlpha(s.overlay_opacity / 100.0f);
    ImGui::Begin("##fps", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                     ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav |
                     ImGuiWindowFlags_NoFocusOnAppearing);
    ImGui::SetWindowFontScale(s.overlay_scale / 100.0f);
    UiText(text.c_str());
    ImGui::End();
}

/* The background shader cache loading in the lower-left corner. */
void BackgroundLoading()
{
    const u32 done = background_done, total = std::max(background_total.load(), 1u);
    const ImGuiViewport *viewport = ImGui::GetMainViewport();
    const float pad = 12.0f * base_scale;
    ImGui::SetNextWindowPos(
        ImVec2(viewport->WorkPos.x + pad, viewport->WorkPos.y + viewport->WorkSize.y - pad),
        ImGuiCond_Always, ImVec2(0.0f, 1.0f));
    ImGui::SetNextWindowBgAlpha(0.35f);
    ImGui::Begin("##background_loading", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                     ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav |
                     ImGuiWindowFlags_NoFocusOnAppearing);
    ImGui::TextDisabled(Tr("Loading shader cache %u%%"), u32(u64(done) * 100 / total));
    ImGui::End();
}

// Trophy texts and list (set once by orbisgpu_trophy_setup from the runtime).
struct TrophyLabels {
    std::string heading = "Trophies", notice = "TROPHY UNLOCKED", unlocked = "UNLOCKED",
                locked = "LOCKED";
    std::string all = "All trophies", only_unlocked = "Unlocked", only_locked = "Locked";
    std::string counter = "{} of {} unlocked";
    std::string hint = "Up/Down: scroll   Left/Right: filter   F8 / R3+R2 / Esc: close";
};
struct TrophyRow {
    int id = 0;
    std::string name, detail;
    OrbisPng::Image image;        // decoded icon, waiting for its texture
    ImTextureData *tex = nullptr; // render thread, lives for the whole run
};
TrophyLabels trophy_labels;                      // imgui_mutex
std::vector<TrophyRow> trophy_rows;              // imgui_mutex
const volatile uint32_t *trophy_flags = nullptr; // the runtime's unlocked bits, read live
std::atomic<bool> trophy_ready{false}, trophy_started{false};
std::atomic<bool> trophy_view{false}; // the in-game trophy window is open
int trophy_filter = 0;                // 0 all, 1 unlocked, 2 locked
float trophy_scroll = 0.0f;           // pixels

// Trophy notices: queued by orbisgpu_toast/orbisgpu_toast_icon (any thread), drawn by Render in the
// top-right corner, below the FPS counter.
struct Toast {
    std::string text, detail; // title (the trophy's name) and the line under it (its description)
    std::chrono::steady_clock::time_point start, until;
    OrbisPng::Image image;        // decoded icon, waiting for its texture (empty: none)
    ImTextureData *tex = nullptr; // render thread only
};
std::mutex toast_mutex;
std::vector<Toast> toasts;
std::vector<ImTextureData *>
    toast_retired; // render thread only; freed once the backend destroyed them
std::atomic<bool> toast_active{false};
constexpr float kToastSeconds = 5.0f;

/* A texture of a decoded picture, registered with ImGui (imgui_mutex held). */
ImTextureData *MakeTexture(const OrbisPng::Image &image)
{
    ImTextureData *tex = IM_NEW(ImTextureData)();
    tex->Create(ImTextureFormat_RGBA32, image.width, image.height);
    std::memcpy(tex->GetPixels(), image.rgba.data(), image.rgba.size());
    ImGui::RegisterUserTexture(tex);
    return tex;
}

/* Frees the retired textures the backend has destroyed (it frees a texture some frames after its
 * last use); imgui_mutex held. */
void FreeDestroyed(std::vector<ImTextureData *> &retired)
{
    std::erase_if(retired, [](ImTextureData *tex) {
        if (tex->Status != ImTextureStatus_Destroyed) {
            return false;
        }
        ImGui::UnregisterUserTexture(tex);
        IM_DELETE(tex);
        return true;
    });
}

/* imgui_mutex held, before NewFrame: icons that arrived become textures, destroyed ones are freed. */
void UpdateToastTextures()
{
    std::scoped_lock lock{toast_mutex};
    for (Toast &t : toasts) {
        if (t.tex || t.image.rgba.empty()) {
            continue;
        }
        t.tex = MakeTexture(t.image);
        t.image = {};
    }
    FreeDestroyed(toast_retired);
    toast_active = !toasts.empty() || !toast_retired.empty();
}

// A gold medal with a cup, drawn with shapes: used when a trophy has no icon. a: overall opacity.
void DrawTrophyIcon(ImDrawList *dl, ImVec2 c, float r, float a)
{
    auto col = [&](float R, float G, float B, float A) {
        return ImGui::ColorConvertFloat4ToU32(ImVec4(R, G, B, A * a));
    };
    dl->AddCircleFilled(c, r, col(0.96f, 0.74f, 0.20f, 1.0f), 48);
    dl->AddCircle(c, r, col(1.0f, 0.92f, 0.60f, 1.0f), 48, std::max(1.5f, r * 0.07f));
    const ImU32 ink = col(0.12f, 0.08f, 0.02f, 1.0f);
    const float u = r / 10.0f;
    dl->AddCircle(ImVec2(c.x - 5.4f * u, c.y - 2.6f * u), 2.2f * u, ink, 20, 1.3f * u);
    dl->AddCircle(ImVec2(c.x + 5.4f * u, c.y - 2.6f * u), 2.2f * u, ink, 20, 1.3f * u);
    dl->AddQuadFilled(
        ImVec2(c.x - 4.6f * u, c.y - 5.8f * u), ImVec2(c.x + 4.6f * u, c.y - 5.8f * u),
        ImVec2(c.x + 2.4f * u, c.y + 1.6f * u), ImVec2(c.x - 2.4f * u, c.y + 1.6f * u), ink);
    dl->AddRectFilled(ImVec2(c.x - 0.9f * u, c.y + 1.6f * u),
                      ImVec2(c.x + 0.9f * u, c.y + 4.4f * u), ink);
    dl->AddRectFilled(ImVec2(c.x - 3.2f * u, c.y + 4.4f * u),
                      ImVec2(c.x + 3.2f * u, c.y + 6.0f * u), ink, 0.5f * u);
}

/* A notice as ToastBox draws it: texts, seconds shown and left, its icon. */
struct ToastLine {
    std::string text, detail;
    float elapsed, left;
    ImTextureData *tex;
};

/* The notices to draw now: expired ones are dropped (their textures retired). */
std::vector<ToastLine> TakeToastLines(std::chrono::steady_clock::time_point now)
{
    std::vector<ToastLine> lines;
    std::scoped_lock lock{toast_mutex};
    for (Toast &t : toasts) {
        if (t.until <= now && t.tex) {
            t.tex->WantDestroyNextFrame = true;
            toast_retired.push_back(t.tex);
            t.tex = nullptr;
        }
    }
    toasts.erase(std::remove_if(toasts.begin(), toasts.end(),
                                [&](const Toast &t) { return t.until <= now; }),
                 toasts.end());
    for (const Toast &t : toasts) {
        lines.push_back({t.text, t.detail, std::chrono::duration<float>(now - t.start).count(),
                         std::chrono::duration<float>(t.until - now).count(), t.tex});
    }
    toast_active = !toasts.empty() || !toast_retired.empty();
    return lines;
}

/* Where the notices start: below the FPS counter when it shows in the top-right half of the screen. */
float ToastTop(const ImGuiViewport *viewport, float pad, float gap)
{
    float y = viewport->WorkPos.y + pad;
    if (ImGuiWindow *fps = ImGui::FindWindowByName("##fps"); fps && fps->Active) {
        const float mid_x = viewport->WorkPos.x + viewport->WorkSize.x * 0.5f;
        const float mid_y = viewport->WorkPos.y + viewport->WorkSize.y * 0.5f;
        if (fps->Pos.y < mid_y && fps->Pos.x + fps->Size.x > mid_x) {
            y = std::max(y, fps->Pos.y + fps->Size.y + gap);
        }
    }
    return y;
}

/* One notice card at `y` (right edge), sliding in from the right and fading out: a gold stripe,
 * the icon (or the drawn medal), a bar of the time left, "TROPHY UNLOCKED", the name and the
 * description. The card grows with the wrapped name and description (never under 88 px). Returns
 * its height. */
float DrawToast(const ToastLine &l, size_t i, const ImGuiViewport *viewport, float y)
{
    const float s = base_scale;
    const float pad = 20.0f * s, w = 380.0f * s;
    const float text_x = 96.0f * s, wrap_w = w - text_x - 16.0f * s;
    const float fs = ImGui::GetFontSize();
    constexpr float kNameScale = 1.3f;
    const float name_h =
        ImGui::CalcTextSize(l.text.c_str(), nullptr, false, wrap_w / kNameScale).y * kNameScale;
    const float detail_h =
        l.detail.empty() ? 0.0f : ImGui::CalcTextSize(l.detail.c_str(), nullptr, false, wrap_w).y;
    const float block = fs * 1.15f + name_h + (detail_h > 0.0f ? 4.0f * s + detail_h : 0.0f);
    const float h = std::max(88.0f * s, block + 28.0f * s);
    const float tin = std::min(1.0f, l.elapsed / 0.4f);
    const float ease = 1.0f - (1.0f - tin) * (1.0f - tin) * (1.0f - tin);
    const float alpha = std::clamp(std::min(l.left / 0.5f, l.elapsed / 0.2f), 0.0f, 1.0f);
    const float x = viewport->WorkPos.x + viewport->WorkSize.x - pad + (1.0f - ease) * (w + pad);
    ImGui::SetNextWindowPos(ImVec2(x, y), ImGuiCond_Always, ImVec2(1.0f, 0.0f));
    ImGui::SetNextWindowSize(ImVec2(w, h), ImGuiCond_Always);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 10.0f * s);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.5f * s);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.04f, 0.05f, 0.08f, 0.92f * alpha));
    ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.96f, 0.74f, 0.20f, 0.9f * alpha));
    char name[40];
    std::snprintf(name, sizeof(name), "##trophy_toast_%zu", i);
    ImGui::Begin(name, nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs |
                     ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoFocusOnAppearing |
                     ImGuiWindowFlags_NoSavedSettings);
    ImDrawList *dl = ImGui::GetWindowDrawList();
    const ImVec2 p = ImGui::GetWindowPos();
    const ImU32 gold = ImGui::ColorConvertFloat4ToU32(ImVec4(0.96f, 0.74f, 0.20f, alpha));
    const ImU32 goldSoft =
        ImGui::ColorConvertFloat4ToU32(ImVec4(0.96f, 0.74f, 0.20f, 0.75f * alpha));
    dl->AddRectFilled(p, ImVec2(p.x + 6.0f * s, p.y + h), gold, 10.0f * s,
                      ImDrawFlags_RoundCornersLeft);
    if (l.tex) {
        const float icon = 64.0f * s;
        ImGui::SetCursorPos(ImVec2(18.0f * s, (h - 8.0f * s - icon) * 0.5f));
        ImGui::PushStyleVar(ImGuiStyleVar_Alpha, alpha);
        ImGui::Image(l.tex->GetTexRef(), ImVec2(icon, icon));
        ImGui::PopStyleVar();
        dl->AddRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax(), gold, 3.0f * s, 0, 2.0f * s);
    } else {
        DrawTrophyIcon(dl, ImVec2(p.x + 52.0f * s, p.y + (h - 8.0f * s) * 0.5f), 28.0f * s, alpha);
    }
    const float frac = std::clamp(l.left / kToastSeconds, 0.0f, 1.0f);
    dl->AddRectFilled(ImVec2(p.x + 14.0f * s, p.y + h - 8.0f * s),
                      ImVec2(p.x + 14.0f * s + (w - 28.0f * s) * frac, p.y + h - 5.0f * s),
                      goldSoft, 1.5f * s);
    const float top = std::max(8.0f * s, (h - 8.0f * s - block) * 0.5f);
    ImGui::PushTextWrapPos(w - 16.0f * s);
    ImGui::SetWindowFontScale(1.0f);
    ImGui::SetCursorPos(ImVec2(text_x, top));
    ImGui::TextColored(ImVec4(0.96f, 0.74f, 0.20f, alpha), "%s", trophy_labels.notice.c_str());
    ImGui::SetCursorPos(ImVec2(text_x, top + fs * 1.15f));
    ImGui::SetWindowFontScale(kNameScale);
    ImGui::TextColored(ImVec4(1.0f, 1.0f, 1.0f, alpha), "%s", l.text.c_str());
    ImGui::SetWindowFontScale(1.0f);
    if (detail_h > 0.0f) {
        ImGui::SetCursorPos(ImVec2(text_x, top + fs * 1.15f + name_h + 4.0f * s));
        ImGui::TextColored(ImVec4(0.80f, 0.83f, 0.90f, alpha), "%s", l.detail.c_str());
    }
    ImGui::PopTextWrapPos();
    ImGui::End();
    ImGui::PopStyleColor(2);
    ImGui::PopStyleVar(3);
    return h;
}

/* The trophy notices, stacked down the top-right corner. */
void ToastBox()
{
    const std::vector<ToastLine> lines = TakeToastLines(std::chrono::steady_clock::now());
    if (lines.empty()) {
        return;
    }
    const ImGuiViewport *viewport = ImGui::GetMainViewport();
    const float gap = 10.0f * base_scale;
    float y = ToastTop(viewport, 20.0f * base_scale, gap);
    for (size_t i = 0; i < lines.size(); i++) {
        y += DrawToast(lines[i], i, viewport, y) + gap;
    }
}

/* Whether the runtime has trophy `id` unlocked. */
bool TrophyUnlocked(int id)
{
    return trophy_flags && id >= 0 && id < 128 && ((trophy_flags[id / 32] >> (id % 32)) & 1u);
}

/* Opens or closes the trophy list (scrolled to the top, all trophies). */
void SetTrophyView(bool open)
{
    trophy_view = open;
    trophy_scroll = 0.0f;
    trophy_filter = 0;
}

// imgui_mutex held, before NewFrame: the icons of the list become textures (once).
void UpdateTrophyTextures()
{
    for (TrophyRow &row : trophy_rows) {
        if (row.tex || row.image.rgba.empty()) {
            continue;
        }
        row.tex = MakeTexture(row.image);
        row.image = {};
    }
}

constexpr float kTrophyRow = 80.0f, kTrophyGap = 6.0f; // layout units (x base_scale)

/* The trophy list takes the keys and buttons that scroll, filter (Left / Right) and close; End
 * scrolls to the end (clamped by the window); the rest of the input stays with the game (held
 * neutral by CapturesInput). */
bool HandleTrophyEvent(const SDL_Event &event)
{
    const float step = (kTrophyRow + kTrophyGap) * base_scale;
    switch (event.type) {
    case SDL_EVENT_KEY_DOWN: {
        const SDL_Keycode key = event.key.key;
        if (key == SDLK_UP || key == SDLK_W) {
            trophy_scroll -= step;
        } else if (key == SDLK_DOWN || key == SDLK_S) {
            trophy_scroll += step;
        } else if (key == SDLK_PAGEUP) {
            trophy_scroll -= 4.0f * step;
        } else if (key == SDLK_PAGEDOWN) {
            trophy_scroll += 4.0f * step;
        } else if (key == SDLK_HOME) {
            trophy_scroll = 0.0f;
        } else if (key == SDLK_END) {
            trophy_scroll = 1.0e6f;
        } else if (key == SDLK_LEFT || key == SDLK_A || key == SDLK_RIGHT || key == SDLK_D) {
            trophy_filter = (trophy_filter + (key == SDLK_LEFT || key == SDLK_A ? 2 : 1)) % 3;
            trophy_scroll = 0.0f;
        } else if (!event.key.repeat &&
                   (key == SDLK_F8 || key == SDLK_ESCAPE || key == SDLK_BACKSPACE ||
                    key == SDLK_RETURN || key == SDLK_KP_ENTER || key == SDLK_INSERT)) {
            SetTrophyView(false);
        }
        return true;
    }
    case SDL_EVENT_KEY_UP:
        return true;
    case SDL_EVENT_MOUSE_WHEEL:
        trophy_scroll -= event.wheel.y * step;
        return true;
    case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
    case SDL_EVENT_GAMEPAD_BUTTON_UP: {
        const bool down = event.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN;
        const u8 button = event.gbutton.button;
        if (button == SDL_GAMEPAD_BUTTON_RIGHT_STICK) {
            r3_down = down;
            if (down && r2_down) {
                SetTrophyView(false);
            }
        } else if (down) {
            if (button == SDL_GAMEPAD_BUTTON_DPAD_UP) {
                trophy_scroll -= step;
            } else if (button == SDL_GAMEPAD_BUTTON_DPAD_DOWN) {
                trophy_scroll += step;
            } else if (button == SDL_GAMEPAD_BUTTON_DPAD_LEFT ||
                       button == SDL_GAMEPAD_BUTTON_LEFT_SHOULDER ||
                       button == SDL_GAMEPAD_BUTTON_DPAD_RIGHT ||
                       button == SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER) {
                const bool back = button == SDL_GAMEPAD_BUTTON_DPAD_LEFT ||
                                  button == SDL_GAMEPAD_BUTTON_LEFT_SHOULDER;
                trophy_filter = (trophy_filter + (back ? 2 : 1)) % 3;
                trophy_scroll = 0.0f;
            } else if (button == SDL_GAMEPAD_BUTTON_EAST || button == SDL_GAMEPAD_BUTTON_SOUTH) {
                SetTrophyView(false);
            }
        }
        return true;
    }
    case SDL_EVENT_GAMEPAD_AXIS_MOTION:
        if (event.gaxis.axis == SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) {
            const bool down = event.gaxis.value > 16000;
            if (down && !r2_down && r3_down) {
                r2_down = true;
                SetTrophyView(false);
                return true;
            }
            r2_down = down;
        }
        return false;
    default:
        return false;
    }
}

/* The counter label with the two numbers in its {} places. */
std::string TrophyCounter(int have, int total)
{
    std::string text = trophy_labels.counter;
    for (const int value : {have, total}) {
        const size_t at = text.find("{}");
        if (at == std::string::npos) {
            break;
        }
        text.replace(at, 2, std::to_string(value));
    }
    return text;
}

/* The trophy list's colours. */
const ImVec4 kGold(0.96f, 0.74f, 0.20f, 1.0f), kWhite(1.0f, 1.0f, 1.0f, 1.0f),
    kMuted(0.62f, 0.64f, 0.70f, 1.0f);

/* A colour with its alpha scaled. */
ImU32 Color(const ImVec4 &c, float a = 1.0f)
{
    return ImGui::ColorConvertFloat4ToU32(ImVec4(c.x, c.y, c.z, c.w * a));
}

/* The trophy list's header at p: the heading, the counter and the filters (the chosen one
 * underlined). */
void TrophyHeader(ImDrawList *dl, ImVec2 p, ImVec2 size, float header_h, int have)
{
    const float s = base_scale, fs = ImGui::GetFontSize(), title_h = fs * 1.5f;
    dl->AddRectFilled(p, ImVec2(p.x + size.x, p.y + header_h),
                      Color(ImVec4(0.06f, 0.07f, 0.11f, 1.0f)), 12.0f * s,
                      ImDrawFlags_RoundCornersTop);
    ImGui::SetWindowFontScale(1.5f);
    ImGui::SetCursorPos(ImVec2(24.0f * s, 16.0f * s));
    ImGui::TextColored(kGold, "%s", trophy_labels.heading.c_str());
    ImGui::SetWindowFontScale(1.0f);
    const std::string counter = TrophyCounter(have, int(trophy_rows.size()));
    ImGui::SetCursorPos(ImVec2(size.x - 24.0f * s - ImGui::CalcTextSize(counter.c_str()).x,
                               16.0f * s + (title_h - fs) * 0.5f));
    ImGui::TextColored(kWhite, "%s", counter.c_str());
    const std::string *filters[3] = {&trophy_labels.all, &trophy_labels.only_unlocked,
                                     &trophy_labels.only_locked};
    float fx = 24.0f * s;
    const float fy = 16.0f * s + title_h + 10.0f * s;
    for (int i = 0; i < 3; i++) {
        const float w = ImGui::CalcTextSize(filters[i]->c_str()).x;
        ImGui::SetCursorPos(ImVec2(fx, fy));
        ImGui::TextColored(i == trophy_filter ? kGold : kMuted, "%s", filters[i]->c_str());
        if (i == trophy_filter) {
            dl->AddRectFilled(ImVec2(p.x + fx, p.y + fy + fs + 3.0f * s),
                              ImVec2(p.x + fx + w, p.y + fy + fs + 5.0f * s), Color(kGold),
                              1.0f * s);
        }
        fx += w + 28.0f * s;
    }
}

/* One trophy row between a and b: its card, icon (faded while locked), name, description and
 * state. */
void TrophyRowView(ImDrawList *dl, const TrophyRow &row, ImVec2 a, ImVec2 b, float status_w,
                   float left_x)
{
    const float s = base_scale, fs = ImGui::GetFontSize(), row_h = kTrophyRow * s;
    const bool got = TrophyUnlocked(row.id);
    dl->AddRectFilled(
        a, b, Color(got ? ImVec4(0.10f, 0.12f, 0.19f, 0.95f) : ImVec4(0.07f, 0.08f, 0.11f, 0.92f)),
        8.0f * s);
    dl->AddRect(a, b,
                Color(got ? ImVec4(0.96f, 0.74f, 0.20f, 0.85f) : ImVec4(0.25f, 0.27f, 0.33f, 0.9f)),
                8.0f * s, 0, 1.5f * s);
    ImGui::PushClipRect(a, b, true);
    const float icon = 56.0f * s;
    const ImVec2 ip(a.x + 12.0f * s, a.y + (row_h - icon) * 0.5f);
    ImGui::SetCursorScreenPos(ip);
    if (row.tex) {
        ImGui::PushStyleVar(ImGuiStyleVar_Alpha, got ? 1.0f : 0.35f);
        ImGui::Image(row.tex->GetTexRef(), ImVec2(icon, icon));
        ImGui::PopStyleVar();
    } else {
        ImGui::Dummy(ImVec2(icon, icon));
    }
    dl->AddRect(ip, ImVec2(ip.x + icon, ip.y + icon),
                Color(got ? kGold : ImVec4(0.30f, 0.32f, 0.38f, 1.0f)), 3.0f * s, 0, 1.5f * s);
    const float tx = ip.x + icon + 14.0f * s;
    const float status_x = b.x - 16.0f * s - status_w;
    ImGui::SetWindowFontScale(1.15f);
    ImGui::SetCursorScreenPos(ImVec2(tx, a.y + 9.0f * s));
    ImGui::PushTextWrapPos(status_x - 12.0f * s - left_x);
    ImGui::TextColored(got ? kWhite : kMuted, "%s", row.name.c_str());
    ImGui::PopTextWrapPos();
    ImGui::SetWindowFontScale(1.0f);
    if (!row.detail.empty()) {
        ImGui::SetCursorScreenPos(ImVec2(tx, a.y + 9.0f * s + fs * 1.15f + 4.0f * s));
        ImGui::PushTextWrapPos(status_x - 12.0f * s - left_x);
        ImGui::TextColored(got ? ImVec4(0.80f, 0.83f, 0.90f, 1.0f)
                               : ImVec4(0.50f, 0.52f, 0.58f, 1.0f),
                           "%s", row.detail.c_str());
        ImGui::PopTextWrapPos();
    }
    ImGui::SetCursorScreenPos(ImVec2(status_x, a.y + (row_h - fs) * 0.5f));
    ImGui::TextColored(got ? kGold : kMuted, "%s",
                       (got ? trophy_labels.unlocked : trophy_labels.locked).c_str());
    ImGui::PopClipRect();
}

/* The trophies shown under the filter, drawn by hand between list_min and list_max so the list
 * scrolls by pixels (the scroll is clamped here), with a scroll bar when it overflows. */
void TrophyList(ImDrawList *dl, ImVec2 p, ImVec2 size, ImVec2 list_min, ImVec2 list_max,
                const std::vector<const TrophyRow *> &shown)
{
    const float s = base_scale;
    const float step = (kTrophyRow + kTrophyGap) * s;
    const float content_h = float(shown.size()) * step + 12.0f * s;
    const float max_scroll = std::max(0.0f, content_h - (list_max.y - list_min.y));
    trophy_scroll = std::clamp(trophy_scroll, 0.0f, max_scroll);
    const float status_w = std::max(ImGui::CalcTextSize(trophy_labels.unlocked.c_str()).x,
                                    ImGui::CalcTextSize(trophy_labels.locked.c_str()).x);
    ImGui::PushClipRect(list_min, list_max, true);
    for (size_t k = 0; k < shown.size(); k++) {
        const float row_h = kTrophyRow * s;
        const float y = list_min.y + 8.0f * s + float(k) * step - trophy_scroll;
        if (y + row_h < list_min.y || y > list_max.y) {
            continue;
        }
        const ImVec2 a(p.x + 16.0f * s, y),
            b(p.x + size.x - 16.0f * s - (max_scroll > 0.0f ? 8.0f * s : 0.0f), y + row_h);
        TrophyRowView(dl, *shown[k], a, b, status_w, p.x);
    }
    ImGui::PopClipRect();
    if (max_scroll > 0.0f) {
        const float track = list_max.y - list_min.y - 16.0f * s;
        const float thumb = std::max(24.0f * s, track * (list_max.y - list_min.y) / content_h);
        const float top = list_min.y + 8.0f * s + (track - thumb) * (trophy_scroll / max_scroll);
        dl->AddRectFilled(ImVec2(p.x + size.x - 14.0f * s, top),
                          ImVec2(p.x + size.x - 8.0f * s, top + thumb), Color(kGold, 0.7f),
                          3.0f * s);
    }
}

/* The trophy list, centered over the game: header, the rows under the filter, and the keys in the
 * footer. */
void TrophyView()
{
    const ImGuiViewport *viewport = ImGui::GetMainViewport();
    const float s = base_scale;
    const ImVec2 size(std::min(780.0f * s, viewport->WorkSize.x - 40.0f * s),
                      std::min(660.0f * s, viewport->WorkSize.y - 60.0f * s));
    ImGui::SetNextWindowPos(ImVec2(viewport->WorkPos.x + viewport->WorkSize.x * 0.5f,
                                   viewport->WorkPos.y + viewport->WorkSize.y * 0.5f),
                            ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(size, ImGuiCond_Always);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 12.0f * s);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.5f * s);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.03f, 0.04f, 0.07f, 0.96f));
    ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.96f, 0.74f, 0.20f, 0.9f));
    ImGui::Begin("##trophy_list", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoNav |
                     ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoScrollWithMouse |
                     ImGuiWindowFlags_NoFocusOnAppearing);
    ImDrawList *dl = ImGui::GetWindowDrawList();
    const ImVec2 p = ImGui::GetWindowPos();
    ImGui::SetWindowFontScale(1.0f);
    const float fs = ImGui::GetFontSize();
    int have = 0;
    std::vector<const TrophyRow *> shown;
    for (const TrophyRow &row : trophy_rows) {
        const bool got = TrophyUnlocked(row.id);
        have += got ? 1 : 0;
        if (trophy_filter == 0 || (trophy_filter == 1 && got) || (trophy_filter == 2 && !got)) {
            shown.push_back(&row);
        }
    }
    const float header_h = 16.0f * s + fs * 1.5f + 10.0f * s + fs + 16.0f * s;
    const float footer_h = fs + 22.0f * s;
    TrophyHeader(dl, p, size, header_h, have);
    TrophyList(dl, p, size, ImVec2(p.x, p.y + header_h),
               ImVec2(p.x + size.x, p.y + size.y - footer_h), shown);
    const float hint_w = ImGui::CalcTextSize(trophy_labels.hint.c_str()).x;
    ImGui::SetCursorPos(
        ImVec2(std::max(12.0f * s, (size.x - hint_w) * 0.5f), size.y - footer_h + 10.0f * s));
    ImGui::TextColored(kMuted, "%s", trophy_labels.hint.c_str());
    ImGui::End();
    ImGui::PopStyleColor(2);
    ImGui::PopStyleVar(3);
}

/* Steady clock milliseconds. */
s64 NowMs()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/* Whether the corner notice is still up. */
bool NoticeActive()
{
    return notice_until.load(std::memory_order_relaxed) > NowMs();
}

// Lower-right notes stack upward from `bottom`: the screenshot notice, then the shader notes.
template <typename Body> void CornerNote(const char *id, float &bottom, float alpha, Body &&body)
{
    const ImGuiViewport *viewport = ImGui::GetMainViewport();
    const float pad = 12.0f * base_scale;
    ImGui::SetNextWindowPos(ImVec2(viewport->WorkPos.x + viewport->WorkSize.x - pad, bottom),
                            ImGuiCond_Always, ImVec2(1.0f, 1.0f));
    ImGui::SetNextWindowBgAlpha(alpha);
    ImGui::Begin(id, nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                     ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav |
                     ImGuiWindowFlags_NoFocusOnAppearing);
    body();
    bottom -= ImGui::GetWindowHeight() + pad / 2;
    ImGui::End();
}

/* The corner notice (a saved screenshot). */
void Notice(float &bottom)
{
    std::string text;
    {
        std::scoped_lock lock{notice_mutex};
        text = notice_text;
    }
    CornerNote("##notice", bottom, 0.6f, [&] { UiText(text.c_str()); });
}

// ORBIS_SHADER_NOTES=1 enables corner shader status notes (off by default).
const bool shader_notes = [] {
    const char *env = std::getenv("ORBIS_SHADER_NOTES");
    return env && *env != '0';
}();

/* Whether the shader cache reading note shows (and stays 2 s after it finished). */
bool PrefetchActive()
{
    const u32 total = prefetch_total;
    return shader_notes && total && (prefetch_done < total || prefetch_until > NowMs());
}

/* The shader cache reading note. */
void ShaderPrefetch(float &bottom)
{
    const u32 done = prefetch_done, total = std::max(prefetch_total.load(), 1u);
    CornerNote("##shader_prefetch", bottom, 0.35f, [&] {
        if (done >= total) {
            ImGui::TextDisabled("Shader cache ready (%u)", total);
            return;
        }
        ImGui::TextDisabled("Reading shader cache %u%% (%u/%u)", u32(u64(done) * 100 / total), done,
                            total);
        ImGui::ProgressBar(float(done) / float(total),
                           ImVec2(ImGui::GetContentRegionAvail().x, 4.0f * base_scale), "");
    });
}

/* Whether the shader compile note shows (and stays 2 s after the burst). */
bool CompileNoteActive()
{
    return shader_notes && (compile_pending || compile_until > NowMs());
}

/* The shader compile note. */
void ShaderCompiles(float &bottom)
{
    const u32 pending = compile_pending, count = compile_count;
    CornerNote("##shader_compiles", bottom, 0.35f, [&] {
        if (pending) {
            ImGui::TextDisabled("Compiling shaders (%u left)", pending);
        } else {
            ImGui::TextDisabled("Compiled %u new shader%s", count, count == 1 ? "" : "s");
        }
    });
}

} // namespace

/* A corner notice for `milliseconds`. */
void ShowNotice(const std::string &text, int milliseconds)
{
    {
        std::scoped_lock lock{notice_mutex};
        notice_text = text;
    }
    notice_until.store(NowMs() + milliseconds, std::memory_order_relaxed);
}

/* The next engine frame rate, with a notice. */
void CycleEngineFps()
{
    const int fps = OrbisSettings::CycleEngineFps();
    ShowNotice(
        fps ? std::string(Tr("Engine frame rate: ")) + std::to_string(fps) + Tr(" FPS")
            : std::string(
                  Tr("Engine frame rate: 60 FPS only (no frame rate patch for this game build)")));
}

/* Sets up ImGui once: style, the embedded font (and a system Chinese font for a Chinese UI), the
 * Vulkan backend for the swapchain format (descriptors for the font atlas plus the save list
 * pictures, up to 33, and a closed list's until freed). Window positions are not kept. */
void Init(const Vulkan::Instance &instance, vk::Format format, u32 image_count)
{
    std::scoped_lock lock{imgui_mutex};
    if (initialized) {
        return;
    }
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO &io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad;
    io.BackendFlags |= ImGuiBackendFlags_HasGamepad;
    io.BackendPlatformName = "orbisport";

    ImGui::StyleColorsDark();
    ImGuiStyle &style = ImGui::GetStyle();
    style.WindowRounding = 6.0f;
    style.FrameRounding = 4.0f;
    style.GrabRounding = 4.0f;
    style.Colors[ImGuiCol_WindowBg].w = 0.92f;

    ImFontConfig font_config;
    font_config.FontDataOwnedByAtlas = false;
    io.Fonts->AddFontFromMemoryTTF(const_cast<unsigned char *>(orbis_font_ttf),
                                   int(orbis_font_ttf_end - orbis_font_ttf), 18.0f, &font_config);
    const char *ui_language = std::getenv("ORBIS_UI_LANGUAGE");
    if (!OrbisUi::ConfigureChineseFont(io.Fonts, ui_language ? ui_language : "",
                                       OrbisUi::FindChineseFont()) &&
        OrbisUi::WantsChinese(ui_language ? ui_language : "")) {
        std::printf("Overlay: no usable system CJK font; keeping English menu text\n");
    }

    const vk::Instance vk_instance = instance.GetInstance();
    ImGui_ImplVulkan_LoadFunctions(
        instance.ApiVersion(),
        [](const char *name, void *user) {
            return VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr(
                *static_cast<const vk::Instance *>(user), name);
        },
        const_cast<vk::Instance *>(&vk_instance));

    const VkFormat color_format = static_cast<VkFormat>(format);
    ImGui_ImplVulkan_InitInfo info{};
    info.ApiVersion = instance.ApiVersion();
    info.Instance = vk_instance;
    info.PhysicalDevice = instance.GetPhysicalDevice();
    info.Device = instance.GetDevice();
    info.QueueFamily = instance.GetGraphicsQueueFamilyIndex();
    info.Queue = instance.GetGraphicsQueue();
    info.DescriptorPoolSize = 128;
    info.MinImageCount = std::max(image_count, 2u);
    info.ImageCount = std::max(image_count, 2u);
    info.UseDynamicRendering = true;
    info.PipelineInfoMain.PipelineRenderingCreateInfo = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &color_format,
    };
    if (!ImGui_ImplVulkan_Init(&info)) {
        std::printf("Overlay: ImGui Vulkan backend init failed\n");
        ImGui::DestroyContext();
        return;
    }
    overlay_instance = &instance;
    initialized = true;
}

/* Updates SDL text input state (window thread). */
void UpdateTextInput(SDL_Window *window)
{
    if (SDL_TextInputActive(window)) {
        SDL_StopTextInput(window);
    }
}

// imgui_mutex held. The backend frees a texture some frames after its last use.
void RetireChoiceTextures()
{
    for (ImTextureData *tex : choice_textures) {
        if (tex) {
            tex->WantDestroyNextFrame = true;
            choice_retired.push_back(tex);
        }
    }
    choice_textures.clear();
    choice_pictures.clear();
    choice_retiring = !choice_retired.empty();
}

// imgui_mutex held, before NewFrame: new pictures become textures, destroyed ones are freed.
void UpdateChoiceTextures()
{
    if (!choice_pictures.empty()) {
        choice_textures.assign(choice_pictures.size(), nullptr);
        for (size_t i = 0; i < choice_pictures.size(); ++i) {
            const OrbisPng::Image &picture = choice_pictures[i];
            if (picture.rgba.empty()) {
                continue;
            }
            choice_textures[i] = MakeTexture(picture);
        }
        choice_pictures.clear();
    }
    FreeDestroyed(choice_retired);
    choice_retiring = !choice_retired.empty();
}

/* The save list takes the keys and buttons that move and confirm (finish: 1 accept, 2 cancel);
 * the rest stays with the game (held neutral by CapturesInput). */
bool HandleChoiceEvent(const SDL_Event &event)
{
    int move = 0, finish = 0;
    if (event.type == SDL_EVENT_KEY_DOWN) {
        const SDL_Keycode key = event.key.key;
        move = key == SDLK_UP || key == SDLK_W ? -1 : key == SDLK_DOWN || key == SDLK_S ? 1 : 0;
        finish = key == SDLK_RETURN || key == SDLK_KP_ENTER || key == SDLK_SPACE ? 1
                 : key == SDLK_ESCAPE || key == SDLK_BACKSPACE                   ? 2
                                                                                 : 0;
    } else if (event.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN) {
        const u8 button = event.gbutton.button;
        move = button == SDL_GAMEPAD_BUTTON_DPAD_UP     ? -1
               : button == SDL_GAMEPAD_BUTTON_DPAD_DOWN ? 1
                                                        : 0;
        finish = button == SDL_GAMEPAD_BUTTON_SOUTH ? 1 : button == SDL_GAMEPAD_BUTTON_EAST ? 2 : 0;
    } else {
        return event.type == SDL_EVENT_KEY_UP || event.type == SDL_EVENT_GAMEPAD_BUTTON_UP;
    }
    const int count = int(choice_items.size());
    if (move && count) {
        choice_index = (choice_index + move + count) % count;
    }
    if (finish) {
        choice_result = finish == 1 && count ? choice_index : -2;
        choice_active = false;
        RetireChoiceTextures();
    }
    return true;
}

/* A key: F9 cycles the engine frame rate, F12 takes a screenshot (a RenderDoc capture when RenderDoc
 * is loaded), F11 a frame capture (ORBIS_FRAME_CAPTURE_KEY=1), F8 opens the trophy list. True
 * when the overlay took it. */
bool HandleKey(const SDL_Event &event)
{
    const bool down = event.type == SDL_EVENT_KEY_DOWN;
    static const bool capture_key = [] {
        const char *env = std::getenv("ORBIS_FRAME_CAPTURE_KEY");
        return env && *env == '1';
    }();
    if (event.key.key == SDLK_F9) {
        if (down && !event.key.repeat) {
            CycleEngineFps();
        }
        return true;
    }
    if (event.key.key == SDLK_F12) {
        if (down && !event.key.repeat) {
            if (VideoCore::IsRenderDocLoaded()) {
                VideoCore::TriggerCapture();
            } else {
                VideoCore::RequestScreenshot(VideoCore::ScreenshotRequest::GameOnly);
            }
        }
        return true;
    }
    if (down && !event.key.repeat && capture_key && event.key.key == SDLK_F11) {
        Vulkan::FrameCapture::Request();
        return true;
    }
    if (down && !event.key.repeat && event.key.key == SDLK_F8 && !text_entry_active && trophy_ready) {
        SetTrophyView(true);
        return true;
    }
    return false;
}

/* A gamepad button: R3+R2 opens the trophy list. True when the overlay took it. */
bool HandleGamepadButton(const SDL_Event &event)
{
    const bool down = event.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN;
    if (event.gbutton.button == SDL_GAMEPAD_BUTTON_RIGHT_STICK) {
        r3_down = down;
        if (down && r2_down && trophy_ready) {
            SetTrophyView(true);
            return true;
        }
    }
    return false;
}

/* The triggers: R2 pulled with R3 held opens the trophy list. True when the overlay took it. */
bool HandleTrigger(const SDL_Event &event)
{
    const bool down = event.gaxis.value > 16000;
    if (event.gaxis.axis == SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) {
        if (down && !r2_down && r3_down && trophy_ready) {
            r2_down = true;
            SetTrophyView(true);
            return true;
        }
        r2_down = down;
    }
    return false;
}

/* An SDL event for the overlay (window thread): the save list and the trophy list take their
 * input first; else shortcut keys and gamepad triggers. True when the overlay took it. */
bool HandleEvent(const SDL_Event &event)
{
    std::scoped_lock lock{imgui_mutex};
    if (!initialized) {
        return false;
    }
    if (choice_active) {
        return HandleChoiceEvent(event);
    }
    if (trophy_view) {
        return HandleTrophyEvent(event);
    }
    switch (event.type) {
    case SDL_EVENT_KEY_DOWN:
    case SDL_EVENT_KEY_UP:
        return HandleKey(event);
    case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
    case SDL_EVENT_GAMEPAD_BUTTON_UP:
        return HandleGamepadButton(event);
    case SDL_EVENT_GAMEPAD_AXIS_MOTION:
        return HandleTrigger(event);
    default:
        return false;
    }
}

// After "Apply and restart", the new options are confirmed once the game has shown about ten
// seconds of frames after loading (restart_unconfirmed is cleared).
void ConfirmRestart()
{
    static u32 frames = 0;
    auto &s = OrbisSettings::Get();
    if (!s.restart_unconfirmed || loading || ++frames < 600) {
        return;
    }
    s.restart_unconfirmed = false;
    OrbisSettings::Save();
    std::puts("Settings: graphics options confirmed after restart");
}

/* Background shader cache loading progress. */
void SetBackgroundLoading(u32 done, u32 total)
{
    background_done = done;
    background_total = total;
}

/* Shader cache reading progress. */
void SetShaderPrefetch(u32 done, u32 total)
{
    if (total && done >= total) {
        prefetch_until = NowMs() + 2000;
    }
    prefetch_done = done;
    prefetch_total = total;
}

/* Shader translations in progress and newly started; a new burst restarts the count. */
void NoteShaderCompiles(u32 pending, u32 started)
{
    const s64 now = NowMs();
    if (!compile_pending && compile_until <= now) {
        compile_count = 0;
    }
    compile_count += started;
    compile_pending = pending;
    compile_until = now + 2000;
}

/* The loading screen and its progress. */
void SetLoading(bool active, u32 done, u32 total)
{
    loading_done = done;
    loading_total = total;
    loading = active;
}

/* Whether anything of the overlay shows this frame. */
bool Visible()
{
    const auto &s = OrbisSettings::Get();
    return initialized &&
           (loading || background_total || PrefetchActive() || CompileNoteActive() ||
            text_entry_active || choice_active || choice_retiring || toast_active || trophy_view ||
            s.show_fps || NoticeActive() || (s.actor_watch_supported && s.enemy_health_bar));
}

/* Whether the overlay takes the game's input (text entry, save list, trophy list). */
bool CapturesInput()
{
    return text_entry_active || choice_active || trophy_view;
}

/* Shows a save list: the pictures (and the question's preview) become textures on the next
 * frame; the focused entry is chosen first. */
void BeginChoice(const std::string &title, const std::vector<std::string> &items,
                 std::vector<OrbisPng::Image> pictures, int focus, const std::string &preview_label,
                 OrbisPng::Image preview)
{
    std::scoped_lock lock{imgui_mutex};
    RetireChoiceTextures();
    choice_pictures = std::move(pictures);
    choice_pictures.resize(items.size());
    choice_preview_label = preview_label;
    if (!preview_label.empty())
        choice_pictures.push_back(std::move(preview));
    choice_title = title;
    choice_items = items;
    choice_index = focus >= 0 && focus < int(items.size()) ? focus : 0;
    choice_result = -1;
    choice_active = true;
}

/* The list's answer: -1 open, -2 cancelled, else the chosen index. */
int PollChoice()
{
    return choice_result;
}

/* The game's text dialog as the window sees it. */
void SetTextEntry(bool active, const std::string &prompt, const std::string &text)
{
    std::scoped_lock lock{imgui_mutex};
    text_entry_active = active;
    text_entry_prompt = prompt;
    text_entry_text = text;
}

/* The UI scale follows the display height (1080p = 1, at least 0.75). */
void ApplyScale(vk::Extent2D extent)
{
    const float scale = std::max(float(extent.height) / 1080.0f, 0.75f);
    if (std::abs(scale - base_scale) > 0.01f) {
        ImGuiStyle &style = ImGui::GetStyle();
        style.ScaleAllSizes(scale / base_scale);
        style.FontScaleMain = scale;
        base_scale = scale;
    }
}

/* The windows of this frame: loading, FPS counter, the lower-right notes (notice, shader
 * notes), health bar, background loading, text entry, save list, trophy list and notices. */
void DrawWindows()
{
    if (loading) {
        LoadingScreen();
    }
    if (OrbisSettings::Get().show_fps) {
        FpsCounter();
    }
    float corner = ImGui::GetMainViewport()->WorkPos.y + ImGui::GetMainViewport()->WorkSize.y -
                   12.0f * base_scale;
    if (NoticeActive()) {
        Notice(corner);
    }
    if (PrefetchActive() && !loading) {
        ShaderPrefetch(corner);
    }
    if (CompileNoteActive() && !loading) {
        ShaderCompiles(corner);
    }
    if (!loading) {
        HealthDisplay();
    }
    if (background_total && !loading) {
        BackgroundLoading();
    }
    if (text_entry_active) {
        TextEntryBox();
    }
    if (choice_active) {
        ChoiceBox();
    }
    if (trophy_view) {
        TrophyView();
    }
    if (toast_active) {
        ToastBox();
    }
}

/* Records the overlay's draw data over the presented image (the font atlas uploads submit to the
 * graphics queue themselves, so under the scheduler's submit lock). */
void RecordDrawData(vk::CommandBuffer cmdbuf, vk::ImageView view, vk::Extent2D extent)
{
    const vk::RenderingAttachmentInfo attachment{
        .imageView = view,
        .imageLayout = vk::ImageLayout::eColorAttachmentOptimal,
        .loadOp = vk::AttachmentLoadOp::eLoad,
        .storeOp = vk::AttachmentStoreOp::eStore,
    };
    cmdbuf.beginRendering(vk::RenderingInfo{
        .renderArea = {{0, 0}, extent},
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &attachment,
    });
    {
        std::scoped_lock submit_lock{Vulkan::Scheduler::submit_mutex};
        ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmdbuf);
    }
    cmdbuf.endRendering();
}

/* Draws the overlay over the presented image: the present interval for the FPS readout
 * (measured also while nothing is drawn), the restart confirmation, then, when anything shows, a
 * frame of the windows. */
void Render(vk::CommandBuffer cmdbuf, vk::ImageView view, vk::Extent2D extent)
{
    const auto now = std::chrono::steady_clock::now();
    const float ms = std::chrono::duration<float, std::milli>(now - last_present).count();
    last_present = now;
    if (ms > 0.0f && ms < 1000.0f) {
        frame_ms_avg = frame_ms_avg == 0.0f ? ms : frame_ms_avg * 0.95f + ms * 0.05f;
    }
    ConfirmRestart();
    if (!Visible()) {
        return;
    }
    std::scoped_lock lock{imgui_mutex};
    ImGuiIO &io = ImGui::GetIO();
    io.DisplaySize = ImVec2(float(extent.width), float(extent.height));
    io.DeltaTime = ms > 0.0f && ms < 1000.0f ? ms / 1000.0f : 1.0f / 60.0f;
    ApplyScale(extent);
    UpdateChoiceTextures();
    UpdateToastTextures();
    UpdateTrophyTextures();
    ImGui_ImplVulkan_NewFrame();
    ImGui::NewFrame();
    DrawWindows();
    ImGui::Render();
    RecordDrawData(cmdbuf, view, extent);
}

} // namespace OrbisOverlay

/* Called by the runtime (services.c) when the game unlocks a trophy. title: its name, detail: its
 * description (may be empty), png: the trophy's icon (the PNG bytes from trophy00.trp) or null; an
 * icon that does not decode draws the medal. At most six notices: the oldest expires at once
 * (Render retires its texture). */
extern "C" void orbisgpu_toast_trophy(const char *title, const char *detail,
                                      const unsigned char *png, uint64_t png_size)
{
    if (!title || !title[0]) {
        return;
    }
    OrbisPng::Image image;
    if (png && png_size) {
        OrbisPng::DecodeRgba(png, size_t(png_size), image);
    }
    using namespace OrbisOverlay;
    std::scoped_lock lock{toast_mutex};
    const auto now = std::chrono::steady_clock::now();
    if (toasts.size() >= 6) {
        toasts.front().until = now;
    }
    toasts.push_back({title, detail ? detail : "", now,
                      now + std::chrono::milliseconds(int(kToastSeconds * 1000.0f)),
                      std::move(image)});
    toast_active = true;
}

/* A notice with an icon (no description). */
extern "C" void orbisgpu_toast_icon(const char *text, const unsigned char *png, uint64_t png_size)
{
    orbisgpu_toast_trophy(text, nullptr, png, png_size);
}

/* A notice with the drawn medal. */
extern "C" void orbisgpu_toast(const char *text)
{
    orbisgpu_toast_trophy(text, nullptr, nullptr, 0);
}

/* Called once by the runtime (services.c) with the trophy texts: the in-game list (F8 / R3+R2) and
 * the notice labels. The icons are decoded on a worker thread (one that does not decode shows
 * none); unlocked is read live. */
extern "C" void orbisgpu_trophy_setup(const OrbisGpuTrophyLabels *labels,
                                      const OrbisGpuTrophyInfo *items, int count,
                                      const volatile uint32_t *unlocked)
{
    using namespace OrbisOverlay;
    if (!items || count <= 0 || trophy_started.exchange(true)) {
        return;
    }
    struct Item {
        int id;
        std::string name, detail;
        std::vector<unsigned char> png;
    };
    std::vector<Item> list;
    for (int i = 0; i < count; i++) {
        list.push_back(
            {items[i].id, items[i].name ? items[i].name : "",
             items[i].detail ? items[i].detail : "",
             items[i].png && items[i].png_size
                 ? std::vector<unsigned char>(items[i].png, items[i].png + items[i].png_size)
                 : std::vector<unsigned char>()});
    }
    TrophyLabels copy;
    if (labels) {
        auto take = [](std::string &to, const char *from) {
            if (from && from[0]) {
                to = from;
            }
        };
        take(copy.heading, labels->heading);
        take(copy.notice, labels->notice);
        take(copy.unlocked, labels->status_unlocked);
        take(copy.locked, labels->status_locked);
        take(copy.all, labels->filter_all);
        take(copy.only_unlocked, labels->filter_unlocked);
        take(copy.only_locked, labels->filter_locked);
        take(copy.counter, labels->counter);
        take(copy.hint, labels->hint);
    }
    std::thread([list = std::move(list), copy = std::move(copy), unlocked]() mutable {
        std::vector<TrophyRow> rows;
        for (Item &item : list) {
            TrophyRow row;
            row.id = item.id;
            row.name = std::move(item.name);
            row.detail = std::move(item.detail);
            if (!item.png.empty()) {
                OrbisPng::DecodeRgba(item.png.data(), item.png.size(), row.image);
            }
            rows.push_back(std::move(row));
        }
        std::scoped_lock lock{imgui_mutex};
        trophy_rows = std::move(rows);
        trophy_labels = std::move(copy);
        trophy_flags = unlocked;
        trophy_ready = true;
    }).detach();
}
