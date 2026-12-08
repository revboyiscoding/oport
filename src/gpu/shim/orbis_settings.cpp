// SPDX-License-Identifier: GPL-2.0-or-later
#include "orbis_settings.h"
#include "orbis_orbs.h"
#include "orbis_graphics.h"
#include "../orbisgpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace OrbisSettings
{

namespace
{

/// The settings file: ORBIS_CONFIG, else orbisport.ini (in the working directory if present,
/// otherwise next to orbisport.exe or up to two parent directories above it, defaulting to next
/// to orbisport.exe when creating a new file).
const char *Path()
{
    const char *env = std::getenv("ORBIS_CONFIG");
    if (env && env[0]) {
        return env;
    }
#ifdef _WIN32
    static const std::string resolved = []() -> std::string {
        const auto exists = [](const std::string &p) {
            const DWORD attr = GetFileAttributesA(p.c_str());
            return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
        };
        if (exists("orbisport.ini")) {
            return "orbisport.ini";
        }
        char exe[MAX_PATH];
        const DWORD n = GetModuleFileNameA(nullptr, exe, sizeof(exe));
        if (n > 0 && n < sizeof(exe)) {
            if (char *slash = std::strrchr(exe, '\\')) {
                *slash = '\0';
                const std::string exe_dir(exe);
                for (const char *rel : {"\\orbisport.ini", "\\..\\orbisport.ini",
                                        "\\..\\..\\orbisport.ini"}) {
                    const std::string candidate = exe_dir + rel;
                    if (exists(candidate)) {
                        return candidate;
                    }
                }
                return exe_dir + "\\orbisport.ini";
            }
        }
        return "orbisport.ini";
    }();
    return resolved.c_str();
#else
    return "orbisport.ini";
#endif
}

/// `v` within lo..hi.
float Clamp(float v, float lo, float hi)
{
    return std::clamp(v, lo, hi);
}

/// The performance overlay and menu keys. True when `key` was one.
bool SetOverlay(Values &v, const std::string &key, int i)
{
    static const char *const overlay_keys[] = {
        "overlay_fps", "overlay_frametime", "overlay_upscaler", "overlay_gpu",
        "overlay_cpu", "overlay_ram",       "overlay_vram"};
    for (unsigned item = 0; item < 7; ++item) {
        if (key == overlay_keys[item]) {
            const unsigned bit = 1u << item;
            v.overlay_items = i ? (v.overlay_items | bit) : (v.overlay_items & ~bit);
            return true;
        }
    }
    if (key == "overlay_scale") {
        v.overlay_scale = std::clamp(i, 50, 300);
    } else if (key == "overlay_corner") {
        v.overlay_corner = i >= 0 && i <= 3 ? i : 1;
    } else if (key == "overlay_opacity") {
        v.overlay_opacity = std::clamp(i, 0, 100);
    } else if (key == "overlay_layout") {
        v.overlay_layout = i == 1 ? 1 : 0;
    } else if (key == "menu_tab") {
        v.menu_tab = i >= 0 && i <= 3 ? i : 0;
    } else {
        return false;
    }
    return true;
}

/// The cheat switches. True when `key` was one.
bool SetCheat(Values &v, const std::string &key, int i)
{
    const char *cheat_keys[] = {"cheat_health",      "cheat_magic", "cheat_item",
                                "cheat_rage",        "cheat_orbs",  "cheat_very_hard",
                                "cheat_double_jumps"};
    for (unsigned cheat = 0; cheat < ORBIS_CHEAT_COUNT; ++cheat) {
        if (key == cheat_keys[cheat]) {
            v.cheats[cheat] = i != 0;
            return true;
        }
    }
    return false;
}

/// The upscaler, its preset, sharpening and reactive mask, and the output resolution. True when
/// `key` was one of them.
bool SetUpscaling(Values &v, const std::string &key, const std::string &value, float f, int i)
{
    if (key == "upscaler") {
        for (int u = 0; u < UpscalerCount; ++u) {
            if (value == UpscalerName(u)) {
                v.upscaler = u;
            }
        }
    } else if (key == "preset") {
        v.preset = std::clamp(i, 0, PresetCount - 1);
    } else if (key == "sharpen") {
        v.sharpen = i != 0;
    } else if (key == "sharpness") {
        v.sharpness = Clamp(f, 0.0f, 2.0f);
    } else if (key == "jitter") {
        v.jitter = i != 0;
    } else if (key == "reactive") {
        v.reactive = i != 0;
    } else if (key == "object_motion") {
        v.object_motion = i != 0;
    } else if (key == "reactive_scale") {
        v.reactive_scale = Clamp(f, 0.0f, 16.0f);
    } else if (key == "reactive_threshold") {
        v.reactive_threshold = Clamp(f, 0.0f, 1.0f);
    } else if (key == "reactive_max") {
        v.reactive_max = Clamp(f, 0.0f, 1.0f);
    } else if (key == "debug_view") {
        v.debug_view = std::clamp(i, 0, DebugViewCount - 1);
    } else if (key == "fsr4_auto_exposure") {
        v.fsr4_auto_exposure = i != 0;
    } else if (key == "fsr4_invert_jitter") {
        v.fsr4_invert_jitter = i != 0;
    } else if (key == "live_resolution") {
        v.live_resolution = value == "auto" ? -1 : std::clamp(i, 0, 1);
    } else if (key == "output_res") {
        for (int r = 0; r < OutputCount; ++r) {
            if (value == std::to_string(OutputWidths[r]) + "x" + std::to_string(OutputHeights[r])) {
                v.output_res = r;
            }
        }
    } else {
        return false;
    }
    return true;
}

/// Display and rendering: the window mode, frame pacing, sharpening, render resolution, engine
/// frame rate, readbacks and texture filtering. FSR 1 is retained as a legacy config key: a
/// value saved by an older config has no UI control left to toggle it, so it stays off. True when
/// `key` was one of them.
bool SetDisplay(Values &v, const std::string &key, const std::string &value, int i)
{
    if (key == "show_fps") {
        v.show_fps = i != 0;
    } else if (key == "display_mode") {
        v.display_mode = OrbisGraphics::ParseDisplayMode(value);
    } else if (key == "vsync") {
        v.vsync = i != 0;
    } else if (key == "fps_limit") {
        v.fps_limit = OrbisGraphics::ParseFpsLimit(i);
    } else if (key == "async_shaders") {
        v.async_shaders = i != 0;
    } else if (key == "fsr1") {
        v.fsr1 = false;
    } else if (key == "rcas") {
        v.rcas = i != 0;
    } else if (key == "rcas_strength") {
        v.rcas_strength = OrbisGraphics::ParseRcasStrength(value.empty() ? -1 : i);
    } else if (key == "frames_queued") {
        v.frames_queued = OrbisGraphics::ParseFramesQueued(value.empty() ? -1 : i);
    } else if (key == "render_resolution") {
        v.render_resolution = OrbisGraphics::ParseResolution(value);
    } else if (key == "engine_fps") {
        v.engine_fps = OrbisGraphics::ParseEngineFps(i);
    } else if (key == "deferred_readback") {
        v.deferred_readback = i != 0;
    } else if (key == "stale_readback") {
        v.stale_readback = i != 0;
    } else if (key == "anisotropy") {
        v.anisotropy = OrbisGraphics::ParseAnisotropy(i);
    } else if (key == "restart_unconfirmed") {
        v.restart_unconfirmed = i != 0;
    } else {
        return false;
    }
    return true;
}

/// Controller and mouse: vibration, the stick prompt distance, the mouse lock and aim. True when
/// `key` was one of them.
bool SetInput(Values &v, const std::string &key, const std::string &value, int i)
{
    if (key == "vibration") {
        v.vibration = value.empty() ? 100 : std::clamp(i, 0, 100);
    } else if (key == "mouse_prompt_distance") {
        v.mouse_prompt_distance = value.empty() ? 48 : std::clamp(i, 16, 200);
    } else if (key == "mouse_lock") {
        v.mouse_lock = value.empty() || i != 0;
    } else if (key == "mouse_aim_style") {
        v.mouse_aim_style = std::clamp(i, 0, 1);
    } else if (key == "mouse_aim_sensitivity") {
        v.mouse_aim_sensitivity = value.empty() ? 100 : std::clamp(i, 10, 200);
    } else {
        return false;
    }
    return true;
}

/// God of War III's game options: enemy health bar, automatic QTE, the graphics toggles, texture
/// quality and the orb / damage multipliers.
void SetGame(Values &v, const std::string &key, float f, int i)
{
    if (key == "enemy_health_bar") {
        v.enemy_health_bar = i != 0;
    } else if (key == "auto_qte") {
        v.auto_qte = i != 0;
    } else if (key == "bloom") {
        v.bloom = i != 0;
    } else if (key == "motion_blur") {
        v.motion_blur = i != 0;
    } else if (key == "shadows") {
        v.shadows = i != 0;
    } else if (key == "texture_quality") {
        v.texture_quality = std::clamp(i, 0, TextureQualityCount - 1);
    } else if (key == "red_orb_multiplier") {
        v.red_orb_multiplier = OrbisOrbs::ClampMultiplier(f);
    } else if (key == "damage_dealt") {
        v.damage_dealt = OrbisOrbs::ClampMultiplier(f);
    } else if (key == "damage_taken") {
        v.damage_taken = OrbisOrbs::ClampMultiplier(f);
    } else if (key == "green_orb_multiplier") {
        v.green_orb_multiplier = OrbisOrbs::ClampMultiplier(f);
    } else if (key == "blue_orb_multiplier") {
        v.blue_orb_multiplier = OrbisOrbs::ClampMultiplier(f);
    } else if (key == "gold_orb_multiplier") {
        v.gold_orb_multiplier = OrbisOrbs::ClampMultiplier(f);
    }
}

/// Applies one setting (an unknown key is ignored).
void Set(Values &v, const std::string &key, const std::string &value)
{
    const float f = float(std::atof(value.c_str()));
    const int i = std::atoi(value.c_str());
    if (SetOverlay(v, key, i) || SetCheat(v, key, i) || SetUpscaling(v, key, value, f, i) ||
        SetDisplay(v, key, value, i) || SetInput(v, key, value, i)) {
        return;
    }
    SetGame(v, key, f, i);
}

} // namespace

/// The settings.
Values &Get()
{
    static Values values;
    return values;
}

/// Reads the settings file, then the environment overrides (scripts, A/B tests), and keeps the
/// values the session started with.
void Load()
{
    auto &v = Get();
    if (FILE *file = std::fopen(Path(), "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), file)) {
            std::string text{line};
            text.erase(text.find_last_not_of(" \t\r\n") + 1);
            const auto eq = text.find('=');
            if (text.empty() || text[0] == '#' || eq == std::string::npos) {
                continue;
            }
            Set(v, text.substr(0, eq), text.substr(eq + 1));
        }
        std::fclose(file);
        std::printf("Settings: %s\n", Path());
    }
    if (const char *env = std::getenv("ORBIS_UPSCALER")) {
        v.upscaler = UpscalerOff;
        for (int u = 0; u < UpscalerCount; ++u) {
            if (std::strcmp(env, UpscalerName(u)) == 0)
                v.upscaler = u;
        }
    }
    const std::pair<const char *, const char *> env_keys[] = {
        {"ORBIS_FSR_SHARPNESS", "sharpness"},
        {"ORBIS_JITTER", "jitter"},
        {"ORBIS_REACTIVE", "reactive"},
        {"ORBIS_REACTIVE_SCALE", "reactive_scale"},
        {"ORBIS_REACTIVE_THRESHOLD", "reactive_threshold"},
        {"ORBIS_REACTIVE_MAX", "reactive_max"},
        {"ORBIS_UPSCALE_PRESET", "preset"},
        {"ORBIS_OBJECT_MOTION", "object_motion"},
        {"ORBIS_ASYNC_SHADERS", "async_shaders"},
        {"ORBIS_DEFERRED_READBACK", "deferred_readback"},
        {"ORBIS_STALE_READBACK", "stale_readback"},
        {"ORBIS_FSR1", "fsr1"},
        {"ORBIS_RCAS", "rcas"},
        {"ORBIS_FRAMES_AHEAD", "frames_queued"},
        {"ORBIS_ANISOTROPY", "anisotropy"},
        {"ORBIS_VIBRATION", "vibration"},
        {"ORBIS_MOUSE_PROMPT_DISTANCE", "mouse_prompt_distance"},
        {"ORBIS_MOUSE_LOCK", "mouse_lock"},
        {"ORBIS_MOUSE_AIM_STYLE", "mouse_aim_style"},
        {"ORBIS_MOUSE_AIM_SENSITIVITY", "mouse_aim_sensitivity"},
        {"ORBIS_AUTO_QTE", "auto_qte"},
    };
    for (const auto &[env, key] : env_keys) {
        if (const char *value = std::getenv(env); value && value[0]) {
            Set(v, key, value);
        }
    }
    v.startup_preset = v.preset;
    v.startup_upscaler = v.upscaler;
    v.startup_object_motion = v.object_motion;
    v.startup_output_res = v.output_res;
    v.startup_live_resolution = v.live_resolution;
    v.startup_render_resolution = v.render_resolution;
    const char *applied = std::getenv("ORBIS_ENGINE_FPS");
    v.applied_engine_fps = applied && applied[0] ? OrbisGraphics::ParseEngineFps(std::atoi(applied))
                                                 : v.engine_fps.load();
    v.startup_deferred_readback = v.deferred_readback;
    v.startup_stale_readback = v.stale_readback;
    v.startup_anisotropy = v.anisotropy;
}

/// The engine frame rate in effect: the chosen one, at most the one applied at start.
int EngineFpsNow()
{
    const auto &v = Get();
    return std::min(v.engine_fps.load(), v.applied_engine_fps.load());
}

/// Writes the engine frame rate into the game's globals, which its frame timing reads every frame
/// (rounded: int(fps + 0.5), as its setter; 60 is the game's own 59.94). Nothing while the globals
/// are unknown or 0 (the game's setter has not run) or no frame rate patch applied (60).
void SyncEngineFps()
{
    const auto &v = Get();
    volatile float *fps = v.engine_fps_global.load();
    volatile int32_t *rounded = v.engine_fps_int_global.load();
    if (!fps || !rounded || *fps <= 0.0f || v.applied_engine_fps <= 60) {
        return;
    }
    const int now = EngineFpsNow();
    const float value = now == 60 ? 59.94f : float(now);
    if (*fps == value) {
        return;
    }
    *fps = value;
    *rounded = int32_t(value + 0.5f);
    std::printf("Engine FPS: %d\n", now);
}

/// The next engine frame rate (R3 + L1 + R1), saved; 0 when there is nothing to cycle.
int CycleEngineFps()
{
    auto &v = Get();
    if (!v.engine_fps_global || v.applied_engine_fps <= 60) {
        return 0;
    }
    v.engine_fps = OrbisGraphics::NextEngineFps(EngineFpsNow(), v.applied_engine_fps);
    Save();
    return v.engine_fps;
}

/// Whether a changed setting applies only after a restart (resolution, readbacks, anisotropy).
bool GraphicsNeedRestart()
{
    const auto &v = Get();
    return v.render_resolution != v.startup_render_resolution ||
           v.deferred_readback != v.startup_deferred_readback ||
           v.stale_readback != v.startup_stale_readback || v.anisotropy != v.startup_anisotropy;
}

/// Records which FSR 4 shaders the GPU supports; an unsupported choice falls back to FSR 3.1.
void ConfigureUpscalerSupport(bool fsr4, bool fsr411)
{
    auto &v = Get();
    v.fsr4_supported = fsr4;
    v.fsr411_supported = fsr4 && fsr411;
    const int requested = v.upscaler;
    if ((requested == UpscalerFsr4 && !v.fsr4_supported) ||
        (requested == UpscalerFsr411 && !v.fsr411_supported)) {
        v.fsr4_problem = "GPU does not support the selected FSR 4 shaders; using FSR 3.1";
        std::printf("Upscaler: %s unsupported on this GPU; falling back to FSR 3.1 before the "
                    "first frame\n",
                    UpscalerName(requested));
        v.upscaler = UpscalerFsr3;
    }
}

/// Records whether DLSS is available (and why not); the DLSS choice then falls back to FSR 3.1.
void ConfigureDlssSupport(bool available, const char *problem)
{
    auto &v = Get();
    v.dlss_supported = available;
    static std::string kept;
    kept = problem ? problem : "";
    v.dlss_problem = available || kept.empty() ? nullptr : kept.c_str();
    if (v.upscaler == UpscalerDlss && !available) {
        std::printf("Upscaler: DLSS unavailable (%s); falling back to FSR 3.1\n",
                    kept.empty() ? "spartanport_dlss.dll or nvngx_dlss.dll missing" : kept.c_str());
        v.upscaler = UpscalerFsr3;
    }
}

/// Whether ORBIS_RENDER_RES fixes the render size for the session. orbisport (2026-11-10): read
/// once. The upscaler asks on every draw into a display buffer (TemporalUpscaler::OnFrameStart ->
/// RenderPreset), and getenv was 7.2% of the draw recording thread's busy time in TLOU's heavy view
/// (profile of an earlier benchmark run). The variable is a startup setting (set in the game
/// profile or startup environment before the GPU starts).
bool FixedRenderSession()
{
    static const bool fixed = [] {
        const char *size = std::getenv("ORBIS_RENDER_RES");
        return size && size[0];
    }();
    return fixed;
}

/// The upscaler preset in effect (the startup one in a fixed render session; Native AA for TAA).
int RenderPreset()
{
    const auto &v = Get();
    return FixedRenderSession()        ? v.startup_preset
           : v.upscaler == UpscalerTaa ? NativeAA
                                       : v.preset.load();
}

/// Whether the render size changes only after a restart: in a fixed render session, a changed
/// preset, output size, or switching the upscaler or TAA (TAA needs the live path, native guest
/// targets: run.sh selects it on restart).
bool ResolutionNeedsRestart()
{
    const auto &v = Get();
    return FixedRenderSession() &&
           (v.preset != v.startup_preset || v.output_res != v.startup_output_res ||
            (v.upscaler == UpscalerOff) != (v.startup_upscaler == UpscalerOff) ||
            (v.upscaler == UpscalerTaa) != (v.startup_upscaler == UpscalerTaa));
}

/// Writes the settings file (from the menu and the pad thread, CycleEngineFps, under a lock).
void Save()
{
    static std::mutex mutex;
    std::scoped_lock lock{mutex};
    const auto &v = Get();
    FILE *file = std::fopen(Path(), "w");
    if (!file) {
        std::printf("Settings: cannot write %s\n", Path());
        return;
    }
    std::fprintf(file,
                 "# OrbisPort settings\n"
                 "upscaler=%s\npreset=%d\nsharpen=%d\nsharpness=%.2f\njitter=%d\n"
                 "reactive=%d\nobject_motion=%d\nreactive_scale=%.2f\nreactive_threshold=%."
                 "2f\nreactive_max=%.2f\n"
                 "debug_view=%d\nshow_fps=%d\nfsr4_auto_exposure=%d\nfsr4_invert_jitter=%d\n",
                 UpscalerName(v.upscaler), v.preset.load(), int(v.sharpen.load()),
                 v.sharpness.load(), int(v.jitter.load()), int(v.reactive.load()),
                 int(v.object_motion.load()), v.reactive_scale.load(), v.reactive_threshold.load(),
                 v.reactive_max.load(), v.debug_view.load(), int(v.show_fps.load()),
                 int(v.fsr4_auto_exposure.load()), int(v.fsr4_invert_jitter.load()));
    std::fprintf(file, "output_res=%dx%d\n", OutputWidths[v.output_res],
                 OutputHeights[v.output_res]);
    std::fprintf(file, "red_orb_multiplier=%.3f\n", v.red_orb_multiplier.load());
    std::fprintf(file, "damage_dealt=%.3f\n", v.damage_dealt.load());
    std::fprintf(file, "damage_taken=%.3f\n", v.damage_taken.load());
    std::fprintf(file, "green_orb_multiplier=%.3f\n", v.green_orb_multiplier.load());
    std::fprintf(file, "blue_orb_multiplier=%.3f\n", v.blue_orb_multiplier.load());
    std::fprintf(file, "gold_orb_multiplier=%.3f\n", v.gold_orb_multiplier.load());
    std::fprintf(file,
                 "cheat_health=%d\ncheat_magic=%d\ncheat_item=%d\ncheat_rage=%d\ncheat_orbs=%d\n"
                 "cheat_very_hard=%d\ncheat_double_jumps=%d\n",
                 int(v.cheats[0].load()), int(v.cheats[1].load()), int(v.cheats[2].load()),
                 int(v.cheats[3].load()), int(v.cheats[4].load()), int(v.cheats[5].load()),
                 int(v.cheats[6].load()));
    std::fprintf(file, "enemy_health_bar=%d\n", int(v.enemy_health_bar.load()));
    std::fprintf(file, "auto_qte=%d\n", int(v.auto_qte.load()));
    std::fprintf(file, "bloom=%d\n", int(v.bloom.load()));
    std::fprintf(file, "motion_blur=%d\n", int(v.motion_blur.load()));
    std::fprintf(file, "texture_quality=%d\n", v.texture_quality.load());
    std::fprintf(file, "shadows=%d\n", int(v.shadows.load()));
    std::fprintf(
        file,
        "overlay_fps=%d\noverlay_frametime=%d\noverlay_upscaler=%d\noverlay_gpu=%d\n"
        "overlay_cpu=%d\noverlay_ram=%d\noverlay_vram=%d\noverlay_scale=%d\noverlay_corner=%d\n"
        "overlay_opacity=%d\noverlay_layout=%d\nmenu_tab=%d\n",
        int(v.overlay_items >> 0 & 1), int(v.overlay_items >> 1 & 1), int(v.overlay_items >> 2 & 1),
        int(v.overlay_items >> 3 & 1), int(v.overlay_items >> 4 & 1), int(v.overlay_items >> 5 & 1),
        int(v.overlay_items >> 6 & 1), v.overlay_scale.load(), v.overlay_corner.load(),
        v.overlay_opacity.load(), v.overlay_layout.load(), v.menu_tab.load());
    const std::vector<std::string> resolution_names = OrbisGraphics::ResolutionNames();
    std::fprintf(file,
                 "display_mode=%s\nvsync=%d\nfps_limit=%d\nasync_shaders=%d\n"
                 "fsr1=%d\nrcas=%d\nrcas_strength=%d\nframes_queued=%d\n"
                 "render_resolution=%s\nengine_fps=%d\ndeferred_readback=%d\nstale_readback=%d\n"
                 "restart_unconfirmed=%d\n",
                 OrbisGraphics::DisplayModeKeys[std::clamp(v.display_mode.load(), 0, 2)].data(),
                 int(v.vsync.load()), v.fps_limit.load(), int(v.async_shaders.load()),
                 int(v.fsr1.load()), int(v.rcas.load()), v.rcas_strength.load(),
                 v.frames_queued.load(),
                 resolution_names[std::clamp(v.render_resolution.load(), 0,
                                             int(resolution_names.size()) - 1)]
                     .c_str(),
                 v.engine_fps.load(), int(v.deferred_readback.load()), int(v.stale_readback.load()),
                 int(v.restart_unconfirmed.load()));
    std::fprintf(
        file,
        "anisotropy=%d\nvibration=%d\nmouse_prompt_distance=%d\nmouse_lock=%d\nmouse_aim_style=%d\n"
        "mouse_aim_sensitivity=%d\n",
        v.anisotropy.load(), v.vibration.load(), v.mouse_prompt_distance.load(),
        int(v.mouse_lock.load()), v.mouse_aim_style.load(), v.mouse_aim_sensitivity.load());
    std::fprintf(file, "live_resolution=%s\n",
                 v.live_resolution < 0 ? "auto"
                 : v.live_resolution   ? "1"
                                       : "0");
    std::fclose(file);
}

/// The render scale of an upscaler preset.
float PresetScale(int preset)
{
    static constexpr float scales[PresetCount] = {1.0f, 1.5f, 1.7f, 2.0f, 3.0f};
    return scales[std::clamp(preset, 0, PresetCount - 1)];
}

/// The name of an upscaler preset.
const char *PresetName(int preset)
{
    static constexpr const char *names[PresetCount] = {"Native AA", "Quality", "Balanced",
                                                       "Performance", "Ultra Performance"};
    return names[std::clamp(preset, 0, PresetCount - 1)];
}

/// The settings-file name of an upscaler.
const char *UpscalerName(int upscaler)
{
    static constexpr const char *names[UpscalerCount] = {"off",    "fsr3", "fsr4",
                                                         "fsr411", "taa",  "dlss"};
    return names[std::clamp(upscaler, 0, UpscalerCount - 1)];
}

} // namespace OrbisSettings
