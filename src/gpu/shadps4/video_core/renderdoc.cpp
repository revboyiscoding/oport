// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/assert.h"
#include "common/logging/formatter.h"
#include "core/emulator_settings.h"
#include "video_core/renderdoc.h"

extern "C" const char* orbis_logs_dir(void);
extern "C" const char* orbis_title_id(void);

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <string>
#include "video_core/renderdoc_app.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace VideoCore {

enum class CaptureState {
    Idle,
    Triggered,
    InProgress,
};
static CaptureState capture_state{CaptureState::Idle};
static std::atomic<u32> screenshot_game_only_count{0};
static std::atomic<u32> screenshot_with_overlays_count{0};

RENDERDOC_API_1_6_0* rdoc_api{};

void LoadRenderDoc() {
    const char* env = std::getenv("ORBIS_RENDERDOC");
    const bool env_enabled = (env && env[0] == '1');
    if (!env_enabled && !EmulatorSettings.IsRenderdocEnabled()) {
        return;
    }

#ifdef WIN32
    HMODULE mod = GetModuleHandleA("renderdoc.dll");
    if (!mod) {
        // 1. Try next to executable
        wchar_t exe_path_buf[MAX_PATH] = {};
        if (GetModuleFileNameW(NULL, exe_path_buf, MAX_PATH) > 0) {
            std::filesystem::path exe_dir = std::filesystem::path(exe_path_buf).parent_path();
            std::filesystem::path local_dll = exe_dir / "renderdoc.dll";
            if (std::filesystem::exists(local_dll)) {
                mod = LoadLibraryW(local_dll.c_str());
            }
        }
    }
    if (!mod) {
        // 2. Try registry
        HKEY h_reg_key;
        LONG result = RegOpenKeyExW(HKEY_LOCAL_MACHINE,
                                    L"SOFTWARE\\Classes\\RenderDoc.RDCCapture.1\\DefaultIcon\\", 0,
                                    KEY_READ, &h_reg_key);
        if (result == ERROR_SUCCESS) {
            std::array<wchar_t, MAX_PATH> key_str{};
            DWORD str_sz_out{static_cast<DWORD>(key_str.size() * sizeof(wchar_t))};
            result = RegQueryValueExW(h_reg_key, L"", 0, NULL, (LPBYTE)key_str.data(), &str_sz_out);
            RegCloseKey(h_reg_key);
            if (result == ERROR_SUCCESS) {
                std::filesystem::path path{key_str.data()};
                path = path.parent_path() / "renderdoc.dll";
                if (std::filesystem::exists(path)) {
                    mod = LoadLibraryW(path.c_str());
                }
            }
        }
    }
    if (!mod) {
        // 3. Try standard installation path
        std::filesystem::path default_install = "C:\\Program Files\\RenderDoc\\renderdoc.dll";
        if (std::filesystem::exists(default_install)) {
            mod = LoadLibraryW(default_install.c_str());
        }
    }
    if (!mod) {
        // 4. Try generic LoadLibraryA in case it is on PATH
        mod = LoadLibraryA("renderdoc.dll");
    }

    if (!mod) {
        std::printf("RenderDoc: renderdoc.dll not found; continuing without capture\n");
        std::fflush(stdout);
        return;
    }

    const auto RENDERDOC_GetAPI =
        reinterpret_cast<pRENDERDOC_GetAPI>(GetProcAddress(mod, "RENDERDOC_GetAPI"));
    if (!RENDERDOC_GetAPI) {
        std::printf("RenderDoc: RENDERDOC_GetAPI symbol not found; continuing without capture\n");
        std::fflush(stdout);
        return;
    }
    const s32 ret = RENDERDOC_GetAPI(eRENDERDOC_API_Version_1_6_0, (void**)&rdoc_api);
    if (ret != 1 || !rdoc_api) {
        std::printf("RenderDoc: failed to initialize RenderDoc API 1.6.0; continuing without capture\n");
        std::fflush(stdout);
        return;
    }
#else
#ifdef ANDROID
    static constexpr const char RENDERDOC_LIB[] = "libVkLayer_GLES_RenderDoc.so";
#else
    static constexpr const char RENDERDOC_LIB[] = "librenderdoc.so";
#endif
    void* mod = dlopen(RENDERDOC_LIB, RTLD_NOW | RTLD_NOLOAD);
    if (!mod) {
        mod = dlopen(RENDERDOC_LIB, RTLD_NOW);
    }
    if (mod) {
        const auto RENDERDOC_GetAPI =
            reinterpret_cast<pRENDERDOC_GetAPI>(dlsym(mod, "RENDERDOC_GetAPI"));
        if (RENDERDOC_GetAPI) {
            RENDERDOC_GetAPI(eRENDERDOC_API_Version_1_6_0, (void**)&rdoc_api);
        }
    }
    if (!rdoc_api) {
        std::printf("RenderDoc: %s not found; continuing without capture\n", RENDERDOC_LIB);
        std::fflush(stdout);
        return;
    }
#endif

    if (rdoc_api) {
        rdoc_api->SetCaptureKeys(nullptr, 0);
        rdoc_api->UnloadCrashHandler();

        // Capture template: <logs>/rdoc/<title>_YYYYMMDD_HHMMSS
        std::filesystem::path rdoc_dir = std::filesystem::path(orbis_logs_dir()) / "rdoc";
        std::error_code ec;
        std::filesystem::create_directories(rdoc_dir, ec);

        std::time_t t = std::time(nullptr);
        std::tm tm_buf{};
#ifdef _WIN32
        localtime_s(&tm_buf, &t);
#else
        localtime_r(&t, &tm_buf);
#endif
        char time_str[32] = {};
        std::strftime(time_str, sizeof(time_str), "%Y%m%d_%H%M%S", &tm_buf);

        const char* title = orbis_title_id();
        const std::string prefix =
            (title && title[0] && std::string_view(title) != "UNKNOWN") ? title : "capture";
        std::string template_path = (rdoc_dir / (prefix + "_" + std::string(time_str))).generic_string();
        rdoc_api->SetCaptureFilePathTemplate(template_path.c_str());

        std::printf("RenderDoc: loaded successfully, capture directory %s (template %s)\n",
                    rdoc_dir.generic_string().c_str(), template_path.c_str());
        std::fflush(stdout);
    }
}

void StartCapture() {
    if (!rdoc_api) {
        return;
    }

    if (capture_state == CaptureState::Triggered) {
        rdoc_api->StartFrameCapture(nullptr, nullptr);
        capture_state = CaptureState::InProgress;
    }
}

void EndCapture() {
    if (!rdoc_api) {
        return;
    }

    if (capture_state == CaptureState::InProgress) {
        rdoc_api->EndFrameCapture(nullptr, nullptr);
        capture_state = CaptureState::Idle;

        const u32 num = rdoc_api->GetNumCaptures();
        if (num > 0) {
            char filename[MAX_PATH] = {};
            u32 len = sizeof(filename);
            if (rdoc_api->GetCapture(num - 1, filename, &len, nullptr)) {
                std::printf("RenderDoc: capture saved to %s\n", filename);
                std::fflush(stdout);
            }
        }
    }
}

void TriggerCapture() {
    if (capture_state == CaptureState::Idle) {
        capture_state = CaptureState::Triggered;
    }
}

bool IsCapturing() {
    return capture_state == CaptureState::InProgress;
}

void SetOutputDir(const std::filesystem::path& path, const std::string& prefix) {
    if (!rdoc_api) {
        return;
    }
    std::error_code ec;
    std::filesystem::create_directories(path, ec);
    rdoc_api->SetCaptureFilePathTemplate((path / prefix).generic_string().c_str());
}

bool IsRenderDocLoaded() {
    return rdoc_api != nullptr;
}

void RequestScreenshot(const ScreenshotRequest request) {
    switch (request) {
    case ScreenshotRequest::GameOnly:
        screenshot_game_only_count.fetch_add(1, std::memory_order_relaxed);
        break;
    case ScreenshotRequest::WithOverlays:
        screenshot_with_overlays_count.fetch_add(1, std::memory_order_relaxed);
        break;
    case ScreenshotRequest::None:
    default:
        break;
    }
}

u32 ConsumeGameOnlyScreenshotRequests() {
    return screenshot_game_only_count.exchange(0, std::memory_order_acq_rel);
}

u32 ConsumeWithOverlaysScreenshotRequests() {
    return screenshot_with_overlays_count.exchange(0, std::memory_order_acq_rel);
}

ScreenshotRequests ConsumeScreenshotRequests() {
    return ScreenshotRequests{
        .game_only_count = ConsumeGameOnlyScreenshotRequests(),
        .with_overlays_count = ConsumeWithOverlaysScreenshotRequests(),
    };
}

} // namespace VideoCore
