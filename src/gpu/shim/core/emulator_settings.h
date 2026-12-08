// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// spartanport: shadPS4 settings used by the video core, read once from ORBIS_* environment
// variables (defaults match shadPS4 except the pipeline cache, which is on).
#pragma once
#include <algorithm>
#include <cstdlib>
#include <string>
#include "common/types.h"

/* The primary display's refresh rate, 60 when unknown (orbisgpu.cpp). */
u32 OrbisDisplayRefreshHz();

/* How GPU-written memory is read back to the CPU. */
enum GpuReadbacksMode : int {
    Disabled,
    Relaxed,
    Precise
};

/* The video core's settings: each read once from its environment variable. */
class EmulatorSettingsImpl
{
  public:
    /* The settings instance. */
    static EmulatorSettingsImpl *GetInstance()
    {
        static EmulatorSettingsImpl s;
        return &s;
    }
    /* A yes/no variable: on when it starts with 1, y or t; `fallback` when unset. */
    static bool Flag(const char *name, bool fallback)
    {
        const char *v = std::getenv(name);
        return v ? (v[0] == '1' || v[0] == 'y' || v[0] == 't') : fallback;
    }
    /* A number variable, `fallback` when unset. */
    static long Number(const char *name, long fallback)
    {
        const char *v = std::getenv(name);
        return v ? std::strtol(v, nullptr, 10) : fallback;
    }
    /* ORBIS_GPU_ID, default -1. */
    s32 GetGpuId()
    {
        static const auto value = s32(Number("ORBIS_GPU_ID", -1));
        return value;
    }
    /* ORBIS_INTERNAL_WIDTH, default 1920. */
    u32 GetInternalScreenWidth()
    {
        static const auto value = u32(Number("ORBIS_INTERNAL_WIDTH", 1920));
        return value;
    }
    /* ORBIS_INTERNAL_HEIGHT, default 1080. */
    u32 GetInternalScreenHeight()
    {
        static const auto value = u32(Number("ORBIS_INTERNAL_HEIGHT", 1080));
        return value;
    }
    /* ORBIS_PRESENT_MODE, default Mailbox. */
    std::string GetPresentMode()
    {
        const char *v = std::getenv("ORBIS_PRESENT_MODE");
        return v ? v : "Mailbox";
    }
    /* ORBIS_READBACKS (0 disabled, 1 relaxed, 2 precise), relaxed by default: without readbacks
     * FaceGen reads stale GPU-written vertices (vertex explosions); in the test scene it costs no
     * measurable frame rate. */
    u32 GetReadbacksMode()
    {
        static const auto value = u32(Number("ORBIS_READBACKS", GpuReadbacksMode::Relaxed));
        return value;
    }
    /* ORBIS_VBLANK_HZ, default 60. 0 (uncapped presets): vblank runs at 480 Hz so a finished frame is
     * shown within ~2 ms instead of waiting for the next display-rate vblank (below the display
     * rate frames alternated 10/20 ms at 100 Hz: judder), and GetFrameLimit() caps the rate at the
     * display refresh, at most 120 (above ~120 FPS movement timing breaks: running slows). An
     * explicit ORBIS_VBLANK_HZ is used as given, without a limit (measurements). */
    u32 GetVblankFrequency()
    {
        static const u32 value = [] {
            const long hz = Number("ORBIS_VBLANK_HZ", 60);
            return hz > 0 ? u32(hz) : 480u;
        }();
        return value;
    }
    /* Frames per second the present thread lets through; 0 = no limit. ORBIS_FPS_LIMIT overrides. */
    u32 GetFrameLimit()
    {
        static const u32 value = [] {
            const long limit = Number("ORBIS_FPS_LIMIT", -1);
            if (limit >= 0)
                return u32(limit);
            return Number("ORBIS_VBLANK_HZ", 60) > 0 ? 0u
                                                     : std::min<u32>(OrbisDisplayRefreshHz(), 120);
        }();
        return value;
    }
    /* ORBIS_COPY_GPU_BUFFERS, default off. */
    bool IsCopyGpuBuffers()
    {
        static const auto value = Flag("ORBIS_COPY_GPU_BUFFERS", false);
        return value;
    }
    /* ORBIS_DIRECT_MEMORY_ACCESS, default off. */
    bool IsDirectMemoryAccessEnabled()
    {
        static const auto value = Flag("ORBIS_DIRECT_MEMORY_ACCESS", false);
        return value;
    }
    /* ORBIS_DUMP_SHADERS, default off. */
    bool IsDumpShaders()
    {
        static const auto value = Flag("ORBIS_DUMP_SHADERS", false);
        return value;
    }
    /* ORBIS_HDR, default off. */
    bool IsHdrAllowed()
    {
        static const auto value = Flag("ORBIS_HDR", false);
        return value;
    }
    /* ORBIS_NULL_GPU, default off. */
    bool IsNullGPU()
    {
        static const auto value = Flag("ORBIS_NULL_GPU", false);
        return value;
    }
    /* Always off in the port. */
    bool IsPatchShaders()
    {
        return false;
    }
    /* Always off in the port. */
    bool IsPipelineCacheArchived()
    {
        return false;
    }
    /* ORBIS_PIPELINE_CACHE, default on. */
    bool IsPipelineCacheEnabled()
    {
        static const auto value = Flag("ORBIS_PIPELINE_CACHE", true);
        return value;
    }
    /* ORBIS_READBACK_LINEAR, default off. */
    bool IsReadbackLinearImagesEnabled()
    {
        static const auto value = Flag("ORBIS_READBACK_LINEAR", false);
        return value;
    }
    /* Always off in the port. */
    bool IsRenderdocEnabled()
    {
        return false;
    }
    /* Always off in the port. */
    bool IsShaderCollect()
    {
        return false;
    }
    /* Always off in the port. */
    bool IsUserfaultfdTracking()
    {
        return false;
    }
    /* Always off in the port. */
    bool IsVkCrashDiagnosticEnabled()
    {
        return false;
    }
    /* ORBIS_VK_MARKERS, default off. */
    bool IsVkGuestMarkersEnabled()
    {
        static const auto value = Flag("ORBIS_VK_MARKERS", false);
        return value;
    }
    /* ORBIS_VK_MARKERS, default off. */
    bool IsVkHostMarkersEnabled()
    {
        static const auto value = Flag("ORBIS_VK_MARKERS", false);
        return value;
    }
    /* Always on in the port. */
    bool IsVkValidationCoreEnabled()
    {
        return true;
    }
    /* ORBIS_VK_VALIDATION, default off. */
    bool IsVkValidationEnabled()
    {
        static const auto value = Flag("ORBIS_VK_VALIDATION", false);
        return value;
    }
    /* Always off in the port. */
    bool IsVkValidationGpuEnabled()
    {
        return false;
    }
    /* ORBIS_VK_VALIDATION_SYNC, default off. */
    bool IsVkValidationSyncEnabled()
    {
        static const auto value = Flag("ORBIS_VK_VALIDATION_SYNC", false);
        return value;
    }
};
#define EmulatorSettings (*EmulatorSettingsImpl::GetInstance())
