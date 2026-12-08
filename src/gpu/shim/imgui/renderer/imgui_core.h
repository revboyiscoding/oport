// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// spartanport: no ImGui overlay in the port; hooks used by the renderer are no-ops.
#pragma once
#include "video_core/renderer_vulkan/vk_common.h"
namespace Frontend
{
class WindowSDL;
}
namespace Vulkan
{
class Instance;
}
namespace ImGui::Core
{
/* No overlay to initialize. */
inline void Initialize(const Vulkan::Instance &, const Frontend::WindowSDL &, u32, vk::Format)
{
}
/* Nothing follows the surface format. */
inline void OnSurfaceFormatChange(vk::Format)
{
}
/* Nothing to shut down. */
inline void Shutdown(vk::Device)
{
}
/* No overlay keeps the renderer drawing. */
inline bool MustKeepDrawing()
{
    return false;
}
/* The overlay's textures: nothing to submit. */
struct TextureManager {
    /* Nothing to submit. */
    static void Submit()
    {
    }
};
} // namespace ImGui::Core
