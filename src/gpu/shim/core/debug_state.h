// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// spartanport: shadPS4's frame/register dump tooling is not part of this port.
#pragma once
#include <span>
#include <string>
#include "common/types.h"
#include "shader_recompiler/runtime_info.h"
#include "video_core/amdgpu/regs.h"
#include "video_core/renderer_vulkan/vk_common.h"

namespace DebugStateType
{
/* The command queues a dump names. */
enum class QueueType {
    dcb = 0,
    ccb = 1,
    acb = 2
};
/* A command queue dump (never kept). */
struct QueueDump {
    QueueType type;
    u32 submit_num;
    u32 num2;
    std::vector<u32> data;
    uintptr_t base_addr;
};
/* shadPS4's debug state: every hook is a no-op here. */
class DebugStateImpl
{
  public:
    using CsState = AmdGpu::ComputeProgram;
    bool is_using_fsr{};
    /* Frame, draw and dispatch counters: not kept. */
    void IncFlipFrameNum()
    {
    }
    /* Not counted. */
    void IncDrawCall() noexcept
    {
    }
    /* Not counted. */
    void IncDispatch() noexcept
    {
    }
    /* Not counted. */
    void IncGnmFrameNum()
    {
    }
    /* Always frame 0. */
    u32 GetFrameNum() const
    {
        return 0;
    }
    /* Frames are never dumped. */
    bool DumpingCurrentFrame() const
    {
        return false;
    }
    /* Registers are never dumped. */
    bool DumpingCurrentReg()
    {
        return false;
    }
    /* Submissions never pause. */
    bool ShouldPauseInSubmit() const
    {
        return false;
    }
    /* Queue dumps are dropped. */
    void PushQueueDump(QueueDump)
    {
    }
    /* Register dumps are dropped. */
    void PushRegsDump(uintptr_t, uintptr_t, const AmdGpu::Regs &)
    {
    }
    /* Compute register dumps are dropped. */
    void PushRegsDumpCompute(uintptr_t, uintptr_t, const CsState &)
    {
    }
    /* Shaders are not collected. */
    void CollectShader(const std::string &, Shader::SwStage, vk::ShaderModule, std::span<const u32>,
                       std::span<const u32>, std::span<const u32>, bool)
    {
    }
    /* Debug messages are dropped. */
    void ShowDebugMessage(std::string)
    {
    }
    /* Guest threads are never paused. */
    bool IsGuestThreadsPaused() const
    {
        return false;
    }
    /* Pausing guest threads does nothing. */
    void PauseGuestThreads()
    {
    }
    /* Nothing to resume. */
    void ResumeGuestThreads()
    {
    }
};
} // namespace DebugStateType
/* The debug state the vendored code calls. */
inline DebugStateType::DebugStateImpl DebugStateInstance;
#define DebugState DebugStateInstance
