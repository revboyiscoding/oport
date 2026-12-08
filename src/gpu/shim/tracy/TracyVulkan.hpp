// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// spartanport: profiler disabled.
#pragma once
#include "Tracy.hpp"
#define TracyVkCtx void *
#define TracyVkCollect(ctx, cmdbuf)
#define TracyVkNamedZoneC(ctx, var, cmd, name, color, active)
#define TracyVkContextName(ctx, name, size)
#define TracyVkContextHostCalibrated(...) nullptr
#define TracyVkDestroy(ctx)
namespace tracy
{
/* A Vulkan profiler zone: does nothing. */
struct VkCtxScope {
    /* Takes any arguments and ignores them. */
    template <class... A> VkCtxScope(A &&...)
    {
    }
};
} // namespace tracy
