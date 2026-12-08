// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// spartanport: devtools GPU memory viewer is not part of the port.
#pragma once
#include <string>
#include <vector>
#include "common/types.h"
namespace Core::Devtools::Widget
{
/* A row of the GPU memory viewer. */
struct GpuMemoryRow {
    std::string name;
    u64 bytes;
};
/* A group of rows. */
struct GpuMemoryGroup {
    std::string name;
    std::vector<GpuMemoryRow> rows;
};
/* The viewer: never enabled; published groups are dropped. */
struct GpuMemoryViewer {
    /* Never enabled. */
    static bool IsEnabled()
    {
        return false;
    }
    /* Drops the group. */
    static void Publish(GpuMemoryGroup &&)
    {
    }
};
} // namespace Core::Devtools::Widget
