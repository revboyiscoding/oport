// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// orbisport (2026-12-01, measurement, ORBIS_UMM_VIEW_STATS=1): how much process memory the driver
// keeps per Vulkan object we create. Spider-Man's private memory grew ~2.7 MiB per shader program in
// use (1.1 to 3.4 GiB of heap, 1.8 to 8 GiB private in ~4 min); WPR showed the driver allocating at
// pipeline creation, our own C++ heap only +172 MiB. A Scope reads the private bytes before and
// after one creation call and adds the difference to its kind.
#pragma once

#include <cstddef>
#include <cstdint>

namespace OrbisDriverMem {

enum Kind : int { DescriptorPool, GraphicsPipeline, ComputePipeline, ShaderModule, Kinds };

bool On();

class Scope {
public:
    explicit Scope(Kind kind);
    ~Scope();
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    Kind kind;
    int64_t private0{-1};
    uint64_t t0{0};
};

/// Descriptor pools: total created, and those waiting for the GPU before reuse.
void NotePools(size_t created_total, size_t pending);

/// The 5 s line (with the live pipeline counts of the pipeline cache).
void Report(size_t live_graphics, size_t live_compute);

} // namespace OrbisDriverMem
