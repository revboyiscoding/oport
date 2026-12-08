// SPDX-FileCopyrightText: Copyright 2026 orbisport
// SPDX-License-Identifier: GPL-2.0-or-later
//
// ORBIS_OPTIMISED_PM=1: enables the PM4 / draw-pipe optimisations (binding caches, register block
// deduplication, coalesced-draw prefetch, reduced draw-pipe drains, sorted GPU-write overlap checks).
// Off by default so the baseline path remains unchanged unless opted in. Each feature's own
// environment variable overrides it (=0 off, =1 on):
//   ORBIS_BIND_CACHE, ORBIS_WRITTEN_BIND_CACHE   binding caches (read >= 1 MiB, written >= 64 KiB)
//   ORBIS_REG_BLOCK_DEDUP                        unchanged register blocks not sent to stage B
//   ORBIS_PREFETCH_PREPARED                      prepared-draw prefetch for coalesced draws
//   ORBIS_VO_DRAIN_SKIP, ORBIS_ASC_DMA_PIPE      fewer draw-pipe drains
// and, with no variable of their own: pipeline-lookup housekeeping every 16th lookup, and the
// sorted pending-GPU-write list (binary-search overlap check).
#pragma once

#include <cstdio>
#include <cstdlib>

namespace Common {

inline bool OptimisedPm() {
    static const bool on = [] {
        const char* env = std::getenv("ORBIS_OPTIMISED_PM");
        const bool enabled = env && env[0] == '1';
        std::printf("GPU: optimised PM4 path %s (ORBIS_OPTIMISED_PM)\n",
                    enabled ? "on" : "off");
        std::fflush(stdout);
        return enabled;
    }();
    return on;
}

/// A feature of the set: its own variable decides when set (=0 off, anything else on), else
/// ORBIS_OPTIMISED_PM.
inline bool OptimisedPmFeature(const char* variable) {
    const char* env = std::getenv(variable);
    if (env && env[0]) {
        return env[0] != '0';
    }
    return OptimisedPm();
}

} // namespace Common
