// SPDX-FileCopyrightText: Copyright 2026 orbisport
// SPDX-License-Identifier: GPL-2.0-or-later
//
// ORBIS_STAGEA_PROFILE=1: profiles where Stage A (GPU command thread: PM4 parsing, pipeline
// selection, and draw-pipe packet submission) spends its time, broken down by step. One rdtsc
// per step transition; printed every 10 s (per draw, per dispatch, per frame, and per second).
#pragma once

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <intrin.h>

#include "common/types.h"

namespace StageAProf {

enum Phase : u32 {
    Idle,          ///< waiting for submissions (not work)
    Decode,        ///< PM4 packet loop and packet handlers (default)
    RegWrite,      ///< ApplyGraphicsRegisterPacket (every packet)
    DrainWait,     ///< DrainDrawPipe: waiting for the recording thread
    DrawSelect,    ///< draw: pipeline selection incl. prepared-pipeline validation
    DrawPacket,    ///< draw: PostDraw (packet / batch building, pending-write checks)
    DrawRing,      ///< draw: CollectRingBindings (constant ring copies)
    DispatchSelect,///< dispatch: compute pipeline selection, checks before the packet
    DispatchPacket,///< dispatch: PostDraw for the dispatch packet
    DispatchRing,  ///< dispatch: CollectRingBindings
    NumPhases
};

inline constexpr const char* kNames[NumPhases] = {
    "idle (waiting for submissions)", "PM4 decode + packet handlers", "register writes",
    "drain waits (for stage B)",       "draw: pipeline select + validate", "draw: packet build",
    "draw: constant ring copies",      "dispatch: pipeline select + checks", "dispatch: packet build",
    "dispatch: constant ring copies"};

inline bool On() {
    static const bool on = [] {
        const char* env = std::getenv("ORBIS_STAGEA_PROFILE");
        const bool enabled = env && env[0] == '1';
        if (enabled) {
            std::printf("GPU: stage A step profile on (ORBIS_STAGEA_PROFILE)\n");
            std::fflush(stdout);
        }
        return enabled;
    }();
    return on;
}

// Written by the command thread only (on_thread: set once in Liverpool::Process).
inline thread_local bool on_thread = false;
inline std::array<u64, NumPhases> cycles{};
inline u64 draws = 0, dispatches = 0;
inline u32 current = Decode;
inline u64 last = 0;

/// Switches to `phase`; returns the step the thread was in.
inline u32 Enter(u32 phase) {
    if (!on_thread || !On()) {
        return phase;
    }
    const u64 now = __rdtsc();
    if (last) {
        cycles[current] += now - last;
    }
    last = now;
    const u32 previous = current;
    current = phase;
    return previous;
}

/// Restores the step on scope exit.
struct Scope {
    u32 previous;
    explicit Scope(u32 phase) : previous{Enter(phase)} {}
    ~Scope() {
        Enter(previous);
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

} // namespace StageAProf
