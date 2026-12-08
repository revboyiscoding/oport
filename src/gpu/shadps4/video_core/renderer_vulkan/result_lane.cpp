// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "video_core/renderer_vulkan/result_lane.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace ResultLane {
namespace {

/// Outputs larger than this are left to the existing readback paths (buffers, images).
constexpr uint64_t MAX_OUTPUT = 4ull << 20;
constexpr uint64_t MAX_IMAGE_OUTPUT = 1ull << 20;
/// Outputs kept per label; more are dropped (and counted).
constexpr size_t MAX_PENDING = 64;

struct State {
    std::mutex mutex;
    std::vector<uint32_t> hashes;
    std::vector<Output> pending;
    uint64_t noted = 0, skipped_tiled = 0, skipped_big = 0, dropped = 0;
    uint64_t buffers = 0, images = 0, labels = 0;
    std::chrono::steady_clock::time_point last_report = std::chrono::steady_clock::now();
};

/// The lane state (producer list read once from ORBIS_RESULT_PRODUCERS).
State& Get() {
    static State* state = [] {
        auto* s = new State;
        const char* e = std::getenv("ORBIS_RESULT_PRODUCERS");
        while (e && *e) {
            char* end = nullptr;
            const unsigned long h = std::strtoul(e, &end, 16);
            if (end == e) {
                break;
            }
            s->hashes.push_back(static_cast<uint32_t>(h));
            e = (*end == ',') ? end + 1 : end;
        }
        if (!s->hashes.empty()) {
            std::printf("GPU: result lane for %zu compute shaders: their outputs are copied back at "
                        "the next end-of-pipe label (ORBIS_RESULT_PRODUCERS)\n",
                        s->hashes.size());
            std::fflush(stdout);
        }
        return s;
    }();
    return *state;
}

/// Prints and clears the 5 s counts when due. Caller holds the mutex.
void MaybeReport(State& s) {
    const auto now = std::chrono::steady_clock::now();
    if (now - s.last_report < std::chrono::seconds(5)) {
        return;
    }
    s.last_report = now;
    std::printf("Result lane (5 s): %llu outputs noted, copied %llu buffers / %llu images at %llu "
                "labels, skipped %llu tiled / %llu too large / %llu over the per-label limit\n",
                (unsigned long long)s.noted, (unsigned long long)s.buffers,
                (unsigned long long)s.images, (unsigned long long)s.labels,
                (unsigned long long)s.skipped_tiled, (unsigned long long)s.skipped_big,
                (unsigned long long)s.dropped);
    std::fflush(stdout);
    s.noted = s.skipped_tiled = s.skipped_big = s.dropped = 0;
    s.buffers = s.images = s.labels = 0;
}

} // namespace

bool On() {
    return !Get().hashes.empty();
}

void NoteOutput(uint64_t hash, uint64_t addr, uint64_t size, bool image, bool tiled) {
    if (!On() || !addr || !size) {
        return;
    }
    State& s = Get();
    if (std::find(s.hashes.begin(), s.hashes.end(), static_cast<uint32_t>(hash)) == s.hashes.end()) {
        return;
    }
    std::scoped_lock lock{s.mutex};
    ++s.noted;
    if (image && tiled) {
        ++s.skipped_tiled;
        return;
    }
    if (size > (image ? MAX_IMAGE_OUTPUT : MAX_OUTPUT)) {
        ++s.skipped_big;
        return;
    }
    for (const auto& o : s.pending) {
        if (o.addr == addr && o.size == size) {
            return;
        }
    }
    if (s.pending.size() >= MAX_PENDING) {
        ++s.dropped;
        return;
    }
    s.pending.push_back({addr, size, image});
}

std::vector<Output> TakePending() {
    if (!On()) {
        return {};
    }
    State& s = Get();
    std::scoped_lock lock{s.mutex};
    MaybeReport(s);
    std::vector<Output> out;
    out.swap(s.pending);
    return out;
}

void NoteDelivered(uint32_t buffers, uint32_t images) {
    State& s = Get();
    std::scoped_lock lock{s.mutex};
    s.buffers += buffers;
    s.images += images;
    ++s.labels;
}

} // namespace ResultLane
