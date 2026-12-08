// SPDX-License-Identifier: GPL-2.0-or-later
// spartanport: small read-only guest buffers (constants) copied by the GPU command thread (stage A of
// the draw pipeline, vk_draw_pipe.h) into this ring, so the draw recording thread only binds
// them. Positions are monotonic byte counts; a region is reused once the submission that
// recorded its last draw has completed on the GPU. Stage B stamps each packet it records with
// the submission tick (Stamp), stage A retires stamps whose tick the GPU has passed.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <deque>
#include <optional>

#include "common/assert.h"
#include "common/types.h"
#include "video_core/buffer_cache/buffer.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"

namespace Vulkan {

class ConstantRing {
public:
    // 128 MiB (2026-11-06; was 32): TLOU heavy gameplay turned away ~45% of copies with 32 MiB.
    static constexpr u64 Capacity = 128ull << 20;

    ConstantRing(const Instance& instance, Scheduler& scheduler_)
        : scheduler{scheduler_},
          buffer{instance, 0, Capacity, VideoCore::MemoryType::Stream, "spartanport constant ring"} {
        ASSERT(!buffer.mapped_data.empty());
    }

    [[nodiscard]] vk::Buffer Handle() const noexcept {
        return buffer.Handle();
    }

    [[nodiscard]] vk::DeviceAddress DeviceAddress() const noexcept {
        return buffer.BufferDeviceAddress();
    }

    /// Stage A: `size` bytes at `alignment`; returns the ring offset, or nullopt when the ring is
    /// still in use by the GPU (the caller leaves the binding to stage B).
    std::optional<u64> Allocate(u64 size, u64 alignment) {
        u64 at = (position + alignment - 1) & ~(alignment - 1);
        if (at % Capacity + size > Capacity) {
            at += Capacity - at % Capacity; // wrap to the ring start
        }
        const auto in_use = [&] {
            return at + size > Capacity && at + size - Capacity > Floor();
        };
        if (in_use()) {
            Retire();
            if (in_use()) {
                return std::nullopt;
            }
        }
        position = at + size;
        last_abs = at;
        return at % Capacity;
    }

    /// Stage A: absolute (monotonic) position of the last successful Allocate.
    [[nodiscard]] u64 LastAbsolute() const noexcept {
        return last_abs;
    }

    /// orbisport (2026-11-09), constant reuse: a later draw binds again the bytes copied at
    /// absolute position `abs`. Those bytes retire with the packet that copied them, which can be
    /// before the reusing packet has run on the GPU; the pin keeps them from being overwritten
    /// until the reusing packet is done. A 16-byte marker allocation makes the reusing packet's
    /// stamp end past every earlier packet, so "retired >= marker end" means it has completed.
    /// Returns false (the caller copies instead) if the marker does not fit or the copy is old.
    bool PinReuse(u64 abs, u64 alignment) {
        if (position - abs > Capacity / 4) {
            return false; // old: keep a wide margin to the overwrite frontier
        }
        if (!Allocate(16, alignment)) {
            return false;
        }
        const u64 end = position;
        while (!pins.empty() && pins.back().abs >= abs) {
            pins.pop_back(); // a later-ending pin with a lower position covers it
        }
        pins.push_back({end, abs});
        return true;
    }

    [[nodiscard]] u8* Data(u64 offset) noexcept {
        return buffer.mapped_data.data() + offset;
    }

    /// Stage A, after writing: makes the bytes visible to the GPU.
    void Flush(u64 offset, u64 size) {
        buffer.Flush(offset, size);
    }

    /// Stage A: the position the next packet's allocations end at.
    [[nodiscard]] u64 Position() const noexcept {
        return position;
    }

    /// Stage B, after recording a packet whose allocations end at `end`. Stamps of one
    /// submission tick are merged: only the last end per tick is published.
    void Stamp(u64 end) {
        const u64 tick = scheduler.CurrentTick();
        if (end == pending_end) {
            // Nothing new allocated (e.g. the ring is full and stage A stopped allocating): once
            // the tick has moved on, the pending region is complete and must still be published.
            // Before 2026-11-06 it was only published when a new end arrived, so a full ring
            // never retired its last region and stayed full (TLOU gameplay: 0 copies on stage A,
            // ~780k bindings/s left to stage B).
            if (tick != pending_tick && pending_end != last_published) {
                Publish(pending_end, pending_tick);
            }
            return;
        }
        if (tick != pending_tick && pending_end != last_published) {
            Publish(pending_end, pending_tick);
        }
        pending_end = end;
        pending_tick = tick;
    }

private:
    /// Stage A: nothing below this absolute position may be overwritten (the GPU-retired
    /// position, lowered to the oldest copy a still-running reusing packet binds).
    u64 Floor() noexcept {
        while (!pins.empty() && pins.front().end <= retired) {
            pins.pop_front();
        }
        return pins.empty() ? retired : std::min(retired, pins.front().abs);
    }

    void Publish(u64 end, u64 tick) {
        const u64 at = stamps_head.load(std::memory_order_relaxed);
        if (at - stamps_tail.load(std::memory_order_acquire) >= stamps.size()) {
            return; // full: this region retires with a later stamp
        }
        stamps[at % stamps.size()] = {end, tick};
        stamps_head.store(at + 1, std::memory_order_release);
        last_published = end;
    }

    void Retire() {
        auto* semaphore = scheduler.GetWorkSemaphore();
        semaphore->Refresh();
        u64 at = stamps_tail.load(std::memory_order_relaxed);
        const u64 head = stamps_head.load(std::memory_order_acquire);
        while (at < head && semaphore->IsFree(stamps[at % stamps.size()].tick)) {
            retired = stamps[at % stamps.size()].end;
            ++at;
        }
        stamps_tail.store(at, std::memory_order_release);
    }

    struct StampEntry {
        u64 end;
        u64 tick;
    };
    Scheduler& scheduler;
    VideoCore::Buffer buffer;
    u64 position = 0;     ///< stage A
    u64 retired = 0;      ///< stage A: the GPU is done with everything before this
    u64 last_abs = 0;     ///< stage A: absolute position of the last allocation
    struct Pin {
        u64 end; ///< marker end of the reusing packet
        u64 abs; ///< absolute position of the copy it binds
    };
    std::deque<Pin> pins; ///< stage A: monotonic queue (front = lowest abs still pinned)
    u64 pending_end = 0, pending_tick = 0, last_published = 0; ///< stage B
    std::array<StampEntry, 1024> stamps{};
    alignas(64) std::atomic<u64> stamps_head{0}; ///< stage B writes
    alignas(64) std::atomic<u64> stamps_tail{0}; ///< stage A reads
};

} // namespace Vulkan
