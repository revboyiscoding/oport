// SPDX-License-Identifier: GPL-2.0-or-later
// orbisport: the scheduler tick (submission) of the last GPU write to each 4 KiB page of guest
// memory, for every GPU-side writer of the buffer arenas (shader write bindings, DMA copies,
// fills, fence updates, image-to-buffer copies). A readback of GPU-written bytes only has to wait
// for the newest of those submissions, not for all GPU work recorded since (buffer_cache.cpp,
// readback queue). Lock-free: 1 GiB chunks of u64 ticks allocated on first use.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace VideoCore::GpuWriteTicks {

namespace detail {
constexpr unsigned PageShift = 12;
constexpr unsigned ChunkShift = 30;
constexpr std::uint64_t PagesPerChunk = 1ull << (ChunkShift - PageShift);
constexpr std::uint64_t MaxChunks = 1ull << (47 - ChunkShift);

inline std::atomic<std::atomic<std::uint64_t>*>* Chunks() {
    static auto* chunks = new std::atomic<std::atomic<std::uint64_t>*>[MaxChunks]();
    return chunks;
}

inline std::atomic<std::uint64_t>* Chunk(std::uint64_t page, bool create) {
    const std::uint64_t index = page / PagesPerChunk;
    if (index >= MaxChunks) {
        return nullptr;
    }
    auto& slot = Chunks()[index];
    auto* chunk = slot.load(std::memory_order_acquire);
    if (chunk || !create) {
        return chunk;
    }
    auto* fresh = static_cast<std::atomic<std::uint64_t>*>(
        std::calloc(PagesPerChunk, sizeof(std::atomic<std::uint64_t>)));
    if (!fresh) {
        return nullptr;
    }
    std::atomic<std::uint64_t>* expected = nullptr;
    if (!slot.compare_exchange_strong(expected, fresh, std::memory_order_acq_rel)) {
        std::free(fresh);
        return expected;
    }
    return fresh;
}
} // namespace detail

/// Unified memory (step 4, stale-until-sync reads): per 4 KiB page, the tick of the OLDEST GPU write
/// since the page's GPU data was last synced to guest memory (0: none, or unknown). Set by Note when
/// still 0, cleared when the page stops being GPU-modified (RegionManager, ChangeRegionState<GPU,
/// false>). While that write has not completed, guest memory still holds exactly the bytes from
/// before any unsynced GPU work, so a CPU read may be served from it. A clear racing a newer Note
/// leaves 0, which callers treat as "not known stale".
namespace first_detail {
inline std::atomic<std::atomic<std::uint64_t>*>* Chunks() {
    static auto* chunks =
        new std::atomic<std::atomic<std::uint64_t>*>[detail::MaxChunks]();
    return chunks;
}
inline std::atomic<std::uint64_t>* Chunk(std::uint64_t page, bool create) {
    using namespace detail;
    const std::uint64_t index = page / PagesPerChunk;
    if (index >= MaxChunks) {
        return nullptr;
    }
    auto& slot = Chunks()[index];
    auto* chunk = slot.load(std::memory_order_acquire);
    if (chunk || !create) {
        return chunk;
    }
    auto* fresh = static_cast<std::atomic<std::uint64_t>*>(
        std::calloc(PagesPerChunk, sizeof(std::atomic<std::uint64_t>)));
    if (!fresh) {
        return nullptr;
    }
    std::atomic<std::uint64_t>* expected = nullptr;
    if (!slot.compare_exchange_strong(expected, fresh, std::memory_order_acq_rel)) {
        std::free(fresh);
        return expected;
    }
    return fresh;
}
} // namespace first_detail

/// The oldest unsynced GPU write tick of the 4 KiB page holding addr (0: none or unknown).
inline std::uint64_t First(std::uint64_t addr) {
    const std::uint64_t page = addr >> detail::PageShift;
    auto* chunk = first_detail::Chunk(page, false);
    return chunk ? chunk[page % detail::PagesPerChunk].load(std::memory_order_acquire) : 0;
}

/// The pages of [addr, addr + size) hold no unsynced GPU writes any more.
inline void ClearFirst(std::uint64_t addr, std::uint64_t size) {
    if (!size) {
        return;
    }
    using namespace detail;
    for (std::uint64_t page = addr >> PageShift, last = (addr + size - 1) >> PageShift; page <= last;
         ++page) {
        if (auto* chunk = first_detail::Chunk(page, false)) {
            chunk[page % PagesPerChunk].store(0, std::memory_order_release);
        }
    }
}

/// Records that the submission `tick` writes [addr, addr + size).
/// orbisport (2026-10-30): the GPU thread notes the same written bindings draw after draw within
/// one submission, page by page (inFamous city: Note, Chunk and the compare-exchange ~10% of the
/// GPU thread). Cells only ever rise, so a range this thread already raised to a tick >= `tick`
/// needs nothing: each thread keeps its last few noted ranges. The chunk is looked up once per
/// 1 GiB chunk instead of once per page.
inline void Note(std::uint64_t addr, std::uint64_t size, std::uint64_t tick) {
    if (!size) {
        return;
    }
    using namespace detail;
    const std::uint64_t first = addr >> PageShift;
    const std::uint64_t last = (addr + size - 1) >> PageShift;
    struct Recent {
        std::uint64_t first, last, tick;
    };
    static constexpr unsigned RecentCount = 8;
    static thread_local Recent recent[RecentCount] = {
        {~0ull, 0, 0}, {~0ull, 0, 0}, {~0ull, 0, 0}, {~0ull, 0, 0},
        {~0ull, 0, 0}, {~0ull, 0, 0}, {~0ull, 0, 0}, {~0ull, 0, 0}};
    static thread_local unsigned next_recent = 0;
    for (const Recent& r : recent) {
        if (r.tick >= tick && r.first <= first && last <= r.last) {
            return;
        }
    }
    std::atomic<std::uint64_t>* chunk = nullptr;
    std::atomic<std::uint64_t>* first_chunk = nullptr;
    std::uint64_t chunk_index = ~0ull;
    for (std::uint64_t page = first; page <= last; ++page) {
        const std::uint64_t index = page / PagesPerChunk;
        if (index != chunk_index) {
            chunk = Chunk(page, true);
            first_chunk = first_detail::Chunk(page, true);
            chunk_index = index;
        }
        if (first_chunk) {
            auto& fcell = first_chunk[page % PagesPerChunk];
            std::uint64_t zero = 0;
            if (fcell.load(std::memory_order_relaxed) == 0) {
                fcell.compare_exchange_strong(zero, tick, std::memory_order_acq_rel);
            }
        }
        if (!chunk) {
            continue;
        }
        auto& cell = chunk[page % PagesPerChunk];
        std::uint64_t prev = cell.load(std::memory_order_relaxed);
        while (prev < tick && !cell.compare_exchange_weak(prev, tick, std::memory_order_relaxed)) {
        }
    }
    recent[next_recent] = {first, last, tick};
    next_recent = (next_recent + 1) % RecentCount;
}

/// The newest tick recorded for any page of [addr, addr + size) (0: none recorded).
inline std::uint64_t Max(std::uint64_t addr, std::uint64_t size) {
    if (!size) {
        return 0;
    }
    using namespace detail;
    std::uint64_t newest = 0;
    for (std::uint64_t page = addr >> PageShift, last = (addr + size - 1) >> PageShift; page <= last;
         ++page) {
        if (auto* chunk = Chunk(page, false)) {
            const std::uint64_t t = chunk[page % PagesPerChunk].load(std::memory_order_relaxed);
            newest = t > newest ? t : newest;
        }
    }
    return newest;
}

} // namespace VideoCore::GpuWriteTicks
