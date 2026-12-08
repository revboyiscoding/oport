// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <type_traits>
#include <vector>

#include "orbis_toggles.h"
#include "common/debug.h"
#include "common/types.h"
#include "core/emulator_settings.h"
#include "video_core/buffer_cache/region_manager.h"

namespace VideoCore {

class MemoryTracker {
public:
    static constexpr size_t MAX_CPU_PAGE_BITS = 40;
    static constexpr size_t NUM_HIGH_PAGES = 1ULL << (MAX_CPU_PAGE_BITS - TRACKER_HIGHER_PAGE_BITS);
    static constexpr size_t MANAGER_POOL_SIZE = 32;

public:
    explicit MemoryTracker(PageManager& tracker_) : tracker{&tracker_} {
        GetRegionLockMode();
    }
    ~MemoryTracker() = default;

    /// Returns true if a region has been modified from the CPU
    bool IsRegionCpuModified(VAddr query_cpu_addr, u64 query_size) noexcept {
        return IteratePages<true, false>(
            query_cpu_addr, query_size, [](RegionManager* manager, u64 offset, size_t size) {
                return manager->template IsRegionModified<Type::CPU>(offset, size);
            });
    }

    /// orbisport (CPU write signals): as IsRegionCpuModified without creating region records (any
    /// thread; a range without a record answers false, the caller then takes its full path).
    bool IsRegionCpuModifiedNoCreate(VAddr query_cpu_addr, u64 query_size) noexcept {
        return IteratePages<false, false>(
            query_cpu_addr, query_size, [](RegionManager* manager, u64 offset, size_t size) {
                return manager->template IsRegionModified<Type::CPU>(offset, size);
            });
    }

    /// Returns true if a region has been modified from the GPU
    bool IsRegionGpuModified(VAddr query_cpu_addr, u64 query_size) noexcept {
        return IteratePages<false, false>(
            query_cpu_addr, query_size, [](RegionManager* manager, u64 offset, size_t size) {
                return manager->template IsRegionModified<Type::GPU>(offset, size);
            });
    }

    /// Mark region as CPU modified, notifying the device_tracker about this change
    void MarkRegionAsCpuModified(VAddr dirty_cpu_addr, u64 query_size) {
        IteratePages<false>(dirty_cpu_addr, query_size,
                            [](RegionManager* manager, u64 offset, size_t size) {
                                ScopedRegionLock lk{manager, RegionLockSite::MarkCpuModified};
                                manager->template ChangeRegionState<Type::CPU, true>(
                                    manager->GetCpuAddr() + offset, size);
                            });
    }

    /// spartanport: see RegionManager::ExtendWriteFault.
    void ExtendWriteFault(VAddr window_addr, u64 size) {
        IteratePages<false>(window_addr, size,
                            [](RegionManager* manager, u64 offset, size_t size) {
                                ScopedRegionLock lk{manager, RegionLockSite::ExtendWriteFault};
                                manager->ExtendWriteFault(manager->GetCpuAddr() + offset, size);
                            });
    }

    /// orbisport (CPU write signals): see RegionManager::SetPinned. The range is also kept, so a
    /// region created later (first GPU use) starts with it pinned (CreateRegion): pins come from
    /// game threads, which must not create regions (that raced the recording thread on
    /// fps-overnight, a crash at load).
    void SetPinned(VAddr addr, u64 size, bool pin) {
        std::scoped_lock lock{pinned_mutex};
        if (pin) {
            pinned_ranges.emplace_back(addr, addr + size);
        } else {
            std::erase_if(pinned_ranges, [&](const auto& r) {
                return r.first >= addr && r.second <= addr + size;
            });
        }
        IteratePages<false>(addr, size, [pin](RegionManager* manager, u64 offset, size_t size) {
            ScopedRegionLock lk{manager, RegionLockSite::PinRange};
            manager->SetPinned(manager->GetCpuAddr() + offset, size, pin);
        });
    }

    /// orbisport (CPU write signals): see RegionManager::RemarkPinned (existing regions only: a
    /// region not created yet has no pinned pages).
    void RemarkPinned(VAddr addr, u64 size) {
        IteratePages<false>(addr, size, [](RegionManager* manager, u64 offset, size_t size) {
            ScopedRegionLock lk{manager, RegionLockSite::RemarkPinned};
            manager->RemarkPinned(manager->GetCpuAddr() + offset, size);
        });
    }

    /// orbisport (false-sharing write faults): hands one GPU-modified 4 KiB page to the CPU without
    /// downloading it. Under the page's region lock: `eligible()` decides (false: nothing
    /// changes); then the GPU mark is lifted (the page becomes readable, still write-protected,
    /// so no guest store can land), `snapshot()` reads what it needs, and the page is marked CPU
    /// modified (writable). Returns false if the page is no longer GPU-modified or not eligible.
    bool UnlockGpuPageForCpu(VAddr page_addr, auto&& eligible, auto&& snapshot) {
        bool unlocked = false;
        IteratePages<false>(page_addr, TRACKER_BYTES_PER_PAGE,
                            [&](RegionManager* manager, u64 offset, size_t size) {
                                ScopedRegionLock lk{manager, RegionLockSite::UnlockGpuPage};
                                if (!manager->template IsRegionModified<Type::GPU>(offset, size) ||
                                    !eligible()) {
                                    return;
                                }
                                const VAddr addr = manager->GetCpuAddr() + offset;
                                manager->template ChangeRegionState<Type::GPU, false>(addr, size);
                                snapshot();
                                manager->template ChangeRegionState<Type::CPU, true>(addr, size);
                                unlocked = true;
                            });
        return unlocked;
    }

    /// Unified memory 3a: hands every page of [addr, addr + size) to the CPU with one region lock
    /// per 4 MiB manager (instead of one per 4 KiB page). Under the lock: `eligible(a, n)` decides
    /// (false: that piece is left alone), the GPU marks are lifted, `on_locked(a, n)` drops the GPU
    /// bookkeeping, and the pages are marked CPU-modified (writable). Returns the bytes handed over.
    u64 HandRangeToCpu(VAddr addr, u64 size, auto&& eligible, auto&& on_locked) {
        u64 handed = 0;
        using clock = std::chrono::steady_clock;
        const auto ns = [](clock::time_point a, clock::time_point b) {
            return (u64)std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
        };
        IteratePages<false>(addr, size, [&](RegionManager* manager, u64 offset, size_t n) {
            const auto t0 = clock::now();
            ScopedRegionLock lk{manager, RegionLockSite::UnlockGpuPage};
            const auto t1 = clock::now();
            const VAddr a = manager->GetCpuAddr() + offset;
            if (!eligible(a, n)) {
                g_hand_ns[0].fetch_add(ns(t0, t1), std::memory_order_relaxed);
                return;
            }
            if (manager->template IsRegionModified<Type::GPU>(offset, n)) {
                manager->template ChangeRegionState<Type::GPU, false>(a, n);
            }
            const auto t2 = clock::now();
            on_locked(a, n);
            const auto t3 = clock::now();
            manager->template ChangeRegionState<Type::CPU, true>(a, n);
            const auto t4 = clock::now();
            // 3a-fix diagnostics: lock wait, GPU state (read protection), bookkeeping, CPU state
            // (write protection), and the longest single hold.
            g_hand_ns[0].fetch_add(ns(t0, t1), std::memory_order_relaxed);
            g_hand_ns[1].fetch_add(ns(t1, t2), std::memory_order_relaxed);
            g_hand_ns[2].fetch_add(ns(t2, t3), std::memory_order_relaxed);
            g_hand_ns[3].fetch_add(ns(t3, t4), std::memory_order_relaxed);
            const u64 wait = ns(t0, t1), hold = ns(t1, t4);
            u64 prev = g_hand_max[0].load(std::memory_order_relaxed);
            while (wait > prev && !g_hand_max[0].compare_exchange_weak(prev, wait)) {
            }
            prev = g_hand_max[1].load(std::memory_order_relaxed);
            while (hold > prev && !g_hand_max[1].compare_exchange_weak(prev, hold)) {
            }
            handed += n;
        });
        return handed;
    }
    /// HandRangeToCpu phase totals (ns): lock wait, GPU state, bookkeeping, CPU state; and the
    /// longest lock wait and hold. Read and reset by the discard stats line.
    static inline std::atomic<u64> g_hand_ns[4]{};
    static inline std::atomic<u64> g_hand_max[2]{};

    /// Unmark region as modified from the host GPU
    void UnmarkRegionAsGpuModified(VAddr dirty_cpu_addr, u64 query_size) noexcept {
        IteratePages<false, false>(dirty_cpu_addr, query_size,
                            [](RegionManager* manager, u64 offset, size_t size) {
                                ScopedRegionLock lk{manager, RegionLockSite::UnmarkGpuModified};
                                manager->template ChangeRegionState<Type::GPU, false>(
                                    manager->GetCpuAddr() + offset, size);
                            });
    }

    /// Removes all protection from a page and ensures GPU data has been flushed if requested
    void InvalidateRegion(VAddr cpu_addr, u64 size, auto&& on_flush) noexcept {
        IteratePages<false>(
            cpu_addr, size, [&on_flush](RegionManager* manager, u64 offset, size_t size) {
                const bool should_flush = [&] {
                    // Perform both the GPU modification check and CPU state change with the lock
                    // in case we are racing with GPU thread trying to mark the page as GPU
                    // modified. If we need to flush the flush function is going to perform CPU
                    // state change.
                    ScopedRegionLock lk{manager, RegionLockSite::InvalidateRegion};
                    if (EmulatorSettings.GetReadbacksMode() != GpuReadbacksMode::Disabled &&
                        manager->template IsRegionModified<Type::GPU>(offset, size)) {
                        return true;
                    }
                    manager->template ChangeRegionState<Type::CPU, true>(
                        manager->GetCpuAddr() + offset, size);
                    return false;
                }();
                if (should_flush) {
                    on_flush();
                }
            });
    }

    /// Call 'func' for each CPU modified range and unmark those pages as CPU modified
    void ForEachUploadRange(VAddr query_cpu_range, u64 query_size, bool is_written, auto&& func,
                            auto&& on_upload) {
        // orbisport: read-only bindings walk the managers with the summary bits (see cpu_summary).
        if (!is_written && UploadSummaryEnabled() &&
            !OrbisToggle::Disabled(OrbisToggle::LockFreeUploadCheck)) {
            static const bool multi_skip = [] {
                const char* env = std::getenv("ORBIS_UPLOAD_SKIP_WORDS");
                return !(env && env[0] == '0');
            }();
            std::size_t remaining_size{query_size};
            std::size_t page_index{query_cpu_range >> TRACKER_HIGHER_PAGE_BITS};
            u64 page_offset{query_cpu_range & TRACKER_HIGHER_PAGE_MASK};
            while (remaining_size > 0) {
                if (multi_skip && page_offset == 0) {
                    const u32 bit_pos = page_index & 63;
                    const u32 pages_to_boundary = 64 - bit_pos;
                    const u64 span_bytes = u64(pages_to_boundary) * TRACKER_HIGHER_PAGE_SIZE;
                    if (remaining_size >= span_bytes) {
                        const u64 word_idx = page_index / 64;
                        const u64 mask = bit_pos ? (~0ull << bit_pos) : ~0ull;
                        if ((cpu_summary[word_idx].load(std::memory_order_acquire) & mask) == 0 &&
                            (manager_allocated[word_idx].load(std::memory_order_acquire) & mask) == mask) {
                            page_index += pages_to_boundary;
                            remaining_size -= span_bytes;
                            continue;
                        }
                    }
                }
                const std::size_t amount{
                    std::min<std::size_t>(TRACKER_HIGHER_PAGE_SIZE - page_offset, remaining_size)};
                RegionManager* manager = top_tier[page_index];
                // Unified memory 2d: a manager with CPU-modified pages elsewhere is not locked when
                // none of them is in this binding's range (read without the lock, as the
                // non-summary path below does: a guest write sets its bit before the store). The
                // summary bit stays set for the bindings that do cover those pages. Measured
                // before (Spider-Man): ~55% of the guest write faults' region-lock waits were
                // behind this scan, ~3 s per 5 s summed over the job threads.
                if (manager && TestSummary(page_index) && SummaryPrecheckEnabled() &&
                    !manager->template IsRegionModified<Type::CPU>(page_offset, amount)) {
                    summary_prechecks_skipped.fetch_add(1, std::memory_order_relaxed);
                    page_index++;
                    page_offset = 0;
                    remaining_size -= amount;
                    continue;
                }
                if (!manager || TestSummary(page_index)) {
                    if (!manager) {
                        CreateRegion(page_index); // starts all-dirty
                        manager = top_tier[page_index];
                    }
                    ClearSummary(page_index);
                    manager->Lock(RegionLockSite::UploadSummary);
                    manager->template ForEachModifiedRange<Type::CPU, true>(
                        manager->GetCpuAddr() + page_offset, amount, func);
                    // the binding may cover part of the manager: keep the bit if anything is left
                    if (manager->template IsRegionModified<Type::CPU>(0, TRACKER_HIGHER_PAGE_SIZE)) {
                        SetSummary(page_index);
                    }
                    manager->Unlock();
                }
                page_index++;
                page_offset = 0;
                remaining_size -= amount;
            }
            on_upload();
            return;
        }
        IteratePages<true>(query_cpu_range, query_size,
                           [&func, is_written](RegionManager* manager, u64 offset, size_t size) {
                               // spartanport: read-only bindings skip the region lock when no page
                               // in range is CPU-modified. A guest write sets its bit in the
                               // fault handler before the store, and the draw that uses the
                               // data reaches this thread through the submission queue lock.
                               if (!is_written &&
                                   !OrbisToggle::Disabled(OrbisToggle::LockFreeUploadCheck) &&
                                   !manager->template IsRegionModified<Type::CPU>(offset, size)) {
                                   return;
                               }
                               manager->Lock(RegionLockSite::UploadIterate);
                               manager->template ForEachModifiedRange<Type::CPU, true>(
                                   manager->GetCpuAddr() + offset, size, func);
                               if (!is_written) {
                                   manager->Unlock();
                               }
                           });
        on_upload();
        if (!is_written) {
            return;
        }
        IteratePages<false, false>(query_cpu_range, query_size,
                            [&func, is_written](RegionManager* manager, u64 offset, size_t size) {
                                manager->template ChangeRegionState<Type::GPU, true>(
                                    manager->GetCpuAddr() + offset, size);
                                manager->Unlock();
                            });
    }

    /// Call 'func' for each GPU modified range and unmark those pages as GPU modified
    template <bool clear>
    void ForEachDownloadRange(VAddr query_cpu_range, u64 query_size, auto&& func) {
        IteratePages<false, false>(query_cpu_range, query_size,
                            [&func](RegionManager* manager, u64 offset, size_t size) {
                                ScopedRegionLock lk{manager, RegionLockSite::DownloadRange};
                                manager->template ForEachModifiedRange<Type::GPU, clear>(
                                    manager->GetCpuAddr() + offset, size, func);
                            });
    }

private:
    /**
     * @brief IteratePages Iterates L2 word manager page table.
     * @param cpu_address Start byte cpu address
     * @param size Size in bytes of the region of iterate.
     * @param func Callback for each word manager.
     * @return
     */
    /// `mark_cpu`: the call may set CPU-modified pages, so the manager's summary bit is set after
    /// it (see cpu_summary). Read-only queries and GPU-state changes pass false.
    template <bool create_region_on_fail, bool mark_cpu = true, typename Func>
    bool IteratePages(VAddr cpu_address, size_t size, Func&& func) {
        RENDERER_TRACE;
        using FuncReturn = typename std::invoke_result<Func, RegionManager*, u64, size_t>::type;
        static constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
        std::size_t remaining_size{size};
        std::size_t page_index{cpu_address >> TRACKER_HIGHER_PAGE_BITS};
        u64 page_offset{cpu_address & TRACKER_HIGHER_PAGE_MASK};
        while (remaining_size > 0) {
            const std::size_t copy_amount{
                std::min<std::size_t>(TRACKER_HIGHER_PAGE_SIZE - page_offset, remaining_size)};
            auto* manager{top_tier[page_index]};
            if (manager) {
                if constexpr (BOOL_BREAK) {
                    const bool stop = func(manager, page_offset, copy_amount);
                    if constexpr (mark_cpu) {
                        SetSummary(page_index);
                    }
                    if (stop) {
                        return true;
                    }
                } else {
                    func(manager, page_offset, copy_amount);
                    if constexpr (mark_cpu) {
                        SetSummary(page_index);
                    }
                }
            } else if constexpr (create_region_on_fail) {
                CreateRegion(page_index);
                manager = top_tier[page_index];
                SetSummary(page_index); // a new manager starts with every page CPU-modified
                if constexpr (BOOL_BREAK) {
                    if (func(manager, page_offset, copy_amount)) {
                        return true;
                    }
                } else {
                    func(manager, page_offset, copy_amount);
                }
            }
            page_index++;
            page_offset = 0;
            remaining_size -= copy_amount;
        }
        return false;
    }

    void CreateRegion(std::size_t page_index) {
        const VAddr base_cpu_addr = page_index << TRACKER_HIGHER_PAGE_BITS;
        if (free_managers.empty()) {
            manager_pool.emplace_back();
            auto& last_pool = manager_pool.back();
            for (size_t i = 0; i < MANAGER_POOL_SIZE; i++) {
                std::construct_at(&last_pool[i], tracker, 0);
                free_managers.push_back(&last_pool[i]);
            }
        }
        // Each manager tracks a 4_MB virtual address space.
        auto* new_manager = free_managers.back();
        new_manager->SetCpuAddress(base_cpu_addr);
        free_managers.pop_back();
        std::scoped_lock lock{pinned_mutex}; // pins and publication in one order (SetPinned)
        for (const auto& [lo, hi] : pinned_ranges) {
            const VAddr a = std::max(lo, base_cpu_addr);
            const VAddr b = std::min(hi, base_cpu_addr + TRACKER_HIGHER_PAGE_SIZE);
            if (a < b) {
                new_manager->SetPinned(a, b - a, true);
            }
        }
        top_tier[page_index] = new_manager;
        manager_allocated[page_index / 64].fetch_or(1ull << (page_index % 64), std::memory_order_release);
    }

    PageManager* tracker;
    /// orbisport (CPU write signals): the pinned ranges, applied to regions created later.
    std::mutex pinned_mutex;
    std::vector<std::pair<VAddr, VAddr>> pinned_ranges;
    std::deque<std::array<RegionManager, MANAGER_POOL_SIZE>> manager_pool;
    std::vector<RegionManager*> free_managers;
    std::array<RegionManager*, NUM_HIGH_PAGES> top_tier{};

    // orbisport (2026-10-27): one bit per 4 MiB manager, "may have CPU-modified pages". Set after
    // every operation that can mark pages CPU-modified (IteratePages with mark_cpu, and when a
    // manager is created: it starts all-dirty); cleared only by the read-only upload scan, before
    // it processes the manager under its lock, and set again if any CPU-modified page remains.
    // The upload scan of a read-only binding then skips a clean manager with one bit test instead
    // of scanning its page bitmap: inFamous binds a 2.4 GiB geometry pool (~617 managers) in
    // thousands of draws per frame, ~13% of the GPU thread in ForEachUploadRange's page walk.
    std::unique_ptr<std::atomic<u64>[]> cpu_summary{new std::atomic<u64>[NUM_HIGH_PAGES / 64]()};
    std::unique_ptr<std::atomic<u64>[]> manager_allocated{new std::atomic<u64>[NUM_HIGH_PAGES / 64]()};
    void SetSummary(std::size_t page_index) {
        auto& word = cpu_summary[page_index / 64];
        const u64 bit = 1ull << (page_index % 64);
        if (!(word.load(std::memory_order_relaxed) & bit)) {
            word.fetch_or(bit, std::memory_order_release);
        }
    }
    void ClearSummary(std::size_t page_index) {
        cpu_summary[page_index / 64].fetch_and(~(1ull << (page_index % 64)), std::memory_order_acq_rel);
    }
    bool TestSummary(std::size_t page_index) const {
        return (cpu_summary[page_index / 64].load(std::memory_order_acquire) >> (page_index % 64)) & 1;
    }
    /// Unified memory 2d: ORBIS_UMM_SUMMARY_PRECHECK=0 locks every summary-flagged manager again.
    static bool SummaryPrecheckEnabled() {
        static const bool enabled = [] {
            const char* env = std::getenv("ORBIS_UMM_SUMMARY_PRECHECK");
            const bool on = !(env && env[0] == '0');
            std::printf("GPU: unified memory lock-free range check before upload-summary locks %s "
                        "(ORBIS_UMM_SUMMARY_PRECHECK)\n",
                        on ? "on" : "off");
            std::fflush(stdout);
            return on;
        }();
        return enabled;
    }
    static bool UploadSummaryEnabled() {
        static const bool enabled = [] {
            const char* env = std::getenv("ORBIS_UPLOAD_SUMMARY");
            return !(env && env[0] == '0');
        }();
        return enabled;
    }
};

} // namespace VideoCore
