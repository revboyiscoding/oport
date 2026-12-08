// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#undef MemoryBarrier
#endif

#include "orbis_toggles.h"
#include "common/div_ceil.h"
#include "common/logging/log.h"
#include "common/rdtsc.h"
#include "core/emulator_settings.h"

#ifdef __unix__
#include "common/adaptive_mutex.h"
#else
#include "common/spin_lock.h"
#endif
#include "common/debug.h"
#include "common/types.h"
#include "video_core/buffer_cache/gpu_write_ticks.h"
#include "video_core/buffer_cache/region_definitions.h"
#include "video_core/page_manager.h"

namespace VideoCore {

#ifdef PTHREAD_ADAPTIVE_MUTEX_INITIALIZER_NP
using LockType = Common::AdaptiveMutex;
#else
using LockType = Common::SpinLock;
#endif

enum class RegionLockMode {
    Spin,
    Srw,
};

/// True if `env` equals `word` ignoring case and surrounding blanks (cmd's
/// `set X=srw && ...` stores "srw ").
inline bool RegionLockEnvIs(const char* env, const char* word) {
    while (*env == ' ' || *env == '\t') {
        ++env;
    }
    for (; *word; ++env, ++word) {
        const char a = (*env >= 'A' && *env <= 'Z') ? char(*env - 'A' + 'a') : *env;
        if (a != *word) {
            return false;
        }
    }
    for (; *env; ++env) {
        if (*env != ' ' && *env != '\t' && *env != '\r' && *env != '\n') {
            return false;
        }
    }
    return true;
}

/// orbisport: SRW by default. A spinning waiter (the GPU command thread runs above normal
/// priority) kept preempted holders off a core for ~2 scheduler ticks: inFamous city
/// 2026-10-30, GPU wait 483-832 -> 8-14 ms per 5 s, 8.9 -> 6.6 us/draw. `spin` is the A/B.
inline RegionLockMode GetRegionLockMode() {
    static const RegionLockMode mode = [] {
        const char* env = std::getenv("ORBIS_REGION_LOCK");
        RegionLockMode m = RegionLockMode::Srw;
        if (env && *env) {
            if (RegionLockEnvIs(env, "spin")) {
                m = RegionLockMode::Spin;
            } else if (!RegionLockEnvIs(env, "srw")) {
                std::printf("GPU: ORBIS_REGION_LOCK=%s unknown, using srw\n", env);
            }
        }
        std::printf("GPU: memory tracker region lock %s (ORBIS_REGION_LOCK)\n",
                    m == RegionLockMode::Srw ? "srw" : "spin");
        std::fflush(stdout);
        return m;
    }();
    return mode;
}

/// Holder on-CPU share of holds over 1 ms (QueryThreadCycleTime, a syscall per acquire):
/// diagnostic only, ORBIS_REGION_LOCK_CPU=1.
inline bool RegionLockCpuSampling() {
    static const bool on = [] {
        const char* env = std::getenv("ORBIS_REGION_LOCK_CPU");
        return env && RegionLockEnvIs(env, "1");
    }();
    return on;
}

enum class RegionLockSite : u8 {
    None = 0,
    MarkCpuModified,
    ExtendWriteFault,
    UnlockGpuPage,
    UnmarkGpuModified,
    InvalidateRegion,
    UploadSummary,
    UploadIterate,
    DownloadRange,
    PinRange,
    RemarkPinned,
    Count
};

inline const char* RegionLockSiteName(RegionLockSite site) {
    switch (site) {
    case RegionLockSite::MarkCpuModified: return "MarkCpuModified";
    case RegionLockSite::ExtendWriteFault: return "ExtendWriteFault";
    case RegionLockSite::PinRange: return "PinRange";
    case RegionLockSite::RemarkPinned: return "RemarkPinned";
    case RegionLockSite::UnlockGpuPage: return "UnlockGpuPage";
    case RegionLockSite::UnmarkGpuModified: return "UnmarkGpuModified";
    case RegionLockSite::InvalidateRegion: return "InvalidateRegion";
    case RegionLockSite::UploadSummary: return "UploadSummary";
    case RegionLockSite::UploadIterate: return "UploadIterate";
    case RegionLockSite::DownloadRange: return "DownloadRange";
    default: return "Unknown";
    }
}

extern "C" uint64_t runtime_tsc_frequency(void);

inline u64 GetTscFrequency() {
    static const u64 freq = [] {
        const u64 f = runtime_tsc_frequency();
        return f ? f : Common::EstimateRDTSCFrequency();
    }();
    return freq;
}

inline u64 GetTscPerUs() {
    static const u64 tsc_per_us = std::max<u64>(1, GetTscFrequency() / 1'000'000ULL);
    return tsc_per_us;
}

inline std::string ResolveThreadName(u32 tid) {
    if (tid == 0) {
        return "none";
    }
#ifdef _WIN32
    typedef HRESULT(WINAPI * PFN_GetThreadDescription)(HANDLE, PWSTR*);
    static PFN_GetThreadDescription s_get_desc = [] {
        HMODULE hKernel = GetModuleHandleA("kernel32.dll");
        return hKernel ? reinterpret_cast<PFN_GetThreadDescription>(
                             GetProcAddress(hKernel, "GetThreadDescription"))
                       : nullptr;
    }();

    if (s_get_desc) {
        HANDLE hThread = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, tid);
        if (hThread) {
            PWSTR wide = nullptr;
            if (SUCCEEDED(s_get_desc(hThread, &wide)) && wide) {
                char name[128] = "";
                WideCharToMultiByte(CP_UTF8, 0, wide, -1, name, sizeof(name), nullptr, nullptr);
                LocalFree(wide);
                CloseHandle(hThread);
                if (name[0] != '\0') {
                    return std::string(name);
                }
            } else {
                CloseHandle(hThread);
            }
        }
    }
#endif
    return std::to_string(tid);
}

inline std::string GetThreadName(u32 tid) {
    static std::mutex s_mutex;
    static std::unordered_map<u32, std::string> s_cache;
    std::scoped_lock lk{s_mutex};
    auto it = s_cache.find(tid);
    if (it != s_cache.end()) {
        return it->second;
    }
    std::string name = ResolveThreadName(tid);
    if (name != std::to_string(tid)) {
        s_cache[tid] = name;
    }
    return name;
}

struct HoldStats {
    std::atomic<u64> count{0};
    std::atomic<u64> total_us{0};
    std::atomic<u64> max_us{0};
    std::atomic<u64> cpu_cycles_1ms{0};
    std::atomic<u64> wall_cycles_1ms{0};
};

inline std::array<HoldStats, static_cast<size_t>(RegionLockSite::Count)> g_hold_stats;

inline void RecordHoldTime(RegionLockSite site, u64 hold_tsc, u64 cpu_cycles) {
    const u64 tsc_per_us = GetTscPerUs();
    if (hold_tsc <= 50 * tsc_per_us) {
        return;
    }
    const u64 hold_us = hold_tsc / tsc_per_us;
    const size_t idx = static_cast<size_t>(site);
    if (idx >= g_hold_stats.size()) {
        return;
    }
    g_hold_stats[idx].count.fetch_add(1, std::memory_order_relaxed);
    g_hold_stats[idx].total_us.fetch_add(hold_us, std::memory_order_relaxed);

    u64 prev_max = g_hold_stats[idx].max_us.load(std::memory_order_relaxed);
    while (hold_us > prev_max &&
           !g_hold_stats[idx].max_us.compare_exchange_weak(
               prev_max, hold_us, std::memory_order_relaxed, std::memory_order_relaxed)) {
    }

    if (hold_tsc > 1000 * tsc_per_us) {
        g_hold_stats[idx].cpu_cycles_1ms.fetch_add(cpu_cycles, std::memory_order_relaxed);
        g_hold_stats[idx].wall_cycles_1ms.fetch_add(hold_tsc, std::memory_order_relaxed);
    }
}

/// Unified memory, phase 2d (diagnostics): how long non-GPU threads (guest write faults) wait for a
/// region lock, by the site holding it when the wait began, and whether the GPU thread held it.
struct GuestWaitStats {
    std::atomic<u64> total_tsc{0}, count{0}, max_tsc{0}, by_gpu_tsc{0};
};
inline std::array<GuestWaitStats, static_cast<size_t>(RegionLockSite::Count) + 1> g_guest_waits;
/// Unified memory 2d: upload-summary manager locks skipped by the lock-free range check.
inline std::atomic<u64> summary_prechecks_skipped{0};

inline void RecordGuestWait(RegionLockSite site, bool holder_gpu, u64 wait_tsc) {
    size_t idx = static_cast<size_t>(site);
    if (idx > static_cast<size_t>(RegionLockSite::Count)) {
        idx = static_cast<size_t>(RegionLockSite::Count);
    }
    auto& s = g_guest_waits[idx];
    s.total_tsc.fetch_add(wait_tsc, std::memory_order_relaxed);
    s.count.fetch_add(1, std::memory_order_relaxed);
    if (holder_gpu) {
        s.by_gpu_tsc.fetch_add(wait_tsc, std::memory_order_relaxed);
    }
    u64 prev = s.max_tsc.load(std::memory_order_relaxed);
    while (wait_tsc > prev &&
           !s.max_tsc.compare_exchange_weak(prev, wait_tsc, std::memory_order_relaxed)) {
    }
}

struct GpuWaitRecord {
    RegionLockSite site{RegionLockSite::None};
    u32 tid{0};
    u64 wait_tsc{0};
    u64 count{0};
};

static constexpr size_t MAX_GPU_WAIT_ENTRIES = 64;
inline std::array<GpuWaitRecord, MAX_GPU_WAIT_ENTRIES> s_gpu_wait_entries{};
inline size_t s_gpu_wait_entry_count{0};
inline Common::SpinLock s_gpu_wait_lock;

inline std::atomic<u64> s_gpu_wait_total_tsc{0};
inline std::atomic<u64> s_gpu_wait_total_count{0};

inline void RecordGpuWait(RegionLockSite site, u32 tid, u64 wait_tsc) {
    s_gpu_wait_total_tsc.fetch_add(wait_tsc, std::memory_order_relaxed);
    s_gpu_wait_total_count.fetch_add(1, std::memory_order_relaxed);

    std::scoped_lock lk{s_gpu_wait_lock};
    for (size_t i = 0; i < s_gpu_wait_entry_count; ++i) {
        if (s_gpu_wait_entries[i].site == site && s_gpu_wait_entries[i].tid == tid) {
            s_gpu_wait_entries[i].wait_tsc += wait_tsc;
            s_gpu_wait_entries[i].count += 1;
            return;
        }
    }
    if (s_gpu_wait_entry_count < MAX_GPU_WAIT_ENTRIES) {
        s_gpu_wait_entries[s_gpu_wait_entry_count++] = GpuWaitRecord{site, tid, wait_tsc, 1};
    }
}

inline void PrintTrackerLockStats() {
    const u64 total_wait_tsc = s_gpu_wait_total_tsc.exchange(0, std::memory_order_relaxed);
    const u64 total_waits = s_gpu_wait_total_count.exchange(0, std::memory_order_relaxed);

    std::vector<GpuWaitRecord> wait_entries;
    {
        std::scoped_lock lk{s_gpu_wait_lock};
        wait_entries.assign(s_gpu_wait_entries.begin(),
                            s_gpu_wait_entries.begin() + s_gpu_wait_entry_count);
        s_gpu_wait_entry_count = 0;
    }

    std::sort(wait_entries.begin(), wait_entries.end(),
              [](const GpuWaitRecord& a, const GpuWaitRecord& b) {
                  return a.wait_tsc > b.wait_tsc;
              });

    const u64 tsc_freq = GetTscFrequency();
    const double total_wait_ms =
        tsc_freq ? (double(total_wait_tsc) * 1000.0 / double(tsc_freq)) : 0.0;

    std::string by_holder;
    if (wait_entries.empty()) {
        by_holder = "none";
    } else {
        const size_t limit = std::min<size_t>(wait_entries.size(), 5);
        for (size_t i = 0; i < limit; ++i) {
            if (i > 0) {
                by_holder += ", ";
            }
            const double wait_ms =
                tsc_freq ? (double(wait_entries[i].wait_tsc) * 1000.0 / double(tsc_freq)) : 0.0;
            const char* site_name = RegionLockSiteName(wait_entries[i].site);
            std::string thread_name = GetThreadName(wait_entries[i].tid);
            char buf[128];
            std::snprintf(buf, sizeof(buf), "%s %s %.1f ms (%llu)", site_name, thread_name.c_str(),
                          wait_ms, static_cast<unsigned long long>(wait_entries[i].count));
            by_holder += buf;
        }
    }

    struct SiteHoldReport {
        RegionLockSite site;
        u64 count;
        u64 total_us;
        u64 max_us;
        u64 cpu_cycles_1ms;
        u64 wall_cycles_1ms;
    };
    std::vector<SiteHoldReport> hold_reports;
    for (size_t i = 0; i < static_cast<size_t>(RegionLockSite::Count); ++i) {
        const u64 count = g_hold_stats[i].count.exchange(0, std::memory_order_relaxed);
        const u64 total_us = g_hold_stats[i].total_us.exchange(0, std::memory_order_relaxed);
        const u64 max_us = g_hold_stats[i].max_us.exchange(0, std::memory_order_relaxed);
        const u64 cpu_cycles = g_hold_stats[i].cpu_cycles_1ms.exchange(0, std::memory_order_relaxed);
        const u64 wall_cycles = g_hold_stats[i].wall_cycles_1ms.exchange(0, std::memory_order_relaxed);
        if (count > 0) {
            hold_reports.push_back({static_cast<RegionLockSite>(i), count, total_us, max_us,
                                    cpu_cycles, wall_cycles});
        }
    }

    std::sort(hold_reports.begin(), hold_reports.end(),
              [](const SiteHoldReport& a, const SiteHoldReport& b) {
                  if (a.max_us != b.max_us) return a.max_us > b.max_us;
                  return a.count > b.count;
              });

    std::string long_holds;
    if (hold_reports.empty()) {
        long_holds = "none";
    } else {
        const size_t limit = std::min<size_t>(hold_reports.size(), 5);
        for (size_t i = 0; i < limit; ++i) {
            if (i > 0) {
                long_holds += ", ";
            }
            const char* site_name = RegionLockSiteName(hold_reports[i].site);
            char buf[128];
            unsigned long long n_pct = 0;
            if (hold_reports[i].wall_cycles_1ms > 0) {
                n_pct = std::min<unsigned long long>(
                    100, static_cast<unsigned long long>(
                             std::round(double(hold_reports[i].cpu_cycles_1ms) * 100.0 /
                                        double(hold_reports[i].wall_cycles_1ms))));
            }
            if (RegionLockCpuSampling()) {
                std::snprintf(buf, sizeof(buf), "%s %llu, max %llu us, on CPU %llu%%", site_name,
                              static_cast<unsigned long long>(hold_reports[i].count),
                              static_cast<unsigned long long>(hold_reports[i].max_us), n_pct);
            } else {
                std::snprintf(buf, sizeof(buf), "%s %llu, max %llu us", site_name,
                              static_cast<unsigned long long>(hold_reports[i].count),
                              static_cast<unsigned long long>(hold_reports[i].max_us));
            }
            long_holds += buf;
        }
    }

    std::printf("Tracker lock (5 s): GPU thread waited %.1f ms in %llu waits; by holder site: %s; "
                "long holds >50us: %s\n",
                total_wait_ms, static_cast<unsigned long long>(total_waits), by_holder.c_str(),
                long_holds.c_str());

    // Unified memory 2d: guest-thread waits by holder site, and total long-hold time per site.
    {
        const double ms_per_tsc = tsc_freq ? 1000.0 / double(tsc_freq) : 0.0;
        double all_ms = 0.0;
        u64 all_n = 0;
        std::string waits;
        for (size_t i = 0; i < g_guest_waits.size(); ++i) {
            auto& s = g_guest_waits[i];
            const u64 t = s.total_tsc.exchange(0, std::memory_order_relaxed);
            const u64 n = s.count.exchange(0, std::memory_order_relaxed);
            const u64 mx = s.max_tsc.exchange(0, std::memory_order_relaxed);
            const u64 g = s.by_gpu_tsc.exchange(0, std::memory_order_relaxed);
            if (!n) {
                continue;
            }
            all_ms += t * ms_per_tsc;
            all_n += n;
            char buf[160];
            std::snprintf(buf, sizeof(buf), "%s%s %.1f ms (%llu, max %.2f, GPU thread held %.0f%%)",
                          waits.empty() ? "" : ", ",
                          i < static_cast<size_t>(RegionLockSite::Count)
                              ? RegionLockSiteName(static_cast<RegionLockSite>(i))
                              : "unknown",
                          t * ms_per_tsc, static_cast<unsigned long long>(n), mx * ms_per_tsc,
                          t ? 100.0 * double(g) / double(t) : 0.0);
            waits += buf;
        }
        std::string holds;
        for (const auto& r : hold_reports) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "%s%s %.1f ms", holds.empty() ? "" : ", ",
                          RegionLockSiteName(r.site), r.total_us / 1000.0);
            holds += buf;
        }
        std::printf("Tracker lock guest waits (5 s): %.1f ms in %llu waits; by holder site: %s; "
                    "long-hold time by site: %s; upload-summary locks skipped by range check: "
                    "%llu\n",
                    all_ms, static_cast<unsigned long long>(all_n),
                    waits.empty() ? "none" : waits.c_str(), holds.empty() ? "none" : holds.c_str(),
                    static_cast<unsigned long long>(
                        summary_prechecks_skipped.exchange(0, std::memory_order_relaxed)));
    }
    std::fflush(stdout);
}

inline void CheckAndPrintStats(u64 now_tsc) {
    const u64 tsc_freq = GetTscFrequency();
    const u64 interval_tsc = 5 * tsc_freq;
    static std::atomic<u64> s_last_print_tsc{0};

    u64 last = s_last_print_tsc.load(std::memory_order_relaxed);
    if (last == 0) {
        if (s_last_print_tsc.compare_exchange_strong(last, now_tsc, std::memory_order_relaxed)) {
            return;
        }
    }
    if (now_tsc > last && (now_tsc - last) >= interval_tsc) {
        if (s_last_print_tsc.compare_exchange_strong(last, now_tsc, std::memory_order_relaxed)) {
            PrintTrackerLockStats();
        }
    }
}
/// (ORBIS_DRAWREC_PROFILE): cycles this thread waited for region locks and how many of its
/// acquisitions had to wait (non-GPU-command threads; read and reset by the profiler).
inline thread_local u64 tl_region_lock_wait_cyc = 0;
inline thread_local u64 tl_region_lock_waits = 0;
/**
 * Allows tracking CPU and GPU modification of pages in a contigious 16MB virtual address region.
 * Information is stored in bitsets for spacial locality and fast update of single pages.
 */
/// Delta binding: bumped whenever any page is marked CPU-modified, anywhere
/// (faults, write-fault windows, pins, re-marks, hot pages, new regions). Unchanged since a range
/// was synchronized means nothing new to upload there (BufferCache::ObtainBuffer's full skip).
inline std::atomic<u64> g_cpu_mark_gen{0};
/// Bumped whenever pages stop being GPU-modified (readbacks, downloads, invalidations).
/// A cached written binding is only reused while this is unchanged.
inline std::atomic<u64> g_gpu_unmark_gen{0};

class RegionManager {
public:
    explicit RegionManager(PageManager* tracker_, VAddr cpu_addr_)
        : tracker{tracker_}, cpu_addr{cpu_addr_} {
        GetRegionLockMode();
        cpu.Fill();
        g_cpu_mark_gen.fetch_add(1, std::memory_order_release);
        gpu.Clear();
        writeable.Fill();
        readable.Fill();
    }
    explicit RegionManager() = default;

    void SetCpuAddress(VAddr new_cpu_addr) {
        cpu_addr = new_cpu_addr;
        precise_reads = PreciseReadRegion(new_cpu_addr);
        g_cpu_mark_gen.fetch_add(1, std::memory_order_release);
    }

    /// orbisport (2026-11-10): precise readbacks for chosen address ranges only.
    /// ORBIS_PRECISE_RANGES=<lo>-<hi>[,<lo>-<hi>...] (hex): in relaxed mode (ORBIS_READBACKS=1)
    /// the 4 MiB regions overlapping a range behave as in precise mode: pages the GPU writes are
    /// read-protected too, so a guest read faults and gets the GPU's data. Precise mode differs
    /// from relaxed only there (ChangeRegionState), so a region is either fully one or the other.
    /// TLOU: characters standing in mid-air in relaxed mode, not in precise mode (2026-11-10); the
    /// game reads its GPU ray cast results (MeshRayCaster, eboot+0xf75b40 / 0xf75c8d / 0xf76624)
    /// at 0x117b99xxxx without any synchronisation in relaxed mode.
    static bool PreciseReadRegion(VAddr base) {
        struct Range {
            u64 lo, hi;
        };
        static const std::vector<Range> ranges = [] {
            std::vector<Range> out;
            const char* env = std::getenv("ORBIS_PRECISE_RANGES");
            if (!env || !env[0] || env[0] == '0' && env[1] == 0) {
                return out;
            }
            const char* p = env;
            while (*p) {
                char* end = nullptr;
                const u64 lo = std::strtoull(p, &end, 16);
                if (end == p || *end != '-') {
                    break;
                }
                p = end + 1;
                const u64 hi = std::strtoull(p, &end, 16);
                if (end == p || hi <= lo) {
                    break;
                }
                out.push_back({lo, hi});
                std::printf("GPU: precise readbacks for 0x%llx-0x%llx (ORBIS_PRECISE_RANGES)\n",
                            (unsigned long long)lo, (unsigned long long)hi);
                p = end;
                while (*p == ',' || *p == ' ') {
                    ++p;
                }
            }
            if (out.empty()) {
                std::printf("GPU: ORBIS_PRECISE_RANGES=%s not understood (want <lo>-<hi>,... in "
                            "hex); no precise ranges\n", env);
            }
            std::fflush(stdout);
            return out;
        }();
        if (ranges.empty() || EmulatorSettings.GetReadbacksMode() != GpuReadbacksMode::Relaxed) {
            return false;
        }
        for (const Range& r : ranges) {
            if (base < r.hi && base + TRACKER_HIGHER_PAGE_SIZE > r.lo) {
                std::printf("GPU: tracker region 0x%llx (4 MiB) uses precise readbacks\n",
                            (unsigned long long)base);
                std::fflush(stdout);
                return true;
            }
        }
        return false;
    }

    VAddr GetCpuAddr() const {
        return cpu_addr;
    }

    static constexpr size_t SanitizeAddress(size_t address) {
        return static_cast<size_t>(std::max<s64>(static_cast<s64>(address), 0LL));
    }

    template <Type type>
    RegionBits& GetRegionBits() noexcept {
        if constexpr (type == Type::CPU) {
            return cpu;
        } else if constexpr (type == Type::GPU) {
            return gpu;
        }
    }

    template <Type type>
    const RegionBits& GetRegionBits() const noexcept {
        if constexpr (type == Type::CPU) {
            return cpu;
        } else if constexpr (type == Type::GPU) {
            return gpu;
        }
    }

    /**
     * Change the state of a range of pages
     *
     * @param dirty_addr    Base address to mark or unmark as modified
     * @param size          Size in bytes to mark or unmark as modified
     */
    template <Type type, bool enable>
    void ChangeRegionState(u64 dirty_addr, u64 size) noexcept(type == Type::GPU) {
        RENDERER_TRACE;
        const size_t offset = dirty_addr - cpu_addr;
        const size_t start_page = SanitizeAddress(offset) / TRACKER_BYTES_PER_PAGE;
        const size_t end_page =
            Common::DivCeil(SanitizeAddress(offset + size), TRACKER_BYTES_PER_PAGE);
        if (start_page >= NUM_PAGES_PER_REGION || end_page <= start_page) {
            return;
        }

        RegionBits& bits = GetRegionBits<type>();
        if constexpr (type == Type::CPU && enable) {
            CountWriteFaults(start_page, end_page);
        }
        if constexpr (enable) {
            bits.SetRange(start_page, end_page);
            if constexpr (type == Type::CPU) {
                g_cpu_mark_gen.fetch_add(1, std::memory_order_release);
            }
            // Only scan for hot pages when the region actually has them (ORBIS_HOT_PAGES /
            // ORBIS_HOT_WRITE_PAGES, both opt-in); otherwise num_hot is 0 and scanning 1024 pages
            // per 4 MiB region wastes cycles on large written bindings.
            if constexpr (type == Type::GPU) {
                if (num_hot != 0)
                for (size_t p = start_page; p < end_page; ++p) {
                    if (hot.Get(p)) {
                        hot.Unset(p);
                        if (num_hot > 0) --num_hot;
                    }
                }
            }
        } else {
            bits.UnsetRange(start_page, end_page);
            if constexpr (type == Type::GPU) {
                g_gpu_unmark_gen.fetch_add(1, std::memory_order_release);
                // Unified memory step 4: no unsynced GPU write left on these pages.
                GpuWriteTicks::ClearFirst(cpu_addr + start_page * TRACKER_BYTES_PER_PAGE,
                                          (end_page - start_page) * TRACKER_BYTES_PER_PAGE);
            }
        }
        if constexpr (type == Type::CPU) {
            UpdateProtection<!enable, false>();
        } else if (EmulatorSettings.GetReadbacksMode() == GpuReadbacksMode::Precise ||
                   precise_reads) {
            UpdateProtection<enable, true>();
        }
    }

    /// spartanport: after a guest write fault, also unprotects the other pages of the window that
    /// are protected for CPU writes and hold no GPU-modified data (see MarkFaultWindow).
    void ExtendWriteFault(VAddr window_addr, u64 size) {
        const size_t offset = window_addr - cpu_addr;
        const size_t start_page = SanitizeAddress(offset) / TRACKER_BYTES_PER_PAGE;
        const size_t end_page =
            Common::DivCeil(SanitizeAddress(offset + size), TRACKER_BYTES_PER_PAGE);
        if (start_page >= NUM_PAGES_PER_REGION || end_page <= start_page) {
            return;
        }
        RegionBits add(~(gpu | writeable), start_page, end_page);
        if (add.None()) {
            return;
        }
        cpu |= add;
        g_cpu_mark_gen.fetch_add(1, std::memory_order_release);
        UpdateProtection<false, false>();
    }

    /// orbisport (CPU write signals, runtime/cpu_signals.h): pins or unpins the pages of
    /// [addr, addr + size). A pinned page is never write-protected: the game's own code says when
    /// it wrote it (RemarkPinned), not a fault. Pinning marks the page CPU-modified once; a page
    /// holding GPU-modified data is never pinned (its bytes are the GPU's). Caller holds the lock.
    void SetPinned(VAddr addr, u64 size, bool pin) {
        const size_t offset = addr - cpu_addr;
        const size_t start_page = SanitizeAddress(offset) / TRACKER_BYTES_PER_PAGE;
        const size_t end_page =
            Common::DivCeil(SanitizeAddress(offset + size), TRACKER_BYTES_PER_PAGE);
        if (start_page >= NUM_PAGES_PER_REGION || end_page <= start_page) {
            return;
        }
        if (!pin) {
            pinned.UnsetRange(start_page, end_page);
            UpdateProtection<true, false>();
            return;
        }
        const RegionBits add(~gpu, start_page, end_page);
        if (add.None()) {
            return;
        }
        pinned |= add;
        cpu |= add;
        g_cpu_mark_gen.fetch_add(1, std::memory_order_release);
        UpdateProtection<false, false>();
    }

    /// orbisport (CPU write signals): the game wrote the pinned pages of [addr, addr + size): they
    /// count as CPU-modified again, so the next binding uploads them. They are writable already
    /// (no protection change); pages that hold GPU-modified data keep it. Caller holds the lock.
    void RemarkPinned(VAddr addr, u64 size) {
        if (pinned.None()) {
            return;
        }
        const size_t offset = addr - cpu_addr;
        const size_t start_page = SanitizeAddress(offset) / TRACKER_BYTES_PER_PAGE;
        const size_t end_page =
            Common::DivCeil(SanitizeAddress(offset + size), TRACKER_BYTES_PER_PAGE);
        if (start_page >= NUM_PAGES_PER_REGION || end_page <= start_page) {
            return;
        }
        cpu |= RegionBits(pinned & ~gpu, start_page, end_page);
        g_cpu_mark_gen.fetch_add(1, std::memory_order_release);
    }

    /**
     * Loop over each page in the given range, turn off those bits and notify the tracker if
     * needed. Call the given function on each turned off range.
     *
     * @param query_cpu_range Base CPU address to loop over
     * @param size            Size in bytes of the CPU range to loop over
     * @param func            Function to call for each turned off region
     */
    template <Type type, bool clear>
    void ForEachModifiedRange(VAddr query_cpu_range, s64 size, auto&& func) {
        RENDERER_TRACE;
        const size_t offset = query_cpu_range - cpu_addr;
        const size_t start_page = SanitizeAddress(offset) / TRACKER_BYTES_PER_PAGE;
        const size_t end_page =
            Common::DivCeil(SanitizeAddress(offset + size), TRACKER_BYTES_PER_PAGE);
        if (start_page >= NUM_PAGES_PER_REGION || end_page <= start_page) {
            return;
        }

        RegionBits& bits = GetRegionBits<type>();
        // spartanport: nothing modified in the range means nothing to clear or re-protect (CPU bits
        // always match `writeable` after a change); this runs for every buffer binding, so
        // it is checked before building the range mask.
        if (type == Type::CPU && !bits.AnyInRange(start_page, end_page) &&
            !OrbisToggle::Disabled(OrbisToggle::PageTrackingEarlyExit)) {
            return;
        }
        RegionBits mask(bits, start_page, end_page);

        if constexpr (clear) {
            bits.UnsetRange(start_page, end_page);
            if constexpr (type == Type::GPU) {
                g_gpu_unmark_gen.fetch_add(1, std::memory_order_release);
            }
            if constexpr (type == Type::CPU) {
                KeepHotPagesModified(start_page, end_page);
                UpdateProtection<true, false>();
            } else if (EmulatorSettings.GetReadbacksMode() != GpuReadbacksMode::Disabled) {
                UpdateProtection<false, true>();
            }
        }

        for (const auto& [start, end] : mask) {
            func(cpu_addr + start * TRACKER_BYTES_PER_PAGE, (end - start) * TRACKER_BYTES_PER_PAGE);
        }
    }

    /**
     * Returns true when a region has been modified
     *
     * @param offset Offset in bytes from the start of the buffer
     * @param size   Size in bytes of the region to query for modifications
     */
    template <Type type>
    [[nodiscard]] bool IsRegionModified(u64 offset, u64 size) noexcept {
        RENDERER_TRACE;
        const size_t start_page = SanitizeAddress(offset) / TRACKER_BYTES_PER_PAGE;
        const size_t end_page =
            Common::DivCeil(SanitizeAddress(offset + size), TRACKER_BYTES_PER_PAGE);
        if (start_page >= NUM_PAGES_PER_REGION || end_page <= start_page) {
            return false;
        }

        const RegionBits& bits = GetRegionBits<type>();
        return bits.AnyInRange(start_page, end_page);
    }

    std::atomic<RegionLockSite> owner_site{RegionLockSite::None};
    std::atomic<u32> owner_tid{0};
    std::atomic<u64> acquire_tsc{0};
    std::atomic<u64> acquire_cycles{0};

    void Lock(RegionLockSite site) noexcept {
        const u32 my_tid = static_cast<u32>(GetCurrentThreadId());
        const bool is_gpu_thread =
            (my_tid == OrbisStats::gpu_thread_id.load(std::memory_order_relaxed));
        const bool is_srw = (GetRegionLockMode() == RegionLockMode::Srw);

        if (is_srw) {
#ifdef _WIN32
            if (is_gpu_thread) {
                if (!TryAcquireSRWLockExclusive(&srw_lock)) {
                    const u64 spin_start_tsc = __rdtsc();
                    RegionLockSite observed_site = owner_site.load(std::memory_order_relaxed);
                    u32 observed_tid = owner_tid.load(std::memory_order_relaxed);
                    for (int i = 0; i < 16 && observed_site == RegionLockSite::None; ++i) {
                        Common::ThreadPause();
                        observed_site = owner_site.load(std::memory_order_relaxed);
                        observed_tid = owner_tid.load(std::memory_order_relaxed);
                    }
                    AcquireSRWLockExclusive(&srw_lock);
                    const u64 spin_end_tsc = __rdtsc();
                    const u64 wait_tsc = spin_end_tsc - spin_start_tsc;
                    RecordGpuWait(observed_site, observed_tid, wait_tsc);
                }
            } else if (!TryAcquireSRWLockExclusive(&srw_lock)) {
                const u64 wait_start = __rdtsc();
                const RegionLockSite holder_site = owner_site.load(std::memory_order_relaxed);
                const u32 holder_tid = owner_tid.load(std::memory_order_relaxed);
                AcquireSRWLockExclusive(&srw_lock);
                const u64 waited = __rdtsc() - wait_start;
                tl_region_lock_wait_cyc += waited;
                ++tl_region_lock_waits;
                RecordGuestWait(holder_site,
                                holder_tid != 0 && holder_tid == OrbisStats::gpu_thread_id.load(
                                                                     std::memory_order_relaxed),
                                waited);
            }
#else
            lock.lock();
#endif
        } else {
            if (is_gpu_thread) {
                if (!lock.try_lock()) {
                    const u64 spin_start_tsc = __rdtsc();
                    RegionLockSite observed_site = owner_site.load(std::memory_order_relaxed);
                    u32 observed_tid = owner_tid.load(std::memory_order_relaxed);
                    while (!lock.try_lock()) {
                        RegionLockSite s = owner_site.load(std::memory_order_relaxed);
                        if (s != RegionLockSite::None) {
                            observed_site = s;
                            observed_tid = owner_tid.load(std::memory_order_relaxed);
                        }
                        Common::ThreadPause();
                    }
                    const u64 spin_end_tsc = __rdtsc();
                    const u64 wait_tsc = spin_end_tsc - spin_start_tsc;
                    RecordGpuWait(observed_site, observed_tid, wait_tsc);
                }
            } else {
                lock.lock();
            }
        }

        const u64 now_tsc = __rdtsc();
        if (RegionLockCpuSampling()) {
            ULONG64 cycles = 0;
            QueryThreadCycleTime(GetCurrentThread(), &cycles);
            acquire_cycles.store(cycles, std::memory_order_relaxed);
        }
        acquire_tsc.store(now_tsc, std::memory_order_relaxed);
        owner_tid.store(my_tid, std::memory_order_relaxed);
        owner_site.store(site, std::memory_order_relaxed);
    }

    void Unlock() noexcept {
        const u64 start_tsc = acquire_tsc.load(std::memory_order_relaxed);
        const u64 end_tsc = __rdtsc();
        const RegionLockSite site = owner_site.load(std::memory_order_relaxed);
        const u64 start_cycles = acquire_cycles.load(std::memory_order_relaxed);

        if (start_tsc != 0 && end_tsc > start_tsc) {
            const u64 hold_tsc = end_tsc - start_tsc;
            u64 cpu_cycles = 0;
            if (RegionLockCpuSampling() && hold_tsc > 1000 * GetTscPerUs()) {
                ULONG64 end_cycles = 0;
                QueryThreadCycleTime(GetCurrentThread(), &end_cycles);
                if (end_cycles >= start_cycles) {
                    cpu_cycles = end_cycles - start_cycles;
                }
            }
            RecordHoldTime(site, hold_tsc, cpu_cycles);
        }

        owner_site.store(RegionLockSite::None, std::memory_order_relaxed);
        owner_tid.store(0, std::memory_order_relaxed);
        acquire_tsc.store(0, std::memory_order_relaxed);
        acquire_cycles.store(0, std::memory_order_relaxed);

        if (GetRegionLockMode() == RegionLockMode::Srw) {
#ifdef _WIN32
            ReleaseSRWLockExclusive(&srw_lock);
#else
            lock.unlock();
#endif
        } else {
            lock.unlock();
        }

        CheckAndPrintStats(end_tsc);
    }

    [[nodiscard]] bool TryLock(RegionLockSite site) noexcept {
        bool acquired = false;
        if (GetRegionLockMode() == RegionLockMode::Srw) {
#ifdef _WIN32
            acquired = TryAcquireSRWLockExclusive(&srw_lock) != 0;
#else
            acquired = lock.try_lock();
#endif
        } else {
            acquired = lock.try_lock();
        }

        if (!acquired) {
            return false;
        }

        const u32 my_tid = static_cast<u32>(GetCurrentThreadId());
        const u64 now_tsc = __rdtsc();
        if (RegionLockCpuSampling()) {
            ULONG64 cycles = 0;
            QueryThreadCycleTime(GetCurrentThread(), &cycles);
            acquire_cycles.store(cycles, std::memory_order_relaxed);
        }
        acquire_tsc.store(now_tsc, std::memory_order_relaxed);
        owner_tid.store(my_tid, std::memory_order_relaxed);
        owner_site.store(site, std::memory_order_relaxed);
        return true;
    }

    LockType lock;
#ifdef _WIN32
    SRWLOCK srw_lock = SRWLOCK_INIT;
#endif

private:
    /**
     * Notify tracker about changes in the CPU tracking state of a word in the buffer
     *
     * @param word_index   Index to the word to notify to the tracker
     * @param current_bits Current state of the word
     * @param new_bits     New state of the word
     *
     * @tparam track True when the tracker should start tracking the new pages
     */
    template <bool track, bool is_read>
    void UpdateProtection() {
        RENDERER_TRACE;
        // Pinned pages (CPU write signals) stay writable: `cpu | pinned`.
        RegionBits mask = is_read ? (~gpu ^ readable) : ((cpu | pinned) ^ writeable);
        if (mask.None()) {
            return;
        }
        if constexpr (is_read) {
            readable = ~gpu;
        } else {
            writeable = cpu | pinned;
        }
        tracker->UpdatePageWatchersForRegion<track, is_read>(cpu_addr, mask);
    }

    // spartanport: pages the guest writes again and again (per-frame constants, skinning output)
    // cost a protection fault in the writing thread plus an mprotect with TLB shootdowns on
    // every upload. After HotFaults faults a page stays writable and counts as always CPU
    // modified, so it is uploaded on every use instead. The set is rebuilt every HotPeriod.
    // Opt-in (ORBIS_HOT_PAGES=1): in the test scene the set grew to ~14k pages (56 MB), each
    // re-uploaded on every binding, which cost far more than the faults (33 FPS) and preceded
    // a GPU ring timeout.
    static bool HotPagesEnabled() {
        static const bool enabled = [] {
            const char* env = std::getenv("ORBIS_HOT_PAGES");
            return env && env[0] == '1';
        }();
        return enabled && !OrbisToggle::Disabled(OrbisToggle::HotPages);
    }

    static bool HotWritePagesEnabled() {
        static const bool enabled = [] {
            const char* env = std::getenv("ORBIS_HOT_WRITE_PAGES");
            const bool on = env && env[0] == '1';
            std::printf("GPU: hot CPU-written pages left writable %s (ORBIS_HOT_WRITE_PAGES)\n", on ? "on" : "off");
            return on;
        }();
        return enabled;
    }

    // A short period re-protects thousands of pages at once and each faults again before it is
    // hot, a fault storm (a 2 s period gave ~20k faults/s and frame spikes).
    static constexpr u8 HotFaults = 2;
    static constexpr auto HotPeriod = std::chrono::seconds(20);

    void CountWriteFaults(size_t start_page, size_t end_page) {
        const bool hot_write_enabled = HotWritePagesEnabled();
        const bool hot_enabled = HotPagesEnabled() || hot_write_enabled;
        const auto now = std::chrono::steady_clock::now();
        for (size_t page = start_page; page < end_page; ++page) {
            if (writeable.Get(page)) {
                continue; // not protected: no fault
            }
            OrbisStats::tracker_faults.fetch_add(1, std::memory_order_relaxed);
            if (!hot_enabled) {
                continue;
            }
            if (hot_write_enabled) {
                if (gpu.Get(page)) {
                    continue;
                }
                if (last_fault_sec[page].time_since_epoch().count() == 0 ||
                    now - last_fault_sec[page] >= std::chrono::seconds(1)) {
                    if (fault_counts_sec[page] >= 8) {
                        ++fault_secs[page];
                    } else {
                        fault_secs[page] = 0;
                    }
                    fault_counts_sec[page] = 1;
                    last_fault_sec[page] = now;
                } else {
                    ++fault_counts_sec[page];
                }
                if (fault_secs[page] >= 2 && !hot.Get(page)) {
                    hot.Set(page);
                    ++num_hot;
                    last_bind_time[page] = now;
                    OrbisStats::hot_pages.fetch_add(1, std::memory_order_relaxed);
                }
            } else {
                if (write_faults[page] < HotFaults) {
                    ++write_faults[page];
                    continue;
                }
                if (!hot.Get(page)) {
                    if (num_hot == 0) {
                        hot_since = now;
                    }
                    hot.Set(page);
                    ++num_hot;
                    OrbisStats::hot_pages.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    }

    void KeepHotPagesModified(size_t start_page, size_t end_page) {
        if (num_hot == 0) {
            return;
        }
        if (HotWritePagesEnabled()) {
            const auto now = std::chrono::steady_clock::now();
            for (size_t p = start_page; p < end_page; ++p) {
                if (hot.Get(p)) {
                    if (gpu.Get(p) || (last_bind_time[p].time_since_epoch().count() != 0 && now - last_bind_time[p] > std::chrono::seconds(5))) {
                        hot.Unset(p);
                        if (num_hot > 0) --num_hot;
                        continue;
                    }
                    last_bind_time[p] = now;
                }
            }
        } else {
            if (!HotPagesEnabled() ||
                std::chrono::steady_clock::now() - hot_since > HotPeriod) {
                OrbisStats::hot_pages.fetch_sub(num_hot, std::memory_order_relaxed);
                hot.Clear();
                write_faults.fill(0);
                num_hot = 0;
                return;
            }
        }
        cpu |= RegionBits(hot, start_page, end_page);
        g_cpu_mark_gen.fetch_add(1, std::memory_order_release);
    }

    std::array<u8, NUM_PAGES_PER_REGION> write_faults{};
    std::array<u8, NUM_PAGES_PER_REGION> fault_counts_sec{};
    std::array<u8, NUM_PAGES_PER_REGION> fault_secs{};
    std::array<std::chrono::steady_clock::time_point, NUM_PAGES_PER_REGION> last_fault_sec{};
    std::array<std::chrono::steady_clock::time_point, NUM_PAGES_PER_REGION> last_bind_time{};
    RegionBits hot{};
    u32 num_hot = 0;
    std::chrono::steady_clock::time_point hot_since{};

    PageManager* tracker;
    VAddr cpu_addr = 0;
    bool precise_reads = false; ///< ORBIS_PRECISE_RANGES: this region read-protects GPU pages
    RegionBits cpu;
    RegionBits gpu;
    RegionBits writeable;
    RegionBits readable;
    /// orbisport (CPU write signals): pages never write-protected; see SetPinned / RemarkPinned.
    RegionBits pinned{};
};

struct ScopedRegionLock {
    explicit ScopedRegionLock(RegionManager* manager_, RegionLockSite site_)
        : manager{manager_} {
        if (manager) {
            manager->Lock(site_);
        }
    }
    ~ScopedRegionLock() {
        if (manager) {
            manager->Unlock();
        }
    }
    ScopedRegionLock(const ScopedRegionLock&) = delete;
    ScopedRegionLock& operator=(const ScopedRegionLock&) = delete;

private:
    RegionManager* manager;
};

} // namespace VideoCore
