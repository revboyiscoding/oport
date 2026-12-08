// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once
#include <cstdint>
#include <mutex>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <algorithm>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace AmdGpu {

inline bool IsLabelGatedReadbacksEnabled() {
    const char* env = std::getenv("ORBIS_LABEL_GATED_READBACKS");
    return env && env[0] == '1';
}

inline uint64_t GetCurrentThreadIdCompat() {
#ifdef _WIN32
    return static_cast<uint64_t>(GetCurrentThreadId());
#else
    return 0;
#endif
}

inline void GetCurrentThreadNameCompat(char* out, size_t size) {
    if (!out || size == 0) return;
    out[0] = '\0';
#ifdef _WIN32
    typedef HRESULT(WINAPI * PFN_GetThreadDescription)(HANDLE, PWSTR*);
    static PFN_GetThreadDescription s_get_desc = [] {
        HMODULE hKernel = GetModuleHandleA("kernel32.dll");
        return hKernel ? reinterpret_cast<PFN_GetThreadDescription>(
                             GetProcAddress(hKernel, "GetThreadDescription"))
                       : nullptr;
    }();

    if (s_get_desc) {
        PWSTR wide = nullptr;
        if (SUCCEEDED(s_get_desc(GetCurrentThread(), &wide)) && wide) {
            WideCharToMultiByte(CP_UTF8, 0, wide, -1, out, (int)size, nullptr, nullptr);
            LocalFree(wide);
            if (out[0] != '\0') {
                return;
            }
        }
    }
    std::snprintf(out, size, "%lu", (unsigned long)GetCurrentThreadId());
#else
    std::snprintf(out, size, "unknown");
#endif
}

enum class GatedWriteKind {
    Data,
    Label,
};

struct GatedWriteRecord {
    GatedWriteKind kind{GatedWriteKind::Data};
    uint64_t guest_start{0};
    uint64_t guest_end{0};
    uint64_t label_value{0};
    uint64_t seq{0};
    double time_since_eop_ms{0.0};
    uint64_t thread_id{0};
    char thread_name[32]{};
};

class LabelGatedWriteRing {
public:
    static constexpr size_t CAPACITY = 64;

    void Record(const GatedWriteRecord& rec) {
        std::scoped_lock lock{m_mutex};
        m_entries[m_count % CAPACITY] = rec;
        ++m_count;
    }

    void DumpNewestFirst(uint64_t check_addr, uint64_t check_size) {
        std::scoped_lock lock{m_mutex};
        const size_t available = std::min<size_t>(m_count, CAPACITY);
        if (available == 0) {
            std::fprintf(stderr, "  (no label-gating writes recorded)\n");
        } else {
            for (size_t i = 0; i < available; ++i) {
                const size_t idx = (m_count - 1 - i) % CAPACITY;
                const auto& e = m_entries[idx];
                const char* kind_str = (e.kind == GatedWriteKind::Label) ? "label" : "data ";
                if (e.kind == GatedWriteKind::Label) {
                    std::fprintf(stderr, "  [#%02zu] %s [0x%016llx..0x%016llx) (%llu B) val 0x%016llx (%llu) seq %llu, +%.2f ms since EOP, thread %llu (%s)\n",
                                 i + 1, kind_str,
                                 (unsigned long long)e.guest_start, (unsigned long long)e.guest_end,
                                 (unsigned long long)(e.guest_end - e.guest_start),
                                 (unsigned long long)e.label_value, (unsigned long long)e.label_value,
                                 (unsigned long long)e.seq,
                                 e.time_since_eop_ms,
                                 (unsigned long long)e.thread_id,
                                 e.thread_name[0] ? e.thread_name : "unknown");
                } else {
                    std::fprintf(stderr, "  [#%02zu] %s [0x%016llx..0x%016llx) (%llu B) seq %llu, +%.2f ms since EOP, thread %llu (%s)\n",
                                 i + 1, kind_str,
                                 (unsigned long long)e.guest_start, (unsigned long long)e.guest_end,
                                 (unsigned long long)(e.guest_end - e.guest_start),
                                 (unsigned long long)e.seq,
                                 e.time_since_eop_ms,
                                 (unsigned long long)e.thread_id,
                                 e.thread_name[0] ? e.thread_name : "unknown");
                }
            }
        }

        size_t overlap_entry = 0;
        if (check_addr != 0) {
            const uint64_t c_start = check_addr;
            const uint64_t c_end = check_size > 0 ? (check_addr + check_size) : (check_addr + 1);
            for (size_t i = 0; i < available; ++i) {
                const size_t idx = (m_count - 1 - i) % CAPACITY;
                const auto& e = m_entries[idx];
                if (std::max(c_start, e.guest_start) < std::min(c_end, e.guest_end)) {
                    overlap_entry = i + 1;
                    break;
                }
            }
        }

        if (overlap_entry > 0) {
            std::fprintf(stderr, "Overlaps a label-gating write: YES (entry #%zu)\n", overlap_entry);
        } else {
            std::fprintf(stderr, "Overlaps a label-gating write: NO\n");
        }
        std::fflush(stderr);
    }

private:
    std::mutex m_mutex;
    std::array<GatedWriteRecord, CAPACITY> m_entries{};
    size_t m_count{0};
};

enum class LabelReadbackKind : uint8_t {
    LinearBuffer,
    Texture,
    Shadow, ///< unified memory: GPU result kept in its buffer, copied to guest memory at the label
};

struct LabelReadbackEntry {
    uint64_t label_addr{0};
    uint64_t seq{0};
    uint64_t dst{0};
    uint64_t size{0};
    LabelReadbackKind kind{LabelReadbackKind::LinearBuffer};
    uint32_t t_sharp[8]{};
    bool valid{false};
};

class LabelReadbackTable {
public:
    static constexpr size_t TABLE_CAPACITY = 64;

    void Register(uint64_t label_addr, uint64_t seq, uint64_t dst, uint64_t size,
                  LabelReadbackKind kind = LabelReadbackKind::LinearBuffer,
                  const uint32_t* t_sharp = nullptr) {
        std::scoped_lock lock{mutex};
        for (size_t i = 0; i < TABLE_CAPACITY; ++i) {
            if (entries[i].valid && entries[i].label_addr == label_addr) {
                entries[i].seq = seq;
                entries[i].dst = dst;
                entries[i].size = size;
                entries[i].kind = kind;
                if (t_sharp) {
                    std::memcpy(entries[i].t_sharp, t_sharp, sizeof(entries[i].t_sharp));
                } else {
                    std::memset(entries[i].t_sharp, 0, sizeof(entries[i].t_sharp));
                }
                return;
            }
        }
        for (size_t i = 0; i < TABLE_CAPACITY; ++i) {
            if (!entries[i].valid) {
                entries[i].valid = true;
                entries[i].label_addr = label_addr;
                entries[i].seq = seq;
                entries[i].dst = dst;
                entries[i].size = size;
                entries[i].kind = kind;
                if (t_sharp) {
                    std::memcpy(entries[i].t_sharp, t_sharp, sizeof(entries[i].t_sharp));
                } else {
                    std::memset(entries[i].t_sharp, 0, sizeof(entries[i].t_sharp));
                }
                return;
            }
        }
        entries[next_replace].valid = true;
        entries[next_replace].label_addr = label_addr;
        entries[next_replace].seq = seq;
        entries[next_replace].dst = dst;
        entries[next_replace].size = size;
        entries[next_replace].kind = kind;
        if (t_sharp) {
            std::memcpy(entries[next_replace].t_sharp, t_sharp, sizeof(entries[next_replace].t_sharp));
        } else {
            std::memset(entries[next_replace].t_sharp, 0, sizeof(entries[next_replace].t_sharp));
        }
        next_replace = (next_replace + 1) % TABLE_CAPACITY;
    }

    bool MatchAndRemove(uint64_t label_addr, uint64_t seq, uint64_t& out_dst, uint64_t& out_size,
                        LabelReadbackKind& out_kind, uint32_t* out_t_sharp) {
        std::scoped_lock lock{mutex};
        for (size_t i = 0; i < TABLE_CAPACITY; ++i) {
            if (entries[i].valid && entries[i].label_addr == label_addr && entries[i].seq == seq) {
                out_dst = entries[i].dst;
                out_size = entries[i].size;
                out_kind = entries[i].kind;
                if (out_t_sharp) {
                    std::memcpy(out_t_sharp, entries[i].t_sharp, sizeof(entries[i].t_sharp));
                }
                entries[i].valid = false;
                return true;
            }
        }
        return false;
    }

private:
    std::mutex mutex;
    std::array<LabelReadbackEntry, TABLE_CAPACITY> entries{};
    size_t next_replace{0};
};

struct TextureDelaySample {
    uint64_t dst{0};
    uint64_t seq{0};
    double total_ms{0.0};
    double eop_to_recorded_ms{0.0};
    double recorded_to_submitted_ms{0.0};
    double submitted_to_gpu_ms{0.0};
    double gpu_to_applied_ms{0.0};
};

struct LabelReadbackStats {
    std::atomic<uint64_t> linear_matched{0};
    std::atomic<uint64_t> linear_applied{0};
    std::atomic<uint64_t> texture_matched{0};
    std::atomic<uint64_t> texture_applied{0};
    std::atomic<uint64_t> texture_skipped{0};
    std::atomic<uint64_t> fallback{0};
    std::atomic<uint64_t> pending_at_submit_done{0};
    std::atomic<uint64_t> stale_skipped{0};
    std::atomic<uint64_t> linear_stale_skipped{0};
    std::atomic<uint64_t> texture_stale_skipped{0};
    std::atomic<uint64_t> data_bytes_written_5s{0};

    // Cumulative totals
    std::atomic<uint64_t> total_matched{0};
    std::atomic<uint64_t> total_applied{0};
    std::atomic<uint64_t> total_linear_matched{0};
    std::atomic<uint64_t> total_linear_applied{0};
    std::atomic<uint64_t> total_texture_matched{0};
    std::atomic<uint64_t> total_texture_applied{0};
    std::atomic<uint64_t> total_texture_skipped{0};
    std::atomic<uint64_t> total_fallback{0};
    std::atomic<uint64_t> total_pending_at_submit_done{0};
    std::atomic<uint64_t> total_stale_skipped{0};
    std::atomic<uint64_t> total_linear_stale_skipped{0};
    std::atomic<uint64_t> total_texture_stale_skipped{0};
    std::atomic<uint64_t> total_data_bytes_written{0};
    std::atomic<uint64_t> gated_held{0};

    std::mutex delay_mutex;
    double cur_max_delay_ms{0.0};
    std::vector<TextureDelaySample> slowest_texture_delays;
    std::chrono::steady_clock::time_point last_report{std::chrono::steady_clock::now()};

    void RecordDelay(double ms) {
        std::scoped_lock lock{delay_mutex};
        if (ms > cur_max_delay_ms) {
            cur_max_delay_ms = ms;
        }
    }

    void RecordTextureDelay(const TextureDelaySample& sample) {
        std::scoped_lock lock{delay_mutex};
        slowest_texture_delays.push_back(sample);
        std::sort(slowest_texture_delays.begin(), slowest_texture_delays.end(),
                  [](const auto& a, const auto& b) { return a.total_ms > b.total_ms; });
        if (slowest_texture_delays.size() > 5) {
            slowest_texture_delays.resize(5);
        }
    }

    void ReportAndReset() {
        const uint64_t lm = linear_matched.exchange(0, std::memory_order_relaxed);
        const uint64_t la = linear_applied.exchange(0, std::memory_order_relaxed);
        const uint64_t tm = texture_matched.exchange(0, std::memory_order_relaxed);
        const uint64_t ta = texture_applied.exchange(0, std::memory_order_relaxed);
        const uint64_t ts = texture_skipped.exchange(0, std::memory_order_relaxed);
        const uint64_t fb = fallback.exchange(0, std::memory_order_relaxed);
        const uint64_t pending_done = pending_at_submit_done.exchange(0, std::memory_order_relaxed);
        const uint64_t total_stale = stale_skipped.exchange(0, std::memory_order_relaxed);
        const uint64_t l_stale = linear_stale_skipped.exchange(0, std::memory_order_relaxed);
        const uint64_t t_stale = texture_stale_skipped.exchange(0, std::memory_order_relaxed);
        const uint64_t data_bytes = data_bytes_written_5s.exchange(0, std::memory_order_relaxed);
        double delay = 0.0;
        std::vector<TextureDelaySample> top_delays;
        {
            std::scoped_lock lock{delay_mutex};
            delay = cur_max_delay_ms;
            cur_max_delay_ms = 0.0;
            top_delays = std::move(slowest_texture_delays);
            slowest_texture_delays.clear();
        }
        std::printf("Label-gated readbacks (5 s): linear %llu matched/%llu applied, texture %llu matched/%llu applied, texture skipped (tiled/other) %llu, fallback %llu, max label delay %.2f ms, pending at submit-done %llu, stale skipped %llu (linear %llu, texture %llu), data bytes written (5 s) %llu\n",
                    (unsigned long long)lm, (unsigned long long)la,
                    (unsigned long long)tm, (unsigned long long)ta,
                    (unsigned long long)ts, (unsigned long long)fb,
                    delay,
                    (unsigned long long)pending_done,
                    (unsigned long long)total_stale, (unsigned long long)l_stale, (unsigned long long)t_stale,
                    (unsigned long long)data_bytes);
        if (!top_delays.empty()) {
            std::printf("  Slowest texture readback delays (top %zu in 5 s):\n", top_delays.size());
            for (size_t i = 0; i < top_delays.size(); ++i) {
                const auto& d = top_delays[i];
                std::printf("    [#%zu] total %.2f ms (dst=0x%llx, seq=%llu): EOP->rec %.2f ms, rec->sub %.2f ms, sub->gpu %.2f ms, gpu->app %.2f ms\n",
                            i + 1, d.total_ms,
                            (unsigned long long)d.dst, (unsigned long long)d.seq,
                            d.eop_to_recorded_ms, d.recorded_to_submitted_ms,
                            d.submitted_to_gpu_ms, d.gpu_to_applied_ms);
            }
        }
        std::fflush(stdout);
    }

    void MaybeReport() {
        const auto now = std::chrono::steady_clock::now();
        if (now - last_report < std::chrono::seconds(5)) return;
        last_report = now;
        ReportAndReset();
    }
};

LabelReadbackTable& GetLabelReadbackTable();
LabelReadbackStats& GetLabelReadbackStats();
LabelGatedWriteRing& GetLabelGatedWriteRing();
void DumpLabelGatingCrashContext(uint64_t check_addr, uint64_t check_size);

} // namespace AmdGpu
