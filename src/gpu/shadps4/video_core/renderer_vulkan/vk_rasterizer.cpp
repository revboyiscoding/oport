// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <xxhash.h>
#include <algorithm>
#include <atomic>
#include <bit>
#include <mutex>
#include <unordered_set>
#include <map>
#include <set>
#include <string>
#include <thread>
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
#include "video_core/renderer_vulkan/ui_composition.h"
#include "orbis_toggles.h"
#include "video_core/renderer_vulkan/vk_frame_capture.h"
#include "video_core/renderer_vulkan/vk_gpu_fixup.h"
#include "video_core/renderer_vulkan/vk_lighting_test.h"
#include "video_core/renderer_vulkan/vk_pass_census.h"
#include "../../../particle_shadow.h"
#include "video_core/host_shaders/particle_tail_fill_comp.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/renderer_vulkan/producer_trace.h"
#include "video_core/renderer_vulkan/result_lane.h"
#include "common/debug.h"
#include "core/debug_state.h"
#include "core/emulator_settings.h"
#include "core/memory.h"
#include "shader_recompiler/runtime_info.h"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/amdgpu/pm4_cmds.h"
#include "video_core/buffer_cache/buffer.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "video_core/renderer_vulkan/liverpool_to_vk.h"
#include "video_core/renderer_vulkan/vk_depth_stencil_state.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/amdgpu/stage_a_prof.h"
#include "common/optimised_pm.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
extern "C" void memmap_note_gpu_rt(uint64_t addr, uint64_t length);
#include "../../../../runtime/memwatch.h"
#include "video_core/renderer_vulkan/vk_gpu_profiler.h"
#include "orbis_copy.h"
#include "orbis_threads.h"
#include "orbis_write_log.h"
#include "video_core/renderer_vulkan/vk_runtime.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_hle.h"
#include "video_core/texture_cache/image_view.h"
#include "video_core/texture_cache/texture_cache.h"

extern std::atomic<bool> g_whatif_active;
extern "C" int runtime_memory_is_mapped(uintptr_t address, uint64_t size); // core/runtime

namespace Vulkan {

extern std::atomic<u64> g_presented_frames; // vk_presenter.cpp

// orbisport (2026-12-04, diagnostic) ORBIS_DISPATCH_CENSUS=1: every compute shader the game
// dispatches, every 10 s: dispatches per frame, last dispatch size, the buffers it writes (largest
// V#), the storage images it writes and the images it reads (size / format of the first). Used to
// label a game's compute passes (Spider-Man: which ones produce what the CPU reads back).
namespace {
struct DispatchCensusRow {
    u64 count = 0, indirect = 0, groups = 0;
    u32 dims[3]{};
    u32 bufs_written = 0, bufs_read = 0;
    u64 max_written_buf = 0;
    VAddr max_written_base = 0;
    u32 imgs_written = 0, imgs_read = 0;
    u32 wimg_w = 0, wimg_h = 0, wimg_fmt = 0;
    u32 rimg_w = 0, rimg_h = 0, rimg_fmt = 0;
};
bool DispatchCensusOn() {
    static const bool on = [] {
        const char* e = std::getenv("ORBIS_DISPATCH_CENSUS");
        const bool v = e && e[0] == '1';
        if (v) {
            std::printf("GPU: dispatch census on (ORBIS_DISPATCH_CENSUS, stats only)\n");
            std::fflush(stdout);
        }
        return v;
    }();
    return on;
}
void DispatchCensusNote(const Shader::Info& cs, u32 gx, u32 gy, u32 gz, bool indirect) {
    static std::mutex m;
    static std::unordered_map<u32, DispatchCensusRow> rows;
    static auto window = std::chrono::steady_clock::now();
    static u64 window_frame = g_presented_frames.load(std::memory_order_relaxed);
    std::scoped_lock lk{m};
    auto& r = rows[static_cast<u32>(cs.pgm_hash)];
    ++r.count;
    if (indirect) {
        ++r.indirect;
    } else {
        r.groups += u64(gx) * gy * gz;
        r.dims[0] = gx;
        r.dims[1] = gy;
        r.dims[2] = gz;
    }
    if (r.count == 1 || (r.count & 63) == 0) { // resources: first dispatch, then every 64th
        r.bufs_written = r.bufs_read = r.imgs_written = r.imgs_read = 0;
        for (const auto& b : cs.buffers) {
            if (b.IsSpecial()) {
                continue;
            }
            const auto v = b.GetSharp(cs);
            if (b.is_written) {
                ++r.bufs_written;
                if (v.GetSize() >= r.max_written_buf) {
                    r.max_written_buf = v.GetSize();
                    r.max_written_base = v.base_address;
                }
            } else {
                ++r.bufs_read;
            }
        }
        for (const auto& img : cs.images) {
            const auto t = img.GetSharp(cs);
            const u32 w = u32(t.width) + 1, h = u32(t.height) + 1, f = u32(t.data_format);
            if (img.is_written) {
                if (!r.imgs_written++) {
                    r.wimg_w = w, r.wimg_h = h, r.wimg_fmt = f;
                }
            } else if (!r.imgs_read++) {
                r.rimg_w = w, r.rimg_h = h, r.rimg_fmt = f;
            }
        }
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - window < std::chrono::seconds(10)) {
        return;
    }
    const u64 frame = g_presented_frames.load(std::memory_order_relaxed);
    const u64 frames = std::max<u64>(1, frame - window_frame);
    window = now;
    window_frame = frame;
    std::vector<std::pair<u32, DispatchCensusRow>> v(rows.begin(), rows.end());
    rows.clear();
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.count > b.second.count; });
    std::printf("Dispatch census (10 s, %llu frames): %zu compute shaders\n",
                (unsigned long long)frames, v.size());
    for (size_t i = 0; i < v.size() && i < 80; ++i) {
        const auto& [h, c] = v[i];
        std::printf("  cs %08x: %6.2f/frame%s, last %ux%ux%u groups; writes %u buf (max %llu B @%#llx), "
                    "%u img (%ux%u fmt %u); reads %u buf, %u img (%ux%u fmt %u)\n",
                    h, double(c.count) / double(frames),
                    c.indirect ? (c.indirect == c.count ? " indirect" : " partly indirect") : "",
                    c.dims[0], c.dims[1], c.dims[2], c.bufs_written,
                    (unsigned long long)c.max_written_buf, (unsigned long long)c.max_written_base,
                    c.imgs_written, c.wimg_w, c.wimg_h, c.wimg_fmt, c.bufs_read, c.imgs_read,
                    c.rimg_w, c.rimg_h, c.rimg_fmt);
    }
    std::fflush(stdout);
}
} // namespace

// orbisport (ORBIS_DRAWREC_PROFILE=1): profiles where the recording thread's time goes, every
// 10 s. Each draw / dispatch record is a timeline of phases (rdtsc laps): head, render targets, binding setup, buffers, vertex/index, texture helper wait, textures left on this
// thread, DMA sync, begin/end pass, descriptor writes, dynamic state, command record, tail. Also:
// how often each input equals the previous draw's (pipeline, targets, viewport/scissor, each
// stage's user data + flattened resource table), and runs of consecutive draws sharing pipeline,
// targets and viewport with no dispatch between (could they be one multi-draw).
namespace DrawRecProf {
enum Phase : u32 {
    Head, Targets, BindSetup, Buffers, VtxEarly, TexWait, TexLeft, Dma, BeginPass, VtxLate,
    Motion, Descriptors, DynState, Record, Tail, NumPhases
};
constexpr const char* kNames[NumPhases] = {
    "head", "targets", "bind setup", "buffers", "vtx/idx", "tex wait", "tex on thread",
    "dma sync", "begin/end pass", "vtx/idx late", "motion", "descriptors", "dyn state",
    "record", "tail/other"};
bool On() {
    static const bool on = [] {
        const char* e = std::getenv("ORBIS_DRAWREC_PROFILE");
        const bool v = e && e[0] == '1';
        if (v) {
            std::printf("GPU: DrawRec profile on (ORBIS_DRAWREC_PROFILE, stats only)\n");
            std::fflush(stdout);
        }
        return v;
    }();
    return on;
}
struct Buckets {
    u64 cycles[NumPhases]{};
    u64 count = 0, total = 0;
};
struct State {
    Buckets draw, dispatch;
    bool started = false;
    std::chrono::steady_clock::time_point window;
    u64 window_tsc = 0, window_frame = 0, checks = 0;
    // unchanged vs the previous draw
    u64 draws = 0, same_pipe = 0, same_rt = 0, same_vp = 0, same_vs = 0, same_ps = 0, same_all = 0;
    const void* prev_pipe = nullptr;
    u64 prev_rt = 0, prev_vp = 0, prev_vs = 0, prev_ps = 0;
    bool prev_valid = false, run_open = false;
    // runs
    u64 run_len = 0, runs = 0, run_max = 0, in4 = 0, in16 = 0, in64 = 0, follow = 0, follow_ud = 0;
};
inline State& S() {
    static State s;
    return s;
}
inline thread_local Buckets* cur = nullptr;
inline thread_local u64 last_tsc = 0;
inline std::atomic<u64> helper_cycles{0}, helper_tasks{0}, select_cycles{0}, select_count{0};

inline void Lap(Phase p) {
    if (!cur) {
        return;
    }
    const u64 t = __rdtsc();
    cur->cycles[p] += t - last_tsc;
    last_tsc = t;
}
inline void CloseRun(State& s) {
    if (s.run_len) {
        ++s.runs;
        s.run_max = std::max(s.run_max, s.run_len);
        if (s.run_len >= 4) s.in4 += s.run_len;
        if (s.run_len >= 16) s.in16 += s.run_len;
        if (s.run_len >= 64) s.in64 += s.run_len;
    }
    s.run_len = 0;
}
inline u64 StageKey(const Shader::Info* stage) {
    if (!stage) {
        return 0;
    }
    const auto ud = stage->UserData();
    const auto flat = stage->FlatUserData();
    u64 h = XXH3_64bits(ud.data(), ud.size_bytes());
    if (!flat.empty()) {
        h = XXH3_64bits_withSeed(flat.data(), flat.size_bytes(), h);
    }
    return h ^ stage->pgm_hash;
}
inline void NoteDraw(const void* pipe, const AmdGpu::Regs& regs, const Shader::Info* vs,
                     const Shader::Info* ps) {
    auto& s = S();
    u64 rt[9];
    for (u32 i = 0; i < 8; ++i) {
        rt[i] = regs.color_buffers[i] ? regs.color_buffers[i].Address() : 0;
    }
    rt[8] = regs.depth_buffer.DepthValid() ? regs.depth_buffer.DepthAddress() : 0;
    const u64 rt_key = XXH3_64bits(rt, sizeof(rt));
    u64 vp_key = XXH3_64bits(&regs.viewports[0], sizeof(regs.viewports[0]));
    vp_key = XXH3_64bits_withSeed(&regs.viewport_scissors[0], sizeof(regs.viewport_scissors[0]),
                                  vp_key);
    vp_key = XXH3_64bits_withSeed(&regs.screen_scissor, sizeof(regs.screen_scissor), vp_key);
    const u64 vs_key = StageKey(vs), ps_key = StageKey(ps);
    ++s.draws;
    if (s.prev_valid) {
        const bool p = pipe == s.prev_pipe, r = rt_key == s.prev_rt, v = vp_key == s.prev_vp;
        const bool a = vs_key == s.prev_vs, b = ps_key == s.prev_ps;
        s.same_pipe += p, s.same_rt += r, s.same_vp += v, s.same_vs += a, s.same_ps += b;
        s.same_all += p && r && v && a && b;
        if (s.run_open && p && r && v) {
            ++s.run_len;
            ++s.follow;
            s.follow_ud += !(a && b);
        } else {
            CloseRun(s);
            s.run_len = 1;
        }
    } else {
        CloseRun(s);
        s.run_len = 1;
    }
    s.run_open = true;
    s.prev_valid = true;
    s.prev_pipe = pipe, s.prev_rt = rt_key, s.prev_vp = vp_key, s.prev_vs = vs_key,
    s.prev_ps = ps_key;
}
inline void NoteDispatch() {
    auto& s = S();
    CloseRun(s); // a dispatch between draws ends a run
    s.run_open = false;
}
// The buffers phase split per binding (BindBuffers): constant-ring and special bindings, reading
// the V# and its size clamps, write notes/traces, ObtainBuffer (find the host buffer, upload what
// the CPU changed, mark GPU writes), texture invalidation for written ranges, barrier check.
// ObtainBuffer also by binding size and read/written.
enum BufPart : u32 { BRing, BSpecial, BSharp, BNotes, BObtain, BTexInval, BBarrier, NumBufParts };
constexpr const char* kBufNames[NumBufParts] = {"ring", "special", "read V#", "write notes",
                                                "obtain buffer", "texture invalidate",
                                                "barrier check"};
struct BufStats {
    u64 cyc[NumBufParts]{};
    u64 n_ring = 0, n_special = 0, n_read = 0, n_written = 0;
    u64 size_n[2][4]{}, size_cyc[2][4]{};
};
inline BufStats buf_stats[2]; // 0 = draws, 1 = dispatches (recording thread only)
inline BufStats* CurBuf() {
    return !cur ? nullptr : &buf_stats[cur == &S().draw ? 0 : 1];
}
inline u32 SizeBucket(u64 size) {
    return size < (64ull << 10) ? 0 : size < (1ull << 20) ? 1 : size < (16ull << 20) ? 2 : 3;
}
void PrintBuf(const char* label, BufStats& b, u64 records, double cyc_us) {
    if (!records) {
        return;
    }
    const double r = double(records);
    std::printf("  %s buffers per %s: %.1f bindings (ring %.1f, special %.1f, read %.1f, "
                "written %.2f); us:",
                label, label, double(b.n_ring + b.n_special + b.n_read + b.n_written) / r,
                b.n_ring / r, b.n_special / r, b.n_read / r, b.n_written / r);
    for (u32 i = 0; i < NumBufParts; ++i) {
        std::printf(" %s %.2f |", kBufNames[i], double(b.cyc[i]) / cyc_us / r);
    }
    std::printf("\n    obtain buffer by size (count per %s, us each):", label);
    static constexpr const char* kSizes[4] = {"<64K", "<1M", "<16M", ">=16M"};
    for (u32 w = 0; w < 2; ++w) {
        std::printf(" %s:", w ? " written" : "read");
        for (u32 i = 0; i < 4; ++i) {
            if (b.size_n[w][i]) {
                std::printf(" %s %.2f @ %.1f", kSizes[i], double(b.size_n[w][i]) / r,
                            double(b.size_cyc[w][i]) / cyc_us / double(b.size_n[w][i]));
            }
        }
    }
    std::printf("\n");
    b = BufStats{};
}
void Print(State& s, u64 tsc_now, std::chrono::steady_clock::time_point now) {
    const double us = std::chrono::duration<double, std::micro>(now - s.window).count();
    const double cyc_us = std::max(1.0, double(tsc_now - s.window_tsc) / us);
    const u64 frame = g_presented_frames.load(std::memory_order_relaxed);
    const double frames = double(std::max<u64>(1, frame - s.window_frame));
    CloseRun(s);
    const auto line = [&](const char* label, const Buckets& b) {
        if (!b.count) {
            return;
        }
        std::array<u32, NumPhases> order;
        for (u32 i = 0; i < NumPhases; ++i) order[i] = i;
        std::sort(order.begin(), order.end(),
                  [&](u32 x, u32 y) { return b.cycles[x] > b.cycles[y]; });
        std::printf("  %s us each:", label);
        for (u32 i : order) {
            const double v = double(b.cycles[i]) / cyc_us / double(b.count);
            if (v >= 0.05) std::printf(" %s %.1f |", kNames[i], v);
        }
        std::printf("\n");
    };
    const double draw_us = double(s.draw.total) / cyc_us;
    const double disp_us = double(s.dispatch.total) / cyc_us;
    std::printf("DrawRec profile (%.0f s, %.0f frames): recording busy %.0f%% (draws %.0f%%, "
                "dispatches %.0f%%); %.0f draws/frame at %.1f us, %.0f dispatches/frame at %.1f us\n",
                us / 1e6, frames, 100.0 * (draw_us + disp_us) / us, 100.0 * draw_us / us,
                100.0 * disp_us / us, double(s.draw.count) / frames,
                s.draw.count ? draw_us / double(s.draw.count) : 0.0,
                double(s.dispatch.count) / frames,
                s.dispatch.count ? disp_us / double(s.dispatch.count) : 0.0);
    line("draw", s.draw);
    line("dispatch", s.dispatch);
    PrintBuf("draw", buf_stats[0], s.draw.count, cyc_us);
    PrintBuf("dispatch", buf_stats[1], s.dispatch.count, cyc_us);
    {
        namespace OP = VideoCore::ObtainProf;
        static constexpr const char* kSeg[OP::NumSegments] = {
            "front checks", "host import lookup", "cache hit (lookup + readbacks)", "stream copy",
            "make resident", "repair", "sync (upload/mark)", "after"};
        std::printf("  obtain buffer, all calls on this thread: %.0f stream + %.0f arena per frame; "
                    "ms per frame:",
                    double(OP::n_stream) / frames, double(OP::n_arena) / frames);
        for (u32 i = 0; i < OP::NumSegments; ++i) {
            std::printf(" %s %.2f |", kSeg[i], double(OP::cyc[i]) / cyc_us / 1000.0 / frames);
            OP::cyc[i] = 0;
        }
        std::printf("\n");
        OP::n_stream = OP::n_arena = 0;
        static constexpr const char* kSizes[4] = {"<64K", "<1M", "<16M", ">=16M"};
        std::printf("    sync by kind (calls per frame @ us each, %% that uploaded, ms per frame):");
        for (u32 w = 0; w < 2; ++w) {
            std::printf(" %s:", w ? " written" : "read");
            for (u32 b = 0; b < 4; ++b) {
                const u64 n = OP::sync_n[w][b];
                if (n) {
                    const double us_each = double(OP::sync_cyc[w][b]) / cyc_us / double(n);
                    std::printf(" %s %.0f @ %.2f (%.0f%%, %.2f ms)", kSizes[b], double(n) / frames,
                                us_each, 100.0 * double(OP::sync_up[w][b]) / double(n),
                                double(OP::sync_cyc[w][b]) / cyc_us / 1000.0 / frames);
                }
            }
        }
        std::printf("\n");
        // Where the time goes inside each kind: calls that found nothing to upload, calls that
        // uploaded, and the texel buffers' image-backed check; average binding size.
        std::printf("    sync detail (us each: clean / uploading / image part n@us; avg KiB):");
        for (u32 w = 0; w < 2; ++w) {
            std::printf(" %s:", w ? " written" : "read");
            for (u32 b = 0; b < 4; ++b) {
                const u64 n = OP::sync_n[w][b];
                if (n) {
                    const u64 up = OP::sync_up[w][b], up_cyc = OP::sync_up_cyc[w][b];
                    const u64 clean_n = n - up, clean_cyc = OP::sync_cyc[w][b] - up_cyc;
                    const u64 in = OP::sync_img_n[w][b];
                    std::printf(" %s %.2f / %.1f / %.0f@%.2f; %.0f", kSizes[b],
                                clean_n ? double(clean_cyc) / cyc_us / double(clean_n) : 0.0,
                                up ? double(up_cyc) / cyc_us / double(up) : 0.0,
                                double(in) / frames,
                                in ? double(OP::sync_img_cyc[w][b]) / cyc_us / double(in) : 0.0,
                                double(OP::sync_bytes[w][b]) / 1024.0 / double(n));
                }
            }
        }
        std::printf("\n");
        // Uploading calls by step (us each): scan+filters / UploadCopies / CopyBuffer; copies and
        // KiB per call; % that ended an open render pass.
        std::printf("    sync uploads (us each: scan / prep / record; copies, KiB per call; %% pass ended):");
        for (u32 w = 0; w < 2; ++w) {
            std::printf(" %s:", w ? " written" : "read");
            for (u32 b = 0; b < 4; ++b) {
                const u64 up = OP::sync_up[w][b];
                if (up) {
                    const double u = double(up);
                    std::printf(" %s %.1f (lock wait %.1f in %.2f waits, filters %.1f, %.1f ranges, "
                                "%.0f%% snap) / %.1f / %.1f; %.1f, %.0f; %.0f%%", kSizes[b],
                                double(OP::up_scan[w][b]) / cyc_us / u,
                                double(OP::up_lockwait[w][b]) / cyc_us / u,
                                double(OP::up_lockwaits[w][b]) / u,
                                double(OP::up_filt[w][b]) / cyc_us / u,
                                double(OP::up_ranges[w][b]) / u,
                                OP::up_ranges[w][b] ? 100.0 * double(OP::up_snap[w][b]) /
                                                          double(OP::up_ranges[w][b])
                                                    : 0.0,
                                double(OP::up_prep[w][b]) / cyc_us / u,
                                double(OP::up_cmd[w][b]) / cyc_us / u,
                                double(OP::up_copies[w][b]) / u,
                                double(OP::up_bytes[w][b]) / 1024.0 / u,
                                100.0 * double(OP::up_pass_ended[w][b]) / u);
                }
                OP::up_filt[w][b] = OP::up_ranges[w][b] = OP::up_snap[w][b] = 0;
                OP::up_lockwait[w][b] = OP::up_lockwaits[w][b] = 0;
                OP::sync_cyc[w][b] = OP::sync_n[w][b] = OP::sync_up[w][b] = 0;
                OP::sync_up_cyc[w][b] = OP::sync_img_cyc[w][b] = OP::sync_img_n[w][b] = 0;
                OP::sync_bytes[w][b] = 0;
                OP::up_scan[w][b] = OP::up_prep[w][b] = OP::up_cmd[w][b] = 0;
                OP::up_copies[w][b] = OP::up_bytes[w][b] = OP::up_pass_ended[w][b] = 0;
            }
        }
        std::printf("\n");
    }
    const u64 ht = helper_tasks.exchange(0), hc = helper_cycles.exchange(0);
    const u64 sc = select_count.exchange(0), scy = select_cycles.exchange(0);
    std::printf("  texture helper (parallel, own thread): %.1f us per task; stage A pipeline "
                "select: %.1f us per draw\n",
                ht ? double(hc) / cyc_us / double(ht) : 0.0,
                sc ? double(scy) / cyc_us / double(sc) : 0.0);
    const double d = double(std::max<u64>(1, s.draws));
    std::printf("  same as previous draw: pipeline %.0f%%, targets %.0f%%, viewport/scissor %.0f%%, "
                "VS bindings %.0f%%, PS bindings %.0f%%, all of these %.0f%%\n",
                100.0 * s.same_pipe / d, 100.0 * s.same_rt / d, 100.0 * s.same_vp / d,
                100.0 * s.same_vs / d, 100.0 * s.same_ps / d, 100.0 * s.same_all / d);
    std::printf("  runs (same pipeline + targets + viewport, no dispatch between): %.0f/frame, "
                "average %.1f draws, longest %llu; draws in runs of >=4: %.0f%%, >=16: %.0f%%, "
                ">=64: %.0f%%; within runs bindings differ in %.0f%% of draws\n",
                double(s.runs) / frames, s.runs ? d / double(s.runs) : 0.0,
                (unsigned long long)s.run_max, 100.0 * s.in4 / d, 100.0 * s.in16 / d,
                100.0 * s.in64 / d, s.follow ? 100.0 * s.follow_ud / double(s.follow) : 0.0);
    std::fflush(stdout);
    const bool open = s.run_open;
    const void* pp = s.prev_pipe;
    const u64 pr = s.prev_rt, pv = s.prev_vp, pa = s.prev_vs, pb = s.prev_ps;
    const bool valid = s.prev_valid;
    s = State{};
    s.started = true;
    s.window = now;
    s.window_tsc = tsc_now;
    s.window_frame = frame;
    s.prev_valid = valid, s.run_open = false, s.prev_pipe = pp, s.prev_rt = pr, s.prev_vp = pv,
    s.prev_vs = pa, s.prev_ps = pb;
    (void)open;
}
// One record (draw or dispatch) on this thread; nested records are not counted twice.
struct Scope {
    bool active = false;
    u64 start = 0;
    explicit Scope(bool is_draw) {
        if (!On() || cur) {
            return;
        }
        auto& s = S();
        if (!s.started) {
            s.started = true;
            s.window = std::chrono::steady_clock::now();
            s.window_tsc = __rdtsc();
            s.window_frame = g_presented_frames.load(std::memory_order_relaxed);
        }
        active = true;
        cur = is_draw ? &s.draw : &s.dispatch;
        start = last_tsc = __rdtsc();
    }
    ~Scope() {
        if (!active) {
            return;
        }
        Lap(Tail);
        cur->total += last_tsc - start;
        ++cur->count;
        cur = nullptr;
        auto& s = S();
        if ((++s.checks & 255) == 0) {
            const auto now = std::chrono::steady_clock::now();
            if (now - s.window >= std::chrono::seconds(10)) {
                Print(s, __rdtsc(), now);
            }
        }
    }
};
} // namespace DrawRecProf

// orbisport (2026-12-04) particle shadow overhead. Each particle dispatch used to add a 4-byte
// copy (const fix) and a 48-byte record copy, each between two full barriers (~12k dispatches/s:
// ~50k full barriers/s, the GPU drained of graphics work every time).
//  - ORBIS_PS_NARROW (default 1): those copies wait only for compute/transfer writes and release
//    only to compute/transfer/host, not to every stage. =0: full barriers as before.
//  - ORBIS_PS_CAPTURE_BATCH (default 1): record copies are queued per dispatch (same record: the
//    last one wins, i.e. the copy follows the record's last writer) and recorded together at the
//    submission (submit callback) or every kPsBatchMax records: one barrier pair per batch, one
//    copy call per source buffer. =0: a copy after every dispatch as before.
namespace {
bool PsNarrow() {
    static const bool on = [] {
        const char* e = std::getenv("ORBIS_PS_NARROW");
        return !(e && e[0] == '0');
    }();
    return on;
}

bool PsCaptureBatch() {
    static const bool on = [] {
        const char* e = std::getenv("ORBIS_PS_CAPTURE_BATCH");
        return !(e && e[0] == '0');
    }();
    return on;
}

/// Before a particle-shadow copy: earlier compute / transfer writes done (and earlier reads of the
/// destination: execution dependency), the copy may read and write.
void PsBarrierBeforeCopy(vk::CommandBuffer cmdbuf) {
    if (!PsNarrow()) {
        Scheduler::RecordFullBarrier(cmdbuf);
        return;
    }
    const vk::MemoryBarrier2 b{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader |
                        vk::PipelineStageFlagBits2::eAllTransfer,
        .srcAccessMask = vk::AccessFlagBits2::eShaderWrite | vk::AccessFlagBits2::eTransferWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eAllTransfer,
        .dstAccessMask = vk::AccessFlagBits2::eTransferRead | vk::AccessFlagBits2::eTransferWrite,
    };
    cmdbuf.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &b});
}

/// After a particle-shadow copy into a buffer later compute shaders / transfers use (const fix).
void PsBarrierAfterCopyToShaders(vk::CommandBuffer cmdbuf) {
    if (!PsNarrow()) {
        Scheduler::RecordFullBarrier(cmdbuf);
        return;
    }
    const vk::MemoryBarrier2 b{
        .srcStageMask = vk::PipelineStageFlagBits2::eAllTransfer,
        .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader |
                        vk::PipelineStageFlagBits2::eAllTransfer |
                        vk::PipelineStageFlagBits2::eDrawIndirect,
        .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite |
                         vk::AccessFlagBits2::eUniformRead |
                         vk::AccessFlagBits2::eTransferRead | vk::AccessFlagBits2::eTransferWrite |
                         vk::AccessFlagBits2::eIndirectCommandRead,
    };
    cmdbuf.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &b});
}

/// After record copies into the host-visible capture ring (read by the host after the fence).
void PsBarrierAfterCopyToHost(vk::CommandBuffer cmdbuf) {
    if (!PsNarrow()) {
        Scheduler::RecordFullBarrier(cmdbuf);
        return;
    }
    const vk::MemoryBarrier2 b{
        .srcStageMask = vk::PipelineStageFlagBits2::eAllTransfer,
        .srcAccessMask = vk::AccessFlagBits2::eTransferWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eHost,
        .dstAccessMask = vk::AccessFlagBits2::eHostRead,
    };
    cmdbuf.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &b});
}

constexpr u32 kPsSlot = 64, kPsSlots = 16384; // capture ring: 1 MiB of host memory
constexpr size_t kPsBatchMax = 512;
struct PsPending {
    vk::Buffer src;
    u64 off;
    VAddr va;
};
std::mutex g_ps_cap_mutex; // the ring and the pending list
std::shared_ptr<VideoCore::Buffer> g_ps_ring;
u32 g_ps_next = 0;
std::vector<PsPending> g_ps_pending;
std::unordered_map<VAddr, size_t> g_ps_pending_index; // va -> index in g_ps_pending

std::shared_ptr<VideoCore::Buffer> PsRing(const Instance& instance) { // g_ps_cap_mutex held
    if (!g_ps_ring) {
        g_ps_ring = std::make_shared<VideoCore::Buffer>(instance, 0, u64{kPsSlot} * kPsSlots,
                                                        VideoCore::MemoryType::HostCached,
                                                        "particle shadow");
    }
    return g_ps_ring;
}

/// Records the given record copies (one barrier pair, one copy call per source buffer) and hands
/// the bytes to the shadow when the GPU is done.
void PsRecordCaptures(Scheduler& scheduler, const Instance& instance,
                      const std::vector<PsPending>& items) {
    if (items.empty()) {
        return;
    }
    struct Cap {
        u32 slot;
        VAddr va;
    };
    std::vector<Cap> caps;
    caps.reserve(items.size());
    std::vector<std::pair<vk::Buffer, std::vector<vk::BufferCopy>>> groups;
    std::shared_ptr<VideoCore::Buffer> ring;
    {
        std::scoped_lock lk{g_ps_cap_mutex};
        ring = PsRing(instance);
        for (const auto& it : items) {
            const u32 slot = (g_ps_next++ % kPsSlots) * kPsSlot;
            caps.push_back({slot, it.va});
            auto g = std::find_if(groups.begin(), groups.end(),
                                  [&](const auto& p) { return p.first == it.src; });
            if (g == groups.end()) {
                groups.push_back({it.src, {}});
                g = std::prev(groups.end());
            }
            g->second.push_back(vk::BufferCopy{.srcOffset = it.off, .dstOffset = slot, .size = 48});
        }
    }
    scheduler.Record([groups = std::move(groups), dst = ring->Handle()](vk::CommandBuffer cmdbuf) {
        PsBarrierBeforeCopy(cmdbuf);
        for (const auto& [src, regions] : groups) {
            cmdbuf.copyBuffer(src, dst, regions);
        }
        PsBarrierAfterCopyToHost(cmdbuf);
    });
    scheduler.DeferOperation([caps = std::move(caps), ring] {
        for (const auto& c : caps) {
            ring->Invalidate(c.slot, 48);
            ParticleShadow::OnCaptured(c.va, ring->mapped_data.data() + c.slot);
        }
    });
}

/// The queued record copies, recorded now (submit callback, or a full batch).
void PsFlushCaptures(Scheduler& scheduler, const Instance& instance) {
    std::vector<PsPending> batch;
    {
        std::scoped_lock lk{g_ps_cap_mutex};
        if (g_ps_pending.empty()) {
            return;
        }
        batch.swap(g_ps_pending);
        g_ps_pending_index.clear();
    }
    PsRecordCaptures(scheduler, instance, batch);
}
} // namespace

extern "C" uint8_t* umm_phys_backing(uint64_t va, uint64_t size); // runtime/umm/umm_phys.c

// orbisport (2026-11-16, debug): ORBIS_TRACE_DRAWN_ARGS=<ps hash>,<cs hash>[,<frames>]: the args of
// indirect draws with that pixel shader, as the GPU used them: their addresses are noted as the draws
// are issued, and right before the first dispatch of <cs hash> in the next frame (the compute that
// rewrites them; outside any render pass) GPU copies of them go to a host buffer, printed when the GPU
// is past them. No RenderDoc, no stall. GoT blades: ps 836253ca, args rewritten by cs ae3b2e07.
namespace {
struct DrawnArgsCfg {
    u32 ps = 0, cs = 0, frames = 8;
};
const DrawnArgsCfg& DrawnArgsConfig() {
    static const DrawnArgsCfg c = [] {
        DrawnArgsCfg r;
        const char* e = std::getenv("ORBIS_TRACE_DRAWN_ARGS");
        if (!e || !*e) {
            return r;
        }
        char* end = nullptr;
        r.ps = u32(std::strtoul(e, &end, 16));
        if (end && *end == ',') r.cs = u32(std::strtoul(end + 1, &end, 16));
        if (end && *end == ',') r.frames = u32(std::strtoul(end + 1, &end, 10));
        return r;
    }();
    return c;
}
std::mutex g_drawn_args_mutex;
std::vector<VAddr> g_drawn_args;   // instance-count addresses of this frame's watched draws
// per watched draw: its vertex shader's per-instance buffer (first stride-40 V#), 0 if none
std::vector<std::pair<VAddr, u32>> g_drawn_inst;
u64 g_drawn_args_frame = ~0ull;
u32 g_drawn_args_reported = 0;
} // namespace

// orbisport (2026-11-16, debug): ORBIS_TRACE_ARGS_WRITERS=1. Indirect draws register the address of
// their instance count (args + 4) with their PS hash; every DMA copy / fill / WRITE_DATA whose
// destination covers a registered address is printed with its source, the source's CPU-side value
// and whether the source is tracked GPU-written. GoT: who sets the foliage card draws' instance
// counts (always 0)? Slots recur across frames, so later writes are caught.
bool ArgWritersTraceOn() {
    static const bool on = [] {
        const char* e = std::getenv("ORBIS_TRACE_ARGS_WRITERS");
        return e && (e[0] == '1' || e[0] == '2');
    }();
    return on;
}
namespace {
std::mutex g_arg_slots_mutex;
std::unordered_map<VAddr, u32> g_arg_slots; // instance-count address -> PS hash
std::atomic<int> g_arg_write_lines{0};
// 64-byte records written by compute dispatches: base -> (cs hash, groups x)
std::unordered_map<VAddr, std::pair<u32, u32>> g_dispatched_records;
} // namespace
void ArgWritersNoteRecord(VAddr base, u32 cs_hash, u32 groups) {
    std::scoped_lock lk{g_arg_slots_mutex};
    if (g_dispatched_records.size() > 65536) {
        g_dispatched_records.clear();
    }
    g_dispatched_records[base] = {cs_hash, groups};
}
void ArgWritersNoteSlot(VAddr instance_count_addr, u32 ps_hash) {
    std::scoped_lock lk{g_arg_slots_mutex};
    if (g_arg_slots.size() < 16384) {
        g_arg_slots[instance_count_addr] = ps_hash;
    }
}
void ArgWritersCheck(const char* what, VAddr dst, u32 bytes, VAddr src, bool src_gds, int src_gpu) {
    if (!ArgWritersTraceOn() || bytes == 0) {
        return;
    }
    u32 ps = 0;
    VAddr hit = 0;
    {
        std::scoped_lock lk{g_arg_slots_mutex};
        for (VAddr a = dst & ~VAddr{3}; a < dst + bytes; a += 4) {
            if (const auto it = g_arg_slots.find(a); it != g_arg_slots.end()) {
                hit = a;
                ps = it->second;
                break;
            }
        }
    }
    static std::atomic<int> hop2_lines{0};
    if (!hit) {
        return;
    }
    if (ps == 0xffffffffu ? hop2_lines.fetch_add(1) >= 300 : g_arg_write_lines.fetch_add(1) >= 300) {
        // first-hop lines are kept for the sources they register; past the budget only register
        if (ps != 0xffffffffu && src && !src_gds && what[0] != 'f') {
            ArgWritersNoteSlot(src + (hit - dst), 0xffffffffu);
        }
        return;
    }
    u32 src_val = 0;
    const bool is_fill = what[0] == 'f';   // a fill's source is one value, not a buffer
    const VAddr sa = is_fill ? src : src + (hit - dst);
    if (!is_fill && !src_gds && ps != 0xffffffffu) {
        // which dispatch (if any) had the source's 64-byte record as a written V#
        std::scoped_lock lk{g_arg_slots_mutex};
        const auto it = g_dispatched_records.find(sa - 0xc);
        if (it != g_dispatched_records.end()) {
            std::printf("ArgsRecord %#llx: written by cs %08x (%u groups)\n",
                        (unsigned long long)(sa - 0xc), it->second.first, it->second.second);
        } else {
            std::printf("ArgsRecord %#llx: no dispatch wrote it (as a 64-byte V#)\n",
                        (unsigned long long)(sa - 0xc));
        }
    }
    const bool have = src && !src_gds;
    if (have) {
        std::memcpy(&src_val, reinterpret_cast<const void*>(sa), 4);
    }
    std::printf("ArgsWrite %s: dst %#llx (%u bytes) hits instance count %#llx of ps %08x; src %s%#llx "
                "cpu value %u, src gpu-tracked %d\n",
                what, (unsigned long long)dst, bytes, (unsigned long long)hit, ps,
                src_gds ? "GDS " : "", (unsigned long long)src, have ? src_val : 0u, src_gpu);
    std::fflush(stdout);
    // one hop back: writes into this copy's source are reported too (tagged ps 0xffffffff)
    if (have && !is_fill && ps != 0xffffffffu) {
        ArgWritersNoteSlot(sa, 0xffffffffu);
    }
}

// orbisport (diagnostic, inFamous out of video memory 2026-10-26): what a large binding covers.
// Counts the 64 KiB blocks holding any non-zero byte, per 256 MiB slice.
// It must never fault: a fault on a GPU-written page asks the GPU thread for a readback (the GPU
// thread deadlocked on itself, 2026-10-26 20:05; a page-by-page VirtualQuery check still hung at
// 20:07). Blocks are copied with ReadProcessMemory on this process: an inaccessible page makes
// the call fail instead of raising an exception, so our fault handler is never involved.
static bool ReadBlock(VAddr at, void* dst, u64 bytes) {
    SIZE_T got = 0;
    return ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<LPCVOID>(at), dst, bytes, &got) &&
           got == bytes;
}

static void ReportRangeContent(VAddr base, u64 size) {
    constexpr u64 kBlock = 64ull << 10, kSlice = 256ull << 20;
    const VAddr end = base + size;
    u64 data_blocks = 0, zero_blocks = 0, unreadable_blocks = 0;
    std::string slices;
    u64 slice_data = 0, slice_total = 0;
    VAddr slice_start = base & ~(kSlice - 1);
    std::vector<u64> buffer(kBlock / 8);
    for (VAddr at = base & ~(kBlock - 1); at < end; at += kBlock) {
        if (at >= slice_start + kSlice) {
            char item[48];
            std::snprintf(item, sizeof(item), " %llu/%llu", (unsigned long long)slice_data,
                          (unsigned long long)slice_total);
            slices += item;
            slice_start += kSlice;
            slice_data = slice_total = 0;
        }
        ++slice_total;
        if (!ReadBlock(at, buffer.data(), kBlock)) {
            ++unreadable_blocks;
            continue;
        }
        const u64* p = buffer.data();
        bool any = false;
        for (u64 i = 0; i < kBlock / 8 && !any; ++i) {
            any = p[i] != 0;
        }
        if (any) {
            ++data_blocks;
            ++slice_data;
        } else {
            ++zero_blocks;
        }
    }
    char item[48];
    std::snprintf(item, sizeof(item), " %llu/%llu", (unsigned long long)slice_data,
                  (unsigned long long)slice_total);
    slices += item;
    std::printf("Range content 0x%llx..0x%llx: %llu MiB hold data, %llu MiB all zero, %llu MiB "
                "unreadable (GPU-written or unmapped); per 256 MiB slice, 64 KiB blocks with "
                "data/total:%s\n",
                (unsigned long long)base, (unsigned long long)end,
                (unsigned long long)(data_blocks * kBlock >> 20),
                (unsigned long long)(zero_blocks * kBlock >> 20),
                (unsigned long long)(unreadable_blocks * kBlock >> 20), slices.c_str());
}

// Texture binds skip the layout transition when the image is already in its read layout with no
// pending writes. ORBIS_SKIP_READ_TRANSITIONS=0 forces unconditional transitions for debugging.
static bool SkipReadTransitions() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_SKIP_READ_TRANSITIONS");
        return !(env && env[0] == '0');
    }();
    return enabled;
}



static bool WhatIfNoDrawRecord() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_WHATIF_NO_DRAW_RECORD");
        return env && env[0] == '1';
    }();
    if (!enabled || !g_whatif_active.load(std::memory_order_relaxed)) {
        return false;
    }
    static bool logged = false;
    if (!logged) {
        logged = true;
        std::printf("WHAT-IF: ORBIS_WHATIF_NO_DRAW_RECORD now taking effect: draw recording on stage B skipped\n");
        std::fflush(stdout);
    }
    return true;
}

static bool WhatIfNoDrawPacket() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_WHATIF_NO_DRAW_PACKET");
        return env && env[0] == '1';
    }();
    if (!enabled || !g_whatif_active.load(std::memory_order_relaxed)) {
        return false;
    }
    static bool logged = false;
    if (!logged) {
        logged = true;
        std::printf("WHAT-IF: ORBIS_WHATIF_NO_DRAW_PACKET now taking effect: draw packet creation on stage A skipped\n");
        std::fflush(stdout);
    }
    return true;
}

static Shader::PushData MakeUserData(const AmdGpu::Regs& regs) {
    // TODO(roamic): Add support for multiple viewports and geometry shaders when ViewportIndex
    // is encountered and implemented in the recompiler.
    Shader::PushData push_data{};
    push_data.xoffset = regs.viewport_control.xoffset_enable ? regs.viewports[0].xoffset : 0.f;
    push_data.xscale = regs.viewport_control.xscale_enable ? regs.viewports[0].xscale : 1.f;
    push_data.yoffset = regs.viewport_control.yoffset_enable ? regs.viewports[0].yoffset : 0.f;
    push_data.yscale = regs.viewport_control.yscale_enable ? regs.viewports[0].yscale : 1.f;
    return push_data;
}

Rasterizer::Rasterizer(const Instance& instance_, Scheduler& scheduler_, Runtime& runtime_,
                       AmdGpu::Liverpool* liverpool_)
    : instance{instance_}, scheduler{scheduler_}, runtime{runtime_}, page_manager{this},
      buffer_cache{instance, scheduler, runtime, liverpool_, texture_cache, page_manager},
      texture_cache{instance, scheduler, runtime, liverpool_, buffer_cache, page_manager},
      liverpool{liverpool_}, memory{Core::Memory::Instance()},
      pipeline_cache{instance, scheduler, liverpool, buffer_cache.GetSparsePageShift()},
      host_markers_enabled{EmulatorSettings.IsVkHostMarkersEnabled()},
      guest_markers_enabled{EmulatorSettings.IsVkGuestMarkersEnabled()} {
    // Before the rasterizer is bound: Liverpool enqueues buffers only once it sees it.
    draw_prep = std::make_unique<DrawPreparation>(pipeline_cache);
    scene_targets = std::make_unique<SceneTargets>(instance, scheduler, runtime, texture_cache);
    // Object motion first: it fixes the buffer addresses the motion shader variants embed.
    object_motion = std::make_unique<ObjectMotion>(instance, scheduler);
    camera_motion = std::make_unique<CameraMotion>(instance, scheduler, texture_cache, runtime);
    camera_motion->SetObjectMotion(object_motion.get());
    upscaler = std::make_unique<TemporalUpscaler>(instance, scheduler, texture_cache, runtime,
                                                  *camera_motion, *scene_targets);
    if (!EmulatorSettings.IsNullGPU()) {
        liverpool->BindRasterizer(this);
    }
    memory->SetRasterizer(this);

    GpuProfiler::Init(instance, scheduler);
    gpu_fixup = std::make_unique<VkGpuFixup>(instance, scheduler);
    buffer_cache.SetUploadObserver([this](VAddr addr, u64 size) {
        if (gpu_fixup) {
            gpu_fixup->NoteUploadedGuestRange(addr, size);
        }
    });
    scheduler.SetPrologueHandlers(
        [this](u64 submit_tick) {
            gpu_fixup->FlushInline();
            return gpu_fixup->PreparePrologue(submit_tick);
        },
        [this](vk::CommandBuffer cmdbuf, const Scheduler::PrologueBatch& batch) {
            gpu_fixup->RecordPrologue(cmdbuf, batch);
        });
    if (DrawPipeWanted()) {
        constant_ring = std::make_unique<ConstantRing>(instance, scheduler);
        draw_pipe = std::make_unique<DrawPipe>(&RunDrawPacket, this);
    }
    // spartanport: this thread joins the texture binding helper before it changes image state.
    runtime.SetImageAccessHook(&JoinBindHelper, this);
    scheduler.SetSubmitCallback([this](Vulkan::SubmitInfo& info) {
        // 2026-12-04: queued particle record copies go into this submission (ORBIS_PS_CAPTURE_BATCH)
        if (ParticleShadow::Enabled()) {
            PsFlushCaptures(scheduler, instance);
        }
        runtime.FlushBarriers();
        buffer_cache.SubmitPendingArenaBinds(info);
    });

    const unsigned hw_threads = OrbisThreads::Available();
    const bool draw_pipe_on = UseDrawPipe();
    const char* draw_pipe_env = std::getenv("ORBIS_DRAW_PIPE");
    std::string draw_pipe_why;
    if (draw_pipe_env && draw_pipe_env[0]) {
        draw_pipe_why = std::string("ORBIS_DRAW_PIPE=") + draw_pipe_env;
    } else if (OrbisToggle::Disabled(OrbisToggle::DrawPipeline)) {
        draw_pipe_why = "ORBIS_DISABLE_DRAW_PIPELINE";
    } else if (host_markers_enabled) {
        draw_pipe_why = "host markers enabled";
    } else if (hw_threads < 8) {
        draw_pipe_why = "threads < 8";
    } else {
        draw_pipe_why = "threads >= 8";
    }
    const bool tex_helper_on = bind_helper.Available();
    const u32 prep_workers = draw_prep ? draw_prep->WorkerCount() : 0;
    const size_t compile_threads = pipeline_cache.CompileThreadCount();
    const size_t capture_threads = pipeline_cache.CaptureThreadCount();

    std::printf("Parallelism: %u hardware threads; draw pipe %s (%s); texture helper %s; "
                "%u prep workers; %zu compile threads; %zu capture threads\n",
                hw_threads, draw_pipe_on ? "on" : "off", draw_pipe_why.c_str(),
                tex_helper_on ? "on" : "off", prep_workers, compile_threads, capture_threads);
    std::fflush(stdout);
    LOG_INFO(Render_Vulkan,
             "Parallelism: {} hardware threads; draw pipe {} ({}); texture helper {}; "
             "{} prep workers; {} compile threads; {} capture threads",
             hw_threads, draw_pipe_on ? "on" : "off", draw_pipe_why,
             tex_helper_on ? "on" : "off", prep_workers, compile_threads, capture_threads);
}

Rasterizer::~Rasterizer() {
    draw_pipe.reset();
    scheduler.SetPrologueHandlers(nullptr, nullptr);
    gpu_fixup.reset();
}

vk::DeviceAddress Rasterizer::ResolveBufferDeviceAddress(vk::Buffer buf) {
    if (!buf) {
        return 0;
    }
    if (constant_ring && buf == constant_ring->Handle()) {
        return constant_ring->DeviceAddress();
    }
    const auto& stream = buffer_cache.GetStreamBuffer();
    if (buf == stream.Handle()) {
        return stream.BufferDeviceAddress();
    }
    // 2026-12-04 (device loss at inFamous boot, VK_EXT_device_fault: write to an invalid address,
    // right after the first inline fixup): any other bound buffer is not a safe raw-address write
    // target. It may be a placeholder buffer without device-address usage (the address query is
    // then undefined), or a sparse arena range whose pages can be unbound by the time the fixup
    // shader runs. Only the constant ring and the stream buffer are permanent, fully backed and
    // created with device addresses; for everything else the caller falls back to the ordered
    // vkCmdCopyBuffer path. ORBIS_FIXUP_ANY_BUFFER=1 restores the old lookup (experiments only).
    static const bool any_buffer = [] {
        const char* e = std::getenv("ORBIS_FIXUP_ANY_BUFFER");
        return e && e[0] == '1';
    }();
    if (!any_buffer) {
        return 0;
    }
    return instance.GetDevice().getBufferAddress(vk::BufferDeviceAddressInfo{.buffer = buf});
}

void Rasterizer::DispatchFixupRules(u8 trigger_kind, const Shader::Info& stage,
                                    const Shader::PushData& pd) {
    if (!gpu_fixup) {
        return;
    }
    boost::container::small_vector<GpuFixup::BindingSlice, 32> slices;
    for (u32 i = 0; i < stage.buffers.size(); ++i) {
        const auto& desc = stage.buffers[i];
        if (desc.IsSpecial()) {
            continue;
        }
        const auto bv = desc.GetSharp(stage);
        if (!bv.base_address || bv.GetSize() == 0) {
            continue;
        }
        GpuFixup::BindingSlice s{};
        s.guest_va = bv.base_address;
        s.size = static_cast<u32>(bv.GetSize());
        s.is_written = desc.is_written;
        if (const RingBinding* rb = FindRingBinding(stage, i); rb && constant_ring) {
            s.host_bda = constant_ring->DeviceAddress() + rb->offset;
            s.fresh_unique = !rb->reused;
        } else {
            for (const auto& w : set_writes) {
                if (!w.pBufferInfo || (w.descriptorType != vk::DescriptorType::eStorageBuffer &&
                                       w.descriptorType != vk::DescriptorType::eUniformBuffer)) {
                    continue;
                }
                if (i < w.dstBinding || i >= w.dstBinding + w.descriptorCount) {
                    continue;
                }
                const auto& bi = w.pBufferInfo[i - w.dstBinding];
                // 2026-12-04: 0 (no host address) when the buffer is not a safe fixup target;
                // before, the offsets were added to a 0 base and rules saw a bogus address.
                if (bi.buffer) {
                    if (const vk::DeviceAddress base = ResolveBufferDeviceAddress(bi.buffer)) {
                        s.host_bda = base + bi.offset + pd.buf_offsets[i];
                    }
                }
                break;
            }
        }
        slices.push_back(s);
    }

    struct ContextImpl final : public GpuFixup::Context {
        Rasterizer& r;
        const Shader::Info& st;
        std::span<const GpuFixup::BindingSlice> bs;
        ContextImpl(Rasterizer& r_, const Shader::Info& st_,
                    std::span<const GpuFixup::BindingSlice> bs_)
            : r{r_}, st{st_}, bs{bs_} {}
        uint64_t ShaderHash() const noexcept override {
            return st.pgm_hash;
        }
        std::span<const GpuFixup::BindingSlice> Bindings() const noexcept override {
            return bs;
        }
        uint64_t ResolveHostAddress(uint64_t guest_va, uint64_t size, bool is_write) override {
            const auto [buf, off] = r.buffer_cache.ObtainBuffer(guest_va, size, is_write);
            // 2026-12-04: 0 (rule skipped) unless the arena range is backed: raw-address access to
            // an unbacked sparse block loses the device.
            if (!buf || !r.buffer_cache.FixupRangeResident(guest_va, guest_va + size)) {
                return 0;
            }
            return buf->BufferDeviceAddress() + off;
        }
        bool Enqueue(const char* tag, std::span<const GpuFixup::Op> ops,
                     std::span<const std::pair<uint64_t, uint64_t>> src_guest_ranges,
                     uint64_t dst_bda, uint32_t dst_bytes, bool dst_fresh_unique) override {
            return r.gpu_fixup->EnqueueTask(tag, ops, src_guest_ranges, dst_bda, dst_bytes,
                                             dst_fresh_unique);
        }
    } ctx{*this, stage, slices};

    GpuFixup::RunRules(static_cast<GpuFixup::Trigger>(trigger_kind), stage.pgm_hash, ctx);
}

inline const AmdGpu::Regs& Rasterizer::Regs() const {
    return stage_regs ? *stage_regs : liverpool->regs;
}

inline AmdGpu::CbDbExtent Rasterizer::CbExtent(u32 index) const {
    return stage_regs ? pipe_cb_extent[index] : liverpool->last_cb_extent[index];
}

inline const AmdGpu::ComputeProgram& Rasterizer::CsRegs() const {
    return stage_cs ? *stage_cs : liverpool->GetCsRegs();
}

inline AmdGpu::CbDbExtent Rasterizer::DbExtent() const {
    return stage_regs ? pipe_db_extent : liverpool->last_db_extent;
}

namespace {
/// magic_enum::enum_contains, from a table: it scans every enumerator (per texture per draw).
bool IsKnownFormat(AmdGpu::DataFormat data_fmt, AmdGpu::NumberFormat num_fmt) {
    static const auto tables = [] {
        std::pair<std::array<bool, 256>, std::array<bool, 256>> t{};
        for (const auto value : magic_enum::enum_values<AmdGpu::DataFormat>()) {
            if (static_cast<u32>(value) < 256) {
                t.first[static_cast<u32>(value)] = true;
            }
        }
        for (const auto value : magic_enum::enum_values<AmdGpu::NumberFormat>()) {
            if (static_cast<u32>(value) < 256) {
                t.second[static_cast<u32>(value)] = true;
            }
        }
        return t;
    }();
    const u32 d = static_cast<u32>(data_fmt), n = static_cast<u32>(num_fmt);
    return d < 256 && n < 256 && tables.first[d] && tables.second[n];
}

/* Garbage image descriptions (T#s, render target / depth registers): games fetch descriptors from
 * slots that hold other data on branches the shader never takes, or leave stale registers. Built,
 * such an image spans gigabytes or reaches past mapped memory (tracked, uploaded, out of device
 * memory -> assertion). Rejected images are bound as null (textures) or left out (attachments).
 * Generic: every check comes from the descriptor, the device's limits or the memory mapping.
 * From GoW3 PC port (gow3_pc, #63) merged with OrbisPort's format-pair check. */

/// Upper bound of one real image, guest or host (no PS4 texture or target comes near it).
constexpr u64 MaxPlausibleImageBytes = 1ull << 30;

/// The raw T# fields, before anything decodes them (unknown tile modes, reserved swizzles and
/// image types stop the decoders). Each enum can be valid on its own, so IsKnownFormat does not
/// catch a format pair with no Vulkan format.
bool PlausibleTSharp(const AmdGpu::Image& tsharp) {
    if (!tsharp.Valid() || tsharp.tiling_index > 26 || tsharp.last_level < tsharp.base_level) {
        return false; // tile modes 27-30 reserved, 31 (linear general) unhandled
    }
    for (const u32 swizzle : {u32(tsharp.dst_sel_x), u32(tsharp.dst_sel_y),
                              u32(tsharp.dst_sel_z), u32(tsharp.dst_sel_w)}) {
        if (swizzle == 2 || swizzle == 3) {
            return false; // reserved
        }
    }
    return LiverpoolToVK::TrySurfaceFormat(tsharp.GetDataFmt(), tsharp.GetNumberFmt()) !=
           vk::Format::eUndefined;
}

/// The host image a description would create, roughly (all layers and slices of the first level,
/// a third more with mips), and its layer count against the device's limit.
bool PlausibleHostImage(const VideoCore::ImageInfo& info, u32 max_layers) {
    if (info.resources.layers == 0 || info.resources.layers > max_layers) {
        return false;
    }
    // Compressed formats: num_bits is per 4x4 block.
    const u64 width = info.props.is_block ? (info.size.width + 3) / 4 : info.size.width;
    const u64 height = info.props.is_block ? (info.size.height + 3) / 4 : info.size.height;
    const u64 bytes = width * height * std::max(info.size.depth, 1u) * info.resources.layers *
                      std::max(info.num_bits / 8u, 1u);
    return bytes + (info.resources.levels > 1 ? bytes / 3 : 0) < MaxPlausibleImageBytes;
}

/// A texture: a plausible host image, and a guest range that is mapped in full (a real image
/// cannot reach past its mapping: the GPU would fault).
bool PlausibleImage(const VideoCore::ImageInfo& info, Core::MemoryManager* memory,
                    u32 max_layers) {
    if (info.guest_size == 0 || info.guest_size >= MaxPlausibleImageBytes ||
        !PlausibleHostImage(info, max_layers)) {
        return false;
    }
    return memory->ClampRangeSize(info.guest_address, info.guest_size) == info.guest_size;
}

/// A render target or depth buffer whose registers describe an impossible image: left out (the
/// draw goes on without that attachment), as garbage T#s are. First 8 logged.
bool PlausibleTarget(const VideoCore::ImageInfo& info, u32 max_layers, const char* what) {
    if (info.guest_size < MaxPlausibleImageBytes && PlausibleHostImage(info, max_layers)) {
        return true;
    }
    static std::atomic<u32> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
        std::printf("GPU: skipping a garbage %s at %#llx: %ux%ux%u, %u layers, %u mips, %u bits\n",
                    what, static_cast<unsigned long long>(info.guest_address), info.size.width,
                    info.size.height, info.size.depth, info.resources.layers, info.resources.levels,
                    info.num_bits);
        std::fflush(stdout);
    }
    return false;
}
} // namespace

bool Rasterizer::FilterDraw() {
    const auto& regs = Regs();
    if (regs.color_control.mode == AmdGpu::ColorControl::OperationMode::EliminateFastClear) {
        // Clears the render target if FCE is launched before any draws
        EliminateFastClear();
        return false;
    }
    if (regs.color_control.mode == AmdGpu::ColorControl::OperationMode::FmaskDecompress) {
        // TODO: check for a valid MRT1 to promote the draw to the resolve pass.
        LOG_TRACE(Render_Vulkan, "FMask decompression pass skipped");
        ScopedMarkerInsert("FmaskDecompress");
        return false;
    }
    if (regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Resolve) {
        LOG_TRACE(Render_Vulkan, "Resolve pass");
        Resolve();
        return false;
    }
    if (regs.primitive_type == AmdGpu::PrimitiveType::None) {
        LOG_TRACE(Render_Vulkan, "Primitive type 'None' skipped");
        ScopedMarkerInsert("PrimitiveTypeNone");
        return false;
    }

    const bool cb_disabled =
        regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Disable;
    const auto depth_copy =
        regs.depth_render_override.force_z_dirty && regs.depth_render_override.force_z_valid &&
        regs.depth_buffer.DepthValid() && regs.depth_buffer.DepthWriteValid() &&
        regs.depth_buffer.DepthAddress() != regs.depth_buffer.DepthWriteAddress();
    const auto stencil_copy =
        regs.depth_render_override.force_stencil_dirty &&
        regs.depth_render_override.force_stencil_valid && regs.depth_buffer.StencilValid() &&
        regs.depth_buffer.StencilWriteValid() &&
        regs.depth_buffer.StencilAddress() != regs.depth_buffer.StencilWriteAddress();
    if (cb_disabled && (depth_copy || stencil_copy)) {
        // Games may disable color buffer and enable force depth/stencil dirty and valid to
        // do a copy from one depth-stencil surface to another, without a pixel shader.
        // We need to detect this case and perform the copy, otherwise it will have no effect.
        LOG_TRACE(Render_Vulkan, "Performing depth-stencil override copy");
        DepthStencilCopy(depth_copy, stencil_copy);
        return false;
    }

    return true;
}

template <typename... Parts>
VideoCore::ImageId Rasterizer::FindTargetMemoized(VideoCore::TextureCache::ImageDesc& desc,
                                                  LastTarget& last, auto&& make_desc,
                                                  const Parts&... parts) {
    static_assert((sizeof(Parts) + ...) <= 256, "target memo key too large");
    std::array<u8, 256> key{};
    u32 key_size = 0;
    const auto append = [&](const auto& part) {
        std::memcpy(key.data() + key_size, &part, sizeof(part));
        key_size += sizeof(part);
    };
    (append(parts), ...);
    const u64 generation = texture_cache.RegistryGeneration();
    const bool memo_enabled = !OrbisToggle::Disabled(OrbisToggle::TextureBindingMemo);
    if (memo_enabled && last.generation == generation && last.key_size == key_size &&
        std::memcmp(last.key.data(), key.data(), key_size) == 0) {
        texture_cache.MarkFound(last.image_id);
        return last.image_id;
    }
    const auto remember = [&](VideoCore::ImageId image_id) {
        last.key = key;
        last.key_size = key_size;
        last.generation = generation;
        last.image_id = image_id;
    };
    u64 hash = 0xCBF29CE484222325ull;
    for (u32 i = 0; i < key_size; i += 8) {
        u64 word;
        std::memcpy(&word, key.data() + i, 8);
        hash = (hash ^ word) * 0x100000001B3ull;
        hash ^= hash >> 29;
    }
    auto& memo = target_memo[hash % target_memo.size()];
    if (memo.generation == generation && memo.key_size == key_size &&
        std::memcmp(memo.key.data(), key.data(), key_size) == 0 && memo_enabled) {
        desc = memo.desc;
        texture_cache.MarkFound(memo.image_id);
        remember(memo.image_id);
        return memo.image_id;
    }
    make_desc();
    if (!PlausibleTarget(desc.info, instance.GetMaxImageArrayLayers(),
                         desc.info.props.is_depth ? "depth buffer" : "render target")) {
        last.generation = ~0ULL;
        return {}; // no attachment: callers check for an empty id
    }
    const VideoCore::ImageId image_id = texture_cache.FindImage(desc);
    if (generation == texture_cache.RegistryGeneration()) {
        memo.key = key;
        memo.key_size = key_size;
        memo.generation = generation;
        memo.image_id = image_id;
        memo.desc = desc;
        remember(image_id);
    } else {
        last.generation = ~0ULL;
    }
    return image_id;
}

void Rasterizer::PrepareRenderState(const GraphicsPipeline* pipeline) {
    // Prefetch render targets to handle overlaps with bound textures (e.g. mipgen)
    const auto& key = pipeline->GetGraphicsKey();
    const auto& regs = Regs();
    if (regs.color_control.degamma_enable) {
        LOG_WARNING(Render_Vulkan, "Color buffers require gamma correction");
    }

    const bool skip_cb_binding =
        regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Disable;
    for (s32 cb = 0; cb < std::bit_width(key.mrt_mask); ++cb) {
        auto& [image_id, desc] = cb_descs[cb];
        const auto& col_buf = regs.color_buffers[cb];
        const u32 target_mask = regs.color_target_mask.GetMask(cb);
        if (skip_cb_binding || !col_buf || !target_mask || (key.mrt_mask & (1 << cb)) == 0) {
            image_id = {};
            continue;
        }
        const auto& hint = CbExtent(cb);
        const u32 tag = 1;
        const auto found = FindTargetMemoized(
            desc, last_targets[cb], [&] { std::construct_at(&desc, col_buf, hint); }, tag,
            col_buf, hint);
        if (!found) {
            image_id = {}; // garbage registers (PlausibleTarget): no attachment
            continue;
        }
        image_id = bound_images.emplace_back(found);
        auto& image = texture_cache.GetImage(image_id);
        image.binding.is_target = 1u;
    }

    if (GetEffectiveDepthStencilState(regs).needs_attachment) {
        const auto htile_address = regs.depth_htile_data_base.GetAddress();
        const auto& hint = DbExtent();
        auto& [image_id, desc] = db_desc;
        const u32 tag = 2;
        const auto found = FindTargetMemoized(
            desc, last_targets[AmdGpu::NUM_COLOR_BUFFERS],
            [&] {
                std::construct_at(&desc, regs.depth_buffer, regs.depth_view, regs.depth_control,
                                  htile_address, hint);
            },
            tag, regs.depth_buffer, regs.depth_view, regs.depth_control, htile_address, hint);
        // Garbage registers (PlausibleTarget): no depth attachment.
        image_id = found ? bound_images.emplace_back(found) : VideoCore::ImageId{};
        if (image_id) {
            auto& image = texture_cache.GetImage(image_id);
            image.binding.is_target = 1u;
        }
    } else {
        db_desc.first = {};
    }
    // spartanport: the G-buffer pass (5+ color targets) holds the scene depth, and its constants the
    // main camera (shadow passes bind the same layout with the light's camera).
    gbuffer_draw = camera_motion->Enabled() && std::popcount(key.mrt_mask) >= 5 && db_desc.first;
    if (gbuffer_draw) {
        camera_motion->OnGBufferPass(db_desc.first);
    }
    if (upscaler->Enabled() && cb_descs[0].first) {
        upscaler->OnColorTarget(cb_descs[0].first);
    }
    // spartanport: scene color: a full-size RGBA16F target drawn with the scene depth.
    if (upscaler->Enabled() && db_desc.first && db_desc.first == camera_motion->Depth() &&
        cb_descs[0].first && std::popcount(key.mrt_mask) <= 2) {
        const auto& color = texture_cache.GetImage(cb_descs[0].first);
        const auto& depth = texture_cache.GetImage(db_desc.first);
        if (color.info.pixel_format == vk::Format::eR16G16B16A16Sfloat &&
            color.info.size.width == depth.info.size.width &&
            color.info.size.height == depth.info.size.height) {
            upscaler->OnSceneColor(cb_descs[0].first);
            // Blended geometry without depth writes (not full-screen passes): transparents and
            // effects start. Blended layers writing depth (decals, wet/blood ground) are
            // surfaces and stay in the history.
            if (regs.blend_control[0].enable && !regs.color_buffers[0].info.blend_bypass &&
                !regs.depth_control.depth_write_enable &&
                (regs.num_indices > 6 || regs.num_instances.NumInstances() > 1)) {
                upscaler->OnBlendedSceneDraw();
            } else if (regs.num_indices <= 6 && regs.num_instances.NumInstances() <= 1) {
                // A full-screen pass over the scene (the fog composite): the transparents are in.
                upscaler->OnSceneComposite();
            }
        }
    }
}

static std::pair<u32, u32> GetDrawOffsets(
    const AmdGpu::Regs& regs, const Shader::Info& info,
    const std::optional<Shader::Gcn::FetchShaderData>& fetch_shader) {
    u32 vertex_offset = regs.index_offset;
    u32 instance_offset = 0;
    if (fetch_shader) {
        if (vertex_offset == 0 && fetch_shader->vertex_offset_sgpr != -1) {
            vertex_offset = info.UserData()[fetch_shader->vertex_offset_sgpr];
        }
        if (fetch_shader->instance_offset_sgpr != -1) {
            instance_offset = info.UserData()[fetch_shader->instance_offset_sgpr];
        }
    }
    return {vertex_offset, instance_offset};
}

void Rasterizer::EliminateFastClear() {
    auto& col_buf = Regs().color_buffers[0];
    if (!col_buf || !col_buf.info.fast_clear) {
        return;
    }
    VideoCore::TextureCache::ImageDesc desc(col_buf, CbExtent(0));
    if (!PlausibleTarget(desc.info, instance.GetMaxImageArrayLayers(), "fast-clear target")) {
        return; // garbage registers
    }
    const auto image_id = texture_cache.FindImage(desc);
    const auto& image_view = texture_cache.FindRenderTarget(image_id, desc);
    if (!texture_cache.IsMetaCleared(col_buf.CmaskAddress(), col_buf.view.slice_start)) {
        return;
    }
    for (u32 slice = col_buf.view.slice_start; slice <= col_buf.view.slice_max; ++slice) {
        texture_cache.TouchMeta(col_buf.CmaskAddress(), slice, false);
    }
    auto& image = texture_cache.GetImage(image_id);
    const auto clear_value = LiverpoolToVK::ColorBufferClearValue(col_buf);

    ScopeMarkerBegin(fmt::format("EliminateFastClear:MRT={:#x}:M={:#x}", col_buf.Address(),
                                 col_buf.CmaskAddress()));
    runtime.ClearImage(&image, desc.view_info.range, clear_value);
    ScopeMarkerEnd();
}

// spartanport: two-stage draw pipeline (vk_draw_pipe.h). Packet layout, 8-byte aligned parts:
// DrawPacket, u16 block indices, u32 block words (RegDirty::BlockWords each), then per stage a
// PacketStage with its user data and flattened user data, then (verification) the full file.
namespace {
enum class PacketKind : u32 { Draw, Task, Dispatch, Special, Indirect, IndirectDispatch, DrawBatch };
struct TaskPacket {
    PacketKind kind;
    u32 size;
    Rasterizer::OrderedTask task;
};
struct DrawPacket {
    PacketKind kind;
    const Pipeline* pipeline;
    const PreparedDraw* prepared;
    u32 index_offset;
    u8 is_indexed;
    u8 regs_reset;
    u16 num_blocks;
    u32 num_stages;
    u32 verify;
    std::array<AmdGpu::CbDbExtent, AmdGpu::NUM_COLOR_BUFFERS> cb_extent;
    AmdGpu::CbDbExtent db_extent;
    u64 ring_end; ///< constant ring position after this packet's copies
};
struct DrawBatchHeader {
    PacketKind kind;
    u32 num_draws;
    const Pipeline* pipeline;
    std::array<AmdGpu::CbDbExtent, AmdGpu::NUM_COLOR_BUFFERS> cb_extent;
    AmdGpu::CbDbExtent db_extent;
    u64 ring_end;
};
struct SubDrawItem {
    const PreparedDraw* prepared;
    u32 index_offset;
    u8 is_indexed;
    u8 regs_reset;
    u16 num_blocks;
    u32 num_stages;
    u32 pad;
    u64 ring_end;
};
struct PacketStage {
    const Shader::Info* info;
    VAddr pgm_base;
    u32 ud_size;
    u32 flat_size;
    u32 num_ring;
    u32 pad;
};
constexpr u32 AlignPacket(u32 size) {
    return (size + 7) & ~7u;
}
u32 VerifyInterval() {
    static const u32 interval = [] {
        const char* env = std::getenv("ORBIS_PIPE_VERIFY");
        return env ? static_cast<u32>(std::strtoul(env, nullptr, 10)) : 0u;
    }();
    return interval;
}
bool DrawCoalesceEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_DRAW_COALESCE");
        return env && env[0] == '1';
    }();
    return enabled;
}
u32 DrawCoalesceMax() {
    static const u32 max_draws = [] {
        const char* env = std::getenv("ORBIS_DRAW_COALESCE_MAX");
        return env ? static_cast<u32>(std::strtoul(env, nullptr, 10)) : 32u;
    }();
    return max_draws ? max_draws : 32u;
}
} // namespace

bool Rasterizer::DrawPipeWanted() {
    const char* env = std::getenv("ORBIS_DRAW_PIPE");
    if (env && env[0]) {
        return env[0] == '1';
    }
    // Stage B spins while draws flow. Measured ahead with 16 threads (+19%) and with 4 cores /
    // 8 threads (taskset, Steam Deck-like: +18%).
    return OrbisThreads::Available() >= 8;
}

bool Rasterizer::UseDrawPipe() const {
    return draw_pipe && !host_markers_enabled && !OrbisToggle::Disabled(OrbisToggle::DrawPipeline);
}

bool Rasterizer::OnStageA() const {
#ifdef _WIN32
    // spartanport (Windows): libc++ compares std::thread::id through winpthreads' pthread_equal,
    // which asks the kernel (GetThreadId) for both threads: two system calls per check, many
    // per draw. The numeric thread id comes from the TEB.
    return static_cast<u32>(gettid()) == liverpool->GetGpuCommandProcessorThreadId();
#else
    return std::this_thread::get_id() == liverpool->GetGpuCommandProcessorThread();
#endif
}

namespace {
/// Stage A: cycles waited per drain site (ORBIS_FRAME_STATS), keyed by function name and line.
std::unordered_map<const char*, std::unordered_map<u32, u64>> drain_sites;
} // namespace

void Rasterizer::DrainDrawPipe(u32 reason, u32 line, const char* function) {
    StageAProf::Scope drain_scope(StageAProf::DrainWait);
    if (OnStageA()) {
        FlushDrawBatch();
    }
    pipeline_cache.InvalidateFastPipeline();
    vp_scsr_valid = false;
    last_bound_pipeline = vk::Pipeline{};
    if (!draw_pipe || !OnStageA()) {
        return;
    }
    static const bool stats = std::getenv("ORBIS_FRAME_STATS") != nullptr;
    if (!stats) {
        draw_pipe->Drain(reason);
        return;
    }
    const u64 before = draw_pipe->drain_cycles;
    draw_pipe->Drain(reason);
    if (const u64 waited = draw_pipe->drain_cycles - before) {
        drain_sites[function][line] += waited;
    }
}

bool Rasterizer::IsGpuSideThread() const {
    return OnStageA() || DrawPipe::OnStageB();
}

bool Rasterizer::IsGpuSideThreadId(u32 tid) const {
    // The userfaultfd thread handles the fault while the faulting thread waits: without locks
    // only if that thread owns the caches. The GPU command thread does not while the draw
    // recording thread may be running, so its faults take the locked path of guest threads.
    if (draw_pipe) {
        return tid == draw_pipe->StageBThreadId();
    }
    return tid == liverpool->GetGpuCommandProcessorThreadId();
}

Rasterizer::RecordingOwner Rasterizer::GetRecordingOwner() const noexcept {
    if (UseDrawPipe() && draw_pipe) {
        return RecordingOwner{.name = "DrawRec", .tid = draw_pipe->StageBThreadId()};
    }
    return RecordingOwner{
        .name = "GpuCommandProcessor",
        .tid = liverpool ? liverpool->GetGpuCommandProcessorThreadId() : 0,
    };
}

void Rasterizer::NotePendingGpuWrite(VAddr address, u64 size) {
    if (!draw_pipe || !size) {
        return;
    }
    // Draws write the same buffers over and over: an entry for the range only moves on.
    // pending_writes is kept sorted by address and disjoint (overlapping or touching ranges merge;
    // the merged entry takes the newest position, which only makes the check more conservative),
    // so both lookups binary-search instead of linearly scanning.
    const u64 position = draw_pipe->Head();
    if (!Common::OptimisedPm()) {
        // The original unsorted list (ORBIS_OPTIMISED_PM off).
        const VAddr end = address + size;
        for (auto& write : pending_writes) {
            if (address <= write.end && write.begin <= end) {
                write.begin = std::min(write.begin, address);
                write.end = std::max(write.end, end);
                write.position = position;
                pending_min = std::min(pending_min, address);
                pending_max = std::max(pending_max, end);
                return;
            }
        }
        pending_writes.push_back({address, end, position});
        pending_min = std::min(pending_min, address);
        pending_max = std::max(pending_max, end);
        return;
    }
    VAddr begin = address;
    VAddr end = address + size;
    auto first = std::lower_bound(pending_writes.begin(), pending_writes.end(), begin,
                                  [](const PendingWrite& w, VAddr a) { return w.end < a; });
    auto last = first;
    while (last != pending_writes.end() && last->begin <= end) {
        begin = std::min(begin, last->begin);
        end = std::max(end, last->end);
        ++last;
    }
    if (first == last) {
        pending_writes.insert(first, PendingWrite{begin, end, position});
    } else {
        *first = PendingWrite{begin, end, position};
        pending_writes.erase(first + 1, last);
    }
    pending_min = pending_writes.front().begin;
    pending_max = pending_writes.back().end;
}

bool Rasterizer::PendingWriteOverlaps(VAddr address, u64 size) {
    if (pending_writes.empty() || address >= pending_max || address + size <= pending_min) {
        return false;
    }
    if (!Common::OptimisedPm()) {
        // The original scan (ORBIS_OPTIMISED_PM off).
        if ((++pending_checks & 63) == 0) {
            std::erase_if(pending_writes, [&](const PendingWrite& write) {
                return draw_pipe->Reached(write.position);
            });
            pending_min = ~VAddr{0};
            pending_max = 0;
            for (const auto& write : pending_writes) {
                pending_min = std::min(pending_min, write.begin);
                pending_max = std::max(pending_max, write.end);
            }
        }
        const VAddr end = address + size;
        for (const auto& write : pending_writes) {
            if (address < write.end && write.begin < end && !draw_pipe->Reached(write.position)) {
                return true;
            }
        }
        return false;
    }
    // Now and then drop entries whose writes the recording thread has done (order is kept).
    const u64 consumed = draw_pipe->Consumed();
    if ((++pending_checks & 63) == 0 || pending_writes.size() > 256) {
        std::erase_if(pending_writes, [&](const PendingWrite& write) {
            return consumed >= write.position;
        });
        if (pending_writes.empty()) {
            pending_min = ~VAddr{0};
            pending_max = 0;
            return false;
        }
        pending_min = pending_writes.front().begin;
        pending_max = pending_writes.back().end;
    }
    const VAddr end = address + size;
    auto it = std::lower_bound(pending_writes.begin(), pending_writes.end(), address,
                               [](const PendingWrite& w, VAddr a) { return w.end <= a; });
    for (; it != pending_writes.end() && it->begin < end; ++it) {
        if (consumed < it->position) {
            return true;
        }
    }
    return false;
}

namespace CbufWatch { // defined before BindBuffers
bool Watched(u64 hash);
void Log(u64 shader, u32 slot, VAddr addr, u64 size);
} // namespace CbufWatch
// orbisport: core/games/tlou/tlou_patches.c, ORBIS_TRACE_DOF=1 (camera DoF blend t and presets).
extern "C" void orbis_dof_trace_poll(void);

// orbisport (2026-11-11): ORBIS_RING_ASYNC=1. The constant ring copies of guest memory (~9 GiB
// per 5 s on the TLOU street, ~34% of the GPU command thread, the busiest thread at 95-99%) go
// to the copy threads instead of running on the GPU command thread. The ring space is taken
// here as before; the bytes are copied a little later, before any submission (both submission
// paths call OrbisCopy::WaitAsync, which runs or waits for the shared batch). The ring
// region is overwritten only after the GPU is done with it, which is after that submission.
// Risk: a guest write to the constants between the draw and the copy is caught (newer bytes),
// as for every other copy-thread upload.
bool Rasterizer::RingAsyncEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_RING_ASYNC");
        const bool on = env && env[0] == '1';
        std::printf("GPU: constant ring copies %s (ORBIS_RING_ASYNC)\n",
                    on ? "on the copy threads" : "on the GPU command thread");
        std::fflush(stdout);
        return on;
    }();
    return enabled;
}

void Rasterizer::RunRingCopy(const OrbisCopy::Item& item) {
    auto* rasterizer = static_cast<Rasterizer*>(item.context);
    rasterizer->memory->CopySparseMemory(static_cast<VAddr>(item.source),
                                         reinterpret_cast<u8*>(item.destination), item.size);
    rasterizer->constant_ring->Flush(item.extra, item.size);
}

void Rasterizer::CollectRingBindings(const Shader::Info& stage, const PreparedDraw* prepared,
                           boost::container::static_vector<RingBinding, Shader::NUM_BUFFERS>& out) {
    const bool cbuf_watch = CbufWatch::Watched(stage.pgm_hash);
    const PreparedStage* prepared_stage = nullptr;
    if (prepared && !OrbisToggle::Disabled(OrbisToggle::PreparedResources)) {
        for (u32 i = 0; i < prepared->num_stages; ++i) {
            const auto& candidate = prepared->stages[i];
            if (&candidate.program->info == &stage &&
                candidate.num_buffers == stage.buffers.size()) {
                prepared_stage = &candidate;
                break;
            }
        }
    }
    const u64 alignment = std::max<u64>(instance.StorageMinAlignment(),
                                        instance.UniformMinAlignment());
    // orbisport (diagnostic, 2026-11-05, ORBIS_FRAME_STATS): why read-only bindings stay with
    // stage B (TLOU heavy spot: stage B 85-90% busy, its stream copies ~14% of it).
    // orbisport (2026-11-09): bytes and a size histogram of the stage A copies (CopySparseSerial is
    // ~35% of stage A busy time in TLOU's heavy views; are the copies big, or just many?).
    enum { RingCopied, RingFull, SkipLarge, SkipGpu, SkipPending, RingBytes, RingLe256, RingLe1K,
           RingLe4K, RingLe16K, RingTrimmed, RingTrimSaved, RingStats };
    static std::array<u64, RingStats> ring_stats{};
    // key: (address >> 4) << 16 | (size - 1) (sizes <= 64 KiB; addresses 16-byte aligned enough)
    static std::unordered_map<u64, std::pair<u64, u64>> ring_by_source;
    static auto ring_window = std::chrono::steady_clock::now();
    static u32 ring_calls = 0;
    if (OrbisStats::enabled && (++ring_calls & 1023) == 0) {
        const auto now = std::chrono::steady_clock::now();
        if (now - ring_window >= std::chrono::seconds(5)) {
            ring_window = now;
            std::printf("Constant ring (5 s): %llu copied on stage A (%.1f MiB; sizes <=256 B %llu, "
                        "<=1 KiB %llu, <=4 KiB %llu, <=16 KiB %llu); left to stage B: ring full %llu, "
                        "larger than the stream limit %llu, GPU-written %llu, pending GPU write %llu; "
                        "trimmed to the shader's read extent %llu (%.1f MiB not copied)\n",
                        (unsigned long long)ring_stats[RingCopied],
                        ring_stats[RingBytes] / (1024.0 * 1024.0),
                        (unsigned long long)ring_stats[RingLe256], (unsigned long long)ring_stats[RingLe1K],
                        (unsigned long long)ring_stats[RingLe4K], (unsigned long long)ring_stats[RingLe16K],
                        (unsigned long long)ring_stats[RingFull],
                        (unsigned long long)ring_stats[SkipLarge], (unsigned long long)ring_stats[SkipGpu],
                        (unsigned long long)ring_stats[SkipPending],
                        (unsigned long long)ring_stats[RingTrimmed],
                        ring_stats[RingTrimSaved] / (1024.0 * 1024.0));
            std::fflush(stdout);
            ring_stats.fill(0);
            if (VideoCore::BufferCache::FlushAwaitedEnabled()) {
                std::printf("Awaited-writer flush (5 s): %llu writes into pages the CPU waited on, %llu "
                            "submissions sent early at a label (ORBIS_FLUSH_AWAITED)\n",
                            (unsigned long long)awaited_matches, (unsigned long long)awaited_flushes);
                awaited_matches = awaited_flushes = 0;
            }
            // orbisport (2026-11-09): who the bytes are: the top (address, size) pairs by bytes and how
            // often each was copied (same constants copied for many draws -> reuse is the lever;
            // distinct per draw -> copy size / shader read extent is).
            if (!ring_by_source.empty()) {
                std::vector<std::pair<u64, std::pair<u64, u64>>> v(ring_by_source.begin(), ring_by_source.end());
                std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
                    return a.second.second > b.second.second;
                });
                u64 total = 0;
                for (const auto& e : v) total += e.second.second;
                std::printf("Constant ring sources (5 s): %zu distinct (address,size), %.1f MiB; top by bytes:",
                            v.size(), total / (1024.0 * 1024.0));
                for (size_t i = 0; i < std::min<size_t>(12, v.size()); ++i) {
                    const u64 key = v[i].first;
                    std::printf(" %#llx+%llu x%llu (%.1f MiB)%s",
                                static_cast<unsigned long long>(key >> 16 << 4),
                                static_cast<unsigned long long>((key & 0xffff) + 1),
                                static_cast<unsigned long long>(v[i].second.first),
                                v[i].second.second / (1024.0 * 1024.0), i + 1 < 12 ? ";" : "");
                }
                u64 big_distinct = 0, big_copies = 0;
                for (const auto& e : v) {
                    if ((e.first & 0xffff) + 1 > 4096) { ++big_distinct; big_copies += e.second.first; }
                }
                std::printf("\n  copies over 4 KiB: %llu copies of %llu distinct (address,size)\n",
                            static_cast<unsigned long long>(big_copies),
                            static_cast<unsigned long long>(big_distinct));
                ring_by_source.clear();
            }
        }
    }
    // orbisport (2026-11-09) constant reuse, ORBIS_RING_REUSE (0 off, 1 on, 2 verify): a draw that
    // binds the same guest constants as an earlier draw binds the earlier ring copy instead of
    // copying again (TLOU heavy view: ~4.3M copies / 5 s of only ~370k distinct (address, size),
    // ~1.9 GB/s, ~35% of stage A's busy time). Same rules as the stage B stream reuse (verified with
    // 0 mismatches, run 125146): same address and size, no guest write epoch bump since the copy
    // (labels, fences, ReleaseMem, DMA, emulated stores), the same page generations (tracked CPU
    // writes), no guest submission processed since, and not Onion memory (rewritten untracked).
    // The ring pins the old copy until the reusing packet is done (ConstantRing::PinReuse).
    static const u32 reuse_mode = [] {
        const char* env = std::getenv("ORBIS_RING_REUSE");
        // Default on since 2026-11-09: verify run 130031 checked ~3.9M reuses, 0 mismatches; run
        // 130323: ~50% of stage A constant copies reused (~880 MB/s not copied), heavy view
        // ~45 -> ~48-50 FPS, frame pacing median ~22 -> ~19.5 ms.
        const u32 mode = env && env[0] ? static_cast<u32>(std::strtoul(env, nullptr, 10)) : 1u;
        std::printf("GPU: constant ring reuse %s (ORBIS_RING_REUSE=%u: 0 off, 1 on, 2 verify)\n",
                    mode == 0 ? "off" : mode == 1 ? "on" : "verify", mode);
        std::fflush(stdout);
        return mode;
    }();
    // Fixed 2-way table (2026-11-09; was a tsl::robin_map of up to 256k entries: lookup + insert +
    // rehash were ~10-15% of stage A busy time). A miss or an overwritten slot only costs a copy.
    struct ReuseEntry {
        u64 key, abs, epoch, page_sum, submits;
        u64 frame; ///< orbisport: GPU frame of the copy (ORBIS_RING_REUSE_ACROSS=2)
    };
    static constexpr size_t ReuseSlots = 1u << 15; // 32k x 40 B = 1.25 MiB
    static const std::unique_ptr<ReuseEntry[]> reuse_table{new ReuseEntry[ReuseSlots]{}};
    const auto reuse_slot = [](u64 key) noexcept {
        return static_cast<size_t>((key * 0x9E3779B97F4A7C15ull) >> (64 - 15)) & ~size_t{1};
    };
    static u64 reuse_lookups = 0, reuse_hits = 0, reuse_bytes = 0, reuse_checked = 0,
               reuse_mismatches = 0, reuse_pin_fail = 0;
    // orbisport (2026-11-11, experiment, ORBIS_RING_REUSE_ACROSS=1): reuse also across guest
    // submissions (the other checks stay). TLOU street: the biggest constant buffers are copied
    // ~4 times a frame, ~130 guest submissions a frame, so the same-submission rule refuses most
    // repeats. With ORBIS_RING_REUSE=2 (verify) the run counts the extra reuses and how many of
    // them would have bound stale bytes (`across` counters in the reuse line).
    // ORBIS_RING_REUSE_ACROSS=2: only within the same GPU frame (verify run 042759: across
    // submissions in general had 0 stale reuses in gameplay but 12 at the title screen and 116
    // while loading into the game; the same-frame counters below measure the narrower rule).
    static const u32 reuse_across = [] {
        const char* env = std::getenv("ORBIS_RING_REUSE_ACROSS");
        const u32 mode = env && env[0] ? static_cast<u32>(std::strtoul(env, nullptr, 10)) : 0u;
        std::printf("GPU: constant ring reuse across guest submissions %s (ORBIS_RING_REUSE_ACROSS="
                    "%u: 0 off, 1 on, 2 within the same frame)\n",
                    mode == 0 ? "off" : mode == 1 ? "on" : "within the same frame", mode);
        std::fflush(stdout);
        return mode;
    }();
    static u64 across_valid = 0, across_checked = 0, across_mismatches = 0;
    static u64 frame_valid = 0, frame_mismatches = 0;
    static auto reuse_window = std::chrono::steady_clock::now();
    if (reuse_mode && OrbisStats::enabled && (ring_calls & 1023) == 0) {
        const auto now = std::chrono::steady_clock::now();
        if (now - reuse_window >= std::chrono::seconds(5)) {
            reuse_window = now;
            std::printf("Constant ring reuse (5 s): mode %u, %llu lookups, %llu reused (%.1f MiB not "
                        "copied), %llu not pinned; verify: %llu checked, %llu mismatches; across "
                        "submissions: %llu valid only across, %llu checked, %llu mismatches; of them "
                        "in the same frame: %llu, %llu mismatches\n",
                        reuse_mode, (unsigned long long)reuse_lookups, (unsigned long long)reuse_hits,
                        reuse_bytes / (1024.0 * 1024.0), (unsigned long long)reuse_pin_fail,
                        (unsigned long long)reuse_checked, (unsigned long long)reuse_mismatches,
                        (unsigned long long)across_valid, (unsigned long long)across_checked,
                        (unsigned long long)across_mismatches, (unsigned long long)frame_valid,
                        (unsigned long long)frame_mismatches);
            std::fflush(stdout);
            reuse_lookups = reuse_hits = reuse_bytes = reuse_checked = reuse_mismatches =
                reuse_pin_fail = 0;
            across_valid = across_checked = across_mismatches = 0;
            frame_valid = frame_mismatches = 0;
        }
    }
    const auto copy = [&](u32 index, const void* source, VAddr address, u64 size,
                          u64 guest_size = 0) {
        if (cbuf_watch && !source && address && size) {
            CbufWatch::Log(stage.pgm_hash, index, address, size);
            orbis_dof_trace_poll();
        }
        u64 reuse_key = 0;
        ReuseEntry stamp{};
        if (reuse_mode && !source && address && size <= 0xffffu &&
            !buffer_cache.IsOnionRange(address, size)) {
            reuse_key = (static_cast<u64>(size) << 44) | address;
            stamp.epoch = buffer_cache.GuestWriteEpoch();
            stamp.page_sum = buffer_cache.PageGenSum(address, static_cast<u32>(size));
            stamp.submits = OrbisStats::sync_guest_submits.load(std::memory_order_relaxed);
            // The game's flips as the GPU command thread reaches them (gpu_frames is counted at
            // scene starts on the draw recording thread and does not tick every frame in TLOU's
            // gameplay: verify run 043326 counted every cross-submission reuse as same-frame).
            stamp.frame = OrbisStats::flip_requests.load(std::memory_order_relaxed);
            ++reuse_lookups;
            const size_t slot = reuse_slot(reuse_key);
            const ReuseEntry* found = reuse_table[slot].key == reuse_key       ? &reuse_table[slot]
                                      : reuse_table[slot + 1].key == reuse_key ? &reuse_table[slot + 1]
                                                                               : nullptr;
            if (found) {
                const ReuseEntry& e = *found;
                const bool other_checks = e.epoch == stamp.epoch && e.page_sum == stamp.page_sum &&
                                          constant_ring->Position() - e.abs <= ConstantRing::Capacity / 4;
                const bool only_across = other_checks && e.submits != stamp.submits;
                const bool same_frame = e.frame == stamp.frame;
                const bool valid =
                    other_checks && (e.submits == stamp.submits || reuse_across == 1 ||
                                     (reuse_across == 2 && same_frame));
                across_valid += only_across;
                frame_valid += only_across && same_frame;
                if (valid && reuse_mode == 1) {
                    if (constant_ring->PinReuse(e.abs, alignment)) {
                        ++reuse_hits;
                        reuse_bytes += size;
                        out.push_back({index, static_cast<u32>(size),
                                       e.abs % ConstantRing::Capacity, address,
                                       static_cast<u32>(guest_size), true});
                        return;
                    }
                    ++reuse_pin_fail;
                } else if (valid && reuse_mode == 2) {
                    // Verify: the old ring bytes against the guest memory now (then copy anyway).
                    alignas(64) static thread_local u8 fresh[0x10000];
                    memory->CopySparseMemory(address, fresh, size);
                    ++reuse_checked;
                    across_checked += only_across;
                    const u8* old = constant_ring->Data(e.abs % ConstantRing::Capacity);
                    if (std::memcmp(old, fresh, size) != 0) {
                        ++reuse_mismatches;
                        across_mismatches += only_across;
                        frame_mismatches += only_across && same_frame;
                        static u32 printed = 0;
                        if (printed < 20) {
                            ++printed;
                            u32 first = 0;
                            while (first < size && old[first] == fresh[first]) ++first;
                            std::printf("Constant ring reuse MISMATCH addr=%#llx size=%llu first changed "
                                        "byte +%#x (copy %llu bytes ago)\n",
                                        static_cast<unsigned long long>(address),
                                        static_cast<unsigned long long>(size), first,
                                        static_cast<unsigned long long>(constant_ring->Position() - e.abs));
                            std::fflush(stdout);
                        }
                    }
                }
            }
        }
        const auto offset = constant_ring->Allocate(size, alignment);
        if (!offset) {
            ++ring_stats[RingFull];
            return;
        }
        ++ring_stats[RingCopied];
        ring_stats[RingBytes] += size;
        ++ring_stats[size <= 256 ? RingLe256 : size <= 1024 ? RingLe1K : size <= 4096 ? RingLe4K : RingLe16K];
        // Per-source accounting is a hash map insert per copy: only with ORBIS_RING_SOURCES=1
        // (it ran with every frame-stats run until 2026-11-09).
        static const bool ring_sources = [] {
            const char* env = std::getenv("ORBIS_RING_SOURCES");
            return env && env[0] == '1';
        }();
        if (ring_sources && OrbisStats::enabled && address && size && size <= 0x10000) {
            auto& e = ring_by_source[(address >> 4) << 16 | (size - 1)];
            ++e.first;
            e.second += size;
        }
        u8* dst = constant_ring->Data(*offset);
        if (source) {
            std::memcpy(dst, source, size);
            constant_ring->Flush(*offset, size);
        } else if (RingAsyncEnabled()) {
            // orbisport (2026-11-11, ORBIS_RING_ASYNC): the copy threads copy the guest bytes;
            // every submission waits for them (OrbisCopy::WaitAsync) before the GPU reads.
            OrbisCopy::QueueSharedCopy({&Rasterizer::RunRingCopy, this, address,
                                          reinterpret_cast<unsigned long long>(dst), size,
                                          *offset});
        } else {
            memory->CopySparseMemory(address, dst, size);
            constant_ring->Flush(*offset, size);
        }
        out.push_back({index, static_cast<u32>(size), *offset, address, static_cast<u32>(guest_size)});
        // ORBIS_MEMWATCH: a CPU -> GPU copy of guest bytes the shader reads (not via ObtainBuffer).
        memwatch_copy_to_gpu(address, size, MEMWATCH_UP_RING);
        memwatch_gpu_access(address, size, 0);
        if (reuse_key) {
            stamp.abs = constant_ring->LastAbsolute();
            stamp.key = reuse_key;
            const size_t slot = reuse_slot(reuse_key);
            // Same key, else the older of the two slots.
            ReuseEntry& a = reuse_table[slot];
            ReuseEntry& b = reuse_table[slot + 1];
            ReuseEntry& dst = a.key == reuse_key ? a : b.key == reuse_key ? b : (a.abs <= b.abs ? a : b);
            dst = stamp;
        }
    };
    for (u32 index = 0; index < stage.buffers.size(); ++index) {
        const auto& desc = stage.buffers[index];
        if (desc.IsSpecial()) {
            if (desc.buffer_type == Shader::BufferType::Flatbuf &&
                !stage.flattened_ud_buf.empty()) {
                copy(index, stage.flattened_ud_buf.data(), 0,
                     stage.flattened_ud_buf.size() * sizeof(u32));
            }
            continue;
        }
        const auto vsharp = prepared_stage ? prepared_stage->buffer_sharps[index]
                                           : desc.GetSharp(stage);
        const VAddr address = vsharp.base_address;
        if (address == 0 || vsharp.GetSize() == 0) {
            continue;
        }
        const u64 size = memory->ClampRangeSize(address, vsharp.GetSize());
        if (desc.is_written) {
            NotePendingGpuWrite(address, size);
            // Only small outputs: the awaited value (inFamous' culling count: a 48-byte binding) shares
            // its page with other shaders' larger outputs, which matched ~3,100 times per 5 s at the
            // menu (run 140137). ORBIS_FLUSH_AWAITED_MAXBYTES (default 256).
            static const u64 awaited_max = [] {
                const char* env = std::getenv("ORBIS_FLUSH_AWAITED_MAXBYTES");
                return env && env[0] ? std::strtoull(env, nullptr, 0) : 256ull;
            }();
            if (VideoCore::BufferCache::FlushAwaitedEnabled() && size <= awaited_max &&
                VideoCore::BufferCache::IsAwaitedRange(address, size)) {
                awaited_write = true;
                ++awaited_matches;
                static u32 logged = 0;
                if (logged < 40) {
                    ++logged;
                    std::printf("Awaited-writer match: binding %#llx size %llu, shader %016llx (sw stage %u)\n",
                                static_cast<unsigned long long>(address),
                                static_cast<unsigned long long>(size),
                                static_cast<unsigned long long>(stage.pgm_hash),
                                static_cast<u32>(stage.sw_stage));
                }
            }
            continue;
        }
        // The stream path of BufferCache::ObtainBuffer, taken here: small, read-only, not
        // written by the GPU (now or by work still queued for the recording thread).
        if (size == 0 || size > VideoCore::BufferCache::STREAM_THRESHOLD) {
            ++ring_stats[SkipLarge];
            continue;
        }
        if (buffer_cache.IsRegionGpuModified(address, size)) {
            ++ring_stats[SkipGpu];
            continue;
        }
        if (PendingWriteOverlaps(address, size)) {
            ++ring_stats[SkipPending];
            continue;
        }
        // orbisport (2026-11-11, ORBIS_CBUF_EXTENT, default on): only the bytes the shader reads
        // (BufferResource::const_read_end: every access a scalar constant load at a fixed index).
        // TLOU street: 3.5M copies, 8.8 GiB per 5 s on the GPU command thread, ~34% of it; copies
        // over 4 KiB were 0.8M of them but most of the bytes. The skip decisions above stay on the
        // V#'s whole range (no work moves between the two threads).
        static const bool trim = [] {
            const char* env = std::getenv("ORBIS_CBUF_EXTENT");
            const bool on = !(env && env[0] == '0');
            std::printf("GPU: constant copies %s (ORBIS_CBUF_EXTENT)\n",
                        on ? "cut to the shader's read extent" : "of the whole buffer");
            std::fflush(stdout);
            return on;
        }();
        u64 copy_size = size;
        if (trim && desc.const_read_end != 0) {
            const u64 extent = (u64(desc.const_read_end) + 15) & ~u64(15);
            if (extent < size) {
                copy_size = extent;
                ++ring_stats[RingTrimmed];
                ring_stats[RingTrimSaved] += size - extent;
            }
        }
        copy(index, nullptr, address, copy_size, size);
    }
}

void Rasterizer::PostDraw(const Pipeline* pipeline, const PreparedDraw* used_prepared,
                          bool is_indexed, u32 index_offset, const AmdGpu::ComputeProgram* cs,
                          const IndirectDraw* indirect) {
    auto& dirty = liverpool->pipe_dirty;
    if (!pipe_synced) {
        // Stage B has not run yet: its register copy starts as this one.
        pipe_regs = liverpool->regs;
        pipe_sent_regs = liverpool->regs;
        dirty.Clear();
        pipe_synced = true;
    }
    std::array<u16, AmdGpu::RegDirty::NumBlocks> blocks;
    u32 num_blocks = 0;
#ifdef __GLIBCXX__
    for (size_t block = dirty.blocks._Find_first(); block < dirty.blocks.size();
         block = dirty.blocks._Find_next(block)) {
        blocks[num_blocks++] = static_cast<u16>(block);
    }
#else
    dirty.ForEachSet([&](u32 block) { blocks[num_blocks++] = static_cast<u16>(block); });
#endif
    // ORBIS_REG_BLOCK_DEDUP (default on with ORBIS_OPTIMISED_PM=1; =0 off): games often rewrite
    // registers with unchanged values before draws. pipe_sent_regs mirrors stage B's register copy
    // exactly so unchanged dirty blocks are omitted from the packet.
    static const bool block_dedup = [] {
        const bool on = Common::OptimisedPmFeature("ORBIS_REG_BLOCK_DEDUP");
        std::printf("GPU: unchanged register blocks not sent to the recording thread %s "
                    "(ORBIS_REG_BLOCK_DEDUP)\n",
                    on ? "on" : "off");
        return on;
    }();
    if (block_dedup) {
        static u64 dirty_blocks = 0, sent_blocks = 0, dedup_calls = 0;
        dirty_blocks += num_blocks;
        u32* shadow = pipe_sent_regs.reg_array.data();
        const u32* current = liverpool->regs.reg_array.data();
        constexpr u32 words = AmdGpu::RegDirty::BlockWords;
        if (dirty.reset) {
            pipe_sent_regs.SetDefaults();
            for (u32 i = 0; i < num_blocks; ++i) {
                const u32 at = blocks[i] * words;
                std::memcpy(shadow + at, current + at, words * sizeof(u32));
            }
        } else {
            u32 kept = 0;
            for (u32 i = 0; i < num_blocks; ++i) {
                const u32 at = blocks[i] * words;
                if (std::memcmp(shadow + at, current + at, words * sizeof(u32)) != 0) {
                    std::memcpy(shadow + at, current + at, words * sizeof(u32));
                    blocks[kept++] = blocks[i];
                }
            }
            num_blocks = kept;
        }
        sent_blocks += num_blocks;
        if (OrbisStats::enabled && (++dedup_calls & 0x3FFFF) == 0) {
            std::printf("Register blocks (last 262144 draws/dispatches): %llu dirty, %llu sent "
                        "(%.1f%% unchanged, not sent)\n",
                        (unsigned long long)dirty_blocks, (unsigned long long)sent_blocks,
                        dirty_blocks ? 100.0 * double(dirty_blocks - sent_blocks) / double(dirty_blocks)
                                     : 0.0);
            std::fflush(stdout);
            dirty_blocks = sent_blocks = 0;
        }
    }
    const auto stages =
        pipeline ? pipeline->GetStages() : std::span<const Shader::Info* const>{};
    // Constants: copied here into the ring, the recording thread only binds them.
    thread_local std::array<boost::container::static_vector<RingBinding, Shader::NUM_BUFFERS>,
                            Shader::MaxStageTypes>
        rings;
    u32 num_stages = 0;
    u32 size = sizeof(DrawPacket) + AlignPacket(num_blocks * sizeof(u16)) +
               num_blocks * AmdGpu::RegDirty::BlockWords * sizeof(u32);
    for (const auto* stage : stages) {
        if (stage) {
            auto& ring = rings[num_stages];
            ring.clear();
            if (constant_ring && !OrbisToggle::Disabled(OrbisToggle::ConstantRing)) {
                StageAProf::Scope ring_scope(cs ? StageAProf::DispatchRing : StageAProf::DrawRing);
                CollectRingBindings(*stage, used_prepared, ring);
            }
            ++num_stages;
            size += sizeof(PacketStage) +
                    AlignPacket(u32(stage->user_data.size() + stage->flattened_ud_buf.size()) *
                                sizeof(u32)) +
                    u32(ring.size() * sizeof(RingBinding));
        }
    }

    if (DrawCoalesceEnabled() && pipeline && !cs && !indirect) {
        const auto& regs = liverpool->regs;
        const bool is_display_pass = regs.color_buffers[0] &&
                                     FrameCapture::IsDisplayBuffer(regs.color_buffers[0].Address());
        const bool can_coalesce = !is_display_pass &&
                                  !dirty.reset &&
                                  batch_builder.active &&
                                  batch_builder.pipeline == pipeline &&
                                  batch_builder.num_draws < DrawCoalesceMax() &&
                                  std::memcmp(&batch_builder.cb_extent, &liverpool->last_cb_extent,
                                              sizeof(batch_builder.cb_extent)) == 0 &&
                                  batch_builder.db_extent.raw == liverpool->last_db_extent.raw;
        if (batch_builder.active && !can_coalesce) {
            FlushDrawBatch();
        }
        if (!is_display_pass && !dirty.reset) {
            if (!batch_builder.active) {
                batch_builder.active = true;
                batch_builder.pipeline = pipeline;
                batch_builder.cb_extent = liverpool->last_cb_extent;
                batch_builder.db_extent = liverpool->last_db_extent;
                batch_builder.num_draws = 0;
                batch_builder.last_ring_end = 0;
                batch_builder.buffer.clear();
            }

            u32 sub_size = sizeof(SubDrawItem) + AlignPacket(num_blocks * sizeof(u16)) +
                           num_blocks * AmdGpu::RegDirty::BlockWords * sizeof(u32);
            u32 s_idx = 0;
            for (const auto* stage : stages) {
                if (stage) {
                    const auto& ring = rings[s_idx++];
                    sub_size += sizeof(PacketStage) +
                                AlignPacket(u32(stage->user_data.size() + stage->flattened_ud_buf.size()) *
                                            sizeof(u32)) +
                                u32(ring.size() * sizeof(RingBinding));
                }
            }

            const size_t old_size = batch_builder.buffer.size();
            batch_builder.buffer.resize(old_size + sub_size);
            u8* out_sub = batch_builder.buffer.data() + old_size;

            const u64 ring_pos = constant_ring ? constant_ring->Position() : 0;
            auto& sub = *reinterpret_cast<SubDrawItem*>(out_sub);
            sub.prepared = used_prepared;
            sub.index_offset = index_offset;
            sub.is_indexed = is_indexed ? 1 : 0;
            sub.regs_reset = 0;
            sub.num_blocks = static_cast<u16>(num_blocks);
            sub.num_stages = num_stages;
            sub.pad = 0;
            sub.ring_end = ring_pos;
            out_sub += sizeof(SubDrawItem);

            std::memcpy(out_sub, blocks.data(), num_blocks * sizeof(u16));
            out_sub += AlignPacket(num_blocks * sizeof(u16));
            for (u32 i = 0; i < num_blocks; ++i) {
                std::memcpy(out_sub,
                            liverpool->regs.reg_array.data() + blocks[i] * AmdGpu::RegDirty::BlockWords,
                            AmdGpu::RegDirty::BlockWords * sizeof(u32));
                out_sub += AmdGpu::RegDirty::BlockWords * sizeof(u32);
            }

            u32 stage_index = 0;
            for (const auto* stage : stages) {
                if (!stage) {
                    continue;
                }
                const auto& ring = rings[stage_index++];
                auto& header = *reinterpret_cast<PacketStage*>(out_sub);
                header = {stage,
                          stage->pgm_base,
                          static_cast<u32>(stage->user_data.size()),
                          static_cast<u32>(stage->flattened_ud_buf.size()),
                          static_cast<u32>(ring.size()),
                          0};
                out_sub += sizeof(PacketStage);
                std::memcpy(out_sub, ring.data(), ring.size() * sizeof(RingBinding));
                out_sub += ring.size() * sizeof(RingBinding);
                std::memcpy(out_sub, stage->user_data.data(), stage->user_data.size_bytes());
                std::memcpy(out_sub + stage->user_data.size_bytes(), stage->flattened_ud_buf.data(),
                            stage->flattened_ud_buf.size() * sizeof(u32));
                out_sub += AlignPacket(u32(stage->user_data.size() + stage->flattened_ud_buf.size()) *
                                       sizeof(u32));
            }

            dirty.Clear();
            batch_builder.num_draws++;
            batch_builder.last_ring_end = ring_pos;

            if (batch_builder.num_draws >= DrawCoalesceMax()) {
                FlushDrawBatch();
            }
            PrintPipeStats();
            return;
        }
    } else {
        if (batch_builder.active) {
            FlushDrawBatch();
        }
    }

    if (cs) {
        size += AlignPacket(sizeof(AmdGpu::ComputeProgram));
    }
    if (indirect) {
        size += AlignPacket(sizeof(IndirectDraw));
    }
    const u32 interval = VerifyInterval();
    const bool verify = interval && (draw_pipe->packets % interval) == 0;
    if (verify) {
        size += sizeof(AmdGpu::Regs);
    }

    u8* out = draw_pipe->Begin(size);
    u8* const start = out;
    auto& packet = *reinterpret_cast<DrawPacket*>(out);
    packet.kind = cs         ? (indirect ? PacketKind::IndirectDispatch : PacketKind::Dispatch)
                  : indirect ? PacketKind::Indirect
                  : pipeline ? PacketKind::Draw
                             : PacketKind::Special;
    packet.pipeline = pipeline;
    packet.prepared = used_prepared;
    packet.index_offset = index_offset;
    packet.is_indexed = is_indexed;
    packet.regs_reset = dirty.reset;
    packet.num_blocks = static_cast<u16>(num_blocks);
    packet.num_stages = num_stages;
    packet.verify = verify;
    packet.cb_extent = liverpool->last_cb_extent;
    packet.db_extent = liverpool->last_db_extent;
    packet.ring_end = constant_ring ? constant_ring->Position() : 0;
    out += sizeof(DrawPacket);
    std::memcpy(out, blocks.data(), num_blocks * sizeof(u16));
    out += AlignPacket(num_blocks * sizeof(u16));
    for (u32 i = 0; i < num_blocks; ++i) {
        std::memcpy(out,
                    liverpool->regs.reg_array.data() + blocks[i] * AmdGpu::RegDirty::BlockWords,
                    AmdGpu::RegDirty::BlockWords * sizeof(u32));
        out += AmdGpu::RegDirty::BlockWords * sizeof(u32);
    }
    u32 stage_index = 0;
    for (const auto* stage : stages) {
        if (!stage) {
            continue;
        }
        const auto& ring = rings[stage_index++];
        auto& header = *reinterpret_cast<PacketStage*>(out);
        header = {stage,
                  stage->pgm_base,
                  static_cast<u32>(stage->user_data.size()),
                  static_cast<u32>(stage->flattened_ud_buf.size()),
                  static_cast<u32>(ring.size()),
                  0};
        out += sizeof(PacketStage);
        std::memcpy(out, ring.data(), ring.size() * sizeof(RingBinding));
        out += ring.size() * sizeof(RingBinding);
        std::memcpy(out, stage->user_data.data(), stage->user_data.size_bytes());
        std::memcpy(out + stage->user_data.size_bytes(), stage->flattened_ud_buf.data(),
                    stage->flattened_ud_buf.size() * sizeof(u32));
        out += AlignPacket(u32(stage->user_data.size() + stage->flattened_ud_buf.size()) *
                           sizeof(u32));
    }
    if (cs) {
        std::memcpy(out, cs, sizeof(AmdGpu::ComputeProgram));
        out += AlignPacket(sizeof(AmdGpu::ComputeProgram));
    }
    if (indirect) {
        std::memcpy(out, indirect, sizeof(IndirectDraw));
        out += AlignPacket(sizeof(IndirectDraw));
    }
    if (verify) {
        std::memcpy(out, &liverpool->regs, sizeof(AmdGpu::Regs));
        out += sizeof(AmdGpu::Regs);
    }
    dirty.Clear();
    draw_pipe->Commit(static_cast<u32>(out - start));
    PrintPipeStats();
}

void Rasterizer::FlushDrawBatch() {
    if (!batch_builder.active || batch_builder.num_draws == 0) {
        batch_builder.active = false;
        return;
    }
    if (!draw_pipe) {
        batch_builder.active = false;
        batch_builder.pipeline = nullptr;
        batch_builder.num_draws = 0;
        batch_builder.buffer.clear();
        return;
    }
    const u32 total_size = sizeof(DrawBatchHeader) + static_cast<u32>(batch_builder.buffer.size());
    u8* out = draw_pipe->Begin(total_size);
    auto& header = *reinterpret_cast<DrawBatchHeader*>(out);
    header.kind = PacketKind::DrawBatch;
    header.num_draws = batch_builder.num_draws;
    header.pipeline = batch_builder.pipeline;
    header.cb_extent = batch_builder.cb_extent;
    header.db_extent = batch_builder.db_extent;
    header.ring_end = batch_builder.last_ring_end;
    std::memcpy(out + sizeof(DrawBatchHeader), batch_builder.buffer.data(), batch_builder.buffer.size());
    draw_pipe->Commit(total_size);

    coalesced_batches++;
    coalesced_draws += batch_builder.num_draws;

    batch_builder.active = false;
    batch_builder.pipeline = nullptr;
    batch_builder.num_draws = 0;
    batch_builder.buffer.clear();
}

void Rasterizer::RunDrawBatch(const u8* data, u32 size) {
    const auto& batch_header = *reinterpret_cast<const DrawBatchHeader*>(data);
    const auto* pipeline = static_cast<const GraphicsPipeline*>(batch_header.pipeline);
    const u32 num_draws = batch_header.num_draws;
    const u8* in = data + sizeof(DrawBatchHeader);

    pipe_cb_extent = batch_header.cb_extent;
    pipe_db_extent = batch_header.db_extent;

    for (u32 d = 0; d < num_draws; ++d) {
        const auto& sub = *reinterpret_cast<const SubDrawItem*>(in);
        in += sizeof(SubDrawItem);

        // Prefetch prepared draw state for coalesced draws (matching RunDrawPacket) while the
        // register blocks are copied, avoiding stalls on cross-core worker writes.
        static const bool prefetch_prepared = [] {
            // Coalesced draws: part of the ORBIS_OPTIMISED_PM set (single draws: always).
            return Common::OptimisedPmFeature("ORBIS_PREFETCH_PREPARED");
        }();
        if (prefetch_prepared && sub.prepared) {
            const auto* stages = reinterpret_cast<const char*>(sub.prepared->stages.data());
            for (size_t at = 0; at < sizeof(sub.prepared->stages); at += 64) {
                __builtin_prefetch(stages + at, 0, 3);
            }
            const auto* vertex = reinterpret_cast<const char*>(&sub.prepared->vertex);
            __builtin_prefetch(vertex, 0, 3);
            __builtin_prefetch(vertex + 64, 0, 3);
        }

        const auto* blocks = reinterpret_cast<const u16*>(in);
        in += AlignPacket(sub.num_blocks * sizeof(u16));
        auto& regs = pipe_regs;
        if (sub.regs_reset) {
            regs.SetDefaults();
        }
        for (u32 i = 0; i < sub.num_blocks; ++i) {
            std::memcpy(regs.reg_array.data() + blocks[i] * AmdGpu::RegDirty::BlockWords, in,
                        AmdGpu::RegDirty::BlockWords * sizeof(u32));
            in += AmdGpu::RegDirty::BlockWords * sizeof(u32);
        }

        ASSERT(sub.num_stages <= Shader::Info::MaxUdSnapshots);
        for (u32 i = 0; i < sub.num_stages; ++i) {
            const auto& stage = *reinterpret_cast<const PacketStage*>(in);
            in += sizeof(PacketStage);
            ring_stages[i] = {stage.info, reinterpret_cast<const RingBinding*>(in), stage.num_ring};
            in += stage.num_ring * sizeof(RingBinding);
            const auto* words = reinterpret_cast<const u32*>(in);
            Shader::Info::ud_snapshots[i] = {stage.info, words, stage.ud_size, words + stage.ud_size,
                                             stage.flat_size, stage.pgm_base,
                                             stage.info ? stage.info->srt_fallback : false};
            in += AlignPacket((stage.ud_size + stage.flat_size) * sizeof(u32));
        }
        Shader::Info::num_ud_snapshots = sub.num_stages;
        num_ring_stages = sub.num_stages;
        stage_regs = &regs;

        DrawRecord(pipeline, sub.prepared, sub.is_indexed != 0, sub.index_offset);
    }

    Shader::Info::num_ud_snapshots = 0;
    num_ring_stages = 0;
    if (constant_ring) {
        constant_ring->Stamp(batch_header.ring_end);
    }
    scheduler.KickRecording();
}

void Rasterizer::RetireSubmission() {
    if (OnStageA()) {
        FlushDrawBatch();
    }
    if (!draw_pipe || !OnStageA()) {
        return;
    }
    while (!pipe_keepalive.empty() && draw_pipe->Reached(pipe_keepalive.front().first)) {
        pipe_keepalive.pop_front();
    }
    if (!draw_pipe->Idle()) {
        pipe_keepalive.emplace_back(draw_pipe->Head(), draw_prep->KeepCurrent());
    }
}

void Rasterizer::PollReadbackPrefetches() {
    // This submission's small writes the game reads back (counts, results): copy them right
    // behind their writers, so they are in memory before the frame's end-of-pipe label.
    if (buffer_cache.ReadbackPrefetchMode() < 3 && buffer_cache.PendingPrefetches()) {
        static const u8 no_data = 0;
        RunInOrder([](Rasterizer& self, const u8*) { self.buffer_cache.IssueReadbackPrefetches(false); },
                   &no_data, 0);
    }
    if (buffer_cache.TakePrefetchApply()) {
        static const u8 no_data = 0;
        RunInOrder([](Rasterizer& self, const u8*) { self.buffer_cache.ApplyFinishedPrefetches(); },
                   &no_data, 0);
    }
}

bool Rasterizer::RunInOrder(OrderedTask task, const void* data, u32 size, u64 toggle) {
    if (OnStageA()) {
        FlushDrawBatch();
    }
    if (!UseDrawPipe() || OrbisToggle::Disabled(toggle)) {
        DrainDrawPipe(DrawPipe::ReasonRasterizer);
        task(*this, static_cast<const u8*>(data));
        return false;
    }
    const u32 total = sizeof(TaskPacket) + AlignPacket(size);
    u8* out = draw_pipe->Begin(total);
    *reinterpret_cast<TaskPacket*>(out) = {PacketKind::Task, size, task};
    std::memcpy(out + sizeof(TaskPacket), data, size);
    draw_pipe->Commit(total);
    return true;
}

void Rasterizer::RunDrawPacket(void* context, const u8* data, u32 size) {
    auto& self = *static_cast<Rasterizer*>(context);
    if (*reinterpret_cast<const PacketKind*>(data) == PacketKind::Task) {
        const auto& task = *reinterpret_cast<const TaskPacket*>(data);
        task.task(self, data + sizeof(TaskPacket));
        return;
    }
    if (*reinterpret_cast<const PacketKind*>(data) == PacketKind::DrawBatch) {
        self.RunDrawBatch(data, size);
        return;
    }
    const auto& packet = *reinterpret_cast<const DrawPacket*>(data);
    // orbisport (2026-11-11): the prepared draw was written by a preparation worker on another
    // core; its first reads (FindPreparedStage, prepared->vertex in ResolveVertexBuffers) missed
    // the cache, ~4.5% of this thread in inFamous. Start loading its stage records and vertex
    // inputs now, while the register blocks below are copied. ORBIS_PREFETCH_PREPARED=0: off.
    static const bool prefetch_prepared = [] {
        const char* env = std::getenv("ORBIS_PREFETCH_PREPARED");
        return !(env && env[0] == '0');
    }();
    if (prefetch_prepared && packet.kind == PacketKind::Draw && packet.prepared) {
        const auto* stages = reinterpret_cast<const char*>(packet.prepared->stages.data());
        for (size_t at = 0; at < sizeof(packet.prepared->stages); at += 64) {
            __builtin_prefetch(stages + at, 0, 3);
        }
        const auto* vertex = reinterpret_cast<const char*>(&packet.prepared->vertex);
        __builtin_prefetch(vertex, 0, 3);
        __builtin_prefetch(vertex + 64, 0, 3);
    }
    const u8* in = data + sizeof(DrawPacket);
    const auto* blocks = reinterpret_cast<const u16*>(in);
    in += AlignPacket(packet.num_blocks * sizeof(u16));
    auto& regs = self.pipe_regs;
    if (packet.regs_reset) {
        regs.SetDefaults();
    }
    for (u32 i = 0; i < packet.num_blocks; ++i) {
        std::memcpy(regs.reg_array.data() + blocks[i] * AmdGpu::RegDirty::BlockWords, in,
                    AmdGpu::RegDirty::BlockWords * sizeof(u32));
        in += AmdGpu::RegDirty::BlockWords * sizeof(u32);
    }
    ASSERT(packet.num_stages <= Shader::Info::MaxUdSnapshots);
    for (u32 i = 0; i < packet.num_stages; ++i) {
        const auto& stage = *reinterpret_cast<const PacketStage*>(in);
        in += sizeof(PacketStage);
        self.ring_stages[i] = {stage.info, reinterpret_cast<const RingBinding*>(in),
                               stage.num_ring};
        in += stage.num_ring * sizeof(RingBinding);
        const auto* words = reinterpret_cast<const u32*>(in);
        Shader::Info::ud_snapshots[i] = {stage.info, words, stage.ud_size, words + stage.ud_size,
                                         stage.flat_size, stage.pgm_base, stage.info ? stage.info->srt_fallback : false};
        in += AlignPacket((stage.ud_size + stage.flat_size) * sizeof(u32));
    }
    Shader::Info::num_ud_snapshots = packet.num_stages;
    self.num_ring_stages = packet.num_stages;
    const AmdGpu::ComputeProgram* cs = nullptr;
    if (packet.kind == PacketKind::Dispatch || packet.kind == PacketKind::IndirectDispatch) {
        cs = reinterpret_cast<const AmdGpu::ComputeProgram*>(in);
        in += AlignPacket(sizeof(AmdGpu::ComputeProgram));
    }
    const IndirectDraw* indirect = nullptr;
    if (packet.kind == PacketKind::Indirect || packet.kind == PacketKind::IndirectDispatch) {
        indirect = reinterpret_cast<const IndirectDraw*>(in);
        in += AlignPacket(sizeof(IndirectDraw));
    }
    if (packet.verify) {
        // The resource tables the GPU thread walked must read the same now: else a write
        // still queued here (WriteData, DMA) changed them after that thread read them.
        static u32 flat_reports = 0;
        for (u32 i = 0; i < packet.num_stages && flat_reports < 32; ++i) {
            const auto& snapshot = Shader::Info::ud_snapshots[i];
            const auto& srt = snapshot.info->srt_info;
            // Stages the pipeline selection did not refresh (no user data) keep their tables.
            if (!srt.walker_func || snapshot.flat_size == 0 || snapshot.user_data_size == 0) {
                continue;
            }
            std::vector<u32> flat(snapshot.flat_size);
            std::memcpy(flat.data(), snapshot.user_data,
                        std::min(snapshot.user_data_size, snapshot.flat_size) * sizeof(u32));
            // Pointers in the tables may be stale by now: a fault only skips the check.
            sigjmp_buf recover;
            if (sigsetjmp(recover, 0)) {
                runtime_fault_recover = nullptr;
                continue;
            }
            runtime_fault_recover = &recover;
            srt.walker_func(snapshot.user_data, flat.data());
            runtime_fault_recover = nullptr;
            if (std::memcmp(flat.data(), snapshot.flat, snapshot.flat_size * sizeof(u32)) != 0) {
                u32 first = 0, count = 0;
                for (u32 w = 0; w < snapshot.flat_size; ++w) {
                    if (flat[w] != snapshot.flat[w]) {
                        first = count++ ? first : w;
                    }
                }
                std::printf("Draw pipe: resource tables of shader %016llx changed after the GPU "
                            "thread read them (%u of %u words, first %u: %#x -> %#x, user data "
                            "%u words)\n",
                            static_cast<unsigned long long>(snapshot.info->pgm_hash), count,
                            snapshot.flat_size, first, snapshot.flat[first], flat[first],
                            snapshot.user_data_size);
                ++flat_reports;
            }
        }
        const auto* live = reinterpret_cast<const AmdGpu::Regs*>(in);
        in += sizeof(AmdGpu::Regs);
        static u32 reports = 0;
        for (u32 block = 0; block < AmdGpu::RegDirty::NumBlocks && reports < 32; ++block) {
            const u32 at = block * AmdGpu::RegDirty::BlockWords;
            if (std::memcmp(regs.reg_array.data() + at, live->reg_array.data() + at,
                            AmdGpu::RegDirty::BlockWords * sizeof(u32)) != 0) {
                for (u32 w = at; w < at + AmdGpu::RegDirty::BlockWords; ++w) {
                    if (regs.reg_array[w] != live->reg_array[w]) {
                        std::printf("Draw pipe: register copy differs at word %#x (%#x vs %#x)\n",
                                    w, regs.reg_array[w], live->reg_array[w]);
                        ++reports;
                        break;
                    }
                }
            }
        }
    }
    ASSERT(static_cast<u32>(in - data) == size);
    stage_regs = &regs;
    self.pipe_cb_extent = packet.cb_extent;
    self.pipe_db_extent = packet.db_extent;
    if (packet.kind == PacketKind::Special) {
        // A draw FilterDraw handles (fast clear elimination, resolve, depth copy, skip).
        FrameCapture::Poll();
        self.scheduler.PopPendingOperations();
        self.FilterDraw();
    } else if (cs) {
        stage_cs = cs;
        const auto* pipeline = static_cast<const ComputePipeline*>(packet.pipeline);
        if (indirect) {
            self.DispatchIndirectRecord(pipeline, indirect->args, indirect->stride);
        } else {
            self.DispatchRecord(pipeline);
        }
        stage_cs = nullptr;
    } else if (indirect) {
        self.DrawIndirectRecord(static_cast<const GraphicsPipeline*>(packet.pipeline),
                                packet.is_indexed, *indirect);
    } else {
        self.DrawRecord(static_cast<const GraphicsPipeline*>(packet.pipeline), packet.prepared,
                        packet.is_indexed, packet.index_offset);
    }
    Shader::Info::num_ud_snapshots = 0;
    self.num_ring_stages = 0;
    if (self.constant_ring) {
        self.constant_ring->Stamp(packet.ring_end);
    }
}

void Rasterizer::PrintPipeStats() {
    static const bool stats = std::getenv("ORBIS_FRAME_STATS") != nullptr;
    if (!stats || (draw_pipe->packets & 1023) != 0) {
        return;
    }
    static auto window = std::chrono::steady_clock::now();
    static u64 last_packets = 0, last_drains = 0, last_drain_cycles = 0, last_busy = 0;
    static u64 last_batches = 0, last_coalesced_draws = 0;
    static u64 last_tsc = __rdtsc();
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - window).count();
    if (seconds < 5.0) {
        return;
    }
    const u64 tsc = __rdtsc();
    const double cycles = double(tsc - last_tsc);
    const u64 busy = draw_pipe->busy_cycles.load(std::memory_order_relaxed);
    std::printf("Draw pipe: %.0f draws/s pipelined, %.0f drains/s that waited, stage A waited "
                "%.1f%%, stage B busy %.1f%%\n",
                (draw_pipe->packets - last_packets) / seconds,
                (draw_pipe->drains - last_drains) / seconds,
                100.0 * (draw_pipe->drain_cycles - last_drain_cycles) / cycles,
                100.0 * (busy - last_busy) / cycles);
    const u64 cur_batches = coalesced_batches.load(std::memory_order_relaxed);
    const u64 cur_coalesced_draws = coalesced_draws.load(std::memory_order_relaxed);
    if (cur_coalesced_draws > last_coalesced_draws) {
        std::printf("  draw batching: %.0f batches/s, %.0f coalesced draws/s (avg %.1f draws/batch)\n",
                    (cur_batches - last_batches) / seconds,
                    (cur_coalesced_draws - last_coalesced_draws) / seconds,
                    double(cur_coalesced_draws - last_coalesced_draws) /
                        std::max<double>(1.0, double(cur_batches - last_batches)));
    }
    std::printf("  drains by reason/s:");
    for (u32 r = 0; r < DrawPipe::NumReasons; ++r) {
        if (const u64 n = draw_pipe->drains_by_reason[r]) {
            static constexpr const char* names[] = {"ConstRam", "commands", "compute",
                                                    "submission end", "draw", "rasterizer"};
            const double share = 100.0 * draw_pipe->cycles_by_reason[r] / cycles;
            draw_pipe->cycles_by_reason[r] = 0;
            if (r < 256) {
                std::printf(" %s=%.0f (%.1f%%)",
                            magic_enum::enum_name(AmdGpu::PM4ItOpcode(r)).data(), n / seconds,
                            share);
            } else {
                std::printf(" %s=%.0f (%.1f%%)", names[r - 256], n / seconds, share);
            }
        }
    }
    std::printf("\n  stage A waits over 0.5%%:");
    for (const auto& [function, lines] : drain_sites) {
        for (const auto& [line, waited] : lines) {
            if (waited * 200 > cycles) {
                std::printf(" %s:%u %.1f%%", function, line, 100.0 * waited / cycles);
            }
        }
    }
    std::printf("\n");
    drain_sites.clear();
    draw_pipe->drains_by_reason = {};
    window = now;
    last_tsc = tsc;
    last_packets = draw_pipe->packets;
    last_drains = draw_pipe->drains;
    last_drain_cycles = draw_pipe->drain_cycles;
    last_busy = busy;
    last_batches = cur_batches;
    last_coalesced_draws = cur_coalesced_draws;
}

bool Rasterizer::FilterDrawPasses() const {
    // FilterDraw's checks without its side effects: false when it would skip the draw or run
    // a pass of its own (fast clear elimination, resolve, depth/stencil copy).
    const auto& regs = Regs();
    using Mode = AmdGpu::ColorControl::OperationMode;
    const auto mode = regs.color_control.mode;
    if (mode == Mode::EliminateFastClear || mode == Mode::FmaskDecompress ||
        mode == Mode::Resolve || regs.primitive_type == AmdGpu::PrimitiveType::None) {
        return false;
    }
    const bool depth_copy =
        regs.depth_render_override.force_z_dirty && regs.depth_render_override.force_z_valid &&
        regs.depth_buffer.DepthValid() && regs.depth_buffer.DepthWriteValid() &&
        regs.depth_buffer.DepthAddress() != regs.depth_buffer.DepthWriteAddress();
    const bool stencil_copy =
        regs.depth_render_override.force_stencil_dirty &&
        regs.depth_render_override.force_stencil_valid && regs.depth_buffer.StencilValid() &&
        regs.depth_buffer.StencilWriteValid() &&
        regs.depth_buffer.StencilAddress() != regs.depth_buffer.StencilWriteAddress();
    return !(mode == Mode::Disable && (depth_copy || stencil_copy));
}

void Rasterizer::Draw(bool is_indexed, u32 index_offset, const PreparedDraw* prepared) {
    RENDERER_TRACE;
    OrbisStats::draws.fetch_add(1, std::memory_order_relaxed);
    StageAProf::Scope stage_a_scope(StageAProf::DrawSelect);
    if (StageAProf::On() && StageAProf::on_thread) {
        ++StageAProf::draws;
    }

    // spartanport: with the draw pipeline this thread only selects the pipeline and hands the draw
    // to the recording thread (DrawRecord there); draws FilterDraw handles itself run here.
    const bool pipelined = UseDrawPipe();
    if (pipelined && !FilterDrawPasses() &&
        !OrbisToggle::Disabled(OrbisToggle::PipelinedMemoryWrites)) {
        FlushDrawBatch();
        PostDraw(nullptr, nullptr, false, 0);
        return;
    }
    if (!pipelined || !FilterDrawPasses()) {
        FlushDrawBatch();
        DrainDrawPipe(DrawPipe::ReasonDraw);
        FrameCapture::Poll();
        scheduler.PopPendingOperations();
        if (!FilterDraw()) {
            return;
        }
    }
    if (WhatIfNoDrawPacket()) {
        return;
    }
    const u64 select_start = DrawRecProf::On() ? __rdtsc() : 0;
    const GraphicsPipeline* pipeline = pipeline_cache.GetGraphicsPipeline({}, prepared);
    if (select_start) {
        DrawRecProf::select_cycles.fetch_add(__rdtsc() - select_start, std::memory_order_relaxed);
        DrawRecProf::select_count.fetch_add(1, std::memory_order_relaxed);
    }
    const PreparedDraw* used_prepared = pipeline_cache.UsedPrepared();
    if (prepared) {
        // orbisport (2026-11-05): "used" now means the prepared selection was taken; misses are
        // counted by reason (TLOU: 15-45% used in gameplay, the rest re-selected on this thread).
        draw_prep->Count(used_prepared ? RejectNone : pipeline_cache.LastPreparedReject());
    }
    if (!pipeline) {
        return;
    }
    StageAProf::Enter(StageAProf::DrawPacket);
    if (pipelined && FilterDrawPasses()) {
        PostDraw(pipeline, used_prepared, is_indexed, index_offset);
        return;
    }
    FlushDrawBatch();
    DrawRecord(pipeline, used_prepared, is_indexed, index_offset);
}

void Rasterizer::DiagPassBoundary(bool force) {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_DIAG_IMAGES");
        return env && *env == '1';
    }();
    if (!enabled) {
        return;
    }
    const auto& regs = Regs();
    std::array<VAddr, 8> addresses{};
    for (u32 cb = 0; cb < addresses.size(); ++cb) {
        if (regs.color_buffers[cb]) {
            addresses[cb] = regs.color_buffers[cb].Address();
        }
    }
    if (!force && addresses == diag_addresses) {
        return;
    }
    if (FrameCapture::IsRecording() && !diag_targets.empty()) {
        char tag[16];
        std::snprintf(tag, sizeof(tag), "p%03u", diag_pass++);
        const auto targets = diag_targets;
        for (const auto image_id : targets) {
            texture_cache.DiagDumpImage(image_id, tag);
        }
    }
    diag_targets.clear();
    diag_addresses = force ? std::array<VAddr, 8>{} : addresses;
}

namespace {
struct DrawHistoKey {
    u64 vs_hash;
    u64 ps_hash;
    VAddr rt_addr;
    u32 rt_format;
    bool operator<(const DrawHistoKey& o) const {
        return std::tie(vs_hash, ps_hash, rt_addr, rt_format) <
               std::tie(o.vs_hash, o.ps_hash, o.rt_addr, o.rt_format);
    }
};

static std::map<DrawHistoKey, u64> s_draw_histo;
static u64 s_histo_draws_window = 0;
static u64 s_histo_frames_window = 0;
static u64 s_passes_window_start = 0;
static auto s_last_histo_report = std::chrono::steady_clock::now();

static void RecordDrawForHisto(const GraphicsPipeline* pipeline, const AmdGpu::Regs& regs, u64 total_passes) {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_DRAW_HISTO");
        return env && env[0] == '1';
    }();
    if (!enabled || !pipeline) {
        return;
    }

    const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
    const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
    u64 vs_hash = vs.pgm_hash;
    u64 ps_hash = ps ? ps->pgm_hash : 0;

    VAddr rt_addr = 0;
    u32 rt_format = 0;
    if (regs.color_buffers[0]) {
        rt_addr = regs.color_buffers[0].Address();
        rt_format = regs.color_buffers[0].info.format;
    } else if (regs.depth_buffer.DepthValid()) {
        rt_addr = regs.depth_buffer.DepthAddress();
        rt_format = static_cast<u32>(regs.depth_buffer.z_info.format) | 0x80000000u;
    }

    s_draw_histo[{vs_hash, ps_hash, rt_addr, rt_format}]++;
    s_histo_draws_window++;

    auto now = std::chrono::steady_clock::now();
    if (now - s_last_histo_report >= std::chrono::seconds(5)) {
        double elapsed_s = std::chrono::duration<double>(now - s_last_histo_report).count();
        u64 passes_in_window = (total_passes >= s_passes_window_start) ? (total_passes - s_passes_window_start) : total_passes;
        double frames = s_histo_frames_window > 0 ? double(s_histo_frames_window) : std::max(1.0, elapsed_s * 30.0);
        double avg_draws = double(s_histo_draws_window) / frames;
        double avg_passes = double(passes_in_window) / frames;

        std::vector<std::pair<DrawHistoKey, u64>> sorted(s_draw_histo.begin(), s_draw_histo.end());
        std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
            return a.second > b.second;
        });

        std::printf("Draw histogram (5 s): %llu draws, %llu passes over %.1f s",
                    (unsigned long long)s_histo_draws_window,
                    (unsigned long long)passes_in_window,
                    elapsed_s);
        if (s_histo_frames_window > 0) {
            std::printf(" (%llu frames, avg %.1f draws/f, avg %.1f passes/f, %.1f FPS)",
                        (unsigned long long)s_histo_frames_window,
                        avg_draws, avg_passes, double(s_histo_frames_window) / elapsed_s);
        }
        std::printf(" across %zu distinct shader/RT combos:\n", sorted.size());

        size_t n = std::min<size_t>(20, sorted.size());
        for (size_t i = 0; i < n; ++i) {
            const auto& [k, count] = sorted[i];
            double per_f = double(count) / frames;
            std::string fmt_str = (k.rt_format & 0x80000000u)
                ? fmt::format("Depth(fmt={:#x})", k.rt_format & 0x7fffffffu)
                : fmt::format("Color(fmt={:#x})", k.rt_format);
            if (s_histo_frames_window > 0) {
                std::printf("  #%2zu: %6.1f draws/f (%5llu total) | VS %016llx | PS %016llx | RT 0x%010llx (%s)\n",
                            i + 1, per_f, (unsigned long long)count,
                            (unsigned long long)k.vs_hash, (unsigned long long)k.ps_hash,
                            (unsigned long long)k.rt_addr, fmt_str.c_str());
            } else {
                std::printf("  #%2zu: %5llu total draws | VS %016llx | PS %016llx | RT 0x%010llx (%s)\n",
                            i + 1, (unsigned long long)count,
                            (unsigned long long)k.vs_hash, (unsigned long long)k.ps_hash,
                            (unsigned long long)k.rt_addr, fmt_str.c_str());
            }
        }
        std::fflush(stdout);

        s_draw_histo.clear();
        s_histo_draws_window = 0;
        s_passes_window_start = total_passes;
        s_histo_frames_window = 0;
        s_last_histo_report = now;
    }
}

static void TickDrawHistoFrame() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_DRAW_HISTO");
        return env && env[0] == '1';
    }();
    if (enabled) {
        s_histo_frames_window++;
    }
}
} // namespace

struct RecentDrawEntry {
    u64 draw_id;
    u64 vs_hash;
    u64 ps_hash;
    VAddr rt_addr;
    u32 rt_format;
};
static constexpr size_t NUM_RECENT_DRAWS = 20;     ///< printed at the end of the dump
static constexpr size_t RECENT_HISTORY = 4096;     ///< kept (a frame is ~2,000 draws)
static std::array<RecentDrawEntry, RECENT_HISTORY> s_recent_draws{};
static std::atomic<u64> s_recent_draw_counter{0};

void Rasterizer::RecordRecentDraw(u64 vs_hash, u64 ps_hash, VAddr rt_addr, u32 rt_format) {
    u64 draw_idx = s_recent_draw_counter.fetch_add(1, std::memory_order_relaxed);
    s_recent_draws[draw_idx % RECENT_HISTORY] = RecentDrawEntry{
        .draw_id = draw_idx + 1,
        .vs_hash = vs_hash,
        .ps_hash = ps_hash,
        .rt_addr = rt_addr,
        .rt_format = rt_format,
    };
}

// orbisport 2026-11-07: the last dispatches too. The TLOU post-chain hang (device lost, all fault
// addresses "instruction pointer unknown" in one ~240-byte window: waves circling one loop) comes
// in frames with ~1,100 dispatches, which the draw list alone doesn't show. `after_draw` = the
// draw count when the dispatch was recorded, to place it among the draws.
struct RecentDispatchEntry {
    u64 dispatch_id;
    u64 cs_hash;
    u64 after_draw;
    u32 x, y, z;
    bool indirect;
};
static std::array<RecentDispatchEntry, RECENT_HISTORY> s_recent_dispatches{};
static std::atomic<u64> s_recent_dispatch_counter{0};

static void RecordRecentDispatch(u64 cs_hash, u32 x, u32 y, u32 z, bool indirect) {
    const u64 idx = s_recent_dispatch_counter.fetch_add(1, std::memory_order_relaxed);
    s_recent_dispatches[idx % RECENT_HISTORY] = RecentDispatchEntry{
        .dispatch_id = idx + 1,
        .cs_hash = cs_hash,
        .after_draw = s_recent_draw_counter.load(std::memory_order_relaxed),
        .x = x,
        .y = y,
        .z = z,
        .indirect = indirect,
    };
}

// orbisport 2026-11-07: ORBIS_GPU_CHECKPOINTS=1 puts a VK_NV_device_diagnostic_checkpoints marker
// before every draw and dispatch, so a device-lost dump names the command the GPU was in (its last
// top-of-pipe checkpoint without a matching bottom-of-pipe one). Off by default (per-command cost).
// Marker: bits 62-63 kind (1 dispatch, 2 draw), 32-61 sequence number (low 30 bits of the
// dispatch / draw id above), 0-31 low 32 bits of the CS / PS hash. Decoded in DumpCheckpointData.
static bool GpuCheckpointsOn() {
    static const bool on = [] {
        const char* e = std::getenv("ORBIS_GPU_CHECKPOINTS");
        const bool want = e && (*e == '1' || *e == '2');   // 2: also every recorded command (vk_scheduler.h)
        const bool have = VULKAN_HPP_DEFAULT_DISPATCHER.vkCmdSetCheckpointNV != nullptr;
        if (want) {
            std::printf("GPU: per-command checkpoints %s (ORBIS_GPU_CHECKPOINTS=1)\n",
                        have ? "on" : "unavailable (no VK_NV_device_diagnostic_checkpoints)");
            std::fflush(stdout);
        }
        return want && have;
    }();
    return on;
}

static void RecordCheckpoint(Scheduler& scheduler, u64 kind, u64 seq, u64 hash) {
    const u64 marker = (kind << 62) | ((seq & 0x3fffffffull) << 32) | (hash & 0xffffffffull);
    Scheduler::source_command_tag.store(marker, std::memory_order_relaxed);   // ORBIS_GPU_CHECKPOINTS=2
    scheduler.Record([marker](vk::CommandBuffer cmdbuf) {
        cmdbuf.setCheckpointNV(reinterpret_cast<const void*>(marker));
    });
}

static void DumpRecentDispatches() {
    const u64 total = s_recent_dispatch_counter.load(std::memory_order_relaxed);
    if (total == 0) {
        std::fprintf(stderr, "Recent dispatches: none recorded\n");
        return;
    }
    const size_t count = std::min<size_t>(total, NUM_RECENT_DRAWS);
    std::fprintf(stderr, "=== Last %zu recorded dispatches (total %llu) ===\n", count,
                 (unsigned long long)total);
    const u64 start = total > NUM_RECENT_DRAWS ? total - NUM_RECENT_DRAWS : 0;
    for (u64 i = start; i < total; ++i) {
        const auto& d = s_recent_dispatches[i % RECENT_HISTORY];
        if (d.indirect) {
            std::fprintf(stderr, "  Dispatch #%llu: CS %016llx | indirect | after draw #%llu\n",
                         (unsigned long long)d.dispatch_id, (unsigned long long)d.cs_hash,
                         (unsigned long long)d.after_draw);
        } else {
            std::fprintf(stderr, "  Dispatch #%llu: CS %016llx | %ux%ux%u groups | after draw #%llu\n",
                         (unsigned long long)d.dispatch_id, (unsigned long long)d.cs_hash, d.x, d.y,
                         d.z, (unsigned long long)d.after_draw);
        }
    }
    std::fflush(stderr);
}

extern std::atomic<uint64_t> g_checkpoint_started_marker, g_checkpoint_finished_marker; // vk_instance.cpp

/// The commands between the last finished and the last started checkpoint, in recording order:
/// the GPU hung in one of them (usually the first).
static void DumpCheckpointWindow() {
    const u64 started = g_checkpoint_started_marker.load(), finished = g_checkpoint_finished_marker.load();
    if (!started || !finished) {
        return;
    }
    // Position of a marker on the draw axis: a draw's own id, or the draw count a dispatch followed.
    const auto draw_pos = [](u64 marker) -> u64 {
        const u64 kind = marker >> 62, id = (marker >> 32) & 0x3fffffffull;
        if (kind == 2) {
            return id;
        }
        const auto& d = s_recent_dispatches[(id - 1) % RECENT_HISTORY];
        return d.dispatch_id == id ? d.after_draw : 0;
    };
    const u64 lo = draw_pos(finished), hi = draw_pos(started);
    const u64 total = s_recent_draw_counter.load(std::memory_order_relaxed);
    if (!lo || !hi || hi < lo || hi - lo > 512 || total - lo >= RECENT_HISTORY) {
        std::fprintf(stderr, "Checkpoint window: draws %llu..%llu not in the history\n",
                     (unsigned long long)lo, (unsigned long long)hi);
        return;
    }
    std::fprintf(stderr, "=== Commands between the last finished and the last started checkpoint "
                         "(draws %llu..%llu) ===\n", (unsigned long long)lo, (unsigned long long)hi);
    const u64 dtotal = s_recent_dispatch_counter.load(std::memory_order_relaxed);
    const u64 dstart = dtotal > RECENT_HISTORY ? dtotal - RECENT_HISTORY : 0;
    u64 di = dstart;
    for (u64 id = lo; id <= hi; ++id) {
        for (; di < dtotal; ++di) {
            const auto& d = s_recent_dispatches[di % RECENT_HISTORY];
            if (d.after_draw >= id) {
                break;
            }
            if (d.after_draw >= lo) {
                std::fprintf(stderr, "    Dispatch #%llu: CS %016llx | %ux%ux%u%s\n",
                             (unsigned long long)d.dispatch_id, (unsigned long long)d.cs_hash, d.x, d.y,
                             d.z, d.indirect ? " (indirect)" : "");
            }
        }
        const auto& e = s_recent_draws[(id - 1) % RECENT_HISTORY];
        if (e.draw_id == id) {
            std::fprintf(stderr, "    Draw #%llu: VS %016llx | PS %016llx | RT 0x%010llx (fmt %#x)\n",
                         (unsigned long long)id, (unsigned long long)e.vs_hash,
                         (unsigned long long)e.ps_hash, (unsigned long long)e.rt_addr, e.rt_format);
        }
    }
    std::fflush(stderr);
}

void Rasterizer::DumpRecentDraws() {
    DumpCheckpointWindow();
    DumpRecentDispatches();
    u64 total = s_recent_draw_counter.load(std::memory_order_relaxed);
    if (total == 0) {
        std::fprintf(stderr, "Recent draws: no draws recorded\n");
        return;
    }
    size_t count = std::min<size_t>(total, NUM_RECENT_DRAWS);
    std::fprintf(stderr, "=== Last %zu submitted draws (total %llu recorded) ===\n",
                 count, (unsigned long long)total);
    u64 start = (total > NUM_RECENT_DRAWS) ? (total - NUM_RECENT_DRAWS) : 0;
    for (u64 i = start; i < total; ++i) {
        const auto& d = s_recent_draws[i % RECENT_HISTORY];
        std::string fmt_str = (d.rt_format & 0x80000000u)
            ? fmt::format("Depth(fmt={:#x})", d.rt_format & 0x7fffffffu)
            : fmt::format("Color(fmt={:#x})", d.rt_format);
        std::fprintf(stderr, "  Draw #%llu: VS %016llx | PS %016llx | RT 0x%010llx (%s)\n",
                     (unsigned long long)d.draw_id,
                     (unsigned long long)d.vs_hash,
                     (unsigned long long)d.ps_hash,
                     (unsigned long long)d.rt_addr,
                     fmt_str.c_str());
    }
    std::fflush(stderr);
}

void Rasterizer::DrawRecord(const GraphicsPipeline* pipeline, const PreparedDraw* used_prepared,
                            bool is_indexed, u32 index_offset) {
    if (DrawRecProf::On() && pipeline) {
        DrawRecProf::NoteDraw(pipeline, Regs(), &pipeline->GetStage(Shader::SwStage::Vertex),
                              pipeline->GetStages()[u32(Shader::SwStage::Fragment)]);
    }
    DrawRecProf::Scope prof_scope{true};
    if (DrawPipe::OnStageB()) {
        FrameCapture::Poll();
        scheduler.PopPendingOperations();
    }
    DiagPassBoundary(false);
    const auto& regs = Regs();
    // spartanport: the pass copying a finished frame to a display buffer; the previous draw's
    // target is that frame.
    if (camera_motion->Enabled() && regs.color_buffers[0] &&
        FrameCapture::IsDisplayBuffer(regs.color_buffers[0].Address())) {
        scene_started = false;
        camera_motion->OnDisplayPass(cb_descs[0].first);
        if (upscaler->OnFrameStart()) {
            object_motion->InvalidateHistory();
            camera_motion->InvalidateHistory();
        }
        camera_motion->SetJitter(upscaler->Jitter());
        object_motion->OnFrameStart();
        NoteFrameStart();
        static const char* scene_debug = std::getenv("ORBIS_SCENE_DEBUG");
        scene_debug_frame = scene_debug && std::remove(scene_debug) == 0;
        scene_targets->debug = scene_debug_frame;
    } else if (regs.color_buffers[0] &&
               FrameCapture::IsDisplayBuffer(regs.color_buffers[0].Address()) &&
               regs.color_buffers[0].Address() != last_display_buffer) {
        // Without an upscaler: still count the frame (ORBIS_GPU_PROFILE, ORBIS_BUFFER_STATS),
        // once per display buffer since the HUD draws into it as well.
        // ponytail: assumes flips rotate display buffers; a single-buffer game counts one frame.
        last_display_buffer = regs.color_buffers[0].Address();
        NoteFrameStart();
    }
    if (WhatIfNoDrawRecord()) {
        return;
    }
    bind_prepared = used_prepared;
    RecordDrawForHisto(pipeline, regs, scheduler.GetDistinctRenderPasses());
    if (pipeline) {
        const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
        const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
        u64 vs_hash = vs.pgm_hash;
        u64 ps_hash = ps ? ps->pgm_hash : 0;
        VAddr rt_addr = 0;
        u32 rt_format = 0;
        if (regs.color_buffers[0]) {
            rt_addr = regs.color_buffers[0].Address();
            rt_format = regs.color_buffers[0].info.format;
        } else if (regs.depth_buffer.DepthValid()) {
            rt_addr = regs.depth_buffer.DepthAddress();
            rt_format = static_cast<u32>(regs.depth_buffer.z_info.format) | 0x80000000u;
        }
        RecordRecentDraw(vs_hash, ps_hash, rt_addr, rt_format);
        static int s_logged_draws = 0;
        static int s_frame_counter = 0;
        static int s_draw_in_frame = 0;
        if (FrameCapture::IsDisplayBuffer(rt_addr)) {
            ++s_frame_counter;
            s_draw_in_frame = 0;
        } else {
            ++s_draw_in_frame;
        }
        if (s_frame_counter == 490 || (s_frame_counter == 491 && s_draw_in_frame == 0)) {
            const auto& bc = regs.blend_control[0];
            std::printf("f#%d d#%d: VS %016llx PS %016llx RT0=0x%llx (%ux%u fmt=0x%x) ind=%u inst=%u prim=%u blend=%d (src=%u dst=%u op=%u)\n",
                        s_frame_counter, s_draw_in_frame,
                        (unsigned long long)vs_hash,
                        (unsigned long long)ps_hash,
                        (unsigned long long)rt_addr,
                        regs.color_buffers[0] ? regs.color_buffers[0].Pitch() : 0,
                        regs.color_buffers[0] ? regs.color_buffers[0].Height() : 0,
                        (unsigned)rt_format,
                        regs.num_indices,
                        regs.num_instances.NumInstances(),
                        (unsigned)regs.primitive_type,
                        (int)bc.enable, (unsigned)bc.color_src_factor, (unsigned)bc.color_dst_factor, (unsigned)bc.color_func);
            std::fflush(stdout);
        }
        if (GpuCheckpointsOn()) {
            RecordCheckpoint(scheduler, 2, s_recent_draw_counter.load(std::memory_order_relaxed),
                             ps_hash ? ps_hash : vs_hash);
        }
    }
    motion_draw = pipeline->GetGraphicsKey().motion_vectors;
    motion_geometry = 0;

    DrawRecProf::Lap(DrawRecProf::Head);
    PrepareRenderState(pipeline);
    if (upscaler->Enabled() && std::popcount(pipeline->GetGraphicsKey().mrt_mask) == 1) {
        const auto& viewport = Regs().viewports[0];
        upscaler->OnDraw(pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash,
                         cb_descs[0].first, db_desc.first,
                         UiComposition::NativeViewport(viewport.xscale * 2, viewport.yscale * 2));
    }
    DrawRecProf::Lap(DrawRecProf::Targets);
    const PreparedDraw* draw_prepared = bind_prepared;
    // spartanport: vertex and index buffers are resolved while the helper binds textures (their
    // commands are recorded after BeginRendering, as before).
    draw_inputs = {pipeline, draw_prepared, index_offset, is_indexed, true, false};
    const bool bound = BindResources(pipeline);
    bind_prepared = nullptr; // indirect draws and dispatches bind without prepared sharps
    const bool inputs_resolved = draw_inputs.resolved;
    draw_inputs.pending = false;
    DrawRecProf::Lap(DrawRecProf::BindSetup);
    if (!bound) {
        return;
    }
    const auto state = BeginRendering(pipeline);
    DrawRecProf::Lap(DrawRecProf::BeginPass);

    if (!inputs_resolved) {
        ResolveVertexBuffers(pipeline, draw_prepared);
        if (is_indexed) {
            ResolveIndexBuffer(index_offset);
        }
    }
    EmitVertexBuffers();
    if (is_indexed) {
        EmitIndexBuffer();
    }

    if (needs_barrier) {
        runtime.FlushBarriers();
    }
    DrawRecProf::Lap(DrawRecProf::VtxLate);

    // spartanport: screen-space (clip disabled) draws into the upscaler's output-size images.
    push_data.xscale *= target_scale[0];
    push_data.xoffset *= target_scale[0];
    push_data.yscale *= target_scale[1];
    push_data.yoffset *= target_scale[1];
    if (motion_draw && motion_geometry) {
        const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
        const auto [base_vertex, first_instance] =
            GetDrawOffsets(regs, vs, pipeline->GetFetchShader());
        const u32 index_size =
            regs.index_buffer_type.index_type == AmdGpu::IndexType::Index16 ? 2u : 4u;
        const VAddr index_address = is_indexed
            ? regs.index_base_address.Address<VAddr>() + u64(index_offset) * index_size : 0;
        // Without a character-size skeleton the draw is gated on its bone palette changing
        // since last frame (model constants follow the camera, the palette does not). The
        // check comes first: most gated draws are static world pieces with long index lists.
        static const bool all_motion = [] {
            const char* value = std::getenv("ORBIS_OBJECT_MOTION_ALL");
            return value && value[0] == '1';
        }();
        bool gated = !all_motion;
        u64 palette = 0;
        for (const auto& resource : vs.buffers) {
            if (resource.IsSpecial()) continue;
            const auto buffer = resource.GetSharp(vs);
            const u32 size = buffer.GetSize();
            if (!buffer.Valid() || buffer.GetStride() != 16) continue;
            const auto role = Motion::ClassifyBuffer(size);
            if (role == Motion::BufferRole::Skeleton) {
                gated = false;
                break;
            }
            const VAddr address = buffer.base_address;
            if (role == Motion::BufferRole::SmallSkeleton &&
                memory->IsValidGpuMapping(address, 0) &&
                memory->ClampRangeSize(address, size) == size) {
                palette = XXH3_64bits_withSeed(reinterpret_cast<const void*>(address), size,
                                               palette);
            }
        }
        push_data.motion_param = 0;
        if (!gated || object_motion->Moving({.shader = vs.pgm_hash,
                                             .geometry = motion_geometry,
                                             .indices = index_address,
                                             .index_count = regs.num_indices,
                                             .instances = regs.num_instances.NumInstances(),
                                             .first_instance = first_instance},
                                            palette)) {
            Motion::VertexRange range{base_vertex, regs.num_indices};
            u64 topology = 0;
            if (is_indexed) {
                range = {};
                const u64 bytes = u64(regs.num_indices) * index_size;
                if (index_address && memory->IsValidGpuMapping(index_address, 0) &&
                    memory->ClampRangeSize(index_address, bytes) == bytes) {
                    const bool restart = regs.enable_primitive_restart != 0;
                    const u32 count = regs.num_indices;
                    const auto scanned = object_motion->IndexRange(
                        {index_address, count, index_size, s32(base_vertex), restart}, [&] {
                            const auto* data = reinterpret_cast<const void*>(index_address);
                            const auto scan_range =
                                index_size == 2
                                    ? Motion::IndexedRange(
                                          std::span(static_cast<const u16*>(data), count),
                                          s32(base_vertex), restart)
                                    : Motion::IndexedRange(
                                          std::span(static_cast<const u32*>(data), count),
                                          s32(base_vertex), restart);
                            return Motion::IndexRangeCache::Result{scan_range,
                                                                   XXH3_64bits(data, bytes)};
                        });
                    range = scanned.range;
                    topology = scanned.topology;
                }
            }
            push_data.motion_param = object_motion->PrepareDraw({
                .shader = vs.pgm_hash,
                .geometry = motion_geometry,
                .indices = index_address,
                .topology = topology,
                .index_count = regs.num_indices,
                .instances = regs.num_instances.NumInstances(),
                .first_instance = first_instance,
                .vertices = range,
            });
        }
    }
    DrawRecProf::Lap(DrawRecProf::Motion);
    pipeline->BindResources(set_writes, push_data);
    DrawRecProf::Lap(DrawRecProf::Descriptors);
    // spartanport: jitter geometry drawn with the scene depth, not full-screen passes (a shifted
    // full-screen quad leaves an edge column unwritten).
    draw_jitter = {};
    if (upscaler->Enabled() && db_desc.first && db_desc.first == camera_motion->Depth() &&
        (regs.num_indices > 6 || regs.num_instances.NumInstances() > 1)) {
        draw_jitter = upscaler->Jitter();
    }
    UpdateDynamicState(pipeline, is_indexed);
    MarkPass(pipeline, state);
    DrawRecProf::Lap(DrawRecProf::DynState);
    if (gpu_fixup) {
        if (GpuFixup::HasRules(GpuFixup::Trigger::BeforeDraw)) {
            const auto& vs_stage = pipeline->GetStage(Shader::SwStage::Vertex);
            DispatchFixupRules(static_cast<u8>(GpuFixup::Trigger::BeforeDraw), vs_stage, push_data);
        }
        if (gpu_fixup->FlushInline()) {
            pipeline->BindResources(set_writes, push_data); // push constants are shared (NVIDIA)
        }
    }
    scheduler.BeginRendering(state);

    const auto& vs_info = pipeline->GetStage(Shader::SwStage::Vertex);
    const auto& fetch_shader = pipeline->GetFetchShader();
    const auto [vertex_offset, instance_offset] = GetDrawOffsets(regs, vs_info, fetch_shader);

    const vk::Pipeline handle = pipeline->Handle();
    const vk::Pipeline square = SquarePass(*pipeline);
    const u32 num_indices = regs.num_indices;
    const u32 num_instances = regs.num_instances.NumInstances();
    const u32 first_vertex = vertex_offset;
    const u32 first_instance = instance_offset;
    const bool need_bind = (last_bound_pipeline != handle || square);
    last_bound_pipeline = square ? vk::Pipeline{} : handle;
    scheduler.Record([=](vk::CommandBuffer cmdbuf) {
        const auto draw = [&] {
            if (is_indexed) {
                cmdbuf.drawIndexed(num_indices, num_instances, 0, s32(first_vertex),
                                   first_instance);
            } else {
                cmdbuf.draw(num_indices, num_instances, first_vertex, first_instance);
            }
        };
        if (need_bind) {
            cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, handle);
        }
        draw();
        if (square) [[unlikely]] {
            cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, square);
            draw();
        }
    });
    DrawRecProf::Lap(DrawRecProf::Record);
    if (FrameCapture::Active()) {
        const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
        FrameCapture::Draw(vs_info.pgm_hash, ps ? ps->pgm_hash : 0, num_indices, num_instances);
        if (const auto& bc = regs.blend_control[0]; bc.enable && regs.color_buffers[0]) {
            char note[128];
            std::snprintf(note, sizeof(note), "\n  blend ps %08x idx %u: src %u dst %u func %u z %u%u",
                          u32(ps ? ps->pgm_hash : 0), num_indices, u32(bc.color_src_factor),
                          u32(bc.color_dst_factor), u32(bc.color_func),
                          u32(regs.depth_control.depth_enable),
                          u32(regs.depth_control.depth_write_enable));
            FrameCapture::Note(note);
        }
    }
    DebugState.IncDrawCall();

    ResetBindings(false);
    scheduler.KickRecording();
}

void Rasterizer::DrawIndirect(bool is_indexed, VAddr arg_address, u32 offset, u32 stride,
                              u32 max_count, VAddr count_address, u16 vertex_sgpr_offset,
                              u16 instance_sgpr_offset) {
    RENDERER_TRACE;
    // spartanport: like direct draws, handed to the recording thread after the pipeline selection
    // (else the GPU thread waited here for a whole frame of queued draws).
    const bool pipelined = UseDrawPipe() && FilterDrawPasses() &&
                           !OrbisToggle::Disabled(OrbisToggle::PipelinedIndirectDraws);
    if (!pipelined) {
        DrainDrawPipe();
        scheduler.PopPendingOperations();
        if (!FilterDraw()) {
            return;
        }
    }
    if (WhatIfNoDrawPacket()) {
        return;
    }

    const DrawIndirectParams params = {
        .vertex_sgpr_offset = vertex_sgpr_offset,
        .instance_sgpr_offset = instance_sgpr_offset,
    };
    const GraphicsPipeline* pipeline = pipeline_cache.GetGraphicsPipeline(params);
    if (!pipeline) {
        return;
    }
    if (ArgWritersTraceOn()) {
        u32 ps = 0;
        for (const auto* info : pipeline->GetStages()) {
            if (info && info->sw_stage == Shader::SwStage::Fragment) {
                ps = static_cast<u32>(info->pgm_hash);
            }
        }
        ArgWritersNoteSlot(arg_address + offset + 4, ps);
    }
    if (const auto& dac = DrawnArgsConfig(); dac.ps) {
        for (const auto* info : pipeline->GetStages()) {
            if (info && info->sw_stage == Shader::SwStage::Fragment && u32(info->pgm_hash) == dac.ps) {
                // the vertex shader's per-instance buffer: its first read V# with stride 40
                std::pair<VAddr, u32> inst{0, 0};
                const auto* vs = pipeline->GetStages()[u32(Shader::SwStage::Vertex)];
                if (vs) {
                    static bool listed = false;
                    for (const auto& desc : vs->buffers) {
                        if (desc.IsSpecial()) {
                            continue;
                        }
                        const auto v = desc.GetSharp(*vs);
                        if (!listed) {
                            std::printf("DrawnArgs: vs %08x buffer %#llx stride %u size %#llx%s\n",
                                        u32(vs->pgm_hash), (unsigned long long)v.base_address,
                                        v.GetStride(), (unsigned long long)v.GetSize(),
                                        desc.is_written ? " (written)" : "");
                        }
                        if (!inst.first && v.GetStride() == 40 && v.base_address) {
                            inst = {v.base_address, v.GetStride()};
                        }
                    }
                    listed = true;
                }
                std::scoped_lock lk{g_drawn_args_mutex};
                if (g_drawn_args.size() < 256) {
                    g_drawn_args.push_back(arg_address + offset + 4);
                    g_drawn_inst.push_back(inst);
                }
            }
        }
    }
    // orbisport (2026-11-16, debug): ORBIS_TRACE_DRAW_ARGS_GPU=<lo>,<hi>[,<start s>] (hex, start
    // decimal, default 55): for indirect draws whose args lie in [lo, hi), the instance count as the
    // GPU sees it at this point of the stream (copied back, GPU waited) next to guest memory's: does
    // our GPU copy of the args differ from what the game wrote? 120 lines.
    {
        static const std::tuple<VAddr, VAddr, int> dag = [] {
            const char* e = std::getenv("ORBIS_TRACE_DRAW_ARGS_GPU");
            if (!e || !*e) {
                return std::tuple<VAddr, VAddr, int>{0, 0, 0};
            }
            char* end = nullptr;
            const VAddr lo = std::strtoull(e, &end, 16);
            VAddr hi = lo;
            int start = 55;
            if (end && *end == ',') {
                hi = std::strtoull(end + 1, &end, 16);
            }
            if (end && *end == ',') {
                start = int(std::strtol(end + 1, nullptr, 10));
            }
            return std::tuple<VAddr, VAddr, int>{lo, hi, start};
        }();
        static const auto t0 = std::chrono::steady_clock::now();
        static std::atomic<int> lines{0};
        const VAddr ic = arg_address + offset + 4;
        if (std::get<1>(dag) > std::get<0>(dag) && ic >= std::get<0>(dag) && ic < std::get<1>(dag) &&
            std::chrono::steady_clock::now() - t0 >= std::chrono::seconds(std::get<2>(dag)) &&
            lines.fetch_add(1) < 120) {
            static std::unique_ptr<VideoCore::Buffer> rb;
            if (!rb) {
                rb = std::make_unique<VideoCore::Buffer>(instance, 0, 4096,
                                                         VideoCore::MemoryType::HostCached,
                                                         "draw args readback");
            }
            const auto [buf, off] = buffer_cache.ObtainBuffer(ic, 4, false);
            const vk::BufferCopy c{.srcOffset = off, .dstOffset = 0, .size = 4};
            runtime.CopyBuffer(buf, rb.get(), std::span{&c, 1});
            scheduler.Finish();
            u32 gpu = 0, cpu = 0;
            std::memcpy(&gpu, rb->mapped_data.data(), 4);
            std::memcpy(&cpu, reinterpret_cast<const void*>(ic), 4);
            std::printf("DrawArgsGPU frame-ish %llu: instance count at %#llx: gpu %u, guest memory %u%s "
                        "(buffer %#llx+%#llx, gpu-tracked %d)\n",
                        (unsigned long long)g_presented_frames.load(), (unsigned long long)ic,
                        gpu, cpu, gpu != cpu ? "  <-- DIFFERENT" : "",
                        (unsigned long long)buf->CpuAddr(), (unsigned long long)off,
                        int(buffer_cache.IsRegionGpuModified(ic, 4)));
            std::fflush(stdout);
        }
    }
    // orbisport (2026-11-15, debug): ORBIS_TRACE_INDIRECT_SHADER=<hash>: indirect draws using a shader
    // whose hash (low 32 bits, any stage) matches: argument address and its current guest contents
    // (CPU view), each distinct address up to 4 times, 200 lines in total. GoT menu: card draws
    // (ps c1123f0f) get 0 instances; where do their argument records live in this run?
    {
        static const u32 trace_hash = [] {
            const char* e = std::getenv("ORBIS_TRACE_INDIRECT_SHADER");
            return e && *e ? static_cast<u32>(std::strtoul(e, nullptr, 16)) : 0u;
        }();
        // ORBIS_TRACE_INDIRECT_ARGS=<lo>,<hi>: the same for indirect draws whose argument address
        // lies in [lo, hi) (hex), with the VS/PS hashes printed.
        static const std::pair<VAddr, VAddr> trace_range = [] {
            const char* e = std::getenv("ORBIS_TRACE_INDIRECT_ARGS");
            if (!e || !*e) {
                return std::pair<VAddr, VAddr>{0, 0};
            }
            char* end = nullptr;
            const VAddr lo = std::strtoull(e, &end, 16);
            const VAddr hi = (end && *end == ',') ? std::strtoull(end + 1, nullptr, 16) : lo;
            return std::pair<VAddr, VAddr>{lo, hi};
        }();
        const VAddr arg_va = arg_address + offset;
        const bool in_range = trace_range.second > trace_range.first &&
                              arg_va >= trace_range.first && arg_va < trace_range.second;
        if (trace_hash || in_range) {
            bool match = in_range;
            u32 vs_hash = 0, ps_hash = 0;
            for (const auto* info : pipeline->GetStages()) {
                if (!info) {
                    continue;
                }
                match |= trace_hash && static_cast<u32>(info->pgm_hash) == trace_hash;
                if (info->sw_stage == Shader::SwStage::Fragment) {
                    ps_hash = static_cast<u32>(info->pgm_hash);
                } else if (info->sw_stage == Shader::SwStage::Vertex) {
                    vs_hash = static_cast<u32>(info->pgm_hash);
                }
            }
            if (match && in_range) {
                static std::atomic<int> range_lines{0};
                if (range_lines.fetch_add(1) < 150) {
                    u32 v[5] = {};
                    if (memory->IsValidGpuMapping(arg_va, sizeof(v))) {
                        std::memcpy(v, reinterpret_cast<const void*>(arg_va), sizeof(v));
                    }
                    std::printf("IndirectRange vs %08x ps %08x: %s args %#llx = %u %u %u %u %u\n",
                                vs_hash, ps_hash, is_indexed ? "indexed" : "draw",
                                static_cast<unsigned long long>(arg_va), v[0], v[1], v[2], v[3], v[4]);
                    std::fflush(stdout);
                }
                match = false; // printed here; the per-hash trace below is for trace_hash only
            }
            static std::mutex m;
            static std::unordered_map<VAddr, u32> seen;
            static u32 lines = 0;
            if (match) {
                std::scoped_lock lk{m};
                const VAddr a = arg_address + offset;
                if (lines < 200 && seen[a]++ < 4) {
                    ++lines;
                    u32 v[5] = {};
                    if (memory->IsValidGpuMapping(a, sizeof(v))) {
                        std::memcpy(v, reinterpret_cast<const void*>(a), sizeof(v));
                    }
                    std::printf("Indirect %08x: %s args %#llx (base %#llx + %#x) = %u %u %u %u %u "
                                "count_addr %#llx max %u\n",
                                trace_hash, is_indexed ? "indexed" : "draw",
                                static_cast<unsigned long long>(a),
                                static_cast<unsigned long long>(arg_address), offset, v[0], v[1], v[2],
                                v[3], v[4], static_cast<unsigned long long>(count_address), max_count);
                    std::fflush(stdout);
                }
            }
        }
    }
    const IndirectDraw indirect = {arg_address + offset, count_address, stride, max_count};
    if (pipelined) {
        PostDraw(pipeline, nullptr, is_indexed, 0, nullptr, &indirect);
        return;
    }
    DrawIndirectRecord(pipeline, is_indexed, indirect);
}

void Rasterizer::DrawIndirectRecord(const GraphicsPipeline* pipeline, bool is_indexed,
                                    const IndirectDraw& indirect) {
    last_bound_pipeline = vk::Pipeline{};
    if (WhatIfNoDrawRecord()) {
        return;
    }
    if (DrawPipe::OnStageB()) {
        FrameCapture::Poll();
        scheduler.PopPendingOperations();
    }
    const VAddr count_address = indirect.count;
    const u32 stride = indirect.stride;
    const u32 max_count = indirect.max_count;

    // orbisport (2026-12-01, diag): in a frame capture, also read the arguments the GPU will use
    // (the buffer cache's copy, after all earlier work) -- the guest copy may be stale. Copy and
    // wait here, before this draw records any state (Finish submits the command buffer). Only
    // during the captured frame; slow by design.
    u32 gpu_args[5]{};
    bool have_gpu_args = false;
    if (FrameCapture::Active()) {
        static std::unique_ptr<VideoCore::Buffer> rb;
        if (!rb) {
            rb = std::make_unique<VideoCore::Buffer>(instance, 0, 4096,
                                                     VideoCore::MemoryType::HostCached,
                                                     "capture draw args readback");
        }
        const auto [buf, off] = buffer_cache.ObtainBuffer(indirect.args, 20, false);
        const vk::BufferCopy c{.srcOffset = off, .dstOffset = 0, .size = 20};
        runtime.CopyBuffer(buf, rb.get(), std::span{&c, 1});
        scheduler.Finish();
        std::memcpy(gpu_args, rb->mapped_data.data(), sizeof(gpu_args));
        have_gpu_args = true;
    }

    // Indirect arguments may be GPU-written: leave these draws on camera fallback.
    motion_draw = false;
    motion_geometry = 0;
    PrepareRenderState(pipeline);
    if (upscaler->Enabled() && std::popcount(pipeline->GetGraphicsKey().mrt_mask) == 1) {
        const auto& viewport = Regs().viewports[0];
        upscaler->OnDraw(pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash,
                         cb_descs[0].first, db_desc.first,
                         UiComposition::NativeViewport(viewport.xscale * 2, viewport.yscale * 2));
    }
    if (!BindResources(pipeline)) {
        // orbisport (2026-12-01, diag): an indirect draw dropped here vanished without a trace
        // (inFamous: dash particles missing). Name the first ones.
        static std::atomic<u32> dropped{0};
        if (const u32 n = dropped.fetch_add(1); n < 32 || (n & (n - 1)) == 0) {
            const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
            std::printf("Indirect draw dropped (resources not bound): vs %08x ps %08x args %#llx (#%u)\n",
                        u32(pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash),
                        ps ? u32(ps->pgm_hash) : 0u,
                        static_cast<unsigned long long>(indirect.args), n + 1);
            std::fflush(stdout);
        }
        return;
    }
    const auto state = BeginRendering(pipeline);

    BindVertexBuffers(pipeline);
    if (is_indexed) {
        BindIndexBuffer();
    }

    // Indirect arguments and counts always from the arena, never the stream buffer ('IND', see
    // BufferCache::ObtainBuffer): an earlier GPU pass may have written them through a pointer.
    VideoCore::SetArenaGrowthSource(0x494E44);
    const auto [buffer, base] =
        buffer_cache.ObtainBuffer(indirect.args, stride * max_count, false);
    needs_barrier |= runtime.IsBufferAccessed(buffer, base, stride * max_count);

    const VideoCore::Buffer* count_buffer;
    u64 count_offset;
    if (count_address != 0) {
        std::tie(count_buffer, count_offset) = buffer_cache.ObtainBuffer(count_address, 4, false);
        needs_barrier |= runtime.IsBufferAccessed(count_buffer, count_offset, 4);
    }
    VideoCore::SetArenaGrowthSource(0);

    if (needs_barrier) {
        runtime.FlushBarriers();
    }

    // spartanport: screen-space (clip disabled) draws into the upscaler's output-size images.
    push_data.xscale *= target_scale[0];
    push_data.xoffset *= target_scale[0];
    push_data.yscale *= target_scale[1];
    push_data.yoffset *= target_scale[1];
    pipeline->BindResources(set_writes, push_data);
    draw_jitter = {};
    if (upscaler->Enabled() && db_desc.first && db_desc.first == camera_motion->Depth()) {
        draw_jitter = upscaler->Jitter();
    }
    UpdateDynamicState(pipeline, is_indexed);
    MarkPass(pipeline, state);
    if (gpu_fixup) {
        if (GpuFixup::HasRules(GpuFixup::Trigger::BeforeDraw)) {
            const auto& vs_stage = pipeline->GetStage(Shader::SwStage::Vertex);
            DispatchFixupRules(static_cast<u8>(GpuFixup::Trigger::BeforeDraw), vs_stage, push_data);
        }
        if (gpu_fixup->FlushInline()) {
            pipeline->BindResources(set_writes, push_data); // push constants are shared (NVIDIA)
        }
    }
    scheduler.BeginRendering(state);

    // orbisport (2026-12-01, diag): frame captures (F11) recorded direct draws only, so GPU-driven
    // (indirect) draws such as particles never showed up. The arguments printed are guest memory's
    // copy: GPU-written arguments may be newer on the GPU (the draw reads the GPU's buffer).
    if (FrameCapture::Active()) {
        const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
        FrameCapture::Draw(pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash,
                           ps ? ps->pgm_hash : 0, 0, 0);
        char note[192];
        if (runtime_memory_is_mapped(indirect.args, 20)) {
            const u32* a = reinterpret_cast<const u32*>(indirect.args);
            const u32 count = indirect.count && runtime_memory_is_mapped(indirect.count, 4)
                                  ? *reinterpret_cast<const u32*>(indirect.count)
                                  : max_count;
            std::snprintf(note, sizeof(note),
                          "\n  indirect %s ps %08x: args %#llx guest [%u %u %u %u %u] count %u%s max %u",
                          is_indexed ? "indexed" : "draw", ps ? u32(ps->pgm_hash) : 0u,
                          static_cast<unsigned long long>(indirect.args), a[0], a[1], a[2], a[3],
                          is_indexed ? a[4] : 0u, count, indirect.count ? " (buffer)" : "",
                          max_count);
        } else {
            std::snprintf(note, sizeof(note), "\n  indirect %s ps %08x: args %#llx (unmapped)",
                          is_indexed ? "indexed" : "draw", ps ? u32(ps->pgm_hash) : 0u,
                          static_cast<unsigned long long>(indirect.args));
        }
        FrameCapture::Note(note);
        if (have_gpu_args) {
            std::snprintf(note, sizeof(note), " gpu [%u %u %u %u %u]%s", gpu_args[0], gpu_args[1],
                          gpu_args[2], gpu_args[3], is_indexed ? gpu_args[4] : 0u,
                          runtime_memory_is_mapped(indirect.args, 20) &&
                                  std::memcmp(gpu_args, reinterpret_cast<const void*>(indirect.args),
                                              is_indexed ? 20 : 16) != 0
                              ? " <-- differs from guest"
                              : "");
            FrameCapture::Note(note);
        }
    }

    // orbisport (2026-11-13, debug): ORBIS_TRACE_INDIRECT=1 logs indirect draws whose arguments in
    // guest memory look wrong (vertices x instances > 20M, or count > max_count), and the first 8 as
    // a baseline (Ghost of Tsushima's flags scene hung the GPU in an indirect draw).
    {
        static const bool trace = [] {
            const char* e = std::getenv("ORBIS_TRACE_INDIRECT");
            return e && e[0] == '1';
        }();
        static int logged = 0;
        // ORBIS_TRACE_INDIRECT_PS=<hash>: also every 60th indirect draw with that pixel shader,
        // whatever its arguments (does its instance count grow over time?).
        static const u32 watch_ps = [] {
            const char* e = std::getenv("ORBIS_TRACE_INDIRECT_PS");
            return e && *e ? static_cast<u32>(std::strtoul(e, nullptr, 16)) : 0u;
        }();
        if (watch_ps && runtime_memory_is_mapped(indirect.args, 20)) {
            const auto* wps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
            if (wps && u32(wps->pgm_hash) == watch_ps) {
                static u64 seen = 0;
                if (seen++ % 60 == 0) {
                    const u32* a = reinterpret_cast<const u32*>(indirect.args);
                    const u32 count = indirect.count && runtime_memory_is_mapped(indirect.count, 4)
                                          ? *reinterpret_cast<const u32*>(indirect.count)
                                          : indirect.max_count;
                    std::printf("Indirect watch PS %08x #%llu: args %#llx: %u %u %u %u %u, count %u (at %#llx), max %u\n",
                                watch_ps, static_cast<unsigned long long>(seen),
                                static_cast<unsigned long long>(indirect.args), a[0], a[1], a[2], a[3],
                                is_indexed ? a[4] : 0u, count,
                                static_cast<unsigned long long>(indirect.count), indirect.max_count);
                    std::fflush(stdout);
                }
            }
        }
        if (trace && logged < 60 && runtime_memory_is_mapped(indirect.args, 16)) {
            const u32* a = reinterpret_cast<const u32*>(indirect.args);
            const u32 count = indirect.count && runtime_memory_is_mapped(indirect.count, 4)
                                  ? *reinterpret_cast<const u32*>(indirect.count)
                                  : indirect.max_count;
            const u64 work = u64(a[0]) * u64(a[1]);
            static int baseline = 0;
            if (work > 20000000ull || count > indirect.max_count || baseline < 8) {
                if (!(work > 20000000ull || count > indirect.max_count)) ++baseline;
                ++logged;
                const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
                std::printf("Indirect draw (PS %08x, %s): args %#llx: %u %u %u %u %u, count %u (at %#llx), "
                            "max %u, stride %u%s\n",
                            ps ? u32(ps->pgm_hash) : 0u, is_indexed ? "indexed" : "non-indexed",
                            static_cast<unsigned long long>(indirect.args), a[0], a[1], a[2], a[3],
                            is_indexed ? a[4] : 0u, count,
                            static_cast<unsigned long long>(indirect.count), indirect.max_count,
                            indirect.stride,
                            (work > 20000000ull || count > indirect.max_count) ? "  <-- SUSPICIOUS" : "");
                std::fflush(stdout);
            }
        }
    }

    ASSERT(stride == (is_indexed ? sizeof(VkDrawIndexedIndirectCommand)
                                 : sizeof(VkDrawIndirectCommand)));
    const vk::Pipeline handle = pipeline->Handle();
    const vk::Pipeline square = SquarePass(*pipeline);
    const vk::Buffer args = buffer->Handle();
    const u64 args_offset = base;
    const vk::Buffer counts = count_address != 0 ? count_buffer->Handle() : vk::Buffer{};
    const u64 counts_offset = count_address != 0 ? count_offset : 0;
    scheduler.Record([=](vk::CommandBuffer cmdbuf) {
        for (const vk::Pipeline bound : {handle, square}) {
            if (!bound) {
                break;
            }
            cmdbuf.bindPipeline(vk::PipelineBindPoint::eGraphics, bound);
            if (is_indexed) {
                if (counts) {
                    cmdbuf.drawIndexedIndirectCount(args, args_offset, counts, counts_offset, max_count,
                                                    stride);
                } else {
                    cmdbuf.drawIndexedIndirect(args, args_offset, max_count, stride);
                }
            } else if (counts) {
                cmdbuf.drawIndirectCount(args, args_offset, counts, counts_offset, max_count, stride);
            } else {
                cmdbuf.drawIndirect(args, args_offset, max_count, stride);
            }
        }
    });
    DebugState.IncDrawCall();

    ResetBindings(false);
    scheduler.KickRecording();
}

// orbisport (2026-11-13, debug): ORBIS_SKIP_CS_HASH=<hex>[,<hex>...] drops dispatches of these
// compute shaders (low 32 bits of the hash), like ORBIS_SKIP_PS_HASH for draws.
static bool SkipComputeShader(const ComputePipeline* pipeline) {
    static const std::vector<u32> skip = [] {
        std::vector<u32> list;
        if (const char* env = std::getenv("ORBIS_SKIP_CS_HASH")) {
            for (const char* p = env; *p;) {
                char* end = nullptr;
                const unsigned long long v = std::strtoull(p, &end, 16);
                if (end == p) break;
                list.push_back(static_cast<u32>(v));
                p = *end ? end + 1 : end;
            }
            std::printf("GPU: dispatches of %zu compute shader(s) skipped (ORBIS_SKIP_CS_HASH, debug)\n",
                        list.size());
            std::fflush(stdout);
        }
        return list;
    }();
    if (skip.empty() || !pipeline) {
        return false;
    }
    const u32 hash = static_cast<u32>(pipeline->GetStage(Shader::SwStage::Compute).pgm_hash);
    return std::find(skip.begin(), skip.end(), hash) != skip.end();
}

bool Rasterizer::TryCopyKernelAsCopy(const ComputePipeline* pipeline) {
    static const std::vector<u32> copy_kernels = [] {
        std::vector<u32> list;
        const char* e = std::getenv("ORBIS_COPY_KERNELS");
        for (const char* p = e; p && *p;) {
            char* end = nullptr;
            const unsigned long v = std::strtoul(p, &end, 16);
            if (end == p) {
                break;
            }
            list.push_back(static_cast<u32>(v));
            p = *end == ',' ? end + 1 : end;
        }
        if (!list.empty()) {
            std::printf("GPU: %zu copy kernel(s) run as CopyBuffer (ORBIS_COPY_KERNELS)\n", list.size());
            std::fflush(stdout);
        }
        return list;
    }();
    if (copy_kernels.empty()) {
        return false;
    }
    const auto& cs = pipeline->GetStage(Shader::SwStage::Compute);
    if (std::find(copy_kernels.begin(), copy_kernels.end(), static_cast<u32>(cs.pgm_hash)) ==
        copy_kernels.end()) {
        return false;
    }
    std::optional<AmdGpu::Buffer> src, dst;
    u32 guest_buffers = 0;
    for (const auto& desc : cs.buffers) {
        if (desc.IsSpecial()) {
            continue;
        }
        ++guest_buffers;
        (desc.is_written ? dst : src) = desc.GetSharp(cs);
    }
    const auto& regs = CsRegs();
    if (guest_buffers != 2 || !src || !dst || regs.dim_y != 1 || regs.dim_z != 1 ||
        regs.num_thread_y.full > 1 || regs.num_thread_z.full > 1) {
        return false;
    }
    const u64 threads = u64(regs.dim_x) * regs.num_thread_x.full;
    const u64 bytes = std::min({threads * 4, u64(src->GetSize()), u64(dst->GetSize())});
    if (bytes == 0 || bytes % 4 != 0 || bytes > 0xFFFFFFFFull) {
        return false;
    }
    CopyBuffer(dst->base_address, src->base_address, static_cast<u32>(bytes), false, false);
    // The GPU copy left the destination in VRAM, where shaders also read it through pointers
    // (GoT's terrain compute ran away on stale bytes without this). Unless an image covers it
    // (the texture cache uploads images from guest memory: the arena copy would be the waste this
    // is for), the destination is made resident and uploaded now, as the GPU copy would have left
    // it; the source never is.
    if (!texture_cache.FindImageFromRange(dst->base_address, static_cast<u32>(bytes))) {
        (void)buffer_cache.ObtainBuffer(dst->base_address, static_cast<u32>(bytes), false);
    }
    static std::atomic<u64> copies{0}, copied{0};
    copied.fetch_add(bytes, std::memory_order_relaxed);
    if (copies.fetch_add(1, std::memory_order_relaxed) % 5000 == 0) {
        std::printf("Copy kernels run as CopyBuffer: %llu, %llu MiB\n",
                    (unsigned long long)copies.load(), (unsigned long long)(copied.load() >> 20));
        std::fflush(stdout);
    }
    return true;
}

/// One ORBIS_FILL_KERNELS entry: a compute shader that only fills its written buffer with a dword,
/// given in the ini or (`from_params`) taken from the kernel's 16-byte stride-4 parameter buffer.
struct FillKernel {
    u32 hash;
    u32 value;
    bool from_params;
};

/// ORBIS_FILL_KERNELS=<hash>:<value or *>[,...] (hex; per game in its ini), read once and logged.
static const std::vector<FillKernel>& FillKernels() {
    static const std::vector<FillKernel> list = [] {
        std::vector<FillKernel> v;
        const char* e = std::getenv("ORBIS_FILL_KERNELS");
        for (const char* p = e; p && *p;) {
            char* end = nullptr;
            const u32 hash = static_cast<u32>(std::strtoul(p, &end, 16));
            if (end == p || *end != ':') {
                break;
            }
            p = end + 1;
            if (*p == '*') {
                v.push_back({hash, 0, true});
                end = const_cast<char*>(p + 1);
            } else {
                v.push_back({hash, static_cast<u32>(std::strtoul(p, &end, 16)), false});
            }
            p = *end == ',' ? end + 1 : end;
        }
        if (!v.empty()) {
            std::printf("GPU: %zu fill kernel(s) run as FillBuffer, image clears for a cleared "
                        "image (ORBIS_FILL_KERNELS)\n",
                        v.size());
            std::fflush(stdout);
        }
        return v;
    }();
    return list;
}

/// A fill kernel's fill, handed to the recording thread (RunInOrder).
struct FillTask {
    VAddr address;
    u32 bytes;
    u32 value;
};

/// Runs a FillTask on the recording thread.
static void RunFillTask(Rasterizer& rasterizer, const u8* data) {
    FillTask task;
    std::memcpy(&task, data, sizeof(task));
    rasterizer.RecordFill(task.address, task.bytes, task.value);
}

bool Rasterizer::TryFillKernelAsFill(const ComputePipeline* pipeline) {
    const auto& kernels = FillKernels();
    if (kernels.empty()) {
        return false;
    }
    const auto& cs = pipeline->GetStage(Shader::SwStage::Compute);
    const auto it = std::find_if(kernels.begin(), kernels.end(), [&](const FillKernel& k) {
        return k.hash == static_cast<u32>(cs.pgm_hash);
    });
    if (it == kernels.end()) {
        return false;
    }
    std::optional<AmdGpu::Buffer> dst, params;
    u32 written = 0;
    for (const auto& desc : cs.buffers) {
        if (desc.IsSpecial()) {
            continue;
        }
        const auto sharp = desc.GetSharp(cs);
        if (desc.is_written) {
            ++written;
            dst = sharp;
        } else if (sharp.GetSize() > 64) {
            return false; // reads more than parameters: not a fill
        } else if (sharp.GetStride() == 4 && sharp.GetSize() >= 16) {
            params = sharp;
        }
    }
    const auto& regs = CsRegs();
    const u32 stride = dst ? dst->GetStride() : 0;
    if (written != 1 || (stride != 4 && stride != 16) || regs.dim_y != 1 || regs.dim_z != 1 ||
        regs.num_thread_y.full > 1 || regs.num_thread_z.full > 1) {
        return false;
    }
    const u64 bytes =
        std::min(u64(regs.dim_x) * regs.num_thread_x.full * stride, u64(dst->GetSize()));
    if (bytes == 0 || bytes > 0xFFFFFFFFull || dst->base_address % 4 != 0) {
        return false;
    }
    u32 value = it->value;
    if (it->from_params) {
        u32 words[4];
        if (!params) {
            return false;
        }
        runtime_memory_read_backing(params->base_address, words, sizeof(words));
        if (words[1] != words[0] || words[2] != words[0] || words[3] != words[0]) {
            return false; // not one repeated dword: run it as compute
        }
        value = words[0];
    }
    // In order with the draws, on the recording thread (no drain at parse time).
    const FillTask task{dst->base_address, static_cast<u32>(bytes), value};
    if (!RunInOrder(&RunFillTask, &task, sizeof(task))) {
        RecordFill(task.address, task.bytes, task.value);
    }
    return true;
}

void Rasterizer::RecordFill(VAddr address, u32 bytes, u32 value) {
    // On the GPU, as the kernel would have written it (a CPU fill of guest memory could land on
    // read-protected pages of a GPU-written target).
    VideoCore::SetGpuWriteTraceShader(0x46494c4cull); // GPU write trace: "FILL"
    const auto [buffer, offset] = buffer_cache.ObtainBuffer(address, bytes, true);
    runtime.FillBuffer(buffer, offset, bytes, value);
    texture_cache.InvalidateMemoryFromGPU(address, bytes);
    ClearFilledImage(address, bytes, value);
}

void Rasterizer::ClearFilledImage(VAddr address, u64 bytes, u32 value) {
    static std::atomic<u64> fills{0}, clears{0};
    const u64 n = fills.fetch_add(1, std::memory_order_relaxed) + 1;
    const VideoCore::ImageId id = texture_cache.FindImageFromRange(address, bytes, false);
    if (value == 0 && id) {
        auto& image = texture_cache.GetImage(id);
        if (image.info.guest_address == address && image.info.guest_size <= bytes &&
            !image.info.props.is_depth && !image.info.props.is_block) {
            const VideoCore::SubresourceRange range = {.base = {.level = 0, .layer = 0},
                                                       .extent = image.info.resources};
            const vk::ClearValue zero = {
                .color = {.uint32 = std::array<u32, 4>{0, 0, 0, 0}},
            };
            runtime.ClearImage(&image, range, zero);
            clears.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (n % 2000 == 0) {
        std::printf("Fill kernels: %llu run as FillBuffer, %llu cleared their image on the GPU\n",
                    (unsigned long long)n, (unsigned long long)clears.load());
        std::fflush(stdout);
    }
}

thread_local u32 g_dispatch_queue = ~0u;

// ORBIS_TRACE_QUEUE_CS=1: first dispatch of every (queue, compute shader) pair.
static void TraceQueueDispatch(u64 pgm_hash, bool indirect) {
    static const bool on = [] {
        const char* e = std::getenv("ORBIS_TRACE_QUEUE_CS");
        return e && e[0] == '1';
    }();
    if (!on) {
        return;
    }
    static std::mutex mutex;
    static std::unordered_set<u64> seen;
    const u64 key = (u64(g_dispatch_queue) << 32) | static_cast<u32>(pgm_hash);
    std::scoped_lock lock{mutex};
    if (seen.insert(key).second) {
        if (g_dispatch_queue == ~0u) {
            std::printf("Queue CS: graphics ring dispatches cs %08x%s\n", static_cast<u32>(pgm_hash),
                        indirect ? " (indirect)" : "");
        } else {
            std::printf("Queue CS: compute queue %u dispatches cs %08x%s\n", g_dispatch_queue,
                        static_cast<u32>(pgm_hash), indirect ? " (indirect)" : "");
        }
        std::fflush(stdout);
    }
}

// ORBIS_PRODUCER_TRACE: submitted and finished times of the traced dispatches, and the report.
static void PollProducerTrace(Scheduler& scheduler) {
    if (!ProducerTrace::On()) {
        return;
    }
    ProducerTrace::Poll([&](u64 tick) { return scheduler.GetTickSubmitTime(tick); },
                        [&](u64 tick) { return scheduler.IsFree(tick); });
}

void Rasterizer::DispatchDirect() {
    RENDERER_TRACE;
    OrbisStats::dispatches.fetch_add(1, std::memory_order_relaxed);
    StageAProf::Scope stage_a_scope(StageAProf::DispatchSelect);
    if (StageAProf::On() && StageAProf::on_thread) {
        ++StageAProf::dispatches;
    }
    // spartanport: like draws, handed to the draw recording thread after the pipeline selection.
    const bool pipelined = UseDrawPipe() && !OrbisToggle::Disabled(OrbisToggle::PipelinedDispatch);
    if (!pipelined) {
        DrainDrawPipe();
    }
    const ComputePipeline* pipeline = pipeline_cache.GetComputePipeline();
    if (!pipeline || SkipComputeShader(pipeline)) {
        return;
    }
    TraceQueueDispatch(pipeline->GetStage(Shader::SwStage::Compute).pgm_hash, false);
    ProducerTrace::NoteParse(pipeline->GetStage(Shader::SwStage::Compute).pgm_hash);
    // orbisport (2026-11-14, ORBIS_COPY_KERNELS=<hash>[,<hash>...], set per game profile):
    // compute shaders that only copy dst[i] = src[i] (one dword per thread, i = group * size +
    // thread; one read and one written buffer) run as CopyBuffer instead: when neither side is
    // GPU-written that is a memcpy in guest memory, and neither buffer is made resident in VRAM
    // (the TLOU approach of a CPU copy instead of the game's GPU copy kernel, emulator-side). GoT's
    // streaming copy kernel 030ec076 was most of its arena growth (ORBIS_ARENA_GROWTH): 1.3 GiB
    // resident within a minute of gameplay, then out of device memory.
    if (TryCopyKernelAsCopy(pipeline) || TryFillKernelAsFill(pipeline)) {
        return;
    }
    if (pipelined) {
        StageAProf::Enter(StageAProf::DispatchPacket);
        PostDraw(pipeline, nullptr, false, 0, &CsRegs());
        return;
    }
    DispatchRecord(pipeline);
}

void Rasterizer::DispatchRecord(const ComputePipeline* pipeline) {
    if (DrawRecProf::On()) {
        DrawRecProf::NoteDispatch();
    }
    DrawRecProf::Scope prof_scope{false};
    last_bound_pipeline = vk::Pipeline{};
    FrameCapture::Poll();
    gbuffer_draw = false;

    scheduler.PopPendingOperations();
    DiagPassBoundary(true);

    const auto& cs_program = CsRegs();

    const auto& cs = pipeline->GetStage(Shader::SwStage::Compute);
    // orbisport (2026-11-13, debug): ORBIS_DUMP_CS_TABLE=<hash>: for the first 6 dispatches of that
    // compute shader, the table its user data SGPR0:1 points to (64 dwords), when recorded and again
    // once the GPU has passed it, to see stale or late-written dispatch constants.
    {
        static const u32 dump_hash = [] {
            const char* e = std::getenv("ORBIS_DUMP_CS_TABLE");
            return e ? static_cast<u32>(std::strtoul(e, nullptr, 16)) : 0u;
        }();
        static int dumped = 0;
        static u64 dump_seen = 0;
        const bool dump_this = dump_hash && static_cast<u32>(cs.pgm_hash) == dump_hash &&
                               (dump_seen++ < 6 || (dump_seen % 200 == 0 && dumped < 60));
        if (dump_this) {
            const int n = ++dumped;
            const VAddr table = cs_program.user_data[0] | (VAddr(cs_program.user_data[1] & 0xffff) << 32);
            const auto print = [n, table, ud = cs_program.user_data](const char* when) {
                std::printf("CS table #%d (%s): ud %08x %08x %08x %08x %08x %08x %08x %08x, table %#llx:", n,
                            when, ud[0], ud[1], ud[2], ud[3], ud[4], ud[5], ud[6], ud[7],
                            static_cast<unsigned long long>(table));
                if (table) {
                    const u32* t = reinterpret_cast<const u32*>(table);
                    for (int i = 0; i < 64; ++i) {
                        std::printf("%s%08x", i % 8 == 0 ? "\n   " : " ", t[i]);
                    }
                    // the tables its dwords 2-3 and 6-7 point to (Ghost of Tsushima's cs b5500bd4
                    // takes loop bounds and a lane mask from them)
                    for (int p : {2, 6}) {
                        const VAddr sub = t[p] | (VAddr(t[p + 1] & 0xffff) << 32);
                        std::printf("\n   -> dwords %d-%d point to %#llx:", p, p + 1,
                                    static_cast<unsigned long long>(sub));
                        if (sub >> 32 == table >> 32 && sub) {
                            const u32* s = reinterpret_cast<const u32*>(sub);
                            for (int i = 0; i < 64; ++i) {
                                std::printf("%s%08x", i % 8 == 0 ? "\n      " : " ", s[i]);
                            }
                        }
                    }
                }
                std::printf("\n");
                std::fflush(stdout);
            };
            print("recorded");
            scheduler.DeferOperation([print] { print("GPU past it"); });
        }
    }
    // After the resource binding: its transfers (image uploads, downloads) mark themselves.
    const auto mark = [&] {
        if (auto* profiler = GpuProfiler::Get()) {
            profiler->Mark(cs.pgm_hash ^ 0xD15Aull, [&] {
                return fmt::format("dispatch cs {:016x} ({}x{}x{} groups)", cs.pgm_hash,
                                   cs_program.dim_x, cs_program.dim_y, cs_program.dim_z);
            });
        }
    };
    if (upscaler->Enabled()) {
        upscaler->OnDispatch(cs.pgm_hash);
    }
    if (ExecuteShaderHLE(cs, Regs(), cs_program, *this)) {
        return;
    }

    dispatch_indirect = false;
    ProducerTrace::BeginRecord(cs.pgm_hash);
    DrawRecProf::Lap(DrawRecProf::Head);
    if (!BindResources(pipeline)) {
        // orbisport (2026-12-01, diag): see DrawIndirectRecord.
        static std::atomic<u32> dropped{0};
        // Compute image copies / clears return false by design (done another way).
        const bool handled_elsewhere = IsComputeImageCopy(pipeline) || IsComputeMetaClear(pipeline) ||
                                       IsComputeImageClear(pipeline);
        if (const u32 n = handled_elsewhere ? 0u : dropped.fetch_add(1);
            !handled_elsewhere && (n < 32 || (n & (n - 1)) == 0)) {
            std::printf("Dispatch dropped (resources not bound): cs %08x (#%u)\n", u32(cs.pgm_hash),
                        n + 1);
            std::fflush(stdout);
        }
        return;
    }
    ProducerTrace::EndRecord(scheduler.CurrentTick());
    PollProducerTrace(scheduler);
    DrawRecProf::Lap(DrawRecProf::BindSetup);

    if (needs_barrier) {
        runtime.FlushBarriers();
    }

    scheduler.EndRendering();
    DrawRecProf::Lap(DrawRecProf::BeginPass);
    mark();
    pipeline->BindResources(set_writes, push_data);
    DrawRecProf::Lap(DrawRecProf::Descriptors);

    const vk::Pipeline handle = pipeline->Handle();
    const u32 dim_x = cs_program.dim_x, dim_y = cs_program.dim_y, dim_z = cs_program.dim_z;
    if (DispatchCensusOn()) {
        DispatchCensusNote(cs, dim_x, dim_y, dim_z, false);
    }
    // orbisport (2026-11-14, debug): ORBIS_TRACE_DISPATCH_BUFFERS=<hash>: the dispatch size and
    // the V# (base, size, stride) of every buffer of that compute shader, first 40 dispatches.
    {
        static const u32 trace_hash = [] {
            const char* e = std::getenv("ORBIS_TRACE_DISPATCH_BUFFERS");
            return e && *e ? static_cast<u32>(std::strtoul(e, nullptr, 16)) : 0u;
        }();
        static int traced = 0;
        if (trace_hash && static_cast<u32>(cs.pgm_hash) == trace_hash && traced < 40) {
            ++traced;
            std::printf("Dispatch %08x: %u x %u x %u groups;", trace_hash, dim_x, dim_y, dim_z);
            for (const auto& desc : cs.buffers) {
                if (desc.IsSpecial()) {
                    continue;
                }
                const auto vsharp = desc.GetSharp(cs);
                std::printf(" [%s %#llx size %llu stride %u]", desc.is_written ? "W" : "R",
                            (unsigned long long)vsharp.base_address,
                            (unsigned long long)vsharp.GetSize(), vsharp.GetStride());
            }
            // orbisport (2026-11-15): the live table behind user data SGPR0-1: dwords 8-11 now, and
            // the previous dispatch's table dwords 8-11 re-read now (written late by the CPU?).
            static u64 prev_table = 0;
            const u64 table = cs.user_data.size() >= 2
                                  ? (u64(cs.user_data[0]) | (u64(cs.user_data[1]) << 32)) & 0xFFFFFFFFFFFFull
                                  : 0;
            const auto dump = [&](const char* what, u64 t) {
                if (t && memory->IsValidGpuMapping(t, 12 * 4)) {
                    const u32* p = reinterpret_cast<const u32*>(t);
                    std::printf(" | %s table %#llx dw8-11 %08x %08x %08x %08x", what,
                                (unsigned long long)t, p[8], p[9], p[10], p[11]);
                }
            };
            dump("now", table);
            dump("prev, re-read", prev_table);
            prev_table = table;
            std::printf("\n");
            std::fflush(stdout);
        }
    }
    if (ArgWritersTraceOn()) {
        for (const auto& desc : cs.buffers) {
            if (desc.IsSpecial() || !desc.is_written) {
                continue;
            }
            const auto vsharp = desc.GetSharp(cs);
            if (vsharp.GetSize() <= 64 && vsharp.base_address) {
                ArgWritersNoteRecord(vsharp.base_address, static_cast<u32>(cs.pgm_hash), dim_x);
            }
        }
    }
    // orbisport (2026-11-16, debug): ORBIS_TRACE_DISPATCH_WRITES=<lo>,<hi> (hex): every dispatch, any
    // shader, whose writable buffers overlap [lo, hi): hash, groups and the overlapping V#s. Each
    // (hash, base) pair once, 120 lines. GoT: who writes the per-item records that DMA_DATA copies
    // into the foliage card draws' instance counts (0 when copied)?
    {
        static const std::pair<VAddr, VAddr> wr = [] {
            const char* e = std::getenv("ORBIS_TRACE_DISPATCH_WRITES");
            if (!e || !*e) {
                return std::pair<VAddr, VAddr>{0, 0};
            }
            char* end = nullptr;
            const VAddr lo = std::strtoull(e, &end, 16);
            const VAddr hi = (end && *end == ',') ? std::strtoull(end + 1, nullptr, 16) : lo;
            return std::pair<VAddr, VAddr>{lo, hi};
        }();
        if (wr.second > wr.first) {
            static std::mutex m;
            static std::unordered_set<u64> seen;
            static int lines = 0;
            for (const auto& desc : cs.buffers) {
                if (desc.IsSpecial() || !desc.is_written) {
                    continue;
                }
                const auto vsharp = desc.GetSharp(cs);
                const VAddr b = vsharp.base_address, e = b + vsharp.GetSize();
                if (e <= wr.first || b >= wr.second) {
                    continue;
                }
                // ORBIS_TRACE_DISPATCH_WRITES_MAX=<bytes>: only written V#s up to that size
                static const u64 max_size = [] {
                    const char* m = std::getenv("ORBIS_TRACE_DISPATCH_WRITES_MAX");
                    return m ? std::strtoull(m, nullptr, 0) : ~0ull;
                }();
                if (vsharp.GetSize() > max_size) {
                    continue;
                }
                std::scoped_lock lk{m};
                const u64 key = (u64(static_cast<u32>(cs.pgm_hash)) << 32) ^ b;
                if (lines < 120 && seen.insert(key).second) {
                    ++lines;
                    std::printf("DispatchWrite cs %08x: %u x %u x %u groups writes %#llx..%#llx "
                                "(stride %u)\n",
                                static_cast<u32>(cs.pgm_hash), dim_x, dim_y, dim_z,
                                (unsigned long long)b, (unsigned long long)e, vsharp.GetStride());
                    std::fflush(stdout);
                }
            }
        }
    }
    // GMM diagnostics (ORBIS_GMM_WATCH_CS=<hash>): the V# ranges of every dispatch of that shader,
    // matched against GMM release rounds (ORBIS_GMM_LOG=1).
    if (const u32 watch = VideoCore::BufferCache::GmmWatchHash();
        watch && static_cast<u32>(cs.pgm_hash) == watch) {
        for (const auto& desc : cs.buffers) {
            if (desc.IsSpecial()) {
                continue;
            }
            const auto vsharp = desc.GetSharp(cs);
            buffer_cache.GmmWatchNote(vsharp.base_address, vsharp.GetSize(), desc.is_written ? 'W' : 'R');
        }
    }
    if (FrameCapture::Active()) {
        FrameCapture::Dispatch(cs.pgm_hash, dim_x, dim_y, dim_z);
    }
    if (GpuCheckpointsOn()) {
        RecordCheckpoint(scheduler, 1, s_recent_dispatch_counter.load(std::memory_order_relaxed) + 1,
                         cs.pgm_hash);
    }
    if (const auto& dac = DrawnArgsConfig(); dac.cs && u32(cs.pgm_hash) == dac.cs) {
        // ORBIS_TRACE_DRAWN_ARGS: first dispatch of the rewriting compute in a new frame: snapshot
        // the args the previous frame's watched draws used, before this dispatch changes them.
        const u64 f = g_presented_frames.load(std::memory_order_relaxed);
        std::vector<VAddr> addrs;
        std::vector<std::pair<VAddr, u32>> insts;
        u32 report = 0;
        {
            std::scoped_lock lk{g_drawn_args_mutex};
            if (f != g_drawn_args_frame) {
                if (g_drawn_args_frame != ~0ull && g_drawn_args_reported < dac.frames) {
                    addrs.swap(g_drawn_args);
                    insts.swap(g_drawn_inst);
                    report = ++g_drawn_args_reported;
                }
                g_drawn_args.clear();
                g_drawn_inst.clear();
                g_drawn_args_frame = f;
            }
        }
        if (!addrs.empty()) {
            scheduler.EndRendering();
            static constexpr u32 MaxRecs = 128, RecBytes = 40;
            const u64 inst_base = addrs.size() * 4;
            auto rb = std::make_shared<VideoCore::Buffer>(
                instance, 0, inst_base + addrs.size() * MaxRecs * RecBytes,
                VideoCore::MemoryType::HostCached, "drawn args");
            for (size_t i = 0; i < addrs.size(); ++i) {
                const auto [b, o] = buffer_cache.ObtainBuffer(addrs[i], 4, false);
                const vk::BufferCopy c{.srcOffset = o, .dstOffset = i * 4, .size = 4};
                runtime.CopyBuffer(b, rb.get(), std::span{&c, 1});
                if (i < insts.size() && insts[i].first) {
                    const auto [ib, io] = buffer_cache.ObtainBuffer(insts[i].first, MaxRecs * RecBytes, false);
                    const vk::BufferCopy ci{.srcOffset = io, .dstOffset = inst_base + i * MaxRecs * RecBytes,
                                            .size = MaxRecs * RecBytes};
                    runtime.CopyBuffer(ib, rb.get(), std::span{&ci, 1});
                }
            }
            scheduler.DeferOperation([rb, addrs, insts, report, f, inst_base] {
                const u8* base = rb->mapped_data.data();
                const u32* w = reinterpret_cast<const u32*>(base);
                u64 total = 0;
                u32 zero = 0;
                std::string vals;
                for (size_t i = 0; i < addrs.size(); ++i) {
                    total += w[i];
                    zero += w[i] == 0;
                    vals += ' ';
                    vals += std::to_string(w[i]);
                    // the set of the draw's instance records (sorted, so their order does not
                    // matter): hash of the first min(count, 128) records
                    if (i < insts.size() && insts[i].first) {
                        const u32 n = std::min<u32>(w[i], MaxRecs);
                        std::vector<std::array<u32, RecBytes / 4>> recs(n);
                        std::memcpy(recs.data(), base + inst_base + i * MaxRecs * RecBytes, n * RecBytes);
                        std::sort(recs.begin(), recs.end());
                        u64 h = 1469598103934665603ull;
                        for (const auto& r : recs) {
                            for (u32 x : r) {
                                h = (h ^ x) * 1099511628211ull;
                            }
                        }
                        char hb[40];
                        std::snprintf(hb, sizeof(hb), "/%04llx", (unsigned long long)(h & 0xffff));
                        vals += hb;
                        // single-instance draws: the raw record (which fields change per frame?)
                        if (n == 1 && i < 8) {
                            const u32* r = reinterpret_cast<const u32*>(base + inst_base + i * MaxRecs * RecBytes);
                            std::printf("DrawnRec #%u draw %zu:", report, i);
                            for (u32 k = 0; k < RecBytes / 4; ++k) {
                                std::printf(" %08x", r[k]);
                            }
                            std::printf("\n");
                        }
                    }
                }
                std::printf("DrawnArgs #%u (presented frame %llu): %zu draws, %u with 0 instances, "
                            "total %llu instances (count/set-hash):%s\n",
                            report, (unsigned long long)f, addrs.size(), zero,
                            (unsigned long long)total, vals.c_str());
                std::fflush(stdout);
            });
        }
    }
    // orbisport (2026-12-03) particle shadow step 2 (ORBIS_PARTICLE_SHADOW=2): a particle output
    // buffer the game just carved is zero-filled before the first dispatch that binds it, so the
    // slots past the real survivors read as dead particles (lifetime 0) next frame, when the
    // engine sizes the work by an upper bound instead of the GPU's count.
    // ORBIS_PS_TRACE readback (set below, used after the dispatch): where the const fix wrote,
    // the previous record, this record
    std::pair<VkBuffer, u64> ps_trace_dst{VK_NULL_HANDLE, 0};
    u64 ps_trace_prev = 0, ps_trace_rec = 0;
    int ps_trace_n = 0;
    bool ps_trace_child = false;
    if (orbisgpu_ps_enabled() >= 2) {
        // The zero-fill is off by default (2026-12-03 run: emitters leave some fields of a new
        // particle as they find them, e.g. the previous position used for motion stretching, so
        // zeroed slots stretched new dash particles to the world origin). The GPU-side true count
        // below makes the threads past the real particles inert by the shaders' own bound.
        static const bool ps_fill = [] {
            const char* e = std::getenv("ORBIS_PS_FILL");
            return e && e[0] == '1';
        }();
        for (const auto& desc : cs.buffers) {
            if (!ps_fill) {
                break;
            }
            if (desc.IsSpecial()) {
                continue;
            }
            const auto v = desc.GetSharp(cs);
            u32 fill = 0;
            if (!v.base_address || !ParticleShadow::TakeFill(v.base_address, &fill)) {
                continue;
            }
            fill &= ~3u;
            if (!fill) {
                continue;
            }
            const auto [fbuf, foff] = buffer_cache.ObtainBuffer(v.base_address, fill, false);
            scheduler.Record([b = fbuf->Handle(), foff, fill](vk::CommandBuffer cmdbuf) {
                Scheduler::RecordFullBarrier(cmdbuf);
                cmdbuf.fillBuffer(b, foff, fill, 0);
                Scheduler::RecordFullBarrier(cmdbuf);
            });
        }
        // Step 3, GPU side: this dispatch binds a system's record; its constant block's +8 holds
        // the CPU's upper bound; the true old count is the previous record's +4, already written
        // by the GPU in command order. Copy it into the bound constant block (+8 past the
        // binding's alignment adjust), so the shaders' bound tid < const+8 + emitted is exact.
        // Constant block snapshot (ORBIS_PS_CBSNAP=0: off): the CPU no longer waits for the GPU,
        // so it may already have rewritten the system's constant block (same address every
        // frame) with the next frame's values; this frame's bytes, taken at the record carve, are
        // written into the bound copy (inline in the command buffer) before the dispatch. The
        // const fix below then puts the true count at +8.
        static const bool ps_cbsnap = [] { // off by default: ORBIS_PS_RACE measured 0 input races
            const char* e = std::getenv("ORBIS_PS_CBSNAP");
            return e && e[0] == '1';
        }();
        {
            u64 snap_rec = 0;
            for (const auto& desc : cs.buffers) {
                if (desc.IsSpecial()) {
                    continue;
                }
                const auto v = desc.GetSharp(cs);
                if (v.GetSize() == 48 && ParticleShadow::Watched(v.base_address)) {
                    snap_rec = v.base_address;
                    break;
                }
            }
            u64 scb = 0;
            u32 slen = 0;
            std::array<u8, 0x60> snap{};
            if (snap_rec && ParticleShadow::CbSnapshotFor(snap_rec, &scb, snap.data(), &slen)) {
                bool changed = false;
                if (const u8* p = umm_phys_backing(scb, slen)) {
                    changed = std::memcmp(p, snap.data(), slen) != 0;
                }
                bool applied = false;
                boost::container::small_vector<std::pair<VkBuffer, u64>, 4> snap_done;
                for (u32 i = 0; ps_cbsnap && i < cs.buffers.size(); ++i) {
                    const auto& desc = cs.buffers[i];
                    if (desc.IsSpecial()) {
                        continue;
                    }
                    const auto bv = desc.GetSharp(cs);
                    if (!bv.base_address || bv.base_address > scb ||
                        scb + slen > bv.base_address + bv.GetSize()) {
                        continue;
                    }
                    for (const auto& w : set_writes) {
                        if (!w.pBufferInfo || (w.descriptorType != vk::DescriptorType::eStorageBuffer &&
                                               w.descriptorType != vk::DescriptorType::eUniformBuffer)) {
                            continue;
                        }
                        if (i < w.dstBinding || i >= w.dstBinding + w.descriptorCount) {
                            continue;
                        }
                        const auto& bi = w.pBufferInfo[i - w.dstBinding];
                        const u64 dst = bi.offset + push_data.buf_offsets[i] + (scb - bv.base_address);
                        if (!bi.buffer || (dst & 3) ||
                            (bi.range != VK_WHOLE_SIZE && dst + slen > bi.offset + bi.range)) {
                            break;
                        }
                        const std::pair<VkBuffer, u64> key{static_cast<VkBuffer>(bi.buffer), dst};
                        if (std::find(snap_done.begin(), snap_done.end(), key) == snap_done.end()) {
                            snap_done.push_back(key);
                            scheduler.Record([b = bi.buffer, dst, snap, slen](vk::CommandBuffer cmdbuf) {
                                Scheduler::RecordFullBarrier(cmdbuf);
                                cmdbuf.updateBuffer(b, dst, slen, snap.data());
                                Scheduler::RecordFullBarrier(cmdbuf);
                            });
                        }
                        applied = true;
                        break;
                    }
                }
                ParticleShadow::NoteCbSnap(applied, changed);
            }
        }
        static const bool ps_constfix = [] { // ORBIS_PS_CONSTFIX=0: off (A/B test)
            const char* e = std::getenv("ORBIS_PS_CONSTFIX");
            return !(e && e[0] == '0');
        }();
        static const bool ps_fixup_engine = [] { // ORBIS_PS_FIXUP_ENGINE=1: use generic fixup engine
            const char* e = std::getenv("ORBIS_PS_FIXUP_ENGINE");
            return e && e[0] == '1';
        }();
        // Patch one 4-byte dword at `target_cb + cb_off` from `src_va` across every binding
        // covering `[target_cb, target_cb + cb_off + 4)`. Same buffer + offset patched once.
        auto patch_cb_u32 = [&](u64 target_cb, u32 cb_off, u64 src_va,
                                std::pair<VkBuffer, u64>* out_dst,
                                const char* fixup_tag) -> bool {
            bool done = false;
            boost::container::small_vector<std::pair<VkBuffer, u64>, 4> patched;
            vk::Buffer sbuf_handle{};
            vk::DeviceAddress src_bda = 0;
            u64 soff = 0;
            bool obtained = false;
            for (u32 i = 0; i < cs.buffers.size(); ++i) {
                const auto& desc = cs.buffers[i];
                if (desc.IsSpecial()) {
                    continue;
                }
                const auto bv = desc.GetSharp(cs);
                if (!bv.base_address || bv.base_address > target_cb ||
                    target_cb + cb_off + 4 > bv.base_address + bv.GetSize()) {
                    continue;
                }
                const u64 in_binding = target_cb - bv.base_address;
                for (const auto& w : set_writes) {
                    if (!w.pBufferInfo || (w.descriptorType != vk::DescriptorType::eStorageBuffer &&
                                           w.descriptorType != vk::DescriptorType::eUniformBuffer)) {
                        continue;
                    }
                    if (i < w.dstBinding || i >= w.dstBinding + w.descriptorCount) {
                        continue;
                    }
                    const auto& bi = w.pBufferInfo[i - w.dstBinding];
                    if (!bi.buffer) {
                        break;
                    }
                    const u64 dst_off = bi.offset + push_data.buf_offsets[i] + in_binding + cb_off;
                    if (bi.range != VK_WHOLE_SIZE && dst_off + 4 > bi.offset + bi.range) {
                        break; // outside what this binding exposes
                    }
                    const std::pair<VkBuffer, u64> key{static_cast<VkBuffer>(bi.buffer), dst_off};
                    if (std::find(patched.begin(), patched.end(), key) != patched.end()) {
                        done = true;
                        break;
                    }
                    patched.push_back(key);
                    if (out_dst) {
                        *out_dst = key;
                    }
                    if (!obtained) {
                        const auto [sbuf, off] = buffer_cache.ObtainBuffer(src_va, 4, false);
                        sbuf_handle = sbuf->Handle();
                        src_bda = sbuf->BufferDeviceAddress() + off;
                        soff = off;
                        obtained = true;
                    }
                    if (ps_fixup_engine && gpu_fixup) {
                        const vk::DeviceAddress dst_base = ResolveBufferDeviceAddress(bi.buffer);
                        const RingBinding* rb = FindRingBinding(cs, i);
                        const bool fresh_unique =
                            constant_ring && (bi.buffer == constant_ring->Handle()) && rb &&
                            !rb->reused;
                        // 2026-12-04 (second boot crash, GPU write fault in the arena range with only
                        // 33 MiB resident): the source is read through a raw address, which faults
                        // on an unbacked sparse block (the copy below reads 0 there instead).
                        if (dst_base && src_bda && buffer_cache.FixupRangeResident(src_va, src_va + 4)) {
                            const u64 dst_bda = dst_base + dst_off;
                            const std::array<GpuFixup::Op, 2> ops{{
                                GpuFixup::Op::LoadU32(0, src_bda),
                                GpuFixup::Op::StoreU32(dst_bda, 0),
                            }};
                            const std::pair<u64, u64> src_range{src_va, 4};
                            if (gpu_fixup->EnqueueTask(fixup_tag, ops, std::span{&src_range, 1},
                                                       dst_bda, 4, fresh_unique)) {
                                done = true;
                                break;
                            }
                        }
                        // 2026-12-04: not a safe fixup target (see ResolveBufferDeviceAddress) or
                        // the engine declined it: the ordered copy below, as with the engine off.
                        // Before this the fix was silently dropped here.
                    }
                    scheduler.Record([src = sbuf_handle, soff, dst = bi.buffer,
                                      dst_off](vk::CommandBuffer cmdbuf) {
                        PsBarrierBeforeCopy(cmdbuf); // 2026-12-04: narrow (ORBIS_PS_NARROW)
                        cmdbuf.copyBuffer(src, dst,
                                          vk::BufferCopy{.srcOffset = soff, .dstOffset = dst_off, .size = 4});
                        PsBarrierAfterCopyToShaders(cmdbuf);
                    });
                    done = true;
                    break;
                }
            }
            return done;
        };
        u64 ps_cb = 0, ps_prev = 0, ps_rec = 0;
        bool ps_want = false;
        boost::container::small_vector<u64, 16> ps_buf_vas;
        const bool ps_child_on = orbisgpu_ps_gpu_child_enabled() != 0;
        if (ps_constfix || ps_child_on) {
            for (const auto& desc : cs.buffers) {
                if (desc.IsSpecial()) {
                    continue;
                }
                const auto v = desc.GetSharp(cs);
                if (!v.base_address) {
                    continue;
                }
                if (ps_child_on) {
                    ps_buf_vas.push_back(v.base_address);
                }
                if (!ps_rec && v.GetSize() == 48 && ParticleShadow::Watched(v.base_address)) {
                    ps_rec = v.base_address;
                }
            }
            if (ps_constfix && ps_rec && ParticleShadow::ConstFixFor(ps_rec, &ps_cb, &ps_prev)) {
                ps_want = true;
            }
        }
        if (ps_want) {
            ParticleShadow::NoteConstFix(patch_cb_u32(ps_cb, 8, ps_prev + 4, &ps_trace_dst, "ps_const"));
        }
        ParticleShadow::ChildFixInfo ps_cf{};
        bool ps_child_want = false;
        if (ps_child_on && ps_rec &&
            ParticleShadow::ChildFixFor(ps_rec, ps_buf_vas.data(),
                                        static_cast<u32>(ps_buf_vas.size()), &ps_cf)) {
            ps_child_want = true;
            std::pair<VkBuffer, u64> child_dst{};
            const bool cdone =
                patch_cb_u32(ps_cf.cb, 12, ps_cf.parent_record + 4, &child_dst, "ps_child");
            ParticleShadow::NoteChildFix(cdone, ps_cf.mode1);
            if (child_dst.first) {
                ps_trace_dst = child_dst;
                ps_trace_child = true;
            }
        }
        // Diagnostic (ORBIS_PS_TRACE=<hex hash>): the first 40 dispatches of one shader: const fix
        // and child fix decisions, every buffer binding (address, size) vs the constant block.
        static const u32 ps_trace = [] {
            const char* e = std::getenv("ORBIS_PS_TRACE");
            return e ? static_cast<u32>(std::strtoul(e, nullptr, 16)) : 0u;
        }();
        static int ps_traced = 0;
        if (ps_trace && static_cast<u32>(cs.pgm_hash) == ps_trace && ps_traced < 40) {
            ++ps_traced;
            const u64 trace_cb = ps_child_want ? ps_cf.cb : ps_cb;
            std::printf("PS trace %08x #%d: const fix %s, cb %llx, prev record %llx",
                        ps_trace, ps_traced, ps_want ? "wanted" : "not wanted",
                        (unsigned long long)ps_cb, (unsigned long long)ps_prev);
            if (ps_child_want) {
                std::printf(", child fix wanted (cb %llx+0xc <- prec %llx+4, pbout %llx%s)",
                            (unsigned long long)ps_cf.cb, (unsigned long long)ps_cf.parent_record,
                            (unsigned long long)ps_cf.parent_bout,
                            ps_cf.mode1 ? ", mode1" : "");
            }
            std::printf("; bindings:");
            for (u32 i = 0; i < cs.buffers.size(); ++i) {
                const auto& desc = cs.buffers[i];
                if (desc.IsSpecial()) {
                    std::printf(" [%u special]", i);
                    continue;
                }
                const auto bv = desc.GetSharp(cs);
                if (bv.GetSize() == 48 && !ps_trace_rec) {
                    ps_trace_rec = bv.base_address;
                }
                std::printf(" [%u %llx +%llu%s]", i, (unsigned long long)bv.base_address,
                            (unsigned long long)bv.GetSize(),
                            (trace_cb && bv.base_address <= trace_cb &&
                             trace_cb < bv.base_address + bv.GetSize())
                                ? " HOLDS CB" : "");
            }
            std::printf("\n");
            std::fflush(stdout);
            ps_trace_prev = ps_child_want ? ps_cf.parent_record : ps_prev;
            ps_trace_n = ps_traced;
        }
        // Diagnostic (ORBIS_PS_RACE=1): for 1 in 8 particle dispatches, every input binding of
        // <= 4 KiB: its guest bytes now (recording) vs the bytes bound right before it runs (a GPU
        // copy recorded just before the dispatch). A difference = the CPU rewrote that input
        // between recording and execution (no wait anymore) -> which input races.
        static const bool ps_race = [] {
            const char* e = std::getenv("ORBIS_PS_RACE");
            return e && e[0] == '1';
        }();
        static u32 ps_race_sample = 0;
        u64 race_rec = 0;
        if (ps_race) {
            for (const auto& desc : cs.buffers) {
                if (!desc.IsSpecial()) {
                    const auto v = desc.GetSharp(cs);
                    if (v.GetSize() == 48 && ParticleShadow::Watched(v.base_address)) {
                        race_rec = v.base_address;
                        break;
                    }
                }
            }
        }
        if (race_rec && (++ps_race_sample & 7) == 0) {
            static std::shared_ptr<VideoCore::Buffer> race_ring;
            static u32 race_next = 0;
            constexpr u32 kRaceSlot = 4096, kRaceSlots = 2048; // 8 MiB
            if (!race_ring) {
                race_ring = std::make_shared<VideoCore::Buffer>(
                    instance, 0, u64{kRaceSlot} * kRaceSlots, VideoCore::MemoryType::HostCached,
                    "particle race diag");
            }
            struct RaceItem {
                u32 binding, size, slot, ig_lo, ig_hi;
                bool ring;
                std::vector<u8> at_record;
            };
            std::vector<RaceItem> items;
            const vk::Buffer ring_handle = constant_ring ? constant_ring->Handle() : vk::Buffer{};
            for (u32 i = 0; i < cs.buffers.size(); ++i) {
                const auto& desc = cs.buffers[i];
                if (desc.IsSpecial()) {
                    continue;
                }
                const auto bv = desc.GetSharp(cs);
                const u32 size = static_cast<u32>(bv.GetSize());
                if (!bv.base_address || size == 0 || size > kRaceSlot || bv.base_address == race_rec ||
                    ParticleShadow::IsBout(bv.base_address) || ParticleShadow::Watched(bv.base_address)) {
                    continue; // GPU-written: the record, particle buffers (A in / B out)
                }
                const vk::DescriptorBufferInfo* found = nullptr;
                for (const auto& w : set_writes) {
                    if (w.pBufferInfo && i >= w.dstBinding && i < w.dstBinding + w.descriptorCount &&
                        (w.descriptorType == vk::DescriptorType::eStorageBuffer ||
                         w.descriptorType == vk::DescriptorType::eUniformBuffer)) {
                        found = &w.pBufferInfo[i - w.dstBinding];
                        break;
                    }
                }
                if (!found || !found->buffer) {
                    continue;
                }
                RaceItem it{i, size, (race_next++ % kRaceSlots) * kRaceSlot, 0, 0,
                            found->buffer == ring_handle, std::vector<u8>(size)};
                if (!ParticleShadow::SafeReadGuest(bv.base_address, it.at_record.data(), size)) {
                    continue;
                }
                if (ps_cb && ps_cb >= bv.base_address && ps_cb + 12 <= bv.base_address + size) {
                    it.ig_lo = static_cast<u32>(ps_cb - bv.base_address) + 8; // the const fix
                    it.ig_hi = it.ig_lo + 4;
                }
                const u64 src_off = found->offset + push_data.buf_offsets[i];
                scheduler.Record([src = found->buffer, src_off, dst = race_ring->Handle(),
                                  slot = it.slot, size](vk::CommandBuffer cmdbuf) {
                    Scheduler::RecordFullBarrier(cmdbuf);
                    cmdbuf.copyBuffer(src, dst, vk::BufferCopy{.srcOffset = src_off, .dstOffset = slot, .size = size});
                    Scheduler::RecordFullBarrier(cmdbuf);
                });
                items.push_back(std::move(it));
            }
            if (!items.empty()) {
                scheduler.DeferOperation([ring = race_ring, items = std::move(items),
                                          h = static_cast<u32>(cs.pgm_hash)] {
                    for (const auto& it : items) {
                        ring->Invalidate(it.slot, it.size);
                        ParticleShadow::NoteRaceCheck(h, it.binding, it.size, it.ring,
                                                      it.at_record.data(),
                                                      ring->mapped_data.data() + it.slot, it.ig_lo,
                                                      it.ig_hi);
                    }
                });
            }
        }
    }
    if (gpu_fixup) {
        if (GpuFixup::HasRules(GpuFixup::Trigger::BeforeCompute)) {
            DispatchFixupRules(static_cast<u8>(GpuFixup::Trigger::BeforeCompute), cs, push_data);
        }
        // 2026-12-04: an inline fixup dispatch binds its own pipeline, push descriptors and push
        // constants on the compute bind point; this dispatch's own (recorded by BindResources
        // above) must be recorded again, or it runs with the fixup's buffers (device losses at
        // inFamous boot, particles wrong at the start / end of the dash).
        if (gpu_fixup->FlushInline()) {
            pipeline->BindResources(set_writes, push_data);
        }
    }
    scheduler.Record([=](vk::CommandBuffer cmdbuf) {
        if (Scheduler::FullBarriers()) {
            Scheduler::RecordFullBarrier(cmdbuf);
        }
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, handle);
        cmdbuf.dispatch(dim_x, dim_y, dim_z);
        if (Scheduler::FullBarriers()) {
            Scheduler::RecordFullBarrier(cmdbuf);
        }
    });
    DrawRecProf::Lap(DrawRecProf::Record);
    // orbisport (2026-12-03) particle shadow (src/gpu/particle_shadow.h): a 48-byte binding the
    // game registered as a particle record is copied to host memory right after this dispatch,
    // and handed to the shadow when the GPU is done with it (DeferOperation): no wait anywhere.
    if (ps_trace_n && ps_trace_dst.first && ps_trace_prev && ps_trace_rec) {
        // ORBIS_PS_TRACE: after the dispatch, the const+8 the shader saw (where the fix wrote), the
        // previous record and this record, as the GPU left them.
        static std::shared_ptr<VideoCore::Buffer> tr;
        if (!tr) {
            tr = std::make_shared<VideoCore::Buffer>(instance, 0, 64 * 256,
                                                     VideoCore::MemoryType::HostCached, "ps trace");
        }
        const u32 slot = static_cast<u32>(ps_trace_n % 64) * 256;
        const auto [pb, po] = buffer_cache.ObtainBuffer(ps_trace_prev, 48, false);
        const auto [cb2, co] = buffer_cache.ObtainBuffer(ps_trace_rec, 48, false);
        scheduler.Record([cbuf = ps_trace_dst.first, coff = ps_trace_dst.second, pb = pb->Handle(),
                          po, cb2 = cb2->Handle(), co, dst = tr->Handle(), slot](vk::CommandBuffer cmdbuf) {
            Scheduler::RecordFullBarrier(cmdbuf);
            cmdbuf.copyBuffer(vk::Buffer{cbuf}, dst, vk::BufferCopy{.srcOffset = coff, .dstOffset = slot, .size = 4});
            cmdbuf.copyBuffer(pb, dst, vk::BufferCopy{.srcOffset = po, .dstOffset = slot + 64, .size = 48});
            cmdbuf.copyBuffer(cb2, dst, vk::BufferCopy{.srcOffset = co, .dstOffset = slot + 128, .size = 48});
            Scheduler::RecordFullBarrier(cmdbuf);
        });
        scheduler.DeferOperation([tr = tr, slot, n = ps_trace_n, is_child = ps_trace_child] {
            tr->Invalidate(slot, 256);
            u32 c8 = 0, p[12], r[12];
            std::memcpy(&c8, tr->mapped_data.data() + slot, 4);
            std::memcpy(p, tr->mapped_data.data() + slot + 64, 48);
            std::memcpy(r, tr->mapped_data.data() + slot + 128, 48);
            std::printf("PS trace readback #%d: %s seen %u; %s live %u; this record "
                        "emitted %u, live %u (survivors %d), instances %u%s\n",
                        n, is_child ? "const+0xc" : "const+8", c8,
                        is_child ? "parent record" : "previous record", p[1],
                        r[0], r[1], int(r[1]) - int(r[0]), r[3],
                        (!is_child && int(r[1]) - int(r[0]) > int(c8))
                            ? "  <-- MORE SURVIVORS THAN const+8" : "");
            std::fflush(stdout);
        });
    }
    if (ParticleShadow::Enabled()) {
        std::vector<PsPending> ps_now; // unbatched mode: recorded right after this dispatch
        bool ps_full = false;
        for (const auto& desc : cs.buffers) {
            if (desc.IsSpecial()) {
                continue;
            }
            const auto v = desc.GetSharp(cs);
            if (!v.base_address || v.GetSize() != 48 || !ParticleShadow::Watched(v.base_address)) {
                continue;
            }
            const auto [buf, off] = buffer_cache.ObtainBuffer(v.base_address, 48, false);
            const PsPending p{buf->Handle(), off, v.base_address};
            if (!PsCaptureBatch()) {
                ps_now.push_back(p);
                continue;
            }
            // 2026-12-04: queued; a later dispatch binding the same record replaces the entry,
            // so only the copy after its last writer in this submission is recorded
            std::scoped_lock lk{g_ps_cap_mutex};
            const auto [it, fresh] = g_ps_pending_index.try_emplace(v.base_address, g_ps_pending.size());
            if (fresh) {
                g_ps_pending.push_back(p);
            } else {
                g_ps_pending[it->second] = p;
            }
            ps_full = g_ps_pending.size() >= kPsBatchMax;
        }
        PsRecordCaptures(scheduler, instance, ps_now);
        if (ps_full) {
            PsFlushCaptures(scheduler, instance);
        }
        // Diagnostic (ORBIS_PS_INSTDIAG=1, any level): after a sim dispatch (binds a record and the
        // 12 MiB instance pool), copy the record and up to 64 of the system's render instances
        // (pool index = record dword2, written by the CPU at the carve; 96 bytes each) and scan
        // them when the GPU is done (origin / placeholder / NaN / huge). Samples systems whose
        // previous frame had < 64 particles (dying effects) and 1 in 32 of the others.
        static const bool ps_instdiag = [] {
            const char* e = std::getenv("ORBIS_PS_INSTDIAG");
            return e && e[0] == '1';
        }();
        if (ps_instdiag) {
            constexpr u64 kPool = 0x20000ull * 96;
            u64 rec_va = 0, pool_va = 0;
            for (const auto& desc : cs.buffers) {
                if (desc.IsSpecial()) {
                    continue;
                }
                const auto v = desc.GetSharp(cs);
                if (v.GetSize() == 48 && ParticleShadow::Watched(v.base_address)) {
                    rec_va = v.base_address;
                } else if (v.GetSize() == kPool) {
                    pool_va = v.base_address;
                }
            }
            static u32 inst_sample = 0;
            const u32 prev_live = rec_va && pool_va ? ParticleShadow::PrevLive(rec_va) : ~0u;
            if (rec_va && pool_va && (prev_live < 64 || (++inst_sample & 31) == 0)) {
                u32 idx = ~0u;
                if (const u8* p = umm_phys_backing(rec_va + 8, 4)) {
                    std::memcpy(&idx, p, 4);
                }
                if (idx < 0x20000u) {
                    static std::shared_ptr<VideoCore::Buffer> diag_ring;
                    static u32 diag_next = 0;
                    constexpr u32 kSlot = 6400, kSlots = 1280; // 48 B record + 64 x 96 B
                    if (!diag_ring) {
                        diag_ring = std::make_shared<VideoCore::Buffer>(
                            instance, 0, u64{kSlot} * kSlots, VideoCore::MemoryType::HostCached,
                            "particle instance diag");
                    }
                    const u32 slot = (diag_next++ % kSlots) * kSlot;
                    const u64 inst_bytes = std::min<u64>(64 * 96, kPool - u64{idx} * 96);
                    const auto [rb, ro] = buffer_cache.ObtainBuffer(rec_va, 48, false);
                    const auto [ib, io] = buffer_cache.ObtainBuffer(pool_va + u64{idx} * 96,
                                                                    static_cast<u32>(inst_bytes), false);
                    scheduler.Record([rb = rb->Handle(), ro, ib = ib->Handle(), io, inst_bytes,
                                      dst = diag_ring->Handle(), slot](vk::CommandBuffer cmdbuf) {
                        Scheduler::RecordFullBarrier(cmdbuf);
                        cmdbuf.copyBuffer(rb, dst, vk::BufferCopy{.srcOffset = ro, .dstOffset = slot, .size = 48});
                        cmdbuf.copyBuffer(ib, dst,
                                          vk::BufferCopy{.srcOffset = io, .dstOffset = slot + 64, .size = inst_bytes});
                        Scheduler::RecordFullBarrier(cmdbuf);
                    });
                    scheduler.DeferOperation([ring = diag_ring, slot, prev_live, inst_bytes,
                                              h = static_cast<u32>(cs.pgm_hash)] {
                        ring->Invalidate(slot, 64 + inst_bytes);
                        alignas(16) u8 inst[64 * 96] = {};
                        std::memcpy(inst, ring->mapped_data.data() + slot + 64, inst_bytes);
                        ParticleShadow::AnalyzeInstances(ring->mapped_data.data() + slot, inst,
                                                         prev_live, h);
                    });
                }
            }
        }
        // Level 2: this dispatch wrote a system's B out (it binds the record and the B out carved
        // with it). Slots past the GPU's live count get copies of real particles
        // (particle_tail_fill.comp), so child emitters sampling this buffer next frame over the
        // CPU's upper bound never land on stale slots (stretched / misplaced child particles).
        if (orbisgpu_ps_enabled() >= 2) {
            for (const auto& desc : cs.buffers) {
                if (desc.IsSpecial()) {
                    continue;
                }
                const auto v = desc.GetSharp(cs);
                ParticleShadow::TailInfo ti{};
                if (!v.base_address || v.GetSize() != 48 ||
                    !ParticleShadow::TailFor(v.base_address, &ti)) {
                    continue;
                }
                const u64 bout = ti.bout;
                const u32 bytes = ti.bytes, stride = ti.stride;
                bool binds_bout = false;
                for (const auto& d2 : cs.buffers) {
                    if (!d2.IsSpecial() && d2.GetSharp(cs).base_address == bout) {
                        binds_bout = true;
                        break;
                    }
                }
                const u32 alloc = bytes / stride;
                if (!binds_bout || alloc == 0) {
                    break;
                }
                struct TailPipe {
                    vk::UniqueDescriptorSetLayout set_layout;
                    vk::UniquePipelineLayout layout;
                    vk::UniquePipeline pipeline;
                };
                static TailPipe tail = [&] {
                    const auto device = instance.GetDevice();
                    TailPipe p;
                    std::array<vk::DescriptorSetLayoutBinding, 4> bindings{};
                    for (u32 i = 0; i < 4; ++i) {
                        bindings[i] = {.binding = i,
                                       .descriptorType = vk::DescriptorType::eStorageBuffer,
                                       .descriptorCount = 1,
                                       .stageFlags = vk::ShaderStageFlagBits::eCompute};
                    }
                    p.set_layout = Check(device.createDescriptorSetLayoutUnique({
                        .flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR,
                        .bindingCount = static_cast<u32>(bindings.size()),
                        .pBindings = bindings.data(),
                    }));
                    const vk::PushConstantRange range{.stageFlags = vk::ShaderStageFlagBits::eCompute,
                                                      .offset = 0,
                                                      .size = 8 * sizeof(u32)};
                    p.layout = Check(device.createPipelineLayoutUnique({
                        .setLayoutCount = 1,
                        .pSetLayouts = &*p.set_layout,
                        .pushConstantRangeCount = 1,
                        .pPushConstantRanges = &range,
                    }));
                    const auto module = CompileSPV(PARTICLE_TAIL_FILL_COMP, device);
                    p.pipeline = Check(device.createComputePipelineUnique(
                        {}, vk::ComputePipelineCreateInfo{
                                .stage = {.stage = vk::ShaderStageFlagBits::eCompute,
                                          .module = module,
                                          .pName = "main"},
                                .layout = *p.layout,
                            }));
                    device.destroyShaderModule(module);
                    return p;
                }();
                const u64 align = instance.StorageMinAlignment();
                const auto [rbuf, roff] = buffer_cache.ObtainBuffer(v.base_address, 48, false);
                const auto [pbuf, poff] = buffer_cache.ObtainBuffer(bout, bytes, false);
                const u64 roff_al = roff & ~(align - 1), poff_al = poff & ~(align - 1);
                const u64 rsize = (roff - roff_al) + 48, psize = (poff - poff_al) + bytes;
                std::array<u32, 8> pc{static_cast<u32>((roff - roff_al) / 4 + 1),
                                      static_cast<u32>((poff - poff_al) / 4), stride / 4, alloc,
                                      0, 0, 0, 0};
                // previous frame (a dying system's children sample where it just was); without
                // one, the current buffers stand in and has_prev stays 0
                vk::Buffer qrb = rbuf->Handle(), qpb = pbuf->Handle();
                u64 qroff_al = roff_al, qrsize = rsize, qpoff_al = poff_al, qpsize = psize;
                static const bool ps_tailprev = [] { // ORBIS_PS_TAILPREV=0: no previous-frame copies
                    const char* e = std::getenv("ORBIS_PS_TAILPREV");
                    return !(e && e[0] == '0');
                }();
                if (ps_tailprev && ti.prev_record && ti.prev_bout && ti.prev_bytes >= stride) {
                    const auto [prb, proff] = buffer_cache.ObtainBuffer(ti.prev_record, 48, false);
                    const auto [ppb, ppoff] = buffer_cache.ObtainBuffer(ti.prev_bout, ti.prev_bytes, false);
                    qrb = prb->Handle();
                    qpb = ppb->Handle();
                    qroff_al = proff & ~(align - 1);
                    qpoff_al = ppoff & ~(align - 1);
                    qrsize = (proff - qroff_al) + 48;
                    qpsize = (ppoff - qpoff_al) + ti.prev_bytes;
                    pc[4] = static_cast<u32>((proff - qroff_al) / 4 + 1);
                    pc[5] = static_cast<u32>((ppoff - qpoff_al) / 4);
                    pc[6] = ti.prev_bytes / stride;
                    pc[7] = 1;
                }
                scheduler.Record([rb = rbuf->Handle(), roff_al, rsize, pb = pbuf->Handle(), poff_al,
                                  psize, qrb, qroff_al, qrsize, qpb, qpoff_al, qpsize, pc,
                                  layout = *tail.layout,
                                  pipeline = *tail.pipeline](vk::CommandBuffer cmdbuf) {
                    Scheduler::RecordFullBarrier(cmdbuf);
                    const std::array<vk::DescriptorBufferInfo, 4> infos{{
                        {rb, roff_al, rsize},
                        {pb, poff_al, psize},
                        {qrb, qroff_al, qrsize},
                        {qpb, qpoff_al, qpsize},
                    }};
                    std::array<vk::WriteDescriptorSet, 4> writes{};
                    for (u32 i = 0; i < 4; ++i) {
                        writes[i] = {.dstBinding = i,
                                     .descriptorCount = 1,
                                     .descriptorType = vk::DescriptorType::eStorageBuffer,
                                     .pBufferInfo = &infos[i]};
                    }
                    cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
                    cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, layout, 0, writes);
                    cmdbuf.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0,
                                         sizeof(pc), pc.data());
                    cmdbuf.dispatch((pc[3] + 63) / 64, 1, 1);
                    Scheduler::RecordFullBarrier(cmdbuf);
                });
                break;
            }
        }
    }
    DebugState.IncDispatch();
    RecordRecentDispatch(cs.pgm_hash, dim_x, dim_y, dim_z, false);

    // orbisport (2026-11-16, debug): ORBIS_TRACE_DISPATCH_READBACK=<hash>[,<hash>...]: after a
    // dispatch of one of these shaders (any queue), the first 256 bytes of every buffer it writes
    // are copied to a host buffer, the GPU is waited for, and the values are printed: what an async
    // compute job (GoT's foliage culler 5065ed7b / a1b1859e on queue 5) really produced. From
    // ORBIS_TRACE_DISPATCH_READBACK_AFTER_S seconds (default 45), at most 60 dispatches. Stalls.
    {
        static const std::vector<u32> rb_hashes = [] {
            std::vector<u32> v;
            const char* e = std::getenv("ORBIS_TRACE_DISPATCH_READBACK");
            while (e && *e) {
                char* end = nullptr;
                const unsigned long h = std::strtoul(e, &end, 16);
                if (end == e) {
                    break;
                }
                v.push_back(static_cast<u32>(h));
                e = (*end == ',') ? end + 1 : end;
            }
            return v;
        }();
        static const auto rb_start = std::chrono::steady_clock::now();
        static const int rb_after_s = [] {
            const char* e = std::getenv("ORBIS_TRACE_DISPATCH_READBACK_AFTER_S");
            return e ? std::atoi(e) : 45;
        }();
        static std::atomic<int> rb_count{0};
        const u32 h32 = static_cast<u32>(cs.pgm_hash);
        if (!rb_hashes.empty() && std::find(rb_hashes.begin(), rb_hashes.end(), h32) != rb_hashes.end() &&
            std::chrono::steady_clock::now() - rb_start >= std::chrono::seconds(rb_after_s) &&
            rb_count.fetch_add(1) < 60) {
            static std::unique_ptr<VideoCore::Buffer> rb_buf;
            constexpr u64 RbSize = 64 * 1024;
            if (!rb_buf) {
                rb_buf = std::make_unique<VideoCore::Buffer>(instance, 0, RbSize,
                                                             VideoCore::MemoryType::HostCached,
                                                             "dispatch readback");
            }
            struct Range {
                VAddr addr;
                u32 size;
                u64 dst;
                u32 stride;
            };
            std::vector<Range> ranges;
            u64 dst_off = 0;
            // ORBIS_TRACE_DISPATCH_READBACK_READS=1: the read buffers too, compared with guest memory
            static const bool rb_reads = [] {
                const char* e = std::getenv("ORBIS_TRACE_DISPATCH_READBACK_READS");
                return e && e[0] == '1';
            }();
            for (const auto& desc : cs.buffers) {
                if (desc.IsSpecial() || (!desc.is_written && !rb_reads)) {
                    continue;
                }
                const auto v = desc.GetSharp(cs);
                const u32 sz = static_cast<u32>(std::min<u64>(v.GetSize(), 256));
                if (!sz || !v.base_address || dst_off + sz > RbSize) {
                    continue;
                }
                const auto [buf, off] = buffer_cache.ObtainBuffer(v.base_address, sz, false);
                const vk::BufferCopy copy{.srcOffset = off, .dstOffset = dst_off, .size = sz};
                runtime.CopyBuffer(buf, rb_buf.get(), std::span{&copy, 1});
                ranges.push_back({v.base_address, sz, dst_off, v.GetStride()});
                dst_off += (sz + 15) & ~15u;
            }
            scheduler.Finish();
            for (const auto& r : ranges) {
                const u32* w = reinterpret_cast<const u32*>(rb_buf->mapped_data.data() + r.dst);
                const u32 n = r.size / 4;
                u32 nz = 0;
                for (u32 i = 0; i < n; ++i) {
                    nz += w[i] != 0;
                }
                std::printf("DispatchReadback cs %08x queue %d groups %ux%ux%u: %#llx (stride %u): %u of "
                            "%u dwords non-zero:",
                            h32, g_dispatch_queue == ~0u ? -1 : int(g_dispatch_queue), dim_x, dim_y,
                            dim_z, (unsigned long long)r.addr, r.stride, nz, n);
                for (u32 i = 0; i < std::min<u32>(n, 24); ++i) {
                    std::printf(" %x", w[i]);
                }
                if (rb_reads) {
                    // guest memory (the CPU's bytes) vs the GPU's copy just read back
                    u32 diff = 0, first = ~0u;
                    std::vector<u32> g(n);
                    std::memcpy(g.data(), reinterpret_cast<const void*>(r.addr), n * 4);
                    for (u32 i = 0; i < n; ++i) {
                        if (g[i] != w[i]) {
                            ++diff;
                            first = std::min(first, i);
                        }
                    }
                    std::printf(" | guest memory differs in %u of %u dwords", diff, n);
                    if (diff) {
                        std::printf(" (first at dword %u: gpu %x guest %x)", first, w[first], g[first]);
                    }
                }
                std::printf("\n");
            }
            std::fflush(stdout);
        }
    }

    // spartanport diagnostics: ORBIS_DIAG_IMAGES=1 writes the images a dispatch read and wrote, after
    // it, while a frame capture records (ORBIS_CAPTURE_TRIGGER).
    static const bool diag_images = [] {
        const char* env = std::getenv("ORBIS_DIAG_IMAGES");
        return env && *env == '1';
    }();
    if (diag_images && FrameCapture::IsRecording()) {
        char tag[32];
        std::snprintf(tag, sizeof(tag), "cs%08x", static_cast<u32>(cs.pgm_hash));
        const auto images = bound_images;
        for (const auto image_id : images) {
            texture_cache.DiagDumpImage(image_id, tag);
        }
    }

    ResetBindings(true);
    scheduler.KickRecording();
}

void Rasterizer::DispatchIndirect(VAddr address, u32 offset, u32 size) {
    RENDERER_TRACE;
    // spartanport: handed to the recording thread like direct dispatches.
    const bool pipelined = UseDrawPipe() && !OrbisToggle::Disabled(OrbisToggle::PipelinedIndirectDraws);
    if (!pipelined) {
        DrainDrawPipe();
    }
    const ComputePipeline* pipeline = pipeline_cache.GetComputePipeline();
    if (!pipeline || SkipComputeShader(pipeline)) {
        return;
    }
    TraceQueueDispatch(pipeline->GetStage(Shader::SwStage::Compute).pgm_hash, true);
    ProducerTrace::NoteParse(pipeline->GetStage(Shader::SwStage::Compute).pgm_hash);
    if (pipelined) {
        const IndirectDraw indirect = {address + offset, 0, size, 1};
        PostDraw(pipeline, nullptr, false, 0, &CsRegs(), &indirect);
        return;
    }
    DispatchIndirectRecord(pipeline, address + offset, size);
}

void Rasterizer::DispatchIndirectRecord(const ComputePipeline* pipeline, VAddr address,
                                        u32 size) {
    if (DrawRecProf::On()) {
        DrawRecProf::NoteDispatch();
    }
    DrawRecProf::Scope prof_scope{false};
    scheduler.PopPendingOperations();
    const u32 offset = 0;

    dispatch_indirect = true;
    DrawRecProf::Lap(DrawRecProf::Head);
    ProducerTrace::BeginRecord(pipeline->GetStage(Shader::SwStage::Compute).pgm_hash);
    const bool bound = BindResources(pipeline);
    dispatch_indirect = false;
    const u64 cs_hash = pipeline->GetStage(Shader::SwStage::Compute).pgm_hash;
    if (DispatchCensusOn() && bound) {
        DispatchCensusNote(pipeline->GetStage(Shader::SwStage::Compute), 0, 0, 0, true);
    }
    if (!bound) {
        // orbisport (2026-12-01, diag): see DrawIndirectRecord.
        static std::atomic<u32> dropped{0};
        // Compute image copies / clears return false by design (done another way).
        const bool handled_elsewhere = IsComputeImageCopy(pipeline) || IsComputeMetaClear(pipeline) ||
                                       IsComputeImageClear(pipeline);
        if (const u32 n = handled_elsewhere ? 0u : dropped.fetch_add(1);
            !handled_elsewhere && (n < 32 || (n & (n - 1)) == 0)) {
            std::printf("Indirect dispatch dropped (resources not bound): cs %08x args %#llx (#%u)\n",
                        u32(cs_hash), static_cast<unsigned long long>(address), n + 1);
            std::fflush(stdout);
        }
        return;
    }
    // orbisport (2026-12-01, diag): indirect dispatches in frame captures too (guest copy of the
    // group counts; GPU-written counts may be newer on the GPU).
    if (FrameCapture::Active()) {
        FrameCapture::Dispatch(cs_hash, 0, 0, 0);
        char note[128];
        if (runtime_memory_is_mapped(address, 12)) {
            const u32* g = reinterpret_cast<const u32*>(address);
            std::snprintf(note, sizeof(note), " indirect: args %#llx guest [%u %u %u]",
                          static_cast<unsigned long long>(address), g[0], g[1], g[2]);
        } else {
            std::snprintf(note, sizeof(note), " indirect: args %#llx (unmapped)",
                          static_cast<unsigned long long>(address));
        }
        FrameCapture::Note(note);
    }
    ProducerTrace::EndRecord(scheduler.CurrentTick());
    PollProducerTrace(scheduler);

    VideoCore::SetArenaGrowthSource(0x494E44);   // indirect args: arena, not the stream buffer
    const auto [buffer, base] = buffer_cache.ObtainBuffer(address + offset, size, false);
    VideoCore::SetArenaGrowthSource(0);
    needs_barrier |= runtime.IsBufferAccessed(buffer, base, size);

    if (needs_barrier) {
        runtime.FlushBarriers();
    }

    scheduler.EndRendering();
    pipeline->BindResources(set_writes, push_data);

    const vk::Pipeline handle = pipeline->Handle();
    const vk::Buffer args = buffer->Handle();
    const u64 args_offset = base;
    if (GpuCheckpointsOn()) {
        RecordCheckpoint(scheduler, 1, s_recent_dispatch_counter.load(std::memory_order_relaxed) + 1,
                         pipeline->GetStage(Shader::SwStage::Compute).pgm_hash);
    }
    if (gpu_fixup) {
        if (GpuFixup::HasRules(GpuFixup::Trigger::BeforeCompute)) {
            DispatchFixupRules(static_cast<u8>(GpuFixup::Trigger::BeforeCompute),
                               pipeline->GetStage(Shader::SwStage::Compute), push_data);
        }
        if (gpu_fixup->FlushInline()) {
            pipeline->BindResources(set_writes, push_data); // the fixup replaced our bindings
        }
    }
    scheduler.Record([=](vk::CommandBuffer cmdbuf) {
        if (Scheduler::FullBarriers()) {
            Scheduler::RecordFullBarrier(cmdbuf);
        }
        cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, handle);
        cmdbuf.dispatchIndirect(args, args_offset);
        if (Scheduler::FullBarriers()) {
            Scheduler::RecordFullBarrier(cmdbuf);
        }
    });
    DebugState.IncDispatch();
    RecordRecentDispatch(pipeline->GetStage(Shader::SwStage::Compute).pgm_hash, 0, 0, 0, true);

    ResetBindings(true);
    scheduler.KickRecording();
}

// orbisport (2026-10-27): submit the recorded work to the GPU at the end of a guest submission, in
// stream order on the recording thread (no drain: stage A keeps going). inFamous sends ~100 small
// submissions per frame and we submitted to Vulkan about once per frame, so the GPU idled while
// the whole frame was translated and could not overlap that work.
void Rasterizer::FlushInOrder() {
    static const u8 no_data = 0;
    // The recording thread submits when it gets there (Scheduler::FlushDeferred): a plain Flush()
    // waited for it here and serialised the three stages (2.8-3.4 FPS, 2026-10-27).
    RunInOrder([](Rasterizer& self, const u8*) {
        self.scheduler.FlushDeferred();
        if (self.buffer_cache.ReadbackPrefetchMode() == 3) {
            self.buffer_cache.IssueReadbackPrefetches(false);
        }
    }, &no_data, 0);
}

u64 Rasterizer::Flush() {
    DrainDrawPipe();
    const u64 current_tick = scheduler.CurrentTick();
    SubmitInfo info{};
    scheduler.Flush(info);
    if (buffer_cache.ReadbackPrefetchMode() == 3) {
        buffer_cache.IssueReadbackPrefetches(true);
    }
    return current_tick;
}

void Rasterizer::Finish() {
    DrainDrawPipe();
    scheduler.Finish();
}

void Rasterizer::OnSubmit() {
    DrainDrawPipe();
    if (fault_process_pending) {
        fault_process_pending = false;
        buffer_cache.ProcessFaultBuffer();
    }
    texture_cache.ProcessDownloadImages();
    buffer_cache.GmmTick();   // orbisport GMM: cold arena memory goes before the texture GC runs
    texture_cache.RunGarbageCollector();
    runtime.TickFrame();
    // orbisport: the frame's work is recorded: copy back what the game reads next frame. Posted in
    // order to the draw recording thread, like every other readback: recorded here on the GPU
    // command thread, its scheduler flush deadlocked with the Vulkan recorder (freeze report
    // 15:10, with ORBIS_FLUSH_EVERY_DRAWS; latent without it). Last: stage B owns the caches
    // from here until this thread drains again (Flush, next), so nothing above may follow it
    // (posted before the texture cache work, the two threads shared the staging pool: crash
    // 15:13 in StagingBufferPool::RequestLarge).
    if (buffer_cache.ReadbackPrefetchMode() < 3) {
        static const u8 no_data = 0;
        RunInOrder([](Rasterizer& self, const u8*) { self.buffer_cache.IssueReadbackPrefetches(true); },
                   &no_data, 0);
    }
}

const PreparedStage* Rasterizer::FindPreparedStage(const Shader::Info& stage) const {
    // Sharps a draw-preparation worker read from the same flattened user data.
    if (!bind_prepared || OrbisToggle::Disabled(OrbisToggle::PreparedResources)) {
        return nullptr;
    }
    for (u32 i = 0; i < bind_prepared->num_stages; ++i) {
        const auto& candidate = bind_prepared->stages[i];
        if (&candidate.program->info == &stage &&
            candidate.num_images == stage.images.size() &&
            candidate.num_samplers == stage.samplers.size() &&
            candidate.num_buffers == stage.buffers.size()) {
            return &candidate;
        }
    }
    return nullptr;
}

bool Rasterizer::BindHelperWanted() {
    // A spinning helper pays off only with cores to spare (the recording thread spins too).
    const char* env = std::getenv("ORBIS_TEXTURE_HELPER");
    if (env && env[0]) {
        return env[0] == '1';
    }
    // Opt-in only: per-draw helper hand-offs can introduce overhead and synchronization artifacts
    // on 6-core CPUs when cores are already saturated.
    return false;
}

bool Rasterizer::HelperEligible(const Pipeline* pipeline) const {
    if (pipeline->IsCompute() || !bind_helper.Available() || FrameCapture::Active() ||
        OrbisToggle::Disabled(OrbisToggle::TextureBindHelper) ||
        OrbisToggle::Disabled(OrbisToggle::TextureBindingMemo) ||
        OrbisToggle::Disabled(OrbisToggle::UpdateImageFastPath)) {
        return false;
    }
    for (const auto* stage : pipeline->GetStages()) {
        if (!stage) {
            continue;
        }
        // Mip arrays make the descriptor layout depend on the T#s; T# arrays (array_count) bind
        // one image per element, outside the helper's one-binding-per-image model.
        for (const auto& image : stage->images) {
            if (image.mip_fallback_mode != Shader::MipStorageFallbackMode::None ||
                image.array_count > 1) {
                return false;
            }
        }
        // Storage writes invalidate cached images from the buffer side.
        for (const auto& buffer : stage->buffers) {
            if (!buffer.IsSpecial() && buffer.is_written) {
                return false;
            }
        }
    }
    return true;
}

bool Rasterizer::TexturesBindableOnHelper(const Shader::Info& stage,
                                          const PreparedStage* prepared) {
    const u64 generation = texture_cache.RegistryGeneration();
    for (u32 image_index = 0; image_index < stage.images.size(); ++image_index) {
        const auto& image_desc = stage.images[image_index];
        if (image_desc.is_written) {
            return false;
        }
        const auto tsharp =
            prepared ? prepared->image_sharps[image_index] : image_desc.GetSharp(stage);
        const auto data_fmt = tsharp.GetDataFmt();
        const auto num_fmt = tsharp.GetNumberFmt();
        if (tsharp.Address() == 0 || data_fmt == AmdGpu::DataFormat::FormatInvalid ||
            !memory->IsValidGpuMapping(tsharp.Address(), 0) ||
            !IsKnownFormat(data_fmt, num_fmt) || !PlausibleTSharp(tsharp)) {
            continue; // null descriptor
        }
        // An entry is taken below only when it found its image before (generation unchanged),
        // which it did only after passing PlausibleImage in BindTextures: the raw checks suffice.
        const auto& entry =
            prepared ? CachedImageDescEntry(tsharp, image_desc, prepared->image_hashes[image_index])
                     : CachedImageDescEntry(tsharp, image_desc);
        if (entry.found_generation != generation) {
            return false;
        }
        VideoCore::ImageId image_id = entry.found_id;
        auto* image = &texture_cache.GetImage(image_id);
        if (const auto depth_image_id = texture_cache.GetAssociatedDepth(*image)) {
            image_id = depth_image_id;
            image = &texture_cache.GetImage(image_id);
        }
        if (image->binding.needs_rebind || !texture_cache.IsUpToDate(image_id) ||
            scene_targets->Tracks(image->image_uid) ||
            (upscaler->Enabled() && upscaler->RedirectsSampled(image_id))) {
            return false;
        }
    }
    return true;
}

void Rasterizer::RunTextureTask(void* context) {
    auto& self = *static_cast<Rasterizer*>(context);
    auto& task = self.texture_task;
    struct HelperTime {
        u64 start = DrawRecProf::On() ? __rdtsc() : 0;
        ~HelperTime() {
            if (start) {
                DrawRecProf::helper_cycles.fetch_add(__rdtsc() - start, std::memory_order_relaxed);
                DrawRecProf::helper_tasks.fetch_add(1, std::memory_order_relaxed);
            }
        }
    } helper_time;
    for (u32 i = 0; i < task.count; ++i) {
        auto& stage = task.stages[i];
        if (!self.TexturesBindableOnHelper(*stage.info, stage.prepared)) {
            return;
        }
        auto binding = stage.binding;
        u32 write_index = stage.write_index;
        self.BindTextures(*stage.info, stage.prepared, binding, write_index, task.barrier, true);
        task.completed = i + 1;
    }
}

void Rasterizer::JoinBindHelper(void* context) {
    if (!BindHelper::OnHelper()) {
        static_cast<Rasterizer*>(context)->bind_helper.Join();
    }
}

bool Rasterizer::BindResources(const Pipeline* pipeline) {
    if (IsComputeImageCopy(pipeline) || IsComputeMetaClear(pipeline) ||
        IsComputeImageClear(pipeline)) {
        return false;
    }

    set_write_index = 0;
    set_writes.clear();
    buffer_infos.clear();
    image_infos.clear();
    // spartanport: G-buffer passes sample material textures for a scene rendered below the output
    // size; the temporal upscaler restores the detail of the output's mip level (FSR guide:
    // log2(render / output)). Shadows, post-processing and UI keep the guest's bias.
    sampler_lod_bias = 0.0f;
    if (!pipeline->IsCompute() && !OrbisToggle::Disabled(OrbisToggle::SceneMipBias) &&
        std::popcount(static_cast<const GraphicsPipeline*>(pipeline)->GetGraphicsKey().mrt_mask &
                      0xff) >= 5) {
        sampler_lod_bias = upscaler->SceneMipBias();
        static float reported = 0.0f;
        if (sampler_lod_bias != reported) {
            reported = sampler_lod_bias;
            std::printf("Upscaler: scene texture LOD bias %.2f\n", sampler_lod_bias);
        }
    }

    bool uses_dma = false;
    std::array<const Shader::Info*, Shader::MaxStageTypes> dma_stages;
    u32 num_dma_stages = 0;

    static const bool stats = std::getenv("ORBIS_FRAME_STATS") != nullptr;
    if (stats && ((helper_full + helper_partial + helper_serial) & 1023) == 0) {
        static auto window = std::chrono::steady_clock::now();
        const auto now = std::chrono::steady_clock::now();
        if (now - window >= std::chrono::seconds(5)) {
            window = now;
            const double forks = std::max<double>(1, helper_full + helper_partial);
            std::printf("Texture helper: %llu binds in parallel, %llu partly, %llu serial; "
                        "per fork %.0f cycles helper task, %.0f cycles GPU thread wait\n",
                        static_cast<unsigned long long>(helper_full),
                        static_cast<unsigned long long>(helper_partial),
                        static_cast<unsigned long long>(helper_serial),
                        bind_helper.task_cycles.exchange(0) / forks,
                        bind_helper.wait_cycles / forks);
            bind_helper.wait_cycles = 0;
            helper_full = helper_partial = helper_serial = 0;
        }
    }

    // Bind resource buffers and textures.
    Shader::Backend::Bindings binding{};
    push_data = MakeUserData(Regs());
    if (!HelperEligible(pipeline)) {
        ++helper_serial;
        for (const auto* stage : pipeline->GetStages()) {
            if (!stage) {
                continue;
            }
            set_writes.resize(set_writes.size() + stage->buffers.size() + stage->images.size() +
                              stage->samplers.size());
            stage->PushUd(binding, push_data);
            const PreparedStage* prepared = FindPreparedStage(*stage);
            DrawRecProf::Lap(DrawRecProf::BindSetup);
            BindBuffers(*stage, prepared, binding, push_data, set_write_index);
            DrawRecProf::Lap(DrawRecProf::Buffers);
            BindTextures(*stage, prepared, binding, set_write_index, needs_barrier);
            DrawRecProf::Lap(DrawRecProf::TexLeft);
            if (stage->uses_dma) {
                uses_dma = true;
                dma_stages[num_dma_stages++] = stage;
            }
        }
    } else {
        // spartanport: textures on the helper, buffers here. Without mip arrays every stage's
        // descriptors are [buffers][images][samplers], one each, so both sides know their
        // binding numbers and descriptor write slots up front.
        struct BufferStage {
            const Shader::Info* info;
            const PreparedStage* prepared;
            Shader::Backend::Bindings binding;
            u32 write_index;
        };
        std::array<BufferStage, Shader::MaxStageTypes> buffer_stages;
        auto& task = texture_task;
        task.count = 0;
        task.completed = 0;
        task.barrier = false;
        for (const auto* stage : pipeline->GetStages()) {
            if (!stage) {
                continue;
            }
            const u32 num_buffers = static_cast<u32>(stage->buffers.size());
            const u32 num_descriptors =
                num_buffers + static_cast<u32>(stage->images.size() + stage->samplers.size());
            set_writes.resize(set_writes.size() + num_descriptors);
            stage->PushUd(binding, push_data);
            const PreparedStage* prepared = FindPreparedStage(*stage);
            buffer_stages[task.count] = {stage, prepared, binding, set_write_index};
            auto texture_binding = binding;
            texture_binding.buffer += num_buffers;
            texture_binding.unified += num_buffers;
            task.stages[task.count] = {stage, prepared, texture_binding,
                                       set_write_index + num_buffers};
            ++task.count;
            binding.buffer += num_buffers;
            binding.unified += num_descriptors;
            set_write_index += num_descriptors;
            if (stage->uses_dma) {
                uses_dma = true;
                dma_stages[num_dma_stages++] = stage;
            }
        }
        DrawRecProf::Lap(DrawRecProf::BindSetup);
        bind_helper.Fork(&RunTextureTask, this);
        for (u32 i = 0; i < task.count; ++i) {
            auto& stage = buffer_stages[i];
            BindBuffers(*stage.info, stage.prepared, stage.binding, push_data, stage.write_index);
        }
        DrawRecProf::Lap(DrawRecProf::Buffers);
        if (draw_inputs.pending && !OrbisToggle::Disabled(OrbisToggle::EarlyDrawInputs)) {
            ResolveVertexBuffers(draw_inputs.pipeline, draw_inputs.prepared);
            if (draw_inputs.is_indexed) {
                ResolveIndexBuffer(draw_inputs.index_offset);
            }
            draw_inputs.resolved = true;
        }
        DrawRecProf::Lap(DrawRecProf::VtxEarly);
        bind_helper.Join();
        DrawRecProf::Lap(DrawRecProf::TexWait);
        needs_barrier |= task.barrier;
        ++(task.completed == task.count ? helper_full
                                        : task.completed ? helper_partial : helper_serial);
        // Stages the helper left (an image needing work that records commands).
        for (u32 i = task.completed; i < task.count; ++i) {
            auto& stage = task.stages[i];
            u32 write_index = stage.write_index;
            BindTextures(*stage.info, stage.prepared, stage.binding, write_index, needs_barrier);
        }
        DrawRecProf::Lap(DrawRecProf::TexLeft);
    }

    if (uses_dma) {
        SyncDmaMemory(dma_stages.data(), num_dma_stages);
        fault_process_pending = true;
    }
    DrawRecProf::Lap(DrawRecProf::Dma);

    // orbisport (2026-11-15, debug): ORBIS_TRACE_SET_WRITES=<stage hash>: for pipelines with that
    // shader, each stage's resource counts and every descriptor write (binding, count, type,
    // first image view / buffer), first 4 binds. GoT's terrain G-buffer VS read nothing bound.
    {
        static const u32 trace_hash = [] {
            const char* e = std::getenv("ORBIS_TRACE_SET_WRITES");
            return e && *e ? static_cast<u32>(std::strtoul(e, nullptr, 16)) : 0u;
        }();
        static std::atomic<int> traced{0};
        bool match = false;
        for (const auto* stage : pipeline->GetStages()) {
            match |= stage && static_cast<u32>(stage->pgm_hash) == trace_hash;
        }
        if (trace_hash && match && traced.fetch_add(1, std::memory_order_relaxed) < 4) {
            std::printf("Set writes (helper %d):", HelperEligible(pipeline) ? 1 : 0);
            for (const auto* stage : pipeline->GetStages()) {
                if (stage) {
                    std::printf(" [%s %08x: %zu buffers, %zu images, %zu samplers]",
                                stage->sw_stage == Shader::SwStage::Vertex ? "vs"
                                : stage->sw_stage == Shader::SwStage::Fragment ? "fs" : "other",
                                static_cast<u32>(stage->pgm_hash), stage->buffers.size(),
                                stage->images.size(), stage->samplers.size());
                }
            }
            std::printf("; %zu writes:\n", set_writes.size());
            for (size_t i = 0; i < set_writes.size(); ++i) {
                const auto& w = set_writes[i];
                std::printf("   #%zu binding %u count %u type %s%s\n", i, w.dstBinding,
                            w.descriptorCount, vk::to_string(w.descriptorType).c_str(),
                            (w.pImageInfo == nullptr && w.pBufferInfo == nullptr) ? " (EMPTY)"
                                                                                  : "");
            }
            std::fflush(stdout);
        }
    }

    return true;
}

// orbisport (2026-11-10, TLOU: shadows on the title screen curtains, hair and transparent surfaces
// flickered between there and not there once the MUBUF ADDR64 loads read guest memory; ported from
// Rasterizer::SyncDmaMemory in ravencaio/tlou-remastered-pc, GPL). A shader with direct memory
// access (DMA) reads guest memory at addresses it computes, through the GPU page table. Three
// things have to hold before its draw:
//  1. The pages are mapped. A read of a page the page table does not map yet returns 0 and the
//     page is only mapped after the submission (FaultManager): per-frame data on a fresh page
//     (the shadow cascade matrices in the frame rings) read as zeros for that frame.
//  2. The CPU's writes are on the GPU. The full sync (SynchronizeDmaBuffers) uploads every
//     CPU-modified resident range, write-protects it again, and the game faults on its next write:
//     title screen run 205640: 10-24 MB of buffer uploads and up to 118 ms in write faults a frame.
//  3. The uploads are finished before the draw reads, and the draw's reads before later copies
//     overwrite them. The barrier tracker knows nothing about reads through the page table, so the
//     draw could read a matrix mid-upload (lit for a frame).
// ORBIS_DMA_SYNC: "pointers <KiB>" (game profile setting: e.g. 256) = windows of that size at the guest
// addresses in the DMA stages' user data and flattened resource tables are made resident and
// synchronized (1, 2); "full" (code default) = every resident range (2 only); "off". The barrier
// (3) applies to all modes. A window can cover fiber stacks: those stay writable
// (runtime_memory_keep_writable, libkernel/memory.c).
void Rasterizer::SyncDmaMemory(const Shader::Info* const* stages, u32 num_stages) {
    enum class Mode { Full, Off, Pointers };
    struct Config {
        Mode mode = Mode::Full;
        u64 window = 256ull << 10;
    };
    static const Config config = [] {
        Config c;
        const char* env = std::getenv("ORBIS_DMA_SYNC");
        const std::string text = env ? env : "";
        if (text.starts_with("off")) {
            c.mode = Mode::Off;
        } else if (text.starts_with("pointers")) {
            c.mode = Mode::Pointers;
            const u64 kib = std::strtoull(text.c_str() + 8, nullptr, 10);
            c.window = std::clamp<u64>(kib ? kib : 256, 64, 65536) * 1024;
        }
        std::printf("GPU: direct memory access sync: %s",
                    c.mode == Mode::Full ? "full" : c.mode == Mode::Off ? "off" : "pointers");
        if (c.mode == Mode::Pointers) {
            std::printf(" (%llu KiB windows)", static_cast<unsigned long long>(c.window >> 10));
        }
        std::printf(" (ORBIS_DMA_SYNC=full | off | pointers <KiB>)\n");
        std::fflush(stdout);
        return c;
    }();

    const u64 bytes_before = OrbisStats::buffer_upload_bytes.load(std::memory_order_relaxed);
    const auto start = std::chrono::steady_clock::now();
    u32 windows = 0;
    // The guest bytes of these uploads are copied on the recording / copy threads, not here.
    struct DeferCopies {
        DeferCopies() {
            VideoCore::BufferCache::DeferGuestCopies(true);
        }
        ~DeferCopies() {
            VideoCore::BufferCache::DeferGuestCopies(false);
        }
    };
    std::optional<DeferCopies> defer_copies;
    defer_copies.emplace();
    const auto note_arena = [this](const VideoCore::Buffer* arena) {
        if (std::ranges::find(dma_read_arenas, arena) == dma_read_arenas.end()) {
            dma_read_arenas.push_back(arena);
        }
    };
    if (config.mode == Mode::Full) {
        buffer_cache.SynchronizeDmaBuffers();
        buffer_cache.ForEachArena(note_arena);
    } else if (config.mode == Mode::Pointers) {
        // Guest addresses: dword pairs (a V# base or a raw pointer) in the direct memory range.
        // orbisport (2026-11-14): and one level deeper (ORBIS_DMA_SYNC_DEPTH=2, default): the
        // first 64 dwords at each such address are scanned for pointers too. A shader that reads
        // a table through a pointer in a table (Ghost of Tsushima's terrain compute b5500bd4: user
        // data -> dispatch table -> per-item tables, written by the CPU each frame in a ring, 75 KB
        // below the dispatch table) read the second level from a stale GPU copy: loop bounds of
        // garbage, a loop that never ended, the GPU lost in gameplay.
        static const int depth = [] {
            const char* e = std::getenv("ORBIS_DMA_SYNC_DEPTH");
            return e && e[0] == '1' ? 1 : 2;
        }();
        // Second-level windows are small: they cover the tables a first-level table points to
        // (64-dword item / descriptor tables), and every window adds guest memory to VRAM for good
        // (arena residency is never released): 256 KiB ones grew it to 1.3 GiB in a minute of GoT
        // gameplay on a 4 GiB GPU. ORBIS_DMA_SYNC_DEPTH2_KIB (default 16).
        static const u64 depth2_window = [] {
            const char* e = std::getenv("ORBIS_DMA_SYNC_DEPTH2_KIB");
            const u64 kib = e && *e ? std::strtoull(e, nullptr, 10) : 16;
            return std::max<u64>(kib, 4) << 10;
        }();
        static thread_local std::vector<std::pair<VAddr, u64>> bases;   // page, window bytes
        static thread_local std::vector<VAddr> first_level;
        static thread_local std::vector<VAddr> second_level;
        bases.clear();
        first_level.clear();
        second_level.clear();
        // With GMM one level more (its eviction must not take pointer-reached memory: windows
        // stamp what they cover): user data -> tables -> tables -> data (GoT's terrain compute
        // reaches its arrays through V#s stored in a table it reaches through a table).
        const int levels = [&] {
            static const bool depth3 = [] {
                const char* e = std::getenv("ORBIS_GMM_DMA_DEPTH3");
                return !(e && e[0] == '0');
            }();
            return depth >= 2 && depth3 && VideoCore::BufferCache::GmmEnabled() ? 3 : depth;
        }();
        const auto is_dma = [](VAddr address) {
            return address >= 0x1000000000ULL && address < 0x3000000000ULL;
        };
        // GMM diagnostics (ORBIS_GMM_WATCH_CS): the watched shader's pointer windows, by level.
        bool watching = false;
        if (const u32 watch = VideoCore::BufferCache::GmmWatchHash()) {
            for (u32 i = 0; i < num_stages; ++i) {
                watching |= static_cast<u32>(stages[i]->pgm_hash) == watch;
            }
        }
        char level = '1';
        const auto scan = [&](std::span<const u32> data, std::vector<VAddr>* remember, u64 window) {
            for (size_t i = 0; i + 1 < data.size(); ++i) {
                const VAddr address = data[i] | (VAddr(data[i + 1] & 0xFFFF) << 32);
                if (!is_dma(address)) {
                    continue;
                }
                if (watching) {
                    buffer_cache.GmmWatchNote(address & ~VAddr(0xFFF), window, level);
                }
                bases.emplace_back(address & ~VAddr(0xFFF), window);
                if (remember) {
                    remember->push_back(address);
                }
            }
        };
        const auto scan_tables = [&](std::vector<VAddr>& tables, std::vector<VAddr>* remember) {
            // orbisport (2026-11-14 20:40): 256 dwords, not 64: GoT's terrain dispatch table holds
            // its item-table pointers at T[6 + 2i]; items past 28 were never synced and the
            // terrain compute read stale loop bounds (hang gone with only those loops guarded).
            static const u32 table_dwords = [] {
                const char* e = std::getenv("ORBIS_DMA_SYNC_TABLE_DWORDS");
                return e && *e ? std::max<u32>(16u, static_cast<u32>(std::strtoul(e, nullptr, 10))) : 256u;
            }();
            std::ranges::sort(tables);
            tables.erase(std::unique(tables.begin(), tables.end()), tables.end());
            for (const VAddr address : tables) {
                const u64 table_bytes = u64{table_dwords} * sizeof(u32);
                if ((address & 3) || !IsMapped(address, table_bytes)) {
                    continue;
                }
                scan(std::span<const u32>(reinterpret_cast<const u32*>(address), table_dwords),
                     remember, depth2_window);
            }
        };
        for (u32 i = 0; i < num_stages; ++i) {
            scan(stages[i]->UserData(), levels >= 2 ? &first_level : nullptr, config.window);
            scan(stages[i]->FlatUserData(), levels >= 2 ? &first_level : nullptr, config.window);
        }
        if (levels >= 2) {
            level = '2';
            scan_tables(first_level, levels >= 3 ? &second_level : nullptr);
        }
        if (levels >= 3) {
            level = '3';
            scan_tables(second_level, nullptr);
        }
        std::ranges::sort(bases);
        bases.erase(std::unique(bases.begin(), bases.end()), bases.end());
        // Overlapping windows are joined (pointers into the same ring block), then bound in
        // pieces of at most 1 MiB. Each window is checked on its own: joined ones are mapped.
        constexpr u64 MaxPiece = 1ull << 20;
        VAddr run_start = 0, run_end = 0;
        const auto flush_run = [&] {
            for (VAddr at = run_start; at < run_end;) {
                const u64 piece = std::min<u64>(run_end - at, MaxPiece);
                VideoCore::SetArenaGrowthSource(0x444D41);   // 'DMA'
                const auto [buffer, offset] =
                    buffer_cache.ObtainBuffer(at, static_cast<u32>(piece), false);
                VideoCore::SetArenaGrowthSource(0);
                note_arena(buffer);
                at += piece;
                ++windows;
            }
            run_start = run_end = 0;
        };
        for (const auto& [base, window] : bases) {
            if (!IsMapped(base, window)) {
                continue;
            }
            if (base > run_end) {
                flush_run();
                run_start = base;
            }
            run_end = std::max(run_end, base + window);
        }
        flush_run();
    }
    defer_copies.reset();
    for (const auto* arena : dma_read_arenas) {
        needs_barrier |= runtime.IsBufferAccessed(arena, 0, arena->SizeBytes());
    }

    if (OrbisStats::enabled) {
        static u64 calls, bytes, ns, window_count;
        static auto report = std::chrono::steady_clock::now();
        const auto end = std::chrono::steady_clock::now();
        ++calls;
        bytes += OrbisStats::buffer_upload_bytes.load(std::memory_order_relaxed) - bytes_before;
        ns += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
        window_count += windows;
        if (end - report >= std::chrono::seconds(5)) {
            report = end;
            std::printf("DMA sync (5 s): %llu draws, %llu windows, %.1f MB uploaded, %.1f ms; %llu "
                        "pages read before they were mapped (zeros)\n",
                        static_cast<unsigned long long>(calls),
                        static_cast<unsigned long long>(window_count), bytes / 1e6, ns / 1e6,
                        static_cast<unsigned long long>(VideoCore::TakeDmaFaultPages()));
            std::fflush(stdout);
            calls = bytes = ns = window_count = 0;
        }
    }
}

void Rasterizer::BindVertexBuffers(const GraphicsPipeline* pipeline, const PreparedDraw* prepared) {
    ResolveVertexBuffers(pipeline, prepared);
    EmitVertexBuffers();
}

void Rasterizer::EmitVertexBuffers() {
    // spartanport: only the used entries go into the recording chunk (the static vectors hold 32 of
    // each: ~3 KiB copied per draw).
    auto& v = vertex_binds;
    const bool dynamic_input = instance.IsVertexInputDynamicState();
    const u32 num_buffers = v.num_buffers;
    scheduler.ReserveRecordData(
        v.bindings.size() * sizeof(v.bindings[0]) + v.attributes.size() * sizeof(v.attributes[0]) +
        num_buffers * (sizeof(vk::Buffer) + 3 * sizeof(vk::DeviceSize)) + 128);
    if (dynamic_input) {
        // orbisport (2026-11-11, ORBIS_VERTEX_INPUT_DEDUP, default on): the vertex layout is only
        // recorded when it differs from the one this command buffer already has. It was recorded
        // for every draw: two copies of the descriptions here (~2.7% of the draw recording thread
        // in inFamous) and one setVertexInputEXT driver call on the Vulkan recorder per draw.
        static const bool dedup = [] {
            const char* env = std::getenv("ORBIS_VERTEX_INPUT_DEDUP");
            return !(env && env[0] == '0');
        }();
        static thread_local std::vector<u8> last_layout;
        const size_t bindings_bytes = v.bindings.size() * sizeof(v.bindings[0]);
        const size_t attributes_bytes = v.attributes.size() * sizeof(v.attributes[0]);
        auto& dynamic_state = scheduler.GetDynamicState();
        const bool same = dedup && dynamic_state.vertex_input_set &&
                          last_layout.size() == bindings_bytes + attributes_bytes + sizeof(u32) &&
                          std::memcmp(last_layout.data(), v.bindings.data(), bindings_bytes) == 0 &&
                          std::memcmp(last_layout.data() + bindings_bytes, v.attributes.data(),
                                      attributes_bytes) == 0 &&
                          std::memcmp(last_layout.data() + bindings_bytes + attributes_bytes,
                                      &bindings_bytes, sizeof(u32)) == 0;
        static thread_local u64 emitted = 0, skipped = 0;
        ++(same ? skipped : emitted);
        if (OrbisStats::enabled && ((emitted + skipped) & 0xFFFFF) == 0) {
            std::printf("Vertex input: %llu layouts recorded, %llu draws reused the previous one "
                        "(ORBIS_VERTEX_INPUT_DEDUP)\n",
                        static_cast<unsigned long long>(emitted),
                        static_cast<unsigned long long>(skipped));
            std::fflush(stdout);
            emitted = skipped = 0;
        }
        if (!same) {
            if (dedup) {
                last_layout.resize(bindings_bytes + attributes_bytes + sizeof(u32));
                std::memcpy(last_layout.data(), v.bindings.data(), bindings_bytes);
                std::memcpy(last_layout.data() + bindings_bytes, v.attributes.data(),
                            attributes_bytes);
                // The split between the two arrays is part of the identity.
                const u32 split = static_cast<u32>(bindings_bytes);
                std::memcpy(last_layout.data() + bindings_bytes + attributes_bytes, &split,
                            sizeof(u32));
                dynamic_state.vertex_input_set = true;
            }
            scheduler.Record([bindings = scheduler.RecordData(std::span<const vk::VertexInputBindingDescription2EXT>{v.bindings.data(), v.bindings.size()}),
                              attributes = scheduler.RecordData(std::span<const vk::VertexInputAttributeDescription2EXT>{
                                  v.attributes.data(), v.attributes.size()})](
                                 vk::CommandBuffer cmdbuf) {
                cmdbuf.setVertexInputEXT(bindings, attributes);
            });
        }
    }
    if (num_buffers == 0) {
        return;
    }
    const auto buffers = scheduler.RecordData(std::span<const vk::Buffer>{v.host_buffers.data(), num_buffers});
    const auto offsets = scheduler.RecordData(std::span<const vk::DeviceSize>{v.host_offsets.data(), num_buffers});
    if (dynamic_input) {
        scheduler.Record([num_buffers, buffers, offsets](vk::CommandBuffer cmdbuf) {
            cmdbuf.bindVertexBuffers(0, num_buffers, buffers.data(), offsets.data());
        });
        return;
    }
    const auto sizes = scheduler.RecordData(std::span<const vk::DeviceSize>{v.host_sizes.data(), num_buffers});
    const auto strides = scheduler.RecordData(std::span<const vk::DeviceSize>{v.host_strides.data(), num_buffers});
    scheduler.Record([num_buffers, buffers, offsets, sizes, strides](vk::CommandBuffer cmdbuf) {
        cmdbuf.bindVertexBuffers2(0, num_buffers, buffers.data(), offsets.data(), sizes.data(),
                                  strides.data());
    });
}

void Rasterizer::ResolveVertexBuffers(const GraphicsPipeline* pipeline,
                                      const PreparedDraw* prepared) {
    const auto& regs = Regs();
    auto& v = vertex_binds;
    v.num_buffers = 0;
    v.host_buffers.clear();
    v.host_offsets.clear();
    v.host_sizes.clear();
    v.host_strides.clear();
    auto& attributes = v.attributes;
    auto& bindings = v.bindings;
    attributes.clear();
    bindings.clear();
    VertexInputs<vk::VertexInputBindingDivisorDescriptionEXT> divisors;
    VertexInputs<AmdGpu::Buffer> guest_buffers;
    // Inputs a draw-preparation worker read from the same registers and (verified) user data.
    const auto& fetch = pipeline->GetFetchShader();
    const PreparedVertexInputs* ready =
        prepared && prepared->vertex.valid && instance.IsVertexInputDynamicState() && fetch &&
                fetch->attributes.size() == prepared->vertex.count && !FrameCapture::Active() &&
                !OrbisToggle::Disabled(OrbisToggle::PreparedResources)
            ? &prepared->vertex
            : nullptr;
    if (ready) {
        attributes.assign(ready->attributes, ready->attributes + ready->count);
        bindings.assign(ready->bindings, ready->bindings + ready->count);
        guest_buffers.assign(ready->buffers, ready->buffers + ready->count);
    } else {
        pipeline->GetVertexInputs(attributes, bindings, divisors, guest_buffers,
                                  regs.vgt_instance_step_rate_0, regs.vgt_instance_step_rate_1);
    }

    if (bindings.empty()) {
        // If there are no bindings, there is nothing further to do.
        return;
    }
    if (motion_draw && !guest_buffers.empty()) {
        // Include every stream: identical position buffers can be paired with different
        // skinning/instance data. Index topology and base offsets are matched separately.
        motion_geometry = ready ? ready->buffers_hash
                                : XXH3_64bits(guest_buffers.data(),
                                              guest_buffers.size() * sizeof(AmdGpu::Buffer));
    }
    // Object motion research: vertex streams of G-buffer draws.
    if (FrameCapture::Active() && gbuffer_draw) {
        for (const auto& vb : guest_buffers) {
            char note[128];
            std::snprintf(note, sizeof(note), "\n  gb vb at %#llx size %u stride %u",
                          (unsigned long long)vb.base_address, u32(vb.GetSize()),
                          u32(vb.GetStride()));
            FrameCapture::Note(note);
        }
    }
    // orbisport (2026-12-01, diag): ORBIS_CAPTURE_VB_VS=<vs hash hex>[,...]: frame captures also
    // dump the vertex streams (first 4 KiB, guest copy) and the attribute layout of draws with these
    // vertex shaders (inFamous: the smoke-dash sprites, vs 3ad81ccb, CPU-built quads).
    if (FrameCapture::Active()) {
        static const std::vector<u32> vb_vs = [] {
            std::vector<u32> list;
            const char* e = std::getenv("ORBIS_CAPTURE_VB_VS");
            while (e && *e) {
                char* end = nullptr;
                const unsigned long x = std::strtoul(e, &end, 16);
                if (end == e) {
                    break;
                }
                list.push_back(static_cast<u32>(x));
                e = *end ? end + 1 : end;
            }
            return list;
        }();
        const u64 vs_hash = pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash;
        if (std::find(vb_vs.begin(), vb_vs.end(), u32(vs_hash)) != vb_vs.end()) {
            for (const auto& a : attributes) {
                char note[128];
                std::snprintf(note, sizeof(note), "\n  vb attr loc %u binding %u format %u offset %u",
                              a.location, a.binding, u32(a.format), a.offset);
                FrameCapture::Note(note);
            }
            for (u32 i = 0; i < guest_buffers.size(); ++i) {
                const auto& vb = guest_buffers[i];
                char note[224];
                const u16* h = vb.base_address != 0 && memory->IsValidGpuMapping(vb.base_address, 0)
                                   ? reinterpret_cast<const u16*>(vb.base_address)
                                   : nullptr;
                std::snprintf(note, sizeof(note),
                              "\n  vb %u at %#llx size %u stride %u; V# dfmt %u nfmt %u; first u16 "
                              "%04x %04x %04x %04x %04x %04x %04x %04x",
                              i, (unsigned long long)vb.base_address, u32(vb.GetSize()),
                              u32(vb.GetStride()), u32(vb.GetDataFmt()), u32(vb.GetNumberFmt()),
                              h ? h[0] : 0, h ? h[1] : 0, h ? h[2] : 0, h ? h[3] : 0, h ? h[4] : 0,
                              h ? h[5] : 0, h ? h[6] : 0, h ? h[7] : 0);
                FrameCapture::Note(note);
                if (vb.base_address != 0 && vb.GetSize() != 0 &&
                    memory->IsValidGpuMapping(vb.base_address, 0)) {
                    const u64 n = memory->ClampRangeSize(vb.base_address,
                                                         std::min<u64>(vb.GetSize(), 4096));
                    FrameCapture::Buffer(vs_hash, 200 + i, vb.base_address,
                                         reinterpret_cast<const void*>(vb.base_address), n);
                }
            }
        }
    }

    struct BufferRange {
        VAddr base_address;
        VAddr end_address;
        const VideoCore::Buffer* buffer;
        u64 offset;

        [[nodiscard]] size_t GetSize() const {
            return end_address - base_address;
        }
    };

    // Build list of ranges covering the requested buffers
    VertexInputs<BufferRange> ranges{};
    VertexInputs<BufferRange> ranges_merged{};
    if (ready) {
        for (u32 i = 0; i < ready->num_ranges; ++i) {
            ranges_merged.emplace_back(ready->ranges[i].base, ready->ranges[i].end);
        }
    } else {
        for (const auto& buffer : guest_buffers) {
            if (buffer.base_address != 0 && buffer.GetSize() > 0) {
                ranges.emplace_back(buffer.base_address, buffer.base_address + buffer.GetSize());
            }
        }
    }

    // Merge connecting ranges together
    if (!ranges.empty()) {
        std::ranges::sort(ranges, [](const BufferRange& lhv, const BufferRange& rhv) {
            return lhv.base_address < rhv.base_address;
        });
        ranges_merged.emplace_back(ranges[0]);
        for (auto range : ranges) {
            auto& prev_range = ranges_merged.back();
            if (prev_range.end_address < range.base_address) {
                ranges_merged.emplace_back(range);
            } else {
                prev_range.end_address = std::max(prev_range.end_address, range.end_address);
            }
        }
    }

    // Map buffers for merged ranges
    for (auto& range : ranges_merged) {
        const u64 size = memory->ClampRangeSize(range.base_address, range.GetSize());
        std::tie(range.buffer, range.offset) =
            buffer_cache.ObtainBuffer(range.base_address, size, false);
        needs_barrier |= runtime.IsBufferAccessed(range.buffer, range.offset, size);
    }

    // Bind vertex buffers
    auto& host_buffers = v.host_buffers;
    auto& host_offsets = v.host_offsets;
    auto& host_sizes = v.host_sizes;
    auto& host_strides = v.host_strides;
    u32 stream_with_memory = 0;
    for (const auto& buffer : guest_buffers) {
        if (buffer.base_address != 0 && buffer.GetSize() > 0) {
            const auto host_buffer_info =
                ready ? ranges_merged.begin() + ready->range_index[stream_with_memory++]
                      : std::ranges::find_if(ranges_merged, [&](const BufferRange& range) {
                            return buffer.base_address >= range.base_address &&
                                   buffer.base_address < range.end_address;
                        });
            ASSERT(host_buffer_info != ranges_merged.cend());
            host_buffers.emplace_back(host_buffer_info->buffer->Handle());
            host_offsets.push_back(host_buffer_info->offset + buffer.base_address -
                                   host_buffer_info->base_address);
        } else {
            host_buffers.emplace_back(VK_NULL_HANDLE);
            host_offsets.push_back(0);
        }
        host_sizes.push_back(buffer.GetSize());
        host_strides.push_back(buffer.GetStride());
    }

    v.num_buffers = static_cast<u32>(guest_buffers.size());
}

void Rasterizer::BindIndexBuffer(u32 index_offset) {
    ResolveIndexBuffer(index_offset);
    EmitIndexBuffer();
}

void Rasterizer::EmitIndexBuffer() {
    static const bool dedup_on = [] {
        const char* env = std::getenv("ORBIS_INDEX_BIND_DEDUP");
        return !(env && env[0] == '0');
    }();
    if (dedup_on) {
        struct State {
            u64 cmdbuf_gen = ~0ull;
            vk::Buffer handle{};
            u64 offset = ~0ull;
            vk::IndexType type{};
        };
        static thread_local State last{};
        const u64 cur_gen = scheduler.CommandBufferGeneration();
        if (last.cmdbuf_gen == cur_gen && last.handle == index_bind.handle &&
            last.offset == index_bind.offset && last.type == index_bind.type) {
            return;
        }
        last = {cur_gen, index_bind.handle, index_bind.offset, index_bind.type};
    }
    scheduler.Record([handle = index_bind.handle, offset = index_bind.offset,
                      type = index_bind.type](vk::CommandBuffer cmdbuf) {
        cmdbuf.bindIndexBuffer(handle, offset, type);
    });
}

void Rasterizer::ResolveIndexBuffer(u32 index_offset) {
    const auto& regs = Regs();

    // Figure out index type and size.
    const bool is_index16 = regs.index_buffer_type.index_type == AmdGpu::IndexType::Index16;
    const vk::IndexType index_type = is_index16 ? vk::IndexType::eUint16 : vk::IndexType::eUint32;
    const u32 index_size = is_index16 ? sizeof(u16) : sizeof(u32);
    const VAddr index_address =
        regs.index_base_address.Address<VAddr>() + index_offset * index_size;

    // Bind index buffer.
    const u32 index_buffer_size = regs.num_indices * index_size;
    const auto [buffer, offset] =
        buffer_cache.ObtainBuffer(index_address, index_buffer_size, false);
    needs_barrier |= runtime.IsBufferAccessed(buffer, offset, index_buffer_size);
    index_bind = {buffer->Handle(), offset, index_type};
}

void Rasterizer::ResetBindings(bool is_compute) {
    for (auto& image_id : bound_images) {
        texture_cache.GetImage(image_id).binding = {};
    }
    for (const auto [buffer, offset, size, is_written] : bound_buffers) {
        const auto dst_stage = is_compute ? vk::PipelineStageFlagBits2::eComputeShader
                                          : vk::PipelineStageFlagBits2::eAllGraphics;
        const auto write_flag =
            is_written ? vk::AccessFlagBits2::eShaderWrite : vk::AccessFlagBits2::eNone;
        runtime.AccessBuffer(buffer, offset, size, dst_stage,
                             vk::AccessFlagBits2::eShaderRead | write_flag);
    }
    // orbisport: the draw read these arenas through the GPU page table (SyncDmaMemory): later
    // copies into them wait for it.
    for (const auto* arena : dma_read_arenas) {
        runtime.AccessBuffer(arena, 0, arena->SizeBytes(),
                             is_compute ? vk::PipelineStageFlagBits2::eComputeShader
                                        : vk::PipelineStageFlagBits2::eAllGraphics,
                             vk::AccessFlagBits2::eShaderRead);
    }
    dma_read_arenas.clear();
    bound_images.clear();
    bound_buffers.clear();
    needs_barrier = false;
}

bool Rasterizer::IsComputeMetaClear(const Pipeline* pipeline) {
    if (!pipeline->IsCompute()) {
        return false;
    }

    // Most of the time when a metadata is updated with a shader it gets cleared. It means
    // we can skip the whole dispatch and update the tracked state instead. Also, it is not
    // intended to be consumed and in such rare cases (e.g. HTile introspection, CRAA) we
    // will need its full emulation anyways.
    const auto& info = pipeline->GetStage(Shader::SwStage::Compute);

    // Assume if a shader reads metadata, it is a copy shader.
    for (const auto& desc : info.buffers) {
        const VAddr address = desc.GetSharp(info).base_address;
        if (!desc.IsSpecial() && !desc.is_written && texture_cache.IsMeta(address)) {
            return false;
        }
    }

    // Metadata surfaces are tiled and thus need address calculation to be written properly.
    // If a shader wants to encode HTILE, for example, from a depth image it will have to compute
    // proper tile address from dispatch invocation id. This address calculation contains an xor
    // operation so use it as a heuristic for metadata writes that are probably not clears.
    if (!info.has_bitwise_xor) {
        // Assume if a shader writes metadata without address calculation, it is a clear shader.
        for (const auto& desc : info.buffers) {
            const VAddr address = desc.GetSharp(info).base_address;
            if (!desc.IsSpecial() && desc.is_written && texture_cache.ClearMeta(address)) {
                // Assume all slices were updates
                LOG_TRACE(Render_Vulkan, "Metadata update skipped");
                return true;
            }
        }
    }
    return false;
}

bool Rasterizer::IsComputeImageCopy(const Pipeline* pipeline) {
    if (!pipeline->IsCompute()) {
        return false;
    }

    // Ensure shader only has 2 bound buffers
    const auto& cs_pgm = CsRegs();
    const auto& info = pipeline->GetStage(Shader::SwStage::Compute);
    if (cs_pgm.num_thread_x.full != 64 || info.buffers.size() != 2 || !info.images.empty()) {
        return false;
    }

    // Those 2 buffers must both be formatted. One must be source and another destination.
    const auto& desc0 = info.buffers[0];
    const auto& desc1 = info.buffers[1];
    if (!desc0.is_formatted || !desc1.is_formatted || desc0.is_written == desc1.is_written) {
        return false;
    }

    // Buffers must have the same size and each thread of the dispatch must copy 1 dword of data
    const AmdGpu::Buffer buf0 = desc0.GetSharp(info);
    const AmdGpu::Buffer buf1 = desc1.GetSharp(info);
    if (buf0.GetSize() != buf1.GetSize() || cs_pgm.dim_x != (buf0.GetSize() / 256)) {
        return false;
    }

    // Find images the buffer alias
    const auto image0_id = texture_cache.FindImageFromRange(buf0.base_address, buf0.GetSize());
    if (!image0_id) {
        return false;
    }
    const auto image1_id =
        texture_cache.FindImageFromRange(buf1.base_address, buf1.GetSize(), false);
    if (!image1_id) {
        return false;
    }

    // Image copy must be valid
    VideoCore::Image& image0 = texture_cache.GetImage(image0_id);
    VideoCore::Image& image1 = texture_cache.GetImage(image1_id);
    if (image0.info.guest_size != image1.info.guest_size ||
        image0.info.pitch != image1.info.pitch || image0.info.guest_size != buf0.GetSize() ||
        image0.info.num_bits != image1.info.num_bits) {
        return false;
    }

    // Perform image copy
    VideoCore::Image& src_image = desc0.is_written ? image1 : image0;
    VideoCore::Image& dst_image = desc0.is_written ? image0 : image1;
    runtime.CopyColorAndDepth(&src_image, &dst_image);
    return true;
}

bool Rasterizer::IsComputeImageClear(const Pipeline* pipeline) {
    if (!pipeline->IsCompute()) {
        return false;
    }

    // Ensure shader only has 2 bound buffers
    const auto& cs_pgm = CsRegs();
    const auto& info = pipeline->GetStage(Shader::SwStage::Compute);
    if (cs_pgm.num_thread_x.full != 64 || info.buffers.size() != 2 || !info.images.empty()) {
        return false;
    }

    // From those 2 buffers, first must hold the clear vector and second the image being cleared
    const auto& desc0 = info.buffers[0];
    const auto& desc1 = info.buffers[1];
    if (desc0.is_formatted || !desc1.is_formatted || desc0.is_written || !desc1.is_written) {
        return false;
    }

    // First buffer must have size of vec4 and second the size of a single layer
    const AmdGpu::Buffer buf0 = desc0.GetSharp(info);
    const AmdGpu::Buffer buf1 = desc1.GetSharp(info);
    const u32 buf1_bpp = AmdGpu::NumBitsPerBlock(buf1.GetDataFmt());
    if (buf0.GetSize() != 16 || (cs_pgm.dim_x * 128ULL * (buf1_bpp / 8)) != buf1.GetSize()) {
        return false;
    }

    // Find image the buffer alias
    const auto image1_id =
        texture_cache.FindImageFromRange(buf1.base_address, buf1.GetSize(), false);
    if (!image1_id) {
        return false;
    }

    // Image clear must be valid
    VideoCore::Image& image1 = texture_cache.GetImage(image1_id);
    if (image1.info.guest_size != buf1.GetSize() || image1.info.num_bits != buf1_bpp ||
        image1.info.props.is_depth) {
        return false;
    }

    // Perform image clear
    const float* values = reinterpret_cast<float*>(buf0.base_address);
    const vk::ClearValue clear = {
        .color = {.float32 = std::array<float, 4>{values[0], values[1], values[2], values[3]}},
    };
    const VideoCore::SubresourceRange range = {
        .base =
            {
                .level = 0,
                .layer = 0,
            },
        .extent = image1.info.resources,
    };
    runtime.ClearImage(&image1, range, clear);
    return true;
}

// orbisport (2026-11-10, TLOU aim DoF too strong): ORBIS_WRITE_WATCH=<lo>-<hi> (hex) logs every GPU
// write into the guest range, whatever form it takes: colour target, depth/stencil target,
// written storage image, written buffer. Each distinct (kind, shader, address, size, format) once,
// at most ORBIS_WRITE_WATCH_MAX lines (default 300), with the draw number since start. The DoF
// CoC pass (CS f8a581e7) reads an R8 mask at 0x103f6a0000 (mask >= 0.5: no DoF for the pixel)
// that nothing in a whole captured frame writes (capture 20261106_124751): it stays 0 and every
// pixel past 5 m is blurred.
namespace WriteWatch {
struct State {
    u64 lo = 0, hi = 0;
    u32 max_lines = 300;
    std::atomic<u32> lines{0};
    std::atomic<u64> events{0};
    std::mutex mutex;
    std::set<u64> seen;
};
State& Get() {
    static State* s = [] {
        auto* st = new State;
        if (const char* env = std::getenv("ORBIS_WRITE_WATCH"); env && env[0]) {
            char* end = nullptr;
            st->lo = std::strtoull(env, &end, 16);
            st->hi = (end && *end == '-') ? std::strtoull(end + 1, nullptr, 16) : 0;
            if (st->hi <= st->lo) {
                st->lo = st->hi = 0;
            }
            if (const char* m = std::getenv("ORBIS_WRITE_WATCH_MAX"); m && m[0]) {
                st->max_lines = static_cast<u32>(std::strtoul(m, nullptr, 10));
            }
            std::printf("GPU: write watch on 0x%llx-0x%llx (ORBIS_WRITE_WATCH), max %u lines\n",
                        (unsigned long long)st->lo, (unsigned long long)st->hi, st->max_lines);
            std::fflush(stdout);
        }
        return st;
    }();
    return *s;
}
inline bool On() {
    return Get().hi != 0;
}
std::atomic<u64> draw_counter{0};
void Note(const char* kind, u64 shader, u64 addr, u64 size, const char* format, u32 width,
          u32 height) {
    auto& s = Get();
    if (s.hi == 0 || addr >= s.hi || addr + size <= s.lo) {
        return;
    }
    s.events.fetch_add(1, std::memory_order_relaxed);
    u64 key = std::hash<std::string_view>{}(kind) ^ (shader * 0x9E3779B97F4A7C15ull) ^
              (addr * 0xC2B2AE3D27D4EB4Full) ^ (size << 7) ^
              std::hash<std::string_view>{}(format ? format : "") ^ (u64{width} << 40) ^ height;
    {
        std::scoped_lock lk{s.mutex};
        if (!s.seen.insert(key).second) {
            return;
        }
    }
    if (s.lines.fetch_add(1, std::memory_order_relaxed) >= s.max_lines) {
        return;
    }
    std::printf("WriteWatch: %s shader %016llx addr %#llx size %#llx %s %ux%u (draw %llu, %llu "
                "watched writes so far)\n",
                kind, (unsigned long long)shader, (unsigned long long)addr,
                (unsigned long long)size, format ? format : "", width, height,
                (unsigned long long)draw_counter.load(std::memory_order_relaxed),
                (unsigned long long)s.events.load(std::memory_order_relaxed));
    std::fflush(stdout);
}
} // namespace WriteWatch

// orbisport: core/games/tlou/tlou_patches.c, ORBIS_TRACE_BUFFERS=1 (who set each buffer's GPU address;
// returns eboot offsets).
extern "C" int orbis_vsharp_origin(u64 addr, u64* base, u64* ret);

// orbisport (2026-11-10, TLOU aim DoF): ORBIS_CBUF_WATCH_PS=<hex>[,<hex>...] logs the read-only buffers
// the listed shaders bind: guest address, size, the first 32 dwords (float and hex) and, with
// ORBIS_TRACE_BUFFERS=1, the game code that set the buffer's address. Once per distinct (shader,
// address, contents), at most ORBIS_CBUF_WATCH_MAX lines (default 40). The DoF CoC pass (CS
// f8a581e7) takes its focus constants (1.8, -9, 9 at dwords 16..25) from such a buffer.
namespace CbufWatch {
struct State {
    std::vector<u64> hashes;
    u32 max_lines = 40;
    std::atomic<u32> lines{0};
    std::mutex mutex;
    std::set<u64> seen;
};
State& Get() {
    static State* s = [] {
        auto* st = new State;
        if (const char* env = std::getenv("ORBIS_CBUF_WATCH_PS"); env && env[0]) {
            const char* p = env;
            while (*p) {
                char* end = nullptr;
                const u64 h = std::strtoull(p, &end, 16);
                if (end == p) {
                    break;
                }
                st->hashes.push_back(h);
                p = end;
                while (*p == ',' || *p == ' ') {
                    ++p;
                }
            }
            if (const char* m = std::getenv("ORBIS_CBUF_WATCH_MAX"); m && m[0]) {
                st->max_lines = static_cast<u32>(std::strtoul(m, nullptr, 10));
            }
            std::printf("GPU: constant buffer watch on %zu shader(s) (ORBIS_CBUF_WATCH_PS)\n",
                        st->hashes.size());
            std::fflush(stdout);
        }
        return st;
    }();
    return *s;
}
bool Watched(u64 hash) {
    const auto& s = Get();
    return !s.hashes.empty() && std::find(s.hashes.begin(), s.hashes.end(), hash) != s.hashes.end();
}
void Log(u64 shader, u32 slot, VAddr addr, u64 size) {
    auto& s = Get();
    if (s.lines.load(std::memory_order_relaxed) >= s.max_lines) {
        return;
    }
    u32 words[32] = {};
    const u64 n = std::min<u64>(size, sizeof(words));
    std::memcpy(words, reinterpret_cast<const void*>(addr), n);
    // Distinct contents of dwords 16..31 only (the DoF CoC constants): TLOU allocates the buffer anew
    // every frame and dwords 0..1 change every frame (run 142140: 60 lines in the first second).
    u64 key = shader ^ (u64{slot} << 58);
    for (u32 i = 16; i < 32; ++i) {
        key = key * 0x100000001B3ull ^ words[i];
    }
    {
        std::scoped_lock lk{s.mutex};
        if (!s.seen.insert(key).second) {
            return;
        }
    }
    if (s.lines.fetch_add(1, std::memory_order_relaxed) >= s.max_lines) {
        return;
    }
    std::string text = fmt::format("CbufWatch: shader {:016x} slot {} buffer {:#x} size {:#x}\n",
                                   shader, slot, addr, size);
    for (u32 i = 0; i < 32; i += 8) {
        text += fmt::format("    +{:3}:", i * 4);
        for (u32 j = i; j < i + 8; ++j) {
            float f;
            std::memcpy(&f, &words[j], 4);
            text += fmt::format(" {:>10.4g}", f);
        }
        text += "  |";
        for (u32 j = i; j < i + 8; ++j) {
            text += fmt::format(" {:08x}", words[j]);
        }
        text += "\n";
    }
    u64 base = 0, ret[4] = {};
    if (orbis_vsharp_origin(addr, &base, ret)) {
        text += fmt::format("    address set (base {:#x}) by eboot+{:#x} < +{:#x} < +{:#x} < +{:#x}\n",
                            base, ret[0], ret[1], ret[2], ret[3]);
    }
    std::fputs(text.c_str(), stdout);
    std::fflush(stdout);
}
} // namespace CbufWatch

void Rasterizer::BindBuffers(const Shader::Info& stage, const PreparedStage* prepared,
                             Shader::Backend::Bindings& binding,
                             Shader::PushData& push_data, u32& write_index) {
    const u64 alignment = instance.StorageMinAlignment();
    // 2026-12-04: the particle shadow's bind census took the shadow's global lock for every buffer
    // binding of every draw and dispatch (~340k/s, on DrawRec); it answered its question (graphics
    // never binds particle buffers), so it is opt-in now: ORBIS_PS_CENSUS=1.
    static const bool ps_census = [] {
        const char* e = std::getenv("ORBIS_PS_CENSUS");
        return e && e[0] == '1' && orbisgpu_ps_enabled();
    }();
    DrawRecProf::BufStats* const prof_buf = DrawRecProf::CurBuf(); // ORBIS_DRAWREC_PROFILE
    u64 prof_t = 0;
    const auto prof_mark = [&](DrawRecProf::BufPart part) {
        if (prof_buf) {
            const u64 now = __rdtsc();
            prof_buf->cyc[part] += now - prof_t;
            prof_t = now;
        }
    };
    for (u32 buffer_index = 0; buffer_index < stage.buffers.size(); ++buffer_index) {
        if (prof_buf) {
            prof_t = __rdtsc();
        }
        const auto& desc = stage.buffers[buffer_index];
        if (ps_census && !desc.IsSpecial()) { // particle shadow census (diagnostic)
            ParticleShadow::NoteBufferBind(desc.GetSharp(stage).base_address,
                                           static_cast<u32>(stage.pgm_hash),
                                           stage.hw_stage == Shader::HwStage::Compute);
        }
        const RingBinding* ring = num_ring_stages ? FindRingBinding(stage, buffer_index) : nullptr;
        if (ring) {
            // Copied by the GPU command thread into the constant ring (read-only).
            // spartanport: dump the ring's own copy, not the guest address. A binding whose bytes came
            // from the host keeps `address` as a label only, and it can be zero; IsValidGpuMapping
            // merely range checks against the 40 bit GPU limit, so zero passed through and the
            // dump read address zero (crash on the frame capture key).
            if (FrameCapture::Active()) {
                FrameCapture::Buffer(stage.pgm_hash, buffer_index, ring->address,
                                     constant_ring->Data(ring->offset), ring->size);
            }
            if (!desc.IsSpecial()) {
                if ((ring->guest_size ? ring->guest_size : ring->size) == 864 && gbuffer_draw &&
                    memory->IsValidGpuMapping(ring->address, 0)) {
                    camera_motion->OnConstants(reinterpret_cast<const float*>(ring->address));
                }
                if (stage.pgm_hash == 0xb80f7eb2) {
                    static int s_logged_b80f_buf = 0;
                    if (s_logged_b80f_buf++ < 10) {
                        const float* pf = reinterpret_cast<const float*>(constant_ring->Data(ring->offset));
                        std::printf("BindBuffers b80f7eb2 buf[%u] ring data: %f %f %f %f (sz=%u)\n",
                                    buffer_index, pf[0], pf[1], pf[2], pf[3], (unsigned)ring->size);
                        std::fflush(stdout);
                    }
                }
                push_data.AddOffset(binding.buffer, 0);
            }
            buffer_infos.emplace_back(constant_ring->Handle(), ring->offset, ring->size);
            if (prof_buf) {
                prof_mark(DrawRecProf::BRing);
                ++prof_buf->n_ring;
            }
        } else if (desc.IsSpecial()) {
            if (desc.buffer_type == Shader::BufferType::GdsBuffer) {
                const auto* gds_buf = buffer_cache.GetGdsBuffer();
                buffer_infos.emplace_back(gds_buf->Handle(), 0, gds_buf->SizeBytes());
                needs_barrier |= runtime.IsBufferAccessed(gds_buf, 0, gds_buf->SizeBytes());
            } else if (desc.buffer_type == Shader::BufferType::Flatbuf) {
                auto& vk_buffer = buffer_cache.GetStreamBuffer();
                const u32 ubo_size = stage.FlatUserData().size() * sizeof(u32);
                if (FrameCapture::Active()) {
                    FrameCapture::Buffer(stage.pgm_hash, binding.buffer, 0,
                                         stage.FlatUserData().data(), ubo_size);
                }
                const u64 offset =
                    vk_buffer.Copy(stage.FlatUserData().data(), ubo_size, alignment);
                buffer_infos.emplace_back(vk_buffer.Handle(), offset, ubo_size);
            } else if (desc.buffer_type == Shader::BufferType::ClipPlanes) {
                // Permutations compiled without enabled planes never read the buffer, so the
                // declared binding is satisfied with a null descriptor instead of a copy.
                if (Regs().clipper_control.user_clip_plane_enable == 0) {
                    buffer_infos.emplace_back(VK_NULL_HANDLE, 0, VK_WHOLE_SIZE);
                } else {
                    auto& vk_buffer = buffer_cache.GetStreamBuffer();
                    std::array<float, AmdGpu::NUM_CLIP_PLANES * 4> planes{};
                    for (u32 i = 0; i < AmdGpu::NUM_CLIP_PLANES; ++i) {
                        const auto& plane = Regs().clip_user_data[i];
                        planes[i * 4 + 0] = std::bit_cast<float>(plane.data_x);
                        planes[i * 4 + 1] = std::bit_cast<float>(plane.data_y);
                        planes[i * 4 + 2] = std::bit_cast<float>(plane.data_z);
                        planes[i * 4 + 3] = std::bit_cast<float>(plane.data_w);
                    }
                    const u32 ubo_size = static_cast<u32>(sizeof(planes));
                    const u64 offset = vk_buffer.Copy(planes.data(), ubo_size, alignment);
                    buffer_infos.emplace_back(vk_buffer.Handle(), offset, ubo_size);
                }
            } else if (desc.buffer_type == Shader::BufferType::BdaPagetable) {
                const auto* bda_buffer = buffer_cache.GetBdaPageTableBuffer();
                buffer_infos.emplace_back(bda_buffer->Handle(), 0, bda_buffer->SizeBytes());
            } else if (desc.buffer_type == Shader::BufferType::FaultBuffer) {
                const auto* fault_buffer = buffer_cache.GetFaultBuffer();
                buffer_infos.emplace_back(fault_buffer->Handle(), 0, fault_buffer->SizeBytes());
            } else if (desc.buffer_type == Shader::BufferType::SharedMemory) {
                auto& lds_buffer = buffer_cache.GetStreamBuffer();
                const auto& cs_program = CsRegs();
                const auto lds_size = cs_program.SharedMemSize() * cs_program.NumWorkgroups();
                const auto [data, offset] = lds_buffer.Map(lds_size, alignment);
                std::memset(data, 0, lds_size);
                lds_buffer.Commit();
                buffer_infos.emplace_back(lds_buffer.Handle(), offset, lds_size);
            } else {
                UNREACHABLE_MSG("Unexpected buffer type {}", u32(desc.buffer_type));
            }
            if (prof_buf) {
                prof_mark(DrawRecProf::BSpecial);
                ++prof_buf->n_special;
            }
        } else {
            const auto vsharp =
                prepared ? prepared->buffer_sharps[buffer_index] : desc.GetSharp(stage);
            if (vsharp.GetSize() == 864 && gbuffer_draw &&
                memory->IsValidGpuMapping(vsharp.base_address, 0)) {
                camera_motion->OnConstants(reinterpret_cast<const float*>(vsharp.base_address));
            }
            // Object motion research: the vertex shader buffers of G-buffer draws.
            if (FrameCapture::Active() && gbuffer_draw && stage.sw_stage == Shader::SwStage::Vertex &&
                vsharp.base_address != 0 && memory->IsValidGpuMapping(vsharp.base_address, 0)) {
                const auto* f = reinterpret_cast<const float*>(vsharp.base_address);
                char note[192];
                std::snprintf(note, sizeof(note),
                              "\n  gb vs %08x slot %u at %#llx size %u stride %u: %g %g %g %g",
                              u32(stage.pgm_hash), binding.buffer,
                              (unsigned long long)vsharp.base_address, u32(vsharp.GetSize()),
                              u32(vsharp.GetStride()), f[0], f[1], f[2], f[3]);
                FrameCapture::Note(note);
            }
            if (FrameCapture::Active() && vsharp.base_address != 0 && vsharp.GetSize() != 0 &&
                memory->IsValidGpuMapping(vsharp.base_address, 0)) {
                FrameCapture::Buffer(stage.pgm_hash, binding.buffer, vsharp.base_address,
                                     reinterpret_cast<const void*>(vsharp.base_address),
                                     memory->ClampRangeSize(vsharp.base_address, vsharp.GetSize()));
            }
            if (!desc.is_written && vsharp.base_address != 0 && vsharp.GetSize() != 0 &&
                CbufWatch::Watched(stage.pgm_hash) &&
                memory->IsValidGpuMapping(vsharp.base_address, 0)) {
                CbufWatch::Log(stage.pgm_hash, binding.buffer, vsharp.base_address,
                               memory->ClampRangeSize(vsharp.base_address, vsharp.GetSize()));
            }
            if (vsharp.base_address == 0 || vsharp.GetSize() == 0) {
                buffer_infos.emplace_back(VK_NULL_HANDLE, 0, VK_WHOLE_SIZE);
            } else {
                u64 size = memory->ClampRangeSize(vsharp.base_address, vsharp.GetSize());
                // orbisport (2026-11-02, Days Gone): "unbounded" read-only descriptors (num_records
                // at its maximum, 0xFFFFFFF0 bytes at stride 16) cover whatever committed memory
                // follows the base, up to 1.7 GiB, and the arena makes all of it resident in VRAM
                // (ErrorOutOfDeviceMemory on a 4 GiB card, run_20261102_203709.log). Cap them at
                // ORBIS_UNBOUNDED_BINDING_MB (default 256; 0 = no cap). Reads past the cap return
                // zero (robust buffer access): missing data rather than a crash.
                if (!desc.is_written && vsharp.GetSize() >= 0xFFFF0000ull) {
                    static const u64 cap = [] {
                        const char* env = std::getenv("ORBIS_UNBOUNDED_BINDING_MB");
                        const u64 mb = env ? std::strtoull(env, nullptr, 10) : 256;
                        std::printf("GPU: unbounded read-only bindings capped at %llu MiB "
                                    "(ORBIS_UNBOUNDED_BINDING_MB, 0 = no cap)\n",
                                    (unsigned long long)mb);
                        return mb << 20;
                    }();
                    if (cap && size > cap) {
                        size = cap;
                    }
                }
                // orbisport (2026-11-14, ORBIS_BIND_READ_EXTENT, default on): a read-only binding
                // whose accesses all have a known upper bound (BufferResource::const_read_end, the
                // shader's read extent) is bound and made resident only that far. GoT's 5e89a8b4
                // reads < 256 bytes of a 256 MiB V# whose base moves every frame.
                {
                    static const bool use_extent = [] {
                        const char* env = std::getenv("ORBIS_BIND_READ_EXTENT");
                        return !(env && env[0] == '0');
                    }();
                    if (use_extent && !desc.is_written && desc.const_read_end != 0) {
                        const u64 extent = Common::AlignUp(u64(desc.const_read_end), 256);
                        if (extent < size) {
                            size = extent;
                        }
                    }
                }
                if (size != vsharp.GetSize()) {
                    LOG_TRACE(Render, "Clamped size from {} to {} for stage {:#x}",
                              vsharp.GetSize(), size, stage.pgm_hash);
                }
                prof_mark(DrawRecProf::BSharp);
                if (desc.is_written) {
                    VideoCore::SetGpuWriteTraceShader(stage.pgm_hash);
                    if (WriteWatch::On()) {
                        WriteWatch::Note("written buffer", stage.pgm_hash, vsharp.base_address,
                                         size, "", vsharp.GetStride(), 0);
                    }
                }
                ProducerTrace::NoteBinding(stage.pgm_hash, stage.sw_stage == Shader::SwStage::Compute,
                                           vsharp.base_address, size, desc.is_written);
                if (desc.is_written) {
                    ResultLane::NoteOutput(stage.pgm_hash, vsharp.base_address, size, false, false);
                }
                const bool track_write = desc.is_written;
                // orbisport (diagnostic, inFamous out of video memory): bindings of 128 MiB or
                // more make that much guest memory resident in VRAM at once. Once per shader and
                // address.
                if (size >= (128ull << 20)) {
                    static std::mutex big_mutex;
                    static std::set<std::pair<u64, VAddr>> big_seen;
                    std::scoped_lock big_lock{big_mutex};
                    if (big_seen.emplace(stage.pgm_hash, vsharp.base_address).second) {
                        std::printf("Large GPU binding: shader %016llx binds %llu MiB at 0x%llx (%s, "
                                    "stride %u)\n",
                                    (unsigned long long)stage.pgm_hash,
                                    (unsigned long long)(size >> 20),
                                    (unsigned long long)vsharp.base_address,
                                    desc.is_written ? "written" : "read only",
                                    (unsigned)vsharp.GetStride());
                        // What the range holds, once per range: data or zeros per 256 MiB slice
                        // (non-destructive: unreadable pages, e.g. GPU-written ones, are skipped,
                        // so no readback is triggered).
                        // Opt-in (ORBIS_RANGE_SCAN=1): the binding's size varies, so it rescans
                        // gigabytes now and then (~1% of the GPU thread in inFamous, 2026-10-27).
                        static const bool range_scan = [] {
                            const char* env = std::getenv("ORBIS_RANGE_SCAN");
                            return env && env[0] == '1';
                        }();
                        static std::set<std::pair<VAddr, u64>> scanned;
                        if (range_scan && scanned.emplace(vsharp.base_address, size).second) {
                            // inline (a one-time pause of a few seconds): it cannot fault
                            // (ReadProcessMemory), and the out-of-memory stop follows within a
                            // second, before a background scan finishes (2026-10-26 20:12).
                            const auto t0 = std::chrono::steady_clock::now();
                            ReportRangeContent(vsharp.base_address, size);
                            std::printf("Range content scan took %.1f s\n",
                                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                        }
                        std::fflush(stdout);
                    }
                }
                if (track_write && gpu_fixup) {
                    gpu_fixup->NoteWrittenGuestRange(vsharp.base_address, size);
                }
                prof_mark(DrawRecProf::BNotes);
                VideoCore::SetArenaGrowthSource(stage.pgm_hash);
                const auto [buffer, offset] = buffer_cache.ObtainBuffer(
                    vsharp.base_address, size, track_write, desc.is_formatted);
                VideoCore::SetArenaGrowthSource(0);
                if (prof_buf) {
                    const u64 before = prof_t;
                    prof_mark(DrawRecProf::BObtain);
                    const u32 w = desc.is_written ? 1 : 0, bucket = DrawRecProf::SizeBucket(size);
                    ++prof_buf->size_n[w][bucket];
                    prof_buf->size_cyc[w][bucket] += prof_t - before;
                    ++(w ? prof_buf->n_written : prof_buf->n_read);
                }
                const u64 offset_aligned = Common::AlignDown(offset, alignment);
                const u64 adjust = offset - offset_aligned;
                if (adjust % 4 != 0) {
                    LOG_WARNING(Render_Vulkan, "Buffer binding in shader {:#x} isn't dword aligned",
                                stage.pgm_hash);
                }
                push_data.AddOffset(binding.buffer, adjust);
                buffer_infos.emplace_back(buffer->Handle(), offset_aligned, size + adjust);
                bound_buffers.emplace_back(buffer, offset, size, desc.is_written);
                if (track_write) {
                    // Raw storage-buffer writes can also make an aliased cached image stale.
                    texture_cache.InvalidateMemoryFromGPU(vsharp.base_address, size);
                }
                prof_mark(DrawRecProf::BTexInval);
                needs_barrier |= runtime.IsBufferAccessed(buffer, offset, size, desc.is_written);
                prof_mark(DrawRecProf::BBarrier);
            }
        }

        auto& set_write = set_writes[write_index++];
        set_write.dstSet = VK_NULL_HANDLE;
        set_write.dstBinding = binding.unified++;
        set_write.dstArrayElement = 0;
        set_write.descriptorCount = 1;
        set_write.descriptorType = vk::DescriptorType::eStorageBuffer;
        set_write.pBufferInfo = &buffer_infos.back();
        ++binding.buffer;
    }
}

Rasterizer::ImageDescCacheEntry& Rasterizer::CachedImageDescEntry(const AmdGpu::Image& sharp,
                                                                   const Shader::ImageResource& res,
                                                                   u64 hash) {
    std::array<u64, 4> key;
    std::memcpy(key.data(), &sharp, sizeof(key));
    // spartanport: needs_native too, since FindImage resolves partial height views only for it.
    const u32 flags = u32(res.is_written) | u32(res.is_depth) << 1 | u32(res.is_array) << 2 |
                      u32(res.needs_native) << 3;
    // Two-way set associative: a frame binds a few thousand distinct T#s.
    auto* set = &image_desc_cache[(hash % (image_desc_cache.size() / 2)) * 2];
    const auto matches = [&](const ImageDescCacheEntry& e) {
        return e.flags == flags && e.sharp == key;
    };
    const bool disabled = OrbisToggle::Disabled(OrbisToggle::ImageDescCache);
    ImageDescCacheEntry* slot = nullptr;
    if (!disabled && matches(set[0])) {
        slot = &set[0];
    } else if (!disabled && matches(set[1])) {
        slot = &set[1];
    } else {
        // Replace the least recently used way that no binding of this call points at.
        slot = set[0].last_use <= set[1].last_use ? &set[0] : &set[1];
        if (slot->pinned == bind_epoch) {
            slot = slot == &set[0] ? &set[1] : &set[0];
        }
        if (slot->pinned == bind_epoch) {
            slot = &image_desc_overflow.emplace_back();
        }
    }
    slot->last_use = ++desc_use_counter;
    auto& entry = *slot;
    if (entry.flags != flags || entry.sharp != key ||
        OrbisToggle::Disabled(OrbisToggle::ImageDescCache)) {
        entry.desc = VideoCore::TextureCache::ImageDesc{sharp, res};
        entry.sharp = key;
        entry.flags = flags;
        entry.found_generation = ~0ULL;
        entry.view_memo = {};
    }
    return entry;
}

// orbisport (2026-11-06, TLOU aim/scope depth of field: vertical rainbow bands past the focus
// distance). ORBIS_TEX_WATCH_PS=<hex>[,<hex>...] logs every T# the listed shaders bind next to
// the cached image it resolved to: address, format, size, pitch, tile mode, guest size, the view's
// mip/layer, and whether a reduced scene proxy may be sampled instead. Each unique combination is
// printed once, at most ORBIS_TEX_WATCH_MAX lines (default 400). Such shaders skip the texture-set
// memo so every binding is seen.
namespace {
struct TexWatchState {
    std::vector<u64> hashes;
    u32 max_lines = 400;
    std::atomic<u32> lines{0};
    std::mutex mutex;
    std::set<u64> seen;
};
TexWatchState& TexWatch() {
    static TexWatchState* state = [] {
        auto* s = new TexWatchState;
        if (const char* env = std::getenv("ORBIS_TEX_WATCH_PS"); env && env[0]) {
            const char* p = env;
            while (*p) {
                char* end = nullptr;
                const u64 h = std::strtoull(p, &end, 16);
                if (end == p) {
                    break;
                }
                s->hashes.push_back(h);
                p = end;
                while (*p == ',' || *p == ' ' || *p == ';') {
                    ++p;
                }
            }
            if (const char* m = std::getenv("ORBIS_TEX_WATCH_MAX"); m && m[0]) {
                s->max_lines = static_cast<u32>(std::strtoul(m, nullptr, 10));
            }
            std::printf("GPU: texture watch on %zu shader(s) (ORBIS_TEX_WATCH_PS), max %u lines\n",
                        s->hashes.size(), s->max_lines);
            std::fflush(stdout);
        }
        return s;
    }();
    return *state;
}
bool TexWatched(u64 hash) {
    const auto& w = TexWatch();
    return !w.hashes.empty() && std::find(w.hashes.begin(), w.hashes.end(), hash) != w.hashes.end();
}
void TexWatchLog(u64 pgm_hash, u32 slot, const VideoCore::TextureCache::ImageDesc& desc,
                 VideoCore::ImageId image_id, const VideoCore::Image& image, bool proxy_ok,
                 bool scene_reduced, bool memo) {
    auto& w = TexWatch();
    if (w.lines.load(std::memory_order_relaxed) >= w.max_lines) {
        return;
    }
    const auto& a = desc.info;
    const auto& b = image.info;
    const auto& v = desc.view_info;
    u64 key = pgm_hash * 0x9E3779B97F4A7C15ull;
    key ^= (u64{slot} << 58) ^ a.guest_address ^ (u64{a.size.width} << 44) ^
           (u64{a.size.height} << 30) ^ (u64{static_cast<u32>(a.pixel_format)} << 8);
    key = key * 0xC2B2AE3D27D4EB4Full ^ b.guest_address ^ (u64{image_id.index} << 40) ^
          (u64{v.range.base.level} << 36) ^ (u64{b.size.width} << 20) ^ b.size.height;
    {
        std::scoped_lock lk{w.mutex};
        if (!w.seen.insert(key).second) {
            return;
        }
    }
    if (w.lines.fetch_add(1, std::memory_order_relaxed) >= w.max_lines) {
        return;
    }
    const auto& r = desc.raw_tsharp;
    std::printf(
        "TexWatch ps %08llx slot %u memo %d proxy_ok %d reduced %d | T# %#llx %s %ux%ux%u pitch %u "
        "tile %u bits %u gsize %#x lv %u ly %u type %u | view %s lv %u+%u ly %u+%u | img #%u "
        "%#llx (%+lld) %s %ux%ux%u pitch %u tile %u bits %u gsize %#x lv %u ly %u type %u depth %d "
        "| raw %08x %08x %08x %08x %08x %08x %08x %08x\n",
        (unsigned long long)pgm_hash, slot, int(memo), int(proxy_ok), int(scene_reduced),
        (unsigned long long)a.guest_address, vk::to_string(a.pixel_format).c_str(), a.size.width,
        a.size.height, a.size.depth, a.pitch, static_cast<u32>(a.tile_mode), a.num_bits,
        a.guest_size, a.resources.levels, a.resources.layers, static_cast<u32>(a.type),
        vk::to_string(v.format).c_str(), v.range.base.level, v.range.extent.levels,
        v.range.base.layer, v.range.extent.layers, image_id.index,
        (unsigned long long)b.guest_address, (long long)(a.guest_address - b.guest_address),
        vk::to_string(b.pixel_format).c_str(), b.size.width, b.size.height, b.size.depth, b.pitch,
        static_cast<u32>(b.tile_mode), b.num_bits, b.guest_size, b.resources.levels,
        b.resources.layers, static_cast<u32>(b.type), int(b.props.is_depth), r[0], r[1], r[2],
        r[3], r[4], r[5], r[6], r[7]);
    std::fflush(stdout);
}
} // namespace

void Rasterizer::BindTextures(const Shader::Info& stage, const PreparedStage* prepared,
                              Shader::Backend::Bindings& binding, u32& write_index,
                              bool& barrier, bool on_helper) {
    VideoCore::SetMemTimelineShader(stage.pgm_hash);
    const u32 first_image_idx = image_infos.size();
    TextureSet* set_slot = nullptr;
    const bool tex_watch = TexWatched(stage.pgm_hash);
    if (!on_helper && !tex_watch &&
        BindTexturesFromSet(stage, prepared, first_image_idx, barrier, set_slot)) {
        // Descriptor writes: one per image (no mip arrays in a memoized set).
        for (u32 i = 0; i < stage.images.size(); ++i) {
            auto& set_write = set_writes[write_index++];
            set_write.dstSet = VK_NULL_HANDLE;
            set_write.dstBinding = binding.unified++;
            set_write.dstArrayElement = 0;
            set_write.descriptorCount = 1;
            set_write.descriptorType = vk::DescriptorType::eSampledImage;
            set_write.pImageInfo = &image_infos[first_image_idx + i];
        }
        BindSamplers(stage, prepared, binding, write_index);
        return;
    }
    image_bindings.clear();
    image_binding_entries.clear();
    image_desc_overflow.clear();
    image_desc_storage.clear();
    ++bind_epoch;
    // To emulate storing to explicit mip levels, build a descriptor array with each mip level.
    boost::container::small_vector<u32, 8> image_descriptor_array_sizes;
    // TextureSetMemo: what this call resolves, to remember when the set qualifies.
    // orbisport (2026-11-11): only the stage's image count of entries is initialized (and copied
    // into the set below), not all 16 every call: ~38% of this function's own time in inFamous.
    static_assert(std::is_trivially_destructible_v<TextureSetEntry>);
    alignas(TextureSetEntry) std::byte resolved_storage[sizeof(TextureSetEntry) *
                                                        TextureSet::MaxImages];
    const u32 resolved_count =
        std::min<u32>(static_cast<u32>(stage.images.size()), TextureSet::MaxImages);
    auto* resolved_data = reinterpret_cast<TextureSetEntry*>(resolved_storage);
    std::uninitialized_value_construct_n(resolved_data, resolved_count);
    const std::span<TextureSetEntry> resolved(resolved_data, resolved_count);
    bool set_ok = set_slot != nullptr;
    // SampleSceneProxies: bindings that may read a reduced scene proxy instead of the native
    // image (normalized sampling only; see Shader::ImageResource::needs_native).
    boost::container::small_vector<bool, 16> binding_proxy_ok;
    const bool sample_proxies = !OrbisToggle::Disabled(OrbisToggle::SampleSceneProxies) &&
                                !on_helper && scene_targets->Reduced();

    for (u32 image_index = 0; image_index < stage.images.size(); ++image_index) {
        const auto& image_desc = stage.images[image_index];
        // orbisport (2026-11-15): an array of T#s read in a loop (Shader::ImageResource::array_count,
        // e.g. GoT's occlusion cull c7542465 sampling table[i * 8] for i < table[66]). One binding per
        // element: invalid or unmapped elements (past the game's loop bound) are bound as null.
        if (image_desc.array_count > 1) {
            set_ok = false;
            // Per-workgroup T#s (index WorkgroupId[c] >> s, e.g. GoT's terrain patches): the walker
            // copied array_count entries whatever the game's table holds; only the elements this
            // dispatch's workgroups can select are real (the rest may be bytes past the table).
            // Indirect dispatches (dims unknown here) bind every element that looks valid.
            u32 last_element = image_desc.array_count - 1;
            // (array_wg_shift 0xFE: a waterfall-loop index, bounded only by the game's table)
            if (image_desc.array_wg_shift < 32 && stage.sw_stage == Shader::SwStage::Compute &&
                !dispatch_indirect) {
                const auto& cs = CsRegs();
                const u32 dims[3] = {cs.dim_x, cs.dim_y, cs.dim_z};
                const u32 dim = dims[std::min<u32>(image_desc.array_wg_comp, 2)];
                last_element = dim == 0 ? 0u
                                        : std::min<u32>(last_element,
                                                        (dim - 1) >> image_desc.array_wg_shift);
            }
            // orbisport (2026-11-15, debug): ORBIS_TRACE_ARRAY_BIND=<shader hash>: each element of
            // that shader's T# arrays (address, format, size, bound or why not), first 6 binds.
            static const u32 trace_array_hash = [] {
                const char* e = std::getenv("ORBIS_TRACE_ARRAY_BIND");
                return e && *e ? static_cast<u32>(std::strtoul(e, nullptr, 16)) : 0u;
            }();
            static std::atomic<int> traced_binds{0};
            const bool trace_array = trace_array_hash &&
                                     static_cast<u32>(stage.pgm_hash) == trace_array_hash &&
                                     traced_binds.fetch_add(1, std::memory_order_relaxed) < 6 * 3;
            for (u32 k = 0; k < image_desc.array_count; ++k) {
                const auto element = image_desc.GetSharpElement(stage, k);
                const auto element_fmt = element.GetDataFmt();
                const char* reject =
                    k > last_element                                    ? "past dispatch"
                    : element.Address() == 0                            ? "address 0"
                    : element_fmt == AmdGpu::DataFormat::FormatInvalid  ? "format invalid"
                    : !memory->IsValidGpuMapping(element.Address(), 0)  ? "unmapped"
                    : !IsKnownFormat(element_fmt, element.GetNumberFmt()) ? "unknown format"
                    : !PlausibleTSharp(element)                         ? "garbage descriptor"
                                                                        : nullptr;
                if (trace_array) {
                    std::printf("Array bind %08x img %u elem %u: addr %#llx fmt %u/%u %ux%u %s\n",
                                trace_array_hash, image_index, k,
                                static_cast<unsigned long long>(element.Address()),
                                static_cast<u32>(element_fmt),
                                static_cast<u32>(element.GetNumberFmt()), element.width + 1,
                                element.height + 1, reject ? reject : "bound");
                    std::fflush(stdout);
                }
                if (reject) {
                    image_bindings.emplace_back(VideoCore::ImageId{},
                                                &image_desc_storage.emplace_back());
                    image_binding_entries.push_back(nullptr);
                    binding_proxy_ok.push_back(false);
                    continue;
                }
                auto& desc =
                    image_desc_storage.emplace_back(CachedImageDescEntry(element, image_desc).desc);
                if (!PlausibleImage(desc.info, memory, instance.GetMaxImageArrayLayers())) {
                    if (trace_array) {
                        std::printf("Array bind %08x img %u elem %u: impossible image (%u bytes)\n",
                                    trace_array_hash, image_index, k, desc.info.guest_size);
                    }
                    image_bindings.emplace_back(VideoCore::ImageId{},
                                                &image_desc_storage.emplace_back());
                    image_binding_entries.push_back(nullptr);
                    binding_proxy_ok.push_back(false);
                    continue;
                }
                desc.shader_hash = stage.pgm_hash;
                desc.binding_slot = image_index;
                desc.srt_fallback = stage.IsSrtFallback();
                std::memcpy(desc.raw_tsharp.data(), &element, sizeof(desc.raw_tsharp));
                desc.srt_offset = 0;
                auto& [image_id, _] = image_bindings.emplace_back(VideoCore::ImageId{}, &desc);
                image_binding_entries.push_back(nullptr);
                binding_proxy_ok.push_back(false);
                image_id = texture_cache.FindImage(desc);
                auto* image = &texture_cache.GetImage(image_id);
                if (auto depth_image_id = texture_cache.GetAssociatedDepth(*image)) {
                    image_id = depth_image_id;
                    image = &texture_cache.GetImage(image_id);
                }
                if (image->binding.is_bound) {
                    image->binding.force_general |= image_desc.is_written;
                }
                image->binding.is_bound = 1u;
            }
            image_descriptor_array_sizes.push_back(image_desc.array_count);
            continue;
        }
        const auto tsharp =
            prepared ? prepared->image_sharps[image_index] : image_desc.GetSharp(stage);
        // spartanport: a hash lookup per texture per draw for a diagnostic only.
        static const bool warn_meta = std::getenv("ORBIS_WARN_META_TEXTURE") != nullptr;
        if (warn_meta && texture_cache.IsMeta(tsharp.Address())) {
            LOG_WARNING(Render_Vulkan, "Unexpected metadata read by a shader (texture)");
        }

        const auto data_fmt = tsharp.GetDataFmt();
        const auto num_fmt = tsharp.GetNumberFmt();
        if (tex_watch && (tsharp.Address() == 0 || data_fmt == AmdGpu::DataFormat::FormatInvalid)) {
            // orbisport (2026-11-10, TLOU title screen curtains): which slots the game leaves empty.
            u32 raw[8] = {};
            std::memcpy(raw, &tsharp, std::min(sizeof(raw), sizeof(tsharp)));
            static std::atomic<u32> null_lines{0};
            if (null_lines.fetch_add(1, std::memory_order_relaxed) < 200) {
                std::printf("TexWatch ps %08llx slot %u NULL (address %#llx data_fmt %u, prepared %d) | raw "
                            "%08x %08x %08x %08x %08x %08x %08x %08x\n",
                            (unsigned long long)stage.pgm_hash, image_index,
                            (unsigned long long)tsharp.Address(), static_cast<u32>(data_fmt),
                            int(prepared != nullptr), raw[0], raw[1], raw[2], raw[3], raw[4],
                            raw[5], raw[6], raw[7]);
                // orbisport (2026-11-10 evening): the line above shows tsharp AFTER GetSharp, which
                // replaces a failed fetch, an invalid T# and a depth-compare T# that is not
                // Format16/Format32 with Image::Null (1c400000/90d00fac is that placeholder, not the
                // game's bytes). This line shows what the game's resource table really holds.
                AmdGpu::Image game{};
                const bool fetched = image_desc.Fetch(stage.FlatUserData().data(), &game);
                u32 graw[8] = {};
                std::memcpy(graw, &game, std::min(sizeof(graw), sizeof(game)));
                std::printf("TexWatch ps %08llx slot %u game T#: fetched %d valid %d is_depth %d r128 %d "
                            "address %#llx data_fmt %u num_fmt %u type %u %ux%u | raw "
                            "%08x %08x %08x %08x %08x %08x %08x %08x\n",
                            (unsigned long long)stage.pgm_hash, image_index, int(fetched),
                            int(fetched && game.Valid()), int(image_desc.is_depth),
                            int(image_desc.is_r128), (unsigned long long)game.Address(),
                            static_cast<u32>(game.GetDataFmt()), static_cast<u32>(game.GetNumberFmt()),
                            static_cast<u32>(game.type), u32(game.width) + 1, u32(game.height) + 1,
                            graw[0], graw[1], graw[2], graw[3], graw[4], graw[5], graw[6], graw[7]);
                std::fflush(stdout);
            }
        }
        if (tsharp.Address() == 0 || data_fmt == AmdGpu::DataFormat::FormatInvalid) {
            image_bindings.emplace_back(VideoCore::ImageId{}, &image_desc_storage.emplace_back());
            image_binding_entries.push_back(nullptr);
            binding_proxy_ok.push_back(false);
            image_descriptor_array_sizes.push_back(1);
            continue;
        }

        if (!memory->IsValidGpuMapping(tsharp.Address(), 0) ||
            !IsKnownFormat(data_fmt, num_fmt) || !PlausibleTSharp(tsharp)) {
            static std::atomic<u32> rejected_logged{0};
            if (rejected_logged.fetch_add(1, std::memory_order_relaxed) < 16) {
                LOG_WARNING(Render_Vulkan,
                            "Rejecting invalid T# (bound as null) address={:#x}, pitch={}, "
                            "width={}, height={}, data_format={}, num_format={}, tile mode {}, "
                            "swizzle {}{}{}{}, shader {:#x} (first 16 logged)",
                            tsharp.Address(), tsharp.pitch, u32(tsharp.width) + 1,
                            u32(tsharp.height) + 1, static_cast<u32>(data_fmt),
                            static_cast<u32>(num_fmt), u32(tsharp.tiling_index),
                            u32(tsharp.dst_sel_x), u32(tsharp.dst_sel_y), u32(tsharp.dst_sel_z),
                            u32(tsharp.dst_sel_w), stage.pgm_hash);
            }
            image_bindings.emplace_back(VideoCore::ImageId{}, &image_desc_storage.emplace_back());
            image_binding_entries.push_back(nullptr);
            binding_proxy_ok.push_back(false);
            image_descriptor_array_sizes.push_back(1);
            continue;
        }

        const Shader::MipStorageFallbackMode mip_fallback_mode = image_desc.mip_fallback_mode;
        // Same as image_desc.NumBindings(stage), without fetching the T# again.
        const u32 num_bindings =
            mip_fallback_mode == Shader::MipStorageFallbackMode::DynamicIndex
                ? static_cast<u32>(tsharp.last_level - tsharp.base_level + 1)
                : 1u;
        const bool proxy_candidate = sample_proxies && num_bindings == 1 &&
                                     !image_desc.needs_native && !image_desc.is_written &&
                                     mip_fallback_mode == Shader::MipStorageFallbackMode::None;

        auto& desc_entry =
            prepared ? CachedImageDescEntry(tsharp, image_desc, prepared->image_hashes[image_index])
                     : CachedImageDescEntry(tsharp, image_desc);
        // The image it describes must be possible (PlausibleImage). Checked only when the entry
        // has no image found under the current registry generation, i.e. before FindImage could
        // create one: an entry that found its image passed already, and memory unmapped since
        // removes images (a new generation).
        if (desc_entry.found_generation != texture_cache.RegistryGeneration() &&
            !PlausibleImage(desc_entry.desc.info, memory, instance.GetMaxImageArrayLayers())) {
            static std::atomic<u32> implausible_logged{0};
            if (implausible_logged.fetch_add(1, std::memory_order_relaxed) < 16) {
                LOG_WARNING(Render_Vulkan,
                            "Rejecting an impossible image (bound as null) for shader {:#x}: "
                            "address={:#x}, {} bytes, {}x{}x{}, {} layers (first 16 logged)",
                            stage.pgm_hash, tsharp.Address(), desc_entry.desc.info.guest_size,
                            desc_entry.desc.info.size.width, desc_entry.desc.info.size.height,
                            desc_entry.desc.info.size.depth,
                            desc_entry.desc.info.resources.layers);
            }
            image_bindings.emplace_back(VideoCore::ImageId{}, &image_desc_storage.emplace_back());
            image_binding_entries.push_back(nullptr);
            binding_proxy_ok.push_back(false);
            image_descriptor_array_sizes.push_back(1);
            continue;
        }
        // ORBIS_SCENE_DEBUG: proxied scene targets this binding reads at the native size, and why.
        const auto debug_native = [&](const VideoCore::Image& image) {
            if (!scene_debug_frame || proxy_candidate || !image.scene_proxy) return;
            std::printf("Scene native read: %s %016llx %s %ux%u needs_native %d written %d "
                        "bindings %u mip_fallback %d\n",
                        stage.sw_stage == Shader::SwStage::Compute ? "cs" : "gfx",
                        (unsigned long long)stage.pgm_hash,
                        vk::to_string(image.info.pixel_format).c_str(), image.info.size.width,
                        image.info.size.height, int(image_desc.needs_native),
                        int(image_desc.is_written), num_bindings, int(mip_fallback_mode));
        };
        for (auto i = 0; i < num_bindings; i++) {
            // spartanport: a plain binding (no mip override) of the same T# resolves to the same image
            // while no image was registered or unregistered.
            if (mip_fallback_mode == Shader::MipStorageFallbackMode::None &&
                desc_entry.found_generation == texture_cache.RegistryGeneration() &&
                !OrbisToggle::Disabled(OrbisToggle::TextureBindingMemo)) {
                desc_entry.pinned = bind_epoch;
                auto& [image_id, _] =
                    image_bindings.emplace_back(desc_entry.found_id, &desc_entry.found_desc);
                image_binding_entries.push_back(&desc_entry);
                binding_proxy_ok.push_back(proxy_candidate);
                texture_cache.MarkFound(image_id);
                auto* image = &texture_cache.GetImage(image_id);
                if (auto depth_image_id = texture_cache.GetAssociatedDepth(*image)) {
                    image_id = depth_image_id;
                    image = &texture_cache.GetImage(image_id);
                }
                debug_native(*image);
                ProducerTrace::NoteBinding(stage.pgm_hash, stage.sw_stage == Shader::SwStage::Compute, image->info.guest_address, image->info.guest_size, image_desc.is_written);
                if (image_desc.is_written) { ResultLane::NoteOutput(stage.pgm_hash, image->info.guest_address, image->info.guest_size, true, image->info.IsTiled()); }
                if (WriteWatch::On()) {
                    WriteWatch::Note(image_desc.is_written ? "storage image" : "sampled (read)", stage.pgm_hash, image->info.guest_address,
                                     image->info.guest_size,
                                     vk::to_string(image->info.pixel_format).c_str(),
                                     image->info.size.width, image->info.size.height);
                }
                if (image->binding.is_bound) {
                    image->binding.force_general |= image_desc.is_written;
                }
                image->binding.is_bound = 1u;
                memwatch_gpu_access(image->info.guest_address, image->info.guest_size,
                                    image_desc.is_written);
                continue;
            }
            auto& desc = image_desc_storage.emplace_back(desc_entry.desc);
            desc.shader_hash = stage.pgm_hash;
            desc.binding_slot = image_index;
            desc.srt_fallback = stage.IsSrtFallback();
            std::memcpy(desc.raw_tsharp.data(), &tsharp, sizeof(desc.raw_tsharp));
            desc.srt_offset = (image_desc.sharp_fetch.offsets[0] != Shader::UNKNOWN_LOCATION)
                                  ? static_cast<u32>(image_desc.sharp_fetch.offsets[0])
                                  : 0u;
            auto& [image_id, _] = image_bindings.emplace_back(VideoCore::ImageId{}, &desc);
            image_binding_entries.push_back(nullptr);
            binding_proxy_ok.push_back(proxy_candidate);

            if (mip_fallback_mode == Shader::MipStorageFallbackMode::ConstantIndex) {
                ASSERT(num_bindings == 1);
                desc.view_info.range.base.level += image_desc.constant_mip_index;
                desc.view_info.range.extent.levels = 1;
            } else if (mip_fallback_mode == Shader::MipStorageFallbackMode::DynamicIndex) {
                desc.view_info.range.base.level += i;
                desc.view_info.range.extent.levels = 1;
            }

            const u64 generation = texture_cache.RegistryGeneration();
            image_id = texture_cache.FindImage(desc);
            if (mip_fallback_mode == Shader::MipStorageFallbackMode::None &&
                generation == texture_cache.RegistryGeneration() &&
                desc_entry.pinned != bind_epoch) {
                desc_entry.found_generation = generation;
                desc_entry.found_id = image_id;
                desc_entry.found_desc = desc;
                desc_entry.view_memo = {};
            }
            auto* image = &texture_cache.GetImage(image_id);
            if (auto depth_image_id = texture_cache.GetAssociatedDepth(*image)) {
                // If this image has an associated depth image, it's a stencil attachment.
                // Redirect the access to the actual depth-stencil buffer.
                image_id = depth_image_id;
                image = &texture_cache.GetImage(image_id);
            }
            debug_native(*image);
            ProducerTrace::NoteBinding(stage.pgm_hash, stage.sw_stage == Shader::SwStage::Compute, image->info.guest_address, image->info.guest_size, image_desc.is_written);
            if (image_desc.is_written) { ResultLane::NoteOutput(stage.pgm_hash, image->info.guest_address, image->info.guest_size, true, image->info.IsTiled()); }
            if (WriteWatch::On()) {
                WriteWatch::Note(image_desc.is_written ? "storage image" : "sampled (read)", stage.pgm_hash, image->info.guest_address,
                                 image->info.guest_size,
                                 vk::to_string(image->info.pixel_format).c_str(),
                                 image->info.size.width, image->info.size.height);
            }
            if (image->binding.is_bound) {
                // The image is already bound. In case if it is about to be used as storage we
                // need to force general layout on it.
                image->binding.force_general |= image_desc.is_written;
            }
            image->binding.is_bound = 1u;
            memwatch_gpu_access(image->info.guest_address, image->info.guest_size,
                                image_desc.is_written);
        }

        image_descriptor_array_sizes.push_back(num_bindings);
    }

    // Second pass to re-bind images that were updated after binding
    for (u32 binding_index = 0; binding_index < image_bindings.size(); ++binding_index) {
        auto& [image_id, desc_ptr] = image_bindings[binding_index];
        auto* memo_entry = image_binding_entries[binding_index];
        const auto& desc = *desc_ptr;
        bool is_storage = desc.type == VideoCore::TextureCache::BindingType::Storage;
        if (!image_id) {
            image_infos.emplace_back(VK_NULL_HANDLE, VK_NULL_HANDLE, vk::ImageLayout::eGeneral);
        } else {
            if (auto& old_image = texture_cache.GetImage(image_id);
                old_image.binding.needs_rebind) {
                old_image.binding = {};
                auto& rebind_desc = image_desc_storage.emplace_back(desc);
                desc_ptr = &rebind_desc;
                image_id = texture_cache.FindImage(rebind_desc);
                memo_entry = nullptr;
                set_ok = false;
            }

            bound_images.emplace_back(image_id);

            auto& image = texture_cache.GetImage(image_id);
            auto& image_view = texture_cache.FindTexture(
                image_id, desc, memo_entry ? &memo_entry->view_memo : nullptr, !on_helper);
            const auto binding = image.binding;
            if (tex_watch) {
                TexWatchLog(stage.pgm_hash, binding_index, desc, image_id, image,
                            binding_proxy_ok[binding_index], scene_targets->Reduced(),
                            memo_entry != nullptr);
            }
            if (stage.pgm_hash == 0x96aa3f2e) {
                static VAddr s_last_tonemap_addr = 0;
                static int s_tonemap_count = 0;
                if (desc.info.guest_address != s_last_tonemap_addr || (s_tonemap_count++ % 60) == 0) {
                    s_last_tonemap_addr = desc.info.guest_address;
                    std::printf("TonemapPS draw (call #%d): samples T#%u at addr=0x%llx (%ux%u fmt=0x%x tile=%d) img_id=%u flags=0x%x\n",
                                s_tonemap_count, binding_index,
                                (unsigned long long)desc.info.guest_address,
                                (unsigned)desc.info.size.width, (unsigned)desc.info.size.height,
                                static_cast<u32>(desc.info.pixel_format), (int)desc.info.tile_mode,
                                (unsigned)image_id.index, (unsigned)image.flags);
                    std::fflush(stdout);
                }
            }
            if (stage.pgm_hash == 0xc9f0455c) {
                static int s_c9f0_count = 0;
                if ((s_c9f0_count++ % 30) == 0) {
                    std::printf("PS c9f0455c draw: samples T#%u at addr=0x%llx (%ux%u fmt=0x%x tile=%d) img_id=%u flags=0x%x\n",
                                binding_index,
                                (unsigned long long)desc.info.guest_address,
                                (unsigned)desc.info.size.width, (unsigned)desc.info.size.height,
                                static_cast<u32>(desc.info.pixel_format), (int)desc.info.tile_mode,
                                (unsigned)image_id.index, (unsigned)image.flags);
                    std::fflush(stdout);
                }
            }

            // spartanport: a proxied scene image sampled with normalized coordinates reads the proxy:
            // no resample to the native size (the native image is not touched).
            if (binding_proxy_ok[binding_index] && !is_storage && !binding.force_general &&
                !binding.is_target &&
                !(upscaler->Enabled() && upscaler->RedirectsSampled(image_id))) {
                if (const auto proxy = scene_targets->SampleProxy(image, desc.view_info)) {
                    image.usage.texture = 1u;
                    image_infos.emplace_back(VK_NULL_HANDLE, proxy->view, proxy->layout);
                    if (set_ok && binding_index < resolved.size()) {
                        resolved[binding_index] = {image_id, proxy->view, image.backing,
                                                   desc.view_info.range, true};
                    }
                    ++proxy_samples;
                    continue;
                }
            }
            // The image is either bound as storage in a separate descriptor or bound as render
            // target in feedback loop. Depth images are excluded because they can't be bound as
            // storage and feedback loop doesn't make sense for them
            if ((binding.force_general || binding.is_target) && !image.info.props.is_depth) {
                if (instance.IsAttachmentFeedbackLoopLayoutSupported() && image.binding.is_target) {
                    barrier |= runtime.Transit(
                        &image, vk::ImageLayout::eAttachmentFeedbackLoopOptimalEXT,
                        vk::PipelineStageFlagBits2::eAllGraphics, vk::AccessFlagBits2::eShaderRead);
                } else {
                    barrier |= runtime.Transit(
                        &image, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eAllCommands,
                        vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
                }
            } else {
                if (is_storage) {
                    barrier |= runtime.Transit(
                        &image, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eAllCommands,
                        vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
                        desc.view_info.range);
                } else {
                    const auto new_layout = image.info.props.is_depth
                                                ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
                                                : vk::ImageLayout::eShaderReadOnlyOptimal;
                    constexpr auto write_flags = vk::AccessFlagBits2::eTransferWrite |
                                                 vk::AccessFlagBits2::eShaderWrite |
                                                 vk::AccessFlagBits2::eMemoryWrite |
                                                 vk::AccessFlagBits2::eColorAttachmentWrite |
                                                 vk::AccessFlagBits2::eDepthStencilAttachmentWrite;
                    const auto& state = image.backing->state;
                    if (SkipReadTransitions() && state.layout == new_layout &&
                        !(state.access_mask & write_flags) &&
                        image.backing->subresource_states.empty()) {
                        // Already in optimal read layout with no write hazards.
                    } else {
                        const auto subres = image.backing->subresource_states.empty()
                                                ? std::nullopt
                                                : std::optional<VideoCore::SubresourceRange>{desc.view_info.range};
                        barrier |= runtime.Transit(
                            &image, new_layout, vk::PipelineStageFlagBits2::eAllCommands,
                            vk::AccessFlagBits2::eShaderRead, subres);
                    }
                }
            }
            image.usage.storage |= is_storage;
            image.usage.texture |= !is_storage;
            if (FrameCapture::Active()) {
                FrameCapture::Sampled(image.info, is_storage);
            }

            vk::ImageView view = *image_view.image_view;
            vk::ImageLayout layout = image.backing->state.layout;
            if (upscaler->Enabled()) {
                // spartanport: the display pass reads the upscaled frame (scaled presets).
                upscaler->RedirectSampled(image_id, image_view.info, view, layout);
            }
            image_infos.emplace_back(VK_NULL_HANDLE, view, layout);
            if (set_ok && binding_index < resolved.size()) {
                resolved[binding_index] = {image_id, *image_view.image_view, image.backing,
                                           desc.view_info.range};
                set_ok = !is_storage && !binding.force_general && !binding.is_target;
            }
        }
    }
    if (set_ok && image_bindings.size() == stage.images.size()) {
        // Remember the set: the same T#s resolve the same way while no image is (un)registered.
        set_slot->generation = texture_cache.RegistryGeneration();
        set_slot->scene_generation = scene_targets->Generation();
        set_slot->count = static_cast<u32>(stage.images.size());
        std::copy_n(resolved.begin(), set_slot->count, set_slot->entries.begin());
    } else if (set_slot) {
        set_slot->key = 0;
    }

    u32 image_info_idx = first_image_idx;
    u32 image_binding_idx = 0;
    for (u32 array_size : image_descriptor_array_sizes) {
        const auto& desc = *image_bindings[image_binding_idx].second;
        const bool is_storage = desc.type == VideoCore::TextureCache::BindingType::Storage;
        auto& set_write = set_writes[write_index++];
        set_write.dstSet = VK_NULL_HANDLE;
        set_write.dstBinding = binding.unified;
        set_write.dstArrayElement = 0;
        set_write.descriptorCount = array_size;
        set_write.descriptorType =
            is_storage ? vk::DescriptorType::eStorageImage : vk::DescriptorType::eSampledImage;
        set_write.pImageInfo = &image_infos[image_info_idx];

        image_info_idx += array_size;
        image_binding_idx += array_size;
        binding.unified += array_size;
    }

    BindSamplers(stage, prepared, binding, write_index);
}

void Rasterizer::BindSamplers(const Shader::Info& stage, const PreparedStage* prepared,
                              Shader::Backend::Bindings& binding, u32& write_index) {
    for (u32 sampler_index = 0; sampler_index < stage.samplers.size(); ++sampler_index) {
        const auto& sampler = stage.samplers[sampler_index];
        auto ssharp =
            prepared ? prepared->sampler_sharps[sampler_index] : sampler.GetSharp(stage);
        const auto vk_sampler = texture_cache.GetSampler(
            ssharp, Regs().ta_bc_base, sampler.is_depth, sampler.is_depth ? 0.0f : sampler_lod_bias);
        image_infos.emplace_back(vk_sampler, VK_NULL_HANDLE, vk::ImageLayout::eGeneral);
        auto& set_write = set_writes[write_index++];
        set_write.dstSet = VK_NULL_HANDLE;
        set_write.dstBinding = binding.unified++;
        set_write.dstArrayElement = 0;
        set_write.descriptorCount = 1;
        set_write.descriptorType = vk::DescriptorType::eSampler;
        set_write.pImageInfo = &image_infos.back();
    }
}

Rasterizer::BeginSignature Rasterizer::MakeBeginSignature(const GraphicsPipeline* pipeline) const {
    const auto& key = pipeline->GetGraphicsKey();
    const auto& regs = Regs();
    BeginSignature sig;
    const u32 num_color = std::bit_width(key.mrt_mask);
    for (u32 cb = 0; cb < num_color && cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
        sig.ids[cb] = cb_descs[cb].first;
        if (cb_descs[cb].first) {
            sig.views[cb] = cb_descs[cb].second.view_info;
        }
        sig.color_samples[cb] = key.color_samples[cb];
    }
    sig.ids[AmdGpu::NUM_COLOR_BUFFERS] = db_desc.first;
    if (db_desc.first) {
        sig.views[AmdGpu::NUM_COLOR_BUFFERS] = db_desc.second.view_info;
    }
    sig.mrt_mask = key.mrt_mask;
    sig.num_samples = key.num_samples;
    sig.motion = key.motion_vectors;
    sig.scene_started = scene_started;
    sig.raster_scaling = upscaler->RasterScaling();
    sig.upscaler_state = upscaler->RedirectState();
    sig.generation = texture_cache.RegistryGeneration();
    std::memcpy(&sig.depth_control, &regs.depth_control, sizeof(u32));
    sig.depth_valid = regs.depth_buffer.DepthValid();
    sig.stencil_valid = regs.depth_buffer.StencilValid();
    return sig;
}

// orbisport (2026-11-11): the render-state memo's check for ~98% of draws. Building a full
// BeginSignature (9 image ids and views) and comparing it member by member was ~4.5% of the draw
// recording thread in inFamous (operator== 23%, SubresourceExtent 12%, MakeBeginSignature 10% of
// BeginRendering). Same fields, same result; views are compared as bytes up to and including
// is_storage (no floats or pointers; the trailing padding is left out).
bool Rasterizer::BeginSignatureMatches(const GraphicsPipeline* pipeline,
                                       const BeginSignature& sig) const {
    const auto& key = pipeline->GetGraphicsKey();
    if (sig.mrt_mask != key.mrt_mask || sig.num_samples != key.num_samples ||
        sig.motion != key.motion_vectors || sig.scene_started != scene_started ||
        sig.generation != texture_cache.RegistryGeneration()) {
        return false;
    }
    constexpr size_t ViewBytes =
        offsetof(VideoCore::ImageViewInfo, is_storage) + sizeof(VideoCore::ImageViewInfo::is_storage);
    const u32 num_color = std::bit_width(key.mrt_mask);
    for (u32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
        const bool used = cb < num_color;
        const VideoCore::ImageId id = used ? cb_descs[cb].first : VideoCore::ImageId{};
        const u8 samples = used ? static_cast<u8>(key.color_samples[cb]) : u8{0};
        if (sig.ids[cb] != id || sig.color_samples[cb] != samples) {
            return false;
        }
        if (id && std::memcmp(&sig.views[cb], &cb_descs[cb].second.view_info, ViewBytes) != 0) {
            return false;
        }
    }
    if (sig.ids[AmdGpu::NUM_COLOR_BUFFERS] != db_desc.first) {
        return false;
    }
    if (db_desc.first && std::memcmp(&sig.views[AmdGpu::NUM_COLOR_BUFFERS],
                                     &db_desc.second.view_info, ViewBytes) != 0) {
        return false;
    }
    const auto& regs = Regs();
    u32 depth_control;
    std::memcpy(&depth_control, &regs.depth_control, sizeof(u32));
    return sig.depth_control == depth_control &&
           sig.depth_valid == regs.depth_buffer.DepthValid() &&
           sig.stencil_valid == regs.depth_buffer.StencilValid() &&
           sig.raster_scaling == upscaler->RasterScaling() &&
           sig.upscaler_state == upscaler->RedirectState();
}

bool Rasterizer::BindTexturesFromSet(const Shader::Info& stage, const PreparedStage* prepared,
                                     u32 first_image_idx, bool& barrier, TextureSet*& slot) {
    const u32 count = static_cast<u32>(stage.images.size());
    if (!prepared || count == 0 || count > TextureSet::MaxImages ||
        OrbisToggle::Disabled(OrbisToggle::TextureSetMemo) || FrameCapture::Active()) {
        return false;
    }
    for (const auto& image : stage.images) {
        if (image.is_written || image.mip_fallback_mode != Shader::MipStorageFallbackMode::None) {
            return false;
        }
    }
    u64 key = XXH3_64bits_withSeed(prepared->image_hashes, count * sizeof(u64),
                                   reinterpret_cast<u64>(&stage));
    key |= 1; // 0 marks an empty slot
    auto& set = texture_sets[key % texture_sets.size()];
    slot = &set;
    const u64 generation = texture_cache.RegistryGeneration();
    const bool match = set.key == key && set.stage == &stage && set.count == count &&
                       set.generation == generation &&
                       set.scene_generation == scene_targets->Generation() &&
                       std::equal(set.hashes.begin(), set.hashes.begin() + count,
                                  prepared->image_hashes);
    if (!match) {
        ++texture_set_why[set.key != key ? 0 : set.generation != generation ? 1 : 3];
        ++texture_set_misses;
        set.key = key;
        set.stage = &stage;
        set.count = 0;
        set.generation = ~0ull;
        std::copy_n(prepared->image_hashes, count, set.hashes.begin());
        return false;
    }
    // Every image still has the backing its view belongs to and needs no refresh.
    for (u32 i = 0; i < count; ++i) {
        const auto& entry = set.entries[i];
        if (!entry.id) {
            continue;
        }
        const auto& image = texture_cache.GetImage(entry.id);
        // Proxy entries need a current proxy; native entries of a proxied image go through
        // BindTextures, which may sample the proxy instead.
        const bool proxies_on = !OrbisToggle::Disabled(OrbisToggle::SampleSceneProxies);
        if (image.backing != entry.backing || image.binding.needs_rebind ||
            image.binding.is_target || !texture_cache.IsUpToDate(entry.id) ||
            (entry.proxy ? !proxies_on ||
                               !scene_targets->ProxyCurrent(image, entry.range.base.level,
                                                            entry.range.extent.levels)
                         : image.scene_proxy && proxies_on) ||
            (upscaler->Enabled() && upscaler->RedirectsSampled(entry.id))) {
            ++texture_set_why[2];
            ++texture_set_misses;
            set.generation = ~0ull;
            return false;
        }
    }
    ++texture_set_hits;
    slot = nullptr;
    for (u32 i = 0; i < count; ++i) {
        const auto& entry = set.entries[i];
        if (!entry.id) {
            image_infos.emplace_back(VK_NULL_HANDLE, VK_NULL_HANDLE, vk::ImageLayout::eGeneral);
            continue;
        }
        texture_cache.MarkFound(entry.id);
        auto& image = texture_cache.GetImage(entry.id);
        image.binding.is_bound = 1u;
        bound_images.emplace_back(entry.id);
        image.usage.texture = 1u;
        if (entry.proxy) {
            image_infos.emplace_back(VK_NULL_HANDLE, entry.view,
                                     scene_targets->PrepareSample(image, entry.range.base.level));
            ++proxy_samples;
            continue;
        }
        const auto new_layout = image.info.props.is_depth
                                    ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
                                    : vk::ImageLayout::eShaderReadOnlyOptimal;
        constexpr auto write_flags = vk::AccessFlagBits2::eTransferWrite |
                                     vk::AccessFlagBits2::eShaderWrite |
                                     vk::AccessFlagBits2::eMemoryWrite |
                                     vk::AccessFlagBits2::eColorAttachmentWrite |
                                     vk::AccessFlagBits2::eDepthStencilAttachmentWrite;
        const auto& state = image.backing->state;
        if (SkipReadTransitions() && state.layout == new_layout && !(state.access_mask & write_flags) &&
            image.backing->subresource_states.empty()) {
            image_infos.emplace_back(VK_NULL_HANDLE, entry.view, new_layout);
            continue;
        }
        const auto subres = image.backing->subresource_states.empty()
                                ? std::nullopt
                                : std::optional<VideoCore::SubresourceRange>{entry.range};
        barrier |= runtime.Transit(&image, new_layout, vk::PipelineStageFlagBits2::eAllCommands,
                                   vk::AccessFlagBits2::eShaderRead, subres);
        image_infos.emplace_back(VK_NULL_HANDLE, entry.view, image.backing->state.layout);
    }
    (void)first_image_idx;
    return true;
}

RenderState Rasterizer::BeginRendering(const GraphicsPipeline* pipeline) {
    // spartanport: RenderStateMemo (see BeginMemo).
    const bool memo_on = !OrbisToggle::Disabled(OrbisToggle::RenderStateMemo) && !FrameCapture::Active();
    if (OrbisStats::enabled && ((begin_memo_hits + begin_memo_misses) & 0x3FFFF) == 0x3FFFF) {
        std::printf("Render state memo: %llu hits, %llu misses; texture sets: %llu hits, %llu "
                    "misses\n",
                    static_cast<unsigned long long>(begin_memo_hits),
                    static_cast<unsigned long long>(begin_memo_misses),
                    static_cast<unsigned long long>(texture_set_hits),
                    static_cast<unsigned long long>(texture_set_misses));
        std::printf("  texture set misses: other key %llu, generation %llu, image check %llu, "
                    "other %llu\n",
                    (unsigned long long)texture_set_why[0], (unsigned long long)texture_set_why[1],
                    (unsigned long long)texture_set_why[2], (unsigned long long)texture_set_why[3]);
        std::printf("  scene proxies sampled directly: %llu bindings\n",
                    static_cast<unsigned long long>(proxy_samples));
        proxy_samples = 0;
        texture_set_why = {};
        begin_memo_hits = begin_memo_misses = texture_set_hits = texture_set_misses = 0;
    }
    if (memo_on) {
        const auto& regs = Regs();
        // orbisport (2026-11-11): compared in place (BeginSignatureMatches), not built and then
        // compared; ORBIS_BEGIN_MATCH_INPLACE=0 builds it as before (A/B).
        // ORBIS_BEGIN_MATCH_INPLACE=2: both, every draw, disagreements counted and printed.
        static const u32 in_place = [] {
            const char* env = std::getenv("ORBIS_BEGIN_MATCH_INPLACE");
            return env && env[0] ? static_cast<u32>(env[0] - '0') : 1u;
        }();
        bool usable = begin_memo.valid && scheduler.IsRenderingWith(begin_memo.state) &&
                      !regs.depth_render_control.depth_clear_enable &&
                      !regs.depth_render_control.stencil_clear_enable;
        if (usable) {
            if (in_place == 2) {
                static u64 checked = 0, disagreed = 0;
                const bool fast = BeginSignatureMatches(pipeline, begin_memo.signature);
                const bool full = MakeBeginSignature(pipeline) == begin_memo.signature;
                ++checked;
                if (fast != full && ++disagreed <= 10) {
                    std::printf("Begin signature check DISAGREES: in place %d, built %d\n", fast,
                                full);
                }
                if ((checked & 0xFFFFF) == 0) {
                    std::printf("Begin signature verify: %llu checked, %llu disagreements\n",
                                static_cast<unsigned long long>(checked),
                                static_cast<unsigned long long>(disagreed));
                    std::fflush(stdout);
                }
                usable = full;
            } else {
                usable = in_place ? BeginSignatureMatches(pipeline, begin_memo.signature)
                                  : MakeBeginSignature(pipeline) == begin_memo.signature;
            }
        }
        // Equal on a hit, so the stored ids are this draw's ids.
        for (const auto id : begin_memo.signature.ids) {
            if (usable && id) {
                const auto& image = texture_cache.GetImage(id);
                usable = !image.binding.is_bound && !image.binding.needs_rebind;
            }
        }
        if (usable) {
            ++begin_memo_hits;
            attachment_feedback_loop = false;
            push_data.scene_size = begin_memo.scene_size;
            target_scale = begin_memo.target_scale;
            return begin_memo.state;
        }
        ++begin_memo_misses;
    }
    begin_memo.valid = false;
    RenderState state = BeginRenderingFull(pipeline);
    if (memo_on && !attachment_feedback_loop) {
        // (is_clear of the depth attachment shares its bytes with has_depth.)
        bool clears = state.depth_stencil_attachment.depth_clear ||
                      state.depth_stencil_attachment.stencil_clear;
        for (u32 i = 0; i < state.num_color_attachments; ++i) {
            clears |= state.color_attachments[i].is_clear != 0;
        }
        if (!clears) {
            // Recomputed after the full path: it may have started the scene (scene_started).
            begin_memo = {true, MakeBeginSignature(pipeline), state, push_data.scene_size,
                          target_scale};
        }
    }
    return state;
}

RenderState Rasterizer::BeginRenderingFull(const GraphicsPipeline* pipeline) {
    last_bound_pipeline = vk::Pipeline{};
    vp_scsr_valid = false;
    attachment_feedback_loop = false;
    // spartanport: frame analyzer census of this pass (sample counts and path, stencil, clears).
    const bool census_on = FrameCapture::Active();
    PassCensus::State census;
    using VulkanUpscalerTarget = TemporalUpscaler::Target;
    VulkanUpscalerTarget redirect{};
    bool color_redirected = false, depth_redirected = false;
    std::pair<u32, u32> guest_extent{1, 1};
    std::pair<vk::ImageView, vk::ImageLayout> original_color{};
    const auto& regs = Regs();
    const auto& key = pipeline->GetGraphicsKey();
    if (std::popcount(key.mrt_mask & 0x7f) >= 5 && db_desc.first &&
        scene_targets->EligibleScene(texture_cache.GetImage(db_desc.first))) scene_started = true;
    // A proxy attachment cannot represent MSAA or a feedback loop that reads the
    // same image through the guest's native descriptor during this draw.
    bool reduced = scene_started && upscaler->RasterScaling() && key.num_samples == 1;
    // ORBIS_SCENE_DEBUG=<file>: once the file exists, why the passes of one frame keep the
    // native size (see NoteFrameStart).
    const bool debug_pass = scene_debug_frame && scene_started;
    std::string why;
    if (debug_pass) {
        why = fmt::format("pass vs {:08x} ps {:08x} mrt {:#x} samples {} raster_scaling {}:",
                          pipeline->GetStage(Shader::SwStage::Vertex).pgm_hash,
                          key.mrt_mask ? pipeline->GetStage(Shader::SwStage::Fragment).pgm_hash
                                       : 0,
                          key.mrt_mask, u32(key.num_samples), upscaler->RasterScaling());
    }
    // Only this pass's attachments: slots past the mask's width keep earlier passes' targets,
    // often the G-buffer images the lighting passes sample (bound), which kept those native.
    const u32 num_attachments = OrbisToggle::Disabled(OrbisToggle::SceneAttachmentsOnly)
                                    ? u32(cb_descs.size())
                                    : u32(std::bit_width(key.mrt_mask));
    // All attachments of a reduced pass share one proxy size (scene or half resolution).
    std::optional<SceneResolution::Size> pass_size;
    const auto same_size = [&](const VideoCore::Image& image, u32 level) {
        const auto proxy = scene_targets->ProxySize(image, level);
        if (!pass_size) pass_size = proxy;
        return *pass_size == proxy;
    };
    for (u32 cb = 0; cb < num_attachments; ++cb) {
        const auto& [id, desc] = cb_descs[cb];
        if (id) {
            const auto& image = texture_cache.GetImage(id);
            // Mip levels of eligible chains have their own proxies (SceneTargets::Get).
            if (!scene_targets->Eligible(image) || image.binding.is_bound ||
                image.binding.needs_rebind || desc.view_info.range.base.layer ||
                !same_size(image, desc.view_info.range.base.level)) reduced = false;
            if (debug_pass) {
                why += fmt::format(" [{} {}x{} eligible {} bound {} rebind {} level {} layer {}]",
                                   vk::to_string(image.info.pixel_format), image.info.size.width,
                                   image.info.size.height, scene_targets->Eligible(image),
                                   u32(image.binding.is_bound), u32(image.binding.needs_rebind),
                                   desc.view_info.range.base.level,
                                   desc.view_info.range.base.layer);
            }
        }
    }
    if (db_desc.first && (!scene_targets->Eligible(texture_cache.GetImage(db_desc.first)) ||
                          !same_size(texture_cache.GetImage(db_desc.first), 0))) {
        reduced = false;
    }
    if (debug_pass) {
        if (db_desc.first) {
            const auto& depth = texture_cache.GetImage(db_desc.first);
            why += fmt::format(" depth [{} {}x{} eligible {}]",
                               vk::to_string(depth.info.pixel_format), depth.info.size.width,
                               depth.info.size.height, scene_targets->Eligible(depth));
        }
        std::printf("Scene pass: reduced %d %s\n", reduced, why.c_str());
    }
    push_data.scene_size = reduced ? SceneResolution::Pack(scene_targets->Size()) : 0;
    if (OrbisStats::enabled) {
        OrbisStats::reduced_draws.fetch_add(reduced, std::memory_order_relaxed);
        OrbisStats::scene_draws.fetch_add(scene_started, std::memory_order_relaxed);
    }
    RenderState state;
    state.width = instance.GetMaxFramebufferWidth();
    state.height = instance.GetMaxFramebufferHeight();
    state.num_layers = std::numeric_limits<u16>::max();
    state.num_color_attachments = std::bit_width(key.mrt_mask);
    for (auto cb = 0u; cb < state.num_color_attachments; ++cb) {
        auto& [image_id, desc] = cb_descs[cb];
        if (!image_id) {
            state.color_attachments[cb] = {};
            continue;
        }
        auto* image = &texture_cache.GetImage(image_id);
        if (image->binding.needs_rebind) {
            last_targets[cb].generation = ~0ULL; // FindImage may rewrite the description
            image_id = bound_images.emplace_back(texture_cache.FindImage(desc));
            image = &texture_cache.GetImage(image_id);
        }
        texture_cache.UpdateImage(image_id);
        runtime.SetBackingSamples(image, key.color_samples[cb]);
        const auto& image_view = texture_cache.FindRenderTarget(image_id, desc);
        const auto slice = image_view.info.range.base.layer;
        const auto mip = image_view.info.range.base.level;
        if (ProducerTrace::On() || ReadbackCensus::On()) {
            const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
            ProducerTrace::NoteGpuWrite(ps ? ps->pgm_hash : 0, 'D', image->info.guest_address,
                                        image->info.guest_size);
        }
        if (WriteWatch::On()) {
            const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
            WriteWatch::Note("colour target", ps ? ps->pgm_hash : 0, image->info.guest_address,
                             image->info.guest_size,
                             vk::to_string(image->info.pixel_format).c_str(),
                             image->info.size.width, image->info.size.height);
        }

        const auto& col_buf = regs.color_buffers[cb];
        const bool is_clear = texture_cache.IsMetaCleared(col_buf.CmaskAddress(), slice);
        texture_cache.TouchMeta(col_buf.CmaskAddress(), slice, false);
        if (FrameCapture::IsDisplayBuffer(col_buf.Address())) {
            static int s_logged_disp = 0;
            if (s_logged_disp++ < 20) {
                std::printf("BeginRenderingFull DISPLAY TARGET: addr=0x%llx is_clear=%d cmask=0x%llx img_id=%u flags=0x%x w=%u h=%u\n",
                            (unsigned long long)col_buf.Address(), (int)is_clear,
                            (unsigned long long)col_buf.CmaskAddress(),
                            (unsigned)image_id.index, (unsigned)image->flags,
                            image->info.size.width, image->info.size.height);
                std::fflush(stdout);
            }
        }
        if (col_buf.Address() == 0x1504210000ULL) {
            static int s_logged_1504 = 0;
            if (s_logged_1504++ < 30) {
                std::printf("BeginRenderingFull RT0=0x1504210000: img_id=%u flags=0x%x w=%u h=%u is_clear=%d cmask=0x%llx\n",
                            (unsigned)image_id.index, (unsigned)image->flags,
                            image->info.size.width, image->info.size.height,
                            (int)is_clear, (unsigned long long)col_buf.CmaskAddress());
                std::fflush(stdout);
            }
        }

        if (reduced) {
            // The native image is resolved lazily when a shader/copy actually reads it.
        } else if (image->binding.is_bound) {
            ASSERT_MSG(!image->binding.force_general,
                       "Having image both as storage and render target is unsupported");
            runtime.FlushBarriers();
            needs_barrier |=
                runtime.Transit(image,
                                instance.IsAttachmentFeedbackLoopLayoutSupported()
                                    ? vk::ImageLayout::eAttachmentFeedbackLoopOptimalEXT
                                    : vk::ImageLayout::eGeneral,
                                vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                vk::AccessFlagBits2::eColorAttachmentWrite |
                                    vk::AccessFlagBits2::eColorAttachmentRead);
            attachment_feedback_loop = true;
        } else {
            needs_barrier |= runtime.Transit(image, vk::ImageLayout::eColorAttachmentOptimal,
                                             vk::PipelineStageFlagBits2::eColorAttachmentOutput,
                                             vk::AccessFlagBits2::eColorAttachmentWrite |
                                                 vk::AccessFlagBits2::eColorAttachmentRead,
                                             desc.view_info.range);
        }

        state.width = std::min<u32>(state.width, std::max(image->info.size.width >> mip, 1u));
        state.height = std::min<u32>(state.height, std::max(image->info.size.height >> mip, 1u));
        state.num_layers = std::min<u32>(state.num_layers, image_view.info.range.extent.layers);

        const auto clear_value =
            is_clear ? LiverpoolToVK::ColorBufferClearValue(col_buf) : vk::ClearValue{};
        auto& attachment = state.color_attachments[cb];
        attachment.image_view = *image_view.image_view;
        attachment.image_layout = image->backing->state.layout;
        attachment.clear_value = clear_value.color.uint32;
        attachment.is_clear = is_clear;

        if (reduced) {
            const auto target = scene_targets->Attachment(image_id, desc.view_info);
            attachment.image_view = target.view;
            attachment.image_layout = target.layout;
        }
        image->usage.render_target = 1u;
        memmap_note_gpu_rt(image->info.guest_address, image->info.guest_size);
        memwatch_gpu_access(image->info.guest_address, image->info.guest_size, 1);
        if (cb == 0 && upscaler->Enabled()) {
            color_redirected = upscaler->RedirectColor(image_id, desc.view_info, redirect);
            if (color_redirected) {
                guest_extent = {image->info.size.width, image->info.size.height};
                original_color = {attachment.image_view, attachment.image_layout};
                attachment.image_view = redirect.view;
                attachment.image_layout = redirect.layout;
            }
        }
    }
    for (u32 cb = state.num_color_attachments; cb < state.color_attachments.size(); ++cb) {
        state.color_attachments[cb] = {};
    }

    if (auto image_id = db_desc.first; image_id) {
        auto& desc = db_desc.second;
        const auto htile_address = regs.depth_htile_data_base.GetAddress();
        const auto& image_view = texture_cache.FindDepthTarget(image_id, desc);
        auto& image = texture_cache.GetImage(image_id);
        if (ProducerTrace::On() || ReadbackCensus::On()) {
            const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
            ProducerTrace::NoteGpuWrite(ps ? ps->pgm_hash : 0, 'D', image.info.guest_address,
                                        image.info.guest_size);
        }
        if (WriteWatch::On()) {
            const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
            const u64 ps_hash = ps ? ps->pgm_hash : 0;
            WriteWatch::Note("depth target", ps_hash, image.info.guest_address,
                             image.info.guest_size, vk::to_string(image.info.pixel_format).c_str(),
                             image.info.size.width, image.info.size.height);
            // The stencil plane has its own guest address (one byte per pixel).
            if (regs.depth_buffer.StencilValid() && regs.depth_control.stencil_enable) {
                const u64 stencil = regs.depth_buffer.StencilWriteAddress()
                                        ? regs.depth_buffer.StencilWriteAddress()
                                        : regs.depth_buffer.StencilAddress();
                WriteWatch::Note("stencil plane", ps_hash, stencil,
                                 u64{image.info.size.width} * image.info.size.height, "S8",
                                 image.info.size.width, image.info.size.height);
            }
        }

        const auto slice = image_view.info.range.base.layer;
        const bool is_depth_clear =
            (regs.depth_render_control.depth_clear_enable && regs.depth_control.depth_enable &&
             regs.depth_control.depth_write_enable) ||
            texture_cache.IsMetaCleared(htile_address, slice);
        const bool is_stencil_clear = regs.depth_render_control.stencil_clear_enable;
        texture_cache.TouchMeta(htile_address, slice, false);
        ASSERT(desc.view_info.range.extent.levels == 1 && !image.binding.needs_rebind);

        const bool has_stencil = image.info.props.has_stencil;
        // Stencil writes can be enabled while depth writes are off.
        const bool stencil_write =
            has_stencil && regs.depth_control.stencil_enable && !desc.view_info.is_storage;
        const auto new_layout = desc.view_info.is_storage
                                    ? has_stencil ? vk::ImageLayout::eDepthStencilAttachmentOptimal
                                                  : vk::ImageLayout::eDepthAttachmentOptimal
                                : stencil_write
                                    ? vk::ImageLayout::eDepthReadOnlyStencilAttachmentOptimal
                                : has_stencil ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
                                              : vk::ImageLayout::eDepthReadOnlyOptimal;
        if (census_on) {
            census.depth_samples = u8(regs.depth_buffer.NumSamples());
            census.stencil_test = regs.depth_control.stencil_enable;
            census.stencil_write = stencil_write;
            census.stencil_clear = is_stencil_clear;
            census.depth_clear = !is_depth_clear ? PassCensus::DepthClear::None
                                 : texture_cache.IsMetaCleared(htile_address, slice)
                                     ? PassCensus::DepthClear::Htile
                                     : PassCensus::DepthClear::Register;
            census.depth_layout = vk::to_string(new_layout);
            census.depth_size = {image.info.size.width, image.info.size.height};
        }
        if (!reduced) needs_barrier |= runtime.Transit(&image, new_layout,
                                         vk::PipelineStageFlagBits2::eEarlyFragmentTests |
                                             vk::PipelineStageFlagBits2::eLateFragmentTests,
                                         vk::AccessFlagBits2::eDepthStencilAttachmentWrite |
                                             vk::AccessFlagBits2::eDepthStencilAttachmentRead,
                                         desc.view_info.range);

        state.width = std::min<u32>(state.width, image.info.size.width);
        state.height = std::min<u32>(state.height, image.info.size.height);
        state.num_layers = std::min<u32>(state.num_layers, image_view.info.range.extent.layers);

        auto& attachment = state.depth_stencil_attachment;
        attachment.image_view = *image_view.image_view;
        attachment.image_layout = image.backing->state.layout;
        attachment.clear_value = {};
        attachment.is_clear = 0;

        if (regs.depth_buffer.DepthValid()) {
            attachment.clear_value[0] = is_depth_clear ? std::bit_cast<u32>(regs.depth_clear) : 0u;
            // orbisport (2026-11-16, experiment): ORBIS_DEPTH_CLEAR_OVERRIDE=<guest addr hex>,<float>:
            // the depth clear value of that image (GoT: the card cullers' 1024^2 D32 input).
            static const std::pair<u64, float> dco = [] {
                const char* e = std::getenv("ORBIS_DEPTH_CLEAR_OVERRIDE");
                if (!e || !*e) {
                    return std::pair<u64, float>{0, 0.f};
                }
                char* end = nullptr;
                const u64 a = std::strtoull(e, &end, 16);
                const float v = (end && *end == ',') ? std::strtof(end + 1, nullptr) : 1.f;
                return std::pair<u64, float>{a, v};
            }();
            if (dco.first && image.info.guest_address == dco.first && is_depth_clear) {
                attachment.clear_value[0] = std::bit_cast<u32>(dco.second);
            }
            attachment.has_depth = true;
            attachment.depth_clear = is_depth_clear;
        }
        if (regs.depth_buffer.StencilValid()) {
            attachment.clear_value[1] = is_stencil_clear ? regs.stencil_clear : 0u;
            attachment.has_stencil = true;
            attachment.stencil_clear = is_stencil_clear;
        }

        if (reduced) {
            const auto target = scene_targets->Attachment(image_id, desc.view_info);
            attachment.image_view = target.view;
            attachment.image_layout = target.layout;
        }
        image.usage.depth_target = true;
        memmap_note_gpu_rt(image.info.guest_address, image.info.guest_size);
        memwatch_gpu_access(image.info.guest_address, image.info.guest_size, 1);
        if (upscaler->Enabled()) {
            VulkanUpscalerTarget depth_redirect;
            depth_redirected = upscaler->RedirectDepth(image_id, depth_redirect);
            if (depth_redirected) {
                guest_extent = {image.info.size.width, image.info.size.height};
                attachment.image_view = depth_redirect.view;
                attachment.image_layout = depth_redirect.layout;
                redirect = depth_redirect;
            }
        }
    } else {
        state.depth_stencil_attachment = {};
    }

    // spartanport: a pass drawn into the upscaler's output-size images (UI, display pass): every
    // attachment must be redirected, viewports and scissors are scaled.
    target_scale = {1.0f, 1.0f};
    if (color_redirected || depth_redirected) {
        u32 color_targets = 0;
        for (u32 cb = 0; cb < state.num_color_attachments; ++cb) {
            color_targets += state.color_attachments[cb].image_view ? 1 : 0;
        }
        const bool has_depth = bool(db_desc.first);
        if ((color_targets > 0 && !color_redirected) || (has_depth && !depth_redirected) ||
            color_targets > 1) {
            static u32 warned = 0;
            if (warned < 8) {
                ++warned;
                const auto describe = [&](VideoCore::ImageId id) {
                    if (!id) {
                        return std::string{"-"};
                    }
                    const auto& info = texture_cache.GetImage(id).info;
                    return fmt::format("{:#x} {}x{} {}", info.guest_address, info.size.width,
                                       info.size.height, vk::to_string(info.pixel_format));
                };
                std::printf("Upscaler: pass not redirected (color %s: %s, depth %s: %s, %u "
                            "targets)\n",
                            color_redirected ? "yes" : "no", describe(cb_descs[0].first).c_str(),
                            depth_redirected ? "yes" : "no", describe(db_desc.first).c_str(),
                            state.num_color_attachments);
            }
            if (color_redirected) {
                state.color_attachments[0].image_view = original_color.first;
                state.color_attachments[0].image_layout = original_color.second;
            }
            if (depth_redirected) {
                auto& depth_image = texture_cache.GetImage(db_desc.first);
                state.depth_stencil_attachment.image_view =
                    *texture_cache.FindDepthTarget(db_desc.first, db_desc.second).image_view;
                state.depth_stencil_attachment.image_layout = depth_image.backing->state.layout;
            }
        } else {
            state.width = redirect.width;
            state.height = redirect.height;
            // The UI movie viewport is now 1920x1080 even when the scene is 960x540.
            // A native viewport (or native window-space UI vertices) must not be doubled
            // again. The final display copy still uses the guest render-size coordinates.
            const auto& viewport = regs.viewports[0];
            const bool native_coordinates = redirect.native_ui &&
                (UiComposition::NativeViewport(viewport.xscale * 2, viewport.yscale * 2) ||
                 (regs.IsClipDisabled() && !regs.viewport_control.xscale_enable &&
                  !regs.viewport_control.yscale_enable));
            target_scale = UiComposition::Scale(guest_extent.first, guest_extent.second,
                                                redirect.width, redirect.height,
                                                native_coordinates);
        }
    }

    if (state.num_layers == std::numeric_limits<u16>::max()) {
        state.num_layers = 1;
    }

    if (reduced) {
        // Half-resolution passes keep the scene's factor (proxy / native = scene / 1920).
        const auto size = scene_targets->Size();
        const auto proxy = pass_size.value_or(size);
        state.width = proxy.width;
        state.height = proxy.height;
        target_scale = {float(size.width) / 1920.0f, float(size.height) / 1080.0f};
    }
    if (census_on) {
        std::array<const VideoCore::ImageInfo*, AmdGpu::NUM_COLOR_BUFFERS> colors{};
        for (u32 cb = 0; cb < state.num_color_attachments; ++cb) {
            if (cb_descs[cb].first) {
                colors[cb] = &texture_cache.GetImage(cb_descs[cb].first).info;
                census.color_samples.push_back(u8(regs.color_buffers[cb].NumSamples()));
            }
        }
        const auto* depth =
            db_desc.first ? &texture_cache.GetImage(db_desc.first).info : nullptr;
        census.raster_samples = u8(key.num_samples);
        census.path = PassCensus::ResolveSamplePath(
            census.color_samples, census.depth_samples, depth != nullptr,
            instance.IsMixedAnySamplesSupported(), instance.IsMixedDepthSamplesSupported());
        census.sample_shading =
            regs.ps_input_addr.persp_sample_ena || regs.ps_input_addr.linear_sample_ena;
        census.feedback_loop = attachment_feedback_loop;
        census.area = {state.width, state.height};
        FrameCapture::BeginPass(colors.data(), state.num_color_attachments, depth,
                                PassCensus::Format(census));
        diag_targets.clear();
        for (u32 cb = 0; cb < state.num_color_attachments; ++cb) {
            if (cb_descs[cb].first) {
                diag_targets.push_back(cb_descs[cb].first);
            }
        }
    }
    // spartanport: object motion vector attachment of G-buffer pipelines.
    if (key.motion_vectors) {
        object_motion->Attach(state, state.width, state.height);
    }
    return state;
}

void Rasterizer::Resolve() {
    const auto& mrt0_hint = CbExtent(0);
    const auto& mrt1_hint = CbExtent(1);
    VideoCore::TextureCache::ImageDesc mrt0_desc{Regs().color_buffers[0], mrt0_hint};
    VideoCore::TextureCache::ImageDesc mrt1_desc{Regs().color_buffers[1], mrt1_hint};
    if (const u32 max_layers = instance.GetMaxImageArrayLayers();
        !PlausibleTarget(mrt0_desc.info, max_layers, "resolve source") ||
        !PlausibleTarget(mrt1_desc.info, max_layers, "resolve target")) {
        return; // garbage registers
    }
    auto& mrt0_image = texture_cache.GetImage(texture_cache.FindImage(mrt0_desc, true));
    auto& mrt1_image = texture_cache.GetImage(texture_cache.FindImage(mrt1_desc, true));

    ScopeMarkerBegin(fmt::format("Resolve:MRT0={:#x}:MRT1={:#x}",
                                 Regs().color_buffers[0].Address(),
                                 Regs().color_buffers[1].Address()));
    runtime.ResolveImage(&mrt0_image, &mrt1_image, mrt0_desc.view_info.range,
                         mrt1_desc.view_info.range);
    ScopeMarkerEnd();
}

void Rasterizer::DepthStencilCopy(bool is_depth, bool is_stencil) {
    auto& regs = Regs();

    auto read_desc = VideoCore::TextureCache::ImageDesc(
        regs.depth_buffer, regs.depth_view, regs.depth_control,
        regs.depth_htile_data_base.GetAddress(), DbExtent(), false);
    auto write_desc = VideoCore::TextureCache::ImageDesc(
        regs.depth_buffer, regs.depth_view, regs.depth_control,
        regs.depth_htile_data_base.GetAddress(), DbExtent(), true);
    if (const u32 max_layers = instance.GetMaxImageArrayLayers();
        !PlausibleTarget(read_desc.info, max_layers, "depth copy source") ||
        !PlausibleTarget(write_desc.info, max_layers, "depth copy target")) {
        return; // garbage registers
    }

    auto& read_image = texture_cache.GetImage(texture_cache.FindImage(read_desc));
    auto& write_image = texture_cache.GetImage(texture_cache.FindImage(write_desc));

    VideoCore::SubresourceRange sub_range;
    sub_range.base.layer = Regs().depth_view.slice_start;
    sub_range.extent.layers = Regs().depth_view.NumSlices() - sub_range.base.layer;

    ScopeMarkerBegin(fmt::format(
        "DepthStencilCopy:DR={:#x}:SR={:#x}:DW={:#x}:SW={:#x}", regs.depth_buffer.DepthAddress(),
        regs.depth_buffer.StencilAddress(), regs.depth_buffer.DepthWriteAddress(),
        regs.depth_buffer.StencilWriteAddress()));

    runtime.CopyDepthStencil(&read_image, &write_image, sub_range);

    ScopeMarkerEnd();
}

void Rasterizer::FillBuffer(VAddr address, u32 num_bytes, u32 value, bool is_gds) {
    DrainDrawPipe();
    if (!is_gds && ArgWritersTraceOn()) {
        ArgWritersCheck("fill", address, num_bytes, reinterpret_cast<VAddr>(&value), false, -1);
    }
    ASSERT_MSG(address % 4 == 0 && num_bytes % 4 == 0,
               "FillBuffer address and size must be a multiple of 4 bytes");
    if (!is_gds) {
        texture_cache.ClearMeta(address);
        if (!buffer_cache.IsRegionGpuModified(address, num_bytes)) {
            u32* buffer = std::bit_cast<u32*>(address);
            std::fill(buffer, buffer + (num_bytes / sizeof(u32)), value);
            buffer_cache.NoteGuestWrite(address, num_bytes, VideoCore::EpochSource::FillBuffer);
            return;
        }
    }
    const auto [buffer, offset] = [&] -> std::pair<const VideoCore::Buffer*, u64> {
        if (is_gds) {
            return {buffer_cache.GetGdsBuffer(), address};
        }
        VideoCore::SetGpuWriteTraceShader(0x46494c4cull); // GPU write trace: "FILL"
        ProducerTrace::NoteGpuWrite(0x46494c4cull, 'X', address, num_bytes);
        return buffer_cache.ObtainBuffer(address, num_bytes, true);
    }();
    runtime.FillBuffer(buffer, offset, num_bytes, value);
}

bool Rasterizer::WriteFenceToGpuCopy(VAddr address, u64 value, u32 num_bytes) {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_FENCE_GPU_WRITE");
        return !(env && env[0] == '0');
    }();
    if (!enabled || address % 4 != 0 || !buffer_cache.IsRegionGpuModified(address, num_bytes)) {
        return false;
    }
    DrainDrawPipe();
    buffer_cache.InlineFenceValue(address, value, num_bytes);
    return true;
}

void Rasterizer::FenceWriteback() {
    DrainDrawPipe();
    buffer_cache.FenceWriteback();
}

void Rasterizer::CopyBuffer(VAddr dst, VAddr src, u32 num_bytes, bool dst_gds, bool src_gds) {
    DrainDrawPipe();
    if (!dst_gds && ArgWritersTraceOn()) {
        // src_gpu: 1 GPU-tracked, +2 if also CPU-modified (ObtainBuffer would upload the CPU bytes
        // over the GPU's before copying).
        ArgWritersCheck("DMA copy", dst, num_bytes, src, src_gds,
                        src_gds ? -1
                                : int(buffer_cache.IsRegionGpuModified(src, num_bytes)) +
                                      2 * int(buffer_cache.IsRegionCpuModified(src, num_bytes)));
    }
    // orbisport (2026-11-16): the host memcpy below runs while the command stream is parsed, i.e.
    // before the GPU has executed the work queued ahead of this copy. A source written by an
    // earlier dispatch the buffer cache does not track as GPU-modified (direct guest-memory stores,
    // DMA-enabled shaders) was copied stale. GoT: the foliage card draws' instance counts are copied
    // from records cs 01d85313 writes in the same frame; copied as 0 -> plumes never drawn (capture
    // 042517: no GPU copy into the card args at all). Tried GPU-ordered copies for all of them
    // (04:35): plumes unchanged, terrain textures lost, then a crash (user, 04:37). Back to the host
    // shortcut by default; ORBIS_DMA_GPU_COPY=1 = the experiment.
    static const bool cpu_copy_shortcut = [] {
        const char* e = std::getenv("ORBIS_DMA_GPU_COPY");
        return !(e && e[0] == '1');
    }();
    if (cpu_copy_shortcut && !dst_gds && !buffer_cache.IsRegionGpuModified(dst, num_bytes)) {
        if (!src_gds && !buffer_cache.IsRegionGpuModified(src, num_bytes) &&
            !texture_cache.FindImageFromRange(src, num_bytes)) {
            // Both buffers were not transferred to GPU yet. Can safely copy in host memory.
            if (OrbisWriteLog::TraceEnabled()) {
                OrbisWriteLog::PathScope trace_path{OrbisWriteLog::Path::CpDmaCopy};
                OrbisWriteLog::Trace(dst, std::bit_cast<void*>(src), num_bytes, nullptr);
            }
            std::memcpy(std::bit_cast<void*>(dst), std::bit_cast<void*>(src), num_bytes);
            buffer_cache.NoteGuestWrite(dst, num_bytes, VideoCore::EpochSource::CopyBuffer);
            return;
        }
    }
    texture_cache.InvalidateMemoryFromGPU(dst, num_bytes);
    const auto* gds_buffer = buffer_cache.GetGdsBuffer();
    // orbisport (2026-11-14, debug): ORBIS_TRACE_GDS=1 also logs every GDS -> memory copy (any
    // packet: RELEASE_MEM data_sel GDS, DMA_DATA from GDS), first 300.
    if (src_gds) {
        static const bool gds_trace = [] {
            const char* e = std::getenv("ORBIS_TRACE_GDS");
            return e && e[0] == '1';
        }();
        static std::atomic<int> lines{0};
        if (gds_trace && lines.fetch_add(1, std::memory_order_relaxed) < 300) {
            // orbisport (2026-12-01, debug): also the counter's value now (after all earlier GPU
            // work) and its neighbours: inFamous's particle survivors are counted with DS_APPEND
            // into GDS and copied out here; the draws only ever see 0-2 instances.
            scheduler.Finish();
            const u8* g = gds_buffer->mapped_data.data();
            u32 v[16]{};
            const u64 first = (src >= 0x18 ? src - 0x18 : 0) & ~3ull;
            std::memcpy(v, g + first, sizeof(v));
            std::printf("GDS trace: copy GDS byte %#llx -> %#llx, %u bytes; GDS[%#llx..] = "
                        "%u %u %u %u %u %u | %u | %u %u %u %u %u %u %u %u %u\n",
                        static_cast<unsigned long long>(src), static_cast<unsigned long long>(dst),
                        num_bytes, static_cast<unsigned long long>(first), v[0], v[1], v[2], v[3],
                        v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]);
            std::fflush(stdout);
        }
    }
    const auto [src_buffer, src_offset] = [&] -> std::pair<const VideoCore::Buffer*, u64> {
        if (src_gds) {
            return {gds_buffer, src};
        }
        return buffer_cache.ObtainBuffer(src, num_bytes, false, true);
    }();
    const auto [dst_buffer, dst_offset] = [&] -> std::pair<const VideoCore::Buffer*, u64> {
        if (dst_gds) {
            return {gds_buffer, dst};
        }
        // orbisport (GPU write trace): name the writer; the thread's last shader is not it.
        // 0x47445320 "GDS " = GDS -> memory copy, 0x434f5059 "COPY" = memory -> memory copy.
        VideoCore::SetGpuWriteTraceShader(src_gds ? 0x47445320ull : 0x434f5059ull);
        ProducerTrace::NoteGpuWrite(src_gds ? 0x47445320ull : 0x434f5059ull, 'X', dst, num_bytes);
        return buffer_cache.ObtainBuffer(dst, num_bytes, true, true);
    }();
    const vk::BufferCopy copy = {
        .srcOffset = src_offset,
        .dstOffset = dst_offset,
        .size = num_bytes,
    };
    runtime.CopyBuffer(src_buffer, dst_buffer, std::span{&copy, 1});
    // orbisport (2026-11-16, debug, ORBIS_TRACE_ARGS_WRITERS=2): for copies into a registered
    // instance count, read source and destination back right after the copy (GPU waited): what
    // the copy really carried, in GPU order. 40 lines.
    static const bool args_rb = [] {
        const char* e = std::getenv("ORBIS_TRACE_ARGS_WRITERS");
        return e && e[0] == '2';
    }();
    static std::atomic<int> args_rb_lines{0};
    if (args_rb && !dst_gds && num_bytes == 4 && args_rb_lines.load() < 40) {
        bool registered = false;
        {
            std::scoped_lock lk{g_arg_slots_mutex};
            const auto it = g_arg_slots.find(dst);
            registered = it != g_arg_slots.end() && it->second != 0xffffffffu;
        }
        if (registered && args_rb_lines.fetch_add(1) < 40) {
            static std::unique_ptr<VideoCore::Buffer> rb;
            if (!rb) {
                rb = std::make_unique<VideoCore::Buffer>(instance, 0, 4096,
                                                         VideoCore::MemoryType::HostCached,
                                                         "args readback");
            }
            const vk::BufferCopy c_src{.srcOffset = src_offset, .dstOffset = 0, .size = 4};
            const vk::BufferCopy c_dst{.srcOffset = dst_offset, .dstOffset = 16, .size = 4};
            runtime.CopyBuffer(src_buffer, rb.get(), std::span{&c_src, 1});
            runtime.CopyBuffer(dst_buffer, rb.get(), std::span{&c_dst, 1});
            // sources seen as 0 earlier: their value now (written after that copy?)
            static std::vector<VAddr> later;
            std::vector<VAddr> rechecked;
            u64 slot = 64;
            for (const VAddr a : later) {
                if (slot + 4 > 4096) {
                    break;
                }
                const auto [b, o] = buffer_cache.ObtainBuffer(a, 4, false);
                const vk::BufferCopy c{.srcOffset = o, .dstOffset = slot, .size = 4};
                runtime.CopyBuffer(b, rb.get(), std::span{&c, 1});
                rechecked.push_back(a);
                slot += 4;
            }
            later.clear();
            scheduler.Finish();
            const u32* w = reinterpret_cast<const u32*>(rb->mapped_data.data());
            for (size_t i = 0; i < rechecked.size(); ++i) {
                std::printf("ArgsCopy later: src %#llx is now %u\n",
                            (unsigned long long)rechecked[i], w[16 + i]);
            }
            if (!src_gds && w[0] == 0) {
                later.push_back(src);
            }
            std::printf("ArgsCopy GPU: src %s%#llx = %u -> dst %#llx = %u; src page last GPU writer %llx "
                        "(ORBIS_GPU_WRITE_TRACE=1)\n",
                        src_gds ? "GDS " : "", (unsigned long long)src, w[0],
                        (unsigned long long)dst, w[4],
                        src_gds ? 0ull : (unsigned long long)buffer_cache.GetLastWriterShader(src));
            std::fflush(stdout);
        }
    }
}

u32 Rasterizer::ReadDataFromGds(u32 gds_offset) {
    DrainDrawPipe();
    auto* gds_buf = buffer_cache.GetGdsBuffer();
    u32 value;
    std::memcpy(&value, gds_buf->mapped_data.data() + gds_offset, sizeof(u32));
    return value;
}

bool Rasterizer::InvalidateMemory(VAddr addr, u64 size, bool assume_locks) {
    DrainDrawPipe();
    if (!IsMapped(addr, size)) {
        // Not GPU mapped memory, can skip invalidation logic entirely.
        return false;
    }
    texture_cache.ResolveReadbacks(addr, size, assume_locks, VideoCore::ReadbackSource::CpuWrite);
    buffer_cache.InvalidateMemory(addr, size, assume_locks);
    texture_cache.InvalidateMemory(addr, size);
    return true;
}

bool Rasterizer::NoteCpuWrite(VAddr addr, u64 size) {
    bool all_dirty = true;
    for (VAddr page = addr & ~VAddr{4095}; page < addr + size && all_dirty; page += 4096) {
        all_dirty = buffer_cache.IsRegionCpuModifiedNoCreate(page, 4096);
    }
    if (all_dirty || !IsMapped(addr, size)) {
        return false;
    }
    buffer_cache.RemarkCpuPinned(addr, size);
    texture_cache.ResolveReadbacks(addr, size, false, VideoCore::ReadbackSource::CpuWrite);
    buffer_cache.InvalidateMemory(addr, size, false);
    texture_cache.InvalidateMemory(addr, size);
    return true;
}

void Rasterizer::PinCpuRange(VAddr addr, u64 size, bool pin) {
    if (IsMapped(addr, size)) {
        buffer_cache.SetCpuPinned(addr, size, pin);
    }
}

extern "C" int runtime_memory_in_write_backing(void);

// Unified memory, phase 2 (design 2.1 + Foundation B, "stale until sync"): a CPU write to a page
// the GPU only reads (vertex / instance / constant data) marks the page CPU-dirty and unprotects
// it, without draining the draw pipe. A game overwrites GPU inputs only after a label told it the
// GPU is done with them, and labels are signalled only after the GPU work before them ran, so the
// draws still in the pipe do not read these bytes. Pages under a texture take it too (the texture
// cache invalidates under its own lock; a pending readback of a GPU-written image is still waited
// for). Pages the GPU wrote (readback / beside-store emulation) keep the old path. Measured before (Spider-Man, run
// 20261130_151750): such faults waited behind the whole draw pipe, ~30 ms average and up to 1 s
// each, 1-4 s of every 5 s across the job threads. ORBIS_UMM_FAST_WRITE=0: old path (A/B).
bool Rasterizer::UmmFastCpuWrite(VAddr addr, bool assume_locks) {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_UMM_FAST_WRITE");
        const bool on = !(env && env[0] == '0');
        std::printf("GPU: unified memory fast CPU writes to GPU-read pages %s (ORBIS_UMM_FAST_WRITE)\n",
                    on ? "on" : "off");
        std::fflush(stdout);
        return on;
    }();
    if (!enabled) {
        return false;
    }
    // Per-phase time (ns) and counts, printed every 5 s.
    enum { P_GPU, P_IMGCHK, P_TEXRB, P_BUFINV, P_TEXINV, P_EXTEND, P_COUNT };
    static std::atomic<u64> phase_ns[P_COUNT]{};
    static std::atomic<u64> n_fast{0}, n_fast_img{0}, n_gpu_page{0}, n_tex_rb{0}, t_fast_ns{0},
        n_slow{0};
    static std::atomic<s64> last_print{0};
    using clock = std::chrono::steady_clock;
    const auto since = [](clock::time_point a) {
        return (u64)std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - a).count();
    };
    const auto t0 = clock::now();
    const VAddr page = addr & ~VAddr{4095};
    bool taken = false;
    if (IsMapped(page, 4096)) {
        auto t = clock::now();
        const bool gpu_page = buffer_cache.IsRegionGpuModified(page, 4096);
        phase_ns[P_GPU].fetch_add(since(t), std::memory_order_relaxed);
        if (gpu_page) {
            n_gpu_page.fetch_add(1, std::memory_order_relaxed);
        } else {
            t = clock::now();
            const bool image = texture_cache.AnyImageOverlaps(page, 4096);
            phase_ns[P_IMGCHK].fetch_add(since(t), std::memory_order_relaxed);
            if (image) {
                // A pending readback of a GPU-written image over these bytes is waited for (its
                // data must land first); otherwise this is a plain CPU write to texture data.
                t = clock::now();
                if (texture_cache.ResolveReadbacks(addr, 8, assume_locks,
                                                   VideoCore::ReadbackSource::CpuWrite)) {
                    n_tex_rb.fetch_add(1, std::memory_order_relaxed);
                }
                phase_ns[P_TEXRB].fetch_add(since(t), std::memory_order_relaxed);
            }
            t = clock::now();
            buffer_cache.InvalidateMemory(addr, 8, assume_locks);
            phase_ns[P_BUFINV].fetch_add(since(t), std::memory_order_relaxed);
            if (image) {
                t = clock::now();
                texture_cache.InvalidateMemory(addr, 8);
                phase_ns[P_TEXINV].fetch_add(since(t), std::memory_order_relaxed);
                n_fast_img.fetch_add(1, std::memory_order_relaxed);
            }
            t = clock::now();
            buffer_cache.ExtendWriteFault(addr);
            phase_ns[P_EXTEND].fetch_add(since(t), std::memory_order_relaxed);
            n_fast.fetch_add(1, std::memory_order_relaxed);
            taken = true;
        }
    }
    const auto t1 = clock::now();
    if (taken) {
        const u64 ns = (u64)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
        t_fast_ns.fetch_add(ns, std::memory_order_relaxed);
        if (ns > 1'000'000) {
            n_slow.fetch_add(1, std::memory_order_relaxed);
        }
    }
    const s64 now_s =
        std::chrono::duration_cast<std::chrono::seconds>(t1.time_since_epoch()).count();
    s64 last = last_print.load(std::memory_order_relaxed);
    if (now_s - last >= 5 && last_print.compare_exchange_strong(last, now_s)) {
        const u64 fast = n_fast.exchange(0), fast_img = n_fast_img.exchange(0),
                  gpu = n_gpu_page.exchange(0), texrb = n_tex_rb.exchange(0),
                  ns = t_fast_ns.exchange(0), slow = n_slow.exchange(0);
        u64 ph[P_COUNT];
        for (int i = 0; i < P_COUNT; ++i) {
            ph[i] = phase_ns[i].exchange(0);
        }
        if (fast || gpu) {
            std::printf("UMM fast writes (5 s): %llu without a drain (%llu under a texture, %llu "
                        "waited for a texture readback), %.2f ms, avg %.1f us, %llu over 1 ms; "
                        "old path: %llu GPU-written pages; ms in: gpu-check %.2f, image-check "
                        "%.2f, tex-readback %.2f, buffer-invalidate %.2f, tex-invalidate %.2f, "
                        "extend %.2f\n",
                        (unsigned long long)fast, (unsigned long long)fast_img,
                        (unsigned long long)texrb, ns / 1e6, fast ? ns / 1e3 / fast : 0.0,
                        (unsigned long long)slow, (unsigned long long)gpu, ph[P_GPU] / 1e6,
                        ph[P_IMGCHK] / 1e6, ph[P_TEXRB] / 1e6, ph[P_BUFINV] / 1e6,
                        ph[P_TEXINV] / 1e6, ph[P_EXTEND] / 1e6);
            std::fflush(stdout);
        }
    }
    return taken;
}

// runtime/host.c: timed VirtualProtect (source 2: the GPU side).
extern "C" int runtime_vprotect(int source, void* address, uint64_t size, unsigned long prot,
                                unsigned long* old_prot);

bool Rasterizer::OnWriteFault(VAddr addr, bool assume_locks, void* context) {
#ifdef _WIN32
    if (runtime_memory_in_write_backing()) {
        const VAddr page = addr & ~4095ULL;
        DWORD old;
        runtime_vprotect(2 /* VPROT_GPU */, reinterpret_cast<void*>(page), 4096, PAGE_READWRITE, &old);
        OrbisStats::nested_wb_faults.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    if (context) {
        auto* ep = static_cast<EXCEPTION_POINTERS*>(context);
        if (ep && ep->ContextRecord) {
            if (buffer_cache.TryEmulateBesideStore(ep->ContextRecord, addr)) {
                return true;
            }
        }
    }
#endif
    if (UmmFastCpuWrite(addr, assume_locks)) {
        return true;
    }
    // orbisport (2026-10-27): draws already in the draw pipe may still upload this memory. The
    // drain makes them finish first. It costs ~10-17 ms per such fault in inFamous (CPU writes to
    // per-frame data the GPU reads), and is likely redundant for a game that synchronises: it
    // reuses per-frame memory only after a GPU label, written once every earlier draw was
    // processed. Restored after cf248bf removed it, but the deformed Delsin of that build was
    // proven to come from its SSE4a caves (fixed in 1b014d3). ORBIS_WRITE_FAULT_DRAIN=0 skips it.
    static const bool drain_on_write_fault = [] {
        const char* env = std::getenv("ORBIS_WRITE_FAULT_DRAIN");
        return !(env && env[0] == '0');
    }();
    if (drain_on_write_fault) {
        DrainDrawPipe();
    }
    if (!InvalidateMemory(addr, 8, assume_locks)) {
        return false;
    }
    buffer_cache.ExtendWriteFault(addr);
    return true;
}

bool Rasterizer::ReadMemory(VAddr addr, u64 size, bool assume_locks) {
    DrainDrawPipe();
    if (!IsMapped(addr, size)) {
        // Not GPU mapped memory, can skip invalidation logic entirely.
        return false;
    }
    const bool image_readback =
        texture_cache.ResolveReadbacks(addr, size, assume_locks, VideoCore::ReadbackSource::CpuRead);
    if (!image_readback || buffer_cache.IsRegionGpuModified(addr, size)) {
        buffer_cache.ReadMemory(addr, size, false, assume_locks);
    }
    return true;
}

void Rasterizer::ProcessDownloadImages() {
    DrainDrawPipe();
    texture_cache.ProcessDownloadImages();
}

bool Rasterizer::IsMapped(VAddr addr, u64 size) {
    if (size == 0) {
        // There is no memory, so not mapped.
        return false;
    }
    if (static_cast<u64>(addr) > std::numeric_limits<u64>::max() - size) {
        // Memory range wrapped the address space, cannot be mapped.
        return false;
    }
    const auto range = decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);

    Common::RecursiveSharedLock lock{mapped_ranges_mutex};
    return boost::icl::contains(mapped_ranges, range);
}

void Rasterizer::MapMemory(VAddr addr, u64 size) {
    {
        std::scoped_lock lock{mapped_ranges_mutex};
        mapped_ranges += decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);
    }
}

void Rasterizer::RegisterMemory(VAddr addr, u64 size) {
    page_manager.OnGpuMap(addr, size);
}

void Rasterizer::UnmapMemory(VAddr addr, u64 size) {
    DrainDrawPipe();
    buffer_cache.InvalidateMemory(addr, size);
    texture_cache.UnmapMemory(addr, size);
    {
        std::scoped_lock lock{mapped_ranges_mutex};
        mapped_ranges -= decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);
    }
}

void Rasterizer::UpdateDynamicState(const GraphicsPipeline* pipeline, const bool is_indexed) const {
    UpdateViewportScissorState();
    UpdateDepthStencilState();
    UpdatePrimitiveState(is_indexed);
    UpdateRasterizationState();
    UpdateColorBlendingState(pipeline);

    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.CommitWith(instance.IsDepthBoundsSupported(),
                             instance.IsDynamicColorWriteMaskSupported(),
                             instance.IsAttachmentFeedbackLoopLayoutSupported(),
                             [&](auto&& command) { scheduler.Record(std::move(command)); });
}

void Rasterizer::UpdateViewportScissorState() const {
    const auto& regs = Regs();

    bool has_multi_vp = false;
    for (u32 i = 1; i < AmdGpu::NUM_VIEWPORTS; ++i) {
        if (regs.viewports[i].xscale != 0) {
            has_multi_vp = true;
            break;
        }
    }
    ViewportScissorKey key{};
    key.screen_scissor = regs.screen_scissor;
    key.window_scissor = regs.window_scissor;
    key.generic_scissor = regs.generic_scissor;
    key.window_offset = regs.window_offset;
    key.viewport_control = regs.viewport_control;
    key.clipper_control = regs.clipper_control;
    key.mode_control = regs.mode_control;
    key.vp0 = regs.viewports[0];
    key.vpd0 = regs.viewport_depths[0];
    key.scsr0 = regs.viewport_scissors[0];
    key.draw_jitter = draw_jitter;
    key.target_scale = target_scale;
    key.has_multi_vp = has_multi_vp;
    key.clip_disabled = regs.IsClipDisabled();

    if (!has_multi_vp && vp_scsr_valid && std::memcmp(&key, &last_vp_scsr_key, sizeof(key)) == 0) {
        return;
    }

    const auto combined_scissor_value_tl = [](s16 scr, s16 win, s16 gen, s16 win_offset) {
        return std::max({scr, s16(win + win_offset), s16(gen + win_offset)});
    };
    const auto combined_scissor_value_br = [](s16 scr, s16 win, s16 gen, s16 win_offset) {
        return std::min({scr, s16(win + win_offset), s16(gen + win_offset)});
    };
    const bool enable_offset = !regs.window_scissor.window_offset_disable;

    AmdGpu::Scissor scsr{};
    scsr.top_left_x = combined_scissor_value_tl(
        regs.screen_scissor.top_left_x, s16(regs.window_scissor.top_left_x),
        s16(regs.generic_scissor.top_left_x),
        enable_offset ? regs.window_offset.window_x_offset : 0);
    scsr.top_left_y = combined_scissor_value_tl(
        regs.screen_scissor.top_left_y, s16(regs.window_scissor.top_left_y),
        s16(regs.generic_scissor.top_left_y),
        enable_offset ? regs.window_offset.window_y_offset : 0);
    scsr.bottom_right_x = combined_scissor_value_br(
        regs.screen_scissor.bottom_right_x, regs.window_scissor.bottom_right_x,
        regs.generic_scissor.bottom_right_x,
        enable_offset ? regs.window_offset.window_x_offset : 0);
    scsr.bottom_right_y = combined_scissor_value_br(
        regs.screen_scissor.bottom_right_y, regs.window_scissor.bottom_right_y,
        regs.generic_scissor.bottom_right_y,
        enable_offset ? regs.window_offset.window_y_offset : 0);

    boost::container::static_vector<vk::Viewport, AmdGpu::NUM_VIEWPORTS> viewports;
    boost::container::static_vector<vk::Rect2D, AmdGpu::NUM_VIEWPORTS> scissors;

    if (regs.polygon_control.enable_window_offset &&
        (regs.window_offset.window_x_offset != 0 || regs.window_offset.window_y_offset != 0)) {
        LOG_ERROR(Render_Vulkan,
                  "PA_SU_SC_MODE_CNTL.VTX_WINDOW_OFFSET_ENABLE support is not yet implemented.");
    }

    const auto& vp_ctl = regs.viewport_control;
    for (u32 i = 0; i < AmdGpu::NUM_VIEWPORTS; i++) {
        const auto& vp = regs.viewports[i];
        const auto& vp_d = regs.viewport_depths[i];
        if (vp.xscale == 0) {
            continue;
        }

        const auto zoffset = vp_ctl.zoffset_enable ? vp.zoffset : 0.f;
        const auto zscale = vp_ctl.zscale_enable ? vp.zscale : 1.f;

        vk::Viewport viewport{};

        // https://gitlab.freedesktop.org/mesa/mesa/-/blob/209a0ed/src/amd/vulkan/radv_pipeline_graphics.c#L688-689
        // https://gitlab.freedesktop.org/mesa/mesa/-/blob/209a0ed/src/amd/vulkan/radv_cmd_buffer.c#L3103-3109
        // When the clip space is ranged [-1...1], the zoffset is centered.
        // By reversing the above viewport calculations, we get the following:
        if (regs.clipper_control.clip_space == AmdGpu::ClipSpace::MinusWToW) {
            viewport.minDepth = zoffset - zscale;
            viewport.maxDepth = zoffset + zscale;
        } else {
            viewport.minDepth = zoffset;
            viewport.maxDepth = zoffset + zscale;
        }

        if (!instance.IsDepthRangeUnrestrictedSupported()) {
            // Unrestricted depth range not supported by device. Restrict to valid range.
            viewport.minDepth = std::max(viewport.minDepth, 0.f);
            viewport.maxDepth = std::min(viewport.maxDepth, 1.f);
        }

        if (regs.IsClipDisabled()) {
            // In case if clipping is disabled we patch the shader to convert vertex position
            // from screen space coordinates to NDC by defining a render space as full hardware
            // window range [0..16383, 0..16383] and setting the viewport to its size.
            viewport.x = 0.f;
            viewport.y = 0.f;
            viewport.width = float(std::min<u32>(instance.GetMaxViewportWidth(), 16_KB));
            viewport.height = float(std::min<u32>(instance.GetMaxViewportHeight(), 16_KB));
        } else {
            const auto xoffset = vp_ctl.xoffset_enable ? vp.xoffset : 0.f;
            const auto xscale = vp_ctl.xscale_enable ? vp.xscale : 1.f;
            const auto yoffset = vp_ctl.yoffset_enable ? vp.yoffset : 0.f;
            const auto yscale = vp_ctl.yscale_enable ? vp.yscale : 1.f;

            // spartanport: sub-pixel jitter of scene geometry for the temporal upscaler; the same
            // shift as jittering the projection.
            viewport.x = (xoffset - xscale) * target_scale[0] + draw_jitter[0];
            viewport.y = (yoffset - yscale) * target_scale[1] + draw_jitter[1];
            viewport.width = xscale * 2.0f * target_scale[0];
            viewport.height = yscale * 2.0f * target_scale[1];
        }

        viewports.push_back(viewport);

        auto vp_scsr = scsr;
        if (regs.mode_control.vport_scissor_enable) {
            vp_scsr.top_left_x =
                std::max(vp_scsr.top_left_x, s16(regs.viewport_scissors[i].top_left_x));
            vp_scsr.top_left_y =
                std::max(vp_scsr.top_left_y, s16(regs.viewport_scissors[i].top_left_y));
            vp_scsr.bottom_right_x = std::min(AmdGpu::Scissor::Clamp(vp_scsr.bottom_right_x),
                                              regs.viewport_scissors[i].bottom_right_x);
            vp_scsr.bottom_right_y = std::min(AmdGpu::Scissor::Clamp(vp_scsr.bottom_right_y),
                                              regs.viewport_scissors[i].bottom_right_y);
        }
        if (target_scale[0] != 1.0f || target_scale[1] != 1.0f) {
            const auto scale = [](s32 v, float f) { return s32(std::lround(float(v) * f)); };
            const s32 x0 = scale(vp_scsr.top_left_x, target_scale[0]);
            const s32 y0 = scale(vp_scsr.top_left_y, target_scale[1]);
            const s32 x1 = scale(vp_scsr.top_left_x + s32(vp_scsr.GetWidth()), target_scale[0]);
            const s32 y1 = scale(vp_scsr.top_left_y + s32(vp_scsr.GetHeight()), target_scale[1]);
            scissors.push_back({
                .offset = {x0, y0},
                .extent = {u32(std::max(x1 - x0, 0)), u32(std::max(y1 - y0, 0))},
            });
        } else {
            scissors.push_back({
                .offset = {vp_scsr.top_left_x, vp_scsr.top_left_y},
                .extent = {vp_scsr.GetWidth(), vp_scsr.GetHeight()},
            });
        }
    }

    if (viewports.empty()) {
        // Vulkan requires providing at least one viewport.
        constexpr vk::Viewport empty_viewport = {
            .x = -1.0f,
            .y = -1.0f,
            .width = 1.0f,
            .height = 1.0f,
            .minDepth = 0.0f,
            .maxDepth = 1.0f,
        };
        constexpr vk::Rect2D empty_scissor = {
            .offset = {0, 0},
            .extent = {1, 1},
        };
        viewports.push_back(empty_viewport);
        scissors.push_back(empty_scissor);
    }

    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.SetViewports(viewports);
    dynamic_state.SetScissors(scissors);
    if (!has_multi_vp) {
        last_vp_scsr_key = key;
        vp_scsr_valid = true;
    } else {
        vp_scsr_valid = false;
    }
}

vk::Pipeline Rasterizer::SquarePass(const GraphicsPipeline& pipeline) const {
    const vk::Pipeline square = pipeline.SquarePassHandle();
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_SQUARE_PASS");
        return !env || env[0] != '0';
    }();
    if (!square || !enabled) [[likely]] {
        return {};
    }
    // MIN(s * s, d * d) = MIN(s, d)^2: the second draw needs the first one's coverage, which a
    // depth or stencil write would change.
    const auto& regs = Regs();
    const bool depth_write = regs.depth_control.depth_enable &&
                             regs.depth_control.depth_write_enable && regs.depth_buffer.DepthValid();
    if (depth_write || regs.depth_control.stencil_enable) {
        static bool warned = false;
        if (!std::exchange(warned, true)) {
            LOG_WARNING(Render_Vulkan, "Scaled MIN/MAX blend not squared: the draw writes depth "
                                       "or stencil");
        }
        return {};
    }
    return square;
}

void Rasterizer::UpdateDepthStencilState() const {
    const auto& regs = Regs();
    auto& dynamic_state = scheduler.GetDynamicState();

    const auto depth_stencil = GetEffectiveDepthStencilState(regs);
    const bool depth_test_enabled = depth_stencil.depth_test_enable;
    dynamic_state.SetDepthTestEnabled(depth_test_enabled);
    dynamic_state.SetDepthWriteEnabled(depth_stencil.depth_write_enable &&
                                       !regs.depth_render_control.depth_clear_enable);
    if (depth_test_enabled) {
        dynamic_state.SetDepthCompareOp(LiverpoolToVK::CompareOp(regs.depth_control.depth_func));
    }

    const bool depth_bounds_test_enabled = depth_stencil.depth_bounds_enable;
    dynamic_state.SetDepthBoundsTestEnabled(depth_bounds_test_enabled);
    if (depth_bounds_test_enabled) {
        dynamic_state.SetDepthBounds(regs.depth_bounds_min, regs.depth_bounds_max);
    }

    const auto depth_bias_enabled = regs.polygon_control.NeedsBias();
    dynamic_state.SetDepthBiasEnabled(depth_bias_enabled);
    if (depth_bias_enabled) {
        const bool front = regs.polygon_control.enable_polygon_offset_front;
        // spartanport: ORBIS_LIGHTING_TEST=bias passes the slope scale as the guest gives it.
        const float slope = front ? regs.poly_offset.front_scale : regs.poly_offset.back_scale;
        dynamic_state.SetDepthBias(
            front ? regs.poly_offset.front_offset : regs.poly_offset.back_offset,
            regs.poly_offset.depth_bias, LightingTest::Current().bias ? slope : slope / 16.f);
    }

    // orbisport (2026-11-15): ORBIS_TRACE_STENCIL=2: every distinct raw stencil configuration,
    // before any filtering (enable bit, StencilValid, read/write bases, both faces).
    {
        static const int trace_level = [] {
            const char* e = std::getenv("ORBIS_TRACE_STENCIL");
            return e ? std::atoi(e) : 0;
        }();
        if (trace_level >= 2 && regs.depth_control.stencil_enable) {
            static std::mutex mu;
            static std::unordered_set<u64> seen;
            const auto& db = regs.depth_buffer;
            const auto& f = regs.stencil_ref_front;
            const auto& b = regs.stencil_ref_back;
            u64 key = u64(std::bit_cast<u32>(regs.stencil_control));
            key = key * 0x9E3779B97F4A7C15ull ^ std::bit_cast<u32>(f);
            key = key * 0x9E3779B97F4A7C15ull ^ std::bit_cast<u32>(b);
            key = key * 0x9E3779B97F4A7C15ull ^ (u64(db.stencil_read_base) << 1 |
                                                 u64(db.StencilValid()));
            key = key * 0x9E3779B97F4A7C15ull ^ db.stencil_write_base;
            key = key * 0x9E3779B97F4A7C15ull ^ (u64(regs.stencil_clear) << 32 |
                                                 std::bit_cast<u32>(regs.depth_clear));
            key = key * 0x9E3779B97F4A7C15ull ^ std::bit_cast<u32>(regs.depth_htile_data_base);
            key = key * 0x9E3779B97F4A7C15ull ^ std::bit_cast<u32>(regs.depth_render_control);
            key = key * 0x9E3779B97F4A7C15ull ^ (u32(regs.depth_control.stencil_ref_func) |
                                                 u32(regs.depth_control.stencil_bf_func) << 4 |
                                                 u32(regs.depth_control.backface_enable) << 8 |
                                                 u32(depth_stencil.stencil_test_enable) << 9);
            std::scoped_lock lk{mu};
            if (seen.insert(key).second && seen.size() < 400) {
                const auto& sc = regs.stencil_control;
                std::printf(
                    "Stencil raw: eff %u valid %u fmt %u rd %#llx wr %#llx | func %u ops %u/%u/%u "
                    "ref test %#x mask %#x write %#x op %#x | bf %u func %u ops %u/%u/%u ref test "
                    "%#x mask %#x write %#x op %#x | clear s %#x z %g htile %#x rc %#x tile_en %u\n",
                    u32(depth_stencil.stencil_test_enable), u32(db.StencilValid()),
                    u32(db.stencil_info.format), (unsigned long long)db.StencilAddress(),
                    (unsigned long long)db.StencilWriteAddress(),
                    u32(regs.depth_control.stencil_ref_func), u32(sc.stencil_fail_front),
                    u32(sc.stencil_zpass_front), u32(sc.stencil_zfail_front), f.stencil_test_val,
                    f.stencil_mask, f.stencil_write_mask, f.stencil_op_val,
                    u32(regs.depth_control.backface_enable),
                    u32(regs.depth_control.stencil_bf_func), u32(sc.stencil_fail_back),
                    u32(sc.stencil_zpass_back), u32(sc.stencil_zfail_back), b.stencil_test_val,
                    b.stencil_mask, b.stencil_write_mask, b.stencil_op_val, regs.stencil_clear,
                    double(regs.depth_clear), std::bit_cast<u32>(regs.depth_htile_data_base),
                    std::bit_cast<u32>(regs.depth_render_control),
                    u32(db.z_info.tile_surface_enable));
                std::fflush(stdout);
            }
        }
    }

    const bool stencil_test_enabled = depth_stencil.stencil_test_enable;
    dynamic_state.SetStencilTestEnabled(stencil_test_enabled);
    if (stencil_test_enabled) {
        const StencilOps front_ops{
            .fail_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_fail_front),
            .pass_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_zpass_front),
            .depth_fail_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_zfail_front),
            .compare_op = LiverpoolToVK::CompareOp(regs.depth_control.stencil_ref_func),
        };
        const StencilOps back_ops = regs.depth_control.backface_enable ? StencilOps{
            .fail_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_fail_back),
            .pass_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_zpass_back),
            .depth_fail_op = LiverpoolToVK::StencilOp(regs.stencil_control.stencil_zfail_back),
            .compare_op = LiverpoolToVK::CompareOp(regs.depth_control.stencil_bf_func),
        } : front_ops;
        dynamic_state.SetStencilOps(front_ops, back_ops);

        // orbisport (2026-11-15): ORBIS_TRACE_STENCIL=1 prints each distinct raw stencil state once
        // (GoT's tile classifier a4f19a looks for stencil bits 0x48 that our G-buffer never has).
        static const bool trace_stencil = [] {
            const char* e = std::getenv("ORBIS_TRACE_STENCIL");
            return e && *e && *e != '0';
        }();
        if (trace_stencil) {
            static std::mutex mu;
            static std::unordered_set<u64> seen;
            const auto& f = regs.stencil_ref_front;
            const u64 key = (u64(std::bit_cast<u32>(regs.stencil_control)) << 32) ^
                            (u64(std::bit_cast<u32>(f)) << 1) ^
                            (u64(regs.depth_control.stencil_ref_func) << 60) ^
                            (u64(regs.depth_shader_control.stencil_test_val_export_enable) << 58) ^
                            (u64(regs.depth_shader_control.stencil_op_val_export_enable) << 59) ^
                            (u64(regs.stencil_clear & 0xff) << 48);
            std::scoped_lock lk{mu};
            if (seen.insert(key).second && seen.size() < 200) {
                const auto& sc = regs.stencil_control;
                std::printf("Stencil state: func %u ops fail/zpass/zfail %u/%u/%u (back %u/%u/%u, "
                            "bf %u) test %#x mask %#x write %#x op %#x export test/op %u/%u "
                            "clear %u (value %#x)\n",
                            u32(regs.depth_control.stencil_ref_func), u32(sc.stencil_fail_front),
                            u32(sc.stencil_zpass_front), u32(sc.stencil_zfail_front),
                            u32(sc.stencil_fail_back), u32(sc.stencil_zpass_back),
                            u32(sc.stencil_zfail_back), u32(regs.depth_control.backface_enable),
                            f.stencil_test_val, f.stencil_mask, f.stencil_write_mask,
                            f.stencil_op_val,
                            u32(regs.depth_shader_control.stencil_test_val_export_enable),
                            u32(regs.depth_shader_control.stencil_op_val_export_enable),
                            u32(regs.depth_render_control.stencil_clear_enable),
                            u32(regs.stencil_clear));
                std::fflush(stdout);
            }
        }

        const bool stencil_clear = regs.depth_render_control.stencil_clear_enable;
        const auto front = regs.stencil_ref_front;
        const auto back =
            regs.depth_control.backface_enable ? regs.stencil_ref_back : regs.stencil_ref_front;
        // GCN REPLACE_OP writes DB_STENCILREFMASK.STENCILOPVAL, so a face whose stencil ops
        // include ReplaceOp takes its Vulkan reference from op_val.
        const auto& sc = regs.stencil_control;
        const auto uses_op_val = [](AmdGpu::StencilFunc fail, AmdGpu::StencilFunc zpass,
                                    AmdGpu::StencilFunc zfail) {
            return fail == AmdGpu::StencilFunc::ReplaceOp ||
                   zpass == AmdGpu::StencilFunc::ReplaceOp ||
                   zfail == AmdGpu::StencilFunc::ReplaceOp;
        };
        const bool front_op =
            uses_op_val(sc.stencil_fail_front, sc.stencil_zpass_front, sc.stencil_zfail_front);
        const bool back_op =
            regs.depth_control.backface_enable
                ? uses_op_val(sc.stencil_fail_back, sc.stencil_zpass_back, sc.stencil_zfail_back)
                : front_op;
        const auto ref_conflict = [](AmdGpu::CompareFunc func, const AmdGpu::StencilRefMask& ref) {
            return func != AmdGpu::CompareFunc::Always && func != AmdGpu::CompareFunc::Never &&
                   ref.stencil_test_val != ref.stencil_op_val;
        };
        if ((front_op && ref_conflict(regs.depth_control.stencil_ref_func, front)) ||
            (back_op && regs.depth_control.backface_enable &&
             ref_conflict(regs.depth_control.stencil_bf_func, back))) {
            // orbisport (2026-11-11): the first 3, then every 10,000th: inFamous hit it ~21 times a
            // second, each a synchronous log write on the draw recording thread (~0.9% of it).
            static std::atomic<u64> stencil_conflicts{0};
            const u64 n = stencil_conflicts.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 3 || n % 10000 == 0) {
                LOG_WARNING(Render_Vulkan, "Stencil test requires test_val while ReplaceOp requires "
                                           "op_val; the stencil test will use op_val ({} so far)", n);
            }
        }
        // orbisport (2026-11-15) DIAGNOSTIC: ORBIS_STENCIL_OR=<hex bits> ORs bits into every
        // ReplaceOp stencil write (value and write mask). Used to test whether GoT's lighting
        // resolve (gated by its tile classifier on stencil bits 0x48) is what keeps lit geometry
        // out of the HDR image. Not a fix.
        static const u32 stencil_or = [] {
            const char* e = std::getenv("ORBIS_STENCIL_OR");
            return e ? static_cast<u32>(std::strtoul(e, nullptr, 16)) & 0xffu : 0u;
        }();
        const u32 f_or = (front_op && stencil_or) ? stencil_or : 0u;
        const u32 b_or = (back_op && stencil_or) ? stencil_or : 0u;
        dynamic_state.SetStencilReferences(
            (front_op ? front.stencil_op_val : front.stencil_test_val) | f_or,
            (back_op ? back.stencil_op_val : back.stencil_test_val) | b_or);
        dynamic_state.SetStencilWriteMasks(!stencil_clear ? (front.stencil_write_mask | f_or) : 0U,
                                           !stencil_clear ? (back.stencil_write_mask | b_or) : 0U);
        dynamic_state.SetStencilCompareMasks(front.stencil_mask, back.stencil_mask);
    }
}

void Rasterizer::UpdatePrimitiveState(const bool is_indexed) const {
    const auto& regs = Regs();
    auto& dynamic_state = scheduler.GetDynamicState();

    const auto is_list_topology = [](const AmdGpu::PrimitiveType type) {
        const auto topology = LiverpoolToVK::PrimitiveType(type);
        return topology == vk::PrimitiveTopology::ePointList ||
               topology == vk::PrimitiveTopology::eLineList ||
               topology == vk::PrimitiveTopology::eTriangleList ||
               topology == vk::PrimitiveTopology::eLineListWithAdjacency ||
               topology == vk::PrimitiveTopology::eTriangleListWithAdjacency;
    };
    const auto is_patch_list_topology = [](const AmdGpu::PrimitiveType type) {
        // Quad and rect lists are emulated using tessellation.
        return type == AmdGpu::PrimitiveType::PatchPrimitive ||
               type == AmdGpu::PrimitiveType::QuadList || type == AmdGpu::PrimitiveType::RectList;
    };

    const auto prim_restart =
        (regs.enable_primitive_restart & 1) != 0 &&
        (instance.IsListRestartSupported() || !is_list_topology(regs.primitive_type)) &&
        (instance.IsPatchListRestartSupported() || !is_patch_list_topology(regs.primitive_type));
    ASSERT_MSG(!is_indexed || !prim_restart || regs.primitive_restart_index == 0xFFFF ||
                   regs.primitive_restart_index == 0xFFFFFFFF,
               "Primitive restart index other than -1 is not supported yet");

    const auto cull_mode = LiverpoolToVK::IsPrimitiveCulled(regs.primitive_type)
                               ? LiverpoolToVK::CullMode(regs.polygon_control.CullingMode())
                               : vk::CullModeFlagBits::eNone;
    const auto front_face = LiverpoolToVK::FrontFace(regs.polygon_control.front_face);

    dynamic_state.SetPrimitiveRestartEnabled(prim_restart);
    dynamic_state.SetRasterizerDiscardEnabled(regs.clipper_control.dx_rasterization_kill);
    dynamic_state.SetCullMode(cull_mode);
    dynamic_state.SetFrontFace(front_face);
}

void Rasterizer::UpdateRasterizationState() const {
    const auto& regs = Regs();
    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.SetLineWidth(regs.line_control.Width());
}

void Rasterizer::UpdateColorBlendingState(const GraphicsPipeline* pipeline) const {
    const auto& regs = Regs();
    auto& dynamic_state = scheduler.GetDynamicState();
    dynamic_state.SetBlendConstants(regs.blend_constants);
    dynamic_state.SetColorWriteMasks(pipeline->GetGraphicsKey().write_masks);
    dynamic_state.SetAttachmentFeedbackLoopEnabled(attachment_feedback_loop);
}

void Rasterizer::ScopeMarkerBegin(const std::string_view& str, bool from_guest) {
    DrainDrawPipe();
    if ((from_guest && !EmulatorSettings.IsVkGuestMarkersEnabled()) ||
        (!from_guest && !EmulatorSettings.IsVkHostMarkersEnabled())) {
        return;
    }
    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.beginDebugUtilsLabelEXT(vk::DebugUtilsLabelEXT{
        .pLabelName = str.data(),
    });
}

void Rasterizer::ScopeMarkerEnd(bool from_guest) {
    DrainDrawPipe();
    if ((from_guest && !EmulatorSettings.IsVkGuestMarkersEnabled()) ||
        (!from_guest && !EmulatorSettings.IsVkHostMarkersEnabled())) {
        return;
    }
    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.endDebugUtilsLabelEXT();
}

void Rasterizer::ScopedMarkerInsert(const std::string_view& str, bool from_guest) {
    DrainDrawPipe();
    if ((from_guest && !EmulatorSettings.IsVkGuestMarkersEnabled()) ||
        (!from_guest && !EmulatorSettings.IsVkHostMarkersEnabled())) {
        return;
    }
    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.insertDebugUtilsLabelEXT(vk::DebugUtilsLabelEXT{
        .pLabelName = str.data(),
    });
}

void Rasterizer::ScopedMarkerInsertColor(const std::string_view& str, const u32 color,
                                         bool from_guest) {
    DrainDrawPipe();
    if ((from_guest && !EmulatorSettings.IsVkGuestMarkersEnabled()) ||
        (!from_guest && !EmulatorSettings.IsVkHostMarkersEnabled())) {
        return;
    }
    const auto cmdbuf = scheduler.CommandBuffer();
    cmdbuf.insertDebugUtilsLabelEXT(vk::DebugUtilsLabelEXT{
        .pLabelName = str.data(),
        .color = std::array<f32, 4>(
            {(f32)((color >> 16) & 0xff) / 255.0f, (f32)((color >> 8) & 0xff) / 255.0f,
             (f32)(color & 0xff) / 255.0f, (f32)((color >> 24) & 0xff) / 255.0f})});
}

std::thread::id Rasterizer::GetGpuCommandProcessorThread() {
    return liverpool->GetGpuCommandProcessorThread();
}

#if defined(__linux__) || defined(_WIN32)
u32 Rasterizer::GetGpuCommandProcessorThreadId() {
    return liverpool->GetGpuCommandProcessorThreadId();
}
#endif

} // namespace Vulkan

namespace Vulkan {

void Rasterizer::MarkPass(const GraphicsPipeline* pipeline, const RenderState& state) {
    auto* profiler = GpuProfiler::Get();
    if (!profiler || !scheduler.WillBeginRendering(state)) {
        return;
    }
    const auto& vs = pipeline->GetStage(Shader::SwStage::Vertex);
    const auto* ps = pipeline->GetStages()[u32(Shader::SwStage::Fragment)];
    std::array<u64, AmdGpu::NUM_COLOR_BUFFERS + 6> parts{};
    parts[0] = state.width | u64(state.height) << 32;
    parts[1] = vs.pgm_hash;
    parts[2] = ps ? ps->pgm_hash : 0;
    parts[3] = db_desc.first ? u64(texture_cache.GetImage(db_desc.first).info.pixel_format) : 0;
    for (u32 cb = 0; cb < state.num_color_attachments && cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
        parts[4 + cb] = cb_descs[cb].first
                            ? u64(texture_cache.GetImage(cb_descs[cb].first).info.pixel_format) + 1
                            : 0;
    }
    const u64 key = XXH3_64bits(parts.data(), sizeof(parts));
    profiler->Mark(key, [&] {
        std::string targets;
        for (u32 cb = 0; cb < state.num_color_attachments; ++cb) {
            targets += cb_descs[cb].first
                           ? vk::to_string(texture_cache.GetImage(cb_descs[cb].first).info.pixel_format)
                           : std::string{"-"};
            targets += ' ';
        }
        return fmt::format("pass {}x{} [{}] depth {} vs {:016x} ps {:016x}", state.width,
                           state.height, targets,
                           db_desc.first ? vk::to_string(
                                               texture_cache.GetImage(db_desc.first).info.pixel_format)
                                         : std::string{"-"},
                           vs.pgm_hash, ps ? ps->pgm_hash : 0);
    });
}

void Rasterizer::NoteFrameStart() {
    if (auto* profiler = GpuProfiler::Get()) {
        profiler->BeginFrame();
    }
    const u64 frame = OrbisStats::gpu_frames.fetch_add(1, std::memory_order_relaxed) + 1;
    TickDrawHistoFrame();
    PollProducerTrace(scheduler);
    // ORBIS_BUFFER_STATS=1: how many earlier frames the GPU has not finished when the GPU thread
    // starts a frame — the lag that decides whether guest memory can be read in place.
    static const bool stats = [] {
        const char* value = std::getenv("ORBIS_BUFFER_STATS");
        return value && value[0] == '1';
    }();
    if (!stats) {
        return;
    }
    static std::array<u64, 16> frame_ticks{};
    static std::array<u64, 17> lag_histogram{};
    u32 lag = 0;
    for (u32 back = 1; back < frame_ticks.size() && back < frame; ++back) {
        const u64 tick = frame_ticks[(frame - back) % frame_ticks.size()];
        if (tick && !scheduler.IsFree(tick)) {
            lag = back;
        }
    }
    ++lag_histogram[lag];
    frame_ticks[frame % frame_ticks.size()] = scheduler.CurrentTick();
    if (frame % 600 == 0) {
        std::printf("GPU lag at frame start (frames not finished: count):");
        for (u32 i = 0; i < lag_histogram.size(); ++i) {
            if (lag_histogram[i]) {
                std::printf(" %u:%llu", i, static_cast<unsigned long long>(lag_histogram[i]));
            }
        }
        std::printf("\n");
        lag_histogram = {};
    }
}

} // namespace Vulkan
