// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <chrono>
#include <pthread.h>
#ifndef _WIN32
#include <sys/resource.h>
#endif
#include <time.h>
#include "orbis_copy.h"
#include "orbis_toggles.h"

#include <algorithm>
#include <string>
#include <unordered_map>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <unordered_set>
#include <mutex>
#include <boost/preprocessor/stringize.hpp>

#include "common/assert.h"
#include "common/debug.h"
#include "common/polyfill_thread.h"
#include "common/thread.h"
#include "core/debug_state.h"
#include "core/emulator_settings.h"
#include "core/libraries/kernel/process.h"
#include "core/libraries/videoout/driver.h"
#include "core/memory.h"
#include "core/platform.h"
#include "video_core/amdgpu/liverpool.h"
extern "C" void memmap_note_gpu_label(uint64_t addr, uint64_t length);
extern "C" const char* orbis_logs_dir(void);
extern "C" void orbis_ensure_dir(const char* path);
extern "C" void orbis_start_thread_cpu_log(void); // orbis_perf_stats.cpp
#include "orbis_write_log.h"
#include "video_core/amdgpu/pm4_cmds.h"
#include "video_core/renderdoc.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/result_lane.h"
#include "../../../../runtime/cpu_signals.h"

#include "video_core/amdgpu/label_readback.h"
#include "video_core/amdgpu/resource.h"
#include "video_core/amdgpu/pixel_format.h"
#include "video_core/amdgpu/stage_a_prof.h"
#include "common/optimised_pm.h"

namespace Vulkan {
extern std::atomic<u64> g_presented_frames; // vk_presenter.cpp (ORBIS_TRACE_PM4_DRAWS)
}

namespace AmdGpu {

// ORBIS_STAGEA_PROFILE=1: prints Stage A (GPU command thread) timing every 10 s (stage_a_prof.h).
static u64 stage_a_packets = 0;
static void PrintStageAProfile() {
    if (!StageAProf::On()) {
        return;
    }
    using clock = std::chrono::steady_clock;
    static clock::time_point window_start = clock::now();
    static u64 tsc_start = __rdtsc();
    static u64 frames_start = Vulkan::g_presented_frames.load(std::memory_order_relaxed);
    static u64 packets_start = 0;
    const double secs = std::chrono::duration<double>(clock::now() - window_start).count();
    if (secs < 10.0) {
        return;
    }
    StageAProf::Enter(StageAProf::current); // book the step in progress
    const u64 tsc_now = __rdtsc();
    const double cyc_per_us = double(tsc_now - tsc_start) / (secs * 1e6);
    const u64 frames_now = Vulkan::g_presented_frames.load(std::memory_order_relaxed);
    const double frames = double(frames_now - frames_start);
    const double draws = double(StageAProf::draws), dispatches = double(StageAProf::dispatches);
    const double packets = double(stage_a_packets - packets_start);
    u64 busy = 0;
    for (u32 p = 0; p < StageAProf::NumPhases; ++p) {
        if (p != StageAProf::Idle) {
            busy += StageAProf::cycles[p];
        }
    }
    std::printf("Stage A step profile (%.0f s, %.0f frames, %.1f FPS): %.0f draws + %.0f dispatches "
                "per frame, %.0f PM4 packets per frame; busy %.1f%% of the window\n",
                secs, frames, frames / secs, frames ? draws / frames : 0.0,
                frames ? dispatches / frames : 0.0, frames ? packets / frames : 0.0,
                100.0 * double(busy) / (secs * 1e6 * cyc_per_us));
    std::printf("  %-36s %12s %14s %12s %12s %8s\n", "step", "us/draw", "us/dispatch", "ms/frame",
                "ms/second", "% busy");
    for (u32 p = 0; p < StageAProf::NumPhases; ++p) {
        const double us = double(StageAProf::cycles[p]) / cyc_per_us;
        const bool draw_step = p >= StageAProf::DrawSelect && p <= StageAProf::DrawRing;
        const bool dispatch_step = p >= StageAProf::DispatchSelect;
        char per_draw[16] = "-", per_dispatch[16] = "-";
        if (draw_step && draws) {
            std::snprintf(per_draw, sizeof(per_draw), "%.2f", us / draws);
        }
        if (dispatch_step && dispatches) {
            std::snprintf(per_dispatch, sizeof(per_dispatch), "%.2f", us / dispatches);
        }
        if (!draw_step && !dispatch_step && p != StageAProf::Idle && (draws + dispatches)) {
            // shared steps: per draw-or-dispatch
            std::snprintf(per_draw, sizeof(per_draw), "%.2f*", us / (draws + dispatches));
        }
        char pct[16] = "-";
        if (p != StageAProf::Idle) {
            std::snprintf(pct, sizeof(pct), "%.1f",
                          100.0 * double(StageAProf::cycles[p]) / double(busy ? busy : 1));
        }
        std::printf("  %-36s %12s %14s %12.2f %12.1f %8s\n", StageAProf::kNames[p], per_draw,
                    per_dispatch, frames ? us / 1000.0 / frames : 0.0, us / 1000.0 / secs, pct);
    }
    std::printf("  (* shared step: per draw or dispatch)\n");
    std::fflush(stdout);
    StageAProf::cycles.fill(0);
    StageAProf::draws = StageAProf::dispatches = 0;
    window_start = clock::now();
    tsc_start = __rdtsc();
    frames_start = frames_now;
    packets_start = stage_a_packets;
}

LabelReadbackTable& GetLabelReadbackTable() {
    static LabelReadbackTable table;
    return table;
}
LabelReadbackStats& GetLabelReadbackStats() {
    static LabelReadbackStats stats;
    return stats;
}
LabelGatedWriteRing& GetLabelGatedWriteRing() {
    static LabelGatedWriteRing ring;
    return ring;
}
void DumpLabelGatingCrashContext(uint64_t check_addr, uint64_t check_size) {
    static std::atomic<bool> s_dumped{false};
    if (s_dumped.exchange(true)) {
        return;
    }
    std::fflush(stdout);
    const auto& stats = GetLabelReadbackStats();
    const char* status_str = IsLabelGatedReadbacksEnabled() ? "on" : "off";
    std::fprintf(stderr, "Label gating: %s; held %llu; matched %llu, applied %llu, stale skipped %llu, pending at submit-done %llu\n",
                 status_str,
                 (unsigned long long)stats.gated_held.load(std::memory_order_relaxed),
                 (unsigned long long)stats.total_matched.load(std::memory_order_relaxed),
                 (unsigned long long)stats.total_applied.load(std::memory_order_relaxed),
                 (unsigned long long)stats.total_stale_skipped.load(std::memory_order_relaxed),
                 (unsigned long long)stats.total_pending_at_submit_done.load(std::memory_order_relaxed));
    GetLabelGatedWriteRing().DumpNewestFirst(check_addr, check_size);
    std::fflush(stderr);
}

// orbisport (2026-10-31): ORBIS_FLUSH_AT_LABELS=1 submits the recorded GPU work right after each
// end-of-pipe / release label. The label reaches guest memory when the command is processed, before
// the GPU has run the work it guards; inFamous waits on such a label (eboot+0x1695e0) and then reads
// the culling result (eboot+0x3f3eff), and that read waited ~6-10 ms for work still unsubmitted.
static bool FlushAtLabels() {
    static const bool on = [] {
        const char* env = std::getenv("ORBIS_FLUSH_AT_LABELS");
        return env && env[0] == '1';
    }();
    return on;
}


static const char* dcb_task_name{"DCB_TASK"};
static const char* ccb_task_name{"CCB_TASK"};

#define MAX_NAMES 56
static_assert(Liverpool::NumComputeRings <= MAX_NAMES);

#define NAME_NUM(z, n, name) BOOST_PP_STRINGIZE(name) BOOST_PP_STRINGIZE(n),
#define NAME_ARRAY(name, num) {BOOST_PP_REPEAT(num, NAME_NUM, name)}

static const char* acb_task_name[] = NAME_ARRAY(ACB_TASK, MAX_NAMES);

#define YIELD(name)                                                                                \
    FIBER_EXIT;                                                                                    \
    co_yield {};                                                                                   \
    FIBER_ENTER(name);

#define YIELD_CE() YIELD(ccb_task_name)
// ORBIS_FRAMES_IN_FLIGHT (Liverpool::WaitFramesRetired): the graphics queue yielded (a memory
// wait, a REWIND not valid yet, a nested buffer): it waits on something, maybe the guest.
static std::atomic<u64> g_gfx_yields{0};
#define YIELD_GFX()                                                                                \
    g_gfx_yields.fetch_add(1, std::memory_order_relaxed);                                          \
    YIELD(dcb_task_name)
#define YIELD_ASC(id) YIELD(acb_task_name[id])

#define RESUME(task, name)                                                                         \
    FIBER_EXIT;                                                                                    \
    task.handle.resume();                                                                          \
    FIBER_ENTER(name);

#define RESUME_CE(task) RESUME(task, ccb_task_name)
#define RESUME_GFX(task) RESUME(task, dcb_task_name)
#define RESUME_ASC(task, id) RESUME(task, acb_task_name[id])

std::array<u8, 48_KB> Liverpool::ConstantEngine::constants_heap;

static std::span<const u32> NextPacket(std::span<const u32> span, size_t offset) {
    if (offset > span.size()) {
        LOG_ERROR(
            Lib_GnmDriver,
            ": packet length exceeds remaining submission size. Packet dword count={}, remaining "
            "submission dwords={}",
            offset, span.size());
        // Return empty subspan so check for next packet bails out
        return {};
    }

    return span.subspan(offset);
}

Liverpool::Liverpool() : guest_markers_enabled{EmulatorSettings.IsVkGuestMarkersEnabled()} {
    num_counter_pairs = Libraries::Kernel::sceKernelIsNeoMode() ? 16 : 8;
    process_thread = std::jthread{std::bind_front(&Liverpool::Process, this)};
}

Liverpool::~Liverpool() {
    process_thread.request_stop();
    process_thread.join();
}

void Liverpool::ProcessCommands() {
    // Called for nearly every PM4 packet: nothing queued must cost one atomic load.
    if (num_commands.load(std::memory_order_acquire) == 0) {
        return;
    }
    // orbisport: ordered commands (SendOrderedCommand) go to the draw recording thread in order
    // with the draws (RunInOrder drains and runs them here when the pipe is off).
    while (true) {
        Common::UniqueFunction<void> callback{};
        {
            std::scoped_lock lk{submit_mutex};
            if (ordered_queue.empty()) {
                break;
            }
            callback = std::move(ordered_queue.front());
            ordered_queue.pop();
            --num_commands;
        }
        if (!rasterizer) {
            callback();
            continue;
        }
        auto* heap = new Common::UniqueFunction<void>(std::move(callback));
        rasterizer->RunInOrder(
            [](Vulkan::Rasterizer&, const u8* data) {
                auto* function = *reinterpret_cast<Common::UniqueFunction<void>* const*>(data);
                (*function)();
                delete function;
            },
            &heap, sizeof(heap));
    }
    bool any = false;
    {
        std::scoped_lock lk{submit_mutex};
        any = !command_queue.empty();
    }
    if (any && rasterizer) {
        rasterizer->DrainDrawPipe(Vulkan::DrawPipe::ReasonCommands); // spartanport: commands touch the caches
    }
    // Process incoming commands with high priority
    while (true) {
        Common::UniqueFunction<void> callback{};
        {
            std::scoped_lock lk{submit_mutex};
            if (command_queue.empty()) {
                break;
            }
            callback = std::move(command_queue.front());
            command_queue.pop();
            --num_commands;
        }
        callback();
    }
}

// ---- orbisport (diagnostic, 2026-10-27): where a frame's time goes between the game and the GPU ----
// inFamous: ~220 ms per frame while the GPU works ~56 ms, our GPU thread is busy ~30% and the game's
// main thread spins on GPU labels. Per graphics submission: queue wait (game submit -> our GPU
// thread starts it), processing (start -> done; "active" = inside resume, the rest suspended),
// game reaction (we finished a submission -> the game's next submit), label lag (an end-of-pipe
// event queued by the GPU thread -> written on stage B), flush (Vulkan submit at SubmitDone).
// One line every 5 s with ORBIS_FRAME_STATS=1.
namespace {
// orbisport: tracking for packets split across consecutive command buffers
static std::atomic<u64> s_split_packets_joined{0};
static std::atomic<u64> s_split_tails_dropped{0};
static std::atomic<u32> s_split_logged_count{0};
static std::atomic<u32> s_split_dropped_logged_count{0};
static std::atomic<u32> s_contiguous_dcb_logged_count{0};
static std::mutex s_submit_threads_mutex;
static std::unordered_set<std::thread::id> s_submit_thread_ids;
static std::thread::id s_last_submit_tid{};
static std::atomic<u64> s_thread_switches{0};

// orbisport (2026-11-10): the WaitRegMem on a display buffer label ("wait until this buffer is
// off screen") drains the draw pipe before it looks at the label: TLOU heavy view, 13-19% of
// stage A's wall time (run 062535, "ProcessGraphics:2394"). The label only changes when a flip
// is presented, so when the test already passes there is nothing to wait for.
// ORBIS_VO_DRAIN_SKIP=1 (experiment): no drain in that case. Counted either way.
static std::atomic<u64> s_vo_waits{0};
static std::atomic<u64> s_vo_satisfied{0};
static std::atomic<u64> s_vo_drain_skipped{0};
static std::atomic<u64> s_vo_drain_ns{0};
static std::atomic<u64> s_vo_wait_ns{0};

// orbisport (2026-11-10): GPU job completions held until their results are copied back
// (ORBIS_GATED_DATA). See RunEventWriteEop.
static std::atomic<u64> s_gate_matched{0};
static std::atomic<u64> s_gate_held{0};
static std::atomic<u64> s_gate_nothing{0};
static std::atomic<u64> s_gate_applied{0};
static std::atomic<u64> s_gate_hold_ns{0};
static std::atomic<u64> s_gate_hold_max_ns{0};

static std::atomic<u64> s_unwritten_dcb_5s{0};
static std::atomic<u32> s_unwritten_dcb_logged{0};
static std::atomic<u64> s_dcb_first_word_diff_5s{0};
static std::atomic<u32> s_dcb_first_word_diff_logged{0};

void ReportSplitPacketStats() {
    static auto last_report = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (now - last_report >= std::chrono::seconds(5)) {
        last_report = now;
        const u64 joined = s_split_packets_joined.exchange(0, std::memory_order_relaxed);
        const u64 dropped = s_split_tails_dropped.exchange(0, std::memory_order_relaxed);
        const u64 switches = s_thread_switches.load(std::memory_order_relaxed);
        size_t thread_count = 0;
        {
            std::scoped_lock t_lock{s_submit_threads_mutex};
            thread_count = s_submit_thread_ids.size();
        }
        const u64 unwritten = s_unwritten_dcb_5s.exchange(0, std::memory_order_relaxed);
        const u64 diff = s_dcb_first_word_diff_5s.exchange(0, std::memory_order_relaxed);
        std::printf("Split packets (5 s): joined %llu, dropped %llu (submit threads: %zu, switches: %llu)\n",
                    static_cast<unsigned long long>(joined),
                    static_cast<unsigned long long>(dropped),
                    thread_count,
                    static_cast<unsigned long long>(switches));
        std::printf("DCBs first dword (5 s): unwritten at submit %llu, changed between submit and parse %llu\n",
                    static_cast<unsigned long long>(unwritten),
                    static_cast<unsigned long long>(diff));
        std::fflush(stdout);
    }
}

bool JoinSplitPacketsEnabled() {
    static const bool on = [] {
        const char* env = std::getenv("ORBIS_JOIN_SPLIT_PACKETS");
        return !env || env[0] != '0';
    }();
    return on;
}

// Returns the length of the PM4 packet in dwords if valid, or 0 if unknown/invalid packet type.
inline size_t GetPm4PacketWords(const PM4Header* header) {
    if (header->type == 2) {
        return 1;
    }
    if (header->type == 3) {
        return header->type3.NumWords() + 1;
    }
    // Type 0 and Type 1 are not valid packets in Liverpool graphics stream.
    return 0;
}

// Find offset where an incomplete packet starts that doesn't fit in the remaining dwords.
// Returns words.size() if all packets are complete.
// Unknown packet types: stop and return words.size() (do not treat the rest as a tail).
size_t FindIncompletePacketOffset(std::span<const u32> words) {
    size_t at = 0;
    while (at < words.size()) {
        const auto* header = reinterpret_cast<const PM4Header*>(words.data() + at);
        const size_t packet_size = GetPm4PacketWords(header);
        if (packet_size == 0) {
            // Unknown or unsupported packet type: stop and return words.size()
            // (do not treat the rest as a tail).
            return words.size();
        }
        if (at + packet_size > words.size()) {
            return at;
        }
        at += packet_size;
    }
    return words.size();
}

struct FrameChain {
    using Clock = std::chrono::steady_clock;
    std::mutex mutex;
    std::mutex eop_mutex;
    std::deque<Clock::time_point> submitted;
    std::deque<Clock::time_point> eop_queue;
    Clock::time_point last_end{}, window{Clock::now()};
    u64 submits = 0, started = 0, done = 0, reactions = 0, eops = 0, flushes = 0;
    double wait_ms = 0, process_ms = 0, active_ms = 0, reaction_ms = 0, eop_ms = 0, eop_max = 0,
           flush_ms = 0, flush_max = 0;
    static bool Enabled() {
        static const bool on = [] {
            const char* env = std::getenv("ORBIS_FRAME_STATS");
            return env && env[0] == '1';
        }();
        return on;
    }
    static double Ms(Clock::duration d) {
        return std::chrono::duration<double, std::milli>(d).count();
    }
};
FrameChain frame_chain;

void ChainSubmit() {
    if (!FrameChain::Enabled()) {
        return;
    }
    const auto now = FrameChain::Clock::now();
    std::scoped_lock lock{frame_chain.mutex};
    frame_chain.submitted.push_back(now);
    ++frame_chain.submits;
    if (frame_chain.last_end != FrameChain::Clock::time_point{} && now > frame_chain.last_end) {
        frame_chain.reaction_ms += FrameChain::Ms(now - frame_chain.last_end);
        ++frame_chain.reactions;
        frame_chain.last_end = {};
    }
}

void ChainStart(FrameChain::Clock::time_point now) {
    if (!FrameChain::Enabled()) {
        return;
    }
    std::scoped_lock lock{frame_chain.mutex};
    if (!frame_chain.submitted.empty()) {
        frame_chain.wait_ms += FrameChain::Ms(now - frame_chain.submitted.front());
        frame_chain.submitted.pop_front();
        ++frame_chain.started;
    }
}

void ChainEnd(FrameChain::Clock::time_point start, FrameChain::Clock::time_point now, double active_ms) {
    if (!FrameChain::Enabled()) {
        return;
    }
    std::scoped_lock lock{frame_chain.mutex};
    frame_chain.process_ms += FrameChain::Ms(now - start);
    frame_chain.active_ms += active_ms;
    ++frame_chain.done;
    frame_chain.last_end = now;
}

void ChainFlush(double ms) {
    if (!FrameChain::Enabled()) {
        return;
    }
    std::scoped_lock lock{frame_chain.mutex};
    frame_chain.flush_ms += ms;
    frame_chain.flush_max = std::max(frame_chain.flush_max, ms);
    ++frame_chain.flushes;
}

void ReportPm4LateWriteStats();

void ChainReport() {
    if (!FrameChain::Enabled()) {
        return;
    }
    const auto now = FrameChain::Clock::now();
    if (now - frame_chain.window < std::chrono::seconds(5)) {
        return;
    }
    std::scoped_lock lock{frame_chain.mutex, frame_chain.eop_mutex};
    auto& c = frame_chain;
    if (now - c.window < std::chrono::seconds(5)) {
        return;
    }
    c.window = now;
    const auto avg = [](double total, u64 n) { return n ? total / double(n) : 0.0; };
    std::printf("Frame chain (5 s): %llu submissions; avg ms: queue wait %.2f, processing %.2f (active "
                "%.2f), game reaction %.2f (%llu); label lag %.2f (max %.2f, %llu); flush %.2f (max "
                "%.2f, %llu)\n",
                (unsigned long long)c.submits, avg(c.wait_ms, c.started), avg(c.process_ms, c.done),
                avg(c.active_ms, c.done), avg(c.reaction_ms, c.reactions),
                (unsigned long long)c.reactions, avg(c.eop_ms, c.eops), c.eop_max,
                (unsigned long long)c.eops, avg(c.flush_ms, c.flushes), c.flush_max,
                (unsigned long long)c.flushes);
    {
        const u64 vo = s_vo_waits.exchange(0, std::memory_order_relaxed);
        const u64 sat = s_vo_satisfied.exchange(0, std::memory_order_relaxed);
        const u64 skipped = s_vo_drain_skipped.exchange(0, std::memory_order_relaxed);
        const double drain_ms = double(s_vo_drain_ns.exchange(0, std::memory_order_relaxed)) / 1e6;
        const double wait_ms = double(s_vo_wait_ns.exchange(0, std::memory_order_relaxed)) / 1e6;
        std::printf("Display label waits (5 s): %llu, %llu already satisfied on arrival; drains "
                    "%.1f ms in total (%llu skipped), label waits after it %.1f ms\n",
                    (unsigned long long)vo, (unsigned long long)sat, drain_ms,
                    (unsigned long long)skipped, wait_ms);
        const u64 g_matched = s_gate_matched.exchange(0, std::memory_order_relaxed);
        if (g_matched) {
            const u64 g_held = s_gate_held.exchange(0, std::memory_order_relaxed);
            const u64 g_applied = s_gate_applied.exchange(0, std::memory_order_relaxed);
            const double g_ms = double(s_gate_hold_ns.exchange(0, std::memory_order_relaxed)) / 1e6;
            const double g_max = double(s_gate_hold_max_ns.exchange(0, std::memory_order_relaxed)) / 1e6;
            std::printf("Gated job completions (5 s): %llu matched, %llu held for a copy-back, %llu "
                        "with nothing to copy; %llu released, hold avg %.2f ms, max %.2f\n",
                        (unsigned long long)g_matched, (unsigned long long)g_held,
                        (unsigned long long)s_gate_nothing.exchange(0, std::memory_order_relaxed),
                        (unsigned long long)g_applied, g_applied ? g_ms / double(g_applied) : 0.0,
                        g_max);
        }
    }
    std::fflush(stdout);
    c.submits = c.started = c.done = c.reactions = c.eops = c.flushes = 0;
    c.wait_ms = c.process_ms = c.active_ms = c.reaction_ms = c.eop_ms = c.eop_max = c.flush_ms =
        c.flush_max = 0;

    static const bool label_gated_readbacks = [] {
        const char* env = std::getenv("ORBIS_LABEL_GATED_READBACKS");
        return env && env[0] == '1';
    }();
    if (label_gated_readbacks) {
        GetLabelReadbackStats().ReportAndReset();
    }
    ReportSplitPacketStats();
    ReportPm4LateWriteStats();
}
} // namespace

void Liverpool::Process(std::stop_token stoken) {
    Common::SetCurrentThreadName("shadPS4:GpuCommandProcessor");
#ifndef _WIN32
    if (clockid_t clock; pthread_getcpuclockid(pthread_self(), &clock) == 0) {
        OrbisStats::gpu_thread_clock.store(static_cast<int>(clock));
    }
#else
    OrbisStats::gpu_thread_id.store(GetCurrentThreadId());
    orbis_start_thread_cpu_log(); // orbisport 2026-11-07: "Thread CPU (5 s ...)" log line
    // orbisport: elevated thread priority keeps the GPU command thread from being preempted on
    // mid-range CPUs. ORBIS_GPU_THREAD_PRIO=0 disables it.
    static const bool gpu_prio = [] {
        const char* env = std::getenv("ORBIS_GPU_THREAD_PRIO");
        return !env || env[0] != '0';
    }();
    if (gpu_prio) {
        Common::SetCurrentThreadPriority(Common::ThreadPriority::High);
        static bool printed = false;
        if (!printed) {
            std::printf("GPU: command thread priority above normal (ORBIS_GPU_THREAD_PRIO=0 turns it off)\n");
            std::fflush(stdout);
            printed = true;
        }
    }
#endif
    gpu_id = std::this_thread::get_id();
    StageAProf::on_thread = true;
#if defined(__linux__) || defined(_WIN32)
    gpu_tid = gettid();
#endif

    while (!stoken.stop_requested()) {
        {
            StageAProf::Enter(StageAProf::Idle);
            const auto idle_start = OrbisStats::enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            std::unique_lock lk{submit_mutex};
            while (!stoken.stop_requested() && !num_commands && !num_submits && !submit_done) {
                if (rasterizer && rasterizer->GetBufferCache().HasPrefetches()) {
                    submit_cv.wait_for(lk, std::chrono::microseconds(250));
                    if (rasterizer) {
                        rasterizer->PollReadbackPrefetches();
                    }
                } else {
                    Common::CondvarWait(submit_cv, lk, stoken,
                                        [this] { return num_commands || num_submits || submit_done; });
                    break;
                }
            }
            if (OrbisStats::enabled) OrbisStats::gpu_idle_ns.fetch_add(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - idle_start).count(),
                std::memory_order_relaxed);
            StageAProf::Enter(StageAProf::Decode);
            PrintStageAProfile();
        }
        if (stoken.stop_requested()) {
            break;
        }

        // orbisport (2026-11-06): RenderDoc captures run Present -> Present (vk_presenter.cpp).
        // Ending at SubmitDone missed everything the draw pipe records later (TLOU capture of
        // 02:56: 12 actions, the present only). ORBIS_RENDERDOC_SUBMIT_SCOPE=1: the old scope.
        static const bool rdoc_submit_scope = [] {
            const char* env = std::getenv("ORBIS_RENDERDOC_SUBMIT_SCOPE");
            return env && env[0] == '1';
        }();
        if (rdoc_submit_scope) {
            VideoCore::StartCapture();
        }

        curr_qid = -1;

        while (num_submits || num_commands) {
            ProcessCommands();

            curr_qid = (curr_qid + 1) % num_mapped_queues;

            auto& queue = mapped_queues[curr_qid];

            Task::Handle task{};
            {
                std::scoped_lock lock{queue.m_access};
                if (queue.submits.empty()) {
                    continue;
                }
                task = queue.submits.front();
            }
            // orbisport (frame chain): graphics submissions only, timed from their first resume.
            static Task::Handle chain_task{};
            static FrameChain::Clock::time_point chain_start{};
            static double chain_active_ms = 0;
            const bool chained = FrameChain::Enabled() && curr_qid == GfxQueueId;
            const auto resume_start = chained ? FrameChain::Clock::now() : FrameChain::Clock::time_point{};
            if (chained && task != chain_task) {
                chain_task = task;
                chain_start = resume_start;
                chain_active_ms = 0;
                ChainStart(resume_start);
            }
            task.resume();
            if (chained) {
                const auto resume_end = FrameChain::Clock::now();
                chain_active_ms += FrameChain::Ms(resume_end - resume_start);
                if (task.done()) {
                    ChainEnd(chain_start, resume_end, chain_active_ms);
                    chain_task = {};
                }
                ChainReport();
            }

            if (task.done()) {
                task.destroy();
                if (curr_qid == GfxQueueId) {
                    gfx_submits_done.fetch_add(1, std::memory_order_release);
                    RetireDecodedFrames();
                }
                // orbisport: let the GPU start on this submission's work now (ORBIS_FLUSH_PER_SUBMIT).
                static const bool flush_per_submit = [] {
                    const char* env = std::getenv("ORBIS_FLUSH_PER_SUBMIT");
                    return env && env[0] == '1';
                }();
                // Or batched by work: once N draws were recorded since the last flush
                // (ORBIS_FLUSH_EVERY_DRAWS=N): the GPU starts early without a submit per buffer.
                static const u64 flush_every = [] {
                    const char* env = std::getenv("ORBIS_FLUSH_EVERY_DRAWS");
                    return env ? std::strtoull(env, nullptr, 10) : 0ull;
                }();
                static u64 draws_at_flush = 0;
                if (rasterizer && curr_qid == GfxQueueId) {
                    rasterizer->PollReadbackPrefetches(); // orbisport: finished prefetches
                    const u64 draws = OrbisStats::draws.load(std::memory_order_relaxed);
                    if (flush_per_submit || (flush_every && draws - draws_at_flush >= flush_every)) {
                        rasterizer->FlushInOrder();
                        draws_at_flush = draws;
                    }
                }

                std::scoped_lock lock{queue.m_access};
                queue.submits.pop();

                --num_submits;
                OrbisStats::sync_guest_submits.fetch_add(1, std::memory_order_relaxed);
                std::scoped_lock lock2{submit_mutex};
                submit_cv.notify_all();
            }
        }

        if (submit_done) {
            if (rdoc_submit_scope) {
                VideoCore::EndCapture();
            }
            if (rasterizer) {
                const auto flush_start = std::chrono::steady_clock::now();
                rasterizer->OnSubmit();
                rasterizer->Flush();
                static const bool label_gated_readbacks_submit = [] {
                    const char* env = std::getenv("ORBIS_LABEL_GATED_READBACKS");
                    return env && env[0] == '1';
                }();
                if (label_gated_readbacks_submit) {
                    u32 settled = rasterizer->GetBufferCache().SettleGatedReadbacks();
                    if (settled > 0) {
                        GetLabelReadbackStats().pending_at_submit_done.fetch_add(settled, std::memory_order_relaxed);
                        GetLabelReadbackStats().total_pending_at_submit_done.fetch_add(settled, std::memory_order_relaxed);
                    }
                }
                if (FrameChain::Enabled()) {
                    ChainFlush(std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - flush_start)
                                   .count());
                }
            }
            submit_done = false;
        }
        // ORBIS_FRAMES_IN_FLIGHT: a frame whose last graphics submission was decoded before its
        // sceGnmSubmitDone. After submit_done is cleared: a SubmitDone that set it before has
        // queued its frame end already, a later one wakes this thread again.
        RetireDecodedFrames();

        static const bool label_gated_readbacks = [] {
            const char* env = std::getenv("ORBIS_LABEL_GATED_READBACKS");
            return env && env[0] == '1';
        }();
        if (label_gated_readbacks && !FrameChain::Enabled()) {
            GetLabelReadbackStats().MaybeReport();
        }

        // spartanport: the guest takes GPU idle (sceGnmSubmitDone) as its work being done and frees
        // the objects that hold its fence labels. The labels must be written before: the draw
        // recording thread and the fences it deferred to the Vulkan recording thread
        // (RecorderFences). Else a late fence write lands in freed memory (a corrupted guest
        // heap free list after minutes of play).
        // The same holds when sceGnmSubmitDone finds the GPU idle and does not block at all:
        // decoded (num_submits 0) is not done until then (work_retired).
        if (rasterizer) {
            rasterizer->DrainDrawPipe(Vulkan::DrawPipe::ReasonSubmissionEnd);
            rasterizer->WaitDeferredSignals();
            if (label_gated_readbacks) {
                u32 settled = rasterizer->GetBufferCache().SettleGatedReadbacks();
                if (settled > 0) {
                    GetLabelReadbackStats().pending_at_submit_done.fetch_add(settled, std::memory_order_relaxed);
                    GetLabelReadbackStats().total_pending_at_submit_done.fetch_add(settled, std::memory_order_relaxed);
                }
            }
        }
        {
            std::scoped_lock lk{submit_mutex};
            if (num_submits == 0) {
                work_retired = true;
                submit_cv.notify_all();
            }
        }
        Platform::IrqC::Instance()->Signal(Platform::InterruptId::GpuIdle);
    }
}

// ORBIS_FRAMES_IN_FLIGHT (from ravencaio/tlou-remastered-pc, GPL): frame ends whose graphics
// submissions are all decoded are retired in order with the draw and Vulkan recording threads,
// after their fences (labels do not land in memory the guest has freed).
void Liverpool::RetireDecodedFrames() {
    if (FramesInFlight() == 0) {
        return;
    }
    const u64 decoded = gfx_submits_done.load(std::memory_order_acquire);
    std::unique_lock lk{frame_ends_mutex};
    while (!frame_ends.empty() && frame_ends.front() <= decoded) {
        frame_ends.pop_front();
        struct Retire {
            Liverpool* liverpool;
            u64 frame;
        } retire{this, ++frames_decoded};
        lk.unlock();
        const auto task = [](Vulkan::Rasterizer& rasterizer, const u8* data) {
            Retire r;
            std::memcpy(&r, data, sizeof(r));
            rasterizer.SignalAfterHostCopies([r] { r.liverpool->MarkFrameRetired(r.frame); });
        };
        if (rasterizer) {
            rasterizer->RunInOrder(task, &retire, sizeof(retire)); // runs here without the pipe
        } else {
            MarkFrameRetired(retire.frame);
        }
        lk.lock();
    }
}

void Liverpool::MarkFrameRetired(u64 frame) {
    {
        std::scoped_lock lk{retired_mutex};
        if (frame > frames_retired.load(std::memory_order_relaxed)) {
            frames_retired.store(frame, std::memory_order_release);
        }
    }
    retired_cv.notify_all();
}

void Liverpool::WaitFramesRetired(u64 count) {
    if (FramesRetired() >= count) {
        return;
    }
    // Deadlock guard (theirs): the graphics queue may wait on something the guest writes after
    // this submission (memory, a REWIND's valid bit). The guest goes on when the queue has
    // decoded nothing for 50 ms while it yields, or for 500 ms at all (a long pipeline build
    // inside a draw does not yield). That frame is then as without the wait.
    using Clock = std::chrono::steady_clock;
    static std::atomic<u64> releases{0};
    std::unique_lock lk{retired_mutex};
    const auto start = Clock::now();
    u64 last_decoded = gfx_submits_done.load(std::memory_order_acquire);
    u64 last_yields = g_gfx_yields.load(std::memory_order_relaxed);
    auto progress_since = start, stuck_since = start;
    while (!retired_cv.wait_for(lk, std::chrono::milliseconds{5},
                                [&] { return FramesRetired() >= count; })) {
        const auto now = Clock::now();
        const u64 decoded = gfx_submits_done.load(std::memory_order_acquire);
        const u64 yields = g_gfx_yields.load(std::memory_order_relaxed);
        const bool yielding = yields != last_yields;
        last_yields = yields;
        if (decoded != last_decoded) {
            last_decoded = decoded;
            progress_since = stuck_since = now;
            continue;
        }
        if (!yielding) {
            stuck_since = now;
        }
        const bool release = now - progress_since >= std::chrono::milliseconds{500} ||
                             now - stuck_since >= std::chrono::milliseconds{50};
        if (release) {
            const u64 n = releases.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 20 || n % 1000 == 0) {
                std::printf("Frame wait: released the guest after %.0f ms (frame %llu wanted, %llu "
                            "retired; queue %s) (%llu so far)\n",
                            std::chrono::duration<double, std::milli>(now - start).count(),
                            static_cast<unsigned long long>(count),
                            static_cast<unsigned long long>(FramesRetired()),
                            yielding ? "yielding" : "not yielding",
                            static_cast<unsigned long long>(n));
                std::fflush(stdout);
            }
            return;
        }
    }
}

bool Liverpool::IsGpuIdle() const {
    static const bool use_retired = [] {
        const char* env = std::getenv("ORBIS_WORK_RETIRED");
        return !(env && env[0] == '0');
    }();
    static const bool label_gated = [] {
        const char* env = std::getenv("ORBIS_LABEL_GATED_READBACKS");
        return env && env[0] == '1';
    }();
    if (label_gated && rasterizer && rasterizer->GetBufferCache().HasGatedReadbacks()) {
        return false;
    }
    return num_submits == 0 && (work_retired || !use_retired);
}

namespace {
/// spartanport: packets the GPU command thread handles while the draw recording thread may still
/// work on earlier draws (register state, draws it hands over, nested buffers). Every other
/// packet first waits for that thread to run dry (Rasterizer::DrainDrawPipe).
bool PipelinedOpcode(PM4ItOpcode opcode) {
    switch (opcode) {
    case PM4ItOpcode::Nop:
    case PM4ItOpcode::ContextControl:
    case PM4ItOpcode::ClearState:
    case PM4ItOpcode::SetConfigReg:
    case PM4ItOpcode::SetContextReg:
    case PM4ItOpcode::SetShReg:
    case PM4ItOpcode::SetUconfigReg:
    case PM4ItOpcode::IndexType:
    case PM4ItOpcode::NumInstances:
    case PM4ItOpcode::IndexBase:
    case PM4ItOpcode::IndexBufferSize:
    case PM4ItOpcode::SetBase:
    case PM4ItOpcode::DrawIndex2:
    case PM4ItOpcode::DrawIndexOffset2:
    case PM4ItOpcode::DrawIndexAuto:
    case PM4ItOpcode::IndirectBuffer:
    case PM4ItOpcode::AcquireMem:
    case PM4ItOpcode::PfpSyncMe:
    case PM4ItOpcode::IncrementDeCounter:
    case PM4ItOpcode::WaitOnCeCounter:
    case PM4ItOpcode::EventWrite:     // occlusion results only, no rasterizer state
    case PM4ItOpcode::EventWriteEop:  // runs in order on the recording thread (RunInOrder)
    case PM4ItOpcode::EventWriteEos:
    case PM4ItOpcode::WaitRegMem:     // waits for the recording thread only while unmet
    case PM4ItOpcode::DispatchDirect: // handed over like draws (PipelinedDispatch)
    case PM4ItOpcode::DrawIndirect:   // likewise (PipelinedIndirectDraws; else drains itself)
    case PM4ItOpcode::DrawIndirectMulti:
    case PM4ItOpcode::DrawIndexIndirect:
    case PM4ItOpcode::DrawIndexIndirectMulti:
    case PM4ItOpcode::DrawIndexIndirectCountMulti:
    case PM4ItOpcode::DispatchIndirect:
    case PM4ItOpcode::WriteData:     // run in order on the recording thread (RunInOrder)
    case PM4ItOpcode::DmaData:
    case PM4ItOpcode::SetPredication: // not implemented (ignored): nothing to wait for. God of
                                      // War III sets it around most draws; draining for it was
                                      // ~60% of the GPU thread's time (15-30k drains/s).
        return true;
    default:
        return false;
    }
}
} // namespace

namespace {
void SignalEop(const PM4CmdEventWriteEop& eop, Vulkan::Rasterizer* rasterizer = nullptr) {
    eop.SignalFence(
        [rasterizer](void* address, u64 data, u32 num_bytes) {
            OrbisStats::sync_eop.fetch_add(1, std::memory_order_relaxed);
            memmap_note_gpu_label(reinterpret_cast<uint64_t>(address), num_bytes);
            auto* memory = Core::Memory::Instance();
            OrbisWriteLog::Note(reinterpret_cast<u64>(address), &data, num_bytes, OrbisWriteLog::Fence);
            if (!memory->TryWriteBacking(address, &data, num_bytes)) {
                memcpy(address, &data, num_bytes);
            }
            if (rasterizer) {
                rasterizer->NoteGuestWrite(reinterpret_cast<VAddr>(address), num_bytes, VideoCore::EpochSource::FenceEop);
            }
        },
        [] { Platform::IrqC::Instance()->Signal(Platform::InterruptId::GfxEop); });
}

// orbisport (result lane, ORBIS_RESULT_PRODUCERS): the copy of one producer output back to guest
// memory, recorded right behind the producer (buffers: their GPU-written byte ranges; linear
// images: a download). Null when there is nothing GPU-written to copy.
std::shared_ptr<VideoCore::BufferCache::InFlightReadback> RecordResultCopy(
    Vulkan::Rasterizer& rasterizer, const ResultLane::Output& output) {
    if (!output.image) {
        return rasterizer.GetBufferCache().RecordReadbackForRange(output.addr, output.size);
    }
    auto& tc = rasterizer.GetTextureCache();
    const VideoCore::ImageId image_id = tc.FindImageFromRange(output.addr, output.size, false);
    if (!image_id) {
        return nullptr;
    }
    const auto download = tc.RecordImageDownload(image_id);
    if (!download) {
        return nullptr;
    }
    return rasterizer.GetBufferCache().CreateImageReadback(
        download->guest_address, download->size, download->staging,
        rasterizer.GetScheduler().CurrentTick());
}

// orbisport (result lane): copies the outputs of the result producers recorded since the last
// end-of-pipe label back to guest memory, right behind them on the GPU, applied as soon as each
// copy is done (a CPU read that comes first joins the copy in flight). The label itself is
// written as before: holding it until the copies were in deadlocked Spider-Man (2026-11-28 14:06),
// since the GPU's own command stream waits on some of these labels (WaitRegMem) and the command
// processor spinning there never applied the copies that would release them.
void DeliverProducerResults(Vulkan::Rasterizer& rasterizer) {
    const auto outputs = ResultLane::TakePending();
    if (outputs.empty()) {
        return;
    }
    u32 buffers = 0, images = 0;
    for (const auto& output : outputs) {
        auto copy = RecordResultCopy(rasterizer, output);
        if (!copy) {
            continue;
        }
        ++(output.image ? images : buffers);
        copy->exact_ranges = true;
        rasterizer.GetBufferCache().EnqueuePrefetch(std::move(copy));
    }
    if (buffers || images) {
        ResultLane::NoteDelivered(buffers, images);
        rasterizer.FlushDeferred();
    }
}


// spartanport: end-of-pipe/-shader events run in order with the draws (Rasterizer::RunInOrder: on
// the draw recording thread when the draw pipeline is in use).
void RunEventWriteEop(Vulkan::Rasterizer& rasterizer, const u8* data) {
    const auto eop = *reinterpret_cast<const PM4CmdEventWriteEop*>(data);
    if (FrameChain::Enabled()) {   // orbisport (frame chain): queued by the GPU thread -> run here
        std::scoped_lock lock{frame_chain.eop_mutex};
        if (!frame_chain.eop_queue.empty()) {
            const double ms = FrameChain::Ms(FrameChain::Clock::now() - frame_chain.eop_queue.front());
            frame_chain.eop_queue.pop_front();
            frame_chain.eop_ms += ms;
            frame_chain.eop_max = std::max(frame_chain.eop_max, ms);
            ++frame_chain.eops;
        }
    }
    // orbisport: small GPU-written buffers go back to guest memory at fences.
    rasterizer.FenceWriteback();
    rasterizer.ProcessDownloadImages();
    if (ResultLane::On()) {
        DeliverProducerResults(rasterizer);
    }

    // orbisport (2026-11-10): ORBIS_GATED_DATA=<lo>-<hi> (hex). A GPU job completion (bottom-of-pipe
    // EOP, 64-bit value, with an interrupt) is written only after the bytes the GPU wrote into
    // [lo, hi) are copied back to guest memory. TLOU MeshRayCaster: each ray cast batch has the GPU
    // copy its results into the batch (eboot+0xf7619e..0xf76205), then ends with such an EOP into a
    // job label table slot (0xf76234 -> 0x98ab30 -> 0xbcaf20: event 0x28, data 1, interrupt); the
    // interrupt thread turns the slot into "batch done" and a job thread then reads the results
    // without waiting (0xf76624: [[batch+0xdc8]+0x20] == 0). Our EOP is written when stage B
    // records it, before the GPU has run the casts: in relaxed mode the results read are stale
    // (characters standing in mid-air), and precise mode makes every read wait (~10 FPS).
    // Holding the completion is what the PS4 does: the game polls and goes on until it is done.
    // Only the GPU-written byte ranges in [lo, hi) are copied (RecordReadback), nothing else.
    static const std::pair<u64, u64> gated_data = [] {
        const char* env = std::getenv("ORBIS_GATED_DATA");
        if (!env || !env[0] || (env[0] == '0' && env[1] == 0)) {
            return std::pair<u64, u64>{0, 0};
        }
        char* end = nullptr;
        const u64 lo = std::strtoull(env, &end, 16);
        const u64 hi = (end && *end == '-') ? std::strtoull(end + 1, nullptr, 16) : 0;
        if (hi <= lo) {
            std::printf("GPU: ORBIS_GATED_DATA=%s not understood (want <lo>-<hi> in hex)\n", env);
            std::fflush(stdout);
            return std::pair<u64, u64>{0, 0};
        }
        std::printf("GPU: GPU job completions held until 0x%llx-0x%llx is copied back "
                    "(ORBIS_GATED_DATA)\n", (unsigned long long)lo, (unsigned long long)hi);
        std::fflush(stdout);
        return std::pair<u64, u64>{lo, hi};
    }();
    if (gated_data.second != 0 && eop.event_type.Value() == 40 /* BottomOfPipeTs */ &&
        eop.data_sel.Value() == DataSelect::Data64 &&
        eop.int_sel.Value() != InterruptSelect::None) {
        s_gate_matched.fetch_add(1, std::memory_order_relaxed);
        auto readback = rasterizer.GetBufferCache().RecordReadbackForRange(
            gated_data.first, gated_data.second - gated_data.first);
        if (readback) {
            s_gate_held.fetch_add(1, std::memory_order_relaxed);
            const auto t_held = std::chrono::steady_clock::now();
            readback->t_copy_recorded = t_held;
            readback->t_eop = t_held;
            // No label_addr: that turns on ApplyReadback's Spider-Man label check (a target value
            // 8 bytes before the label), which fails here and drops the copy without releasing
            // the completion (run 070938: the ray cast pool ran out, game assertion).
            readback->exact_ranges = true;
            readback->on_applied = [eop, &rasterizer, t_held] {
                SignalEop(eop, &rasterizer);
                const u64 ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                    std::chrono::steady_clock::now() - t_held)
                                                    .count());
                s_gate_applied.fetch_add(1, std::memory_order_relaxed);
                s_gate_hold_ns.fetch_add(ns, std::memory_order_relaxed);
                u64 prev = s_gate_hold_max_ns.load(std::memory_order_relaxed);
                while (ns > prev &&
                       !s_gate_hold_max_ns.compare_exchange_weak(prev, ns, std::memory_order_relaxed)) {
                }
            };
            rasterizer.GetBufferCache().EnqueuePrefetch(std::move(readback));
            rasterizer.FlushDeferred();
            return;
        }
        s_gate_nothing.fetch_add(1, std::memory_order_relaxed);
    }

    static const bool label_gated_readbacks = [] {
        const char* env = std::getenv("ORBIS_LABEL_GATED_READBACKS");
        return env && env[0] == '1';
    }();

    if (label_gated_readbacks) {
        const uint64_t label_addr = reinterpret_cast<uintptr_t>(eop.Address<void>());
        const uint64_t seq = eop.DataQWord();
        uint64_t dst = 0;
        uint64_t size = 0;
        LabelReadbackKind kind = LabelReadbackKind::LinearBuffer;
        uint32_t t_sharp[8]{};
        if (GetLabelReadbackTable().MatchAndRemove(label_addr, seq, dst, size, kind, t_sharp)) {
            if (kind == LabelReadbackKind::Shadow) {
                // Unified memory shadow result: the GPU's bytes are only in its buffer (the guest
                // page was never locked; the CPU kept reading the previous result). Copy them to
                // staging behind the work recorded so far; once the GPU has run it, write them to
                // the guest destination and then the label, in that order, at the same point an
                // ordinary end-of-pipe label is written (ORBIS_EOP_WAIT_GPU): no later than today.
                auto copy = rasterizer.GetBufferCache().RecordShadowCopy(dst, size);
                if (copy) {
                    auto& scheduler = rasterizer.GetScheduler();
                    const u64 tick = scheduler.CurrentTick();
                    rasterizer.FlushDeferred();
                    scheduler.DeferPriorityOperationAt(
                        [eop, &rasterizer, c = *copy]() mutable {
                            rasterizer.GetBufferCache().ApplyShadowCopy(c);
                            SignalEop(eop, &rasterizer);
                        },
                        tick);
                    GetLabelReadbackStats().total_matched.fetch_add(1, std::memory_order_relaxed);
                    GetLabelReadbackStats().linear_matched.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                goto ungated_path; // no GPU buffer there yet: the guest already has the bytes
            }
            bool is_texture = (kind == LabelReadbackKind::Texture);
            if (is_texture) {
                AmdGpu::Image img;
                std::memcpy(&img, t_sharp, sizeof(img));
                const bool is_linear = (img.tiling_index == 8);
                const bool is_2d = (img.GetType() == AmdGpu::ImageType::Color2D);
                const bool is_1mip = (img.NumLevels() == 1);
                const bool is_1layer = (img.NumLayers() == 1);
                if (!is_linear || !is_2d || !is_1mip || !is_1layer) {
                    GetLabelReadbackStats().texture_skipped.fetch_add(1, std::memory_order_relaxed);
                    GetLabelReadbackStats().total_texture_skipped.fetch_add(1, std::memory_order_relaxed);
                    goto ungated_path;
                }
            }

            const auto t_matched = std::chrono::steady_clock::now();
            std::shared_ptr<VideoCore::BufferCache::InFlightReadback> readback;
            if (is_texture) {
                auto& tc = rasterizer.GetTextureCache();
                VideoCore::ImageId image_id = tc.FindImageFromRange(dst, size, /*ensure_valid=*/false);
                if (image_id) {
                    auto download = tc.RecordImageDownload(image_id);
                    if (download) {
                        const auto t_copy_rec = std::chrono::steady_clock::now();
                        const u64 tick = rasterizer.GetScheduler().CurrentTick();
                        readback = rasterizer.GetBufferCache().CreateImageReadback(
                            download->guest_address, download->size, download->staging, tick);
                        readback->t_copy_recorded = t_copy_rec;
                    }
                }
                if (!readback) {
                    readback = rasterizer.GetBufferCache().RecordReadbackForRange(dst, size);
                    if (readback) {
                        readback->t_copy_recorded = std::chrono::steady_clock::now();
                    }
                }
            } else {
                readback = rasterizer.GetBufferCache().RecordReadbackForRange(dst, size);
                if (readback) {
                    readback->t_copy_recorded = std::chrono::steady_clock::now();
                }
            }

            if (readback) {
                GetLabelReadbackStats().total_matched.fetch_add(1, std::memory_order_relaxed);
                if (is_texture) {
                    GetLabelReadbackStats().texture_matched.fetch_add(1, std::memory_order_relaxed);
                    GetLabelReadbackStats().total_texture_matched.fetch_add(1, std::memory_order_relaxed);
                } else {
                    GetLabelReadbackStats().linear_matched.fetch_add(1, std::memory_order_relaxed);
                    GetLabelReadbackStats().total_linear_matched.fetch_add(1, std::memory_order_relaxed);
                }
                readback->label_addr = label_addr;
                readback->label_seq = seq;
                readback->is_texture = is_texture;
                const auto t_matched = std::chrono::steady_clock::now();
                readback->t_eop = t_matched;
                GetLabelReadbackStats().gated_held.fetch_add(1, std::memory_order_relaxed);
                readback->on_applied = [eop, &rasterizer, t_matched, label_addr, seq, is_texture] {
                    SignalEop(eop, &rasterizer);
                    GetLabelReadbackStats().total_applied.fetch_add(1, std::memory_order_relaxed);
                    if (is_texture) {
                        GetLabelReadbackStats().texture_applied.fetch_add(1, std::memory_order_relaxed);
                        GetLabelReadbackStats().total_texture_applied.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        GetLabelReadbackStats().linear_applied.fetch_add(1, std::memory_order_relaxed);
                        GetLabelReadbackStats().total_linear_applied.fetch_add(1, std::memory_order_relaxed);
                    }
                    GetLabelReadbackStats().gated_held.fetch_sub(1, std::memory_order_relaxed);
                    const auto now = std::chrono::steady_clock::now();
                    const double delay_ms = std::chrono::duration<double, std::milli>(now - t_matched).count();
                    GetLabelReadbackStats().RecordDelay(delay_ms);

                    GatedWriteRecord rec;
                    rec.kind = GatedWriteKind::Label;
                    rec.guest_start = label_addr;
                    rec.guest_end = label_addr + sizeof(uint64_t);
                    rec.label_value = seq;
                    rec.seq = seq;
                    rec.time_since_eop_ms = delay_ms;
                    rec.thread_id = GetCurrentThreadIdCompat();
                    GetCurrentThreadNameCompat(rec.thread_name, sizeof(rec.thread_name));
                    GetLabelGatedWriteRing().Record(rec);
                };
                rasterizer.GetBufferCache().EnqueuePrefetch(std::move(readback));
                rasterizer.FlushDeferred();
                return;
            } else if ([] {
                           // Off by default: chaining the label waits for the GPU thread's prefetch
                           // poll, which can stall downstream game code waiting on that label.
                           // ORBIS_UMM_CHAIN_LABELS=1 enables it.
                           static const bool on = [] {
                               const char* env = std::getenv("ORBIS_UMM_CHAIN_LABELS");
                               return env && env[0] == '1';
                           }();
                           return on;
                       }() &&
                       rasterizer.GetBufferCache().ChainAfterPendingReadback(
                           dst, size, [eop, &rasterizer] { SignalEop(eop, &rasterizer); })) {
                // Unified memory (label treatment): the bytes are already being copied back (the
                // Result Lane queued the copy right behind the compute pass that wrote them), so
                // there was nothing left for a new copy; the label now waits for that copy to land
                // instead of being written at once, preventing game code from reading still-locked pages.
                GetLabelReadbackStats().total_matched.fetch_add(1, std::memory_order_relaxed);
                if (is_texture) {
                    GetLabelReadbackStats().texture_matched.fetch_add(1, std::memory_order_relaxed);
                } else {
                    GetLabelReadbackStats().linear_matched.fetch_add(1, std::memory_order_relaxed);
                }
                rasterizer.FlushDeferred();
                return;
            } else {
                GetLabelReadbackStats().fallback.fetch_add(1, std::memory_order_relaxed);
                GetLabelReadbackStats().total_fallback.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
ungated_path:
    // Guest memory copies on the copy threads precede the fence the guest sees.
    // ORBIS_ASYNC_FENCES=1 writes it once they are done instead of waiting for them; measured
    // slower (79 vs 83 FPS): the guest waits on these fences, and later fences stall it more
    // than the wait costs.
    static const bool async_fences = [] {
        const char* env = std::getenv("ORBIS_ASYNC_FENCES");
        return env && env[0] == '1';
    }();
    // orbisport: ORBIS_EOP_WAIT_GPU=1 writes end-of-pipe labels and raises their interrupts only
    // once the host GPU has executed the work recorded before them, matching console timing.
    // Without it the game sees a frame as done early (at record time) and may reuse that frame's
    // ring memory while the GPU is still reading it (e.g., 2-slot rings freed right after
    // WaitOnContextDone). All EOPs go through the scheduler's priority pending-op queue (FIFO,
    // non-decreasing ticks), so their order is preserved. WriteData / EOS / ReleaseMem labels are
    // not ordered against this queue.
    static const bool eop_wait_gpu = [] {
        const char* env = std::getenv("ORBIS_EOP_WAIT_GPU");
        const bool on = env && env[0] == '1';
        std::printf("GPU: end-of-pipe labels after the host GPU finishes: %s (ORBIS_EOP_WAIT_GPU)\n",
                    on ? "on" : "off");
        std::fflush(stdout);
        return on;
    }();
    // Run 194701 (first version, CurrentTick() taken on the recording thread, no submit) halted at boot:
    // the game's WaitOnContextDone watchdog ("A frame did not complete in 2.00 seconds"). The tick
    // holding the frame was still open and is only submitted when more work comes, which the game
    // sends only after seeing the frame done. So the owner thread (here) takes the tick holding the
    // work so far and, for an EOP that raises an interrupt (the ones the game's handler waits for),
    // submits it at once (FlushDeferred: ordered, no pipeline stall). Non-interrupt EOPs ride on the
    // next submission. FIFO order holds: ticks are taken in packet order on this thread.
    // Run 195059 (interrupt EOPs only submitted) still halted at boot: now every gated EOP submits
    // (ORBIS_EOP_WAIT_GPU_FLUSH=irq for interrupt-only), and a stats line tells where it sticks.
    static const bool flush_all = [] {
        const char* env = std::getenv("ORBIS_EOP_WAIT_GPU_FLUSH");
        return !(env && std::strcmp(env, "irq") == 0);
    }();
    static std::atomic<u64> gated{0}, queued{0}, signalled{0}, max_wait_us{0};
    static std::atomic<s64> last_print{0};
    u64 gate_tick = 0;
    if (eop_wait_gpu) {
        auto& scheduler = rasterizer.GetScheduler();
        gate_tick = scheduler.CurrentTick();
        if (flush_all || eop.int_sel.Value() != InterruptSelect::None) {
            rasterizer.FlushDeferred();
        }
        gated.fetch_add(1, std::memory_order_relaxed);
        // Printed from here too: when nothing gets signalled, the signalling side never prints.
        const s64 now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now().time_since_epoch()).count();
        s64 last = last_print.load(std::memory_order_relaxed);
        if (now_ms - last >= 5000 && last_print.compare_exchange_strong(last, now_ms)) {
            std::printf("EOP wait GPU (5 s, gating side): %llu gated, %llu queued after host copies, %llu signalled, "
                        "max wait %.1f ms, this EOP int_sel %u, gate tick %llu, GPU free up to tick %s\n",
                        (unsigned long long)gated.exchange(0), (unsigned long long)queued.exchange(0),
                        (unsigned long long)signalled.exchange(0), max_wait_us.exchange(0) / 1000.0,
                        (unsigned)eop.int_sel.Value(), (unsigned long long)gate_tick,
                        scheduler.IsFree(gate_tick > 1 ? gate_tick - 1 : 0) ? "gate-1 (yes)" : "below gate-1");
            std::fflush(stdout);
        }
    }
    const auto signal_after_gpu = [eop, &rasterizer, gate_tick] {
        queued.fetch_add(1, std::memory_order_relaxed);
        const auto t0 = std::chrono::steady_clock::now();
        rasterizer.GetScheduler().DeferPriorityOperationAt(
            [eop, &rasterizer, t0, gate_tick] {
                SignalEop(eop, &rasterizer);
                const auto now = std::chrono::steady_clock::now();
                const u64 us = std::chrono::duration_cast<std::chrono::microseconds>(now - t0).count();
                u64 prev = max_wait_us.load(std::memory_order_relaxed);
                while (us > prev && !max_wait_us.compare_exchange_weak(prev, us)) {
                }
                signalled.fetch_add(1, std::memory_order_relaxed);
                const s64 now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
                s64 last = last_print.load(std::memory_order_relaxed);
                if (now_ms - last >= 5000 && last_print.compare_exchange_strong(last, now_ms)) {
                    std::printf("EOP wait GPU (5 s): %llu gated on the recording thread, %llu queued after host copies, "
                                "%llu signalled, max wait %.1f ms, last tick %llu, GPU thread tick %llu\n",
                                (unsigned long long)gated.exchange(0), (unsigned long long)queued.exchange(0),
                                (unsigned long long)signalled.exchange(0), max_wait_us.exchange(0) / 1000.0,
                                (unsigned long long)gate_tick,
                                (unsigned long long)rasterizer.GetScheduler().CurrentTick());
                    std::fflush(stdout);
                }
            },
            gate_tick);
    };
    if (async_fences && !OrbisToggle::Disabled(OrbisToggle::AsyncFences)) {
        OrbisCopy::AfterCopies([eop, &rasterizer] { SignalEop(eop, &rasterizer); });
    } else if (Vulkan::DrawPipe::OnStageB() && !OrbisToggle::Disabled(OrbisToggle::RecorderFences)) {
        // The draw recording thread does not wait: the Vulkan recording thread signals the
        // fence after the copies queued before it.
        if (eop_wait_gpu) {
            rasterizer.SignalAfterHostCopies(signal_after_gpu);
        } else {
            rasterizer.SignalAfterHostCopies([eop, &rasterizer] { SignalEop(eop, &rasterizer); });
        }
    } else {
        // Labels are written in order: not before the ones deferred to the recording thread.
        rasterizer.WaitHostCopies();
        rasterizer.WaitDeferredSignals();
        if (eop_wait_gpu) {
            signal_after_gpu();
        } else {
            SignalEop(eop, &rasterizer);
        }
    }
}

void RunDmaData(Vulkan::Rasterizer& rasterizer, const u8* data) {
    const auto* dma_data = reinterpret_cast<const PM4DmaData*>(data);
    ASSERT(dma_data->command.das == 0);
    if (dma_data->src_sel == DmaDataSrc::Data && dma_data->dst_sel == DmaDataDst::Gds) {
        rasterizer.FillBuffer(dma_data->dst_addr_lo, dma_data->NumBytes(),
                               dma_data->data, true);
    } else if ((dma_data->src_sel == DmaDataSrc::Memory ||
                dma_data->src_sel == DmaDataSrc::MemoryUsingL2) &&
               dma_data->dst_sel == DmaDataDst::Gds) {
        rasterizer.CopyBuffer(dma_data->dst_addr_lo, dma_data->SrcAddress<VAddr>(),
                               dma_data->NumBytes(), true, false);
    } else if (dma_data->src_sel == DmaDataSrc::Data &&
               (dma_data->dst_sel == DmaDataDst::Memory ||
                dma_data->dst_sel == DmaDataDst::MemoryUsingL2)) {
        rasterizer.FillBuffer(dma_data->DstAddress<VAddr>(), dma_data->NumBytes(),
                               dma_data->data, false);
    } else if (dma_data->src_sel == DmaDataSrc::Gds &&
               (dma_data->dst_sel == DmaDataDst::Memory ||
                dma_data->dst_sel == DmaDataDst::MemoryUsingL2)) {
        rasterizer.CopyBuffer(dma_data->DstAddress<VAddr>(), dma_data->src_addr_lo,
                               dma_data->NumBytes(), false, true);
    } else if ((dma_data->src_sel == DmaDataSrc::Memory ||
                dma_data->src_sel == DmaDataSrc::MemoryUsingL2) &&
               (dma_data->dst_sel == DmaDataDst::Memory ||
                dma_data->dst_sel == DmaDataDst::MemoryUsingL2)) {
        rasterizer.CopyBuffer(dma_data->DstAddress<VAddr>(),
                               dma_data->SrcAddress<VAddr>(), dma_data->NumBytes(),
                               false, false);
    } else {
        UNREACHABLE_MSG("WriteData src_sel = {}, dst_sel = {}", u32(dma_data->src_sel),
                        u32(dma_data->dst_sel));
    }
}

void SignalFlip(Vulkan::Rasterizer& rasterizer, const u8*) {
    rasterizer.WaitDeferredSignals();
    Platform::IrqC::Instance()->Signal(Platform::InterruptId::GfxFlip);
}

// orbisport (debug): ORBIS_TRACE_PM4_DRAWS=<start s>[,<frames>] (default 60,4): dumps every
// graphics-ring draw packet of <frames> consecutive frames from <start s>, as issued by the game:
// frame, ordinal, kind, VS/PS program addresses, index base/count/offset, instances, indirect args
// address + its 5 dwords (CPU view at parse time) and VS user data (tables / buffers).
template <typename R>
static void TracePm4Draw(const char* kind, const R& regs, VAddr args, u32 offset, u32 index_offset) {
    static const std::pair<int, u32> cfg = [] {
        const char* e = std::getenv("ORBIS_TRACE_PM4_DRAWS");
        if (!e || !*e) {
            return std::pair<int, u32>{-1, 0};
        }
        char* end = nullptr;
        const int s = int(std::strtol(e, &end, 10));
        const u32 n = (end && *end == ',') ? u32(std::strtoul(end + 1, nullptr, 10)) : 4u;
        return std::pair<int, u32>{s, n};
    }();
    if (cfg.first < 0) {
        return;
    }
    static const auto t0 = std::chrono::steady_clock::now();
    if (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(cfg.first)) {
        return;
    }
    static u64 first_frame = ~0ull, last_frame = ~0ull;
    static u32 ordinal = 0;
    const u64 f = Vulkan::g_presented_frames.load(std::memory_order_relaxed);
    if (first_frame == ~0ull) {
        first_frame = f;
    }
    if (f - first_frame >= cfg.second) {
        return;
    }
    if (f != last_frame) {
        last_frame = f;
        ordinal = 0;
    }
    u32 a[5] = {};
    if (args) {
        std::memcpy(a, reinterpret_cast<const void*>(args + offset), sizeof(a));
    }
    const auto& ud = regs.vs_program.user_data;
    std::printf("PM4Draw f%llu #%u %s vs %010llx ps %010llx idx %010llx n %u ioff %u inst %u args %#llx = "
                "%u %u %u %u %u ud %08x %08x %08x %08x %08x %08x %08x %08x\n",
                (unsigned long long)(f - first_frame), ordinal++, kind,
                (unsigned long long)regs.vs_program.address, (unsigned long long)regs.ps_program.address,
                (unsigned long long)regs.index_base_address.template Address<VAddr>(), regs.num_indices,
                index_offset, regs.num_instances.NumInstances(),
                (unsigned long long)(args ? args + offset : 0), a[0], a[1], a[2], a[3], a[4], ud[0],
                ud[1], ud[2], ud[3], ud[4], ud[5], ud[6], ud[7]);
}

void RunWriteData(Vulkan::Rasterizer& rasterizer, const u8* data) {
    const auto* header = reinterpret_cast<const PM4Header*>(data);
    const auto* write_data = reinterpret_cast<const PM4CmdWriteData*>(data);
    if (Vulkan::ArgWritersTraceOn()) {
        Vulkan::ArgWritersCheck("WRITE_DATA", write_data->Address<u64>(),
                                (header->type3.count.Value() - 2) * sizeof(u32),
                                reinterpret_cast<VAddr>(write_data->data), false, -1);
    }
    // Copies deferred to the recording thread, and fences deferred to it (RecorderFences),
    // precede writes the guest sees.
    rasterizer.WaitHostCopies();
    rasterizer.WaitDeferredSignals();
    OrbisWriteLog::Note(write_data->Address<u64>(), write_data->data,
                     (header->type3.count.Value() - 2) * sizeof(u32), OrbisWriteLog::WriteData);
    std::memcpy(write_data->Address<u64*>(), write_data->data,
                (header->type3.count.Value() - 2) * sizeof(u32));
    rasterizer.NoteGuestWrite(write_data->Address<u64>(), (header->type3.count.Value() - 2) * sizeof(u32), VideoCore::EpochSource::WriteData);
 memmap_note_gpu_label(write_data->Address<u64>(), (header->type3.count.Value() - 2) * sizeof(u32));
}

// orbisport (2026-10-30): ZPASS_DONE occlusion counters, written in order on the draw recording
// thread. Written by the GPU command thread, each store into a GPU-tracked result page faulted,
// and its write fault drained the whole draw pipe first (inFamous: ~164 faults / 5 s at ~3.7 ms,
// the OnWriteFault drains were ~10% of the command thread). Stage B handles its faults inline.
struct ZpassWrite {
    u64* results;
    u64 value;
    u32 num_pairs;
};
void RunZpassWrite(Vulkan::Rasterizer& rasterizer, const u8* data) {
    (void)rasterizer;
    const auto& z = *reinterpret_cast<const ZpassWrite*>(data);
    u64* results = z.results;
    for (u32 i = 0; i < z.num_pairs; ++i, results += 2) {
        *results = z.value;
    }
}

void RunEventWriteEos(Vulkan::Rasterizer& rasterizer, const u8* data) {
    const auto& event_eos = *reinterpret_cast<const PM4CmdEventWriteEos*>(data);
    // Copies deferred to the recording thread precede writes the guest sees.
    rasterizer.WaitHostCopies();
    rasterizer.WaitDeferredSignals();
    // orbisport: small GPU-written buffers go back to guest memory at fences.
    rasterizer.FenceWriteback();
    rasterizer.ProcessDownloadImages();

    event_eos.SignalFence([&rasterizer](void* address, u64 value, u32 num_bytes) {
        OrbisStats::sync_eos.fetch_add(1, std::memory_order_relaxed);
        auto* memory = Core::Memory::Instance();
        OrbisWriteLog::Note(reinterpret_cast<u64>(address), &value, num_bytes, OrbisWriteLog::Fence);
        if (!memory->TryWriteBacking(address, &value, num_bytes)) {
            memcpy(address, &value, num_bytes);
        }
        rasterizer.NoteGuestWrite(reinterpret_cast<VAddr>(address), num_bytes, VideoCore::EpochSource::FenceEos);
    });
    if (event_eos.command == PM4CmdEventWriteEos::Command::GdsStore) {
        ASSERT(event_eos.size == 1);
        rasterizer.Finish();
        const u32 value = rasterizer.ReadDataFromGds(event_eos.gds_index);
        static const bool gds_trace = [] {
            const char* e = std::getenv("ORBIS_TRACE_GDS");
            return e && e[0] == '1';
        }();
        static std::atomic<int> lines{0};
        if (gds_trace && lines.fetch_add(1, std::memory_order_relaxed) < 300) {
            std::printf("GDS trace: EVENT_WRITE_EOS GDS store: gds index %u = %u -> %#llx\n",
                        u32(event_eos.gds_index), value,
                        reinterpret_cast<unsigned long long>(event_eos.Address()));
            std::fflush(stdout);
        }
        *event_eos.Address() = value;
    }
}

static bool HasSubsequentReleaseMem(std::span<const u32> rest) {
    while (!rest.empty()) {
        const auto* h = reinterpret_cast<const PM4Header*>(rest.data());
        if (h->type == 2) {
            rest = rest.subspan(1);
            continue;
        }
        if (h->type != 3) {
            break;
        }
        if (h->type3.opcode == PM4ItOpcode::ReleaseMem) {
            const auto* rm = reinterpret_cast<const PM4CmdReleaseMem*>(h);
            if (rm->int_sel.Value() != InterruptSelect::None) {
                return true;
            }
        } else if (h->type3.opcode == PM4ItOpcode::WaitRegMem) {
            // orbisport (2026-11-13): ORBIS_IRQ_COALESCE_ACROSS_WAITS=0: an interrupt is never
            // deferred past a wait (the wait may need the CPU to react to it first). Tried for
            // Ghost of Tsushima's gameplay freeze: no change there, so the old rule stays default.
            static const bool across = [] {
                const char* e = std::getenv("ORBIS_IRQ_COALESCE_ACROSS_WAITS");
                return !e || e[0] != '0';
            }();
            if (!across) {
                return false;
            }
        } else if (h->type3.opcode == PM4ItOpcode::IndirectBuffer) {
            const auto* ib = reinterpret_cast<const PM4CmdIndirectBuffer*>(h);
            if (HasSubsequentReleaseMem({ib->Address<const u32>(), ib->ib_size})) {
                return true;
            }
        }
        const u32 next_dw = h->type3.NumWords() + 1;
        if (next_dw > rest.size()) {
            break;
        }
        rest = rest.subspan(next_dw);
    }
    return false;
}

// orbisport (2026-11-05): an async compute ReleaseMem, run in order with the draws and dispatches
// before it (RunInOrder) instead of draining the draw pipe. TLOU writes one after nearly every
// compute dispatch: ~49,000/s, 245,000 drains per 5 s, stage A waiting ~25% on them.
struct AscReleaseMem {
    PM4CmdReleaseMem packet;
    u32 pipe_id;
    bool signal_irq;
};

void SignalAscReleaseMem(const PM4CmdReleaseMem& release_mem, u32 pipe_id,
                         Vulkan::Rasterizer& rasterizer, bool signal_irq = true) {
    release_mem.SignalFence(
        // As on the GPU command thread (Liverpool::ProcessCompute, ReleaseMem).
        [&rasterizer](void* address, u64 value, u32 num_bytes) {
            OrbisStats::sync_releasemem.fetch_add(1, std::memory_order_relaxed);
            memmap_note_gpu_label(reinterpret_cast<uint64_t>(address), num_bytes);
            const VAddr addr = reinterpret_cast<VAddr>(address);
            OrbisWriteLog::Note(addr, &value, num_bytes, OrbisWriteLog::Fence);
            if (rasterizer.WriteFenceToGpuCopy(addr, value, num_bytes) &&
                Core::Memory::Instance()->TryWriteBacking(address, &value, num_bytes)) {
                rasterizer.NoteGuestWrite(addr, num_bytes, VideoCore::EpochSource::ReleaseMem);
                return;
            }
            std::memcpy(address, &value, num_bytes);
            rasterizer.NoteGuestWrite(addr, num_bytes, VideoCore::EpochSource::ReleaseMem);
        },
        [pipe_id, signal_irq] {
            if (signal_irq) {
                Platform::IrqC::Instance()->Signal(static_cast<Platform::InterruptId>(pipe_id));
            }
        },
        [&rasterizer](VAddr dst, u16 gds_index, u16 num_dwords) {
            rasterizer.CopyBuffer(dst, gds_index, num_dwords * sizeof(u32), false, true);
        });
}

// orbisport (2026-11-13, debug): ORBIS_TRACE_FENCE=<addr>: the stages of an async compute
// RELEASE_MEM to that address (in-order item reached, guest write done).
static bool TraceFenceAddr(u64 address) {
    static const u64 trace = [] {
        const char* e = std::getenv("ORBIS_TRACE_FENCE");
        return e ? std::strtoull(e, nullptr, 16) : 0ull;
    }();
    return trace && address + 16 >= trace && address <= trace + 16;
}

// orbisport (2026-11-14, debug): ORBIS_TRACE_PM4_DST=<hex addr>[,<hex len>]: every DMA_DATA and
// WRITE_DATA (graphics and compute queues) whose destination overlaps that range is logged with its
// fields (first 400). Ghost of Tsushima's menu: an indirect draw's instance count that only the GPU
// writes grew every frame; which packet is meant to reset it?
static void TracePm4Dst(const char* what, u32 queue, u64 dst, u64 bytes, const char* detail) {
    static const std::pair<u64, u64> range = [] {
        const char* e = std::getenv("ORBIS_TRACE_PM4_DST");
        if (!e || !*e) {
            return std::pair<u64, u64>{0, 0};
        }
        char* end = nullptr;
        const u64 addr = std::strtoull(e, &end, 16);
        const u64 len = end && *end == ',' ? std::strtoull(end + 1, nullptr, 16) : 16;
        return std::pair<u64, u64>{addr, len};
    }();
    static std::atomic<int> lines{0};
    if (!range.first || dst + bytes <= range.first || dst >= range.first + range.second ||
        lines.fetch_add(1, std::memory_order_relaxed) >= 400) {
        return;
    }
    std::printf("PM4 dst trace: %s on queue %u: dst %#llx, %llu bytes; %s\n", what, queue,
                static_cast<unsigned long long>(dst), static_cast<unsigned long long>(bytes), detail);
    std::fflush(stdout);
}

static void TraceDmaDataDst(u32 queue, const PM4DmaData* d) {
    // ORBIS_TRACE_GDS=1: every DMA_DATA that reads or writes GDS (first 300).
    static const bool gds = [] {
        const char* e = std::getenv("ORBIS_TRACE_GDS");
        return e && e[0] == '1';
    }();
    if (gds && (d->dst_sel == DmaDataDst::Gds || d->src_sel == DmaDataSrc::Gds)) {
        static std::atomic<int> lines{0};
        if (lines.fetch_add(1, std::memory_order_relaxed) < 300) {
            std::printf("GDS trace: DMA_DATA on queue %u: src_sel %u (%#llx, data %#x) -> dst_sel %u (%#llx), %u bytes\n",
                        queue, u32(d->src_sel),
                        static_cast<unsigned long long>(d->src_sel == DmaDataSrc::Gds
                                                            ? d->src_addr_lo
                                                            : d->SrcAddress<VAddr>()),
                        d->data, u32(d->dst_sel),
                        static_cast<unsigned long long>(d->dst_sel == DmaDataDst::Gds
                                                            ? d->dst_addr_lo
                                                            : d->DstAddress<VAddr>()),
                        d->NumBytes());
            std::fflush(stdout);
        }
    }
    if (d->dst_sel != DmaDataDst::Memory && d->dst_sel != DmaDataDst::MemoryUsingL2) {
        return;
    }
    char detail[160];
    if (d->src_sel == DmaDataSrc::Data) {
        std::snprintf(detail, sizeof(detail), "fill with %#x", d->data);
    } else {
        std::snprintf(detail, sizeof(detail), "copy from %#llx (src_sel %u)",
                      static_cast<unsigned long long>(d->SrcAddress<VAddr>()), u32(d->src_sel));
    }
    TracePm4Dst("DMA_DATA", queue, d->DstAddress<VAddr>(), d->NumBytes(), detail);
}

static void TraceWriteDataDst(u32 queue, const PM4CmdWriteData* w, u32 dwords) {
    char detail[96];
    std::snprintf(detail, sizeof(detail), "data[0] %#x (dst_sel %u)", dwords ? w->data[0] : 0u,
                  u32(w->dst_sel.Value()));
    TracePm4Dst("WRITE_DATA", queue, w->Address<u64>(), u64(dwords) * 4, detail);
}

void RunAscReleaseMem(Vulkan::Rasterizer& rasterizer, const u8* data) {
    alignas(AscReleaseMem) u8 storage[sizeof(AscReleaseMem)];
    std::memcpy(storage, data, sizeof(storage)); // the pipe's bytes may be unaligned
    const AscReleaseMem& rm = *reinterpret_cast<const AscReleaseMem*>(storage);
    if (TraceFenceAddr(rm.packet.Address<u64>())) {
        std::printf("GPU: async RELEASE_MEM -> %#llx: in-order item reached (stage B %d)\n",
                    static_cast<unsigned long long>(rm.packet.Address<u64>()),
                    int(Vulkan::DrawPipe::OnStageB()));
        std::fflush(stdout);
    }
    // The deferred part runs on the Vulkan recording thread or a copy thread: it may only write
    // guest memory and raise the interrupt. Anything that records GPU work (the GPU copy of the
    // label, a GDS copy) happens here, in command order (first run 235034: WriteFenceToGpuCopy
    // from the deferred callback recorded into the scheduler from its own thread and crashed it).
    bool uses_gds = false;
    rm.packet.SignalFence([](void*, u64, u32) {}, [] {},
                          [&uses_gds](VAddr, u16, u16) { uses_gds = true; });
    if (Vulkan::DrawPipe::OnStageB() && !uses_gds &&
        !OrbisToggle::Disabled(OrbisToggle::RecorderFences)) {
        // As RunEventWriteEop: small GPU-written buffers go back to guest memory at fences, and
        // the Vulkan recording thread signals it after the copies queued before it.
        rasterizer.FenceWriteback();
        rasterizer.ProcessDownloadImages();
        // The value into the GPU's copy now, in order (as the GPU thread did before the store).
        rm.packet.SignalFence(
            [&rasterizer](void* address, u64 value, u32 num_bytes) {
                rasterizer.WriteFenceToGpuCopy(reinterpret_cast<VAddr>(address), value, num_bytes);
            },
            [] {}, [](VAddr, u16, u16) {});
        rasterizer.SignalAfterHostCopies([rm, &rasterizer] {
            rm.packet.SignalFence(
                [&rasterizer](void* address, u64 value, u32 num_bytes) {
                    OrbisStats::sync_releasemem.fetch_add(1, std::memory_order_relaxed);
                    memmap_note_gpu_label(reinterpret_cast<uint64_t>(address), num_bytes);
                    const VAddr addr = reinterpret_cast<VAddr>(address);
                    OrbisWriteLog::Note(addr, &value, num_bytes, OrbisWriteLog::Fence);
                    // As SignalEop: through the backing alias (no fault on a protected page).
                    const bool backing =
                        Core::Memory::Instance()->TryWriteBacking(address, &value, num_bytes);
                    if (!backing) {
                        std::memcpy(address, &value, num_bytes);
                    }
                    rasterizer.NoteGuestWrite(addr, num_bytes, VideoCore::EpochSource::ReleaseMem);
                    if (TraceFenceAddr(addr)) {
                        std::printf("GPU: async RELEASE_MEM -> %#llx: guest write of %#llx done (%s)\n",
                                    static_cast<unsigned long long>(addr),
                                    static_cast<unsigned long long>(value),
                                    backing ? "backing" : "direct");
                        std::fflush(stdout);
                    }
                },
                [pipe_id = rm.pipe_id, signal_irq = rm.signal_irq] {
                    if (signal_irq) {
                        Platform::IrqC::Instance()->Signal(static_cast<Platform::InterruptId>(pipe_id));
                    }
                },
                [](VAddr, u16, u16) {});
        });
    } else {
        // The previous order on the GPU command thread (pipe off, or ran here after a drain).
        rasterizer.WaitHostCopies();
        rasterizer.WaitDeferredSignals();
        rasterizer.FenceWriteback();
        rasterizer.ProcessDownloadImages();
        SignalAscReleaseMem(rm.packet, rm.pipe_id, rasterizer, rm.signal_irq);
    }
}
} // namespace

void Liverpool::NotePendingFences(const auto& event) {
    const u64 position = rasterizer->DrawPipeHead();
    while (!pending_fences.empty() && rasterizer->DrawPipeReached(pending_fences.front().position)) {
        pending_fences.pop_front();
    }
    constexpr bool is_eop = requires { event.SignalFence([](void*, u64, u32) {}, [] {}); };
    const auto note = [&](void* address, u64 data, u32 num_bytes) {
        OrbisWriteLog::NoteIntent(reinterpret_cast<u64>(address), &data, num_bytes,
                               is_eop ? OrbisWriteLog::FenceIntent : OrbisWriteLog::EosIntent);
        pending_fences.push_back({reinterpret_cast<VAddr>(address), data, num_bytes, position});
        rasterizer->NotePendingGpuWrite(reinterpret_cast<VAddr>(address), num_bytes);
    };
    if constexpr (requires { event.SignalFence(note, [] {}); }) {
        event.SignalFence(note, [] {});
    } else {
        event.SignalFence(note);
    }
}

/// orbisport (2026-11-05): an async compute ReleaseMem queued on the draw pipe (as
/// NotePendingFences for graphics EOP/EOS): its label counts as pending until the pipe reaches it.
void Liverpool::NotePendingReleaseMem(const PM4CmdReleaseMem& release_mem) {
    const u64 position = rasterizer->DrawPipeHead();
    while (!pending_fences.empty() && rasterizer->DrawPipeReached(pending_fences.front().position)) {
        pending_fences.pop_front();
    }
    release_mem.SignalFence(
        [&](void* address, u64 data, u32 num_bytes) {
            OrbisWriteLog::NoteIntent(reinterpret_cast<u64>(address), &data, num_bytes,
                                        OrbisWriteLog::FenceIntent);
            pending_fences.push_back({reinterpret_cast<VAddr>(address), data, num_bytes, position});
            rasterizer->NotePendingGpuWrite(reinterpret_cast<VAddr>(address), num_bytes);
        },
        [] {}, [](VAddr, u16, u16) {});
}

void Liverpool::NotePendingWrite(const PM4CmdWriteData& write_data, u32 num_bytes) {
    if (num_bytes > sizeof(u64)) {
        return; // labels are small; larger writes are not waited on
    }
    u64 data = 0;
    std::memcpy(&data, write_data.data, num_bytes);
    pending_fences.push_back(
        {write_data.Address<VAddr>(), data, num_bytes, rasterizer->DrawPipeHead()});
}

bool Liverpool::PendingFenceValue(VAddr address, u32& value) {
    for (auto it = pending_fences.rbegin(); it != pending_fences.rend(); ++it) {
        if (rasterizer->DrawPipeReached(it->position)) {
            break; // written already: memory holds it (or a later write)
        }
        if (address >= it->address && address + sizeof(u32) <= it->address + it->num_bytes) {
            u64 data = it->data;
            value = static_cast<u32>(data >> ((address - it->address) * 8));
            return true;
        }
    }
    return false;
}

Liverpool::Task Liverpool::ProcessCeUpdate(std::span<const u32> ccb) {
    FIBER_ENTER(ccb_task_name);

    while (!ccb.empty()) {
        ProcessCommands();

        const auto* header = reinterpret_cast<const PM4Header*>(ccb.data());
        const u32 type = header->type;
        if (type != 3) {
            // No other types of packets were spotted so far
            UNREACHABLE_MSG("Invalid PM4 type {}", type);
        }

        const PM4ItOpcode opcode = header->type3.opcode;
        const auto* it_body = reinterpret_cast<const u32*>(header) + 1;
        switch (opcode) {
        case PM4ItOpcode::Nop: {
            // const auto* nop = reinterpret_cast<const PM4CmdNop*>(header);
            break;
        }
        case PM4ItOpcode::WriteConstRam: {
            const auto* write_const = reinterpret_cast<const PM4WriteConstRam*>(header);
            memcpy(cblock.constants_heap.data() + write_const->Offset(), &write_const->data,
                   write_const->Size());
            break;
        }
        case PM4ItOpcode::DumpConstRam: {
            // spartanport: earlier draws on the recording thread may still read constants here.
            if (rasterizer) {
                rasterizer->DrainDrawPipe(Vulkan::DrawPipe::ReasonConstRam);
            }
            const auto* dump_const = reinterpret_cast<const PM4DumpConstRam*>(header);
            memcpy(dump_const->Address<void*>(),
                   cblock.constants_heap.data() + dump_const->Offset(), dump_const->Size());
            break;
        }
        case PM4ItOpcode::IncrementCeCounter: {
            ++cblock.ce_count;
            break;
        }
        case PM4ItOpcode::WaitOnDeCounterDiff: {
            const auto diff = it_body[0];
            while ((cblock.de_count - cblock.ce_count) >= diff) {
                YIELD_CE();
            }
            break;
        }
        case PM4ItOpcode::IndirectBufferConst: {
            const auto* indirect_buffer = reinterpret_cast<const PM4CmdIndirectBuffer*>(header);
            auto task =
                ProcessCeUpdate({indirect_buffer->Address<const u32>(), indirect_buffer->ib_size});
            RESUME_CE(task);

            while (!task.handle.done()) {
                YIELD_CE();
                RESUME_CE(task);
            }
            break;
        }
        default:
            const u32 count = header->type3.NumWords();
            UNREACHABLE_MSG("Unknown PM4 type 3 opcode {:#x} with count {}",
                            static_cast<u32>(opcode), count);
        }
        ccb = NextPacket(ccb, GetPm4PacketWords(header));
    }

    FIBER_EXIT;
}

// spartanport: graphics-register effects of a type-3 packet. The GPU thread and the draw-preparation
// workers both go through this function, and both fold every register-writing packet into a
// running checksum: equal checksums at a draw mean equal register files.
u64 Liverpool::HashRegisterPacket(u64 checksum, const u32* words, u32 count) {
    for (u32 i = 0; i < count; ++i) {
        checksum = (checksum ^ words[i]) * 0x9E3779B97F4A7C15ull;
        checksum ^= checksum >> 29;
    }
    return checksum;
}

const NonShaderRegMask& GetNonShaderRegMask() {
    static const auto mask = [] {
        NonShaderRegMask m;
        Regs regs{};
        m.MarkField(regs, regs.depth_render_control);
        m.MarkField(regs, regs.depth_render_override);
        m.MarkField(regs, regs.depth_buffer);
        m.MarkField(regs, regs.color_target_mask);
        m.MarkField(regs, regs.color_shader_mask);
        m.MarkField(regs, regs.stencil_control);
        m.MarkField(regs, regs.stencil_ref_front);
        m.MarkField(regs, regs.stencil_ref_back);
        m.MarkField(regs, regs.color_export_format);
        m.MarkField(regs, regs.blend_control);
        m.MarkField(regs, regs.depth_control);
        m.MarkField(regs, regs.depth_shader_control);
        m.MarkField(regs, regs.color_control);
        m.MarkField(regs, regs.clipper_control);
        m.MarkField(regs, regs.polygon_control);
        m.MarkField(regs, regs.stage_enable);
        m.MarkField(regs, regs.ls_hs_config);
        m.MarkField(regs, regs.color_buffers);
        m.MarkField(regs, regs.primitive_type);
        return m;
    }();
    return mask;
}

void Liverpool::ApplyGraphicsRegisterPacket(Regs& regs, const PM4Header* header, u64& checksum,
                                             RegDirty* dirty, bool* non_shader_dirty) {
    const u32 count = header->type3.NumWords();
    const auto* payload = reinterpret_cast<const u32*>(header + 2);
    const auto mark = [&](u32 word, u32 words) {
        if (dirty) {
            dirty->Mark(word, words);
        }
        if (non_shader_dirty && !*non_shader_dirty && GetNonShaderRegMask().Intersects(word, words)) {
            *non_shader_dirty = true;
        }
    };
    const auto mark_field = [&](const auto& field) {
        if (dirty) {
            dirty->MarkField(regs, field);
        }
        if (non_shader_dirty && !*non_shader_dirty) {
            const auto offset = reinterpret_cast<const u8*>(&field) -
                                reinterpret_cast<const u8*>(regs.reg_array.data());
            const u32 word = static_cast<u32>(offset / sizeof(u32));
            const u32 words = static_cast<u32>((sizeof(field) + sizeof(u32) - 1) / sizeof(u32));
            if (GetNonShaderRegMask().Intersects(word, words)) {
                *non_shader_dirty = true;
            }
        }
    };
    switch (header->type3.opcode) {
    case PM4ItOpcode::ClearState:
        regs.SetDefaults();
        if (dirty) {
            dirty->Clear();
            dirty->reset = true;
        }
        if (non_shader_dirty) {
            *non_shader_dirty = true;
        }
        break;
    case PM4ItOpcode::SetConfigReg: {
        const auto* set_data = reinterpret_cast<const PM4CmdSetData*>(header);
        std::memcpy(&regs.reg_array[Regs::ConfigRegWordOffset + set_data->reg_offset], payload,
                    (count - 1) * sizeof(u32));
        mark(Regs::ConfigRegWordOffset + set_data->reg_offset, count - 1);
        break;
    }
    case PM4ItOpcode::SetContextReg: {
        const auto* set_data = reinterpret_cast<const PM4CmdSetData*>(header);
        std::memcpy(&regs.reg_array[Regs::ContextRegWordOffset + set_data->reg_offset], payload,
                    (count - 1) * sizeof(u32));
        mark(Regs::ContextRegWordOffset + set_data->reg_offset, count - 1);
        break;
    }
    case PM4ItOpcode::SetShReg: {
        const auto* set_data = reinterpret_cast<const PM4CmdSetData*>(header);
        // The compute program range goes to the queue's cs_state, not to regs.
        if (!(set_data->reg_offset >= 0x200 &&
              set_data->reg_offset <= (0x200 + sizeof(ComputeProgram) / 4))) {
            std::memcpy(&regs.reg_array[Regs::ShRegWordOffset + set_data->reg_offset], payload,
                        (count - 1) * sizeof(u32));
            mark(Regs::ShRegWordOffset + set_data->reg_offset, count - 1);
        }
        break;
    }
    case PM4ItOpcode::SetUconfigReg: {
        const auto* set_data = reinterpret_cast<const PM4CmdSetData*>(header);
        std::memcpy(&regs.reg_array[Regs::UconfigRegWordOffset + set_data->reg_offset], payload,
                    (count - 1) * sizeof(u32));
        mark(Regs::UconfigRegWordOffset + set_data->reg_offset, count - 1);
        break;
    }
    case PM4ItOpcode::IndexType:
        regs.index_buffer_type.raw = reinterpret_cast<const PM4CmdDrawIndexType*>(header)->raw;
        mark_field(regs.index_buffer_type);
        break;
    case PM4ItOpcode::DrawIndex2: {
        const auto* draw_index = reinterpret_cast<const PM4CmdDrawIndex2*>(header);
        regs.max_index_size = draw_index->max_size;
        regs.index_base_address.base_addr_lo = draw_index->index_base_lo;
        regs.index_base_address.base_addr_hi = draw_index->index_base_hi;
        regs.num_indices = draw_index->index_count;
        mark_field(regs.max_index_size);
        mark_field(regs.index_base_address);
        mark_field(regs.num_indices);
        regs.draw_initiator = draw_index->draw_initiator;
        mark_field(regs.draw_initiator);
        break;
    }
    case PM4ItOpcode::DrawIndexOffset2: {
        const auto* draw_index_off = reinterpret_cast<const PM4CmdDrawIndexOffset2*>(header);
        regs.max_index_size = draw_index_off->max_size;
        regs.num_indices = draw_index_off->index_count;
        regs.draw_initiator = draw_index_off->draw_initiator;
        mark_field(regs.max_index_size);
        mark_field(regs.num_indices);
        mark_field(regs.draw_initiator);
        break;
    }
    case PM4ItOpcode::DrawIndexAuto: {
        const auto* draw_index = reinterpret_cast<const PM4CmdDrawIndexAuto*>(header);
        mark_field(regs.num_indices);
        mark_field(regs.draw_initiator);
        regs.num_indices = draw_index->index_count;
        regs.draw_initiator = draw_index->draw_initiator;
        break;
    }
    case PM4ItOpcode::NumInstances:
        regs.num_instances.num_instances =
            reinterpret_cast<const PM4CmdDrawNumInstances*>(header)->num_instances;
        mark_field(regs.num_instances);
        break;
    case PM4ItOpcode::IndexBase: {
        const auto* index_base = reinterpret_cast<const PM4CmdDrawIndexBase*>(header);
        regs.index_base_address.base_addr_lo = index_base->addr_lo;
        regs.index_base_address.base_addr_hi = index_base->addr_hi;
        mark_field(regs.index_base_address);
        break;
    }
    case PM4ItOpcode::IndexBufferSize:
        regs.num_indices = reinterpret_cast<const PM4CmdDrawIndexBufferSize*>(header)->num_indices;
        mark_field(regs.num_indices);
        break;
    case PM4ItOpcode::EventWrite: {
        const auto* event = reinterpret_cast<const PM4CmdEventWrite*>(header);
        if (event->event_type.Value() != EventType::SoVgtStreamoutFlush) {
            return;
        }
        // TODO: handle proper synchronization, for now signal that update is done immediately
        regs.cp_strmout_cntl.offset_update_done = 1;
        mark_field(regs.cp_strmout_cntl);
        break;
    }
    default:
        return;
    }
    checksum = HashRegisterPacket(checksum, reinterpret_cast<const u32*>(header), count + 1);
}

// spartanport: ORBIS_DCB_STATS=1 — structure of graphics command buffers (read-only scan, printed every
// 5 s): how many buffers, draws per buffer, state set before the first draw. Input for
// processing command buffers on several threads.
namespace {
struct DcbStats {
    u64 buffers[2]{}, with_draws[2]{}, draws[2]{}, dispatches[2]{}, max_draws[2]{};
    u64 clear_first[2]{}, ctx_before[2]{}, sh_before[2]{}, ibs[2]{}, dwords[2]{};
    u64 hist[2][6]{}; // draws per buffer: 0, 1-9, 10-99, 100-499, 500-1999, 2000+
    std::chrono::steady_clock::time_point window = std::chrono::steady_clock::now();
};
DcbStats g_dcb_stats;
int g_dcb_depth;

bool IsDrawOpcode(PM4ItOpcode op) {
    switch (op) {
    case PM4ItOpcode::DrawIndex2:
    case PM4ItOpcode::DrawIndexOffset2:
    case PM4ItOpcode::DrawIndexAuto:
    case PM4ItOpcode::DrawIndirect:
    case PM4ItOpcode::DrawIndirectMulti:
    case PM4ItOpcode::DrawIndexIndirect:
    case PM4ItOpcode::DrawIndexIndirectMulti:
    case PM4ItOpcode::DrawIndexIndirectCountMulti:
        return true;
    default:
        return false;
    }
}

void ScanDcb(std::span<const u32> dcb, int depth) {
    auto& st = g_dcb_stats;
    const int d = depth > 0 ? 1 : 0;
    u64 draws = 0, dispatches = 0, ctx = 0, sh = 0, ibs = 0;
    bool clear_first = false;
    st.dwords[d] += dcb.size();
    for (size_t at = 0; at < dcb.size();) {
        const auto* header = reinterpret_cast<const PM4Header*>(dcb.data() + at);
        if (header->type == 2) {
            ++at;
            continue;
        }
        if (header->type != 3) {
            break;
        }
        const PM4ItOpcode op = header->type3.opcode;
        if (IsDrawOpcode(op)) {
            ++draws;
        } else if (op == PM4ItOpcode::DispatchDirect || op == PM4ItOpcode::DispatchIndirect) {
            ++dispatches;
        } else if (op == PM4ItOpcode::IndirectBuffer) {
            ++ibs;
        } else if (draws == 0) {
            if (op == PM4ItOpcode::ClearState) {
                clear_first = true;
            } else if (op == PM4ItOpcode::SetContextReg) {
                ctx += header->type3.NumWords() - 1;
            } else if (op == PM4ItOpcode::SetShReg) {
                sh += header->type3.NumWords() - 1;
            }
        }
        at += header->type3.NumWords() + 1;
    }
    ++st.buffers[d];
    st.draws[d] += draws;
    st.dispatches[d] += dispatches;
    st.ibs[d] += ibs;
    st.max_draws[d] = std::max(st.max_draws[d], draws);
    if (draws) {
        ++st.with_draws[d];
        st.clear_first[d] += clear_first;
        st.ctx_before[d] += ctx;
        st.sh_before[d] += sh;
    }
    const int bucket = draws == 0 ? 0 : draws < 10 ? 1 : draws < 100 ? 2 : draws < 500 ? 3
                     : draws < 2000 ? 4 : 5;
    ++st.hist[d][bucket];

    const auto now = std::chrono::steady_clock::now();
    const double secs = std::chrono::duration<double>(now - st.window).count();
    if (depth == 0 && secs >= 5.0) {
        for (int k = 0; k < 2; ++k) {
            const double with = std::max<u64>(st.with_draws[k], 1);
            std::printf("DCB stats %s: %.0f buffers/s (%.0f with draws), %.0f draws/s, %.0f "
                        "dispatches/s, max %llu draws in one buffer, %.0f IBs/s, %.0f kdw/s; "
                        "draw buffers: %.0f%% start with ClearState, %.0f ctx + %.0f sh reg "
                        "writes before first draw; draws/buffer hist 0:%llu 1-9:%llu 10-99:%llu "
                        "100-499:%llu 500-1999:%llu 2000+:%llu\n",
                        k ? "indirect" : "submitted", st.buffers[k] / secs, st.with_draws[k] / secs,
                        st.draws[k] / secs, st.dispatches[k] / secs,
                        static_cast<unsigned long long>(st.max_draws[k]), st.ibs[k] / secs,
                        st.dwords[k] / secs / 1000.0, 100.0 * st.clear_first[k] / with,
                        st.ctx_before[k] / with, st.sh_before[k] / with,
                        static_cast<unsigned long long>(st.hist[k][0]),
                        static_cast<unsigned long long>(st.hist[k][1]),
                        static_cast<unsigned long long>(st.hist[k][2]),
                        static_cast<unsigned long long>(st.hist[k][3]),
                        static_cast<unsigned long long>(st.hist[k][4]),
                        static_cast<unsigned long long>(st.hist[k][5]));
        }
        st = DcbStats{};
    }
}
} // namespace

static void ReportPm4ParseError(
    const char* reason,
    const u32* word,
    size_t dw_offset,
    size_t dcb_remaining_dw,
    u64 host_base_addr,
    u64 effective_guest_dcb,
    size_t total_dcb_bytes,
    u64 seq,
    std::chrono::steady_clock::time_point submit_time,
    bool is_nested,
    u64 parent_guest_dcb,
    size_t parent_ib_offset_dw,
    const std::shared_ptr<const GnmSubmitBatchInfo>& batch_info,
    BufferSplitInfo split_info = {})
{
    const u64 guest_cmd_addr = effective_guest_dcb + dw_offset * sizeof(u32);
    double ms_since_submit = 0.0;
    if (submit_time.time_since_epoch().count() != 0) {
        ms_since_submit = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - submit_time).count();
    }

    std::fprintf(stderr, "\n==== GPU PM4 PARSE ERROR: %s ====\n", reason);
    if (is_nested) {
        std::fprintf(stderr, "  Buffer type: nested IB (parent guest: 0x%016llx at offset +%zu dw / +0x%zx bytes)\n",
                     (unsigned long long)parent_guest_dcb, parent_ib_offset_dw, parent_ib_offset_dw * sizeof(u32));
    } else {
        std::fprintf(stderr, "  Buffer type: top-level submission\n");
    }
    std::fprintf(stderr, "  Command buffer guest: 0x%016llx (size %zu bytes / %zu dwords), host: 0x%016llx\n",
                 (unsigned long long)effective_guest_dcb, total_dcb_bytes, total_dcb_bytes / sizeof(u32),
                 (unsigned long long)host_base_addr);
    std::fprintf(stderr, "  Failing dword guest:  0x%016llx (offset +%zu dw / +0x%zx bytes, %zu dw remaining), host: %p\n",
                 (unsigned long long)guest_cmd_addr, dw_offset, dw_offset * sizeof(u32), dcb_remaining_dw,
                 (const void*)word);
    std::fprintf(stderr, "  Submission seq: %llu, submit time: %.2f ms ago\n",
                 (unsigned long long)seq, ms_since_submit);
    std::fprintf(stderr, "  split tail held for this buffer: %s (%zu dw), prepended to this buffer: %s (%zu dw)\n",
                 split_info.tail_held ? "yes" : "no", split_info.tail_held_len,
                 split_info.tail_prepended ? "yes" : "no", split_info.tail_prepended_len);

    // sceGnmSubmitCommandBuffers call details
    if (batch_info) {
        std::fprintf(stderr, "  sceGnmSubmitCommandBuffers call #%llu (%u DCBs):\n",
                     (unsigned long long)batch_info->call_id, batch_info->count);
        for (size_t i = 0; i < batch_info->dcbs.size(); ++i) {
            const auto& b = batch_info->dcbs[i];
            std::fprintf(stderr, "    [%zu] guest: 0x%016llx, size: %u bytes (%u dwords)%s\n",
                         i, (unsigned long long)b.guest_addr, b.size_bytes, b.size_bytes / 4,
                         (b.guest_addr == effective_guest_dcb) ? " (THIS BUFFER)" : "");
        }
    } else {
        std::fprintf(stderr, "  sceGnmSubmitCommandBuffers call: none (internal submission)\n");
    }

    // Whether guest memory now equals host copy and copy timing
    const char* copy_timing_str = is_nested
        ? "parsed directly from guest memory (nested IB)"
        : (EmulatorSettings.IsCopyGpuBuffers() ? "at submit (CopyCmdBuffers)" : "never (parsed directly from guest memory)");

    auto* memory = Core::Memory::Instance();
    u32 cur_guest_val = 0;
    bool ok_guest = memory && memory->TryReadBacking(reinterpret_cast<void*>(guest_cmd_addr), &cur_guest_val, sizeof(u32));
    if (ok_guest && word) {
        const bool match = (cur_guest_val == *word);
        std::fprintf(stderr, "  guest now == parsed copy: %s (guest now: 0x%08x, parsed copy: 0x%08x)\n",
                     match ? "yes" : "no", cur_guest_val, *word);
    } else if (ok_guest) {
        std::fprintf(stderr, "  guest now: 0x%08x (no parsed host copy word)\n", cur_guest_val);
    } else {
        std::fprintf(stderr, "  guest now == parsed copy: unreadable guest memory\n");
    }
    std::fprintf(stderr, "  When copy was taken: %s\n", copy_timing_str);

    // 16 dwords of guest memory BEFORE buffer start
    if (effective_guest_dcb >= 16 * sizeof(u32)) {
        u32 before_buf[16] = {0};
        const u64 before_addr = effective_guest_dcb - 16 * sizeof(u32);
        bool ok_before = memory && memory->TryReadBacking(reinterpret_cast<void*>(before_addr), before_buf, sizeof(before_buf));
        if (ok_before) {
            std::fprintf(stderr, "  16 dwords of guest memory BEFORE buffer start [0x%016llx..0x%016llx):\n    ",
                         (unsigned long long)before_addr, (unsigned long long)effective_guest_dcb);
            for (int i = 0; i < 16; ++i) {
                std::fprintf(stderr, "%08x%c", before_buf[i], (i % 8 == 7) ? '\n' : ' ');
                if (i % 8 == 7 && i < 15) std::fprintf(stderr, "    ");
            }
        } else {
            std::fprintf(stderr, "  16 dwords of guest memory BEFORE buffer start: (unreadable)\n");
        }
    } else {
        std::fprintf(stderr, "  16 dwords of guest memory BEFORE buffer start: (address < 64)\n");
    }

    // 16 dwords of guest memory around failing dword
    {
        u32 around_fail[16] = {0};
        const u64 around_start = (guest_cmd_addr >= 8 * sizeof(u32)) ? (guest_cmd_addr - 8 * sizeof(u32)) : 0;
        bool ok_around = memory && memory->TryReadBacking(reinterpret_cast<void*>(around_start), around_fail, sizeof(around_fail));
        if (ok_around) {
            std::fprintf(stderr, "  16 dwords of guest memory around failing dword [0x%016llx..0x%016llx) (* = failing):\n",
                         (unsigned long long)around_start, (unsigned long long)(around_start + sizeof(around_fail)));
            for (int i = 0; i < 16; i += 8) {
                std::fprintf(stderr, "    0x%016llx:", (unsigned long long)(around_start + i * sizeof(u32)));
                for (int k = i; k < i + 8; ++k) {
                    const u64 dw_addr = around_start + k * sizeof(u32);
                    std::fprintf(stderr, " %s%08x", (dw_addr == guest_cmd_addr) ? "*" : " ", around_fail[k]);
                }
                std::fprintf(stderr, "\n");
            }
        } else {
            std::fprintf(stderr, "  16 dwords of guest memory around failing dword: (unreadable)\n");
        }
    }

    std::fflush(stderr);
    DumpLabelGatingCrashContext(effective_guest_dcb, total_dcb_bytes);
}

namespace {
struct Pm4PacketRecord {
    size_t offset_dw{};
    u32 header_word{};
    u32 packet_words{};
    bool side_effect{};
};

struct Pm4LateWriteStats {
    std::atomic<u64> recovered{0};
    std::atomic<u64> reparsed_earlier{0};
    std::atomic<u64> side_effects_skipped{0};
    std::atomic<u64> unrecoverable{0};
    std::atomic<u64> logged{0};
    std::atomic<s64> last_report_ms{0};
};
Pm4LateWriteStats s_pm4_late_writes;

void ReportPm4LateWriteStats() {
    const u64 rec = s_pm4_late_writes.recovered.load(std::memory_order_relaxed);
    const u64 unrec = s_pm4_late_writes.unrecoverable.load(std::memory_order_relaxed);
    if (!OrbisStats::enabled && !rec && !unrec) {
        return;
    }
    const s64 now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now().time_since_epoch())
                           .count();
    s64 prev = s_pm4_late_writes.last_report_ms.load(std::memory_order_relaxed);
    if (now_ms - prev < 5000 || !s_pm4_late_writes.last_report_ms.compare_exchange_strong(prev, now_ms)) {
        return;
    }
    std::printf("PM4 late writes (5 s): %llu recovered (%llu re-parsed from an earlier header, "
                "%llu side-effecting packets skipped), %llu unrecoverable\n",
                static_cast<unsigned long long>(s_pm4_late_writes.recovered.exchange(0, std::memory_order_relaxed)),
                static_cast<unsigned long long>(s_pm4_late_writes.reparsed_earlier.exchange(0, std::memory_order_relaxed)),
                static_cast<unsigned long long>(s_pm4_late_writes.side_effects_skipped.exchange(0, std::memory_order_relaxed)),
                static_cast<unsigned long long>(s_pm4_late_writes.unrecoverable.exchange(0, std::memory_order_relaxed)));
    std::fflush(stdout);
}

bool IsPm4SideEffecting(PM4ItOpcode op) {
    switch (op) {
    case PM4ItOpcode::Nop:
    case PM4ItOpcode::ContextControl:
    case PM4ItOpcode::ClearState:
    case PM4ItOpcode::SetConfigReg:
    case PM4ItOpcode::SetContextReg:
    case PM4ItOpcode::SetShReg:
    case PM4ItOpcode::SetUconfigReg:
    case PM4ItOpcode::SetQueueReg:
    case PM4ItOpcode::SetPredication:
    case PM4ItOpcode::IndexType:
    case PM4ItOpcode::NumInstances:
    case PM4ItOpcode::IndexBase:
    case PM4ItOpcode::IndexBufferSize:
    case PM4ItOpcode::SetBase:
    case PM4ItOpcode::AcquireMem:
    case PM4ItOpcode::IncrementDeCounter:
    case PM4ItOpcode::WaitOnCeCounter:
    case PM4ItOpcode::PfpSyncMe:
    case PM4ItOpcode::GetLodStats:
    case PM4ItOpcode::Rewind:
        return false;
    default:
        return true;
    }
}

bool IsKnownPm4Opcode(PM4ItOpcode op, bool is_gfx) {
    if (is_gfx) {
        switch (op) {
        case PM4ItOpcode::Nop:
        case PM4ItOpcode::ContextControl:
        case PM4ItOpcode::ClearState:
        case PM4ItOpcode::SetConfigReg:
        case PM4ItOpcode::SetContextReg:
        case PM4ItOpcode::SetShReg:
        case PM4ItOpcode::SetUconfigReg:
        case PM4ItOpcode::SetPredication:
        case PM4ItOpcode::IndexType:
        case PM4ItOpcode::DrawIndex2:
        case PM4ItOpcode::DrawIndexOffset2:
        case PM4ItOpcode::DrawIndexAuto:
        case PM4ItOpcode::DrawIndirect:
        case PM4ItOpcode::DrawIndirectMulti:
        case PM4ItOpcode::DrawIndexIndirect:
        case PM4ItOpcode::DrawIndexIndirectMulti:
        case PM4ItOpcode::DrawIndexIndirectCountMulti:
        case PM4ItOpcode::DispatchDirect:
        case PM4ItOpcode::DispatchIndirect:
        case PM4ItOpcode::NumInstances:
        case PM4ItOpcode::IndexBase:
        case PM4ItOpcode::IndexBufferSize:
        case PM4ItOpcode::SetBase:
        case PM4ItOpcode::EventWrite:
        case PM4ItOpcode::EventWriteEos:
        case PM4ItOpcode::EventWriteEop:
        case PM4ItOpcode::DmaData:
        case PM4ItOpcode::WriteData:
        case PM4ItOpcode::CopyData:
        case PM4ItOpcode::MemSemaphore:
        case PM4ItOpcode::AcquireMem:
        case PM4ItOpcode::Rewind:
        case PM4ItOpcode::WaitRegMem:
        case PM4ItOpcode::IndirectBuffer:
        case PM4ItOpcode::IncrementDeCounter:
        case PM4ItOpcode::WaitOnCeCounter:
        case PM4ItOpcode::PfpSyncMe:
        case PM4ItOpcode::StrmoutBufferUpdate:
        case PM4ItOpcode::GetLodStats:
        case PM4ItOpcode::CondExec:
            return true;
        default:
            return false;
        }
    }
    switch (op) {
    case PM4ItOpcode::Nop:
    case PM4ItOpcode::IndirectBuffer:
    case PM4ItOpcode::DmaData:
    case PM4ItOpcode::AcquireMem:
    case PM4ItOpcode::Rewind:
    case PM4ItOpcode::SetShReg:
    case PM4ItOpcode::SetQueueReg:
    case PM4ItOpcode::DispatchDirect:
    case PM4ItOpcode::DispatchIndirect:
    case PM4ItOpcode::WriteData:
    case PM4ItOpcode::MemSemaphore:
    case PM4ItOpcode::WaitRegMem:
    case PM4ItOpcode::ReleaseMem:
    case PM4ItOpcode::EventWrite:
        return true;
    default:
        return false;
    }
}

struct Pm4HistoryRing {
    static constexpr size_t Capacity = 32;
    std::array<Pm4PacketRecord, Capacity> entries{};
    size_t count = 0;

    void Push(size_t offset_dw, u32 header_word, u32 packet_words, bool side_effect) {
        entries[count % Capacity] = {offset_dw, header_word, packet_words, side_effect};
        ++count;
    }

    size_t Size() const { return std::min(count, Capacity); }

    const Pm4PacketRecord& AtOldest(size_t i) const {
        const size_t n = Size();
        const size_t start = count > Capacity ? count - Capacity : 0;
        return entries[(start + i) % Capacity];
    }

    template <typename ReadDwFn>
    bool FindEarliestChanged(ReadDwFn&& read_dw, size_t& out_offset_dw) const {
        const size_t n = Size();
        for (size_t i = 0; i < n; ++i) {
            const auto& rec = AtOldest(i);
            u32 cur = 0;
            if (read_dw(rec.offset_dw, cur) && cur != rec.header_word) {
                out_offset_dw = rec.offset_dw;
                return true;
            }
        }
        return false;
    }

    template <typename ReadDwFn>
    void DumpLookback(ReadDwFn&& read_dw) const {
        const size_t n = Size();
        std::fprintf(stderr, "  PM4 look-back (%zu recent packets, oldest first):\n", n);
        for (size_t i = 0; i < n; ++i) {
            const auto& rec = AtOldest(i);
            u32 cur = 0;
            const bool ok = read_dw(rec.offset_dw, cur);
            const bool changed = ok && cur != rec.header_word;
            std::fprintf(stderr, "    +%6zu dw: parsed=0x%08x (%u dw%s) guest_now=%s%08x%s\n",
                         rec.offset_dw, rec.header_word, rec.packet_words,
                         rec.side_effect ? ", side-effect" : "",
                         ok ? "0x" : "<unreadable ", ok ? cur : 0,
                         changed ? "  <-- CHANGED" : "");
        }
        std::fflush(stderr);
    }
};

template <typename ReadDwFn>
bool DryWalkPm4(size_t start_off, size_t cur_fail_off, size_t total_dw, bool is_gfx,
                bool allow_split_tail, ReadDwFn&& read_dw) {
    size_t off = start_off;
    size_t packets = 0;
    const size_t min_target = std::min(total_dw, cur_fail_off + 1);
    while (off < total_dw && (off < min_target || packets < 8)) {
        u32 w = 0;
        if (!read_dw(off, w)) {
            return false;
        }
        const auto hdr = std::bit_cast<PM4Header>(w);
        if (hdr.type == 2) {
            ++off;
            ++packets;
            continue;
        }
        if (hdr.type != 3) {
            return false;
        }
        const size_t pw = hdr.type3.NumWords() + 1;
        if (pw > total_dw - off) {
            return allow_split_tail && (total_dw - off) <= 16 && IsKnownPm4Opcode(hdr.type3.opcode, is_gfx);
        }
        if (!IsKnownPm4Opcode(hdr.type3.opcode, is_gfx)) {
            return false;
        }
        off += pw;
        ++packets;
    }
    return true;
}

template <typename ReadDwFn>
bool TryRecoverPm4LateWrite(const Pm4HistoryRing& history, size_t cur_off_dw, size_t total_dw,
                            bool is_gfx, bool allow_split_tail, ReadDwFn&& read_dw,
                            size_t& out_resume_off_dw) {
    static constexpr u32 kWaitStepsUs[] = {0, 0, 0, 0, 50, 100, 200, 400, 800, 1200, 2000};
    for (u32 step_us : kWaitStepsUs) {
        if (step_us == 0) {
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(step_us));
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        size_t cand_off = cur_off_dw;
        const bool earlier_changed = history.FindEarliestChanged(read_dw, cand_off);
        if (!DryWalkPm4(cand_off, cur_off_dw, total_dw, is_gfx, allow_split_tail, read_dw)) {
            continue;
        }
        size_t resume_off = cand_off;
        size_t skipped_se = 0;
        if (earlier_changed) {
            const size_t n = history.Size();
            for (size_t i = 0; i < n; ++i) {
                const auto& rec = history.AtOldest(i);
                if (rec.offset_dw >= cand_off && rec.offset_dw < cur_off_dw && rec.side_effect) {
                    u32 w = 0;
                    if (read_dw(rec.offset_dw, w)) {
                        const auto h = std::bit_cast<PM4Header>(w);
                        const size_t pw = (h.type == 3) ? (h.type3.NumWords() + 1) : rec.packet_words;
                        if (rec.offset_dw + pw > resume_off && rec.offset_dw + pw <= total_dw) {
                            resume_off = rec.offset_dw + pw;
                        }
                    }
                    ++skipped_se;
                }
            }
        }
        s_pm4_late_writes.recovered.fetch_add(1, std::memory_order_relaxed);
        if (earlier_changed) {
            s_pm4_late_writes.reparsed_earlier.fetch_add(1, std::memory_order_relaxed);
        }
        if (skipped_se) {
            s_pm4_late_writes.side_effects_skipped.fetch_add(skipped_se, std::memory_order_relaxed);
        }
        if (s_pm4_late_writes.logged.fetch_add(1, std::memory_order_relaxed) < 20) {
            std::printf("PM4 late write recovered (%s): fail +%zu dw -> resume +%zu dw "
                        "(earlier=%s, skipped_side_effects=%zu)\n",
                        is_gfx ? "gfx" : "compute", cur_off_dw, resume_off,
                        earlier_changed ? "yes" : "no", skipped_se);
            std::fflush(stdout);
        }
        out_resume_off_dw = resume_off;
        return true;
    }
    s_pm4_late_writes.unrecoverable.fetch_add(1, std::memory_order_relaxed);
    return false;
}

bool Pm4LateWriteTestEnabled() {
    static const bool on = [] {
        const char* e = std::getenv("ORBIS_PM4_LATE_WRITE_TEST");
        return e && e[0] == '1';
    }();
    return on;
}

void MaybeInjectPm4LateWriteTest(std::span<const u32> dcb, bool is_nested) {
    if (is_nested || EmulatorSettings.IsCopyGpuBuffers() || !Pm4LateWriteTestEnabled() ||
        dcb.size() < 12) {
        return;
    }
    static std::atomic<u64> calls{0};
    if ((calls.fetch_add(1, std::memory_order_relaxed) % 2000) != 50) {
        return;
    }
    for (size_t off = 0; off + 8 < dcb.size();) {
        const auto h = std::bit_cast<PM4Header>(dcb[off]);
        if (h.type == 2) {
            ++off;
            continue;
        }
        if (h.type != 3) {
            break;
        }
        const size_t pw = h.type3.NumWords() + 1;
        if (pw > dcb.size() - off) {
            break;
        }
        if (h.type3.opcode == PM4ItOpcode::SetShReg && pw >= 3 && off + pw + 2 < dcb.size()) {
            const u32 next_data = dcb[off + pw + 1];
            const u32 next_type = next_data >> 30;
            if (next_type == 0 || next_type == 1) {
                volatile u32* target = const_cast<volatile u32*>(&dcb[off]);
                const u32 orig = dcb[off];
                *target = orig + (1u << 16);
                std::atomic_thread_fence(std::memory_order_release);
                std::printf("PM4 late-write test: injected +1 count at +%zu dw (0x%08x -> 0x%08x, "
                            "next word 0x%08x type %u), restoring in 500 us\n",
                            off, orig, orig + (1u << 16), next_data, next_type);
                std::fflush(stdout);
                std::thread([target, orig]() {
                    std::this_thread::sleep_for(std::chrono::microseconds(500));
                    *target = orig;
                    std::atomic_thread_fence(std::memory_order_release);
                }).detach();
                return;
            }
        }
        off += pw;
    }
}
} // namespace
// orbisport (2026-11-11, ORBIS_DRAW_CENSUS=1, stats only): are the draws the GPU command thread
// executes the game's own, once each? inFamous's heavy spot runs ~13,800 draws per frame. Per
// frame (the game's flip requests), the direct draw packets are counted by the game's address of
// the packet: a total far above the unique count means packets run more than once per frame (our
// side or the game replaying a command buffer; the top repeated addresses are printed), and draws
// with zero indices are counted as empty. Indirect draws are counted apart (their counts are in
// memory). GPU command thread only.
namespace {
bool DrawCensusEnabled() {
    static const bool on = [] {
        const char* env = std::getenv("ORBIS_DRAW_CENSUS");
        const bool enabled = env && (env[0] == '1' || env[0] == '2' || env[0] == '3');
        if (enabled) {
            std::printf("GPU: draw census on (ORBIS_DRAW_CENSUS, stats only)\n");
            std::fflush(stdout);
        }
        return enabled;
    }();
    return on;
}

struct DrawCensus {
    u64 frame = ~0ull;
    std::unordered_map<u64, u32> this_frame; // guest packet address -> runs this frame
    u64 empty_this_frame = 0, indirect_this_frame = 0, zpass_this_frame = 0, predication_this_frame = 0;
    // over the report window
    u64 frames = 0, draws = 0, unique = 0, empty = 0, indirect = 0, repeated_packets = 0;
    u64 zpass = 0, predication = 0;
    std::vector<std::pair<u64, u32>> top; // of the last finished frame
    std::chrono::steady_clock::time_point report = std::chrono::steady_clock::now();
};
DrawCensus draw_census;

void CloseCensusFrame() {
    auto& c = draw_census;
    if (c.frame == ~0ull) {
        return;
    }
    ++c.frames;
    c.unique += c.this_frame.size();
    for (const auto& [addr, runs] : c.this_frame) {
        c.draws += runs;
        c.repeated_packets += runs > 1;
    }
    c.empty += c.empty_this_frame;
    c.indirect += c.indirect_this_frame;
    c.zpass += c.zpass_this_frame;
    c.predication += c.predication_this_frame;
    c.top.assign(c.this_frame.begin(), c.this_frame.end());
    const size_t keep = std::min<size_t>(5, c.top.size());
    std::partial_sort(c.top.begin(), c.top.begin() + keep, c.top.end(),
                      [](const auto& a, const auto& b) { return a.second > b.second; });
    c.top.resize(keep);
    c.this_frame.clear();
    c.empty_this_frame = c.indirect_this_frame = c.zpass_this_frame = c.predication_this_frame = 0;
    const auto now = std::chrono::steady_clock::now();
    if (now - c.report >= std::chrono::seconds(5) && c.frames) {
        c.report = now;
        const double f = double(c.frames);
        std::string top;
        for (const auto& [addr, runs] : c.top) {
            top += fmt::format(" {:#x}x{}", addr, runs);
        }
        std::printf("Draw census (5 s): %llu frames; per frame %.0f direct draws from %.0f unique "
                    "packet addresses (%.2f runs per address, %.0f addresses run more than once), "
                    "%.0f empty (0 indices), %.0f indirect draw packets, %.1f occlusion counter "
                    "samples (ZPASS_DONE dumps), %.1f SET_PREDICATION packets; most-run addresses "
                    "in the last frame:%s\n",
                    static_cast<unsigned long long>(c.frames), c.draws / f, c.unique / f,
                    c.unique ? double(c.draws) / double(c.unique) : 0.0, c.repeated_packets / f,
                    c.empty / f, c.indirect / f, c.zpass / f, c.predication / f, top.c_str());
        std::fflush(stdout);
        c.frames = c.draws = c.unique = c.empty = c.indirect = c.repeated_packets = 0;
        c.zpass = c.predication = 0;
    }
}

void NoteCensusEvent(bool zpass) {
    auto& c = draw_census;
    const u64 frame = OrbisStats::flip_requests.load(std::memory_order_relaxed);
    if (frame != c.frame) {
        CloseCensusFrame();
        c.frame = frame;
    }
    ++(zpass ? c.zpass_this_frame : c.predication_this_frame);
}

void NoteCensusDraw(u64 guest_pc, u32 num_indices, bool indirect) {
    auto& c = draw_census;
    const u64 frame = OrbisStats::flip_requests.load(std::memory_order_relaxed);
    if (frame != c.frame) {
        CloseCensusFrame();
        c.frame = frame;
    }
    if (indirect) {
        ++c.indirect_this_frame;
        return;
    }
    ++c.this_frame[guest_pc];
    c.empty_this_frame += num_indices == 0;
}
// orbisport (2026-11-11, ORBIS_DRAW_CENSUS=2, stats only): frame map. What one frame's direct draws
// are made of: per render pass (first colour target, number of colour targets, depth target), in
// order of first appearance, the draws, the distinct shader pairs and meshes, and the repeats: draws
// whose shaders and mesh (index buffer, first index, count) were already drawn in the same pass of
// this frame (what instancing would merge). GPU command thread only. Printed every 5 s for the
// frame that just ended; passes under 20 draws are summed in one line.
bool FrameMapEnabled() {
    static const bool on = [] {
        const char* env = std::getenv("ORBIS_DRAW_CENSUS");
        return env && env[0] == '2';
    }();
    return on;
}

struct FrameMapPass {
    u64 color = 0, depth = 0;
    u32 targets = 0, width = 0, height = 0, first_draw = 0;
    u64 draws = 0, runs = 0, indices = 0, repeats = 0, back_to_back = 0;
    u64 instanced = 0, instances = 0, small = 0;
    std::unordered_set<u64> shaders, meshes, shader_mesh;
};

struct FrameMapFocusShader {
    u64 vs = 0, ps = 0, vs_hash = 0, ps_hash = 0;
    u64 histogram[6] = {}; // indices <= 6, 24, 96, 384, 1536, more
    u32 first_vs[16] = {}, first_ps[16] = {};
    u64 draws = 0, indices = 0, after_same_shader = 0, contiguous = 0, same_regs = 0, mergeable = 0;
    u32 vs_diff_mask = 0, ps_diff_mask = 0; // which of the 16 per-draw registers ever differed
    u32 blend_raw = 0, depth_raw = 0, primitive = 0, min_indices = ~0u, max_indices = 0;
    std::unordered_set<u64> index_buffers;
};

struct FrameMap {
    // the largest pass of the frame before: its draws by shader pair
    u64 focus_key = 0;
    std::unordered_map<u64, FrameMapFocusShader> focus;
    u64 focus_prev_shader = 0, focus_prev_base = 0, focus_prev_end = 0;
    u32 focus_prev_vs[16] = {}, focus_prev_ps[16] = {};
    u64 frame = ~0ull;
    std::vector<FrameMapPass> passes;
    std::unordered_map<u64, u32> index;
    u64 last_pass_key = ~0ull, last_draw_key = 0;
    u32 draw_no = 0;
    std::chrono::steady_clock::time_point report = std::chrono::steady_clock::now();
};
FrameMap frame_map;

u64 FrameMapMix(u64 a, u64 b) {
    a ^= b + 0x9E3779B97F4A7C15ull + (a << 6) + (a >> 2);
    return a * 0xBF58476D1CE4E5B9ull;
}

void CloseFrameMap() {
    auto& m = frame_map;
    const auto now = std::chrono::steady_clock::now();
    if (m.frame != ~0ull && !m.passes.empty() && now - m.report >= std::chrono::seconds(5)) {
        m.report = now;
        u64 runs = 0, repeats = 0, other_passes = 0, other_draws = 0;
        for (const auto& pass : m.passes) {
            runs += pass.runs;
            repeats += pass.repeats;
        }
        std::printf("Frame map (frame %llu): %u direct draws in %zu passes (%llu target switches), "
                    "%llu repeats of a shader pair + mesh already drawn in the same pass\n",
                    static_cast<unsigned long long>(m.frame), m.draw_no, m.passes.size(),
                    static_cast<unsigned long long>(runs), static_cast<unsigned long long>(repeats));
        u32 n = 0;
        for (const auto& pass : m.passes) {
            ++n;
            if (pass.draws < 20) {
                ++other_passes;
                other_draws += pass.draws;
                continue;
            }
            std::printf("  pass %3u from draw %5u: color %#llx x%u, depth %#llx, %ux%u: %llu draws in "
                        "%llu runs, %.2fM indices, %zu shader pairs, %zu meshes, %llu repeats (%llu "
                        "back to back), %llu instanced (%llu instances), %llu with <= 12 indices\n",
                        n, pass.first_draw, static_cast<unsigned long long>(pass.color), pass.targets,
                        static_cast<unsigned long long>(pass.depth), pass.width, pass.height,
                        static_cast<unsigned long long>(pass.draws),
                        static_cast<unsigned long long>(pass.runs), double(pass.indices) / 1e6,
                        pass.shaders.size(), pass.meshes.size(),
                        static_cast<unsigned long long>(pass.repeats),
                        static_cast<unsigned long long>(pass.back_to_back),
                        static_cast<unsigned long long>(pass.instanced),
                        static_cast<unsigned long long>(pass.instances),
                        static_cast<unsigned long long>(pass.small));
        }
        std::printf("  %llu other passes under 20 draws: %llu draws in all\n",
                    static_cast<unsigned long long>(other_passes),
                    static_cast<unsigned long long>(other_draws));
        std::vector<const FrameMapFocusShader*> order;
        for (const auto& [key, shader] : m.focus) {
            order.push_back(&shader);
        }
        std::sort(order.begin(), order.end(),
                  [](const auto* a, const auto* b) { return a->draws > b->draws; });
        std::printf("  largest pass by shader pair (%zu pairs; 'follows' = the draw before it in the "
                    "pass used the same pair; 'contiguous' = and its indices start where that draw's "
                    "ended in the same index buffer; 'same regs' = and all 32 per-draw shader "
                    "registers are equal; 'mergeable' = contiguous and same regs):\n",
                    order.size());
        for (size_t i = 0; i < order.size() && i < 14; ++i) {
            const auto& f = *order[i];
            if (i == 0) {
                std::string words;
                for (u32 w = 0; w < 16; ++w) {
                    words += fmt::format(" {:08x}", f.first_vs[w]);
                }
                words += " |";
                for (u32 w = 0; w < 16; ++w) {
                    words += fmt::format(" {:08x}", f.first_ps[w]);
                }
                std::printf("    top pair: draws by index count <=6: %llu, <=24: %llu, <=96: %llu, "
                            "<=384: %llu, <=1536: %llu, more: %llu; first draw's registers vs | ps:%s\n",
                            static_cast<unsigned long long>(f.histogram[0]),
                            static_cast<unsigned long long>(f.histogram[1]),
                            static_cast<unsigned long long>(f.histogram[2]),
                            static_cast<unsigned long long>(f.histogram[3]),
                            static_cast<unsigned long long>(f.histogram[4]),
                            static_cast<unsigned long long>(f.histogram[5]), words.c_str());
            }
            std::printf("    hashes vs %#018llx ps %#018llx\n",
                        static_cast<unsigned long long>(f.vs_hash),
                        static_cast<unsigned long long>(f.ps_hash));
            std::printf("    vs %#llx ps %#llx: %llu draws, %llu indices (%u..%u), %zu index buffers, "
                        "follows %llu, contiguous %llu, same regs %llu, mergeable %llu; registers "
                        "that differ vs %#06x ps %#06x; blend %#x depth %#x prim %u\n",
                        static_cast<unsigned long long>(f.vs), static_cast<unsigned long long>(f.ps),
                        static_cast<unsigned long long>(f.draws),
                        static_cast<unsigned long long>(f.indices), f.min_indices, f.max_indices,
                        f.index_buffers.size(), static_cast<unsigned long long>(f.after_same_shader),
                        static_cast<unsigned long long>(f.contiguous),
                        static_cast<unsigned long long>(f.same_regs),
                        static_cast<unsigned long long>(f.mergeable), f.vs_diff_mask, f.ps_diff_mask,
                        f.blend_raw, f.depth_raw, f.primitive);
        }
        std::fflush(stdout);
    }
    {
        u64 most = 0;
        for (const auto& [key, at] : m.index) {
            if (m.passes[at].draws > most) {
                most = m.passes[at].draws;
                m.focus_key = key;
            }
        }
        m.focus.clear();
        m.focus_prev_shader = 0;
    }
    m.passes.clear();
    m.index.clear();
    m.last_pass_key = ~0ull;
    m.last_draw_key = 0;
    m.draw_no = 0;
}

// orbisport (2026-11-11, ORBIS_DRAW_CENSUS=3, stats only): draw repeat census, the measurement
// for a draw cache. Each direct draw gets three fingerprints: "state" (shader addresses, colour and
// depth targets, blend / depth / stencil / raster control words, primitive and index type), "mesh"
// (state + index buffer address, first index, count, base vertex) and "exact" (mesh + the 16 vertex
// and 16 pixel shader per-draw registers). Counted: how many draws find their fingerprint among the
// previous frame's draws. For draws whose mesh matches but whose registers do not, which registers
// differ from the previous frame's first draw of that mesh. GPU command thread only.
bool RepeatCensusEnabled() {
    static const bool on = [] {
        const char* env = std::getenv("ORBIS_DRAW_CENSUS");
        return env && env[0] == '3';
    }();
    return on;
}

struct RepeatPair {
    u64 vs = 0, ps = 0, draws = 0, state = 0, mesh = 0, exact = 0;
};

struct RepeatCensus {
    u64 frame = ~0ull;
    std::unordered_set<u64> prev_state, cur_state, prev_exact, cur_exact;
    std::unordered_map<u64, std::array<u32, 32>> prev_mesh, cur_mesh;
    u64 frames = 0, draws = 0, state = 0, mesh = 0, exact = 0, differing = 0;
    u64 word_diff[32] = {};
    std::unordered_map<u64, RepeatPair> pairs;
    std::chrono::steady_clock::time_point report = std::chrono::steady_clock::now();
};
RepeatCensus repeat_census;

template <typename T>
u32 RepeatFirstWord(const T& value) {
    u32 word = 0;
    std::memcpy(&word, &value, std::min(sizeof(T), sizeof(u32)));
    return word;
}

void CloseRepeatFrame() {
    auto& c = repeat_census;
    if (c.frame == ~0ull) {
        return;
    }
    ++c.frames;
    c.prev_state.swap(c.cur_state);
    c.prev_mesh.swap(c.cur_mesh);
    c.prev_exact.swap(c.cur_exact);
    c.cur_state.clear();
    c.cur_mesh.clear();
    c.cur_exact.clear();
    const auto now = std::chrono::steady_clock::now();
    if (now - c.report < std::chrono::seconds(5) || c.draws == 0) {
        return;
    }
    c.report = now;
    const double d = double(c.draws);
    std::printf("Draw repeats (5 s, %llu frames): %.0f direct draws per frame; found among the "
                "previous frame's draws: same shaders, state and targets %.1f%%, and the same mesh "
                "%.1f%%, and the same 32 per-draw registers %.1f%%\n",
                static_cast<unsigned long long>(c.frames), d / double(c.frames),
                100.0 * c.state / d, 100.0 * c.mesh / d, 100.0 * c.exact / d);
    if (c.differing) {
        std::string words;
        for (u32 w = 0; w < 32; ++w) {
            if (c.word_diff[w]) {
                words += fmt::format(" {}[{}] {:.0f}%", w < 16 ? "vs" : "ps", w % 16,
                                     100.0 * c.word_diff[w] / double(c.differing));
            }
        }
        std::printf("  same mesh, different registers: %.0f draws per frame; share of them in which "
                    "each register differs:%s\n",
                    double(c.differing) / double(c.frames), words.c_str());
    }
    std::vector<const RepeatPair*> order;
    for (const auto& [key, pair] : c.pairs) {
        order.push_back(&pair);
    }
    std::sort(order.begin(), order.end(),
              [](const auto* a, const auto* b) { return a->draws > b->draws; });
    for (size_t i = 0; i < order.size() && i < 5; ++i) {
        const auto& pair = *order[i];
        const double n = double(pair.draws);
        std::printf("  pair vs %#llx ps %#llx: %.0f draws per frame; state %.1f%%, mesh %.1f%%, exact "
                    "%.1f%%\n",
                    static_cast<unsigned long long>(pair.vs),
                    static_cast<unsigned long long>(pair.ps), n / double(c.frames),
                    100.0 * pair.state / n, 100.0 * pair.mesh / n, 100.0 * pair.exact / n);
    }
    std::fflush(stdout);
    c.frames = c.draws = c.state = c.mesh = c.exact = c.differing = 0;
    std::fill(std::begin(c.word_diff), std::end(c.word_diff), 0);
    c.pairs.clear();
}

template <typename R>
void NoteRepeatDraw(const R& regs, u32 first_index) {
    auto& c = repeat_census;
    const u64 frame = OrbisStats::flip_requests.load(std::memory_order_relaxed);
    if (frame != c.frame) {
        CloseRepeatFrame();
        c.frame = frame;
    }
    const u64 shaders = FrameMapMix(u64(regs.vs_program.address), u64(regs.ps_program.address));
    u64 state = FrameMapMix(shaders, regs.color_target_mask.raw);
    for (u32 i = 0; i < std::size(regs.color_buffers); ++i) {
        if (regs.color_target_mask.GetMask(i) != 0 && regs.color_buffers[i]) {
            state = FrameMapMix(state, u64(regs.color_buffers[i].Address()));
        }
        state = FrameMapMix(state, RepeatFirstWord(regs.blend_control[i]));
    }
    state = FrameMapMix(state, regs.depth_buffer.DepthValid() ? u64(regs.depth_buffer.DepthAddress()) : 0);
    state = FrameMapMix(state, RepeatFirstWord(regs.depth_control));
    state = FrameMapMix(state, RepeatFirstWord(regs.color_control));
    state = FrameMapMix(state, RepeatFirstWord(regs.polygon_control));
    state = FrameMapMix(state, RepeatFirstWord(regs.clipper_control));
    state = FrameMapMix(state, RepeatFirstWord(regs.mode_control));
    state = FrameMapMix(state, RepeatFirstWord(regs.stencil_control));
    state = FrameMapMix(state, u64(u32(regs.primitive_type)) << 32 | regs.index_buffer_type.raw);
    const u64 mesh = FrameMapMix(
        FrameMapMix(state, FrameMapMix(u64(regs.index_base_address.template Address<u64>()), first_index)),
        FrameMapMix(regs.num_indices, regs.index_offset));
    std::array<u32, 32> words{};
    std::memcpy(words.data(), &regs.vs_program.user_data,
                std::min<size_t>(64, sizeof(regs.vs_program.user_data)));
    std::memcpy(words.data() + 16, &regs.ps_program.user_data,
                std::min<size_t>(64, sizeof(regs.ps_program.user_data)));
    u64 exact = mesh;
    for (const u32 word : words) {
        exact = FrameMapMix(exact, word);
    }
    const bool same_state = c.prev_state.contains(state);
    const auto found = c.prev_mesh.find(mesh);
    const bool same_mesh = found != c.prev_mesh.end();
    const bool same_exact = c.prev_exact.contains(exact);
    ++c.draws;
    c.state += same_state;
    c.mesh += same_mesh;
    c.exact += same_exact;
    if (same_mesh && !same_exact) {
        ++c.differing;
        for (u32 w = 0; w < 32; ++w) {
            c.word_diff[w] += words[w] != found->second[w];
        }
    }
    auto& pair = c.pairs[shaders];
    pair.vs = u64(regs.vs_program.address) << 8;
    pair.ps = u64(regs.ps_program.address) << 8;
    ++pair.draws;
    pair.state += same_state;
    pair.mesh += same_mesh;
    pair.exact += same_exact;
    c.cur_state.insert(state);
    c.cur_mesh.try_emplace(mesh, words);
    c.cur_exact.insert(exact);
}

// orbisport (2026-11-11, ORBIS_SKIP_PS_HASH=<hex>, debug only): direct draws whose pixel shader has
// this hash are not drawn, to see in the picture what a shader draws.
template <typename R>
bool FrameMapSkipDraw(const R& regs) {
    static const u64 skip = [] {
        const char* env = std::getenv("ORBIS_SKIP_PS_HASH");
        const u64 value = env ? std::strtoull(env, nullptr, 16) : 0;
        if (value) {
            std::printf("GPU: direct draws with pixel shader %#llx are skipped (ORBIS_SKIP_PS_HASH, "
                        "debug)\n",
                        static_cast<unsigned long long>(value));
            std::fflush(stdout);
        }
        return value;
    }();
    if (!skip) {
        return false;
    }
    static u64 last_address = 0, last_hash = 0;
    const u64 address = u64(regs.ps_program.address);
    if (address != last_address) {
        last_address = address;
        last_hash = address
                        ? SearchBinaryInfo(regs.ps_program.template Address<const u32*>()).shader_hash
                        : 0;
    }
    return last_hash == skip;
}

template <typename R>
void NoteFrameMapDraw(const R& regs, u32 first_index) {
    if (RepeatCensusEnabled()) {
        NoteRepeatDraw(regs, first_index);
    }
    if (!FrameMapEnabled()) {
        return;
    }
    auto& m = frame_map;
    const u64 frame = OrbisStats::flip_requests.load(std::memory_order_relaxed);
    if (frame != m.frame) {
        CloseFrameMap();
        m.frame = frame;
    }
    u32 targets = 0, width = 0, height = 0;
    u64 color = 0;
    for (u32 i = 0; i < std::size(regs.color_buffers); ++i) {
        const auto& buffer = regs.color_buffers[i];
        if (regs.color_target_mask.GetMask(i) == 0 || !buffer) {
            continue;
        }
        if (targets == 0) {
            color = u64(buffer.Address());
            width = buffer.Pitch();
            height = buffer.Height();
        }
        ++targets;
    }
    const u64 depth = regs.depth_buffer.DepthValid() ? u64(regs.depth_buffer.DepthAddress()) : 0;
    if (targets == 0 && depth != 0) {
        width = regs.depth_buffer.Pitch();
        height = regs.depth_buffer.Height();
    }
    const u64 pass_key = FrameMapMix(FrameMapMix(color, depth), targets);
    auto [it, added] = m.index.try_emplace(pass_key, u32(m.passes.size()));
    if (added) {
        auto& fresh = m.passes.emplace_back();
        fresh.color = color;
        fresh.depth = depth;
        fresh.targets = targets;
        fresh.width = width;
        fresh.height = height;
        fresh.first_draw = m.draw_no;
    }
    auto& pass = m.passes[it->second];
    const u64 shader = FrameMapMix(u64(regs.vs_program.address), u64(regs.ps_program.address));
    const u64 mesh =
        FrameMapMix(FrameMapMix(u64(regs.index_base_address.template Address<u64>()), first_index),
                    FrameMapMix(regs.num_indices, regs.index_offset));
    const u64 draw_key = FrameMapMix(shader, mesh);
    const u32 instances = regs.num_instances.NumInstances();
    ++m.draw_no;
    ++pass.draws;
    pass.runs += pass_key != m.last_pass_key;
    pass.indices += u64(regs.num_indices) * instances;
    pass.shaders.insert(shader);
    pass.meshes.insert(mesh);
    if (!pass.shader_mesh.insert(draw_key).second) {
        ++pass.repeats;
        pass.back_to_back += pass_key == m.last_pass_key && draw_key == m.last_draw_key;
    }
    if (instances > 1) {
        ++pass.instanced;
        pass.instances += instances;
    }
    pass.small += regs.num_indices <= 12;
    if (pass_key == m.focus_key) {
        u32 vs_regs[16] = {}, ps_regs[16] = {};
        std::memcpy(vs_regs, &regs.vs_program.user_data,
                    std::min(sizeof(vs_regs), sizeof(regs.vs_program.user_data)));
        std::memcpy(ps_regs, &regs.ps_program.user_data,
                    std::min(sizeof(ps_regs), sizeof(regs.ps_program.user_data)));
        const u64 base = u64(regs.index_base_address.template Address<u64>());
        auto& f = m.focus[shader];
        if (f.draws == 0) {
            f.vs_hash = SearchBinaryInfo(regs.vs_program.template Address<const u32*>()).shader_hash;
            f.ps_hash = SearchBinaryInfo(regs.ps_program.template Address<const u32*>()).shader_hash;
            std::memcpy(f.first_vs, vs_regs, sizeof(vs_regs));
            std::memcpy(f.first_ps, ps_regs, sizeof(ps_regs));
        }
        ++f.histogram[regs.num_indices <= 6      ? 0
                      : regs.num_indices <= 24   ? 1
                      : regs.num_indices <= 96   ? 2
                      : regs.num_indices <= 384  ? 3
                      : regs.num_indices <= 1536 ? 4
                                                 : 5];
        f.vs = u64(regs.vs_program.address) << 8;
        f.ps = u64(regs.ps_program.address) << 8;
        ++f.draws;
        f.indices += regs.num_indices;
        f.min_indices = std::min(f.min_indices, u32(regs.num_indices));
        f.max_indices = std::max(f.max_indices, u32(regs.num_indices));
        f.index_buffers.insert(base);
        std::memcpy(&f.blend_raw, &regs.blend_control[0], sizeof(u32));
        std::memcpy(&f.depth_raw, &regs.depth_control, sizeof(u32));
        f.primitive = u32(regs.primitive_type);
        if (shader == m.focus_prev_shader && m.last_pass_key == pass_key) {
            ++f.after_same_shader;
            const bool contiguous = base == m.focus_prev_base && first_index == m.focus_prev_end;
            bool same = true;
            for (u32 i = 0; i < 16; ++i) {
                if (vs_regs[i] != m.focus_prev_vs[i]) {
                    f.vs_diff_mask |= 1u << i;
                    same = false;
                }
                if (ps_regs[i] != m.focus_prev_ps[i]) {
                    f.ps_diff_mask |= 1u << i;
                    same = false;
                }
            }
            f.contiguous += contiguous;
            f.same_regs += same;
            f.mergeable += contiguous && same;
        }
        m.focus_prev_shader = shader;
        m.focus_prev_base = base;
        m.focus_prev_end = u64(first_index) + regs.num_indices;
        std::memcpy(m.focus_prev_vs, vs_regs, sizeof(vs_regs));
        std::memcpy(m.focus_prev_ps, ps_regs, sizeof(ps_regs));
    }
    m.last_pass_key = pass_key;
    m.last_draw_key = draw_key;
}

// orbisport (diagnostic, off by default): ORBIS_PM4_DUMP=<seconds> writes the graphics PM4 stream
// of ORBIS_PM4_DUMP_FRAMES frames (default 3; flip to flip, nested IBs inline, as parsed by the GPU
// command thread) to pm4_dump_<seconds>s.bin in the logs folder, starting at the first flip after <seconds>.
// Record: u32 tag 0x34504D50 ('PMP4'), u32 depth (0xFFFFFFFF = flip marker), u64 guest address of
// the packet, u32 dwords, then the dwords.
namespace Pm4Dump {
std::atomic<int> g_state{-1}; // -1 unconfigured, 0 waiting, 1 capturing, 2 done
double g_delay_s = 0;
u32 g_frames = 3, g_flips_seen = 0;
std::chrono::steady_clock::time_point g_t0;
std::vector<u32> g_buf;

void OnFlip();
u64 g_last_frame = ~0ull;

// Called for every graphics packet: one relaxed load when off.
inline bool Capturing() {
    int s = g_state.load(std::memory_order_relaxed);
    if (s == 2) [[likely]] {
        return false;
    }
    if (s >= 0) {
        // A frame = one flip request (as the frame map, OrbisStats::flip_requests).
        const u64 frame = OrbisStats::flip_requests.load(std::memory_order_relaxed);
        if (frame != g_last_frame) {
            if (g_last_frame != ~0ull) {
                OnFlip();
            }
            g_last_frame = frame;
        }
        return g_state.load(std::memory_order_relaxed) == 1;
    }
    {
        const char* env = std::getenv("ORBIS_PM4_DUMP");
        if (env && *env) {
            g_delay_s = std::atof(env);
            if (const char* f = std::getenv("ORBIS_PM4_DUMP_FRAMES")) {
                g_frames = std::max(1, std::atoi(f));
            }
            g_t0 = std::chrono::steady_clock::now();
            g_buf.reserve(64u << 20 >> 2);
            std::printf("GPU: PM4 dump of %u frames after %.0f s (ORBIS_PM4_DUMP)\n", g_frames,
                        g_delay_s);
            std::fflush(stdout);
            s = 0;
        } else {
            s = 2;
        }
        g_state.store(s, std::memory_order_relaxed);
    }
    return s == 1;
}

void Put(u32 depth, u64 addr, const u32* words, u32 n) {
    g_buf.push_back(0x34504D50u);
    g_buf.push_back(depth);
    g_buf.push_back(static_cast<u32>(addr));
    g_buf.push_back(static_cast<u32>(addr >> 32));
    g_buf.push_back(n);
    g_buf.insert(g_buf.end(), words, words + n);
}

// At each draw: the guest memory behind the user-data slots that change per frame (inFamous
// census: VS 2, 4, 8, 12, PS 12). Record depth 0xFFFFFF00 | (slot | stage << 6) (stage 0 VS,
// 1 PS), address = what was read. Pointer slots: the 64-bit pair; V# slots: the buffer base.
void PutDrawMemory(const Regs& regs) {
    auto* memory = Core::Memory::Instance();
    if (!memory) {
        return;
    }
    struct Slot { u32 reg; u32 bytes; bool vsharp; u32 code; };
    static constexpr Slot slots[] = {
        {0x2C4C + 2, 256, false, 2},   {0x2C4C + 4, 64, true, 4}, {0x2C4C + 8, 64, true, 8},
        {0x2C4C + 12, 64, true, 12}, {0x2C0C + 12, 128, false, 64 | 12},
    };
    alignas(16) u32 buf[64];
    for (const auto& s : slots) {
        const u32 lo = regs.reg_array[s.reg], hi = regs.reg_array[s.reg + 1];
        const u64 addr = s.vsharp ? (u64(hi & 0xFFF) << 32) | lo : (u64(hi) << 32) | lo;
        if (addr < 0x1000000000ull || addr >= 0x2000000000ull) {
            continue;
        }
        if (memory->TryReadBacking(reinterpret_cast<void*>(addr), buf, s.bytes)) {
            Put(0xFFFFFF00u | s.code, addr, buf, s.bytes / 4);
        }
    }
}

void OnFlip() {
    const int s = g_state.load(std::memory_order_relaxed);
    if (s == 0) {
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - g_t0).count() >=
            g_delay_s) {
            g_state.store(1, std::memory_order_relaxed);
            Put(0xFFFFFFFFu, 0, nullptr, 0);
        }
        return;
    }
    if (s != 1) {
        return;
    }
    Put(0xFFFFFFFFu, 0, nullptr, 0);
    if (++g_flips_seen < g_frames) {
        return;
    }
    g_state.store(2, std::memory_order_relaxed);
    const char* logs_dir = orbis_logs_dir();
    orbis_ensure_dir(logs_dir);
    char path[1100];
    std::snprintf(path, sizeof(path), "%s\\pm4_dump_%.0fs.bin", logs_dir, g_delay_s);
    if (FILE* f = std::fopen(path, "wb")) {
        std::fwrite(g_buf.data(), sizeof(u32), g_buf.size(), f);
        std::fclose(f);
    }
    std::printf("GPU: PM4 dump written: %s (%zu dwords, %u frames)\n", path, g_buf.size(),
                g_frames);
    std::fflush(stdout);
    g_buf = {};
}
} // namespace Pm4Dump
} // namespace

Liverpool::Task Liverpool::ProcessGraphics(std::span<const u32> dcb, std::span<const u32> ccb,
                                           u64 seq, u64 guest_dcb,
                                           std::chrono::steady_clock::time_point submit_time,
                                           bool is_nested,
                                           u64 parent_guest_dcb,
                                           size_t parent_ib_offset_dw,
                                           std::shared_ptr<const GnmSubmitBatchInfo> batch_info,
                                           u32 submit_first_word,
                                           bool has_submit_first_word) {
    FIBER_ENTER(dcb_task_name);
    // Top-level buffers enqueued for the draw preparation workers (nested IBs are not).
    Vulkan::DrawPreparation* draw_prep =
        seq != NoSeq && rasterizer ? &rasterizer->GetDrawPreparation() : nullptr;
    if (draw_prep) {
        draw_prep->BeginSubmission(seq, regs, gfx_reg_checksum);
    }
    static const bool dcb_stats = EmulatorSettingsImpl::Flag("ORBIS_DCB_STATS", false);
    const int dcb_depth = g_dcb_depth;
    if (dcb_stats) {
        ScanDcb(dcb, dcb_depth);
    }

    cblock.Reset();

    // TODO: potentially, ASCs also can depend on CE and in this case the
    // CE task should be moved into more global scope
    Task ce_task{};

    if (!ccb.empty()) {
        // In case of CCB provided kick off CE asap to have the constant heap ready to use
        ce_task = ProcessCeUpdate(ccb);
        RESUME_GFX(ce_task);
    }

    const auto host_base_addr = reinterpret_cast<uintptr_t>(dcb.data());
    const auto base_addr = host_base_addr;
    const u64 effective_guest_dcb = guest_dcb ? guest_dcb : host_base_addr;
    const size_t total_dcb_bytes = dcb.size_bytes();

    auto get_ms_since_submit = [&]() -> double {
        if (submit_time.time_since_epoch().count() == 0) return 0.0;
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - submit_time).count();
    };

    BufferSplitInfo split_info{};
    auto& queue = mapped_queues[GfxQueueId];

    auto advance_dcb = [&](std::span<const u32> cur_dcb, size_t offset) -> std::span<const u32> {
        if (offset > cur_dcb.size()) {
            const size_t cur_offset = size_t(cur_dcb.data() - reinterpret_cast<const u32*>(host_base_addr));
            char reason[128];
            std::snprintf(reason, sizeof(reason), "NextPacket length %zu exceeds remaining dwords %zu", offset, cur_dcb.size());
            ReportPm4ParseError(reason, cur_dcb.data(), cur_offset, cur_dcb.size(),
                                host_base_addr, effective_guest_dcb, total_dcb_bytes,
                                seq, submit_time, is_nested, parent_guest_dcb, parent_ib_offset_dw, batch_info, split_info);
            LOG_ERROR(
                Lib_GnmDriver,
                ": packet length exceeds remaining submission size. Packet dword count={}, remaining "
                "submission dwords={}",
                offset, cur_dcb.size());
            return {};
        }
        return cur_dcb.subspan(offset);
    };

    if (!is_nested && has_submit_first_word) {
        auto* memory = Core::Memory::Instance();
        u32 val_at_parse = 0;
        const bool ok_read = memory && memory->TryReadBacking(
            reinterpret_cast<void*>(effective_guest_dcb),
            &val_at_parse, sizeof(u32));
        const double ms_between = get_ms_since_submit();

        const u32 submit_type = (submit_first_word >> 30) & 0x3;
        const bool submit_valid_header = (submit_first_word != 0) && (submit_type == 2 || submit_type == 3);

        if (!submit_valid_header) {
            s_unwritten_dcb_5s.fetch_add(1, std::memory_order_relaxed);
            const u32 logged = s_unwritten_dcb_logged.fetch_add(1, std::memory_order_relaxed);
            if (logged < 20) {
                if (ok_read) {
                    std::fprintf(stderr,
                        "GPU: unwritten DCB header at submit #%u: guest 0x%016llx, submit 0x%08x (type %u), parse 0x%08x, %.2f ms between\n",
                        logged + 1,
                        static_cast<unsigned long long>(effective_guest_dcb),
                        submit_first_word,
                        submit_type,
                        val_at_parse,
                        ms_between);
                } else {
                    std::fprintf(stderr,
                        "GPU: unwritten DCB header at submit #%u: guest 0x%016llx, submit 0x%08x (type %u), parse (unreadable), %.2f ms between\n",
                        logged + 1,
                        static_cast<unsigned long long>(effective_guest_dcb),
                        submit_first_word,
                        submit_type,
                        ms_between);
                }
                std::fflush(stderr);
            }
        } else if (ok_read && val_at_parse != submit_first_word) {
            s_dcb_first_word_diff_5s.fetch_add(1, std::memory_order_relaxed);
            const u32 diff_logged = s_dcb_first_word_diff_logged.fetch_add(1, std::memory_order_relaxed);
            if (diff_logged < 20) {
                std::fprintf(stderr,
                    "GPU: DCB header changed between submit and parse #%u: guest 0x%016llx, submit 0x%08x, parse 0x%08x, %.2f ms between\n",
                    diff_logged + 1,
                    static_cast<unsigned long long>(effective_guest_dcb),
                    submit_first_word,
                    val_at_parse,
                    ms_between);
                std::fflush(stderr);
            }
        }
    }

    std::vector<u32> combined_dcb;
    if (!is_nested && JoinSplitPacketsEnabled()) {
        const bool is_contiguous = (queue.split_join.prev_guest_end != 0) &&
                                   (effective_guest_dcb == queue.split_join.prev_guest_end);

        if (is_contiguous) {
            const u32 contig_idx = s_contiguous_dcb_logged_count.fetch_add(1, std::memory_order_relaxed);
            if (contig_idx < 20) {
                std::fprintf(stderr,
                    "Contiguous DCB submit #%u: prev [0x%016llx..0x%016llx) (%zu B), walk end offset: %zu dw, split tail held: %s (%zu dw)\n",
                    contig_idx + 1,
                    static_cast<unsigned long long>(queue.split_join.prev_guest_start),
                    static_cast<unsigned long long>(queue.split_join.prev_guest_end),
                    queue.split_join.prev_guest_size_bytes,
                    queue.split_join.prev_walk_end_offset,
                    !queue.split_join.partial_packet.empty() ? "yes" : "no",
                    queue.split_join.partial_packet.size());
                std::fflush(stderr);
            }
        }

        if (!queue.split_join.partial_packet.empty()) {
            if (is_contiguous) {
                split_info.tail_prepended = true;
                split_info.tail_prepended_len = queue.split_join.partial_packet.size();

                combined_dcb.reserve(queue.split_join.partial_packet.size() + dcb.size());
                combined_dcb.insert(combined_dcb.end(),
                                    queue.split_join.partial_packet.begin(),
                                    queue.split_join.partial_packet.end());
                combined_dcb.insert(combined_dcb.end(), dcb.begin(), dcb.end());
                dcb = std::span<const u32>{combined_dcb};

                s_split_packets_joined.fetch_add(1, std::memory_order_relaxed);
                const u32 joined_idx = s_split_logged_count.fetch_add(1, std::memory_order_relaxed);
                if (joined_idx < 20) {
                    std::fprintf(stderr,
                        "GPU: joined split packet #%u: prev DCB [0x%016llx..0x%016llx), next DCB 0x%016llx, prepended %zu dw (header: 0x%08x)\n",
                        joined_idx + 1,
                        static_cast<unsigned long long>(queue.split_join.prev_guest_start),
                        static_cast<unsigned long long>(queue.split_join.prev_guest_end),
                        static_cast<unsigned long long>(effective_guest_dcb),
                        split_info.tail_prepended_len,
                        combined_dcb[0]);
                    std::fflush(stderr);
                }

                queue.split_join.partial_packet.clear();
                queue.split_join.needed_total_words = 0;
            } else {
                s_split_tails_dropped.fetch_add(1, std::memory_order_relaxed);
                const u32 dropped_idx = s_split_dropped_logged_count.fetch_add(1, std::memory_order_relaxed);
                if (dropped_idx < 20) {
                    std::fprintf(stderr,
                        "GPU: dropped split tail in DCB stream (held %zu dw, expected next guest 0x%016llx, got 0x%016llx)\n",
                        queue.split_join.partial_packet.size(),
                        static_cast<unsigned long long>(queue.split_join.prev_guest_end),
                        static_cast<unsigned long long>(effective_guest_dcb));
                    std::fflush(stderr);
                }
                queue.split_join.partial_packet.clear();
                queue.split_join.needed_total_words = 0;
            }
        }
    }

    ReportSplitPacketStats();

    const u32* dcb_start = dcb.data();
    const size_t dcb_total_dw = dcb.size();
    const bool dcb_live = is_nested || !EmulatorSettings.IsCopyGpuBuffers();
    Pm4HistoryRing pm4_history{};
    auto read_gfx_dw = [&](size_t off_dw, u32& out) -> bool {
        if (off_dw >= dcb_total_dw) {
            return false;
        }
        if (split_info.tail_prepended && off_dw < split_info.tail_prepended_len) {
            out = dcb_start[off_dw];
            return true;
        }
        const u64 guest_off_dw =
            split_info.tail_prepended ? (off_dw - split_info.tail_prepended_len) : off_dw;
        auto* memory = Core::Memory::Instance();
        if (memory &&
            memory->TryReadBacking(
                reinterpret_cast<void*>(effective_guest_dcb + guest_off_dw * sizeof(u32)), &out,
                sizeof(u32))) {
            return true;
        }
        out = dcb_start[off_dw];
        return true;
    };
    auto try_recover_gfx = [&](size_t cur_off_dw) -> bool {
        if (!dcb_live) {
            return false;
        }
        size_t resume_off = cur_off_dw;
        const bool allow_split = !is_nested && JoinSplitPacketsEnabled();
        if (!TryRecoverPm4LateWrite(pm4_history, cur_off_dw, dcb_total_dw, true, allow_split,
                                    read_gfx_dw, resume_off)) {
            return false;
        }
        if (split_info.tail_prepended) {
            for (size_t i = resume_off; i < dcb_total_dw; ++i) {
                u32 w = 0;
                if (read_gfx_dw(i, w)) {
                    combined_dcb[i] = w;
                }
            }
            dcb = std::span<const u32>{combined_dcb}.subspan(resume_off);
        } else {
            dcb = std::span<const u32>{dcb_start + resume_off, dcb_total_dw - resume_off};
        }
        return true;
    };
    MaybeInjectPm4LateWriteTest(dcb, is_nested);

    while (!dcb.empty()) {
        ProcessCommands();

        const auto* header = reinterpret_cast<const PM4Header*>(dcb.data());
        const u32 type = header->type;

        if (!is_nested && JoinSplitPacketsEnabled()) {
            const size_t packet_words = GetPm4PacketWords(header);
            if (packet_words > 0 && dcb.size() < packet_words) {
                // Incomplete packet at end of top-level DCB: hold partial packet for next submit
                queue.split_join.partial_packet.assign(dcb.begin(), dcb.end());
                queue.split_join.needed_total_words = packet_words;
                split_info.tail_held = true;
                split_info.tail_held_len = dcb.size();
                dcb = {};
                break;
            }
        }

        switch (type) {
        default: {
            const size_t cur_off_dw = size_t(dcb.data() - dcb_start);
            if (try_recover_gfx(cur_off_dw)) {
                continue;
            }
            const u32* word = dcb.data();
            const size_t offset = size_t(word - reinterpret_cast<const u32*>(host_base_addr));
            char reason[128];
            std::snprintf(reason, sizeof(reason), "Wrong PM4 type %u", type);
            ReportPm4ParseError(reason, word, offset, dcb.size(),
                                host_base_addr, effective_guest_dcb, total_dcb_bytes,
                                seq, submit_time, is_nested, parent_guest_dcb, parent_ib_offset_dw, batch_info, split_info);
            pm4_history.DumpLookback(read_gfx_dw);
            UNREACHABLE_MSG("Wrong PM4 type {}", type);
            break;
        }
        case 0: {
            const size_t cur_off_dw = size_t(dcb.data() - dcb_start);
            if (try_recover_gfx(cur_off_dw)) {
                continue;
            }
            // orbisport: where the word is and what came before it, to tell a gap that nothing
            // wrote from an empty buffer.
            const u32* word = dcb.data();
            const u32* start = reinterpret_cast<const u32*>(host_base_addr);
            const size_t offset = size_t(word - start), left = dcb.size();
            char reason[128];
            std::snprintf(reason, sizeof(reason), "PM4 type 0 (base reg: %u, size: %u)",
                          header->type0.base.Value(), header->type0.NumWords());
            ReportPm4ParseError(reason, word, offset, left,
                                host_base_addr, effective_guest_dcb, total_dcb_bytes,
                                seq, submit_time, is_nested, parent_guest_dcb, parent_ib_offset_dw, batch_info, split_info);
            pm4_history.DumpLookback(read_gfx_dw);
            const size_t from = offset > 96 ? offset - 96 : 0;   // the whole buffer when it is short
            for (size_t i = from; i < offset + 16 && i < offset + left; i += 8) {
                std::fprintf(stderr, "  +%5zu:", i);
                for (size_t k = i; k < i + 8 && k < offset + left; ++k) std::fprintf(stderr, " %08x", start[k]);
                std::fprintf(stderr, "\n");
            }
            size_t zeros = 0;
            while (zeros < left && word[zeros] == 0) ++zeros;
            std::fprintf(stderr, "  %zu zero dwords from there%s\n", zeros, zeros == left ? " (to the end of the buffer)" : "");
            std::fflush(stderr);
            UNREACHABLE_MSG("Unimplemented PM4 type 0, base reg: {}, size: {}",
                            header->type0.base.Value(), header->type0.NumWords());
            break;
        }
        case 2:
            pm4_history.Push(size_t(dcb.data() - dcb_start), std::bit_cast<u32>(*header), 1, false);
            // Type-2 packet are used for padding purposes
            dcb = advance_dcb(dcb, GetPm4PacketWords(header));
            continue;
        case 3:
            const u32 count = header->type3.NumWords();
            const PM4ItOpcode opcode = header->type3.opcode;
            if (static_cast<size_t>(count) + 1 > dcb.size() || !IsKnownPm4Opcode(opcode, true)) {
                const size_t cur_off_dw = size_t(dcb.data() - dcb_start);
                if (try_recover_gfx(cur_off_dw)) {
                    continue;
                }
            }
            pm4_history.Push(size_t(dcb.data() - dcb_start), std::bit_cast<u32>(*header), count + 1,
                             IsPm4SideEffecting(opcode));
            if (Pm4Dump::Capturing()) [[unlikely]] {
                Pm4Dump::Put(static_cast<u32>(dcb_depth),
                             effective_guest_dcb + (reinterpret_cast<uintptr_t>(header) - host_base_addr),
                             reinterpret_cast<const u32*>(header),
                             static_cast<u32>(std::min<size_t>(count + 1, dcb.size())));
                if (opcode == PM4ItOpcode::DrawIndex2 || opcode == PM4ItOpcode::DrawIndexOffset2 ||
                    opcode == PM4ItOpcode::DrawIndexAuto) {
                    Pm4Dump::PutDrawMemory(regs);
                }
            }
            {
                StageAProf::Scope reg_scope(StageAProf::RegWrite);
                ApplyGraphicsRegisterPacket(regs, header, gfx_reg_checksum, &pipe_dirty, &non_shader_dirty);
            }
            if (StageAProf::On() && (++stage_a_packets & 4095) == 0) {
                PrintStageAProfile();
            }
            // DmaData to 0x3022C does nothing here (skipped below): no need to wait.
            if (rasterizer && !PipelinedOpcode(opcode) &&
                !(opcode == PM4ItOpcode::DmaData &&
                  reinterpret_cast<const PM4DmaData*>(header)->dst_addr_lo == 0x3022C)) {
                rasterizer->DrainDrawPipe(static_cast<u32>(opcode));
                // They may write guest memory: not before fences deferred earlier.
                rasterizer->WaitDeferredSignals();
            }
            switch (opcode) {
            case PM4ItOpcode::Nop: {
                const auto* nop = reinterpret_cast<const PM4CmdNop*>(header);
                if (nop->header.count.Value() == 0) {
                    break;
                }

                switch (nop->data_block[0]) {
                case PM4CmdNop::PayloadType::PatchedFlip: {
                    // There is no evidence that GPU CP drives flip events by parsing
                    // special NOP packets. For convenience lets assume that it does.
                    // spartanport: after the writes before it (the buffer label: WriteData, which
                    // may still be queued on the draw recording thread).
                    if (rasterizer) {
                        rasterizer->RunInOrder(&SignalFlip, header, sizeof(u32),
                                               OrbisToggle::PipelinedMemoryWrites);
                    } else {
                        Platform::IrqC::Instance()->Signal(Platform::InterruptId::GfxFlip);
                    }
                    break;
                }
                case PM4CmdNop::PayloadType::DebugMarkerPush: {
                    if (guest_markers_enabled) {
                        const auto marker_sz = nop->header.count.Value() * 2;
                        const std::string_view label{
                            reinterpret_cast<const char*>(&nop->data_block[1]), marker_sz};
                        rasterizer->ScopeMarkerBegin(label, true);
                    }
                    break;
                }
                case PM4CmdNop::PayloadType::DebugColorMarkerPush: {
                    if (guest_markers_enabled) {
                        const auto marker_sz = nop->header.count.Value() * 2;
                        const std::string_view label{
                            reinterpret_cast<const char*>(&nop->data_block[1]), marker_sz};
                        const u32 color = *reinterpret_cast<const u32*>(
                            reinterpret_cast<const u8*>(&nop->data_block[1]) + marker_sz);
                        rasterizer->ScopedMarkerInsertColor(label, color, true);
                    }
                    break;
                }
                case PM4CmdNop::PayloadType::DebugMarkerPop: {
                    if (guest_markers_enabled) {
                        rasterizer->ScopeMarkerEnd(true);
                    }
                    break;
                }
                default:
                    break;
                }
                break;
            }
            case PM4ItOpcode::ContextControl: {
                break;
            }
            case PM4ItOpcode::ClearState:
            case PM4ItOpcode::SetConfigReg: {
                break; // registers: ApplyGraphicsRegisterPacket
            }
            case PM4ItOpcode::SetContextReg: {
                const auto* set_data = reinterpret_cast<const PM4CmdSetData*>(header);
                const auto reg_addr = Regs::ContextRegWordOffset + set_data->reg_offset;
                const auto* payload = reinterpret_cast<const u32*>(header + 2);

                // In the case of HW, render target memory has alignment as color block operates on
                // tiles. There is no information of actual resource extents stored in CB context
                // regs, so any deduction of it from slices/pitch will lead to a larger surface
                // created. The same applies to the depth targets. Fortunately, the guest always
                // sends a trailing NOP packet right after the context regs setup, so we can use the
                // heuristic below and extract the hint to determine actual resource dims.

                switch (reg_addr) {
                case ContextRegs::CbColor0Base:
                case ContextRegs::CbColor1Base:
                case ContextRegs::CbColor2Base:
                case ContextRegs::CbColor3Base:
                case ContextRegs::CbColor4Base:
                case ContextRegs::CbColor5Base:
                case ContextRegs::CbColor6Base:
                case ContextRegs::CbColor7Base: {
                    const auto col_buf_id = (reg_addr - ContextRegs::CbColor0Base) /
                                            (ContextRegs::CbColor1Base - ContextRegs::CbColor0Base);
                    ASSERT(col_buf_id < NUM_COLOR_BUFFERS);

                    const auto nop_offset = header->type3.count;
                    if (nop_offset == 0x0e || nop_offset == 0x0d || nop_offset == 0x0b) {
                        ASSERT_MSG(payload[nop_offset] == 0xc0001000,
                                   "NOP hint is missing in CB setup sequence");
                        last_cb_extent[col_buf_id].raw = payload[nop_offset + 1];
                    } else {
                        last_cb_extent[col_buf_id].raw = 0;
                    }
                    break;
                }
                case ContextRegs::CbColor0Cmask:
                case ContextRegs::CbColor1Cmask:
                case ContextRegs::CbColor2Cmask:
                case ContextRegs::CbColor3Cmask:
                case ContextRegs::CbColor4Cmask:
                case ContextRegs::CbColor5Cmask:
                case ContextRegs::CbColor6Cmask:
                case ContextRegs::CbColor7Cmask: {
                    const auto col_buf_id =
                        (reg_addr - ContextRegs::CbColor0Cmask) /
                        (ContextRegs::CbColor1Cmask - ContextRegs::CbColor0Cmask);
                    ASSERT(col_buf_id < NUM_COLOR_BUFFERS);

                    const auto nop_offset = header->type3.count;
                    if (nop_offset == 0x04) {
                        ASSERT_MSG(payload[nop_offset] == 0xc0001000,
                                   "NOP hint is missing in CB setup sequence");
                        last_cb_extent[col_buf_id].raw = payload[nop_offset + 1];
                    }
                    break;
                }
                case ContextRegs::DbZInfo: {
                    if (header->type3.count == 8) {
                        ASSERT_MSG(payload[20] == 0xc0001000,
                                   "NOP hint is missing in DB setup sequence");
                        last_db_extent.raw = payload[21];
                    } else {
                        last_db_extent.raw = 0;
                    }
                    break;
                }
                default:
                    break;
                }
                break;
            }
            case PM4ItOpcode::SetShReg: {
                const auto* set_data = reinterpret_cast<const PM4CmdSetData*>(header);
                const auto set_size = (count - 1) * sizeof(u32);

                if (set_data->reg_offset >= 0x200 &&
                    set_data->reg_offset <= (0x200 + sizeof(ComputeProgram) / 4)) {
                    ASSERT(set_size <= sizeof(ComputeProgram));
                    auto* addr = reinterpret_cast<u32*>(&mapped_queues[GfxQueueId].cs_state) +
                                 (set_data->reg_offset - 0x200);
                    std::memcpy(addr, header + 2, set_size);
                } // other SH registers: ApplyGraphicsRegisterPacket
                break;
            }
            case PM4ItOpcode::SetUconfigReg: {
                break; // registers: ApplyGraphicsRegisterPacket
            }
            case PM4ItOpcode::SetPredication: {
                if (DrawCensusEnabled()) {
                    NoteCensusEvent(false);
                }
                // spartanport: once; SpartanPort sets it around most draws (~1000 lines a frame).
                static std::once_flag predication_logged;
                std::call_once(predication_logged,
                               [] { LOG_WARNING(Render, "Unimplemented IT_SET_PREDICATION"); });
                break;
            }
            case PM4ItOpcode::IndexType: {
                break; // registers: ApplyGraphicsRegisterPacket
            }
            case PM4ItOpcode::DrawIndex2: {
                if (DebugState.DumpingCurrentReg()) {
                    DebugState.PushRegsDump(base_addr, reinterpret_cast<uintptr_t>(header), regs);
                }
                if (!rasterizer) {
                    break;
                }
                if (DrawCensusEnabled()) {
                    NoteCensusDraw(effective_guest_dcb + (reinterpret_cast<uintptr_t>(header) -
                                                          host_base_addr),
                                   regs.num_indices, false);
                    NoteFrameMapDraw(regs, 0);
                }
                const auto cmd_address = reinterpret_cast<const void*>(header);
                const auto* prepared = draw_prep ? draw_prep->NextDraw() : nullptr;
                TracePm4Draw("DrawIndex2", regs, 0, 0, 0);
                rasterizer->ScopeMarker("gfx:{}:DrawIndex2", fmt::make_format_args(cmd_address),
                                        [&] { if (!FrameMapSkipDraw(regs)) { rasterizer->Draw(true, 0, prepared); } });
                break;
            }
            case PM4ItOpcode::DrawIndexOffset2: {
                const auto* draw_index_off =
                    reinterpret_cast<const PM4CmdDrawIndexOffset2*>(header);
                if (DebugState.DumpingCurrentReg()) {
                    DebugState.PushRegsDump(base_addr, reinterpret_cast<uintptr_t>(header), regs);
                }
                if (!rasterizer) {
                    break;
                }
                if (DrawCensusEnabled()) {
                    NoteCensusDraw(effective_guest_dcb + (reinterpret_cast<uintptr_t>(header) -
                                                          host_base_addr),
                                   regs.num_indices, false);
                    NoteFrameMapDraw(regs, draw_index_off->index_offset);
                }
                const auto cmd_address = reinterpret_cast<const void*>(header);
                const auto* prepared = draw_prep ? draw_prep->NextDraw() : nullptr;
                TracePm4Draw("DrawIndexOffset2", regs, 0, 0, draw_index_off->index_offset);
                rasterizer->ScopeMarker(
                    "gfx:{}:DrawIndexOffset2", fmt::make_format_args(cmd_address),
                    [&] { if (!FrameMapSkipDraw(regs)) { rasterizer->Draw(true, draw_index_off->index_offset, prepared); } });
                break;
            }
            case PM4ItOpcode::DrawIndexAuto: {
                const auto* draw_index = reinterpret_cast<const PM4CmdDrawIndexAuto*>(header);
                if (DebugState.DumpingCurrentReg()) {
                    DebugState.PushRegsDump(base_addr, reinterpret_cast<uintptr_t>(header), regs);
                }
                if (!rasterizer) {
                    break;
                }
                if (DrawCensusEnabled()) {
                    NoteCensusDraw(effective_guest_dcb + (reinterpret_cast<uintptr_t>(header) -
                                                          host_base_addr),
                                   regs.num_indices, false);
                    NoteFrameMapDraw(regs, 0);
                }
                const auto cmd_address = reinterpret_cast<const void*>(header);
                const auto* prepared = draw_prep ? draw_prep->NextDraw() : nullptr;
                TracePm4Draw("DrawIndexAuto", regs, 0, 0, 0);
                rasterizer->ScopeMarker("gfx:{}:DrawIndexAuto", fmt::make_format_args(cmd_address),
                                        [&] { if (!FrameMapSkipDraw(regs)) { rasterizer->Draw(false, 0, prepared); } });
                break;
            }
            case PM4ItOpcode::DrawIndirect: {
                const auto* draw_indirect = reinterpret_cast<const PM4CmdDrawIndirect*>(header);
                const auto offset = draw_indirect->data_offset;
                const auto stride = sizeof(DrawIndirectArgs);
                if (DebugState.DumpingCurrentReg()) {
                    DebugState.PushRegsDump(base_addr, reinterpret_cast<uintptr_t>(header), regs);
                }
                if (!rasterizer) {
                    break;
                }
                if (DrawCensusEnabled()) {
                    NoteCensusDraw(effective_guest_dcb + (reinterpret_cast<uintptr_t>(header) -
                                                          host_base_addr),
                                   regs.num_indices, true);
                }
                const auto cmd_address = reinterpret_cast<const void*>(header);
                TracePm4Draw("DrawIndirect", regs, indirect_args_addr, offset, 0);
                rasterizer->ScopeMarker(
                    "gfx:{}:DrawIndirect", fmt::make_format_args(cmd_address), [&] {
                        rasterizer->DrawIndirect(false, indirect_args_addr, offset, stride, 1, 0,
                                                 draw_indirect->base_vtx_loc,
                                                 draw_indirect->start_inst_loc);
                    });
                break;
            }
            case PM4ItOpcode::DrawIndirectMulti: {
                const auto* draw_indirect =
                    reinterpret_cast<const PM4CmdDrawIndirectMulti*>(header);
                const auto offset = draw_indirect->data_offset;
                if (DebugState.DumpingCurrentReg()) {
                    DebugState.PushRegsDump(base_addr, reinterpret_cast<uintptr_t>(header), regs);
                }
                if (!rasterizer) {
                    break;
                }
                if (DrawCensusEnabled()) {
                    NoteCensusDraw(effective_guest_dcb + (reinterpret_cast<uintptr_t>(header) -
                                                          host_base_addr),
                                   regs.num_indices, true);
                }
                const auto cmd_address = reinterpret_cast<const void*>(header);
                TracePm4Draw("DrawIndirectMulti", regs, indirect_args_addr, offset, 0);
                rasterizer->ScopeMarker(
                    "gfx:{}:DrawIndirectMulti", fmt::make_format_args(cmd_address), [&] {
                        rasterizer->DrawIndirect(false, indirect_args_addr, offset,
                                                 draw_indirect->stride, draw_indirect->count, 0,
                                                 draw_indirect->base_vtx_loc,
                                                 draw_indirect->start_inst_loc);
                    });
                break;
            }
            case PM4ItOpcode::DrawIndexIndirect: {
                const auto* draw_index_indirect =
                    reinterpret_cast<const PM4CmdDrawIndexIndirect*>(header);
                const auto offset = draw_index_indirect->data_offset;
                const auto stride = sizeof(DrawIndexedIndirectArgs);
                if (DebugState.DumpingCurrentReg()) {
                    DebugState.PushRegsDump(base_addr, reinterpret_cast<uintptr_t>(header), regs);
                }
                if (!rasterizer) {
                    break;
                }
                if (DrawCensusEnabled()) {
                    NoteCensusDraw(effective_guest_dcb + (reinterpret_cast<uintptr_t>(header) -
                                                          host_base_addr),
                                   regs.num_indices, true);
                }
                const auto cmd_address = reinterpret_cast<const void*>(header);
                TracePm4Draw("DrawIndexIndirect", regs, indirect_args_addr, offset, 0);
                rasterizer->ScopeMarker(
                    "gfx:{}:DrawIndexIndirect", fmt::make_format_args(cmd_address), [&] {
                        rasterizer->DrawIndirect(true, indirect_args_addr, offset, stride, 1, 0,
                                                 draw_index_indirect->base_vtx_loc,
                                                 draw_index_indirect->start_inst_loc);
                    });
                break;
            }
            case PM4ItOpcode::DrawIndexIndirectMulti: {
                const auto* draw_index_indirect =
                    reinterpret_cast<const PM4CmdDrawIndexIndirectMulti*>(header);
                const auto offset = draw_index_indirect->data_offset;
                if (DebugState.DumpingCurrentReg()) {
                    DebugState.PushRegsDump(base_addr, reinterpret_cast<uintptr_t>(header), regs);
                }
                if (!rasterizer) {
                    break;
                }
                if (DrawCensusEnabled()) {
                    NoteCensusDraw(effective_guest_dcb + (reinterpret_cast<uintptr_t>(header) -
                                                          host_base_addr),
                                   regs.num_indices, true);
                }
                const auto cmd_address = reinterpret_cast<const void*>(header);
                TracePm4Draw("DrawIndexIndirectMulti", regs, indirect_args_addr, offset, 0);
                rasterizer->ScopeMarker(
                    "gfx:{}:DrawIndexIndirectMulti", fmt::make_format_args(cmd_address), [&] {
                        rasterizer->DrawIndirect(
                            true, indirect_args_addr, offset, draw_index_indirect->stride,
                            draw_index_indirect->count, 0, draw_index_indirect->base_vtx_loc,
                            draw_index_indirect->start_inst_loc);
                    });
                break;
            }
            case PM4ItOpcode::DrawIndexIndirectCountMulti: {
                const auto* draw_index_indirect =
                    reinterpret_cast<const PM4CmdDrawIndexIndirectCountMulti*>(header);
                const auto offset = draw_index_indirect->data_offset;
                if (DebugState.DumpingCurrentReg()) {
                    DebugState.PushRegsDump(base_addr, reinterpret_cast<uintptr_t>(header), regs);
                }
                if (!rasterizer) {
                    break;
                }
                if (DrawCensusEnabled()) {
                    NoteCensusDraw(effective_guest_dcb + (reinterpret_cast<uintptr_t>(header) -
                                                          host_base_addr),
                                   regs.num_indices, true);
                }
                const auto cmd_address = reinterpret_cast<const void*>(header);
                rasterizer->ScopeMarker(
                    "gfx:{}:DrawIndexIndirectCountMulti", fmt::make_format_args(cmd_address), [&] {
                        rasterizer->DrawIndirect(
                            true, indirect_args_addr, offset, draw_index_indirect->stride,
                            draw_index_indirect->count,
                            draw_index_indirect->count_indirect_enable.Value()
                                ? draw_index_indirect->count_addr
                                : 0,
                            draw_index_indirect->base_vtx_loc, draw_index_indirect->start_inst_loc);
                    });
                break;
            }
            case PM4ItOpcode::DispatchDirect: {
                const auto* dispatch_direct = reinterpret_cast<const PM4CmdDispatchDirect*>(header);
                auto& cs_program = GetCsRegs();
                cs_program.dim_x = dispatch_direct->dim_x;
                cs_program.dim_y = dispatch_direct->dim_y;
                cs_program.dim_z = dispatch_direct->dim_z;
                cs_program.dispatch_initiator = dispatch_direct->dispatch_initiator;
                if (DebugState.DumpingCurrentReg()) {
                    DebugState.PushRegsDumpCompute(base_addr, reinterpret_cast<uintptr_t>(header),
                                                   cs_program);
                }
                if (!rasterizer || (cs_program.dispatch_initiator & 1) == 0) {
                    break;
                }
                const auto cmd_address = reinterpret_cast<const void*>(header);
                Vulkan::g_dispatch_queue = ~0u;
                rasterizer->ScopeMarker("gfx:{}:DispatchDirect", fmt::make_format_args(cmd_address),
                                        [&] {
                                            // orbisport: GPU write trace -> game call
                                            VideoCore::SetGpuWriteTracePacket(
                                                reinterpret_cast<u64>(header));
                                            rasterizer->DispatchDirect();
                                            VideoCore::SetGpuWriteTracePacket(0);
                                        });
                break;
            }
            case PM4ItOpcode::DispatchIndirect: {
                const auto* dispatch_indirect =
                    reinterpret_cast<const PM4CmdDispatchIndirect*>(header);
                auto& cs_program = GetCsRegs();
                const auto offset = dispatch_indirect->data_offset;
                const auto size = sizeof(PM4CmdDispatchIndirect::GroupDimensions);
                if (DebugState.DumpingCurrentReg()) {
                    DebugState.PushRegsDumpCompute(base_addr, reinterpret_cast<uintptr_t>(header),
                                                   cs_program);
                }
                if (!rasterizer || (cs_program.dispatch_initiator & 1) == 0) {
                    break;
                }
                const auto cmd_address = reinterpret_cast<const void*>(header);
                Vulkan::g_dispatch_queue = ~0u;
                rasterizer->ScopeMarker(
                    "gfx:{}:DispatchIndirect", fmt::make_format_args(cmd_address),
                    [&] { rasterizer->DispatchIndirect(indirect_args_addr, offset, size); });
                break;
            }
            case PM4ItOpcode::NumInstances:
            case PM4ItOpcode::IndexBase:
            case PM4ItOpcode::IndexBufferSize: {
                break; // registers: ApplyGraphicsRegisterPacket
            }
            case PM4ItOpcode::SetBase: {
                const auto* set_base = reinterpret_cast<const PM4CmdSetBase*>(header);
                ASSERT(set_base->base_index == PM4CmdSetBase::BaseIndex::DrawIndexIndirPatchTable);
                indirect_args_addr = set_base->Address<u64>();
                break;
            }
            case PM4ItOpcode::EventWrite: {
                const auto* event = reinterpret_cast<const PM4CmdEventWrite*>(header);
                LOG_DEBUG(Render, "Encountered EventWrite: event_type = {}, event_index = {}",
                          magic_enum::enum_name(event->event_type.Value()),
                          magic_enum::enum_name(event->event_index.Value()));
                if (event->event_type.Value() == EventType::SoVgtStreamoutFlush) {
                    // registers: ApplyGraphicsRegisterPacket
                } else if (event->event_index.Value() == EventIndex::ZpassDone) {
                    if (event->event_type.Value() == EventType::PixelPipeStatDump) {
                        if (DrawCensusEnabled()) {
                            NoteCensusEvent(true);
                        }
                        static constexpr u64 OcclusionCounterValidMask = 0x8000000000000000ULL;
                        static constexpr u64 OcclusionCounterStep = 0x2FFFFFFULL;
                        const ZpassWrite z = {event->Address<u64*>(),
                                              pixel_counter | OcclusionCounterValidMask,
                                              static_cast<u32>(num_counter_pairs)};
                        if (rasterizer) {
                            rasterizer->RunInOrder(&RunZpassWrite, &z, sizeof(z));
                        } else {
                            u64* results = z.results;
                            for (u32 i = 0; i < z.num_pairs; ++i, results += 2) {
                                *results = z.value;
                            }
                        }
                        // orbisport (2026-11-11, diagnostic): ORBIS_ZPASS_STEP=<n> replaces the
                        // fake step: 0 = every occlusion query reports nothing visible (the game
                        // culls everything it tests: how many draws its queries gate; the image
                        // is wrong by design). inFamous: 80 queries per frame, read on the CPU.
                        static const u64 zpass_step = [] {
                            const char* env = std::getenv("ORBIS_ZPASS_STEP");
                            if (!env || !env[0]) {
                                return u64(OcclusionCounterStep);
                            }
                            const u64 step = std::strtoull(env, nullptr, 0);
                            std::printf("GPU: occlusion counter step %llu (ORBIS_ZPASS_STEP, "
                                        "diagnostic)\n",
                                        static_cast<unsigned long long>(step));
                            std::fflush(stdout);
                            return step;
                        }();
                        pixel_counter += zpass_step;
                    }
                }
                break;
            }
            case PM4ItOpcode::EventWriteEos: {
                const auto* event_eos = reinterpret_cast<const PM4CmdEventWriteEos*>(header);
                // ORBIS_FLUSH_AWAITED: send the awaited writer BEFORE the label becomes visible (both
                // run in order on the recording thread); sending after it let the guest read first
                // (run 140820: fallbacks unchanged).
                if (rasterizer && rasterizer->TakeAwaitedFlush()) {
                    rasterizer->FlushInOrder();
                }
                if (rasterizer &&
                    rasterizer->RunInOrder(&RunEventWriteEos, event_eos, sizeof(*event_eos))) {
                    NotePendingFences(*event_eos);
                }
                break;
            }
            case PM4ItOpcode::EventWriteEop: {
                const auto* event_eop = reinterpret_cast<const PM4CmdEventWriteEop*>(header);
                if (rasterizer) {
                    const auto queued = std::chrono::steady_clock::now();
                    if (rasterizer->TakeAwaitedFlush()) { // before the label (ORBIS_FLUSH_AWAITED)
                        rasterizer->FlushInOrder();
                    }
                    if (rasterizer->RunInOrder(&RunEventWriteEop, event_eop, sizeof(*event_eop))) {
                        NotePendingFences(*event_eop);
                        if (FlushAtLabels()) {
                            rasterizer->FlushInOrder();
                        }
                        if (FrameChain::Enabled()) {   // orbisport (frame chain): label lag
                            std::scoped_lock lock{frame_chain.eop_mutex};
                            frame_chain.eop_queue.push_back(queued);
                        }
                    }
                } else {
                    SignalEop(*event_eop, rasterizer);
                }
                break;
            }
            case PM4ItOpcode::DmaData: {
                const auto* dma_data = reinterpret_cast<const PM4DmaData*>(header);
                TraceDmaDataDst(0, dma_data);
                if (dma_data->dst_addr_lo == 0x3022C || !rasterizer) {
                    break;
                }
                if (rasterizer->RunInOrder(&RunDmaData, dma_data, sizeof(PM4DmaData),
                                           OrbisToggle::PipelinedMemoryWrites) &&
                    (dma_data->dst_sel == DmaDataDst::Memory ||
                     dma_data->dst_sel == DmaDataDst::MemoryUsingL2)) {
                    rasterizer->NotePendingGpuWrite(dma_data->DstAddress<VAddr>(),
                                                    dma_data->NumBytes());
                }
                break;
            }
            case PM4ItOpcode::WriteData: {
                const auto* write_data = reinterpret_cast<const PM4CmdWriteData*>(header);
                ASSERT(write_data->dst_sel.Value() == 2 || write_data->dst_sel.Value() == 5);
                ASSERT(!write_data->wr_one_addr.Value());
                TraceWriteDataDst(0, write_data, count - 2);
                if (rasterizer) {
                    // In order with the draws (on the draw recording thread when in use).
                    OrbisWriteLog::NoteIntent(write_data->Address<u64>(), write_data->data,
                                           (count - 2) * sizeof(u32),
                                           OrbisWriteLog::WriteDataIntent);
                    if (rasterizer->RunInOrder(&RunWriteData, header, (count + 1) * sizeof(u32),
                                               OrbisToggle::PipelinedMemoryWrites)) {
                        NotePendingWrite(*write_data, (count - 2) * sizeof(u32));
                        rasterizer->NotePendingGpuWrite(write_data->Address<VAddr>(),
                                                        (count - 2) * sizeof(u32));
                    }
                } else {
                    std::memcpy(write_data->Address<u64*>(), write_data->data, (count - 2) * 4);
                    if (rasterizer) {
                        rasterizer->NoteGuestWrite(write_data->Address<u64>(), (count - 2) * 4, VideoCore::EpochSource::WriteData);
                    }
                }
                break;
            }
            case PM4ItOpcode::CopyData: {
                const auto* copy_data = reinterpret_cast<const PM4CmdCopyData*>(header);
                LOG_WARNING(Render,
                            "unhandled IT_COPY_DATA src_sel = {}, dst_sel = {}, "
                            "count_sel = {}, wr_confirm = {}, engine_sel = {}",
                            u32(copy_data->src_sel.Value()), u32(copy_data->dst_sel.Value()),
                            copy_data->count_sel.Value(), copy_data->wr_confirm.Value(),
                            u32(copy_data->engine_sel.Value()));
                if (rasterizer) {
                    rasterizer->BumpGuestWriteEpoch(VideoCore::EpochSource::CopyData);
                }
                break;
            }
            case PM4ItOpcode::MemSemaphore: {
                const auto* mem_semaphore = reinterpret_cast<const PM4CmdMemSemaphore*>(header);
                if (mem_semaphore->IsSignaling()) {
                    mem_semaphore->Signal();
                } else {
                    while (!mem_semaphore->Signaled()) {
                        YIELD_GFX();
                    }
                    mem_semaphore->Decrement();
                    OrbisStats::sync_waitregmem.fetch_add(1, std::memory_order_relaxed);
                }
                break;
            }
            case PM4ItOpcode::AcquireMem: {
                // const auto* acquire_mem = reinterpret_cast<PM4CmdAcquireMem*>(header);
                break;
            }
            case PM4ItOpcode::Rewind: {
                if (!rasterizer) {
                    break;
                }
                const PM4CmdRewind* rewind = reinterpret_cast<const PM4CmdRewind*>(header);
                while (!rewind->Valid()) {
                    YIELD_GFX();
                }
                break;
            }
            case PM4ItOpcode::WaitRegMem: {
                const auto* wait_reg_mem = reinterpret_cast<const PM4CmdWaitRegMem*>(header);
                // ASSERT(wait_reg_mem->engine.Value() == PM4CmdWaitRegMem::Engine::Me);
                // Optimization: VO label waits are special because the emulator
                // will write to the label when presentation is finished. So if
                // there are no other submits to yield to we can sleep the thread
                // instead and allow other tasks to run.
                const u64* wait_addr = wait_reg_mem->Address<u64*>();
                if (vo_port->IsVoLabel(wait_addr) &&
                    num_submits == mapped_queues[GfxQueueId].submits.size()) {
                    static const bool vo_drain_skip = [] {
                        const bool on = Common::OptimisedPmFeature("ORBIS_VO_DRAIN_SKIP");
                        if (on) {
                            std::printf("GPU: no draw pipe drain at a display label wait that is "
                                        "already satisfied (ORBIS_VO_DRAIN_SKIP=1, experiment)\n");
                            std::fflush(stdout);
                        }
                        return on;
                    }();
                    const bool vo_stats = FrameChain::Enabled();
                    const bool vo_satisfied = wait_reg_mem->Test(regs.reg_array);
                    if (vo_stats) {
                        s_vo_waits.fetch_add(1, std::memory_order_relaxed);
                        if (vo_satisfied) {
                            s_vo_satisfied.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    const auto vo_t0 = vo_stats ? std::chrono::steady_clock::now()
                                                : std::chrono::steady_clock::time_point{};
                    if (vo_satisfied && vo_drain_skip) {
                        s_vo_drain_skipped.fetch_add(1, std::memory_order_relaxed);
                    } else if (rasterizer) {
                        rasterizer->DrainDrawPipe(static_cast<u32>(opcode));
                    }
                    const auto vo_t1 = vo_stats ? std::chrono::steady_clock::now()
                                                : std::chrono::steady_clock::time_point{};
                    vo_port->WaitVoLabel([&] { return wait_reg_mem->Test(regs.reg_array); }); OrbisStats::wr_vo.fetch_add(1, std::memory_order_relaxed);
                    if (vo_stats) {
                        const auto vo_t2 = std::chrono::steady_clock::now();
                        s_vo_drain_ns.fetch_add(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(vo_t1 - vo_t0).count(),
                            std::memory_order_relaxed);
                        s_vo_wait_ns.fetch_add(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(vo_t2 - vo_t1).count(),
                            std::memory_order_relaxed);
                    }
                    OrbisStats::sync_waitregmem.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
                // spartanport: a fence handed to the draw recording thread counts as written: that
                // thread runs everything in stream order.
                if (u32 value; wait_reg_mem->mem_space.Value() ==
                                   PM4CmdWaitRegMem::MemSpace::Memory &&
                               !OrbisToggle::Disabled(OrbisToggle::PendingFenceWaits) &&
                               PendingFenceValue(wait_reg_mem->Address<VAddr>(), value) &&
                               wait_reg_mem->TestValue(value)) { OrbisStats::wr_pending_hit.fetch_add(1, std::memory_order_relaxed);
                    OrbisStats::sync_waitregmem.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
                OrbisStats::wr_spin.fetch_add(1, std::memory_order_relaxed);
 // Else the value may come from a fence that thread has yet to write: let it
                // catch up before yielding to other queues.
                while (!wait_reg_mem->Test(regs.reg_array)) {
                    static const bool wr_no_drain = [] {
                        const char* e = std::getenv("ORBIS_WR_NO_DRAIN");
                        return e && e[0] == '1';
                    }();
                    if (rasterizer && !rasterizer->DrawPipeIdle() && !wr_no_drain) { OrbisStats::wr_spin_drains.fetch_add(1, std::memory_order_relaxed);
                        rasterizer->DrainDrawPipe(static_cast<u32>(opcode));
                        continue;
                    }
                    YIELD_GFX();
                }
                OrbisStats::sync_waitregmem.fetch_add(1, std::memory_order_relaxed);
                if (wait_reg_mem->mem_space.Value() == PM4CmdWaitRegMem::MemSpace::Memory) {
                    cpu_signals_on_flag_release(); // orbisport: shishi-odoshi, the data is ready
                }
                break;
            }
            case PM4ItOpcode::IndirectBuffer: {
                const auto* indirect_buffer = reinterpret_cast<const PM4CmdIndirectBuffer*>(header);
                const u64 ib_guest = reinterpret_cast<uintptr_t>(indirect_buffer->Address<const u32>());
                const size_t ib_offset_dw = size_t(reinterpret_cast<const u32*>(header) - reinterpret_cast<const u32*>(host_base_addr));
                auto task = ProcessGraphics(
                    {indirect_buffer->Address<const u32>(), indirect_buffer->ib_size}, {},
                    seq, ib_guest, submit_time,
                    /*is_nested=*/true, /*parent_guest_dcb=*/effective_guest_dcb, /*parent_ib_offset_dw=*/ib_offset_dw,
                    batch_info);
                // Tasks start suspended: the nested body (and its scan) runs on this resume.
                g_dcb_depth = dcb_depth + 1;
                RESUME_GFX(task);
                g_dcb_depth = dcb_depth;

                while (!task.handle.done()) {
                    YIELD_GFX();
                    RESUME_GFX(task);
                }
                break;
            }
            case PM4ItOpcode::IncrementDeCounter: {
                ++cblock.de_count;
                break;
            }
            case PM4ItOpcode::WaitOnCeCounter: {
                while (cblock.ce_count <= cblock.de_count && !ce_task.handle.done()) {
                    RESUME_GFX(ce_task);
                }
                break;
            }
            case PM4ItOpcode::PfpSyncMe: {
                break;
            }
            case PM4ItOpcode::StrmoutBufferUpdate: {
                const auto* strmout = reinterpret_cast<const PM4CmdStrmoutBufferUpdate*>(header);
                LOG_WARNING(Render_Vulkan,
                            "Unimplemented IT_STRMOUT_BUFFER_UPDATE, update_memory = {}, "
                            "source_select = {}, buffer_select = {}",
                            strmout->update_memory.Value(),
                            magic_enum::enum_name(strmout->source_select.Value()),
                            strmout->buffer_select.Value());
                break;
            }
            case PM4ItOpcode::GetLodStats: {
                // orbisport: logged once (Days Gone sends it every frame; thousands of log lines).
                static bool lod_stats_logged = false;
                if (!lod_stats_logged) {
                    lod_stats_logged = true;
                    LOG_WARNING(Render_Vulkan, "Unimplemented IT_GET_LOD_STATS (logged once)");
                }
                break;
            }
            case PM4ItOpcode::CondExec: {
                const auto* cond_exec = reinterpret_cast<const PM4CmdCondExec*>(header);
                if (cond_exec->command.Value() != 0) {
                    LOG_WARNING(Render, "IT_COND_EXEC used a reserved command");
                }
                const auto skip = *cond_exec->Address() == false;
                // orbisport (2026-11-15, diagnostic): ORBIS_TRACE_COND_EXEC=1: the flag is read from
                // guest memory when the packet is parsed; a flag a GPU pass writes into the arena
                // may not be there yet. Counts executed / skipped every 5 s, first 32 in full.
                // (Ghost of Tsushima's menu: objects in its shadow maps are missing from the GBuffer.)
                {
                    static const bool trace = [] {
                        const char* e = std::getenv("ORBIS_TRACE_COND_EXEC");
                        return e && e[0] == '1';
                    }();
                    if (trace) {
                        static std::atomic<u32> logged{0}, run{0}, skipped{0};
                        static std::atomic<long long> window{0};
                        const long long now = std::chrono::duration_cast<std::chrono::seconds>(
                                                  std::chrono::steady_clock::now().time_since_epoch())
                                                  .count();
                        ++(skip ? skipped : run);
                        if (logged.fetch_add(1) < 32) {
                            std::printf("COND_EXEC (graphics): flag %#llx = %u, %u dwords %s\n",
                                        static_cast<unsigned long long>(
                                            reinterpret_cast<uintptr_t>(cond_exec->Address())),
                                        static_cast<u32>(*cond_exec->Address()),
                                        static_cast<u32>(cond_exec->exec_count.Value()),
                                        skip ? "SKIPPED" : "run");
                        }
                        long long w = window.load();
                        if (w == 0) {
                            window.compare_exchange_strong(w, now);
                        } else if (now - w >= 5 && window.compare_exchange_strong(w, now)) {
                            std::printf("COND_EXEC (5 s): %u run, %u skipped\n", run.exchange(0),
                                        skipped.exchange(0));
                        }
                        std::fflush(stdout);
                    }
                }
                if (skip) {
                    dcb = advance_dcb(dcb,
                                     header->type3.NumWords() + 1 + cond_exec->exec_count.Value());
                    continue;
                }
                break;
            }
            default: {
                const u32* word = dcb.data();
                const size_t offset = size_t(word - reinterpret_cast<const u32*>(host_base_addr));
                char reason[128];
                std::snprintf(reason, sizeof(reason), "Unknown PM4 type 3 opcode 0x%x with count %u",
                              static_cast<u32>(opcode), count);
                ReportPm4ParseError(reason, word, offset, dcb.size(),
                                    host_base_addr, effective_guest_dcb, total_dcb_bytes,
                                    seq, submit_time, is_nested, parent_guest_dcb, parent_ib_offset_dw, batch_info, split_info);
                pm4_history.DumpLookback(read_gfx_dw);
                UNREACHABLE_MSG("Unknown PM4 type 3 opcode {:#x} with count {}",
                                static_cast<u32>(opcode), count);
            }
            }
            dcb = advance_dcb(dcb, GetPm4PacketWords(header));
            break;
        }
    }

    if (!is_nested) {
        queue.split_join.prev_guest_start = effective_guest_dcb;
        queue.split_join.prev_guest_end = effective_guest_dcb + total_dcb_bytes;
        queue.split_join.prev_guest_size_bytes = total_dcb_bytes;
        queue.split_join.prev_walk_end_offset = (total_dcb_bytes / sizeof(u32)) - split_info.tail_held_len;
    }

    if (ce_task.handle) {
        while (!ce_task.handle.done()) {
            RESUME_GFX(ce_task);
        }
        ce_task.handle.destroy();
    }

    if (rasterizer && seq != NoSeq) {
        rasterizer->RetireSubmission(); // prepared draws live until the recording thread is past
    }
    if (draw_prep) {
        draw_prep->EndSubmission();
    }
    if (seq != NoSeq && OrbisStats::enabled) {
        OrbisStats::submissions.fetch_add(1, std::memory_order_relaxed);
#ifndef _WIN32 // spartanport: per-thread rusage statistics are Linux-only
        if (rusage usage{}; getrusage(RUSAGE_THREAD, &usage) == 0) {
            OrbisStats::gpu_user_us.store(u64(usage.ru_utime.tv_sec) * 1000000 + usage.ru_utime.tv_usec,
                                       std::memory_order_relaxed);
            OrbisStats::gpu_sys_us.store(u64(usage.ru_stime.tv_sec) * 1000000 + usage.ru_stime.tv_usec,
                                      std::memory_order_relaxed);
            OrbisStats::gpu_invol_switches.store(usage.ru_nivcsw, std::memory_order_relaxed);
            OrbisStats::gpu_vol_switches.store(usage.ru_nvcsw, std::memory_order_relaxed);
            OrbisStats::gpu_minor_faults.store(usage.ru_minflt, std::memory_order_relaxed);
        }
#endif
    }

    FIBER_EXIT;
}

// orbisport (2026-11-11, stats): dispatches from the async compute queues, against all dispatches
// (OrbisStats::dispatches counts both queues): how much of the draw recording thread's dispatch
// recording could move to its own thread (the async queues order with graphics only through the
// game's own fences and waits; graphics-queue dispatches stay in order with the draws).
static void NoteAscDispatch() {
    if (!OrbisStats::enabled) {
        return;
    }
    static std::atomic<u64> asc{0};
    static std::atomic<s64> last_ms{0};
    asc.fetch_add(1, std::memory_order_relaxed);
    const s64 now = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    s64 prev = last_ms.load(std::memory_order_relaxed);
    static std::atomic<u64> all_at_last{0};
    if (prev == 0) {
        last_ms.compare_exchange_strong(prev, now);
        all_at_last.store(OrbisStats::dispatches.load(std::memory_order_relaxed));
        return;
    }
    if (now - prev >= 5000 && last_ms.compare_exchange_strong(prev, now)) {
        const u64 all = OrbisStats::dispatches.load(std::memory_order_relaxed);
        const u64 all_window = all - all_at_last.exchange(all);
        const u64 asc_window = asc.exchange(0);
        std::printf("Dispatch queues (5 s): %llu dispatches, %llu from async compute queues "
                    "(%.1f%%)\n",
                    static_cast<unsigned long long>(all_window),
                    static_cast<unsigned long long>(asc_window),
                    all_window ? 100.0 * double(asc_window) / double(all_window) : 0.0);
        std::fflush(stdout);
    }
}

// orbisport (2026-11-11): a compute-queue DMA that writes the group dimensions of the
// DispatchDirect right after it in the same command buffer (an indirect dispatch patched in
// place): recorded as an indirect patch on the GPU command thread, never handed over.
static bool IsComputeDispatchPatch(const PM4DmaData* dma_data, VAddr base_addr, size_t acb_size) {
    if (!((dma_data->src_sel == DmaDataSrc::Memory ||
           dma_data->src_sel == DmaDataSrc::MemoryUsingL2) &&
          (dma_data->dst_sel == DmaDataDst::Memory ||
           dma_data->dst_sel == DmaDataDst::MemoryUsingL2))) {
        return false;
    }
    const VAddr dst_addr = dma_data->DstAddress<VAddr>();
    const auto* next = reinterpret_cast<const PM4Header*>(dst_addr - sizeof(PM4Header));
    return dst_addr >= base_addr && dst_addr < base_addr + acb_size &&
           dma_data->NumBytes() == sizeof(PM4CmdDispatchIndirect::GroupDimensions) &&
           next->type == 3 && next->type3.opcode == PM4ItOpcode::DispatchDirect;
}

// orbisport (2026-11-11, ORBIS_ASC_DMA_PIPE=1, off by default, needs ORBIS_ASC_PIPE=1): compute-
// queue DmaData runs in order on the draw recording thread (RunDmaData, as graphics DmaData)
// instead of draining the draw pipe and running here. inFamous: with ORBIS_ASC_PIPE=1 every
// remaining compute drain was DmaData (0x50), ~8-9% of the GPU command thread. With this all
// compute drains went (stage A waiting on DrawRec 11.2 -> 6.4%), but WaitRegMem drains got longer
// and FPS did not follow (run 145905: 351,300 draws/s vs 361,200): DrawRec is the limit. Retry
// once DrawRec is cheaper.
static bool AscDmaPipeEnabled() {
    static const bool on = [] {
        const bool enabled = Common::OptimisedPmFeature("ORBIS_ASC_DMA_PIPE");
        std::printf("GPU: async compute DmaData in order on the draw recording thread %s "
                    "(ORBIS_ASC_DMA_PIPE, with ORBIS_ASC_PIPE=1)\n",
                    enabled ? "on" : "off");
        std::fflush(stdout);
        return enabled;
    }();
    return on;
}

template <bool is_indirect>
Liverpool::Task Liverpool::ProcessCompute(std::span<const u32> acb, u32 vqid) {
    FIBER_ENTER(acb_task_name[vqid]);
    auto& queue = asc_queues[{vqid}];

    struct IndirectPatch {
        const PM4Header* header;
        VAddr indirect_addr;
    };
    boost::container::small_vector<IndirectPatch, 4> indirect_patches;

    auto base_addr = reinterpret_cast<VAddr>(acb.data());
    size_t acb_size = acb.size_bytes();
    // orbisport (2026-11-05, ORBIS_ASC_PIPE=1; off by default, enabled per game profile): compute
    // packets that cannot touch what the recording thread works on pass without draining it, and
    // ReleaseMem runs in order on the recording thread. TLOU with the draw pipe: ~40,000 compute
    // drains/s (ReleaseMem after nearly every dispatch), stage A waiting 42-49% in gameplay ->
    // no compute drains; heavy spot 41-43 -> ~46 FPS, lighter views 48-51.
    static const bool asc_pipe = [] {
        const char* env = std::getenv("ORBIS_ASC_PIPE");
        const bool on = env && env[0] == '1';
        std::printf("GPU: async compute packets pass the draw pipe without draining: %s "
                    "(Nop, AcquireMem, EventWrite, compute SetShReg, DispatchDirect, ReleaseMem in "
                    "order; ORBIS_ASC_PIPE)\n",
                    on ? "on" : "off");
        std::fflush(stdout);
        return on;
    }();
    const u32* acb_start = acb.data();
    const size_t acb_total_dw = acb.size();
    Pm4HistoryRing asc_history{};
    auto read_asc_dw = [&](size_t off_dw, u32& out) -> bool {
        if (off_dw >= acb_total_dw) {
            return false;
        }
        auto* memory = Core::Memory::Instance();
        if (memory &&
            memory->TryReadBacking(reinterpret_cast<void*>(base_addr + off_dw * sizeof(u32)), &out,
                                   sizeof(u32))) {
            return true;
        }
        out = acb_start[off_dw];
        return true;
    };
    auto try_recover_asc = [&](size_t cur_off_dw) -> bool {
        size_t resume_off = cur_off_dw;
        if (!TryRecoverPm4LateWrite(asc_history, cur_off_dw, acb_total_dw, false, !is_indirect,
                                    read_asc_dw, resume_off)) {
            return false;
        }
        if constexpr (!is_indirect) {
            const size_t rewound = cur_off_dw - resume_off;
            *queue.read_addr = (*queue.read_addr + queue.ring_size_dw -
                                (rewound % queue.ring_size_dw)) %
                               queue.ring_size_dw;
        }
        acb = std::span<const u32>{acb_start + resume_off, acb_total_dw - resume_off};
        return true;
    };

    while (!acb.empty()) {
        ProcessCommands();
        if (rasterizer && !asc_pipe) {
            rasterizer->DrainDrawPipe(Vulkan::DrawPipe::ReasonCompute); // spartanport: compute work uses the caches
        }

        auto* header = reinterpret_cast<const PM4Header*>(acb.data());
        u32 next_dw_off = header->type3.NumWords() + 1;

        // If we have a buffered packet, use it.
        if (queue.tmp_dwords > 0) [[unlikely]] {
            header = reinterpret_cast<const PM4Header*>(queue.tmp_packet.data());
            next_dw_off = header->type3.NumWords() + 1 - queue.tmp_dwords;
            std::memcpy(queue.tmp_packet.data() + queue.tmp_dwords, acb.data(),
                        next_dw_off * sizeof(u32));
            queue.tmp_dwords = 0;
        }

        // If the packet is split across ring boundary, buffer until next submission
        if (next_dw_off > acb.size()) [[unlikely]] {
            if constexpr (is_indirect) {
                const size_t cur_off_dw = size_t(acb.data() - acb_start);
                if (try_recover_asc(cur_off_dw)) {
                    continue;
                }
            }
            std::memcpy(queue.tmp_packet.data(), acb.data(), acb.size_bytes());
            queue.tmp_dwords = acb.size();
            if constexpr (!is_indirect) {
                *queue.read_addr += acb.size();
                *queue.read_addr %= queue.ring_size_dw;
            }
            break;
        }

        if (header->type == 2) {
            asc_history.Push(size_t(acb.data() - acb_start), std::bit_cast<u32>(*header), 1, false);
            // Type-2 packet are used for padding purposes
            next_dw_off = 1;
            acb = NextPacket(acb, next_dw_off);
            if constexpr (!is_indirect) {
                *queue.read_addr += next_dw_off;
                *queue.read_addr %= queue.ring_size_dw;
            }
            continue;
        }

        if (header->type != 3) {
            const size_t cur_off_dw = size_t(acb.data() - acb_start);
            if (try_recover_asc(cur_off_dw)) {
                continue;
            }
            asc_history.DumpLookback(read_asc_dw);
            // No other types of packets were spotted so far
            UNREACHABLE_MSG("Invalid PM4 type {}", header->type.Value());
        }

        const PM4ItOpcode opcode = header->type3.opcode;
        if (!IsKnownPm4Opcode(opcode, false)) {
            const size_t cur_off_dw = size_t(acb.data() - acb_start);
            if (try_recover_asc(cur_off_dw)) {
                continue;
            }
        }
        asc_history.Push(size_t(acb.data() - acb_start), std::bit_cast<u32>(*header), next_dw_off,
                         IsPm4SideEffecting(opcode));
        if (rasterizer && asc_pipe) {
            bool passes = false;
            switch (opcode) {
            case PM4ItOpcode::Nop:
            case PM4ItOpcode::AcquireMem: // ignored here
            case PM4ItOpcode::EventWrite: // ignored here
            case PM4ItOpcode::ReleaseMem: // in order on the recording thread (RunAscReleaseMem)
            case PM4ItOpcode::IndirectBuffer: // only a jump: its packets are checked one by one
                passes = true;
                break;
            case PM4ItOpcode::WaitRegMem: {
                // Met already, or by a fence queued on the pipe (written in stream order there):
                // no drain (as graphics WaitRegMem). Otherwise drain, then wait below.
                const auto* wait_reg_mem = reinterpret_cast<const PM4CmdWaitRegMem*>(header);
                u32 value;
                static const bool wr_no_drain = [] {
                    const char* e = std::getenv("ORBIS_WR_NO_DRAIN");
                    return e && e[0] == '1';
                }();
                passes = wr_no_drain || wait_reg_mem->Test(regs.reg_array) ||
                         (wait_reg_mem->mem_space.Value() == PM4CmdWaitRegMem::MemSpace::Memory &&
                          PendingFenceValue(wait_reg_mem->Address<VAddr>(), value) &&
                          wait_reg_mem->TestValue(value));
                break;
            }
            case PM4ItOpcode::SetShReg: {
                // Only the queue's compute registers (copied into each dispatch packet by value);
                // other SH registers land in the graphics state the recording thread mirrors.
                const auto* set_data = reinterpret_cast<const PM4CmdSetData*>(header);
                passes = set_data->reg_offset >= 0x200 &&
                         set_data->reg_offset <= (0x200 + sizeof(ComputeProgram) / 4);
                break;
            }
            case PM4ItOpcode::DispatchDirect:
                // Handed to the recording thread like graphics dispatches (DispatchDirect drains
                // itself when dispatches are not pipelined). Patched-indirect ones drain.
                passes = std::ranges::find(indirect_patches, header, &IndirectPatch::header) ==
                         indirect_patches.end();
                break;
            case PM4ItOpcode::DmaData: {
                const auto* dma_data = reinterpret_cast<const PM4DmaData*>(header);
                passes = AscDmaPipeEnabled() &&
                         !IsComputeDispatchPatch(dma_data, base_addr, acb_size);
                break;
            }
            default:
                break;
            }
            if (!passes) {
                rasterizer->DrainDrawPipe(Vulkan::DrawPipe::ReasonCompute);
                // Diagnostic (ORBIS_FRAME_STATS): which compute packets still drain, per 5 s.
                static std::array<std::atomic<u32>, 256> drains_by_opcode{};
                static std::atomic<u32> counted{0};
                static auto window = std::chrono::steady_clock::now();
                drains_by_opcode[static_cast<u8>(opcode)].fetch_add(1, std::memory_order_relaxed);
                if ((counted.fetch_add(1, std::memory_order_relaxed) & 1023) == 0 &&
                    OrbisStats::enabled) {
                    const auto now = std::chrono::steady_clock::now();
                    if (now - window >= std::chrono::seconds(5)) {
                        window = now;
                        std::string top;
                        for (u32 i = 0; i < 256; ++i) {
                            if (const u32 n = drains_by_opcode[i].exchange(0)) {
                                top += fmt::format(" {:#04x}:{}", i, n);
                            }
                        }
                        std::printf("Compute drains by opcode (5 s):%s\n", top.c_str());
                        std::fflush(stdout);
                    }
                }
            }
        }

        const auto* it_body = reinterpret_cast<const u32*>(header) + 1;
        switch (opcode) {
        case PM4ItOpcode::Nop: {
            const auto* nop = reinterpret_cast<const PM4CmdNop*>(header);
            break;
        }
        case PM4ItOpcode::IndirectBuffer: {
            const auto* indirect_buffer = reinterpret_cast<const PM4CmdIndirectBuffer*>(header);
            auto task = ProcessCompute<true>(
                {indirect_buffer->Address<const u32>(), indirect_buffer->ib_size}, vqid);
            RESUME_ASC(task, vqid);

            while (!task.handle.done()) {
                YIELD_ASC(vqid);
                RESUME_ASC(task, vqid);
            }
            break;
        }
        case PM4ItOpcode::DmaData: {
            const auto* dma_data = reinterpret_cast<const PM4DmaData*>(header);
            TraceDmaDataDst(vqid + 1, dma_data);
            if (dma_data->dst_addr_lo == 0x3022C || !rasterizer) {
                break;
            }
            ASSERT(dma_data->command.das == 0);
            if (asc_pipe && AscDmaPipeEnabled() &&
                !IsComputeDispatchPatch(dma_data, base_addr, acb_size)) {
                // In order on the recording thread (RunInOrder drains and runs it here itself
                // when the pipe is off).
                if (rasterizer->RunInOrder(&RunDmaData, dma_data, sizeof(PM4DmaData),
                                           OrbisToggle::PipelinedMemoryWrites) &&
                    (dma_data->dst_sel == DmaDataDst::Memory ||
                     dma_data->dst_sel == DmaDataDst::MemoryUsingL2)) {
                    rasterizer->NotePendingGpuWrite(dma_data->DstAddress<VAddr>(),
                                                    dma_data->NumBytes());
                }
                break;
            }
            if (dma_data->src_sel == DmaDataSrc::Data && dma_data->dst_sel == DmaDataDst::Gds) {
                rasterizer->FillBuffer(dma_data->dst_addr_lo, dma_data->NumBytes(), dma_data->data,
                                       true);
            } else if ((dma_data->src_sel == DmaDataSrc::Memory ||
                        dma_data->src_sel == DmaDataSrc::MemoryUsingL2) &&
                       dma_data->dst_sel == DmaDataDst::Gds) {
                rasterizer->CopyBuffer(dma_data->dst_addr_lo, dma_data->SrcAddress<VAddr>(),
                                       dma_data->NumBytes(), true, false);
            } else if (dma_data->src_sel == DmaDataSrc::Data &&
                       (dma_data->dst_sel == DmaDataDst::Memory ||
                        dma_data->dst_sel == DmaDataDst::MemoryUsingL2)) {
                rasterizer->FillBuffer(dma_data->DstAddress<VAddr>(), dma_data->NumBytes(),
                                       dma_data->data, false);
            } else if (dma_data->src_sel == DmaDataSrc::Gds &&
                       (dma_data->dst_sel == DmaDataDst::Memory ||
                        dma_data->dst_sel == DmaDataDst::MemoryUsingL2)) {
                rasterizer->CopyBuffer(dma_data->DstAddress<VAddr>(), dma_data->src_addr_lo,
                                       dma_data->NumBytes(), false, true);
            } else if ((dma_data->src_sel == DmaDataSrc::Memory ||
                        dma_data->src_sel == DmaDataSrc::MemoryUsingL2) &&
                       (dma_data->dst_sel == DmaDataDst::Memory ||
                        dma_data->dst_sel == DmaDataDst::MemoryUsingL2)) {
                const u32 num_bytes = dma_data->NumBytes();
                const VAddr src_addr = dma_data->SrcAddress<VAddr>();
                const VAddr dst_addr = dma_data->DstAddress<VAddr>();
                const PM4Header* header =
                    reinterpret_cast<const PM4Header*>(dst_addr - sizeof(PM4Header));
                if (dst_addr >= base_addr && dst_addr < base_addr + acb_size &&
                    num_bytes == sizeof(PM4CmdDispatchIndirect::GroupDimensions) &&
                    header->type == 3 && header->type3.opcode == PM4ItOpcode::DispatchDirect) {
                    indirect_patches.emplace_back(header, src_addr);
                } else {
                    rasterizer->CopyBuffer(dst_addr, src_addr, num_bytes, false, false);
                }
            } else {
                UNREACHABLE_MSG("WriteData src_sel = {}, dst_sel = {}", u32(dma_data->src_sel),
                                u32(dma_data->dst_sel));
            }
            break;
        }
        case PM4ItOpcode::AcquireMem: {
            break;
        }
        case PM4ItOpcode::Rewind: {
            if (!rasterizer) {
                break;
            }
            const PM4CmdRewind* rewind = reinterpret_cast<const PM4CmdRewind*>(header);
            while (!rewind->Valid()) {
                YIELD_ASC(vqid);
            }
            break;
        }
        case PM4ItOpcode::SetShReg: {
            const auto* set_data = reinterpret_cast<const PM4CmdSetData*>(header);
            const auto set_size = (header->type3.NumWords() - 1) * sizeof(u32);

            if (set_data->reg_offset >= 0x200 &&
                set_data->reg_offset <= (0x200 + sizeof(ComputeProgram) / 4)) {
                ASSERT(set_size <= sizeof(ComputeProgram));
                auto* addr = reinterpret_cast<u32*>(&mapped_queues[vqid + 1].cs_state) +
                             (set_data->reg_offset - 0x200);
                std::memcpy(addr, header + 2, set_size);
            } else {
                std::memcpy(&regs.reg_array[Regs::ShRegWordOffset + set_data->reg_offset],
                            header + 2, set_size);
                // spartanport: interleaves with the graphics stream at an unpredictable point, so
                // draw-preparation workers cannot reproduce it: make their checksums differ.
                gfx_reg_checksum = HashRegisterPacket(gfx_reg_checksum ^ 0xA5C0A5C0A5C0ull,
                                                      reinterpret_cast<const u32*>(header),
                                                      header->type3.NumWords() + 1);
            }
            break;
        }
        case PM4ItOpcode::SetQueueReg: {
            const auto* set_data = reinterpret_cast<const PM4CmdSetQueueReg*>(header);
            LOG_WARNING(Render, "Encountered compute SetQueueReg: vqid = {}, reg_offset = {:#x}",
                        set_data->vqid.Value(), set_data->reg_offset.Value());
            break;
        }
        case PM4ItOpcode::DispatchDirect: {
            const auto* dispatch_direct = reinterpret_cast<const PM4CmdDispatchDirect*>(header);
            NoteAscDispatch();
            Vulkan::g_dispatch_queue = vqid;
            if (auto it = std::ranges::find(indirect_patches, header, &IndirectPatch::header);
                it != indirect_patches.end()) {
                const auto size = sizeof(PM4CmdDispatchIndirect::GroupDimensions);
                rasterizer->DispatchIndirect(it->indirect_addr, 0, size);
                break;
            }
            auto& cs_program = GetCsRegs();
            cs_program.dim_x = dispatch_direct->dim_x;
            cs_program.dim_y = dispatch_direct->dim_y;
            cs_program.dim_z = dispatch_direct->dim_z;
            cs_program.dispatch_initiator = dispatch_direct->dispatch_initiator;
            if (DebugState.DumpingCurrentReg()) {
                DebugState.PushRegsDumpCompute(base_addr, reinterpret_cast<uintptr_t>(header),
                                               cs_program);
            }
            if (!rasterizer || (cs_program.dispatch_initiator & 1) == 0) {
                break;
            }
            const auto cmd_address = reinterpret_cast<const void*>(header);
            rasterizer->ScopeMarker("asc[{}]:{}:DispatchDirect",
                                    fmt::make_format_args(vqid, cmd_address), [&] {
                                        // orbisport: GPU write trace -> game call
                                        VideoCore::SetGpuWriteTracePacket(
                                            reinterpret_cast<u64>(header));
                                        rasterizer->DispatchDirect();
                                        VideoCore::SetGpuWriteTracePacket(0);
                                    });
            break;
        }
        case PM4ItOpcode::DispatchIndirect: {
            const auto* dispatch_indirect =
                reinterpret_cast<const PM4CmdDispatchIndirectMec*>(header);
            auto& cs_program = GetCsRegs();
            const auto ib_address = dispatch_indirect->Address<VAddr>();
            const auto size = sizeof(PM4CmdDispatchIndirect::GroupDimensions);
            if (DebugState.DumpingCurrentReg()) {
                DebugState.PushRegsDumpCompute(base_addr, reinterpret_cast<uintptr_t>(header),
                                               cs_program);
            }
            if (!rasterizer || (cs_program.dispatch_initiator & 1) == 0) {
                break;
            }
            const auto cmd_address = reinterpret_cast<const void*>(header);
            Vulkan::g_dispatch_queue = vqid;
            rasterizer->ScopeMarker("asc[{}]:{}:DispatchIndirect",
                                    fmt::make_format_args(vqid, cmd_address),
                                    [&] { rasterizer->DispatchIndirect(ib_address, 0, size); });
            break;
        }
        case PM4ItOpcode::WriteData: {
            // spartanport: copies deferred to the recording thread precede writes the guest sees, and
            // so do graphics fences deferred to it (the pipe was drained before this packet).
            if (rasterizer) {
                rasterizer->WaitHostCopies();
                rasterizer->WaitDeferredSignals();
            }
            const auto* write_data = reinterpret_cast<const PM4CmdWriteData*>(header);
            ASSERT(write_data->dst_sel.Value() == 2 || write_data->dst_sel.Value() == 5);
            const u32 data_size = (header->type3.count.Value() - 2) * 4;
            TraceWriteDataDst(vqid + 1, write_data, data_size / 4);
            if (!write_data->wr_one_addr.Value()) {
                std::memcpy(write_data->Address<void*>(), write_data->data, data_size);
                if (rasterizer) {
                    rasterizer->NoteGuestWrite(write_data->Address<u64>(), data_size, VideoCore::EpochSource::WriteData);
                }
            } else {
                UNREACHABLE();
            }
            break;
        }
        case PM4ItOpcode::MemSemaphore: {
            const auto* mem_semaphore = reinterpret_cast<const PM4CmdMemSemaphore*>(header);
            if (mem_semaphore->IsSignaling()) {
                mem_semaphore->Signal();
            } else {
                while (!mem_semaphore->Signaled()) {
                    YIELD_ASC(vqid);
                }
                mem_semaphore->Decrement();
                OrbisStats::sync_waitregmem.fetch_add(1, std::memory_order_relaxed);
            }
            break;
        }
        case PM4ItOpcode::WaitRegMem: {
            const auto* wait_reg_mem = reinterpret_cast<const PM4CmdWaitRegMem*>(header);
            ASSERT(wait_reg_mem->engine.Value() == PM4CmdWaitRegMem::Engine::Me);
            // orbisport (2026-11-05): a fence queued on the draw pipe counts as written (the
            // recording thread runs everything in stream order), as for graphics WaitRegMem.
            if (u32 value; asc_pipe && rasterizer &&
                           wait_reg_mem->mem_space.Value() == PM4CmdWaitRegMem::MemSpace::Memory &&
                           PendingFenceValue(wait_reg_mem->Address<VAddr>(), value) &&
                           wait_reg_mem->TestValue(value)) {
                OrbisStats::sync_waitregmem.fetch_add(1, std::memory_order_relaxed);
                break;
            }
            {
                // orbisport (2026-11-13, Ghost of Tsushima's compute-ring freeze): a wait still
                // unmet after 2 s is logged once with what it waits for and the value it sees.
                const auto wait_start = std::chrono::steady_clock::now();
                bool reported = false;
                while (!wait_reg_mem->Test(regs.reg_array)) {
                    if (!reported && std::chrono::steady_clock::now() - wait_start > std::chrono::seconds(2)) {
                        reported = true;
                        const bool mem = wait_reg_mem->mem_space.Value() == PM4CmdWaitRegMem::MemSpace::Memory;
                        const VAddr addr = mem ? wait_reg_mem->Address<VAddr>() : 0;
                        const u32 current = mem ? *reinterpret_cast<const volatile u32*>(addr) : 0u;
                        std::printf("GPU: compute queue %u WAIT_REG_MEM unmet for 2 s: %s %#llx, function %u, "
                                    "reference %#x, mask %#x, current %#x\n",
                                    vqid + 1, mem ? "memory" : "register",
                                    static_cast<unsigned long long>(mem ? addr : VAddr(wait_reg_mem->Reg())),
                                    u32(wait_reg_mem->function.Value()), wait_reg_mem->ref,
                                    wait_reg_mem->mask, current);
                        std::fflush(stdout);
                    }
                    YIELD_ASC(vqid);
                }
            }
            OrbisStats::sync_waitregmem.fetch_add(1, std::memory_order_relaxed);
            OrbisStats::sync_waitregmem.fetch_add(1, std::memory_order_relaxed);
            break;
        }
        case PM4ItOpcode::ReleaseMem: {
            const auto remaining = NextPacket(acb, next_dw_off);
            // orbisport (2026-11-13): ORBIS_ASC_IRQ_EVERY=1 raises the interrupt of every RELEASE_MEM
            // that asks for one (default: only the last of a run, as before). Ghost of Tsushima's
            // compute rings stopped being fed (no doorbell for a round's work) while the GPU thread
            // was idle: a merged interrupt may leave the game's completion thread waiting.
            static const bool irq_every = [] {
                const char* e = std::getenv("ORBIS_ASC_IRQ_EVERY");
                const bool on = e && e[0] == '1';
                if (on) {
                    std::printf("GPU: every compute RELEASE_MEM interrupt raised (ORBIS_ASC_IRQ_EVERY=1)\n");
                    std::fflush(stdout);
                }
                return on;
            }();
            const bool signal_irq = irq_every || !HasSubsequentReleaseMem(remaining);
            if (rasterizer && asc_pipe) {
                // orbisport (2026-11-05): in order on the recording thread, no drain (see
                // RunAscReleaseMem). Runs here, drained, when the pipe is off.
                const AscReleaseMem rm{*reinterpret_cast<const PM4CmdReleaseMem*>(header),
                                       queue.pipe_id, signal_irq};
                if (rasterizer->TakeAwaitedFlush()) { // before the label (ORBIS_FLUSH_AWAITED)
                    rasterizer->FlushInOrder();
                }
                if (rasterizer->RunInOrder(&RunAscReleaseMem, &rm, sizeof(rm))) {
                    NotePendingReleaseMem(rm.packet);
                }
                if (FlushAtLabels()) {
                    rasterizer->FlushInOrder();
                }
                break;
            }
            // spartanport: copies deferred to the recording thread precede writes the guest sees, and
            // so do graphics fences deferred to it (the pipe was drained before this packet).
            if (rasterizer) {
                rasterizer->WaitHostCopies();
                rasterizer->WaitDeferredSignals();
            }
            const auto* release_mem = reinterpret_cast<const PM4CmdReleaseMem*>(header);
            if (rasterizer) {
                // orbisport: small GPU-written buffers go back to guest memory at fences.
                rasterizer->FenceWriteback();
                rasterizer->ProcessDownloadImages();
                // ORBIS_FLUSH_AWAITED: this path writes the label right here (pipe drained, e.g.
                // inFamous: ORBIS_ASC_PIPE off), so the awaited writer is submitted synchronously
                // first; the guest can only read after it is on the GPU (and the hot-window
                // prefetch is queued behind it).
                if (rasterizer->TakeAwaitedFlush()) {
                    rasterizer->Flush();
                }
            }
            release_mem->SignalFence(
                // orbisport: a plain store into a page the GPU wrote faulted and drained the
                // GPU (~22% of the GPU thread in gameplay). The value now goes into the GPU's
                // copy in command order and into the guest's copy directly, so both agree; a
                // page the GPU did not write takes the old store (a cheap CPU-modified fault).
                // ORBIS_FENCE_GPU_WRITE=0 restores the old store everywhere.
                [this](void* address, u64 value, u32 num_bytes) {
                    OrbisStats::sync_releasemem.fetch_add(1, std::memory_order_relaxed);
                    memmap_note_gpu_label(reinterpret_cast<uint64_t>(address), num_bytes);
                    const VAddr addr = reinterpret_cast<VAddr>(address);
                    OrbisWriteLog::Note(addr, &value, num_bytes, OrbisWriteLog::Fence);
                    if (rasterizer && rasterizer->WriteFenceToGpuCopy(addr, value, num_bytes) &&
                        Core::Memory::Instance()->TryWriteBacking(address, &value, num_bytes)) {
                        rasterizer->NoteGuestWrite(addr, num_bytes, VideoCore::EpochSource::ReleaseMem);
                        return;
                    }
                    std::memcpy(address, &value, num_bytes);
                    if (rasterizer) {
                        rasterizer->NoteGuestWrite(addr, num_bytes, VideoCore::EpochSource::ReleaseMem);
                    }
                },
                [pipe_id = queue.pipe_id, signal_irq] {
                    if (signal_irq) {
                        Platform::IrqC::Instance()->Signal(static_cast<Platform::InterruptId>(pipe_id));
                    }
                },
                [this](VAddr dst, u16 gds_index, u16 num_dwords) {
                    rasterizer->CopyBuffer(dst, gds_index, num_dwords * sizeof(u32), false, true);
                });
            if (rasterizer && FlushAtLabels()) {
                rasterizer->FlushInOrder();
            }
            break;
        }
        case PM4ItOpcode::EventWrite: {
            // const auto* event = reinterpret_cast<const PM4CmdEventWrite*>(header);
            break;
        }
        default:
            asc_history.DumpLookback(read_asc_dw);
            UNREACHABLE_MSG("Unknown PM4 type 3 opcode {:#x} with count {}",
                            static_cast<u32>(opcode), header->type3.NumWords());
        }

        acb = NextPacket(acb, next_dw_off);

        if constexpr (!is_indirect) {
            *queue.read_addr += next_dw_off;
            *queue.read_addr %= queue.ring_size_dw;
        }
    }

    FIBER_EXIT;
}

Liverpool::CmdBuffer Liverpool::CopyCmdBuffers(std::span<const u32> dcb, std::span<const u32> ccb) {
    auto& queue = mapped_queues[GfxQueueId];
    // orbisport (2026-11-05): the start-over SubmitDone deferred (see there), once the copies are
    // unused. A full area waits for the GPU thread instead of writing past the reserved space
    // (spans into the vectors must not move).
    if (copy_rewind_pending.load(std::memory_order_acquire)) {
        std::scoped_lock lk{submit_mutex};
        if (copy_rewind_pending && CopiesUnused()) {
            queue.dcb_buffer_offset = 0;
            queue.ccb_buffer_offset = 0;
            copy_rewind_pending = false;
        }
    }
    if (queue.dcb_buffer_offset + dcb.size() > queue.dcb_buffer.capacity() ||
        queue.ccb_buffer_offset + ccb.size() > queue.ccb_buffer.capacity()) {
        const auto wait_start = std::chrono::steady_clock::now();
        const u32 used = queue.dcb_buffer_offset;
        std::unique_lock lk{submit_mutex};
        submit_cv.wait(lk, [this] { return CopiesUnused(); });
        queue.dcb_buffer_offset = 0;
        queue.ccb_buffer_offset = 0;
        copy_rewind_pending = false;
        const u64 n = ++copy_area_waits;
        if (n <= 8 || (n & 255) == 0) {
            std::printf("Command copy area full (%u + %zu dwords): waited %.1f ms for the GPU thread "
                        "(%llu times; %llu start-overs deferred so far)\n",
                        used, dcb.size(),
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                  wait_start)
                            .count(),
                        (unsigned long long)n, (unsigned long long)copy_rewinds_deferred);
            std::fflush(stdout);
        }
    }
    u32 prev_dcb_buffer_offset = queue.dcb_buffer_offset;
    u32 prev_ccb_buffer_offset = queue.ccb_buffer_offset;

    if (!dcb.empty()) {
        std::memcpy(queue.dcb_buffer.data() + queue.dcb_buffer_offset, dcb.data(),
                    dcb.size_bytes());
        VideoCore::NoteCmdBufferCopy(
            reinterpret_cast<u64>(queue.dcb_buffer.data() + queue.dcb_buffer_offset),
            dcb.size_bytes(), reinterpret_cast<u64>(dcb.data()));
        queue.dcb_buffer_offset += dcb.size();
        dcb = std::span<const u32>{queue.dcb_buffer.begin() + prev_dcb_buffer_offset,
                                   queue.dcb_buffer.begin() + queue.dcb_buffer_offset};
    }

    if (!ccb.empty()) {
        std::memcpy(queue.ccb_buffer.data() + queue.ccb_buffer_offset, ccb.data(),
                    ccb.size_bytes());
        queue.ccb_buffer_offset += ccb.size();
        ccb = std::span<const u32>{queue.ccb_buffer.begin() + prev_ccb_buffer_offset,
                                   queue.ccb_buffer.begin() + queue.ccb_buffer_offset};
    }

    return std::make_pair(dcb, ccb);
}

void Liverpool::SubmitGfx(std::span<const u32> dcb, std::span<const u32> ccb,
                          std::shared_ptr<const GnmSubmitBatchInfo> batch_info) {
    auto& queue = mapped_queues[GfxQueueId];
    ChainSubmit();   // orbisport (frame chain)

    const auto this_tid = std::this_thread::get_id();
    {
        std::scoped_lock t_lock{s_submit_threads_mutex};
        s_submit_thread_ids.insert(this_tid);
        if (s_last_submit_tid != std::thread::id{} && s_last_submit_tid != this_tid) {
            s_thread_switches.fetch_add(1, std::memory_order_relaxed);
        }
        s_last_submit_tid = this_tid;
    }

    const u64 guest_dcb = reinterpret_cast<uintptr_t>(dcb.data());
    const auto submit_time = std::chrono::steady_clock::now();

    u32 submit_first_word = 0;
    bool has_submit_first_word = false;
    if (!dcb.empty()) {
        submit_first_word = dcb[0];
        has_submit_first_word = true;
    }

    if (EmulatorSettings.IsCopyGpuBuffers()) {
        std::tie(dcb, ccb) = CopyCmdBuffers(dcb, ccb);
    }

    // The copy for the draw preparation workers is made before taking the queue lock, which
    // the GPU thread needs to pick up work.
    auto* draw_prep = rasterizer ? &rasterizer->GetDrawPreparation() : nullptr;
    auto prep_submission = draw_prep ? draw_prep->Build(dcb) : nullptr;
    {
        // Numbering, enqueueing and queueing under one lock keep the three orders identical.
        std::scoped_lock lock{queue.m_access};
        u64 seq = NoSeq;
        if (draw_prep) {
            seq = gfx_submit_seq++;
            draw_prep->Enqueue(seq, std::move(prep_submission));
        }
        auto task = ProcessGraphics(dcb, ccb, seq, guest_dcb, submit_time,
                                    /*is_nested=*/false, /*parent_guest_dcb=*/0, /*parent_ib_offset_dw=*/0,
                                    batch_info, submit_first_word, has_submit_first_word);
        queue.submits.emplace(task.handle);
        gfx_submits_queued.fetch_add(1, std::memory_order_relaxed); // ORBIS_FRAMES_IN_FLIGHT
    }

    std::scoped_lock lk{submit_mutex};
    ++num_submits;
    work_retired = false;
    submit_cv.notify_one();
}

void Liverpool::SubmitAsc(u32 gnm_vqid, std::span<const u32> acb) {
    ASSERT_MSG(gnm_vqid > 0 && gnm_vqid < NumTotalQueues, "Invalid virtual ASC queue index");
    auto& queue = mapped_queues[gnm_vqid];

    const auto vqid = gnm_vqid - 1;
    const auto& task = ProcessCompute(acb, vqid);
    {
        std::scoped_lock lock{queue.m_access};
        queue.submits.emplace(task.handle);
    }

    std::scoped_lock lk{submit_mutex};
    num_mapped_queues = std::max(num_mapped_queues, gnm_vqid + 1);
    ++num_submits;
    work_retired = false;
    submit_cv.notify_one();
}

} // namespace AmdGpu
