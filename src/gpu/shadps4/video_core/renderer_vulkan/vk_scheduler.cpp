#include "video_core/amdgpu/label_readback.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
// SPDX-FileCopyrightText: Copyright 2025 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <thread>
#include <array>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <unordered_map>
#ifndef _WIN32
#include <dlfcn.h>
#endif
#include <functional>

#include "orbis_copy.h"
#include "video_core/renderer_vulkan/vk_gpu_profiler.h"
#include "orbis_toggles.h"
#include "video_core/renderer_vulkan/vk_wait_diagnostics.h"
#include "common/assert.h"
#include "common/debug.h"
#include "common/thread.h"
#include "imgui/renderer/texture_manager.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "orbis_threads.h"

namespace VideoCore {
u64 GetTextureCacheMemoryUsage();
u64 GetArenaResidency();
}

namespace Vulkan {

std::mutex Scheduler::submit_mutex;

void DumpRecentUploads(); // vk_runtime.cpp

// Also called by the sparse-bind submit (buffer_cache.cpp SubmitPendingArenaBinds), which can be
// the first place a lost device is noticed.
void ReportFatalDeviceLost(const Vulkan::Instance& instance) {
    const u64 heap_usage_mb = instance.CanReportMemoryUsage() ? (instance.GetDeviceMemoryUsage() >> 20) : 0;
    const u64 heap_budget_mb = instance.CanReportMemoryUsage() ? (instance.GetDeviceMemoryBudgetNow() >> 20) : 0;
    const u64 tex_cache_mb = VideoCore::GetTextureCacheMemoryUsage() >> 20;
    const u64 arena_mb = VideoCore::GetArenaResidency() >> 20;
    std::fprintf(stderr, "FATAL: Device lost during submit! VRAM state: device-local heap %llu / %llu MiB, "
                         "texture cache %llu MiB, arena residency %llu MiB\n",
                 (unsigned long long)heap_usage_mb, (unsigned long long)heap_budget_mb,
                 (unsigned long long)tex_cache_mb, (unsigned long long)arena_mb);
    std::fflush(stderr);

    instance.DumpDeviceFaultInfo();
    instance.DumpCheckpointData();
    DumpRecentUploads();
    Rasterizer::DumpRecentDraws();
    AmdGpu::DumpLabelGatingCrashContext(0, 0);
}

bool Scheduler::SourceCheckpointsOn() {
    static const bool on = [] {
        const char* e = std::getenv("ORBIS_GPU_CHECKPOINTS");
        const bool want = e && *e == '2';
        const bool have = VULKAN_HPP_DEFAULT_DISPATCHER.vkCmdSetCheckpointNV != nullptr;
        if (want) {
            std::printf("GPU: checkpoints before every recorded command, with its source line %s "
                        "(ORBIS_GPU_CHECKPOINTS=2, debug)\n",
                        have ? "on" : "unavailable (no VK_NV_device_diagnostic_checkpoints)");
            std::fflush(stdout);
        }
        return want && have;
    }();
    return on;
}

namespace {
struct SourceCommand {
    u64 seq;
    const char* file;
    u32 line;
    u64 tag;
};
constexpr u64 SOURCE_RING = 65536; // 4096 was too short: GoT's gameplay hang left the GPU ~4,800 commands behind
std::array<SourceCommand, SOURCE_RING> s_source_ring{};
std::atomic<u64> s_source_seq{0};
const char* BaseName(const char* file) {
    const char* base = file;
    for (const char* p = file; p && *p; ++p) {
        if (*p == '/' || *p == '\\') base = p + 1;
    }
    return base ? base : "?";
}
} // namespace

u64 Scheduler::NoteSourceCommand(const char* file, u32 line) {
    const u64 seq = s_source_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    s_source_ring[seq % SOURCE_RING] =
        SourceCommand{seq, file, line, source_command_tag.load(std::memory_order_relaxed)};
    return seq & 0x3fffffffffffffffull;
}

void Scheduler::DumpSourceCheckpoints(u64 started_marker, u64 finished_marker) {
    const u64 started = started_marker & 0x3fffffffffffffffull;
    const u64 finished = finished_marker & 0x3fffffffffffffffull;
    const u64 newest = s_source_seq.load();
    std::fprintf(stderr, "=== Recorded commands from the last finished (#%llu) to the last started "
                         "(#%llu); newest recorded #%llu ===\n",
                 (unsigned long long)finished, (unsigned long long)started,
                 (unsigned long long)newest);
    if (!started || !finished || started < finished || newest - finished >= SOURCE_RING) {
        std::fprintf(stderr, "  (outside the ring)\n");
        return;
    }
    const u64 lo = finished > 3 ? finished - 3 : 1;
    const u64 hi = std::min(started + 3, newest);
    u64 shown = 0;
    for (u64 s = lo; s <= hi; ++s) {
        if (s > finished + 40 && s + 10 < started) {   // long windows: head and tail
            if (!shown++) std::fprintf(stderr, "  ...\n");
            continue;
        }
        const auto& c = s_source_ring[s % SOURCE_RING];
        if (c.seq != s) continue;
        const u64 t = c.tag;
        const unsigned kind = unsigned(t >> 62);
        std::fprintf(stderr, "  %s#%llu %s:%u  (in %s #%llu, shader %08llx)\n",
                     s == finished ? "FINISHED " : s == started ? "STARTED  " : "         ",
                     (unsigned long long)s, BaseName(c.file), c.line,
                     kind == 1 ? "dispatch" : kind == 2 ? "draw" : "-",
                     (unsigned long long)((t >> 32) & 0x3fffffffull),
                     (unsigned long long)(t & 0xffffffffull));
    }
    std::fflush(stderr);
}

Scheduler::Scheduler(const Instance& instance, bool threaded_recording)
    : instance{instance}, work_semaphore{instance}, command_pool{instance, &work_semaphore} {
    // spartanport: ORBIS_VK_RECORD_THREAD=0 records on the calling thread.
    const char* env = std::getenv("ORBIS_VK_RECORD_THREAD");
    if (threaded_recording && !(env && env[0] == '0')) {
        record_chunk = AcquireChunk();
        recorder_thread = std::jthread(std::bind_front(&Scheduler::RecorderThread, this));
        recording_threaded = true;
    }
    const char* env_timing = std::getenv("ORBIS_GPU_SUBMIT_TIMING");
    submit_timing_enabled = env_timing && env_timing[0] == '1';
    if (submit_timing_enabled) {
        timestamp_period_ns = instance.GetPhysicalDevice().getProperties().limits.timestampPeriod;
        std::printf("GPU: submit timing enabled (ORBIS_GPU_SUBMIT_TIMING=1, timestampPeriod=%.2f ns)\n",
                    timestamp_period_ns);
        std::fflush(stdout);
        const vk::QueryPoolCreateInfo qp_info = {
            .queryType = vk::QueryType::eTimestamp,
            .queryCount = NUM_TIMING_SLOTS * 2,
        };
        const auto [qp_res, qp] = instance.GetDevice().createQueryPool(qp_info);
        if (qp_res == vk::Result::eSuccess) {
            timing_query_pool = qp;
        }
        last_timing_report = std::chrono::steady_clock::now();
    }
#if TRACY_GPU_ENABLED
    profiler_scope = reinterpret_cast<tracy::VkCtxScope*>(std::malloc(sizeof(tracy::VkCtxScope)));
#endif
    AllocateWorkerCommandBuffers();
    priority_pending_ops_thread =
        std::jthread(std::bind_front(&Scheduler::PriorityPendingOpsThread, this));
}

Scheduler::~Scheduler() {
    if (recorder_thread.joinable()) {
        SyncRecording();
        recorder_thread.request_stop();
        recorder_cv.notify_all();
        recorder_thread.join();
    }
    if (timing_query_pool) {
        instance.GetDevice().destroyQueryPool(timing_query_pool);
        timing_query_pool = vk::QueryPool{};
    }
#if TRACY_GPU_ENABLED
    std::free(profiler_scope);
#endif
}

bool Scheduler::FullBarriers() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_FULL_BARRIERS");
        const bool on = env && env[0] == '1';
        if (on) {
            // In last_run.log whatever the GPU log level, so a tester's log shows the mode.
            std::printf("GPU: full barriers on (ORBIS_FULL_BARRIERS=1)\n");
        }
        return on;
    }();
    return enabled;
}

void Scheduler::RecordFullBarrier(vk::CommandBuffer cmdbuf) {
    const vk::MemoryBarrier2 barrier{
        .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
        .srcAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
        .dstStageMask = vk::PipelineStageFlagBits2::eAllCommands,
        .dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite,
    };
    cmdbuf.pipelineBarrier2(vk::DependencyInfo{
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &barrier,
    });
}

void Scheduler::BeginRendering(const RenderState& new_state) {
    if (is_rendering && render_state == new_state) {
        return;
    }
    EndRendering();
    num_distinct_render_passes.fetch_add(1, std::memory_order_relaxed); { static std::atomic<u64> c_depth{0}, c_color{0}, c_size{0}, c_count{0}, c_other{0}, c_total{0}; const bool d = std::memcmp(&render_state.depth_stencil_attachment, &new_state.depth_stencil_attachment, sizeof(RenderAttachment)) != 0; const bool c = std::memcmp(render_state.color_attachments.data(), new_state.color_attachments.data(), sizeof(new_state.color_attachments)) != 0; const bool s = render_state.width != new_state.width || render_state.height != new_state.height || render_state.num_layers != new_state.num_layers; const bool n = render_state.num_color_attachments != new_state.num_color_attachments; const u64 t = c_total.fetch_add(1) + 1; if (d) c_depth.fetch_add(1); if (c) c_color.fetch_add(1); if (s) c_size.fetch_add(1); if (n) c_count.fetch_add(1); if (!d && !c && !s && !n) c_other.fetch_add(1); if ((t & 0x3FF) == 0) std::printf("Pass churn (1024 new): depth %llu color %llu size %llu count %llu other %llu\n", (unsigned long long)c_depth.load(), (unsigned long long)c_color.load(), (unsigned long long)c_size.load(), (unsigned long long)c_count.load(), (unsigned long long)c_other.load()); }
    is_rendering = true;
    render_state = new_state;

    std::array<vk::RenderingAttachmentInfo, 8> color_attachments;
    for (u32 i = 0; i < render_state.num_color_attachments; ++i) {
        const auto& cb = render_state.color_attachments[i];
        color_attachments[i] = vk::RenderingAttachmentInfo{
            .imageView = cb.image_view,
            .imageLayout = cb.image_layout,
            .loadOp = cb.is_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad,
            .storeOp = vk::AttachmentStoreOp::eStore,
            .clearValue = vk::ClearValue{.color = vk::ClearColorValue{.uint32 = cb.clear_value}},
        };
    }

    const auto& db = render_state.depth_stencil_attachment;
    const vk::RenderingAttachmentInfo depth_attachment = {
        .imageView = db.image_view,
        .imageLayout = db.image_layout,
        .loadOp = db.depth_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad,
        .storeOp = vk::AttachmentStoreOp::eStore,
        .clearValue =
            vk::ClearValue{.depthStencil = vk::ClearDepthStencilValue{.depth = std::bit_cast<float>(
                                                                          db.clear_value[0])}},
    };
    const vk::RenderingAttachmentInfo stencil_attachment = {
        .imageView = db.image_view,
        .imageLayout = db.image_layout,
        .loadOp = db.stencil_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad,
        .storeOp = vk::AttachmentStoreOp::eStore,
        .clearValue = vk::ClearValue{.depthStencil =
                                         vk::ClearDepthStencilValue{.stencil = db.clear_value[1]}},
    };

    const vk::RenderingInfo rendering_info = {
        .renderArea =
            {
                .offset = {0, 0},
                .extent = {render_state.width, render_state.height},
            },
        .layerCount = render_state.num_layers,
        .colorAttachmentCount = render_state.num_color_attachments,
        .pColorAttachments = color_attachments.data(),
        .pDepthAttachment = db.has_depth ? &depth_attachment : nullptr,
        .pStencilAttachment = db.has_stencil ? &stencil_attachment : nullptr,
    };

    if (!recording_threaded) {
        if (FullBarriers()) {
            RecordFullBarrier(current_cmdbuf);
        }
        current_cmdbuf.beginRendering(rendering_info);
        return;
    }
    // The attachment infos live on this stack frame: the recorded closure keeps copies.
    Record([info = rendering_info, color_attachments, depth_attachment,
            stencil_attachment](vk::CommandBuffer cmdbuf) mutable {
        info.pColorAttachments = color_attachments.data();
        if (info.pDepthAttachment) {
            info.pDepthAttachment = &depth_attachment;
        }
        if (info.pStencilAttachment) {
            info.pStencilAttachment = &stencil_attachment;
        }
        if (FullBarriers()) {
            RecordFullBarrier(cmdbuf);
        }
        cmdbuf.beginRendering(info);
    });
}

void Scheduler::EndRendering() {
    if (!is_rendering) {
        return;
    }
    is_rendering = false;
    Record([](vk::CommandBuffer cmdbuf) {
        cmdbuf.endRendering();
        if (FullBarriers()) {
            RecordFullBarrier(cmdbuf);
        }
    });
}

void Scheduler::TraceDirectRecording(void* caller) {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_RECORDER_TRACE");
        return env && env[0] == '1';
    }();
    if (!enabled) {
        return;
    }
    static std::mutex mutex;
    static std::unordered_map<void*, u64> callers;
    static u64 calls;
    std::scoped_lock lk{mutex};
    ++callers[caller];
    if (++calls % 2000) {
        return;
    }
    std::vector<std::pair<u64, void*>> top;
    for (const auto& [address, count] : callers) {
        top.emplace_back(count, address);
    }
    std::ranges::sort(top, std::greater{});
    for (size_t i = 0; i < std::min<size_t>(top.size(), 8); ++i) {
#ifdef _WIN32
        struct { const char* dli_fname; void* dli_fbase; } info{nullptr, nullptr};
#else
        Dl_info info{};
        dladdr(top[i].second, &info);
#endif
        std::printf("Recorder sync caller: %llu x %s+0x%lx\n",
                    static_cast<unsigned long long>(top[i].first),
                    info.dli_fname ? info.dli_fname : "?",
                    static_cast<unsigned long>(reinterpret_cast<uintptr_t>(top[i].second) -
                                               reinterpret_cast<uintptr_t>(info.dli_fbase)));
    }
    callers.clear();
}

std::unique_ptr<RecordChunk> Scheduler::AcquireChunk() {
    std::scoped_lock lk{recorder_mutex};
    if (free_chunks.empty()) {
        return std::make_unique<RecordChunk>();
    }
    auto chunk = std::move(free_chunks.back());
    free_chunks.pop_back();
    return chunk;
}

void Scheduler::SignalAfterHostCopies(std::function<void()> signal) {
    if (!IsRecordingDeferred()) {
        WaitHostCopies();
        signal();
        return;
    }
    OrbisCopy::FlushBatch();
    deferred_signals_issued.fetch_add(1, std::memory_order_relaxed);
    Record([signal = std::move(signal), done = deferred_signals_done](vk::CommandBuffer) mutable {
        OrbisCopy::AfterCopies([signal = std::move(signal), done = std::move(done)] {
            signal();
            done->fetch_add(1, std::memory_order_release);
        });
    });
    KickRecording(true);
}

void Scheduler::WaitDeferredSignals() {
    const u64 issued = deferred_signals_issued.load(std::memory_order_relaxed);
    if (deferred_signals_done->load(std::memory_order_acquire) >= issued ||
        OrbisToggle::Disabled(OrbisToggle::OrderedGuestWrites)) {
        return;
    }
    OrbisStats::WaitTimer timer{OrbisStats::host_copies_wait_ns};
    KickRecording(true);
    while (deferred_signals_done->load(std::memory_order_acquire) < issued) {
        // Helps the copy threads the signals wait for.
        OrbisCopy::WaitAsync();
        std::this_thread::yield();
    }
}

void Scheduler::WaitHostCopies() {
    if (host_copies_done.load(std::memory_order_acquire) < host_copies_issued) {
        OrbisStats::WaitTimer timer{OrbisStats::host_copies_wait_ns};
        OrbisStats::host_copy_waits.fetch_add(1, std::memory_order_relaxed);
        KickRecording(true);
        while (host_copies_done.load(std::memory_order_acquire) < host_copies_issued) {
            std::this_thread::yield();
        }
    }
    OrbisStats::WaitTimer timer{OrbisStats::copy_threads_wait_ns};
    OrbisCopy::WaitAsync();
}

void Scheduler::KickRecording(bool force) {
    if (!recording_threaded) {
        return;
    }
    // Callers kick where nobody holds the raw command buffer: deferral resumes.
    direct_mode = false;
    // Batches of tens of KiB keep the queue handoff cheap relative to the work it carries.
    if (!force && full_chunks.empty() && record_chunk->Size() < 32 * 1024) {
        return;
    }
    if (full_chunks.empty() && record_chunk->Empty()) {
        return;
    }
    bool wake;
    {
        std::scoped_lock lk{recorder_mutex};
        for (auto& chunk : full_chunks) {
            recorder_queue.push_back(std::move(chunk));
        }
        if (!record_chunk->Empty()) {
            recorder_queue.push_back(std::move(record_chunk));
        }
        wake = recorder_sleeping;
        queued_chunks.store(recorder_queue.size(), std::memory_order_release);
    }
    full_chunks.clear();
    // A busy recorder picks the new chunks up by itself: waking it is a syscall per draw.
    if (wake) {
        recorder_cv.notify_one();
    }
    if (!record_chunk) {
        record_chunk = AcquireChunk();
    }
}

void Scheduler::SyncRecording() {
    if (!recording_threaded) {
        return;
    }
    KickRecording(true);
    OrbisStats::WaitTimer timer{OrbisStats::sync_recording_ns};
    std::unique_lock lk{recorder_mutex};
    recorder_idle_cv.wait(lk, [this] { return recorder_queue.empty() && !recorder_busy; });
}

void Scheduler::RecorderThread(std::stop_token stoken) {
    Common::SetCurrentThreadName("spartanport:VkRecorder");
    // orbisport: the recorder runs above normal like the GPU command thread and DrawRec (see
    // vk_draw_pipe.h: on by default since 2026-11-10, ORBIS_PIPE_THREAD_PRIO=0 turns it off).
    if (const char* env = std::getenv("ORBIS_PIPE_THREAD_PRIO"); !(env && env[0] == '0')) {
        Common::SetCurrentThreadPriority(Common::ThreadPriority::High);
        std::printf("GPU: draw recording threads (DrawRec, VkRecorder) priority above normal "
                    "(ORBIS_PIPE_THREAD_PRIO=0 turns it off)\n");
    } else {
        std::printf("GPU: draw recording threads (DrawRec, VkRecorder) at normal priority "
                    "(ORBIS_PIPE_THREAD_PRIO=0)\n");
    }
    std::fflush(stdout);
    while (true) {
        // Spin briefly before sleeping: the next chunk usually follows within microseconds,
        // and a sleeping recorder costs the GPU thread a wake-up syscall per kick. With few
        // hardware threads (Steam Deck: 8) the spin would take time from guest threads.
        static const auto spin_time = std::chrono::microseconds(
            OrbisThreads::Available() >= 12 ? 200 : 20);
        const auto spin_until = std::chrono::steady_clock::now() + spin_time;
        for (u32 spins = 1; queued_chunks.load(std::memory_order_acquire) == 0; ++spins) {
            __builtin_ia32_pause();
            // The clock is read every 256 pauses, not per iteration.
            if (!(spins & 255) &&
                (stoken.stop_requested() || std::chrono::steady_clock::now() >= spin_until)) {
                break;
            }
        }
        std::unique_ptr<RecordChunk> chunk;
        {
            std::unique_lock lk{recorder_mutex};
            recorder_sleeping = true;
            recorder_cv.wait(lk, stoken, [this] { return !recorder_queue.empty(); });
            recorder_sleeping = false;
            if (recorder_queue.empty()) {
                return; // stop requested
            }
            chunk = std::move(recorder_queue.front());
            recorder_queue.pop_front();
            queued_chunks.store(recorder_queue.size(), std::memory_order_release);
            recorder_busy = true;
        }
        // current_cmdbuf only changes after SyncRecording(), which waits for this thread.
        chunk->Execute(current_cmdbuf);
        {
            std::scoped_lock lk{recorder_mutex};
            free_chunks.push_back(std::move(chunk));
            recorder_busy = false;
            if (recorder_queue.empty()) {
                recorder_idle_cv.notify_all();
            }
        }
    }
}

void Scheduler::Flush(SubmitInfo& info) {
    // When flushing, we only send data to the driver; no waiting is necessary.
    SubmitExecution(info);
}

void Scheduler::Flush() {
    SubmitInfo info{};
    Flush(info);
}

// orbisport (2026-10-27): a mid-frame submission that does not stall the pipeline. Flush() starts
// with SyncRecording(): the caller waits for the recording thread to finish every queued chunk,
// which serialised the GPU thread, the draw pipe and the recorder whenever we tried to submit
// before the end of a frame (inFamous: 2.8-3.4 FPS instead of 6.5-9). Here the owner-side steps of
// SubmitExecution run now, in order (submit callback: pending barriers and sparse binds; end of
// the render pass; next timeline tick; dynamic state re-emitted into the next command buffer), and
// the queue submission itself is a recorded command, last in its chunk: the recording thread ends
// the command buffer, submits it and begins the next one when it gets there, and its next chunk
// records into that one. Whoever needs the raw command buffer (CommandBuffer(), Flush(), Finish())
// calls SyncRecording() first and so sees it after every pending submission.
void Scheduler::FlushDeferred() {
    if (!IsRecordingDeferred()) {
        Flush();
        return;
    }
    SubmitInfo info{};
    if (on_submit) {
        // Under submit_mutex as in SubmitExecution: it queues sparse binds on the graphics queue,
        // which the recording thread (a pending marker) or the present thread may be submitting
        // to right now. Unlocked, the first run died silently in the driver (2026-10-27 04:51).
        std::scoped_lock lk{submit_mutex};
        on_submit(info);
    }
    EndRendering();
    const u64 next_tick = work_semaphore.CurrentTick();
    const PrologueBatch prologue =
        on_prologue_prepare ? on_prologue_prepare(next_tick) : PrologueBatch{};
    const u64 signal_value = work_semaphore.NextTick();
    dynamic_state.Invalidate();
    // Owner side, like dynamic_state.Invalidate(): everything recorded after this point goes into
    // the next command buffer, so per-command-buffer dedups (index bind, push constants) must start
    // over now. BeginCommandRecording also bumps it, but on the recording thread when it reaches
    // the marker, after the owner may have recorded (and deduplicated) the next draws (2026-11-09).
    cmdbuf_generation.fetch_add(1, std::memory_order_release);
    Record([this, info, signal_value, prologue](vk::CommandBuffer cmdbuf) mutable {
        // Guest memory copied into staging by the copy threads, read by this submission.
        OrbisCopy::WaitAsync();
        // orbisport: the constant ring copies (ORBIS_RING_ASYNC) this submission binds.
        OrbisCopy::WaitSharedCopies();
        EndCommandRecording(cmdbuf, signal_value);
        Check(cmdbuf.end());
        std::array<vk::CommandBuffer, 2> cmdbufs{VK_NULL_HANDLE, cmdbuf};
        u32 cmdbuf_count = 1U;
        const vk::CommandBuffer* submit_cmdbufs = &cmdbuf;
        if (!prologue.Empty() && on_prologue_record) {
            vk::CommandBuffer prologue_cmdbuf = command_pool.Commit();
            const vk::CommandBufferBeginInfo pbegin = {
                .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
            };
            Check(prologue_cmdbuf.begin(pbegin));
            on_prologue_record(prologue_cmdbuf, prologue);
            Check(prologue_cmdbuf.end());
            cmdbufs[0] = prologue_cmdbuf;
            cmdbuf_count = 2U;
            submit_cmdbufs = cmdbufs.data();
        }
        info.AddSignal(work_semaphore.Handle(), signal_value);
        static constexpr std::array<vk::PipelineStageFlags, 4> wait_stage_masks = {
            vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eAllCommands,
            vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eAllCommands,
        };
        const vk::TimelineSemaphoreSubmitInfo timeline_si = {
            .waitSemaphoreValueCount = info.num_wait_semas,
            .pWaitSemaphoreValues = info.wait_ticks.data(),
            .signalSemaphoreValueCount = info.num_signal_semas,
            .pSignalSemaphoreValues = info.signal_ticks.data(),
        };
        const vk::SubmitInfo submit_info = {
            .pNext = &timeline_si,
            .waitSemaphoreCount = info.num_wait_semas,
            .pWaitSemaphores = info.wait_semas.data(),
            .pWaitDstStageMask = wait_stage_masks.data(),
            .commandBufferCount = cmdbuf_count,
            .pCommandBuffers = submit_cmdbufs,
            .signalSemaphoreCount = info.num_signal_semas,
            .pSignalSemaphores = info.signal_semas.data(),
        };
        {
            std::scoped_lock lk{submit_mutex};
            const auto result = instance.GetGraphicsQueue().submit(submit_info, info.fence);
            if (result == vk::Result::eErrorDeviceLost) {
                ReportFatalDeviceLost(instance);
            }
            ASSERT_MSG(result != vk::Result::eErrorDeviceLost, "Device lost during submit");
        }
        NoteSubmittedTick(signal_value);
        work_semaphore.Refresh();
        // The next chunk records into this one (RecorderThread reads current_cmdbuf per chunk).
        current_cmdbuf = command_pool.Commit();
        const vk::CommandBufferBeginInfo begin_info = {
            .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
        };
        Check(current_cmdbuf.begin(begin_info));
        BeginCommandRecording(current_cmdbuf);
    });
    // The marker must end its chunk: a chunk executes into the command buffer current when it starts.
    full_chunks.push_back(std::move(record_chunk));
    record_chunk = AcquireChunk();
    KickRecording(true);
    PopPendingOperations();
}

void Scheduler::Finish(std::source_location caller) {
    // When finishing, we need to wait for the submission to have executed on the device.
    const u64 presubmit_tick = CurrentTick();
    const bool diagnose = WaitDiagnostics::Enabled();
    const auto start = diagnose ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    SubmitInfo info{};
    SubmitExecution(info);
    const u64 submit_ns = diagnose ? std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start).count() : 0;
    Wait(presubmit_tick, caller, submit_ns);
}

void Scheduler::WaitSubmitted(std::source_location caller) {
    const u64 tick = CurrentTick();
    if (tick > 1) {
        Wait(tick - 1, caller);
    }
}

void Scheduler::Wait(u64 tick, std::source_location caller, u64 submit_ns) {
    const bool diagnose = WaitDiagnostics::Enabled();
    auto start = diagnose ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (tick >= work_semaphore.CurrentTick()) {
        // Make sure we are not waiting for the current tick without signalling
        SubmitInfo info{};
        Flush(info);
    }
    OrbisStats::WaitTimer timer{OrbisStats::tick_wait_ns};
    const auto submitted = diagnose ? std::chrono::steady_clock::now() : start;
    work_semaphore.Wait(tick);
    if (diagnose) {
        const auto completed = std::chrono::steady_clock::now();
        WaitDiagnostics::Get().Add(caller.file_name(), caller.line(),
            submit_ns + std::chrono::duration_cast<std::chrono::nanoseconds>(submitted - start).count(),
            std::chrono::duration_cast<std::chrono::nanoseconds>(completed - submitted).count());
    }
}

void Scheduler::PopPendingOperations() {
    ProcessSubmitTimings();
    if (num_pending_ops.load(std::memory_order_acquire) == 0) {
        return; // every draw comes here
    }
    std::unique_lock lk(pending_ops_mutex);
    // spartanport: this runs on every draw and dispatch. Querying the timeline semaphore is an
    // ioctl, so it is skipped when nothing waits and done once per 32 calls (~0.3 ms; reading
    // the clock per draw instead was itself a hot spot).
    if (pending_ops.empty()) {
        return;
    }
    if (!work_semaphore.IsFree(pending_ops.front().gpu_tick)) {
        if ((++pending_polls & 31) != 0 && !OrbisToggle::Disabled(OrbisToggle::PendingPollLimit)) {
            return;
        }
        work_semaphore.Refresh();
    }
    while (!pending_ops.empty() && work_semaphore.IsFree(pending_ops.front().gpu_tick)) {
        pending_ops.front().callback();
        pending_ops.pop();
        num_pending_ops.fetch_sub(1, std::memory_order_release);
    }
}


void Scheduler::BeginCommandRecording(vk::CommandBuffer cmdbuf) {
    cmdbuf_generation.fetch_add(1, std::memory_order_release);
    if (submit_timing_enabled && timing_query_pool) {
        cmdbuf.resetQueryPool(timing_query_pool, current_timing_slot * 2, 2);
        cmdbuf.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, timing_query_pool, current_timing_slot * 2);
    }
}

void Scheduler::EndCommandRecording(vk::CommandBuffer cmdbuf, u64 signal_value) {
    if (submit_timing_enabled && timing_query_pool) {
        cmdbuf.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, timing_query_pool, current_timing_slot * 2 + 1);
        std::scoped_lock lk{timing_mutex};
        pending_submit_timings.push_back({.tick = signal_value, .slot = current_timing_slot});
        current_timing_slot = (current_timing_slot + 1) % NUM_TIMING_SLOTS;
    }
}

void Scheduler::ProcessSubmitTimings() {
    if (!submit_timing_enabled || !timing_query_pool) {
        return;
    }
    std::unique_lock lk(timing_mutex, std::try_to_lock);
    if (!lk.owns_lock()) {
        return;
    }
    while (!pending_submit_timings.empty()) {
        const auto& item = pending_submit_timings.front();
        if (!work_semaphore.IsFree(item.tick)) {
            break;
        }
        u64 timestamps[2] = {0, 0};
        const auto res = instance.GetDevice().getQueryPoolResults(
            timing_query_pool, item.slot * 2, 2,
            sizeof(timestamps), timestamps, sizeof(u64),
            vk::QueryResultFlagBits::e64);
        if (res == vk::Result::eSuccess) {
            u64 diff = (timestamps[1] >= timestamps[0]) ? (timestamps[1] - timestamps[0]) : 0;
            double ms = (double(diff) * timestamp_period_ns) / 1e6;
            timing_max_ms = std::max(timing_max_ms, ms);
            timing_sum_ms += ms;
            timing_count++;
            if (ms >= 1500.0) {
                std::fprintf(stderr, "WARNING: Long GPU submission! Duration: %.2f ms on tick %llu (near 2 s TDR limit!)\n",
                             ms, (unsigned long long)item.tick);
                std::fflush(stderr);
            }
        }
        pending_submit_timings.pop_front();
    }

    const auto now = std::chrono::steady_clock::now();
    if (now - last_timing_report >= std::chrono::seconds(5)) {
        if (timing_count > 0) {
            double avg_ms = timing_sum_ms / timing_count;
            std::printf("GPU submit timing (5 s): max %.2f ms, avg %.2f ms across %llu submissions\n",
                        timing_max_ms, avg_ms, (unsigned long long)timing_count);
            std::fflush(stdout);
        }
        timing_max_ms = 0.0;
        timing_sum_ms = 0.0;
        timing_count = 0;
        last_timing_report = now;
    }
}

void Scheduler::AllocateWorkerCommandBuffers() {
    const vk::CommandBufferBeginInfo begin_info = {
        .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
    };

    current_cmdbuf = command_pool.Commit();
    Check(current_cmdbuf.begin(begin_info));
    BeginCommandRecording(current_cmdbuf);

    // Invalidate dynamic state so it gets applied to the new command buffer.
    dynamic_state.Invalidate();

#if TRACY_GPU_ENABLED
    auto* profiler_ctx = instance.GetProfilerContext();
    if (profiler_ctx) {
        static const auto scope_loc =
            GPU_SCOPE_LOCATION("Guest Frame", MarkersPalette::GpuMarkerColor);
        new (profiler_scope) tracy::VkCtxScope{profiler_ctx, &scope_loc, current_cmdbuf, true};
    }
#endif
}

void Scheduler::SubmitExecution(SubmitInfo& info) {
    // orbisport (2026-10-30): the recording thread first, without submit_mutex. A deferred
    // submission (FlushDeferred) still queued there takes submit_mutex on that thread to submit;
    // syncing with the lock held waited for it while it waited for the lock (freeze report 16:52:
    // DrawRec in RecordReadback > Flush > SubmitExecution, VkRecorder in the deferred submit,
    // with ORBIS_FLUSH_EVERY_DRAWS). Only this (owner) thread queues recording work, and nothing
    // below queues another deferred submission, so the SyncRecording under the lock cannot meet
    // one.
    SyncRecording();
    std::scoped_lock lk{submit_mutex};
    const u64 next_tick = work_semaphore.CurrentTick();
    const PrologueBatch prologue =
        on_prologue_prepare ? on_prologue_prepare(next_tick) : PrologueBatch{};
    const u64 signal_value = work_semaphore.NextTick();

#if TRACY_GPU_ENABLED
    auto* profiler_ctx = instance.GetProfilerContext();
    if (profiler_ctx) {
        profiler_scope->~VkCtxScope();
        TracyVkCollect(profiler_ctx, current_cmdbuf);
    }
#endif

    if (on_submit) {
        on_submit(info);
    }

    EndRendering();
    if (auto* profiler = GpuProfiler::Get(); profiler && profiler->Records(this)) {
        // Until the next submission's first timestamp: mostly the GPU waiting for it.
        profiler->Mark(0x5B317ull, [] { return std::string{"(between submissions: GPU idle)"}; });
    }
    SyncRecording();
    // Guest memory copies into staging read by this submission (copy threads).
    WaitHostCopies();
    // orbisport: the constant ring copies (ORBIS_RING_ASYNC) this submission binds.
    OrbisCopy::WaitSharedCopies();
    EndCommandRecording(current_cmdbuf, signal_value);
    Check(current_cmdbuf.end());

    std::array<vk::CommandBuffer, 2> cmdbufs{VK_NULL_HANDLE, current_cmdbuf};
    u32 cmdbuf_count = 1U;
    const vk::CommandBuffer* submit_cmdbufs = &current_cmdbuf;
    if (!prologue.Empty() && on_prologue_record) {
        vk::CommandBuffer prologue_cmdbuf = command_pool.Commit();
        const vk::CommandBufferBeginInfo pbegin = {
            .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
        };
        Check(prologue_cmdbuf.begin(pbegin));
        on_prologue_record(prologue_cmdbuf, prologue);
        Check(prologue_cmdbuf.end());
        cmdbufs[0] = prologue_cmdbuf;
        cmdbuf_count = 2U;
        submit_cmdbufs = cmdbufs.data();
    }

    const vk::Semaphore timeline = work_semaphore.Handle();
    info.AddSignal(timeline, signal_value);

    static constexpr std::array<vk::PipelineStageFlags, 2> wait_stage_masks = {
        vk::PipelineStageFlagBits::eAllCommands,
        vk::PipelineStageFlagBits::eColorAttachmentOutput,
    };

    const vk::TimelineSemaphoreSubmitInfo timeline_si = {
        .waitSemaphoreValueCount = info.num_wait_semas,
        .pWaitSemaphoreValues = info.wait_ticks.data(),
        .signalSemaphoreValueCount = info.num_signal_semas,
        .pSignalSemaphoreValues = info.signal_ticks.data(),
    };

    const vk::SubmitInfo submit_info = {
        .pNext = &timeline_si,
        .waitSemaphoreCount = info.num_wait_semas,
        .pWaitSemaphores = info.wait_semas.data(),
        .pWaitDstStageMask = wait_stage_masks.data(),
        .commandBufferCount = cmdbuf_count,
        .pCommandBuffers = submit_cmdbufs,
        .signalSemaphoreCount = info.num_signal_semas,
        .pSignalSemaphores = info.signal_semas.data(),
    };

    ImGui::Core::TextureManager::Submit();
    auto submit_result = instance.GetGraphicsQueue().submit(submit_info, info.fence);
    if (submit_result == vk::Result::eErrorDeviceLost) {
        ReportFatalDeviceLost(instance);
    }
    ASSERT_MSG(submit_result != vk::Result::eErrorDeviceLost, "Device lost during submit");
    NoteSubmittedTick(signal_value);

    work_semaphore.Refresh();
    AllocateWorkerCommandBuffers();

    // Apply pending operations
    PopPendingOperations();
}

void Scheduler::PriorityPendingOpsThread(std::stop_token stoken) {
    Common::SetCurrentThreadName("shadPS4:GpuSchedPriorityPendingOpsRunner");

    while (!stoken.stop_requested()) {
        PendingOp op;
        {
            std::unique_lock lk(priority_pending_ops_mutex);
            priority_pending_ops_cv.wait(lk, stoken,
                                         [this] { return !priority_pending_ops.empty(); });
            if (stoken.stop_requested()) {
                break;
            }

            op = std::move(priority_pending_ops.front());
            priority_pending_ops.pop();
        }

        work_semaphore.Wait(op.gpu_tick);
        if (stoken.stop_requested()) {
            break;
        }

        op.callback();
    }
}

void DynamicState::Commit(const Instance& instance, const vk::CommandBuffer& cmdbuf) {
    // A null command buffer only updates the dirty flags, exactly as recording would.
    CommitWith(instance.IsDepthBoundsSupported(), instance.IsDynamicColorWriteMaskSupported(),
               instance.IsAttachmentFeedbackLoopLayoutSupported(), [&](auto&& command) {
                   if (cmdbuf) {
                       command(cmdbuf);
                   }
               });
}

} // namespace Vulkan
