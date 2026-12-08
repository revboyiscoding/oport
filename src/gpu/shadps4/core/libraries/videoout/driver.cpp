// SPDX-FileCopyrightText: Copyright 2025-2026 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <atomic>
std::atomic<bool> g_whatif_active{false};
#include <algorithm>
#include <cmath>
#include <vector>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif
#ifndef _WIN32
#include <sys/resource.h>
#endif
#include "common/assert.h"
#include "common/rdtsc.h"

extern "C" uint64_t runtime_tsc_frequency(void);
extern "C" void runtime_note_flip(void); // freeze report heartbeat (core/runtime/profiler.c)
extern "C" void runtime_report_read_fault_sites(void);
extern "C" void runtime_report_fault_sites(void);
extern "C" void runtime_file_read_stats(uint64_t out[3]); // libkernel/file.c: ns, bytes, count
extern "C" uint64_t runtime_threads_created(void);       // libkernel/thread.c
extern "C" const char* orbis_logs_dir(void);
extern "C" void orbis_ensure_dir(const char* path);
extern "C" const char* orbis_title_id(void);
#include "orbis_toggles.h"
#include "orbis_settings.h"
#include "orbis_graphics.h"
#include "video_core/renderer_vulkan/vk_frame_capture.h"
#include "common/debug.h"
#include "common/thread.h"
#include "core/debug_state.h"
#include "core/emulator_settings.h"
#include "core/libraries/kernel/time.h"
#include "core/libraries/videoout/driver.h"
#include "core/libraries/videoout/videoout_error.h"
#include "imgui/renderer/imgui_core.h"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/renderer_vulkan/vk_presenter.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_wait_diagnostics.h"

extern std::unique_ptr<Vulkan::Presenter> presenter;
extern std::unique_ptr<AmdGpu::Liverpool> liverpool;

namespace Vulkan {
extern std::atomic<u64> g_orbis_compile_ns;
extern std::atomic<u32> g_orbis_compiles;
extern std::atomic<u64> g_orbis_capture_ns, g_orbis_async_ns, g_orbis_compile_wait_ns;
extern std::atomic<u64> g_orbis_snapshot_ns, g_orbis_guest_wait_ns;
extern std::atomic<u32> g_orbis_pending_draws;
} // namespace Vulkan

namespace Libraries::VideoOut {

constexpr static bool Is32BppPixelFormat(PixelFormat format) {
    switch (format) {
    case PixelFormat::A8R8G8B8Srgb:
    case PixelFormat::A8B8G8R8Srgb:
    case PixelFormat::A2R10G10B10:
    case PixelFormat::A2R10G10B10Srgb:
    case PixelFormat::A2R10G10B10Bt2020Pq:
        return true;
    default:
        return false;
    }
}

constexpr u32 PixelFormatBpp(PixelFormat pixel_format) {
    switch (pixel_format) {
    case PixelFormat::A16R16G16B16Float:
        return 8;
    default:
        return 4;
    }
}

VideoOutDriver::VideoOutDriver(u32 width, u32 height) {
    main_port.resolution.full_width = width;
    main_port.resolution.full_height = height;
    main_port.resolution.pane_width = width;
    main_port.resolution.pane_height = height;
    const char* separate = std::getenv("ORBIS_PRESENT_THREAD");
    separate_swap = !(separate && separate[0] == '0');
    if (separate_swap) {
        swap_thread = std::jthread([&](std::stop_token token) { SwapThread(token); });
    }
    present_thread = std::jthread([&](std::stop_token token) { PresentThread(token); });
}

// orbisport (diagnostic, 2026-10-27): the flip path, per flip: 0 = request queued by the GPU thread
// until the present thread takes it (vblank / frame-limit gating), 1 = taken until the swap thread
// starts presenting it, 2 = Presenter::Present (acquire, present, frame back in the free queue).
// inFamous: the GPU thread waits for free presentation frames, and a deeper pool only made frames
// pile up, so one of these steps holds them. "Flip path (5 s)" with ORBIS_FRAME_STATS=1.
void VideoOutDriver::FlipPathNote(int step, std::chrono::steady_clock::duration d) {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_FRAME_STATS");
        return env && env[0] == '1';
    }();
    if (!enabled) {
        return;
    }
    static std::mutex m;
    static double total[3], worst[3];
    static u64 count[3];
    static auto window = std::chrono::steady_clock::now();
    std::scoped_lock lock{m};
    const double ms = std::chrono::duration<double, std::milli>(d).count();
    total[step] += ms;
    worst[step] = std::max(worst[step], ms);
    ++count[step];
    const auto now = std::chrono::steady_clock::now();
    if (now - window < std::chrono::seconds(5)) {
        return;
    }
    window = now;
    const auto avg = [&](int i) { return count[i] ? total[i] / double(count[i]) : 0.0; };
    std::printf("Flip path (5 s): %llu flips; avg ms: waiting for the present thread %.1f (max %.1f), "
                "for the swap thread %.1f (max %.1f), presenting %.1f (max %.1f)\n",
                (unsigned long long)count[0], avg(0), worst[0], avg(1), worst[1], avg(2), worst[2]);
    std::fflush(stdout);
    for (int i = 0; i < 3; ++i) {
        total[i] = worst[i] = 0;
        count[i] = 0;
    }
}

void VideoOutDriver::RunPresenter(std::function<void()> work, bool if_idle) {
    if (!separate_swap) {
        work();
        return;
    }
    {
        std::scoped_lock lock{swap_mutex};
        if (if_idle && (swap_busy || !swap_queue.empty())) {
            return; // a redraw of the last frame is pointless while frames are queued
        }
        swap_queue.push_back(std::move(work));
    }
    swap_cv.notify_one();
}

void VideoOutDriver::SwapThread(std::stop_token token) {
    Common::SetCurrentThreadName("spartanport:Present");
    while (true) {
        std::function<void()> work;
        {
            std::unique_lock lock{swap_mutex};
            swap_busy = false;
            if (!swap_cv.wait(lock, token, [this] { return !swap_queue.empty(); })) {
                return;
            }
            work = std::move(swap_queue.front());
            swap_queue.pop_front();
            swap_busy = true;
        }
        work();
    }
}

VideoOutDriver::~VideoOutDriver() = default;

int VideoOutDriver::Open(const ServiceThreadParams* params) {
    if (main_port.is_open) {
        return ORBIS_VIDEO_OUT_ERROR_RESOURCE_BUSY;
    }
    main_port.is_open = true;
    liverpool->SetVoPort(&main_port);
    return 1;
}

void VideoOutDriver::Close(s32 handle) {
    std::scoped_lock lock{mutex};

    // Mark as closed
    main_port.is_open = false;
    main_port.flip_rate = 0;
    main_port.prev_index = -1;

    // Clear port information
    std::memset(main_port.buffer_labels.data(), 0, sizeof(main_port.buffer_labels));
    std::memset(main_port.groups.data(), 0, sizeof(main_port.groups));
    std::memset(&main_port.vblank_status, 0, sizeof(main_port.vblank_status));
    main_port.flip_status = FlipStatus{};

    // Re-initialize buffers
    std::memset(main_port.buffer_slots.data(), 0, sizeof(main_port.buffer_slots));
    for (auto& buffer : main_port.buffer_slots) {
        buffer.group_index = -1;
    }

    // Clear events
    for (auto event : main_port.flip_events) {
        auto equeue = Kernel::GetEqueue(event);
        if (equeue != nullptr) {
            equeue->RemoveEvent(static_cast<u64>(OrbisVideoOutInternalEventId::Flip),
                                Kernel::OrbisKernelEvent::Filter::VideoOut);
        }
    }
    main_port.flip_events.clear();
    for (auto event : main_port.vblank_events) {
        auto equeue = Kernel::GetEqueue(event);
        if (equeue != nullptr) {
            equeue->RemoveEvent(static_cast<u64>(OrbisVideoOutInternalEventId::Vblank),
                                Kernel::OrbisKernelEvent::Filter::VideoOut);
        }
    }
    main_port.vblank_events.clear();
}

VideoOutPort* VideoOutDriver::GetPort(int handle) {
    if (handle != 1) [[unlikely]] {
        return nullptr;
    }
    return &main_port;
}

int VideoOutDriver::RegisterBuffers(VideoOutPort* port, s32 startIndex, void* const* addresses,
                                    s32 bufferNum, const BufferAttribute* attribute) {
    const s32 group_index = port->FindFreeGroup();
    if (group_index >= MaxDisplayBufferGroups) {
        return ORBIS_VIDEO_OUT_ERROR_NO_EMPTY_SLOT;
    }

    if (startIndex + bufferNum > MaxDisplayBuffers || startIndex > MaxDisplayBuffers ||
        bufferNum > MaxDisplayBuffers) {
        LOG_ERROR(Lib_VideoOut,
                  "Attempted to register too many buffers startIndex = {}, bufferNum = {}",
                  startIndex, bufferNum);
        return ORBIS_VIDEO_OUT_ERROR_INVALID_VALUE;
    }

    const s32 end_index = startIndex + bufferNum;
    if (bufferNum > 0 &&
        std::any_of(port->buffer_slots.begin() + startIndex, port->buffer_slots.begin() + end_index,
                    [](auto& buffer) { return buffer.group_index != -1; })) {
        return ORBIS_VIDEO_OUT_ERROR_SLOT_OCCUPIED;
    }

    if (attribute->reserved0 != 0 || attribute->reserved1 != 0) {
        LOG_ERROR(Lib_VideoOut, "Invalid reserved members");
        return ORBIS_VIDEO_OUT_ERROR_INVALID_VALUE;
    }
    if (attribute->aspect_ratio != 0) {
        LOG_ERROR(Lib_VideoOut, "Invalid aspect ratio = {}", attribute->aspect_ratio);
        return ORBIS_VIDEO_OUT_ERROR_INVALID_ASPECT_RATIO;
    }
    if (attribute->width > attribute->pitch_in_pixel) {
        LOG_ERROR(Lib_VideoOut, "Buffer width {} is larger than pitch {}", attribute->width,
                  attribute->pitch_in_pixel);
        return ORBIS_VIDEO_OUT_ERROR_INVALID_PITCH;
    }
    if (attribute->tiling_mode < TilingMode::Tile || attribute->tiling_mode > TilingMode::Linear) {
        LOG_ERROR(Lib_VideoOut, "Invalid tilingMode = {}",
                  static_cast<u32>(attribute->tiling_mode));
        return ORBIS_VIDEO_OUT_ERROR_INVALID_TILING_MODE;
    }

    LOG_INFO(Lib_VideoOut,
             "startIndex = {}, bufferNum = {}, pixelFormat = {}, aspectRatio = {}, "
             "tilingMode = {}, width = {}, height = {}, pitchInPixel = {}, option = {:#x}",
             startIndex, bufferNum, GetPixelFormatString(attribute->pixel_format),
             attribute->aspect_ratio, static_cast<u32>(attribute->tiling_mode), attribute->width,
             attribute->height, attribute->pitch_in_pixel, attribute->option);

    auto& group = port->groups[group_index];
    std::memcpy(&group.attrib, attribute, sizeof(BufferAttribute));
    group.is_occupied = true;

    for (u32 i = 0; i < bufferNum; i++) {
        const uintptr_t address = reinterpret_cast<uintptr_t>(addresses[i]);
        port->buffer_slots[startIndex + i] = VideoOutBuffer{
            .group_index = group_index,
            .address_left = address,
            .address_right = 0,
        };
        Vulkan::FrameCapture::AddDisplayBuffer(address);

        // Reset flip label also when registering buffer
        port->buffer_labels[startIndex + i] = 0;
        port->SignalVoLabel();

        presenter->RegisterVideoOutSurface(group, address);
        std::printf("VideoOut: registered buffer[%d] = 0x%llx (group %d, fmt 0x%x, tiled %d, %ux%u)\n",
                    int(i + startIndex), (unsigned long long)address, group_index,
                    (unsigned)attribute->pixel_format, (int)attribute->tiling_mode,
                    attribute->width, attribute->height);
        std::fflush(stdout);
        LOG_INFO(Lib_VideoOut, "buffers[{}] = {:#x}", i + startIndex, address);
    }

    return group_index;
}

int VideoOutDriver::UnregisterBuffers(VideoOutPort* port, s32 attributeIndex) {
    if (attributeIndex >= MaxDisplayBufferGroups || !port->groups[attributeIndex].is_occupied) {
        LOG_ERROR(Lib_VideoOut, "Invalid attribute index {}", attributeIndex);
        return ORBIS_VIDEO_OUT_ERROR_INVALID_VALUE;
    }

    auto& group = port->groups[attributeIndex];
    group.is_occupied = false;

    for (auto& buffer : port->buffer_slots) {
        if (buffer.group_index != attributeIndex) {
            continue;
        }
        buffer.group_index = -1;
    }

    return ORBIS_OK;
}

int VideoOutDriver::ChangeBufferAttribute(VideoOutPort* port, s32 attributeIndex,
                                          const BufferAttribute* attribute) {
    if (attributeIndex >= MaxDisplayBufferGroups || !port->groups[attributeIndex].is_occupied) {
        LOG_ERROR(Lib_VideoOut, "Invalid attribute index {}", attributeIndex);
        return ORBIS_VIDEO_OUT_ERROR_INVALID_VALUE;
    }

    if (attribute->reserved0 != 0 || attribute->reserved1 != 0) {
        LOG_ERROR(Lib_VideoOut, "Invalid reserved members");
        return ORBIS_VIDEO_OUT_ERROR_INVALID_VALUE;
    }
    if (attribute->aspect_ratio != 0) {
        LOG_ERROR(Lib_VideoOut, "Invalid aspect ratio = {}", attribute->aspect_ratio);
        return ORBIS_VIDEO_OUT_ERROR_INVALID_ASPECT_RATIO;
    }
    if (attribute->width > attribute->pitch_in_pixel) {
        LOG_ERROR(Lib_VideoOut, "Buffer width {} is larger than pitch {}", attribute->width,
                  attribute->pitch_in_pixel);
        return ORBIS_VIDEO_OUT_ERROR_INVALID_PITCH;
    }
    if (attribute->tiling_mode < TilingMode::Tile || attribute->tiling_mode > TilingMode::Linear) {
        LOG_ERROR(Lib_VideoOut, "Invalid tilingMode = {}",
                  static_cast<u32>(attribute->tiling_mode));
        return ORBIS_VIDEO_OUT_ERROR_INVALID_TILING_MODE;
    }

    LOG_INFO(Lib_VideoOut,
             "attributeIndex = {}, pixelFormat = {}, aspectRatio = {}, "
             "tilingMode = {}, width = {}, height = {}, pitchInPixel = {}, option = {:#x}",
             attributeIndex, GetPixelFormatString(attribute->pixel_format), attribute->aspect_ratio,
             static_cast<u32>(attribute->tiling_mode), attribute->width, attribute->height,
             attribute->pitch_in_pixel, attribute->option);

    std::unique_lock lock{port->port_mutex};
    std::memcpy(&port->groups[attributeIndex].attrib, attribute, sizeof(BufferAttribute));
    return 0;
}

void VideoOutDriver::Flip(const Request& req) {
    OrbisStats::sync_flips.fetch_add(1, std::memory_order_relaxed);
    runtime_note_flip();
    // Update HDR status before presenting, then present the frame (spartanport: on the swap thread).
    RunPresenter([this, frame = req.frame, hdr = req.port->is_hdr, taken = req.taken] {
        const auto start = std::chrono::steady_clock::now();
        if (taken != std::chrono::steady_clock::time_point{}) {
            FlipPathNote(1, start - taken);
        }
        presenter->SetHDR(hdr);
        presenter->Present(frame);
        FlipPathNote(2, std::chrono::steady_clock::now() - start);
    });
    Vulkan::FrameCapture::OnFlip(req.index >= 0 ? req.port->buffer_slots[req.index].address_left
                                                : 0);

    // spartanport: ORBIS_FRAME_STATS=1 prints flip rate and frame time spread every 5 seconds.
    static const bool frame_stats = EmulatorSettingsImpl::Flag("ORBIS_FRAME_STATS", false);
    if (frame_stats) {
        using Clock = std::chrono::steady_clock;
        static Clock::time_point window_start = Clock::now(), last = window_start;
        static u32 frames;
        static double worst_ms;
        const auto now = Clock::now();
        const double frame_ms = std::chrono::duration<double, std::milli>(now - last).count();
        worst_ms = std::max(worst_ms, frame_ms);
        static std::vector<double> intervals;
        intervals.push_back(frame_ms);
        last = now;
        // Stall diagnostics: what happened during a long frame.
        static u64 last_gpu_ns, last_images, last_image_bytes, last_buffer_bytes;
        static u64 last_t[6], last_minflt, last_sigf, last_pc, last_pp, last_rc, last_rp;
        const u64 pc = OrbisStats::protect_calls.load(), pp = OrbisStats::protect_pages.load(),
                  rc = OrbisStats::protect_revoke_calls.load(), rp = OrbisStats::protect_revoke_pages.load();
        const u64 minflt = OrbisStats::gpu_minor_faults.load(), sigf = OrbisStats::gpu_signal_faults.load();
        static u64 last_copy_cpu, last_copy_sys, last_copy_flt;
        const u64 copy_cpu = OrbisStats::t_copy_cpu.load(), copy_sys = OrbisStats::copy_sys_us.load(),
                  copy_flt = OrbisStats::copy_minflt.load();
        static u64 last_proc_flt, last_copy_ns, last_copy_bytes, last_rf, last_trf, last_twf;
        const u64 rf = OrbisStats::read_faults.load(), trf = OrbisStats::t_read_faults.load(),
                  twf = OrbisStats::t_write_faults.load();
        // spartanport: every frame over 40 ms (ORBIS_STALL_MS) after the first, at most 10 per 5 s window.
        static const double stall_ms = [] {
            const char* value = std::getenv("ORBIS_STALL_MS");
            return value ? std::atof(value) : 40.0;
        }();
        static bool primed = false;
        static u32 stalls_shown = 0;
        const bool stall = primed && frame_ms > stall_ms && stalls_shown < 10;
        stalls_shown += stall;
        primed = true;
        // Waits and work inside the long frame (window counters are reset every 5 s, so the
        // previous values are reset with them).
        static u64 last_wait[7];
        const u64 wait_now[7] = {OrbisStats::t_readback_wait.load(), OrbisStats::tick_wait_ns.load(),
                                 OrbisStats::sync_recording_ns.load(), OrbisStats::host_copies_wait_ns.load(),
                                 u64(Vulkan::g_orbis_compile_ns.load()), u64(Vulkan::g_orbis_compiles.load()),
                                 OrbisStats::t_gc.load()};
        if (stall) {
            std::printf("Stall: %.1f ms frame; waits: readback %.1f ms, GPU ticks %.1f ms, "
                        "recorder %.1f ms, host copies %.1f ms; %llu compiles %.1f ms; GC %.1f ms\n",
                        frame_ms, (wait_now[0] - last_wait[0]) / 1e6, (wait_now[1] - last_wait[1]) / 1e6,
                        (wait_now[2] - last_wait[2]) / 1e6, (wait_now[3] - last_wait[3]) / 1e6,
                        static_cast<unsigned long long>(wait_now[5] - last_wait[5]),
                        (wait_now[4] - last_wait[4]) / 1e6, (wait_now[6] - last_wait[6]) / 1e6);
        }
        // orbisport: ORBIS_FRAMETIME_CSV=<path> writes every frame (not just >40 ms stalls) with
        // the waits, faults, and compiles inside it for frame-time analysis.
        static FILE* ft_csv = [] {
            const char* path = std::getenv("ORBIS_FRAMETIME_CSV");
            if (!path || !*path) {
                return static_cast<FILE*>(nullptr);
            }
            FILE* f = std::fopen(path, "w");
            if (f) {
                std::setvbuf(f, nullptr, _IOFBF, 1 << 20);
                std::fprintf(f, "t_ms,frame_ms,readback_ms,gpu_ticks_ms,recorder_ms,host_copies_ms,"
                                "compiles,compile_ms,gc_ms,read_faults,read_fault_ms,write_fault_ms,"
                                "tracker_faults,file_read_ms,file_reads,file_read_kb,threads_created,"
                                "gpu_thread_ms,images_created,image_upload_mb,buffer_upload_mb,draws,"
                                "submissions,image_create_ms,image_refresh_ms\n");
                std::printf("GPU: per-frame times -> %s (ORBIS_FRAMETIME_CSV)\n", path);
            }
            return f;
        }();
        if (ft_csv) {
            static const Clock::time_point ft_start = now;
            static u64 ft_last_tf;
            const u64 tf = OrbisStats::tracker_faults.load();
            // tracker_faults is exchanged to 0 at each 5 s report: a drop means a reset.
            const u64 tf_delta = tf >= ft_last_tf ? tf - ft_last_tf : tf;
            ft_last_tf = tf;
            auto d = [](u64 cur, u64 prev) { return cur >= prev ? cur - prev : cur; };
            static u64 ft_last_rd[3], ft_last_threads;
            u64 rd[3];
            runtime_file_read_stats(rd);
            const u64 threads = runtime_threads_created();
            std::fprintf(ft_csv, "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%llu,%.3f,%.3f,%llu,%.3f,%.3f,%llu,",
                         std::chrono::duration<double, std::milli>(now - ft_start).count(), frame_ms,
                         d(wait_now[0], last_wait[0]) / 1e6, d(wait_now[1], last_wait[1]) / 1e6,
                         d(wait_now[2], last_wait[2]) / 1e6, d(wait_now[3], last_wait[3]) / 1e6,
                         static_cast<unsigned long long>(d(wait_now[5], last_wait[5])),
                         d(wait_now[4], last_wait[4]) / 1e6, d(wait_now[6], last_wait[6]) / 1e6,
                         static_cast<unsigned long long>(d(rf, last_rf)), d(trf, last_trf) / 1e6,
                         d(twf, last_twf) / 1e6, static_cast<unsigned long long>(tf_delta));
            std::fprintf(ft_csv, "%.3f,%llu,%llu,%llu,", (rd[0] - ft_last_rd[0]) / 1e6,
                         static_cast<unsigned long long>(rd[2] - ft_last_rd[2]),
                         static_cast<unsigned long long>((rd[1] - ft_last_rd[1]) >> 10),
                         static_cast<unsigned long long>(threads - ft_last_threads));
            std::copy(std::begin(rd), std::end(rd), std::begin(ft_last_rd));
            ft_last_threads = threads;
        }
        std::copy(std::begin(wait_now), std::end(wait_now), std::begin(last_wait));
        if (stall) {
            std::printf("       fault handlers: %llu read faults %.1f ms, write faults %.1f ms\n",
                        static_cast<unsigned long long>(rf - last_rf), (trf - last_trf) / 1e6,
                        (twf - last_twf) / 1e6);
        }
        last_rf = rf;
        last_trf = trf;
        last_twf = twf;
        const u64 copy_ns = OrbisStats::t_copy.load(), copy_bytes = OrbisStats::copy_bytes.load();
        u64 proc_flt = 0;
#ifndef _WIN32
        if (rusage usage{}; getrusage(RUSAGE_SELF, &usage) == 0) {
            proc_flt = usage.ru_minflt;
        }
#endif
        const u64 t_now[6] = {OrbisStats::t_resident.load(), OrbisStats::t_protect.load(),
                              OrbisStats::t_image_create.load(), OrbisStats::t_refresh.load(),
                              OrbisStats::t_staging.load(), OrbisStats::t_host_wait.load()};
        static u64 last_draws, last_dispatches, last_subs, last_sys, last_user, last_invol, last_vol;
        const u64 draws = OrbisStats::draws.load(), dispatches = OrbisStats::dispatches.load(),
                  subs = OrbisStats::submissions.load(), sys_us = OrbisStats::gpu_sys_us.load(),
                  user_us = OrbisStats::gpu_user_us.load(), invol = OrbisStats::gpu_invol_switches.load(),
                  vol = OrbisStats::gpu_vol_switches.load();
        u64 gpu_ns = 0;
#ifdef _WIN32
        // spartanport: Windows thread cycle time converted to ns using TSC frequency.
        static HANDLE gpu_thread = nullptr;
        if (!gpu_thread) {
            if (const unsigned long id = OrbisStats::gpu_thread_id.load()) {
                gpu_thread = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, id);
            }
        }
        if (ULONG64 cycles = 0; gpu_thread && QueryThreadCycleTime(gpu_thread, &cycles)) {
            static const uint64_t tsc_freq = [] {
                const uint64_t freq = runtime_tsc_frequency();
                return freq ? freq : Common::EstimateRDTSCFrequency();
            }();
            if (tsc_freq) {
                gpu_ns = static_cast<u64>((double(cycles) * 1e9) / double(tsc_freq));
            }
        }
#else
        if (const int clock = OrbisStats::gpu_thread_clock.load(); clock != -1) {
            timespec ts{};
            clock_gettime(static_cast<clockid_t>(clock), &ts);
            gpu_ns = u64(ts.tv_sec) * 1000000000ull + u64(ts.tv_nsec);
        }
#endif
        const u64 images = OrbisStats::images_registered.load();
        const u64 image_bytes = OrbisStats::image_upload_bytes.load();
        const u64 buffer_bytes = OrbisStats::buffer_upload_bytes.load();
        if (ft_csv) {
            // orbisport: the rest of this frame's CSV row (GPU thread, streaming uploads, draws).
            std::fprintf(ft_csv, "%.3f,%llu,%.3f,%.3f,%llu,%llu,%.3f,%.3f\n",
                         (gpu_ns - last_gpu_ns) / 1e6,
                         static_cast<unsigned long long>(images - last_images),
                         (image_bytes - last_image_bytes) / 1e6,
                         (buffer_bytes - last_buffer_bytes) / 1e6,
                         static_cast<unsigned long long>(draws - last_draws),
                         static_cast<unsigned long long>(subs - last_subs),
                         (t_now[2] - last_t[2]) / 1e6, (t_now[3] - last_t[3]) / 1e6);
        }
        if (stall) {
            std::printf("       GPU thread on CPU %.1f ms; %llu images registered, "
                        "%.1f MB image uploads, %.1f MB buffer uploads\n",
                        (gpu_ns - last_gpu_ns) / 1e6,
                        static_cast<unsigned long long>(images - last_images),
                        (image_bytes - last_image_bytes) / 1e6,
                        (buffer_bytes - last_buffer_bytes) / 1e6);
            std::printf("       %llu draws, %llu dispatches, %llu submissions; GPU thread user %.1f ms, "
                        "kernel %.1f ms, %llu preempted, %llu waits\n",
                        static_cast<unsigned long long>(draws - last_draws),
                        static_cast<unsigned long long>(dispatches - last_dispatches),
                        static_cast<unsigned long long>(subs - last_subs), (user_us - last_user) / 1e3,
                        (sys_us - last_sys) / 1e3, static_cast<unsigned long long>(invol - last_invol),
                        static_cast<unsigned long long>(vol - last_vol));
        }
        if (stall) {
            std::printf("       ms in: resident %.1f, protect %.1f, image create %.1f, "
                        "image refresh %.1f, staging %.1f, waiting for host copies %.1f\n",
                        (t_now[0] - last_t[0]) / 1e6, (t_now[1] - last_t[1]) / 1e6,
                        (t_now[2] - last_t[2]) / 1e6, (t_now[3] - last_t[3]) / 1e6,
                        (t_now[4] - last_t[4]) / 1e6, (t_now[5] - last_t[5]) / 1e6);
            std::printf("       GPU thread page faults %llu (process %llu), protection faults %llu; "
                        "protect calls %llu (%llu pages), of which write-revoking %llu (%llu pages)\n",
                        static_cast<unsigned long long>(minflt - last_minflt),
                        static_cast<unsigned long long>(proc_flt - last_proc_flt),
                        static_cast<unsigned long long>(sigf - last_sigf),
                        static_cast<unsigned long long>(pc - last_pc),
                        static_cast<unsigned long long>(pp - last_pp),
                        static_cast<unsigned long long>(rc - last_rc),
                        static_cast<unsigned long long>(rp - last_rp));
        }
        last_pc = pc;
        last_pp = pp;
        last_rc = rc;
        last_rp = rp;
        last_minflt = minflt;
        if (stall && copy_ns > last_copy_ns) {
            std::printf("       guest copies %.1f MB in %.1f thread-ms, %.1f ms on CPU (kernel %.1f ms, "
                        "%llu page faults in large copies) (%.2f GB/s per thread)\n",
                        (copy_bytes - last_copy_bytes) / 1e6, (copy_ns - last_copy_ns) / 1e6,
                        (copy_cpu - last_copy_cpu) / 1e6, (copy_sys - last_copy_sys) / 1e3,
                        static_cast<unsigned long long>(copy_flt - last_copy_flt),
                        double(copy_bytes - last_copy_bytes) / double(copy_ns - last_copy_ns));
        }
        last_copy_ns = copy_ns;
        last_copy_cpu = copy_cpu;
        last_copy_sys = copy_sys;
        last_copy_flt = copy_flt;
        last_copy_bytes = copy_bytes;
        last_proc_flt = proc_flt;
        last_sigf = sigf;
        std::copy(std::begin(t_now), std::end(t_now), std::begin(last_t));
        last_draws = draws;
        last_dispatches = dispatches;
        last_subs = subs;
        last_sys = sys_us;
        last_user = user_us;
        last_invol = invol;
        last_vol = vol;
        last_gpu_ns = gpu_ns;
        last_images = images;
        last_image_bytes = image_bytes;
        last_buffer_bytes = buffer_bytes;
        ++frames;
        const double window = std::chrono::duration<double>(now - window_start).count();
        if (window >= 5.0) {
            const u32 compiles = Vulkan::g_orbis_compiles.exchange(0);
            const u64 compile_ns = Vulkan::g_orbis_compile_ns.exchange(0);
            const double capture_ms = Vulkan::g_orbis_capture_ns.exchange(0) / 1e6;
            const double async_ms = Vulkan::g_orbis_async_ns.exchange(0) / 1e6;
            const double wait_ms = Vulkan::g_orbis_compile_wait_ns.exchange(0) / 1e6;
            const double snapshot_ms = Vulkan::g_orbis_snapshot_ns.exchange(0) / 1e6;
            const double guest_wait_ms = Vulkan::g_orbis_guest_wait_ns.exchange(0) / 1e6;
            const u32 pending_draws = Vulkan::g_orbis_pending_draws.exchange(0);
            const u64 direct = Vulkan::Scheduler::direct_recordings.exchange(0);
            const u64 faults = OrbisStats::tracker_faults.exchange(0);
            // GPU command thread CPU time per draw: comparable between builds even when the scene
            // (and so the frame rate) differs a little.
            static u64 window_draws = 0, window_commands = 0, window_gpu_us = 0, window_gpu_ns = 0;
            // The first window has no baseline (the counters start at thread creation): print 0.
            static bool have_baseline = false;
            const u64 all_draws = OrbisStats::draws.load();
            const u64 all_dispatches = OrbisStats::dispatches.load();
            const u64 all_commands = all_draws + all_dispatches;
#ifdef _WIN32
            const u64 gpu_us = gpu_ns / 1000;
#else
            const u64 gpu_us = OrbisStats::gpu_user_us.load() + OrbisStats::gpu_sys_us.load();
#endif
            const double us_per_draw = have_baseline && all_draws > window_draws
                                           ? double(gpu_us - window_gpu_us) / (all_draws - window_draws)
                                           : 0.0;
            const double us_per_command = have_baseline && all_commands > window_commands
                                           ? double(gpu_us - window_gpu_us) / (all_commands - window_commands)
                                           : 0.0;
            const double draws_per_frame = frames ? double(all_draws - window_draws) / frames : 0.0;
            static const bool any_whatif = [] {
                const char* r = std::getenv("ORBIS_WHATIF_NO_DRAW_RECORD");
                const char* p = std::getenv("ORBIS_WHATIF_NO_DRAW_PACKET");
                return (r && r[0] == '1') || (p && p[0] == '1');
            }();
            if (any_whatif) {
                static bool gameplay_seen = false;
                static std::chrono::steady_clock::time_point gameplay_t0{};
                static const int delay_s = [] {
                    const char* env = std::getenv("ORBIS_WHATIF_DELAY_S");
                    return env ? std::atoi(env) : 5;
                }();
                if (!gameplay_seen && draws_per_frame >= 300.0) {
                    gameplay_seen = true;
                    gameplay_t0 = std::chrono::steady_clock::now();
                    std::printf("WHAT-IF: gameplay reached (%.0f draws/frame); what-if switches will activate in %d seconds\n",
                                draws_per_frame, delay_s);
                    std::fflush(stdout);
                }
                if (gameplay_seen && !g_whatif_active.load(std::memory_order_relaxed)) {
                    const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::steady_clock::now() - gameplay_t0).count();
                    if (elapsed >= delay_s) {
                        g_whatif_active.store(true, std::memory_order_relaxed);
                        std::printf("WHAT-IF: delay elapsed (%lld s >= %d s); WHAT-IF SWITCHES NOW ACTIVE!\n",
                                    (long long)elapsed, delay_s);
                        std::fflush(stdout);
                    }
                }
            }
            const double on_cpu_pct = (have_baseline && window > 0.0 && gpu_ns >= window_gpu_ns)
                                           ? (double(gpu_ns - window_gpu_ns) / (window * 1e9)) * 100.0
                                           : 0.0;
            const double idle_pct = OrbisStats::gpu_idle_ns.exchange(0) / (window * 1e7);
            // Neither running nor idle: preempted, or blocked on a lock, driver call or fence.
            const double off_cpu_pct =
                have_baseline ? std::max(0.0, 100.0 - idle_pct - on_cpu_pct) : 0.0;
            window_draws = all_draws;
            window_commands = all_commands;
            window_gpu_us = gpu_us;
            window_gpu_ns = gpu_ns;
            have_baseline = true;
            std::printf("Frame stats: %.1f FPS, worst frame %.1f ms (vblank %u Hz); "
                        "%u shader/pipeline compiles, %.1f ms; async: capture %.1f ms, workers "
                        "%.1f ms, sync wait %.1f ms, snapshots %.1f ms, GPU capture wait %.1f ms, "
                        "%u pending draws; %llu recorder syncs; "
                        "%.0f write faults/s, %lld hot pages; GPU thread on CPU %.1f%%, "
                        "off CPU, not idle %.1f%%, idle %.1f%%, %.2f us/draw, %.2f us/command, "
                        "%.0f draws/frame; blocked: recorder %.1f%%, host copies "
                        "%.1f%% (%.0f/frame), copy threads %.1f%%, GPU ticks %.1f%%; "
                        "reduced-size draws %.0f/frame of %.0f in the scene\n",
                        frames / window, worst_ms, EmulatorSettings.GetVblankFrequency(), compiles,
                        compile_ns / 1e6, capture_ms, async_ms, wait_ms, snapshot_ms, guest_wait_ms,
                        pending_draws,
                        static_cast<unsigned long long>(direct),
                        faults / window, static_cast<long long>(OrbisStats::hot_pages.load()),
                        on_cpu_pct, off_cpu_pct, idle_pct,
                        us_per_draw, us_per_command, draws_per_frame,
                        OrbisStats::sync_recording_ns.exchange(0) / (window * 1e7),
                        OrbisStats::host_copies_wait_ns.exchange(0) / (window * 1e7),
                        frames ? double(OrbisStats::host_copy_waits.exchange(0)) / frames : 0.0,
                        OrbisStats::copy_threads_wait_ns.exchange(0) / (window * 1e7),
                        OrbisStats::tick_wait_ns.exchange(0) / (window * 1e7),
                        frames ? double(OrbisStats::reduced_draws.exchange(0)) / frames : 0.0,
                        frames ? double(OrbisStats::scene_draws.exchange(0)) / frames : 0.0);
            const u64 nested_wb = OrbisStats::nested_wb_faults.exchange(0, std::memory_order_relaxed);
            std::printf("Nested write-back faults (5 s): %llu\n", static_cast<unsigned long long>(nested_wb)); { const unsigned long long v_vo = OrbisStats::wr_vo.exchange(0), v_hit = OrbisStats::wr_pending_hit.exchange(0), v_spin = OrbisStats::wr_spin.exchange(0), v_tot = OrbisStats::sync_waitregmem.exchange(0); std::printf("WaitRegMem paths (5 s): vo %llu, pending_hit %llu, spin %llu, total %llu\n", v_vo, v_hit, v_spin, v_tot); static FILE* wf = nullptr; if (!wf) { const char* tid = orbis_title_id(); const char* game = (tid && tid[0] && std::strcmp(tid, "UNKNOWN") != 0) ? tid : "unknown"; char dir[1100], wpath[1200]; std::snprintf(dir, sizeof(dir), "%s\\%s", orbis_logs_dir(), game); orbis_ensure_dir(dir); std::snprintf(wpath, sizeof(wpath), "%s\\wr_paths.txt", dir); wf = std::fopen(wpath, "a"); } if (wf) { std::fprintf(wf, "vo %llu pending_hit %llu spin %llu drains %llu total %llu\n", v_vo, v_hit, v_spin, (unsigned long long)OrbisStats::wr_spin_drains.exchange(0), v_tot); std::fflush(wf); } }
            presenter->GetRasterizer().GetPipelineCache().ReportCompilerStats();
            Vulkan::WaitDiagnostics::Report();
            runtime_report_read_fault_sites();
            runtime_report_fault_sites();
            // Frame pacing: spread of the guest flip intervals (judder that the mean hides).
            if (intervals.size() > 2) {
                std::vector<double> sorted = intervals;
                std::sort(sorted.begin(), sorted.end());
                const double median = sorted[sorted.size() / 2];
                double sum = 0, sq = 0;
                u32 spikes = 0;
                for (const double ms : intervals) {
                    sum += ms;
                    sq += ms * ms;
                    spikes += ms > 1.5 * median;
                }
                const double mean = sum / intervals.size();
                std::printf("Frame pacing: median %.2f ms, stddev %.2f ms, p99 %.2f ms, "
                            "%u frames over 1.5x median\n",
                            median, std::sqrt(std::max(0.0, sq / intervals.size() - mean * mean)),
                            sorted[std::min(sorted.size() - 1, sorted.size() * 99 / 100)], spikes);
            }
            intervals.clear();
            if (ft_csv) {
                std::fflush(ft_csv);
            }
            window_start = now;
            frames = 0;
            worst_ms = 0;
            stalls_shown = 0;
            std::fill(std::begin(last_wait) + 1, std::begin(last_wait) + 6, 0);
        }
    }

    // Update flip status.
    auto* port = req.port;
    {
        std::unique_lock lock{port->port_mutex};
        auto& flip_status = port->flip_status;
        flip_status.count++;
        flip_status.process_time = Libraries::Kernel::sceKernelGetProcessTime();
        flip_status.tsc = Libraries::Kernel::sceKernelReadTsc();
        flip_status.flip_arg = req.flip_arg;
        flip_status.current_buffer = req.index;
        if (req.eop) {
            --flip_status.gc_queue_num;
        }
        --flip_status.flip_pending_num;
    }

    // Trigger flip events for the port.
    for (auto event : port->flip_events) {
        auto equeue = Kernel::GetEqueue(event);
        if (equeue != nullptr) {
            equeue->TriggerEvent(
                static_cast<u64>(OrbisVideoOutInternalEventId::Flip),
                Kernel::OrbisKernelEvent::Filter::VideoOut,
                reinterpret_cast<void*>(static_cast<u64>(OrbisVideoOutInternalEventId::Flip) |
                                        (req.flip_arg << 16)));
        }
    }

    // Reset prev flip label
    if (port->prev_index != -1) {
        port->buffer_labels[port->prev_index] = 0;
        port->SignalVoLabel();
    }
    // save to prev buf index
    port->prev_index = req.index;
}

void VideoOutDriver::DrawBlankFrame() {
    RunPresenter([this] {
        const auto empty_frame = presenter->PrepareBlankFrame(true);
        presenter->Present(empty_frame, false, false);
    }, true);
}

void VideoOutDriver::DrawLastFrame() {
    RunPresenter([this] {
        const auto frame = presenter->PrepareLastFrame();
        if (frame != nullptr) {
            presenter->Present(frame, true);
        }
    }, true);
}

bool VideoOutDriver::SubmitFlip(VideoOutPort* port, s32 index, s64 flip_arg,
                                bool is_eop /*= false*/) {
    {
        std::unique_lock lock{port->port_mutex};
        if (index != -1 && port->flip_status.flip_pending_num > 16) {
            LOG_ERROR(Lib_VideoOut, "Flip queue is full");
            return false;
        }

        if (is_eop) {
            ++port->flip_status.gc_queue_num;
        }
        ++port->flip_status.flip_pending_num; // integral GPU and CPU pending flips counter
        port->flip_status.submit_tsc = Libraries::Kernel::sceKernelReadTsc();
    }

    if (!is_eop) {
        // Non EOP flips can arrive from any thread so ask GPU thread to perform them
        liverpool->SendCommand([=, this]() { SubmitFlipInternal(port, index, flip_arg, is_eop); });
    } else {
        SubmitFlipInternal(port, index, flip_arg, is_eop);
    }

    return true;
}

void VideoOutDriver::SubmitFlipInternal(VideoOutPort* port, s32 index, s64 flip_arg, bool is_eop) {
    OrbisStats::flip_requests.fetch_add(1, std::memory_order_relaxed);
    // ORBIS_VIDEOOUT_LOG=1: every flip (the buffer alternates every frame; off by default, a
    // console write per frame on the flipping thread).
    static const bool flip_log = [] {
        const char* e = std::getenv("ORBIS_VIDEOOUT_LOG");
        return e && e[0] == '1';
    }();
    if (flip_log) {
        static s32 last_index = -999;
        if (index != last_index) {
            last_index = index;
            std::printf("VideoOut: SubmitFlip index %d (addr 0x%llx)\n",
                        index, index >= 0 ? (unsigned long long)port->buffer_slots[index].address_left : 0ULL);
            std::fflush(stdout);
        }
    }
    Vulkan::Frame* frame;
    if (index == -1) {
        frame = presenter->PrepareBlankFrame(false);
    } else {
        const auto& buffer = port->buffer_slots[index];
        ASSERT_MSG(buffer.group_index >= 0, "Trying to flip an unregistered buffer!");
        const auto& group = port->groups[buffer.group_index];
        frame = presenter->PrepareFrame(group, buffer.address_left);
    }

    {
        std::scoped_lock lock{mutex};
        requests.push({
            .frame = frame,
            .port = port,
            .flip_arg = flip_arg,
            .index = index,
            .eop = is_eop,
            .queued = std::chrono::steady_clock::now(),
        });
    }
    request_cv.notify_one();
}

void VideoOutDriver::PresentThread(std::stop_token token) {
    const std::chrono::nanoseconds vblank_period(1000000000 /
                                                 EmulatorSettings.GetVblankFrequency());

    Common::SetCurrentThreadName("shadPS4:PresentThread");
    Common::SetCurrentThreadRealtime(vblank_period);

    Common::AccurateTimer timer{vblank_period};

    // spartanport: frame limit (see EmulatorSettings::GetFrameLimit). A request waits in the queue
    // until its slot; slots advance by one period (no drift) but never lag behind by more.
    // spartanport: settings control the limit and the engine rate (OrbisSettings::fps_limit,
    // engine_fps); the uncapped presets keep their fixed limit, still capped by the engine rate.
    // ORBIS_FPS_LIMIT (measurements) is used as given.
    const bool measured_limit = std::getenv("ORBIS_FPS_LIMIT") != nullptr;
    const int vblank_hz = int(EmulatorSettings.GetVblankFrequency());
    const auto current_limit = [&] {
        if (measured_limit) {
            return EmulatorSettings.GetFrameLimit();
        }
        const int limit = vblank_hz == 480 ? int(EmulatorSettings.GetFrameLimit())
                                           : OrbisSettings::Get().fps_limit.load();
        return u32(OrbisGraphics::PresentLimit(limit, OrbisSettings::EngineFpsNow(), vblank_hz));
    };
    u32 frame_limit = current_limit();
    auto frame_period = frame_limit ? std::chrono::nanoseconds(1000000000 / frame_limit)
                                    : std::chrono::nanoseconds(0);
    auto next_flip = std::chrono::steady_clock::now();
    std::printf("VideoOut: vblank %u Hz, frame limit %u FPS\n",
                EmulatorSettings.GetVblankFrequency(), frame_limit);

    const auto receive_request = [this] -> Request {
        std::scoped_lock lk{mutex};
        if (!requests.empty()) {
            auto request = requests.front();
            requests.pop();
            request.taken = std::chrono::steady_clock::now();
            FlipPathNote(0, request.taken - request.queued);
            return request;
        }
        return {};
    };

    // spartanport: with a frame limit (uncapped presets) a queued flip is presented as soon as it
    // arrives and its slot allows, between vblanks, instead of on the next vblank tick.
    bool immediate_flips = frame_limit != 0;

    while (!token.stop_requested()) {
        OrbisSettings::SyncEngineFps();
        if (const u32 limit = current_limit(); limit != frame_limit) {
            frame_limit = limit;
            frame_period = limit ? std::chrono::nanoseconds(1000000000 / limit) : std::chrono::nanoseconds(0);
            immediate_flips = limit != 0;
            next_flip = std::chrono::steady_clock::now();
            std::printf("VideoOut: frame limit %u FPS\n", limit);
        }
        timer.Start();
        const auto tick_deadline = std::chrono::steady_clock::now() + vblank_period;

        if (DebugState.IsGuestThreadsPaused()) {
            DrawLastFrame();
            timer.End();
            continue;
        }

        // Check if it's time to take a request.
        auto& vblank_status = main_port.vblank_status;
        const auto now = std::chrono::steady_clock::now();
        const bool flip_slot = !frame_limit || now >= next_flip;
        if (flip_slot && vblank_status.count % (main_port.flip_rate + 1) == 0) {
            const auto request = receive_request();
            if (request && frame_limit) {
                next_flip = std::max(next_flip + frame_period, now - frame_period);
            }
            if (!request) {
                if (timer.GetTotalWait().count() < 0) { // Dont draw too fast
                    if (!main_port.is_open) {
                        DrawBlankFrame();
                    } else if (ImGui::Core::MustKeepDrawing()) {
                        DrawLastFrame();
                    }
                }
            } else {
                Flip(request);
                FRAME_END;
            }
        }

        {
            // Needs lock here as can be concurrently read by `sceVideoOutGetVblankStatus`
            std::scoped_lock lock{main_port.vo_mutex};

            // Trigger flip events for the port
            for (auto event : main_port.vblank_events) {
                auto equeue = Kernel::GetEqueue(event);
                if (equeue != nullptr) {
                    equeue->TriggerEvent(
                        static_cast<u64>(OrbisVideoOutInternalEventId::Vblank),
                        Kernel::OrbisKernelEvent::Filter::VideoOut,
                        reinterpret_cast<void*>(
                            static_cast<u64>(OrbisVideoOutInternalEventId::Vblank) |
                            (vblank_status.count << 16)));
                }
            }

            // Update vblank status
            vblank_status.count++;
            vblank_status.process_time = Libraries::Kernel::sceKernelGetProcessTime();
            vblank_status.tsc = Libraries::Kernel::sceKernelReadTsc();
            main_port.vblank_cv.notify_all();
        }

        if (!immediate_flips || main_port.flip_rate != 0) {
            timer.End();
            continue;
        }
        while (!token.stop_requested()) {
            {
                std::unique_lock lk{mutex};
                if (!request_cv.wait_until(lk, tick_deadline,
                                           [&] { return !requests.empty(); })) {
                    break; // next vblank
                }
            }
            if (std::chrono::steady_clock::now() < next_flip) {
                if (next_flip >= tick_deadline) {
                    break;
                }
                std::this_thread::sleep_until(next_flip);
            }
            const auto now = std::chrono::steady_clock::now();
            const auto request = receive_request();
            if (request) {
                next_flip = std::max(next_flip + frame_period, now - frame_period);
                Flip(request);
                FRAME_END;
            }
        }
        std::this_thread::sleep_until(tick_deadline);
    }
}

} // namespace Libraries::VideoOut
