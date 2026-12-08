// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <bit>
#include <filesystem>
#include <map>
#include <set>
#include <utility>
#include <xxhash.h>
#include "video_core/amdgpu/liverpool.h"

#include "orbis_toggles.h"
#include "orbis_settings.h"
#include "orbis_write_log.h"
#include "common/assert.h"
#include "common/debug.h"
#include "common/div_ceil.h"
#include "common/hash.h"
#include "common/scope_exit.h"
#include "core/emulator_settings.h"
#include "core/memory.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "video_core/page_manager.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_runtime.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_wait_diagnostics.h"
#include "video_core/texture_cache/aliasing.h"
#include "video_core/texture_cache/host_compatibility.h"
#include "video_core/texture_cache/texture_cache.h"
extern "C" void memmap_note_gpu_texture(uint64_t addr, uint64_t length);
extern "C" const char* orbis_logs_dir(void);
#include "../../../../runtime/memwatch.h"
#include <vulkan/vulkan_format_traits.hpp>
#include "video_core/texture_cache/tile_manager.h"

namespace Vulkan {
extern std::atomic<u64> g_presented_frames; // vk_presenter.cpp (ORBIS_TRACE_MEM_TIMELINE)
}

namespace VideoCore {

static constexpr u64 PageShift = 12;
static constexpr u64 NumFramesBeforeRemoval = 32;

static std::atomic<u64> s_texture_cache_bytes{0};

static const bool s_image_overlap_trace = [] {
    const char* env = std::getenv("ORBIS_IMAGE_OVERLAP_TRACE");
    return env && (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0);
}();
static std::set<std::pair<VAddr, VAddr>> s_seen_overlap_pairs;

// orbisport (2026-11-09) diagnostics, ORBIS_WATCH_IMAGE=<hex guest address>
// (ORBIS_WATCH_IMAGE_SIZE=<hex bytes>, default 0x4000): how one image's guest memory reaches the
// GPU copy. TLOU's light table (256x8 RGBA16F at 0x1032dc0000) is all zero on the GPU in a
// RenderDoc capture, so every dynamic light (the flashlight too) adds nothing. Every 5 s:
// guest bytes (read through the backing, no fault), the image's flags and tracking, and the
// counts of each path that could bring new data: CPU write faults (InvalidateMemory), emulator
// backing writes (ApplyBackingWrites), GPU writes (InvalidateMemoryFromGPU), refreshes and uploads.
// Default off: no behaviour change.
namespace {
struct ImageWatchCounters {
    std::atomic<u64> cpu_faults{0};      // InvalidateMemory calls overlapping the range
    std::atomic<u64> cpu_dirty{0};       //  ... that marked the watched image CpuDirty
    std::atomic<u64> cpu_maybe{0};       //  ... that marked it MaybeCpuDirty (hash check later)
    std::atomic<u64> cpu_head_tail{0};   //  ... that only untracked its head or tail page
    std::atomic<u64> backing{0};         // emulator backing writes overlapping the range
    std::atomic<u64> backing_skipped{0}; //  ... skipped (image GpuModified or Aliased)
    std::atomic<u64> gpu_writes{0};      // InvalidateMemoryFromGPU overlapping the range
    std::atomic<u64> gpu_base_match{0};  //  ... at the image's base address (marks GpuDirty)
    std::atomic<u64> refreshes{0};       // RefreshImage on the watched image with a Dirty flag
    std::atomic<u64> hash_skips{0};      //  ... returned early: 8x8 texel hash unchanged
    std::atomic<u64> mip_hash_skips{0};  //  ... no copy: GpuModified and mip hash unchanged
    std::atomic<u64> uploads{0};         //  ... uploaded
};
ImageWatchCounters s_watch;
const u64 s_watch_addr = [] {
    const char* env = std::getenv("ORBIS_WATCH_IMAGE");
    return env && env[0] ? std::strtoull(env, nullptr, 16) : 0ull;
}();
const u64 s_watch_size = [] {
    const char* env = std::getenv("ORBIS_WATCH_IMAGE_SIZE");
    const u64 v = env && env[0] ? std::strtoull(env, nullptr, 16) : 0ull;
    return v ? v : 0x4000ull;
}();
inline bool WatchHit(VAddr addr, u64 size) {
    return s_watch_addr && addr < s_watch_addr + s_watch_size && s_watch_addr < addr + size;
}
inline bool WatchImage(const VideoCore::Image& image) {
    return s_watch_addr && image.info.guest_address == s_watch_addr;
}
inline void WatchBump(std::atomic<u64>& c) {
    c.fetch_add(1, std::memory_order_relaxed);
}
// Register/unregister of any image overlapping the watched range, at once (rare events).
void WatchLogImage(const char* what, const VideoCore::Image& image) {
    if (!WatchHit(image.info.guest_address, image.info.guest_size)) {
        return;
    }
    const u32 f = static_cast<u32>(image.flags);
    std::printf("Image watch: %s image %#llx size %#llx %ux%u %s tile %u, flags %#x%s%s%s, "
                "used as%s%s%s%s%s\n",
                what, static_cast<unsigned long long>(image.info.guest_address),
                static_cast<unsigned long long>(image.info.guest_size), image.info.size.width,
                image.info.size.height, vk::to_string(image.info.pixel_format).c_str(),
                static_cast<u32>(image.info.tile_mode), f,
                (f & VideoCore::ImageFlagBits::GpuModified) ? " GpuModified" : "",
                (f & VideoCore::ImageFlagBits::GpuDirty) ? " GpuDirty" : "",
                (f & VideoCore::ImageFlagBits::CpuDirty) ? " CpuDirty" : "",
                image.usage.texture ? " texture" : "", image.usage.storage ? " storage" : "",
                image.usage.render_target ? " render-target" : "",
                image.usage.depth_target ? " depth-target" : "",
                image.usage.vo_surface ? " video-out" : "");
    std::fflush(stdout);
}
} // namespace

// orbisport (2026-11-16, debug): ORBIS_TRACE_MEM_TIMELINE=<addr>,<size>[,<start s>,<frames>] (hex,
// hex, decimal, decimal; default start 55 s from process start, 3 frames): every texture-cache event
// on images overlapping [addr, addr+size), with the presented-frame number, the image (address,
// format, size, mips, flags) and the shader that binds it: register / free / alias recreate /
// texture or storage bind (mip range) / render or depth target bind / upload from guest memory
// (which mips) / download to guest memory (which mips) / CPU-write and GPU-write invalidation.
// What turns GPU-written data into guest-memory bytes (GoT's Hi-Z: mips 1-8 zero on alternate frames).
namespace {
// orbisport (2026-11-16): set while the texture cache writes an image's downloaded GPU data back to
// guest memory (TryWriteBacking -> NoteBackingWrite on this thread): ApplyBackingWrites does not
// mark that image CPU-dirty for it.
thread_local bool tl_own_image_writeback = false;
struct OwnWritebackScope {
    OwnWritebackScope() { tl_own_image_writeback = true; }
    ~OwnWritebackScope() { tl_own_image_writeback = false; }
};
const auto s_tl_t0 = std::chrono::steady_clock::now();
thread_local u64 s_tl_shader = 0;
struct TimelineCfg {
    u64 addr = 0, size = 0;
    int start = 55;
    u32 frames = 3;
};
const TimelineCfg& TimelineConfig() {
    static const TimelineCfg cfg = [] {
        TimelineCfg c;
        const char* e = std::getenv("ORBIS_TRACE_MEM_TIMELINE");
        if (!e || !*e) {
            return c;
        }
        char* end = nullptr;
        c.addr = std::strtoull(e, &end, 16);
        if (end && *end == ',') c.size = std::strtoull(end + 1, &end, 16);
        if (end && *end == ',') c.start = int(std::strtol(end + 1, &end, 10));
        if (end && *end == ',') c.frames = u32(std::strtoul(end + 1, &end, 10));
        return c;
    }();
    return cfg;
}
bool TimelineOn(VAddr addr, u64 size, u64* frame_out) {
    const auto& c = TimelineConfig();
    if (!c.size || addr >= c.addr + c.size || c.addr >= addr + size) {
        return false;
    }
    if (std::chrono::steady_clock::now() - s_tl_t0 < std::chrono::seconds(c.start)) {
        return false;
    }
    static std::atomic<u64> first{~0ull};
    const u64 f = Vulkan::g_presented_frames.load(std::memory_order_relaxed);
    u64 expected = ~0ull;
    first.compare_exchange_strong(expected, f);
    const u64 f0 = first.load();
    if (f - f0 >= c.frames) {
        return false;
    }
    *frame_out = f - f0;
    return true;
}
void TimelineLog(const char* ev, const VideoCore::Image& image, const char* detail = "") {
    u64 f;
    if (!TimelineOn(image.info.guest_address, image.info.guest_size, &f)) {
        return;
    }
    std::printf("MemTL f%llu %-18s img %#llx %s %ux%u mips %u flags %#x shader %08x | %s\n",
                (unsigned long long)f, ev, (unsigned long long)image.info.guest_address,
                vk::to_string(image.info.pixel_format).c_str(), image.info.size.width,
                image.info.size.height, image.info.resources.levels, u32(image.flags),
                u32(s_tl_shader), detail);
    std::fflush(stdout);
}
void TimelineLogRange(const char* ev, VAddr addr, u64 size, const char* detail = "") {
    u64 f;
    if (!TimelineOn(addr, size, &f)) {
        return;
    }
    std::printf("MemTL f%llu %-18s range %#llx +%#llx shader %08x | %s\n", (unsigned long long)f, ev,
                (unsigned long long)addr, (unsigned long long)size, u32(s_tl_shader), detail);
    std::fflush(stdout);
}
// Mip 0 of an image as the GPU has it now (copied back, GPU waited): "min max nonzero/total" of
// its 32-bit values read as floats. Debug only (timeline window): it stalls.
std::string TimelineContents(Vulkan::Runtime& runtime, Vulkan::Scheduler& scheduler,
                             VideoCore::Image& image) {
    if (image.info.num_bits != 32 || image.info.props.is_block || image.info.size.depth != 1) {
        return "(contents: not a 32-bit image)";
    }
    const u32 w = image.info.size.width, h = image.info.size.height;
    const u64 bytes = u64(w) * h * 4;
    const auto staging = runtime.GetStagingPool().Request(bytes, VideoCore::MemoryType::HostCached, 16, true);
    const vk::BufferImageCopy copy = {
        .bufferOffset = staging.offset,
        .bufferRowLength = w,
        .bufferImageHeight = h,
        .imageSubresource = {.aspectMask = image.info.props.is_depth ? vk::ImageAspectFlagBits::eDepth
                                                                     : vk::ImageAspectFlagBits::eColor,
                             .mipLevel = 0,
                             .baseArrayLayer = 0,
                             .layerCount = 1},
        .imageOffset = {0, 0, 0},
        .imageExtent = {w, h, 1},
    };
    runtime.DownloadImage(&image, staging.buffer, std::span{&copy, 1});
    scheduler.Finish();
    staging.Invalidate();
    const float* v = reinterpret_cast<const float*>(staging.mapped);
    float mn = 0, mx = 0;
    u64 nz = 0;
    bool first = true;
    for (u64 i = 0; i < u64(w) * h; ++i) {
        const float x = v[i];
        if (x != x) {
            continue;
        }
        if (x != 0.f) {
            ++nz;
        }
        if (first) {
            mn = mx = x;
            first = false;
        } else {
            mn = std::min(mn, x);
            mx = std::max(mx, x);
        }
    }
    runtime.GetStagingPool().FreeDeferred(staging);
    char buf[128];
    std::snprintf(buf, sizeof(buf), "mip0 min %g max %g nonzero %llu/%llu", mn, mx,
                  (unsigned long long)nz, (unsigned long long)(u64(w) * h));
    return buf;
}
bool TimelineWanted(const VideoCore::Image& image) {
    u64 f;
    return TimelineOn(image.info.guest_address, image.info.guest_size, &f);
}
} // namespace
void SetMemTimelineShader(u64 pgm_hash) {
    s_tl_shader = pgm_hash;
}

u64 GetTextureCacheMemoryUsage() {
    return s_texture_cache_bytes.load(std::memory_order_relaxed);
}

TextureCache::TextureCache(const Vulkan::Instance& instance_, Vulkan::Scheduler& scheduler_,
                           Vulkan::Runtime& runtime_, AmdGpu::Liverpool* liverpool_,
                           BufferCache& buffer_cache_, PageManager& tracker_)
    : instance{instance_}, scheduler{scheduler_}, runtime{runtime_}, liverpool{liverpool_},
      buffer_cache{buffer_cache_}, tracker{tracker_}, blit_helper{instance, scheduler},
      tile_manager{instance, scheduler, runtime, buffer_cache.GetStreamBuffer()},
      readback_linear_images{EmulatorSettings.IsReadbackLinearImagesEnabled()} {

    std::printf("GPU: deferred image readback %s (64 copies, 64 MiB pending limit)%s\n",
                deferred_readbacks ? "enabled" : "disabled",
                stale_readbacks ? "; CPU reads use the previous frame's copy" : "");

    u32 max_samplers = instance.GetMaxSamplerAllocationCount();
    trigger_gc_samplers = max_samplers * 3 / 4;
    pressure_gc_samplers = max_samplers * 7 / 8;
    critical_gc_samplers = max_samplers * 15 / 16;

    // Set up garbage collection parameters.
    if (!instance.CanReportMemoryUsage()) {
        trigger_gc_memory = 0;
        pressure_gc_memory = DEFAULT_PRESSURE_GC_MEMORY;
        critical_gc_memory = DEFAULT_CRITICAL_GC_MEMORY;
        return;
    }

    const s64 device_local_memory = static_cast<s64>(instance.GetTotalMemoryBudget());
    if (device_local_memory <= 4_GB) {
        // Reserve at least 1.8-2 GB on 4 GB GPUs for BufferCache, driver heaps, and Windows DWM.
        trigger_gc_memory = 1200_MB;
        pressure_gc_memory = 1600_MB;
        critical_gc_memory = 2100_MB;
    } else {
        const s64 min_spacing_expected = device_local_memory - 1_GB;
        const s64 min_spacing_critical = device_local_memory - 512_MB;
        const s64 mem_threshold = std::min<s64>(device_local_memory, TARGET_GC_THRESHOLD);
        const s64 min_vacancy_expected = (6 * mem_threshold) / 10;
        const s64 min_vacancy_critical = (2 * mem_threshold) / 10;
        pressure_gc_memory = static_cast<u64>(
            std::max<u64>(std::min(device_local_memory - min_vacancy_expected, min_spacing_expected),
                          DEFAULT_PRESSURE_GC_MEMORY));
        critical_gc_memory = static_cast<u64>(
            std::max<u64>(std::min(device_local_memory - min_vacancy_critical, min_spacing_critical),
                          DEFAULT_CRITICAL_GC_MEMORY));
        trigger_gc_memory = static_cast<u64>((device_local_memory - mem_threshold) / 2);
    }

    const u64 total_device_memory = instance.CanReportMemoryUsage() ? instance.GetTotalMemoryBudget() : 0;
    const char* env_budget = std::getenv("ORBIS_GC_BUDGET_MB");
    const u64 forced_budget_mb = env_budget ? std::strtoull(env_budget, nullptr, 10) : 0;
    const u64 forced_budget = forced_budget_mb << 20;
    if (instance.CanReportMemoryUsage() && (instance.IsIntegrated() || forced_budget)) {
        const u64 budget = forced_budget ? forced_budget : instance.GetDeviceMemoryBudgetNow();
        if (budget != 0) {
            trigger_gc_memory = budget / 10 * 7;
            pressure_gc_memory = budget / 100 * 85;
            critical_gc_memory = budget / 100 * 95;
        }
    }
    std::printf("Texture cache: GC budget config: ORBIS_GC_BUDGET_MB=%llu MiB, device total=%llu MiB -> "
                "effective budget %llu MiB (trigger %llu MiB [70%%], pressure %llu MiB [85%%], critical %llu MiB [95%%])\n",
                (unsigned long long)forced_budget_mb,
                (unsigned long long)(total_device_memory >> 20),
                (unsigned long long)((forced_budget ? forced_budget : (instance.CanReportMemoryUsage() ? instance.GetDeviceMemoryBudgetNow() : 0)) >> 20),
                (unsigned long long)(trigger_gc_memory >> 20),
                (unsigned long long)(pressure_gc_memory >> 20),
                (unsigned long long)(critical_gc_memory >> 20));
}

TextureCache::~TextureCache() {
    if (deferred_readbacks) {
        scheduler.Finish();
        std::scoped_lock lock{readback_mutex};
        RetireReadbacks();
    }
}

template <bool track>
void TextureCache::WatchReadback(VAddr address, u64 size) {
    if (stale_readbacks) {
        tracker.UpdatePageWatchers<track, false>(address, size);
    } else {
        tracker.UpdatePageWatchers<track, true>(address, size);
    }
}

void TextureCache::RetireReadbacks() {
    OrbisWriteLog::PathScope trace_path{OrbisWriteLog::Path::TexRetire};
    pending_readbacks.Retire([this](u64 tick) { return scheduler.IsFree(tick); },
        [this](auto& entry) {
            if (entry.valid) {
                entry.payload.Invalidate();
                OwnWritebackScope own_writeback_scope_; // orbisport: our own download write-back
                Core::Memory::Instance()->TryWriteBacking(std::bit_cast<u8*>(entry.address),
                    entry.payload.mapped, entry.size);
                if (entry.watched) WatchReadback<false>(entry.address, entry.size);
                ++readbacks_completed;
            }
            runtime.GetStagingPool().FreeDeferred(entry.payload);
        });
    has_pending_readbacks.store(pending_readbacks.Bytes() != 0, std::memory_order_release);
}

bool TextureCache::ResolveReadbacks(VAddr address, u64 size, bool assume_locks,
                                    ReadbackSource source) {
    if (!deferred_readbacks || !has_pending_readbacks.load(std::memory_order_acquire)) return false;
    // spartanport: image uploads read, and frees drop, exactly the image's bytes. A copy of a
    // neighboring image that only shares a page is published later over other bytes. Only with
    // stale readbacks: otherwise pending pages are read-protected and the copy threads fault.
    const bool exact = ExactReadbackWaits() &&
        (source == ReadbackSource::ImageRefresh || source == ReadbackSource::BufferForImage ||
         source == ReadbackSource::ImageFree);
    {
        std::scoped_lock lock{readback_mutex};
        // Stale mode, byte rule: SpartanPort writes every frame to the page that holds a
        // 1x1 exposure copy, but not to its bytes. That write need not wait for the GPU: the
        // copy only stops protecting its page and is still published when the GPU is done.
        if (stale_readbacks && source == ReadbackSource::CpuWrite) {
            readbacks_released += pending_readbacks.ReleaseOutside(address, size, 64_KB,
                [this](auto& entry) { WatchReadback<false>(entry.address, entry.size); });
        }
        if (!pending_readbacks.RequiredTick(address, size, exact)) {
            if (exact && pending_readbacks.RequiredTick(address, size)) ++readbacks_neighbors;
            return false;
        }
    }
    const auto resolve = [this, address, size, source, exact] {
        const bool diag = Vulkan::WaitDiagnostics::Enabled();
        std::scoped_lock lock{readback_mutex};
        bool waited = false;
        u64 wait_ns = 0;
        if (diag && (source == ReadbackSource::CpuRead || source == ReadbackSource::CpuWrite)) {
            // Which copied image the CPU touched while its copy was pending.
            for (auto& image : readback_images) {
                if (image.copies && address < image.address + image.Bytes() && image.address < address + size) {
                    ++image.cpu_accesses;
                }
            }
        }
        OrbisStats::Timer readback_timer{OrbisStats::t_readback_wait};
        if (const u64 tick = pending_readbacks.RequiredTick(address, size, exact)) {
            ++readbacks_waited;
            waited = !scheduler.IsFree(tick);
            const auto start = diag ? std::chrono::steady_clock::now()
                                    : std::chrono::steady_clock::time_point{};
            scheduler.Wait(tick);
            if (diag) {
                wait_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now() - start).count();
            }
            RetireReadbacks();
        }
        if (diag) readback_sources.Record(source, waited, wait_ns, size);
    };
    if (assume_locks) resolve();
    else liverpool->SendCommand<true>(resolve);
    return true;
}

void TextureCache::CancelReadbacks(VAddr address, u64 size, bool exact) {
    if (!deferred_readbacks) return;
    std::scoped_lock lock{readback_mutex};
    pending_readbacks.Cancel(address, size, [this](auto& entry) {
        if (entry.watched) WatchReadback<false>(entry.address, entry.size);
        ++readbacks_canceled;
    }, exact);
}

// spartanport (ORBIS_PERF_DIAG): a request PartialHeightViews answered with a taller cached image.
void TextureCache::NotePartialView(const ImageInfo& request, const ImageInfo& used,
                                   BindingType binding) {
    ++partial_views;
    const auto same = [&](const PartialViewStat& s) {
        return s.address == request.guest_address && s.format == request.pixel_format &&
               s.used_format == used.pixel_format && s.used_height == used.size.height &&
               s.binding == binding;
    };
    auto slot = std::ranges::find_if(partial_view_stats, same);
    if (slot == partial_view_stats.end()) {
        slot = std::ranges::min_element(partial_view_stats, {}, &PartialViewStat::count);
        *slot = {request.guest_address, request.pixel_format, used.pixel_format, used.size.width,
                 used.size.height, request.size.height, request.size.height, 0, binding};
    }
    slot->min_height = std::min(slot->min_height, request.size.height);
    slot->max_height = std::max(slot->max_height, request.size.height);
    ++slot->count;
}

// spartanport (ORBIS_PERF_DIAG): every 5 s, the images FindImage created most often. Takes `mutex`
// (held by FindImage), so it runs before ProcessDownloadImages takes readback_mutex.
void TextureCache::ReportImageCreates() {
    const auto now = std::chrono::steady_clock::now();
    if (now - create_report < std::chrono::seconds(5)) {
        return;
    }
    create_report = now;
    std::scoped_lock lock{mutex};
    static constexpr const char* bindings[] = {"texture", "storage", "render target",
                                               "depth target", "video out"};
    std::printf("Image creates: %llu in 5 s\n", static_cast<unsigned long long>(images_created));
    std::ranges::sort(create_stats, std::greater{}, &CreateStat::count);
    for (u32 i = 0; i < 8 && create_stats[i].count; ++i) {
        const auto& s = create_stats[i];
        std::printf("  %u x %#llx %ux%u %s pitch %u tile %u as %s%s: %s", s.count,
                    static_cast<unsigned long long>(s.address), s.width, s.height,
                    vk::to_string(s.format).c_str(), s.pitch, s.tile, bindings[u32(s.binding)],
                    s.needs_native ? "" : " (sampled)", s.reason);
        if (s.overlaps) {
            std::printf(" (%u cached; was %#llx %ux%u %s pitch %u tile %u)", s.overlaps,
                        static_cast<unsigned long long>(s.prev_address), s.prev_width,
                        s.prev_height, vk::to_string(s.prev_format).c_str(), s.prev_pitch,
                        s.prev_tile);
        }
        std::printf("\n");
    }
    create_stats = {};
    images_created = 0;
    std::printf("Partial height views: %llu in 5 s\n", static_cast<unsigned long long>(partial_views));
    std::ranges::sort(partial_view_stats, std::greater{}, &PartialViewStat::count);
    for (u32 i = 0; i < 8 && partial_view_stats[i].count; ++i) {
        const auto& s = partial_view_stats[i];
        std::printf("  %u x %#llx %s rows %u-%u as %s, on %ux%u %s\n", s.count,
                    static_cast<unsigned long long>(s.address), vk::to_string(s.format).c_str(),
                    s.min_height, s.max_height, bindings[u32(s.binding)], s.used_width,
                    s.used_height, vk::to_string(s.used_format).c_str());
    }
    partial_view_stats = {};
    partial_views = 0;
}

// ORBIS_WATCH_IMAGE report (see s_watch above). Called from ProcessDownloadImages; takes `mutex`.
void TextureCache::ReportImageWatch() {
    if (!s_watch_addr) {
        return;
    }
    static std::chrono::steady_clock::time_point last{};
    static u64 last_hash = 0;
    const auto now = std::chrono::steady_clock::now();
    if (last != std::chrono::steady_clock::time_point{} && now - last < std::chrono::seconds(5)) {
        return;
    }
    const bool first = last == std::chrono::steady_clock::time_point{};
    last = now;

    // Guest bytes through the backing: no fault, no readback, no tracking side effects.
    std::vector<u8> bytes(s_watch_size);
    const bool read_ok = Core::Memory::Instance()->TryReadBacking(
        reinterpret_cast<void*>(s_watch_addr), bytes.data(), bytes.size());
    u64 nonzero = 0;
    u64 first_nz = ~0ull;
    for (u64 i = 0; i < bytes.size(); ++i) {
        if (bytes[i]) {
            ++nonzero;
            if (first_nz == ~0ull) first_nz = i;
        }
    }
    const u64 hash = read_ok ? XXH3_64bits(bytes.data(), bytes.size()) : 0;
    std::printf("Image watch (5 s) %#llx+%#llx: guest memory %s, %llu non-zero bytes",
                static_cast<unsigned long long>(s_watch_addr),
                static_cast<unsigned long long>(s_watch_size), read_ok ? "read" : "NOT READABLE",
                static_cast<unsigned long long>(nonzero));
    if (nonzero) {
        std::printf(" (first at +%#llx)", static_cast<unsigned long long>(first_nz));
    }
    std::printf(", content %s\n", first ? "first sample" : (hash == last_hash ? "unchanged" : "CHANGED"));
    last_hash = hash;
    if (nonzero) {
        // The first non-zero 64 bytes as half floats (the light table is RGBA16F).
        const u64 off = first_nz & ~u64{63};
        std::printf("  bytes at +%#llx:", static_cast<unsigned long long>(off));
        for (u64 i = off; i < std::min<u64>(off + 64, bytes.size()); i += 2) {
            u16 h;
            std::memcpy(&h, &bytes[i], 2);
            std::printf(" %04x", h);
        }
        std::printf("\n");
    }

    {
        std::scoped_lock lock{mutex};
        u32 found = 0;
        ForEachImageInRegion(s_watch_addr, s_watch_size, [&](ImageId image_id, Image& image) {
            ++found;
            const u32 f = static_cast<u32>(image.flags);
            std::printf("  image %#llx size %#llx %ux%u %s tile %u: flags %#x%s%s%s%s%s%s, tracked %s "
                        "[%#llx-%#llx), last touched tick %llu\n",
                        static_cast<unsigned long long>(image.info.guest_address),
                        static_cast<unsigned long long>(image.info.guest_size),
                        image.info.size.width, image.info.size.height,
                        vk::to_string(image.info.pixel_format).c_str(),
                        static_cast<u32>(image.info.tile_mode), f,
                        (f & ImageFlagBits::MaybeCpuDirty) ? " MaybeCpuDirty" : "",
                        (f & ImageFlagBits::CpuDirty) ? " CpuDirty" : "",
                        (f & ImageFlagBits::GpuDirty) ? " GpuDirty" : "",
                        (f & ImageFlagBits::GpuModified) ? " GpuModified" : "",
                        (f & ImageFlagBits::Registered) ? " Registered" : "",
                        (f & ImageFlagBits::Aliased) ? " Aliased" : "",
                        image.IsTracked() ? "yes" : "NO",
                        static_cast<unsigned long long>(image.track_addr),
                        static_cast<unsigned long long>(image.track_addr_end),
                        static_cast<unsigned long long>(image.lru_touched_tick));
        });
        if (!found) {
            std::printf("  no cached image overlaps the range\n");
        }
    }

    auto take = [](std::atomic<u64>& c) {
        return static_cast<unsigned long long>(c.exchange(0, std::memory_order_relaxed));
    };
    std::printf("  CPU write faults %llu (image CpuDirty %llu, MaybeCpuDirty %llu, head/tail untrack %llu); "
                "emulator backing writes %llu (skipped GpuModified/Aliased %llu); "
                "GPU writes %llu (at base, GpuDirty %llu); refreshes %llu (8x8 hash unchanged %llu, "
                "mip hash unchanged %llu), uploads %llu\n",
                take(s_watch.cpu_faults), take(s_watch.cpu_dirty), take(s_watch.cpu_maybe),
                take(s_watch.cpu_head_tail), take(s_watch.backing), take(s_watch.backing_skipped),
                take(s_watch.gpu_writes), take(s_watch.gpu_base_match), take(s_watch.refreshes),
                take(s_watch.hash_skips), take(s_watch.mip_hash_skips), take(s_watch.uploads));
    std::fflush(stdout);
}

// spartanport: every copy is recorded first and the GPU is waited for once. A wait per image (as
// before) left the GPU mostly idle in the game's gameplay, at about 2 FPS.
void TextureCache::ProcessDownloadImages() {
    if (Vulkan::WaitDiagnostics::Enabled()) {
        ReportImageCreates();
    }
    ReportImageWatch();
    if (deferred_readbacks) {
        // Upload workers must finish reading RAM before these pages become inaccessible.
        scheduler.WaitHostCopies();
        std::scoped_lock readback_lock{readback_mutex};
        RetireReadbacks();
        std::unique_lock lock{download_images_mutex};
        for (const ImageId image_id : download_images) {
            const auto& image = slot_images[image_id];
            if (False(image.flags & ImageFlagBits::GpuModified)) continue;
            const u64 size = u64{image.info.pitch} * image.info.size.height *
                image.info.size.depth * image.info.resources.layers * (image.info.num_bits / 8);
            if (!pending_readbacks.CanFit(size)) {
                ++readbacks_waited;
                scheduler.Finish();
                RetireReadbacks();
            }
            if (auto copy = RecordImageDownload(image_id)) {
                if (!pending_readbacks.CanFit(copy->size)) {
                    scheduler.Finish();
                    copy->staging.Invalidate();
                    OrbisWriteLog::PathScope trace_path{OrbisWriteLog::Path::TexEopDownload};
                    OwnWritebackScope own_writeback_scope_; // orbisport: our own download write-back
                    Core::Memory::Instance()->TryWriteBacking(
                        std::bit_cast<u8*>(copy->guest_address), copy->staging.mapped, copy->size);
                    runtime.GetStagingPool().FreeDeferred(copy->staging);
                } else {
                    WatchReadback<true>(copy->guest_address, copy->size);
                    if (Vulkan::WaitDiagnostics::Enabled()) {
                        // Which images go back to RAM each frame (the report lists the busiest).
                        auto* slot = std::ranges::find(readback_images, image.info.guest_address,
                                                       &ReadbackImageStat::address);
                        if (slot == readback_images.end()) {
                            slot = std::ranges::find(readback_images, VAddr{0}, &ReadbackImageStat::address);
                        }
                        if (slot != readback_images.end()) {
                            *slot = {image.info.guest_address, image.info.size.width,
                                     image.info.size.height, image.info.num_bits, slot->copies + 1,
                                     slot->cpu_accesses, image.info.pixel_format};
                        }
                    }
                    pending_readbacks.Push(copy->guest_address, copy->size,
                        scheduler.CurrentTick(), copy->staging);
                    has_pending_readbacks.store(true, std::memory_order_release);
                    ++readbacks_queued;
                    readbacks_peak_bytes = std::max(readbacks_peak_bytes, pending_readbacks.Bytes());
                }
            }
        }
        download_images.clear();
        if (Vulkan::WaitDiagnostics::Enabled()) {
            const auto now = std::chrono::steady_clock::now();
            if (now - readback_report >= std::chrono::seconds(5)) {
                std::printf("Readback profile: queued %llu, completed %llu, demand/budget waits %llu, canceled %llu, pending %.2f MiB, peak %.2f MiB\n",
                    static_cast<unsigned long long>(readbacks_queued),
                    static_cast<unsigned long long>(readbacks_completed),
                    static_cast<unsigned long long>(readbacks_waited),
                    static_cast<unsigned long long>(readbacks_canceled),
                    pending_readbacks.Bytes() / 1048576.0, readbacks_peak_bytes / 1048576.0);
                readbacks_queued = readbacks_completed = readbacks_waited = readbacks_canceled = 0;
                readbacks_peak_bytes = pending_readbacks.Bytes();
                readback_sources.Report(stdout);
                if (stale_readbacks) {
                    std::printf("Readback byte rule: %llu CPU writes went on without waiting\n",
                                static_cast<unsigned long long>(readbacks_released));
                    std::printf("Readback exact waits: %llu image uploads/frees skipped a copy "
                                "on a shared page\n",
                                static_cast<unsigned long long>(readbacks_neighbors));
                    readbacks_released = readbacks_neighbors = 0;
                }
                std::ranges::sort(readback_images, std::greater{}, &ReadbackImageStat::copies);
                for (u32 i = 0; i < 4 && readback_images[i].copies; ++i) {
                    const auto& r = readback_images[i];
                    std::printf("Readback image %#llx: %ux%u, %u bits, %s, %u copies, %u CPU accesses "
                                "while pending\n",
                                static_cast<unsigned long long>(r.address), r.width, r.height, r.bits,
                                vk::to_string(r.format).c_str(), r.copies, r.cpu_accesses);
                }
                readback_images = {};
                readback_report = now;
            }
        }
        return;
    }
    std::unique_lock lk{download_images_mutex};
    boost::container::small_vector<PendingDownload, 16> pending;
    for (const ImageId image_id : download_images) {
        if (auto download = RecordImageDownload(image_id)) {
            pending.push_back(*download);
        }
    }
    download_images.clear();
    if (pending.empty()) {
        return;
    }
    scheduler.Finish();
    OrbisWriteLog::PathScope trace_path{OrbisWriteLog::Path::TexEopDownload};
    for (const PendingDownload& download : pending) {
        download.staging.Invalidate();
        OwnWritebackScope own_writeback_scope_; // orbisport: our own download write-back
        Core::Memory::Instance()->TryWriteBacking(std::bit_cast<u8*>(download.guest_address),
                                                  download.staging.mapped, download.size);
        runtime.GetStagingPool().FreeDeferred(download.staging);
    }
}

// orbisport: one copy per mip level of a linear (untiled) image, each at its guest offset
// (mips_layout), so a download writes the whole mip chain back to guest memory. Off by default;
// ORBIS_DOWNLOAD_ALL_MIPS=1 enables it.
static bool DownloadAllMipsEnabled() {
    static const bool on = [] {
        const char* e = std::getenv("ORBIS_DOWNLOAD_ALL_MIPS");
        return e && e[0] == '1';
    }();
    return on;
}
static u32 MipChainDownloadRegions(const Image& image, u64 buffer_offset,
                                   boost::container::small_vector<vk::BufferImageCopy, 16>& out) {
    const u32 levels = image.info.resources.levels;
    if (!DownloadAllMipsEnabled() || levels <= 1 || image.info.props.is_tiled ||
        image.info.props.is_block || image.info.resources.layers != 1 || image.info.size.depth != 1) {
        return 0;
    }
    u32 end = 0;
    for (u32 m = 0; m < levels && m < image.info.mips_layout.size(); ++m) {
        const auto& mip = image.info.mips_layout[m];
        const u32 w = std::max(1u, image.info.size.width >> m);
        const u32 h = std::max(1u, image.info.size.height >> m);
        out.push_back(vk::BufferImageCopy{
            .bufferOffset = buffer_offset + mip.offset,
            .bufferRowLength = std::max(mip.pitch, w),
            .bufferImageHeight = std::max(mip.height, h),
            .imageSubresource =
                {
                    .aspectMask = image.info.props.is_depth ? vk::ImageAspectFlagBits::eDepth
                                                            : vk::ImageAspectFlagBits::eColor,
                    .mipLevel = m,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
            .imageOffset = {0, 0, 0},
            .imageExtent = {w, h, 1},
        });
        end = std::max<u32>(end, mip.offset + std::max(mip.pitch, w) * std::max(mip.height, h) *
                                                  (image.info.num_bits / 8));
    }
    return std::min<u32>(end, static_cast<u32>(image.info.guest_size));
}

std::optional<TextureCache::PendingDownload> TextureCache::RecordImageDownload(ImageId image_id) {
    Image& image = slot_images[image_id];
    if (False(image.flags & ImageFlagBits::GpuModified)) {
        return std::nullopt;
    }
    {
        // whole mip chain (linear images with mips)
        const u32 chain_size = static_cast<u32>(image.info.guest_size);
        if (DownloadAllMipsEnabled() && image.info.resources.levels > 1 && chain_size) {
            boost::container::small_vector<vk::BufferImageCopy, 16> probe;
            if (MipChainDownloadRegions(image, 0, probe)) {
                const auto download =
                    runtime.GetStagingPool().Request(chain_size, MemoryType::HostCached, 16, true);
                boost::container::small_vector<vk::BufferImageCopy, 16> regions;
                const u32 size = MipChainDownloadRegions(image, download.offset, regions);
                runtime.DownloadImage(&image, download.buffer, std::span{regions});
                TimelineLog("download(chain)", image, "all mips -> guest, GpuModified cleared");
                image.flags &= ~ImageFlagBits::GpuModified;
                return PendingDownload{image.info.guest_address, size, download};
            }
        }
    }
    const u32 calculated_size = image.info.pitch * image.info.size.height * image.info.size.depth *
                                image.info.resources.layers * (image.info.num_bits / 8);
    const u32 download_size = std::min<u32>(calculated_size, static_cast<u32>(image.info.guest_size));
    if (download_size == 0) {
        return std::nullopt;
    }
    const u32 staging_size = std::max(calculated_size, download_size);
    const auto download =
        runtime.GetStagingPool().Request(staging_size, MemoryType::HostCached, 16, true);
    const vk::BufferImageCopy image_download = {
        .bufferOffset = download.offset,
        .bufferRowLength = image.info.pitch,
        .bufferImageHeight = image.info.size.height,
        .imageSubresource =
            {
                .aspectMask = image.info.props.is_depth ? vk::ImageAspectFlagBits::eDepth
                                                        : vk::ImageAspectFlagBits::eColor,
                .mipLevel = 0,
                .baseArrayLayer = 0,
                .layerCount = image.info.resources.layers,
            },
        .imageOffset = {0, 0, 0},
        .imageExtent = {image.info.size.width, image.info.size.height, image.info.size.depth},
    };
    runtime.DownloadImage(&image, download.buffer, std::span{&image_download, 1});
    TimelineLog("download(mip0)", image, "mip 0 only -> guest, GpuModified cleared");
    image.flags &= ~ImageFlagBits::GpuModified;
    return PendingDownload{image.info.guest_address, download_size, download};
}

void TextureCache::DownloadImageMemory(ImageId image_id, bool sync) {
    Image& image = slot_images[image_id];
    ResolveReadbacks(image.info.guest_address, image.info.guest_size, true,
                     ReadbackSource::ImageDownload);
    if (False(image.flags & ImageFlagBits::GpuModified)) {
        return;
    }
    const u32 calculated_size = image.info.pitch * image.info.size.height * image.info.size.depth *
                                image.info.resources.layers * (image.info.num_bits / 8);
    u32 download_size = std::min<u32>(calculated_size, static_cast<u32>(image.info.guest_size));
    if (download_size == 0) {
        return;
    }
    // whole mip chain for linear images with mips (see MipChainDownloadRegions)
    boost::container::small_vector<vk::BufferImageCopy, 16> chain_probe;
    const bool whole_chain = MipChainDownloadRegions(image, 0, chain_probe) != 0;
    const u32 staging_size =
        whole_chain ? static_cast<u32>(image.info.guest_size) : std::max(calculated_size, download_size);
    const auto download =
        runtime.GetStagingPool().Request(staging_size, MemoryType::HostCached, 16, !sync);
    boost::container::small_vector<vk::BufferImageCopy, 16> chain;
    if (whole_chain) {
        download_size = MipChainDownloadRegions(image, download.offset, chain);
    }
    const vk::BufferImageCopy image_download = {
        .bufferOffset = download.offset,
        .bufferRowLength = image.info.pitch,
        .bufferImageHeight = image.info.size.height,
        .imageSubresource =
            {
                .aspectMask = image.info.props.is_depth ? vk::ImageAspectFlagBits::eDepth
                                                        : vk::ImageAspectFlagBits::eColor,
                .mipLevel = 0,
                .baseArrayLayer = 0,
                .layerCount = image.info.resources.layers,
            },
        .imageOffset = {0, 0, 0},
        .imageExtent = {image.info.size.width, image.info.size.height, image.info.size.depth},
    };
    if (whole_chain) {
        runtime.DownloadImage(&image, download.buffer, std::span{chain});
    } else {
        runtime.DownloadImage(&image, download.buffer, std::span{&image_download, 1});
    }
    TimelineLog(whole_chain ? "download-mem(chain)" : "download-mem(mip0)", image, sync ? "sync" : "deferred");
    if (sync) {
        scheduler.Finish();
        download.Invalidate();
        OrbisWriteLog::PathScope trace_path{OrbisWriteLog::Path::TexDownloadSync};
        OwnWritebackScope own_writeback_scope_; // orbisport: our own download write-back
        Core::Memory::Instance()->TryWriteBacking(std::bit_cast<u8*>(image.info.guest_address),
                                                  download.mapped, download_size);
    } else {
        scheduler.DeferPriorityOperation(
            [this, device_addr = image.info.guest_address, download, download_size] {
                download.Invalidate();
                OrbisWriteLog::PathScope trace_path{OrbisWriteLog::Path::TexDownloadAsync};
                OwnWritebackScope own_writeback_scope_; // orbisport: our own download write-back
                Core::Memory::Instance()->TryWriteBacking(std::bit_cast<u8*>(device_addr),
                                                          download.mapped, download_size);
                runtime.GetStagingPool().FreeDeferred(download);
            });
    }
}

void TextureCache::DiagDumpImage(ImageId image_id, const char* tag) {
    Image& image = slot_images[image_id];
    const u32 bytes_per_pixel = image.info.num_bits / 8;
    if (image.info.props.is_depth || image.info.props.is_block || bytes_per_pixel == 0) {
        return;
    }
    const u32 size = image.info.pitch * image.info.size.height * bytes_per_pixel;
    const auto download = runtime.GetStagingPool().Request(size, MemoryType::HostCached, 16);
    const vk::BufferImageCopy copy = {
        .bufferOffset = download.offset,
        .bufferRowLength = image.info.pitch,
        .bufferImageHeight = image.info.size.height,
        .imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1},
        .imageOffset = {0, 0, 0},
        .imageExtent = {image.info.size.width, image.info.size.height, 1},
    };
    runtime.DownloadImage(&image, download.buffer, std::span{&copy, 1});
    scheduler.Finish();
    download.Invalidate();
    static int sequence = 0;
    const char* dir = std::getenv("ORBIS_DIAG_DIR");
    const std::string fallback_dir = (std::filesystem::path(orbis_logs_dir()) / "diag").string();
    const char* dir_path = dir && *dir ? dir : fallback_dir.c_str();
    std::error_code ec;
    std::filesystem::create_directories(dir_path, ec);
    char path[1100];
    std::snprintf(path, sizeof(path), "%s/%03d_%s_%llx_%ux%u_p%u_b%u_f%d.raw", dir_path, sequence++, tag,
                  static_cast<unsigned long long>(image.info.guest_address), image.info.size.width,
                  image.info.size.height, image.info.pitch, bytes_per_pixel,
                  static_cast<int>(image.info.pixel_format));
    if (FILE* f = std::fopen(path, "wb")) {
        std::fwrite(download.mapped, 1, size, f);
        std::fclose(f);
        std::printf("Diag: %s\n", path);
    } else {
        std::printf("Diag: cannot write %s\n", path);
    }
}

// spartanport: images sharing guest memory (aliases), ported from cuesta4/shadPS4 (eltutz) commit
// 189ca3b6. A write to one is copied into the others before they are read, as on the PS4,
// where they are the same memory.
static bool Covers(const Extent3D& extent, const ImageInfo& info) {
    return extent.width == info.size.width && extent.height == info.size.height &&
           extent.depth == info.size.depth;
}

static bool CanAlias(const Image& lhs, const Image& rhs) {
    return GetAliasCopyExtent(lhs.info, rhs.info) || GetAliasCopyExtent(rhs.info, lhs.info);
}

template <typename Func>
void TextureCache::ForEachAlias(const Image& image, Func&& func) {
    const auto page = page_table.find(image.info.guest_address >> Traits::PageBits);
    if (page == nullptr) {
        return;
    }
    for (const ImageId candidate_id : *page) {
        Image& candidate = slot_images[candidate_id];
        if (&candidate != &image && candidate.info.guest_address == image.info.guest_address &&
            CanAlias(candidate, image)) {
            func(candidate_id, candidate);
        }
    }
}

void TextureCache::SynchronizeAlias(ImageId image_id) {
    Image& dst = slot_images[image_id];
    if (False(dst.flags & ImageFlagBits::Aliased)) {
        return;
    }
    const auto state_it = alias_states.find(dst.info.guest_address);
    if (state_it == alias_states.end()) {
        return;
    }
    AliasState& state = state_it.value();
    if (!IsLiveImage(state.backing, state.backing_uid)) {
        if (!IsLiveImage(state.writer, state.writer_uid)) {
            state.ResetAuthority();
            return;
        }
        state.backing = state.writer, state.backing_uid = state.writer_uid;
        state.writer = {}, state.writer_uid = 0;
    }
    if (state.writer == image_id && state.writer_uid == dst.image_uid) {
        return;
    }
    if (!CommitAliasWriter(state)) {
        state.ResetAuthority();
        return;
    }
    Image& current = slot_images[state.backing];
    const std::optional extent = GetAliasCopyExtent(current.info, dst.info);
    if (state.backing == image_id || current.alias_generation <= dst.alias_generation || !extent) {
        return;
    }
    CopyAlias(state.backing, image_id, *extent);
    dst.alias_generation = current.alias_generation;
    const std::optional reverse = GetAliasCopyExtent(dst.info, current.info);
    if (reverse && Covers(*reverse, current.info) && !Covers(*extent, dst.info)) {
        state.backing = image_id, state.backing_uid = dst.image_uid;
    }
}

bool TextureCache::CommitAliasWriter(AliasState& state) {
    if (!state.writer) {
        return true;
    }
    if (!IsLiveImage(state.writer, state.writer_uid) ||
        !IsLiveImage(state.backing, state.backing_uid)) {
        return false;
    }
    Image& writer = slot_images[state.writer];
    Image& backing = slot_images[state.backing];
    if (state.writer != state.backing && writer.alias_generation > backing.alias_generation) {
        const std::optional extent = GetAliasCopyExtent(writer.info, backing.info);
        if (!extent) {
            return false;
        }
        CopyAlias(state.writer, state.backing, *extent);
        backing.alias_generation = writer.alias_generation;
    }
    state.writer = {}, state.writer_uid = 0;
    return true;
}

void TextureCache::CopyAlias(ImageId src_id, ImageId dst_id, const Extent3D& extent) {
    Image& dst = slot_images[dst_id];
    runtime.CopyAliasImage(&slot_images[src_id], &dst, {extent.width, extent.height, extent.depth});
    dst.flags |= ImageFlagBits::GpuModified;
    dst.flags &= ~ImageFlagBits::Dirty;
}

void TextureCache::PublishAliasWrite(ImageId image_id) {
    Image& image = slot_images[image_id];
    image.alias_generation = ++alias_generation;
    if (False(image.flags & ImageFlagBits::Aliased)) {
        return;
    }
    std::scoped_lock lock{mutex};
    AliasState& state = alias_states[image.info.guest_address];
    if (IsLiveImage(state.backing, state.backing_uid) &&
        !CanAlias(image, slot_images[state.backing])) {
        state.ResetAuthority();
    }
    state.members = std::max(state.members, 2u);
    if (state.writer == image_id && state.writer_uid == image.image_uid) {
        return;
    }
    if (IsLiveImage(state.backing, state.backing_uid)) {
        const ImageInfo& backing = slot_images[state.backing].info;
        const std::optional extent = GetAliasCopyExtent(image.info, backing);
        if (extent && Covers(*extent, backing)) {
            state.backing = image_id, state.backing_uid = image.image_uid;
        } else {
            state.writer = image_id, state.writer_uid = image.image_uid;
        }
    } else {
        state.backing = image_id, state.backing_uid = image.image_uid;
    }
}

void TextureCache::InvalidateAlias(Image& image) {
    image.alias_generation = 0;
    if (True(image.flags & ImageFlagBits::Aliased)) {
        if (const auto it = alias_states.find(image.info.guest_address); it != alias_states.end()) {
            it.value().ResetAuthority();
        }
    }
}

void TextureCache::MarkAsMaybeDirty(ImageId image_id, Image& image) {
    if (image.hash == 0) {
        // Initialize hash
        const u8* addr = std::bit_cast<u8*>(image.info.guest_address);
        image.hash = XXH3_64bits(addr, image.info.guest_size);
    }
    image.flags |= ImageFlagBits::MaybeCpuDirty;
    UntrackImage(image_id);
}

void TextureCache::InvalidateMemory(VAddr addr, size_t size) {
    std::scoped_lock lock{mutex};
    const auto pages_start = PageManager::GetPageAddr(addr);
    const auto pages_end = PageManager::GetNextPageAddr(addr + size - 1);
    if (WatchHit(pages_start, pages_end - pages_start)) {
        WatchBump(s_watch.cpu_faults);
    }
    ForEachImageInRegion(pages_start, pages_end - pages_start, [&](ImageId image_id, Image& image) {
        const auto image_begin = image.info.guest_address;
        const auto image_end = image.info.guest_address + image.info.guest_size;
        const bool watched = WatchImage(image);
        if (image.Overlaps(addr, size)) {
            // Modified region overlaps image, so the image was definitely accessed by this fault.
            // Untrack the image, so that the range is unprotected and the guest can write freely.
            if (watched) WatchBump(s_watch.cpu_dirty);
            InvalidateAlias(image);
            image.flags |= ImageFlagBits::CpuDirty;
            TimelineLog("cpu-write->dirty", image, "guest store fault");
            UntrackImage(image_id);
        } else if (watched && image_begin >= pages_start && image_end <= pages_end) {
            WatchBump(s_watch.cpu_maybe);
            MarkAsMaybeDirty(image_id, image);
        } else if (watched) {
            WatchBump(s_watch.cpu_head_tail);
            if (pages_end < image_end) {
                UntrackImageHead(image_id);
            } else {
                UntrackImageTail(image_id);
            }
        } else if (pages_end < image_end) {
            // This page access may or may not modify the image.
            // We should not mark it as dirty now. If it really was modified
            // it will receive more invalidations on its other pages.
            // Remove tracking from this page only.
            UntrackImageHead(image_id);
        } else if (image_begin < pages_start) {
            // This page access does not modify the image but the page should be untracked.
            // We should not mark this image as dirty now. If it really was modified
            // it will receive more invalidations on its other pages.
            UntrackImageTail(image_id);
        } else {
            // Image begins and ends on this page so it can not receive any more invalidations.
            // We will check it's hash later to see if it really was modified.
            MarkAsMaybeDirty(image_id, image);
        }
    });
}

void TextureCache::NoteBackingWrite(VAddr address, u64 size) {
    std::scoped_lock lock{backing_writes_mutex};
    backing_writes.emplace_back(address, size);
    backing_writes_own.push_back(tl_own_image_writeback ? 1 : 0);
    has_backing_writes.store(true, std::memory_order_release);
}

void TextureCache::ApplyBackingWrites() {
    if (!has_backing_writes.load(std::memory_order_acquire)) {
        return;
    }
    std::vector<std::pair<VAddr, u64>> writes;
    std::vector<u8> own;
    {
        std::scoped_lock lock{backing_writes_mutex};
        writes.swap(backing_writes);
        own.swap(backing_writes_own);
        has_backing_writes.store(false, std::memory_order_release);
    }
    // SpartanPort streams textures with GPU copies through large storage images over the
    // texture pool; their readbacks put the new texels in memory without a fault. Textures
    // there kept the old contents (yellow ground #138, missing textures #194) until a restart.
    static const bool skip_own = [] {
        const char* e = std::getenv("ORBIS_OWN_WRITEBACK_DIRTY");
        return !(e && e[0] == '1');
    }();
    for (size_t wi = 0; wi < writes.size(); ++wi) {
        const auto [address, size] = writes[wi];
        const bool own_write = skip_own && wi < own.size() && own[wi];
        if (WatchHit(address, size)) {
            WatchBump(s_watch.backing);
        }
        ForEachImageInRegion(address, size, [&](ImageId image_id, Image& image) {
            // Images sharing memory with a GPU writer are synchronized by SynchronizeAlias.
            if (True(image.flags & (ImageFlagBits::GpuModified | ImageFlagBits::Aliased))) {
                if (WatchImage(image)) WatchBump(s_watch.backing_skipped);
                return;
            }
            // orbisport (2026-11-16): our own download of this image wrote its GPU data back
            // (write starts at the image's base): the image already holds those bytes, so it is
            // not CPU-dirty. Marking it re-uploaded every mip from guest memory, and a download
            // of mip 0 only left mips 1+ stale there: GoT's Hi-Z lost its GPU-built mips on
            // alternate frames (grass flicker). ORBIS_OWN_WRITEBACK_DIRTY=1: old behaviour.
            if (own_write && image.info.guest_address == address) {
                TimelineLog("own-writeback", image, "not marked dirty");
                return;
            }
            image.flags |= ImageFlagBits::CpuDirty;
            TimelineLog("cpu-write->dirty", image, "backing write");
            UntrackImage(image_id);
        });
    }
}

// orbisport (2026-11-28, diagnostic) ORBIS_GPU_DIRTY_TRACE=1: which GPU buffer writes (shader, or
// the COPY / FILL / GDS tags) make which images GPU-dirty, so that their next use re-fills them
// from the buffer and detiles them; the top pairs every 5 s.
static void NoteGpuDirty(VAddr image_address, u64 writer) {
    static const bool on = [] {
        const char* e = std::getenv("ORBIS_GPU_DIRTY_TRACE");
        return e && e[0] == '1';
    }();
    if (!on) {
        return;
    }
    static std::mutex m;
    static std::map<std::pair<VAddr, u32>, u64> counts;
    static auto last = std::chrono::steady_clock::now();
    std::scoped_lock lock{m};
    ++counts[{image_address, static_cast<u32>(writer)}];
    const auto now = std::chrono::steady_clock::now();
    if (now - last < std::chrono::seconds(5)) {
        return;
    }
    last = now;
    std::vector<std::pair<u64, std::pair<VAddr, u32>>> top;
    for (const auto& [key, n] : counts) {
        top.push_back({n, key});
    }
    std::sort(top.rbegin(), top.rend());
    std::printf("GPU-dirty images (5 s):");
    for (size_t i = 0; i < std::min<size_t>(top.size(), 16); ++i) {
        std::printf(" %#llx<-%08x x%llu", (unsigned long long)top[i].second.first,
                    top[i].second.second, (unsigned long long)top[i].first);
    }
    std::printf("\n");
    std::fflush(stdout);
    counts.clear();
}

void TextureCache::InvalidateMemoryFromGPU(VAddr address, size_t max_size) {
    // Partial buffer writes still need the image's untouched bytes in guest memory.
    ResolveReadbacks(address, max_size, true, ReadbackSource::GpuPartialWrite);
    if (WatchHit(address, max_size)) {
        WatchBump(s_watch.gpu_writes);
    }
    std::scoped_lock lock{mutex};
    ForEachImageInRegion(address, max_size, [&](ImageId image_id, Image& image) {
        // Only consider images that match base address.
        // TODO: Maybe also consider subresources
        if (image.info.guest_address != address) {
            return;
        }
        if (WatchImage(image)) WatchBump(s_watch.gpu_base_match);
        // Ensure image is reuploaded when accessed again.
        InvalidateAlias(image);
        image.flags |= ImageFlagBits::GpuDirty;
        NoteGpuDirty(address, GetGpuWriteTraceShader());
        TimelineLog("gpu-bufwrite->dirty", image);
    });
}

void TextureCache::UnmapMemory(VAddr cpu_addr, size_t size) {
    CancelReadbacks(cpu_addr, size);
    std::scoped_lock lk{mutex};

    ImageIds deleted_images;
    ForEachImageInRegion(cpu_addr, size, [&](ImageId id, Image&) { deleted_images.push_back(id); });
    for (const ImageId id : deleted_images) {
        // TODO: Download image data back to host.
        FreeImage(id);
    }
}

ImageId TextureCache::ResolveDepthOverlap(const ImageInfo& requested_info, BindingType binding,
                                          ImageId cache_image_id) {
    auto& cache_image = slot_images[cache_image_id];

    if (!cache_image.info.props.is_depth && !requested_info.props.is_depth) {
        return {};
    }

    const bool stencil_match =
        requested_info.props.has_stencil == cache_image.info.props.has_stencil;
    const bool bpp_match = requested_info.num_bits == cache_image.info.num_bits;

    // If an image in the cache has less slices we need to expand it
    bool recreate = cache_image.info.resources < requested_info.resources;

    switch (binding) {
    case BindingType::Texture:
        // The guest requires a depth sampled texture, but cache can offer only Rxf. Need to
        // recreate the image.
        recreate |= requested_info.props.is_depth && !cache_image.info.props.is_depth;
        break;
    case BindingType::Storage:
        // If the guest is going to use previously created depth as storage, the image needs to be
        // recreated. (TODO: Probably a case with linear rgba8 aliasing is legit)
        recreate |= cache_image.info.props.is_depth;
        break;
    case BindingType::RenderTarget:
        // Render target can have only Rxf format. If the cache contains only Dx[S8] we need to
        // re-create the image.
        ASSERT(!requested_info.props.is_depth);
        recreate |= cache_image.info.props.is_depth;
        break;
    case BindingType::DepthTarget:
        // The guest has requested previously allocated texture to be bound as a depth target.
        // In this case we need to convert Rx float to a Dx[S8] as requested
        recreate |= !cache_image.info.props.is_depth;

        // The guest is trying to bind a depth target and cache has it. Need to be sure that aspects
        // and bpp match
        recreate |= cache_image.info.props.is_depth && !(stencil_match && bpp_match);
        break;
    default:
        break;
    }

    if (recreate) {
        auto new_info = requested_info;
        new_info.resources = std::max(requested_info.resources, cache_image.info.resources);
        new_info.UpdateSize();
        const auto new_image_id = slot_images.insert(instance, runtime, slot_image_views, new_info);
        RegisterImage(new_image_id);

        // Inherit image usage
        auto& new_image = slot_images[new_image_id];
        new_image.usage = cache_image.usage;
        new_image.flags &= ~ImageFlagBits::Dirty;
        // When creating a depth buffer through overlap resolution don't clear it on first use.
        new_image.info.meta_info.htile_clear_mask = 0;
        runtime.CopyColorAndDepth(&cache_image, &new_image);
        {
            char d[160];
            std::snprintf(d, sizeof(d), "from %s mips %u (flags %#x), copied %u mips", vk::to_string(cache_image.info.pixel_format).c_str(), cache_image.info.resources.levels, u32(cache_image.flags), std::min(cache_image.info.resources.levels, new_image.info.resources.levels));
            TimelineLog("alias-recreate", new_image, d);
            if (TimelineWanted(new_image)) {
                const std::string src = TimelineContents(runtime, scheduler, cache_image);
                const std::string dst = TimelineContents(runtime, scheduler, new_image);
                TimelineLog("  contents src", cache_image, src.c_str());
                TimelineLog("  contents new", new_image, dst.c_str());
            }
        }

        // Free the cache image.
        FreeImage(cache_image_id);
        return new_image_id;
    }

    // Will be handled by view
    return cache_image_id;
}

std::tuple<ImageId, int, int> TextureCache::ResolveOverlap(const ImageInfo& image_info,
                                                           BindingType binding,
                                                           ImageId cache_image_id,
                                                           ImageId merged_image_id,
                                                           bool native_reads) {
    auto& cache_image = slot_images[cache_image_id];
    const bool safe_to_delete =
        scheduler.CurrentTick() - cache_image.tick_accessed_last > NumFramesBeforeRemoval;

    // Equal address
    if (image_info.guest_address == cache_image.info.guest_address) {
        const u32 lhs_block_size = image_info.num_bits * image_info.guest_samples;
        const u32 rhs_block_size = cache_image.info.num_bits * cache_image.info.guest_samples;
        // spartanport: the top rows of a cached image with the same layout. SpartanPort reads its
        // frame buffers as R8G8B8A8Uint with a height that changes every frame during Rage of
        // Sparta and weapon effects; as a "pool allocation" below, each read created and uploaded
        // a new ~8 MB image (FPS 120 -> 40).
        // - Only an integer view of another format: same-format requests here are real pool
        //   reuse (with them, normalized sampling read the wrong rows and blew out exposure).
        // - Only for shaders that read with integer coordinates (ImageResource::needs_native):
        //   normalized sampling of the taller image would read and clamp at the wrong rows.
        // - Known limit: the view keeps the cached size. A size query sees it, and accesses past
        //   the requested extent but inside the cached one reach the frame buffer instead of
        //   being dropped (robustImageAccess2 bounds by the taller image).
        const auto& a = image_info;
        const auto& b = cache_image.info;
        const auto is_integer = [](vk::Format format) {
            const std::string_view numeric = vk::componentNumericFormat(format, 0);
            return numeric == "UINT" || numeric == "SINT";
        };
        // Config: "Fast screen effects" (ORBIS_PARTIAL_HEIGHT_VIEWS=0 turns it off).
        static const bool partial_views_enabled = [] {
            const char* value = std::getenv("ORBIS_PARTIAL_HEIGHT_VIEWS");
            return !value || value[0] != '0';
        }();
        if (partial_views_enabled && !OrbisToggle::Disabled(OrbisToggle::PartialHeightViews) &&
            (binding == BindingType::Texture || binding == BindingType::Storage) && native_reads &&
            a.pixel_format != b.pixel_format && is_integer(a.pixel_format) &&
            lhs_block_size == rhs_block_size && a.pitch == b.pitch && a.tile_mode == b.tile_mode &&
            a.type == b.type && a.size.width <= b.size.width && a.size.height < b.size.height &&
            a.size.depth == 1 && b.size.depth == 1 && a.resources.levels == 1 &&
            a.resources.layers == 1 && b.resources.levels == 1 && b.resources.layers == 1 &&
            !a.props.is_block && !b.props.is_block && !a.props.is_depth && !b.props.is_depth &&
            IsVulkanFormatCompatible(b.pixel_format, a.pixel_format)) {
            // With partial images left from before at this address, FindImage's later iterations
            // compare the merged image against the taller ones, so the loop ends on the full
            // image (a taller non-integer image falls to the pool path and keeps the merged one).
            // Counted only on the request's own comparison (a is the merged image afterwards).
            if (Vulkan::WaitDiagnostics::Enabled() && !merged_image_id) {
                NotePartialView(a, b, binding);
            }
            return {cache_image_id, -1, -1};
        }
        if (image_info.BlockDim() != cache_image.info.BlockDim() ||
            lhs_block_size != rhs_block_size) {
            // Very likely this kind of overlap is caused by allocation from a pool.
            if (safe_to_delete) {
                FreeImage(cache_image_id);
            }
            return {merged_image_id, -1, -1};
        }

        if (const auto depth_image_id = ResolveDepthOverlap(image_info, binding, cache_image_id)) {
            return {depth_image_id, -1, -1};
        }

        // Compressed view of uncompressed image with same block size.
        if (image_info.props.is_block && !cache_image.info.props.is_block) {
            return {ExpandImage(image_info, cache_image_id), -1, -1};
        }

        if (image_info.guest_size == cache_image.info.guest_size &&
            (image_info.type == AmdGpu::ImageType::Color3D ||
             cache_image.info.type == AmdGpu::ImageType::Color3D)) {
            return {ExpandImage(image_info, cache_image_id), -1, -1};
        }

        const bool pow2_padding_only =
            image_info.props.is_pow2 != cache_image.info.props.is_pow2 &&
            image_info.tile_mode == cache_image.info.tile_mode &&
            image_info.size == cache_image.info.size &&
            image_info.pitch == cache_image.info.pitch && image_info.resources.levels == 1 &&
            cache_image.info.resources.levels == 1 && image_info.resources.layers == 1 &&
            cache_image.info.resources.layers == 1;

        // Size and resources are less than or equal, use image view.
        if (image_info.pixel_format != cache_image.info.pixel_format ||
            image_info.guest_size <= cache_image.info.guest_size || pow2_padding_only) {
            auto result_id = merged_image_id ? merged_image_id : cache_image_id;
            const auto& result_image = slot_images[result_id];
            const bool is_compatible =
                IsVulkanFormatCompatible(result_image.info.pixel_format, image_info.pixel_format);
            return {is_compatible ? result_id : ImageId{}, -1, -1};
        }

        // Size and resources are greater, expand the image.
        if (image_info.type == cache_image.info.type &&
            image_info.resources > cache_image.info.resources) {
            return {ExpandImage(image_info, cache_image_id), -1, -1};
        }

        // Size is greater but resources are not, because the tiling mode is different.
        // Likely the address is reused for a image with a different tiling mode.
        if (image_info.tile_mode != cache_image.info.tile_mode) {
            if (safe_to_delete) {
                FreeImage(cache_image_id);
            }
            return {merged_image_id, -1, -1};
        }

        // Enhanced debug logging for unreachable case
        // Calculate expected size based on format and dimensions
        u64 expected_size =
            (static_cast<u64>(image_info.size.width) * static_cast<u64>(image_info.size.height) *
             static_cast<u64>(image_info.size.depth) * static_cast<u64>(image_info.num_bits) / 8);
        LOG_ERROR(Render_Vulkan,
                  "Unresolvable image overlap with equal memory address:\n"
                  "=== OLD IMAGE (cached) ===\n"
                  "  Address:        {:#x}\n"
                  "  Size:           {:#x} bytes\n"
                  "  Format:         {}\n"
                  "  Type:           {}\n"
                  "  Width:          {}\n"
                  "  Height:         {}\n"
                  "  Depth:          {}\n"
                  "  Pitch:          {}\n"
                  "  Mip levels:     {}\n"
                  "  Array layers:   {}\n"
                  "  Samples:        {}\n"
                  "  Tile mode:      {:#x}\n"
                  "  Block size:     {} bits\n"
                  "  Is block-comp:  {}\n"
                  "  Guest size:     {:#x}\n"
                  "  Last accessed:  tick {}\n"
                  "  Safe to delete: {}\n"
                  "  isPow2:         {}\n"
                  "  Alt tile:       {}\n"
                  "\n"
                  "=== NEW IMAGE (requested) ===\n"
                  "  Address:        {:#x}\n"
                  "  Size:           {:#x} bytes\n"
                  "  Format:         {}\n"
                  "  Type:           {}\n"
                  "  Width:          {}\n"
                  "  Height:         {}\n"
                  "  Depth:          {}\n"
                  "  Pitch:          {}\n"
                  "  Mip levels:     {}\n"
                  "  Array layers:   {}\n"
                  "  Samples:        {}\n"
                  "  Tile mode:      {:#x}\n"
                  "  Block size:     {} bits\n"
                  "  Is block-comp:  {}\n"
                  "  Guest size:     {:#x}\n"
                  "  isPow2:         {}\n"
                  "  Alt tile:       {}\n"
                  "\n"
                  "=== COMPARISON ===\n"
                  "  Same format:           {}\n"
                  "  Same type:             {}\n"
                  "  Same tile mode:        {}\n"
                  "  Same block size:       {}\n"
                  "  Same BlockDim:         {}\n"
                  "  Same pitch:            {}\n"
                  "  Same pow2:             {}\n"
                  "  Same alt tile:         {}\n"
                  "  Old resources <= new:  {} (old: {}, new: {})\n"
                  "  Old size <= new size:  {}\n"
                  "  Expected size (calc):  {} bytes\n"
                  "  Size ratio (new/expected): {:.2f}x\n"
                  "  Size ratio (new/old):  {:.2f}x\n"
                  "  Old vs expected diff:  {} bytes ({:+.2f}%)\n"
                  "  New vs expected diff:  {} bytes ({:+.2f}%)\n"
                  "  Merged image ID:       {}\n"
                  "  Binding type:          {}\n"
                  "  Current tick:          {}\n"
                  "  Age (ticks since last access): {}",

                  // Old image details
                  cache_image.info.guest_address, cache_image.info.guest_size,
                  vk::to_string(cache_image.info.pixel_format),
                  static_cast<int>(cache_image.info.type), cache_image.info.size.width,
                  cache_image.info.size.height, cache_image.info.size.depth, cache_image.info.pitch,
                  cache_image.info.resources.levels, cache_image.info.resources.layers,
                  cache_image.info.num_samples, static_cast<u32>(cache_image.info.tile_mode),
                  cache_image.info.num_bits, +cache_image.info.props.is_block,
                  cache_image.info.guest_size, cache_image.tick_accessed_last, safe_to_delete,
                  bool(cache_image.info.props.is_pow2), cache_image.info.alt_tile,

                  // New image details
                  image_info.guest_address, image_info.guest_size,
                  vk::to_string(image_info.pixel_format), static_cast<int>(image_info.type),
                  image_info.size.width, image_info.size.height, image_info.size.depth,
                  image_info.pitch, image_info.resources.levels, image_info.resources.layers,
                  image_info.num_samples, static_cast<u32>(image_info.tile_mode),
                  image_info.num_bits, image_info.props.is_block, image_info.guest_size,
                  bool(image_info.props.is_pow2), image_info.alt_tile,

                  // Comparison
                  (image_info.pixel_format == cache_image.info.pixel_format),
                  (image_info.type == cache_image.info.type),
                  (image_info.tile_mode == cache_image.info.tile_mode),
                  (image_info.num_bits == cache_image.info.num_bits),
                  (image_info.BlockDim() == cache_image.info.BlockDim()),
                  (image_info.pitch == cache_image.info.pitch),
                  (image_info.props.is_pow2 == cache_image.info.props.is_pow2),
                  (image_info.alt_tile == cache_image.info.alt_tile),
                  (cache_image.info.resources <= image_info.resources),
                  cache_image.info.resources.levels, image_info.resources.levels,
                  (cache_image.info.guest_size <= image_info.guest_size), expected_size,

                  // Size ratios
                  static_cast<double>(image_info.guest_size) / expected_size,
                  static_cast<double>(image_info.guest_size) / cache_image.info.guest_size,

                  // Difference between actual and expected sizes with percentages
                  static_cast<s64>(cache_image.info.guest_size) - static_cast<s64>(expected_size),
                  (static_cast<double>(cache_image.info.guest_size) / expected_size - 1.0) * 100.0,

                  static_cast<s64>(image_info.guest_size) - static_cast<s64>(expected_size),
                  (static_cast<double>(image_info.guest_size) / expected_size - 1.0) * 100.0,

                  merged_image_id.index, static_cast<int>(binding), scheduler.CurrentTick(),
                  scheduler.CurrentTick() - cache_image.tick_accessed_last);

        UNREACHABLE_MSG("Encountered unresolvable image overlap with equal memory address.");
    }

    // Right overlap, the image requested is a possible subresource of the image from cache.
    if (image_info.guest_address > cache_image.info.guest_address) {
        if (auto mip = image_info.MipOf(cache_image.info); mip >= 0) {
            if (auto slice = image_info.SliceOf(cache_image.info, mip); slice >= 0) {
                return {cache_image_id, mip, slice};
            }
        }

        // Image isn't a subresource but a chance overlap.
        if (safe_to_delete) {
            FreeImage(cache_image_id);
        }

        return {{}, -1, -1};
    } else {
        // Left overlap, the image from cache is a possible subresource of the image requested
        if (auto mip = cache_image.info.MipOf(image_info); mip >= 0) {
            if (auto slice = cache_image.info.SliceOf(image_info, mip); slice >= 0) {
                // We have a larger image created and a separate one, representing a subres of it
                // bound as render target. In this case we need to rebind render target.
                if (cache_image.binding.is_target) {
                    cache_image.binding.needs_rebind = 1u;
                    if (merged_image_id) {
                        GetImage(merged_image_id).binding.is_target = 1u;
                    }

                    FreeImage(cache_image_id);
                    return {merged_image_id, -1, -1};
                }

                // We need to have a larger, already allocated image to copy this one into
                if (merged_image_id) {
                    auto& merged_image = slot_images[merged_image_id];
                    runtime.CopyMip(&cache_image, &merged_image, mip, slice);
                    FreeImage(cache_image_id);
                }
            }
        }
    }

    return {merged_image_id, -1, -1};
}

ImageId TextureCache::ExpandImage(const ImageInfo& info, ImageId image_id) {
    const auto new_image_id = slot_images.insert(instance, runtime, slot_image_views, info);
    RegisterImage(new_image_id);

    auto& src_image = slot_images[image_id];
    auto& new_image = slot_images[new_image_id];

    RefreshImage(new_image);
    runtime.CopyImage(&src_image, &new_image);

    if (src_image.binding.is_bound || src_image.binding.is_target) {
        src_image.binding.needs_rebind = 1u;
    }

    FreeImage(image_id);
    TrackImage(new_image_id);
    return new_image_id;
}

ImageId TextureCache::FindImage(ImageDesc& desc, bool exact_fmt) {
    const auto& info = desc.info;
    ASSERT(info.guest_address != 0);
    memmap_note_gpu_texture(info.guest_address, info.guest_size);

    std::scoped_lock lock{mutex};

    u64 key_hash = info.guest_address ^ info.guest_size << 17 ^ u64(info.pixel_format) << 40 ^
                   u64(info.size.width) << 24 ^ info.size.height ^ u64(desc.type) << 58 ^
                   u64(exact_fmt) << 63 ^ u64(desc.needs_native) << 62;
    key_hash = (key_hash ^ key_hash >> 33) * 0xFF51AFD7ED558CCDull;
    key_hash = (key_hash ^ key_hash >> 33) * 0xC4CEB9FE1A85EC53ull;
    key_hash ^= key_hash >> 33;
    auto& cached = find_image_cache[key_hash % find_image_cache.size()];
    // An exact match stays valid while that image is registered with the same description;
    // resolved overlaps (views into other images) only until any image registration changes.
    const auto still_exact = [&] {
        if (cached.view_mip >= 0 || cached.view_slice >= 0 || !cached.image_id) {
            return false;
        }
        const Image& image = slot_images[cached.image_id];
        return True(image.flags & ImageFlagBits::Registered) &&
               image.info.guest_address == info.guest_address &&
               image.info.guest_size == info.guest_size && image.info.size == info.size &&
               image.info.pixel_format == info.pixel_format;
    };
    if ((cached.generation == registry_generation.load(std::memory_order_relaxed) || still_exact()) &&
        cached.address == info.guest_address &&
        cached.size == info.guest_size && cached.extent == info.size &&
        cached.format == info.pixel_format && cached.type == info.type &&
        cached.exact_fmt == exact_fmt && cached.binding == desc.type &&
        cached.needs_native == desc.needs_native && cached.levels == info.resources.levels && cached.layers == info.resources.layers &&
        !OrbisToggle::Disabled(OrbisToggle::FindImageCache)) {
        Image& image = slot_images[cached.image_id];
        image.tick_accessed_last = scheduler.CurrentTick();
        TouchImage(image);
        if (cached.view_mip > 0) {
            desc.view_info.range.base.level = cached.view_mip;
        }
        if (cached.view_slice > 0) {
            desc.view_info.range.base.layer = cached.view_slice;
        }
        return cached.image_id;
    }

    ImageIds image_ids;
    ForEachImageInRegion(info.guest_address, info.guest_size,
                         [&](ImageId image_id, Image& image) { image_ids.push_back(image_id); });

    ImageId image_id{};

    // Check for a perfect match first
    for (const auto& cache_id : image_ids) {
        auto& cache_image = slot_images[cache_id];
        if (cache_image.info.guest_address != info.guest_address) {
            continue;
        }
        if (cache_image.info.guest_size != info.guest_size) {
            continue;
        }
        if (cache_image.info.size != info.size) {
            continue;
        }
        if (!IsVulkanFormatCompatible(cache_image.info.pixel_format, info.pixel_format) ||
            (cache_image.info.type != info.type && info.size != Extent3D{1, 1, 1})) {
            continue;
        }
        if (exact_fmt && info.pixel_format != cache_image.info.pixel_format) {
            continue;
        }
        image_id = cache_id;
    }

    // spartanport (ORBIS_PERF_DIAG): what was cached here, read before overlap resolution may free it.
    const bool diag = Vulkan::WaitDiagnostics::Enabled();
    CreateStat created{info.guest_address, info.size.width, info.size.height, 1, info.pixel_format,
                       desc.type, image_ids.empty() ? "nothing cached" : "overlap unresolved"};
    if (diag && !image_id && !image_ids.empty()) {
        const auto same = std::ranges::find_if(image_ids, [&](ImageId id) {
            return slot_images[id].info.guest_address == info.guest_address;
        });
        const auto& prev = slot_images[same != image_ids.end() ? *same : image_ids.front()].info;
        created.prev_address = prev.guest_address;
        created.prev_width = prev.size.width;
        created.prev_height = prev.size.height;
        created.prev_format = prev.pixel_format;
        created.overlaps = static_cast<u32>(image_ids.size());
        created.prev_pitch = prev.pitch;
        created.prev_tile = static_cast<u32>(prev.tile_mode);
    }
    created.pitch = info.pitch;
    created.needs_native = desc.needs_native;
    created.tile = static_cast<u32>(info.tile_mode);

    // Try to resolve overlaps (if any)
    int view_mip{-1};
    int view_slice{-1};
    if (!image_id) {
        for (const auto& cache_id : image_ids) {
            view_mip = -1;
            view_slice = -1;

            const auto& merged_info = image_id ? slot_images[image_id].info : info;
            auto [overlap_image_id, overlap_view_mip, overlap_view_slice] =
                ResolveOverlap(merged_info, desc.type, cache_id, image_id, desc.needs_native);
            if (overlap_image_id) {
                image_id = overlap_image_id;
                view_mip = overlap_view_mip;
                view_slice = overlap_view_slice;
            }
        }
    }

    if (image_id) {
        Image& image_resolved = slot_images[image_id];
        if (exact_fmt && info.pixel_format != image_resolved.info.pixel_format) {
            // Cannot reuse this image as we need the exact requested format.
            image_id = {};
            created.reason = "exact format";
        } else if (image_resolved.info.resources < info.resources) {
            // The image was clearly picked up wrong.
            FreeImage(image_id);
            image_id = {};
            LOG_WARNING(Render_Vulkan, "Image overlap resolve failed");
            created.reason = "fewer resources";
        }
    }
    // Create and register a new image
    if (!image_id) {
        if (s_image_overlap_trace) {
            static int s_count_4cb4 = 0;
            static int s_count_983a = 0;
            int* target_counter = nullptr;
            if (desc.shader_hash == 0x4cb4d5eafb393a9full) target_counter = &s_count_4cb4;
            else if (desc.shader_hash == 0x983a0acdd416d480ull) target_counter = &s_count_983a;
            if (target_counter && *target_counter < 20) {
                (*target_counter)++;
                const auto& r = desc.raw_tsharp;
                std::printf("Shader 0x%016llx image create #%d (slot %u, %s): addr 0x%llx, size 0x%llx (%ux%u), fmt %s, tile %u\n"
                            "  T# dwords: %08x %08x %08x %08x %08x %08x %08x %08x (offset %u in %s)\n",
                            static_cast<unsigned long long>(desc.shader_hash),
                            *target_counter,
                            desc.binding_slot,
                            desc.srt_fallback ? "resource-table fallback" : "resolved normally",
                            static_cast<unsigned long long>(info.guest_address),
                            static_cast<unsigned long long>(info.guest_size),
                            info.size.width, info.size.height,
                            vk::to_string(info.pixel_format).c_str(),
                            static_cast<unsigned>(info.tile_mode),
                            r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7],
                            desc.srt_offset,
                            desc.srt_offset < 16 ? "user-data" : "resource-table");
                std::fflush(stdout);
            }

            for (const auto& cache_id : image_ids) {
                if (!slot_images.is_allocated(cache_id)) {
                    continue;
                }
                const auto& existing_image = slot_images[cache_id];
                if (existing_image.info.guest_address != info.guest_address ||
                    existing_image.info.pixel_format != info.pixel_format) {
                    const auto pair = std::make_pair(
                        std::min(info.guest_address, existing_image.info.guest_address),
                        std::max(info.guest_address, existing_image.info.guest_address));
                    if (s_seen_overlap_pairs.insert(pair).second) {
                        std::printf("Image overlap: new [0x%llx, size 0x%llx (%ux%u), %s, tile %u] overlaps existing [0x%llx, size 0x%llx (%ux%u), %s, tile %u]; shader 0x%016llx slot %u (%s)\n",
                                    static_cast<unsigned long long>(info.guest_address),
                                    static_cast<unsigned long long>(info.guest_size),
                                    info.size.width, info.size.height,
                                    vk::to_string(info.pixel_format).c_str(),
                                    static_cast<unsigned>(info.tile_mode),
                                    static_cast<unsigned long long>(existing_image.info.guest_address),
                                    static_cast<unsigned long long>(existing_image.info.guest_size),
                                    existing_image.info.size.width, existing_image.info.size.height,
                                    vk::to_string(existing_image.info.pixel_format).c_str(),
                                    static_cast<unsigned>(existing_image.info.tile_mode),
                                    static_cast<unsigned long long>(desc.shader_hash),
                                    desc.binding_slot,
                                    desc.srt_fallback ? "resource-table fallback (SRT walker failure)" : "resolved normally");
                        std::fflush(stdout);
                    }
                }
            }
        }
        image_id = slot_images.insert(instance, runtime, slot_image_views, info);
        RegisterImage(image_id);
        if (diag) {
            ++images_created;
            const auto same = [&](const CreateStat& s) {
                return s.address == created.address && s.width == created.width &&
                       s.height == created.height && s.format == created.format &&
                       s.binding == created.binding;
            };
            auto slot = std::ranges::find_if(create_stats, same);
            if (slot != create_stats.end()) {
                created.count = slot->count + 1;
            } else {
                // A free slot, else the least seen one.
                slot = std::ranges::min_element(create_stats, {}, &CreateStat::count);
            }
            *slot = created;
        }
    }

    Image& image = slot_images[image_id];
    image.tick_accessed_last = scheduler.CurrentTick();
    TouchImage(image);

    // If the image requested is a subresource of the image from cache record its location.
    if (view_mip > 0) {
        desc.view_info.range.base.level = view_mip;
    }
    if (view_slice > 0) {
        desc.view_info.range.base.layer = view_slice;
    }

    cached = FindImageCacheEntry{
        .address = info.guest_address,
        .size = info.guest_size,
        .extent = info.size,
        .format = info.pixel_format,
        .type = info.type,
        .exact_fmt = exact_fmt,
        .binding = desc.type,
        .needs_native = desc.needs_native,
        .levels = info.resources.levels,
        .layers = info.resources.layers,
        .generation = registry_generation.load(std::memory_order_relaxed),
        .image_id = image_id,
        .view_mip = view_mip,
        .view_slice = view_slice,
    };
    return image_id;
}

bool TextureCache::AnyImageOverlaps(VAddr address, size_t size) {
    if (size == 0) {
        return false;
    }
    std::scoped_lock lock{mutex};
    const u64 page_end = (address + size - 1) >> Traits::PageBits;
    for (u64 page = address >> Traits::PageBits; page <= page_end; ++page) {
        const auto it = page_table.find(page);
        if (it == nullptr) {
            continue;
        }
        for (const ImageId image_id : *it) {
            if (slot_images[image_id].Overlaps(address, size)) {
                return true;
            }
        }
    }
    return false;
}

ImageId TextureCache::FindImageFromRange(VAddr address, size_t size, bool ensure_valid) {
    ImageIds image_ids;
    ForEachImageInRegion(address, size, [&](ImageId image_id, Image& image) {
        if (image.info.guest_address != address) {
            return;
        }
        if (ensure_valid && !image.SafeToDownload()) {
            return;
        }
        image_ids.push_back(image_id);
    });
    if (image_ids.size() == 1) {
        // Sometimes image size might not exactly match with requested buffer size
        // If we only found 1 candidate image use it without too many questions.
        return image_ids.back();
    }
    if (!image_ids.empty()) {
        for (s32 i = 0; i < image_ids.size(); ++i) {
            Image& image = slot_images[image_ids[i]];
            if (image.info.guest_size == size) {
                return image_ids[i];
            }
        }
        LOG_WARNING(Render_Vulkan,
                    "Failed to find exact image match for copy addr={:#x}, size={:#x}", address,
                    size);
    }
    return {};
}

bool TextureCache::WantsReadback(const Image& image) const {
    if (readback_linear_images && (!image.info.props.is_tiled || image.info.size.width <= 8)) {
        return true;
    }
    if (!readback_image_dims.empty() && !image.info.props.is_tiled) {
        for (const auto& [w, h] : readback_image_dims) {
            if (image.info.size.width == w && image.info.size.height == h) {
                return true;
            }
        }
    }
    return readback_tiny_images && image.info.size.width <= 8 && image.info.size.height <= 8;
}

ImageView& TextureCache::FindTexture(ImageId image_id, const ImageDesc& desc, ViewMemo* memo,
                                     bool refresh) {
    Image& image = slot_images[image_id];
    {
        char d[96];
        std::snprintf(d, sizeof(d), "mips %u+%u", desc.view_info.range.base.level, desc.view_info.range.extent.levels);
        TimelineLog(desc.type == BindingType::Storage ? "bind-storage(W)" : "bind-texture(R)", image, d);
    }
    if (desc.type != BindingType::Storage && TimelineWanted(image)) {
        // first texture bind of this image in this frame: what the reader samples
        static std::unordered_map<u64, u64> last_frame;
        const u64 key = image.info.guest_address ^ (u64(image.info.pixel_format) << 48);
        const u64 f = Vulkan::g_presented_frames.load(std::memory_order_relaxed);
        if (last_frame[key] != f + 1) {
            last_frame[key] = f + 1;
            const std::string c = TimelineContents(runtime, scheduler, image);
            TimelineLog("  contents at read", image, c.c_str());
        }
    }
    if (desc.type == BindingType::Storage) {
        image.flags |= ImageFlagBits::GpuModified;
        if (WantsReadback(image) && image.info.guest_address != 0) {
            std::unique_lock lk{download_images_mutex};
            download_images.emplace(image_id);
        }
    }
    if (refresh) {
        UpdateImage(image_id);
    }
    if (desc.type == BindingType::Storage) {
        PublishAliasWrite(image_id);
    }
    if (memo && !OrbisToggle::Disabled(OrbisToggle::TextureViewMemo)) {
        if (memo->image_id == image_id && memo->backing == image.backing && memo->view_id) {
            return slot_image_views[memo->view_id];
        }
        ImageView& view = image.FindView(desc.view_info);
        const auto& ids = image.backing->image_view_ids;
        const u32 last = image.backing->last_view;
        memo->image_id = image_id;
        memo->backing = image.backing;
        memo->view_id = last < ids.size() && &slot_image_views[ids[last]] == &view ? ids[last]
                                                                                    : ids.back();
        return view;
    }
    return image.FindView(desc.view_info);
}

ImageView& TextureCache::FindRenderTarget(ImageId image_id, const ImageDesc& desc) {
    Image& image = slot_images[image_id];
    TimelineLog("bind-rt(W)", image);
    image.flags |= ImageFlagBits::GpuModified;
    if (WantsReadback(image)) {
        std::unique_lock lk{download_images_mutex};
        download_images.emplace(image_id);
    }
    image.usage.render_target = 1u;
    UpdateImage(image_id);
    PublishAliasWrite(image_id);

    // Register meta data for this color buffer
    if (desc.info.meta_info.cmask_addr) {
        surface_metas.emplace(desc.info.meta_info.cmask_addr,
                              MetaDataInfo{.type = MetaType::CMask});
        image.info.meta_info.cmask_addr = desc.info.meta_info.cmask_addr;
    }

    if (desc.info.meta_info.fmask_addr) {
        surface_metas.emplace(desc.info.meta_info.fmask_addr,
                              MetaDataInfo{.type = MetaType::FMask});
        image.info.meta_info.fmask_addr = desc.info.meta_info.fmask_addr;
    }

    return image.FindView(desc.view_info, false);
}

ImageView& TextureCache::FindDepthTarget(ImageId image_id, const ImageDesc& desc) {
    Image& image = slot_images[image_id];
    TimelineLog("bind-depth(W)", image);
    image.flags |= ImageFlagBits::GpuModified;
    image.usage.depth_target = 1u;
    UpdateImage(image_id);

    // Register meta data for this depth buffer
    if (desc.info.meta_info.htile_addr) {
        surface_metas.emplace(desc.info.meta_info.htile_addr,
                              MetaDataInfo{.type = MetaType::HTile,
                                           .clear_mask = image.info.meta_info.htile_clear_mask});
        image.info.meta_info.htile_addr = desc.info.meta_info.htile_addr;
    }

    // If there is a stencil attachment, link depth and stencil.
    if (desc.info.stencil_addr != 0) {
        ImageId stencil_id{};
        ForEachImageInRegion(desc.info.stencil_addr, desc.info.stencil_size,
                             [&](ImageId image_id, Image& image) {
                                 if (image.info.guest_address == desc.info.stencil_addr) {
                                     stencil_id = image_id;
                                 }
                             });
        if (!stencil_id) {
            ImageInfo info{};
            info.guest_address = desc.info.stencil_addr;
            info.guest_size = desc.info.stencil_size;
            info.size = desc.info.size;
            stencil_id = slot_images.insert(instance, runtime, slot_image_views, info);
            RegisterImage(stencil_id);
        }
        Image& stencil_image = slot_images[stencil_id];
        TouchImage(stencil_image);
        stencil_image.AssociateDepth(image_id, image.image_uid);
    }

    return image.FindView(desc.view_info, false);
}

void TextureCache::RefreshImage(Image& image) {
    if (False(image.flags & ImageFlagBits::Dirty) || image.info.guest_samples > 1) {
        return;
    }
    const bool is_cpu_dirty = True(image.flags & ImageFlagBits::CpuDirty);
    const bool is_maybe_cpu_dirty = True(image.flags & ImageFlagBits::MaybeCpuDirty);
    const bool watched = WatchImage(image);
    if (watched) WatchBump(s_watch.refreshes);
    ResolveReadbacks(image.info.guest_address, image.info.guest_size, true,
                     ReadbackSource::ImageRefresh);
    OrbisStats::Timer timer{OrbisStats::t_refresh};

    RENDERER_TRACE;
    TRACE_HINT(fmt::format("{:x}:{:x}", image.info.guest_address, image.info.guest_size));

    if (True(image.flags & ImageFlagBits::MaybeCpuDirty) &&
        False(image.flags & ImageFlagBits::CpuDirty)) {
        // The image size should be less than page size to be considered MaybeCpuDirty
        // So this calculation should be very uncommon and reasonably fast
        // For now we'll just check up to 64 first pixels
        const auto addr = std::bit_cast<u8*>(image.info.guest_address);
        const u32 w = std::min(image.info.size.width, u32(8));
        const u32 h = std::min(image.info.size.height, u32(8));

        const u32 s_w = image.info.props.is_block ? Common::DivCeil(w, 4u) : w;
        const u32 s_h = image.info.props.is_block ? Common::DivCeil(h, 4u) : h;
        const u32 size = s_w * s_h * (image.info.num_bits / 8);
        const u64 hash = XXH3_64bits(addr, size);
        if (image.hash == hash) {
            if (watched) WatchBump(s_watch.hash_skips);
            image.flags &= ~ImageFlagBits::MaybeCpuDirty;
            return;
        }
        image.hash = hash;
    }

    const u32 num_layers = image.info.resources.layers;
    const u32 num_mips = image.info.resources.levels;
    const bool is_gpu_modified = True(image.flags & ImageFlagBits::GpuModified);
    const bool is_gpu_dirty = True(image.flags & ImageFlagBits::GpuDirty);

    OrbisStats::image_upload_bytes.fetch_add(image.info.guest_size, std::memory_order_relaxed);
    if (is_cpu_dirty) {   // ORBIS_MEMWATCH: guest bytes the CPU wrote, copied into the image
        memwatch_copy_to_gpu(image.info.guest_address, image.info.guest_size, MEMWATCH_UP_IMAGE);
    }
    boost::container::small_vector<vk::BufferImageCopy, 14> image_copies;
    for (u32 m = image.info.first_resident_level; m < num_mips; m++) {
        const u32 width = std::max(image.info.size.width >> m, 1u);
        const u32 height = std::max(image.info.size.height >> m, 1u);
        const u32 depth =
            image.info.props.is_volume ? std::max(image.info.size.depth >> m, 1u) : 1u;
        const auto [mip_size, mip_pitch, mip_height, mip_offset] = image.info.mips_layout[m];

        // Protect GPU modified resources from accidental CPU reuploads.
        if (is_gpu_modified && !is_gpu_dirty) {
            const u8* addr = std::bit_cast<u8*>(image.info.guest_address);
            const u64 hash = XXH3_64bits(addr + mip_offset, mip_size);
            if (image.mip_hashes[m] == hash) {
                continue;
            }
            image.mip_hashes[m] = hash;
        }

        const u32 extent_width = mip_pitch ? std::min(mip_pitch, width) : width;
        const u32 extent_height = mip_height ? std::min(mip_height, height) : height;
        image_copies.push_back({
            .bufferOffset = mip_offset,
            .bufferRowLength = mip_pitch,
            .bufferImageHeight = mip_height,
            .imageSubresource{
                .aspectMask = image.aspect_mask & ~vk::ImageAspectFlagBits::eStencil,
                .mipLevel = m,
                .baseArrayLayer = 0,
                .layerCount = num_layers,
            },
            .imageOffset = {0, 0, 0},
            .imageExtent = {extent_width, extent_height, depth},
        });
    }

    if (image_copies.empty()) {
        if (watched) WatchBump(s_watch.mip_hash_skips);
        image.flags &= ~ImageFlagBits::Dirty;
        return;
    }
    if (watched) WatchBump(s_watch.uploads);
    {
        char d[200];
        int n = std::snprintf(d, sizeof(d), "%s%s%s mips", is_cpu_dirty ? "CpuDirty " : "", is_gpu_modified ? "GpuModified " : "", is_gpu_dirty ? "GpuDirty " : "");
        for (const auto& c : image_copies) {
            if (n < int(sizeof(d)) - 4) n += std::snprintf(d + n, sizeof(d) - n, " %u", c.imageSubresource.mipLevel);
        }
        TimelineLog("upload-from-guest", image, d);
    }

    scheduler.EndRendering();

    const auto [in_buffer, in_offset] =
        buffer_cache.ObtainBufferForImage(image.info.guest_address, image.info.guest_size);
    const auto [buffer, offset] = tile_manager.DetileImage(in_buffer, in_offset, image.info);
    for (auto& copy : image_copies) {
        copy.bufferOffset += offset;
    }

    runtime.UploadImage(&image, buffer, image_copies);

    static const bool s_upload_trace = [] {
        const char* env = std::getenv("ORBIS_IMAGE_UPLOAD_TRACE");
        return env && env[0] == '1';
    }();
    if (s_upload_trace) {
        auto& st = upload_stats[image.info.guest_address];
        st.address = image.info.guest_address;
        st.guest_size = image.info.guest_size;
        st.size = image.info.size;
        st.format = image.info.pixel_format;
        st.tiled = image.info.IsTiled();
        st.tile_mode = static_cast<u32>(image.info.tile_mode);
        st.upload_count++;
        if (is_cpu_dirty) st.cpu_dirty_count++;
        if (is_maybe_cpu_dirty) st.maybe_cpu_dirty_count++;
        if (is_gpu_dirty) st.gpu_dirty_count++;

        const auto now = std::chrono::steady_clock::now();
        if (upload_trace_time == std::chrono::steady_clock::time_point{}) {
            upload_trace_time = now;
        }
        if (now - upload_trace_time >= std::chrono::seconds(5)) {
            std::vector<ImageUploadStat> sorted;
            sorted.reserve(upload_stats.size());
            u64 total_bytes = 0;
            for (const auto& [addr, s] : upload_stats) {
                sorted.push_back(s);
                total_bytes += s.guest_size * s.upload_count;
            }
            std::sort(sorted.begin(), sorted.end(), [](const ImageUploadStat& a, const ImageUploadStat& b) {
                return (a.guest_size * a.upload_count) > (b.guest_size * b.upload_count);
            });

            std::printf("Image upload trace (5 s): %zu unique images, %.1f MiB total uploaded\n",
                        upload_stats.size(), (double)total_bytes / (1024.0 * 1024.0));
            const size_t top_n = std::min<size_t>(40, sorted.size());   // orbisport: 40 (small UI/font atlases)
            for (size_t i = 0; i < top_n; ++i) {
                const auto& s = sorted[i];
                const double img_mib = (double)s.guest_size / (1024.0 * 1024.0);
                const double total_img_mib = (double)(s.guest_size * s.upload_count) / (1024.0 * 1024.0);
                std::printf("  #%zu 0x%llx: %ux%ux%u %s (%.2f MiB, %s tile %u), %u uploads (%.1f MiB) [CpuDirty: %u, MaybeCpu: %u, GpuDirty: %u]\n",
                            i + 1, (unsigned long long)s.address,
                            s.size.width, s.size.height, s.size.depth,
                            vk::to_string(s.format).c_str(),
                            img_mib, s.tiled ? "tiled" : "linear", s.tile_mode,
                            s.upload_count, total_img_mib,
                            s.cpu_dirty_count, s.maybe_cpu_dirty_count, s.gpu_dirty_count);
            }
            std::fflush(stdout);
            upload_stats.clear();
            upload_trace_time = now;
        }
    }
}

vk::Sampler TextureCache::GetSampler(const AmdGpu::Sampler& sampler,
                                     AmdGpu::BorderColorBuffer border_color_base,
                                     const bool is_depth, float extra_lod_bias) {
    // spartanport: Options > Graphics > Texture Quality reads filtered, mipmapped textures some
    // mip levels smaller (the anisotropy override's filter: not point lookups, unmipmapped render
    // targets or depth compares). Part of the key below, so a change makes new samplers: live.
    // Not while the upgrade menu is open (the game's inPowerUpMenu script global): its red orb
    // medallion smears at the low steps. The flag is written by the game thread; read it fresh.
    const auto& settings = OrbisSettings::Get();
    const volatile int32_t* power_up_menu = settings.power_up_menu_global.load();
    const bool in_power_up_menu = power_up_menu && *power_up_menu != 0;
    if (!is_depth && !in_power_up_menu && sampler.xy_min_filter != AmdGpu::Filter::Point &&
        sampler.mip_filter != AmdGpu::MipFilter::None) {
        extra_lod_bias += OrbisSettings::TextureLodBias(settings.texture_quality.load());
    }
    // Compare and plain uses of one S# need separate samplers; so do extra LOD biases.
    const u64 hash = HashCombine(HashCombine(XXH3_64bits(&sampler, sizeof(sampler)), is_depth),
                                 u64(std::bit_cast<u32>(extra_lod_bias)));

    // orbisport (2026-11-11): a per-thread cache in front of the locked map. An entry is used
    // while no sampler has been freed since (sampler_erase_generation) and only within the GC tick
    // it touched the sampler in, so the LRU still sees every sampler used each tick (the locked
    // path below runs once per tick per sampler). inFamous: the lock, map lookup and LRU touch
    // were ~1.5% of the draw recording thread. ORBIS_SAMPLER_CACHE=0: off.
    static const bool use_cache = [] {
        const char* env = std::getenv("ORBIS_SAMPLER_CACHE");
        return !(env && env[0] == '0');
    }();
    struct CachedSampler {
        u64 hash = 0;
        u64 generation = ~0ull;
        u64 tick = ~0ull;
        vk::Sampler handle{};
    };
    static thread_local std::array<CachedSampler, 256> cache{};
    auto& cached = cache[(hash ^ (hash >> 32)) & (cache.size() - 1)];
    const u64 generation = sampler_erase_generation.load(std::memory_order_acquire);
    if (use_cache && cached.hash == hash && cached.generation == generation &&
        cached.tick == gc_tick) {
        return cached.handle;
    }

    std::scoped_lock lock{samplers_mutex};
    const auto [it, new_sampler] = samplers.try_emplace(hash, instance, sampler, border_color_base,
                                                        is_depth, extra_lod_bias);
    if (new_sampler) {
        samplers.at(hash).lru_id = sampler_lru_cache.Insert(hash, gc_tick);
    } else {
        sampler_lru_cache.Touch(it->second.lru_id, gc_tick);
    }

    const vk::Sampler handle = it->second.Handle();
    if (use_cache) {
        cached = {hash, sampler_erase_generation.load(std::memory_order_relaxed), gc_tick, handle};
    }
    return handle;
}

void TextureCache::RegisterImage(ImageId image_id) {
    OrbisStats::images_registered.fetch_add(1, std::memory_order_relaxed);
    Image& image = slot_images[image_id];
    ASSERT_MSG(False(image.flags & ImageFlagBits::Registered),
               "Trying to register an already registered image");
    image.flags |= ImageFlagBits::Registered;
    ++registry_generation;
    image.registered_bytes = Common::AlignUp(image.info.guest_size, 1024);
    total_used_memory += image.registered_bytes;
    image.lru_id = lru_cache.Insert(image_id, gc_tick);
    image.lru_touched_tick = gc_tick;
    s_texture_cache_bytes.fetch_add(image.GetHostImageSize(), std::memory_order_relaxed);
    {
        auto ev_it = recent_evictions.find(image.info.guest_address);
        if (ev_it != recent_evictions.end()) {
            churn_records[{ev_it->second.size.width, ev_it->second.size.height, ev_it->second.format}]++;
        }
    }

    AliasState* state{};
    u32 aliases{};
    bool inserted{};
    ForEachAlias(image, [&](ImageId candidate_id, Image& candidate) {
        if (!state) {
            auto result = alias_states.try_emplace(image.info.guest_address);
            state = std::addressof(result.first.value());
            inserted = result.second;
        }
        ++aliases;
        candidate.flags |= ImageFlagBits::Aliased;
        if (!IsLiveImage(state->backing, state->backing_uid) ||
            slot_images[state->backing].alias_generation < candidate.alias_generation) {
            state->backing = candidate_id, state->backing_uid = candidate.image_uid;
        }
    });
    if (state) {
        image.flags |= ImageFlagBits::Aliased;
        state->members = inserted ? aliases + 1 : state->members + 1;
    }

    ForEachPage(image.info.guest_address, image.info.guest_size,
                [this, image_id](u64 page) { page_table[page].push_back(image_id); });
    if (s_watch_addr) WatchLogImage("register", image);
    TimelineLog("register", image);

    // orbisport (2026-11-09) experiment, ORBIS_FILL_IMAGE=<hex address>[,<hex u16 pattern>]:
    // an image at that address whose guest memory is all zero is filled with the pattern
    // (default 3c00 = half 1.0) before its first upload. TLOU's light falloff LUT (0x1032dc0000)
    // is never written in our runs; 1.0 = "no falloff" shows whether it is all the lights lack.
    static const std::pair<u64, u16> fill = [] {
        const char* env = std::getenv("ORBIS_FILL_IMAGE");
        if (!env || !env[0]) return std::pair<u64, u16>{0, 0};
        char* end = nullptr;
        const u64 addr = std::strtoull(env, &end, 16);
        if (!addr) return std::pair<u64, u16>{0, 0}; // ORBIS_FILL_IMAGE=0: off
        u16 pattern = 0x3c00;
        if (end && *end == ',') pattern = static_cast<u16>(std::strtoul(end + 1, nullptr, 16));
        std::printf("Image fill: %#llx with %04x when found empty (ORBIS_FILL_IMAGE)\n",
                    static_cast<unsigned long long>(addr), pattern);
        return std::pair<u64, u16>{addr, pattern};
    }();
    if (fill.first && image.info.guest_address == fill.first) {
        std::vector<u8> cur(image.info.guest_size);
        auto* memory = Core::Memory::Instance();
        if (memory->TryReadBacking(reinterpret_cast<void*>(fill.first), cur.data(), cur.size()) &&
            std::all_of(cur.begin(), cur.end(), [](u8 b) { return b == 0; })) {
            std::vector<u16> data(image.info.guest_size / 2, fill.second);
            if (memory->TryWriteBacking(reinterpret_cast<void*>(fill.first), data.data(),
                                        image.info.guest_size)) {
                image.flags |= ImageFlagBits::CpuDirty;
                buffer_cache.InvalidateMemory(fill.first, image.info.guest_size);
                std::printf("Image fill: filled %#llx (%#llx bytes) with %04x\n",
                            static_cast<unsigned long long>(fill.first),
                            static_cast<unsigned long long>(image.info.guest_size), fill.second);
            }
        }
    }
}

void TextureCache::UnregisterImage(ImageId image_id) {
    Image& image = slot_images[image_id];
    ASSERT_MSG(True(image.flags & ImageFlagBits::Registered),
               "Trying to unregister an already unregistered image");
    if (s_watch_addr) WatchLogImage("unregister (freed/evicted)", image);
    TimelineLog("free", image, True(image.flags & ImageFlagBits::GpuModified) ? "was GpuModified" : "not GpuModified");
    image.flags &= ~ImageFlagBits::Registered;
    ++registry_generation;
    lru_cache.Free(image.lru_id);
    total_used_memory -= image.registered_bytes;
    image.registered_bytes = 0;
    s_texture_cache_bytes.fetch_sub(image.GetHostImageSize(), std::memory_order_relaxed);
    ForEachPage(image.info.guest_address, image.info.guest_size, [this, image_id](u64 page) {
        const auto page_it = page_table.find(page);
        if (page_it == nullptr) {
            UNREACHABLE_MSG("Unregistering unregistered page=0x{:x}", page << PageShift);
            return;
        }
        auto& image_ids = *page_it;
        const auto vector_it = std::ranges::find(image_ids, image_id);
        if (vector_it == image_ids.end()) {
            ASSERT_MSG(false, "Unregistering unregistered image in page=0x{:x}", page << PageShift);
            return;
        }
        image_ids.erase(vector_it);
    });
}

void TextureCache::TrackImage(ImageId image_id) {
    auto& image = slot_images[image_id];
    if (!(image.flags & ImageFlagBits::Registered)) {
        return;
    }
    const auto image_begin = image.info.guest_address;
    const auto image_end = image.info.guest_address + image.info.guest_size;
    if (image_begin == image.track_addr && image_end == image.track_addr_end) {
        return;
    }

    if (!image.IsTracked()) {
        // Re-track the whole image
        image.track_addr = image_begin;
        image.track_addr_end = image_end;
        tracker.UpdatePageWatchers<1>(image_begin, image.info.guest_size);
    } else {
        if (image_begin < image.track_addr) {
            TrackImageHead(image_id);
        }
        if (image.track_addr_end < image_end) {
            TrackImageTail(image_id);
        }
    }
}

void TextureCache::TrackImageHead(ImageId image_id) {
    auto& image = slot_images[image_id];
    if (!(image.flags & ImageFlagBits::Registered)) {
        return;
    }
    const auto image_begin = image.info.guest_address;
    if (image_begin == image.track_addr) {
        return;
    }
    ASSERT(image.track_addr != 0 && image_begin < image.track_addr);
    const auto size = image.track_addr - image_begin;
    image.track_addr = image_begin;
    tracker.UpdatePageWatchers<1>(image_begin, size);
}

void TextureCache::TrackImageTail(ImageId image_id) {
    auto& image = slot_images[image_id];
    if (!(image.flags & ImageFlagBits::Registered)) {
        return;
    }
    const auto image_end = image.info.guest_address + image.info.guest_size;
    if (image_end == image.track_addr_end) {
        return;
    }
    ASSERT(image.track_addr_end != 0 && image.track_addr_end < image_end);
    const auto addr = image.track_addr_end;
    const auto size = image_end - image.track_addr_end;
    image.track_addr_end = image_end;
    tracker.UpdatePageWatchers<1>(addr, size);
}

void TextureCache::UntrackImage(ImageId image_id) {
    auto& image = slot_images[image_id];
    if (!image.IsTracked()) {
        return;
    }
    const auto addr = image.track_addr;
    const auto size = image.track_addr_end - image.track_addr;
    image.track_addr = 0;
    image.track_addr_end = 0;
    if (size != 0) {
        tracker.UpdatePageWatchers<false>(addr, size);
    }
}

void TextureCache::UntrackImageHead(ImageId image_id) {
    auto& image = slot_images[image_id];
    const auto image_begin = image.info.guest_address;
    if (!image.IsTracked() || image_begin < image.track_addr) {
        return;
    }
    const auto addr = tracker.GetNextPageAddr(image_begin);
    const auto size = addr - image_begin;
    image.track_addr = addr;
    if (image.track_addr == image.track_addr_end) {
        // This image spans only 2 pages and both are modified,
        // but the image itself was not directly affected.
        // Cehck its hash later.
        MarkAsMaybeDirty(image_id, image);
    }
    tracker.UpdatePageWatchers<false>(image_begin, size);
}

void TextureCache::UntrackImageTail(ImageId image_id) {
    auto& image = slot_images[image_id];
    const auto image_end = image.info.guest_address + image.info.guest_size;
    if (!image.IsTracked() || image.track_addr_end < image_end) {
        return;
    }
    ASSERT(image.track_addr_end != 0);
    const auto addr = tracker.GetPageAddr(image_end);
    const auto size = image_end - addr;
    image.track_addr_end = addr;
    if (image.track_addr == image.track_addr_end) {
        // This image spans only 2 pages and both are modified,
        // but the image itself was not directly affected.
        // Cehck its hash later.
        MarkAsMaybeDirty(image_id, image);
    }
    tracker.UpdatePageWatchers<false>(addr, size);
}

void TextureCache::GarbageCollectImages() {
    static const bool no_eviction = [] {
        const char* env = std::getenv("ORBIS_NO_TEXTURE_EVICTION");
        bool val = env && env[0] == '1';
        if (val) {
            std::printf("Texture cache: texture eviction disabled (ORBIS_NO_TEXTURE_EVICTION=1)\n");
            std::fflush(stdout);
        }
        return val;
    }();
    if (no_eviction) {
        return;
    }
    OrbisStats::Timer gc_timer{OrbisStats::t_gc};
    if (instance.CanReportMemoryUsage()) {
        total_used_memory = instance.GetDeviceMemoryUsage();
        // spartanport: on integrated GPUs (Steam Deck) the usage covers system-memory heaps holding
        // much more than images (buffers backing guest memory), and the startup budget left
        // ~1 GB after its 8 GB system reserve: usage stayed above the critical mark, so the
        // collector evicted images used two or three frames ago on every submission and wrote
        // GPU-written ones back. Compare with the driver's current budget instead.
        // ORBIS_GC_BUDGET_MB=N: this rule with a fixed budget on any GPU (tests on a desktop).
        static const u64 forced_budget = [] {
            const char* env = std::getenv("ORBIS_GC_BUDGET_MB");
            return env ? std::strtoull(env, nullptr, 10) << 20 : 0;
        }();
        if (instance.IsIntegrated() || forced_budget) {
            const u64 budget = forced_budget ? forced_budget : instance.GetDeviceMemoryBudgetNow();
            if (budget != 0) {
                trigger_gc_memory = budget / 10 * 7;
                pressure_gc_memory = budget / 100 * 85;
                critical_gc_memory = budget / 100 * 95;
            }
        }
    }
    u64 heap_usage = 0;
    u64 heap_budget = 0;
    if (instance.CanReportMemoryUsage()) {
        heap_usage = instance.GetDeviceMemoryUsage();
        heap_budget = instance.GetDeviceMemoryBudgetNow();
    }
    const bool heap_trigger = heap_budget && heap_usage >= heap_budget / 10 * 7;
    const bool heap_pressure = heap_budget && heap_usage >= heap_budget / 100 * 85;
    const bool heap_critical = heap_budget && heap_usage >= heap_budget / 100 * 94;
    if (total_used_memory < trigger_gc_memory && !heap_trigger) {
        return;
    }
    std::scoped_lock lock{mutex};
    static std::atomic<u64> gc_gpu_tiled_dropped{0}, gc_gpu_tiled_logged{0};
    bool pressured = false;
    bool aggresive = false;
    u64 ticks_to_destroy = 0;
    size_t num_deletions = 0;

    const auto configure = [&](bool allow_aggressive) {
        pressured = total_used_memory >= pressure_gc_memory || heap_pressure;
        aggresive = allow_aggressive && (total_used_memory >= critical_gc_memory || heap_critical);
        ticks_to_destroy = aggresive ? 2 : pressured ? 8 : 24;
        ticks_to_destroy = std::min(ticks_to_destroy, gc_tick);
        num_deletions = aggresive ? 512 : pressured ? 128 : 32;
    };
    const auto clean_up = [&](ImageId image_id) {
        if (num_deletions == 0) {
            return true;
        }
        auto& image = slot_images[image_id];
        ResolveReadbacks(image.info.guest_address, image.info.guest_size, true,
                         ReadbackSource::CacheCleanup);
        const bool download = image.SafeToDownload();
        const bool tiled = image.info.IsTiled();
        bool do_download = download;
        if (tiled && download) {
            // Workaround: we can't handle non-linear image downloads.
            // Under aggressive pressure, drop stale GPU render targets (>30 frames old)
            // WITHOUT downloading, to avoid fatal out-of-device-memory crash.
            // ORBIS_GC_KEEP_GPU_TILED=1 keeps stale tiled targets (risk: out of device memory).
            // Drops are counted either way ("GPU-drawn tiled dropped").
            static const bool keep_gpu_tiled = [] {
                const char* e = std::getenv("ORBIS_GC_KEEP_GPU_TILED");
                return e && e[0] == '1';
            }();
            if (aggresive && gc_tick > image.lru_touched_tick + 30 && !keep_gpu_tiled) {
                do_download = false;
                gc_gpu_tiled_dropped.fetch_add(1, std::memory_order_relaxed);
                if (gc_gpu_tiled_logged.fetch_add(1, std::memory_order_relaxed) < 64) {
                    std::printf("Texture cache: GPU-drawn tiled image dropped without write-back: "
                                "0x%llx %ux%u %s, %llu frames unused\n",
                                (unsigned long long)image.info.guest_address,
                                image.info.size.width, image.info.size.height,
                                vk::to_string(image.info.pixel_format).c_str(),
                                (unsigned long long)(gc_tick - image.lru_touched_tick));
                }
            } else {
                return false;
            }
        }
        if (do_download && !pressured) {
            return false;
        }
        if (do_download) {
            // spartanport: synchronously, while the image still protects its pages. A deferred
            // write-back landed after FreeImage had unprotected them, over whatever the game
            // had meanwhile stored there (e.g. its heap after unloading an area).
            DownloadImageMemory(image_id, true);
            ++gc_downloads;
        }
        --num_deletions;
        ++gc_evictions;
        recent_evictions[image.info.guest_address] = {
            .guest_size = image.info.guest_size,
            .format = image.info.pixel_format,
            .size = image.info.size,
        };
        FreeImage(image_id);
        if (total_used_memory < critical_gc_memory) {
            if (aggresive) {
                num_deletions >>= 2;
                aggresive = false;
                return false;
            }
            if (pressured && total_used_memory < pressure_gc_memory) {
                num_deletions >>= 1;
                pressured = false;
            }
        }
        return false;
    };

    static struct GcReasons {
        u64 in_frame{0};
        u64 recent{0};
        u64 eligible{0};
        u64 tiled_gpu{0};
        u64 not_pressured{0};
        u64 limit{0};
    } gc_reasons;

    if (pressured) {
        lru_cache.ForEach([&](ImageId, u64 tick) {
            if (tick == gc_tick) {
                ++gc_reasons.in_frame;
            } else if (tick > gc_tick - ticks_to_destroy) {
                ++gc_reasons.recent;
            } else {
                ++gc_reasons.eligible;
            }
        });
    }

    // orbisport review 2026-10-31: counts only, then exactly what clean_up decides. The first
    // version returned early for tiled / not-pressured images, which skipped clean_up's
    // num_deletions decrement and its ResolveReadbacks call: a behaviour change, not a diagnostic.
    const auto clean_up_diag = [&](ImageId image_id) {
        if (num_deletions == 0) {
            ++gc_reasons.limit;
        } else {
            auto& image = slot_images[image_id];
            const bool download = image.SafeToDownload();
            const bool tiled = image.info.IsTiled();
            if (tiled && download) {
                ++gc_reasons.tiled_gpu;
            } else if (download && !pressured) {
                ++gc_reasons.not_pressured;
            }
        }
        return clean_up(image_id);
    };

    // Try to remove anything old enough and not high priority.
    configure(false);
    lru_cache.ForEachItemBelow(gc_tick - ticks_to_destroy, clean_up_diag);

    if (total_used_memory >= critical_gc_memory || heap_critical) {
        // If we are still over the critical limit, run an aggressive GC
        configure(true);
        lru_cache.ForEachItemBelow(gc_tick - ticks_to_destroy, clean_up_diag);
    }
    // spartanport: evictions under memory pressure, at most every 5 s (ORBIS_FRAME_STATS or not).
    if (pressured || gc_downloads != 0) {
        const auto now = std::chrono::steady_clock::now();
        if (now - gc_report_time >= std::chrono::seconds(5)) {
            u64 heap_usage_mb = 0;
            u64 heap_budget_mb = 0;
            if (instance.CanReportMemoryUsage()) {
                heap_usage_mb = instance.GetDeviceMemoryUsage() >> 20;
                heap_budget_mb = instance.GetDeviceMemoryBudgetNow() >> 20;
            }

            std::vector<std::pair<std::tuple<u32, u32, vk::Format>, u32>> sorted_churn(
                churn_records.begin(), churn_records.end());
            std::sort(sorted_churn.begin(), sorted_churn.end(),
                      [](const auto& a, const auto& b) { return a.second > b.second; });

            std::string churn_str;
            size_t churn_top = std::min<size_t>(5, sorted_churn.size());
            for (size_t i = 0; i < churn_top; ++i) {
                const auto& [key, count] = sorted_churn[i];
                const auto& [w, h, fmt] = key;
                if (!churn_str.empty()) churn_str += ", ";
                churn_str += std::to_string(w) + "x" + std::to_string(h) + " " +
                             vk::to_string(fmt) + " x" + std::to_string(count);
            }

            std::printf("Texture cache: memory pressure, %llu of %llu MiB (critical %llu), device-local heap %llu / %llu MiB: "
                        "%llu images evicted, %llu written back since the last report "
                        "(reasons: in-frame %llu, recent %llu, eligible %llu, tiled-GPU %llu, not-pressured %llu, limit %llu)",
                        (unsigned long long)(total_used_memory >> 20),
                        (unsigned long long)(pressure_gc_memory >> 20),
                        (unsigned long long)(critical_gc_memory >> 20),
                        (unsigned long long)heap_usage_mb, (unsigned long long)heap_budget_mb,
                        (unsigned long long)gc_evictions, (unsigned long long)gc_downloads,
                        (unsigned long long)gc_reasons.in_frame, (unsigned long long)gc_reasons.recent,
                        (unsigned long long)gc_reasons.eligible, (unsigned long long)gc_reasons.tiled_gpu,
                        (unsigned long long)gc_reasons.not_pressured, (unsigned long long)gc_reasons.limit);
            if (!churn_str.empty()) {
                std::printf(" [churn top %zu: %s]", churn_top, churn_str.c_str());
            }
            std::printf(" [GPU-drawn tiled dropped without write-back: %llu]",
                        (unsigned long long)gc_gpu_tiled_dropped.exchange(0));
            std::printf("\n");
            // orbisport (2026-12-01, measurement): what the cache holds by eviction class, so the
            // pinned part (GPU-written tiled images: no tiled write-back, never evicted unless
            // stale under critical pressure) is visible by role and by age. Spider-Man and GoT
            // sat at ~3 GiB against a 1.7 GiB budget on 4 GiB GPUs; Spider-Man lost the device.
            {
                struct Bucket {
                    u64 n{0}, bytes{0};
                    void add(u64 b) {
                        ++n;
                        bytes += b;
                    }
                };
                Bucket pinned, gpu_linear, cpu, pin_rt, pin_depth, pin_storage, pin_other,
                    age_0_8, age_8_30, age_30_300, age_300;
                lru_cache.ForEach([&](ImageId id, u64) {
                    const auto& img = slot_images[id];
                    const u64 b = img.GetHostImageSize() ? img.GetHostImageSize() : img.info.guest_size;
                    const bool gpu = img.SafeToDownload();
                    if (!gpu) {
                        cpu.add(b);
                        return;
                    }
                    if (!img.info.IsTiled()) {
                        gpu_linear.add(b);
                        return;
                    }
                    pinned.add(b);
                    (img.usage.render_target ? pin_rt
                     : img.usage.depth_target ? pin_depth
                     : img.usage.storage      ? pin_storage
                                              : pin_other)
                        .add(b);
                    const u64 age = img.lru_touched_tick == ~0ULL || img.lru_touched_tick > gc_tick
                                        ? 0
                                        : gc_tick - img.lru_touched_tick;
                    (age < 8 ? age_0_8 : age < 30 ? age_8_30 : age < 300 ? age_30_300 : age_300)
                        .add(b);
                });
                const auto mb = [](const Bucket& k) { return (unsigned long long)(k.bytes >> 20); };
                std::printf("Texture cache contents: pinned (GPU-written, tiled) %llu images %llu MiB "
                            "[render targets %llu/%llu MiB, depth %llu/%llu MiB, storage %llu/%llu MiB, "
                            "copies/other %llu/%llu MiB; last used <8 submissions ago %llu/%llu MiB, "
                            "8-30 %llu/%llu MiB, 30-300 %llu/%llu MiB, older %llu/%llu MiB]; GPU-written "
                            "linear %llu images %llu MiB; CPU-uploaded %llu images %llu MiB\n",
                            (unsigned long long)pinned.n, mb(pinned), (unsigned long long)pin_rt.n,
                            mb(pin_rt), (unsigned long long)pin_depth.n, mb(pin_depth),
                            (unsigned long long)pin_storage.n, mb(pin_storage),
                            (unsigned long long)pin_other.n, mb(pin_other),
                            (unsigned long long)age_0_8.n, mb(age_0_8), (unsigned long long)age_8_30.n,
                            mb(age_8_30), (unsigned long long)age_30_300.n, mb(age_30_300),
                            (unsigned long long)age_300.n, mb(age_300), (unsigned long long)gpu_linear.n,
                            mb(gpu_linear), (unsigned long long)cpu.n, mb(cpu));
            }
            // orbisport (2026-11-14, debug): ORBIS_TEX_BREAKDOWN=1: what the cache holds, by format
            // (count, MiB of guest size) and its 10 largest images (GoT gameplay sat at ~3.1 GiB
            // against a 1.7 GiB budget on a 4 GiB GPU).
            static const bool breakdown = [] {
                const char* e = std::getenv("ORBIS_TEX_BREAKDOWN");
                return e && e[0] == '1';
            }();
            if (breakdown) {
                std::map<vk::Format, std::pair<u64, u64>> by_format;   // count, bytes
                std::vector<std::pair<u64, ImageId>> largest;
                lru_cache.ForEach([&](ImageId id, u64) {
                    const auto& img = slot_images[id];
                    auto& f = by_format[img.info.pixel_format];
                    ++f.first;
                    f.second += img.info.guest_size;
                    largest.emplace_back(img.info.guest_size, id);
                });
                std::vector<std::pair<vk::Format, std::pair<u64, u64>>> fmts(by_format.begin(), by_format.end());
                std::sort(fmts.begin(), fmts.end(),
                          [](const auto& a, const auto& b) { return a.second.second > b.second.second; });
                u64 guest_total = 0;
                for (const auto& [fmt, cb] : fmts) {
                    guest_total += cb.second;
                }
                std::printf("Texture cache breakdown (%zu images in the LRU, guest size %llu MiB, cache counts %llu MiB, host images %llu MiB):",
                            largest.size(), (unsigned long long)(guest_total >> 20),
                            (unsigned long long)(total_used_memory >> 20),
                            (unsigned long long)(s_texture_cache_bytes.load(std::memory_order_relaxed) >> 20));
                for (size_t i = 0; i < std::min<size_t>(12, fmts.size()); ++i) {
                    std::printf(" %s %llu x %llu MiB;", vk::to_string(fmts[i].first).c_str(),
                                (unsigned long long)fmts[i].second.first,
                                (unsigned long long)(fmts[i].second.second >> 20));
                }
                std::printf("\n");
                std::partial_sort(largest.begin(), largest.begin() + std::min<size_t>(10, largest.size()),
                                  largest.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                for (size_t i = 0; i < std::min<size_t>(10, largest.size()); ++i) {
                    const auto& img = slot_images[largest[i].second];
                    std::printf("  largest: %ux%ux%u %s mips %u layers %u, %llu KiB at %#llx%s\n",
                                img.info.size.width, img.info.size.height, img.info.size.depth,
                                vk::to_string(img.info.pixel_format).c_str(), img.info.resources.levels,
                                img.info.resources.layers,
                                (unsigned long long)(largest[i].first >> 10),
                                (unsigned long long)img.info.guest_address,
                                img.info.IsTiled() ? " tiled" : "");
                }
            }
            std::fflush(stdout);

            gc_report_time = now;
            gc_evictions = gc_downloads = 0;
            gc_reasons = {};
            recent_evictions.clear();
            churn_records.clear();
        }
    }
}

void TextureCache::GarbageCollectSamplers() {
    total_used_samplers = samplers.size();
    if (total_used_samplers < trigger_gc_samplers) {
        return;
    }
    std::scoped_lock lock{samplers_mutex};
    bool pressured = false;
    bool aggresive = false;
    u64 ticks_to_destroy = 0;
    size_t num_deletions = 0;

    const auto configure = [&](bool allow_aggressive) {
        pressured = total_used_samplers >= pressure_gc_samplers;
        aggresive = allow_aggressive && total_used_samplers >= critical_gc_samplers;
        ticks_to_destroy = aggresive ? 2 : pressured ? 8 : 24;
        ticks_to_destroy = std::min(ticks_to_destroy, gc_tick);
        num_deletions = aggresive ? 128 : pressured ? 64 : 16;
    };
    const auto clean_up = [&](u64 hash) {
        if (num_deletions == 0) {
            return true;
        }
        --num_deletions;
        const size_t lru_id = samplers.at(hash).lru_id;
        sampler_erase_generation.fetch_add(1, std::memory_order_release);
        samplers.erase(hash);
        sampler_lru_cache.Free(lru_id);
        return false;
    };

    // Try to remove anything old enough and not high priority.
    configure(false);
    sampler_lru_cache.ForEachItemBelow(gc_tick - ticks_to_destroy, clean_up);

    if (total_used_samplers >= critical_gc_samplers) {
        // If we are still over the critical limit, run an aggressive GC
        configure(true);
        sampler_lru_cache.ForEachItemBelow(gc_tick - ticks_to_destroy, clean_up);
    }
}

void TextureCache::RunGarbageCollector() {
    SCOPE_EXIT {
        ++gc_tick;
    };
    {
        std::scoped_lock lock{mutex};
        ApplyBackingWrites();
    }

    GarbageCollectImages();
    GarbageCollectSamplers();
}

void TextureCache::TouchImage(const Image& image) {
    if (image.lru_touched_tick == gc_tick) {
        return;
    }
    image.lru_touched_tick = gc_tick;
    lru_cache.Touch(image.lru_id, gc_tick);
}

void TextureCache::DeleteImage(ImageId image_id) {
    Image& image = slot_images[image_id];
    // spartanport: only this image's bytes. FreeImage resolved its own copies; with ExactReadbackWaits,
    // copies of neighbors that only share a page are still pending and must reach RAM.
    CancelReadbacks(image.info.guest_address, image.info.guest_size, true);
    ASSERT_MSG(!image.IsTracked(), "Image was not untracked");
    ASSERT_MSG(False(image.flags & ImageFlagBits::Registered), "Image was not unregistered");

    const auto alias_it = True(image.flags & ImageFlagBits::Aliased)
                              ? alias_states.find(image.info.guest_address)
                              : alias_states.end();
    if (alias_it != alias_states.end()) {
        AliasState& state = alias_it.value();
        // ponytail: no copy here (DeleteImage also runs on guest threads through UnmapMemory,
        // which must not record commands); the aliases then re-read guest memory.
        if ((state.writer == image_id && state.writer_uid == image.image_uid) ||
            (state.backing == image_id && state.backing_uid == image.image_uid)) {
            state.ResetAuthority();
        }
        if (state.members <= 2) {
            ForEachAlias(image, [](ImageId, Image& candidate) {
                candidate.flags &= ~ImageFlagBits::Aliased;
            });
            alias_states.erase(alias_it);
        } else {
            --state.members;
        }
    }

    // Remove any registered meta areas.
    const auto& meta_info = image.info.meta_info;
    if (meta_info.cmask_addr) {
        surface_metas.erase(meta_info.cmask_addr);
    }
    if (meta_info.fmask_addr) {
        surface_metas.erase(meta_info.fmask_addr);
    }
    if (meta_info.htile_addr) {
        surface_metas.erase(meta_info.htile_addr);
    }

    {
        std::unique_lock lk{download_images_mutex};
        if (download_images.contains(image_id)) {
            download_images.erase(image_id);
        }
    }

    // Reclaim image and any image views it references.
    scheduler.DeferOperation([this, image_id] {
        Image& image = slot_images[image_id];
        for (auto& backing : image.backing_images) {
            for (const ImageViewId image_view_id : backing.image_view_ids) {
                slot_image_views.erase(image_view_id);
            }
        }
        slot_images.erase(image_id);
    });
}

} // namespace VideoCore
