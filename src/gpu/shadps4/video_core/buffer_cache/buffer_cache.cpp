#include <xmmintrin.h>
#include <x86intrin.h>
#include <tuple>
// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <chrono>
#include <array>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstdio>
#include <bit>
#include <mutex>
#include <string>
#include <vector>
#include <magic_enum/magic_enum.hpp>
#include "orbis_copy.h"
#include "orbis_toggles.h"
#include "orbis_write_log.h"
#include "common/alignment.h"
#include "core/memory.h"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/buffer_cache/buffer.h"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#undef MemoryBarrier   // a macro in windows.h; this file uses vk::MemoryBarrier
#endif
#include "video_core/buffer_cache/buffer_cache.h"
#include "common/optimised_pm.h"
#include <xxhash.h>
#include "video_core/buffer_cache/gpu_write_ticks.h"
#include "video_core/buffer_cache/memory_tracker.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_runtime.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_draw_pipe.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/texture_cache/texture_cache.h"
#include "video_core/amdgpu/label_readback.h"

#include <vk_mem_alloc.h>

namespace Vulkan {
void ReportFatalDeviceLost(const Instance& instance); // vk_scheduler.cpp
}

namespace VideoCore {

namespace ObtainProf {
thread_local u64 cyc[NumSegments]{};
thread_local u64 n_stream = 0, n_arena = 0;
thread_local u64 sync_cyc[2][4]{}, sync_n[2][4]{}, sync_up[2][4]{};
thread_local u64 sync_up_cyc[2][4]{}, sync_img_cyc[2][4]{}, sync_img_n[2][4]{}, sync_bytes[2][4]{};
thread_local u64 my_uploads = 0, img_cyc_last = 0;
// Uploading calls from ObtainBuffer, split by step: range scan + filters, UploadCopies (resolve
// readbacks, staging, guest copies), CopyBuffer (recording, incl. ending the render pass); copies
// and bytes per call; calls that found a render pass open (CopyBuffer ends it).
thread_local u64 up_scan[2][4]{}, up_prep[2][4]{}, up_cmd[2][4]{}, up_copies[2][4]{},
    up_bytes[2][4]{}, up_pass_ended[2][4]{};
thread_local u64 up_filt[2][4]{}, up_ranges[2][4]{}, up_snap[2][4]{}; // inside the scan: filters
thread_local u64 up_lockwait[2][4]{}, up_lockwaits[2][4]{}; // inside the scan: region lock waits
thread_local u32 cur_w = 0, cur_b = 0xff; // bucket of the ObtainBuffer call in progress
static bool On() {
    static const bool on = [] {
        const char* e = std::getenv("ORBIS_DRAWREC_PROFILE");
        return e && e[0] == '1';
    }();
    return on;
}
// Mark(next) books the time since the last mark to the current segment and switches to `next`.
struct Timer {
    u64 t = On() ? __rdtsc() : 0;
    u32 seg = Front;
    u64 Mark(u32 next) { // returns the cycles booked to the segment that ended
        u64 booked = 0;
        if (t) {
            const u64 now = __rdtsc();
            booked = now - t;
            cyc[seg] += booked;
            t = now;
        }
        seg = next;
        return booked;
    }
    ~Timer() {
        if (t) {
            cyc[seg] += __rdtsc() - t;
        }
    }
};
} // namespace ObtainProf

/// orbisport (2026-11-06): write faults whose readback was narrowed to the faulting page(s)
/// (ORBIS_WRITE_FAULT_PAGE_WINDOW), printed with "Readback waits that needed a flush".
static std::atomic<u64> write_fault_page_windows{0};

/// orbisport (2026-11-06, from bloodborne_pc's BB_GPU_WRITE_TWINS): a guest store INTO bytes the
/// GPU writes every frame (true sharing) is handled like false sharing: the page goes to the CPU
/// with no download and no GPU wait; the guest's current bytes of the GPU ranges are kept as
/// snapshots ("twins"). Uploads keep the GPU's bytes where the guest still matches its snapshot
/// and upload the bytes the guest changed (FilterUploadBySnapshots). The guest's read-modify-write
/// sees its older copy of the GPU's bytes instead of waiting for them (relaxed readbacks only).
/// TLOU: eboot+0x9973bf `and byte [rbx+0x1f], 0x7f` and most of the ~440 write-fault readbacks
/// per 5 s. ORBIS_TRUE_SHARING_TWINS=1 on; ORBIS_TRUE_SHARING_TWINS_MAX bytes per page (4096).
static bool TrueSharingTwinsEnabled() {
    static const bool on = [] {
        const char* env = std::getenv("ORBIS_TRUE_SHARING_TWINS");
        const bool enabled = env && env[0] == '1';
        std::printf("GPU: true-sharing twins %s (ORBIS_TRUE_SHARING_TWINS)\n", enabled ? "on" : "off");
        return enabled;
    }();
    return on;
}
static u64 TrueSharingTwinsMaxBytes() {
    static const u64 max_bytes = [] {
        const char* env = std::getenv("ORBIS_TRUE_SHARING_TWINS_MAX");
        return env ? std::strtoull(env, nullptr, 10) : 4096ull;
    }();
    return max_bytes;
}
static std::atomic<u64> true_sharing_twins{0};


static constexpr size_t GDS_BUFFER_SIZE = 64_KB;
static constexpr size_t STREAM_BUFFER_SIZE = 128_MB;
/// orbisport: read-only bindings this large back only the blocks that hold data (lazy residency).
static constexpr u64 LAZY_RESIDENCY_MIN = 64_MB;
/// Who asks for residency on this thread (SetArenaGrowthSource): a shader hash, 'DMA' (the direct
/// memory sync's pointer windows), 'FAULT', 0 = other.
static thread_local u64 t_arena_source = 0;
static constexpr u64 ARENA_SOURCE_DMA = 0x444D41;
/// Indirect draw / dispatch arguments and counts ('IND'): read by the GPU's command processor, often
/// written by an earlier GPU pass through a pointer (not tracked as GPU-modified).
static constexpr u64 ARENA_SOURCE_INDIRECT = 0x494E44;

static constexpr auto ARENA_USAGE =
    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst |
    vk::BufferUsageFlagBits::eUniformBuffer | vk::BufferUsageFlagBits::eStorageBuffer |
    vk::BufferUsageFlagBits::eIndexBuffer | vk::BufferUsageFlagBits::eVertexBuffer |
    vk::BufferUsageFlagBits::eIndirectBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress;

std::optional<u32> FindMemoryType(const vk::PhysicalDeviceMemoryProperties& properties,
                                  vk::MemoryPropertyFlags wanted, u32 memory_type_bits) {
    for (u32 i = 0; i < properties.memoryTypeCount; ++i) {
        if (((memory_type_bits >> i) & 1) == 0) {
            continue;
        }
        const auto flags = properties.memoryTypes[i].propertyFlags;
        if ((flags & wanted) == wanted) {
            return i;
        }
    }
    return std::nullopt;
}

BufferCache::BufferCache(const Vulkan::Instance& instance_, Vulkan::Scheduler& scheduler_,
                         Vulkan::Runtime& runtime_, AmdGpu::Liverpool* liverpool_,
                         TextureCache& texture_cache_, PageManager& tracker)
    : instance{instance_}, scheduler{scheduler_}, runtime{runtime_},
      staging_pool{runtime_.GetStagingPool()}, liverpool{liverpool_},
      memory{Core::Memory::Instance()}, texture_cache{texture_cache_},
      memory_tracker{std::make_unique<MemoryTracker>(tracker)},
      stream_buffer{instance, scheduler, MemoryType::Stream, STREAM_BUFFER_SIZE},
      gds_buffer{instance, 0, GDS_BUFFER_SIZE, MemoryType::Stream, "GDS Buffer"},
      memory_semaphore{instance} {
    const auto readback_mode = EmulatorSettings.GetReadbacksMode();
    std::printf("GPU: readbacks mode %u (0 off, 1 relaxed, 2 precise)\n", (unsigned)readback_mode);
    while (arena_page_bits > MIN_ARENA_PAGE_BITS &&
           (u64{2} << arena_page_bits) > instance.GetMaxBufferSize()) {
        --arena_page_bits;
    }
    arena_page_size = u64{1} << arena_page_bits;
    num_arena_pages = u64{1} << (ADDRESS_SPACE_BITS - arena_page_bits);
    if (arena_page_bits != MAX_ARENA_PAGE_BITS) {
        LOG_INFO(Render_Vulkan, "Buffer arenas of {} MiB (driver buffer limit {} MiB)",
                 arena_page_size >> 20, instance.GetMaxBufferSize() >> 20);
    }
    // orbisport (diagnostic): whether parts of a sparse arena can stay unbacked safely. With
    // residencyNonResidentStrict, reads of unbacked pages return zero; without it they are
    // undefined, so every page a binding covers must be backed (inFamous out of VRAM, 2026-10-26).
    {
        const auto sparse = instance.GetPhysicalDevice().getProperties().sparseProperties;
        sparse_reads_zero = sparse.residencyNonResidentStrict;
        std::printf("GPU: sparse buffers: unbacked reads %s (residencyNonResidentStrict %u), "
                    "standard block shape %u, aligned mip size %u\n",
                    sparse.residencyNonResidentStrict ? "return zero" : "are undefined",
                    (unsigned)sparse.residencyNonResidentStrict,
                    (unsigned)sparse.residencyStandard2DBlockShape,
                    (unsigned)sparse.residencyAlignedMipSize);
    }
    const vk::BufferCreateInfo probe_ci = {
        .flags =
            vk::BufferCreateFlagBits::eSparseBinding | vk::BufferCreateFlagBits::eSparseResidency,
        .size = arena_page_size,
        .usage = ARENA_USAGE,
        .sharingMode = vk::SharingMode::eExclusive,
    };
    const vk::DeviceBufferMemoryRequirements req_info = {
        .pCreateInfo = &probe_ci,
    };
    const auto device = instance.GetDevice();
    const auto reqs = device.getBufferMemoryRequirements(req_info).memoryRequirements;
    block_size = Common::AlignUp(std::max<u64>(reqs.alignment, MIN_BLOCK_SIZE), reqs.alignment);
    ASSERT_MSG(std::popcount(block_size) == 1, "Sparse block size {} is not a power of 2",
               block_size);
    block_shift = std::bit_width(block_size) - 1;
    blocks_per_arena_page = arena_page_size / block_size;
    blocks_per_arena_page_shift = arena_page_bits - block_shift;
    arena_memory_type_index =
        FindMemoryType(instance.GetMemoryProperties(), vk::MemoryPropertyFlagBits::eDeviceLocal,
                       reqs.memoryTypeBits)
            .value();
    if (GmmEnabled()) {
        gmm_blocks_per_chunk_shift = GMM_CHUNK_BITS > block_shift ? GMM_CHUNK_BITS - block_shift : 0;
        const u64 chunks = u64{1} << (ADDRESS_SPACE_BITS - (block_shift + gmm_blocks_per_chunk_shift));
        gmm_last_use.assign(chunks, 0);
        gmm_last_frame.assign(chunks, 0);
        gmm_pinned.assign(chunks, 0);
        // The system-memory tier: a type the sparse arenas accept that is host visible and not
        // device local (NVIDIA's small device-local host-visible window would defeat the point).
        const auto& props = instance.GetMemoryProperties();
        // orbisport (2026-12-01): ORBIS_GMM_HOST_TIER=0: no system-memory tier; cold chunks are
        // released (served again from guest memory) instead of moved to host-visible memory. Its
        // pools are system-memory-segment allocations the video memory manager pages in and locks
        // page by page when the GPU uses them (WPR sm_auto_20261201_031031: VidMm PageInAllocation /
        // LockAllocationBackingStore with hard faults from the compression store while our view
        // maps and unmaps waited).
        static const bool host_tier = [] {
            const char* e = std::getenv("ORBIS_GMM_HOST_TIER");
            return !(e && e[0] == '0');
        }();
        for (u32 i = 0; host_tier && i < props.memoryTypeCount; ++i) {
            const auto flags = props.memoryTypes[i].propertyFlags;
            if ((reqs.memoryTypeBits & (1u << i)) && (flags & vk::MemoryPropertyFlagBits::eHostVisible) &&
                !(flags & vk::MemoryPropertyFlagBits::eDeviceLocal)) {
                arena_host_memory_type_index = i;
                break;
            }
        }
        std::printf("GMM: on: arena memory in %llu KiB chunks (%llu blocks of %u KiB); system-memory tier: %s\n",
                    (unsigned long long)((u64{block_size} << gmm_blocks_per_chunk_shift) >> 10),
                    (unsigned long long)(u64{1} << gmm_blocks_per_chunk_shift), block_size >> 10,
                    arena_host_memory_type_index != ~0u ? "available" : "none (the arenas take device memory only)");
        std::fflush(stdout);
    }

    const u64 bda_pagetable_size =
        (blocks_per_arena_page * num_arena_pages) * sizeof(vk::DeviceAddress);
    fault_manager = std::make_unique<FaultManager>(instance, scheduler, *this, block_shift,
                                                   blocks_per_arena_page * num_arena_pages);
    bda_pagetable_buffer = std::make_unique<Buffer>(
        instance, 0, bda_pagetable_size, MemoryType::DeviceLocal, "BDA Page Table Buffer");
    runtime.FillBuffer(bda_pagetable_buffer.get(), 0u, bda_pagetable_size, 0u);
    FaultStoreEmuMode();
    stream_dedup_table = std::make_unique<StreamDedupEntry[]>(STREAM_DEDUP_CAPACITY);
    stream_dedup_cold = std::make_unique<StreamDedupCold[]>(STREAM_DEDUP_CAPACITY);
    page_gen = std::make_unique<std::atomic<u32>[]>(PAGE_GEN_SLOTS);
}

BufferCache::~BufferCache() {
    const vk::Device device = instance.GetDevice();
    for (auto& slot : fast_slots) {
        if (slot.fence) {
            device.destroyFence(slot.fence);
        }
    }
}

void BufferCache::InvalidateMemory(VAddr device_addr, u64 size, bool assume_locks) {
    OrbisStats::sync_cpu_faults.fetch_add(1, std::memory_order_relaxed);
    memory_tracker->InvalidateRegion(device_addr, size, [this, device_addr, size, assume_locks] {
        ReadMemory(device_addr, size, true, assume_locks);
    });
    ReviveZeroBlocks(device_addr, size);   // orbisport: lazy residency
    {
        std::scoped_lock lk{gpu_ranges_mutex};
        beside_dirty.Subtract(device_addr, size);
    }
    NoteGuestWrite(device_addr, size, EpochSource::Invalidate);
}

// spartanport: the game fills its per-frame buffers (constants, skinning output) sequentially and
// every 4 KiB page cost a protection fault (~110k/s in the test scene, a fifth of each
// render worker's time in the kernel). A fault unprotects the aligned window around it instead;
// pages marked CPU-modified without being written only cost an upload when bound.
// Item: context = BufferCache, source = guest address, destination = host pointer, size,
// extra = the Buffer whose mapping holds the destination (flushed after the copy).
void BufferCache::RunGuestCopy(const OrbisCopy::Item& item) {
    auto* cache = static_cast<BufferCache*>(item.context);
    auto* dst = reinterpret_cast<u8*>(item.destination);
    cache->memory->CopySparseMemory(item.source, dst, item.size);
    auto* buffer = reinterpret_cast<Buffer*>(item.extra);
    buffer->Flush(dst - buffer->mapped_data.data(), item.size);
}

// Small guest copies run inline on the calling thread (as the non-deferred path at the end of
// the stream branch in ObtainBuffer always did): queueing them on the recording thread cost
// ~1,040 WaitHostCopies yields per frame in TLOU gameplay (Phase 3, 2026-10-26: 3.4 -> 39 FPS
// together with the other changes). ORBIS_INLINE_SMALL_COPIES=0 restores the deferred path
// (recording thread / copy threads) for A/B tests of rendering differences.
//
// orbisport (2026-11-10): not while the calling thread synchronizes memory for a shader with
// direct memory access (DeferGuestCopies, set by Rasterizer::SyncDmaMemory). Those uploads are
// 256 KiB windows of per-frame memory, ~44 KiB each on average and 0.7-1.4 GB per 5 s in TLOU;
// copied inline they cost the GPU command thread 0.5 s (title screen) to 1.1 s (street) of every
// 5 s, against 0.05 / 0.12 s in ravencaio's port, which defers every small copy (same calls,
// windows and bytes; 31-36 FPS against 44 at ~2,100 draws). ORBIS_DMA_DEFER_COPIES=0: inline.
static thread_local bool defer_guest_copies = false;

void BufferCache::DeferGuestCopies(bool on) {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_DMA_DEFER_COPIES");
        const bool value = !env || env[0] != '0';
        std::printf("GPU: guest copies of direct memory access syncs %s (ORBIS_DMA_DEFER_COPIES)\n",
                    value ? "on the recording / copy threads" : "inline on the GPU command thread");
        std::fflush(stdout);
        return value;
    }();
    defer_guest_copies = on && enabled;
}

void BufferCache::SmallGuestCopy(const OrbisCopy::Item& item) {
    static const bool inline_copies = [] {
        const char* env = std::getenv("ORBIS_INLINE_SMALL_COPIES");
        return !env || env[0] != '0';
    }();
    if (inline_copies && !defer_guest_copies) {
        item.run(item);
        return;
    }
    if (scheduler.IsRecordingDeferred() && !OrbisToggle::Disabled(OrbisToggle::PoolSmallCopies)) {
        scheduler.RecordHostCopy([item] { item.run(item); });
        return;
    }
    OrbisCopy::QueueCopy(item);
}

void BufferCache::SetCpuPinned(VAddr addr, u64 size, bool pin) {
    memory_tracker->SetPinned(addr, size, pin);
}

void BufferCache::RemarkCpuPinned(VAddr addr, u64 size) {
    memory_tracker->RemarkPinned(addr, size);
}

bool BufferCache::IsRegionCpuModifiedNoCreate(VAddr addr, u64 size) {
    return memory_tracker->IsRegionCpuModifiedNoCreate(addr, size);
}

void BufferCache::ExtendWriteFault(VAddr device_addr) {
    static const u64 window = [] {
        const char* env = std::getenv("ORBIS_FAULT_WINDOW");
        const u64 kib = env ? std::strtoull(env, nullptr, 10) : 256;
        return std::bit_ceil(std::clamp<u64>(kib, 4, 1024)) * 1024;
    }();
    if (window <= TRACKER_BYTES_PER_PAGE || OrbisToggle::Disabled(OrbisToggle::FaultWindow)) {
        return;
    }
    const VAddr aligned_base = Common::AlignDown(device_addr, window);
    memory_tracker->ExtendWriteFault(aligned_base, window);
    // orbisport (lazy residency): the window's pages are now writable without faults.
    ReviveZeroBlocks(aligned_base, window);
    {
        std::scoped_lock lk{gpu_ranges_mutex};
        beside_dirty.Subtract(aligned_base, window);
    }
}

// orbisport diagnostics (ORBIS_GPU_WRITE_TRACE=1): which GPU-written bindings the guest's write
// faults land in. Every buffer obtained for writing is remembered (address, size, shader); a
// guest write fault into a GPU-modified page is charged to the latest binding whose 4 KiB
// tracker pages cover it ("inside" when the faulting byte is in the binding itself, otherwise
// it only shares a page with it), and the top ones are printed every 5 s.
extern "C" char __ImageBase;
// orbisport: core/loader/patches.c, ORBIS_ALLOC_TRACE=1 (the game's allocations, by caller).
extern "C" int orbis_alloc_lookup(u64 addr, u64* base, u32* size, u32* align, u64* caller,
                                  u64* tag);
// orbisport: core/loader/patches.c, ORBIS_TRACE_BUFFERS=1 (ndgi buffers over supplied memory).
extern "C" int orbis_buffer_origin(u64 addr, u64* mem, u64* desc, u64* ret);
// orbisport: core/loader/patches.c, ORBIS_TRACE_BUFFERS=1 (who set each buffer's GPU address).
extern "C" int orbis_vsharp_origin(u64 addr, u64* base, u64* ret);
// orbisport: core/loader/render_trace.c, ORBIS_RENDER_TRACE=1 (who wrote a dispatch packet).
extern "C" int orbis_dispatch_origin(u64 packet, u64* caller, u64* caller2);
// orbisport: core/loader/patches.c, ORBIS_TRACE_BUFFERS=1 (which emitter call wrote a packet).
extern "C" int orbis_packet_origin(u64 packet, u64* chain);
// orbisport: libs/libkernel/memory.c (region, PS4 memory type, direct or flexible).
extern "C" int runtime_memory_type(uintptr_t address, uintptr_t* start, uintptr_t* end, int* type,
                                   int* direct);
// orbisport: core/runtime/crash.c (guest module lookup by address).
extern "C" const char* guest_module_of(u64 address, u64* base, u64* end);
extern "C" void memmap_note_gpu_buffer(uint64_t addr, uint64_t length);
#include "../../../../runtime/memwatch.h"
extern "C" int memmap_log_is_enabled(void);
namespace {
thread_local u64 trace_shader = 0;
/// orbisport (2026-11-08) diagnostics, ORBIS_WATCH_GPU_PAGE=<hex address>: every add to
/// gpu_modified_ranges touching that 4 KiB page is printed (site, range, shader, tick, thread),
/// the first 200 and then every 1024th. Written for TLOU's ResetContextLabels page
/// (0x1141b29000): its label resets are ~26% of slow-fault time, and the GPU write trace (run
/// 004150) charged no shader binding for it.
u64 WatchGpuPage() {
    static const u64 page = [] {
        const char* env = std::getenv("ORBIS_WATCH_GPU_PAGE");
        const u64 p = env ? (std::strtoull(env, nullptr, 16) & ~0xfffULL) : 0ULL;
        if (p) {
            std::printf("GPU page watch: page 0x%llx (ORBIS_WATCH_GPU_PAGE)\n",
                        static_cast<unsigned long long>(p));
        }
        return p;
    }();
    return page;
}
void WatchGpuAdd(const char* site, u64 start, u64 size, u64 tick) {
    const u64 page = WatchGpuPage();
    if (page == 0 || start >= page + 4096 || start + size <= page) {
        return;
    }
    static std::atomic<u64> total{0};
    const u64 n = total.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 200 || (n & 1023) == 0) {
        std::printf("GPU page watch: %s marks [0x%llx, +0x%llx) shader %016llx tick %llu thread "
                    "'%s' (#%llu)\n",
                    site, static_cast<unsigned long long>(start),
                    static_cast<unsigned long long>(size),
                    static_cast<unsigned long long>(trace_shader),
                    static_cast<unsigned long long>(tick),
                    GetThreadName(GetCurrentThreadId()).c_str(),
                    static_cast<unsigned long long>(n));
    }
}
thread_local std::string tl_slow_fault_page_details;
/// Set when TryEmulateBesideStore handled this thread's current fault (crash.c reads and clears
/// it: an emulated store leaves the page protected, so a store loop is not a stale protection).
thread_local bool tl_fault_emulated = false;
/// Who allocated the GPU-written bindings: per shader, binding size and allocating game code.
struct AllocOrigin {
    u64 shader;
    u64 binding_size;
    u64 caller; ///< eboot.bin offset, ~0 when no recorded allocation holds the binding
    u32 alloc_size;
    u32 align;
    u64 offset; ///< binding address - allocation address (last seen)
    u64 tag;
    u64 count;
};
// orbisport: guest address of the DISPATCH_DIRECT packet being processed (liverpool.cpp), so a
// GPU-written binding can be traced to the game call that wrote that packet (render_trace.c).
std::atomic<u64> trace_packet{0};
struct GpuWriteRecord {
    VAddr addr;
    u64 size;
    u64 shader;
    u64 packet;
};
struct GpuWriteHit {
    VAddr addr;
    u64 size;
    u64 shader;
    u64 inside;
    u64 same_page;
    VAddr last_fault;
    u64 packet;
};
struct GpuWriteTrace {
    std::mutex mutex;
    std::array<GpuWriteRecord, 65536> ring{};
    size_t next = 0;
    std::vector<GpuWriteHit> hits;
    u64 unmatched = 0;
    std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
    std::vector<AllocOrigin> origins;
    std::chrono::steady_clock::time_point last_origins = std::chrono::steady_clock::now();
};
/// A short printable copy of the game's allocation tag, if it looks like a string.
std::string TagText(u64 tag) {
    std::string text;
    if (tag < 0x10000) {
        return text;
    }
    const char* s = reinterpret_cast<const char*>(tag);
    for (int i = 0; i < 48 && s[i]; ++i) {
        if (s[i] < 0x20 || s[i] > 0x7e) {
            return {};
        }
        text.push_back(s[i]);
    }
    return text;
}
bool GpuWriteTraceEnabled() {
    static const bool on = [] {
        const char* env = std::getenv("ORBIS_GPU_WRITE_TRACE");
        const char* rfs = std::getenv("ORBIS_READ_FAULT_SITES");
        return (env && env[0] == '1') || (rfs && rfs[0] == '1');
    }();
    return on;
}
GpuWriteTrace& WriteTrace() {
    static GpuWriteTrace trace;
    return trace;
}
void NoteGpuWriteBinding(VAddr addr, u64 size) {
    auto& t = WriteTrace();
    std::scoped_lock lock{t.mutex};
    t.ring[t.next++ % t.ring.size()] = {addr, size, trace_shader,
                                        trace_packet.load(std::memory_order_relaxed)};
    // orbisport: with ORBIS_ALLOC_TRACE=1, which game code allocated this binding.
    static const bool alloc_trace = [] {
        const char* env = std::getenv("ORBIS_ALLOC_TRACE");
        return env && env[0] == '1';
    }();
    if (!alloc_trace) {
        return;
    }
    u64 base = 0, caller = ~0ull, tag = 0;
    u32 alloc_size = 0, align = 0;
    if (!orbis_alloc_lookup(addr, &base, &alloc_size, &align, &caller, &tag)) {
        caller = ~0ull;
        base = addr;
    }
    auto it = std::find_if(t.origins.begin(), t.origins.end(), [&](const AllocOrigin& o) {
        return o.shader == trace_shader && o.binding_size == size && o.caller == caller &&
               o.alloc_size == alloc_size;
    });
    if (it == t.origins.end()) {
        t.origins.push_back({trace_shader, size, caller, alloc_size, align, 0, tag, 0});
        it = t.origins.end() - 1;
    }
    it->offset = addr - base;
    ++it->count;
    const auto now = std::chrono::steady_clock::now();
    if (now - t.last_origins < std::chrono::seconds(5)) {
        return;
    }
    t.last_origins = now;
    std::sort(t.origins.begin(), t.origins.end(),
              [](const AllocOrigin& a, const AllocOrigin& b) { return a.count > b.count; });
    for (size_t i = 0; i < std::min<size_t>(t.origins.size(), 20); ++i) {
        const auto& o = t.origins[i];
        if (o.caller == ~0ull) {
            std::printf("GPU write origin (5 s): shader %016llx binding 0x%llx bytes: no recorded "
                        "allocation holds it, %llu times\n",
                        (unsigned long long)o.shader, (unsigned long long)o.binding_size,
                        (unsigned long long)o.count);
            continue;
        }
        std::printf("GPU write origin (5 s): shader %016llx binding 0x%llx bytes: allocated by "
                    "eboot.bin+0x%llx (size 0x%x, align 0x%x, binding at +0x%llx, tag %s), "
                    "%llu times\n",
                    (unsigned long long)o.shader, (unsigned long long)o.binding_size,
                    (unsigned long long)o.caller, o.alloc_size, o.align,
                    (unsigned long long)o.offset, TagText(o.tag).c_str(),
                    (unsigned long long)o.count);
    }
    t.origins.clear();
}
void NoteCpuWriteFault(VAddr fault) {
    auto& t = WriteTrace();
    std::scoped_lock lock{t.mutex};
    const size_t count = std::min(t.next, t.ring.size());
    const VAddr fault_page = fault >> TRACKER_PAGE_BITS;
    const GpuWriteRecord* found = nullptr;
    for (size_t i = 1; i <= count; ++i) {
        const auto& r = t.ring[(t.next - i) % t.ring.size()];
        if ((r.addr >> TRACKER_PAGE_BITS) <= fault_page &&
            fault_page <= ((r.addr + r.size - 1) >> TRACKER_PAGE_BITS)) {
            found = &r;
            break;
        }
    }
    if (!found) {
        ++t.unmatched;
    } else {
        auto it = std::find_if(t.hits.begin(), t.hits.end(), [&](const GpuWriteHit& h) {
            return h.addr == found->addr && h.size == found->size && h.shader == found->shader;
        });
        if (it == t.hits.end()) {
            t.hits.push_back({found->addr, found->size, found->shader, 0, 0, 0, 0});
            it = t.hits.end() - 1;
        }
        if (found->packet) {
            it->packet = found->packet;
        }
        if (found->addr <= fault && fault < found->addr + found->size) {
            ++it->inside;
        } else {
            ++it->same_page;
        }
        it->last_fault = fault;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - t.last < std::chrono::seconds(5)) {
        return;
    }
    t.last = now;
    std::sort(t.hits.begin(), t.hits.end(), [](const GpuWriteHit& a, const GpuWriteHit& b) {
        return a.inside + a.same_page > b.inside + b.same_page;
    });
    for (size_t i = 0; i < std::min<size_t>(t.hits.size(), 10); ++i) {
        const auto& h = t.hits[i];
        std::printf("GPU write binding (5 s): 0x%llx size 0x%llx shader %016llx: %llu faults inside, "
                    "%llu on the same 4 KiB page only, last at 0x%llx\n",
                    (unsigned long long)h.addr, (unsigned long long)h.size,
                    (unsigned long long)h.shader, (unsigned long long)h.inside,
                    (unsigned long long)h.same_page, (unsigned long long)h.last_fault);
        // orbisport: ORBIS_TRACE_BUFFERS=1 (core/loader/patches.c): who created an ndgi buffer
        // over caller-supplied memory holding this binding.
        u64 mem = 0, desc = 0, ret[4] = {};
        if (orbis_buffer_origin(h.addr, &mem, &desc, ret)) {
            std::printf("    created over 0x%llx size 0x%llx bind flags 0x%llx by eboot+0x%llx < +0x%llx < "
                        "+0x%llx < +0x%llx\n",
                        (unsigned long long)mem, (unsigned long long)(desc & 0xffffffffull),
                        (unsigned long long)((desc >> 32) & 0xffff), (unsigned long long)ret[0],
                        (unsigned long long)ret[1], (unsigned long long)ret[2],
                        (unsigned long long)ret[3]);
        } else if (std::getenv("ORBIS_TRACE_BUFFERS")) {
            std::printf("    no ndgi buffer over supplied memory holds it\n");
        }
        // orbisport: the game call that wrote the dispatch packet (ORBIS_RENDER_TRACE=1).
        if (h.packet) {
            u64 caller = 0, caller2 = 0, chain[3] = {};
            if (orbis_packet_origin(h.packet, chain)) {
                std::printf("    dispatch packet 0x%llx written via eboot+0x%llx < +0x%llx < +0x%llx\n",
                            (unsigned long long)h.packet, (unsigned long long)chain[0],
                            (unsigned long long)chain[1], (unsigned long long)chain[2]);
            } else if (orbis_dispatch_origin(h.packet, &caller, &caller2)) {
                std::printf("    dispatched (packet 0x%llx) by eboot+0x%llx < +0x%llx\n",
                            (unsigned long long)h.packet, (unsigned long long)caller,
                            (unsigned long long)caller2);
            } else {
                std::printf("    dispatch packet 0x%llx: no recorded NdgiDispatchDirect call wrote it\n",
                            (unsigned long long)h.packet);
            }
        }
        u64 vs_base = 0, vs_ret[4] = {};
        if (orbis_vsharp_origin(h.addr, &vs_base, vs_ret)) {
            std::printf("    address 0x%llx set (+0x%llx) by eboot+0x%llx < +0x%llx < +0x%llx < +0x%llx\n",
                        (unsigned long long)vs_base, (unsigned long long)(h.addr - vs_base),
                        (unsigned long long)vs_ret[0], (unsigned long long)vs_ret[1],
                        (unsigned long long)vs_ret[2], (unsigned long long)vs_ret[3]);
        }
    }
    std::printf("GPU write binding (5 s): %llu faults matched no recent binding\n",
                (unsigned long long)t.unmatched);
    t.hits.clear();
    t.unmatched = 0;
}
} // namespace

u64 GetGpuWriteTraceShader() {
    return trace_shader;
}

void SetGpuWriteTraceShader(u64 pgm_hash) {
    trace_shader = pgm_hash;
}

namespace {
struct CmdCopy {
    u64 host, size, guest;
};
std::mutex cmd_copies_mutex;
std::array<CmdCopy, 512> cmd_copies{};
size_t cmd_copies_next = 0;
} // namespace

void NoteCmdBufferCopy(u64 host, u64 size, u64 guest) {
    if (!GpuWriteTraceEnabled()) {
        return;
    }
    std::scoped_lock lock{cmd_copies_mutex};
    cmd_copies[cmd_copies_next++ % cmd_copies.size()] = {host, size, guest};
}

void SetGpuWriteTracePacket(u64 packet_address) {
    if (packet_address && GpuWriteTraceEnabled()) {
        std::scoped_lock lock{cmd_copies_mutex};
        const size_t count = std::min(cmd_copies_next, cmd_copies.size());
        for (size_t i = 1; i <= count; ++i) {
            const auto& c = cmd_copies[(cmd_copies_next - i) % cmd_copies.size()];
            if (c.host <= packet_address && packet_address < c.host + c.size) {
                packet_address = c.guest + (packet_address - c.host);
                break;
            }
        }
    }
    trace_packet.store(packet_address, std::memory_order_relaxed);
}


namespace {
bool ReadbackTimingEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_FRAME_STATS");
        return env && env[0] == '1';
    }();
    return enabled;
}

struct ReadbackTiming {
    std::atomic<u64> count{}, joined{}, queue_ns{}, record_ns{}, gpu_ns{}, apply_ns{}, max_ns{};
    std::atomic<u64> on_readback_queue{}, on_main_queue{};
    std::atomic<u64> needed_flush{};
    std::atomic<u64> fb_arena{}, fb_window{}, fb_overlap_ord{}, fb_overlap_fast{}, fb_no_ranges{},
        fb_zero_tick{}, fb_open_writer{}, fb_too_large{}, fb_submit{};
    std::atomic<s64> last{std::chrono::steady_clock::now().time_since_epoch().count()};
};
ReadbackTiming readback_timing;

struct ThreadFaultEntry {
    u64 read_ns = 0;
    u64 write_ns = 0;
};
static std::mutex s_thread_fault_mutex;
static std::unordered_map<std::string, ThreadFaultEntry> s_thread_faults;

void NoteReadbackTiming(bool joined, std::chrono::steady_clock::duration queue,
                        std::chrono::steady_clock::duration record,
                        std::chrono::steady_clock::duration gpu,
                        std::chrono::steady_clock::duration apply,
                        bool is_write) {
    using std::chrono::nanoseconds;
    auto ns = [](auto d) { return static_cast<u64>(std::max<s64>(0, std::chrono::duration_cast<nanoseconds>(d).count())); };
    auto& t = readback_timing;
    const u64 total = ns(queue) + ns(record) + ns(gpu) + ns(apply);
    // orbisport (2026-11-11): the long waits apart (>= 2 ms), by phase. inFamous: one read per
    // frame (the culling count, eboot+0x3f3eff) takes 3-12 ms and is most of the main thread's
    // wait, hidden in the average of ~15 short ones per frame.
    static std::atomic<u64> slow_count{0}, slow_queue{0}, slow_record{0}, slow_gpu{0},
        slow_apply{0};
    if (total >= 2'000'000) {
        slow_count.fetch_add(1, std::memory_order_relaxed);
        slow_queue.fetch_add(ns(queue), std::memory_order_relaxed);
        slow_record.fetch_add(ns(record), std::memory_order_relaxed);
        slow_gpu.fetch_add(ns(gpu), std::memory_order_relaxed);
        slow_apply.fetch_add(ns(apply), std::memory_order_relaxed);
    }
    t.count.fetch_add(1, std::memory_order_relaxed);
    if (joined) {
        t.joined.fetch_add(1, std::memory_order_relaxed);
    }
    t.queue_ns.fetch_add(ns(queue), std::memory_order_relaxed);
    t.record_ns.fetch_add(ns(record), std::memory_order_relaxed);
    t.gpu_ns.fetch_add(ns(gpu), std::memory_order_relaxed);
    t.apply_ns.fetch_add(ns(apply), std::memory_order_relaxed);
    u64 prev_max = t.max_ns.load(std::memory_order_relaxed);
    while (total > prev_max && !t.max_ns.compare_exchange_weak(prev_max, total)) {
    }

    {
        thread_local std::string tl_name;
        if (tl_name.empty()) {
            tl_name = GetThreadName(GetCurrentThreadId());
        }
        std::scoped_lock lk{s_thread_fault_mutex};
        auto& entry = s_thread_faults[tl_name];
        if (is_write) {
            entry.write_ns += total;
        } else {
            entry.read_ns += total;
        }
    }

    const s64 now = std::chrono::steady_clock::now().time_since_epoch().count();
    s64 prev = t.last.load(std::memory_order_relaxed);
    if (now - prev < std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                         std::chrono::seconds(5)).count() ||
        !t.last.compare_exchange_strong(prev, now)) {
        return;
    }
    const u64 n = std::max<u64>(1, t.count.exchange(0));
    const double ms = 1e-6 / static_cast<double>(n);
    std::printf("Readback wait (5 s): %llu faults (%llu joined another), avg ms: queue %.2f, record %.2f, "
                "gpu %.2f, apply %.2f; max %.2f ms; copies on the readback queue %llu, behind all "
                "recorded work %llu\n",
                (unsigned long long)n, (unsigned long long)t.joined.exchange(0),
                t.queue_ns.exchange(0) * ms, t.record_ns.exchange(0) * ms, t.gpu_ns.exchange(0) * ms,
                t.apply_ns.exchange(0) * ms, t.max_ns.exchange(0) * 1e-6,
                (unsigned long long)t.on_readback_queue.exchange(0),
                (unsigned long long)t.on_main_queue.exchange(0));
    {
        const u64 sn = slow_count.exchange(0);
        const double sms = 1e-6 / static_cast<double>(std::max<u64>(1, sn));
        const u64 q = slow_queue.exchange(0), r = slow_record.exchange(0), g = slow_gpu.exchange(0),
                  a = slow_apply.exchange(0);
        std::printf("Long readback waits (5 s, >= 2 ms): %llu, %.1f ms in all; avg ms: queue %.2f, "
                    "record %.2f, gpu %.2f, apply %.2f\n",
                    (unsigned long long)sn, (q + r + g + a) * 1e-6, q * sms, r * sms, g * sms,
                    a * sms);
    }
    std::printf("Readback waits that needed a flush (5 s): %llu; write faults narrowed to their page: %llu; "
                "true-sharing twins: %llu\n",
                (unsigned long long)t.needed_flush.exchange(0),
                (unsigned long long)write_fault_page_windows.exchange(0),
                (unsigned long long)true_sharing_twins.exchange(0));
    std::printf("FastRB fallbacks (5 s): open_writer %llu, zero_tick %llu, overlap_ord %llu, "
                "overlap_fast %llu, no_ranges %llu, arena %llu, window %llu, too_large %llu, submit %llu\n",
                (unsigned long long)t.fb_open_writer.exchange(0),
                (unsigned long long)t.fb_zero_tick.exchange(0),
                (unsigned long long)t.fb_overlap_ord.exchange(0),
                (unsigned long long)t.fb_overlap_fast.exchange(0),
                (unsigned long long)t.fb_no_ranges.exchange(0),
                (unsigned long long)t.fb_arena.exchange(0),
                (unsigned long long)t.fb_window.exchange(0),
                (unsigned long long)t.fb_too_large.exchange(0),
                (unsigned long long)t.fb_submit.exchange(0));

    std::vector<std::pair<std::string, ThreadFaultEntry>> tf_snapshot;
    {
        std::scoped_lock lk{s_thread_fault_mutex};
        tf_snapshot.assign(s_thread_faults.begin(), s_thread_faults.end());
        s_thread_faults.clear();
    }
    std::sort(tf_snapshot.begin(), tf_snapshot.end(), [](const auto& a, const auto& b) {
        return (a.second.read_ns + a.second.write_ns) > (b.second.read_ns + b.second.write_ns);
    });
    std::string tf_line = "Fault time by thread (5 s): ";
    if (tf_snapshot.empty()) {
        tf_line += "none";
    } else {
        for (size_t i = 0; i < std::min<size_t>(5, tf_snapshot.size()); ++i) {
            if (i > 0) tf_line += ", ";
            char buf[128];
            std::snprintf(buf, sizeof(buf), "%s read %.1f ms / write %.1f ms",
                          tf_snapshot[i].first.c_str(),
                          tf_snapshot[i].second.read_ns * 1e-6,
                          tf_snapshot[i].second.write_ns * 1e-6);
            tf_line += buf;
        }
    }
    std::printf("%s\n", tf_line.c_str());
    std::fflush(stdout);
}
} // namespace

namespace {
/// orbisport (2026-10-30): the download window of a guest READ fault (ORBIS_READBACK_WINDOW_KB,
/// default 512). inFamous' main thread reads ~8 GPU results per frame (culling counts, exposure)
/// from different windows of one frame arena, each a ~4 ms readback on the main thread: a wider
/// window brings the next reads' data along. Write faults keep 512 KiB.
u64 ReadbackWindowBytes() {
    static const u64 bytes = [] {
        const char* env = std::getenv("ORBIS_READBACK_WINDOW_KB");
        u64 kb = env ? std::strtoull(env, nullptr, 10) : 512;
        kb = std::clamp<u64>(kb, 64, 16384);
        std::printf("GPU: read-fault readback window %llu KiB (ORBIS_READBACK_WINDOW_KB)\n",
                    (unsigned long long)kb);
        return kb * 1024;
    }();
    return bytes;
}
} // namespace

void BufferCache::ReadMemory(VAddr device_addr, u64 size, bool is_write, bool assume_locks) {
    if (is_write && GpuWriteTraceEnabled()) {
        NoteCpuWriteFault(device_addr);
    }
    // orbisport: a store next to GPU-written bytes (false sharing): the page goes to the CPU
    // with no download and no GPU wait.
    if (is_write && TryUnlockFalseSharing(device_addr, size)) {
        return;
    }
    // orbisport (2026-11-06): a store to a page of recycled ring memory the GPU has not written
    // since: its GPU data is dead, the page is discarded instead of read back (MarkRecycled).
    if (is_write && !assume_locks && TryDiscardRecycledPage(device_addr, size)) {
        return;
    }
    // Diagnostic only, and never on a GPU-side fault (assume_locks): that thread may already hold
    // the buffer cache's locks.
    if (!assume_locks) {
        CaptureSlowFaultPage(device_addr, is_write);
    }
    const auto window_of = [this, device_addr, size, is_write] {
        const u32 first_block = device_addr >> block_shift;
        const u32 last_block = (device_addr + size - 1) >> block_shift;
        const auto* arena = GetArena(first_block, last_block);

        // GPU-modified ranges come as many small scattered islands,
        // so the download is widened to a window around the request
        const u64 WindowSize = is_write ? 512_KB : ReadbackWindowBytes();
        const VAddr arena_end = arena->cpu_addr + arena->size_bytes;
        const VAddr window_start =
            std::max<VAddr>(Common::AlignDown(device_addr, WindowSize), arena->cpu_addr);
        const VAddr window_end = std::min<VAddr>(
            std::max<VAddr>(window_start + WindowSize, device_addr + size), arena_end);
        // orbisport (2026-11-06, from iss_pc ISS_READBACK_REQUEST_PAGES and bloodborne_pc's twins
        // path): a write fault downloads only its own page(s) while the GPU is still writing
        // elsewhere in the 512 KiB window and the page's own newest writer is older. The guest
        // then waits for the page's writer, not for unrelated writes it never reads (TLOU heavy
        // spot: ~440 write-fault readbacks per 5 s, ~3.7 ms each waiting for the GPU). The other
        // pages stay GPU-modified and protected. ORBIS_WRITE_FAULT_PAGE_WINDOW=0 for A/B.
        static const bool page_window = [] {
            const char* env = std::getenv("ORBIS_WRITE_FAULT_PAGE_WINDOW");
            const bool on = !env || env[0] != '0';
            std::printf("GPU: write fault page window %s (ORBIS_WRITE_FAULT_PAGE_WINDOW)\n",
                        on ? "on" : "off");
            return on;
        }();
        if (is_write && page_window) {
            const VAddr page_start =
                std::max<VAddr>(window_start, Common::AlignDown(device_addr, 4096));
            const VAddr page_end =
                std::min<VAddr>(window_end, Common::AlignUp(device_addr + size, 4096));
            if (page_start < page_end && (page_start > window_start || page_end < window_end)) {
                const u64 window_tick =
                    GpuWriteTicks::Max(window_start, window_end - window_start);
                const u64 page_tick = GpuWriteTicks::Max(page_start, page_end - page_start);
                if (page_tick < window_tick && !scheduler.IsFree(window_tick)) {
                    write_fault_page_windows.fetch_add(1, std::memory_order_relaxed);
                    return std::tuple{arena, page_start, page_end};
                }
            }
        }
        return std::tuple{arena, window_start, window_end};
    };
    const auto flush_request = [this, window_of, device_addr, size, is_write] {
        const auto [arena, window_start, window_end] = window_of();
        // orbisport: copies already in flight over this window land first (their ranges left
        // gpu_modified_ranges when they were recorded).
        SettleReadbacks(window_start, window_end);
        DownloadMemory(arena, window_start, window_end - window_start);
        if (is_write) {
            memory_tracker->MarkRegionAsCpuModified(device_addr, size);
        }
    };
    if (assume_locks) {
        // A GPU-side thread touched the memory itself: it has to wait for the GPU.
        flush_request();
        return;
    }
    if (!DeferredBufferReadbackEnabled()) {
        liverpool->SendCommand<true>(std::move(flush_request));
        return;
    }
    // orbisport (2026-10-30): write faults too. inFamous' main thread spent ~33% of its time on the
    // ordered path's semaphores (record, then apply behind stage B), mostly for write faults; the
    // fast path's conditions (every writer in a closed submission) hold the same for a write.
    if (FastReadbackEnabled() && TryFastReadback(device_addr, size, is_write)) {
        return;
    }
    // orbisport: deferred buffer readback. The GPU command thread records the copy and goes on
    // with the game's commands; this guest thread waits for the copy's own submission, as it
    // would for the GPU on the console. Another thread's copy over the same window is waited
    // for, then the request is tried again (anything left is copied by a new readback).
    // orbisport (ORBIS_FRAME_STATS): where a deferred readback's wait goes, printed every 5 s as
    // "Readback wait (5 s)": queue = until the GPU command thread runs the request, record =
    // recording + submitting the copy, gpu = until the copy's submission completes, apply =
    // until the GPU command thread has written the bytes back.
    using Clock = std::chrono::steady_clock;
    const bool timing = ReadbackTimingEnabled();
    for (int attempt = 0; attempt < 16; ++attempt) {
        std::shared_ptr<InFlightReadback> readback;
        bool joined = false;
        const auto t0 = timing ? Clock::now() : Clock::time_point{};
        Clock::time_point t_run{}, t_recorded{};
        // orbisport: ordered commands: on the draw recording thread when the draw pipe is on.
        liverpool->SendOrderedCommand<true>([&] {
            if (timing) {
                t_run = Clock::now();
            }
            const auto [arena, window_start, window_end] = window_of();
            if (!is_write) {
                NoteHotReadWindow(window_start, window_end);
                NoteHotProducer(device_addr);
                NoteHotRegion(device_addr);
            }
            if ((readback = OverlappingReadback(window_start, window_end))) {
                joined = true;
                return;
            }
            readback = RecordReadback(arena, window_start, window_end);
            if (!readback && is_write) {
                // Nothing to copy back, as when DownloadMemory finds nothing.
                memory_tracker->MarkRegionAsCpuModified(device_addr, size);
            }
            if (timing) {
                t_recorded = Clock::now();
            }
        });
        if (!readback) {
            return;
        }
        const auto t1 = timing ? Clock::now() : Clock::time_point{};
        WaitReadbackCopy(*readback);
        const auto t2 = timing ? Clock::now() : Clock::time_point{};
        static const bool direct_apply = [] {
            const char* env = std::getenv("ORBIS_DIRECT_APPLY");
            const bool on = env && env[0] == '1';
            std::printf("GPU: direct readback apply (no second ordered trip): %s (ORBIS_DIRECT_APPLY)\n",
                        on ? "on" : "off");
            std::fflush(stdout);
            return on;
        }();
        if (joined && readback->prefetch) {
            // A prefetch has no thread applying it: this read does.
            pf_joined.fetch_add(1, std::memory_order_relaxed);
            if (!direct_apply || !TryDirectApplyReadback(*readback, true, device_addr, size, is_write)) {
                liverpool->SendOrderedCommand<true>([&] { ApplyReadback(*readback, true); });
            }
            if (timing) {
                NoteReadbackTiming(true, t_run - t0, Clock::duration{}, t2 - t1, Clock::now() - t2, is_write);
            }
            continue;
        }
        if (joined) {
            readback->applied.wait(false, std::memory_order_acquire);
            if (timing) {
                NoteReadbackTiming(true, t_run - t0, Clock::duration{}, t2 - t1, Clock::now() - t2, is_write);
            }
            continue;
        }
        if (!direct_apply || !TryDirectApplyReadback(*readback, false, device_addr, size, is_write)) {
            liverpool->SendOrderedCommand<true>([&] {
                ApplyReadback(*readback);
                if (is_write) {
                    memory_tracker->MarkRegionAsCpuModified(device_addr, size);
                }
            });
        }
        if (timing) {
            NoteReadbackTiming(false, t_run - t0, t_recorded - t_run, t2 - t1, Clock::now() - t2, is_write);
        }
        return;
    }
    // Contended for too long: the synchronous download settles everything.
    liverpool->SendCommand<true>(std::move(flush_request));
}

bool BufferCache::DeferredBufferReadbackEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_DEFERRED_BUFFER_READBACK");
        const bool on = !env || env[0] != '0';
        std::printf("GPU: deferred buffer readback %s (ORBIS_DEFERRED_BUFFER_READBACK)\n", on ? "on" : "off");
        return on;
    }();
    return enabled;
}

std::shared_ptr<BufferCache::InFlightReadback> BufferCache::OverlappingReadback(VAddr start, VAddr end) {
    std::scoped_lock lock{in_flight_mutex};
    for (const auto& readback : in_flight_readbacks) {
        if (readback->start < end && start < readback->end) {
            if (readback->prefetch && !readback->copies.empty() && readback->arena) {
                const VAddr base = readback->arena->cpu_addr;
                bool match = false;
                for (const auto& c : readback->copies) {
                    if (base + c.srcOffset < end && start < base + c.srcOffset + c.size) {
                        match = true;
                        break;
                    }
                }
                if (!match) {
                    continue;
                }
            }
            return readback;
        }
    }
    return nullptr;
}

/// orbisport (2026-11-07): true while a readback recorded over [addr, addr + size) has not written
/// its bytes yet. RecordReadback takes its ranges out of gpu_modified_ranges when it is RECORDED,
/// but ApplyReadback writes the GPU's bytes into guest memory later (after the GPU copy); a store
/// emulated in between passed the "no GPU bytes here" check and was then overwritten by the stale
/// GPU bytes. TLOU: the particle sort entries (CreateBlockList 0xa6673c, ring memory) got GPU
/// floats as block pointers -> crash in ParticleBlockComparator 0xa66999 (pointer
/// 0xbc4eedd03f7eefe0, run 191532); also 0xa6f673. Conservative: a readback with no copy layout
/// counts by its whole window.
// Unified memory: the label held back on this copy (ChainAfterPendingReadback), run once.
static void RunChainedLabel(BufferCache::InFlightReadback& readback) {
    if (auto* fn = readback.chained.exchange(nullptr, std::memory_order_acq_rel)) {
        (*fn)();
        delete fn;
    }
}

bool BufferCache::ChainAfterPendingReadback(VAddr start, u64 size, std::function<void()> fn) {
    const VAddr end = start + size;
    std::shared_ptr<InFlightReadback> found;
    const auto covers = [&](const std::shared_ptr<InFlightReadback>& r) {
        return r && !r->fast && !r->applied.load(std::memory_order_acquire) && r->start <= start &&
               end <= r->end;
    };
    {
        std::scoped_lock lock{prefetch_mutex};
        for (const auto& r : prefetches) {
            if (covers(r)) {
                found = r;
                break;
            }
        }
    }
    if (!found) {
        std::scoped_lock lock{in_flight_mutex};
        for (const auto& r : in_flight_readbacks) {
            if (covers(r)) {
                found = r;
                break;
            }
        }
    }
    if (!found) {
        return false;
    }
    auto* boxed = new std::function<void()>(std::move(fn));
    std::function<void()>* expected = nullptr;
    if (!found->chained.compare_exchange_strong(expected, boxed, std::memory_order_acq_rel)) {
        delete boxed; // another label already waits on this copy
        return false;
    }
    // The copy may have landed between the search and the attach: then run it here (once).
    if (found->applied.load(std::memory_order_acquire)) {
        RunChainedLabel(*found);
    }
    return true;
}

bool BufferCache::InFlightReadbackCovers(VAddr addr, u64 size) {
    const VAddr end = addr + size;
    std::scoped_lock lock{in_flight_mutex};
    for (const auto& readback : in_flight_readbacks) {
        if (!(readback->start < end && addr < readback->end)) {
            continue;
        }
        if (!readback->arena || readback->copies.empty()) {
            return true;
        }
        const VAddr base = readback->arena->cpu_addr;
        for (const auto& c : readback->copies) {
            if (base + c.srcOffset < end && addr < base + c.srcOffset + c.size) {
                return true;
            }
        }
    }
    return false;
}

std::shared_ptr<BufferCache::InFlightReadback> BufferCache::RecordReadback(const Buffer* arena, VAddr start,
                                                                         VAddr end) {
    auto readback = std::make_shared<InFlightReadback>();
    u64 total_size_bytes = 0;
    const VAddr arena_base = arena->cpu_addr;
    memory_tracker->ForEachDownloadRange<false>(start, end - start, [&](u64 address, u64 size) {
        const auto add_download = [&](VAddr range_start, VAddr range_end) {
            if (IsDeadRecycledRange(range_start, range_end)) {
                return; // dead (ORBIS_RECYCLE_DROP_READBACK): subtracted below, not copied
            }
            readback->copies.push_back(vk::BufferCopy{
                .srcOffset = range_start - arena_base,
                .dstOffset = total_size_bytes,
                .size = range_end - range_start,
            });
            constexpr u64 align = 64ULL;
            total_size_bytes += (range_end - range_start + align - 1) & ~(align - 1ULL);
        };
        std::scoped_lock ranges_lock{gpu_ranges_mutex};
        gpu_modified_ranges.ForEachInRange(address, size, add_download);
        g_gpu_unmark_gen.fetch_add(1, std::memory_order_release), gpu_modified_ranges.Subtract(address, size);
        DropSnapshots(address, size); // the guest gets the GPU's bytes
        beside_dirty.Subtract(address, size);
    });
    if (total_size_bytes == 0) {
        return nullptr;
    }
    // Held (not a ring slice) until ApplyReadback frees it: read after the GPU is done with it.
    readback->staging = staging_pool.Request(total_size_bytes, VideoCore::MemoryType::HostCached, 0, true);
    for (auto& copy : readback->copies) {
        copy.dstOffset += readback->staging.offset;
    }
    readback->arena = arena;
    readback->start = start;
    readback->end = end;
    readback->owner = this;
    // orbisport (readback queue): every GPU write to these pages was recorded in a submission up to
    // `wait_tick`. When that submission is already closed, the copy goes to the second queue and
    // waits only for it, instead of behind all GPU work recorded since (~5 ms per fault before).
    u64 wait_tick = 0;
    for (const auto& copy : readback->copies) {
        wait_tick = std::max(wait_tick, GpuWriteTicks::Max(arena_base + copy.srcOffset, copy.size));
    }
    const u64 current_tick = scheduler.CurrentTick();
    if (wait_tick != 0 && wait_tick < current_tick && SubmitOnReadbackQueue(*readback, wait_tick)) {
        readback_timing.on_readback_queue.fetch_add(1, std::memory_order_relaxed);
    } else {
        readback_timing.on_main_queue.fetch_add(1, std::memory_order_relaxed);
        runtime.CopyBuffer(arena, readback->staging.buffer, readback->copies);
        readback->tick = current_tick;
        scheduler.Flush();
    }
    std::scoped_lock lock{in_flight_mutex};
    in_flight_readbacks.push_back(readback);
    return readback;
}

bool BufferCache::ReadbackQueueEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_READBACK_QUEUE");
        return !env || env[0] != '0';
    }();
    return enabled;
}

bool BufferCache::SubmitOnReadbackQueue(InFlightReadback& readback, u64 wait_tick) {
    const vk::Queue queue = instance.GetReadbackQueue();
    if (!queue || !ReadbackQueueEnabled()) {
        return false;
    }
    const vk::Device device = instance.GetDevice();
    // GPU command thread only (RecordReadback runs there): the pool is used by no other thread.
    if (!readback_pool) {
        readback_pool = device
                            .createCommandPoolUnique(vk::CommandPoolCreateInfo{
                                .flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
                                .queueFamilyIndex = instance.GetReadbackQueueFamilyIndex(),
                            })
                            .value;
    }
    ReadbackSlot slot{};
    {
        std::scoped_lock lock{readback_slots_mutex};
        if (!free_readback_slots.empty()) {
            slot = free_readback_slots.back();
            free_readback_slots.pop_back();
        }
    }
    if (!slot.cmdbuf) {
        auto buffers = device.allocateCommandBuffers(vk::CommandBufferAllocateInfo{
            .commandPool = *readback_pool,
            .level = vk::CommandBufferLevel::ePrimary,
            .commandBufferCount = 1,
        });
        if (buffers.result != vk::Result::eSuccess) {
            return false;
        }
        slot.cmdbuf = buffers.value[0];
        auto fence = device.createFence(vk::FenceCreateInfo{});
        if (fence.result != vk::Result::eSuccess) {
            return false;
        }
        slot.fence = fence.value;
    } else {
        // Returned only when no thread held its readback any more, so its fence is signaled.
        (void)device.waitForFences(slot.fence, true, ~0ull);
        (void)device.resetFences(slot.fence);
    }
    const vk::CommandBuffer cmdbuf = slot.cmdbuf;
    (void)cmdbuf.reset();
    (void)cmdbuf.begin(vk::CommandBufferBeginInfo{
        .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
    });
    cmdbuf.copyBuffer(readback.arena->Handle(), readback.staging.buffer->Handle(),
                      static_cast<u32>(readback.copies.size()), readback.copies.data());
    const vk::MemoryBarrier to_host = {
        .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
        .dstAccessMask = vk::AccessFlagBits::eHostRead,
    };
    cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
                           {}, to_host, {}, {});
    (void)cmdbuf.end();

    // The main queue's timeline: the copy starts when the newest writer's submission is done.
    // That submission is already closed (wait_tick < CurrentTick), so it is or will be submitted
    // without depending on this one: no deadlock with a wait-before-signal.
    const vk::Semaphore timeline = scheduler.GetWorkSemaphore()->Handle();
    const vk::PipelineStageFlags wait_stage = vk::PipelineStageFlagBits::eTransfer;
    const vk::TimelineSemaphoreSubmitInfo timeline_info = {
        .waitSemaphoreValueCount = 1,
        .pWaitSemaphoreValues = &wait_tick,
    };
    const vk::SubmitInfo submit = {
        .pNext = &timeline_info,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &timeline,
        .pWaitDstStageMask = &wait_stage,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmdbuf,
    };
    // orbisport: never wait on a tick the recording thread has not submitted yet (see
    // Scheduler::SubmittedTick): the copy goes in once the writer's submission has.
    scheduler.WaitSubmittedTick(wait_tick);
    vk::Result submit_result;
    {
        std::scoped_lock queue_lock{readback_queue_mutex};
        submit_result = queue.submit(submit, slot.fence);
    }
    if (submit_result != vk::Result::eSuccess) {
        std::scoped_lock lock{readback_slots_mutex};
        free_readback_slots.push_back(slot);
        return false;
    }
    readback.slot = slot;
    readback.wait_tick = wait_tick;
    readback.tick = wait_tick;
    readback.on_readback_queue = true;
    return true;
}

bool BufferCache::FastReadbackEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_FAST_READBACK");
        const bool on = !env || env[0] != '0';
        std::printf("GPU: fast readback for guest reads %s (ORBIS_FAST_READBACK)\n", on ? "on" : "off");
        return on;
    }();
    return enabled;
}

// orbisport (2026-10-30): a guest read of GPU-written memory whose writers are all in closed
// submissions (a game reading the previous frame's results: inFamous auto-exposure and culling
// counts) does not need the draws still queued for the caches' owner: their GPU work has not
// run, so the read must not see it anyway. The faulting thread records the copy on the readback
// queue (waiting only for the newest writer's tick), waits for it and applies it, as
// RecordReadback / ApplyReadback do. ~3-4 ms of queueing per read saved (inFamous precise
// readbacks). Falls back (false) when anything is uncertain: arena not created yet, a readback
// in flight there, a writer in the open submission, or the GPU writing the window meanwhile.
u32 BufferCache::FastReadbackSlotsCount() {
    static const u32 count = [] {
        const char* env = std::getenv("ORBIS_FAST_READBACK_SLOTS");
        // orbisport 2026-10-31: default 1 (the old single-slot behaviour). Run 02:22 with 4 slots
        // and the disk-shader prebuild hit device lost while loading; 02:33 with both off ran
        // clean. Not bisected yet; the main thread is single, so slots gained little anyway.
        u32 val = env ? static_cast<u32>(std::strtoul(env, nullptr, 10)) : 1;
        val = std::clamp<u32>(val, 1u, 32u);
        std::printf("GPU: fast readback slots %u (ORBIS_FAST_READBACK_SLOTS)\n", val);
        return val;
    }();
    return count;
}

size_t BufferCache::AcquireFastSlot(u64 staging_bytes) {
    std::unique_lock lock{fast_slots_mutex};
    if (!fast_slots_initialized) {
        const u32 num_slots = FastReadbackSlotsCount();
        const vk::Device device = instance.GetDevice();
        if (!fast_readback_pool) {
            fast_readback_pool = device.createCommandPoolUnique(vk::CommandPoolCreateInfo{
                .flags = vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
                .queueFamilyIndex = instance.GetReadbackQueueFamilyIndex(),
            }).value;
        }
        auto buffers = device.allocateCommandBuffers(vk::CommandBufferAllocateInfo{
            .commandPool = *fast_readback_pool,
            .level = vk::CommandBufferLevel::ePrimary,
            .commandBufferCount = num_slots,
        });
        fast_slots.resize(num_slots);
        free_fast_slots.clear();
        for (u32 i = 0; i < num_slots; ++i) {
            fast_slots[i].cmdbuf = buffers.value[i];
            fast_slots[i].fence = device.createFence(vk::FenceCreateInfo{}).value;
            fast_slots[i].staging = std::make_unique<Buffer>(
                instance, 0, staging_bytes, MemoryType::HostCached, "fast readback staging");
            free_fast_slots.push_back(i);
        }
        fast_slots_initialized = true;
    }
    fast_slots_cv.wait(lock, [&] { return !free_fast_slots.empty(); });
    size_t idx = free_fast_slots.back();
    free_fast_slots.pop_back();
    return idx;
}

void BufferCache::ReleaseFastSlot(size_t slot_idx) {
    std::scoped_lock lock{fast_slots_mutex};
    free_fast_slots.push_back(slot_idx);
    fast_slots_cv.notify_one();
}
// orbisport (2026-11-09) diagnostic, ORBIS_LANE_DIAG=1: how much of a readback wait is spent on GPU
// work queued AHEAD of the submission that wrote the data (an "express lane" second queue could skip
// that, as far as the writer's inputs allow) versus the writer's own submission plus the copy.
// inFamous: the main thread waits ~1.9 s of every 5 s on ~1,700 readbacks (culling counts). Per
// fast readback: ticks still pending on the GPU at the fault (the writer's included), time until the
// tick before the writer completed (= queue ahead), then until the copy is back (= own). Totals per
// 5 s, all threads and the guest main thread. Off by default; waiting for the previous tick first
// adds no delay (the queue runs in order).
namespace {
bool LaneDiagEnabled() {
    static const bool on = [] {
        const char* env = std::getenv("ORBIS_LANE_DIAG");
        const bool enabled = env && env[0] == '1';
        if (enabled) {
            std::printf("GPU: express-lane diagnostic on (ORBIS_LANE_DIAG)\n");
            std::fflush(stdout);
        }
        return enabled;
    }();
    return on;
}
bool OnGuestMainThread() {
#ifdef _WIN32
    static thread_local int is_main = -1;
    if (is_main < 0) {
        is_main = 0;
        PWSTR name = nullptr;
        if (SUCCEEDED(GetThreadDescription(GetCurrentThread(), &name)) && name) {
            is_main = wcsstr(name, L"guest main") != nullptr;
            LocalFree(name);
        }
    }
    return is_main == 1;
#else
    return false;
#endif
}
struct LaneDiag {
    std::mutex m;
    std::chrono::steady_clock::time_point window = std::chrono::steady_clock::now();
    struct Bucket {
        u64 n = 0, queued = 0, ahead_ticks = 0, max_ahead = 0;
        double ahead_ms = 0, own_ms = 0, writer_age_ms = 0;
        std::array<u64, 5> hist{}; // ticks ahead of the writer: 0, 1, 2, 3-4, 5+
    } all, main;
} g_lane;
void NoteLane(u64 ahead_ticks, double ahead_ms, double own_ms, double writer_age_ms) {
    std::scoped_lock lk{g_lane.m};
    const bool on_main = OnGuestMainThread();
    for (auto* b : {&g_lane.all, on_main ? &g_lane.main : nullptr}) {
        if (!b) continue;
        ++b->n;
        const u64 before = ahead_ticks ? ahead_ticks - 1 : 0; // submissions ahead of the writer's
        b->queued += before > 0;
        b->ahead_ticks += before;
        b->max_ahead = std::max(b->max_ahead, before);
        b->ahead_ms += ahead_ms;
        b->own_ms += own_ms;
        b->writer_age_ms += writer_age_ms;
        ++b->hist[before == 0 ? 0 : before == 1 ? 1 : before == 2 ? 2 : before <= 4 ? 3 : 4];
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - g_lane.window >= std::chrono::seconds(5)) {
        g_lane.window = now;
        for (auto [name, b] : {std::pair{"all threads", &g_lane.all}, std::pair{"guest main", &g_lane.main}}) {
            if (!b->n) continue;
            std::printf("Express lane (5 s, %s): %llu fast readbacks, %llu with submissions queued ahead "
                        "of the writer (avg %.2f, max %llu; 0/1/2/3-4/5+: %llu/%llu/%llu/%llu/%llu); wait "
                        "on the queue ahead %.1f ms, on the writer's own submission + copy %.1f ms; "
                        "writer submitted %.2f ms before the fault on average\n",
                        name, (unsigned long long)b->n, (unsigned long long)b->queued,
                        double(b->ahead_ticks) / b->n, (unsigned long long)b->max_ahead,
                        (unsigned long long)b->hist[0], (unsigned long long)b->hist[1],
                        (unsigned long long)b->hist[2], (unsigned long long)b->hist[3],
                        (unsigned long long)b->hist[4], b->ahead_ms, b->own_ms,
                        b->writer_age_ms / b->n);
        }
        std::fflush(stdout);
        g_lane.all = {};
        g_lane.main = {};
    }
}
} // namespace

// orbisport (2026-11-09), ORBIS_FLUSH_AWAITED=1: pages the CPU read while their GPU writer was still in
// the open (unsent) submission. inFamous: the culling count (eboot+0x3f3eff) every frame, 6-10 ms per
// read, 0.5-1.9 s of every 5 s on the main thread (run 135304). Stage A checks the buffers each draw /
// dispatch writes against this table; a match makes the next label close and send the submission
// (Rasterizer::TakeAwaitedFlush), so the writer runs before the CPU asks. Lock-free, last 64 pages.
namespace {
std::array<std::atomic<u64>, 64> g_awaited_pages{};
std::atomic<u32> g_awaited_next{0};
} // namespace
bool BufferCache::FlushAwaitedEnabled() {
    static const bool on = [] {
        const char* env = std::getenv("ORBIS_FLUSH_AWAITED");
        const bool enabled = env && env[0] == '1';
        std::printf("GPU: send the submission early after a write the CPU waits for: %s "
                    "(ORBIS_FLUSH_AWAITED)\n", enabled ? "on" : "off");
        std::fflush(stdout);
        return enabled;
    }();
    return on;
}
void BufferCache::NoteAwaitedPage(VAddr addr) {
    if (!FlushAwaitedEnabled()) {
        return;
    }
    const u64 page = (addr >> 12) + 1; // 0 = empty slot
    for (const auto& p : g_awaited_pages) {
        if (p.load(std::memory_order_relaxed) == page) {
            return;
        }
    }
    g_awaited_pages[g_awaited_next.fetch_add(1, std::memory_order_relaxed) % g_awaited_pages.size()]
        .store(page, std::memory_order_relaxed);
}
bool BufferCache::IsAwaitedRange(VAddr addr, u64 size) {
    if (size == 0) {
        return false;
    }
    const u64 first = (addr >> 12) + 1;
    const u64 last = ((addr + size - 1) >> 12) + 1;
    for (const auto& p : g_awaited_pages) {
        const u64 v = p.load(std::memory_order_relaxed);
        if (v && v >= first && v <= last) {
            return true;
        }
    }
    return false;
}

bool BufferCache::TryFastReadback(VAddr device_addr, u64 size, bool is_write) {
    const vk::Queue queue = instance.GetReadbackQueue();
    if (!queue || !ReadbackQueueEnabled() || size == 0) {
        return false;
    }
    const u64 first_block = device_addr >> block_shift;
    const u64 last_block = (device_addr + size - 1) >> block_shift;
    const u64 first_page = first_block >> blocks_per_arena_page_shift;
    if ((last_block >> blocks_per_arena_page_shift) != first_page || first_page >= address_space.size()) {
        readback_timing.fb_arena.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const Buffer* arena = address_space[first_page];
    if (!arena) {
        readback_timing.fb_arena.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const u64 WindowSize = is_write ? 512_KB : ReadbackWindowBytes();
    static const u64 StagingBytes = std::max<u64>(1_MB, ReadbackWindowBytes() + 64_KB);
    const VAddr arena_base = arena->cpu_addr;
    const VAddr arena_end = arena_base + arena->size_bytes;
    const VAddr window_start = std::max<VAddr>(Common::AlignDown(device_addr, WindowSize), arena_base);
    const VAddr window_end =
        std::min<VAddr>(std::max<VAddr>(window_start + WindowSize, device_addr + size), arena_end);
    if (window_end <= window_start || window_end - window_start > StagingBytes) {
        readback_timing.fb_window.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    const size_t slot_idx = AcquireFastSlot(StagingBytes);
    auto& slot = fast_slots[slot_idx];

    bool slot_released = false;
    const auto release_slot = [&] {
        if (!slot_released) {
            slot_released = true;
            ReleaseFastSlot(slot_idx);
        }
    };

    std::unique_lock fast_lock{fast_readback_mutex};
    if (auto existing = OverlappingReadback(window_start, window_end)) {
        fast_lock.unlock();
        release_slot();
        if (!existing->fast) {
            // An ordered readback or a prefetch: the usual path joins it (and applies a prefetch).
            readback_timing.fb_overlap_ord.fetch_add(1, std::memory_order_relaxed);
            fast_rb_fallback.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        existing->applied.wait(false, std::memory_order_acquire);
        if (existing->applied.load(std::memory_order_acquire)) {
            fast_rb_done.fetch_add(1, std::memory_order_relaxed);
            if (ReadbackTimingEnabled()) {
                NoteReadbackTiming(true, Clock::duration{}, Clock::duration{}, Clock::duration{}, Clock::now() - t0, is_write);
            }
            return true;
        }
        readback_timing.fb_overlap_fast.fetch_add(1, std::memory_order_relaxed);
        fast_rb_fallback.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    // The window's GPU-modified ranges and their newest writer.
    boost::container::small_vector<std::pair<VAddr, VAddr>, 16> ranges;
    memory_tracker->ForEachDownloadRange<false>(window_start, window_end - window_start,
                                                [&](u64 address, u64 range_size) {
        std::scoped_lock ranges_lock{gpu_ranges_mutex};
        gpu_modified_ranges.ForEachInRange(address, range_size,
                                           [&](VAddr s, VAddr e) { ranges.emplace_back(s, e); });
    });
    // orbisport 2026-11-07 (ORBIS_RECYCLE_DROP_READBACK): GPU bytes written before their ring
    // block's recycle are dead for the guest: not copied, and no longer GPU-modified (the culprit
    // of the float-pointer crashes, run 205106; see IsDeadRecycledRange).
    bool dropped_dead = false;
    if (RecycleDropEnabled() && !ranges.empty()) {
        boost::container::small_vector<std::pair<VAddr, VAddr>, 16> dead;
        ranges.erase(std::remove_if(ranges.begin(), ranges.end(),
                                    [&](const auto& r) {
                                        if (IsDeadRecycledRange(r.first, r.second)) {
                                            dead.push_back(r);
                                            return true;
                                        }
                                        return false;
                                    }),
                     ranges.end());
        if (!dead.empty()) {
            std::scoped_lock ranges_lock{gpu_ranges_mutex};
            for (const auto& [s, e] : dead) {
                g_gpu_unmark_gen.fetch_add(1, std::memory_order_release), gpu_modified_ranges.Subtract(s, e - s);
                DropSnapshots(s, e - s);
                beside_dirty.Subtract(s, e - s);
            }
            dropped_dead = true;
        }
    }
    if (ranges.empty()) {
        fast_lock.unlock();
        release_slot();
        if (dropped_dead) {
            // Only dead bytes in the window: it goes to the CPU as after a readback, no GPU wait.
            memory_tracker->UnmarkRegionAsGpuModified(window_start, window_end - window_start);
            NoteGuestWrite(window_start, window_end - window_start, EpochSource::Readback);
            fast_rb_done.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        readback_timing.fb_no_ranges.fetch_add(1, std::memory_order_relaxed);
        return false; // nothing to copy (another thread applied it): the usual path settles it
    }
    if (!is_write) {
        NoteHotRegion(device_addr);
    }
    u64 wait_tick = 0;
    for (const auto& [s, e] : ranges) {
        wait_tick = std::max(wait_tick, GpuWriteTicks::Max(s, e - s));
    }
    if (wait_tick == 0 || wait_tick >= scheduler.CurrentTick()) {
        fast_lock.unlock();
        release_slot();
        fast_rb_fallback.fetch_add(1, std::memory_order_relaxed);
        if (wait_tick != 0) {
            readback_timing.fb_open_writer.fetch_add(1, std::memory_order_relaxed);
            NoteAwaitedPage(device_addr); // ORBIS_FLUSH_AWAITED: send its writer early next time
        } else {
            readback_timing.fb_zero_tick.fetch_add(1, std::memory_order_relaxed);
        }
        return false; // a writer is in the open submission: its draws come first
    }
    boost::container::small_vector<vk::BufferCopy, 16> copies;
    u64 total = 0;
    for (const auto& [s, e] : ranges) {
        copies.push_back({.srcOffset = s - arena_base, .dstOffset = total, .size = e - s});
        total += (e - s + 63) & ~63ull;
    }
    if (total > StagingBytes) {
        fast_lock.unlock();
        release_slot();
        readback_timing.fb_too_large.fetch_add(1, std::memory_order_relaxed);
        fast_rb_fallback.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    // Take the ranges, as RecordReadback does: the guest gets the GPU's bytes.
    {
        std::scoped_lock ranges_lock{gpu_ranges_mutex};
        for (const auto& [s, e] : ranges) {
            g_gpu_unmark_gen.fetch_add(1, std::memory_order_release), gpu_modified_ranges.Subtract(s, e - s);
            DropSnapshots(s, e - s);
            beside_dirty.Subtract(s, e - s);
        }
    }

    // Register this fast readback in in_flight_readbacks so other readers join it
    auto in_flight = std::make_shared<InFlightReadback>();
    in_flight->arena = arena;
    in_flight->start = window_start;
    in_flight->end = window_end;
    in_flight->fast = true;
    in_flight->applied.store(false, std::memory_order_relaxed);
    {
        std::scoped_lock in_flight_lk{in_flight_mutex};
        in_flight_readbacks.push_back(in_flight);
    }

    fast_lock.unlock();

    (void)slot.cmdbuf.reset();
    (void)slot.cmdbuf.begin(vk::CommandBufferBeginInfo{
        .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
    });
    slot.cmdbuf.copyBuffer(arena->Handle(), slot.staging->Handle(), static_cast<u32>(copies.size()),
                           copies.data());
    const vk::MemoryBarrier to_host = {
        .srcAccessMask = vk::AccessFlagBits::eTransferWrite,
        .dstAccessMask = vk::AccessFlagBits::eHostRead,
    };
    slot.cmdbuf.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
                                {}, to_host, {}, {});
    (void)slot.cmdbuf.end();

    const vk::Semaphore timeline = scheduler.GetWorkSemaphore()->Handle();
    const vk::PipelineStageFlags wait_stage = vk::PipelineStageFlagBits::eTransfer;
    const vk::TimelineSemaphoreSubmitInfo timeline_info = {
        .waitSemaphoreValueCount = 1,
        .pWaitSemaphoreValues = &wait_tick,
    };
    const vk::SubmitInfo submit = {
        .pNext = &timeline_info,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &timeline,
        .pWaitDstStageMask = &wait_stage,
        .commandBufferCount = 1,
        .pCommandBuffers = &slot.cmdbuf,
    };
    // orbisport: never wait on a tick the recording thread has not submitted yet (see
    // Scheduler::SubmittedTick): the copy goes in once the writer's submission has.
    scheduler.WaitSubmittedTick(wait_tick);
    vk::Result result;
    {
        std::scoped_lock queue_lock{readback_queue_mutex};
        result = queue.submit(submit, slot.fence);
    }

    const auto restore = [&] {
        std::scoped_lock ranges_lock{gpu_ranges_mutex};
        for (const auto& [s, e] : ranges) {
            gpu_modified_ranges.Add(s, e - s);
            WatchGpuAdd("fast readback restore", s, e - s, 0);
        }
    };
    const auto unregister_inflight = [&] {
        {
            std::scoped_lock in_flight_lk{in_flight_mutex};
            std::erase(in_flight_readbacks, in_flight);
        }
        in_flight->applied.store(true, std::memory_order_release);
        in_flight->applied.notify_all();
        RunChainedLabel(*in_flight);
    };

    if (result != vk::Result::eSuccess) {
        restore();
        unregister_inflight();
        release_slot();
        readback_timing.fb_submit.fetch_add(1, std::memory_order_relaxed);
        fast_rb_fallback.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const auto t1 = Clock::now();
    const vk::Device device = instance.GetDevice();
    u64 lane_ahead = 0;
    auto t_prev = t1;
    if (LaneDiagEnabled()) {
        auto* sem = scheduler.GetWorkSemaphore();
        sem->Refresh();
        const u64 known = sem->KnownGpuTick();
        lane_ahead = wait_tick > known ? wait_tick - known : 0;
        if (wait_tick > 1 && wait_tick - 1 > known) {
            sem->Wait(wait_tick - 1); // the queue ahead of the writer's submission
        }
        t_prev = Clock::now();
    }
    (void)device.waitForFences(slot.fence, true, ~0ull);
    (void)device.resetFences(slot.fence);
    const auto t2 = Clock::now();
    if (LaneDiagEnabled()) {
        const auto submitted = scheduler.GetTickSubmitTime(wait_tick);
        const double age = submitted != Clock::time_point{} && submitted < t0
                               ? std::chrono::duration<double, std::milli>(t0 - submitted).count()
                               : 0.0;
        NoteLane(lane_ahead, std::chrono::duration<double, std::milli>(t_prev - t0).count(),
                 std::chrono::duration<double, std::milli>(t2 - t_prev).count(), age);
    }

    // The GPU wrote these ranges again meanwhile: the copy is old. Back to the usual path.
    bool stale = false;
    {
        std::scoped_lock ranges_lock{gpu_ranges_mutex};
        for (const auto& [s, e] : ranges) {
            gpu_modified_ranges.ForEachInRange(s, e - s, [&](VAddr, VAddr) { stale = true; });
        }
    }
    if (stale) {
        restore();
        unregister_inflight();
        release_slot();
        fast_rb_fallback.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    slot.staging->Invalidate(0, total);
    OrbisWriteLog::PathScope trace_path{OrbisWriteLog::Path::FastReadback};
    for (const auto& copy : copies) {
        memory->TryWriteBacking(std::bit_cast<u8*>(arena_base + copy.srcOffset),
                                slot.staging->mapped_data.data() + copy.dstOffset, copy.size);
    }
    memory_tracker->UnmarkRegionAsGpuModified(window_start, window_end - window_start);
    NoteGuestWrite(window_start, window_end - window_start, EpochSource::Readback);

    unregister_inflight();
    release_slot();

    fast_rb_done.fetch_add(1, std::memory_order_relaxed);
    if (ReadbackTimingEnabled()) {
        NoteReadbackTiming(false, Clock::duration{}, t1 - t0, t2 - t1, Clock::now() - t2, is_write);
    }
    return true;
}

void BufferCache::WaitReadbackCopy(const InFlightReadback& readback) {
    const auto start_wait = std::chrono::steady_clock::now();
    bool logged_safety_net = false;

    if (readback.on_readback_queue) {
        const auto res = instance.GetDevice().waitForFences(readback.slot.fence, true, 2'000'000'000ull);
        if (res == vk::Result::eTimeout) {
            auto owner = liverpool && liverpool->GetRasterizer() ? liverpool->GetRasterizer()->GetRecordingOwner() : Vulkan::Rasterizer::RecordingOwner{"unknown", 0};
            std::printf("GPU: readback wait exceeded 2 s: tick %llu, current %llu, submitted %llu, recording owner %s (tid %u)\n",
                        (unsigned long long)readback.tick,
                        (unsigned long long)scheduler.CurrentTick(),
                        (unsigned long long)scheduler.SubmittedTick(),
                        owner.name, owner.tid);
            std::fflush(stdout);
            (void)instance.GetDevice().waitForFences(readback.slot.fence, true, ~0ull);
        }
    } else {
        if (scheduler.SubmittedTick() < readback.tick) {
            readback_timing.needed_flush.fetch_add(1, std::memory_order_relaxed);
            auto* rasterizer = liverpool ? liverpool->GetRasterizer() : nullptr;
            const bool is_recording_thread = rasterizer &&
                (rasterizer->UseDrawPipe() ? Vulkan::DrawPipe::OnStageB() : rasterizer->OnStageA());
            if (is_recording_thread) {
                rasterizer->FlushDeferred();
            } else if (liverpool && rasterizer) {
                liverpool->SendOrderedCommand<false>([rasterizer] { rasterizer->FlushDeferred(); });
            }
        }

        while (scheduler.SubmittedTick() < readback.tick) {
            const auto now = std::chrono::steady_clock::now();
            if (!logged_safety_net && now - start_wait >= std::chrono::seconds(2)) {
                logged_safety_net = true;
                auto owner = liverpool && liverpool->GetRasterizer() ? liverpool->GetRasterizer()->GetRecordingOwner() : Vulkan::Rasterizer::RecordingOwner{"unknown", 0};
                std::printf("GPU: readback wait exceeded 2 s: tick %llu, current %llu, submitted %llu, recording owner %s (tid %u)\n",
                            (unsigned long long)readback.tick,
                            (unsigned long long)scheduler.CurrentTick(),
                            (unsigned long long)scheduler.SubmittedTick(),
                            owner.name, owner.tid);
                std::fflush(stdout);
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }

        if (!logged_safety_net) {
            const auto elapsed = std::chrono::steady_clock::now() - start_wait;
            constexpr auto timeout_2s = std::chrono::seconds(2);
            if (elapsed < timeout_2s) {
                const u64 remaining_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(timeout_2s - elapsed).count();
                if (!scheduler.GetWorkSemaphore()->WaitFor(readback.tick, remaining_ns)) {
                    logged_safety_net = true;
                    auto owner = liverpool && liverpool->GetRasterizer() ? liverpool->GetRasterizer()->GetRecordingOwner() : Vulkan::Rasterizer::RecordingOwner{"unknown", 0};
                    std::printf("GPU: readback wait exceeded 2 s: tick %llu, current %llu, submitted %llu, recording owner %s (tid %u)\n",
                                (unsigned long long)readback.tick,
                                (unsigned long long)scheduler.CurrentTick(),
                                (unsigned long long)scheduler.SubmittedTick(),
                                owner.name, owner.tid);
                    std::fflush(stdout);
                }
            }
        }

        scheduler.GetWorkSemaphore()->Wait(readback.tick);
    }

    if (readback.t_gpu_done.time_since_epoch().count() == 0) {
        readback.t_gpu_done = std::chrono::steady_clock::now();
    }
}

BufferCache::InFlightReadback::~InFlightReadback() {
    if (owner && slot.cmdbuf) {
        std::scoped_lock lock{owner->readback_slots_mutex};
        owner->free_readback_slots.push_back(slot);
    }
}

bool BufferCache::TryDirectApplyReadback(InFlightReadback& readback, bool prefetch, VAddr device_addr,
                                         u64 size, bool is_write) {
    if (readback.label_addr != 0 || readback.on_applied) {
        return false;
    }
    if (readback.applied.load(std::memory_order_acquire)) {
        return true;
    }
    if (readback.fast) {
        readback.applied.wait(false, std::memory_order_acquire);
        return true;
    }
    if (readback.applying.exchange(true, std::memory_order_acq_rel)) {
        readback.applied.wait(false, std::memory_order_acquire);
        return true;
    }
    const VAddr arena_base = readback.arena ? readback.arena->cpu_addr : 0;
    bool stale = false;
    if (readback.arena) {
        std::scoped_lock ranges_lock{gpu_ranges_mutex};
        if (prefetch && ReadbackPrefetchMode() < 3 && !readback.exact_ranges) {
            gpu_modified_ranges.ForEachInRange(readback.start, readback.end - readback.start,
                                               [&](VAddr, VAddr) { stale = true; });
        } else {
            for (const auto& copy : readback.copies) {
                gpu_modified_ranges.ForEachInRange(arena_base + copy.srcOffset, copy.size,
                                                   [&](VAddr, VAddr) { stale = true; });
            }
        }
    }
    if (stale) {
        readback.applying.store(false, std::memory_order_release);
        return false;
    }
    memwatch_copy_to_cpu(readback.start, readback.end - readback.start);
    OrbisWriteLog::PathScope trace_path{
        prefetch ? OrbisWriteLog::Path::PrefetchReadback : OrbisWriteLog::Path::ApplyReadback,
        readback.tick};
    readback.staging.Invalidate();
    if (!readback.arena) {
        memory->TryWriteBacking(std::bit_cast<u8*>(readback.start), readback.staging.mapped,
                                readback.end - readback.start);
    } else {
        for (const auto& copy : readback.copies) {
            const u64 dst_addr = arena_base + copy.srcOffset;
            memory->TryWriteBacking(
                std::bit_cast<u8*>(dst_addr),
                readback.staging.mapped + (copy.dstOffset - readback.staging.offset), copy.size);
        }
    }
    if (!readback.arena) {
        NoteGuestWrite(readback.start, readback.end - readback.start, EpochSource::Readback);
    } else if ((ReadbackPrefetchMode() == 3 && prefetch) || readback.exact_ranges) {
        std::vector<VAddr> pages;
        for (const auto& copy : readback.copies) {
            const VAddr c_start = Common::AlignDown(arena_base + copy.srcOffset, 4096);
            const VAddr c_end = Common::AlignUp(arena_base + copy.srcOffset + copy.size, 4096);
            for (VAddr p = c_start; p < c_end; p += 4096) {
                pages.push_back(p);
            }
        }
        std::sort(pages.begin(), pages.end());
        pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
        for (VAddr page : pages) {
            bool touched = false;
            {
                std::scoped_lock ranges_lock{gpu_ranges_mutex};
                touched = gpu_modified_ranges.Intersects(page, 4096);
            }
            if (!touched) {
                memory_tracker->UnmarkRegionAsGpuModified(page, 4096);
                NoteGuestWrite(page, 4096, EpochSource::Readback);
            }
        }
    } else {
        memory_tracker->UnmarkRegionAsGpuModified(readback.start, readback.end - readback.start);
        NoteGuestWrite(readback.start, readback.end - readback.start, EpochSource::Readback);
    }
    if (!prefetch && is_write) {
        memory_tracker->MarkRegionAsCpuModified(device_addr, size);
    }
    if (prefetch) {
        pf_applied.fetch_add(1, std::memory_order_relaxed);
    }
    // FreeDeferred touches large_caches without a lock: hand off asynchronously to the recording thread.
    liverpool->SendOrderedCommand<false>(
        [this, staging = readback.staging] { staging_pool.FreeDeferred(staging); });
    {
        std::scoped_lock lock{in_flight_mutex};
        std::erase_if(in_flight_readbacks, [&](const auto& r) { return r.get() == &readback; });
    }
    readback.applied.store(true, std::memory_order_release);
    readback.applied.notify_all();
        RunChainedLabel(readback);
    return true;
}

void BufferCache::ApplyReadback(InFlightReadback& readback, bool prefetch) {
    if (readback.applied.load(std::memory_order_acquire)) {
        return;
    }
    if (readback.fast) {
        // Not ours to apply (no copy or staging here): wait for the fast reader's thread.
        readback.applied.wait(false, std::memory_order_acquire);
        return;
    }
    if (readback.applying.exchange(true, std::memory_order_acq_rel)) {
        readback.applied.wait(false, std::memory_order_acquire);
        return;
    }
    memwatch_copy_to_cpu(readback.start, readback.end - readback.start);   // ORBIS_MEMWATCH
    if (readback.label_addr != 0) {
        uint64_t cur_label = 0;
        uint64_t cur_target = 0;
        bool ok1 = memory && memory->TryReadBacking(reinterpret_cast<void*>(readback.label_addr), &cur_label, sizeof(uint64_t));
        bool ok2 = memory && memory->TryReadBacking(reinterpret_cast<void*>(readback.label_addr - 8), &cur_target, sizeof(uint64_t));
        if (!ok1 || !ok2 || cur_label != readback.label_seq - 1 || cur_target != readback.label_seq) {
            if (readback.is_texture) {
                AmdGpu::GetLabelReadbackStats().texture_stale_skipped.fetch_add(1, std::memory_order_relaxed);
                AmdGpu::GetLabelReadbackStats().total_texture_stale_skipped.fetch_add(1, std::memory_order_relaxed);
            } else {
                AmdGpu::GetLabelReadbackStats().linear_stale_skipped.fetch_add(1, std::memory_order_relaxed);
                AmdGpu::GetLabelReadbackStats().total_linear_stale_skipped.fetch_add(1, std::memory_order_relaxed);
            }
            AmdGpu::GetLabelReadbackStats().stale_skipped.fetch_add(1, std::memory_order_relaxed);
            AmdGpu::GetLabelReadbackStats().total_stale_skipped.fetch_add(1, std::memory_order_relaxed);
            AmdGpu::GetLabelReadbackStats().gated_held.fetch_sub(1, std::memory_order_relaxed);

            const auto now = std::chrono::steady_clock::now();
            double ms_since_eop = 0.0;
            if (readback.t_eop.time_since_epoch().count() != 0) {
                ms_since_eop = std::chrono::duration<double, std::milli>(now - readback.t_eop).count();
            }

            static std::atomic<uint32_t> s_stale_logged{0};
            uint32_t count = s_stale_logged.fetch_add(1, std::memory_order_relaxed);
            if (count < 20) {
                std::printf("Stale readback skip [#%u]: kind=%s dst=0x%llx seq=%llu "
                            "found label=0x%llx (expected 0x%llx) target=0x%llx (expected 0x%llx) (ok1=%d, ok2=%d) "
                            "+%.2f ms since EOP\n",
                            count + 1,
                            readback.is_texture ? "texture" : "linear",
                            (unsigned long long)readback.start,
                            (unsigned long long)readback.label_seq,
                            (unsigned long long)cur_label, (unsigned long long)(readback.label_seq - 1),
                            (unsigned long long)cur_target, (unsigned long long)readback.label_seq,
                            (int)ok1, (int)ok2,
                            ms_since_eop);
                std::fflush(stdout);
            }

            staging_pool.FreeDeferred(readback.staging);
            {
                std::scoped_lock lock{in_flight_mutex};
                std::erase_if(in_flight_readbacks, [&](const auto& r) { return r.get() == &readback; });
            }
            readback.applied.store(true, std::memory_order_release);
            readback.applied.notify_all();
        RunChainedLabel(readback);
            return;
        }
    }
    const VAddr arena_base = readback.arena ? readback.arena->cpu_addr : 0;
    // The GPU wrote some of these ranges again after the copy was recorded: the copy is old.
    // orbisport: a prefetch may be applied a while after it was recorded: anything the GPU wrote
    // in its window since makes it stale (the window's tracking is lifted below).
    bool stale = false;
    if (readback.arena) {
        std::scoped_lock ranges_lock{gpu_ranges_mutex};
        if (prefetch && ReadbackPrefetchMode() < 3 && !readback.exact_ranges) {
            gpu_modified_ranges.ForEachInRange(readback.start, readback.end - readback.start,
                                               [&](VAddr, VAddr) { stale = true; });
        } else {
            for (const auto& copy : readback.copies) {
                gpu_modified_ranges.ForEachInRange(arena_base + copy.srcOffset, copy.size,
                                                   [&](VAddr, VAddr) { stale = true; });
            }
        }
    }
    if (stale && prefetch && !readback.on_applied) {
        // Dropped: the ranges are GPU-modified again (their pages stay protected), and the next
        // read faults into an ordinary readback. No synchronous download on this thread.
        pf_stale.fetch_add(1, std::memory_order_relaxed);
        {
            std::scoped_lock ranges_lock{gpu_ranges_mutex};
            for (const auto& copy : readback.copies) {
                gpu_modified_ranges.Add(arena_base + copy.srcOffset, copy.size);
                WatchGpuAdd("stale prefetch dropped", arena_base + copy.srcOffset, copy.size, 0);
            }
        }
        staging_pool.FreeDeferred(readback.staging);
        {
            std::scoped_lock lock{in_flight_mutex};
            std::erase_if(in_flight_readbacks, [&](const auto& r) { return r.get() == &readback; });
        }
        readback.applied.store(true, std::memory_order_release);
        readback.applied.notify_all();
        RunChainedLabel(readback);
        return;
    }
    if (prefetch) {
        pf_applied.fetch_add(1, std::memory_order_relaxed);
    }
    // orbisport: ORBIS_GUEST_WRITE_TRACE (the stale branch's DownloadMemory nests inside this).
    OrbisWriteLog::PathScope trace_path{
        readback.label_addr != 0 ? OrbisWriteLog::Path::LabelReadback
        : prefetch               ? OrbisWriteLog::Path::PrefetchReadback
                                 : OrbisWriteLog::Path::ApplyReadback,
        readback.tick};
    if (!stale) {
        readback.staging.Invalidate();
        uint64_t min_written = UINT64_MAX;
        uint64_t max_written = 0;
        uint64_t sum_bytes = 0;
        if (!readback.arena) {
            const uint64_t dst_addr = readback.start;
            const uint64_t copy_size = readback.end - readback.start;
            memory->TryWriteBacking(std::bit_cast<u8*>(dst_addr),
                                    readback.staging.mapped,
                                    copy_size);
            min_written = dst_addr;
            max_written = dst_addr + copy_size;
            sum_bytes = copy_size;
        } else {
            for (const auto& copy : readback.copies) {
                const uint64_t dst_addr = arena_base + copy.srcOffset;
                memory->TryWriteBacking(std::bit_cast<u8*>(dst_addr),
                                        readback.staging.mapped + (copy.dstOffset - readback.staging.offset),
                                        copy.size);
                if (dst_addr < min_written) min_written = dst_addr;
                if (dst_addr + copy.size > max_written) max_written = dst_addr + copy.size;
                sum_bytes += copy.size;
            }
        }
        if (readback.label_addr != 0 && min_written < max_written) {
            AmdGpu::GetLabelReadbackStats().data_bytes_written_5s.fetch_add(sum_bytes, std::memory_order_relaxed);
            AmdGpu::GetLabelReadbackStats().total_data_bytes_written.fetch_add(sum_bytes, std::memory_order_relaxed);
            const auto now = std::chrono::steady_clock::now();
            double ms_since_eop = 0.0;
            if (readback.t_eop.time_since_epoch().count() != 0) {
                ms_since_eop = std::chrono::duration<double, std::milli>(now - readback.t_eop).count();
            }
            AmdGpu::GatedWriteRecord rec;
            rec.kind = AmdGpu::GatedWriteKind::Data;
            rec.guest_start = min_written;
            rec.guest_end = max_written;
            rec.label_value = 0;
            rec.seq = readback.label_seq;
            rec.time_since_eop_ms = ms_since_eop;
            rec.thread_id = AmdGpu::GetCurrentThreadIdCompat();
            AmdGpu::GetCurrentThreadNameCompat(rec.thread_name, sizeof(rec.thread_name));
            AmdGpu::GetLabelGatedWriteRing().Record(rec);
        }
        if (!readback.arena) {
            NoteGuestWrite(readback.start, readback.end - readback.start, EpochSource::Readback);
        } else if ((ReadbackPrefetchMode() == 3 && prefetch) || readback.exact_ranges) {
            std::vector<VAddr> pages;
            for (const auto& copy : readback.copies) {
                const VAddr c_start = Common::AlignDown(arena_base + copy.srcOffset, 4096);
                const VAddr c_end = Common::AlignUp(arena_base + copy.srcOffset + copy.size, 4096);
                for (VAddr p = c_start; p < c_end; p += 4096) {
                    pages.push_back(p);
                }
            }
            std::sort(pages.begin(), pages.end());
            pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
            std::scoped_lock ranges_lock{gpu_ranges_mutex};
            for (VAddr page : pages) {
                if (!gpu_modified_ranges.Intersects(page, 4096)) {
                    memory_tracker->UnmarkRegionAsGpuModified(page, 4096);
                    NoteGuestWrite(page, 4096, EpochSource::Readback);
                }
            }
        } else {
            memory_tracker->UnmarkRegionAsGpuModified(readback.start, readback.end - readback.start);
            NoteGuestWrite(readback.start, readback.end - readback.start, EpochSource::Readback);
        }
    } else {
        // The old way: the ranges go back to the GPU-modified set and the window is downloaded
        // now, with whatever the GPU wrote since (waits for the GPU).
        {
            std::scoped_lock ranges_lock{gpu_ranges_mutex};
            for (const auto& copy : readback.copies) {
                gpu_modified_ranges.Add(arena_base + copy.srcOffset, copy.size);
                WatchGpuAdd("readback re-download", arena_base + copy.srcOffset, copy.size, 0);
            }
            NoteGuestWrite(readback.start, readback.end - readback.start, EpochSource::Readback);
        }
        DownloadMemory(readback.arena, readback.start, readback.end - readback.start);
        if (readback.label_addr != 0 && readback.start < readback.end) {
            const uint64_t sum_bytes = readback.end - readback.start;
            AmdGpu::GetLabelReadbackStats().data_bytes_written_5s.fetch_add(sum_bytes, std::memory_order_relaxed);
            AmdGpu::GetLabelReadbackStats().total_data_bytes_written.fetch_add(sum_bytes, std::memory_order_relaxed);
            const auto now = std::chrono::steady_clock::now();
            double ms_since_eop = 0.0;
            if (readback.t_eop.time_since_epoch().count() != 0) {
                ms_since_eop = std::chrono::duration<double, std::milli>(now - readback.t_eop).count();
            }
            AmdGpu::GatedWriteRecord rec;
            rec.kind = AmdGpu::GatedWriteKind::Data;
            rec.guest_start = readback.start;
            rec.guest_end = readback.end;
            rec.label_value = 0;
            rec.seq = readback.label_seq;
            rec.time_since_eop_ms = ms_since_eop;
            rec.thread_id = AmdGpu::GetCurrentThreadIdCompat();
            AmdGpu::GetCurrentThreadNameCompat(rec.thread_name, sizeof(rec.thread_name));
            AmdGpu::GetLabelGatedWriteRing().Record(rec);
        }
    }
    staging_pool.FreeDeferred(readback.staging);
    {
        std::scoped_lock lock{in_flight_mutex};
        std::erase_if(in_flight_readbacks, [&](const auto& r) { return r.get() == &readback; });
    }
    readback.applied.store(true, std::memory_order_release);
    readback.applied.notify_all();
        RunChainedLabel(readback);
    NoteGuestWrite(readback.start, readback.end - readback.start, EpochSource::Readback);

    if (readback.is_texture && readback.t_eop.time_since_epoch().count() != 0) {
        const auto t_applied = std::chrono::steady_clock::now();
        if (readback.t_gpu_done.time_since_epoch().count() == 0) {
            readback.t_gpu_done = t_applied;
        }
        auto t_sub = scheduler.GetTickSubmitTime(readback.tick);
        if (t_sub.time_since_epoch().count() == 0) {
            t_sub = scheduler.GetTickSubmitTime(readback.tick + 1);
        }
        if (t_sub.time_since_epoch().count() == 0 || t_sub < readback.t_copy_recorded) {
            t_sub = readback.t_copy_recorded;
        }
        if (t_sub > readback.t_gpu_done) {
            t_sub = readback.t_gpu_done;
        }

        AmdGpu::TextureDelaySample sample;
        sample.dst = readback.start;
        sample.seq = readback.label_seq;
        sample.total_ms = std::chrono::duration<double, std::milli>(t_applied - readback.t_eop).count();
        sample.eop_to_recorded_ms = std::chrono::duration<double, std::milli>(readback.t_copy_recorded - readback.t_eop).count();
        sample.recorded_to_submitted_ms = std::chrono::duration<double, std::milli>(t_sub - readback.t_copy_recorded).count();
        sample.submitted_to_gpu_ms = std::chrono::duration<double, std::milli>(readback.t_gpu_done - t_sub).count();
        sample.gpu_to_applied_ms = std::chrono::duration<double, std::milli>(t_applied - readback.t_gpu_done).count();
        AmdGpu::GetLabelReadbackStats().RecordTextureDelay(sample);
    }

    if (readback.on_applied) {
        readback.on_applied();
    }
}

/// ORBIS_READBACK_PREFETCH: 0 off; 1 (default) the 512 KiB windows the game read from;
/// 2 also small writes by the producers / of the sizes the game read (moving addresses);
/// 3 batched prefetch of small writes in hot 2 MiB regions at submission close (no extra flush).
u32 BufferCache::ReadbackPrefetchMode() {
    static const u32 mode = [] {
        const char* env = std::getenv("ORBIS_READBACK_PREFETCH");
        const u32 value = env ? std::min<u32>(static_cast<u32>(std::strtoul(env, nullptr, 10)), 3u) : 1u;
        std::printf("GPU: readback prefetch %s (ORBIS_READBACK_PREFETCH=%u: 0 off, 1 windows the game "
                    "read from, 2 small producers, 3 batched at submit close)\n",
                    value == 0 ? "off" : value == 1 ? "on" : value == 2 ? "producers" : "batched at submit", value);
        return value;
    }();
    return mode;
}

bool BufferCache::ReadbackPrefetchEnabled() {
    return ReadbackPrefetchMode() != 0;
}

void BufferCache::NoteHotReadWindow(VAddr start, VAddr end) {
    if (!ReadbackPrefetchEnabled()) {
        return;
    }
    for (auto& w : hot_windows) {
        if (w.start == start) {
            w.end = std::max(w.end, end);
            return;
        }
    }
    constexpr size_t MaxHotWindows = 32;
    if (hot_windows.size() >= MaxHotWindows) {
        hot_windows.erase(hot_windows.begin()); // oldest first
    }
    hot_windows.push_back({start, end});
}

void BufferCache::NoteHotRegion(VAddr addr) {
    if (ReadbackPrefetchMode() < 3) {
        return;
    }
    const VAddr base = Common::AlignDown(addr, 2ULL * 1024 * 1024);
    std::scoped_lock lock{hot_regions_mutex};
    for (auto& r : hot_regions) {
        if (r.base == base) {
            r.age = 120;
            return;
        }
    }
    constexpr size_t MaxHotRegions = 16;
    if (hot_regions.size() >= MaxHotRegions) {
        auto oldest = std::min_element(hot_regions.begin(), hot_regions.end(),
                                       [](const HotRegion& a, const HotRegion& b) { return a.age < b.age; });
        if (oldest != hot_regions.end()) {
            hot_regions.erase(oldest);
        }
    }
    hot_regions.push_back({base, 120});
}

void BufferCache::NoteSmallGpuWrite(VAddr addr, u64 size) {
    const u32 mode = ReadbackPrefetchMode();
    if (mode < 2) {
        return;
    }
    if (mode == 3) {
        if (size > 256) {
            return;
        }
        bool hot = false;
        {
            std::scoped_lock lock{hot_regions_mutex};
            const VAddr base = Common::AlignDown(addr, 2ULL * 1024 * 1024);
            for (const auto& r : hot_regions) {
                if (r.base == base) {
                    hot = true;
                    break;
                }
            }
        }
        if (!hot) {
            return;
        }
        {
            std::scoped_lock lock{prefetch_ranges_mutex};
            if (prefetch_ranges.size() < 4096) {
                prefetch_ranges.push_back({addr, addr + size});
                prefetch_pending.fetch_add(1, std::memory_order_release);
            }
        }
        return;
    }
    const u64 producer = trace_shader;
    small_writes[small_writes_next++ % small_writes.size()] = {addr, static_cast<u32>(size), producer};
    bool hot = false;
    for (const u64 p : hot_producers) {
        hot |= p == producer;
    }
    for (const u32 s : hot_sizes) {
        hot |= s == size;
    }
    if (!hot) {
        return;
    }
    constexpr u64 Page = 4096;
    {
        std::scoped_lock lock{prefetch_ranges_mutex};
        if (prefetch_ranges.size() < 4096) {
            prefetch_ranges.push_back({Common::AlignDown(addr, Page), Common::AlignUp(addr + size, Page)});
            prefetch_pending.fetch_add(1, std::memory_order_release);
        }
    }
}

void BufferCache::NoteHotProducer(VAddr addr) {
    if (ReadbackPrefetchMode() < 2) {
        return;
    }
    const u32 count = std::min<u32>(small_writes_next, small_writes.size());
    for (u32 i = 1; i <= count; ++i) {
        const auto& w = small_writes[(small_writes_next - i) % small_writes.size()];
        if (addr >= w.addr && addr < w.addr + w.size) {
            const bool new_producer =
                std::find(hot_producers.begin(), hot_producers.end(), w.producer) == hot_producers.end();
            const bool new_size = std::find(hot_sizes.begin(), hot_sizes.end(), w.size) == hot_sizes.end();
            if (new_producer) {
                if (hot_producers.size() >= 16) {
                    hot_producers.erase(hot_producers.begin());
                }
                hot_producers.push_back(w.producer);
            }
            if (new_size) {
                if (hot_sizes.size() >= 8) {
                    hot_sizes.erase(hot_sizes.begin());
                }
                hot_sizes.push_back(w.size);
            }
            if (new_producer || new_size) {
                std::printf("GPU: readback prefetch learned producer %016llx / size %u (read at 0x%llx, "
                            "GPU write at 0x%llx)\n",
                            (unsigned long long)w.producer, w.size, (unsigned long long)addr,
                            (unsigned long long)w.addr);
                std::fflush(stdout);
            }
            return;
        }
    }
}

bool BufferCache::PrefetchCopyDone(const InFlightReadback& readback) const {
    if (readback.on_readback_queue) {
        return instance.GetDevice().getFenceStatus(readback.slot.fence) == vk::Result::eSuccess;
    }
    return scheduler.IsFree(readback.tick);
}

void BufferCache::IssueReadbackPrefetches(bool frame_end) {
    if (!ReadbackPrefetchEnabled()) {
        return;
    }
    const u32 mode = ReadbackPrefetchMode();
    if (mode == 3) {
        if (frame_end) {
            std::scoped_lock lock{hot_regions_mutex};
            std::erase_if(hot_regions, [](HotRegion& r) {
                if (r.age == 0) return true;
                --r.age;
                return false;
            });
        }
        std::vector<HotWindow> ranges;
        {
            std::scoped_lock lock{prefetch_ranges_mutex};
            ranges = std::move(prefetch_ranges);
            prefetch_ranges.clear();
            prefetch_pending.store(0, std::memory_order_release);
        }
        if (frame_end && !hot_windows.empty()) {
            for (const auto& hw : hot_windows) {
                ranges.push_back(hw);
            }
        }
        if (!ranges.empty()) {
            std::sort(ranges.begin(), ranges.end(), [](const HotWindow& a, const HotWindow& b) {
                return a.start < b.start;
            });
            std::vector<HotWindow> merged;
            for (const auto& r : ranges) {
                if (!merged.empty() && merged.back().end >= r.start) {
                    merged.back().end = std::max(merged.back().end, r.end);
                } else {
                    merged.push_back(r);
                }
            }
            std::unordered_map<const Buffer*, std::vector<HotWindow>> arena_groups;
            for (const auto& r : merged) {
                const u64 first_block = r.start >> block_shift;
                const u64 last_block = (r.end - 1) >> block_shift;
                const auto* arena = GetArena(first_block, last_block);
                if (!arena || arena->cpu_addr > r.start || arena->cpu_addr + arena->size_bytes < r.end) {
                    continue;
                }
                arena_groups[arena].push_back(r);
            }
            // orbisport review 2026-10-31: the submission just closed. Callers run right after
            // Flush / FlushDeferred, which move CurrentTick() to the next, still-open submission:
            // waiting on CurrentTick() itself copied a submission late, and a reader joined to it
            // could block on work only the game can trigger. Closed ticks only, as RecordReadback.
            const u64 current_tick = scheduler.CurrentTick();
            if (current_tick <= 1) {
                return;
            }
            const u64 wait_tick = current_tick - 1;
            for (auto& [arena, group_ranges] : arena_groups) {
                std::vector<HotWindow> valid_ranges;
                for (const auto& r : group_ranges) {
                    if (memory_tracker->IsRegionGpuModified(r.start, r.end - r.start) &&
                        !OverlappingReadback(r.start, r.end)) {
                        valid_ranges.push_back(r);
                    }
                }
                if (valid_ranges.empty()) {
                    continue;
                }
                {
                    std::scoped_lock ranges_lock{gpu_ranges_mutex};
                    for (const auto& r : valid_ranges) {
                        g_gpu_unmark_gen.fetch_add(1, std::memory_order_release), gpu_modified_ranges.Subtract(r.start, r.end - r.start);
                        DropSnapshots(r.start, r.end - r.start);
                        beside_dirty.Subtract(r.start, r.end - r.start);
                    }
                }
                u64 total_staging_bytes = 0;
                for (const auto& r : valid_ranges) {
                    constexpr u64 align = 64ULL;
                    total_staging_bytes += (r.end - r.start + align - 1) & ~(align - 1ULL);
                }
                auto readback = std::make_shared<InFlightReadback>();
                readback->staging = staging_pool.Request(total_staging_bytes, VideoCore::MemoryType::HostCached, 0, true);
                u64 cur_offset = readback->staging.offset;
                for (const auto& r : valid_ranges) {
                    readback->copies.push_back(vk::BufferCopy{
                        .srcOffset = r.start - arena->cpu_addr,
                        .dstOffset = cur_offset,
                        .size = r.end - r.start,
                    });
                    constexpr u64 align = 64ULL;
                    cur_offset += (r.end - r.start + align - 1) & ~(align - 1ULL);
                }
                readback->arena = arena;
                readback->start = valid_ranges.front().start;
                readback->end = valid_ranges.back().end;
                readback->owner = this;
                readback->prefetch = true;
                if (SubmitOnReadbackQueue(*readback, wait_tick)) {
                    pf_issued.fetch_add(1, std::memory_order_relaxed);
                    {
                        std::scoped_lock lock{prefetch_mutex};
                        prefetches.push_back(readback);
                    }
                    {
                        std::scoped_lock lock{in_flight_mutex};
                        in_flight_readbacks.push_back(readback);
                    }
                } else {
                    {
                        std::scoped_lock ranges_lock{gpu_ranges_mutex};
                        for (const auto& r : valid_ranges) {
                            gpu_modified_ranges.Add(r.start, r.end - r.start);
                            WatchGpuAdd("prefetch not issued", r.start, r.end - r.start, 0);
                        }
                    }
                    staging_pool.FreeDeferred(readback->staging);
                }
            }
        }
        static const bool stats = [] {
            const char* env = std::getenv("ORBIS_FRAME_STATS");
            return env && env[0] == '1';
        }();
        static auto window = std::chrono::steady_clock::now();
        const auto now = std::chrono::steady_clock::now();
        if (stats && now - window >= std::chrono::seconds(5)) {
            window = now;
            std::printf("Readback prefetch (5 s): %llu issued, %llu applied before a read, %llu applied "
                        "by a read that joined, %llu stale; %zu hot regions; fast readbacks %llu, "
                        "fallbacks %llu\n",
                        (unsigned long long)pf_issued.exchange(0), (unsigned long long)pf_applied.exchange(0),
                        (unsigned long long)pf_joined.exchange(0), (unsigned long long)pf_stale.exchange(0),
                        hot_regions.size(), (unsigned long long)fast_rb_done.exchange(0),
                        (unsigned long long)fast_rb_fallback.exchange(0));
            std::fflush(stdout);
        }
        return;
    }
    prefetch_pending.store(0, std::memory_order_release);
    std::vector<HotWindow> windows;
    {
        std::scoped_lock lock{prefetch_ranges_mutex};
        if ((!frame_end || hot_windows.empty()) && prefetch_ranges.empty()) {
            return;
        }
        if (frame_end) {
            windows = hot_windows;
        }
        // This frame's small writes by producers the game reads from, merged.
        std::sort(prefetch_ranges.begin(), prefetch_ranges.end(),
                  [](const HotWindow& a, const HotWindow& b) { return a.start < b.start; });
        for (const auto& r : prefetch_ranges) {
            if (!windows.empty() && windows.back().end >= r.start && windows.back().start <= r.start &&
                windows.back().end - windows.back().start <= 64 * 1024) {
                windows.back().end = std::max(windows.back().end, r.end);
            } else {
                windows.push_back(r);
            }
        }
        prefetch_ranges.clear();
    }
    // The frame's writes are in the open submission: close it once, so every prefetch goes to
    // the readback queue and waits only for its writer (no flush per copy).
    bool flushed = false;
    for (const auto& w : windows) {
        if (!memory_tracker->IsRegionGpuModified(w.start, w.end - w.start) ||
            OverlappingReadback(w.start, w.end)) {
            continue;
        }
        if (!flushed) {
            scheduler.Flush();
            flushed = true;
        }
        const u32 first_block = w.start >> block_shift;
        const u32 last_block = (w.end - 1) >> block_shift;
        const auto* arena = GetArena(first_block, last_block);
        if (!arena || arena->cpu_addr > w.start || arena->cpu_addr + arena->size_bytes < w.end) {
            continue;
        }
        auto readback = RecordReadback(arena, w.start, w.end);
        if (!readback) {
            continue;
        }
        readback->prefetch = true;
        pf_issued.fetch_add(1, std::memory_order_relaxed);
        std::scoped_lock lock{prefetch_mutex};
        prefetches.push_back(std::move(readback));
    }
    static const bool stats = [] {
        const char* env = std::getenv("ORBIS_FRAME_STATS");
        return env && env[0] == '1';
    }();
    static auto window = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (stats && now - window >= std::chrono::seconds(5)) {
        window = now;
        std::printf("Readback prefetch (5 s): %llu issued, %llu applied before a read, %llu applied "
                    "by a read that joined, %llu stale; %zu hot windows; fast readbacks %llu, "
                    "fallbacks %llu\n",
                    (unsigned long long)pf_issued.exchange(0), (unsigned long long)pf_applied.exchange(0),
                    (unsigned long long)pf_joined.exchange(0), (unsigned long long)pf_stale.exchange(0),
                    windows.size(), (unsigned long long)fast_rb_done.exchange(0),
                    (unsigned long long)fast_rb_fallback.exchange(0));
        std::fflush(stdout);
    }
}

bool BufferCache::TakePrefetchApply() {
    if (prefetch_apply_posted.load(std::memory_order_acquire)) {
        return false;
    }
    std::scoped_lock lock{prefetch_mutex};
    for (const auto& p : prefetches) {
        if (!p->applied.load(std::memory_order_acquire) && PrefetchCopyDone(*p)) {
            prefetch_apply_posted.store(true, std::memory_order_release);
            return true;
        }
    }
    return false;
}

void BufferCache::ApplyFinishedPrefetches() {
    std::vector<std::shared_ptr<InFlightReadback>> ready;
    {
        std::scoped_lock lock{prefetch_mutex};
        std::erase_if(prefetches, [&](const auto& p) {
            if (p->applied.load(std::memory_order_acquire)) {
                return true; // applied by a read that joined, or dropped
            }
            if (PrefetchCopyDone(*p)) {
                if (p->t_gpu_done.time_since_epoch().count() == 0) {
                    p->t_gpu_done = std::chrono::steady_clock::now();
                }
                ready.push_back(p);
                return true;
            }
            return false;
        });
        prefetch_apply_posted.store(false, std::memory_order_release);
    }
    for (const auto& p : ready) {
        ApplyReadback(*p, true);
    }
}

std::shared_ptr<BufferCache::InFlightReadback> BufferCache::CreateImageReadback(VAddr start, u64 size, Vulkan::StagingBufferRef staging, u64 tick) {
    auto readback = std::make_shared<InFlightReadback>();
    readback->arena = nullptr;
    readback->start = start;
    readback->end = start + size;
    readback->staging = staging;
    readback->tick = tick;
    readback->owner = this;
    std::scoped_lock lock{in_flight_mutex};
    in_flight_readbacks.push_back(readback);
    return readback;
}

std::shared_ptr<BufferCache::InFlightReadback> BufferCache::RecordReadbackForRange(VAddr start, u64 size) {
    if (size == 0) {
        return nullptr;
    }
    const u64 first_block = start >> block_shift;
    const u64 last_block = (start + size - 1) >> block_shift;
    const auto* arena = GetArena(first_block, last_block);
    if (!arena || arena->cpu_addr > start || arena->cpu_addr + arena->size_bytes < start + size) {
        return nullptr;
    }
    return RecordReadback(arena, start, start + size);
}

void BufferCache::EnqueuePrefetch(std::shared_ptr<InFlightReadback> readback) {
    readback->prefetch = true;
    pf_issued.fetch_add(1, std::memory_order_relaxed);
    std::scoped_lock lock{prefetch_mutex};
    prefetches.push_back(std::move(readback));
}

bool BufferCache::HasPrefetches() const {
    std::scoped_lock lock{prefetch_mutex};
    return !prefetches.empty();
}

u32 BufferCache::SettleGatedReadbacks() {
    std::vector<std::shared_ptr<InFlightReadback>> to_settle;
    {
        std::scoped_lock lock{prefetch_mutex};
        for (const auto& p : prefetches) {
            if (p->on_applied && !p->applied.load(std::memory_order_acquire)) {
                to_settle.push_back(p);
            }
        }
    }
    for (auto& p : to_settle) {
        if (!p->applied.load(std::memory_order_acquire)) {
            WaitReadbackCopy(*p);
            ApplyReadback(*p, true);
        }
    }
    {
        std::scoped_lock lock{prefetch_mutex};
        std::erase_if(prefetches, [](const auto& p) {
            return p->applied.load(std::memory_order_acquire);
        });
        prefetch_apply_posted.store(false, std::memory_order_release);
    }
    return static_cast<u32>(to_settle.size());
}

bool BufferCache::HasGatedReadbacks() const {
    std::scoped_lock lock{prefetch_mutex};
    for (const auto& p : prefetches) {
        if (p->on_applied && !p->applied.load(std::memory_order_acquire)) {
            return true;
        }
    }
    return false;
}

void BufferCache::SettleReadbacks(VAddr start, VAddr end) {
    for (;;) {
        auto readback = OverlappingReadback(start, end);
        if (!readback) {
            return;
        }
        if (readback->fast) {
            // Its own thread copies and applies it; wait for that, then look again.
            readback->applied.wait(false, std::memory_order_acquire);
            continue;
        }
        WaitReadbackCopy(*readback);
        ApplyReadback(*readback);
    }
}

void BufferCache::DownloadMemory(const Buffer* arena, VAddr device_addr, u64 size) {
    boost::container::small_vector<vk::BufferCopy, 1> copies;
    u64 total_size_bytes = 0;
    const VAddr arena_base = arena->cpu_addr;
    memory_tracker->ForEachDownloadRange<false>(device_addr, size, [&](u64 address, u64 size) {
        const auto add_download = [&](VAddr start, VAddr end) {
            if (IsDeadRecycledRange(start, end)) {
                return; // dead (ORBIS_RECYCLE_DROP_READBACK): subtracted below, not copied
            }
            const u64 new_offset = start - arena_base;
            const u64 new_size = end - start;
            memwatch_copy_to_cpu(start, new_size);   // GPU -> guest memory (ORBIS_MEMWATCH)
            copies.push_back(vk::BufferCopy{
                .srcOffset = new_offset,
                .dstOffset = total_size_bytes,
                .size = new_size,
            });
            // Align up to avoid cache conflicts
            constexpr u64 align = 64ULL;
            constexpr u64 mask = ~(align - 1ULL);
            total_size_bytes += (new_size + align - 1) & mask;
        };
        std::scoped_lock ranges_lock{gpu_ranges_mutex};
        gpu_modified_ranges.ForEachInRange(address, size, add_download);
        g_gpu_unmark_gen.fetch_add(1, std::memory_order_release), gpu_modified_ranges.Subtract(address, size);
        DropSnapshots(address, size); // the guest gets the GPU's bytes
        beside_dirty.Subtract(address, size);
    });
    if (total_size_bytes == 0) {
        return;
    }
    const auto download = staging_pool.Request(total_size_bytes, VideoCore::MemoryType::HostCached);
    for (auto& copy : copies) {
        copy.dstOffset += download.offset;
    }
    runtime.CopyBuffer(arena, download.buffer, copies);
    scheduler.Finish();

    download.buffer->Invalidate(download.offset, download.size);
    OrbisWriteLog::PathScope trace_path{OrbisWriteLog::Path::DownloadMemory,
                                          scheduler.CurrentTick()};
    for (const auto& copy : copies) {
        auto* dst_addr = std::bit_cast<u8*>(arena_base + copy.srcOffset);
        memory->TryWriteBacking(dst_addr, download.mapped + (copy.dstOffset - download.offset),
                                copy.size);
    }
    memory_tracker->UnmarkRegionAsGpuModified(device_addr, size);
    NoteGuestWrite(device_addr, size, EpochSource::Download);
}

namespace {
// spartanport: ORBIS_BUFFER_STATS=1 — how buffer bindings reach the GPU, by guest region (256 MiB),
// printed every 5 s: small read-only copies into the stream buffer, arena bindings, and the
// bytes those re-upload after CPU writes. Input for engine-level short paths.
struct BufferStats {
    struct Region {
        u64 stream_count{}, stream_bytes{}, arena_count{}, arena_bytes{}, upload_bytes{};
    };
    std::map<u64, Region> regions;
    /// Hot window: frame of the last binding per 64 KiB block, and the distribution of the
    /// frames between uses (1, 2, 3, 4, 5-8, 9-16, 17+): the ring's reuse distance.
    std::unordered_map<u64, u64> last_use;
    std::array<u64, 7> reuse{};
    std::chrono::steady_clock::time_point window = std::chrono::steady_clock::now();
    u64 calls = 0;
};
/// 256 MiB regions; 1 MiB inside the hot 0x104xxxxxxx window (the engine's frame data).
BufferStats& Stats();
void NoteHotUse(VAddr address, u32 size) {
    if ((address >> 28) != 0x104) {
        return;
    }
    auto& st = Stats();
    const u64 frame = OrbisStats::gpu_frames.load(std::memory_order_relaxed);
    for (u64 block = address >> 16; block <= (address + size - 1) >> 16; ++block) {
        auto [it, inserted] = st.last_use.try_emplace(block, frame);
        if (!inserted && it->second != frame) {
            const u64 d = frame - it->second;
            ++st.reuse[d <= 4 ? d - 1 : d <= 8 ? 4 : d <= 16 ? 5 : 6];
            it->second = frame;
        }
    }
}
u64 RegionKey(VAddr address) {
    return (address >> 28) == 0x104 ? (address >> 20) | (1ull << 40) : address >> 28;
}
bool BufferStatsEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("ORBIS_BUFFER_STATS");
        return value && value[0] == '1';
    }();
    return enabled;
}
BufferStats& Stats() {
    static BufferStats stats;
    return stats;
}
void PrintBufferStats() {
    auto& st = Stats();
    if ((++st.calls & 4095) != 0) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(now - st.window).count();
    if (seconds < 5.0) {
        return;
    }
    std::printf("Buffer stats (%.1f s, per second): region, stream copies/bytes, arena bindings, "
                "re-uploaded bytes\n", seconds);
    std::printf("  hot window reuse distance in frames (1,2,3,4,5-8,9-16,17+): %llu %llu %llu %llu "
                "%llu %llu %llu\n",
                (unsigned long long)st.reuse[0], (unsigned long long)st.reuse[1],
                (unsigned long long)st.reuse[2], (unsigned long long)st.reuse[3],
                (unsigned long long)st.reuse[4], (unsigned long long)st.reuse[5],
                (unsigned long long)st.reuse[6]);
    st.reuse = {};
    for (const auto& [region, r] : st.regions) {
        const u64 base = (region >> 40) ? (region & ((1ull << 40) - 1)) << 20 : region << 28;
        if ((region >> 40) && r.stream_bytes + r.upload_bytes < 1e6 * seconds) {
            continue; // quiet MiB of the hot window
        }
        std::printf("  %#012llx: %8.0f copies %8.2f MB, %8.0f arena %8.2f MB bound, %8.2f MB uploads\n",
                    static_cast<unsigned long long>(base), r.stream_count / seconds,
                    r.stream_bytes / seconds / 1e6, r.arena_count / seconds,
                    r.arena_bytes / seconds / 1e6,
                    r.upload_bytes / seconds / 1e6);
    }
    st.regions.clear();
    st.window = now;
}
} // namespace

namespace {
// orbisport (2026-11-11, measurement only, ORBIS_BIND_MEMO_PROBE=1): how often a read-only
// binding that takes the cache (arena) path repeats with nothing changed since its last lookup,
// and how much time those lookups take: the most a binding memo could save. "Nothing changed":
// same address and size, the range was clean at the end of the last lookup (no CPU-modified or
// GPU-modified page, not Onion), and since then the page write counters, the residency generation
// and the global guest-write epoch are unchanged. No behavior change, but EXPENSIVE: the clean test
// walks every page of the range, and inFamous binds one ~3 GB range (run 130933: ~5.7 instead of
// ~21 FPS). Result there: 17.3-17.7% of read-only cache-path lookups would hit, ~17% of their time
// (~55 of ~320 ms per 5 s): a safe memo would save ~3% of DrawRec, so it was not built.
struct BindMemoProbeEntry {
    VAddr addr = 0;
    u32 size = 0;
    bool clean = false;
    u64 page_sum = 0, residency_gen = 0, epoch = 0;
};
struct BindMemoProbeStats {
    std::atomic<u64> calls{0}, hits{0}, ns_all{0}, ns_hits{0};
};
BindMemoProbeStats bind_memo_probe;

bool BindMemoProbeEnabled() {
    static const bool on = [] {
        const char* env = std::getenv("ORBIS_BIND_MEMO_PROBE");
        const bool enabled = env && env[0] == '1';
        if (enabled) {
            std::printf("GPU: binding memo probe on (ORBIS_BIND_MEMO_PROBE, measurement only)\n");
            std::fflush(stdout);
        }
        return enabled;
    }();
    return on;
}

BindMemoProbeEntry& BindMemoProbeSlot(VAddr addr, u32 size) {
    static thread_local std::array<BindMemoProbeEntry, 8192> table{};
    const u64 h = (addr >> 4) * 0x9E3779B97F4A7C15ull ^ size;
    return table[(h >> 40) & (table.size() - 1)];
}
} // namespace

// Per-thread read-only binding cache (4096 slots).
bool BufferCache::BindCacheEnabled() {
    static const bool on = [] {
        const bool enabled = Common::OptimisedPmFeature("ORBIS_BIND_CACHE");
        std::printf("GPU: binding cache (read-only, same submission) %s (ORBIS_BIND_CACHE)\n",
                    enabled ? "on" : "off");
        std::fflush(stdout);
        return enabled;
    }();
    return on;
}

bool BufferCache::WrittenBindCacheEnabled() {
    static const bool on = [] {
        const bool enabled = Common::OptimisedPmFeature("ORBIS_WRITTEN_BIND_CACHE");
        std::printf("GPU: written-binding repeats within a submission reused %s "
                    "(ORBIS_WRITTEN_BIND_CACHE)\n",
                    enabled ? "on" : "off");
        return enabled;
    }();
    return on;
}

BufferCache::BindCacheEntry& BufferCache::WrittenBindCacheSlot(VAddr addr, u32 size, bool texel) {
    static thread_local std::array<BindCacheEntry, 2048> table{};
    const u64 h = ((addr >> 4) * 0x9E3779B97F4A7C15ull) ^ (u64(size) << 1) ^ u64(texel);
    return table[(h >> 40) & (table.size() - 1)];
}

void BufferCache::NoteWrittenBindCache(bool hit) {
    static thread_local u64 hits = 0, lookups = 0;
    static std::atomic<u64> total_hits{0}, total_lookups{0};
    static std::atomic<s64> window{std::chrono::steady_clock::now().time_since_epoch().count()};
    hits += hit ? 1 : 0;
    if ((++lookups & 1023) != 0) {
        return;
    }
    total_hits.fetch_add(hits, std::memory_order_relaxed);
    total_lookups.fetch_add(lookups, std::memory_order_relaxed);
    hits = lookups = 0;
    const s64 now = std::chrono::steady_clock::now().time_since_epoch().count();
    s64 prev = window.load(std::memory_order_relaxed);
    if (now - prev < std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                         std::chrono::seconds(5)).count() ||
        !window.compare_exchange_strong(prev, now)) {
        return;
    }
    const u64 h = total_hits.exchange(0), l = total_lookups.exchange(0);
    std::printf("Written binding cache (5 s): %llu of %llu written lookups reused (%.1f%%)\n",
                (unsigned long long)h, (unsigned long long)l, l ? 100.0 * double(h) / double(l) : 0.0);
    std::fflush(stdout);
}

// Bindings below these thresholds skip the caches because small clean lookups are cheaper than
// touching the cache table. Controlled by ORBIS_BIND_CACHE_MIN_KB (read, default 1024) and
// ORBIS_WRITTEN_BIND_CACHE_MIN_KB (written, default 64).
u64 BufferCache::BindCacheMinBytes(bool written) {
    static const u64 read_min = [] {
        const char* env = std::getenv("ORBIS_BIND_CACHE_MIN_KB");
        return (env && env[0] ? std::strtoull(env, nullptr, 10) : 1024ull) << 10;
    }();
    static const u64 written_min = [] {
        const char* env = std::getenv("ORBIS_WRITTEN_BIND_CACHE_MIN_KB");
        return (env && env[0] ? std::strtoull(env, nullptr, 10) : 64ull) << 10;
    }();
    return written ? written_min : read_min;
}

bool BufferCache::BindCachePerSubmission() {
    static const bool on = [] {
        const char* env = std::getenv("ORBIS_BIND_CACHE_PER_SUBMISSION");
        const bool enabled = env && env[0] == '1';
        std::printf("GPU: binding cache entries %s (ORBIS_BIND_CACHE_PER_SUBMISSION)\n",
                    enabled ? "per submission" : "kept across submissions");
        return enabled;
    }();
    return on;
}

bool BufferCache::BindCacheSkipSync() {
    static const bool on = [] {
        const char* env = std::getenv("ORBIS_BIND_CACHE_SKIP_SYNC");
        const bool enabled = !(env && env[0] == '0');
        std::printf("GPU: binding cache skips the sync when nothing was marked CPU-modified since %s "
                    "(ORBIS_BIND_CACHE_SKIP_SYNC)\n",
                    enabled ? "on" : "off");
        return enabled;
    }();
    return on;
}

BufferCache::BindCacheEntry& BufferCache::BindCacheSlot(VAddr addr, u32 size, bool texel) {
    static thread_local std::array<BindCacheEntry, 4096> table{};
    const u64 h = ((addr >> 4) * 0x9E3779B97F4A7C15ull) ^ (u64(size) << 1) ^ u64(texel);
    return table[(h >> 40) & (table.size() - 1)];
}

void BufferCache::NoteBindCache(bool hit, bool skipped_sync) {
    static thread_local u64 hits = 0, lookups = 0, skips = 0;
    static std::atomic<u64> total_hits{0}, total_lookups{0}, total_skips{0};
    static std::atomic<s64> window{std::chrono::steady_clock::now().time_since_epoch().count()};
    hits += hit ? 1 : 0;
    skips += skipped_sync ? 1 : 0;
    if ((++lookups & 4095) != 0) {
        return;
    }
    total_hits.fetch_add(hits, std::memory_order_relaxed);
    total_lookups.fetch_add(lookups, std::memory_order_relaxed);
    total_skips.fetch_add(skips, std::memory_order_relaxed);
    hits = lookups = skips = 0;
    const s64 now = std::chrono::steady_clock::now().time_since_epoch().count();
    s64 prev = window.load(std::memory_order_relaxed);
    if (now - prev < std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                         std::chrono::seconds(5)).count() ||
        !window.compare_exchange_strong(prev, now)) {
        return;
    }
    const u64 h = total_hits.exchange(0), l = total_lookups.exchange(0),
              s = total_skips.exchange(0);
    std::printf("Binding cache (5 s): %llu of %llu read-only lookups reused (%.1f%%), %llu of them "
                "without a sync (nothing marked CPU-modified since)\n",
                (unsigned long long)h, (unsigned long long)l, l ? 100.0 * double(h) / double(l) : 0.0,
                (unsigned long long)s);
    std::fflush(stdout);
}

namespace {

void PrintBindMemoProbe() {
    static std::atomic<s64> last{0};
    const s64 now = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count();
    s64 prev = last.load(std::memory_order_relaxed);
    if (prev == 0) {
        last.compare_exchange_strong(prev, now);
        return;
    }
    if (now - prev < 5000 || !last.compare_exchange_strong(prev, now)) {
        return;
    }
    const u64 calls = bind_memo_probe.calls.exchange(0), hits = bind_memo_probe.hits.exchange(0);
    const u64 ns_all = bind_memo_probe.ns_all.exchange(0),
              ns_hits = bind_memo_probe.ns_hits.exchange(0);
    std::printf("Bind memo probe (5 s): %llu read-only cache-path lookups, %llu would hit (%.1f%%); "
                "%.1f ms in all of them, %.1f ms in the would-hits\n",
                static_cast<unsigned long long>(calls), static_cast<unsigned long long>(hits),
                calls ? 100.0 * double(hits) / double(calls) : 0.0, ns_all / 1e6, ns_hits / 1e6);
    std::fflush(stdout);
}
} // namespace

std::pair<const Buffer*, u64> BufferCache::ObtainBuffer(VAddr device_addr, u32 size,
                                                        bool is_written, bool is_texel_buffer) {
    ObtainProf::Timer prof_timer; // ORBIS_DRAWREC_PROFILE
    // orbisport (2026-11-11): only when memory-map logging is on (ORBIS_MEMMAP_LOG); the call that
    // returns at once was made for every binding.
    static const bool memmap_on = memmap_log_is_enabled() != 0;
    if (memmap_on) {
        memmap_note_gpu_buffer(device_addr, size);
    }
    memwatch_gpu_access(device_addr, size, is_written);   // ORBIS_MEMWATCH (off: one load + branch)
    // orbisport: ORBIS_BIND_MEMO_PROBE (measurement only; see BindMemoProbeEntry).
    const bool memo_probe = !is_written && BindMemoProbeEnabled();
    std::chrono::steady_clock::time_point memo_t0{};
    bool memo_would_hit = false;
    if (memo_probe) {
        memo_t0 = std::chrono::steady_clock::now();
        const auto& e = BindMemoProbeSlot(device_addr, size);
        memo_would_hit = e.addr == device_addr && e.size == size && e.clean &&
                         e.page_sum == PageGenSum(device_addr, size) &&
                         e.residency_gen == residency_gen.load(std::memory_order_acquire) &&
                         e.epoch == GuestWriteEpoch();
    }
    // orbisport: Onion memory the GPU uses in place: bind the game's bytes directly.
    prof_timer.Mark(ObtainProf::HostImport);
    if (const auto* host = FindHostImport(device_addr, size)) {
        return {host->buffer.get(), host->buffer->Offset(device_addr)};
    }
    prof_timer.Mark(ObtainProf::Front);
    // ORBIS_BIND_CACHE (default on with ORBIS_OPTIMISED_PM=1; =0 off): a read-only binding that took
    // the arena path with unchanged residency and no pending beside-store repairs reuses that result,
    // skipping arena lookup, residency, and repair work while still resolving readbacks and syncing.
    BindCacheEntry* bind_entry = nullptr;
    BindCacheEntry* written_entry = nullptr;
    const u64 bind_tick = scheduler.CurrentTick();
    // ORBIS_WRITTEN_BIND_CACHE (default on with ORBIS_OPTIMISED_PM=1; =0 off): a written binding of
    // the same range earlier in this submission, with unchanged residency and no CPU-modified marks
    // since its sync, already has the range GPU-modified and tracked for this submission.
    if (is_written && WrittenBindCacheEnabled() && size >= BindCacheMinBytes(true) &&
        !beside_dirty_ever.load(std::memory_order_acquire)) {
        written_entry = &WrittenBindCacheSlot(device_addr, size, is_texel_buffer);
        const auto& e = *written_entry;
        if (e.arena && e.addr == device_addr && e.size == size && e.texel == is_texel_buffer &&
            e.tick == bind_tick && e.res_gen == residency_gen.load(std::memory_order_acquire) &&
            e.mark_gen == g_cpu_mark_gen.load(std::memory_order_acquire) &&
            e.unmark_gen == g_gpu_unmark_gen.load(std::memory_order_acquire)) {
            prof_timer.Mark(ObtainProf::CacheHit);
            texture_cache.ResolveReadbacks(device_addr, size, true, ReadbackSource::BufferObtain);
            prof_timer.Mark(ObtainProf::After);
            NoteWrittenBindCache(true);
            return {e.arena, e.arena->Offset(device_addr)};
        }
        NoteWrittenBindCache(false);
    }
    if (!is_written && BindCacheEnabled() && size >= BindCacheMinBytes(false) &&
        !beside_dirty_ever.load(std::memory_order_acquire)) {
        bind_entry = &BindCacheSlot(device_addr, size, is_texel_buffer);
        const auto& e = *bind_entry;
        // Entries survive across submissions, guarded by residency_gen (arena backing), the CPU-mark
        // counter (sync skip), and pending repairs; ORBIS_BIND_CACHE_PER_SUBMISSION=1 restores
        // per-submission lifetime.
        if (e.arena && e.addr == device_addr && e.size == size && e.texel == is_texel_buffer &&
            (e.tick == bind_tick || !BindCachePerSubmission()) &&
            e.res_gen == residency_gen.load(std::memory_order_acquire)) {
            prof_timer.Mark(ObtainProf::CacheHit);
            texture_cache.ResolveReadbacks(device_addr, size, true, ReadbackSource::BufferObtain);
            prof_timer.Mark(ObtainProf::Sync);
            // Delta binding (ORBIS_BIND_CACHE_SKIP_SYNC=0 off): if no page was marked CPU-modified
            // anywhere since this range was last synchronized, skip the sync. Not used for texel
            // buffers since their image-backed part depends on the texture cache.
            const u64 mark_gen = g_cpu_mark_gen.load(std::memory_order_acquire);
            if (!is_texel_buffer && BindCacheSkipSync() && e.mark_gen == mark_gen) {
                prof_timer.Mark(ObtainProf::After);
                NoteBindCache(true, true);
                return {e.arena, e.arena->Offset(device_addr)};
            }
            SynchronizeMemory(e.arena, device_addr, size, false, is_texel_buffer);
            bind_entry->mark_gen = mark_gen;
            prof_timer.Mark(ObtainProf::After);
            NoteBindCache(true, false);
            return {e.arena, e.arena->Offset(device_addr)};
        }
        NoteBindCache(false, false);
    }
    texture_cache.ResolveReadbacks(device_addr, size, true, ReadbackSource::BufferObtain);
    const bool stats = BufferStatsEnabled();
    if (stats) {
        PrintBufferStats();
        NoteHotUse(device_addr, size);
    }
    // For read-only buffers use device local stream buffer to reduce renderpass breaks.
    // orbisport (2026-11-14): never for a direct-memory-sync window: the shader reads that memory
    // through the page table, i.e. the arena, so the window has to upload to (and stamp) the arena.
    // Its 16 KiB level-2/3 windows equal STREAM_THRESHOLD and went to the stream buffer, which no
    // shader reads: the arena kept stale bytes, and GMM saw the tables as unused (GoT run 214114:
    // chunks "idle 8 s" that b5500bd4's windows covered 0.4 s earlier, revived 0.2-2 s after release).
    // 2026-11-15: nor for indirect arguments ('IND'): GoT's menu dispatched 0 groups because its
    // indirect dispatch args came from the stream buffer, i.e. guest memory, while the GPU pass that
    // computes them had written the arena (a pointer store, not tracked as GPU-modified). The zero
    // counts cascaded: culled draws with 0 instances, the katana and grass missing (capture 224822,
    // eid 1340: args in StreamBuffer = (0, 1, 1)).
    bool use_stream = !is_written && size <= STREAM_THRESHOLD && t_arena_source != ARENA_SOURCE_DMA &&
                      t_arena_source != ARENA_SOURCE_INDIRECT && !IsRegionGpuModified(device_addr, size);
    // orbisport (2026-10-30, experiment, ORBIS_STREAM_CLEAN_ARENA=1): a small read-only binding
    // whose bytes the cached copy already holds (not CPU-modified since its last upload) needs no
    // upload and so no render-pass break: bind the cache instead of copying it into the stream
    // buffer again (inFamous: vertex and index stream copies ~10% of the draw recording thread).
    if (use_stream) {
        static const bool clean_arena = [] {
            const char* env = std::getenv("ORBIS_STREAM_CLEAN_ARENA");
            const bool on = env && (env[0] == '1' || env[0] == '2');
            std::printf("GPU: clean small bindings from the cache %s (ORBIS_STREAM_CLEAN_ARENA)\n",
                        on ? "on" : "off");
            return on;
        }();
        if (clean_arena) {
            static std::atomic<u64> clean_hits{0}, stream_total{0};
            static auto clean_window = std::chrono::steady_clock::now();
            // orbisport (2026-11-11): the report clock is read every 1024th binding, not every one
            // (inFamous: ~2.7% of the draw recording thread in QueryPerformanceCounter here), and
            // the two shared counters are fed per thread in blocks of 1024 instead of two locked
            // increments per binding.
            static thread_local u64 local_total = 0, local_hits = 0;
            const bool clean_report_check = (++local_total & 1023) == 0;
            if (clean_report_check) {
                stream_total.fetch_add(1024, std::memory_order_relaxed);
                clean_hits.fetch_add(local_hits, std::memory_order_relaxed);
                local_hits = 0;
            }
            // Onion (CPU-coherent) memory is rewritten every frame without CPU-modified tracking:
            // it always reads as clean (16:17 run: 2,255,884 of 2,256,529 "clean"); never from the cache.
            if (!OverlapsOnionRange(device_addr, size) &&
                !memory_tracker->IsRegionCpuModified(device_addr, size)) {
                use_stream = false;
                ++local_hits;
                // Verify (ORBIS_STREAM_CLEAN_ARENA=2): every 16th clean hit, hash the guest bytes and
                // compare with the previous clean hit of the same range: a change while the tracker
                // still says clean is a CPU write it did not see (the cache would be stale).
                static const bool verify = std::getenv("ORBIS_STREAM_CLEAN_ARENA")[0] == '2';
                static std::atomic<u64> checked{0}, changed{0};
                static std::unordered_map<VAddr, std::pair<u64, u64>> seen; // addr -> (size, hash)
                static u32 sample = 0;
                if (verify && (++sample & 15) == 0) {
                    alignas(64) static thread_local u8 bytes[STREAM_THRESHOLD];
                    memory->CopySparseMemory(device_addr, bytes, size);
                    const u64 hash = XXH3_64bits(bytes, size);
                    auto [it, fresh] = seen.try_emplace(device_addr, size, hash);
                    if (!fresh && it->second.first == size) {
                        checked.fetch_add(1, std::memory_order_relaxed);
                        if (it->second.second != hash) {
                            changed.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    it->second = {size, hash};
                    if (seen.size() > 65536) {
                        seen.clear();
                    }
                }
                if (verify) {
                    static auto verify_window = std::chrono::steady_clock::now();
                    const auto vnow = std::chrono::steady_clock::now();
                    if (vnow - verify_window >= std::chrono::seconds(5)) {
                        verify_window = vnow;
                        std::printf("Clean verify (5 s): %llu re-checked, %llu changed while the tracker "
                                    "said clean\n",
                                    (unsigned long long)checked.exchange(0),
                                    (unsigned long long)changed.exchange(0));
                    }
                }
            }
            const auto now =
                clean_report_check ? std::chrono::steady_clock::now() : clean_window;
            if (clean_report_check && now - clean_window >= std::chrono::seconds(5)) {
                clean_window = now;
                std::printf("Clean bindings (5 s): %llu of %llu small read-only bindings bound from the "
                            "cache instead of the stream buffer\n",
                            (unsigned long long)clean_hits.exchange(0),
                            (unsigned long long)stream_total.exchange(0));
                std::fflush(stdout);
            }
        }
    }
    if (use_stream) {
        prof_timer.Mark(ObtainProf::Stream);
        ++ObtainProf::n_stream;
        memwatch_copy_to_gpu(device_addr, size, MEMWATCH_UP_STREAM);
        // orbisport: on by default since 2026-10-29 (TLOU crash site: 58% of stream copies
        // reused, 32.5 -> 42-43 FPS, verified with mode 2: 0 mismatches over 40 windows).
        static const u32 dedup_mode = [] {
            const char* env = std::getenv("ORBIS_STREAM_DEDUP");
            const u32 mode = env ? static_cast<u32>(std::strtoul(env, nullptr, 10)) : 1u;
            std::printf("GPU: stream copy reuse %s (ORBIS_STREAM_DEDUP=%u: 0 off, 1 on, 2 verify)\n",
                        mode == 0 ? "off" : mode == 1 ? "on" : "verify", mode);
            std::fflush(stdout);
            return mode;
        }();
        static const bool frame_stats = [] {
            const char* env = std::getenv("ORBIS_FRAME_STATS");
            return env && env[0] == '1';
        }();

        // 5-second window statistics (zero-allocation counters)
        static u64 stat_lookups = 0, stat_reused = 0, stat_bytes_saved = 0, stat_mismatches = 0;
        static u64 stat_onion = 0;
        static u64 stat_stream_copies = 0, stat_stream_bytes = 0;
        static u64 stat_cause_waitregmem = 0, stat_cause_submits = 0, stat_cause_eop = 0, stat_cause_unprotected = 0;
        static auto stat_window = std::chrono::steady_clock::now();
        static u32 stat_calls = 0;

        const auto report_stats = [&] {
            if (!frame_stats || (++stat_calls & 63) != 0) {
                return;
            }
            const auto now = std::chrono::steady_clock::now();
            if (now - stat_window >= std::chrono::seconds(5)) {
                const u64 total_ops = stat_stream_copies + stat_reused;
                const double repeat_pct = total_ops ? (double(stat_reused) * 100.0 / total_ops) : 0.0;
                std::printf("Stream copies (5 s): %llu copies, %.1f MB; repeats in the same tick: %llu (%.1f%%), %.1f MB\n",
                            static_cast<unsigned long long>(stat_stream_copies),
                            stat_stream_bytes / 1e6,
                            static_cast<unsigned long long>(stat_reused),
                            repeat_pct,
                            stat_bytes_saved / 1e6);
                const double dedup_pct = stat_lookups ? (double(stat_reused) * 100.0 / stat_lookups) : 0.0;
                std::printf("Stream dedup (5 s): mode %u, %llu lookups, %llu reused (%.1f%%), %.1f MB not copied, %llu mismatches, %llu onion\n",
                            dedup_mode,
                            static_cast<unsigned long long>(stat_lookups),
                            static_cast<unsigned long long>(stat_reused),
                            dedup_pct,
                            (dedup_mode == 1 ? stat_bytes_saved : 0ull) / 1e6,
                            static_cast<unsigned long long>(stat_mismatches),
                            static_cast<unsigned long long>(stat_onion));
                if (dedup_mode == 2 || stat_mismatches > 0) {
                    std::printf("Stream dedup mismatch causes (5 s): %llu mismatches; with waitregmem since copy %llu, with submits since copy %llu, with eop since copy %llu, on unprotected pages %llu\n",
                                static_cast<unsigned long long>(stat_mismatches),
                                static_cast<unsigned long long>(stat_cause_waitregmem),
                                static_cast<unsigned long long>(stat_cause_submits),
                                static_cast<unsigned long long>(stat_cause_eop),
                                static_cast<unsigned long long>(stat_cause_unprotected));
                }
                std::printf("Stream dedup epoch bumps (5 s): readback %llu, download %llu, writeback %llu, inlinefence %llu, invalidate %llu, gpuwrite %llu, copybuf %llu, fillbuf %llu, hlecopy %llu, writedata %llu, copydata %llu, eop %llu, eos %llu, releasemem %llu, cpubeside %llu, page bumps %llu, global bumps %llu\n",
                            static_cast<unsigned long long>(epoch_bumps[size_t(EpochSource::Readback)].exchange(0, std::memory_order_relaxed)),
                            static_cast<unsigned long long>(epoch_bumps[size_t(EpochSource::Download)].exchange(0, std::memory_order_relaxed)),
                            static_cast<unsigned long long>(epoch_bumps[size_t(EpochSource::Writeback)].exchange(0, std::memory_order_relaxed)),
                            static_cast<unsigned long long>(epoch_bumps[size_t(EpochSource::InlineFence)].exchange(0, std::memory_order_relaxed)),
                            static_cast<unsigned long long>(epoch_bumps[size_t(EpochSource::Invalidate)].exchange(0, std::memory_order_relaxed)),
                            static_cast<unsigned long long>(epoch_bumps[size_t(EpochSource::GpuWriteRegister)].exchange(0, std::memory_order_relaxed)),
                            static_cast<unsigned long long>(epoch_bumps[size_t(EpochSource::CopyBuffer)].exchange(0, std::memory_order_relaxed)),
                            static_cast<unsigned long long>(epoch_bumps[size_t(EpochSource::FillBuffer)].exchange(0, std::memory_order_relaxed)),
                            static_cast<unsigned long long>(epoch_bumps[size_t(EpochSource::HleCopy)].exchange(0, std::memory_order_relaxed)),
                            static_cast<unsigned long long>(epoch_bumps[size_t(EpochSource::WriteData)].exchange(0, std::memory_order_relaxed)),
                            static_cast<unsigned long long>(epoch_bumps[size_t(EpochSource::CopyData)].exchange(0, std::memory_order_relaxed)),
                            static_cast<unsigned long long>(epoch_bumps[size_t(EpochSource::FenceEop)].exchange(0, std::memory_order_relaxed)),
                            static_cast<unsigned long long>(epoch_bumps[size_t(EpochSource::FenceEos)].exchange(0, std::memory_order_relaxed)),
                            static_cast<unsigned long long>(epoch_bumps[size_t(EpochSource::ReleaseMem)].exchange(0, std::memory_order_relaxed)),
                            static_cast<unsigned long long>(epoch_bumps[size_t(EpochSource::CpuBeside)].exchange(0, std::memory_order_relaxed)),
                            static_cast<unsigned long long>(page_bumps.exchange(0, std::memory_order_relaxed)),
                            static_cast<unsigned long long>(global_bumps.exchange(0, std::memory_order_relaxed)));
                PrintBesideStoreStats();
                PrintFaultEmuStats();
                std::fflush(stdout);
                stat_lookups = stat_reused = stat_bytes_saved = stat_mismatches = stat_onion = 0;
                stat_cause_waitregmem = stat_cause_submits = stat_cause_eop = stat_cause_unprotected = 0;
                stat_stream_copies = stat_stream_bytes = 0;
                stat_window = now;
            }
        };

        const bool is_onion = OverlapsOnionRange(device_addr, size);
        if (is_onion) {
            ++stat_onion;
        }
        const bool dedup_active = !is_onion && ((dedup_mode != 0) || frame_stats);
        StreamDedupEntry* found_entry = nullptr;
        size_t target_slot = 0;
        const u32 texel_flag = static_cast<u32>(is_texel_buffer);
        // orbisport: only reuse lookups need these (Onion copies, ~74% in inFamous, skip them).
        const u64 current_tick = dedup_active ? scheduler.CurrentTick() : 0;
        const u64 current_lap = dedup_active ? stream_buffer.Lap() : 0;
        const u64 current_epoch =
            dedup_active ? guest_write_epoch.load(std::memory_order_relaxed) : 0;
        const u64 cur_page_sum = dedup_active ? PageGenSum(device_addr, size) : 0;

        if (dedup_active) {
            ++stat_lookups;
            // Slot = hash(addr ^ size), with linear probing up to 8 slots.
            u64 k = device_addr ^ static_cast<u64>(size);
            k ^= k >> 30;
            k *= 0xbf58476d1ce4e5b9ULL;
            k ^= k >> 27;
            k *= 0x94d049bb133111ebULL;
            k ^= k >> 31;
            const size_t slot = static_cast<size_t>(k) & STREAM_DEDUP_MASK;
            target_slot = slot;
            bool slot_found = false;
            // One generation per (tick, lap, epoch): entries of older ones never match.
            if (current_tick != dedup_tick || current_lap != dedup_lap ||
                current_epoch != dedup_epoch) {
                dedup_tick = current_tick;
                dedup_lap = current_lap;
                dedup_epoch = current_epoch;
                if (++dedup_gen == 0) {
                    for (size_t i = 0; i < STREAM_DEDUP_CAPACITY; ++i) {
                        stream_dedup_table[i].gen = 0;
                    }
                    dedup_gen = 1;
                }
            }
            const u32 gen = dedup_gen;
            const u32 size_texel = (static_cast<u32>(size) << 1) | texel_flag;

            for (size_t probe = 0; probe < STREAM_DEDUP_PROBE_LIMIT; ++probe) {
                const size_t idx = (slot + probe) & STREAM_DEDUP_MASK;
                auto& e = stream_dedup_table[idx];
                if (e.gen == gen && e.page_sum == cur_page_sum && e.addr == device_addr &&
                    e.size_texel == size_texel) {
                    found_entry = &e;
                    target_slot = idx;
                    slot_found = true;
                    break;
                }
                if (!slot_found && (e.gen != gen || e.page_sum != cur_page_sum)) {
                    target_slot = idx;
                    slot_found = true;
                }
            }

            if (found_entry != nullptr) {
                ++stat_reused;
                stat_bytes_saved += size;

                if (dedup_mode == 1) {
                    report_stats();
                    return {&stream_buffer, found_entry->offset};
                }

                if (dedup_mode == 2) {
                    const auto& found_cold = stream_dedup_cold[found_entry - stream_dedup_table.get()];
                    alignas(64) static thread_local u8 verify_buf[STREAM_THRESHOLD];
                    memory->CopySparseMemory(device_addr, verify_buf, size);
                    const u64 cur_hash = XXH3_64bits(verify_buf, size);
                    if (cur_hash != found_cold.hash) {
                        ++stat_mismatches;

                        const u64 cur_eop = OrbisStats::sync_eop.load(std::memory_order_relaxed);
                        const u64 cur_eos = OrbisStats::sync_eos.load(std::memory_order_relaxed);
                        const u64 cur_releasemem = OrbisStats::sync_releasemem.load(std::memory_order_relaxed);
                        const u64 cur_waitregmem = OrbisStats::sync_waitregmem.load(std::memory_order_relaxed);
                        const u64 cur_submits = OrbisStats::sync_guest_submits.load(std::memory_order_relaxed);
                        const u64 cur_flips = OrbisStats::sync_flips.load(std::memory_order_relaxed);
                        const u64 cur_cpufaults = OrbisStats::sync_cpu_faults.load(std::memory_order_relaxed);

                        const u64 d_eop = cur_eop >= found_cold.eop ? cur_eop - found_cold.eop : 0;
                        const u64 d_eos = cur_eos >= found_cold.eos ? cur_eos - found_cold.eos : 0;
                        const u64 d_releasemem = cur_releasemem >= found_cold.releasemem ? cur_releasemem - found_cold.releasemem : 0;
                        const u64 d_waitregmem = cur_waitregmem >= found_cold.waitregmem ? cur_waitregmem - found_cold.waitregmem : 0;
                        const u64 d_submits = cur_submits >= found_cold.guest_submits ? cur_submits - found_cold.guest_submits : 0;
                        const u64 d_flips = cur_flips >= found_cold.flips ? cur_flips - found_cold.flips : 0;
                        const u64 d_cpufaults = cur_cpufaults >= found_cold.cpu_faults ? cur_cpufaults - found_cold.cpu_faults : 0;

                        u32 first_changed = 0;
                        while (first_changed < size &&
                               first_changed < found_cold.verify_bytes.size() &&
                               found_cold.verify_bytes[first_changed] == verify_buf[first_changed]) {
                            ++first_changed;
                        }

                        bool all_write_protected = true;
#ifdef _WIN32
                        const VAddr first_page = device_addr & ~0xfffULL;
                        const VAddr last_page = (device_addr + size - 1) & ~0xfffULL;
                        for (VAddr p = first_page; p <= last_page; p += 4096) {
                            MEMORY_BASIC_INFORMATION mbi;
                            if (VirtualQuery(reinterpret_cast<const void*>(p), &mbi, sizeof(mbi))) {
                                const DWORD prot = mbi.Protect & 0xFF;
                                const bool writable = (prot == PAGE_READWRITE || prot == PAGE_EXECUTE_READWRITE ||
                                                       prot == PAGE_WRITECOPY || prot == PAGE_EXECUTE_WRITECOPY);
                                if (writable) {
                                    all_write_protected = false;
                                    break;
                                }
                            } else {
                                all_write_protected = false;
                                break;
                            }
                        }
#endif

                        const char* mem_type = "other";
                        uintptr_t m_start = 0, m_end = 0;
                        int m_type = -1, m_direct = 0;
                        if (runtime_memory_type(device_addr, &m_start, &m_end, &m_type, &m_direct) && m_direct) {
                            if (m_type == 0) {
                                mem_type = "onion";
                            } else {
                                mem_type = "garlic";
                            }
                        }

                        if (d_waitregmem > 0) ++stat_cause_waitregmem;
                        if (d_submits > 0) ++stat_cause_submits;
                        if (d_eop > 0) ++stat_cause_eop;
                        if (!all_write_protected) ++stat_cause_unprotected;

                        static u32 printed_mismatches = 0;
                        if (printed_mismatches < 20) {
                            ++printed_mismatches;
                            std::printf("Stream dedup MISMATCH addr=%#llx size=%u: since copy +eop %llu +eos %llu +releasemem %llu +waitregmem %llu +submits %llu +flips %llu +cpufaults %llu; first changed byte +0x%x; pages write-protected: %s; memory: %s\n",
                                        static_cast<unsigned long long>(device_addr), size,
                                        static_cast<unsigned long long>(d_eop),
                                        static_cast<unsigned long long>(d_eos),
                                        static_cast<unsigned long long>(d_releasemem),
                                        static_cast<unsigned long long>(d_waitregmem),
                                        static_cast<unsigned long long>(d_submits),
                                        static_cast<unsigned long long>(d_flips),
                                        static_cast<unsigned long long>(d_cpufaults),
                                        first_changed,
                                        all_write_protected ? "yes" : "no",
                                        mem_type);
                            std::fflush(stdout);
                        }
                    }
                }
            }
        }

        if (stats) {
            auto& region = Stats().regions[RegionKey(device_addr)];
            ++region.stream_count;
            region.stream_bytes += size;
        }

        ++stat_stream_copies;
        stat_stream_bytes += size;

        u64 final_offset = 0;
        bool copied = false;
        if (!stream_buffer.mapped_data.empty() &&
            !OrbisToggle::Disabled(OrbisToggle::DeferredStreamCopies)) {
            if (const auto offset = stream_buffer.Reserve(size, instance.UniformMinAlignment())) {
                SmallGuestCopy({
                    .run = &RunGuestCopy,
                    .context = this,
                    .source = device_addr,
                    .destination = reinterpret_cast<u64>(stream_buffer.mapped_data.data() + *offset),
                    .size = size,
                    .extra = reinterpret_cast<u64>(static_cast<Buffer*>(&stream_buffer)),
                });
                final_offset = *offset;
                copied = true;
            }
        }
        if (!copied) {
            const auto [data, offset] = stream_buffer.Map(size, instance.UniformMinAlignment());
            memory->CopySparseMemory(device_addr, data, size);
            stream_buffer.Commit();
            final_offset = offset;
        }

        if (dedup_active) {
            u64 stored_hash = 0;
            auto& e = stream_dedup_table[target_slot];
            e.addr = device_addr;
            e.size_texel = (static_cast<u32>(size) << 1) | texel_flag;
            e.gen = dedup_gen;
            e.page_sum = cur_page_sum;
            e.offset = final_offset;
            if (dedup_mode == 2) {
                // verify mode only: the hash, the bytes and the sync counters at copy time
                auto& c = stream_dedup_cold[target_slot];
                alignas(64) static thread_local u8 verify_buf[STREAM_THRESHOLD];
                memory->CopySparseMemory(device_addr, verify_buf, size);
                stored_hash = XXH3_64bits(verify_buf, size);
                c.verify_bytes.assign(verify_buf, verify_buf + size);
                c.hash = stored_hash;
                c.eop = OrbisStats::sync_eop.load(std::memory_order_relaxed);
                c.eos = OrbisStats::sync_eos.load(std::memory_order_relaxed);
                c.releasemem = OrbisStats::sync_releasemem.load(std::memory_order_relaxed);
                c.waitregmem = OrbisStats::sync_waitregmem.load(std::memory_order_relaxed);
                c.guest_submits = OrbisStats::sync_guest_submits.load(std::memory_order_relaxed);
                c.flips = OrbisStats::sync_flips.load(std::memory_order_relaxed);
                c.cpu_faults = OrbisStats::sync_cpu_faults.load(std::memory_order_relaxed);
            }
            report_stats();
        } else if (frame_stats) {
            report_stats();
        }

        return {&stream_buffer, final_offset};
    }
    prof_timer.Mark(ObtainProf::Resident);
    ++ObtainProf::n_arena;
    const u64 first_block = device_addr >> block_shift;
    const u64 last_block = (device_addr + size - 1) >> block_shift;
    const auto* arena = GetArena(first_block, last_block);
    // orbisport: large read-only bindings back only blocks that hold data (lazy residency).
    std::vector<VAddr> newly_zero;
    if (!is_written && size >= LAZY_RESIDENCY_MIN && LazyResidencyEnabled()) {
        EnsureResidentLazy(arena, first_block, last_block, newly_zero);
    } else {
        EnsureResident(arena, first_block, last_block);
    }
    prof_timer.Mark(ObtainProf::Repair);
    // orbisport: repair beside-stored bytes before the GPU binds this buffer.
    boost::container::small_vector<vk::BufferCopy, 4> repair_copies;
    size_t repair_total_bytes = 0;
    if (beside_dirty_ever.load(std::memory_order_acquire)) {
        std::scoped_lock lk{gpu_ranges_mutex};
        if (beside_dirty.Intersects(device_addr, size)) {
            beside_dirty.ForEachInRange(device_addr, size, [&](VAddr start, VAddr end) {
                const u64 r_size = end - start;
                repair_copies.emplace_back(repair_total_bytes, start, r_size);
                repair_total_bytes += r_size;
            });
            beside_dirty.Subtract(device_addr, size);
        }
    }
    if (!repair_copies.empty()) {
        const Buffer* repair_src = UploadCopies(arena, repair_copies, repair_total_bytes);
        if (repair_src) {
            runtime.CopyBuffer(repair_src, arena, repair_copies);
        }
        beside_repaired.fetch_add(repair_copies.size(), std::memory_order_relaxed);
    }
    // orbisport (2026-11-11): the check mode's ring scan only counts when the range is still
    // beside-dirty after the repair above (a store that raced it): ~5 times in ~8 hours of runs.
    // It scanned all 256 ring entries for every binding first (gpu_frames does not tick every
    // frame in TLOU's gameplay, so the frame filter kept them all): ~77% of ObtainBuffer's own
    // time, ~5% of the draw recording thread (profile 044748). Now the dirty test comes first;
    // same result, the scan runs only in that rare case.
    bool beside_still_dirty = false;
    if (StoreBesideGpuMode() == 2 || FaultStoreEmuMode() == 2) {
        std::scoped_lock lk{gpu_ranges_mutex};
        beside_still_dirty = beside_dirty.Intersects(device_addr, size);
    }
    if (beside_still_dirty) {
        const u64 cur_frame = OrbisStats::gpu_frames.load(std::memory_order_relaxed);
        const u64 min_frame = cur_frame > 0 ? cur_frame - 1 : 0;
        const size_t ring_count = std::min<size_t>(beside_ring_next.load(std::memory_order_relaxed), BESIDE_RING_SIZE);
        for (size_t i = 0; i < ring_count; ++i) {
            const auto& entry = beside_ring[i];
            if (entry.frame >= min_frame && entry.frame <= cur_frame + 1 && entry.size > 0) {
                if (device_addr < entry.addr + entry.size && entry.addr < device_addr + size) {
                    const bool still_dirty = true;
                    if (still_dirty) {
                        beside_unrepaired_overlaps.fetch_add(1, std::memory_order_relaxed);
                        if (beside_overlap_prints.fetch_add(1, std::memory_order_relaxed) < 20) {
                            std::printf("Beside-store unrepaired overlap: addr=%#llx size=%u binding=%#llx+%u\n",
                                        static_cast<unsigned long long>(entry.addr),
                                        entry.size,
                                        static_cast<unsigned long long>(device_addr),
                                        size);
                            std::fflush(stdout);
                        }
                    }
                    break;
                }
            }
        }
    }
    prof_timer.Mark(ObtainProf::Sync);
    const u64 sync_mark_gen = g_cpu_mark_gen.load(std::memory_order_acquire); // before the sync
    const u64 sync_unmark_gen = g_gpu_unmark_gen.load(std::memory_order_acquire);
    const u64 uploaded_before = OrbisStats::buffer_upload_bytes.load(std::memory_order_relaxed);
    const u64 my_uploads_before = ObtainProf::my_uploads;
    ObtainProf::img_cyc_last = 0;
    if (prof_timer.t) {
        ObtainProf::cur_w = is_written ? 1 : 0;
        ObtainProf::cur_b =
            size < (64u << 10) ? 0 : size < (1u << 20) ? 1 : size < (16u << 20) ? 2 : 3;
    }
    // orbisport: a small written binding is synchronized like a read (its pages are not marked
    // GPU-modified, so they stay unprotected) and its bytes are written back at the next fence.
    // Unified memory: a shadow result (readback destination, ORBIS_UMM_SHADOW) stays in the GPU's
    // buffer: synchronized like a read, never marked GPU-modified, copied at its completion label.
    const bool shadow_write = is_written && IsShadowBinding(device_addr, size);
    const bool write_back_at_fence =
        is_written && !shadow_write && CanWriteBackAtFence(device_addr, size);
    if (shadow_write || write_back_at_fence) {
        SynchronizeMemory(arena, device_addr, size, false, false);
    } else {
        if (is_written) {
            // Its pages are marked GPU-modified inside SynchronizeMemory, before the range is in
            // gpu_modified_ranges: a false-sharing fault in between treats it as GPU-written.
            std::scoped_lock ranges_lock{gpu_ranges_mutex};
            writing_begin = device_addr;
            writing_end = device_addr + size;
        }
        SynchronizeMemory(arena, device_addr, size, is_written, is_texel_buffer);
    }
    if (const u64 sync_cycles = prof_timer.Mark(ObtainProf::After); prof_timer.t) {
        const u32 w = is_written ? 1 : 0;
        const u32 b = size < (64u << 10) ? 0 : size < (1u << 20) ? 1 : size < (16u << 20) ? 2 : 3;
        ObtainProf::sync_cyc[w][b] += sync_cycles;
        ++ObtainProf::sync_n[w][b];
        ObtainProf::sync_bytes[w][b] += size;
        if (ObtainProf::my_uploads != my_uploads_before) { // this call uploaded (own thread only)
            ++ObtainProf::sync_up[w][b];
            ObtainProf::sync_up_cyc[w][b] += sync_cycles;
        }
        ObtainProf::cur_b = 0xff;
        if (ObtainProf::img_cyc_last) { // texel buffer read: image-backed part timed separately
            ++ObtainProf::sync_img_n[w][b];
            ObtainProf::sync_img_cyc[w][b] += ObtainProf::img_cyc_last;
        }
    }
    if (!newly_zero.empty()) {
        RecheckZeroBlocks(newly_zero);   // writes between the zero check and the protection
    }
    if (stats) {
        auto& region = Stats().regions[RegionKey(device_addr)];
        ++region.arena_count;
        region.arena_bytes += size;
        region.upload_bytes +=
            OrbisStats::buffer_upload_bytes.load(std::memory_order_relaxed) - uploaded_before;
    }
    if (is_written) {
        if (GpuWriteTraceEnabled()) {
            NoteGpuWriteBinding(device_addr, size);
        }
        if (shadow_write) {
            shadow_stats.bindings.fetch_add(1, std::memory_order_relaxed);
        } else if (write_back_at_fence) {
            WatchGpuAdd("written binding (fence write-back)", device_addr, size,
                        scheduler.CurrentTick());
            writeback_pending.Add(device_addr, size);
            {
                std::scoped_lock lock{writeback_mutex};
                writeback_ranges.Add(device_addr, size);
            }
            writeback_any.store(true, std::memory_order_release);
            ++wb_stats.bindings;
        } else {
            // orbisport (2026-11-11, measurement only, ORBIS_WRITTEN_REPEAT_PROBE=1): how many
            // written bindings repeat a range already written in the same submission (tick) -- the
            // most a written-binding memo could skip. inFamous: ~880 dispatches a frame, ~10% of
            // the draw recording thread, mostly this path. Run 141927: ~26.5% of ~210k written
            // bindings per 5 s repeat: <1% of the thread to gain, so no memo was built.
            static const bool repeat_probe = [] {
                const char* env = std::getenv("ORBIS_WRITTEN_REPEAT_PROBE");
                return env && env[0] == '1';
            }();
            if (repeat_probe) {
                struct Seen {
                    VAddr addr = 0;
                    u32 size = 0;
                    u64 tick = ~0ull;
                };
                static thread_local std::array<Seen, 1024> seen{};
                static thread_local u64 written = 0, repeats = 0;
                static thread_local auto report = std::chrono::steady_clock::now();
                const u64 tick = scheduler.CurrentTick();
                auto& e = seen[((device_addr >> 6) ^ size) & (seen.size() - 1)];
                ++written;
                if (e.addr == device_addr && e.size == size && e.tick == tick) {
                    ++repeats;
                }
                e = {device_addr, size, tick};
                if ((written & 4095) == 0) {
                    const auto now = std::chrono::steady_clock::now();
                    if (now - report >= std::chrono::seconds(5)) {
                        report = now;
                        std::printf("Written repeat probe (5 s): %llu written bindings, %llu repeat a "
                                    "range written earlier in the same submission (%.1f%%)\n",
                                    static_cast<unsigned long long>(written),
                                    static_cast<unsigned long long>(repeats),
                                    written ? 100.0 * double(repeats) / double(written) : 0.0);
                        std::fflush(stdout);
                        written = repeats = 0;
                    }
                }
            }
            {
                std::scoped_lock ranges_lock{gpu_ranges_mutex};
                gpu_modified_ranges.Add(device_addr, size);
                WatchGpuAdd("written binding", device_addr, size, scheduler.CurrentTick());
                // orbisport: the submission that writes it (readback queue: RecordReadback).
                GpuWriteTicks::Note(device_addr, size, scheduler.CurrentTick());
                // orbisport: ORBIS_GUEST_WRITE_TRACE, not a guest write: the range is GPU-written
                // from this submission on (what a later readback copies back).
                if (OrbisWriteLog::TraceEnabled()) {
                    OrbisWriteLog::PathScope trace_path{OrbisWriteLog::Path::GpuMarked,
                                                          scheduler.CurrentTick()};
                    OrbisWriteLog::Trace(device_addr, nullptr, size, nullptr);
                }
                // orbisport: readback prefetch, by producer (small outputs only).
                if (size <= SmallWriteBytes) {
                    NoteSmallGpuWrite(device_addr, size);
                }
                // orbisport: and the GPU frame, for small outputs (live-range false sharing).
                StampGpuWrite(device_addr, size);
                // New GPU data there: old snapshots of these bytes mean nothing now.
                DropSnapshots(device_addr, size);
                writing_begin = writing_end = 0;
                // A GPU-modified region never takes the stream path (!IsRegionGpuModified), and its
                // bytes only return to guest memory through DownloadMemory/ApplyReadback, which bump
                // the epoch themselves.
            }
            if (writeback_any.load(std::memory_order_acquire)) {
                TakeOverWriteback(device_addr, size);
            }
        }
    }
    if (memo_probe) {
        const u64 ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now() - memo_t0)
                           .count();
        bind_memo_probe.calls.fetch_add(1, std::memory_order_relaxed);
        bind_memo_probe.ns_all.fetch_add(ns, std::memory_order_relaxed);
        if (memo_would_hit) {
            bind_memo_probe.hits.fetch_add(1, std::memory_order_relaxed);
            bind_memo_probe.ns_hits.fetch_add(ns, std::memory_order_relaxed);
        }
        auto& e = BindMemoProbeSlot(device_addr, size);
        e.addr = device_addr;
        e.size = size;
        e.clean = !IsOnionRange(device_addr, size) &&
                  !memory_tracker->IsRegionCpuModified(device_addr, size) &&
                  !IsRegionGpuModified(device_addr, size);
        e.page_sum = PageGenSum(device_addr, size);
        e.residency_gen = residency_gen.load(std::memory_order_acquire);
        e.epoch = GuestWriteEpoch();
        PrintBindMemoProbe();
    }
    if (bind_entry) {
        *bind_entry = {.addr = device_addr,
                       .size = size,
                       .texel = is_texel_buffer,
                       .tick = bind_tick,
                       .res_gen = residency_gen.load(std::memory_order_acquire),
                       .arena = arena,
                       .mark_gen = sync_mark_gen};
    }
    if (written_entry && !shadow_write && !write_back_at_fence) {
        // Normal GPU-modified path only: fence write-back and shadow bindings have per-fence state.
        *written_entry = {.addr = device_addr,
                          .size = size,
                          .texel = is_texel_buffer,
                          .tick = bind_tick,
                          .res_gen = residency_gen.load(std::memory_order_acquire),
                          .arena = arena,
                          .mark_gen = sync_mark_gen,
                          .unmark_gen = sync_unmark_gen};
    }
    return {arena, arena->Offset(device_addr)};
}

void BufferCache::InlineFenceValue(VAddr device_addr, u64 value, u32 num_bytes) {
    const u64 first_block = device_addr >> block_shift;
    const u64 last_block = (device_addr + num_bytes - 1) >> block_shift;
    auto* arena = const_cast<Buffer*>(GetArena(first_block, last_block));
    EnsureResident(arena, first_block, last_block);
    const u64 offset = arena->Offset(device_addr);
    runtime.InlineData(arena, offset, static_cast<u32>(value));
    if (num_bytes == sizeof(u64)) {
        runtime.InlineData(arena, offset + sizeof(u32), static_cast<u32>(value >> 32));
    }
    NoteGuestWrite(device_addr, num_bytes, EpochSource::InlineFence);
}

// orbisport: fence-time write-back (ORBIS_FENCE_WRITEBACK; see WritebackBatch in the header).
u32 BufferCache::FenceWritebackMode() {
    static const u32 mode = [] {
        const char* env = std::getenv("ORBIS_FENCE_WRITEBACK");
        // Off by default: the game reuses its pools once a fence is signalled (at recording), so
        // a later write-back can land over its new bytes (garbage V#s in shader 8029ab44,
        // 2026-10-24). Experiment only.
        const u32 value = env ? std::min<u32>(static_cast<u32>(std::strtoul(env, nullptr, 10)), 2u) : 0u;
        std::printf("GPU: fence-time write-back of GPU-written buffers up to %llu KiB %s "
                    "(ORBIS_FENCE_WRITEBACK=%u: 0 off, 1 when the GPU is done, 2 at the fence; "
                    "ORBIS_FENCE_WRITEBACK_MAX_KB)\n",
                    static_cast<unsigned long long>(FenceWritebackMaxBytes() / 1024),
                    value == 0 ? "off" : value == 1 ? "on" : "on, strict", value);
        return value;
    }();
    return mode;
}

u64 BufferCache::FenceWritebackMaxBytes() {
    static const u64 bytes = [] {
        const char* env = std::getenv("ORBIS_FENCE_WRITEBACK_MAX_KB");
        const u64 kib = env ? std::strtoull(env, nullptr, 10) : 32;
        return std::clamp<u64>(kib, 1, 1024) * 1024;
    }();
    return bytes;
}

void BufferCache::AddShadowRange(VAddr addr, u64 size) {
    if (size == 0) {
        return;
    }
    std::scoped_lock lock{shadow_mutex};
    for (const auto& r : shadow_ranges) {
        if (r.first == addr && r.second == addr + size) {
            return;
        }
    }
    shadow_ranges.emplace_back(addr, addr + size);
    shadow_any.store(true, std::memory_order_release);
    std::printf("GPU: unified memory shadow result range [0x%llx, 0x%llx) (%llu B): GPU writes stay in "
                "its buffer, copied to guest memory at the completion label\n",
                static_cast<unsigned long long>(addr), static_cast<unsigned long long>(addr + size),
                static_cast<unsigned long long>(size));
    std::fflush(stdout);
}

bool BufferCache::IsShadowBinding(VAddr addr, u64 size) {
    if (!shadow_any.load(std::memory_order_acquire) || size == 0) {
        return false;
    }
    const VAddr end = addr + size;
    std::scoped_lock lock{shadow_mutex};
    for (const auto& r : shadow_ranges) {
        if (r.first <= addr && end <= r.second) {
            return true;
        }
        if (addr < r.second && r.first < end) {
            // Wider than the result: tracked as usual (the other bytes need their lock).
            if (shadow_stats.partial.fetch_add(1, std::memory_order_relaxed) < 5) {
                std::printf("UMM shadow: written binding [0x%llx, 0x%llx) only overlaps shadow range "
                            "[0x%llx, 0x%llx): tracked as usual\n",
                            static_cast<unsigned long long>(addr), static_cast<unsigned long long>(end),
                            static_cast<unsigned long long>(r.first),
                            static_cast<unsigned long long>(r.second));
                std::fflush(stdout);
            }
            return false;
        }
    }
    return false;
}

std::optional<BufferCache::ShadowCopy> BufferCache::RecordShadowCopy(VAddr dst, u64 size) {
    if (size == 0) {
        return std::nullopt;
    }
    const u64 first_block = dst >> block_shift;
    const u64 last_block = (dst + size - 1) >> block_shift;
    const auto* arena = GetArena(first_block, last_block);
    if (!arena || arena->cpu_addr > dst || arena->cpu_addr + arena->size_bytes < dst + size) {
        shadow_stats.no_buffer.fetch_add(1, std::memory_order_relaxed);
        return std::nullopt;
    }
    ShadowCopy copy{};
    copy.dst = dst;
    copy.size = size;
    copy.staging = staging_pool.Request((size + 63) & ~u64{63}, VideoCore::MemoryType::HostCached, 0, true);
    const vk::BufferCopy region{
        .srcOffset = dst - arena->cpu_addr,
        .dstOffset = copy.staging.offset,
        .size = size,
    };
    runtime.CopyBuffer(arena, copy.staging.buffer, std::span<const vk::BufferCopy>(&region, 1));
    shadow_stats.copies.fetch_add(1, std::memory_order_relaxed);
    return copy;
}

void BufferCache::ApplyShadowCopy(ShadowCopy& copy) {
    copy.staging.Invalidate();
    memory->TryWriteBacking(std::bit_cast<u8*>(copy.dst), copy.staging.mapped, copy.size);
    NoteGuestWrite(copy.dst, copy.size, EpochSource::Readback);
    // Runs on the GPU-completion thread; FreeDeferred touches large_caches without a lock, so it
    // goes to the recording thread like ApplyReadback's. Freed here directly (run
    // 20261130_205418), the pool raced the recorder: permanent freeze, recorder stuck in
    // vkQueueSubmit holding the submit lock.
    liverpool->SendOrderedCommand<false>(
        [this, staging = copy.staging] { staging_pool.FreeDeferred(staging); });
    shadow_stats.applied.fetch_add(1, std::memory_order_relaxed);
    MaybePrintShadowStats();
}

void BufferCache::MaybePrintShadowStats() {
    const s64 now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now().time_since_epoch())
                           .count();
    s64 last = shadow_stats.last_print.load(std::memory_order_relaxed);
    if (now_ms - last < 5000 || !shadow_stats.last_print.compare_exchange_strong(last, now_ms)) {
        return;
    }
    std::printf("UMM shadow results (5 s): %llu written bindings kept unlocked, %llu copies at labels, "
                "%llu applied, %llu without a GPU buffer (label written as usual), %llu partial overlaps\n",
                static_cast<unsigned long long>(shadow_stats.bindings.exchange(0)),
                static_cast<unsigned long long>(shadow_stats.copies.exchange(0)),
                static_cast<unsigned long long>(shadow_stats.applied.exchange(0)),
                static_cast<unsigned long long>(shadow_stats.no_buffer.exchange(0)),
                static_cast<unsigned long long>(shadow_stats.partial.exchange(0)));
    std::fflush(stdout);
}

bool BufferCache::CanWriteBackAtFence(VAddr device_addr, u32 size) {
    return FenceWritebackMode() != 0 && size != 0 && size <= FenceWritebackMaxBytes() &&
           !memory_tracker->IsRegionGpuModified(device_addr, size);
}

void BufferCache::RebuildWritebackRanges() {
    writeback_ranges.Clear();
    writeback_pending.ForEach([&](VAddr start, VAddr end) { writeback_ranges.Add(start, end - start); });
    for (const auto& batch : writeback_batches) {
        if (batch->applied) {
            continue;
        }
        for (const auto& range : batch->ranges) {
            writeback_ranges.Add(range.addr, range.size);
        }
    }
    writeback_any.store(!writeback_ranges.m_ranges_set.empty(), std::memory_order_release);
}

void BufferCache::CaptureSlowFaultPage(VAddr fault_addr, bool is_write) {
    // Runs in the fault path: only with ORBIS_FRAME_STATS (the slow fault report), and it
    // never waits for a lock (try_lock: a busy lock leaves the details out for this fault).
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_FRAME_STATS");
        return env && env[0] == '1';
    }();
    if (!enabled) {
        return;
    }
    const VAddr page = fault_addr & ~0xfffULL;
    struct Range {
        VAddr start;
        VAddr end;
    };
    boost::container::small_vector<Range, 4> ranges;
    {
        std::unique_lock ranges_lock{gpu_ranges_mutex, std::try_to_lock};
        if (!ranges_lock.owns_lock()) {
            tl_slow_fault_page_details.clear();
            return;
        }
        gpu_modified_ranges.ForEachIntervalInRange(page, 4096, [&](VAddr r_start, VAddr r_end) {
            if (ranges.size() < 4) {
                ranges.push_back({std::max(r_start, page), r_end});
            }
        });
    }

    std::string ranges_str;
    for (const auto& r : ranges) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), " [0x%llx-0x%llx)",
                      (unsigned long long)(r.start - page),
                      (unsigned long long)(r.end - page));
        ranges_str += buf;
    }
    if (ranges_str.empty()) {
        ranges_str = " none";
    }

    bool inside = false;
    for (const auto& r : ranges) {
        if (r.start <= fault_addr && fault_addr < r.end) {
            inside = true;
            break;
        }
    }

    std::string sharing_str;
    if (inside) {
        sharing_str = "true sharing";
    } else if (ranges.empty()) {
        sharing_str = "false sharing (no GPU ranges)";
    } else {
        u64 min_dist = ~0ull;
        bool before = false;
        for (const auto& r : ranges) {
            if (fault_addr < r.start) {
                u64 d = r.start - fault_addr;
                if (d < min_dist) {
                    min_dist = d;
                    before = true;
                }
            } else if (fault_addr >= r.end) {
                u64 d = fault_addr - r.end;
                if (d < min_dist) {
                    min_dist = d;
                    before = false;
                }
            }
        }
        char buf[64];
        std::snprintf(buf, sizeof(buf), "false sharing (%llu bytes %s)",
                      (unsigned long long)min_dist, before ? "before" : "after");
        sharing_str = buf;
    }

    std::string writer_str = ".";
    if (GpuWriteTraceEnabled()) {
        auto& t = WriteTrace();
        std::unique_lock lock{t.mutex, std::try_to_lock};
        if (!lock.owns_lock()) {
            tl_slow_fault_page_details.clear();
            return;
        }
        const size_t count = std::min(t.next, t.ring.size());
        const VAddr fault_page = page >> TRACKER_PAGE_BITS;
        const GpuWriteRecord* found = nullptr;
        for (size_t i = 1; i <= count; ++i) {
            const auto& r = t.ring[(t.next - i) % t.ring.size()];
            if ((r.addr >> TRACKER_PAGE_BITS) <= fault_page &&
                fault_page <= ((r.addr + r.size - 1) >> TRACKER_PAGE_BITS)) {
                found = &r;
                break;
            }
        }
        if (found) {
            if (found->shader == 0x434f5059ull) {
                writer_str = ", writer COPY.";
            } else if (found->shader == 0x46494c4cull) {
                writer_str = ", writer FILL.";
            } else if (found->shader == 0x47445320ull) {
                writer_str = ", writer GDS .";
            } else {
                char buf[48];
                std::snprintf(buf, sizeof(buf), ", writer %llx.", (unsigned long long)found->shader);
                writer_str = buf;
            }
        } else {
            writer_str = ", writer none.";
        }
    }

    const std::string thread_name = GetThreadName(GetCurrentThreadId());
    char line[256];
    std::snprintf(line, sizeof(line), "page 0x%llx: GPU ranges%s; %s at +0x%llx %s%s (thread '%s')",
                  (unsigned long long)page,
                  ranges_str.c_str(),
                  is_write ? "store" : "load",
                  (unsigned long long)(fault_addr - page),
                  sharing_str.c_str(),
                  writer_str.c_str(),
                  thread_name.c_str());

    tl_slow_fault_page_details = line;
}

bool BufferCache::TakeFaultEmulated() {
    const bool emulated = tl_fault_emulated;
    tl_fault_emulated = false;
    return emulated;
}

u64 BufferCache::GetLastWriterShader(VAddr addr) {
    if (!GpuWriteTraceEnabled()) {
        return 0;
    }
    auto& t = WriteTrace();
    std::unique_lock lock{t.mutex, std::try_to_lock};
    if (!lock.owns_lock()) {
        return 0;
    }
    const size_t count = std::min(t.next, t.ring.size());
    const VAddr fault_page = (addr & ~0xfffULL) >> TRACKER_PAGE_BITS;
    for (size_t i = 1; i <= count; ++i) {
        const auto& r = t.ring[(t.next - i) % t.ring.size()];
        if ((r.addr >> TRACKER_PAGE_BITS) <= fault_page &&
            fault_page <= ((r.addr + r.size - 1) >> TRACKER_PAGE_BITS)) {
            return r.shader;
        }
    }
    return 0;
}

void BufferCache::GetLastSlowFaultPageDetails(char* out, size_t size) {
    if (!out || size == 0) return;
    if (tl_slow_fault_page_details.empty()) {
        out[0] = '\0';
        return;
    }
    std::strncpy(out, tl_slow_fault_page_details.c_str(), size - 1);
    out[size - 1] = '\0';
}

void BufferCache::TakeOverWriteback(VAddr device_addr, u64 size) {
    bool changed = false;
    if (writeback_pending.Intersects(device_addr, size)) {
        // The tracked write marks these pages GPU-modified: the old path brings them back.
        writeback_pending.Subtract(device_addr, size);
        ++wb_stats.taken_over;
        changed = true;
    }
    for (auto& batch : writeback_batches) {
        for (const auto& range : batch->ranges) {
            if (range.addr < device_addr + size && device_addr < range.addr + range.size) {
                // Copied before this write: applying it later would put old bytes over newer
                // ones a download brings back.
                batch->stale.Add(device_addr, size);
                changed = true;
                break;
            }
        }
    }
    if (changed) {
        std::scoped_lock lock{writeback_mutex};
        RebuildWritebackRanges();
    }
}

void BufferCache::FenceWriteback() {
    const u32 mode = FenceWritebackMode();
    if (mode == 0) {
        return;
    }
    PrintWritebackStats();
    // Copies the GPU has finished land now, in order. Here, between commands, as WriteData's
    // stores do: a store into a write-protected page faults, and the handler must not run
    // inside a submission (as a deferred operation would).
    while (!writeback_batches.empty() && scheduler.IsFree(writeback_batches.front()->tick)) {
        const auto front = writeback_batches.front(); // alive while ApplyWriteback erases it
        ApplyWriteback(*front);
    }
    if (writeback_pending.m_ranges_set.empty()) {
        return;
    }
    auto batch = std::make_shared<WritebackBatch>();
    struct ArenaCopies {
        const Buffer* arena;
        boost::container::small_vector<vk::BufferCopy, 8> copies;
    };
    boost::container::small_vector<ArenaCopies, 2> per_arena;
    u64 total_size_bytes = 0;
    writeback_pending.ForEach([&](VAddr start, VAddr end) {
        // A range never spans two arena pages (an arena may, so copies stay per arena).
        for (VAddr addr = start; addr < end;) {
            const VAddr page_end = Common::AlignDown(addr, arena_page_size) + arena_page_size;
            const VAddr piece_end = std::min(end, page_end);
            const auto* arena = GetArena(addr >> block_shift, (piece_end - 1) >> block_shift);
            auto it = std::ranges::find(per_arena, arena, &ArenaCopies::arena);
            if (it == per_arena.end()) {
                per_arena.push_back({arena, {}});
                it = per_arena.end() - 1;
            }
            const u64 piece_size = piece_end - addr;
            it->copies.push_back(vk::BufferCopy{
                .srcOffset = addr - arena->cpu_addr,
                .dstOffset = total_size_bytes,
                .size = piece_size,
            });
            batch->ranges.push_back({addr, piece_size, total_size_bytes});
            constexpr u64 align = 64ULL;
            total_size_bytes += (piece_size + align - 1) & ~(align - 1ULL);
            addr = piece_end;
        }
    });
    // Held (not a ring slice) until ApplyWriteback frees it: read after the GPU is done with it.
    batch->staging =
        staging_pool.Request(total_size_bytes, VideoCore::MemoryType::HostCached, 0, true);
    for (auto& [arena, copies] : per_arena) {
        for (auto& copy : copies) {
            copy.dstOffset += batch->staging.offset;
        }
        runtime.CopyBuffer(arena, batch->staging.buffer, copies);
    }
    batch->tick = scheduler.CurrentTick();
    // The pending ranges are in flight now; writeback_ranges keeps them until applied.
    writeback_pending.Clear();
    writeback_batches.push_back(batch);
    ++wb_stats.batches;
    wb_stats.bytes += total_size_bytes;
    if (mode == 2) {
        // Strict: the bytes are in guest memory before the fence is signalled (every batch is
        // applied here, so this one is the only one in flight).
        scheduler.Finish();
        ApplyWriteback(*batch);
    }
    // Mode 1: applied by a later fence once the GPU is past batch->tick.
}

void BufferCache::ApplyWriteback(WritebackBatch& batch) {
    if (batch.applied) {
        return;
    }
    // First: a fault taken by the stores below must not apply this batch again.
    batch.applied = true;
    batch.staging.Invalidate();
    OrbisWriteLog::PathScope trace_path{OrbisWriteLog::Path::FenceWriteback};
    const auto write_guest = [&](VAddr addr, const u8* src, u64 size) {
        // Page by page. A page the GPU also writes through a tracked binding is protected: its
        // backing is written as downloads do. Any other page takes a plain store, so a guest
        // store on the same page is never caught by a lifted protection (it faults as usual,
        // or the page is writable already); a write-protected page costs the usual cheap
        // CPU-modified fault.
        while (size != 0) {
            const VAddr page_end = Common::AlignDown(addr, TRACKER_BYTES_PER_PAGE) + TRACKER_BYTES_PER_PAGE;
            const u64 piece = std::min<u64>(size, page_end - addr);
            if (memory_tracker->IsRegionGpuModified(addr, piece) ||
                memory->ClampRangeSize(addr, piece) != piece) {
                memory->TryWriteBacking(std::bit_cast<u8*>(addr), src, piece);
            } else {
                OrbisWriteLog::Trace(addr, src, piece, nullptr); // plain store, not via backing
                std::memcpy(std::bit_cast<void*>(addr), src, piece);
            }
            addr += piece;
            src += piece;
            size -= piece;
        }
    };
    for (const auto& range : batch.ranges) {
        const u8* base = batch.staging.mapped + range.staging_offset;
        u64 written = 0;
        batch.stale.ForEachNotInRange(range.addr, range.size, [&](VAddr addr, size_t size) {
            write_guest(addr, base + (addr - range.addr), size);
            written += size;
        });
        wb_stats.stale_bytes += range.size - written;
    }
    ++wb_stats.applied;
    staging_pool.FreeDeferred(batch.staging);
    std::erase_if(writeback_batches, [&](const auto& b) { return b.get() == &batch; });
    std::scoped_lock lock{writeback_mutex};
    RebuildWritebackRanges();
    BumpGuestWriteEpoch(EpochSource::Writeback);
}

void BufferCache::PrintWritebackStats() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_FRAME_STATS");
        return env && env[0] == '1';
    }();
    if (!enabled) {
        return;
    }
    static auto last = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (now - last < std::chrono::seconds(5)) {
        return;
    }
    last = now;
    std::printf("Fence write-back (5 s): %llu bindings untracked, %llu batches, %.1f KiB copied, "
                "%llu applied, %llu stale bytes skipped, %llu pending taken over by tracked "
                "writes; %zu batches in flight\n",
                static_cast<unsigned long long>(wb_stats.bindings),
                static_cast<unsigned long long>(wb_stats.batches), wb_stats.bytes / 1024.0,
                static_cast<unsigned long long>(wb_stats.applied),
                static_cast<unsigned long long>(wb_stats.stale_bytes),
                static_cast<unsigned long long>(wb_stats.taken_over), writeback_batches.size());
    wb_stats = {};
}

// ---- orbisport: Onion memory used by the GPU in place (ORBIS_ONION_HOST) ----

bool BufferCache::OnionHostEnabled() {
    // Option 2 permanently disabled: causes GPU device lost / hangs over PCIe
    return false;
}

const BufferCache::HostImport* BufferCache::FindHostImport(VAddr addr, u64 size) const {
    const u32 count = host_import_count.load(std::memory_order_acquire);
    for (u32 i = 0; i < count; ++i) {
        const auto& import = host_imports[i];
        if (addr >= import.begin && addr + size <= import.end) {
            return &import;
        }
    }
    return nullptr;
}

bool BufferCache::OverlapsHostImport(VAddr addr, u64 size) const {
    const u32 count = host_import_count.load(std::memory_order_acquire);
    for (u32 i = 0; i < count; ++i) {
        if (addr < host_imports[i].end && host_imports[i].begin < addr + size) {
            return true;
        }
    }
    return false;
}

void BufferCache::RecordOnionRange(VAddr addr, u64 size) {
    if (size == 0) {
        return;
    }
    const VAddr r_start = addr;
    const VAddr r_end = addr + size;
    std::scoped_lock lock{onion_ranges_mutex};
    onion_ranges.push_back({r_start, r_end});
    std::sort(onion_ranges.begin(), onion_ranges.end(),
              [](const OnionRange& a, const OnionRange& b) { return a.start < b.start; });
    std::vector<OnionRange> merged;
    merged.reserve(onion_ranges.size());
    for (const auto& r : onion_ranges) {
        if (merged.empty() || merged.back().end < r.start) {
            merged.push_back(r);
        } else {
            merged.back().end = std::max(merged.back().end, r.end);
        }
    }
    onion_ranges = std::move(merged);
    // Publish the lock-free copy (odd sequence while it changes).
    onion_seq.fetch_add(1, std::memory_order_acq_rel);
    const u32 n = static_cast<u32>(onion_ranges.size());
    if (n <= MaxOnionSnapshot) {
        std::copy(onion_ranges.begin(), onion_ranges.end(), onion_snapshot.begin());
    }
    onion_snapshot_count.store(n <= MaxOnionSnapshot ? n : MaxOnionSnapshot + 1,
                               std::memory_order_relaxed);
    onion_seq.fetch_add(1, std::memory_order_acq_rel);
}

bool BufferCache::OverlapsOnionRange(VAddr addr, u64 size) const {
    if (size == 0) {
        return false;
    }
    const VAddr r_start = addr;
    const VAddr r_end = addr + size;
    for (int attempt = 0; attempt < 8; ++attempt) {
        const u32 seq = onion_seq.load(std::memory_order_acquire);
        if (seq & 1) {
            continue;
        }
        const u32 n = onion_snapshot_count.load(std::memory_order_relaxed);
        if (n > MaxOnionSnapshot) {
            break;
        }
        bool hit = false;
        for (u32 i = 0; i < n; ++i) {
            const OnionRange r = onion_snapshot[i];
            if (r_start < r.end && r_end > r.start) {
                hit = true;
                break;
            }
            if (r.start >= r_end) {
                break;
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (onion_seq.load(std::memory_order_relaxed) == seq) {
            return hit;
        }
    }
    std::scoped_lock lock{onion_ranges_mutex};
    for (const auto& r : onion_ranges) {
        if (r_start < r.end && r_end > r.start) {
            return true;
        }
        if (r.start >= r_end) {
            break;
        }
    }
    return false;
}

void BufferCache::OnMapMemory(VAddr addr, u64 size) {
    uintptr_t start = 0, end = 0;
    int type = -1, direct = 0;
    if (runtime_memory_type(addr, &start, &end, &type, &direct) && direct && type == 0) {
        RecordOnionRange(addr, size);
    }
    if (!OnionHostEnabled()) {
        return;
    }
    if (!direct || type != 0 || size < (64ULL << 20)) {
        return; // only large direct WB_ONION (CPU-coherent) mappings
    }
    std::scoped_lock lock{host_import_mutex};
    if (OverlapsHostImport(addr, size)) {
        return;
    }
    const auto fail = [&](const char* why) {
        std::printf("GPU: Onion host memory 0x%llx (%llu MiB) NOT imported: %s; it keeps the "
                    "copied path (ORBIS_ONION_HOST)\n",
                    (unsigned long long)addr, (unsigned long long)(size >> 20), why);
    };
    if (!instance.IsExternalMemoryHostSupported()) {
        return fail("the driver has no VK_EXT_external_memory_host");
    }
    if (host_import_count.load(std::memory_order_relaxed) >= host_imports.size()) {
        return fail("too many imports");
    }
    const auto chain = instance.GetPhysicalDevice()
                           .getProperties2<vk::PhysicalDeviceProperties2,
                                           vk::PhysicalDeviceExternalMemoryHostPropertiesEXT>();
    const u64 align = chain.get<vk::PhysicalDeviceExternalMemoryHostPropertiesEXT>()
                          .minImportedHostPointerAlignment;
    if (align == 0 || addr % align != 0 || size % align != 0) {
        return fail("not aligned to the driver's import alignment");
    }
    const auto device = instance.GetDevice();
    constexpr auto handle_type = vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT;
    void* host_pointer = reinterpret_cast<void*>(addr);
    const auto [ptr_result, ptr_props] =
        device.getMemoryHostPointerPropertiesEXT(handle_type, host_pointer);
    if (ptr_result != vk::Result::eSuccess || ptr_props.memoryTypeBits == 0) {
        return fail("the driver cannot import this pointer");
    }
    const vk::ExternalMemoryBufferCreateInfo external_ci = {.handleTypes = handle_type};
    const vk::BufferCreateInfo buffer_ci = {
        .pNext = &external_ci,
        .size = size,
        .usage = AllFlags,
        .sharingMode = vk::SharingMode::eExclusive,
    };
    const auto [buffer_result, buffer] = device.createBuffer(buffer_ci);
    if (buffer_result != vk::Result::eSuccess) {
        return fail("buffer creation failed");
    }
    const auto requirements = device.getBufferMemoryRequirements(buffer);
    const u32 type_bits = requirements.memoryTypeBits & ptr_props.memoryTypeBits;
    if (type_bits == 0) {
        device.destroyBuffer(buffer);
        return fail("no memory type fits both the buffer and the pointer");
    }
    const vk::MemoryAllocateFlagsInfo flags_info = {
        .flags = vk::MemoryAllocateFlagBits::eDeviceAddress,
    };
    const vk::ImportMemoryHostPointerInfoEXT import_info = {
        .pNext = &flags_info,
        .handleType = handle_type,
        .pHostPointer = host_pointer,
    };
    const vk::MemoryAllocateInfo alloc_info = {
        .pNext = &import_info,
        .allocationSize = size,
        .memoryTypeIndex = static_cast<u32>(std::countr_zero(type_bits)),
    };
    const auto [memory_result, memory] = device.allocateMemory(alloc_info);
    if (memory_result != vk::Result::eSuccess) {
        device.destroyBuffer(buffer);
        return fail("memory import failed");
    }
    if (device.bindBufferMemory(buffer, memory, 0) != vk::Result::eSuccess) {
        device.destroyBuffer(buffer);
        device.freeMemory(memory);
        return fail("binding failed");
    }
    const vk::DeviceAddress bda =
        device.getBufferAddress(vk::BufferDeviceAddressInfo{.buffer = buffer});
    auto& import = host_imports[host_import_count.load(std::memory_order_relaxed)];
    import.begin = addr;
    import.end = addr + size;
    import.memory = memory;
    import.buffer = std::make_unique<Buffer>(instance, addr, size, buffer, bda);
    host_import_count.fetch_add(1, std::memory_order_release);
    std::printf("GPU: Onion host memory 0x%llx..0x%llx (%llu MiB) imported: the GPU uses the "
                "game's bytes in place, no copies or page tracking there (ORBIS_ONION_HOST=0 "
                "turns it off)\n",
                (unsigned long long)addr, (unsigned long long)(addr + size),
                (unsigned long long)(size >> 20));
}

std::pair<const Buffer*, u64> BufferCache::ObtainBufferForImage(VAddr device_addr, u32 size) {
    texture_cache.ResolveReadbacks(device_addr, size, true, ReadbackSource::BufferForImage);
    if (IsRegionGpuModified(device_addr, size)) {
        return ObtainBuffer(device_addr, size, false);
    }
    const auto staging = staging_pool.Request(size, VideoCore::MemoryType::HostUncached,
                                              instance.StorageMinAlignment());
    if (!OrbisToggle::Disabled(OrbisToggle::DeferredUploads)) {
        // spartanport: texture data is copied on the copy threads (streaming: 100+ MB per frame);
        // the upload reads the staging only after submission, which waits for the copies.
        constexpr u64 Chunk = 1_MB;
        for (u64 offset = 0; offset < staging.size; offset += Chunk) {
            const OrbisCopy::Item item{
                .run = &RunGuestCopy,
                .context = this,
                .source = device_addr + offset,
                .destination = reinterpret_cast<u64>(staging.mapped + offset),
                .size = std::min(Chunk, staging.size - offset),
                .extra = reinterpret_cast<u64>(staging.buffer),
            };
            if (staging.size < Chunk) {
                SmallGuestCopy(item);
            } else {
                OrbisCopy::Async([item] { item.run(item); });
            }
        }
        return {staging.buffer, staging.offset};
    }
    memory->CopySparseMemory(device_addr, staging.mapped, staging.size);
    staging.Flush();
    return {staging.buffer, staging.offset};
}

bool BufferCache::IsRegionCpuModified(VAddr addr, size_t size) {
    return memory_tracker->IsRegionCpuModified(addr, size);
}

bool BufferCache::IsRegionGpuModified(VAddr addr, size_t size) {
    // orbisport: Onion memory the GPU uses in place: shortcuts that copy guest memory when a
    // command is recorded (stream copies, ring bindings, CPU fills/copies) would read it before
    // earlier GPU work wrote it, so they take the buffer path, which binds the game's bytes.
    if (host_import_count.load(std::memory_order_relaxed) != 0 && OverlapsHostImport(addr, size)) {
        return true;
    }
    if (memory_tracker->IsRegionGpuModified(addr, size)) {
        return true;
    }
    // orbisport: GPU-written bytes on pages handed to the CPU (false sharing) are only valid on
    // the GPU: guest memory shortcuts must not use the guest's (stale) copy of them.
    if (gpu_snapshots_any.load(std::memory_order_acquire)) {
        std::scoped_lock ranges_lock{gpu_ranges_mutex};
        if (SnapshotOverlaps(addr, size)) {
            return true;
        }
    }
    // orbisport: bytes waiting for their fence-time write-back are newer on the GPU too: guest
    // memory shortcuts (stream copies, CPU fills and copies) must not use the guest's copy.
    if (!writeback_any.load(std::memory_order_acquire)) {
        return false;
    }
    std::scoped_lock lock{writeback_mutex};
    return writeback_ranges.Intersects(addr, size);
}

void BufferCache::ProcessFaultBuffer() {
    fault_manager->ProcessFaultBuffer();
}

void BufferCache::SynchronizeDmaBuffers() {
    for (const auto& range : resident_ranges) {
        const u64 page = range.start >> (arena_page_bits - block_shift);
        const VAddr device_addr = range.start << block_shift;
        const u64 size = (range.end - range.start) << block_shift;
        SynchronizeMemory(address_space[page], device_addr, size, false, false);
    }
}

const Buffer* BufferCache::GetArena(u64 first_block, u64 last_block) {
    const u64 first_page = first_block >> blocks_per_arena_page_shift;
    const u64 last_page = last_block >> blocks_per_arena_page_shift;
    ASSERT_MSG(last_page - first_page <= 1,
               "Buffer request cannot span more than two VA arena pages");

    const auto* first_arena = address_space[first_page];
    const auto* last_arena = address_space[last_page];
    if (first_arena == last_arena) {
        if (!first_arena) {
            const u64 base_block = Common::AlignDownPow2<u64>(first_block, blocks_per_arena_page);
            const u64 num_pages = last_page - first_page + 1;
            const auto* new_arena =
                &arenas.emplace_back(instance, base_block << block_shift,
                                     num_pages << arena_page_bits, MemoryType::Sparse);
            address_space[first_page] = new_arena;
            address_space[last_page] = new_arena;
        }
        return address_space[first_page];
    }

    LOG_WARNING(Render, "Migrating arena");

    const u64 first_addr = first_arena ? first_arena->cpu_addr : (first_page << arena_page_bits);
    const u64 first_size = first_arena ? first_arena->size_bytes : arena_page_size;
    const u64 last_size = last_arena ? last_arena->size_bytes : arena_page_size;

    const u64 base_block = first_addr >> block_shift;
    const u64 total_size = first_size + last_size;
    const u64 end_block = (first_addr + total_size) >> block_shift;
    auto* new_arena = &arenas.emplace_back(instance, first_addr, total_size, MemoryType::Sparse);
    auto* bind = BindsForArena(new_arena);
    resident_ranges.ForEachInRange(base_block, end_block, [&](const Backing& backing) {
        const u64 start = std::max(base_block, backing.start);
        const u64 end = std::min(end_block, backing.end);
        bind->binds.push_back(vk::SparseMemoryBind{
            .resourceOffset = (start - base_block) << block_shift,
            .size = (end - start) << block_shift,
            .memory = backing.memory,
            .memoryOffset = backing.offset + ((start - backing.start) << block_shift),
        });
    });

    u64 base_page = first_addr >> arena_page_bits;
    for (u32 page = 0; page < (first_size >> arena_page_bits); ++page) {
        address_space[base_page + page] = new_arena;
    }
    base_page = last_page;
    for (u32 page = 0; page < (last_size >> arena_page_bits); ++page) {
        address_space[base_page + page] = new_arena;
    }
    return new_arena;
}

static std::atomic<u64> s_arena_residency{0};

// orbisport (2026-11-14, ORBIS_ARENA_GROWTH=1): who makes guest memory resident. The GPU thread
// tags each residency request (shader hash of a binding, 'DMA', 'FAULT', 0 = other); EnsureResident
// adds the newly resident bytes per tag; every 5 s the top sources are printed.
void SetArenaGrowthSource(u64 tag) {
    t_arena_source = tag;
}
static bool ArenaGrowthTrace() {
    static const bool on = [] {
        const char* e = std::getenv("ORBIS_ARENA_GROWTH");
        return e && e[0] == '1';
    }();
    return on;
}
static void NoteArenaGrowth(u64 bytes) {
    static std::mutex mutex;
    static std::unordered_map<u64, u64> by_source;
    static auto last = std::chrono::steady_clock::now();
    std::scoped_lock lock{mutex};
    by_source[t_arena_source] += bytes;
    const auto now = std::chrono::steady_clock::now();
    if (now - last < std::chrono::seconds(5)) {
        return;
    }
    last = now;
    std::vector<std::pair<u64, u64>> top(by_source.begin(), by_source.end());
    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    u64 total = 0;
    for (const auto& [tag, b] : top) {
        total += b;
    }
    std::printf("Arena growth (5 s): %llu MiB new;", (unsigned long long)(total >> 20));
    for (size_t i = 0; i < std::min<size_t>(10, top.size()); ++i) {
        const u64 tag = top[i].first;
        if (tag == 0x444D41) {
            std::printf(" DMA windows");
        } else if (tag == 0x4641554C54) {
            std::printf(" faults");
        } else if (tag == 0) {
            std::printf(" other");
        } else {
            std::printf(" shader %08llx", (unsigned long long)(tag & 0xFFFFFFFF));
        }
        std::printf(" %llu KiB;", (unsigned long long)(top[i].second >> 10));
    }
    std::printf("\n");
    std::fflush(stdout);
    by_source.clear();
}

u64 GetArenaResidency() {
    return s_arena_residency.load(std::memory_order_relaxed);
}

void BufferCache::EnsureResident(const Buffer* arena, u64 first_block, u64 last_block) {
    if (GmmEnabled()) {
        GmmStamp(first_block, last_block);
    }
    u32 resident_blocks{};
    IntervalList bind_ranges;
    resident_ranges.ForEachGap(first_block, last_block + 1, [&](u64 start, u64 end) {
        resident_blocks += end - start;
        bind_ranges.Add({start, end});
    });

    if (bind_ranges.Empty()) {
        return;
    }
    // orbisport (lazy residency): blocks left unbacked as all-zero that are backed now get every
    // byte uploaded (new device memory is not zeroed and their pages are clean).
    {
        boost::container::small_vector<std::pair<VAddr, VAddr>, 4> revived;
        {
            std::scoped_lock zero_lock{zero_mutex};
            for (const auto& range : bind_ranges) {
                const VAddr a = range.start << block_shift, b = range.end << block_shift;
                if (zero_ranges.Intersects(a, b - a)) {
                    zero_ranges.ForEachInRange(a, b - a, [&](VAddr s, VAddr e) {
                        revived.emplace_back(s, e);
                    });
                    zero_ranges.Subtract(a, b - a);
        residency_gen.fetch_add(1, std::memory_order_release);
                }
            }
        }
        for (const auto& [s, e] : revived) {
            zero_bytes.fetch_sub(e - s, std::memory_order_relaxed);
            memory_tracker->MarkRegionAsCpuModified(s, e - s);
        }
    }
    OrbisStats::Timer timer{OrbisStats::t_resident};
    if (ArenaGrowthTrace()) {
        NoteArenaGrowth(u64{resident_blocks} << block_shift);
    }
    if (GmmEnabled()) {
        GmmBindRanges(arena, bind_ranges, resident_blocks);
        return;
    }

    const vk::MemoryAllocateInfo alloc_info = {
        .allocationSize = resident_blocks << block_shift,
        .memoryTypeIndex = arena_memory_type_index,
    };
    // orbisport (diagnostic, inFamous out of video memory 2026-10-26): guest memory made resident
    // in the arenas is never released, so this is the VRAM the GPU's view of guest memory takes.
    // One line per 256 MiB crossed, with the request that crossed it.
    {
        const u64 before = s_arena_residency.fetch_add(alloc_info.allocationSize);
        const u64 after = before + alloc_info.allocationSize;
        if ((after >> 28) != (before >> 28) || alloc_info.allocationSize >= (64ull << 20)) {
            std::printf("Arena residency: %llu MiB of guest memory resident in VRAM (+%llu MiB for "
                        "0x%llx..0x%llx)\n",
                        (unsigned long long)(after >> 20),
                        (unsigned long long)(alloc_info.allocationSize >> 20),
                        (unsigned long long)(first_block << block_shift),
                        (unsigned long long)((last_block + 1) << block_shift));
            std::fflush(stdout);
        }
    }
    const auto device_memory = Vulkan::Check(instance.GetDevice().allocateMemory(alloc_info));

    boost::container::small_vector<vk::BufferCopy, 8> copies;
    const auto staging =
        staging_pool.Request(resident_blocks * sizeof(vk::DeviceAddress), MemoryType::HostUncached);

    u64 memory_offset{};
    ArenaBinds* binds = BindsForArena(arena);
    auto* bda_addrs = reinterpret_cast<vk::DeviceAddress*>(staging.mapped);
    u64 offset = staging.offset;
    for (const auto& range : bind_ranges) {
        Backing backing;
        backing.start = range.start;
        backing.end = range.end;
        backing.memory = device_memory;
        backing.offset = memory_offset;
        resident_ranges.Add(backing);
    residency_gen.fetch_add(1, std::memory_order_release);

        LOG_INFO(Render, "Making range start={}, end={} resident", backing.start, backing.end);

        const auto& bind = binds->binds.emplace_back(vk::SparseMemoryBind{
            .resourceOffset = (range.start << block_shift) - arena->cpu_addr,
            .size = (range.end - range.start) << block_shift,
            .memory = device_memory,
            .memoryOffset = memory_offset,
        });
        memory_offset += bind.size;

        for (u32 block = 0; block < bind.size; block += block_size) {
            *(bda_addrs++) = arena->BufferDeviceAddress() + bind.resourceOffset + block;
        }
        const u64 copy_size = (backing.end - backing.start) * sizeof(vk::DeviceAddress);
        copies.emplace_back(offset, backing.start * sizeof(vk::DeviceAddress), copy_size);
        offset += copy_size;
    }

    staging.Flush();
    runtime.CopyBuffer(staging.buffer, bda_pagetable_buffer.get(), copies);
}

// ---- orbisport GMM: growing memory management for the buffer arenas ----

bool BufferCache::GmmEnabled() {
    static const bool enabled = [] {
        const char* e = std::getenv("ORBIS_GMM");
        return e && e[0] == '1';
    }();
    return enabled;
}

static void GmmNoteResidency(s64 delta, u64 first_block, u64 end_block, u32 block_shift) {
    const u64 before = s_arena_residency.fetch_add(static_cast<u64>(delta));
    const u64 after = before + static_cast<u64>(delta);
    if (delta > 0 && (after >> 28) != (before >> 28)) {
        std::printf("Arena residency: %llu MiB of guest memory resident in VRAM (+%llu MiB for "
                    "0x%llx..0x%llx)\n",
                    (unsigned long long)(after >> 20), (unsigned long long)(u64(delta) >> 20),
                    (unsigned long long)(first_block << block_shift),
                    (unsigned long long)(end_block << block_shift));
        std::fflush(stdout);
    }
}

static u32 GmmNowMs() {
    using namespace std::chrono;
    static const auto start = steady_clock::now();
    return static_cast<u32>(duration_cast<milliseconds>(steady_clock::now() - start).count());
}

bool BufferCache::GmmLogOn() {
    static const bool on = [] {
        const char* e = std::getenv("ORBIS_GMM_LOG");
        return e && e[0] == '1';
    }();
    return on;
}

u32 BufferCache::GmmWatchHash() {
    static const u32 hash = [] {
        const char* e = std::getenv("ORBIS_GMM_WATCH_CS");
        return e && *e ? static_cast<u32>(std::strtoul(e, nullptr, 16)) : 0u;
    }();
    return hash;
}

void BufferCache::GmmWatchNote(VAddr start, u64 bytes, char kind) {
    if (!GmmEnabled() || !bytes || !start) {
        return;
    }
    const u8 bit = kind == 'R' ? 1 : kind == 'W' ? 2 : kind == '1' ? 4 : kind == '2' ? 8 : 16;
    const u32 shift = block_shift + gmm_blocks_per_chunk_shift;
    const u64 first = start >> shift;
    const u64 last = std::min<u64>((start + bytes - 1) >> shift, first + 4095);   // <= 8 GiB
    const u32 now = GmmNowMs();
    std::scoped_lock lock{gmm_watch_mutex};
    for (u64 c = first; c <= last; ++c) {
        GmmWatch& w = gmm_watch[c];
        w.ms = now;
        w.kinds |= bit;
        w.lo = std::min(w.lo, start);
        w.hi = std::max(w.hi, start + bytes);
    }
}

std::string BufferCache::GmmWatchText(u64 chunk) {
    std::scoped_lock lock{gmm_watch_mutex};
    const auto it = gmm_watch.find(chunk);
    if (it == gmm_watch.end()) {
        return {};
    }
    const GmmWatch& w = it->second;
    char text[160];
    std::snprintf(text, sizeof(text), "watched cs %08x %u ms ago via%s%s%s%s%s [%#llx..%#llx)", GmmWatchHash(),
                  GmmNowMs() - w.ms, w.kinds & 1 ? " V#-read" : "", w.kinds & 2 ? " V#-write" : "",
                  w.kinds & 4 ? " ptr-L1" : "", w.kinds & 8 ? " ptr-L2" : "", w.kinds & 16 ? " ptr-L3" : "",
                  (unsigned long long)w.lo, (unsigned long long)w.hi);
    return text;
}

void BufferCache::GmmStamp(u64 first_block, u64 last_block) {
    const u64 tick = scheduler.CurrentTick();
    const u32 now_ms = GmmNowMs();
    const u64 first = first_block >> gmm_blocks_per_chunk_shift;
    const u64 last = std::min<u64>(last_block >> gmm_blocks_per_chunk_shift, gmm_last_use.size() - 1);
    for (u64 c = first; c <= last; ++c) {
        gmm_last_use[c] = tick;
        gmm_last_frame[c] = now_ms;
        if (gmm_fault_in) {
            gmm_pinned[c] = 1;   // a shader faulted on it: pointer-reached memory stays resident
        }
    }
}

bool BufferCache::GmmTouchResident(VAddr start, VAddr end) {
    const u64 first_block = start >> block_shift;
    const u64 last_block = (end - 1) >> block_shift;
    if (!resident_ranges.Contains(first_block, last_block + 1)) {
        return false;
    }
    // Access bit: a shader reached it through a pointer. Pinned: evicted pointer-reached memory
    // reads 0 until it faults back in, and GoT's terrain compute b5500bd4 ran away on such zeros
    // (device lost after every eviction round, also with stamps from access bits).
    gmm_fault_in = true;
    GmmStamp(first_block, last_block);
    gmm_fault_in = false;
    return true;
}

bool BufferCache::FixupRangeResident(VAddr start, VAddr end) {
    if (end <= start) {
        return false;
    }
    const u64 first_block = start >> block_shift;
    const u64 last_block = (end - 1) >> block_shift;
    if (!resident_ranges.Contains(first_block, last_block + 1)) {
        return false;
    }
    if (GmmEnabled() && !gmm_last_use.empty()) {
        gmm_fault_in = true; // pinned: pointer-reached memory stays resident (as GmmTouchResident)
        GmmStamp(first_block, last_block);
        gmm_fault_in = false;
    }
    return true;
}

BufferCache::GmmChunk& BufferCache::GmmChunkFor(u64 chunk) {
    GmmChunk& c = gmm_chunks[chunk];
    if (c.memory) {
        return c;
    }
    // A released chunk comes back. Its host view stays: the blocks this binding does not rebind keep
    // pointing at it (GmmBindRanges retires it once every block is bound again). They were set to 0
    // here before: a binding rebinding 1 of 32 blocks left 31 reading zeros through pointers, and
    // GoT's terrain compute b5500bd4 lost the device seconds after such revivals (run 213818).
    const u64 bytes = u64{block_size} << gmm_blocks_per_chunk_shift;
    u32 pool = 0, slot = 0;
    if (!GmmAllocSlot(false, pool, slot)) {
        // Reclaim completed slot frees, empty VRAM pools, and cold clean chunks before failing.
        const auto device = instance.GetDevice();
        const auto reclaim_pools = [&] {
            std::erase_if(gmm_slot_frees, [&](const GmmSlotFree& f) {
                if (!scheduler.IsFree(f.tick)) {
                    return false;
                }
                gmm_pools[f.host][f.pool].free_slots.push_back(f.slot);
                return true;
            });
            bool spare = false;
            for (auto& p : gmm_pools[0]) {
                if (!p.memory || p.free_slots.size() < GmmSlotsPerPool(false)) {
                    continue;
                }
                if (!spare) {
                    spare = true;
                    continue;
                }
                device.freeMemory(p.memory);
                p.memory = vk::DeviceMemory{};
                p.free_slots.clear();
                ++gmm_pools_freed;
            }
        };
        reclaim_pools();
        if (!GmmAllocSlot(false, pool, slot)) {
            if (arena_host_memory_type_index != ~0u) {
                GmmMove(bytes * GmmSlotsPerPool(false) * 2, 500, true);
            } else {
                GmmEvictClean(bytes * GmmSlotsPerPool(false) * 2, 500);
            }
            reclaim_pools();
            if (!GmmAllocSlot(false, pool, slot) && !gmm_slot_frees.empty()) {
                scheduler.Finish();
                reclaim_pools();
            }
        }
        if (!GmmAllocSlot(false, pool, slot)) {
            ++gmm_stats.alloc_failures;
            ASSERT_MSG(false, "GMM: no VRAM for an arena chunk pool");
        }
    }
    c.memory = gmm_pools[0][pool].memory;
    c.pool = pool;
    c.slot = slot;
    c.offset = u64{slot} * bytes;
    (c.host ? gmm_host_bytes : gmm_device_bytes) += bytes;
    const u64 first_block = chunk << gmm_blocks_per_chunk_shift;
    GmmNoteResidency(static_cast<s64>(bytes), first_block,
                     first_block + (u64{1} << gmm_blocks_per_chunk_shift), block_shift);
    return c;
}

void BufferCache::GmmBindRanges(const Buffer* arena, const IntervalList<Interval>& ranges, u32 blocks) {
    boost::container::small_vector<vk::BufferCopy, 8> copies;
    const auto staging = staging_pool.Request(blocks * sizeof(vk::DeviceAddress), MemoryType::HostUncached);
    ArenaBinds* binds = BindsForArena(arena);
    auto* bda_addrs = reinterpret_cast<vk::DeviceAddress*>(staging.mapped);
    u64 offset = staging.offset;
    const u64 chunk_blocks = u64{1} << gmm_blocks_per_chunk_shift;
    // Diagnostics: released chunks coming back, and how many of their blocks this binding rebinds
    // (GmmChunkFor zeroes the page table of the whole chunk; unbound blocks then read 0).
    boost::container::small_vector<std::pair<u64, u64>, 4> revived;   // chunk, blocks bound now
    for (const auto& range : ranges) {
        for (u64 start = range.start; start < range.end;) {
            const u64 chunk = start >> gmm_blocks_per_chunk_shift;
            const u64 chunk_first = chunk << gmm_blocks_per_chunk_shift;
            const u64 end = std::min(range.end, chunk_first + chunk_blocks);
            if (GmmLogOn()) {
                if (gmm_released_ms.contains(chunk) && !gmm_chunks[chunk].memory) {
                    revived.emplace_back(chunk, 0);
                }
                for (auto& [rc, n] : revived) {
                    if (rc == chunk) {
                        n += end - start;
                    }
                }
            }
            GmmChunk& c = GmmChunkFor(chunk);
            Backing backing;
            backing.start = start;
            backing.end = end;
            backing.memory = c.memory;
            backing.offset = c.offset + ((start - chunk_first) << block_shift);
            resident_ranges.Add(backing);
            c.bound_blocks += static_cast<u32>(end - start);
            // Every block of a revived chunk bound again (this binding's page-table entries replace
            // the view's): the view retires once the GPU is past this tick.
            if (c.bound_blocks >= chunk_blocks) {
                if (const auto it = gmm_host_views.find(chunk); it != gmm_host_views.end()) {
                    gmm_slot_frees.push_back({1, it->second.pool, it->second.slot, scheduler.CurrentTick()});
                    gmm_host_views.erase(it);
                }
            }
            const auto& bind = binds->binds.emplace_back(vk::SparseMemoryBind{
                .resourceOffset = (start << block_shift) - arena->cpu_addr,
                .size = (end - start) << block_shift,
                .memory = c.memory,
                .memoryOffset = backing.offset,
            });
            for (u64 b = 0; b < bind.size; b += block_size) {
                *(bda_addrs++) = arena->BufferDeviceAddress() + bind.resourceOffset + b;
            }
            const u64 copy_size = (end - start) * sizeof(vk::DeviceAddress);
            copies.emplace_back(offset, start * sizeof(vk::DeviceAddress), copy_size);
            offset += copy_size;
            start = end;
        }
    }
    for (const auto& [chunk, bound] : revived) {
        if (gmm_log_lines >= 4000) {
            break;
        }
        ++gmm_log_lines;
        const auto it = gmm_released_ms.find(chunk);
        const std::string watch = GmmWatchText(chunk);
        std::printf("GMM revive %#llx: %u ms after release, %llu of %llu blocks bound%s, by %s (source %#llx)%s%s\n",
                    (unsigned long long)((chunk << gmm_blocks_per_chunk_shift) << block_shift),
                    it != gmm_released_ms.end() ? GmmNowMs() - it->second : 0u,
                    (unsigned long long)bound, (unsigned long long)chunk_blocks,
                    bound < chunk_blocks ? " (partial: the rest keeps reading the host view)" : "",
                    gmm_fault_in ? "FAULT" : "binding", (unsigned long long)t_arena_source,
                    watch.empty() ? "" : "; ", watch.c_str());
    }
    if (!revived.empty()) {
        std::fflush(stdout);
    }
    residency_gen.fetch_add(1, std::memory_order_release);
    staging.Flush();
    runtime.CopyBuffer(staging.buffer, bda_pagetable_buffer.get(), copies);
}

u64 BufferCache::GmmMove(u64 want, u32 min_frames, bool to_host) {
    // Disabled with pooled chunk memory (the moves below free a chunk's whole allocation). The
    // sparse tier is unavailable on NVIDIA anyway (the arenas take device memory only); released
    // chunks are served from system memory through the page table instead (host views).
    if (true) {
        return 0;
    }
    const u32 target_type = to_host ? arena_host_memory_type_index : arena_memory_type_index;
    if (target_type == ~0u) {
        return 0;
    }
    const u64 chunk_bytes = u64{block_size} << gmm_blocks_per_chunk_shift;
    const u64 chunk_blocks = u64{1} << gmm_blocks_per_chunk_shift;
    // Candidates: to_host = VRAM chunks unused for min_frames, coldest first; else system-memory
    // chunks used within min_frames, hottest first. The GPU must be past their last use.
    std::vector<std::pair<u32, u64>> candidates;   // last frame, chunk
    for (const auto& [chunk, c] : gmm_chunks) {
        if (!c.memory || c.host != !to_host || gmm_pinned[chunk]) {
            continue;
        }
        const u32 frame = gmm_last_frame[chunk];
        const u32 age = GmmNowMs() - frame;
        if ((to_host ? age < min_frames : age >= min_frames) || !scheduler.IsFree(gmm_last_use[chunk])) {
            continue;
        }
        candidates.emplace_back(frame, chunk);
    }
    if (candidates.empty()) {
        return 0;
    }
    if (to_host) {
        std::ranges::sort(candidates);
    } else {
        std::ranges::sort(candidates, std::greater{});
    }
    const auto device = instance.GetDevice();
    const auto make_buffer = [&](vk::DeviceMemory memory, u32 type, vk::BufferUsageFlags usage) -> vk::Buffer {
        const vk::BufferCreateInfo ci = {
            .size = chunk_bytes,
            .usage = usage,
            .sharingMode = vk::SharingMode::eExclusive,
        };
        const auto [result, buffer] = device.createBuffer(ci);
        if (result != vk::Result::eSuccess) {
            return {};
        }
        const auto reqs = device.getBufferMemoryRequirements(buffer);
        if (!(reqs.memoryTypeBits & (1u << type)) || reqs.size > chunk_bytes ||
            device.bindBufferMemory(buffer, memory, 0) != vk::Result::eSuccess) {
            device.destroyBuffer(buffer);
            return {};
        }
        return buffer;
    };
    struct Move {
        u64 chunk;
        vk::DeviceMemory from, to;
    };
    std::vector<Move> moves;
    u64 moved = 0;
    scheduler.EndRendering();
    for (const auto& [frame, chunk] : candidates) {
        if (moved >= want) {
            break;
        }
        GmmChunk& c = gmm_chunks[chunk];
        const vk::MemoryAllocateInfo alloc_info = {
            .allocationSize = chunk_bytes,
            .memoryTypeIndex = target_type,
        };
        const auto [result, to] = device.allocateMemory(alloc_info);
        if (result != vk::Result::eSuccess) {
            break;   // the target tier is full
        }
        const u32 from_type = c.host ? arena_host_memory_type_index : arena_memory_type_index;
        const vk::Buffer src = make_buffer(c.memory, from_type, vk::BufferUsageFlagBits::eTransferSrc);
        const vk::Buffer dst = make_buffer(to, target_type, vk::BufferUsageFlagBits::eTransferDst);
        if (!src || !dst) {
            if (src) device.destroyBuffer(src);
            if (dst) device.destroyBuffer(dst);
            device.freeMemory(to);
            continue;
        }
        // The whole chunk, in command stream order after everything recorded so far.
        const auto cmdbuf = scheduler.CommandBuffer();
        const vk::MemoryBarrier2 before = {
            .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
            .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eTransfer,
            .dstAccessMask = vk::AccessFlagBits2::eTransferRead,
        };
        cmdbuf.pipelineBarrier2(vk::DependencyInfo{.memoryBarrierCount = 1, .pMemoryBarriers = &before});
        cmdbuf.copyBuffer(src, dst, vk::BufferCopy{.srcOffset = 0, .dstOffset = 0, .size = chunk_bytes});
        gmm_temp_buffers.push_back({src, 0});
        gmm_temp_buffers.push_back({dst, 0});
        moves.push_back({chunk, c.memory, to});
        moved += chunk_bytes;
    }
    if (moves.empty()) {
        return 0;
    }
    // The copies complete before the re-binds: these run on the sparse queue ahead of the next
    // submit, which does not wait for earlier GPU work.
    scheduler.Finish();
    const u64 tick = scheduler.CurrentTick();
    for (auto& temp : gmm_temp_buffers) {
        if (!temp.tick) {
            temp.tick = tick;
        }
    }
    for (const auto& move : moves) {
        const u64 first_block = move.chunk << gmm_blocks_per_chunk_shift;
        const u64 end_block = first_block + chunk_blocks;
        const VAddr addr = first_block << block_shift;
        const Buffer* arena = address_space[addr >> arena_page_bits];
        GmmChunk& c = gmm_chunks[move.chunk];
        boost::container::small_vector<Backing, 8> runs;
        resident_ranges.ForEachInRange(first_block, end_block, [&](const Backing& backing) {
            if (backing.memory == move.from) {
                const u64 s = std::max(backing.start, first_block), e = std::min(backing.end, end_block);
                runs.push_back(backing.SubRange(s, e));
            }
        });
        if (arena) {
            ArenaBinds* binds = BindsForArena(arena);
            for (Backing run : runs) {
                const u64 mem_offset = (run.start - first_block) << block_shift;
                binds->binds.emplace_back(vk::SparseMemoryBind{
                    .resourceOffset = (run.start << block_shift) - arena->cpu_addr,
                    .size = (run.end - run.start) << block_shift,
                    .memory = move.to,
                    .memoryOffset = mem_offset,
                });
                resident_ranges.Remove(run.start, run.end);
                run.memory = move.to;
                run.offset = mem_offset;
                resident_ranges.Add(run);
            }
        }
        // The old memory goes once the submit that waits on the re-bind has completed. The GPU
        // addresses (arena + offset) do not change: the page table stays as it is.
        gmm_pending_free.push_back({move.from, tick});
        (c.host ? gmm_host_bytes : gmm_device_bytes) -= chunk_bytes;
        c.host = to_host;
        c.memory = move.to;
        (c.host ? gmm_host_bytes : gmm_device_bytes) += chunk_bytes;
        GmmNoteResidency(to_host ? -static_cast<s64>(chunk_bytes) : static_cast<s64>(chunk_bytes),
                         first_block, end_block, block_shift);
        if (to_host) {
            ++gmm_stats.evicted_chunks;
            gmm_stats.evicted_bytes += chunk_bytes;
        } else {
            ++gmm_stats.promoted_chunks;
        }
    }
    residency_gen.fetch_add(1, std::memory_order_release);
    return moved;
}

u64 BufferCache::GmmEvictClean(u64 want, u32 min_frames) {
    const u64 chunk_bytes = u64{block_size} << gmm_blocks_per_chunk_shift;
    const u64 chunk_blocks = u64{1} << gmm_blocks_per_chunk_shift;
    // Cold chunks from the least-occupied pools first, oldest first within a pool occupancy: a
    // released slot only lowers the heap once its whole pool is free (run 215620: 200-250 MiB in
    // free slots, 1 pool freed in 3 minutes).
    std::vector<std::tuple<u32, u32, u64>> candidates;   // pool occupancy, last use (ms), chunk
    for (const auto& [chunk, c] : gmm_chunks) {
        if (!c.memory) {
            continue;
        }
        const u32 frame = gmm_last_frame[chunk];
        if (GmmNowMs() - frame < min_frames || !scheduler.IsFree(gmm_last_use[chunk])) {
            continue;
        }
        const u32 used = c.host ? 0u
                                : GmmSlotsPerPool(false) - static_cast<u32>(gmm_pools[0][c.pool].free_slots.size());
        candidates.emplace_back(used, frame, chunk);
    }
    std::ranges::sort(candidates);
    u64 freed = 0;
    u32 written_back = 0;
    struct Released {
        u64 chunk;
        u32 age_ms;
        u32 bound;
        bool gpu_written;
        bool pinned;
    };
    std::vector<Released> released;   // diagnostics (ORBIS_GMM_LOG)
    for (const auto& [occupancy, frame, chunk] : candidates) {
        (void)occupancy;
        if (freed >= want) {
            break;
        }
        const u64 first_block = chunk << gmm_blocks_per_chunk_shift;
        const u64 end_block = first_block + chunk_blocks;
        const VAddr addr = first_block << block_shift;
        const Buffer* arena = address_space[addr >> arena_page_bits];
        if (!arena) {
            continue;
        }
        // GPU-written bytes live only in VRAM: written back to guest memory first (synchronous),
        // so the host view and the next upload see them. Bounded per round (each one waits).
        const bool gpu_written = memory_tracker->IsRegionGpuModified(addr, chunk_bytes);
        if (gpu_written) {
            if (written_back >= 16) {
                continue;
            }
            DownloadMemory(arena, addr, chunk_bytes);
            ++written_back;
            ++gmm_stats.written_back;
        }
        // Pointer reads of the released chunk read its guest pages directly (host view); a chunk
        // whose pages cannot be imported stays.
        // Always a fresh copy: a view left from a partial revival is an older snapshot (it retires
        // once the GPU is past this tick; the page-table writes below replace its entries).
        GmmHostView view{};
        if (!GmmMakeHostView(chunk, view)) {
            continue;
        }
        if (const auto old = gmm_host_views.find(chunk); old != gmm_host_views.end()) {
            gmm_slot_frees.push_back({1, old->second.pool, old->second.slot, scheduler.CurrentTick()});
            old->second = view;
        } else {
            gmm_host_views.emplace(chunk, view);
        }
        GmmChunk& c = gmm_chunks[chunk];
        if (GmmLogOn()) {
            released.push_back({chunk, GmmNowMs() - frame, 0, gpu_written, gmm_pinned[chunk] != 0});
            gmm_released_ms[chunk] = GmmNowMs();
        }
        ArenaBinds* binds = BindsForArena(arena);
        boost::container::small_vector<std::pair<u64, u64>, 8> runs;
        resident_ranges.ForEachInRange(first_block, end_block, [&](const Backing& backing) {
            if (backing.memory == c.memory) {
                runs.emplace_back(std::max(backing.start, first_block), std::min(backing.end, end_block));
            }
        });
        for (const auto& [s, e] : runs) {
            binds->binds.emplace_back(vk::SparseMemoryBind{
                .resourceOffset = (s << block_shift) - arena->cpu_addr,
                .size = (e - s) << block_shift,
                .memory = {},
                .memoryOffset = 0,
            });
            resident_ranges.Remove(s, e);
            if (GmmLogOn()) {
                released.back().bound += static_cast<u32>(e - s);
            }
        }
        // The whole chunk reads the view: also blocks an earlier view still served (a partial
        // revival) and blocks never made resident (they read the guest bytes instead of faulting).
        GmmWritePageTable(first_block, end_block, view.bda);
        memory_tracker->MarkRegionAsCpuModified(addr, chunk_bytes);   // re-uploaded when used again
        gmm_slot_frees.push_back({0, c.pool, c.slot, scheduler.CurrentTick()});
        (c.host ? gmm_host_bytes : gmm_device_bytes) -= chunk_bytes;
        GmmNoteResidency(-static_cast<s64>(chunk_bytes), first_block, end_block, block_shift);
        gmm_chunks.erase(chunk);
        ++gmm_stats.evicted_chunks;
        gmm_stats.evicted_bytes += chunk_bytes;
        freed += chunk_bytes;
    }
    if (freed) {
        residency_gen.fetch_add(1, std::memory_order_release);
    }
    if (!released.empty() && gmm_log_lines < 4000) {
        // One line per round, contiguous chunks merged; then one line per chunk the watched
        // shader touched (the match the release-hang hunt needs).
        std::ranges::sort(released, {}, &Released::chunk);
        u32 wb = 0, pinned = 0, min_age = ~0u, max_age = 0;
        for (const auto& r : released) {
            wb += r.gpu_written;
            pinned += r.pinned;
            min_age = std::min(min_age, r.age_ms);
            max_age = std::max(max_age, r.age_ms);
        }
        std::printf("GMM release round (cold >= %u ms): %zu chunks, %llu MiB, %u written back, %u pinned, age %u-%u ms; ranges:",
                    min_frames, released.size(), (unsigned long long)(freed >> 20), wb, pinned, min_age, max_age);
        for (size_t i = 0; i < released.size();) {
            size_t j = i + 1;
            while (j < released.size() && released[j].chunk == released[j - 1].chunk + 1) {
                ++j;
            }
            std::printf(" %#llx-%#llx", (unsigned long long)(released[i].chunk * chunk_bytes),
                        (unsigned long long)((released[j - 1].chunk + 1) * chunk_bytes));
            i = j;
        }
        std::printf("\n");
        ++gmm_log_lines;
        u32 hits = 0;
        for (const auto& r : released) {
            const std::string watch = GmmWatchText(r.chunk);
            if (watch.empty()) {
                continue;
            }
            ++hits;
            std::printf("GMM release hit %#llx (%u of %llu blocks bound, %s%s, idle %u ms): %s\n",
                        (unsigned long long)(r.chunk * chunk_bytes), r.bound, (unsigned long long)chunk_blocks,
                        r.gpu_written ? "written back" : "clean", r.pinned ? ", pinned" : "", r.age_ms,
                        watch.c_str());
            ++gmm_log_lines;
        }
        if (GmmWatchHash()) {
            std::printf("GMM release round: %u of %zu chunks were touched by cs %08x\n", hits, released.size(),
                        GmmWatchHash());
        }
        std::fflush(stdout);
    }
    return freed;
}

u32 BufferCache::GmmSlotsPerPool(bool host) {
    static const u32 vram_slots = [] {
        const char* e = std::getenv("ORBIS_GMM_POOL_MIB");
        const u32 mib = e && *e ? static_cast<u32>(std::strtoul(e, nullptr, 10)) : 8u;
        return std::clamp<u32>(mib / 2, 1u, 32u);
    }();
    return host ? 32u : vram_slots;
}

bool BufferCache::GmmAllocSlot(bool host, u32& pool, u32& slot) {
    auto& pools = gmm_pools[host ? 1 : 0];
    // The fullest pool with a free slot: chunks pack into few pools, so pools can empty out and be
    // freed (GmmTick). First fit kept every pool partly used: run 214114 held 16 VRAM pools
    // (1024 MiB) for 742 MiB of resident chunks, and releases never lowered the heap.
    u32 best = ~0u;
    for (u32 p = 0; p < pools.size(); ++p) {
        if (pools[p].memory && !pools[p].free_slots.empty() &&
            (best == ~0u || pools[p].free_slots.size() < pools[best].free_slots.size())) {
            best = p;
        }
    }
    if (best != ~0u) {
        pool = best;
        slot = pools[best].free_slots.back();
        pools[best].free_slots.pop_back();
        return true;
    }
    // A new pool of 2 MiB slots.
    const u64 chunk_bytes = u64{block_size} << gmm_blocks_per_chunk_shift;
    const u32 SlotsPerPool = GmmSlotsPerPool(host);
    const u64 pool_bytes = chunk_bytes * SlotsPerPool;
    const auto device = instance.GetDevice();
    GmmPool p{};
    if (!host) {
        const vk::MemoryAllocateInfo ai = {.allocationSize = pool_bytes, .memoryTypeIndex = arena_memory_type_index};
        const auto [r, memory] = device.allocateMemory(ai);
        if (r != vk::Result::eSuccess) {
            return false;
        }
        p.memory = memory;
    } else {
        const vk::BufferCreateInfo ci = {
            .size = pool_bytes,
            .usage = vk::BufferUsageFlagBits::eShaderDeviceAddress | vk::BufferUsageFlagBits::eStorageBuffer,
            .sharingMode = vk::SharingMode::eExclusive,
        };
        const auto [br, buffer] = device.createBuffer(ci);
        if (br != vk::Result::eSuccess) {
            return false;
        }
        const auto reqs = device.getBufferMemoryRequirements(buffer);
        const auto& props = instance.GetMemoryProperties();
        u32 type = ~0u;
        for (u32 i = 0; i < props.memoryTypeCount; ++i) {
            const auto f = props.memoryTypes[i].propertyFlags;
            if ((reqs.memoryTypeBits & (1u << i)) && (f & vk::MemoryPropertyFlagBits::eHostVisible) &&
                (f & vk::MemoryPropertyFlagBits::eHostCoherent) && !(f & vk::MemoryPropertyFlagBits::eDeviceLocal)) {
                type = i;
                break;
            }
        }
        const vk::MemoryAllocateFlagsInfo flags = {.flags = vk::MemoryAllocateFlagBits::eDeviceAddress};
        const vk::MemoryAllocateInfo ai = {.pNext = &flags, .allocationSize = reqs.size, .memoryTypeIndex = type};
        vk::DeviceMemory memory{};
        void* mapped = nullptr;
        bool ok = type != ~0u;
        if (ok) {
            const auto [mr, m] = device.allocateMemory(ai);
            ok = mr == vk::Result::eSuccess;
            memory = m;
            if (!ok) {
                std::printf("GMM: host pool allocation failed: %s\n", vk::to_string(mr).c_str());
                std::fflush(stdout);
            }
        }
        ok = ok && device.bindBufferMemory(buffer, memory, 0) == vk::Result::eSuccess &&
             device.mapMemory(memory, 0, pool_bytes, {}, &mapped) == vk::Result::eSuccess;
        if (!ok) {
            device.destroyBuffer(buffer);
            if (memory) {
                device.freeMemory(memory);
            }
            return false;
        }
        p.memory = memory;
        p.buffer = buffer;
        p.bda = device.getBufferAddress(vk::BufferDeviceAddressInfo{.buffer = buffer});
        p.mapped = static_cast<u8*>(mapped);
    }
    for (u32 s = SlotsPerPool; s-- > 1;) {
        p.free_slots.push_back(s);
    }
    // A pool index freed by GmmTick is reused (chunks keep their pool index).
    pool = static_cast<u32>(pools.size());
    for (u32 i = 0; i < pools.size(); ++i) {
        if (!pools[i].memory) {
            pool = i;
            break;
        }
    }
    if (pool == pools.size()) {
        pools.push_back(std::move(p));
    } else {
        pools[pool] = std::move(p);
    }
    slot = 0;
    if (host) {   // VRAM pools: counted in the 5 s report (small pools, many)
        std::printf("GMM: system-memory pool %u (%u MiB)\n", pool, SlotsPerPool * 2);
        std::fflush(stdout);
    }
    return true;
}

bool BufferCache::GmmMakeHostView(u64 chunk, GmmHostView& view) {
    // A system-memory copy of the chunk's bytes (just written back if the GPU wrote them, so
    // current), in a slot of a host pool. A snapshot: cold, mostly written-once streaming data; a
    // binding or a fault brings the chunk back to VRAM with a fresh upload.
    const u64 bytes = u64{block_size} << gmm_blocks_per_chunk_shift;
    const VAddr addr = (chunk << gmm_blocks_per_chunk_shift) << block_shift;
    u32 pool = 0, slot = 0;
    if (!GmmAllocSlot(true, pool, slot)) {
        return false;
    }
    const GmmPool& p = gmm_pools[1][pool];
    u8* dst = p.mapped + u64{slot} * bytes;
    // Never faults on the GPU thread (an unreadable guest page leaves zeros in the copy).
    SIZE_T got = 0;
    if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<LPCVOID>(addr), dst, bytes, &got) ||
        got != bytes) {
        for (u64 off = 0; off < bytes; off += 4096) {
            if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<LPCVOID>(addr + off), dst + off,
                                   4096, &got)) {
                std::memset(dst + off, 0, 4096);
            }
        }
    }
    view.bda = p.bda + u64{slot} * bytes;
    view.pool = pool;
    view.slot = slot;
    return true;
}

void BufferCache::GmmWritePageTable(u64 first_block, u64 end_block, vk::DeviceAddress base) {
    const u64 count = end_block - first_block;
    const auto staging = staging_pool.Request(count * sizeof(vk::DeviceAddress), MemoryType::HostUncached);
    auto* entries = reinterpret_cast<vk::DeviceAddress*>(staging.mapped);
    for (u64 i = 0; i < count; ++i) {
        entries[i] = base + (i << block_shift);
    }
    staging.Flush();
    const vk::BufferCopy copy = {
        .srcOffset = staging.offset,
        .dstOffset = first_block * sizeof(vk::DeviceAddress),
        .size = count * sizeof(vk::DeviceAddress),
    };
    runtime.CopyBuffer(staging.buffer, bda_pagetable_buffer.get(), {&copy, 1});
}

void BufferCache::GmmTick() {
    if (!GmmEnabled()) {
        return;
    }
    ++gmm_frame;
    const auto device = instance.GetDevice();
    // Memory whose re-bind ran (the submit after the move waited on it) is freed now, and the copy
    // helpers once the GPU is past them.
    std::erase_if(gmm_pending_free, [&](const GmmPendingFree& pending) {
        if (!scheduler.IsFree(pending.tick)) {
            return false;
        }
        device.freeMemory(pending.memory);
        return true;
    });
    std::erase_if(gmm_temp_buffers, [&](const GmmTempBuffer& temp) {
        if (!temp.tick || !scheduler.IsFree(temp.tick)) {
            return false;
        }
        device.destroyBuffer(temp.buffer);
        return true;
    });
    // Pool slots back once the GPU is past their last use (a released chunk's VRAM, a retired view).
    std::erase_if(gmm_slot_frees, [&](const GmmSlotFree& f) {
        if (!scheduler.IsFree(f.tick)) {
            return false;
        }
        gmm_pools[f.host][f.pool].free_slots.push_back(f.slot);
        return true;
    });
    // VRAM pools with every slot free (the GPU is past all their chunks: the slots only come back
    // after the tick of their release) are freed, one empty pool kept as a spare: without this the
    // pools stayed at the arena's high-water mark and released chunks never lowered the heap.
    {
        bool spare = false;
        for (auto& p : gmm_pools[0]) {
            if (!p.memory || p.free_slots.size() < GmmSlotsPerPool(false)) {
                continue;
            }
            if (!spare) {
                spare = true;
                continue;
            }
            device.freeMemory(p.memory);
            p.memory = vk::DeviceMemory{};
            p.free_slots.clear();
            ++gmm_pools_freed;
        }
    }
    // Coldness in milliseconds, not frames: GoT's gameplay ran at 2-5 FPS here, and 900 frames
    // were minutes (almost nothing qualified).
    static const u32 cold_frames = [] {
        const char* e = std::getenv("ORBIS_GMM_COLD_MS");
        return e && *e ? static_cast<u32>(std::strtoul(e, nullptr, 10)) : 10000u;
    }();
    // Below the texture cache's pressure mark (85% of its budget), so cold arena memory is
    // reclaimed before textures.
    static const u64 target_pct = [] {
        const char* e = std::getenv("ORBIS_GMM_TARGET_PCT");
        return e && *e ? std::strtoull(e, nullptr, 10) : 70ull;
    }();
    u64 usage = 0, budget = 0;
    if (instance.CanReportMemoryUsage()) {
        usage = instance.GetDeviceMemoryUsage();
        budget = instance.GetDeviceMemoryBudgetNow();
    }
    const bool has_tier = arena_host_memory_type_index != ~0u;
    // Free slots in live VRAM pools are reused before any new pool is allocated: counted as
    // available, so a round does not release more chunks for memory that is already free (run
    // 215620: 115 rounds, 506 revivals while 200-250 MiB of slots sat free).
    const u64 heap_usage = usage;   // the report shows the real heap
    if (usage) {
        u64 free_slot_bytes = 0;
        for (const auto& p : gmm_pools[0]) {
            free_slot_bytes += p.memory ? u64{p.free_slots.size()} << GMM_CHUNK_BITS : 0;
        }
        usage -= std::min(usage, free_slot_bytes);
    }
    const u64 target = budget / 100 * target_pct;
    const bool over_target = budget && usage > target;
    static auto last_reclaim = std::chrono::steady_clock::now();
    const auto now_tick = std::chrono::steady_clock::now();
    const bool due_by_time = (now_tick - last_reclaim) >= std::chrono::milliseconds(250);
    if (budget && (gmm_frame % 15 == 0 || (over_target && due_by_time))) {
        last_reclaim = now_tick;
        constexpr u64 Step = 64ull << 20;   // at most this much moved per round (copies, one wait)
        if (usage > target) {
            const u64 over = usage - target + (16ull << 20);
            if (has_tier) {
                const u64 moved = GmmMove(std::min(over, Step), cold_frames, true);
                // Close to the budget: anything unused for half a second or so.
                if (usage > budget / 100 * 92 && moved < std::min(over, Step)) {
                    GmmMove(std::min(over, Step) - moved, 2000, true);
                }
            } else {
                // No system-memory tier: release clean chunks unused for cold_frames.
                const u64 freed = GmmEvictClean(over, cold_frames);
                // Close to the budget: clean chunks unused for 2 s.
                if (usage > budget / 100 * 92 && freed < over) {
                    GmmEvictClean(over - freed, 2000);
                }
            }
        } else if (has_tier && gmm_host_bytes && usage + Step < target) {
            // Room again: system-memory chunks used in the last ~2 s back to VRAM.
            GmmMove(Step, 2000, false);
        }
    }
    static auto last_report = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (now - last_report >= std::chrono::seconds(5)) {
        last_report = now;
        GmmReport(heap_usage, budget);
        gmm_stats = {};
    }
}


void BufferCache::GmmReport(u64 heap_usage, u64 heap_budget) {
    const u64 chunk_bytes = u64{block_size} << gmm_blocks_per_chunk_shift;
    u64 cold_short = 0, cold_long = 0, pinned = 0;
    for (const auto& [chunk, c] : gmm_chunks) {
        if (!c.memory) {
            continue;
        }
        const u32 age = GmmNowMs() - gmm_last_frame[chunk];
        cold_short += age >= 5000 ? chunk_bytes : 0;
        cold_long += age >= 30000 ? chunk_bytes : 0;
        pinned += gmm_pinned[chunk] ? chunk_bytes : 0;
    }
    std::printf("GMM (5 s): heap %llu / %llu MiB; arena chunks %zu: %llu MiB VRAM, %llu MiB system, %llu MiB pinned; "
                "unused >5 s %llu MiB, >30 s %llu MiB; out of VRAM (demoted or released) %llu chunks (%llu MiB), "
                "promoted to VRAM %llu, new chunks in system memory %llu, VRAM alloc failures %llu, frees pending %zu; written back %llu, host views %zu\n",
                (unsigned long long)(heap_usage >> 20), (unsigned long long)(heap_budget >> 20),
                gmm_chunks.size(), (unsigned long long)(gmm_device_bytes >> 20),
                (unsigned long long)(gmm_host_bytes >> 20), (unsigned long long)(pinned >> 20),
                (unsigned long long)(cold_short >> 20),
                (unsigned long long)(cold_long >> 20), (unsigned long long)gmm_stats.evicted_chunks,
                (unsigned long long)(gmm_stats.evicted_bytes >> 20),
                (unsigned long long)gmm_stats.promoted_chunks, (unsigned long long)gmm_stats.host_allocs,
                (unsigned long long)gmm_stats.alloc_failures, gmm_pending_free.size(),
                (unsigned long long)gmm_stats.written_back, gmm_host_views.size());
    u32 live_pools = 0, free_slots = 0;
    for (const auto& p : gmm_pools[0]) {
        live_pools += p.memory ? 1 : 0;
        free_slots += p.memory ? static_cast<u32>(p.free_slots.size()) : 0;
    }
    std::printf("GMM pools (5 s): %u VRAM pools (%u MiB), %u free slots (%u MiB), %u pools freed\n", live_pools,
                live_pools * GmmSlotsPerPool(false) * 2, free_slots, free_slots * 2, gmm_pools_freed);
    gmm_pools_freed = 0;
    std::fflush(stdout);
}

// ---- orbisport: lazy residency for large read-only bindings (see buffer_cache.h) ----

bool BufferCache::LazyResidencyEnabled() const {
    static const bool wanted = [] {
        const char* env = std::getenv("ORBIS_LAZY_RESIDENCY");
        return !(env && env[0] == '0');
    }();
    return wanted && sparse_reads_zero;
}

namespace {
// Copies guest bytes without ever faulting (ReadProcessMemory fails on an inaccessible page
// instead of raising an exception). orbisport (2026-10-27): restored after a direct read guarded
// by runtime_fault_recover (959ce1f): the exception handler gives the GPU fault handler the fault
// first (a readback requested from this very thread: the 2026-10-26 20:05 deadlock pattern), and
// the recovery buffer was filled by sigsetjmp while the handler resumes with orbis_longjmp's
// own layout. The copy costs under 1% of the GPU thread.
bool GuestBlockIsZero(VAddr at, u64 bytes, bool* readable) {
    static thread_local std::vector<u64> buffer;
    buffer.resize(bytes / 8);
    SIZE_T got = 0;
    *readable = ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<LPCVOID>(at), buffer.data(),
                                  bytes, &got) &&
                got == bytes;
    if (!*readable) {
        return false;
    }
    for (const u64 word : buffer) {
        if (word != 0) {
            return false;
        }
    }
    return true;
}
} // namespace

void BufferCache::EnsureResidentLazy(const Buffer* arena, u64 first_block, u64 last_block,
                                     std::vector<VAddr>& newly_zero) {
    if (GmmEnabled()) {
        GmmStamp(first_block, last_block);   // also when the covered-binding cache returns early
    }
    // orbisport: skip the walk for a binding found fully covered since the last residency change.
    const u64 gen = residency_gen.load(std::memory_order_acquire);
    auto& covered = lazy_covered[(first_block ^ (last_block * 0x9E3779B1ull)) & (lazy_covered.size() - 1)];
    if (covered.gen == gen && covered.first_block == first_block && covered.last_block == last_block) {
        return;
    }
    // Blocks neither resident nor known zero.
    boost::container::small_vector<std::pair<u64, u64>, 8> candidates;
    {
        std::scoped_lock zero_lock{zero_mutex};
        resident_ranges.ForEachGap(first_block, last_block + 1, [&](u64 start, u64 end) {
            const VAddr a = start << block_shift, b = end << block_shift;
            zero_ranges.ForEachNotInRange(a, b - a, [&](VAddr s, u64 n) {
                candidates.emplace_back(s >> block_shift, (s + n) >> block_shift);
            });
        });
    }
    if (candidates.empty()) {
        covered = {first_block, last_block, gen};
        return;
    }
    u64 run_first = 0, run_last = 0;
    bool in_run = false;
    const auto flush_run = [&] {
        if (in_run) {
            EnsureResident(arena, run_first, run_last);
            in_run = false;
        }
    };
    u64 added = 0;
    boost::container::small_vector<std::pair<VAddr, u64>, 16> found_zeros;
    for (const auto& [start, end] : candidates) {
        for (u64 block = start; block < end; ++block) {
            const VAddr addr = block << block_shift;
            bool readable = false;
            if (GuestBlockIsZero(addr, block_size, &readable)) {
                flush_run();
                if (!found_zeros.empty() && found_zeros.back().first + found_zeros.back().second == addr) {
                    found_zeros.back().second += block_size;
                } else {
                    found_zeros.emplace_back(addr, block_size);
                }
                newly_zero.push_back(addr);
                added += block_size;
                continue;
            }
            if (in_run && block == run_last + 1) {
                run_last = block;
            } else {
                flush_run();
                run_first = run_last = block;
                in_run = true;
            }
        }
    }
    flush_run();
    if (!found_zeros.empty()) {
        std::scoped_lock zero_lock{zero_mutex};
        for (const auto& [addr, len] : found_zeros) {
            zero_ranges.Add(addr, len);
            residency_gen.fetch_add(1, std::memory_order_release);
        }
    }
    if (added) {
        const u64 before = zero_bytes.fetch_add(added, std::memory_order_relaxed);
        const u64 after = before + added;
        if ((after >> 28) != (before >> 28) || added >= (64ull << 20)) {
            std::printf("Lazy residency: %llu MiB of all-zero guest memory left out of VRAM "
                        "(+%llu MiB in 0x%llx..0x%llx)\n",
                        (unsigned long long)(after >> 20), (unsigned long long)(added >> 20),
                        (unsigned long long)(first_block << block_shift),
                        (unsigned long long)((last_block + 1) << block_shift));
            std::fflush(stdout);
        }
    }
}

void BufferCache::RecheckZeroBlocks(const std::vector<VAddr>& blocks) {
    for (const VAddr addr : blocks) {
        bool readable = false;
        if (GuestBlockIsZero(addr, block_size, &readable)) {
            continue;
        }
        bool removed = false;
        {
            std::scoped_lock zero_lock{zero_mutex};
            if (zero_ranges.Contains(addr, block_size)) {
                zero_ranges.Subtract(addr, block_size);
            residency_gen.fetch_add(1, std::memory_order_release);
                removed = true;
            }
        }
        if (removed) {
            zero_bytes.fetch_sub(block_size, std::memory_order_relaxed);
            memory_tracker->MarkRegionAsCpuModified(addr, block_size);
        }
    }
}

void BufferCache::ReviveZeroBlocks(VAddr addr, u64 size) {
    if (zero_bytes.load(std::memory_order_relaxed) == 0) {
        return;
    }
    const VAddr a = addr & ~(VAddr(block_size) - 1);
    const VAddr b = (addr + size + block_size - 1) & ~(VAddr(block_size) - 1);
    boost::container::small_vector<std::pair<VAddr, VAddr>, 4> revived;
    {
        std::scoped_lock zero_lock{zero_mutex};
        if (!zero_ranges.Intersects(a, b - a)) {
            return;
        }
        zero_ranges.ForEachInRange(a, b - a, [&](VAddr s, VAddr e) { revived.emplace_back(s, e); });
        zero_ranges.Subtract(a, b - a);
        residency_gen.fetch_add(1, std::memory_order_release);
    }
    for (const auto& [s, e] : revived) {
        zero_bytes.fetch_sub(e - s, std::memory_order_relaxed);
        memory_tracker->MarkRegionAsCpuModified(s, e - s);
    }
}

// ---- orbisport: false-sharing write faults (ORBIS_FALSE_SHARING; see buffer_cache.h) ----

bool BufferCache::FalseSharingUnlockEnabled() {
    static const bool enabled = [] {
        // The first version (2026-10-24 03:20) corrupted the game's state blocks: it also handed
        // over pages whose GPU ranges were stale (memory the game had reused and zero-filled; a zero
        // over a zero snapshot looked "unchanged", so the GPU kept its old bytes). Since
        // 2026-10-26 only live ranges qualify (written by the GPU this frame or the last:
        // IsLiveGpuRange) and snapshots expire after a frame (FilterUploadBySnapshots).
        // Off by default again (2026-10-26 05:32): with a 1-frame window it hands over few pages
        // (most tiny outputs are rewritten every 2-3 frames) and the stalls stay; with 3 frames
        // (ORBIS_FALSE_SHARING_FRAMES=3) it reached 52-56 FPS but kept stale GPU bytes the game
        // had replaced: black menu areas and smeared post-processing. ORBIS_FALSE_SHARING=1 to try.
        const char* env = std::getenv("ORBIS_FALSE_SHARING");
        const bool on = env && env[0] == '1';
        std::printf("GPU: false-sharing write faults %s (ORBIS_FALSE_SHARING): a store next to "
                    "GPU-written bytes hands the page to the CPU without waiting for the GPU\n",
                    on ? "on" : "off");
        return on;
    }();
    return enabled;
}

namespace {
u64 GpuFrameNow() {
    return OrbisStats::gpu_frames.load(std::memory_order_relaxed);
}
// How many GPU frames back a write still counts as live (ORBIS_FALSE_SHARING_FRAMES, default 1:
// this frame or the last). 2026-10-26 05:27 run: the tiny outputs next to the stalls are rewritten
// every 2-3 frames; a wider window covers them but also memory the game reuses within it.
u64 LiveFrames() {
    static const u64 frames = [] {
        const char* env = std::getenv("ORBIS_FALSE_SHARING_FRAMES");
        const long n = env ? std::strtol(env, nullptr, 10) : 1;
        const u64 v = static_cast<u64>(std::clamp<long>(n, 1, 8));
        std::printf("GPU: false-sharing live window %llu frame(s) (ORBIS_FALSE_SHARING_FRAMES)\n",
                    (unsigned long long)v);
        return v;
    }();
    return frames;
}
} // namespace

// Caller holds gpu_ranges_mutex.
void BufferCache::StampGpuWrite(VAddr addr, u64 size) {
    if (!size || size > TRACKER_BYTES_PER_PAGE || !FalseSharingUnlockEnabled()) {
        return; // large outputs are never "live" for the hand-over: they keep the readback path
    }
    const u32 stamp = static_cast<u32>(GpuFrameNow()) + 1; // 0 = never written
    for (VAddr block = addr & ~15ull; block < addr + size; block += 16) {
        auto& page = gpu_write_frames[block & ~(TRACKER_BYTES_PER_PAGE - 1)];
        page[(block & (TRACKER_BYTES_PER_PAGE - 1)) >> 4] = stamp;
    }
}

namespace {
// Why a page was not live (False sharing stats): ranges never stamped (no small GPU write on
// record: a large output or one written before tracking), and the age in frames of the oldest
// stamp otherwise (2, 3, 4-7, 8-63, 64+).
std::array<std::atomic<u64>, 6> not_live_reasons{};
} // namespace

// Caller holds gpu_ranges_mutex. True when every 16-byte block of [start, end) was written by
// the GPU in frame `frame` or the one before.
bool BufferCache::IsLiveGpuRange(VAddr start, VAddr end, u64 frame) const {
    const u32 now = static_cast<u32>(frame) + 1;
    const u64 window = LiveFrames();
    const u32 oldest = static_cast<u32>(frame > window ? frame - window : 0) + 1;
    u32 worst = ~0u;
    bool unstamped = false;
    for (VAddr block = start & ~15ull; block < end; block += 16) {
        const auto it = gpu_write_frames.find(block & ~(TRACKER_BYTES_PER_PAGE - 1));
        const u32 stamp =
            it == gpu_write_frames.end() ? 0 : it->second[(block & (TRACKER_BYTES_PER_PAGE - 1)) >> 4];
        if (stamp == 0) {
            unstamped = true;
            break;
        }
        worst = std::min(worst, stamp);
    }
    if (!unstamped && worst >= oldest) {
        return true;
    }
    size_t reason = 0;
    if (!unstamped) {
        const u32 age = now - worst;
        reason = age <= 2 ? 1 : age == 3 ? 2 : age < 8 ? 3 : age < 64 ? 4 : 5;
    }
    not_live_reasons[reason].fetch_add(1, std::memory_order_relaxed);
    return false;
}

bool BufferCache::SnapshotOverlaps(VAddr addr, u64 size) const {
    auto it = gpu_snapshots.upper_bound(addr);
    if (it != gpu_snapshots.begin() && std::prev(it)->second.end > addr) {
        return true;
    }
    return it != gpu_snapshots.end() && it->first < addr + size;
}

void BufferCache::DropSnapshots(VAddr addr, u64 size) {
    if (gpu_snapshots.empty()) {
        return;
    }
    const VAddr end = addr + size;
    auto it = gpu_snapshots.upper_bound(addr);
    if (it != gpu_snapshots.begin()) {
        --it;
    }
    while (it != gpu_snapshots.end() && it->first < end) {
        const VAddr start = it->first;
        const VAddr stop = it->second.end;
        if (stop <= addr) {
            ++it;
            continue;
        }
        GpuSnapshot snapshot = std::move(it->second);
        it = gpu_snapshots.erase(it);
        if (start < addr) { // the part before the dropped bytes stays
            gpu_snapshots.emplace(
                start, GpuSnapshot{addr,
                                   std::vector<u8>(snapshot.bytes.begin(),
                                                   snapshot.bytes.begin() + (addr - start)),
                                   snapshot.frame});
        }
        if (stop > end) { // and the part after them (its key, `end`, ends this loop)
            gpu_snapshots.emplace(
                end, GpuSnapshot{stop,
                                 std::vector<u8>(snapshot.bytes.begin() + (end - start),
                                                 snapshot.bytes.end()),
                                 snapshot.frame});
        }
    }
    gpu_snapshots_any.store(!gpu_snapshots.empty(), std::memory_order_release);
}

bool BufferCache::TryUnlockFalseSharing(VAddr fault_addr, u64 size) {
    if (!FalseSharingUnlockEnabled()) {
        return false;
    }
    const VAddr page = Common::AlignDown(fault_addr, TRACKER_BYTES_PER_PAGE);
    const VAddr page_end = page + TRACKER_BYTES_PER_PAGE;
    if (fault_addr + size > page_end || OverlappingReadback(page, page_end)) {
        // A store across pages, or a readback in flight over the page: the old path.
        fs_stats.not_eligible.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    boost::container::small_vector<std::pair<VAddr, VAddr>, 8> gpu_ranges;
    bool inside = false, not_live = false, true_sharing = false;
    const u64 frame = GpuFrameNow();
    const bool unlocked = memory_tracker->UnlockGpuPageForCpu(
        page,
        [&] {
            std::scoped_lock ranges_lock{gpu_ranges_mutex};
            // A page a binding is being obtained for writing on (marked GPU-modified before its
            // range is known): the old path.
            if (writing_begin < writing_end && writing_begin < page_end && page < writing_end) {
                inside = true;
                return false;
            }
            // A store into GPU-written bytes: the old path (download, then the store), unless
            // twins are on (below).
            if (gpu_modified_ranges.Intersects(fault_addr, size)) {
                if (!TrueSharingTwinsEnabled()) {
                    inside = true;
                    return false;
                }
                true_sharing = true;
            }
            gpu_ranges.clear();
            gpu_modified_ranges.ForEachInRange(page, TRACKER_BYTES_PER_PAGE,
                                               [&](VAddr start, VAddr end) {
                                                   gpu_ranges.emplace_back(
                                                       std::max(start, page), std::min(end, page_end));
                                               });
            // Only live GPU ranges (rewritten by the GPU this frame or the last). A range the GPU
            // stopped writing may be memory the game has reused since: the old path downloads it.
            u64 gpu_bytes = 0;
            for (const auto& [start, end] : gpu_ranges) {
                if (start < end && !IsLiveGpuRange(start, end, frame)) {
                    not_live = true;
                    return false;
                }
                gpu_bytes += start < end ? end - start : 0;
            }
            // Twins (store into GPU bytes): only pages with at most ORBIS_TRUE_SHARING_TWINS_MAX
            // GPU-written bytes (bloodborne_pc's BB_GPU_WRITE_TWINS_MAX idea).
            if (true_sharing && gpu_bytes > TrueSharingTwinsMaxBytes()) {
                inside = true;
                return false;
            }
            return true;
        },
        [&] {
            // The page is readable now and still write-protected: the guest's bytes of the GPU
            // ranges are what the GPU's copy started from, and no store can change them here.
            std::scoped_lock ranges_lock{gpu_ranges_mutex};
            for (const auto& [start, end] : gpu_ranges) {
                if (start >= end) {
                    continue;
                }
                DropSnapshots(start, end - start);
                GpuSnapshot snapshot{end, std::vector<u8>(end - start), frame};
                std::memcpy(snapshot.bytes.data(), reinterpret_cast<const void*>(start),
                            end - start);
                gpu_snapshots.emplace(start, std::move(snapshot));
            }
            gpu_snapshots_any.store(!gpu_snapshots.empty(), std::memory_order_release);
        });
    if (unlocked) {
        fs_stats.unlocked.fetch_add(1, std::memory_order_relaxed);
        if (true_sharing) {
            true_sharing_twins.fetch_add(1, std::memory_order_relaxed);
        }
    } else if (inside) {
        fs_stats.inside_gpu_range.fetch_add(1, std::memory_order_relaxed);
    } else if (not_live) {
        fs_stats.not_live.fetch_add(1, std::memory_order_relaxed);
    }
    PrintFalseSharingStats();
    return unlocked;
}

u64 BufferCache::DiscardGpuPages(VAddr addr, u64 size) {
    const VAddr begin = Common::AlignUp(addr, TRACKER_BYTES_PER_PAGE);
    const VAddr end = Common::AlignDown(addr + size, TRACKER_BYTES_PER_PAGE);
    discard_stats.calls.fetch_add(1, std::memory_order_relaxed);
    if (begin >= end) {
        return 0;
    }
    // orbisport: called for every large libc memcpy/memmove/memset now (core/loader/main.c):
    // nothing to do, and no per-page locking, unless some page in range is GPU-written.
    if (!memory_tracker->IsRegionGpuModified(begin, end - begin)) {
        return 0;
    }
    discard_stats.pages.fetch_add((end - begin) / TRACKER_BYTES_PER_PAGE, std::memory_order_relaxed);
    // A readback in flight over the range would write the GPU's old bytes over the game's new
    // ones when it is applied: leave the range to the normal path.
    if (OverlappingReadback(begin, end)) {
        discard_stats.skipped.fetch_add((end - begin) / TRACKER_BYTES_PER_PAGE, std::memory_order_relaxed);
        PrintDiscardStats();
        return 0;
    }
    // Unified memory 3a: the whole range in one region lock per 4 MiB manager (the game is
    // overwriting all of it, so every page becomes CPU-owned and writable now, which also saves the
    // write faults its memset / memcpy would take page by page). Measured before (Spider-Man,
    // loading into gameplay): 3,000-24,000 pages per 5 s handed over one by one, each with its
    // own lock take and two protection changes; the job threads lost 2-3.7 s each per 5 s.
    // A piece overlapping a binding being obtained for writing falls back to the page loop below.
    // ORBIS_UMM_BATCH_DISCARD=0: page by page as before.
    static const bool batch = [] {
        const char* env = std::getenv("ORBIS_UMM_BATCH_DISCARD");
        const bool on = !(env && env[0] == '0');
        std::printf("GPU: unified memory batched GPU-page discard on bulk writes %s "
                    "(ORBIS_UMM_BATCH_DISCARD)\n",
                    on ? "on" : "off");
        std::fflush(stdout);
        return on;
    }();
    if (batch) {
        // 3a-fix: in chunks (ORBIS_UMM_DISCARD_CHUNK_KB, default 256), so one region-lock hold
        // stays short: a whole 4 MiB manager per hold reached 300-400 ms in loading and write
        // faults in the same manager waited behind it (0.6-2.6 s each). Timed per phase.
        static const u64 chunk = [] {
            const char* env = std::getenv("ORBIS_UMM_DISCARD_CHUNK_KB");
            const u64 kib = env ? std::strtoull(env, nullptr, 10) : 256;
            return std::max<u64>(TRACKER_BYTES_PER_PAGE, std::bit_ceil(std::max<u64>(kib, 4)) * 1024);
        }();
        static std::atomic<u64> t_eligible{0}, t_drop{0}, t_whole{0}, n_chunks{0}, max_whole{0};
        static std::atomic<s64> last_print{0};
        using clock = std::chrono::steady_clock;
        const auto ns_since = [](clock::time_point a) {
            return (u64)std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - a)
                .count();
        };
        bool busy = false;
        u64 handed = 0;
        for (VAddr a0 = begin; a0 < end;) {
            const VAddr a1 = std::min<VAddr>(Common::AlignDown(a0, chunk) + chunk, end);
            const auto tw = clock::now();
            handed += memory_tracker->HandRangeToCpu(
                a0, a1 - a0,
                [&](VAddr a, u64 n) {
                    const auto t = clock::now();
                    std::scoped_lock ranges_lock{gpu_ranges_mutex};
                    const bool overlap =
                        writing_begin < writing_end && writing_begin < a + n && a < writing_end;
                    t_eligible.fetch_add(ns_since(t), std::memory_order_relaxed);
                    if (overlap) {
                        busy = true;
                        return false;
                    }
                    return true;
                },
                [&](VAddr a, u64 n) {
                    const auto t = clock::now();
                    std::scoped_lock ranges_lock{gpu_ranges_mutex};
                    g_gpu_unmark_gen.fetch_add(1, std::memory_order_release), gpu_modified_ranges.Subtract(a, n);
                    DropSnapshots(a, n);
                    beside_dirty.Subtract(a, n);
                    t_drop.fetch_add(ns_since(t), std::memory_order_relaxed);
                });
            const u64 w = ns_since(tw);
            t_whole.fetch_add(w, std::memory_order_relaxed);
            n_chunks.fetch_add(1, std::memory_order_relaxed);
            u64 prev = max_whole.load(std::memory_order_relaxed);
            while (w > prev && !max_whole.compare_exchange_weak(prev, w)) {
            }
            a0 = a1;
        }
        {
            const s64 now_s = std::chrono::duration_cast<std::chrono::seconds>(
                                  clock::now().time_since_epoch())
                                  .count();
            s64 last = last_print.load(std::memory_order_relaxed);
            if (now_s - last >= 5 && last_print.compare_exchange_strong(last, now_s)) {
                const u64 n = n_chunks.exchange(0);
                if (n) {
                    const u64 whole = t_whole.exchange(0), el = t_eligible.exchange(0),
                              dr = t_drop.exchange(0), mx = max_whole.exchange(0);
                    u64 ph[4];
                    for (int i = 0; i < 4; ++i) {
                        ph[i] = MemoryTracker::g_hand_ns[i].exchange(0);
                    }
                    const u64 max_wait = MemoryTracker::g_hand_max[0].exchange(0),
                              max_hold = MemoryTracker::g_hand_max[1].exchange(0);
                    std::printf("UMM discard (5 s): %llu chunks of %llu KiB, %.1f ms (max %.2f "
                                "ms); in: write-range check %.1f ms, GPU bookkeeping %.1f ms; "
                                "region lock: waiting %.1f ms (max %.2f), GPU marks off %.1f ms, "
                                "CPU marks on %.1f ms (longest hold %.2f ms)\n",
                                (unsigned long long)n, (unsigned long long)(chunk >> 10),
                                whole / 1e6, mx / 1e6, el / 1e6, dr / 1e6, ph[0] / 1e6,
                                max_wait / 1e6, ph[1] / 1e6, ph[3] / 1e6, max_hold / 1e6);
                    std::fflush(stdout);
                }
            }
        }
        const u64 pages = handed / TRACKER_BYTES_PER_PAGE;
        discard_stats.discarded.fetch_add(pages, std::memory_order_relaxed);
        if (!busy) {
            PrintDiscardStats();
            return pages;
        }
        // Pieces next to a write binding: the page loop below (handed pages are no longer
        // GPU-modified and are skipped by it).
    }
    u64 discarded = 0;
    for (VAddr page = begin; page < end; page += TRACKER_BYTES_PER_PAGE) {
        const VAddr page_end = page + TRACKER_BYTES_PER_PAGE;
        bool busy = false;
        // Under the page's region lock: the GPU mark is lifted, the GPU-written ranges on the
        // page are forgotten (no download: the game allocated the memory anew), and the page is
        // marked CPU-modified (writable; uploaded again when the GPU next binds it).
        const bool done = memory_tracker->UnlockGpuPageForCpu(
            page,
            [&] {
                std::scoped_lock ranges_lock{gpu_ranges_mutex};
                if (writing_begin < writing_end && writing_begin < page_end && page < writing_end) {
                    busy = true;
                    return false;
                }
                return true;
            },
            [&] {
                std::scoped_lock ranges_lock{gpu_ranges_mutex};
                g_gpu_unmark_gen.fetch_add(1, std::memory_order_release), gpu_modified_ranges.Subtract(page, TRACKER_BYTES_PER_PAGE);
                DropSnapshots(page, TRACKER_BYTES_PER_PAGE);
                beside_dirty.Subtract(page, TRACKER_BYTES_PER_PAGE);
            });
        if (done) {
            ++discarded;
        } else if (busy) {
            discard_stats.skipped.fetch_add(1, std::memory_order_relaxed);
        }
    }
    discard_stats.discarded.fetch_add(discarded, std::memory_order_relaxed);
    PrintDiscardStats();
    return discarded;
}

// ---- orbisport (2026-11-06): recycled ring memory, discarded lazily on the first CPU store ----
// TLOU's per-frame GPU rings hand 1 MiB blocks back to their heap every frame (tlou_patches.c,
// tlou_patch_ring_recycle_discard). Their GPU data is dead from then on, but discarding all of it
// at recycle time (~19,000 GPU pages per frame, page by page) cost more than it saved. Instead the
// recycle tick is kept per 1 MiB block; on a write fault, a page whose newest GPU write is older
// than its block's recycle tick is discarded alone, without a readback. Pages the GPU writes again
// after the recycle have a newer write tick and keep the normal path.
namespace {
namespace RecycleTicks {
constexpr unsigned BlockShift = 20;                    // 1 MiB
constexpr unsigned ChunkShift = 30;                    // 1 GiB of address space per chunk
constexpr u64 BlocksPerChunk = 1ull << (ChunkShift - BlockShift);
constexpr u64 MaxChunks = 1ull << (47 - ChunkShift);
std::atomic<std::atomic<u64>*>* Chunks() {
    static auto* chunks = new std::atomic<std::atomic<u64>*>[MaxChunks]();
    return chunks;
}
// Two words per block: [0] the scheduler tick of the last recycle, [1] the draw pipe position
// published by then (2026-11-07: the recording thread must have run everything before it).
std::atomic<u64>* Cell(VAddr addr, bool create) {
    const u64 block = addr >> BlockShift;
    const u64 index = block / BlocksPerChunk;
    if (index >= MaxChunks) {
        return nullptr;
    }
    auto& slot = Chunks()[index];
    auto* chunk = slot.load(std::memory_order_acquire);
    if (!chunk && create) {
        auto* fresh = static_cast<std::atomic<u64>*>(std::calloc(4 * BlocksPerChunk, sizeof(std::atomic<u64>)));
        if (!fresh) {
            return nullptr;
        }
        std::atomic<u64>* expected = nullptr;
        if (slot.compare_exchange_strong(expected, fresh, std::memory_order_acq_rel)) {
            chunk = fresh;
        } else {
            std::free(fresh);
            chunk = expected;
        }
    }
    return chunk ? &chunk[4 * (block % BlocksPerChunk)] : nullptr;
}
// orbisport 2026-11-07 (ORBIS_RECYCLE_DROP_READBACK): word [2] of each block, the scheduler tick of
// the block's last recycle, recorded for every recycle whatever the discard mode (the discard's own
// words [0] and [1] drive TryDiscardRecycledPage and stay untouched by this).
std::atomic<u64>* GuestCell(VAddr addr, bool create) {
    auto* cell = Cell(addr, create);
    return cell ? cell + 2 : nullptr;
}
} // namespace RecycleTicks
std::atomic<u64> recycle_marked_blocks{0}, recycle_discarded_pages{0}, recycle_live_pages{0},
    recycle_busy_pages{0}, recycle_image_pages{0}, recycle_pending_pages{0}, recycle_pipe_pages{0}, recycle_pipe_waited{0};
std::atomic<s64> recycle_last_print{0};
} // namespace

void BufferCache::MarkRecycled(VAddr addr, u64 size) {
    if (!size) {
        return;
    }
    // GPU writes recorded from now on have this tick or a later one; older ones are dead.
    const u64 tick = scheduler.CurrentTick();
    // Draws already handed to the recording thread may still copy the block's old bytes.
    auto* rasterizer = liverpool ? liverpool->GetRasterizer() : nullptr;
    const u64 pipe_pos = rasterizer && rasterizer->UseDrawPipe() ? rasterizer->DrawPipePublished() : 0;
    for (VAddr block = Common::AlignDown(addr, 1ull << RecycleTicks::BlockShift); block < addr + size;
         block += 1ull << RecycleTicks::BlockShift) {
        if (auto* cell = RecycleTicks::Cell(block, true)) {
            cell[1].store(pipe_pos, std::memory_order_relaxed);
            cell->store(tick, std::memory_order_release);
            recycle_marked_blocks.fetch_add(1, std::memory_order_relaxed);
        }
    }
}

void BufferCache::UnmarkRecycled(VAddr addr, u64 size) {
    if (!size) {
        return;
    }
    for (VAddr block = Common::AlignDown(addr, 1ull << RecycleTicks::BlockShift); block < addr + size;
         block += 1ull << RecycleTicks::BlockShift) {
        if (auto* cell = RecycleTicks::Cell(block, false)) {
            cell->store(0, std::memory_order_release);
            cell[1].store(0, std::memory_order_relaxed);
        }
    }
}

// ---- orbisport 2026-11-07: ORBIS_RECYCLE_DROP_READBACK (default on, =0 off) ----
// Runs 201638 / 204436 / 205106 (ORBIS_GUEST_WRITE_TRACE): the TLOU float-pointer crashes are a
// readback (fast readback each time) copying GPU bytes into a ring block AFTER the game recycled it,
// from a GPU write recorded BEFORE the recycle. 205106: range [0x111be0eac0, +0x10b0) marked GPU-
// written at -305 ms, block recycled at -261 / -200 ms, the game builds a struct there, its first
// store inside the old range faults, the fast readback copies the dead GPU bytes over [eac0, ...)
// and the game later loads a pointer from [eac0+8]: two floats. Such bytes are dead for the guest:
// the game recycled the block because its frame fence said the GPU was done with it. They are now
// left out of the copy into guest memory (and out of gpu_modified_ranges). Guest side only: the
// GPU's own copy, its protection and its uploads are untouched (the old discard changed those and
// is the suspect for the device-lost hangs). Images (texture cache) are not affected: they have no
// buffer write tick. A write recorded in the recycle's own tick counts as live (it may be the new
// frame's), as in TryDiscardRecycledPage.
namespace {
std::atomic<u64> recycle_drop_ranges{0}, recycle_drop_bytes{0};
std::atomic<s64> recycle_drop_last_print{0};
} // namespace

bool BufferCache::RecycleDropEnabled() {
    static const bool on = [] {
        const char* env = std::getenv("ORBIS_RECYCLE_DROP_READBACK");
        const bool enabled = !(env && env[0] == '0');
        std::printf("GPU: readbacks drop GPU bytes written before their ring block was recycled: %s "
                    "(ORBIS_RECYCLE_DROP_READBACK)\n", enabled ? "on" : "off");
        std::fflush(stdout);
        return enabled;
    }();
    return on;
}

void BufferCache::NoteGuestRecycle(VAddr addr, u64 size) {
    if (!size || !RecycleDropEnabled()) {
        return;
    }
    const u64 tick = scheduler.CurrentTick();
    for (VAddr block = Common::AlignDown(addr, 1ull << RecycleTicks::BlockShift); block < addr + size;
         block += 1ull << RecycleTicks::BlockShift) {
        if (auto* cell = RecycleTicks::GuestCell(block, true)) {
            cell->store(tick, std::memory_order_release);
        }
    }
}

bool BufferCache::IsDeadRecycledRange(VAddr start, VAddr end) {
    if (start >= end || !RecycleDropEnabled()) {
        return false;
    }
    // The oldest recycle over the range: every block it touches must have been recycled after the
    // range's newest GPU write.
    u64 recycled = ~0ull;
    for (VAddr block = Common::AlignDown(start, 1ull << RecycleTicks::BlockShift); block < end;
         block += 1ull << RecycleTicks::BlockShift) {
        const auto* cell = RecycleTicks::GuestCell(block, false);
        const u64 tick = cell ? cell->load(std::memory_order_acquire) : 0;
        if (tick == 0) {
            return false;
        }
        recycled = std::min(recycled, tick);
    }
    const u64 written = GpuWriteTicks::Max(start, end - start);
    if (written == 0 || written >= recycled) {
        return false;
    }
    recycle_drop_ranges.fetch_add(1, std::memory_order_relaxed);
    recycle_drop_bytes.fetch_add(end - start, std::memory_order_relaxed);
    if (OrbisWriteLog::TraceEnabled()) {
        OrbisWriteLog::PathScope trace_path{OrbisWriteLog::Path::DroppedDead, written};
        OrbisWriteLog::Trace(start, nullptr, end - start, nullptr);
    }
    const s64 now = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now().time_since_epoch()).count();
    s64 last = recycle_drop_last_print.load(std::memory_order_relaxed);
    if (now - last >= 5000 && recycle_drop_last_print.compare_exchange_strong(last, now)) {
        std::printf("Recycle drop (5 s): %llu GPU ranges (%.2f MiB) written before their ring block's "
                    "recycle left out of readbacks\n",
                    (unsigned long long)recycle_drop_ranges.exchange(0),
                    double(recycle_drop_bytes.exchange(0)) / 1048576.0);
        std::fflush(stdout);
    }
    return true;
}

bool BufferCache::TryDiscardRecycledPage(VAddr fault_addr, u64 size) {
    const VAddr page = Common::AlignDown(fault_addr, TRACKER_BYTES_PER_PAGE);
    if (fault_addr + size > page + TRACKER_BYTES_PER_PAGE) {
        return false;
    }
    const auto* cell = RecycleTicks::Cell(page, false);
    const u64 recycled = cell ? cell->load(std::memory_order_acquire) : 0;
    if (recycled == 0) {
        return false;
    }
    bool handled = false;
    const u64 written = GpuWriteTicks::Max(page, TRACKER_BYTES_PER_PAGE);
    // Live, normal path: no known GPU write (an untracked writer), or one recorded in or after the
    // recycle's tick (strictly older only: a write in the recycle's own tick may be the new frame's).
    // Run 022943 (2026-11-06 02:30) discarded without these image/no-tick checks: motion blur drew
    // trails and the GPU hung (device lost) after ~2 min: GPU-rendered images (texture cache, no
    // buffer write tick) in recycled memory were overwritten with the game's stale bytes.
    // 2026-11-07: and only once the GPU has finished every tick before the recycle. The game
    // recycles a block when its own frame fence says the GPU is done with it; if that fence ran
    // ahead of the host GPU, draws recorded earlier may still read the block. The readback waited
    // for them; a discard lets the game overwrite the bytes under them (suspected cause of the
    // motion-blur trails and the post-chain device-lost hangs, which only happen with the discard
    // on: runs 124823, 130028 vs 125430). Run 130921 (on): the race is real (~45% of would-be
    // discards had older ticks still running) but it still hung, and FPS fell to 40-43: opt-in
    // (ORBIS_RECYCLE_WAIT_GPU=1) until the trail is retested with it.
    static const bool wait_gpu = [] {
        const char* env = std::getenv("ORBIS_RECYCLE_WAIT_GPU");
        const bool on = env && env[0] == '1';
        std::printf("GPU: recycled-page discard waits for the GPU to finish older ticks: %s "
                    "(ORBIS_RECYCLE_WAIT_GPU)\n", on ? "on" : "off");
        std::fflush(stdout);
        return on;
    }();
    // 2026-11-07 13:2x: the gap the tick check leaves. The command processor (stage A) writes the
    // game's frame label when it processes the EOP packet, but the recording thread (stage B) may
    // not have run that frame's draws yet: ~70k constant copies per 5 s are left to it. The game
    // sees the label, recycles the block and overwrites it, and stage B then copies the NEW bytes
    // for OLD draws. The readback waited for stage B ("record" ~2 ms); the discard must too.
    // Checkpointed hangs (runs 131410, 131725): box blur b6ea9573 with loop bounds from its
    // constants, and the e7f16335 draws: data-driven, not one shader. ORBIS_RECYCLE_WAIT_PIPE=0 off.
    // Run 142855 (mode 1, readback when behind): ~60 pages per 5 s hit the race, each now paying a
    // full readback (~5-6 ms): slow faults 400-540 -> 700-1,070 ms per 5 s, heavy spot 47 -> 40-43.
    // Only stage B has to catch up (~1-2 ms), not the GPU, so mode 2 (default) waits for stage B
    // (up to 10 ms, never on stage B itself) and then discards; a timeout falls back to the readback.
    // ORBIS_RECYCLE_WAIT_PIPE: 0 off, 1 readback when behind, 2 wait then discard.
    static const int wait_pipe = [] {
        const char* env = std::getenv("ORBIS_RECYCLE_WAIT_PIPE");
        const int mode = env && env[0] >= '0' && env[0] <= '2' ? env[0] - '0' : 2;
        std::printf("GPU: recycled-page discard vs draws posted before the recycle: %s "
                    "(ORBIS_RECYCLE_WAIT_PIPE=%d: 0 off, 1 readback, 2 wait for the recording thread)\n",
                    mode == 0 ? "ignored" : mode == 1 ? "readback" : "wait then discard", mode);
        std::fflush(stdout);
        return mode;
    }();
    const u64 recycle_pipe_pos = cell[1].load(std::memory_order_relaxed);
    auto* rasterizer = liverpool ? liverpool->GetRasterizer() : nullptr;
    bool pipe_behind = wait_pipe != 0 && recycle_pipe_pos && rasterizer && rasterizer->UseDrawPipe() &&
                       !rasterizer->DrawPipeReached(recycle_pipe_pos);
    if (pipe_behind && wait_pipe == 2 && !Vulkan::DrawPipe::OnStageB() &&
        !(written == 0 || written >= recycled)) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(10);
        while (!rasterizer->DrawPipeReached(recycle_pipe_pos) && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::yield();
        }
        pipe_behind = !rasterizer->DrawPipeReached(recycle_pipe_pos);
        (pipe_behind ? recycle_pipe_pages : recycle_pipe_waited).fetch_add(1, std::memory_order_relaxed);
    } else if (pipe_behind && !(written == 0 || written >= recycled)) {
        recycle_pipe_pages.fetch_add(1, std::memory_order_relaxed);
    }
    if (written == 0 || written >= recycled) {
        recycle_live_pages.fetch_add(1, std::memory_order_relaxed);
    } else if (pipe_behind) {
        // counted above (timed out, mode 1, or stage B itself): readback
    } else if (wait_gpu && recycled > 1 && !scheduler.IsFree(recycled - 1)) {
        recycle_pending_pages.fetch_add(1, std::memory_order_relaxed);
    } else if (texture_cache.AnyImageOverlaps(page, TRACKER_BYTES_PER_PAGE)) {
        recycle_image_pages.fetch_add(1, std::memory_order_relaxed);
    } else {
        handled = DiscardGpuPages(page, TRACKER_BYTES_PER_PAGE) != 0;
        (handled ? recycle_discarded_pages : recycle_busy_pages).fetch_add(1, std::memory_order_relaxed);
    }
    if (OrbisStats::enabled) {
        const s64 now = std::chrono::steady_clock::now().time_since_epoch().count();
        s64 prev = recycle_last_print.load(std::memory_order_relaxed);
        const s64 period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                               std::chrono::seconds(5)).count();
        if (now - prev >= period && recycle_last_print.compare_exchange_strong(prev, now)) {
            std::printf("Recycled pages (5 s): %llu blocks marked; write faults on recycled pages: %llu discarded "
                        "(no readback), %llu GPU-written since or untracked (readback), %llu image (readback), "
                        "%llu busy (readback), %llu GPU not done with older ticks (readback), "
                        "%llu draw pipe behind the recycle (readback), %llu waited for the draw pipe "
                        "then discarded\n",
                        (unsigned long long)recycle_marked_blocks.exchange(0),
                        (unsigned long long)recycle_discarded_pages.exchange(0),
                        (unsigned long long)recycle_live_pages.exchange(0),
                        (unsigned long long)recycle_image_pages.exchange(0),
                        (unsigned long long)recycle_busy_pages.exchange(0),
                        (unsigned long long)recycle_pending_pages.exchange(0),
                        (unsigned long long)recycle_pipe_pages.exchange(0),
                        (unsigned long long)recycle_pipe_waited.exchange(0));
            std::fflush(stdout);
        }
    }
    return handled;
}

int BufferCache::StoreBesideGpuMode() {
    static const int mode = [] {
        const char* env = std::getenv("ORBIS_STORE_BESIDE_GPU");
        const int m = env ? std::atoi(env) : 0;
        if (m != 0) {
            std::printf("GPU: store beside GPU %s (ORBIS_STORE_BESIDE_GPU=%d: 0 off, 1 on, 2 on + check)\n",
                        m == 1 ? "on" : "on + check", m);
            std::fflush(stdout);
        }
        return m;
    }();
    return mode;
}

struct RecentBesidePage {
    std::atomic<u64> page{0};
    std::atomic<s64> timestamp_ms{0};
};
static constexpr size_t RECENT_BESIDE_SLOTS = 512;
static std::array<RecentBesidePage, RECENT_BESIDE_SLOTS> recent_beside_table{};

static void RecordRecentBeside(VAddr addr) {
    const u64 p = addr >> 12;
    const u64 page = p << 12;
    const s64 now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now().time_since_epoch()).count();
    const size_t slot = (p ^ (p >> 8)) & (RECENT_BESIDE_SLOTS - 1);
    recent_beside_table[slot].page.store(page, std::memory_order_relaxed);
    recent_beside_table[slot].timestamp_ms.store(now_ms, std::memory_order_release);
}

extern "C" int orbisgpu_page_recent_beside(uint64_t page, uint32_t ms) {
    const u64 p = page >> 12;
    const u64 aligned_page = p << 12;
    const size_t slot = (p ^ (p >> 8)) & (RECENT_BESIDE_SLOTS - 1);
    if (recent_beside_table[slot].page.load(std::memory_order_relaxed) != aligned_page) {
        return 0;
    }
    const s64 ts = recent_beside_table[slot].timestamp_ms.load(std::memory_order_acquire);
    if (ts == 0) {
        return 0;
    }
    const s64 now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now().time_since_epoch()).count();
    return (now_ms >= ts && (now_ms - ts) <= static_cast<s64>(ms)) ? 1 : 0;
}

void BufferCache::PrintBesideStoreStats() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_FRAME_STATS");
        return env && env[0] == '1';
    }();
    if (!enabled) {
        return;
    }
    static std::atomic<s64> last{std::chrono::steady_clock::now().time_since_epoch().count()};
    const s64 now = std::chrono::steady_clock::now().time_since_epoch().count();
    s64 prev = last.load(std::memory_order_relaxed);
    if (now - prev < std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                         std::chrono::seconds(5)).count() ||
        !last.compare_exchange_strong(prev, now)) {
        return;
    }
    const u64 stores = beside_stores.exchange(0, std::memory_order_relaxed);
    const u64 bytes = beside_bytes.exchange(0, std::memory_order_relaxed);
    const u64 repaired = beside_repaired.exchange(0, std::memory_order_relaxed);
    const u64 unrepaired = beside_unrepaired_overlaps.exchange(0, std::memory_order_relaxed);
    std::printf("Store beside GPU (5 s): %llu stores, %llu bytes, %llu repaired, %llu unrepaired overlaps\n",
                static_cast<unsigned long long>(stores),
                static_cast<unsigned long long>(bytes),
                static_cast<unsigned long long>(repaired),
                static_cast<unsigned long long>(unrepaired));
    std::fflush(stdout);
}

bool BufferCache::StoreBesideGpu(VAddr addr, const void* data, u32 size) {
    const int mode = StoreBesideGpuMode();
    if (mode == 0) {
        return false;
    }
    if (!IsRegionGpuModified(addr & ~0xfffULL, 4096)) {
        return false;
    }
    if (texture_cache.AnyImageOverlaps(addr, size)) {
        return false;
    }
    {
        std::scoped_lock lk{gpu_ranges_mutex};
        if (gpu_modified_ranges.Intersects(addr, size) ||
            (writing_begin < writing_end && writing_begin < (addr + size) && addr < writing_end)) {
            return false;
        }
    }
    if (InFlightReadbackCovers(addr, size)) {   // see TryEmulateBesideStore (2026-11-07)
        return false;
    }
    OrbisWriteLog::PathScope trace_path{OrbisWriteLog::Path::StoreBeside};
    if (!memory->TryWriteBacking(std::bit_cast<void*>(addr), data, size)) {
        return false;
    }
    {
        std::scoped_lock lk{gpu_ranges_mutex};
        beside_dirty.Add(addr, size);
        beside_dirty_ever.store(true, std::memory_order_release);
        RecordRecentBeside(addr);
    }
    if (mode == 2) {
        const u64 frame = OrbisStats::gpu_frames.load(std::memory_order_relaxed);
        const size_t slot = beside_ring_next.fetch_add(1, std::memory_order_relaxed) & (BESIDE_RING_SIZE - 1);
        beside_ring[slot] = {addr, size, frame};
    }
    NoteGuestWrite(addr, size, EpochSource::CpuBeside);
    beside_stores.fetch_add(1, std::memory_order_relaxed);
    beside_bytes.fetch_add(size, std::memory_order_relaxed);
    PrintBesideStoreStats();
    return true;
}

// orbisport: ORBIS_FAULT_STORE_EMU. Emulate simple CPU stores beside GPU data.
struct DecodedStore {
    VAddr ea{0};
    u32 size{0};
    u64 value{0};
    uint8_t val_bytes[16]{0};
    u32 len{0};
};

#ifdef _WIN32
static uint64_t GetReg64(const CONTEXT* ctx, uint8_t idx) {
    switch (idx) {
    case 0: return ctx->Rax;
    case 1: return ctx->Rcx;
    case 2: return ctx->Rdx;
    case 3: return ctx->Rbx;
    case 4: return ctx->Rsp;
    case 5: return ctx->Rbp;
    case 6: return ctx->Rsi;
    case 7: return ctx->Rdi;
    case 8: return ctx->R8;
    case 9: return ctx->R9;
    case 10: return ctx->R10;
    case 11: return ctx->R11;
    case 12: return ctx->R12;
    case 13: return ctx->R13;
    case 14: return ctx->R14;
    case 15: return ctx->R15;
    default: return 0;
    }
}

static bool DecodeMovStoreFromBytes(const CONTEXT* ctx, const uint8_t* p, size_t max_len, DecodedStore& out) {
    size_t idx = 0;
    if (idx >= max_len) return false;

    bool has_66 = false;
    if (p[idx] == 0x66) {
        has_66 = true;
        idx++;
    }

    bool has_rex = false;
    uint8_t rex = 0;
    if (idx < max_len && p[idx] >= 0x40 && p[idx] <= 0x4F) {
        has_rex = true;
        rex = p[idx];
        idx++;
    }

    const bool rex_w = has_rex && ((rex & 8) != 0);
    const bool rex_r = has_rex && ((rex & 4) != 0);
    const bool rex_x = has_rex && ((rex & 2) != 0);
    const bool rex_b = has_rex && ((rex & 1) != 0);

    if (idx >= max_len) return false;
    const uint8_t opcode = p[idx++];
    if (opcode != 0xC6 && opcode != 0xC7 && opcode != 0x88 && opcode != 0x89) {
        return false;
    }

    if (idx >= max_len) return false;
    const uint8_t modrm = p[idx++];
    const uint8_t mod = (modrm >> 6) & 3;
    const uint8_t reg = (modrm >> 3) & 7;
    const uint8_t rm  = modrm & 7;

    if (mod == 3) {
        return false;
    }

    u32 op_size = 0;
    u32 imm_size = 0;

    if (opcode == 0xC6) {
        if (reg != 0) return false;
        op_size = 1;
        imm_size = 1;
    } else if (opcode == 0xC7) {
        if (reg != 0) return false;
        if (rex_w) {
            op_size = 8;
            imm_size = 4;
        } else if (has_66) {
            op_size = 2;
            imm_size = 2;
        } else {
            op_size = 4;
            imm_size = 4;
        }
    } else if (opcode == 0x88) {
        if (!has_rex && reg >= 4) {
            return false;
        }
        op_size = 1;
        imm_size = 0;
    } else if (opcode == 0x89) {
        if (rex_w) {
            op_size = 8;
        } else if (has_66) {
            op_size = 2;
        } else {
            op_size = 4;
        }
        imm_size = 0;
    }

    VAddr ea = 0;

    if (rm != 4) {
        if (mod == 0 && rm == 5) {
            if (idx + 4 > max_len) return false;
            int32_t disp32 = 0;
            std::memcpy(&disp32, p + idx, 4);
            idx += 4;
            const u32 total_len = static_cast<u32>(idx + imm_size);
            const VAddr next_rip = ctx->Rip + total_len;
            ea = next_rip + disp32;
        } else {
            const uint8_t base_idx = rm | (rex_b ? 8 : 0);
            ea = GetReg64(ctx, base_idx);
            if (mod == 1) {
                if (idx >= max_len) return false;
                const int8_t disp8 = static_cast<int8_t>(p[idx++]);
                ea += disp8;
            } else if (mod == 2) {
                if (idx + 4 > max_len) return false;
                int32_t disp32 = 0;
                std::memcpy(&disp32, p + idx, 4);
                idx += 4;
                ea += disp32;
            }
        }
    } else {
        if (idx >= max_len) return false;
        const uint8_t sib = p[idx++];
        const uint8_t scale = (sib >> 6) & 3;
        const uint8_t index = (sib >> 3) & 7;
        const uint8_t base  = sib & 7;

        const bool has_index = !(index == 4 && !rex_x);
        uint64_t index_val = 0;
        if (has_index) {
            const uint8_t index_idx = index | (rex_x ? 8 : 0);
            index_val = GetReg64(ctx, index_idx) << scale;
        }

        if (base == 5 && mod == 0) {
            if (idx + 4 > max_len) return false;
            int32_t disp32 = 0;
            std::memcpy(&disp32, p + idx, 4);
            idx += 4;
            ea = (has_index ? index_val : 0) + disp32;
        } else {
            const uint8_t base_idx = base | (rex_b ? 8 : 0);
            ea = GetReg64(ctx, base_idx);
            if (has_index) {
                ea += index_val;
            }
            if (mod == 1) {
                if (idx >= max_len) return false;
                const int8_t disp8 = static_cast<int8_t>(p[idx++]);
                ea += disp8;
            } else if (mod == 2) {
                if (idx + 4 > max_len) return false;
                int32_t disp32 = 0;
                std::memcpy(&disp32, p + idx, 4);
                idx += 4;
                ea += disp32;
            }
        }
    }

    uint64_t val = 0;
    if (opcode == 0xC6) {
        if (idx >= max_len) return false;
        val = p[idx++];
    } else if (opcode == 0xC7) {
        if (rex_w) {
            if (idx + 4 > max_len) return false;
            int32_t imm32 = 0;
            std::memcpy(&imm32, p + idx, 4);
            idx += 4;
            val = static_cast<uint64_t>(static_cast<int64_t>(imm32));
        } else if (has_66) {
            if (idx + 2 > max_len) return false;
            uint16_t imm16 = 0;
            std::memcpy(&imm16, p + idx, 2);
            idx += 2;
            val = imm16;
        } else {
            if (idx + 4 > max_len) return false;
            uint32_t imm32 = 0;
            std::memcpy(&imm32, p + idx, 4);
            idx += 4;
            val = imm32;
        }
    } else if (opcode == 0x88) {
        const uint8_t reg_idx = reg | (rex_r ? 8 : 0);
        val = static_cast<uint8_t>(GetReg64(ctx, reg_idx));
    } else if (opcode == 0x89) {
        const uint8_t reg_idx = reg | (rex_r ? 8 : 0);
        const uint64_t rval = GetReg64(ctx, reg_idx);
        if (rex_w) {
            val = rval;
        } else if (has_66) {
            val = static_cast<uint16_t>(rval);
        } else {
            val = static_cast<uint32_t>(rval);
        }
    }

    out.ea = ea;
    out.size = op_size;
    out.value = val;
    std::memcpy(out.val_bytes, &val, op_size);
    out.len = static_cast<u32>(idx);
    return true;
}

static bool DecodeXmmStoreFromBytes(const CONTEXT* ctx, const uint8_t* p, size_t max_len, DecodedStore& out) {
#ifdef _WIN32
    if ((ctx->ContextFlags & CONTEXT_FLOATING_POINT) != CONTEXT_FLOATING_POINT) {
        return false;
    }
#endif
    size_t idx = 0;
    if (idx >= max_len) return false;

    bool rex_r = false;
    bool rex_x = false;
    bool rex_b = false;
    bool rex_w = false;
    uint8_t pp = 0;
    uint8_t opcode = 0;

    if (p[idx] == 0xC5) {
        idx++;
        if (idx >= max_len) return false;
        uint8_t b1 = p[idx++];
        rex_r = !(b1 & 0x80);
        uint8_t vvvv = (b1 >> 3) & 0xF;
        uint8_t L = (b1 >> 2) & 1;
        pp = b1 & 3;
        if (L != 0 || vvvv != 0xF) {
            return false;
        }
        if (idx >= max_len) return false;
        opcode = p[idx++];
    } else if (p[idx] == 0xC4) {
        idx++;
        if (idx + 1 >= max_len) return false;
        uint8_t b1 = p[idx++];
        uint8_t b2 = p[idx++];
        rex_r = !(b1 & 0x80);
        rex_x = !(b1 & 0x40);
        rex_b = !(b1 & 0x20);
        uint8_t mmmmm = b1 & 0x1F;
        if (mmmmm != 1) {
            return false;
        }
        rex_w = ((b2 >> 7) & 1) != 0;
        uint8_t vvvv = (b2 >> 3) & 0xF;
        uint8_t L = (b2 >> 2) & 1;
        pp = b2 & 3;
        if (L != 0 || vvvv != 0xF) {
            return false;
        }
        if (idx >= max_len) return false;
        opcode = p[idx++];
    } else {
        if (p[idx] == 0x66) {
            pp = 1;
            idx++;
        } else if (p[idx] == 0xF3) {
            pp = 2;
            idx++;
        } else if (p[idx] == 0xF2) {
            pp = 3;
            idx++;
        }

        bool has_rex = false;
        uint8_t rex = 0;
        if (idx < max_len && p[idx] >= 0x40 && p[idx] <= 0x4F) {
            has_rex = true;
            rex = p[idx++];
        }
        rex_w = has_rex && ((rex & 8) != 0);
        rex_r = has_rex && ((rex & 4) != 0);
        rex_x = has_rex && ((rex & 2) != 0);
        rex_b = has_rex && ((rex & 1) != 0);

        if (idx >= max_len || p[idx] != 0x0F) {
            return false;
        }
        idx++;
        if (idx >= max_len) return false;
        opcode = p[idx++];
    }

    u32 op_size = 0;
    if (opcode == 0x29) {
        if (pp == 0 || pp == 1) {
            op_size = 16;
        } else {
            return false;
        }
    } else if (opcode == 0x11) {
        if (pp == 0 || pp == 1) {
            op_size = 16;
        } else if (pp == 2) {
            op_size = 4;
        } else if (pp == 3) {
            op_size = 8;
        } else {
            return false;
        }
    } else if (opcode == 0x7F) {
        if (pp == 1 || pp == 2) {
            op_size = 16;
        } else {
            return false;
        }
    } else if (opcode == 0xD6) {
        if (pp == 1) {
            op_size = 8;
        } else {
            return false;
        }
    } else if (opcode == 0x7E) {
        if (pp == 1) {
            op_size = rex_w ? 8 : 4;
        } else {
            return false;
        }
    } else {
        return false;
    }

    if (idx >= max_len) return false;
    uint8_t modrm = p[idx++];
    uint8_t mod = (modrm >> 6) & 3;
    uint8_t reg = (modrm >> 3) & 7;
    uint8_t rm  = modrm & 7;

    if (mod == 3) {
        return false;
    }

    VAddr ea = 0;

    if (rm != 4) {
        if (mod == 0 && rm == 5) {
            if (idx + 4 > max_len) return false;
            int32_t disp32 = 0;
            std::memcpy(&disp32, p + idx, 4);
            idx += 4;
            const u32 total_len = static_cast<u32>(idx);
            const VAddr next_rip = ctx->Rip + total_len;
            ea = next_rip + disp32;
        } else {
            const uint8_t base_idx = rm | (rex_b ? 8 : 0);
            ea = GetReg64(ctx, base_idx);
            if (mod == 1) {
                if (idx >= max_len) return false;
                const int8_t disp8 = static_cast<int8_t>(p[idx++]);
                ea += disp8;
            } else if (mod == 2) {
                if (idx + 4 > max_len) return false;
                int32_t disp32 = 0;
                std::memcpy(&disp32, p + idx, 4);
                idx += 4;
                ea += disp32;
            }
        }
    } else {
        if (idx >= max_len) return false;
        const uint8_t sib = p[idx++];
        const uint8_t scale = (sib >> 6) & 3;
        const uint8_t index = (sib >> 3) & 7;
        const uint8_t base  = sib & 7;

        const bool has_index = !(index == 4 && !rex_x);
        uint64_t index_val = 0;
        if (has_index) {
            const uint8_t index_idx = index | (rex_x ? 8 : 0);
            index_val = GetReg64(ctx, index_idx) << scale;
        }

        if (base == 5 && mod == 0) {
            if (idx + 4 > max_len) return false;
            int32_t disp32 = 0;
            std::memcpy(&disp32, p + idx, 4);
            idx += 4;
            ea = (has_index ? index_val : 0) + disp32;
        } else {
            const uint8_t base_idx = base | (rex_b ? 8 : 0);
            ea = GetReg64(ctx, base_idx);
            if (has_index) {
                ea += index_val;
            }
            if (mod == 1) {
                if (idx >= max_len) return false;
                const int8_t disp8 = static_cast<int8_t>(p[idx++]);
                ea += disp8;
            } else if (mod == 2) {
                if (idx + 4 > max_len) return false;
                int32_t disp32 = 0;
                std::memcpy(&disp32, p + idx, 4);
                idx += 4;
                ea += disp32;
            }
        }
    }

    uint8_t xmm_idx = reg | (rex_r ? 8 : 0);
#ifdef _WIN32
    uint8_t xmm_buf[16];
    std::memcpy(xmm_buf, &ctx->FltSave.XmmRegisters[xmm_idx].Low, 8);
    std::memcpy(xmm_buf + 8, &ctx->FltSave.XmmRegisters[xmm_idx].High, 8);
    std::memset(out.val_bytes, 0, sizeof(out.val_bytes));
    std::memcpy(out.val_bytes, xmm_buf, op_size);
    out.value = 0;
    std::memcpy(&out.value, xmm_buf, std::min<u32>(op_size, 8));
#endif

    out.ea = ea;
    out.size = op_size;
    out.len = static_cast<u32>(idx);
    return true;
}

static bool DecodeStoreFromBytes(const CONTEXT* ctx, const uint8_t* p, size_t max_len, DecodedStore& out) {
    if (DecodeMovStoreFromBytes(ctx, p, max_len, out)) {
        return true;
    }
    if (DecodeXmmStoreFromBytes(ctx, p, max_len, out)) {
        return true;
    }
    return false;
}

// orbisport (2026-11-05): the top remaining decode fallbacks in TLOU gameplay (run 232648, slow
// fault time over the run): eboot+0x9973bf `and byte [rbx+0x1f], 0x7f` 7.2 s, libc+0x3104e
// `rep movsq` (memcpy) 7.1 s, libc+0x3113c `rep stosq` (memset) 2.2 s.
struct ExtraStore {
    enum Kind { AndOr, RepStos, RepMovs, RmwInt } kind{};
    VAddr ea{0};   ///< AndOr: the byte; RmwInt: the operand; Rep*: rdi (the next element)
    u32 len{0};    ///< instruction length
    u8 imm{0};     ///< AndOr
    bool is_or{false};
    u32 elem{0};   ///< Rep*: 4 or 8; RmwInt: operand size 4 or 8
    // orbisport 2026-11-06: RmwInt = inc/dec m32/m64 (FF /0, /1), add/sub m32/m64, imm8 (83 /0, /5).
    // TLOU: eboot+0xf77d0d `inc dword [r14+0xd44]` (MeshRayCaster, 32% of slow-fault time) and
    // eboot+0xbddcac `add qword [r12+0x10], imm8` were decode fallbacks.
    enum RmwOp { Inc, Dec, Add, Sub } op{};
    s64 imm64{0};  ///< RmwInt add/sub: sign-extended imm8
};

/// Effective address of a ModRM memory operand (mod != 3). `idx` points after the ModRM byte and
/// is advanced past SIB and displacement; `tail` = bytes after them (immediates), for RIP-relative.
static bool ModrmAddress(const CONTEXT* ctx, const uint8_t* p, size_t max_len, size_t& idx,
                         uint8_t modrm, uint8_t rex, u32 tail, VAddr& ea) {
    const uint8_t mod = (modrm >> 6) & 3, rm = modrm & 7;
    const bool rex_x = (rex & 2) != 0, rex_b = (rex & 1) != 0;
    if (mod == 3) return false;
    s64 disp = 0;
    if (rm == 4) {
        if (idx >= max_len) return false;
        const uint8_t sib = p[idx++];
        const uint8_t scale = (sib >> 6) & 3, index = (sib >> 3) & 7, base = sib & 7;
        ea = 0;
        if (!(index == 4 && !rex_x)) ea += GetReg64(ctx, index | (rex_x ? 8 : 0)) << scale;
        if (base == 5 && mod == 0) {
            if (idx + 4 > max_len) return false;
            int32_t d; std::memcpy(&d, p + idx, 4); idx += 4; disp = d;
        } else {
            ea += GetReg64(ctx, base | (rex_b ? 8 : 0));
        }
    } else if (mod == 0 && rm == 5) {
        if (idx + 4 > max_len) return false;
        int32_t d; std::memcpy(&d, p + idx, 4); idx += 4;
        ea = ctx->Rip + idx + tail + d;
        return true;
    } else {
        ea = GetReg64(ctx, rm | (rex_b ? 8 : 0));
    }
    if (mod == 1) {
        if (idx >= max_len) return false;
        disp += static_cast<int8_t>(p[idx++]);
    } else if (mod == 2) {
        if (idx + 4 > max_len) return false;
        int32_t d; std::memcpy(&d, p + idx, 4); idx += 4; disp += d;
    }
    ea += disp;
    return true;
}

/// `and/or byte [m], imm8` (80 /4, 80 /1), `rep stos{d,q}` (F3 [REX.W] AB), `rep movs{d,q}`
/// (F3 [REX.W] A5). No other prefixes (segment, address size, lock) are accepted.
static bool DecodeExtraStore(const CONTEXT* ctx, const uint8_t* p, size_t max_len, ExtraStore& out) {
    size_t idx = 0;
    if (max_len >= 2 && p[0] == 0xF3) {
        idx = 1;
        u32 elem = 4;
        if (p[idx] >= 0x40 && p[idx] <= 0x4F) {
            if ((p[idx] & 0x8) == 0 || (p[idx] & 0x7) != 0) return false; // REX.W only
            elem = 8;
            ++idx;
        }
        if (idx >= max_len) return false;
        if (p[idx] != 0xAB && p[idx] != 0xA5) return false;
        out.kind = p[idx] == 0xAB ? ExtraStore::RepStos : ExtraStore::RepMovs;
        out.elem = elem;
        out.ea = ctx->Rdi;
        out.len = static_cast<u32>(idx + 1);
        return true;
    }
    uint8_t rex = 0;
    if (idx < max_len && p[idx] >= 0x40 && p[idx] <= 0x4F) rex = p[idx++];
    if (idx + 2 <= max_len && (p[idx] == 0xFF || p[idx] == 0x83)) {
        // inc/dec m (FF /0, /1) or add/sub m, imm8 (83 /0, /5). 32-bit, or 64-bit with REX.W.
        const bool is_ff = p[idx] == 0xFF;
        ++idx;
        const uint8_t modrm = p[idx++];
        const uint8_t reg = (modrm >> 3) & 7;
        if (is_ff ? (reg != 0 && reg != 1) : (reg != 0 && reg != 5)) return false;
        if (!ModrmAddress(ctx, p, max_len, idx, modrm, rex, is_ff ? 0 : 1, out.ea)) return false;
        if (is_ff) {
            out.op = reg == 0 ? ExtraStore::Inc : ExtraStore::Dec;
        } else {
            if (idx >= max_len) return false;
            out.imm64 = static_cast<int8_t>(p[idx++]);
            out.op = reg == 0 ? ExtraStore::Add : ExtraStore::Sub;
        }
        out.elem = (rex & 0x8) ? 8 : 4;
        out.kind = ExtraStore::RmwInt;
        out.len = static_cast<u32>(idx);
        return true;
    }
    if (idx + 2 <= max_len && (p[idx] == 0x01 || p[idx] == 0x29)) {
        // orbisport: add/sub m32/m64, r32/r64 (01 /r, 29 /r) for MeshRayCaster false-sharing
        // emulation. The register is read here before the instruction is skipped.
        const bool is_add = p[idx] == 0x01;
        ++idx;
        const uint8_t modrm = p[idx++];
        if ((modrm >> 6) == 3) return false; // register destination: not a store
        const uint8_t src = static_cast<uint8_t>(((modrm >> 3) & 7) | ((rex & 0x4) ? 8 : 0));
        if (!ModrmAddress(ctx, p, max_len, idx, modrm, rex, 0, out.ea)) return false;
        out.imm64 = static_cast<s64>(GetReg64(ctx, src));
        out.op = is_add ? ExtraStore::Add : ExtraStore::Sub;
        out.elem = (rex & 0x8) ? 8 : 4;
        out.kind = ExtraStore::RmwInt;
        out.len = static_cast<u32>(idx);
        return true;
    }
    if (idx + 2 > max_len || p[idx] != 0x80) return false;
    ++idx;
    const uint8_t modrm = p[idx++];
    const uint8_t reg = (modrm >> 3) & 7;
    if (reg != 4 && reg != 1) return false;
    if (!ModrmAddress(ctx, p, max_len, idx, modrm, rex, 1, out.ea)) return false;
    if (idx >= max_len) return false;
    out.imm = p[idx++];
    out.is_or = reg == 1;
    out.kind = ExtraStore::AndOr;
    out.len = static_cast<u32>(idx);
    return true;
}

/// Emulates an ExtraStore. `write(ea, size, bytes)` is the guarded write (false: not emulated,
/// nothing written); `read(addr, dst, size)` reads guest bytes that hold no GPU data. A rep
/// string op only does the elements up to the end of the faulting page (registers advanced as
/// the CPU would); with a count left, Rip stays and the CPU continues natively on the next page.
template <typename Write, typename Read>
static bool EmulateExtraStore(CONTEXT* ctx, VAddr fault_addr, VAddr page, Write&& write, Read&& read) {
    // ORBIS_FAULT_STORE_EMU_EXTRA: bit 1 and/or byte, 2 rep stos, 4 rep movs. Off by default:
    // with all three on, TLOU crashed after ~1 min (run 233536: read of 0xffffffffffffffff at
    // eboot+0xa6f673, a memset caller on the stack). Suspect: the skipped fault's readback also
    // refreshed the page's GPU-written bytes, which the game then read (stale without it).
    static const u32 enabled_kinds = [] {
        const char* env = std::getenv("ORBIS_FAULT_STORE_EMU_EXTRA");
        const u32 bits = env ? static_cast<u32>(std::strtoul(env, nullptr, 0)) & 15u : 0u;
        std::printf("GPU: fault store emulation extras: and/or %s, rep stos %s, rep movs %s, "
                    "inc/dec/add/sub %s (ORBIS_FAULT_STORE_EMU_EXTRA=%u)\n",
                    (bits & 1) ? "on" : "off", (bits & 2) ? "on" : "off", (bits & 4) ? "on" : "off",
                    (bits & 8) ? "on" : "off", bits);
        std::fflush(stdout);
        return bits;
    }();
    if (enabled_kinds == 0) {
        return false;
    }
    ExtraStore s{};
    if (!DecodeExtraStore(ctx, reinterpret_cast<const uint8_t*>(ctx->Rip), 15, s)) {
        return false;
    }
    const u32 kind_bit = s.kind == ExtraStore::AndOr     ? 1u
                         : s.kind == ExtraStore::RepStos ? 2u
                         : s.kind == ExtraStore::RepMovs ? 4u
                                                         : 8u;
    if ((enabled_kinds & kind_bit) == 0) {
        return false;
    }
    if (s.kind == ExtraStore::RmwInt) {
        const u32 size = s.elem;
        if (fault_addr < s.ea || fault_addr >= s.ea + size || (s.ea & 4095) + size > 4096) {
            return false; // must be this operand, within one page
        }
        u64 a = 0;
        if (!read(s.ea, &a, size)) {
            return false; // operand holds GPU data (true sharing): normal path
        }
        const u64 mask = size == 8 ? ~0ull : 0xffffffffull;
        const u64 sign = size == 8 ? (1ull << 63) : (1ull << 31);
        const bool is_add = s.op == ExtraStore::Inc || s.op == ExtraStore::Add;
        const u64 b = (s.op == ExtraStore::Inc || s.op == ExtraStore::Dec)
                          ? 1ull
                          : static_cast<u64>(s.imm64) & mask;
        const u64 res = (is_add ? a + b : a - b) & mask;
        u8 res_bytes[8];
        std::memcpy(res_bytes, &res, sizeof(res_bytes)); // little-endian: low `size` bytes first
        if (!write(s.ea, size, res_bytes)) {
            return false;
        }
        // Flags as the CPU sets them; inc/dec leave CF unchanged.
        u32 flags = ctx->EFlags & ~(0x4u | 0x10u | 0x40u | 0x80u | 0x800u);
        const bool of = is_add ? (((a ^ res) & (b ^ res) & sign) != 0)
                               : (((a ^ b) & (a ^ res) & sign) != 0);
        flags |= of ? 0x800u : 0u;
        flags |= (res & sign) ? 0x80u : 0u;
        flags |= res == 0 ? 0x40u : 0u;
        flags |= ((a ^ b ^ res) & 0x10) ? 0x10u : 0u;
        flags |= (std::popcount(static_cast<unsigned>(res & 0xff)) & 1) == 0 ? 0x4u : 0u;
        if (s.op == ExtraStore::Add || s.op == ExtraStore::Sub) {
            const bool cf = is_add ? res < a : a < b;
            flags = (flags & ~0x1u) | (cf ? 0x1u : 0u);
        }
        ctx->EFlags = flags;
        ctx->Rip += s.len;
        return true;
    }
    if (s.kind == ExtraStore::AndOr) {
        if (fault_addr != s.ea) {
            return false;
        }
        u8 old = 0;
        if (!read(s.ea, &old, 1)) {
            return false;
        }
        const u8 val = s.is_or ? static_cast<u8>(old | s.imm) : static_cast<u8>(old & s.imm);
        if (!write(s.ea, 1, &val)) {
            return false;
        }
        // Flags as the CPU sets them: CF = OF = 0; SF, ZF, PF from the result (AF undefined).
        u32 flags = ctx->EFlags & ~(0x1u | 0x4u | 0x40u | 0x80u | 0x800u);
        flags |= val == 0 ? 0x40u : 0u;
        flags |= (val & 0x80) ? 0x80u : 0u;
        flags |= (std::popcount(static_cast<unsigned>(val)) & 1) == 0 ? 0x4u : 0u;
        ctx->EFlags = flags;
        ctx->Rip += s.len;
        return true;
    }
    if ((ctx->EFlags & 0x400) != 0) {
        return false; // DF: backwards
    }
    const u64 count = ctx->Rcx;
    const VAddr dst = ctx->Rdi;
    if (count == 0 || fault_addr < dst || fault_addr >= dst + s.elem) {
        return false; // the fault must be the next element's store
    }
    const VAddr page_end = page + 4096;
    if (dst >= page_end) {
        return false;
    }
    const u64 n = std::min<u64>(count, (page_end - dst + s.elem - 1) / s.elem);
    const u32 bytes = static_cast<u32>(n * s.elem);
    alignas(16) u8 buf[4096 + 16];
    if (bytes > sizeof(buf)) {
        return false;
    }
    if (s.kind == ExtraStore::RepStos) {
        const u64 v = ctx->Rax;
        for (u64 i = 0; i < n; ++i) {
            std::memcpy(buf + i * s.elem, &v, s.elem);
        }
    } else {
        const VAddr src = ctx->Rsi;
        if (src < dst + bytes && dst < src + bytes) {
            return false; // overlapping copy: element order matters
        }
        if (!read(src, buf, bytes)) {
            return false;
        }
    }
    if (!write(dst, bytes, buf)) {
        return false;
    }
    ctx->Rdi += bytes;
    if (s.kind == ExtraStore::RepMovs) {
        ctx->Rsi += bytes;
    }
    ctx->Rcx = count - n;
    if (ctx->Rcx == 0) {
        ctx->Rip += s.len;
    }
    return true;
}

/// Startup check of the RmwInt decoder on the TLOU encodings (and that `lock` is refused).
static bool RmwIntSelfTest() {
    CONTEXT c{};
    c.R14 = 0x1000;
    c.R12 = 0x3000;
    ExtraStore s{};
    const uint8_t inc_d[] = {0x41, 0xff, 0x86, 0x44, 0x0d, 0x00, 0x00, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};
    const uint8_t add_q[] = {0x49, 0x83, 0x44, 0x24, 0x10, 0x05, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};
    const uint8_t lock_inc[] = {0xf0, 0x41, 0xff, 0x86, 0x44, 0x0d, 0x00, 0x00, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};
    const bool inc_ok = DecodeExtraStore(&c, inc_d, 15, s) && s.kind == ExtraStore::RmwInt &&
                        s.op == ExtraStore::Inc && s.ea == 0x1d44 && s.elem == 4 && s.len == 7;
    s = {};
    const bool add_ok = DecodeExtraStore(&c, add_q, 15, s) && s.kind == ExtraStore::RmwInt &&
                        s.op == ExtraStore::Add && s.ea == 0x3010 && s.elem == 8 && s.len == 6 &&
                        s.imm64 == 5;
    s = {};
    const bool lock_refused = !DecodeExtraStore(&c, lock_inc, 15, s);
    // add dword [r14+0xd2c], r9d (45 01 8e 2c 0d 00 00); sub qword [r12+0x10], rcx (49 29 4c 24 10);
    // lock add [r14+0xd2c], eax refused; add eax, ecx (register destination) refused.
    c.R9 = 0x1234;
    c.Rcx = 7;
    const uint8_t add_mr[] = {0x45, 0x01, 0x8e, 0x2c, 0x0d, 0x00, 0x00, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};
    const uint8_t sub_mr[] = {0x49, 0x29, 0x4c, 0x24, 0x10, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};
    const uint8_t lock_add[] = {0xf0, 0x41, 0x01, 0x86, 0x2c, 0x0d, 0x00, 0x00, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};
    const uint8_t add_rr[] = {0x01, 0xc8, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};
    s = {};
    const bool add_mr_ok = DecodeExtraStore(&c, add_mr, 15, s) && s.kind == ExtraStore::RmwInt &&
                           s.op == ExtraStore::Add && s.ea == 0x1d2c && s.elem == 4 && s.len == 7 &&
                           s.imm64 == 0x1234;
    s = {};
    const bool sub_mr_ok = DecodeExtraStore(&c, sub_mr, 15, s) && s.kind == ExtraStore::RmwInt &&
                           s.op == ExtraStore::Sub && s.ea == 0x3010 && s.elem == 8 && s.len == 5 &&
                           s.imm64 == 7;
    s = {};
    const bool lock_add_refused = !DecodeExtraStore(&c, lock_add, 15, s);
    s = {};
    const bool add_rr_refused = !DecodeExtraStore(&c, add_rr, 15, s);
    return inc_ok && add_ok && lock_refused && add_mr_ok && sub_mr_ok && lock_add_refused && add_rr_refused;
}

/// Startup check of DecodeExtraStore on the TLOU encodings.
static bool ExtraStoreSelfTest() {
    CONTEXT c{};
    c.Rbx = 0x200;
    c.Rdi = 0x5000;
    ExtraStore s{};
    const uint8_t andb[] = {0x80, 0x63, 0x1f, 0x7f, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};
    const uint8_t movsq[] = {0xf3, 0x48, 0xa5, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};
    const uint8_t stosq[] = {0xf3, 0x48, 0xab, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};
    const uint8_t stosd[] = {0xf3, 0xab, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};
    const uint8_t movb[] = {0xc6, 0x43, 0x1f, 0x7f, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90};
    return DecodeExtraStore(&c, andb, 15, s) && s.kind == ExtraStore::AndOr && s.ea == 0x21f &&
           s.imm == 0x7f && s.len == 4 && !s.is_or &&
           DecodeExtraStore(&c, movsq, 15, s) && s.kind == ExtraStore::RepMovs && s.elem == 8 &&
           s.len == 3 && s.ea == 0x5000 &&
           DecodeExtraStore(&c, stosq, 15, s) && s.kind == ExtraStore::RepStos && s.elem == 8 &&
           s.len == 3 &&
           DecodeExtraStore(&c, stosd, 15, s) && s.kind == ExtraStore::RepStos && s.elem == 4 &&
           s.len == 2 &&
           !DecodeExtraStore(&c, movb, 15, s) && RmwIntSelfTest();
}

static bool RunFaultStoreEmuSelfTest() {
    CONTEXT dummy_ctx{};
    dummy_ctx.ContextFlags = CONTEXT_FULL | CONTEXT_FLOATING_POINT;
    dummy_ctx.Rax = 0x10000;
    dummy_ctx.Rcx = 0x20000;
    dummy_ctx.Rdx = 0x30000;
    dummy_ctx.Rbx = 0x200;
    dummy_ctx.Rsp = 0xe0000;
    dummy_ctx.Rbp = 0xf0000;
    dummy_ctx.Rsi = 0x40000;
    dummy_ctx.Rdi = 0x50000;
    dummy_ctx.R8  = 0x60000;
    dummy_ctx.R9  = 0x70000;
    dummy_ctx.R10 = 0x80000;
    dummy_ctx.R11 = 0x90000;
    dummy_ctx.R12 = 0xa0000;
    dummy_ctx.R13 = 0xb0000;
    dummy_ctx.R14 = 0xc0000;
    dummy_ctx.R15 = 0xd0000;
    dummy_ctx.Rip = 0x400000;
    dummy_ctx.FltSave.XmmRegisters[0].Low = 0x0807060504030201ULL;
    dummy_ctx.FltSave.XmmRegisters[0].High = 0x100f0e0d0c0b0a09ULL;

    struct TestCase {
        std::vector<uint8_t> code;
        bool should_pass;
        u32 len;
        u32 size;
        VAddr ea;
        std::vector<uint8_t> expected_bytes;
    };

    auto u64_bytes = [](u64 v, u32 sz) {
        std::vector<uint8_t> b(sz);
        std::memcpy(b.data(), &v, sz);
        return b;
    };

    const std::vector<uint8_t> xmm0_16 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    const std::vector<uint8_t> xmm0_8  = {1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<uint8_t> xmm0_4  = {1, 2, 3, 4};

    const std::vector<TestCase> tests = {
        // Existing MOV tests
        { {0x48, 0xc7, 0x00, 0x00, 0x00, 0x00, 0x00}, true, 7, 8, 0x10000, u64_bytes(0, 8) },
        { {0xc7, 0x41, 0x10, 0x00, 0x00, 0x00, 0x00}, true, 7, 4, 0x20010, u64_bytes(0, 4) },
        { {0x48, 0xc7, 0x81, 0xc8, 0x0d, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00}, true, 11, 8, 0x20dc8, u64_bytes(0, 8) },
        { {0x4c, 0x89, 0x71, 0x08}, true, 4, 8, 0x20008, u64_bytes(0xc0000, 8) },
        { {0xc6, 0x44, 0x18, 0x2c, 0x00}, true, 5, 1, 0x1022c, u64_bytes(0, 1) },
        { {0x48, 0xc7, 0x00, 0xff, 0xff, 0xff, 0xff}, true, 7, 8, 0x10000, u64_bytes(0xffffffffffffffffULL, 8) },
        { {0x44, 0x89, 0x04, 0xc8}, true, 4, 4, 0x110000, u64_bytes(0x60000, 4) },
        { {0xc7, 0x05, 0x20, 0x00, 0x00, 0x00, 0x34, 0x12, 0x00, 0x00}, true, 10, 4, 0x40002a, u64_bytes(0x1234, 4) },
        { {0x88, 0x20}, false, 0, 0, 0, {} },

        // S5b XMM additions
        { {0xc5, 0xf8, 0x29, 0x43, 0xd0}, true, 5, 16, 0x200 - 0x30, xmm0_16 },
        { {0xc5, 0xfa, 0x11, 0x41, 0x08}, true, 5, 4, 0x20000 + 8, xmm0_4 },
        { {0x0f, 0x29, 0x01}, true, 3, 16, 0x20000, xmm0_16 },
        { {0x66, 0x0f, 0xd6, 0x41, 0x10}, true, 5, 8, 0x20000 + 0x10, xmm0_8 },
        { {0xc4, 0xc1, 0x78, 0x29, 0x06}, true, 5, 16, 0xc0000, xmm0_16 },
        { {0xc5, 0xfc, 0x29, 0x03}, false, 0, 0, 0, {} }
    };

    bool all_ok = true;
    for (const auto& t : tests) {
        dummy_ctx.Rip = 0x400000;
        DecodedStore ds{};
        bool res = DecodeStoreFromBytes(&dummy_ctx, t.code.data(), t.code.size(), ds);
        if (res != t.should_pass) {
            all_ok = false;
            break;
        }
        if (t.should_pass) {
            if (ds.len != t.len || ds.size != t.size || ds.ea != t.ea ||
                std::memcmp(ds.val_bytes, t.expected_bytes.data(), t.size) != 0) {
                all_ok = false;
                break;
            }
        }
    }

    std::printf("GPU: fault store emulation self-test: %s\n", all_ok ? "ok" : "FAIL");
    std::fflush(stdout);
    return all_ok;
}
#endif

int BufferCache::FaultStoreEmuMode() {
    static const int mode = [] {
        const char* env = std::getenv("ORBIS_FAULT_STORE_EMU");
        const int m = env ? std::atoi(env) : 0;
        if (m != 0) {
            std::printf("GPU: fault store emulation %s (ORBIS_FAULT_STORE_EMU=%d: 0 off, 1 on, 2 on + check)\n",
                        m == 1 ? "on" : "on + check", m);
#ifdef _WIN32
            RunFaultStoreEmuSelfTest();
#endif
            std::fflush(stdout);
        }
        return m;
    }();
    return mode;
}

struct PageCapEntry {
    VAddr page{0};
    u32 count{0};
    std::chrono::steady_clock::time_point window_start{};
    std::chrono::steady_clock::time_point suppressed_until{};
};
static constexpr size_t PAGE_CAP_SLOTS = 256;
static std::array<PageCapEntry, PAGE_CAP_SLOTS> page_cap_table{};
static std::mutex page_cap_mutex;

static bool CheckPageCap(VAddr page, std::chrono::steady_clock::time_point now) {
    // orbisport 2026-11-06: ORBIS_FAULT_EMU_PAGE_CAP = emulated stores per page per 2 ms before the
    // page falls back to a readback for 50 ms (default 32). TLOU's MeshRayCaster fills 32 ray
    // requests + counters on one page next to a 1 KiB GPU output (cs bc46cf49, pure false sharing)
    // and tripped the cap every batch: one ~10 ms readback instead of ~40-60 emulations.
    static const u32 cap = [] {
        const char* env = std::getenv("ORBIS_FAULT_EMU_PAGE_CAP");
        const u32 v = env ? static_cast<u32>(std::strtoul(env, nullptr, 0)) : 32u;
        std::printf("GPU: fault store emulation page cap %u stores per 2 ms (ORBIS_FAULT_EMU_PAGE_CAP)\n", v);
        std::fflush(stdout);
        return v;
    }();
    std::scoped_lock lk{page_cap_mutex};
    const size_t slot = (page >> 12) & (PAGE_CAP_SLOTS - 1);
    auto& entry = page_cap_table[slot];
    if (entry.page == page) {
        if (now < entry.suppressed_until) {
            return false;
        }
        if (now - entry.window_start <= std::chrono::milliseconds(2)) {
            entry.count++;
            if (entry.count > cap) {
                entry.suppressed_until = now + std::chrono::milliseconds(50);
                return false;
            }
        } else {
            entry.window_start = now;
            entry.count = 1;
        }
    } else {
        entry.page = page;
        entry.count = 1;
        entry.window_start = now;
        entry.suppressed_until = {};
    }
    return true;
}

struct FaultEmuStats {
    std::atomic<u64> emulated{0};
    std::atomic<u64> fb_decode{0};
    std::atomic<u64> fb_overlap{0};
    std::atomic<u64> fb_overlap_late{0};
    std::atomic<u64> fb_readback{0};   // under a readback recorded but not yet applied (2026-11-07)
    std::atomic<u64> fb_cap{0};
    std::atomic<u64> fb_image{0};
    std::atomic<u64> fb_other{0};
};
static FaultEmuStats emu_stats{};
struct DecodeFallbackEntry {
    VAddr rip{0};
    uint8_t bytes[8]{0};
    u64 count{0};
};
static constexpr size_t DECODE_FALLBACK_SLOTS = 64;
static std::array<DecodeFallbackEntry, DECODE_FALLBACK_SLOTS> decode_fallbacks{};
static std::mutex decode_fallbacks_mutex;

static void RecordDecodeFallback(VAddr rip, const uint8_t* p) {
    std::scoped_lock lk{decode_fallbacks_mutex};
    int empty_slot = -1;
    for (size_t i = 0; i < DECODE_FALLBACK_SLOTS; ++i) {
        if (decode_fallbacks[i].rip == rip) {
            decode_fallbacks[i].count++;
            return;
        }
        if (empty_slot < 0 && decode_fallbacks[i].rip == 0) {
            empty_slot = static_cast<int>(i);
        }
    }
    if (empty_slot >= 0) {
        decode_fallbacks[empty_slot].rip = rip;
        if (p) {
            std::memcpy(decode_fallbacks[empty_slot].bytes, p, 8);
        } else {
            std::memset(decode_fallbacks[empty_slot].bytes, 0, 8);
        }
        decode_fallbacks[empty_slot].count = 1;
    }
}


struct EmuSiteEntry {
    VAddr rip{0};
    u64 count{0};
};
static constexpr size_t EMU_SITE_SLOTS = 64;
static std::array<EmuSiteEntry, EMU_SITE_SLOTS> emu_sites{};
static std::mutex emu_sites_mutex;

static void RecordEmuSite(VAddr rip) {
    std::scoped_lock lk{emu_sites_mutex};
    int empty_slot = -1;
    for (size_t i = 0; i < EMU_SITE_SLOTS; ++i) {
        if (emu_sites[i].rip == rip) {
            emu_sites[i].count++;
            return;
        }
        if (empty_slot < 0 && emu_sites[i].rip == 0) {
            empty_slot = static_cast<int>(i);
        }
    }
    if (empty_slot >= 0) {
        emu_sites[empty_slot].rip = rip;
        emu_sites[empty_slot].count = 1;
    }
}

namespace {
/// orbisport (2026-11-08): where emulated stores spend their time. crash.c records a slow fault's
/// site from the context AFTER the handler, and an emulated store advances rip: the top "slow
/// fault" sites in TLOU (0x98340e = label reset 0x983407 + 7, 0x983446, 0x983481, 0xf77f77 =
/// 0xf77f71 + 6, 0xac3b7f..) are stores emulation HANDLED, each >1 ms, i.e. a wait inside this
/// path (tracker lock in IsRegionGpuModified, the texture cache mutex in AnyImageOverlaps, ...),
/// not readbacks. Per phase: total, max, and count over 1 ms per 5 s (ORBIS_FRAME_STATS).
constexpr int EmuPhaseCount = 8;
constexpr const char* EmuPhaseNames[EmuPhaseCount] = {
    "gpu-page check (tracker)", "image check (texture cache)", "page cap", "gpu ranges lock",
    "in-flight readbacks", "backing write", "bookkeeping", "whole"};
struct EmuPhaseStats {
    std::array<std::atomic<u64>, EmuPhaseCount> total_ns{};
    std::array<std::atomic<u64>, EmuPhaseCount> max_ns{};
    std::array<std::atomic<u64>, EmuPhaseCount> slow{};
};
EmuPhaseStats emu_phases;
inline u64 EmuNowNs() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}
inline void NoteEmuPhase(int phase, u64 ns) {
    emu_phases.total_ns[phase].fetch_add(ns, std::memory_order_relaxed);
    u64 max = emu_phases.max_ns[phase].load(std::memory_order_relaxed);
    while (ns > max &&
           !emu_phases.max_ns[phase].compare_exchange_weak(max, ns, std::memory_order_relaxed)) {
    }
    if (ns > 1'000'000) {
        emu_phases.slow[phase].fetch_add(1, std::memory_order_relaxed);
    }
}
struct EmuPhaseTimer {
    int phase;
    u64 start;
    explicit EmuPhaseTimer(int p) : phase(p), start(EmuNowNs()) {}
    ~EmuPhaseTimer() {
        NoteEmuPhase(phase, EmuNowNs() - start);
    }
};
void PrintEmuPhases() {
    std::string text;
    for (int i = 0; i < EmuPhaseCount; ++i) {
        const u64 total = emu_phases.total_ns[i].exchange(0, std::memory_order_relaxed);
        const u64 max = emu_phases.max_ns[i].exchange(0, std::memory_order_relaxed);
        const u64 slow = emu_phases.slow[i].exchange(0, std::memory_order_relaxed);
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%s%s %.1f ms, max %.2f ms, %llu >1 ms",
                      i ? "; " : "", EmuPhaseNames[i], total / 1e6, max / 1e6,
                      static_cast<unsigned long long>(slow));
        text += buf;
    }
    std::printf("Fault store emulation phases (5 s): %s\n", text.c_str());
}

// orbisport (2026-11-11, step 4 counters, no behavior change): what sharing a page with the game
// (ravencaio's GOW3_SHARE_UNFINISHED_WRITES: one fault opens the page for the rest of the frame)
// would replace. Every store fault on a GPU-modified page outside its GPU bytes (emulated or
// not) is noted by page and GPU frame: the distinct (page, frame) pairs are the faults sharing
// would cost, the stores the faults we pay now.
struct ShareCandidates {
    std::mutex mutex;
    std::unordered_set<u64> page_frames;
    std::unordered_set<u64> pages;
    u64 stores = 0, emulated = 0;
};
ShareCandidates share_candidates;

void NoteShareCandidate(VAddr page, bool emulated) {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_FRAME_STATS");
        return env && env[0] == '1';
    }();
    if (!enabled) {
        return;
    }
    const u64 frame = OrbisStats::gpu_frames.load(std::memory_order_relaxed);
    std::scoped_lock lk{share_candidates.mutex};
    share_candidates.page_frames.insert((page >> 12) | (frame << 40));
    share_candidates.pages.insert(page);
    ++share_candidates.stores;
    share_candidates.emulated += emulated;
}

void PrintShareCandidates() {
    u64 stores, emulated, page_frames, pages;
    {
        std::scoped_lock lk{share_candidates.mutex};
        stores = std::exchange(share_candidates.stores, 0);
        emulated = std::exchange(share_candidates.emulated, 0);
        page_frames = share_candidates.page_frames.size();
        pages = share_candidates.pages.size();
        share_candidates.page_frames.clear();
        share_candidates.pages.clear();
    }
    std::printf("Share candidates (5 s): %llu store faults beside GPU bytes (%llu emulated, %llu "
                "not) on %llu pages; one fault per page per frame would be %llu (%.1f stores per "
                "page-frame)\n",
                static_cast<unsigned long long>(stores), static_cast<unsigned long long>(emulated),
                static_cast<unsigned long long>(stores - emulated),
                static_cast<unsigned long long>(pages), static_cast<unsigned long long>(page_frames),
                page_frames ? double(stores) / double(page_frames) : 0.0);
}
} // namespace

void BufferCache::PrintFaultEmuStats() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_FRAME_STATS");
        return env && env[0] == '1';
    }();
    if (!enabled) {
        return;
    }
    static std::atomic<s64> last{std::chrono::steady_clock::now().time_since_epoch().count()};
    const s64 now = std::chrono::steady_clock::now().time_since_epoch().count();
    s64 prev = last.load(std::memory_order_relaxed);
    if (now - prev < std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                         std::chrono::seconds(5)).count() ||
        !last.compare_exchange_strong(prev, now)) {
        return;
    }

    const u64 n_emulated = emu_stats.emulated.exchange(0, std::memory_order_relaxed);
    const u64 n_decode   = emu_stats.fb_decode.exchange(0, std::memory_order_relaxed);
    const u64 n_overlap  = emu_stats.fb_overlap.exchange(0, std::memory_order_relaxed);
    const u64 n_overlap_late = emu_stats.fb_overlap_late.exchange(0, std::memory_order_relaxed);
    const u64 n_cap      = emu_stats.fb_cap.exchange(0, std::memory_order_relaxed);
    const u64 n_image    = emu_stats.fb_image.exchange(0, std::memory_order_relaxed);
    const u64 n_other    = emu_stats.fb_other.exchange(0, std::memory_order_relaxed);
    const u64 n_readback = emu_stats.fb_readback.exchange(0, std::memory_order_relaxed);
    const u64 m_fallbacks = n_decode + n_overlap + n_cap + n_image + n_other + n_readback;
    PrintEmuPhases();
    PrintShareCandidates();

    std::array<EmuSiteEntry, EMU_SITE_SLOTS> sites_copy{};
    {
        std::scoped_lock lk{emu_sites_mutex};
        sites_copy = emu_sites;
        emu_sites.fill({});
    }

    std::array<EmuSiteEntry, 5> top5{};
    for (size_t i = 0; i < EMU_SITE_SLOTS; ++i) {
        if (sites_copy[i].rip == 0 || sites_copy[i].count == 0) continue;
        for (size_t j = 0; j < 5; ++j) {
            if (sites_copy[i].count > top5[j].count) {
                for (size_t k = 4; k > j; --k) {
                    top5[k] = top5[k - 1];
                }
                top5[j] = sites_copy[i];
                break;
            }
        }
    }

    std::string sites_str;
    for (size_t i = 0; i < 5; ++i) {
        if (top5[i].rip == 0 || top5[i].count == 0) break;
        if (!sites_str.empty()) sites_str += ", ";
        uint64_t base = 0, end = 0;
        const char* guest = guest_module_of(top5[i].rip, &base, &end);
        char buf[128];
        if (guest) {
            char mod[64];
            std::strncpy(mod, guest, sizeof(mod) - 1);
            mod[sizeof(mod) - 1] = '\0';
            char* dot = std::strstr(mod, ".bin");
            if (dot) *dot = '\0';
            std::snprintf(buf, sizeof(buf), "%s+0x%llx %llu", mod,
                          static_cast<unsigned long long>(top5[i].rip - base),
                          static_cast<unsigned long long>(top5[i].count));
        } else {
            std::snprintf(buf, sizeof(buf), "0x%llx %llu",
                          static_cast<unsigned long long>(top5[i].rip),
                          static_cast<unsigned long long>(top5[i].count));
        }
        sites_str += buf;
    }
    if (sites_str.empty()) {
        sites_str = "none";
    }

    std::array<DecodeFallbackEntry, DECODE_FALLBACK_SLOTS> fb_copy{};
    {
        std::scoped_lock lk{decode_fallbacks_mutex};
        fb_copy = decode_fallbacks;
        decode_fallbacks.fill({});
    }

    std::array<DecodeFallbackEntry, 5> top_fb{};
    for (size_t i = 0; i < DECODE_FALLBACK_SLOTS; ++i) {
        if (fb_copy[i].rip == 0 || fb_copy[i].count == 0) continue;
        for (size_t j = 0; j < 5; ++j) {
            if (fb_copy[i].count > top_fb[j].count) {
                for (size_t k = 4; k > j; --k) {
                    top_fb[k] = top_fb[k - 1];
                }
                top_fb[j] = fb_copy[i];
                break;
            }
        }
    }

    std::string fb_str;
    for (size_t i = 0; i < 5; ++i) {
        if (top_fb[i].rip == 0 || top_fb[i].count == 0) break;
        if (!fb_str.empty()) fb_str += ", ";
        uint64_t base = 0, end = 0;
        const char* guest = guest_module_of(top_fb[i].rip, &base, &end);
        char where[64];
        if (guest) {
            char mod[64];
            std::strncpy(mod, guest, sizeof(mod) - 1);
            mod[sizeof(mod) - 1] = '\0';
            char* dot = std::strstr(mod, ".bin");
            if (dot) *dot = '\0';
            std::snprintf(where, sizeof(where), "%s+0x%llx", mod,
                          static_cast<unsigned long long>(top_fb[i].rip - base));
        } else {
            std::snprintf(where, sizeof(where), "0x%llx",
                          static_cast<unsigned long long>(top_fb[i].rip));
        }
        const auto& b = top_fb[i].bytes;
        char buf[128];
        std::snprintf(buf, sizeof(buf), "%s (%02x %02x %02x %02x %02x ..) %llu",
                      where, b[0], b[1], b[2], b[3], b[4],
                      static_cast<unsigned long long>(top_fb[i].count));
        fb_str += buf;
    }
    if (fb_str.empty()) {
        fb_str = "none";
    }

    std::printf("Fault store emulation (5 s): %llu emulated, %llu fallbacks (decode %llu, GPU-overlap %llu, overlap-late %llu, cap %llu, image %llu, other %llu, readback in flight %llu); top sites: %s; top decode fallbacks: %s\n",
                static_cast<unsigned long long>(n_emulated),
                static_cast<unsigned long long>(m_fallbacks),
                static_cast<unsigned long long>(n_decode),
                static_cast<unsigned long long>(n_overlap),
                static_cast<unsigned long long>(n_overlap_late),
                static_cast<unsigned long long>(n_cap),
                static_cast<unsigned long long>(n_image),
                static_cast<unsigned long long>(n_other),
                static_cast<unsigned long long>(n_readback),
                sites_str.c_str(),
                fb_str.c_str());
    std::fflush(stdout);
}

#ifdef _WIN32
static std::mutex s_same_value_mutex;
static std::unordered_map<u64, std::pair<u64, u64>> s_same_value_map; // rip -> {same_count, total_count}
static auto s_same_value_report_time = std::chrono::steady_clock::now();

static void NoteSameValueStoreDiagnostic(const CONTEXT* ctx, VAddr fault_addr) {
    // orbisport review 2026-10-31: diagnostic only, with the frame stats (a decode, a system call
    // and a shared lock on every guest write fault otherwise). ORBIS_SAME_VALUE_TRACE=0/1 overrides.
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_SAME_VALUE_TRACE");
        if (env && env[0]) {
            return env[0] == '1';
        }
        const char* stats = std::getenv("ORBIS_FRAME_STATS");
        return stats && stats[0] == '1';
    }();
    if (!enabled || !ctx) return;
    uint64_t mod_base = 0, mod_end = 0;
    if (!guest_module_of(ctx->Rip, &mod_base, &mod_end)) {
        return;
    }
    DecodedStore store{};
    if (!DecodeStoreFromBytes(ctx, reinterpret_cast<const uint8_t*>(ctx->Rip), 15, store)) {
        return;
    }
    if (store.size == 0 || store.size > 16) {
        return;
    }
    if (fault_addr < store.ea || fault_addr >= store.ea + store.size) {
        return;
    }
    uint8_t cur_bytes[16]{};
    SIZE_T bytes_read = 0;
    if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<LPCVOID>(store.ea), cur_bytes, store.size, &bytes_read) ||
        bytes_read != store.size) {
        return;
    }
    const bool same = (std::memcmp(cur_bytes, store.val_bytes, store.size) == 0);
    std::scoped_lock lock{s_same_value_mutex};
    auto& entry = s_same_value_map[ctx->Rip];
    if (same) {
        ++entry.first;
    }
    ++entry.second;

    const auto now = std::chrono::steady_clock::now();
    if (now - s_same_value_report_time >= std::chrono::seconds(5)) {
        s_same_value_report_time = now;
        std::vector<std::pair<u64, std::pair<u64, u64>>> items(s_same_value_map.begin(), s_same_value_map.end());
        s_same_value_map.clear();
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            return a.second.second > b.second.second;
        });
        std::string report;
        const size_t limit = std::min<size_t>(items.size(), 10);
        for (size_t i = 0; i < limit; ++i) {
            const u64 rip = items[i].first;
            const u64 same_c = items[i].second.first;
            const u64 total_c = items[i].second.second;
            uint64_t base = 0, end = 0;
            const char* mod_name = guest_module_of(rip, &base, &end);
            char buf[128];
            if (mod_name && base) {
                std::snprintf(buf, sizeof(buf), "%s+0x%llx %llu of %llu (%.1f%%)%s",
                              mod_name, (unsigned long long)(rip - base),
                              (unsigned long long)same_c, (unsigned long long)total_c,
                              total_c ? (same_c * 100.0 / total_c) : 0.0,
                              (i + 1 < limit) ? ", " : "");
            } else {
                std::snprintf(buf, sizeof(buf), "0x%llx %llu of %llu (%.1f%%)%s",
                              (unsigned long long)rip,
                              (unsigned long long)same_c, (unsigned long long)total_c,
                              total_c ? (same_c * 100.0 / total_c) : 0.0,
                              (i + 1 < limit) ? ", " : "");
            }
            report += buf;
        }
        if (!report.empty()) {
            std::printf("Same-value stores (5 s): %s\n", report.c_str());
            std::fflush(stdout);
        }
    }
}
#endif

bool BufferCache::TryEmulateBesideStore(CONTEXT* ctx, VAddr fault_addr) {
#ifdef _WIN32
    NoteSameValueStoreDiagnostic(ctx, fault_addr);
    const int mode = FaultStoreEmuMode();
    if (mode == 0 || !ctx) {
        return false;
    }

    // Guest code only, checked first: a fault in host code (GPU-side threads, ucrtbase memcpy)
    // leaves at once, before any buffer-cache or memory-tracker call (those threads may hold the
    // cache's locks; ReadMemory guards the same case with assume_locks).
    uint64_t mod_base = 0, mod_end = 0;
    if (!guest_module_of(ctx->Rip, &mod_base, &mod_end)) {
        emu_stats.fb_decode.fetch_add(1, std::memory_order_relaxed);
        PrintFaultEmuStats();
        return false;
    }

    const VAddr page = fault_addr & ~0xfffULL;
    EmuPhaseTimer whole_timer{7};
    bool page_gpu;
    {
        EmuPhaseTimer t{0};
        page_gpu = IsRegionGpuModified(page, 4096);
    }
    if (!page_gpu) {
        emu_stats.fb_other.fetch_add(1, std::memory_order_relaxed);
        PrintFaultEmuStats();
        return false;
    }

    // The guards and bookkeeping every emulated store goes through: no image, page cap, no GPU
    // bytes in [ea, ea + size), write through the backing alias, record for precise upload.
    const auto guarded_write = [&](VAddr ea, u32 size, const u8* bytes) -> bool {
        bool image;
        {
            EmuPhaseTimer t{1};
            image = texture_cache.AnyImageOverlaps(ea, size);
        }
        if (image) {
            emu_stats.fb_image.fetch_add(1, std::memory_order_relaxed);
            NoteShareCandidate(page, false);
            return false;
        }
        bool cap_ok;
        {
            EmuPhaseTimer t{2};
            cap_ok = CheckPageCap(page, std::chrono::steady_clock::now());
        }
        if (!cap_ok) {
            emu_stats.fb_cap.fetch_add(1, std::memory_order_relaxed);
            NoteShareCandidate(page, false);
            return false;
        }
        {
            EmuPhaseTimer t{3};
            std::scoped_lock lk{gpu_ranges_mutex};
            if (gpu_modified_ranges.Intersects(ea, size) ||
                (writing_begin < writing_end && writing_begin < (ea + size) && ea < writing_end)) {
                emu_stats.fb_overlap.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
        }
        // A readback recorded over these bytes will still write the GPU's (stale) copy of them:
        // the normal fault path waits for it and then lets the store happen (InFlightReadbackCovers).
        bool in_flight;
        {
            EmuPhaseTimer t{4};
            in_flight = InFlightReadbackCovers(ea, size);
        }
        if (in_flight) {
            emu_stats.fb_readback.fetch_add(1, std::memory_order_relaxed);
            NoteShareCandidate(page, false);
            return false;
        }
        OrbisWriteLog::PathScope trace_path{OrbisWriteLog::Path::FaultStoreEmu};
        bool written;
        {
            EmuPhaseTimer t{5};
            written = memory->TryWriteBacking(std::bit_cast<void*>(ea), bytes, size);
        }
        if (!written) {
            emu_stats.fb_other.fetch_add(1, std::memory_order_relaxed);
            NoteShareCandidate(page, false);
            return false;
        }
        NoteShareCandidate(page, true);
        EmuPhaseTimer book_timer{6};
        {
            std::scoped_lock lk{gpu_ranges_mutex};
            // A GPU write may have claimed these bytes while unlocked. The store already landed in
            // guest memory; still record it so ObtainBuffer repairs the GPU copy, and count the race.
            if (gpu_modified_ranges.Intersects(ea, size)) {
                emu_stats.fb_overlap_late.fetch_add(1, std::memory_order_relaxed);
            }
            beside_dirty.Add(ea, size);
            beside_dirty_ever.store(true, std::memory_order_release);
            RecordRecentBeside(ea);
        }
        NoteGuestWrite(ea, size, EpochSource::CpuBeside);
        if (mode == 2) {
            const u64 frame = OrbisStats::gpu_frames.load(std::memory_order_relaxed);
            const size_t slot = beside_ring_next.fetch_add(1, std::memory_order_relaxed) & (BESIDE_RING_SIZE - 1);
            beside_ring[slot] = {ea, size, frame};
        }
        emu_stats.emulated.fetch_add(1, std::memory_order_relaxed);
        beside_stores.fetch_add(1, std::memory_order_relaxed);
        beside_bytes.fetch_add(size, std::memory_order_relaxed);
        RecordEmuSite(ctx->Rip);
        return true;
    };
    const auto fallback_decode = [&] {
        RecordDecodeFallback(ctx->Rip, reinterpret_cast<const uint8_t*>(ctx->Rip));
        emu_stats.fb_decode.fetch_add(1, std::memory_order_relaxed);
        bool into_gpu_bytes;
        {
            std::scoped_lock lk{gpu_ranges_mutex};
            into_gpu_bytes = gpu_modified_ranges.Intersects(fault_addr, 1);
        }
        if (!into_gpu_bytes) {
            NoteShareCandidate(page, false);
        }
        PrintFaultEmuStats();
        return false;
    };

    DecodedStore store{};
    if (!DecodeStoreFromBytes(ctx, reinterpret_cast<const uint8_t*>(ctx->Rip), 15, store)) {
        static const bool extra_ok = [] {
            const bool ok = ExtraStoreSelfTest();
            std::printf("GPU: fault store emulation of and/or byte, rep movs, rep stos, inc/dec/add/sub: self-test %s\n",
                        ok ? "ok" : "FAILED (not used)");
            std::fflush(stdout);
            return ok;
        }();
        // Guest bytes without GPU data in them (those may not be downloaded yet: a native read
        // could need a readback the backing read would skip).
        const auto read_plain = [&](VAddr addr, void* dst, u32 size) -> bool {
            {
                std::scoped_lock lk{gpu_ranges_mutex};
                if (gpu_modified_ranges.Intersects(addr, size)) {
                    return false;
                }
            }
            return memory->TryReadBacking(std::bit_cast<void*>(addr), dst, size);
        };
        if (extra_ok && EmulateExtraStore(ctx, fault_addr, page, guarded_write, read_plain)) {
            tl_fault_emulated = true;
            PrintFaultEmuStats();
            return true;
        }
        return fallback_decode();
    }

    if (fault_addr < store.ea || fault_addr >= store.ea + store.size) {
        return fallback_decode();
    }
    if (!guarded_write(store.ea, store.size, store.val_bytes)) {
        PrintFaultEmuStats();
        return false;
    }
    ctx->Rip += store.len;
    tl_fault_emulated = true;
    PrintFaultEmuStats();
    return true;
#else
    return false;
#endif
}

// ---- Unified memory step 4: stale-until-sync reads (design Foundation B) ----
// A guest read fault on a GPU-written page whose OLDEST unsynced GPU write has not completed yet is
// served from guest memory as it is (the bytes before any unsynced GPU work, which is what the PS4
// shows before the GPU runs it), instead of waiting for that work and a readback. The faulting load
// is decoded and performed here; the page stays read-protected. Correctness rests on the label
// ordering rule: guest-visible EOP labels are written only after the GPU work before them has run
// (EOP gating), so a read the game makes after observing a label finds that work complete and takes
// the normal readback. Covered loads: mov r, m (8A/8B), movzx/movsx (0F B6/B7/BE/BF), movsxd (63),
// SSE movups/movupd/movaps/movapd/movdqu/movdqa/movss/movsd/movd/movq loads. Anything else (VEX,
// read-modify-write forms) takes the normal readback. ORBIS_UMM_STALE_READS=0: off.
#ifdef _WIN32
namespace {
struct DecodedLoad {
    // VexAddPs: vaddps x/ymm, x/ymm(src), m (the load done, then the add, under the guest MXCSR);
    // VexInsertPs: vinsertps xmm, xmm(src), m32, imm.
    enum Kind { Gpr, GprZx, GprSx, Xmm, XmmLow, VexAddPs, VexInsertPs };
    VAddr ea{0};
    u32 size{0};     // bytes read
    u32 len{0};      // instruction length
    Kind kind{Gpr};
    u8 reg{0};       // destination register (GPR or XMM index)
    u32 dst_size{0}; // GPR destination width
    bool vex{false}; // VEX-encoded: also zeroes the upper half of the YMM register
    u8 src{0};       // VexAddPs / VexInsertPs: the register operand (VEX.vvvv)
    u8 imm{0};       // VexInsertPs
    bool l256{false}; // VexAddPs: 256-bit (YMM)
};

/// The upper halves of YMM0-15 in an exception context (16 x 16 bytes), or null when the context
/// carries no AVX state.
u8* YmmUpperHalves(CONTEXT* ctx) {
    using LocateFn = PVOID(WINAPI*)(PCONTEXT, DWORD, PDWORD);
    static const LocateFn locate = reinterpret_cast<LocateFn>(reinterpret_cast<void*>(
        GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "LocateXStateFeature")));
    if (!locate) return nullptr;
    DWORD len = 0;
    auto* p = static_cast<u8*>(locate(ctx, 2 /* XSTATE_AVX */, &len));
    return p && len >= 256 ? p : nullptr;
}

void SetGpr(CONTEXT* ctx, u8 idx, u64 v) {
    DWORD64* regs[16] = {&ctx->Rax, &ctx->Rcx, &ctx->Rdx, &ctx->Rbx, &ctx->Rsp, &ctx->Rbp,
                         &ctx->Rsi, &ctx->Rdi, &ctx->R8,  &ctx->R9,  &ctx->R10, &ctx->R11,
                         &ctx->R12, &ctx->R13, &ctx->R14, &ctx->R15};
    *regs[idx & 15] = v;
}

/// The memory operand of a ModR/M byte (mod != 3) starting at p[idx]; advances idx past it. No
/// immediate follows a load, so a RIP-relative address is relative to the end of the displacement.
bool DecodeMemOperand(const CONTEXT* ctx, const u8* p, size_t max_len, size_t& idx, u8 modrm,
                      bool rex_x, bool rex_b, VAddr& ea) {
    const u8 mod = modrm >> 6, rm = modrm & 7;
    const auto disp32 = [&](s64& d) {
        if (idx + 4 > max_len) return false;
        s32 v;
        std::memcpy(&v, p + idx, 4);
        idx += 4;
        d = v;
        return true;
    };
    s64 d = 0;
    if (rm != 4) {
        if (mod == 0 && rm == 5) {
            if (!disp32(d)) return false;
            ea = ctx->Rip + idx + d;
            return true;
        }
        ea = GetReg64(ctx, rm | (rex_b ? 8 : 0));
    } else {
        if (idx >= max_len) return false;
        const u8 sib = p[idx++];
        const u8 scale = sib >> 6, index = (sib >> 3) & 7, base = sib & 7;
        const bool has_index = !(index == 4 && !rex_x);
        const u64 index_val = has_index ? GetReg64(ctx, index | (rex_x ? 8 : 0)) << scale : 0;
        if (base == 5 && mod == 0) {
            if (!disp32(d)) return false;
            ea = index_val + d;
            return true;
        }
        ea = GetReg64(ctx, base | (rex_b ? 8 : 0)) + index_val;
    }
    if (mod == 1) {
        if (idx >= max_len) return false;
        ea += static_cast<s8>(p[idx++]);
    } else if (mod == 2) {
        if (!disp32(d)) return false;
        ea += d;
    }
    return true;
}

/// VEX-encoded 128-bit loads (vmovss / vmovsd / vmovups / vmovupd / vmovaps / vmovapd / vmovdqu /
/// vmovdqa / vmovd / vmovq xmm, m): a VEX load also zeroes bits 128-255 of the YMM register
/// (out.vex; ApplyLoad clears them through the context's extended state).
bool DecodeVexLoad(const CONTEXT* ctx, const u8* p, size_t max_len, DecodedLoad& out) {
    size_t idx = 0;
    bool rex_r, rex_x = false, rex_b = false, w = false;
    u8 vvvv, l, pp, map = 1;
    if (max_len >= 2 && p[0] == 0xC5) {
        rex_r = !(p[1] & 0x80);
        vvvv = (~p[1] >> 3) & 15;
        l = (p[1] >> 2) & 1;
        pp = p[1] & 3;
        idx = 2;
    } else if (max_len >= 3 && p[0] == 0xC4) {
        rex_r = !(p[1] & 0x80);
        rex_x = !(p[1] & 0x40);
        rex_b = !(p[1] & 0x20);
        map = p[1] & 0x1f;
        if (map != 1 && map != 3) return false; // the 0F and 0F3A maps
        w = p[2] & 0x80;
        vvvv = (~p[2] >> 3) & 15;
        l = (p[2] >> 2) & 1;
        pp = p[2] & 3;
        idx = 3;
    } else {
        return false;
    }
    if (idx + 2 > max_len) return false;
    const u8 op = p[idx++];
    const u8 modrm = p[idx++];
    if ((modrm >> 6) == 3) return false;
    // Loads combined with arithmetic (inFamous): vaddps x/ymm, x/ymm, m (the auto-exposure grid sum,
    // eboot+0x1717c0) and vinsertps xmm, xmm, m32, imm (culling counts, eboot+0x3ee248).
    if (map == 1 && op == 0x58 && pp == 0) {
        out.kind = DecodedLoad::VexAddPs;
        out.size = l ? 32 : 16;
        out.l256 = l;
    } else if (map == 3 && op == 0x21 && pp == 1 && !l) {
        if ((modrm >> 6) == 0 && (modrm & 7) == 5) return false; // RIP-relative before an imm
        out.kind = DecodedLoad::VexInsertPs;
        out.size = 4;
    } else {
        out.kind = DecodedLoad::Gpr; // set below
    }
    if (out.kind == DecodedLoad::VexAddPs || out.kind == DecodedLoad::VexInsertPs) {
        out.reg = ((modrm >> 3) & 7) | (rex_r ? 8 : 0);
        out.src = vvvv;
        VAddr ea = 0;
        if (!DecodeMemOperand(ctx, p, max_len, idx, modrm, rex_x, rex_b, ea)) return false;
        if (out.kind == DecodedLoad::VexInsertPs) {
            if (idx + 1 > max_len) return false;
            out.imm = p[idx++];
        }
        out.ea = ea;
        out.len = static_cast<u32>(idx);
        out.vex = true;
        return true;
    }
    if (map != 1 || l || vvvv) return false; // plain loads: 128-bit, no second source
    switch (op) {
    case 0x10: // pp: 0 vmovups, 1 vmovupd, 2 vmovss, 3 vmovsd
        out.kind = pp >= 2 ? DecodedLoad::XmmLow : DecodedLoad::Xmm;
        out.size = pp == 2 ? 4 : pp == 3 ? 8 : 16;
        break;
    case 0x28: // vmovaps / vmovapd
        if (pp >= 2) return false;
        out.kind = DecodedLoad::Xmm;
        out.size = 16;
        break;
    case 0x6F: // vmovdqa (66) / vmovdqu (F3)
        if (pp != 1 && pp != 2) return false;
        out.kind = DecodedLoad::Xmm;
        out.size = 16;
        break;
    case 0x6E: // vmovd / vmovq xmm, m (66)
        if (pp != 1) return false;
        out.kind = DecodedLoad::XmmLow;
        out.size = w ? 8 : 4;
        break;
    case 0x7E: // vmovq xmm, m64 (F3)
        if (pp != 2) return false;
        out.kind = DecodedLoad::XmmLow;
        out.size = 8;
        break;
    default:
        return false;
    }
    out.reg = ((modrm >> 3) & 7) | (rex_r ? 8 : 0);
    VAddr ea = 0;
    if (!DecodeMemOperand(ctx, p, max_len, idx, modrm, rex_x, rex_b, ea)) return false;
    out.ea = ea;
    out.len = static_cast<u32>(idx);
    out.vex = true;
    return true;
}

bool DecodeLoad(const CONTEXT* ctx, const u8* p, size_t max_len, DecodedLoad& out) {
    if (max_len && (p[0] == 0xC5 || p[0] == 0xC4)) {
        return DecodeVexLoad(ctx, p, max_len, out);
    }
    size_t idx = 0;
    u8 pfx = 0;
    while (idx < max_len && (p[idx] == 0x66 || p[idx] == 0xF2 || p[idx] == 0xF3)) {
        if (pfx && pfx != p[idx]) return false;
        pfx = p[idx++];
    }
    bool has_rex = false, rex_w = false, rex_r = false, rex_x = false, rex_b = false;
    if (idx < max_len && (p[idx] & 0xF0) == 0x40) {
        const u8 r = p[idx++];
        has_rex = true;
        rex_w = r & 8;
        rex_r = r & 4;
        rex_x = r & 2;
        rex_b = r & 1;
    }
    if (idx >= max_len) return false;
    u8 op = p[idx++];
    bool two = false;
    if (op == 0x0F) {
        if (idx >= max_len) return false;
        op = p[idx++];
        two = true;
    }
    if (idx >= max_len) return false;
    const u8 modrm = p[idx++];
    if ((modrm >> 6) == 3) return false;
    const u8 reg_field = (modrm >> 3) & 7;
    out.reg = reg_field | (rex_r ? 8 : 0);
    if (!two) {
        if (op == 0x8B) {
            if (pfx == 0xF2 || pfx == 0xF3) return false;
            out.kind = DecodedLoad::Gpr;
            out.dst_size = rex_w ? 8 : (pfx == 0x66 ? 2 : 4);
            out.size = out.dst_size;
        } else if (op == 0x8A) {
            if (pfx || (!has_rex && reg_field >= 4)) return false; // AH..BH: not handled
            out.kind = DecodedLoad::Gpr;
            out.dst_size = 1;
            out.size = 1;
        } else if (op == 0x63) {
            if (!rex_w || pfx) return false;
            out.kind = DecodedLoad::GprSx;
            out.dst_size = 8;
            out.size = 4;
        } else {
            return false;
        }
    } else {
        switch (op) {
        case 0xB6:
        case 0xB7:
        case 0xBE:
        case 0xBF:
            if (pfx == 0xF2 || pfx == 0xF3) return false;
            out.size = (op == 0xB6 || op == 0xBE) ? 1 : 2;
            out.dst_size = rex_w ? 8 : (pfx == 0x66 ? 2 : 4);
            out.kind = (op == 0xB6 || op == 0xB7) ? DecodedLoad::GprZx : DecodedLoad::GprSx;
            break;
        case 0x10: // movups / movupd / movss / movsd
            if (pfx == 0xF3) {
                out.kind = DecodedLoad::XmmLow;
                out.size = 4;
            } else if (pfx == 0xF2) {
                out.kind = DecodedLoad::XmmLow;
                out.size = 8;
            } else {
                out.kind = DecodedLoad::Xmm;
                out.size = 16;
            }
            break;
        case 0x28: // movaps / movapd
            if (pfx == 0xF2 || pfx == 0xF3) return false;
            out.kind = DecodedLoad::Xmm;
            out.size = 16;
            break;
        case 0x6F: // movdqu / movdqa (not the MMX form)
            if (pfx != 0xF3 && pfx != 0x66) return false;
            out.kind = DecodedLoad::Xmm;
            out.size = 16;
            break;
        case 0x6E: // movd / movq xmm, m
            if (pfx != 0x66) return false;
            out.kind = DecodedLoad::XmmLow;
            out.size = rex_w ? 8 : 4;
            break;
        case 0x7E: // movq xmm, m64
            if (pfx != 0xF3) return false;
            out.kind = DecodedLoad::XmmLow;
            out.size = 8;
            break;
        default:
            return false;
        }
    }
    VAddr ea = 0;
    if (!DecodeMemOperand(ctx, p, max_len, idx, modrm, rex_x, rex_b, ea)) return false;
    out.ea = ea;
    out.len = static_cast<u32>(idx);
    return true;
}

void ApplyLoad(CONTEXT* ctx, const DecodedLoad& d, const u8* bytes) {
    if (d.kind == DecodedLoad::VexAddPs || d.kind == DecodedLoad::VexInsertPs) {
        u8* hi = YmmUpperHalves(ctx);
        u8 src[32]{};
        std::memcpy(src, &ctx->Xmm0 + (d.src & 15), 16);
        if (d.l256 && hi) {
            std::memcpy(src + 16, hi + 16 * (d.src & 15), 16);
        }
        u8 res[32]{};
        if (d.kind == DecodedLoad::VexAddPs) {
            // The add the CPU would have done, under the guest's MXCSR (rounding, FTZ/DAZ).
            const unsigned host_csr = _mm_getcsr();
            const unsigned guest_csr = ctx->MxCsr | 0x1f80; // exceptions masked, as the CPU had them
            if (guest_csr != host_csr) _mm_setcsr(guest_csr);
            for (u32 half = 0; half < (d.l256 ? 2u : 1u); ++half) {
                const __m128 a = _mm_loadu_ps(reinterpret_cast<const float*>(src + 16 * half));
                const __m128 m = _mm_loadu_ps(reinterpret_cast<const float*>(bytes + 16 * half));
                _mm_storeu_ps(reinterpret_cast<float*>(res + 16 * half), _mm_add_ps(a, m));
            }
            if (guest_csr != host_csr) _mm_setcsr(host_csr);
        } else {
            std::memcpy(res, src, 16);
            std::memcpy(res + 4 * ((d.imm >> 4) & 3), bytes, 4);
            for (u32 i = 0; i < 4; ++i) {
                if (d.imm & (1u << i)) std::memset(res + 4 * i, 0, 4);
            }
        }
        std::memcpy(&ctx->Xmm0 + (d.reg & 15), res, 16);
        if (hi) {
            std::memcpy(hi + 16 * (d.reg & 15), res + 16, 16); // zero for a 128-bit result
        }
        ctx->Rip += d.len;
        return;
    }
    if (d.kind == DecodedLoad::Xmm || d.kind == DecodedLoad::XmmLow) {
        u8 v[16]{};
        std::memcpy(v, bytes, d.size); // XmmLow: the rest of the register is zeroed
        std::memcpy(&ctx->Xmm0 + (d.reg & 15), v, 16);
        if (d.vex) {
            if (u8* hi = YmmUpperHalves(ctx)) {
                std::memset(hi + 16 * (d.reg & 15), 0, 16);
            }
        }
    } else {
        u64 raw = 0;
        std::memcpy(&raw, bytes, d.size);
        u64 val = raw;
        if (d.kind == DecodedLoad::GprSx) {
            const unsigned bits = d.size * 8;
            val = static_cast<u64>(static_cast<s64>(raw << (64 - bits)) >> (64 - bits));
        }
        const u64 old = GetReg64(ctx, d.reg);
        switch (d.dst_size) {
        case 8: SetGpr(ctx, d.reg, val); break;
        case 4: SetGpr(ctx, d.reg, val & 0xffffffffull); break; // zero-extends
        case 2: SetGpr(ctx, d.reg, (old & ~0xffffull) | (val & 0xffff)); break;
        default: SetGpr(ctx, d.reg, (old & ~0xffull) | (val & 0xff)); break;
        }
    }
    ctx->Rip += d.len;
}

/// Checks the decoder and the register write-back on known encodings; false on any mismatch.
bool StaleLoadSelfTest() {
    CONTEXT c{};
    c.Rip = 0x400000;
    c.Rax = 0x1000;
    c.Rbx = 0x2000;
    c.Rcx = 3;
    c.Rsi = 0x3000;
    c.Rdi = 0x4000;
    c.Rsp = 0x5000;
    c.R8 = 0x6000;
    c.R13 = 0x7000;
    struct Case {
        std::vector<u8> code;
        bool ok;
        VAddr ea;
        u32 size, len;
        DecodedLoad::Kind kind;
        u8 reg;
    };
    const std::vector<Case> cases = {
        {{0x48, 0x8B, 0x43, 0x10}, true, 0x2010, 8, 4, DecodedLoad::Gpr, 0},       // mov rax,[rbx+10h]
        {{0x8B, 0x0C, 0x8E}, true, 0x300C, 4, 3, DecodedLoad::Gpr, 1},             // mov ecx,[rsi+rcx*4]
        {{0x0F, 0xB6, 0x47, 0x05}, true, 0x4005, 1, 4, DecodedLoad::GprZx, 0},     // movzx eax,byte[rdi+5]
        {{0x48, 0x63, 0x50, 0x08}, true, 0x1008, 4, 4, DecodedLoad::GprSx, 2},     // movsxd rdx,[rax+8]
        {{0xF3, 0x0F, 0x10, 0x05, 0x10, 0, 0, 0}, true, 0x400018, 4, 8,
         DecodedLoad::XmmLow, 0},                                                  // movss xmm0,[rip+10h]
        {{0x0F, 0x28, 0x4C, 0x24, 0x20}, true, 0x5020, 16, 5, DecodedLoad::Xmm, 1}, // movaps xmm1,[rsp+20h]
        {{0x44, 0x8B, 0x44, 0x24, 0x30}, true, 0x5030, 4, 5, DecodedLoad::Gpr, 8}, // mov r8d,[rsp+30h]
        {{0x66, 0x8B, 0x06}, true, 0x3000, 2, 3, DecodedLoad::Gpr, 0},             // mov ax,[rsi]
        {{0x66, 0x0F, 0x6F, 0x03}, true, 0x2000, 16, 4, DecodedLoad::Xmm, 0},      // movdqa xmm0,[rbx]
        {{0xC5, 0xFA, 0x10, 0x08}, true, 0x1000, 4, 4, DecodedLoad::XmmLow, 1},    // vmovss xmm1,[rax] (exposure read)
        {{0xC5, 0xF8, 0x10, 0x43, 0x10}, true, 0x2010, 16, 5, DecodedLoad::Xmm, 0}, // vmovups xmm0,[rbx+10h]
        {{0xC4, 0xC1, 0x7A, 0x10, 0x00}, true, 0x6000, 4, 5, DecodedLoad::XmmLow, 0}, // vmovss xmm0,[r8]
        {{0xC5, 0xFE, 0x6F, 0x06}, false, 0, 0, 0, DecodedLoad::Gpr, 0},           // vmovdqu ymm0,[rsi]: 256-bit, no
        {{0xC5, 0xF2, 0x10, 0x08}, false, 0, 0, 0, DecodedLoad::Gpr, 0},           // vvvv != 1111: no
        {{0xC4, 0xC1, 0x7C, 0x58, 0x45, 0xE0}, true, 0x6FE0, 32, 6, DecodedLoad::VexAddPs, 0}, // vaddps ymm0,ymm0,[r13-20h]
        {{0xC4, 0xC1, 0x74, 0x58, 0x4D, 0x00}, true, 0x7000, 32, 6, DecodedLoad::VexAddPs, 1}, // vaddps ymm1,ymm1,[r13]
        {{0xC4, 0xC3, 0x79, 0x21, 0x45, 0x14, 0x10}, true, 0x7014, 4, 7, DecodedLoad::VexInsertPs, 0}, // vinsertps xmm0,xmm0,[r13+14h],10h
        {{0xC5, 0xF9, 0x58, 0x00}, false, 0, 0, 0, DecodedLoad::Gpr, 0},           // vaddpd: no
        {{0x8A, 0x60, 0x01}, false, 0, 0, 0, DecodedLoad::Gpr, 0},                 // mov ah,[rax+1]: no
        {{0x48, 0x03, 0x03}, false, 0, 0, 0, DecodedLoad::Gpr, 0},                 // add rax,[rbx]: no
    };
    for (const auto& t : cases) {
        DecodedLoad d{};
        const bool ok = DecodeLoad(&c, t.code.data(), t.code.size(), d);
        if (ok != t.ok) return false;
        if (ok && (d.ea != t.ea || d.size != t.size || d.len != t.len || d.kind != t.kind ||
                   d.reg != t.reg)) {
            return false;
        }
    }
    // Write-back: a sign-extending byte load into a 32-bit register zero-extends to 64 bits; a
    // 16-bit destination keeps the upper bits.
    CONTEXT w{};
    w.Rax = 0xAAAAAAAAAAAAAAAAull;
    DecodedLoad sx{};
    sx.kind = DecodedLoad::GprSx;
    sx.size = 1;
    sx.dst_size = 4;
    sx.reg = 0;
    sx.len = 3;
    const u8 b80[1] = {0x80};
    ApplyLoad(&w, sx, b80);
    if (w.Rax != 0x00000000FFFFFF80ull || w.Rip != 3) return false;
    w.Rbx = 0x1111111111111111ull;
    DecodedLoad w16{};
    w16.kind = DecodedLoad::Gpr;
    w16.size = 2;
    w16.dst_size = 2;
    w16.reg = 3;
    const u8 v16[2] = {0x34, 0x12};
    ApplyLoad(&w, w16, v16);
    if (w.Rbx != 0x1111111111111234ull) return false;
    // vinsertps xmm2, xmm3, m32, 0x19: lane 1 from memory, lanes 0 and 3 zeroed.
    const float x3[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    std::memcpy(&w.Xmm0 + 3, x3, 16);
    DecodedLoad ins{};
    ins.kind = DecodedLoad::VexInsertPs;
    ins.size = 4;
    ins.reg = 2;
    ins.src = 3;
    ins.imm = 0x19;
    const float m9 = 9.0f;
    ApplyLoad(&w, ins, reinterpret_cast<const u8*>(&m9));
    float r[4];
    std::memcpy(r, &w.Xmm0 + 2, 16);
    if (r[0] != 0.0f || r[1] != 9.0f || r[2] != 3.0f || r[3] != 0.0f) return false;
    // vaddps xmm4, xmm3, m128 (no AVX state in this context: low half only).
    w.MxCsr = 0x1f80;
    DecodedLoad add{};
    add.kind = DecodedLoad::VexAddPs;
    add.size = 16;
    add.reg = 4;
    add.src = 3;
    const float m4[4] = {0.5f, 0.25f, -3.0f, 10.0f};
    ApplyLoad(&w, add, reinterpret_cast<const u8*>(m4));
    std::memcpy(r, &w.Xmm0 + 4, 16);
    return r[0] == 1.5f && r[1] == 2.25f && r[2] == 0.0f && r[3] == 14.0f;
}

struct StaleReadStats {
    std::atomic<u64> emulated{0}, not_guest{0}, decode{0}, not_gpu{0}, unknown{0}, done{0},
        image{0}, outside{0}, beside{0};
    std::atomic<s64> last_print{0};
    std::atomic<u64> decode_rip[4]{};
};
StaleReadStats stale_stats;

// orbisport (2026-12-01, diag): which guest code is served stale data, and a way to exempt sites.
// ORBIS_UMM_STALE_SITES=1: the 5 s line lists the busiest sites (module offset, count, a sample data
// address). ORBIS_UMM_STALE_EXCLUDE=<hex>[,<hex>...]: loads at these module offsets take the
// normal (waiting) readback instead (inFamous: particles missing while the rest looks right; the
// all-or-nothing ORBIS_UMM_STALE_READS=0 made everything slow). Both off by default: no change.
struct StaleSite {
    std::atomic<u64> off{0};
    std::atomic<u64> count{0};
    std::atomic<u64> addr{0};
};
constexpr u32 StaleSiteSlots = 256;
StaleSite stale_sites[StaleSiteSlots];

bool StaleSitesEnabled() {
    static const bool on = [] {
        const char* e = std::getenv("ORBIS_UMM_STALE_SITES");
        return e && e[0] == '1';
    }();
    return on;
}

void RecordStaleSite(u64 off, VAddr addr) {
    const u64 key = off + 1;   // 0 marks a free slot
    u32 h = static_cast<u32>((key * 0x9E3779B97F4A7C15ull) >> 56);
    for (u32 probe = 0; probe < 16; ++probe, h = (h + 1) % StaleSiteSlots) {
        auto& s = stale_sites[h];
        u64 cur = s.off.load(std::memory_order_relaxed);
        if (cur == 0 && s.off.compare_exchange_strong(cur, key)) {
            cur = key;
        }
        if (cur == key) {
            s.count.fetch_add(1, std::memory_order_relaxed);
            s.addr.store(addr, std::memory_order_relaxed);
            return;
        }
    }
}

std::string TakeStaleSites() {
    struct Row {
        u64 off, count, addr;
    };
    std::vector<Row> rows;
    for (auto& s : stale_sites) {
        const u64 n = s.count.exchange(0, std::memory_order_relaxed);
        if (n) {
            rows.push_back({s.off.load(std::memory_order_relaxed) - 1, n,
                            s.addr.load(std::memory_order_relaxed)});
        }
    }
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.count > b.count; });
    std::string out;
    for (size_t i = 0; i < rows.size() && i < 16; ++i) {
        char item[96];
        std::snprintf(item, sizeof(item), "%s+0x%llx %llu (at %#llx)", i ? ", " : "",
                      (unsigned long long)rows[i].off, (unsigned long long)rows[i].count,
                      (unsigned long long)rows[i].addr);
        out += item;
    }
    return out;
}

bool StaleSiteExcluded(u64 off) {
    static const std::vector<u64> list = [] {
        std::vector<u64> v;
        const char* e = std::getenv("ORBIS_UMM_STALE_EXCLUDE");
        while (e && *e) {
            char* end = nullptr;
            const unsigned long long x = std::strtoull(e, &end, 16);
            if (end == e) {
                break;
            }
            v.push_back(x);
            e = *end ? end + 1 : end;
        }
        if (!v.empty()) {
            std::printf("GPU: stale reads off at %zu guest sites (ORBIS_UMM_STALE_EXCLUDE)\n",
                        v.size());
            std::fflush(stdout);
        }
        return v;
    }();
    return !list.empty() && std::find(list.begin(), list.end(), off) != list.end();
}
} // namespace
#endif

bool BufferCache::TryEmulateStaleLoad(void* context, VAddr fault_addr) {
#ifdef _WIN32
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_UMM_STALE_READS");
        bool on = !(env && env[0] == '0');
        const bool test_ok = StaleLoadSelfTest();
        if (!test_ok) {
            on = false;
        }
        std::printf("GPU: unified memory stale-until-sync reads %s (ORBIS_UMM_STALE_READS; load "
                    "decoder self-test %s)\n",
                    on ? "on" : "off", test_ok ? "passed" : "FAILED, so off");
        std::fflush(stdout);
        return on;
    }();
    auto* ep = static_cast<EXCEPTION_POINTERS*>(context);
    if (!enabled || !ep || !ep->ContextRecord) {
        return false;
    }
    CONTEXT* ctx = ep->ContextRecord;
    auto& st = stale_stats;
    const auto print = [&] {
        const s64 now = std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
        s64 last = st.last_print.load(std::memory_order_relaxed);
        if (now - last < 5 || !st.last_print.compare_exchange_strong(last, now)) {
            return;
        }
        const u64 em = st.emulated.exchange(0), ng = st.not_guest.exchange(0),
                  de = st.decode.exchange(0), nv = st.not_gpu.exchange(0),
                  un = st.unknown.exchange(0), dn = st.done.exchange(0), im = st.image.exchange(0),
                  ou = st.outside.exchange(0), bs = st.beside.exchange(0);
        if (!(em || de || nv || un || dn || im || ou || bs)) {
            return;
        }
        u64 mb = 0, me = 0;
        char rips[160] = "";
        size_t at = 0;
        for (auto& r : st.decode_rip) {
            const u64 rip = r.exchange(0);
            if (rip && guest_module_of(rip, &mb, &me) && at < sizeof(rips) - 24) {
                at += std::snprintf(rips + at, sizeof(rips) - at, " +0x%llx",
                                    (unsigned long long)(rip - mb));
            }
        }
        std::printf("UMM stale reads (5 s): %llu served without waiting, %llu beside GPU data (bytes "
                    "the GPU did not write); normal readback: %llu GPU "
                    "work already done, %llu undecoded loads (last at%s), %llu oldest write "
                    "unknown, %llu not GPU-written, %llu under an image, %llu outside the load, "
                    "%llu not guest code\n",
                    (unsigned long long)em, (unsigned long long)bs, (unsigned long long)dn,
                    (unsigned long long)de,
                    at ? rips : " -", (unsigned long long)un, (unsigned long long)nv,
                    (unsigned long long)im, (unsigned long long)ou, (unsigned long long)ng);
        if (StaleSitesEnabled()) {
            std::printf("UMM stale read sites (5 s): %s\n", TakeStaleSites().c_str());
        }
        std::fflush(stdout);
    };
    u64 mod_base = 0, mod_end = 0;
    if (!guest_module_of(ctx->Rip, &mod_base, &mod_end)) {
        st.not_guest.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    DecodedLoad d{};
    if (!DecodeLoad(ctx, reinterpret_cast<const u8*>(ctx->Rip), 15, d) ||
        ((d.kind == DecodedLoad::Xmm || d.kind == DecodedLoad::XmmLow ||
          d.kind == DecodedLoad::VexAddPs || d.kind == DecodedLoad::VexInsertPs) &&
         (ctx->ContextFlags & CONTEXT_FLOATING_POINT) != CONTEXT_FLOATING_POINT) ||
        (d.vex && !YmmUpperHalves(ctx))) {
        st.decode.fetch_add(1, std::memory_order_relaxed);
        st.decode_rip[st.decode.load(std::memory_order_relaxed) & 3].store(
            ctx->Rip, std::memory_order_relaxed);
        print();
        return false;
    }
    if (fault_addr < (d.ea & ~VAddr{4095}) || fault_addr >= d.ea + d.size) {
        st.outside.fetch_add(1, std::memory_order_relaxed);
        print();
        return false;
    }
    // Byte-precise ("read beside GPU data"): the page is locked because the GPU wrote some of
    // it, but these bytes are not GPU-written, no readback in flight will write them and no image
    // holds them, so guest memory already has their current value. Spider-Man: the readback
    // manager reads its own object (eboot+0x12aa2b9) on the page the exposure bytes share and
    // waited up to 76-85 ms per read for the GPU's neighbouring bytes. ORBIS_UMM_BESIDE_READS=0: off.
    static const bool beside_reads = [] {
        const char* env = std::getenv("ORBIS_UMM_BESIDE_READS");
        const bool on = !(env && env[0] == '0');
        std::printf("GPU: unified memory byte-precise reads beside GPU data %s "
                    "(ORBIS_UMM_BESIDE_READS)\n",
                    on ? "on" : "off");
        std::fflush(stdout);
        return on;
    }();
    if (beside_reads) {
        bool beside;
        {
            std::scoped_lock lk{gpu_ranges_mutex};
            beside = !gpu_modified_ranges.Intersects(d.ea, d.size) &&
                     !(writing_begin < writing_end && writing_begin < d.ea + d.size &&
                       d.ea < writing_end);
        }
        if (beside && !InFlightReadbackCovers(d.ea, d.size) &&
            !texture_cache.AnyImageOverlaps(d.ea, d.size)) {
            u8 bytes[32]{};
            if (memory->TryReadBacking(reinterpret_cast<void*>(d.ea), bytes, d.size)) {
                ApplyLoad(ctx, d, bytes);
                st.beside.fetch_add(1, std::memory_order_relaxed);
                tl_fault_emulated = true;
                print();
                return true;
            }
        }
    }
    for (VAddr page = d.ea & ~VAddr{4095}; page < d.ea + d.size; page += 4096) {
        if (!IsRegionGpuModified(page, 4096)) {
            st.not_gpu.fetch_add(1, std::memory_order_relaxed);
            print();
            return false;
        }
        const u64 first = GpuWriteTicks::First(page);
        if (!first) {
            st.unknown.fetch_add(1, std::memory_order_relaxed);
            print();
            return false;
        }
        if (scheduler.IsFree(first)) {
            st.done.fetch_add(1, std::memory_order_relaxed);
            print();
            return false;
        }
        if (texture_cache.AnyImageOverlaps(page, 4096)) {
            st.image.fetch_add(1, std::memory_order_relaxed);
            print();
            return false;
        }
    }
    // orbisport (2026-12-01, diag): ORBIS_UMM_STALE_EXCLUDE sites wait for the GPU's data.
    const u64 site = ctx->Rip - mod_base;
    if (StaleSiteExcluded(site)) {
        return false;
    }
    u8 bytes[32]{};
    if (!memory->TryReadBacking(reinterpret_cast<void*>(d.ea), bytes, d.size)) {
        st.outside.fetch_add(1, std::memory_order_relaxed);
        print();
        return false;
    }
    ApplyLoad(ctx, d, bytes);
    if (StaleSitesEnabled()) {
        RecordStaleSite(site, d.ea);
    }
    st.emulated.fetch_add(1, std::memory_order_relaxed);
    tl_fault_emulated = true;
    print();
    return true;
#else
    (void)context;
    (void)fault_addr;
    return false;
#endif
}

void BufferCache::PrintDiscardStats() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_FRAME_STATS");
        return env && env[0] == '1';
    }();
    if (!enabled) {
        return;
    }
    static std::atomic<s64> last{std::chrono::steady_clock::now().time_since_epoch().count()};
    const s64 now = std::chrono::steady_clock::now().time_since_epoch().count();
    s64 prev = last.load(std::memory_order_relaxed);
    if (now - prev < std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                         std::chrono::seconds(5)).count() ||
        !last.compare_exchange_strong(prev, now)) {
        return;
    }
    std::printf("Ring discard (5 s): %llu allocations, %llu pages, %llu GPU-modified pages handed to "
                "the CPU without a download, %llu left to the fault path\n",
                (unsigned long long)discard_stats.calls.exchange(0),
                (unsigned long long)discard_stats.pages.exchange(0),
                (unsigned long long)discard_stats.discarded.exchange(0),
                (unsigned long long)discard_stats.skipped.exchange(0));
    std::fflush(stdout);
}

void BufferCache::FilterUploadBySnapshots(VAddr addr, u64 size, auto&& add) {
    const VAddr end = addr + size;
    boost::container::small_vector<std::pair<VAddr, VAddr>, 8> keep;    // GPU's bytes: skipped
    boost::container::small_vector<std::pair<VAddr, VAddr>, 8> changed; // game's bytes: uploaded
    {
        std::scoped_lock ranges_lock{gpu_ranges_mutex};
        const u64 frame = GpuFrameNow();
        auto it = gpu_snapshots.upper_bound(addr);
        if (it != gpu_snapshots.begin()) {
            --it;
        }
        for (; it != gpu_snapshots.end() && it->first < end; ++it) {
            const VAddr start = std::max(it->first, addr);
            const VAddr stop = std::min(it->second.end, end);
            if (start >= stop) {
                continue;
            }
            // A live range is rewritten by the GPU every frame, which drops its snapshot. One that
            // outlived a frame was abandoned by the GPU: the memory may be the game's again (a
            // zero written over a zero snapshot would look unchanged), so the game's bytes win.
            if (frame > it->second.frame + LiveFrames()) {
                changed.emplace_back(start, stop);
                fs_stats.expired_bytes.fetch_add(stop - start, std::memory_order_relaxed);
                continue;
            }
            const u8* snap = it->second.bytes.data() + (start - it->first);
            const u8* guest = reinterpret_cast<const u8*>(start);
            for (VAddr p = start; p < stop;) {
                const bool same = guest[p - start] == snap[p - start];
                VAddr q = p + 1;
                while (q < stop && (guest[q - start] == snap[q - start]) == same) {
                    ++q;
                }
                (same ? keep : changed).emplace_back(p, q);
                p = q;
            }
        }
        // Bytes the game changed: it reused the memory, its data wins and the GPU's is gone.
        for (const auto& [start, stop] : changed) {
            g_gpu_unmark_gen.fetch_add(1, std::memory_order_release), gpu_modified_ranges.Subtract(start, stop - start);
            DropSnapshots(start, stop - start);
            fs_stats.changed_bytes.fetch_add(stop - start, std::memory_order_relaxed);
        }
    }
    if (!keep.empty()) {
        fs_stats.uploads_kept.fetch_add(1, std::memory_order_relaxed);
    }
    // Upload [addr, end) except the GPU-owned bytes (keep is in address order).
    VAddr cursor = addr;
    for (const auto& [start, stop] : keep) {
        if (start > cursor) {
            add(cursor, start - cursor);
        }
        cursor = std::max(cursor, stop);
        fs_stats.kept_bytes.fetch_add(stop - start, std::memory_order_relaxed);
    }
    if (cursor < end) {
        add(cursor, end - cursor);
    }
}

void BufferCache::PrintFalseSharingStats() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_FRAME_STATS");
        return env && env[0] == '1';
    }();
    if (!enabled) {
        return;
    }
    static std::atomic<s64> last{std::chrono::steady_clock::now().time_since_epoch().count()};
    const s64 now = std::chrono::steady_clock::now().time_since_epoch().count();
    s64 prev = last.load(std::memory_order_relaxed);
    if (now - prev < std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                         std::chrono::seconds(5)).count() ||
        !last.compare_exchange_strong(prev, now)) {
        return;
    }
    std::printf("False sharing (5 s): %llu pages handed to the CPU without a GPU wait; old path: %llu "
                "stores into GPU-written bytes, %llu pages with GPU ranges not live, %llu others; "
                "uploads kept %llu GPU bytes (%llu uploads), %llu bytes changed by the game, %llu "
                "of them from expired snapshots\n",
                (unsigned long long)fs_stats.unlocked.exchange(0),
                (unsigned long long)fs_stats.inside_gpu_range.exchange(0),
                (unsigned long long)fs_stats.not_live.exchange(0),
                (unsigned long long)fs_stats.not_eligible.exchange(0),
                (unsigned long long)fs_stats.kept_bytes.exchange(0),
                (unsigned long long)fs_stats.uploads_kept.exchange(0),
                (unsigned long long)fs_stats.changed_bytes.exchange(0),
                (unsigned long long)fs_stats.expired_bytes.exchange(0));
    std::printf("False sharing (5 s): not-live GPU ranges: %llu never stamped (large or old), oldest "
                "write %llu at 2 frames, %llu at 3, %llu at 4-7, %llu at 8-63, %llu at 64+\n",
                (unsigned long long)not_live_reasons[0].exchange(0),
                (unsigned long long)not_live_reasons[1].exchange(0),
                (unsigned long long)not_live_reasons[2].exchange(0),
                (unsigned long long)not_live_reasons[3].exchange(0),
                (unsigned long long)not_live_reasons[4].exchange(0),
                (unsigned long long)not_live_reasons[5].exchange(0));
}

bool BufferCache::SynchronizeMemory(const Buffer* arena, VAddr device_addr, u32 size,
                                    bool is_written, bool is_texel_buffer) {
    boost::container::small_vector<vk::BufferCopy, 4> copies;
    size_t total_size_bytes{};
    const Buffer* src_buffer{};
    const auto add_upload = [&](u64 addr, u64 size) {
        copies.emplace_back(total_size_bytes, addr, size);
        total_size_bytes += size;
    };
    const u32 pw = ObtainProf::cur_w, pb = ObtainProf::cur_b;
    const u64 p0 = pb < 4 ? __rdtsc() : 0;
    u64 p1 = 0, p2 = 0, filt_cyc = 0, n_ranges = 0, n_snap = 0;
    const u64 lw0 = tl_region_lock_wait_cyc, lwn0 = tl_region_lock_waits;
    u64 lw1 = lw0, lwn1 = lwn0;
    struct FilterTimer {
        u64 t0;
        u64& acc;
        ~FilterTimer() {
            if (t0) acc += __rdtsc() - t0;
        }
    };
    memory_tracker->ForEachUploadRange(
        device_addr, size, is_written,
        [&](u64 addr, u64 size) {
            FilterTimer filter_timer{p0 ? __rdtsc() : 0, filt_cyc};
            if (p0) {
                ++n_ranges;
                n_snap += gpu_snapshots_any.load(std::memory_order_relaxed) ? 1 : 0;
            }
            // orbisport: the GPU holds the newer copy of bytes waiting for their fence-time
            // write-back; the guest's stale copy of them is not uploaded over it.
            const auto add_unless_writeback = [&](u64 a, u64 s) {
                if (!writeback_any.load(std::memory_order_acquire)) {
                    add_upload(a, s);
                    return;
                }
                std::scoped_lock lock{writeback_mutex};
                writeback_ranges.ForEachNotInRange(a, s, add_upload);
            };
            // orbisport: nor are the GPU's bytes on pages handed to the CPU (false sharing),
            // unless the game has changed them since.
            if (!gpu_snapshots_any.load(std::memory_order_acquire)) {
                add_unless_writeback(addr, size);
                return;
            }
            FilterUploadBySnapshots(addr, size, add_unless_writeback);
        },
        [&] {
            if (p0) {
                p1 = __rdtsc();
                lw1 = tl_region_lock_wait_cyc;
                lwn1 = tl_region_lock_waits;
            }
            src_buffer = UploadCopies(arena, copies, total_size_bytes);
            if (p0) p2 = __rdtsc();
        });

    if (src_buffer) {
        const bool was_rendering = p0 && scheduler.IsRendering();
        runtime.CopyBuffer(src_buffer, arena, copies, true); // guest bytes: no GPU write tick
        if (p0 && p1) {
            ObtainProf::up_scan[pw][pb] += p1 - p0;
            ObtainProf::up_prep[pw][pb] += p2 - p1;
            ObtainProf::up_cmd[pw][pb] += __rdtsc() - p2;
            ObtainProf::up_copies[pw][pb] += copies.size();
            ObtainProf::up_bytes[pw][pb] += total_size_bytes;
            ObtainProf::up_pass_ended[pw][pb] += was_rendering ? 1 : 0;
            ObtainProf::up_filt[pw][pb] += filt_cyc;
            ObtainProf::up_ranges[pw][pb] += n_ranges;
            ObtainProf::up_snap[pw][pb] += n_snap;
            ObtainProf::up_lockwait[pw][pb] += lw1 - lw0;
            ObtainProf::up_lockwaits[pw][pb] += lwn1 - lwn0;
        }
    }
    if (is_texel_buffer && !is_written) {
        const u64 t0 = ObtainProf::On() ? __rdtsc() : 0;
        const bool result = SynchronizeMemoryFromImage(arena, device_addr, size);
        if (t0) {
            ObtainProf::img_cyc_last += std::max<u64>(__rdtsc() - t0, 1);
        }
        return result;
    }
    return false;
}

const Buffer* BufferCache::UploadCopies(const Buffer* arena, std::span<vk::BufferCopy> copies,
                                        size_t total_size_bytes) {
    if (copies.empty()) {
        return nullptr;
    }
    ++ObtainProf::my_uploads;
    // Resolve before launching host copies: a copy-thread fault could deadlock submission.
    for (const auto& copy : copies) {
        texture_cache.ResolveReadbacks(copy.dstOffset, copy.size, true, ReadbackSource::BufferUpload);
        memwatch_copy_to_gpu(copy.dstOffset, copy.size, MEMWATCH_UP_BUFFER);   // guest address here
        if (upload_observer) {
            upload_observer(copy.dstOffset, copy.size);
        }
    }
    OrbisStats::buffer_upload_bytes.fetch_add(total_size_bytes, std::memory_order_relaxed);
    const auto staging = staging_pool.Request(total_size_bytes, MemoryType::HostUncached);
    // spartanport: the guest memory is copied into staging on the copy threads, started now in
    // groups of about 1 MiB; submission and guest-visible fences wait for them
    // (Scheduler::WaitHostCopies).
    if (!OrbisToggle::Disabled(OrbisToggle::DeferredUploads) && total_size_bytes < 1_MB) {
        // Small uploads join the calling thread's batch.
        for (auto& copy : copies) {
            SmallGuestCopy({
                .run = &RunGuestCopy,
                .context = this,
                .source = copy.dstOffset,
                .destination = reinterpret_cast<u64>(staging.mapped + copy.srcOffset),
                .size = copy.size,
                .extra = reinterpret_cast<u64>(staging.buffer),
            });
            copy.srcOffset += staging.offset;
            copy.dstOffset -= arena->cpu_addr;
        }
        return staging.buffer;
    }
    if (!OrbisToggle::Disabled(OrbisToggle::DeferredUploads)) {
        struct HostCopy {
            VAddr source;
            u8* destination;
            u64 size;
        };
        using Group = boost::container::small_vector<HostCopy, 8>;
        auto group = std::make_shared<Group>();
        u64 group_bytes = 0;
        const auto launch = [&] {
            OrbisCopy::Async([group, memory = memory, staging] {
                for (const auto& copy : *group) {
                    memory->CopySparseMemory(copy.source, copy.destination, copy.size);
                }
                staging.Flush();
            });
        };
        for (auto& copy : copies) {
            group->push_back({copy.dstOffset, staging.mapped + copy.srcOffset, copy.size});
            group_bytes += copy.size;
            copy.srcOffset += staging.offset;
            copy.dstOffset -= arena->cpu_addr;
            if (group_bytes >= 1_MB) {
                launch();
                group = std::make_shared<Group>();
                group_bytes = 0;
            }
        }
        if (!group->empty()) {
            launch();
        }
        return staging.buffer;
    }
    const auto copy = [&](std::size_t i) {
        memory->CopySparseMemory(copies[i].dstOffset, staging.mapped + copies[i].srcOffset,
                                 copies[i].size);
    };
    if (total_size_bytes >= 2_MB && copies.size() > 1) {
        OrbisCopy::ParallelFor(copies.size(), copy);
    } else {
        for (std::size_t i = 0; i < copies.size(); ++i) {
            copy(i);
        }
    }
    for (auto& copy : copies) {
        copy.srcOffset += staging.offset;
        copy.dstOffset -= arena->cpu_addr;
    }
    staging.Flush();
    return staging.buffer;
}

bool BufferCache::SynchronizeMemoryFromImage(const Buffer* arena, VAddr device_addr, u32 size) {
    if (auto type = texture_cache.IsMeta(device_addr)) {
        if (*type == TextureCache::MetaType::HTile) {
            static constexpr u32 ZmaskUncompressed = 0xf;
            runtime.FillBuffer(arena, arena->Offset(device_addr), size, ZmaskUncompressed);
            return true;
        } else if (*type == TextureCache::MetaType::CMask) {
            // spartanport: we never keep real CMask data. A shader reading it (Days Gone's UI
            // composite turns it into a per-8x8-tile "UI drawn here" mask) must see every tile
            // as written (all nibbles 0xF), never stale bytes from an image that aliases the
            // range. Return before the image lookup so no writeback lands on top of the fill.
            //
            // Rainbow faces (2026-11-05): except while the surface is still fast-cleared and
            // nothing has drawn to it since (texture cache meta state). Then every tile reads as
            // cleared (all nibbles 0), as on hardware. Days Gone fast-clears its UI layer every
            // frame and places it over the scene depth; with no UI drawn the emulator never begins
            // a pass on it, so its clear is never applied, and "all tiles written" made the
            // composite blend the depth/skin bytes under that memory as UI (rainbow skin).
            // ORBIS_CMASK_CLEARED_READ=0 restores the old always-written behaviour.
            static constexpr u32 CmaskAllTilesWritten = 0xFFFFFFFFu;
            static constexpr u32 CmaskAllTilesCleared = 0u;
            static const bool honor_cleared = [] {
                const char* v = std::getenv("ORBIS_CMASK_CLEARED_READ");
                return !v || v[0] != '0';
            }();
            const bool cleared = honor_cleared && texture_cache.IsMetaCleared(device_addr, 0);
            runtime.FillBuffer(arena, arena->Offset(device_addr), size,
                               cleared ? CmaskAllTilesCleared : CmaskAllTilesWritten);
            static std::set<std::pair<VAddr, bool>> s_logged;
            if (s_logged.size() < 64 && s_logged.emplace(device_addr, cleared).second) {
                LOG_WARNING(Render_Vulkan, "CMASK read @{:#x} ({:#x} bytes): {}", device_addr, size,
                            cleared ? "fast-cleared, tiles read as cleared"
                                    : "drawn, tiles read as written");
            }
            return true;
        } else {
            LOG_WARNING(Render_Vulkan, "Unhandled metadata type {}", magic_enum::enum_name(*type));
        }
    }
    // spartanport: most texel buffers alias no image; remember misses until images change.
    const u64 generation = texture_cache.RegistryGeneration();
    auto& miss = image_miss_cache[((device_addr >> 6) ^ size * 0x9E3779B1u) % image_miss_cache.size()];
    if (miss.address == device_addr && miss.size == size && miss.generation == generation &&
        !OrbisToggle::Disabled(OrbisToggle::TextureBindingMemo)) {
        return false;
    }
    const ImageId image_id = texture_cache.FindImageFromRange(device_addr, size);
    if (!image_id) {
        miss = {device_addr, size, generation};
        return false;
    }
    // spartanport: the lookups above only read what the texture binding helper leaves alone; the
    // copy below changes image state, so the helper finishes first.
    runtime.BeforeImageAccess();
    Image& image = texture_cache.GetImage(image_id);
    ASSERT_MSG(device_addr == image.info.guest_address,
               "Texel buffer aliases image subresources {:x} : {:x}", device_addr,
               image.info.guest_address);
    const u64 arena_offset = arena->Offset(device_addr);
    boost::container::small_vector<vk::BufferImageCopy, 8> buffer_copies;
    for (u32 mip = 0; mip < image.info.resources.levels; mip++) {
        const auto& mip_info = image.info.mips_layout[mip];
        const u32 width = std::max(image.info.size.width >> mip, 1u);
        const u32 height = std::max(image.info.size.height >> mip, 1u);
        const u32 depth = std::max(image.info.size.depth >> mip, 1u);
        if (arena_offset + mip_info.offset + mip_info.size > arena->size_bytes) {
            break;
        }
        buffer_copies.push_back(vk::BufferImageCopy{
            .bufferOffset = mip_info.offset,
            .bufferRowLength = mip_info.pitch,
            .bufferImageHeight = mip_info.height,
            .imageSubresource{
                .aspectMask = image.aspect_mask & ~vk::ImageAspectFlagBits::eStencil,
                .mipLevel = mip,
                .baseArrayLayer = 0,
                .layerCount = image.info.resources.layers,
            },
            .imageOffset = {0, 0, 0},
            .imageExtent = {width, height, depth},
        });
    }
    if (buffer_copies.empty()) {
        return false;
    }
    auto& tile_manager = texture_cache.GetTileManager();
    tile_manager.TileImage(image, buffer_copies, arena, arena_offset);
    return true;
}

void BufferCache::SubmitPendingArenaBinds(Vulkan::SubmitInfo& info) {
    if (pending_binds.empty()) {
        return;
    }

    std::vector<vk::SparseBufferMemoryBindInfo> buffer_binds;
    buffer_binds.reserve(pending_binds.size());

    for (const auto& binds : pending_binds) {
        buffer_binds.emplace_back(vk::SparseBufferMemoryBindInfo{
            .buffer = binds.arena->Handle(),
            .bindCount = static_cast<u32>(binds.binds.size()),
            .pBinds = binds.binds.data(),
        });
    }

    const u64 signal_tick = memory_semaphore.NextTick();
    const auto signal_sema = memory_semaphore.Handle();

    const vk::TimelineSemaphoreSubmitInfo timeline_si = {
        .signalSemaphoreValueCount = 1u,
        .pSignalSemaphoreValues = &signal_tick,
    };

    const vk::BindSparseInfo sparse_info = {
        .pNext = &timeline_si,
        .bufferBindCount = static_cast<u32>(buffer_binds.size()),
        .pBufferBinds = buffer_binds.data(),
        .signalSemaphoreCount = 1u,
        .pSignalSemaphores = &signal_sema,
    };

    info.AddWait(signal_sema, signal_tick);
    auto submit_result = instance.GetSparseQueue().bindSparse(sparse_info);
    if (submit_result == vk::Result::eErrorDeviceLost) {
        Vulkan::ReportFatalDeviceLost(instance); // checkpoints, recent uploads / draws
    }
    ASSERT_MSG(submit_result != vk::Result::eErrorDeviceLost, "Device lost during submit");

    pending_binds.clear();
}

} // namespace VideoCore
