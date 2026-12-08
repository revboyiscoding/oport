// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "orbis_copy.h"

#include <array>
#include <deque>
#include <map>
#include <memory>
#include <vector>
#include <mutex>
#include <memory>
#include <atomic>
#include <functional>
#include <optional>
#include <unordered_map>
#include <string>
#include <boost/container/small_vector.hpp>

#include "common/interval_set.h"
#include "common/types.h"
#include "video_core/buffer_cache/buffer.h"
#include "video_core/buffer_cache/fault_manager.h"
#include "video_core/buffer_cache/range_set.h"
#include "video_core/renderer_vulkan/vk_semaphore.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"

#ifdef _WIN32
struct _CONTEXT;
typedef struct _CONTEXT CONTEXT;
#else
struct CONTEXT;
#endif

namespace AmdGpu {
struct Liverpool;
}

namespace Core {
class MemoryManager;
}

namespace Vulkan {
class GraphicsPipeline;
struct SubmitInfo;
class Runtime;
class StagingBufferPool;
} // namespace Vulkan

namespace VideoCore {

/// orbisport (ORBIS_DRAWREC_PROFILE=1): ObtainBuffer's time on the calling thread by segment (0 front
/// checks, 1 stream copy, 2 make resident, 3 beside repair, 4 synchronize: upload CPU changes / mark
/// GPU writes, 5 after) and how many calls took the stream and arena paths. Read and reset by the
/// recording thread's profile print.
namespace ObtainProf {
enum : u32 { Front, HostImport, CacheHit, Stream, Resident, Repair, Sync, After, NumSegments };
extern thread_local u64 cyc[NumSegments];
extern thread_local u64 n_stream, n_arena;
/// The sync segment by binding kind: [0 read / 1 written][size <64K, <1M, <16M, >=16M]: cycles,
/// calls, and calls that uploaded something (CPU-modified bytes found).
extern thread_local u64 sync_cyc[2][4], sync_n[2][4], sync_up[2][4];
/// The same split further: cycles of the calls that uploaded (this thread's UploadCopies), texel
/// buffer reads' image-backed part (SynchronizeMemoryFromImage: calls, cycles), bytes bound.
extern thread_local u64 sync_up_cyc[2][4], sync_img_cyc[2][4], sync_img_n[2][4], sync_bytes[2][4];
/// Uploading calls by step: scan, UploadCopies, CopyBuffer cycles; copies, bytes, passes ended.
extern thread_local u64 up_scan[2][4], up_prep[2][4], up_cmd[2][4], up_copies[2][4],
    up_bytes[2][4], up_pass_ended[2][4];
/// Inside the scan: cycles in the per-range filters (snapshots, write-back ranges), ranges seen,
/// ranges that went through the snapshot filter.
extern thread_local u64 up_filt[2][4], up_ranges[2][4], up_snap[2][4];
/// Inside the scan: cycles waited for region locks, and the number of acquisitions that waited.
extern thread_local u64 up_lockwait[2][4], up_lockwaits[2][4];
} // namespace ObtainProf

enum class EpochSource : u8 {
    Readback,
    Download,
    Writeback,
    InlineFence,
    Invalidate,
    GpuWriteRegister,
    CopyBuffer,
    FillBuffer,
    HleCopy,
    WriteData,
    CopyData,
    FenceEop,
    FenceEos,
    ReleaseMem,
    CpuBeside,
    Count
};

class TextureCache;
class MemoryTracker;
class PageManager;

/// orbisport: ORBIS_GPU_WRITE_TRACE - the shader whose buffers this thread is obtaining.
void SetGpuWriteTraceShader(u64 pgm_hash);
/// The shader (or COPY / FILL / GDS tag) of the GPU write being recorded on this thread.
u64 GetGpuWriteTraceShader();
/// orbisport: the DISPATCH_DIRECT packet being processed (0 between dispatches). A packet in a
/// copied command buffer (NoteCmdBufferCopy) is translated back to the game's address.
void SetGpuWriteTracePacket(u64 packet_address);
/// orbisport: a submission's command buffer was copied from `guest` to `host` (GPU write trace).
void NoteCmdBufferCopy(u64 host, u64 size, u64 guest);

class BufferCache {
    static constexpr u64 ADDRESS_SPACE_BITS = 40;
    // spartanport: arena pages are 4 GiB unless the driver's buffer size limit is lower (AMD's
    // Windows driver: 2 GiB); an arena spans up to two pages, so they shrink to half the limit.
    static constexpr u64 MAX_ARENA_PAGE_BITS = 32;
    static constexpr u64 MIN_ARENA_PAGE_BITS = 30;
    static constexpr u64 MAX_ARENA_PAGES = u64{1} << (ADDRESS_SPACE_BITS - MIN_ARENA_PAGE_BITS);
    static constexpr u64 MIN_BLOCK_SIZE = 16_KB;

public:
    /// Read-only bindings up to this size are copied into a stream buffer (spartanport: public for
    /// the draw pipeline's constant ring).
    static constexpr u64 STREAM_THRESHOLD = 16_KB;

    explicit BufferCache(const Vulkan::Instance& instance, Vulkan::Scheduler& scheduler,
                         Vulkan::Runtime& runtime, AmdGpu::Liverpool* liverpool,
                         TextureCache& texture_cache, PageManager& tracker);
    ~BufferCache();

    /// Returns a pointer to GDS device local buffer.
    [[nodiscard]] const Buffer* GetGdsBuffer() const noexcept {
        return &gds_buffer;
    }

    /// Retrieves the device local DBA page table buffer.
    [[nodiscard]] Buffer* GetBdaPageTableBuffer() noexcept {
        return bda_pagetable_buffer.get();
    }

    /// Retrieves the fault buffer.
    [[nodiscard]] Buffer* GetFaultBuffer() noexcept {
        return fault_manager->GetFaultBuffer();
    }

    /// orbisport: every arena (the GPU's copy of guest memory). A shader with direct memory access
    /// can read any of them through the page table (Rasterizer::SyncDmaMemory, full mode).
    /// orbisport: while on, the calling thread's small guest copies (uploads under 1 MiB) go to
    /// the recording / copy threads instead of running inline (see SmallGuestCopy).
    static void DeferGuestCopies(bool on);

    template <typename Func>
    void ForEachArena(Func&& func) const {
        for (const auto& arena : arenas) {
            func(&arena);
        }
    }

    /// Retrieves the stream buffer.
    StreamBuffer& GetStreamBuffer() noexcept {
        return stream_buffer;
    }

    /// Returns minimum granularity of a sparse memory bind.
    u32 GetSparsePageShift() const noexcept {
        return block_shift;
    }

    static constexpr size_t PAGE_GEN_SLOTS = 1 << 16;
    static constexpr size_t PAGE_GEN_MASK = PAGE_GEN_SLOTS - 1;

    static inline size_t PageSlot(u64 p) noexcept {
        return static_cast<size_t>((p ^ (p >> 16)) & PAGE_GEN_MASK);
    }

    std::array<std::atomic<u64>, size_t(EpochSource::Count)> epoch_bumps{};
    std::atomic<u64> page_bumps{0};
    std::atomic<u64> global_bumps{0};

    void BumpGuestWriteEpoch(EpochSource source) noexcept {
        epoch_bumps[static_cast<size_t>(source)].fetch_add(1, std::memory_order_relaxed);
        global_bumps.fetch_add(1, std::memory_order_relaxed);
        guest_write_epoch.fetch_add(1, std::memory_order_release);
    }

    void NoteGuestWrite(VAddr addr, u64 size, EpochSource source) noexcept {
        epoch_bumps[static_cast<size_t>(source)].fetch_add(1, std::memory_order_relaxed);
        if (size == 0 || size > 1_MB) {
            global_bumps.fetch_add(1, std::memory_order_relaxed);
            guest_write_epoch.fetch_add(1, std::memory_order_release);
            return;
        }
        const u64 first_page = addr >> 12;
        const u64 last_page = (addr + size - 1) >> 12;
        for (u64 p = first_page; p <= last_page; ++p) {
            page_gen[PageSlot(p)].fetch_add(1, std::memory_order_release);
            page_bumps.fetch_add(1, std::memory_order_relaxed);
        }
    }

    [[nodiscard]] u64 PageGenSum(VAddr addr, u32 size) const noexcept {
        if (size == 0) {
            return 0;
        }
        const u64 first_page = addr >> 12;
        const u64 last_page = (addr + size - 1) >> 12;
        u64 sum = 0;
        for (u64 p = first_page; p <= last_page; ++p) {
            sum += page_gen[PageSlot(p)].load(std::memory_order_acquire);
        }
        return sum;
    }

    [[nodiscard]] u64 GuestWriteEpoch() const noexcept {
        return guest_write_epoch.load(std::memory_order_acquire);
    }
    /// orbisport (2026-11-09), ORBIS_FLUSH_AWAITED: pages the CPU read while their GPU writer was
    /// still in the open submission (buffer_cache.cpp).
    static bool FlushAwaitedEnabled();
    static void NoteAwaitedPage(VAddr addr);
    static bool IsAwaitedRange(VAddr addr, u64 size);
    /// orbisport: Onion (CPU-coherent) memory is rewritten without CPU-write tracking.
    [[nodiscard]] bool IsOnionRange(VAddr addr, u64 size) const {
        return OverlapsOnionRange(addr, size);
    }

    void CaptureSlowFaultPage(VAddr fault_addr, bool is_write);
    static void GetLastSlowFaultPageDetails(char* out, size_t size);
    static u64 GetLastWriterShader(VAddr addr);
    /// True (once) if the calling thread's last write fault was emulated (ORBIS_FAULT_STORE_EMU).
    static bool TakeFaultEmulated();

    /// Invalidates any buffer in the logical page range.
    void InvalidateMemory(VAddr device_addr, u64 size, bool assume_locks = false);

    /// spartanport: a guest write fault at `device_addr` was handled; unprotect its neighbourhood.
    void ExtendWriteFault(VAddr device_addr);

    /// orbisport (CPU write signals): pins / unpins [addr, addr + size) in the write tracking (see
    /// RegionManager::SetPinned), or marks its pinned pages CPU-modified again (RemarkPinned).
    void SetCpuPinned(VAddr addr, u64 size, bool pin);
    void RemarkCpuPinned(VAddr addr, u64 size);
    /// orbisport (CPU write signals): IsRegionCpuModified without creating region records.
    [[nodiscard]] bool IsRegionCpuModifiedNoCreate(VAddr addr, u64 size);

    /// Flushes any GPU modified buffer in the logical page range back to CPU memory.
    void ReadMemory(VAddr device_addr, u64 size, bool is_write = false, bool assume_locks = false);

    /// Finds a buffer for the specified region.
    [[nodiscard]] std::pair<const Buffer*, u64> ObtainBuffer(VAddr device_addr, u32 size,
                                                             bool is_written,
                                                             bool is_texel_buffer = false);

    /// orbisport: writes a fence value (4 or 8 bytes) into the GPU's copy of a GPU-modified
    /// region, in command order. The caller writes the same value to the guest's copy, so the
    /// two agree and the page needs no download for it.
    void InlineFenceValue(VAddr device_addr, u64 value, u32 num_bytes);

    /// Attempts to obtain a buffer without modifying the cache contents.
    [[nodiscard]] std::pair<const Buffer*, u64> ObtainBufferForImage(VAddr device_addr, u32 size);

    /// orbisport (Phase 3 ring discard, core/loader/patches.c): the game just allocated
    /// [addr, addr + size) (whole 4 KiB pages) and will overwrite it: whatever the GPU wrote
    /// there before is dead. GPU-modified pages in the range go to the CPU without a download
    /// (no fault, no GPU wait on the game's first store). Pages with a readback in flight or a
    /// binding being obtained for writing are left alone (the normal fault path handles them).
    /// Any thread. Returns the number of pages discarded.
    u64 DiscardGpuPages(VAddr addr, u64 size);

    /// orbisport (2026-11-06, TLOU ring recycle): [addr, addr+size) was handed back to a ring
    /// allocator; its GPU data is dead from now on. Records the current tick per 1 MiB block (no
    /// page work). A later write fault on a page whose newest GPU write is older than that tick
    /// discards the page instead of reading it back (TryDiscardRecycledPage). Any thread.
    void MarkRecycled(VAddr addr, u64 size);
    /// orbisport (2026-11-07): forget a recycle mark (blocks freed by a ring we do not discard;
    /// a block can move between rings, and an old mark must not license a discard).
    void UnmarkRecycled(VAddr addr, u64 size);
    /// orbisport (2026-11-07, ORBIS_RECYCLE_DROP_READBACK): [addr, addr+size) was recycled by the
    /// game (every recycle, any discard mode). Records the tick per 1 MiB block. Any thread.
    void NoteGuestRecycle(VAddr addr, u64 size);
    /// Whether [start, end)'s newest GPU write was recorded before its block's last recycle: dead
    /// for the guest, left out of readbacks into guest memory.
    static bool IsDeadRecycledRange(VAddr start, VAddr end);
    static bool RecycleDropEnabled();

    /// orbisport (ORBIS_ONION_HOST): called when the guest maps memory. Direct memory of PS4 type
    /// WB_ONION (CPU-coherent, type 0), 64 MiB or more, is imported as host memory
    /// (VK_EXT_external_memory_host): the GPU then reads and writes the game's own bytes in place,
    /// as on the PS4's Onion bus, with no second copy, no page protection, no uploads, downloads or
    /// faults for that range.
    void OnMapMemory(VAddr addr, u64 size);

    /// orbisport: ORBIS_FENCE_WRITEBACK. Small GPU-written bindings are not page-tracked; their
    /// bytes reach guest memory at the next guest-visible fence (EOP, EOS, compute ReleaseMem).
    /// Called by the cache-owning thread at such a fence, before the fence is signalled: applies
    /// the earlier copies the GPU has finished, then records the GPU->staging copy of the pending
    /// ranges. Mode 1 applies it at a later fence once the GPU is done; mode 2 waits for the GPU
    /// and applies it now.
    void FenceWriteback();

    /// Return true when a region is modified from the CPU
    [[nodiscard]] bool IsRegionCpuModified(VAddr addr, size_t size);

    /// Return true when a region is modified from the GPU
    [[nodiscard]] bool IsRegionGpuModified(VAddr addr, size_t size);

    /// orbisport: ORBIS_STORE_BESIDE_GPU. A CPU store beside GPU data skips the readback.
    bool StoreBesideGpu(VAddr addr, const void* data, u32 size);
    static int StoreBesideGpuMode();
    void PrintBesideStoreStats();

    /// orbisport: ORBIS_FAULT_STORE_EMU. Emulate simple CPU stores beside GPU data.
    bool TryEmulateBesideStore(CONTEXT* ctx, VAddr fault_addr);
    /// Unified memory step 4: a guest read fault served from guest memory as it is, when the oldest
    /// unsynced GPU write to the page has not completed (stale until sync). `context`: the
    /// EXCEPTION_POINTERS. True when the load was performed (RIP advanced).
    bool TryEmulateStaleLoad(void* context, VAddr fault_addr);
    static int FaultStoreEmuMode();
    void PrintFaultEmuStats();

    /// Processes the fault buffer.
    void ProcessFaultBuffer();

    /// Synchronizes all buffers needed for DMA.
    void SynchronizeDmaBuffers();

    /// Commits pending sparse buffer memory binds. Must be called before every scheduler submit.
    void SubmitPendingArenaBinds(Vulkan::SubmitInfo& info);

    /// orbisport GMM (growing memory management; ORBIS_GMM=1, per-game config): arena memory is
    /// allocated in chunks with a last-use tick; under memory pressure the coldest chunks are
    /// written back if the GPU wrote them, unbound and freed, and when nothing is cold enough new
    /// chunks go to system memory instead of failing. GPU thread, once a frame, before the texture
    /// cache's garbage collection.
    void GmmTick();
    static bool GmmEnabled();
    /// FaultManager: the residency requests between true and false come from shader faults.
    void GmmSetFaultIn(bool on) {
        gmm_fault_in = on;
    }
    /// FaultManager (access bits): stamps [start, end) as used when it is fully resident (a
    /// shader reached it through a pointer); false when part of it is not resident (a real fault).
    bool GmmTouchResident(VAddr start, VAddr end);
    /// orbisport (2026-12-04, GPU fixup engine): true when [start, end) of the arenas is backed by
    /// memory, so a shader may read or write it through a raw device address (an unbacked sparse
    /// block faults there, while copies and descriptor reads return zero). With GMM on, the chunk
    /// is also pinned so it is not released before the fixup runs. Works with GMM off (unlike
    /// GmmTouchResident, whose stamps index the GMM tables). Owner thread only.
    bool FixupRangeResident(VAddr start, VAddr end);
    /// orbisport GMM diagnostics (2026-11-14): ORBIS_GMM_LOG=1 prints each release round (chunk
    /// ranges, written back, age, pinned) and each revival of a released chunk (how long after,
    /// how many of its blocks the binding rebound, by fault or not). ORBIS_GMM_WATCH_CS=<hash>:
    /// what that shader touches is noted per chunk (kind 'R' / 'W' = V# read / written, '1'..'3'
    /// = direct-memory sync pointer window of that level) and matched against releases.
    static bool GmmLogOn();
    static u32 GmmWatchHash();
    void GmmWatchNote(VAddr start, u64 bytes, char kind);

    /// orbisport: prefetched readbacks (ORBIS_READBACK_PREFETCH, default on; needs read faults,
    /// i.e. ORBIS_READBACKS=2). Windows a guest thread's read faulted in are "hot"; when they
    /// are GPU-modified again their copy is recorded at the end of the game's frame without a
    /// waiting thread, and applied as soon as it is done, so a game reading the previous frame's
    /// GPU results (inFamous: auto-exposure, occlusion counts) finds them in memory.
    /// Stage A with the draw pipe drained (Rasterizer::OnSubmit).
    /// `frame_end`: also the hot windows (fixed addresses); otherwise only this submission's
    /// small writes by hot producers / sizes (posted in order per submission, PendingPrefetches).
    static u32 ReadbackPrefetchMode();
    void IssueReadbackPrefetches(bool frame_end = true);
    /// Stage A, cheap: small writes by hot producers / sizes are waiting to be prefetched.
    [[nodiscard]] bool PendingPrefetches() const {
        return prefetch_pending.load(std::memory_order_acquire) != 0;
    }
    /// Stage A, cheap: a prefetch copy has finished and its apply is not posted yet.
    bool TakePrefetchApply();
    /// The caches' owner (posted in order by the rasterizer): applies finished prefetches.
    void ApplyFinishedPrefetches();
    /// orbisport (label-gated readbacks): records a readback for [start, start + size) and enqueues to prefetches
    struct InFlightReadback;
    std::shared_ptr<InFlightReadback> RecordReadbackForRange(VAddr start, u64 size);
    /// Unified memory (label treatment): when a copy-back of [start, start + size) is already in
    /// flight (Result Lane prefetch or a fault's readback), `fn` (the held-back label write) runs
    /// once that copy has landed in guest memory. false when no such copy is pending.
    bool ChainAfterPendingReadback(VAddr start, u64 size, std::function<void()> fn);

    /// Unified memory, shadow results (ORBIS_UMM_SHADOW, per-game readback callers): a readback
    /// destination the GPU writes only into its own buffer. The written binding is not marked
    /// GPU-modified, so the guest page is never locked and the CPU keeps reading the previous
    /// result; at the completion label the bytes are copied GPU -> staging, and once the GPU is
    /// done they are written to the guest destination, then the label.
    struct ShadowCopy {
        VAddr dst{};
        u64 size{};
        Vulkan::StagingBufferRef staging{};
    };
    void AddShadowRange(VAddr addr, u64 size);
    /// True when [addr, addr + size) lies inside a shadow range (counts partial overlaps).
    bool IsShadowBinding(VAddr addr, u64 size);
    /// Records the copy of [dst, dst + size) from the GPU's buffer into staging, in stream order.
    std::optional<ShadowCopy> RecordShadowCopy(VAddr dst, u64 size);
    /// After the GPU has run the copy: the bytes into guest memory.
    void ApplyShadowCopy(ShadowCopy& copy);

private:
    std::mutex shadow_mutex;
    std::vector<std::pair<VAddr, VAddr>> shadow_ranges; // [start, end)
    std::atomic<bool> shadow_any{false};
    struct ShadowStats {
        std::atomic<u64> bindings{0}, partial{0}, copies{0}, no_buffer{0}, applied{0};
        std::atomic<s64> last_print{0};
    } shadow_stats;
    void MaybePrintShadowStats();

public:
    /// 2026-12-05: called with each guest range UploadCopies copies to the GPU (CPU-written bytes),
    /// before the copy is recorded. The GPU fixup engine counts these as writes in the open
    /// submission, so a prologue fixup never reads bytes an upload later in the stream replaces.
    void SetUploadObserver(std::function<void(VAddr, u64)> observer) {
        upload_observer = std::move(observer);
    }

    std::shared_ptr<InFlightReadback> CreateImageReadback(VAddr start, u64 size, Vulkan::StagingBufferRef staging, u64 tick);
    void EnqueuePrefetch(std::shared_ptr<InFlightReadback> readback);
    bool HasPrefetches() const;
    u32 SettleGatedReadbacks();
    bool HasGatedReadbacks() const;

private:
    struct ArenaBinds {
        const Buffer* arena;
        boost::container::small_vector<vk::SparseMemoryBind, 32> binds;
    };

    ArenaBinds* BindsForArena(const Buffer* arena) {
        auto it = std::ranges::find(pending_binds, arena, &ArenaBinds::arena);
        if (it != pending_binds.end()) {
            return std::addressof(*it);
        }
        return &pending_binds.emplace_back(arena);
    }

    const Buffer* GetArena(u64 first_block, u64 last_block);

    void EnsureResident(const Buffer* arena, u64 first_block, u64 last_block);

    /// orbisport: lazy residency for large read-only bindings (inFamous: one descriptor over ~3 GB of
    /// which ~0.8 GB holds data, 2026-10-26). Blocks not yet resident whose guest bytes are all zero
    /// stay unbacked (the driver must guarantee zero reads: residencyNonResidentStrict) and are
    /// recorded in zero_ranges; others are backed as usual. `newly_zero` gets the blocks recorded
    /// by this call, re-checked after the upload (RecheckZeroBlocks).
    void EnsureResidentLazy(const Buffer* arena, u64 first_block, u64 last_block,
                            std::vector<VAddr>& newly_zero);
    /// After the binding's upload write-protected its pages: a block the game wrote between the
    /// zero check and the protection is taken out of zero_ranges and re-uploaded on next use.
    void RecheckZeroBlocks(const std::vector<VAddr>& blocks);
    /// A CPU write to [addr, addr + size): blocks in zero_ranges there get backed on next use, with
    /// all of their bytes uploaded (fresh device memory is not zeroed).
    void ReviveZeroBlocks(VAddr addr, u64 size);
    bool LazyResidencyEnabled() const;
    RangeSet zero_ranges;           ///< guest bytes left unbacked as all-zero (block aligned)
    std::mutex zero_mutex;
    std::atomic<u64> zero_bytes{0}; ///< size of zero_ranges, for the log
    /// orbisport (2026-10-30): bumped by every change of resident_ranges / zero_ranges. Bindings
    /// EnsureResidentLazy found fully covered (every block resident or known zero) are remembered
    /// with it and skip the gap walk until something changes (inFamous heavy scene: the walk, one
    /// zero_ranges lookup per gap, was ~15% of the draw recording thread). Owner thread only.
    std::atomic<u64> residency_gen{1};
    struct LazyCovered {
        u64 first_block, last_block, gen;
    };
    std::array<LazyCovered, 512> lazy_covered{};
    bool sparse_reads_zero{false};  ///< residencyNonResidentStrict: lazy residency is allowed

    void DownloadMemory(const Buffer* arena, VAddr device_addr, u64 size);

    // orbisport: deferred buffer readbacks (after iss_pc's DeferredReadback, buffer_cache.cpp).
    // A guest thread that reads GPU-written memory no longer makes the GPU command thread wait for
    // the whole GPU (scheduler.Finish): the GPU thread only records the copy and submits; the
    // guest thread waits for that submission's tick; the copy is then applied on the GPU thread.
    /// orbisport (readback queue): a command buffer and fence for one copy on the second queue.
    struct ReadbackSlot {
        vk::CommandBuffer cmdbuf{};
        vk::Fence fence{};
    };
public:
    struct InFlightReadback {
        const Buffer* arena{};
        VAddr start{}, end{};
        boost::container::small_vector<vk::BufferCopy, 4> copies;
        Vulkan::StagingBufferRef staging;
        u64 tick{};
        std::atomic<bool> applied{false};
        std::atomic<bool> applying{false};
        /// Readback queue: the copy waits for submission `wait_tick` (the newest writer of its
        /// pages) instead of being recorded behind all GPU work; done when `slot.fence` signals.
        bool on_readback_queue{false};
        u64 wait_tick{};
        ReadbackSlot slot{};
        BufferCache* owner{};
        bool prefetch{false}; ///< recorded by IssueReadbackPrefetches, no thread waiting on it
        bool fast{false};     ///< a TryFastReadback in progress: only its own thread applies it
        std::function<void()> on_applied{}; ///< label-gated readback: invoked when applied
        /// Unified memory: a label held back until this copy has landed (ChainAfterPendingReadback);
        /// whoever marks the copy applied (or dropped) runs it, exactly once.
        std::atomic<std::function<void()>*> chained{nullptr};
        uint64_t label_addr{0};
        uint64_t label_seq{0};
        std::chrono::steady_clock::time_point t_eop{};
        std::chrono::steady_clock::time_point t_copy_recorded{};
        mutable std::chrono::steady_clock::time_point t_gpu_done{};
        bool is_texture{false};
        /// orbisport (ORBIS_GATED_DATA): the window is wide (4 MiB) and only `copies` were read
        /// back: the stale check and the GPU-modified unmarking look at the copies' pages only,
        /// not the whole window (newer GPU writes elsewhere in it stay tracked).
        bool exact_ranges{false};
        ~InFlightReadback();
    };
private:
    /// Any thread: until the copy of `readback` has finished on the GPU.
    void WaitReadbackCopy(const InFlightReadback& readback);
    /// GPU thread: records and submits the copy on the readback queue; false if not possible.
    bool SubmitOnReadbackQueue(InFlightReadback& readback, u64 wait_tick);
    static bool ReadbackQueueEnabled();
    vk::UniqueCommandPool readback_pool;
    std::vector<ReadbackSlot> free_readback_slots;
    std::mutex readback_slots_mutex;
    static bool DeferredBufferReadbackEnabled();
    /// GPU thread: records the window's GPU-modified ranges into held staging and submits; null
    /// when the window has nothing to copy.
    std::shared_ptr<InFlightReadback> RecordReadback(const Buffer* arena, VAddr start, VAddr end);
    /// GPU thread: writes a finished copy into guest memory and lifts its tracking, or downloads
    /// the window again synchronously if the GPU wrote there after the copy was recorded.
    void ApplyReadback(InFlightReadback& readback, bool prefetch = false);
    bool TryDirectApplyReadback(InFlightReadback& readback, bool prefetch, VAddr device_addr, u64 size,
                                bool is_write);
    /// GPU thread: applies in-flight readbacks overlapping [start, end) (waits for their ticks).
    void SettleReadbacks(VAddr start, VAddr end);
    std::shared_ptr<InFlightReadback> OverlappingReadback(VAddr start, VAddr end);
    bool InFlightReadbackCovers(VAddr addr, u64 size);
    std::vector<std::shared_ptr<InFlightReadback>> in_flight_readbacks;
    std::mutex in_flight_mutex;
    // orbisport: fast readback for a guest read fault (ORBIS_FAST_READBACK): the faulting thread
    // copies on the readback queue itself, without waiting behind the draws queued for the
    // caches' owner. Serialized by fast_readback_mutex; its own pool, command buffer and staging.
    static bool FastReadbackEnabled();
    bool TryFastReadback(VAddr device_addr, u64 size, bool is_write);
    std::mutex fast_readback_mutex;
    vk::UniqueCommandPool fast_readback_pool;
    struct FastSlot {
        vk::CommandBuffer cmdbuf{};
        vk::Fence fence{};
        std::unique_ptr<Buffer> staging;
    };
    std::vector<FastSlot> fast_slots;
    std::vector<size_t> free_fast_slots;
    std::mutex fast_slots_mutex;
    std::condition_variable fast_slots_cv;
    bool fast_slots_initialized{false};
    static u32 FastReadbackSlotsCount();
    size_t AcquireFastSlot(u64 staging_bytes);
    void ReleaseFastSlot(size_t slot_idx);
    std::mutex readback_queue_mutex; ///< vkQueueSubmit on the readback queue (two submitters)
    std::atomic<u64> fast_rb_done{0}, fast_rb_fallback{0};
    // orbisport: prefetched readbacks (IssueReadbackPrefetches)
    static bool ReadbackPrefetchEnabled();
    void NoteHotReadWindow(VAddr start, VAddr end);
    void NoteHotRegion(VAddr addr);
    struct HotRegion {
        VAddr base{};
        u32 age{};
    };
    std::mutex hot_regions_mutex;
    std::vector<HotRegion> hot_regions;
    std::mutex prefetch_ranges_mutex;
    bool PrefetchCopyDone(const InFlightReadback& readback) const;
    struct HotWindow {
        VAddr start, end;
    };
    mutable std::mutex prefetch_mutex;
    std::vector<HotWindow> hot_windows;
    // Producers (shader hash or the "COPY"/"GDS "/"FILL" tags) of small GPU writes the game read:
    // their later small writes are prefetched wherever they land (frame arenas move them).
    static constexpr u32 SmallWriteBytes = 4096;
    struct SmallWrite {
        VAddr addr;
        u32 size;
        u64 producer;
    };
    std::array<SmallWrite, 4096> small_writes{};
    u32 small_writes_next = 0;
    // Owned by the thread that owns the caches (stage A after a drain, or stage B), never both
    // at once: no lock. (Only `prefetches` is polled by stage A while stage B runs.)
    std::vector<u64> hot_producers;
    std::vector<u32> hot_sizes; ///< sizes of small GPU writes the game read (packets of a kind)
    std::vector<HotWindow> prefetch_ranges; ///< this frame's small writes by hot producers / sizes
    void NoteHotProducer(VAddr addr);
    void NoteSmallGpuWrite(VAddr addr, u64 size);
    std::vector<std::shared_ptr<InFlightReadback>> prefetches;
    std::atomic<bool> prefetch_apply_posted{false};
    std::atomic<u32> prefetch_pending{0}; ///< prefetch_ranges entries since the last issue
    std::atomic<u64> pf_issued{0}, pf_applied{0}, pf_stale{0}, pf_joined{0};

    // orbisport: guest memory the GPU uses in place (ORBIS_ONION_HOST). Entries are only added
    // (under host_import_mutex) and published through host_import_count, so lookups need no lock.
    struct HostImport {
        VAddr begin{};
        VAddr end{};
        vk::DeviceMemory memory{};
        std::unique_ptr<Buffer> buffer;
    };
    static bool OnionHostEnabled();
    /// The import holding all of [addr, addr+size), or null.
    const HostImport* FindHostImport(VAddr addr, u64 size) const;
    /// Whether any import overlaps [addr, addr+size).
    bool OverlapsHostImport(VAddr addr, u64 size) const;
    std::array<HostImport, 4> host_imports;
    std::atomic<u32> host_import_count{0};
    std::mutex host_import_mutex;

    // orbisport: fence-time write-back of small GPU-written bindings (ORBIS_FENCE_WRITEBACK).
    // The game's per-frame pools hold tiny shader outputs next to the game's own data; tracking
    // them by 4 KiB page made every store the game did elsewhere on the page fault and wait for
    // the GPU (false sharing). These bytes are copied back at the next guest-visible fence
    // instead, as the PS4's shared memory makes them visible to a game that waits for the fence.
    struct WritebackBatch {
        struct Range {
            VAddr addr;
            u64 size;
            u64 staging_offset; ///< from staging.mapped
        };
        std::vector<Range> ranges;
        Vulkan::StagingBufferRef staging;
        u64 tick{};
        RangeSet stale; ///< bytes a tracked GPU write took over since the copy was recorded
        bool applied{false};
    };
    /// 0 off, 1 apply when the GPU is done, 2 wait for the GPU at the fence.
    static u32 FenceWritebackMode();
    static u64 FenceWritebackMaxBytes();
    /// The binding can skip page tracking: small, and no page in range is tracked as GPU-written.
    bool CanWriteBackAtFence(VAddr device_addr, u32 size);
    /// A tracked GPU write over [addr, addr+size): pending bytes there become tracked, in-flight
    /// copies of them are stale.
    void TakeOverWriteback(VAddr device_addr, u64 size);
    void ApplyWriteback(WritebackBatch& batch);
    /// pending ∪ in-flight; caller holds writeback_mutex.
    void RebuildWritebackRanges();
    void PrintWritebackStats();
    RangeSet writeback_pending;  ///< owner thread only: written, not yet copied
    RangeSet writeback_ranges;   ///< under writeback_mutex: pending or copied, not yet applied
    std::deque<std::shared_ptr<WritebackBatch>> writeback_batches; ///< owner thread only
    std::mutex writeback_mutex;
    std::atomic<bool> writeback_any{false};
    struct WritebackStats {
        u64 bindings{}, batches{}, bytes{}, applied{}, stale_bytes{}, taken_over{};
    } wb_stats;

    bool SynchronizeMemory(const Buffer* arena, VAddr device_addr, u32 size, bool is_written,
                           bool is_texel_buffer);

    /// spartanport: batched small copies on the copy threads (OrbisCopy::QueueCopy).
    static void RunGuestCopy(const OrbisCopy::Item& item);
    void SmallGuestCopy(const OrbisCopy::Item& item);

    // ORBIS_BIND_CACHE: read-only arena results reused within/across submissions.
    struct BindCacheEntry {
        VAddr addr = 0;
        u32 size = 0;
        bool texel = false;
        u64 tick = ~0ull;
        u64 res_gen = 0;
        const Buffer* arena = nullptr;
        u64 mark_gen = ~0ull; // g_cpu_mark_gen read before the range's last sync
        u64 unmark_gen = ~0ull; // g_gpu_unmark_gen, same moment (written bindings)
    };
    static bool BindCacheEnabled();
    static bool WrittenBindCacheEnabled();
    static BindCacheEntry& WrittenBindCacheSlot(VAddr addr, u32 size, bool texel);
    static void NoteWrittenBindCache(bool hit);
    static bool BindCacheSkipSync();
    static bool BindCachePerSubmission();
    static u64 BindCacheMinBytes(bool written);
    static BindCacheEntry& BindCacheSlot(VAddr addr, u32 size, bool texel);
    static void NoteBindCache(bool hit, bool skipped_sync);

    std::function<void(VAddr, u64)> upload_observer;

    const Buffer* UploadCopies(const Buffer* arena, std::span<vk::BufferCopy> copies,
                               size_t total_size_bytes);

    bool SynchronizeMemoryFromImage(const Buffer* arena, VAddr device_addr, u32 size);

    const Vulkan::Instance& instance;
    Vulkan::Scheduler& scheduler;
    // spartanport: texel buffer ranges known not to alias an image, per image registry generation.
    struct ImageMiss {
        VAddr address = 0;
        u32 size = 0;
        u64 generation = ~0ULL;
    };
    std::array<ImageMiss, 256> image_miss_cache{};
    Vulkan::Runtime& runtime;
    Vulkan::StagingBufferPool& staging_pool;
    AmdGpu::Liverpool* liverpool;
    Core::MemoryManager* memory;
    TextureCache& texture_cache;
    std::unique_ptr<MemoryTracker> memory_tracker;

    StreamBuffer stream_buffer;
    Buffer gds_buffer;

    /// orbisport (2026-10-30): what a lookup compares, one cache line per entry. The table was
    /// 144-byte entries (2.3 MiB): the 8-slot probe missed the cache on every slot (inFamous
    /// city: buffer_cache.cpp's probe line alone 4.6% of the GPU thread at ~16,700 lookups a
    /// frame). The verify-mode fields are in StreamDedupCold, touched only with
    /// ORBIS_STREAM_DEDUP=2.
    /// 32 bytes: the scheduler tick, stream-buffer lap and guest write epoch a copy is valid for
    /// are one generation number (dedup_gen, bumped whenever any of them changes), so the table
    /// (8,192 slots, 256 KiB) stays in cache next to the per-frame copies.
    struct alignas(32) StreamDedupEntry {
        VAddr addr{};
        u32 size_texel{}; ///< size << 1 | texel flag
        u32 gen{};        ///< dedup_gen when stored; 0: empty
        u64 page_sum{};
        u64 offset{};
    };
    struct StreamDedupCold {
        u64 hash{};
        u64 eop{};
        u64 eos{};
        u64 releasemem{};
        u64 waitregmem{};
        u64 guest_submits{};
        u64 flips{};
        u64 cpu_faults{};
        std::vector<u8> verify_bytes{};
    };
    static constexpr size_t STREAM_DEDUP_CAPACITY = 8192;
    u32 dedup_gen = 1;
    u64 dedup_tick = ~0ull, dedup_lap = ~0ull, dedup_epoch = ~0ull;
    static constexpr size_t STREAM_DEDUP_MASK = STREAM_DEDUP_CAPACITY - 1;
    static constexpr size_t STREAM_DEDUP_PROBE_LIMIT = 8;
    std::unique_ptr<StreamDedupEntry[]> stream_dedup_table;
    std::unique_ptr<StreamDedupCold[]> stream_dedup_cold; ///< same slots, verify mode only
    std::unique_ptr<std::atomic<u32>[]> page_gen;
    struct OnionRange {
        VAddr start{};
        VAddr end{};
    };
    std::vector<OnionRange> onion_ranges;
    mutable std::mutex onion_ranges_mutex;
    /// orbisport: lock-free copy of onion_ranges for OverlapsOnionRange (every stream copy:
    /// ~16,700 per frame in inFamous' city), published under a sequence counter.
    static constexpr u32 MaxOnionSnapshot = 64;
    std::array<OnionRange, MaxOnionSnapshot> onion_snapshot{};
    std::atomic<u32> onion_snapshot_count{0}; ///< > MaxOnionSnapshot: use the locked path
    std::atomic<u32> onion_seq{0};
    void RecordOnionRange(VAddr addr, u64 size);
    bool OverlapsOnionRange(VAddr addr, u64 size) const;
    std::atomic<u64> guest_write_epoch{0};
    RangeSet gpu_modified_ranges; ///< under gpu_ranges_mutex

    // orbisport: false-sharing write faults (ORBIS_FALSE_SHARING).
    // A guest store into a GPU-modified page, outside every GPU-written range there, no longer
    // downloads the page and waits for the GPU: the page is handed to the CPU and the GPU
    // ranges on it keep a snapshot of their (stale) guest bytes. When the page is uploaded,
    // bytes still equal to the snapshot are not uploaded (the GPU's copy stays valid); bytes the
    // game changed are uploaded (the game reused that memory: its data wins). Nothing is ever
    // written into guest memory, so no late copy can land over the game's new data.
    // Lock order: a region manager lock, then gpu_ranges_mutex (never the other way).
    struct GpuSnapshot {
        VAddr end;
        std::vector<u8> bytes;
        u64 frame{}; ///< GPU frame of the hand-over: older than a frame = the GPU stopped writing
    };
    /// orbisport (live GPU ranges, 2026-10-26): GPU frame of the last write of each 16-byte block
    /// of small GPU-written bindings (<= 4 KiB), per 4 KiB page. Under gpu_ranges_mutex. A page
    /// is handed to the CPU only if every GPU range on it was written this frame or the last one
    /// (the GPU rewrites it every frame: it is live, not memory the game has reused since).
    std::unordered_map<VAddr, std::array<u32, 256>> gpu_write_frames;
    void StampGpuWrite(VAddr addr, u64 size);
    bool IsLiveGpuRange(VAddr start, VAddr end, u64 frame) const;
    static bool FalseSharingUnlockEnabled();
    /// Any thread, from ReadMemory(is_write): true when the fault was handled this way.
    bool TryUnlockFalseSharing(VAddr fault_addr, u64 size);
    /// Any thread, from ReadMemory(is_write): the page was recycled (MarkRecycled) and the GPU has
    /// not written it since: discarded without a readback. True when handled.
    bool TryDiscardRecycledPage(VAddr fault_addr, u64 size);
    /// Caller holds gpu_ranges_mutex: removes snapshot bytes in [addr, addr+size).
    void DropSnapshots(VAddr addr, u64 size);
    /// Caller holds gpu_ranges_mutex: whether a snapshot covers bytes in [addr, addr+size).
    bool SnapshotOverlaps(VAddr addr, u64 size) const;
    /// Owner thread, region lock held: calls add(addr, size) for the parts of an upload range
    /// that are not GPU-owned snapshot bytes; changed snapshot bytes become CPU-owned.
    void FilterUploadBySnapshots(VAddr addr, u64 size, auto&& add);
    void PrintFalseSharingStats();
    std::mutex gpu_ranges_mutex;
    std::map<VAddr, GpuSnapshot> gpu_snapshots; ///< start -> snapshot, under gpu_ranges_mutex
    std::atomic<bool> gpu_snapshots_any{false};
    RangeSet beside_dirty;                      ///< bytes stored beside GPU data, under gpu_ranges_mutex
    /// orbisport (2026-11-11): set (never cleared) when beside_dirty first gets a range, so the
    /// binding path skips its two gpu_ranges_mutex sections in games that never store beside GPU
    /// data (inFamous: store emulation off).
    std::atomic<bool> beside_dirty_ever{false};
    /// The binding being obtained for writing: its pages may be marked GPU-modified before its
    /// range is in gpu_modified_ranges. Under gpu_ranges_mutex.
    VAddr writing_begin{}, writing_end{};
    struct FalseSharingStats {
        std::atomic<u64> unlocked{}, inside_gpu_range{}, not_eligible{}, uploads_kept{},
            kept_bytes{}, changed_bytes{}, not_live{}, expired_bytes{};
    } fs_stats;
    struct DiscardStats {
        std::atomic<u64> calls{}, pages{}, discarded{}, skipped{};
    } discard_stats;
    void PrintDiscardStats();

    std::unique_ptr<FaultManager> fault_manager;
    std::unique_ptr<Buffer> bda_pagetable_buffer;

    std::array<const Buffer*, MAX_ARENA_PAGES> address_space{};
    u64 arena_page_bits{MAX_ARENA_PAGE_BITS};
    u64 arena_page_size{u64{1} << MAX_ARENA_PAGE_BITS};
    u64 num_arena_pages{u64{1} << (ADDRESS_SPACE_BITS - MAX_ARENA_PAGE_BITS)};
    std::deque<Buffer> arenas;
    std::vector<ArenaBinds> pending_binds;
    Vulkan::Semaphore memory_semaphore;

    struct Backing : public Interval {
        vk::DeviceMemory memory;
        u64 offset;
        constexpr bool CanMergeWith(const Backing& other) const noexcept {
            return memory == other.memory && offset + (end - start) == other.offset;
        }
        constexpr Backing SubRange(u64 a, u64 b) const noexcept {
            return {{a, b}, memory, offset + (a - start)};
        }
    };
    IntervalList<Backing> resident_ranges;

    // ---- orbisport GMM ----
    static constexpr u64 GMM_CHUNK_BITS = 21;   ///< 2 MiB chunks of arena memory
    struct GmmChunk {
        vk::DeviceMemory memory{};   ///< the pool's memory (shared by the pool's chunks)
        u64 offset{};                ///< the chunk's slot in that memory
        u32 pool{};
        u32 slot{};
        u32 bound_blocks{};   ///< blocks of the chunk bound to `memory`
        bool host{};          ///< system-memory tier (fallback when VRAM is exhausted)
    };
    /// orbisport GMM: chunk memory and host copies come from 64 MiB pools (32 slots of 2 MiB),
    /// not one allocation each: one per chunk hit the driver's allocation count (host copies failed
    /// with ErrorOutOfDeviceMemory after ~30, run 212421). [0] VRAM, [1] host-visible copies.
    struct GmmPool {
        vk::DeviceMemory memory{};
        vk::Buffer buffer{};          ///< host pools: the buffer giving the pool its GPU address
        vk::DeviceAddress bda{};
        u8* mapped{};
        std::vector<u32> free_slots;
    };
    std::vector<GmmPool> gmm_pools[2];
    /// Slots per pool: host-view pools 32 (64 MiB); VRAM pools ORBIS_GMM_POOL_MIB / 2 (default 4 =
    /// 8 MiB): with 64 MiB VRAM pools none ever emptied (run 214547: 22 pools, 454 MiB free slots).
    static u32 GmmSlotsPerPool(bool host);
    u32 gmm_pools_freed{};   ///< VRAM pools freed since the last report
    struct GmmSlotFree {
        u8 host;
        u32 pool;
        u32 slot;
        u64 tick;   ///< back to the pool once the scheduler has completed this tick
    };
    std::vector<GmmSlotFree> gmm_slot_frees;
    bool GmmAllocSlot(bool host, u32& pool, u32& slot);
    std::map<u64, GmmChunk> gmm_chunks;              ///< chunk index -> its memory
    std::vector<u64> gmm_last_use;                   ///< chunk index -> scheduler tick of last use
    std::vector<u32> gmm_last_frame;                 ///< chunk index -> GMM frame of last use
    /// chunk index -> 1 when the GPU reached it through the page table (a fault brought it in):
    /// shaders keep using such memory through pointers, which no binding stamps, so it is never
    /// evicted (GoT's terrain compute b5500bd4 hung once its pointer-reached data was evicted).
    std::vector<u8> gmm_pinned;
    bool gmm_fault_in{};                             ///< set while the fault manager makes memory resident
    u32 gmm_frame{1};                                ///< frames counted by GmmTick
    struct GmmPendingFree {
        vk::DeviceMemory memory;
        u64 tick;   ///< free once the scheduler has completed this tick (the unbind ran before it)
    };
    std::vector<GmmPendingFree> gmm_pending_free;
    u32 gmm_blocks_per_chunk_shift{};
    u32 arena_host_memory_type_index{~0u};
    u64 gmm_device_bytes{};   ///< chunk memory in VRAM
    u64 gmm_host_bytes{};     ///< chunk memory in system memory
    struct GmmStats {
        u64 evicted_chunks{}, evicted_bytes{}, promoted_chunks{}, written_back{}, host_allocs{}, alloc_failures{};
    } gmm_stats;
    void GmmStamp(u64 first_block, u64 last_block);
    void GmmBindRanges(const Buffer* arena, const IntervalList<Interval>& ranges, u32 blocks);
    GmmChunk& GmmChunkFor(u64 chunk);
    /// Moves up to `want` bytes of chunks between the tiers, keeping their contents and their GPU
    /// addresses (pointer reads keep working): to_host = cold chunks (unused for `min_frames`)
    /// from VRAM to system memory, else hot system-memory chunks back to VRAM. Returns the bytes
    /// moved. (Evicting to "not resident" lost GoT's pointer-reached data: the GPU hung.)
    u64 GmmMove(u64 want, u32 min_frames, bool to_host);
    /// Without a system-memory tier (NVIDIA's sparse arenas take device memory only): releases up
    /// to `want` bytes of chunks the GPU never wrote (clean), not pinned, unused for `min_frames`;
    /// their page-table entries go to 0 (a pointer read faults them back in, re-uploaded).
    u64 GmmEvictClean(u64 want, u32 min_frames);
    /// A released chunk's guest pages imported as host memory: its page-table entries point here,
    /// so pointer reads (ReadConst through get_bda_pointer) read the current guest bytes instead of
    /// 0 (GoT's terrain compute ran away on zeros after releases).
    struct GmmHostView {
        vk::DeviceAddress bda;
        u32 pool;
        u32 slot;
    };
    std::map<u64, GmmHostView> gmm_host_views;
    bool GmmMakeHostView(u64 chunk, GmmHostView& view);
    void GmmWritePageTable(u64 first_block, u64 end_block, vk::DeviceAddress base);
    struct GmmTempBuffer {
        vk::Buffer buffer;
        u64 tick;
    };
    std::vector<GmmTempBuffer> gmm_temp_buffers;   ///< copy helpers destroyed once the GPU is past them
    void GmmReport(u64 heap_usage, u64 heap_budget);
    /// Diagnostics (ORBIS_GMM_LOG / ORBIS_GMM_WATCH_CS): per chunk, the watched shader's last
    /// touch and kinds (bits: 1 V# read, 2 V# written, 4/8/16 pointer window level 1/2/3), and
    /// when a chunk was released.
    struct GmmWatch {
        u32 ms{};
        u8 kinds{};
        VAddr lo{~VAddr{0}}, hi{};
    };
    std::mutex gmm_watch_mutex;
    std::unordered_map<u64, GmmWatch> gmm_watch;
    std::unordered_map<u64, u32> gmm_released_ms;
    u32 gmm_log_lines{};
    std::string GmmWatchText(u64 chunk);

    struct BesideStoreRecord {
        VAddr addr{};
        u32 size{};
        u64 frame{};
    };
    static constexpr size_t BESIDE_RING_SIZE = 256;
    std::array<BesideStoreRecord, BESIDE_RING_SIZE> beside_ring{};
    std::atomic<size_t> beside_ring_next{0};
    std::atomic<u64> beside_stores{0};
    std::atomic<u64> beside_bytes{0};
    std::atomic<u64> beside_repaired{0};
    std::atomic<u64> beside_unrepaired_overlaps{0};
    std::atomic<u32> beside_overlap_prints{0};

    u32 arena_memory_type_index{};
    u32 block_size{};
    u32 block_shift{};
    u32 blocks_per_arena_page{};
    u32 blocks_per_arena_page_shift{};
};

u64 GetArenaResidency();
/// orbisport (ORBIS_ARENA_GROWTH=1): the source the next residency requests on this thread are
/// counted for (a shader hash, 0x444D41 'DMA', 0x4641554C54 'FAULT', 0 = other).
void SetArenaGrowthSource(u64 tag);

} // namespace VideoCore
