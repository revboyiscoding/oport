// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <cstdio>
#include <cstdlib>

#include <condition_variable>
#include <deque>
#include <coroutine>
#include <exception>
#include <mutex>
#include <semaphore>
#include <span>
#include <thread>
#include <vector>
#include <memory>
#include <queue>

#include "common/assert.h"
#include "common/slot_vector.h"
#include "common/types.h"
#include "common/unique_function.h"
#include "video_core/amdgpu/cb_db_extent.h"
#include "video_core/amdgpu/regs.h"

namespace Vulkan {
class Rasterizer;
}

namespace Libraries::VideoOut {
struct VideoOutPort;
}

namespace AmdGpu {

struct GnmSubmitBatchInfo {
    uint64_t call_id{0};
    uint32_t count{0};
    struct BufferInfo {
        uint64_t guest_addr{0};
        uint32_t size_bytes{0};
    };
    std::vector<BufferInfo> dcbs;
};

union PM4Header;

struct BufferSplitInfo {
    bool tail_held{false};
    size_t tail_held_len{0};
    bool tail_prepended{false};
    size_t tail_prepended_len{0};
    u64 suspect_first_word_guest{0};
    u32 submit_first_word{0};
};

struct Liverpool {
    static constexpr u32 GfxQueueId = 0u;
    static constexpr u32 NumGfxRings = 1u;     // actually 2, but HP is reserved by system software
    static constexpr u32 NumComputePipes = 7u; // actually 8, but #7 is reserved by system software
    static constexpr u32 NumQueuesPerPipe = 8u;
    static constexpr u32 NumComputeRings = NumComputePipes * NumQueuesPerPipe;
    static constexpr u32 NumTotalQueues = NumGfxRings + NumComputeRings;
    static_assert(NumTotalQueues < 64u); // need to fit into u64 bitmap for ffs

    enum ContextRegs : u32 {
        DbZInfo = 0xA010,
        CbColor0Base = 0xA318,
        CbColor1Base = 0xA327,
        CbColor2Base = 0xA336,
        CbColor3Base = 0xA345,
        CbColor4Base = 0xA354,
        CbColor5Base = 0xA363,
        CbColor6Base = 0xA372,
        CbColor7Base = 0xA381,
        CbColor0Cmask = 0xA31F,
        CbColor1Cmask = 0xA32E,
        CbColor2Cmask = 0xA33D,
        CbColor3Cmask = 0xA34C,
        CbColor4Cmask = 0xA35B,
        CbColor5Cmask = 0xA36A,
        CbColor6Cmask = 0xA379,
        CbColor7Cmask = 0xA388,
    };

    Regs regs{};
    std::array<CbDbExtent, NUM_COLOR_BUFFERS> last_cb_extent{};
    CbDbExtent last_db_extent{};
    /// spartanport: register blocks written since the last draw handed to the draw recording thread
    /// (Rasterizer::PostDraw sends them along).
    RegDirty pipe_dirty;
    /// spartanport: fence writes handed to the draw recording thread and not yet done there: a
    /// WaitRegMem on one of them is met in stream order without waiting for that thread.
    struct PendingFence {
        VAddr address;
        u64 data;
        u32 num_bytes;
        u64 position;
    };
    std::deque<PendingFence> pending_fences;
    void NotePendingFences(const auto& event);
    bool PendingFenceValue(VAddr address, u32& value);
    void NotePendingWrite(const struct PM4CmdWriteData& write_data, u32 num_bytes);
    void NotePendingReleaseMem(const struct PM4CmdReleaseMem& release_mem);
    /// spartanport: running checksum of graphics-register packets (see ApplyGraphicsRegisterPacket).
    u64 gfx_reg_checksum{};
    /// Top-level graphics submissions, numbered for the draw preparation workers.
    static constexpr u64 NoSeq = ~0ull;
    u64 gfx_submit_seq{};
    static u64 HashRegisterPacket(u64 checksum, const u32* words, u32 count);
    /// spartanport: whether any non-shader register was written since last non-shader build.
    bool non_shader_dirty = true;

    /// `dirty` (draw-preparation scanner) records the register blocks written.
    static void ApplyGraphicsRegisterPacket(Regs& regs, const PM4Header* header, u64& checksum,
                                            RegDirty* dirty = nullptr, bool* non_shader_dirty = nullptr);

public:
    explicit Liverpool();
    ~Liverpool();

    void SubmitGfx(std::span<const u32> dcb, std::span<const u32> ccb,
                   std::shared_ptr<const GnmSubmitBatchInfo> batch_info = nullptr);
    void SubmitAsc(u32 gnm_vqid, std::span<const u32> acb);

    void SubmitDone() noexcept {
        std::scoped_lock lk{submit_mutex};
        // orbisport: the command copy area starts over only when nothing is still reading the
        // copies. sceGnmSubmitDone waits for the previous frame rather than this one, so resetting
        // unconditionally would overwrite buffers the GPU thread is still parsing. Otherwise the next
        // copy starts over (CopyCmdBuffers).
        if (CopiesUnused()) {
            mapped_queues[GfxQueueId].ccb_buffer_offset = 0;
            mapped_queues[GfxQueueId].dcb_buffer_offset = 0;
            copy_rewind_pending = false;
        } else {
            copy_rewind_pending = true;
            const u64 n = ++copy_rewinds_deferred;
            if (n <= 4 || (n & 1023) == 0) {
                std::printf("Command copy area: start-over deferred, %u submissions still in use "
                            "(%llu times)\n",
                            num_submits.load(), static_cast<unsigned long long>(n));
                std::fflush(stdout);
            }
        }
        if (FramesInFlight() > 0) {
            std::scoped_lock ends_lock{frame_ends_mutex};
            frame_ends.push_back(gfx_submits_queued.load(std::memory_order_relaxed));
        }
        submit_done = true;
        submit_cv.notify_one();
    }

    /// orbisport (2026-11-11, from ravencaio/tlou-remastered-pc 853c53b, GPL): ORBIS_FRAMES_IN_FLIGHT
    /// =<n> (0: off). After sceGnmSubmitDone the guest's next submission waits only until the
    /// frame n before is retired (decoded, its draws recorded and its fences written, in order
    /// with them), not for the GPU to be idle: the GPU command thread decodes frame N+1 while the
    /// guest builds N+2. Their TLOU numbers: 28 -> 45 FPS with the draw pipe.
    static u32 FramesInFlight() noexcept {
        static const u32 frames = [] {
            const char* env = std::getenv("ORBIS_FRAMES_IN_FLIGHT");
            const u32 n = env ? static_cast<u32>(std::strtoul(env, nullptr, 10)) : 0u;
            std::printf("GPU: frames in flight %u (ORBIS_FRAMES_IN_FLIGHT; 0 = wait for GPU idle)\n", n);
            std::fflush(stdout);
            return n;
        }();
        return frames;
    }
    /// Frames (sceGnmSubmitDone calls) retired so far, and a wait for that count (the guest is
    /// released when the graphics queue makes no progress: see the definition).
    [[nodiscard]] u64 FramesRetired() const noexcept {
        return frames_retired.load(std::memory_order_acquire);
    }
    void WaitFramesRetired(u64 count);

    void WaitGpuIdle() noexcept {
        static const bool use_retired = [] {
            const char* env = std::getenv("ORBIS_WORK_RETIRED");
            return !(env && env[0] == '0');
        }();
        std::unique_lock lk{submit_mutex};
        submit_cv.wait(lk, [this] { return num_submits == 0 && (work_retired || !use_retired); });
    }

    /// orbisport (2026-12-03, particle shadow): every submitted command list has been processed
    /// by the command processor (dispatches recorded, their guest inputs uploaded), without
    /// waiting for the GPU to execute them (WaitGpuIdle also waits for work_retired).
    /// At most 20 ms: a list may wait on a label the guest writes later in its frame.
    void WaitCommandsProcessed() noexcept {
        std::unique_lock lk{submit_mutex};
        submit_cv.wait_for(lk, std::chrono::milliseconds(20), [this] { return num_submits == 0; });
    }

    /// spartanport: also the draw recording thread and the fences it deferred are done (see
    /// work_retired). sceGnmSubmitDone does not block the guest when this is true.
    bool IsGpuIdle() const;

    void SetVoPort(Libraries::VideoOut::VideoOutPort* port) {
        vo_port = port;
    }

    void BindRasterizer(Vulkan::Rasterizer* rasterizer_) {
        rasterizer = rasterizer_;
    }

    template <bool wait_done = false>
    void SendCommand(auto&& func) {
        if constexpr (wait_done) {
            std::binary_semaphore sem{0};
            {
                std::scoped_lock lk{submit_mutex};
                command_queue.emplace([&sem, &func] {
                    func();
                    sem.release();
                });
                ++num_commands;
                submit_cv.notify_one();
            }
            sem.acquire();
        } else {
            std::scoped_lock lk{submit_mutex};
            command_queue.emplace(std::move(func));
            ++num_commands;
            submit_cv.notify_one();
        }
    }

    /// orbisport: like SendCommand, for a command that only touches state the draw recording
    /// thread owns while draws are in flight (buffer cache, memory tracker, command recording):
    /// with the draw pipe on it runs on that thread, in order after the draws already handed to
    /// it, instead of the GPU command thread waiting for the pipe to run dry first (inFamous:
    /// commands were ~130 drains/s and 26% of the command thread's time, mostly readbacks).
    template <bool wait_done = false>
    void SendOrderedCommand(auto&& func) {
        if constexpr (wait_done) {
            std::binary_semaphore sem{0};
            {
                std::scoped_lock lk{submit_mutex};
                ordered_queue.emplace([&sem, &func] {
                    func();
                    sem.release();
                });
                ++num_commands;
                submit_cv.notify_one();
            }
            sem.acquire();
        } else {
            std::scoped_lock lk{submit_mutex};
            ordered_queue.emplace(std::move(func));
            ++num_commands;
            submit_cv.notify_one();
        }
    }

    void ReserveCopyBufferSpace() {
        GpuQueue& gfx_queue = mapped_queues[GfxQueueId];
        std::scoped_lock lk(gfx_queue.m_access);
        // orbisport: 32 MiB (was 2): submissions are copied here until the GPU thread has
        // processed everything queued, and the buffer cannot grow (queued submissions point
        // into it). inFamous Second Son, ~3,700 draws per frame, ran past 2 MiB
        // ("dcb copy buffer out of reserved space", 2026-10-26).
        constexpr size_t GfxReservedSize = 32_MB >> 2;
        gfx_queue.ccb_buffer.reserve(GfxReservedSize);
        gfx_queue.dcb_buffer.reserve(GfxReservedSize);
    }

    inline ComputeProgram& GetCsRegs() {
        return mapped_queues[curr_qid].cs_state;
    }

    struct AscQueueInfo {
        static constexpr size_t Pm4BufferSize = 1024;
        VAddr map_addr;
        u32* read_addr;
        u32 ring_size_dw;
        u32 pipe_id;
        std::array<u32, Pm4BufferSize> tmp_packet;
        u32 tmp_dwords;
    };
    Common::SlotVector<AscQueueInfo> asc_queues{};

    std::thread::id GetGpuCommandProcessorThread() const {
        return gpu_id;
    }

    u32 GetGpuCommandProcessorThreadId() const {
#if defined(__linux__) || defined(_WIN32)
        return gpu_tid;
#else
        return 0;
#endif
    }

    [[nodiscard]] Vulkan::Rasterizer* GetRasterizer() const noexcept {
        return rasterizer;
    }

private:
    struct Task {
        struct promise_type {
            auto get_return_object() {
                Task task{};
                task.handle = std::coroutine_handle<promise_type>::from_promise(*this);
                return task;
            }
            static constexpr std::suspend_always initial_suspend() noexcept {
                // We want the task to be suspended at start
                return {};
            }
            static constexpr std::suspend_always final_suspend() noexcept {
                return {};
            }
            void unhandled_exception() {
                try {
                    std::rethrow_exception(std::current_exception());
                } catch (const std::exception& e) {
                    UNREACHABLE_MSG("Unhandled exception: {}", e.what());
                }
            }
            void return_void() {}
            struct empty {};
            std::suspend_always yield_value(empty&&) {
                return {};
            }
        };

        using Handle = std::coroutine_handle<promise_type>;
        Handle handle;
    };

    using CmdBuffer = std::pair<std::span<const u32>, std::span<const u32>>;
    CmdBuffer CopyCmdBuffers(std::span<const u32> dcb, std::span<const u32> ccb);
    Task ProcessGraphics(std::span<const u32> dcb, std::span<const u32> ccb, u64 seq = NoSeq,
                         u64 guest_dcb = 0,
                         std::chrono::steady_clock::time_point submit_time = std::chrono::steady_clock::time_point{},
                         bool is_nested = false,
                         u64 parent_guest_dcb = 0,
                         size_t parent_ib_offset_dw = 0,
                         std::shared_ptr<const GnmSubmitBatchInfo> batch_info = nullptr,
                         u32 submit_first_word = 0,
                         bool has_submit_first_word = false);
    Task ProcessCeUpdate(std::span<const u32> ccb);
    template <bool is_indirect = false>
    Task ProcessCompute(std::span<const u32> acb, u32 vqid);

    void ProcessCommands();
    void Process(std::stop_token stoken);

    struct GpuQueue {
        std::mutex m_access{};
        std::atomic<u32> dcb_buffer_offset;
        std::atomic<u32> ccb_buffer_offset;
        std::vector<u32> dcb_buffer;
        std::vector<u32> ccb_buffer;
        std::queue<Task::Handle> submits{};
        ComputeProgram cs_state{};

        // orbisport: tracking for packets split across consecutive command buffers at parse time
        struct SplitPacketJoin {
            u64 prev_guest_end{0};
            u64 prev_guest_start{0};
            size_t prev_guest_size_bytes{0};
            size_t prev_walk_end_offset{0};
            size_t needed_total_words{0};
            std::vector<u32> partial_packet;
        };
        SplitPacketJoin split_join{};
    };
    std::array<GpuQueue, NumTotalQueues> mapped_queues{};
    u32 num_mapped_queues{1u}; // GFX is always available

    VAddr indirect_args_addr{};
    u32 num_counter_pairs{};
    u64 pixel_counter{};

    struct ConstantEngine {
        void Reset() {
            ce_count = 0;
            de_count = 0;
            ce_compare_count = 0;
        }

        [[nodiscard]] u32 Diff() const {
            ASSERT_MSG(ce_count >= de_count, "DE counter is ahead of CE");
            return ce_count - de_count;
        }

        u32 ce_compare_count{};
        u32 ce_count{};
        u32 de_count{};
        static std::array<u8, 48_KB> constants_heap;
    } cblock{};

    Vulkan::Rasterizer* rasterizer{};
    Libraries::VideoOut::VideoOutPort* vo_port{};
    const bool guest_markers_enabled;
    std::jthread process_thread{};
    std::atomic<u32> num_submits{};
    /// spartanport: false from a submission until its draws and deferred fences are done (stage A
    /// decrements num_submits once it has decoded a submission, before that). Under
    /// submit_mutex with num_submits.
    std::atomic<bool> work_retired{true};
    std::atomic<u32> num_commands{};
    std::atomic<bool> submit_done{};
    /// ORBIS_FRAMES_IN_FLIGHT: graphics submissions queued / decoded; at each sceGnmSubmitDone
    /// the queued count (frame_ends, until decoded); frames decoded and retired.
    std::atomic<u64> gfx_submits_queued{0};
    std::atomic<u64> gfx_submits_done{0};
    std::mutex frame_ends_mutex;
    std::deque<u64> frame_ends;
    u64 frames_decoded{};
    std::atomic<u64> frames_retired{0};
    std::mutex retired_mutex;
    std::condition_variable retired_cv;
    void RetireDecodedFrames();
    void MarkFrameRetired(u64 frame);
    /// orbisport (2026-11-05): SubmitDone found copies still in use; the next copy starts over
    /// once they are not (under submit_mutex).
    std::atomic<bool> copy_rewind_pending{false};
    u64 copy_rewinds_deferred = 0; ///< under submit_mutex
    u64 copy_area_waits = 0;       ///< under submit_mutex
    /// Under submit_mutex: every copied submission parsed and its recorded work retired.
    bool CopiesUnused() const noexcept {
        return num_submits == 0 && work_retired;
    }
    std::mutex submit_mutex;
    std::condition_variable_any submit_cv;
    std::queue<Common::UniqueFunction<void>> command_queue{};
    std::queue<Common::UniqueFunction<void>> ordered_queue{}; ///< SendOrderedCommand
    std::thread::id gpu_id;
#if defined(__linux__) || defined(_WIN32)
    u32 gpu_tid{};
#endif
    s32 curr_qid{-1};
};

} // namespace AmdGpu
