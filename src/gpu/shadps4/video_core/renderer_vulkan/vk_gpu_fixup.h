// SPDX-FileCopyrightText: Copyright 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <chrono>
#include <deque>
#include <span>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/types.h"
#include "../../../gpu_fixup.h"
#include "video_core/buffer_cache/buffer.h"
#include "video_core/renderer_vulkan/vk_common.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"

namespace Vulkan {

class Instance;

class VkGpuFixup final {
public:
    static constexpr u32 TaskCapacity = 131072; // 131072 * 8 B = 1 MiB
    static constexpr u32 OpCapacity = 524288;   // 524288 * 16 B = 8 MiB

    explicit VkGpuFixup(const Instance& instance, Scheduler& scheduler);
    ~VkGpuFixup();

    /// Records a guest VA range written in the open submission (on Stage B / DrawRec thread).
    void NoteWrittenGuestRange(u64 guest_va, u64 size);

    /// 2026-12-05: a guest range the buffer cache uploaded (CPU-written bytes copied to the GPU)
    /// in the open submission. The upload is recorded in the main command buffer, after the
    /// prologue, so a prologue fixup reading it would see the old bytes (sky speckle / black
    /// particle quads with the prologue on, clean with ORBIS_FIXUP_NO_PROLOGUE=1). Only notes
    /// from the thread that enqueues fixups count; others are counted and ignored.
    void NoteUploadedGuestRange(u64 guest_va, u64 size);

    /// Enqueues a fixup task. Chooses submission prologue batching automatically when
    /// safe (`dst_fresh_unique` and no `src_guest_ranges` overlaps current submission writes
    /// and `dst` doesn't collide with prior prologue writes in this batch).
    bool EnqueueTask(const char* tag, std::span<const GpuFixup::Op> ops,
                     std::span<const std::pair<u64, u64>> src_guest_ranges, u64 dst_bda,
                     u32 dst_bytes, bool dst_fresh_unique);

    /// Flushes any pending inline fixup tasks into the current command buffer. Returns true when a
    /// fixup dispatch was recorded: it bound its own compute pipeline, push descriptors and push
    /// constants, so the caller must re-record the consumer's bindings (Pipeline::BindResources)
    /// before the consumer's draw or dispatch (2026-12-04: device losses and wrong particles when
    /// the consumer ran with the fixup's bindings).
    bool FlushInline();

    /// Seals any pending prologue tasks into a PrologueBatch for submission ordering and
    /// resets per-submission dependency tracking.
    Scheduler::PrologueBatch PreparePrologue(u64 submit_tick);

    /// Records the prologue gpu_fixup.comp dispatch + barrier into `prologue_cmdbuf`.
    void RecordPrologue(vk::CommandBuffer cmdbuf, const Scheduler::PrologueBatch& batch);

    /// Logs 5-second fixup engine statistics when any fixups were active.
    void MaybePrintStats();

private:
    struct GpuTask {
        u32 first_op;
        u32 op_count;
    };
    static_assert(sizeof(GpuTask) == 8);
    static_assert(sizeof(GpuFixup::Op) == 16);

    struct Stamp {
        u64 task_end;
        u64 op_end;
        u64 tick;
    };

    struct TagStats {
        u64 run = 0;
        u64 prologue = 0;
        u64 inline_run = 0;
        u64 skipped = 0;
    };

    void EnsurePipeline();
    void Retire();
    bool AllocateSlice(std::span<const GpuTask> src_tasks, std::span<const GpuFixup::Op> src_ops,
                       u64 retire_tick, u32* out_task_off);
    void RecordDispatch(vk::CommandBuffer cmdbuf, u32 task_off, u32 task_count, bool is_prologue);

    bool OverlapsWrittenGuest(u64 guest_va, u64 size) const noexcept;
    bool OverlapsPrologueDst(u64 dst_bda, u32 dst_bytes) const noexcept;

    const Instance& instance;
    Scheduler& scheduler;

    vk::UniqueDescriptorSetLayout set_layout;
    vk::UniquePipelineLayout pipeline_layout;
    vk::UniquePipeline pipeline;

    VideoCore::Buffer task_buf;
    VideoCore::Buffer op_buf;
    u64 task_pos = 0;
    u64 task_retired = 0;
    u64 op_pos = 0;
    u64 op_retired = 0;
    std::deque<Stamp> stamps;

    std::vector<GpuTask> cpu_prologue_tasks;
    std::vector<GpuFixup::Op> cpu_prologue_ops;
    std::vector<GpuTask> cpu_inline_tasks;
    std::vector<GpuFixup::Op> cpu_inline_ops;

    // Merged sorted intervals [begin, end) of guest writes in the open submission.
    std::vector<std::pair<u64, u64>> written_guest_ranges;
    bool written_overflow = false;
    // BDA destinations written in the current prologue batch.
    std::vector<std::pair<u64, u64>> prologue_dst_ranges;

    std::chrono::steady_clock::time_point last_stats_time = std::chrono::steady_clock::now();
    u64 stats_run = 0;
    u64 stats_prologue = 0;
    u64 stats_inline = 0;
    u64 stats_skipped = 0;
    u64 stats_dispatches = 0;
    std::unordered_map<std::string_view, TagStats> stats_by_tag;
    // Thread that enqueues fixups (Stage B); upload notes from other threads are not trusted.
    std::atomic<std::thread::id> owner_thread{};
    std::atomic<u64> stats_upload_notes{0}, stats_upload_other{0};
    u64 stats_overflow_submits = 0;
};

} // namespace Vulkan
