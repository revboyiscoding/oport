// SPDX-FileCopyrightText: Copyright 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "video_core/renderer_vulkan/vk_gpu_fixup.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "video_core/host_shaders/gpu_fixup_comp.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"

namespace Vulkan {

namespace {

constexpr size_t MaxTrackedWriteIntervals = 512;

void InsertMergedInterval(std::vector<std::pair<u64, u64>>& intervals, u64 begin, u64 end) {
    auto it = std::lower_bound(intervals.begin(), intervals.end(), std::pair{begin, u64{0}},
                               [](const auto& a, const auto& b) { return a.second < b.first; });
    u64 merged_begin = begin;
    u64 merged_end = end;
    auto erase_begin = it;
    while (it != intervals.end() && it->first <= merged_end) {
        merged_begin = std::min(merged_begin, it->first);
        merged_end = std::max(merged_end, it->second);
        ++it;
    }
    if (erase_begin == it) {
        intervals.insert(erase_begin, {merged_begin, merged_end});
    } else {
        *erase_begin = {merged_begin, merged_end};
        intervals.erase(erase_begin + 1, it);
    }
}

bool IntervalOverlaps(const std::vector<std::pair<u64, u64>>& intervals, u64 begin, u64 end) {
    auto it = std::lower_bound(intervals.begin(), intervals.end(), std::pair{begin, u64{0}},
                               [](const auto& a, const auto& b) { return a.second <= b.first; });
    return it != intervals.end() && it->first < end && begin < it->second;
}

} // namespace

VkGpuFixup::VkGpuFixup(const Instance& instance_, Scheduler& scheduler_)
    : instance{instance_}, scheduler{scheduler_},
      task_buf{instance_, 0, u64(TaskCapacity) * sizeof(GpuTask), VideoCore::MemoryType::Stream,
               "gpu_fixup task ring"},
      op_buf{instance_, 0, u64(OpCapacity) * sizeof(GpuFixup::Op), VideoCore::MemoryType::Stream,
             "gpu_fixup op ring"} {
    ASSERT(!task_buf.mapped_data.empty());
    ASSERT(!op_buf.mapped_data.empty());
    EnsurePipeline();
}

VkGpuFixup::~VkGpuFixup() = default;

void VkGpuFixup::EnsurePipeline() {
    if (pipeline) {
        return;
    }
    const auto device = instance.GetDevice();
    const std::array<vk::DescriptorSetLayoutBinding, 2> bindings{{
        {
            .binding = 0,
            .descriptorType = vk::DescriptorType::eStorageBuffer,
            .descriptorCount = 1,
            .stageFlags = vk::ShaderStageFlagBits::eCompute,
        },
        {
            .binding = 1,
            .descriptorType = vk::DescriptorType::eStorageBuffer,
            .descriptorCount = 1,
            .stageFlags = vk::ShaderStageFlagBits::eCompute,
        },
    }};
    set_layout = Check(device.createDescriptorSetLayoutUnique({
        .flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR,
        .bindingCount = static_cast<u32>(bindings.size()),
        .pBindings = bindings.data(),
    }));
    const vk::PushConstantRange pc_range{
        .stageFlags = vk::ShaderStageFlagBits::eCompute,
        .offset = 0,
        .size = sizeof(u32) * 2,
    };
    pipeline_layout = Check(device.createPipelineLayoutUnique({
        .setLayoutCount = 1,
        .pSetLayouts = &*set_layout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pc_range,
    }));
    const auto module = CompileSPV(GPU_FIXUP_COMP, device);
    pipeline = Check(device.createComputePipelineUnique(
        {}, vk::ComputePipelineCreateInfo{
                .stage = {.stage = vk::ShaderStageFlagBits::eCompute,
                          .module = module,
                          .pName = "main"},
                .layout = *pipeline_layout,
            }));
    device.destroyShaderModule(module);
}

void VkGpuFixup::NoteWrittenGuestRange(u64 guest_va, u64 size) {
    if (written_overflow || !guest_va || !size) {
        return;
    }
    const u64 end = guest_va + size;
    if (end <= guest_va) {
        return;
    }
    if (written_guest_ranges.size() >= MaxTrackedWriteIntervals) {
        written_overflow = true;
        return;
    }
    InsertMergedInterval(written_guest_ranges, guest_va, end);
}

void VkGpuFixup::NoteUploadedGuestRange(u64 guest_va, u64 size) {
    if (std::this_thread::get_id() != owner_thread.load(std::memory_order_relaxed)) {
        stats_upload_other.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    stats_upload_notes.fetch_add(1, std::memory_order_relaxed);
    NoteWrittenGuestRange(guest_va, size);
}

bool VkGpuFixup::OverlapsWrittenGuest(u64 guest_va, u64 size) const noexcept {
    if (written_overflow) {
        return true;
    }
    if (!guest_va || !size) {
        return false;
    }
    return IntervalOverlaps(written_guest_ranges, guest_va, guest_va + size);
}

bool VkGpuFixup::OverlapsPrologueDst(u64 dst_bda, u32 dst_bytes) const noexcept {
    if (!dst_bda || !dst_bytes) {
        return false;
    }
    return IntervalOverlaps(prologue_dst_ranges, dst_bda, dst_bda + dst_bytes);
}

bool VkGpuFixup::EnqueueTask(const char* tag, std::span<const GpuFixup::Op> ops,
                             std::span<const std::pair<u64, u64>> src_guest_ranges, u64 dst_bda,
                             u32 dst_bytes, bool dst_fresh_unique) {
    const char* key = tag ? tag : "unnamed";
    owner_thread.store(std::this_thread::get_id(), std::memory_order_relaxed);
    auto& ts = stats_by_tag[key];
    if (ops.empty() || !dst_bda) {
        ++stats_skipped;
        ++ts.skipped;
        return false;
    }

    // ORBIS_FIXUP_NO_PROLOGUE=1 runs every fixup inline, right before its consumer in stream order,
    // instead of in the submission prologue, to isolate prologue vs. inline timing.
    static const bool no_prologue = [] {
        const char* e = std::getenv("ORBIS_FIXUP_NO_PROLOGUE");
        const bool on = e && e[0] == '1';
        if (on) {
            std::printf("GPU: fixup prologue off, every fixup inline (ORBIS_FIXUP_NO_PROLOGUE=1)\n");
            std::fflush(stdout);
        }
        return on;
    }();
    bool can_prologue =
        !no_prologue && dst_fresh_unique && !OverlapsPrologueDst(dst_bda, dst_bytes);
    if (can_prologue) {
        for (const auto& [va, sz] : src_guest_ranges) {
            if (OverlapsWrittenGuest(va, sz)) {
                can_prologue = false;
                break;
            }
        }
    }

    if (can_prologue) {
        const u32 first_op = static_cast<u32>(cpu_prologue_ops.size());
        cpu_prologue_ops.insert(cpu_prologue_ops.end(), ops.begin(), ops.end());
        cpu_prologue_tasks.push_back({first_op, static_cast<u32>(ops.size())});
        if (prologue_dst_ranges.size() < MaxTrackedWriteIntervals) {
            InsertMergedInterval(prologue_dst_ranges, dst_bda, dst_bda + dst_bytes);
        }
        ++stats_run;
        ++stats_prologue;
        ++ts.run;
        ++ts.prologue;
    } else {
        const u32 first_op = static_cast<u32>(cpu_inline_ops.size());
        cpu_inline_ops.insert(cpu_inline_ops.end(), ops.begin(), ops.end());
        cpu_inline_tasks.push_back({first_op, static_cast<u32>(ops.size())});
        ++stats_run;
        ++stats_inline;
        ++ts.run;
        ++ts.inline_run;
    }
    MaybePrintStats();
    return true;
}

void VkGpuFixup::Retire() {
    auto* sem = scheduler.GetWorkSemaphore();
    sem->Refresh();
    while (!stamps.empty() && sem->IsFree(stamps.front().tick)) {
        task_retired = stamps.front().task_end;
        op_retired = stamps.front().op_end;
        stamps.pop_front();
    }
}

bool VkGpuFixup::AllocateSlice(std::span<const GpuTask> src_tasks,
                               std::span<const GpuFixup::Op> src_ops, u64 retire_tick,
                               u32* out_task_off) {
    const u64 nt = src_tasks.size();
    const u64 no = src_ops.size();
    if (nt > TaskCapacity || no > OpCapacity) {
        return false;
    }

    u64 t_at = task_pos;
    if ((t_at % TaskCapacity) + nt > TaskCapacity) {
        t_at += TaskCapacity - (t_at % TaskCapacity);
    }
    u64 o_at = op_pos;
    if ((o_at % OpCapacity) + no > OpCapacity) {
        o_at += OpCapacity - (o_at % OpCapacity);
    }

    const auto full = [&] {
        return (t_at + nt - task_retired > TaskCapacity) || (o_at + no - op_retired > OpCapacity);
    };
    if (full()) {
        Retire();
        if (full()) {
            return false;
        }
    }

    const u32 t_off = static_cast<u32>(t_at % TaskCapacity);
    const u32 o_off = static_cast<u32>(o_at % OpCapacity);

    const u64 op_bytes = no * sizeof(GpuFixup::Op);
    const u64 task_bytes = nt * sizeof(GpuTask);
    std::memcpy(op_buf.mapped_data.data() + u64(o_off) * sizeof(GpuFixup::Op), src_ops.data(),
                op_bytes);

    auto* dst_tasks = reinterpret_cast<GpuTask*>(task_buf.mapped_data.data() +
                                                 u64(t_off) * sizeof(GpuTask));
    for (size_t i = 0; i < nt; ++i) {
        dst_tasks[i] = {src_tasks[i].first_op + o_off, src_tasks[i].op_count};
    }

    op_buf.Flush(u64(o_off) * sizeof(GpuFixup::Op), op_bytes);
    task_buf.Flush(u64(t_off) * sizeof(GpuTask), task_bytes);

    task_pos = t_at + nt;
    op_pos = o_at + no;
    stamps.push_back({task_pos, op_pos, retire_tick});
    *out_task_off = t_off;
    return true;
}

void VkGpuFixup::RecordDispatch(vk::CommandBuffer cmdbuf, u32 task_off, u32 task_count,
                                bool is_prologue) {
    if (is_prologue) {
        // 2026-12-04: the prologue reads sources written by GPU work of EARLIER submissions (the
        // previous particle record's live count). Queue submissions may overlap without a
        // barrier, so without this the fixup could read a value one frame older than the
        // consumer expects. One barrier per submission: its first scope covers every command
        // earlier in submission order on this queue.
        const vk::MemoryBarrier2 pre{
            .srcStageMask = vk::PipelineStageFlagBits2::eAllCommands,
            .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
        };
        cmdbuf.pipelineBarrier2(vk::DependencyInfo{
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &pre,
        });
    } else {
        const vk::MemoryBarrier2 pre{
            .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader |
                            vk::PipelineStageFlagBits2::eAllTransfer |
                            vk::PipelineStageFlagBits2::eAllGraphics,
            .srcAccessMask = vk::AccessFlagBits2::eShaderWrite |
                             vk::AccessFlagBits2::eTransferWrite |
                             vk::AccessFlagBits2::eColorAttachmentWrite |
                             vk::AccessFlagBits2::eDepthStencilAttachmentWrite,
            .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
            .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite,
        };
        cmdbuf.pipelineBarrier2(vk::DependencyInfo{
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &pre,
        });
    }

    const std::array<vk::DescriptorBufferInfo, 2> infos{{
        {task_buf.Handle(), 0, task_buf.SizeBytes()},
        {op_buf.Handle(), 0, op_buf.SizeBytes()},
    }};
    const std::array<vk::WriteDescriptorSet, 2> writes{{
        {
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = vk::DescriptorType::eStorageBuffer,
            .pBufferInfo = &infos[0],
        },
        {
            .dstBinding = 1,
            .descriptorCount = 1,
            .descriptorType = vk::DescriptorType::eStorageBuffer,
            .pBufferInfo = &infos[1],
        },
    }};
    const std::array<u32, 2> pc{task_off, task_count};
    cmdbuf.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
    cmdbuf.pushDescriptorSetKHR(vk::PipelineBindPoint::eCompute, *pipeline_layout, 0, writes);
    cmdbuf.pushConstants(*pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
                         sizeof(pc), pc.data());
    cmdbuf.dispatch((task_count + 63u) / 64u, 1u, 1u);

    const vk::MemoryBarrier2 post{
        .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
        .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
        .dstStageMask = is_prologue ? vk::PipelineStageFlagBits2::eAllCommands
                                    : (vk::PipelineStageFlagBits2::eComputeShader |
                                       vk::PipelineStageFlagBits2::eAllGraphics |
                                       vk::PipelineStageFlagBits2::eDrawIndirect |
                                       vk::PipelineStageFlagBits2::eAllTransfer),
        .dstAccessMask = vk::AccessFlagBits2::eShaderRead |
                         vk::AccessFlagBits2::eUniformRead |
                         vk::AccessFlagBits2::eIndirectCommandRead |
                         vk::AccessFlagBits2::eTransferRead |
                         vk::AccessFlagBits2::eShaderWrite |
                         vk::AccessFlagBits2::eMemoryRead,
    };
    cmdbuf.pipelineBarrier2(vk::DependencyInfo{
        .memoryBarrierCount = 1,
        .pMemoryBarriers = &post,
    });
}

bool VkGpuFixup::FlushInline() {
    if (cpu_inline_tasks.empty()) {
        return false;
    }
    scheduler.EndRendering();
    u32 task_off = 0;
    const u32 count = static_cast<u32>(cpu_inline_tasks.size());
    if (!AllocateSlice(cpu_inline_tasks, cpu_inline_ops, scheduler.CurrentTick(), &task_off)) {
        stats_skipped += count;
        cpu_inline_tasks.clear();
        cpu_inline_ops.clear();
        return false;
    }
    ++stats_dispatches;
    scheduler.Record([this, task_off, count](vk::CommandBuffer cmdbuf) {
        RecordDispatch(cmdbuf, task_off, count, false);
    });
    cpu_inline_tasks.clear();
    cpu_inline_ops.clear();
    return true;
}

Scheduler::PrologueBatch VkGpuFixup::PreparePrologue(u64 submit_tick) {
    stats_overflow_submits += written_overflow ? 1 : 0;
    written_guest_ranges.clear();
    written_overflow = false;
    prologue_dst_ranges.clear();

    if (cpu_prologue_tasks.empty()) {
        return {};
    }
    u32 task_off = 0;
    const u32 count = static_cast<u32>(cpu_prologue_tasks.size());
    if (!AllocateSlice(cpu_prologue_tasks, cpu_prologue_ops, submit_tick, &task_off)) {
        stats_skipped += count;
        cpu_prologue_tasks.clear();
        cpu_prologue_ops.clear();
        return {};
    }
    ++stats_dispatches;
    cpu_prologue_tasks.clear();
    cpu_prologue_ops.clear();
    return {.offset = task_off, .count = count, .tick = submit_tick};
}

void VkGpuFixup::RecordPrologue(vk::CommandBuffer cmdbuf, const Scheduler::PrologueBatch& batch) {
    if (batch.Empty()) {
        return;
    }
    RecordDispatch(cmdbuf, batch.offset, batch.count, true);
}

void VkGpuFixup::MaybePrintStats() {
    const auto now = std::chrono::steady_clock::now();
    if (now - last_stats_time < std::chrono::seconds(5)) {
        return;
    }
    last_stats_time = now;
    if (stats_run == 0 && stats_skipped == 0 && stats_dispatches == 0) {
        return;
    }
    std::printf("GPU fixup (5 s): run=%llu (prologue=%llu, inline=%llu), skipped=%llu, "
                "dispatches=%llu",
                (unsigned long long)stats_run, (unsigned long long)stats_prologue,
                (unsigned long long)stats_inline, (unsigned long long)stats_skipped,
                (unsigned long long)stats_dispatches);
    for (const auto& [tag, ts] : stats_by_tag) {
        if (ts.run == 0 && ts.skipped == 0) {
            continue;
        }
        std::printf(" [%.*s: run=%llu (%lluP/%lluI) skip=%llu]", static_cast<int>(tag.size()),
                    tag.data(), (unsigned long long)ts.run, (unsigned long long)ts.prologue,
                    (unsigned long long)ts.inline_run, (unsigned long long)ts.skipped);
    }
    std::printf(" [uploads noted %llu, from other threads %llu; submissions over the write-range cap "
                "(all inline) %llu]",
                (unsigned long long)stats_upload_notes.exchange(0),
                (unsigned long long)stats_upload_other.exchange(0),
                (unsigned long long)stats_overflow_submits);
    stats_overflow_submits = 0;
    std::printf("\n");
    std::fflush(stdout);
    stats_run = 0;
    stats_prologue = 0;
    stats_inline = 0;
    stats_skipped = 0;
    stats_dispatches = 0;
    stats_by_tag.clear();
}

} // namespace Vulkan
