// SPDX-License-Identifier: GPL-2.0-or-later
// spartanport: speculative draw preparation on worker threads (see vk_draw_prep.h).

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>

#include "orbis_threads.h"
#include "orbis_toggles.h"
#include "common/thread.h"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/amdgpu/pm4_cmds.h"
#include "video_core/renderer_vulkan/vk_draw_prep.h"
#include "video_core/renderer_vulkan/liverpool_to_vk.h"
#include <xxhash.h>

namespace Vulkan {

namespace {

bool IsDirectDraw(AmdGpu::PM4ItOpcode opcode) {
    using AmdGpu::PM4ItOpcode;
    return opcode == PM4ItOpcode::DrawIndex2 || opcode == PM4ItOpcode::DrawIndexOffset2 ||
           opcode == PM4ItOpcode::DrawIndexAuto;
}

/// Walks the type-3 packets of a command buffer (type-2 padding skipped).
template <typename Func>
void ForEachPacket(std::span<const u32> commands, Func&& func) {
    for (size_t at = 0; at < commands.size();) {
        const auto* header = reinterpret_cast<const AmdGpu::PM4Header*>(commands.data() + at);
        if (header->type == 2) {
            ++at;
            continue;
        }
        if (header->type != 3) {
            return;
        }
        const size_t words = header->type3.NumWords() + 1;
        if (at + words > commands.size()) {
            return;
        }
        func(header);
        at += words;
    }
}

/// orbisport: ORBIS_PREP_PRIORITY=idle (default) | below | normal, for the scanner and workers.
/// At idle priority on 6-core CPUs under heavy guest load, the scanner can fall behind and leave
/// draws unprepared ("pending") when the GPU thread reaches them.
void SetHelperPriority() {
    static const int level = [] {
        const char* env = std::getenv("ORBIS_PREP_PRIORITY");
        const int l = !env ? 0 : std::strcmp(env, "normal") == 0 ? 2 : std::strcmp(env, "below") == 0 ? 1 : 0;
        std::printf("Draw preparation: scanner and workers at %s priority (ORBIS_PREP_PRIORITY)\n",
                    l == 2 ? "normal" : l == 1 ? "below-normal" : "idle");
        std::fflush(stdout);
        return l;
    }();
    if (level == 0) {
        OrbisThreads::MakeBackground();
    } else {
        Common::SetCurrentThreadPriority(level == 2 ? Common::ThreadPriority::Normal
                                                    : Common::ThreadPriority::Low);
    }
}

u32 DefaultWorkerCount() {
    if (const char* env = std::getenv("ORBIS_PREP_WORKERS")) {
        return static_cast<u32>(std::clamp(std::atoi(env), 0, 16));
    }
    // Workers are SCHED_IDLE and claim whole buffers, so more of them only use more idle
    // cores: half the hardware threads (Steam Deck 4, 16-thread desktop 8).
    return std::clamp<u32>(OrbisThreads::Available() / 2, 1, 8);
}

/// orbisport (2026-11-11, from ravencaio/tlou-remastered-pc GOW3_PREP_POOL, GPL):
/// ORBIS_PREP_POOL=1. Every submission allocated its command copy, its prepared-draw array
/// (~1 KiB a draw) and fresh 64 KiB chunks for the flattened user data (zeroed), and freed them
/// all when collected, ~130 submissions a frame. Their measurement on 4 cores: the frees were
/// 10-13% of the GPU command thread (39.9 -> 43.4 FPS). Submissions now go back to a pool with
/// their buffers when the last reference drops and Build reuses them; standard chunks are reused
/// without zeroing (every word handed out is copied in first; nothing reads past it).
bool PrepPoolEnabled() {
    static const bool enabled = [] {
        // On by default since 2026-11-11 (TLOU street at ~2,300 draws: 39.4-40.8 -> 41.4-42.7
        // FPS, GPU command thread 8.2 -> 7.8 us per draw). ORBIS_PREP_POOL=0: off.
        const char* env = std::getenv("ORBIS_PREP_POOL");
        const bool on = !(env && env[0] == '0');
        std::printf("Draw preparation: submissions and buffers %s (ORBIS_PREP_POOL)\n",
                    on ? "pooled" : "allocated per submission");
        std::fflush(stdout);
        return on;
    }();
    return enabled;
}

struct ChunkPool {
    static constexpr size_t MaxSpare = 256; ///< 16 MiB of 64 KiB chunks
    std::mutex mutex;
    std::vector<std::unique_ptr<u32[]>> spare;
};

ChunkPool& Chunks() {
    // Never destroyed: submissions may die during shutdown.
    static ChunkPool* const pool = [] {
        auto* created = new ChunkPool;
        created->spare.reserve(ChunkPool::MaxSpare);
        return created;
    }();
    return *pool;
}

/// Flattened user data of one submission: chunks never move, so the GPU thread can read a
/// prepared draw's data while the worker keeps appending.
struct FlatArena {
    static constexpr size_t ChunkWords = 16 * 1024;
    std::vector<std::unique_ptr<u32[]>> chunks;
    std::vector<std::unique_ptr<u32[]>> big_chunks; ///< pool on: blocks larger than a chunk
    size_t used = ChunkWords;

    const u32* Append(const std::vector<u32>& data) {
        return AppendArray(data.data(), data.size());
    }

    /// A standard chunk from the pool, or a new one (not zeroed).
    static std::unique_ptr<u32[]> TakeChunk() {
        auto& pool = Chunks();
        {
            std::scoped_lock lk{pool.mutex};
            if (!pool.spare.empty()) {
                auto chunk = std::move(pool.spare.back());
                pool.spare.pop_back();
                return chunk;
            }
        }
        return std::unique_ptr<u32[]>(new u32[ChunkWords]);
    }

    /// Trivially copyable elements, 8-byte aligned (sharps hold u64 bit fields).
    template <typename T>
    const T* AppendArray(const T* data, size_t count) {
        static_assert(std::is_trivially_copyable_v<T> && alignof(T) <= 8);
        const size_t words = (count * sizeof(T) + sizeof(u32) - 1) / sizeof(u32);
        used = (used + 1) & ~size_t(1);
        if (chunks.empty() || words > ChunkWords - std::min(used, ChunkWords)) {
            if (!PrepPoolEnabled()) {
                chunks.push_back(std::make_unique<u32[]>(std::max(ChunkWords, words)));
            } else if (words > ChunkWords) {
                // A block of its own (never pooled); the open chunk stays open.
                big_chunks.push_back(std::unique_ptr<u32[]>(new u32[words]));
                u32* dst = big_chunks.back().get();
                std::memcpy(dst, data, count * sizeof(T));
                return reinterpret_cast<const T*>(dst);
            } else {
                chunks.push_back(TakeChunk());
            }
            used = 0;
        }
        u32* dst = chunks.back().get() + used;
        if (count) {
            std::memcpy(dst, data, count * sizeof(T));
        }
        used += words;
        return reinterpret_cast<const T*>(dst);
    }
};

/// Reads the stage's resource sharps from the worker's flattened user data, so the GPU thread
/// only binds them (the sharp fetches and texture-description hashing were ~7% of it).
void PrepareResources(const Shader::Info& info, PreparedStage& stage, FlatArena& arena) {
    thread_local std::vector<AmdGpu::Image> images;
    thread_local std::vector<u64> hashes;
    thread_local std::vector<AmdGpu::Sampler> samplers;
    thread_local std::vector<AmdGpu::Buffer> buffers;
    images.clear();
    hashes.clear();
    samplers.clear();
    buffers.clear();
    for (const auto& res : info.images) {
        images.push_back(res.GetSharp(info));
        hashes.push_back(ImageDescHash(images.back(), res));
    }
    for (const auto& res : info.samplers) {
        samplers.push_back(res.GetSharp(info));
    }
    for (const auto& res : info.buffers) {
        buffers.push_back(res.IsSpecial() ? AmdGpu::Buffer::Null() : res.GetSharp(info));
    }
    stage.image_sharps = arena.AppendArray(images.data(), images.size());
    stage.image_hashes = arena.AppendArray(hashes.data(), hashes.size());
    stage.sampler_sharps = arena.AppendArray(samplers.data(), samplers.size());
    stage.buffer_sharps = arena.AppendArray(buffers.data(), buffers.size());
    stage.num_images = static_cast<u32>(images.size());
    stage.num_samplers = static_cast<u32>(samplers.size());
    stage.num_buffers = static_cast<u32>(buffers.size());
}

/// Rasterizer::BindVertexBuffers' pure part (GraphicsPipeline::GetVertexInputs for the dynamic
/// vertex input path, and the merge of the stream memory into ranges).
void PrepareVertexInputs(const Shader::Info& vs, const Shader::Gcn::FetchShaderData& fetch,
                         const AmdGpu::Regs& regs, PreparedVertexInputs& out, FlatArena& arena) {
    using InstanceIdType = Shader::Gcn::VertexAttribute::InstanceIdType;
    thread_local std::vector<vk::VertexInputAttributeDescription2EXT> attributes;
    thread_local std::vector<vk::VertexInputBindingDescription2EXT> bindings;
    thread_local std::vector<AmdGpu::Buffer> buffers;
    thread_local std::vector<PreparedVertexInputs::Range> ranges, merged;
    thread_local std::vector<u8> range_index;
    attributes.clear();
    bindings.clear();
    buffers.clear();
    ranges.clear();
    merged.clear();
    range_index.clear();
    for (const auto& attrib : fetch.attributes) {
        const auto step_rate = attrib.GetStepRate();
        const auto buffer = attrib.GetSharp(vs);
        // The V# may come from user data the guest is still writing: an unknown format leaves
        // the inputs to the GPU thread, which reads them once the draw is submitted (the
        // assertion in SurfaceFormat stopped the process here).
        const vk::Format format =
            LiverpoolToVK::TrySurfaceFormat(buffer.GetDataFmt(), buffer.GetNumberFmt());
        if (format == vk::Format::eUndefined &&
            buffer.GetDataFmt() != AmdGpu::DataFormat::FormatInvalid) {
            out.valid = false;
            return;
        }
        attributes.push_back({
            .location = attrib.semantic,
            .binding = attrib.semantic,
            .format = format,
            .offset = 0,
        });
        bindings.push_back({
            .binding = attrib.semantic,
            .stride = buffer.GetStride(),
            .inputRate = step_rate == InstanceIdType::None ? vk::VertexInputRate::eVertex
                                                           : vk::VertexInputRate::eInstance,
            .divisor = step_rate == InstanceIdType::OverStepRate0 ? regs.vgt_instance_step_rate_0
                       : step_rate == InstanceIdType::OverStepRate1
                           ? regs.vgt_instance_step_rate_1
                           : 1u,
        });
        buffers.push_back(buffer);
        if (buffer.base_address != 0 && buffer.GetSize() > 0) {
            ranges.push_back({buffer.base_address, buffer.base_address + buffer.GetSize()});
        }
    }
    std::ranges::sort(ranges, {}, &PreparedVertexInputs::Range::base);
    for (const auto& range : ranges) {
        if (merged.empty() || merged.back().end < range.base) {
            merged.push_back(range);
        } else {
            merged.back().end = std::max(merged.back().end, range.end);
        }
    }
    for (const auto& buffer : buffers) {
        if (buffer.base_address != 0 && buffer.GetSize() > 0) {
            const auto it = std::ranges::find_if(merged, [&](const auto& range) {
                return buffer.base_address >= range.base && buffer.base_address < range.end;
            });
            range_index.push_back(static_cast<u8>(it - merged.begin()));
        }
    }
    out.attributes = arena.AppendArray(attributes.data(), attributes.size());
    out.bindings = arena.AppendArray(bindings.data(), bindings.size());
    out.buffers = arena.AppendArray(buffers.data(), buffers.size());
    out.range_index = arena.AppendArray(range_index.data(), range_index.size());
    out.ranges = arena.AppendArray(merged.data(), merged.size());
    out.count = static_cast<u32>(attributes.size());
    out.num_ranges = static_cast<u32>(merged.size());
    out.buffers_hash =
        buffers.empty() ? 0 : XXH3_64bits(buffers.data(), buffers.size() * sizeof(AmdGpu::Buffer));
    out.valid = true;
}

} // namespace

DrawPreparation::DrawPreparation(PipelineCache& pipeline_cache_)
    : pipeline_cache{pipeline_cache_} {
    worker_count = DefaultWorkerCount();
    if (worker_count) {
        scanner = std::jthread([this](std::stop_token stop) { ScannerLoop(stop); });
    }
    for (u32 i = 0; i < worker_count; ++i) {
        workers.emplace_back([this, i](std::stop_token stop) { WorkerLoop(stop, i); });
    }
    std::printf("GPU: draw preparation workers: %u (+1 scanner, %u hardware threads)\n",
                worker_count, OrbisThreads::Available());
}

DrawPreparation::~DrawPreparation() {
    for (auto& worker : workers) {
        worker.request_stop();
    }
    if (scanner.joinable()) {
        scanner.request_stop();
    }
    cv.notify_all();
    workers.clear();
    scanner = {};
}

namespace {
/// ORBIS_PREP_POOL: finished submissions with their buffers, for Build.
/// orbisport (2026-11-11): a byte budget for the whole pool instead of per-submission caps (1 MiB
/// of commands, 2,048 draws). inFamous has command buffers with thousands of draws: those were
/// never kept, so every frame freed and allocated (and zeroed) several MiB of prepared-draw
/// arrays (ZwFreeVirtualMemory ~1.6% of the GPU command thread). Build takes the best fit.
struct SubmissionPool {
    static constexpr size_t MaxSpare = 256;
    static constexpr u64 MaxBytes = 192ull << 20;
    std::mutex mutex;
    std::vector<DrawPreparation::Submission*> spare;
    u64 bytes = 0;
};

u64 KeptBytes(const DrawPreparation::Submission& submission) {
    return submission.commands.capacity() * sizeof(u32) +
           u64(submission.draws_capacity) * sizeof(PreparedDraw);
}

SubmissionPool& Submissions() {
    static SubmissionPool* const pool = [] {
        auto* created = new SubmissionPool;
        created->spare.reserve(SubmissionPool::MaxSpare);
        return created;
    }();
    return *pool;
}

/// The deleter of pooled submissions: on whichever thread drops the last reference, so no
/// thread reads the submission any more (the recording thread keeps its own: KeepCurrent).
void RecycleSubmission(DrawPreparation::Submission* submission) {
    {
        auto& chunks = Chunks();
        std::scoped_lock lk{chunks.mutex};
        for (auto& chunk : submission->flat_chunks) {
            if (chunks.spare.size() >= ChunkPool::MaxSpare) {
                break;
            }
            chunks.spare.push_back(std::move(chunk));
        }
    }
    submission->flat_chunks.clear(); // what the pool did not take is freed here
    submission->flat_big_chunks.clear();
    {
        auto& pool = Submissions();
        const u64 kept = KeptBytes(*submission);
        std::scoped_lock lk{pool.mutex};
        if (pool.spare.size() < SubmissionPool::MaxSpare &&
            pool.bytes + kept <= SubmissionPool::MaxBytes) {
            pool.spare.push_back(submission);
            pool.bytes += kept;
            return;
        }
    }
    delete submission;
}
} // namespace

std::shared_ptr<DrawPreparation::Submission> DrawPreparation::Build(
    std::span<const u32> commands) {
    if (!Enabled()) {
        return {};
    }
    if (PrepPoolEnabled()) {
        u32 num_draws = 0;
        ForEachPacket(commands, [&](const AmdGpu::PM4Header* header) {
            num_draws += IsDirectDraw(header->type3.opcode);
        });
        Submission* reused = nullptr;
        {
            // Best fit: the smallest spare whose draw array is large enough, else the smallest
            // of all (its array is replaced below), so the large arrays stay for large buffers.
            auto& pool = Submissions();
            std::scoped_lock lk{pool.mutex};
            size_t pick = pool.spare.size(), smallest = pool.spare.size();
            for (size_t i = 0; i < pool.spare.size(); ++i) {
                const u32 capacity = pool.spare[i]->draws_capacity;
                if (smallest == pool.spare.size() ||
                    capacity < pool.spare[smallest]->draws_capacity) {
                    smallest = i;
                }
                if (capacity >= num_draws &&
                    (pick == pool.spare.size() || capacity < pool.spare[pick]->draws_capacity)) {
                    pick = i;
                }
            }
            if (pick == pool.spare.size()) {
                pick = smallest;
            }
            if (pick != pool.spare.size()) {
                reused = pool.spare[pick];
                pool.spare[pick] = pool.spare.back();
                pool.spare.pop_back();
                pool.bytes -= KeptBytes(*reused);
            }
        }
        Submission* submission = reused ? reused : new Submission;
        submission->seq = 0;
        submission->commands.assign(commands.begin(), commands.end());
        submission->num_draws = num_draws;
        if (submission->draws_capacity < submission->num_draws) {
            submission->draws = std::make_unique<PreparedDraw[]>(submission->num_draws);
            submission->draws_capacity = submission->num_draws;
        } else {
            // orbisport (2026-11-11): only the state goes back to Pending. Every other field is
            // written by the worker before it stores Ready, and read only after Ready was seen
            // (TryPreparedPipeline). Value-initializing ~1 KiB per draw again was ~12 MiB of
            // zeroing a frame on the game's submit thread in inFamous.
            for (u32 i = 0; i < submission->num_draws; ++i) {
                submission->draws[i].state.store(PreparedDraw::Pending, std::memory_order_relaxed);
            }
        }
        submission->gpu_draw.store(0, std::memory_order_relaxed);
        submission->start_checksum = submission->end_checksum = 0;
        submission->delta.reset = false;
        submission->delta.blocks.clear();
        submission->delta.words.clear();
        submission->scanned.store(false, std::memory_order_relaxed);
        submission->claimed.store(false, std::memory_order_relaxed);
        submission->gpu_done.store(false, std::memory_order_relaxed);
        return std::shared_ptr<Submission>(submission, &RecycleSubmission);
    }
    auto submission = std::make_shared<Submission>();
    submission->commands.assign(commands.begin(), commands.end());
    ForEachPacket(submission->commands, [&](const AmdGpu::PM4Header* header) {
        submission->num_draws += IsDirectDraw(header->type3.opcode);
    });
    submission->draws = std::make_unique<PreparedDraw[]>(submission->num_draws);
    return submission;
}

void DrawPreparation::Enqueue(u64 seq, std::shared_ptr<Submission> submission) {
    if (!submission) {
        return;
    }
    submission->seq = seq;
    {
        std::scoped_lock lk{mutex};
        submissions.push_back(std::move(submission));
    }
    cv.notify_all();
}

void DrawPreparation::BeginSubmission(u64 seq, const AmdGpu::Regs& regs, u64 reg_checksum) {
    current_draw = 0;
    current.reset();
    if (!Enabled()) {
        return;
    }
    gpu_seq.store(seq, std::memory_order_release);
    std::scoped_lock lk{mutex};
    if (!baseline_ready) {
        initial_regs = std::make_unique<AmdGpu::Regs>(regs);
        tail_regs = std::make_unique<AmdGpu::Regs>(regs);
        initial_checksum = tail_checksum = reg_checksum;
        baseline_seq = tail_seq = seq;
        baseline_ready = true;
        cv.notify_all();
    }
    // Idle helpers can starve on a busy CPU. Rather than queueing without bound, restart
    // them from the GPU thread's own state (one register copy) once the scanner lags.
    constexpr u64 MaxScanLag = 64;
    if (!submissions.empty() && seq > tail_seq + MaxScanLag &&
        submissions.front()->seq < seq && !submissions.front()->scanned.load()) {
        *tail_regs = regs;
        tail_seq = seq;
        tail_checksum = reg_checksum;
        while (!submissions.empty() && submissions.front()->seq < seq) {
            submissions.pop_front();
        }
        ++rebases;
        cv.notify_all();
    }
    if (!submissions.empty() && seq >= submissions.front()->seq &&
        seq - submissions.front()->seq < submissions.size()) {
        current = submissions[seq - submissions.front()->seq];
    }
}

void DrawPreparation::EndSubmission() {
    if (current) {
        current->gpu_done.store(true, std::memory_order_release);
        current.reset();
    }
    if (Enabled()) {
        Collect();
    }
}

const PreparedDraw* DrawPreparation::NextDraw() {
    if (!current || current_draw >= current->num_draws) {
        return nullptr;
    }
    const PreparedDraw* draw = &current->draws[current_draw++];
    if ((current_draw & 15) == 0) {
        current->gpu_draw.store(current_draw, std::memory_order_relaxed);
    }
    if (OrbisToggle::Disabled(OrbisToggle::DrawPreparation)) {
        return nullptr;
    }
    return draw;
}

void DrawPreparation::Collect() {
    std::scoped_lock lk{mutex};
    while (!submissions.empty()) {
        const auto& front = submissions.front();
        if (!baseline_ready || !front->gpu_done.load(std::memory_order_acquire)) {
            break;
        }
        if (front->seq >= baseline_seq) {
            // Its delta moves the restart state to the start of the next buffer.
            if (!front->scanned.load(std::memory_order_acquire)) {
                break;
            }
            front->delta.Apply(*tail_regs);
            tail_seq = front->seq + 1;
            tail_checksum = front->end_checksum;
        }
        submissions.pop_front();
    }
}

void DrawPreparation::ScannerLoop(std::stop_token stop) {
    Common::SetCurrentThreadName("spartanport:DrawScan");
    SetHelperPriority();
    std::unique_ptr<AmdGpu::Regs> regs;
    u64 checksum = 0;
    u64 next_seq = 0;
    {
        std::unique_lock lk{mutex};
        cv.wait(lk, stop, [&] { return baseline_ready; });
        if (stop.stop_requested()) {
            return;
        }
        regs = std::make_unique<AmdGpu::Regs>(*initial_regs);
        checksum = initial_checksum;
        next_seq = baseline_seq;
    }
    AmdGpu::RegDirty dirty;
    while (!stop.stop_requested()) {
        std::shared_ptr<Submission> submission;
        {
            std::unique_lock lk{mutex};
            cv.wait(lk, stop, [&] {
                return next_seq < tail_seq ||
                       (!submissions.empty() && submissions.back()->seq >= next_seq);
            });
            if (stop.stop_requested()) {
                return;
            }
            if (next_seq < tail_seq) {
                // Rebased by the GPU thread: continue from its state.
                *regs = *tail_regs;
                checksum = tail_checksum;
                next_seq = tail_seq;
                continue;
            }
            // Unscanned buffers are only collected by a rebase, so `next_seq` is still queued.
            submission = submissions[next_seq - submissions.front()->seq];
        }
        submission->start_checksum = checksum;
        dirty.Clear();
        ForEachPacket(submission->commands, [&](const AmdGpu::PM4Header* header) {
            AmdGpu::Liverpool::ApplyGraphicsRegisterPacket(*regs, header, checksum, &dirty);
        });
        submission->delta.Capture(*regs, dirty);
        submission->end_checksum = checksum;
        {
            std::scoped_lock lk{mutex};
            submission->scanned.store(true, std::memory_order_release);
        }
        ++next_seq;
        cv.notify_all();
    }
}

void DrawPreparation::WorkerLoop(std::stop_token stop, u32 index) {
    Common::SetCurrentThreadName(("spartanport:DrawPrep" + std::to_string(index)).c_str());
    SetHelperPriority();
    auto regs = std::make_unique<AmdGpu::Regs>();
    constexpr u64 NoPosition = ~0ull;
    u64 position = NoPosition; ///< `regs` holds the state at the start of this buffer
    PipelineSelection sel{};
    sel.regs = regs.get();
    PrepWorker prep_worker{};
    sel.worker = &prep_worker;
    FlatArena arena;
    std::vector<std::shared_ptr<Submission>> path;

    // The nearest scanned buffer the GPU thread has not reached and no worker has claimed.
    const auto claimable = [&]() -> std::shared_ptr<Submission> {
        const u64 gpu = gpu_seq.load(std::memory_order_acquire);
        for (const auto& submission : submissions) {
            if (submission->seq >= gpu && submission->seq >= tail_seq &&
                submission->scanned.load(std::memory_order_acquire) &&
                !submission->claimed.load(std::memory_order_relaxed)) {
                return submission;
            }
        }
        return {};
    };

    while (!stop.stop_requested()) {
        std::shared_ptr<Submission> target;
        {
            std::unique_lock lk{mutex};
            // gpu_seq moves without the lock: keep the candidate the predicate found.
            cv.wait(lk, stop, [&] {
                target = baseline_ready ? claimable() : nullptr;
                return target != nullptr;
            });
            if (stop.stop_requested() || !target) {
                return;
            }
            target->claimed.store(true, std::memory_order_relaxed);
            // Buffers between this worker's state and the target: their deltas. A position
            // already collected (or past the target) restarts from the queue's tail state.
            if (position == NoPosition || position < tail_seq || position > target->seq) {
                *regs = *tail_regs;
                position = tail_seq;
            }
            const u64 front = submissions.front()->seq;
            path.clear();
            for (u64 seq = position; seq < target->seq; ++seq) {
                path.push_back(submissions[seq - front]);
            }
        }
        for (const auto& step : path) {
            step->delta.Apply(*regs);
        }
        path.clear();
        u64 checksum = target->start_checksum;
        u32 ordinal = 0;
        arena = FlatArena{};
        // orbisport (2026-11-11, ORBIS_PREP_LEAP, default on): once the GPU command thread
        // overtook this worker inside the buffer, the worker kept preparing one draw behind it
        // for the rest of the buffer: every remaining draw was "pending" when the GPU thread
        // reached it and the work was wasted. Now draws the GPU thread has passed (or is about
        // to reach: `LeapMargin` draws) are skipped (only their register packets are applied,
        // which the worker does anyway), so it lands in front again. ORBIS_PREP_LEAP=0: off.
        static const bool leap = [] {
            const char* env = std::getenv("ORBIS_PREP_LEAP");
            return !(env && env[0] == '0');
        }();
        constexpr u32 LeapMargin = 48;
        u32 gpu_position = 0;
        ForEachPacket(target->commands, [&](const AmdGpu::PM4Header* header) {
            AmdGpu::Liverpool::ApplyGraphicsRegisterPacket(*regs, header, checksum);
            if (!IsDirectDraw(header->type3.opcode)) {
                return;
            }
            if (leap && (ordinal & 15) == 0) {
                gpu_position = target->gpu_draw.load(std::memory_order_relaxed);
            }
            if (leap && gpu_position != 0 && ordinal < gpu_position + LeapMargin) {
                ++ordinal; // stays Pending: the GPU thread selects it itself
                return;
            }
            // Past the GPU thread the draws are no longer worth preparing.
            if (ordinal < target->num_draws &&
                target->seq >= gpu_seq.load(std::memory_order_acquire)) {
                auto& draw = target->draws[ordinal];
                prep_worker.stages.clear();
                prep_worker.failed = false;
                sel.draw_indirect_params = {};
                if (pipeline_cache.PrepareGraphicsPipeline(sel)) {
                    draw.reg_checksum = checksum;
                    draw.key = sel.graphics_key;
                    draw.num_stages = static_cast<u32>(prep_worker.stages.size());
                    for (u32 i = 0; i < draw.num_stages; ++i) {
                        const auto& stage = prep_worker.stages[i];
                        draw.stages[i] = {
                            .program = stage.program,
                            .hash = stage.hash,
                            .hw_stage = stage.hw_stage,
                            .pgm_base = stage.pgm_base,
                            .flat = arena.Append(*stage.flat),
                            .flat_size = static_cast<u32>(stage.flat->size()),
                        };
                        PrepareResources(prep_worker.infos.at(stage.program), draw.stages[i],
                                         arena);
                    }
                    draw.vertex.valid = false;
                    const auto* vs = sel.infos[static_cast<u32>(Shader::SwStage::Vertex)];
                    if (vs && sel.fetch_shader) {
                        PrepareVertexInputs(*vs, *sel.fetch_shader, *regs, draw.vertex, arena);
                    }
                    draw.state.store(PreparedDraw::Ready, std::memory_order_release);
                } else {
                    draw.state.store(PreparedDraw::Unavailable, std::memory_order_release);
                }
            }
            ++ordinal;
        });
        // The arena's chunks live as long as the submission.
        target->flat_chunks = std::move(arena.chunks);
        target->flat_big_chunks = std::move(arena.big_chunks);
        position = target->seq + 1;
    }
}

void DrawPreparation::Count(u32 reject) {
    const bool was_used = reject == RejectNone;
    ++(was_used ? used : unused);
    ++rejects[reject < RejectCount ? reject : RejectUnavailable];
    if (current) {
        const u32 n = current->num_draws;
        const u32 bucket = n <= 64 ? 0 : n <= 512 ? 1 : n <= 2048 ? 2 : 3;
        ++bucket_draws[bucket];
        bucket_pending[bucket] += reject == RejectPending;
    }
    static const bool stats = std::getenv("ORBIS_FRAME_STATS") != nullptr;
    // The clock is read every 1024 draws: per draw it was 8% of the GPU thread.
    if (!stats || ((used + unused) & 1023) != 0) {
        return;
    }
    static auto window = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (now - window < std::chrono::seconds(5)) {
        return;
    }
    window = now;
    const auto n = [&](u32 r) { return static_cast<unsigned long long>(rejects[r]); };
    std::printf("Draw preparation: %llu prepared pipelines used, %llu not (%u workers, "
                "%llu scanner rebases); not used: pending %llu, unavailable %llu, registers %llu, "
                "program %llu, user data %llu, sharps %llu, no pipeline %llu\n",
                static_cast<unsigned long long>(used), static_cast<unsigned long long>(unused),
                worker_count, static_cast<unsigned long long>(rebases), n(RejectPending),
                n(RejectUnavailable), n(RejectChecksum), n(RejectProgram), n(RejectUserData),
                n(RejectSharps), n(RejectNoPipeline));
    std::printf("Draw preparation by buffer size (direct draws: draws / pending): <=64 %llu / %llu, "
                "<=512 %llu / %llu, <=2048 %llu / %llu, more %llu / %llu\n",
                static_cast<unsigned long long>(bucket_draws[0]),
                static_cast<unsigned long long>(bucket_pending[0]),
                static_cast<unsigned long long>(bucket_draws[1]),
                static_cast<unsigned long long>(bucket_pending[1]),
                static_cast<unsigned long long>(bucket_draws[2]),
                static_cast<unsigned long long>(bucket_pending[2]),
                static_cast<unsigned long long>(bucket_draws[3]),
                static_cast<unsigned long long>(bucket_pending[3]));
    for (u32 i = 0; i < 4; ++i) {
        bucket_draws[i] = bucket_pending[i] = 0;
    }
    used = unused = 0;
    for (auto& r : rejects) {
        r = 0;
    }
}

} // namespace Vulkan
