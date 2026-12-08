// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <functional>
#include <chrono>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <shared_mutex>
#include <variant>
#include <boost/container/static_vector.hpp>
#include <tsl/robin_map.h>
#include "shader_recompiler/profile.h"
#include "shader_recompiler/recompiler.h"
#include "shader_recompiler/specialization.h"
#include "video_core/renderer_vulkan/vk_compute_pipeline.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_resource_pool.h"
#include "video_core/renderer_vulkan/vk_async_compiler.h"

template <>
struct std::hash<vk::ShaderModule> {
    std::size_t operator()(const vk::ShaderModule& module) const noexcept {
        return std::hash<size_t>{}(reinterpret_cast<size_t>((VkShaderModule)module));
    }
};

namespace AmdGpu {
class Liverpool;
}

namespace Serialization {
struct Archive;
}

namespace Shader {
struct Info;
}

namespace Vulkan {

class Instance;
class Scheduler;
class ShaderCache;
struct AsyncShaderCompilation;
struct AsyncGraphicsCompilation;
struct AsyncComputeCompilation;

struct Program {
    struct Module {
        vk::ShaderModule module;
        Shader::StageSpecialization spec;
    };
    static constexpr size_t MaxPermutations = 8;
    using ModuleList = boost::container::small_vector<Module, MaxPermutations>;

    Shader::Info info;
    ModuleList modules{};
    mutable std::atomic<size_t> last_used{0}; ///< spartanport: permutation of previous lookup
    /// spartanport: `info` as translated, for draw-preparation workers (they must not read `info`,
    /// whose user data the GPU thread rewrites every draw). Guarded by programs_mutex.
    std::unique_ptr<Shader::Info> info_template;
    std::shared_ptr<AsyncShaderCompilation> pending;
    bool compilation_failed = false;
    std::vector<Shader::StageSpecialization> failed_permutations;

    Program() = default;
    Program(Shader::HwStage stage, Shader::SwStage l_stage, Shader::ShaderParams params)
        : info{stage, l_stage, params} {}

    void AddPermut(vk::ShaderModule module, Shader::StageSpecialization&& spec) {
        modules.emplace_back(module, std::move(spec));
    }

    void InsertPermut(vk::ShaderModule module, Shader::StageSpecialization&& spec,
                      size_t perm_idx) {
        modules.resize(std::max(modules.size(), perm_idx + 1)); // <-- beware of realloc
        modules[perm_idx] = {module, std::move(spec)};
    }
};

struct DrawIndirectParams {
    u16 vertex_sgpr_offset;
    u32 instance_sgpr_offset;
    bool operator==(const DrawIndirectParams&) const = default;
};

} // namespace Vulkan

namespace AmdGpu {
union Regs;
}

namespace Vulkan {

/// spartanport: state of one graphics/compute pipeline selection. The GPU thread owns one
/// (PipelineCache::sel); draw-preparation workers use their own with their register copies.
struct PipelineSelection {
    const AmdGpu::Regs* regs{};
    std::array<Shader::RuntimeInfo, MaxShaderStages> runtime_infos{};
    std::array<const Shader::Info*, MaxShaderStages> infos{};
    std::array<vk::ShaderModule, MaxShaderStages> modules{};
    std::optional<Shader::Gcn::FetchShaderData> fetch_shader{};
    GraphicsPipelineKey graphics_key{};
    bool motion = false;
    bool compilation_pending = false;
    DrawIndirectParams draw_indirect_params{};
    struct PrepWorker* worker{}; ///< set: read-only selection for a draw-preparation worker
};

/// spartanport: a draw-preparation worker's own program state (see vk_draw_prep.h).
struct PrepWorker {
    struct Stage {
        const Program* program;
        u64 hash;
        Shader::HwStage hw_stage;
        VAddr pgm_base;
        const std::vector<u32>* flat;
    };
    // Node-based: stages keep pointers to these Infos while later stages are inserted.
    std::unordered_map<const Program*, Shader::Info> infos;
    boost::container::static_vector<Stage, MaxShaderStages> stages;
    bool failed = false;
};

struct PreparedDraw;

class PipelineCache {
public:
    explicit PipelineCache(const Instance& instance, Scheduler& scheduler,
                           AmdGpu::Liverpool* liverpool, u32 sparse_page_shift);
    ~PipelineCache();

    /// Loads the pipelines of earlier sessions. spartanport: called by the presenter once the window
    /// can show a loading screen; `progress(done, total)` follows the pipelines read.
    void WarmUp(const std::function<void(u32 done, u32 total)>& progress = {});
    /// spartanport: the same load on low-priority threads while the game runs; the GPU thread takes
    /// the results a few at a time (PumpWarmUp). False when it cannot (zip archive store).
    /// orbisport: `compute_only` builds just the saved compute pipelines (on-demand mode, where
    /// a compute pipeline the game meets first would compile on the GPU thread).
    bool StartBackgroundWarmUp(bool compute_only = false);
    void StartOnDemand();
    void Sync();
    void ReportCompilerStats();
    void InvalidateFastPipeline() {
        last_snapshot.valid = false;
        last_prepared_pipeline = nullptr;
    }

    bool LoadComputePipeline(Serialization::Archive& ar);
    bool LoadGraphicsPipeline(Serialization::Archive& ar);
    bool LoadPipelineStage(Serialization::Archive& ar, size_t stage);

    const GraphicsPipeline* GetGraphicsPipeline(const DrawIndirectParams params = {},
                                                const PreparedDraw* prepared = nullptr);

    /// spartanport: worker side of draw preparation: selects the pipeline key for `sel.regs` without
    /// creating anything. False when a program or permutation does not exist yet.
    bool PrepareGraphicsPipeline(PipelineSelection& sel);

    /// spartanport: GPU-thread side: the pipeline for a prepared draw after checking that registers
    /// and flattened user data match; null to take the regular path.
    const GraphicsPipeline* TryPreparedPipeline(const PreparedDraw& prepared);

    /// spartanport: the prepared draw the last GetGraphicsPipeline used, or null (regular path).
    /// orbisport (diagnostic): why the last TryPreparedPipeline declined (a PreparedReject).
    [[nodiscard]] u32 LastPreparedReject() const noexcept {
        return prepared_reject;
    }
    [[nodiscard]] const PreparedDraw* UsedPrepared() const noexcept {
        return used_prepared;
    }

    const ComputePipeline* GetComputePipeline();

    using Result = std::tuple<const Shader::Info*, vk::ShaderModule,
                              std::optional<Shader::Gcn::FetchShaderData>, u64>;
    Result GetProgram(PipelineSelection& sel, Shader::HwStage stage, Shader::SwStage l_stage,
                      const Shader::ShaderParams& params, Shader::Backend::Bindings& binding);

    std::optional<vk::ShaderModule> ReplaceShader(vk::ShaderModule module,
                                                  std::span<const u32> spv_code);

    static std::string GetShaderName(Shader::HwStage stage, u64 hash,
                                     std::optional<size_t> perm = {});

    auto& GetProfile() const {
        return profile;
    }

    [[nodiscard]] size_t CompileThreadCount() const noexcept {
        return compiler ? compiler->WorkerCount() : 0;
    }
    [[nodiscard]] size_t CaptureThreadCount() const noexcept {
        return capture_compiler ? capture_compiler->WorkerCount() : 0;
    }

private:
    bool QueueShader(Program& program, Shader::HwStage stage, Shader::SwStage l_stage,
                     const Shader::ShaderParams& params, Shader::RuntimeInfo runtime_info,
                     Shader::Backend::Bindings binding, size_t permutation, bool initial,
                     std::optional<Shader::StageSpecialization> specialization = {});
    void PublishShaders(bool wait = false);
    void PublishGraphics(bool wait = false);
    void PublishCompute(bool wait = false);
    void FinishCompilations();
    void SeedWorkerCaches();
    bool CheckCacheProfile();
    struct BackgroundWarmup;
    struct WarmStage;
    void ReadWarmEntry(BackgroundWarmup& warm, std::vector<u8>&& data);
    bool MergeWarmStage(WarmStage& stage);
    void PumpWarmUp();
    void StopWarmUp();
    bool AsyncCompilation() const;
    const GraphicsPipeline* GetGraphicsPipelineImpl(const DrawIndirectParams params,
                                                    const PreparedDraw* prepared);
    /// orbisport: ORBIS_ASYNC_COMPUTE=1, new compute pipelines are built on the compiler threads
    /// and their dispatches skipped until ready (like graphics draws).
    bool AsyncComputeEnabled() const;
    bool AsyncComputeCompileEnabled() const;
    bool RefreshGraphicsKey(PipelineSelection& sel);
    bool RefreshGraphicsStages(PipelineSelection& sel);
    bool RefreshComputeKey();

    void DumpShader(std::span<const u32> code, u64 hash, Shader::HwStage stage, size_t perm_idx,
                    std::string_view ext);
    std::optional<std::vector<u32>> GetShaderPatch(u64 hash, Shader::HwStage stage, size_t perm_idx,
                                                   std::string_view ext);
    vk::ShaderModule CompileModule(Shader::Info& info, Shader::RuntimeInfo& runtime_info,
                                   const std::span<const u32>& code, size_t perm_idx,
                                   Shader::Backend::Bindings& binding);
    const Shader::RuntimeInfo& BuildRuntimeInfo(PipelineSelection& sel, Shader::HwStage stage,
                                                Shader::SwStage l_stage);

    [[nodiscard]] bool IsPipelineCacheDirty() const {
        return num_new_pipelines > 0;
    }

private:
    const Instance& instance;
    Scheduler& scheduler;
    AmdGpu::Liverpool* liverpool;
    DescriptorHeap desc_heap;
    vk::UniquePipelineCache pipeline_cache;
    vk::UniquePipelineLayout pipeline_layout;
    Shader::Profile profile{};
    Shader::Pools pools;
    CompilerPool<Shader::Pools> compiler_pools{8};
    std::unique_ptr<AsyncCompiler> compiler, capture_compiler;
    std::vector<vk::UniquePipelineCache> worker_pipeline_caches;
    bool worker_caches_seeded = false;
    /// spartanport: ORBIS_PARALLEL_WARMUP: WarmUp builds the cached pipelines on these threads.
    struct WarmupPool;
    WarmupPool* warmup_pool = nullptr;
    std::mutex warmup_results_mutex;
    std::vector<std::pair<GraphicsPipelineKey, std::unique_ptr<GraphicsPipeline>>> warmup_graphics;
    std::vector<std::pair<ComputePipelineKey, std::unique_ptr<ComputePipeline>>> warmup_compute;
    /// spartanport: StartBackgroundWarmUp state; owned here, deleted by StopWarmUp.
    BackgroundWarmup* background = nullptr;
    /// orbisport (2026-11-09): render/depth targets that already received a draw. The first draw
    /// into a target is never skipped for an async compile (it is compiled synchronously): a
    /// one-time bake (TLOU's light falloff LUT, drawn once at boot) skipped there is lost for good.
    /// ORBIS_SYNC_FIRST_TARGET=0 turns it off.
    std::unordered_set<u64> drawn_targets;
    bool sync_this_draw = false;
    tsl::robin_map<GraphicsPipelineKey, std::shared_ptr<AsyncGraphicsCompilation>> pending_graphics;
    tsl::robin_map<ComputePipelineKey, std::shared_ptr<AsyncComputeCompilation>> pending_compute;
    std::unordered_set<u64> async_compute_failed; ///< compiled on the GPU thread instead
    tsl::robin_map<size_t, std::unique_ptr<Program>> program_cache;
    std::vector<Program*> pending_programs;
    /// spartanport: exclusive for program/permutation insertions, shared for worker lookups.
    std::shared_mutex programs_mutex;
    u64 prepared_hits = 0, prepared_misses = 0;
    u64 prepared_sharp_rejects = 0; ///< orbisport: prepared draws whose image sharps were stale
    /// orbisport (diagnostic): regular selection vs an accepted prepared draw's key.
    void VerifyPreparedKey(const PreparedDraw& prepared, DrawIndirectParams params);
    const PreparedDraw* used_prepared = nullptr;
    u32 prepared_reject = 0; ///< orbisport (diagnostic): PreparedReject of the last TryPreparedPipeline
    tsl::robin_map<ComputePipelineKey, std::unique_ptr<ComputePipeline>> compute_pipelines;
    tsl::robin_map<GraphicsPipelineKey, std::unique_ptr<GraphicsPipeline>> graphics_pipelines;
    GraphicsPipelineKey last_prepared_key{};
    const GraphicsPipeline* last_prepared_pipeline = nullptr;
    PipelineSelection sel{}; ///< GPU thread selection state
    struct SnapshotStage {
        const Program* program = nullptr;
        u64 hash = 0;
        Shader::HwStage hw_stage{};
        VAddr pgm_base = 0;
        std::vector<u32> flat;
        std::vector<AmdGpu::Image> image_sharps;
    };


    struct LastDrawSnapshot {
        bool valid = false;
        DrawIndirectParams indirect_params{};
        GraphicsPipelineKey key{};
        const GraphicsPipeline* pipeline = nullptr;
        u32 num_stages = 0;
        std::array<SnapshotStage, MaxShaderStages> stages{};
    } last_snapshot;

    boost::container::static_vector<SnapshotStage, MaxShaderStages> current_stages;
    const GraphicsPipeline* TrySnapshotFastPath(const DrawIndirectParams params);

    struct ProgramLookupMemo {
        u64 pgm_base = 0;
        u64 hash = 0;
        Program* program = nullptr;
    };
    std::array<ProgramLookupMemo, 8> last_programs{};

    struct NonShaderState {
        struct CB {
            bool valid = false;
            Shader::PsColorBuffer color_buffer{};
            AmdGpu::BlendControl blend_control{};
            vk::ColorComponentFlags write_mask{};
            u8 color_samples = 0;
        };
        std::array<CB, AmdGpu::NUM_COLOR_BUFFERS> cbs{};

        u32 patch_control_points = 0;
        AmdGpu::ColorBufferMask cb_shader_mask{};
        AmdGpu::ColorControl::LogicOp logic_op{};
        u8 depth_samples = 1;
        u8 num_samples = 1;
        AmdGpu::DepthBuffer::ZFormat z_format = AmdGpu::DepthBuffer::ZFormat::Invalid;
        AmdGpu::DepthBuffer::StencilFormat stencil_format = AmdGpu::DepthBuffer::StencilFormat::Invalid;
        u32 depth_clamp_enable : 1 = 0;
        AmdGpu::PrimitiveType prim_type : 5 = AmdGpu::PrimitiveType::None;
        AmdGpu::PolygonMode polygon_mode : 2 = AmdGpu::PolygonMode::Fill;
        AmdGpu::ClipSpace clip_space : 1 = AmdGpu::ClipSpace::ZeroToW;
        AmdGpu::ProvokingVtxLast provoking_vtx_last : 1 = AmdGpu::ProvokingVtxLast::First;
        u32 depth_clip_enable : 1 = 0;

        bool skip_cb_binding = false;
        bool motion_possible_reg = false;
    };
    NonShaderState cached_non_shader{};
    bool cached_non_shader_valid = false;
    void BuildNonShaderState(const AmdGpu::Regs& regs, NonShaderState& state);
    ComputePipelineKey compute_key{};
    u32 num_new_pipelines{}; // new pipelines added to the cache since the game start
    /// spartanport (OrbisToggle::DiskShaders): with on-demand startup, a program missing from
    /// program_cache is first read from the store at its saved permutation indices, instead of
    /// being translated again (pop-in) and rewritten (antivirus scans every file).
    bool disk_shaders = false;
    bool disk_store_untrusted = false; ///< the bit went off live: marker reset to 0
    std::unordered_map<u64, std::vector<u32>> disk_permutations; ///< pgm hash -> saved indices
    std::unordered_set<std::string> disk_pipeline_keys;          ///< "g_0x..."/"c_0x..." saved
    std::unordered_set<VkShaderModule> disk_modules_unused;      ///< loaded, not used yet
    struct DiskShaderStats {
        u64 programs, permutations, matched, compiled, keys_skipped, keys_written, load_ns;
    } disk_stats{}, disk_reported{};
    std::chrono::steady_clock::time_point disk_report{};
    [[nodiscard]] bool DiskShadersActive() const;
    void IndexDiskShaders();
    struct DiskPrefetch;
    DiskPrefetch* disk_prefetch = nullptr; ///< owned; deleted by StopDiskPrefetch
    void StartDiskPrefetch();
    void StopDiskPrefetch();
    struct BinaryConversion;
    BinaryConversion* binary_conversion = nullptr; ///< owned; deleted by StopBinaryConversion
    void StartBinaryConversion();
    void StopBinaryConversion();
    bool LoadDiskProgram(u64 hash);
    /// Index for a new permutation: a slot the store left empty, else the next one.
    [[nodiscard]] size_t NewPermutationIndex(const Program& program) const;
    /// False when this pipeline key is already in the store (nothing to write).
    bool NewPipelineKey(const std::string& name);
    void ReportDiskShaders();
    /// spartanport: shader translations started (async and on the GPU thread), for the corner note.
    u64 compiles_started = 0, compiles_reported = 0;
    u32 pending_reported = 0;
    u32 housekeeping_calls = 0; ///< warm-up pump / disk report throttle counter (every 16th lookup)
    void ReportCompiles();

    // Only if Config::collectShadersForDebug()
    tsl::robin_map<vk::ShaderModule,
                   std::vector<std::variant<GraphicsPipelineKey, ComputePipelineKey>>>
        module_related_pipelines;
};

} // namespace Vulkan
