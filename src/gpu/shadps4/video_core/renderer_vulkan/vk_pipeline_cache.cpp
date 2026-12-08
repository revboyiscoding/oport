// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "driver_mem_probe.h"
#include "common/optimised_pm.h"
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <ranges>
#include <string>
#include <unordered_set>
#include "orbis_overlay.h"
#include "orbis_threads.h"

#include "common/hash.h"
#include "common/thread.h"
#include "common/io_file.h"
#include "common/path_util.h"
#include "core/debug_state.h"
#include "core/emulator_settings.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/recompiler.h"
#include "shader_recompiler/runtime_info.h"
#include "orbis_settings.h"
#include "video_core/amdgpu/liverpool.h"
#include "video_core/buffer_cache/buffer_cache.h"   // orbisport GMM: BufferCache::GmmEnabled
#include "video_core/cache_storage.h"
#include "video_core/renderer_vulkan/liverpool_to_vk.h"
#include "video_core/renderer_vulkan/vk_depth_stencil_state.h"
#include "video_core/renderer_vulkan/motion_history.h"
#include "video_core/renderer_vulkan/vk_draw_prep.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_lighting_test.h"
#include "video_core/renderer_vulkan/vk_pipeline_serialization.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include <exception>

// orbisport (2026-11-15, diagnostic): an uncaught exception (vulkan-hpp, boost static_vector, ...)
// ends in std::terminate -> abort(), and the asynchronous log loses its message: print it first.
static const bool s_orbis_terminate_hook = [] {
    std::set_terminate([] {
        try {
            if (const auto e = std::current_exception()) {
                std::rethrow_exception(e);
            }
            std::printf("FATAL: std::terminate without an active exception\n");
        } catch (const std::exception& ex) {
            std::printf("FATAL: uncaught exception: %s\n", ex.what());
        } catch (...) {
            std::printf("FATAL: uncaught non-standard exception\n");
        }
        std::fflush(stdout);
        std::abort();
    });
    return true;
}();

namespace Vulkan {

// orbisport (2026-11-15, debug): ORBIS_TRACE_CB_SWAP=1: each distinct (path, colour buffer slot,
// render target address, CB_COLOR_INFO.comp_swap, format) once, with the export swizzle derived
// from it (GoT menu grass: red and blue swapped in the G-buffer albedo).
static void TraceCbSwap(s32 cb, const AmdGpu::ColorBuffer& col_buf, const char* path) {
    static const bool trace_swap = [] {
        const char* e = std::getenv("ORBIS_TRACE_CB_SWAP");
        return e && e[0] == '1';
    }();
    if (!trace_swap) {
        return;
    }
    static std::mutex seen_mutex;
    static std::unordered_set<u64> seen;
    const u64 k = col_buf.Address() ^ (u64(col_buf.info.comp_swap) << 60) ^
                  (u64(col_buf.info.format) << 54) ^ (u64(cb) << 50) ^ (u64(path[0]) << 42);
    std::scoped_lock lk{seen_mutex};
    if (seen.size() >= 300 || !seen.insert(k).second) {
        return;
    }
    const auto s = col_buf.Swizzle();
    std::printf("CB swap [%s]: cb %d addr %#llx fmt %u num %u comp_swap %u -> swizzle %u%u%u%u\n",
                path, cb, static_cast<unsigned long long>(col_buf.Address()),
                u32(col_buf.info.format), u32(col_buf.info.number_type), u32(col_buf.info.comp_swap),
                u32(s.r), u32(s.g), u32(s.b), u32(s.a));
    std::fflush(stdout);
}

// orbisport (diagnostic, 2026-10-27): inFamous programs pile up thousands of permutations that all
// compile to identical SPIR-V (c8034cb3: 9,187 permutations, 1 distinct binary): some
// specialization field changes per draw without affecting the shader. Every draw then scans a
// longer list (find_if 36% -> 60% of the GPU thread) and FPS declines until a crash. When a
// program reaches 64/256/1024/4096 permutations, this names the fields that differ from its
// previous one.
static void ReportPermutationGrowth(u64 program_hash, const Shader::StageSpecialization& prev,
                                    const Shader::StageSpecialization& spec, size_t count) {
    if (count != 64 && count != 256 && count != 1024 && count != 4096) {
        return;
    }
    std::string diff;
    char item_hash[96];
    char item[400];
    const auto add = [&](const char* what) {
        if (!diff.empty()) diff += ", ";
        diff += what;
    };
    if (prev.fast_hash != spec.fast_hash) {
        std::snprintf(item_hash, sizeof(item_hash), "fast_hash (%016llx -> %016llx)",
                      (unsigned long long)prev.fast_hash, (unsigned long long)spec.fast_hash);
        add(item_hash);
    }
    if (!prev.Valid()) add("previous spec not Valid() (info null)");
    // the real comparison, both ways (it is asymmetric), and the buffers' own operator==
    std::snprintf(item_hash, sizeof(item_hash), "[operator==: prev==spec %d, spec==prev %d]",
                  int(prev == spec), int(spec == prev));
    add(item_hash);
    for (size_t i = 0; i < std::min(prev.buffers.size(), spec.buffers.size()); ++i) {
        if (!(prev.buffers[i] == spec.buffers[i]) && spec.bitset.test(i)) {
            char b[48];
            std::snprintf(b, sizeof(b), "buffers[%zu] operator== false", i);
            add(b);
        }
    }
    if (prev.vs_attribs != spec.vs_attribs) add("vs_attribs");
    if (prev.runtime_info != spec.runtime_info) {
        // which bytes (Initialize() zeroes the struct, so the bytes are deterministic)
        const auto* a = reinterpret_cast<const u8*>(&prev.runtime_info);
        const auto* b = reinterpret_cast<const u8*>(&spec.runtime_info);
        std::string bytes;
        int shown = 0;
        for (size_t o = 0; o < sizeof(Shader::RuntimeInfo) && shown < 8; ++o) {
            if (a[o] != b[o]) {
                char one[40];
                std::snprintf(one, sizeof(one), " +%zu:%02x->%02x", o, a[o], b[o]);
                bytes += one;
                ++shown;
            }
        }
        std::snprintf(item, sizeof(item),
                      "runtime_info (sw_stage %u; props@%zu sw@%zu hw@%zu size %zu; bytes%s)",
                      (unsigned)spec.runtime_info.sw_stage, offsetof(Shader::RuntimeInfo, props),
                      offsetof(Shader::RuntimeInfo, sw), offsetof(Shader::RuntimeInfo, hw),
                      sizeof(Shader::RuntimeInfo), bytes.c_str());
        add(item);
    }
    if (prev.fetch_shader_data != spec.fetch_shader_data) add("fetch_shader_data");
    if (prev.fmasks != spec.fmasks) add("fmasks");
    if (prev.bitset != spec.bitset) add("bitset");
    if (prev.start.unified != spec.start.unified || prev.start.buffer != spec.start.buffer ||
        prev.start.user_data != spec.start.user_data) {
        add("start");
    }
    if (prev.buffers.size() != spec.buffers.size()) add("buffers.size");
    for (size_t i = 0; i < std::min(prev.buffers.size(), spec.buffers.size()); ++i) {
        const auto& a = prev.buffers[i];
        const auto& b = spec.buffers[i];
        if (a.stride != b.stride || a.is_formatted != b.is_formatted ||
            a.swizzle_enable != b.swizzle_enable || a.data_format != b.data_format ||
            a.num_format != b.num_format) {
            std::snprintf(item, sizeof(item), "buffers[%zu] (stride %u->%u fmt %u/%u->%u/%u swz %u->%u)", i,
                          (unsigned)a.stride, (unsigned)b.stride, (unsigned)a.data_format,
                          (unsigned)a.num_format, (unsigned)b.data_format, (unsigned)b.num_format,
                          (unsigned)a.swizzle_enable, (unsigned)b.swizzle_enable);
            add(item);
        }
    }
    if (prev.images.size() != spec.images.size()) add("images.size");
    for (size_t i = 0; i < std::min(prev.images.size(), spec.images.size()); ++i) {
        if (!(prev.images[i] == spec.images[i])) {
            std::snprintf(item, sizeof(item), "images[%zu] (type %u->%u)", i,
                          (unsigned)prev.images[i].type, (unsigned)spec.images[i].type);
            add(item);
        }
    }
    if (prev.samplers.size() != spec.samplers.size()) add("samplers.size");
    for (size_t i = 0; i < std::min(prev.samplers.size(), spec.samplers.size()); ++i) {
        if (!(prev.samplers[i] == spec.samplers[i])) {
            std::snprintf(item, sizeof(item), "samplers[%zu]", i);
            add(item);
        }
    }
    std::printf("Permutation growth: program %016llx has %zu permutations; new one differs from the "
                "previous in: %s\n",
                (unsigned long long)program_hash, count, diff.empty() ? "(nothing compared)" : diff.c_str());
    std::fflush(stdout);
}

using Shader::HwStage;
using Shader::Output;
using Shader::SwStage;

struct AsyncShaderCompilation {
    AsyncJob<std::shared_ptr<AsyncShaderCompilation>> job;
    Shader::Info info;
    Shader::RuntimeInfo runtime{};
    std::vector<u32> code, user_data, geometry_code, binary;
    std::unique_ptr<Shader::Pools> pools;
    CompilerPool<Shader::Pools>* pool_cache{};
    std::optional<Shader::IR::Program> ir;
    Shader::StageSpecialization spec;
    Shader::Gcn::FetchShaderSnapshot fetch;
    Shader::Backend::Bindings binding;
    vk::Device device;
    vk::ShaderModule module{};
    size_t permutation{};
    bool initial{};
    ~AsyncShaderCompilation() {
        ir.reset();
        if (pools) {
            pool_cache->Recycle(std::move(pools));
        }
        if (module) {
            device.destroyShaderModule(module);
        }
    }
};

struct AsyncGraphicsCompilation {
    AsyncJob<std::shared_ptr<AsyncGraphicsCompilation>> job;
    PipelineSelection selection;
    std::array<std::unique_ptr<Shader::Info>, MaxShaderStages> infos;
    std::array<std::vector<u32>, MaxShaderStages> user_data;
    std::array<Shader::Gcn::FetchShaderSnapshot, MaxShaderStages> fetch;
    std::array<const Shader::Info*, MaxShaderStages> live_infos;
    GraphicsPipeline::SerializationSupport data;
    std::unique_ptr<GraphicsPipeline> pipeline;
    bool failure_logged = false;
};

// orbisport: ORBIS_ASYNC_COMPUTE=1. Only the pipeline is built off the GPU thread (the driver
// compile, 100-150 ms on NVIDIA); the shader stays translated on it. `info` is the program's live
// Info: the pipeline reads only its resource lists, fixed once the program is translated.
struct AsyncComputeCompilation {
    AsyncJob<std::shared_ptr<AsyncComputeCompilation>> job;
    ComputePipelineKey key{};
    const Shader::Info* info = nullptr;
    vk::ShaderModule module{};
    ComputePipeline::SerializationSupport data{};
    std::unique_ptr<ComputePipeline> pipeline;
};

constexpr static auto SpirvVersion1_6 = 0x00010600U;

constexpr static std::array DescriptorHeapSizes = {
    vk::DescriptorPoolSize{vk::DescriptorType::eUniformBuffer, 512},
    vk::DescriptorPoolSize{vk::DescriptorType::eStorageBuffer, 8192},
    vk::DescriptorPoolSize{vk::DescriptorType::eSampledImage, 16384},   // 2026-11-16: lane arrays
    vk::DescriptorPoolSize{vk::DescriptorType::eStorageImage, 1024},
    vk::DescriptorPoolSize{vk::DescriptorType::eSampler, 1024},
};

static u32 MapOutputs(std::span<Shader::OutputMap, 3> outputs, const AmdGpu::VsOutputControl& ctl) {
    u32 num_outputs = 0;

    if (ctl.vs_out_misc_enable) {
        auto& misc_vec = outputs[num_outputs++];
        misc_vec[0] = ctl.use_vtx_point_size ? Output::PointSize : Output::None;
        misc_vec[1] = ctl.use_vtx_edge_flag
                          ? Output::EdgeFlag
                          : (ctl.use_vtx_gs_cut_flag ? Output::GsCutFlag : Output::None);
        misc_vec[2] =
            ctl.use_vtx_kill_flag
                ? Output::KillFlag
                : (ctl.use_vtx_render_target_idx ? Output::RenderTargetIndex : Output::None);
        misc_vec[3] = ctl.use_vtx_viewport_idx ? Output::ViewportIndex : Output::None;
    }

    if (ctl.vs_out_ccdist0_enable) {
        auto& ccdist0 = outputs[num_outputs++];
        ccdist0[0] = ctl.IsClipDistEnabled(0)
                         ? Output::ClipDist0
                         : (ctl.IsCullDistEnabled(0) ? Output::CullDist0 : Output::None);
        ccdist0[1] = ctl.IsClipDistEnabled(1)
                         ? Output::ClipDist1
                         : (ctl.IsCullDistEnabled(1) ? Output::CullDist1 : Output::None);
        ccdist0[2] = ctl.IsClipDistEnabled(2)
                         ? Output::ClipDist2
                         : (ctl.IsCullDistEnabled(2) ? Output::CullDist2 : Output::None);
        ccdist0[3] = ctl.IsClipDistEnabled(3)
                         ? Output::ClipDist3
                         : (ctl.IsCullDistEnabled(3) ? Output::CullDist3 : Output::None);
    }

    if (ctl.vs_out_ccdist1_enable) {
        auto& ccdist1 = outputs[num_outputs++];
        ccdist1[0] = ctl.IsClipDistEnabled(4)
                         ? Output::ClipDist4
                         : (ctl.IsCullDistEnabled(4) ? Output::CullDist4 : Output::None);
        ccdist1[1] = ctl.IsClipDistEnabled(5)
                         ? Output::ClipDist5
                         : (ctl.IsCullDistEnabled(5) ? Output::CullDist5 : Output::None);
        ccdist1[2] = ctl.IsClipDistEnabled(6)
                         ? Output::ClipDist6
                         : (ctl.IsCullDistEnabled(6) ? Output::CullDist6 : Output::None);
        ccdist1[3] = ctl.IsClipDistEnabled(7)
                         ? Output::ClipDist7
                         : (ctl.IsCullDistEnabled(7) ? Output::CullDist7 : Output::None);
    }

    return num_outputs;
}

const Shader::RuntimeInfo& PipelineCache::BuildRuntimeInfo(PipelineSelection& sel, HwStage stage,
                                                             SwStage l_stage) {
    auto& info = sel.runtime_infos[u32(l_stage)];
    const auto& regs = (*sel.regs);
    const auto BuildCommon = [&](const auto& program) {
        info.props.num_user_data = program.settings.num_user_regs;
        info.props.num_input_vgprs = program.settings.vgpr_comp_cnt;
        info.props.num_allocated_vgprs = program.NumVgprs();
        info.props.fp_denorm_mode32 = program.settings.fp_denorm_mode32;
        info.props.fp_denorm_mode16_64 = program.settings.fp_denorm_mode64;
        info.props.fp_round_mode32 = program.settings.fp_round_mode32;
        info.props.fp_round_mode16_64 = program.settings.fp_round_mode64;
    };
    info.Initialize(stage, l_stage);
    switch (stage) {
    case HwStage::Local: {
        BuildCommon(regs.ls_program);
        Shader::TessellationDataConstantBuffer tess_constants{};
        const auto* hull_info = sel.infos[u32(SwStage::TessellationControl)];
        hull_info->ReadTessConstantBuffer(tess_constants);
        info.hw.ls.ls_stride = tess_constants.ls_stride;
        break;
    }
    case HwStage::Hull:
        BuildCommon(regs.hs_program);
        break;
    case HwStage::Export:
        BuildCommon(regs.es_program);
        info.hw.es.vertex_data_size = regs.vgt_esgs_ring_itemsize;
        break;
    case HwStage::Geometry: {
        BuildCommon(regs.gs_program);
        info.hw.gs.num_outputs = MapOutputs(info.hw.gs.outputs, regs.vs_output_control);
        info.hw.gs.output_vertices = regs.vgt_gs_max_vert_out;
        info.hw.gs.num_invocations =
            regs.vgt_gs_instance_cnt.IsEnabled() ? regs.vgt_gs_instance_cnt.count : 1;
        if (regs.stage_enable.Stages() == AmdGpu::ShaderStageEnable::LsHsEsGs) {
            info.hw.gs.in_primitive = [&]() {
                switch (regs.tess_config.topology) {
                case AmdGpu::TessellationTopology::Point:
                    return AmdGpu::PrimitiveType::PointList;
                case AmdGpu::TessellationTopology::Line:
                    return AmdGpu::PrimitiveType::LineList;
                case AmdGpu::TessellationTopology::TriangleCw:
                case AmdGpu::TessellationTopology::TriangleCcw:
                    return AmdGpu::PrimitiveType::TriangleList;
                default:
                    UNREACHABLE();
                }
            }();
        } else {
            info.hw.gs.in_primitive = regs.primitive_type;
        }
        for (u32 stream_id = 0; stream_id < Shader::GsMaxOutputStreams; ++stream_id) {
            info.hw.gs.out_primitive[stream_id] =
                regs.vgt_gs_out_prim_type.GetPrimitiveType(stream_id);
        }
        info.hw.gs.in_vertex_data_size = regs.vgt_esgs_ring_itemsize;
        info.hw.gs.out_vertex_data_size = regs.vgt_gs_vert_itemsize[0];
        info.hw.gs.mode = regs.vgt_gs_mode.mode;
        const auto params_vc = AmdGpu::GetParams(regs.vs_program);
        info.hw.gs.vs_copy = params_vc.code;
        info.hw.gs.vs_copy_hash = params_vc.hash;
        DumpShader(info.hw.gs.vs_copy, info.hw.gs.vs_copy_hash, Shader::HwStage::Vertex, 0,
                   "copy.bin");
        break;
    }
    case HwStage::Vertex: {
        BuildCommon(regs.vs_program);
        info.hw.vs.user_clip_plane_mask = regs.clipper_control.user_clip_plane_enable;
        info.hw.vs.num_outputs = MapOutputs(info.hw.vs.outputs, regs.vs_output_control);
        info.hw.vs.emulate_depth_negative_one_to_one =
            !instance.IsDepthClipControlSupported() &&
            regs.clipper_control.clip_space == AmdGpu::ClipSpace::MinusWToW;
        info.hw.vs.clip_disable = regs.IsClipDisabled();
        info.hw.vs.motion_vectors = sel.motion;
        break;
    }
    case HwStage::Fragment: {
        BuildCommon(regs.ps_program);
        info.hw.fs.en_flags = regs.ps_input_ena;
        info.hw.fs.addr_flags = regs.ps_input_addr;
        info.hw.fs.num_inputs = regs.num_interp;
        info.hw.fs.front_face_all_bits = regs.barycentric_control.front_face_all_bits;
        info.hw.fs.num_samples =
            regs.ps_input_addr.sample_coverage_ena && regs.ps_input_ena.sample_coverage_ena
                ? regs.aa_config.NumSamples()
                : 1;
        info.hw.fs.z_export_format = regs.z_export_format;
        info.hw.fs.motion_vectors = sel.motion;
        u8 stencil_ref_export_enable = regs.depth_shader_control.stencil_op_val_export_enable |
                                       regs.depth_shader_control.stencil_test_val_export_enable;
        info.hw.fs.mrtz_mask = regs.depth_shader_control.z_export_enable |
                               (stencil_ref_export_enable << 1) |
                               (regs.depth_shader_control.mask_export_enable << 2) |
                               (regs.depth_shader_control.coverage_to_mask_enable << 3);
        const auto& cb0_blend = regs.blend_control[0];
        if (cb0_blend.enable) {
            info.hw.fs.dual_source_blending =
                LiverpoolToVK::IsDualSourceBlendFactor(cb0_blend.color_dst_factor) ||
                LiverpoolToVK::IsDualSourceBlendFactor(cb0_blend.color_src_factor);
            if (cb0_blend.separate_alpha_blend) {
                info.hw.fs.dual_source_blending |=
                    LiverpoolToVK::IsDualSourceBlendFactor(cb0_blend.alpha_dst_factor) ||
                    LiverpoolToVK::IsDualSourceBlendFactor(cb0_blend.alpha_src_factor);
            }
        } else {
            info.hw.fs.dual_source_blending = false;
        }
        const auto& ps_inputs = regs.ps_inputs;
        for (u32 i = 0; i < regs.num_interp; i++) {
            info.hw.fs.inputs[i] = {
                .param_index = u8(ps_inputs[i].input_offset),
                .is_default = bool(ps_inputs[i].use_default),
                .is_flat = bool(ps_inputs[i].flat_shade),
                .default_value = u8(ps_inputs[i].default_value),
            };
        }
        for (u32 i = 0; i < Shader::MaxColorBuffers; i++) {
            info.hw.fs.color_buffers[i] = sel.graphics_key.color_buffers[i];
        }
        // Lowered user clip planes ride the same emulation path as guest-exported distances, so
        // the fragment side arms whenever the hardware vertex stage lowers them, keeping its input
        // locations in sync with the shifted vertex outputs.
        const bool lowers_user_clip_planes =
            regs.clipper_control.user_clip_plane_enable &&
            !regs.stage_enable.IsStageEnabled(static_cast<u32>(HwStage::Geometry));
        info.hw.fs.clip_distance_emulation =
            ((regs.vs_output_control.clip_distance_enable &&
              !regs.stage_enable.IsStageEnabled(static_cast<u32>(HwStage::Local))) ||
             lowers_user_clip_planes) &&
            profile.needs_clip_distance_emulation;
        break;
    }
    case HwStage::Compute: {
        const auto& cs_pgm = liverpool->GetCsRegs();
        info.props.num_user_data = cs_pgm.settings.num_user_regs;
        info.props.num_allocated_vgprs = cs_pgm.settings.num_vgprs * 4;
        info.props.fp_denorm_mode32 = cs_pgm.settings.fp_denorm_mode32;
        info.props.fp_denorm_mode16_64 = cs_pgm.settings.fp_denorm_mode64;
        info.props.fp_round_mode32 = cs_pgm.settings.fp_round_mode32;
        info.props.fp_round_mode16_64 = cs_pgm.settings.fp_round_mode64;
        info.hw.cs.workgroup_size = {cs_pgm.num_thread_x.full, cs_pgm.num_thread_y.full,
                                     cs_pgm.num_thread_z.full};
        info.hw.cs.tgid_enable = {cs_pgm.IsTgidEnabled(0), cs_pgm.IsTgidEnabled(1),
                                  cs_pgm.IsTgidEnabled(2)};
        info.hw.cs.shared_memory_size = cs_pgm.SharedMemSize();
        break;
    }
    default:
        break;
    }
    switch (l_stage) {
    case SwStage::Vertex:
        info.sw.vs.step_rate_0 = regs.vgt_instance_step_rate_0;
        info.sw.vs.step_rate_1 = regs.vgt_instance_step_rate_1;
        info.sw.vs.vertex_sgpr_offset = sel.draw_indirect_params.vertex_sgpr_offset;
        info.sw.vs.instance_sgpr_offset = sel.draw_indirect_params.instance_sgpr_offset;
        info.sw.vs.tess_emulated_primitive =
            regs.primitive_type == AmdGpu::PrimitiveType::RectList ||
            regs.primitive_type == AmdGpu::PrimitiveType::QuadList;
        break;
    case SwStage::TessellationControl: {
        info.sw.tcs.num_input_control_points = regs.ls_hs_config.hs_input_control_points;
        info.sw.tcs.num_threads = regs.ls_hs_config.hs_output_control_points;
        info.sw.tcs.tess_type = regs.tess_config.type;
        info.sw.tcs.offchip_lds_enable = regs.hs_program.settings.oc_lds_en;
        break;
    }
    case SwStage::TessellationEval: {
        info.sw.tes.tess_type = regs.tess_config.type;
        info.sw.tes.tess_topology = regs.tess_config.topology;
        info.sw.tes.tess_partitioning = regs.tess_config.partitioning;
        break;
    }
    default:
        break;
    }
    return info;
}

PipelineCache::PipelineCache(const Instance& instance_, Scheduler& scheduler_,
                             AmdGpu::Liverpool* liverpool_, u32 sparse_page_shift)
    : instance{instance_}, scheduler{scheduler_}, liverpool{liverpool_},
      desc_heap{instance, scheduler.GetWorkSemaphore(), DescriptorHeapSizes} {
    sel.regs = &liverpool->regs;
    const auto& vk12_props = instance.GetVk12Properties();
    profile = Shader::Profile{
        .max_viewport_width = instance.GetMaxViewportWidth(),
        .max_viewport_height = instance.GetMaxViewportHeight(),
        .max_shared_memory_size = instance.MaxComputeSharedMemorySize(),
        .supported_spirv = SpirvVersion1_6,
        .subgroup_size = instance.SubgroupSize(),
        .sparse_page_shift = sparse_page_shift,
        .dma_access_tracking = VideoCore::BufferCache::GmmEnabled(),
        .support_int8 = instance.IsShaderInt8Supported(),
        .support_int16 = instance.IsShaderInt16Supported(),
        .support_int64 = instance.IsShaderInt64Supported(),
        .support_float16 = instance.IsShaderFloat16Supported(),
        .support_float64 = instance.IsShaderFloat64Supported(),
        .supports_denorm_behavior_independence =
            vk12_props.denormBehaviorIndependence != vk::ShaderFloatControlsIndependence::eNone,
        .supports_rounding_mode_independence =
            vk12_props.roundingModeIndependence != vk::ShaderFloatControlsIndependence::eNone,
        .support_fp16_denorm_preserve = bool(vk12_props.shaderDenormPreserveFloat16),
        .support_fp16_denorm_flush = bool(vk12_props.shaderDenormFlushToZeroFloat16),
        .support_fp16_round_to_zero = bool(vk12_props.shaderRoundingModeRTZFloat16),
        .support_fp32_denorm_preserve = bool(vk12_props.shaderDenormPreserveFloat32),
        .support_fp32_denorm_flush = bool(vk12_props.shaderDenormFlushToZeroFloat32),
        .support_fp32_round_to_zero = bool(vk12_props.shaderRoundingModeRTZFloat32),
        .support_fp64_denorm_preserve = bool(vk12_props.shaderDenormPreserveFloat64),
        .support_fp64_denorm_flush = bool(vk12_props.shaderDenormFlushToZeroFloat64),
        .support_fp64_round_to_zero = bool(vk12_props.shaderRoundingModeRTZFloat64),
        .support_fp16_signed_zero_inf_nan_preserve =
            bool(vk12_props.shaderSignedZeroInfNanPreserveFloat16),
        .support_fp32_signed_zero_inf_nan_preserve =
            bool(vk12_props.shaderSignedZeroInfNanPreserveFloat32),
        .support_fp64_signed_zero_inf_nan_preserve =
            bool(vk12_props.shaderSignedZeroInfNanPreserveFloat64),
        .supports_image_load_store_lod = instance_.IsImageLoadStoreLodSupported(),
        .supports_native_cube_calc = instance_.IsAmdGcnShaderSupported(),
        .supports_trinary_minmax = instance_.IsAmdShaderTrinaryMinMaxSupported(),
        .supports_buffer_fp32_atomic_min_max =
            instance_.IsShaderAtomicFloatBuffer32MinMaxSupported(),
        .supports_image_fp32_atomic_min_max = instance_.IsShaderAtomicFloatImage32MinMaxSupported(),
        .supports_buffer_int64_atomics = instance_.IsBufferInt64AtomicsSupported(),
        .supports_shared_int64_atomics = instance_.IsSharedInt64AtomicsSupported(),
        .supports_workgroup_explicit_memory_layout =
            instance_.IsWorkgroupMemoryExplicitLayoutSupported(),
        .supports_amd_shader_explicit_vertex_parameter =
            instance_.IsAmdShaderExplicitVertexParameterSupported(),
        .supports_fragment_shader_barycentric = instance_.IsFragmentShaderBarycentricSupported(),
        .supports_shader_subgroup_clock = instance_.IsShaderSubgroupClockSupported(),
        .needs_manual_interpolation = instance.IsFragmentShaderBarycentricSupported() &&
                                      instance.GetDriverID() == vk::DriverId::eNvidiaProprietary,
        // spartanport: older NVIDIA (Pascal) has no barycentrics; ORBIS_INTERP_INT_FIX=0/1 overrides.
        .needs_integer_interpolation_fix = [&] {
            if (const char* env = std::getenv("ORBIS_INTERP_INT_FIX")) {
                return env[0] == '1';
            }
            return !instance.IsFragmentShaderBarycentricSupported() &&
                   instance.GetDriverID() == vk::DriverId::eNvidiaProprietary;
        }(),
        .needs_lds_barriers = instance.GetDriverID() == vk::DriverId::eNvidiaProprietary ||
                              instance.GetDriverID() == vk::DriverId::eMesaKosmickrisp,
        .needs_buffer_offsets = instance.StorageMinAlignment() > 4,
        .needs_unorm_fixup = instance.GetDriverID() == vk::DriverId::eMesaKosmickrisp,
        .needs_clip_distance_emulation = instance.GetDriverID() == vk::DriverId::eNvidiaProprietary,
        .supports_shader_stencil_export = instance_.IsShaderStencilExportSupported(),
        .dref_broadcast = LightingTest::Current().dref,
    };

    auto [cache_result, cache] = instance.GetDevice().createPipelineCacheUnique({});
    ASSERT_MSG(cache_result == vk::Result::eSuccess, "Failed to create pipeline cache: {}",
               vk::to_string(cache_result));
    pipeline_cache = std::move(cache);
    // spartanport: the compiler threads always exist; the in-game menu switches async compilation live
    // (OrbisSettings::async_shaders, ORBIS_ASYNC_SHADERS at start).
    {
        const auto count = std::clamp(OrbisThreads::Available() / 2, 1u, 6u);
        const auto capture_count = std::min(2u, std::max(1u, OrbisThreads::Available() / 4));
        for (unsigned i = 0; i < count; ++i) {
            auto [result, worker_cache] = instance.GetDevice().createPipelineCacheUnique({});
            ASSERT_MSG(result == vk::Result::eSuccess, "Failed to create compiler pipeline cache");
            worker_pipeline_caches.push_back(std::move(worker_cache));
        }
        capture_compiler = std::make_unique<AsyncCompiler>(capture_count, 8, [](unsigned index) {
            Common::SetCurrentThreadName(("spartanport:ShaderCapture" + std::to_string(index)).c_str());
            Common::SetCurrentThreadPriority(Common::ThreadPriority::High);
        });
        compiler = std::make_unique<AsyncCompiler>(count, 64, [](unsigned index) {
            Common::SetCurrentThreadName(("spartanport:ShaderCompile" + std::to_string(index)).c_str());
            Common::SetCurrentThreadPriority(Common::ThreadPriority::Low);
        });
        LOG_INFO(Render_Vulkan, "spartanport: async graphics compilation ready ({} capture, {} compile workers)",
                 capture_count, count);
    }
}

PipelineCache::~PipelineCache() {
    StopWarmUp();
    StopDiskPrefetch();
    StopBinaryConversion();
    FinishCompilations();
}

// spartanport: shader/pipeline compile time on the GPU thread, reported by ORBIS_FRAME_STATS.
std::atomic<u64> g_orbis_compile_ns;
std::atomic<u32> g_orbis_compiles;
std::atomic<u64> g_orbis_capture_ns, g_orbis_async_ns, g_orbis_compile_wait_ns;
std::atomic<u64> g_orbis_snapshot_ns, g_orbis_guest_wait_ns;
std::atomic<u32> g_orbis_pool_reuses;
std::atomic<u32> g_orbis_pending_draws;
namespace {
struct PhaseTimer {
    std::atomic<u64>& counter;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    bool active = true;
    void Stop() {
        if (!active) {
            return;
        }
        counter += u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now() - start).count());
        active = false;
    }
    ~PhaseTimer() { Stop(); }
};
struct CompileTimer {
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~CompileTimer() {
        g_orbis_compile_ns += u64(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now() - start)
                                   .count());
        ++g_orbis_compiles;
    }
};
} // namespace

bool PipelineCache::QueueShader(Program& program, HwStage stage, SwStage l_stage,
                                 const Shader::ShaderParams& params,
                                 Shader::RuntimeInfo runtime_info,
                                 Shader::Backend::Bindings binding, size_t permutation,
                                 bool initial,
                                 std::optional<Shader::StageSpecialization> specialization) {
    if (!compiler->HasCapacity()) {
        return false;
    }
    PhaseTimer snapshot{g_orbis_snapshot_ns};
    auto build = std::make_shared<AsyncShaderCompilation>();
    build->device = instance.GetDevice();
    build->code.assign(params.code.begin(), params.code.end());
    build->user_data.assign(params.user_data.begin(), params.user_data.end());
    build->info = Shader::Info(stage, l_stage, params);
    build->info.user_data = build->user_data;
    build->runtime = runtime_info;
    if (stage == HwStage::Geometry && !runtime_info.hw.gs.vs_copy.empty()) {
        build->geometry_code.assign(runtime_info.hw.gs.vs_copy.begin(), runtime_info.hw.gs.vs_copy.end());
        build->runtime.hw.gs.vs_copy = build->geometry_code;
    }
    build->binding = binding;
    build->permutation = permutation;
    build->initial = initial;
    if (specialization) {
        build->spec = *specialization;
    }
    build->pool_cache = &compiler_pools;
    snapshot.Stop();
    AsyncJob<bool> capture_job;
    if (!capture_job.Start(*capture_compiler, [this, build, binding] {
        PhaseTimer capture{g_orbis_capture_ns};
        auto [pools, reused] = compiler_pools.Acquire();
        build->pools = std::move(pools);
        if (reused) {
            ++g_orbis_pool_reuses;
        }
        // spartanport: the GPU thread waits until all guest reads and specialization are captured.
        // orbisport (2026-10-27): the specialization takes the runtime info as lookups compute it,
        // copied BEFORE translation: translation passes modify build->runtime (on NVIDIA,
        // InjectClipDistanceAttributes adds a fragment input: ++num_inputs), and a spec built
        // from that never equals a lookup's, so every draw of such a shader compiled another
        // identical permutation (inFamous: 9,187 of one program, one distinct SPIR-V; FPS fell
        // from ~30 to ~4 as every lookup scanned the growing list, then the game crashed).
        const Shader::RuntimeInfo lookup_runtime = build->runtime;
        build->ir.emplace(Shader::TranslateProgram(build->code, *build->pools, build->info,
                                                   build->runtime, profile));
        build->spec = Shader::StageSpecialization(build->info, lookup_runtime, profile, binding);
        build->fetch.Capture(build->info);
        return true;
    })) {
        return false;
    }
    {
        PhaseTimer waiting{g_orbis_guest_wait_ns};
        capture_job.Wait();
    }
    if (!capture_job.Poll()) {
        if (initial) {
            program.compilation_failed = true;
        } else {
            specialization->info = &program.info;
            program.failed_permutations.push_back(std::move(*specialization));
        }
        LOG_ERROR(Render_Vulkan, "spartanport: shader {:#x}/{} capture failed: {}", params.hash,
                  permutation, capture_job.Error());
        return false;
    }
    const bool queued = build->job.Start(*compiler, [this, build] {
        PhaseTimer compile{g_orbis_async_ns};
        Shader::Gcn::ScopedFetchShaderSnapshot snapshot{build->fetch};
        auto spv = Shader::Backend::SPIRV::EmitSPIRV(profile, build->runtime, *build->ir,
                                                    build->binding);
        DumpShader(build->code, build->info.pgm_hash, build->info.hw_stage, build->permutation, "bin");
        DumpShader(spv, build->info.pgm_hash, build->info.hw_stage, build->permutation, "spv");
        auto patch = GetShaderPatch(build->info.pgm_hash, build->info.hw_stage,
                                    build->permutation, "spv");
        build->module = CompileSPV(patch && EmulatorSettings.IsPatchShaders() ? *patch : spv,
                                    instance.GetDevice());
        build->binary = std::move(spv);
        build->ir.reset();
        compiler_pools.Recycle(std::move(build->pools));
        return build;
    }, true);
    if (queued) {
        program.pending = std::move(build);
        pending_programs.push_back(&program);
        ++compiles_started;
    }
    return queued;
}

// spartanport: the corner note on shader translations (OrbisOverlay), when anything changed. Runs at
// the start of each lookup, so a compile started by the previous draw shows from the next one.
void PipelineCache::ReportCompiles() {
    const u32 pending = u32(pending_programs.size());
    if (compiles_started == compiles_reported && pending == pending_reported) {
        return;
    }
    OrbisOverlay::NoteShaderCompiles(pending, u32(compiles_started - compiles_reported));
    compiles_reported = compiles_started;
    pending_reported = pending;
}

void PipelineCache::PublishShaders(bool wait) {
    for (size_t i = 0; i < pending_programs.size();) {
        auto* program = pending_programs[i];
        const auto hash = program->info.pgm_hash;
        const auto retire = [&] {
            pending_programs[i] = pending_programs.back();
            pending_programs.pop_back();
        };
        auto build = program->pending;
        if (wait) {
            build->job.Wait();
        }
        auto result = build->job.Poll();
        if (!result) {
            if (build->job.Failed()) {
                if (build->initial) {
                    program->compilation_failed = true;
                } else {
                    build->spec.info = &program->info;
                    program->failed_permutations.push_back(std::move(build->spec));
                }
                program->pending.reset();
                LOG_ERROR(Render_Vulkan, "spartanport: shader {:#x}/{} compilation failed: {}", hash,
                          build->permutation, build->job.Error());
                retire();
            } else {
                ++i;
            }
            continue;
        }
        const auto perm_hash = HashCombine(hash, build->permutation);
        Vulkan::SetObjectName(instance.GetDevice(), build->module,
                             GetShaderName(build->info.hw_stage, hash, build->permutation));
        RegisterShaderBinary(std::move(build->binary), hash, build->permutation);
        {
            std::unique_lock lock{programs_mutex};
            if (build->initial) {
                program->info = std::move(build->info);
                // user_data is refreshed on the next lookup; no pointer into a completed job survives.
                program->info.user_data = {};
                program->info_template = std::make_unique<Shader::Info>(program->info);
            } else {
                // orbisport (2026-11-15): a later permutation's module was compiled from its own
                // translation, but draws bind it with the initial translation's Info. If their
                // resource layouts differ, every binding after the first difference is shifted
                // (GoT's terrain G-buffer VS read unbound slots -> NaN positions). Report it.
                const auto& a = program->info;
                const auto& b = build->info;
                bool same = a.buffers.size() == b.buffers.size() &&
                            a.images.size() == b.images.size() &&
                            a.samplers.size() == b.samplers.size() &&
                            a.srt_info.flattened_bufsize_dw == b.srt_info.flattened_bufsize_dw;
                for (size_t k = 0; same && k < a.images.size(); ++k) {
                    same = a.images[k].array_count == b.images[k].array_count;
                }
                if (!same) {
                    std::printf("Shader layout mismatch: %016llx perm %zu: buffers %zu/%zu, images "
                                "%zu/%zu, samplers %zu/%zu, flatbuf %u/%u dwords (initial/this); "
                                "draws with this permutation are bound with the wrong layout\n",
                                static_cast<unsigned long long>(hash), build->permutation,
                                a.buffers.size(), b.buffers.size(), a.images.size(),
                                b.images.size(), a.samplers.size(), b.samplers.size(),
                                a.srt_info.flattened_bufsize_dw, b.srt_info.flattened_bufsize_dw);
                    for (size_t k = 0; k < std::min(a.images.size(), b.images.size()); ++k) {
                        if (a.images[k].array_count != b.images[k].array_count) {
                            std::printf("   image %zu: array %u / %u\n", k,
                                        a.images[k].array_count, b.images[k].array_count);
                        }
                    }
                    std::fflush(stdout);
                }
            }
            build->spec.info = &program->info;
            RegisterShaderMeta(program->info, build->spec.fetch_shader_data, build->spec,
                               perm_hash, build->permutation);
            if (!program->modules.empty()) {
                ReportPermutationGrowth(program->info.pgm_hash, program->modules.back().spec,
                                        build->spec, program->modules.size() + 1);
            }
            program->InsertPermut(build->module, std::move(build->spec), build->permutation);
            disk_stats.compiled += DiskShadersActive();
            build->module = nullptr;
            program->pending.reset();
        }
        retire();
    }
}

void PipelineCache::PublishGraphics(bool wait) {
    // orbisport (2026-10-30): begin() of the robin map scans the bucket array for the first entry;
    // with nothing pending that scan ran on every draw and dispatch (inFamous city: 2.5% of the
    // GPU thread in `begin < GetGraphicsPipeline`).
    if (pending_graphics.empty()) {
        return;
    }
    for (auto it = pending_graphics.begin(); it != pending_graphics.end();) {
        auto build = it.value();
        if (wait) {
            build->job.Wait();
        }
        auto result = build->job.Poll();
        if (!result) {
            if (build->job.Failed() && !build->failure_logged) {
                LOG_ERROR(Render_Vulkan, "spartanport: pipeline {:#x} compilation failed: {}",
                          std::hash<GraphicsPipelineKey>{}(it.key()), build->job.Error());
                build->failure_logged = true;
            }
            ++it;
            continue;
        }
        const auto key = it.key();
        build->pipeline->PublishStages(build->live_infos);
        const auto hash = std::hash<GraphicsPipelineKey>{}(key);
        if (NewPipelineKey(fmt::format("g_{:#018x}", hash))) {
            RegisterPipelineData(key, hash, build->data);
        }
        graphics_pipelines.emplace(key, std::move(build->pipeline));
        ++num_new_pipelines;
        it = pending_graphics.erase(it);
    }
}

void PipelineCache::FinishCompilations() {
    if (compiler) {
        capture_compiler->Stop();
        compiler->Stop();
        PublishShaders(true);
        PublishGraphics(true);
        PublishCompute(true);
        std::vector<vk::PipelineCache> sources;
        for (const auto& cache : worker_pipeline_caches) {
            sources.push_back(*cache);
        }
        const auto result = instance.GetDevice().mergePipelineCaches(*pipeline_cache, sources);
        if (result != vk::Result::eSuccess) {
            LOG_ERROR(Render_Vulkan, "spartanport: compiler cache merge failed: {}", vk::to_string(result));
        }
    }
}

bool PipelineCache::AsyncCompilation() const {
    return compiler && OrbisSettings::Get().async_shaders.load(std::memory_order_relaxed);
}

bool PipelineCache::AsyncComputeEnabled() const {
    static const bool requested = [] {
        const char* env = std::getenv("ORBIS_ASYNC_COMPUTE");
        const bool on = env && env[0] == '1';
        std::printf("GPU: compute pipelines %s (ORBIS_ASYNC_COMPUTE)\n",
                    on ? "built asynchronously, dispatches skipped until ready"
                       : "built on the GPU thread");
        return on;
    }();
    return requested && AsyncCompilation() && !EmulatorSettings.IsShaderCollect();
}

bool PipelineCache::AsyncComputeCompileEnabled() const {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_ASYNC_COMPUTE_COMPILE");
        // orbisport review 2026-10-31: opt-in. As written the GPU thread starts the job and
        // waits for it at once (no overlap yet), and the pipeline bypasses the usual creation
        // path (disk keys / binary cache). Untested in game.
        const bool on = env && env[0] == '1';
        std::printf("GPU: async compute compile %s (ORBIS_ASYNC_COMPUTE_COMPILE)\n", on ? "on (wait at dispatch)" : "off");
        return on;
    }();
    return enabled && AsyncCompilation() && !EmulatorSettings.IsShaderCollect();
}

void PipelineCache::PublishCompute(bool wait) {
    if (pending_compute.empty()) {
        return;
    }
    for (auto it = pending_compute.begin(); it != pending_compute.end();) {
        auto build = it.value();
        if (wait) {
            build->job.Wait();
        }
        auto result = build->job.Poll();
        if (!result) {
            if (build->job.Failed()) {
                LOG_ERROR(Render_Vulkan, "orbisport: compute pipeline {:#x} failed off the GPU thread: {}",
                          it.key().value, build->job.Error());
                async_compute_failed.insert(it.key().value); // next time on the GPU thread
                it = pending_compute.erase(it);
                continue;
            }
            ++it;
            continue;
        }
        const auto key = it.key();
        if (NewPipelineKey(fmt::format("c_{:#018x}", key.value))) {
            RegisterPipelineData(key, build->data);
        }
        compute_pipelines.emplace(key, std::move(build->pipeline)); // kept if warm-up won
        ++num_new_pipelines;
        it = pending_compute.erase(it);
    }
}

void PipelineCache::SeedWorkerCaches() {
    if (!compiler || worker_caches_seeded) {
        return;
    }
    for (const auto& cache : worker_pipeline_caches) {
        const auto result = instance.GetDevice().mergePipelineCaches(*cache, *pipeline_cache);
        ASSERT_MSG(result == vk::Result::eSuccess, "Failed to seed compiler pipeline cache");
    }
    worker_caches_seeded = true;
}

void PipelineCache::ReportCompilerStats() {
    if (compiler) {
        std::printf("Compiler stats: capture queue %zu, compile queue %zu; queue waits: capture "
                    "%.1f ms, compile %.1f ms; pools retained %zu, reused %u\n",
                    capture_compiler->Depth(), compiler->Depth(),
                    capture_compiler->QueueWaitNs() / 1e6, compiler->QueueWaitNs() / 1e6,
                    compiler_pools.Retained(), g_orbis_pool_reuses.exchange(0));
    }
}

bool PipelineCache::PrepareGraphicsPipeline(PipelineSelection& worker_sel) {
    // Tessellation stages read constant buffers from memory at selection time: not prepared.
    if (worker_sel.regs->stage_enable.hs_en) {
        return false;
    }
    return RefreshGraphicsKey(worker_sel) && !worker_sel.worker->failed;
}

struct StageValidationView {
    const Program* program;
    u64 hash;
    Shader::HwStage hw_stage;
    VAddr pgm_base;
    std::span<const u32> flat;
    std::span<const AmdGpu::Image> image_sharps;
};

PreparedReject ValidateDrawStages(const AmdGpu::Liverpool& liverpool,
                                  std::span<const StageValidationView> stages,
                                  u64& sharp_rejects) {
    const auto& regs = liverpool.regs;
    for (size_t i = 0; i < stages.size(); ++i) {
        const auto& stage = stages[i];
        const auto* pgm = regs.ProgramForStage(static_cast<u32>(stage.hw_stage));
        if (!pgm || !pgm->Address<u32*>()) {
            return RejectProgram;
        }
        const auto params = AmdGpu::GetParams(*pgm);
        if (params.hash != stage.hash) {
            return RejectProgram;
        }
        auto& info = const_cast<Program*>(stage.program)->info;
        info.pgm_base = params.Base();
        info.user_data = params.user_data;
        info.RefreshFlatBuf();
        if (info.pgm_base != stage.pgm_base || info.flattened_ud_buf.size() != stage.flat.size() ||
            std::memcmp(info.flattened_ud_buf.data(), stage.flat.data(),
                        stage.flat.size_bytes()) != 0) {
            return RejectUserData;
        }
        if (stage.image_sharps.size() != info.images.size()) {
            const u64 n = ++sharp_rejects;
            if ((n & (n - 1)) == 0) {
                std::printf("Draw rejected for stale image sharps: %llu (program %016llx, "
                            "count %zu vs %zu)\n",
                            (unsigned long long)n, (unsigned long long)stage.hash,
                            stage.image_sharps.size(), info.images.size());
                std::fflush(stdout);
            }
            return RejectSharps;
        }
        for (size_t j = 0; j < stage.image_sharps.size(); ++j) {
            const auto fresh = info.images[j].GetSharp(info);
            if (std::memcmp(&fresh, &stage.image_sharps[j], sizeof(fresh)) != 0) {
                const u64 n = ++sharp_rejects;
                if ((n & (n - 1)) == 0) {
                    std::printf("Draw rejected for stale image sharps: %llu (program %016llx, "
                                "image %zu of %zu)\n",
                                (unsigned long long)n, (unsigned long long)stage.hash, j,
                                info.images.size());
                    std::fflush(stdout);
                }
                return RejectSharps;
            }
        }
    }
    return RejectNone;
}

const GraphicsPipeline* PipelineCache::TryPreparedPipeline(const PreparedDraw& prepared) {
    const u32 state = prepared.state.load(std::memory_order_acquire);
    if (state != PreparedDraw::Ready) {
        prepared_reject = state == PreparedDraw::Pending ? RejectPending : RejectUnavailable;
        return nullptr;
    }
    std::array<StageValidationView, MaxShaderStages> views;
    for (u32 i = 0; i < prepared.num_stages; ++i) {
        const auto& s = prepared.stages[i];
        views[i] = {s.program, s.hash, s.hw_stage, s.pgm_base,
                    std::span{s.flat, s.flat_size},
                    std::span{s.image_sharps, s.num_images}};
    }
    if (prepared.reg_checksum != liverpool->gfx_reg_checksum) {
        prepared_reject = RejectChecksum;
        return nullptr;
    }
    prepared_reject = ValidateDrawStages(*liverpool,
                                         std::span{views.data(), prepared.num_stages},
                                         prepared_sharp_rejects);
    if (prepared_reject != RejectNone) {
        return nullptr;
    }
    if (last_prepared_pipeline && last_prepared_key == prepared.key) {
        return last_prepared_pipeline;
    }
    const auto it = graphics_pipelines.find(prepared.key);
    if (it == graphics_pipelines.end()) {
        prepared_reject = RejectNoPipeline;
        return nullptr;
    }
    last_prepared_key = prepared.key;
    last_prepared_pipeline = it->second.get();
    return last_prepared_pipeline;
}

namespace {

void ExtractNonShaderKey(const AmdGpu::Regs& regs, u32 mrt_mask, GraphicsPipelineKey& key) {
    const bool db_enabled = GetEffectiveDepthStencilState(regs).needs_attachment;

    key.z_format = db_enabled && regs.depth_buffer.DepthValid()
                       ? regs.depth_buffer.z_info.format
                       : AmdGpu::DepthBuffer::ZFormat::Invalid;
    key.stencil_format = db_enabled && regs.depth_buffer.StencilValid()
                             ? regs.depth_buffer.stencil_info.format
                             : AmdGpu::DepthBuffer::StencilFormat::Invalid;
    key.depth_clamp_enable = !regs.depth_render_override.disable_viewport_clamp;
    key.depth_clip_enable = regs.clipper_control.ZclipEnable();
    key.clip_space = regs.clipper_control.clip_space;
    key.provoking_vtx_last = regs.polygon_control.provoking_vtx_last;
    key.prim_type = regs.primitive_type;
    key.polygon_mode = regs.polygon_control.PolyMode();
    key.patch_control_points =
        regs.stage_enable.hs_en ? regs.ls_hs_config.hs_input_control_points : 0;
    key.logic_op = regs.color_control.rop3;
    key.depth_samples = db_enabled ? regs.depth_buffer.NumSamples() : 1;
    key.num_samples = key.depth_samples;
    key.cb_shader_mask = regs.color_shader_mask;

    const bool skip_cb_binding =
        regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Disable;

    u8 color_samples = 0;
    bool all_color_samples_same = true;
    for (s32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS && !skip_cb_binding; ++cb) {
        if ((mrt_mask & (1u << cb)) == 0) {
            continue;
        }
        const auto& col_buf = regs.color_buffers[cb];
        const u32 target_mask = regs.color_target_mask.GetMask(cb);
        if (!col_buf || !target_mask) {
            continue;
        }

        auto& color_buffer = key.color_buffers[cb];
        color_buffer.data_format = col_buf.GetDataFmt();
        color_buffer.num_format = col_buf.GetNumberFmt();
        color_buffer.num_conversion = col_buf.GetNumberConversion();
        color_buffer.export_format = regs.color_export_format.GetFormat(cb);
        color_buffer.swizzle = col_buf.Swizzle();
        TraceCbSwap(cb, col_buf, "prep");

        if (regs.blend_control[cb].enable && !col_buf.info.blend_bypass) {
            key.blend_controls[cb] = regs.blend_control[cb];
        }

        key.write_masks[cb] =
            vk::ColorComponentFlags{key.color_buffers[cb].swizzle.ApplyMask(target_mask)};

        const u8 prev_color_samples = std::exchange(color_samples, col_buf.NumSamples());
        all_color_samples_same &= prev_color_samples == 0 || color_samples == prev_color_samples;
        key.color_samples[cb] = color_samples;
    }
    if (color_samples > 0 && all_color_samples_same) {
        key.num_samples = color_samples;
    }
}

bool MatchNonShaderKey(const GraphicsPipelineKey& a, const GraphicsPipelineKey& b) {
    if (a.z_format != b.z_format || a.stencil_format != b.stencil_format ||
        a.depth_clamp_enable != b.depth_clamp_enable ||
        a.depth_clip_enable != b.depth_clip_enable || a.clip_space != b.clip_space ||
        a.provoking_vtx_last != b.provoking_vtx_last || a.prim_type != b.prim_type ||
        a.polygon_mode != b.polygon_mode ||
        a.patch_control_points != b.patch_control_points || a.logic_op != b.logic_op ||
        a.depth_samples != b.depth_samples || a.num_samples != b.num_samples ||
        a.cb_shader_mask.raw != b.cb_shader_mask.raw) {
        return false;
    }
    if (a.color_buffers != b.color_buffers || a.blend_controls != b.blend_controls ||
        a.write_masks != b.write_masks || a.color_samples != b.color_samples) {
        return false;
    }
    return true;
}

} // namespace

const GraphicsPipeline* PipelineCache::TrySnapshotFastPath(const DrawIndirectParams params) {
    if (!last_snapshot.valid || sync_this_draw || params != last_snapshot.indirect_params ||
        (sel.regs && sel.regs->stage_enable.hs_en)) {
        return nullptr;
    }
    GraphicsPipelineKey non_shader_key{};
    ExtractNonShaderKey(liverpool->regs, last_snapshot.key.mrt_mask, non_shader_key);
    if (!MatchNonShaderKey(non_shader_key, last_snapshot.key)) {
        return nullptr;
    }
    std::array<StageValidationView, MaxShaderStages> views;
    for (u32 i = 0; i < last_snapshot.num_stages; ++i) {
        const auto& s = last_snapshot.stages[i];
        views[i] = {s.program, s.hash, s.hw_stage, s.pgm_base,
                    s.flat, s.image_sharps};
    }
    u64 dummy_rejects = 0;
    const auto reject = ValidateDrawStages(*liverpool,
                                           std::span{views.data(), last_snapshot.num_stages},
                                           dummy_rejects);
    if (reject != RejectNone) {
        return nullptr;
    }
    return last_snapshot.pipeline;
}

void PipelineCache::VerifyPreparedKey(const PreparedDraw& prepared, const DrawIndirectParams params) {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_VERIFY_PREPARED");
        return env && env[0] == '1';
    }();
    if (!enabled) {
        return;
    }
    static u64 checked = 0, mismatched = 0;
    ++checked;
    sel.draw_indirect_params = params;
    if (!RefreshGraphicsKey(sel)) {
        return; // the regular path would compile or skip: nothing to compare
    }
    if (sel.graphics_key == prepared.key) {
        return;
    }
    if (++mismatched > 20) {
        return;
    }
    std::string stages;
    for (size_t i = 0; i < sel.graphics_key.stage_hashes.size(); ++i) {
        if (sel.graphics_key.stage_hashes[i] != prepared.key.stage_hashes[i]) {
            char item[96];
            std::snprintf(item, sizeof(item), " stage %zu: worker %016llx, regular %016llx;", i,
                          (unsigned long long)prepared.key.stage_hashes[i],
                          (unsigned long long)sel.graphics_key.stage_hashes[i]);
            stages += item;
        }
    }
    std::string bytes;
    const auto* a = reinterpret_cast<const u8*>(&prepared.key);
    const auto* b = reinterpret_cast<const u8*>(&sel.graphics_key);
    int shown = 0;
    for (size_t o = 0; o < sizeof(GraphicsPipelineKey) && shown < 12; ++o) {
        if (a[o] != b[o]) {
            char one[24];
            std::snprintf(one, sizeof(one), " +%zu:%02x/%02x", o, a[o], b[o]);
            bytes += one;
            ++shown;
        }
    }
    std::printf("Prepared key mismatch #%llu (of %llu checked):%s key bytes (worker/regular):%s\n",
                (unsigned long long)mismatched, (unsigned long long)checked,
                stages.empty() ? " stage hashes equal;" : stages.c_str(), bytes.c_str());
    std::fflush(stdout);
}

// orbisport (2026-11-09): the first draw into a render or depth target is compiled synchronously
// instead of being skipped while its pipeline builds in the background. Skipping is harmless for
// draws repeated every frame, but a one-time bake loses its only chance: TLOU draws its light
// falloff LUT (256x8 RGBA16F at 0x1032dc0000) once at boot; skipped, it stayed zero and every
// dynamic light (flashlight, lamps) multiplied by 0. Run 114258 (async shaders off): the LUT is
// GpuModified and the lights work. Targets are keyed by base address; a target counts as drawn
// once a draw into it got a pipeline. ORBIS_SYNC_FIRST_TARGET=0 turns it off (A/B).
namespace {
bool SyncFirstTargetEnabled() {
    static const bool on = [] {
        const char* env = std::getenv("ORBIS_SYNC_FIRST_TARGET");
        return !(env && env[0] == '0');
    }();
    return on;
}

template <typename Out>
void CollectDrawTargets(const AmdGpu::Regs& regs, Out& out) {
    if (regs.color_control.mode != AmdGpu::ColorControl::OperationMode::Disable) {
        for (s32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
            const auto& col_buf = regs.color_buffers[cb];
            if (col_buf && regs.color_target_mask.GetMask(cb)) {
                out.push_back(col_buf.Address());
            }
        }
    }
    if (regs.depth_buffer.DepthWriteValid()) {
        out.push_back(regs.depth_buffer.DepthWriteAddress());
    }
}
bool FastPathEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_PIPELINE_FAST_PATH");
        return env && env[0] != '0';
    }();
    return enabled;
}

bool FastPathVerifyEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_PIPELINE_FAST_VERIFY");
        return env && env[0] == '1';
    }();
    return enabled;
}

bool FastOrVerifyEnabled() {
    return FastPathEnabled() || FastPathVerifyEnabled();
}

bool PermutationMemoVerifyEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_PERMUTATION_MEMO_VERIFY");
        return env && env[0] == '1';
    }();
    return enabled;
}

bool PermutationMemoEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_PERMUTATION_MEMO");
        if (env) {
            return env[0] != '0';
        }
        return true; // default on since 2026-11-10: 0 diffs in inFamous (2 x 240 s) and TLOU (run 005008); verify mode still forces it on
    }();
    return enabled;
}

bool NonShaderVerifyEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_NON_SHADER_KEY_VERIFY");
        return env && env[0] == '1';
    }();
    return enabled;
}

bool NonShaderReuseEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_NON_SHADER_KEY_REUSE");
        if (env) {
            return env[0] != '0';
        }
        return NonShaderVerifyEnabled();
    }();
    return enabled;
}

bool ProgramMemoVerifyEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_PROGRAM_MEMO_VERIFY");
        return env && env[0] == '1';
    }();
    return enabled;
}

bool ProgramMemoEnabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("ORBIS_PROGRAM_MEMO");
        if (env) {
            return env[0] != '0';
        }
        return true; // default on since 2026-11-10: 0 diffs in inFamous (2 x 240 s) and TLOU (run 005008); verify mode still forces it on
    }();
    return enabled;
}



bool StatsEnabled() {
    static const bool enabled = (std::getenv("ORBIS_PIPE_STATS") != nullptr) ||
                                (std::getenv("ORBIS_FRAME_STATS") != nullptr);
    return enabled;
}
} // namespace



const GraphicsPipeline* PipelineCache::GetGraphicsPipeline(const DrawIndirectParams params,
                                                           const PreparedDraw* prepared) {
    boost::container::static_vector<u64, AmdGpu::NUM_COLOR_BUFFERS + 1> targets;
    sync_this_draw = false;
    if (SyncFirstTargetEnabled() && AsyncCompilation() && sel.regs) {
        CollectDrawTargets(*sel.regs, targets);
        for (const u64 t : targets) {
            if (!drawn_targets.contains(t)) {
                sync_this_draw = true;
                break;
            }
        }
    }
    // Cost of the rule (2026-11-09, inFamous showed multi-second compile stalls): time spent in
    // the lookup for draws it forced, and how many of those found no ready pipeline.
    static u64 forced_draws = 0, forced_slow = 0, forced_ns = 0;
    static auto forced_window = std::chrono::steady_clock::now();
    const auto t0 = sync_this_draw ? std::chrono::steady_clock::now()
                                   : std::chrono::steady_clock::time_point{};
    const GraphicsPipeline* pipeline = GetGraphicsPipelineImpl(params, prepared);
    if (sync_this_draw) {
        const u64 ns = static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                            std::chrono::steady_clock::now() - t0)
                                            .count());
        ++forced_draws;
        forced_ns += ns;
        forced_slow += ns > 1'000'000 ? 1 : 0;
    }
    if (forced_draws) {
        const auto now = std::chrono::steady_clock::now();
        if (now - forced_window >= std::chrono::seconds(5)) {
            forced_window = now;
            std::printf("First-target sync (5 s): %llu draws forced, %llu waited over 1 ms, %.1f ms "
                        "in total (ORBIS_SYNC_FIRST_TARGET)\n",
                        static_cast<unsigned long long>(forced_draws),
                        static_cast<unsigned long long>(forced_slow), forced_ns / 1e6);
            std::fflush(stdout);
            forced_draws = forced_slow = forced_ns = 0;
        }
    }
    if (pipeline && !targets.empty()) {
        if (drawn_targets.size() > (1u << 16)) {
            drawn_targets.clear(); // bound the set; worst case a few more synchronous compiles
        }
        for (const u64 t : targets) {
            if (drawn_targets.insert(t).second && sync_this_draw) {
                static u32 logged = 0;
                if (logged < 64) {
                    ++logged;
                    std::printf("Pipeline: first draw into target %#llx: never skipped, compiled "
                                "synchronously if needed (ORBIS_SYNC_FIRST_TARGET)\n",
                                static_cast<unsigned long long>(t));
                }
            }
        }
    }
    sync_this_draw = false;
    return pipeline;
}

const GraphicsPipeline* PipelineCache::GetGraphicsPipelineImpl(const DrawIndirectParams params,
                                                               const PreparedDraw* prepared) {
    static u64 stat_total_draws = 0, stat_prep_used = 0, stat_fallback_draws = 0;
    static u64 stat_fast_hits = 0, stat_fast_mismatches = 0;
    static u64 stat_refresh_ns = 0, stat_refresh_calls = 0;

    const bool fast_enabled = FastPathEnabled();
    const bool verify_enabled = FastPathVerifyEnabled();
    const bool stats_enabled = StatsEnabled() || verify_enabled;

    if (stats_enabled) {
        ++stat_total_draws;
    }

    if (fast_enabled && !verify_enabled) {
        if (const auto* fast_pipe = TrySnapshotFastPath(params)) {
            if (stats_enabled) ++stat_fast_hits;
            used_prepared = nullptr;
            return fast_pipe;
        }
    }

    const GraphicsPipeline* candidate = verify_enabled ? TrySnapshotFastPath(params) : nullptr;
    const GraphicsPipelineKey candidate_key = last_snapshot.key;

    SeedWorkerCaches();
    PublishShaders();
    PublishGraphics();
    // With ORBIS_OPTIMISED_PM=1, the warm-up pump and the 5 s disk-shader report run every 16th
    // lookup to avoid excessive clock reads on Stage A; newly compiled pipelines still publish
    // every lookup.
    if (!Common::OptimisedPm() || (++housekeeping_calls & 15) == 0) {
        PumpWarmUp();
        ReportDiskShaders();
    }
    ReportCompiles();
    used_prepared = nullptr;

    const GraphicsPipeline* verified_pipeline = nullptr;
    GraphicsPipelineKey verified_key{};

    if (prepared) {
        if (const auto* pipeline = TryPreparedPipeline(*prepared)) {
            VerifyPreparedKey(*prepared, params);
            used_prepared = prepared;
            verified_pipeline = pipeline;
            verified_key = prepared->key;
            if (stats_enabled) ++stat_prep_used;

            if (FastOrVerifyEnabled() &&
                (!last_snapshot.valid || last_snapshot.key != prepared->key ||
                 last_snapshot.indirect_params != params)) {
                // Update snapshot from prepared draw
                last_snapshot.valid = true;
                last_snapshot.indirect_params = params;
                last_snapshot.key = prepared->key;
                last_snapshot.pipeline = pipeline;
                last_snapshot.num_stages = prepared->num_stages;
                for (u32 i = 0; i < prepared->num_stages; ++i) {
                    const auto& src = prepared->stages[i];
                    auto& dst = last_snapshot.stages[i];
                    dst.program = src.program;
                    dst.hash = src.hash;
                    dst.hw_stage = src.hw_stage;
                    dst.pgm_base = src.pgm_base;
                    dst.flat.assign(src.flat, src.flat + src.flat_size);
                    dst.image_sharps.assign(src.image_sharps, src.image_sharps + src.num_images);
                }
            }
        }
    }

    if (!verified_pipeline) {
        sel.draw_indirect_params = params;
        bool ok = false;
        if (stats_enabled) {
            ++stat_fallback_draws;
            const auto t_start = std::chrono::steady_clock::now();
            ok = RefreshGraphicsKey(sel);
            const auto t_end = std::chrono::steady_clock::now();
            stat_refresh_ns += static_cast<u64>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count());
            ++stat_refresh_calls;
        } else {
            ok = RefreshGraphicsKey(sel);
        }

        if (!ok) {
            if (sel.compilation_pending) {
                ++g_orbis_pending_draws;
            }
            InvalidateFastPipeline();
            return nullptr;
        }

        if (AsyncCompilation() && !sync_this_draw && !sel.regs->stage_enable.hs_en &&
            !EmulatorSettings.IsShaderCollect()) {
            const auto found = graphics_pipelines.find(sel.graphics_key);
            if (found != graphics_pipelines.end()) {
                verified_pipeline = found->second.get();
                verified_key = sel.graphics_key;
            } else {
                if (!pending_graphics.contains(sel.graphics_key) && compiler->HasCapacity()) {
                    PhaseTimer capture{g_orbis_snapshot_ns};
                    auto build = std::make_shared<AsyncGraphicsCompilation>();
                    build->selection = sel;
                    build->selection.regs = nullptr;
                    build->live_infos = sel.infos;
                    for (u32 i = 0; i < MaxShaderStages; ++i) {
                        if (sel.infos[i]) {
                            build->infos[i] = std::make_unique<Shader::Info>(*sel.infos[i]);
                            build->user_data[i].assign(sel.infos[i]->user_data.begin(), sel.infos[i]->user_data.end());
                            build->infos[i]->user_data = build->user_data[i];
                            build->selection.infos[i] = build->infos[i].get();
                            build->fetch[i].Capture(*build->infos[i]);
                        }
                    }
                    const bool queued = build->job.Start(*compiler, [this, build] {
                        Shader::Gcn::ScopedFetchShaderSnapshot snapshot{build->fetch[u32(SwStage::Vertex)]};
                        PhaseTimer compile{g_orbis_async_ns};
                        auto& s = build->selection;
                        build->pipeline = std::make_unique<GraphicsPipeline>(
                            instance, scheduler, desc_heap, profile, s.graphics_key,
                            *worker_pipeline_caches[AsyncCompiler::WorkerIndex()],
                            s.infos, s.runtime_infos, s.fetch_shader, s.modules, build->data, false);
                        return build;
                    });
                    if (queued) {
                        pending_graphics.emplace(sel.graphics_key, std::move(build));
                    }
                }
                ++g_orbis_pending_draws;
                InvalidateFastPipeline();
                return nullptr;
            }
        } else {
            const auto [it, is_new] = graphics_pipelines.try_emplace(sel.graphics_key);
            if (is_new) {
                const auto pipeline_hash = std::hash<GraphicsPipelineKey>{}(sel.graphics_key);
                LOG_INFO(Render_Vulkan, "Compiling graphics pipeline {:#x}", pipeline_hash);
                CompileTimer timer;

                GraphicsPipeline::SerializationSupport sdata{};
                it.value() = std::make_unique<GraphicsPipeline>(
                    instance, scheduler, desc_heap, profile, sel.graphics_key, *pipeline_cache, sel.infos,
                    sel.runtime_infos, sel.fetch_shader, sel.modules, sdata, false);

                if (NewPipelineKey(fmt::format("g_{:#018x}", pipeline_hash))) {
                    RegisterPipelineData(sel.graphics_key, pipeline_hash, sdata);
                }
                ++num_new_pipelines;

                if (EmulatorSettings.IsShaderCollect()) {
                    for (auto stage = 0; stage < MaxShaderStages; ++stage) {
                        if (sel.infos[stage]) {
                            auto& m = sel.modules[stage];
                            module_related_pipelines[m].emplace_back(sel.graphics_key);
                        }
                    }
                }
                sel.fetch_shader.reset();
            }
            verified_pipeline = it->second.get();
            verified_key = sel.graphics_key;
        }

        if (FastOrVerifyEnabled()) {
            // Update snapshot from regular selection
            if (verified_pipeline && (!sel.regs || !sel.regs->stage_enable.hs_en)) {
                last_snapshot.valid = true;
                last_snapshot.indirect_params = params;
                last_snapshot.key = verified_key;
                last_snapshot.pipeline = verified_pipeline;
                last_snapshot.num_stages = static_cast<u32>(current_stages.size());
                for (u32 i = 0; i < last_snapshot.num_stages; ++i) {
                    auto& dst = last_snapshot.stages[i];
                    auto& src = current_stages[i];
                    dst.program = src.program;
                    dst.hash = src.hash;
                    dst.hw_stage = src.hw_stage;
                    dst.pgm_base = src.pgm_base;
                    dst.flat = std::move(src.flat);
                    dst.image_sharps = std::move(src.image_sharps);
                }
            } else {
                InvalidateFastPipeline();
            }
        }
    }

    if (candidate) {
        ++stat_fast_hits;
        if (candidate != verified_pipeline || candidate_key != verified_key) {
            ++stat_fast_mismatches;
            static u32 mismatch_count = 0;
            if (mismatch_count < 20) {
                ++mismatch_count;
                std::printf("PIPELINE FAST PATH MISMATCH #%u: candidate=%p vs full=%p, key_match=%d\n",
                            mismatch_count, candidate, verified_pipeline, candidate_key == verified_key ? 1 : 0);
                std::fflush(stdout);
            }
        }
    }

    if (stats_enabled && (!Common::OptimisedPm() || (stat_total_draws & 1023) == 0)) {
        static auto stats_window = std::chrono::steady_clock::now();
        const auto now = std::chrono::steady_clock::now();
        if (now - stats_window >= std::chrono::seconds(5)) {
            stats_window = now;
            const double total = static_cast<double>(stat_total_draws ? stat_total_draws : 1);
            std::printf("Pipeline stats (5 s): %llu draws (prep: %llu used, %llu fallback)\n"
                        "  Fast path: %llu hits (%.1f%%), %llu mismatches\n"
                        "  RefreshKey: %llu calls, %.1f ms total (%.2f us/call)\n",
                        static_cast<unsigned long long>(stat_total_draws),
                        static_cast<unsigned long long>(stat_prep_used),
                        static_cast<unsigned long long>(stat_fallback_draws),
                        static_cast<unsigned long long>(stat_fast_hits),
                        (stat_fast_hits * 100.0) / total,
                        static_cast<unsigned long long>(stat_fast_mismatches),
                        static_cast<unsigned long long>(stat_refresh_calls),
                        stat_refresh_ns / 1e6,
                        stat_refresh_calls ? (stat_refresh_ns / 1e3) / stat_refresh_calls : 0.0);
            std::fflush(stdout);
            OrbisDriverMem::Report(graphics_pipelines.size(), compute_pipelines.size());
            stat_total_draws = stat_prep_used = stat_fallback_draws = 0;
            stat_fast_hits = stat_fast_mismatches = 0;
            stat_refresh_ns = stat_refresh_calls = 0;
        }
    }

    return verified_pipeline;
}


const ComputePipeline* PipelineCache::GetComputePipeline() {
    PublishShaders();
    PublishGraphics();
    PublishCompute();
    if (!Common::OptimisedPm() || (++housekeeping_calls & 15) == 0) {
        PumpWarmUp();
    }
    ReportCompiles();
    if (!RefreshComputeKey()) {
        return nullptr;
    }
    if (AsyncComputeEnabled() && !async_compute_failed.contains(compute_key.value)) {
        if (const auto found = compute_pipelines.find(compute_key); found != compute_pipelines.end()) {
            return found->second.get();
        }
        if (!pending_compute.contains(compute_key) && compiler->HasCapacity()) {
            auto build = std::make_shared<AsyncComputeCompilation>();
            build->key = compute_key;
            build->info = sel.infos[0];
            build->module = sel.modules[0];
            const bool queued = build->job.Start(*compiler, [this, build] {
                PhaseTimer compile{g_orbis_async_ns};
                build->pipeline = std::make_unique<ComputePipeline>(
                    instance, scheduler, desc_heap, profile,
                    *worker_pipeline_caches[AsyncCompiler::WorkerIndex()], build->key,
                    *build->info, build->module, build->data, true);
                return build;
            });
            if (queued) {
                pending_compute.emplace(compute_key, std::move(build));
            }
        }
        ++g_orbis_pending_draws;
        return nullptr;
    }
    if (AsyncComputeCompileEnabled() && !async_compute_failed.contains(compute_key.value)) {
        if (const auto found = compute_pipelines.find(compute_key); found != compute_pipelines.end()) {
            return found->second.get();
        }
        if (!pending_compute.contains(compute_key) && compiler && compiler->HasCapacity()) {
            auto build = std::make_shared<AsyncComputeCompilation>();
            build->key = compute_key;
            build->info = sel.infos[0];
            build->module = sel.modules[0];
            const bool queued = build->job.Start(*compiler, [this, build] {
                PhaseTimer compile{g_orbis_async_ns};
                build->pipeline = std::make_unique<ComputePipeline>(
                    instance, scheduler, desc_heap, profile,
                    *worker_pipeline_caches[AsyncCompiler::WorkerIndex()], build->key,
                    *build->info, build->module, build->data, true);
                return build;
            });
            if (queued) {
                pending_compute.emplace(compute_key, std::move(build));
            }
        }
        if (auto it = pending_compute.find(compute_key); it != pending_compute.end()) {
            it.value()->job.Wait();
            PublishCompute(false);
            if (const auto found = compute_pipelines.find(compute_key); found != compute_pipelines.end()) {
                return found->second.get();
            }
        }
    }
    const auto [it, is_new] = compute_pipelines.try_emplace(compute_key);
    if (is_new) {
        const auto pipeline_hash = std::hash<ComputePipelineKey>{}(compute_key);
        LOG_INFO(Render_Vulkan, "Compiling compute pipeline {:#x}", pipeline_hash);
        CompileTimer timer;

        ComputePipeline::SerializationSupport sdata{};
        it.value() = std::make_unique<ComputePipeline>(instance, scheduler, desc_heap, profile,
                                                       *pipeline_cache, compute_key, *sel.infos[0],
                                                       sel.modules[0], sdata, false);
        if (NewPipelineKey(fmt::format("c_{:#018x}", compute_key.value))) {
            RegisterPipelineData(compute_key, sdata);
        }
        ++num_new_pipelines;

        if (EmulatorSettings.IsShaderCollect()) {
            auto& m = sel.modules[0];
            module_related_pipelines[m].emplace_back(compute_key);
        }
    }
    return it->second.get();
}

void PipelineCache::BuildNonShaderState(const AmdGpu::Regs& regs, NonShaderState& state) {
    const bool db_enabled = GetEffectiveDepthStencilState(regs).needs_attachment;

    state.z_format = db_enabled && regs.depth_buffer.DepthValid()
                         ? regs.depth_buffer.z_info.format
                         : AmdGpu::DepthBuffer::ZFormat::Invalid;
    state.stencil_format = db_enabled && regs.depth_buffer.StencilValid()
                               ? regs.depth_buffer.stencil_info.format
                               : AmdGpu::DepthBuffer::StencilFormat::Invalid;
    state.depth_clamp_enable = !regs.depth_render_override.disable_viewport_clamp;
    state.depth_clip_enable = regs.clipper_control.ZclipEnable();
    state.clip_space = regs.clipper_control.clip_space;
    state.provoking_vtx_last = regs.polygon_control.provoking_vtx_last;
    state.prim_type = regs.primitive_type;
    state.polygon_mode = regs.polygon_control.PolyMode();
    state.patch_control_points =
        regs.stage_enable.hs_en ? regs.ls_hs_config.hs_input_control_points : 0;
    state.logic_op = regs.color_control.rop3;
    state.depth_samples = db_enabled ? regs.depth_buffer.NumSamples() : 1;
    state.num_samples = state.depth_samples;
    state.cb_shader_mask = regs.color_shader_mask;

    state.skip_cb_binding =
        regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Disable;

    u32 bound = 0;
    for (s32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS && !state.skip_cb_binding; ++cb) {
        bound += (regs.color_buffers[cb] && regs.color_target_mask.GetMask(cb)) ? 1 : 0;
    }
    state.motion_possible_reg = bound >= 5 &&
                                !regs.color_buffers[Shader::MotionVectors::Output] &&
                                regs.depth_buffer.DepthValid() &&
                                regs.depth_buffer.NumSamples() == 1 && !regs.IsClipDisabled() &&
                                regs.stage_enable.Stages() == AmdGpu::ShaderStageEnable::VgtStages::Vs;

    for (s32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS; ++cb) {
        auto& item = state.cbs[cb];
        item = {};
        if (state.skip_cb_binding) {
            continue;
        }
        const auto& col_buf = regs.color_buffers[cb];
        const u32 target_mask = regs.color_target_mask.GetMask(cb);
        if (!col_buf || !target_mask) {
            continue;
        }
        item.valid = true;
        item.color_buffer.data_format = col_buf.GetDataFmt();
        item.color_buffer.num_format = col_buf.GetNumberFmt();
        item.color_buffer.num_conversion = col_buf.GetNumberConversion();
        item.color_buffer.export_format = regs.color_export_format.GetFormat(cb);
        item.color_buffer.swizzle = col_buf.Swizzle();
        TraceCbSwap(cb, col_buf, "nonshader");

        if (regs.blend_control[cb].enable && !col_buf.info.blend_bypass) {
            item.blend_control = regs.blend_control[cb];
        }
        item.write_mask =
            vk::ColorComponentFlags{item.color_buffer.swizzle.ApplyMask(target_mask)};
        item.color_samples = col_buf.NumSamples();
    }
}

bool PipelineCache::RefreshGraphicsKey(PipelineSelection& sel) {
    std::memset(&sel.graphics_key, 0, sizeof(GraphicsPipelineKey));
    const auto& regs = (*sel.regs);
    auto& key = sel.graphics_key;

    const bool reuse_enabled = NonShaderReuseEnabled();
    const bool verify_enabled = NonShaderVerifyEnabled();

    NonShaderState local_state;
    NonShaderState* p_non_shader = nullptr;
    bool needs_rebuild = false;

    static u64 stat_ns_draws = 0, stat_ns_rebuilds = 0, stat_ns_reuses = 0, stat_ns_diffs = 0;

    if (sel.worker) {
        BuildNonShaderState(regs, local_state);
        p_non_shader = &local_state;
    } else {
        needs_rebuild = !cached_non_shader_valid || !reuse_enabled || (liverpool && liverpool->non_shader_dirty);
        if (reuse_enabled || verify_enabled) {
            ++stat_ns_draws;
            if (needs_rebuild) {
                ++stat_ns_rebuilds;
            } else {
                ++stat_ns_reuses;
            }
        }

        if (needs_rebuild) {
            BuildNonShaderState(regs, cached_non_shader);
            cached_non_shader_valid = true;
            if (liverpool) {
                liverpool->non_shader_dirty = false;
            }
        }
        p_non_shader = &cached_non_shader;
    }
    const auto& non_shader = *p_non_shader;

    // Apply Pass 1
    key.z_format = non_shader.z_format;
    key.stencil_format = non_shader.stencil_format;
    key.depth_clamp_enable = non_shader.depth_clamp_enable;
    key.depth_clip_enable = non_shader.depth_clip_enable;
    key.clip_space = non_shader.clip_space;
    key.provoking_vtx_last = non_shader.provoking_vtx_last;
    key.prim_type = non_shader.prim_type;
    key.polygon_mode = non_shader.polygon_mode;
    key.patch_control_points = non_shader.patch_control_points;
    key.logic_op = non_shader.logic_op;
    key.depth_samples = non_shader.depth_samples;
    key.num_samples = non_shader.depth_samples;
    key.cb_shader_mask = non_shader.cb_shader_mask;
    for (s32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS && !non_shader.skip_cb_binding; ++cb) {
        if (!non_shader.cbs[cb].valid) {
            continue;
        }
        key.color_buffers[cb] = non_shader.cbs[cb].color_buffer;
    }

    const bool motion_possible = non_shader.motion_possible_reg &&
                                 Shader::MotionVectors::positions_address != 0;
    sel.motion = false;

    // Compile and bind shader stages
    if (!RefreshGraphicsStages(sel)) {
        return false;
    }
    if (motion_possible) {
        const auto* vs = sel.infos[static_cast<u32>(Shader::SwStage::Vertex)];
        if (vs) {
            for (const auto& resource : vs->buffers) {
                if (resource.IsSpecial()) continue;
                const auto buffer = resource.GetSharp(*vs);
                if (buffer.Valid() && buffer.GetStride() == 16 &&
                    Motion::ClassifyBuffer(buffer.GetSize()) != Motion::BufferRole::Other) {
                    sel.motion = true;
                    break;
                }
            }
        }
        static const bool select_log = [] {
            const char* value = std::getenv("ORBIS_MOTION_SELECT_LOG");
            return value && value[0] == '1';
        }();
        if (select_log && vs) {
            std::string sizes;
            for (const auto& resource : vs->buffers) {
                if (resource.IsSpecial()) continue;
                const auto buffer = resource.GetSharp(*vs);
                sizes += fmt::format(" {}/{}", buffer.GetSize(), buffer.GetStride());
            }
            static std::mutex log_mutex;
            static std::unordered_set<u64> logged;
            std::scoped_lock lock{log_mutex};
            if (logged.insert(vs->pgm_hash ^ std::hash<std::string>{}(sizes)).second) {
                std::printf("Motion select: vs %016llx %s, buffers (size/stride):%s\n",
                            static_cast<unsigned long long>(vs->pgm_hash),
                            sel.motion ? "ON " : "off", sizes.c_str());
            }
        }
        static const bool all_motion = [] {
            const char* value = std::getenv("ORBIS_OBJECT_MOTION_ALL");
            return value && value[0] == '1';
        }();
        if (all_motion) {
            sel.motion = true;
        }
        if (sel.motion && !RefreshGraphicsStages(sel)) {
            return false;
        }
    }

    // Apply Pass 2
    u8 color_samples = 0;
    bool all_color_samples_same = true;
    for (s32 cb = 0; cb < key.num_color_attachments && !non_shader.skip_cb_binding; ++cb) {
        if (!non_shader.cbs[cb].valid) {
            continue;
        }
        if ((key.mrt_mask & (1u << cb)) == 0) {
            std::memset(&key.color_buffers[cb], 0, sizeof(Shader::PsColorBuffer));
            continue;
        }

        key.blend_controls[cb] = non_shader.cbs[cb].blend_control;
        key.write_masks[cb] = non_shader.cbs[cb].write_mask;

        const u8 prev_color_samples = std::exchange(color_samples, non_shader.cbs[cb].color_samples);
        all_color_samples_same &= color_samples == prev_color_samples || prev_color_samples == 0;
        key.color_samples[cb] = color_samples;
        key.num_samples = std::max(key.num_samples, color_samples);
    }

    if (sel.motion) {
        constexpr u32 mv = Shader::MotionVectors::Output;
        key.motion_vectors = 1;
        key.mrt_mask |= 1u << mv;
        key.num_color_attachments = mv + 1;
        auto& color_buffer = key.color_buffers[mv];
        color_buffer.data_format = AmdGpu::DataFormat::Format32_32_32_32;
        color_buffer.num_format = AmdGpu::NumberFormat::Float;
        color_buffer.swizzle = AmdGpu::IdentityMapping;
        key.write_masks[mv] = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                              vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;
        key.color_samples[mv] = 1;
    }

    const bool db_enabled = GetEffectiveDepthStencilState(regs).needs_attachment;
    if (color_samples != 0) {
        const bool depth_mismatch = db_enabled && color_samples != key.depth_samples;
        if (!all_color_samples_same && !instance.IsMixedAnySamplesSupported() ||
            all_color_samples_same && depth_mismatch && !instance.IsMixedDepthSamplesSupported()) {
            key.color_samples.fill(key.depth_samples);
            key.num_samples = key.depth_samples;
        }
    }

    if (verify_enabled && !sel.worker) {
        GraphicsPipelineKey ref_key{};
        ref_key.stage_hashes = key.stage_hashes;
        ref_key.vertex_buffer_formats = key.vertex_buffer_formats;
        ref_key.num_color_attachments = key.num_color_attachments;
        ref_key.mrt_mask = key.mrt_mask;
        ref_key.motion_vectors = key.motion_vectors;

        ref_key.z_format = db_enabled && regs.depth_buffer.DepthValid()
                               ? regs.depth_buffer.z_info.format
                               : AmdGpu::DepthBuffer::ZFormat::Invalid;
        ref_key.stencil_format = db_enabled && regs.depth_buffer.StencilValid()
                                     ? regs.depth_buffer.stencil_info.format
                                     : AmdGpu::DepthBuffer::StencilFormat::Invalid;
        ref_key.depth_clamp_enable = !regs.depth_render_override.disable_viewport_clamp;
        ref_key.depth_clip_enable = regs.clipper_control.ZclipEnable();
        ref_key.clip_space = regs.clipper_control.clip_space;
        ref_key.provoking_vtx_last = regs.polygon_control.provoking_vtx_last;
        ref_key.prim_type = regs.primitive_type;
        ref_key.polygon_mode = regs.polygon_control.PolyMode();
        ref_key.patch_control_points =
            regs.stage_enable.hs_en ? regs.ls_hs_config.hs_input_control_points : 0;
        ref_key.logic_op = regs.color_control.rop3;
        ref_key.depth_samples = db_enabled ? regs.depth_buffer.NumSamples() : 1;
        ref_key.num_samples = ref_key.depth_samples;
        ref_key.cb_shader_mask = regs.color_shader_mask;

        const bool ref_skip = regs.color_control.mode == AmdGpu::ColorControl::OperationMode::Disable;
        for (s32 cb = 0; cb < AmdGpu::NUM_COLOR_BUFFERS && !ref_skip; ++cb) {
            const auto& col_buf = regs.color_buffers[cb];
            if (!col_buf || !regs.color_target_mask.GetMask(cb)) continue;
            auto& cb_info = ref_key.color_buffers[cb];
            cb_info.data_format = col_buf.GetDataFmt();
            cb_info.num_format = col_buf.GetNumberFmt();
            cb_info.num_conversion = col_buf.GetNumberConversion();
            cb_info.export_format = regs.color_export_format.GetFormat(cb);
            cb_info.swizzle = col_buf.Swizzle();
            TraceCbSwap(cb, col_buf, "refresh");
        }

        u8 ref_color_samples = 0;
        bool ref_all_same = true;
        for (s32 cb = 0; cb < ref_key.num_color_attachments && !ref_skip; ++cb) {
            const auto& col_buf = regs.color_buffers[cb];
            const u32 target_mask = regs.color_target_mask.GetMask(cb);
            if (!col_buf || !target_mask) continue;
            if ((ref_key.mrt_mask & (1u << cb)) == 0) {
                std::memset(&ref_key.color_buffers[cb], 0, sizeof(Shader::PsColorBuffer));
                continue;
            }
            if (regs.blend_control[cb].enable && !col_buf.info.blend_bypass) {
                ref_key.blend_controls[cb] = regs.blend_control[cb];
            }
            ref_key.write_masks[cb] =
                vk::ColorComponentFlags{ref_key.color_buffers[cb].swizzle.ApplyMask(target_mask)};
            const u8 prev_color_samples = std::exchange(ref_color_samples, col_buf.NumSamples());
            ref_all_same &= ref_color_samples == prev_color_samples || prev_color_samples == 0;
            ref_key.color_samples[cb] = ref_color_samples;
            ref_key.num_samples = std::max(ref_key.num_samples, ref_color_samples);
        }

        if (sel.motion) {
            constexpr u32 mv = Shader::MotionVectors::Output;
            auto& color_buffer = ref_key.color_buffers[mv];
            color_buffer.data_format = AmdGpu::DataFormat::Format32_32_32_32;
            color_buffer.num_format = AmdGpu::NumberFormat::Float;
            color_buffer.swizzle = AmdGpu::IdentityMapping;
            ref_key.write_masks[mv] = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
                                      vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;
            ref_key.color_samples[mv] = 1;
        }

        if (ref_color_samples != 0) {
            const bool depth_mismatch = db_enabled && ref_color_samples != ref_key.depth_samples;
            if (!ref_all_same && !instance.IsMixedAnySamplesSupported() ||
                ref_all_same && depth_mismatch && !instance.IsMixedDepthSamplesSupported()) {
                ref_key.color_samples.fill(ref_key.depth_samples);
                ref_key.num_samples = ref_key.depth_samples;
            }
        }

        if (std::memcmp(&key, &ref_key, sizeof(GraphicsPipelineKey)) != 0) {
            ++stat_ns_diffs;
            if (stat_ns_diffs <= 20) {
                std::printf("NON-SHADER KEY VERIFY MISMATCH #%llu! (rebuild=%d):",
                            static_cast<unsigned long long>(stat_ns_diffs), needs_rebuild ? 1 : 0);
                if (key.stage_hashes != ref_key.stage_hashes) std::printf(" stage_hashes");
                if (key.vertex_buffer_formats != ref_key.vertex_buffer_formats) std::printf(" vtx_fmt");
                if (key.patch_control_points != ref_key.patch_control_points) std::printf(" patch_ctrl");
                if (key.num_color_attachments != ref_key.num_color_attachments) std::printf(" num_cb(%u vs %u)", key.num_color_attachments, ref_key.num_color_attachments);
                if (key.mrt_mask != ref_key.mrt_mask) std::printf(" mrt(%x vs %x)", key.mrt_mask, ref_key.mrt_mask);
                if (key.color_buffers != ref_key.color_buffers) std::printf(" color_bufs");
                if (key.blend_controls != ref_key.blend_controls) std::printf(" blend_ctrl");
                if (key.write_masks != ref_key.write_masks) {
                    std::printf(" write_masks[");
                    for (int c=0; c<8; ++c) if (key.write_masks[c] != ref_key.write_masks[c])
                        std::printf("cb%d:%x vs %x ", c, (u32)key.write_masks[c], (u32)ref_key.write_masks[c]);
                    std::printf("]");
                }
                if (key.blend_controls != ref_key.blend_controls) {
                    std::printf(" blend_ctrl[");
                    for (int c=0; c<8; ++c) if (key.blend_controls[c] != ref_key.blend_controls[c])
                        std::printf("cb%d:%x vs %x ", c,
                                    *reinterpret_cast<const u32*>(&key.blend_controls[c]),
                                    *reinterpret_cast<const u32*>(&ref_key.blend_controls[c]));
                    std::printf("]");
                }
                if (key.cb_shader_mask.raw != ref_key.cb_shader_mask.raw) std::printf(" cb_shader_mask");
                if (key.logic_op != ref_key.logic_op) std::printf(" logic_op");
                if (key.num_samples != ref_key.num_samples) std::printf(" num_samples(%u vs %u)", key.num_samples, ref_key.num_samples);
                if (key.depth_samples != ref_key.depth_samples) std::printf(" depth_samples(%u vs %u)", key.depth_samples, ref_key.depth_samples);
                if (key.color_samples != ref_key.color_samples) std::printf(" color_samples");
                if (key.motion_vectors != ref_key.motion_vectors) std::printf(" motion_vectors");
                if (key.z_format != ref_key.z_format) std::printf(" z_fmt");
                if (key.stencil_format != ref_key.stencil_format) std::printf(" sten_fmt");
                if (key.depth_clamp_enable != ref_key.depth_clamp_enable) std::printf(" depth_clamp");
                if (key.prim_type != ref_key.prim_type) std::printf(" prim_type");
                if (key.polygon_mode != ref_key.polygon_mode) std::printf(" poly_mode");
                if (key.clip_space != ref_key.clip_space) std::printf(" clip_space");
                if (key.provoking_vtx_last != ref_key.provoking_vtx_last) std::printf(" prov_vtx");
                if (key.depth_clip_enable != ref_key.depth_clip_enable) std::printf(" depth_clip");
                std::printf("\n");
                std::fflush(stdout);
            }
        }

        static auto last_print = std::chrono::steady_clock::now();
        const auto now = std::chrono::steady_clock::now();
        if (now - last_print >= std::chrono::seconds(5)) {
            last_print = now;
            std::printf("Non-shader key verify (5 s): %llu draws, %llu rebuilds (%.1f%%), %llu reuses (%.1f%%), %llu diffs\n",
                        static_cast<unsigned long long>(stat_ns_draws),
                        static_cast<unsigned long long>(stat_ns_rebuilds),
                        stat_ns_draws ? (stat_ns_rebuilds * 100.0) / stat_ns_draws : 0.0,
                        static_cast<unsigned long long>(stat_ns_reuses),
                        stat_ns_draws ? (stat_ns_reuses * 100.0) / stat_ns_draws : 0.0,
                        static_cast<unsigned long long>(stat_ns_diffs));
            std::fflush(stdout);
            stat_ns_draws = stat_ns_rebuilds = stat_ns_reuses = stat_ns_diffs = 0;
        }
    }

    return true;
}

bool PipelineCache::RefreshGraphicsStages(PipelineSelection& sel) {
    if (!sel.worker && FastOrVerifyEnabled()) {
        current_stages.clear();
    }
    const auto& regs = (*sel.regs);
    auto& key = sel.graphics_key;
    sel.fetch_shader = std::nullopt;
    sel.compilation_pending = false;

    Shader::Backend::Bindings binding{};
    const auto bind_stage = [&](HwStage stage_in, SwStage stage_out) -> bool {
        const auto stage_in_idx = static_cast<u32>(stage_in);
        const auto stage_out_idx = static_cast<u32>(stage_out);
        if (!regs.stage_enable.IsStageEnabled(stage_in_idx)) {
            key.stage_hashes[stage_out_idx] = 0;
            sel.infos[stage_out_idx] = nullptr;
            return false;
        }

        const auto* pgm = regs.ProgramForStage(stage_in_idx);
        if (!pgm || !pgm->Address<u32*>()) {
            key.stage_hashes[stage_out_idx] = 0;
            sel.infos[stage_out_idx] = nullptr;
            return false;
        }

        const auto params = AmdGpu::GetParams(*pgm);
        std::optional<Shader::Gcn::FetchShaderData> fetch_shader_;
        std::tie(sel.infos[stage_out_idx], sel.modules[stage_out_idx], fetch_shader_,
                 key.stage_hashes[stage_out_idx]) =
            GetProgram(sel, stage_in, stage_out, params, binding);
        if (!sel.infos[stage_out_idx]) {
            sel.compilation_pending = true;
            return false;
        }
        if (fetch_shader_) {
            sel.fetch_shader = fetch_shader_;
        }
        return true;
    };

    sel.infos.fill(nullptr);
    sel.modules.fill(nullptr);

    bind_stage(HwStage::Fragment, SwStage::Fragment);
    if (sel.compilation_pending) {
        return false;
    }

    const auto* fs_info = sel.infos[static_cast<u32>(SwStage::Fragment)];
    key.mrt_mask = fs_info ? fs_info->mrt_mask : 0u;
    key.num_color_attachments = std::bit_width(key.mrt_mask);

    switch (regs.stage_enable.Stages()) {
    case AmdGpu::ShaderStageEnable::VgtStages::EsGs:
        if (!instance.IsGeometryStageSupported()) {
            LOG_WARNING(Render_Vulkan, "Geometry shader stage unsupported, skipping");
            return false;
        }
        if (regs.vgt_gs_mode.onchip || regs.vgt_strmout_config.raw) {
            LOG_WARNING(Render_Vulkan, "Geometry shader features unsupported, skipping");
            return false;
        }
        if (!bind_stage(HwStage::Export, SwStage::Vertex)) {
            return false;
        }
        if (!bind_stage(HwStage::Geometry, SwStage::Geometry)) {
            return false;
        }
        break;
    case AmdGpu::ShaderStageEnable::VgtStages::LsHs:
        if (!instance.IsTessellationSupported()) {
            return false;
        }
        if (!bind_stage(HwStage::Hull, SwStage::TessellationControl)) {
            return false;
        }
        if (!bind_stage(HwStage::Vertex, SwStage::TessellationEval)) {
            return false;
        }
        if (!bind_stage(HwStage::Local, SwStage::Vertex)) {
            return false;
        }
        break;
    case AmdGpu::ShaderStageEnable::VgtStages::LsHsEsGs:
        if (!instance.IsTessellationSupported()) {
            return false;
        }
        if (!instance.IsGeometryStageSupported()) {
            LOG_WARNING(Render_Vulkan, "Geometry shader stage unsupported, skipping");
            return false;
        }
        if (regs.vgt_gs_mode.onchip || regs.vgt_strmout_config.raw) {
            LOG_WARNING(Render_Vulkan, "Geometry shader features unsupported, skipping");
            return false;
        }
        if (!bind_stage(HwStage::Hull, SwStage::TessellationControl)) {
            return false;
        }
        if (!bind_stage(HwStage::Export, SwStage::TessellationEval)) {
            return false;
        }
        if (!bind_stage(HwStage::Local, SwStage::Vertex)) {
            return false;
        }
        if (!bind_stage(HwStage::Geometry, SwStage::Geometry)) {
            return false;
        }
        break;
    case AmdGpu::ShaderStageEnable::VgtStages::Vs:
        bind_stage(HwStage::Vertex, SwStage::Vertex);
        if (sel.compilation_pending) {
            return false;
        }
        break;
    default: {
        static std::unordered_set<u32> warned_stages;
        static std::mutex warn_mutex;
        std::scoped_lock lock{warn_mutex};
        if (warned_stages.insert(static_cast<u32>(regs.stage_enable.raw)).second) {
            LOG_WARNING(Render_Vulkan, "unimplemented shader stage {} (stages 0x{:x})",
                        static_cast<u32>(regs.stage_enable.raw),
                        static_cast<u32>(regs.stage_enable.Stages()));
        }
        return false;
    }
    }

    const auto* vs_info = sel.infos[static_cast<u32>(SwStage::Vertex)];
    if (vs_info && sel.fetch_shader && !instance.IsVertexInputDynamicState()) {
        // Without vertex input dynamic state, the pipeline needs to specialize on format.
        // Stride will still be handled outside the pipeline using dynamic state.
        u32 vertex_binding = 0;
        for (const auto& attrib : sel.fetch_shader->attributes) {
            const auto& buffer = attrib.GetSharp(*vs_info);
            ASSERT_MSG(vertex_binding < MaxVertexBufferCount,
                       "Vertex attribute binding count exceeded limit: {} >= {}", vertex_binding,
                       MaxVertexBufferCount);
            key.vertex_buffer_formats[vertex_binding++] =
                Vulkan::LiverpoolToVK::SurfaceFormat(buffer.GetDataFmt(), buffer.GetNumberFmt());
        }
    }

    return true;
}

bool PipelineCache::RefreshComputeKey() {
    Shader::Backend::Bindings binding{};
    const auto& cs_pgm = liverpool->GetCsRegs();
    const auto cs_params = AmdGpu::GetParams(cs_pgm);
    std::tie(sel.infos[0], sel.modules[0], sel.fetch_shader, compute_key.value) =
        GetProgram(sel, HwStage::Compute, SwStage::Compute, cs_params, binding);
    return sel.infos[0] != nullptr;
}

vk::ShaderModule PipelineCache::CompileModule(Shader::Info& info, Shader::RuntimeInfo& runtime_info,
                                              const std::span<const u32>& code, size_t perm_idx,
                                              Shader::Backend::Bindings& binding) {
    LOG_INFO(Render_Vulkan, "Compiling {} shader {:#x} {}", info.hw_stage, info.pgm_hash,
             perm_idx != 0 ? "(permutation)" : "");
    DumpShader(code, info.pgm_hash, info.hw_stage, perm_idx, "bin");
    CompileTimer timer;

    const auto ir_program = Shader::TranslateProgram(code, pools, info, runtime_info, profile);
    auto spv = Shader::Backend::SPIRV::EmitSPIRV(profile, runtime_info, ir_program, binding);
    DumpShader(spv, info.pgm_hash, info.hw_stage, perm_idx, "spv");

    vk::ShaderModule module;

    auto patch = GetShaderPatch(info.pgm_hash, info.hw_stage, perm_idx, "spv");
    const bool is_patched = patch && EmulatorSettings.IsPatchShaders();
    if (is_patched) {
        LOG_INFO(Loader, "Loaded patch for {} shader {:#x}", info.hw_stage, info.pgm_hash);
        module = CompileSPV(*patch, instance.GetDevice());
    } else {
        module = CompileSPV(spv, instance.GetDevice());
    }

    RegisterShaderBinary(std::move(spv), info.pgm_hash, perm_idx);

    const auto name = GetShaderName(info.hw_stage, info.pgm_hash, perm_idx);
    Vulkan::SetObjectName(instance.GetDevice(), module, name);
    if (EmulatorSettings.IsShaderCollect()) {
        DebugState.CollectShader(name, info.sw_stage, module, spv, code,
                                 patch ? *patch : std::span<const u32>{}, is_patched);
    }
    return module;
}

PipelineCache::Result PipelineCache::GetProgram(PipelineSelection& sel, HwStage hw_stage,
                                                SwStage sw_stage,
                                                const Shader::ShaderParams& params,
                                                Shader::Backend::Bindings& binding) {
    auto runtime_info = BuildRuntimeInfo(sel, hw_stage, sw_stage);
    if (sel.worker) {
        // spartanport: draw-preparation worker: look up only, with the worker's own Info copy.
        auto& worker = *sel.worker;
        std::shared_lock lk{programs_mutex};
        const auto found_program = program_cache.find(params.hash);
        if (found_program == program_cache.end() || !found_program->second->info_template) {
            worker.failed = true;
            return {};
        }
        const Program* program = found_program->second.get();
        auto [it_info, new_info] = worker.infos.try_emplace(program, *program->info_template);
        auto& info = it_info->second;
        info.pgm_base = params.Base();
        info.user_data = params.user_data;
        // The walk of resource tables and the fetch shader parse read guest memory through
        // pointers in the registers; ahead of the GPU thread that memory may already be
        // reused. A fault returns here (runtime_fault_recover) and the draw is left to the GPU
        // thread. A jump out of the specialization leaks its partial allocations (rare).
        sigjmp_buf recover;
        if (sigsetjmp(recover, 0)) {
            worker.failed = true;
            return {};
        }
        runtime_fault_recover = &recover;
        info.RefreshFlatBuf();
        auto spec = Shader::StageSpecialization(info, runtime_info, profile, binding);
        runtime_fault_recover = nullptr;
        // orbisport (2026-10-27): the first matching permutation, as on the GPU thread. Equality is
        // lenient (several stored permutations can match one spec), and a "last used" shortcut made
        // the worker and the GPU thread pick different ones (ORBIS_VERIFY_PREPARED: 20 of ~320,000
        // draws), compiled for different textures: 1D-image shaders bound with 2D views (Vulkan
        // validation 07752), suspected cause of inFamous' device losses.
        auto it = program->modules.end();
        if (PermutationMemoEnabled()) {
            const size_t last = program->last_used.load(std::memory_order_relaxed);
            if (last < program->modules.size() && program->modules[last].spec == spec) {
                bool earlier = false;
                for (size_t i = 0; i < last; ++i) {
                    if (program->modules[i].spec == spec) {
                        it = program->modules.begin() + i;
                        program->last_used.store(i, std::memory_order_relaxed);
                        earlier = true;
                        break;
                    }
                }
                if (!earlier) {
                    it = program->modules.begin() + last;
                }
            }
        }
        if (it == program->modules.end()) {
            it = std::ranges::find(program->modules, spec, &Program::Module::spec);
            if (it != program->modules.end()) {
                program->last_used.store(std::distance(program->modules.begin(), it), std::memory_order_relaxed);
            }
        }
        if (it == program->modules.end()) {
            worker.failed = true;
            return {};
        }
        info.AddBindings(binding);
        const size_t perm_idx = std::distance(program->modules.begin(), it);
        worker.stages.push_back(
            {program, params.hash, hw_stage, info.pgm_base, &info.flattened_ud_buf});
        return std::make_tuple(&info, it->module, it->spec.fetch_shader_data,
                               HashCombine(params.hash, perm_idx));
    }

    const size_t stage_idx = static_cast<size_t>(hw_stage);
    const bool pgm_memo_on = ProgramMemoEnabled();
    const bool pgm_memo_verify = ProgramMemoVerifyEnabled();
    Program* program = nullptr;

    if (pgm_memo_on && !pgm_memo_verify && stage_idx < last_programs.size()) {
        const auto& memo = last_programs[stage_idx];
        if (memo.hash == params.hash && memo.pgm_base == params.Base() && memo.program != nullptr &&
            !memo.program->pending && !memo.program->compilation_failed && !memo.program->modules.empty()) {
            program = memo.program;
        }
    }

    const bool compile_async = AsyncCompilation() && !(sync_this_draw && !sel.worker) &&
                               hw_stage != HwStage::Compute && !sel.regs->stage_enable.hs_en &&
                               !EmulatorSettings.IsShaderCollect();

    if (!program) {
        auto it_pgm = program_cache.find(params.hash); // this thread is the only writer
        if (it_pgm == program_cache.end() && DiskShadersActive() && LoadDiskProgram(params.hash)) {
            it_pgm = program_cache.find(params.hash);
        }
        if (!compile_async && it_pgm != program_cache.end() && it_pgm->second->pending) {
            {
                PhaseTimer waiting{g_orbis_compile_wait_ns};
                it_pgm->second->pending->job.Wait();
            }
            PublishShaders();
        }
        if (!compile_async && it_pgm != program_cache.end() && it_pgm->second->modules.empty() &&
            !it_pgm->second->compilation_failed) {
            if (stage_idx < last_programs.size() && last_programs[stage_idx].program == it_pgm->second.get()) {
                last_programs[stage_idx] = {};
            }
            std::unique_lock lock{programs_mutex};
            program_cache.erase(it_pgm);
            it_pgm = program_cache.end();
        }
        if (it_pgm == program_cache.end()) {
            auto new_program = std::make_unique<Program>(hw_stage, sw_stage, params);
            if (compile_async) {
                QueueShader(*new_program, hw_stage, sw_stage, params, runtime_info, binding, 0, true);
                std::unique_lock lock{programs_mutex};
                program_cache.emplace(params.hash, std::move(new_program));
                return {};
            }
            auto start = binding;
            // orbisport: the spec takes the runtime info as lookups compute it (compilation modifies
            // runtime_info, see QueueShader: on NVIDIA a fragment input is added for clip distances).
            const Shader::RuntimeInfo lookup_runtime = runtime_info;
            const auto module =
                CompileModule(new_program->info, runtime_info, params.code, 0, binding);
            ++compiles_started;
            auto spec = Shader::StageSpecialization(new_program->info, lookup_runtime, profile, start);
            const auto perm_hash = HashCombine(params.hash, 0);

            RegisterShaderMeta(new_program->info, spec.fetch_shader_data, spec, perm_hash, 0);
            new_program->AddPermut(module, std::move(spec));
            new_program->info_template = std::make_unique<Shader::Info>(new_program->info);
            Program* created_program = new_program.get();
            {
                std::unique_lock lk{programs_mutex};
                program_cache.emplace(params.hash, std::move(new_program));
            }
            if (stage_idx < last_programs.size()) {
                last_programs[stage_idx] = {params.Base(), params.hash, created_program};
            }
            if (!sel.worker && hw_stage != HwStage::Compute && FastOrVerifyEnabled()) {
                auto& stage_rec = current_stages.emplace_back();
                stage_rec.program = created_program;
                stage_rec.hash = params.hash;
                stage_rec.hw_stage = hw_stage;
                stage_rec.pgm_base = created_program->info.pgm_base;
                stage_rec.flat.assign(created_program->info.flattened_ud_buf.begin(), created_program->info.flattened_ud_buf.end());
                stage_rec.image_sharps.resize(created_program->info.images.size());
                for (size_t j = 0; j < created_program->info.images.size(); ++j) {
                    stage_rec.image_sharps[j] = created_program->info.images[j].GetSharp(created_program->info);
                }
            }
            return std::make_tuple(&created_program->info, module, created_program->modules[0].spec.fetch_shader_data,
                                   perm_hash);
        }

        program = it_pgm->second.get();

        if (pgm_memo_verify) {
            static u64 stat_pgm_lookups = 0, stat_pgm_hits = 0, stat_pgm_misses = 0, stat_pgm_diffs = 0;
            Program* memo_prog = (stage_idx < last_programs.size() &&
                                  last_programs[stage_idx].hash == params.hash &&
                                  last_programs[stage_idx].pgm_base == params.Base() &&
                                  last_programs[stage_idx].program != nullptr &&
                                  !last_programs[stage_idx].program->pending &&
                                  !last_programs[stage_idx].program->compilation_failed &&
                                  !last_programs[stage_idx].program->modules.empty())
                                 ? last_programs[stage_idx].program : nullptr;
            ++stat_pgm_lookups;
            if (memo_prog) {
                ++stat_pgm_hits;
                if (memo_prog != program) {
                    ++stat_pgm_diffs;
                    static u64 d_cnt = 0;
                    if (++d_cnt <= 20) {
                        std::printf("PROGRAM MEMO MISMATCH #%llu: stage %zu hash=%016llx memo=%p vs linear=%p\n",
                                    static_cast<unsigned long long>(d_cnt),
                                    stage_idx, static_cast<unsigned long long>(params.hash),
                                    static_cast<void*>(memo_prog), static_cast<void*>(program));
                        std::fflush(stdout);
                    }
                }
            } else {
                ++stat_pgm_misses;
            }

            static auto last_pgm_memo_print = std::chrono::steady_clock::now();
            const auto now = std::chrono::steady_clock::now();
            if (now - last_pgm_memo_print >= std::chrono::seconds(5)) {
                last_pgm_memo_print = now;
                std::printf("Program memo verify (5 s): %llu lookups, %llu hits (%.1f%%), %llu misses, %llu diffs\n",
                            static_cast<unsigned long long>(stat_pgm_lookups),
                            static_cast<unsigned long long>(stat_pgm_hits),
                            stat_pgm_lookups ? (stat_pgm_hits * 100.0) / stat_pgm_lookups : 0.0,
                            static_cast<unsigned long long>(stat_pgm_misses),
                            static_cast<unsigned long long>(stat_pgm_diffs));
                std::fflush(stdout);
                stat_pgm_lookups = stat_pgm_hits = stat_pgm_misses = stat_pgm_diffs = 0;
            }
        }
    }
    if (program->compilation_failed || (program->modules.empty() && program->pending)) {
        return {};
    }
    if (program->modules.empty() && compile_async) {
        QueueShader(*program, hw_stage, sw_stage, params, runtime_info, binding, 0, true);
        return {};
    }
    if (!program->info_template) {
        // Programs loaded by the pipeline cache warm-up get their template on first use.
        std::unique_lock lk{programs_mutex};
        program->info_template = std::make_unique<Shader::Info>(program->info);
    }
    auto& info = program->info;
    info.pgm_base = params.Base(); // Needs to be actualized for inline cbuffer address fixup
    info.user_data = params.user_data;
    info.RefreshFlatBuf();
    auto spec = Shader::StageSpecialization(info, runtime_info, profile, binding);

    size_t perm_idx = NewPermutationIndex(*program);
    u64 perm_hash = HashCombine(params.hash, perm_idx);

    vk::ShaderModule module{};

    // orbisport (2026-10-27): the first matching permutation, deterministically, as in the worker
    // path. The former "last used first" shortcut (spartanport) returned a different match than a
    // scan whenever several stored permutations equal a spec (equality is lenient), so prepared
    // and regular selection could disagree (see the worker path above). A program has few
    // permutations since the duplicate-permutation fix (ffa76a8), so the scan is cheap.
    auto it = program->modules.end();
    const bool memo_enabled = PermutationMemoEnabled();
    const bool memo_verify = PermutationMemoVerifyEnabled();
    static u64 stat_memo_lookups = 0, stat_memo_hits = 0, stat_memo_scans = 0, stat_memo_diffs = 0;

    if (memo_enabled) {
        const size_t last = program->last_used.load(std::memory_order_relaxed);
        if (last < program->modules.size() && program->modules[last].spec == spec) {
            bool earlier = false;
            for (size_t i = 0; i < last; ++i) {
                if (program->modules[i].spec == spec) {
                    it = program->modules.begin() + i;
                    program->last_used.store(i, std::memory_order_relaxed);
                    earlier = true;
                    break;
                }
            }
            if (!earlier) {
                it = program->modules.begin() + last;
                ++stat_memo_hits;
            }
        }
    }

    if (memo_verify) {
        ++stat_memo_lookups;
        const auto it_linear = std::ranges::find(program->modules, spec, &Program::Module::spec);
        if (it != program->modules.end()) {
            if (it != it_linear) {
                ++stat_memo_diffs;
                static u64 d_cnt = 0;
                if (++d_cnt <= 20) {
                    std::printf("PERMUTATION MEMO MISMATCH #%llu: memo=%zu vs linear=%zu (modules=%zu)\n",
                                static_cast<unsigned long long>(d_cnt),
                                static_cast<size_t>(std::distance(program->modules.begin(), it)),
                                static_cast<size_t>(std::distance(program->modules.begin(), it_linear)),
                                program->modules.size());
                    std::fflush(stdout);
                }
            }
        } else {
            ++stat_memo_scans;
            it = it_linear;
            if (it != program->modules.end()) {
                program->last_used.store(std::distance(program->modules.begin(), it), std::memory_order_relaxed);
            }
        }

        static auto last_memo_print = std::chrono::steady_clock::now();
        const auto now = std::chrono::steady_clock::now();
        if (now - last_memo_print >= std::chrono::seconds(5)) {
            last_memo_print = now;
            std::printf("Permutation memo verify (5 s): %llu lookups, %llu hits (%.1f%%), %llu scans, %llu diffs\n",
                        static_cast<unsigned long long>(stat_memo_lookups),
                        static_cast<unsigned long long>(stat_memo_hits),
                        stat_memo_lookups ? (stat_memo_hits * 100.0) / stat_memo_lookups : 0.0,
                        static_cast<unsigned long long>(stat_memo_scans),
                        static_cast<unsigned long long>(stat_memo_diffs));
            std::fflush(stdout);
            stat_memo_lookups = stat_memo_hits = stat_memo_scans = stat_memo_diffs = 0;
        }
    } else if (it == program->modules.end()) {
        it = std::ranges::find(program->modules, spec, &Program::Module::spec);
        if (it != program->modules.end()) {
            program->last_used.store(std::distance(program->modules.begin(), it), std::memory_order_relaxed);
        }
    }
    if (it == program->modules.end()) {
        if (program->pending || std::ranges::find(program->failed_permutations, spec) !=
                                    program->failed_permutations.end()) {
            return {};
        }
        // diagnostic: a FRESH lookup spec against the stored ones (compilation may modify a stored spec)
        if (!program->modules.empty()) {
            ReportPermutationGrowth(program->info.pgm_hash ^ 0x8000000000000000ull,
                                    program->modules.back().spec, spec, program->modules.size());
        }
        if (compile_async) {
            QueueShader(*program, hw_stage, sw_stage, params, runtime_info, binding, perm_idx, false,
                        std::move(spec));
            return {};
        }
        auto new_info = Shader::Info(hw_stage, sw_stage, params);
        module = CompileModule(new_info, runtime_info, params.code, perm_idx, binding);
        ++compiles_started;

        RegisterShaderMeta(info, spec.fetch_shader_data, spec, perm_hash, perm_idx);
        disk_stats.compiled += DiskShadersActive();
        std::unique_lock lk{programs_mutex};
        if (!program->modules.empty()) {
            ReportPermutationGrowth(program->info.pgm_hash, program->modules.back().spec, spec,
                                    program->modules.size() + 1);
        }
        program->InsertPermut(module, std::move(spec), perm_idx);
    } else {
        info.AddBindings(binding);
        module = it->module;
        if (!disk_modules_unused.empty() && disk_modules_unused.erase(module)) {
            ++disk_stats.matched;
        }
        perm_idx = std::distance(program->modules.begin(), it);
        perm_hash = HashCombine(params.hash, perm_idx);
    }
    if (stage_idx < last_programs.size() && !program->pending && !program->compilation_failed) {
        last_programs[stage_idx] = {params.Base(), params.hash, program};
    }
    if (!sel.worker && hw_stage != HwStage::Compute && FastOrVerifyEnabled()) {
        auto& stage_rec = current_stages.emplace_back();
        stage_rec.program = program;
        stage_rec.hash = params.hash;
        stage_rec.hw_stage = hw_stage;
        stage_rec.pgm_base = info.pgm_base;
        stage_rec.flat.assign(info.flattened_ud_buf.begin(), info.flattened_ud_buf.end());
        stage_rec.image_sharps.resize(info.images.size());
        for (size_t j = 0; j < info.images.size(); ++j) {
            stage_rec.image_sharps[j] = info.images[j].GetSharp(info);
        }
    }
    return std::make_tuple(&program->info, module,
                           program->modules[perm_idx].spec.fetch_shader_data, perm_hash);
}

std::optional<vk::ShaderModule> PipelineCache::ReplaceShader(vk::ShaderModule module,
                                                             std::span<const u32> spv_code) {
    PublishShaders(true);
    PublishGraphics(true);
    std::optional<vk::ShaderModule> new_module{};
    for (const auto& [_, program] : program_cache) {
        for (auto& m : program->modules) {
            if (m.module == module) {
                const auto& d = instance.GetDevice();
                d.destroyShaderModule(m.module);
                m.module = CompileSPV(spv_code, d);
                new_module = m.module;
            }
        }
    }
    if (module_related_pipelines.contains(module)) {
        auto& pipeline_keys = module_related_pipelines[module];
        for (auto& key : pipeline_keys) {
            if (std::holds_alternative<GraphicsPipelineKey>(key)) {
                auto& graphics_key = std::get<GraphicsPipelineKey>(key);
                graphics_pipelines.erase(graphics_key);
            } else if (std::holds_alternative<ComputePipelineKey>(key)) {
                auto& compute_key = std::get<ComputePipelineKey>(key);
                compute_pipelines.erase(compute_key);
            }
        }
    }
    return new_module;
}

std::string PipelineCache::GetShaderName(Shader::HwStage stage, u64 hash,
                                         std::optional<size_t> perm) {
    if (perm) {
        return fmt::format("{}_{:#018x}_{}", stage, hash, *perm);
    }
    return fmt::format("{}_{:#018x}", stage, hash);
}

void PipelineCache::DumpShader(std::span<const u32> code, u64 hash, Shader::HwStage stage,
                               size_t perm_idx, std::string_view ext) {
    if (!EmulatorSettings.IsDumpShaders()) {
        return;
    }

    using namespace Common::FS;
    const auto dump_dir = GetUserPath(PathType::ShaderDir) / "dumps";
    if (!std::filesystem::exists(dump_dir)) {
        std::filesystem::create_directories(dump_dir);
    }
    const auto filename = fmt::format("{}.{}", GetShaderName(stage, hash, perm_idx), ext);
    const auto file = IOFile{dump_dir / filename, FileAccessMode::Create};
    file.WriteSpan(code);
}

std::optional<std::vector<u32>> PipelineCache::GetShaderPatch(u64 hash, Shader::HwStage stage,
                                                              size_t perm_idx,
                                                              std::string_view ext) {

    using namespace Common::FS;
    const auto patch_dir = GetUserPath(PathType::ShaderDir) / "patch";
    if (!std::filesystem::exists(patch_dir)) {
        std::filesystem::create_directories(patch_dir);
    }
    const auto filename = fmt::format("{}.{}", GetShaderName(stage, hash, perm_idx), ext);
    const auto filepath = patch_dir / filename;
    if (!std::filesystem::exists(filepath)) {
        return {};
    }
    const auto file = IOFile{patch_dir / filename, FileAccessMode::Read};
    std::vector<u32> code(file.GetSize() / sizeof(u32));
    file.Read(code);
    return code;
}
} // namespace Vulkan
