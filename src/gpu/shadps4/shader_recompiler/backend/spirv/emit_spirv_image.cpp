// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <atomic>
#include <cstdio>
#include <string>
#include <magic_enum/magic_enum.hpp>
#include <boost/container/static_vector.hpp>
#include "shader_recompiler/backend/spirv/emit_spirv_instructions.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"
#include "shader_recompiler/ir/microinstruction.h"

namespace Shader::Backend::SPIRV {

struct ImageOperands {
    void Add(spv::ImageOperandsMask new_mask, Id value) {
        if (!Sirit::ValidId(value)) {
            return;
        }
        mask = static_cast<spv::ImageOperandsMask>(static_cast<u32>(mask) |
                                                   static_cast<u32>(new_mask));
        operands.push_back(value);
    }
    void Add(spv::ImageOperandsMask new_mask, Id value1, Id value2) {
        mask = static_cast<spv::ImageOperandsMask>(static_cast<u32>(mask) |
                                                   static_cast<u32>(new_mask));
        operands.push_back(value1);
        operands.push_back(value2);
    }

    // widen_1d: the image is a promoted 1D image (Promoted1D), so a scalar offset gets a zero y.
    void AddOffset(EmitContext& ctx, const IR::Value& offset,
                   bool can_use_runtime_offsets = false, bool widen_1d = false) {
        if (offset.IsEmpty()) {
            return;
        }
        if (offset.IsImmediate()) {
            const s32 operand = offset.U32();
            Add(spv::ImageOperandsMask::ConstOffset,
                widen_1d ? ctx.ConstS32(operand, 0) : ctx.ConstS32(operand));
            return;
        }
        IR::Inst* const inst{offset.Inst()};
        if (inst->AreAllArgsImmediates()) {
            switch (inst->GetOpcode()) {
            case IR::Opcode::CompositeConstructU32x2:
                Add(spv::ImageOperandsMask::ConstOffset,
                    ctx.ConstS32(static_cast<s32>(inst->Arg(0).U32()),
                                 static_cast<s32>(inst->Arg(1).U32())));
                return;
            case IR::Opcode::CompositeConstructU32x3:
                Add(spv::ImageOperandsMask::ConstOffset,
                    ctx.ConstS32(static_cast<s32>(inst->Arg(0).U32()),
                                 static_cast<s32>(inst->Arg(1).U32()),
                                 static_cast<s32>(inst->Arg(2).U32())));
                return;
            default:
                break;
            }
        }
        if (can_use_runtime_offsets) {
            const Id value = ctx.Def(offset);
            Add(spv::ImageOperandsMask::Offset,
                widen_1d ? ctx.OpCompositeConstruct(ctx.U32[2], value, ctx.u32_zero_value) : value);
        } else {
            LOG_WARNING(Render_Vulkan,
                        "Runtime offset provided to unsupported image sample instruction");
        }
    }

    void AddDerivatives(EmitContext& ctx, Id derivatives_dx, Id derivatives_dy) {
        if (!Sirit::ValidId(derivatives_dx) || !Sirit::ValidId(derivatives_dy)) {
            return;
        }
        Add(spv::ImageOperandsMask::Grad, derivatives_dx, derivatives_dy);
    }

    spv::ImageOperandsMask mask{};
    boost::container::static_vector<Id, 4> operands;
};

// orbisport (2026-11-14): a texel offset known only at run time. Vulkan allows the Offset image
// operand on gathers only, so for sampling it was dropped ("Runtime offset provided to unsupported
// image sample instruction": Ghost of Tsushima's main menu has 12 such samples) and the shader read
// the texels at the unshifted position. Here the offset is folded into the normalized coordinates:
// coords += offset / size of the sampled mip (explicit LOD: floor(lod); implicit LOD in a fragment
// shader: the level OpImageQueryLod reports; otherwise level 0). Returns `coords` unchanged when
// the offset is constant or absent (those still go through ImageOperands::AddOffset).
// orbisport (2026-11-15): the image variable of a binding: the image itself, or for an array of
// T#s read in a loop (ImageResource::array_count) the element its loop counter selects. The
// counter is uniform across the wave (a scalar loop), so plain dynamic indexing suffices.
static Id ImagePointer(EmitContext& ctx, const EmitContext::TextureDefinition& texture) {
    if (!texture.array_index) {
        return texture.id;
    }
    // The element: set by the ImageArrayIndex instruction ResourcePatchingPass put before this image
    // instruction (its operand is the loop counter, kept current through the SSA rebuild). Without
    // one (should not happen), element 0: the old single-image behaviour, never invalid SPIR-V.
    Id index = texture.current_index;
    if (!Sirit::ValidId(index)) {
        static std::atomic<u32> logged{0};
        if (logged.fetch_add(1) < 16) {
            std::printf("SRT array: shader %#llx: no element index before an image instruction, "
                        "element 0 used\n",
                        static_cast<unsigned long long>(ctx.info.pgm_hash));
            std::fflush(stdout);
        }
        index = ctx.ConstU32(0U);
    }
    const Id pointer_type = ctx.TypePointer(spv::StorageClass::UniformConstant, texture.image_type);
    return ctx.OpAccessChain(pointer_type, texture.id, index);
}

static bool IsRuntimeOffset(const IR::Value& offset) {
    if (offset.IsEmpty() || offset.IsImmediate()) {
        return false;
    }
    const IR::Inst* inst = offset.Inst();
    if (inst->AreAllArgsImmediates() && (inst->GetOpcode() == IR::Opcode::CompositeConstructU32x2 ||
                                         inst->GetOpcode() == IR::Opcode::CompositeConstructU32x3)) {
        return false;
    }
    return true;
}

static Id FoldRuntimeOffset(EmitContext& ctx, const EmitContext::TextureDefinition& texture, Id image,
                            Id sampled_image, Id coords, const IR::Value& offset, Id lod) {
    if (!IsRuntimeOffset(offset)) {
        return coords;
    }
    u32 spatial = 0;
    bool arrayed = false;
    switch (texture.view_type) {
    case AmdGpu::ImageType::Color1D:
        spatial = 1;
        break;
    case AmdGpu::ImageType::Color1DArray:
        spatial = 1;
        arrayed = true;
        break;
    case AmdGpu::ImageType::Color2D:
        spatial = 2;
        break;
    case AmdGpu::ImageType::Color2DArray:
        spatial = 2;
        arrayed = true;
        break;
    case AmdGpu::ImageType::Color3D:
        spatial = 3;
        break;
    default:   // cube and MSAA images take no offsets
        LOG_WARNING(Render_Vulkan, "Runtime offset on an image type without offsets, ignored");
        return coords;
    }
    const IR::Opcode op = offset.Inst()->GetOpcode();
    const u32 offset_comps = op == IR::Opcode::CompositeConstructU32x3   ? 3u
                             : op == IR::Opcode::CompositeConstructU32x2 ? 2u
                                                                         : 1u;
    const u32 n = std::min(spatial, offset_comps);
    const u32 coord_comps = spatial + (arrayed ? 1u : 0u);
    const auto component = [&](Id vec, u32 comps, Id scalar_type, u32 i) {
        return comps == 1 ? vec : ctx.OpCompositeExtract(scalar_type, vec, i);
    };
    // Mip level whose size the offset is measured in.
    Id level;
    if (Sirit::ValidId(lod)) {
        level = ctx.OpConvertFToS(ctx.S32[1], ctx.OpFloor(ctx.F32[1], lod));
    } else if (ctx.info.hw_stage == Shader::HwStage::Fragment) {
        Id spatial_coords = coords;
        if (coord_comps != spatial) {   // arrayed: 1D (x, layer) or 2D (x, y, layer)
            const Id x = ctx.OpCompositeExtract(ctx.F32[1], coords, 0);
            spatial_coords = spatial == 1 ? x
                                          : ctx.OpCompositeConstruct(ctx.F32[2], x,
                                                                     ctx.OpCompositeExtract(ctx.F32[1], coords, 1));
        }
        if (Promoted1D(texture)) {   // the image is 2D: (x, 0.5)
            spatial_coords = ctx.OpCompositeConstruct(ctx.F32[2], spatial_coords, ctx.ConstF32(0.5f));
        }
        const Id lod_info = ctx.OpImageQueryLod(ctx.F32[2], sampled_image, spatial_coords);
        level = ctx.OpConvertFToS(ctx.S32[1],
                                  ctx.OpFloor(ctx.F32[1], ctx.OpCompositeExtract(ctx.F32[1], lod_info, 0)));
    } else {
        level = ctx.ConstS32(0);
    }
    // A promoted 1D image (Promoted1D) is 2D: its size has one more component (x, 1[, layers]);
    // only x is used (n <= spatial = 1). The coordinates themselves are still 1D here.
    const u32 size_comps = coord_comps + (Promoted1D(texture) ? 1u : 0u);
    const Id size = ctx.OpImageQuerySizeLod(ctx.S32[size_comps], image, level);
    const Id offset_value = ctx.Def(offset);
    Id result = coords;
    for (u32 i = 0; i < n; ++i) {
        const Id dim = ctx.OpConvertSToF(ctx.F32[1], component(size, size_comps, ctx.S32[1], i));
        const Id off = ctx.OpConvertSToF(
            ctx.F32[1], ctx.OpBitcast(ctx.S32[1], component(offset_value, offset_comps, ctx.U32[1], i)));
        const Id shifted = ctx.OpFAdd(ctx.F32[1], component(coords, coord_comps, ctx.F32[1], i),
                                      ctx.OpFDiv(ctx.F32[1], off, dim));
        result = coord_comps == 1 ? shifted
                                  : ctx.OpCompositeInsert(ctx.F32[coord_comps], shifted, result, i);
    }
    return result;
}

void EmitImageArrayIndex(EmitContext& ctx, u32 binding, Id index) {
    if (binding < ctx.images.size()) {
        ctx.images[binding].current_index = index;
    }
}

Id EmitImageHandle(EmitContext& ctx, Id, Id) {
    UNREACHABLE_MSG("Unreachable instruction");
}

Id EmitImageSampleRaw(EmitContext& ctx, IR::Inst* inst, u32 handle, Id address1, Id address2,
                      Id address3, Id address4) {
    UNREACHABLE_MSG("Unreachable instruction");
}

Id EmitImageSampleImplicitLod(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id bias,
                              const IR::Value& offset) {
    const auto& texture = ctx.images[handle & 0xFFFF];
    const Id image = ctx.OpLoad(texture.image_type, ImagePointer(ctx, texture));
    const Id result_type = texture.data_types->Get(4);
    const Id sampler = ctx.OpLoad(ctx.sampler_type, ctx.samplers[handle >> 16]);
    const Id sampled_image = ctx.OpSampledImage(texture.sampled_type, image, sampler);
    ImageOperands operands;
    operands.Add(spv::ImageOperandsMask::Bias, bias);
    coords = FoldRuntimeOffset(ctx, texture, image, sampled_image, coords, offset, Id{});
    if (!IsRuntimeOffset(offset)) {
        operands.AddOffset(ctx, offset, false, Promoted1D(texture));
    }
    coords = Widen1DCoordsF(ctx, texture, coords);
    const Id sample = ctx.OpImageSampleImplicitLod(result_type, sampled_image, coords,
                                                   operands.mask, operands.operands);
    return texture.is_integer ? ctx.OpBitcast(ctx.F32[4], sample) : sample;
}

Id EmitImageSampleExplicitLod(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id lod,
                              const IR::Value& offset) {
    const auto& texture = ctx.images[handle & 0xFFFF];
    const Id image = ctx.OpLoad(texture.image_type, ImagePointer(ctx, texture));
    const Id result_type = texture.data_types->Get(4);
    const Id sampler = ctx.OpLoad(ctx.sampler_type, ctx.samplers[handle >> 16]);
    const Id sampled_image = ctx.OpSampledImage(texture.sampled_type, image, sampler);
    ImageOperands operands;
    operands.Add(spv::ImageOperandsMask::Lod, lod);
    coords = FoldRuntimeOffset(ctx, texture, image, sampled_image, coords, offset, lod);
    if (!IsRuntimeOffset(offset)) {
        operands.AddOffset(ctx, offset, false, Promoted1D(texture));
    }
    coords = Widen1DCoordsF(ctx, texture, coords);
    const Id sample = ctx.OpImageSampleExplicitLod(result_type, sampled_image, coords,
                                                   operands.mask, operands.operands);
    return texture.is_integer ? ctx.OpBitcast(ctx.F32[4], sample) : sample;
}

Id EmitImageSampleDrefImplicitLod(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id dref,
                                  Id bias, const IR::Value& offset) {
    const auto& texture = ctx.images[handle & 0xFFFF];
    const Id image = ctx.OpLoad(texture.image_type, ImagePointer(ctx, texture));
    const Id result_type = texture.data_types->Get(1);
    const Id sampler = ctx.OpLoad(ctx.sampler_type, ctx.samplers[handle >> 16]);
    const Id sampled_image = ctx.OpSampledImage(texture.sampled_type, image, sampler);
    ImageOperands operands;
    operands.Add(spv::ImageOperandsMask::Bias, bias);
    coords = FoldRuntimeOffset(ctx, texture, image, sampled_image, coords, offset, Id{});
    if (!IsRuntimeOffset(offset)) {
        operands.AddOffset(ctx, offset, false, Promoted1D(texture));
    }
    coords = Widen1DCoordsF(ctx, texture, coords);
    const Id sample = ctx.OpImageSampleDrefImplicitLod(result_type, sampled_image, coords, dref,
                                                       operands.mask, operands.operands);
    const Id sample_typed = texture.is_integer ? ctx.OpBitcast(ctx.F32[1], sample) : sample;
    // spartanport: ORBIS_LIGHTING_TEST=dref broadcasts the comparison result to every channel.
    const Id other = ctx.profile.dref_broadcast ? sample_typed : ctx.f32_zero_value;
    return ctx.OpCompositeConstruct(ctx.F32[4], sample_typed, other, other, other);
}

Id EmitImageSampleDrefExplicitLod(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id dref,
                                  Id lod, const IR::Value& offset) {
    const auto& texture = ctx.images[handle & 0xFFFF];
    const Id image = ctx.OpLoad(texture.image_type, ImagePointer(ctx, texture));
    const Id result_type = texture.data_types->Get(1);
    const Id sampler = ctx.OpLoad(ctx.sampler_type, ctx.samplers[handle >> 16]);
    const Id sampled_image = ctx.OpSampledImage(texture.sampled_type, image, sampler);
    ImageOperands operands;
    operands.Add(spv::ImageOperandsMask::Lod, lod);
    coords = FoldRuntimeOffset(ctx, texture, image, sampled_image, coords, offset, lod);
    if (!IsRuntimeOffset(offset)) {
        operands.AddOffset(ctx, offset, false, Promoted1D(texture));
    }
    coords = Widen1DCoordsF(ctx, texture, coords);
    const Id sample = ctx.OpImageSampleDrefExplicitLod(result_type, sampled_image, coords, dref,
                                                       operands.mask, operands.operands);
    const Id sample_typed = texture.is_integer ? ctx.OpBitcast(ctx.F32[1], sample) : sample;
    // spartanport: ORBIS_LIGHTING_TEST=dref broadcasts the comparison result to every channel.
    const Id other = ctx.profile.dref_broadcast ? sample_typed : ctx.f32_zero_value;
    return ctx.OpCompositeConstruct(ctx.F32[4], sample_typed, other, other, other);
}

Id EmitImageGather(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords,
                   const IR::Value& offset) {
    const auto& texture = ctx.images[handle & 0xFFFF];
    const Id image = ctx.OpLoad(texture.image_type, ImagePointer(ctx, texture));
    const Id result_type = texture.data_types->Get(4);
    const Id sampler = ctx.OpLoad(ctx.sampler_type, ctx.samplers[handle >> 16]);
    const Id sampled_image = ctx.OpSampledImage(texture.sampled_type, image, sampler);
    const u32 comp = inst->Flags<IR::TextureInstInfo>().gather_comp.Value();
    ImageOperands operands;
    operands.AddOffset(ctx, offset, true, Promoted1D(texture));
    coords = Widen1DCoordsF(ctx, texture, coords);
    const Id texels = ctx.OpImageGather(result_type, sampled_image, coords, ctx.ConstU32(comp),
                                        operands.mask, operands.operands);
    return texture.is_integer ? ctx.OpBitcast(ctx.F32[4], texels) : texels;
}

Id EmitImageGatherDref(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords,
                       const IR::Value& offset, Id dref) {
    const auto& texture = ctx.images[handle & 0xFFFF];
    const Id image = ctx.OpLoad(texture.image_type, ImagePointer(ctx, texture));
    const Id result_type = texture.data_types->Get(4);
    const Id sampler = ctx.OpLoad(ctx.sampler_type, ctx.samplers[handle >> 16]);
    const Id sampled_image = ctx.OpSampledImage(texture.sampled_type, image, sampler);
    ImageOperands operands;
    operands.AddOffset(ctx, offset, true, Promoted1D(texture));
    coords = Widen1DCoordsF(ctx, texture, coords);
    const Id texels = ctx.OpImageDrefGather(result_type, sampled_image, coords, dref, operands.mask,
                                            operands.operands);
    return texture.is_integer ? ctx.OpBitcast(ctx.F32[4], texels) : texels;
}

Id EmitImageQueryDimensions(EmitContext& ctx, IR::Inst* inst, u32 handle, Id lod, bool has_mips) {
    const auto& texture = ctx.images[handle & 0xFFFF];
    const Id image = ctx.OpLoad(texture.image_type, ImagePointer(ctx, texture));
    const auto sharp = ctx.info.images[handle & 0xFFFF].GetSharp(ctx.info);
    const Id zero = ctx.u32_zero_value;
    const auto mips{[&] { return has_mips ? ctx.OpImageQueryLevels(ctx.U32[1], image) : zero; }};
    const bool uses_lod{texture.view_type != AmdGpu::ImageType::Color2DMsaa && !texture.is_storage};
    const auto query{[&](Id type) {
        return uses_lod ? ctx.OpImageQuerySizeLod(type, image, lod)
                        : ctx.OpImageQuerySize(type, image);
    }};
    switch (texture.view_type) {
    case AmdGpu::ImageType::Color1D:
        if (Promoted1D(texture)) {   // 2D of height 1: (width, 1) -> width
            const Id width = ctx.OpCompositeExtract(ctx.U32[1], query(ctx.U32[2]), 0);
            return ctx.OpCompositeConstruct(ctx.U32[4], width, zero, zero, mips());
        }
        return ctx.OpCompositeConstruct(ctx.U32[4], query(ctx.U32[1]), zero, zero, mips());
    case AmdGpu::ImageType::Color1DArray:
        if (Promoted1D(texture)) {   // 2D array of height 1: (width, 1, layers) -> (width, layers)
            const Id size = query(ctx.U32[3]);
            return ctx.OpCompositeConstruct(ctx.U32[4], ctx.OpCompositeExtract(ctx.U32[1], size, 0),
                                            ctx.OpCompositeExtract(ctx.U32[1], size, 2), zero,
                                            mips());
        }
        [[fallthrough]];
    case AmdGpu::ImageType::Color2D:
    case AmdGpu::ImageType::Color2DMsaa:
        return ctx.OpCompositeConstruct(ctx.U32[4], query(ctx.U32[2]), zero, mips());
    case AmdGpu::ImageType::Color2DArray:
    case AmdGpu::ImageType::Color3D:
        return ctx.OpCompositeConstruct(ctx.U32[4], query(ctx.U32[3]), mips());
    default:
        UNREACHABLE_MSG("SPIR-V Instruction");
    }
}

Id EmitImageQueryLod(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords) {
    const auto& texture = ctx.images[handle & 0xFFFF];
    const Id image = ctx.OpLoad(texture.image_type, ImagePointer(ctx, texture));
    const Id sampler = ctx.OpLoad(ctx.sampler_type, ctx.samplers[handle >> 16]);
    const Id sampled_image = ctx.OpSampledImage(texture.sampled_type, image, sampler);
    const Id zero{ctx.f32_zero_value};
    coords = Widen1DCoordsF(ctx, texture, coords);
    return ctx.OpImageQueryLod(ctx.F32[2], sampled_image, coords);
}

Id EmitImageGradient(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id derivatives_dx,
                     Id derivatives_dy, const IR::Value& offset, const IR::Value& lod_clamp) {
    const auto& texture = ctx.images[handle & 0xFFFF];
    const Id image = ctx.OpLoad(texture.image_type, ImagePointer(ctx, texture));
    const Id result_type = texture.data_types->Get(4);
    const Id sampler = ctx.OpLoad(ctx.sampler_type, ctx.samplers[handle >> 16]);
    const Id sampled_image = ctx.OpSampledImage(texture.sampled_type, image, sampler);
    ImageOperands operands;
    operands.AddDerivatives(ctx, Widen1DDerivative(ctx, texture, derivatives_dx),
                            Widen1DDerivative(ctx, texture, derivatives_dy));
    operands.AddOffset(ctx, offset, false, Promoted1D(texture));
    coords = Widen1DCoordsF(ctx, texture, coords);
    const Id sample = ctx.OpImageSampleExplicitLod(result_type, sampled_image, coords,
                                                   operands.mask, operands.operands);
    return texture.is_integer ? ctx.OpBitcast(ctx.F32[4], sample) : sample;
}

Id EmitImageRead(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id lod, Id ms) {
    const auto& texture = ctx.images[handle & 0xFFFF];
    coords = Widen1DCoordsU(ctx, texture, coords);
    const Id color_type = texture.data_types->Get(4);
    ImageOperands operands;
    Id texel;
    if (!texture.is_storage) {
        const Id image = ctx.OpLoad(texture.image_type, ImagePointer(ctx, texture));
        if (texture.view_type == AmdGpu::ImageType::Color2DMsaa) {
            // GCN hardware wraps out-of-range MSAA sample indices
            if (Sirit::ValidId(ms)) {
                const Id sample_count = ctx.OpImageQuerySamples(ctx.U32[1], image);
                const Id wrapped_ms = ctx.OpUMod(ctx.U32[1], ms, sample_count);
                operands.Add(spv::ImageOperandsMask::Sample, wrapped_ms);
            }
        } else {
            if (Sirit::ValidId(ms)) {
                LOG_ERROR(Render_Recompiler, "image is not MS but ms operand is provided");
            }
            operands.Add(spv::ImageOperandsMask::Lod, lod);
            operands.Add(spv::ImageOperandsMask::Sample, ms);
        }
        texel = ctx.OpImageFetch(color_type, image, coords, operands.mask, operands.operands);
    } else {
        Id image_ptr = ImagePointer(ctx, texture);
        if (ctx.profile.supports_image_load_store_lod) {
            operands.Add(spv::ImageOperandsMask::Lod, lod);
        } else if (Sirit::ValidId(lod)) {
#if 1
            // It's confusing what interactions will cause this code path so leave it as
            // unreachable until a case is found.
            // Normally IMAGE_LOAD_MIP should translate -> OpImageFetch
            UNREACHABLE_MSG("Unsupported ImageRead with Lod");
#else
            LOG_WARNING(Render, "Fallback for ImageRead with LOD");
            ASSERT(texture.mip_fallback_mode == MipStorageFallbackMode::DynamicIndex);
            const Id single_image_ptr_type =
                ctx.TypePointer(spv::StorageClass::UniformConstant, texture.image_type);
            image_ptr = ctx.OpAccessChain(single_image_ptr_type, image_ptr, std::array{lod});
#endif
        }
        const Id image = ctx.OpLoad(texture.image_type, image_ptr);
        texel = ctx.OpImageRead(color_type, image, coords, operands.mask, operands.operands);
    }
    return texture.is_integer ? ctx.OpBitcast(ctx.F32[4], texel) : texel;
}

void EmitImageWrite(EmitContext& ctx, IR::Inst* inst, u32 handle, Id coords, Id lod, Id ms,
                    Id color) {
    const auto& texture = ctx.images[handle & 0xFFFF];
    coords = Widen1DCoordsU(ctx, texture, coords);
    Id image_ptr = ImagePointer(ctx, texture);
    const Id color_type = texture.data_types->Get(4);
    ImageOperands operands;
    operands.Add(spv::ImageOperandsMask::Sample, ms);
    if (ctx.profile.supports_image_load_store_lod) {
        operands.Add(spv::ImageOperandsMask::Lod, lod);
    } else if (Sirit::ValidId(lod)) {
        LOG_WARNING(Render, "Fallback for ImageWrite with LOD");
        ASSERT(texture.mip_fallback_mode == MipStorageFallbackMode::DynamicIndex);
        const Id single_image_ptr_type =
            ctx.TypePointer(spv::StorageClass::UniformConstant, texture.image_type);
        image_ptr = ctx.OpAccessChain(single_image_ptr_type, image_ptr, std::array{lod});
    }
    const Id image = ctx.OpLoad(texture.image_type, image_ptr);
    const Id texel = texture.is_integer ? ctx.OpBitcast(color_type, color) : color;
    ctx.OpImageWrite(image, coords, texel, operands.mask, operands.operands);
}

Id EmitCubeFaceIndex(EmitContext& ctx, IR::Inst* inst, Id cube_coords) {
    if (ctx.profile.supports_native_cube_calc) {
        return ctx.OpCubeFaceIndexAMD(ctx.F32[1], cube_coords);
    } else {
        UNREACHABLE_MSG("SPIR-V Instruction");
    }
}

} // namespace Shader::Backend::SPIRV
