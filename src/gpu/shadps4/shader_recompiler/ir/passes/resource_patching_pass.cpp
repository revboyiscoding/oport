// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cstdlib>
#include <limits>
#include <string_view>
#include <cstdio>
#include <unordered_set>
#include <boost/container/static_vector.hpp>
#include <magic_enum/magic_enum.hpp>
#include "shader_recompiler/info.h"
#include "shader_recompiler/ir/basic_block.h"
#include "shader_recompiler/ir/breadth_first_search.h"
#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/opcodes.h"
#include "shader_recompiler/ir/operand_helper.h"
#include "shader_recompiler/ir/passes/ir_passes.h"
#include "shader_recompiler/ir/passes/resource_pass.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/ir/reinterpret.h"
#include "shader_recompiler/profile.h"
#include "video_core/amdgpu/resource.h"

namespace Shader::Optimization {
namespace {

IR::Type BufferDataType(const IR::Inst& inst, const Profile& profile) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::LoadBufferU8:
    case IR::Opcode::StoreBufferU8:
        return IR::Type::U8;
    case IR::Opcode::LoadBufferU16:
    case IR::Opcode::StoreBufferU16:
        return IR::Type::U16;
    case IR::Opcode::LoadBufferU64:
    case IR::Opcode::StoreBufferU64:
    case IR::Opcode::BufferAtomicIAdd64:
    case IR::Opcode::BufferAtomicSMax64:
    case IR::Opcode::BufferAtomicSMin64:
    case IR::Opcode::BufferAtomicUMax64:
    case IR::Opcode::BufferAtomicUMin64:
        return IR::Type::U64;
    case IR::Opcode::BufferAtomicFMax32:
    case IR::Opcode::BufferAtomicFMin32:
        return profile.supports_buffer_fp32_atomic_min_max ? IR::Type::F32 : IR::Type::U32;
    case IR::Opcode::LoadBufferFormatF32:
    case IR::Opcode::StoreBufferFormatF32:
        // Formatted buffer loads can use a variety of types.
        return IR::Type::U32 | IR::Type::F32 | IR::Type::U16 | IR::Type::U8;
    default:
        return IR::Type::U32;
    }
}

u32 BufferAddressShift(const IR::Inst& inst, AmdGpu::DataFormat data_format) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::LoadBufferU8:
    case IR::Opcode::StoreBufferU8:
        return 0;
    case IR::Opcode::LoadBufferU16:
    case IR::Opcode::StoreBufferU16:
        return 1;
    case IR::Opcode::LoadBufferU64:
    case IR::Opcode::StoreBufferU64:
    case IR::Opcode::BufferAtomicIAdd64:
    case IR::Opcode::BufferAtomicSMax64:
    case IR::Opcode::BufferAtomicSMin64:
    case IR::Opcode::BufferAtomicUMax64:
    case IR::Opcode::BufferAtomicUMin64:
        return 3;
    case IR::Opcode::LoadBufferFormatF32:
    case IR::Opcode::StoreBufferFormatF32: {
        switch (data_format) {
        case AmdGpu::DataFormat::Format8:
            return 0;
        case AmdGpu::DataFormat::Format8_8:
        case AmdGpu::DataFormat::Format16:
            return 1;
        case AmdGpu::DataFormat::Format8_8_8_8:
        case AmdGpu::DataFormat::Format16_16:
        case AmdGpu::DataFormat::Format10_11_11:
        case AmdGpu::DataFormat::Format2_10_10_10:
        case AmdGpu::DataFormat::Format16_16_16_16:
        case AmdGpu::DataFormat::Format32:
        case AmdGpu::DataFormat::Format32_32:
        case AmdGpu::DataFormat::Format32_32_32:
        case AmdGpu::DataFormat::Format32_32_32_32:
            return 2;
        default:
            return 0;
        }
        break;
    }
    case IR::Opcode::ReadConstBuffer:
        // Provided address is already in dwords
        return 0;
    default:
        return 2;
    }
}

class Descriptors {
public:
    explicit Descriptors(Info& info_)
        : info{info_}, buffer_resources{info_.buffers}, image_resources{info_.images},
          sampler_resources{info_.samplers}, fmask_resources(info_.fmasks) {}

    u32 Add(const BufferResource& desc) {
        const u32 index{Add(buffer_resources, desc, [&desc](const auto& existing) {
            return desc.sharp_fetch == existing.sharp_fetch && desc.post_op == existing.post_op &&
                   desc.post_op_dw1_mask == existing.post_op_dw1_mask &&
                   desc.buffer_type == existing.buffer_type;
        })};
        auto& buffer = buffer_resources[index];
        buffer.used_types |= desc.used_types;
        buffer.is_written |= desc.is_written;
        buffer.is_formatted |= desc.is_formatted;
        return index;
    }

    u32 Add(const ImageResource& desc) {
        const u32 index{Add(image_resources, desc, [&desc](const auto& existing) {
            return desc.sharp_fetch == existing.sharp_fetch && desc.is_array == existing.is_array &&
                   desc.mip_fallback_mode == existing.mip_fallback_mode &&
                   desc.constant_mip_index == existing.constant_mip_index &&
                   desc.post_op == existing.post_op && desc.array_count == existing.array_count &&
                   desc.array_dword_mask == existing.array_dword_mask &&
                   desc.array_wg_shift == existing.array_wg_shift &&
                   desc.array_wg_comp == existing.array_wg_comp;
        })};
        auto& image = image_resources[index];
        image.is_atomic |= desc.is_atomic;
        image.is_written |= desc.is_written;
        image.needs_native |= desc.needs_native;
        return index;
    }

    u32 Add(const SamplerResource& desc) {
        const u32 index{Add(sampler_resources, desc, [this, &desc](const auto& existing) {
            return desc.sharp_fetch == existing.sharp_fetch && desc.post_op == existing.post_op &&
                   desc.post_op_tsharp_dw3_off == existing.post_op_tsharp_dw3_off &&
                   desc.is_depth == existing.is_depth;
        })};
        return index;
    }

    u32 Add(const FMaskResource& desc) {
        u32 index = Add(fmask_resources, desc, [&desc](const auto& existing) {
            return desc.sharp_idx == existing.sharp_idx;
        });
        return index;
    }

private:
    template <typename Descriptors, typename Descriptor, typename Func>
    static u32 Add(Descriptors& descriptors, const Descriptor& desc, Func&& pred) {
        const auto it{std::ranges::find_if(descriptors, pred)};
        if (it != descriptors.end()) {
            return static_cast<u32>(std::distance(descriptors.begin(), it));
        }
        descriptors.push_back(desc);
        return static_cast<u32>(descriptors.size()) - 1;
    }

    const Info& info;
    BufferResourceList& buffer_resources;
    ImageResourceList& image_resources;
    SamplerResourceList& sampler_resources;
    FMaskResourceList& fmask_resources;
};

} // Anonymous namespace

using SharpSources = boost::container::small_vector<const IR::Inst*, 4>;

// orbisport (2026-11-14): unresolved sharps are counted per shader and kind, and summarized once
// per shader at the end of the pass (the per-dword warning gave 12,304 lines without the shader).
// Such a resource is bound as null: the shader reads nothing from it.
static thread_local u32* t_unresolved_counter = nullptr;
static thread_local const char* t_unresolved_source = "";

SharpLocation SharpLocationFromSource(const IR::Inst* inst) {
    SharpLocation location{};
    if (inst->GetOpcode() == IR::Opcode::GetUserData) {
        return static_cast<SharpLocation>(inst->Arg(0).ScalarReg());
    } else if (inst->GetOpcode() == IR::Opcode::ReadConstBuffer) {
        location = inst->Flags<IR::BufferInstInfo>().flatbuf_off_dw;
    } else {
        location = inst->Flags<SharpLocation>();
    }
    if (location == 0) {
        if (t_unresolved_counter) {
            ++*t_unresolved_counter;
            t_unresolved_source = std::string_view(magic_enum::enum_name(inst->GetOpcode())).data();
        } else {
            LOG_WARNING(Render_Recompiler, "Sharp source was not flatenned");
        }
        return UNKNOWN_LOCATION;
    }
    return location;
}

template <typename T>
SharpFetch<T> ConstructSharpFetch(const SharpReference& sharp) {
    SharpFetch<T> sharp_fetch{};
    for (u32 i = 0; i < sharp.num_dwords; i++) {
        auto dword = sharp.dwords[i];
        if (dword.IsImmediate()) {
            sharp_fetch.immediates[i] = dword.U32();
        } else {
            sharp_fetch.offsets[i] = SharpLocationFromSource(dword.Inst());
            sharp_fetch.load_mask |= (1 << i);
        }
    }
    return sharp_fetch;
}

void PatchBufferSharp(const ResourceDiscovery& resource, Info& info, Descriptors& descriptors,
                      const Profile& profile) {
    IR::Inst& inst = *resource.user;

    const u32 buffer_binding = descriptors.Add(BufferResource{
        .sharp_fetch = ConstructSharpFetch<AmdGpu::Buffer>(resource.sharps[0]),
        .used_types = BufferDataType(inst, profile),
        .buffer_type = BufferType::Guest,
        .is_written = IsBufferStore(inst),
        .is_formatted = inst.GetOpcode() == IR::Opcode::LoadBufferFormatF32 ||
                        inst.GetOpcode() == IR::Opcode::StoreBufferFormatF32,
        .post_op = resource.sharps[0].post_op,
        .post_op_dw1_mask = resource.sharps[0].post_op_data.dw1_mask,
    });

    // Replace handle with binding index in buffer resource list.
    IR::IREmitter ir{*inst.GetParent(), IR::Block::InstructionList::s_iterator_to(inst)};
    inst.SetArg(0, ir.Imm32(buffer_binding));
}

void PatchImageSharp(const ResourceDiscovery& resource, Info& info, Descriptors& descriptors,
                     const Profile& profile) {
    IR::Inst& inst = *resource.user;

    // Read image sharp.
    const auto inst_info = inst.Flags<IR::TextureInstInfo>();
    const bool is_atomic = IsImageAtomicInstruction(inst);
    const bool is_written = inst.GetOpcode() == IR::Opcode::ImageWrite || is_atomic;
    // ImageRead with !is_written gets emitted as OpImageFetch with LOD operand, doesn't
    // need fallback (TODO is this 100% true?)
    const bool needs_mip_storage_fallback =
        inst_info.has_lod && is_written && !profile.supports_image_load_store_lod;
    const auto opcode = inst.GetOpcode();
    const bool normalized_sample =
        (opcode == IR::Opcode::ImageSampleRaw || opcode == IR::Opcode::ImageSampleImplicitLod ||
         opcode == IR::Opcode::ImageSampleExplicitLod ||
         opcode == IR::Opcode::ImageSampleDrefImplicitLod ||
         opcode == IR::Opcode::ImageSampleDrefExplicitLod || opcode == IR::Opcode::ImageGather ||
         opcode == IR::Opcode::ImageGatherDref || opcode == IR::Opcode::ImageGradient ||
         opcode == IR::Opcode::ImageQueryLod) &&
        !inst_info.has_offset && !inst_info.is_unnormalized;
    ImageResource image_res = {
        .sharp_fetch = ConstructSharpFetch<AmdGpu::Image>(resource.sharps[0]),
        .is_depth = bool(inst_info.is_depth),
        .is_atomic = is_atomic,
        .is_array = bool(inst_info.is_array),
        .is_written = is_written,
        .is_r128 = bool(inst_info.is_r128),
        .needs_native = !normalized_sample,
        .post_op = resource.sharps[0].post_op,
    };
    // orbisport (2026-11-15): T# dwords read in a loop (FlattenExtendedUserdataPass copied them for
    // counter = 0..N-1): an N-element image array indexed by that counter.
    const IR::Inst* array_counter = nullptr;
    for (u32 i = 0; i < resource.sharps[0].num_dwords; ++i) {
        const auto dword = resource.sharps[0].dwords[i];
        if (dword.IsImmediate()) {
            continue;
        }
        const auto it = info.srt_array_reads.find(dword.Inst());
        if (it == info.srt_array_reads.end()) {
            continue;
        }
        if ((array_counter && array_counter != it->second.counter) ||
            (image_res.array_count > 1 && image_res.array_count != it->second.count)) {
            array_counter = nullptr;   // two different loops in one T#: not handled
            image_res.array_count = 1;
            image_res.array_dword_mask = 0;
            image_res.array_wg_shift = 0xFF;
            image_res.array_wg_comp = 0;
            break;
        }
        array_counter = it->second.counter;
        image_res.array_count = it->second.count;
        image_res.array_dword_mask |= static_cast<u8>(1u << i);
        // per-workgroup T# (WorkgroupId >> s): the CPU binds elements past the dispatch null
        image_res.array_wg_shift = it->second.wg_shift;
        image_res.array_wg_comp = it->second.wg_comp;
    }

    auto image = image_res.GetSharp(info);
    ASSERT(image.GetType() != AmdGpu::ImageType::Invalid);

    if (needs_mip_storage_fallback) {
        // If the mip level to IMAGE_(LOAD/STORE)_MIP is a constant, set up ImageResource
        // so that we will only bind a single level.
        // If index is dynamic, we will bind levels as an array
        const auto view_type = image.GetViewType(image_res.is_array);

        IR::Inst* body = inst.Arg(1).Inst();
        const auto lod_arg = [&] -> IR::Value {
            switch (view_type) {
            case AmdGpu::ImageType::Color1D: // x, [lod]
                return body->Arg(1);
            case AmdGpu::ImageType::Color1DArray: // x, slice, [lod]
            case AmdGpu::ImageType::Color2D:      // x, y, [lod]
                return body->Arg(2);
            case AmdGpu::ImageType::Color2DArray: // x, y, slice, [lod]
            case AmdGpu::ImageType::Color3D:      // x, y, z, [lod]
                return body->Arg(3);
            case AmdGpu::ImageType::Color2DMsaa:
            case AmdGpu::ImageType::Color2DMsaaArray:
            default:
                UNREACHABLE_MSG("Invalid image type {}", view_type);
            }
        }();

        if (lod_arg.IsImmediate()) {
            image_res.mip_fallback_mode = MipStorageFallbackMode::ConstantIndex;
            image_res.constant_mip_index = lod_arg.U32();
        } else {
            image_res.mip_fallback_mode = MipStorageFallbackMode::DynamicIndex;
        }
        if (image_res.mip_fallback_mode != MipStorageFallbackMode::None) {
            image_res.array_count = 1;   // mip arrays and T# arrays do not combine
            image_res.array_dword_mask = 0;
            image_res.array_wg_shift = 0xFF;
            image_res.array_wg_comp = 0;
            array_counter = nullptr;
        }
    }

    // Patch image instruction if image is FMask.
    if (AmdGpu::IsFmask(image.GetDataFmt())) {
        ASSERT_MSG(!is_written, "FMask storage instructions are not supported");

        IR::IREmitter ir{*inst.GetParent(), IR::Block::InstructionList::s_iterator_to(inst)};
        switch (inst.GetOpcode()) {
        case IR::Opcode::ImageRead:
        case IR::Opcode::ImageSampleRaw: {
            IR::F32 fmaskx = ir.BitCast<IR::F32>(ir.Imm32(0x76543210));
            IR::F32 fmasky = ir.BitCast<IR::F32>(ir.Imm32(0xfedcba98));
            inst.ReplaceUsesWith(ir.CompositeConstruct(fmaskx, fmasky));
            return;
        }
        case IR::Opcode::ImageQueryLod:
            inst.ReplaceUsesWith(ir.Imm32(1));
            return;
        case IR::Opcode::ImageQueryDimensions: {
            IR::Value dims = ir.CompositeConstruct(ir.Imm32(static_cast<u32>(image.width)),  // x
                                                   ir.Imm32(static_cast<u32>(image.height)), // y
                                                   ir.Imm32(1), ir.Imm32(1)); // depth, mip
            inst.ReplaceUsesWith(dims);

            // Track FMask resource to do specialization.
            descriptors.Add(FMaskResource{
                .sharp_idx = SharpLocationFromSource(resource.sharps[0].dwords[0].Inst()),
            });
            return;
        }
        default:
            UNREACHABLE_MSG("Can't patch fmask instruction {}", inst.GetOpcode());
        }
    }

    u32 image_binding = descriptors.Add(image_res);

    IR::IREmitter ir{*inst.GetParent(), IR::Block::InstructionList::s_iterator_to(inst)};

    // The loop counter as an operand of an IR instruction right before the image instruction:
    // the passes after this one lower Phis to registers and rebuild SSA (new Phi instructions),
    // which keeps operands correct but not a pointer to the old Phi (it ended up Void).
    if (image_res.array_count > 1 && array_counter && image_binding < info.image_array_index.size()) {
        info.image_array_index[image_binding] = array_counter;   // marks "is a T# array"
        IR::U32 element{IR::Value{const_cast<IR::Inst*>(array_counter)}};
        if (image_res.array_wg_shift != 0xFF) {
            // WorkgroupId >> s can exceed the copies the walker made (a dispatch larger than
            // array_count << s): stay inside the array (the last element; never out of range).
            element = ir.UMin(element, ir.Imm32(u32(image_res.array_count) - 1));
        }
        ir.ImageArrayIndex(ir.Imm32(image_binding), element);
    }

    if (inst.GetOpcode() == IR::Opcode::ImageSampleRaw) {
        auto& lod_prod = resource.sharps[1].post_op_data.lod_prod;
        const u32 sampler_binding = descriptors.Add(SamplerResource{
            .sharp_fetch = ConstructSharpFetch<AmdGpu::Sampler>(resource.sharps[1]),
            .post_op = resource.sharps[1].post_op,
            .post_op_tsharp_dw3_off =
                lod_prod.IsEmpty() ? UNKNOWN_LOCATION : SharpLocationFromSource(lod_prod.Inst()),
            .is_depth = bool(inst_info.is_depth), // true for the _C (compare) opcodes
        });
        inst.SetArg(0, ir.Imm32(image_binding | sampler_binding << 16));
    } else {
        inst.SetArg(0, ir.Imm32(image_binding));
    }
}

static IR::Value IsMbcntWithExec(IR::Value value, bool is_hi, IR::U1 exec) {
    if (value.IsImmediate()) {
        return {};
    }
    const IR::Inst* inst = value.Inst();
    if (inst->GetOpcode() != IR::Opcode::MaskedBitCount32 || inst->Arg(0).IsImmediate() ||
        inst->Arg(2).U1() != is_hi) {
        return {};
    }
    IR::Inst* prod = inst->Arg(0).Inst();
    if (prod->GetOpcode() != IR::Opcode::CompositeExtractU32x2 || prod->Arg(0).IsImmediate() ||
        prod->Arg(1).U32() != is_hi) {
        return {};
    }
    prod = prod->Arg(0).Inst();
    if (prod->GetOpcode() != IR::Opcode::UnpackUint2x32 || prod->Arg(0).IsImmediate()) {
        return {};
    }
    prod = prod->Arg(0).Inst();
    if (prod->GetOpcode() != IR::Opcode::Ballot || (prod->Arg(0) != exec && !is_hi)) {
        return {};
    }
    return inst->Arg(1);
}

static IR::Use FindUniqueUser(IR::Inst* inst, auto&& pred) {
    IR::Use picked{};
    for (auto& use : inst->Uses()) {
        if (pred(use.user)) {
            ASSERT(!picked.user);
            picked = use;
        }
    }
    ASSERT(picked.user);
    return picked;
}

static void RemoveAppendBufferLaneOffset(IR::Inst& vx) {
    // Attempt to detect either of the following patterns and
    // remove the lane id addition/subtraction to ds instruction.
    //
    // ds_append       vX gds
    // v_mbcnt_hi_u32_b32 vY, exec_hi, vX
    // v_mbcnt_lo_u32_b32 idx, exec_lo, vY
    //
    // v_mbcnt_hi_u32_b32 vY, exec_hi, 0
    // v_mbcnt_lo_u32_b32 vZ, exec_lo, vY
    // ds_append       vX gds
    // v_add_i32       idx, vcc, vX, vZ
    //
    // ds_consume      vX gds
    // v_mbcnt_hi_u32_b32 vY, exec_hi, 0
    // v_mbcnt_lo_u32_b32 vZ, exec_lo, vY
    // v_sub_i32       vK, vcc, vX, vZ
    // v_subrev_i32    idx, vcc, 1, vK / v_add_i32    idx, vcc, -1, vK
    //
    // ds_consume      vX gds
    // v_mbcnt_hi_u32_b32 vY, exec_hi, 0
    // v_mbcnt_lo_u32_b32 vZ, exec_lo, vY
    // v_add_i32       vK, vcc, -1, vX
    // v_sub_i32       idx, vcc, vK, vZ

    IR::U1 exec{vx.Arg(1)};
    const auto uses = vx.Uses();
    for (auto use : uses) {
        const auto& [user, operand] = use;
        if (user->GetOpcode() == IR::Opcode::MaskedBitCount32) {
            // First pattern
            ASSERT(vx.GetOpcode() == IR::Opcode::DataAppend);
            IR::Inst* vy = user;
            auto vx_2 = IsMbcntWithExec(IR::Value{vy}, true, exec);
            ASSERT(!vx_2.IsEmpty() && vx_2 == IR::Value{&vx});
            const auto [idx, operand] = FindUniqueUser(vy, [](const IR::Inst* inst) {
                return inst->GetOpcode() == IR::Opcode::MaskedBitCount32;
            });
            auto vy_2 = IsMbcntWithExec(IR::Value{idx}, false, exec);
            ASSERT(!vy_2.IsEmpty() && vy_2 == IR::Value{vy});
            idx->ReplaceUsesWithAndRemove(IR::Value{&vx});
            continue;
        }
        if (user->GetOpcode() != IR::Opcode::IAdd32 && user->GetOpcode() != IR::Opcode::ISub32) {
            continue;
        }
        const auto other = user->Arg(1 - operand);
        if (other.IsImmediate()) {
            ASSERT_MSG(other.U32() == 1u || other.U32() == std::numeric_limits<u32>::max() &&
                                                vx.GetOpcode() == IR::Opcode::DataConsume,
                       "Unexpected constant offset {} to DataConsume result", other.U32());
            use = FindUniqueUser(user, [](const IR::Inst* inst) {
                return inst->GetOpcode() == IR::Opcode::IAdd32 ||
                       inst->GetOpcode() == IR::Opcode::ISub32;
            });
        }

        // Other patterns
        auto vz = user->Arg(1 - operand);
        auto vy = IsMbcntWithExec(vz, false, exec);
        ASSERT(!vy.IsEmpty() && !vy.IsImmediate());
        auto zero_const = IsMbcntWithExec(vy, true, exec);
        ASSERT(!zero_const.IsEmpty() && zero_const.IsImmediate() && zero_const.U32() == 0u);
        vz.Inst()->ReplaceUsesWithAndRemove(IR::Value{u32{0u}});
    }
}

void PatchGlobalDataShareAccess(IR::Inst& inst, Info& info, Descriptors& descriptors,
                                const Profile& profile) {
    const u32 binding = descriptors.Add(BufferResource{
        .used_types = IR::Type::U32,
        .buffer_type = BufferType::GdsBuffer,
        .is_written = true,
    });

    IR::IREmitter ir{*inst.GetParent(), IR::Block::InstructionList::s_iterator_to(inst)};

    if (inst.GetOpcode() == IR::Opcode::DataAppend || inst.GetOpcode() == IR::Opcode::DataConsume) {
        RemoveAppendBufferLaneOffset(inst);
        const IR::Value replacement =
            inst.GetOpcode() == IR::Opcode::DataAppend
                ? ir.BufferAtomicIAdd(ir.Imm32(binding), inst.Arg(0), ir.Imm32(1u), {})
                : ir.BufferAtomicISub(ir.Imm32(binding), inst.Arg(0), ir.Imm32(1u), {});
        inst.ReplaceUsesWithAndRemove(replacement);
        return;
    }

    // Convert shared memory opcode to storage buffer atomic to GDS buffer.
    auto& buffer = info.buffers[binding];
    const IR::U32 offset = IR::U32{inst.Arg(0)};
    const IR::U32 address_words = ir.ShiftRightLogical(offset, ir.Imm32(1));
    const IR::U32 address_dwords = ir.ShiftRightLogical(offset, ir.Imm32(2));
    const IR::U32 address_qwords = ir.ShiftRightLogical(offset, ir.Imm32(3));
    const IR::U32 handle = ir.Imm32(binding);
    switch (inst.GetOpcode()) {
    case IR::Opcode::SharedAtomicIAdd32:
        inst.ReplaceUsesWith(ir.BufferAtomicIAdd(handle, address_dwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicIAdd64:
        inst.ReplaceUsesWith(ir.BufferAtomicIAdd(handle, address_qwords, IR::U64{inst.Arg(1)}, {}));
        break;
    case IR::Opcode::SharedAtomicISub32:
        inst.ReplaceUsesWith(ir.BufferAtomicISub(handle, address_dwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicSMin32:
    case IR::Opcode::SharedAtomicUMin32: {
        const bool is_signed = inst.GetOpcode() == IR::Opcode::SharedAtomicSMin32;
        inst.ReplaceUsesWith(
            ir.BufferAtomicIMin(handle, address_dwords, inst.Arg(1), is_signed, {}));
        break;
    }
    case IR::Opcode::SharedAtomicSMax32:
    case IR::Opcode::SharedAtomicUMax32: {
        const bool is_signed = inst.GetOpcode() == IR::Opcode::SharedAtomicSMax32;
        inst.ReplaceUsesWith(
            ir.BufferAtomicIMax(handle, address_dwords, inst.Arg(1), is_signed, {}));
        break;
    }
    case IR::Opcode::SharedAtomicInc32:
        inst.ReplaceUsesWith(ir.BufferAtomicInc(handle, address_dwords, {}));
        break;
    case IR::Opcode::SharedAtomicDec32:
        inst.ReplaceUsesWith(ir.BufferAtomicDec(handle, address_dwords, {}));
        break;
    case IR::Opcode::SharedAtomicAnd32:
        inst.ReplaceUsesWith(ir.BufferAtomicAnd(handle, address_dwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicOr32:
        inst.ReplaceUsesWith(ir.BufferAtomicOr(handle, address_dwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicXor32:
        inst.ReplaceUsesWith(ir.BufferAtomicXor(handle, address_dwords, inst.Arg(1), {}));
        break;
    case IR::Opcode::SharedAtomicCmpSwap32:
        // Args are (address, value, cmp_value)
        inst.ReplaceUsesWith(
            ir.BufferAtomicCmpSwap(handle, address_dwords, inst.Arg(1), inst.Arg(2), {}));
        break;
    case IR::Opcode::LoadSharedU16: {
        inst.ReplaceUsesWith(ir.LoadBufferU16(handle, address_words, {}));
        buffer.used_types |= IR::Type::U16;
        break;
    }
    case IR::Opcode::LoadSharedU32:
        inst.ReplaceUsesWith(ir.LoadBufferU32(1, handle, address_dwords, {}));
        break;
    case IR::Opcode::LoadSharedU64: {
        inst.ReplaceUsesWith(ir.LoadBufferU64(handle, address_qwords, {}));
        buffer.used_types |= IR::Type::U64;
        break;
    }
    case IR::Opcode::WriteSharedU16: {
        ir.StoreBufferU16(handle, address_words, IR::U16{inst.Arg(1)}, {});
        inst.Invalidate();
        buffer.used_types |= IR::Type::U16;
        break;
    }
    case IR::Opcode::WriteSharedU32:
        ir.StoreBufferU32(1, handle, address_dwords, inst.Arg(1), {});
        inst.Invalidate();
        break;
    case IR::Opcode::WriteSharedU64: {
        ir.StoreBufferU64(handle, address_qwords, IR::U64{inst.Arg(1)}, {});
        inst.Invalidate();
        buffer.used_types |= IR::Type::U64;
        break;
    }
    default:
        UNREACHABLE_MSG("Unexpected opcode {}", inst.GetOpcode());
    }
}

IR::U32 CalculateBufferAddress(IR::IREmitter& ir, const IR::Inst& inst, const Info& info,
                               const AmdGpu::Buffer& buffer, u32 stride) {
    const auto inst_info = inst.Flags<IR::BufferInstInfo>();
    const u32 inst_offset = inst_info.inst_offset.Value();
    const auto is_inst_typed = inst_info.inst_data_fmt != AmdGpu::DataFormat::FormatInvalid;
    const auto data_format = is_inst_typed
                                 ? AmdGpu::RemapDataFormat(inst_info.inst_data_fmt.Value())
                                 : buffer.GetDataFmt();
    const u32 shift = BufferAddressShift(inst, data_format);
    const u32 mask = (1 << shift) - 1;
    const IR::U32 soffset = IR::GetBufferSOffsetArg(&inst);

    // If address calculation is of the form "index * const_stride + offset" with offset constant
    // and both const_stride and offset are divisible with the element size, apply shift directly.
    if (inst_info.index_enable && !inst_info.voffset_enable && soffset.IsImmediate() &&
        !buffer.swizzle_enable && !buffer.add_tid_enable && (stride & mask) == 0) {
        const u32 total_offset = soffset.U32() + inst_offset;
        if ((total_offset & mask) == 0) {
            // buffer_offset = index * (const_stride >> shift) + (offset >> shift)
            const IR::U32 index = IR::GetBufferIndexArg(&inst);
            return ir.IAdd(ir.IMul(index, ir.Imm32(stride >> shift)),
                           ir.Imm32(total_offset >> shift));
        }
    }

    // index = (inst_idxen ? vgpr_index : 0) + (const_add_tid_enable ? thread_id[5:0] : 0)
    IR::U32 index = ir.Imm32(0U);
    if (inst_info.index_enable) {
        const IR::U32 vgpr_index = IR::GetBufferIndexArg(&inst);
        index = ir.IAdd(index, vgpr_index);
    }
    if (buffer.add_tid_enable) {
        // orbisport (2026-11-14): allowed in every stage, as in compute (Ghost of Tsushima's opening
        // cutscene stopped on "not supported outside of compute"). The index gets the lane in the
        // subgroup, as compute already does; typically per-thread scratch, where any slot per lane
        // works as long as the same lane writes and reads it.
        const IR::U32 thread_id{ir.LaneId()};
        index = ir.IAdd(index, thread_id);
    }
    // offset = (inst_offen ? vgpr_offset : 0) + inst_offset
    IR::U32 offset = ir.Imm32(inst_offset);
    offset = ir.IAdd(offset, soffset);
    if (inst_info.voffset_enable) {
        const IR::U32 voffset = IR::GetBufferVOffsetArg(&inst);
        offset = ir.IAdd(offset, voffset);
    }
    const IR::U32 const_stride = ir.Imm32(stride);
    IR::U32 buffer_offset;
    if (buffer.swizzle_enable) {
        const IR::U32 const_index_stride = ir.Imm32(buffer.GetIndexStride());
        const IR::U32 const_element_size = ir.Imm32(buffer.GetElementSize());
        // index_msb = index / const_index_stride
        const IR::U32 index_msb{ir.IDiv(index, const_index_stride)};
        // index_lsb = index % const_index_stride
        const IR::U32 index_lsb{ir.IMod(index, const_index_stride)};
        // offset_msb = offset / const_element_size
        const IR::U32 offset_msb{ir.IDiv(offset, const_element_size)};
        // offset_lsb = offset % const_element_size
        const IR::U32 offset_lsb{ir.IMod(offset, const_element_size)};
        // buffer_offset =
        //     (index_msb * const_stride + offset_msb * const_element_size) * const_index_stride
        //     + index_lsb * const_element_size + offset_lsb
        const IR::U32 buffer_offset_msb = ir.IMul(
            ir.IAdd(ir.IMul(index_msb, const_stride), ir.IMul(offset_msb, const_element_size)),
            const_index_stride);
        const IR::U32 buffer_offset_lsb =
            ir.IAdd(ir.IMul(index_lsb, const_element_size), offset_lsb);
        buffer_offset = ir.IAdd(buffer_offset_msb, buffer_offset_lsb);
    } else {
        // buffer_offset = index * const_stride + offset
        buffer_offset = ir.IAdd(ir.IMul(index, const_stride), offset);
    }
    if (shift != 0) {
        buffer_offset = ir.ShiftRightLogical(buffer_offset, ir.Imm32(shift));
    }
    return buffer_offset;
}

void PatchBufferArgs(IR::Inst& inst, Info& info) {
    const auto handle = inst.Arg(0);
    const auto buffer_res = info.buffers[handle.U32()];
    const auto buffer = buffer_res.GetSharp(info);

    // Address of constant buffer reads can be calculated at IR emission time.
    if (inst.GetOpcode() == IR::Opcode::ReadConstBuffer) {
        return;
    }

    IR::IREmitter ir{*inst.GetParent(), IR::Block::InstructionList::s_iterator_to(inst)};
    inst.SetArg(IR::LoadBufferArgs::Address,
                CalculateBufferAddress(ir, inst, info, buffer, buffer.stride));
}

IR::Value FixCubeCoords(IR::IREmitter& ir, const AmdGpu::Image& image, const IR::Value& x,
                        const IR::Value& y, const IR::Value& face) {
    if (!image.IsCube()) {
        return ir.CompositeConstruct(x, y, face);
    }
    // AMD cube math results in coordinates in the range [1.0, 2.0]. We need
    // to convert this to the range [0.0, 1.0] to get correct results.
    const auto fixed_x = ir.FPSub(IR::F32{x}, ir.Imm32(1.f));
    const auto fixed_y = ir.FPSub(IR::F32{y}, ir.Imm32(1.f));
    const auto fixed_face =
        ir.FPFma(ir.FPFloor(ir.FPDiv(IR::F32{face}, ir.Imm32(8.f))), ir.Imm32(-2.f), IR::F32{face});
    return ir.CompositeConstruct(fixed_x, fixed_y, fixed_face);
}

void PatchImageSampleArgs(IR::Inst& inst, Info& info, const ImageResource& image_res,
                          const AmdGpu::Image& image) {
    const auto handle = inst.Arg(0);
    const auto& sampler_res = info.samplers[(handle.U32() >> 16) & 0xFFFF];
    const auto sampler = sampler_res.GetSharp(info);

    IR::IREmitter ir{*inst.GetParent(), IR::Block::InstructionList::s_iterator_to(inst)};
    const auto inst_info = inst.Flags<IR::TextureInstInfo>();
    const auto view_type = image.GetViewType(image_res.is_array);

    IR::Inst* body1 = inst.Arg(2).Inst();
    IR::Inst* body2 = inst.Arg(3).Inst();
    IR::Inst* body3 = inst.Arg(4).Inst();
    IR::F32 body4 = IR::F32{inst.Arg(5)};
    const auto get_addr_reg = [&](u32 index) -> IR::F32 {
        if (index <= 3) {
            return IR::F32{body1->Arg(index)};
        }
        if (index >= 4 && index <= 7) {
            return IR::F32{body2->Arg(index - 4)};
        }
        if (index >= 8 && index <= 11) {
            return IR::F32{body3->Arg(index - 8)};
        }
        if (index == 12) {
            return body4;
        }
        UNREACHABLE();
    };
    u32 addr_reg = 0;

    // Load first address components as denoted in 8.2.4 VGPR Usage Sea Islands Series Instruction
    // Set Architecture
    const IR::Value offset = [&] -> IR::Value {
        if (!inst_info.has_offset) {
            return IR::U32{};
        }

        // The offsets are six-bit signed integers: X=[5:0], Y=[13:8], and Z=[21:16].
        IR::Value arg = get_addr_reg(addr_reg++);
        if (const IR::Inst* offset_inst = arg.TryInst()) {
            ASSERT(offset_inst->GetOpcode() == IR::Opcode::BitCastF32U32);
            arg = offset_inst->Arg(0);
        }

        const auto read = [&](u32 off) -> IR::U32 {
            if (arg.IsImmediate()) {
                const u32 imm =
                    arg.Type() == IR::Type::F32 ? std::bit_cast<u32>(arg.F32()) : arg.U32();
                const u16 comp = (imm >> off) & 0x3F;
                return ir.Imm32(s32(comp << 26) >> 26);
            }
            return ir.BitFieldExtract(IR::U32{arg}, ir.Imm32(off), ir.Imm32(6), true);
        };

        switch (view_type) {
        case AmdGpu::ImageType::Color1D:
        case AmdGpu::ImageType::Color1DArray:
            return read(0);
        case AmdGpu::ImageType::Color2D:
        case AmdGpu::ImageType::Color2DMsaa:
        case AmdGpu::ImageType::Color2DArray:
            return ir.CompositeConstruct(read(0), read(8));
        case AmdGpu::ImageType::Color3D:
            return ir.CompositeConstruct(read(0), read(8), read(16));
        default:
            UNREACHABLE();
        }
    }();
    const IR::F32 bias = inst_info.has_bias ? get_addr_reg(addr_reg++) : IR::F32{};
    const IR::F32 dref = inst_info.is_depth ? get_addr_reg(addr_reg++) : IR::F32{};
    const auto [derivatives_dx, derivatives_dy] = [&] -> std::pair<IR::Value, IR::Value> {
        if (!inst_info.has_derivatives) {
            return {};
        }
        switch (view_type) {
        case AmdGpu::ImageType::Color1D:
        case AmdGpu::ImageType::Color1DArray:
            // du/dx, du/dy
            addr_reg = addr_reg + 2;
            return {get_addr_reg(addr_reg - 2), get_addr_reg(addr_reg - 1)};
        case AmdGpu::ImageType::Color2D:
        case AmdGpu::ImageType::Color2DMsaa:
        case AmdGpu::ImageType::Color2DArray:
            // (du/dx, dv/dx), (du/dy, dv/dy)
            addr_reg = addr_reg + 4;
            return {ir.CompositeConstruct(get_addr_reg(addr_reg - 4), get_addr_reg(addr_reg - 3)),
                    ir.CompositeConstruct(get_addr_reg(addr_reg - 2), get_addr_reg(addr_reg - 1))};
        case AmdGpu::ImageType::Color3D:
            // (du/dx, dv/dx, dw/dx), (du/dy, dv/dy, dw/dy)
            addr_reg = addr_reg + 6;
            return {ir.CompositeConstruct(get_addr_reg(addr_reg - 6), get_addr_reg(addr_reg - 5),
                                          get_addr_reg(addr_reg - 4)),
                    ir.CompositeConstruct(get_addr_reg(addr_reg - 3), get_addr_reg(addr_reg - 2),
                                          get_addr_reg(addr_reg - 1))};
        default:
            UNREACHABLE();
        }
    }();

    const bool is_msaa = view_type == AmdGpu::ImageType::Color2DMsaa ||
                         view_type == AmdGpu::ImageType::Color2DMsaaArray;
    const bool unnormalized = sampler.force_unnormalized || inst_info.is_unnormalized;
    const bool needs_dimentions = (!is_msaa && unnormalized) || (is_msaa && !unnormalized);
    const auto dimensions =
        needs_dimentions ? ir.ImageQueryDimension(handle, ir.Imm32(0u), ir.Imm1(false), inst_info)
                         : IR::Value{};
    const auto get_coord = [&](u32 coord_idx, u32 dim_idx) -> IR::Value {
        const auto coord = get_addr_reg(coord_idx);
        if (is_msaa) {
            // For MSAA images preserve the unnormalized coord or manually unnormalize it
            if (unnormalized) {
                return ir.ConvertFToU(32, coord);
            } else {
                const auto dim =
                    ir.ConvertUToF(32, 32, IR::U32{ir.CompositeExtract(dimensions, dim_idx)});
                return ir.ConvertFToU(32, ir.FPMul(coord, dim));
            }
        }
        if (unnormalized) {
            // Normalize the coordinate for sampling, dividing by its corresponding dimension.
            const auto dim =
                ir.ConvertUToF(32, 32, IR::U32{ir.CompositeExtract(dimensions, dim_idx)});
            return ir.FPDiv(coord, dim);
        }
        return coord;
    };

    // Now we can load body components as noted in Table 8.9 Image Opcodes with Sampler
    const IR::Value coords = [&] -> IR::Value {
        switch (view_type) {
        case AmdGpu::ImageType::Color1D: // x
            addr_reg = addr_reg + 1;
            return get_coord(addr_reg - 1, 0);
        case AmdGpu::ImageType::Color1DArray: // x, slice
        case AmdGpu::ImageType::Color2D:      // x, y
        case AmdGpu::ImageType::Color2DMsaa:  // x, y
            addr_reg = addr_reg + 2;
            return ir.CompositeConstruct(get_coord(addr_reg - 2, 0), get_coord(addr_reg - 1, 1));
        case AmdGpu::ImageType::Color2DArray: // x, y, slice
            addr_reg = addr_reg + 3;
            // Note we can use FixCubeCoords with fallthrough cases since it checks for image type.
            return FixCubeCoords(ir, image, get_coord(addr_reg - 3, 0), get_coord(addr_reg - 2, 1),
                                 get_addr_reg(addr_reg - 1));
        case AmdGpu::ImageType::Color3D: // x, y, z
            addr_reg = addr_reg + 3;
            return ir.CompositeConstruct(get_coord(addr_reg - 3, 0), get_coord(addr_reg - 2, 1),
                                         get_coord(addr_reg - 1, 2));
        default:
            UNREACHABLE();
        }
    }();

    ASSERT(!inst_info.has_lod || !inst_info.has_lod_clamp);
    const bool explicit_lod = inst_info.has_lod || inst_info.force_level0;
    const IR::F32 lod = inst_info.has_lod        ? get_addr_reg(addr_reg++)
                        : inst_info.force_level0 ? ir.Imm32(0.0f)
                                                 : IR::F32{};
    const IR::F32 lod_clamp = inst_info.has_lod_clamp ? get_addr_reg(addr_reg++) : IR::F32{};

    auto texel = [&] -> IR::Value {
        if (is_msaa) {
            return ir.ImageRead(handle, coords, {}, ir.Imm32(0U), inst_info);
        }
        if (inst_info.is_gather) {
            if (inst_info.is_depth) {
                return ir.ImageGatherDref(handle, coords, offset, dref, inst_info);
            }
            return ir.ImageGather(handle, coords, offset, inst_info);
        }
        if (inst_info.has_derivatives) {
            return ir.ImageGradient(handle, coords, derivatives_dx, derivatives_dy, offset,
                                    lod_clamp, inst_info);
        }
        if (inst_info.is_depth) {
            if (explicit_lod) {
                return ir.ImageSampleDrefExplicitLod(handle, coords, dref, lod, offset, inst_info);
            }
            return ir.ImageSampleDrefImplicitLod(handle, coords, dref, bias, offset, inst_info);
        }
        if (explicit_lod) {
            return ir.ImageSampleExplicitLod(handle, coords, lod, offset, inst_info);
        }
        return ir.ImageSampleImplicitLod(handle, coords, bias, offset, inst_info);
    }();

    auto converted = ApplyReadNumberConversionVec4(ir, texel, image.GetNumberConversion());
    if (sampler.force_degamma && image.GetNumberFmt() != AmdGpu::NumberFormat::Srgb) {
        converted = ApplyForceDegamma(ir, texel);
    }
    inst.ReplaceUsesWith(converted);
}

void PatchImageArgs(IR::Inst& inst, Info& info) {
    // Nothing to patch for dimension query.
    if (inst.GetOpcode() == IR::Opcode::ImageQueryDimensions) {
        return;
    }

    const auto image_handle = inst.Arg(0);
    const auto binding_index = image_handle.U32() & 0xFFFF;
    const auto& image_res = info.images[binding_index];
    auto image = image_res.GetSharp(info);

    // Sample instructions must be handled separately using address register data.
    if (inst.GetOpcode() == IR::Opcode::ImageSampleRaw) {
        return PatchImageSampleArgs(inst, info, image_res, image);
    }

    IR::IREmitter ir{*inst.GetParent(), IR::Block::InstructionList::s_iterator_to(inst)};
    auto inst_info = inst.Flags<IR::TextureInstInfo>();
    const auto view_type = image.GetViewType(image_res.is_array);

    // Now that we know the image type, adjust texture coordinate vector.
    IR::Inst* body = inst.Arg(1).Inst();
    const auto [coords, arg] = [&] -> std::pair<IR::Value, IR::Value> {
        switch (view_type) {
        case AmdGpu::ImageType::Color1D: // x, [lod]
            return {body->Arg(0), body->Arg(1)};
        case AmdGpu::ImageType::Color1DArray: // x, slice, [lod]
        case AmdGpu::ImageType::Color2D:      // x, y, [lod]
            return {ir.CompositeConstruct(body->Arg(0), body->Arg(1)), body->Arg(2)};
        case AmdGpu::ImageType::Color2DMsaa: // x, y. (sample is passed on different argument)
        {
            auto skip_lod = false;
            if (inst_info.has_lod) {
                const auto mipid = body->Arg(2);
                if (mipid.IsImmediate() && mipid.U32() == 0) {
                    // if image_x_mip refers to a MSAA image, and mipid is 0, it is safe to be
                    // skipped and fragid is taken from the next arg
                    LOG_WARNING(Render_Recompiler, "Encountered a _mip instruction with MSAA "
                                                   "image, and mipid is 0, skipping LoD");
                    inst_info.has_lod.Assign(false);
                    skip_lod = true;
                } else {
                    UNREACHABLE_MSG(
                        "Encountered a _mip instruction with MSAA image, and mipid is non-zero");
                }
            }
            return {ir.CompositeConstruct(body->Arg(0), body->Arg(1)), body->Arg(skip_lod ? 3 : 2)};
        }
        case AmdGpu::ImageType::Color2DArray:     // x, y, slice, [lod]
        case AmdGpu::ImageType::Color2DMsaaArray: // x, y, slice. (sample is passed on different
                                                  // argument)
        case AmdGpu::ImageType::Color3D:          // x, y, z, [lod]
            return {ir.CompositeConstruct(body->Arg(0), body->Arg(1), body->Arg(2)), body->Arg(3)};
        default:
            UNREACHABLE_MSG("Unknown image type {}", view_type);
        }
    }();

    const auto has_ms = view_type == AmdGpu::ImageType::Color2DMsaa ||
                        view_type == AmdGpu::ImageType::Color2DMsaaArray;
    ASSERT(!inst_info.has_lod || !has_ms);
    // If we are binding a single mip level as fallback, drop the argument
    const auto lod =
        (inst_info.has_lod && image_res.mip_fallback_mode != MipStorageFallbackMode::ConstantIndex)
            ? IR::U32{arg}
            : IR::U32{};
    const auto ms = has_ms ? IR::U32{arg} : IR::U32{};

    const auto is_storage = image_res.is_written;
    if (inst.GetOpcode() == IR::Opcode::ImageRead) {
        auto texel = ir.ImageRead(image_handle, coords, lod, ms, inst_info);
        if (is_storage) {
            // Storage image requires shader swizzle.
            texel = ApplySwizzle(ir, texel, image.DstSelect());
        }
        const auto converted =
            ApplyReadNumberConversionVec4(ir, texel, image.GetNumberConversion());
        inst.ReplaceUsesWith(converted);
    } else {
        inst.SetArg(1, coords);
        if (inst.GetOpcode() == IR::Opcode::ImageWrite) {
            inst.SetArg(2, lod);
            inst.SetArg(3, ms);

            auto texel = inst.Arg(4);
            if (is_storage) {
                // Storage image requires shader swizzle.
                texel = ApplySwizzle(ir, texel, image.DstSelect().Inverse());
            }
            const auto converted =
                ApplyWriteNumberConversionVec4(ir, texel, image.GetNumberConversion());
            inst.SetArg(4, converted);
        }
    }
}

// orbisport (2026-11-15): UnrollDynamicVSharpStores (runs before resource discovery).
// A StoreBufferU32 whose V# dwords are ReadConst(table, f(x) + j), f depending on one runtime
// value x (e.g. a ReadFirstLane category), becomes N stores, store k with the V# read at the
// fixed offsets f(k) + j (flattened and bound like any other buffer) and the index
// x == k ? index : out of range (robustBufferAccess2 drops it). Other uses of the dynamic reads
// (the shader's own num_records guard) become a select over the N fixed reads. N comes from
// ORBIS_DYNAMIC_VSHARP_UNROLL (0 = off; Ghost of Tsushima's profile sets 5: its tile classifier cs a4f19a
// keeps five per-category list V#s at table dwords 8..27, built by eboot 0x648b20).
namespace {

bool FindOffsetLeaf(const IR::Value& v, const IR::Inst*& leaf, int depth) {
    if (v.IsImmediate()) {
        return true;
    }
    if (depth > 16) {
        return false;
    }
    const IR::Inst* in = v.Inst();
    switch (in->GetOpcode()) {
    case IR::Opcode::IAdd32:
    case IR::Opcode::ISub32:
    case IR::Opcode::IMul32:
    case IR::Opcode::ShiftLeftLogical32:
    case IR::Opcode::ShiftRightLogical32:
    case IR::Opcode::BitwiseAnd32:
    case IR::Opcode::BitwiseOr32:
    case IR::Opcode::BitwiseXor32:
        return FindOffsetLeaf(in->Arg(0), leaf, depth + 1) &&
               FindOffsetLeaf(in->Arg(1), leaf, depth + 1);
    default:
        if (leaf && leaf != in) {
            return false;
        }
        leaf = in;
        return true;
    }
}

std::optional<u32> EvalOffset(const IR::Value& v, const IR::Inst* leaf, u32 x) {
    if (v.IsImmediate()) {
        return v.U32();
    }
    const IR::Inst* in = v.Inst();
    if (in == leaf) {
        return x;
    }
    const auto a = EvalOffset(in->Arg(0), leaf, x);
    if (!a) {
        return std::nullopt;
    }
    const auto b = EvalOffset(in->Arg(1), leaf, x);
    if (!b) {
        return std::nullopt;
    }
    switch (in->GetOpcode()) {
    case IR::Opcode::IAdd32:
        return *a + *b;
    case IR::Opcode::ISub32:
        return *a - *b;
    case IR::Opcode::IMul32:
        return *a * *b;
    case IR::Opcode::ShiftLeftLogical32:
        return *b < 32 ? (*a << *b) : 0u;
    case IR::Opcode::ShiftRightLogical32:
        return *b < 32 ? (*a >> *b) : 0u;
    case IR::Opcode::BitwiseAnd32:
        return *a & *b;
    case IR::Opcode::BitwiseOr32:
        return *a | *b;
    case IR::Opcode::BitwiseXor32:
        return *a ^ *b;
    default:
        return std::nullopt;
    }
}

} // namespace

void UnrollDynamicVSharpStores(IR::Program& program) {
    static const u32 count = [] {
        const char* e = std::getenv("ORBIS_DYNAMIC_VSHARP_UNROLL");
        return e && *e ? std::min<u32>(static_cast<u32>(std::strtoul(e, nullptr, 0)), 16u) : 0u;
    }();
    if (count < 2) {
        return;
    }
    std::vector<IR::Inst*> stores;
    for (IR::Block* const block : program.blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() == IR::Opcode::StoreBufferU32) {
                stores.push_back(&inst);
            }
        }
    }
    u32 unrolled = 0;
    for (IR::Inst* store : stores) {
        const IR::Value handle = store->Arg(0);
        if (handle.IsImmediate() ||
            handle.Inst()->GetOpcode() != IR::Opcode::CompositeConstructU32x4) {
            continue;
        }
        const IR::Inst* composite = handle.Inst();
        std::array<IR::Inst*, 4> reads{};
        const IR::Inst* leaf = nullptr;
        bool ok = true;
        for (u32 j = 0; j < 4 && ok; ++j) {
            const IR::Value dw = composite->Arg(j);
            if (dw.IsImmediate() || dw.Inst()->GetOpcode() != IR::Opcode::ReadConst ||
                dw.Inst()->Flags<u32>() != 0 || dw.Inst()->Arg(1).IsImmediate()) {
                ok = false;
                break;
            }
            reads[j] = dw.Inst();
            ok = FindOffsetLeaf(reads[j]->Arg(1), leaf, 0) && leaf != nullptr &&
                 (j == 0 || reads[j]->Arg(0) == reads[0]->Arg(0));
        }
        if (!ok) {
            continue;
        }
        // Fixed offsets for every element (all must evaluate).
        std::vector<std::array<u32, 4>> offsets(count);
        for (u32 k = 0; k < count && ok; ++k) {
            for (u32 j = 0; j < 4 && ok; ++j) {
                const auto off = EvalOffset(reads[j]->Arg(1), leaf, k);
                ok = off.has_value();
                if (ok) {
                    offsets[k][j] = *off;
                }
            }
        }
        if (!ok) {
            continue;
        }
        const IR::U32 x{IR::Value{const_cast<IR::Inst*>(leaf)}};
        // Fixed reads right after each dynamic read, plus a select over them for other uses.
        std::array<std::vector<IR::U32>, 4> fixed;
        std::array<IR::U32, 4> selected{};
        for (u32 j = 0; j < 4; ++j) {
            IR::Inst* rd = reads[j];
            auto it = IR::Block::InstructionList::s_iterator_to(*rd);
            IR::IREmitter ir{*rd->GetParent(), std::next(it)};
            for (u32 k = 0; k < count; ++k) {
                fixed[j].push_back(ir.ReadConst(rd->Arg(0), ir.Imm32(offsets[k][j])));
            }
            IR::U32 sel = fixed[j][count - 1];
            for (int k = static_cast<int>(count) - 2; k >= 0; --k) {
                sel = IR::U32{ir.Select(ir.IEqual(x, ir.Imm32(static_cast<u32>(k))),
                                        fixed[j][k], sel)};
            }
            selected[j] = sel;
        }
        // N stores at the original position.
        {
            auto it = IR::Block::InstructionList::s_iterator_to(*store);
            IR::IREmitter ir{*store->GetParent(), it};
            const auto info = store->Flags<IR::BufferInstInfo>();
            const IR::Value address = store->Arg(1);
            const IR::Value value = store->Arg(2);
            const bool composite_address =
                !address.IsImmediate() &&
                address.Inst()->GetOpcode() == IR::Opcode::CompositeConstructU32x3;
            for (u32 k = 0; k < count; ++k) {
                const IR::Value h = ir.CompositeConstruct(fixed[0][k], fixed[1][k], fixed[2][k],
                                                          fixed[3][k]);
                // index out of range unless x == k (0x000FFFFF * stride stays below 2^32 for
                // strides up to 4 KiB; robustBufferAccess2 discards the store).
                IR::Value a;
                const IR::U1 hit = ir.IEqual(x, ir.Imm32(k));
                if (composite_address) {
                    const IR::Inst* ac = address.Inst();
                    a = ir.CompositeConstruct(
                        ir.Select(hit, ac->Arg(0), ir.Imm32(0x000FFFFFu)), ac->Arg(1), ac->Arg(2));
                } else {
                    a = ir.CompositeConstruct(ir.Select(hit, address, ir.Imm32(0x000FFFFFu)),
                                              ir.Imm32(0u), ir.Imm32(0u));
                }
                ir.StoreBufferU32(1, h, a, value, info);
            }
        }
        store->Invalidate();
        for (u32 j = 0; j < 4; ++j) {
            reads[j]->ReplaceUsesWith(selected[j]);
        }
        ++unrolled;
    }
    if (unrolled) {
        LOG_INFO(Render_Recompiler,
                 "orbisport: shader {:016x}: {} buffer store(s) with a dynamically indexed V# "
                 "unrolled into {} fixed V#s each",
                 program.info.pgm_hash, unrolled, count);
        std::printf("Dynamic V# store unrolled: shader %016llx, %u store(s) x %u\n",
                    static_cast<unsigned long long>(program.info.pgm_hash), unrolled, count);
    }
}

// orbisport (2026-11-15): a StoreBufferU32 whose V# is read from memory at a computed offset
// (ReadConst left dynamic, so no binding can be built) is lowered to a store straight to the
// guest address the V# names (base + index * stride + offsets, bounds-checked against
// num_records). Ghost of Tsushima's lighting tile classifier cs a4f19a appends each tile to the
// list of its category, the list's V# picked by category (table dword 8 + 4 * category); bound as
// null, every append was lost and the lighting resolves shaded empty lists (black terrain,
// katana, grass). ORBIS_DYNAMIC_VSHARP_STORES=0 turns it off.
static bool LowerDynamicVSharpStore(const ResourceDiscovery& resource) {
    static const bool enabled = [] {
        const char* e = std::getenv("ORBIS_DYNAMIC_VSHARP_STORES");
        return !(e && e[0] == '0');
    }();
    IR::Inst& inst = *resource.user;
    // orbisport (2026-11-16): also StoreBufferFormatF32, exactly only: lowered when the format is a
    // single 32-bit channel (data format 32: the stored dword is the value's bits, any number
    // format); any other format (the V#'s, read at run time, or the instruction's own when typed)
    // keeps the old behaviour (dropped). GoT's foliage culler cs 5065ed7b stores the per-type state
    // through a V# read from the type records (typeTable[type * 504 + 400]).
    const bool is_format_store = inst.GetOpcode() == IR::Opcode::StoreBufferFormatF32;
    if (!enabled || (inst.GetOpcode() != IR::Opcode::StoreBufferU32 && !is_format_store)) {
        return false;
    }
    const auto& sharp = resource.sharps[0];
    if (sharp.num_dwords < 4) {
        return false;
    }
    if (is_format_store) {
        const auto fi = inst.Flags<IR::BufferInstInfo>();
        if (fi.inst_data_fmt != AmdGpu::DataFormat::FormatInvalid &&
            fi.inst_data_fmt != AmdGpu::DataFormat::Format32) {
            return false;
        }
    }
    bool dynamic = false;
    for (u32 i = 0; i < 4; ++i) {
        const IR::Value dw = sharp.dwords[i];
        if (dw.IsImmediate()) {
            continue;
        }
        const IR::Inst* src = dw.Inst();
        if (src->GetOpcode() == IR::Opcode::ReadConst && src->Flags<u32>() == 0) {
            dynamic = true;
        }
        if (src->GetOpcode() == IR::Opcode::ReadConstBuffer && !src->Arg(1).IsImmediate()) {
            dynamic = true;
        }
    }
    if (!dynamic) {
        return false;
    }
    IR::IREmitter ir{*inst.GetParent(), IR::Block::InstructionList::s_iterator_to(inst)};
    const IR::U32 dw0{sharp.dwords[0]};
    const IR::U32 dw1{sharp.dwords[1]};
    const IR::U32 num_records{sharp.dwords[2]};
    const auto inst_info = inst.Flags<IR::BufferInstInfo>();
    const IR::U32 stride = ir.BitFieldExtract(dw1, ir.Imm32(16), ir.Imm32(14), false);
    const IR::U32 index = inst_info.index_enable ? IR::GetBufferIndexArg(&inst) : ir.Imm32(0U);
    IR::U32 offset = ir.IAdd(ir.Imm32(u32(inst_info.inst_offset.Value())),
                             IR::GetBufferSOffsetArg(&inst));
    if (inst_info.voffset_enable) {
        offset = ir.IAdd(offset, IR::GetBufferVOffsetArg(&inst));
    }
    const IR::U32 byte_offset = ir.IAdd(ir.IMul(index, stride), offset);
    // GCN range check: structured (stride != 0) by index, raw by byte offset.
    const IR::U1 strided = ir.INotEqual(stride, ir.Imm32(0U));
    const IR::U1 in_range =
        ir.LogicalOr(ir.LogicalAnd(strided, ir.ILessThan(index, num_records, false)),
                     ir.LogicalAnd(ir.LogicalNot(strided), ir.ILessThan(offset, num_records, false)));
    IR::U1 ok = in_range;
    IR::U32 value;
    if (is_format_store) {
        // V# dword 3 bits 15-18: data format (unless the instruction is typed, checked above).
        if (inst_info.inst_data_fmt == AmdGpu::DataFormat::FormatInvalid) {
            const IR::U32 dfmt = ir.BitFieldExtract(IR::U32{sharp.dwords[3]}, ir.Imm32(15), ir.Imm32(4), false);
            ok = ir.LogicalAnd(ok, ir.IEqual(dfmt, ir.Imm32(u32(AmdGpu::DataFormat::Format32))));
        }
        value = ir.BitCast<IR::U32, IR::F32>(IR::F32{ir.CompositeExtract(inst.Arg(2), 0)});
    } else {
        value = IR::U32{inst.Arg(2)};
    }
    // Out of range (or a format store in another format): base 0, which WriteGlobalU32 skips.
    const IR::U32 lo{ir.Select(ok, dw0, ir.Imm32(0U))};
    const IR::U32 hi{ir.Select(ok, ir.BitwiseAnd(dw1, ir.Imm32(0xFFFFU)), ir.Imm32(0U))};
    ir.WriteGlobalU32(ir.CompositeConstruct(lo, hi), byte_offset, value);
    inst.Invalidate();
    return true;
}

// orbisport (2026-11-15): the read twin of LowerDynamicVSharpStore. A LoadBufferU32[xN] whose V# is
// read at run time (from guest memory by a dynamic ReadConst, or out of another buffer by a
// ReadConstBuffer at a computed offset) cannot get a binding and was bound as null (reads 0). It is
// lowered to dword reads straight from the guest address the V# names (base + index * stride +
// offsets, GCN range check against num_records; out of range or a non-resident page reads 0).
// Ghost of Tsushima's foliage culler cs 5065ed7b (async compute) reads each foliage type's instance
// buffers through V#s stored in 504-byte type records (typeTable[type * 504 + 364 / 380 ...]); bound
// null, it culled nothing in and every foliage card draw got 0 instances (the menu's pampas).
// ORBIS_DYNAMIC_VSHARP_LOADS=0 turns it off.
static bool LowerDynamicVSharpLoad(const ResourceDiscovery& resource) {
    static const bool enabled = [] {
        const char* e = std::getenv("ORBIS_DYNAMIC_VSHARP_LOADS");
        return !(e && e[0] == '0');
    }();
    IR::Inst& inst = *resource.user;
    u32 num_dwords = 0;
    // orbisport (2026-11-16): LoadBufferFormatF32 too, exactly only: a single 32-bit channel (data
    // format 32, the V#'s at run time or the instruction's own when typed) reads the dword as the
    // value's bits, then the V#'s destination swizzle (X = data, Y/Z = 0, W = 1, or the constants
    // 0 / 1); any other format reads 0 as before (null). GoT's foliage culler cs 5065ed7b reads the
    // per-type state through a V# from the type records (typeTable[type * 504 + 400]).
    const bool is_format_load = inst.GetOpcode() == IR::Opcode::LoadBufferFormatF32;
    if (is_format_load) {
        const auto fi = inst.Flags<IR::BufferInstInfo>();
        if (fi.inst_data_fmt != AmdGpu::DataFormat::FormatInvalid &&
            fi.inst_data_fmt != AmdGpu::DataFormat::Format32) {
            return false;
        }
    }
    switch (inst.GetOpcode()) {
    case IR::Opcode::LoadBufferU32:
    case IR::Opcode::LoadBufferFormatF32:
        num_dwords = 1;
        break;
    case IR::Opcode::LoadBufferU32x2:
        num_dwords = 2;
        break;
    case IR::Opcode::LoadBufferU32x3:
        num_dwords = 3;
        break;
    case IR::Opcode::LoadBufferU32x4:
        num_dwords = 4;
        break;
    default:
        return false;
    }
    if (!enabled) {
        return false;
    }
    const auto& sharp = resource.sharps[0];
    if (sharp.num_dwords < 4) {
        return false;
    }
    bool dynamic = false;
    for (u32 i = 0; i < 4; ++i) {
        const IR::Value dw = sharp.dwords[i];
        if (dw.IsImmediate()) {
            continue;
        }
        const IR::Inst* src = dw.Inst();
        if (src->GetOpcode() == IR::Opcode::ReadConst && src->Flags<u32>() == 0) {
            dynamic = true;
        }
        if (src->GetOpcode() == IR::Opcode::ReadConstBuffer && !src->Arg(1).IsImmediate()) {
            dynamic = true;
        }
    }
    if (!dynamic) {
        return false;
    }
    IR::IREmitter ir{*inst.GetParent(), IR::Block::InstructionList::s_iterator_to(inst)};
    const IR::U32 dw0{sharp.dwords[0]};
    const IR::U32 dw1{sharp.dwords[1]};
    const IR::U32 num_records{sharp.dwords[2]};
    const auto inst_info = inst.Flags<IR::BufferInstInfo>();
    const IR::U32 stride = ir.BitFieldExtract(dw1, ir.Imm32(16), ir.Imm32(14), false);
    const IR::U32 index = inst_info.index_enable ? IR::GetBufferIndexArg(&inst) : ir.Imm32(0U);
    IR::U32 offset = ir.IAdd(ir.Imm32(u32(inst_info.inst_offset.Value())),
                             IR::GetBufferSOffsetArg(&inst));
    if (inst_info.voffset_enable) {
        offset = ir.IAdd(offset, IR::GetBufferVOffsetArg(&inst));
    }
    const IR::U32 byte_offset = ir.IAdd(ir.IMul(index, stride), offset);
    // GCN range check: structured (stride != 0) by index, raw by byte offset.
    const IR::U1 strided = ir.INotEqual(stride, ir.Imm32(0U));
    const IR::U1 in_range =
        ir.LogicalOr(ir.LogicalAnd(strided, ir.ILessThan(index, num_records, false)),
                     ir.LogicalAnd(ir.LogicalNot(strided), ir.ILessThan(offset, num_records, false)));
    // Out of range: base 0 (a non-resident page: the dynamic ReadConst returns 0), and the result
    // is forced to 0 as well.
    const IR::U32 lo{ir.Select(in_range, dw0, ir.Imm32(0U))};
    const IR::U32 hi{ir.Select(in_range, ir.BitwiseAnd(dw1, ir.Imm32(0xFFFFU)), ir.Imm32(0U))};
    const IR::Value base = ir.CompositeConstruct(lo, hi);
    const IR::U32 first_dword = ir.ShiftRightLogical(byte_offset, ir.Imm32(2U));
    boost::container::static_vector<IR::Value, 4> values;
    for (u32 i = 0; i < num_dwords; ++i) {
        const IR::U32 v = ir.ReadConst(base, ir.IAdd(first_dword, ir.Imm32(i)));
        values.push_back(ir.Select(in_range, v, ir.Imm32(0U)));
    }
    IR::Value result;
    if (is_format_load) {
        const bool typed = inst_info.inst_data_fmt != AmdGpu::DataFormat::FormatInvalid;
        const IR::U32 dw3{sharp.dwords[3]};
        IR::U1 ok = in_range;
        if (!typed) {
            const IR::U32 dfmt = ir.BitFieldExtract(dw3, ir.Imm32(15), ir.Imm32(4), false);
            ok = ir.LogicalAnd(ok, ir.IEqual(dfmt, ir.Imm32(u32(AmdGpu::DataFormat::Format32))));
        }
        const IR::F32 x = ir.BitCast<IR::F32, IR::U32>(IR::U32{values[0]});
        IR::F32 comps[4];
        for (u32 c = 0; c < 4; ++c) {
            IR::F32 v;
            if (typed) {   // identity swizzle of a one-channel format: (x, 0, 0, 1)
                v = c == 0 ? x : (c == 3 ? ir.Imm32(1.f) : ir.Imm32(0.f));
            } else {       // dst_sel: 0 -> 0, 1 -> 1, 4 -> X, 5/6 -> 0 (absent), 7 -> W = 1
                const IR::U32 sel = ir.BitFieldExtract(dw3, ir.Imm32(3 * c), ir.Imm32(3), false);
                const IR::U1 one = ir.LogicalOr(ir.IEqual(sel, ir.Imm32(1u)), ir.IEqual(sel, ir.Imm32(7u)));
                v = IR::F32{ir.Select(ir.IEqual(sel, ir.Imm32(4u)), x,
                                      IR::F32{ir.Select(one, ir.Imm32(1.f), ir.Imm32(0.f))})};
            }
            comps[c] = IR::F32{ir.Select(ok, v, ir.Imm32(0.f))};
        }
        result = ir.CompositeConstruct(comps[0], comps[1], comps[2], comps[3]);
        inst.ReplaceUsesWithAndRemove(result);
        return true;
    }
    switch (num_dwords) {
    case 1:
        result = values[0];
        break;
    case 2:
        result = ir.CompositeConstruct(values[0], values[1]);
        break;
    case 3:
        result = ir.CompositeConstruct(values[0], values[1], values[2]);
        break;
    default:
        result = ir.CompositeConstruct(values[0], values[1], values[2], values[3]);
        break;
    }
    inst.ReplaceUsesWithAndRemove(result);
    return true;
}

void ResourcePatchingPass(Shader::Info& info, const ResourceDiscoveryList& resources,
                          const Profile& profile) {
    // Iterate over discovered resources and patch them after finding the sharp.
    // Pass 1: Track resource sharps
    Descriptors descriptors{info};
    // Unresolved sharps, counted per resource use (see SharpLocationFromSource).
    u32 unresolved_buffers = 0, unresolved_images = 0, total_buffers = 0, total_images = 0;
    const char* unresolved_from = "";
    std::unordered_set<const IR::Inst*> lowered;
    u32 lowered_loads = 0;
    for (const auto& usage : resources) {
        IR::Inst& inst = *usage.user;
        u32 dwords = 0;
        t_unresolved_counter = &dwords;
        if (IsBufferInstruction(inst) && LowerDynamicVSharpStore(usage)) {
            lowered.insert(&inst);
            ++total_buffers;
            t_unresolved_counter = nullptr;
            continue;
        }
        if (IsBufferInstruction(inst) && LowerDynamicVSharpLoad(usage)) {
            lowered.insert(&inst);
            ++lowered_loads;
            ++total_buffers;
            t_unresolved_counter = nullptr;
            continue;
        }
        if (IsBufferInstruction(inst)) {
            PatchBufferSharp(usage, info, descriptors, profile);
            ++total_buffers;
            unresolved_buffers += dwords ? 1 : 0;
        } else if (IsImageInstruction(inst)) {
            PatchImageSharp(usage, info, descriptors, profile);
            ++total_images;
            unresolved_images += dwords ? 1 : 0;
        }
        if (dwords) {
            unresolved_from = t_unresolved_source;
        }
        t_unresolved_counter = nullptr;
    }
    if (unresolved_buffers || unresolved_images) {
        LOG_WARNING(Render_Recompiler,
                    "orbisport: shader {:016x}: unresolved sharps (bound as null): {} of {} buffer uses, "
                    "{} of {} image uses (last source {})",
                    info.pgm_hash, unresolved_buffers, total_buffers, unresolved_images, total_images,
                    unresolved_from);
    }

    if (!lowered.empty()) {
        LOG_INFO(Render_Recompiler,
                 "orbisport: shader {:016x}: {} buffer store(s) and {} load(s) with a dynamically "
                 "read V# lowered to guest-memory accesses",
                 info.pgm_hash, lowered.size() - lowered_loads, lowered_loads);
        if (lowered_loads) {
            std::printf("Dynamic V# loads lowered: shader %016llx, %u load(s)\n",
                        static_cast<unsigned long long>(info.pgm_hash), lowered_loads);
            std::fflush(stdout);
        }
    }

    // Pass 2: Patch instruction args
    for (const auto& usage : resources) {
        IR::Inst& inst = *usage.user;
        if (lowered.contains(&inst)) {
            continue;
        }
        if (IsBufferInstruction(inst)) {
            PatchBufferArgs(inst, info);
        } else if (IsImageInstruction(inst)) {
            PatchImageArgs(inst, info);
        } else if (IsDataRingInstruction(inst)) {
            PatchGlobalDataShareAccess(inst, info, descriptors, profile);
        }
    }
}

} // namespace Shader::Optimization
