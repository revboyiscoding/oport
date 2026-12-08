// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "core/emulator_settings.h"
#include <algorithm>
#include <vector>

#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/ir/passes/resource_pass.h"
#include "shader_recompiler/profile.h"
#include "video_core/buffer_cache/buffer_cache.h"

namespace Shader::Optimization {

void Visit(Info& info, const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::GetAttribute:
    case IR::Opcode::GetAttributeU1:
    case IR::Opcode::GetAttributeU32:
        info.loads.Set(inst.Arg(0).Attribute(), inst.Arg(1).U32());
        break;
    case IR::Opcode::SetAttribute:
        info.stores.Set(inst.Arg(0).Attribute(), inst.Arg(2).U32());
        break;
    case IR::Opcode::GetUserData:
        info.ud_mask.Set(inst.Arg(0).ScalarReg());
        break;
    case IR::Opcode::SetPatch: {
        const auto patch = inst.Arg(0).Patch();
        if (patch <= IR::Patch::TessellationLodBottom) {
            info.stores_tess_level_outer = true;
        } else if (patch <= IR::Patch::TessellationLodInteriorV) {
            info.stores_tess_level_inner = true;
        } else {
            info.uses_patches |= 1U << IR::GenericPatchIndex(patch);
        }
        break;
    }
    case IR::Opcode::GetPatch: {
        const auto patch = inst.Arg(0).Patch();
        info.uses_patches |= 1U << IR::GenericPatchIndex(patch);
        break;
    }
    case IR::Opcode::LoadSharedU16:
    case IR::Opcode::WriteSharedU16:
        info.shared_types |= IR::Type::U16;
        break;
    case IR::Opcode::LoadSharedU32:
    case IR::Opcode::WriteSharedU32:
    case IR::Opcode::SharedAtomicIAdd32:
    case IR::Opcode::SharedAtomicISub32:
    case IR::Opcode::SharedAtomicSMin32:
    case IR::Opcode::SharedAtomicUMin32:
    case IR::Opcode::SharedAtomicSMax32:
    case IR::Opcode::SharedAtomicUMax32:
    case IR::Opcode::SharedAtomicInc32:
    case IR::Opcode::SharedAtomicDec32:
    case IR::Opcode::SharedAtomicAnd32:
    case IR::Opcode::SharedAtomicOr32:
    case IR::Opcode::SharedAtomicXor32:
    case IR::Opcode::SharedAtomicCmpSwap32:
        info.shared_types |= IR::Type::U32;
        break;
    case IR::Opcode::SharedAtomicIAdd64:
    case IR::Opcode::SharedAtomicISub64:
    case IR::Opcode::SharedAtomicSMin64:
    case IR::Opcode::SharedAtomicUMin64:
    case IR::Opcode::SharedAtomicSMax64:
    case IR::Opcode::SharedAtomicUMax64:
    case IR::Opcode::SharedAtomicInc64:
    case IR::Opcode::SharedAtomicDec64:
    case IR::Opcode::SharedAtomicAnd64:
    case IR::Opcode::SharedAtomicOr64:
    case IR::Opcode::SharedAtomicXor64:
    case IR::Opcode::SharedAtomicCmpSwap64:
        info.uses_shared_int64_atomics = true;
        [[fallthrough]];
    case IR::Opcode::LoadSharedU64:
    case IR::Opcode::WriteSharedU64:
        info.shared_types |= IR::Type::U64;
        break;
    case IR::Opcode::ConvertF16F32:
    case IR::Opcode::ConvertF32F16:
    case IR::Opcode::BitCastU16F16:
    case IR::Opcode::BitCastF16U16:
        info.uses_fp16 = true;
        break;
    case IR::Opcode::PackDouble2x32:
    case IR::Opcode::UnpackDouble2x32:
    case IR::Opcode::FPAbs64:
    case IR::Opcode::FPAdd64:
    case IR::Opcode::FPFma64:
    case IR::Opcode::FPMax64:
    case IR::Opcode::FPMin64:
    case IR::Opcode::FPMul64:
    case IR::Opcode::FPDiv64:
    case IR::Opcode::FPNeg64:
    case IR::Opcode::FPRecip64:
    case IR::Opcode::FPRecipSqrt64:
    case IR::Opcode::FPSaturate64:
    case IR::Opcode::FPClamp64:
    case IR::Opcode::FPRoundEven64:
    case IR::Opcode::FPFloor64:
    case IR::Opcode::FPCeil64:
    case IR::Opcode::FPTrunc64:
    case IR::Opcode::FPFract64:
    case IR::Opcode::FPFrexpSig64:
    case IR::Opcode::FPFrexpExp64:
    case IR::Opcode::FPOrdEqual64:
    case IR::Opcode::FPUnordEqual64:
    case IR::Opcode::FPOrdNotEqual64:
    case IR::Opcode::FPUnordNotEqual64:
    case IR::Opcode::FPOrdLessThan64:
    case IR::Opcode::FPUnordLessThan64:
    case IR::Opcode::FPOrdGreaterThan64:
    case IR::Opcode::FPUnordGreaterThan64:
    case IR::Opcode::FPOrdLessThanEqual64:
    case IR::Opcode::FPUnordLessThanEqual64:
    case IR::Opcode::FPOrdGreaterThanEqual64:
    case IR::Opcode::FPUnordGreaterThanEqual64:
    case IR::Opcode::FPIsNan64:
    case IR::Opcode::FPIsInf64:
    case IR::Opcode::ConvertS32F64:
    case IR::Opcode::ConvertF32F64:
    case IR::Opcode::ConvertF64F32:
    case IR::Opcode::ConvertF64S32:
    case IR::Opcode::ConvertF64U32:
        info.uses_fp64 = true;
        break;
    case IR::Opcode::ImageWrite:
        info.has_storage_images = true;
        break;
    case IR::Opcode::QuadBroadcast:
        info.uses_group_quad = true;
        break;
    case IR::Opcode::Shuffle:
        info.uses_group_shuffle = true;
        break;
    // orbisport (2026-11-13): ShuffleXor and ReadLane check that the source lane is active (lane
    // id + ballot, emit_spirv_warp.cpp), so they need both declared.
    case IR::Opcode::ShuffleXor:
        info.uses_group_shuffle = true;
        info.uses_group_ballot = true;
        info.uses_lane_id = true;
        break;
    case IR::Opcode::ReadLane:
        info.uses_group_ballot = true;
        info.uses_lane_id = true;
        break;
    case IR::Opcode::ReadFirstLane:
    case IR::Opcode::WriteLane:
        info.uses_group_ballot = true;
        break;
    case IR::Opcode::Discard:
    case IR::Opcode::DiscardCond:
        info.has_discard = true;
        break;
    case IR::Opcode::BitwiseXor32:
        info.has_bitwise_xor = true;
        break;
    case IR::Opcode::ImageGather:
    case IR::Opcode::ImageGatherDref:
        info.has_image_gather = true;
        break;
    case IR::Opcode::ImageQueryDimensions:
    case IR::Opcode::ImageQueryLod:
        info.has_image_query = true;
        break;
    case IR::Opcode::ImageAtomicFMax32:
    case IR::Opcode::ImageAtomicFMin32:
        info.uses_image_atomic_float_min_max = true;
        break;
    case IR::Opcode::BufferAtomicFMax32:
    case IR::Opcode::BufferAtomicFMin32:
        info.uses_buffer_atomic_float_min_max = true;
        break;
    case IR::Opcode::BufferAtomicIAdd64:
    case IR::Opcode::BufferAtomicSMax64:
    case IR::Opcode::BufferAtomicSMin64:
    case IR::Opcode::BufferAtomicUMax64:
    case IR::Opcode::BufferAtomicUMin64:
        info.uses_buffer_int64_atomics = true;
        break;
    case IR::Opcode::DataAppend:
    case IR::Opcode::DataConsume:
    case IR::Opcode::Ballot:
    case IR::Opcode::InverseBallot:
    case IR::Opcode::BallotFindLsb:
        info.uses_group_ballot = true;
        [[fallthrough]];
    case IR::Opcode::LaneId:
        info.uses_lane_id = true;
        break;
    case IR::Opcode::Memtime:
        info.uses_shader_clock = true;
        break;
    case IR::Opcode::ReadConst:
        if (!info.has_readconst) {
            info.buffers.push_back({
                .used_types = IR::Type::U32,
                .buffer_type = BufferType::Flatbuf,
            });
            info.has_readconst = true;
        }
        if (inst.Flags<u32>() == 0) {
            info.readconst_types |= Info::ReadConstType::Immediate;
            info.readconst_types |= Info::ReadConstType::Dynamic;
            info.uses_dma = true;
        }
        break;
    case IR::Opcode::WriteGlobalU32:
        info.uses_dma = true;
        break;
    case IR::Opcode::PackUfloat10_11_11:
        info.uses_pack_10_11_11 = true;
        break;
    case IR::Opcode::UnpackUfloat10_11_11:
        info.uses_unpack_10_11_11 = true;
        break;
    default:
        break;
    }
}

/// orbisport (2026-11-14, read extents): upper bounds of index expressions. Conservative: any
/// operation not listed, a phi, a load result or a negative constant gives "unknown".
namespace ReadExtent {
constexpr u64 Unknown = ~0ull;
constexpr int MaxDepth = 24;

/// A float known to lie in [0, result]; -1 = unknown.
static double MaxNonNegF32(const IR::Value& value, int depth) {
    if (depth > MaxDepth) {
        return -1.0;
    }
    if (value.IsImmediate()) {
        if (value.Type() != IR::Type::F32) {
            return -1.0;
        }
        const double f = value.F32();
        return f >= 0.0 ? f : -1.0;
    }
    const IR::Inst* inst = value.Inst();
    switch (inst->GetOpcode()) {
    case IR::Opcode::CompositeExtractF32x2:
    case IR::Opcode::CompositeExtractF32x3:
    case IR::Opcode::CompositeExtractF32x4: {
        // A depth-compare sample or gather returns filtered comparison results in [0, 1].
        const IR::Value src = inst->Arg(0);
        if (src.IsImmediate()) {
            return -1.0;
        }
        switch (src.Inst()->GetOpcode()) {
        case IR::Opcode::ImageSampleDrefImplicitLod:
        case IR::Opcode::ImageSampleDrefExplicitLod:
        case IR::Opcode::ImageGatherDref:
            return 1.0;
        default:
            return -1.0;
        }
    }
    case IR::Opcode::FPSaturate32:
        return 1.0;
    case IR::Opcode::FPClamp32: {
        const double lo = MaxNonNegF32(inst->Arg(1), depth + 1);   // a known non-negative lower bound
        const IR::Value hi = inst->Arg(2);
        if (lo < 0.0 || !hi.IsImmediate() || hi.Type() != IR::Type::F32 || hi.F32() < 0.0) {
            return -1.0;
        }
        return hi.F32();
    }
    case IR::Opcode::FPMul32:
    case IR::Opcode::FPAdd32: {
        const double a = MaxNonNegF32(inst->Arg(0), depth + 1);
        const double b = MaxNonNegF32(inst->Arg(1), depth + 1);
        if (a < 0.0 || b < 0.0) {
            return -1.0;
        }
        return inst->GetOpcode() == IR::Opcode::FPMul32 ? a * b : a + b;
    }
    default:
        return -1.0;
    }
}

/// Inclusive upper bound of a 32-bit unsigned integer, or Unknown.
static u64 MaxU32(const IR::Value& value, int depth) {
    if (depth > MaxDepth) {
        return Unknown;
    }
    if (value.IsImmediate()) {
        return value.Type() == IR::Type::U32 ? u64(value.U32()) : Unknown;
    }
    const IR::Inst* inst = value.Inst();
    const auto arg = [&](size_t i) { return MaxU32(inst->Arg(i), depth + 1); };
    const auto fits = [](u64 v) { return v <= 0xFFFFFFFFull ? v : Unknown; };
    switch (inst->GetOpcode()) {
    case IR::Opcode::IAdd32: {
        const u64 a = arg(0), b = arg(1);
        return a == Unknown || b == Unknown ? Unknown : fits(a + b);
    }
    case IR::Opcode::IMul32: {
        const u64 a = arg(0), b = arg(1);
        return a == Unknown || b == Unknown ? Unknown : fits(a * b);
    }
    case IR::Opcode::ShiftLeftLogical32: {
        const u64 a = arg(0);
        const IR::Value s = inst->Arg(1);
        if (a == Unknown || !s.IsImmediate() || s.U32() >= 32) {
            return Unknown;
        }
        return fits(a << s.U32());
    }
    case IR::Opcode::ShiftRightLogical32: {
        const u64 a = arg(0);
        const IR::Value s = inst->Arg(1);
        if (a == Unknown || !s.IsImmediate()) {
            return Unknown;
        }
        return s.U32() >= 32 ? 0 : a >> s.U32();
    }
    case IR::Opcode::BitwiseAnd32: {
        const u64 a = arg(0), b = arg(1);
        return std::min(a, b);   // unsigned AND never exceeds either operand
    }
    case IR::Opcode::BitwiseOr32: {
        const u64 a = arg(0), b = arg(1);
        return a == Unknown || b == Unknown ? Unknown : fits(a + b);
    }
    case IR::Opcode::UMin32:
        return std::min(arg(0), arg(1));
    case IR::Opcode::BitFieldUExtract: {
        const IR::Value count = inst->Arg(2);
        if (!count.IsImmediate()) {
            return Unknown;
        }
        const u32 bits = count.U32();
        const u64 field = bits >= 32 ? 0xFFFFFFFFull : (u64{1} << bits) - 1;
        const IR::Value offset = inst->Arg(1);
        const u64 base = arg(0);
        if (base != Unknown && offset.IsImmediate() && offset.U32() < 32) {
            return std::min(field, base >> offset.U32());
        }
        return field;
    }
    case IR::Opcode::ConvertS32F32:
    case IR::Opcode::ConvertU32F32: {
        const double f = MaxNonNegF32(inst->Arg(0), depth + 1);
        if (f < 0.0 || f >= 4294967296.0) {
            return Unknown;
        }
        return static_cast<u64>(f);   // conversion truncates: [0, f] -> [0, floor(f)]
    }
    default:
        return Unknown;
    }
}

/// Bytes per element and elements per access of a buffer load (the IR address is an element
/// index of the access's width); {0, 0} for loads not handled.
static std::pair<u32, u32> LoadShape(IR::Opcode op) {
    switch (op) {
    case IR::Opcode::LoadBufferU8:
        return {1, 1};
    case IR::Opcode::LoadBufferU16:
        return {2, 1};
    case IR::Opcode::LoadBufferU32:
    case IR::Opcode::LoadBufferF32:
        return {4, 1};
    case IR::Opcode::LoadBufferU32x2:
    case IR::Opcode::LoadBufferF32x2:
        return {4, 2};
    case IR::Opcode::LoadBufferU32x3:
    case IR::Opcode::LoadBufferF32x3:
        return {4, 3};
    case IR::Opcode::LoadBufferU32x4:
    case IR::Opcode::LoadBufferF32x4:
        return {4, 4};
    case IR::Opcode::LoadBufferU64:
        return {8, 1};
    default:
        return {0, 0};
    }
}
} // namespace ReadExtent

/// orbisport (2026-11-11): BufferResource::const_read_end. A guest binding gets a bound only when
/// every instruction that uses it is a ReadConstBuffer with an immediate dword index (after
/// constant propagation); any other use (a vector buffer load or store, an atomic, a computed
/// index) leaves it 0 = the whole V#.
/// orbisport (2026-11-14): vector loads whose index has a known upper bound (ReadExtent::MaxU32)
/// count too: GoT's 5e89a8b4 binds a 256 MiB V# (num_records unbounded) and reads records
/// 5 * int(4 * depth_compare) + 44 dwords, i.e. under 256 bytes; the whole range was made
/// resident in VRAM at a new base every frame (arena residency growth, out of memory).
static void CollectConstReadExtents(IR::Program& program) {
    Info& info = program.info;
    constexpr u32 Unbounded = ~0u;
    std::vector<u32> end(info.buffers.size(), 0);
    const auto is_buffer_use = [](const IR::Inst& inst) {
        switch (inst.GetOpcode()) {
        case IR::Opcode::ReadConstBuffer:
        case IR::Opcode::LoadBufferU8:
        case IR::Opcode::LoadBufferU16:
        case IR::Opcode::LoadBufferU32:
        case IR::Opcode::LoadBufferU32x2:
        case IR::Opcode::LoadBufferU32x3:
        case IR::Opcode::LoadBufferU32x4:
        case IR::Opcode::LoadBufferU64:
        case IR::Opcode::LoadBufferF32:
        case IR::Opcode::LoadBufferF32x2:
        case IR::Opcode::LoadBufferF32x3:
        case IR::Opcode::LoadBufferF32x4:
        case IR::Opcode::LoadBufferFormatF32:
            return true;
        default:
            return IsBufferStore(inst); // stores and atomics
        }
    };
    for (IR::Block* const block : program.post_order_blocks) {
        for (const IR::Inst& inst : block->Instructions()) {
            if (!is_buffer_use(inst)) {
                continue;
            }
            const IR::Value handle = inst.Arg(0);
            if (!handle.IsImmediate() || handle.U32() >= end.size()) {
                // An unpatched handle: no binding can be bounded safely.
                std::fill(end.begin(), end.end(), Unbounded);
                continue;
            }
            u32& e = end[handle.U32()];
            if (inst.GetOpcode() == IR::Opcode::ReadConstBuffer && inst.Arg(1).IsImmediate() &&
                e != Unbounded) {
                const u64 byte_end = (u64(inst.Arg(1).U32()) + 1) * 4;
                e = byte_end >= Unbounded ? Unbounded : std::max<u32>(e, u32(byte_end));
            } else if (const auto [elem_bytes, elems] = ReadExtent::LoadShape(inst.GetOpcode());
                       elem_bytes != 0 && e != Unbounded) {
                const u64 max_index = ReadExtent::MaxU32(inst.Arg(1), 0);
                const u64 byte_end = max_index == ReadExtent::Unknown
                                         ? u64(Unbounded)
                                         : (max_index + elems) * elem_bytes;
                e = byte_end >= Unbounded ? Unbounded : std::max<u32>(e, u32(byte_end));
            } else {
                e = Unbounded;
            }
        }
    }
    for (size_t i = 0; i < info.buffers.size(); ++i) {
        auto& buffer = info.buffers[i];
        buffer.const_read_end = 0;
        if (buffer.buffer_type == BufferType::Guest && !buffer.is_written && end[i] != 0 &&
            end[i] != Unbounded) {
            buffer.const_read_end = end[i];
        }
    }
}

void CollectShaderInfoPass(IR::Program& program, const Profile& profile) {
    Info& info = program.info;
    for (IR::Block* const block : program.post_order_blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            Visit(info, inst);
        }
    }
    CollectConstReadExtents(program);

    if (!EmulatorSettings.IsDirectMemoryAccessEnabled()) {
        info.uses_dma = false;
        info.readconst_types = Info::ReadConstType::None;
    }

    if (info.uses_dma) {
        info.buffers.push_back({
            .used_types = IR::Type::U64,
            .buffer_type = BufferType::BdaPagetable,
            .is_written = true,
        });
        info.buffers.push_back({
            .used_types = IR::Type::U32,
            .buffer_type = BufferType::FaultBuffer,
            .is_written = true,
        });
        LOG_ERROR(Render, "Enabling DMA for shader {:#x}", info.pgm_hash);
    }
}

} // namespace Shader::Optimization
