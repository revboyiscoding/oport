// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "shader_recompiler/backend/spirv/emit_spirv_instructions.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {

Id SubgroupScope(EmitContext& ctx) {
    return ctx.ConstU32(static_cast<u32>(spv::Scope::Subgroup));
}

Id EmitWarpId(EmitContext& ctx) {
    UNREACHABLE();
}

Id EmitLaneId(EmitContext& ctx) {
    return ctx.OpLoad(ctx.U32[1], ctx.subgroup_local_invocation_id);
}

Id EmitQuadBroadcast(EmitContext& ctx, Id value, Id index) {
    return ctx.OpGroupNonUniformQuadBroadcast(ctx.U32[1], SubgroupScope(ctx), value, index);
}

Id EmitReadFirstLane(EmitContext& ctx, Id value) {
    return ctx.OpGroupNonUniformBroadcastFirst(ctx.U32[1], SubgroupScope(ctx), value);
}

Id EmitShuffle(EmitContext& ctx, Id value, Id index) {
    return ctx.OpGroupNonUniformShuffle(ctx.U32[1], SubgroupScope(ctx), value, index);
}

// orbisport (2026-11-13, Ghost of Tsushima's terrain shaders hung the GPU): GCN code reduces across
// the wave after enabling all 64 lanes and filling the disabled ones with an identity value (e.g.
// s_or_saveexec exec=-1; v_cndmask -1 for a min). SPIR-V cannot wake invocations that are not
// running, so reading one (or lane 32..63 of a 32-wide subgroup) is undefined; NVIDIA returned
// values that kept a "loop until the wave minimum is 255" waterfall going forever (device lost).
// When the source lane is not active: ShuffleXor returns the invocation's own value (the identity
// of the min / max / and / or butterflies these idioms use), ReadLane the first active lane's value
// (after a butterfly all active lanes agree). Results with an active source lane are unchanged.
static Id LaneIsActive(EmitContext& ctx, Id lane) {
    // Ballot bits of invocations that are not active or not in the subgroup are zero.
    const Id ballot = ctx.OpGroupNonUniformBallot(ctx.U32[4], SubgroupScope(ctx), ctx.true_value);
    const Id in_range = ctx.OpULessThan(ctx.U1[1], lane, ctx.ConstU32(128U));
    const Id clamped = ctx.OpBitwiseAnd(ctx.U32[1], lane, ctx.ConstU32(127U));
    const Id word = ctx.OpVectorExtractDynamic(ctx.U32[1], ballot,
                                               ctx.OpShiftRightLogical(ctx.U32[1], clamped,
                                                                       ctx.ConstU32(5U)));
    const Id bit = ctx.OpBitwiseAnd(
        ctx.U32[1],
        ctx.OpShiftRightLogical(ctx.U32[1], word,
                                ctx.OpBitwiseAnd(ctx.U32[1], clamped, ctx.ConstU32(31U))),
        ctx.ConstU32(1U));
    return ctx.OpLogicalAnd(ctx.U1[1], in_range, ctx.OpINotEqual(ctx.U1[1], bit, ctx.u32_zero_value));
}

Id EmitShuffleXor(EmitContext& ctx, Id value, Id mask) {
    const Id shuffled = ctx.OpGroupNonUniformShuffleXor(ctx.U32[1], SubgroupScope(ctx), value, mask);
    const Id source = ctx.OpBitwiseXor(ctx.U32[1], EmitLaneId(ctx), mask);
    return ctx.OpSelect(ctx.U32[1], LaneIsActive(ctx, source), shuffled, value);
}

Id EmitReadLane(EmitContext& ctx, Id value, Id lane) {
    const Id read = ctx.OpGroupNonUniformBroadcast(ctx.U32[1], SubgroupScope(ctx), value, lane);
    const Id first = ctx.OpGroupNonUniformBroadcastFirst(ctx.U32[1], SubgroupScope(ctx), value);
    return ctx.OpSelect(ctx.U32[1], LaneIsActive(ctx, lane), read, first);
}

Id EmitWriteLane(EmitContext& ctx, Id value, Id write_value, u32 lane) {
    return ctx.u32_zero_value;
}

Id EmitBallot(EmitContext& ctx, Id bit) {
    const Id ballot{ctx.OpGroupNonUniformBallot(ctx.U32[4], SubgroupScope(ctx), bit)};
    return ctx.OpBitcast(ctx.U64, ctx.OpVectorShuffle(ctx.U32[2], ballot, ballot, 0, 1));
}

// orbisport (2026-11-13, Ghost of Tsushima's cs b5500bd4 lost the device): S_FF1_I32_B64 is a scalar
// "lowest set bit of a 64-bit value", also used on masks loaded from memory (`while (mask) { i =
// ff1(mask); clear bit i; ... }`). OpGroupNonUniformBallotFindLSB only sees the bits of invocations
// in the subgroup: on 32-wide subgroups bits 32..63 were never found, never cleared, and such loops
// never ended. A plain 64-bit find-LSB gives the same answer for real lane masks.
Id EmitBallotFindLsb(EmitContext& ctx, Id mask) {
    return EmitFindILsb64(ctx, mask);
}


Id EmitInverseBallot(EmitContext& ctx, Id mask) {
    const Id value{ctx.OpCompositeConstruct(ctx.U32[4], ctx.OpBitcast(ctx.U32[2], mask),
                                            ctx.u32_zero_value, ctx.u32_zero_value)};
    return ctx.OpGroupNonUniformInverseBallot(ctx.U1[1], SubgroupScope(ctx), value);
}

Id EmitGroupAny(EmitContext& ctx, Id bit) {
    return ctx.OpGroupNonUniformAny(ctx.U1[1], SubgroupScope(ctx), bit);
}

} // namespace Shader::Backend::SPIRV
