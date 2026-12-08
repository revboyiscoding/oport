// SPDX-FileCopyrightText: Copyright 2021 yuzu Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "shader_recompiler/backend/spirv/emit_spirv_instructions.h"
#include "shader_recompiler/backend/spirv/spirv_emit_context.h"

namespace Shader::Backend::SPIRV {

// spartanport: every access is bounded like GCN LDS: out-of-range loads return 0, out-of-range
// stores land in a spare slot past the real size (EmitContext::SharedMemoryBoundedIndex).

Id EmitLoadSharedU16(EmitContext& ctx, Id offset) {
    const Id index{ctx.OpShiftRightLogical(ctx.U32[1], offset, ctx.ConstU32(1U))};
    const auto [bounded, in_bounds] = ctx.SharedMemoryBoundedIndex(index, 2u);
    const Id pointer = ctx.EmitSharedMemoryAccess(ctx.shared_u16, ctx.shared_memory_u16, bounded);
    const Id value = ctx.OpLoad(ctx.U16, pointer);
    return ctx.OpSelect(ctx.U16, in_bounds, value, ctx.Constant(ctx.U16, 0U));
}

Id EmitLoadSharedU32(EmitContext& ctx, Id offset) {
    const Id index{ctx.OpShiftRightLogical(ctx.U32[1], offset, ctx.ConstU32(2U))};
    const auto [bounded, in_bounds] = ctx.SharedMemoryBoundedIndex(index, 4u);
    const Id pointer = ctx.EmitSharedMemoryAccess(ctx.shared_u32, ctx.shared_memory_u32, bounded);
    const Id value = ctx.OpLoad(ctx.U32[1], pointer);
    return ctx.OpSelect(ctx.U32[1], in_bounds, value, ctx.u32_zero_value);
}

Id EmitLoadSharedU64(EmitContext& ctx, Id offset) {
    const Id index{ctx.OpShiftRightLogical(ctx.U32[1], offset, ctx.ConstU32(3U))};
    const auto [bounded, in_bounds] = ctx.SharedMemoryBoundedIndex(index, 8u);
    const Id pointer = ctx.EmitSharedMemoryAccess(ctx.shared_u64, ctx.shared_memory_u64, bounded);
    const Id value = ctx.OpLoad(ctx.U64, pointer);
    return ctx.OpSelect(ctx.U64, in_bounds, value, ctx.Constant(ctx.U64, u64{0}));
}

void EmitWriteSharedU16(EmitContext& ctx, Id offset, Id value) {
    const Id index{ctx.OpShiftRightLogical(ctx.U32[1], offset, ctx.ConstU32(1U))};
    const Id bounded = ctx.SharedMemoryBoundedIndex(index, 2u).first;
    const Id pointer = ctx.EmitSharedMemoryAccess(ctx.shared_u16, ctx.shared_memory_u16, bounded);
    ctx.OpStore(pointer, value);
}

void EmitWriteSharedU32(EmitContext& ctx, Id offset, Id value) {
    const Id index{ctx.OpShiftRightLogical(ctx.U32[1], offset, ctx.ConstU32(2U))};
    const Id bounded = ctx.SharedMemoryBoundedIndex(index, 4u).first;
    const Id pointer = ctx.EmitSharedMemoryAccess(ctx.shared_u32, ctx.shared_memory_u32, bounded);
    ctx.OpStore(pointer, value);
}

void EmitWriteSharedU64(EmitContext& ctx, Id offset, Id value) {
    const Id index{ctx.OpShiftRightLogical(ctx.U32[1], offset, ctx.ConstU32(3U))};
    const Id bounded = ctx.SharedMemoryBoundedIndex(index, 8u).first;
    const Id pointer = ctx.EmitSharedMemoryAccess(ctx.shared_u64, ctx.shared_memory_u64, bounded);
    ctx.OpStore(pointer, value);
}

} // namespace Shader::Backend::SPIRV
