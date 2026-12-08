// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <cstdlib>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>
#include "common/assert.h"
#include "shader_recompiler/ir/ir_emitter.h"
#include "common/logging/log.h"
#include "shader_recompiler/ir/passes/ir_passes.h"
#include "shader_recompiler/ir/passes/resource_pass.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/resource.h"

namespace Shader::Optimization {

static bool IsSharpSource(const IR::Inst* inst) {
    return inst->GetOpcode() == IR::Opcode::GetUserData ||
           inst->GetOpcode() == IR::Opcode::ReadConst ||
           inst->GetOpcode() == IR::Opcode::ReadConstBuffer;
}

struct StridePatchResult {
    IR::Value vsharp_dw1;
    u32 dw1_mask;
    bool found;
};
StridePatchResult CheckStridePatchPattern(IR::Value value) {
    // s_or_b32        s37, s101, 0x400000
    // s_mov_b32       s36, s100
    // s_mov_b32       s38, -1
    // s_mov_b32       s39, 0x2000c004
    // s_movk_i32      s0, 0x6d0
    // buffer_load_dwordx4 v[17:20], v59, s[36:39], s0 idxen

    auto* inst = value.TryInst();
    if (!inst) {
        return {value, 0, false};
    }
    if (inst->GetOpcode() != IR::Opcode::BitwiseOr32 || !inst->Arg(1).IsImmediate()) {
        return {value, 0, false};
    }
    return {inst->Arg(0), inst->Arg(1).U32(), true};
}

struct InlineCbufResult {
    IR::Value vsharp_dw0;
    bool found;
};
InlineCbufResult CheckInlineCbufPattern(IR::Value value) {
    // Assuming V# is in s[32:35]
    // The next pattern:
    //  s_getpc_b64 s[32:33]
    //  s_add_u32   s32, <const>, s32
    //  s_addc_u32  s33, 0, s33
    //  s_mov_b32   s35, <const>
    //  s_movk_i32  s34, <const>
    //  buffer_load_format_xyz v[8:10], v1, s[32:35], 0 ...
    // is used to define an inline constant buffer

    auto* inst = value.TryInst();
    if (!inst) {
        return {value, false};
    }
    if (inst->GetOpcode() != IR::Opcode::IAdd32 ||
        inst->Arg(0).IsImmediate() == inst->Arg(1).IsImmediate()) {
        return {value, false};
    }
    const u32 offset = inst->Arg(0).IsImmediate() ? inst->Arg(0).U32() : inst->Arg(1).U32();
    auto* prod = inst->Arg(0).IsImmediate() ? inst->Arg(1).Inst() : inst->Arg(0).Inst();
    if (prod->GetOpcode() != IR::Opcode::GetPcLo) {
        return {value, false};
    }
    return {IR::Value{prod->Arg(0).U32() + offset}, true};
}

struct CubeTo2DArrayResult {
    IR::Value tsharp_dw3;
    IR::Value tsharp_dw4;
    bool found;
};
CubeTo2DArrayResult CheckCubeTo2DArrayPattern(IR::Value dword3, IR::Value dword4) {
    // Assuming T# is in s[12:19]
    // The next pattern:
    //  s_bfe_u32       vcc_lo, s16, 0xd0000
    //  s_mul_i32       vcc_lo, vcc_lo, 6
    //  s_add_i32       vcc_lo, vcc_lo, 5
    //  s_and_b32       vcc_hi, 0x1fff, vcc_lo
    //  s_and_b32       vcc_lo, s16, 0xffffe000
    //  s_or_b32        s16, vcc_hi, vcc_lo
    //  s_and_b32       vcc_lo, s15, 0xfffffff
    //  s_or_b32        s15, 0xd0000000, vcc_lo
    //  image_load_mip  v[4:7], v[0:3], s[12:19] dmask:15 da
    // is used to convert the resource from cubemap to 2d-array

    // Check pattern that forces type to Color2DArray
    auto* dw3_inst = dword3.TryInst();
    if (!dw3_inst) {
        return {dword3, dword4, false};
    }

    if (dw3_inst->GetOpcode() != IR::Opcode::BitwiseOr32 || dw3_inst->Arg(1).IsImmediate() ||
        !dw3_inst->Arg(0).IsImmediate() || dw3_inst->Arg(0).U32() != 0xd0000000u) {
        return {dword3, dword4, false};
    }

    auto* dw3_and = dw3_inst->Arg(1).Inst();
    if (dw3_and->GetOpcode() != IR::Opcode::BitwiseAnd32 || !dw3_and->Arg(1).IsImmediate() ||
        dw3_and->Arg(1).U32() != 0xfffffffu) {
        return {dword3, dword4, false};
    }

    // Check pattern that translates cubemap depth to slices
    auto* dw4_inst = dword4.TryInst();
    if (!dw4_inst) {
        return {dword3, dword4, false};
    }

    if (dw4_inst->GetOpcode() != IR::Opcode::BitwiseOr32 || dw4_inst->Arg(0).IsImmediate() ||
        dw4_inst->Arg(1).IsImmediate()) {
        return {dword3, dword4, false};
    }

    auto* dw4_rhs = dw4_inst->Arg(1).Inst();
    if (dw4_rhs->GetOpcode() != IR::Opcode::BitwiseAnd32 || !dw4_rhs->Arg(1).IsImmediate() ||
        dw4_rhs->Arg(1).U32() != 0xffffe000u) {
        return {dword3, dword4, false};
    }

    return {dw3_and->Arg(0), dw4_rhs->Arg(0), true};
}

struct AnisoLod0Result {
    IR::Value ssharp_dw0;
    IR::Value tsharp_dw3;
    bool found;
};
AnisoLod0Result CheckDisableAnisoLod0Pattern(IR::Value value) {
    // Assuming S# is in s[12:15] and T# is in s[4:11]
    // The next pattern:
    //  s_bfe_u32     s0, s7,  $0x0008000c
    //  s_and_b32     s1, s12, $0xfffff1ff
    //  s_cmp_eq_u32  s0, 0
    //  s_cselect_b32 s0, s1, s12
    //  s_mov_b32     s12, s0
    // is used to disable anisotropy in the sampler if the sampled texture doesn't have mips

    auto* inst = value.TryInst();
    if (!inst) {
        return {value, {}, false};
    }

    if (inst->GetOpcode() != IR::Opcode::SelectU32) {
        return {value, {}, false};
    }

    // Select should be based on zero check
    const auto* prod0 = inst->Arg(0).Inst();
    if (prod0->GetOpcode() != IR::Opcode::IEqual32 ||
        !(prod0->Arg(1).IsImmediate() && prod0->Arg(1).U32() == 0u)) {
        return {value, {}, false};
    }

    auto* prod0_arg0 = prod0->Arg(0).Inst();
    ASSERT(prod0_arg0->GetOpcode() != IR::Opcode::Phi);

    // The bits range is for lods (note that constants are changed after constant propagation pass)
    if (prod0_arg0->GetOpcode() != IR::Opcode::BitFieldUExtract ||
        !(prod0_arg0->Arg(1).IsImmediate() && prod0_arg0->Arg(1).U32() == 12) ||
        !(prod0_arg0->Arg(2).IsImmediate() && prod0_arg0->Arg(2).U32() == 8)) {
        return {value, {}, false};
    }

    // Make sure mask is masking out anisotropy
    const auto* prod1 = inst->Arg(1).Inst();
    if (prod1->GetOpcode() != IR::Opcode::BitwiseAnd32 || prod1->Arg(1).U32() != 0xfffff1ff) {
        return {value, {}, false};
    }

    // We're working on the first dword of S#
    auto* prod2 = inst->Arg(2).Inst();
    ASSERT(prod2->GetOpcode() != IR::Opcode::Phi);
    return {inst->Arg(2), prod0_arg0->Arg(0), true};
}

struct SamplerPatchResult {
    IR::Value ssharp_dw0;
    bool found;
};
SamplerPatchResult CheckForceClampToWrapPattern(IR::Value value) {
    // s_and_b32 s12, 0xfffffe00, s12
    // is used to force clamp_x/y/z to wrap

    auto* inst = value.TryInst();
    if (!inst) {
        return {value, false};
    }

    if (inst->GetOpcode() != IR::Opcode::BitwiseAnd32 || !inst->Arg(0).IsImmediate() ||
        inst->Arg(0).U32() != 0xfffffe00u) {
        return {value, false};
    }

    return {inst->Arg(1), true};
}

SamplerPatchResult CheckForceClampToLastTexelPattern(IR::Value value) {
    // s_and_b32 s12, 0xfffffe00, s12
    // s_or_b32  0x12, s12
    // is used to force clamp_x/y to last texel

    auto* inst = value.TryInst();
    if (!inst) {
        return {value, false};
    }

    if (inst->GetOpcode() != IR::Opcode::BitwiseOr32 || inst->Arg(1).IsImmediate() ||
        !inst->Arg(0).IsImmediate() || inst->Arg(0).U32() != 0x12u) {
        return {value, false};
    }

    auto* prod = inst->Arg(1).Inst();
    if (prod->GetOpcode() != IR::Opcode::BitwiseAnd32 || !prod->Arg(0).IsImmediate() ||
        prod->Arg(0).U32() != 0xfffffe00u) {
        return {value, false};
    }

    return {prod->Arg(1), true};
}

SamplerPatchResult CheckClearAnisoRatioAndThresholdPattern(IR::Value value) {
    // s_and_b32 s12, s12, 0xfff8f1ff
    // is used to clear anisotropy ratio and threshold fields

    auto* inst = value.TryInst();
    if (!inst) {
        return {value, false};
    }

    if (inst->GetOpcode() != IR::Opcode::BitwiseAnd32 || !inst->Arg(1).IsImmediate() ||
        inst->Arg(1).U32() != 0xfff8f1ffu) {
        return {value, false};
    }

    return {inst->Arg(0), true};
}

IR::Inst* FindSharpSource(IR::Inst* handle) {
    ASSERT(IsSharpSource(handle));
    return handle;
}

// orbisport (2026-11-13, debug stopgap): Ghost of Tsushima's cs b5500bd4 picks a V# with an if/else
// (Phi of two ReadConst descriptor reads). A binding has one fixed source, so this is unsupported;
// ORBIS_PHI_SHARP_FIRST=1 binds the Phi's first input when every input is a descriptor read (wrong
// whenever the other branch runs). Off by default: the shader then stops at the assertion below.
static void ResolvePhiSharpDwords(SharpReference& sharp) {
    static const bool enabled = [] {
        const char* e = std::getenv("ORBIS_PHI_SHARP_FIRST");
        return e && e[0] == '1';
    }();
    if (!enabled) {
        return;
    }
    for (size_t i = 0; i < sharp.num_dwords; i++) {
        IR::Inst* phi = sharp.dwords[i].TryInst();
        if (!phi || phi->GetOpcode() != IR::Opcode::Phi || phi->NumArgs() == 0) {
            continue;
        }
        bool all_sources = true;
        for (size_t a = 0; a < phi->NumArgs(); ++a) {
            const IR::Inst* in = phi->Arg(a).TryInst();
            all_sources &= in && IsSharpSource(in);
        }
        if (all_sources) {
            LOG_WARNING(Render_Recompiler,
                        "orbisport: sharp dword {} chosen by a Phi of {} descriptor reads; binding the "
                        "first (ORBIS_PHI_SHARP_FIRST)", i, phi->NumArgs());
            sharp.dwords[i] = phi->Arg(0);
        }
    }
}

void MarkReadConstBufferSharpSources(const SharpReference& sharp) {
    // In cases of bindless sharp fetches mark all producer instructions
    // so the extended userdata flattening pass will include them.
    for (size_t i = 0; i < sharp.num_dwords; i++) {
        IR::Inst* source = sharp.dwords[i].TryInst();
        if (!source) {
            continue;
        }
        // orbisport (2026-11-13): name the producer (Ghost of Tsushima's terrain stage hit this).
        ASSERT_MSG(IsSharpSource(source), "Sharp dword {} comes from {} (not a user data / constant read)",
                   i, IR::NameOf(source->GetOpcode()));
        if (source->GetOpcode() == IR::Opcode::ReadConstBuffer) {
            auto flags = source->Flags<IR::BufferInstInfo>();
            flags.sharp_source.Assign(1u);
            source->SetFlags(flags);
        }
    }
}

void DiscoverBufferSharp(IR::Block& block, IR::Inst& inst, ResourceDiscoveryList& resources) {
    IR::Inst* handle = inst.Arg(0).Inst();
    auto& resource = resources.emplace_back(&inst);
    auto& vsharp = resource.sharps[0];

    // Gather V# dwords
    vsharp.num_dwords = handle->NumArgs();
    for (size_t i = 0; i < handle->NumArgs(); ++i) {
        vsharp.dwords[i] = handle->Arg(i);
        if (auto* inst = vsharp.dwords[i].TryInst();
            inst && inst->GetOpcode() == IR::Opcode::ReadFirstLane) {
            vsharp.dwords[i] = inst->Arg(0);
        }
    }

    // Attempt to "see through" various V# access patterns and have binding reproduce them
    if (auto [dword0, found] = CheckInlineCbufPattern(vsharp.dwords[0]); found) {
        vsharp.post_op = SharpFetchPostOp::OffsetByProgramBase;
        vsharp.dwords[0] = dword0;
        // orbisport: dword1 is the s_addc carry (base_hi, added back via the program base),
        // but games may OR stride/swizzle bits into it, e.g. TLOU's DoF blur (cs a50aef3a):
        //   s_or_b32 s1, s1, 0x100000   ; stride 16, then idxen+offen loads with index*16+off.
        // Dropping dword1 entirely made stride 0, so index*stride folded away and the weight
        // lookup became (4*coc & 15): wrong weights for CoC >= 4 -> rainbow streaks.
        // Keep the immediate non-address bits (stride, cache_swizzle, swizzle_enable).
        u32 dw1_keep = 0;
        const IR::Value dw1 = vsharp.dwords[1];
        if (dw1.IsImmediate()) {
            dw1_keep = dw1.U32();
        } else if (auto* dw1_inst = dw1.TryInst();
                   dw1_inst && dw1_inst->GetOpcode() == IR::Opcode::BitwiseOr32 &&
                   dw1_inst->Arg(0).IsImmediate() != dw1_inst->Arg(1).IsImmediate()) {
            dw1_keep = dw1_inst->Arg(0).IsImmediate() ? dw1_inst->Arg(0).U32()
                                                      : dw1_inst->Arg(1).U32();
        }
        vsharp.dwords[1] = IR::Value{dw1_keep & 0xFFFF0000u};
    } else if (auto [dword1, mask, found] = CheckStridePatchPattern(handle->Arg(1)); found) {
        vsharp.post_op = SharpFetchPostOp::BitwiseOrDw1WithImm;
        vsharp.post_op_data.dw1_mask = mask;
        vsharp.dwords[1] = dword1;
    }

    ResolvePhiSharpDwords(vsharp);
    MarkReadConstBufferSharpSources(vsharp);
}

void DiscoverImageSharp(IR::Block& block, IR::Inst& inst, ResourceDiscoveryList& resources) {
    IR::Inst* image_handle = inst.Arg(0).Inst();
    ASSERT(image_handle->GetOpcode() == IR::Opcode::ImageHandle);
    auto& resource = resources.emplace_back(&inst);
    auto& tsharp = resource.sharps[0];

    // Gather T# dwords
    IR::Inst* tsharp_low = image_handle->Arg(0).Inst();
    for (size_t i = 0; i < tsharp_low->NumArgs(); ++i) {
        tsharp.dwords[tsharp.num_dwords++] = tsharp_low->Arg(i);
    }
    if (auto tsharp_high = image_handle->Arg(1).TryInst()) {
        for (size_t i = 0; i < tsharp_high->NumArgs(); ++i) {
            tsharp.dwords[tsharp.num_dwords++] = tsharp_high->Arg(i);
        }
    }

    if (auto [tsharp_dw3, tsharp_dw4, found] =
            CheckCubeTo2DArrayPattern(tsharp.dwords[3], tsharp.dwords[4]);
        found) {
        tsharp.post_op = SharpFetchPostOp::ConvertCubeTo2DArray;
        tsharp.dwords[3] = tsharp_dw3;
        tsharp.dwords[4] = tsharp_dw4;
    }

    ResolvePhiSharpDwords(tsharp);
    MarkReadConstBufferSharpSources(tsharp);

    if (inst.GetOpcode() != IR::Opcode::ImageSampleRaw) {
        return;
    }

    // Gather S# dwords
    const IR::Inst* sampler = inst.Arg(1).Inst();
    auto& ssharp = resource.sharps[1];
    for (size_t i = 0; i < sampler->NumArgs(); ++i) {
        ssharp.dwords[ssharp.num_dwords++] = sampler->Arg(i);
    }
    if (auto [ssharp_dw0, tsharp_dw3, found] = CheckDisableAnisoLod0Pattern(ssharp.dwords[0]);
        found) {
        ssharp.post_op = SharpFetchPostOp::DisableAnisoIfSingleLod;
        ssharp.post_op_data.lod_prod = tsharp_dw3;
        ssharp.dwords[0] = ssharp_dw0;
    } else if (auto [ssharp_dw0, found] = CheckForceClampToWrapPattern(ssharp.dwords[0]); found) {
        ssharp.post_op = SharpFetchPostOp::ForceRepeatXyzClamp;
        ssharp.dwords[0] = ssharp_dw0;
    } else if (auto [ssharp_dw0, found] = CheckForceClampToLastTexelPattern(ssharp.dwords[0]);
               found) {
        ssharp.post_op = SharpFetchPostOp::ForceLastTexelXyClamp;
        ssharp.dwords[0] = ssharp_dw0;
    } else if (auto [ssharp_dw0, found] = CheckClearAnisoRatioAndThresholdPattern(ssharp.dwords[0]);
               found) {
        ssharp.post_op = SharpFetchPostOp::ClearAnisoRatioAndThreshold;
        ssharp.dwords[0] = ssharp_dw0;
    }

    ResolvePhiSharpDwords(ssharp);
    MarkReadConstBufferSharpSources(ssharp);
}

// orbisport (2026-11-13): buffer loads whose V# is chosen by control flow. Ghost of Tsushima's
// cs b5500bd4 reads its V# from one of two places of the same user-data table (dwords 32..35 or
// 28..31) in an if/else, so every V# dword is a Phi of two ReadConst. A binding has one fixed
// source; here each such load becomes one load per incoming edge (its V# re-read at the load, where
// the table pointer is available), and a Phi of booleans in the merge block selects the result
// the invocation's own path produced, so the result per invocation is the original one.
// Loads only (no stores / atomics: both sides would run), 2 incoming edges, V# dwords that are
// immediates, user data or ReadConst of a user-data pointer with an immediate offset.
namespace {
bool IsPlainBufferLoad(IR::Opcode op) {
    switch (op) {
    case IR::Opcode::LoadBufferU32:
    case IR::Opcode::LoadBufferU32x2:
    case IR::Opcode::LoadBufferU32x3:
    case IR::Opcode::LoadBufferU32x4:
    case IR::Opcode::LoadBufferF32:
    case IR::Opcode::LoadBufferF32x2:
    case IR::Opcode::LoadBufferF32x3:
    case IR::Opcode::LoadBufferF32x4:
    case IR::Opcode::LoadBufferFormatF32:
        return true;
    default:
        return false;
    }
}

// A value that can be rebuilt anywhere: an immediate or user data (both available everywhere).
bool IsEverywhere(const IR::Value& v) {
    if (v.IsImmediate()) return true;
    const IR::Inst* in = v.TryInst();
    return in && in->GetOpcode() == IR::Opcode::GetUserData;
}

// Rebuilds a V# dword at the insertion point of `ir`, or returns an empty value if it can't.
std::optional<IR::Value> Rematerialize(IR::IREmitter& ir, const IR::Value& v) {
    if (IsEverywhere(v)) return v;
    const IR::Inst* in = v.TryInst();
    if (!in || in->GetOpcode() != IR::Opcode::ReadConst || !in->Arg(1).IsImmediate()) {
        return std::nullopt;
    }
    const IR::Inst* base = in->Arg(0).TryInst();
    if (!base || base->GetOpcode() != IR::Opcode::CompositeConstructU32x2 ||
        !IsEverywhere(base->Arg(0)) || !IsEverywhere(base->Arg(1))) {
        return std::nullopt;
    }
    const IR::Value pointer = ir.CompositeConstruct(base->Arg(0), base->Arg(1));
    return IR::Value{ir.ReadConst(pointer, IR::U32{in->Arg(1)})};
}

void SplitPhiDescriptorLoads(IR::Program& program) {
    std::vector<IR::Inst*> candidates;
    for (IR::Block* const block : program.blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (!IsPlainBufferLoad(inst.GetOpcode()) || inst.NumArgs() != 2) continue;
            const IR::Inst* vsharp = inst.Arg(0).TryInst();
            if (!vsharp || vsharp->GetOpcode() != IR::Opcode::CompositeConstructU32x4) continue;
            for (size_t d = 0; d < 4; ++d) {
                const IR::Inst* dw = vsharp->Arg(d).TryInst();
                if (dw && dw->GetOpcode() == IR::Opcode::Phi) {
                    candidates.push_back(&inst);
                    break;
                }
            }
        }
    }
    std::unordered_map<IR::Block*, IR::Inst*> selectors; // merge block -> U1 Phi (true on edge 0)
    u32 split = 0, skipped = 0;
    for (IR::Inst* inst : candidates) {
        const IR::Inst* vsharp = inst->Arg(0).Inst();
        // Every Phi dword: same merge block, the same two incoming blocks.
        IR::Block* merge = nullptr;
        std::array<IR::Block*, 2> preds{};
        bool ok = true;
        for (size_t d = 0; d < 4 && ok; ++d) {
            const IR::Inst* dw = vsharp->Arg(d).TryInst();
            if (!dw || dw->GetOpcode() != IR::Opcode::Phi) {
                ok = IsEverywhere(vsharp->Arg(d)) || dw != nullptr; // other dwords dominate the load already
                continue;
            }
            if (dw->NumArgs() != 2) { ok = false; break; }
            if (!merge) {
                merge = dw->GetParent();
                preds = {dw->PhiBlock(0), dw->PhiBlock(1)};
            } else if (dw->GetParent() != merge || dw->PhiBlock(0) != preds[0] ||
                       dw->PhiBlock(1) != preds[1]) {
                ok = false;
            }
        }
        if (!ok || !merge) { ++skipped; continue; }

        IR::Block* const block = inst->GetParent();
        IR::IREmitter ir{*block, IR::Block::InstructionList::s_iterator_to(*inst)};
        std::array<IR::Value, 2> loads;
        for (size_t edge = 0; edge < 2 && ok; ++edge) {
            std::array<IR::Value, 4> dwords;
            for (size_t d = 0; d < 4 && ok; ++d) {
                const IR::Value v = vsharp->Arg(d);
                const IR::Inst* dw = v.TryInst();
                if (dw && dw->GetOpcode() == IR::Opcode::Phi) {
                    const auto r = Rematerialize(ir, dw->Arg(edge));
                    if (!r) { ok = false; break; }
                    dwords[d] = *r;
                } else {
                    dwords[d] = v;
                }
            }
            if (!ok) break;
            const IR::Value handle = ir.CompositeConstruct(dwords[0], dwords[1], dwords[2], dwords[3]);
            const auto it = block->PrependNewInst(IR::Block::InstructionList::s_iterator_to(*inst),
                                                  inst->GetOpcode(), {handle, inst->Arg(1)},
                                                  inst->Flags<u32>());
            loads[edge] = IR::Value{&*it};
        }
        if (!ok) { ++skipped; continue; } // the partial rebuild is dead code, removed later

        IR::Inst*& selector = selectors[merge];
        if (!selector) {
            const auto it = merge->PrependNewInst(merge->begin(), IR::Opcode::Phi, {},
                                                  static_cast<u32>(IR::Type::U1));
            selector = &*it;
            selector->AddPhiOperand(preds[0], IR::Value{true});
            selector->AddPhiOperand(preds[1], IR::Value{false});
        }
        const IR::U1 take_first{IR::Value{selector}};
        IR::Value result;
        const IR::Type type = inst->Type();
        if (type == IR::Type::U32 || type == IR::Type::F32) {
            result = ir.Select(take_first, loads[0], loads[1]);
        } else {
            const size_t n = type == IR::Type::U32x2 || type == IR::Type::F32x2   ? 2
                             : type == IR::Type::U32x3 || type == IR::Type::F32x3 ? 3
                                                                                  : 4;
            std::array<IR::Value, 4> parts;
            for (size_t c = 0; c < n; ++c) {
                parts[c] = ir.Select(take_first, ir.CompositeExtract(loads[0], c),
                                     ir.CompositeExtract(loads[1], c));
            }
            result = ir.CompositeConstruct(std::span<const IR::Value>{parts.data(), n});
        }
        inst->ReplaceUsesWithAndRemove(result);
        ++split;
    }
    if (split || skipped) {
        LOG_WARNING(Render_Recompiler,
                    "orbisport: shader {:#x}: {} buffer loads with a V# chosen by control flow split "
                    "per path, {} left as they were",
                    program.info.pgm_hash, split, skipped);
    }
}
} // namespace

ResourceDiscoveryList ResourceDiscoverPass(IR::Program& program, const Profile& profile) {
    ResourceDiscoveryList sharp_usages;
    SplitPhiDescriptorLoads(program);

    for (IR::Block* const block : program.blocks) {
        for (IR::Inst& inst : block->Instructions()) {
            if (IsBufferInstruction(inst)) {
                DiscoverBufferSharp(*block, inst, sharp_usages);
            } else if (IsImageInstruction(inst)) {
                DiscoverImageSharp(*block, inst, sharp_usages);
            } else if (IsDataRingInstruction(inst)) {
                sharp_usages.emplace_back(&inst);
            }
        }
    }
    return sharp_usages;
}

} // namespace Shader::Optimization