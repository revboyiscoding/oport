// SPDX-FileCopyrightText: Copyright 2026 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/logging/classes.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/ir/basic_block.h"
#include "shader_recompiler/ir/breadth_first_search.h"
#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/profile.h"

namespace Shader::Optimization {

static bool IsDivergentCondition(const IR::U1& condition) {
    if (condition.IsImmediate()) {
        return false;
    }
    const IR::Inst* const condition_inst = condition.Inst();
    return IR::BreadthFirstSearch(condition_inst,
                                  [](const IR::Inst* inst) -> std::optional<bool> {
                                      switch (inst->GetOpcode()) {
                                      case IR::Opcode::LaneId:
                                          return true;
                                      case IR::Opcode::GetAttributeU32:
                                          if (inst->Arg(0).Attribute() ==
                                              IR::Attribute::LocalInvocationId) {
                                              return true;
                                          }
                                          break;
                                      default:
                                          break;
                                      }
                                      return std::nullopt;
                                  })
        .value_or(false);
}

static std::vector<IR::Block*> FindUniformBlocks(const IR::Program& program) {
    using Type = IR::AbstractSyntaxNode::Type;

    struct ConditionalScope {
        const IR::Block* merge;
        bool divergent;
    };

    std::vector<IR::Block*> blocks;
    std::vector<ConditionalScope> conditionals;
    std::vector<const IR::Block*> loops;
    u32 divergence_depth{};
    for (const IR::AbstractSyntaxNode& node : program.syntax_list) {
        switch (node.type) {
        case Type::If: {
            const bool divergent = IsDivergentCondition(node.data.if_node.cond);
            conditionals.push_back({node.data.if_node.merge, divergent});
            divergence_depth += static_cast<u32>(divergent);
            break;
        }
        case Type::EndIf:
            ASSERT(!conditionals.empty() && conditionals.back().merge == node.data.end_if.merge);
            divergence_depth -= static_cast<u32>(conditionals.back().divergent);
            conditionals.pop_back();
            break;
        case Type::Loop:
            loops.push_back(node.data.loop.merge);
            break;
        case Type::Repeat:
            if (loops.empty() || loops.back() != node.data.repeat.merge) {
                return {};
            }
            loops.pop_back();
            break;
        case Type::Block:
            if (divergence_depth == 0 && loops.empty()) {
                blocks.push_back(node.data.block);
            }
            break;
        default:
            break;
        }
    }
    if (!conditionals.empty() || !loops.empty()) {
        return {};
    }
    return blocks;
}

void LowerWave64BallotPass(IR::Program& program, const RuntimeInfo& runtime_info,
                           const Profile& profile) {
    if (program.info.hw_stage != HwStage::Compute || profile.subgroup_size == 64) {
        return;
    }

    const auto [size_x, size_y, size_z] = runtime_info.hw.cs.workgroup_size;
    const u32 num_threads = size_x * size_y * size_z;
    if (num_threads <= 32) {
        return;
    }

    std::vector<IR::Inst*> worklist;
    u32 skipped[2] = {}; // ReadLane, Ballot left 32-lane (non-uniform control flow)
    const auto uniform_blocks = FindUniformBlocks(program);
    for (IR::Block* block : program.blocks) {
        const bool is_uniform = std::ranges::contains(uniform_blocks, block);
        const auto push_worklist = [&](IR::Inst& inst) {
            if (is_uniform) {
                worklist.push_back(&inst);
            } else {
                LOG_WARNING(Render_Recompiler, "{} instruction in non uniform control flow",
                            inst.GetOpcode());
                ++skipped[inst.GetOpcode() == IR::Opcode::Ballot ? 1 : 0];
            }
        };
        for (IR::Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() == IR::Opcode::ReadLane && inst.Arg(1).IsImmediate()) {
                push_worklist(inst);
            } else if (inst.GetOpcode() == IR::Opcode::Ballot) {
                // orbisport (2026-11-16): tried lowering every ballot (not only UnpackUint2x32
                // users): reached only 6 sites of GoT's 01d85313 (its compaction ballots are in
                // loops/branches) and the run ended in a device lost (barriers in code the
                // uniformity check wrongly calls uniform?). Reverted; see the handoff.
                const auto is_unpack = [](const IR::Use& use) {
                    return use.user->GetOpcode() == IR::Opcode::UnpackUint2x32;
                };
                if (std::ranges::any_of(inst.Uses(), is_unpack)) {
                    push_worklist(inst);
                } else if (!is_uniform) {
                    ++skipped[1];
                }
            } else if (inst.GetOpcode() == IR::Opcode::GetAttributeU32 &&
                       inst.Arg(0).Attribute() == IR::Attribute::SubgroupLtMask) {
                worklist.push_back(&inst);
            }
        }
    }
    if (worklist.size() || skipped[0] || skipped[1]) {
        std::printf("Wave64 lowering: shader %016llx (%u threads): %zu lowered, left 32-lane: "
                    "%u ReadLane, %u Ballot\n",
                    static_cast<unsigned long long>(program.info.pgm_hash), num_threads,
                    worklist.size(), skipped[0], skipped[1]);
        std::fflush(stdout);
    }
    // orbisport (2026-11-16): when some sites cannot be widened (in loops or lane-dependent ifs),
    // every lane becomes its own one-lane wave instead, the model of the Until Dawn PC port's gcn2spv
    // (reference/UntilDawn_PC/source/runtime/gcn2spv.c): ballot = this lane's bit, mbcnt = +0,
    // readlane/readfirstlane = own value. Exact for compaction (each surviving lane reserves its own
    // slot with its own atomic), append/consume and waterfall loops, needs no barriers (so no
    // divergent-barrier hang); a true cross-lane reduction becomes per lane.
    // GoT: foliage writer 01d85313 / 83c06d36 and culler 5065ed7b (cards 0 instances).
    // OFF by default (ORBIS_WAVE64_LANE_PRIVATE=1 turns it on): with it on, a RenderDoc capture
    // (042517, job gbufdraws) still showed the GoT card draws at 0 instances and the user saw no
    // change, so it is not what zeroes them; no proven benefit yet for a semantic change to 76 shaders.
    static const bool lane_private = [] {
        const char* e = std::getenv("ORBIS_WAVE64_LANE_PRIVATE");
        return e && e[0] == '1';
    }();
    if (lane_private && (skipped[0] || skipped[1])) {
        std::vector<IR::Inst*> sites;
        for (IR::Block* block : program.blocks) {
            for (IR::Inst& inst : block->Instructions()) {
                const auto op = inst.GetOpcode();
                if (op == IR::Opcode::Ballot || op == IR::Opcode::ReadLane ||
                    op == IR::Opcode::ReadFirstLane || op == IR::Opcode::InverseBallot ||
                    (op == IR::Opcode::GetAttributeU32 &&
                     inst.Arg(0).Attribute() == IR::Attribute::SubgroupLtMask)) {
                    sites.push_back(&inst);
                }
            }
        }
        for (IR::Inst* inst : sites) {
            IR::IREmitter ir{*inst->GetParent(), IR::Block::InstructionList::s_iterator_to(*inst)};
            switch (inst->GetOpcode()) {
            case IR::Opcode::Ballot: {
                const IR::U32 bit{ir.Select(IR::U1{inst->Arg(0)}, ir.Imm32(1u), ir.Imm32(0u))};
                inst->ReplaceUsesWithAndRemove(ir.PackUint2x32(ir.CompositeConstruct(bit, ir.Imm32(0u))));
                break;
            }
            case IR::Opcode::ReadLane:
            case IR::Opcode::ReadFirstLane:
                inst->ReplaceUsesWithAndRemove(inst->Arg(0));
                break;
            case IR::Opcode::InverseBallot: {
                const IR::U32 lo{ir.CompositeExtract(ir.UnpackUint2x32(IR::U64{inst->Arg(0)}), 0)};
                inst->ReplaceUsesWithAndRemove(ir.INotEqual(ir.BitwiseAnd(lo, ir.Imm32(1u)), ir.Imm32(0u)));
                break;
            }
            default: // SubgroupLtMask: no lower lanes in a one-lane wave
                inst->ReplaceUsesWithAndRemove(ir.Imm32(0u));
                break;
            }
        }
        std::printf("Wave64 lowering: shader %016llx: lane-private (one-lane waves), %zu sites\n",
                    static_cast<unsigned long long>(program.info.pgm_hash), sites.size());
        std::fflush(stdout);
        return;
    }
    if (worklist.empty()) {
        return;
    }

    const u32 scratch_base = Common::AlignUp(runtime_info.hw.cs.shared_memory_size, sizeof(u64));
    const u32 scratch_size =
        (Common::AlignUp(num_threads, 64) / profile.subgroup_size) * sizeof(u32);
    program.info.shared_memory_scratch_size =
        scratch_base + scratch_size - runtime_info.hw.cs.shared_memory_size;

    for (IR::Inst* inst : worklist) {
        LOG_INFO(Render_Recompiler, "Lowering {} instruction for wave64", inst->GetOpcode());
        IR::IREmitter ir{*inst->GetParent(), IR::Block::InstructionList::s_iterator_to(*inst)};
        const IR::U32 invocation_index = ir.GetAttributeU32(IR::Attribute::LocalInvocationIndex);
        const IR::U32 subgroup_id = ir.ShiftRightLogical(invocation_index, ir.Imm32(5));
        if (inst->GetOpcode() == IR::Opcode::Ballot) {
            const IR::U32 mask_low =
                IR::U32{ir.CompositeExtract(ir.UnpackUint2x32(ir.Ballot(IR::U1{inst->Arg(0)})), 0)};
            const IR::U32 offset =
                ir.IAdd(ir.Imm32(scratch_base), ir.ShiftLeftLogical(subgroup_id, ir.Imm32(2u)));
            ir.WriteShared(32, mask_low, offset);
            ir.Barrier();
            // orbisport (2026-11-16): read the wave's two words from the wave's base (offset & ~7),
            // as the ReadLane lowering below does. Loading from `offset` gave lanes 32-63 their own
            // word as the LOW half and the next wave's / unrelated LDS bytes as the high half: their
            // ballot was wrong, so every rank (mbcnt) and count derived from it in the upper half of
            // a 64-thread wave was wrong. GoT: the grass culler's lanes 32-63 wrote their instance
            // records into wrong output slots, colliding with lanes 0-31 -> a different blade won
            // each slot every frame (grass flicker); counts (lane 0) stayed right.
            const IR::U64 mask =
                IR::U64{ir.LoadShared(64, false, ir.BitwiseAnd(offset, ir.Imm32(~7u)))};
            ir.Barrier();
            inst->ReplaceUsesWithAndRemove(mask);
        } else if (inst->GetOpcode() == IR::Opcode::ReadLane) {
            const IR::U32 lane32 = ir.BitwiseAnd(IR::U32{inst->Arg(1)}, ir.Imm32(31));
            const IR::U32 half = ir.ShiftRightLogical(IR::U32{inst->Arg(1)}, ir.Imm32(5u));
            const IR::U32 offset =
                ir.IAdd(ir.Imm32(scratch_base), ir.ShiftLeftLogical(subgroup_id, ir.Imm32(2u)));
            ir.WriteShared(32, ir.ReadLane(IR::U32{inst->Arg(0)}, lane32), offset);
            ir.Barrier();
            const IR::U32 value =
                IR::U32{ir.LoadShared(32, false,
                                      ir.IAdd(ir.BitwiseAnd(offset, ir.Imm32(~7u)),
                                              ir.ShiftLeftLogical(half, ir.Imm32(2u))))};
            ir.Barrier();
            inst->ReplaceUsesWithAndRemove(value);
        } else if (inst->GetOpcode() == IR::Opcode::GetAttributeU32 &&
                   inst->Arg(0).Attribute() == IR::Attribute::SubgroupLtMask) {
            const IR::U32 subgroup_invocation_id = ir.BitwiseAnd(invocation_index, ir.Imm32(63));
            const IR::U64 mask = ir.ISub(
                ir.ShiftLeftLogical(ir.Imm64(u64{1}), subgroup_invocation_id), ir.Imm64(u64{1}));
            inst->ReplaceUsesWithAndRemove(
                ir.CompositeExtract(ir.UnpackUint2x32(mask), inst->Arg(1).U32()));
        }
    }
}

} // namespace Shader::Optimization
