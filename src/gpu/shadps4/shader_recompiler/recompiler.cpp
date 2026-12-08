// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>
#include "common/logging/classes.h"
#include "common/logging/log.h"
#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/frontend/control_flow_graph.h"
#include "shader_recompiler/frontend/decode.h"
#include "shader_recompiler/frontend/structured_control_flow.h"
#include "shader_recompiler/frontend/translate/translate.h"
#include "shader_recompiler/ir/passes/ir_passes.h"
#include "shader_recompiler/ir/post_order.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/recompiler.h"

namespace Shader {

// orbisport (debug): ORBIS_LOOP_GUARD=<hash>:<max> gives every loop of that shader (low 32 bits
// of its hash) an iteration counter and exits after <max> trips to help distinguish data-dependent
// loops from barrier/sync hangs. Disable shader caching (ORBIS_PIPELINE_CACHE=0, ORBIS_DISK_SHADERS=0)
// when testing shader recompiler changes.
// ORBIS_LOOP_GUARD=<hash>:<max>[:<mask>]: only the loops whose bit is set in the hex mask (loops
// numbered by their end, i.e. Repeat nodes in syntax order; default all).
static void LoopGuardPass(IR::Program& program) {
    struct Guard {
        u32 hash, max;
        u64 mask;
    };
    static const Guard guard = [] {
        const char* env = std::getenv("ORBIS_LOOP_GUARD");
        if (!env || !*env) return Guard{0, 0, 0};
        char* end = nullptr;
        const u32 hash = static_cast<u32>(std::strtoull(env, &end, 16));
        u32 max = 0;
        u64 mask = ~0ull;
        if (end && *end == ':') {
            max = static_cast<u32>(std::strtoull(end + 1, &end, 10));
            if (end && *end == ':') mask = std::strtoull(end + 1, nullptr, 16);
        }
        std::printf("GPU: loops (mask %llx) of shader %08x leave after %u trips (ORBIS_LOOP_GUARD, debug)\n",
                    static_cast<unsigned long long>(mask), hash, max);
        std::fflush(stdout);
        return Guard{hash, max, mask};
    }();
    if (!guard.max || static_cast<u32>(program.info.pgm_hash) != guard.hash) {
        return;
    }
    u32 loop_index = 0;
    using Type = IR::AbstractSyntaxNode::Type;
    std::vector<IR::AbstractSyntaxNode*> loops;
    u32 guarded = 0;
    for (IR::AbstractSyntaxNode& node : program.syntax_list) {
        if (node.type == Type::Loop) {
            loops.push_back(&node);
            continue;
        }
        if (node.type != Type::Repeat || loops.empty()) continue;
        IR::Block* const cont = loops.back()->data.loop.continue_block;
        loops.pop_back();
        if (loop_index >= 64 || !((guard.mask >> loop_index++) & 1)) continue;
        IR::Block* const header = node.data.repeat.loop_header;
        auto it = header->begin();
        while (it != header->end() && it->GetOpcode() == IR::Opcode::Phi) ++it;
        const auto phi_it = header->PrependNewInst(header->begin(), IR::Opcode::Phi, {},
                                                   static_cast<u32>(IR::Type::U32));
        IR::Inst* const counter = &*phi_it;
        IR::IREmitter hir{*header, it};
        const IR::U32 next = hir.IAdd(IR::U32{IR::Value{counter}}, hir.Imm32(1));
        for (IR::Block* pred : header->ImmPredecessors()) {
            counter->AddPhiOperand(pred, pred == cont ? IR::Value{next} : IR::Value{0u});
        }
        IR::IREmitter cir{*cont};
        node.data.repeat.cond = cir.ConditionRef(
            cir.LogicalAnd(node.data.repeat.cond, cir.ILessThan(next, cir.Imm32(guard.max), false)));
        ++guarded;
    }
    LOG_WARNING(Render_Recompiler, "orbisport: shader {:#x}: {} of {} loops guarded at {} trips",
                program.info.pgm_hash, guarded, loop_index, guard.max);
}

IR::BlockList GenerateBlocks(const IR::AbstractSyntaxList& syntax_list) {
    size_t num_syntax_blocks{};
    for (const auto& [_, type] : syntax_list) {
        if (type == IR::AbstractSyntaxNode::Type::Block) {
            ++num_syntax_blocks;
        }
    }
    IR::BlockList blocks{};
    blocks.reserve(num_syntax_blocks);
    for (const auto& [data, type] : syntax_list) {
        if (type == IR::AbstractSyntaxNode::Type::Block) {
            blocks.push_back(data.block);
        }
    }
    return blocks;
}

void EmitControlFlowGraph(IR::Program& program, Pools& pools, Gcn::CFG& cfg,
                          RuntimeInfo& runtime_info, const Profile& profile) {
    Gcn::Translator translator{program.info, runtime_info, profile};
    for (auto& block : cfg) {
        const u32 start = block.begin_index;
        const u32 size = block.end_index - start + 1;
        auto* ir_block = pools.block_pool.Create(pools.inst_pool);
        ir_block->cfg_block = &block;
        block.ir_block = ir_block;
        translator.Translate(ir_block, block.begin, block.cond,
                             std::span{program.ins_list}.subspan(start, size));
        program.blocks.push_back(ir_block);
    }
    translator.EmitPrologue(program.blocks.front());
    ASSERT_MSG(!program.info.translation_failed, "Shader translation has failed");
    for (auto& block : cfg) {
        auto* ir_block = block.ir_block;
        if (block.branch_true) {
            auto* true_block = block.branch_true->ir_block;
            ir_block->AddBranch(true_block);
        }
        if (block.branch_false) {
            auto* false_block = block.branch_false->ir_block;
            ir_block->AddBranch(false_block);
        }
    }
    program.post_order_blocks = Shader::IR::PostOrder(program.blocks.front());
}

IR::Program TranslateProgram(const std::span<const u32>& code, Pools& pools, Info& info,
                             RuntimeInfo& runtime_info, const Profile& profile) {
    if (code.empty()) {
        UNREACHABLE_MSG("TranslateProgram received an empty instruction stream");
    }

    // Ensure first instruction is expected.
    constexpr u32 token_mov_vcchi = 0xBEEB03FF;
    if (code[0] != token_mov_vcchi) {
        LOG_WARNING(Render_Recompiler, "First instruction is not s_mov_b32 vcc_hi, #imm");
    }

    Gcn::GcnCodeSlice slice(code.data(), code.data() + code.size());
    Gcn::GcnDecodeContext decoder;

    // Decode and save instructions
    IR::Program program{info};
    program.ins_list.reserve(code.size());
    while (!slice.atEnd()) {
        program.ins_list.emplace_back(decoder.decodeInstruction(slice));
    }

    // Clear any previous pooled data.
    pools.ReleaseContents();

    // Create control flow graph
    Common::ObjectPool<Gcn::Block> gcn_block_pool{64};
    Gcn::CFG cfg{gcn_block_pool, program.ins_list};
    EmitControlFlowGraph(program, pools, cfg, runtime_info, profile);

    // On NVIDIA GPUs HW interpolation of clip distance values seems broken, and we need to emulate
    // it with expensive discard in PS.
    Shader::InjectClipDistanceAttributes(program, runtime_info);

    // Run optimization passes on unstructured graph
    if (!profile.support_float64) {
        Shader::Optimization::LowerFp64ToFp32(program);
    }
    Shader::Optimization::SsaRewritePass(program);
    Shader::Optimization::ConstantPropagationPass(program.post_order_blocks);
    if (info.sw_stage == SwStage::TessellationControl) {
        Shader::Optimization::TessellationPreprocess(program, runtime_info);
        Shader::Optimization::HullShaderTransform(program, runtime_info);
    } else if (info.sw_stage == SwStage::TessellationEval) {
        Shader::Optimization::TessellationPreprocess(program, runtime_info);
        Shader::Optimization::DomainShaderTransform(program, runtime_info);
    }
    Shader::Optimization::RingAccessElimination(program, runtime_info);
    Shader::Optimization::ReadLaneEliminationPass(program);
    Shader::Optimization::UnrollDynamicVSharpStores(program);
    Shader::IR::DumpProgram(program, info, "pre-res-discover.");
    auto resources = Shader::Optimization::ResourceDiscoverPass(program, profile);
    Shader::Optimization::FlattenExtendedUserdataPass(program);
    Shader::IR::DumpProgram(program, info, "pre-res-patch.");
    Shader::Optimization::ResourcePatchingPass(program.info, resources, profile);
    Shader::Optimization::LowerBufferFormatToRaw(program);
    Shader::Optimization::SharedMemorySimplifyPass(program, profile);
    Shader::Optimization::SharedMemoryToStoragePass(program, runtime_info, profile);
    Shader::Optimization::LowerUserClipPlanes(program, runtime_info);
    Shader::Optimization::PhiSimplificationPass(program);
    Shader::Optimization::InverseBallotEliminationPass(program);
    Shader::Optimization::LowerHardwareIntrinsics(program);
    Shader::IR::DumpProgram(program, info, "pre-lower-phi.");

    // Prepare for structurization by clearing flow graph and lowering phis
    for (auto* ir_block : program.blocks) {
        ir_block->imm_predecessors.clear();
        ir_block->imm_successors.clear();
        ir_block->ssa_state.Reset();
    }
    Shader::Optimization::LowerPhisToRegsPass(program);

    // Structurize control flow graph and create program.
    program.syntax_list = Shader::Gcn::BuildASL(pools, cfg, info);
    program.blocks = GenerateBlocks(program.syntax_list);
    program.post_order_blocks = Shader::IR::PostOrder(program.syntax_list.front().data.block);

    // Run optimization passes on structured graph
    Shader::Optimization::SsaRepairPass(program);
    Shader::Optimization::SsaRewritePass(program);
    Shader::Optimization::SharedMemoryBarrierPass(program, runtime_info, profile);
    Shader::Optimization::DeadCodeEliminationPass(program);
    Shader::Optimization::LowerWave64BallotPass(program, runtime_info, profile);
    Shader::Optimization::ConstantPropagationPass(program.post_order_blocks);
    Shader::Optimization::DeadCodeEliminationPass(program);
    if (info.sw_stage == SwStage::Fragment && profile.needs_integer_interpolation_fix) {
        Shader::Optimization::InterpolatedIntegerPass(program);
    }
    LoopGuardPass(program);
    Shader::Optimization::CollectShaderInfoPass(program, profile);
    Shader::IR::DumpProgram(program, info);

    return program;
}

} // namespace Shader
