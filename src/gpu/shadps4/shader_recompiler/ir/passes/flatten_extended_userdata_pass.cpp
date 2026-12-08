// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <magic_enum/magic_enum.hpp>
#include <unordered_set>
#include <boost/container/flat_map.hpp>
#include <queue>
#include <xbyak/xbyak.h>
#include <xbyak/xbyak_util.h>
#include "common/arch.h"
#include "common/decoder.h"
#include "common/io_file.h"
#include "common/logging/log.h"
#include "common/path_util.h"
#include "common/signal_context.h"
#include "core/emulator_settings.h"
#include "core/signals.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/opcodes.h"
#include "shader_recompiler/ir/passes/srt.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/ir/reg.h"
#include "shader_recompiler/ir/srt_gvn_table.h"
#include "shader_recompiler/ir/value.h"

#ifdef ARCH_X86_64

using namespace Xbyak::util;

// 2026-11-16: 32 -> 256 MB. 32-element lane arrays emit a walker copy per element per sharp dword;
// GoT's cache warm-up of all material/terrain permutations overflowed 32 MB ("code is too big",
// run 034303). TODO: walk arrays with a loop instead of unrolled copies.
static Xbyak::CodeGenerator g_srt_codegen(256_MB);
static const u8* g_srt_codegen_start = nullptr;
// spartanport: the shader compiler and the background cache warm-up append walkers from different
// threads.
static std::mutex g_srt_codegen_mutex;

namespace Shader {

PFN_SrtWalker RegisterWalkerCode(const u8* ptr, size_t size) {
    std::scoped_lock lock{g_srt_codegen_mutex};
    const auto func_addr = (PFN_SrtWalker)g_srt_codegen.getCurr();
    g_srt_codegen.db(ptr, size);
    g_srt_codegen.ready();
    return func_addr;
}

} // namespace Shader

namespace {

static void DumpSrtProgram(const Shader::Info& info, const u8* code, size_t codesize) {
    using namespace Common::FS;

    const auto dump_dir = GetUserPath(PathType::ShaderDir) / "dumps";
    if (!std::filesystem::exists(dump_dir)) {
        std::filesystem::create_directories(dump_dir);
    }
    const auto filename = fmt::format("{}_{:#018x}.srtprogram.txt", info.hw_stage, info.pgm_hash);
    const auto file = IOFile{dump_dir / filename, FileAccessMode::Create, FileType::TextFile};

    u64 address = reinterpret_cast<u64>(code);
    u64 code_end = address + codesize;
    ZydisDecodedInstruction instruction;
    ZydisDecodedOperand operands[ZYDIS_MAX_OPERAND_COUNT];
    ZyanStatus status = ZYAN_STATUS_SUCCESS;
    while (address < code_end && ZYAN_SUCCESS(Common::Decoder::Instance()->decodeInstruction(
                                     instruction, operands, reinterpret_cast<void*>(address)))) {
        std::string s =
            Common::Decoder::Instance()->disassembleInst(instruction, operands, address);
        s += "\n";
        file.WriteString(s);
        address += instruction.length;
    }
}

extern "C" __thread sigjmp_buf* runtime_fault_recover;

static bool SrtWalkerSignalHandler(void* context, void* fault_address) {
    // If runtime_fault_recover is active, let it recover safely without mutating JIT code
    if (runtime_fault_recover != nullptr) {
        return false;
    }
    // Only handle if the fault address is within the SRT code range
    const u8* code_start = g_srt_codegen_start;
    const u8* code_end = code_start + g_srt_codegen.getSize();
    const void* code = Common::GetRip(context);
    if (code < code_start || code >= code_end) {
        return false; // Not in SRT code range
    }

    // Patch instruction to zero register
    ZydisDecodedInstruction instruction;
    ZydisDecodedOperand operands[ZYDIS_MAX_OPERAND_COUNT];
    ZyanStatus status = Common::Decoder::Instance()->decodeInstruction(instruction, operands,
                                                                       const_cast<void*>(code), 15);

    ASSERT(ZYAN_SUCCESS(status) && instruction.mnemonic == ZYDIS_MNEMONIC_MOV &&
           operands[0].type == ZYDIS_OPERAND_TYPE_REGISTER &&
           operands[1].type == ZYDIS_OPERAND_TYPE_MEMORY);

    size_t len = instruction.length;
    const size_t patch_size = 3;
    u8* code_patch = const_cast<u8*>(reinterpret_cast<const u8*>(code));

    // We can only encounter rdi or r10d as the first operand in a
    // fault memory access for SRT walker.
    switch (operands[0].reg.value) {
    case ZYDIS_REGISTER_RDI:
        // mov rdi, [rdi + (off_dw << 2)] -> xor rdi, rdi
        code_patch[0] = 0x48;
        code_patch[1] = 0x31;
        code_patch[2] = 0xFF;
        break;
    case ZYDIS_REGISTER_R10D:
        // mov r10d, [rdi + (off_dw << 2)] -> xor r10d, r10d
        code_patch[0] = 0x45;
        code_patch[1] = 0x31;
        code_patch[2] = 0xD2;
        break;
    default:
        UNREACHABLE_MSG("Unsupported register for SRT walker patch");
        return false;
    }

    // Fill nops
    memset(code_patch + patch_size, 0x90, len - patch_size);

    LOG_WARNING(Render_Recompiler, "Patched SRT walker at {}, fault address {}", code,
                fault_address);

    return true;
}

using namespace Shader;

struct PassInfo {
    struct PointerListCompare {
        bool operator()(const IR::Value& a, const IR::Value& b) const {
            // Keep order with the following criteria:
            // 1. If immediate, sort by immediate value
            // 2. If not immediate, sort by instruction order
            // 3. Immediates come first, then instructions
            if (a.IsImmediate() && b.IsImmediate()) {
                return a.U32() < b.U32();
            } else if (!a.IsImmediate() && !b.IsImmediate()) {
                auto a_inst = a.Inst();
                auto b_inst = b.Inst();
                auto a_block = a_inst->GetParent();
                auto b_block = b_inst->GetParent();
                if (a_block != b_block) {
                    return a_block < b_block; // Sort by block address
                }

                auto it = a_block->Instructions().iterator_to(*a_inst);
                auto end = a_block->Instructions().end();
                for (; it != end; ++it) {
                    if (&*it == b_inst) {
                        return true;
                    }
                }
                return false;
            } else {
                return a.IsImmediate(); // Immediates come first
            }
        }
    };

    // map offset to inst
    using PtrUserList =
        boost::container::flat_map<IR::Value, Shader::IR::Inst*, PointerListCompare>;

    Optimization::SrtGvnTable gvn_table;
    // keys are GetUserData, ReadConst or ReadConstBuffer instructions that are used as pointers
    std::unordered_map<IR::Inst*, PtrUserList> pointer_uses;
    // GetUserData instructions corresponding to sgpr_base of SRT roots
    boost::container::small_flat_map<IR::ScalarReg, IR::Inst*, 1> srt_roots;

    // pick a single inst for a given value number
    std::unordered_map<u32, IR::Inst*> vn_to_inst;

    // Bumped during codegen to assign offsets to readconsts
    u16 dst_off_dw;
    u64 pgm_hash{0};
    // orbisport (2026-11-15): SRT reads indexed by a loop counter. While emitting the walker for
    // one value of the counter, ComputeOffset substitutes it (see VisitPointer).
    const IR::Inst* subst_counter{};
    u32 subst_value{};
    bool direct_reads{};   // ReadConst leaves of offsets read from guest memory (array copies)
    Shader::Info* info{};

    PtrUserList* GetUsesAsPointer(IR::Inst* inst) {
        auto it = pointer_uses.find(inst);
        if (it != pointer_uses.end()) {
            return &it->second;
        }
        return nullptr;
    }

    // Return a single instruction that this instruction is identical to, according
    // to value number
    // The "original" is arbitrary. Here it's the first instruction found for a given value number
    IR::Inst* DeduplicateInstruction(IR::Inst* inst) {
        auto it = vn_to_inst.try_emplace(gvn_table.GetValueNumber(inst), inst);
        return it.first->second;
    }
};
} // namespace

extern "C" int runtime_memory_stale_reads_begin(void);
extern "C" void runtime_memory_stale_reads_end(int token);

namespace Shader::Optimization {

namespace {

static inline u16 GetFlatbufOffset(const IR::Inst* inst) {
    if (inst->GetOpcode() == IR::Opcode::ReadConstBuffer) {
        auto inst_info = inst->Flags<IR::BufferInstInfo>();
        return inst_info.flatbuf_off_dw;
    }
    if (inst->GetOpcode() == IR::Opcode::ReadConst) {
        return inst->Flags<u16>();
    }
    UNREACHABLE_MSG("Instruction not supported");
}

static inline void SetFlatbufOffset(IR::Inst* inst, u16 offset) {
    if (inst->GetOpcode() == IR::Opcode::ReadConstBuffer) {
        auto inst_info = inst->Flags<IR::BufferInstInfo>();
        inst_info.flatbuf_off_dw.Assign(offset);
        inst->SetFlags(inst_info);
        return;
    }
    if (inst->GetOpcode() == IR::Opcode::ReadConst) {
        inst->SetFlags(offset);
        return;
    }
    UNREACHABLE_MSG("Instruction not supported");
}

static bool ComputeOffset(Xbyak::CodeGenerator& c, Xbyak::Reg32 reg, PassInfo& pass_info,
                          const IR::Value& off_dw);

#define ABORT_ON_FAILURE(expr)                                                                     \
    if (!(expr)) {                                                                                 \
        return false;                                                                              \
    }

#define POP_ABORT_ON_FAILURE(expr)                                                                 \
    if (!(expr)) {                                                                                 \
        c.add(rsp, 8);                                                                             \
        return false;                                                                              \
    }

static bool EmitComputeOffsetIAdd32(Xbyak::CodeGenerator& c, Xbyak::Reg32 reg, PassInfo& pass_info,
                                    IR::Inst* inst) {
    ASSERT(!inst->AreAllArgsImmediates());
    if (inst->Arg(0).IsImmediate()) {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(1)));
        c.add(reg, inst->Arg(0).U32());
    } else if (inst->Arg(1).IsImmediate()) {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
        c.add(reg, inst->Arg(1).U32());
    } else {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
        c.push(reg.cvt64());
        POP_ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(1)));
        c.add(reg, dword[rsp]);
        c.add(rsp, 8);
    }
    return true;
}

static bool EmitComputeOffsetISub32(Xbyak::CodeGenerator& c, Xbyak::Reg32 reg, PassInfo& pass_info,
                                    IR::Inst* inst) {
    ASSERT(!inst->AreAllArgsImmediates());
    if (inst->Arg(0).IsImmediate()) {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(1)));
        c.neg(reg);
        c.add(reg, inst->Arg(0).U32());
    } else if (inst->Arg(1).IsImmediate()) {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
        c.sub(reg, inst->Arg(1).U32());
    } else {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
        c.push(reg.cvt64());
        POP_ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(1)));
        c.neg(reg);
        c.add(reg, dword[rsp]);
        c.add(rsp, 8);
    }
    return true;
}

static bool EmitComputeOffsetIMul32(Xbyak::CodeGenerator& c, Xbyak::Reg32 reg, PassInfo& pass_info,
                                    IR::Inst* inst) {
    ASSERT(!inst->AreAllArgsImmediates());
    if (inst->Arg(0).IsImmediate()) {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(1)));
        c.imul(reg, reg, inst->Arg(0).U32());
    } else if (inst->Arg(1).IsImmediate()) {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
        c.imul(reg, reg, inst->Arg(1).U32());
    } else {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
        c.push(reg.cvt64());
        POP_ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(1)));
        c.imul(reg, dword[rsp]);
        c.add(rsp, 8);
    }
    return true;
}

static bool EmitComputeOffsetShiftLeftLogical32(Xbyak::CodeGenerator& c, Xbyak::Reg32 reg,
                                                PassInfo& pass_info, IR::Inst* inst) {
    ASSERT(!inst->AreAllArgsImmediates());
    if (inst->Arg(0).IsImmediate()) {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(1)));
        c.shl(reg, inst->Arg(0).U32());
        c.mov(ecx, reg);
        c.mov(reg, inst->Arg(0).U32());
        c.shl(reg, cl);
    } else if (inst->Arg(1).IsImmediate()) {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
        c.shl(reg, inst->Arg(1).U32());
    } else {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(1)));
        c.push(reg.cvt64());
        POP_ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
        c.pop(rcx);
        c.shl(reg, cl);
    }
    return true;
}

static bool EmitComputeOffsetShiftRightLogical32(Xbyak::CodeGenerator& c, Xbyak::Reg32 reg,
                                                 PassInfo& pass_info, IR::Inst* inst) {
    ASSERT(!inst->AreAllArgsImmediates());
    if (inst->Arg(0).IsImmediate()) {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(1)));
        c.mov(ecx, reg);
        c.mov(reg, inst->Arg(0).U32());
        c.shr(reg, cl);
    } else if (inst->Arg(1).IsImmediate()) {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
        c.shr(reg, inst->Arg(1).U32());
    } else {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(1)));
        c.push(reg.cvt64());
        POP_ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
        c.pop(rcx);
        c.shr(reg, cl);
    }
    return true;
}

static bool EmitComputeOffsetBitwiseAnd32(Xbyak::CodeGenerator& c, Xbyak::Reg32 reg,
                                          PassInfo& pass_info, IR::Inst* inst) {
    ASSERT(!inst->AreAllArgsImmediates());
    if (inst->Arg(0).IsImmediate()) {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(1)));
        c.and_(reg, inst->Arg(0).U32());
    } else if (inst->Arg(1).IsImmediate()) {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
        c.and_(reg, inst->Arg(1).U32());
    } else {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
        c.push(reg.cvt64());
        POP_ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(1)));
        c.and_(reg, dword[rsp]);
        c.add(rsp, 8);
    }
    return true;
}

static bool EmitComputeOffsetBitwiseOr32(Xbyak::CodeGenerator& c, Xbyak::Reg32 reg,
                                         PassInfo& pass_info, IR::Inst* inst) {
    ASSERT(!inst->AreAllArgsImmediates());
    if (inst->Arg(0).IsImmediate()) {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(1)));
        c.or_(reg, inst->Arg(0).U32());
    } else if (inst->Arg(1).IsImmediate()) {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
        c.or_(reg, inst->Arg(1).U32());
    } else {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
        c.push(reg.cvt64());
        POP_ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(1)));
        c.or_(reg, dword[rsp]);
        c.add(rsp, 8);
    }
    return true;
}

static bool EmitComputeOffsetBitwiseXor32(Xbyak::CodeGenerator& c, Xbyak::Reg32 reg,
                                          PassInfo& pass_info, IR::Inst* inst) {
    ASSERT(!inst->AreAllArgsImmediates());
    if (inst->Arg(0).IsImmediate()) {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(1)));
        c.xor_(reg, inst->Arg(0).U32());
    } else if (inst->Arg(1).IsImmediate()) {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
        c.xor_(reg, inst->Arg(1).U32());
    } else {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
        c.push(reg.cvt64());
        POP_ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(1)));
        c.xor_(reg, dword[rsp]);
        c.add(rsp, 8);
    }
    return true;
}

static bool EmitComputeOffsetBitwiseNot32(Xbyak::CodeGenerator& c, Xbyak::Reg32 reg,
                                          PassInfo& pass_info, IR::Inst* inst) {
    ASSERT(!inst->AreAllArgsImmediates());
    ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
    c.not_(reg);
    return true;
}

static bool EmitComputeOffsetUMin32(Xbyak::CodeGenerator& c, Xbyak::Reg32 reg, PassInfo& pass_info,
                                    IR::Inst* inst) {
    ASSERT(!inst->AreAllArgsImmediates());
    if (inst->Arg(0).IsImmediate()) {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(1)));
        c.mov(ecx, inst->Arg(0).U32());
        c.cmp(reg, ecx);
        c.cmova(reg, ecx);
    } else if (inst->Arg(1).IsImmediate()) {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
        c.mov(ecx, inst->Arg(1).U32());
        c.cmp(reg, ecx);
        c.cmova(reg, ecx);
    } else {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
        c.push(reg.cvt64());
        POP_ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(1)));
        c.cmp(reg, dword[rsp]);
        c.cmova(reg, dword[rsp]);
        c.add(rsp, 8);
    }
    return true;
}

static bool EmitComputeOffsetUMax32(Xbyak::CodeGenerator& c, Xbyak::Reg32 reg, PassInfo& pass_info,
                                    IR::Inst* inst) {
    ASSERT(!inst->AreAllArgsImmediates());
    if (inst->Arg(0).IsImmediate()) {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(1)));
        c.mov(ecx, inst->Arg(0).U32());
        c.cmp(reg, ecx);
        c.cmovb(reg, ecx);
    } else if (inst->Arg(1).IsImmediate()) {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
        c.mov(ecx, inst->Arg(1).U32());
        c.cmp(reg, ecx);
        c.cmovb(reg, ecx);
    } else {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
        c.push(reg.cvt64());
        POP_ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(1)));
        c.cmp(reg, dword[rsp]);
        c.cmovb(reg, dword[rsp]);
        c.add(rsp, 8);
    }
    return true;
}

static bool EmitComputeOffsetBitFieldUExtract(Xbyak::CodeGenerator& c, Xbyak::Reg32 reg,
                                              PassInfo& pass_info, IR::Inst* inst) {
    // We asume that the count is always less than 32, Is this correct?
    ASSERT(!inst->AreAllArgsImmediates());
    if (inst->Arg(0).IsImmediate()) {
        c.mov(reg, inst->Arg(0).U32());
    } else {
        ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(0)));
    }
    bool in_stack = false;
    if (inst->Arg(1).IsImmediate()) {
        c.shr(reg, inst->Arg(1).U32());
    } else {
        c.push(reg.cvt64());
        in_stack = true;
        POP_ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(1)));
        c.mov(ecx, reg);
        c.shr(dword[rsp], cl);
    }
    if (inst->Arg(2).IsImmediate()) {
        if (in_stack) {
            c.pop(reg.cvt64());
        }
        c.and_(reg, (1U << inst->Arg(2).U32()) - 1);
    } else {
        if (!in_stack) {
            c.push(reg.cvt64());
        }
        POP_ABORT_ON_FAILURE(ComputeOffset(c, reg, pass_info, inst->Arg(2)));
        c.mov(ecx, reg);
        c.mov(edx, 1);
        c.shl(edx, cl);
        c.dec(edx);
        c.and_(dword[rsp], edx);
        c.pop(reg.cvt64());
    }
    return true;
}

static bool IsAllowedOffsetInstruction(const IR::Inst* inst) {
    switch (inst->GetOpcode()) {
    case IR::Opcode::GetUserData:
    case IR::Opcode::ReadConst:
    case IR::Opcode::ReadConstBuffer:
    case IR::Opcode::IAdd32:
    case IR::Opcode::ISub32:
    case IR::Opcode::IMul32:
    case IR::Opcode::ShiftLeftLogical32:
    case IR::Opcode::ShiftRightLogical32:
    case IR::Opcode::BitwiseAnd32:
    case IR::Opcode::BitwiseOr32:
    case IR::Opcode::BitwiseXor32:
    case IR::Opcode::BitwiseNot32:
    case IR::Opcode::UMin32:
    case IR::Opcode::UMax32:
    case IR::Opcode::BitFieldUExtract:
        return true;
    default:
        return false;
    }
}

static bool EmitDirectReadConst(Xbyak::CodeGenerator& c, const IR::Inst* inst, int depth);

static bool ComputeOffset(Xbyak::CodeGenerator& c, Xbyak::Reg32 reg, PassInfo& pass_info,
                          const IR::Value& off_dw) {
    ASSERT(reg != ecx && reg != edx);
    auto inst = off_dw.Inst();
    // orbisport: an array index (loop counter or WorkgroupId >> s), one walker copy per value.
    if (inst == pass_info.subst_counter) {
        c.mov(reg, pass_info.subst_value);
        return true;
    }
    switch (inst->GetOpcode()) {
    case IR::Opcode::GetUserData:
        c.mov(reg, ptr[rsi + (static_cast<u32>(inst->Arg(0).ScalarReg()) << 2)]);
        return true;
    case IR::Opcode::ReadConst:
    case IR::Opcode::ReadConstBuffer:
        // orbisport (2026-11-15): while emitting T# array copies, table values are read straight
        // from guest memory (not from what the walk copied so far, which depends on the visit
        // order): the array decision must be the same in every translation of a shader.
        if (pass_info.direct_reads && inst->GetOpcode() == IR::Opcode::ReadConst) {
            ABORT_ON_FAILURE(EmitDirectReadConst(c, inst, 0));
            if (reg != r10d) {
                c.mov(reg, r10d);
            }
            return true;
        }
        if (u16 offset = GetFlatbufOffset(pass_info.DeduplicateInstruction(inst)); offset != 0) {
            c.mov(reg, ptr[rsi + (offset << 2)]);
            return true;
        }
        return false;
    case IR::Opcode::IAdd32:
        ABORT_ON_FAILURE(EmitComputeOffsetIAdd32(c, reg, pass_info, inst));
        return true;
    case IR::Opcode::ISub32:
        ABORT_ON_FAILURE(EmitComputeOffsetISub32(c, reg, pass_info, inst));
        return true;
    case IR::Opcode::IMul32:
        ABORT_ON_FAILURE(EmitComputeOffsetIMul32(c, reg, pass_info, inst));
        return true;
    case IR::Opcode::ShiftLeftLogical32:
        ABORT_ON_FAILURE(EmitComputeOffsetShiftLeftLogical32(c, reg, pass_info, inst));
        return true;
    case IR::Opcode::ShiftRightLogical32:
        ABORT_ON_FAILURE(EmitComputeOffsetShiftRightLogical32(c, reg, pass_info, inst));
        return true;
    case IR::Opcode::BitwiseAnd32:
        ABORT_ON_FAILURE(EmitComputeOffsetBitwiseAnd32(c, reg, pass_info, inst));
        return true;
    case IR::Opcode::BitwiseOr32:
        ABORT_ON_FAILURE(EmitComputeOffsetBitwiseOr32(c, reg, pass_info, inst));
        return true;
    case IR::Opcode::BitwiseXor32:
        ABORT_ON_FAILURE(EmitComputeOffsetBitwiseXor32(c, reg, pass_info, inst));
        return true;
    case IR::Opcode::BitwiseNot32:
        ABORT_ON_FAILURE(EmitComputeOffsetBitwiseNot32(c, reg, pass_info, inst));
        return true;
    case IR::Opcode::UMin32:
        ABORT_ON_FAILURE(EmitComputeOffsetUMin32(c, reg, pass_info, inst));
        return true;
    case IR::Opcode::UMax32:
        ABORT_ON_FAILURE(EmitComputeOffsetUMax32(c, reg, pass_info, inst));
        return true;
    case IR::Opcode::BitFieldUExtract:
        ABORT_ON_FAILURE(EmitComputeOffsetBitFieldUExtract(c, reg, pass_info, inst));
        return true;
    default:
        LOG_ERROR(Render_Recompiler, "Unexpected instruction for offset computation, {}",
                  magic_enum::enum_name(inst->GetOpcode()));
        return false;
    }
}

static inline bool PushPtr(Xbyak::CodeGenerator& c, PassInfo& pass_info, const IR::Value& off_dw) {
    c.push(rdi);
    if (off_dw.IsImmediate()) {
        c.mov(rdi, ptr[rdi + (off_dw.U32() << 2)]);
    } else {
        ABORT_ON_FAILURE(ComputeOffset(c, r10d, pass_info, off_dw));
        c.shl(r10d, 2);
        c.mov(r10d, r10d);
        c.mov(rdi, ptr[rdi + r10]);
    }
    c.mov(r10, 0xFFFFFFFFFFFFULL);
    c.and_(rdi, r10);
    return true;
}

static inline void PopPtr(Xbyak::CodeGenerator& c) {
    c.pop(rdi);
}

static void LogSrtOffsetError(u64 pgm_hash) {
    static std::unordered_set<u64> reported_srt_offset_errors;
    static std::mutex reported_srt_mutex;
    std::scoped_lock lock{reported_srt_mutex};
    if (reported_srt_offset_errors.insert(pgm_hash).second) {
        LOG_ERROR(Render_Recompiler, "Failed to compute offset for SRT walker (shader {:016x})", pgm_hash);
    }
}

// orbisport (2026-11-15): SRT reads indexed by a loop counter, e.g. GoT's occlusion cull
// c7542465: `for (i = 0; i < table[66]; ++i) sample(T# at table[i * 8])`. The walker cannot read a
// GPU loop counter, so it copies the read for i = 0..N-1 into N consecutive flatbuf slots, and the
// image becomes an N-element array indexed by i (ResourcePatchingPass, SPIR-V OpAccessChain).
// N: ORBIS_SRT_ARRAY_MAX (default 8). Only for reads used solely to build image/sampler sharps.
static u32 SrtArrayMax() {
    static const u32 max = [] {
        const char* e = std::getenv("ORBIS_SRT_ARRAY_MAX");
        const u32 v = e && *e ? static_cast<u32>(std::strtoul(e, nullptr, 10)) : 8u;
        return std::clamp<u32>(v, 0u, 32u);
    }();
    return max;
}

// orbisport (2026-11-15): per-workgroup sharps. GoT's terrain generator cs c0cac3b6 takes its
// patch's T#/S# from a buffer of 376-byte patch records: buf[((WorkgroupId.x >> 4) * 376) / 4 + j].
// The walker cannot know the workgroup, so (like loop counters) it copies the read for index =
// 0..N-1; the image becomes an N-element array indexed by WorkgroupId >> s (uniform per workgroup).
// N: ORBIS_SRT_WG_ARRAY_MAX (default 16; 0 or 1 disables). Elements past the dispatch's last
// workgroup are bound null on the CPU (Rasterizer::BindTextures), so reads past the end of the
// game's table never bind garbage.
static u32 SrtWgArrayMax() {
    static const u32 max = [] {
        const char* e = std::getenv("ORBIS_SRT_WG_ARRAY_MAX");
        const u32 v = e && *e ? static_cast<u32>(std::strtoul(e, nullptr, 10)) : 16u;
        return std::clamp<u32>(v, 0u, 32u);
    }();
    return max;
}

// orbisport (2026-11-15): sharps read per material in a waterfall loop. GoT's grass PS 836253ca:
// `do { m = ReadLane(material, BallotFindLsb(active)); T# = table[(m * 236 + 80) / 4 + j]; ... }`.
// m is wave-uniform inside the loop, so the T# becomes an N-element array indexed by m (copies
// bounded by the table's V# size like per-workgroup reads; m >= N uses the last element).
// N: ORBIS_SRT_LANE_ARRAY_MAX (default 32; 0/1 disables).
static u32 SrtLaneArrayMax() {
    static const u32 max = [] {
        const char* e = std::getenv("ORBIS_SRT_LANE_ARRAY_MAX");
        const u32 v = e && *e ? static_cast<u32>(std::strtoul(e, nullptr, 10)) : 32u;
        return std::clamp<u32>(v, 0u, 32u);
    }();
    return max;
}

// orbisport (2026-11-16): also a wave reduction of lane reads, UMin/UMax(ReadLane, ReadLane): GoT's
// terrain PS 5116e459 picks its material layer as min(ReadLane(m, 31), ReadLane(m, 63)), which is
// wave-uniform like a single ReadLane ("two counters" before: 18 of 52 terrain T#s bound null).
static bool IsLaneIndex(const IR::Inst* inst) {
    if (!inst) {
        return false;
    }
    const auto op = inst->GetOpcode();
    if (op == IR::Opcode::ReadLane || op == IR::Opcode::ReadFirstLane) {
        return true;
    }
    if (op == IR::Opcode::UMin32 || op == IR::Opcode::UMax32) {
        const IR::Inst* a = inst->Arg(0).TryInst();
        const IR::Inst* b = inst->Arg(1).TryInst();
        return a && b && IsLaneIndex(a) && IsLaneIndex(b);
    }
    return false;
}

// WorkgroupId[c] or WorkgroupId[c] >> imm: an index the walker substitutes (shift / component out).
static bool IsWorkgroupIndex(const IR::Inst* inst, u8* shift = nullptr, u8* comp = nullptr) {
    u32 s = 0;
    const IR::Inst* attr = inst;
    if (inst->GetOpcode() == IR::Opcode::ShiftRightLogical32) {
        if (inst->Arg(0).IsImmediate() || !inst->Arg(1).IsImmediate() || inst->Arg(1).U32() >= 32) {
            return false;
        }
        s = inst->Arg(1).U32();
        attr = inst->Arg(0).Inst();
    }
    if (attr->GetOpcode() != IR::Opcode::GetAttributeU32 ||
        attr->Arg(0).Attribute() != IR::Attribute::WorkgroupId || !attr->Arg(1).IsImmediate() ||
        attr->Arg(1).U32() > 2) {
        return false;
    }
    if (shift) {
        *shift = static_cast<u8>(s);
    }
    if (comp) {
        *comp = static_cast<u8>(attr->Arg(1).U32());
    }
    return true;
}

// A Phi of the form [#0, (this + 1)]: a counter from 0 by 1.
static bool IsLoopCounter(const IR::Inst* phi) {
    if (phi->GetOpcode() != IR::Opcode::Phi || phi->NumArgs() != 2) {
        return false;
    }
    bool init = false, step = false;
    for (size_t i = 0; i < 2; ++i) {
        const IR::Value arg = phi->Arg(i);
        if (arg.IsImmediate()) {
            init |= arg.U32() == 0;
            continue;
        }
        const IR::Inst* add = arg.Inst();
        if (add->GetOpcode() != IR::Opcode::IAdd32) {
            return false;
        }
        for (size_t a = 0; a < 2; ++a) {
            const IR::Value self = add->Arg(a), one = add->Arg(1 - a);
            if (!self.IsImmediate() && self.Inst() == phi && one.IsImmediate() &&
                one.U32() == 1) {
                step = true;
            }
        }
    }
    return init && step;
}

// The single loop counter an offset expression depends on (other leaves: immediates and values
// the walker can read), or nullptr.
static const IR::Inst* FindLoopCounter(const IR::Value& value, u32 depth = 0) {
    if (value.IsImmediate() || depth > 16) {
        return nullptr;
    }
    const IR::Inst* inst = value.Inst();
    if (inst->GetOpcode() == IR::Opcode::Phi) {
        return IsLoopCounter(inst) ? inst : nullptr;
    }
    if (IsWorkgroupIndex(inst) || IsLaneIndex(inst)) {
        return inst;
    }
    if (inst->GetOpcode() == IR::Opcode::GetUserData || inst->GetOpcode() == IR::Opcode::ReadConst ||
        inst->GetOpcode() == IR::Opcode::ReadConstBuffer || !IsAllowedOffsetInstruction(inst)) {
        return nullptr;
    }
    const IR::Inst* found = nullptr;
    for (size_t i = 0; i < inst->NumArgs(); ++i) {
        const IR::Value arg = inst->Arg(i);
        if (arg.IsImmediate()) {
            continue;
        }
        const IR::Inst* sub = arg.Inst();
        const IR::Inst* counter = nullptr;
        if (IsWorkgroupIndex(sub) || IsLaneIndex(sub)) {
            counter = sub;
        } else if (sub->GetOpcode() == IR::Opcode::Phi) {
            if (!IsLoopCounter(sub)) {
                return nullptr;
            }
            counter = sub;
        } else {
            counter = FindLoopCounter(arg, depth + 1);
        }
        if (counter) {
            if (found && found != counter) {
                return nullptr;   // two counters
            }
            found = counter;
        }
    }
    return found;
}

static bool IsImageOpcode(IR::Opcode opcode) {
    return std::string_view(magic_enum::enum_name(opcode)).starts_with("Image");
}

// Register-tracking stores the translator leaves behind (SetScalarRegister SGPR4, %read): not a
// use by the shader's own arithmetic (GoT c7542465 keeps one per T# dword).
static bool IsRegisterTrackingStore(IR::Opcode opcode) {
    return opcode == IR::Opcode::SetScalarRegister || opcode == IR::Opcode::SetVectorRegister;
}

// Every use builds an image / sampler sharp: a composite consumed by image instructions (directly
// or through ImageHandle). Such reads never reach the shader's own arithmetic, so binding only
// element 0's dwords for them in the flatbuf is harmless.
static bool IsSharpOnlyUse(const IR::Inst* read) {
    if (!read->HasUses()) {
        return false;
    }
    for (const auto& use : read->Uses()) {
        const IR::Inst* user = use.user;
        if (IsImageOpcode(user->GetOpcode()) || IsRegisterTrackingStore(user->GetOpcode())) {
            continue;
        }
        const auto op = user->GetOpcode();
        if (op != IR::Opcode::CompositeConstructU32x2 && op != IR::Opcode::CompositeConstructU32x3 &&
            op != IR::Opcode::CompositeConstructU32x4) {
            return false;
        }
        for (const auto& use2 : user->Uses()) {
            if (!IsImageOpcode(use2.user->GetOpcode()) &&
                !IsRegisterTrackingStore(use2.user->GetOpcode())) {
                return false;
            }
        }
    }
    return true;
}

// orbisport (2026-11-15): loads into r10d the dword a ReadConst reads, straight from guest memory:
// immediates, user data (flatbuf head) and ReadConst(pair(lo, hi), immediate offset) chains of up
// to 4 levels. Independent of what the walker has copied so far. Clobbers only r10 (r11 and the
// stack are saved / restored).
static bool EmitDirectReadConst(Xbyak::CodeGenerator& c, const IR::Inst* inst, int depth) {
    if (depth > 4) {
        return false;
    }
    switch (inst->GetOpcode()) {
    case IR::Opcode::GetUserData:
        c.mov(r10d, dword[rsi + (static_cast<u32>(inst->Arg(0).ScalarReg()) << 2)]);
        return true;
    case IR::Opcode::ReadConst: {
        const IR::Value base = inst->Arg(0);
        const IR::Value off = inst->Arg(1);
        const IR::Inst* pair = base.IsImmediate() ? nullptr : base.Inst();
        if (!off.IsImmediate() || !pair ||
            pair->GetOpcode() != IR::Opcode::CompositeConstructU32x2) {
            return false;
        }
        const auto load = [&](const IR::Value& v) {
            if (v.IsImmediate()) {
                c.mov(r10d, v.U32());
                return true;
            }
            return EmitDirectReadConst(c, v.Inst(), depth + 1);
        };
        // pointer = lo | (hi << 32), masked to 48 bits, kept on the stack while hi loads
        if (!load(pair->Arg(0))) {
            return false;
        }
        c.mov(r10d, r10d);
        c.push(r10);
        if (!load(pair->Arg(1))) {
            c.add(rsp, 8);
            return false;
        }
        c.shl(r10, 32);
        c.or_(qword[rsp], r10);
        c.push(r11);
        c.mov(r11, qword[rsp + 8]);
        c.mov(r10, 0xFFFFFFFFFFFFULL);
        c.and_(r11, r10);
        c.mov(r10d, dword[r11 + (off.U32() << 2)]);
        c.pop(r11);
        c.add(rsp, 8);
        return true;
    }
    default:
        return false;
    }
}

static void VisitPointer(const IR::Value& off_dw, IR::Inst* subtree, PassInfo& pass_info,
                         Xbyak::CodeGenerator& c) {
    if (subtree->GetOpcode() == IR::Opcode::ReadConst && subtree->Flags<u16>() == 0 ||
        subtree->GetOpcode() == IR::Opcode::ReadConstBuffer &&
            subtree->Flags<IR::BufferInstInfo>().flatbuf_off_dw == 0) {
        return;
    }

    if (!PushPtr(c, pass_info, off_dw)) {
        LogSrtOffsetError(pass_info.pgm_hash);
        return;
    }
    PassInfo::PtrUserList* use_list = pass_info.GetUsesAsPointer(subtree);
    ASSERT(use_list);

    // First copy all the src data from this tree level
    // That way, all data that was contiguous in the guest SRT is also contiguous in the
    // flattened buffer.
    // TODO src and dst are contiguous. Optimize with wider loads/stores
    // TODO if this subtree is dynamically indexed, don't compact it (keep it sparse)
    for (auto [src_off_dw, use] : *use_list) {
        // orbisport: a loop-counter-indexed sharp read -> N copies (see SrtArrayMax).
        if (!src_off_dw.IsImmediate() && !pass_info.GetUsesAsPointer(use) && IsSharpOnlyUse(use)) {
            const IR::Inst* counter = FindLoopCounter(src_off_dw);
            u8 wg_shift = 0xFF, wg_comp = 0;
            const bool by_lane = counter && IsLaneIndex(counter);
            const bool by_wg = counter && IsWorkgroupIndex(counter, &wg_shift, &wg_comp);
            if (by_lane) {
                wg_shift = 0xFE;   // marks a lane (waterfall) index: no dispatch-size bound
            }
            // Both index kinds are unbounded by the shader itself: copies need the V# size bound.
            const bool by_workgroup = by_wg || by_lane;
            const u32 count = by_lane ? SrtLaneArrayMax() : by_wg ? SrtWgArrayMax() : SrtArrayMax();
            // A per-workgroup read from a buffer: copies past the game's table may land in
            // GPU-written memory, and a fault there inside the walker deadlocks the GPU thread
            // (run 125224). Each copy is bounded by the V#'s size (num_records * max(stride, 1));
            // out of range -> 0 (a null sharp). Without a readable V# size, no array.
            IR::Value vsharp_dw1, vsharp_dw2;
            bool bounded = false;
            if (by_workgroup && use->GetOpcode() == IR::Opcode::ReadConstBuffer) {
                if (const IR::Inst* handle = use->Arg(0).TryInst(); handle && handle->NumArgs() >= 3) {
                    vsharp_dw1 = handle->Arg(1);
                    vsharp_dw2 = handle->Arg(2);
                    bounded = true;
                }
            }
            if (counter && count > 1 && (!by_workgroup || bounded)) {
                const u16 base = pass_info.dst_off_dw;
                bool ok = true;
                // Loads a V# dword into r10d (an immediate, or what the walker already copied).
                const auto load_dword = [&](const IR::Value& v) {
                    if (v.IsImmediate()) {
                        c.mov(r10d, v.U32());
                        return true;
                    }
                    // orbisport (2026-11-15): always straight from guest memory, never from what
                    // the walker copied so far: that depends on the walk order (a map keyed by
                    // instruction addresses), so the array decision differed between translations
                    // of one shader. Translations replace the program's shared Info, and a pipeline
                    // built from another translation was bound with the wrong layout (GoT's terrain
                    // VS left unbound -> NaN positions, runs 140249 / 143737). Follows
                    // ReadConst(pointer pair, immediate) chains back to user data; anything else
                    // means no array, every time.
                    return EmitDirectReadConst(c, v.Inst(), 0);
                };
                pass_info.subst_counter = counter;
                pass_info.direct_reads = true;
                for (u32 k = 0; k < count && ok; ++k) {
                    pass_info.subst_value = k;
                    if (!bounded) {
                        ok = ComputeOffset(c, r10d, pass_info, src_off_dw);
                        if (ok) {
                            c.shl(r10d, 2);
                            c.mov(r10d, r10d);
                            c.mov(r10d, dword[rdi + r10]);
                            c.mov(ptr[rsi + ((base + k) << 2)], r10d);
                        }
                        continue;
                    }
                    // [rsp] = buffer size in bytes
                    ok = load_dword(vsharp_dw2);   // num_records
                    if (!ok) {
                        break;
                    }
                    c.mov(r10d, r10d);
                    c.push(r10);
                    ok = load_dword(vsharp_dw1);   // stride in bits 16..29
                    if (!ok) {
                        c.add(rsp, 8);
                        break;
                    }
                    Xbyak::Label stride_ok, out_of_range, store;
                    c.shr(r10d, 16);
                    c.and_(r10d, 0x3fff);
                    c.test(r10d, r10d);
                    c.jnz(stride_ok);
                    c.mov(r10d, 1);
                    c.L(stride_ok);
                    c.imul(r10, qword[rsp]);
                    c.mov(qword[rsp], r10);
                    ok = ComputeOffset(c, r10d, pass_info, src_off_dw);
                    if (!ok) {
                        c.add(rsp, 8);
                        break;
                    }
                    c.shl(r10d, 2);
                    c.mov(r10d, r10d);
                    c.add(r10, 4);
                    c.cmp(r10, qword[rsp]);
                    c.ja(out_of_range);
                    c.sub(r10, 4);
                    c.mov(r10d, dword[rdi + r10]);
                    c.jmp(store);
                    c.L(out_of_range);
                    c.xor_(r10d, r10d);
                    c.L(store);
                    c.add(rsp, 8);
                    c.mov(ptr[rsi + ((base + k) << 2)], r10d);
                }
                pass_info.subst_counter = nullptr;
                pass_info.direct_reads = false;
                if (ok) {
                    SetFlatbufOffset(use, base);
                    pass_info.dst_off_dw = static_cast<u16>(base + count);
                    if (pass_info.info) {
                        static std::mutex log_mutex;
                        static std::unordered_set<u64> logged;   // one line per (shader, kind)
                        std::scoped_lock lock{log_mutex};
                        const u64 kind = by_lane ? 0x4c414e45ull : by_wg ? 0x5767ull : 0;
                        if (logged.insert(pass_info.pgm_hash ^ kind).second) {
                            if (by_lane) {
                                std::printf("SRT array: shader %016llx reads sharps per material "
                                            "(ReadLane index, waterfall loop): %u copies per read "
                                            "(ORBIS_SRT_LANE_ARRAY_MAX)\n",
                                            static_cast<unsigned long long>(pass_info.pgm_hash),
                                            count);
                            } else if (by_wg) {
                                std::printf("SRT array: shader %016llx reads sharps per workgroup "
                                            "(WorkgroupId[%u] >> %u): %u copies per read "
                                            "(ORBIS_SRT_WG_ARRAY_MAX)\n",
                                            static_cast<unsigned long long>(pass_info.pgm_hash),
                                            wg_comp, wg_shift, count);
                            } else {
                                std::printf("SRT array: shader %016llx reads sharps in a loop: %u "
                                            "copies per read (ORBIS_SRT_ARRAY_MAX)\n",
                                            static_cast<unsigned long long>(pass_info.pgm_hash),
                                            count);
                            }
                            std::fflush(stdout);
                        }
                        pass_info.info->srt_array_reads[use] = {counter, static_cast<u8>(count),
                                                                wg_shift, wg_comp};
                    }
                    continue;
                }
            }
        }
        if (src_off_dw.IsImmediate()) {
            c.mov(r10d, ptr[rdi + (src_off_dw.U32() << 2)]);
        } else {
            if (!ComputeOffset(c, r10d, pass_info, src_off_dw)) {
                LogSrtOffsetError(pass_info.pgm_hash);
                continue;
            }
            c.shl(r10d, 2);
            c.mov(r10d, r10d);
            c.mov(r10d, dword[rdi + r10]);
        }
        c.mov(ptr[rsi + (pass_info.dst_off_dw << 2)], r10d);

        SetFlatbufOffset(use, pass_info.dst_off_dw);
        pass_info.dst_off_dw++;
    }

    // Then visit any children used as pointers
    for (const auto [src_off_dw, use] : *use_list) {
        if (pass_info.GetUsesAsPointer(use)) {
            VisitPointer(src_off_dw, use, pass_info, c);
        }
    }

    PopPtr(c);
}

// orbisport (2026-11-16): r10d = the dword a ReadConstBuffer(V#, offset) reads, straight from guest
// memory: the V#'s dwords through EmitDirectReadConst (ReadConst chains to user data), the offset
// through ComputeOffset (pass_info.subst_counter substituted), bounded by the V#'s size
// (num_records * max(stride, 1)); out of range or a null base -> 0. Clobbers r10 and r11.
static bool EmitDirectBufferRead(Xbyak::CodeGenerator& c, PassInfo& pass_info, const IR::Inst* read) {
    if (read->GetOpcode() != IR::Opcode::ReadConstBuffer) {
        return false;
    }
    const IR::Inst* handle = read->Arg(0).TryInst();
    if (!handle || handle->NumArgs() < 3) {
        return false;
    }
    const auto load = [&](const IR::Value& v) {
        if (v.IsImmediate()) {
            c.mov(r10d, v.U32());
            return true;
        }
        return EmitDirectReadConst(c, v.Inst(), 0);
    };
    // [rsp+0] byte offset, [rsp+8] size in bytes, [rsp+16] base address
    if (read->Arg(1).IsImmediate()) {
        c.mov(r10d, read->Arg(1).U32());
    } else if (!ComputeOffset(c, r10d, pass_info, read->Arg(1))) {
        return false;
    }
    c.mov(r10d, r10d);
    c.shl(r10, 2);
    c.push(r10);
    if (!load(handle->Arg(2))) {   // num_records
        c.add(rsp, 8);
        return false;
    }
    c.mov(r10d, r10d);
    c.push(r10);
    if (!load(handle->Arg(1))) {   // dw1: base hi (bits 0-15), stride (16-29)
        c.add(rsp, 16);
        return false;
    }
    c.mov(r11d, r10d);
    c.shr(r11d, 16);
    c.and_(r11d, 0x3fff);
    Xbyak::Label stride_ok, out, done;
    c.test(r11d, r11d);
    c.jnz(stride_ok);
    c.mov(r11d, 1);
    c.L(stride_ok);
    c.imul(r11, qword[rsp]);
    c.mov(qword[rsp], r11);              // size in bytes
    c.and_(r10d, 0xffff);
    c.shl(r10, 32);
    c.push(r10);                         // base hi << 32
    if (!load(handle->Arg(0))) {         // dw0: base lo
        c.add(rsp, 24);
        return false;
    }
    c.mov(r10d, r10d);
    c.or_(r10, qword[rsp]);
    c.mov(qword[rsp], r10);              // [rsp] base, [rsp+8] size, [rsp+16] offset
    c.mov(r11, qword[rsp + 16]);
    c.add(r11, 4);
    c.cmp(r11, qword[rsp + 8]);
    c.ja(out);
    c.test(r10, r10);
    c.jz(out);
    c.mov(r11, qword[rsp + 16]);
    c.mov(r10d, dword[r10 + r11]);
    c.jmp(done);
    c.L(out);
    c.xor_(r10d, r10d);
    c.L(done);
    c.add(rsp, 24);
    return true;
}

// orbisport (2026-11-16): sharps behind a pointer that is itself read from a buffer at a
// lane-dependent offset (GoT's foliage culler cs 5065ed7b: per foliage type,
// T# = *(typeTable[type * 504] pointer + 195 dwords), S# + 199; type = ReadLane waterfall). Such
// pointers are not part of the SRT tree, so the sharps stayed dynamic and the image was bound null
// (sampled 0: every item culled, every card draw 0 instances). Per pointer: SrtLaneArrayMax()
// copies of each sharp dword (pointer lo/hi via EmitDirectBufferRead with the counter substituted;
// a null pointer -> 0), recorded in srt_array_reads like the other lane arrays.
static void EmitBufferPointerLaneArrays(PassInfo& pass_info, Xbyak::CodeGenerator& c) {
    const u32 count = SrtLaneArrayMax();
    if (count <= 1 || !pass_info.info) {
        return;
    }
    u32 arrays = 0;
    for (auto& [pointer, uses] : pass_info.pointer_uses) {
        if (pointer->GetOpcode() != IR::Opcode::ReadConstBuffer || GetFlatbufOffset(pointer) != 0 ||
            pointer->Arg(1).IsImmediate()) {
            continue;
        }
        const IR::Inst* counter = FindLoopCounter(pointer->Arg(1));
        if (!counter || !IsLaneIndex(counter)) {
            continue;
        }
        for (auto [off_dw, use] : uses) {
            if (!off_dw.IsImmediate() || GetFlatbufOffset(use) != 0 || !IsSharpOnlyUse(use)) {
                continue;
            }
            const IR::Inst* pair = use->Arg(0).TryInst();
            if (!pair || pair->GetOpcode() != IR::Opcode::CompositeConstructU32x2) {
                continue;
            }
            const IR::Inst* lo_read = pair->Arg(0).TryInst();
            const IR::Inst* hi_read = pair->Arg(1).TryInst();
            if (!lo_read || !hi_read) {
                continue;
            }
            const u16 base = pass_info.dst_off_dw;
            pass_info.subst_counter = counter;
            pass_info.direct_reads = true;
            bool ok = true;
            for (u32 k = 0; k < count && ok; ++k) {
                pass_info.subst_value = k;
                Xbyak::Label null_ptr, store;
                ok = EmitDirectBufferRead(c, pass_info, hi_read);
                if (!ok) {
                    break;
                }
                c.and_(r10d, 0xffff);
                c.shl(r10, 32);
                c.push(r10);
                ok = EmitDirectBufferRead(c, pass_info, lo_read);
                if (!ok) {
                    c.add(rsp, 8);
                    break;
                }
                c.mov(r10d, r10d);
                c.or_(r10, qword[rsp]);
                c.add(rsp, 8);
                c.test(r10, r10);
                c.jz(null_ptr);
                c.mov(r10d, dword[r10 + (off_dw.U32() << 2)]);
                c.jmp(store);
                c.L(null_ptr);
                c.xor_(r10d, r10d);
                c.L(store);
                c.mov(ptr[rsi + ((base + k) << 2)], r10d);
            }
            pass_info.subst_counter = nullptr;
            pass_info.direct_reads = false;
            if (!ok) {
                continue;   // partial code only wrote slots past dst_off_dw: harmless, not used
            }
            SetFlatbufOffset(use, base);
            pass_info.dst_off_dw = static_cast<u16>(base + count);
            pass_info.info->srt_array_reads[use] = {counter, static_cast<u8>(count), 0xFE, 0};
            ++arrays;
        }
    }
    if (arrays) {
        std::printf("SRT array: shader %016llx: %u sharp dword(s) behind a per-lane buffer pointer, "
                    "%u copies each\n",
                    static_cast<unsigned long long>(pass_info.pgm_hash), arrays, count);
        std::fflush(stdout);
    }
}

static void GenerateSrtProgram(Info& info, PassInfo& pass_info) {
    pass_info.pgm_hash = info.pgm_hash;
    pass_info.info = &info;
    Xbyak::CodeGenerator& c = g_srt_codegen;

    if (pass_info.srt_roots.empty()) {
        return;
    }
    std::scoped_lock lock{g_srt_codegen_mutex};

    // Register the signal handler for SRT walker, if not already registered
    if (g_srt_codegen_start == nullptr) {
        g_srt_codegen_start = c.getCurr();
        auto* signals = Core::Signals::Instance();
        // Call after the memory invalidation handler
        constexpr u32 priority = 1;
        signals->RegisterAccessViolationHandler(SrtWalkerSignalHandler, priority);
    }

    info.srt_info.walker_func = c.getCurr<PFN_SrtWalker>();
    pass_info.dst_off_dw = NUM_USER_DATA_REGS;
    ASSERT(pass_info.dst_off_dw == info.srt_info.flattened_bufsize_dw);

    for (const auto& [sgpr_base, root] : pass_info.srt_roots) {
        VisitPointer(IR::Value(static_cast<u32>(sgpr_base)), root, pass_info, c);
    }
    // OFF by default since 2026-11-16 evening: entries past the valid foliage types picked up
    // garbage descriptors in gameplay ("ComponentSwizzle: Unreachable" on entering gameplay), and
    // it did not bring the plume cards back. ORBIS_SRT_BUFFER_POINTER_ARRAYS=1 turns it on.
    static const bool buffer_pointer_arrays = [] {
        const char* e = std::getenv("ORBIS_SRT_BUFFER_POINTER_ARRAYS");
        return e && e[0] == '1';
    }();
    if (buffer_pointer_arrays) {
        EmitBufferPointerLaneArrays(pass_info, c);
    }

    c.ret();
    c.ready();

    info.srt_info.walker_func_size =
        c.getCurr() - reinterpret_cast<const u8*>(info.srt_info.walker_func);

    if (EmulatorSettings.IsDumpShaders()) {
        DumpSrtProgram(info, reinterpret_cast<const u8*>(info.srt_info.walker_func),
                       info.srt_info.walker_func_size);
    }

    info.srt_info.flattened_bufsize_dw = pass_info.dst_off_dw;
}

static bool IsReadConstSource(const IR::Value base) {
    auto* inst = base.TryInst();
    if (!inst) {
        return false;
    }
    return inst->GetOpcode() == IR::Opcode::GetUserData ||
           inst->GetOpcode() == IR::Opcode::ReadConst ||
           inst->GetOpcode() == IR::Opcode::ReadConstBuffer;
}

void SimplifyReadConstAddressAdd(IR::Inst& inst) {
    // This handles the following pattern by combining the addition with the offset
    // s_add_u32    s12, s2, <offset>
    // s_addc_u32   s13, s3, 0
    // s_load_dword s16, s[12:13], 0x0

    if (inst.GetOpcode() != IR::Opcode::ReadConst) {
        return;
    }
    IR::Inst* addr = inst.Arg(0).TryInst();
    if (!addr || addr->NumArgs() < 2) {
        return; // orbisport (from ravencaio): a 64-bit computed address (MUBUF ADDR64 loads)
    }
    IR::Inst* hi = addr->Arg(1).TryInst();
    IR::Inst* lo = addr->Arg(0).TryInst();
    if (!hi || !lo) {
        return;
    }

    if (lo->GetOpcode() != IR::Opcode::IAdd32 || hi->GetOpcode() != IR::Opcode::IAdd32) {
        return;
    }

    IR::Value add_offset;
    IR::Value base;
    if (base = lo->Arg(0); IsReadConstSource(base)) {
        add_offset = lo->Arg(1);
    } else if (base = lo->Arg(1); IsReadConstSource(base)) {
        add_offset = lo->Arg(0);
    } else {
        return;
    }

    IR::Inst* sel = hi->Arg(1).TryInst();
    if (!sel || sel->GetOpcode() != IR::Opcode::SelectU32) {
        return;
    }

    IR::Value sel_true = sel->Arg(1);
    IR::Value sel_false = sel->Arg(2);
    if (!sel_true.IsImmediate() || !sel_false.IsImmediate() || sel_true.U32() != 1 ||
        sel_false.U32() != 0) {
        return;
    }

    addr->SetArg(0, base);
    addr->SetArg(1, hi->Arg(0));
    for (auto [user, operand] : addr->Uses()) {
        ASSERT(user->GetOpcode() == IR::Opcode::ReadConst && operand == 0);
        IR::IREmitter ir{*user->GetParent(), IR::Block::InstructionList::s_iterator_to(*user)};
        IR::U32 offset = IR::U32{user->Arg(1)};
        IR::U32 dw_add_offset =
            add_offset.IsImmediate()
                ? ir.Imm32(add_offset.U32() >> 2u)
                : IR::U32{ir.ShiftRightLogical(IR::U32{add_offset}, ir.Imm32(2u))};
        if (offset.IsImmediate() && dw_add_offset.IsImmediate()) {
            user->SetArg(1, ir.Imm32(offset.U32() + dw_add_offset.U32()));
        } else {
            user->SetArg(1, ir.IAdd(offset, dw_add_offset));
        }
    }
}

} // Anonymous namespace

void FlattenExtendedUserdataPass(IR::Program& program) {
    auto& post_order = program.post_order_blocks;
    PassInfo pass_info;

    // traverse at end and assign offsets to duplicate readconsts, using
    // vn_to_inst as the source
    boost::container::small_vector<IR::Inst*, 32> all_readconsts, visited;
    std::queue<IR::Inst*> queue;

    for (auto it = post_order.rbegin(); it != post_order.rend(); it++) {
        IR::Block* block{*it};
        for (IR::Inst& inst : *block) {
            if (inst.GetOpcode() != IR::Opcode::ReadConst &&
                inst.GetOpcode() != IR::Opcode::ReadConstBuffer) {
                continue;
            }

            if (inst.GetOpcode() == IR::Opcode::ReadConstBuffer) {
                // Only flatten ReadConstBuffer if it was marked as a sharp source in the
                // resource discovery pass
                auto inst_info = inst.Flags<IR::BufferInstInfo>();
                if (!inst_info.sharp_source) {
                    continue;
                }
            }

            SimplifyReadConstAddressAdd(inst);

            all_readconsts.push_back(&inst);

            auto offset = inst.Arg(1);
            if (offset.IsImmediate()) {
                continue;
            }

            queue.push(offset.Inst());
            while (!queue.empty()) {
                IR::Inst* inst{queue.front()};
                queue.pop();

                if (inst->GetOpcode() == IR::Opcode::ReadConstBuffer) {
                    auto buffer_inst_info = inst->Flags<IR::BufferInstInfo>();
                    if (!buffer_inst_info.sharp_source.Value()) {
                        all_readconsts.push_back(inst);
                        auto offset = inst->Arg(1);
                        if (!offset.IsImmediate()) {
                            auto arg_inst = offset.Inst();
                            if (std::ranges::find(visited, arg_inst) == visited.end()) {
                                visited.push_back(arg_inst);
                                queue.push(arg_inst);
                            }
                        }
                    }
                    continue;
                }
                if (inst->GetOpcode() == IR::Opcode::GetUserData ||
                    inst->GetOpcode() == IR::Opcode::ReadConst ||
                    !IsAllowedOffsetInstruction(inst)) {
                    continue;
                }
                for (size_t arg = inst->NumArgs(); arg--;) {
                    const IR::Value arg_value = inst->Arg(arg);
                    if (arg_value.IsImmediate()) {
                        continue;
                    }
                    IR::Inst* arg_inst = arg_value.Inst();
                    if (std::ranges::find(visited, arg_inst) == visited.end()) {
                        visited.push_back(arg_inst);
                        queue.push(arg_inst);
                    }
                }
            }
        }
    }

    for (auto inst : all_readconsts) {
        if (pass_info.DeduplicateInstruction(inst) != inst) {
            // This is a duplicate of a readconst we've already visited
            continue;
        }

        IR::Inst* base = inst->Arg(0).Inst();
        if (auto* inst = base->Arg(0).TryInst();
            inst && inst->GetOpcode() == IR::Opcode::ReadFirstLane) {
            continue;
        }
        // orbisport (from ravencaio): a per-lane address (MUBUF ADDR64 loads, vector_memory.cpp)
        // cannot be walked on the CPU; the read stays dynamic and goes through direct memory access.
        if (base->NumArgs() < 2 || !IsReadConstSource(base->Arg(0)) ||
            !IsReadConstSource(base->Arg(1))) {
            continue;
        }
        ASSERT_MSG(IsReadConstSource(base->Arg(0)), "ReadConst base low not from constant memory");
        ASSERT_MSG(IsReadConstSource(base->Arg(1)), "ReadConst base high not from constant memory");

        IR::Inst* ptr_lo = base->Arg(0).Inst();
        ptr_lo = pass_info.DeduplicateInstruction(ptr_lo);

        auto ptr_uses_kv = pass_info.pointer_uses.try_emplace(ptr_lo, PassInfo::PtrUserList{});
        PassInfo::PtrUserList& user_list = ptr_uses_kv.first->second;

        user_list[inst->Arg(1)] = inst;

        if (ptr_lo->GetOpcode() == IR::Opcode::GetUserData) {
            IR::ScalarReg ud_reg = ptr_lo->Arg(0).ScalarReg();
            pass_info.srt_roots[ud_reg] = ptr_lo;
        }
    }

    GenerateSrtProgram(program.info, pass_info);

    // Assign offsets to duplicate readconsts
    for (IR::Inst* readconst : all_readconsts) {
        ASSERT(pass_info.vn_to_inst.contains(pass_info.gvn_table.GetValueNumber(readconst)));
        IR::Inst* original = pass_info.DeduplicateInstruction(readconst);
        SetFlatbufOffset(readconst, GetFlatbufOffset(original));
        // orbisport: a duplicate of a loop-indexed read is the same array.
        if (original != readconst) {
            if (const auto it = program.info.srt_array_reads.find(original);
                it != program.info.srt_array_reads.end()) {
                program.info.srt_array_reads[readconst] = it->second;
            }
        }
    }

    // orbisport (2026-11-15): translation threads walk with stale reads (no readback wait): a
    // walker read of a GPU-tracked page waited for the GPU thread, which waited for this shader
    // (deadlock at menu entry in fresh-cache runs). Only seeds compile-time sharp info; every draw
    // walks again on the GPU thread with current memory.
    const int stale = runtime_memory_stale_reads_begin();
    program.info.RefreshFlatBuf();
    runtime_memory_stale_reads_end(stale);
}

} // namespace Shader::Optimization

#else

namespace Shader {

PFN_SrtWalker RegisterWalkerCode(const u8* ptr, size_t size) {
    UNREACHABLE_MSG("RegisterWalkerCode unimplemented for target architecture.");
}

namespace Optimization {

void FlattenExtendedUserdataPass(IR::Program& program) {
    UNREACHABLE_MSG("FlattenExtendedUserdataPass unimplemented for target architecture.");
}

} // namespace Optimization

} // namespace Shader

#endif
