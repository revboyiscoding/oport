// SPDX-FileCopyrightText: Copyright 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <stdint.h>

#ifdef __cplusplus
#include <span>
#include <utility>
#include <vector>

namespace GpuFixup {

enum class Opcode : uint8_t {
    LoadU32 = 1,
    LoadImm = 2,
    AddU32 = 3,
    AddIU32 = 4,
    SubU32 = 5,
    SatSubU32 = 6,
    MulU32 = 7,
    MulIU32 = 8,
    DivCeilU32 = 9,
    MinU32 = 10,
    MaxU32 = 11,
    ClampU32 = 12,
    SelectNZU32 = 13,
    AndImm = 14,
    ShrImm = 15,
    ShlImm = 16,
    AddF32 = 17,
    MulF32 = 18,
    MinF32 = 19,
    MaxF32 = 20,
    U32ToF32 = 21,
    F32ToU32 = 22,
    StoreU32 = 23,
    StoreNZU32 = 24,
    AtomicAddU32 = 25,
    AtomicMaxU32 = 26,
};

struct Op {
    uint32_t cmd = 0;
    uint32_t imm = 0;
    uint64_t addr = 0;

    static constexpr uint32_t Encode(Opcode op, uint8_t dst, uint8_t sa = 0, uint8_t sb = 0) {
        return static_cast<uint32_t>(op) | (static_cast<uint32_t>(dst & 3u) << 8u) |
               (static_cast<uint32_t>(sa & 3u) << 10u) |
               (static_cast<uint32_t>(sb & 3u) << 12u);
    }

    static constexpr Op LoadU32(uint8_t dst, uint64_t bda) {
        return {Encode(Opcode::LoadU32, dst), 0, bda};
    }
    static constexpr Op LoadImm(uint8_t dst, uint32_t imm) {
        return {Encode(Opcode::LoadImm, dst), imm, 0};
    }
    static constexpr Op AddU32(uint8_t dst, uint8_t sa, uint8_t sb) {
        return {Encode(Opcode::AddU32, dst, sa, sb), 0, 0};
    }
    static constexpr Op AddIU32(uint8_t dst, uint8_t sa, uint32_t imm) {
        return {Encode(Opcode::AddIU32, dst, sa), imm, 0};
    }
    static constexpr Op SubU32(uint8_t dst, uint8_t sa, uint8_t sb) {
        return {Encode(Opcode::SubU32, dst, sa, sb), 0, 0};
    }
    static constexpr Op SatSubU32(uint8_t dst, uint8_t sa, uint8_t sb) {
        return {Encode(Opcode::SatSubU32, dst, sa, sb), 0, 0};
    }
    static constexpr Op MulU32(uint8_t dst, uint8_t sa, uint8_t sb) {
        return {Encode(Opcode::MulU32, dst, sa, sb), 0, 0};
    }
    static constexpr Op MulIU32(uint8_t dst, uint8_t sa, uint32_t imm) {
        return {Encode(Opcode::MulIU32, dst, sa), imm, 0};
    }
    static constexpr Op DivCeilU32(uint8_t dst, uint8_t sa, uint8_t sb) {
        return {Encode(Opcode::DivCeilU32, dst, sa, sb), 0, 0};
    }
    static constexpr Op MinU32(uint8_t dst, uint8_t sa, uint8_t sb) {
        return {Encode(Opcode::MinU32, dst, sa, sb), 0, 0};
    }
    static constexpr Op MaxU32(uint8_t dst, uint8_t sa, uint8_t sb) {
        return {Encode(Opcode::MaxU32, dst, sa, sb), 0, 0};
    }
    static constexpr Op ClampU32(uint8_t val_reg, uint8_t lo_reg, uint8_t hi_reg) {
        return {Encode(Opcode::ClampU32, val_reg, lo_reg, hi_reg), 0, 0};
    }
    static constexpr Op SelectNZU32(uint8_t cond_dst, uint8_t nz_reg, uint8_t z_reg) {
        return {Encode(Opcode::SelectNZU32, cond_dst, nz_reg, z_reg), 0, 0};
    }
    static constexpr Op AndImm(uint8_t dst, uint8_t sa, uint32_t mask) {
        return {Encode(Opcode::AndImm, dst, sa), mask, 0};
    }
    static constexpr Op ShrImm(uint8_t dst, uint8_t sa, uint32_t shift) {
        return {Encode(Opcode::ShrImm, dst, sa), shift, 0};
    }
    static constexpr Op ShlImm(uint8_t dst, uint8_t sa, uint32_t shift) {
        return {Encode(Opcode::ShlImm, dst, sa), shift, 0};
    }
    static constexpr Op StoreU32(uint64_t bda, uint8_t src) {
        return {Encode(Opcode::StoreU32, 0, src), 0, bda};
    }
    static constexpr Op StoreNZU32(uint64_t bda, uint8_t src, uint8_t cond_reg) {
        return {Encode(Opcode::StoreNZU32, 0, src, cond_reg), 0, bda};
    }
    static constexpr Op AtomicAddU32(uint64_t bda, uint8_t src) {
        return {Encode(Opcode::AtomicAddU32, 0, src), 0, bda};
    }
    static constexpr Op AtomicMaxU32(uint64_t bda, uint8_t src) {
        return {Encode(Opcode::AtomicMaxU32, 0, src), 0, bda};
    }
};

enum class Trigger : uint8_t {
    BeforeCompute = 0,
    BeforeDraw = 1,
    AtEopLabel = 2,
    OnSubmission = 3,
};

struct BindingSlice {
    uint64_t guest_va = 0;
    uint32_t size = 0;
    uint64_t host_bda = 0;
    bool is_written = false;
    bool fresh_unique = false;
};

class Context {
public:
    virtual ~Context() = default;

    [[nodiscard]] virtual uint64_t ShaderHash() const noexcept = 0;
    [[nodiscard]] virtual std::span<const BindingSlice> Bindings() const noexcept = 0;
    [[nodiscard]] virtual uint64_t ResolveHostAddress(uint64_t guest_va, uint64_t size,
                                                      bool is_write) = 0;
    virtual bool Enqueue(const char* tag, std::span<const Op> ops,
                         std::span<const std::pair<uint64_t, uint64_t>> src_guest_ranges,
                         uint64_t dst_bda, uint32_t dst_bytes, bool dst_fresh_unique) = 0;
};

struct Rule {
    const char* name = nullptr;
    Trigger trigger = Trigger::BeforeCompute;
    uint64_t shader_hash = 0; // 0 matches any shader
    uint64_t guest_addr = 0;  // 0 matches any address
    bool (*enabled)() = nullptr;
    void (*apply)(Context& ctx) = nullptr;
};

void RegisterRule(Rule rule);
void RunRules(Trigger trigger, uint64_t key, Context& ctx);
bool HasRules(Trigger trigger);

} // namespace GpuFixup

extern "C" {
#endif

// Optional C helpers for game patches (.c) registering simple u32 patch rules.
typedef void (*orbisgpu_fixup_rule_cb_t)(void* opaque_ctx);

void orbisgpu_fixup_register_compute_rule(const char* name, uint64_t shader_hash,
                                          int (*enabled_fn)(void),
                                          void (*apply_fn)(void* ctx_ptr));

#ifdef __cplusplus
}
#endif
