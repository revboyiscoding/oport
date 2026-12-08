// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* x86-64 encodings shared by the code patchers (loader/patch_engine.c, runtime/sse4a_patch.c). */
#ifndef ORBIS_COMMON_X86_H
#define ORBIS_COMMON_X86_H
#include <stdint.h>
#include <string.h>

/* call rel32 */
#define X86_CALL_REL32 0xe8
/* jmp rel32 */
#define X86_JMP_REL32 0xe9
/* nop */
#define X86_NOP 0x90
/* int3: filler for bytes that are never executed */
#define X86_INT3 0xcc
/* Length of a call/jmp rel32 instruction. */
#define X86_REL32_LENGTH 5

/* Writes a 5-byte rel32 instruction (`opcode` = X86_CALL_REL32 or X86_JMP_REL32) at `insn` that
 * reaches `target`. */
static inline void x86_emit_rel32(uint8_t *insn, uint8_t opcode, const uint8_t *target)
{
    const int32_t disp = (int32_t)(target - (insn + X86_REL32_LENGTH));
    insn[0] = opcode;
    memcpy(insn + 1, &disp, 4);
}

#endif
