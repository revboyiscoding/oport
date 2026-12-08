// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Recovery from faulting speculative guest-memory reads.
 *
 * The GPU library's draw-preparation threads read guest memory ahead of the game; such a
 * read may hit an unmapped page. Before reading, a thread points runtime_fault_recover at a
 * jump buffer; the exception handler (crash.c) then resumes it there instead of failing.
 * The jump functions save and restore every Win64 callee-saved register (xmm6-15 included)
 * without SEH unwinding, which guest frames could not support (they have no unwind data).
 *
 * Ported from SpartanPort's src/compat_win.c and src/runtime_memory.c (GPL-2.0-or-later). */
#include "runtime.h"

ORBIS_ORIGIN("ported:spartanport")

__thread orbis_jmp_buf *runtime_fault_recover;

/* orbis_setjmp / orbis_longjmp. Buffer layout: rbx rbp rdi rsi r12-r15 (0-56), rsp after return
 * (64), return address (72), xmm6-15 (80-239), mxcsr (240), x87 control word (244). */
__asm__(
    ".text\n"
    ".globl orbis_setjmp\n"
    ".def orbis_setjmp; .scl 2; .type 32; .endef\n"
    "orbis_setjmp:\n"
    "    mov %rbx,0(%rcx)\n    mov %rbp,8(%rcx)\n    mov %rdi,16(%rcx)\n    mov %rsi,24(%rcx)\n"
    "    mov %r12,32(%rcx)\n    mov %r13,40(%rcx)\n    mov %r14,48(%rcx)\n    mov %r15,56(%rcx)\n"
    "    lea 8(%rsp),%rdx\n    mov %rdx,64(%rcx)\n    mov (%rsp),%rdx\n    mov %rdx,72(%rcx)\n"
    "    movups %xmm6,80(%rcx)\n    movups %xmm7,96(%rcx)\n    movups %xmm8,112(%rcx)\n"
    "    movups %xmm9,128(%rcx)\n    movups %xmm10,144(%rcx)\n    movups %xmm11,160(%rcx)\n"
    "    movups %xmm12,176(%rcx)\n    movups %xmm13,192(%rcx)\n    movups %xmm14,208(%rcx)\n"
    "    movups %xmm15,224(%rcx)\n    stmxcsr 240(%rcx)\n    fnstcw 244(%rcx)\n"
    "    xor %eax,%eax\n    ret\n"
    ".globl orbis_longjmp\n"
    ".def orbis_longjmp; .scl 2; .type 32; .endef\n"
    "orbis_longjmp:\n"
    "    mov %edx,%eax\n    test %eax,%eax\n    jnz 1f\n    mov $1,%eax\n"
    "1:  mov 0(%rcx),%rbx\n    mov 8(%rcx),%rbp\n    mov 16(%rcx),%rdi\n    mov 24(%rcx),%rsi\n"
    "    mov 32(%rcx),%r12\n    mov 40(%rcx),%r13\n    mov 48(%rcx),%r14\n    mov 56(%rcx),%r15\n"
    "    movups 80(%rcx),%xmm6\n    movups 96(%rcx),%xmm7\n    movups 112(%rcx),%xmm8\n"
    "    movups 128(%rcx),%xmm9\n    movups 144(%rcx),%xmm10\n    movups 160(%rcx),%xmm11\n"
    "    movups 176(%rcx),%xmm12\n    movups 192(%rcx),%xmm13\n    movups 208(%rcx),%xmm14\n"
    "    movups 224(%rcx),%xmm15\n    ldmxcsr 240(%rcx)\n    fldcw 244(%rcx)\n"
    "    mov 64(%rcx),%rsp\n    jmp *72(%rcx)\n");
