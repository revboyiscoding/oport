// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* The exception handler. Faults it resolves: ORBIS_WATCH_PROTECT's single steps (fault_stats.c),
 * AMD SSE4a instructions on Intel CPUs (emulated), GPU-side reads of pages that turned no-access,
 * the GPU library's page-tracking faults, and speculative guest reads of the GPU library (resumed at
 * their recovery point). Any other guest fault is fatal: it reports where (module + offset), what
 * (access, address, data import touched), the registers, the memory they point to, the host stack,
 * the last stub calls and the trace summary, then exits with code 3. */
#ifdef _WIN32
#include <windows.h>
#include <dbghelp.h>
#else
#include <signal.h>
#include <ucontext.h>
#include <unistd.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "runtime.h"
#include "debug_util.h"
#include "fault_stats.h"
#include "memmap_log.h"
#include "memwatch.h"
#include "gpu/orbisgpu.h"
#include "loader/module.h"
#include "loader/patch_engine.h"
#include "runtime/umm/umm_phys.h"
#include "runtime/umm/umm_census.h"

/* Exit code after a fatal guest fault. */
#define FATAL_EXIT 3

/* The loaded modules (crash_install), for guest_module_of. */
static Module **loaded;
static int loaded_count;

const char *guest_module_of(uint64_t address, uint64_t *base, uint64_t *end)
{
    for (int i = 0; i < loaded_count; ++i) {
        uint64_t b = (uint64_t)(uintptr_t)loaded[i]->base;
        if (address >= b && address < b + loaded[i]->image_size) {
            *base = b;
            *end = b + loaded[i]->image_size;
            return loaded[i]->file;
        }
    }
    return NULL;
}

#ifdef _WIN32

/* Identical faults (same instruction and page) before a stale protection is healed. */
#define FAULT_LOOP_LIMIT 8
/* Host frames unwound in the report. */
#define HOST_FRAMES 32
/* Stack slots scanned, and named addresses shown, as raw stack values. */
#define RAW_STACK_SLOTS 512
#define RAW_STACK_SHOWN 16
/* An export nearer than this below a host address names it when the debug info does not. */
#define EXPORT_NEAR 0x20000
/* Guest data lives above 4 GiB (direct and flexible memory); host pointers are skipped. */
#define GUEST_DATA_MIN 0x100000000ull
#define GUEST_DATA_END 0x7f0000000000ull
/* `int imm8`, and the vector the game's assertions break with. */
#define OPCODE_INT 0xCD
#define ASSERT_INT 0x41
/* The 64-bit immediate of `mov rax, imm64; jmp rax`, the abort hook's jump. */
#define HOOK_TARGET_OFFSET 2

/* The exceptions a guest fault report covers, with their names; any other code (C++ exceptions,
 * debug output, ...) is passed on. */
static const struct {
    DWORD code;
    const char *name;
} exception_names[] = {
    {EXCEPTION_ACCESS_VIOLATION, "access violation"},
    {EXCEPTION_ILLEGAL_INSTRUCTION, "illegal instruction"},
    {EXCEPTION_PRIV_INSTRUCTION, "privileged instruction"},
    {EXCEPTION_INT_DIVIDE_BY_ZERO, "integer divide by zero"},
    {EXCEPTION_STACK_OVERFLOW, "stack overflow"},
    {EXCEPTION_BREAKPOINT, "breakpoint (int3)"},
    {EXCEPTION_DATATYPE_MISALIGNMENT, "misaligned access"},
    {0xc0000409, "fastfail / stack buffer overrun (0xC0000409)"},
};

/* The abort hook's jump: mov rax, <hook>; jmp rax. */
static const uint8_t hook_jump[] = {0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xE0};

/* The instruction and page of this thread's last resolved fault, and how often it repeated. */
static __thread uintptr_t loop_rip, loop_page;
static __thread int loop_count;
/* Fault loops healed so far (the first 20 and then powers of two are logged). */
static volatile LONG loop_heals;
/* SSE4a instructions emulated so far (logged at powers of two: how hot they are). */
static volatile LONG64 sse4a_count;

/* The name of an exception the report covers, or NULL. */
static const char *exception_name(DWORD code)
{
    for (size_t i = 0; i < sizeof(exception_names) / sizeof(*exception_names); ++i)
        if (exception_names[i].code == code)
            return exception_names[i].name;
    return NULL;
}

/* 1 when page protection `p` already allows a store (`is_write`) or a load. */
static int protection_allows(DWORD p, int is_write)
{
    const int writable = p == PAGE_READWRITE || p == PAGE_EXECUTE_READWRITE ||
                         p == PAGE_WRITECOPY || p == PAGE_EXECUTE_WRITECOPY;
    const int readable = writable || p == PAGE_READONLY || p == PAGE_EXECUTE_READ;
    return is_write ? writable : readable;
}

/* orbisport: fault loops. The GPU layer resolved a fault ("handled") but the same thread faults
 * again at the same instruction and page: its tracking believes the access is allowed while the
 * page's real protection says otherwise, so every retry faults and nothing changes (GoW3, 2026-10-26:
 * the main thread spun on one store, KiUserExceptionDispatcher/ZwContinue, no protection calls).
 * Cause: a GPU-side write into guest memory (runtime_memory_write_backing) lifts a page's
 * protection, copies and puts back the protection it saw, so a fault handler that made the page
 * accessible in between is undone. After FAULT_LOOP_LIMIT identical faults the page gets the
 * protection the tracker already assumes (writable for a store, readable for a load); a page whose
 * protection already allows the access is not stale and is left to the handler. */
static void heal_fault_loop(EXCEPTION_POINTERS *info)
{
    const uintptr_t rip = (uintptr_t)info->ContextRecord->Rip;
    const uintptr_t page =
        (uintptr_t)info->ExceptionRecord->ExceptionInformation[1] & ~(uintptr_t)0xfff;
    if (rip != loop_rip || page != loop_page) {
        loop_rip = rip;
        loop_page = page;
        loop_count = 1;
        return;
    }
    if (++loop_count < FAULT_LOOP_LIMIT)
        return;
    loop_count = 0;
    MEMORY_BASIC_INFORMATION mbi;
    if (!VirtualQuery((void *)page, &mbi, sizeof(mbi)))
        return;
    const DWORD p = mbi.Protect & 0xFF;
    const int is_write = info->ExceptionRecord->ExceptionInformation[0] == 1;
    if (protection_allows(p, is_write))
        return;
    DWORD old;
    if (!runtime_vprotect(VPROT_FAULT, (void *)page, 0x1000, is_write ? PAGE_READWRITE : PAGE_READONLY, &old))
        return;
    const int recent = orbisgpu_page_recent_beside((uint64_t)page, 100);
    const LONG n = InterlockedIncrement(&loop_heals);
    if (n <= 20 || (n & (n - 1)) == 0) {
        printf("Fault loop healed (#%ld): %s at rip 0x%llx, page 0x%llx had protection 0x%lx; now "
               "%s (beside store in last 100 ms: %s)\n",
               (long)n, is_write ? "store" : "load", (unsigned long long)rip,
               (unsigned long long)page, (unsigned long)p, is_write ? "read/write" : "read-only",
               recent ? "yes" : "no");
        fflush(stdout);
    }
}

/* EXTRQ (66 prefix) on the saved XMM registers `x`. Register form: len = x[rm][5:0], idx = x[rm][13:8],
 * dst = x[reg]. Immediate form (0F 78 /0, reg field must be 0): len and idx are the two immediate
 * bytes at p[*k] (*k advances past them), dst = x[rm]. dst[63:0] = (dst >> idx) & mask(len), len 0 =
 * 64. 0 when the encoding is not EXTRQ. */
static int emulate_extrq(M128A *x, const uint8_t *p, size_t *k, uint8_t modrm, int imm_form,
                         int reg, int rm)
{
    unsigned len, idx;
    M128A *dst;
    if (imm_form) {
        if (((modrm >> 3) & 7) != 0)
            return 0;
        len = p[*k] & 0x3f;
        idx = p[*k + 1] & 0x3f;
        *k += 2;
        dst = &x[rm];
    } else {
        len = (unsigned)(x[rm].Low & 0x3f);
        idx = (unsigned)((x[rm].Low >> 8) & 0x3f);
        dst = &x[reg];
    }
    const unsigned bits = len ? len : 64;
    uint64_t value = dst->Low >> idx;
    if (bits < 64)
        value &= (1ULL << bits) - 1;
    dst->Low = value;
    return 1;
}

/* INSERTQ (F2 prefix) on the saved XMM registers `x`: the low len bits of x[rm] into x[reg] at bit
 * idx, len 0 = 64. Register form: len = x[rm][69:64], idx = x[rm][77:72]; immediate form: the two
 * immediate bytes at p[*k] (*k advances past them). */
static void emulate_insertq(M128A *x, const uint8_t *p, size_t *k, int imm_form, int reg, int rm)
{
    unsigned len, idx;
    if (imm_form) {
        len = p[*k] & 0x3f;
        idx = p[*k + 1] & 0x3f;
        *k += 2;
    } else {
        len = (unsigned)(x[rm].High & 0x3f);
        idx = (unsigned)((x[rm].High >> 8) & 0x3f);
    }
    M128A *dst = &x[reg];
    const unsigned bits = len ? len : 64;
    const uint64_t field = bits < 64 ? (1ULL << bits) - 1 : ~0ULL;
    const uint64_t mask = idx < 64 ? field << idx : 0;
    dst->Low = (dst->Low & ~mask) | (((uint64_t)x[rm].Low & field) << idx & mask);
}

/* orbisport: AMD SSE4a on Intel CPUs. The PS4's Jaguar CPU has EXTRQ/INSERTQ; Intel never
 * implemented them, so a game compiled with them stops at its first one without emulation (e.g.
 * inFamous Second Son uses register-form EXTRQ). Register and immediate forms are emulated on
 * the thread's saved XMM state (only register operands exist: mod 11):
 *   EXTRQ   66 [REX] 0F 79 /r (mod 11)         len = src[5:0],   idx = src[13:8]
 *   EXTRQ   66 [REX] 0F 78 /0 (mod 11) ib ib   len, idx immediates; dst = r/m
 *   INSERTQ F2 [REX] 0F 79 /r (mod 11)         len = src[69:64], idx = src[77:72]
 *   INSERTQ F2 [REX] 0F 78 /r (mod 11) ib ib   len, idx immediates
 * Length 0 means 64. Only the low 64 bits are written (the upper half is undefined per AMD and
 * left as it was). Each one costs an exception: the count is logged at powers of two to spot hot
 * loops. 1 when the instruction at rip was emulated (rip moves past it). */
static int emulate_sse4a(CONTEXT *c)
{
    const uint8_t *p = (const uint8_t *)c->Rip;
    const uint8_t prefix = p[0];
    if (prefix != 0x66 && prefix != 0xF2)
        return 0;
    size_t k = 1;
    uint8_t rex = 0;
    if ((p[k] & 0xF0) == 0x40)
        rex = p[k++];
    if (p[k] != 0x0F || (p[k + 1] != 0x78 && p[k + 1] != 0x79))
        return 0;
    const int imm_form = p[k + 1] == 0x78;
    const uint8_t modrm = p[k + 2];
    k += 3;
    if ((modrm >> 6) != 3)
        return 0;
    const int reg = ((modrm >> 3) & 7) | ((rex & 4) ? 8 : 0);
    const int rm = (modrm & 7) | ((rex & 1) ? 8 : 0);
    M128A *x = c->FltSave.XmmRegisters;
    if (prefix == 0x66) {
        if (!emulate_extrq(x, p, &k, modrm, imm_form, reg, rm))
            return 0;
    } else {
        emulate_insertq(x, p, &k, imm_form, reg, rm);
    }
    c->Rip += k;
    const LONG64 n = InterlockedIncrement64(&sse4a_count);
    if ((n & (n - 1)) == 0 && n >= 1)
        printf("CPU: AMD SSE4a instruction emulated (%lld so far; last at rip 0x%llx)\n",
               (long long)n, (unsigned long long)(uintptr_t)p);
    return 1;
}

/* " (<symbol>+0x<offset>)" from orbisport.exe's debug info (DbgHelp, initialised on first use) into
 * out[size]; 0 when it has none for `pc`. */
static int symbol_from_debug_info(DWORD64 pc, char *out, size_t size)
{
    static int sym_inited = 0;
    if (!sym_inited) {
        sym_inited = 1;
        SymSetOptions(SYMOPT_DEFERRED_LOADS | SYMOPT_LOAD_LINES | SYMOPT_UNDNAME);
        SymInitialize(GetCurrentProcess(), NULL, TRUE);
    }
    char buf[sizeof(SYMBOL_INFO) + 256];
    PSYMBOL_INFO si = (PSYMBOL_INFO)buf;
    memset(buf, 0, sizeof(buf));
    si->SizeOfStruct = sizeof(SYMBOL_INFO);
    si->MaxNameLen = 255;
    DWORD64 disp = 0;
    if (!SymFromAddr(GetCurrentProcess(), pc, &disp, si) || si->NameLen == 0)
        return 0;
    if (disp)
        snprintf(out, size, " (%s+0x%llx)", si->Name, (unsigned long long)disp);
    else
        snprintf(out, size, " (%s)", si->Name);
    return 1;
}

/* " (<export>+0x<offset>)" for the nearest HLE export at or below `pc`, within EXPORT_NEAR. */
static void nearest_export(DWORD64 pc, char *out, size_t size)
{
    const OrbisExport *begin = orbis_exports_begin(), *end = orbis_exports_end();
    const OrbisExport *best = NULL;
    uint64_t best_dist = (uint64_t)-1;
    for (const OrbisExport *e = begin; e < end; ++e) {
        if (!e->symbol || !e->address)
            continue;
        uint64_t addr = (uint64_t)(uintptr_t)e->address;
        if (pc >= addr && (pc - addr) < best_dist) {
            best_dist = pc - addr;
            best = e;
        }
    }
    if (!best || best_dist >= EXPORT_NEAR)
        return;
    if (best_dist)
        snprintf(out, size, " (%s+0x%llx)", best->symbol, (unsigned long long)best_dist);
    else
        snprintf(out, size, " (%s)", best->symbol);
}

/* The symbol of a host address as " (<name>+0x<offset>)" (debug info, else the nearest HLE
 * export), or "". */
static void lookup_nearest_symbol(DWORD64 pc, char *out, size_t size)
{
    out[0] = 0;
    if (!symbol_from_debug_info(pc, out, size))
        nearest_export(pc, out, size);
}

/* "  [<name>] 0x<addr>: <qwords>" (4 per line) when the memory at `addr` (8-aligned, above 64 KiB)
 * is readable. */
static void dump_qwords(const char *name, uint64_t addr, int qwords)
{
    addr &= ~(uint64_t)7;
    if (addr < 0x10000 || !debug_readable((const void *)(uintptr_t)addr, (size_t)qwords * 8))
        return;
    printf("  [%s] 0x%llx:", name, (unsigned long long)addr);
    const uint64_t *q = (const uint64_t *)(uintptr_t)addr;
    for (int i = 0; i < qwords; ++i) {
        if (i && (i & 3) == 0)
            printf("\n      +0x%03x:", i * 8);
        printf(" %016llx", (unsigned long long)q[i]);
    }
    printf("\n");
}

/* orbisport (2026-11-10): what a guest fault report needs to be read without a debugger. TLOU run
 * 20261110_060128 died at eboot+0x8a4699 with "read of 0xffffffffffffffff": the instruction is
 * `int 0x41`, the break after the game's own assertion (dynamic-stream-mgr.h, a 64 KiB per-frame
 * vertex buffer overflowed), not a bad pointer. The report dumps the guest memory the registers
 * point to (80 qwords after an assertion, else 16) and the top of the stack (object fields, loop
 * counters), then, once, the call probes' counts at the moment of the fault (ORBIS_CALL_PROBE: a
 * crash can come before the timed state report, 2026-11-13) and ORBIS_FAULT_DUMP's range. */
static void dump_fault_memory(const CONTEXT *c, int is_assert)
{
    const struct {
        const char *name;
        uint64_t value;
    } regs[] = {
        {"rax", c->Rax}, {"rbx", c->Rbx}, {"rcx", c->Rcx}, {"rdx", c->Rdx}, {"rsi", c->Rsi},
        {"rdi", c->Rdi}, {"r8", c->R8},   {"r9", c->R9},   {"r10", c->R10}, {"r11", c->R11},
        {"r12", c->R12}, {"r13", c->R13}, {"r14", c->R14}, {"r15", c->R15},
    };
    printf("Memory at the registers (guest data only):\n");
    for (size_t i = 0; i < sizeof(regs) / sizeof(regs[0]); ++i) {
        if (regs[i].value < GUEST_DATA_MIN || regs[i].value >= GUEST_DATA_END)
            continue;
        dump_qwords(regs[i].name, regs[i].value, is_assert ? 80 : 16);
    }
    printf("Stack from rsp (0x%llx), rbp 0x%llx:\n", (unsigned long long)c->Rsp,
           (unsigned long long)c->Rbp);
    dump_qwords("rsp", c->Rsp, 96);
    static volatile LONG probes_reported = 0;
    if (InterlockedExchange(&probes_reported, 1) == 0)
        call_probes_report();
    fault_stats_fault_dump(c);
}

/* A fault the GPU library handles: CPU access to a page its tracking protects. Notes it for the
 * memory logs and diagnostics, lets the GPU library resolve it and, when resolved, times it and
 * heals a fault loop. An emulated store (ORBIS_FAULT_STORE_EMU) leaves the page protected on
 * purpose: a guest loop storing into it faults at the same rip again and again. That is not a stale
 * protection; healing it made the page writable without the GPU's bytes (2026-10-29: corrupted
 * pointers, job workers crashed at eboot+0x9bb8e1). 1 when resolved. */
static int resolve_gpu_fault(EXCEPTION_POINTERS *info)
{
    LARGE_INTEGER t0, t1;
    QueryPerformanceCounter(&t0);
    const ULONG_PTR fault_kind = info->ExceptionRecord->ExceptionInformation[0];
    const uint64_t fault_addr = (uint64_t)info->ExceptionRecord->ExceptionInformation[1];
    memmap_note_cpu_fault(fault_addr, fault_kind == 1);
    memwatch_cpu_fault(fault_addr, fault_kind == 1, info->ContextRecord->Rip);
    if (fault_kind == 1)
        fault_stats_note_write_fault(info, fault_addr);
    /* Unified memory aliasing: the page is also mapped elsewhere. Its protection is the strictest of
     * all its mappings' tracking, so the fault is reported for each other mapping first (their
     * tracking then opens the page for all of them); then for this address as usual. */
    uint64_t aliases[8];
    const int n_aliases = runtime_memory_aliases(fault_addr, aliases, 8);
    int alias_handled = 0;
    for (int i = 0; i < n_aliases; ++i)
        if (aliases[i] != fault_addr)
            alias_handled |= orbisgpu_alias_fault(aliases[i], fault_kind == 1);
    const int handled =
        orbisgpu_handle_fault(info, (void *)info->ExceptionRecord->ExceptionInformation[1]) ||
        alias_handled;
    QueryPerformanceCounter(&t1);
    if (!handled)
        return 0;
    fault_stats_note_resolved(info, t1.QuadPart - t0.QuadPart);
    if (umm_census_enabled()) {
        static LARGE_INTEGER freq;
        if (!freq.QuadPart)
            QueryPerformanceFrequency(&freq);
        umm_census_note_fault(info->ContextRecord->Rip, fault_addr, fault_kind == 1,
                              (uint64_t)((t1.QuadPart - t0.QuadPart) * 1000000000.0 /
                                         (double)freq.QuadPart));
    }
    if (orbisgpu_take_fault_emulated())
        loop_count = 0;
    else
        heal_fault_loop(info);
    return 1;
}

/* A speculative guest read (GPU draw preparation) faulted: the thread resumes at its recovery point,
 * in orbis_longjmp(buffer, 1), outside the exception dispatcher (SpartanPort's probe.c), on a stack
 * moved below the red zone and aligned for the call. */
static void recover_speculative_read(CONTEXT *c)
{
    unsigned long long *buffer = *runtime_fault_recover;
    runtime_fault_recover = NULL;
    c->Rsp = ((c->Rsp - 128) & ~(DWORD64)15) - 40;
    c->Rcx = (DWORD64)(uintptr_t)buffer;
    c->Rdx = 1;
    c->Rip = (DWORD64)(uintptr_t)orbis_longjmp;
}

/* "==== GUEST FAULT: <what> at <where> (thread N) ====" and, for an access violation, the access,
 * the address and the unimplemented data import it touched. */
static void print_fault_header(const EXCEPTION_POINTERS *info, DWORD code, const char *what)
{
    char where[160];
    debug_name_address(info->ContextRecord->Rip, ADDRESS_CRASH, where, sizeof(where));
    printf("\n==== GUEST FAULT: %s at %s (thread %lu) ====\n", what, where, GetCurrentThreadId());
    if (code != EXCEPTION_ACCESS_VIOLATION || info->ExceptionRecord->NumberParameters < 2)
        return;
    const ULONG_PTR kind = info->ExceptionRecord->ExceptionInformation[0];
    const uint64_t target = info->ExceptionRecord->ExceptionInformation[1];
    const char *data = stub_data_owner(target);
    char target_where[160];
    debug_name_address(target, ADDRESS_CRASH, target_where, sizeof(target_where));
    printf("%s of 0x%llx (%s)%s%s\n",
           kind == 0   ? "read"
           : kind == 1 ? "write"
                       : "execute",
           (unsigned long long)target, target_where, data ? " = unimplemented data import " : "",
           data ? data : "");
}

/* The general-purpose registers, four per line. */
static void print_registers(const CONTEXT *c)
{
    printf("rax=%016llx rbx=%016llx rcx=%016llx rdx=%016llx\n", c->Rax, c->Rbx, c->Rcx, c->Rdx);
    printf("rsi=%016llx rdi=%016llx rbp=%016llx rsp=%016llx\n", c->Rsi, c->Rdi, c->Rbp, c->Rsp);
    printf("r8 =%016llx r9 =%016llx r10=%016llx r11=%016llx\n", c->R8, c->R9, c->R10, c->R11);
    printf("r12=%016llx r13=%016llx r14=%016llx r15=%016llx\n", c->R12, c->R13, c->R14, c->R15);
}

/* The vector when guest code faulted on `int imm8` (the address in the report is then not a pointer
 * the game read), else -1. */
static int guest_int_vector(const CONTEXT *c)
{
    const unsigned char *code = (const unsigned char *)(uintptr_t)c->Rip;
    if (debug_readable(code, 2) && code[0] == OPCODE_INT)
        return code[1];
    return -1;
}

/* Host frames unwound from the faulting context (Win64 unwind tables; a function without them
 * returns through [rsp]) with their symbols, up to the first guest frame. */
static void print_host_frames(const CONTEXT *c)
{
    printf("Host stack frames (unwound):\n");
    CONTEXT ctx = *c;
    for (int frame = 0; frame < HOST_FRAMES; ++frame) {
        const DWORD64 pc = ctx.Rip;
        if (!pc)
            break;
        uint64_t mod_base = 0, mod_end = 0;
        const char *gmod = guest_module_of(pc, &mod_base, &mod_end);
        if (gmod) {
            printf("  [%d] %s+0x%llx\n", frame, gmod, (unsigned long long)(pc - mod_base));
            break;
        }
        char desc[160], sym_buf[160];
        debug_name_address(pc, ADDRESS_CRASH, desc, sizeof(desc));
        lookup_nearest_symbol(pc, sym_buf, sizeof(sym_buf));
        printf("  [%d] %s%s\n", frame, desc, sym_buf);
        DWORD64 img_base = 0;
        PRUNTIME_FUNCTION fn = RtlLookupFunctionEntry(pc, &img_base, NULL);
        if (fn) {
            PVOID handler_data = NULL;
            DWORD64 establisher = 0;
            RtlVirtualUnwind(UNW_FLAG_NHANDLER, img_base, pc, fn, &ctx, &handler_data, &establisher,
                             NULL);
        } else {
            ctx.Rip = *(DWORD64 *)ctx.Rsp;
            ctx.Rsp += 8;
        }
        if (ctx.Rip == pc)
            break;
    }
}

/* "Raw stack values:": the stack slots from rsp that name a guest or host module (up to
 * RAW_STACK_SHOWN, while readable). */
static void print_raw_stack(const CONTEXT *c)
{
    printf("Raw stack values:");
    const uint64_t *sp = (const uint64_t *)c->Rsp;
    int shown = 0;
    for (int i = 0; i < RAW_STACK_SLOTS && shown < RAW_STACK_SHOWN; ++i) {
        if (!debug_readable(sp + i, 1))
            break;
        char desc[160];
        debug_name_address(sp[i], ADDRESS_CRASH, desc, sizeof(desc));
        if (strncmp(desc, "host ", 5) != 0)
            printf("\n  [%d] %s", shown++, desc);
    }
    printf("\n");
}

/* The fatal guest fault report (see the top of the file), then exit. */
static void report_fatal_fault(EXCEPTION_POINTERS *info, DWORD code, const char *what)
{
    CONTEXT *c = info->ContextRecord;
    print_fault_header(info, code, what);
    print_registers(c);
    uint64_t rip_gbase = 0, rip_gend = 0;
    const char *rip_gmod = guest_module_of(c->Rip, &rip_gbase, &rip_gend);
    const int guest_int = rip_gmod ? guest_int_vector(c) : -1;
    if (guest_int >= 0)
        printf("The instruction is `int 0x%02x`%s: the address above is not a pointer the game "
               "read.\n",
               guest_int,
               guest_int == ASSERT_INT ? ", the break after a failed game assertion (see the last "
                                         "\"GAME | *** ASSERTION\" lines)"
                                       : "");
    if (rip_gmod)
        dump_fault_memory(c, guest_int == ASSERT_INT);
    else
        print_host_frames(c);
    print_raw_stack(c);
    trace_dump_recent();
    const uint64_t fault_addr =
        (code == EXCEPTION_ACCESS_VIOLATION && info->ExceptionRecord->NumberParameters >= 2)
            ? (uint64_t)info->ExceptionRecord->ExceptionInformation[1]
            : 0;
    orbisgpu_label_gating_dump_context(fault_addr, fault_addr ? 1 : 0);
    orbisgpu_dump_gpu_write_trace(info);
    memmap_set_in_handler(1);
    fault_stats_final_report();
    trace_report("guest fault");
    fflush(stdout);
    memmap_log_flush();
    memmap_usage_dump();
    ExitProcess(FATAL_EXIT);
}

/* The vectored exception handler: resolves what it can (see the top of the file), reports the rest
 * as a fatal guest fault. */
static LONG WINAPI on_exception(EXCEPTION_POINTERS *info)
{
    const DWORD code = info->ExceptionRecord->ExceptionCode;
    if (fault_stats_watch_protect(info))
        return EXCEPTION_CONTINUE_EXECUTION;
    /* Unified memory: a view was being re-mapped around a partial unmap; retry the access. */
    if (code == EXCEPTION_ACCESS_VIOLATION && info->ExceptionRecord->NumberParameters >= 2 &&
        umm_phys_fault_retry((uint64_t)info->ExceptionRecord->ExceptionInformation[1],
                             info->ExceptionRecord->ExceptionInformation[0] == 1))
        return EXCEPTION_CONTINUE_EXECUTION;
    const char *what = exception_name(code);
    if (!what)
        return EXCEPTION_CONTINUE_SEARCH;
    if (code == EXCEPTION_ILLEGAL_INSTRUCTION && emulate_sse4a(info->ContextRecord))
        return EXCEPTION_CONTINUE_EXECUTION;
    const int access = code == EXCEPTION_ACCESS_VIOLATION;
    if (access && info->ExceptionRecord->NumberParameters >= 2 &&
        info->ExceptionRecord->ExceptionInformation[0] == 0 &&
        runtime_memory_read_fault((uint64_t)info->ExceptionRecord->ExceptionInformation[1]))
        return EXCEPTION_CONTINUE_EXECUTION;
    if (access && gpu_enabled && info->ExceptionRecord->NumberParameters >= 2 &&
        resolve_gpu_fault(info))
        return EXCEPTION_CONTINUE_EXECUTION;
    if (access && runtime_fault_recover) {
        recover_speculative_read(info->ContextRecord);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    report_fatal_fault(info, code, what);
    return EXCEPTION_CONTINUE_SEARCH;
}

/* ORBIS_ABORT_HOOK=1: abort and failed CRT assertions print the host stack (guest frames as
 * module+offset, host frames with their symbols) and exit with code 3. */
static void my_abort_hook(void)
{
    printf("\n==== ABORT HOOK TRIGGERED (thread %lu) ====\n", (unsigned long)GetCurrentThreadId());
    void *stack[64];
    unsigned short frames = CaptureStackBackTrace(0, 64, stack, NULL);
    for (unsigned short i = 0; i < frames; ++i) {
        uint64_t pc = (uint64_t)(uintptr_t)stack[i];
        uint64_t mod_base = 0, mod_end = 0;
        const char *gmod = guest_module_of(pc, &mod_base, &mod_end);
        if (gmod) {
            printf("  [%u] %s+0x%llx\n", i, gmod, (unsigned long long)(pc - mod_base));
        } else {
            char desc[160], sym[160];
            debug_name_address(pc, ADDRESS_CRASH, desc, sizeof(desc));
            lookup_nearest_symbol((DWORD64)pc, sym, sizeof(sym));
            printf("  [%u] %s%s\n", i, desc, sym);
        }
    }
    fflush(stdout);
    ExitProcess(FATAL_EXIT);
}

/* Overwrites the start of `name` in `dll` with a jump to `hook` (no-op when either is missing). */
static void hook_func(const char *dll, const char *name, void *hook)
{
    HMODULE h = GetModuleHandleA(dll);
    if (!h)
        return;
    void *p = (void *)GetProcAddress(h, name);
    if (!p)
        return;
    DWORD old;
    if (!VirtualProtect(p, sizeof(hook_jump), PAGE_EXECUTE_READWRITE, &old))
        return;
    uint8_t jmp[sizeof(hook_jump)];
    uint64_t target = (uint64_t)(uintptr_t)hook;
    memcpy(jmp, hook_jump, sizeof(jmp));
    memcpy(jmp + HOOK_TARGET_OFFSET, &target, 8);
    memcpy(p, jmp, sizeof(jmp));
    VirtualProtect(p, sizeof(hook_jump), old, &old);
}

void crash_install(Module **modules, int count)
{
    loaded = modules;
    loaded_count = count;
    fault_stats_init();
    const char *env = getenv("ORBIS_ABORT_HOOK");
    if (env && env[0] == '1') {
        hook_func("ucrtbase.dll", "abort", (void *)my_abort_hook);
        hook_func("ucrtbase.dll", "_wassert", (void *)my_abort_hook);
        hook_func("ucrtbase.dll", "_assert", (void *)my_abort_hook);
    }
    AddVectoredExceptionHandler(1, on_exception);
}
#else
/* The fatal guest fault report on Linux (signal, where, data import touched, last stubs, trace). */
static void on_signal(int sig, siginfo_t *si, void *context)
{
    ucontext_t *uc = context;
    char where[160];
    debug_name_address((uint64_t)uc->uc_mcontext.gregs[REG_RIP], ADDRESS_CRASH, where,
                       sizeof(where));
    printf("\n==== GUEST FAULT: signal %d at %s, address %p ====\n", sig, where, si->si_addr);
    const char *data = stub_data_owner((uint64_t)(uintptr_t)si->si_addr);
    if (data)
        printf("unimplemented data import %s\n", data);
    trace_dump_recent();
    orbisgpu_label_gating_dump_context((uint64_t)(uintptr_t)si->si_addr, 1);
    trace_report("guest fault");
    _exit(FATAL_EXIT);
}

void crash_install(Module **modules, int count)
{
    loaded = modules;
    loaded_count = count;
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = on_signal;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGILL, &sa, NULL);
    sigaction(SIGFPE, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
    sigaction(SIGTRAP, &sa, NULL);
}
#endif
