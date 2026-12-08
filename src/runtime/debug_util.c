// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <stdio.h>
#include <string.h>
#include "debug_util.h"
#include "runtime.h"

/* Room for a module's file name without its folder. */
#define MODULE_NAME_SIZE 260

/* What each AddressStyle writes: the prefix before a guest module, whether host modules are named,
 * and the prefix before a bare address. */
static const struct {
    const char *guest_prefix;
    int host_modules;
    const char *unknown_prefix;
} address_styles[] = {
    [ADDRESS_CRASH] = {"", 1, "host "},      [ADDRESS_SITE] = {"guest:", 1, ""},
    [ADDRESS_PROFILE] = {"guest:", 1, "?+"}, [ADDRESS_GUEST] = {"guest:", 0, ""},
    [ADDRESS_GUEST_PLAIN] = {"", 0, ""},
};

#ifdef _WIN32
/* GetThreadDescription (Windows 10 1607 and later), looked up once; NULL when absent. */
typedef HRESULT(WINAPI *GetThreadDescriptionFn)(HANDLE, PWSTR *);

/* The GetThreadDescription entry point, resolved on first use. */
static GetThreadDescriptionFn get_thread_description(void)
{
    static GetThreadDescriptionFn get;
    static int resolved;
    if (!resolved) {
        get = (GetThreadDescriptionFn)(void *)GetProcAddress(GetModuleHandleA("kernel32.dll"),
                                                             "GetThreadDescription");
        resolved = 1;
    }
    return get;
}
#endif

int debug_host_module(uint64_t address, char *name, size_t size, uint64_t *base)
{
#ifdef _WIN32
    HMODULE mod = NULL;
    char path[MAX_PATH];
    if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            (LPCSTR)(uintptr_t)address, &mod) ||
        !mod || !GetModuleFileNameA(mod, path, sizeof(path)))
        return 0;
    const char *slash = strrchr(path, '\\');
    snprintf(name, size, "%s", slash ? slash + 1 : path);
    *base = (uint64_t)(uintptr_t)mod;
    return 1;
#else
    (void)address;
    (void)name;
    (void)size;
    (void)base;
    return 0;
#endif
}

void debug_name_address(uint64_t address, AddressStyle style, char *out, size_t size)
{
    uint64_t base = 0, end = 0;
    const char *guest = guest_module_of(address, &base, &end);
    if (guest) {
        snprintf(out, size, "%s%s+0x%llx", address_styles[style].guest_prefix, guest,
                 (unsigned long long)(address - base));
        return;
    }
    char host[MODULE_NAME_SIZE];
    if (address_styles[style].host_modules &&
        debug_host_module(address, host, sizeof(host), &base)) {
        snprintf(out, size, "%s+0x%llx", host, (unsigned long long)(address - base));
        return;
    }
    snprintf(out, size, "%s0x%llx", address_styles[style].unknown_prefix,
             (unsigned long long)address);
}

int debug_readable(const void *p, size_t size)
{
#ifdef _WIN32
    MEMORY_BASIC_INFORMATION mbi;
    if (!VirtualQuery(p, &mbi, sizeof(mbi)) || mbi.State != MEM_COMMIT ||
        (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)))
        return 0;
    return (const char *)p + size <= (const char *)mbi.BaseAddress + mbi.RegionSize;
#else
    (void)p;
    (void)size;
    return 1;
#endif
}

#ifdef _WIN32
void debug_thread_name(HANDLE thread, char *out, size_t size)
{
    out[0] = 0;
    GetThreadDescriptionFn get = get_thread_description();
    PWSTR wide = NULL;
    if (get && SUCCEEDED(get(thread, &wide)) && wide) {
        WideCharToMultiByte(CP_UTF8, 0, wide, -1, out, (int)size, NULL, NULL);
        LocalFree(wide);
    }
}

void debug_current_thread_name(char *out, size_t size)
{
    static __thread char cached[32];
    if (!cached[0]) {
        debug_thread_name(GetCurrentThread(), cached, sizeof(cached));
        if (!cached[0])
            snprintf(cached, sizeof(cached), "%lu", (unsigned long)GetCurrentThreadId());
    }
    snprintf(out, size, "%s", cached);
}

/* The value of general register `reg` (x64 encoding: 0 rax .. 15 r15) in `c`. */
static DWORD64 context_reg(const CONTEXT *c, unsigned reg)
{
    const DWORD64 *regs[16] = {&c->Rax, &c->Rcx, &c->Rdx, &c->Rbx, &c->Rsp, &c->Rbp,
                               &c->Rsi, &c->Rdi, &c->R8,  &c->R9,  &c->R10, &c->R11,
                               &c->R12, &c->R13, &c->R14, &c->R15};
    return *regs[reg & 15];
}

void debug_walk_stack(CONTEXT c, uint64_t *out, int depth)
{
    for (int i = 0; i < depth; ++i) {
        /* RtlVirtualUnwind trusts the registers: suspending a host thread mid-prologue/epilogue can
         * otherwise dereference invalid unwind pointers and crash. Validate the stack pointer, and
         * the frame register when named by unwind info, before each step. */
        if ((c.Rsp & 7) || !debug_readable((const void *)(uintptr_t)c.Rsp, 64))
            break;
        DWORD64 image = 0;
        PRUNTIME_FUNCTION f = RtlLookupFunctionEntry(c.Rip, &image, NULL);
        if (f) {
            const BYTE *info = (const BYTE *)(uintptr_t)(image + f->UnwindData);
            if (!debug_readable(info, 4))
                break;
            const unsigned frame_reg = info[3] & 0x0f;
            if (frame_reg) {
                const DWORD64 fr = context_reg(&c, frame_reg);
                if ((fr & 7) || !debug_readable((const void *)(uintptr_t)fr, 8))
                    break;
            }
            void *handler_data;
            DWORD64 frame;
            const DWORD64 old_rsp = c.Rsp;
            RtlVirtualUnwind(UNW_FLAG_NHANDLER, image, c.Rip, f, &c, &handler_data, &frame, NULL);
            if (c.Rsp <= old_rsp)
                break; /* a stack only unwinds upwards */
        } else {
            c.Rip = *(DWORD64 *)c.Rsp;
            c.Rsp += 8;
        }
        if (!c.Rip)
            break;
        out[i] = c.Rip;
    }
}
#endif
