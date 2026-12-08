// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* The runtime's shared interface: host memory, the HLE export table, import stubs and the trace,
 * TLS, load-time rewrites, the exception handler and diagnostics, and the parts of the loader,
 * libkernel and the GPU library the runtime and HLE code call. */
#ifndef ORBIS_RUNTIME_H
#define ORBIS_RUNTIME_H
#include <stddef.h>
#include <stdint.h>
#include "common/orbis_export.h"

/* A loaded guest module (loader/module.h). */
typedef struct Module Module;

/* ---- host memory (host.c) ---- */
/* `size` bytes of zeroed read/write memory for a module image; NULL when out of memory. */
uint8_t *host_reserve_image(uint64_t size);
/* Sets the protection of [address, address + size) from ELF segment flags (PF_X 1, PF_W 2, PF_R 4;
 * write implies read, none: no access). */
void host_protect(void *address, uint64_t size, unsigned elf_flags);
/* Timed VirtualProtect (Windows; the UMM views line): which part of the emulator changed the
 * protection. Returns VirtualProtect's result. */
enum { VPROT_TRACKING, VPROT_FAULT, VPROT_GPU, VPROT_READBACK, VPROT_ALIAS, VPROT_SOURCES };
int runtime_vprotect(int source, void *address, uint64_t size, unsigned long prot,
                     unsigned long *old_prot);
/* ORBIS_UMM_VIEW_STATS=1: view-call and protection-change timing, and the UMM views lines. */
int runtime_view_stats_on(void);
/* Calls, nanoseconds and the slowest call per source since the last take. */
void runtime_vprotect_take(uint64_t calls[VPROT_SOURCES], uint64_t ns[VPROT_SOURCES],
                           uint64_t max_ns[VPROT_SOURCES]);
/* `size` bytes of read/write/execute memory for thunks (protected read+execute afterwards); NULL
 * when out of memory. */
uint8_t *host_alloc_exec(uint64_t size);

/* ---- exports registered with ORBIS_EXPORT (exports.c) ---- */
/* One HLE export by NID. */
typedef struct {
    char nid[12];
    const OrbisExport *entry;
} HleSymbol;
/* Builds the NID table from the export records (records without a symbol, the section markers
 * and linker padding, are skipped; a duplicate NID keeps the first after sorting and is logged). */
void hle_init(void);
/* The export of an 11-character NID, or NULL. */
const HleSymbol *hle_find(const char *nid);
/* Exports in the table. */
size_t hle_count(void);
/* The export records the linker gathered (between the section markers). */
const OrbisExport *orbis_exports_begin(void);
const OrbisExport *orbis_exports_end(void);

/* ---- import stubs and the call trace (stubs.c) ---- */
/* Address of the thunk for an unimplemented function import: logs its first call and returns 0
 * (an offline error code for network services). One stub per NID. */
uint64_t stub_function(const char *nid, const char *library);
/* Address of a no-access page standing in for an unimplemented data import; touching it is
 * reported by name (stub_data_owner). */
uint64_t stub_data(const char *nid, const char *library);
/* "name (NID, library)" of the data import whose trap page holds `address`, or NULL. */
const char *stub_data_owner(uint64_t address);
/* After loading: the thunks become read+execute. */
void stubs_finish(void);
/* Once per process: profiler and file reports, then every reached stub with its call count in
 * first-call order, under the heading "OrbisPort trace: <why>". */
void trace_report(const char *why);
/* The last (up to 16) stub calls, oldest first, with their first arguments and thread. */
void trace_dump_recent(void);
/* ORBIS_STUBS=stop: the first call of any stub prints the trace report and exits. */
extern int trace_stop_on_stub;

/* ---- TLS and thread pointer (tls.c) ---- */
/* GS displacement of the TEB slot holding each guest thread's TCB (Windows: 0x1480 + 8 * slot,
 * the slot allocated on first use; Linux: 0, the GS base is the TCB itself). */
uint32_t tls_tcb_displacement(void);
/* The executable's TLS image: `filesz` initialised bytes of `memsz`, aligned to `align` (0: 16). */
void tls_set_main_template(const void *data, uint64_t filesz, uint64_t memsz, uint64_t align);
/* A module's dynamic TLS image (module id 2..15, else STOP), for __tls_get_addr. */
void tls_set_module_template(int index, const void *data, uint64_t filesz, uint64_t memsz);
/* Builds this host thread's static TLS and TCB (tcb[0] itself, as `fs:[0]` returns; tcb[1] a DTV;
 * tcb[2] `thread`, the ScePthread handle) and makes it the guest thread pointer. Returns the TCB. */
uint64_t *tls_attach_thread(void *thread);
/* Rewrites every `mov r64, qword ptr fs:[0]` in [code, code + size) into a load from the TEB slot
 * (fs: -> gs:, disp32 -> tls_tcb_displacement). Any destination register: TLOU and GoW3 load it into
 * rax only, inFamous Second Son also into rcx, rbx, rdx, rsi, rdi, r12-r15 (689 of its 3,616
 * loads; one left as fs:[0] read address 0 at startup, 2026-10-26). Returns the number rewritten. */
uint64_t tls_patch_fs_loads(uint8_t *code, uint64_t size);

/* ---- SSE4a instruction rewrite (sse4a_patch.c) ---- */
/* On a CPU without SSE4a (unless ORBIS_SSE4A_PATCH=0): rewrites the module's register-form EXTRQ
 * instructions into jumps to native code in the cave space after its image; the others keep the
 * exception handler's emulation. Returns the number rewritten. */
uint64_t sse4a_patch_module(Module *m);

/* ---- sampling profiler (profiler.c) and freeze report (freeze_report.c) ---- */
/* ORBIS_PROFILE=1: starts the sampler (ORBIS_PROFILE_STACKS, _ONLY, _DELAY_S). */
void profiler_start(void);
/* ORBIS_PROFILE: notes a guest flip submission (a frame boundary in profile.txt). */
void profiler_note_guest_flip(void);
/* Once: writes the samples to profile.txt next to the user folder. */
void profiler_dump(void);
/* Starts the watchdog thread when any of ORBIS_FREEZE_REPORT_S (default 10: every thread's stack
 * when no frame flips for that long), ORBIS_STATE_REPORT_S, ORBIS_PEEK or ORBIS_POKE_FILL is on. */
void freeze_watchdog_start(void);
/* A frame was presented (the freeze report's heartbeat). */
void runtime_note_flip(void);

/* ---- exception handler (crash.c) and fault diagnostics (fault_stats.c) ---- */
/* Registers the loaded modules (for guest_module_of and the reports) and installs the exception
 * handler; reads the fault diagnostics' switches and, with ORBIS_ABORT_HOOK=1, hooks the CRT's
 * abort and assertion functions. */
void crash_install(Module **modules, int count);
/* Guest module (eboot.bin, libc.prx...) holding `address`, with its range; NULL if none. */
const char *guest_module_of(uint64_t address, uint64_t *base, uint64_t *end);
/* ORBIS_READ_FAULT_SITES=1: the top 20 read fault sites since the last report (thread, count, last
 * data address, its GPU writer); called every 5 s by the GPU library. */
void runtime_report_read_fault_sites(void);
/* ORBIS_FAULT_SITES=1: every fault on GPU-tracked pages since the last report, by instruction and
 * access (top 24: count, time, thread, last data address); called every 5 s by the GPU library. */
void runtime_report_fault_sites(void);
/* ORBIS_WATCH_WRITES: the instructions that wrote the watched range since the last report. */
void watch_writes_report(void);

/* ---- guest memory (hle/libkernel/memory.c) ---- */
/* A read fault inside a GPU-side guest read opens the page for that read: 1 when handled. */
int runtime_memory_read_fault(uint64_t address);
/* 1 while this thread writes guest memory for the GPU library (a nested fault is then its own). */
int runtime_memory_in_write_backing(void);
/* Sets or clears the GPU-owned bit of a guest range (memory map log reclassifier). */
void runtime_memory_note_gpu_owned(uint64_t address, uint64_t size, int owned);
/* A range the GPU write tracking must never restrict (fiber stacks); keep = 0 ends it. */
void runtime_memory_keep_writable(uint64_t address, uint64_t size, int keep);
/* 1 when every byte of [address, address + size) is mapped guest memory. */
int runtime_memory_is_mapped(uintptr_t address, uint64_t size);
/* Copies guest memory without faulting (GPU-written pages are read back first). */
void runtime_memory_read_backing(uintptr_t address, void *dest, uint64_t size);
/* Writes mapped guest memory without tripping the GPU write tracking: 1, or 0 when any of it is
 * unmapped or a page cannot be opened. */
int runtime_memory_write_backing(uintptr_t address, const void *data, uint64_t size);
/* Unified memory: every guest address mapping the same physical byte as `va` (va included), at most
 * `max`; 0 when no other address maps it. */
int runtime_memory_aliases(uint64_t va, uint64_t *out, int max);
/* Unified memory census: the PS4 protection bits (CPU 0x07, GPU 0x30) and memory type of the
 * mapping holding `va` (type -1: flexible memory); 1 when mapped. */
int runtime_memory_owner(uint64_t va, int *prot, int *type);

/* ---- guest files (hle/libkernel/file.c), for host code that reads or mounts game files ---- */
/* Opens a guest path as sceKernelOpen does: a descriptor, or -errno (host errno). */
int64_t runtime_file_open(const char *guest_path, int flags, int mode);
/* Closes a descriptor: 0, or -errno. */
int64_t runtime_file_close(int fd);
/* Reads at the descriptor's position: bytes read, or -errno. */
int64_t runtime_file_read(int fd, void *buffer, uint64_t size);
/* Positioned read (file-backed mmap in memory.c): bytes read, or -errno. */
int64_t runtime_file_pread(int fd, void *buffer, uint64_t size, int64_t offset);
/* Seek, for host libraries reading guest files (AvPlayer through FFmpeg custom I/O): the new
 * offset, or -errno. */
int64_t runtime_file_lseek(int fd, int64_t offset, int whence);
/* Mounts the host folder `host` at the guest path `guest` (a mount of the same guest path is
 * replaced); 0. */
int runtime_file_mount(const char *guest, const char *host);
/* Removes the mount of `guest`, if there is one. */
void runtime_file_unmount(const char *guest);
/* The user folder (saves, logs, caches). */
const char *runtime_file_user_dir(void);
/* Guest path -> host path: 0, or a host errno. */
int runtime_file_translate(const char *guest, char *out, size_t size);
/* Cumulative guest reads for the per-frame CSV: nanoseconds, bytes, count. */
void runtime_file_read_stats(uint64_t out[3]);
/* GPU-visible memory for game patches (the TLOU kind-2 buffer pool): direct memory from the top of
 * the direct range, mapped CPU+GPU read/write. Returns the address, or 0 (also before the GPU is
 * up). */
uint64_t runtime_memory_map_gpu_pool(uint64_t size);

/* ---- the loaded game (loader/main.c) ---- */
/* Base and image size of eboot.bin; 0 before it is loaded. */
uint64_t orbis_eboot_base(void);
uint64_t orbis_eboot_size(void);
/* The loaded modules: how many, and module `index` (NULL outside the range). */
int orbis_module_count(void);
Module *orbis_module_get(int index);
/* The title id (CUSAxxxxx), "UNKNOWN" until known. */
const char *orbis_title_id(void);
/* param.sfo USER_DEFINED_PARAM_<index> into *value. Returns 0, or -1 when absent. */
int orbis_app_param(int index, uint32_t *value);
/* The eboot's process parameters (sceProcParam). */
extern void *g_procparam;
/* The host folder mounted as /app0. */
extern const char *g_app0;

/* ---- libkernel shared state (hle/libkernel) ---- */
/* boot.c: this thread's errno (libc and the game reach it through __error()). */
int32_t *kernel_errno(void);
/* boot.c: the symbols the runtime provides before any game code runs (stack guard, heap API). */
void kernel_boot_init(void);
/* file.c: mounts /app0 (the update folder first), and the user folder for saves and temp data. */
void file_configure(const char *app0, const char *update, const char *user);
/* file.c: files opened and read, and paths not found, for the trace report. */
void file_report(void);

/* ---- start-up of the GPU library (gpu_bridge.c) and its fault recovery (fault_recover.c) ---- */
/* Starts the GPU library: registers its kernel event queues (needed with or without graphics),
 * then, unless ORBIS_NO_GPU, the window, Vulkan device, presenter and GPU command processor from
 * the window title, title id, user folder, SDK version (eboot process parameters), param.sfo
 * ATTRIBUTE and app version. STOP (exit 24) when that fails. Returns 0. */
int gpu_start(const char *title, const char *serial, const char *user_dir, uint32_t sdk,
              uint32_t attributes, const char *app_ver);
/* Host address of an import the GPU library provides ("NID#library": GnmDriver, VideoOut,
 * AvPlayer, event queues), or 0. */
uintptr_t gpu_resolve(const char *nid_and_library);
/* Reads ORBIS_DISABLE_OPTIMIZATIONS into runtime_disabled_optimizations, at start-up and again
 * after the game profile may have set it. */
void runtime_read_disabled_optimizations(void);
/* 1 once the GPU library is being started: access violations go to it first. */
extern int gpu_enabled;
/* A jump buffer for orbis_setjmp / orbis_longjmp: every Win64 callee-saved register, xmm6-15,
 * mxcsr and the x87 control word, restored without SEH unwinding. */
typedef unsigned long long orbis_jmp_buf[32];
/* Set by a GPU-library thread around a speculative guest-memory read; the exception handler
 * resumes a faulting read there (orbis_longjmp with 1) instead of failing. */
extern __thread orbis_jmp_buf *runtime_fault_recover;
/* Saves the registers into `buffer`; returns 0, or the value passed to orbis_longjmp. */
__attribute__((returns_twice)) int orbis_setjmp(orbis_jmp_buf buffer);
/* Resumes at the orbis_setjmp that filled `buffer`, which then returns `value` (0 becomes 1). */
__attribute__((noreturn)) void orbis_longjmp(orbis_jmp_buf buffer, int value);

#endif
