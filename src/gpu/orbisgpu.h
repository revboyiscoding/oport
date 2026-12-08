// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* C interface of the GPU library (gpu/): shadPS4's Liverpool/Vulkan video core,
 * GnmDriver, VideoOut and kernel event queues, adapted to the native loader. */
#ifndef ORBISGPU_H
#define ORBISGPU_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    const char *title;       /* window title */
    const char *serial;      /* CUSA id, names the pipeline cache */
    const char *user_dir;    /* pipeline cache/logs directory */
    uint32_t sdk_version;    /* from the eboot's procparam */
    uint32_t psf_attributes; /* param.sfo ATTRIBUTE */
    int32_t width, height;   /* initial window size */
    const char *app_ver;     /* param.sfo APP_VER */
} OrbisGpuConfig;
/* Registers kernel event queues (needed with or without graphics). */
void orbisgpu_register_kernel(void);
/* orbisport: prints the effective settings (call after orbisgpu_init). */
void orbisgpu_print_settings(void);
/* Creates window, Vulkan device, presenter and GPU command processor. */
int orbisgpu_init(const OrbisGpuConfig *config);
/* Function for an imported NID ("NID#lib#mod"), or 0 when the GPU library does not provide it. */
uintptr_t orbisgpu_resolve(const char *scoped_nid);
/* Called first by the loader's SIGSEGV handler: 1 when a GPU page-tracking fault was handled. */
int orbisgpu_handle_fault(void *ucontext, void *address);
/* Unified memory aliasing: resolves a CPU fault for another mapping (`address`) of the faulting
 * physical page, without instruction emulation. 1 when handled. */
int orbisgpu_alias_fault(uint64_t address, int write);
/* Unified memory census (ORBIS_UMM_CENSUS=1): a CPU read waited `wait_ms` for `addr`; returns the
 * block's last GPU writer (shader hash in the low 32 bits, kind 'C' / 'D' / 'X' above, 0: none). */
uint64_t orbisgpu_census_readback(uint64_t addr, uint64_t rip, const char *thread, double wait_ms);
/* 1 when `addr` is inside a GPU binding of 128 MiB or more (census only). */
int orbisgpu_census_in_large_binding(uint64_t addr);
/* Prints the readback attribution table. */
void orbisgpu_census_report(const char *why);
/* ORBIS_WRITE_LOG=1: prints the logged GPU-side writes to guest memory near the fault. */
void orbisgpu_dump_guest_writes(void *ucontext);
/* ORBIS_GUEST_WRITE_TRACE=1: on a guest fault, which emulator path last wrote GPU data where the bad
 * pointer was loaded from (Windows: EXCEPTION_POINTERS*). No-op when off. */
void orbisgpu_dump_gpu_write_trace(void *exception_pointers);
/* ORBIS_GUEST_WRITE_TRACE: a TLOU ring recycle (FreeTag freed the range). */
void orbisgpu_trace_ring_recycle(uint64_t address, uint64_t size, uint64_t tag);
int orbisgpu_gpu_write_trace_enabled(void);
/* Captures diagnostic details of the page behind the last slow fault (GPU ranges, sharing, writer). */
void orbisgpu_get_slow_fault_page_details(char *out, uint64_t size);
/* ORBIS_READ_FAULT_SITES=1: shader hash that last wrote this page */
uint64_t orbisgpu_get_last_writer_shader(uint64_t addr);
/* 1 (once) if the calling thread's last write fault was handled by store emulation. */
int orbisgpu_take_fault_emulated(void);
/* 1 if the page had a beside-store or emulated store in the last ms milliseconds. */
int orbisgpu_page_recent_beside(uint64_t page, uint32_t ms);
/* CPU write signals (runtime/cpu_signals.h): the game wrote, or is about to write,
 * [address, address + size): marked CPU-modified without a fault (uploaded at its next GPU use).
 * 1 when something needed marking. Game threads. */
int orbisgpu_cpu_wrote(uint64_t address, uint64_t size);
/* CPU write signals: pins (1) or unpins (0) [address, address + size): never write-protected, so the
 * game's writes there are seen only through orbisgpu_cpu_wrote. */
void orbisgpu_cpu_pin(uint64_t address, uint64_t size, int pin);
/* Faults on GPU-tracked pages since the last call (CPU reads and writes; reset by the call). */
void orbisgpu_take_fault_counts(uint64_t *reads, uint64_t *writes);
/* Keyboard text entry through the game window (IME dialog). begin returns 0 when
 * no window exists; poll returns 0 typing, 1 confirmed, 2 cancelled (UTF-8 text). */
int orbisgpu_text_input_begin(const char *initial_utf8, const char *prompt_utf8);
int orbisgpu_text_input_poll(char *out_utf8, uint64_t size);
/* A list for the player to choose from, drawn over the game (save list). images: a PNG path per
 * item drawn beside it (NULL array or entry: none). begin: 0 when no window exists.
 * poll: -1 while open, -2 cancelled, else the chosen index. */
int orbisgpu_choice_begin(const char *title, const char *const *items, const char *const *images,
                          int count, int focus);
int orbisgpu_choice_poll(void);
/* Confirmation with a separate preview of the new save; PNG data is decoded before returning. */
int orbisgpu_choice_confirm(const char *title, const char *const *items, int count, int focus,
                            const unsigned char *png, uint64_t size, const char *caption,
                            const char *unavailable);
/* 1 while the overlay captures UI input (e.g. dialogs or trophy view): pad input is held neutral. */
int orbisgpu_overlay_captures_input(void);
/* Controller vibration strength from settings, 0 (off) to 100 (the game's own). */
int orbisgpu_vibration_percent(void);
/* R3 + L1 + R1 (pad) or F9: the next engine frame rate (60, 100, 120, 144, 180, 240), applied live. */
void orbisgpu_engine_fps_cycle(void);
/* The video decoder handed the game a picture: a cutscene is on screen (the presenter draws
 * black bars outside its 16:9 picture when the render resolution is not 16:9). */
void orbisgpu_movie_picture(void);
/* Mouse movement in px that counts as one step of a stick prompt, from settings. */
int orbisgpu_mouse_prompt_distance(void);
/* The pause key (touchpad right) was pressed: it lets go of the mouse lock, or takes it back. */
void orbisgpu_mouse_pause_key(void);
/* L2 aim with the mouse, from settings: 0 relative (follows movement), 1 absolute. */
int orbisgpu_mouse_aim_style(void);
/* L2 aim sensitivity in percent (10 to 200), from settings. */
int orbisgpu_mouse_aim_sensitivity(void);
/* Number of symbols registered by the vendored libraries (diagnostics). */
unsigned orbisgpu_symbol_count(void);
/* Yields of threads waiting for guest memory copies (CPU report, #209). */
unsigned long long orbisgpu_copy_yields(void);
/* PM4 draw and dispatch packet counters (for passive tracer cross-check). */
uint64_t orbisgpu_pm4_draws(void);
uint64_t orbisgpu_pm4_dispatches(void);
/* Phase 3 ring discard: the game allocated [address, address + size) anew; GPU-modified whole
 * pages in it are handed to the CPU without a download. Any thread. Returns pages discarded. */
uint64_t orbisgpu_discard_gpu_pages(uint64_t address, uint64_t size);
/* TLOU ring recycle (games/tlou): ring memory handed back to its heap; its GPU data is dead and its
 * pages are discarded lazily on their first CPU store. unmark: taken back into use before that. */
void orbisgpu_mark_recycled(uint64_t address, uint64_t size);
void orbisgpu_unmark_recycled(uint64_t address, uint64_t size);
/* ORBIS_RECYCLE_DROP_READBACK: every TLOU ring recycle, any discard mode; enabled: whether readbacks
 * into recycled memory are dropped. */
void orbisgpu_note_guest_recycle(uint64_t address, uint64_t size);
int orbisgpu_recycle_drop_enabled(void);
/* CPU stores beside GPU data skip the readback (ORBIS_STORE_BESIDE_GPU). Returns 1 on success, 0 on failure. */
int orbisgpu_store_beside_gpu(uint64_t addr, uint64_t value, uint32_t size);
/* Unified memory shadow result (ORBIS_UMM_SHADOW): the GPU's write to [dst, dst + size) stays in its
 * buffer; at the label the bytes are copied to guest memory, then the label is written. */
void orbisgpu_register_shadow_readback(uint64_t label_addr, uint64_t seq, uint64_t dst,
                                       uint64_t size);
/* Register a GPU-to-CPU readback gated on a completion label (ORBIS_LABEL_GATED_READBACKS=1). */
void orbisgpu_register_label_readback(uint64_t label_addr, uint64_t seq, uint64_t dst,
                                      uint64_t size);
/* Register a texture GPU-to-CPU readback gated on a completion label (ORBIS_LABEL_GATED_READBACKS=1).
 * Returns decoded size (pitch * height * bpe) in bytes, or 0 on error. */
uint64_t orbisgpu_register_texture_label_readback(uint64_t label_addr, uint64_t seq, uint64_t dst,
                                                  const uint32_t *t_sharp);
/* Dump label-gating crash context and check for overlap against [check_addr, check_addr + check_size). */
void orbisgpu_label_gating_dump_context(uint64_t check_addr, uint64_t check_size);
/* Freeze report: every mapped compute queue's last doorbell offset (work handed over) against its
 * read offset (work consumed). Equal: OrbisPort ran all it was given. */
void orbisgpu_report_compute_queues(void);
/* Trophy notice at the top-right of the game window (any thread). title: the trophy's name,
 * detail: its description (null or empty: none), png: its icon (PNG bytes; null: a drawn medal). */
void orbisgpu_toast_trophy(const char *title, const char *detail, const unsigned char *png,
                           uint64_t png_size);
void orbisgpu_toast_icon(const char *text, const unsigned char *png, uint64_t png_size);
void orbisgpu_toast(const char *text);
/* The in-game trophy list (F8 / R3+R2) and the notice labels, handed over once by the runtime.
 * labels: texts of the window and of the notice (null or empty: English). items: the trophies in
 * the order of the list (their strings and png stay valid). unlocked: four 32-bit words, bit
 * id % 32 of word id / 32 set for an unlocked trophy, read live. */
typedef struct {
    const char *heading, *notice, *status_unlocked, *status_locked;
    const char *filter_all, *filter_unlocked, *filter_locked;
    const char *counter; /* "{} of {} unlocked" */
    const char *hint;    /* the keys */
} OrbisGpuTrophyLabels;
typedef struct {
    int id;
    const char *name, *detail;
    const unsigned char *png;
    uint64_t png_size;
} OrbisGpuTrophyInfo;
void orbisgpu_trophy_setup(const OrbisGpuTrophyLabels *labels, const OrbisGpuTrophyInfo *items,
                           int count, const volatile uint32_t *unlocked);
#ifdef __cplusplus
}
#endif
#endif
