// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "orbis_write_log.h"
// spartanport: glue between the C loader and the vendored shadPS4 video core.
#include "orbis_overlay.h"
#include "orbis_png.h"
#include "orbis_settings.h"
#include "orbis_copy.h"
#ifndef _WIN32
#include <sys/resource.h>
#endif
#include "orbis_toggles.h"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <boost/asio/io_context.hpp>
#include "common/polyfill_thread.h"
#include "video_core/renderdoc.h"
#include <cstring>
#include <mutex>
#include <string>
#include <chrono>
#include <thread>
#include <vector>
#include <SDL3/SDL.h>
#include "../orbisgpu.h"
#include "common/elf_info.h"
#include "common/logging/log.h"
#include "core/libraries/kernel/orbis_error.h"
#include "core/libraries/libs.h"
#include "core/memory.h"
#include "core/signals.h"
#include "sdl_window.h"
#include "video_core/renderer_vulkan/movie_bars.h"
#include "video_core/renderer_vulkan/producer_trace.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_runtime.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/amdgpu/label_readback.h"
#include "video_core/amdgpu/resource.h"
#include "video_core/amdgpu/pixel_format.h"

/* The C runtime's guest memory (runtime/memory.c), clock (one clock for guest and GPU timestamps),
 * errno, GPU hooks, and exit report (runtime/gpu_bridge.c: the counters and ISA site report, as on
 * the guest's own exit). */
extern "C" {
int runtime_memory_is_mapped(uintptr_t address, uint64_t size);
int runtime_memory_write_backing(uintptr_t address, const void *data, uint64_t size);
void runtime_memory_read_backing(uintptr_t address, void *dest, uint64_t size);
uint64_t runtime_memory_clamp(uintptr_t address, uint64_t size);
int runtime_memory_region(uintptr_t address, uintptr_t *start, uintptr_t *end, int *mapped);
void runtime_memory_gpu_protect(uintptr_t address, uint64_t size, int read, int write);
typedef void (*RuntimeGpuRange)(uintptr_t address, uint64_t size);
uint64_t runtime_process_time_us(void);
uint64_t runtime_process_time_counter(void);
uint64_t runtime_tsc_frequency(void);
uint64_t runtime_read_tsc(void);
int32_t *kernel_errno(void);
void runtime_memory_set_gpu_hooks(RuntimeGpuRange map, RuntimeGpuRange unmap,
                                  RuntimeGpuRange invalidate);
void runtime_report(void);
}

/* The game window (made on the window thread). */
Frontend::WindowSDL *g_window = nullptr;

/* The vendored libraries' registration (their own sources). */
namespace Libraries::GnmDriver
{
void RegisterLib(Core::Loader::SymbolsResolver *sym);
}
namespace Libraries::AvPlayer
{
void RegisterLib(Core::Loader::SymbolsResolver *sym);
}
namespace Libraries::VideoOut
{
void RegisterLib(Core::Loader::SymbolsResolver *sym);
}
namespace Libraries::Kernel
{
void RegisterEventQueue(Core::Loader::SymbolsResolver *sym);
}

namespace
{
/* A symbol the vendored libraries register, by NID. */
struct Symbol {
    std::string nid, library, module;
    u64 address;
};
/* The registered symbols, and the game's SDK version. */
std::vector<Symbol> g_symbols;
u32 g_sdk_version;
} // namespace

namespace Core::Loader
{
/* Keeps a symbol a vendored library registers (orbisgpu_resolve finds it). */
void SymbolsResolver::AddSymbol(const char *nid, const char *library, const char *module,
                                SymbolType, u64 address)
{
    g_symbols.push_back({nid, library, module, address});
}
} // namespace Core::Loader

namespace Core
{
/* ElfInfo's fields are private to Core::Emulator; the port fills them here. */
class Emulator
{
  public:
    /* The game's serial, title, version, SDK version and PSF attributes. */
    static void FillElfInfo(const OrbisGpuConfig &config)
    {
        auto &info = Common::ElfInfo::Instance();
        info.initialized = true;
        info.game_serial = config.serial ? config.serial : "UNKNOWN";
        info.title = config.title ? config.title : "";
        info.app_ver = config.app_ver ? config.app_ver : "01.00";
        info.sdk_ver = config.sdk_version;
        info.psf_attributes.raw = config.psf_attributes;
    }
};

/* Installs the runtime's GPU hooks (existing guest mappings are replayed by the runtime when they
 * are installed): a mapping registers, maps and imports the memory (orbisport: ORBIS_ONION_HOST),
 * an unmapping unmaps it, an invalidation invalidates it. */
void MemoryManager::SetRasterizer(Vulkan::Rasterizer *rasterizer_)
{
    rasterizer = rasterizer_;
    runtime_memory_set_gpu_hooks(
        [](uintptr_t address, uint64_t size) {
            auto *r = Memory::Instance()->GetRasterizer();
            r->RegisterMemory(address, size);
            r->MapMemory(address, size);
            r->ImportHostMemory(address, size);
        },
        [](uintptr_t address, uint64_t size) {
            Memory::Instance()->GetRasterizer()->UnmapMemory(address, size);
        },
        [](uintptr_t address, uint64_t size) {
            Memory::Instance()->GetRasterizer()->InvalidateMemory(address, size);
        });
}
/* The CPU wrote guest memory outside page tracking. */
void MemoryManager::InvalidateMemory(VAddr address, u64 size)
{
    if (rasterizer)
        rasterizer->InvalidateMemory(address, size);
}
/* The range's size clamped to its mapping. */
u64 MemoryManager::ClampRangeSize(VAddr virtual_addr, u64 size)
{
    return runtime_memory_clamp(virtual_addr, size);
}
/* Copies guest memory region by region, unmapped parts as zeros; orbisport: never trips read
 * tracking (precise readbacks), see runtime_memory_read_backing. */
static void CopySparseSerial(VAddr source, u8 *dest, u64 size)
{
    while (size) {
        uintptr_t start = 0, end = 0;
        int mapped = 0;
        if (!runtime_memory_region(source, &start, &end, &mapped)) {
            end = source + size;
        }
        const u64 n = std::min<u64>(size, end - source);
        if (mapped)
            runtime_memory_read_backing(source, dest, n);
        else
            std::memset(dest, 0, n);
        source += n;
        dest += n;
        size -= n;
    }
}
/* Copies guest memory (unmapped parts as zeros); spartanport: large uploads (streaming, 2 MiB and
 * up) are split across the copy threads in 512 KiB pieces. */
void MemoryManager::CopySparseMemory(VAddr source, u8 *dest, u64 size)
{
    constexpr u64 Chunk = 512 * 1024;
    if (size < 4 * Chunk || !OrbisCopy::Enabled()) {
        return CopySparseSerial(source, dest, size);
    }
    OrbisCopy::ParallelFor((size + Chunk - 1) / Chunk, [&](std::size_t i) {
        const u64 offset = i * Chunk;
        CopySparseSerial(source + offset, dest + offset, std::min(Chunk, size - offset));
    });
}
/* Writes guest memory past page protection (logged for ORBIS_WRITE_LOG, traced for
 * ORBIS_GUEST_WRITE_TRACE with the caller's PathScope path). The write skipped page tracking, so
 * textures over it must reload (#138); ponytail: fence and label writes (<= 8 bytes) never hold
 * texels, so they are left out (every one would send all texture bindings through the locked
 * path). */
bool MemoryManager::TryWriteBacking(void *address, const void *data, u64 size)
{
    OrbisWriteLog::Note(reinterpret_cast<uintptr_t>(address), data, size, OrbisWriteLog::Backing);
    OrbisWriteLog::Trace(reinterpret_cast<uintptr_t>(address), data, size,
                         __builtin_return_address(0));
    const bool written =
        runtime_memory_write_backing(reinterpret_cast<uintptr_t>(address), data, size) != 0;
    if (written && rasterizer && size > 8) {
        rasterizer->GetTextureCache().NoteBackingWrite(reinterpret_cast<VAddr>(address), size);
    }
    return written;
}
/* Reads mapped guest memory past page protection; false when unmapped. */
bool MemoryManager::TryReadBacking(void *address, void *data, u64 size)
{
    if (!runtime_memory_is_mapped(reinterpret_cast<uintptr_t>(address), size)) {
        return false;
    }
    runtime_memory_read_backing(reinterpret_cast<uintptr_t>(address), data, size);
    return true;
}
/* Sets the GPU protection of a range through the runtime (counted, and timed for the stats). */
void AddressSpace::Protect(VAddr virtual_addr, u64 size, MemoryPermission perms)
{
    OrbisStats::Timer timer{OrbisStats::t_protect};
    const u64 pages = (size + 4095) / 4096;
    OrbisStats::protect_calls.fetch_add(1, std::memory_order_relaxed);
    OrbisStats::protect_pages.fetch_add(pages, std::memory_order_relaxed);
    if (!True(perms & MemoryPermission::Write)) {
        OrbisStats::protect_revoke_calls.fetch_add(1, std::memory_order_relaxed);
        OrbisStats::protect_revoke_pages.fetch_add(pages, std::memory_order_relaxed);
    }
    runtime_memory_gpu_protect(virtual_addr, size, True(perms & MemoryPermission::Read),
                               True(perms & MemoryPermission::Write));
}
/* The guest ranges the GPU may use: 0x10'0000'0000 .. 0xfc'0000'0000. */
boost::icl::interval_set<VAddr> AddressSpace::GetUsableRegions()
{
    boost::icl::interval_set<VAddr> set;
    set += boost::icl::interval<VAddr>::right_open(0x10'0000'0000ULL, 0xfc'0000'0000ULL);
    return set;
}
} // namespace Core

/* Kernel services the vendored libraries call directly. */
namespace Libraries::Kernel
{
/* The TSC frequency (the runtime's clock). */
u64 PS4_SYSV_ABI sceKernelGetTscFrequency()
{
    return runtime_tsc_frequency();
}
/* The TSC. */
u64 PS4_SYSV_ABI sceKernelReadTsc()
{
    return runtime_read_tsc();
}
/* Process time in microseconds. */
u64 PS4_SYSV_ABI sceKernelGetProcessTime()
{
    return runtime_process_time_us();
}
/* The process time counter. */
u64 PS4_SYSV_ABI sceKernelGetProcessTimeCounter()
{
    return runtime_process_time_counter();
}
/* The process time counter's frequency: 1 GHz. */
u64 PS4_SYSV_ABI sceKernelGetProcessTimeCounterFrequency()
{
    return 1'000'000'000;
}
/* A base PS4, not a PS4 Pro. */
s32 PS4_SYSV_ABI sceKernelIsNeoMode()
{
    return 0;
}
/* The game's SDK version. */
s32 PS4_SYSV_ABI sceKernelGetCompiledSdkVersion(s32 *ver)
{
    if (!ver)
        return ORBIS_KERNEL_ERROR_EINVAL;
    *ver = s32(g_sdk_version);
    return ORBIS_OK;
}
/* Sleeps. */
s32 PS4_SYSV_ABI sceKernelUsleep(u32 microseconds)
{
    std::this_thread::sleep_for(std::chrono::microseconds(microseconds));
    return ORBIS_OK;
}
} // namespace Libraries::Kernel

namespace
{
/* SDL video must be driven from one thread: the window lives on its own host thread. */
std::thread g_window_thread;
std::mutex g_window_mutex;
std::condition_variable g_window_cv;
bool g_window_ready;
} // namespace

/* The primary display's refresh rate (at least 60), read once. */
u32 OrbisDisplayRefreshHz()
{
    static const u32 hz = [] {
        const SDL_DisplayMode *mode = SDL_GetCurrentDisplayMode(SDL_GetPrimaryDisplay());
        const u32 rate = mode && mode->refresh_rate > 0 ? u32(mode->refresh_rate + 0.5f) : 60;
        std::printf("GPU: vblank follows the display refresh rate, %u Hz\n", rate);
        return std::max<u32>(rate, 60);
    }();
    return hz;
}

#ifdef ORBIS_PGO_GENERATE
extern "C" void __gcov_dump(void);
extern "C" void __gcov_reset(void);
/* Instrumented build (ORBIS_PGO=generate): the game often ends through _exit (watchdog, guest
 * exit), which skips the profile write at exit. Write every 30 s and reset: the files sum the
 * intervals. */
static void StartProfileWriter()
{
    std::thread([] {
        Common::SetCurrentThreadName("spartanport:pgo");
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(30));
            __gcov_dump();
            __gcov_reset();
            std::printf("PGO: profile written\n");
        }
    }).detach();
}
#endif

/* The window thread: makes the window, says it is ready, pumps its events every 2 ms; when the user
 * closes it, the exit report and the process end. */
static void WindowThread(std::string title, s32 width, s32 height)
{
    Common::SetCurrentThreadName("spartanport:window");
    auto *window = new Frontend::WindowSDL(width, height, title.c_str());
    {
        std::scoped_lock lock{g_window_mutex};
        g_window = window;
        g_window_ready = true;
    }
    g_window_cv.notify_all();
    while (window->PollEvents()) {
        SDL_Delay(2);
    }
    LOG_INFO(Frontend, "Window closed by user");
    runtime_report();
    std::fflush(stdout);
    std::_Exit(0);
}

extern "C" int orbisgpu_init(const OrbisGpuConfig *config)
{
    std::atexit([] { AmdGpu::DumpLabelGatingCrashContext(0, 0); });
    OrbisSettings::Load();
#ifdef ORBIS_PGO_GENERATE
    StartProfileWriter();
#endif
    g_sdk_version = config->sdk_version;
#ifdef _WIN32
    if (config->user_dir && !std::getenv("ORBIS_GPU_USER_DIR"))
        _putenv_s("ORBIS_GPU_USER_DIR", config->user_dir);
#else
    if (config->user_dir)
        setenv("ORBIS_GPU_USER_DIR", config->user_dir, 0);
#endif
    Core::Emulator::FillElfInfo(*config);
    const std::string title =
        std::string(config->title && *config->title ? config->title : "OrbisPort") + " - OrbisPort";
    g_window_thread = std::thread(WindowThread, title, s32(config->width), s32(config->height));
    g_window_thread.detach();
    {
        std::unique_lock lock{g_window_mutex};
        g_window_cv.wait(lock, [] { return g_window_ready; });
    }
    Core::Loader::SymbolsResolver resolver;
    Libraries::GnmDriver::RegisterLib(&resolver);
    Libraries::VideoOut::RegisterLib(&resolver);
    return 0;
}

namespace Libraries::Kernel
{
/* Starts the kernel service thread (below). */
void StartKernelService();
} // namespace Libraries::Kernel
extern "C" void orbisgpu_print_settings(void)
{
    auto &v = OrbisSettings::Get();
    const int fps_limit = v.fps_limit.load();
    std::printf(
        "Settings (orbisport.ini / environment):\n"
        "  upscaler            %s%s\n"
        "  sharpening (RCAS)   %s (%d)\n"
        "  vsync               %s\n"
        "  frame-rate limit    %s\n"
        "  render resolution   %s\n"
        "  engine fps          the game's own (SpartanPort's engine_fps applies to God of War III "
        "only)\n"
        "  async shaders       %s\n"
        "  anisotropy          %s\n"
        "  display mode        %s\n"
        "  FPS overlay         %s\n",
        OrbisSettings::UpscalerName(v.upscaler.load()),
        v.upscaler.load()
            ? (std::string(" (") + OrbisSettings::PresetName(v.preset.load()) + ")").c_str()
            : "",
        v.rcas.load() ? "on" : "off", v.rcas_strength.load(), v.vsync.load() ? "on" : "off",
        fps_limit ? std::to_string(fps_limit).c_str() : "none (display refresh with vsync)",
        v.render_resolution.load() ? std::to_string(v.render_resolution.load()).c_str()
                                   : "the game's own",
        v.async_shaders.load() ? "on" : "off",
        v.anisotropy.load() ? std::to_string(v.anisotropy.load()).c_str() : "the game's own",
        v.display_mode.load() == 0   ? "windowed"
        : v.display_mode.load() == 1 ? "borderless"
                                     : "fullscreen",
        v.show_fps.load() ? "on" : "off");
}

extern "C" void orbisgpu_register_kernel(void)
{
    Libraries::Kernel::StartKernelService();
    Core::Loader::SymbolsResolver resolver;
    Libraries::Kernel::RegisterEventQueue(&resolver);
    Libraries::AvPlayer::RegisterLib(&resolver);
}

extern "C" uintptr_t orbisgpu_resolve(const char *scoped_nid)
{
    const char *hash = std::strchr(scoped_nid, '#');
    const size_t length = hash ? size_t(hash - scoped_nid) : std::strlen(scoped_nid);
    for (const auto &symbol : g_symbols) {
        if (symbol.nid.size() == length && !std::memcmp(symbol.nid.data(), scoped_nid, length)) {
            return uintptr_t(symbol.address);
        }
    }
    return 0;
}

/* Faults on GPU-tracked pages, for orbisgpu_take_fault_counts. */
static std::atomic<uint64_t> s_fault_reads{0}, s_fault_writes{0};

extern "C" void orbisgpu_take_fault_counts(uint64_t *reads, uint64_t *writes)
{
    *reads = s_fault_reads.exchange(0, std::memory_order_relaxed);
    *writes = s_fault_writes.exchange(0, std::memory_order_relaxed);
}

extern "C" int orbisgpu_handle_fault(void *ucontext, void *address)
{
#ifdef _WIN32
    if (ucontext) {
        const auto *record = static_cast<const EXCEPTION_POINTERS *>(ucontext)->ExceptionRecord;
        const bool write = record->NumberParameters >= 1 && record->ExceptionInformation[0] == 1;
        (write ? s_fault_writes : s_fault_reads).fetch_add(1, std::memory_order_relaxed);
    }
    if (ProducerTrace::On() && ucontext) {
        const auto *info = static_cast<const EXCEPTION_POINTERS *>(ucontext);
        ProducerTrace::NoteCpuAccess(reinterpret_cast<uint64_t>(address),
                                     info->ExceptionRecord->NumberParameters >= 1 &&
                                         info->ExceptionRecord->ExceptionInformation[0] == 1);
    }
    if (OrbisWriteLog::TraceEnabled() && ucontext) {
        const auto *info = static_cast<const EXCEPTION_POINTERS *>(ucontext);
        OrbisWriteLog::TraceFault(reinterpret_cast<uintptr_t>(address),
                                  info->ExceptionRecord->NumberParameters >= 1
                                      ? info->ExceptionRecord->ExceptionInformation[0]
                                      : 2,
                                  info->ContextRecord->Rip);
    }
#endif
    return Core::Signals::Instance()->DispatchAccessViolation(ucontext, address) ? 1 : 0;
}

extern "C" unsigned orbisgpu_symbol_count(void)
{
    return unsigned(g_symbols.size());
}

extern "C" unsigned long long orbisgpu_copy_yields(void)
{
    return OrbisCopy::Yields();
}

extern "C" int orbisgpu_take_fault_emulated(void)
{
    return VideoCore::BufferCache::TakeFaultEmulated() ? 1 : 0;
}

extern "C" void orbisgpu_get_slow_fault_page_details(char *out, uint64_t size)
{
    if (!out || size == 0)
        return;
    VideoCore::BufferCache::GetLastSlowFaultPageDetails(out, size);
}

extern "C" uint64_t orbisgpu_get_last_writer_shader(uint64_t addr)
{
    return VideoCore::BufferCache::GetLastWriterShader(addr);
}

extern "C" uint64_t orbisgpu_pm4_draws(void)
{
    return OrbisStats::draws.load(std::memory_order_relaxed);
}

/* The rasterizer, or NULL before the GPU is up. */
static Vulkan::Rasterizer *CurrentRasterizer()
{
    auto *memory = Core::Memory::Instance();
    return memory ? memory->GetRasterizer() : nullptr;
}

/* Unified memory census (ORBIS_UMM_CENSUS=1, producer_trace.h ReadbackCensus). */
extern "C" uint64_t orbisgpu_census_readback(uint64_t addr, uint64_t rip, const char *thread,
                                             double wait_ms)
{
    return ReadbackCensus::NoteReadback(addr, rip, thread, wait_ms);
}

extern "C" int orbisgpu_census_in_large_binding(uint64_t addr)
{
    return ReadbackCensus::InLargeBinding(addr) ? 1 : 0;
}

extern "C" void orbisgpu_census_report(const char *why)
{
    ReadbackCensus::Report(why);
}

/* Unified memory aliasing: a CPU access faulted on another mapping of the same physical page; the
 * GPU tracking of this mapping (`address`) resolves it as its own fault would (no instruction
 * emulation: the faulting instruction belongs to the other address). 1 when handled. */
extern "C" int orbisgpu_alias_fault(uint64_t address, int write)
{
    auto *rasterizer = CurrentRasterizer();
    if (!rasterizer || !address) {
        return 0;
    }
    const bool gpu_side = rasterizer->IsGpuSideThread();
    if (write) {
        return rasterizer->OnWriteFault(address, gpu_side, nullptr) ? 1 : 0;
    }
    return rasterizer->ReadMemory(address, 8, gpu_side) ? 1 : 0;
}

extern "C" int orbisgpu_cpu_wrote(uint64_t address, uint64_t size)
{
    auto *rasterizer = CurrentRasterizer();
    if (!rasterizer || !address || !size || size > (64ull << 20)) {
        return 0;
    }
    return rasterizer->NoteCpuWrite(address, size) ? 1 : 0;
}

extern "C" void orbisgpu_cpu_pin(uint64_t address, uint64_t size, int pin)
{
    if (auto *rasterizer = CurrentRasterizer(); rasterizer && address && size) {
        rasterizer->PinCpuRange(address, size, pin != 0);
    }
}

extern "C" uint64_t orbisgpu_discard_gpu_pages(uint64_t address, uint64_t size)
{
    auto *rasterizer = CurrentRasterizer();
    if (!rasterizer) {
        return 0;
    }
    return rasterizer->GetBufferCache().DiscardGpuPages(address, size);
}

/// orbisport (2026-11-06): ring memory handed back to its heap (TLOU TaggedHeap::FreeTag); its GPU
/// data is dead. Pages are discarded lazily on their first CPU store (BufferCache::MarkRecycled).
extern "C" void orbisgpu_mark_recycled(uint64_t address, uint64_t size)
{
    auto *rasterizer = CurrentRasterizer();
    if (!rasterizer) {
        return;
    }
    rasterizer->GetBufferCache().MarkRecycled(address, size);
}

/* Ring memory taken back into use before its pages were discarded. */
extern "C" void orbisgpu_unmark_recycled(uint64_t address, uint64_t size)
{
    auto *rasterizer = CurrentRasterizer();
    if (!rasterizer) {
        return;
    }
    rasterizer->GetBufferCache().UnmarkRecycled(address, size);
}

/// orbisport (2026-11-07, ORBIS_RECYCLE_DROP_READBACK): every TLOU ring recycle, any discard mode.
extern "C" void orbisgpu_note_guest_recycle(uint64_t address, uint64_t size)
{
    auto *rasterizer = CurrentRasterizer();
    if (!rasterizer) {
        return;
    }
    rasterizer->GetBufferCache().NoteGuestRecycle(address, size);
}

/* Whether ORBIS_RECYCLE_DROP_READBACK drops readbacks into recycled memory. */
extern "C" int orbisgpu_recycle_drop_enabled(void)
{
    return VideoCore::BufferCache::RecycleDropEnabled() ? 1 : 0;
}

extern "C" int orbisgpu_store_beside_gpu(uint64_t addr, uint64_t value, uint32_t size)
{
    auto *rasterizer = CurrentRasterizer();
    if (!rasterizer) {
        return 0;
    }
    return rasterizer->GetBufferCache().StoreBesideGpu(addr, &value, size) ? 1 : 0;
}

/* Vulkan heap usage / budget: out[0..1] device-local, out[2..3] the other heaps (host memory). 0
 * before the GPU is up or without VK_EXT_memory_budget. */
extern "C" int orbisgpu_heap_usage(uint64_t out[4])
{
    auto *rasterizer = CurrentRasterizer();
    if (!rasterizer)
        return 0;
    u64 a, b, c, d;
    if (!rasterizer->GetRuntime().GetInstance().GetHeapUsage(a, b, c, d))
        return 0;
    out[0] = a;
    out[1] = b;
    out[2] = c;
    out[3] = d;
    return 1;
}

/* Unified memory, shadow result: the GPU's write to [dst, dst + size) stays in its buffer (the guest
 * page is not locked, the CPU reads the previous result); at the label the bytes are copied to the
 * guest and then the label is written (Spider-Man exposure, ORBIS_UMM_SHADOW). */
extern "C" void orbisgpu_register_shadow_readback(uint64_t label_addr, uint64_t seq, uint64_t dst,
                                                  uint64_t size)
{
    if (auto *rasterizer = CurrentRasterizer()) {
        rasterizer->GetBufferCache().AddShadowRange(dst, size);
    }
    AmdGpu::GetLabelReadbackTable().Register(label_addr, seq, dst, size,
                                             AmdGpu::LabelReadbackKind::Shadow, nullptr);
}

/* A linear buffer read back once the label reaches `seq` (Spider-Man). */
extern "C" void orbisgpu_register_label_readback(uint64_t label_addr, uint64_t seq, uint64_t dst,
                                                 uint64_t size)
{
    AmdGpu::GetLabelReadbackTable().Register(label_addr, seq, dst, size,
                                             AmdGpu::LabelReadbackKind::LinearBuffer, nullptr);
}

/* A texture (its T#) read back once the label reaches `seq`; returns its size. */
extern "C" uint64_t orbisgpu_register_texture_label_readback(uint64_t label_addr, uint64_t seq,
                                                             uint64_t dst, const uint32_t *t_sharp)
{
    if (!t_sharp)
        return 0;
    AmdGpu::Image img;
    std::memcpy(&img, t_sharp, sizeof(img));
    const uint32_t height = img.height + 1;
    const uint32_t pitch = img.Pitch();
    const uint32_t bpe = AmdGpu::NumBitsPerElement(img.GetDataFmt()) / 8;
    const uint64_t size = (uint64_t)pitch * height * bpe;

    AmdGpu::GetLabelReadbackTable().Register(label_addr, seq, dst, size,
                                             AmdGpu::LabelReadbackKind::Texture, t_sharp);
    return size;
}

extern "C" void orbisgpu_label_gating_dump_context(uint64_t check_addr, uint64_t check_size)
{
    AmdGpu::DumpLabelGatingCrashContext(check_addr, check_size);
}

/* Compute dispatches seen so far. */
extern "C" uint64_t orbisgpu_pm4_dispatches(void)
{
    return OrbisStats::dispatches.load(std::memory_order_relaxed);
}

namespace Libraries::Kernel
{
/* The kernel service thread runs boost::asio timers for equeue timer events: requests and the
 * thread. */
boost::asio::io_context io_context;
static std::mutex m_asio_req;
static std::condition_variable_any cv_asio_req;
static std::atomic<u32> asio_requests;
static std::jthread service_thread;

/* Wakes the service thread to run the timers. */
void KernelSignalRequest()
{
    std::unique_lock lock{m_asio_req};
    ++asio_requests;
    cv_asio_req.notify_one();
}

/* Runs the timers whenever a request comes, until stopped. */
static void KernelServiceThread(std::stop_token stoken)
{
    Common::SetCurrentThreadName("spartanport:kernel_service");
    while (!stoken.stop_requested()) {
        {
            std::unique_lock lock{m_asio_req};
            cv_asio_req.wait(lock, stoken, [] { return asio_requests != 0; });
        }
        if (stoken.stop_requested())
            break;
        io_context.run();
        io_context.restart();
        asio_requests = 0;
    }
}

void StartKernelService()
{
    service_thread = std::jthread{KernelServiceThread};
}

/* errno for the vendored libraries: the runtime's. */
int *PS4_SYSV_ABI __Error()
{
    return kernel_errno();
}
} // namespace Libraries::Kernel

extern "C" int orbisgpu_vibration_percent(void)
{
    return OrbisSettings::Get().vibration.load(std::memory_order_relaxed);
}

extern "C" void orbisgpu_movie_picture(void)
{
    Vulkan::MovieBars::Cutscenes().NotePicture(Vulkan::MovieBars::NowMs());
}

extern "C" int orbisgpu_mouse_prompt_distance(void)
{
    return OrbisSettings::Get().mouse_prompt_distance.load(std::memory_order_relaxed);
}

extern "C" int orbisgpu_mouse_aim_style(void)
{
    return OrbisSettings::Get().mouse_aim_style.load(std::memory_order_relaxed);
}

extern "C" int orbisgpu_mouse_aim_sensitivity(void)
{
    return OrbisSettings::Get().mouse_aim_sensitivity.load(std::memory_order_relaxed);
}

extern "C" void orbisgpu_mouse_pause_key(void)
{
    Frontend::ToggleMousePause();
}

extern "C" int orbisgpu_overlay_captures_input(void)
{
    return OrbisOverlay::CapturesInput() ? 1 : 0;
}

extern "C" void orbisgpu_engine_fps_cycle(void)
{
    OrbisOverlay::CycleEngineFps();
}

extern "C" int orbisgpu_text_input_begin(const char *initial, const char *prompt)
{
    if (!g_window)
        return 0;
    g_window->BeginTextInput(initial ? initial : "", prompt ? prompt : "Text");
    return 1;
}

/* Shows the save list chooser; the pictures are decoded here, on the game's thread, before
 * the list is shown. */
extern "C" int orbisgpu_choice_begin(const char *title, const char *const *items,
                                     const char *const *images, int count, int focus)
{
    if (!g_window || count <= 0)
        return 0;
    std::vector<OrbisPng::Image> pictures(count);
    for (int i = 0; images && i < count; ++i) {
        if (images[i] && !OrbisPng::LoadRgba(images[i], pictures[i])) {
            LOG_WARNING(Lib_SaveDataDialog, "save list: no picture from {}", images[i]);
        }
    }
    OrbisOverlay::BeginChoice(title ? title : "", std::vector<std::string>(items, items + count),
                              std::move(pictures), focus);
    return 1;
}

/* The list's answer (-1 while it is up). */
extern "C" int orbisgpu_choice_poll(void)
{
    return OrbisOverlay::PollChoice();
}

/* Asks the overwrite question with the new save's preview (or `unavailable` under the caption
 * when there is none). */
extern "C" int orbisgpu_choice_confirm(const char *title, const char *const *items, int count,
                                       int focus, const unsigned char *png, uint64_t size,
                                       const char *caption, const char *unavailable)
{
    if (!g_window || !items || count <= 0)
        return 0;
    OrbisPng::Image preview;
    std::string label = caption ? caption : "";
    if (!png || !size || size > 4u * 1024u * 1024u || !OrbisPng::DecodeRgba(png, size, preview)) {
        label += "\n";
        label += unavailable ? unavailable : "";
    }
    OrbisOverlay::BeginChoice(title ? title : "", std::vector<std::string>(items, items + count),
                              std::vector<OrbisPng::Image>(count), focus, label,
                              std::move(preview));
    return 1;
}

/* The text so far into `out`; the state (0 typing, 1 confirmed, 2 cancelled). */
extern "C" int orbisgpu_text_input_poll(char *out, uint64_t size)
{
    if (!g_window)
        return 2;
    std::string text;
    const int state = g_window->PollTextInput(text);
    if (size) {
        const size_t n = std::min<size_t>(text.size(), size - 1);
        std::memcpy(out, text.data(), n);
        out[n] = 0;
    }
    return state;
}
