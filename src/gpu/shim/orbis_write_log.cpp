// SPDX-License-Identifier: GPL-2.0-or-later
#include "orbis_write_log.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#include <windows.h>
#undef near
#else
#include <ucontext.h>
#include <unistd.h>
#endif
#include <x86intrin.h>

namespace OrbisWriteLog
{
namespace
{
/// A logged guest write: address, size, its first qword, TSC, source and thread.
struct Entry {
    std::uint64_t address, size, first, tsc;
    std::uint32_t source, tid;
};
/// The write ring (1 Mi entries).
constexpr std::size_t Size = 1 << 20;
std::array<Entry, Size> ring;
std::atomic<std::uint64_t> head{0};
/// Writes that contained the suspicious qword (Pattern), with the exact address.
std::array<Entry, 256> hits;
std::atomic<std::uint64_t> hits_head{0};
/// The qword the investigated crash read.
constexpr std::uint64_t Pattern = 0x0000005300000000ull;

/// Appends to a ring.
void Push(std::array<Entry, Size> &r, std::atomic<std::uint64_t> &h, const Entry &e)
{
    r[h.fetch_add(1, std::memory_order_relaxed) % r.size()] = e;
}
} // namespace

void Record(std::uint64_t address, const void *data, std::uint64_t size, Source source);

/// ORBIS_WRITE_LOG: 0 off, 1 the writes made, 2 the writes intended. Read once.
int Mode()
{
    static const int mode = [] {
        const char *env = std::getenv("ORBIS_WRITE_LOG");
        return env ? std::atoi(env) : 0;
    }();
    return mode;
}

/// Whether the writes made are logged (mode 1).
bool Enabled()
{
    return Mode() == 1;
}

/// An intended write (logged in mode 2).
void NoteIntent(std::uint64_t address, const void *data, std::uint64_t size, Source source)
{
    if (Mode() == 2) {
        Record(address, data, size, source);
    }
}

/// A write made (logged in mode 1).
void Note(std::uint64_t address, const void *data, std::uint64_t size, Source source)
{
    if (Enabled()) {
        Record(address, data, size, source);
    }
}

/// Logs a write; a small one (up to 64 bytes) is also scanned for the pattern at every aligned
/// qword. Downloads of megabytes are not scanned: that delays them enough to hide the race this log
/// is for.
void Record(std::uint64_t address, const void *data, std::uint64_t size, Source source)
{
    static thread_local const std::uint32_t tid = static_cast<std::uint32_t>(gettid());
    Entry e{address, size, 0, __rdtsc(), source, tid};
    std::memcpy(&e.first, data, size < 8 ? size : 8);
    Push(ring, head, e);
    if (size > 64) {
        return;
    }
    const auto *bytes = static_cast<const unsigned char *>(data);
    for (std::uint64_t at = (8 - (address & 7)) & 7; at + 8 <= size; at += 8) {
        std::uint64_t v;
        std::memcpy(&v, bytes + at, 8);
        if (v == Pattern) {
            Entry hit = e;
            hit.address = address + at;
            hit.first = v;
            hits[hits_head.fetch_add(1, std::memory_order_relaxed) % hits.size()] = hit;
        }
    }
}
} // namespace OrbisWriteLog

namespace OrbisWriteLog
{
namespace
{
/// The general registers of a fault context (EXCEPTION_POINTERS on Windows, as the loader passes
/// it, see signal_context.cpp; a ucontext elsewhere), in RegisterNames order.
void ReadRegisters(const void *context, std::uint64_t regs[16])
{
#ifdef _WIN32
    const CONTEXT *c = static_cast<const EXCEPTION_POINTERS *>(context)->ContextRecord;
    const std::uint64_t values[16] = {c->Rax, c->Rbx, c->Rcx, c->Rdx, c->Rsi, c->Rdi,
                                      c->Rbp, c->Rsp, c->R8,  c->R9,  c->R10, c->R11,
                                      c->R12, c->R13, c->R14, c->R15};
#else
    const auto *g = static_cast<const ucontext_t *>(context)->uc_mcontext.gregs;
    const std::uint64_t values[16] = {
        std::uint64_t(g[REG_RAX]), std::uint64_t(g[REG_RBX]), std::uint64_t(g[REG_RCX]),
        std::uint64_t(g[REG_RDX]), std::uint64_t(g[REG_RSI]), std::uint64_t(g[REG_RDI]),
        std::uint64_t(g[REG_RBP]), std::uint64_t(g[REG_RSP]), std::uint64_t(g[REG_R8]),
        std::uint64_t(g[REG_R9]),  std::uint64_t(g[REG_R10]), std::uint64_t(g[REG_R11]),
        std::uint64_t(g[REG_R12]), std::uint64_t(g[REG_R13]), std::uint64_t(g[REG_R14]),
        std::uint64_t(g[REG_R15])};
#endif
    std::memcpy(regs, values, sizeof(values));
}
/// The register names, in ReadRegisters order.
const char *const RegisterNames[16] = {"rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
                                       "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15"};

/// The registers the guest-write dump shows: rax, rbx, rcx, rdx, rsi, rdi, r14, r15.
constexpr int kWriteLogRegisters[8] = {0, 1, 2, 3, 4, 5, 14, 15};

/// The names of the write sources (Source).
const char *const SourceNames[] = {"backing",       "WriteData",           "fence",
                                   "EOP (decoded)", "WriteData (decoded)", "EOS (decoded)"};

/// Prints a guest-write log entry.
void PrintWrite(const Entry &e, const char *what, std::uint64_t now)
{
    std::fprintf(stderr,
                 "Write log: %s %s %#llx +%llu first %#llx tid %u, %.3f s before the fault\n", what,
                 e.source < 6 ? SourceNames[e.source] : "?", (unsigned long long)e.address,
                 (unsigned long long)e.size, (unsigned long long)e.first, e.tid,
                 double(now - e.tsc) / 3.0e9);
}

/// Prints the newest ring entries `match` accepts, at most `limit`.
template <typename F> void PrintNewest(int limit, const char *what, std::uint64_t now, F &&match)
{
    const std::uint64_t n = head.load();
    int shown = 0;
    for (std::uint64_t i = n; i-- > (n > Size ? n - Size : 0) && shown < limit;) {
        const Entry &e = ring[i % Size];
        if (match(e)) {
            PrintWrite(e, what, now);
            ++shown;
        }
    }
}
} // namespace
} // namespace OrbisWriteLog

/// ORBIS_WRITE_LOG: at a guest fault, the registers, the pattern hits, the block the guest read
/// (rax, -0x30..+0x60) with the logged writes into it, the writes whose first qword holds 0x53 in
/// either half, and the writes within 4 KiB of any shown register.
extern "C" void orbisgpu_dump_guest_writes(void *ucontext)
{
    using namespace OrbisWriteLog;
    if (Mode() == 0) {
        return;
    }
    std::uint64_t all[16];
    ReadRegisters(ucontext, all);
    std::uint64_t regs[8];
    for (int i = 0; i < 8; ++i) {
        regs[i] = all[kWriteLogRegisters[i]];
        std::fprintf(stderr, "Write log: %s=%#llx\n", RegisterNames[kWriteLogRegisters[i]],
                     (unsigned long long)regs[i]);
    }
    const std::uint64_t now = __rdtsc();
    const std::uint64_t nh = hits_head.load();
    for (std::uint64_t i = nh > hits.size() ? nh - hits.size() : 0; i < nh; ++i) {
        PrintWrite(hits[i % hits.size()], "pattern", now);
    }
    const std::uint64_t block = regs[0];
    for (std::uint64_t at = block - 0x30; at < block + 0x60; at += 8) {
        std::uint64_t value = 0;
        std::memcpy(&value, reinterpret_cast<const void *>(at), 8);
        std::fprintf(stderr, "Write log: [%#llx] = %#llx\n", (unsigned long long)at,
                     (unsigned long long)value);
    }
    PrintNewest(200, "in block", now, [&](const Entry &e) {
        return e.address + e.size > block - 0x30 && e.address < block + 0x60;
    });
    PrintNewest(40, "value 0x53", now, [](const Entry &e) {
        return (e.first & 0xffffffffull) == 0x53 || (e.first >> 32) == 0x53;
    });
    PrintNewest(64, "near", now, [&](const Entry &e) {
        bool near = false;
        for (const auto r : regs) {
            near |= r + 0x1000 > e.address && r < e.address + e.size + 0x1000;
        }
        return near;
    });
    std::fprintf(stderr, "Write log: %llu writes logged\n", (unsigned long long)head.load());
}

// ---------------------------------------------------------------------------------------------
// ORBIS_GUEST_WRITE_TRACE (orbisport 2026-11-07): see the header.

/// Guest memory queries of the C runtime (runtime/memory.c).
extern "C" {
int runtime_memory_is_mapped(uintptr_t address, uint64_t size);
void runtime_memory_read_backing(uintptr_t address, void *dest, uint64_t size);
}

namespace OrbisWriteLog
{
namespace
{
/// A traced write, recycle or guest fault.
struct TraceEntry {
    std::uint64_t address;
    std::uint64_t
        first; ///< first qword written (RingRecycle: the FreeTag tag; GuestFault: the kind)
    std::uint64_t tick;   ///< GPU tick of the data, when the path knows it (0 otherwise)
    std::int64_t ns;      ///< steady clock
    std::uint64_t caller; ///< return address of TryWriteBacking (GuestFault: the guest rip)
    std::uint32_t size;
    std::uint32_t tid;
    std::uint8_t path, outer;
};
/// The trace ring: ~96 MiB, allocated only when on.
constexpr std::uint64_t TraceSize = 1ull << 21;
TraceEntry *trace_ring = nullptr;
std::atomic<std::uint64_t> trace_head{0};
/// The calling thread's write path, the path it is nested in, and the GPU tick of its data.
thread_local Path tl_path = Path::Untagged;
thread_local Path tl_outer = Path::Untagged;
thread_local std::uint64_t tl_tick = 0;

/// The name of a write path.
const char *PathName(std::uint8_t p)
{
    static const char *names[] = {"untagged",
                                  "ApplyReadback",
                                  "prefetch readback",
                                  "label-gated readback",
                                  "stale re-download",
                                  "fast readback",
                                  "DownloadMemory",
                                  "fence write-back",
                                  "store beside GPU (game)",
                                  "fault store emu (game)",
                                  "texture readback retire",
                                  "image download at EOP",
                                  "image download sync",
                                  "image download async",
                                  "RING RECYCLE",
                                  "DMA copy (host)",
                                  "GUEST FAULT",
                                  "GPU write recorded (range marked)",
                                  "readback DROPPED (dead, before the recycle)"};
    static_assert(sizeof(names) / sizeof(names[0]) == std::size_t(Path::Count));
    return p < std::size_t(Path::Count) ? names[p] : "?";
}

/// The steady clock in nanoseconds.
std::int64_t NowNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/// The host thread id.
std::uint32_t ThreadId()
{
#ifdef _WIN32
    return static_cast<std::uint32_t>(GetCurrentThreadId());
#else
    return static_cast<std::uint32_t>(gettid());
#endif
}

/// Appends an entry to the trace ring.
void Push(const TraceEntry &e)
{
    trace_ring[trace_head.fetch_add(1, std::memory_order_relaxed) % TraceSize] = e;
}

/// Appends a marker that is not a write (a recycle or a guest fault), now, on this thread.
void PushMarker(Path path, std::uint64_t address, std::uint64_t first, std::uint32_t size,
                std::uint64_t caller)
{
    TraceEntry e{};
    e.address = address;
    e.first = first;
    e.ns = NowNs();
    e.caller = caller;
    e.size = size;
    e.tid = ThreadId();
    e.path = static_cast<std::uint8_t>(path);
    Push(e);
}
} // namespace

bool TraceEnabled()
{
    static const bool on = [] {
        const char *env = std::getenv("ORBIS_GUEST_WRITE_TRACE");
        if (!env || env[0] != '1') {
            return false;
        }
        trace_ring = static_cast<TraceEntry *>(std::calloc(TraceSize, sizeof(TraceEntry)));
        std::printf(
            "GPU write trace: %s (ORBIS_GUEST_WRITE_TRACE=1, %llu entries; dumped on a guest "
            "fault)\n",
            trace_ring ? "on" : "FAILED to allocate", (unsigned long long)TraceSize);
        std::fflush(stdout);
        return trace_ring != nullptr;
    }();
    return on;
}

/// Tags this thread's writes with `path` (and `tick`, else the outer scope's) while it lives; the
/// outer path is kept as `outer`.
PathScope::PathScope(Path path, std::uint64_t tick)
    : prev_path{}, prev_tick{}, active{TraceEnabled()}
{
    if (!active) {
        return;
    }
    prev_path = tl_path;
    prev_tick = tl_tick;
    tl_outer = prev_path;
    tl_path = path;
    tl_tick = tick ? tick : prev_tick;
}

/// Restores the outer path and tick.
PathScope::~PathScope()
{
    if (!active) {
        return;
    }
    tl_path = prev_path;
    tl_tick = prev_tick;
    tl_outer = Path::Untagged;
}

void Trace(std::uint64_t address, const void *data, std::uint64_t size, const void *caller)
{
    if (!TraceEnabled()) {
        return;
    }
    TraceEntry e{};
    e.address = address;
    if (data && size) {
        std::memcpy(&e.first, data, size < 8 ? size : 8);
    }
    e.tick = tl_tick;
    e.ns = NowNs();
    e.caller = reinterpret_cast<std::uint64_t>(caller);
    e.size = static_cast<std::uint32_t>(size > 0xffffffffull ? 0xffffffffull : size);
    e.tid = ThreadId();
    e.path = static_cast<std::uint8_t>(tl_path);
    e.outer = static_cast<std::uint8_t>(tl_outer);
    Push(e);
}

void TraceFault(std::uint64_t address, std::uint64_t kind, std::uint64_t rip)
{
    if (!TraceEnabled()) {
        return;
    }
    PushMarker(Path::GuestFault, address, kind, 1, rip);
}
} // namespace OrbisWriteLog

/// Whether ORBIS_GUEST_WRITE_TRACE is on.
extern "C" int orbisgpu_gpu_write_trace_enabled(void)
{
    return OrbisWriteLog::TraceEnabled() ? 1 : 0;
}

/// A guest ring block was recycled (its FreeTag tag).
extern "C" void orbisgpu_trace_ring_recycle(std::uint64_t address, std::uint64_t size,
                                            std::uint64_t tag)
{
    using namespace OrbisWriteLog;
    if (!TraceEnabled()) {
        return;
    }
    PushMarker(Path::RingRecycle, address, tag, static_cast<std::uint32_t>(size), 0);
}

namespace
{
using OrbisWriteLog::Path;
using OrbisWriteLog::TraceEntry;

/// A canonical x86-64 address.
bool Canonical(std::uint64_t v)
{
    const std::uint64_t top = v >> 47;
    return top == 0 || top == 0x1ffff;
}
/// Whether a 32-bit half looks like a float of ordinary size (|x| ~ 1e-10 .. 1e8) or zero.
bool FloatHalf(std::uint32_t h)
{
    const std::uint32_t exp = (h >> 23) & 0xff;
    return h == 0 || (exp >= 0x60 && exp <= 0x98);
}
/// A register value the game may have used as a pointer although it is GPU data.
bool LooksBad(std::uint64_t v)
{
    if (v == 0 || v == ~0ull) {
        return false;
    }
    if (!Canonical(v)) {
        return true;
    }
    return FloatHalf(std::uint32_t(v)) && FloatHalf(std::uint32_t(v >> 32)) && (v >> 32) != 0 &&
           !runtime_memory_is_mapped(uintptr_t(v), 1);
}

/// The trace dump's view of the ring: now, and the entries [oldest, head).
struct TraceView {
    std::int64_t now;
    std::uint64_t head, oldest;

    /// Entry i of the ring.
    const TraceEntry &At(std::uint64_t i) const
    {
        return OrbisWriteLog::trace_ring[i % OrbisWriteLog::TraceSize];
    }

    /// Prints an entry with its offset from `at`; a write after the block's last recycle
    /// (recycle_ns) is marked.
    void Print(const TraceEntry &e, std::uint64_t at, std::int64_t recycle_ns) const
    {
        const char *when = "";
        if (e.path != std::uint8_t(Path::RingRecycle) && recycle_ns && e.ns > recycle_ns) {
            when = "  <== AFTER THE BLOCK'S LAST RECYCLE";
        }
        char outer[48] = "";
        if (e.outer) {
            std::snprintf(outer, sizeof(outer), " (inside %s)", OrbisWriteLog::PathName(e.outer));
        }
        char site[300] = "";
        const bool fault = e.path == std::uint8_t(Path::GuestFault);
        if (fault) {
            std::snprintf(site, sizeof(site), " guest rip %#llx", (unsigned long long)e.caller);
        }
#ifdef _WIN32
        char modname[260];
        HMODULE mod = nullptr;
        if (!fault && e.caller &&
            GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                   GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCSTR>(e.caller), &mod) &&
            GetModuleFileNameA(mod, modname, sizeof(modname))) {
            const char *base = std::strrchr(modname, '\\');
            std::snprintf(site, sizeof(site), " caller %s+%#llx", base ? base + 1 : modname,
                          (unsigned long long)(e.caller - reinterpret_cast<std::uint64_t>(mod)));
        }
#endif
        const char *sign = at >= e.address ? "" : "-";
        const unsigned long long offset = at >= e.address ? at - e.address : e.address - at;
        if (fault) {
            std::printf(
                "  %9.3f ms before: GUEST FAULT (%s) at %#llx, offset %s%#llx, tid %u%s%s\n",
                double(now - e.ns) * 1e-6,
                e.first == 1   ? "write"
                : e.first == 0 ? "read"
                               : "execute",
                (unsigned long long)e.address, sign, offset, e.tid, site, when);
            return;
        }
        std::printf("  %9.3f ms before: %s%s [%#llx, +%#x) %s offset %s%#llx, tick %llu, tid %u, "
                    "first qword %#llx%s%s\n",
                    double(now - e.ns) * 1e-6, OrbisWriteLog::PathName(e.path), outer,
                    (unsigned long long)e.address, e.size,
                    e.path == std::uint8_t(Path::RingRecycle) ? "block" : "write", sign, offset,
                    (unsigned long long)e.tick, e.tid, (unsigned long long)e.first, site, when);
    }

    /// The time of the newest recycle of the block holding `at` (0: none in the ring).
    std::int64_t LastRecycleNs(std::uint64_t at) const
    {
        for (std::uint64_t i = head; i-- > oldest;) {
            const TraceEntry &e = At(i);
            if (e.path == std::uint8_t(Path::RingRecycle) && e.address <= at &&
                at < e.address + e.size) {
                return e.ns;
            }
        }
        return 0;
    }

    /// Newest first: the recycles (4), guest faults and marks (8) and writes (max_writes) covering
    /// [at, at + len). Returns the time of the newest emulator write covering it (0: none).
    std::int64_t List(std::uint64_t at, std::uint64_t len, int max_writes) const
    {
        const std::int64_t recycle_ns = LastRecycleNs(at);
        std::int64_t newest_write = 0;
        int writes = 0, recycles = 0, faults = 0;
        for (std::uint64_t i = head; i-- > oldest && (writes < max_writes || recycles < 4);) {
            const TraceEntry &e = At(i);
            if (!(e.address < at + len && at < e.address + e.size)) {
                continue;
            }
            if (e.path == std::uint8_t(Path::RingRecycle)) {
                if (recycles++ < 4)
                    Print(e, at, recycle_ns);
            } else if (e.path == std::uint8_t(Path::GuestFault) ||
                       e.path == std::uint8_t(Path::GpuMarked) ||
                       e.path == std::uint8_t(Path::DroppedDead)) {
                if (faults++ < 8)
                    Print(e, at, recycle_ns);
            } else if (writes++ < max_writes) {
                if (!newest_write)
                    newest_write = e.ns;
                Print(e, at, recycle_ns);
            }
        }
        if (!writes) {
            std::printf("  no emulator write covers it in the ring (the stale bytes came another "
                        "way, or earlier than the ring reaches)\n");
        }
        return newest_write;
    }

    /// Oldest first: everything in the 1 MiB block of `at` from 20 ms before `t` to 3 ms after (at
    /// most 120 entries): the order of recycle, game faults and emulator writes around the culprit
    /// write.
    void Timeline(std::uint64_t at, std::int64_t t) const
    {
        const std::uint64_t block = at & ~0xfffffull, block_end = block + 0x100000;
        const std::int64_t recycle_ns = LastRecycleNs(at);
        std::uint64_t first = head;
        for (std::uint64_t i = head; i-- > oldest;) {
            if (At(i).ns < t - 20'000'000ll)
                break;
            first = i;
        }
        int shown = 0;
        std::printf(" Timeline of block %#llx, 20 ms before the newest write to 3 ms after "
                    "(oldest first; offset = %#llx minus the entry's start):\n",
                    (unsigned long long)block, (unsigned long long)at);
        for (std::uint64_t i = first; i < head && shown < 120; ++i) {
            const TraceEntry &e = At(i);
            if (e.ns > t + 3'000'000ll)
                break;
            if (e.address < block_end && block < e.address + e.size) {
                Print(e, at, recycle_ns);
                ++shown;
            }
        }
    }

    /// Per path over the last 5 s: what was writing at all.
    void PrintPathTotals() const
    {
        std::uint64_t counts[std::size_t(Path::Count)] = {}, bytes[std::size_t(Path::Count)] = {};
        for (std::uint64_t i = head; i-- > oldest;) {
            const TraceEntry &e = At(i);
            if (now - e.ns > 5'000'000'000ll)
                break;
            if (e.path < std::size_t(Path::Count)) {
                ++counts[e.path];
                bytes[e.path] += e.size;
            }
        }
        std::printf("Writes in the last 5 s by path:");
        for (std::size_t p = 0; p < std::size_t(Path::Count); ++p) {
            if (counts[p]) {
                std::printf(" %s %llu (%.2f MiB);", OrbisWriteLog::PathName(std::uint8_t(p)),
                            (unsigned long long)counts[p], double(bytes[p]) / 1048576.0);
            }
        }
    }
};

/// The distinct register values that look like GPU data used as a pointer (printed); their count.
int BadPointerCandidates(const std::uint64_t regs[16], std::uint64_t bad[16])
{
    int nbad = 0;
    for (int r = 0; r < 16; ++r) {
        if (!LooksBad(regs[r])) {
            continue;
        }
        bool dup = false;
        for (int k = 0; k < nbad; ++k)
            dup |= bad[k] == regs[r];
        if (!dup) {
            bad[nbad++] = regs[r];
            std::printf("Bad pointer candidate: %s = %#llx\n", OrbisWriteLog::RegisterNames[r],
                        (unsigned long long)regs[r]);
        }
    }
    return nbad;
}

/// Where those values sit in guest memory: 64 KiB around every register that points into mapped
/// guest memory is searched (read without tripping page tracking); at most 16 places (printed).
int FindBadValues(const std::uint64_t regs[16], const std::uint64_t *bad, int nbad,
                  std::uint64_t found[16])
{
    int nfound = 0;
    static std::uint64_t page_buf[4096 / 8];
    for (int r = 0; r < 16 && nbad && nfound < 16; ++r) {
        const std::uint64_t base = regs[r] & ~7ull;
        if (!Canonical(base) || base < 0x10000 || !runtime_memory_is_mapped(uintptr_t(base), 8)) {
            continue;
        }
        const std::uint64_t lo = (base > 0x10000 ? base - 0x10000 : 0) & ~0xfffull;
        const std::uint64_t hi = (base + 0x10000) & ~0xfffull;
        for (std::uint64_t page = lo; page < hi && nfound < 16; page += 4096) {
            if (!runtime_memory_is_mapped(uintptr_t(page), 4096)) {
                continue;
            }
            runtime_memory_read_backing(uintptr_t(page), page_buf, 4096);
            for (int q = 0; q < 512 && nfound < 16; ++q) {
                for (int k = 0; k < nbad; ++k) {
                    if (page_buf[q] != bad[k])
                        continue;
                    const std::uint64_t at = page + std::uint64_t(q) * 8;
                    bool dup = false;
                    for (int f = 0; f < nfound; ++f)
                        dup |= found[f] == at;
                    if (!dup) {
                        found[nfound++] = at;
                        std::printf("Bad value %#llx found at guest %#llx (%s%+lld)\n",
                                    (unsigned long long)bad[k], (unsigned long long)at,
                                    OrbisWriteLog::RegisterNames[r], (long long)(at - regs[r]));
                    }
                }
            }
        }
    }
    return nfound;
}
} // namespace

/// ORBIS_GUEST_WRITE_TRACE: at a guest fault, the trace around the values the game may have used
/// as pointers: for each place they were found, the writes and recycles covering it and, when an
/// emulator write covers it, the timeline of its block (the heap / stack copies the game made of
/// the value have no emulator write); when none was found, the writes near each guest pointer
/// register (rsp excepted); then the totals per path. A fault inside this dump reaches the
/// guest-fault handler again: it dumps once only.
extern "C" void orbisgpu_dump_gpu_write_trace(void *exception_pointers)
{
    using namespace OrbisWriteLog;
    if (!TraceEnabled() || !exception_pointers) {
        return;
    }
    static std::atomic<bool> dumping{false};
    if (dumping.exchange(true)) {
        std::printf("GPU write trace: (fault inside the dump, not dumped again)\n");
        return;
    }
    std::uint64_t regs[16];
    ReadRegisters(exception_pointers, regs);
    TraceView view{NowNs(), trace_head.load(std::memory_order_acquire), 0};
    view.oldest = view.head > TraceSize ? view.head - TraceSize : 0;
    std::printf("\n==== GPU WRITE TRACE (ORBIS_GUEST_WRITE_TRACE) ====\n");
#ifdef _WIN32
    std::printf("Faulting guest rip %#llx (to turn the guest rips below into eboot offsets)\n",
                (unsigned long long)static_cast<const EXCEPTION_POINTERS *>(exception_pointers)
                    ->ContextRecord->Rip);
#endif
    if (view.head > view.oldest) {
        std::printf("GPU write trace: %llu entries recorded, the ring holds the last %.1f s\n",
                    (unsigned long long)view.head,
                    double(view.now - view.At(view.oldest).ns) * 1e-9);
    }
    std::uint64_t bad[16], found[16];
    const int nbad = BadPointerCandidates(regs, bad);
    const int nfound = FindBadValues(regs, bad, nbad, found);
    for (int f = 0; f < nfound; ++f) {
        std::printf("Writes and recycles covering %#llx (newest first):\n",
                    (unsigned long long)found[f]);
        const std::int64_t t = view.List(found[f], 8, 16);
        if (t) {
            view.Timeline(found[f], t);
        }
    }
    if (!nfound) {
        std::printf("Bad value not found near any register; writes near each guest pointer "
                    "register instead:\n");
        for (int r = 0; r < 16; ++r) {
            const std::uint64_t v = regs[r];
            if (r == 7 || !Canonical(v) || v < 0x10000 ||
                !runtime_memory_is_mapped(uintptr_t(v), 1)) {
                continue;
            }
            std::printf(" %s = %#llx, [-0x40, +0x80):\n", RegisterNames[r], (unsigned long long)v);
            view.List(v - 0x40, 0xc0, 6);
        }
    }
    view.PrintPathTotals();
    std::printf("\n==== END GPU WRITE TRACE ====\n");
    std::fflush(stdout);
}
