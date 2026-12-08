// SPDX-License-Identifier: GPL-2.0-or-later
// spartanport: ORBIS_WRITE_LOG=1 — a ring of the writes the GPU emulation makes to guest memory (fences,
// WriteData, buffer and image downloads), dumped when the guest faults: which of them landed
// where the guest's data got corrupted. Diagnostic only.
//
// orbisport 2026-11-07, ORBIS_GUEST_WRITE_TRACE=1 (off by default): the same idea, aimed at the TLOU
// float-pointer crashes (0xa66999 / 0xa734c7 / 0xa6f673: the game reads GPU floats where it had
// just written a pointer). Every write through MemoryManager::TryWriteBacking is recorded with the
// path that made it (PathScope below, set at each call site), the GPU tick it belongs to (when
// known), the time, the thread and the call site. TLOU's ring recycles (FreeTag, observed even with
// the discard off) go into the same ring. On a guest fault the dump finds where the bad value sits
// in guest memory (the qword equal to a garbage register, searched around every register) and
// lists the writes and recycles covering that address, newest first: a GPU write after the
// block's recycle names the culprit path.
#pragma once

#include <cstdint>

namespace OrbisWriteLog
{
enum Source : std::uint32_t {
    Backing,
    WriteData,
    Fence,
    FenceIntent,
    WriteDataIntent,
    EosIntent
};
bool Enabled();
/// ORBIS_WRITE_LOG=1: at the write itself (changes the timing of those writes).
void Note(std::uint64_t address, const void *data, std::uint64_t size, Source source);
/// ORBIS_WRITE_LOG=2: where the GPU command thread decodes a fence or WriteData, off the write
/// path (the address and value it will write later).
void NoteIntent(std::uint64_t address, const void *data, std::uint64_t size, Source source);

// ---- ORBIS_GUEST_WRITE_TRACE ----
enum class Path : std::uint8_t {
    Untagged,         ///< no scope: labels / fences (<= 8 bytes) and anything not tagged
    ApplyReadback,    ///< BufferCache::ApplyReadback, deferred readback applied
    PrefetchReadback, ///< ApplyReadback(prefetch)
    LabelReadback,    ///< ApplyReadback of a label-gated readback
    StaleRedownload,  ///< ApplyReadback found the copy stale and downloaded again (DownloadMemory)
    FastReadback,     ///< BufferCache::TryFastReadback
    DownloadMemory,   ///< BufferCache::DownloadMemory (sync, waits for the GPU)
    FenceWriteback,   ///< BufferCache::ApplyWriteback (ORBIS_FENCE_WRITEBACK)
    StoreBeside,      ///< BufferCache::StoreBesideGpu: a GAME store written beside GPU data
    FaultStoreEmu,    ///< BufferCache::TryEmulateBesideStore: a GAME store, emulated
    TexRetire,        ///< TextureCache::RetireReadbacks (deferred image copy published)
    TexEopDownload,   ///< TextureCache::ProcessDownloadImages (image download at EOP)
    TexDownloadSync,  ///< TextureCache::DownloadImageMemory(sync)
    TexDownloadAsync, ///< TextureCache::DownloadImageMemory deferred op (written later)
    RingRecycle,      ///< not a write: TLOU FreeTag released this range (aux = tag)
    CpDmaCopy,        ///< Rasterizer::CopyBuffer done in host memory (DMA, both sides CPU-only)
    GuestFault,       ///< not a write: a guest access fault entering the GPU layer (first = 1 write
                      ///< / 0 read / 8 execute, caller = guest rip)
    GpuMarked,        ///< not a write: a binding recorded as GPU-written (ObtainBuffer), tick =
                      ///< its submission
    DroppedDead,      ///< not a write: a GPU range left OUT of a readback (written before its
                      ///< block's recycle, ORBIS_RECYCLE_DROP_READBACK); tick = its GPU write
    Count
};
bool TraceEnabled();
/// Tags writes on this thread until destroyed (nests; the outer path is recorded as well).
class PathScope
{
  public:
    explicit PathScope(Path path, std::uint64_t tick = 0);
    ~PathScope();
    PathScope(const PathScope &) = delete;
    PathScope &operator=(const PathScope &) = delete;

  private:
    Path prev_path;
    std::uint64_t prev_tick;
    bool active;
};
/// From MemoryManager::TryWriteBacking (`caller` = its return address).
void Trace(std::uint64_t address, const void *data, std::uint64_t size, const void *caller);
/// From orbisgpu_handle_fault: every guest access fault (before it is handled).
void TraceFault(std::uint64_t address, std::uint64_t kind, std::uint64_t rip);
} // namespace OrbisWriteLog

extern "C" void orbisgpu_dump_guest_writes(void *ucontext);
/// ORBIS_GUEST_WRITE_TRACE: the guest-fault dump (Windows: EXCEPTION_POINTERS*). No-op when off.
extern "C" void orbisgpu_dump_gpu_write_trace(void *exception_pointers);
/// ORBIS_GUEST_WRITE_TRACE: a TLOU ring recycle (FreeTag freed [address, address + size)).
extern "C" void orbisgpu_trace_ring_recycle(std::uint64_t address, std::uint64_t size,
                                                  std::uint64_t tag);
extern "C" int orbisgpu_gpu_write_trace_enabled(void);
