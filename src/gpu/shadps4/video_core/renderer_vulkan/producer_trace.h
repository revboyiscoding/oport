// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// orbisport (2026-11-28, diagnostic) ORBIS_PRODUCER_TRACE=<cs hash>,<cs hash>,...: for the compute
// shaders whose results the CPU reads, when their inputs were last written (by the CPU, by GPU
// work of an earlier frame or of this frame) and the timeline of each dispatch: parsed by the
// command processor, recorded, submitted to Vulkan, finished on the GPU, its output first read by
// the CPU. Answers whether a producer could reach the GPU earlier without reading inputs that are
// not written yet, and whether the CPU waits for it. Off by default; no behaviour change.

#pragma once

#include <chrono>
#include <cstdint>
#include <functional>

namespace ProducerTrace {

/// True when ORBIS_PRODUCER_TRACE names at least one compute shader (read once, logged).
bool On();

/// A GPU write: `kind` 'C' compute, 'D' draw (colour / depth target or a draw's written buffer),
/// 'X' command processor copy or fill. Recorded per 64 KiB block with the time and game frame.
void NoteGpuWrite(uint64_t shader, char kind, uint64_t addr, uint64_t size);

/// A CPU access that faulted on a GPU-tracked page (write: input data being written; read: maybe
/// a producer's result being read).
void NoteCpuAccess(uint64_t addr, bool is_write);

/// The command processor reached a dispatch of compute shader `hash` (GPU command thread).
void NoteParse(uint64_t hash);

/// The recording thread starts binding a dispatch of `hash`: the bindings that follow (also from
/// texture helper threads) belong to it until EndRecord.
void BeginRecord(uint64_t hash);

/// A binding of a shader: a watched producer's read binding is an input, its written binding an
/// output. Written bindings of any shader are also GPU writes (NoteGpuWrite).
void NoteBinding(uint64_t shader, bool compute, uint64_t addr, uint64_t size, bool written);

/// The dispatch being recorded is complete; `tick` is the scheduler tick of its command buffer.
void EndRecord(uint64_t tick);

/// Updates submitted / finished times of recorded dispatches and prints the 5 s report.
/// `submit_time` returns a tick's vkQueueSubmit time (epoch when unknown), `is_free` whether the
/// GPU finished it.
void Poll(const std::function<std::chrono::steady_clock::time_point(uint64_t)>& submit_time,
          const std::function<bool(uint64_t)>& is_free);

} // namespace ProducerTrace

// Unified memory census (2026-11-30, diagnostic) ORBIS_UMM_CENSUS=1: who produced the data a CPU
// read waited for, and who uses it afterwards. Every GPU write is recorded per 64 KiB block (shader
// hash, 'C' compute / 'D' draw / 'X' copy-fill); a CPU read fault that waited registers its block,
// and every later GPU read binding of a registered block is counted as a consumer (by shader,
// before or after the CPU's last read). Large bindings (>= 128 MiB) are kept for the fault census's
// owner classification. No behaviour change.
namespace ReadbackCensus {

/// True when ORBIS_UMM_CENSUS=1 (read once).
bool On();

/// A GPU write (any shader, render target, copy or fill).
void NoteGpuWrite(uint64_t shader, char kind, uint64_t addr, uint64_t size);

/// A binding of a shader (read or written).
void NoteBinding(uint64_t shader, bool compute, uint64_t addr, uint64_t size, bool written);

/// A CPU read fault at guest `rip` on `thread` waited `wait_ms` for the data at `addr`. Returns
/// the block's last GPU writer: shader hash in the low 32 bits, kind character above (0: unknown).
uint64_t NoteReadback(uint64_t addr, uint64_t rip, const char* thread, double wait_ms);

/// 1 when `addr` lies inside a binding of 128 MiB or more seen so far.
bool InLargeBinding(uint64_t addr);

/// Prints the readback attribution table (all registered blocks, by total wait).
void Report(const char* why);

} // namespace ReadbackCensus
