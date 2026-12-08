// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// orbisport (2026-11-28) result lane, ORBIS_RESULT_PRODUCERS=<cs hash>,<cs hash>,... (per game in
// config/games/*.ini): the compute shaders whose results the CPU reads (occlusion grids, exposure,
// culling and visibility data). Each producer stays where the game put it in the command stream,
// so whatever it reads is ready as it is now; what changes is the way its results reach the CPU.
// The buffers and linear images a producer writes are noted when its dispatch is recorded; at the
// next end-of-pipe label of that stream they are copied back to guest memory, right behind the
// producer on the GPU, and applied as soon as each copy is done: the CPU finds the result in
// memory instead of faulting into a full readback (a read that comes first joins the copy in
// flight). Producers are added one by one (their inputs' producers next, so a chain can later move
// together). Off when the list is empty.
//
// The label is not held until the copies are in: the GPU's own command stream waits on some of
// those labels, and holding them deadlocked Spider-Man. Holding needs the labels only the CPU waits
// on, which are not known yet. Not covered yet: tiled images (they would need detiling on the way
// back; counted as skipped), buffers over 4 MiB and images over 1 MiB (copied at every label they
// cost more than the readbacks they save: Spider-Man's 3.6 MiB masks of 8a18eac4 brought gameplay
// to ~3 FPS).

#pragma once

#include <cstdint>
#include <vector>

namespace ResultLane {

/// One output of a producer's dispatch, pending until the next end-of-pipe label.
struct Output {
    uint64_t addr = 0;
    uint64_t size = 0;
    bool image = false;
};

/// True when ORBIS_RESULT_PRODUCERS names at least one compute shader (read once, logged).
bool On();

/// A written binding of shader `hash` (buffer, or image with its tiling): kept when `hash` is a
/// result producer.
void NoteOutput(uint64_t hash, uint64_t addr, uint64_t size, bool image, bool tiled);

/// The outputs noted since the last call, without duplicates (taken by the end-of-pipe label).
std::vector<Output> TakePending();

/// Counts the copies recorded at one label for the 5 s report.
void NoteDelivered(uint32_t buffers, uint32_t images);

} // namespace ResultLane
