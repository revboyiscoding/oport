// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// spartanport: parallel copies of guest memory. Streaming a new area uploads 50-400 MB of textures
// and buffers per frame; copied on one thread that is tens of milliseconds (stutter).
#pragma once
#include <cstddef>
#include <functional>

namespace OrbisCopy
{

/// Runs `task(i)` for every i in [0, count) on the copy threads and the caller; returns when
/// all are done. Runs inline when count is 1, the pool is disabled, or when called from a copy
/// thread (no nesting).
void ParallelFor(std::size_t count, const std::function<void(std::size_t)> &task);

/// True when ParallelFor would split work (more than one thread available).
bool Enabled();

/// Starts `task` on a copy thread now (inline when the pool is disabled). Tasks run in any
/// order and concurrently.
void Async(std::function<void()> task);

/// A small copy for QueueCopy(): `run(item)` does the work on a copy thread.
struct Item {
    void (*run)(const Item &);
    void *context;
    unsigned long long source, destination, size, extra;
};

/// Queues a small copy in the calling thread's batch; the batch is started with Async() once it
/// holds about 512 KiB or 256 items, or by FlushBatch()/WaitAsync(). One wakeup per batch
/// instead of one per copy (thousands of constant buffer copies per frame).
void QueueCopy(const Item &item);

/// orbisport (2026-11-11): like QueueCopy, but into one batch shared by all threads, which
/// WaitSharedCopies() on any thread runs or waits for. For copies that one thread queues and another
/// thread's submission reads (the GPU command thread's constant ring copies, submitted from the
/// draw recording or Vulkan recording thread).
void QueueSharedCopy(const Item &item);

/// Before a submission that may read them: runs the shared batch not started yet here (a
/// handover only to wait for it costs a wakeup) and waits for every shared batch started before
/// this call. WaitAsync() does not cover the shared batch.
void WaitSharedCopies();

/// Starts the calling thread's batch.
void FlushBatch();

/// Runs the calling thread's batch here (handing it over only to wait for it costs a wakeup),
/// then waits until every task passed to Async() so far has finished. Not the shared batch
/// (QueueSharedCopy): only submissions wait for it (WaitSharedCopies); draining it here made the
/// draw recording thread run the GPU command thread's constant copies at every texture download
/// (2026-11-11, profile of run 041xxx).
void WaitAsync();

/// Starts the calling thread's batch and runs `callback` once every task passed to Async() so
/// far has finished (at once when none is pending), on whichever thread finishes last.
/// Callbacks run in the order they were registered.
void AfterCopies(std::function<void()> callback);

/// Times a thread yielded while waiting for copies (diagnostics, #209).
unsigned long long Yields();

} // namespace OrbisCopy
