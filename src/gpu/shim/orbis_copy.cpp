// SPDX-License-Identifier: GPL-2.0-or-later
#include "orbis_copy.h"
#include "orbis_threads.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "orbis_toggles.h"
#include "common/thread.h"

namespace OrbisCopy
{
namespace
{

/// Whether this thread is running copy work (ParallelFor then runs inline).
thread_local bool in_copy_thread = false;
/// Yields while waiting for copies to finish (#209 CPU report).
std::atomic<unsigned long long> yields{0};

/// A batch is handed to the copy threads at this many bytes or items. Smaller batches (32 items /
/// 64 KiB, done before the next fence) measured slower.
constexpr unsigned long long kBatchBytes = 512 * 1024;
constexpr std::size_t kBatchItems = 256;

/// Runs `work` marked as copy work, restoring the mark afterwards (calls nest).
template <typename F> void AsCopyThread(F &&work)
{
    const bool was = in_copy_thread;
    in_copy_thread = true;
    work();
    in_copy_thread = was;
}

/// Runs every item of a batch.
void RunItems(const std::vector<Item> &items)
{
    for (const auto &item : items) {
        item.run(item);
    }
}

/// Whether a batch is full enough to hand over.
bool BatchFull(unsigned long long bytes, std::size_t items)
{
    return bytes >= kBatchBytes || items >= kBatchItems;
}

/// Moves a batch's items out (for the copy threads) and starts an empty one.
std::shared_ptr<std::vector<Item>> TakeBatch(std::vector<Item> &items, unsigned long long &bytes)
{
    auto taken = std::make_shared<std::vector<Item>>(std::move(items));
    items = {};
    items.reserve(kBatchItems);
    bytes = 0;
    return taken;
}

/// The copy threads: counted tasks (in epochs, for WaitAll and AfterCopies), detached tasks, and
/// ParallelFor jobs.
class Pool
{
  public:
    /// Copies are on the critical path (fences wait for them): normal priority, a quarter of the
    /// hardware threads available to the process (1-4; Steam Deck 2); ORBIS_COPY_THREADS (0-16)
    /// overrides.
    Pool()
    {
        unsigned count = std::clamp(OrbisThreads::Available() / 4, 1u, 4u);
        if (const char *env = std::getenv("ORBIS_COPY_THREADS")) {
            count = static_cast<unsigned>(std::clamp(std::atoi(env), 0, 16));
        }
        epochs.emplace_back();
        for (unsigned i = 0; i < count; ++i) {
            threads.emplace_back([this, i] { Loop(i); });
        }
    }
    /// Stops and joins the copy threads.
    ~Pool()
    {
        {
            std::scoped_lock lk{mutex};
            stop = true;
        }
        cv.notify_all();
        for (auto &thread : threads) {
            thread.join();
        }
    }

    /// Whether there are copy threads.
    bool Enabled() const
    {
        return !threads.empty();
    }

    /// A counted task, in the open epoch.
    void Async(std::function<void()> task)
    {
        {
            std::scoped_lock lk{mutex};
            const u64 epoch = epoch_base + epochs.size() - 1;
            ++epochs.back().pending;
            ++pending;
            async_tasks.push_back({std::move(task), epoch});
        }
        cv.notify_one();
    }

    /// orbisport: a task outside the accounting of WaitAll / AfterCopies (QueueSharedCopy's
    /// batches: only submissions wait for them, through their own counter). Run by the copy
    /// threads after the counted tasks, never by a thread waiting in WaitAll.
    void Detached(std::function<void()> task)
    {
        {
            std::scoped_lock lk{mutex};
            detached_tasks.push_back(std::move(task));
        }
        cv.notify_one();
    }

    /// Runs `callback` once every copy issued so far is done, in order with earlier callbacks: at
    /// once when nothing is pending, else it closes the open epoch.
    void AfterCopies(std::function<void()> callback)
    {
        {
            std::unique_lock lk{mutex};
            if (epochs.size() > 1 || epochs.back().pending != 0 || draining) {
                epochs.back().callbacks.push_back(std::move(callback));
                epochs.emplace_back();
                return;
            }
        }
        callback();
    }

    /// Waits for every counted task; the waiting thread runs queued tasks instead of only spinning.
    void WaitAll()
    {
        while (true) {
            Task task;
            {
                std::scoped_lock lk{mutex};
                if (pending == 0 && epochs.size() == 1 && !draining) {
                    return;
                }
                if (!async_tasks.empty()) {
                    task = std::move(async_tasks.front());
                    async_tasks.pop_front();
                }
            }
            if (task.run) {
                RunAsync(task);
            } else {
                yields.fetch_add(1, std::memory_order_relaxed);
                std::this_thread::yield();
            }
        }
    }

    /// Runs task(0..count-1) on the copy threads and this one; returns when every index is done
    /// (workers only call the task for indices below count).
    void Run(std::size_t count, const std::function<void(std::size_t)> &task)
    {
        auto job = std::make_shared<Job>();
        job->task = &task;
        job->count = count;
        {
            std::scoped_lock lk{mutex};
            current = job;
            ++generation;
        }
        cv.notify_all();
        Work(*job);
        while (job->done.load(std::memory_order_acquire) < count) {
            yields.fetch_add(1, std::memory_order_relaxed);
            std::this_thread::yield();
        }
        std::scoped_lock lk{mutex};
        if (current == job) {
            current.reset();
        }
    }

  private:
    using u64 = unsigned long long;
    /// A counted task and its epoch.
    struct Task {
        std::function<void()> run;
        u64 epoch{};
    };
    /// Copies issued between two AfterCopies() calls, and the callbacks waiting for them.
    struct Epoch {
        std::size_t pending = 0;
        std::vector<std::function<void()>> callbacks;
    };
    /// A ParallelFor job: the next index to take and the indices done.
    struct Job {
        const std::function<void(std::size_t)> *task{};
        std::size_t count{};
        std::atomic<std::size_t> next{0};
        std::atomic<std::size_t> done{0};
    };

    /// Runs a counted task and retires it.
    void RunAsync(Task &task)
    {
        AsCopyThread(task.run);
        Complete(task.epoch);
    }

    /// Retires a task and runs the callbacks of epochs with nothing left, oldest first. One
    /// thread drains at a time so the callbacks keep their order.
    void Complete(u64 epoch)
    {
        std::unique_lock lk{mutex};
        --epochs[epoch - epoch_base].pending;
        --pending;
        if (draining) {
            return;
        }
        draining = true;
        while (true) {
            std::vector<std::function<void()>> ready;
            while (epochs.size() > 1 && epochs.front().pending == 0) {
                for (auto &callback : epochs.front().callbacks) {
                    ready.push_back(std::move(callback));
                }
                epochs.pop_front();
                ++epoch_base;
            }
            if (ready.empty()) {
                break;
            }
            lk.unlock();
            for (auto &callback : ready) {
                callback();
            }
            lk.lock();
        }
        draining = false;
    }

    /// Takes indices of a ParallelFor job until none are left.
    static void Work(Job &job)
    {
        AsCopyThread([&job] {
            for (std::size_t i;
                 (i = job.next.fetch_add(1, std::memory_order_relaxed)) < job.count;) {
                (*job.task)(i);
                job.done.fetch_add(1, std::memory_order_release);
            }
        });
    }

    /// A copy thread: counted tasks first, then detached tasks (unless a new ParallelFor job
    /// waits), then the current job.
    void Loop(unsigned index)
    {
        Common::SetCurrentThreadName(("spartanport:Copy" + std::to_string(index)).c_str());
        u64 seen = 0;
        std::unique_lock lk{mutex};
        while (true) {
            cv.wait(lk, [&] {
                return stop || !async_tasks.empty() || !detached_tasks.empty() ||
                       (generation != seen && current);
            });
            if (stop) {
                return;
            }
            if (!async_tasks.empty()) {
                Task task = std::move(async_tasks.front());
                async_tasks.pop_front();
                lk.unlock();
                RunAsync(task);
                lk.lock();
                continue;
            }
            if (!detached_tasks.empty() && !(generation != seen && current)) {
                auto task = std::move(detached_tasks.front());
                detached_tasks.pop_front();
                lk.unlock();
                AsCopyThread(task);
                lk.lock();
                continue;
            }
            seen = generation;
            const auto job = current;
            lk.unlock();
            Work(*job);
            lk.lock();
        }
    }

    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable cv;
    std::shared_ptr<Job> current;
    u64 generation = 0;
    bool stop = false;
    std::deque<Task> async_tasks;
    std::deque<std::function<void()>> detached_tasks; ///< orbisport: Detached()
    std::deque<Epoch> epochs;                         ///< back() is open for new copies
    u64 epoch_base = 0;                               ///< epoch number of epochs.front()
    std::size_t pending = 0;
    bool draining = false;
};

/// The copy thread pool, made on first use.
Pool &GetPool()
{
    static Pool pool;
    return pool;
}

/// The calling thread's batch (QueueCopy).
struct Batch {
    std::vector<Item> items;
    unsigned long long bytes = 0;
};
thread_local Batch batch;

/// QueueSharedCopy: one batch for all threads. Started batches are numbered; `done_upto` is
/// the number of batches finished in order (a later batch finishing first waits in `finished`).
struct SharedBatch {
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<Item> items;
    unsigned long long bytes = 0;
    unsigned long long started = 0;           ///< batches handed to the copy threads
    unsigned long long done_upto = 0;         ///< every batch below this number has finished
    std::vector<unsigned long long> finished; ///< finished batches >= done_upto

    /// Notes batch `number` finished and advances done_upto over every batch finished in order
    /// (under the mutex).
    void FinishLocked(unsigned long long number)
    {
        finished.push_back(number);
        bool advanced = true;
        while (advanced) {
            advanced = false;
            for (size_t i = 0; i < finished.size(); ++i) {
                if (finished[i] == done_upto) {
                    ++done_upto;
                    finished[i] = finished.back();
                    finished.pop_back();
                    advanced = true;
                    break;
                }
            }
        }
    }
};

/// The shared batch, never destroyed (exit order).
SharedBatch &Shared()
{
    static SharedBatch *const shared = new SharedBatch;
    return *shared;
}

} // namespace

unsigned long long Yields()
{
    return yields.load(std::memory_order_relaxed);
}

bool Enabled()
{
    return GetPool().Enabled() && !OrbisToggle::Disabled(OrbisToggle::ParallelCopies);
}

void Async(std::function<void()> task)
{
    if (!Enabled()) {
        task();
        return;
    }
    GetPool().Async(std::move(task));
}

void FlushBatch()
{
    if (batch.items.empty()) {
        return;
    }
    auto items = TakeBatch(batch.items, batch.bytes);
    Async([items] { RunItems(*items); });
}

void QueueCopy(const Item &item)
{
    if (!Enabled()) {
        item.run(item);
        return;
    }
    batch.items.push_back(item);
    batch.bytes += item.size;
    if (BatchFull(batch.bytes, batch.items.size())) {
        FlushBatch();
    }
}

void QueueSharedCopy(const Item &item)
{
    if (!Enabled()) {
        item.run(item);
        return;
    }
    auto &shared = Shared();
    std::scoped_lock lk{shared.mutex};
    shared.items.push_back(item);
    shared.bytes += item.size;
    if (BatchFull(shared.bytes, shared.items.size())) {
        auto full = TakeBatch(shared.items, shared.bytes);
        const unsigned long long number = shared.started++;
        GetPool().Detached([full, number] {
            RunItems(*full);
            auto &shared = Shared();
            {
                std::scoped_lock lk{shared.mutex};
                shared.FinishLocked(number);
            }
            shared.cv.notify_all();
        });
    }
}

void WaitSharedCopies()
{
    auto &shared = Shared();
    std::vector<Item> items;
    unsigned long long target;
    {
        std::scoped_lock lk{shared.mutex};
        items.swap(shared.items);
        shared.bytes = 0;
        target = shared.started;
    }
    RunItems(items);
    std::unique_lock lk{shared.mutex};
    shared.cv.wait(lk, [&] { return shared.done_upto >= target; });
}

void AfterCopies(std::function<void()> callback)
{
    FlushBatch();
    GetPool().AfterCopies(std::move(callback));
}

void WaitAsync()
{
    if (!batch.items.empty()) {
        RunItems(batch.items);
        batch.items.clear();
        batch.bytes = 0;
    }
    GetPool().WaitAll();
}

void ParallelFor(std::size_t count, const std::function<void(std::size_t)> &task)
{
    if (count <= 1 || in_copy_thread || !Enabled()) {
        for (std::size_t i = 0; i < count; ++i) {
            task(i);
        }
        return;
    }
    GetPool().Run(count, task);
}

} // namespace OrbisCopy
