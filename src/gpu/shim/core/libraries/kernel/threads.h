// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// spartanport: host threads that may call guest code (AvPlayer allocator callbacks).
// Each thread gets a guest TCB (GS base, TLS) from the C runtime before running.
#pragma once
#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <memory>
#include <stop_token>
#include <system_error>
#include <thread>
#include "common/types.h"

/* Gives the calling host thread a guest TCB (runtime/gpu_bridge.c). */
extern "C" void runtime_thread_attach_host(const char *name);

namespace Libraries::Kernel
{
/* A host thread that may call guest code: it gets a guest TCB before running. */
class Thread
{
  public:
    Thread() = default;
    /* Stops and joins the thread. */
    ~Thread()
    {
        Stop();
    }
    /* Starts the thread, attached to the guest as "spartanport:hle"; `finished` is set when its
     * function returns. */
    void Run(std::function<void(std::stop_token)> &&func)
    {
        finished = std::make_shared<std::atomic<bool>>(false);
        thread = std::jthread([func = std::move(func), done = finished](std::stop_token stop) {
            runtime_thread_attach_host("spartanport:hle");
            func(stop);
            done->store(true);
        });
    }
    /* Joins the thread. A thread may stop its own Thread object (AvPlayer does): it detaches
     * instead of joining. This is called from guest code, which a C++ exception cannot unwind, so a
     * failed join (Windows, libc++ on Win32 threads: it can fail although the thread is fine) is
     * logged; the thread's function is waited for (up to about 5 s), so nothing it uses is freed
     * under it, then the thread is detached. */
    void Join()
    {
        if (!thread.joinable())
            return;
        try {
            if (thread.get_id() == std::this_thread::get_id())
                thread.detach();
            else
                thread.join();
        } catch (const std::system_error &error) {
            std::fprintf(stderr, "HLE thread: join failed (%s); waiting for it to finish\n",
                         error.what());
            if (thread.get_id() != std::this_thread::get_id()) {
                for (int waited = 0; finished && !finished->load() && waited < 5000; ++waited) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
            if (thread.joinable())
                thread.detach();
        }
    }
    /* Whether the thread can be joined. */
    bool Joinable() const
    {
        return thread.joinable();
    }
    /* Asks the thread to stop and joins it. */
    void Stop()
    {
        if (thread.joinable()) {
            thread.request_stop();
            Join();
        }
    }

  private:
    std::jthread thread;
    std::shared_ptr<std::atomic<bool>> finished;
};
} // namespace Libraries::Kernel
