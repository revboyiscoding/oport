// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "driver_mem_probe.h"

#include <windows.h>
#include <psapi.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace OrbisDriverMem {
namespace {

struct Totals {
    std::atomic<uint64_t> calls{0}, ns{0};
    std::atomic<int64_t> bytes{0};
    std::atomic<uint64_t> run_calls{0};
    std::atomic<int64_t> run_bytes{0};
};
Totals g_totals[Kinds];
std::atomic<size_t> g_pools_created{0}, g_pools_pending{0};

int64_t PrivateBytes() {
    PROCESS_MEMORY_COUNTERS_EX pm{};
    pm.cb = sizeof(pm);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pm),
                              sizeof(pm))) {
        return -1;
    }
    return static_cast<int64_t>(pm.PrivateUsage);
}

uint64_t NowNs() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count());
}

} // namespace

bool On() {
    static const bool on = [] {
        const char* e = std::getenv("ORBIS_UMM_VIEW_STATS");
        return e && e[0] == '1';
    }();
    return on;
}

Scope::Scope(Kind k) : kind{k} {
    if (On()) {
        private0 = PrivateBytes();
        t0 = NowNs();
    }
}

Scope::~Scope() {
    if (private0 < 0) {
        return;
    }
    const int64_t p1 = PrivateBytes();
    if (p1 < 0) {
        return;
    }
    auto& t = g_totals[kind];
    t.calls.fetch_add(1, std::memory_order_relaxed);
    t.ns.fetch_add(NowNs() - t0, std::memory_order_relaxed);
    t.bytes.fetch_add(p1 - private0, std::memory_order_relaxed);
    t.run_calls.fetch_add(1, std::memory_order_relaxed);
    t.run_bytes.fetch_add(p1 - private0, std::memory_order_relaxed);
}

void NotePools(size_t created_total, size_t pending) {
    if (created_total) {
        g_pools_created.store(created_total, std::memory_order_relaxed);
    }
    g_pools_pending.store(pending, std::memory_order_relaxed);
}

void Report(size_t live_graphics, size_t live_compute) {
    if (!On()) {
        return;
    }
    static const char* const names[Kinds] = {"descriptor pools", "graphics pipelines",
                                             "compute pipelines", "shader modules"};
    std::printf("Driver memory (5 s): live graphics pipelines %zu, compute %zu; descriptor pools "
                "created %zu (%zu waiting for the GPU)",
                live_graphics, live_compute, g_pools_created.load(), g_pools_pending.load());
    for (int k = 0; k < Kinds; ++k) {
        auto& t = g_totals[k];
        const uint64_t c = t.calls.exchange(0);
        const int64_t b = t.bytes.exchange(0);
        const uint64_t ns = t.ns.exchange(0);
        const uint64_t rc = t.run_calls.load();
        const int64_t rb = t.run_bytes.load();
        std::printf("; %s: %llu created, %+.1f MiB (%.2f ms each) [run: %llu, %+.0f MiB, %.2f MiB "
                    "each]",
                    names[k], static_cast<unsigned long long>(c), b / 1048576.0,
                    c ? ns / 1e6 / static_cast<double>(c) : 0.0, static_cast<unsigned long long>(rc),
                    rb / 1048576.0, rc ? rb / 1048576.0 / static_cast<double>(rc) : 0.0);
    }
    std::printf("\n");
    std::fflush(stdout);
}

} // namespace OrbisDriverMem
