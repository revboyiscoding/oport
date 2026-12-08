// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// orbisport: ORBIS_HEAP_PROFILE=1 samples C++ heap allocations by call stack and reports the
// stacks holding the most live memory (orbis_heapprof_report, every 30 s from the UMM RAM line).
// Replaces global operator new/delete for this module; off, they forward to malloc/free. Samples
// ~1 per 256 KiB allocated per thread using fixed arrays (no allocation inside the profiler).

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

namespace {

constexpr int64_t kInterval = 256 * 1024;
constexpr int kDepth = 10;
constexpr uint32_t kStacks = 1u << 13;  // distinct call stacks
constexpr uint32_t kLive = 1u << 18;    // sampled allocations alive at once
constexpr uint32_t kFilter = 1u << 20;  // pointer pre-filter counters

struct StackRec {
    std::atomic<uint64_t> hash{0};
    void* frames[kDepth];
    std::atomic<int64_t> live{0};
    std::atomic<uint64_t> samples{0};
};
StackRec g_stacks[kStacks];

struct LiveRec {
    void* p;      // nullptr: empty; (void*)1: removed
    uint32_t stack;
    int64_t weight;
};
LiveRec g_live[kLive];
std::atomic<uint16_t> g_filter[kFilter];
SRWLOCK g_lock = SRWLOCK_INIT;
std::atomic<int64_t> g_sampled_live{0};

thread_local int64_t tl_until = kInterval;
thread_local bool tl_inside = false;

bool On() {
    static int on = -1;
    if (on < 0) {
        const char* e = std::getenv("ORBIS_HEAP_PROFILE");
        on = e && e[0] == '1';
    }
    return on == 1;
}

inline uint32_t PtrHash(const void* p) {
    uint64_t x = reinterpret_cast<uintptr_t>(p) >> 4;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    return static_cast<uint32_t>(x);
}

uint32_t StackFor(void** frames, ULONG hash32) {
    const uint64_t hash = (static_cast<uint64_t>(hash32) << 1) | 1;  // never 0
    uint32_t i = static_cast<uint32_t>(hash * 0x9E3779B1u) & (kStacks - 1);
    for (uint32_t probe = 0; probe < kStacks; ++probe, i = (i + 1) & (kStacks - 1)) {
        uint64_t cur = g_stacks[i].hash.load(std::memory_order_acquire);
        if (cur == hash) {
            return i;
        }
        if (cur == 0) {
            uint64_t expected = 0;
            if (g_stacks[i].hash.compare_exchange_strong(expected, hash)) {
                std::memcpy(g_stacks[i].frames, frames, sizeof(void*) * kDepth);
                return i;
            }
            if (expected == hash) {
                return i;
            }
        }
    }
    return 0;  // table full: charged to slot 0
}

void NoteAlloc(void* p, size_t n) {
    tl_until -= static_cast<int64_t>(n);
    if (tl_until > 0 || tl_inside) {
        return;
    }
    tl_inside = true;
    tl_until = kInterval;
    const int64_t weight = static_cast<int64_t>(n) > kInterval ? static_cast<int64_t>(n) : kInterval;
    void* frames[kDepth] = {};
    ULONG hash = 0;
    RtlCaptureStackBackTrace(2, kDepth, frames, &hash);
    const uint32_t stack = StackFor(frames, hash);
    AcquireSRWLockExclusive(&g_lock);
    uint32_t i = PtrHash(p) & (kLive - 1);
    for (uint32_t probe = 0; probe < kLive; ++probe, i = (i + 1) & (kLive - 1)) {
        if (g_live[i].p == nullptr || g_live[i].p == reinterpret_cast<void*>(1)) {
            g_live[i] = {p, stack, weight};
            g_stacks[stack].live.fetch_add(weight, std::memory_order_relaxed);
            g_stacks[stack].samples.fetch_add(1, std::memory_order_relaxed);
            g_sampled_live.fetch_add(weight, std::memory_order_relaxed);
            g_filter[PtrHash(p) & (kFilter - 1)].fetch_add(1, std::memory_order_relaxed);
            break;
        }
    }
    ReleaseSRWLockExclusive(&g_lock);
    tl_inside = false;
}

void NoteFree(void* p) {
    if (g_filter[PtrHash(p) & (kFilter - 1)].load(std::memory_order_relaxed) == 0) {
        return;
    }
    AcquireSRWLockExclusive(&g_lock);
    uint32_t i = PtrHash(p) & (kLive - 1);
    for (uint32_t probe = 0; probe < kLive; ++probe, i = (i + 1) & (kLive - 1)) {
        if (g_live[i].p == nullptr) {
            break;  // not sampled
        }
        if (g_live[i].p == p) {
            g_stacks[g_live[i].stack].live.fetch_sub(g_live[i].weight, std::memory_order_relaxed);
            g_sampled_live.fetch_sub(g_live[i].weight, std::memory_order_relaxed);
            g_filter[PtrHash(p) & (kFilter - 1)].fetch_sub(1, std::memory_order_relaxed);
            g_live[i].p = reinterpret_cast<void*>(1);
            break;
        }
    }
    ReleaseSRWLockExclusive(&g_lock);
}

void* Alloc(size_t n) {
    void* p = std::malloc(n ? n : 1);
    if (p && On()) {
        NoteAlloc(p, n);
    }
    return p;
}

void Free(void* p) {
    if (p && On()) {
        NoteFree(p);
    }
    std::free(p);
}

// "module+0xoffset" for an address.
void Describe(void* a, char* out, size_t cap) {
    HMODULE mod = nullptr;
    if (a && GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                    GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                static_cast<LPCWSTR>(a), &mod) &&
        mod) {
        char path[MAX_PATH];
        const DWORD len = GetModuleFileNameA(mod, path, sizeof(path));
        const char* name = path;
        for (DWORD k = 0; k < len; ++k) {
            if (path[k] == '\\' || path[k] == '/') {
                name = path + k + 1;
            }
        }
        std::snprintf(out, cap, "%s+0x%llx", len ? name : "?",
                      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(a) -
                                                      reinterpret_cast<uintptr_t>(mod)));
    } else {
        std::snprintf(out, cap, "0x%llx", static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(a)));
    }
}

}  // namespace

void* operator new(size_t n) {
    if (void* p = Alloc(n)) {
        return p;
    }
    throw std::bad_alloc();
}
void* operator new[](size_t n) {
    if (void* p = Alloc(n)) {
        return p;
    }
    throw std::bad_alloc();
}
void* operator new(size_t n, const std::nothrow_t&) noexcept {
    return Alloc(n);
}
void* operator new[](size_t n, const std::nothrow_t&) noexcept {
    return Alloc(n);
}
void operator delete(void* p) noexcept {
    Free(p);
}
void operator delete[](void* p) noexcept {
    Free(p);
}
void operator delete(void* p, size_t) noexcept {
    Free(p);
}
void operator delete[](void* p, size_t) noexcept {
    Free(p);
}
void operator delete(void* p, const std::nothrow_t&) noexcept {
    Free(p);
}
void operator delete[](void* p, const std::nothrow_t&) noexcept {
    Free(p);
}

// The stacks holding the most sampled live memory (with ORBIS_HEAP_PROFILE=1).
extern "C" void orbis_heapprof_report(void) {
    if (!On()) {
        return;
    }
    struct Top {
        uint32_t i;
        int64_t live;
    };
    static Top tops[kStacks];
    uint32_t n = 0;
    for (uint32_t i = 0; i < kStacks; ++i) {
        const int64_t live = g_stacks[i].live.load(std::memory_order_relaxed);
        if (g_stacks[i].hash.load(std::memory_order_relaxed) && live > 0) {
            tops[n++] = {i, live};
        }
    }
    std::sort(tops, tops + n, [](const Top& a, const Top& b) { return a.live > b.live; });
    std::printf("UMM heap profile: sampled live %lld MiB in %u call stacks (operator new only)\n",
                static_cast<long long>(g_sampled_live.load() >> 20), n);
    for (uint32_t k = 0; k < n && k < 12; ++k) {
        const StackRec& s = g_stacks[tops[k].i];
        std::printf("  %5lld MiB, %llu samples:", static_cast<long long>(tops[k].live >> 20),
                    static_cast<unsigned long long>(s.samples.load()));
        for (int f = 0; f < kDepth && s.frames[f]; ++f) {
            char buf[160];
            Describe(s.frames[f], buf, sizeof(buf));
            std::printf(" %s", buf);
        }
        std::printf("\n");
    }
    std::fflush(stdout);
}
