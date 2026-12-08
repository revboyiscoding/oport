// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// inFamous particle shadow, see src/gpu/particle_shadow.h.
#include "../../particle_shadow.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <vector>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

extern "C" uint8_t* umm_phys_backing(uint64_t va, uint64_t size); // runtime/umm/umm_phys.c

namespace {

constexpr int kSlots = 16;          // frames of history per system
constexpr uint32_t kCbSnap = 0x60;  // a system's constant block (bytes)

struct Slot {
    uint32_t seq = ~0u;
    uint64_t record = 0;
    uint32_t spawns = 0;
    bool have = false;      // the GPU's 48 bytes arrived (the latest capture so far)
    uint8_t data[48] = {};  // the record as the GPU left it
    bool game_read = false; // diagnostic: the live count the game read for this record
    uint32_t game_value = 0;
    uint64_t cb = 0;        // the system's constant block when this record was carved
    bool bounded = false;   // level 2: the engine's read of this record went through the bound
    uint64_t bout = 0;      // the B out carved with this record (level 2), bytes, particle stride
    uint32_t bout_bytes = 0;
    uint32_t stride = 0;
    uint8_t cb_snap[kCbSnap] = {}; // the constant block as the CPU left it for this frame
    bool cb_snapped = false;
    bool mode1 = false;       // [child_params+0x100] == 1
    bool is_child = false;    // updated after site 1 (+0x3effe3) with a parent A in buffer
    uint64_t parent_bout = 0; // parent->A in at the time this child record was carved
    uint64_t parent_record = 0; // parent's record whose dword1 (+4) holds parent_bout's live count
};
constexpr uint32_t kMaxLive = 1u << 20; // a capture claiming more is not a live count (recycled)

struct PendingChild {
    uint64_t parent_obj = 0;
    uint64_t parent_ain = 0;
    uint32_t returned = 0;
};
thread_local PendingChild tls_pending_child;

struct System {
    uint32_t next_seq = 0;
    Slot slots[kSlots];
    uint64_t last_bound = 0; // step 3: the bound handed out for this system's previous record
    uint64_t pending_bout = 0; // B out carved this frame, linked to the record carved next
    uint32_t pending_bout_bytes = 0;
    uint32_t last_read_seq = 0; // the record whose live-count read got last_bound
    bool has_read = false;
    bool is_parent = false; // 2026-12-04: a child emitter took its count from this system (tail fill)
};

struct RecordOwner {
    uint64_t obj;
    uint32_t seq;
};

struct BoutOwner {
    uint64_t obj = 0;
    uint32_t seq = 0;
    uint64_t record = 0;
    uint32_t bytes = 0;
};

std::mutex g_mutex;
std::unordered_map<uint64_t, System> g_systems;      // by system object (guest address)
std::unordered_map<uint64_t, RecordOwner> g_records; // by record (guest address)

std::unordered_map<uint64_t, uint32_t> g_fills; // step 2: B out not zero-filled yet, by address
// diagnostic (2026-12-03): every constant block seen at a carve, and who binds them
std::unordered_map<uint64_t, uint8_t> g_cbs;
std::unordered_map<uint32_t, uint64_t> g_cb_graphics_shaders; // pgm hash -> binds (graphics)
std::atomic<uint64_t> g_cb_bind_compute{0}, g_cb_bind_graphics{0};
// particle output buffers (B out -> owning system & record for GPU child fix) and graphics binds
std::unordered_map<uint64_t, BoutOwner> g_bouts;
std::unordered_map<uint32_t, uint64_t> g_bout_graphics_shaders;
std::atomic<uint64_t> g_bout_bind_graphics{0}, g_bout_bind_compute{0};

struct Stats {
    std::atomic<uint64_t> noted{0}, captured{0}, captured_unknown{0}, reads{0}, match{0},
        mismatch{0}, not_yet{0}, unknown_record{0};
    // step 3
    std::atomic<uint64_t> bounds{0}, bound_from_prev{0}, bound_first{0}, bound_from_last{0},
        bound_unknown{0}, bound_sum{0}, fills_noted{0}, fills_done{0}, fill_bytes{0},
        fills_dropped{0}, constfix_done{0}, constfix_missed{0}, tail_fills{0}, parent_zero{0},
        parent_exact{0}, parent_min{0}, parent_const{0}, parent_bound{0}, cbsnap_applied{0},
        cbsnap_missed{0}, cbsnap_guest_changed{0}, sync_calls{0}, sync_us{0},
        childfix_done{0}, childfix_missed{0}, childfix_mode1{0};
    std::atomic<uint64_t> parent_sites[5]{};
    // instance diagnostic (ORBIS_PS_INSTDIAG)
    std::atomic<uint64_t> inst_dispatches{0}, inst_extra_frames{0}, inst_extra_instances{0},
        inst_scanned{0}, inst_placeholder{0}, inst_origin{0}, inst_nan{0}, inst_huge{0},
        inst_outlier{0};
};
Stats g_stats;

uint64_t read_guest_u64(uint64_t va) {
    uint64_t v = 0;
    if (const uint8_t* p = umm_phys_backing(va, 8)) {
        std::memcpy(&v, p, 8);
    } else {
        std::memcpy(&v, reinterpret_cast<const void*>(va), 8);
    }
    return v;
}

void maybe_print() {
    static std::atomic<int64_t> last{0};
    const int64_t now = std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
    int64_t prev = last.load();
    if (now < prev + 5 || !last.compare_exchange_strong(prev, now)) {
        return;
    }
    auto& s = g_stats;
    size_t systems = 0, records = 0;
    {
        std::scoped_lock lk{g_mutex};
        systems = g_systems.size();
        records = g_records.size();
    }
    std::printf("Particle shadow (5 s): %llu records noted, %llu captured (%llu unknown), %zu systems,"
                " %zu records watched; game reads %llu, checked one frame later: shadow matches "
                "%llu, differs %llu, not captured %llu, no previous read %llu\n",
                (unsigned long long)s.noted.exchange(0), (unsigned long long)s.captured.exchange(0),
                (unsigned long long)s.captured_unknown.exchange(0), systems, records,
                (unsigned long long)s.reads.exchange(0), (unsigned long long)s.match.exchange(0),
                (unsigned long long)s.mismatch.exchange(0), (unsigned long long)s.not_yet.exchange(0),
                (unsigned long long)s.unknown_record.exchange(0));
    if (const uint64_t nd = s.inst_dispatches.exchange(0)) {
        std::printf("Particle instances (5 s, sampled sims): %llu dispatches, %llu instances scanned:"
                    " placeholder-like (origin, scale 1) %llu, other at origin %llu, NaN/inf %llu, "
                    "|value| > 1e5 %llu; OUTLIERS (> 5000 from their system's median) %llu; frames "
                    "with nothing spawned and no particle before: %llu (%llu instances in them)\n",
                    (unsigned long long)nd, (unsigned long long)s.inst_scanned.exchange(0),
                    (unsigned long long)s.inst_placeholder.exchange(0),
                    (unsigned long long)s.inst_origin.exchange(0),
                    (unsigned long long)s.inst_nan.exchange(0),
                    (unsigned long long)s.inst_huge.exchange(0),
                    (unsigned long long)s.inst_outlier.exchange(0),
                    (unsigned long long)s.inst_extra_frames.exchange(0),
                    (unsigned long long)s.inst_extra_instances.exchange(0));
    }
    const uint64_t nb = s.bounds.exchange(0);
    if (nb) {
        std::printf("Particle shadow bounds (5 s): %llu live-count reads replaced (from the previous "
                    "record %llu, first record %llu, from the last bound %llu, unknown -> GPU read "
                    "%llu), mean bound %.1f; B out fills: %llu noted, %llu done (%llu KiB), %llu "
                    "dropped; GPU-side true count into const+8: %llu done, %llu const block not "
                    "bound\n",
                    (unsigned long long)nb, (unsigned long long)s.bound_from_prev.exchange(0),
                    (unsigned long long)s.bound_first.exchange(0),
                    (unsigned long long)s.bound_from_last.exchange(0),
                    (unsigned long long)s.bound_unknown.exchange(0),
                    double(s.bound_sum.exchange(0)) / double(nb),
                    (unsigned long long)s.fills_noted.exchange(0),
                    (unsigned long long)s.fills_done.exchange(0),
                    (unsigned long long)(s.fill_bytes.exchange(0) >> 10),
                    (unsigned long long)s.fills_dropped.exchange(0),
                    (unsigned long long)s.constfix_done.exchange(0),
                    (unsigned long long)s.constfix_missed.exchange(0));
        // the three largest bounds, with their systems' last frames: spawns / true GPU count
        std::scoped_lock lk{g_mutex};
        {
            std::printf("  B out tail fills (copies of real particles past the GPU count): %llu\n",
                        (unsigned long long)g_stats.tail_fills.exchange(0));
            std::printf("  command-processor sync: %llu calls, %.1f ms waiting in all\n",
                        (unsigned long long)g_stats.sync_calls.exchange(0),
                        g_stats.sync_us.exchange(0) / 1000.0);
            std::printf("  constant block snapshots: applied %llu, binding not found %llu; guest copy "
                        "already rewritten (CPU ahead) at dispatch time: %llu\n",
                        (unsigned long long)g_stats.cbsnap_applied.exchange(0),
                        (unsigned long long)g_stats.cbsnap_missed.exchange(0),
                        (unsigned long long)g_stats.cbsnap_guest_changed.exchange(0));
            std::printf("  child emitters' parent counts: exact %llu, min(bound, previous) %llu, "
                        "upper bound (GPU fix) %llu, engine's 0 %llu, engine's value kept %llu; "
                        "sites 1..4 (%llu, %llu, %llu, %llu); GPU child const+0xc fix: %llu done, "
                        "%llu cb not bound, %llu mode1\n",
                        (unsigned long long)g_stats.parent_exact.exchange(0),
                        (unsigned long long)g_stats.parent_min.exchange(0),
                        (unsigned long long)g_stats.parent_bound.exchange(0),
                        (unsigned long long)g_stats.parent_zero.exchange(0),
                        (unsigned long long)g_stats.parent_const.exchange(0),
                        (unsigned long long)g_stats.parent_sites[1].exchange(0),
                        (unsigned long long)g_stats.parent_sites[2].exchange(0),
                        (unsigned long long)g_stats.parent_sites[3].exchange(0),
                        (unsigned long long)g_stats.parent_sites[4].exchange(0),
                        (unsigned long long)g_stats.childfix_done.exchange(0),
                        (unsigned long long)g_stats.childfix_missed.exchange(0),
                        (unsigned long long)g_stats.childfix_mode1.exchange(0));
            std::printf("  particle const blocks bound: by compute %llu, by graphics %llu",
                        (unsigned long long)g_cb_bind_compute.exchange(0),
                        (unsigned long long)g_cb_bind_graphics.exchange(0));
            std::vector<std::pair<uint32_t, uint64_t>> gs(g_cb_graphics_shaders.begin(),
                                                          g_cb_graphics_shaders.end());
            std::sort(gs.begin(), gs.end(),
                      [](const auto& a, const auto& b) { return a.second > b.second; });
            for (size_t i = 0; i < gs.size() && i < 8; ++i) {
                std::printf("%s%08x x%llu", i ? ", " : " (graphics shaders: ", gs[i].first,
                            (unsigned long long)gs[i].second);
            }
            std::printf("%s\n", gs.empty() ? "" : ")");
            g_cb_graphics_shaders.clear();
            std::printf("  particle output buffers (B out) bound: by compute %llu, by graphics %llu",
                        (unsigned long long)g_bout_bind_compute.exchange(0),
                        (unsigned long long)g_bout_bind_graphics.exchange(0));
            std::vector<std::pair<uint32_t, uint64_t>> bs(g_bout_graphics_shaders.begin(),
                                                          g_bout_graphics_shaders.end());
            std::sort(bs.begin(), bs.end(),
                      [](const auto& a, const auto& b) { return a.second > b.second; });
            for (size_t i = 0; i < bs.size() && i < 8; ++i) {
                std::printf("%s%08x x%llu", i ? ", " : " (graphics shaders: ", bs[i].first,
                            (unsigned long long)bs[i].second);
            }
            std::printf("%s\n", bs.empty() ? "" : ")");
            g_bout_graphics_shaders.clear();
        }
        std::pair<uint64_t, uint64_t> top[3] = {};
        for (const auto& [obj, sys] : g_systems) {
            for (int i = 0; i < 3; ++i) {
                if (sys.last_bound > top[i].second) {
                    for (int j = 2; j > i; --j) {
                        top[j] = top[j - 1];
                    }
                    top[i] = {obj, sys.last_bound};
                    break;
                }
            }
        }
        for (const auto& [obj, b] : top) {
            if (!obj) {
                continue;
            }
            const System& sys = g_systems[obj];
            std::printf("  system %llx bound %llu, last frames (spawns/GPU count):",
                        (unsigned long long)obj, (unsigned long long)b);
            for (int k = 1; k <= 6 && sys.next_seq >= uint32_t(k); ++k) {
                const Slot& sl = sys.slots[(sys.next_seq - k) % kSlots];
                uint32_t live = 0;
                std::memcpy(&live, sl.data + 4, 4);
                if (sl.have) {
                    std::printf(" %u/%u", sl.spawns, live);
                } else {
                    std::printf(" %u/-", sl.spawns);
                }
            }
            std::printf("\n");
        }
    }
    std::fflush(stdout);
}

} // namespace

extern "C" int orbisgpu_ps_enabled(void) {
    static const int on = [] {
        const char* e = std::getenv("ORBIS_PARTICLE_SHADOW");
        const int v = (e && (e[0] == '1' || e[0] == '2')) ? e[0] - '0' : 0;
        if (v) {
            std::printf("GPU: particle shadow level %d (ORBIS_PARTICLE_SHADOW): GPU particle records "
                        "copied to the host after each dispatch, no waits%s\n",
                        v,
                        v >= 2 ? "; the engine's live-count read uses an upper bound from the copies "
                                 "and B out is zero-filled on the GPU"
                               : " (diagnostic only)");
            std::fflush(stdout);
        }
        return v;
    }();
    return on;
}

extern "C" void orbisgpu_ps_note_record(uint64_t obj, uint64_t record, uint32_t reg_total) {
    if (!record) {
        return;
    }
    // This frame's new particles: the constant block holds total (+4) and the old count the engine
    // used this frame (+8: the GPU's count, or the shadow's bound at level 2), written at
    // +0x3f008e / +0x3f00d6 before the carve. (r13d at the carve is the total, not the spawns: the
    // B out sizing at +0x3f025f moved it there.)
    (void)reg_total;
    // Consume per-thread pending parent from site 1 (+0x3effe3) in this same FUN_003efde0 call.
    const PendingChild pc = tls_pending_child;
    tls_pending_child = PendingChild{};

    uint32_t spawns = 0;
    const uint64_t cb = read_guest_u64(obj + 0xe8);
    // this frame's constant block, as the CPU just wrote it (the CPU rewrites the same block next
    // frame, possibly before the renderer has bound this frame's copy)
    uint8_t snap[kCbSnap] = {};
    bool snapped = false;
    if (cb) {
        if (const uint8_t* p = umm_phys_backing(cb, kCbSnap)) {
            std::memcpy(snap, p, kCbSnap);
        } else {
            std::memcpy(snap, reinterpret_cast<const void*>(cb), kCbSnap);
        }
        snapped = true;
    }
    if (cb) {
        const uint64_t tot_old = read_guest_u64(cb + 4); // +4 total, +8 old
        const uint32_t total = static_cast<uint32_t>(tot_old), old = static_cast<uint32_t>(tot_old >> 32);
        spawns = total > old ? total - old : 0;
    }
    const uint64_t params = read_guest_u64(obj + 0x28);
    const uint32_t stride = params ? static_cast<uint32_t>(read_guest_u64(params + 0x88)) : 0;
    const bool mode1 = params ? (static_cast<uint32_t>(read_guest_u64(params + 0x100)) == 1) : false;
    const bool has_parent_param =
        params ? (read_guest_u64(params + 0x108) != ~0ull) : false;
    uint32_t cb_parent = 0;
    if (snapped) {
        std::memcpy(&cb_parent, snap + 12, 4);
    }
    const bool match_child = pc.parent_obj && pc.parent_ain && pc.returned &&
                             has_parent_param && cb_parent == pc.returned;
    {
        std::scoped_lock lk{g_mutex};
        if (pc.parent_obj) {
            g_systems[pc.parent_obj].is_parent = true; // before `sys`: the insert may rehash
        }
        System& sys = g_systems[obj];
        const uint32_t seq = sys.next_seq++;
        Slot& sl = sys.slots[seq % kSlots];
        sl = Slot{};
        sl.seq = seq;
        sl.record = record;
        sl.spawns = spawns;
        sl.cb = cb;
        if (snapped) {
            std::memcpy(sl.cb_snap, snap, kCbSnap);
            sl.cb_snapped = true;
        }
        if (sys.pending_bout) {
            sl.bout = sys.pending_bout;
            sl.bout_bytes = sys.pending_bout_bytes;
            sys.pending_bout = 0;
            sl.stride = stride;
            sl.mode1 = mode1;
            if (g_bouts.size() > 200000) {
                g_bouts.clear();
            }
            g_bouts[sl.bout] = {obj, seq, record, sl.bout_bytes};
        }
        if (match_child) {
            uint64_t prec = 0;
            const auto pit = g_systems.find(pc.parent_obj);
            if (pit != g_systems.end()) {
                const System& psys = pit->second;
                for (uint32_t k = 1; k <= kSlots && psys.next_seq >= k; ++k) {
                    const Slot& psl = psys.slots[(psys.next_seq - k) % kSlots];
                    if (psl.seq == psys.next_seq - k && psl.bout == pc.parent_ain && psl.record) {
                        prec = psl.record;
                        break;
                    }
                }
            }
            if (!prec) {
                const auto bit = g_bouts.find(pc.parent_ain);
                if (bit != g_bouts.end() && bit->second.obj == pc.parent_obj) {
                    prec = bit->second.record;
                }
            }
            if (prec) {
                sl.is_child = true;
                sl.parent_bout = pc.parent_ain;
                sl.parent_record = prec;
            }
        }
        if (cb) {
            if (g_cbs.size() > 200000) {
                g_cbs.clear();
            }
            g_cbs[cb] = 1;
        }
        g_records[record] = {obj, seq}; // a recycled address now belongs to this system and frame
    }
    g_stats.noted.fetch_add(1, std::memory_order_relaxed);
    maybe_print();
}

extern "C" void orbisgpu_ps_check_read(uint64_t obj, uint32_t value) {
    g_stats.reads.fetch_add(1, std::memory_order_relaxed);
    const uint64_t record = read_guest_u64(obj + 0xf0);
    {
        std::scoped_lock lk{g_mutex};
        const auto it = g_records.find(record);
        if (it == g_records.end() || it->second.obj != obj) {
            g_stats.unknown_record.fetch_add(1, std::memory_order_relaxed);
        } else {
            // This frame's read is kept with its record; the check is one frame later, on the
            // previous record, whose captures have all landed by then (what the patches will use).
            System& sys = g_systems[obj];
            const uint32_t seq = it->second.seq;
            Slot& sl = sys.slots[seq % kSlots];
            if (sl.seq == seq) {
                sl.game_read = true;
                sl.game_value = value;
            }
            const Slot& prev = sys.slots[(seq + kSlots - 1) % kSlots];
            if (seq == 0 || prev.seq != seq - 1 || !prev.game_read) {
                g_stats.unknown_record.fetch_add(1, std::memory_order_relaxed);
            } else if (!prev.have) {
                g_stats.not_yet.fetch_add(1, std::memory_order_relaxed);
            } else {
                uint32_t live = 0;
                std::memcpy(&live, prev.data + 4, 4);
                (live == prev.game_value ? g_stats.match : g_stats.mismatch)
                    .fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    maybe_print();
}

extern "C" void orbisgpu_wait_commands_processed(void); // gnmdriver.cpp

extern "C" uint32_t orbisgpu_ps_bound(uint64_t obj, uint64_t record) {
    // Command-processor sync (ORBIS_PS_SYNC=0: off): the original read waited for the GPU, which
    // also kept the CPU from rewriting particle inputs (constant blocks, emitter transforms, frame
    // constants at fixed addresses) before the renderer had recorded last frame's dispatches and
    // uploaded their inputs. Waiting only until the command processor has caught up keeps that
    // ordering without waiting for the GPU to execute anything.
    static const bool sync = [] {
        const char* e = std::getenv("ORBIS_PS_SYNC");
        return !(e && e[0] == '0');
    }();
    if (sync) {
        const auto t0 = std::chrono::steady_clock::now();
        orbisgpu_wait_commands_processed();
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        g_stats.sync_calls.fetch_add(1, std::memory_order_relaxed);
        g_stats.sync_us.fetch_add(static_cast<uint64_t>(us), std::memory_order_relaxed);
    }
    uint64_t bound = 0;
    {
        std::scoped_lock lk{g_mutex};
        const auto it = g_records.find(record);
        if (it == g_records.end() || it->second.obj != obj) {
            g_stats.bound_unknown.fetch_add(1, std::memory_order_relaxed);
            return 0xffffffffu;
        }
        System& sys = g_systems[obj];
        const uint32_t s = it->second.seq;
        Slot& cur = sys.slots[s % kSlots];
        if (cur.seq != s) {
            g_stats.bound_unknown.fetch_add(1, std::memory_order_relaxed);
            return 0xffffffffu;
        }
        cur.bounded = true; // the GPU-side const fix for the next record may use this one's count
        // live(s) <= live(j) + spawns(j+1..s) for any earlier record j whose true count we have:
        // particles only appear by spawning. Walk back to the newest captured record.
        uint64_t spawns = cur.spawns;
        bool done = false;
        for (uint32_t k = 1; k < kSlots - 1 && !done; ++k) {
            if (s < k) { // no earlier record: the system had no particles before
                bound = spawns;
                g_stats.bound_first.fetch_add(1, std::memory_order_relaxed);
                done = true;
                break;
            }
            const Slot& p = sys.slots[(s - k) % kSlots];
            if (p.seq != s - k) {
                break;
            }
            uint32_t live = 0;
            std::memcpy(&live, p.data + 4, 4);
            if (p.have && live <= kMaxLive) {
                bound = uint64_t{live} + spawns;
                g_stats.bound_from_prev.fetch_add(1, std::memory_order_relaxed);
                done = true;
                break;
            }
            spawns += p.spawns;
        }
        if (!done) { // no capture in reach: the previous bound was an upper bound too
            bound = sys.last_bound + cur.spawns;
            g_stats.bound_from_last.fetch_add(1, std::memory_order_relaxed);
        }
        if (bound > 0x7fffffffu) {
            bound = 0x7fffffffu;
        }
        sys.last_bound = bound;
        sys.last_read_seq = s;
        sys.has_read = true;
    }
    g_stats.bounds.fetch_add(1, std::memory_order_relaxed);
    g_stats.bound_sum.fetch_add(bound, std::memory_order_relaxed);
    maybe_print();
    // ORBIS_PS_EXACT=1 (bisection): all the bookkeeping above, but the engine gets the GPU's true
    // count (the cave's original load; run with that load on ORBIS_UMM_STALE_EXCLUDE).
    static const bool exact = [] {
        const char* e = std::getenv("ORBIS_PS_EXACT");
        return e && e[0] == '1';
    }();
    if (exact) {
        return 0xffffffffu;
    }
    // ORBIS_PS_WAIT=1 (bisection): the engine still gets the bound, but the CPU waits for the GPU
    // here as the original read did: a load of the record's live count from host code faults on
    // the GPU-written page and takes the normal (waiting) readback path. Counts vs timing.
    static const bool wait_gpu = [] {
        const char* e = std::getenv("ORBIS_PS_WAIT");
        return e && e[0] == '1';
    }();
    if (wait_gpu) {
        volatile uint32_t sink = *reinterpret_cast<volatile const uint32_t*>(record + 4);
        (void)sink;
    }
    return static_cast<uint32_t>(bound);
}

extern "C" int orbisgpu_ps_gpu_only(void) {
    // 2026-12-04: ORBIS_PS_GPU_ONLY=1 (level 2 only): child emitter counts are corrected on the GPU
    // alone; the four CPU child sites pass the engine's value through (see parent_count_site).
    static const int on = [] {
        const char* e = std::getenv("ORBIS_PS_GPU_ONLY");
        const int v = (orbisgpu_ps_enabled() >= 2 && e && e[0] == '1') ? 1 : 0;
        if (v) {
            std::printf("GPU: particle child counts GPU-only (ORBIS_PS_GPU_ONLY=1): no CPU-side "
                        "child estimates, ORBIS_PS_CHILD_SAFE / ORBIS_PS_GPU_CHILD=0 ignored\n");
            std::fflush(stdout);
        }
        return v;
    }();
    return on;
}

extern "C" int orbisgpu_ps_gpu_child_enabled(void) {
    // 2026-12-04: ORBIS_PS_GPU_CHILD (default on at level 2; =0 to fall back to ORBIS_PS_CHILD_SAFE)
    // lets site 1 give the CPU the generous bound so children size their outputs/dispatches for
    // all live parents, while the GPU patches child_cb+0x0c from the parent's true record right
    // before child dispatches. Forced on by ORBIS_PS_GPU_ONLY=1.
    static const int on = [] {
        const char* e = std::getenv("ORBIS_PS_GPU_CHILD");
        const int v = (orbisgpu_ps_enabled() >= 2 &&
                       (orbisgpu_ps_gpu_only() || !(e && e[0] == '0'))) ? 1 : 0;
        if (v) {
            std::printf("GPU: particle child GPU fix enabled (ORBIS_PS_GPU_CHILD, =0 to disable)\n");
            std::fflush(stdout);
        }
        return v;
    }();
    return on;
}

extern "C" uint32_t orbisgpu_ps_parent_count(uint64_t parent) {
    return orbisgpu_ps_parent_count_site(parent, 0);
}

extern "C" uint32_t orbisgpu_ps_parent_count_site(uint64_t parent, uint32_t site) {
    if (site < 5) {
        g_stats.parent_sites[site].fetch_add(1, std::memory_order_relaxed);
    }
    if (site == 1) {
        tls_pending_child = PendingChild{};
    }
    auto finish_site1 = [&](uint32_t ret) {
        if (site == 1 && ret > 0) {
            tls_pending_child.parent_obj = parent;
            tls_pending_child.parent_ain = read_guest_u64(parent + 0x100);
            tls_pending_child.returned = ret;
        }
        return ret;
    };
    // What the engine has in the parent's constant block: 0 (no record read this frame: the
    // game's own 0) or the shadow's bound.
    uint32_t in_const = 0;
    if (const uint64_t cb = read_guest_u64(parent + 0xe8)) {
        in_const = static_cast<uint32_t>(read_guest_u64(cb + 8));
    }
    if (!in_const) {
        g_stats.parent_zero.fetch_add(1, std::memory_order_relaxed);
        return finish_site1(0);
    }
    // 2026-12-04: ORBIS_PS_GPU_ONLY=1 (A/B of the GPU-side child fix alone): no CPU-side child
    // count at any site (no exact shadow value, no ORBIS_PS_CHILD_SAFE estimate). Every site gets
    // the engine's own value, as if unpatched; site 1 still records the parent so the renderer can
    // patch child_cb+0x0c from the parent's true record on the GPU (forced on, see
    // orbisgpu_ps_gpu_child_enabled).
    if (orbisgpu_ps_gpu_only()) {
        g_stats.parent_bound.fetch_add(1, std::memory_order_relaxed);
        return finish_site1(in_const);
    }
    std::scoped_lock lk{g_mutex};
    const auto it = g_systems.find(parent);
    // ORBIS_PS_CHILD_SHADOW=1 (bisection, with ORBIS_PS_EXACT=1): children get the shadow-based
    // count even though the engine's value is the true one
    static const bool force = [] {
        const char* e = std::getenv("ORBIS_PS_CHILD_SHADOW");
        return e && e[0] == '1';
    }();
    if (it == g_systems.end() || !it->second.has_read ||
        (!force && it->second.last_bound != in_const)) {
        g_stats.parent_const.fetch_add(1, std::memory_order_relaxed);
        return finish_site1(in_const); // not our bound: leave the engine's value
    }
    if (force) {
        in_const = static_cast<uint32_t>(it->second.last_bound); // what bound mode would have
    }
    const System& sys = it->second;
    const uint32_t s = sys.last_read_seq;
    const Slot& cur = sys.slots[s % kSlots];
    uint32_t live = 0;
    std::memcpy(&live, cur.data + 4, 4);
    if (cur.seq == s && cur.have && live <= kMaxLive) {
        g_stats.parent_exact.fetch_add(1, std::memory_order_relaxed);
        return finish_site1(live); // the GPU already finished the parent's last frame: exact
    }
    // 2026-12-04: when GPU child fix is active, site 1 (+0x3effe3) receives the upper bound
    // (`in_const`) so child B out & threadgroups cover all live parents; the GPU overwrites
    // child_cb+0x0c with the true count right before the child emitter dispatch runs.
    if (site == 1 && orbisgpu_ps_gpu_child_enabled()) {
        g_stats.parent_bound.fetch_add(1, std::memory_order_relaxed);
        return finish_site1(in_const);
    }
    // ORBIS_PS_CHILD_SAFE=1: without the exact count, the parent's spawns of that frame: its new
    // particles sit in place at the front of its buffer (slots 0..spawns-1) and are alive in their
    // first frame, so every sampled slot is a real particle (a dying parent's count can be far
    // below min(bound, previous)).
    // ORBIS_PS_CHILD_SAFE: 1 (default) spawns only, 2 predictive, 0 min(bound, previous).
    // Modes 0 and 2 can overshoot a dying parent's count; mode 1 avoids stretching at the cost
    // of thinner child emitters until exact GPU-side parent patching lands.
    // Predictive: spawns(s) + live(s-1) x survival, survival = the lower of the last two measured
    // frame-to-frame survival rates x 0.95 (errs low: a high count samples non-particles and
    // stretches children, a low one only thins them), capped at min(bound, live(s-1) + spawns(s)).
    static const int safe_mode = [] {
        const char* e = std::getenv("ORBIS_PS_CHILD_SAFE");
        return (e && e[0] >= '0' && e[0] <= '2') ? e[0] - '0' : 1;
    }();
    if (safe_mode == 1 && cur.seq == s) {
        g_stats.parent_min.fetch_add(1, std::memory_order_relaxed);
        return cur.spawns < in_const ? cur.spawns : in_const;
    }
    if (safe_mode == 2 && cur.seq == s) {
        auto live_of = [&](uint32_t k, uint32_t* out) {
            if (k > s || s - k >= kSlots - 1) {
                return false;
            }
            const Slot& sl = sys.slots[k % kSlots];
            uint32_t v = 0;
            std::memcpy(&v, sl.data + 4, 4);
            if (sl.seq != k || !sl.have || v > kMaxLive) {
                return false;
            }
            *out = v;
            return true;
        };
        uint32_t l1 = 0; // live(s-1): the last count we know for sure
        uint64_t pred = cur.spawns;
        if (s >= 1 && live_of(s - 1, &l1)) {
            // survival over frame k: (live(k) - spawns(k)) / live(k-1)
            double rate = -1.0;
            for (uint32_t k = s - 1; k + 2 >= s && k >= 1; --k) {
                uint32_t lk = 0, lp = 0;
                if (!live_of(k, &lk) || !live_of(k - 1, &lp) || lp == 0) {
                    continue;
                }
                const Slot& sk = sys.slots[k % kSlots];
                const double surv = double(lk > sk.spawns ? lk - sk.spawns : 0) / double(lp);
                rate = rate < 0 ? surv : std::min(rate, surv);
                if (k == 1) {
                    break;
                }
            }
            if (rate < 0) {
                rate = 0.5; // no history yet
            }
            rate = std::min(rate, 1.0) * 0.95;
            pred += static_cast<uint64_t>(double(l1) * rate);
            pred = std::min<uint64_t>(pred, uint64_t{l1} + cur.spawns);
        }
        pred = std::min<uint64_t>(pred, in_const);
        g_stats.parent_min.fetch_add(1, std::memory_order_relaxed);
        return static_cast<uint32_t>(pred);
    }
    const Slot& prev = sys.slots[(s + kSlots - 1) % kSlots];
    std::memcpy(&live, prev.data + 4, 4);
    if (s > 0 && prev.seq == s - 1 && prev.have && live <= kMaxLive) {
        g_stats.parent_min.fetch_add(1, std::memory_order_relaxed);
        return live < in_const ? live : in_const;
    }
    g_stats.parent_const.fetch_add(1, std::memory_order_relaxed);
    return in_const;
}

extern "C" void orbisgpu_ps_note_bout(uint64_t obj, uint64_t va, uint32_t size) {
    if (!va || !size) {
        return;
    }
    std::scoped_lock lk{g_mutex};
    System& sys = g_systems[obj];
    sys.pending_bout = va;
    sys.pending_bout_bytes = size;
    if (g_bouts.size() > 200000) {
        g_bouts.clear();
    }
    g_bouts[va] = {obj, 0, 0, size};
    if (g_fills.size() > 65536) { // never bound by a dispatch (should not happen): start over
        g_stats.fills_dropped.fetch_add(g_fills.size(), std::memory_order_relaxed);
        g_fills.clear();
    }
    g_fills[va] = size;
    g_stats.fills_noted.fetch_add(1, std::memory_order_relaxed);
}

namespace ParticleShadow {

bool ConstFixFor(uint64_t record_va, uint64_t* cb, uint64_t* prev_record) {
    std::scoped_lock lk{g_mutex};
    const auto it = g_records.find(record_va);
    if (it == g_records.end()) {
        return false;
    }
    System& sys = g_systems[it->second.obj];
    const uint32_t seq = it->second.seq;
    const Slot& cur = sys.slots[seq % kSlots];
    if (cur.seq != seq || seq == 0 || !cur.cb) {
        return false;
    }
    const Slot& prev = sys.slots[(seq - 1) % kSlots];
    if (prev.seq != seq - 1 || !prev.bounded) {
        return false; // this frame's old count was not the bound (no read, or the game's 0)
    }
    *cb = cur.cb;
    *prev_record = prev.record;
    return true;
}

bool TailFor(uint64_t record_va, TailInfo* out) {
    // 2026-12-04: ORBIS_PS_TAIL: 1 (default) only systems a child emitter has sampled (the fill
    // protects children reading a parent's buffer; ~300 of ~58k dispatches per 5 s), 2 every
    // system (the old behaviour, each fill a compute dispatch with two full barriers), 0 off.
    static const int tail_mode = [] {
        const char* e = std::getenv("ORBIS_PS_TAIL");
        return (e && e[0] >= '0' && e[0] <= '2') ? e[0] - '0' : 1;
    }();
    if (tail_mode == 0) {
        return false;
    }
    std::scoped_lock lk{g_mutex};
    const auto it = g_records.find(record_va);
    if (it == g_records.end()) {
        return false;
    }
    const System& sys = g_systems[it->second.obj];
    if (tail_mode == 1 && !sys.is_parent) {
        return false;
    }
    const uint32_t seq = it->second.seq;
    const Slot& sl = sys.slots[seq % kSlots];
    if (sl.seq != seq || !sl.bout || !sl.bout_bytes || !sl.stride || (sl.stride & 3) ||
        sl.stride > 4096) {
        return false;
    }
    *out = TailInfo{};
    out->bout = sl.bout;
    out->bytes = sl.bout_bytes;
    out->stride = sl.stride;
    if (seq > 0) {
        const Slot& p = sys.slots[(seq - 1) % kSlots];
        if (p.seq == seq - 1 && p.bout && p.bout_bytes && p.stride == sl.stride) {
            out->prev_record = p.record;
            out->prev_bout = p.bout;
            out->prev_bytes = p.bout_bytes;
        }
    }
    g_stats.tail_fills.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool IsBout(uint64_t va) {
    std::scoped_lock lk{g_mutex};
    return g_bouts.count(va) != 0;
}

bool SafeReadGuest(uint64_t va, void* out, uint32_t n) {
    if (const uint8_t* p = umm_phys_backing(va, n)) {
        std::memcpy(out, p, n);
        return true;
    }
    SIZE_T got = 0;
    return ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<LPCVOID>(va), out, n, &got) &&
           got == n;
}

namespace {
struct RaceRow {
    uint64_t checks = 0, mismatches = 0;
    uint32_t size = 0, first_off = 0, diff_bytes = 0;
};
std::mutex g_race_mutex;
std::unordered_map<uint64_t, RaceRow> g_race; // (hash << 32) | (binding << 1) | ring
} // namespace

void NoteRaceCheck(uint32_t pgm_hash, uint32_t binding, uint32_t size, bool ring,
                   const uint8_t* at_record, const uint8_t* at_gpu, uint32_t ignore_lo,
                   uint32_t ignore_hi) {
    uint32_t first = ~0u, diff = 0;
    for (uint32_t k = 0; k < size; ++k) {
        if (k >= ignore_lo && k < ignore_hi) {
            continue;
        }
        if (at_record[k] != at_gpu[k]) {
            ++diff;
            if (first == ~0u) {
                first = k;
            }
        }
    }
    std::scoped_lock lk{g_race_mutex};
    RaceRow& r = g_race[(uint64_t{pgm_hash} << 32) | (uint64_t{binding} << 1) | (ring ? 1 : 0)];
    ++r.checks;
    r.size = size;
    if (diff) {
        ++r.mismatches;
        r.first_off = first;
        r.diff_bytes = diff;
    }
    static auto last = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (now - last < std::chrono::seconds(5)) {
        return;
    }
    last = now;
    std::vector<std::pair<uint64_t, RaceRow>> v(g_race.begin(), g_race.end());
    std::sort(v.begin(), v.end(),
              [](const auto& a, const auto& b) { return a.second.mismatches > b.second.mismatches; });
    uint64_t checks = 0, mism = 0;
    for (const auto& e : v) {
        checks += e.second.checks;
        mism += e.second.mismatches;
    }
    std::printf("Particle input race (since start): %llu checks, %llu changed between recording and "
                "execution; top:",
                (unsigned long long)checks, (unsigned long long)mism);
    for (size_t i = 0; i < v.size() && i < 20 && v[i].second.mismatches; ++i) {
        const uint64_t k = v[i].first;
        std::printf(" cs %08x b%u (%u B, %s): %llu/%llu, e.g. %u bytes from +0x%x;",
                    static_cast<uint32_t>(k >> 32), static_cast<uint32_t>((k >> 1) & 0x7fffffff),
                    v[i].second.size, (k & 1) ? "ring" : "in place",
                    (unsigned long long)v[i].second.mismatches,
                    (unsigned long long)v[i].second.checks, v[i].second.diff_bytes,
                    v[i].second.first_off);
    }
    std::printf("\n");
    std::fflush(stdout);
}

bool CbSnapshotFor(uint64_t record_va, uint64_t* cb, uint8_t* out, uint32_t* len) {
    std::scoped_lock lk{g_mutex};
    const auto it = g_records.find(record_va);
    if (it == g_records.end()) {
        return false;
    }
    const Slot& sl = g_systems[it->second.obj].slots[it->second.seq % kSlots];
    if (sl.seq != it->second.seq || !sl.cb_snapped || !sl.cb) {
        return false;
    }
    *cb = sl.cb;
    std::memcpy(out, sl.cb_snap, kCbSnap);
    *len = kCbSnap;
    return true;
}

void NoteCbSnap(bool applied, bool guest_changed) {
    (applied ? g_stats.cbsnap_applied : g_stats.cbsnap_missed).fetch_add(1, std::memory_order_relaxed);
    if (guest_changed) {
        g_stats.cbsnap_guest_changed.fetch_add(1, std::memory_order_relaxed);
    }
}

uint32_t PrevLive(uint64_t record_va) {
    std::scoped_lock lk{g_mutex};
    const auto it = g_records.find(record_va);
    if (it == g_records.end() || it->second.seq == 0) {
        return ~0u;
    }
    const System& sys = g_systems[it->second.obj];
    const Slot& p = sys.slots[(it->second.seq - 1) % kSlots];
    if (p.seq != it->second.seq - 1 || !p.have) {
        return ~0u;
    }
    uint32_t live = 0;
    std::memcpy(&live, p.data + 4, 4);
    return live;
}

// cumulative over the run: shader -> {instances scanned, NaN positions}
std::mutex g_nan_mutex;
std::unordered_map<uint32_t, std::pair<uint64_t, uint64_t>> g_nan_by_shader;

void AnalyzeInstances(const uint8_t* rec, const uint8_t* inst, uint32_t prev_live, uint32_t pgm_hash) {
    {
        uint32_t r3 = 0;
        std::memcpy(&r3, rec + 12, 4);
        const uint32_t nn = r3 < 64 ? r3 : 64;
        uint64_t nan_pos = 0;
        for (uint32_t k = 0; k < nn; ++k) {
            float p[3];
            std::memcpy(p, inst + k * 96, 12);
            nan_pos += (p[0] != p[0] || p[1] != p[1] || p[2] != p[2]) ? 1 : 0;
        }
        std::scoped_lock lk{g_nan_mutex};
        auto& e = g_nan_by_shader[pgm_hash];
        e.first += nn;
        e.second += nan_pos;
        static auto last = std::chrono::steady_clock::now();
        const auto now = std::chrono::steady_clock::now();
        if (now - last >= std::chrono::seconds(5)) {
            last = now;
            std::vector<std::pair<uint32_t, std::pair<uint64_t, uint64_t>>> v;
            for (const auto& kv : g_nan_by_shader) {
                if (kv.second.second) {
                    v.push_back(kv);
                }
            }
            std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) {
                return a.second.second > b.second.second;
            });
            std::printf("Particle NaN positions since start (shader: NaN / scanned):");
            for (size_t i = 0; i < v.size() && i < 10; ++i) {
                std::printf(" %08x %llu/%llu", v[i].first, (unsigned long long)v[i].second.second,
                            (unsigned long long)v[i].second.first);
            }
            std::printf("%s\n", v.empty() ? " none" : "");
            std::fflush(stdout);
        }
    }
    uint32_t r[4];
    std::memcpy(r, rec, 16);
    const bool extra = r[0] == 0 && prev_live == 0; // a frame the original would not run
    const uint32_t n = r[3] < 64 ? r[3] : 64;
    auto& s = g_stats;
    s.inst_dispatches.fetch_add(1, std::memory_order_relaxed);
    if (extra) {
        s.inst_extra_frames.fetch_add(1, std::memory_order_relaxed);
        s.inst_extra_instances.fetch_add(r[3], std::memory_order_relaxed);
    }
    // Location-independent outliers: instances far from their own system's median position (the
    // absolute |value| test below depends on where in the world the effect is).
    if (n >= 4) {
        float xs[64], ys[64], zs[64];
        for (uint32_t k = 0; k < n; ++k) {
            float p[3];
            std::memcpy(p, inst + k * 96, 12);
            xs[k] = p[0];
            ys[k] = p[1];
            zs[k] = p[2];
        }
        float m[3];
        float* axes[3] = {xs, ys, zs};
        for (int a = 0; a < 3; ++a) {
            float tmp[64];
            std::memcpy(tmp, axes[a], n * sizeof(float));
            std::nth_element(tmp, tmp + n / 2, tmp + n);
            m[a] = tmp[n / 2];
        }
        for (uint32_t k = 0; k < n; ++k) {
            const float dx = xs[k] - m[0], dy = ys[k] - m[1], dz = zs[k] - m[2];
            const float d = std::max({dx < 0 ? -dx : dx, dy < 0 ? -dy : dy, dz < 0 ? -dz : dz});
            if (!(d <= 5000.f)) { // also catches NaN
                if (s.inst_outlier.fetch_add(1, std::memory_order_relaxed) < 6) {
                    uint32_t rr[4];
                    std::memcpy(rr, rec, 16);
                    std::printf("  outlier instance: cs %08x rec dword0..3 %u %u %u %u, prev live %d, "
                                "instance %u of %u at (%g %g %g), system median (%g %g %g)\n",
                                pgm_hash, rr[0], rr[1], rr[2], rr[3],
                                prev_live == ~0u ? -1 : int(prev_live), k, r[3], xs[k], ys[k],
                                zs[k], m[0], m[1], m[2]);
                    std::fflush(stdout);
                }
            }
        }
    }
    for (uint32_t k = 0; k < n; ++k) {
        float f[24];
        std::memcpy(f, inst + k * 96, 96);
        const bool origin = f[0] == 0.f && f[1] == 0.f && f[2] == 0.f;
        const bool placeholder = origin && f[12] == 1.f && f[13] == 1.f && f[14] == 1.f;
        float mx = 0.f;
        bool bad = false;
        for (int j = 0; j < 16; ++j) {
            if (j == 3) {
                continue; // flags
            }
            const float v = f[j];
            if (v != v || v > 3.0e38f || v < -3.0e38f) {
                bad = true;
            } else {
                const float a = v < 0.f ? -v : v;
                mx = a > mx ? a : mx;
            }
        }
        s.inst_scanned.fetch_add(1, std::memory_order_relaxed);
        if (placeholder) {
            s.inst_placeholder.fetch_add(1, std::memory_order_relaxed);
        } else if (origin) {
            s.inst_origin.fetch_add(1, std::memory_order_relaxed);
        }
        if (bad) {
            s.inst_nan.fetch_add(1, std::memory_order_relaxed);
        } else if (mx > 1.0e5f) {
            // the first few per 5 s, in full: which system, which frame, what the instance holds
            if (s.inst_huge.fetch_add(1, std::memory_order_relaxed) < 0) { // dump off: location-dependent
                uint32_t rr[12];
                std::memcpy(rr, rec, 48);
                std::printf("  huge instance: cs %08x rec dword0..3 %u %u %u %u, prev live %d, "
                            "instance %u of %u:",
                            pgm_hash, rr[0], rr[1], rr[2], rr[3],
                            prev_live == ~0u ? -1 : int(prev_live), k, r[3]);
                for (int j = 0; j < 24; ++j) {
                    std::printf(" %g", f[j]);
                }
                std::printf("\n");
                std::fflush(stdout);
            }
        }
    }
}

void NoteBufferBind(uint64_t va, uint32_t pgm_hash, bool compute) {
    if (!va) {
        return;
    }
    std::scoped_lock lk{g_mutex};
    if (g_bouts.count(va)) {
        if (compute) {
            g_bout_bind_compute.fetch_add(1, std::memory_order_relaxed);
        } else {
            g_bout_bind_graphics.fetch_add(1, std::memory_order_relaxed);
            ++g_bout_graphics_shaders[pgm_hash];
        }
        return;
    }
    if (!g_cbs.count(va)) {
        return;
    }
    if (compute) {
        g_cb_bind_compute.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_cb_bind_graphics.fetch_add(1, std::memory_order_relaxed);
        ++g_cb_graphics_shaders[pgm_hash];
    }
}

void NoteConstFix(bool done) {
    (done ? g_stats.constfix_done : g_stats.constfix_missed).fetch_add(1, std::memory_order_relaxed);
}

bool ChildFixFor(uint64_t record_va, const uint64_t* buf_vas, uint32_t num_bufs,
                 ChildFixInfo* out) {
    std::scoped_lock lk{g_mutex};
    const auto it = g_records.find(record_va);
    if (it == g_records.end()) {
        return false;
    }
    const Slot& sl = g_systems[it->second.obj].slots[it->second.seq % kSlots];
    if (sl.seq != it->second.seq || !sl.is_child || !sl.cb || !sl.parent_bout ||
        !sl.parent_record) {
        return false;
    }
    for (uint32_t k = 0; k < num_bufs; ++k) {
        if (buf_vas[k] == sl.parent_bout) {
            out->cb = sl.cb;
            out->parent_record = sl.parent_record;
            out->parent_bout = sl.parent_bout;
            out->mode1 = sl.mode1;
            return true;
        }
    }
    return false;
}

void NoteChildFix(bool done, bool mode1) {
    (done ? g_stats.childfix_done : g_stats.childfix_missed).fetch_add(1, std::memory_order_relaxed);
    if (mode1) {
        g_stats.childfix_mode1.fetch_add(1, std::memory_order_relaxed);
    }
}

bool TakeFill(uint64_t va, uint32_t* size) {
    std::scoped_lock lk{g_mutex};
    const auto it = g_fills.find(va);
    if (it == g_fills.end()) {
        return false;
    }
    *size = it->second;
    g_fills.erase(it);
    g_stats.fills_done.fetch_add(1, std::memory_order_relaxed);
    g_stats.fill_bytes.fetch_add(*size, std::memory_order_relaxed);
    return true;
}

bool Enabled() {
    return orbisgpu_ps_enabled() != 0;
}

bool Watched(uint64_t va) {
    std::scoped_lock lk{g_mutex};
    return g_records.count(va) != 0;
}

void OnCaptured(uint64_t va, const uint8_t* data) {
    {
        std::scoped_lock lk{g_mutex};
        const auto it = g_records.find(va);
        if (it == g_records.end()) {
            g_stats.captured_unknown.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        Slot& sl = g_systems[it->second.obj].slots[it->second.seq % kSlots];
        if (sl.seq != it->second.seq) {
            g_stats.captured_unknown.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        std::memcpy(sl.data, data, 48);
        sl.have = true;
    }
    g_stats.captured.fetch_add(1, std::memory_order_relaxed);
}

} // namespace ParticleShadow
