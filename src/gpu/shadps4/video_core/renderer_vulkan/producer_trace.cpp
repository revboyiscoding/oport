// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "video_core/renderer_vulkan/producer_trace.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "orbis_toggles.h"

namespace ProducerTrace {
namespace {

using Clock = std::chrono::steady_clock;

constexpr uint64_t BLOCK_SHIFT = 16;
/// Blocks looked up per binding (16 MiB): larger bindings are judged by their first 16 MiB.
constexpr uint64_t BLOCKS_PER_BINDING = 256;
/// Recorded dispatches kept for the submitted / finished / read times.
constexpr size_t RECENT_MAX = 512;
constexpr size_t OUTPUTS_MAX = 8;

/// The last GPU writer of a 64 KiB block.
struct Writer {
    uint32_t shader = 0;
    char kind = 0;
    uint64_t frame = 0;
    int64_t t_us = 0;
};

/// One dispatch of a watched producer.
struct Instance {
    uint32_t hash = 0;
    uint64_t frame = 0;
    uint64_t tick = 0;
    int64_t t_parse = 0, t_record = 0, t_submit = 0, t_done = 0, t_read = 0;
    uint32_t inputs = 0, in_cpu = 0, in_old_gpu = 0, in_same_gpu = 0;
    Writer newest_same{};
    int64_t newest_cpu_write = 0;
    std::pair<uint64_t, uint64_t> outputs[OUTPUTS_MAX]{};
    uint32_t num_outputs = 0;
    bool counted_done = false;
};

/// Per producer and 5 s window: the input mix and the timeline gaps (ms).
struct Window {
    uint64_t dispatches = 0, inputs = 0, in_cpu = 0, in_old_gpu = 0, in_same_gpu = 0;
    std::vector<double> parse_to_record, record_to_submit, submit_to_done, cpu_write_age,
        same_gpu_age, done_to_read;
    uint64_t reads = 0, reads_before_done = 0;
    std::map<std::pair<uint32_t, char>, uint64_t> same_writers;
};

struct State {
    std::mutex mutex;
    std::vector<uint32_t> hashes;
    std::unordered_map<uint64_t, Writer> gpu_writers;
    std::unordered_map<uint64_t, int64_t> cpu_writes;
    std::map<uint32_t, std::deque<int64_t>> parsed;
    std::deque<Instance> recent;
    std::map<uint32_t, Instance*> recording;
    std::map<uint32_t, Window> windows;
    int64_t last_report = 0;
    int samples_printed = 0;
};

/// Microseconds on the steady clock.
int64_t NowUs() {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch())
        .count();
}

/// The trace state (hash list read once from ORBIS_PRODUCER_TRACE).
State& Get() {
    static State* state = [] {
        auto* s = new State;
        const char* e = std::getenv("ORBIS_PRODUCER_TRACE");
        while (e && *e) {
            char* end = nullptr;
            const unsigned long h = std::strtoul(e, &end, 16);
            if (end == e) {
                break;
            }
            s->hashes.push_back(static_cast<uint32_t>(h));
            e = (*end == ',') ? end + 1 : end;
        }
        if (!s->hashes.empty()) {
            std::printf("Producer trace: watching %zu compute shaders (ORBIS_PRODUCER_TRACE)\n",
                        s->hashes.size());
            std::fflush(stdout);
        }
        return s;
    }();
    return *state;
}

/// True when `hash` is a watched producer.
bool Watched(const State& s, uint64_t hash) {
    return std::find(s.hashes.begin(), s.hashes.end(), static_cast<uint32_t>(hash)) !=
           s.hashes.end();
}

/// The median of `v` (0 when empty).
double Median(std::vector<double> v) {
    if (v.empty()) {
        return 0.0;
    }
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

/// The largest value of `v` (0 when empty).
double Max(const std::vector<double>& v) {
    return v.empty() ? 0.0 : *std::max_element(v.begin(), v.end());
}

/// Classifies one input binding of `inst` from the writers of its blocks. Caller holds the mutex.
void ClassifyInput(State& s, Instance& inst, uint64_t addr, uint64_t size) {
    const uint64_t first = addr >> BLOCK_SHIFT;
    const uint64_t last = std::min((addr + std::max<uint64_t>(size, 1) - 1) >> BLOCK_SHIFT,
                                   first + BLOCKS_PER_BINDING - 1);
    bool any_gpu = false, same = false;
    for (uint64_t b = first; b <= last; ++b) {
        if (const auto it = s.gpu_writers.find(b); it != s.gpu_writers.end()) {
            any_gpu = true;
            if (it->second.frame == inst.frame) {
                same = true;
                if (it->second.t_us > inst.newest_same.t_us) {
                    inst.newest_same = it->second;
                }
            }
        }
        if (const auto it = s.cpu_writes.find(b); it != s.cpu_writes.end()) {
            inst.newest_cpu_write = std::max(inst.newest_cpu_write, it->second);
        }
    }
    ++inst.inputs;
    if (same) {
        ++inst.in_same_gpu;
    } else if (any_gpu) {
        ++inst.in_old_gpu;
    } else {
        ++inst.in_cpu;
    }
}

/// Adds a finished instance's input mix and record-side gaps to its window. Caller holds the mutex.
void CountRecorded(State& s, const Instance& inst) {
    Window& w = s.windows[inst.hash];
    ++w.dispatches;
    w.inputs += inst.inputs;
    w.in_cpu += inst.in_cpu;
    w.in_old_gpu += inst.in_old_gpu;
    w.in_same_gpu += inst.in_same_gpu;
    if (inst.t_parse) {
        w.parse_to_record.push_back((inst.t_record - inst.t_parse) / 1000.0);
    }
    if (inst.newest_cpu_write) {
        w.cpu_write_age.push_back((inst.t_record - inst.newest_cpu_write) / 1000.0);
    }
    if (inst.newest_same.shader || inst.newest_same.kind) {
        w.same_gpu_age.push_back((inst.t_record - inst.newest_same.t_us) / 1000.0);
        ++w.same_writers[{inst.newest_same.shader, inst.newest_same.kind}];
    }
}

/// One dispatch in full (the first few of the run), for reading the timeline directly.
void PrintSample(const Instance& inst) {
    std::printf("Producer %08x sample: frame %llu, %u inputs (CPU %u, earlier frame %u, this frame "
                "%u), newest this-frame writer %08x %c %.2f ms before record, newest CPU write "
                "%.2f ms before; parse->record %.2f ms, record->submit %.2f ms, submit->GPU done "
                "%.2f ms\n",
                inst.hash, (unsigned long long)inst.frame, inst.inputs, inst.in_cpu,
                inst.in_old_gpu, inst.in_same_gpu, inst.newest_same.shader,
                inst.newest_same.kind ? inst.newest_same.kind : '-',
                inst.newest_same.t_us ? (inst.t_record - inst.newest_same.t_us) / 1000.0 : 0.0,
                inst.newest_cpu_write ? (inst.t_record - inst.newest_cpu_write) / 1000.0 : 0.0,
                inst.t_parse ? (inst.t_record - inst.t_parse) / 1000.0 : 0.0,
                (inst.t_submit - inst.t_record) / 1000.0, (inst.t_done - inst.t_submit) / 1000.0);
}

/// Prints and clears the 5 s windows. Caller holds the mutex.
void Report(State& s) {
    for (auto& [hash, w] : s.windows) {
        if (!w.dispatches && !w.reads) {
            continue;
        }
        const double in = w.inputs ? 100.0 / double(w.inputs) : 0.0;
        std::printf("Producer %08x (5 s): %llu dispatches; inputs %llu: CPU data %.0f%%, earlier "
                    "frame GPU %.0f%%, this frame GPU %.0f%%\n",
                    hash, (unsigned long long)w.dispatches, (unsigned long long)w.inputs,
                    w.in_cpu * in, w.in_old_gpu * in, w.in_same_gpu * in);
        std::printf("  newest input write before record: CPU median %.2f ms (min %.2f), this-frame "
                    "GPU median %.2f ms (min %.2f); this-frame writers:",
                    Median(w.cpu_write_age),
                    w.cpu_write_age.empty() ? 0.0 : *std::min_element(w.cpu_write_age.begin(), w.cpu_write_age.end()),
                    Median(w.same_gpu_age),
                    w.same_gpu_age.empty() ? 0.0 : *std::min_element(w.same_gpu_age.begin(), w.same_gpu_age.end()));
        for (const auto& [key, n] : w.same_writers) {
            std::printf(" %08x %c x%llu", key.first, key.second, (unsigned long long)n);
        }
        std::printf("\n  timeline ms (median / max): parse->record %.2f / %.2f, record->submit "
                    "%.2f / %.2f, submit->GPU done %.2f / %.2f, GPU done->CPU read %.2f / %.2f; "
                    "CPU reads %llu, before GPU done %llu\n",
                    Median(w.parse_to_record), Max(w.parse_to_record), Median(w.record_to_submit),
                    Max(w.record_to_submit), Median(w.submit_to_done), Max(w.submit_to_done),
                    Median(w.done_to_read), Max(w.done_to_read), (unsigned long long)w.reads,
                    (unsigned long long)w.reads_before_done);
        w = Window{};
    }
    std::fflush(stdout);
}

} // namespace

bool On() {
    return !Get().hashes.empty();
}

void NoteGpuWrite(uint64_t shader, char kind, uint64_t addr, uint64_t size) {
    ReadbackCensus::NoteGpuWrite(shader, kind, addr, size);
    if (!On() || !addr) {
        return;
    }
    State& s = Get();
    const Writer w{static_cast<uint32_t>(shader), kind,
                   OrbisStats::gpu_frames.load(std::memory_order_relaxed), NowUs()};
    const uint64_t first = addr >> BLOCK_SHIFT;
    const uint64_t last = std::min((addr + std::max<uint64_t>(size, 1) - 1) >> BLOCK_SHIFT,
                                   first + BLOCKS_PER_BINDING - 1);
    std::scoped_lock lock{s.mutex};
    for (uint64_t b = first; b <= last; ++b) {
        s.gpu_writers[b] = w;
    }
}

void NoteCpuAccess(uint64_t addr, bool is_write) {
    if (!On()) {
        return;
    }
    State& s = Get();
    const int64_t now = NowUs();
    std::scoped_lock lock{s.mutex};
    if (is_write) {
        s.cpu_writes[addr >> BLOCK_SHIFT] = now;
        return;
    }
    for (auto it = s.recent.rbegin(); it != s.recent.rend(); ++it) {
        for (uint32_t i = 0; i < it->num_outputs; ++i) {
            if (addr < it->outputs[i].first || addr >= it->outputs[i].first + it->outputs[i].second) {
                continue;
            }
            if (it->t_read) {
                return;
            }
            it->t_read = now;
            Window& w = s.windows[it->hash];
            ++w.reads;
            if (!it->t_done) {
                ++w.reads_before_done;
            } else {
                w.done_to_read.push_back((now - it->t_done) / 1000.0);
            }
            return;
        }
    }
}

void NoteParse(uint64_t hash) {
    if (!On()) {
        return;
    }
    State& s = Get();
    if (!Watched(s, hash)) {
        return;
    }
    std::scoped_lock lock{s.mutex};
    auto& q = s.parsed[static_cast<uint32_t>(hash)];
    q.push_back(NowUs());
    if (q.size() > 256) {
        q.pop_front();
    }
}

void BeginRecord(uint64_t hash) {
    if (!On()) {
        return;
    }
    State& s = Get();
    if (!Watched(s, hash)) {
        return;
    }
    std::scoped_lock lock{s.mutex};
    Instance inst;
    inst.hash = static_cast<uint32_t>(hash);
    inst.frame = OrbisStats::gpu_frames.load(std::memory_order_relaxed);
    inst.t_record = NowUs();
    if (auto& q = s.parsed[inst.hash]; !q.empty()) {
        inst.t_parse = q.front();
        q.pop_front();
    }
    s.recent.push_back(inst);
    if (s.recent.size() > RECENT_MAX) {
        for (auto& [h, p] : s.recording) {
            if (p == &s.recent.front()) {
                p = nullptr;
            }
        }
        s.recent.pop_front();
    }
    s.recording[inst.hash] = &s.recent.back();
}

void NoteBinding(uint64_t shader, bool compute, uint64_t addr, uint64_t size, bool written) {
    ReadbackCensus::NoteBinding(shader, compute, addr, size, written);
    if (!On() || !addr) {
        return;
    }
    if (written) {
        NoteGpuWrite(shader, compute ? 'C' : 'D', addr, size);
    }
    State& s = Get();
    if (!Watched(s, shader)) {
        return;
    }
    std::scoped_lock lock{s.mutex};
    const auto it = s.recording.find(static_cast<uint32_t>(shader));
    if (it == s.recording.end() || !it->second) {
        return;
    }
    Instance& inst = *it->second;
    if (written) {
        if (inst.num_outputs < OUTPUTS_MAX) {
            inst.outputs[inst.num_outputs++] = {addr, size};
        }
        return;
    }
    ClassifyInput(s, inst, addr, size);
}

void EndRecord(uint64_t tick) {
    if (!On()) {
        return;
    }
    State& s = Get();
    std::scoped_lock lock{s.mutex};
    for (auto& [hash, p] : s.recording) {
        if (p && !p->tick) {
            p->tick = tick;
        }
    }
}

void Poll(const std::function<Clock::time_point(uint64_t)>& submit_time,
          const std::function<bool(uint64_t)>& is_free) {
    if (!On()) {
        return;
    }
    State& s = Get();
    const int64_t now = NowUs();
    std::scoped_lock lock{s.mutex};
    for (auto& inst : s.recent) {
        if (!inst.tick || inst.t_done) {
            continue;
        }
        if (!inst.t_submit) {
            const auto t = submit_time(inst.tick);
            if (t != Clock::time_point{}) {
                inst.t_submit =
                    std::chrono::duration_cast<std::chrono::microseconds>(t.time_since_epoch()).count();
            }
        }
        if (inst.t_submit && is_free(inst.tick)) {
            inst.t_done = now;
            CountRecorded(s, inst);
            Window& w = s.windows[inst.hash];
            w.record_to_submit.push_back((inst.t_submit - inst.t_record) / 1000.0);
            w.submit_to_done.push_back((inst.t_done - inst.t_submit) / 1000.0);
            if (s.samples_printed < 6 && inst.frame > 600) {
                ++s.samples_printed;
                PrintSample(inst);
            }
        }
    }
    if (!s.last_report) {
        s.last_report = now;
    } else if (now - s.last_report >= 5000000) {
        s.last_report = now;
        Report(s);
    }
}

} // namespace ProducerTrace

// ---- ReadbackCensus (ORBIS_UMM_CENSUS=1, see producer_trace.h) ----
extern "C" const char* guest_module_of(uint64_t address, uint64_t* base, uint64_t* end);

namespace ReadbackCensus {
namespace {

constexpr uint64_t BLOCK_SHIFT = 16;      // 64 KiB
constexpr uint64_t MAX_BLOCKS = 256;      // per binding / write: the first 16 MiB
constexpr size_t MAX_WATCHED = 256;       // blocks a CPU read waited for
constexpr size_t MAX_CONSUMERS = 8;       // per watched block
constexpr size_t MAX_LARGE = 32;

struct Writer {
    uint32_t shader = 0;
    char kind = 0;
};

struct Consumer {
    uint32_t shader = 0;
    char kind = 0;
    uint64_t before = 0, after = 0; // GPU reads before / after the CPU's last read of the block
};

struct Watch {
    Writer writer{};
    uint64_t rip = 0;
    char thread[24]{};
    uint64_t reads = 0, slow_reads = 0;
    double wait_ms = 0, max_ms = 0;
    int64_t last_read_us = 0;
    Consumer consumers[MAX_CONSUMERS]{};
    size_t num_consumers = 0;
    uint64_t other_consumers = 0;
    uint64_t cpu_only_rewrites = 0; // GPU rewrote the block with no GPU reader in between
    bool read_since_write = false, gpu_read_since_write = false;
};

struct State {
    std::mutex mutex;
    std::unordered_map<uint64_t, Writer> writers;
    std::unordered_map<uint64_t, Watch> watched;
    std::pair<uint64_t, uint64_t> large[MAX_LARGE]{};
    std::atomic<size_t> num_large{0};
    int64_t last_report = 0;
};

State& Get() {
    static State s;
    return s;
}

int64_t NowUs() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void AddConsumer(Watch& w, uint32_t shader, char kind, bool after) {
    w.gpu_read_since_write = true;
    for (size_t i = 0; i < w.num_consumers; ++i) {
        if (w.consumers[i].shader == shader && w.consumers[i].kind == kind) {
            ++(after ? w.consumers[i].after : w.consumers[i].before);
            return;
        }
    }
    if (w.num_consumers < MAX_CONSUMERS) {
        Consumer& c = w.consumers[w.num_consumers++];
        c.shader = shader;
        c.kind = kind;
        ++(after ? c.after : c.before);
    } else {
        ++w.other_consumers;
    }
}

} // namespace

bool On() {
    static const bool on = [] {
        const char* env = std::getenv("ORBIS_UMM_CENSUS");
        const bool v = env && env[0] == '1';
        if (v) {
            std::printf("GPU: unified memory readback census on (ORBIS_UMM_CENSUS)\n");
            std::fflush(stdout);
        }
        return v;
    }();
    return on;
}

void NoteGpuWrite(uint64_t shader, char kind, uint64_t addr, uint64_t size) {
    if (!On() || !addr || !size) {
        return;
    }
    State& s = Get();
    std::scoped_lock lock{s.mutex};
    const uint64_t first = addr >> BLOCK_SHIFT;
    const uint64_t last = std::min((addr + size - 1) >> BLOCK_SHIFT, first + MAX_BLOCKS - 1);
    for (uint64_t b = first; b <= last; ++b) {
        s.writers[b] = Writer{static_cast<uint32_t>(shader), kind};
        if (auto it = s.watched.find(b); it != s.watched.end()) {
            Watch& w = it->second;
            if (w.read_since_write && !w.gpu_read_since_write) {
                ++w.cpu_only_rewrites;
            }
            w.read_since_write = false;
            w.gpu_read_since_write = false;
        }
    }
}

void NoteBinding(uint64_t shader, bool compute, uint64_t addr, uint64_t size, bool written) {
    if (!On() || !addr || !size) {
        return;
    }
    State& s = Get();
    if (size >= (128ull << 20)) {
        std::scoped_lock lock{s.mutex};
        const size_t n = s.num_large.load(std::memory_order_relaxed);
        bool known = false;
        for (size_t i = 0; i < n; ++i) {
            known |= s.large[i].first == addr;
        }
        if (!known && n < MAX_LARGE) {
            s.large[n] = {addr, addr + size};
            s.num_large.store(n + 1, std::memory_order_release);
        }
    }
    if (written) {
        NoteGpuWrite(shader, compute ? 'C' : 'D', addr, size);
        return;
    }
    std::scoped_lock lock{s.mutex};
    if (s.watched.empty()) {
        return;
    }
    const int64_t now = NowUs();
    const uint64_t first = addr >> BLOCK_SHIFT;
    const uint64_t last = std::min((addr + size - 1) >> BLOCK_SHIFT, first + MAX_BLOCKS - 1);
    for (uint64_t b = first; b <= last; ++b) {
        if (auto it = s.watched.find(b); it != s.watched.end()) {
            AddConsumer(it->second, static_cast<uint32_t>(shader), compute ? 'C' : 'D',
                        it->second.last_read_us && now >= it->second.last_read_us);
        }
    }
}

uint64_t NoteReadback(uint64_t addr, uint64_t rip, const char* thread, double wait_ms) {
    if (!On() || !addr) {
        return 0;
    }
    State& s = Get();
    std::scoped_lock lock{s.mutex};
    const uint64_t b = addr >> BLOCK_SHIFT;
    auto it = s.watched.find(b);
    if (it == s.watched.end()) {
        if (s.watched.size() >= MAX_WATCHED) {
            auto wr = s.writers.find(b);
            return wr == s.writers.end() ? 0 : (uint64_t(uint8_t(wr->second.kind)) << 32) | wr->second.shader;
        }
        it = s.watched.emplace(b, Watch{}).first;
        it->second.rip = rip;
        std::snprintf(it->second.thread, sizeof(it->second.thread), "%s", thread ? thread : "?");
    }
    Watch& w = it->second;
    if (auto wr = s.writers.find(b); wr != s.writers.end()) {
        w.writer = wr->second;
    }
    ++w.reads;
    w.slow_reads += wait_ms >= 8.0;
    w.wait_ms += wait_ms;
    w.max_ms = std::max(w.max_ms, wait_ms);
    w.last_read_us = NowUs();
    w.read_since_write = true;
    return (uint64_t(uint8_t(w.writer.kind)) << 32) | w.writer.shader;
}

bool InLargeBinding(uint64_t addr) {
    if (!On()) {
        return false;
    }
    State& s = Get();
    const size_t n = s.num_large.load(std::memory_order_acquire);
    for (size_t i = 0; i < n; ++i) {
        if (addr >= s.large[i].first && addr < s.large[i].second) {
            return true;
        }
    }
    return false;
}

void Report(const char* why) {
    if (!On()) {
        return;
    }
    State& s = Get();
    std::vector<std::pair<uint64_t, Watch>> rows;
    {
        std::scoped_lock lock{s.mutex};
        rows.assign(s.watched.begin(), s.watched.end());
    }
    std::sort(rows.begin(), rows.end(),
              [](const auto& a, const auto& b) { return a.second.wait_ms > b.second.wait_ms; });
    std::printf("UMM readback census (%s): %zu 64 KiB blocks the CPU waited for, by total wait\n",
                why, rows.size());
    for (size_t i = 0; i < rows.size() && i < 40; ++i) {
        const auto& [block, w] = rows[i];
        uint64_t mb = 0, me = 0;
        const char* mod = guest_module_of(w.rip, &mb, &me);
        char consumers[512] = "";
        size_t at = 0;
        for (size_t c = 0; c < w.num_consumers && at < sizeof(consumers) - 64; ++c) {
            at += std::snprintf(consumers + at, sizeof(consumers) - at, "%s%08x(%c) %llu before / %llu after",
                                c ? ", " : "", w.consumers[c].shader, w.consumers[c].kind,
                                (unsigned long long)w.consumers[c].before,
                                (unsigned long long)w.consumers[c].after);
        }
        std::printf("  block 0x%llx: written by %08x (%c); CPU %s+0x%llx on %s read it %llu times, "
                    "waited %.1f ms (max %.1f, %llu >= 8 ms); GPU readers: %s%s; GPU rewrote it "
                    "%llu times with only the CPU reading in between\n",
                    (unsigned long long)(block << BLOCK_SHIFT), w.writer.shader,
                    w.writer.kind ? w.writer.kind : '?', mod ? mod : "host",
                    (unsigned long long)(w.rip - mb), w.thread, (unsigned long long)w.reads,
                    w.wait_ms, w.max_ms, (unsigned long long)w.slow_reads,
                    w.num_consumers ? consumers : "none (CPU only)",
                    w.other_consumers ? " (+more)" : "", (unsigned long long)w.cpu_only_rewrites);
    }
    std::fflush(stdout);
}

} // namespace ReadbackCensus
