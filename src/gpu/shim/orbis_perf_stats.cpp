// SPDX-License-Identifier: GPL-2.0-or-later
#include "orbis_perf_stats.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include "video_core/renderer_vulkan/vk_instance.h"

#ifdef _WIN32
#include <windows.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <psapi.h>
#include <tlhelp32.h>
#endif

namespace OrbisPerfStats
{

namespace
{

/// The latest sample, and the sampler's start.
std::mutex mutex;
Sample latest;
std::once_flag started;

/// Publishes a sample and waits for the next (every 500 ms).
void Publish(Sample &&s)
{
    {
        std::scoped_lock lock{mutex};
        latest = std::move(s);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
}

#ifdef _WIN32
/// A FILETIME in 100 ns ticks.
uint64_t Ticks(const FILETIME &time)
{
    return (uint64_t(time.dwHighDateTime) << 32) | time.dwLowDateTime;
}

/// This process's use of the GPU's 3D engines, as Task Manager shows it ("GPU Engine" counters,
/// any vendor). Negative until the second sample or without the counters.
class GpuUsage
{
  public:
    /// Opens the counter query (none without the counters).
    GpuUsage()
    {
        if (PdhOpenQueryW(nullptr, 0, &query) != ERROR_SUCCESS) {
            query = nullptr;
            return;
        }
        if (PdhAddEnglishCounterW(query, L"\\GPU Engine(*)\\Utilization Percentage", 0, &counter) !=
            ERROR_SUCCESS) {
            PdhCloseQuery(query);
            query = nullptr;
            return;
        }
        PdhCollectQueryData(query);
        pid = L"pid_" + std::to_wstring(GetCurrentProcessId()) + L"_";
    }

    /// The 3D engines' use by this process since the last call, in percent (-1 when unknown).
    float Percent()
    {
        if (!query || PdhCollectQueryData(query) != ERROR_SUCCESS) {
            return -1.0f;
        }
        DWORD size = 0, count = 0;
        if (PdhGetFormattedCounterArrayW(counter, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, &size, &count,
                                         nullptr) != PDH_MORE_DATA) {
            return -1.0f;
        }
        buffer.resize(size);
        auto *items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W *>(buffer.data());
        if (PdhGetFormattedCounterArrayW(counter, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, &size, &count,
                                         items) != ERROR_SUCCESS) {
            return -1.0f;
        }
        double total = 0.0;
        for (DWORD i = 0; i < count; ++i) {
            const wchar_t *name = items[i].szName;
            if (items[i].FmtValue.CStatus == PDH_CSTATUS_VALID_DATA && wcsstr(name, pid.c_str()) &&
                wcsstr(name, L"engtype_3D")) {
                total += items[i].FmtValue.doubleValue;
            }
        }
        return std::clamp(float(total), 0.0f, 100.0f);
    }

  private:
    PDH_HQUERY query = nullptr;
    PDH_HCOUNTER counter = nullptr;
    std::wstring pid;
    std::vector<unsigned char> buffer;
};

/// The sampler: process CPU (all cores), RAM, VRAM and GPU use every 500 ms.
void Run(const Vulkan::Instance *instance)
{
    GpuUsage gpu;
    FILETIME created, ended, kernel, user, now;
    uint64_t last_process = 0, last_wall = 0;
    const unsigned cores = std::max(1u, std::thread::hardware_concurrency());
    constexpr double GiB = 1024.0 * 1024.0 * 1024.0;
    while (true) {
        Sample s;
        s.gpu_name = std::string(instance->GetModelName());
        GetSystemTimeAsFileTime(&now);
        if (GetProcessTimes(GetCurrentProcess(), &created, &ended, &kernel, &user)) {
            const uint64_t process = Ticks(kernel) + Ticks(user), wall = Ticks(now);
            if (last_wall) {
                s.cpu_percent = CpuPercent(process - last_process, wall - last_wall, cores);
            }
            last_process = process;
            last_wall = wall;
        }
        PROCESS_MEMORY_COUNTERS memory{};
        if (K32GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory))) {
            s.ram_used_gb = double(memory.WorkingSetSize) / GiB;
        }
        MEMORYSTATUSEX system{.dwLength = sizeof(MEMORYSTATUSEX)};
        if (GlobalMemoryStatusEx(&system)) {
            s.ram_total_gb = double(system.ullTotalPhys) / GiB;
        }
        if (instance->CanReportMemoryUsage()) {
            s.vram_used_gb = double(instance->GetDeviceMemoryUsage()) / GiB;
            s.vram_total_gb = double(instance->GetDeviceMemoryBudgetNow()) / GiB;
        }
        s.gpu_percent = gpu.Percent();
        Publish(std::move(s));
    }
}
#else
/// The sampler: only the GPU name outside Windows.
void Run(const Vulkan::Instance *instance)
{
    while (true) {
        Sample s;
        s.gpu_name = std::string(instance->GetModelName());
        Publish(std::move(s));
    }
}
#endif

} // namespace

/// Starts the sampler once. ponytail: never joined; a thread that ended while the game ran crashed
/// in ntdll (vk_pipeline_serialization.cpp, StopWarmUp). It sleeps between samples.
void Start(const Vulkan::Instance &instance)
{
    std::call_once(started, [&] { std::thread(Run, &instance).detach(); });
}

/// The latest sample.
Sample Latest()
{
    std::scoped_lock lock{mutex};
    return latest;
}

} // namespace OrbisPerfStats

// orbisport (2026-11-07): CPU time per thread every 5 s, as a log line, so the thread budget on a
// 6-core CPU can be read without the sampling profiler. "Thread CPU (5 s ...)": % of one core per
// thread (kernel part in brackets), threads under 1% summed as "other". ORBIS_THREAD_CPU_LOG=0 off.
#ifdef _WIN32
namespace
{

using OrbisPerfStats::Ticks;

/// A thread's name without the emulator prefixes ("unnamed" when it has none).
std::string HostThreadName(HANDLE thread)
{
    std::string name;
    PWSTR wide = nullptr;
    if (SUCCEEDED(GetThreadDescription(thread, &wide)) && wide) {
        const int size = WideCharToMultiByte(CP_UTF8, 0, wide, -1, nullptr, 0, nullptr, nullptr);
        if (size > 1) {
            name.resize(size - 1);
            WideCharToMultiByte(CP_UTF8, 0, wide, -1, name.data(), size, nullptr, nullptr);
        }
        LocalFree(wide);
    }
    for (const char *prefix : {"shadPS4:", "spartanport:", "SpartanPort:"}) {
        if (name.rfind(prefix, 0) == 0) {
            name.erase(0, std::strlen(prefix));
            break;
        }
    }
    return name.empty() ? std::string("unnamed") : name;
}

/// A thread's CPU time and its kernel part, in ticks.
struct ThreadTimes {
    uint64_t total = 0, kernel = 0;
};
/// A thread's CPU time over the last interval.
struct ThreadRow {
    std::string name;
    double total, kernel;
};

/// The CPU times of this process's threads into `seen`; with a previous snapshot (`compare`), a row
/// for every thread that used CPU since.
void SnapshotThreads(DWORD pid, const std::unordered_map<DWORD, ThreadTimes> &last, bool compare,
                     std::unordered_map<DWORD, ThreadTimes> &seen, std::vector<ThreadRow> &rows)
{
    const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snapshot == INVALID_HANDLE_VALUE) {
        return;
    }
    THREADENTRY32 entry{};
    entry.dwSize = sizeof(entry);
    for (BOOL ok = Thread32First(snapshot, &entry); ok; ok = Thread32Next(snapshot, &entry)) {
        if (entry.th32OwnerProcessID != pid) {
            continue;
        }
        const DWORD id = entry.th32ThreadID;
        const HANDLE thread = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, id);
        if (!thread) {
            continue;
        }
        FILETIME created, ended, kernel, user;
        if (GetThreadTimes(thread, &created, &ended, &kernel, &user)) {
            const ThreadTimes times{Ticks(kernel) + Ticks(user), Ticks(kernel)};
            seen[id] = times;
            if (compare) {
                const auto it = last.find(id);
                const ThreadTimes before = it != last.end() ? it->second : ThreadTimes{};
                if (times.total > before.total) {
                    rows.push_back({HostThreadName(thread), double(times.total - before.total),
                                    double(times.kernel - before.kernel)});
                }
            }
        }
        CloseHandle(thread);
    }
    CloseHandle(snapshot);
}

/// Prints the "Thread CPU" line: the busiest threads first, under 1% summed as "other", then the
/// process total. `span`: ticks per 1% of one core.
void PrintThreadCpu(std::vector<ThreadRow> &rows, double span, unsigned cores)
{
    std::sort(rows.begin(), rows.end(),
              [](const ThreadRow &a, const ThreadRow &b) { return a.total > b.total; });
    std::string line = "Thread CPU (5 s, % of one core, kernel in brackets):";
    double sum = 0.0, kernel_sum = 0.0, other = 0.0;
    char item[160];
    for (const ThreadRow &row : rows) {
        const double total = row.total / span, kernel = row.kernel / span;
        sum += total;
        kernel_sum += kernel;
        if (total < 1.0) {
            other += total;
            continue;
        }
        std::snprintf(item, sizeof(item), " %s %.0f(%.0f),", row.name.c_str(), total, kernel);
        line += item;
    }
    std::snprintf(item, sizeof(item), " other %.0f | process %.0f of %u (kernel %.0f)", other, sum,
                  cores * 100, kernel_sum);
    line += item;
    std::printf("%s\n", line.c_str());
    std::fflush(stdout);
}

/// The log thread: a snapshot every 5 s, a line from the second one on.
void ThreadCpuLogRun()
{
    SetThreadDescription(GetCurrentThread(), L"orbisport:ThreadCpuLog");
    std::unordered_map<DWORD, ThreadTimes> last;
    uint64_t last_wall = 0;
    const DWORD pid = GetCurrentProcessId();
    const unsigned cores = std::max(1u, std::thread::hardware_concurrency());
    while (true) {
        FILETIME now;
        GetSystemTimeAsFileTime(&now);
        const uint64_t wall = Ticks(now);
        std::unordered_map<DWORD, ThreadTimes> seen;
        std::vector<ThreadRow> rows;
        SnapshotThreads(pid, last, last_wall != 0, seen, rows);
        if (last_wall && wall > last_wall) {
            PrintThreadCpu(rows, double(wall - last_wall) / 100.0, cores);
        }
        last = std::move(seen);
        last_wall = wall;
        std::this_thread::sleep_for(std::chrono::seconds(5));
    }
}

} // namespace

/// Starts the per-thread CPU log once (unless ORBIS_THREAD_CPU_LOG=0). Never joined, like
/// OrbisPerfStats::Run (a thread ending while the game runs crashed).
extern "C" void orbis_start_thread_cpu_log(void)
{
    static std::once_flag once;
    std::call_once(once, [] {
        const char *env = std::getenv("ORBIS_THREAD_CPU_LOG");
        if (env && env[0] == '0') {
            return;
        }
        std::thread(ThreadCpuLogRun).detach();
    });
}
#else
/// No per-thread CPU log outside Windows.
extern "C" void orbis_start_thread_cpu_log(void)
{
}
#endif
