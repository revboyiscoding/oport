// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// spartanport: see log.h.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include "common/logging/log.h"

namespace Common::Log
{
/* The lowest level logged: ORBIS_GPU_LOG (trace, debug, info, warning, error, critical), default
 * warning. Read once. */
static Level threshold()
{
    static const Level level = [] {
        const char *v = std::getenv("ORBIS_GPU_LOG");
        if (!v)
            return Level::warn;
        static const char *names[] = {"trace", "debug", "info", "warning", "error", "critical"};
        for (int i = 0; i < 6; ++i)
            if (!std::strcmp(v, names[i]))
                return Level(i);
        return Level::warn;
    }();
    return level;
}
/* Whether a message of this level is logged. */
bool ShouldLog(Level level)
{
    return level >= threshold();
}
/* Writes one GPU log line to stderr: class, level, file name, line, function, message. */
void Write(std::string_view log_class, Level level, const char *file, int line,
           const char *function, std::string &&message)
{
    static std::mutex mutex;
    static const char *names[] = {"Trace", "Debug", "Info", "Warning", "Error", "Critical"};
    const char *base = std::strrchr(file, '/');
    std::scoped_lock lock{mutex};
    std::fprintf(stderr, "GPU [%.*s] <%s> %s:%d %s: %s\n", int(log_class.size()), log_class.data(),
                 names[int(level)], base ? base + 1 : file, line, function, message.c_str());
}
} // namespace Common::Log
