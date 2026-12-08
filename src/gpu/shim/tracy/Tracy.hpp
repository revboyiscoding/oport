// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// spartanport: profiler disabled; Tracy macros compile to nothing.
#pragma once
#include <cstddef>
#include <cstdint>
#define TracyFile     __FILE__
#define TracyLine     __LINE__
#define TracyFunction __func__
#define ZoneScoped
#define ZoneScopedN(name)
#define ZoneScopedC(color)
#define ZoneScopedNC(name, color)
#define ZoneText(text, size) ((void)(text), (void)(size))
#define ZoneName(text, size)
#define FrameMark
#define FrameMarkNamed(name)
#define TracyMessageC(text, size, color) ((void)(text), (void)(size))
#define TracyMessageL(text)
#define TracyAllocN(ptr, size, name) ((void)(ptr), (void)(size))
#define TracyFreeN(ptr, name)        ((void)(ptr))
#define TracyFiberEnter(name)
#define TracyFiberLeave
#define TracyPlot(name, value)
namespace tracy
{
/* A profiler source location. */
struct SourceLocationData {
    const char *name;
    const char *function;
    const char *file;
    uint32_t line;
    uint32_t color;
};
/* Profiler colours the vendored code names. */
struct Color {
    enum : uint32_t {
        Red = 0xff0000,
        HotPink = 0xff69b4,
        DarkOrange = 0xff8c00
    };
};
/* A profiled lock: every hook does nothing. */
struct LockableCtx {
    /* Ignores the location. */
    explicit LockableCtx(const SourceLocationData *)
    {
    }
    /* Not profiled. */
    void BeforeLock()
    {
    }
    /* Not profiled. */
    void AfterLock()
    {
    }
    /* Not profiled. */
    void AfterUnlock()
    {
    }
    /* Not profiled. */
    void AfterTryLock(bool)
    {
    }
    /* Not profiled. */
    void Mark(const SourceLocationData *)
    {
    }
    /* Not profiled. */
    void CustomName(const char *, size_t)
    {
    }
};
/* The profiler: never connected. */
struct Profiler {
    /* Never connected. */
    bool IsConnected() const
    {
        return false;
    }
};
/* The profiler instance. */
inline Profiler &GetProfiler()
{
    static Profiler p;
    return p;
}
} // namespace tracy
