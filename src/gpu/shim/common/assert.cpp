// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// spartanport: GPU-side assertion failures stop the port with exit code 23.
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include "common/assert.h"
#include "common/logging/log.h"
#include "video_core/amdgpu/label_readback.h"

/* An assertion failed: the label gating crash context is dumped and the port stops (exit 23). */
void assert_fail_impl()
{
    std::fflush(stdout);
    std::fputs("STOP: GPU library assertion failed (see GPU log above)\n", stderr);
    AmdGpu::DumpLabelGatingCrashContext(0, 0);
    std::_Exit(23);
}

/* Unreachable code was reached: stops like a failed assertion. */
[[noreturn]] void unreachable_impl()
{
    assert_fail_impl();
    throw std::runtime_error("Unreachable code");
}

/* A failed assertion with a message: logged, then stops. */
void assert_fail_debug_msg(const char *msg)
{
    LOG_CRITICAL(Debug, "Assertion Failed!\n{}", msg);
    assert_fail_impl();
}
