// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <algorithm>
#include <cmath>

namespace OrbisOrbs
{
/* A multiplier within 0.1..100 (1 when not finite). */
inline float ClampMultiplier(float value)
{
    return std::isfinite(value) ? std::clamp(value, 0.1f, 100.0f) : 1.0f;
}
} // namespace OrbisOrbs
