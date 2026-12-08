// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <stdlib.h>
#include "common/env.h"

const char *env_get(const char *name)
{
    const char *value = getenv(name);
    return value && value[0] ? value : NULL;
}

int env_flag(const char *name, int fallback)
{
    const char *value = env_get(name);
    if (value && value[0] == '1')
        return 1;
    if (value && value[0] == '0')
        return 0;
    return fallback;
}
