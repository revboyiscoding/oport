// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Environment switches (ORBIS_*): one place that decides how a value is read. */
#ifndef ORBIS_COMMON_ENV_H
#define ORBIS_COMMON_ENV_H

/* Value of the environment variable `name`, or NULL when it is unset or empty. */
const char *env_get(const char *name);

/* A switch: 1 when `name` starts with '1', 0 when it starts with '0', otherwise `fallback`
 * (unset, empty or any other text). */
int env_flag(const char *name, int fallback);

#endif
