// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* param.sfo reader: the game's title id, version and app parameters. One file is loaded at a
 * time; loading another replaces it. */
#ifndef ORBIS_SFO_H
#define ORBIS_SFO_H

#include <stddef.h>
#include <stdint.h>

/* Loads the param.sfo file at `path`. Returns 0, or -1 when it is missing or not a param.sfo. */
int sfo_load(const char *path);

/* Loads a param.sfo from memory (the bytes are copied). Returns 0 or -1. */
int sfo_load_memory(const void *buffer, size_t size);

/* String value of `key`, or NULL when absent. */
const char *sfo_string(const char *key);

/* Integer value of `key` into *out. Returns 0, or -1 when absent. */
int sfo_int(const char *key, uint32_t *out);

#endif
