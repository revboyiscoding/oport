// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Unified memory: per-game hook files.
 *
 * The memory system detects CPU writes to memory the GPU reads by page protection (a fault on the
 * first store after each upload). A game may also name the places where it writes such data, so
 * those writes are signalled without a fault (runtime/cpu_signals.h). Those places live in a text
 * file per game, config\hooks\<TITLE_ID>.hooks (next to orbisport.exe, or two levels up, as
 * config\games). At start:
 *   - no file: write detection by page protection only (logged);
 *   - a file: every hook in it is checked against the game's bytes (another build of the game: that
 *     hook is skipped and its writes are detected by protection) and installed; a ring / bump-ring /
 *     shishi-odoshi line registers that signal. A file turns the signals on unless
 *     ORBIS_CPU_SIGNALS=0 (and the ring unless ORBIS_CPU_RING=0).
 * Protection stays on for everything a hook does not cover: a missed writer costs faults, never
 * stale data. The file format is described in config\hooks\README.txt. */
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Loads and installs config\hooks\<title_id>.hooks for the module at eboot_base. 1 when a hook
 * file exists for the title (whether or not its hooks matched), 0 when there is none. */
int umm_hooks_load(uint8_t *eboot_base, const char *title_id);

/* 1 once umm_hooks_load found a file (built-in hook tables of a game are then skipped). */
int umm_hooks_file_loaded(void);

#ifdef __cplusplus
}
#endif
