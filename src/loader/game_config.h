// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Per-game defaults from config/games/<game>.ini: environment settings applied by title id at
 * start (precedence: OrbisPort default < game config < orbisport.ini / environment).
 *
 *   [game]                title_ids = CUSA00552 CUSA00556   (space separated), name = ...
 *   [settings]            KEY = value: set when nobody set KEY before (the environment wins)
 *
 * Lines starting with ';' or '#' are comments; a value is the rest of its line (it may hold ';').
 * The folder is config\games next to orbisport.exe, or two levels up (the repository root, for
 * build\out-a1). */
#ifndef ORBIS_GAME_CONFIG_H
#define ORBIS_GAME_CONFIG_H

/* Applies the [settings] of the config file whose [game] lists `title_id`, printing each one.
 * Must run before anything reads its settings. */
void game_config_apply(const char *title_id);

#endif
