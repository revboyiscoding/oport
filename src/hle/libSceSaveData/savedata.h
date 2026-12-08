// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Save data for the save dialog (hle/services/services.c): a save's metadata and icon. */
#ifndef ORBIS_HLE_SAVEDATA_H
#define ORBIS_HLE_SAVEDATA_H
#include <stddef.h>
#include <stdint.h>

/* Size of the param buffer runtime_savedata_param fills. */
#define RUNTIME_SAVE_PARAM_SIZE 1328

/* savedata.c: a save's param (title, subtitle, date) into `param` (RUNTIME_SAVE_PARAM_SIZE
 * bytes); 0 when the save exists. */
int runtime_savedata_param(int32_t user, const char *dir, void *param);

/* savedata.c: host path of a save's icon0.png (the location picture in the save dialog); 0 when
 * `dir` is a valid save name. */
int runtime_savedata_icon(int32_t user, const char *dir, char *out, size_t size);

/* services.c: remembers the preview image path the game used, for the new save's icon. Nothing
 * calls it yet, so the new save shows no preview. */
void runtime_savedata_preview_path(const char *path);

#endif
