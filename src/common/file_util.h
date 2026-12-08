// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Host file helpers shared by the loader and the HLE libraries. */
#ifndef ORBIS_COMMON_FILE_UTIL_H
#define ORBIS_COMMON_FILE_UTIL_H

#include <stddef.h>
#include <stdint.h>

/* Outcome of file_read_all. */
typedef enum {
    FILE_READ_OK,
    FILE_READ_CANNOT_OPEN,
    FILE_READ_TOO_SMALL,
    FILE_READ_TOO_LARGE,
    FILE_READ_NO_MEMORY,
    FILE_READ_FAILED,
} FileReadStatus;

/* Reads the whole file at `path` into a new malloc'd buffer (*data, *size). The file must hold
 * between `min_size` and `max_size` bytes (inclusive); on any failure nothing is allocated. */
FileReadStatus file_read_all(const char *path, size_t min_size, size_t max_size, uint8_t **data,
                             size_t *size);

/* Short text for a FileReadStatus ("cannot open", "file too small", ...). */
const char *file_read_error(FileReadStatus status);

/* 1 when `path` names a file that can be opened for reading. */
int file_exists(const char *path);

/* Creates `path` and every missing parent directory. */
void orbis_ensure_dir(const char *path);

/* Resolved `logs` directory inside the active working tree (or beside the standalone
 * executable), created if missing. */
const char *orbis_logs_dir(void);

#endif
