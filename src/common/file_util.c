// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <stdio.h>
#include <stdlib.h>
#include "common/file_util.h"

/* Size of an open file (its position is left at the start), or -1. */
static long file_size(FILE *f)
{
    if (fseek(f, 0, SEEK_END))
        return -1;
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    return size;
}

FileReadStatus file_read_all(const char *path, size_t min_size, size_t max_size, uint8_t **data,
                             size_t *size)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return FILE_READ_CANNOT_OPEN;
    long length = file_size(f);
    FileReadStatus status = FILE_READ_OK;
    uint8_t *buffer = NULL;
    if (length < 0 || (size_t)length < min_size)
        status = FILE_READ_TOO_SMALL;
    else if ((size_t)length > max_size)
        status = FILE_READ_TOO_LARGE;
    else if (!(buffer = malloc((size_t)length ? (size_t)length : 1)))
        status = FILE_READ_NO_MEMORY;
    else if (fread(buffer, 1, (size_t)length, f) != (size_t)length)
        status = FILE_READ_FAILED;
    fclose(f);
    if (status != FILE_READ_OK) {
        free(buffer);
        return status;
    }
    *data = buffer;
    *size = (size_t)length;
    return FILE_READ_OK;
}

const char *file_read_error(FileReadStatus status)
{
    switch (status) {
    case FILE_READ_OK:
        return "ok";
    case FILE_READ_CANNOT_OPEN:
        return "cannot open";
    case FILE_READ_TOO_SMALL:
        return "file too small";
    case FILE_READ_TOO_LARGE:
        return "file too large";
    case FILE_READ_NO_MEMORY:
        return "out of memory";
    case FILE_READ_FAILED:
        return "read error";
    }
    return "unknown error";
}

int file_exists(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (f)
        fclose(f);
    return f != NULL;
}
