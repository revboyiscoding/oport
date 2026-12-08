// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <stdlib.h>
#include <string.h>
#include "loader/sfo.h"
#include "common/bytes.h"
#include "common/file_util.h"

#define SFO_HEADER_SIZE 20
#define SFO_ENTRY_SIZE  16
#define SFO_MAX_SIZE    (1 << 20)
#define SFO_FORMAT_INT  0x0404

/* The loaded param.sfo (a private copy). */
static uint8_t *sfo_data;
static size_t sfo_size;

int sfo_load_memory(const void *buffer, size_t size)
{
    if (!buffer || size < SFO_HEADER_SIZE || size > SFO_MAX_SIZE || memcmp(buffer, "\0PSF", 4))
        return -1;
    uint8_t *copy = malloc(size);
    if (!copy)
        return -1;
    memcpy(copy, buffer, size);
    free(sfo_data);
    sfo_data = copy;
    sfo_size = size;
    return 0;
}

int sfo_load(const char *path)
{
    uint8_t *buffer;
    size_t size;
    if (file_read_all(path, SFO_HEADER_SIZE, SFO_MAX_SIZE, &buffer, &size) != FILE_READ_OK)
        return -1;
    int result = sfo_load_memory(buffer, size);
    free(buffer);
    return result;
}

/* Raw value of `key`: a pointer into the loaded file with its length and format (0x0204 string,
 * 0x0404 integer), or NULL when absent or out of bounds. Entries are 16 bytes after a 20-byte
 * header that holds the key table, value table and entry count offsets. */
static const uint8_t *find_value(const char *key, uint32_t *length, uint16_t *format)
{
    if (!sfo_data)
        return NULL;
    uint32_t keys = rd_le32(sfo_data + 8);
    uint32_t values = rd_le32(sfo_data + 12);
    uint32_t count = rd_le32(sfo_data + 16);
    for (uint32_t i = 0; i < count; ++i) {
        size_t entry_offset = SFO_HEADER_SIZE + (size_t)i * SFO_ENTRY_SIZE;
        if (entry_offset + SFO_ENTRY_SIZE > sfo_size)
            break;
        const uint8_t *entry = sfo_data + entry_offset;
        uint32_t key_offset = keys + rd_le16(entry);
        uint32_t value_offset = values + rd_le32(entry + 12);
        if (key_offset >= sfo_size || value_offset > sfo_size)
            continue;
        if (strcmp((const char *)sfo_data + key_offset, key))
            continue;
        *length = rd_le32(entry + 4);
        *format = rd_le16(entry + 2);
        return value_offset + *length <= sfo_size ? sfo_data + value_offset : NULL;
    }
    return NULL;
}

const char *sfo_string(const char *key)
{
    uint32_t length;
    uint16_t format;
    const uint8_t *value = find_value(key, &length, &format);
    return value && format != SFO_FORMAT_INT ? (const char *)value : NULL;
}

int sfo_int(const char *key, uint32_t *out)
{
    uint32_t length;
    uint16_t format;
    const uint8_t *value = find_value(key, &length, &format);
    if (!value || format != SFO_FORMAT_INT || length < 4)
        return -1;
    *out = rd_le32(value);
    return 0;
}
