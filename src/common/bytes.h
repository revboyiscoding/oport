// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Reading integers from byte buffers (any alignment) and rounding to power-of-two boundaries. */
#ifndef ORBIS_COMMON_BYTES_H
#define ORBIS_COMMON_BYTES_H

#include <stdint.h>
#include <string.h>

/* Little-endian 16-bit value at `p`. */
static inline uint16_t rd_le16(const void *p)
{
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

/* Little-endian 32-bit value at `p`. */
static inline uint32_t rd_le32(const void *p)
{
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

/* Little-endian 64-bit value at `p`. */
static inline uint64_t rd_le64(const void *p)
{
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

/* Big-endian 32-bit value at `p`. */
static inline uint32_t rd_be32(const void *p)
{
    return __builtin_bswap32(rd_le32(p));
}

/* Big-endian 64-bit value at `p`. */
static inline uint64_t rd_be64(const void *p)
{
    return __builtin_bswap64(rd_le64(p));
}

/* `value` rounded up to a multiple of `alignment` (a power of two). */
static inline uint64_t align_up(uint64_t value, uint64_t alignment)
{
    return (value + alignment - 1) & ~(alignment - 1);
}

/* `value` rounded down to a multiple of `alignment` (a power of two). */
static inline uint64_t align_down(uint64_t value, uint64_t alignment)
{
    return value & ~(alignment - 1);
}

#endif
