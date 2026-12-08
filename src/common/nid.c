// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* NIDs of PS4 symbol names (SHA-1 of name + suffix, first 8 bytes reversed, base64 with '-' for '/';
 * a small built-in SHA-1 keeps this dependency-free), the reverse
 * lookup NID -> name for logs, and the base64 library/module ids of "NID#L#M" strings. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "nid.h"

/* The NID base64 alphabet: '+' and '-' for digits 62 and 63. */
static const char base64_alphabet[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+-";

/* SHA-1 state: hash words, total length in bytes, and the partial 64-byte block. */
typedef struct {
    uint32_t h[5];
    uint64_t length;
    uint8_t block[64];
    size_t used;
} Sha1;

/* One generated-table entry: an 11-character NID and its symbol name. */
typedef struct {
    const char *nid, *name;
} NameEntry;

/* NID -> name, sorted by NID (a generated list of known PS4 symbol names). */
static const NameEntry names[] = {
#include "common/nid_names.inc"
};

/* `v` rotated left by `n` bits. */
static uint32_t rol(uint32_t v, int n)
{
    return (v << n) | (v >> (32 - n));
}

/* Mixes one 64-byte block `p` into the hash words. */
static void sha1_block(Sha1 *s, const uint8_t *p)
{
    uint32_t w[80];
    for (int i = 0; i < 16; ++i)
        w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 |
               (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
    for (int i = 16; i < 80; ++i)
        w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    uint32_t a = s->h[0], b = s->h[1], c = s->h[2], d = s->h[3], e = s->h[4];
    for (int i = 0; i < 80; ++i) {
        uint32_t f, k;
        if (i < 20) {
            f = (b & c) | (~b & d);
            k = 0x5A827999;
        } else if (i < 40) {
            f = b ^ c ^ d;
            k = 0x6ED9EBA1;
        } else if (i < 60) {
            f = (b & c) | (b & d) | (c & d);
            k = 0x8F1BBCDC;
        } else {
            f = b ^ c ^ d;
            k = 0xCA62C1D6;
        }
        uint32_t t = rol(a, 5) + f + e + k + w[i];
        e = d;
        d = c;
        c = rol(b, 30);
        b = a;
        a = t;
    }
    s->h[0] += a;
    s->h[1] += b;
    s->h[2] += c;
    s->h[3] += d;
    s->h[4] += e;
}

/* Feeds `size` bytes, hashing each block as it fills. */
static void sha1_update(Sha1 *s, const uint8_t *data, size_t size)
{
    s->length += size;
    while (size) {
        size_t take = 64 - s->used < size ? 64 - s->used : size;
        memcpy(s->block + s->used, data, take);
        s->used += take;
        data += take;
        size -= take;
        if (s->used == 64) {
            sha1_block(s, s->block);
            s->used = 0;
        }
    }
}

/* Pads the message (0x80, zeros, 64-bit big-endian bit length) and writes the 20-byte digest. */
static void sha1_final(Sha1 *s, uint8_t out[20])
{
    uint64_t bits = s->length * 8;
    uint8_t pad = 0x80, zero = 0, len[8];
    sha1_update(s, &pad, 1);
    while (s->used != 56)
        sha1_update(s, &zero, 1);
    for (int i = 0; i < 8; ++i)
        len[i] = (uint8_t)(bits >> (56 - 8 * i));
    sha1_update(s, len, 8);
    for (int i = 0; i < 5; ++i) {
        out[4 * i] = (uint8_t)(s->h[i] >> 24);
        out[4 * i + 1] = (uint8_t)(s->h[i] >> 16);
        out[4 * i + 2] = (uint8_t)(s->h[i] >> 8);
        out[4 * i + 3] = (uint8_t)s->h[i];
    }
}

/* Writes the 8 digest bytes `bytes` (plus a zero byte past them) as 11 base64 digits: 64 bits, the
 * last digit carrying 4 bits padded with zeros. */
static void encode_nid(const uint8_t bytes[9], char out[12])
{
    for (int i = 0, bit = 0; i < 11; ++i, bit += 6) {
        int byte = bit / 8, shift = bit % 8;
        unsigned v = ((unsigned)bytes[byte] << 8 | bytes[byte + 1]) >> (10 - shift) & 63;
        out[i] = base64_alphabet[v];
    }
    out[11] = 0;
}

/* bsearch comparison: the NID `key` against a table entry (11 characters). */
static int compare_entry(const void *key, const void *entry)
{
    return strncmp((const char *)key, ((const NameEntry *)entry)->nid, 11);
}

void nid_of(const char *name, char out[12])
{
    static const uint8_t suffix[16] = {0x51, 0x8D, 0x64, 0xA6, 0x35, 0xDE, 0xD8, 0xC1,
                                       0xE6, 0xB0, 0x39, 0xB1, 0xC3, 0xE5, 0x52, 0x30};
    Sha1 s = {{0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0}, 0, {0}, 0};
    uint8_t digest[20], bytes[9] = {0};
    sha1_update(&s, (const uint8_t *)name, strlen(name));
    sha1_update(&s, suffix, sizeof(suffix));
    sha1_final(&s, digest);
    for (int i = 0; i < 8; ++i)
        bytes[i] = digest[7 - i];
    encode_nid(bytes, out);
}

int nid_decode_id(const char *text, size_t length)
{
    int value = 0;
    for (size_t i = 0; i < length; ++i) {
        const char *at = strchr(base64_alphabet, text[i]);
        if (!at || !text[i])
            return -1;
        value = value * 64 + (int)(at - base64_alphabet);
    }
    return value;
}

const char *nid_name(const char *nid)
{
    const NameEntry *e =
        bsearch(nid, names, sizeof(names) / sizeof(*names), sizeof(*names), compare_entry);
    return e ? e->name : NULL;
}
