// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* A package holds an entry table (metadata files such as param.sfo) and an outer PFS image. The
 * outer image, AES-XTS encrypted in fake-signed packages, contains a PFSC file: a zlib-compressed
 * stream of 64 KiB blocks holding the inner PFS, whose directory tree is the game's /app0. Blocks
 * are decoded on demand and kept in a small cache per image. */
#define OPENSSL_SUPPRESS_DEPRECATED
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <zlib.h>
#include <libdeflate.h>
#include <openssl/rsa.h>
#include <openssl/bn.h>
#include <openssl/evp.h>
#include <openssl/hmac.h>
#include <openssl/aes.h>
#include "loader/pkg.h"
#include "loader/keys.h"
#include "common/bytes.h"
#include "common/env.h"

#define MAX_VFS_FILES   131072
#define VFS_INDEX_SLOTS (1u << 18)
#define VFS_PATH_MAX    512

#define PKG_ENTRY_SIZE       32
#define PKG_MAX_ENTRIES      4096
#define PKG_ENTRY_NAMES      0x0200
#define PKG_ENTRY_KEYS       0x10
#define PKG_ENTRY_IMAGE_KEY  0x20
#define PKG_EXT_HEADER       0x400
#define PKG_DEFAULT_PFS_AT   0xd80000
#define PKG_DEFAULT_PFS_SIZE 0x10d0000

#define PFS_SECTOR          4096
#define PFS_MAGIC           0x1332a0bLL
#define PFS_MAGIC_DECIMAL   0x20130315
#define PFS_MODE_ENCRYPTED  4
#define PFS_MODE_DIR        0x4000
#define PFS_INODE_SIZE      168
#define PFS_MAX_INODES      100000
#define PFS_SEED_OFFSET     0x370
#define PFS_DIR_MAX_SIZE    (16u << 20)
#define PFS_ROOT_MAX_SIZE   (1u << 20)
#define PFS_DIR_RECORD_SIZE 16
#define PFS_DEFAULT_UROOT   2
#define PFS_MAX_DEPTH       16

#define PFSC_MAGIC        0x43534650u
#define PFSC_SEARCH_START 0x20000
#define PFSC_SEARCH_STEP  0x10000
#define PFSC_SEARCH_LIMIT 0x2000000
#define PFSC_CACHE_BLOCKS 64
#define PFSC_BLOCK_SIZE   65536
#define PFSC_STATS_MS     5000
#define LIBDEFLATE_POOL   16
#define EXTRACT_CHUNK     (16u << 20)
#define VFS_DUMP_MAX_SIZE (64u << 20)

/* One cached decompressed PFSC block. */
typedef struct {
    uint32_t block_idx;
    uint64_t last_access;
    int valid;
    uint8_t data[PFSC_BLOCK_SIZE];
} PfscCacheSlot;

/* A PFSC image inside a package's outer PFS: where it is, how it is encrypted, its block offset
 * table (read-only after mounting) and its block cache (guarded by `lock`). */
typedef struct PfscContext {
    HANDLE file;
    uint64_t pfs_image_offset;
    uint64_t pfsc_offset;
    uint32_t block_sz;
    uint64_t data_length;
    uint32_t num_blocks;
    uint64_t *sector_map;
    int is_encrypted;
    uint8_t data_key[16];
    uint8_t tweak_key[16];
    AES_KEY aes_dec_data;
    AES_KEY aes_enc_tweak;
    SRWLOCK lock;
    uint64_t access_counter;
    PfscCacheSlot cache[PFSC_CACHE_BLOCKS];
} PfscContext;

/* An open package and its PFSC image. */
typedef struct {
    HANDLE handle;
    PfscContext pfsc;
} Package;

/* Where a VFS entry's bytes come from. */
typedef struct {
    HANDLE handle;
    uint64_t offset, size;
    int is_dir, is_update, is_pfsc;
    PfscContext *pfsc;
} VfsSource;

/* Disk and decrypt time of one block read (fast reads only). */
typedef struct {
    int64_t read_ns, decrypt_ns;
} PfscTiming;

/* One directory record of the inner PFS. */
typedef struct {
    uint32_t inode;
    char name[256];
} PfsDirent;

/* The 32-byte record and data offset of a package key entry. */
typedef struct {
    uint8_t record[PKG_ENTRY_SIZE];
    uint32_t offset;
    int found;
} KeyEntry;

/* One big-endian component of an RSA key (an array from keys.h). */
typedef struct {
    const unsigned char *data;
    size_t size;
} KeyPart;

/* An RSA private key in CRT form. */
typedef struct {
    KeyPart modulus, public_exponent, private_exponent, prime1, prime2, exponent1, exponent2,
        coefficient;
} RsaKeyset;

#pragma pack(push, 1)
/* PFS superblock (outer and inner images). */
typedef struct {
    int64_t version;
    int64_t magic;
    int64_t id;
    uint8_t fmode, clean, ro, rsv;
    uint16_t mode;
    int16_t unk1;
    int32_t block_size;
    int32_t n_backup;
    int64_t n_block;
    int64_t dinode_count;
    int64_t nd_block;
    int64_t dinode_block_count;
    int64_t superroot_ino;
} PfsHdr;

/* PFS inode. */
typedef struct {
    uint16_t mode;
    uint16_t nlink;
    uint32_t flags;
    int64_t size;
    int64_t size_compressed;
    int64_t time1_sec, time2_sec, time3_sec, time4_sec;
    uint32_t time1_nsec, time2_nsec, time3_nsec, time4_nsec;
    uint32_t uid, gid;
    uint64_t unk1, unk2;
    uint32_t blocks;
    int32_t db[12];
    int32_t ib[5];
} PfsIno;

/* PFSC header: block size, offset of the block offset table, decompressed length. */
typedef struct {
    int32_t magic;
    int32_t unk4;
    int32_t unk8;
    int32_t block_sz;
    int64_t block_sz2;
    int64_t block_offsets;
    uint64_t data_start;
    int64_t data_length;
} PFSCHdr;
#pragma pack(pop)

#define KEY_PART(array) {array, sizeof(array)}

/* The console key that decrypts a package's DK3 key. */
static const RsaKeyset dk3_keyset = {
    KEY_PART(pkg_dk3_modulus),         KEY_PART(pkg_dk3_publicexponent),
    KEY_PART(pkg_dk3_privateexponent), KEY_PART(pkg_dk3_prime1),
    KEY_PART(pkg_dk3_prime2),          KEY_PART(pkg_dk3_exponent1),
    KEY_PART(pkg_dk3_exponent2),       KEY_PART(pkg_dk3_coefficient),
};

/* The fake-signing key that decrypts a fake package's EKPFS. */
static const RsaKeyset fake_keyset = {
    KEY_PART(pkg_fake_modulus),         KEY_PART(pkg_fake_publicexponent),
    KEY_PART(pkg_fake_privateexponent), KEY_PART(pkg_fake_prime1),
    KEY_PART(pkg_fake_prime2),          KEY_PART(pkg_fake_exponent1),
    KEY_PART(pkg_fake_exponent2),       KEY_PART(pkg_fake_coefficient),
};

/* Entry ids of the files a package without a name table holds, and where they are mounted. */
static const struct {
    uint32_t id;
    const char *path;
} known_entries[] = {
    {0x1000, "/app0/sce_sys/param.sfo"},
    {0x1200, "/app0/sce_sys/icon0.png"},
    {0x1220, "/app0/sce_sys/pic0.png"},
    {0x1240, "/app0/sce_sys/snd0.at9"},
    {0x1006, "/app0/sce_sys/pic1.png"},
    {0x1260, "/app0/sce_sys/pic1.png"},
    {0x1400, "/app0/sce_sys/trophy/trophy00.trp"},
    {0x1100, "/app0/sce_sys/playgo-chunk.dat"},
    {0x1101, "/app0/sce_sys/playgo-chunk.sha"},
    {0x1102, "/app0/sce_sys/playgo-manifest.xml"},
};

/* Entry names mounted under a fixed name when the stored name only starts with them. */
static const char *const fixed_entry_names[] = {"param.sfo", "icon0.png", "pic0.png", "pic1.png"};

static PkgVirtualFile vfs_files[MAX_VFS_FILES];
static size_t vfs_count;
static uint32_t vfs_index[VFS_INDEX_SLOTS];
static SRWLOCK vfs_lock = SRWLOCK_INIT;
static int vfs_active;
static PkgVirtualFile sfo_file;
static int has_sfo;
static Package base_package = {.handle = INVALID_HANDLE_VALUE};
static Package update_package = {.handle = INVALID_HANDLE_VALUE};

static int pfsc_evp_ok = -1;
static volatile LONG libdeflate_state = -1;
static SRWLOCK libdeflate_lock = SRWLOCK_INIT;
static struct libdeflate_decompressor *libdeflate_pool[LIBDEFLATE_POOL];
static int libdeflate_pool_size;
static volatile LONG64 stat_hits, stat_blocks, stat_read_ns, stat_decrypt_ns, stat_inflate_ns,
    stat_bytes, stat_last_print, stat_disk_reads, stat_run_blocks;

/* 1 when ORBIS_PKG_DEBUG=1 (read once). */
static int pkg_debug_on(void)
{
    static int on = -1;
    if (on < 0)
        on = env_flag("ORBIS_PKG_DEBUG", 0);
    return on;
}

/* Monotonic time in nanoseconds. */
static int64_t now_ns(void)
{
    LARGE_INTEGER t, f;
    QueryPerformanceCounter(&t);
    QueryPerformanceFrequency(&f);
    return (int64_t)((double)t.QuadPart * (1e9 / (double)f.QuadPart));
}

/* 1 when the path ends with `suffix`, ignoring case. */
static int has_suffix(const char *path, const char *suffix)
{
    size_t n = strlen(path), m = strlen(suffix);
    return n >= m && !_stricmp(path + n - m, suffix);
}

/* Reads up to `size` bytes at `offset` of an open file. Returns the count read, or -1. */
static int64_t read_some_at(HANDLE h, uint64_t offset, void *buf, DWORD size)
{
    OVERLAPPED ov = {0};
    ov.Offset = (DWORD)offset;
    ov.OffsetHigh = (DWORD)(offset >> 32);
    DWORD done = 0;
    if (!ReadFile(h, buf, size, &done, &ov))
        return -1;
    return (int64_t)done;
}

/* Reads exactly `size` bytes at `offset` of an open file. Returns 0 or -1. */
static int read_at(HANDLE h, uint64_t offset, void *buf, DWORD size)
{
    return read_some_at(h, offset, buf, size) == (int64_t)size ? 0 : -1;
}

int pkg_is_pkg(const char *path)
{
    if (!path || !*path || !has_suffix(path, ".pkg"))
        return 0;
    FILE *f = fopen(path, "rb");
    if (!f)
        return 0;
    uint8_t magic[4];
    int is_pkg = fread(magic, 1, 4, f) == 4 && rd_be32(magic) == PKG_MAGIC;
    fclose(f);
    return is_pkg;
}

int pkg_vfs_active(void)
{
    return vfs_active;
}

/* A guest path with forward slashes, a leading slash, no doubled or trailing slashes. */
static void normalize_path(const char *in, char *out, size_t out_sz)
{
    size_t j = 0;
    if (in[0] != '/' && j + 1 < out_sz)
        out[j++] = '/';
    for (size_t i = 0; in[i] && j + 1 < out_sz; ++i) {
        char c = in[i] == '\\' ? '/' : in[i];
        if (c == '/' && j > 0 && out[j - 1] == '/')
            continue;
        out[j++] = c;
    }
    while (j > 1 && out[j - 1] == '/')
        j--;
    out[j] = '\0';
}

/* Case-insensitive FNV-1a hash of a guest path. */
static uint32_t vfs_path_hash(const char *path)
{
    uint32_t h = 2166136261u;
    for (; *path; ++path) {
        unsigned char c = (unsigned char)*path;
        if (c >= 'A' && c <= 'Z')
            c = (unsigned char)(c - 'A' + 'a');
        h = (h ^ c) * 16777619u;
    }
    return h;
}

/* The index slot holding a normalized path, or the empty slot where it would go. Slots hold the
 * entry index + 1 (0 = empty); entries are never removed, pkg_vfs_init clears the index. */
static uint32_t *vfs_index_find(const char *norm)
{
    uint32_t i = vfs_path_hash(norm) & (VFS_INDEX_SLOTS - 1);
    for (;;) {
        uint32_t *slot = &vfs_index[i];
        if (*slot == 0 || !_stricmp(vfs_files[*slot - 1].guest_path, norm))
            return slot;
        i = (i + 1) & (VFS_INDEX_SLOTS - 1);
    }
}

/* Points a VFS entry at `source`. */
static void set_entry_source(PkgVirtualFile *pvf, const VfsSource *source)
{
    pvf->handle = source->handle;
    pvf->offset = source->offset;
    pvf->size = source->size;
    pvf->is_dir = source->is_dir;
    pvf->is_update = source->is_update;
    pvf->is_pfsc = source->is_pfsc;
    pvf->pfsc_ctx = source->pfsc;
}

/* Adds a file or directory, or replaces an existing one (case-insensitive) unless the existing
 * one comes from the update package and the new one does not. */
static void add_vfs_file(const char *guest_path, const VfsSource *source)
{
    char norm[VFS_PATH_MAX];
    normalize_path(guest_path, norm, sizeof(norm));
    uint32_t *slot = vfs_index_find(norm);
    if (*slot) {
        PkgVirtualFile *existing = &vfs_files[*slot - 1];
        if (source->is_update || !existing->is_update)
            set_entry_source(existing, source);
        return;
    }
    if (vfs_count >= MAX_VFS_FILES) {
        static int warned;
        if (!warned) {
            warned = 1;
            fprintf(stderr,
                    "PKG: more than %d files, the rest are not mounted (first left out: %s)\n",
                    MAX_VFS_FILES, norm);
        }
        return;
    }
    *slot = (uint32_t)vfs_count + 1;
    PkgVirtualFile *pvf = &vfs_files[vfs_count++];
    snprintf(pvf->guest_path, sizeof(pvf->guest_path), "%s", norm);
    const char *slash = strrchr(norm, '/');
    snprintf(pvf->name, sizeof(pvf->name), "%s", slash ? slash + 1 : norm);
    set_entry_source(pvf, source);
}

/* Adds a directory entry. */
static void add_vfs_dir(const char *guest_path, HANDLE handle, int is_update)
{
    VfsSource source = {handle, 0, 0, 1, is_update, 0, NULL};
    add_vfs_file(guest_path, &source);
}

/* Multiplies the XTS tweak by x in GF(2^128). */
static void xts_mult(unsigned char *t)
{
    int feedback = 0;
    for (int k = 0; k < 16; k++) {
        int carry = (t[k] >> 7) & 1;
        t[k] = (unsigned char)(((t[k] << 1) + feedback) & 0xFF);
        feedback = carry;
    }
    if (feedback)
        t[0] ^= 0x87;
}

/* Decrypts one 4 KiB sector with software AES-XTS (the tweak is the sector number). */
static void decrypt_sector_soft(const PfscContext *ctx, uint64_t sector, const uint8_t *src,
                                uint8_t *dst)
{
    unsigned char tweak[16] = {0};
    memcpy(tweak, &sector, sizeof(sector));
    unsigned char enc_tweak[16];
    AES_ecb_encrypt(tweak, enc_tweak, &ctx->aes_enc_tweak, AES_ENCRYPT);
    unsigned char block[16];
    for (int p = 0; p < PFS_SECTOR; p += 16) {
        for (int i = 0; i < 16; i++)
            block[i] = src[p + i] ^ enc_tweak[i];
        AES_ecb_encrypt(block, block, &ctx->aes_dec_data, AES_DECRYPT);
        for (int i = 0; i < 16; i++)
            dst[p + i] = block[i] ^ enc_tweak[i];
        xts_mult(enc_tweak);
    }
}

/* Decrypts `count` sectors with EVP AES-128-XTS (AES-NI; K1 = data key, K2 = tweak key, IV =
 * sector number little-endian). Returns 0 or -1. */
static int decrypt_sectors_evp(const PfscContext *ctx, uint64_t first, uint32_t count,
                               const uint8_t *src, uint8_t *dst)
{
    uint8_t key[32];
    memcpy(key, ctx->data_key, 16);
    memcpy(key + 16, ctx->tweak_key, 16);
    EVP_CIPHER_CTX *c = EVP_CIPHER_CTX_new();
    if (!c)
        return -1;
    int ok = EVP_DecryptInit_ex(c, EVP_aes_128_xts(), NULL, key, NULL);
    for (uint32_t s = 0; ok && s < count; ++s) {
        uint8_t iv[16] = {0};
        const uint64_t sector = first + s;
        memcpy(iv, &sector, sizeof(sector));
        int out_length = 0;
        ok = EVP_DecryptInit_ex(c, NULL, NULL, NULL, iv) &&
             EVP_DecryptUpdate(c, dst + (size_t)s * PFS_SECTOR, &out_length,
                               src + (size_t)s * PFS_SECTOR, PFS_SECTOR) &&
             out_length == PFS_SECTOR;
    }
    EVP_CIPHER_CTX_free(c);
    return ok ? 0 : -1;
}

/* 1 when EVP decryption may be used: on the first call one sector is decrypted both ways and
 * compared (and the choice printed). */
static int evp_usable(const PfscContext *ctx, uint64_t sector, const uint8_t *src)
{
    if (pfsc_evp_ok < 0) {
        uint8_t *a = malloc(PFS_SECTOR), *b = malloc(PFS_SECTOR);
        int ok = 0;
        if (a && b) {
            decrypt_sector_soft(ctx, sector, src, a);
            ok = decrypt_sectors_evp(ctx, sector, 1, src, b) == 0 && !memcmp(a, b, PFS_SECTOR);
        }
        free(a);
        free(b);
        pfsc_evp_ok = ok;
        printf("PKG: PFS decrypt via %s\n",
               ok ? "EVP AES-128-XTS (hardware AES), checked against software"
                  : "software AES (EVP check failed)");
        fflush(stdout);
    }
    return pfsc_evp_ok == 1;
}

/* Decrypts `count` sectors starting at sector `first`: with EVP when `fast` and it checks out,
 * else in software. */
static void decrypt_sectors(const PfscContext *ctx, uint64_t first, uint32_t count,
                            const uint8_t *src, uint8_t *dst, int fast)
{
    if (fast && evp_usable(ctx, first, src) && !decrypt_sectors_evp(ctx, first, count, src, dst))
        return;
    for (uint32_t s = 0; s < count; ++s)
        decrypt_sector_soft(ctx, first + s, src + (size_t)s * PFS_SECTOR,
                            dst + (size_t)s * PFS_SECTOR);
}

/* Reads `count` sectors of the outer PFS image from sector `first` into `out`, decrypting them
 * when the image is encrypted. `timing`, when set, receives the disk and decrypt times. */
static int read_sectors(PfscContext *ctx, uint64_t first, uint32_t count, uint8_t *out, int fast,
                        PfscTiming *timing)
{
    DWORD bytes = count * PFS_SECTOR;
    uint8_t *raw = ctx->is_encrypted ? malloc(bytes) : out;
    if (!raw)
        return -1;
    int64_t t0 = timing ? now_ns() : 0;
    int result = read_at(ctx->file, ctx->pfs_image_offset + first * PFS_SECTOR, raw, bytes);
    int64_t t1 = timing ? now_ns() : 0;
    if (!result && ctx->is_encrypted)
        decrypt_sectors(ctx, first, count, raw, out, fast);
    if (timing) {
        timing->read_ns = t1 - t0;
        timing->decrypt_ns = now_ns() - t1;
    }
    if (raw != out)
        free(raw);
    return result;
}

/* The sectors covering `length` bytes at `byte_offset` of the outer PFS image, in a new buffer
 * (*span bytes when `span` is set); *data points at the first requested byte. NULL on failure. */
static uint8_t *read_range(PfscContext *ctx, uint64_t byte_offset, uint64_t length, int fast,
                           PfscTiming *timing, const uint8_t **data, size_t *span)
{
    uint64_t first = byte_offset / PFS_SECTOR;
    uint32_t skip = (uint32_t)(byte_offset % PFS_SECTOR);
    uint32_t count = (uint32_t)((skip + length + PFS_SECTOR - 1) / PFS_SECTOR);
    size_t bytes = (size_t)count * PFS_SECTOR;
    uint8_t *buffer = malloc(bytes);
    if (!buffer)
        return NULL;
    InterlockedIncrement64(&stat_disk_reads);
    if (read_sectors(ctx, first, count, buffer, fast, timing)) {
        free(buffer);
        return NULL;
    }
    *data = buffer + skip;
    if (span)
        *span = bytes;
    return buffer;
}

/* A libdeflate decompressor from the pool (FIOS creates a thread per stream request, so
 * per-thread decompressors would leak), or a new one. */
static struct libdeflate_decompressor *libdeflate_get(void)
{
    struct libdeflate_decompressor *d = NULL;
    AcquireSRWLockExclusive(&libdeflate_lock);
    if (libdeflate_pool_size > 0)
        d = libdeflate_pool[--libdeflate_pool_size];
    ReleaseSRWLockExclusive(&libdeflate_lock);
    return d ? d : libdeflate_alloc_decompressor();
}

/* Returns a decompressor to the pool, or frees it when the pool is full. */
static void libdeflate_put(struct libdeflate_decompressor *d)
{
    if (!d)
        return;
    AcquireSRWLockExclusive(&libdeflate_lock);
    if (libdeflate_pool_size < LIBDEFLATE_POOL) {
        libdeflate_pool[libdeflate_pool_size++] = d;
        d = NULL;
    }
    ReleaseSRWLockExclusive(&libdeflate_lock);
    if (d)
        libdeflate_free_decompressor(d);
}

/* Inflates with zlib; Z_STREAM_END or Z_OK is success (Z_OK returned). *out_n, when set: bytes
 * written. */
static int inflate_zlib(const uint8_t *in, uint32_t in_len, uint8_t *out, uint32_t out_len,
                        size_t *out_n)
{
    z_stream strm;
    memset(&strm, 0, sizeof(strm));
    if (inflateInit(&strm) != Z_OK)
        return Z_MEM_ERROR;
    strm.avail_in = in_len;
    strm.next_in = (Bytef *)in;
    strm.avail_out = out_len;
    strm.next_out = (Bytef *)out;
    const int ret = inflate(&strm, Z_FINISH);
    inflateEnd(&strm);
    if (out_n)
        *out_n = out_len - strm.avail_out;
    return (ret == Z_STREAM_END || ret == Z_OK) ? Z_OK : ret;
}

/* Inflates with libdeflate. Returns 0 (with *out_n set when given) or the libdeflate result. */
static int inflate_libdeflate(const uint8_t *in, uint32_t in_len, uint8_t *out, uint32_t out_len,
                              size_t *out_n)
{
    struct libdeflate_decompressor *d = libdeflate_get();
    if (!d)
        return -1;
    size_t n = 0;
    const enum libdeflate_result r = libdeflate_zlib_decompress(d, in, in_len, out, out_len, &n);
    libdeflate_put(d);
    if (r == LIBDEFLATE_SUCCESS && out_n)
        *out_n = n;
    return (int)r;
}

/* Decides between libdeflate and zlib on the first compressed block: it is decoded both ways and
 * compared (ORBIS_PFSC_LIBDEFLATE=0 skips libdeflate). Returns zlib's result for the block. */
static int choose_inflater(const uint8_t *in, uint32_t in_len, uint8_t *out, uint32_t out_len)
{
    const int want = env_flag("ORBIS_PFSC_LIBDEFLATE", 1);
    size_t zlib_n = 0, libdeflate_n = 0;
    const int zlib_result = inflate_zlib(in, in_len, out, out_len, &zlib_n);
    int ok = 0, libdeflate_result = -1;
    if (want && zlib_result == Z_OK) {
        uint8_t *copy = malloc(out_len);
        if (copy) {
            libdeflate_result = inflate_libdeflate(in, in_len, copy, out_len, &libdeflate_n);
            ok = libdeflate_result == 0 && libdeflate_n == zlib_n && !memcmp(copy, out, zlib_n);
            free(copy);
        }
    }
    printf("PKG: PFSC inflate via %s\n", ok      ? "libdeflate, checked against zlib"
                                         : !want ? "zlib (ORBIS_PFSC_LIBDEFLATE=0)"
                                                 : "zlib (libdeflate check failed)");
    if (want && !ok)
        printf("PKG: libdeflate check: zlib %d (%zu bytes), libdeflate %d (%zu bytes)\n",
               zlib_result, zlib_n, libdeflate_result, libdeflate_n);
    fflush(stdout);
    InterlockedExchange(&libdeflate_state, ok ? 1 : 0);
    return zlib_result;
}

/* Inflates one compressed PFSC block; returns Z_OK or a zlib error code. Fast reads use
 * libdeflate once it has checked out, falling back to zlib for any block it refuses. */
static int inflate_block(const uint8_t *in, uint32_t in_len, uint8_t *out, uint32_t out_len,
                         int fast)
{
    if (!fast)
        return inflate_zlib(in, in_len, out, out_len, NULL);
    LONG state = libdeflate_state;
    if (state < 0 && InterlockedCompareExchange(&libdeflate_state, 2, -1) == -1)
        return choose_inflater(in, in_len, out, out_len);
    if (state == 1 && inflate_libdeflate(in, in_len, out, out_len, NULL) == 0)
        return Z_OK;
    return inflate_zlib(in, in_len, out, out_len, NULL);
}

/* Adds one decoded block to the read statistics. */
static void stats_note_block(const PfscTiming *timing, int64_t inflate_ns, size_t span)
{
    InterlockedAdd64(&stat_read_ns, timing->read_ns);
    InterlockedAdd64(&stat_decrypt_ns, timing->decrypt_ns);
    InterlockedAdd64(&stat_inflate_ns, inflate_ns);
    InterlockedAdd64(&stat_bytes, (LONG64)span);
    InterlockedIncrement64(&stat_blocks);
}

/* With ORBIS_FRAME_STATS=1: one 'PFSC reads (5 s)' line every 5 s while blocks are read. */
static void print_stats(void)
{
    static int enabled = -1;
    if (enabled < 0)
        enabled = env_flag("ORBIS_FRAME_STATS", 0);
    if (!enabled)
        return;
    const LONG64 now = (LONG64)GetTickCount64(), last = stat_last_print;
    if (now - last < PFSC_STATS_MS ||
        InterlockedCompareExchange64(&stat_last_print, now, last) != last)
        return;
    const LONG64 blocks = InterlockedExchange64(&stat_blocks, 0);
    const LONG64 hits = InterlockedExchange64(&stat_hits, 0);
    const LONG64 read = InterlockedExchange64(&stat_read_ns, 0);
    const LONG64 decrypt = InterlockedExchange64(&stat_decrypt_ns, 0);
    const LONG64 inflated = InterlockedExchange64(&stat_inflate_ns, 0);
    const LONG64 bytes = InterlockedExchange64(&stat_bytes, 0);
    const LONG64 disk_reads = InterlockedExchange64(&stat_disk_reads, 0);
    const LONG64 run_blocks = InterlockedExchange64(&stat_run_blocks, 0);
    if (!blocks && !hits)
        return;
    printf("PFSC reads (5 s): %lld blocks decoded (%.1f MiB from disk in %lld reads, %lld blocks "
           "in runs), %lld cache hits; disk %.1f ms, decrypt %.1f ms (%s), inflate %.1f ms (%s)\n",
           (long long)blocks, bytes / 1048576.0, (long long)disk_reads, (long long)run_blocks,
           (long long)hits, read / 1e6, decrypt / 1e6,
           pfsc_evp_ok == 1 ? "EVP" : "software", inflated / 1e6,
           libdeflate_state == 1 ? "libdeflate" : "zlib");
    fflush(stdout);
}

/* 1 for the fast block reader (default), 0 for the serialized one (ORBIS_PFSC_FAST=0). The
 * choice is printed once. */
static int fast_reads_enabled(void)
{
    static int fast = -1;
    if (fast < 0) {
        fast = env_flag("ORBIS_PFSC_FAST", 1);
        printf("PKG: PFSC block reads: %s (ORBIS_PFSC_FAST)\n",
               fast ? "fast (lock only around the cache)"
                    : "original (one lock for read, decrypt, inflate)");
        fflush(stdout);
    }
    return fast;
}

/* The cache slot holding block `index`, or NULL. The caller holds ctx->lock. */
static PfscCacheSlot *cache_find(PfscContext *ctx, uint32_t index)
{
    for (int i = 0; i < PFSC_CACHE_BLOCKS; ++i)
        if (ctx->cache[i].valid && ctx->cache[i].block_idx == index)
            return &ctx->cache[i];
    return NULL;
}

/* Stores block `index` in the first free slot, or over the least recently used one. The caller
 * holds ctx->lock. */
static void cache_store(PfscContext *ctx, uint32_t index, const uint8_t *data)
{
    PfscCacheSlot *victim = &ctx->cache[0];
    for (int i = 0; i < PFSC_CACHE_BLOCKS; ++i) {
        if (!ctx->cache[i].valid) {
            victim = &ctx->cache[i];
            break;
        }
        if (ctx->cache[i].last_access < victim->last_access)
            victim = &ctx->cache[i];
    }
    memcpy(victim->data, data, ctx->block_sz);
    victim->block_idx = index;
    victim->valid = 1;
    victim->last_access = ++ctx->access_counter;
}

/* Decodes PFSC block `index` into `out` (block_sz bytes): reads the sectors covering its
 * compressed bytes, decrypts and inflates them (a block of exactly block_sz bytes is stored
 * uncompressed). Fast reads use hardware AES and libdeflate when they check out and record
 * their timing. */
static int decode_block(PfscContext *ctx, uint32_t index, uint8_t *out, int fast)
{
    const uint64_t start = ctx->sector_map[index], end = ctx->sector_map[index + 1];
    if (end < start)
        return -1;
    const uint32_t length = (uint32_t)(end - start);
    if (length == 0 || length > ctx->block_sz)
        return -1;
    PfscTiming timing = {0};
    const uint8_t *data;
    size_t span;
    uint8_t *sectors = read_range(ctx, ctx->pfsc_offset + start, length, fast,
                                  fast ? &timing : NULL, &data, &span);
    if (!sectors)
        return -1;
    const int64_t inflate_start = fast ? now_ns() : 0;
    int result = 0;
    if (length == ctx->block_sz) {
        memcpy(out, data, ctx->block_sz);
    } else {
        const int code = inflate_block(data, length, out, ctx->block_sz, fast);
        if (code != Z_OK) {
            fprintf(stderr, "PKG: PFSC block %u decompression failed (code %d)\n", index, code);
            result = -1;
        }
    }
    free(sectors);
    if (fast && !result)
        stats_note_block(&timing, now_ns() - inflate_start, span);
    return result;
}

/* Block `index` of a PFSC image through its cache. The serialized reader (ORBIS_PFSC_FAST=0,
 * and always while mounting) holds the image lock across the whole decode; the fast reader
 * holds it only around the cache, so two readers may decode the same block at once (wasted
 * work, same result) instead of every FIOS reader waiting behind the others. */
static int read_block(PfscContext *ctx, uint32_t index, uint8_t *out, int fast)
{
    if (!ctx || index >= ctx->num_blocks)
        return -1;
    AcquireSRWLockExclusive(&ctx->lock);
    PfscCacheSlot *hit = cache_find(ctx, index);
    if (hit) {
        hit->last_access = ++ctx->access_counter;
        memcpy(out, hit->data, ctx->block_sz);
        ReleaseSRWLockExclusive(&ctx->lock);
        if (fast) {
            InterlockedIncrement64(&stat_hits);
            print_stats();
        }
        return 0;
    }
    if (!fast) {
        int result = decode_block(ctx, index, out, 0);
        if (!result)
            cache_store(ctx, index, out);
        ReleaseSRWLockExclusive(&ctx->lock);
        return result;
    }
    ReleaseSRWLockExclusive(&ctx->lock);
    if (decode_block(ctx, index, out, 1))
        return -1;
    AcquireSRWLockExclusive(&ctx->lock);
    if (!cache_find(ctx, index))
        cache_store(ctx, index, out);
    ReleaseSRWLockExclusive(&ctx->lock);
    print_stats();
    return 0;
}

/* Block size of a PFSC image (64 KiB when its header gives none). */
static uint32_t block_size_of(const PfscContext *ctx)
{
    return ctx->block_sz ? ctx->block_sz : PFSC_BLOCK_SIZE;
}

/* orbisport (2026-11-28): a run of up to PFSC_RUN_MAX consecutive blocks decoded from one read.
 * Their compressed bytes are contiguous in the image, so one ReadFile (and one decrypt) covers
 * them all instead of one per 64 KiB block: on a hard disk the per-block reads were seeks in a row
 * (Spider-Man streaming: up to 1.5 s of disk time per 5 s for ~40 MiB, ~30 MB/s, on an HDD). */
#define PFSC_RUN_MAX 32

/* Decodes blocks [first, first + count) into `out` (count * block_sz bytes) from one read of their
 * sectors (fast reads only). Returns 0 or -1 (the caller then decodes block by block). */
static int decode_run(PfscContext *ctx, uint32_t first, uint32_t count, uint8_t *out)
{
    const uint64_t start = ctx->sector_map[first], end = ctx->sector_map[first + count];
    if (end <= start || end - start > (uint64_t)count * ctx->block_sz)
        return -1;
    PfscTiming timing = {0};
    const uint8_t *data;
    size_t span;
    uint8_t *sectors = read_range(ctx, ctx->pfsc_offset + start, end - start, 1, &timing, &data,
                                  &span);
    if (!sectors)
        return -1;
    int result = 0;
    for (uint32_t i = 0; i < count && !result; ++i) {
        const uint64_t a = ctx->sector_map[first + i], b = ctx->sector_map[first + i + 1];
        const uint32_t length = (uint32_t)(b - a);
        uint8_t *dst = out + (size_t)i * ctx->block_sz;
        const int64_t inflate_start = now_ns();
        if (b < a || length == 0 || length > ctx->block_sz)
            result = -1;
        else if (length == ctx->block_sz)
            memcpy(dst, data + (a - start), ctx->block_sz);
        else if (inflate_block(data + (a - start), length, dst, ctx->block_sz, 1) != Z_OK)
            result = -1;
        stats_note_block(i == 0 ? &timing : &(PfscTiming){0}, now_ns() - inflate_start,
                         i == 0 ? span : 0);
    }
    free(sectors);
    if (!result)
        InterlockedAdd64(&stat_run_blocks, count);
    return result;
}

/* How many blocks from `first` (up to `last` and PFSC_RUN_MAX) are not in the cache. */
static uint32_t uncached_run(PfscContext *ctx, uint32_t first, uint32_t last)
{
    uint32_t n = 0;
    AcquireSRWLockExclusive(&ctx->lock);
    while (first + n <= last && n < PFSC_RUN_MAX && !cache_find(ctx, first + n))
        ++n;
    ReleaseSRWLockExclusive(&ctx->lock);
    return n;
}

/* Fills `out` (count * block_sz bytes) with blocks [first, first + count): one read for the run
 * when the fast reader is on and the run is longer than a block, else block by block. The decoded
 * blocks go into the cache. Returns 0 or -1. */
static int read_blocks(PfscContext *ctx, uint32_t first, uint32_t count, uint8_t *out, int fast)
{
    if (fast && count > 1 && decode_run(ctx, first, count, out) == 0) {
        AcquireSRWLockExclusive(&ctx->lock);
        for (uint32_t i = 0; i < count; ++i)
            if (!cache_find(ctx, first + i))
                cache_store(ctx, first + i, out + (size_t)i * ctx->block_sz);
        ReleaseSRWLockExclusive(&ctx->lock);
        print_stats();
        return 0;
    }
    for (uint32_t i = 0; i < count; ++i)
        if (read_block(ctx, first + i, out + (size_t)i * ctx->block_sz, fast))
            return -1;
    return 0;
}

/* orbisport (2026-12-01): the block buffer of pfsc_read, one per thread, kept between reads. A ~2 MiB
 * malloc / free per read goes to VirtualAlloc / VirtualFree each time (too large for the heap's
 * cache): Spider-Man's streaming did that 1,591 times in 83 s on one thread (WPR trace
 * sm_slow_20261201_022109: ~3.5 GB committed and released, every page demand-zeroed), all through
 * the process address-space lock that view maps and protection changes also need. */
static uint8_t *pfsc_scratch(size_t bytes)
{
    static _Thread_local uint8_t *buf;
    static _Thread_local size_t cap;
    if (bytes > cap) {
        uint8_t *grown = realloc(buf, bytes);
        if (!grown)
            return NULL;
        buf = grown;
        cap = bytes;
    }
    return buf;
}

/* Reads up to `size` bytes at `offset` of the decompressed PFSC stream. Returns the count read
 * (fewer when a block fails after some bytes were copied), 0 at the end, or -1. */
static int64_t pfsc_read(PfscContext *ctx, void *buf, uint64_t size, uint64_t offset)
{
    if (!ctx || !buf)
        return -1;
    if (offset >= ctx->data_length)
        return 0;
    uint64_t available = ctx->data_length - offset;
    uint64_t to_read = size < available ? size : available;
    if (to_read == 0)
        return 0;
    uint32_t block_size = block_size_of(ctx);
    uint32_t first = (uint32_t)(offset / block_size);
    uint32_t last = (uint32_t)((offset + to_read - 1) / block_size);
    const int fast = fast_reads_enabled();
    static int runs_on = -1; /* ORBIS_PFSC_RUNS=0: one read per block (A/B) */
    if (runs_on < 0)
        runs_on = env_flag("ORBIS_PFSC_RUNS", 1);
    uint8_t *blocks = pfsc_scratch((size_t)block_size * (fast ? PFSC_RUN_MAX : 1));
    if (!blocks)
        return -1;
    uint64_t copied = 0;
    for (uint32_t b = first; b <= last && copied < to_read;) {
        const uint32_t run = fast && runs_on ? uncached_run(ctx, b, last) : 0;
        const uint32_t count = run > 1 ? run : 1;
        if (read_blocks(ctx, b, count, blocks, fast))
            return copied > 0 ? (int64_t)copied : -1;
        for (uint32_t i = 0; i < count && copied < to_read; ++i, ++b) {
            uint64_t within = offset + copied - (uint64_t)b * block_size;
            uint64_t chunk = block_size - within;
            if (chunk > to_read - copied)
                chunk = to_read - copied;
            memcpy((uint8_t *)buf + copied, blocks + (size_t)i * block_size + within, (size_t)chunk);
            copied += chunk;
        }
    }
    return (int64_t)copied;
}

/* A key component as an OpenSSL big number. */
static BIGNUM *to_bignum(KeyPart part)
{
    return BN_bin2bn(part.data, (int)part.size, NULL);
}

/* RSA-decrypts a 256-byte `ciphertext` with `keys` (PKCS#1 padding) into its first 32 bytes. */
static int rsa_decrypt_key(const unsigned char *ciphertext, const RsaKeyset *keys,
                           unsigned char *out_32)
{
    RSA *rsa = RSA_new();
    if (!rsa)
        return -1;
    RSA_set0_key(rsa, to_bignum(keys->modulus), to_bignum(keys->public_exponent),
                 to_bignum(keys->private_exponent));
    RSA_set0_factors(rsa, to_bignum(keys->prime1), to_bignum(keys->prime2));
    RSA_set0_crt_params(rsa, to_bignum(keys->exponent1), to_bignum(keys->exponent2),
                        to_bignum(keys->coefficient));
    unsigned char plain[256];
    int length = RSA_private_decrypt(256, ciphertext, plain, rsa, RSA_PKCS1_PADDING);
    RSA_free(rsa);
    if (length < 32)
        return -1;
    memcpy(out_32, plain, 32);
    return 0;
}

/* Finds key entries 0x10 and 0x20 in the package entry table. */
static int find_key_entries(const uint8_t *table, uint32_t count, KeyEntry *keys,
                            KeyEntry *image_key)
{
    memset(keys, 0, sizeof(*keys));
    memset(image_key, 0, sizeof(*image_key));
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t *entry = table + (size_t)i * PKG_ENTRY_SIZE;
        uint32_t id = rd_be32(entry);
        KeyEntry *target = id == PKG_ENTRY_KEYS        ? keys
                           : id == PKG_ENTRY_IMAGE_KEY ? image_key
                                                       : NULL;
        if (!target)
            continue;
        memcpy(target->record, entry, PKG_ENTRY_SIZE);
        target->offset = rd_be32(entry + 16);
        target->found = 1;
    }
    if (keys->found && image_key->found)
        return 0;
    fprintf(stderr, "PKG: missing entry 0x10 or 0x20 keys for encrypted PFS\n");
    return -1;
}

/* EKPFS from the image key entry: AES-128-CBC with the second half of `iv_key` as key and its
 * first half as IV, then RSA with the fake-signing key. */
static int decrypt_ekpfs(HANDLE h, uint32_t image_key_offset, const uint8_t *iv_key, uint8_t *ekpfs)
{
    uint8_t encrypted[256], image_key[256];
    if (read_at(h, image_key_offset, encrypted, sizeof(encrypted)))
        return -1;
    EVP_CIPHER_CTX *cbc = EVP_CIPHER_CTX_new();
    if (!cbc)
        return -1;
    EVP_DecryptInit_ex(cbc, EVP_aes_128_cbc(), NULL, iv_key + 16, iv_key);
    EVP_CIPHER_CTX_set_padding(cbc, 0);
    int out_length = 0;
    EVP_DecryptUpdate(cbc, image_key, &out_length, encrypted, sizeof(encrypted));
    EVP_CIPHER_CTX_free(cbc);
    if (rsa_decrypt_key(image_key, &fake_keyset, ekpfs)) {
        fprintf(
            stderr,
            "PKG: encrypted PFS: failed to decrypt EKPFS (retail packages require console keys)\n");
        return -1;
    }
    return 0;
}

/* Derives the PFS data and tweak keys of a fake-signed package:
 *  - DK3 = RSA(console key) of key entry 0x10's fourth 256-byte key (after its 32-byte header and
 *    224-byte digest table);
 *  - iv_key = SHA256(entry 0x20's 32-byte table record + DK3);
 *  - EKPFS = the image key entry decrypted with iv_key, then with the fake-signing key;
 *  - HMAC-SHA256(EKPFS, uint32_le(1) + the image's 16-byte seed) = tweak key + data key. */
static int derive_fpkg_pfs_keys(HANDLE h, const uint8_t *table, uint32_t count,
                                uint64_t pfs_image_offset, uint8_t *data_key, uint8_t *tweak_key)
{
    KeyEntry keys, image_key;
    if (find_key_entries(table, count, &keys, &image_key))
        return -1;
    uint8_t key1_3[256], dk3[32];
    if (read_at(h, keys.offset + 32 + 224 + 3 * 256, key1_3, sizeof(key1_3)))
        return -1;
    if (rsa_decrypt_key(key1_3, &dk3_keyset, dk3)) {
        fprintf(
            stderr,
            "PKG: encrypted PFS: failed to decrypt DK3 (retail packages require console keys)\n");
        return -1;
    }
    uint8_t concat[64], iv_key[32], ekpfs[32], seed[16];
    memcpy(concat, image_key.record, 32);
    memcpy(concat + 32, dk3, 32);
    EVP_Q_digest(NULL, "SHA256", NULL, concat, sizeof(concat), iv_key, NULL);
    if (decrypt_ekpfs(h, image_key.offset, iv_key, ekpfs))
        return -1;
    if (read_at(h, pfs_image_offset + PFS_SEED_OFFSET, seed, sizeof(seed)))
        return -1;
    uint8_t message[20], digest[32];
    uint32_t one = 1;
    unsigned int digest_length = sizeof(digest);
    memcpy(message, &one, 4);
    memcpy(message + 4, seed, 16);
    HMAC(EVP_sha256(), ekpfs, 32, message, sizeof(message), digest, &digest_length);
    memcpy(tweak_key, digest, 16);
    memcpy(data_key, digest + 16, 16);
    return 0;
}

/* 1 for a PFS superblock of version 1 with one of the magic spellings seen in packages. */
static int pfs_header_valid(const PfsHdr *h)
{
    return h->version == 1 &&
           (h->magic == PFS_MAGIC || h->magic == PFS_MAGIC_DECIMAL || h->magic == 0x01332a0b);
}

/* Where the PFSC file starts in the outer image: the first 64 KiB step from 128 KiB whose sector
 * holds the PFSC magic, searched up to twice the package's PFS cache size. */
static int locate_pfsc(PfscContext *ctx, uint32_t pfs_cache_size, uint64_t *offset)
{
    uint64_t limit = pfs_cache_size ? (uint64_t)pfs_cache_size * 2 : PFSC_SEARCH_LIMIT;
    uint8_t sector[PFS_SECTOR];
    for (uint64_t at = PFSC_SEARCH_START; at < limit; at += PFSC_SEARCH_STEP) {
        if (!read_sectors(ctx, at / PFS_SECTOR, 1, sector, 0, NULL) &&
            rd_le32(sector) == PFSC_MAGIC) {
            *offset = at;
            return 0;
        }
    }
    fprintf(stderr, "PKG: pfs_image.dat (PFSC) not found in outer PFS\n");
    return -1;
}

/* Reads the PFSC header at ctx->pfsc_offset: block size, stream length and the block offset
 * table (num_blocks + 1 offsets). */
static int read_pfsc_header(PfscContext *ctx)
{
    uint8_t sector[PFS_SECTOR];
    if (read_sectors(ctx, ctx->pfsc_offset / PFS_SECTOR, 1, sector, 0, NULL)) {
        fprintf(stderr, "PKG: failed to read PFSC header\n");
        return -1;
    }
    PFSCHdr header;
    memcpy(&header, sector, sizeof(header));
    if (header.magic != (int32_t)PFSC_MAGIC) {
        fprintf(stderr, "PKG: invalid PFSC magic 0x%x\n", header.magic);
        return -1;
    }
    ctx->block_sz = header.block_sz ? (uint32_t)header.block_sz : PFSC_BLOCK_SIZE;
    ctx->data_length = (uint64_t)header.data_length;
    uint32_t stride = header.block_sz2 ? (uint32_t)header.block_sz2 : ctx->block_sz;
    ctx->num_blocks = (uint32_t)(ctx->data_length / stride);
    size_t table_bytes = (size_t)(ctx->num_blocks + 1) * sizeof(uint64_t);
    ctx->sector_map = malloc(table_bytes);
    if (!ctx->sector_map)
        return -1;
    const uint8_t *data;
    uint8_t *sectors = read_range(ctx, ctx->pfsc_offset + (uint64_t)header.block_offsets,
                                  table_bytes, 0, NULL, &data, NULL);
    if (!sectors) {
        free(ctx->sector_map);
        ctx->sector_map = NULL;
        fprintf(stderr, "PKG: failed to read PFSC sector map\n");
        return -1;
    }
    memcpy(ctx->sector_map, data, table_bytes);
    free(sectors);
    return 0;
}

/* Every inode of the inner PFS (blocks 1.. of the stream, 168 bytes each), or NULL. */
static PfsIno *read_inodes(PfscContext *ctx, uint32_t count)
{
    PfsIno *inodes = malloc((size_t)count * sizeof(PfsIno));
    uint8_t *block = malloc(PFSC_BLOCK_SIZE);
    if (!inodes || !block) {
        free(inodes);
        free(block);
        return NULL;
    }
    uint32_t per_block = ctx->block_sz / PFS_INODE_SIZE;
    uint32_t blocks = (count + per_block - 1) / per_block;
    for (uint32_t b = 0; b < blocks; ++b) {
        if (read_block(ctx, 1 + b, block, 0)) {
            fprintf(stderr, "PKG: failed to read inner PFS inode block %u\n", 1 + b);
            free(inodes);
            free(block);
            return NULL;
        }
        uint32_t first = b * per_block;
        uint32_t in_block = first + per_block > count ? count - first : per_block;
        for (uint32_t k = 0; k < in_block; ++k)
            memcpy(&inodes[first + k], block + (size_t)k * PFS_INODE_SIZE, sizeof(PfsIno));
    }
    free(block);
    return inodes;
}

/* Size of a directory inode's records: its size, or its block count times the block size. */
static uint64_t directory_size(const PfscContext *ctx, const PfsIno *ino)
{
    return ino->size > 0 ? (uint64_t)ino->size : (uint64_t)ino->blocks * block_size_of(ctx);
}

/* The next record of a directory buffer at *pos, filled into `entry`. Returns 0 at the end or on
 * a malformed record (zero lengths, or a record past the bytes read). */
static int next_dirent(const uint8_t *buf, int64_t length, uint64_t *pos, PfsDirent *entry)
{
    if (*pos + PFS_DIR_RECORD_SIZE > (uint64_t)length)
        return 0;
    const uint8_t *record = buf + *pos;
    uint32_t name_length = rd_le32(record + 8);
    uint32_t record_length = rd_le32(record + 12);
    if (record_length == 0 || name_length == 0 || *pos + record_length > (uint64_t)length ||
        *pos + PFS_DIR_RECORD_SIZE + name_length > (uint64_t)length)
        return 0;
    size_t copy = name_length < sizeof(entry->name) - 1 ? name_length : sizeof(entry->name) - 1;
    entry->inode = rd_le32(record);
    memcpy(entry->name, record + PFS_DIR_RECORD_SIZE, copy);
    entry->name[copy] = '\0';
    *pos += record_length;
    return 1;
}

/* Guest path of `name` inside directory `parent`. */
static void child_guest_path(const char *parent, const char *name, char *out, size_t size)
{
    if (!strcmp(parent, "/app0") || !strcmp(parent, "/app0/"))
        snprintf(out, size, "/app0/%s", name);
    else
        snprintf(out, size, "%s/%s", parent, name);
}

/* Prints a directory inode's fields (ORBIS_PKG_DEBUG). */
static void debug_directory(uint32_t number, const char *path, const PfsIno *ino)
{
    printf("PKG debug: dir inode %u (%s): mode 0x%x size %lld blocks %u db[0] %d db[1] %d "
           "ib[0] %d\n",
           number, path, ino->mode, (long long)ino->size, ino->blocks, ino->db[0], ino->db[1],
           ino->ib[0]);
}

/* Prints what a directory read returned and its first record (ORBIS_PKG_DEBUG). */
static void debug_directory_read(uint32_t number, int64_t got, uint64_t size, uint64_t at,
                                 const uint8_t *buf)
{
    int whole = got >= PFS_DIR_RECORD_SIZE;
    printf("PKG debug: dir inode %u: read %lld of %llu bytes at stream offset 0x%llx; first "
           "record ino %u type %u namelen %u reclen %u\n",
           number, (long long)got, (unsigned long long)size, (unsigned long long)at,
           whole ? rd_le32(buf) : 0, whole ? rd_le32(buf + 4) : 0, whole ? rd_le32(buf + 8) : 0,
           whole ? rd_le32(buf + 12) : 0);
}

/* Mounts the files and subdirectories of directory inode `number` (up to 16 levels deep). File
 * offsets point into the decompressed PFSC stream. */
static void mount_directory(PfscContext *ctx, const PfsIno *inodes, uint32_t count, uint32_t number,
                            const char *path, int is_update, int depth)
{
    if (depth > PFS_MAX_DEPTH || number >= count)
        return;
    const PfsIno *ino = &inodes[number];
    const int verbose = pkg_debug_on() && depth <= 1;
    if (verbose)
        debug_directory(number, path, ino);
    if (!(ino->mode & PFS_MODE_DIR))
        return;
    uint64_t size = directory_size(ctx, ino);
    if (size == 0 || size > PFS_DIR_MAX_SIZE) {
        if (pkg_debug_on())
            printf("PKG debug: dir inode %u: size %llu out of range\n", number,
                   (unsigned long long)size);
        return;
    }
    uint8_t *buf = malloc((size_t)size);
    if (!buf)
        return;
    uint64_t at = (uint64_t)ino->db[0] * block_size_of(ctx);
    int64_t got = pfsc_read(ctx, buf, size, at);
    if (verbose)
        debug_directory_read(number, got, size, at, buf);
    PfsDirent entry;
    for (uint64_t pos = 0; got > 0 && next_dirent(buf, got, &pos, &entry);) {
        if (!strcmp(entry.name, ".") || !strcmp(entry.name, "..") ||
            !strcmp(entry.name, "flat_path_table") || entry.inode >= count)
            continue;
        char child[VFS_PATH_MAX];
        child_guest_path(path, entry.name, child, sizeof(child));
        const PfsIno *c = &inodes[entry.inode];
        if (c->mode & PFS_MODE_DIR) {
            add_vfs_dir(child, ctx->file, is_update);
            mount_directory(ctx, inodes, count, entry.inode, child, is_update, depth + 1);
        } else {
            VfsSource source = {ctx->file,
                                (uint64_t)c->db[0] * block_size_of(ctx),
                                (uint64_t)c->size,
                                0,
                                is_update,
                                1,
                                ctx};
            add_vfs_file(child, &source);
        }
    }
    free(buf);
}

/* The user root ("uroot") inode, found by name in the super-root directory. Most packages have
 * it at inode 2 (super-root 0, flat_path_table 1, uroot 2); Ghost of Tsushima 2.24 has one more
 * file there and uroot at inode 3. Falls back to 2. */
static uint32_t find_uroot_ino(PfscContext *ctx, const PfsIno *inodes, uint32_t count,
                               uint32_t superroot)
{
    if (superroot >= count || !(inodes[superroot].mode & PFS_MODE_DIR))
        return PFS_DEFAULT_UROOT;
    const PfsIno *ino = &inodes[superroot];
    uint64_t size = directory_size(ctx, ino);
    if (size == 0 || size > PFS_ROOT_MAX_SIZE)
        return PFS_DEFAULT_UROOT;
    uint8_t *buf = malloc((size_t)size);
    if (!buf)
        return PFS_DEFAULT_UROOT;
    int64_t got = pfsc_read(ctx, buf, size, (uint64_t)ino->db[0] * block_size_of(ctx));
    uint32_t found = PFS_DEFAULT_UROOT;
    PfsDirent entry;
    for (uint64_t pos = 0; got > 0 && next_dirent(buf, got, &pos, &entry);) {
        if (!strcmp(entry.name, "uroot") && entry.inode < count) {
            found = entry.inode;
            break;
        }
    }
    free(buf);
    if (found != PFS_DEFAULT_UROOT)
        printf("PKG: user root is inode %u (not 2)\n", found);
    return found;
}

/* Prints the outer and inner PFS geometry (ORBIS_PKG_DEBUG). */
static void debug_pfs(const PfsHdr *outer, const PfscContext *ctx, const PfsHdr *inner)
{
    printf("PKG debug: outer mode 0x%x (encrypted %d), PFSC at 0x%llx: block_sz %u data_length "
           "0x%llx blocks %u; inner PFS: mode 0x%x block_size 0x%x dinode_count %lld "
           "dinode_blocks %lld superroot %lld\n",
           outer->mode, ctx->is_encrypted, (unsigned long long)ctx->pfsc_offset, ctx->block_sz,
           (unsigned long long)ctx->data_length, ctx->num_blocks, inner->mode, inner->block_size,
           (long long)inner->dinode_count, (long long)inner->dinode_block_count,
           (long long)inner->superroot_ino);
}

/* Prints the first inodes (ORBIS_PKG_DEBUG). */
static void debug_inodes(const PfsIno *inodes, uint32_t count)
{
    for (uint32_t i = 0; i < 4 && i < count; ++i)
        printf("PKG debug: inode %u: mode 0x%x size %lld blocks %u db[0] %d\n", i, inodes[i].mode,
               (long long)inodes[i].size, inodes[i].blocks, inodes[i].db[0]);
}

/* Reads the outer PFS superblock and, for an encrypted image, derives its keys. */
static int open_outer_pfs(Package *pkg, const uint8_t *table, uint32_t entries,
                          uint64_t pfs_image_offset, PfsHdr *outer)
{
    PfscContext *ctx = &pkg->pfsc;
    if (read_at(pkg->handle, pfs_image_offset, outer, sizeof(*outer))) {
        fprintf(stderr, "PKG: cannot read outer PFS superblock at 0x%llx\n",
                (unsigned long long)pfs_image_offset);
        return -1;
    }
    if (!pfs_header_valid(outer)) {
        fprintf(stderr,
                "PKG: invalid outer PFS header: version %lld, magic 0x%llx (expected version 1, "
                "magic 0x1332a0b)\n",
                (long long)outer->version, (unsigned long long)outer->magic);
        return -1;
    }
    ctx->file = pkg->handle;
    ctx->pfs_image_offset = pfs_image_offset;
    ctx->is_encrypted = (outer->mode & PFS_MODE_ENCRYPTED) != 0;
    if (!ctx->is_encrypted)
        return 0;
    if (derive_fpkg_pfs_keys(pkg->handle, table, entries, pfs_image_offset, ctx->data_key,
                             ctx->tweak_key))
        return -1;
    AES_set_decrypt_key(ctx->data_key, 128, &ctx->aes_dec_data);
    AES_set_encrypt_key(ctx->tweak_key, 128, &ctx->aes_enc_tweak);
    return 0;
}

/* Reads the inner PFS superblock from decompressed block 0. */
static int read_inner_header(PfscContext *ctx, PfsHdr *inner)
{
    uint8_t *block = malloc(PFSC_BLOCK_SIZE);
    if (!block || read_block(ctx, 0, block, 0)) {
        free(block);
        fprintf(stderr, "PKG: failed to read inner PFS superblock\n");
        return -1;
    }
    memcpy(inner, block, sizeof(*inner));
    free(block);
    if (!pfs_header_valid(inner)) {
        fprintf(stderr, "PKG: invalid inner PFS header: version %lld, magic 0x%llx\n",
                (long long)inner->version, (unsigned long long)inner->magic);
        return -1;
    }
    return 0;
}

/* Mounts a package's game files: outer PFS, PFSC image, inner PFS inodes, then the tree under
 * the user root as /app0. */
static int mount_pfs(Package *pkg, const uint8_t *table, uint32_t entries,
                     uint64_t pfs_image_offset, uint32_t pfs_cache_size, int is_update)
{
    PfscContext *ctx = &pkg->pfsc;
    PfsHdr outer, inner;
    if (open_outer_pfs(pkg, table, entries, pfs_image_offset, &outer) ||
        locate_pfsc(ctx, pfs_cache_size, &ctx->pfsc_offset) || read_pfsc_header(ctx) ||
        read_inner_header(ctx, &inner))
        return -1;
    if (pkg_debug_on())
        debug_pfs(&outer, ctx, &inner);
    uint32_t count = (uint32_t)inner.dinode_count;
    if (count == 0 || count > PFS_MAX_INODES) {
        fprintf(stderr, "PKG: invalid inner PFS dinode count: %u\n", count);
        return -1;
    }
    PfsIno *inodes = read_inodes(ctx, count);
    if (!inodes)
        return -1;
    if (pkg_debug_on())
        debug_inodes(inodes, count);
    uint32_t uroot = find_uroot_ino(ctx, inodes, count, (uint32_t)inner.superroot_ino);
    if (uroot < count) {
        add_vfs_dir("/app0", ctx->file, is_update);
        mount_directory(ctx, inodes, count, uroot, "/app0", is_update, 0);
    }
    free(inodes);
    return 0;
}

/* The package's entry table (`count` 32-byte entries at `offset`), in a new buffer, or NULL. */
static uint8_t *read_entry_table(HANDLE h, uint32_t offset, uint32_t count)
{
    size_t size = (size_t)count * PKG_ENTRY_SIZE;
    uint8_t *table = malloc(size);
    if (table && read_at(h, offset, table, (DWORD)size)) {
        free(table);
        table = NULL;
    }
    return table;
}

/* The entry name table (entry 0x0200), NUL terminated, in a new buffer (*size bytes), or NULL. */
static char *read_name_table(HANDLE h, const uint8_t *table, uint32_t count, uint32_t *size)
{
    *size = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t *e = table + (size_t)i * PKG_ENTRY_SIZE;
        uint32_t length = rd_be32(e + 20);
        if (rd_be32(e) != PKG_ENTRY_NAMES || length == 0 || length >= (1u << 20))
            continue;
        char *names = malloc(length + 1);
        if (!names || read_at(h, rd_be32(e + 16), names, length)) {
            free(names);
            return NULL;
        }
        names[length] = 0;
        *size = length;
        return names;
    }
    return NULL;
}

/* Guest path of a package entry: every named entry is a sce_sys file (param.sfo, playgo-chunk.dat,
 * trophy files, ...); unnamed entries are recognized by id. Returns 0 when the entry has none. */
static int entry_guest_path(const char *names, uint32_t names_size, const uint8_t *entry, char *out,
                            size_t size)
{
    uint32_t id = rd_be32(entry), name_offset = rd_be32(entry + 4);
    if (names && name_offset < names_size) {
        const char *name = names + name_offset;
        for (size_t i = 0; i < sizeof(fixed_entry_names) / sizeof(*fixed_entry_names); ++i)
            if (!strncmp(name, fixed_entry_names[i], strlen(fixed_entry_names[i])))
                name = fixed_entry_names[i];
        snprintf(out, size, "/app0/sce_sys/%s", name);
        return 1;
    }
    for (size_t i = 0; i < sizeof(known_entries) / sizeof(*known_entries); ++i) {
        if (known_entries[i].id == id) {
            snprintf(out, size, "%s", known_entries[i].path);
            return 1;
        }
    }
    return 0;
}

/* Remembers where param.sfo lives (the update package's wins). */
static void remember_sfo(HANDLE h, uint32_t offset, uint32_t size, int is_update)
{
    if (!is_update && has_sfo)
        return;
    memset(&sfo_file, 0, sizeof(sfo_file));
    sfo_file.handle = h;
    sfo_file.offset = offset;
    sfo_file.size = size;
    sfo_file.is_update = is_update;
    snprintf(sfo_file.guest_path, sizeof(sfo_file.guest_path), "/app0/sce_sys/param.sfo");
    has_sfo = 1;
}

/* Mounts the metadata files of the entry table under /app0/sce_sys. */
static void mount_entries(HANDLE h, const uint8_t *table, uint32_t count, int is_update)
{
    uint32_t names_size;
    char *names = read_name_table(h, table, count, &names_size);
    add_vfs_dir("/app0", h, is_update);
    add_vfs_dir("/app0/sce_sys", h, is_update);
    add_vfs_dir("/app0/sce_module", h, is_update);
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t *e = table + (size_t)i * PKG_ENTRY_SIZE;
        uint32_t offset = rd_be32(e + 16), size = rd_be32(e + 20);
        char path[VFS_PATH_MAX];
        if (size == 0 || !entry_guest_path(names, names_size, e, path, sizeof(path)))
            continue;
        VfsSource source = {h, offset, size, 0, is_update, 0, NULL};
        add_vfs_file(path, &source);
        if (!strcmp(path, "/app0/sce_sys/param.sfo"))
            remember_sfo(h, offset, size, is_update);
    }
    free(names);
}

/* Offset and cache size of the outer PFS image, from the package's extended header at 0x400. */
static void read_pfs_geometry(HANDLE h, uint64_t *offset, uint32_t *cache_size)
{
    uint8_t ext[0x50];
    *offset = PKG_DEFAULT_PFS_AT;
    *cache_size = PKG_DEFAULT_PFS_SIZE;
    if (read_at(h, PKG_EXT_HEADER, ext, sizeof(ext)))
        return;
    if (rd_be64(ext + 0x10))
        *offset = rd_be64(ext + 0x10);
    if (rd_be32(ext + 0x3C))
        *cache_size = rd_be32(ext + 0x3C);
}

/* Mounts the entries and the PFS tree of an open package. */
static int mount_package_contents(Package *pkg, const char *path, int is_update)
{
    uint8_t header[0x80];
    if (read_at(pkg->handle, 0, header, sizeof(header))) {
        fprintf(stderr, "PKG: cannot read header of %s\n", path);
        return -1;
    }
    if (rd_be32(header) != PKG_MAGIC) {
        fprintf(stderr, "PKG: invalid magic in %s\n", path);
        return -1;
    }
    uint32_t table_offset = rd_be32(header + 0x18), entries = rd_be32(header + 0x10);
    if (entries == 0 || entries > PKG_MAX_ENTRIES)
        return -1;
    uint8_t *table = read_entry_table(pkg->handle, table_offset, entries);
    if (!table)
        return -1;
    mount_entries(pkg->handle, table, entries, is_update);
    uint64_t pfs_offset;
    uint32_t pfs_cache_size;
    read_pfs_geometry(pkg->handle, &pfs_offset, &pfs_cache_size);
    mount_pfs(pkg, table, entries, pfs_offset, pfs_cache_size, is_update);
    free(table);
    return 0;
}

/* Opens and mounts one package (nothing when `path` is not a package). */
static void mount_package(Package *pkg, const char *path, int is_update)
{
    if (!path || !pkg_is_pkg(path))
        return;
    pkg->handle = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, NULL);
    if (pkg->handle == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "PKG: failed to open %s PKG: %s\n", is_update ? "update" : "base", path);
        return;
    }
    mount_package_contents(pkg, path, is_update);
}

/* ORBIS_VFS_LIST=1: prints every mounted path with its size. */
static void list_mounted_files(void)
{
    for (size_t i = 0; i < vfs_count; ++i)
        printf("PKG VFS file: %s%s %llu%s\n", vfs_files[i].guest_path,
               vfs_files[i].is_dir ? "/" : "", (unsigned long long)vfs_files[i].size,
               vfs_files[i].is_update ? " (update)" : "");
}

/* ORBIS_VFS_DUMP=<host dir>: copies every mounted .txt file up to 64 MiB (the game's own pak
 * and chunk indexes) there, to check where a "not found" asset lives. */
static void dump_text_files(const char *dir)
{
    CreateDirectoryA(dir, NULL);
    for (size_t i = 0; i < vfs_count; ++i) {
        const PkgVirtualFile *pvf = &vfs_files[i];
        if (pvf->is_dir || !has_suffix(pvf->guest_path, ".txt") || pvf->size > VFS_DUMP_MAX_SIZE)
            continue;
        void *buf = malloc((size_t)pvf->size + 1);
        if (!buf)
            continue;
        int64_t got = pkg_vfs_read(pvf, buf, pvf->size, 0);
        char out[1024];
        snprintf(out, sizeof(out), "%s\\%s", dir, pvf->name);
        FILE *f = got >= 0 ? fopen(out, "wb") : NULL;
        if (f) {
            fwrite(buf, 1, (size_t)got, f);
            fclose(f);
        }
        printf("PKG VFS dump: %s -> %s (%lld bytes)\n", pvf->guest_path, out, (long long)got);
        free(buf);
    }
}

/* Creates the directories along a host path, from position `from` on. */
static void make_parent_dirs(char *path, size_t from)
{
    for (char *c = path + from; *c; ++c) {
        if (*c != '\\')
            continue;
        *c = 0;
        CreateDirectoryA(path, NULL);
        *c = '\\';
    }
}

/* Writes one mounted file to the host file `out` in chunks; *written = bytes written. Returns 0,
 * 1 when a read failed part way (printed), or -1 when the file cannot be created (printed). */
static int extract_file(const PkgVirtualFile *pvf, const char *out, char *buf, uint64_t *written)
{
    *written = 0;
    FILE *f = fopen(out, "wb");
    if (!f) {
        printf("PKG extract: cannot create %s\n", out);
        return -1;
    }
    int result = 0;
    while (*written < pvf->size) {
        const uint64_t left = pvf->size - *written;
        const int64_t got =
            pkg_vfs_read(pvf, buf, left < EXTRACT_CHUNK ? left : EXTRACT_CHUNK, *written);
        if (got <= 0) {
            printf("PKG extract: read failed in %s at %llu\n", pvf->guest_path,
                   (unsigned long long)*written);
            result = 1;
            break;
        }
        fwrite(buf, 1, (size_t)got, f);
        *written += (uint64_t)got;
    }
    fclose(f);
    return result;
}

/* ORBIS_VFS_EXTRACT=<host dir>: writes every mounted file (base + update as mounted, what the
 * game sees) there with its directory structure (/app0/x/y -> <dir>\x\y), then exits without
 * starting the game: for ports that want an extracted game folder. */
static void extract_all(const char *dir)
{
    char *buf = malloc(EXTRACT_CHUNK);
    uint64_t total = 0, files = 0, failed = 0;
    CreateDirectoryA(dir, NULL);
    for (size_t i = 0; buf && i < vfs_count; ++i) {
        const PkgVirtualFile *pvf = &vfs_files[i];
        if (strncmp(pvf->guest_path, "/app0", 5))
            continue;
        const char *relative = pvf->guest_path + 5;
        while (*relative == '/')
            ++relative;
        char out[1024];
        snprintf(out, sizeof(out), "%s\\%s", dir, relative);
        for (char *c = out; *c; ++c)
            if (*c == '/')
                *c = '\\';
        make_parent_dirs(out, strlen(dir) + 1);
        if (pvf->is_dir) {
            if (*relative)
                CreateDirectoryA(out, NULL);
            continue;
        }
        uint64_t written;
        int result = extract_file(pvf, out, buf, &written);
        if (result != 0)
            ++failed;
        if (result < 0)
            continue;
        total += written;
        ++files;
        if (pvf->size >= (256ull << 20) || files % 500 == 0) {
            printf("PKG extract: %llu files, %.1f GB (%s, %.1f MB)\n", (unsigned long long)files,
                   total / 1e9, pvf->guest_path, pvf->size / 1e6);
            fflush(stdout);
        }
    }
    free(buf);
    printf("PKG extract: done, %llu files, %.2f GB, %llu failed -> %s\n", (unsigned long long)files,
           total / 1e9, (unsigned long long)failed, dir);
    fflush(stdout);
    exit(failed ? 1 : 0);
}

int pkg_vfs_init(const char *base_pkg, const char *update_pkg)
{
    AcquireSRWLockExclusive(&vfs_lock);
    vfs_count = 0;
    has_sfo = 0;
    memset(vfs_index, 0, sizeof(vfs_index));
    mount_package(&base_package, base_pkg, 0);
    mount_package(&update_package, update_pkg, 1);
    if (vfs_count > 0) {
        vfs_active = 1;
        printf("PKG VFS: mounted %zu files (%s%s%s)\n", vfs_count, base_pkg ? base_pkg : "",
               (base_pkg && update_pkg) ? " + " : "", update_pkg ? update_pkg : "");
        if (env_flag("ORBIS_VFS_LIST", 0))
            list_mounted_files();
    }
    ReleaseSRWLockExclusive(&vfs_lock);
    const char *dump = env_get("ORBIS_VFS_DUMP");
    if (vfs_active && dump)
        dump_text_files(dump);
    const char *extract = env_get("ORBIS_VFS_EXTRACT");
    if (vfs_active && extract)
        extract_all(extract);
    return vfs_active ? 0 : -1;
}

const PkgVirtualFile *pkg_vfs_lookup(const char *guest_path)
{
    if (!vfs_active || !guest_path)
        return NULL;
    char norm[VFS_PATH_MAX];
    normalize_path(guest_path, norm, sizeof(norm));
    if (!strncmp(norm, "/hostapp", 8)) {
        char app0[VFS_PATH_MAX];
        snprintf(app0, sizeof(app0), "/app0%s", norm + 8);
        return pkg_vfs_lookup(app0);
    }
    const PkgVirtualFile *found = NULL;
    AcquireSRWLockShared(&vfs_lock);
    const uint32_t *slot = vfs_index_find(norm);
    if (!*slot && strncmp(norm, "/app0/", 6) && strcmp(norm, "/app0")) {
        char app0[VFS_PATH_MAX];
        snprintf(app0, sizeof(app0), "/app0%s", norm);
        slot = vfs_index_find(app0);
    }
    if (*slot)
        found = &vfs_files[*slot - 1];
    ReleaseSRWLockShared(&vfs_lock);
    return found;
}

int64_t pkg_vfs_read(const PkgVirtualFile *pvf, void *buf, uint64_t size, uint64_t offset)
{
    if (!pvf || !buf)
        return -1;
    if (offset >= pvf->size)
        return 0;
    uint64_t available = pvf->size - offset;
    uint64_t to_read = size < available ? size : available;
    if (to_read == 0)
        return 0;
    if (pvf->is_pfsc && pvf->pfsc_ctx)
        return pfsc_read((PfscContext *)pvf->pfsc_ctx, buf, to_read, pvf->offset + offset);
    if (pvf->handle == INVALID_HANDLE_VALUE)
        return -1;
    return read_some_at(pvf->handle, pvf->offset + offset, buf, (DWORD)to_read);
}

/* The whole of a package file in a new malloc'd buffer. Returns 0 or -1. */
static int read_whole(const PkgVirtualFile *pvf, void **out_buf, size_t *out_size)
{
    *out_buf = malloc((size_t)pvf->size);
    if (!*out_buf)
        return -1;
    if (pkg_vfs_read(pvf, *out_buf, pvf->size, 0) != (int64_t)pvf->size) {
        free(*out_buf);
        *out_buf = NULL;
        *out_size = 0;
        return -1;
    }
    *out_size = (size_t)pvf->size;
    return 0;
}

int pkg_vfs_read_sfo(void **out_buf, size_t *out_size)
{
    if (!has_sfo || !out_buf || !out_size)
        return -1;
    return read_whole(&sfo_file, out_buf, out_size);
}

int pkg_vfs_read_file(const char *guest_path, void **out_buf, size_t *out_size)
{
    const PkgVirtualFile *pvf = pkg_vfs_lookup(guest_path);
    if (!pvf || pvf->is_dir)
        return -1;
    return read_whole(pvf, out_buf, out_size);
}

/* 1 when a file name in `paths[0..count)` (compared by last component) equals `name`. */
static int module_name_listed(char paths[][256], int count, const char *name)
{
    for (int i = 0; i < count; ++i) {
        const char *slash = strrchr(paths[i], '/');
        if (!_stricmp(slash ? slash + 1 : paths[i], name))
            return 1;
    }
    return 0;
}

int pkg_vfs_list_modules(char paths[][256], int max_paths)
{
    if (!vfs_active)
        return 0;
    int found = 0;
    AcquireSRWLockShared(&vfs_lock);
    for (size_t i = 0; i < vfs_count && found < max_paths; ++i) {
        const PkgVirtualFile *pvf = &vfs_files[i];
        if (pvf->is_dir || _strnicmp(pvf->guest_path, "/app0/", 6) ||
            !_strnicmp(pvf->guest_path, "/app0/sce_sys/", 14))
            continue;
        if (!has_suffix(pvf->name, ".prx") && !has_suffix(pvf->name, ".sprx"))
            continue;
        if (!module_name_listed(paths, found, pvf->name))
            snprintf(paths[found++], 256, "%s", pvf->guest_path);
    }
    ReleaseSRWLockShared(&vfs_lock);
    return found;
}

/* Grows a Listing as children are added. */
typedef struct {
    Listing *listing;
    size_t capacity, bytes, name_capacity;
} ListingBuilder;

/* 1 when the listing already holds `name` (case-insensitive). */
static int listing_contains(const Listing *l, const char *name)
{
    for (size_t k = 0; k < l->count; ++k)
        if (!_stricmp(l->names + l->offsets[k], name))
            return 1;
    return 0;
}

/* Appends a child name and its type. */
static void listing_add(ListingBuilder *b, const char *name, unsigned char type)
{
    Listing *l = b->listing;
    size_t n = strlen(name) + 1;
    if (l->count == b->capacity) {
        b->capacity = b->capacity ? b->capacity * 2 : 64;
        l->offsets = realloc(l->offsets, b->capacity * sizeof(size_t));
        l->types = realloc(l->types, b->capacity);
    }
    if (b->bytes + n > b->name_capacity) {
        b->name_capacity = (b->bytes + n) * 2;
        l->names = realloc(l->names, b->name_capacity);
    }
    memcpy(l->names + b->bytes, name, n);
    l->offsets[l->count] = b->bytes;
    l->types[l->count] = type;
    l->count++;
    b->bytes += n;
}

/* The immediate child of directory `dir` (`length` characters, "/" for the root) that `pvf` lies
 * in, into `name` with its type (DT_DIR 4 or DT_REG 8). Returns 0 when `pvf` is not inside. */
static int child_of(const PkgVirtualFile *pvf, const char *dir, size_t length, char *name,
                    size_t name_size, unsigned char *type)
{
    const int root = dir[1] == '\0';
    const char *p = pvf->guest_path;
    if (_strnicmp(p, dir, length) || (p[length] != '/' && !root))
        return 0;
    const char *sub = p + length + (root ? 0 : 1);
    if (!*sub)
        return 0;
    const char *slash = strchr(sub, '/');
    if (slash) {
        size_t n = (size_t)(slash - sub) < name_size ? (size_t)(slash - sub) : name_size - 1;
        memcpy(name, sub, n);
        name[n] = '\0';
        *type = 4;
    } else {
        snprintf(name, name_size, "%s", sub);
        *type = pvf->is_dir ? 4 : 8;
    }
    return 1;
}

Listing *pkg_vfs_list_directory(const char *guest_dir)
{
    if (!vfs_active || !guest_dir)
        return NULL;
    char dir[VFS_PATH_MAX];
    normalize_path(guest_dir, dir, sizeof(dir));
    size_t length = strlen(dir);
    ListingBuilder builder = {calloc(1, sizeof(Listing)), 0, 0, 0};
    if (!builder.listing)
        return NULL;
    AcquireSRWLockShared(&vfs_lock);
    for (size_t i = 0; i < vfs_count; ++i) {
        char name[256];
        unsigned char type;
        if (child_of(&vfs_files[i], dir, length, name, sizeof(name), &type) &&
            !listing_contains(builder.listing, name))
            listing_add(&builder, name, type);
    }
    ReleaseSRWLockShared(&vfs_lock);
    return builder.listing;
}

/* Closes a package and frees its block offset table. */
static void close_package(Package *pkg)
{
    if (pkg->handle != INVALID_HANDLE_VALUE) {
        CloseHandle(pkg->handle);
        pkg->handle = INVALID_HANDLE_VALUE;
    }
    free(pkg->pfsc.sector_map);
    pkg->pfsc.sector_map = NULL;
}

void pkg_vfs_shutdown(void)
{
    AcquireSRWLockExclusive(&vfs_lock);
    close_package(&base_package);
    close_package(&update_package);
    vfs_count = 0;
    memset(vfs_index, 0, sizeof(vfs_index));
    vfs_active = 0;
    has_sfo = 0;
    ReleaseSRWLockExclusive(&vfs_lock);
}
