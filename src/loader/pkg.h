// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* PlayStation 4 PKG container and PFS reader: runs games straight from .pkg files (base package
 * plus an optional update package laid over it) without extracting them. Fake-signed packages
 * are decrypted; the inner PFSC image is decompressed block by block on demand. */
#ifndef ORBIS_PKG_H
#define ORBIS_PKG_H

#include <stddef.h>
#include <stdint.h>
#include <windows.h>

#define PKG_MAGIC 0x7F434E54u

/* One file or directory the package VFS exposes. */
typedef struct PkgVirtualFile {
    /* Guest path ("/app0/eboot.bin") and its last component ("eboot.bin"). */
    char guest_path[512];
    char name[256];
    /* Host handle of the .pkg file. */
    HANDLE handle;
    /* Byte offset in the .pkg, or in the decompressed PFSC stream when `is_pfsc`. */
    uint64_t offset;
    uint64_t size;
    int is_dir;
    int is_update;
    int is_pfsc;
    /* The PFSC image the file lives in (when `is_pfsc`). */
    void *pfsc_ctx;
} PkgVirtualFile;

/* Names and types of a directory's children (the file layer's getdents source). `names` holds
 * `count` NUL-terminated names at `offsets`; `types` are DT_DIR (4) or DT_REG (8). */
typedef struct Listing {
    char *names;
    size_t count, *offsets;
    unsigned char *types;
} Listing;

/* 1 when `path` names a file with a .pkg extension and the PKG magic. */
int pkg_is_pkg(const char *path);

/* Mounts the base package and an optional update package. Returns 0 when any file is mounted.
 * ORBIS_VFS_LIST, ORBIS_VFS_DUMP and ORBIS_VFS_EXTRACT run their diagnostics here. */
int pkg_vfs_init(const char *base_pkg, const char *update_pkg);

/* 1 while a package is mounted. */
int pkg_vfs_active(void);

/* The file at a guest path (case-insensitive; "/hostapp/..." means "/app0/..."), or NULL. */
const PkgVirtualFile *pkg_vfs_lookup(const char *guest_path);

/* Reads up to `size` bytes at `offset` of a package file. Returns the count read, 0 at the end,
 * or -1. */
int64_t pkg_vfs_read(const PkgVirtualFile *pvf, void *buf, uint64_t size, uint64_t offset);

/* The whole param.sfo of the mounted packages (update first) in a new malloc'd buffer. */
int pkg_vfs_read_sfo(void **out_buf, size_t *out_size);

/* The whole file at `guest_path` in a new malloc'd buffer. */
int pkg_vfs_read_file(const char *guest_path, void **out_buf, size_t *out_size);

/* The game's own modules (.prx / .sprx anywhere under /app0 except sce_sys): full guest paths,
 * one per file name. Returns the count. */
int pkg_vfs_list_modules(char paths[][256], int max_paths);

/* The immediate children of a guest directory, or NULL. The caller owns the result. */
Listing *pkg_vfs_list_directory(const char *guest_dir);

/* Closes the packages and forgets every mounted file. */
void pkg_vfs_shutdown(void);

#endif
