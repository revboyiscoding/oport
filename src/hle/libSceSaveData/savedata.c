// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Ported from SpartanPort (GPL-2.0-or-later). Changes after porting are noted where they are
 * made. */
/* libSceSaveData on host directories:
 *   <user>/savedata/<user id>/<title id>/<dir name>/        files the game writes
 *   <user>/savedata/<user id>/<title id>/<dir name>.sce_sys/ param.bin, icon0.png
 *   <user>/savedata/<user id>/<title id>.memory/memory.dat  SaveDataMemory
 * A mounted directory appears to the guest as /savedata0../savedata15.
 * Metadata lives beside the directory so the guest's own files are untouched. */
#include "common/orbis_export.h"
#include "common/port_compat.h"
#include "runtime/runtime.h"
#include "savedata.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
#include <dirent.h>
#include <errno.h>
#include <sys/stat.h>
#include <unistd.h>
#ifndef _WIN32
#include <ftw.h>
#endif

ORBIS_ORIGIN("ported:spartanport")

#define ERR_PARAMETER        ((int32_t)0x809F0000)
#define ERR_NOT_INITIALIZED  ((int32_t)0x809F0001)
#define ERR_NOT_MOUNTED      ((int32_t)0x809F0004)
#define ERR_EXISTS           ((int32_t)0x809F0007)
#define ERR_NOT_FOUND        ((int32_t)0x809F0008)
#define ERR_INTERNAL         ((int32_t)0x809F000B)
#define ERR_MOUNT_FULL       ((int32_t)0x809F000C)
#define ERR_BAD_MOUNTED      ((int32_t)0x809F000D)
#define ERR_INVALID_USER     ((int32_t)0x809F0011)
#define ERR_MEMORY_NOT_READY ((int32_t)0x809F0012)
/* Mount modes. */
#define MODE_RDONLY    1
#define MODE_CREATE    4
#define MODE_COPY_ICON 16
#define MODE_CREATE2   32
/* Mount points /savedata0../savedata15. */
#define SLOTS 16
/* sceSaveDataSetParam types. */
enum {
    PARAM_ALL = 0,
    PARAM_TITLE = 1,
    PARAM_SUBTITLE = 2,
    PARAM_DETAIL = 3,
    PARAM_USER = 4
};
/* Mount result status: created. */
#define STATUS_CREATED 1
/* Search sort keys. */
enum {
    SORT_USER_PARAM = 1,
    SORT_MTIME = 3
};
/* Blocks reported for every save (search) and mount (mount info). */
#define SEARCH_BLOCKS      32768
#define SEARCH_FREE_BLOCKS 16384
#define MOUNT_BLOCKS       1048576

/* A title id (CUSAxxxxx). */
typedef struct {
    char data[10];
    char pad[6];
} TitleId;

/* A save directory name. */
typedef struct {
    char data[32];
} DirName;

/* A mount point (/savedataN). */
typedef struct {
    char data[16];
} MountPoint;

/* OrbisSaveDataParam: what the save dialog shows. */
typedef struct {
    char title[128], subtitle[128], detail[1024];
    uint32_t user_param;
    int32_t pad;
    int64_t mtime;
    uint8_t reserved[32];
} Param;

/* OrbisSaveDataMount (with a title). */
typedef struct {
    int32_t user;
    int32_t pad;
    const TitleId *title;
    const DirName *dir;
    const void *fingerprint;
    uint64_t blocks;
    uint32_t mode;
    uint8_t reserved[32];
} Mount1;

/* OrbisSaveDataMount2. */
typedef struct {
    int32_t user;
    int32_t pad;
    const DirName *dir;
    uint64_t blocks;
    uint32_t mode;
    uint8_t reserved[32];
    int32_t pad2;
} Mount2;

/* OrbisSaveDataMountResult. */
typedef struct {
    MountPoint point;
    uint64_t required_blocks;
    uint32_t unused, status;
    uint8_t reserved[28];
    int32_t pad;
} MountResult;

/* OrbisSaveDataDelete. */
typedef struct {
    int32_t user;
    int32_t pad;
    const TitleId *title;
    const DirName *dir;
    uint32_t unused;
    uint8_t reserved[32];
    int32_t pad2;
} Delete;

/* OrbisSaveDataDirNameSearchCond. */
typedef struct {
    int32_t user;
    int32_t pad;
    const TitleId *title;
    const DirName *dir;
    uint32_t key, order;
    uint8_t reserved[32];
} SearchCond;

/* OrbisSaveDataSearchInfo. */
typedef struct {
    uint64_t blocks, free_blocks;
    uint8_t reserved[32];
} SearchInfo;

/* OrbisSaveDataDirNameSearchResult. */
typedef struct {
    uint32_t hits;
    int32_t pad;
    DirName *names;
    uint32_t names_capacity, set_count;
    Param *params;
    SearchInfo *infos;
    uint8_t reserved[12];
    int32_t pad2;
} SearchResult;

/* OrbisSaveDataIcon: a PNG. */
typedef struct {
    const void *buffer;
    uint64_t buffer_size, data_size;
    uint8_t reserved[32];
} Icon;

_Static_assert(sizeof(Param) == 1328, "OrbisSaveDataParam layout");
_Static_assert(sizeof(Mount1) == 80 && sizeof(Mount2) == 64, "OrbisSaveDataMount layouts");
_Static_assert(sizeof(MountResult) == 64, "OrbisSaveDataMountResult layout");
_Static_assert(sizeof(SearchCond) == 64 && sizeof(SearchResult) == 56, "dir name search layouts");

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static int initialized;
static char title_id[16] = "UNKNOWN";
/* Mounted saves: their host directory and metadata directory. */
static struct {
    int used;
    char host[700], meta[700];
} slots[SLOTS];
/* The SaveDataMemory blob (slot 0) of the first calls. */
static char memory_path[720];
static uint64_t memory_size;

/* The title id saves are kept under (OrbisPort: from param.sfo, at sceSaveDataInitialize). */
static void set_title(const char *title)
{
    if (title && *title)
        snprintf(title_id, sizeof(title_id), "%s", title);
}

/* Makes the file at `path` (created when missing) at least `size` bytes long, never shorter: 0,
 * or -1. *existed gets its size before (0 for a new file). */
static int reserve_file(const char *path, uint64_t size, uint64_t *existed)
{
    FILE *f = fopen(path, "r+b");
    if (!f)
        f = fopen(path, "w+b");
    if (!f)
        return -1;
    fseek(f, 0, SEEK_END);
    *existed = (uint64_t)ftell(f);
    const int ok = *existed >= size || !ftruncate(fileno(f), (off_t)size);
    fclose(f);
    return ok ? 0 : -1;
}

/* Creates `path` and the folders above it. 0, or -1. */
static int make_dirs(const char *path)
{
    char buffer[700];
    snprintf(buffer, sizeof(buffer), "%s", path);
    for (char *p = buffer + 1; *p; ++p)
        if (*p == '/') {
            *p = 0;
            mkdir(buffer, 0755);
            *p = '/';
        }
    return mkdir(buffer, 0755) && errno != EEXIST ? -1 : 0;
}
/* <user>/savedata/<user id>/<title id> (the configured title when none is given). */
static void root(int32_t user, const char *title, char *out, size_t size)
{
    snprintf(out, size, "%s/savedata/%d/%s", runtime_file_user_dir(), user,
             title && *title ? title : title_id);
}
/* 1 for a non-empty name shorter than `max`, without slashes or ".." or a leading dot. */
static int valid_name(const char *name, size_t max)
{
    size_t n = strnlen(name, max);
    if (!n || n == max)
        return 0;
    for (size_t i = 0; i < n; ++i)
        if (name[i] == '/' || name[i] == '\\' || (name[i] == '.' && (i == 0 || name[i - 1] == '.')))
            return 0;
    return 1;
}
/* <meta>/param.bin, stamped with the current time. */
static void write_param(const char *meta, const Param *p)
{
    char path[700];
    snprintf(path, sizeof(path), "%s/param.bin", meta);
    FILE *f = fopen(path, "wb");
    if (f) {
        Param copy = *p;
        copy.mtime = time(NULL);
        fwrite(&copy, sizeof(copy), 1, f);
        fclose(f);
    }
}
/* <meta>/param.bin (zeros when missing), with the file's mtime. 0, or -1. */
static int read_param(const char *meta, Param *p)
{
    char path[700];
    snprintf(path, sizeof(path), "%s/param.bin", meta);
    memset(p, 0, sizeof(*p));
    FILE *f = fopen(path, "rb");
    if (!f)
        return -1;
    size_t n = fread(p, sizeof(*p), 1, f);
    fclose(f);
    struct stat st;
    if (!stat(path, &st))
        p->mtime = st.st_mtime;
    return n == 1 ? 0 : -1;
}
#ifdef _WIN32
/* Deletes a directory tree. */
static void remove_tree(const char *path)
{
    compat_remove_tree(path);
}
#else
/* nftw callback: removes one entry. */
static int remove_entry(const char *path, const struct stat *st, int flag, struct FTW *ftw)
{
    (void)st;
    (void)flag;
    (void)ftw;
    return remove(path);
}

/* Deletes a directory tree. */
static void remove_tree(const char *path)
{
    nftw(path, remove_entry, 16, FTW_DEPTH | FTW_PHYS);
}
#endif

/* A save's host directory and metadata directory (<dir>.sce_sys beside it). */
static void save_paths(int32_t user, const char *title, const char *dir, char *host,
                       size_t host_size, char *meta, size_t meta_size)
{
    char base[600];
    root(user, title, base, sizeof(base));
    snprintf(host, host_size, "%s/%s", base, dir);
    snprintf(meta, meta_size, "%s/%s.sce_sys", base, dir);
}

/* A save's param (title, subtitle, date) for the save dialog; 0 when it exists. */
int runtime_savedata_param(int32_t user, const char *dir, void *param)
{
    if (!valid_name(dir, 32))
        return -1;
    char host[640], meta[680];
    save_paths(user, NULL, dir, host, sizeof(host), meta, sizeof(meta));
    return read_param(meta, (Param *)param);
}
/* Host path of a save's icon0.png (the location picture in the save dialog); 0 when named. */
int runtime_savedata_icon(int32_t user, const char *dir, char *out, size_t size)
{
    if (!valid_name(dir, 32))
        return -1;
    char base[600];
    root(user, NULL, base, sizeof(base));
    snprintf(out, size, "%s/%s.sce_sys/icon0.png", base, dir);
    return 0;
}
/* sceSaveDataInitialize(2, 3). OrbisPort: the title id from param.sfo. */
static ORBIS_ABI int32_t save_initialize(const void *param)
{
    (void)param;
    initialized = 1;
    set_title(orbis_title_id());
    return 0;
}
/* sceSaveDataTerminate. */
static ORBIS_ABI int32_t save_terminate(void)
{
    if (!initialized)
        return ERR_NOT_INITIALIZED;
    initialized = 0;
    return 0;
}
/* Mounts a save at the first free /savedataN (created with an empty param under MODE_CREATE /
 * MODE_CREATE2; MODE_CREATE fails when it exists; a save mounted twice is BAD_MOUNTED). */
static int32_t mount(int32_t user, const char *title, const DirName *dir, uint32_t mode,
                     MountResult *result)
{
    if (!initialized)
        return ERR_NOT_INITIALIZED;
    if (user < 0)
        return ERR_INVALID_USER;
    if (!dir || !result || !valid_name(dir->data, sizeof(dir->data)))
        return ERR_PARAMETER;
    char host[640], meta[680];
    save_paths(user, title, dir->data, host, sizeof(host), meta, sizeof(meta));
    struct stat st;
    int exists = !stat(host, &st) && S_ISDIR(st.st_mode);
    if ((mode & MODE_CREATE) && exists)
        return ERR_EXISTS;
    if (!(mode & (MODE_CREATE | MODE_CREATE2)) && !exists)
        return ERR_NOT_FOUND;
    pthread_mutex_lock(&lock);
    int slot = -1;
    for (int i = 0; i < SLOTS; ++i) {
        if (slots[i].used && !strcmp(slots[i].host, host)) {
            pthread_mutex_unlock(&lock);
            return ERR_BAD_MOUNTED;
        }
        if (!slots[i].used && slot < 0)
            slot = i;
    }
    if (slot < 0) {
        pthread_mutex_unlock(&lock);
        return ERR_MOUNT_FULL;
    }
    if (!exists && (make_dirs(host) || make_dirs(meta))) {
        pthread_mutex_unlock(&lock);
        return ERR_INTERNAL;
    }
    if (!exists) {
        Param empty = {0};
        write_param(meta, &empty);
    }
    slots[slot].used = 1;
    snprintf(slots[slot].host, sizeof(slots[slot].host), "%s", host);
    snprintf(slots[slot].meta, sizeof(slots[slot].meta), "%s", meta);
    memset(result, 0, sizeof(*result));
    char point[32];
    snprintf(point, sizeof(point), "/savedata%d", slot & 15);
    memcpy(result->point.data, point, strlen(point) + 1);
    result->status = exists ? 0 : STATUS_CREATED;
    runtime_file_mount(result->point.data, host);
    pthread_mutex_unlock(&lock);
    printf("Runtime: save data '%s' mounted at %s (%s%s)\n", dir->data, result->point.data,
           exists ? "existing" : "created", (mode & MODE_RDONLY) ? ", read-only" : "");
    return 0;
}
/* sceSaveDataMount. */
static ORBIS_ABI int32_t save_mount(const Mount1 *m, MountResult *result)
{
    if (!m)
        return ERR_PARAMETER;
    return mount(m->user, m->title ? m->title->data : NULL, m->dir, m->mode, result);
}
/* sceSaveDataMount2: the configured title. */
static ORBIS_ABI int32_t save_mount2(const Mount2 *m, MountResult *result)
{
    if (!m)
        return ERR_PARAMETER;
    return mount(m->user, NULL, m->dir, m->mode, result);
}
/* The mounted slot of a mount point, or -1. Caller holds the lock. */
static int slot_of(const MountPoint *point)
{
    if (!point || strncmp(point->data, "/savedata", 9))
        return -1;
    int slot = atoi(point->data + 9);
    return slot >= 0 && slot < SLOTS && slots[slot].used ? slot : -1;
}
/* sceSaveDataUmount and sceSaveDataUmountWithBackup. */
static ORBIS_ABI int32_t save_umount(const MountPoint *point)
{
    if (!initialized)
        return ERR_NOT_INITIALIZED;
    pthread_mutex_lock(&lock);
    int slot = slot_of(point);
    if (slot >= 0) {
        runtime_file_unmount(point->data);
        slots[slot].used = 0;
    }
    pthread_mutex_unlock(&lock);
    return slot >= 0 ? 0 : ERR_NOT_FOUND;
}
/* One sceSaveDataSetParam change into `p`: the whole param, the title, subtitle or detail text, or the
 * user value. 0 for an unknown type or a buffer too small. */
static int apply_param(Param *p, uint32_t type, const void *buffer, uint64_t size)
{
    switch (type) {
    case PARAM_ALL:
        if (size < sizeof(Param))
            return 0;
        memcpy(p, buffer, sizeof(*p));
        return 1;
    case PARAM_TITLE:
        snprintf(p->title, sizeof(p->title), "%.*s", (int)size, (const char *)buffer);
        return 1;
    case PARAM_SUBTITLE:
        snprintf(p->subtitle, sizeof(p->subtitle), "%.*s", (int)size, (const char *)buffer);
        return 1;
    case PARAM_DETAIL:
        snprintf(p->detail, sizeof(p->detail), "%.*s", (int)size, (const char *)buffer);
        return 1;
    case PARAM_USER:
        if (size < 4)
            return 0;
        memcpy(&p->user_param, buffer, 4);
        return 1;
    default:
        return 0;
    }
}

/* sceSaveDataSetParam: changes a mounted save's param. */
static ORBIS_ABI int32_t save_set_param(const MountPoint *point, uint32_t type, const void *buffer,
                                        uint64_t size)
{
    if (!initialized)
        return ERR_NOT_INITIALIZED;
    if (!buffer)
        return ERR_PARAMETER;
    pthread_mutex_lock(&lock);
    int slot = slot_of(point);
    if (slot < 0) {
        pthread_mutex_unlock(&lock);
        return ERR_NOT_MOUNTED;
    }
    Param p;
    read_param(slots[slot].meta, &p);
    const int ok = apply_param(&p, type, buffer, size);
    if (ok)
        write_param(slots[slot].meta, &p);
    pthread_mutex_unlock(&lock);
    return ok ? 0 : ERR_PARAMETER;
}

/* sceSaveDataSaveIcon: a mounted save's icon0.png. */
static ORBIS_ABI int32_t save_icon(const MountPoint *point, const Icon *icon)
{
    if (!initialized)
        return ERR_NOT_INITIALIZED;
    if (!icon || !icon->buffer)
        return ERR_PARAMETER;
    pthread_mutex_lock(&lock);
    int slot = slot_of(point);
    int32_t r = ERR_NOT_MOUNTED;
    if (slot >= 0) {
        char path[700];
        snprintf(path, sizeof(path), "%s/icon0.png", slots[slot].meta);
        FILE *f = fopen(path, "wb");
        r = f && fwrite(icon->buffer, 1, icon->data_size, f) == icon->data_size ? 0 : ERR_INTERNAL;
        if (f)
            fclose(f);
    }
    pthread_mutex_unlock(&lock);
    return r;
}
/* sceSaveDataDelete: the save and its metadata. */
static ORBIS_ABI int32_t save_delete(const Delete *d)
{
    if (!initialized)
        return ERR_NOT_INITIALIZED;
    if (!d || !d->dir || !valid_name(d->dir->data, sizeof(d->dir->data)))
        return ERR_PARAMETER;
    char host[640], meta[680];
    save_paths(d->user, d->title ? d->title->data : NULL, d->dir->data, host, sizeof(host), meta,
               sizeof(meta));
    struct stat st;
    if (stat(host, &st))
        return ERR_NOT_FOUND;
    remove_tree(host);
    remove_tree(meta);
    printf("Runtime: save data '%s' deleted\n", d->dir->data);
    return 0;
}
/* SQL-LIKE pattern: % any run, _ one character. */
static int like(const char *s, const char *p)
{
    if (!*p)
        return !*s;
    if (*p == '%') {
        for (;; ++s) {
            if (like(s, p + 1))
                return 1;
            if (!*s)
                return 0;
        }
    }
    return *s && (*p == '_' || *p == *s) && like(s + 1, p + 1);
}
/* A search hit. */
typedef struct {
    char name[32];
    Param param;
} Entry;

/* The search's sort key and order (1: descending). */
static uint32_t sort_key, sort_order;

/* qsort order: by user value, by mtime, or by name. */
static int compare(const void *a, const void *b)
{
    const Entry *x = a, *y = b;
    int c = sort_key == SORT_USER_PARAM ? (x->param.user_param > y->param.user_param) -
                                              (x->param.user_param < y->param.user_param)
            : sort_key == SORT_MTIME
                ? (x->param.mtime > y->param.mtime) - (x->param.mtime < y->param.mtime)
                : strcmp(x->name, y->name);
    return sort_order ? -c : c;
}
/* sceSaveDataDirNameSearch: the saves whose names match the pattern, sorted; as many as the result
 * holds get their name, param and (fixed) sizes. */
static ORBIS_ABI int32_t save_search(const SearchCond *cond, SearchResult *result)
{
    if (!initialized)
        return ERR_NOT_INITIALIZED;
    if (!cond || !result)
        return ERR_PARAMETER;
    char base[600];
    root(cond->user, cond->title ? cond->title->data : NULL, base, sizeof(base));
    Entry *entries = NULL;
    size_t count = 0, capacity = 0;
    DIR *d = opendir(base);
    for (struct dirent *e; d && (e = readdir(d));) {
        size_t n = strlen(e->d_name);
        if (e->d_name[0] == '.' || n >= 32 || (n > 8 && !strcmp(e->d_name + n - 8, ".sce_sys")))
            continue;
        if (cond->dir && cond->dir->data[0] && !like(e->d_name, cond->dir->data))
            continue;
        if (count == capacity) {
            capacity = capacity ? capacity * 2 : 16;
            entries = realloc(entries, capacity * sizeof(*entries));
        }
        snprintf(entries[count].name, 32, "%s", e->d_name);
        char meta[680];
        snprintf(meta, sizeof(meta), "%s/%s.sce_sys", base, e->d_name);
        read_param(meta, &entries[count].param);
        ++count;
    }
    if (d)
        closedir(d);
    sort_key = cond->key;
    sort_order = cond->order;
    if (count)
        qsort(entries, count, sizeof(*entries), compare);
    result->hits = (uint32_t)count;
    uint32_t set = count < result->names_capacity ? (uint32_t)count : result->names_capacity;
    for (uint32_t i = 0; i < set; ++i) {
        if (result->names)
            memcpy(result->names[i].data, entries[i].name, 32);
        if (result->params)
            result->params[i] = entries[i].param;
        if (result->infos) {
            memset(&result->infos[i], 0, sizeof(SearchInfo));
            result->infos[i].blocks = SEARCH_BLOCKS;
            result->infos[i].free_blocks = SEARCH_FREE_BLOCKS;
        }
    }
    result->set_count = set;
    free(entries);
    return 0;
}
/* Reads or writes [offset, offset + size) of a SaveDataMemory file. 0, or INTERNAL. Caller holds the
 * lock. */
static int32_t blob_io_locked(const char *path, void *buffer, uint64_t size, int64_t offset,
                              int write)
{
    FILE *f = fopen(path, "r+b");
    int32_t r = ERR_INTERNAL;
    if (f && !fseek(f, offset, SEEK_SET) &&
        (write ? fwrite(buffer, 1, size, f) : fread(buffer, 1, size, f)) == size)
        r = 0;
    if (f)
        fclose(f);
    return r;
}

/* SaveDataMemory: one fixed-size blob per user/title, <title id>.memory/memory.dat (grown to `size`
 * when smaller), with the param beside it. */
static ORBIS_ABI int32_t memory_setup(int32_t user, uint64_t size, const Param *param)
{
    if (!initialized)
        return ERR_NOT_INITIALIZED;
    if (!size)
        return ERR_PARAMETER;
    char base[600], dir[640];
    root(user, NULL, base, sizeof(base));
    snprintf(dir, sizeof(dir), "%s.memory", base);
    if (make_dirs(dir))
        return ERR_INTERNAL;
    pthread_mutex_lock(&lock);
    snprintf(memory_path, sizeof(memory_path), "%s/memory.dat", dir);
    uint64_t existed;
    const int32_t r = reserve_file(memory_path, size, &existed) ? ERR_INTERNAL : 0;
    if (!r)
        memory_size = size;
    if (!r && param)
        write_param(dir, param);
    pthread_mutex_unlock(&lock);
    if (!r)
        printf("Runtime: save data memory ready (%llu bytes)\n", (unsigned long long)size);
    return r;
}

/* Reads or writes the blob of memory_setup (MEMORY_NOT_READY before it; the range must fit). */
static int32_t memory_io(void *buffer, uint64_t size, int64_t offset, int write)
{
    if (!initialized)
        return ERR_NOT_INITIALIZED;
    if (!buffer || offset < 0)
        return ERR_PARAMETER;
    pthread_mutex_lock(&lock);
    if (!memory_size) {
        pthread_mutex_unlock(&lock);
        return ERR_MEMORY_NOT_READY;
    }
    if ((uint64_t)offset + size > memory_size) {
        pthread_mutex_unlock(&lock);
        return ERR_PARAMETER;
    }
    const int32_t r = blob_io_locked(memory_path, buffer, size, offset, write);
    pthread_mutex_unlock(&lock);
    return r;
}

/* sceSaveDataGetSaveDataMemory. */
static ORBIS_ABI int32_t memory_get(int32_t user, void *buffer, uint64_t size, int64_t offset)
{
    (void)user;
    return memory_io(buffer, size, offset, 0);
}
/* sceSaveDataSetSaveDataMemory. */
static ORBIS_ABI int32_t memory_set(int32_t user, void *buffer, uint64_t size, int64_t offset)
{
    (void)user;
    return memory_io(buffer, size, offset, 1);
}
/* orbisport (2026-11-12): the "2" SaveDataMemory calls (slots; param and icon beside the data) and
 * sceSaveDataSyncSaveDataMemory, for every game (first user: Ghost of Tsushima, whose 'GameState'
 * thread got stub answers and an untouched buffer). Layouts as shadPS4's savedata.cpp. Slot 0 is the
 * blob of the calls above (<title id>.memory/); slot n lives in <title id>.memory/slot<n>/. Writes go
 * straight to the file, so Sync has nothing left to flush. */
#define MEMORY_SLOTS 16
/* OrbisSaveDataMemoryData: one range of a slot. */
typedef struct {
    void *buffer;
    uint64_t size;
    int64_t offset;
    uint8_t reserved[40];
} MemoryData;
/* OrbisSaveDataMemoryGet2. */
typedef struct {
    int32_t user;
    int32_t pad;
    MemoryData *data;
    Param *param;
    Icon *icon;
    uint32_t slot;
    uint8_t reserved[28];
} MemoryGet2;
/* OrbisSaveDataMemorySet2. */
typedef struct {
    int32_t user;
    int32_t pad;
    const MemoryData *data;
    const Param *param;
    const Icon *icon;
    uint32_t data_count, slot;
    uint8_t reserved[32];
} MemorySet2;
/* OrbisSaveDataMemorySetup2. */
typedef struct {
    uint32_t option;
    int32_t user;
    uint64_t size, icon_size;
    const Param *param;
    const Icon *icon;
    uint32_t slot;
    uint8_t reserved[20];
} MemorySetup2;
/* OrbisSaveDataMemorySetupResult. */
typedef struct {
    uint64_t existed_size;
    uint8_t reserved[16];
} MemorySetupResult;
/* OrbisSaveDataMemorySync. */
typedef struct {
    int32_t user;
    uint32_t slot, option;
    uint8_t reserved[28];
} MemorySync;
_Static_assert(sizeof(MemoryData) == 64 && sizeof(MemoryGet2) == 64 && sizeof(MemorySet2) == 72,
               "SaveDataMemory2 layouts");
_Static_assert(sizeof(MemorySetup2) == 64 && sizeof(MemorySetupResult) == 24 &&
                   sizeof(MemorySync) == 40,
               "SaveDataMemory2 layouts");
/* The set-up slots: their size and directory. */
static struct {
    uint64_t size;
    char dir[680];
} memory_slots[MEMORY_SLOTS];

/* Reads or writes a set-up slot (MEMORY_NOT_READY before its setup; the range must fit). */
static int32_t memory2_io(uint32_t slot, void *buffer, uint64_t size, int64_t offset, int write)
{
    if (!buffer || offset < 0)
        return ERR_PARAMETER;
    char path[720];
    pthread_mutex_lock(&lock);
    if (!memory_slots[slot].size) {
        pthread_mutex_unlock(&lock);
        return ERR_MEMORY_NOT_READY;
    }
    if ((uint64_t)offset + size > memory_slots[slot].size) {
        pthread_mutex_unlock(&lock);
        return ERR_PARAMETER;
    }
    snprintf(path, sizeof(path), "%s/memory.dat", memory_slots[slot].dir);
    const int32_t r = blob_io_locked(path, buffer, size, offset, write);
    pthread_mutex_unlock(&lock);
    return r;
}

/* A set-up slot's directory into `out`; 0 when it is not set up. */
static int memory2_dir(uint32_t slot, char *out, size_t size)
{
    pthread_mutex_lock(&lock);
    int ready = memory_slots[slot].size != 0;
    if (ready)
        snprintf(out, size, "%s", memory_slots[slot].dir);
    pthread_mutex_unlock(&lock);
    return ready;
}
/* <dir>/icon0.png from an icon (its data size, or its buffer size when none is given). */
static void memory2_write_icon(const char *dir, const Icon *icon)
{
    if (!icon || !icon->buffer)
        return;
    const uint64_t n = icon->data_size ? icon->data_size : icon->buffer_size;
    char path[720];
    snprintf(path, sizeof(path), "%s/icon0.png", dir);
    FILE *f = fopen(path, "wb");
    if (f) {
        fwrite(icon->buffer, 1, n, f);
        fclose(f);
    }
}
/* sceSaveDataSetupSaveDataMemory2: slot 0 is <title id>.memory/ (also the blob of the first calls),
 * slot n <title id>.memory/slot<n>/; a new slot gets the game's initial param and icon. */
static ORBIS_ABI int32_t memory_setup2(const MemorySetup2 *setup, MemorySetupResult *result)
{
    if (!initialized)
        return ERR_NOT_INITIALIZED;
    if (!setup || !setup->size || setup->slot >= MEMORY_SLOTS)
        return ERR_PARAMETER;
    char base[600], dir[680], path[720];
    root(setup->user, NULL, base, sizeof(base));
    if (setup->slot)
        snprintf(dir, sizeof(dir), "%s.memory/slot%u", base, setup->slot);
    else
        snprintf(dir, sizeof(dir), "%s.memory", base);
    if (make_dirs(dir))
        return ERR_INTERNAL;
    snprintf(path, sizeof(path), "%s/memory.dat", dir);
    pthread_mutex_lock(&lock);
    uint64_t existed = 0;
    int32_t r = reserve_file(path, setup->size, &existed) ? ERR_INTERNAL : 0;
    if (!r) {
        memory_slots[setup->slot].size = setup->size;
        snprintf(memory_slots[setup->slot].dir, sizeof(memory_slots[setup->slot].dir), "%s", dir);
        if (!setup->slot) {
            snprintf(memory_path, sizeof(memory_path), "%s", path);
            memory_size = setup->size;
        }
        if (!existed) {
            if (setup->param)
                write_param(dir, setup->param);
            memory2_write_icon(dir, setup->icon);
        }
    }
    pthread_mutex_unlock(&lock);
    if (!r && result) {
        memset(result, 0, sizeof(*result));
        result->existed_size = existed;
    }
    if (!r)
        printf("Runtime: save data memory ready (slot %u, %llu bytes, %llu already there)\n",
               setup->slot, (unsigned long long)setup->size, (unsigned long long)existed);
    return r;
}
/* sceSaveDataGetSaveDataMemory2: data, param and icon of a slot (each when asked). */
static ORBIS_ABI int32_t memory_get2(MemoryGet2 *get)
{
    if (!initialized)
        return ERR_NOT_INITIALIZED;
    if (!get || get->slot >= MEMORY_SLOTS)
        return ERR_PARAMETER;
    char dir[680];
    if (!memory2_dir(get->slot, dir, sizeof(dir)))
        return ERR_MEMORY_NOT_READY;
    if (get->data) {
        const int32_t r =
            memory2_io(get->slot, get->data->buffer, get->data->size, get->data->offset, 0);
        if (r)
            return r;
    }
    if (get->param)
        read_param(dir, get->param);
    if (get->icon && get->icon->buffer) {
        char path[720];
        snprintf(path, sizeof(path), "%s/icon0.png", dir);
        FILE *f = fopen(path, "rb");
        get->icon->data_size =
            f ? fread((void *)get->icon->buffer, 1, get->icon->buffer_size, f) : 0;
        if (f)
            fclose(f);
    }
    return 0;
}
/* sceSaveDataSetSaveDataMemory2: the data ranges, param and icon of a slot. */
static ORBIS_ABI int32_t memory_set2(const MemorySet2 *set)
{
    if (!initialized)
        return ERR_NOT_INITIALIZED;
    if (!set || set->slot >= MEMORY_SLOTS)
        return ERR_PARAMETER;
    char dir[680];
    if (!memory2_dir(set->slot, dir, sizeof(dir)))
        return ERR_MEMORY_NOT_READY;
    if (set->data) {
        const uint32_t count = set->data_count > 1 ? set->data_count : 1;
        for (uint32_t i = 0; i < count; ++i) {
            const int32_t r = memory2_io(set->slot, set->data[i].buffer, set->data[i].size,
                                         set->data[i].offset, 1);
            if (r)
                return r;
        }
    }
    if (set->param)
        write_param(dir, set->param);
    memory2_write_icon(dir, set->icon);
    return 0;
}
/* sceSaveDataSyncSaveDataMemory: writes go straight to the file, nothing to flush. */
static ORBIS_ABI int32_t memory_sync(const MemorySync *sync)
{
    if (!initialized)
        return ERR_NOT_INITIALIZED;
    if (!sync || sync->slot >= MEMORY_SLOTS)
        return ERR_PARAMETER;
    char dir[680];
    return memory2_dir(sync->slot, dir, sizeof(dir)) ? 0 : ERR_MEMORY_NOT_READY;
}
/* sceSaveDataGetMountInfo: fixed block counts. */
static ORBIS_ABI int32_t save_get_mount_info(const MountPoint *point, void *info)
{
    if (!initialized)
        return ERR_NOT_INITIALIZED;
    if (!point || !info)
        return ERR_PARAMETER;
    pthread_mutex_lock(&lock);
    int slot = slot_of(point);
    pthread_mutex_unlock(&lock);
    if (slot < 0)
        return ERR_NOT_MOUNTED;
    uint32_t *blocks = (uint32_t *)info;
    blocks[0] = MOUNT_BLOCKS;
    blocks[1] = MOUNT_BLOCKS;
    return 0;
}

/* ---- exports ---- */
ORBIS_EXPORT("sceSaveDataInitialize", libSceSaveData, save_initialize, implemented)
ORBIS_EXPORT("sceSaveDataInitialize2", libSceSaveData, save_initialize, implemented)
ORBIS_EXPORT("sceSaveDataInitialize3", libSceSaveData, save_initialize, implemented)
ORBIS_EXPORT("sceSaveDataTerminate", libSceSaveData, save_terminate, implemented)
ORBIS_EXPORT("sceSaveDataMount", libSceSaveData, save_mount, implemented)
ORBIS_EXPORT("sceSaveDataGetMountInfo", libSceSaveData, save_get_mount_info, implemented)
ORBIS_EXPORT("sceSaveDataMount2", libSceSaveData, save_mount2, implemented)
ORBIS_EXPORT("sceSaveDataUmount", libSceSaveData, save_umount, implemented)
/* orbisport (2026-11-16, Hollow Knight / Unity SaveData plugin): no backups are kept, so unmounting
 * with a backup is a plain unmount. */
ORBIS_EXPORT("sceSaveDataUmountWithBackup", libSceSaveData, save_umount, implemented)

/* sceSaveDataGetEventResult: no save data events are ever queued (polled by the plugin). */
static ORBIS_ABI int32_t save_get_event_result(const void *param, void *event)
{
    (void)param;
    (void)event;
    return initialized ? ERR_NOT_FOUND : ERR_NOT_INITIALIZED;
}
ORBIS_EXPORT("sceSaveDataGetEventResult", libSceSaveData, save_get_event_result, implemented)
ORBIS_EXPORT("sceSaveDataSetParam", libSceSaveData, save_set_param, implemented)
ORBIS_EXPORT("sceSaveDataSaveIcon", libSceSaveData, save_icon, implemented)
ORBIS_EXPORT("sceSaveDataDelete", libSceSaveData, save_delete, implemented)
ORBIS_EXPORT("sceSaveDataDirNameSearch", libSceSaveData, save_search, implemented)
ORBIS_EXPORT("sceSaveDataSetupSaveDataMemory", libSceSaveData, memory_setup, implemented)
ORBIS_EXPORT("sceSaveDataGetSaveDataMemory", libSceSaveData, memory_get, implemented)
ORBIS_EXPORT("sceSaveDataSetSaveDataMemory", libSceSaveData, memory_set, implemented)
ORBIS_EXPORT("sceSaveDataSetupSaveDataMemory2", libSceSaveData, memory_setup2, implemented)
ORBIS_EXPORT("sceSaveDataGetSaveDataMemory2", libSceSaveData, memory_get2, implemented)
ORBIS_EXPORT("sceSaveDataSetSaveDataMemory2", libSceSaveData, memory_set2, implemented)
ORBIS_EXPORT("sceSaveDataSyncSaveDataMemory", libSceSaveData, memory_sync, implemented)
