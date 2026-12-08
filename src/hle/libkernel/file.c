// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* libkernel: the guest file system - PS4 mount points mapped onto host folders or .pkg files.
 *   /app0, /hostapp   -> the game: update folder/pkg first, then the base dump/pkg (read-only)
 *   /temp0, /download0, /data -> folders under the user directory (writable)
 * Guest descriptors are small integers in our own table; 0-2 are the console.
 * Paths with ".." components are rejected rather than normalised.
 * All operations return >= 0 or -(host errno); the exported wrappers adapt the convention.
 *
 * Ported from SpartanPort's src/runtime_file.c (GPL-2.0-or-later, Felipe Prado et al.):
 * structure, mount rules, FreeBSD stat/dirent layouts and the sce/POSIX conventions are
 * theirs. Changed here: Windows locks, the base+update overlay, FreeBSD errno mapping,
 * pread/pwrite through Win32, console output for fds 1-2, no game-specific tracing,
 * and direct .pkg virtual mounting without extraction. */
#include <errno.h>
#include <fcntl.h>
#include <io.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/stat.h>
#include <direct.h>
#include <windows.h>
#include <openssl/rand.h>
#include "kthread.h"
#include "runtime/runtime.h"
#include "loader/pkg.h"

ORBIS_ORIGIN("ported:spartanport")

#define MAX_FILES  1024
#define MAX_MOUNTS 16
/* The first descriptor of the table (0-2 are the console). */
#define FIRST_FD 3
/* Host path buffers. */
#define PATH_MAX_HOST 1024
/* FreeBSD open flags. */
#define GUEST_O_ACCMODE   0x3
#define GUEST_O_WRONLY    0x1
#define GUEST_O_APPEND    0x8
#define GUEST_O_CREAT     0x200
#define GUEST_O_TRUNC     0x400
#define GUEST_O_EXCL      0x800
#define GUEST_O_DIRECTORY 0x20000
/* The flags that would modify a file: refused on the read-only game mounts. */
#define GUEST_O_MODIFY                                                                             \
    (GUEST_O_ACCMODE | GUEST_O_APPEND | GUEST_O_CREAT | GUEST_O_TRUNC | GUEST_O_EXCL)
/* FreeBSD errno values that differ from the Windows CRT's. */
#define GUEST_EDEADLK      11
#define GUEST_EAGAIN       35
#define GUEST_ENAMETOOLONG 63
#define GUEST_ENOTEMPTY    66
#define GUEST_ENOSYS       78
/* FreeBSD stat modes: directory (rwxr-xr-x), regular file (rw-r--r--), character device
 * (rw-rw-rw-), and the directory type bit. */
#define GUEST_MODE_DIR  0040755
#define GUEST_MODE_FILE 0100644
#define GUEST_MODE_CHAR 0020666
#define GUEST_S_IFDIR   0040000
#define GUEST_BLOCK     512
#define GUEST_BLKSIZE   4096
/* FreeBSD dirent types. */
#define GUEST_DT_DIR 4
#define GUEST_DT_REG 8
/* Smallest getdirentries buffer, longest name, and the fixed part of a dirent. */
#define DIRENT_MIN_BUFFER 512
#define DIRENT_MAX_NAME   255
#define DIRENT_HEADER     8
/* The bounce buffer guest memory is copied through (read in user mode, see do_read). */
#define BOUNCE_BYTES (8u << 20)
/* I/O failures logged, and the read time that counts as slow. */
#define IO_FAILURES_LOGGED 20
#define SLOW_READ_NS       30000000LL
/* OpenSSL's RAND_bytes takes at most an int per call. */
#define RANDOM_PIECE (1u << 30)
/* 2020-01-01 00:00 UTC: the fixed time of files inside a PKG (see pkg_file_time). */
#define PKG_FILE_TIME 1577836800

typedef struct _stat64 HostStat;

/* FreeBSD struct stat. */
typedef struct {
    uint32_t dev, ino;
    uint16_t mode, nlink;
    uint32_t uid, gid, rdev;
    GuestTimespec atime, mtime, ctime;
    int64_t size, blocks;
    uint32_t blksize, flags, gen;
    int32_t lspare;
    GuestTimespec birthtime;
} GuestStat;
_Static_assert(sizeof(GuestStat) == 120, "FreeBSD stat layout");

/* An open guest descriptor: a host file, a directory listing, a file or directory inside the
 * PKG, or a random device. */
typedef struct {
    int used, host;
    Listing *dir;
    size_t position;
    char path[512];
    /* Serialises this descriptor's reads and positioned I/O (zero-initialised = unlocked). */
    SRWLOCK io;
    const PkgVirtualFile *pkg;
    int is_pkg;
    /* /dev/urandom, /dev/random: reads return random bytes. */
    int random_dev;
} File;

/* A guest mount point and the host folder it maps to; overlay (the update) is searched first. */
typedef struct {
    char guest[64];
    char host[512];
    char overlay[512];
} Mount;

/* What path_op does. */
typedef enum {
    PATH_MKDIR,
    PATH_RMDIR,
    PATH_UNLINK
} PathOp;

static File files[MAX_FILES];
static Mount mounts[MAX_MOUNTS];
/* Statistics for the trace report. */
static size_t mount_count, opens, reads, missing;
static uint64_t bytes_read;
/* Guards the descriptor table and the mounts. */
static SRWLOCK lock = SRWLOCK_INIT;
static char user_root[512] = "user";
static volatile LONG io_failures;
/* orbisport 2026-11-06: read timing for the stutter analysis (TLOU streams through FIOS2, whose IO
 * threads call pread). Cumulative counters for the per-frame CSV (runtime_file_read_stats). */
static volatile LONG64 rd_ns, rd_bytes, rd_count;

/* Windows CRT errno -> FreeBSD errno (most small values agree; these do not). */
static int guest_errno(int e)
{
    switch (e) {
    case ENAMETOOLONG:
        return GUEST_ENAMETOOLONG;
    case ENOTEMPTY:
        return GUEST_ENOTEMPTY;
    case EDEADLK:
        return GUEST_EDEADLK;
    case ENOSYS:
        return GUEST_ENOSYS;
    case EAGAIN:
        return GUEST_EAGAIN;
    default:
        return e;
    }
}

/* A Win32 error as a CRT errno (end of file: 0). */
static int errno_from_win32(DWORD error)
{
    switch (error) {
    case ERROR_FILE_NOT_FOUND:
    case ERROR_PATH_NOT_FOUND:
        return ENOENT;
    case ERROR_ACCESS_DENIED:
    case ERROR_SHARING_VIOLATION:
        return EACCES;
    case ERROR_ALREADY_EXISTS:
    case ERROR_FILE_EXISTS:
        return EEXIST;
    case ERROR_DIR_NOT_EMPTY:
        return ENOTEMPTY;
    case ERROR_INVALID_HANDLE:
        return EBADF;
    case ERROR_HANDLE_EOF:
        return 0;
    default:
        return EIO;
    }
}

/* ORBIS_FILE_TRACE=1 (orbisport 2026-11-13, diagnostic): every open and stat is logged. */
static int file_trace_enabled(void)
{
    static int trace = -1;
    if (trace < 0) {
        const char *e = getenv("ORBIS_FILE_TRACE");
        trace = e && e[0] == '1';
    }
    return trace;
}

/* Adds a mount (replacing one with the same guest path and every mount after it, as before;
 * ignored when the table is full). Caller holds the lock, or runs before any guest thread. */
static void mount(const char *guest, const char *host, const char *overlay)
{
    for (size_t i = 0; i < mount_count; ++i) {
        if (!strcmp(mounts[i].guest, guest)) {
            mount_count = i;
            break;
        }
    }
    if (mount_count == MAX_MOUNTS)
        return;
    Mount *m = &mounts[mount_count++];
    snprintf(m->guest, sizeof(m->guest), "%s", guest);
    snprintf(m->host, sizeof(m->host), "%s", host);
    snprintf(m->overlay, sizeof(m->overlay), "%s", overlay ? overlay : "");
}

/* 1 for a path in the read-only game mounts (/app0, /hostapp, or relative: under /app0). */
static int game_path(const char *p)
{
    if (!p || !*p)
        return 0;
    if (*p != '/')
        return 1;
    return (!strncmp(p, "/app0", 5) && (!p[5] || p[5] == '/')) ||
           (!strncmp(p, "/hostapp", 8) && (!p[8] || p[8] == '/'));
}

void file_configure(const char *app0, const char *update, const char *user)
{
    snprintf(user_root, sizeof(user_root), "%s", user);
    if (pkg_is_pkg(app0) && pkg_vfs_init(app0, update) == 0) {
        printf("Files: /app0 mounted directly from PKG %s%s%s\n", app0,
               update ? " (update PKG: " : "", update ? update : "");
        if (update)
            printf(")\n");
    }
    mount("/app0", app0, update);
    mount("/hostapp", app0, update);
    _mkdir(user);
    const char *writable[] = {"temp0", "download0", "data"};
    for (int i = 0; i < 3; ++i) {
        char path[600], guest[32];
        snprintf(path, sizeof(path), "%s/%s", user, writable[i]);
        _mkdir(path);
        snprintf(guest, sizeof(guest), "/%s", writable[i]);
        mount(guest, path, NULL);
    }
    if (!pkg_vfs_active()) {
        printf("Files: /app0 -> %s%s%s; user data -> %s\n", app0,
               update ? " (update over it: " : "", update ? update : "", user);
        if (update)
            printf(")\n");
    }
}

/* 1 when the path has a ".." component. */
static int has_dotdot(const char *path)
{
    for (const char *p = path; (p = strstr(p, "..")); p += 2)
        if ((p == path || p[-1] == '/') && (p[2] == 0 || p[2] == '/'))
            return 1;
    return 0;
}

/* The longest mount whose guest path prefixes `path` (its length into *best), or NULL. Caller holds
 * the lock. */
static const Mount *find_mount_locked(const char *path, size_t *best)
{
    const Mount *m = NULL;
    *best = 0;
    for (size_t i = 0; i < mount_count; ++i) {
        size_t n = strlen(mounts[i].guest);
        if (!strncmp(path, mounts[i].guest, n) && (path[n] == '/' || !path[n]) && n > *best) {
            *best = n;
            m = &mounts[i];
        }
    }
    return m;
}

/* Guest path -> host path. Returns 0 or a host errno. The update overlay wins whenever
 * the file exists there (the PS4's rule). Inside the PKG
 * the path is its own host path. */
static int translate(const char *guest, char *out, size_t size)
{
    if (!guest || !*guest)
        return ENOENT;
    char buffer[PATH_MAX_HOST];
    if (guest[0] != '/')
        snprintf(buffer, sizeof(buffer), "/app0/%s", guest);
    else
        snprintf(buffer, sizeof(buffer), "%s", guest);
    if (has_dotdot(buffer))
        return EACCES;
    if (pkg_vfs_active() && game_path(buffer) && pkg_vfs_lookup(buffer)) {
        if (out && size > 0)
            snprintf(out, size, "%s", buffer);
        return 0;
    }
    AcquireSRWLockShared(&lock);
    size_t best;
    const Mount *m = find_mount_locked(buffer, &best);
    int result = 0;
    if (!m) {
        result = ENOENT;
    } else {
        HostStat s;
        if (m->overlay[0] &&
            (size_t)snprintf(out, size, "%s%s", m->overlay, buffer + best) < size &&
            !_stat64(out, &s))
            result = 0;
        else if ((size_t)snprintf(out, size, "%s%s", m->host, buffer + best) >= size)
            result = ENAMETOOLONG;
    }
    ReleaseSRWLockShared(&lock);
    if (result == ENOENT && (!pkg_vfs_active() || !game_path(guest)))
        printf("Files: no mount for guest path %s\n", guest);
    return result;
}

/* FreeBSD open flags as CRT _open flags (binary, not inherited). */
static int host_flags(int flags)
{
    int r;
    switch (flags & GUEST_O_ACCMODE) {
    case 0:
        r = _O_RDONLY;
        break;
    case GUEST_O_WRONLY:
        r = _O_WRONLY;
        break;
    default:
        r = _O_RDWR;
    }
    if (flags & GUEST_O_APPEND)
        r |= _O_APPEND;
    if (flags & GUEST_O_CREAT)
        r |= _O_CREAT;
    if (flags & GUEST_O_TRUNC)
        r |= _O_TRUNC;
    if (flags & GUEST_O_EXCL)
        r |= _O_EXCL;
    return r | _O_BINARY | _O_NOINHERIT;
}

/* Frees a directory listing. */
static void free_listing(Listing *l)
{
    if (l) {
        free(l->names);
        free(l->offsets);
        free(l->types);
        free(l);
    }
}

/* The entries of a host folder (names, and DT_DIR / DT_REG types); NULL when it cannot be listed.
 * STOP (exit 1) when out of memory. */
static Listing *list_directory(const char *path)
{
    char pattern[1100];
    snprintf(pattern, sizeof(pattern), "%s/*", path);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE)
        return NULL;
    Listing *l = calloc(1, sizeof(*l));
    size_t capacity = 0, bytes = 0, cap_names = 0;
    do {
        size_t n = strlen(fd.cFileName) + 1;
        if (l->count == capacity) {
            capacity = capacity ? capacity * 2 : 64;
            l->offsets = realloc(l->offsets, capacity * sizeof(size_t));
            l->types = realloc(l->types, capacity);
        }
        if (bytes + n > cap_names) {
            cap_names = (bytes + n) * 2;
            l->names = realloc(l->names, cap_names);
        }
        if (!l->offsets || !l->types || !l->names) {
            fputs("STOP: out of memory listing a directory\n", stdout);
            exit(1);
        }
        memcpy(l->names + bytes, fd.cFileName, n);
        l->offsets[l->count] = bytes;
        l->types[l->count] =
            (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ? GUEST_DT_DIR : GUEST_DT_REG;
        ++l->count;
        bytes += n;
    } while (FindNextFileA(h, &fd));
    FindClose(h);
    return l;
}

/* A host stat as a FreeBSD stat (directory or regular-file mode; times in whole seconds). */
static void convert_stat(const HostStat *s, GuestStat *g)
{
    memset(g, 0, sizeof(*g));
    g->dev = (uint32_t)s->st_dev;
    g->ino = (uint32_t)s->st_ino;
    g->nlink = (uint16_t)s->st_nlink;
    g->size = s->st_size;
    g->mode = (uint16_t)((s->st_mode & _S_IFDIR) ? GUEST_MODE_DIR : GUEST_MODE_FILE);
    g->blocks = (s->st_size + GUEST_BLOCK - 1) / GUEST_BLOCK;
    g->blksize = GUEST_BLKSIZE;
    g->atime = (GuestTimespec){s->st_atime, 0};
    g->mtime = (GuestTimespec){s->st_mtime, 0};
    g->ctime = (GuestTimespec){s->st_ctime, 0};
    g->birthtime = g->ctime;
}

/* The open file of a descriptor (not the console), or NULL. */
static File *get(int fd)
{
    if (fd < FIRST_FD || fd >= MAX_FILES || !files[fd].used)
        return NULL;
    return &files[fd];
}

/* The lowest free descriptor, or -1. Caller holds the lock. */
static int alloc_fd_locked(void)
{
    for (int i = FIRST_FD; i < MAX_FILES; ++i)
        if (!files[i].used)
            return i;
    return -1;
}

/* Fills the free descriptor `fd` with `f` opened at `guest`. Caller holds the lock. */
static int install_fd_locked(int fd, File f, const char *guest)
{
    files[fd] = f;
    snprintf(files[fd].path, sizeof(files[fd].path), "%s", guest);
    ++opens;
    return fd;
}

/* orbisport (2026-11-11): random devices (Ghost of Tsushima's networking module seeds from them).
 * 0, or -EIO. */
static int fill_random(void *buffer, uint64_t size)
{
    for (uint64_t done = 0; done < size;) {
        const int piece = size - done > RANDOM_PIECE ? (int)RANDOM_PIECE : (int)(size - done);
        if (RAND_bytes((unsigned char *)buffer + done, piece) != 1)
            return -EIO;
        done += (uint64_t)piece;
    }
    return 0;
}

/* A failed open: counted and logged when the file is missing. -e. */
static int64_t open_failed(const char *guest, int e)
{
    if (e == ENOENT) {
        ++missing;
        printf("Files: open(%s) -> not found\n", guest);
    }
    return -e;
}

/* Opens /dev/urandom or /dev/random, read-only. */
static int64_t open_random_device(const char *guest, int flags)
{
    if (flags & GUEST_O_ACCMODE)
        return -EACCES;
    AcquireSRWLockExclusive(&lock);
    const int fd = alloc_fd_locked();
    if (fd < 0) {
        ReleaseSRWLockExclusive(&lock);
        return -EMFILE;
    }
    install_fd_locked(fd, (File){.used = 1, .host = -1, .random_dev = 1}, guest);
    ReleaseSRWLockExclusive(&lock);
    return fd;
}

/* Opens a file or directory inside the PKG (read-only; a directory gets its listing). */
static int64_t open_pkg_entry(const char *guest, const PkgVirtualFile *pvf, int flags)
{
    Listing *dir = NULL;
    if (pvf->is_dir) {
        if (flags & GUEST_O_ACCMODE)
            return -EISDIR;
        dir = pkg_vfs_list_directory(guest);
        if (!dir)
            return -EACCES;
    } else if (flags & GUEST_O_DIRECTORY) {
        return -ENOTDIR;
    }
    AcquireSRWLockExclusive(&lock);
    const int fd = alloc_fd_locked();
    if (fd < 0) {
        ReleaseSRWLockExclusive(&lock);
        free_listing(dir);
        return -EMFILE;
    }
    install_fd_locked(
        fd, (File){.used = 1, .host = -1, .dir = dir, .pkg = pvf, .is_pkg = 1, .position = 0},
        guest);
    ReleaseSRWLockExclusive(&lock);
    return fd;
}

/* Opens a host file, or a host directory as a listing only (O_DIRECTORY on a non-directory:
 * ENOTDIR, or ENOENT when it does not exist). */
static int64_t open_host_entry(const char *guest, int flags)
{
    char path[PATH_MAX_HOST];
    int e = translate(guest, path, sizeof(path));
    if (e)
        return -e;
    HostStat s;
    Listing *dir = NULL;
    int host = -1;
    if (!_stat64(path, &s) && (s.st_mode & _S_IFDIR)) {
        if (flags & GUEST_O_ACCMODE)
            return -EISDIR;
        if (!(dir = list_directory(path)))
            return -EACCES;
    } else if (flags & GUEST_O_DIRECTORY) {
        return open_failed(guest, errno == ENOENT ? ENOENT : ENOTDIR);
    } else {
        host = _open(path, host_flags(flags), _S_IREAD | _S_IWRITE);
        if (host < 0)
            return open_failed(guest, errno);
    }
    AcquireSRWLockExclusive(&lock);
    const int fd = alloc_fd_locked();
    if (fd < 0) {
        ReleaseSRWLockExclusive(&lock);
        if (host >= 0)
            _close(host);
        free_listing(dir);
        return -EMFILE;
    }
    install_fd_locked(fd, (File){.used = 1, .host = host, .dir = dir, .pkg = NULL, .is_pkg = 0},
                      guest);
    ReleaseSRWLockExclusive(&lock);
    return fd;
}

/* Opens a guest path: random devices, then the PKG (game paths, read-only), then the host. The
 * mode is ignored. */
static int64_t do_open_impl(const char *guest, int flags, int mode)
{
    (void)mode;
    if (guest && (!strcmp(guest, "/dev/urandom") || !strcmp(guest, "/dev/random")))
        return open_random_device(guest, flags);
    if (game_path(guest) && (flags & GUEST_O_MODIFY))
        return -EROFS;
    if (pkg_vfs_active() && game_path(guest)) {
        const PkgVirtualFile *pvf = pkg_vfs_lookup(guest);
        if (pvf)
            return open_pkg_entry(guest, pvf, flags);
    }
    return open_host_entry(guest, flags);
}

/* do_open_impl, logged with ORBIS_FILE_TRACE=1 (guest path, flags, fd or -errno). */
static int64_t do_open(const char *guest, int flags, int mode)
{
    const int64_t r = do_open_impl(guest, flags, mode);
    if (file_trace_enabled()) {
        printf("Files: open(%s, 0x%x) -> %lld\n", guest ? guest : "(null)", flags, (long long)r);
        fflush(stdout);
    }
    return r;
}

/* Closes a descriptor (the console's always succeed). */
static int64_t do_close(int fd)
{
    if (fd >= 0 && fd < FIRST_FD)
        return 0;
    AcquireSRWLockExclusive(&lock);
    File *f = get(fd);
    if (!f) {
        ReleaseSRWLockExclusive(&lock);
        return -EBADF;
    }
    if (f->host >= 0)
        _close(f->host);
    free_listing(f->dir);
    *f = (File){0};
    ReleaseSRWLockExclusive(&lock);
    return 0;
}

/* The host descriptor of a guest one, or -1. */
static int host_fd(int fd)
{
    File *f = get(fd);
    return f ? f->host : -1;
}

/* This thread's bounce buffer (BOUNCE_BYTES, allocated on first use; NULL when out of memory). */
static uint8_t *bounce_buffer(void)
{
    static __thread uint8_t *buffer;
    if (!buffer)
        buffer = malloc(BOUNCE_BYTES);
    return buffer;
}

/* Logs one of the first IO_FAILURES_LOGGED failed reads or writes. */
static void log_io_failure(const File *f, const char *what, int64_t offset, uint64_t size,
                           unsigned long err)
{
    const LONG n = InterlockedIncrement(&io_failures);
    if (n <= IO_FAILURES_LOGGED) {
        printf("File: %s failed on '%s' at offset %lld, %llu bytes (error %lu)\n", what, f->path,
               (long long)offset, (unsigned long long)size, err);
        fflush(stdout);
    }
}

/* Adds a successful read to the trace report's statistics. */
static void count_read(int64_t bytes)
{
    InterlockedIncrement64((volatile LONG64 *)&reads);
    InterlockedAdd64((volatile LONG64 *)&bytes_read, (LONG64)bytes);
}

/* Reads `to_read` bytes of a PKG file at `offset` through the bounce buffer, in pieces of at most
 * BOUNCE_BYTES (orbisport 2026-10-31: Marvel's Spider-Man reads more at once, which overran the
 * buffer: host crash in pfsc_read). The bytes read; when the first piece fails, its result (<= 0). */
static int64_t pkg_read_pieces(const PkgVirtualFile *pkg, void *buffer, uint64_t to_read,
                               uint64_t offset, uint8_t *bounce)
{
    int64_t n = 0;
    while ((uint64_t)n < to_read) {
        const uint64_t piece =
            to_read - (uint64_t)n < BOUNCE_BYTES ? to_read - (uint64_t)n : BOUNCE_BYTES;
        const int64_t got = pkg_vfs_read(pkg, bounce, piece, offset + (uint64_t)n);
        if (got <= 0) {
            if (!n)
                n = got;
            break;
        }
        memcpy((uint8_t *)buffer + n, bounce, (size_t)got);
        n += got;
        if ((uint64_t)got < piece)
            break;
    }
    return n;
}

/* A read at the descriptor's position from a PKG file (EISDIR for a directory), the position
 * advanced. */
static int64_t read_pkg(File *f, void *buffer, uint64_t size)
{
    if (!f->pkg || f->dir)
        return -EISDIR;
    if (f->position >= f->pkg->size)
        return 0;
    const uint64_t avail = f->pkg->size - f->position;
    const uint64_t to_read = size < avail ? size : avail;
    uint8_t *bounce = bounce_buffer();
    if (!bounce)
        return -ENOMEM;
    AcquireSRWLockExclusive(&f->io);
    const int64_t n = pkg_read_pieces(f->pkg, buffer, to_read, f->position, bounce);
    if (n > 0)
        f->position += (size_t)n;
    ReleaseSRWLockExclusive(&f->io);
    if (n > 0)
        count_read(n);
    return n >= 0 ? n : -EIO;
}

/* A read from a host file through the bounce buffer: the bytes read (what was read before an
 * error), or -errno. */
static int64_t read_host(File *f, void *buffer, uint64_t size)
{
    uint8_t *bounce = bounce_buffer();
    if (!bounce)
        return -ENOMEM;
    uint64_t total = 0;
    AcquireSRWLockExclusive(&f->io);
    while (total < size) {
        const unsigned chunk =
            (unsigned)(size - total > BOUNCE_BYTES ? BOUNCE_BYTES : size - total);
        const int n = _read(f->host, bounce, chunk);
        if (n < 0) {
            const int e = errno;
            ReleaseSRWLockExclusive(&f->io);
            log_io_failure(f, "read", -1, size, (unsigned long)e);
            return total ? (int64_t)total : -e;
        }
        memcpy((uint8_t *)buffer + total, bounce, (size_t)n);
        total += (uint64_t)n;
        if ((unsigned)n < chunk)
            break;
    }
    ReleaseSRWLockExclusive(&f->io);
    count_read((int64_t)total);
    return (int64_t)total;
}

/* read(): a random device, a PKG file, or a host file. */
static int64_t do_read(int fd, void *buffer, uint64_t size)
{
    File *f = get(fd);
    if (!f)
        return -EBADF;
    if (f->random_dev)
        return fill_random(buffer, size) ? -EIO : (int64_t)size;
    if (f->is_pkg)
        return read_pkg(f, buffer, size);
    if (f->host < 0)
        return -EBADF;
    return read_host(f, buffer, size);
}

/* A positioned read from a PKG file (the descriptor's position does not move). */
static int64_t pread_pkg(File *f, void *buffer, uint64_t size, int64_t offset)
{
    if (!f->pkg || (uint64_t)offset >= f->pkg->size)
        return 0;
    const uint64_t avail = f->pkg->size - (uint64_t)offset;
    const uint64_t to_read = size < avail ? size : avail;
    uint8_t *bounce = bounce_buffer();
    if (!bounce)
        return -ENOMEM;
    const int64_t n = pkg_read_pieces(f->pkg, buffer, to_read, (uint64_t)offset, bounce);
    if (n > 0)
        count_read(n);
    return n >= 0 ? n : -EIO;
}

/* Positioned host I/O through the bounce buffer with overlapped offsets; the descriptor's own offset
 * is restored afterwards. The bytes moved; *err the Win32 error that stopped it, or 0. */
static uint64_t host_positioned_io(File *f, uint8_t *bounce, void *buffer, uint64_t size,
                                   int64_t offset, int write, DWORD *err)
{
    HANDLE handle = (HANDLE)_get_osfhandle(f->host);
    uint64_t total = 0;
    *err = 0;
    AcquireSRWLockExclusive(&f->io);
    const int64_t keep = _lseeki64(f->host, 0, SEEK_CUR);
    while (total < size) {
        const DWORD chunk = (DWORD)(size - total > BOUNCE_BYTES ? BOUNCE_BYTES : size - total);
        const uint64_t at = (uint64_t)offset + total;
        OVERLAPPED ov = {0};
        ov.Offset = (DWORD)at;
        ov.OffsetHigh = (DWORD)(at >> 32);
        DWORD done = 0;
        BOOL ok;
        if (write) {
            memcpy(bounce, (const uint8_t *)buffer + total, chunk);
            ok = WriteFile(handle, bounce, chunk, &done, &ov);
        } else {
            ok = ReadFile(handle, bounce, chunk, &done, &ov);
            if (ok)
                memcpy((uint8_t *)buffer + total, bounce, done);
        }
        if (!ok) {
            *err = GetLastError();
            break;
        }
        total += done;
        if (done < chunk)
            break;
    }
    _lseeki64(f->host, keep, SEEK_SET);
    ReleaseSRWLockExclusive(&f->io);
    return total;
}

/* pread / pwrite: random devices read only, PKG files read only (EROFS for writes), host files
 * both. A failure is reported only when nothing moved (end of file is not one). */
static int64_t positioned_io(int fd, void *buffer, uint64_t size, int64_t offset, int write)
{
    File *f = get(fd);
    if (!f)
        return -EBADF;
    if (offset < 0)
        return -EINVAL;
    if (f->random_dev)
        return write ? -EBADF : (fill_random(buffer, size) ? -EIO : (int64_t)size);
    if (f->is_pkg)
        return write ? -EROFS : pread_pkg(f, buffer, size, offset);
    if (f->host < 0)
        return -EBADF;
    uint8_t *bounce = bounce_buffer();
    if (!bounce)
        return -ENOMEM;
    DWORD err;
    const uint64_t total = host_positioned_io(f, bounce, buffer, size, offset, write, &err);
    if (err && err != ERROR_HANDLE_EOF && total == 0) {
        log_io_failure(f, write ? "positioned write" : "positioned read", offset, size, err);
        return -errno_from_win32(err);
    }
    if (!write)
        count_read((int64_t)total);
    return (int64_t)total;
}

/* pread. */
static int64_t do_pread(int fd, void *b, uint64_t n, int64_t o)
{
    return positioned_io(fd, b, n, o, 0);
}

/* pwrite. */
static int64_t do_pwrite(int fd, const void *b, uint64_t n, int64_t o)
{
    return positioned_io(fd, (void *)b, n, o, 1);
}

/* write(): fds 1-2 go to the console; host files through the bounce buffer (guest memory read in
 * user mode, see do_read); PKG files are read-only. The bytes written (what was written before an
 * error), or -errno. */
static int64_t do_write(int fd, const void *buffer, uint64_t size)
{
    if (fd == 1 || fd == 2)
        return console_write(fd, buffer, size);
    File *f = get(fd);
    if (!f || f->host < 0)
        return -EBADF;
    if (f->is_pkg)
        return -EROFS;
    uint8_t *bounce = bounce_buffer();
    if (!bounce)
        return -ENOMEM;
    uint64_t total = 0;
    AcquireSRWLockExclusive(&f->io);
    while (total < size) {
        const unsigned chunk =
            (unsigned)(size - total > BOUNCE_BYTES ? BOUNCE_BYTES : size - total);
        memcpy(bounce, (const uint8_t *)buffer + total, chunk);
        const int n = _write(f->host, bounce, chunk);
        if (n < 0) {
            const int e = errno;
            ReleaseSRWLockExclusive(&f->io);
            log_io_failure(f, "write", -1, size, (unsigned long)e);
            return total ? (int64_t)total : -e;
        }
        total += (uint64_t)n;
        if ((unsigned)n < chunk)
            break;
    }
    ReleaseSRWLockExclusive(&f->io);
    return (int64_t)total;
}

/* A seek in a directory: offsets are entry indices for getdirentries, set absolutely only. */
static int64_t seek_directory(File *f, int64_t offset, int whence)
{
    if (whence == SEEK_SET && offset >= 0) {
        f->position = (size_t)offset;
        return offset;
    }
    return -EINVAL;
}

/* A seek in a PKG file (from the start, the position or the end). */
static int64_t seek_pkg_file(File *f, int64_t offset, int whence)
{
    int64_t new_pos = 0;
    if (whence == SEEK_SET)
        new_pos = offset;
    else if (whence == SEEK_CUR)
        new_pos = (int64_t)f->position + offset;
    else if (whence == SEEK_END)
        new_pos = (int64_t)f->pkg->size + offset;
    if (new_pos < 0)
        return -EINVAL;
    f->position = (size_t)new_pos;
    return new_pos;
}

/* lseek(): random devices stay at 0; directories and PKG files seek their own position; host files
 * the host descriptor. */
static int64_t do_lseek(int fd, int64_t offset, int whence)
{
    File *f = get(fd);
    if (!f)
        return -EBADF;
    if (whence < SEEK_SET || whence > SEEK_END)
        return -EINVAL;
    if (f->random_dev)
        return 0;
    if (f->dir)
        return seek_directory(f, offset, whence);
    if (f->is_pkg)
        return seek_pkg_file(f, offset, whence);
    int64_t r = _lseeki64(f->host, offset, whence);
    return r < 0 ? -errno : r;
}

/* orbisport (2026-11-13): files inside a PKG get a fixed, non-zero time (a PS4 gives every file a
 * real time; all-zero times made Ghost of Tsushima's catalog check, which compares a file's mtime
 * with its initial 0, conclude "unchanged" forever). The same on every run: a time taken per run
 * made every file look changed at each launch (TLOU stayed on a black screen). 2020-01-01 00:00 UTC.
 * ORBIS_PKG_STAT_TIME=0: zero times (the old behaviour, for A/B). */
static int64_t pkg_file_time(void)
{
    static int64_t t = -1;
    if (t < 0) {
        const char *e = getenv("ORBIS_PKG_STAT_TIME");
        t = (e && e[0] == '0') ? 0 : PKG_FILE_TIME;
    }
    return t;
}

/* The FreeBSD stat of a PKG entry. */
static void pkg_fill_stat(const PkgVirtualFile *pvf, GuestStat *out)
{
    memset(out, 0, sizeof(*out));
    out->size = (int64_t)pvf->size;
    out->mode = (uint16_t)(pvf->is_dir ? GUEST_MODE_DIR : GUEST_MODE_FILE);
    out->blocks = (out->size + GUEST_BLOCK - 1) / GUEST_BLOCK;
    out->blksize = GUEST_BLKSIZE;
    out->nlink = 1;
    const int64_t t = pkg_file_time();
    out->atime = out->mtime = out->ctime = out->birthtime = (GuestTimespec){t, 0};
}

/* fstat(): a random device is a character device; PKG entries as pkg_fill_stat; a directory
 * descriptor stats the path it was opened with. */
static int64_t do_fstat(int fd, GuestStat *out)
{
    if (!out)
        return -EFAULT;
    File *f = get(fd);
    if (!f)
        return -EBADF;
    if (f->random_dev) {
        memset(out, 0, sizeof(*out));
        out->mode = (uint16_t)GUEST_MODE_CHAR;
        out->nlink = 1;
        out->blksize = GUEST_BLKSIZE;
        return 0;
    }
    if (f->is_pkg) {
        pkg_fill_stat(f->pkg, out);
        return 0;
    }
    HostStat s;
    if (f->host < 0) {
        char path[PATH_MAX_HOST];
        if (translate(f->path, path, sizeof(path)) || _stat64(path, &s))
            return -EBADF;
    } else if (_fstat64(f->host, &s)) {
        return -errno;
    }
    convert_stat(&s, out);
    return 0;
}

/* stat(): a PKG entry, else the host file. */
static int64_t do_stat_impl(const char *guest, GuestStat *out)
{
    if (!out)
        return -EFAULT;
    if (pkg_vfs_active() && game_path(guest)) {
        const PkgVirtualFile *pvf = pkg_vfs_lookup(guest);
        if (pvf) {
            pkg_fill_stat(pvf, out);
            return 0;
        }
    }
    char path[PATH_MAX_HOST];
    HostStat s;
    int e = translate(guest, path, sizeof(path));
    if (e)
        return -e;
    if (_stat64(path, &s))
        return -errno;
    convert_stat(&s, out);
    return 0;
}

/* do_stat_impl, logged with ORBIS_FILE_TRACE=1 (result, directory, size, mtime). */
static int64_t do_stat(const char *guest, GuestStat *out)
{
    const int64_t r = do_stat_impl(guest, out);
    if (file_trace_enabled()) {
        printf("Files: stat(%s) -> %lld%s, size %lld, mtime %lld\n", guest ? guest : "(null)",
               (long long)r, r == 0 && out && (out->mode & GUEST_S_IFDIR) ? " (dir)" : "",
               r == 0 && out ? (long long)out->size : -1LL,
               r == 0 && out ? (long long)out->mtime.sec : -1LL);
        fflush(stdout);
    }
    return r;
}

/* One FreeBSD struct dirent at `p` (`reclen` bytes, zero-padded): inode, length, type, name. */
static void write_dirent(char *p, uint32_t ino, uint16_t reclen, uint8_t type, const char *name,
                         size_t n)
{
    memset(p, 0, reclen);
    memcpy(p, &ino, 4);
    memcpy(p + 4, &reclen, 2);
    p[6] = (char)type;
    p[7] = (char)n;
    memcpy(p + DIRENT_HEADER, name, n);
}

/* getdirentries(): as many entries from the directory's position as fit (names cut at 255); the
 * position before them into *basep. The bytes written. */
static int64_t do_getdents(int fd, char *buffer, uint64_t size, int64_t *basep)
{
    AcquireSRWLockExclusive(&lock);
    File *f = get(fd);
    int64_t result = 0;
    if (!f)
        result = -EBADF;
    else if (!f->dir)
        result = -EINVAL;
    else if (!buffer)
        result = -EFAULT;
    else if (size < DIRENT_MIN_BUFFER)
        result = -EINVAL;
    else {
        if (basep)
            *basep = (int64_t)f->position;
        uint64_t written = 0;
        while (f->position < f->dir->count) {
            const char *name = f->dir->names + f->dir->offsets[f->position];
            size_t n = strlen(name);
            if (n > DIRENT_MAX_NAME)
                n = DIRENT_MAX_NAME;
            const uint16_t reclen = (uint16_t)((DIRENT_HEADER + n + 1 + 7) & ~(size_t)7);
            if (written + reclen > size)
                break;
            write_dirent(buffer + written, (uint32_t)f->position + 1, reclen,
                         f->dir->types[f->position], name, n);
            written += reclen;
            ++f->position;
        }
        result = (int64_t)written;
    }
    ReleaseSRWLockExclusive(&lock);
    return result;
}

/* mkdir, rmdir or unlink of a guest path (EROFS on the game mounts). */
static int64_t path_op(const char *guest, PathOp op)
{
    if (game_path(guest))
        return -EROFS;
    char path[PATH_MAX_HOST];
    int e = translate(guest, path, sizeof(path));
    if (e)
        return -e;
    int r = op == PATH_MKDIR ? _mkdir(path) : op == PATH_RMDIR ? _rmdir(path) : _unlink(path);
    return r ? -errno : 0;
}

/* rename(): replaces an existing target, as POSIX does (EROFS on the game mounts). */
static int64_t do_rename(const char *from, const char *to)
{
    if (game_path(from) || game_path(to))
        return -EROFS;
    char a[PATH_MAX_HOST], b[PATH_MAX_HOST];
    int e = translate(from, a, sizeof(a));
    if (!e)
        e = translate(to, b, sizeof(b));
    if (e)
        return -e;
    return MoveFileExA(a, b, MOVEFILE_REPLACE_EXISTING) ? 0 : -errno_from_win32(GetLastError());
}

/* ftruncate() of a host file. */
static int64_t do_ftruncate(int fd, int64_t length)
{
    File *f = get(fd);
    if (!f || f->is_pkg)
        return -EBADF;
    int h = host_fd(fd);
    if (h < 0)
        return -EBADF;
    return _chsize_s(h, length) ? -errno : 0;
}

/* truncate() of a guest path (EROFS on the game mounts). */
static int64_t do_truncate(const char *guest, int64_t length)
{
    if (game_path(guest))
        return -EROFS;
    char path[PATH_MAX_HOST];
    int e = translate(guest, path, sizeof(path));
    if (e)
        return -e;
    int h = _open(path, _O_RDWR | _O_BINARY);
    if (h < 0)
        return -errno;
    int r = _chsize_s(h, length) ? -errno : 0;
    _close(h);
    return r;
}

/* fsync() of a host file (others succeed). */
static int64_t do_fsync(int fd)
{
    File *f = get(fd);
    if (!f || f->is_pkg)
        return 0;
    int h = host_fd(fd);
    if (h < 0)
        return -EBADF;
    return _commit(h) ? -errno : 0;
}

/* sceKernel* convention: 0x8002xxxx errors (FreeBSD errno). */
static int64_t sce(int64_t r)
{
    return r < 0 ? (int64_t)sce_error(guest_errno((int)-r)) : r;
}

/* POSIX convention: -1 with errno (FreeBSD errno). */
static int64_t posix(int64_t r)
{
    if (r < 0) {
        *kernel_errno() = guest_errno((int)-r);
        return -1;
    }
    return r;
}

/* A read (positional or not), timed: added to the read statistics, and logged when over 30 ms. */
static int64_t timed_read(int fd, void *b, uint64_t n, int64_t o, int positional)
{
    LARGE_INTEGER t0, t1, freq;
    QueryPerformanceCounter(&t0);
    const int64_t r = positional ? do_pread(fd, b, n, o) : do_read(fd, b, n);
    QueryPerformanceCounter(&t1);
    QueryPerformanceFrequency(&freq);
    const LONG64 ns = (LONG64)((t1.QuadPart - t0.QuadPart) * 1000000000LL / freq.QuadPart);
    InterlockedAdd64(&rd_ns, ns);
    InterlockedIncrement64(&rd_count);
    if (r > 0)
        InterlockedAdd64(&rd_bytes, r);
    if (ns > SLOW_READ_NS)
        printf("Slow file read: %.1f ms, %llu bytes requested, %lld read, fd %d offset %lld\n",
               ns / 1e6, (unsigned long long)n, (long long)r, fd, (long long)(positional ? o : -1));
    return r;
}

void runtime_file_read_stats(uint64_t out[3])
{
    out[0] = (uint64_t)rd_ns;
    out[1] = (uint64_t)rd_bytes;
    out[2] = (uint64_t)rd_count;
}

/* sceKernelOpen. */
static ORBIS_ABI int64_t sce_open(const char *p, int f, int m)
{
    return sce(do_open(p, f, m));
}
ORBIS_EXPORT("sceKernelOpen", libkernel, sce_open, implemented)

/* open, _open. */
static ORBIS_ABI int64_t posix_open(const char *p, int f, int m)
{
    return posix(do_open(p, f, m));
}
ORBIS_EXPORT("open", libScePosix, posix_open, implemented)
ORBIS_EXPORT("_open", libkernel, posix_open, implemented)

/* sceKernelClose. */
static ORBIS_ABI int64_t sce_close(int fd)
{
    return sce(do_close(fd));
}
ORBIS_EXPORT("sceKernelClose", libkernel, sce_close, implemented)

/* close, _close. */
static ORBIS_ABI int64_t posix_close(int fd)
{
    return posix(do_close(fd));
}
ORBIS_EXPORT("close", libScePosix, posix_close, implemented)
ORBIS_EXPORT("_close", libkernel, posix_close, implemented)

/* sceKernelRead. */
static ORBIS_ABI int64_t sce_read(int fd, void *b, uint64_t n)
{
    return sce(timed_read(fd, b, n, 0, 0));
}
ORBIS_EXPORT("sceKernelRead", libkernel, sce_read, implemented)

/* read, _read. */
static ORBIS_ABI int64_t posix_read(int fd, void *b, uint64_t n)
{
    return posix(timed_read(fd, b, n, 0, 0));
}
ORBIS_EXPORT("read", libScePosix, posix_read, implemented)
ORBIS_EXPORT("_read", libkernel, posix_read, implemented)

/* sceKernelPread. */
static ORBIS_ABI int64_t sce_pread(int fd, void *b, uint64_t n, int64_t o)
{
    return sce(timed_read(fd, b, n, o, 1));
}
ORBIS_EXPORT("sceKernelPread", libkernel, sce_pread, implemented, "adapted:spartanport")

/* pread. */
static ORBIS_ABI int64_t posix_pread(int fd, void *b, uint64_t n, int64_t o)
{
    return posix(timed_read(fd, b, n, o, 1));
}
ORBIS_EXPORT("pread", libkernel, posix_pread, implemented, "adapted:spartanport")

/* sceKernelWrite. */
static ORBIS_ABI int64_t sce_write(int fd, const void *b, uint64_t n)
{
    return sce(do_write(fd, b, n));
}
ORBIS_EXPORT("sceKernelWrite", libkernel, sce_write, implemented)

/* write, _write. */
static ORBIS_ABI int64_t posix_write(int fd, const void *b, uint64_t n)
{
    return posix(do_write(fd, b, n));
}
ORBIS_EXPORT("write", libScePosix, posix_write, implemented)
ORBIS_EXPORT("_write", libkernel, posix_write, implemented)

/* sceKernelPwrite. */
static ORBIS_ABI int64_t sce_pwrite(int fd, const void *b, uint64_t n, int64_t o)
{
    return sce(do_pwrite(fd, b, n, o));
}
ORBIS_EXPORT("sceKernelPwrite", libkernel, sce_pwrite, implemented, "adapted:spartanport")

/* sceKernelLseek. */
static ORBIS_ABI int64_t sce_lseek(int fd, int64_t o, int w)
{
    return sce(do_lseek(fd, o, w));
}
ORBIS_EXPORT("sceKernelLseek", libkernel, sce_lseek, implemented)

/* lseek. */
static ORBIS_ABI int64_t posix_lseek(int fd, int64_t o, int w)
{
    return posix(do_lseek(fd, o, w));
}
ORBIS_EXPORT("lseek", libScePosix, posix_lseek, implemented)

/* sceKernelFstat. */
static ORBIS_ABI int64_t sce_fstat(int fd, GuestStat *s)
{
    return sce(do_fstat(fd, s));
}
ORBIS_EXPORT("sceKernelFstat", libkernel, sce_fstat, implemented)

/* fstat. */
static ORBIS_ABI int64_t posix_fstat(int fd, GuestStat *s)
{
    return posix(do_fstat(fd, s));
}
ORBIS_EXPORT("fstat", libkernel, posix_fstat, implemented)

/* sceKernelStat. */
static ORBIS_ABI int64_t sce_stat(const char *p, GuestStat *s)
{
    return sce(do_stat(p, s));
}
ORBIS_EXPORT("sceKernelStat", libkernel, sce_stat, implemented)

/* stat. */
static ORBIS_ABI int64_t posix_stat(const char *p, GuestStat *s)
{
    return posix(do_stat(p, s));
}
ORBIS_EXPORT("stat", libkernel, posix_stat, implemented)

/* sceKernelGetdirentries. */
static ORBIS_ABI int64_t sce_getdents(int fd, char *b, uint64_t n, int64_t *base)
{
    return sce(do_getdents(fd, b, n, base));
}
ORBIS_EXPORT("sceKernelGetdirentries", libkernel, sce_getdents, implemented)

/* sceKernelGetdents. */
static ORBIS_ABI int64_t sce_getdents_direct(int fd, char *b, uint64_t n)
{
    return sce(do_getdents(fd, b, n, NULL));
}
ORBIS_EXPORT("sceKernelGetdents", libkernel, sce_getdents_direct, implemented)

/* sceKernelChmod: accepted, nothing changes. */
static ORBIS_ABI int32_t sce_chmod(const char *path, uint32_t mode)
{
    (void)path;
    (void)mode;
    return 0;
}
ORBIS_EXPORT("sceKernelChmod", libkernel, sce_chmod, implemented)

/* sceKernelRename. */
static ORBIS_ABI int64_t sce_rename(const char *a, const char *b)
{
    return sce(do_rename(a, b));
}
ORBIS_EXPORT("sceKernelRename", libkernel, sce_rename, implemented)

/* rename. */
static ORBIS_ABI int posix_rename(const char *a, const char *b)
{
    return (int)posix(do_rename(a, b));
}
ORBIS_EXPORT("rename", libScePosix, posix_rename, implemented)

/* sceKernelFtruncate. */
static ORBIS_ABI int64_t sce_ftruncate(int fd, int64_t l)
{
    return sce(do_ftruncate(fd, l));
}
ORBIS_EXPORT("sceKernelFtruncate", libkernel, sce_ftruncate, implemented)

/* sceKernelTruncate. */
static ORBIS_ABI int64_t sce_truncate(const char *p, int64_t l)
{
    return sce(do_truncate(p, l));
}
ORBIS_EXPORT("sceKernelTruncate", libkernel, sce_truncate, implemented)

/* sceKernelFsync. */
static ORBIS_ABI int64_t sce_fsync(int fd)
{
    return sce(do_fsync(fd));
}
ORBIS_EXPORT("sceKernelFsync", libkernel, sce_fsync, implemented)

/* fsync. */
static ORBIS_ABI int64_t posix_fsync(int fd)
{
    return posix(do_fsync(fd));
}
ORBIS_EXPORT("fsync", libScePosix, posix_fsync, implemented)

/* sceKernelMkdir (the mode is ignored). */
static ORBIS_ABI int64_t sce_mkdir(const char *p, int m)
{
    (void)m;
    return sce(path_op(p, PATH_MKDIR));
}
ORBIS_EXPORT("sceKernelMkdir", libkernel, sce_mkdir, implemented)

/* mkdir (the mode is ignored). */
static ORBIS_ABI int posix_mkdir(const char *p, int m)
{
    (void)m;
    return (int)posix(path_op(p, PATH_MKDIR));
}
ORBIS_EXPORT("mkdir", libScePosix, posix_mkdir, implemented)

/* sceKernelRmdir. */
static ORBIS_ABI int64_t sce_rmdir(const char *p)
{
    return sce(path_op(p, PATH_RMDIR));
}
ORBIS_EXPORT("sceKernelRmdir", libkernel, sce_rmdir, implemented)

/* rmdir. */
static ORBIS_ABI int posix_rmdir(const char *p)
{
    return (int)posix(path_op(p, PATH_RMDIR));
}
ORBIS_EXPORT("rmdir", libScePosix, posix_rmdir, implemented)

/* sceKernelUnlink. */
static ORBIS_ABI int64_t sce_unlink(const char *p)
{
    return sce(path_op(p, PATH_UNLINK));
}
ORBIS_EXPORT("sceKernelUnlink", libkernel, sce_unlink, implemented)

/* sceKernelCheckReachability: 0 when the path can be stat'ed. */
static ORBIS_ABI int32_t sce_check_reachability(const char *p)
{
    GuestStat s;
    return (int32_t)sce(do_stat(p, &s));
}
ORBIS_EXPORT("sceKernelCheckReachability", libkernel, sce_check_reachability, implemented)

/* sceKernelUtimes: times on game files are not ours to change; on user files they do not matter
 * yet. Succeeds when the path exists. */
static ORBIS_ABI int32_t sce_utimes(const char *p, const void *times)
{
    (void)times;
    GuestStat s;
    return (int32_t)sce(do_stat(p, &s));
}
ORBIS_EXPORT("sceKernelUtimes", libkernel, sce_utimes, partial, "own")

/* The guest file layer for host code (runtime/runtime.h): SpartanPort's names, for ported
 * libraries. */
int64_t runtime_file_open(const char *p, int f, int m)
{
    return do_open(p, f, m);
}

int64_t runtime_file_close(int fd)
{
    return do_close(fd);
}

int64_t runtime_file_read(int fd, void *b, uint64_t n)
{
    return do_read(fd, b, n);
}

int64_t runtime_file_pread(int fd, void *b, uint64_t n, int64_t o)
{
    return do_pread(fd, b, n, o);
}

int64_t runtime_file_lseek(int fd, int64_t o, int whence)
{
    return do_lseek(fd, o, whence);
}

int runtime_file_mount(const char *guest, const char *host)
{
    AcquireSRWLockExclusive(&lock);
    mount(guest, host, NULL);
    ReleaseSRWLockExclusive(&lock);
    return 0;
}

void runtime_file_unmount(const char *guest)
{
    AcquireSRWLockExclusive(&lock);
    for (size_t i = 0; i < mount_count; ++i) {
        if (!strcmp(mounts[i].guest, guest)) {
            mounts[i] = mounts[--mount_count];
            break;
        }
    }
    ReleaseSRWLockExclusive(&lock);
}

const char *runtime_file_user_dir(void)
{
    return user_root;
}

int runtime_file_translate(const char *guest, char *out, size_t size)
{
    return translate(guest, out, size);
}

void file_report(void)
{
    printf("Files: opened %zu, reads %zu (%.1f MiB), not found %zu\n", opens, reads,
           bytes_read / 1048576.0, missing);
}
