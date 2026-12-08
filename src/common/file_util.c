// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <direct.h>
#include <windows.h>
#else
#include <sys/stat.h>
#endif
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

static int path_is_dir(const char *path)
{
#ifdef _WIN32
    DWORD attr = GetFileAttributesA(path);
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) != 0;
#else
    struct stat st;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
#endif
}

static int path_exists_any(const char *path)
{
#ifdef _WIN32
    return GetFileAttributesA(path) != INVALID_FILE_ATTRIBUTES;
#else
    struct stat st;
    return stat(path, &st) == 0;
#endif
}

void orbis_ensure_dir(const char *path)
{
    if (!path || !*path)
        return;
    char buf[1024];
    snprintf(buf, sizeof(buf), "%s", path);
    size_t start = 1;
    if (buf[0] && buf[1] == ':')
        start = 3;
    for (char *p = buf + start; *p; ++p) {
        if (*p == '/' || *p == '\\') {
            char c = *p;
            *p = '\0';
#ifdef _WIN32
            _mkdir(buf);
#else
            mkdir(buf, 0755);
#endif
            *p = c;
        }
    }
#ifdef _WIN32
    _mkdir(buf);
#else
    mkdir(buf, 0755);
#endif
}

static char g_logs_dir[1024];

static void resolve_logs_dir(void)
{
    const char *env = getenv("ORBIS_LOGS_DIR");
    if (env && env[0]) {
        snprintf(g_logs_dir, sizeof(g_logs_dir), "%s", env);
        orbis_ensure_dir(g_logs_dir);
        return;
    }
#ifdef _WIN32
    char exe_dir[1024];
    DWORD len = GetModuleFileNameA(NULL, exe_dir, (DWORD)sizeof(exe_dir));
    if (len > 0 && len < sizeof(exe_dir)) {
        char *slash = strrchr(exe_dir, '\\');
        if (slash)
            *slash = '\0';

        /* Walk up from the executable to locate an existing logs/ or repo root. */
        char candidate[1024];
        char base[1024];
        snprintf(base, sizeof(base), "%s", exe_dir);
        for (int up = 0; up <= 2; ++up) {
            snprintf(candidate, sizeof(candidate), "%s\\logs", base);
            if (path_is_dir(candidate)) {
                snprintf(g_logs_dir, sizeof(g_logs_dir), "%s", candidate);
                orbis_ensure_dir(g_logs_dir);
                return;
            }
            char *p = strrchr(base, '\\');
            if (!p)
                break;
            *p = '\0';
        }

        snprintf(base, sizeof(base), "%s", exe_dir);
        for (int up = 0; up <= 2; ++up) {
            char marker[1024];
            snprintf(marker, sizeof(marker), "%s\\CMakeLists.txt", base);
            if (path_exists_any(marker)) {
                snprintf(g_logs_dir, sizeof(g_logs_dir), "%s\\logs", base);
                orbis_ensure_dir(g_logs_dir);
                return;
            }
            snprintf(marker, sizeof(marker), "%s\\.git", base);
            if (path_exists_any(marker)) {
                snprintf(g_logs_dir, sizeof(g_logs_dir), "%s\\logs", base);
                orbis_ensure_dir(g_logs_dir);
                return;
            }
            char *p = strrchr(base, '\\');
            if (!p)
                break;
            *p = '\0';
        }

        if (path_is_dir("logs") && _fullpath(g_logs_dir, "logs", sizeof(g_logs_dir))) {
            orbis_ensure_dir(g_logs_dir);
            return;
        }
        snprintf(g_logs_dir, sizeof(g_logs_dir), "%s\\logs", exe_dir);
        orbis_ensure_dir(g_logs_dir);
        return;
    }
#endif
    snprintf(g_logs_dir, sizeof(g_logs_dir), "logs");
    orbis_ensure_dir(g_logs_dir);
}

#ifdef _WIN32
static INIT_ONCE g_logs_once = INIT_ONCE_STATIC_INIT;

static BOOL CALLBACK init_logs_dir_cb(PINIT_ONCE once, PVOID param, PVOID *context)
{
    (void)once;
    (void)param;
    (void)context;
    resolve_logs_dir();
    return TRUE;
}
#endif

const char *orbis_logs_dir(void)
{
#ifdef _WIN32
    InitOnceExecuteOnce(&g_logs_once, init_logs_dir_cb, NULL, NULL);
#else
    if (!g_logs_dir[0])
        resolve_logs_dir();
#endif
    return g_logs_dir;
}
