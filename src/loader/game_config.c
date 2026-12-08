// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include "common/file_util.h"
#include "loader/game_config.h"

/* Largest config file read. */
#define CONFIG_MAX_SIZE (1u << 20)

/* One `KEY = value` line: its section, key and value (all pointing into the file's text). */
typedef struct {
    const char *section, *key, *value;
} ConfigEntry;

/* A parsed config file: its name, its text (split into strings in place) and its entries. */
typedef struct {
    char name[MAX_PATH];
    char *text;
    ConfigEntry *entries;
    size_t count;
} ConfigFile;

/* `s` without the spaces, tabs and carriage returns at both ends (cut in place). */
static char *trim(char *s)
{
    while (*s == ' ' || *s == '\t')
        ++s;
    char *end = s + strlen(s);
    while (end > s && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r'))
        --end;
    *end = 0;
    return s;
}

/* Appends an entry; 0, or -1 when out of memory. */
static int add_entry(ConfigFile *c, size_t *capacity, const char *section, const char *key,
                     const char *value)
{
    if (c->count == *capacity) {
        const size_t grown = *capacity ? *capacity * 2 : 64;
        ConfigEntry *e = realloc(c->entries, grown * sizeof(*e));
        if (!e)
            return -1;
        c->entries = e;
        *capacity = grown;
    }
    c->entries[c->count++] = (ConfigEntry){section, key, value};
    return 0;
}

/* Splits c->text into sections and `KEY = value` entries; comment lines (';' or '#'), blank lines
 * and anything else are skipped. 0, or -1 when out of memory. */
static int parse(ConfigFile *c)
{
    const char *section = "";
    size_t capacity = 0;
    for (char *line = c->text; line;) {
        char *next = strchr(line, '\n');
        if (next)
            *next++ = 0;
        char *s = trim(line);
        if (*s == '[') {
            char *end = strchr(s, ']');
            if (end) {
                *end = 0;
                section = trim(s + 1);
            }
        } else if (*s && *s != ';' && *s != '#') {
            char *eq = strchr(s, '=');
            if (eq) {
                *eq = 0;
                if (add_entry(c, &capacity, section, trim(s), trim(eq + 1)))
                    return -1;
            }
        }
        line = next;
    }
    return 0;
}

/* Frees a config file's text and entries. */
static void config_free(ConfigFile *c)
{
    free(c->text);
    free(c->entries);
    c->text = NULL;
    c->entries = NULL;
    c->count = 0;
}

/* Reads and parses the file `path` into *c (named `name` in messages). 0, or -1 (reason
 * printed). */
static int config_load(ConfigFile *c, const char *path, const char *name)
{
    uint8_t *data;
    size_t size;
    const FileReadStatus status = file_read_all(path, 0, CONFIG_MAX_SIZE, &data, &size);
    if (status != FILE_READ_OK) {
        printf("Game config: %s: %s\n", name, file_read_error(status));
        return -1;
    }
    memset(c, 0, sizeof(*c));
    snprintf(c->name, sizeof(c->name), "%s", name);
    c->text = malloc(size + 1);
    if (c->text) {
        memcpy(c->text, data, size);
        c->text[size] = 0;
    }
    free(data);
    if (!c->text || parse(c)) {
        printf("Game config: %s: out of memory\n", name);
        config_free(c);
        return -1;
    }
    return 0;
}

/* The value of `key` in `section`, or NULL. */
static const char *config_value(const ConfigFile *c, const char *section, const char *key)
{
    for (size_t i = 0; i < c->count; ++i)
        if (!strcmp(c->entries[i].section, section) && !strcmp(c->entries[i].key, key))
            return c->entries[i].value;
    return NULL;
}

/* 1 when the space-separated list `ids` holds `title_id`. */
static int lists_title(const char *ids, const char *title_id)
{
    const size_t n = strlen(title_id);
    for (const char *p = ids; (p = strstr(p, title_id)); p += n) {
        const int starts = p == ids || isspace((unsigned char)p[-1]);
        const int ends = !p[n] || isspace((unsigned char)p[n]);
        if (n && starts && ends)
            return 1;
    }
    return 0;
}

/* The config\games folder: next to orbisport.exe, one or two levels up, or in the working
 * directory. 0 when none exists. */
static int config_dir(char *out, size_t size)
{
    char exe[MAX_PATH];
    const DWORD n = GetModuleFileNameA(NULL, exe, sizeof(exe));
    char *slash = n && n < sizeof(exe) ? strrchr(exe, '\\') : NULL;
    if (slash) {
        *slash = 0;
        static const char *const below[] = {"\\config\\games", "\\..\\config\\games",
                                            "\\..\\..\\config\\games"};
        for (size_t i = 0; i < sizeof(below) / sizeof(*below); ++i) {
            snprintf(out, size, "%s%s", exe, below[i]);
            const DWORD attr = GetFileAttributesA(out);
            if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY))
                return 1;
        }
    }
    snprintf(out, size, "config\\games");
    const DWORD attr = GetFileAttributesA(out);
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY);
}

/* Loads into *c the first .ini in `dir` whose [game] title_ids lists `title_id`. 0, or -1 when
 * none does. */
static int find_config(const char *dir, const char *title_id, ConfigFile *c)
{
    char pattern[MAX_PATH + 8];
    snprintf(pattern, sizeof(pattern), "%s\\*.ini", dir);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    if (h == INVALID_HANDLE_VALUE)
        return -1;
    int found = 0;
    do {
        char path[MAX_PATH * 2];
        snprintf(path, sizeof(path), "%s\\%s", dir, fd.cFileName);
        if (config_load(c, path, fd.cFileName))
            continue;
        const char *ids = config_value(c, "game", "title_ids");
        found = ids && lists_title(ids, title_id);
        if (!found)
            config_free(c);
    } while (!found && FindNextFileA(h, &fd));
    FindClose(h);
    return found ? 0 : -1;
}

/* [settings]: each key nobody set before. */
static void apply_settings(const ConfigFile *c)
{
    for (size_t i = 0; i < c->count; ++i) {
        const ConfigEntry *e = &c->entries[i];
        if (strcmp(e->section, "settings"))
            continue;
        if (getenv(e->key)) {
            printf("Game config: %s already set, keeping it\n", e->key);
            continue;
        }
        _putenv_s(e->key, e->value);
        printf("Game config: %s=%s\n", e->key, e->value);
    }
}

void game_config_apply(const char *title_id)
{
    char dir[MAX_PATH];
    if (!config_dir(dir, sizeof(dir))) {
        puts("Game config: no config\\games folder");
        return;
    }
    ConfigFile c;
    if (find_config(dir, title_id, &c)) {
        printf("Game config: none for %s\n", title_id);
        return;
    }
    const char *name = config_value(&c, "game", "name");
    printf("Game config: %s (%s)\n", c.name, name ? name : title_id);
    apply_settings(&c);
    config_free(&c);
    fflush(stdout);
}
