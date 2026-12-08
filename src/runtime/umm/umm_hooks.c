// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Unified memory: per-game hook files (see umm_hooks.h and config\hooks\README.txt). */
#include "runtime/umm/umm_hooks.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#endif

#include "runtime/cpu_signals.h"

#define MAX_FILE_HOOKS 64
#define MAX_FILE_BUMPS 8
#define MAX_LINE 4096

static int s_file_loaded;
/* Hooks stay referenced by the installed trampolines: kept for the whole run. */
static CpuWriteHook s_hooks[MAX_FILE_HOOKS];
static size_t s_num_hooks;
static CpuRingDesc s_ring;
static CpuBumpRingDesc s_bumps[MAX_FILE_BUMPS];
static size_t s_num_bumps;

int umm_hooks_file_loaded(void)
{
    return s_file_loaded;
}

/* config\hooks\<title>.hooks next to orbisport.exe, one or two levels up, or in the working
 * directory. 1 when it exists. */
static int hook_file_path(const char *title_id, char *out, size_t size)
{
#ifdef _WIN32
    char exe[MAX_PATH];
    const DWORD n = GetModuleFileNameA(NULL, exe, sizeof(exe));
    char *slash = n && n < sizeof(exe) ? strrchr(exe, '\\') : NULL;
    if (slash) {
        *slash = 0;
        static const char *const below[] = {"\\config\\hooks\\", "\\..\\config\\hooks\\",
                                            "\\..\\..\\config\\hooks\\"};
        for (size_t i = 0; i < sizeof(below) / sizeof(*below); ++i) {
            snprintf(out, size, "%s%s%s.hooks", exe, below[i], title_id);
            const DWORD attr = GetFileAttributesA(out);
            if (attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY))
                return 1;
        }
    }
    snprintf(out, size, "config\\hooks\\%s.hooks", title_id);
    const DWORD attr = GetFileAttributesA(out);
    return attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY);
#else
    snprintf(out, size, "config/hooks/%s.hooks", title_id);
    FILE *f = fopen(out, "r");
    if (f)
        fclose(f);
    return f != NULL;
#endif
}

/* ---- line parsing: `directive key=value key="value with spaces" ...` ---- */

typedef struct {
    char key[32];
    char value[1024];
} Field;

/* Splits a line into its directive and fields. The number of fields, or -1 on a syntax error. */
static int split_line(char *line, char *directive, size_t dsize, Field *fields, int max)
{
    char *p = line;
    while (isspace((unsigned char)*p))
        ++p;
    size_t d = 0;
    while (*p && !isspace((unsigned char)*p) && d + 1 < dsize)
        directive[d++] = *p++;
    directive[d] = 0;
    int n = 0;
    for (;;) {
        while (isspace((unsigned char)*p))
            ++p;
        if (!*p || *p == '#')
            return n;
        if (n == max)
            return -1;
        size_t k = 0;
        while (*p && *p != '=' && !isspace((unsigned char)*p) && k + 1 < sizeof(fields[n].key))
            fields[n].key[k++] = *p++;
        fields[n].key[k] = 0;
        if (*p != '=')
            return -1;
        ++p;
        size_t v = 0;
        if (*p == '"') {
            ++p;
            while (*p && *p != '"' && v + 1 < sizeof(fields[n].value))
                fields[n].value[v++] = *p++;
            if (*p != '"')
                return -1;
            ++p;
        } else {
            while (*p && !isspace((unsigned char)*p) && v + 1 < sizeof(fields[n].value))
                fields[n].value[v++] = *p++;
        }
        fields[n].value[v] = 0;
        ++n;
    }
}

static const char *field(const Field *f, int n, const char *key)
{
    for (int i = 0; i < n; ++i)
        if (!strcmp(f[i].key, key))
            return f[i].value;
    return NULL;
}

/* A number field (decimal or 0x hex); `def` when absent. -1 in *bad when present but invalid. */
static uint64_t number(const Field *f, int n, const char *key, uint64_t def, int *bad)
{
    const char *v = field(f, n, key);
    if (!v)
        return def;
    char *end = NULL;
    const uint64_t x = strtoull(v, &end, 0);
    if (!*v || (end && *end))
        *bad = 1;
    return x;
}

/* "55 48 89 e5" -> heap bytes. 0 on a malformed list (an empty list is allowed: *len 0). */
static int hex_bytes(const char *v, uint8_t **out, size_t *len)
{
    *out = NULL;
    *len = 0;
    if (!v)
        return 1;
    uint8_t *buf = malloc(strlen(v) / 2 + 1);
    size_t k = 0;
    for (const char *p = v; *p;) {
        while (isspace((unsigned char)*p))
            ++p;
        if (!*p)
            break;
        if (!isxdigit((unsigned char)p[0]) || !isxdigit((unsigned char)p[1]) ||
            (p[2] && !isspace((unsigned char)p[2]))) {
            free(buf);
            return 0;
        }
        char two[3] = {p[0], p[1], 0};
        buf[k++] = (uint8_t)strtoul(two, NULL, 16);
        p += 2;
    }
    *out = buf;
    *len = k;
    return 1;
}

/* "submit", "flag", "both", "overwrite_all", joined with '+'; -1 on an unknown word. */
static int tip_flags(const char *v)
{
    if (!v || !*v || !strcmp(v, "none"))
        return 0;
    int flags = 0;
    char buf[128];
    snprintf(buf, sizeof(buf), "%s", v);
    for (char *tok = strtok(buf, "+"); tok; tok = strtok(NULL, "+")) {
        if (!strcmp(tok, "submit"))
            flags |= CPU_TIP_AT_SUBMIT;
        else if (!strcmp(tok, "flag"))
            flags |= CPU_TIP_AT_FLAG_RELEASE;
        else if (!strcmp(tok, "both"))
            flags |= CPU_TIP_AT_SUBMIT | CPU_TIP_AT_FLAG_RELEASE;
        else if (!strcmp(tok, "overwrite_all"))
            flags |= CPU_OVERWRITE_ALL;
        else
            return -1;
    }
    return flags;
}

/* A `hook` line into s_hooks. 0, or -1 with the reason printed. */
static int parse_hook(const Field *f, int n, int line_no)
{
    if (s_num_hooks == MAX_FILE_HOOKS) {
        printf("UMM hooks: line %d: more than %d hooks, ignored\n", line_no, MAX_FILE_HOOKS);
        return -1;
    }
    int bad = 0;
    CpuWriteHook h;
    memset(&h, 0, sizeof(h));
    const char *name = field(f, n, "name");
    const char *type = field(f, n, "type");
    h.wrap = type && !strcmp(type, "wrap");
    if (type && strcmp(type, "wrap") && strcmp(type, "site"))
        bad = 1;
    h.at = number(f, n, "at", 0, &bad);
    h.moved = (size_t)number(f, n, "moved", 0, &bad);
    h.patch_len = (size_t)number(f, n, "patch_len", 0, &bad);
    h.resume = number(f, n, "resume", 0, &bad);
    h.unit = (uint32_t)number(f, n, "unit", 0, &bad);
    h.fixed = (uint32_t)number(f, n, "fixed", 0, &bad);
    h.max_count = (uint32_t)number(f, n, "max_count", 0, &bad);
    h.tip = tip_flags(field(f, n, "tip"));
    uint8_t *expected = NULL, *args = NULL;
    size_t expected_len = 0, args_len = 0;
    if (!hex_bytes(field(f, n, "expect"), &expected, &expected_len) ||
        !hex_bytes(field(f, n, "args"), &args, &args_len))
        bad = 1;
    if (bad || h.tip < 0 || !h.at || !expected_len || !h.moved || h.moved > expected_len ||
        (!h.unit && !h.fixed)) {
        printf("UMM hooks: line %d: hook '%s' incomplete or malformed (needs at, expect, moved <= "
               "expect length, unit or fixed), ignored\n",
               line_no, name ? name : "?");
        free(expected);
        free(args);
        return -1;
    }
    h.name = strdup(name ? name : "unnamed");
    h.expected = expected;
    h.expected_len = expected_len;
    h.args = args;
    h.args_len = args_len;
    s_hooks[s_num_hooks++] = h;
    return 0;
}

int umm_hooks_load(uint8_t *eboot_base, const char *title_id)
{
    if (!eboot_base || !title_id || !*title_id)
        return 0;
    char path[1024];
    if (!hook_file_path(title_id, path, sizeof(path))) {
        printf("UMM hooks: no hook file for %s (%s): CPU writes to GPU memory detected by page "
               "protection only\n",
               title_id, path);
        fflush(stdout);
        return 0;
    }
    FILE *fp = fopen(path, "r");
    if (!fp) {
        printf("UMM hooks: %s cannot be read: page protection only\n", path);
        return 0;
    }
    s_file_loaded = 1;
    char line[MAX_LINE], directive[32];
    static Field fields[24];
    int line_no = 0, errors = 0, has_ring = 0, tips = 0;
    char game_id[32] = "";
    while (fgets(line, sizeof(line), fp)) {
        ++line_no;
        line[strcspn(line, "\r\n")] = 0;
        const int n = split_line(line, directive, sizeof(directive), fields, 24);
        if (!directive[0] || directive[0] == '#')
            continue;
        if (n < 0) {
            printf("UMM hooks: line %d: syntax error, ignored\n", line_no);
            ++errors;
            continue;
        }
        int bad = 0;
        if (!strcmp(directive, "game")) {
            const char *id = field(fields, n, "id");
            snprintf(game_id, sizeof(game_id), "%s", id ? id : "");
        } else if (!strcmp(directive, "hook")) {
            errors += parse_hook(fields, n, line_no) != 0;
        } else if (!strcmp(directive, "ring")) {
            s_ring.state_slot = (uint64_t)(uintptr_t)eboot_base + number(fields, n, "slot", 0, &bad);
            s_ring.base_off = (uint32_t)number(fields, n, "base", 0, &bad);
            s_ring.capacity_off = (uint32_t)number(fields, n, "capacity", 0, &bad);
            s_ring.offset_off = (uint32_t)number(fields, n, "offset", 0, &bad);
            s_ring.last_size_off = (uint32_t)number(fields, n, "last_size", 0, &bad);
            if (bad || !field(fields, n, "slot")) {
                printf("UMM hooks: line %d: ring needs slot, base, capacity, offset, last_size\n",
                       line_no);
                ++errors;
            } else {
                has_ring = 1;
            }
        } else if (!strcmp(directive, "bump")) {
            const uint64_t cur = number(fields, n, "cur", 0, &bad);
            const uint64_t end = number(fields, n, "end", 0, &bad);
            if (bad || !cur || !end || s_num_bumps == MAX_FILE_BUMPS) {
                printf("UMM hooks: line %d: bump needs cur and end (eboot offsets of the pointers)\n",
                       line_no);
                ++errors;
            } else {
                s_bumps[s_num_bumps].cur_slot = (uint64_t)(uintptr_t)eboot_base + cur;
                s_bumps[s_num_bumps].end_slot = (uint64_t)(uintptr_t)eboot_base + end;
                ++s_num_bumps;
            }
        } else if (!strcmp(directive, "tip")) {
            const uint64_t at = number(fields, n, "at", 0, &bad);
            const uint64_t size = number(fields, n, "size", 0, &bad);
            const int when = tip_flags(field(fields, n, "when"));
            if (bad || !at || !size || when <= 0) {
                printf("UMM hooks: line %d: tip needs at, size and when (submit / flag / both)\n",
                       line_no);
                ++errors;
            } else {
                cpu_signals_add_tip(at, size, when);
                ++tips;
            }
        } else {
            printf("UMM hooks: line %d: unknown directive '%s', ignored\n", line_no, directive);
            ++errors;
        }
    }
    fclose(fp);
    if (game_id[0] && strcmp(game_id, title_id))
        printf("UMM hooks: %s says game %s, running %s: loaded anyway (each hook checks its "
               "bytes)\n",
               path, game_id, title_id);
#ifdef _WIN32
    /* A hook file turns the signals on unless the user turned them off explicitly. */
    if (!getenv("ORBIS_CPU_SIGNALS"))
        _putenv_s("ORBIS_CPU_SIGNALS", "1");
    if ((has_ring || s_num_bumps) && !getenv("ORBIS_CPU_RING"))
        _putenv_s("ORBIS_CPU_RING", "1");
#endif
    int installed = 0;
    if (cpu_signals_enabled()) {
        installed = cpu_signals_install(eboot_base, s_hooks, s_num_hooks);
        if (has_ring)
            cpu_signals_register_ring(&s_ring);
        if (s_num_bumps)
            cpu_signals_register_bump_rings(s_bumps, s_num_bumps);
    }
    const size_t skipped = s_num_hooks - (size_t)installed;
    printf("UMM hooks: %s: %d of %zu hooks installed%s; ring %s, %zu bump ring(s), %d "
           "shishi-odoshi range(s); %d line error(s)\n",
           path, installed, s_num_hooks,
           skipped ? " (the others differ from this build of the game)" : "",
           has_ring ? "registered" : "none", s_num_bumps, tips, errors);
    if (!cpu_signals_enabled())
        printf("UMM hooks: ORBIS_CPU_SIGNALS=0: hooks off, page protection only\n");
    else if (!installed && !has_ring && !s_num_bumps && !tips)
        printf("UMM hooks: nothing from the file applies to this build: page protection only\n");
    else
        printf("UMM hooks: hooked writers are signalled; every other write is still detected by "
               "page protection\n");
    fflush(stdout);
    return 1;
}
