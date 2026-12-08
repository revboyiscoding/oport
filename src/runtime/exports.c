// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* The table of OrbisPort's own HLE symbols, built from the ORBIS_EXPORT records the linker
 * gathered into one section. Keys are NIDs: names are hashed here with nid_of(). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "runtime.h"
#include "common/nid.h"

/* Length of a NID. */
#define NID_LENGTH 11

#if defined(_WIN32)
/* Markers around the export records: the linker sorts ".orbexp$a" < records < ".orbexp$z". */
__attribute__((used, section(".orbexp$a"), aligned(8))) static const OrbisExport section_start = {
    0};
__attribute__((used, section(".orbexp$z"), aligned(8))) static const OrbisExport section_end = {0};

const OrbisExport *orbis_exports_begin(void)
{
    return &section_start + 1;
}

const OrbisExport *orbis_exports_end(void)
{
    return &section_end;
}
#else
/* The linker's bounds of the orbis_exports section. */
extern const OrbisExport __start_orbis_exports[], __stop_orbis_exports[];

const OrbisExport *orbis_exports_begin(void)
{
    return __start_orbis_exports;
}

const OrbisExport *orbis_exports_end(void)
{
    return __stop_orbis_exports;
}
#endif

/* The exports by NID, sorted, without duplicates. */
static HleSymbol *table;
static size_t count;

/* qsort / bsearch order: by NID. */
static int by_nid(const void *a, const void *b)
{
    return strcmp(((const HleSymbol *)a)->nid, ((const HleSymbol *)b)->nid);
}

/* The NID of an export: its symbol itself when written "NID#library" (11 characters before the
 * '#'), else nid_of(symbol). */
static void export_nid(const char *symbol, char nid[12])
{
    const char *hash = strchr(symbol, '#');
    if (hash && hash - symbol == NID_LENGTH) {
        memcpy(nid, symbol, NID_LENGTH);
        nid[NID_LENGTH] = 0;
    } else {
        nid_of(symbol, nid);
    }
}

/* 1 when two exports are the same function or variable (one NID exported by several libraries, as
 * sched_get_priority_max by libkernel and libScePosix on the PS4): not a conflict. */
static int same_target(const OrbisExport *a, const OrbisExport *b)
{
    return a->address == b->address && a->is_data == b->is_data;
}

/* Keeps the first entry of each NID in the sorted table; a later one that names a different
 * function or variable is a conflict and is logged. */
static void drop_duplicates(void)
{
    size_t unique_count = 0;
    for (size_t i = 0; i < count; ++i) {
        if (unique_count > 0 && !strcmp(table[i].nid, table[unique_count - 1].nid)) {
            if (!same_target(table[i].entry, table[unique_count - 1].entry))
                fprintf(stderr, "HLE: duplicate export %s (%s / %s) - keeping original (%s)\n",
                        table[i].nid, table[i].entry->symbol, table[unique_count - 1].entry->symbol,
                        table[unique_count - 1].entry->symbol);
            continue;
        }
        if (unique_count != i)
            table[unique_count] = table[i];
        unique_count++;
    }
    count = unique_count;
}

void hle_init(void)
{
    const OrbisExport *begin = orbis_exports_begin(), *end = orbis_exports_end();
    table = calloc((size_t)(end - begin) + 1, sizeof(HleSymbol));
    for (const OrbisExport *e = begin; e < end; ++e) {
        if (!e->symbol)
            continue;
        HleSymbol *s = &table[count++];
        export_nid(e->symbol, s->nid);
        s->entry = e;
    }
    qsort(table, count, sizeof(HleSymbol), by_nid);
    drop_duplicates();
}

const HleSymbol *hle_find(const char *nid)
{
    HleSymbol key;
    memcpy(key.nid, nid, NID_LENGTH);
    key.nid[NID_LENGTH] = 0;
    return bsearch(&key, table, count, sizeof(HleSymbol), by_nid);
}

size_t hle_count(void)
{
    return count;
}
