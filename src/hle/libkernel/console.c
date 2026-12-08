// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* The game's console output (fds 1 and 2), shown with a "GAME |" prefix per line.
 * Called by the file layer's write functions (file.c). */
#include <stdio.h>
#include <string.h>
#include <windows.h>
#include "kthread.h"
#include "common/orbis_export.h"

/* Keeps lines whole while many threads print. */
static SRWLOCK lock = SRWLOCK_INIT;

/* Writes a line at a time (not a character at a time), the prefix at the start of each line. */
int64_t console_write(int fd, const void *buffer, uint64_t size)
{
    static int at_line_start = 1;
    const char *text = buffer;
    AcquireSRWLockExclusive(&lock);
    for (uint64_t i = 0; i < size;) {
        const char *nl = memchr(text + i, '\n', size - i);
        uint64_t n = nl ? (uint64_t)(nl - (text + i)) + 1 : size - i;
        if (at_line_start)
            fputs("GAME | ", stdout);
        fwrite(text + i, 1, n, stdout);
        at_line_start = nl != NULL;
        i += n;
    }
    ReleaseSRWLockExclusive(&lock);
    return (int64_t)size;
}
