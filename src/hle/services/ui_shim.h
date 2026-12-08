// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* OrbisPort has no on-screen UI yet. SpartanPort's services call its overlay for the save
 * list chooser, text input and trophy notices; these stand-ins answer automatically so the
 * ported code paths stay unchanged and a real UI can replace them later:
 *   - a list "shows" and the player takes the initially focused entry (the new save when
 *     saving, the first save when loading);
 *   - an overwrite question is answered "Overwrite";
 *   - text input is not opened: the caller keeps its preset text;
 *   - trophy notices are printed to the log. */
#ifndef ORBIS_UI_SHIM_H
#define ORBIS_UI_SHIM_H
#include <stdint.h>
#include <stdio.h>

/* A trophy for the overlay list. */
typedef struct {
    int id;
    const char *name, *detail;
    const unsigned char *png;
    uint64_t png_size;
} OrbisGpuTrophyInfo;
/* The overlay's trophy texts (NULL: its default). */
typedef struct {
    const char *heading, *notice, *unlocked, *locked, *all, *only_unlocked, *only_locked, *counter,
        *hint;
} OrbisGpuTrophyLabels;

/* The entry the next poll answers (-1: none). */
static int ui_choice_pending = -1;

/* "Shows" a list: the focused entry is taken (logged). 0 for an empty list. */
static inline int orbisgpu_choice_begin(const char *title, const char **labels, const char **icons,
                                        int count, int focus)
{
    (void)icons;
    if (count <= 0)
        return 0;
    ui_choice_pending = focus >= 0 && focus < count ? focus : 0;
    printf("UI: '%s' list (no UI yet): taking entry %d: %s\n", title, ui_choice_pending,
           labels[ui_choice_pending]);
    return 1;
}
/* "Asks" a question: answered with the first option (Overwrite). */
static inline int orbisgpu_choice_confirm(const char *question, const char **options, int count,
                                          int focus, const unsigned char *png, uint64_t png_size,
                                          const char *a, const char *b)
{
    (void)options;
    (void)count;
    (void)focus;
    (void)png;
    (void)png_size;
    (void)a;
    (void)b;
    printf("UI: question answered '%s' (no UI yet): %.60s\n", options[0], question);
    ui_choice_pending = 0;
    return 1;
}
/* The answer of the list or question, once; -1 when there is none. */
static inline int orbisgpu_choice_poll(void)
{
    int choice = ui_choice_pending;
    ui_choice_pending = -1;
    return choice;
}
/* Text input is not opened (0): the caller keeps its preset text. */
static inline int orbisgpu_text_input_begin(const char *start, const char *prompt)
{
    (void)start;
    (void)prompt;
    return 0;
}
/* No text input runs. */
static inline int orbisgpu_text_input_poll(char *text, size_t size)
{
    (void)text;
    (void)size;
    return 0;
}
/* No trophy list to set up. */
static inline void orbisgpu_trophy_setup(const OrbisGpuTrophyLabels *l, const OrbisGpuTrophyInfo *i,
                                         int n, const volatile uint32_t *flags)
{
    (void)l;
    (void)i;
    (void)n;
    (void)flags;
}
/* A trophy notice, printed to the log. */
static inline void orbisgpu_toast_trophy(const char *name, const char *detail,
                                         const unsigned char *png, uint64_t size)
{
    (void)png;
    (void)size;
    printf("TROPHY UNLOCKED: %s%s%s\n", name, detail && *detail ? " - " : "", detail ? detail : "");
}
#endif
