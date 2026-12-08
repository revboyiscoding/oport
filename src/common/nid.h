// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* PS4 symbol NIDs (nid.c). */
#ifndef ORBIS_NID_H
#define ORBIS_NID_H
#include <stddef.h>

/* NID (11 chars + NUL) of a symbol name. */
void nid_of(const char *name, char out[12]);
/* Library/module id from the base64 digits in "NID#L#M"; -1 on bad input. */
int nid_decode_id(const char *text, size_t length);
/* Symbol name of an 11-character NID from the generated table, for logs; NULL when unknown. */
const char *nid_name(const char *nid);

#endif
