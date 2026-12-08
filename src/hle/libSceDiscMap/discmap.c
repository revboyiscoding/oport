// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* libSceDiscMap: where package data lives (disc or HDD). A dumped game is fully installed,
 * so there is no disc bitmap; Fios then reads straight from the files.
 * Ported from SpartanPort's src/runtime_services.c (same answer as shadPS4's disc_map.cpp). */
#include "common/orbis_export.h"

ORBIS_ORIGIN("ported:spartanport")

/* The answer to every query: the package has no disc bitmap. */
#define NO_BITMAP_INFO ((int32_t)0x81100004)

/* Every libSceDiscMap query (their arguments are not read): no disc bitmap. The three queries are
 * sceDiscMapIsRequestOnHDD and the two Fios also uses by NID; the third (fJgP+wqifno, orbisport:
 * inFamous Second Son) reported success as a stub without filling anything in. */
static ORBIS_ABI int32_t no_bitmap_info(void)
{
    return NO_BITMAP_INFO;
}
ORBIS_EXPORT("sceDiscMapIsRequestOnHDD", libSceDiscMap, no_bitmap_info, implemented)
ORBIS_EXPORT("ioKMruft1ek#libSceDiscMap", libSceDiscMap, no_bitmap_info, implemented)
ORBIS_EXPORT("fJgP+wqifno#libSceDiscMap", libSceDiscMap, no_bitmap_info, implemented)
