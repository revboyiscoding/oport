// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Ported from SpartanPort (GPL-2.0-or-later). Changes after porting are noted where they are
 * made. */
/* Offline AppContent provider for the configured base-game profile.
 * No package/DLC mounting, downloads, entitlement or license emulation. */
#include "common/orbis_export.h"
#include "runtime/runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

ORBIS_ORIGIN("ported:spartanport")

#define INVALID_ID ((int32_t)0x805a1000)
#define NOT_LOADED ((int32_t)0x805a1001)
#define PARAMETER  ((int32_t)0x80d90002)
#define BUSY       ((int32_t)0x80d90003)
/* The AppContent system module id. */
#define MODULE_APPCONTENT 0xb4
/* The full-game SKU flag (parameter 0). */
#define SKU_FULL_GAME 3
/* Bytes of the init parameter (all reserved, zero) and of the boot parameter. */
#define INIT_PARAM_SIZE 32
#define BOOT_PARAM_SIZE 40
/* Add-on queries logged. */
#define ADDON_QUERIES_LOGGED 8
/* sceAppContentGetAddcontInfo's answer: no entitlement. */
#define DRM_NO_ENTITLEMENT ((int32_t)0x80d90007)

/* AppContent module references, and whether it is set up. */
static unsigned refs, initialized, configured;
/* The app parameters: SKU flag, then USER_DEFINED_PARAM_1..4. */
static uint32_t parameters[5];
static unsigned addcont_info_queries;
/* System modules: every library this eboot imports is provided by the host runtime, so loading one
 * only tracks a reference count. */
static unsigned module_refs[0x10000];

/* OrbisPort: the parameters come from param.sfo (SKU flag 3 = full game, then
 * USER_DEFINED_PARAM_1..4, 0 when absent) instead of SpartanPort's content profile file. Read once. */
static void require_provider(void)
{
    if (configured)
        return;
    parameters[0] = SKU_FULL_GAME;
    for (int i = 1; i < 5; ++i)
        if (orbis_app_param(i, &parameters[i]))
            parameters[i] = 0;
    configured = 1;
}

/* sceSysmoduleLoadModule: counts a reference (AppContent also reads its parameters); STOP (exit 21)
 * on overflow. */
static ORBIS_ABI int32_t module_load(uint16_t id)
{
    if (!id)
        return INVALID_ID;
    if (id == MODULE_APPCONTENT)
        require_provider();
    if (module_refs[id] == UINT32_MAX) {
        fputs("STOP: module reference overflow\n", stderr);
        exit(21);
    }
    ++module_refs[id];
    if (id == MODULE_APPCONTENT) {
        refs = module_refs[id];
        printf("Runtime: AppContent host provider loaded; references=%u\n", refs);
    } else {
        printf("Runtime: system module 0x%x loaded (host implementation)\n", id);
    }
    return 0;
}

/* sceSysmoduleIsLoaded: 0 when referenced, else NOT_LOADED. */
static ORBIS_ABI int32_t module_loaded(uint16_t id)
{
    if (!id)
        return INVALID_ID;
    return module_refs[id] ? 0 : NOT_LOADED;
}

/* sceSysmoduleUnloadModule: drops a reference (AppContent's last one also ends its
 * initialization). */
static ORBIS_ABI int32_t module_unload(uint16_t id)
{
    int32_t result = module_loaded(id);
    if (result)
        return result;
    --module_refs[id];
    if (id == MODULE_APPCONTENT) {
        refs = module_refs[id];
        if (!refs)
            initialized = 0;
    }
    return 0;
}

/* STOP (exit 21) when AppContent is called before its module is loaded. */
static void require_loaded(void)
{
    require_provider();
    if (!refs) {
        fputs("STOP: AppContent called before module load\n", stderr);
        exit(21);
    }
}

/* sceAppContentInitialize: only the reserved-zero init parameter is implemented; the boot parameter
 * comes back zeroed. */
static ORBIS_ABI int32_t content_init(const unsigned char *init, unsigned char *boot)
{
    require_loaded();
    if (!init || !boot)
        return PARAMETER;
    if (initialized)
        return BUSY;
    for (unsigned i = 0; i < INIT_PARAM_SIZE; ++i)
        if (init[i])
            return PARAMETER;
    memset(boot, 0, BOOT_PARAM_SIZE);
    initialized = 1;
    puts("Runtime: AppContent initialized; offline base-game profile, no mounted add-ons");
    return 0;
}

/* STOP (exit 21) when AppContent is queried before it is initialized. */
static void require_initialized(void)
{
    require_loaded();
    if (!initialized) {
        fputs("STOP: AppContent query before initialization\n", stderr);
        exit(21);
    }
}

/* sceAppContentAppParamGetInt: parameter 0..4 (logged). */
static ORBIS_ABI int32_t param_int(uint32_t id, int32_t *out)
{
    require_initialized();
    if (id > 4 || !out)
        return PARAMETER;
    memcpy(out, &parameters[id], 4);
    printf("Runtime: AppContent parameter %u = %d\n", id, *out);
    return 0;
}

/* sceAppContentGetAddcontInfoList: no add-ons are mounted, for any service label (OrbisPort: TLOU
 * asks with its DLC label). Unused list slots are never touched. */
static ORBIS_ABI int32_t addon_list(uint32_t service, void *list, uint32_t capacity, uint32_t *hits)
{
    require_initialized();
    (void)service;
    if ((!capacity || !list) && !hits)
        return PARAMETER;
    if (hits)
        *hits = 0;
    return 0;
}

/* OrbisPort (2026-11-13): sceAppContentGetAddcontInfo(serviceLabel, entitlementLabel, info).
 * No add-on is installed, so every label answers "no entitlement" (shadPS4's answer when the
 * label is not in its DLC list). As a generic stub it returned 0 ("found") and left `info`
 * uninitialized: Ghost of Tsushima queries its add-on labels with it at boot. */
static ORBIS_ABI int32_t addon_info(uint32_t service, const char *label, unsigned char *info)
{
    require_initialized();
    if (service > 7 || !label || !info)
        return PARAMETER;
    if (addcont_info_queries++ < ADDON_QUERIES_LOGGED)
        printf("Runtime: AppContent add-on '%.16s' (service %u): not installed\n", label, service);
    return DRM_NO_ENTITLEMENT;
}

/* ---- exports ---- */
ORBIS_EXPORT("g8cM39EUZ6o#libSceSysmodule", libSceSysmodule, module_load, implemented)
ORBIS_EXPORT("fMP5NHUOaMk#libSceSysmodule", libSceSysmodule, module_loaded, implemented)
ORBIS_EXPORT("eR2bZFAAU0Q#libSceSysmodule", libSceSysmodule, module_unload, implemented)
ORBIS_EXPORT("R9lA82OraNs#libSceAppContent", libSceAppContent, content_init, implemented)
ORBIS_EXPORT("99b82IKXpH4#libSceAppContent", libSceAppContent, param_int, implemented)
ORBIS_EXPORT("xnd8BJzAxmk#libSceAppContent", libSceAppContent, addon_list, implemented)
ORBIS_EXPORT("m47juOmH0VE#libSceAppContent", libSceAppContent, addon_info, implemented)
