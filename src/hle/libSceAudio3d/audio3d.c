// SPDX-FileCopyrightText: 2024 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* libSceAudio3d implementation for OrbisPort.
 * Ported / adapted from shadPS4 (src/core/libraries/audio3d/audio3d.cpp).
 * 3D audio graph management: ports and their reserved objects are tracked; nothing is mixed or
 * played (pushes and outputs are accepted).
 */
#include "common/orbis_export.h"
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

ORBIS_ORIGIN("adapted:shadps4")

#define ORBIS_OK                              0
#define ORBIS_AUDIO3D_ERROR_INVALID_PORT      ((int32_t)0x80290001)
#define ORBIS_AUDIO3D_ERROR_INVALID_OBJECT    ((int32_t)0x80290002)
#define ORBIS_AUDIO3D_ERROR_INVALID_PARAMETER ((int32_t)0x80290003)
#define ORBIS_AUDIO3D_ERROR_OUT_OF_RESOURCES  ((int32_t)0x80290004)
#define ORBIS_AUDIO3D_ERROR_NOT_READY         ((int32_t)0x80290005)
#define ORBIS_AUDIO3D_ERROR_NOT_SUPPORTED     ((int32_t)0x80290006)

#define MAX_AUDIO3D_PORTS   16
#define MAX_AUDIO3D_OBJECTS 512
/* The AudioOut handle sceAudio3dAudioOutOpen returns: Audio3d port type 21. */
#define AUDIO3D_AUDIOOUT_HANDLE (0x20000000 | 21)
/* Port attributes supported: PCM, GAIN, RESET_STATE. */
#define SUPPORTED_ATTRIBUTES 3

/* SceAudio3dOpenParameters. */
typedef struct {
    uint32_t size_this;
    uint32_t granularity;
    uint32_t rate;
    uint32_t max_objects;
    uint32_t queue_depth;
    uint32_t buffer_mode;
    uint32_t _pad;
    uint32_t num_beds;
} Audio3dOpenParameters;

/* An object slot of a port. */
typedef struct {
    int used;
    int reserved;
} Audio3dObject;

/* An open port and its objects. */
typedef struct {
    int used;
    Audio3dOpenParameters params;
    Audio3dObject objects[MAX_AUDIO3D_OBJECTS];
} Audio3dPort;

/* SceAudio3dAttribute. */
typedef struct {
    uint32_t attribute_id;
    uint32_t value_size;
    void *value;
} Audio3dAttribute;

/* SceAudio3dOutputParam. */
typedef struct {
    int32_t handle;
    const void *ptr;
} Audio3dOutputParam;

static pthread_mutex_t a3d_mutex = PTHREAD_MUTEX_INITIALIZER;
static int a3d_initialized = 0;
static Audio3dPort a3d_ports[MAX_AUDIO3D_PORTS];

/* Locks the ports when `port_id` is an open port: 0 (lock held), or INVALID_PORT (not held). */
static int32_t lock_port(int32_t port_id)
{
    if (port_id < 0 || port_id >= MAX_AUDIO3D_PORTS)
        return ORBIS_AUDIO3D_ERROR_INVALID_PORT;
    pthread_mutex_lock(&a3d_mutex);
    if (a3d_ports[port_id].used)
        return ORBIS_OK;
    pthread_mutex_unlock(&a3d_mutex);
    return ORBIS_AUDIO3D_ERROR_INVALID_PORT;
}

/* OK when `port_id` is an open port, else INVALID_PORT. */
static int32_t port_check(int32_t port_id)
{
    const int32_t e = lock_port(port_id);
    if (e)
        return e;
    pthread_mutex_unlock(&a3d_mutex);
    return ORBIS_OK;
}

/* sceAudio3dInitialize: once (NOT_READY when already initialized); all ports closed. */
static ORBIS_ABI int32_t a3d_initialize(int64_t reserved)
{
    if (reserved != 0)
        return ORBIS_AUDIO3D_ERROR_INVALID_PARAMETER;
    pthread_mutex_lock(&a3d_mutex);
    if (a3d_initialized) {
        pthread_mutex_unlock(&a3d_mutex);
        return ORBIS_AUDIO3D_ERROR_NOT_READY;
    }
    memset(a3d_ports, 0, sizeof(a3d_ports));
    a3d_initialized = 1;
    pthread_mutex_unlock(&a3d_mutex);
    printf("Runtime: libSceAudio3d initialized\n");
    return ORBIS_OK;
}

/* sceAudio3dTerminate: closes every port (nothing to do when not initialized). */
static ORBIS_ABI int32_t a3d_terminate(void)
{
    pthread_mutex_lock(&a3d_mutex);
    if (!a3d_initialized) {
        pthread_mutex_unlock(&a3d_mutex);
        return ORBIS_OK;
    }
    memset(a3d_ports, 0, sizeof(a3d_ports));
    a3d_initialized = 0;
    pthread_mutex_unlock(&a3d_mutex);
    return ORBIS_OK;
}

/* sceAudio3dPortOpen: the first free port with the given parameters (*port_id -1 on failure). */
static ORBIS_ABI int32_t a3d_port_open(int32_t user_id, const Audio3dOpenParameters *params,
                                       int32_t *port_id)
{
    (void)user_id;
    if (!params || !port_id)
        return ORBIS_AUDIO3D_ERROR_INVALID_PARAMETER;
    *port_id = -1;
    pthread_mutex_lock(&a3d_mutex);
    if (!a3d_initialized) {
        pthread_mutex_unlock(&a3d_mutex);
        return ORBIS_AUDIO3D_ERROR_NOT_READY;
    }
    int slot = -1;
    for (int i = 0; i < MAX_AUDIO3D_PORTS; ++i) {
        if (!a3d_ports[i].used) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        pthread_mutex_unlock(&a3d_mutex);
        return ORBIS_AUDIO3D_ERROR_OUT_OF_RESOURCES;
    }
    memset(&a3d_ports[slot], 0, sizeof(Audio3dPort));
    a3d_ports[slot].used = 1;
    a3d_ports[slot].params = *params;
    *port_id = slot;
    pthread_mutex_unlock(&a3d_mutex);
    return ORBIS_OK;
}

/* sceAudio3dPortClose. */
static ORBIS_ABI int32_t a3d_port_close(int32_t port_id)
{
    const int32_t e = lock_port(port_id);
    if (e)
        return e;
    a3d_ports[port_id].used = 0;
    pthread_mutex_unlock(&a3d_mutex);
    return ORBIS_OK;
}

/* sceAudio3dPortAdvance: accepted on an open port. */
static ORBIS_ABI int32_t a3d_port_advance(int32_t port_id)
{
    return port_check(port_id);
}

/* sceAudio3dPortPush: accepted on an open port. */
static ORBIS_ABI int32_t a3d_port_push(int32_t port_id, int32_t blocking)
{
    (void)blocking;
    return port_check(port_id);
}

/* sceAudio3dPortSetAttribute: accepted on an open port. */
static ORBIS_ABI int32_t a3d_port_set_attribute(int32_t port_id, uint32_t attribute_id,
                                                void *attribute, uint64_t size)
{
    (void)attribute_id;
    (void)attribute;
    (void)size;
    return port_check(port_id);
}

/* sceAudio3dPortGetAttributesSupported: PCM (0), GAIN (1), RESET_STATE (2), as many as `caps` holds
 * (*num_caps in, the number written out; without `caps` the count). */
static ORBIS_ABI int32_t a3d_port_get_attributes_supported(int32_t port_id, uint32_t *caps,
                                                           uint32_t *num_caps)
{
    if (!num_caps)
        return ORBIS_AUDIO3D_ERROR_INVALID_PARAMETER;
    const int32_t e = port_check(port_id);
    if (e)
        return e;
    if (!caps) {
        *num_caps = SUPPORTED_ATTRIBUTES;
        return ORBIS_OK;
    }
    const uint32_t to_write = *num_caps;
    for (uint32_t i = 0; i < SUPPORTED_ATTRIBUTES && i < to_write; ++i)
        caps[i] = i;
    *num_caps = to_write < SUPPORTED_ATTRIBUTES ? to_write : SUPPORTED_ATTRIBUTES;
    return ORBIS_OK;
}

/* sceAudio3dObjectReserve: the first free object of an open port (*object_id -1 on failure). */
static ORBIS_ABI int32_t a3d_object_reserve(int32_t port_id, int32_t *object_id)
{
    if (!object_id)
        return ORBIS_AUDIO3D_ERROR_INVALID_PARAMETER;
    *object_id = -1;
    const int32_t e = lock_port(port_id);
    if (e)
        return e;
    int id = -1;
    for (int i = 0; i < MAX_AUDIO3D_OBJECTS; ++i) {
        if (!a3d_ports[port_id].objects[i].used) {
            id = i;
            break;
        }
    }
    if (id < 0) {
        pthread_mutex_unlock(&a3d_mutex);
        return ORBIS_AUDIO3D_ERROR_OUT_OF_RESOURCES;
    }
    a3d_ports[port_id].objects[id].used = 1;
    a3d_ports[port_id].objects[id].reserved = 1;
    *object_id = id;
    pthread_mutex_unlock(&a3d_mutex);
    return ORBIS_OK;
}

/* sceAudio3dObjectUnreserve. */
static ORBIS_ABI int32_t a3d_object_unreserve(int32_t port_id, int32_t object_id)
{
    if (port_id < 0 || port_id >= MAX_AUDIO3D_PORTS)
        return ORBIS_AUDIO3D_ERROR_INVALID_PORT;
    if (object_id < 0 || object_id >= MAX_AUDIO3D_OBJECTS)
        return ORBIS_AUDIO3D_ERROR_INVALID_OBJECT;
    const int32_t e = lock_port(port_id);
    if (e)
        return e;
    if (!a3d_ports[port_id].objects[object_id].used) {
        pthread_mutex_unlock(&a3d_mutex);
        return ORBIS_AUDIO3D_ERROR_INVALID_OBJECT;
    }
    a3d_ports[port_id].objects[object_id].used = 0;
    a3d_ports[port_id].objects[object_id].reserved = 0;
    pthread_mutex_unlock(&a3d_mutex);
    return ORBIS_OK;
}

/* sceAudio3dObjectSetAttributes: accepted on an open port. */
static ORBIS_ABI int32_t a3d_object_set_attributes(int32_t port_id, int32_t object_id,
                                                   uint64_t num_attributes,
                                                   const Audio3dAttribute *attrs)
{
    if (port_id < 0 || port_id >= MAX_AUDIO3D_PORTS)
        return ORBIS_AUDIO3D_ERROR_INVALID_PORT;
    if (object_id < 0 || object_id >= MAX_AUDIO3D_OBJECTS)
        return ORBIS_AUDIO3D_ERROR_INVALID_OBJECT;
    if (!attrs || !num_attributes)
        return ORBIS_AUDIO3D_ERROR_INVALID_PARAMETER;
    return port_check(port_id);
}

/* sceAudio3dAudioOutOpen: the Audio3d AudioOut handle for an open port (nothing is opened). */
static ORBIS_ABI int32_t a3d_audioout_open(int32_t port_id, int32_t user_id, int32_t type,
                                           int32_t index, uint32_t len, uint32_t freq,
                                           uint64_t param)
{
    (void)user_id;
    (void)type;
    (void)index;
    (void)len;
    (void)freq;
    (void)param;
    const int32_t e = port_check(port_id);
    return e ? e : AUDIO3D_AUDIOOUT_HANDLE;
}

/* sceAudio3dAudioOutClose: accepted. */
static ORBIS_ABI int32_t a3d_audioout_close(int32_t handle)
{
    (void)handle;
    return ORBIS_OK;
}

/* sceAudio3dAudioOutOutputs: accepted (nothing is played). */
static ORBIS_ABI int32_t a3d_audioout_outputs(Audio3dOutputParam *param, uint32_t num)
{
    if (!param || !num)
        return ORBIS_AUDIO3D_ERROR_INVALID_PARAMETER;
    return ORBIS_OK;
}

/* Exports */
ORBIS_EXPORT("sceAudio3dInitialize", libSceAudio3d, a3d_initialize, implemented)
ORBIS_EXPORT("sceAudio3dTerminate", libSceAudio3d, a3d_terminate, implemented)
ORBIS_EXPORT("sceAudio3dPortOpen", libSceAudio3d, a3d_port_open, implemented)
ORBIS_EXPORT("sceAudio3dPortClose", libSceAudio3d, a3d_port_close, implemented)
ORBIS_EXPORT("sceAudio3dPortAdvance", libSceAudio3d, a3d_port_advance, implemented)
ORBIS_EXPORT("sceAudio3dPortPush", libSceAudio3d, a3d_port_push, implemented)
ORBIS_EXPORT("sceAudio3dPortSetAttribute", libSceAudio3d, a3d_port_set_attribute, implemented)
ORBIS_EXPORT("sceAudio3dPortGetAttributesSupported", libSceAudio3d,
             a3d_port_get_attributes_supported, implemented)
ORBIS_EXPORT("sceAudio3dObjectReserve", libSceAudio3d, a3d_object_reserve, implemented)
ORBIS_EXPORT("sceAudio3dObjectUnreserve", libSceAudio3d, a3d_object_unreserve, implemented)
ORBIS_EXPORT("sceAudio3dObjectSetAttributes", libSceAudio3d, a3d_object_set_attributes, implemented)
ORBIS_EXPORT("sceAudio3dAudioOutOpen", libSceAudio3d, a3d_audioout_open, implemented)
ORBIS_EXPORT("sceAudio3dAudioOutClose", libSceAudio3d, a3d_audioout_close, implemented)
ORBIS_EXPORT("sceAudio3dAudioOutOutputs", libSceAudio3d, a3d_audioout_outputs, implemented)
