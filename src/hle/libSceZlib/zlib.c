// SPDX-FileCopyrightText: 2024 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* libSceZlib: asynchronous zlib decompression services. Requests are decompressed at once on the
 * calling thread; their ids then wait in a done queue, and their results in a table by id.
 * Semantics ported from shadPS4 src/core/libraries/zlib/zlib.cpp. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <zlib.h>
#include "common/orbis_export.h"
#include "runtime/runtime.h"

ORBIS_ORIGIN("ported:shadPS4")

#define ORBIS_ZLIB_ERROR_NOT_FOUND           ((int32_t)0x81120002)
#define ORBIS_ZLIB_ERROR_INVALID             ((int32_t)0x81120016)
#define ORBIS_ZLIB_ERROR_NOSPACE             ((int32_t)0x8112001C)
#define ORBIS_ZLIB_ERROR_TIMEDOUT            ((int32_t)0x81120027)
#define ORBIS_ZLIB_ERROR_NOT_INITIALIZED     ((int32_t)0x81120032)
#define ORBIS_ZLIB_ERROR_ALREADY_INITIALIZED ((int32_t)0x81120033)
#define ORBIS_ZLIB_ERROR_FATAL               ((int32_t)0x811200FF)

/* Requests remembered (results by id modulo this; done queue capacity). */
#define MAX_RESULTS 1024

/* The result of one request. */
typedef struct {
    uint64_t request_id;
    uint32_t length;
    int32_t status;
    int used;
} ResultEntry;

static SRWLOCK zlib_lock = SRWLOCK_INIT;
/* Signalled when a request id enters the done queue (or the library is finalized). */
static CONDITION_VARIABLE done_cv = CONDITION_VARIABLE_INIT;
static int initialized;
static uint64_t next_req_id = 1;
/* Ids of finished requests not yet taken by sceZlibWaitForDone (a ring). */
static uint64_t done_queue[MAX_RESULTS];
static int done_head, done_tail, done_count;
static ResultEntry results[MAX_RESULTS];

/* Takes the lock when the library is initialized: 0, or NOT_INITIALIZED with the lock released. */
static int32_t lock_initialized(void)
{
    AcquireSRWLockExclusive(&zlib_lock);
    if (initialized)
        return 0;
    ReleaseSRWLockExclusive(&zlib_lock);
    return ORBIS_ZLIB_ERROR_NOT_INITIALIZED;
}

/* sceZlibInitialize: the work buffer is not needed; the queues start empty. */
static ORBIS_ABI int32_t sce_zlib_initialize(const void *buffer, uint32_t length)
{
    (void)buffer;
    (void)length;
    AcquireSRWLockExclusive(&zlib_lock);
    if (initialized) {
        ReleaseSRWLockExclusive(&zlib_lock);
        return ORBIS_ZLIB_ERROR_ALREADY_INITIALIZED;
    }
    initialized = 1;
    done_head = done_tail = done_count = 0;
    next_req_id = 1;
    memset(results, 0, sizeof(results));
    ReleaseSRWLockExclusive(&zlib_lock);
    printf("Zlib: initialized\n");
    return 0;
}
ORBIS_EXPORT("sceZlibInitialize", libSceZlib, sce_zlib_initialize, implemented)

/* sceZlibFinalize: waiters wake and fail. */
static ORBIS_ABI int32_t sce_zlib_finalize(void)
{
    const int32_t e = lock_initialized();
    if (e)
        return e;
    initialized = 0;
    done_head = done_tail = done_count = 0;
    WakeAllConditionVariable(&done_cv);
    ReleaseSRWLockExclusive(&zlib_lock);
    return 0;
}
ORBIS_EXPORT("sceZlibFinalize", libSceZlib, sce_zlib_finalize, implemented)

/* The request status of a zlib result: 0, NOSPACE when the output did not fit, else FATAL. */
static int32_t status_of(int zr)
{
    if (zr == Z_OK)
        return 0;
    return zr == Z_BUF_ERROR ? ORBIS_ZLIB_ERROR_NOSPACE : ORBIS_ZLIB_ERROR_FATAL;
}

/* Records a finished request: its result, and its id in the done queue (dropped when full; the
 * result stays). Caller holds the lock. */
static void finish_request(uint64_t req, uint32_t length, int32_t status)
{
    const int slot = (int)(req % MAX_RESULTS);
    results[slot].request_id = req;
    results[slot].length = length;
    results[slot].status = status;
    results[slot].used = 1;
    if (done_count < MAX_RESULTS) {
        done_queue[done_tail] = req;
        done_tail = (done_tail + 1) % MAX_RESULTS;
        done_count++;
        WakeConditionVariable(&done_cv);
    }
}

/* sceZlibInflate: decompresses at once; the request id into *request_id. */
static ORBIS_ABI int32_t sce_zlib_inflate(const void *src, uint32_t src_len, void *dst,
                                          uint32_t dst_len, uint64_t *request_id)
{
    if (!src || !src_len || !dst || !dst_len || !request_id)
        return ORBIS_ZLIB_ERROR_INVALID;
    const int32_t e = lock_initialized();
    if (e)
        return e;
    uint64_t req = next_req_id++;
    *request_id = req;
    uLongf dest_len = dst_len;
    int zr = uncompress((Bytef *)dst, &dest_len, (const Bytef *)src, (uLong)src_len);
    finish_request(req, (uint32_t)dest_len, status_of(zr));
    ReleaseSRWLockExclusive(&zlib_lock);
    return 0;
}
ORBIS_EXPORT("sceZlibInflate", libSceZlib, sce_zlib_inflate, implemented)

/* sceZlibWaitForDone: the next finished request id, waiting up to *timeout_ms (NULL: forever; 0:
 * once). TIMEDOUT when none came; NOT_INITIALIZED when finalized meanwhile. */
static ORBIS_ABI int32_t sce_zlib_wait_for_done(uint64_t *request_id, const uint32_t *timeout_ms)
{
    if (!request_id)
        return ORBIS_ZLIB_ERROR_INVALID;
    const int32_t e = lock_initialized();
    if (e)
        return e;
    DWORD ms = timeout_ms ? *timeout_ms : INFINITE;
    while (initialized && done_count == 0) {
        if (!SleepConditionVariableSRW(&done_cv, &zlib_lock, ms, 0)) {
            ReleaseSRWLockExclusive(&zlib_lock);
            return ORBIS_ZLIB_ERROR_TIMEDOUT;
        }
        if (timeout_ms && *timeout_ms == 0)
            break;
    }
    if (!initialized) {
        ReleaseSRWLockExclusive(&zlib_lock);
        return ORBIS_ZLIB_ERROR_NOT_INITIALIZED;
    }
    if (done_count == 0) {
        ReleaseSRWLockExclusive(&zlib_lock);
        return ORBIS_ZLIB_ERROR_TIMEDOUT;
    }
    *request_id = done_queue[done_head];
    done_head = (done_head + 1) % MAX_RESULTS;
    done_count--;
    ReleaseSRWLockExclusive(&zlib_lock);
    return 0;
}
ORBIS_EXPORT("sceZlibWaitForDone", libSceZlib, sce_zlib_wait_for_done, implemented)

/* sceZlibGetResult: a finished request's output length and status, once (NOT_FOUND after). */
static ORBIS_ABI int32_t sce_zlib_get_result(uint64_t request_id, uint32_t *dst_length,
                                             int32_t *status)
{
    if (!dst_length || !status)
        return ORBIS_ZLIB_ERROR_INVALID;
    const int32_t e = lock_initialized();
    if (e)
        return e;
    int slot = (int)(request_id % MAX_RESULTS);
    if (!results[slot].used || results[slot].request_id != request_id) {
        ReleaseSRWLockExclusive(&zlib_lock);
        return ORBIS_ZLIB_ERROR_NOT_FOUND;
    }
    *dst_length = results[slot].length;
    *status = results[slot].status;
    results[slot].used = 0;
    ReleaseSRWLockExclusive(&zlib_lock);
    return 0;
}
ORBIS_EXPORT("sceZlibGetResult", libSceZlib, sce_zlib_get_result, implemented)
