// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Import stubs: every function nobody implements yet gets a 32-byte thunk
 *     mov r10, <stub index>; mov r11, orbis_stub_common; jmp r11
 * orbis_stub_common shifts the guest's System V arguments by one and tail-calls
 * orbis_stub_called(index, a0..a4), which logs the call and returns 0 (or an offline error code
 * for network services). This is how the loader shows exactly which PS4 functions a game
 * reaches, in order, before it needs them to really work. Data imports get a no-access page;
 * touching one is reported by name. */
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "runtime.h"
#include "common/nid.h"
#include "gpu/orbisgpu.h"
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/syscall.h>
#include <unistd.h>
#endif

/* Stub slots (functions and data imports together). */
#define MAX_STUBS 4096
/* Bytes per thunk slot. */
#define THUNK 32
/* Calls kept for trace_dump_recent. */
#define RECENT 64
/* Size of a data import's no-access trap page. */
#define TRAP_PAGE 4096
/* Exit code when the stub tables cannot be set up. */
#define STUB_EXIT 30

/* The thunk code: mov r10, imm64 (stub index at +2); mov r11, imm64 (orbis_stub_common at +12);
 * jmp r11; int3. Only these 24 bytes are written into a slot. */
static const uint8_t thunk_template[24] = {0x49, 0xBA, 0, 0, 0, 0, 0, 0, 0,    0,    0x49, 0xBB,
                                           0,    0,    0, 0, 0, 0, 0, 0, 0x41, 0xFF, 0xE3, 0xCC};
#define THUNK_INDEX_OFFSET  2
#define THUNK_TARGET_OFFSET 12

/* One unimplemented import. */
typedef struct {
    char nid[12];
    const char *library;
    const char *name;
    int is_data;
    _Atomic uint64_t calls;
    /* First-call order, 0 = never called. */
    _Atomic int order;
    /* Data import: its trap page. */
    uint64_t address;
} Stub;

/* One recent stub call: which stub, its first three arguments and the calling thread. */
typedef struct {
    int index;
    uint64_t a0, a1, a2;
    unsigned long thread;
} Recent;

/* What a stub of an offline service returns: the service's "not initialised / not signed in /
 * not connected" error, so the game takes its offline path instead of reading a 0 as success. */
typedef struct {
    const char *library;
    /* 1: every library whose name starts with `library`; 0: that library only. */
    int prefix;
    uint32_t error;
} OfflineError;

/* Checked in order. */
static const OfflineError offline_errors[] = {
    /* NOT_INITIALIZED / NOT_SIGNED_IN */
    {"libSceNp", 1, 0x80550002},
    {"libSceNetCtl", 1, 0x80550002},
    /* EINACTIVEDISABLED */
    {"libSceNet", 0, 0x804101a3},
    /* BEFORE_INIT */
    {"libSceHttp", 0, 0x80431001},
    /* SSL error */
    {"libSceSsl", 0, 0x8095F007},
    /* sign-in dialog error */
    {"libSceSigninDialog", 0, 0x81350001},
};

/* The stubs, in creation order (a function stub's index is its thunk slot). */
static Stub stubs[MAX_STUBS];
static int stub_count;
/* MAX_STUBS thunk slots, allocated with the first function stub. */
static uint8_t *thunks;
/* Next first-call order number. */
static _Atomic int next_order = 1;
static _Atomic uint64_t total_calls;
/* Ring of the last RECENT calls; recent_pos counts every call. */
static Recent recent[RECENT];
static _Atomic uint64_t recent_pos;
int trace_stop_on_stub;

/* Called by orbis_stub_common with the stub index and the guest's first five arguments: records
 * the call, logs the first one per stub (ORBIS_STUBS=stop: then stops with the trace report) and
 * returns the stub's result. */
ORBIS_ABI uint64_t orbis_stub_called(uint64_t index, uint64_t a0, uint64_t a1, uint64_t a2,
                                     uint64_t a3, uint64_t a4);
/* The common thunk target: shifts the System V arguments by one (rdi..r8 -> rsi..r9), puts the
 * stub index from r10 into rdi and jumps to orbis_stub_called. */
void orbis_stub_common(void);
__asm__(".text\n.globl orbis_stub_common\norbis_stub_common:\n"
        "  mov %r8, %r9\n  mov %rcx, %r8\n  mov %rdx, %rcx\n  mov %rsi, %rdx\n  mov %rdi, %rsi\n"
        "  mov %r10, %rdi\n  jmp orbis_stub_called\n");

/* Host id of the calling thread, for the log. */
static unsigned long thread_id(void)
{
#ifdef _WIN32
    return GetCurrentThreadId();
#else
    return (unsigned long)syscall(SYS_gettid);
#endif
}

/* Prints "STOP: <message>" and ends the process (the stub tables cannot be set up). */
static _Noreturn void stub_fail(const char *message)
{
    fprintf(stderr, "STOP: %s\n", message);
    exit(STUB_EXIT);
}

/* The stub of `nid` (function or data), created on first request with its name from the table. */
static Stub *find(const char *nid, int is_data)
{
    for (int i = 0; i < stub_count; ++i)
        if (stubs[i].is_data == is_data && !strcmp(stubs[i].nid, nid))
            return &stubs[i];
    if (stub_count >= MAX_STUBS)
        stub_fail("too many stubs");
    Stub *s = &stubs[stub_count++];
    memcpy(s->nid, nid, 11);
    s->nid[11] = 0;
    s->is_data = is_data;
    s->name = nid_name(s->nid);
    return s;
}

/* Writes the thunk for stub `index` into its slot. */
static uint8_t *write_thunk(int index)
{
    uint8_t *t = thunks + (size_t)index * THUNK;
    uint64_t stub_index = (uint64_t)index, common = (uint64_t)(uintptr_t)orbis_stub_common;
    memcpy(t, thunk_template, sizeof(thunk_template));
    memcpy(t + THUNK_INDEX_OFFSET, &stub_index, 8);
    memcpy(t + THUNK_TARGET_OFFSET, &common, 8);
    return t;
}

/* The offline error for a stub of `library`, as a sign-extended return value; 0 for other libraries. */
static uint64_t offline_result(const char *library)
{
    if (!library)
        return 0;
    for (size_t i = 0; i < sizeof(offline_errors) / sizeof(*offline_errors); ++i) {
        const OfflineError *e = &offline_errors[i];
        int match = e->prefix ? !strncmp(library, e->library, strlen(e->library))
                              : !strcmp(library, e->library);
        if (match)
            return (uint64_t)(int64_t)(int32_t)e->error;
    }
    return 0;
}

/* Records a call of stub `index` (first three arguments) in the recent-call ring and the total. */
static void record_call(uint64_t index, uint64_t a0, uint64_t a1, uint64_t a2)
{
    uint64_t pos = atomic_fetch_add(&recent_pos, 1) % RECENT;
    recent[pos] = (Recent){(int)index, a0, a1, a2, thread_id()};
    atomic_fetch_add(&total_calls, 1);
}

/* First call of stub `s`: gives it its order number and logs it ("STUB <order> <library> <name>
 * (args) thread <id>"). */
static void log_first_call(Stub *s, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3)
{
    int order = atomic_fetch_add(&next_order, 1);
    atomic_store(&s->order, order);
    printf("STUB %4d  %-22s %-44s (0x%llx, 0x%llx, 0x%llx, 0x%llx)  thread %lu\n", order,
           s->library ? s->library : "?", s->name ? s->name : s->nid, (unsigned long long)a0,
           (unsigned long long)a1, (unsigned long long)a2, (unsigned long long)a3, thread_id());
    fflush(stdout);
}

uint64_t stub_function(const char *nid, const char *library)
{
    if (!thunks) {
        thunks = host_alloc_exec((uint64_t)MAX_STUBS * THUNK);
        if (!thunks)
            stub_fail("cannot allocate stub thunks");
    }
    Stub *s = find(nid, 0);
    s->library = library;
    return (uint64_t)(uintptr_t)write_thunk((int)(s - stubs));
}

uint64_t stub_data(const char *nid, const char *library)
{
    Stub *s = find(nid, 1);
    s->library = library;
    if (!s->address) {
        uint8_t *page = host_reserve_image(TRAP_PAGE);
        if (!page)
            stub_fail("cannot allocate data trap");
        host_protect(page, TRAP_PAGE, 0);
        s->address = (uint64_t)(uintptr_t)page;
    }
    return s->address;
}

const char *stub_data_owner(uint64_t address)
{
    static char text[160];
    for (int i = 0; i < stub_count; ++i) {
        if (!stubs[i].is_data || address < stubs[i].address ||
            address >= stubs[i].address + TRAP_PAGE)
            continue;
        snprintf(text, sizeof(text), "%s (%s, %s)", stubs[i].name ? stubs[i].name : "?",
                 stubs[i].nid, stubs[i].library ? stubs[i].library : "?");
        return text;
    }
    return NULL;
}

void stubs_finish(void)
{
    if (thunks)
        host_protect(thunks, (uint64_t)MAX_STUBS * THUNK, 5);
}

ORBIS_ABI uint64_t orbis_stub_called(uint64_t index, uint64_t a0, uint64_t a1, uint64_t a2,
                                     uint64_t a3, uint64_t a4)
{
    Stub *s = &stubs[index];
    (void)a4;
    record_call(index, a0, a1, a2);
    if (atomic_fetch_add(&s->calls, 1) == 0) {
        log_first_call(s, a0, a1, a2, a3);
        if (trace_stop_on_stub) {
            trace_report("stopped at the first unimplemented function (ORBIS_STUBS=stop)");
            exit(2);
        }
    }
    return offline_result(s->library);
}

void trace_dump_recent(void)
{
    uint64_t end = atomic_load(&recent_pos);
    uint64_t start = end > RECENT ? end - RECENT : 0;
    if (start + 16 < end)
        start = end - 16;
    printf("Last stub calls (oldest first):\n");
    for (uint64_t i = start; i < end; ++i) {
        const Recent *r = &recent[i % RECENT];
        const Stub *s = &stubs[r->index];
        printf("  %-44s (0x%llx, 0x%llx, 0x%llx) thread %lu\n", s->name ? s->name : s->nid,
               (unsigned long long)r->a0, (unsigned long long)r->a1, (unsigned long long)r->a2,
               r->thread);
    }
}

/* qsort order: by first call; never-called stubs last. */
static int by_order(const void *a, const void *b)
{
    int x = atomic_load(&((const Stub *)a)->order), y = atomic_load(&((const Stub *)b)->order);
    if (!x || !y)
        return (x == 0) - (y == 0);
    return x - y;
}

/* "Unimplemented imports: ..." and one line per called stub of `sorted` (in first-call order). */
static void print_stub_table(const Stub *sorted)
{
    int called = 0, functions = 0;
    for (int i = 0; i < stub_count; ++i) {
        if (!sorted[i].is_data)
            functions++;
        if (atomic_load(&sorted[i].calls))
            called++;
    }
    printf("Unimplemented imports: %d functions, %d data; %d reached, %llu stub calls in total\n",
           functions, stub_count - functions, called,
           (unsigned long long)atomic_load(&total_calls));
    for (int i = 0; i < stub_count; ++i) {
        if (!atomic_load(&sorted[i].calls))
            break;
        printf("  %4d  %8llu  %-22s %s\n", atomic_load(&sorted[i].order),
               (unsigned long long)atomic_load(&sorted[i].calls),
               sorted[i].library ? sorted[i].library : "?",
               sorted[i].name ? sorted[i].name : sorted[i].nid);
    }
}

void trace_report(const char *why)
{
    static _Atomic int reported;
    if (atomic_fetch_add(&reported, 1))
        return;
    orbisgpu_label_gating_dump_context(0, 0);
    Stub *sorted = malloc(sizeof(Stub) * (size_t)(stub_count ? stub_count : 1));
    memcpy(sorted, stubs, sizeof(Stub) * (size_t)stub_count);
    qsort(sorted, (size_t)stub_count, sizeof(Stub), by_order);
    profiler_dump();
    printf("\n==== OrbisPort trace: %s ====\n", why);
    file_report();
    print_stub_table(sorted);
    fflush(stdout);
    free(sorted);
}
