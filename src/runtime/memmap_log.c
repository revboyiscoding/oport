// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Memory map log (ORBIS_MEMMAP_LOG, see memmap_log.h). Part A: every guest memory-management call
 * (level 2: memmap_<time>.tsv). Part B: the live mappings those calls leave, each a record with the
 * CPU faults and GPU uses it saw, dumped every ORBIS_MEMMAP_DUMP_S seconds (default 30) and at exit to
 * memusage_<time>.tsv (and memusage_latest.tsv) plus a summary by access signature and by class and
 * lifetime (memusage_<time>_signatures.tsv), in logs\<title>\. */
#include "memmap_log.h"
#include "debug_util.h"
#include "runtime.h"
#include <direct.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#endif

/* Records kept over the run (a remapped range gets new ones). */
#define MAX_RECORDS 262144
/* Live mappings indexed. */
#define MAX_LIVE 65536
/* Mappings each thread remembers for GPU notes (lock-free hits). */
#define GPU_CACHE_SIZE 8
/* Access signatures: cpu_r | cpu_w << 1 | gpu_b << 2 | gpu_t << 3 | label << 4. */
#define SIGNATURES 32
/* Record classes, and lifetime buckets (<1 ms, <10 ms, <100 ms, <1 s, <10 s, >=10 s). */
#define CLASSES          8
#define LIFETIME_BUCKETS 6
/* Buffer of each TSV file. */
#define TSV_BUFFER (64 * 1024)
/* No allocation index. */
#define NO_RECORD ((uint32_t)-1)

/* What a GPU note says about a range. */
enum {
    GPU_BUFFER,
    GPU_TEXTURE,
    GPU_RT,
    GPU_LABEL,
    GPU_KINDS
};

/* How a mapping was used (see classify_record). */
enum {
    CLASS_UNTOUCHED,
    CLASS_VRAM_TEX,
    CLASS_VRAM_BUF,
    CLASS_UPLOAD,
    CLASS_READBACK,
    CLASS_LABEL,
    CLASS_RAM_ONLY,
    CLASS_MIXED
};
static const char *const k_class_names[CLASSES] = {"untouched", "vram_tex", "vram_buf", "upload",
                                                   "readback",  "label",    "ram_only", "mixed"};

/* What a successful memory call does to the live mappings. */
typedef enum {
    CALL_OTHER,
    CALL_MAP,
    CALL_UNMAP,
    CALL_PROTECT,
    CALL_TYPE_PROTECT
} CallEffect;

/* The memory calls that change the live mappings. */
static const struct {
    const char *function;
    CallEffect effect;
} call_effects[] = {
    {"sceKernelMapDirectMemory", CALL_MAP},
    {"sceKernelMapFlexibleMemory", CALL_MAP},
    {"sceKernelMapNamedFlexibleMemory", CALL_MAP},
    {"mmap", CALL_MAP},
    {"sceKernelMemoryPoolCommit", CALL_MAP},
    {"sceKernelBatchMap_map_direct", CALL_MAP},
    {"sceKernelBatchMap_map_flexible", CALL_MAP},
    {"munmap", CALL_UNMAP},
    {"sceKernelMunmap", CALL_UNMAP},
    {"sceKernelReleaseFlexibleMemory", CALL_UNMAP},
    {"sceKernelBatchMap_unmap", CALL_UNMAP},
    {"sceKernelMemoryPoolDecommit", CALL_UNMAP},
    {"sceKernelMprotect", CALL_PROTECT},
    {"sceKernelBatchMap_protect", CALL_PROTECT},
    {"sceKernelMtypeprotect", CALL_TYPE_PROTECT},
    {"sceKernelBatchMap_type_protect", CALL_TYPE_PROTECT},
};

/* One mapping (or the piece of one left by an unmap or protection change). */
typedef struct {
    uint64_t addr;
    uint64_t length;
    uint32_t mem_type;
    uint32_t prot;
    /* Allocating code: eboot offset, or the absolute pc when is_nonmain. */
    uint64_t caller;
    uint32_t is_nonmain;
    uint64_t start_ms;
    /* 0 = still live. */
    uint64_t end_ms;
    volatile LONG cpu_read_faults;
    volatile LONG cpu_write_faults;
    /* GPU uses: once per kind, then once per coarse frame (16 ms) it is used in. */
    volatile LONG gpu_buffer;
    volatile LONG gpu_texture;
    volatile LONG gpu_rt;
    volatile LONG gpu_label;
    /* Bit per GPU kind seen at least once. */
    volatile uint32_t gpu_flags;
    /* Coarse frame when each GPU counter was last incremented. */
    volatile uint32_t last_frame[GPU_KINDS];
    /* 1 = marked GPU-owned (cleared by a CPU fault). */
    volatile LONG gpu_owned;
} MemRecord;

/* A mapping a thread recently noted a GPU use in. */
typedef struct {
    uint64_t start;
    uint64_t end;
    uint32_t record_idx;
} GpuCacheEntry;

/* The fields a split keeps from the record it splits. */
typedef struct {
    uint64_t caller;
    uint32_t is_nonmain, mem_type, prot;
} RecordOrigin;

/* Totals of the signatures report. */
typedef struct {
    struct {
        uint64_t live, live_bytes, ended, ended_bytes;
    } buckets[SIGNATURES];
    uint64_t lt_live[CLASSES][LIFETIME_BUCKETS], lt_ended[CLASSES][LIFETIME_BUCKETS];
    uint64_t cls_live[CLASSES], cls_ended[CLASSES];
} SignatureTotals;

/* ORBIS_MEMMAP_LOG level (-1 until read). */
static int s_enabled = -1;
static int s_initialized = 0;
static uint64_t s_start_time_ms = 0;
/* Part A TSV (level 2). */
static FILE *s_memmap_file = NULL;
/* logs\<title> */
static char s_log_dir[MAX_PATH] = {0};
/* Every record of the run, in creation order. */
static MemRecord *s_records = NULL;
static size_t s_record_count = 0;
/* The live records' indices, sorted by address (they do not overlap). */
static uint32_t *s_live = NULL;
static size_t s_live_count = 0;
/* Copy of the records a dump writes from, outside the lock. */
static MemRecord *s_dump_snapshot = NULL;
/* Set by a fatal fault: a dump must not wait for the mapping lock. */
static volatile LONG s_in_handler = 0;
#ifdef _WIN32
/* The Part A file. */
static SRWLOCK s_memmap_lock = SRWLOCK_INIT;
/* The records and the live index. */
static SRWLOCK s_mapping_lock = SRWLOCK_INIT;
static HANDLE s_worker_thread = NULL;
#endif
static _Thread_local GpuCacheEntry tl_gpu_cache[GPU_CACHE_SIZE];
static _Thread_local uint32_t tl_gpu_cache_hand = 0;
/* Nesting of guarded memory calls on this thread, and the guest code that made the outermost one. */
static _Thread_local int tl_mem_depth = 0;
static _Thread_local uint64_t tl_guest_caller = 0;
/* Set while this thread logs (a memory call made by the log itself is not logged). */
static _Thread_local int tl_in_log = 0;

/* Milliseconds of a monotonic clock. */
static uint64_t get_current_time_ms(void)
{
#ifdef _WIN32
    return GetTickCount64();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000 + (uint64_t)ts.tv_nsec / 1000000;
#endif
}

/* The calling thread's name (its id when unnamed). */
static void get_thread_name_str(char *out, size_t size)
{
#ifdef _WIN32
    debug_current_thread_name(out, size);
#else
    static __thread char tl_name[32] = {0};
    if (!tl_name[0])
        snprintf(tl_name, sizeof(tl_name), "%lu", (unsigned long)pthread_self());
    snprintf(out, size, "%s", tl_name);
#endif
}

/* Creates `path` and every folder above it. */
static void ensure_dir(const char *path)
{
    char temp[MAX_PATH];
    snprintf(temp, sizeof(temp), "%s", path);
    for (char *p = temp + 1; *p; ++p) {
        if (*p == '/' || *p == '\\') {
            char c = *p;
            *p = '\0';
            _mkdir(temp);
            *p = c;
        }
    }
    _mkdir(temp);
}

/* "yyyymmdd_hhmmss" of the local time. */
static void local_timestamp(char *out, size_t size)
{
    SYSTEMTIME st;
    GetLocalTime(&st);
    snprintf(out, size, "%04d%02d%02d_%02d%02d%02d", st.wYear, st.wMonth, st.wDay, st.wHour,
             st.wMinute, st.wSecond);
}

/* The allocating code of a call: its eboot offset ("0x..."), or "nonmain+0x<pc>" outside the eboot;
 * the value and kind kept in the record. */
static void format_caller_str(uint64_t caller_pc, char *out, size_t size, uint64_t *out_caller_val,
                              uint32_t *out_is_nonmain)
{
    uint64_t eboot_base = orbis_eboot_base();
    uint64_t eboot_sz = orbis_eboot_size();
    if (eboot_base != 0 && caller_pc >= eboot_base && caller_pc < eboot_base + eboot_sz) {
        uint64_t offset = caller_pc - eboot_base;
        snprintf(out, size, "0x%llx", (unsigned long long)offset);
        *out_caller_val = offset;
        *out_is_nonmain = 0;
    } else {
        snprintf(out, size, "nonmain+0x%llx", (unsigned long long)caller_pc);
        *out_caller_val = caller_pc;
        *out_is_nonmain = 1;
    }
}

#ifdef _WIN32
/* Flushes the Part A file every second and dumps the usage every ORBIS_MEMMAP_DUMP_S seconds. */
static DWORD WINAPI memmap_worker(LPVOID unused)
{
    (void)unused;
    const char *dump_env = getenv("ORBIS_MEMMAP_DUMP_S");
    int dump_interval_s = dump_env ? atoi(dump_env) : 30;
    if (dump_interval_s <= 0)
        dump_interval_s = 30;
    uint64_t dump_interval_ms = (uint64_t)dump_interval_s * 1000;
    uint64_t last_dump_time = get_current_time_ms();
    for (;;) {
        Sleep(1000);
        memmap_log_flush();
        uint64_t now = get_current_time_ms();
        if (now - last_dump_time >= dump_interval_ms) {
            last_dump_time = now;
            memmap_usage_dump();
        }
    }
    return 0;
}
#endif

/* atexit: the last flush and dump, and the Part A file closed. */
static void memmap_log_exit(void)
{
    memmap_log_flush();
    memmap_usage_dump();
    if (s_memmap_file) {
        fclose(s_memmap_file);
        s_memmap_file = NULL;
    }
}

int memmap_log_is_enabled(void)
{
    if (s_enabled >= 0)
        return s_enabled;
    const char *env = getenv("ORBIS_MEMMAP_LOG");
    if (!env || !env[0]) {
        s_enabled = 0;
    } else {
        s_enabled = atoi(env);
        if (s_enabled <= 0)
            s_enabled = 0;
    }
    return s_enabled;
}

/* The append-only records, the sorted live index and the dump snapshot. */
static void allocate_tables(void)
{
#ifdef _WIN32
    s_records = (MemRecord *)VirtualAlloc(NULL, MAX_RECORDS * sizeof(MemRecord),
                                          MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    s_live = (uint32_t *)VirtualAlloc(NULL, MAX_LIVE * sizeof(uint32_t), MEM_COMMIT | MEM_RESERVE,
                                      PAGE_READWRITE);
    s_dump_snapshot = (MemRecord *)VirtualAlloc(NULL, MAX_RECORDS * sizeof(MemRecord),
                                                MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
    s_records = (MemRecord *)calloc(MAX_RECORDS, sizeof(MemRecord));
    s_live = (uint32_t *)calloc(MAX_LIVE, sizeof(uint32_t));
    s_dump_snapshot = (MemRecord *)calloc(MAX_RECORDS, sizeof(MemRecord));
#endif
}

/* The game's folder under logs\: its title id; Days Gone (CUSA08966), an unknown title or none:
 * "daysgone". */
static void game_dir_name(char *out, size_t size)
{
    const char *title_id = orbis_title_id();
    if (title_id && title_id[0] && strcmp(title_id, "UNKNOWN") != 0 &&
        strcmp(title_id, "CUSA08966") != 0)
        snprintf(out, size, "%s", title_id);
    else
        snprintf(out, size, "daysgone");
}

/* The folder that holds logs\: the current folder when it has one, else the exe's folder, or one
 * or two levels up when logs\ is there (old layout out-a1\..\logs; since 2026-11-15
 * build\out-a1\..\..\logs). */
static void find_base_dir(char *base_dir, size_t size)
{
#ifdef _WIN32
    DWORD attr = GetFileAttributesA("logs");
    if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY)) {
        snprintf(base_dir, size, ".");
        return;
    }
    GetModuleFileNameA(NULL, base_dir, (DWORD)size);
    char *slash = strrchr(base_dir, '\\');
    if (!slash)
        return;
    *slash = 0;
    char parent_logs[MAX_PATH];
    for (int up = 1; up <= 2; ++up) {
        snprintf(parent_logs, sizeof(parent_logs), up == 1 ? "%s\\..\\logs" : "%s\\..\\..\\logs",
                 base_dir);
        DWORD pattr = GetFileAttributesA(parent_logs);
        if (pattr != INVALID_FILE_ATTRIBUTES && (pattr & FILE_ATTRIBUTE_DIRECTORY)) {
            for (int k = 0; k < up; ++k) {
                slash = strrchr(base_dir, '\\');
                if (slash)
                    *slash = 0;
            }
            return;
        }
    }
#else
    snprintf(base_dir, size, ".");
#endif
}

/* Level 2: opens memmap_<time>.tsv (Part A, one row per call) with its heading. */
static void open_call_log(void)
{
    char timestamp[64], memmap_path[MAX_PATH];
    local_timestamp(timestamp, sizeof(timestamp));
    snprintf(memmap_path, sizeof(memmap_path), "%s\\memmap_%s.tsv", s_log_dir, timestamp);
    s_memmap_file = fopen(memmap_path, "w");
    if (!s_memmap_file)
        return;
    setvbuf(s_memmap_file, NULL, _IOFBF, TSV_BUFFER);
    fprintf(s_memmap_file, "time_ms\tthread_name\tfunction\taddr\tlength\tmem_"
                           "type\tprot\tflags\tresult\tout_addr\tcaller\n");
}

/* Once: tables, logs\<title>, the Part A file (level 2), the exit dump and the worker thread. */
static void memmap_log_init_internal(void)
{
    if (s_initialized)
        return;
    s_initialized = 1;
    s_start_time_ms = get_current_time_ms();
    allocate_tables();
    char game_dir[64], base_dir[MAX_PATH];
    game_dir_name(game_dir, sizeof(game_dir));
    find_base_dir(base_dir, sizeof(base_dir));
    snprintf(s_log_dir, sizeof(s_log_dir), "%s\\logs\\%s", base_dir, game_dir);
    ensure_dir(s_log_dir);
    if (memmap_log_is_enabled() >= 2)
        open_call_log();
    atexit(memmap_log_exit);
#ifdef _WIN32
    s_worker_thread = CreateThread(NULL, 0, memmap_worker, NULL, 0, NULL);
    if (s_worker_thread)
        CloseHandle(s_worker_thread);
#endif
}

void memmap_log_init(void)
{
    if (s_initialized)
        return;
    memmap_log_init_internal();
}

/* The live record containing `fault_addr` (binary search), or -1. Caller holds the mapping lock. */
static int find_live_point_locked(uint64_t fault_addr)
{
    int left = 0;
    int right = (int)s_live_count - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        uint32_t rec_idx = s_live[mid];
        uint64_t start = s_records[rec_idx].addr;
        uint64_t end = start + s_records[rec_idx].length;
        if (fault_addr < start)
            right = mid - 1;
        else if (fault_addr >= end)
            left = mid + 1;
        else
            return (int)rec_idx;
    }
    return -1;
}

/* The lowest live-index position whose record ends above `addr` (s_live_count when none). Caller
 * holds the mapping lock. */
static int find_first_overlapping_locked(uint64_t addr)
{
    int left = 0;
    int right = (int)s_live_count - 1;
    int res = (int)s_live_count;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        uint32_t rec_idx = s_live[mid];
        if (s_records[rec_idx].addr + s_records[rec_idx].length > addr) {
            res = mid;
            right = mid - 1;
        } else {
            left = mid + 1;
        }
    }
    return res;
}

/* The live-index positions [*first, *last] of the records overlapping [addr, end); 0 when none.
 * Caller holds the mapping lock. */
static int overlapping_range_locked(uint64_t addr, uint64_t end, int *first, int *last)
{
    *first = find_first_overlapping_locked(addr);
    if (*first >= (int)s_live_count || s_records[s_live[*first]].addr >= end)
        return 0;
    *last = *first;
    while (*last + 1 < (int)s_live_count && s_records[s_live[*last + 1]].addr < end)
        (*last)++;
    return 1;
}

/* A new record index, or NO_RECORD once MAX_RECORDS are used (logged once). Caller holds the
 * mapping lock. */
static uint32_t alloc_record_locked(void)
{
    if (s_record_count >= MAX_RECORDS) {
        static int s_logged_full = 0;
        if (!s_logged_full) {
            s_logged_full = 1;
            fprintf(stderr, "[memmap_log] WARNING: Maximum record capacity (%d) reached.\n",
                    MAX_RECORDS);
        }
        return NO_RECORD;
    }
    return (uint32_t)s_record_count++;
}

/* Inserts record `rec_idx` into the live index at its address (dropped when the index is full).
 * Caller holds the mapping lock. */
static void insert_live_index_locked(uint32_t rec_idx)
{
    if (s_live_count >= MAX_LIVE)
        return;
    uint64_t addr = s_records[rec_idx].addr;
    int left = 0;
    int right = (int)s_live_count - 1;
    int pos = (int)s_live_count;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (s_records[s_live[mid]].addr >= addr) {
            pos = mid;
            right = mid - 1;
        } else {
            left = mid + 1;
        }
    }
    if (pos < (int)s_live_count)
        memmove(&s_live[pos + 1], &s_live[pos], (s_live_count - pos) * sizeof(uint32_t));
    s_live[pos] = rec_idx;
    s_live_count++;
}

/* Removes the live-index positions [first, last]. Caller holds the mapping lock. */
static void remove_live_range_locked(int first, int last)
{
    const int remaining_after = (int)s_live_count - (last + 1);
    if (remaining_after > 0)
        memmove(&s_live[first], &s_live[last + 1], remaining_after * sizeof(uint32_t));
    s_live_count -= (size_t)(last - first + 1);
}

/* A new live record [addr, addr + length) started at `now_ms` (nothing when the records are full).
 * Caller holds the mapping lock. */
static void add_record_locked(uint64_t addr, uint64_t length, uint32_t mem_type, uint32_t prot,
                              uint64_t caller, uint32_t is_nonmain, uint64_t now_ms)
{
    const uint32_t idx = alloc_record_locked();
    if (idx == NO_RECORD)
        return;
    s_records[idx].addr = addr;
    s_records[idx].length = length;
    s_records[idx].mem_type = mem_type;
    s_records[idx].prot = prot;
    s_records[idx].caller = caller;
    s_records[idx].is_nonmain = is_nonmain;
    s_records[idx].start_ms = now_ms;
    s_records[idx].end_ms = 0;
    insert_live_index_locked(idx);
}

/* The fields a split keeps from record `r`. */
static RecordOrigin origin_of(const MemRecord *r)
{
    return (RecordOrigin){r->caller, r->is_nonmain, r->mem_type, r->prot};
}

/* A piece of a split record: its old type and protection. */
static void add_old_piece_locked(uint64_t addr, uint64_t length, const RecordOrigin *o,
                                 uint64_t now_ms)
{
    add_record_locked(addr, length, o->mem_type, o->prot, o->caller, o->is_nonmain, now_ms);
}

/* A piece of a split record inside the changed range: the new protection (and type when
 * `update_type`). */
static void add_new_piece_locked(uint64_t addr, uint64_t length, const RecordOrigin *o,
                                 uint32_t mem_type, uint32_t prot, int update_type, uint64_t now_ms)
{
    add_record_locked(addr, length, update_type ? mem_type : o->mem_type, prot, o->caller,
                      o->is_nonmain, now_ms);
}

/* Sets a record's protection (and type when `update_type`). */
static void apply_prot(MemRecord *r, uint32_t mem_type, uint32_t prot, int update_type)
{
    r->prot = prot;
    if (update_type)
        r->mem_type = mem_type;
}

/* Ends the live records overlapping [unmap_addr, unmap_addr + unmap_length); the parts of the first
 * and last ones outside the range live on as new records. */
static void remove_live_mapping(uint64_t unmap_addr, uint64_t unmap_length)
{
    if (!unmap_addr || !unmap_length || !s_live)
        return;
    const uint64_t unmap_end = unmap_addr + unmap_length;
    const uint64_t now_ms = get_current_time_ms();
    AcquireSRWLockExclusive(&s_mapping_lock);
    int first, last;
    if (!overlapping_range_locked(unmap_addr, unmap_end, &first, &last)) {
        ReleaseSRWLockExclusive(&s_mapping_lock);
        return;
    }
    const MemRecord *r_first = &s_records[s_live[first]];
    const MemRecord *r_last = &s_records[s_live[last]];
    const int has_left = r_first->addr < unmap_addr;
    const uint64_t left_addr = r_first->addr, left_len = unmap_addr - r_first->addr;
    const RecordOrigin left = origin_of(r_first);
    const uint64_t last_end = r_last->addr + r_last->length;
    const int has_right = last_end > unmap_end;
    const RecordOrigin right = origin_of(r_last);
    for (int i = first; i <= last; ++i)
        s_records[s_live[i]].end_ms = now_ms;
    remove_live_range_locked(first, last);
    if (has_left)
        add_old_piece_locked(left_addr, left_len, &left, now_ms);
    if (has_right)
        add_old_piece_locked(unmap_end, last_end - unmap_end, &right, now_ms);
    ReleaseSRWLockExclusive(&s_mapping_lock);
}

/* A new live record; mappings it overlaps are ended first (live ranges do not overlap). */
static void add_live_mapping(uint64_t addr, uint64_t length, uint32_t mem_type, uint32_t prot,
                             uint64_t caller, uint32_t is_nonmain)
{
    if (!addr || !length || !s_records)
        return;
    remove_live_mapping(addr, length);
    const uint64_t now_ms = get_current_time_ms();
    AcquireSRWLockExclusive(&s_mapping_lock);
    add_record_locked(addr, length, mem_type, prot, caller, is_nonmain, now_ms);
    ReleaseSRWLockExclusive(&s_mapping_lock);
}

/* The protection change covers only part of the one record at live position `pos`: it ends, and
 * up to three pieces replace it (left and right with the old protection, the middle with the new).
 * Caller holds the mapping lock. */
static void split_single_locked(int pos, uint64_t addr, uint64_t end, uint32_t mem_type,
                                uint32_t prot, int update_type, uint64_t now_ms)
{
    MemRecord *r = &s_records[s_live[pos]];
    const uint64_t m_start = r->addr, m_end = m_start + r->length;
    const RecordOrigin o = origin_of(r);
    r->end_ms = now_ms;
    remove_live_range_locked(pos, pos);
    if (m_start < addr)
        add_old_piece_locked(m_start, addr - m_start, &o, now_ms);
    const uint64_t mid_start = (m_start > addr) ? m_start : addr;
    const uint64_t mid_end = (m_end < end) ? m_end : end;
    if (mid_end > mid_start)
        add_new_piece_locked(mid_start, mid_end - mid_start, &o, mem_type, prot, update_type,
                             now_ms);
    if (m_end > end)
        add_old_piece_locked(end, m_end - end, &o, now_ms);
}

/* The last record of a multi-record change at live position `pos`: changed in place when it ends
 * inside the range, else split at `end`. Caller holds the mapping lock. */
static void update_last_boundary_locked(int pos, uint64_t end, uint32_t mem_type, uint32_t prot,
                                        int update_type, uint64_t now_ms)
{
    MemRecord *r = &s_records[s_live[pos]];
    const uint64_t l_start = r->addr, l_end = l_start + r->length;
    if (l_end <= end) {
        apply_prot(r, mem_type, prot, update_type);
        return;
    }
    const RecordOrigin o = origin_of(r);
    r->end_ms = now_ms;
    remove_live_range_locked(pos, pos);
    add_new_piece_locked(l_start, end - l_start, &o, mem_type, prot, update_type, now_ms);
    add_old_piece_locked(end, l_end - end, &o, now_ms);
}

/* The first record of a multi-record change at live position `pos`: changed in place when it
 * starts inside the range, else split at `addr`. Caller holds the mapping lock. */
static void update_first_boundary_locked(int pos, uint64_t addr, uint32_t mem_type, uint32_t prot,
                                         int update_type, uint64_t now_ms)
{
    MemRecord *r = &s_records[s_live[pos]];
    const uint64_t f_start = r->addr, f_end = f_start + r->length;
    if (f_start >= addr) {
        apply_prot(r, mem_type, prot, update_type);
        return;
    }
    const RecordOrigin o = origin_of(r);
    r->end_ms = now_ms;
    remove_live_range_locked(pos, pos);
    add_old_piece_locked(f_start, addr - f_start, &o, now_ms);
    add_new_piece_locked(addr, f_end - addr, &o, mem_type, prot, update_type, now_ms);
}

/* A protection (and, with `update_type`, memory type) change over [addr, addr + length): records
 * inside change in place, records across its ends are split. */
static void update_live_mapping_prot(uint64_t addr, uint64_t length, uint32_t mem_type,
                                     uint32_t prot, int update_type)
{
    if (!addr || !length || !s_records || !s_live)
        return;
    const uint64_t end = addr + length;
    const uint64_t now_ms = get_current_time_ms();
    AcquireSRWLockExclusive(&s_mapping_lock);
    int first, last;
    if (!overlapping_range_locked(addr, end, &first, &last)) {
        ReleaseSRWLockExclusive(&s_mapping_lock);
        return;
    }
    for (int i = first + 1; i < last; ++i)
        apply_prot(&s_records[s_live[i]], mem_type, prot, update_type);
    if (first == last) {
        MemRecord *r = &s_records[s_live[first]];
        if (r->addr >= addr && r->addr + r->length <= end)
            apply_prot(r, mem_type, prot, update_type);
        else
            split_single_locked(first, addr, end, mem_type, prot, update_type, now_ms);
    } else {
        update_last_boundary_locked(last, end, mem_type, prot, update_type, now_ms);
        update_first_boundary_locked(first, addr, mem_type, prot, update_type, now_ms);
    }
    ReleaseSRWLockExclusive(&s_mapping_lock);
}

int memmap_enter(uint64_t caller_pc)
{
    if (tl_mem_depth == 0)
        tl_guest_caller = caller_pc;
    return tl_mem_depth++;
}

void memmap_leave(void)
{
    if (tl_mem_depth > 0) {
        tl_mem_depth--;
        if (tl_mem_depth == 0)
            tl_guest_caller = 0;
    }
}

int memmap_depth(void)
{
    return tl_mem_depth;
}

uint64_t memmap_guest_caller(void)
{
    return tl_guest_caller;
}

/* What a successful call of `function` does to the live mappings. */
static CallEffect call_effect(const char *function)
{
    for (size_t i = 0; i < sizeof(call_effects) / sizeof(*call_effects); ++i)
        if (strcmp(function, call_effects[i].function) == 0)
            return call_effects[i].effect;
    return CALL_OTHER;
}

/* One Part A row: time since start, thread, function, arguments, result, caller. */
static void write_call_row(const char *function, uint64_t addr, uint64_t length, uint32_t mem_type,
                           uint32_t prot, uint32_t flags, int32_t result, uint64_t out_addr,
                           const char *caller_str)
{
    const uint64_t now_ms = get_current_time_ms();
    const uint64_t rel_time = (now_ms >= s_start_time_ms) ? (now_ms - s_start_time_ms) : now_ms;
    char thread_name[32];
    get_thread_name_str(thread_name, sizeof(thread_name));
    AcquireSRWLockExclusive(&s_memmap_lock);
    if (s_memmap_file)
        fprintf(s_memmap_file, "%llu\t%s\t%s\t0x%llx\t0x%llx\t0x%x\t0x%x\t0x%x\t0x%x\t0x%llx\t%s\n",
                (unsigned long long)rel_time, thread_name, function ? function : "unknown",
                (unsigned long long)addr, (unsigned long long)length, (unsigned)mem_type,
                (unsigned)prot, (unsigned)flags, (unsigned)result, (unsigned long long)out_addr,
                caller_str);
    ReleaseSRWLockExclusive(&s_memmap_lock);
}

void memmap_log_call(const char *function, uint64_t addr, uint64_t length, uint32_t mem_type,
                     uint32_t prot, uint32_t flags, int32_t result, uint64_t out_addr,
                     uint64_t caller_pc)
{
    if (!memmap_log_is_enabled() || tl_in_log)
        return;
    tl_in_log = 1;
    if (!s_initialized)
        memmap_log_init_internal();
    const uint64_t effective_caller = (tl_guest_caller != 0) ? tl_guest_caller : caller_pc;
    uint64_t caller_val = 0;
    uint32_t is_nonmain = 0;
    char caller_str[64];
    format_caller_str(effective_caller, caller_str, sizeof(caller_str), &caller_val, &is_nonmain);
    if (s_enabled >= 2 && s_memmap_file)
        write_call_row(function, addr, length, mem_type, prot, flags, result, out_addr, caller_str);
    if (result == 0) {
        switch (call_effect(function)) {
        case CALL_MAP:
            add_live_mapping(out_addr, length, mem_type, prot, caller_val, is_nonmain);
            break;
        case CALL_UNMAP:
            remove_live_mapping(addr, length);
            break;
        case CALL_PROTECT:
            update_live_mapping_prot(addr, length, mem_type, prot, 0);
            break;
        case CALL_TYPE_PROTECT:
            update_live_mapping_prot(addr, length, mem_type, prot, 1);
            break;
        default:
            break;
        }
    }
    tl_in_log = 0;
}

void memmap_note_cpu_fault(uint64_t fault_addr, int is_write)
{
    if (!memmap_log_is_enabled() || !s_records || !s_live)
        return;
    AcquireSRWLockShared(&s_mapping_lock);
    const int rec_idx = find_live_point_locked(fault_addr);
    if (rec_idx >= 0) {
        MemRecord *r = &s_records[rec_idx];
        if (r->gpu_owned) {
            r->gpu_owned = 0;
            runtime_memory_note_gpu_owned(r->addr, r->length, 0);
        }
        InterlockedIncrement(is_write ? &r->cpu_write_faults : &r->cpu_read_faults);
    }
    ReleaseSRWLockShared(&s_mapping_lock);
}

int memmap_lookup_mapping(uint64_t addr, uint64_t *map_addr, uint64_t *map_len, uint32_t *mem_type,
                          uint64_t *caller, uint32_t *nonmain)
{
    if (!memmap_log_is_enabled() || !s_records || !s_live)
        return 0;
    int found = 0;
    AcquireSRWLockShared(&s_mapping_lock);
    const int rec_idx = find_live_point_locked(addr);
    if (rec_idx >= 0) {
        const MemRecord *r = &s_records[rec_idx];
        if (map_addr)
            *map_addr = r->addr;
        if (map_len)
            *map_len = r->length;
        if (mem_type)
            *mem_type = r->mem_type;
        if (caller)
            *caller = r->caller;
        if (nonmain)
            *nonmain = r->is_nonmain;
        found = 1;
    }
    ReleaseSRWLockShared(&s_mapping_lock);
    return found;
}

/* The counter of GPU kind `kind` in a record. */
static volatile LONG *gpu_counter(MemRecord *rec, int kind)
{
    switch (kind) {
    case GPU_BUFFER:
        return &rec->gpu_buffer;
    case GPU_TEXTURE:
        return &rec->gpu_texture;
    case GPU_RT:
        return &rec->gpu_rt;
    default:
        return &rec->gpu_label;
    }
}

/* Counts a GPU use of `kind`: the first one of the kind always, later ones once per coarse frame
 * (16 ms). */
static inline void update_gpu_record(MemRecord *rec, int kind)
{
    const uint32_t flag_bit = (1u << kind);
    if (!(rec->gpu_flags & flag_bit)) {
        const uint32_t prev = InterlockedOr((volatile LONG *)&rec->gpu_flags, flag_bit);
        if (!(prev & flag_bit)) {
            InterlockedIncrement(gpu_counter(rec, kind));
            return;
        }
    }
    const uint32_t cur_frame = (uint32_t)(get_current_time_ms() >> 4);
    if (rec->last_frame[kind] != cur_frame) {
        rec->last_frame[kind] = cur_frame;
        InterlockedIncrement(gpu_counter(rec, kind));
    }
}

/* A live record this thread noted recently that contains [addr, end), or NULL (lock-free). */
static MemRecord *cached_record(uint64_t addr, uint64_t end)
{
    for (int c = 0; c < GPU_CACHE_SIZE; ++c) {
        if (addr < tl_gpu_cache[c].start || end > tl_gpu_cache[c].end)
            continue;
        const uint32_t rec_idx = tl_gpu_cache[c].record_idx;
        if (rec_idx >= s_record_count)
            continue;
        MemRecord *rec = &s_records[rec_idx];
        if (rec->end_ms == 0 && rec->addr == tl_gpu_cache[c].start)
            return rec;
    }
    return NULL;
}

/* Counts a GPU use of `kind` in every live record overlapping [addr, addr + length), through this
 * thread's cache when one record holds it all; the records found go into the cache. */
static void note_gpu_range(uint64_t addr, uint64_t length, int kind)
{
    if (!memmap_log_is_enabled() || !addr || !length || !s_records)
        return;
    const uint64_t end = addr + length;
    MemRecord *hit = cached_record(addr, end);
    if (hit) {
        update_gpu_record(hit, kind);
        return;
    }
    AcquireSRWLockShared(&s_mapping_lock);
    for (int i = find_first_overlapping_locked(addr); i < (int)s_live_count; ++i) {
        const uint32_t rec_idx = s_live[i];
        MemRecord *rec = &s_records[rec_idx];
        if (rec->addr >= end)
            break;
        update_gpu_record(rec, kind);
        tl_gpu_cache[tl_gpu_cache_hand].start = rec->addr;
        tl_gpu_cache[tl_gpu_cache_hand].end = rec->addr + rec->length;
        tl_gpu_cache[tl_gpu_cache_hand].record_idx = rec_idx;
        tl_gpu_cache_hand = (tl_gpu_cache_hand + 1) % GPU_CACHE_SIZE;
    }
    ReleaseSRWLockShared(&s_mapping_lock);
}

void memmap_note_gpu_buffer(uint64_t addr, uint64_t length)
{
    note_gpu_range(addr, length, GPU_BUFFER);
}

void memmap_note_gpu_texture(uint64_t addr, uint64_t length)
{
    note_gpu_range(addr, length, GPU_TEXTURE);
}

void memmap_note_gpu_rt(uint64_t addr, uint64_t length)
{
    note_gpu_range(addr, length, GPU_RT);
}

void memmap_note_gpu_label(uint64_t addr, uint64_t length)
{
    note_gpu_range(addr, length, GPU_LABEL);
}

void memmap_log_flush(void)
{
    if (!s_memmap_file)
        return;
    AcquireSRWLockExclusive(&s_memmap_lock);
    if (s_memmap_file)
        fflush(s_memmap_file);
    ReleaseSRWLockExclusive(&s_memmap_lock);
}

void memmap_set_in_handler(int in_handler)
{
    InterlockedExchange(&s_in_handler, in_handler);
}

/* The access signature of a record: cpu_r | cpu_w << 1 | gpu_b << 2 | gpu_t << 3 | label << 4
 * (gpu_t = texture or render target). */
static int record_signature(const MemRecord *r)
{
    const int cpu_r = r->cpu_read_faults > 0;
    const int cpu_w = r->cpu_write_faults > 0;
    const int gpu_b = r->gpu_buffer > 0;
    const int gpu_t = (r->gpu_texture + r->gpu_rt) > 0;
    const int lab = r->gpu_label > 0;
    return cpu_r | (cpu_w << 1) | (gpu_b << 2) | (gpu_t << 3) | (lab << 4);
}

/* The class of a record from its accesses (first matching rule). */
static int classify_record(const MemRecord *r)
{
    const int cpu_r = r->cpu_read_faults > 0;
    const int cpu_w = r->cpu_write_faults > 0;
    const int gpu_b = r->gpu_buffer > 0;
    const int gpu_t = (r->gpu_texture + r->gpu_rt) > 0;
    const int lab = r->gpu_label > 0;
    if (!cpu_r && !cpu_w && !gpu_b && !gpu_t && !lab)
        return CLASS_UNTOUCHED;
    if (!cpu_r && !cpu_w && gpu_t && !lab)
        return CLASS_VRAM_TEX;
    if (!cpu_r && !cpu_w && gpu_b && !gpu_t && !lab)
        return CLASS_VRAM_BUF;
    if (!cpu_r && cpu_w && !gpu_t && !lab)
        return CLASS_UPLOAD;
    if (cpu_r && !cpu_w && lab && !gpu_t)
        return CLASS_READBACK;
    if (!cpu_r && !cpu_w && lab && !gpu_t)
        return CLASS_LABEL;
    if (cpu_r && cpu_w && !gpu_b && !gpu_t && !lab)
        return CLASS_RAM_ONLY;
    return CLASS_MIXED;
}

/* Lifetime bucket of `life_ms`: <1 ms, <10 ms, <100 ms, <1 s, <10 s, >=10 s. */
static int lifetime_bucket(uint64_t life_ms)
{
    return life_ms < 1       ? 0
           : life_ms < 10    ? 1
           : life_ms < 100   ? 2
           : life_ms < 1000  ? 3
           : life_ms < 10000 ? 4
                             : 5;
}

/* Writes `v` in decimal. */
static void put_u64(FILE *f, uint64_t v)
{
    char buf[24];
    int n = 0;
    if (v == 0) {
        fputc('0', f);
        return;
    }
    while (v && n < (int)sizeof(buf)) {
        buf[n++] = (char)('0' + (int)(v % 10));
        v /= 10;
    }
    while (n--)
        fputc(buf[n], f);
}

/* Adds the snapshot's `count` records to the signature buckets and the class/lifetime counts. */
static void count_signatures(SignatureTotals *t, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        const MemRecord *r = &s_dump_snapshot[i];
        const int sig = record_signature(r);
        const int live = (r->end_ms == 0);
        if (live) {
            t->buckets[sig].live++;
            t->buckets[sig].live_bytes += r->length;
        } else {
            t->buckets[sig].ended++;
            t->buckets[sig].ended_bytes += r->length;
        }
        const int cls = classify_record(r);
        if (cls < 0 || cls >= CLASSES)
            continue;
        const uint64_t life =
            live ? (get_current_time_ms() - r->start_ms) : (r->end_ms - r->start_ms);
        const int lb = lifetime_bucket(life);
        if (live) {
            t->lt_live[cls][lb]++;
            t->cls_live[cls]++;
        } else {
            t->lt_ended[cls][lb]++;
            t->cls_ended[cls]++;
        }
    }
}

/* The signature table: one row per signature with records (its bits, live and ended counts and
 * bytes). */
static void write_signature_table(FILE *f, const SignatureTotals *t)
{
    fputs("# sig: cpu_r|cpu_w<<1|gpu_b<<2|gpu_t<<3|label<<4", f);
    fputc('\n', f);
    fputs("sig\tcpu_r\tcpu_w\tgpu_b\tgpu_t\tlabel\tlive\tlive_bytes\tended\tended_bytes", f);
    fputc('\n', f);
    for (int s = 0; s < SIGNATURES; ++s) {
        if (!t->buckets[s].live && !t->buckets[s].ended)
            continue;
        put_u64(f, (uint64_t)s);
        for (int b = 0; b < 5; ++b) {
            fputc('\t', f);
            put_u64(f, (uint64_t)((s >> b) & 1));
        }
        const uint64_t values[4] = {t->buckets[s].live, t->buckets[s].live_bytes,
                                    t->buckets[s].ended, t->buckets[s].ended_bytes};
        for (int v = 0; v < 4; ++v) {
            fputc('\t', f);
            put_u64(f, values[v]);
        }
        fputc('\n', f);
    }
}

/* The class table: one row per class with records (live and ended counts, each by lifetime). */
static void write_class_table(FILE *f, const SignatureTotals *t)
{
    fputs("# "
          "class\tlive\t<1ms\t<10ms\t<100ms\t<1s\t<10s\t>=10s\tended\t<1ms\t<10ms\t<100ms\t<1s\t<"
          "10s\t>=10s",
          f);
    fputc('\n', f);
    for (int c = 0; c < CLASSES; ++c) {
        if (!t->cls_live[c] && !t->cls_ended[c])
            continue;
        fputs(k_class_names[c], f);
        fputc('\t', f);
        put_u64(f, t->cls_live[c]);
        for (int b = 0; b < LIFETIME_BUCKETS; ++b) {
            fputc('\t', f);
            put_u64(f, t->lt_live[c][b]);
        }
        fputc('\t', f);
        put_u64(f, t->cls_ended[c]);
        for (int b = 0; b < LIFETIME_BUCKETS; ++b) {
            fputc('\t', f);
            put_u64(f, t->lt_ended[c][b]);
        }
        fputc('\n', f);
    }
}

/* memusage_<timestamp>_signatures.tsv from the snapshot: the signature table, a blank line, the
 * class table. */
static void write_signature_report(const char *dir, const char *timestamp, size_t count)
{
    SignatureTotals t;
    memset(&t, 0, sizeof(t));
    count_signatures(&t, count);
    char path[MAX_PATH];
    snprintf(path, sizeof(path), "%s/memusage_%s_signatures.tsv", dir, timestamp);
    FILE *f = fopen(path, "w");
    if (!f)
        return;
    write_signature_table(f, &t);
    fputc('\n', f);
    write_class_table(f, &t);
    fclose(f);
}

/* Copies the records into the snapshot under the mapping lock (skipped when called from a fatal
 * fault and the lock is busy). The number copied, or -1 when skipped. */
static long snapshot_records(void)
{
    if (s_in_handler != 0) {
        if (!TryAcquireSRWLockShared(&s_mapping_lock))
            return -1;
    } else {
        AcquireSRWLockShared(&s_mapping_lock);
    }
    size_t count = s_record_count;
    if (count > MAX_RECORDS)
        count = MAX_RECORDS;
    memcpy(s_dump_snapshot, s_records, count * sizeof(MemRecord));
    ReleaseSRWLockShared(&s_mapping_lock);
    return (long)count;
}

/* One memusage row: range, type, protection, caller, CPU faults, GPU uses, start and end. */
static void write_usage_row(FILE *f, const MemRecord *r)
{
    char caller_str[64];
    if (r->is_nonmain)
        snprintf(caller_str, sizeof(caller_str), "nonmain+0x%llx", (unsigned long long)r->caller);
    else
        snprintf(caller_str, sizeof(caller_str), "0x%llx", (unsigned long long)r->caller);
    fprintf(f, "0x%llx\t0x%llx\t0x%x\t0x%x\t%s\t%ld\t%ld\t%ld\t%ld\t%ld\t%ld\t%llu\t%llu\n",
            (unsigned long long)r->addr, (unsigned long long)r->length, (unsigned)r->mem_type,
            (unsigned)r->prot, caller_str, (long)r->cpu_read_faults, (long)r->cpu_write_faults,
            (long)r->gpu_buffer, (long)r->gpu_texture, (long)r->gpu_rt, (long)r->gpu_label,
            (unsigned long long)r->start_ms, (unsigned long long)r->end_ms);
}

void memmap_usage_dump(void)
{
    if (!memmap_log_is_enabled() || !s_records || !s_dump_snapshot || !s_log_dir[0])
        return;
    const long copied = snapshot_records();
    if (copied < 0)
        return;
    const size_t count = (size_t)copied;
    char timestamp[64], timed_path[MAX_PATH], latest_path[MAX_PATH];
    local_timestamp(timestamp, sizeof(timestamp));
    snprintf(timed_path, sizeof(timed_path), "%s\\memusage_%s.tsv", s_log_dir, timestamp);
    snprintf(latest_path, sizeof(latest_path), "%s\\memusage_latest.tsv", s_log_dir);
    FILE *f = fopen(timed_path, "w");
    if (!f)
        return;
    setvbuf(f, NULL, _IOFBF, TSV_BUFFER);
    fprintf(f, "addr\tlength\tmem_type\tprot\tcaller\tcpu_read_faults\tcpu_write_faults\tgpu_"
               "buffer\tgpu_texture\tgpu_rt\tgpu_label\tstart_ms\tend_ms\n");
    for (size_t i = 0; i < count; ++i)
        write_usage_row(f, &s_dump_snapshot[i]);
    fclose(f);
    CopyFileA(timed_path, latest_path, FALSE);
    write_signature_report(s_log_dir, timestamp, count);
}
