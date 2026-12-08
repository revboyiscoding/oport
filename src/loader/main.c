// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* orbisport: loads a dumped PS4 game (a folder with eboot.bin and sce_module, or a .pkg), links
 * it in memory and runs the original x86-64 code natively.
 *
 *   orbisport <game folder | game.pkg> [--update <folder | patch.pkg>] [--check]
 *             [--stubs log|stop] [--timeout s]
 *
 * Every import nobody implements binds to a logging stub, so a run shows how far the game gets
 * and which PS4 functions it needs next. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif
#include "loader/module.h"
#include "loader/sfo.h"
#include "loader/pkg.h"
#include "loader/patch_engine.h"
#include "loader/game_config.h"
#include "common/nid.h"
#include "common/env.h"
#include "common/file_util.h"
#include "runtime/runtime.h"
#include "runtime/memmap_log.h"
#include "runtime/memwatch.h"
#include "hle/libkernel/kthread.h"
#include "gpu/orbisgpu.h"

#define MAX_MODULES      32
#define MAX_LISTED_STUBS 4096
#define NID_LENGTH       11
#define BULK_DISCARD_MIN 4096
#define GUEST_STACK_SIZE (16u << 20)
#define DUMP_CHUNK       (8u << 20)
#define MODULE_PASSES    4
#define STT_OBJECT       1

/* Command line options. */
typedef struct {
    const char *base, *update;
    int check;
    unsigned timeout;
} Options;

typedef ORBIS_ABI int (*ModuleInit)(uint64_t, void *, void *);
typedef ORBIS_ABI void (*Entry)(void *, ORBIS_ABI void (*)(void));
typedef void *(ORBIS_ABI *CopyFn)(void *, const void *, size_t);
typedef void *(ORBIS_ABI *SetFn)(void *, int, size_t);

void *g_procparam;
const char *g_app0;

static char title_id[16] = "UNKNOWN";
static Module *modules[MAX_MODULES];
static int module_count;
static Module *main_module;
static int list_stubs;
static struct {
    uint64_t hle, gpu, native, stub_fn, stub_data;
} bound;
static CopyFn libc_memcpy, libc_memmove;
static SetFn libc_memset;

const char *orbis_title_id(void)
{
    return title_id;
}

int orbis_app_param(int index, uint32_t *value)
{
    char key[32];
    snprintf(key, sizeof(key), "USER_DEFINED_PARAM_%d", index);
    return sfo_int(key, value);
}

uint64_t orbis_eboot_base(void)
{
    return main_module ? (uint64_t)(uintptr_t)main_module->base : 0;
}

uint64_t orbis_eboot_size(void)
{
    return main_module ? main_module->image_size : 0;
}

int orbis_module_count(void)
{
    return module_count;
}

Module *orbis_module_get(int index)
{
    return (index >= 0 && index < module_count) ? modules[index] : NULL;
}

#ifdef _WIN32
/* Flushes stdout once a second. */
static DWORD WINAPI log_flusher(LPVOID unused)
{
    (void)unused;
    for (;;) {
        Sleep(1000);
        fflush(stdout);
    }
    return 0;
}
#endif

/* Buffered stdout (unbuffered output cost ~90% of the frame rate: every small write became a
 * system call). A helper thread flushes once a second and the crash handler flushes, so an
 * abrupt end loses at most about a second of log. */
static void setup_log(void)
{
    setvbuf(stdout, NULL, _IOFBF, 1 << 16);
#ifdef _WIN32
    CloseHandle(CreateThread(NULL, 0, log_flusher, NULL, 0, NULL));
#endif
}

/* 1 when the byte ranges [d, d+n) and [s, s+n) overlap. */
static int ranges_overlap(const void *d, const void *s, size_t n)
{
    const uintptr_t a = (uintptr_t)d, b = (uintptr_t)s;
    return a < b + n && b < a + n;
}

/* libc memcpy that first hands the destination's GPU-written whole pages to the CPU. */
static ORBIS_ABI void *bulk_memcpy(void *d, const void *s, size_t n)
{
    if (n >= BULK_DISCARD_MIN && !ranges_overlap(d, s, n))
        orbisgpu_discard_gpu_pages((uint64_t)(uintptr_t)d, n);
    return libc_memcpy(d, s, n);
}

/* libc memmove that first hands the destination's GPU-written whole pages to the CPU. */
static ORBIS_ABI void *bulk_memmove(void *d, const void *s, size_t n)
{
    if (n >= BULK_DISCARD_MIN && !ranges_overlap(d, s, n))
        orbisgpu_discard_gpu_pages((uint64_t)(uintptr_t)d, n);
    return libc_memmove(d, s, n);
}

/* libc memset that first hands the destination's GPU-written whole pages to the CPU. */
static ORBIS_ABI void *bulk_memset(void *d, int c, size_t n)
{
    if (n >= BULK_DISCARD_MIN)
        orbisgpu_discard_gpu_pages((uint64_t)(uintptr_t)d, n);
    return libc_memset(d, c, n);
}

/* The wrapper for a native libc memcpy, memmove or memset export, or 0 (anything else binds as
 * usual). A game's bulk write into a buffer the GPU wrote made the fault handler read the GPU's
 * data back page by page, only for the write to replace it (inFamous Second Son spent ~2.4 s of
 * every 5 s there). The wrappers drop the pages the call overwrites completely, then run libc's
 * own function; partly covered pages and overlapping copies keep the normal path. Same idea as
 * HayatoG/iss_pc's write merge. ORBIS_BULK_WRITE_DISCARD=0 disables it. */
static uint64_t bulk_write_wrapper(const char *nid, uint64_t native)
{
    static int enabled = -1;
    static char nids[3][12];
    if (enabled < 0) {
        enabled = env_flag("ORBIS_BULK_WRITE_DISCARD", 1);
        nid_of("memcpy", nids[0]);
        nid_of("memmove", nids[1]);
        nid_of("memset", nids[2]);
    }
    if (!enabled)
        return 0;
    if (!strcmp(nid, nids[0])) {
        libc_memcpy = (CopyFn)(uintptr_t)native;
        return (uint64_t)(uintptr_t)bulk_memcpy;
    }
    if (!strcmp(nid, nids[1])) {
        libc_memmove = (CopyFn)(uintptr_t)native;
        return (uint64_t)(uintptr_t)bulk_memmove;
    }
    if (!strcmp(nid, nids[2])) {
        libc_memset = (SetFn)(uintptr_t)native;
        return (uint64_t)(uintptr_t)bulk_memset;
    }
    return 0;
}

/* 1 when an import from `import_lib` may bind to an export of `export_lib`. libSceLibcInternal
 * is not shipped with games; libc.prx exports the same functions. */
static int library_matches(const char *import_lib, const char *export_lib)
{
    if (!import_lib || !export_lib)
        return 0;
    if (!strcmp(import_lib, export_lib))
        return 1;
    return !strcmp(import_lib, "libSceLibcInternal") && !strcmp(export_lib, "libc");
}

/* The native export of `nid` from a loaded module matching `library` (through the bulk write
 * wrapper for libc's memcpy family), or 0. */
static uint64_t find_native_export(const char *nid, const char *library)
{
    for (int i = 0; i < module_count; ++i) {
        const Module *other = modules[i];
        for (int e = 0; e < other->nexports; ++e) {
            const Export *x = &other->exports[e];
            if (strcmp(x->nid, nid) || !library_matches(library, x->library))
                continue;
            if (!strcmp(x->library, "libc")) {
                const uint64_t wrapper = bulk_write_wrapper(nid, x->address);
                if (wrapper)
                    return wrapper;
            }
            return x->address;
        }
    }
    return 0;
}

/* --check: prints every stubbed import once (what a new game still needs implemented). */
static void list_stub_once(const char *nid, const char *library)
{
    static char seen[MAX_LISTED_STUBS][12];
    static int seen_count;
    for (int i = 0; i < seen_count; ++i)
        if (!strncmp(seen[i], nid, NID_LENGTH))
            return;
    if (seen_count >= MAX_LISTED_STUBS)
        return;
    memcpy(seen[seen_count], nid, NID_LENGTH);
    seen[seen_count][NID_LENGTH] = 0;
    seen_count++;
    const char *name = nid_name(nid);
    printf("  stubbed: %-24s %s\n", library ? library : "?", name ? name : nid);
}

/* Binds an import: OrbisPort's own HLE first, then the GPU library (GnmDriver, VideoOut,
 * AvPlayer, event queues), then the game's own modules, then a logging stub. */
static uint64_t resolve(const Module *m, const Sym *s, const char *library, void *context)
{
    (void)m;
    (void)context;
    char nid[NID_LENGTH + 1];
    memcpy(nid, s->name, NID_LENGTH);
    nid[NID_LENGTH] = 0;
    int is_data = s->type == STT_OBJECT;
    const HleSymbol *h = hle_find(nid);
    if (h && (int)h->entry->is_data == is_data) {
        bound.hle++;
        return (uint64_t)(uintptr_t)h->entry->address;
    }
    if (!is_data && library) {
        char scoped[96];
        snprintf(scoped, sizeof(scoped), "%s#%s", nid, library);
        uint64_t g = gpu_resolve(scoped);
        if (g) {
            bound.gpu++;
            return g;
        }
    }
    uint64_t native = find_native_export(nid, library);
    if (native) {
        bound.native++;
        return native;
    }
    if (is_data) {
        bound.stub_data++;
        return stub_data(nid, library);
    }
    bound.stub_fn++;
    if (list_stubs)
        list_stub_once(nid, library);
    return stub_function(nid, library);
}

/* Adds a loaded module to the list; the main module is remembered. */
static void register_module(Module *m, int is_main)
{
    m->is_main = is_main;
    modules[module_count++] = m;
    if (is_main)
        main_module = m;
}

/* Frees a module that failed to load; for the main module the process ends (exit code 10). */
static void module_failed(Module *m, int is_main)
{
    free(m);
    if (is_main)
        exit(10);
}

/* Loads `file` from a game folder (eboot.bin from the folder, the rest from sce_module/). */
static void add_module(const char *folder, const char *file, int is_main)
{
    if (module_count >= MAX_MODULES)
        return;
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s%s", folder, is_main ? "" : "sce_module/", file);
    Module *m = calloc(1, sizeof(Module));
    if (module_open(m, path, file))
        module_failed(m, is_main);
    else
        register_module(m, is_main);
}

/* ORBIS_DUMP_MODULES=1: writes a module file as read from the package to
 * <user_dir>/temp/modules/<file> (for disassembling guest code offline; OrbisPort never reads it). */
static void user_dir_path(char *out, size_t size);
static void dump_module(const char *file, const void *data, size_t size)
{
    if (!env_flag("ORBIS_DUMP_MODULES", 0))
        return;
    char user_dir[1024], temp_dir[1100], mod_dir[1100], out[1200];
    user_dir_path(user_dir, sizeof(user_dir));
    CreateDirectoryA(user_dir, NULL);
    snprintf(temp_dir, sizeof(temp_dir), "%s\\temp", user_dir);
    CreateDirectoryA(temp_dir, NULL);
    snprintf(mod_dir, sizeof(mod_dir), "%s\\modules", temp_dir);
    CreateDirectoryA(mod_dir, NULL);
    snprintf(out, sizeof(out), "%s\\%s", mod_dir, file);
    FILE *f = fopen(out, "wb");
    if (!f)
        return;
    fwrite(data, 1, size, f);
    fclose(f);
    printf("Module dump: %s (%zu bytes)\n", out, size);
}

/* Loads a module from the mounted package. */
static void add_module_pkg(const char *guest_path, const char *file, int is_main)
{
    if (module_count >= MAX_MODULES)
        return;
    void *data = NULL;
    size_t size = 0;
    if (pkg_vfs_read_file(guest_path, &data, &size) != 0 || !data) {
        if (is_main) {
            fprintf(stderr, "Failed to read main module %s from PKG\n", guest_path);
            exit(10);
        }
        return;
    }
    dump_module(file, data, size);
    Module *m = calloc(1, sizeof(Module));
    int failed = module_open_memory(m, data, size, file);
    free(data);
    if (failed)
        module_failed(m, is_main);
    else
        register_module(m, is_main);
}

/* Whether load pass `pass` takes the package module at `path` (file `name`): libc.prx, then
 * libSceFios2.prx (as the PS4 loads them), then the rest of sce_module, then modules elsewhere
 * under /app0. */
static int pass_takes(int pass, const char *path, const char *name)
{
    static const char *const first[] = {"libc.prx", "libSceFios2.prx"};
    const int in_sce_module = !_strnicmp(path, "/app0/sce_module/", 17);
    if (pass < 2)
        return in_sce_module && !_stricmp(name, first[pass]);
    return pass == 2 ? in_sce_module : 1;
}

/* A module outside sce_module: the game starts it itself with sceKernelLoadStartModule and passes
 * arguments (Hollow Knight's plugin reads *argp in its module start), so it is linked now and
 * started by the game's call (hle/libkernel/module_mgr.c). ORBIS_APP_MODULES_START_AT_BOOT=1
 * starts it here without arguments instead. */
static void defer_app_module(Module *m, const char *path)
{
    const int at_boot = env_flag("ORBIS_APP_MODULES_START_AT_BOOT", 0);
    m->deferred_start = !at_boot;
    printf("Module %s: outside sce_module, linked at start, %s\n", path,
           at_boot ? "started at boot" : "started when the game loads it");
}

/* The game's own modules from the package, in the PS4's order (see pass_takes). */
static void add_bundled_modules_pkg(void)
{
    char paths[MAX_MODULES][256];
    int count = pkg_vfs_list_modules(paths, MAX_MODULES);
    for (int pass = 0; pass < MODULE_PASSES; ++pass) {
        for (int i = 0; i < count; ++i) {
            if (!paths[i][0])
                continue;
            const char *slash = strrchr(paths[i], '/');
            const char *name = slash ? slash + 1 : paths[i];
            if (!pass_takes(pass, paths[i], name))
                continue;
            const int before = module_count;
            add_module_pkg(paths[i], name, 0);
            if (pass == MODULE_PASSES - 1 && module_count > before)
                defer_app_module(modules[module_count - 1], paths[i]);
            paths[i][0] = '\0';
        }
    }
}

/* 1 when `name` is among the first `count` entries of `seen` (case-insensitive). */
static int name_seen(char seen[][64], int count, const char *name)
{
    for (int i = 0; i < count; ++i)
        if (!_stricmp(seen[i], name))
            return 1;
    return 0;
}

/* The sce_module .prx files of a game folder, the update folder first: libc.prx and
 * libSceFios2.prx first (as the PS4), then every other .prx not loaded yet. */
static void add_bundled_modules(const char *base, const char *update)
{
    static const char *const first[] = {"libc.prx", "libSceFios2.prx"};
    const char *folders[2] = {update, base};
    char seen[MAX_MODULES][64];
    int nseen = 0;
    for (int k = 0; k < 2; ++k) {
        for (int f = 0; f < 2; ++f) {
            char path[1024];
            if (!folders[f])
                continue;
            snprintf(path, sizeof(path), "%s/sce_module/%s", folders[f], first[k]);
            if (!file_exists(path))
                continue;
            add_module(folders[f], first[k], 0);
            snprintf(seen[nseen++], 64, "%s", first[k]);
            break;
        }
    }
#ifdef _WIN32
    for (int f = 0; f < 2; ++f) {
        char pattern[1024];
        WIN32_FIND_DATAA fd;
        if (!folders[f])
            continue;
        snprintf(pattern, sizeof(pattern), "%s/sce_module/*.prx", folders[f]);
        HANDLE h = FindFirstFileA(pattern, &fd);
        if (h == INVALID_HANDLE_VALUE)
            continue;
        do {
            if (name_seen(seen, nseen, fd.cFileName) || nseen >= MAX_MODULES)
                continue;
            snprintf(seen[nseen++], 64, "%s", fd.cFileName);
            add_module(folders[f], fd.cFileName, 0);
        } while (FindNextFileA(h, &fd));
        FindClose(h);
    }
#endif
}

/* The exit handler the game's entry receives. */
static ORBIS_ABI void guest_exit(void)
{
    trace_report("the game called its exit handler");
    fflush(stdout);
    exit(0);
}

/* Runs the initializer of every module the loader starts (not the main one, not the ones the
 * game starts itself). */
static void start_module_initializers(void)
{
    for (int i = 0; i < module_count; ++i) {
        Module *m = modules[i];
        if (m->is_main || !m->has_init || m->deferred_start)
            continue;
        printf("Starting %s (init at +0x%llx)\n", m->file, (unsigned long long)m->init_vaddr);
        fflush(stdout);
        m->started = 1;
        int result = ((ModuleInit)(m->base + m->init_vaddr))(0, NULL, NULL);
        printf("%s initializer returned %d\n", m->file, result);
    }
}

/* The guest main thread: module initializers, then the game's entry with argv "/app0/eboot.bin". */
static void run_guest(void)
{
    thread_attach_main();
    start_module_initializers();
    struct {
        uint64_t argc;
        const char *argv[2];
    } params = {1, {"/app0/eboot.bin", NULL}};
    printf("Entering %s at +0x%llx\n", main_module->file, (unsigned long long)main_module->entry);
    fflush(stdout);
    ((Entry)(main_module->base + main_module->entry))(&params, guest_exit);
    trace_report("the game's entry function returned");
}

#ifdef _WIN32
/* Host thread procedure of the guest main thread. */
static DWORD WINAPI guest_thread(LPVOID unused)
{
    (void)unused;
    run_guest();
    return 0;
}
#else
/* Host thread procedure of the guest main thread. */
static void *guest_thread(void *unused)
{
    (void)unused;
    run_guest();
    return NULL;
}
#endif

/* Prints the command line help. */
static void usage(void)
{
    puts("usage: orbisport <game folder | game.pkg> [--update <folder | patch.pkg>] [--check] "
         "[--stubs log|stop] [--timeout seconds]\n"
         "  --check    link only: report what is implemented, native or stubbed, then exit\n"
         "  --stubs    log (default): unimplemented functions log their first call and return 0\n"
         "             stop: stop at the first unimplemented function the game calls\n"
         "  --timeout  stop the run after this many seconds and print the trace (0 = never)");
}

/* Strips trailing directory separators in place (preserving root paths such as "D:\"). */
static char *strip_trailing_seps(char *path)
{
    size_t n = strlen(path);
    while (n > 1 && (path[n - 1] == '\\' || path[n - 1] == '/')) {
        if (n == 3 && path[1] == ':')
            break;
        path[--n] = '\0';
    }
    return path;
}

/* Parses the command line. Returns 0, or -1 for usage errors. */
static int parse_options(int argc, char **argv, Options *opt)
{
    memset(opt, 0, sizeof(*opt));
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--update") && i + 1 < argc)
            opt->update = strip_trailing_seps(argv[++i]);
        else if (!strcmp(argv[i], "--check"))
            opt->check = list_stubs = 1;
        else if (!strcmp(argv[i], "--stubs") && i + 1 < argc)
            trace_stop_on_stub = !strcmp(argv[++i], "stop");
        else if (!strcmp(argv[i], "--timeout") && i + 1 < argc)
            opt->timeout = (unsigned)atoi(argv[++i]);
        else if (argv[i][0] != '-' && !opt->base)
            opt->base = strip_trailing_seps(argv[i]);
        else
            return -1;
    }
    return opt->base ? 0 : -1;
}

/* The user data folder (saves, temp0, download0): "user" next to orbisport.exe. */
static void user_dir_path(char *out, size_t size)
{
#ifdef _WIN32
    GetModuleFileNameA(NULL, out, (DWORD)size);
    char *slash = strrchr(out, '\\');
    if (slash)
        *slash = 0;
    strncat(out, "\\user", size - strlen(out) - 1);
#else
    snprintf(out, size, "user");
#endif
}

/* Mounts the base and update packages when either argument is a .pkg. */
static void mount_packages(const Options *opt)
{
    if (!pkg_is_pkg(opt->base) && !(opt->update && pkg_is_pkg(opt->update)))
        return;
    pkg_vfs_init(opt->base, opt->update);
    atexit(pkg_vfs_shutdown);
}

/* Takes the title id from the loaded param.sfo and prints the game line under `label`. */
static void adopt_sfo_identity(const char *label)
{
    const char *id = sfo_string("TITLE_ID");
    const char *version = sfo_string("APP_VER");
    const char *title = sfo_string("TITLE");
    if (id)
        snprintf(title_id, sizeof(title_id), "%s", id);
    printf("%s: %s %s %s\n", label, title_id, version ? version : "?", title ? title : "");
}

/* Reads param.sfo from the mounted packages, else from the update or base folder. */
static void read_game_identity(const Options *opt)
{
    void *data = NULL;
    size_t size = 0;
    if (pkg_vfs_active() && pkg_vfs_read_sfo(&data, &size) == 0 && data) {
        if (sfo_load_memory(data, size) == 0)
            adopt_sfo_identity("Game (PKG)");
        free(data);
    }
    if (strcmp(title_id, "UNKNOWN"))
        return;
    char path[1100];
    snprintf(path, sizeof(path), "%s/sce_sys/param.sfo", opt->update ? opt->update : opt->base);
    if (sfo_load(path) == 0)
        adopt_sfo_identity("Game");
}

/* Starts the runtime services. The TEB slot is claimed first, before anything else can take it
 * (graphics drivers take many); the memory watcher starts here rather than on its first use,
 * which can be inside the fault handler. */
static void start_runtime(void)
{
    tls_tcb_displacement();
    hle_init();
    profiler_start();
    freeze_watchdog_start();
    kernel_boot_init();
    if (memmap_log_is_enabled()) {
        memmap_log_init();
        printf("Memory map logging: ON\n");
    }
    memwatch_enabled();
    printf("OrbisPort loader: %zu HLE symbols registered\n", hle_count());
}

/* ORBIS_DUMP_EBOOT=<file>: writes /app0/eboot.bin out of the package as stored (for
 * disassembling guest code offline). Returns 1 when it ran (the loader then stops). */
static int dump_eboot(const char *path)
{
    const PkgVirtualFile *pvf = pkg_vfs_active() ? pkg_vfs_lookup("/app0/eboot.bin") : NULL;
    if (!pvf)
        return 0;
    FILE *out = fopen(path, "wb");
    uint8_t *chunk = malloc(DUMP_CHUNK);
    uint64_t done = 0;
    while (out && chunk && done < pvf->size) {
        uint64_t left = pvf->size - done;
        int64_t n = pkg_vfs_read(pvf, chunk, left < DUMP_CHUNK ? left : DUMP_CHUNK, done);
        if (n <= 0)
            break;
        fwrite(chunk, 1, (size_t)n, out);
        done += (uint64_t)n;
    }
    if (out)
        fclose(out);
    free(chunk);
    printf("Dumped eboot.bin: %llu of %llu bytes to %s\n", (unsigned long long)done,
           (unsigned long long)pvf->size, path);
    return 1;
}

/* Loads eboot.bin and the game's modules: from the package when it holds eboot.bin, else from
 * the folders (the update's eboot.bin first), plus any package modules. */
static void load_modules(const Options *opt)
{
    if (pkg_vfs_active() && pkg_vfs_lookup("/app0/eboot.bin")) {
        add_module_pkg("/app0/eboot.bin", "eboot.bin", 1);
        add_bundled_modules_pkg();
        return;
    }
    char eboot[1024];
    snprintf(eboot, sizeof(eboot), "%s/eboot.bin", opt->update ? opt->update : opt->base);
    if (opt->update && !file_exists(eboot))
        snprintf(eboot, sizeof(eboot), "%s/eboot.bin", opt->base);
    add_module(opt->update && strstr(eboot, opt->update) == eboot ? opt->update : opt->base,
               "eboot.bin", 1);
    add_bundled_modules(opt->base, opt->update);
    if (pkg_vfs_active())
        add_bundled_modules_pkg();
}

/* Maps every module (TLS indices: 1 for the main module, 2.. for the others) and collects the
 * exports of the non-main ones. Returns 0 or -1. */
static int map_modules(void)
{
    int next_tls = 2;
    for (int i = 0; i < module_count; ++i) {
        Module *m = modules[i];
        if (m->tls_memsz)
            m->tls_index = m->is_main ? 1 : next_tls++;
        if (module_map(m))
            return -1;
        if (!m->is_main)
            module_collect_exports(m);
        printf("Loaded %-20s type 0x%04x  %6.1f MiB at %p  exports %d%s\n", m->file, m->elf_type,
               m->image_size / 1048576.0, (void *)m->base, m->nexports,
               m->tls_memsz ? "  (TLS)" : "");
    }
    return 0;
}

/* Starts the GPU library before linking (its functions bind like any other import). The SDK
 * version is the fourth dword of the process parameters (size, magic, entries, sdk). */
static void start_gpu(const char *user_dir)
{
    uint32_t sdk = 0, attributes = 0;
    if (main_module->procparam_vaddr)
        g_procparam = main_module->base + main_module->procparam_vaddr;
    if (g_procparam)
        memcpy(&sdk, (uint8_t *)g_procparam + 16, 4);
    sfo_int("ATTRIBUTE", &attributes);
    const char *title = sfo_string("TITLE");
    gpu_start(title ? title : "OrbisPort", title_id, user_dir, sdk, attributes,
              sfo_string("APP_VER"));
}

/* Rewrites the `mov rax, fs:[0]` loads in a module's executable segments; returns the count. */
static uint64_t patch_tls_loads(Module *m)
{
    uint64_t patched = 0;
    for (int p = 0; p < m->phnum; ++p)
        if (m->ph[p].type == PT_LOAD && (m->ph[p].flags & PF_X))
            patched += tls_patch_fs_loads(m->base + m->ph[p].vaddr, m->ph[p].filesz);
    return patched;
}

/* Registers a module's TLS template (static for the main module, dynamic for the others). */
static void register_tls(const Module *m)
{
    if (!m->tls_memsz)
        return;
    if (m->is_main)
        tls_set_main_template(m->base + m->tls_vaddr, m->tls_filesz, m->tls_memsz, m->tls_align);
    else
        tls_set_module_template(m->tls_index, m->base + m->tls_vaddr, m->tls_filesz, m->tls_memsz);
}

/* Relocates every module, rewrites its fs:[0] loads and SSE4a instructions and registers its TLS
 * template. Returns 0 or -1. */
static int link_modules(void)
{
    for (int i = 0; i < module_count; ++i) {
        Module *m = modules[i];
        RelocStats st = {0};
        if (module_relocate(m, resolve, NULL, &st))
            return -1;
        uint64_t tls_loads = patch_tls_loads(m);
        uint64_t sse4a = sse4a_patch_module(m);
        printf("Linked %-20s relocations: %llu relative, %llu local, %llu imports, %llu TLS%s; "
               "fs:[0] loads rewritten %llu; SSE4a rewritten %llu\n",
               m->file, (unsigned long long)st.relative, (unsigned long long)st.symbolic,
               (unsigned long long)st.imported,
               (unsigned long long)(st.tls_mod + st.tls_off + st.tls_tp),
               st.unsupported ? " (UNSUPPORTED TYPES!)" : "", (unsigned long long)tls_loads,
               (unsigned long long)sse4a);
        register_tls(m);
    }
    printf("Imports bound: %llu to OrbisPort HLE, %llu to the GPU library, %llu to the game's own "
           "modules, %llu stubbed functions, %llu stubbed data\n",
           (unsigned long long)bound.hle, (unsigned long long)bound.gpu,
           (unsigned long long)bound.native, (unsigned long long)bound.stub_fn,
           (unsigned long long)bound.stub_data);
    return 0;
}

/* Runs the guest main thread on a 16 MiB stack, committed up front (guest code has no stack
 * probes), and waits for it or for `timeout` seconds (0 = forever). Returns the exit code. */
static int run_guest_thread(unsigned timeout)
{
#ifdef _WIN32
    HANDLE thread = CreateThread(NULL, GUEST_STACK_SIZE, guest_thread, NULL, 0, NULL);
    if (!thread) {
        fputs("STOP: cannot create the guest main thread\n", stderr);
        return 13;
    }
    DWORD waited = WaitForSingleObject(thread, timeout ? timeout * 1000u : INFINITE);
    if (waited == WAIT_TIMEOUT) {
        trace_dump_recent();
        trace_report("timeout");
        fflush(stdout);
        memmap_log_flush();
        memmap_usage_dump();
        watch_writes_report();
        ExitProcess(4);
    }
#else
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, GUEST_STACK_SIZE);
    pthread_t thread;
    pthread_create(&thread, &attr, guest_thread, NULL);
    if (timeout) {
        sleep(timeout);
        trace_report("timeout");
        fflush(stdout);
        _exit(4);
    }
    pthread_join(thread, NULL);
#endif
    watch_writes_report();
    fflush(stdout);
    return 0;
}

/* Exit codes: 1 usage, 10 main module not loadable, 11 mapping failed, 12 linking failed,
 * 13 no guest thread, 4 timeout. --check exits without destructors (GPU threads may be
 * running). */
int main(int argc, char **argv)
{
    setup_log();
    Options opt;
    if (parse_options(argc, argv, &opt)) {
        usage();
        return 1;
    }
    g_app0 = opt.base;
    char user_dir[1024];
    user_dir_path(user_dir, sizeof(user_dir));
    file_configure(opt.base, opt.update, user_dir);
    mount_packages(&opt);
    read_game_identity(&opt);
    game_config_apply(title_id);
    runtime_read_disabled_optimizations();
    start_runtime();
    const char *eboot_dump = getenv("ORBIS_DUMP_EBOOT");
    if (eboot_dump && dump_eboot(eboot_dump))
        return 0;
    load_modules(&opt);
    if (map_modules())
        return 11;
    start_gpu(user_dir);
    if (link_modules())
        return 12;
    patches_apply(main_module, title_id);
    stubs_finish();
    for (int i = 0; i < module_count; ++i)
        module_protect(modules[i]);
    crash_install(modules, module_count);
    fflush(stdout);
    if (opt.check) {
        fflush(NULL);
        _exit(0);
    }
    return run_guest_thread(opt.timeout);
}
