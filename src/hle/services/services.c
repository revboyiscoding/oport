// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Ported from SpartanPort (GPL-2.0-or-later). Changes after porting are noted where they are
 * made. */
/* System services for an offline, single-user console:
 *   - one local user (id 1) who is logged in but not signed in to PSN;
 *   - network cable unplugged: NetCtl disconnected, sockets unavailable;
 *   - common dialogs complete immediately (no UI is drawn yet);
 *   - the whole package is installed (PlayGo reports every chunk local).
 * Every entry here is an explicit contract; unknown functions still stop. */
#include "common/orbis_export.h"
#include "common/port_compat.h"
#include "ui_shim.h"
#include "runtime/runtime.h"
#include "hle/libSceSaveData/savedata.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#endif

ORBIS_ORIGIN("ported:spartanport")

/* The single user and the error codes these services return. */
#define USER_ID                1
#define USER_NAME              "Player"
#define ORBIS_OK               0
#define USER_INVALID_ARGUMENT  ((int32_t)0x80960005)
#define USER_NO_EVENT          ((int32_t)0x80960007)
#define SYSTEM_NO_EVENT        ((int32_t)0x80A10004)
#define SYSTEM_PARAMETER       ((int32_t)0x80A10003)
#define NET_CTL_NOT_CONNECTED  ((int32_t)0x80412108)
#define NET_CTL_INVALID_ADDR   ((int32_t)0x80412107)
#define NP_SIGNED_OUT          ((int32_t)0x80550006)
#define NP_INVALID_ARGUMENT    ((int32_t)0x80550003)
#define NET_ENETUNREACH        ((int32_t)0x80410133)
#define NET_EINVAL             ((int32_t)0x80410116)
#define HTTP_NETWORK           ((int32_t)0x80431063)
#define DIALOG_NOT_INITIALIZED ((int32_t)0x80B80003)
#define PLAYGO_BAD_HANDLE      ((int32_t)0x80B20009)
#define PLAYGO_BAD_POINTER     ((int32_t)0x80B2000A)
#define PLAYGO_BAD_SIZE        ((int32_t)0x80B2000B)
#define PLAYGO_BAD_CHUNK       ((int32_t)0x80B2000C)
#define AUDIO_IN_NOT_OPENED    ((int32_t)0x80260109)
#define TROPHY_INVALID         ((int32_t)0x80551604)
#define USER_BUFFER_TOO_SHORT  ((int32_t)0x8096000a)
#define HTTP_INVALID_VALUE     ((int32_t)0x80431077)
#define NP_UTIL_NOT_MATCH      ((int32_t)0x80550609)
#define VOICE_INVALID_ARGUMENT ((int32_t)0x8029000b)

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static int next_id = 1;

/* A new id for an object the game creates (pools, contexts, requests, ports). */
static int new_id(void)
{
    pthread_mutex_lock(&lock);
    int id = next_id++;
    pthread_mutex_unlock(&lock);
    return id;
}

/* A "Runtime:" log line. */
static void note(const char *what)
{
    printf("Runtime: %s\n", what);
}

/* Success, for calls that need no work here (whatever their arguments). */
static ORBIS_ABI int32_t ok_void(void)
{
    return 0;
}

/* A new id, for library initializations and object creations that need no state here (whatever
 * their arguments). */
static ORBIS_ABI int32_t lib_init_id(void)
{
    return new_id();
}

/* ---- UserService ---- */
static int login_event_pending = 1;

/* sceUserServiceInitialize: user 1 is logged in. */
static ORBIS_ABI int32_t user_initialize(const void *params)
{
    (void)params;
    note("UserService initialized (user 1 logged in)");
    return 0;
}

/* sceUserServiceGetInitialUser. */
static ORBIS_ABI int32_t user_initial(int32_t *id)
{
    if (!id)
        return USER_INVALID_ARGUMENT;
    *id = USER_ID;
    return 0;
}

/* sceUserServiceGetLoginUserIdList: user 1, the other three slots empty. */
static ORBIS_ABI int32_t user_list(int32_t *ids)
{
    if (!ids)
        return USER_INVALID_ARGUMENT;
    ids[0] = USER_ID;
    ids[1] = ids[2] = ids[3] = -1;
    return 0;
}

/* sceUserServiceGetUserName. */
static ORBIS_ABI int32_t user_name(int32_t id, char *name, uint64_t size)
{
    if (id != USER_ID || !name)
        return USER_INVALID_ARGUMENT;
    if (sizeof USER_NAME > size)
        return USER_BUFFER_TOO_SHORT;
    strcpy(name, USER_NAME);
    return 0;
}

/* sceUserServiceGetEvent: user 1's LOGIN once, then no events. */
static ORBIS_ABI int32_t user_event(int32_t *event)
{
    if (!event)
        return USER_INVALID_ARGUMENT;
    pthread_mutex_lock(&lock);
    int pending = login_event_pending;
    login_event_pending = 0;
    pthread_mutex_unlock(&lock);
    if (!pending)
        return USER_NO_EVENT;
    event[0] = 0;
    event[1] = USER_ID;
    return 0;
}

/* ---- SystemService ---- */

/* The system language: ORBIS_LANGUAGE (OrbisPort), default 1 (English US; 8 is Russian). */
static int language(void)
{
    const char *v = getenv("ORBIS_LANGUAGE");
    return v ? atoi(v) : 1;
}

/* The host's UTC offset in minutes. */
static int32_t utc_offset_minutes(void)
{
    return (int32_t)(compat_utc_offset(time(NULL)) / 60);
}

/* sceSystemServiceParamGetInt: 1 language, 2 date format (1: DD/MM/YYYY), 3 time format (1:
 * 24-hour), 4 time zone (minutes), 5 summer time (0), 7 parental level (0: off), 1000 enter button
 * (1: cross). Any other parameter is a STOP (exit 21). */
static ORBIS_ABI int32_t system_param(int32_t id, int32_t *value)
{
    if (!value)
        return SYSTEM_PARAMETER;
    switch (id) {
    case 1:
        *value = language();
        break;
    case 2:
    case 3:
    case 1000:
        *value = 1;
        break;
    case 4:
        *value = utc_offset_minutes();
        break;
    case 5:
    case 7:
        *value = 0;
        break;
    default:
        fprintf(stderr, "STOP: unsupported system parameter %d\n", id);
        exit(21);
    }
    return 0;
}

/* sceSystemServiceGetStatus: no events, no overlay, in the foreground, normal CPU mode. */
static ORBIS_ABI int32_t system_status(unsigned char *status)
{
    if (!status)
        return SYSTEM_PARAMETER;
    memset(status, 0, 12);
    return 0;
}

/* sceSystemServiceReceiveEvent: no events. */
static ORBIS_ABI int32_t system_event(void *event)
{
    (void)event;
    return SYSTEM_NO_EVENT;
}

/* sceSystemServiceHideSplashScreen. */
static ORBIS_ABI int32_t hide_splash(void)
{
    note("SystemService: splash screen hidden");
    return 0;
}

/* sceSystemServiceGetDisplaySafeAreaInfo: the full screen. */
static ORBIS_ABI int32_t safe_area(float *info)
{
    if (!info)
        return SYSTEM_PARAMETER;
    *info = 1.0f;
    return 0;
}

/* sceSystemServiceLaunchWebBrowser: ignored (offline). */
static ORBIS_ABI int32_t launch_browser(void)
{
    note("SystemService: web browser request ignored (offline)");
    return 0;
}

/* sceSystemServiceParamGetString: an empty string. */
static ORBIS_ABI int32_t system_param_string(int32_t id, char *buf, uint64_t size)
{
    if (!buf || size == 0)
        return SYSTEM_PARAMETER;
    buf[0] = '\0';
    return 0;
}

/* ---- NetCtl / Net / Http / Ssl: no network ---- */
static int32_t net_errno;

/* sceNetErrnoLoc. */
static ORBIS_ABI int32_t *net_errno_loc(void)
{
    return &net_errno;
}

/* Socket calls: the network is unreachable (errno 51). */
static ORBIS_ABI int32_t net_unreachable(void)
{
    net_errno = 51;
    return NET_ENETUNREACH;
}

/* sceNetHtons. */
static ORBIS_ABI uint16_t net_htons(uint16_t v)
{
    return htons(v);
}

/* sceNetNtohs. */
static ORBIS_ABI uint16_t net_ntohs(uint16_t v)
{
    return ntohs(v);
}

/* sceNetHtonl. */
static ORBIS_ABI uint32_t net_htonl(uint32_t v)
{
    return htonl(v);
}

/* sceNetNtohl. */
static ORBIS_ABI uint32_t net_ntohl(uint32_t v)
{
    return ntohl(v);
}

/* sceNetInetPton: IPv4 (af 2) only, else EINVAL (errno 47). */
static ORBIS_ABI int32_t net_pton(int af, const char *src, void *dst)
{
    if (af != 2) {
        net_errno = 47;
        return NET_EINVAL;
    }
    return inet_pton(AF_INET, src, dst);
}

/* sceNetInetNtop: IPv4 (af 2) only, else NULL (errno 47). */
static ORBIS_ABI const char *net_ntop(int af, const void *src, char *dst, uint32_t size)
{
    if (af != 2) {
        net_errno = 47;
        return NULL;
    }
    return inet_ntop(AF_INET, src, dst, size);
}

/* sceNetCtlGetState: disconnected. */
static ORBIS_ABI int32_t netctl_state(int32_t *state)
{
    if (!state)
        return NET_CTL_INVALID_ADDR;
    *state = 0;
    return 0;
}

/* sceNetCtlGetInfo: not connected. */
static ORBIS_ABI int32_t netctl_info(int code, void *info)
{
    (void)code;
    (void)info;
    return NET_CTL_NOT_CONNECTED;
}

/* sceNetCtlRegisterCallback (and its NpToolkit version): an id; the callback is never called. */
static ORBIS_ABI int32_t netctl_register(void *cb, void *arg, int32_t *cid)
{
    (void)cb;
    (void)arg;
    if (!cid)
        return NET_CTL_INVALID_ADDR;
    *cid = new_id();
    return 0;
}

/* sceNetCtlGetNatInfo: STUN failed, NAT type 3, no mapped address. */
static ORBIS_ABI int32_t netctl_nat(uint32_t *info)
{
    if (!info)
        return NET_CTL_INVALID_ADDR;
    info[1] = 0;
    info[2] = 3;
    info[3] = 0;
    return 0;
}

/* HTTP transfers and queries: the network is down. Objects are created (lib_init_id) so setup
 * code proceeds; any transfer fails as unplugged. */
static ORBIS_ABI int32_t http_fail(void)
{
    return HTTP_NETWORK;
}

/* sceHttpCreateEpoll: a handle. */
static ORBIS_ABI int32_t http_epoll(int32_t ctx, void **handle)
{
    (void)ctx;
    if (!handle)
        return HTTP_INVALID_VALUE;
    *handle = (void *)(uintptr_t)(0x100 + new_id());
    return 0;
}

/* sceHttpWaitRequest: waits out the timeout (microseconds); no events, as nothing is in flight. */
static ORBIS_ABI int32_t http_wait(void *handle, void *events, int32_t max, int64_t timeout)
{
    (void)handle;
    (void)events;
    (void)max;
#ifdef _WIN32
    if (timeout > 0)
        compat_sleep_ns((uint64_t)timeout * 1000);
#else
    if (timeout > 0) {
        struct timespec t = {timeout / 1000000, (timeout % 1000000) * 1000};
        nanosleep(&t, NULL);
    }
#endif
    return 0;
}

/* ---- NP (PSN): signed out ---- */

/* sceNpGetState: SIGNED_OUT (1). */
static ORBIS_ABI int32_t np_state(int32_t user, int32_t *state)
{
    if (!state)
        return NP_INVALID_ARGUMENT;
    (void)user;
    *state = 1;
    return 0;
}

/* User and online queries: signed out. */
static ORBIS_ABI int32_t np_signed_out(void)
{
    return NP_SIGNED_OUT;
}

/* Asynchronous NP requests: done, with SIGNED_OUT as their result. */
static ORBIS_ABI int32_t np_poll(int32_t request, int32_t *result)
{
    (void)request;
    if (result)
        *result = NP_SIGNED_OUT;
    return 0;
}

/* sceNpCmpNpId / sceNpCmpOnlineId: the first 16 bytes compared. */
static ORBIS_ABI int32_t np_compare(const void *a, const void *b)
{
    if (!a || !b)
        return NP_INVALID_ARGUMENT;
    return memcmp(a, b, 16) ? NP_UTIL_NOT_MATCH : 0;
}

/* ---- Voice chat: ports exist, carry no audio ---- */

/* sceVoiceCreatePort: a port id. */
static ORBIS_ABI int32_t voice_port(void *param, uint32_t *port)
{
    (void)param;
    if (!port)
        return VOICE_INVALID_ARGUMENT;
    *port = (uint32_t)new_id();
    return 0;
}

/* sceVoiceReadFromOPort: nothing to read. */
static ORBIS_ABI int32_t voice_read(uint32_t port, void *data, uint32_t *size)
{
    (void)port;
    (void)data;
    if (size)
        *size = 0;
    return 0;
}

/* sceVoiceGetPortInfo: type and state zero (unconnected), no bytes available. */
static ORBIS_ABI int32_t voice_info(uint32_t port, uint32_t *info)
{
    (void)port;
    if (!info)
        return VOICE_INVALID_ARGUMENT;
    memset(info, 0, 40);
    return 0;
}

/* ---- Common dialogs: nothing is displayed; an opened dialog finishes. ---- */
/* A common dialog: name, initialized, status (DIALOG_*) and the button of its result. */
typedef struct {
    const char *name;
    int initialized, status;
    uint32_t button;
} Dialog;
static Dialog dialogs[] = {{"CommonDialog", 0, 0, 0},     {"MsgDialog", 0, 0, 0},
                           {"SaveDataDialog", 0, 0, 0},   {"NpProfileDialog", 0, 0, 0},
                           {"NpCommerceDialog", 0, 0, 0}, {"ImeDialog", 0, 0, 0},
                           {"ErrorDialog", 0, 0, 0}};
/* Dialog status values and errors. */
#define DIALOG_RUNNING       2
#define DIALOG_FINISHED      3
#define DIALOG_NOT_FINISHED  ((int32_t)0x80B80005)
#define DIALOG_PARAM_INVALID ((int32_t)0x80B8000A)
#define DIALOG_NOT_RUNNING   ((int32_t)0x80B8000B)
#define DIALOG_ARG_NULL      ((int32_t)0x80B8000D)
#define DIALOG_NOT_SUPPORTED ((int32_t)0x80B8000F)
/* Initializes dialog i. */
static int32_t dialog_init(int i)
{
    if (dialogs[i].initialized)
        return (int32_t)0x80B80004;
    dialogs[i].initialized = 1;
    dialogs[i].status = 1;
    return 0;
}
/* Opens dialog i: it finishes at once with OK / YES. */
static int32_t dialog_open(int i)
{
    if (!dialogs[i].initialized)
        return DIALOG_NOT_INITIALIZED;
    printf("Runtime: %s opened; completed immediately (no dialog UI yet)\n", dialogs[i].name);
    dialogs[i].status = DIALOG_FINISHED;
    dialogs[i].button = 1;
    return 0;
}
/* Opens dialog i as a progress bar, which shows the game's own work: it runs until the game closes
 * it. */
static int32_t dialog_open_progress(int i)
{
    if (!dialogs[i].initialized)
        return DIALOG_NOT_INITIALIZED;
    printf("Runtime: %s progress bar opened (runs until closed)\n", dialogs[i].name);
    dialogs[i].status = DIALOG_RUNNING;
    dialogs[i].button = 0;
    return 0;
}
/* Closes a running dialog. */
static int32_t dialog_close(int i)
{
    if (dialogs[i].status != DIALOG_RUNNING)
        return DIALOG_NOT_RUNNING;
    dialogs[i].status = DIALOG_FINISHED;
    return 0;
}
/* A progress bar value: only the default target (0) is accepted. */
static int32_t dialog_progress(int i, uint32_t target)
{
    if (dialogs[i].status != DIALOG_RUNNING)
        return DIALOG_NOT_RUNNING;
    return target ? DIALOG_PARAM_INVALID : 0;
}
/* Result: result (OK), button, reserved; SaveDataDialog's begins with the mode. */
static int32_t dialog_result(int i, unsigned char *out, size_t offset)
{
    if (dialogs[i].status != DIALOG_FINISHED)
        return DIALOG_NOT_FINISHED;
    if (!out)
        return DIALOG_ARG_NULL;
    uint32_t values[2] = {0, dialogs[i].button};
    memcpy(out + offset, values, 8);
    return 0;
}
/* Dialog i's status. */
static int32_t dialog_status(int i)
{
    return dialogs[i].status;
}
/* Terminates dialog i. */
static int32_t dialog_term(int i)
{
    if (!dialogs[i].initialized)
        return DIALOG_NOT_INITIALIZED;
    dialogs[i].initialized = 0;
    dialogs[i].status = 0;
    return 0;
}
/* Initialize / open / status / terminate of a dialog with nothing of its own. */
#define DIALOG(tag, i)                                                                             \
    static ORBIS_ABI int32_t tag##_init(void)                                                      \
    {                                                                                              \
        return dialog_init(i);                                                                     \
    }                                                                                              \
    static ORBIS_ABI int32_t tag##_open(const void *p)                                             \
    {                                                                                              \
        (void)p;                                                                                   \
        return dialog_open(i);                                                                     \
    }                                                                                              \
    static ORBIS_ABI int32_t tag##_status(void)                                                    \
    {                                                                                              \
        return dialog_status(i);                                                                   \
    }                                                                                              \
    static ORBIS_ABI int32_t tag##_term(void)                                                      \
    {                                                                                              \
        return dialog_term(i);                                                                     \
    }

/* sceErrorDialogInitialize. */
static ORBIS_ABI int32_t errordlg_init(void)
{
    return dialog_init(6);
}

/* sceErrorDialogOpen: the error code goes to the log, with the eboot offset the game called from (the
 * guest calls through a jmp [rip+x] thunk, so the return address is in the caller), and the dialog
 * still answers at once. The parameter as Ghost of Tsushima passes it: u32 size (0x10), errorCode
 * @4, userId @8. */
static ORBIS_ABI int32_t errordlg_open(const unsigned char *p)
{
    const uint64_t ret = (uint64_t)(uintptr_t)__builtin_return_address(0);
    const uint64_t base = orbis_eboot_base();
    if (p) {
        int32_t code, user;
        memcpy(&code, p + 4, 4);
        memcpy(&user, p + 8, 4);
        printf("Runtime: ErrorDialog error code 0x%08x (user %d), called from ", (uint32_t)code,
               user);
        if (base && ret - base < orbis_eboot_size())
            printf("eboot.bin+0x%llx", (unsigned long long)(ret - base));
        else
            printf("0x%llx", (unsigned long long)ret);
        printf("; param:");
        for (int i = 0; i < 32; ++i)
            printf(" %02x", p[i]);
        printf("\n");
    }
    return dialog_open(6);
}
/* sceErrorDialogUpdateStatus / GetStatus. */
static ORBIS_ABI int32_t errordlg_status(void)
{
    return dialog_status(6);
}
/* sceErrorDialogTerminate. */
static ORBIS_ABI int32_t errordlg_term(void)
{
    return dialog_term(6);
}
/* sceErrorDialogClose. */
static ORBIS_ABI int32_t errordlg_close(void)
{
    return dialog_close(6);
}
/* Opens dialog i as a progress bar when the parameter's mode (at mode_offset) is progress_mode, else
 * as a finished dialog. OrbisMsgDialogParam: BaseParam (48 bytes), size, mode (2 = progress bar).
 * OrbisSaveDataDialogParam: BaseParam, int32 size, mode (5 = progress bar). */
static int32_t dialog_open_mode(int i, const unsigned char *param, size_t mode_offset,
                                uint32_t progress_mode)
{
    if (!param)
        return DIALOG_ARG_NULL;
    uint32_t mode;
    memcpy(&mode, param + mode_offset, 4);
    return mode == progress_mode ? dialog_open_progress(i) : dialog_open(i);
}
/* sceMsgDialogInitialize. */
static ORBIS_ABI int32_t msg_init(void)
{
    return dialog_init(1);
}
/* OrbisMsgDialogParam: BaseParam (48), size, mode @56 (1 user message, 2 progress bar, 3 system
 * message), userMsgParam @64 (buttonType @0, msg* @8), progBarParam @72 (msg* @8), sysMsgParam @80
 * (type @0). The text goes to the log so a run shows what the game asked (the dialog itself still
 * answers OK at once). Ported from HayatoG/iss_pc runtime_services.c (msg_log). */
static void msg_log(const unsigned char *p)
{
    if (!p)
        return;
    uint32_t mode;
    memcpy(&mode, p + 56, 4);
    const unsigned char *sub = NULL;
    if (mode == 1 || mode == 2) {
        memcpy(&sub, p + (mode == 1 ? 64 : 72), 8);
        const char *text = NULL;
        uint32_t kind = 0;
        if (sub) {
            memcpy(&kind, sub, 4);
            memcpy(&text, sub + 8, 8);
        }
        printf("Runtime: MsgDialog %s (type %u): \"%.200s\"\n",
               mode == 1 ? "user message" : "progress bar", kind, text ? text : "");
    } else if (mode == 3) {
        memcpy(&sub, p + 80, 8);
        uint32_t kind = 0;
        if (sub)
            memcpy(&kind, sub, 4);
        printf("Runtime: MsgDialog system message type %u\n", kind);
    } else {
        printf("Runtime: MsgDialog mode %u\n", mode);
    }
}
/* sceMsgDialogOpen: logged, then a progress bar or finished. */
static ORBIS_ABI int32_t msg_open(const unsigned char *p)
{
    msg_log(p);
    return dialog_open_mode(1, p, 56, 2);
}
/* sceMsgDialogUpdateStatus / GetStatus. */
static ORBIS_ABI int32_t msg_status(void)
{
    return dialog_status(1);
}
/* sceMsgDialogTerminate. */
static ORBIS_ABI int32_t msg_term(void)
{
    return dialog_term(1);
}
/* sceMsgDialogClose. */
static ORBIS_ABI int32_t msg_close(void)
{
    return dialog_close(1);
}
/* sceMsgDialogProgressBarSetValue. */
static ORBIS_ABI int32_t msg_progress(uint32_t target, uint32_t value)
{
    (void)value;
    return dialog_progress(1, target);
}
/* sceMsgDialogGetResult. */
static ORBIS_ABI int32_t msg_result(unsigned char *out)
{
    return dialog_result(1, out, 0);
}
/* SaveDataDialog. OrbisSaveDataDialogParam: BaseParam (48), size, mode @52, dispType @56,
 * animParam @64, items @72, ..., userData @112. SaveDialogItems: userId @0, titleId @8,
 * dirName @16 (32-byte names), dirNameNum @24, newItem @32 (title @0, icon @8, size @16), focusPos @40.
 * A list (mode 1) is shown for the player to choose; every other mode answers for the
 * first listed save. The result names the chosen save ("" = the new item). */
#define SAVE_MODE_LIST       1
#define SAVE_RESULT_CANCELED 1
/* The open save dialog: mode, result, type (1 save, 2 load, 3 delete), the game's user data, the
 * listed saves, whether a new save is offered, the choosing step (1 list, 2 overwrite question), the
 * chosen entry, and the new save's icon. */
static struct {
    uint32_t mode, result, type;
    void *user_data;
    char dirs[32][32];
    int dir_count, has_new, choosing, selected;
    unsigned char *new_icon;
    uint64_t new_icon_size;
} save_dialog;
/* The list's labels and icon paths, and the overwrite question. */
static char save_labels[33][2700], save_icons[33][720], save_question[2800];
/* The preview image path the game last used (savedata.c). */
static const char *save_preview_path;

/* Remembers the preview image path the game used, for the new save's icon. */
void runtime_savedata_preview_path(const char *path)
{
    save_preview_path = path;
}
/* A dialog text in the UI language: Portuguese for ORBIS_UI_LANGUAGE pt* (or, without it, the system
 * languages 7 and 17), else English. */
static const char *save_text(const char *english, const char *portuguese)
{
    const char *ui = getenv("ORBIS_UI_LANGUAGE");
    int pt = ui && *ui ? !strncmp(ui, "pt", 2) : language() == 7 || language() == 17;
    return pt ? portuguese : english;
}
/* Save texts as UTF-8: older saves contain single-byte accents, so valid UTF-8 is kept and other
 * bytes converted (control characters become '?'). */
static void save_utf8(char *out, size_t size, const unsigned char *in, size_t limit)
{
    size_t n = 0;
    for (size_t i = 0; i < limit && in[i] && n + 4 < size;) {
        uint32_t c = in[i];
        if (c >= 0xC2 && c <= 0xF4) {
            size_t want = c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
            uint32_t value = c & (want == 2 ? 31 : want == 3 ? 15 : 7);
            size_t k = 1;
            while (k < want && i + k < limit && (in[i + k] & 0xC0) == 0x80)
                value = (value << 6) | (in[i + k++] & 63);
            if (k == want &&
                value >= (want == 2   ? 0x80u
                          : want == 3 ? 0x800u
                                      : 0x10000u) &&
                value <= 0x10FFFF && !(value >= 0xD800 && value <= 0xDFFF)) {
                memcpy(out + n, in + i, want);
                n += want;
                i += want;
                continue;
            }
        }
        if ((c < 32 && c != '\n') || (c >= 0x7F && c < 0xA0))
            c = '?';
        if (c < 0x80)
            out[n++] = (char)c;
        else {
            out[n++] = (char)(0xC0 | (c >> 6));
            out[n++] = (char)(0x80 | (c & 63));
        }
        ++i;
    }
    out[n] = 0;
}
/* A save's label from its parameters: title, subtitle, date and detail (compact: for the overwrite
 * question). */
static void save_label(char *out, size_t size, const char *dir, int compact)
{
    unsigned char param[RUNTIME_SAVE_PARAM_SIZE];
    const char *unknown = save_text("Difficulty / play time unavailable",
                                    "Dificuldade / tempo de jogo indisponíveis");
    if (runtime_savedata_param(USER_ID, dir, param)) {
        snprintf(out, size, "%s\n%s",
                 compact ? save_text("Location unavailable", "Local indisponível") : dir, unknown);
        return;
    }
    int64_t mtime;
    memcpy(&mtime, param + 1288, 8);
    time_t t = (time_t)mtime;
    struct tm tm;
    int dated = mtime > 0 && localtime_r(&t, &tm) != NULL;
    char when[32] = "";
    if (dated && !strftime(when, sizeof(when), "%Y-%m-%d %H:%M", &tm))
        when[0] = 0;
    char title[257], subtitle[257], detail[2049];
    save_utf8(title, sizeof(title), param, 128);
    save_utf8(subtitle, sizeof(subtitle), param + 128, 128);
    save_utf8(detail, sizeof(detail), param + 256, 1024);
    if (compact) {
        snprintf(out, size, "%s\n%s\n%s",
                 subtitle[0] ? subtitle : save_text("Location unavailable", "Local indisponível"),
                 when[0] ? when : save_text("Date unavailable", "Data indisponível"),
                 detail[0] ? detail : unknown);
    } else
        snprintf(out, size, "%s\n%s%s%s\n%s", title[0] ? title : dir, subtitle,
                 subtitle[0] ? "\n" : "",
                 when[0] ? when : save_text("Date unavailable", "Data indisponível"),
                 detail[0] ? detail : unknown);
}
/* Shows the save list (the new save first, when offered); without a list the dialog finishes
 * cancelled. */
static void save_show_list(int focus)
{
    const char *labels[33], *icons[33];
    int n = 0;
    if (save_dialog.has_new) {
        snprintf(save_labels[n], sizeof(save_labels[n]), "%s", save_text("New save", "Novo save"));
        labels[n] = save_labels[n];
        icons[n] = NULL;
        ++n;
    }
    for (int i = 0; i < save_dialog.dir_count; ++i) {
        save_label(save_labels[n], sizeof(save_labels[n]), save_dialog.dirs[i], 0);
        labels[n] = save_labels[n];
        icons[n] = runtime_savedata_icon(USER_ID, save_dialog.dirs[i], save_icons[n],
                                         sizeof(save_icons[n]))
                       ? NULL
                       : save_icons[n];
        ++n;
    }
    const char *title = save_dialog.type == 1   ? save_text("Save game", "Salvar jogo")
                        : save_dialog.type == 2 ? save_text("Load game", "Carregar jogo")
                                                : save_text("Delete save", "Excluir save");
    save_dialog.choosing = n && orbisgpu_choice_begin(title, labels, icons, n, focus) ? 1 : 0;
    if (!save_dialog.choosing) {
        save_dialog.result = SAVE_RESULT_CANCELED;
        dialogs[2].status = DIALOG_FINISHED;
        dialogs[2].button = 0;
    } else
        dialogs[2].status = DIALOG_RUNNING;
}
/* sceSaveDataDialogInitialize. */
static ORBIS_ABI int32_t save_init(void)
{
    return dialog_init(2);
}
/* The new save's icon from the preview image the game used (/app0/EXEC/ICONS/SAVEDATA/SAVEPTnn.PNG,
 * up to 4 MiB). */
static void save_read_preview(void)
{
    static const char prefix[] = "/app0/EXEC/ICONS/SAVEDATA/SAVEPT";
    const char *path = save_preview_path;
    const size_t head = sizeof(prefix) - 1;
    if (!path || strnlen(path, 128) != head + 6 || strncmp(path, prefix, head) ||
        path[head] < '0' || path[head] > '9' || path[head + 1] < '0' || path[head + 1] > '9' ||
        strcmp(path + head + 2, ".PNG"))
        return;
    int64_t fd = runtime_file_open(path, 0, 0);
    if (fd < 0)
        return;
    const size_t limit = 4u * 1024u * 1024u;
    unsigned char *png = malloc(limit + 1);
    int64_t size = png ? runtime_file_read((int)fd, png, limit + 1) : -1;
    runtime_file_close((int)fd);
    if (size > 0 && (uint64_t)size <= limit) {
        save_dialog.new_icon = png;
        save_dialog.new_icon_size = (uint64_t)size;
    } else
        free(png);
}
/* sceSaveDataDialogOpen: a list (mode 1) is shown with the listed saves and the new item's icon;
 * any other mode answers at once. */
static ORBIS_ABI int32_t save_open(const unsigned char *p)
{
    if (!p)
        return DIALOG_ARG_NULL;
    if (!dialogs[2].initialized)
        return DIALOG_NOT_INITIALIZED;
    free(save_dialog.new_icon);
    memset(&save_dialog, 0, sizeof(save_dialog));
    memcpy(&save_dialog.mode, p + 52, 4);
    memcpy(&save_dialog.type, p + 56, 4);
    memcpy(&save_dialog.user_data, p + 112, 8);
    const unsigned char *items;
    memcpy(&items, p + 72, 8);
    if (items) {
        const char *dirs;
        uint32_t count;
        const void *new_item;
        memcpy(&dirs, items + 16, 8);
        memcpy(&count, items + 24, 4);
        memcpy(&new_item, items + 32, 8);
        for (uint32_t i = 0; dirs && i < count && save_dialog.dir_count < 32; ++i)
            if (dirs[i * 32])
                memcpy(save_dialog.dirs[save_dialog.dir_count++], dirs + i * 32, 31);
        save_dialog.has_new = new_item != NULL;
        if (new_item && save_dialog.mode == SAVE_MODE_LIST && save_dialog.type == 1) {
            const unsigned char *icon;
            uint64_t size;
            memcpy(&icon, (const unsigned char *)new_item + 8, 8);
            memcpy(&size, (const unsigned char *)new_item + 16, 8);
            if (icon && size && size <= 4u * 1024u * 1024u) {
                save_dialog.new_icon = malloc((size_t)size);
                if (save_dialog.new_icon) {
                    memcpy(save_dialog.new_icon, icon, (size_t)size);
                    save_dialog.new_icon_size = size;
                }
            }
        }
    }
    if (save_dialog.mode != SAVE_MODE_LIST)
        return dialog_open_mode(2, p, 52, 5);
    if (save_dialog.type == 1 && !save_dialog.new_icon)
        save_read_preview();
    save_show_list(0);
    return 0;
}
/* sceSaveDataDialogUpdateStatus / GetStatus: polls the list; saving over an existing save asks first
 * (Cancel goes back to the list). The chosen save becomes the only one listed, first; the new item
 * has no name. */
static ORBIS_ABI int32_t save_status(void)
{
    if (save_dialog.choosing) {
        int choice = orbisgpu_choice_poll();
        if (choice != -1) {
            if (save_dialog.choosing == 2) {
                if (choice != 0) {
                    save_show_list(save_dialog.selected);
                    return dialog_status(2);
                }
                choice = save_dialog.selected;
            } else if (choice >= save_dialog.has_new &&
                       choice < save_dialog.dir_count + save_dialog.has_new &&
                       save_dialog.type == 1) {
                save_dialog.selected = choice;
                int dir = choice - save_dialog.has_new;
                char metadata[2700];
                save_label(metadata, sizeof(metadata), save_dialog.dirs[dir], 1);
                snprintf(save_question, sizeof(save_question), "%s\n\n%s",
                         save_text("Overwrite this save?", "Sobrescrever este save?"), metadata);
                const char *options[] = {save_text("Overwrite", "Sobrescrever"),
                                         save_text("Cancel", "Cancelar")};
                if (orbisgpu_choice_confirm(
                        save_question, options, 2, 1, save_dialog.new_icon,
                        save_dialog.new_icon_size, save_text("New save", "Novo save"),
                        save_text("Preview unavailable", "Prévia indisponível"))) {
                    save_dialog.choosing = 2;
                    return dialog_status(2);
                }
                choice = -2;
            }
            if (choice >= save_dialog.dir_count + save_dialog.has_new)
                choice = -2;
            save_dialog.choosing = 0;
            dialogs[2].status = DIALOG_FINISHED;
            if (choice < 0) {
                save_dialog.result = SAVE_RESULT_CANCELED;
                dialogs[2].button = 0;
            } else {
                int dir = choice - save_dialog.has_new;
                if (dir >= 0)
                    memcpy(save_dialog.dirs[0], save_dialog.dirs[dir], 32);
                else
                    save_dialog.dirs[0][0] = 0;
                save_dialog.dir_count = dir >= 0 || save_dialog.dir_count ? 1 : 0;
                dialogs[2].button = 1;
            }
            printf("Runtime: SaveDataDialog list: %s%s\n", choice < 0 ? "cancelled" : "chose ",
                   choice < 0               ? ""
                   : save_dialog.dirs[0][0] ? save_dialog.dirs[0]
                                            : "new save");
        }
    }
    return dialog_status(2);
}
/* Frees the new save's icon. */
static void save_release_icon(void)
{
    free(save_dialog.new_icon);
    save_dialog.new_icon = NULL;
    save_dialog.new_icon_size = 0;
}
/* sceSaveDataDialogTerminate. */
static ORBIS_ABI int32_t save_term(void)
{
    save_release_icon();
    save_dialog.choosing = 0;
    return dialog_term(2);
}
/* sceSaveDataDialogClose. */
static ORBIS_ABI int32_t save_close(void)
{
    save_release_icon();
    save_dialog.choosing = 0;
    return dialog_close(2);
}
/* sceSaveDataDialogProgressBarSetValue. */
static ORBIS_ABI int32_t save_progress(uint32_t target, uint32_t rate)
{
    (void)rate;
    return dialog_progress(2, target);
}
/* sceSaveDataDialogGetResult. OrbisSaveDataDialogResult: mode, result, buttonId, dirName* @16,
 * param* @24, userData @32. */
static ORBIS_ABI int32_t save_result(unsigned char *out)
{
    int32_t r = dialog_result(2, out, 4);
    if (r)
        return r;
    memcpy(out, &save_dialog.mode, 4);
    memcpy(out + 4, &save_dialog.result, 4);
    char *dir;
    unsigned char *param;
    memcpy(&dir, out + 16, 8);
    memcpy(&param, out + 24, 8);
    const char *name = save_dialog.dir_count && !save_dialog.result ? save_dialog.dirs[0] : "";
    if (dir) {
        memset(dir, 0, 32);
        memcpy(dir, name, strnlen(name, 31));
    }
    if (param && name[0])
        runtime_savedata_param(USER_ID, name, param);
    memcpy(out + 32, &save_dialog.user_data, 8);
    return 0;
}
/* sceSaveDataDialogIsReadyToDisplay: always. */
static ORBIS_ABI int32_t save_ready(void)
{
    return 1;
}
/* sceNpProfileDialogGetResult: OK. */
static ORBIS_ABI int32_t profile_result(void *result)
{
    if (result)
        memset(result, 0, 4);
    return 0;
}
/* ImeDialog: text typed on the keyboard into the game window (title bar shows it).
 * OrbisImeDialogParam: user, type, languages(8), enter label, method, filter, option, max length,
 * char16 buffer, position, alignment, placeholder, title. */
/* IME errors. */
#define IME_BUSY                ((int32_t)0x80BC0003)
#define IME_INVALID_ADDRESS     ((int32_t)0x80BC0004)
#define IME_DIALOG_NOT_FINISHED ((int32_t)0x80BC0101)

/* OrbisImeDialogParam. */
typedef struct {
    int32_t user;
    uint32_t type;
    uint64_t languages;
    uint32_t enter_label, input_method;
    void *filter;
    uint32_t option, max_length;
    uint16_t *buffer;
    float x, y;
    uint32_t halign, valign;
    const uint16_t *placeholder, *title;
    int8_t reserved[16];
} ImeParam;
/* The open text input: state, the game's buffer and its length. */
static struct {
    int running, finished, end_status;
    uint16_t *buffer;
    uint32_t max_length;
} ime;
/* UTF-16 (up to `limit` units) as UTF-8; returns its length. */
static size_t utf16_to_utf8(const uint16_t *in, size_t limit, char *out, size_t size)
{
    size_t n = 0;
    for (size_t i = 0; in && i < limit && in[i] && n + 4 < size; ++i) {
        uint32_t c = in[i];
        if (c >= 0xD800 && c < 0xDC00 && i + 1 < limit && in[i + 1] >= 0xDC00 &&
            in[i + 1] < 0xE000) {
            c = 0x10000 + ((c - 0xD800) << 10) + (in[i + 1] - 0xDC00);
            ++i;
        }
        if (c < 0x80)
            out[n++] = (char)c;
        else if (c < 0x800) {
            out[n++] = (char)(0xC0 | c >> 6);
            out[n++] = (char)(0x80 | (c & 63));
        } else if (c < 0x10000) {
            out[n++] = (char)(0xE0 | c >> 12);
            out[n++] = (char)(0x80 | ((c >> 6) & 63));
            out[n++] = (char)(0x80 | (c & 63));
        } else {
            out[n++] = (char)(0xF0 | c >> 18);
            out[n++] = (char)(0x80 | ((c >> 12) & 63));
            out[n++] = (char)(0x80 | ((c >> 6) & 63));
            out[n++] = (char)(0x80 | (c & 63));
        }
    }
    out[n] = 0;
    return n;
}
/* UTF-8 as UTF-16 (up to `max` units, terminated). */
static void utf8_to_utf16(const char *in, uint16_t *out, uint32_t max)
{
    uint32_t n = 0;
    for (const unsigned char *p = (const unsigned char *)in; *p && n < max;) {
        uint32_t c;
        int extra;
        if (*p < 0x80) {
            c = *p;
            extra = 0;
        } else if ((*p & 0xE0) == 0xC0) {
            c = *p & 31;
            extra = 1;
        } else if ((*p & 0xF0) == 0xE0) {
            c = *p & 15;
            extra = 2;
        } else {
            c = *p & 7;
            extra = 3;
        }
        ++p;
        for (int k = 0; k < extra && (*p & 0xC0) == 0x80; ++k)
            c = (c << 6) | (*p++ & 63);
        if (c >= 0x10000) {
            if (n + 2 > max)
                break;
            c -= 0x10000;
            out[n++] = (uint16_t)(0xD800 + (c >> 10));
            out[n++] = (uint16_t)(0xDC00 + (c & 1023));
        } else
            out[n++] = (uint16_t)c;
    }
    out[n < max ? n : max] = 0;
}
/* Ends the text input: accepted text (end_status 0) goes into the game's buffer. */
static void ime_complete(int end_status, const char *text)
{
    if (!end_status && ime.buffer && ime.max_length)
        utf8_to_utf16(text, ime.buffer, ime.max_length);
    ime.end_status = end_status;
    ime.finished = 1;
    ime.running = 0;
    printf("Runtime: ImeDialog %s%s%s\n",
           end_status ? "cancelled" : "text: ", end_status ? "" : text, "");
}
/* sceImeDialogInit: ORBIS_IME_TEXT answers at once; else the input shows on screen, an empty field
 * starting with the user name so a controller alone can accept it (the port has no on-screen
 * keyboard). */
static ORBIS_ABI int32_t ime_init(const ImeParam *param, const void *extended)
{
    (void)extended;
    if (!param || !param->buffer || !param->max_length)
        return IME_INVALID_ADDRESS;
    if (ime.running)
        return IME_BUSY;
    memset(&ime, 0, sizeof(ime));
    ime.buffer = param->buffer;
    ime.max_length = param->max_length;
    ime.running = 1;
    char initial[512], prompt[256];
    utf16_to_utf8(param->buffer, param->max_length, initial, sizeof(initial));
    utf16_to_utf8(param->title, 128, prompt, sizeof(prompt));
    const char *preset = getenv("ORBIS_IME_TEXT");
    if (preset) {
        ime_complete(0, preset);
        return 0;
    }
    const char *start = initial[0] ? initial : USER_NAME;
    if (!orbisgpu_text_input_begin(start, prompt[0] ? prompt : "Text"))
        ime_complete(0, start);
    else
        printf("Runtime: ImeDialog opened: shown on screen; keyboard Enter or Cross accepts, Esc "
               "or Circle cancels\n");
    return 0;
}
/* sceImeDialogGetStatus: 1 running, 2 finished, 0 none. */
static ORBIS_ABI int32_t ime_status(void)
{
    if (ime.running) {
        char text[512];
        int state = orbisgpu_text_input_poll(text, sizeof(text));
        if (state)
            ime_complete(state == 1 ? 0 : 1, text);
    }
    return ime.running ? 1 : ime.finished ? 2 : 0;
}
/* sceImeDialogGetResult: the end status. */
static ORBIS_ABI int32_t ime_result(uint32_t *result)
{
    if (!ime.finished)
        return IME_DIALOG_NOT_FINISHED;
    if (result)
        *result = (uint32_t)ime.end_status;
    return 0;
}
/* sceImeDialogTerm / Abort. */
static ORBIS_ABI int32_t ime_term(void)
{
    memset(&ime, 0, sizeof(ime));
    return 0;
}

/* ---- Trophies: unlocks are kept on disk and reported back to the game ----
 * The count of trophies and their icons (TROP000.PNG, TROP001.PNG...) come from the game's
 * own sce_sys/trophy/trophy00.trp. The unlocked set is saved in <user dir>/trophies.dat
 * (user dir: ORBIS_USER_DIR, or "user"). The texts come from <user dir>/trophy_texts.txt (written by the
 * launcher in its language) or, without it, from a hand-made trophy_names.txt. */
/* The most trophies, and the already-unlocked error. */
#define TROPHY_MAX              128
#define TROPHY_ALREADY_UNLOCKED ((int32_t)0x80551609)
/* The unlocked set (one bit per id), the package's trophy count, and whether it was loaded. */
static uint32_t trophy_flags[4];
static uint32_t trophy_total;
static int trophy_ready;

/* <user dir>/trophies.dat. */
static const char *trophy_state_path(void)
{
    static char path[512];
    snprintf(path, sizeof(path), "%s/trophies.dat", runtime_file_user_dir());
    return path;
}
/* A big-endian u32. */
static uint32_t trp_be32(const unsigned char *p)
{
    return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3];
}
/* Writes the unlocked set. */
static void trophy_save(void)
{
    FILE *f = fopen(trophy_state_path(), "wb");
    if (!f) {
        printf("Runtime: trophies: cannot write %s\n", trophy_state_path());
        return;
    }
    fwrite(trophy_flags, sizeof(trophy_flags), 1, f);
    fclose(f);
}
/* The whole trophy00.trp stays in memory (about 3 MB): trophy_icon() hands the overlay the PNG of
 * the trophy that was just unlocked. trophy_ids: the ids of the icons in the TRP, ascending. */
static int trophy_ids[TROPHY_MAX];
static uint32_t trophy_id_count;
static unsigned char *trp_data;
static uint64_t trp_size;
static uint32_t trp_files, trp_elem;

/* A big-endian u64. */
static uint64_t trp_be64(const unsigned char *p)
{
    return (uint64_t)trp_be32(p) << 32 | trp_be32(p + 4);
}
/* The PNG of trophy `id` (TROP000.PNG, TROP001.PNG...) inside the TRP, or 0. */
static int trophy_icon(int32_t id, const unsigned char **png, uint64_t *size)
{
    char want[16];
    snprintf(want, sizeof(want), "TROP%03d.PNG", id);
    for (uint32_t i = 0; trp_data && i < trp_files; i++) {
        uint64_t entry = 0x60 + (uint64_t)i * trp_elem;
        if (entry + 0x30 > trp_size)
            break;
        const unsigned char *e = trp_data + entry;
        if (strncmp((const char *)e, want, 32))
            continue;
        uint64_t off = trp_be64(e + 0x20), len = trp_be64(e + 0x28);
        if (off > trp_size || len > trp_size - off || !len)
            return 0;
        *png = trp_data + off;
        *size = len;
        return 1;
    }
    return 0;
}
/* Texts: <user dir>/trophy_texts.txt (the launcher writes it in its language on every start) or, when
 * there is none, <user dir>/trophy_names.txt. One "ID=Name | Description" per line (the description is
 * optional), "@label=text" for the labels of the notice and of the trophy list, # starts a comment. */
static const char *const trophy_label_keys[9] = {"heading",     "notice",  "unlocked",
                                                 "locked",      "all",     "only_unlocked",
                                                 "only_locked", "counter", "hint"};
static char trophy_label[9][200];
static char trophy_names[TROPHY_MAX][64];
static char trophy_details[TROPHY_MAX][160];

/* Opens the first text file there is (its path into `path`), or NULL. */
static FILE *trophy_open_text(char *path, size_t size)
{
    const char *dir = runtime_file_user_dir();
    static const char *const files[2] = {"trophy_texts.txt", "trophy_names.txt"};
    for (int i = 0; i < 2; i++) {
        snprintf(path, size, "%s/%s", dir && dir[0] ? dir : "user", files[i]);
        FILE *f = fopen(path, "rb");
        if (f)
            return f;
    }
    return 0;
}
/* Reads the trophy texts and labels (a UTF-8 BOM is skipped). */
static void trophy_load_names(void)
{
    char path[512];
    FILE *f = trophy_open_text(path, sizeof(path));
    if (!f)
        return;
    char line[512];
    unsigned loaded = 0;
    while (fgets(line, sizeof(line), f)) {
        char *p = line;
        if ((unsigned char)p[0] == 0xEF && (unsigned char)p[1] == 0xBB &&
            (unsigned char)p[2] == 0xBF)
            p += 3;
        if (*p == '#')
            continue;
        char *eq = strchr(p, '=');
        if (!eq)
            continue;
        char *value = eq + 1;
        size_t n = strlen(value);
        while (n && (value[n - 1] == '\n' || value[n - 1] == '\r' || value[n - 1] == ' '))
            value[--n] = 0;
        while (*value == ' ')
            value++;
        if (*p == '@') {
            *eq = 0;
            for (int k = 0; k < 9; k++)
                if (!strcmp(p + 1, trophy_label_keys[k]))
                    snprintf(trophy_label[k], sizeof(trophy_label[k]), "%s", value);
            continue;
        }
        char *end;
        long id = strtol(p, &end, 10);
        if (end == p || id < 0 || id >= TROPHY_MAX)
            continue;
        char *detail = "";
        char *bar = strchr(value, '|');
        if (bar) {
            *bar = 0;
            detail = bar + 1;
            while (*detail == ' ')
                detail++;
            size_t d = strlen(detail);
            while (d && detail[d - 1] == ' ')
                detail[--d] = 0;
            size_t m = strlen(value);
            while (m && value[m - 1] == ' ')
                value[--m] = 0;
        }
        if (!*value)
            continue;
        snprintf(trophy_names[id], sizeof(trophy_names[id]), "%s", value);
        snprintf(trophy_details[id], sizeof(trophy_details[id]), "%s", detail);
        loaded++;
    }
    fclose(f);
    printf("Runtime: trophies: %u texts read from %s\n", loaded, path);
}
/* Reads the unlocked set (all locked when missing or short). */
static void trophy_load_flags(void)
{
    FILE *f = fopen(trophy_state_path(), "rb");
    if (!f)
        return;
    if (fread(trophy_flags, sizeof(trophy_flags), 1, f) != 1)
        memset(trophy_flags, 0, sizeof(trophy_flags));
    fclose(f);
}

/* The game's trophy00.trp (up to 32 MiB) into *data (NULL when no memory), its size into *size.
 * 0 when the package has none. */
static int trp_read(unsigned char **data, uint64_t *size)
{
    int fd = (int)runtime_file_open("/app0/sce_sys/trophy/trophy00.trp", 0, 0);
    if (fd < 0) {
        note("trophies: trophy00.trp not found, trophy count unknown");
        return 0;
    }
    const uint64_t limit = 32u << 20;
    uint64_t cap = 4u << 20, got = 0;
    unsigned char *buf = malloc(cap);
    while (buf) {
        if (got == cap) {
            if (cap >= limit)
                break;
            unsigned char *bigger = realloc(buf, cap * 2);
            if (!bigger)
                break;
            buf = bigger;
            cap *= 2;
        }
        int64_t n = (int64_t)runtime_file_read(fd, buf + got, cap - got);
        if (n <= 0)
            break;
        got += (uint64_t)n;
    }
    runtime_file_close(fd);
    *data = buf;
    *size = got;
    return 1;
}

/* Keeps a TRP in memory when its header is one (big endian: magic DC A2 4D 00, files_count at 0x10,
 * element_size at 0x14; the entries start at 0x60, each a 32-byte file name, offset (u64), size
 * (u64)), and lists the trophy ids of its icons (TROP000.PNG...). 0 when it is not a TRP. */
static int trp_accept(unsigned char *buf, uint64_t got)
{
    if (!buf || got < 0x60 || buf[0] != 0xDC || buf[1] != 0xA2 || buf[2] != 0x4D ||
        buf[3] != 0x00) {
        note("trophies: unexpected trophy00.trp header");
        return 0;
    }
    uint32_t files = trp_be32(buf + 0x10), elem = trp_be32(buf + 0x14);
    if (elem < 0x30 || elem > 0x100) {
        note("trophies: unexpected trophy00.trp entry size");
        return 0;
    }
    trp_data = buf;
    trp_size = got;
    trp_files = files;
    trp_elem = elem;
    uint32_t total = 0;
    for (uint32_t i = 0; i < files; i++) {
        uint64_t off = 0x60 + (uint64_t)i * elem;
        if (off + 32 > got)
            break;
        const char *name = (const char *)buf + off;
        if (!strncmp(name, "TROP", 4) && name[4] >= '0' && name[4] <= '9' && name[5] >= '0' &&
            name[5] <= '9' && name[6] >= '0' && name[6] <= '9' && !strncmp(name + 7, ".PNG", 5)) {
            int id = (name[4] - '0') * 100 + (name[5] - '0') * 10 + (name[6] - '0');
            if (id < TROPHY_MAX && total < TROPHY_MAX)
                trophy_ids[total++] = id;
        }
    }
    trophy_total = total;
    trophy_id_count = total;
    return 1;
}

/* A label, or NULL when the texts have none. */
static const char *trophy_label_or_null(int k)
{
    return trophy_label[k][0] ? trophy_label[k] : 0;
}

/* Hands the overlay the in-game list (F8 / R3+R2) and the notice labels: the texts, a default name
 * for a trophy without one, and the icons from the TRP. */
static void trophy_publish(void)
{
    static OrbisGpuTrophyInfo infos[TROPHY_MAX];
    for (uint32_t i = 0; i < trophy_total; i++) {
        int id = trophy_ids[i];
        if (!trophy_names[id][0])
            snprintf(trophy_names[id], sizeof(trophy_names[id]), "Trophy ID %d", id);
        const unsigned char *png = 0;
        uint64_t png_size = 0;
        if (!trophy_icon(id, &png, &png_size)) {
            png = 0;
            png_size = 0;
        }
        infos[i].id = id;
        infos[i].name = trophy_names[id];
        infos[i].detail = trophy_details[id];
        infos[i].png = png;
        infos[i].png_size = png_size;
    }
    OrbisGpuTrophyLabels labels = {
        trophy_label_or_null(0), trophy_label_or_null(1), trophy_label_or_null(2),
        trophy_label_or_null(3), trophy_label_or_null(4), trophy_label_or_null(5),
        trophy_label_or_null(6), trophy_label_or_null(7), trophy_label_or_null(8)};
    orbisgpu_trophy_setup(&labels, infos, (int)trophy_total,
                          (const volatile uint32_t *)trophy_flags);
}

/* Loads the trophies once: the unlocked set, the texts, the package's TRP; then the overlay list. */
static void trophy_load_once(void)
{
    if (trophy_ready)
        return;
    trophy_ready = 1;
    trophy_load_flags();
    trophy_load_names();
    uint64_t got = 0;
    unsigned char *buf = NULL;
    if (!trp_read(&buf, &got))
        return;
    if (!trp_accept(buf, got)) {
        free(buf);
        return;
    }
    printf("Runtime: trophies: %u in trophy00.trp, %u already unlocked\n", trophy_total,
           (unsigned)(__builtin_popcount(trophy_flags[0]) + __builtin_popcount(trophy_flags[1]) +
                      __builtin_popcount(trophy_flags[2]) + __builtin_popcount(trophy_flags[3])));
    trophy_publish();
}

/* sceNpTrophyCreateContext: a context id. */
static ORBIS_ABI int32_t trophy_context(int32_t *ctx, int32_t user, uint32_t label,
                                        uint64_t options)
{
    (void)user;
    (void)label;
    (void)options;
    if (!ctx)
        return TROPHY_INVALID;
    *ctx = new_id();
    return 0;
}
/* sceNpTrophyCreateHandle: a handle id. */
static ORBIS_ABI int32_t trophy_handle(int32_t *handle)
{
    if (!handle)
        return TROPHY_INVALID;
    *handle = new_id();
    return 0;
}
/* sceNpTrophyRegisterContext: loads the trophies. */
static ORBIS_ABI int32_t trophy_register(int32_t ctx, int32_t handle, uint64_t options)
{
    (void)ctx;
    (void)handle;
    (void)options;
    pthread_mutex_lock(&lock);
    trophy_load_once();
    pthread_mutex_unlock(&lock);
    return 0;
}
/* The notice of an unlocked trophy: its name, description and icon (lock not held). */
static void trophy_notify(int32_t id)
{
    char notice[64], detail[sizeof(trophy_details[0])];
    const unsigned char *png = 0;
    uint64_t png_size = 0;
    pthread_mutex_lock(&lock);
    if (trophy_names[id][0])
        snprintf(notice, sizeof(notice), "%s", trophy_names[id]);
    else
        snprintf(notice, sizeof(notice), "Trophy ID %d", id);
    snprintf(detail, sizeof(detail), "%s", trophy_details[id]);
    int has_icon = trophy_icon(id, &png, &png_size);
    pthread_mutex_unlock(&lock);
    orbisgpu_toast_trophy(notice, detail, has_icon ? png : 0, has_icon ? png_size : 0);
}
/* On a PlayStation the system grants the platinum (id 0) with the last trophy: 1 when every other
 * trophy of the package is unlocked and this call just unlocked the platinum. Lock held. */
static int trophy_grant_platinum(void)
{
    int has_platinum = 0;
    if (trophy_flags[0] & 1u)
        return 0;
    for (uint32_t i = 0; i < trophy_id_count; i++) {
        int t = trophy_ids[i];
        if (t == 0) {
            has_platinum = 1;
            continue;
        }
        if (!(trophy_flags[t / 32] >> (t % 32) & 1u))
            return 0;
    }
    if (!has_platinum)
        return 0;
    trophy_flags[0] |= 1u;
    trophy_save();
    return 1;
}
/* sceNpTrophyUnlockTrophy: saved and announced (with the platinum when it completes the set). */
static ORBIS_ABI int32_t trophy_unlock(int32_t ctx, int32_t handle, int32_t id, int32_t *platinum)
{
    (void)ctx;
    (void)handle;
    if (platinum)
        *platinum = -1;
    if (id < 0 || id >= TROPHY_MAX)
        return TROPHY_INVALID;
    pthread_mutex_lock(&lock);
    trophy_load_once();
    uint32_t bit = 1u << (id % 32);
    int already = (trophy_flags[id / 32] & bit) != 0;
    int platinum_now = 0;
    if (!already) {
        trophy_flags[id / 32] |= bit;
        trophy_save();
        platinum_now = id != 0 && trophy_grant_platinum();
    }
    pthread_mutex_unlock(&lock);
    if (already)
        return TROPHY_ALREADY_UNLOCKED;
    printf("Runtime: trophy %d unlocked\n", id);
    trophy_notify(id);
    if (platinum_now) {
        if (platinum)
            *platinum = 0;
        printf("Runtime: trophy 0 (platinum) unlocked\n");
        trophy_notify(0);
    }
    return 0;
}
/* Clears a sized structure after its u64 size (up to 4 KiB). */
static void clear_sized(void *p)
{
    if (!p)
        return;
    uint64_t size;
    memcpy(&size, p, 8);
    memset((char *)p + 8, 0, size > 8 && size < 4096 ? size - 8 : 0);
}

/* sceNpTrophyGetGameInfo: details and data cleared. */
static ORBIS_ABI int32_t trophy_game_info(int32_t ctx, int32_t handle, void *details, void *data)
{
    (void)ctx;
    (void)handle;
    clear_sized(details);
    clear_sized(data);
    return 0;
}

/* sceNpTrophyGetTrophyInfo: details and data cleared. */
static ORBIS_ABI int32_t trophy_info(int32_t ctx, int32_t handle, int32_t id, void *details,
                                     void *data)
{
    (void)id;
    return trophy_game_info(ctx, handle, details, data);
}
/* sceNpTrophyGetTrophyUnlockState: the unlocked set and the trophy count. */
static ORBIS_ABI int32_t trophy_unlock_state(int32_t ctx, int32_t handle, uint32_t *flags,
                                             uint32_t *count)
{
    if (!flags || !count)
        return TROPHY_INVALID;
    if (ctx <= 0 || handle <= 0)
        return TROPHY_INVALID;
    pthread_mutex_lock(&lock);
    trophy_load_once();
    memcpy(flags, trophy_flags, 16);
    *count = trophy_total;
    pthread_mutex_unlock(&lock);
    return 0;
}
/* sceNpTrophyAbortHandle / DestroyHandle / DestroyContext. */
static ORBIS_ABI int32_t trophy_release(int32_t id)
{
    return id > 0 ? 0 : TROPHY_INVALID;
}

/* ---- PlayGo: fully installed package ---- */
/* The open handle (0: none) and the chunk count. */
static int playgo_handle, playgo_chunks = -1;
/* orbisport (2026-11-13, diagnostic): ORBIS_PLAYGO_TRACE=1 logs the first 200 PlayGo queries
 * (function, chunk ids asked for, result). */
static void playgo_trace(const char *fn, const uint16_t *ids, uint32_t count, int32_t r)
{
    static int on = -1, n;
    if (on < 0) {
        const char *e = getenv("ORBIS_PLAYGO_TRACE");
        on = e && e[0] == '1';
    }
    if (!on || n++ >= 200)
        return;
    printf("PlayGo %s: %u ids [", fn, count);
    for (uint32_t i = 0; ids && i < count && i < 16; ++i)
        printf("%s%u", i ? " " : "", ids[i]);
    printf("%s] -> 0x%x\n", count > 16 ? " ..." : "", (uint32_t)r);
    fflush(stdout);
}
/* scePlayGoInitialize: the chunk count from playgo-chunk.dat (1 without it); every chunk is local. */
static ORBIS_ABI int32_t playgo_init(const void *params)
{
    (void)params;
    int fd = (int)runtime_file_open("/app0/sce_sys/playgo-chunk.dat", 0, 0);
    unsigned char header[12];
    playgo_chunks = 1;
    if (fd >= 0) {
        if (runtime_file_read(fd, header, sizeof(header)) == sizeof(header))
            playgo_chunks = header[10] | header[11] << 8;
        runtime_file_close(fd);
    }
    printf("Runtime: PlayGo initialized; %d chunks, all installed locally\n", playgo_chunks);
    return 0;
}

/* scePlayGoOpen: handle 1. */
static ORBIS_ABI int32_t playgo_open(int32_t *handle, const void *param)
{
    (void)param;
    if (!handle)
        return PLAYGO_BAD_POINTER;
    playgo_handle = 1;
    *handle = 1;
    return 0;
}

/* 1 for the open PlayGo handle. */
static int playgo_valid(int32_t handle)
{
    return handle == playgo_handle && handle;
}

/* The common checks of a PlayGo call on a list: the handle, two pointers (pass one twice when there
 * is one), and a non-zero count. */
static int32_t playgo_check(int32_t handle, const void *a, const void *b, uint32_t count)
{
    if (!playgo_valid(handle))
        return PLAYGO_BAD_HANDLE;
    if (!a || !b)
        return PLAYGO_BAD_POINTER;
    return count ? 0 : PLAYGO_BAD_SIZE;
}

/* scePlayGoGetChunkId: the chunk count (ids NULL), or ids 0..n-1. */
static ORBIS_ABI int32_t playgo_chunk_ids(int32_t handle, uint16_t *ids, uint32_t count,
                                          uint32_t *out)
{
    if (!playgo_valid(handle))
        return PLAYGO_BAD_HANDLE;
    if (!out)
        return PLAYGO_BAD_POINTER;
    if (ids && !count)
        return PLAYGO_BAD_SIZE;
    if (!ids) {
        *out = (uint32_t)playgo_chunks;
        playgo_trace("GetChunkId(count)", NULL, 0, 0);
        return 0;
    }
    uint32_t n = count < (uint32_t)playgo_chunks ? count : (uint32_t)playgo_chunks;
    for (uint32_t i = 0; i < n; ++i)
        ids[i] = (uint16_t)i;
    *out = n;
    playgo_trace("GetChunkId", ids, n, 0);
    return 0;
}

/* Whether every chunk id exists. */
static int playgo_ids_known(const uint16_t *ids, uint32_t count)
{
    for (uint32_t i = 0; i < count; ++i)
        if (ids[i] >= playgo_chunks)
            return 0;
    return 1;
}

/* scePlayGoGetLocus: every chunk is LocalFast (3). */
static ORBIS_ABI int32_t playgo_locus(int32_t handle, const uint16_t *ids, uint32_t count,
                                      int8_t *loci)
{
    int32_t r = playgo_check(handle, ids, loci, count);
    if (!r) {
        for (uint32_t i = 0; i < count && !r; ++i) {
            if (ids[i] >= playgo_chunks)
                r = PLAYGO_BAD_CHUNK;
            else
                loci[i] = 3;
        }
    }
    playgo_trace("GetLocus", ids, count, r);
    return r;
}

/* scePlayGoSetInstallSpeed. */
static ORBIS_ABI int32_t playgo_speed(int32_t handle, int32_t speed)
{
    (void)speed;
    return playgo_valid(handle) ? 0 : PLAYGO_BAD_HANDLE;
}

/* scePlayGoGetInstallSpeed: Full (2), nothing left to install. */
static ORBIS_ABI int32_t playgo_get_speed(int32_t handle, int32_t *speed)
{
    if (!playgo_valid(handle))
        return PLAYGO_BAD_HANDLE;
    if (!speed)
        return PLAYGO_BAD_POINTER;
    *speed = 2;
    return 0;
}

/* scePlayGoGetProgress: done (1 of 1, never a zero total to divide by). */
static ORBIS_ABI int32_t playgo_progress(int32_t handle, const uint16_t *ids, uint32_t count,
                                         uint64_t *out)
{
    int32_t r = playgo_check(handle, ids, out, count);
    if (r)
        return r;
    if (!playgo_ids_known(ids, count)) {
        playgo_trace("GetProgress", ids, count, PLAYGO_BAD_CHUNK);
        return PLAYGO_BAD_CHUNK;
    }
    out[0] = out[1] = 1;
    playgo_trace("GetProgress", ids, count, 0);
    return 0;
}

/* scePlayGoSetToDoList: everything is installed, nothing to schedule. */
static ORBIS_ABI int32_t playgo_todo(int32_t handle, const void *list, uint32_t count)
{
    return playgo_check(handle, list, list, count);
}

/* scePlayGoGetEta: 0. */
static ORBIS_ABI int32_t playgo_get_eta(int32_t handle, const uint16_t *ids, uint32_t count,
                                        uint32_t *out)
{
    int32_t r = playgo_check(handle, ids, out, count);
    if (!r)
        *out = 0;
    return r;
}

/* scePlayGoGetToDoList: empty. */
static ORBIS_ABI int32_t playgo_get_todo_list(int32_t handle, void *list, uint32_t count,
                                              uint32_t *out)
{
    int32_t r = playgo_check(handle, list, out, count);
    if (r)
        return r;
    *out = 0;
    playgo_trace("GetToDoList", NULL, count, 0);
    return 0;
}

/* scePlayGoPrefetch: nothing to fetch. */
static ORBIS_ABI int32_t playgo_prefetch(int32_t handle, const uint16_t *ids, uint32_t count,
                                         int32_t locus)
{
    (void)locus;
    return playgo_check(handle, ids, ids, count);
}

/* scePlayGoClose. */
static ORBIS_ABI int32_t playgo_close(int32_t handle)
{
    if (!playgo_valid(handle))
        return PLAYGO_BAD_HANDLE;
    playgo_handle = 0;
    return 0;
}

/* scePlayGoTerminate. */
static ORBIS_ABI int32_t playgo_terminate(void)
{
    playgo_handle = 0;
    return 0;
}

/* ---- Devices that are absent: mouse, microphone, voice chat ---- */

/* sceMouseRead: one entry, timestamp 0, not connected (a mouse port opens through lib_init_id). */
static ORBIS_ABI int32_t mouse_read(int32_t handle, unsigned char *data, int32_t count)
{
    (void)handle;
    if (!data || count < 1)
        return (int32_t)0x80DF0001;
    memset(data, 0, 40);
    return 1;
}

/* Audio input: never opened. */
static ORBIS_ABI int32_t audio_in_open(void)
{
    return AUDIO_IN_NOT_OPENED;
}

DIALOG(profile, 3)
DIALOG(commerce, 4)

/* ---- exports ---- */
ORBIS_EXPORT("sceUserServiceInitialize", libSceUserService, user_initialize, implemented)
ORBIS_EXPORT("sceUserServiceTerminate", libSceUserService, ok_void, stub)
ORBIS_EXPORT("sceUserServiceGetInitialUser", libSceUserService, user_initial, implemented)
ORBIS_EXPORT("sceUserServiceGetLoginUserIdList", libSceUserService, user_list, implemented)
ORBIS_EXPORT("sceUserServiceGetUserName", libSceUserService, user_name, implemented)
ORBIS_EXPORT("sceUserServiceGetEvent", libSceUserService, user_event, implemented)
ORBIS_EXPORT("sceSystemServiceParamGetInt", libSceSystemService, system_param, implemented)
ORBIS_EXPORT("sceSystemServiceParamGetString", libSceSystemService, system_param_string,
             implemented)
ORBIS_EXPORT("sceSystemServiceGetStatus", libSceSystemService, system_status, implemented)
ORBIS_EXPORT("sceSystemServiceReceiveEvent", libSceSystemService, system_event, implemented)
ORBIS_EXPORT("sceSystemServiceHideSplashScreen", libSceSystemService, hide_splash, implemented)
ORBIS_EXPORT("sceSystemServiceLaunchWebBrowser", libSceSystemService, launch_browser, implemented)
ORBIS_EXPORT("sceSystemServiceGetDisplaySafeAreaInfo", libSceSystemService, safe_area, implemented)
ORBIS_EXPORT("sceSystemServiceDisableMusicPlayer", libSceSystemService, ok_void, stub)
ORBIS_EXPORT("sceNetInit", libSceNet, ok_void, stub)
ORBIS_EXPORT("sceNetTerm", libSceNet, ok_void, stub)
ORBIS_EXPORT("sceNetErrnoLoc", libSceNet, net_errno_loc, implemented)
ORBIS_EXPORT("sceNetPoolCreate", libSceNet, lib_init_id, implemented)
ORBIS_EXPORT("sceNetPoolDestroy", libSceNet, ok_void, stub)
ORBIS_EXPORT("sceNetEpollCreate", libSceNet, lib_init_id, implemented)
ORBIS_EXPORT("sceNetEpollDestroy", libSceNet, ok_void, stub)
ORBIS_EXPORT("sceNetResolverCreate", libSceNet, lib_init_id, implemented)
ORBIS_EXPORT("sceNetResolverDestroy", libSceNet, ok_void, stub)
ORBIS_EXPORT("sceNetHtons", libSceNet, net_htons, implemented)
ORBIS_EXPORT("sceNetNtohs", libSceNet, net_ntohs, implemented)
ORBIS_EXPORT("sceNetHtonl", libSceNet, net_htonl, implemented)
ORBIS_EXPORT("sceNetNtohl", libSceNet, net_ntohl, implemented)
ORBIS_EXPORT("sceNetInetPton", libSceNet, net_pton, implemented)
ORBIS_EXPORT("sceNetInetNtop", libSceNet, net_ntop, implemented)
ORBIS_EXPORT("sceNetSocket", libSceNet, net_unreachable, implemented)
ORBIS_EXPORT("sceNetConnect", libSceNet, net_unreachable, implemented)
ORBIS_EXPORT("sceNetBind", libSceNet, net_unreachable, implemented)
ORBIS_EXPORT("sceNetListen", libSceNet, net_unreachable, implemented)
ORBIS_EXPORT("sceNetAccept", libSceNet, net_unreachable, implemented)
ORBIS_EXPORT("sceNetSend", libSceNet, net_unreachable, implemented)
ORBIS_EXPORT("sceNetSendto", libSceNet, net_unreachable, implemented)
ORBIS_EXPORT("sceNetRecv", libSceNet, net_unreachable, implemented)
ORBIS_EXPORT("sceNetRecvfrom", libSceNet, net_unreachable, implemented)
ORBIS_EXPORT("sceNetSetsockopt", libSceNet, net_unreachable, implemented)
ORBIS_EXPORT("sceNetGetsockopt", libSceNet, net_unreachable, implemented)
ORBIS_EXPORT("sceNetGetsockname", libSceNet, net_unreachable, implemented)
ORBIS_EXPORT("sceNetShutdown", libSceNet, net_unreachable, implemented)
ORBIS_EXPORT("sceNetSocketClose", libSceNet, net_unreachable, implemented)
ORBIS_EXPORT("sceNetSocketAbort", libSceNet, net_unreachable, implemented)
ORBIS_EXPORT("sceNetEpollControl", libSceNet, net_unreachable, implemented)
ORBIS_EXPORT("sceNetEpollWait", libSceNet, net_unreachable, implemented)
ORBIS_EXPORT("sceNetEpollAbort", libSceNet, net_unreachable, implemented)
ORBIS_EXPORT("sceNetResolverStartNtoa", libSceNet, net_unreachable, implemented)
ORBIS_EXPORT("sceNetResolverStartAton", libSceNet, net_unreachable, implemented)
ORBIS_EXPORT("sceNetCtlGetState", libSceNetCtl, netctl_state, implemented)
ORBIS_EXPORT("sceNetCtlGetInfo", libSceNetCtl, netctl_info, implemented)
ORBIS_EXPORT("sceNetCtlRegisterCallback", libSceNetCtl, netctl_register, implemented)
ORBIS_EXPORT("sceNetCtlCheckCallback", libSceNetCtl, ok_void, stub)
ORBIS_EXPORT("sceNetCtlUnregisterCallback", libSceNetCtl, ok_void, stub)
ORBIS_EXPORT("sceNetCtlGetNatInfo", libSceNetCtl, netctl_nat, implemented)
ORBIS_EXPORT("sceSslInit", libSceSsl, lib_init_id, implemented)
ORBIS_EXPORT("sceSslTerm", libSceSsl, ok_void, stub)
ORBIS_EXPORT("sceHttpInit", libSceHttp, lib_init_id, implemented)
ORBIS_EXPORT("sceHttpTerm", libSceHttp, ok_void, stub)
ORBIS_EXPORT("sceHttpCreateTemplate", libSceHttp, lib_init_id, implemented)
ORBIS_EXPORT("sceHttpDeleteTemplate", libSceHttp, ok_void, stub)
ORBIS_EXPORT("sceHttpCreateConnectionWithURL", libSceHttp, lib_init_id, implemented)
ORBIS_EXPORT("sceHttpCreateRequestWithURL", libSceHttp, lib_init_id, implemented)
ORBIS_EXPORT("sceHttpSendRequest", libSceHttp, http_fail, implemented)
ORBIS_EXPORT("sceHttpCreateEpoll", libSceHttp, http_epoll, implemented)
ORBIS_EXPORT("sceHttpSetNonblock", libSceHttp, ok_void, stub)
ORBIS_EXPORT("sceHttpSetConnectTimeOut", libSceHttp, ok_void, stub)
ORBIS_EXPORT("sceHttpsEnableOption", libSceHttp, ok_void, stub)
ORBIS_EXPORT("sceHttpsDisableOption", libSceHttp, ok_void, stub)
ORBIS_EXPORT("sceHttpAddRequestHeader", libSceHttp, ok_void, stub)
ORBIS_EXPORT("sceHttpSetRequestContentLength", libSceHttp, ok_void, stub)
ORBIS_EXPORT("sceHttpDeleteConnection", libSceHttp, ok_void, stub)
ORBIS_EXPORT("sceHttpDeleteRequest", libSceHttp, ok_void, stub)
ORBIS_EXPORT("sceHttpAbortWaitRequest", libSceHttp, ok_void, stub)
ORBIS_EXPORT("sceHttpDestroyEpoll", libSceHttp, ok_void, stub)
ORBIS_EXPORT("sceHttpSetEpoll", libSceHttp, ok_void, stub)
ORBIS_EXPORT("sceHttpUnsetEpoll", libSceHttp, ok_void, stub)
ORBIS_EXPORT("sceHttpWaitRequest", libSceHttp, http_wait, implemented)
ORBIS_EXPORT("sceHttpGetStatusCode", libSceHttp, http_fail, implemented)
ORBIS_EXPORT("sceHttpGetResponseContentLength", libSceHttp, http_fail, implemented)
ORBIS_EXPORT("sceHttpReadData", libSceHttp, http_fail, implemented)
ORBIS_EXPORT("sceNpGetState", libSceNpManager, np_state, implemented)
ORBIS_EXPORT("sceNpGetOnlineId", libSceNpManager, np_signed_out, implemented)
ORBIS_EXPORT("sceNpGetNpId", libSceNpManager, np_signed_out, implemented)
ORBIS_EXPORT("sceNpRegisterStateCallback", libSceNpManager, lib_init_id, implemented)
ORBIS_EXPORT("sceNpUnregisterStateCallback", libSceNpManager, ok_void, stub)
ORBIS_EXPORT("sceNpRegisterGamePresenceCallback", libSceNpManager, ok_void, stub)
ORBIS_EXPORT("sceNpRegisterPlusEventCallback", libSceNpManager, lib_init_id, implemented)
ORBIS_EXPORT("sceNpUnregisterPlusEventCallback", libSceNpManager, ok_void, stub)
ORBIS_EXPORT("sceNpCheckCallback", libSceNpManager, ok_void, stub)
ORBIS_EXPORT("sceNpSetNpTitleId", libSceNpManager, ok_void, stub)
ORBIS_EXPORT("sceNpNotifyPlusFeature", libSceNpManager, ok_void, stub)
ORBIS_EXPORT("sceNpSetContentRestriction", libSceNpManager, ok_void, stub)
ORBIS_EXPORT("sceNpCreateAsyncRequest", libSceNpManager, lib_init_id, implemented)
ORBIS_EXPORT("sceNpDeleteRequest", libSceNpManager, ok_void, stub)
ORBIS_EXPORT("sceNpAbortRequest", libSceNpManager, ok_void, stub)
ORBIS_EXPORT("sceNpPollAsync", libSceNpManager, np_poll, implemented)
ORBIS_EXPORT("sceNpCheckNpAvailability", libSceNpManager, np_signed_out, implemented)
/* orbisport (2026-11-13): the "A" (user id) NpManager calls and the NpToolkit hooks Ghost of
 * Tsushima imports. As generic stubs they all returned NP_ERROR_NOT_INITIALIZED (stubs.c), which a
 * PS4 never answers: NP is always up, the user is signed out. GoT's Psn thread put that error in
 * an ErrorDialog, and its bundled NpToolkit2 could not register with NpManager / NetCtl.
 * Requests and callbacks succeed; user queries answer SIGNED_OUT, as the non-A versions above. */
ORBIS_EXPORT("sceNpCreateRequest", libSceNpManager, lib_init_id, implemented)
ORBIS_EXPORT("sceNpCheckNpAvailabilityA", libSceNpManager, np_signed_out, implemented)
ORBIS_EXPORT("sceNpGetAccountIdA", libSceNpManager, np_signed_out, implemented)
ORBIS_EXPORT("sceNpGetAccountCountryA", libSceNpManager, np_signed_out, implemented)
ORBIS_EXPORT("sceNpGetParentalControlInfoA", libSceNpManager, np_signed_out, implemented)
ORBIS_EXPORT("sceNpGetUserIdByAccountId", libSceNpManager, np_signed_out, implemented)
ORBIS_EXPORT("sceNpRegisterStateCallbackA", libSceNpManager, lib_init_id, implemented)
ORBIS_EXPORT("sceNpRegisterNpReachabilityStateCallback", libSceNpManager, ok_void, implemented)
ORBIS_EXPORT("sceNpRegisterStateCallbackForToolkit", libSceNpManagerForToolkit, lib_init_id,
             implemented)
ORBIS_EXPORT("sceNpUnregisterStateCallbackForToolkit", libSceNpManagerForToolkit, ok_void,
             implemented)
ORBIS_EXPORT("sceNpCheckCallbackForLib", libSceNpManagerForToolkit, ok_void, implemented)
ORBIS_EXPORT("sceNetCtlInit", libSceNetCtl, ok_void, implemented)
ORBIS_EXPORT("sceNetCtlRegisterCallbackForNpToolkit", libSceNetCtlForNpToolkit, netctl_register,
             implemented)
ORBIS_EXPORT("sceNetCtlUnregisterCallbackForNpToolkit", libSceNetCtlForNpToolkit, ok_void,
             implemented)
ORBIS_EXPORT("sceNetCtlCheckCallbackForNpToolkit", libSceNetCtlForNpToolkit, ok_void, implemented)
ORBIS_EXPORT("sceNpGetParentalControlInfo", libSceNpManager, np_signed_out, implemented)
ORBIS_EXPORT("sceNpCheckPlus", libSceNpManager, np_signed_out, implemented)
ORBIS_EXPORT("sceNpGetGamePresenceStatus", libSceNpManager, np_signed_out, implemented)
ORBIS_EXPORT("sceNpCmpNpId", libSceNpCommonCompat, np_compare, implemented)
ORBIS_EXPORT("sceNpCmpOnlineId", libSceNpCommonCompat, np_compare, implemented)
ORBIS_EXPORT("sceNpAuthCreateAsyncRequest", libSceNpAuth, lib_init_id, implemented)
ORBIS_EXPORT("sceNpAuthDeleteRequest", libSceNpAuth, ok_void, stub)
ORBIS_EXPORT("sceNpAuthPollAsync", libSceNpAuth, np_poll, implemented)
ORBIS_EXPORT("sceNpAuthGetAuthorizationCode", libSceNpAuth, np_signed_out, implemented)
ORBIS_EXPORT("sceNpLookupCreateTitleCtx", libSceNpUtility, lib_init_id, implemented)
ORBIS_EXPORT("sceNpLookupDeleteTitleCtx", libSceNpUtility, ok_void, stub)
ORBIS_EXPORT("sceNpLookupCreateAsyncRequest", libSceNpUtility, lib_init_id, implemented)
ORBIS_EXPORT("sceNpLookupDeleteRequest", libSceNpUtility, ok_void, stub)
ORBIS_EXPORT("sceNpLookupAbortRequest", libSceNpUtility, ok_void, stub)
ORBIS_EXPORT("sceNpLookupPollAsync", libSceNpUtility, np_poll, implemented)
ORBIS_EXPORT("sceNpLookupNpId", libSceNpUtility, np_signed_out, implemented)
ORBIS_EXPORT("sceNpScoreCreateNpTitleCtx", libSceNpScore, lib_init_id, implemented)
ORBIS_EXPORT("sceNpScoreDeleteNpTitleCtx", libSceNpScore, ok_void, stub)
ORBIS_EXPORT("sceNpScoreCreateRequest", libSceNpScore, lib_init_id, implemented)
ORBIS_EXPORT("sceNpScoreDeleteRequest", libSceNpScore, ok_void, stub)
ORBIS_EXPORT("sceNpScoreAbortRequest", libSceNpScore, ok_void, stub)
ORBIS_EXPORT("sceNpWebApiInitialize", libSceNpWebApi, lib_init_id, implemented)
ORBIS_EXPORT("sceNpWebApiTerminate", libSceNpWebApi, ok_void, stub)
ORBIS_EXPORT("sceNpWebApiCreateContext", libSceNpWebApi, np_signed_out, implemented)
ORBIS_EXPORT("sceNpWebApiCreateRequest", libSceNpWebApi, np_signed_out, implemented)
ORBIS_EXPORT("sceNpWebApiSendRequest", libSceNpWebApi, np_signed_out, implemented)
ORBIS_EXPORT("sceNpWebApiDeleteRequest", libSceNpWebApi, ok_void, stub)
ORBIS_EXPORT("sceNpWebApiAbortRequest", libSceNpWebApi, ok_void, stub)
ORBIS_EXPORT("sceNpWebApiDeleteContext", libSceNpWebApi, ok_void, stub)
ORBIS_EXPORT("sceNpWebApiReadData", libSceNpWebApi, np_signed_out, implemented)
ORBIS_EXPORT("sceNpWebApiGetHttpStatusCode", libSceNpWebApi, np_signed_out, implemented)
ORBIS_EXPORT("sceNpWebApiGetHttpResponseHeaderValue", libSceNpWebApi, np_signed_out, implemented)
ORBIS_EXPORT("sceNpWebApiGetHttpResponseHeaderValueLength", libSceNpWebApi, np_signed_out,
             implemented)
ORBIS_EXPORT("sceNpWebApiCreatePushEventFilter", libSceNpWebApi, np_signed_out, implemented)
ORBIS_EXPORT("sceNpWebApiDeletePushEventFilter", libSceNpWebApi, ok_void, stub)
ORBIS_EXPORT("sceNpWebApiRegisterPushEventCallback", libSceNpWebApi, np_signed_out, implemented)
ORBIS_EXPORT("sceNpWebApiUnregisterPushEventCallback", libSceNpWebApi, ok_void, stub)
ORBIS_EXPORT("sceNpWebApiUtilityParseNpId", libSceNpWebApi, np_signed_out, implemented)
ORBIS_EXPORT("sceNpMatching2ContextStart", libSceNpMatching2, np_signed_out, implemented)
ORBIS_EXPORT("sceNpMatching2ContextStop", libSceNpMatching2, ok_void, stub)
ORBIS_EXPORT("sceNpMatching2DestroyContext", libSceNpMatching2, ok_void, stub)
ORBIS_EXPORT("sceNpMatching2RegisterContextCallback", libSceNpMatching2, ok_void, stub)
ORBIS_EXPORT("sceNpMatching2RegisterLobbyEventCallback", libSceNpMatching2, ok_void, stub)
ORBIS_EXPORT("sceNpMatching2RegisterRoomEventCallback", libSceNpMatching2, ok_void, stub)
ORBIS_EXPORT("sceNpMatching2RegisterSignalingCallback", libSceNpMatching2, ok_void, stub)
ORBIS_EXPORT("sceNpMatching2SetDefaultRequestOptParam", libSceNpMatching2, ok_void, stub)
ORBIS_EXPORT("sceNpMatching2CreateJoinRoom", libSceNpMatching2, np_signed_out, implemented)
ORBIS_EXPORT("sceNpMatching2JoinRoom", libSceNpMatching2, np_signed_out, implemented)
ORBIS_EXPORT("sceNpMatching2LeaveRoom", libSceNpMatching2, np_signed_out, implemented)
ORBIS_EXPORT("sceNpMatching2SearchRoom", libSceNpMatching2, np_signed_out, implemented)
ORBIS_EXPORT("sceNpMatching2GetServerId", libSceNpMatching2, np_signed_out, implemented)
ORBIS_EXPORT("sceNpMatching2GetWorldInfoList", libSceNpMatching2, np_signed_out, implemented)
ORBIS_EXPORT("sceNpMatching2GetLobbyInfoList", libSceNpMatching2, np_signed_out, implemented)
ORBIS_EXPORT("sceNpMatching2JoinLobby", libSceNpMatching2, np_signed_out, implemented)
ORBIS_EXPORT("sceNpMatching2LeaveLobby", libSceNpMatching2, np_signed_out, implemented)
ORBIS_EXPORT("sceNpMatching2GrantRoomOwner", libSceNpMatching2, np_signed_out, implemented)
ORBIS_EXPORT("sceNpMatching2KickoutRoomMember", libSceNpMatching2, np_signed_out, implemented)
ORBIS_EXPORT("sceNpMatching2SetRoomDataExternal", libSceNpMatching2, np_signed_out, implemented)
ORBIS_EXPORT("sceNpMatching2SetRoomDataInternal", libSceNpMatching2, np_signed_out, implemented)
ORBIS_EXPORT("sceNpMatching2SetRoomMemberDataInternal", libSceNpMatching2, np_signed_out,
             implemented)
ORBIS_EXPORT("sceNpMatching2SignalingGetConnectionStatus", libSceNpMatching2, np_signed_out,
             implemented)
ORBIS_EXPORT("sceNpMatching2SignalingGetPingInfo", libSceNpMatching2, np_signed_out, implemented)
ORBIS_EXPORT("sceNpSignalingDeleteContext", libSceNpSignaling, ok_void, stub)
ORBIS_EXPORT("sceNpSignalingActivateConnection", libSceNpSignaling, np_signed_out, implemented)
ORBIS_EXPORT("sceNpSignalingDeactivateConnection", libSceNpSignaling, ok_void, stub)
ORBIS_EXPORT("sceNpSignalingGetConnectionStatus", libSceNpSignaling, np_signed_out, implemented)
ORBIS_EXPORT("sceNpScoreCensorComment", libSceNpScore, np_signed_out, implemented)
ORBIS_EXPORT("sceNpScoreSanitizeComment", libSceNpScore, np_signed_out, implemented)
ORBIS_EXPORT("sceNpScoreGetBoardInfo", libSceNpScore, np_signed_out, implemented)
ORBIS_EXPORT("sceNpScoreGetGameData", libSceNpScore, np_signed_out, implemented)
ORBIS_EXPORT("sceNpScoreGetRankingByNpIdPcId", libSceNpScore, np_signed_out, implemented)
ORBIS_EXPORT("sceNpScoreGetRankingByRange", libSceNpScore, np_signed_out, implemented)
ORBIS_EXPORT("sceNpScoreRecordGameData", libSceNpScore, np_signed_out, implemented)
ORBIS_EXPORT("sceNpScoreRecordScore", libSceNpScore, np_signed_out, implemented)
ORBIS_EXPORT("sceNpScoreSetPlayerCharacterId", libSceNpScore, ok_void, stub)
ORBIS_EXPORT("sceVoiceCreatePort", libSceVoice, voice_port, implemented)
ORBIS_EXPORT("sceVoiceDeletePort", libSceVoice, ok_void, stub)
ORBIS_EXPORT("sceVoiceConnectIPortToOPort", libSceVoice, ok_void, stub)
ORBIS_EXPORT("sceVoiceDisconnectIPortFromOPort", libSceVoice, ok_void, stub)
ORBIS_EXPORT("sceVoiceStart", libSceVoice, ok_void, stub)
ORBIS_EXPORT("sceVoiceStop", libSceVoice, ok_void, stub)
ORBIS_EXPORT("sceVoiceGetPortInfo", libSceVoice, voice_info, implemented)
ORBIS_EXPORT("sceVoiceReadFromOPort", libSceVoice, voice_read, implemented)
ORBIS_EXPORT("sceVoiceWriteToIPort", libSceVoice, ok_void, stub)
ORBIS_EXPORT("sceAudioInInput", libSceAudioIn, audio_in_open, implemented)
ORBIS_EXPORT("sceAudioInClose", libSceAudioIn, audio_in_open, implemented)
ORBIS_EXPORT("sceNpMatching2Initialize", libSceNpMatching2, ok_void, stub)
ORBIS_EXPORT("sceNpMatching2Terminate", libSceNpMatching2, ok_void, stub)
ORBIS_EXPORT("sceNpMatching2CreateContext", libSceNpMatching2, np_signed_out, implemented)
ORBIS_EXPORT("sceNpSignalingInitialize", libSceNpSignaling, ok_void, stub)
ORBIS_EXPORT("sceNpSignalingTerminate", libSceNpSignaling, ok_void, stub)
ORBIS_EXPORT("sceNpSignalingCreateContext", libSceNpSignaling, np_signed_out, implemented)
ORBIS_EXPORT("sceCommonDialogInitialize", libSceCommonDialog, ok_void, stub)
ORBIS_EXPORT("sceMsgDialogInitialize", libSceMsgDialog, msg_init, implemented)
ORBIS_EXPORT("sceMsgDialogOpen", libSceMsgDialog, msg_open, implemented)
ORBIS_EXPORT("sceMsgDialogUpdateStatus", libSceMsgDialog, msg_status, implemented)
ORBIS_EXPORT("sceMsgDialogTerminate", libSceMsgDialog, msg_term, implemented)
ORBIS_EXPORT("sceErrorDialogInitialize", libSceErrorDialog, errordlg_init, implemented)
ORBIS_EXPORT("sceErrorDialogOpen", libSceErrorDialog, errordlg_open, implemented)
ORBIS_EXPORT("sceErrorDialogUpdateStatus", libSceErrorDialog, errordlg_status, implemented)
ORBIS_EXPORT("sceErrorDialogGetStatus", libSceErrorDialog, errordlg_status, implemented)
ORBIS_EXPORT("sceErrorDialogClose", libSceErrorDialog, errordlg_close, implemented)
ORBIS_EXPORT("sceErrorDialogTerminate", libSceErrorDialog, errordlg_term, implemented)
ORBIS_EXPORT("sceMsgDialogClose", libSceMsgDialog, msg_close, implemented)
ORBIS_EXPORT("sceMsgDialogProgressBarSetValue", libSceMsgDialog, msg_progress, implemented)
ORBIS_EXPORT("sceMsgDialogGetResult", libSceMsgDialog, msg_result, implemented)
ORBIS_EXPORT("sceMsgDialogGetStatus", libSceMsgDialog, msg_status, implemented)
ORBIS_EXPORT("sceSaveDataDialogInitialize", libSceSaveDataDialog, save_init, implemented)
ORBIS_EXPORT("sceSaveDataDialogOpen", libSceSaveDataDialog, save_open, implemented)
ORBIS_EXPORT("sceSaveDataDialogUpdateStatus", libSceSaveDataDialog, save_status, implemented)
ORBIS_EXPORT("sceSaveDataDialogTerminate", libSceSaveDataDialog, save_term, implemented)
ORBIS_EXPORT("sceSaveDataDialogGetStatus", libSceSaveDataDialog, save_status, implemented)
ORBIS_EXPORT("sceSaveDataDialogClose", libSceSaveDataDialog, save_close, implemented)
ORBIS_EXPORT("sceSaveDataDialogProgressBarSetValue", libSceSaveDataDialog, save_progress,
             implemented)
ORBIS_EXPORT("sceSaveDataDialogGetResult", libSceSaveDataDialog, save_result, implemented)
ORBIS_EXPORT("sceSaveDataDialogIsReadyToDisplay", libSceSaveDataDialog, save_ready, implemented)
ORBIS_EXPORT("sceNpProfileDialogInitialize", libSceNpProfileDialog, profile_init, implemented)
ORBIS_EXPORT("sceNpProfileDialogOpen", libSceNpProfileDialog, profile_open, implemented)
ORBIS_EXPORT("sceNpProfileDialogUpdateStatus", libSceNpProfileDialog, profile_status, implemented)
ORBIS_EXPORT("sceNpProfileDialogTerminate", libSceNpProfileDialog, profile_term, implemented)
ORBIS_EXPORT("sceNpProfileDialogGetResult", libSceNpProfileDialog, profile_result, implemented)
ORBIS_EXPORT("sceNpCommerceDialogInitialize", libSceNpCommerce, commerce_init, implemented)
ORBIS_EXPORT("sceNpCommerceDialogOpen", libSceNpCommerce, commerce_open, implemented)
ORBIS_EXPORT("sceNpCommerceDialogUpdateStatus", libSceNpCommerce, commerce_status, implemented)
ORBIS_EXPORT("sceNpCommerceDialogTerminate", libSceNpCommerce, commerce_term, implemented)
ORBIS_EXPORT("sceImeDialogInit", libSceImeDialog, ime_init, implemented)
ORBIS_EXPORT("sceImeDialogGetStatus", libSceImeDialog, ime_status, implemented)
ORBIS_EXPORT("sceImeDialogGetResult", libSceImeDialog, ime_result, implemented)
ORBIS_EXPORT("sceImeDialogTerm", libSceImeDialog, ime_term, implemented)
ORBIS_EXPORT("sceImeDialogAbort", libSceImeDialog, ime_term, implemented)
ORBIS_EXPORT("sceImeKeyboardOpen", libSceIme, ok_void, implemented)
ORBIS_EXPORT("sceImeKeyboardClose", libSceIme, ok_void, implemented)
ORBIS_EXPORT("sceImeKeyboardUpdate", libSceIme, ok_void, implemented)
ORBIS_EXPORT("sceImeUpdate", libSceIme, ok_void, implemented)
ORBIS_EXPORT("sceNpTrophyCreateContext", libSceNpTrophy, trophy_context, implemented)
ORBIS_EXPORT("sceNpTrophyCreateHandle", libSceNpTrophy, trophy_handle, implemented)
ORBIS_EXPORT("sceNpTrophyRegisterContext", libSceNpTrophy, trophy_register, implemented)
ORBIS_EXPORT("sceNpTrophyUnlockTrophy", libSceNpTrophy, trophy_unlock, implemented)
ORBIS_EXPORT("sceNpTrophyGetGameInfo", libSceNpTrophy, trophy_game_info, implemented)
ORBIS_EXPORT("sceNpTrophyGetTrophyInfo", libSceNpTrophy, trophy_info, implemented)
ORBIS_EXPORT("sceNpTrophyGetTrophyUnlockState", libSceNpTrophy, trophy_unlock_state, implemented)
ORBIS_EXPORT("sceNpTrophyAbortHandle", libSceNpTrophy, trophy_release, implemented)
ORBIS_EXPORT("sceNpTrophyDestroyHandle", libSceNpTrophy, trophy_release, implemented)
ORBIS_EXPORT("sceNpTrophyDestroyContext", libSceNpTrophy, trophy_release, implemented)
ORBIS_EXPORT("scePlayGoInitialize", libScePlayGo, playgo_init, implemented)
ORBIS_EXPORT("scePlayGoOpen", libScePlayGo, playgo_open, implemented)
ORBIS_EXPORT("scePlayGoGetChunkId", libScePlayGo, playgo_chunk_ids, implemented)
ORBIS_EXPORT("scePlayGoGetLocus", libScePlayGo, playgo_locus, implemented)
ORBIS_EXPORT("scePlayGoSetInstallSpeed", libScePlayGo, playgo_speed, implemented)
ORBIS_EXPORT("scePlayGoGetInstallSpeed", libScePlayGo, playgo_get_speed, implemented)
ORBIS_EXPORT("scePlayGoGetProgress", libScePlayGo, playgo_progress, implemented)
ORBIS_EXPORT("scePlayGoGetEta", libScePlayGo, playgo_get_eta, implemented)
ORBIS_EXPORT("scePlayGoGetToDoList", libScePlayGo, playgo_get_todo_list, implemented)
ORBIS_EXPORT("scePlayGoPrefetch", libScePlayGo, playgo_prefetch, implemented)
ORBIS_EXPORT("scePlayGoSetToDoList", libScePlayGo, playgo_todo, implemented)
ORBIS_EXPORT("scePlayGoClose", libScePlayGo, playgo_close, implemented)
ORBIS_EXPORT("scePlayGoTerminate", libScePlayGo, playgo_terminate, implemented)
ORBIS_EXPORT("sceMouseInit", libSceMouse, ok_void, stub)
ORBIS_EXPORT("sceMouseOpen", libSceMouse, lib_init_id, implemented)
ORBIS_EXPORT("sceMouseRead", libSceMouse, mouse_read, implemented)
ORBIS_EXPORT("sceMouseClose", libSceMouse, ok_void, stub)
ORBIS_EXPORT("sceAudioInOpen", libSceAudioIn, audio_in_open, implemented)
ORBIS_EXPORT("sceVoiceInit", libSceVoice, ok_void, stub)
ORBIS_EXPORT("sceVoiceEnd", libSceVoice, ok_void, stub)
