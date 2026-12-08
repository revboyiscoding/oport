// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* Ported from SpartanPort (GPL-2.0-or-later). Changes after porting are noted where they are
 * made. */
/* libSceAudioOut on SDL3 audio streams. sceAudioOutOutput returns once per
 * buffer period on a steady clock, like PS4 hardware: FMOD's output thread
 * reads 256-frame slots out of its mixer's 512-frame ring, and returning in
 * bursts (whenever the device pulls a quantum) lets it overtake the mixer and
 * play stale halves - a click every 10.7 ms. The lowest SDL queue level of
 * each window is steered to two buffers (silence prefill on underrun, ±3%
 * cadence corrections), which also absorbs device clock drift. Without an audio device (headless runs, ORBIS_AUDIO=none)
 * ports only follow the clock. */
#define _GNU_SOURCE
#include "common/orbis_export.h"
#include "common/port_compat.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
#include <SDL3/SDL.h>

ORBIS_ORIGIN("ported:spartanport")

#define PORTS               25
#define ERR_NOT_OPENED      ((int32_t)0x80260001)
#define ERR_INVALID_PORT    ((int32_t)0x80260003)
#define ERR_INVALID_POINTER ((int32_t)0x80260004)
#define ERR_PORT_FULL       ((int32_t)0x80260005)
#define ERR_INVALID_SIZE    ((int32_t)0x80260006)
#define ERR_INVALID_FORMAT  ((int32_t)0x80260007)
#define ERR_INVALID_FREQ    ((int32_t)0x80260008)
#define ERR_INVALID_VOLUME  ((int32_t)0x80260009)
#define ERR_INVALID_TYPE    ((int32_t)0x8026000A)
#define ERR_ALREADY_INIT    ((int32_t)0x8026000E)
#define ERR_NOT_INIT        ((int32_t)0x8026000F)
#define VOLUME_0DB          32768
/* The only sample rate, the largest port buffer (frames), and the largest converted buffer. */
#define SAMPLE_RATE 48000
#define MAX_FRAMES  2048
#define MAX_BUFFER  (MAX_FRAMES * 8 * 4)
/* Buffers per queue-level window, and the statistics interval (ORBIS_AUDIO_STATS). */
#define LEVEL_WINDOW 32
#define STATS_NS     5000000000u
/* A port handle: 0x20000000 | type << 16 | port. */
#define HANDLE_TAG  0x20000000
#define HANDLE_MASK 0x3f000000

/* An open port: its format, volume, SDL stream, pacing and queue-level state, and the optional
 * dump file and statistics. */
typedef struct {
    int used, type, channels, is_float, frames, sample_bytes, std_layout, downmix;
    int32_t volume[8];
    SDL_AudioStream *stream;
    /* Next return of sceAudioOutOutput. */
    uint64_t next_deadline_ns;
    int64_t adjust_ns;
    /* Queue level control: the lowest level of the current window, and buffers in it. */
    int window_min, window_count;
    uint64_t last_output_us;
    pthread_mutex_t lock;
    /* ORBIS_AUDIO_DUMP: raw converted PCM per port. */
    FILE *dump;
    int stats;
    /* ORBIS_AUDIO_STATS. */
    uint64_t stat_start_ns, stat_last_ns, stat_max_gap_ns;
    unsigned stat_starved, stat_buffers;
    int stat_min_queued;
} Port;

/* SceAudioOutPortState. */
typedef struct {
    uint16_t output;
    uint8_t channel, reserved;
    int16_t volume;
    uint16_t reroute;
    uint64_t flag, reserved64[2];
} PortState;
_Static_assert(sizeof(PortState) == 32, "AudioOut port state layout");

/* SceAudioOutOutputParam. */
typedef struct {
    int32_t handle;
    const void *data;
} OutputParam;

/* The ports each port type may use: main, BGM, voice, personal, pad speaker, Audio3d, aux. */
static const struct {
    int type, first, last;
} port_types[] = {{0, 0, 7},   {1, 8, 8},     {2, 9, 12},   {3, 13, 16},
                  {4, 17, 20}, {126, 21, 22}, {127, 23, 24}};

static pthread_mutex_t table_lock = PTHREAD_MUTEX_INITIALIZER;
static Port ports[PORTS];
static int initialized, sdl_ready = -1;

/* Monotonic nanoseconds. */
static uint64_t now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000u + (uint64_t)t.tv_nsec;
}

/* Sleeps until a monotonic deadline. Windows: in steps, as winpthreads' clock_nanosleep only takes
 * CLOCK_REALTIME (EINVAL otherwise). */
static void sleep_until(uint64_t deadline)
{
#ifdef _WIN32
    for (uint64_t now = now_ns(); now < deadline; now = now_ns())
        compat_sleep_ns(deadline - now);
#else
    struct timespec t = {(time_t)(deadline / 1000000000u), (long)(deadline % 1000000000u)};
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &t, NULL)) {
    }
#endif
}

/* 1 when SDL audio is up (ORBIS_AUDIO=none: never); started once, with the backend logged. */
static int sdl_audio(void)
{
    if (sdl_ready < 0) {
        const char *mode = getenv("ORBIS_AUDIO");
        sdl_ready = (!mode || strcmp(mode, "none")) && SDL_InitSubSystem(SDL_INIT_AUDIO);
        printf("Runtime: audio backend %s\n",
               sdl_ready ? SDL_GetCurrentAudioDriver() : "timer (silent)");
    }
    return sdl_ready;
}

/* The ports a port type may use; 0 for an unknown type. */
static int port_range(int type, int *first, int *last)
{
    for (size_t i = 0; i < sizeof(port_types) / sizeof(*port_types); ++i) {
        if (port_types[i].type == type) {
            *first = port_types[i].first;
            *last = port_types[i].last;
            return 1;
        }
    }
    return 0;
}

/* SDL's 7.1-to-stereo matrix keeps only ~0.21 of the front channels (-13.5 dB), so the game
   was far too quiet on stereo outputs. Folds SDL-ordered FL FR C LFE BL BR SL SR frames to
   stereo in place: fronts at full level, center and surrounds at -3 dB, LFE dropped, clamped.
   Returns the stereo byte count. */
static size_t downmix_stereo(unsigned char *buf, size_t frames, int is_float)
{
    const float k = 0.70710678f;
    for (size_t f = 0; f < frames; ++f) {
        float s[8], lr[2];
        for (int c = 0; c < 8; ++c) {
            if (is_float) {
                memcpy(&s[c], buf + (f * 8 + (size_t)c) * 4, 4);
            } else {
                int16_t v;
                memcpy(&v, buf + (f * 8 + (size_t)c) * 2, 2);
                s[c] = (float)v / 32768.0f;
            }
        }
        lr[0] = s[0] + k * (s[2] + s[4] + s[6]);
        lr[1] = s[1] + k * (s[2] + s[5] + s[7]);
        for (int c = 0; c < 2; ++c) {
            float v = lr[c] < -1.0f ? -1.0f : lr[c] > 1.0f ? 1.0f : lr[c];
            if (is_float) {
                memcpy(buf + (f * 2 + (size_t)c) * 4, &v, 4);
            } else {
                int16_t o = (int16_t)(v * 32767.0f);
                memcpy(buf + (f * 2 + (size_t)c) * 2, &o, 2);
            }
        }
    }
    return frames * 2 * (is_float ? 4u : 2u);
}

/* The open port of a handle; NULL with INVALID_PORT or NOT_OPENED in *error. Caller holds
 * table_lock. */
static Port *port_of(int32_t handle, int32_t *error)
{
    int id = handle & 0xff;
    if ((handle & HANDLE_MASK) != HANDLE_TAG || id >= PORTS) {
        *error = ERR_INVALID_PORT;
        return NULL;
    }
    if (!ports[id].used) {
        *error = ERR_NOT_OPENED;
        return NULL;
    }
    return &ports[id];
}

/* port_of under table_lock. */
static Port *find_port(int32_t handle, int32_t *error)
{
    pthread_mutex_lock(&table_lock);
    Port *p = port_of(handle, error);
    pthread_mutex_unlock(&table_lock);
    return p;
}

/* sceAudioOutInit: ALREADY_INIT on a second call. */
static ORBIS_ABI int32_t audio_init(void)
{
    pthread_mutex_lock(&table_lock);
    int32_t r = initialized ? ERR_ALREADY_INIT : 0;
    initialized = 1;
    pthread_mutex_unlock(&table_lock);
    return r;
}

/* Opens the port's SDL stream on the default device: 48 kHz in the port's sample format, stereo
 * when an 8-channel port plays on a stereo device (the port then downmixes). */
static void open_port_stream(Port *p)
{
    SDL_AudioSpec device;
    int device_frames;
    p->downmix =
        p->channels == 8 &&
        SDL_GetAudioDeviceFormat(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &device, &device_frames) &&
        device.channels == 2;
    SDL_AudioSpec spec = {p->is_float ? SDL_AUDIO_F32 : SDL_AUDIO_S16, p->downmix ? 2 : p->channels,
                          SAMPLE_RATE};
    p->stream = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, NULL, NULL);
}

#ifdef _WIN32
/* 1 when SDL offers the DirectSound driver. */
static int has_directsound(void)
{
    int n = SDL_GetNumAudioDrivers();
    for (int i = 0; i < n; ++i) {
        const char *d = SDL_GetAudioDriver(i);
        if (d && !strcmp(d, "directsound"))
            return 1;
    }
    return 0;
}

/* When WASAPI fails on Windows and the user hasn't forced a driver, audio restarts on DirectSound
 * and the port's stream is opened again; only while no other port has an active stream. */
static void try_audio_fallback(Port *p, int id)
{
    const char *driver = SDL_GetCurrentAudioDriver();
    if (!driver || strcmp(driver, "wasapi") || getenv("SDL_AUDIO_DRIVER"))
        return;
    for (int i = 0; i < PORTS; ++i) {
        if (ports[i].used && ports[i].stream)
            return;
    }
    if (!has_directsound())
        return;
    fprintf(stderr,
            "Runtime: SDL audio stream failed on wasapi (%s); trying directsound fallback for port "
            "%d\n",
            SDL_GetError(), id);
    SDL_QuitSubSystem(SDL_INIT_AUDIO);
    SDL_SetHintWithPriority(SDL_HINT_AUDIO_DRIVER, "directsound", SDL_HINT_OVERRIDE);
    sdl_ready = SDL_InitSubSystem(SDL_INIT_AUDIO);
    const char *new_driver = sdl_ready ? SDL_GetCurrentAudioDriver() : NULL;
    if (sdl_ready && new_driver && !strcmp(new_driver, "directsound")) {
        printf("Runtime: audio backend %s (fallback from wasapi)\n", new_driver);
        open_port_stream(p);
    } else {
        fprintf(stderr,
                "Runtime: failed to initialize directsound audio backend (current: %s, error: %s) "
                "for port %d\n",
                new_driver ? new_driver : "none", SDL_GetError(), id);
    }
}
#endif

/* The port's stream (with the Windows DirectSound fallback), started; without one the port uses the
 * timer sink. */
static void start_port_audio(Port *p, int id)
{
    open_port_stream(p);
#ifdef _WIN32
    if (!p->stream)
        try_audio_fallback(p, id);
#endif
    if (p->stream)
        SDL_ResumeAudioStreamDevice(p->stream);
    else
        fprintf(stderr, "Runtime: SDL audio stream failed (%s); port %d uses the timer sink\n",
                SDL_GetError(), id);
}

/* ORBIS_AUDIO_DUMP=<prefix>: the port's converted PCM goes to <prefix>.port<id>.<n>ch.<f32|s16>. */
static void open_port_dump(Port *p, int id)
{
    const char *dump = getenv("ORBIS_AUDIO_DUMP");
    if (!dump)
        return;
    char path[4096];
    snprintf(path, sizeof(path), "%s.port%d.%dch.%s", dump, id, p->downmix ? 2 : p->channels,
             p->is_float ? "f32" : "s16");
    p->dump = fopen(path, "wb");
}

/* sceAudioOutOpen: a port of `type` (its first free one) for buffers of `length` frames (a multiple
 * of 256, up to 2048) at 48 kHz in format `param & 0xff` (mono, stereo, 8 ch; s16 or float; 6 and 7:
 * 8 ch in standard layout). The handle is 0x20000000 | type << 16 | port. */
static ORBIS_ABI int32_t audio_open(int32_t user, int32_t type, int32_t index, uint32_t length,
                                    uint32_t freq, uint32_t param)
{
    (void)user;
    (void)index;
    if (!initialized)
        return ERR_NOT_INIT;
    if (!length || length > MAX_FRAMES || (length & 0xff))
        return ERR_INVALID_SIZE;
    if (freq != SAMPLE_RATE)
        return ERR_INVALID_FREQ;
    uint32_t format = param & 0xff;
    if (format > 7)
        return ERR_INVALID_FORMAT;
    int first, last;
    if (!port_range(type, &first, &last))
        return ERR_INVALID_TYPE;
    static const int channels[8] = {1, 2, 8, 1, 2, 8, 8, 8};
    pthread_mutex_lock(&table_lock);
    int id = -1;
    for (int i = first; i <= last; ++i) {
        if (!ports[i].used) {
            id = i;
            break;
        }
    }
    if (id < 0) {
        pthread_mutex_unlock(&table_lock);
        return ERR_PORT_FULL;
    }
    Port *p = &ports[id];
    memset(p, 0, sizeof(*p));
    pthread_mutex_init(&p->lock, NULL);
    p->used = 1;
    p->type = type;
    p->channels = channels[format];
    p->is_float = format >= 3 && format != 6;
    p->sample_bytes = p->is_float ? 4 : 2;
    p->frames = (int)length;
    p->std_layout = format >= 6;
    for (int c = 0; c < 8; ++c)
        p->volume[c] = VOLUME_0DB;
    if (sdl_audio())
        start_port_audio(p, id);
    p->stats = getenv("ORBIS_AUDIO_STATS") != NULL;
    open_port_dump(p, id);
    pthread_mutex_unlock(&table_lock);
    printf("Runtime: audio port %d opened (type %d, %d ch, %s, %u frames%s)\n", id, type,
           p->channels, p->is_float ? "float" : "s16", length,
           p->downmix ? ", downmixed to stereo" : "");
    return (type << 16) | id | HANDLE_TAG;
}

/* sceAudioOutClose: the stream and dump file go with the port. */
static ORBIS_ABI int32_t audio_close(int32_t handle)
{
    pthread_mutex_lock(&table_lock);
    int32_t error = 0;
    Port *p = port_of(handle, &error);
    if (p) {
        pthread_mutex_lock(&p->lock);
        if (p->stream)
            SDL_DestroyAudioStream(p->stream);
        if (p->dump)
            fclose(p->dump);
        p->dump = NULL;
        p->stream = NULL;
        p->used = 0;
        pthread_mutex_unlock(&p->lock);
    }
    pthread_mutex_unlock(&table_lock);
    return p ? 0 : error;
}

/* The game's buffer into `converted`: per-channel volume applied, and PS4 8ch (L R C LFE SL SR BL BR)
 * mapped to SDL 7.1 order unless the port uses the standard layout. */
static void convert_buffer(const Port *p, const void *data, unsigned char *converted)
{
    static const int remap[8] = {0, 1, 2, 3, 6, 7, 4, 5};
    for (size_t f = 0; f < (size_t)p->frames; ++f) {
        for (int c = 0; c < p->channels; ++c) {
            int target = p->channels == 8 && !p->std_layout ? remap[c] : c;
            size_t from = f * (size_t)p->channels + (size_t)c,
                   to = f * (size_t)p->channels + (size_t)target;
            float gain = (float)p->volume[c] / VOLUME_0DB;
            if (p->is_float) {
                float v;
                memcpy(&v, (const char *)data + from * 4, 4);
                v *= gain;
                memcpy(converted + to * 4, &v, 4);
            } else {
                int16_t v;
                memcpy(&v, (const char *)data + from * 2, 2);
                v = (int16_t)((float)v * gain);
                memcpy(converted + to * 2, &v, 2);
            }
        }
    }
}

/* ORBIS_AUDIO_STATS: buffers, the largest gap between them, the lowest queue level and starvations,
 * printed every 5 s. */
static void update_stats(Port *p)
{
    uint64_t now = now_ns();
    if (!p->stat_start_ns) {
        p->stat_start_ns = now;
        p->stat_min_queued = 1 << 30;
    } else if (now - p->stat_last_ns > p->stat_max_gap_ns) {
        p->stat_max_gap_ns = now - p->stat_last_ns;
    }
    p->stat_last_ns = now;
    ++p->stat_buffers;
    if (p->stream) {
        int queued = SDL_GetAudioStreamQueued(p->stream);
        if (queued < p->stat_min_queued)
            p->stat_min_queued = queued;
        if (queued == 0)
            ++p->stat_starved;
    }
    if (now - p->stat_start_ns >= STATS_NS) {
        printf("Audio stats port %d: %u buffers/5s (expected %u), max gap %.2f ms, min "
               "queued %d bytes, starved %u\n",
               (int)(p - ports), p->stat_buffers,
               (unsigned)(5u * SAMPLE_RATE / (unsigned)p->frames), p->stat_max_gap_ns / 1e6,
               p->stat_min_queued, p->stat_starved);
        p->stat_start_ns = now;
        p->stat_max_gap_ns = 0;
        p->stat_starved = 0;
        p->stat_buffers = 0;
        p->stat_min_queued = 1 << 30;
    }
}

/* Waits for the port's next period; the first buffer, or one after a stall of more than 8 periods,
 * restarts the cadence. */
static void pace(Port *p, uint64_t period)
{
    uint64_t now = now_ns();
    if (!p->next_deadline_ns || now > p->next_deadline_ns + 8 * period)
        p->next_deadline_ns = now;
    else
        sleep_until(p->next_deadline_ns);
    p->next_deadline_ns += period;
}

/* Queues a converted buffer on the port's stream. The device drains the queue in quanta (21 ms on
 * PipeWire), so the level is a sawtooth: its minimum over LEVEL_WINDOW buffers is steered to two
 * buffers by correcting the cadence 1/32 of a period; below one buffer, silence refills it first. */
static void feed_stream(Port *p, const unsigned char *converted, size_t bytes, uint64_t period)
{
    int low = 2 * (int)bytes, queued = SDL_GetAudioStreamQueued(p->stream);
    if (queued < (int)bytes) {
        static const unsigned char silence[MAX_BUFFER];
        SDL_PutAudioStreamData(p->stream, silence,
                               low - queued < (int)bytes ? low - queued : (int)bytes);
        queued = low;
    }
    if (!p->window_count || queued < p->window_min)
        p->window_min = queued;
    if (++p->window_count == LEVEL_WINDOW) {
        p->adjust_ns = p->window_min > low + 2 * (int)bytes ? (int64_t)(period / 32)
                       : p->window_min < low                ? -(int64_t)(period / 32)
                                                            : 0;
        p->window_count = 0;
    }
    p->next_deadline_ns += (uint64_t)p->adjust_ns;
    SDL_PutAudioStreamData(p->stream, converted, (int)bytes);
}

/* One buffer to a port (NULL data: none, only the output time). `pace_it`: wait for this port's
 * next period; sceAudioOutOutputs waits once for all its ports. Returns the samples taken. */
static int32_t output_port(int32_t handle, const void *data, int pace_it)
{
    int32_t error = 0;
    Port *p = find_port(handle, &error);
    if (!p)
        return error;
    pthread_mutex_lock(&p->lock);
    size_t samples = (size_t)p->frames * (size_t)p->channels,
           bytes = samples * (size_t)p->sample_bytes;
    uint64_t period = (uint64_t)p->frames * 1000000000u / SAMPLE_RATE;
    if (data) {
        unsigned char converted[MAX_BUFFER];
        convert_buffer(p, data, converted);
        if (p->downmix)
            bytes = downmix_stereo(converted, (size_t)p->frames, p->is_float);
        if (p->dump)
            fwrite(converted, 1, bytes, p->dump);
        if (p->stats)
            update_stats(p);
        if (pace_it)
            pace(p, period);
        if (p->stream)
            feed_stream(p, converted, bytes, period);
    }
    p->last_output_us = now_ns() / 1000;
    pthread_mutex_unlock(&p->lock);
    return data ? (int32_t)samples : 0;
}

/* sceAudioOutOutput: one buffer, paced. */
static ORBIS_ABI int32_t audio_output(int32_t handle, const void *data)
{
    return output_port(handle, data, 1);
}

/* sceAudioOutOutputs: one period per call for all ports (FMOD feeds main and BGM together: pacing
 * every port would halve the rate and starve both). The last port's samples, or the first error. */
static ORBIS_ABI int32_t audio_outputs(const OutputParam *params, uint32_t count)
{
    if (!params)
        return ERR_INVALID_POINTER;
    if (!count || count > PORTS)
        return ERR_PORT_FULL;
    int32_t result = 0;
    for (uint32_t i = 0; i < count; ++i) {
        int32_t r = output_port(params[i].handle, params[i].data, i == 0);
        if (r < 0)
            return r;
        result = r;
    }
    return result;
}

/* sceAudioOutSetVolume: the channels in `flags` (0..VOLUME_0DB each; INVALID_VOLUME stops at the
 * first bad one, the earlier ones set). */
static ORBIS_ABI int32_t audio_volume(int32_t handle, int32_t flags, const int32_t *volume)
{
    int32_t error = 0;
    Port *p = find_port(handle, &error);
    if (!p)
        return error;
    if (!volume)
        return ERR_INVALID_POINTER;
    pthread_mutex_lock(&p->lock);
    for (int c = 0; c < 8; ++c) {
        if (flags & (1 << c)) {
            if (volume[c] < 0 || volume[c] > VOLUME_0DB) {
                pthread_mutex_unlock(&p->lock);
                return ERR_INVALID_VOLUME;
            }
            p->volume[c] = volume[c];
        }
    }
    pthread_mutex_unlock(&p->lock);
    return 0;
}

/* sceAudioOutGetPortState: voice and personal ports report a headphone (0x40, mono), the pad speaker
 * port the pad speaker (0x04, mono, volume 127), the others the main output (0x01, up to stereo). */
static ORBIS_ABI int32_t audio_state(int32_t handle, PortState *state)
{
    int32_t error = 0;
    Port *p = find_port(handle, &error);
    if (!p)
        return error;
    if (!state)
        return ERR_INVALID_POINTER;
    memset(state, 0, sizeof(*state));
    switch (p->type) {
    case 2:
    case 3:
        state->output = 0x40;
        state->channel = 1;
        break;
    case 4:
        state->output = 0x04;
        state->channel = 1;
        state->volume = 127;
        break;
    default:
        state->output = 0x01;
        state->channel = (uint8_t)(p->channels > 2 ? 2 : p->channels);
        break;
    }
    return 0;
}

/* sceAudioOutGetLastOutputTime: microseconds (monotonic) of the port's last output. */
static ORBIS_ABI int32_t audio_last_time(int32_t handle, uint64_t *time)
{
    int32_t error = 0;
    Port *p = find_port(handle, &error);
    if (!p)
        return error;
    if (!time)
        return ERR_INVALID_POINTER;
    *time = p->last_output_us;
    return 0;
}

/* ---- exports ---- */
ORBIS_EXPORT("sceAudioOutInit", libSceAudioOut, audio_init, implemented)
ORBIS_EXPORT("sceAudioOutOpen", libSceAudioOut, audio_open, implemented)
ORBIS_EXPORT("sceAudioOutClose", libSceAudioOut, audio_close, implemented)
ORBIS_EXPORT("sceAudioOutOutput", libSceAudioOut, audio_output, implemented)
ORBIS_EXPORT("sceAudioOutOutputs", libSceAudioOut, audio_outputs, implemented)
ORBIS_EXPORT("sceAudioOutSetVolume", libSceAudioOut, audio_volume, implemented)
ORBIS_EXPORT("sceAudioOutGetPortState", libSceAudioOut, audio_state, implemented)
ORBIS_EXPORT("sceAudioOutGetLastOutputTime", libSceAudioOut, audio_last_time, implemented)
