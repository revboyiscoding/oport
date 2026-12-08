// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* MP3 behind libSceAjm (mp3.c, FFmpeg): frame header parsing and decoding. */
#ifndef ORBIS_HLE_AJM_MP3_H
#define ORBIS_HLE_AJM_MP3_H
#include <stdint.h>

/* AjmDecMp3ParseFrame's result, guest layout. */
typedef struct {
    uint64_t frame_size;
    uint32_t num_channels, samples_per_channel, bitrate, sample_rate, encoder_delay, num_frames,
        total_samples, ofl_type;
} Mp3Frame;

/* An FFmpeg MP3 decoder with its packet and frame (mp3.c). */
typedef struct Mp3Decoder Mp3Decoder;

/* The frame header at `data` (`size` bytes) into *frame: rate, bitrate, channels, samples and
 * frame size; with `parse_ofl` also the gapless metadata of a Xing/Info, VBRI or FGH tag.
 * `layer3_only` rejects layers 1 and 2. 0, or -1 when it is not a valid frame header. */
int runtime_mp3_parse(const unsigned char *data, uint32_t size, int parse_ofl, int layer3_only,
                      Mp3Frame *frame);

/* A new decoder, or NULL. */
Mp3Decoder *runtime_mp3_open(void);

/* Frees a decoder (NULL is ignored). */
void runtime_mp3_close(Mp3Decoder *decoder);

/* Drops what the decoder has buffered (a seek or a new stream). */
void runtime_mp3_reset(Mp3Decoder *decoder);

/* One whole frame in, interleaved float out (at most `max_samples` per channel); *channels gets
 * the channel count. Returns samples per channel (0 while the decoder buffers), or -1 for a codec
 * error. */
int runtime_mp3_decode(Mp3Decoder *decoder, const unsigned char *data, int size, float *pcm,
                       int max_samples, int *channels);

#endif
