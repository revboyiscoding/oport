// SPDX-FileCopyrightText: 2024 shadPS4 Emulator Project
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

/* libSceVideodec2: H.264 / HEVC access units decoded by FFmpeg into the game's NV12 frame buffers,
 * with the picture info written right after the picture, where the game reads it.
 *
 * Ported to C from shadPS4's src/core/libraries/videodec/videodec2.cpp, videodec2_impl.cpp and
 * video_utils.cpp (GPL-2.0-or-later, shadPS4 Emulator Project, checkout 4788f0b of 2026-11-10):
 * structure layouts, memory size estimates, error codes, decode / flush / reset behaviour and the
 * NV12 copy are theirs. Changed here: C, a fixed-size frame queue, no assert on a failed codec
 * open (an error code instead), and two pictures per output reported as an error, not an abort.
 * First user: Ghost of Tsushima (CUSA13323), 2026-11-11. */
#include "common/orbis_export.h"
#include "common/bytes.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <libavcodec/avcodec.h>
#include <libavutil/frame.h>
#include <libswscale/swscale.h>

ORBIS_ORIGIN("ported:shadps4")

#define ERR_API_FAIL            ((int32_t)0x811D0100)
#define ERR_STRUCT_SIZE         ((int32_t)0x811D0101)
#define ERR_ARGUMENT_POINTER    ((int32_t)0x811D0102)
#define ERR_DECODER_INSTANCE    ((int32_t)0x811D0103)
#define ERR_MEMORY_SIZE         ((int32_t)0x811D0104)
#define ERR_MEMORY_POINTER      ((int32_t)0x811D0105)
#define ERR_ACCESS_UNIT_SIZE    ((int32_t)0x811D010D)
#define ERR_ACCESS_UNIT_POINTER ((int32_t)0x811D010E)
#define ERR_CONFIG_INFO         ((int32_t)0x811D0200)
#define ERR_COMPUTE_PIPE_ID     ((int32_t)0x811D0201)
#define ERR_COMPUTE_QUEUE_ID    ((int32_t)0x811D0202)
#define ERR_CODEC_TYPE          ((int32_t)0x811D0204)
#define ERR_PIPELINE_DEPTH      ((int32_t)0x811D0206)
#define ERR_THREAD_PRIORITY     ((int32_t)0x811D0208)

/* Codec types. */
#define CODEC_AVC  1u
#define CODEC_HEVC 974921u
/* shadPS4's fake minimum size for the queries. */
#define MINIMUM_MEMORY_SIZE (16ull << 20)

/* SceVideodec2DecoderConfigInfo. */
typedef struct {
    uint64_t this_size;
    uint32_t resource_type, codec_type, profile, max_level;
    int32_t max_frame_width, max_frame_height, max_dpb_frame_count;
    uint32_t decode_pipeline_depth;
    void *compute_queue;
    uint64_t cpu_affinity_mask;
    int32_t cpu_thread_priority;
    uint8_t optimize_progressive_video, check_memory_type, reserved0, reserved1;
    void *extra_config_info;
} ConfigInfo;

/* SceVideodec2DecoderMemoryInfo. */
typedef struct {
    uint64_t this_size, cpu_memory_size;
    void *cpu_memory;
    uint64_t gpu_memory_size;
    void *gpu_memory;
    uint64_t cpu_gpu_memory_size;
    void *cpu_gpu_memory;
    uint64_t max_frame_buffer_size;
    uint32_t frame_buffer_alignment, reserved0;
} MemoryInfo;

/* SceVideodec2InputData: one access unit. */
typedef struct {
    uint64_t this_size;
    void *au_data;
    uint64_t au_size, pts_data, dts_data, attached_data;
} InputData;

/* SceVideodec2OutputInfo (the last two fields only in the newer version). */
typedef struct {
    uint64_t this_size;
    uint8_t is_valid, is_error_frame, picture_count;
    uint32_t codec_type, frame_width, frame_pitch, frame_height;
    void *frame_buffer;
    uint64_t frame_buffer_size;
    uint32_t frame_format, frame_pitch_in_bytes;
} OutputInfo;

/* SceVideodec2FrameBuffer. */
typedef struct {
    uint64_t this_size;
    void *frame_buffer;
    uint64_t frame_buffer_size;
    uint8_t is_accepted;
} FrameBuffer;

/* SceVideodec2DirectMemoryInfo. */
typedef struct {
    uint64_t this_size, memory_size;
    void *memory_addr;
    uint64_t reserved;
} DirectMemoryInfo;

/* SceVideodec2ComputeMemoryInfo. */
typedef struct {
    uint64_t this_size, cpu_gpu_memory_size;
    void *cpu_gpu_memory;
} ComputeMemoryInfo;

/* SceVideodec2ComputeConfigInfo. */
typedef struct {
    uint64_t this_size;
    uint16_t compute_pipe_id, compute_queue_id;
    uint8_t check_memory_type, reserved0;
    uint16_t reserved1;
} ComputeConfigInfo;

/* SceVideodec2AvcPictureInfo. */
typedef struct {
    uint64_t this_size;
    uint8_t is_valid;
    uint64_t pts_data, dts_data, attached_data;
    uint8_t idr_pictureflag, profile_idc, level_idc;
    uint32_t pic_width_in_mbs_minus1, pic_height_in_map_units_minus1;
    uint8_t frame_mbs_only_flag, frame_cropping_flag;
    uint32_t frame_crop_left_offset, frame_crop_right_offset, frame_crop_top_offset,
        frame_crop_bottom_offset;
    uint8_t aspect_ratio_info_present_flag, aspect_ratio_idc;
    uint16_t sar_width, sar_height;
    uint8_t video_signal_type_present_flag, video_format, video_full_range_flag,
        colour_description_present_flag, colour_primaries, transfer_characteristics,
        matrix_coefficients, timing_info_present_flag;
    uint32_t num_units_in_tick, time_scale;
    uint8_t fixed_frame_rate_flag, bitstream_restriction_flag, max_dec_frame_buffering,
        pic_struct_present_flag, pic_struct, field_pic_flag, bottom_field_flag,
        sequence_parameter_set_present_flag, picture_parameter_set_present_flag,
        au_delimiter_present_flag, end_of_sequence_present_flag, end_of_stream_present_flag,
        filler_data_present_flag, picture_timing_sei_present_flag,
        buffering_period_sei_present_flag, constraint_set0_flag, constraint_set1_flag,
        constraint_set2_flag, constraint_set3_flag, constraint_set4_flag, constraint_set5_flag;
} AvcPictureInfo;
_Static_assert(sizeof(ConfigInfo) == 0x48 && sizeof(MemoryInfo) == 0x48 &&
                   sizeof(InputData) == 0x30 && sizeof(OutputInfo) == 0x38 &&
                   sizeof(FrameBuffer) == 0x20 && sizeof(DirectMemoryInfo) == 0x20 &&
                   sizeof(ComputeMemoryInfo) == 0x18 && sizeof(ComputeConfigInfo) == 0x10 &&
                   sizeof(AvcPictureInfo) == 0x78,
               "Videodec2 guest layouts");

/* SceVideodec2HevcPictureInfo. */
typedef struct {
    uint64_t this_size;
    uint8_t is_valid;
    uint64_t pts_data, dts_data, attached_data;
    uint32_t pic_width_in_luma_samples, pic_height_in_luma_samples;
    uint8_t bit_depth_luma_minus8, bit_depth_chroma_minus8, timing_info_present_flag;
    uint32_t num_units_in_tick, time_scale, aspect_ratio_info_present_flag;
    uint8_t aspect_ratio_idc;
    uint16_t sar_width, sar_height;
    uint8_t video_signal_type_present_flag, video_format, video_full_range_flag,
        colour_description_present_flag, colour_primaries, transfer_characteristics, matrix_coeffs,
        frame_field_info_present_flag;
    uint32_t pic_struct, source_scan_type, duplicate_flag, conformance_window_flag,
        conf_win_left_offset, conf_win_right_offset, conf_win_top_offset, conf_win_bottom_offset,
        default_display_window_flag, def_disp_win_left_offset, def_disp_win_right_offset,
        def_disp_win_top_offset, def_disp_win_bottom_offset;
    uint8_t chroma_loc_info_present_flag, chroma_sample_loc_type_top_field,
        chroma_sample_loc_type_bottom_field, field_seq_flag, video_parameter_set_present_flag,
        sequence_parameter_set_present_flag, picture_parameter_set_present_flag,
        au_delimiter_present_flag, end_of_sequence_present_flag, end_of_stream_present_flag,
        filler_data_present_flag, picture_timing_sei_present_flag,
        buffering_period_sei_present_flag, frame_packing_arrangement_sei_present_flag,
        alternative_transfer_characteristics_sei_present_flag, idr_pictureflag, irap_picture_flag,
        general_profile_space, general_tier_flag, general_profile_idc,
        general_progressive_source_flag, general_interlaced_source_flag,
        general_frame_only_constraint_flag, general_level_idc, sub_layer_profile_present_flag,
        sub_layer_level_present_flag, sub_layer_profile_space, sub_layer_tier_flag,
        sub_layer_profile_idc, sub_layer_level_idc, sub_layer_ordering_info_present_flag,
        max_dec_pic_buffering_minus1, preferred_transfer_characteristics, frame_cropping_flag;
    uint32_t frame_crop_left_offset, frame_crop_right_offset, frame_crop_top_offset,
        frame_crop_bottom_offset;
} HevcPictureInfo;
_Static_assert(sizeof(HevcPictureInfo) == 0xB8, "Videodec2 HEVC picture info layout");
#define HEVC_INFO_SIZE sizeof(HevcPictureInfo)

/* Decoded frames a decoder holds. */
#define QUEUE 32

/* A decoder: FFmpeg's decoder, a converter to NV12, and a ring of decoded frames. */
typedef struct {
    AVCodecContext *codec;
    struct SwsContext *sws;
    uint32_t codec_type;
    AVFrame *queue[QUEUE];
    unsigned head, count;
} Decoder;

/* Moves every frame the decoder has ready into the queue (until it is full). */
static void drain(Decoder *d)
{
    while (d->count < QUEUE) {
        AVFrame *f = av_frame_alloc();
        if (!f)
            break;
        if (avcodec_receive_frame(d->codec, f) != 0) {
            av_frame_free(&f);
            break;
        }
        d->queue[(d->head + d->count++) % QUEUE] = f;
    }
}
/* The oldest queued frame, or NULL. */
static AVFrame *pop(Decoder *d)
{
    if (!d->count)
        return NULL;
    AVFrame *f = d->queue[d->head];
    d->head = (d->head + 1) % QUEUE;
    --d->count;
    return f;
}
/* Frees every queued frame. */
static void clear_queue(Decoder *d)
{
    for (AVFrame *f; (f = pop(d));)
        av_frame_free(&f);
}

/* A copy of a frame converted to NV12 (timestamps and attached data kept; a negative DTS becomes 0),
 * or NULL. */
static AVFrame *to_nv12(Decoder *d, AVFrame *src)
{
    AVFrame *out = av_frame_alloc();
    if (!out)
        return NULL;
    out->pts = src->pts;
    out->pkt_dts = src->pkt_dts < 0 ? 0 : src->pkt_dts;
    out->format = AV_PIX_FMT_NV12;
    out->width = src->width;
    out->height = src->height;
    out->opaque = src->opaque;
    if (av_frame_get_buffer(out, 0) < 0) {
        av_frame_free(&out);
        return NULL;
    }
    if (!d->sws)
        d->sws =
            sws_getContext(src->width, src->height, (enum AVPixelFormat)src->format, src->width,
                           src->height, AV_PIX_FMT_NV12, SWS_FAST_BILINEAR, NULL, NULL, NULL);
    if (!d->sws || sws_scale(d->sws, (const uint8_t *const *)src->data, src->linesize, 0,
                             src->height, out->data, out->linesize) < 0) {
        av_frame_free(&out);
        return NULL;
    }
    return out;
}

/* shadPS4 video_utils.cpp CopyNV12Data: pitch aligned to 64, height to 16, rows past the picture
 * repeat its last row. Returns 0 when it does not fit. */
static int copy_nv12(uint8_t *dst, uint64_t max_size, const AVFrame *src)
{
    const uint32_t pitch = align_up((uint32_t)src->width, 64),
                   height = align_up((uint32_t)src->height, 16);
    if ((uint64_t)pitch * height * 3 / 2 > max_size)
        return 0;
    uint8_t *luma = dst, *chroma = dst + (uint64_t)pitch * height;
    for (int y = 0; y < src->height; ++y)
        memcpy(luma + (uint64_t)y * pitch, src->data[0] + (int64_t)y * src->linesize[0],
               (size_t)src->width);
    for (int y = 0; y < src->height / 2; ++y)
        memcpy(chroma + (uint64_t)y * pitch, src->data[1] + (int64_t)y * src->linesize[1],
               (size_t)src->width);
    for (uint32_t y = (uint32_t)src->height; y < height; ++y)
        memcpy(luma + (uint64_t)y * pitch,
               src->data[0] + (int64_t)(src->height - 1) * src->linesize[0], (size_t)src->width);
    for (uint32_t y = (uint32_t)src->height / 2; y < height / 2; ++y)
        memcpy(chroma + (uint64_t)y * pitch,
               src->data[1] + (int64_t)(src->height / 2 - 1) * src->linesize[1],
               (size_t)src->width);
    return 1;
}

/* The picture info written after the picture: valid, timestamps, attached data and the crop that
 * takes the aligned frame back to the picture (HEVC or AVC layout). */
static void write_picture_info(uint8_t *info, int hevc, const AVFrame *frame, uint32_t pitch,
                               uint32_t height)
{
    const uint64_t attached = (uint64_t)(uintptr_t)frame->opaque, pts = (uint64_t)frame->pts,
                   dts = (uint64_t)frame->pkt_dts;
    const uint32_t crop_right = pitch - (uint32_t)frame->width,
                   crop_bottom = height - (uint32_t)frame->height;
    if (hevc) {
        HevcPictureInfo *p = (HevcPictureInfo *)info;
        memset(p, 0, sizeof(*p));
        p->this_size = sizeof(*p);
        p->is_valid = 1;
        p->pts_data = pts;
        p->dts_data = dts;
        p->attached_data = attached;
        p->frame_crop_right_offset = crop_right;
        p->frame_crop_bottom_offset = crop_bottom;
    } else {
        AvcPictureInfo *p = (AvcPictureInfo *)info;
        memset(p, 0, sizeof(*p));
        p->this_size = sizeof(*p);
        p->is_valid = 1;
        p->pts_data = pts;
        p->dts_data = dts;
        p->attached_data = attached;
        p->frame_crop_right_offset = crop_right;
        p->frame_crop_bottom_offset = crop_bottom;
    }
}

/* One decoded frame (converted to NV12 when needed) into the game's buffer, output info and the
 * picture info after the picture; the frame is freed. The format and byte pitch are written only in
 * the newer (larger) output info. */
static int32_t deliver(Decoder *d, AVFrame *frame, FrameBuffer *fb, OutputInfo *out)
{
    if (frame->format != AV_PIX_FMT_NV12) {
        AVFrame *nv12 = to_nv12(d, frame);
        av_frame_free(&frame);
        if (!nv12)
            return ERR_API_FAIL;
        frame = nv12;
    }
    const int hevc = d->codec_type == CODEC_HEVC;
    const uint64_t info_size = hevc ? HEVC_INFO_SIZE : sizeof(AvcPictureInfo);
    if (fb->frame_buffer_size < info_size ||
        !copy_nv12((uint8_t *)fb->frame_buffer, fb->frame_buffer_size - info_size, frame)) {
        av_frame_free(&frame);
        return ERR_MEMORY_SIZE;
    }
    fb->is_accepted = 1;
    const uint32_t width = align_up((uint32_t)frame->width, 16),
                   pitch = align_up((uint32_t)frame->width, 64),
                   height = align_up((uint32_t)frame->height, 16);
    out->is_valid = 1;
    out->is_error_frame = 0;
    out->picture_count = 1;
    out->codec_type = d->codec_type;
    out->frame_width = width;
    out->frame_pitch = pitch;
    out->frame_height = height;
    out->frame_buffer = fb->frame_buffer;
    out->frame_buffer_size = (uint64_t)pitch * height * 3 / 2;
    if (out->this_size == sizeof(OutputInfo)) {
        out->frame_format = 0;
        out->frame_pitch_in_bytes = pitch;
    }
    write_picture_info((uint8_t *)out->frame_buffer + out->frame_buffer_size, hevc, frame, pitch,
                       height);
    av_frame_free(&frame);
    return 0;
}

/* sceVideodec2QueryComputeMemoryInfo: shadPS4's minimum size, no memory of its own. */
static ORBIS_ABI int32_t vdec2_query_compute(ComputeMemoryInfo *info)
{
    if (!info)
        return ERR_ARGUMENT_POINTER;
    if (info->this_size != sizeof(*info))
        return ERR_STRUCT_SIZE;
    info->cpu_gpu_memory = NULL;
    info->cpu_gpu_memory_size = MINIMUM_MEMORY_SIZE;
    return 0;
}
/* sceVideodec2AllocateComputeQueue: checks the configuration; the queue is the start of the game's
 * memory (the real library returns a pointer inside cpu_gpu_memory). */
static ORBIS_ABI int32_t vdec2_allocate_queue(const ComputeConfigInfo *cfg,
                                              const ComputeMemoryInfo *mem, void **queue)
{
    if (!cfg || !mem || !queue)
        return ERR_ARGUMENT_POINTER;
    if (cfg->this_size != sizeof(*cfg) || mem->this_size != sizeof(*mem))
        return ERR_STRUCT_SIZE;
    if (cfg->reserved0 || cfg->reserved1)
        return ERR_CONFIG_INFO;
    if (cfg->compute_pipe_id > 4)
        return ERR_COMPUTE_PIPE_ID;
    if (cfg->compute_queue_id > 7)
        return ERR_COMPUTE_QUEUE_ID;
    if (!mem->cpu_gpu_memory)
        return ERR_MEMORY_POINTER;
    *queue = mem->cpu_gpu_memory;
    return 0;
}
/* sceVideodec2ReleaseComputeQueue. */
static ORBIS_ABI int32_t vdec2_release_queue(void *queue)
{
    (void)queue;
    return 0;
}

/* sceVideodec2Query(Hevc)DecoderMemoryInfo: shadPS4's estimates (frames of the maximum size, 1080p
 * or 2160p by level when not given). */
static ORBIS_ABI int32_t vdec2_query_decoder(const ConfigInfo *cfg, MemoryInfo *mem)
{
    if (!cfg || !mem)
        return ERR_ARGUMENT_POINTER;
    if (cfg->this_size != sizeof(*cfg) || mem->this_size != sizeof(*mem))
        return ERR_STRUCT_SIZE;
    if (cfg->codec_type != CODEC_AVC && cfg->codec_type != CODEC_HEVC)
        return ERR_CODEC_TYPE;
    if (cfg->decode_pipeline_depth == 0 || cfg->decode_pipeline_depth > 8)
        return ERR_PIPELINE_DEPTH;
    if (cfg->cpu_thread_priority != -1 && (uint32_t)(cfg->cpu_thread_priority - 0x100) >= 0x200)
        return ERR_THREAD_PRIORITY;
    int32_t width = cfg->max_frame_width, height = cfg->max_frame_height;
    if (width <= 0 || height <= 0) {
        width = cfg->max_level >= 150 ? 3840 : 1920;
        height = cfg->max_level >= 150 ? 2160 : 1080;
    }
    const uint64_t frame =
        (uint64_t)align_up((uint32_t)width, 64) * align_up((uint32_t)height, 16) * 3 / 2;
    mem->cpu_memory = mem->gpu_memory = mem->cpu_gpu_memory = NULL;
    mem->cpu_memory_size = mem->gpu_memory_size = mem->cpu_gpu_memory_size = MINIMUM_MEMORY_SIZE;
    mem->max_frame_buffer_size = frame ? ((frame + 255) & ~255ull) + 0x4000 : MINIMUM_MEMORY_SIZE;
    mem->frame_buffer_alignment = 0x100;
    return 0;
}

/* sceVideodec2Create(Hevc)Decoder: an H.264 or HEVC decoder that carries each access unit's attached
 * data to its picture. */
static ORBIS_ABI int32_t vdec2_create(const ConfigInfo *cfg, const MemoryInfo *mem, Decoder **out)
{
    if (!cfg || !mem || !out)
        return ERR_ARGUMENT_POINTER;
    if (cfg->this_size != sizeof(*cfg) || mem->this_size != sizeof(*mem))
        return ERR_STRUCT_SIZE;
    if (cfg->codec_type != CODEC_AVC && cfg->codec_type != CODEC_HEVC)
        return ERR_CODEC_TYPE;
    const AVCodec *codec =
        avcodec_find_decoder(cfg->codec_type == CODEC_HEVC ? AV_CODEC_ID_HEVC : AV_CODEC_ID_H264);
    Decoder *d = calloc(1, sizeof(*d));
    if (!codec || !d) {
        free(d);
        return ERR_API_FAIL;
    }
    d->codec_type = cfg->codec_type;
    d->codec = avcodec_alloc_context3(codec);
    if (d->codec) {
        d->codec->width = cfg->max_frame_width;
        d->codec->height = cfg->max_frame_height;
        d->codec->flags |= AV_CODEC_FLAG_COPY_OPAQUE;
    }
    if (!d->codec || avcodec_open2(d->codec, codec, NULL) < 0) {
        avcodec_free_context(&d->codec);
        free(d);
        printf("Videodec2: could not open the %s decoder\n",
               cfg->codec_type == CODEC_HEVC ? "HEVC" : "H.264");
        return ERR_API_FAIL;
    }
    printf("Videodec2: %s decoder created (max %dx%d, %d reference frames)\n",
           cfg->codec_type == CODEC_HEVC ? "HEVC" : "H.264", cfg->max_frame_width,
           cfg->max_frame_height, cfg->max_dpb_frame_count);
    *out = d;
    return 0;
}

/* sceVideodec2DeleteDecoder. */
static ORBIS_ABI int32_t vdec2_delete(Decoder *d)
{
    if (!d)
        return ERR_DECODER_INSTANCE;
    clear_queue(d);
    avcodec_free_context(&d->codec);
    if (d->sws)
        sws_freeContext(d->sws);
    free(d);
    return 0;
}

/* orbisport (2026-11-13, diagnostic): ORBIS_VDEC2_TRACE=1 logs the decoder's traffic (every 60th
 * decode and every flush / reset), to see how a movie ends. */
/* ORBIS_VDEC2_TRACE=1 (read once). */
static int trace_on(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("ORBIS_VDEC2_TRACE");
        on = e && e[0] == '1';
    }
    return on;
}
/* Decodes, frames out, flushes and flushes that gave a frame. */
static unsigned long long n_decode, n_out, n_flush, n_flush_out;

/* One trace line: the call, its result, and the counts. */
static void trace(const char *what, int32_t ret, const OutputInfo *out, const InputData *in)
{
    if (!trace_on())
        return;
    printf("Videodec2 %s: ret 0x%x valid %d | decodes %llu, frames out %llu, flushes %llu (%llu "
           "with a frame)",
           what, (unsigned)ret, out ? out->is_valid : -1, n_decode, n_out, n_flush, n_flush_out);
    if (in)
        printf(", au %llu bytes pts %llu", (unsigned long long)in->au_size,
               (unsigned long long)in->pts_data);
    printf("\n");
    fflush(stdout);
}
/* Sends one access unit (after a flush the decoder is reset first; when the decoder is full its
 * frames are queued first) and delivers the oldest decoded frame, if any. */
static ORBIS_ABI int32_t vdec2_decode_impl(Decoder *d, const InputData *in, FrameBuffer *fb,
                                           OutputInfo *out)
{
    if (!d)
        return ERR_DECODER_INSTANCE;
    if (!in || !fb || !out)
        return ERR_ARGUMENT_POINTER;
    if (in->this_size != sizeof(*in) || fb->this_size != sizeof(*fb))
        return ERR_STRUCT_SIZE;
    fb->is_accepted = 0;
    out->is_valid = 0;
    out->picture_count = 0;
    if (!in->au_data)
        return ERR_ACCESS_UNIT_POINTER;
    if (!in->au_size)
        return ERR_ACCESS_UNIT_SIZE;
    AVPacket *packet = av_packet_alloc();
    if (!packet)
        return ERR_API_FAIL;
    packet->data = (uint8_t *)in->au_data;
    packet->size = (int)in->au_size;
    packet->pts = (int64_t)in->pts_data;
    packet->dts = (int64_t)in->dts_data;
    packet->opaque = (void *)(uintptr_t)in->attached_data;
    int ret = avcodec_send_packet(d->codec, packet);
    if (ret == AVERROR_EOF) {
        avcodec_flush_buffers(d->codec);
        ret = avcodec_send_packet(d->codec, packet);
    }
    if (ret == AVERROR(EAGAIN)) {
        drain(d);
        ret = avcodec_send_packet(d->codec, packet);
    }
    av_packet_free(&packet);
    if (ret < 0)
        return ERR_API_FAIL;
    drain(d);
    AVFrame *frame = pop(d);
    return frame ? deliver(d, frame, fb, out) : 0;
}

/* sceVideodec2Decode: vdec2_decode_impl, counted and traced (failures and every 60th). */
static ORBIS_ABI int32_t vdec2_decode(Decoder *d, const InputData *in, FrameBuffer *fb,
                                      OutputInfo *out)
{
    const int32_t r = vdec2_decode_impl(d, in, fb, out);
    ++n_decode;
    if (r == 0 && out && out->is_valid)
        ++n_out;
    if (r != 0 || n_decode % 60 == 1)
        trace("decode", r, out, in);
    return r;
}
/* sceVideodec2Flush: one remaining frame per call (the decoder drained once the queue is empty). */
static ORBIS_ABI int32_t vdec2_flush(Decoder *d, FrameBuffer *fb, OutputInfo *out)
{
    if (!d)
        return ERR_DECODER_INSTANCE;
    if (!fb || !out)
        return ERR_ARGUMENT_POINTER;
    if (fb->this_size != sizeof(*fb) || (out->this_size | 8) != sizeof(*out))
        return ERR_STRUCT_SIZE;
    fb->is_accepted = 0;
    out->is_valid = 0;
    out->picture_count = 0;
    if (!d->count) {
        avcodec_send_packet(d->codec, NULL);
        drain(d);
    }
    AVFrame *frame = pop(d);
    const int32_t r = frame ? deliver(d, frame, fb, out) : 0;
    ++n_flush;
    if (r == 0 && out->is_valid) {
        ++n_flush_out;
        ++n_out;
    }
    trace("flush", r, out, NULL);
    return r;
}

/* sceVideodec2Reset: drops queued and buffered frames. */
static ORBIS_ABI int32_t vdec2_reset(Decoder *d)
{
    if (!d)
        return ERR_DECODER_INSTANCE;
    trace("reset", 0, NULL, NULL);
    clear_queue(d);
    avcodec_flush_buffers(d->codec);
    return 0;
}

/* sceVideodec2Get(Avc)PictureInfo: the picture info after the picture into `first` (its size first);
 * two pictures (interlaced) are never produced here: an error. */
static ORBIS_ABI int32_t vdec2_picture_info(const OutputInfo *out, void *first, void *second)
{
    (void)second;
    if (!out)
        return ERR_ARGUMENT_POINTER;
    if ((out->this_size | 8) != sizeof(*out))
        return ERR_STRUCT_SIZE;
    if (!out->picture_count)
        return 0;
    if (out->picture_count > 1)
        return ERR_API_FAIL;
    if (first) {
        uint64_t size;
        memcpy(&size, first, 8);
        const uint8_t *info = (const uint8_t *)out->frame_buffer + out->frame_buffer_size;
        if (size > 8)
            memcpy((uint8_t *)first + 8, info + 8, (size_t)(size - 8));
    }
    return 0;
}
/* sceVideodec2GetHevcPictureInfo. */
static ORBIS_ABI int32_t vdec2_hevc_picture_info(const OutputInfo *out, void *info)
{
    return vdec2_picture_info(out, info, NULL);
}

/* sceVideodec2MapDirectMemory: accepted when the memory is given. */
static ORBIS_ABI int32_t vdec2_map_direct_memory(Decoder *d, const DirectMemoryInfo *mem)
{
    if (!d)
        return ERR_DECODER_INSTANCE;
    if (!mem)
        return ERR_ARGUMENT_POINTER;
    if (mem->this_size != sizeof(*mem))
        return ERR_STRUCT_SIZE;
    if (!mem->memory_addr || !mem->memory_size)
        return ERR_MEMORY_SIZE;
    return 0;
}

ORBIS_EXPORT("sceVideodec2QueryComputeMemoryInfo", libSceVideodec2, vdec2_query_compute,
             implemented)
ORBIS_EXPORT("sceVideodec2AllocateComputeQueue", libSceVideodec2, vdec2_allocate_queue, implemented)
ORBIS_EXPORT("sceVideodec2ReleaseComputeQueue", libSceVideodec2, vdec2_release_queue, implemented)
ORBIS_EXPORT("sceVideodec2QueryDecoderMemoryInfo", libSceVideodec2, vdec2_query_decoder,
             implemented)
ORBIS_EXPORT("sceVideodec2QueryHevcDecoderMemoryInfo", libSceVideodec2, vdec2_query_decoder,
             implemented)
ORBIS_EXPORT("sceVideodec2CreateDecoder", libSceVideodec2, vdec2_create, implemented)
ORBIS_EXPORT("sceVideodec2CreateHevcDecoder", libSceVideodec2, vdec2_create, implemented)
ORBIS_EXPORT("sceVideodec2DeleteDecoder", libSceVideodec2, vdec2_delete, implemented)
ORBIS_EXPORT("sceVideodec2Decode", libSceVideodec2, vdec2_decode, implemented)
ORBIS_EXPORT("sceVideodec2Flush", libSceVideodec2, vdec2_flush, implemented)
ORBIS_EXPORT("sceVideodec2Reset", libSceVideodec2, vdec2_reset, implemented)
ORBIS_EXPORT("sceVideodec2GetPictureInfo", libSceVideodec2, vdec2_picture_info, implemented)
ORBIS_EXPORT("sceVideodec2GetAvcPictureInfo", libSceVideodec2, vdec2_picture_info, implemented)
ORBIS_EXPORT("sceVideodec2GetHevcPictureInfo", libSceVideodec2, vdec2_hevc_picture_info,
             implemented)
ORBIS_EXPORT("sceVideodec2MapDirectMemory", libSceVideodec2, vdec2_map_direct_memory, implemented)
