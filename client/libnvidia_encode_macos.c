/*
 * libnvidia_encode_macos.c — Universal macOS (arm64 + x86_64) NVIDIA NVENC
 * hardware video encoder library (libnvidia-encode.dylib).
 *
 * Bridges standard NvEncodeAPI session, preset, buffer, picture-encode, and
 * bitstream-readback calls across libcuda.dylib -> nv-vm nvidia-vkd -> guest
 * libnvidia-encode.so.1 (9th-Gen Blackwell NVENC).
 */
#include "nv_cuda_proto.h"
#include "../include/ffnvcodec/nvEncodeAPI.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NVENC_EXPORT __attribute__((visibility("default")))

typedef int (*pfn_pro_nvenc_ver)(uint32_t *out_ver, int *out_nvenc_status);
typedef int (*pfn_pro_query_caps)(uint32_t optix_abi_probe, size_t optix_table_sz,
                                  struct nv_cu_pro_caps_resp *out);
typedef int (*pfn_cma_alloc)(size_t bytes, void **out_va, uint64_t *out_host_id);
typedef int (*pfn_cma_free)(void *va);
typedef int (*pfn_enc_open)(const struct nv_cu_video_enc_open_req *req,
                            struct nv_cu_video_enc_open_resp *resp);
typedef int (*pfn_enc_frame)(const struct nv_cu_video_enc_frame_req *req,
                             const void *inline_in, uint32_t inline_in_len,
                             struct nv_cu_video_enc_frame_resp *resp,
                             void *inline_out, uint32_t inline_out_cap);
typedef int (*pfn_enc_close)(uint64_t enc_id);

static pthread_mutex_t    g_nvenc_mtx = PTHREAD_MUTEX_INITIALIZER;
static void              *g_cuda_dl = NULL;
static pfn_pro_nvenc_ver  g_nvenc_ver = NULL;
static pfn_pro_query_caps g_query_caps = NULL;
static pfn_cma_alloc      g_cma_alloc = NULL;
static pfn_cma_free       g_cma_free = NULL;
static pfn_enc_open       g_enc_open = NULL;
static pfn_enc_frame      g_enc_frame = NULL;
static pfn_enc_close      g_enc_close = NULL;

static bool resolve_bridge_locked(void) {
    if (g_nvenc_ver && g_query_caps && g_enc_open && g_enc_frame && g_enc_close) return true;

    void *src = RTLD_DEFAULT;
    g_nvenc_ver  = (pfn_pro_nvenc_ver)dlsym(src, "nvgpu_cuda_pro_nvenc_max_version");
    g_query_caps = (pfn_pro_query_caps)dlsym(src, "nvgpu_cuda_pro_query_caps");
    g_cma_alloc  = (pfn_cma_alloc)dlsym(src, "nvgpu_cuda_video_cma_alloc");
    g_cma_free   = (pfn_cma_free)dlsym(src, "nvgpu_cuda_video_cma_free");
    g_enc_open   = (pfn_enc_open)dlsym(src, "nvgpu_cuda_video_enc_open");
    g_enc_frame  = (pfn_enc_frame)dlsym(src, "nvgpu_cuda_video_enc_frame");
    g_enc_close  = (pfn_enc_close)dlsym(src, "nvgpu_cuda_video_enc_close");
    if (g_nvenc_ver && g_query_caps && g_enc_open && g_enc_frame && g_enc_close) return true;

    const char *env_p = getenv("NVGPU_LIBCUDA_PATH");
    if (env_p && env_p[0]) g_cuda_dl = dlopen(env_p, RTLD_NOW | RTLD_LOCAL);
    if (!g_cuda_dl) {
        Dl_info dli;
        if (dladdr((const void *)&resolve_bridge_locked, &dli) && dli.dli_fname) {
            char dir[PATH_MAX];
            snprintf(dir, sizeof(dir), "%s", dli.dli_fname);
            char *slash = strrchr(dir, '/');
            if (slash) {
                *slash = '\0';
                char cand[PATH_MAX];
                snprintf(cand, sizeof(cand), "%s/libcuda.dylib", dir);
                g_cuda_dl = dlopen(cand, RTLD_NOW | RTLD_LOCAL);
            }
        }
    }
    if (!g_cuda_dl) {
        static const char *const k_cands[] = {
            "@loader_path/libcuda.dylib",
            "/Library/Application Support/NVGPU/lib/libcuda.dylib",
            "/usr/local/lib/libcuda.dylib",
            "libcuda.dylib",
        };
        for (size_t i = 0; i < sizeof(k_cands) / sizeof(k_cands[0]) && !g_cuda_dl; i++) {
            g_cuda_dl = dlopen(k_cands[i], RTLD_NOW | RTLD_LOCAL);
        }
    }
    if (!g_cuda_dl) return false;
    g_nvenc_ver  = (pfn_pro_nvenc_ver)dlsym(g_cuda_dl, "nvgpu_cuda_pro_nvenc_max_version");
    g_query_caps = (pfn_pro_query_caps)dlsym(g_cuda_dl, "nvgpu_cuda_pro_query_caps");
    g_cma_alloc  = (pfn_cma_alloc)dlsym(g_cuda_dl, "nvgpu_cuda_video_cma_alloc");
    g_cma_free   = (pfn_cma_free)dlsym(g_cuda_dl, "nvgpu_cuda_video_cma_free");
    g_enc_open   = (pfn_enc_open)dlsym(g_cuda_dl, "nvgpu_cuda_video_enc_open");
    g_enc_frame  = (pfn_enc_frame)dlsym(g_cuda_dl, "nvgpu_cuda_video_enc_frame");
    g_enc_close  = (pfn_enc_close)dlsym(g_cuda_dl, "nvgpu_cuda_video_enc_close");
    return (g_nvenc_ver != NULL && g_query_caps != NULL && g_enc_open != NULL);
}

static bool guid_eq(GUID a, GUID b) {
    return memcmp(&a, &b, sizeof(GUID)) == 0;
}

typedef struct {
    uint32_t             width;
    uint32_t             height;
    uint32_t             pitch;
    NV_ENC_BUFFER_FORMAT fmt;
    uint8_t             *data;
    size_t               alloc_bytes;
} mac_nvenc_inbuf_t;

typedef struct {
    uint8_t             *data;
    uint32_t             cap;
    uint32_t             size;
    uint32_t             is_key;
    uint64_t             pts;
} mac_nvenc_bsbuf_t;

typedef struct {
    uint32_t             magic;
    pthread_mutex_t      mtx;
    uint64_t             enc_id;
    uint32_t             codec;
    uint32_t             pix_fmt;
    uint32_t             width;
    uint32_t             height;
    uint8_t              seq_hdr[NV_VIDEO_MAX_SEQ_HDR];
    uint32_t             seq_hdr_len;
    void                *cma_va;
    uint64_t             cma_host_id;
    size_t               cma_in_cap;
    size_t               cma_out_cap;
    char                 last_err[128];
} mac_nvenc_ctx_t;

#define MAC_NVENC_MAGIC 0x4E564543U

static mac_nvenc_ctx_t *as_ctx(void *encoder) {
    mac_nvenc_ctx_t *c = (mac_nvenc_ctx_t *)encoder;
    return (c && c->magic == MAC_NVENC_MAGIC) ? c : NULL;
}

static NVENCSTATUS NVENCAPI mac_nvEncOpenEncodeSessionEx(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS *params,
                                                         void **encoder) {
    if (!params || !encoder) return NV_ENC_ERR_INVALID_PTR;
    *encoder = NULL;
    pthread_mutex_lock(&g_nvenc_mtx);
    bool ok = resolve_bridge_locked();
    pthread_mutex_unlock(&g_nvenc_mtx);
    if (!ok) return NV_ENC_ERR_NO_ENCODE_DEVICE;

    mac_nvenc_ctx_t *c = (mac_nvenc_ctx_t *)calloc(1, sizeof(*c));
    if (!c) return NV_ENC_ERR_OUT_OF_MEMORY;
    c->magic = MAC_NVENC_MAGIC;
    pthread_mutex_init(&c->mtx, NULL);
    snprintf(c->last_err, sizeof(c->last_err), "OK");
    *encoder = c;
    return NV_ENC_SUCCESS;
}

static NVENCSTATUS NVENCAPI mac_nvEncOpenEncodeSession(void *device, uint32_t deviceType, void **encoder) {
    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS ex;
    memset(&ex, 0, sizeof(ex));
    ex.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    ex.device = device;
    ex.deviceType = (NV_ENC_DEVICE_TYPE)deviceType;
    ex.apiVersion = NVENCAPI_VERSION;
    return mac_nvEncOpenEncodeSessionEx(&ex, encoder);
}

static NVENCSTATUS NVENCAPI mac_nvEncGetEncodeGUIDCount(void *encoder, uint32_t *count) {
    if (!as_ctx(encoder) || !count) return NV_ENC_ERR_INVALID_PTR;
    *count = 3;
    return NV_ENC_SUCCESS;
}

static NVENCSTATUS NVENCAPI mac_nvEncGetEncodeGUIDs(void *encoder, GUID *guids,
                                                    uint32_t arraySize, uint32_t *count) {
    if (!as_ctx(encoder) || !guids || !count) return NV_ENC_ERR_INVALID_PTR;
    const GUID kGuids[3] = { NV_ENC_CODEC_H264_GUID, NV_ENC_CODEC_HEVC_GUID, NV_ENC_CODEC_AV1_GUID };
    uint32_t n = arraySize < 3 ? arraySize : 3;
    memcpy(guids, kGuids, n * sizeof(GUID));
    *count = n;
    return NV_ENC_SUCCESS;
}

static NVENCSTATUS NVENCAPI mac_nvEncGetInputFormatCount(void *encoder, GUID encodeGUID, uint32_t *count) {
    (void)encodeGUID;
    if (!as_ctx(encoder) || !count) return NV_ENC_ERR_INVALID_PTR;
    *count = 2;
    return NV_ENC_SUCCESS;
}

static NVENCSTATUS NVENCAPI mac_nvEncGetInputFormats(void *encoder, GUID encodeGUID,
                                                     NV_ENC_BUFFER_FORMAT *formats,
                                                     uint32_t arraySize, uint32_t *count) {
    (void)encodeGUID;
    if (!as_ctx(encoder) || !formats || !count) return NV_ENC_ERR_INVALID_PTR;
    const NV_ENC_BUFFER_FORMAT kFmts[2] = { NV_ENC_BUFFER_FORMAT_NV12, NV_ENC_BUFFER_FORMAT_YUV420_10BIT };
    uint32_t n = arraySize < 2 ? arraySize : 2;
    memcpy(formats, kFmts, n * sizeof(NV_ENC_BUFFER_FORMAT));
    *count = n;
    return NV_ENC_SUCCESS;
}

static NVENCSTATUS NVENCAPI mac_nvEncGetEncodePresetCount(void *encoder, GUID encodeGUID, uint32_t *count) {
    (void)encodeGUID;
    if (!as_ctx(encoder) || !count) return NV_ENC_ERR_INVALID_PTR;
    *count = 7;
    return NV_ENC_SUCCESS;
}

static NVENCSTATUS NVENCAPI mac_nvEncGetEncodePresetGUIDs(void *encoder, GUID encodeGUID,
                                                          GUID *guids, uint32_t arraySize,
                                                          uint32_t *count) {
    (void)encodeGUID;
    if (!as_ctx(encoder) || !guids || !count) return NV_ENC_ERR_INVALID_PTR;
    const GUID kPresets[7] = {
        NV_ENC_PRESET_P1_GUID, NV_ENC_PRESET_P2_GUID, NV_ENC_PRESET_P3_GUID,
        NV_ENC_PRESET_P4_GUID, NV_ENC_PRESET_P5_GUID, NV_ENC_PRESET_P6_GUID,
        NV_ENC_PRESET_P7_GUID
    };
    uint32_t n = arraySize < 7 ? arraySize : 7;
    memcpy(guids, kPresets, n * sizeof(GUID));
    *count = n;
    return NV_ENC_SUCCESS;
}

static NVENCSTATUS NVENCAPI mac_nvEncGetEncodePresetConfigEx(void *encoder, GUID encodeGUID,
                                                             GUID presetGUID,
                                                             NV_ENC_TUNING_INFO tuningInfo,
                                                             NV_ENC_PRESET_CONFIG *presetConfig) {
    (void)encodeGUID; (void)presetGUID; (void)tuningInfo;
    if (!as_ctx(encoder) || !presetConfig) return NV_ENC_ERR_INVALID_PTR;
    memset(&presetConfig->presetCfg, 0, sizeof(presetConfig->presetCfg));
    presetConfig->presetCfg.version = NV_ENC_CONFIG_VER;
    presetConfig->presetCfg.gopLength = 60;
    presetConfig->presetCfg.frameIntervalP = 1;
    presetConfig->presetCfg.rcParams.rateControlMode = NV_ENC_PARAMS_RC_VBR;
    presetConfig->presetCfg.rcParams.averageBitRate = 8000000U;
    presetConfig->presetCfg.rcParams.maxBitRate = 12000000U;
    return NV_ENC_SUCCESS;
}

static NVENCSTATUS NVENCAPI mac_nvEncGetEncodePresetConfig(void *encoder, GUID encodeGUID,
                                                           GUID presetGUID,
                                                           NV_ENC_PRESET_CONFIG *presetConfig) {
    return mac_nvEncGetEncodePresetConfigEx(encoder, encodeGUID, presetGUID,
                                            NV_ENC_TUNING_INFO_HIGH_QUALITY, presetConfig);
}

static NVENCSTATUS NVENCAPI mac_nvEncGetEncodeCaps(void *encoder, GUID encodeGUID,
                                                   NV_ENC_CAPS_PARAM *capsParam, int *capsVal) {
    if (!as_ctx(encoder) || !capsParam || !capsVal) return NV_ENC_ERR_INVALID_PTR;
    bool is_hevc = guid_eq(encodeGUID, NV_ENC_CODEC_HEVC_GUID);
    switch (capsParam->capsToQuery) {
    case NV_ENC_CAPS_WIDTH_MAX:
    case NV_ENC_CAPS_HEIGHT_MAX:       *capsVal = is_hevc ? 8192 : 4096; break;
    case NV_ENC_CAPS_WIDTH_MIN:
    case NV_ENC_CAPS_HEIGHT_MIN:       *capsVal = 64; break;
    case NV_ENC_CAPS_NUM_MAX_BFRAMES:  *capsVal = 4; break;
    case NV_ENC_CAPS_SUPPORT_10BIT_ENCODE: *capsVal = is_hevc ? 1 : 0; break;
    case NV_ENC_CAPS_SUPPORT_CABAC:    *capsVal = 1; break;
    default:                           *capsVal = 0; break;
    }
    return NV_ENC_SUCCESS;
}

static NVENCSTATUS NVENCAPI mac_nvEncInitializeEncoder(void *encoder,
                                                       NV_ENC_INITIALIZE_PARAMS *createEncodeParams) {
    mac_nvenc_ctx_t *c = as_ctx(encoder);
    if (!c || !createEncodeParams) return NV_ENC_ERR_INVALID_PTR;

    pthread_mutex_lock(&c->mtx);
    if (c->enc_id) {
        g_enc_close(c->enc_id);
        c->enc_id = 0;
    }

    struct nv_cu_video_enc_open_req req;
    memset(&req, 0, sizeof(req));
    if (guid_eq(createEncodeParams->encodeGUID, NV_ENC_CODEC_HEVC_GUID)) {
        req.codec = NV_VIDEO_CODEC_HEVC;
    } else if (guid_eq(createEncodeParams->encodeGUID, NV_ENC_CODEC_AV1_GUID)) {
        req.codec = NV_VIDEO_CODEC_AV1;
    } else {
        req.codec = NV_VIDEO_CODEC_H264;
    }
    req.width = createEncodeParams->encodeWidth;
    req.height = createEncodeParams->encodeHeight;
    req.fps_num = createEncodeParams->frameRateNum ? createEncodeParams->frameRateNum : 30U;
    req.fps_den = createEncodeParams->frameRateDen ? createEncodeParams->frameRateDen : 1U;
    req.preset = 4;
    if (guid_eq(createEncodeParams->presetGUID, NV_ENC_PRESET_P1_GUID)) req.preset = 1;
    else if (guid_eq(createEncodeParams->presetGUID, NV_ENC_PRESET_P2_GUID)) req.preset = 2;
    else if (guid_eq(createEncodeParams->presetGUID, NV_ENC_PRESET_P3_GUID)) req.preset = 3;
    else if (guid_eq(createEncodeParams->presetGUID, NV_ENC_PRESET_P5_GUID)) req.preset = 5;
    else if (guid_eq(createEncodeParams->presetGUID, NV_ENC_PRESET_P6_GUID)) req.preset = 6;
    else if (guid_eq(createEncodeParams->presetGUID, NV_ENC_PRESET_P7_GUID)) req.preset = 7;

    req.tuning = (createEncodeParams->tuningInfo == NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY) ? 2U :
                 (createEncodeParams->tuningInfo == NV_ENC_TUNING_INFO_LOW_LATENCY)       ? 1U : 0U;
    req.entropy_cabac = 1;

    if (createEncodeParams->encodeConfig) {
        const NV_ENC_CONFIG *cfg = createEncodeParams->encodeConfig;
        req.gop_len = (cfg->gopLength == NVENC_INFINITE_GOPLENGTH) ? 0U : cfg->gopLength;
        req.max_b_frames = (cfg->frameIntervalP > 1) ? (uint32_t)(cfg->frameIntervalP - 1) : 0U;
        if (cfg->rcParams.rateControlMode == NV_ENC_PARAMS_RC_CONSTQP) {
            req.rc_mode = NV_VIDEO_RC_CONSTQP;
            req.qp = cfg->rcParams.constQP.qpInterP ? cfg->rcParams.constQP.qpInterP : 24U;
        } else if (cfg->rcParams.rateControlMode == NV_ENC_PARAMS_RC_CBR) {
            req.rc_mode = NV_VIDEO_RC_CBR;
            req.bitrate = cfg->rcParams.averageBitRate;
            req.vbv_size = cfg->rcParams.vbvBufferSize;
        } else {
            req.rc_mode = NV_VIDEO_RC_VBR;
            req.bitrate = cfg->rcParams.averageBitRate;
            req.max_bitrate = cfg->rcParams.maxBitRate;
            req.vbv_size = cfg->rcParams.vbvBufferSize;
        }
        if (req.codec == NV_VIDEO_CODEC_HEVC &&
            (guid_eq(cfg->profileGUID, NV_ENC_HEVC_PROFILE_MAIN10_GUID) ||
             cfg->encodeCodecConfig.hevcConfig.inputBitDepth == NV_ENC_BIT_DEPTH_10)) {
            req.pix_fmt = NV_VIDEO_PIXFMT_P010;
            req.profile = 2;
        }
    }

    struct nv_cu_video_enc_open_resp resp;
    int cr = g_enc_open(&req, &resp);
    if (cr != 0 || !resp.enc_id) {
        NVENCSTATUS st = (resp.nvenc_status != 0) ? (NVENCSTATUS)resp.nvenc_status : NV_ENC_ERR_GENERIC;
        snprintf(c->last_err, sizeof(c->last_err), "nvEncInitializeEncoder RPC failed (cu=%d nvenc=%d)", cr, st);
        pthread_mutex_unlock(&c->mtx);
        return st;
    }

    c->enc_id = resp.enc_id;
    c->codec = req.codec;
    c->pix_fmt = req.pix_fmt;
    c->width = req.width;
    c->height = req.height;
    c->seq_hdr_len = resp.seq_hdr_len;
    if (resp.seq_hdr_len > 0 && resp.seq_hdr_len <= sizeof(c->seq_hdr)) {
        memcpy(c->seq_hdr, resp.seq_hdr, resp.seq_hdr_len);
    }

    if (g_cma_alloc && !c->cma_va) {
        size_t bpp = (req.pix_fmt == NV_VIDEO_PIXFMT_P010) ? 2U : 1U;
        c->cma_in_cap = ((size_t)c->width * bpp + 64U) * ((size_t)c->height * 3U / 2U + 16U);
        c->cma_out_cap = 4U << 20;
        if (g_cma_alloc(c->cma_in_cap + c->cma_out_cap, &c->cma_va, &c->cma_host_id) != 0) {
            c->cma_va = NULL;
            c->cma_host_id = 0;
        }
    }
    pthread_mutex_unlock(&c->mtx);
    return NV_ENC_SUCCESS;
}

static NVENCSTATUS NVENCAPI mac_nvEncCreateInputBuffer(void *encoder,
                                                       NV_ENC_CREATE_INPUT_BUFFER *createInputBufferParams) {
    mac_nvenc_ctx_t *c = as_ctx(encoder);
    if (!c || !createInputBufferParams) return NV_ENC_ERR_INVALID_PTR;
    uint32_t w = createInputBufferParams->width ? createInputBufferParams->width : c->width;
    uint32_t h = createInputBufferParams->height ? createInputBufferParams->height : c->height;
    uint32_t bpp = (createInputBufferParams->bufferFmt == NV_ENC_BUFFER_FORMAT_YUV420_10BIT) ? 2U : 1U;
    uint32_t pitch = ((w * bpp) + 63U) & ~63U;
    size_t bytes = (size_t)pitch * (h + (h + 1U) / 2U);

    mac_nvenc_inbuf_t *ib = (mac_nvenc_inbuf_t *)calloc(1, sizeof(*ib));
    if (!ib) return NV_ENC_ERR_OUT_OF_MEMORY;
    ib->data = (uint8_t *)calloc(1, bytes);
    if (!ib->data) {
        free(ib);
        return NV_ENC_ERR_OUT_OF_MEMORY;
    }
    ib->width = w;
    ib->height = h;
    ib->pitch = pitch;
    ib->fmt = createInputBufferParams->bufferFmt;
    ib->alloc_bytes = bytes;
    createInputBufferParams->inputBuffer = ib;
    return NV_ENC_SUCCESS;
}

static NVENCSTATUS NVENCAPI mac_nvEncDestroyInputBuffer(void *encoder, NV_ENC_INPUT_PTR inputBuffer) {
    if (!as_ctx(encoder) || !inputBuffer) return NV_ENC_ERR_INVALID_PTR;
    mac_nvenc_inbuf_t *ib = (mac_nvenc_inbuf_t *)inputBuffer;
    free(ib->data);
    free(ib);
    return NV_ENC_SUCCESS;
}

static NVENCSTATUS NVENCAPI mac_nvEncLockInputBuffer(void *encoder,
                                                     NV_ENC_LOCK_INPUT_BUFFER *lockInputBufferParams) {
    if (!as_ctx(encoder) || !lockInputBufferParams || !lockInputBufferParams->inputBuffer)
        return NV_ENC_ERR_INVALID_PTR;
    mac_nvenc_inbuf_t *ib = (mac_nvenc_inbuf_t *)lockInputBufferParams->inputBuffer;
    lockInputBufferParams->bufferDataPtr = ib->data;
    lockInputBufferParams->pitch = ib->pitch;
    return NV_ENC_SUCCESS;
}

static NVENCSTATUS NVENCAPI mac_nvEncUnlockInputBuffer(void *encoder, NV_ENC_INPUT_PTR inputBuffer) {
    if (!as_ctx(encoder) || !inputBuffer) return NV_ENC_ERR_INVALID_PTR;
    return NV_ENC_SUCCESS;
}

static NVENCSTATUS NVENCAPI mac_nvEncCreateBitstreamBuffer(void *encoder,
                                                           NV_ENC_CREATE_BITSTREAM_BUFFER *params) {
    if (!as_ctx(encoder) || !params) return NV_ENC_ERR_INVALID_PTR;
    mac_nvenc_bsbuf_t *bb = (mac_nvenc_bsbuf_t *)calloc(1, sizeof(*bb));
    if (!bb) return NV_ENC_ERR_OUT_OF_MEMORY;
    bb->cap = 4U << 20;
    bb->data = (uint8_t *)malloc(bb->cap);
    if (!bb->data) {
        free(bb);
        return NV_ENC_ERR_OUT_OF_MEMORY;
    }
    params->bitstreamBuffer = bb;
    return NV_ENC_SUCCESS;
}

static NVENCSTATUS NVENCAPI mac_nvEncDestroyBitstreamBuffer(void *encoder, NV_ENC_OUTPUT_PTR bsBuffer) {
    if (!as_ctx(encoder) || !bsBuffer) return NV_ENC_ERR_INVALID_PTR;
    mac_nvenc_bsbuf_t *bb = (mac_nvenc_bsbuf_t *)bsBuffer;
    free(bb->data);
    free(bb);
    return NV_ENC_SUCCESS;
}

static NVENCSTATUS NVENCAPI mac_nvEncEncodePicture(void *encoder, NV_ENC_PIC_PARAMS *encodePicParams) {
    mac_nvenc_ctx_t *c = as_ctx(encoder);
    if (!c || !encodePicParams) return NV_ENC_ERR_INVALID_PTR;
    pthread_mutex_lock(&c->mtx);
    if (!c->enc_id) {
        pthread_mutex_unlock(&c->mtx);
        return NV_ENC_ERR_ENCODER_NOT_INITIALIZED;
    }

    bool is_eos = (encodePicParams->encodePicFlags & NV_ENC_PIC_FLAG_EOS) != 0;
    struct nv_cu_video_enc_frame_req req;
    memset(&req, 0, sizeof(req));
    req.enc_id = c->enc_id;
    req.pts = encodePicParams->inputTimeStamp;
    req.duration = encodePicParams->inputDuration;
    if (is_eos) req.enc_flags |= NV_VIDEO_ENC_FLAG_EOS;
    if (encodePicParams->encodePicFlags & NV_ENC_PIC_FLAG_FORCEIDR) req.enc_flags |= NV_VIDEO_ENC_FLAG_FORCE_IDR;

    mac_nvenc_inbuf_t *ib = (mac_nvenc_inbuf_t *)encodePicParams->inputBuffer;
    mac_nvenc_bsbuf_t *bb = (mac_nvenc_bsbuf_t *)encodePicParams->outputBitstream;
    if (!is_eos && (!ib || !bb)) {
        pthread_mutex_unlock(&c->mtx);
        return NV_ENC_ERR_INVALID_PTR;
    }

    const void *inline_in = NULL;
    uint32_t inline_in_len = 0;
    if (!is_eos) {
        size_t y_bytes = (size_t)ib->pitch * ib->height;
        req.in_y_pitch = ib->pitch;
        req.in_uv_pitch = ib->pitch;
        req.in_cma_off = 0;
        req.in_uv_off = y_bytes;
        if (c->cma_va && ib->alloc_bytes <= c->cma_in_cap) {
            memcpy(c->cma_va, ib->data, ib->alloc_bytes);
            req.cma_host_id = c->cma_host_id;
            req.out_cma_off = c->cma_in_cap;
            req.out_cma_cap = (uint32_t)c->cma_out_cap;
        } else {
            inline_in = ib->data;
            inline_in_len = (uint32_t)ib->alloc_bytes;
            req.in_total_bytes = inline_in_len;
            req.out_cma_cap = bb->cap;
        }
    }

    struct nv_cu_video_enc_frame_resp resp;
    int cr = g_enc_frame(&req, inline_in, inline_in_len, &resp,
                         (!req.cma_host_id && bb) ? bb->data : NULL,
                         (!req.cma_host_id && bb) ? bb->cap : 0);
    if (cr != 0 && resp.nvenc_status == 0) {
        pthread_mutex_unlock(&c->mtx);
        return NV_ENC_ERR_GENERIC;
    }
    if (resp.need_more_input) {
        pthread_mutex_unlock(&c->mtx);
        return NV_ENC_ERR_NEED_MORE_INPUT;
    }
    if (resp.nvenc_status != NV_ENC_SUCCESS) {
        pthread_mutex_unlock(&c->mtx);
        return (NVENCSTATUS)resp.nvenc_status;
    }
    if (bb && !is_eos) {
        if (req.cma_host_id && resp.bitstream_len <= bb->cap) {
            memcpy(bb->data, (const uint8_t *)c->cma_va + req.out_cma_off, resp.bitstream_len);
        }
        bb->size = resp.bitstream_len;
        bb->is_key = resp.is_keyframe;
        bb->pts = resp.pts;
    }
    pthread_mutex_unlock(&c->mtx);
    return NV_ENC_SUCCESS;
}

static NVENCSTATUS NVENCAPI mac_nvEncLockBitstream(void *encoder,
                                                   NV_ENC_LOCK_BITSTREAM *lockBitstreamBufferParams) {
    if (!as_ctx(encoder) || !lockBitstreamBufferParams || !lockBitstreamBufferParams->outputBitstream)
        return NV_ENC_ERR_INVALID_PTR;
    mac_nvenc_bsbuf_t *bb = (mac_nvenc_bsbuf_t *)lockBitstreamBufferParams->outputBitstream;
    lockBitstreamBufferParams->bitstreamBufferPtr = bb->data;
    lockBitstreamBufferParams->bitstreamSizeInBytes = bb->size;
    lockBitstreamBufferParams->pictureType = bb->is_key ? NV_ENC_PIC_TYPE_IDR : NV_ENC_PIC_TYPE_P;
    lockBitstreamBufferParams->outputTimeStamp = bb->pts;
    return NV_ENC_SUCCESS;
}

static NVENCSTATUS NVENCAPI mac_nvEncUnlockBitstream(void *encoder, NV_ENC_OUTPUT_PTR bitstreamBuffer) {
    if (!as_ctx(encoder) || !bitstreamBuffer) return NV_ENC_ERR_INVALID_PTR;
    return NV_ENC_SUCCESS;
}

static NVENCSTATUS NVENCAPI mac_nvEncGetSequenceParams(void *encoder,
                                                       NV_ENC_SEQUENCE_PARAM_PAYLOAD * payload) {
    mac_nvenc_ctx_t *c = as_ctx(encoder);
    if (!c || !payload || !payload->spsppsBuffer || !payload->outSPSPPSPayloadSize)
        return NV_ENC_ERR_INVALID_PTR;
    if (payload->inBufferSize < c->seq_hdr_len) return NV_ENC_ERR_INVALID_PARAM;
    memcpy(payload->spsppsBuffer, c->seq_hdr, c->seq_hdr_len);
    *payload->outSPSPPSPayloadSize = c->seq_hdr_len;
    return NV_ENC_SUCCESS;
}

static NVENCSTATUS NVENCAPI mac_nvEncDestroyEncoder(void *encoder) {
    mac_nvenc_ctx_t *c = as_ctx(encoder);
    if (!c) return NV_ENC_ERR_INVALID_PTR;
    pthread_mutex_lock(&c->mtx);
    if (c->enc_id && g_enc_close) {
        g_enc_close(c->enc_id);
        c->enc_id = 0;
    }
    if (c->cma_va && g_cma_free) {
        g_cma_free(c->cma_va);
        c->cma_va = NULL;
    }
    c->magic = 0;
    pthread_mutex_unlock(&c->mtx);
    pthread_mutex_destroy(&c->mtx);
    free(c);
    return NV_ENC_SUCCESS;
}

static const char *NVENCAPI mac_nvEncGetLastErrorString(void *encoder) {
    mac_nvenc_ctx_t *c = as_ctx(encoder);
    return c ? c->last_err : "NVGPU macOS NVENC bridge";
}

static NVENCSTATUS NVENCAPI nvenc_stub_unimplemented(void) {
    return NV_ENC_ERR_UNIMPLEMENTED;
}

NVENC_EXPORT int nvgpuNvencGetGuestCapabilities(uint32_t *out_present, uint32_t *out_max_version) {
    if (out_present) *out_present = 0;
    if (out_max_version) *out_max_version = 0;
    pthread_mutex_lock(&g_nvenc_mtx);
    bool ok = resolve_bridge_locked();
    pfn_pro_query_caps qfn = g_query_caps;
    pthread_mutex_unlock(&g_nvenc_mtx);
    if (!ok || !qfn) return -1;

    struct nv_cu_pro_caps_resp resp;
    memset(&resp, 0, sizeof(resp));
    int cr = qfn(0, 0, &resp);
    if (cr != 0) return -cr;
    if (out_present) *out_present = (resp.flags & NV_PRO_CAP_NVENC) ? 1U : 0U;
    if (out_max_version) *out_max_version = resp.nvenc_max_version;
    return 0;
}

NVENC_EXPORT NVENCSTATUS NVENCAPI NvEncodeAPIGetMaxSupportedVersion(uint32_t *version) {
    if (!version) return NV_ENC_ERR_INVALID_PTR;
    *version = 0;
    pthread_mutex_lock(&g_nvenc_mtx);
    bool ok = resolve_bridge_locked();
    pfn_pro_nvenc_ver fn = g_nvenc_ver;
    pthread_mutex_unlock(&g_nvenc_mtx);
    if (!ok || !fn) return NV_ENC_ERR_NO_ENCODE_DEVICE;

    uint32_t ver = 0;
    int nv_st = NV_ENC_ERR_NO_ENCODE_DEVICE;
    int cr = fn(&ver, &nv_st);
    if (cr == 0 && nv_st == NV_ENC_SUCCESS) {
        *version = ver;
        return NV_ENC_SUCCESS;
    }
    return (nv_st != 0) ? (NVENCSTATUS)nv_st : NV_ENC_ERR_NO_ENCODE_DEVICE;
}

NVENC_EXPORT NVENCSTATUS NVENCAPI NvEncodeAPICreateInstance(NV_ENCODE_API_FUNCTION_LIST *fl) {
    if (!fl) return NV_ENC_ERR_INVALID_PTR;
    if (fl->version == 0) return NV_ENC_ERR_INVALID_VERSION;

    uint32_t present = 0, max_ver = 0;
    if (nvgpuNvencGetGuestCapabilities(&present, &max_ver) != 0 || !present) {
        return NV_ENC_ERR_NO_ENCODE_DEVICE;
    }

    void **slots = (void **)&fl->nvEncOpenEncodeSession;
    size_t count = (offsetof(NV_ENCODE_API_FUNCTION_LIST, reserved2) -
                    offsetof(NV_ENCODE_API_FUNCTION_LIST, nvEncOpenEncodeSession)) / sizeof(void *);
    for (size_t i = 0; i < count; i++) {
        slots[i] = (void *)&nvenc_stub_unimplemented;
    }

    fl->nvEncOpenEncodeSession        = &mac_nvEncOpenEncodeSession;
    fl->nvEncOpenEncodeSessionEx      = &mac_nvEncOpenEncodeSessionEx;
    fl->nvEncGetEncodeGUIDCount       = &mac_nvEncGetEncodeGUIDCount;
    fl->nvEncGetEncodeGUIDs           = &mac_nvEncGetEncodeGUIDs;
    fl->nvEncGetInputFormatCount      = &mac_nvEncGetInputFormatCount;
    fl->nvEncGetInputFormats          = &mac_nvEncGetInputFormats;
    fl->nvEncGetEncodeCaps            = &mac_nvEncGetEncodeCaps;
    fl->nvEncGetEncodePresetCount     = &mac_nvEncGetEncodePresetCount;
    fl->nvEncGetEncodePresetGUIDs     = &mac_nvEncGetEncodePresetGUIDs;
    fl->nvEncGetEncodePresetConfig    = &mac_nvEncGetEncodePresetConfig;
    fl->nvEncGetEncodePresetConfigEx  = &mac_nvEncGetEncodePresetConfigEx;
    fl->nvEncInitializeEncoder        = &mac_nvEncInitializeEncoder;
    fl->nvEncCreateInputBuffer        = &mac_nvEncCreateInputBuffer;
    fl->nvEncDestroyInputBuffer       = &mac_nvEncDestroyInputBuffer;
    fl->nvEncLockInputBuffer          = &mac_nvEncLockInputBuffer;
    fl->nvEncUnlockInputBuffer        = &mac_nvEncUnlockInputBuffer;
    fl->nvEncCreateBitstreamBuffer    = &mac_nvEncCreateBitstreamBuffer;
    fl->nvEncDestroyBitstreamBuffer   = &mac_nvEncDestroyBitstreamBuffer;
    fl->nvEncEncodePicture            = &mac_nvEncEncodePicture;
    fl->nvEncLockBitstream            = &mac_nvEncLockBitstream;
    fl->nvEncUnlockBitstream          = &mac_nvEncUnlockBitstream;
    fl->nvEncGetSequenceParams        = &mac_nvEncGetSequenceParams;
    fl->nvEncDestroyEncoder           = &mac_nvEncDestroyEncoder;
    fl->nvEncGetLastErrorString       = &mac_nvEncGetLastErrorString;
    return NV_ENC_SUCCESS;
}
