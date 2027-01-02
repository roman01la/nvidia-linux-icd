/*
 * video_vkd.c — Guest ARM64 Linux Hardware NVENC & NVDEC/CUVID session engine
 * inside nvidia-vkd.
 *
 * Drives unmodified NVIDIA 620.85.02 libnvidia-encode.so.1 (9th-Gen Blackwell NVENC)
 * and libnvcuvid.so.1 (6th-Gen Blackwell NVDEC) over zero-copy CMA shared memory
 * (or inline channel/big_buf fallback), serving both:
 *   - Universal macOS libnvgpu_videotoolbox.dylib (H.264 & HEVC 8-bit/10-bit VideoToolbox)
 *   - Universal macOS libnvidia-encode.dylib & libnvcuvid.dylib
 */
#define _GNU_SOURCE
#include "video_vkd.h"
#include "cuda_vkd.h"
#include "nv_cuda_proto.h"

#include "../include/ffnvcodec/dynlink_cuda.h"
#include "../include/ffnvcodec/nvEncodeAPI.h"
#include "../include/ffnvcodec/dynlink_cuviddec.h"
#include "../include/ffnvcodec/dynlink_nvcuvid.h"

#ifndef CUDA_ERROR_INVALID_VALUE
#define CUDA_ERROR_INVALID_VALUE   1
#endif
#ifndef CUDA_ERROR_OUT_OF_MEMORY
#define CUDA_ERROR_OUT_OF_MEMORY   2
#endif
#ifndef CUDA_ERROR_INVALID_CONTEXT
#define CUDA_ERROR_INVALID_CONTEXT 201
#endif
#ifndef CUDA_ERROR_INVALID_HANDLE
#define CUDA_ERROR_INVALID_HANDLE  400
#endif
#ifndef CUDA_ERROR_NOT_SUPPORTED
#define CUDA_ERROR_NOT_SUPPORTED   801
#endif
#ifndef CUDA_ERROR_UNKNOWN
#define CUDA_ERROR_UNKNOWN         999
#endif

#include <dlfcn.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Dynamic library function tables ---- */
typedef NVENCSTATUS (NVENCAPI *pfn_NvEncodeAPIGetMaxSupportedVersion_t)(uint32_t *version);
typedef NVENCSTATUS (NVENCAPI *pfn_NvEncodeAPICreateInstance_t)(NV_ENCODE_API_FUNCTION_LIST *fnList);

typedef CUresult (CUDAAPI *pfn_cuInit_t)(unsigned int);
typedef CUresult (CUDAAPI *pfn_cuDeviceGet_t)(CUdevice *, int);
typedef CUresult (CUDAAPI *pfn_cuDevicePrimaryCtxRetain_t)(CUcontext *, CUdevice);
typedef CUresult (CUDAAPI *pfn_cuDevicePrimaryCtxRelease_t)(CUdevice);
typedef CUresult (CUDAAPI *pfn_cuCtxPushCurrent_t)(CUcontext);
typedef CUresult (CUDAAPI *pfn_cuCtxPopCurrent_t)(CUcontext *);
typedef CUresult (CUDAAPI *pfn_cuMemAllocPitch_t)(CUdeviceptr *, size_t *, size_t, size_t, unsigned int);
typedef CUresult (CUDAAPI *pfn_cuMemFree_t)(CUdeviceptr);
typedef CUresult (CUDAAPI *pfn_cuMemcpy2D_t)(const CUDA_MEMCPY2D *);
typedef CUresult (CUDAAPI *pfn_cuStreamSynchronize_t)(CUstream);

static pthread_mutex_t g_vid_mtx = PTHREAD_MUTEX_INITIALIZER;

static struct {
    bool inited;
    void *lib_cuda;
    void *lib_nvenc;
    void *lib_cuvid;

    pfn_cuInit_t                    cuInit;
    pfn_cuDeviceGet_t               cuDeviceGet;
    pfn_cuDevicePrimaryCtxRetain_t  cuDevicePrimaryCtxRetain;
    pfn_cuDevicePrimaryCtxRelease_t cuDevicePrimaryCtxRelease;
    pfn_cuCtxPushCurrent_t          cuCtxPushCurrent;
    pfn_cuCtxPopCurrent_t           cuCtxPopCurrent;
    pfn_cuMemAllocPitch_t           cuMemAllocPitch;
    pfn_cuMemFree_t                 cuMemFree;
    pfn_cuMemcpy2D_t                cuMemcpy2D;
    pfn_cuStreamSynchronize_t       cuStreamSynchronize;

    pfn_NvEncodeAPIGetMaxSupportedVersion_t NvEncodeAPIGetMaxSupportedVersion;
    pfn_NvEncodeAPICreateInstance_t         NvEncodeAPICreateInstance;

    tcuvidGetDecoderCaps           *cuvidGetDecoderCaps;
    tcuvidCreateVideoParser        *cuvidCreateVideoParser;
    tcuvidParseVideoData           *cuvidParseVideoData;
    tcuvidDestroyVideoParser       *cuvidDestroyVideoParser;
    tcuvidCreateDecoder            *cuvidCreateDecoder;
    tcuvidReconfigureDecoder       *cuvidReconfigureDecoder;
    tcuvidDestroyDecoder           *cuvidDestroyDecoder;
    tcuvidDecodePicture            *cuvidDecodePicture;
    tcuvidMapVideoFrame64          *cuvidMapVideoFrame64;
    tcuvidUnmapVideoFrame64        *cuvidUnmapVideoFrame64;

    CUdevice                        primary_dev;
    CUcontext                       primary_ctx;
    bool                            has_primary_ctx;
} g_vlib;

static bool vid_ensure_libs_locked(bool need_enc, bool need_dec) {
    if (!g_vlib.inited) {
        g_vlib.inited = true;

        g_vlib.lib_cuda = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
        if (!g_vlib.lib_cuda) g_vlib.lib_cuda = dlopen("libcuda.so", RTLD_NOW | RTLD_GLOBAL);
        if (g_vlib.lib_cuda) {
            g_vlib.cuInit = (pfn_cuInit_t)dlsym(g_vlib.lib_cuda, "cuInit");
            g_vlib.cuDeviceGet = (pfn_cuDeviceGet_t)dlsym(g_vlib.lib_cuda, "cuDeviceGet");
            g_vlib.cuDevicePrimaryCtxRetain =
                (pfn_cuDevicePrimaryCtxRetain_t)dlsym(g_vlib.lib_cuda, "cuDevicePrimaryCtxRetain");
            g_vlib.cuDevicePrimaryCtxRelease =
                (pfn_cuDevicePrimaryCtxRelease_t)dlsym(g_vlib.lib_cuda, "cuDevicePrimaryCtxRelease_v2");
            if (!g_vlib.cuDevicePrimaryCtxRelease)
                g_vlib.cuDevicePrimaryCtxRelease =
                    (pfn_cuDevicePrimaryCtxRelease_t)dlsym(g_vlib.lib_cuda, "cuDevicePrimaryCtxRelease");
            g_vlib.cuCtxPushCurrent =
                (pfn_cuCtxPushCurrent_t)dlsym(g_vlib.lib_cuda, "cuCtxPushCurrent_v2");
            g_vlib.cuCtxPopCurrent =
                (pfn_cuCtxPopCurrent_t)dlsym(g_vlib.lib_cuda, "cuCtxPopCurrent_v2");
            g_vlib.cuMemAllocPitch =
                (pfn_cuMemAllocPitch_t)dlsym(g_vlib.lib_cuda, "cuMemAllocPitch_v2");
            g_vlib.cuMemFree =
                (pfn_cuMemFree_t)dlsym(g_vlib.lib_cuda, "cuMemFree_v2");
            g_vlib.cuMemcpy2D =
                (pfn_cuMemcpy2D_t)dlsym(g_vlib.lib_cuda, "cuMemcpy2D_v2");
            g_vlib.cuStreamSynchronize =
                (pfn_cuStreamSynchronize_t)dlsym(g_vlib.lib_cuda, "cuStreamSynchronize");
        }

        g_vlib.lib_nvenc = dlopen("libnvidia-encode.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!g_vlib.lib_nvenc) g_vlib.lib_nvenc = dlopen("libnvidia-encode.so", RTLD_NOW | RTLD_LOCAL);
        if (g_vlib.lib_nvenc) {
            g_vlib.NvEncodeAPIGetMaxSupportedVersion =
                (pfn_NvEncodeAPIGetMaxSupportedVersion_t)dlsym(g_vlib.lib_nvenc, "NvEncodeAPIGetMaxSupportedVersion");
            g_vlib.NvEncodeAPICreateInstance =
                (pfn_NvEncodeAPICreateInstance_t)dlsym(g_vlib.lib_nvenc, "NvEncodeAPICreateInstance");
        }

        g_vlib.lib_cuvid = dlopen("libnvcuvid.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!g_vlib.lib_cuvid) g_vlib.lib_cuvid = dlopen("libnvcuvid.so", RTLD_NOW | RTLD_LOCAL);
        if (g_vlib.lib_cuvid) {
            g_vlib.cuvidGetDecoderCaps =
                (tcuvidGetDecoderCaps *)dlsym(g_vlib.lib_cuvid, "cuvidGetDecoderCaps");
            g_vlib.cuvidCreateVideoParser =
                (tcuvidCreateVideoParser *)dlsym(g_vlib.lib_cuvid, "cuvidCreateVideoParser");
            g_vlib.cuvidParseVideoData =
                (tcuvidParseVideoData *)dlsym(g_vlib.lib_cuvid, "cuvidParseVideoData");
            g_vlib.cuvidDestroyVideoParser =
                (tcuvidDestroyVideoParser *)dlsym(g_vlib.lib_cuvid, "cuvidDestroyVideoParser");
            g_vlib.cuvidCreateDecoder =
                (tcuvidCreateDecoder *)dlsym(g_vlib.lib_cuvid, "cuvidCreateDecoder");
            g_vlib.cuvidReconfigureDecoder =
                (tcuvidReconfigureDecoder *)dlsym(g_vlib.lib_cuvid, "cuvidReconfigureDecoder");
            g_vlib.cuvidDestroyDecoder =
                (tcuvidDestroyDecoder *)dlsym(g_vlib.lib_cuvid, "cuvidDestroyDecoder");
            g_vlib.cuvidDecodePicture =
                (tcuvidDecodePicture *)dlsym(g_vlib.lib_cuvid, "cuvidDecodePicture");
            g_vlib.cuvidMapVideoFrame64 =
                (tcuvidMapVideoFrame64 *)dlsym(g_vlib.lib_cuvid, "cuvidMapVideoFrame64");
            g_vlib.cuvidUnmapVideoFrame64 =
                (tcuvidUnmapVideoFrame64 *)dlsym(g_vlib.lib_cuvid, "cuvidUnmapVideoFrame64");
        }
    }

    if (!g_vlib.cuInit || !g_vlib.cuDeviceGet || !g_vlib.cuDevicePrimaryCtxRetain ||
        !g_vlib.cuCtxPushCurrent || !g_vlib.cuCtxPopCurrent ||
        !g_vlib.cuMemAllocPitch || !g_vlib.cuMemFree || !g_vlib.cuMemcpy2D) {
        return false;
    }

    if (!g_vlib.has_primary_ctx) {
        if (g_vlib.cuInit(0) != CUDA_SUCCESS) return false;
        if (g_vlib.cuDeviceGet(&g_vlib.primary_dev, 0) != CUDA_SUCCESS) return false;
        if (g_vlib.cuDevicePrimaryCtxRetain(&g_vlib.primary_ctx, g_vlib.primary_dev) != CUDA_SUCCESS ||
            !g_vlib.primary_ctx) {
            return false;
        }
        CUcontext popped = NULL;
        (void)g_vlib.cuCtxPopCurrent(&popped);
        g_vlib.has_primary_ctx = true;
    }

    if (need_enc && !g_vlib.NvEncodeAPICreateInstance) return false;
    if (need_dec && (!g_vlib.cuvidCreateVideoParser || !g_vlib.cuvidCreateDecoder ||
                     !g_vlib.cuvidDecodePicture || !g_vlib.cuvidMapVideoFrame64)) {
        return false;
    }
    return true;
}

static bool vid_push_ctx(CUcontext ctx) {
    CUcontext use = ctx ? ctx : g_vlib.primary_ctx;
    return use && g_vlib.cuCtxPushCurrent(use) == CUDA_SUCCESS;
}

static void vid_pop_ctx(void) {
    CUcontext dummy = NULL;
    if (g_vlib.cuCtxPopCurrent) (void)g_vlib.cuCtxPopCurrent(&dummy);
}

static void vid_finish_u64(struct nv_bridge_chan_hdr *ch, uint8_t *pay_buf,
                           int32_t cu_res, uint64_t r0, uint64_t r1) {
    struct nv_cu_u64_resp resp;
    memset(&resp, 0, sizeof(resp));
    resp.hdr.cu_result = cu_res;
    resp.r0 = r0;
    resp.r1 = r1;
    nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
}

/* ============================================================================
 * Hardware NVENC Session Table & Implementation
 * ============================================================================ */
#define VID_MAX_ENC_SESSIONS 16

typedef struct {
    bool                          in_use;
    uint64_t                      enc_id;
    uint64_t                      owner_session;
    pthread_mutex_t               mtx;
    CUcontext                     cu_ctx;
    void                         *encoder;
    NV_ENCODE_API_FUNCTION_LIST   fn;
    uint32_t                      codec;
    uint32_t                      pix_fmt;
    uint32_t                      width;
    uint32_t                      height;
    uint32_t                      aligned_h;
    uint32_t                      row_bytes;
    NV_ENC_BUFFER_FORMAT          nv_fmt;
    CUdeviceptr                   dev_in_ptr;
    size_t                        dev_in_pitch;
    NV_ENC_REGISTERED_PTR         reg_res;
    NV_ENC_OUTPUT_PTR             bitstream_buf;
    uint32_t                      frame_idx;
} vid_enc_sess_t;

static vid_enc_sess_t g_enc_sessions[VID_MAX_ENC_SESSIONS];
static uint64_t       g_next_enc_id = 1;

static void enc_destroy_locked(vid_enc_sess_t *s) {
    if (!s->in_use) return;
    bool pushed = vid_push_ctx(s->cu_ctx);
    if (s->encoder) {
        if (s->reg_res && s->fn.nvEncUnregisterResource) {
            (void)s->fn.nvEncUnregisterResource(s->encoder, s->reg_res);
            s->reg_res = NULL;
        }
        if (s->bitstream_buf && s->fn.nvEncDestroyBitstreamBuffer) {
            (void)s->fn.nvEncDestroyBitstreamBuffer(s->encoder, s->bitstream_buf);
            s->bitstream_buf = NULL;
        }
        if (s->fn.nvEncDestroyEncoder) {
            (void)s->fn.nvEncDestroyEncoder(s->encoder);
        }
        s->encoder = NULL;
    }
    if (s->dev_in_ptr && g_vlib.cuMemFree) {
        (void)g_vlib.cuMemFree(s->dev_in_ptr);
        s->dev_in_ptr = 0;
    }
    if (pushed) vid_pop_ctx();
    s->in_use = false;
}

static vid_enc_sess_t *enc_find_and_lock(uint64_t enc_id) {
    pthread_mutex_lock(&g_vid_mtx);
    for (int i = 0; i < VID_MAX_ENC_SESSIONS; i++) {
        if (g_enc_sessions[i].in_use && g_enc_sessions[i].enc_id == enc_id) {
            vid_enc_sess_t *s = &g_enc_sessions[i];
            pthread_mutex_lock(&s->mtx);
            pthread_mutex_unlock(&g_vid_mtx);
            if (!s->in_use || s->enc_id != enc_id) {
                pthread_mutex_unlock(&s->mtx);
                return NULL;
            }
            return s;
        }
    }
    pthread_mutex_unlock(&g_vid_mtx);
    return NULL;
}

static GUID pick_preset_guid(uint32_t preset) {
    switch (preset) {
    case 1:  return NV_ENC_PRESET_P1_GUID;
    case 2:  return NV_ENC_PRESET_P2_GUID;
    case 3:  return NV_ENC_PRESET_P3_GUID;
    case 5:  return NV_ENC_PRESET_P5_GUID;
    case 6:  return NV_ENC_PRESET_P6_GUID;
    case 7:  return NV_ENC_PRESET_P7_GUID;
    case 4:
    default: return NV_ENC_PRESET_P4_GUID;
    }
}

static NV_ENC_TUNING_INFO pick_tuning_info(uint32_t tuning) {
    switch (tuning) {
    case 1:  return NV_ENC_TUNING_INFO_LOW_LATENCY;
    case 2:  return NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY;
    case 0:
    default: return NV_ENC_TUNING_INFO_HIGH_QUALITY;
    }
}

static void handle_enc_open(uint64_t session_id,
                            struct nv_bridge_chan_hdr *ch,
                            uint8_t *pay_buf,
                            const uint8_t *req_buf,
                            uint32_t req_len) {
    struct nv_cu_video_enc_open_resp resp;
    memset(&resp, 0, sizeof(resp));
    if (req_len < sizeof(struct nv_cu_video_enc_open_req)) {
        resp.hdr.cu_result = CUDA_ERROR_INVALID_VALUE;
        resp.nvenc_status = NV_ENC_ERR_INVALID_PARAM;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    struct nv_cu_video_enc_open_req req;
    memcpy(&req, req_buf, sizeof(req));
    if (req.width < 64 || req.height < 64 || req.width > 8192 || req.height > 8192) {
        resp.hdr.cu_result = CUDA_ERROR_INVALID_VALUE;
        resp.nvenc_status = NV_ENC_ERR_INVALID_PARAM;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    pthread_mutex_lock(&g_vid_mtx);
    if (!vid_ensure_libs_locked(true, false)) {
        pthread_mutex_unlock(&g_vid_mtx);
        resp.hdr.cu_result = CUDA_ERROR_NOT_SUPPORTED;
        resp.nvenc_status = NV_ENC_ERR_NO_ENCODE_DEVICE;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    vid_enc_sess_t *s = NULL;
    for (int i = 0; i < VID_MAX_ENC_SESSIONS; i++) {
        if (!g_enc_sessions[i].in_use) {
            s = &g_enc_sessions[i];
            memset(s, 0, sizeof(*s));
            pthread_mutex_init(&s->mtx, NULL);
            s->in_use = true;
            s->enc_id = g_next_enc_id++;
            s->owner_session = session_id;
            s->cu_ctx = g_vlib.primary_ctx;
            break;
        }
    }
    pthread_mutex_unlock(&g_vid_mtx);

    if (!s) {
        resp.hdr.cu_result = CUDA_ERROR_OUT_OF_MEMORY;
        resp.nvenc_status = NV_ENC_ERR_OUT_OF_MEMORY;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    pthread_mutex_lock(&s->mtx);
    if (!vid_push_ctx(s->cu_ctx)) {
        s->in_use = false;
        pthread_mutex_unlock(&s->mtx);
        resp.hdr.cu_result = CUDA_ERROR_INVALID_CONTEXT;
        resp.nvenc_status = NV_ENC_ERR_INVALID_DEVICE;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    s->fn.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    NVENCSTATUS nvst = g_vlib.NvEncodeAPICreateInstance(&s->fn);
    if (nvst != NV_ENC_SUCCESS) goto fail;

    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS open_p;
    memset(&open_p, 0, sizeof(open_p));
    open_p.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    open_p.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
    open_p.device = s->cu_ctx;
    open_p.apiVersion = NVENCAPI_VERSION;
    nvst = s->fn.nvEncOpenEncodeSessionEx(&open_p, &s->encoder);
    if (nvst != NV_ENC_SUCCESS || !s->encoder) goto fail;

    GUID codec_guid = (req.codec == NV_VIDEO_CODEC_HEVC) ? NV_ENC_CODEC_HEVC_GUID :
                      (req.codec == NV_VIDEO_CODEC_AV1)  ? NV_ENC_CODEC_AV1_GUID  :
                                                           NV_ENC_CODEC_H264_GUID;
    GUID preset_guid = pick_preset_guid(req.preset);
    NV_ENC_TUNING_INFO tuning_info = pick_tuning_info(req.tuning);

    NV_ENC_PRESET_CONFIG preset_cfg;
    memset(&preset_cfg, 0, sizeof(preset_cfg));
    preset_cfg.version = NV_ENC_PRESET_CONFIG_VER;
    preset_cfg.presetCfg.version = NV_ENC_CONFIG_VER;
    nvst = s->fn.nvEncGetEncodePresetConfigEx(s->encoder, codec_guid, preset_guid, tuning_info, &preset_cfg);
    if (nvst != NV_ENC_SUCCESS) {
        /* Fallback to P4 Low Latency if requested preset/tuning combo is unsupported */
        preset_guid = NV_ENC_PRESET_P4_GUID;
        tuning_info = NV_ENC_TUNING_INFO_LOW_LATENCY;
        nvst = s->fn.nvEncGetEncodePresetConfigEx(s->encoder, codec_guid, preset_guid, tuning_info, &preset_cfg);
        if (nvst != NV_ENC_SUCCESS) goto fail;
    }

    NV_ENC_CONFIG cfg = preset_cfg.presetCfg;
    cfg.version = NV_ENC_CONFIG_VER;
    cfg.gopLength = (req.gop_len > 0) ? req.gop_len : NVENC_INFINITE_GOPLENGTH;
    cfg.frameIntervalP = 1 + (int32_t)(req.max_b_frames > 4 ? 4 : req.max_b_frames);
    if (req.max_b_frames == 0) {
        /* Guarantee 1-in-1-out zero-reorder synchronous picture emission (for VideoToolbox) */
        cfg.rcParams.enableLookahead = 0;
        cfg.rcParams.lookaheadDepth = 0;
    }

    if (req.rc_mode == NV_VIDEO_RC_CONSTQP || (req.bitrate == 0 && req.qp > 0)) {
        uint32_t qp = (req.qp > 0 && req.qp <= 51) ? req.qp : 24U;
        cfg.rcParams.rateControlMode = NV_ENC_PARAMS_RC_CONSTQP;
        cfg.rcParams.constQP.qpInterP = qp;
        cfg.rcParams.constQP.qpInterB = (qp + 2 <= 51) ? (qp + 2) : 51U;
        cfg.rcParams.constQP.qpIntra  = (qp >= 2) ? (qp - 2) : qp;
    } else if (req.rc_mode == NV_VIDEO_RC_CBR) {
        uint32_t br = req.bitrate ? req.bitrate : 8000000U;
        cfg.rcParams.rateControlMode = NV_ENC_PARAMS_RC_CBR;
        cfg.rcParams.averageBitRate = br;
        cfg.rcParams.maxBitRate = br;
        cfg.rcParams.vbvBufferSize = req.vbv_size;
    } else {
        uint32_t br = req.bitrate ? req.bitrate : 8000000U;
        uint32_t mbr = (req.max_bitrate >= br) ? req.max_bitrate : (br + br / 2U);
        cfg.rcParams.rateControlMode = NV_ENC_PARAMS_RC_VBR;
        cfg.rcParams.averageBitRate = br;
        cfg.rcParams.maxBitRate = mbr;
        cfg.rcParams.vbvBufferSize = req.vbv_size;
    }

    bool is_10bit = (req.pix_fmt == NV_VIDEO_PIXFMT_P010);
    if (req.codec == NV_VIDEO_CODEC_H264) {
        is_10bit = false; /* H.264 NVENC is 8-bit 4:2:0 */
        if (req.profile == 66)      cfg.profileGUID = NV_ENC_H264_PROFILE_BASELINE_GUID;
        else if (req.profile == 77) cfg.profileGUID = NV_ENC_H264_PROFILE_MAIN_GUID;
        else if (req.profile == 100)cfg.profileGUID = NV_ENC_H264_PROFILE_HIGH_GUID;
        else                        cfg.profileGUID = NV_ENC_H264_PROFILE_HIGH_GUID;

        NV_ENC_CONFIG_H264 *h264 = &cfg.encodeCodecConfig.h264Config;
        h264->idrPeriod = cfg.gopLength;
        h264->repeatSPSPPS = 1;
        h264->chromaFormatIDC = 1;
        h264->inputBitDepth = NV_ENC_BIT_DEPTH_8;
        h264->outputBitDepth = NV_ENC_BIT_DEPTH_8;
        if (req.max_b_frames == 0) {
            h264->useBFramesAsRef = NV_ENC_BFRAME_REF_MODE_DISABLED;
        }
        if (req.profile == 66) {
            h264->entropyCodingMode = NV_ENC_H264_ENTROPY_CODING_MODE_CAVLC;
        } else if (req.entropy_cabac == 0) {
            h264->entropyCodingMode = NV_ENC_H264_ENTROPY_CODING_MODE_CAVLC;
        } else {
            h264->entropyCodingMode = NV_ENC_H264_ENTROPY_CODING_MODE_CABAC;
        }
        bool has_color = (req.color_primaries || req.transfer_characteristics || req.matrix_coeffs);
        if (req.full_range || has_color) {
            h264->h264VUIParameters.videoSignalTypePresentFlag = 1;
            h264->h264VUIParameters.videoFormat = 5;
            h264->h264VUIParameters.videoFullRangeFlag = req.full_range ? 1 : 0;
            if (has_color) {
                h264->h264VUIParameters.colourDescriptionPresentFlag = 1;
                h264->h264VUIParameters.colourPrimaries = req.color_primaries ? req.color_primaries : 2;
                h264->h264VUIParameters.transferCharacteristics =
                    req.transfer_characteristics ? req.transfer_characteristics : 2;
                h264->h264VUIParameters.colourMatrix = req.matrix_coeffs ? req.matrix_coeffs : 2;
            }
        }
    } else if (req.codec == NV_VIDEO_CODEC_HEVC) {
        cfg.profileGUID = is_10bit ? NV_ENC_HEVC_PROFILE_MAIN10_GUID : NV_ENC_HEVC_PROFILE_MAIN_GUID;
        NV_ENC_CONFIG_HEVC *hevc = &cfg.encodeCodecConfig.hevcConfig;
        hevc->idrPeriod = cfg.gopLength;
        hevc->repeatSPSPPS = 1;
        hevc->chromaFormatIDC = 1;
        hevc->inputBitDepth  = is_10bit ? NV_ENC_BIT_DEPTH_10 : NV_ENC_BIT_DEPTH_8;
        hevc->outputBitDepth = is_10bit ? NV_ENC_BIT_DEPTH_10 : NV_ENC_BIT_DEPTH_8;
        if (req.max_b_frames == 0) {
            hevc->useBFramesAsRef = NV_ENC_BFRAME_REF_MODE_DISABLED;
        }
        bool has_color = (req.color_primaries || req.transfer_characteristics || req.matrix_coeffs);
        if (req.full_range || has_color) {
            hevc->hevcVUIParameters.videoSignalTypePresentFlag = 1;
            hevc->hevcVUIParameters.videoFormat = 5;
            hevc->hevcVUIParameters.videoFullRangeFlag = req.full_range ? 1 : 0;
            if (has_color) {
                hevc->hevcVUIParameters.colourDescriptionPresentFlag = 1;
                hevc->hevcVUIParameters.colourPrimaries = req.color_primaries ? req.color_primaries : 2;
                hevc->hevcVUIParameters.transferCharacteristics =
                    req.transfer_characteristics ? req.transfer_characteristics : 2;
                hevc->hevcVUIParameters.colourMatrix = req.matrix_coeffs ? req.matrix_coeffs : 2;
            }
        }
    }

    NV_ENC_INITIALIZE_PARAMS init_p;
    memset(&init_p, 0, sizeof(init_p));
    init_p.version = NV_ENC_INITIALIZE_PARAMS_VER;
    init_p.encodeGUID = codec_guid;
    init_p.presetGUID = preset_guid;
    init_p.encodeWidth = req.width;
    init_p.encodeHeight = req.height;
    init_p.darWidth = req.width;
    init_p.darHeight = req.height;
    init_p.frameRateNum = req.fps_num ? req.fps_num : 30U;
    init_p.frameRateDen = req.fps_den ? req.fps_den : 1U;
    init_p.enablePTD = 1;
    init_p.encodeConfig = &cfg;
    init_p.maxEncodeWidth = req.width;
    init_p.maxEncodeHeight = req.height;
    init_p.tuningInfo = tuning_info;

    nvst = s->fn.nvEncInitializeEncoder(s->encoder, &init_p);
    if (nvst != NV_ENC_SUCCESS) goto fail;

    s->codec = req.codec;
    s->pix_fmt = is_10bit ? NV_VIDEO_PIXFMT_P010 : NV_VIDEO_PIXFMT_NV12;
    s->width = req.width;
    s->height = req.height;
    s->aligned_h = (req.height + 1U) & ~1U;
    s->row_bytes = req.width * (is_10bit ? 2U : 1U);
    s->nv_fmt = is_10bit ? NV_ENC_BUFFER_FORMAT_YUV420_10BIT : NV_ENC_BUFFER_FORMAT_NV12;

    /* Allocate reusable GPU NV12/P010 input surface & register with NVENC */
    size_t total_rows = (size_t)s->aligned_h + (size_t)(s->aligned_h / 2U);
    if (g_vlib.cuMemAllocPitch(&s->dev_in_ptr, &s->dev_in_pitch,
                               s->row_bytes, total_rows, 16) != CUDA_SUCCESS) {
        nvst = NV_ENC_ERR_OUT_OF_MEMORY;
        goto fail;
    }

    NV_ENC_REGISTER_RESOURCE reg;
    memset(&reg, 0, sizeof(reg));
    reg.version = NV_ENC_REGISTER_RESOURCE_VER;
    reg.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    reg.width = s->width;
    reg.height = s->height;
    reg.pitch = (uint32_t)s->dev_in_pitch;
    reg.resourceToRegister = (void *)(uintptr_t)s->dev_in_ptr;
    reg.bufferFormat = s->nv_fmt;
    reg.bufferUsage = NV_ENC_INPUT_IMAGE;
    nvst = s->fn.nvEncRegisterResource(s->encoder, &reg);
    if (nvst != NV_ENC_SUCCESS) goto fail;
    s->reg_res = reg.registeredResource;

    NV_ENC_CREATE_BITSTREAM_BUFFER cbb;
    memset(&cbb, 0, sizeof(cbb));
    cbb.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
    nvst = s->fn.nvEncCreateBitstreamBuffer(s->encoder, &cbb);
    if (nvst != NV_ENC_SUCCESS) goto fail;
    s->bitstream_buf = cbb.bitstreamBuffer;

    /* Fetch SPS/PPS (or VPS/SPS/PPS) Annex-B sequence header immediately */
    uint32_t seq_sz = 0;
    NV_ENC_SEQUENCE_PARAM_PAYLOAD spp;
    memset(&spp, 0, sizeof(spp));
    spp.version = NV_ENC_SEQUENCE_PARAM_PAYLOAD_VER;
    spp.inBufferSize = sizeof(resp.seq_hdr);
    spp.spsppsBuffer = resp.seq_hdr;
    spp.outSPSPPSPayloadSize = &seq_sz;
    if (s->fn.nvEncGetSequenceParams(s->encoder, &spp) == NV_ENC_SUCCESS &&
        seq_sz <= sizeof(resp.seq_hdr)) {
        resp.seq_hdr_len = seq_sz;
    }

    vid_pop_ctx();
    resp.hdr.cu_result = CUDA_SUCCESS;
    resp.enc_id = s->enc_id;
    resp.nvenc_status = NV_ENC_SUCCESS;
    pthread_mutex_unlock(&s->mtx);
    nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
    return;

fail:
    vid_pop_ctx();
    enc_destroy_locked(s);
    pthread_mutex_unlock(&s->mtx);
    resp.hdr.cu_result = CUDA_ERROR_UNKNOWN;
    resp.nvenc_status = (nvst != NV_ENC_SUCCESS) ? (int32_t)nvst : NV_ENC_ERR_GENERIC;
    nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
}

static void handle_enc_frame(uint64_t session_id,
                             struct nv_bridge_chan_hdr *ch,
                             uint8_t *pay_buf,
                             uint8_t *big_buf,
                             const uint8_t *req_buf,
                             uint32_t req_len) {
    struct nv_cu_video_enc_frame_resp resp;
    memset(&resp, 0, sizeof(resp));
    if (req_len < sizeof(struct nv_cu_video_enc_frame_req)) {
        resp.hdr.cu_result = CUDA_ERROR_INVALID_VALUE;
        resp.nvenc_status = NV_ENC_ERR_INVALID_PARAM;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    struct nv_cu_video_enc_frame_req req;
    memcpy(&req, req_buf, sizeof(req));

    vid_enc_sess_t *s = enc_find_and_lock(req.enc_id);
    if (!s || s->owner_session != session_id) {
        if (s) pthread_mutex_unlock(&s->mtx);
        resp.hdr.cu_result = CUDA_ERROR_INVALID_HANDLE;
        resp.nvenc_status = NV_ENC_ERR_INVALID_ENCODERDEVICE;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    if (!vid_push_ctx(s->cu_ctx)) {
        pthread_mutex_unlock(&s->mtx);
        resp.hdr.cu_result = CUDA_ERROR_INVALID_CONTEXT;
        resp.nvenc_status = NV_ENC_ERR_INVALID_DEVICE;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    bool is_eos = (req.enc_flags & NV_VIDEO_ENC_FLAG_EOS) != 0;
    uint8_t *cma_base = NULL;
    if (req.cma_host_id != 0) {
        uint64_t min_end = req.out_cma_off + req.out_cma_cap;
        if (!is_eos) {
            uint64_t uv_end = req.in_uv_off + (uint64_t)req.in_uv_pitch * (s->height / 2U);
            if (uv_end > min_end) min_end = uv_end;
        }
        cma_base = (uint8_t *)cuda_vkd_lookup_cma_va(session_id, req.cma_host_id, min_end);
        if (!cma_base) {
            vid_pop_ctx();
            pthread_mutex_unlock(&s->mtx);
            resp.hdr.cu_result = CUDA_ERROR_INVALID_VALUE;
            resp.nvenc_status = NV_ENC_ERR_INVALID_PTR;
            nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
            return;
        }
    }

    NV_ENC_MAP_INPUT_RESOURCE map_res;
    memset(&map_res, 0, sizeof(map_res));
    bool mapped = false;
    NVENCSTATUS nvst = NV_ENC_SUCCESS;

    if (!is_eos) {
        const uint8_t *y_src = NULL;
        const uint8_t *uv_src = NULL;
        uint32_t y_pitch = req.in_y_pitch ? req.in_y_pitch : s->row_bytes;
        uint32_t uv_pitch = req.in_uv_pitch ? req.in_uv_pitch : s->row_bytes;

        if (cma_base) {
            y_src  = cma_base + req.in_cma_off;
            uv_src = cma_base + req.in_uv_off;
        } else {
            uint64_t need_uv = req.in_uv_off + (uint64_t)uv_pitch * (s->height / 2U);
            if (req_len < sizeof(req) + need_uv) {
                vid_pop_ctx();
                pthread_mutex_unlock(&s->mtx);
                resp.hdr.cu_result = CUDA_ERROR_INVALID_VALUE;
                resp.nvenc_status = NV_ENC_ERR_INVALID_PARAM;
                nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
                return;
            }
            const uint8_t *inl = req_buf + sizeof(req);
            y_src  = inl + req.in_cma_off;
            uv_src = inl + req.in_uv_off;
        }

        /* Copy Y plane -> dev_in_ptr */
        CUDA_MEMCPY2D cp_y;
        memset(&cp_y, 0, sizeof(cp_y));
        cp_y.srcMemoryType = CU_MEMORYTYPE_HOST;
        cp_y.srcHost = y_src;
        cp_y.srcPitch = y_pitch;
        cp_y.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        cp_y.dstDevice = s->dev_in_ptr;
        cp_y.dstPitch = s->dev_in_pitch;
        cp_y.WidthInBytes = s->row_bytes;
        cp_y.Height = s->height;
        if (g_vlib.cuMemcpy2D(&cp_y) != CUDA_SUCCESS) {
            nvst = NV_ENC_ERR_GENERIC;
            goto out;
        }

        /* Copy UV plane -> dev_in_ptr + aligned_h * dev_in_pitch */
        CUDA_MEMCPY2D cp_uv;
        memset(&cp_uv, 0, sizeof(cp_uv));
        cp_uv.srcMemoryType = CU_MEMORYTYPE_HOST;
        cp_uv.srcHost = uv_src;
        cp_uv.srcPitch = uv_pitch;
        cp_uv.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        cp_uv.dstDevice = s->dev_in_ptr + (CUdeviceptr)((size_t)s->aligned_h * s->dev_in_pitch);
        cp_uv.dstPitch = s->dev_in_pitch;
        cp_uv.WidthInBytes = s->row_bytes;
        cp_uv.Height = s->height / 2U;
        if (g_vlib.cuMemcpy2D(&cp_uv) != CUDA_SUCCESS) {
            nvst = NV_ENC_ERR_GENERIC;
            goto out;
        }

        map_res.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
        map_res.registeredResource = s->reg_res;
        nvst = s->fn.nvEncMapInputResource(s->encoder, &map_res);
        if (nvst != NV_ENC_SUCCESS) goto out;
        mapped = true;
    }

    NV_ENC_PIC_PARAMS pic;
    memset(&pic, 0, sizeof(pic));
    pic.version = NV_ENC_PIC_PARAMS_VER;
    if (is_eos) {
        pic.encodePicFlags = NV_ENC_PIC_FLAG_EOS;
    } else {
        pic.inputWidth = s->width;
        pic.inputHeight = s->height;
        pic.inputPitch = (uint32_t)s->dev_in_pitch;
        pic.inputBuffer = map_res.mappedResource;
        pic.outputBitstream = s->bitstream_buf;
        pic.bufferFmt = map_res.mappedBufferFmt;
        pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
        pic.frameIdx = s->frame_idx++;
        pic.inputTimeStamp = req.pts;
        pic.inputDuration = req.duration;
        if ((req.enc_flags & NV_VIDEO_ENC_FLAG_FORCE_IDR) || pic.frameIdx == 0) {
            pic.encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR | NV_ENC_PIC_FLAG_OUTPUT_SPSPPS;
        }
    }

    nvst = s->fn.nvEncEncodePicture(s->encoder, &pic);
    if (nvst == NV_ENC_ERR_NEED_MORE_INPUT) {
        resp.hdr.cu_result = CUDA_SUCCESS;
        resp.nvenc_status = nvst;
        resp.need_more_input = 1;
        if (mapped) (void)s->fn.nvEncUnmapInputResource(s->encoder, map_res.mappedResource);
        vid_pop_ctx();
        pthread_mutex_unlock(&s->mtx);
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }
    if (is_eos && nvst == NV_ENC_SUCCESS) {
        resp.hdr.cu_result = CUDA_SUCCESS;
        resp.nvenc_status = NV_ENC_SUCCESS;
        vid_pop_ctx();
        pthread_mutex_unlock(&s->mtx);
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }
    if (nvst != NV_ENC_SUCCESS) goto out;

    NV_ENC_LOCK_BITSTREAM lbs;
    memset(&lbs, 0, sizeof(lbs));
    lbs.version = NV_ENC_LOCK_BITSTREAM_VER;
    lbs.outputBitstream = s->bitstream_buf;
    nvst = s->fn.nvEncLockBitstream(s->encoder, &lbs);
    if (nvst != NV_ENC_SUCCESS) goto out;

    uint32_t bs_len = lbs.bitstreamSizeInBytes;
    bool is_key = (lbs.pictureType == NV_ENC_PIC_TYPE_IDR || lbs.pictureType == NV_ENC_PIC_TYPE_I);
    resp.pts = lbs.outputTimeStamp;
    resp.dts = lbs.outputTimeStamp;
    resp.is_keyframe = is_key ? 1U : 0U;

    if (cma_base) {
        if (bs_len > req.out_cma_cap) {
            (void)s->fn.nvEncUnlockBitstream(s->encoder, s->bitstream_buf);
            nvst = NV_ENC_ERR_OUT_OF_MEMORY;
            goto out;
        }
        memcpy(cma_base + req.out_cma_off, lbs.bitstreamBufferPtr, bs_len);
        (void)s->fn.nvEncUnlockBitstream(s->encoder, s->bitstream_buf);
        if (mapped) {
            (void)s->fn.nvEncUnmapInputResource(s->encoder, map_res.mappedResource);
            mapped = false;
        }
        resp.hdr.cu_result = CUDA_SUCCESS;
        resp.nvenc_status = NV_ENC_SUCCESS;
        resp.bitstream_len = bs_len;
        vid_pop_ctx();
        pthread_mutex_unlock(&s->mtx);
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    } else {
        size_t total_resp = sizeof(resp) + bs_len;
        if (total_resp > NV_BRIDGE_BIG_SIZE) {
            (void)s->fn.nvEncUnlockBitstream(s->encoder, s->bitstream_buf);
            nvst = NV_ENC_ERR_OUT_OF_MEMORY;
            goto out;
        }
        uint8_t *out_buf = (total_resp > NV_BRIDGE_CHAN_MAX_PAY) ? big_buf : pay_buf;
        resp.hdr.cu_result = CUDA_SUCCESS;
        resp.hdr.extra_len = bs_len;
        resp.nvenc_status = NV_ENC_SUCCESS;
        resp.bitstream_len = bs_len;
        memcpy(out_buf, &resp, sizeof(resp));
        memcpy(out_buf + sizeof(resp), lbs.bitstreamBufferPtr, bs_len);
        (void)s->fn.nvEncUnlockBitstream(s->encoder, s->bitstream_buf);
        if (mapped) {
            (void)s->fn.nvEncUnmapInputResource(s->encoder, map_res.mappedResource);
            mapped = false;
        }
        vid_pop_ctx();
        pthread_mutex_unlock(&s->mtx);
        nv_vkd_chan_finish(ch, pay_buf, 0, out_buf, (uint32_t)total_resp, NV_BRIDGE_FD_NONE);
        return;
    }

out:
    if (mapped) (void)s->fn.nvEncUnmapInputResource(s->encoder, map_res.mappedResource);
    vid_pop_ctx();
    pthread_mutex_unlock(&s->mtx);
    resp.hdr.cu_result = (nvst == NV_ENC_SUCCESS) ? CUDA_SUCCESS : CUDA_ERROR_UNKNOWN;
    resp.nvenc_status = (int32_t)nvst;
    nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
}

static void handle_enc_close(uint64_t session_id,
                             struct nv_bridge_chan_hdr *ch,
                             uint8_t *pay_buf,
                             uint64_t enc_id) {
    vid_enc_sess_t *s = enc_find_and_lock(enc_id);
    if (!s || s->owner_session != session_id) {
        if (s) pthread_mutex_unlock(&s->mtx);
        vid_finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_HANDLE, 0, 0);
        return;
    }
    enc_destroy_locked(s);
    pthread_mutex_unlock(&s->mtx);
    vid_finish_u64(ch, pay_buf, CUDA_SUCCESS, 0, 0);
}

/* ============================================================================
 * Hardware NVDEC / CUVID Session Table & Implementation
 * ============================================================================ */
#define VID_MAX_DEC_SESSIONS 16
#define VID_MAX_READY_FRAMES 32

typedef struct {
    int      pic_idx;
    int64_t  pts;
    uint32_t is_progressive;
} vid_ready_frame_t;

typedef struct {
    bool                 in_use;
    uint64_t             dec_id;
    uint64_t             owner_session;
    pthread_mutex_t      mtx;
    CUcontext            cu_ctx;
    CUvideoparser        parser;
    CUvideodecoder       decoder;
    cudaVideoCodec       cu_codec;
    uint32_t             order_mode; /* NV_VIDEO_DEC_ORDER_* */
    uint32_t             coded_w;
    uint32_t             coded_h;
    uint32_t             crop_left;
    uint32_t             crop_top;
    uint32_t             crop_w;
    uint32_t             crop_h;
    uint32_t             bit_depth;
    uint32_t             num_surfaces;
    cudaVideoSurfaceFormat surf_fmt;
    int64_t              cur_pkt_pts;
    CUresult             last_cb_err;
    vid_ready_frame_t    ready_q[VID_MAX_READY_FRAMES];
    uint32_t             q_head;
    uint32_t             q_count;
} vid_dec_sess_t;

static vid_dec_sess_t g_dec_sessions[VID_MAX_DEC_SESSIONS];
static uint64_t       g_next_dec_id = 1;

static void dec_q_push(vid_dec_sess_t *s, int pic_idx, int64_t pts, uint32_t prog) {
    if (s->q_count >= VID_MAX_READY_FRAMES) return;
    uint32_t slot = (s->q_head + s->q_count) % VID_MAX_READY_FRAMES;
    s->ready_q[slot].pic_idx = pic_idx;
    s->ready_q[slot].pts = pts;
    s->ready_q[slot].is_progressive = prog;
    s->q_count++;
}

static bool dec_q_pop(vid_dec_sess_t *s, vid_ready_frame_t *out) {
    if (s->q_count == 0) return false;
    *out = s->ready_q[s->q_head];
    s->q_head = (s->q_head + 1U) % VID_MAX_READY_FRAMES;
    s->q_count--;
    return true;
}

static int CUDAAPI dec_cb_sequence(void *user, CUVIDEOFORMAT *fmt) {
    vid_dec_sess_t *s = (vid_dec_sess_t *)user;
    if (!s || !fmt) return 0;

    uint32_t min_surf = fmt->min_num_decode_surfaces ? fmt->min_num_decode_surfaces + 4U : 12U;
    if (min_surf < 12U) min_surf = 12U;
    if (min_surf > 32U) min_surf = 32U;

    uint32_t bd = fmt->bit_depth_luma_minus8 + 8U;
    cudaVideoSurfaceFormat out_fmt = (bd > 8U) ? cudaVideoSurfaceFormat_P016 : cudaVideoSurfaceFormat_NV12;

    uint32_t cl = (fmt->display_area.left > 0) ? (uint32_t)fmt->display_area.left : 0U;
    uint32_t ct = (fmt->display_area.top > 0)  ? (uint32_t)fmt->display_area.top  : 0U;
    uint32_t cr = (fmt->display_area.right > (int)cl) ? (uint32_t)fmt->display_area.right : fmt->coded_width;
    uint32_t cb = (fmt->display_area.bottom > (int)ct) ? (uint32_t)fmt->display_area.bottom : fmt->coded_height;

    if (s->decoder &&
        s->coded_w == fmt->coded_width &&
        s->coded_h == fmt->coded_height &&
        s->bit_depth == bd &&
        min_surf <= s->num_surfaces) {
        s->crop_left = cl;
        s->crop_top  = ct;
        s->crop_w    = cr - cl;
        s->crop_h    = cb - ct;
        return (int)s->num_surfaces;
    }

    if (s->decoder) {
        (void)g_vlib.cuvidDestroyDecoder(s->decoder);
        s->decoder = NULL;
    }

    CUVIDDECODECREATEINFO dci;
    memset(&dci, 0, sizeof(dci));
    dci.ulWidth = fmt->coded_width;
    dci.ulHeight = fmt->coded_height;
    dci.ulNumDecodeSurfaces = min_surf;
    dci.CodecType = fmt->codec;
    dci.ChromaFormat = fmt->chroma_format;
    dci.ulCreationFlags = cudaVideoCreate_PreferCUVID;
    dci.bitDepthMinus8 = fmt->bit_depth_luma_minus8;
    dci.ulIntraDecodeOnly = 0;
    dci.ulMaxWidth = (fmt->coded_width > 4096U) ? fmt->coded_width : 4096U;
    dci.ulMaxHeight = (fmt->coded_height > 4096U) ? fmt->coded_height : 4096U;
    dci.display_area.left = (short)cl;
    dci.display_area.top = (short)ct;
    dci.display_area.right = (short)cr;
    dci.display_area.bottom = (short)cb;
    dci.OutputFormat = out_fmt;
    dci.DeinterlaceMode = fmt->progressive_sequence ? cudaVideoDeinterlaceMode_Weave
                                                    : cudaVideoDeinterlaceMode_Adaptive;
    dci.ulTargetWidth = fmt->coded_width;
    dci.ulTargetHeight = fmt->coded_height;
    dci.ulNumOutputSurfaces = 4;

    CUresult cr_st = g_vlib.cuvidCreateDecoder(&s->decoder, &dci);
    if (cr_st != CUDA_SUCCESS || !s->decoder) {
        s->last_cb_err = (cr_st != CUDA_SUCCESS) ? cr_st : CUDA_ERROR_NOT_SUPPORTED;
        return 0;
    }

    s->coded_w = fmt->coded_width;
    s->coded_h = fmt->coded_height;
    s->crop_left = cl;
    s->crop_top = ct;
    s->crop_w = cr - cl;
    s->crop_h = cb - ct;
    s->bit_depth = bd;
    s->num_surfaces = min_surf;
    s->surf_fmt = out_fmt;
    return (int)min_surf;
}

static int CUDAAPI dec_cb_decode(void *user, CUVIDPICPARAMS *pic) {
    vid_dec_sess_t *s = (vid_dec_sess_t *)user;
    if (!s || !s->decoder || !pic) return 0;
    CUresult r = g_vlib.cuvidDecodePicture(s->decoder, pic);
    if (r != CUDA_SUCCESS) {
        s->last_cb_err = r;
        return 0;
    }
    if (s->order_mode == NV_VIDEO_DEC_ORDER_DECODE) {
        dec_q_push(s, pic->CurrPicIdx, s->cur_pkt_pts, pic->field_pic_flag ? 0U : 1U);
    }
    return 1;
}

static int CUDAAPI dec_cb_display(void *user, CUVIDPARSERDISPINFO *disp) {
    vid_dec_sess_t *s = (vid_dec_sess_t *)user;
    if (!s || !disp) return 1;
    if (s->order_mode == NV_VIDEO_DEC_ORDER_DISPLAY) {
        dec_q_push(s, disp->picture_index, disp->timestamp, disp->progressive_frame ? 1U : 0U);
    }
    return 1;
}

static void dec_destroy_locked(vid_dec_sess_t *s) {
    if (!s->in_use) return;
    bool pushed = vid_push_ctx(s->cu_ctx);
    if (s->parser && g_vlib.cuvidDestroyVideoParser) {
        (void)g_vlib.cuvidDestroyVideoParser(s->parser);
        s->parser = NULL;
    }
    if (s->decoder && g_vlib.cuvidDestroyDecoder) {
        (void)g_vlib.cuvidDestroyDecoder(s->decoder);
        s->decoder = NULL;
    }
    if (pushed) vid_pop_ctx();
    s->in_use = false;
}

static vid_dec_sess_t *dec_find_and_lock(uint64_t dec_id) {
    pthread_mutex_lock(&g_vid_mtx);
    for (int i = 0; i < VID_MAX_DEC_SESSIONS; i++) {
        if (g_dec_sessions[i].in_use && g_dec_sessions[i].dec_id == dec_id) {
            vid_dec_sess_t *s = &g_dec_sessions[i];
            pthread_mutex_lock(&s->mtx);
            pthread_mutex_unlock(&g_vid_mtx);
            if (!s->in_use || s->dec_id != dec_id) {
                pthread_mutex_unlock(&s->mtx);
                return NULL;
            }
            return s;
        }
    }
    pthread_mutex_unlock(&g_vid_mtx);
    return NULL;
}

static void handle_dec_open(uint64_t session_id,
                            struct nv_bridge_chan_hdr *ch,
                            uint8_t *pay_buf,
                            const uint8_t *req_buf,
                            uint32_t req_len) {
    struct nv_cu_video_dec_open_resp resp;
    memset(&resp, 0, sizeof(resp));
    if (req_len < sizeof(struct nv_cu_video_dec_open_req)) {
        resp.hdr.cu_result = CUDA_ERROR_INVALID_VALUE;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    struct nv_cu_video_dec_open_req req;
    memcpy(&req, req_buf, sizeof(req));
    if (req_len < sizeof(req) + req.extradata_len) {
        resp.hdr.cu_result = CUDA_ERROR_INVALID_VALUE;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    pthread_mutex_lock(&g_vid_mtx);
    if (!vid_ensure_libs_locked(false, true)) {
        pthread_mutex_unlock(&g_vid_mtx);
        resp.hdr.cu_result = CUDA_ERROR_NOT_SUPPORTED;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    vid_dec_sess_t *s = NULL;
    for (int i = 0; i < VID_MAX_DEC_SESSIONS; i++) {
        if (!g_dec_sessions[i].in_use) {
            s = &g_dec_sessions[i];
            memset(s, 0, sizeof(*s));
            pthread_mutex_init(&s->mtx, NULL);
            s->in_use = true;
            s->dec_id = g_next_dec_id++;
            s->owner_session = session_id;
            s->cu_ctx = g_vlib.primary_ctx;
            break;
        }
    }
    pthread_mutex_unlock(&g_vid_mtx);

    if (!s) {
        resp.hdr.cu_result = CUDA_ERROR_OUT_OF_MEMORY;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    pthread_mutex_lock(&s->mtx);
    if (!vid_push_ctx(s->cu_ctx)) {
        s->in_use = false;
        pthread_mutex_unlock(&s->mtx);
        resp.hdr.cu_result = CUDA_ERROR_INVALID_CONTEXT;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    s->cu_codec = (req.codec == NV_VIDEO_CODEC_HEVC) ? cudaVideoCodec_HEVC :
                  (req.codec == NV_VIDEO_CODEC_AV1)  ? cudaVideoCodec_AV1  :
                                                       cudaVideoCodec_H264;
    s->order_mode = req.order_mode;

    /* Probe hardware decoder capability first so unsupported codecs/resolutions fail fast */
    if (g_vlib.cuvidGetDecoderCaps && req.width > 0 && req.height > 0) {
        CUVIDDECODECAPS caps;
        memset(&caps, 0, sizeof(caps));
        caps.eCodecType = s->cu_codec;
        caps.eChromaFormat = cudaVideoChromaFormat_420;
        caps.nBitDepthMinus8 = (req.bit_depth > 8U) ? (req.bit_depth - 8U) : 0U;
        if (g_vlib.cuvidGetDecoderCaps(&caps) == CUDA_SUCCESS && !caps.bIsSupported) {
            vid_pop_ctx();
            dec_destroy_locked(s);
            pthread_mutex_unlock(&s->mtx);
            resp.hdr.cu_result = CUDA_ERROR_NOT_SUPPORTED;
            nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
            return;
        }
    }

    CUVIDPARSERPARAMS pp;
    memset(&pp, 0, sizeof(pp));
    pp.CodecType = s->cu_codec;
    pp.ulMaxNumDecodeSurfaces = 20;
    pp.ulMaxDisplayDelay = (s->order_mode == NV_VIDEO_DEC_ORDER_DECODE) ? 0 : 4;
    pp.bAnnexb = (req.codec == NV_VIDEO_CODEC_AV1) ? 1 : 0;
    pp.pUserData = s;
    pp.pfnSequenceCallback = dec_cb_sequence;
    pp.pfnDecodePicture = dec_cb_decode;
    pp.pfnDisplayPicture = dec_cb_display;

    CUresult cr = g_vlib.cuvidCreateVideoParser(&s->parser, &pp);
    if (cr != CUDA_SUCCESS || !s->parser) {
        vid_pop_ctx();
        dec_destroy_locked(s);
        pthread_mutex_unlock(&s->mtx);
        resp.hdr.cu_result = (cr != CUDA_SUCCESS) ? cr : CUDA_ERROR_NOT_SUPPORTED;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    /* Prime parser with Annex-B extradata (VPS/SPS/PPS) if provided */
    if (req.extradata_len > 0) {
        CUVIDSOURCEDATAPACKET pkt;
        memset(&pkt, 0, sizeof(pkt));
        pkt.payload = req_buf + sizeof(req);
        pkt.payload_size = req.extradata_len;
        cr = g_vlib.cuvidParseVideoData(s->parser, &pkt);
        if (cr != CUDA_SUCCESS || s->last_cb_err != CUDA_SUCCESS) {
            CUresult err = (s->last_cb_err != CUDA_SUCCESS) ? s->last_cb_err : cr;
            vid_pop_ctx();
            dec_destroy_locked(s);
            pthread_mutex_unlock(&s->mtx);
            resp.hdr.cu_result = err;
            nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
            return;
        }
    }

    vid_pop_ctx();
    resp.hdr.cu_result = CUDA_SUCCESS;
    resp.dec_id = s->dec_id;
    pthread_mutex_unlock(&s->mtx);
    nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
}

static void dec_emit_ready_frame_locked(vid_dec_sess_t *s,
                                        struct nv_bridge_chan_hdr *ch,
                                        uint8_t *pay_buf,
                                        uint8_t *big_buf,
                                        uint8_t *cma_base,
                                        uint64_t out_cma_off,
                                        uint32_t out_cma_cap,
                                        uint32_t req_out_pitch) {
    struct nv_cu_video_dec_frame_resp resp;
    memset(&resp, 0, sizeof(resp));

    vid_ready_frame_t rf;
    if (!dec_q_pop(s, &rf)) {
        resp.hdr.cu_result = CUDA_SUCCESS;
        resp.got_frame = 0;
        resp.more_frames = 0;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    unsigned long long dev_ptr = 0;
    unsigned int gpu_pitch = 0;
    CUVIDPROCPARAMS vpp;
    memset(&vpp, 0, sizeof(vpp));
    vpp.progressive_frame = rf.is_progressive ? 1 : 0;
    vpp.top_field_first = 1;

    CUresult cr = g_vlib.cuvidMapVideoFrame64(s->decoder, rf.pic_idx, &dev_ptr, &gpu_pitch, &vpp);
    if (cr != CUDA_SUCCESS || !dev_ptr) {
        resp.hdr.cu_result = (cr != CUDA_SUCCESS) ? cr : CUDA_ERROR_UNKNOWN;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    uint32_t bpp = (s->bit_depth > 8U) ? 2U : 1U;
    uint32_t copy_w = s->crop_left + s->crop_w;
    if (copy_w == 0 || copy_w > s->coded_w) copy_w = s->coded_w;
    uint32_t copy_h = s->crop_top + s->crop_h;
    if (copy_h == 0 || copy_h > s->coded_h) copy_h = s->coded_h;
    copy_h = (copy_h + 1U) & ~1U;

    uint32_t min_pitch = copy_w * bpp;
    uint32_t dst_pitch = (req_out_pitch >= min_pitch) ? req_out_pitch : min_pitch;
    uint32_t luma_bytes = dst_pitch * copy_h;
    uint32_t chroma_bytes = dst_pitch * (copy_h / 2U);
    uint32_t total_frame_bytes = luma_bytes + chroma_bytes;

    uint8_t *dst_y = NULL;
    uint8_t *out_wire = NULL;
    size_t total_resp = sizeof(resp);

    if (cma_base) {
        if (total_frame_bytes > out_cma_cap) {
            (void)g_vlib.cuvidUnmapVideoFrame64(s->decoder, dev_ptr);
            resp.hdr.cu_result = CUDA_ERROR_OUT_OF_MEMORY;
            nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
            return;
        }
        dst_y = cma_base + out_cma_off;
    } else {
        total_resp = sizeof(resp) + total_frame_bytes;
        if (total_resp > NV_BRIDGE_BIG_SIZE) {
            (void)g_vlib.cuvidUnmapVideoFrame64(s->decoder, dev_ptr);
            resp.hdr.cu_result = CUDA_ERROR_OUT_OF_MEMORY;
            nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
            return;
        }
        out_wire = (total_resp > NV_BRIDGE_CHAN_MAX_PAY) ? big_buf : pay_buf;
        dst_y = out_wire + sizeof(resp);
    }

    CUDA_MEMCPY2D cp_y;
    memset(&cp_y, 0, sizeof(cp_y));
    cp_y.srcMemoryType = CU_MEMORYTYPE_DEVICE;
    cp_y.srcDevice = (CUdeviceptr)dev_ptr;
    cp_y.srcPitch = gpu_pitch;
    cp_y.dstMemoryType = CU_MEMORYTYPE_HOST;
    cp_y.dstHost = dst_y;
    cp_y.dstPitch = dst_pitch;
    cp_y.WidthInBytes = min_pitch;
    cp_y.Height = copy_h;
    cr = g_vlib.cuMemcpy2D(&cp_y);

    if (cr == CUDA_SUCCESS) {
        CUDA_MEMCPY2D cp_uv;
        memset(&cp_uv, 0, sizeof(cp_uv));
        cp_uv.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        /* CUVID mapped frame places interleaved UV plane at coded_h * gpu_pitch */
        cp_uv.srcDevice = (CUdeviceptr)dev_ptr + (CUdeviceptr)((size_t)s->coded_h * gpu_pitch);
        cp_uv.srcPitch = gpu_pitch;
        cp_uv.dstMemoryType = CU_MEMORYTYPE_HOST;
        cp_uv.dstHost = dst_y + luma_bytes;
        cp_uv.dstPitch = dst_pitch;
        cp_uv.WidthInBytes = min_pitch;
        cp_uv.Height = copy_h / 2U;
        cr = g_vlib.cuMemcpy2D(&cp_uv);
    }

    (void)g_vlib.cuvidUnmapVideoFrame64(s->decoder, dev_ptr);
    if (cr != CUDA_SUCCESS) {
        resp.hdr.cu_result = cr;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    resp.hdr.cu_result = CUDA_SUCCESS;
    resp.hdr.extra_len = cma_base ? 0U : total_frame_bytes;
    resp.got_frame = 1U;
    resp.more_frames = s->q_count;
    resp.pix_fmt = (s->bit_depth > 8U) ? NV_VIDEO_PIXFMT_P010 : NV_VIDEO_PIXFMT_NV12;
    resp.bit_depth = s->bit_depth;
    resp.coded_width = s->coded_w;
    resp.coded_height = s->coded_h;
    resp.crop_left = s->crop_left;
    resp.crop_top = s->crop_top;
    resp.crop_width = s->crop_w ? s->crop_w : s->coded_w;
    resp.crop_height = s->crop_h ? s->crop_h : s->coded_h;
    resp.pitch = dst_pitch;
    resp.luma_bytes = luma_bytes;
    resp.chroma_bytes = chroma_bytes;
    resp.is_progressive = rf.is_progressive;
    resp.pts = rf.pts;

    if (cma_base) {
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
    } else {
        memcpy(out_wire, &resp, sizeof(resp));
        nv_vkd_chan_finish(ch, pay_buf, 0, out_wire, (uint32_t)total_resp, NV_BRIDGE_FD_NONE);
    }
}

static void handle_dec_packet(uint64_t session_id,
                              struct nv_bridge_chan_hdr *ch,
                              uint8_t *pay_buf,
                              uint8_t *big_buf,
                              const uint8_t *req_buf,
                              uint32_t req_len) {
    struct nv_cu_video_dec_frame_resp resp;
    memset(&resp, 0, sizeof(resp));
    if (req_len < sizeof(struct nv_cu_video_dec_pkt_req)) {
        resp.hdr.cu_result = CUDA_ERROR_INVALID_VALUE;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    struct nv_cu_video_dec_pkt_req req;
    memcpy(&req, req_buf, sizeof(req));

    vid_dec_sess_t *s = dec_find_and_lock(req.dec_id);
    if (!s || s->owner_session != session_id) {
        if (s) pthread_mutex_unlock(&s->mtx);
        resp.hdr.cu_result = CUDA_ERROR_INVALID_HANDLE;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    if (!vid_push_ctx(s->cu_ctx)) {
        pthread_mutex_unlock(&s->mtx);
        resp.hdr.cu_result = CUDA_ERROR_INVALID_CONTEXT;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    uint8_t *cma_base = NULL;
    if (req.cma_host_id != 0) {
        uint64_t min_end = req.out_cma_off + req.out_cma_cap;
        uint64_t pkt_end = req.pkt_cma_off + req.pkt_len;
        if (pkt_end > min_end) min_end = pkt_end;
        cma_base = (uint8_t *)cuda_vkd_lookup_cma_va(session_id, req.cma_host_id, min_end);
        if (!cma_base) {
            vid_pop_ctx();
            pthread_mutex_unlock(&s->mtx);
            resp.hdr.cu_result = CUDA_ERROR_INVALID_VALUE;
            nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
            return;
        }
    } else if (req_len < sizeof(req) + req.pkt_len) {
        vid_pop_ctx();
        pthread_mutex_unlock(&s->mtx);
        resp.hdr.cu_result = CUDA_ERROR_INVALID_VALUE;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    const uint8_t *pkt_data = NULL;
    if (req.pkt_len > 0) {
        pkt_data = cma_base ? (cma_base + req.pkt_cma_off) : (req_buf + sizeof(req));
    }

    CUVIDSOURCEDATAPACKET pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.payload = pkt_data;
    pkt.payload_size = req.pkt_len;
    pkt.timestamp = req.pts;
    pkt.flags = CUVID_PKT_TIMESTAMP;
    if (req.pkt_flags & NV_VIDEO_DEC_PKT_EOS)           pkt.flags |= CUVID_PKT_ENDOFSTREAM;
    if (req.pkt_flags & NV_VIDEO_DEC_PKT_ENDOFPIC)      pkt.flags |= CUVID_PKT_ENDOFPICTURE;
    if (req.pkt_flags & NV_VIDEO_DEC_PKT_DISCONTINUITY) pkt.flags |= CUVID_PKT_DISCONTINUITY;

    s->cur_pkt_pts = req.pts;
    s->last_cb_err = CUDA_SUCCESS;
    CUresult cr = g_vlib.cuvidParseVideoData(s->parser, &pkt);
    if (cr != CUDA_SUCCESS || s->last_cb_err != CUDA_SUCCESS) {
        resp.hdr.cu_result = (s->last_cb_err != CUDA_SUCCESS) ? s->last_cb_err : cr;
        vid_pop_ctx();
        pthread_mutex_unlock(&s->mtx);
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    dec_emit_ready_frame_locked(s, ch, pay_buf, big_buf, cma_base,
                                req.out_cma_off, req.out_cma_cap, req.out_pitch);
    vid_pop_ctx();
    pthread_mutex_unlock(&s->mtx);
}

static void handle_dec_pull(uint64_t session_id,
                            struct nv_bridge_chan_hdr *ch,
                            uint8_t *pay_buf,
                            uint8_t *big_buf,
                            const uint8_t *req_buf,
                            uint32_t req_len) {
    struct nv_cu_video_dec_frame_resp resp;
    memset(&resp, 0, sizeof(resp));
    if (req_len < sizeof(struct nv_cu_video_dec_pkt_req)) {
        resp.hdr.cu_result = CUDA_ERROR_INVALID_VALUE;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    struct nv_cu_video_dec_pkt_req req;
    memcpy(&req, req_buf, sizeof(req));

    vid_dec_sess_t *s = dec_find_and_lock(req.dec_id);
    if (!s || s->owner_session != session_id) {
        if (s) pthread_mutex_unlock(&s->mtx);
        resp.hdr.cu_result = CUDA_ERROR_INVALID_HANDLE;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    if (!vid_push_ctx(s->cu_ctx)) {
        pthread_mutex_unlock(&s->mtx);
        resp.hdr.cu_result = CUDA_ERROR_INVALID_CONTEXT;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    uint8_t *cma_base = NULL;
    if (req.cma_host_id != 0) {
        cma_base = (uint8_t *)cuda_vkd_lookup_cma_va(session_id, req.cma_host_id,
                                                     req.out_cma_off + req.out_cma_cap);
        if (!cma_base) {
            vid_pop_ctx();
            pthread_mutex_unlock(&s->mtx);
            resp.hdr.cu_result = CUDA_ERROR_INVALID_VALUE;
            nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
            return;
        }
    }

    dec_emit_ready_frame_locked(s, ch, pay_buf, big_buf, cma_base,
                                req.out_cma_off, req.out_cma_cap, req.out_pitch);
    vid_pop_ctx();
    pthread_mutex_unlock(&s->mtx);
}

static void handle_dec_close(uint64_t session_id,
                             struct nv_bridge_chan_hdr *ch,
                             uint8_t *pay_buf,
                             uint64_t dec_id) {
    vid_dec_sess_t *s = dec_find_and_lock(dec_id);
    if (!s || s->owner_session != session_id) {
        if (s) pthread_mutex_unlock(&s->mtx);
        vid_finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_HANDLE, 0, 0);
        return;
    }
    dec_destroy_locked(s);
    pthread_mutex_unlock(&s->mtx);
    vid_finish_u64(ch, pay_buf, CUDA_SUCCESS, 0, 0);
}

/* ============================================================================
 * Public Entrypoints for cuda_vkd.c
 * ============================================================================ */
void video_vkd_dispatch(uint64_t session_id,
                        struct nv_bridge_chan_hdr *ch,
                        uint8_t *pay_buf,
                        uint8_t *big_buf,
                        const uint8_t *req_buf,
                        uint32_t req_len) {
    if (req_len < sizeof(struct nv_cuda_req_hdr)) {
        vid_finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0);
        return;
    }
    struct nv_cuda_req_hdr hdr;
    memcpy(&hdr, req_buf, sizeof(hdr));

    struct nv_cu_u64_req ureq;
    memset(&ureq, 0, sizeof(ureq));
    if (req_len >= sizeof(ureq)) memcpy(&ureq, req_buf, sizeof(ureq));

    switch (hdr.fn) {
    case NV_CUDA_OP_VIDEO_ENC_OPEN:
        handle_enc_open(session_id, ch, pay_buf, req_buf, req_len);
        return;
    case NV_CUDA_OP_VIDEO_ENC_FRAME:
        handle_enc_frame(session_id, ch, pay_buf, big_buf, req_buf, req_len);
        return;
    case NV_CUDA_OP_VIDEO_ENC_CLOSE:
        handle_enc_close(session_id, ch, pay_buf, ureq.a0);
        return;
    case NV_CUDA_OP_VIDEO_DEC_OPEN:
        handle_dec_open(session_id, ch, pay_buf, req_buf, req_len);
        return;
    case NV_CUDA_OP_VIDEO_DEC_PACKET:
        handle_dec_packet(session_id, ch, pay_buf, big_buf, req_buf, req_len);
        return;
    case NV_CUDA_OP_VIDEO_DEC_PULL:
        handle_dec_pull(session_id, ch, pay_buf, big_buf, req_buf, req_len);
        return;
    case NV_CUDA_OP_VIDEO_DEC_CLOSE:
        handle_dec_close(session_id, ch, pay_buf, ureq.a0);
        return;
    default:
        vid_finish_u64(ch, pay_buf, CUDA_ERROR_NOT_SUPPORTED, 0, 0);
        return;
    }
}

void video_vkd_destroy_session(uint64_t session_id) {
    for (int i = 0; i < VID_MAX_ENC_SESSIONS; i++) {
        pthread_mutex_lock(&g_vid_mtx);
        vid_enc_sess_t *s = (g_enc_sessions[i].in_use && g_enc_sessions[i].owner_session == session_id)
                                ? &g_enc_sessions[i]
                                : NULL;
        if (s) pthread_mutex_lock(&s->mtx);
        pthread_mutex_unlock(&g_vid_mtx);
        if (s) {
            if (s->in_use && s->owner_session == session_id) enc_destroy_locked(s);
            pthread_mutex_unlock(&s->mtx);
        }
    }

    for (int i = 0; i < VID_MAX_DEC_SESSIONS; i++) {
        pthread_mutex_lock(&g_vid_mtx);
        vid_dec_sess_t *s = (g_dec_sessions[i].in_use && g_dec_sessions[i].owner_session == session_id)
                                ? &g_dec_sessions[i]
                                : NULL;
        if (s) pthread_mutex_lock(&s->mtx);
        pthread_mutex_unlock(&g_vid_mtx);
        if (s) {
            if (s->in_use && s->owner_session == session_id) dec_destroy_locked(s);
            pthread_mutex_unlock(&s->mtx);
        }
    }
}
