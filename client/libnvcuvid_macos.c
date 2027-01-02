/*
 * libnvcuvid_macos.c — Universal macOS (arm64 + x86_64) NVIDIA NVDEC / CUVID
 * hardware video decoder library (libnvcuvid.dylib).
 *
 * Forwards cuvidGetDecoderCaps, CUVID bitstream parsing (cuvidCreateVideoParser /
 * cuvidParseVideoData), and GPU frame mapping (cuvidMapVideoFrame64) across
 * libcuda.dylib -> nv-vm nvidia-vkd -> guest libnvcuvid.so.1 (6th-Gen Blackwell NVDEC).
 */
#include "nv_cuda_proto.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUVIDAPI __attribute__((visibility("default")))

typedef int      CUresult;
typedef uint64_t CUdeviceptr;
typedef void    *CUcontext;
typedef void    *CUstream;
typedef void    *CUvideodecoder;
typedef void    *CUvideoparser;
typedef void    *CUvideoctxlock;

#define CUDA_SUCCESS               0
#define CUDA_ERROR_INVALID_VALUE   1
#define CUDA_ERROR_OUT_OF_MEMORY   2
#define CUDA_ERROR_NO_DEVICE       100
#define CUDA_ERROR_INVALID_HANDLE  400
#define CUDA_ERROR_NOT_SUPPORTED   801

/* 52-byte legacy/compact CUVIDDECODECAPS layout preserved for ABI compatibility */
typedef struct _CUVIDDECODECAPS {
    int           eCodecType;
    int           eChromaFormat;
    unsigned int  nBitDepthMinus8;
    unsigned int  reserved1[3];
    unsigned char bIsSupported;
    unsigned char nOutputFormatMask;
    unsigned char reserved2[2];
    unsigned int  nMaxWidth;
    unsigned int  nMaxHeight;
    unsigned int  nMaxMBCount;
    unsigned int  nMinWidth;
    unsigned int  nMinHeight;
    unsigned int  reserved3[3];
} CUVIDDECODECAPS;

_Static_assert(sizeof(CUVIDDECODECAPS) == sizeof(struct nv_cu_cuvid_caps_wire),
               "CUVIDDECODECAPS wire size match");

/* Subset of CUVID parser / display / packet structures matching dynlink_nvcuvid.h */
typedef struct {
    int codec;
    struct { unsigned int numerator, denominator; } frame_rate;
    unsigned char progressive_sequence;
    unsigned char bit_depth_luma_minus8;
    unsigned char bit_depth_chroma_minus8;
    unsigned char min_num_decode_surfaces;
    unsigned int coded_width;
    unsigned int coded_height;
    struct { int left, top, right, bottom; } display_area;
    int chroma_format;
    unsigned int bitrate;
    struct { int x, y; } display_aspect_ratio;
    struct {
        unsigned char video_format : 3;
        unsigned char video_full_range_flag : 1;
        unsigned char reserved_zero_bits : 4;
        unsigned char color_primaries;
        unsigned char transfer_characteristics;
        unsigned char matrix_coefficients;
    } video_signal_description;
    unsigned int seqhdr_data_length;
} mac_CUVIDEOFORMAT;

typedef struct {
    int picture_index;
    int progressive_frame;
    int top_field_first;
    int repeat_first_field;
    long long timestamp;
} mac_CUVIDPARSERDISPINFO;

typedef struct {
    unsigned long flags;
    unsigned long payload_size;
    const unsigned char *payload;
    long long timestamp;
} mac_CUVIDSOURCEDATAPACKET;

typedef int (*mac_PFNVIDSEQUENCECALLBACK)(void *, mac_CUVIDEOFORMAT *);
typedef int (*mac_PFNVIDDECODECALLBACK)(void *, void *);
typedef int (*mac_PFNVIDDISPLAYCALLBACK)(void *, mac_CUVIDPARSERDISPINFO *);

typedef struct {
    int CodecType;
    unsigned int ulMaxNumDecodeSurfaces;
    unsigned int ulClockRate;
    unsigned int ulErrorThreshold;
    unsigned int ulMaxDisplayDelay;
    unsigned int uFlags;
    unsigned int uReserved1[4];
    void *pUserData;
    mac_PFNVIDSEQUENCECALLBACK pfnSequenceCallback;
    mac_PFNVIDDECODECALLBACK pfnDecodePicture;
    mac_PFNVIDDISPLAYCALLBACK pfnDisplayPicture;
    void *pfnGetOperatingPoint;
    void *pfnGetSEIMsg;
    void *pvReserved2[5];
    void *pExtVideoInfo;
} mac_CUVIDPARSERPARAMS;

typedef struct {
    unsigned long ulWidth;
    unsigned long ulHeight;
    unsigned long ulNumDecodeSurfaces;
    int CodecType;
    int ChromaFormat;
    unsigned long ulCreationFlags;
    unsigned long bitDepthMinus8;
} mac_CUVIDDECODECREATEINFO_PREFIX;

typedef struct {
    int srcXInBytes_pad[2];
    size_t srcXInBytes, srcY;
    int srcMemoryType;
    const void *srcHost;
    CUdeviceptr srcDevice;
    void *srcArray;
    size_t srcPitch;
    size_t dstXInBytes, dstY;
    int dstMemoryType;
    void *dstHost;
    CUdeviceptr dstDevice;
    void *dstArray;
    size_t dstPitch;
    size_t WidthInBytes, Height;
} mac_CUDA_MEMCPY2D_REAL;

typedef struct {
    size_t srcXInBytes, srcY;
    int    srcMemoryType;
    const void *srcHost;
    CUdeviceptr srcDevice;
    void  *srcArray;
    size_t srcPitch;
    size_t dstXInBytes, dstY;
    int    dstMemoryType;
    void  *dstHost;
    CUdeviceptr dstDevice;
    void  *dstArray;
    size_t dstPitch;
    size_t WidthInBytes, Height;
} mac_CUDA_MEMCPY2D;

struct nvgpu_ctx_lock {
    pthread_mutex_t mtx;
    CUcontext       ctx;
};

#define MAC_CUVID_RING_SLOTS 8

typedef struct {
    uint8_t *buf;
    size_t   cap;
    uint32_t luma_bytes;
    uint32_t chroma_bytes;
    uint32_t pitch;
    uint32_t coded_w;
    uint32_t coded_h;
    uint32_t bit_depth;
} mac_dec_slot_t;

typedef struct {
    uint32_t        magic;
    pthread_mutex_t mtx;
    uint64_t        dec_id;
    uint32_t        codec;
    uint32_t        width;
    uint32_t        height;
    uint32_t        bit_depth;
    void           *cma_va;
    uint64_t        cma_host_id;
    size_t          pkt_cap;
    size_t          out_cap;
    mac_dec_slot_t  slots[MAC_CUVID_RING_SLOTS];
    uint32_t        next_slot;
    bool            seq_sent;
    mac_CUVIDPARSERPARAMS params;
} mac_cuvid_session_t;

#define MAC_CUVID_MAGIC 0x4E564356U

typedef CUresult (*pfn_pro_cuvid_caps)(struct nv_cu_cuvid_caps_wire *inout_caps);
typedef CUresult (*pfn_pro_query_caps)(uint32_t optix_abi_probe, size_t optix_table_sz,
                                       struct nv_cu_pro_caps_resp *out);
typedef CUresult (*pfn_cuCtxPushCurrent)(CUcontext ctx);
typedef CUresult (*pfn_cuCtxPopCurrent)(CUcontext *pctx);
typedef CUresult (*pfn_cuMemAllocPitch)(CUdeviceptr *dptr, size_t *pPitch,
                                        size_t WidthInBytes, size_t Height, unsigned int ElementSizeBytes);
typedef CUresult (*pfn_cuMemFree)(CUdeviceptr dptr);
typedef CUresult (*pfn_cuMemcpy2D)(const mac_CUDA_MEMCPY2D *pCopy);
typedef CUresult (*pfn_cma_alloc)(size_t bytes, void **out_va, uint64_t *out_host_id);
typedef CUresult (*pfn_cma_free)(void *va);
typedef CUresult (*pfn_dec_open)(const struct nv_cu_video_dec_open_req *req, const void *extradata,
                                 struct nv_cu_video_dec_open_resp *resp);
typedef CUresult (*pfn_dec_packet)(const struct nv_cu_video_dec_pkt_req *req, const void *inline_pkt,
                                   struct nv_cu_video_dec_frame_resp *resp, void *inline_out, uint32_t inline_out_cap);
typedef CUresult (*pfn_dec_pull)(uint64_t dec_id, uint64_t cma_host_id, uint64_t out_cma_off,
                                 uint32_t out_cma_cap, uint32_t out_pitch,
                                 struct nv_cu_video_dec_frame_resp *resp, void *inline_out, uint32_t inline_out_cap);
typedef CUresult (*pfn_dec_close)(uint64_t dec_id);

static pthread_mutex_t      g_cuvid_mtx = PTHREAD_MUTEX_INITIALIZER;
static void                *g_cuda_dl = NULL;
static pfn_pro_cuvid_caps   g_cuvid_caps = NULL;
static pfn_pro_query_caps   g_query_caps = NULL;
static pfn_cuCtxPushCurrent g_ctx_push = NULL;
static pfn_cuCtxPopCurrent  g_ctx_pop = NULL;
static pfn_cuMemAllocPitch  g_mem_alloc_pitch = NULL;
static pfn_cuMemFree        g_mem_free = NULL;
static pfn_cuMemcpy2D       g_memcpy_2d = NULL;
static pfn_cma_alloc        g_cma_alloc = NULL;
static pfn_cma_free         g_cma_free = NULL;
static pfn_dec_open         g_dec_open = NULL;
static pfn_dec_packet       g_dec_packet = NULL;
static pfn_dec_pull         g_dec_pull = NULL;
static pfn_dec_close        g_dec_close = NULL;

static mac_cuvid_session_t *g_last_parser_sess = NULL;

static void bind_syms(void *src) {
    g_cuvid_caps      = (pfn_pro_cuvid_caps)dlsym(src, "nvgpu_cuda_pro_cuvid_get_caps");
    g_query_caps      = (pfn_pro_query_caps)dlsym(src, "nvgpu_cuda_pro_query_caps");
    g_ctx_push        = (pfn_cuCtxPushCurrent)dlsym(src, "cuCtxPushCurrent_v2");
    g_ctx_pop         = (pfn_cuCtxPopCurrent)dlsym(src, "cuCtxPopCurrent_v2");
    g_mem_alloc_pitch = (pfn_cuMemAllocPitch)dlsym(src, "cuMemAllocPitch_v2");
    g_mem_free        = (pfn_cuMemFree)dlsym(src, "cuMemFree_v2");
    g_memcpy_2d       = (pfn_cuMemcpy2D)dlsym(src, "cuMemcpy2D_v2");
    g_cma_alloc       = (pfn_cma_alloc)dlsym(src, "nvgpu_cuda_video_cma_alloc");
    g_cma_free        = (pfn_cma_free)dlsym(src, "nvgpu_cuda_video_cma_free");
    g_dec_open        = (pfn_dec_open)dlsym(src, "nvgpu_cuda_video_dec_open");
    g_dec_packet      = (pfn_dec_packet)dlsym(src, "nvgpu_cuda_video_dec_packet");
    g_dec_pull        = (pfn_dec_pull)dlsym(src, "nvgpu_cuda_video_dec_pull");
    g_dec_close       = (pfn_dec_close)dlsym(src, "nvgpu_cuda_video_dec_close");
}

static bool resolve_bridge_locked(void) {
    if (g_cuvid_caps && g_query_caps && g_dec_open) return true;

    bind_syms(RTLD_DEFAULT);
    if (g_cuvid_caps && g_query_caps && g_dec_open) return true;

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
    bind_syms(g_cuda_dl);
    return (g_cuvid_caps != NULL && g_query_caps != NULL && g_dec_open != NULL);
}

static uint32_t map_cu_codec(int cu_codec) {
    switch (cu_codec) {
    case 8:  return NV_VIDEO_CODEC_HEVC; /* cudaVideoCodec_HEVC */
    case 11: return NV_VIDEO_CODEC_AV1;  /* cudaVideoCodec_AV1 */
    case 4:                              /* cudaVideoCodec_H264 */
    default: return NV_VIDEO_CODEC_H264;
    }
}

CUVIDAPI int nvgpuCuvidGetGuestCapabilities(uint32_t *out_present,
                                            uint32_t *out_codec_mask,
                                            uint32_t *out_max_w,
                                            uint32_t *out_max_h) {
    if (out_present) *out_present = 0;
    if (out_codec_mask) *out_codec_mask = 0;
    if (out_max_w) *out_max_w = 0;
    if (out_max_h) *out_max_h = 0;

    pthread_mutex_lock(&g_cuvid_mtx);
    bool ok = resolve_bridge_locked();
    pfn_pro_query_caps qfn = g_query_caps;
    pthread_mutex_unlock(&g_cuvid_mtx);
    if (!ok || !qfn) return -1;

    struct nv_cu_pro_caps_resp resp;
    memset(&resp, 0, sizeof(resp));
    int cr = qfn(0, 0, &resp);
    if (cr != 0) return -cr;
    if (out_present) *out_present = (resp.flags & NV_PRO_CAP_NVCUVID) ? 1U : 0U;
    if (out_codec_mask) *out_codec_mask = resp.cuvid_codec_mask;
    if (out_max_w) *out_max_w = resp.cuvid_max_width;
    if (out_max_h) *out_max_h = resp.cuvid_max_height;
    return 0;
}

CUVIDAPI CUresult cuvidGetDecoderCaps(CUVIDDECODECAPS *pdc) {
    if (!pdc) return CUDA_ERROR_INVALID_VALUE;
    pthread_mutex_lock(&g_cuvid_mtx);
    bool ok = resolve_bridge_locked();
    pfn_pro_cuvid_caps fn = g_cuvid_caps;
    pthread_mutex_unlock(&g_cuvid_mtx);
    if (!ok || !fn) return CUDA_ERROR_NO_DEVICE;

    struct nv_cu_cuvid_caps_wire wire;
    memcpy(&wire, pdc, sizeof(wire));
    CUresult r = fn(&wire);
    memcpy(pdc, &wire, sizeof(*pdc));
    return r;
}

/* Working CUvideoctxlock primitives */
CUVIDAPI CUresult cuvidCtxLockCreate(CUvideoctxlock *pLock, CUcontext ctx) {
    if (!pLock) return CUDA_ERROR_INVALID_VALUE;
    pthread_mutex_lock(&g_cuvid_mtx);
    (void)resolve_bridge_locked();
    pthread_mutex_unlock(&g_cuvid_mtx);
    struct nvgpu_ctx_lock *lk = (struct nvgpu_ctx_lock *)calloc(1, sizeof(*lk));
    if (!lk) return CUDA_ERROR_OUT_OF_MEMORY;
    pthread_mutex_init(&lk->mtx, NULL);
    lk->ctx = ctx;
    *pLock = (CUvideoctxlock)lk;
    return CUDA_SUCCESS;
}

CUVIDAPI CUresult cuvidCtxLockDestroy(CUvideoctxlock lck) {
    if (!lck) return CUDA_ERROR_INVALID_HANDLE;
    struct nvgpu_ctx_lock *lk = (struct nvgpu_ctx_lock *)lck;
    pthread_mutex_destroy(&lk->mtx);
    free(lk);
    return CUDA_SUCCESS;
}

CUVIDAPI CUresult cuvidCtxLock(CUvideoctxlock lck, unsigned int reserved_flags) {
    (void)reserved_flags;
    if (!lck) return CUDA_ERROR_INVALID_HANDLE;
    struct nvgpu_ctx_lock *lk = (struct nvgpu_ctx_lock *)lck;
    pthread_mutex_lock(&lk->mtx);
    if (lk->ctx && g_ctx_push) {
        CUresult r = g_ctx_push(lk->ctx);
        if (r != CUDA_SUCCESS) {
            pthread_mutex_unlock(&lk->mtx);
            return r;
        }
    }
    return CUDA_SUCCESS;
}

CUVIDAPI CUresult cuvidCtxUnlock(CUvideoctxlock lck, unsigned int reserved_flags) {
    (void)reserved_flags;
    if (!lck) return CUDA_ERROR_INVALID_HANDLE;
    struct nvgpu_ctx_lock *lk = (struct nvgpu_ctx_lock *)lck;
    if (lk->ctx && g_ctx_pop) {
        CUcontext dummy = NULL;
        (void)g_ctx_pop(&dummy);
    }
    pthread_mutex_unlock(&lk->mtx);
    return CUDA_SUCCESS;
}

static void dispatch_decoded_frame(mac_cuvid_session_t *s,
                                   const struct nv_cu_video_dec_frame_resp *resp,
                                   const uint8_t *src_pixels) {
    uint32_t idx = s->next_slot % MAC_CUVID_RING_SLOTS;
    s->next_slot++;
    mac_dec_slot_t *slot = &s->slots[idx];
    size_t need = (size_t)resp->luma_bytes + resp->chroma_bytes;
    if (need > slot->cap) {
        uint8_t *nb = (uint8_t *)realloc(slot->buf, need);
        if (!nb) return;
        slot->buf = nb;
        slot->cap = need;
    }
    memcpy(slot->buf, src_pixels, need);
    slot->luma_bytes = resp->luma_bytes;
    slot->chroma_bytes = resp->chroma_bytes;
    slot->pitch = resp->pitch;
    slot->coded_w = resp->coded_width;
    slot->coded_h = resp->coded_height;
    slot->bit_depth = resp->bit_depth;

    if (!s->seq_sent || s->width != resp->coded_width || s->height != resp->coded_height) {
        s->seq_sent = true;
        s->width = resp->coded_width;
        s->height = resp->coded_height;
        s->bit_depth = resp->bit_depth;
        if (s->params.pfnSequenceCallback) {
            mac_CUVIDEOFORMAT vf;
            memset(&vf, 0, sizeof(vf));
            vf.codec = s->params.CodecType;
            vf.progressive_sequence = resp->is_progressive ? 1 : 0;
            vf.bit_depth_luma_minus8 = (resp->bit_depth > 8) ? (uint8_t)(resp->bit_depth - 8) : 0;
            vf.bit_depth_chroma_minus8 = vf.bit_depth_luma_minus8;
            vf.min_num_decode_surfaces = MAC_CUVID_RING_SLOTS;
            vf.coded_width = resp->coded_width;
            vf.coded_height = resp->coded_height;
            vf.display_area.left = (int)resp->crop_left;
            vf.display_area.top = (int)resp->crop_top;
            vf.display_area.right = (int)(resp->crop_left + resp->crop_width);
            vf.display_area.bottom = (int)(resp->crop_top + resp->crop_height);
            vf.chroma_format = 1; /* 4:2:0 */
            pthread_mutex_lock(&g_cuvid_mtx);
            g_last_parser_sess = s;
            pthread_mutex_unlock(&g_cuvid_mtx);
            (void)s->params.pfnSequenceCallback(s->params.pUserData, &vf);
        }
    }

    if (s->params.pfnDisplayPicture) {
        mac_CUVIDPARSERDISPINFO di;
        memset(&di, 0, sizeof(di));
        di.picture_index = (int)idx;
        di.progressive_frame = (int)resp->is_progressive;
        di.top_field_first = 1;
        di.timestamp = resp->pts;
        (void)s->params.pfnDisplayPicture(s->params.pUserData, &di);
    }
}

/* Parser & decoder linkage entrypoints */
CUVIDAPI CUresult cuvidCreateVideoParser(CUvideoparser *pObj, void *pParams) {
    if (!pObj || !pParams) return CUDA_ERROR_INVALID_VALUE;
    *pObj = NULL;

    pthread_mutex_lock(&g_cuvid_mtx);
    bool ok = resolve_bridge_locked();
    pthread_mutex_unlock(&g_cuvid_mtx);
    if (!ok || !g_dec_open) return CUDA_ERROR_NO_DEVICE;

    const mac_CUVIDPARSERPARAMS *pp = (const mac_CUVIDPARSERPARAMS *)pParams;
    struct nv_cu_video_dec_open_req req;
    memset(&req, 0, sizeof(req));
    req.codec = map_cu_codec(pp->CodecType);
    req.order_mode = NV_VIDEO_DEC_ORDER_DISPLAY;

    struct nv_cu_video_dec_open_resp resp;
    CUresult cr = g_dec_open(&req, NULL, &resp);
    if (cr != CUDA_SUCCESS || !resp.dec_id) return (cr != CUDA_SUCCESS) ? cr : CUDA_ERROR_NOT_SUPPORTED;

    mac_cuvid_session_t *s = (mac_cuvid_session_t *)calloc(1, sizeof(*s));
    if (!s) {
        g_dec_close(resp.dec_id);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    s->magic = MAC_CUVID_MAGIC;
    pthread_mutex_init(&s->mtx, NULL);
    s->dec_id = resp.dec_id;
    s->codec = req.codec;
    s->params = *pp;
    s->pkt_cap = 4U << 20;
    s->out_cap = 26U << 20;
    if (g_cma_alloc && g_cma_alloc(s->pkt_cap + s->out_cap, &s->cma_va, &s->cma_host_id) != CUDA_SUCCESS) {
        s->cma_va = NULL;
        s->cma_host_id = 0;
    }
    pthread_mutex_lock(&g_cuvid_mtx);
    g_last_parser_sess = s;
    pthread_mutex_unlock(&g_cuvid_mtx);
    *pObj = (CUvideoparser)s;
    return CUDA_SUCCESS;
}

CUVIDAPI CUresult cuvidParseVideoData(CUvideoparser obj, void *pPacket) {
    mac_cuvid_session_t *s = (mac_cuvid_session_t *)obj;
    if (!s || s->magic != MAC_CUVID_MAGIC || !pPacket) return CUDA_ERROR_INVALID_VALUE;

    const mac_CUVIDSOURCEDATAPACKET *pkt = (const mac_CUVIDSOURCEDATAPACKET *)pPacket;
    struct nv_cu_video_dec_pkt_req req;
    memset(&req, 0, sizeof(req));
    req.dec_id = s->dec_id;
    req.pts = pkt->timestamp;
    req.pkt_len = (uint32_t)pkt->payload_size;
    if (pkt->flags & 0x01) req.pkt_flags |= NV_VIDEO_DEC_PKT_EOS;
    if (pkt->flags & 0x04) req.pkt_flags |= NV_VIDEO_DEC_PKT_DISCONTINUITY;
    if (pkt->flags & 0x08) req.pkt_flags |= NV_VIDEO_DEC_PKT_ENDOFPIC;

    uint8_t *inline_out = NULL;
    uint32_t inline_cap = 0;
    if (s->cma_va && req.pkt_len <= s->pkt_cap) {
        if (req.pkt_len > 0 && pkt->payload) memcpy(s->cma_va, pkt->payload, req.pkt_len);
        req.cma_host_id = s->cma_host_id;
        req.pkt_cma_off = 0;
        req.out_cma_off = s->pkt_cap;
        req.out_cma_cap = (uint32_t)s->out_cap;
    } else {
        inline_cap = 26U << 20;
        inline_out = (uint8_t *)malloc(inline_cap);
        if (!inline_out) return CUDA_ERROR_OUT_OF_MEMORY;
        req.out_cma_cap = inline_cap;
    }

    struct nv_cu_video_dec_frame_resp resp;
    CUresult cr = g_dec_packet(&req, req.cma_host_id ? NULL : pkt->payload, &resp, inline_out, inline_cap);
    while (cr == CUDA_SUCCESS && resp.got_frame) {
        const uint8_t *pix = req.cma_host_id ? ((const uint8_t *)s->cma_va + req.out_cma_off) : inline_out;
        dispatch_decoded_frame(s, &resp, pix);
        if (!resp.more_frames || !g_dec_pull) break;
        cr = g_dec_pull(s->dec_id, req.cma_host_id, req.out_cma_off, req.out_cma_cap, 0,
                        &resp, inline_out, inline_cap);
    }

    free(inline_out);
    return cr;
}

CUVIDAPI CUresult cuvidDestroyVideoParser(CUvideoparser obj) {
    mac_cuvid_session_t *s = (mac_cuvid_session_t *)obj;
    if (!s || s->magic != MAC_CUVID_MAGIC) return CUDA_ERROR_INVALID_HANDLE;
    pthread_mutex_lock(&g_cuvid_mtx);
    if (g_last_parser_sess == s) g_last_parser_sess = NULL;
    pthread_mutex_unlock(&g_cuvid_mtx);

    if (s->dec_id && g_dec_close) g_dec_close(s->dec_id);
    if (s->cma_va && g_cma_free) g_cma_free(s->cma_va);
    for (int i = 0; i < MAC_CUVID_RING_SLOTS; i++) free(s->slots[i].buf);
    s->magic = 0;
    pthread_mutex_destroy(&s->mtx);
    free(s);
    return CUDA_SUCCESS;
}

CUVIDAPI CUresult cuvidCreateDecoder(CUvideodecoder *phDecoder, void *pdci) {
    if (!phDecoder || !pdci) return CUDA_ERROR_INVALID_VALUE;
    pthread_mutex_lock(&g_cuvid_mtx);
    mac_cuvid_session_t *s = g_last_parser_sess;
    pthread_mutex_unlock(&g_cuvid_mtx);
    if (!s) return CUDA_ERROR_NOT_SUPPORTED;
    *phDecoder = (CUvideodecoder)s;
    return CUDA_SUCCESS;
}

CUVIDAPI CUresult cuvidReconfigureDecoder(CUvideodecoder hDecoder, void *pDecReconfigParams) {
    if (!hDecoder || !pDecReconfigParams) return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

CUVIDAPI CUresult cuvidDecodePicture(CUvideodecoder hDecoder, void *pPicParams) {
    if (!hDecoder || !pPicParams) return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

CUVIDAPI CUresult cuvidGetDecodeStatus(CUvideodecoder hDecoder, int nPicIdx, void *pDecodeStatus) {
    (void)nPicIdx;
    if (!hDecoder || !pDecodeStatus) return CUDA_ERROR_INVALID_VALUE;
    memset(pDecodeStatus, 0, sizeof(int));
    *(int *)pDecodeStatus = 2; /* cuvidDecodeStatus_Success */
    return CUDA_SUCCESS;
}

CUVIDAPI CUresult cuvidDestroyDecoder(CUvideodecoder hDecoder) {
    if (!hDecoder) return CUDA_ERROR_INVALID_HANDLE;
    return CUDA_SUCCESS;
}

CUVIDAPI CUresult cuvidMapVideoFrame64(CUvideodecoder hDecoder, int nPicIdx,
                                       unsigned long long *pDevPtr, unsigned int *pPitch,
                                       void *pVPP) {
    (void)pVPP;
    mac_cuvid_session_t *s = (mac_cuvid_session_t *)hDecoder;
    if (!s || s->magic != MAC_CUVID_MAGIC || !pDevPtr || !pPitch) return CUDA_ERROR_INVALID_VALUE;
    if (nPicIdx < 0 || nPicIdx >= MAC_CUVID_RING_SLOTS) return CUDA_ERROR_INVALID_VALUE;
    mac_dec_slot_t *slot = &s->slots[nPicIdx];
    if (!slot->buf || !slot->pitch || !g_mem_alloc_pitch || !g_memcpy_2d) return CUDA_ERROR_NOT_SUPPORTED;

    uint32_t y_rows = slot->luma_bytes / slot->pitch;
    uint32_t uv_rows = slot->chroma_bytes / slot->pitch;
    CUdeviceptr dptr = 0;
    size_t dpitch = 0;
    CUresult cr = g_mem_alloc_pitch(&dptr, &dpitch, slot->pitch, (size_t)y_rows + uv_rows, 16);
    if (cr != CUDA_SUCCESS) return cr;

    mac_CUDA_MEMCPY2D cp;
    memset(&cp, 0, sizeof(cp));
    cp.srcMemoryType = 1; /* CU_MEMORYTYPE_HOST */
    cp.srcHost = slot->buf;
    cp.srcPitch = slot->pitch;
    cp.dstMemoryType = 2; /* CU_MEMORYTYPE_DEVICE */
    cp.dstDevice = dptr;
    cp.dstPitch = dpitch;
    cp.WidthInBytes = slot->pitch;
    cp.Height = y_rows + uv_rows;
    cr = g_memcpy_2d(&cp);
    if (cr != CUDA_SUCCESS) {
        if (g_mem_free) g_mem_free(dptr);
        return cr;
    }

    *pDevPtr = (unsigned long long)dptr;
    *pPitch = (unsigned int)dpitch;
    return CUDA_SUCCESS;
}

CUVIDAPI CUresult cuvidUnmapVideoFrame64(CUvideodecoder hDecoder, unsigned long long DevPtr) {
    mac_cuvid_session_t *s = (mac_cuvid_session_t *)hDecoder;
    if (!s || s->magic != MAC_CUVID_MAGIC) return CUDA_ERROR_INVALID_HANDLE;
    if (DevPtr && g_mem_free) return g_mem_free((CUdeviceptr)DevPtr);
    return CUDA_SUCCESS;
}

CUVIDAPI CUresult cuvidMapVideoFrame(CUvideodecoder hDecoder, int nPicIdx,
                                     unsigned int *pDevPtr, unsigned int *pPitch,
                                     void *pVPP) {
    (void)hDecoder; (void)nPicIdx; (void)pDevPtr; (void)pPitch; (void)pVPP;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUVIDAPI CUresult cuvidUnmapVideoFrame(CUvideodecoder hDecoder, unsigned int DevPtr) {
    (void)hDecoder; (void)DevPtr;
    return CUDA_ERROR_NOT_SUPPORTED;
}
