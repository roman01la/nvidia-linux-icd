// SPDX-License-Identifier: MIT
/*
 * libnvgpu_videotoolbox.cpp — Universal macOS (arm64 + x86_64) VideoToolbox
 * Hardware Encoder & Decoder plugin for NVIDIA Blackwell eGPUs (NVENC + NVDEC).
 *
 * Preloaded via `nvgpu video <cmd> [args...]` (DYLD_INSERT_LIBRARIES), registering:
 *   - H.264 & HEVC (8-bit NV12 + 10-bit P010 Main10) Hardware Encoders
 *   - H.264 & HEVC (8-bit NV12 + 10-bit P010 Main10) Hardware Decoders
 *
 * VideoToolbox CMBaseClass / VTVideoEncoder / VTVideoDecoder SPI structure layouts
 * follow WebKit's CMBaseObjectSPI.h / VTVideoDecoderSPI.h, mickys/nvenc (MIT), and
 * geerlingguy/windfall (MIT).
 */

#include <CoreFoundation/CoreFoundation.h>
#include <CoreMedia/CoreMedia.h>
#include <CoreVideo/CoreVideo.h>
#include <VideoToolbox/VideoToolbox.h>

#include "nv_cuda_proto.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <limits.h>
#include <mutex>
#include <utility>
#include <vector>

extern "C" {
typedef const struct OpaqueCMBaseObject *CMBaseObjectRef;
typedef struct OpaqueCMBaseClassID *CMBaseClassID;

#pragma pack(push, 4)
struct CMBaseClass {
    CMBaseClassVersion version;
    size_t derivedStorageSize;
    Boolean (*equal)(CMBaseObjectRef, CMBaseObjectRef);
    OSStatus (*invalidate)(CMBaseObjectRef);
    void (*finalize)(CMBaseObjectRef);
    CFStringRef (*copyDebugDescription)(CMBaseObjectRef);
    OSStatus (*copyProperty)(CMBaseObjectRef, CFStringRef, CFAllocatorRef, void *);
    OSStatus (*setProperty)(CMBaseObjectRef, CFStringRef, CFTypeRef);
    OSStatus (*notificationBarrier)(CMBaseObjectRef);
    const void *protocolTable;
};

struct EncoderClass {
    CMBaseClassVersion version;
    OSStatus (*startSession)(CMBaseObjectRef, void *session, CMVideoDimensions);
    OSStatus (*encodeFrame)(CMBaseObjectRef, void *frame, CVImageBufferRef, CMTime pts,
                            CMTime duration, CFDictionaryRef, VTEncodeInfoFlags *);
    OSStatus (*completeFrames)(CMBaseObjectRef, CMTime until);
    OSStatus (*copySupportedPropertyDictionary)(CMBaseObjectRef, CFDictionaryRef *);
    void *reserved[8];
};

struct DecoderClass {
    CMBaseClassVersion version;
    OSStatus (*startSession)(CMBaseObjectRef, void *session, CMVideoFormatDescriptionRef);
    OSStatus (*decodeFrame)(CMBaseObjectRef, void *frame, CMSampleBufferRef,
                            VTDecodeFrameFlags, VTDecodeInfoFlags *);
    OSStatus (*copySupportedPropertyDictionary)(CMBaseObjectRef, CFDictionaryRef *);
    void *setProperties;
    void *copySerializableProperties;
    void *canAcceptFormatDescription;
    OSStatus (*finishDelayedFrames)(CMBaseObjectRef);
    void *reserved[3];
};
#pragma pack(pop)

struct EncoderVTable {
    const void *reserved;
    const CMBaseClass *base;
    const EncoderClass *encoder;
};

struct DecoderVTable {
    const void *reserved;
    const CMBaseClass *base;
    const DecoderClass *decoder;
};

CMBaseClassID VTVideoEncoderGetClassID(void);
CMBaseClassID VTVideoDecoderGetClassID(void);
OSStatus CMDerivedObjectCreate(CFAllocatorRef, const void *vtable, CMBaseClassID, CMBaseObjectRef *);
void *CMBaseObjectGetDerivedStorage(CMBaseObjectRef);

OSStatus VTRegisterVideoEncoderWithInfo(FourCharCode, CFDictionaryRef, void *create);
OSStatus VTEncoderSessionEmitEncodedFrame(void *session, void *frame, OSStatus,
                                          VTEncodeInfoFlags, CMSampleBufferRef);
OSStatus VTEncoderSessionSetPixelBufferAttributes(void *session, CFDictionaryRef);

OSStatus VTRegisterVideoDecoder(FourCharCode, void *create);
CVPixelBufferPoolRef VTDecoderSessionGetPixelBufferPool(void *session);
OSStatus VTDecoderSessionSetPixelBufferAttributes(void *session, CFDictionaryRef);
OSStatus VTDecoderSessionEmitDecodedFrame(void *session, void *frame, OSStatus,
                                          VTDecodeInfoFlags, CVImageBufferRef);
} // extern "C"

namespace {

template <class T>
struct alignas(8) Aligned {
    uint32_t padding[sizeof(CMBaseClassVersion) == 4 ? 1 : 2];
    T table;
};
static_assert(offsetof(Aligned<CMBaseClass>, table.derivedStorageSize) % 8 == 0, "CMBaseClass alignment");
static_assert(offsetof(Aligned<EncoderClass>, table.startSession) % 8 == 0, "EncoderClass alignment");
static_assert(offsetof(Aligned<DecoderClass>, table.startSession) % 8 == 0, "DecoderClass alignment");

template <class T>
T *&derived_self(CMBaseObjectRef o) {
    return *static_cast<T **>(CMBaseObjectGetDerivedStorage(o));
}

inline bool vt_log_enabled() {
    static const bool on = getenv("NVGPU_VIDEO_LOG") != nullptr;
    return on;
}

#define VTLOG(fmt, ...) \
    (vt_log_enabled() ? (void)fprintf(stderr, "[nvgpu-vt] " fmt "\n", ##__VA_ARGS__) : (void)0)

/* ---- Dynamic bridge bindings into libcuda.dylib ---- */
using pfn_pro_query_caps_t = int (*)(uint32_t, size_t, nv_cu_pro_caps_resp *);
using pfn_cma_alloc_t = int (*)(size_t, void **, uint64_t *);
using pfn_cma_free_t = int (*)(void *);
using pfn_enc_open_t = int (*)(const nv_cu_video_enc_open_req *, nv_cu_video_enc_open_resp *);
using pfn_enc_frame_t = int (*)(const nv_cu_video_enc_frame_req *, const void *, uint32_t,
                                nv_cu_video_enc_frame_resp *, void *, uint32_t);
using pfn_enc_close_t = int (*)(uint64_t);
using pfn_dec_open_t = int (*)(const nv_cu_video_dec_open_req *, const void *, nv_cu_video_dec_open_resp *);
using pfn_dec_packet_t = int (*)(const nv_cu_video_dec_pkt_req *, const void *,
                                 nv_cu_video_dec_frame_resp *, void *, uint32_t);
using pfn_dec_pull_t = int (*)(uint64_t, uint64_t, uint64_t, uint32_t, uint32_t,
                               nv_cu_video_dec_frame_resp *, void *, uint32_t);
using pfn_dec_close_t = int (*)(uint64_t);

struct BridgeAPI {
    void *dl = nullptr;
    pfn_pro_query_caps_t query_caps = nullptr;
    pfn_cma_alloc_t cma_alloc = nullptr;
    pfn_cma_free_t cma_free = nullptr;
    pfn_enc_open_t enc_open = nullptr;
    pfn_enc_frame_t enc_frame = nullptr;
    pfn_enc_close_t enc_close = nullptr;
    pfn_dec_open_t dec_open = nullptr;
    pfn_dec_packet_t dec_packet = nullptr;
    pfn_dec_pull_t dec_pull = nullptr;
    pfn_dec_close_t dec_close = nullptr;

    bool valid() const {
        return query_caps && cma_alloc && cma_free &&
               enc_open && enc_frame && enc_close &&
               dec_open && dec_packet && dec_pull && dec_close;
    }
};

const BridgeAPI &bridge() {
    static const BridgeAPI api = [] {
        BridgeAPI b;
        const char *env_p = getenv("NVGPU_LIBCUDA_PATH");
        if (env_p && env_p[0]) b.dl = dlopen(env_p, RTLD_NOW | RTLD_LOCAL);
        if (!b.dl) {
            Dl_info dli{};
            if (dladdr(reinterpret_cast<const void *>(&bridge), &dli) && dli.dli_fname) {
                char dir[PATH_MAX];
                snprintf(dir, sizeof(dir), "%s", dli.dli_fname);
                if (char *slash = strrchr(dir, '/')) {
                    *slash = '\0';
                    char cand[PATH_MAX];
                    snprintf(cand, sizeof(cand), "%s/libcuda.dylib", dir);
                    b.dl = dlopen(cand, RTLD_NOW | RTLD_LOCAL);
                }
            }
        }
        static const char *const kCands[] = {
            "@loader_path/libcuda.dylib",
            "/Library/Application Support/NVGPU/lib/libcuda.dylib",
            "/usr/local/lib/libcuda.dylib",
            "libcuda.dylib",
        };
        for (const char *c : kCands) {
            if (b.dl) break;
            b.dl = dlopen(c, RTLD_NOW | RTLD_LOCAL);
        }
        void *src = b.dl ? b.dl : RTLD_DEFAULT;
        b.query_caps = reinterpret_cast<pfn_pro_query_caps_t>(dlsym(src, "nvgpu_cuda_pro_query_caps"));
        b.cma_alloc  = reinterpret_cast<pfn_cma_alloc_t>(dlsym(src, "nvgpu_cuda_video_cma_alloc"));
        b.cma_free   = reinterpret_cast<pfn_cma_free_t>(dlsym(src, "nvgpu_cuda_video_cma_free"));
        b.enc_open   = reinterpret_cast<pfn_enc_open_t>(dlsym(src, "nvgpu_cuda_video_enc_open"));
        b.enc_frame  = reinterpret_cast<pfn_enc_frame_t>(dlsym(src, "nvgpu_cuda_video_enc_frame"));
        b.enc_close  = reinterpret_cast<pfn_enc_close_t>(dlsym(src, "nvgpu_cuda_video_enc_close"));
        b.dec_open   = reinterpret_cast<pfn_dec_open_t>(dlsym(src, "nvgpu_cuda_video_dec_open"));
        b.dec_packet = reinterpret_cast<pfn_dec_packet_t>(dlsym(src, "nvgpu_cuda_video_dec_packet"));
        b.dec_pull   = reinterpret_cast<pfn_dec_pull_t>(dlsym(src, "nvgpu_cuda_video_dec_pull"));
        b.dec_close  = reinterpret_cast<pfn_dec_close_t>(dlsym(src, "nvgpu_cuda_video_dec_close"));
        return b;
    }();
    return api;
}

/* ---- Annex-B NAL unit scanner ---- */
struct NalSpan {
    size_t offset;
    size_t length;
};

std::vector<NalSpan> scan_annexb_nals(const uint8_t *data, size_t size) {
    std::vector<NalSpan> out;
    size_t i = 0;
    auto find_sc = [&](size_t from, size_t &sc_pos, size_t &sc_len) -> bool {
        for (size_t p = from; p + 3 <= size; ++p) {
            if (data[p] == 0 && data[p + 1] == 0) {
                if (data[p + 2] == 1) {
                    sc_pos = p;
                    sc_len = 3;
                    if (p > from && data[p - 1] == 0) {
                        sc_pos = p - 1;
                        sc_len = 4;
                    }
                    return true;
                }
                if (p + 4 <= size && data[p + 2] == 0 && data[p + 3] == 1) {
                    sc_pos = p;
                    sc_len = 4;
                    return true;
                }
            }
        }
        return false;
    };

    size_t sc_pos = 0, sc_len = 0;
    if (!find_sc(0, sc_pos, sc_len)) return out;
    i = sc_pos + sc_len;
    while (i <= size) {
        size_t next_pos = 0, next_len = 0;
        size_t end = size;
        if (find_sc(i, next_pos, next_len)) {
            end = next_pos;
        }
        while (end > i && data[end - 1] == 0) --end;
        if (end > i) out.push_back({i, end - i});
        if (end == size && next_len == 0) break;
        i = next_pos + next_len;
    }
    return out;
}

/* ---- CoreVideo ITU-T H.273 color code mapping ---- */
struct ColorEntry {
    int kind;
    uint32_t code;
    const CFStringRef *name;
};

const ColorEntry kColors[] = {
    {0, 1, &kCVImageBufferColorPrimaries_ITU_R_709_2},
    {0, 5, &kCVImageBufferColorPrimaries_EBU_3213},
    {0, 6, &kCVImageBufferColorPrimaries_SMPTE_C},
    {0, 9, &kCVImageBufferColorPrimaries_ITU_R_2020},
    {0, 11, &kCVImageBufferColorPrimaries_DCI_P3},
    {0, 12, &kCVImageBufferColorPrimaries_P3_D65},
    {1, 1, &kCVImageBufferTransferFunction_ITU_R_709_2},
    {1, 7, &kCVImageBufferTransferFunction_SMPTE_240M_1995},
    {1, 13, &kCVImageBufferTransferFunction_sRGB},
    {1, 14, &kCVImageBufferTransferFunction_ITU_R_2020},
    {1, 16, &kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ},
    {1, 18, &kCVImageBufferTransferFunction_ITU_R_2100_HLG},
    {2, 1, &kCVImageBufferYCbCrMatrix_ITU_R_709_2},
    {2, 6, &kCVImageBufferYCbCrMatrix_ITU_R_601_4},
    {2, 7, &kCVImageBufferYCbCrMatrix_SMPTE_240M_1995},
    {2, 9, &kCVImageBufferYCbCrMatrix_ITU_R_2020},
};

uint32_t color_to_h273(int kind, CFTypeRef name) {
    for (const auto &c : kColors) {
        if (name && c.kind == kind && CFEqual(name, *c.name)) return c.code;
    }
    return 0;
}

CFStringRef h273_to_color(int kind, uint32_t code) {
    for (const auto &c : kColors) {
        if (c.kind == kind && c.code == code) return *c.name;
    }
    return nullptr;
}

double cf_to_double(CFTypeRef v) {
    double d = 0;
    if (v && CFGetTypeID(v) == CFNumberGetTypeID()) {
        CFNumberGetValue(static_cast<CFNumberRef>(v), kCFNumberDoubleType, &d);
    }
    return d;
}

bool cf_to_bool(CFTypeRef v) {
    return v && CFGetTypeID(v) == CFBooleanGetTypeID() &&
           CFBooleanGetValue(static_cast<CFBooleanRef>(v));
}

CFNumberRef double_to_cf(double v) {
    return CFNumberCreate(nullptr, kCFNumberDoubleType, &v);
}

#define kVariableBitRate       CFSTR("VariableBitRate")
#define kVbvMaxBitRate         CFSTR("VBVMaxBitRate")
#define kVbvDuration           CFSTR("VBVBufferDuration")
#define kConstantQualityFactor CFSTR("ConstantQualityFactor")

/* ============================================================================
 * VideoToolbox Hardware Encoder (Blackwell 9th-Gen NVENC)
 * ============================================================================ */
class NVGPUEncoder {
public:
    explicit NVGPUEncoder(bool hevc) : hevc_(hevc) {}
    ~NVGPUEncoder() { stop(); }

    OSStatus start(void *session, CMVideoDimensions size) {
        std::lock_guard<std::mutex> lock(mtx_);
        session_ = session;
        width_ = static_cast<uint32_t>(size.width);
        height_ = static_cast<uint32_t>(size.height);
        if (width_ < 64 || height_ < 64 || width_ > 8192 || height_ > 8192) {
            return kVTCouldNotFindVideoEncoderErr;
        }

        int fmts[4] = {
            kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
            kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
            kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
            kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
        };
        const int fmt_count = hevc_ ? 4 : 2;
        CFTypeRef fmt_nums[4]{};
        for (int i = 0; i < fmt_count; ++i) {
            fmt_nums[i] = CFNumberCreate(nullptr, kCFNumberIntType, &fmts[i]);
        }
        CFArrayRef fmt_arr = CFArrayCreate(nullptr, fmt_nums, fmt_count, &kCFTypeArrayCallBacks);
        CFNumberRef w_num = CFNumberCreate(nullptr, kCFNumberIntType, &size.width);
        CFNumberRef h_num = CFNumberCreate(nullptr, kCFNumberIntType, &size.height);
        const void *keys[] = {kCVPixelBufferPixelFormatTypeKey, kCVPixelBufferWidthKey, kCVPixelBufferHeightKey};
        const void *vals[] = {fmt_arr, w_num, h_num};
        CFDictionaryRef attrs = CFDictionaryCreate(nullptr, keys, vals, 3,
                                                   &kCFTypeDictionaryKeyCallBacks,
                                                   &kCFTypeDictionaryValueCallBacks);
        OSStatus st = VTEncoderSessionSetPixelBufferAttributes(session, attrs);
        CFRelease(attrs);
        CFRelease(w_num);
        CFRelease(h_num);
        CFRelease(fmt_arr);
        for (int i = 0; i < fmt_count; ++i) CFRelease(fmt_nums[i]);
        VTLOG("Encoder start %s %ux%u -> status=%d", hevc_ ? "HEVC" : "H.264", width_, height_, int(st));
        return st;
    }

    OSStatus encode(void *frame, CVImageBufferRef image, CMTime pts, CMTime duration,
                    CFDictionaryRef options, VTEncodeInfoFlags *flags) {
        std::lock_guard<std::mutex> lock(mtx_);
        if (flags) *flags = 0;
        if (!image) {
            VTEncoderSessionEmitEncodedFrame(session_, frame, kVTParameterErr, 0, nullptr);
            return noErr;
        }

        const OSType pfmt = CVPixelBufferGetPixelFormatType(image);
        const bool is_10bit = (pfmt == kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange ||
                               pfmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange);
        const bool is_8bit  = (pfmt == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange ||
                               pfmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange);
        if ((!is_8bit && !(hevc_ && is_10bit)) ||
            CVPixelBufferGetWidth(image) < width_ ||
            CVPixelBufferGetHeight(image) < height_) {
            VTEncoderSessionEmitEncodedFrame(session_, frame, kVTPixelTransferNotSupportedErr, 0, nullptr);
            return noErr;
        }

        const bool force_idr = options && cf_to_bool(CFDictionaryGetValue(options, kVTEncodeFrameOptionKey_ForceKeyFrame));

        if (!enc_id_) {
            if (!open_hardware_encoder_locked(image, pts, duration, is_10bit)) {
                VTEncoderSessionEmitEncodedFrame(session_, frame, kVTVideoEncoderMalfunctionErr, 0, nullptr);
                return noErr;
            }
        }

        OSStatus st = encode_one_locked(image, pts, duration, force_idr, is_10bit, frame);
        if (st != noErr) {
            VTEncoderSessionEmitEncodedFrame(session_, frame, st, 0, nullptr);
        }
        return noErr;
    }

    OSStatus complete() {
        return noErr;
    }

    void stop() {
        std::lock_guard<std::mutex> lock(mtx_);
        if (enc_id_) {
            bridge().enc_close(enc_id_);
            enc_id_ = 0;
        }
        if (cma_va_) {
            bridge().cma_free(cma_va_);
            cma_va_ = nullptr;
            cma_host_id_ = 0;
            cma_bytes_ = 0;
        }
        if (desc_) {
            CFRelease(desc_);
            desc_ = nullptr;
        }
    }

    OSStatus set(CFStringRef key, CFTypeRef v) {
        std::lock_guard<std::mutex> lock(mtx_);
        auto is = [&](CFStringRef k) { return CFEqual(key, k); };
        if (is(kVTCompressionPropertyKey_AverageBitRate) || is(kVariableBitRate)) {
            avg_bitrate_ = cf_to_double(v);
            cbr_ = false;
        } else if (is(kVTCompressionPropertyKey_ConstantBitRate)) {
            avg_bitrate_ = cf_to_double(v);
            cbr_ = avg_bitrate_ > 0;
        } else if (is(kVTCompressionPropertyKey_DataRateLimits)) {
            peak_bitrate_ = vbv_bits_ = 0;
            if (v && CFGetTypeID(v) == CFArrayGetTypeID() && CFArrayGetCount(static_cast<CFArrayRef>(v)) >= 2) {
                double bytes = cf_to_double(CFArrayGetValueAtIndex(static_cast<CFArrayRef>(v), 0));
                double secs  = cf_to_double(CFArrayGetValueAtIndex(static_cast<CFArrayRef>(v), 1));
                if (bytes > 0 && secs > 0) {
                    peak_bitrate_ = bytes * 8.0 / secs;
                    vbv_bits_ = bytes * 8.0;
                }
            }
        } else if (is(kVbvMaxBitRate)) {
            vbv_peak_ = cf_to_double(v);
        } else if (is(kVbvDuration)) {
            vbv_sec_ = cf_to_double(v);
        } else if (is(kVTCompressionPropertyKey_Quality) || is(kConstantQualityFactor)) {
            quality_ = cf_to_double(v);
        } else if (is(kVTCompressionPropertyKey_MaxKeyFrameInterval)) {
            key_interval_ = cf_to_double(v);
        } else if (is(kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration)) {
            key_seconds_ = cf_to_double(v);
        } else if (is(kVTCompressionPropertyKey_ExpectedFrameRate)) {
            fps_ = cf_to_double(v);
        } else if (is(kVTCompressionPropertyKey_RealTime)) {
            realtime_ = cf_to_bool(v);
        } else if (is(kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality)) {
            fast_ = cf_to_bool(v);
        } else if (is(kVTCompressionPropertyKey_AllowFrameReordering)) {
            /* Zero-reorder mode for deterministic 1-to-1 frame emission */
        } else if (is(kVTCompressionPropertyKey_ProfileLevel)) {
            if (!v || CFGetTypeID(v) != CFStringGetTypeID()) return kVTPropertyNotSupportedErr;
            CFStringRef s = static_cast<CFStringRef>(v);
            auto has = [&](CFStringRef sub) { return CFStringFind(s, sub, 0).location != kCFNotFound; };
            if (hevc_) {
                if (has(CFSTR("Main10"))) profile_ = 2;
                else if (has(CFSTR("Main"))) profile_ = 1;
                else return kVTPropertyNotSupportedErr;
            } else {
                if (has(CFSTR("Baseline"))) profile_ = 66;
                else if (has(CFSTR("_Main_"))) profile_ = 77;
                else if (has(CFSTR("High"))) profile_ = 100;
                else return kVTPropertyNotSupportedErr;
            }
        } else if (is(kVTCompressionPropertyKey_H264EntropyMode) && !hevc_) {
            cabac_ = !(v && CFEqual(v, kVTH264EntropyMode_CAVLC));
        } else if (is(kVTCompressionPropertyKey_ColorPrimaries)) {
            primaries_ = color_to_h273(0, v);
        } else if (is(kVTCompressionPropertyKey_TransferFunction)) {
            transfer_ = color_to_h273(1, v);
        } else if (is(kVTCompressionPropertyKey_YCbCrMatrix)) {
            matrix_ = color_to_h273(2, v);
        } else {
            return kVTPropertyNotSupportedErr;
        }
        return noErr;
    }

    CFTypeRef copy(CFStringRef key) {
        std::lock_guard<std::mutex> lock(mtx_);
        auto is = [&](CFStringRef k) { return CFEqual(key, k); };
        auto flag = [](bool on) -> CFTypeRef { return CFRetain(on ? kCFBooleanTrue : kCFBooleanFalse); };
        if (is(kVTCompressionPropertyKey_UsingHardwareAcceleratedVideoEncoder)) return flag(true);
        if (is(kVTCompressionPropertyKey_AllowFrameReordering)) return flag(false);
        if (is(kVTCompressionPropertyKey_RealTime)) return flag(realtime_);
        if (is(kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality)) return flag(fast_);
        if (is(kVTCompressionPropertyKey_AverageBitRate)) return double_to_cf(avg_bitrate_);
        if (is(kVariableBitRate)) return double_to_cf(cbr_ ? 0 : avg_bitrate_);
        if (is(kVbvMaxBitRate)) return double_to_cf(vbv_peak_);
        if (is(kVbvDuration)) return double_to_cf(vbv_sec_);
        if (is(kVTCompressionPropertyKey_ConstantBitRate)) return double_to_cf(cbr_ ? avg_bitrate_ : 0);
        if (is(kVTCompressionPropertyKey_Quality) || is(kConstantQualityFactor)) return double_to_cf(quality_);
        if (is(kVTCompressionPropertyKey_MaxKeyFrameInterval)) return double_to_cf(key_interval_);
        if (is(kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration)) return double_to_cf(key_seconds_);
        if (is(kVTCompressionPropertyKey_ExpectedFrameRate)) return double_to_cf(fps_);
        if (is(kVTCompressionPropertyKey_NumberOfPendingFrames)) return double_to_cf(0);
        if (is(kVTCompressionPropertyKey_ProfileLevel)) {
            if (hevc_) {
                return CFRetain(profile_ == 2 ? kVTProfileLevel_HEVC_Main10_AutoLevel
                                              : kVTProfileLevel_HEVC_Main_AutoLevel);
            }
            return CFRetain(profile_ == 66 ? kVTProfileLevel_H264_Baseline_AutoLevel :
                            profile_ == 77 ? kVTProfileLevel_H264_Main_AutoLevel :
                                             kVTProfileLevel_H264_High_AutoLevel);
        }
        if (is(kVTCompressionPropertyKey_H264EntropyMode) && !hevc_) {
            return CFRetain((!cabac_ || profile_ == 66) ? kVTH264EntropyMode_CAVLC : kVTH264EntropyMode_CABAC);
        }
        if (is(kVTCompressionPropertyKey_ColorPrimaries)) {
            if (CFStringRef n = h273_to_color(0, primaries_)) return CFRetain(n);
        }
        if (is(kVTCompressionPropertyKey_TransferFunction)) {
            if (CFStringRef n = h273_to_color(1, transfer_)) return CFRetain(n);
        }
        if (is(kVTCompressionPropertyKey_YCbCrMatrix)) {
            if (CFStringRef n = h273_to_color(2, matrix_)) return CFRetain(n);
        }
        return nullptr;
    }

private:
    bool open_hardware_encoder_locked(CVImageBufferRef image, CMTime /*pts*/, CMTime duration, bool is_10bit) {
        double fps = fps_;
        if (!(fps > 0) && CMTIME_IS_NUMERIC(duration) && CMTimeGetSeconds(duration) > 0) {
            fps = 1.0 / CMTimeGetSeconds(duration);
        }
        if (!(fps >= 1.0 && fps <= 1000.0)) fps = 30.0;

        nv_cu_video_enc_open_req req{};
        req.codec = hevc_ ? NV_VIDEO_CODEC_HEVC : NV_VIDEO_CODEC_H264;
        req.pix_fmt = is_10bit ? NV_VIDEO_PIXFMT_P010 : NV_VIDEO_PIXFMT_NV12;
        req.width = width_;
        req.height = height_;
        if (std::fabs(fps - std::round(fps)) < 0.002) {
            req.fps_num = static_cast<uint32_t>(lround(fps));
            req.fps_den = 1;
        } else {
            req.fps_num = static_cast<uint32_t>(lround(fps * 1000.0));
            req.fps_den = 1000;
        }

        const OSType pfmt = CVPixelBufferGetPixelFormatType(image);
        req.full_range = (pfmt == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange ||
                          pfmt == kCVPixelFormatType_420YpCbCr10BiPlanarFullRange) ? 1U : 0U;

        const CFStringRef ckeys[] = {kCVImageBufferColorPrimariesKey,
                                     kCVImageBufferTransferFunctionKey,
                                     kCVImageBufferYCbCrMatrixKey};
        uint32_t *cvals[] = {&primaries_, &transfer_, &matrix_};
        for (int i = 0; i < 3; ++i) {
            if (!*cvals[i]) {
                if (CFTypeRef v = CVBufferCopyAttachment(image, ckeys[i], nullptr)) {
                    *cvals[i] = color_to_h273(i, v);
                    CFRelease(v);
                }
            }
        }
        req.color_primaries = primaries_;
        req.transfer_characteristics = transfer_;
        req.matrix_coeffs = matrix_;

        const double max_br = 400e6;
        uint32_t br = static_cast<uint32_t>(std::clamp(avg_bitrate_, 0.0, max_br));
        if (!br && quality_ > 0) {
            req.rc_mode = NV_VIDEO_RC_CONSTQP;
            req.qp = static_cast<uint32_t>(lround(42.0 - 24.0 * std::clamp(quality_, 0.0, 1.0)));
        } else {
            if (!br) br = static_cast<uint32_t>(std::clamp(width_ * height_ * fps * 0.12, 1e6, max_br));
            req.bitrate = br;
            req.rc_mode = cbr_ ? NV_VIDEO_RC_CBR : NV_VIDEO_RC_VBR;
            double pk = peak_bitrate_;
            double vbv = vbv_bits_;
            if (!(pk > 0) && vbv_peak_ > 0) {
                pk = vbv_peak_;
                vbv = vbv_peak_ * (vbv_sec_ > 0 ? vbv_sec_ : 1.0);
            }
            req.max_bitrate = cbr_ ? br : static_cast<uint32_t>(std::clamp(pk > 0 ? pk : br * 1.5, double(br), max_br));
            req.vbv_size = static_cast<uint32_t>(std::clamp(vbv, 0.0, 2e9));
        }

        double gop = key_interval_;
        if (key_seconds_ > 0) {
            gop = (gop > 0) ? std::min(gop, key_seconds_ * fps) : (key_seconds_ * fps);
        }
        req.gop_len = (gop > 0) ? static_cast<uint32_t>(std::clamp(gop, 1.0, 1e6)) : static_cast<uint32_t>(lround(fps * 2.0));
        req.max_b_frames = 0;
        req.profile = hevc_ ? (is_10bit ? 2U : (profile_ ? profile_ : 1U)) : (profile_ ? profile_ : 100U);
        req.preset = fast_ ? 1U : (realtime_ ? 3U : 4U);
        req.tuning = realtime_ ? 1U : 0U;
        req.entropy_cabac = cabac_ ? 1U : 0U;

        nv_cu_video_enc_open_resp resp{};
        int cr = bridge().enc_open(&req, &resp);
        if (cr != 0 || !resp.enc_id || resp.seq_hdr_len == 0) {
            VTLOG("enc_open failed: cu=%d nvenc=%d seq=%u", cr, resp.nvenc_status, resp.seq_hdr_len);
            return false;
        }

        if (!build_format_description(resp.seq_hdr, resp.seq_hdr_len)) {
            bridge().enc_close(resp.enc_id);
            return false;
        }

        /* Allocate reusable zero-copy CMA slab for frame upload + bitstream readback */
        const size_t bpp = is_10bit ? 2U : 1U;
        const size_t aligned_pitch = ((size_t)width_ * bpp + 63U) & ~size_t(63U);
        const size_t aligned_h = ((size_t)height_ + 1U) & ~size_t(1U);
        in_frame_cap_ = aligned_pitch * (aligned_h + aligned_h / 2U) + 4096U;
        out_bs_cap_   = std::max<size_t>(4U << 20, aligned_pitch * aligned_h);
        cma_bytes_    = in_frame_cap_ + out_bs_cap_;
        if (bridge().cma_alloc(cma_bytes_, &cma_va_, &cma_host_id_) != 0) {
            cma_va_ = nullptr;
            cma_host_id_ = 0;
            cma_bytes_ = 0;
        }

        enc_id_ = resp.enc_id;
        VTLOG("Opened Blackwell NVENC %s %ux%u (%s, cma=%llu KiB)",
              hevc_ ? "HEVC" : "H.264", width_, height_, is_10bit ? "10-bit P010" : "8-bit NV12",
              static_cast<unsigned long long>(cma_bytes_ >> 10));
        return true;
    }

    bool build_format_description(const uint8_t *seq, size_t len) {
        const auto nals = scan_annexb_nals(seq, len);
        const uint8_t *ptrs[8]{};
        size_t sizes[8]{};
        size_t count = 0;
        for (const auto &n : nals) {
            if (count >= 8 || n.length == 0) continue;
            const uint8_t b0 = seq[n.offset];
            if (hevc_) {
                const uint8_t type = (b0 >> 1) & 0x3fU;
                if (type == 32 || type == 33 || type == 34) {
                    ptrs[count] = seq + n.offset;
                    sizes[count] = n.length;
                    ++count;
                }
            } else {
                const uint8_t type = b0 & 0x1fU;
                if (type == 7 || type == 8) {
                    ptrs[count] = seq + n.offset;
                    sizes[count] = n.length;
                    ++count;
                }
            }
        }
        if (count < (hevc_ ? 3U : 2U)) {
            VTLOG("Missing parameter sets in NVENC sequence header (found %zu)", count);
            return false;
        }
        if (desc_) {
            CFRelease(desc_);
            desc_ = nullptr;
        }
        OSStatus st = hevc_
                          ? CMVideoFormatDescriptionCreateFromHEVCParameterSets(nullptr, count, ptrs, sizes, 4, nullptr, &desc_)
                          : CMVideoFormatDescriptionCreateFromH264ParameterSets(nullptr, count, ptrs, sizes, 4, &desc_);
        if (st != noErr) {
            VTLOG("CMVideoFormatDescriptionCreate failed: %d", int(st));
            return false;
        }
        return true;
    }

    OSStatus encode_one_locked(CVImageBufferRef image, CMTime pts, CMTime duration,
                               bool force_idr, bool is_10bit, void *vt_frame) {
        CVPixelBufferLockBaseAddress(image, kCVPixelBufferLock_ReadOnly);
        const auto *y_src  = static_cast<const uint8_t *>(CVPixelBufferGetBaseAddressOfPlane(image, 0));
        const auto *uv_src = static_cast<const uint8_t *>(CVPixelBufferGetBaseAddressOfPlane(image, 1));
        const size_t y_stride  = CVPixelBufferGetBytesPerRowOfPlane(image, 0);
        const size_t uv_stride = CVPixelBufferGetBytesPerRowOfPlane(image, 1);

        const uint32_t row_bytes = width_ * (is_10bit ? 2U : 1U);
        const uint32_t uv_rows = height_ / 2U;

        nv_cu_video_enc_frame_req req{};
        req.enc_id = enc_id_;
        req.pts = CMTIME_IS_NUMERIC(pts) ? static_cast<uint64_t>(pts.value) : frame_num_;
        req.duration = CMTIME_IS_NUMERIC(duration) ? static_cast<uint64_t>(duration.value) : 1ULL;
        req.in_y_pitch = row_bytes;
        req.in_uv_pitch = row_bytes;
        if (force_idr) req.enc_flags |= NV_VIDEO_ENC_FLAG_FORCE_IDR;

        std::vector<uint8_t> inline_in;
        std::vector<uint8_t> inline_out;
        uint8_t *dst_y = nullptr;
        uint8_t *dst_uv = nullptr;
        const size_t y_total = static_cast<size_t>(row_bytes) * height_;
        const size_t uv_total = static_cast<size_t>(row_bytes) * uv_rows;

        if (cma_va_ && y_total + uv_total <= in_frame_cap_) {
            req.cma_host_id = cma_host_id_;
            req.in_cma_off = 0;
            req.in_uv_off = y_total;
            req.out_cma_off = in_frame_cap_;
            req.out_cma_cap = static_cast<uint32_t>(out_bs_cap_);
            dst_y = static_cast<uint8_t *>(cma_va_);
            dst_uv = dst_y + y_total;
        } else {
            inline_in.resize(y_total + uv_total);
            inline_out.resize(4U << 20);
            req.cma_host_id = 0;
            req.in_cma_off = 0;
            req.in_uv_off = y_total;
            req.in_total_bytes = static_cast<uint32_t>(inline_in.size());
            req.out_cma_cap = static_cast<uint32_t>(inline_out.size());
            dst_y = inline_in.data();
            dst_uv = dst_y + y_total;
        }

        if (y_stride == row_bytes) {
            memcpy(dst_y, y_src, y_total);
        } else {
            for (uint32_t r = 0; r < height_; ++r) {
                memcpy(dst_y + static_cast<size_t>(r) * row_bytes, y_src + static_cast<size_t>(r) * y_stride, row_bytes);
            }
        }
        if (uv_stride == row_bytes) {
            memcpy(dst_uv, uv_src, uv_total);
        } else {
            for (uint32_t r = 0; r < uv_rows; ++r) {
                memcpy(dst_uv + static_cast<size_t>(r) * row_bytes, uv_src + static_cast<size_t>(r) * uv_stride, row_bytes);
            }
        }
        CVPixelBufferUnlockBaseAddress(image, kCVPixelBufferLock_ReadOnly);

        nv_cu_video_enc_frame_resp resp{};
        int cr = bridge().enc_frame(&req,
                                    inline_in.empty() ? nullptr : inline_in.data(),
                                    static_cast<uint32_t>(inline_in.size()),
                                    &resp,
                                    inline_out.empty() ? nullptr : inline_out.data(),
                                    static_cast<uint32_t>(inline_out.size()));
        if (cr != 0 || resp.nvenc_status != 0 || resp.bitstream_len == 0) {
            VTLOG("enc_frame failed: cu=%d nvenc=%d len=%u", cr, resp.nvenc_status, resp.bitstream_len);
            return kVTVideoEncoderMalfunctionErr;
        }

        const uint8_t *bs_ptr = req.cma_host_id
                                    ? (static_cast<const uint8_t *>(cma_va_) + req.out_cma_off)
                                    : inline_out.data();
        ++frame_num_;
        return emit_sample_buffer(vt_frame, pts, duration, bs_ptr, resp.bitstream_len, resp.is_keyframe != 0);
    }

    OSStatus emit_sample_buffer(void *vt_frame, CMTime pts, CMTime duration,
                                const uint8_t *annexb, size_t annexb_len, bool is_key) {
        const auto nals = scan_annexb_nals(annexb, annexb_len);
        size_t total_avcc = 0;
        for (const auto &n : nals) {
            const uint8_t b0 = annexb[n.offset];
            if (hevc_) {
                const uint8_t t = (b0 >> 1) & 0x3fU;
                if (t == 35) continue; /* skip AUD */
            } else {
                const uint8_t t = b0 & 0x1fU;
                if (t == 9) continue; /* skip AUD */
            }
            total_avcc += 4 + n.length;
        }
        if (total_avcc == 0) return kVTVideoEncoderMalfunctionErr;

        auto *mem = static_cast<uint8_t *>(malloc(total_avcc));
        if (!mem) return kVTAllocationFailedErr;

        uint8_t *w = mem;
        for (const auto &n : nals) {
            const uint8_t b0 = annexb[n.offset];
            if (hevc_) {
                if (((b0 >> 1) & 0x3fU) == 35) continue;
            } else {
                if ((b0 & 0x1fU) == 9) continue;
            }
            const uint32_t sz = static_cast<uint32_t>(n.length);
            w[0] = static_cast<uint8_t>(sz >> 24);
            w[1] = static_cast<uint8_t>(sz >> 16);
            w[2] = static_cast<uint8_t>(sz >> 8);
            w[3] = static_cast<uint8_t>(sz);
            memcpy(w + 4, annexb + n.offset, sz);
            w += 4 + sz;
        }

        CMBlockBufferRef block = nullptr;
        OSStatus st = CMBlockBufferCreateWithMemoryBlock(nullptr, mem, total_avcc, kCFAllocatorMalloc,
                                                         nullptr, 0, total_avcc, 0, &block);
        if (st != noErr) {
            free(mem);
            return st;
        }

        CMSampleTimingInfo timing{duration, pts, pts};
        CMSampleBufferRef sample = nullptr;
        st = CMSampleBufferCreateReady(nullptr, block, desc_, 1, 1, &timing, 1, &total_avcc, &sample);
        CFRelease(block);
        if (st != noErr) return st;

        CFArrayRef att_arr = CMSampleBufferGetSampleAttachmentsArray(sample, true);
        if (att_arr && CFArrayGetCount(att_arr) > 0) {
            auto *att = static_cast<CFMutableDictionaryRef>(const_cast<void *>(CFArrayGetValueAtIndex(att_arr, 0)));
            CFDictionarySetValue(att, kCMSampleAttachmentKey_NotSync, is_key ? kCFBooleanFalse : kCFBooleanTrue);
            CFDictionarySetValue(att, kCMSampleAttachmentKey_DependsOnOthers, is_key ? kCFBooleanFalse : kCFBooleanTrue);
        }

        VTEncoderSessionEmitEncodedFrame(session_, vt_frame, noErr, 0, sample);
        CFRelease(sample);
        return noErr;
    }

    const bool hevc_;
    std::mutex mtx_;
    void *session_ = nullptr;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint64_t enc_id_ = 0;
    uint64_t frame_num_ = 0;

    void *cma_va_ = nullptr;
    uint64_t cma_host_id_ = 0;
    size_t cma_bytes_ = 0;
    size_t in_frame_cap_ = 0;
    size_t out_bs_cap_ = 0;

    CMVideoFormatDescriptionRef desc_ = nullptr;

    double avg_bitrate_ = 0;
    double peak_bitrate_ = 0;
    double vbv_bits_ = 0;
    double vbv_peak_ = 0;
    double vbv_sec_ = 0;
    double quality_ = 0;
    double key_interval_ = 0;
    double key_seconds_ = 0;
    double fps_ = 0;
    uint32_t profile_ = 0;
    uint32_t primaries_ = 0;
    uint32_t transfer_ = 0;
    uint32_t matrix_ = 0;
    bool cbr_ = false;
    bool realtime_ = false;
    bool fast_ = false;
    bool cabac_ = true;
};

CFDictionaryRef supported_encoder_props() {
    static const CFDictionaryRef dict = [] {
        CFMutableDictionaryRef d = CFDictionaryCreateMutable(nullptr, 0,
                                                             &kCFTypeDictionaryKeyCallBacks,
                                                             &kCFTypeDictionaryValueCallBacks);
        auto add = [&](CFStringRef type, CFStringRef access, std::initializer_list<CFStringRef> keys) {
            const void *k[] = {kVTPropertyTypeKey, kVTPropertyReadWriteStatusKey};
            const void *v[] = {type, access};
            CFDictionaryRef spec = CFDictionaryCreate(nullptr, k, v, 2,
                                                      &kCFTypeDictionaryKeyCallBacks,
                                                      &kCFTypeDictionaryValueCallBacks);
            for (CFStringRef key : keys) CFDictionarySetValue(d, key, spec);
            CFRelease(spec);
        };
        add(kVTPropertyType_Number, kVTPropertyReadWriteStatus_ReadWrite,
            {kVTCompressionPropertyKey_AverageBitRate, kVTCompressionPropertyKey_ConstantBitRate,
             kVTCompressionPropertyKey_Quality, kVTCompressionPropertyKey_MaxKeyFrameInterval,
             kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration, kVTCompressionPropertyKey_ExpectedFrameRate,
             kVariableBitRate, kVbvMaxBitRate, kVbvDuration, kConstantQualityFactor});
        add(kVTPropertyType_Boolean, kVTPropertyReadWriteStatus_ReadWrite,
            {kVTCompressionPropertyKey_RealTime, kVTCompressionPropertyKey_AllowFrameReordering,
             kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality});
        add(kVTPropertyType_Enumeration, kVTPropertyReadWriteStatus_ReadWrite,
            {kVTCompressionPropertyKey_ProfileLevel, kVTCompressionPropertyKey_H264EntropyMode,
             kVTCompressionPropertyKey_DataRateLimits, kVTCompressionPropertyKey_ColorPrimaries,
             kVTCompressionPropertyKey_TransferFunction, kVTCompressionPropertyKey_YCbCrMatrix});
        add(kVTPropertyType_Number, kVTPropertyReadWriteStatus_ReadOnly,
            {kVTCompressionPropertyKey_NumberOfPendingFrames});
        add(kVTPropertyType_Boolean, kVTPropertyReadWriteStatus_ReadOnly,
            {kVTCompressionPropertyKey_UsingHardwareAcceleratedVideoEncoder});
        return d;
    }();
    return dict;
}

const Aligned<CMBaseClass> kEncBase = {{}, {
    1, sizeof(NVGPUEncoder *), nullptr,
    [](CMBaseObjectRef o) -> OSStatus {
        if (auto *e = derived_self<NVGPUEncoder>(o)) e->stop();
        return noErr;
    },
    [](CMBaseObjectRef o) {
        delete derived_self<NVGPUEncoder>(o);
        derived_self<NVGPUEncoder>(o) = nullptr;
    },
    [](CMBaseObjectRef) -> CFStringRef { return CFSTR("NVGPU Blackwell NVENC Video Encoder"); },
    [](CMBaseObjectRef o, CFStringRef key, CFAllocatorRef, void *out) -> OSStatus {
        CFTypeRef v = derived_self<NVGPUEncoder>(o)->copy(key);
        *static_cast<CFTypeRef *>(out) = v;
        return v ? OSStatus(noErr) : OSStatus(kVTPropertyNotSupportedErr);
    },
    [](CMBaseObjectRef o, CFStringRef key, CFTypeRef v) -> OSStatus {
        return derived_self<NVGPUEncoder>(o)->set(key, v);
    },
    nullptr, nullptr}};

const Aligned<EncoderClass> kEncClass = {{}, {
    1,
    [](CMBaseObjectRef o, void *session, CMVideoDimensions sz) -> OSStatus {
        return derived_self<NVGPUEncoder>(o)->start(session, sz);
    },
    [](CMBaseObjectRef o, void *frame, CVImageBufferRef img, CMTime pts, CMTime dur,
       CFDictionaryRef opts, VTEncodeInfoFlags *fl) -> OSStatus {
        return derived_self<NVGPUEncoder>(o)->encode(frame, img, pts, dur, opts, fl);
    },
    [](CMBaseObjectRef o, CMTime) -> OSStatus {
        return derived_self<NVGPUEncoder>(o)->complete();
    },
    [](CMBaseObjectRef, CFDictionaryRef *out) -> OSStatus {
        *out = static_cast<CFDictionaryRef>(CFRetain(supported_encoder_props()));
        return noErr;
    },
    {}}};

const EncoderVTable kEncVTable = {nullptr, &kEncBase.table, &kEncClass.table};

OSStatus create_encoder(FourCharCode codec, CFAllocatorRef allocator, CMBaseObjectRef *out) {
    OSStatus st = CMDerivedObjectCreate(allocator, &kEncVTable, VTVideoEncoderGetClassID(), out);
    if (st == noErr) {
        derived_self<NVGPUEncoder>(*out) = new NVGPUEncoder(codec == kCMVideoCodecType_HEVC);
    }
    return st;
}

/* ============================================================================
 * VideoToolbox Hardware Decoder (Blackwell 6th-Gen NVDEC / CUVID)
 * ============================================================================ */
class NVGPUDecoder {
public:
    explicit NVGPUDecoder(bool hevc) : hevc_(hevc) {}
    ~NVGPUDecoder() { stop(); }

    OSStatus start(void *session, CMVideoFormatDescriptionRef description) {
        std::lock_guard<std::mutex> lock(mtx_);
        stop_locked();
        session_ = session;

        CMVideoDimensions dims = CMVideoFormatDescriptionGetDimensions(description);
        if (dims.width < 16 || dims.height < 16 || dims.width > 8192 || dims.height > 8192) {
            return kVTVideoDecoderUnsupportedDataFormatErr;
        }
        width_ = static_cast<uint32_t>(dims.width);
        height_ = static_cast<uint32_t>(dims.height);
        full_range_ = (CMFormatDescriptionGetExtension(description, kCMFormatDescriptionExtension_FullRangeVideo) == kCFBooleanTrue);
        bit_depth_ = detect_bit_depth(description);

        /* Extract AVCC (SPS/PPS) or HVCC (VPS/SPS/PPS) into Annex-B extradata */
        extradata_.clear();
        size_t param_count = 1;
        for (size_t i = 0; i < param_count; ++i) {
            const uint8_t *ps = nullptr;
            size_t ps_len = 0;
            OSStatus st = hevc_
                              ? CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(description, i, &ps, &ps_len, &param_count, &nal_len_bytes_)
                              : CMVideoFormatDescriptionGetH264ParameterSetAtIndex(description, i, &ps, &ps_len, &param_count, &nal_len_bytes_);
            if (st != noErr) {
                VTLOG("Decoder missing parameter sets: %d", int(st));
                return st;
            }
            if (ps && ps_len > 0) {
                static const uint8_t kStartCode[4] = {0, 0, 0, 1};
                extradata_.insert(extradata_.end(), kStartCode, kStartCode + 4);
                extradata_.insert(extradata_.end(), ps, ps + ps_len);
            }
        }

        OSStatus pool_st = configure_pool_locked(width_, height_, bit_depth_);
        if (pool_st != noErr) return pool_st;

        nv_cu_video_dec_open_req req{};
        req.codec = hevc_ ? NV_VIDEO_CODEC_HEVC : NV_VIDEO_CODEC_H264;
        req.order_mode = NV_VIDEO_DEC_ORDER_DECODE;
        req.width = width_;
        req.height = height_;
        req.bit_depth = bit_depth_;
        req.extradata_len = static_cast<uint32_t>(extradata_.size());

        nv_cu_video_dec_open_resp resp{};
        int cr = bridge().dec_open(&req, extradata_.empty() ? nullptr : extradata_.data(), &resp);
        if (cr != 0 || !resp.dec_id) {
            VTLOG("dec_open failed: cu=%d", cr);
            return kVTVideoDecoderNotAvailableNowErr;
        }
        dec_id_ = resp.dec_id;

        if (description_) CFRelease(description_);
        description_ = static_cast<CMVideoFormatDescriptionRef>(CFRetain(description));

        /* Allocate reusable zero-copy CMA slab (4 MiB packet + output surface) */
        const size_t max_w = std::max<size_t>(width_, 4096U);
        const size_t max_h = std::max<size_t>(height_, 2304U);
        pkt_cap_ = 4U << 20;
        out_cap_ = ((size_t)width_ * 2U + 128U) * ((size_t)height_ + 64U) * 3U / 2U + (1U << 20);
        if (width_ <= 4096 && height_ <= 2304) {
            out_cap_ = std::max(out_cap_, (max_w * 2U) * max_h * 3U / 2U);
        }
        cma_bytes_ = pkt_cap_ + out_cap_;
        if (bridge().cma_alloc(cma_bytes_, &cma_va_, &cma_host_id_) != 0) {
            cma_va_ = nullptr;
            cma_host_id_ = 0;
            cma_bytes_ = 0;
        }

        need_extradata_prefix_ = true;
        VTLOG("Opened Blackwell NVDEC %s %ux%u (%u-bit, cma=%llu KiB)",
              hevc_ ? "HEVC" : "H.264", width_, height_, bit_depth_,
              static_cast<unsigned long long>(cma_bytes_ >> 10));
        return noErr;
    }

    OSStatus decode(void *vt_frame, CMSampleBufferRef sample, VTDecodeFrameFlags flags, VTDecodeInfoFlags *info) {
        std::lock_guard<std::mutex> lock(mtx_);
        if (info) *info = 0;
        if (!dec_id_ || !sample) {
            VTDecoderSessionEmitDecodedFrame(session_, vt_frame, kVTVideoDecoderBadDataErr, 0, nullptr);
            return noErr;
        }

        bool reset = (CMGetAttachment(sample, kCMSampleBufferAttachmentKey_ResetDecoderBeforeDecoding, nullptr) == kCFBooleanTrue);
        if (reset) need_extradata_prefix_ = true;

        CMBlockBufferRef block = CMSampleBufferGetDataBuffer(sample);
        const size_t raw_len = block ? CMBlockBufferGetDataLength(block) : 0;
        if (!block || raw_len == 0) {
            VTDecoderSessionEmitDecodedFrame(session_, vt_frame, kVTVideoDecoderBadDataErr, 0, nullptr);
            return noErr;
        }
        sample_tmp_.resize(raw_len);
        if (CMBlockBufferCopyDataBytes(block, 0, raw_len, sample_tmp_.data()) != noErr) {
            VTDecoderSessionEmitDecodedFrame(session_, vt_frame, kVTVideoDecoderBadDataErr, 0, nullptr);
            return noErr;
        }

        /* Convert length-prefixed AVCC/HVCC NAL units into Annex-B */
        annexb_tmp_.clear();
        if (need_extradata_prefix_ && !extradata_.empty()) {
            annexb_tmp_.insert(annexb_tmp_.end(), extradata_.begin(), extradata_.end());
            need_extradata_prefix_ = false;
        }

        const size_t lb = (nal_len_bytes_ >= 1 && nal_len_bytes_ <= 4) ? static_cast<size_t>(nal_len_bytes_) : 4U;
        for (size_t at = 0; at + lb <= sample_tmp_.size();) {
            size_t nlen = 0;
            for (size_t k = 0; k < lb; ++k) nlen = (nlen << 8) | sample_tmp_[at++];
            if (nlen > sample_tmp_.size() - at) nlen = sample_tmp_.size() - at;
            if (nlen > 0) {
                static const uint8_t kSC[4] = {0, 0, 0, 1};
                annexb_tmp_.insert(annexb_tmp_.end(), kSC, kSC + 4);
                annexb_tmp_.insert(annexb_tmp_.end(), sample_tmp_.data() + at, sample_tmp_.data() + at + nlen);
            }
            at += nlen;
        }
        /* Append an Access Unit Delimiter / EOS padding start code so CUVID parser flushes immediately */
        if (hevc_) {
            static const uint8_t kHevcAud[7] = {0, 0, 0, 1, 0x46, 0x01, 0x50};
            annexb_tmp_.insert(annexb_tmp_.end(), kHevcAud, kHevcAud + sizeof(kHevcAud));
        } else {
            static const uint8_t kH264Aud[6] = {0, 0, 0, 1, 0x09, 0xf0};
            annexb_tmp_.insert(annexb_tmp_.end(), kH264Aud, kH264Aud + sizeof(kH264Aud));
        }

        CMTime pts_t = CMSampleBufferGetPresentationTimeStamp(sample);
        nv_cu_video_dec_pkt_req req{};
        req.dec_id = dec_id_;
        req.pts = CMTIME_IS_NUMERIC(pts_t) ? pts_t.value : 0;
        req.pkt_len = static_cast<uint32_t>(annexb_tmp_.size());
        req.pkt_flags = NV_VIDEO_DEC_PKT_ENDOFPIC | (reset ? NV_VIDEO_DEC_PKT_DISCONTINUITY : 0U);

        std::vector<uint8_t> inline_out;
        if (cma_va_ && annexb_tmp_.size() <= pkt_cap_) {
            memcpy(cma_va_, annexb_tmp_.data(), annexb_tmp_.size());
            req.cma_host_id = cma_host_id_;
            req.pkt_cma_off = 0;
            req.out_cma_off = pkt_cap_;
            req.out_cma_cap = static_cast<uint32_t>(out_cap_);
        } else {
            const size_t fallback_cap = static_cast<size_t>(width_) * height_ * 3U + (1U << 20);
            inline_out.resize(fallback_cap);
            req.cma_host_id = 0;
            req.out_cma_cap = static_cast<uint32_t>(inline_out.size());
        }

        nv_cu_video_dec_frame_resp resp{};
        int cr = bridge().dec_packet(&req,
                                     req.cma_host_id ? nullptr : annexb_tmp_.data(),
                                     &resp,
                                     inline_out.empty() ? nullptr : inline_out.data(),
                                     static_cast<uint32_t>(inline_out.size()));
        if (cr != 0) {
            VTLOG("dec_packet failed: cu=%d", cr);
            VTDecoderSessionEmitDecodedFrame(session_, vt_frame, kVTVideoDecoderMalfunctionErr, 0, nullptr);
            return noErr;
        }

        if (!resp.got_frame) {
            VTDecoderSessionEmitDecodedFrame(session_, vt_frame, noErr, kVTDecodeInfo_FrameDropped, nullptr);
            return noErr;
        }

        const bool want_output = !(flags & kVTDecodeFrame_DoNotOutputFrame);
        CVPixelBufferRef pix = nullptr;
        OSStatus emit_st = noErr;
        if (want_output) {
            const uint8_t *frame_base = req.cma_host_id
                                            ? (static_cast<const uint8_t *>(cma_va_) + req.out_cma_off)
                                            : inline_out.data();
            emit_st = materialize_pixel_buffer_locked(resp, frame_base, pix);
        }

        VTDecoderSessionEmitDecodedFrame(session_, vt_frame, emit_st, 0, pix);
        if (pix) CVPixelBufferRelease(pix);
        return noErr;
    }

    OSStatus finish() {
        return noErr;
    }

    void stop() {
        std::lock_guard<std::mutex> lock(mtx_);
        stop_locked();
    }

private:
    void stop_locked() {
        if (dec_id_) {
            bridge().dec_close(dec_id_);
            dec_id_ = 0;
        }
        if (cma_va_) {
            bridge().cma_free(cma_va_);
            cma_va_ = nullptr;
            cma_host_id_ = 0;
            cma_bytes_ = 0;
        }
        if (description_) {
            CFRelease(description_);
            description_ = nullptr;
        }
    }

    uint32_t detect_bit_depth(CMVideoFormatDescriptionRef desc) const {
        if (!hevc_) return 8U;
        if (CFTypeRef bpc = CMFormatDescriptionGetExtension(desc, CFSTR("BitsPerComponent"))) {
            double d = cf_to_double(bpc);
            if (d >= 10.0) return 10U;
        }
        /* Inspect ISO/IEC 14496-15 hvcC atom byte 17 (bitDepthLumaMinus8 & 0x7) */
        if (CFTypeRef atoms = CMFormatDescriptionGetExtension(desc, kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms)) {
            if (CFGetTypeID(atoms) == CFDictionaryGetTypeID()) {
                CFTypeRef hvcc = CFDictionaryGetValue(static_cast<CFDictionaryRef>(atoms), CFSTR("hvcC"));
                if (hvcc && CFGetTypeID(hvcc) == CFDataGetTypeID()) {
                    CFDataRef data = static_cast<CFDataRef>(hvcc);
                    if (CFDataGetLength(data) >= 18) {
                        const uint8_t *b = CFDataGetBytePtr(data);
                        uint32_t bd = 8U + (b[17] & 0x7U);
                        if (bd >= 10U) return 10U;
                    }
                }
            }
        }
        return 8U;
    }

    OSStatus configure_pool_locked(uint32_t w, uint32_t h, uint32_t bd) {
        if (pool_configured_ && pool_w_ == w && pool_h_ == h && pool_bd_ == bd) return noErr;
        const int pfmt = (bd > 8U)
                             ? (full_range_ ? kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
                                            : kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange)
                             : (full_range_ ? kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                                            : kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange);
        const int vals[3] = {pfmt, static_cast<int>(w), static_cast<int>(h)};
        CFTypeRef nums[3]{};
        for (int i = 0; i < 3; ++i) nums[i] = CFNumberCreate(nullptr, kCFNumberIntType, &vals[i]);
        CFDictionaryRef empty_io = CFDictionaryCreate(nullptr, nullptr, nullptr, 0,
                                                      &kCFTypeDictionaryKeyCallBacks,
                                                      &kCFTypeDictionaryValueCallBacks);
        const void *keys[4] = {kCVPixelBufferPixelFormatTypeKey, kCVPixelBufferWidthKey,
                               kCVPixelBufferHeightKey, kCVPixelBufferIOSurfacePropertiesKey};
        const void *vs[4] = {nums[0], nums[1], nums[2], empty_io};
        CFDictionaryRef attrs = CFDictionaryCreate(nullptr, keys, vs, 4,
                                                   &kCFTypeDictionaryKeyCallBacks,
                                                   &kCFTypeDictionaryValueCallBacks);
        OSStatus st = VTDecoderSessionSetPixelBufferAttributes(session_, attrs);
        CFRelease(attrs);
        CFRelease(empty_io);
        for (CFTypeRef n : nums) CFRelease(n);
        if (st == noErr) {
            pool_configured_ = true;
            pool_w_ = w;
            pool_h_ = h;
            pool_bd_ = bd;
        }
        return st;
    }

    OSStatus materialize_pixel_buffer_locked(const nv_cu_video_dec_frame_resp &resp,
                                             const uint8_t *src_base,
                                             CVPixelBufferRef &out_pix) {
        const uint32_t out_w = resp.crop_width ? resp.crop_width : width_;
        const uint32_t out_h = resp.crop_height ? resp.crop_height : height_;
        const uint32_t out_bd = resp.bit_depth ? resp.bit_depth : bit_depth_;

        OSStatus st = configure_pool_locked(out_w, out_h, out_bd);
        if (st != noErr) return st;

        CVPixelBufferPoolRef pool = VTDecoderSessionGetPixelBufferPool(session_);
        if (!pool) return kVTAllocationFailedErr;
        st = CVPixelBufferPoolCreatePixelBuffer(nullptr, pool, &out_pix);
        if (st != noErr || !out_pix) return st ? st : OSStatus(kVTAllocationFailedErr);

        CVPixelBufferLockBaseAddress(out_pix, 0);
        auto *dst_y  = static_cast<uint8_t *>(CVPixelBufferGetBaseAddressOfPlane(out_pix, 0));
        auto *dst_uv = static_cast<uint8_t *>(CVPixelBufferGetBaseAddressOfPlane(out_pix, 1));
        const size_t dst_y_stride  = CVPixelBufferGetBytesPerRowOfPlane(out_pix, 0);
        const size_t dst_uv_stride = CVPixelBufferGetBytesPerRowOfPlane(out_pix, 1);

        const uint32_t bpp = (out_bd > 8U) ? 2U : 1U;
        const size_t row_bytes = static_cast<size_t>(out_w) * bpp;
        const size_t src_pitch = resp.pitch;
        const uint8_t *src_y = src_base + static_cast<size_t>(resp.crop_top) * src_pitch +
                               static_cast<size_t>(resp.crop_left) * bpp;
        const uint8_t *src_uv = src_base + resp.luma_bytes +
                                static_cast<size_t>(resp.crop_top / 2U) * src_pitch +
                                static_cast<size_t>(resp.crop_left) * bpp;
        const uint32_t uv_rows = out_h / 2U;

        const uint32_t threads = (out_h >= 720U) ? 4U : 1U;
        dispatch_apply(threads, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            const uint32_t y0 = static_cast<uint32_t>((tid * out_h) / threads);
            const uint32_t y1 = static_cast<uint32_t>(((tid + 1) * out_h) / threads);
            for (uint32_t r = y0; r < y1; ++r) {
                memcpy(dst_y + static_cast<size_t>(r) * dst_y_stride,
                       src_y + static_cast<size_t>(r) * src_pitch, row_bytes);
            }
            const uint32_t c0 = static_cast<uint32_t>((tid * uv_rows) / threads);
            const uint32_t c1 = static_cast<uint32_t>(((tid + 1) * uv_rows) / threads);
            for (uint32_t r = c0; r < c1; ++r) {
                memcpy(dst_uv + static_cast<size_t>(r) * dst_uv_stride,
                       src_uv + static_cast<size_t>(r) * src_pitch, row_bytes);
            }
        });

        CVPixelBufferUnlockBaseAddress(out_pix, 0);

        if (description_) {
            const struct {
                CFStringRef from;
                CFStringRef to;
            } kCopyAttachments[] = {
                {kCMFormatDescriptionExtension_ColorPrimaries, kCVImageBufferColorPrimariesKey},
                {kCMFormatDescriptionExtension_TransferFunction, kCVImageBufferTransferFunctionKey},
                {kCMFormatDescriptionExtension_YCbCrMatrix, kCVImageBufferYCbCrMatrixKey},
                {kCMFormatDescriptionExtension_ChromaLocationTopField, kCVImageBufferChromaLocationTopFieldKey},
                {kCMFormatDescriptionExtension_PixelAspectRatio, kCVImageBufferPixelAspectRatioKey},
            };
            for (const auto &a : kCopyAttachments) {
                if (CFTypeRef v = CMFormatDescriptionGetExtension(description_, a.from)) {
                    CVBufferSetAttachment(out_pix, a.to, v, kCVAttachmentMode_ShouldPropagate);
                }
            }
        }
        return noErr;
    }

    const bool hevc_;
    std::mutex mtx_;
    void *session_ = nullptr;
    CMVideoFormatDescriptionRef description_ = nullptr;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t bit_depth_ = 8;
    bool full_range_ = false;
    int nal_len_bytes_ = 4;

    bool pool_configured_ = false;
    uint32_t pool_w_ = 0;
    uint32_t pool_h_ = 0;
    uint32_t pool_bd_ = 0;

    uint64_t dec_id_ = 0;
    bool need_extradata_prefix_ = true;
    std::vector<uint8_t> extradata_;
    std::vector<uint8_t> sample_tmp_;
    std::vector<uint8_t> annexb_tmp_;

    void *cma_va_ = nullptr;
    uint64_t cma_host_id_ = 0;
    size_t cma_bytes_ = 0;
    size_t pkt_cap_ = 0;
    size_t out_cap_ = 0;
};

const Aligned<CMBaseClass> kDecBase = {{}, {
    1, sizeof(NVGPUDecoder *), nullptr,
    [](CMBaseObjectRef o) -> OSStatus {
        if (auto *d = derived_self<NVGPUDecoder>(o)) d->stop();
        return noErr;
    },
    [](CMBaseObjectRef o) {
        delete derived_self<NVGPUDecoder>(o);
        derived_self<NVGPUDecoder>(o) = nullptr;
    },
    [](CMBaseObjectRef) -> CFStringRef { return CFSTR("NVGPU Blackwell NVDEC Video Decoder"); },
    [](CMBaseObjectRef, CFStringRef key, CFAllocatorRef, void *out) -> OSStatus {
        if (!CFEqual(key, kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder)) {
            return kVTPropertyNotSupportedErr;
        }
        *static_cast<CFTypeRef *>(out) = CFRetain(kCFBooleanTrue);
        return noErr;
    },
    [](CMBaseObjectRef, CFStringRef key, CFTypeRef) -> OSStatus {
        return CFEqual(key, kVTDecompressionPropertyKey_RealTime)
                   ? OSStatus(noErr)
                   : OSStatus(kVTPropertyNotSupportedErr);
    },
    nullptr, nullptr}};

const Aligned<DecoderClass> kDecClass = {{}, {
    1,
    [](CMBaseObjectRef o, void *session, CMVideoFormatDescriptionRef d) -> OSStatus {
        return derived_self<NVGPUDecoder>(o)->start(session, d);
    },
    [](CMBaseObjectRef o, void *frame, CMSampleBufferRef sample,
       VTDecodeFrameFlags fl, VTDecodeInfoFlags *info) -> OSStatus {
        return derived_self<NVGPUDecoder>(o)->decode(frame, sample, fl, info);
    },
    nullptr, nullptr, nullptr, nullptr,
    [](CMBaseObjectRef o) -> OSStatus {
        return derived_self<NVGPUDecoder>(o)->finish();
    },
    {}}};

const DecoderVTable kDecVTable = {nullptr, &kDecBase.table, &kDecClass.table};

OSStatus create_decoder(FourCharCode codec, CFAllocatorRef allocator, CMBaseObjectRef *out) {
    OSStatus st = CMDerivedObjectCreate(allocator, &kDecVTable, VTVideoDecoderGetClassID(), out);
    if (st == noErr) {
        derived_self<NVGPUDecoder>(*out) = new NVGPUDecoder(codec == kCMVideoCodecType_HEVC);
    }
    return st;
}

/* Strip redundant OpenGL texture compatibility flags requested by FFmpeg so VideoToolbox
 * hands back our IOSurface-backed CVPixelBuffer directly without an extra software copy. */
OSStatus interposed_VTDecompressionSessionCreate(CFAllocatorRef allocator,
                                                 CMVideoFormatDescriptionRef format,
                                                 CFDictionaryRef specification,
                                                 CFDictionaryRef dstImageAttrs,
                                                 const VTDecompressionOutputCallbackRecord *outputCallback,
                                                 VTDecompressionSessionRef *outSession) {
    CFMutableDictionaryRef trimmed = dstImageAttrs ? CFDictionaryCreateMutableCopy(nullptr, 0, dstImageAttrs) : nullptr;
    if (trimmed) {
        CFDictionaryRemoveValue(trimmed, CFSTR("IOSurfaceOpenGLTextureCompatibility"));
        CFDictionaryRemoveValue(trimmed, CFSTR("OpenGLCompatibility"));
    }
    OSStatus st = VTDecompressionSessionCreate(allocator, format, specification,
                                               trimmed ? trimmed : dstImageAttrs,
                                               outputCallback, outSession);
    if (trimmed) CFRelease(trimmed);
    return st;
}

__attribute__((used, section("__DATA,__interpose")))
const struct {
    const void *replacement;
    const void *original;
} kVTDecompressInterpose = {
    reinterpret_cast<const void *>(&interposed_VTDecompressionSessionCreate),
    reinterpret_cast<const void *>(&VTDecompressionSessionCreate),
};

/* ============================================================================
 * Automatic Registration Constructor
 * ============================================================================ */
__attribute__((constructor))
void register_nvgpu_videotoolbox() {
    const char *off = getenv("NVGPU_VIDEO_DISABLE");
    if (off && strcmp(off, "1") == 0) return;

    const auto &b = bridge();
    if (!b.valid()) {
        VTLOG("libcuda.dylib video bridge symbols unavailable; skipping VideoToolbox registration");
        return;
    }

    nv_cu_pro_caps_resp caps{};
    if (b.query_caps(0, 0, &caps) != 0) {
        VTLOG("nv-vm not active; falling back to system VideoToolbox codecs");
        return;
    }

    const int rating = 1200;
    CFNumberRef rate_num = CFNumberCreate(nullptr, kCFNumberIntType, &rating);

    if (caps.flags & NV_PRO_CAP_NVENC) {
        const struct {
            FourCharCode codec;
            CFStringRef id;
            CFStringRef name;
        } kEncoders[] = {
            {kCMVideoCodecType_H264, CFSTR("com.nvgpu.videotoolbox.encoder.h264"), CFSTR("NVGPU Blackwell H.264")},
            {kCMVideoCodecType_HEVC, CFSTR("com.nvgpu.videotoolbox.encoder.hevc"), CFSTR("NVGPU Blackwell HEVC")},
        };
        for (const auto &e : kEncoders) {
            const void *k[] = {CFSTR("CMClassImplementationID"), CFSTR("CMClassImplementationName"),
                               CFSTR("VTRating"), CFSTR("VTIsHardwareAccelerated")};
            const void *v[] = {e.id, e.name, rate_num, kCFBooleanTrue};
            CFDictionaryRef info = CFDictionaryCreate(nullptr, k, v, 4,
                                                      &kCFTypeDictionaryKeyCallBacks,
                                                      &kCFTypeDictionaryValueCallBacks);
            OSStatus st = VTRegisterVideoEncoderWithInfo(e.codec, info, reinterpret_cast<void *>(&create_encoder));
            VTLOG("Registered NVENC %s encoder (status=%d)",
                  e.codec == kCMVideoCodecType_HEVC ? "HEVC" : "H.264", int(st));
            CFRelease(info);
        }
    }

    if (caps.flags & NV_PRO_CAP_NVCUVID) {
        using WithInfoFn = OSStatus (*)(FourCharCode, CFDictionaryRef, void *);
        const auto reg_with_info = reinterpret_cast<WithInfoFn>(dlsym(RTLD_DEFAULT, "VTRegisterVideoDecoderWithInfo"));
        const struct {
            FourCharCode codec;
            CFStringRef id;
            CFStringRef name;
        } kDecoders[] = {
            {kCMVideoCodecType_H264, CFSTR("com.nvgpu.videotoolbox.decoder.h264"), CFSTR("NVGPU Blackwell H.264 Decoder")},
            {kCMVideoCodecType_HEVC, CFSTR("com.nvgpu.videotoolbox.decoder.hevc"), CFSTR("NVGPU Blackwell HEVC Decoder")},
        };
        for (const auto &d : kDecoders) {
            const void *k[] = {CFSTR("CMClassImplementationID"), CFSTR("CMClassImplementationName"),
                               CFSTR("VTRating"), CFSTR("VTIsHardwareAccelerated")};
            const void *v[] = {d.id, d.name, rate_num, kCFBooleanTrue};
            CFDictionaryRef info = CFDictionaryCreate(nullptr, k, v, 4,
                                                      &kCFTypeDictionaryKeyCallBacks,
                                                      &kCFTypeDictionaryValueCallBacks);
            OSStatus st = reg_with_info
                              ? reg_with_info(d.codec, info, reinterpret_cast<void *>(&create_decoder))
                              : VTRegisterVideoDecoder(d.codec, reinterpret_cast<void *>(&create_decoder));
            VTLOG("Registered NVDEC %s decoder (status=%d)",
                  d.codec == kCMVideoCodecType_HEVC ? "HEVC" : "H.264", int(st));
            CFRelease(info);
        }
    }

    CFRelease(rate_num);
}

} // namespace
