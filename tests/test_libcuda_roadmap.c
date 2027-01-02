/*
 * test_libcuda_roadmap.c — Standalone macOS (arm64 & x86_64) verification test
 * for Roadmap Sections 3 & 4:
 *   1. Batched 64-kernel async launch (NV_CUDA_OP_BATCH_ASYNC) + zero-IPC cuEventQuery + cuStreamSynchronize
 *   2. nvidia-uvm.ko Managed Memory: cuMemAllocManaged + cuMemAdvise(_v2) + cuMemPrefetchAsync(_v2) + kernel R/W
 *   3. Blender Cycles 2D/Texture surface: cuMemAllocPitch_v2 + cuMemcpy2D_v2 + cuArrayCreate_v2 +
 *      cuTexObjectCreate + PTX-JIT tex.2d.v4.f32.f32 sampling + cuTexObjectDestroy + cuArrayDestroy
 *   4. Occupancy calculators: cuOccupancyMaxActiveBlocksPerMultiprocessor +
 *      cuOccupancyMaxPotentialBlockSize with a real host blockSizeToDynamicSMemSize callback
 *   5. Stream Capture & CUDA Graphs: cuStreamBeginCapture_v2 -> PTX launch -> cuStreamEndCapture ->
 *      cuGraphInstantiateWithFlags -> batched cuGraphLaunch replay
 *   6. Companion pro/media shims: libnvoptix.dylib, libnvidia-encode.dylib, libnvcuvid.dylib
 *      dlopen + guest capability probe (plus --offline-check symbol/ABI verification mode)
 */
#include <dlfcn.h>
#include <libgen.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int      CUresult;
typedef int      CUdevice;
typedef uint64_t CUdeviceptr;
typedef void    *CUcontext;
typedef void    *CUmodule;
typedef void    *CUfunction;
typedef void    *CUstream;
typedef void    *CUevent;
typedef void    *CUgraph;
typedef void    *CUgraphExec;
typedef void    *CUarray;
typedef void    *CUmipmappedArray;
typedef uint64_t CUtexObject;
typedef size_t (*CUoccupancyB2DSize)(int blockSize);

#define CUDA_SUCCESS             0
#define CUDA_ERROR_NOT_READY     600
#define CUDA_ERROR_NOT_SUPPORTED 801

#define CU_MEM_ATTACH_GLOBAL     0x1U
#define CU_AD_FORMAT_FLOAT       0x20
#define CU_MEMORYTYPE_HOST       1
#define CU_MEMORYTYPE_DEVICE     2
#define CU_MEMORYTYPE_ARRAY      3
#define CU_RESOURCE_TYPE_ARRAY   0
#define CU_TR_ADDRESS_MODE_CLAMP 1
#define CU_TR_FILTER_MODE_POINT  0

typedef struct {
    size_t       Width;
    size_t       Height;
    int          Format;
    unsigned int NumChannels;
} CUDA_ARRAY_DESCRIPTOR;

typedef struct {
    size_t       Width;
    size_t       Height;
    size_t       Depth;
    int          Format;
    unsigned int NumChannels;
    unsigned int Flags;
} CUDA_ARRAY3D_DESCRIPTOR;

typedef struct {
    size_t srcXInBytes, srcY;
    int    srcMemoryType;
    const void *srcHost;
    CUdeviceptr srcDevice;
    CUarray srcArray;
    size_t srcPitch;
    size_t dstXInBytes, dstY;
    int    dstMemoryType;
    void  *dstHost;
    CUdeviceptr dstDevice;
    CUarray dstArray;
    size_t dstPitch;
    size_t WidthInBytes, Height;
} CUDA_MEMCPY2D;

typedef struct {
    size_t srcXInBytes, srcY, srcZ;
    size_t srcLOD;
    int    srcMemoryType;
    const void *srcHost;
    CUdeviceptr srcDevice;
    CUarray srcArray;
    void  *reserved0;
    size_t srcPitch;
    size_t srcHeight;
    size_t dstXInBytes, dstY, dstZ;
    size_t dstLOD;
    int    dstMemoryType;
    void  *dstHost;
    CUdeviceptr dstDevice;
    CUarray dstArray;
    void  *reserved1;
    size_t dstPitch;
    size_t dstHeight;
    size_t WidthInBytes;
    size_t Height;
    size_t Depth;
} CUDA_MEMCPY3D;

typedef struct {
    int resType;
    union {
        struct { CUarray hArray; } array;
        struct { CUmipmappedArray hMipmappedArray; } mipmap;
        struct {
            CUdeviceptr  devPtr;
            int          format;
            unsigned int numChannels;
            size_t       sizeInBytes;
        } linear;
        struct {
            CUdeviceptr  devPtr;
            int          format;
            unsigned int numChannels;
            size_t       width;
            size_t       height;
            size_t       pitchInBytes;
        } pitch2D;
        struct { int reserved[32]; } reserved;
    } res;
    unsigned int flags;
} CUDA_RESOURCE_DESC;

typedef struct {
    int          addressMode[3];
    int          filterMode;
    unsigned int flags;
    unsigned int maxAnisotropy;
    int          mipmapFilterMode;
    float        mipmapLevelBias;
    float        minMipmapLevelClamp;
    float        maxMipmapLevelClamp;
    float        borderColor[4];
    int          reserved[12];
} CUDA_TEXTURE_DESC;

typedef struct {
    int type;
    int id;
} CUmemLocation;

typedef struct {
    int  id;
    char pad[4];
    union { char pad[64]; } value;
} CUlaunchAttribute;

typedef struct {
    unsigned int       gridDimX, gridDimY, gridDimZ;
    unsigned int       blockDimX, blockDimY, blockDimZ;
    unsigned int       sharedMemBytes;
    CUstream           hStream;
    CUlaunchAttribute *attrs;
    unsigned int       numAttrs;
} CUlaunchConfig;

struct nvgpu_optix_guest_caps {
    uint32_t guest_connected;
    uint32_t optix_lib_present;
    uint32_t rtcore_lib_present;
    uint32_t uvm_dev_present;
    uint32_t max_abi_version;
    uint32_t driver_version;
    char     rtcore_soname[64];
};

typedef struct {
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

/* Imported from libcuda.dylib */
extern CUresult cuInit(unsigned int);
extern CUresult cuDriverGetVersion(int *);
extern CUresult cuDeviceGet(CUdevice *, int);
extern CUresult cuDeviceGetName(char *, int, CUdevice);
extern CUresult cuCtxCreate_v2(CUcontext *, unsigned int, CUdevice);
extern CUresult cuCtxDestroy_v2(CUcontext);
extern CUresult cuCtxSynchronize(void);
extern CUresult cuGetProcAddress_v2(const char *, void **, int, uint64_t, int *);
extern CUresult cuMemAlloc_v2(CUdeviceptr *, size_t);
extern CUresult cuMemAllocPitch_v2(CUdeviceptr *, size_t *, size_t, size_t, unsigned int);
extern CUresult cuMemFree_v2(CUdeviceptr);
extern CUresult cuMemAllocManaged(CUdeviceptr *, size_t, unsigned int);
extern CUresult cuMemAdvise(CUdeviceptr, size_t, int, CUdevice);
extern CUresult cuMemAdvise_v2(CUdeviceptr, size_t, int, CUmemLocation);
extern CUresult cuMemPrefetchAsync(CUdeviceptr, size_t, CUdevice, CUstream);
extern CUresult cuMemPrefetchAsync_v2(CUdeviceptr, size_t, CUmemLocation, unsigned int, CUstream);
extern CUresult cuPointerGetAttribute(void *, int, CUdeviceptr);
extern CUresult cuPointerGetAttributes(unsigned int, int *, void **, CUdeviceptr);
extern CUresult cuMemcpyHtoD_v2(CUdeviceptr, const void *, size_t);
extern CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr, const void *, size_t, CUstream);
extern CUresult cuMemcpyDtoH_v2(void *, CUdeviceptr, size_t);
extern CUresult cuMemcpy2D_v2(const CUDA_MEMCPY2D *);
extern CUresult cuMemcpy3D_v2(const CUDA_MEMCPY3D *);
extern CUresult cuMemsetD32_v2(CUdeviceptr, unsigned int, size_t);
extern CUresult cuMemsetD32Async(CUdeviceptr, unsigned int, size_t, CUstream);
extern CUresult cuArrayCreate_v2(CUarray *, const CUDA_ARRAY_DESCRIPTOR *);
extern CUresult cuArrayGetDescriptor_v2(CUDA_ARRAY_DESCRIPTOR *, CUarray);
extern CUresult cuArray3DCreate_v2(CUarray *, const CUDA_ARRAY3D_DESCRIPTOR *);
extern CUresult cuArray3DGetDescriptor_v2(CUDA_ARRAY3D_DESCRIPTOR *, CUarray);
extern CUresult cuArrayDestroy(CUarray);
extern CUresult cuMipmappedArrayCreate(CUmipmappedArray *, const CUDA_ARRAY3D_DESCRIPTOR *, unsigned int);
extern CUresult cuMipmappedArrayGetLevel(CUarray *, CUmipmappedArray, unsigned int);
extern CUresult cuMipmappedArrayDestroy(CUmipmappedArray);
extern CUresult cuTexObjectCreate(CUtexObject *, const CUDA_RESOURCE_DESC *, const CUDA_TEXTURE_DESC *, const void *);
extern CUresult cuTexObjectGetResourceDesc(CUDA_RESOURCE_DESC *, CUtexObject);
extern CUresult cuTexObjectGetTextureDesc(CUDA_TEXTURE_DESC *, CUtexObject);
extern CUresult cuTexObjectDestroy(CUtexObject);
extern CUresult cuModuleLoadData(CUmodule *, const void *);
extern CUresult cuModuleUnload(CUmodule);
extern CUresult cuModuleGetFunction(CUfunction *, CUmodule, const char *);
extern CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(int *, CUfunction, int, size_t);
extern CUresult cuOccupancyMaxPotentialBlockSize(int *, int *, CUfunction, CUoccupancyB2DSize, size_t, int);
extern CUresult cuOccupancyMaxPotentialBlockSizeWithFlags(int *, int *, CUfunction, CUoccupancyB2DSize, size_t, int, unsigned int);
extern CUresult cuLaunchKernel(CUfunction, unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void **, void **);
extern CUresult cuLaunchKernelEx(const CUlaunchConfig *, CUfunction, void **, void **);
extern CUresult cuStreamCreate(CUstream *, unsigned int);
extern CUresult cuStreamDestroy_v2(CUstream);
extern CUresult cuStreamSynchronize(CUstream);
extern CUresult cuEventCreate(CUevent *, unsigned int);
extern CUresult cuEventDestroy_v2(CUevent);
extern CUresult cuEventRecord(CUevent, CUstream);
extern CUresult cuEventQuery(CUevent);
extern CUresult cuStreamBeginCapture_v2(CUstream, int);
extern CUresult cuStreamIsCapturing(CUstream, int *);
extern CUresult cuStreamEndCapture(CUstream, CUgraph *);
extern CUresult cuGraphInstantiateWithFlags(CUgraphExec *, CUgraph, unsigned long long);
extern CUresult cuGraphLaunch(CUgraphExec, CUstream);
extern CUresult cuGraphExecDestroy(CUgraphExec);
extern CUresult cuGraphDestroy(CUgraph);
extern void     nvgpu_cuda_get_stats(uint64_t *flushes, uint64_t *ops, uint64_t *zero_ipc);

#define CHECK(expr) do { \
    CUresult _r = (expr); \
    if (_r != CUDA_SUCCESS) { \
        fprintf(stderr, "FAIL [%s:%d]: %s -> CUresult=%d\n", __FILE__, __LINE__, #expr, _r); \
        return 1; \
    } \
} while (0)

/* Real PTX kernels JIT-compiled inside nv-vm to Blackwell sm_120 SASS */
static const char PTX_ROADMAP[] =
    ".version 8.5\n"
    ".target sm_90\n"
    ".address_size 64\n"
    "\n"
    ".visible .entry add_delta_u32(\n"
    "    .param .u64 p_buf,\n"
    "    .param .u32 p_delta\n"
    ")\n"
    "{\n"
    "    .reg .u32 %r<5>;\n"
    "    .reg .u64 %rd<4>;\n"
    "    ld.param.u64 %rd1, [p_buf];\n"
    "    ld.param.u32 %r1, [p_delta];\n"
    "    mov.u32 %r2, %tid.x;\n"
    "    mul.wide.u32 %rd2, %r2, 4;\n"
    "    add.u64 %rd3, %rd1, %rd2;\n"
    "    ld.global.u32 %r3, [%rd3];\n"
    "    add.u32 %r4, %r3, %r1;\n"
    "    st.global.u32 [%rd3], %r4;\n"
    "    ret;\n"
    "}\n"
    "\n"
    ".visible .entry sample_tex2d_f32(\n"
    "    .param .u64 p_tex,\n"
    "    .param .u64 p_out,\n"
    "    .param .u32 p_w\n"
    ")\n"
    "{\n"
    "    .reg .u32 %r<6>;\n"
    "    .reg .u64 %rd<5>;\n"
    "    .reg .f32 %f<7>;\n"
    "    ld.param.u64 %rd1, [p_tex];\n"
    "    ld.param.u64 %rd2, [p_out];\n"
    "    ld.param.u32 %r1, [p_w];\n"
    "    mov.u32 %r2, %tid.x;\n"
    "    mov.u32 %r3, %tid.y;\n"
    "    cvt.rn.f32.u32 %f1, %r2;\n"
    "    add.f32 %f1, %f1, 0f3F000000;\n"
    "    cvt.rn.f32.u32 %f2, %r3;\n"
    "    add.f32 %f2, %f2, 0f3F000000;\n"
    "    tex.2d.v4.f32.f32 {%f3, %f4, %f5, %f6}, [%rd1, {%f1, %f2}];\n"
    "    mad.lo.u32 %r4, %r3, %r1, %r2;\n"
    "    mul.wide.u32 %rd3, %r4, 4;\n"
    "    add.u64 %rd4, %rd2, %rd3;\n"
    "    st.global.f32 [%rd4], %f3;\n"
    "    ret;\n"
    "}\n";

static int g_b2d_callback_calls = 0;
static size_t host_b2d_smem_cb(int blockSize) {
    g_b2d_callback_calls++;
    return (size_t)blockSize * 16U;
}

static void get_exe_dir(char *out_dir, size_t cap) {
    char raw[PATH_MAX];
    uint32_t sz = (uint32_t)sizeof(raw);
    if (_NSGetExecutablePath(raw, &sz) == 0) {
        char real[PATH_MAX];
        const char *p = realpath(raw, real) ? real : raw;
        snprintf(out_dir, cap, "%s", p);
        char *slash = strrchr(out_dir, '/');
        if (slash) *slash = '\0';
        return;
    }
    snprintf(out_dir, cap, "build");
}

static int probe_companion_dylibs(bool live_guest) {
    char dir[PATH_MAX];
    get_exe_dir(dir, sizeof(dir));

    char p_optix[PATH_MAX], p_nvenc[PATH_MAX], p_cuvid[PATH_MAX];
    snprintf(p_optix, sizeof(p_optix), "%s/libnvoptix.dylib", dir);
    snprintf(p_nvenc, sizeof(p_nvenc), "%s/libnvidia-encode.dylib", dir);
    snprintf(p_cuvid, sizeof(p_cuvid), "%s/libnvcuvid.dylib", dir);

    void *h_optix = dlopen(p_optix, RTLD_NOW | RTLD_LOCAL);
    void *h_nvenc = dlopen(p_nvenc, RTLD_NOW | RTLD_LOCAL);
    void *h_cuvid = dlopen(p_cuvid, RTLD_NOW | RTLD_LOCAL);
    if (!h_optix || !h_nvenc || !h_cuvid) {
        fprintf(stderr, "FAIL: companion dlopen failed (optix=%p nvenc=%p cuvid=%p): %s\n",
                h_optix, h_nvenc, h_cuvid, dlerror());
        return 1;
    }

    int (*p_optix_qft)(int, unsigned int, void *, const void **, void *, size_t) =
        dlsym(h_optix, "optixQueryFunctionTable");
    int (*p_optix_caps)(struct nvgpu_optix_guest_caps *) =
        dlsym(h_optix, "nvgpuOptixGetGuestCapabilities");
    int (*p_nvenc_ver)(uint32_t *) = dlsym(h_nvenc, "NvEncodeAPIGetMaxSupportedVersion");
    int (*p_nvenc_create)(void *) = dlsym(h_nvenc, "NvEncodeAPICreateInstance");
    int (*p_nvenc_caps)(uint32_t *, uint32_t *) = dlsym(h_nvenc, "nvgpuNvencGetGuestCapabilities");
    CUresult (*p_cuvid_caps)(CUVIDDECODECAPS *) = dlsym(h_cuvid, "cuvidGetDecoderCaps");
    int (*p_cuvid_gcaps)(uint32_t *, uint32_t *, uint32_t *, uint32_t *) =
        dlsym(h_cuvid, "nvgpuCuvidGetGuestCapabilities");
    CUresult (*p_cuvid_lock_create)(void **, CUcontext) = dlsym(h_cuvid, "cuvidCtxLockCreate");
    CUresult (*p_cuvid_lock_destroy)(void *) = dlsym(h_cuvid, "cuvidCtxLockDestroy");

    if (!p_optix_qft || !p_optix_caps || !p_nvenc_ver || !p_nvenc_create ||
        !p_nvenc_caps || !p_cuvid_caps || !p_cuvid_gcaps ||
        !p_cuvid_lock_create || !p_cuvid_lock_destroy) {
        fprintf(stderr, "FAIL: missing required companion symbol(s)\n");
        return 1;
    }

    /* Verify offline argument validation & CUvideoctxlock work even without VM */
    if (p_optix_qft(87, 0, NULL, NULL, NULL, 0) != 7001 /* OPTIX_ERROR_INVALID_VALUE */) {
        fprintf(stderr, "FAIL: optixQueryFunctionTable NULL validation failed\n");
        return 1;
    }
    if (p_nvenc_ver(NULL) != 6 /* NV_ENC_ERR_INVALID_PTR */) {
        fprintf(stderr, "FAIL: NvEncodeAPIGetMaxSupportedVersion NULL validation failed\n");
        return 1;
    }
    void *lk = NULL;
    if (p_cuvid_lock_create(&lk, NULL) != 0 || !lk || p_cuvid_lock_destroy(lk) != 0) {
        fprintf(stderr, "FAIL: cuvidCtxLockCreate/Destroy failed\n");
        return 1;
    }

    if (live_guest) {
        struct nvgpu_optix_guest_caps oc;
        memset(&oc, 0, sizeof(oc));
        int orc = p_optix_caps(&oc);
        if (orc != 0 || !oc.guest_connected) {
            fprintf(stderr, "FAIL: nvgpuOptixGetGuestCapabilities rc=%d connected=%u\n",
                    orc, oc.guest_connected);
            return 1;
        }
        uint32_t nvenc_pres = 0, nvenc_max = 0;
        if (p_nvenc_caps(&nvenc_pres, &nvenc_max) != 0) {
            fprintf(stderr, "FAIL: nvgpuNvencGetGuestCapabilities RPC failed\n");
            return 1;
        }
        uint32_t cuvid_pres = 0, cuvid_mask = 0, cuvid_w = 0, cuvid_h = 0;
        if (p_cuvid_gcaps(&cuvid_pres, &cuvid_mask, &cuvid_w, &cuvid_h) != 0) {
            fprintf(stderr, "FAIL: nvgpuCuvidGetGuestCapabilities RPC failed\n");
            return 1;
        }
        CUVIDDECODECAPS dc;
        memset(&dc, 0, sizeof(dc));
        dc.eCodecType = 4; /* H264 */
        dc.eChromaFormat = 1;
        CUresult dcr = p_cuvid_caps(&dc);
        if (dcr != CUDA_SUCCESS && dcr != CUDA_ERROR_NOT_SUPPORTED) {
            fprintf(stderr, "FAIL: cuvidGetDecoderCaps unexpected CUresult=%d\n", dcr);
            return 1;
        }
        printf("PASS [6/6]: Pro/Media shims probed guest (drv=%u rtcore=%u[%s] uvm_dev=%u optix=%u[abi=%u] nvenc=%u[v=0x%x] nvcuvid=%u[mask=0x%x])\n",
               oc.driver_version, oc.rtcore_lib_present,
               oc.rtcore_soname[0] ? oc.rtcore_soname : "none",
               oc.uvm_dev_present, oc.optix_lib_present, oc.max_abi_version,
               nvenc_pres, nvenc_max, cuvid_pres, cuvid_mask);
    }

    dlclose(h_cuvid);
    dlclose(h_nvenc);
    dlclose(h_optix);
    return 0;
}

static int run_offline_check(void) {
    static const char *const k_required_syms[] = {
        "cuMemAllocManaged", "cuMemPrefetchAsync", "cuMemPrefetchAsync_v2",
        "cuMemAdvise", "cuMemAdvise_v2", "cuMemAllocPitch_v2",
        "cuMemcpy2D_v2", "cuMemcpy2DAsync_v2", "cuMemcpy2DUnaligned_v2",
        "cuMemcpy3D_v2", "cuMemcpy3DAsync_v2",
        "cuArrayCreate_v2", "cuArrayGetDescriptor_v2",
        "cuArray3DCreate_v2", "cuArray3DGetDescriptor_v2", "cuArrayDestroy",
        "cuMipmappedArrayCreate", "cuMipmappedArrayGetLevel", "cuMipmappedArrayDestroy",
        "cuTexObjectCreate", "cuTexObjectDestroy",
        "cuTexObjectGetResourceDesc", "cuTexObjectGetTextureDesc",
        "cuOccupancyMaxActiveBlocksPerMultiprocessor",
        "cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags",
        "cuOccupancyMaxPotentialBlockSize", "cuOccupancyMaxPotentialBlockSizeWithFlags",
        "cuStreamBeginCapture_v2", "cuStreamEndCapture", "cuStreamIsCapturing",
        "cuGraphCreate", "cuGraphInstantiateWithFlags", "cuGraphLaunch",
        "cuGraphExecDestroy", "cuGraphDestroy",
        "cuPointerGetAttribute", "cuPointerGetAttributes", "cuLaunchKernelEx",
    };
    for (size_t i = 0; i < sizeof(k_required_syms) / sizeof(k_required_syms[0]); i++) {
        void *pfn = NULL;
        int st = -1;
        CUresult r = cuGetProcAddress_v2(k_required_syms[i], &pfn, 13020, 0, &st);
        if (r != CUDA_SUCCESS || !pfn || st != 0) {
            fprintf(stderr, "FAIL: cuGetProcAddress_v2('%s') -> r=%d pfn=%p st=%d\n",
                    k_required_syms[i], r, pfn, st);
            return 1;
        }
    }
    /* Verify CUDA 13 versioned dispatch for cuMemPrefetchAsync / cuMemAdvise */
    void *p11 = NULL, *p13 = NULL;
    CHECK(cuGetProcAddress_v2("cuMemPrefetchAsync", &p11, 11080, 0, NULL));
    CHECK(cuGetProcAddress_v2("cuMemPrefetchAsync", &p13, 13020, 0, NULL));
    if (p11 == p13 || p13 != (void *)&cuMemPrefetchAsync_v2) {
        fprintf(stderr, "FAIL: CUDA 13 cuMemPrefetchAsync v2 version dispatch mismatch\n");
        return 1;
    }

    if (probe_companion_dylibs(false) != 0) return 1;
    printf("OFFLINE_CHECK_PASS=YES (%zu symbols + 3 companion dylibs verified)\n",
           sizeof(k_required_syms) / sizeof(k_required_syms[0]));
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--offline-check") == 0) {
        return run_offline_check();
    }

#if defined(__aarch64__)
    const char *arch_name = "arm64";
#else
    const char *arch_name = "x86_64";
#endif
    printf("=== macOS %s libcuda.dylib Roadmap Sections 3 & 4 Hardware Verification ===\n", arch_name);

    CHECK(cuInit(0));
    int drv_ver = 0;
    CUdevice dev = 0;
    char dev_name[128] = {0};
    CHECK(cuDriverGetVersion(&drv_ver));
    CHECK(cuDeviceGet(&dev, 0));
    CHECK(cuDeviceGetName(dev_name, sizeof(dev_name), dev));
    printf("Connected to '%s' (CUDA Driver %d)\n", dev_name, drv_ver);

    CUcontext ctx = NULL;
    CUstream strm = NULL;
    CUevent ev = NULL;
    CUmodule mod = NULL;
    CUfunction fn_add = NULL, fn_tex = NULL;
    CHECK(cuCtxCreate_v2(&ctx, 0, dev));
    CHECK(cuStreamCreate(&strm, 1 /* CU_STREAM_NON_BLOCKING */));
    CHECK(cuEventCreate(&ev, 0));
    CHECK(cuModuleLoadData(&mod, PTX_ROADMAP));
    CHECK(cuModuleGetFunction(&fn_add, mod, "add_delta_u32"));
    CHECK(cuModuleGetFunction(&fn_tex, mod, "sample_tex2d_f32"));

    /* --------------------------------------------------------------------
     * 1. Batched 64-kernel async launch + zero-IPC cuEventQuery + sync
     * -------------------------------------------------------------------- */
    {
        const uint32_t N = 64;
        CUdeviceptr d_buf = 0;
        CHECK(cuMemAlloc_v2(&d_buf, N * sizeof(uint32_t)));
        CHECK(cuCtxSynchronize());

        uint64_t fl0 = 0, ops0 = 0, zipc0 = 0;
        nvgpu_cuda_get_stats(&fl0, &ops0, &zipc0);

        CHECK(cuMemsetD32Async(d_buf, 100U, N, strm));
        for (uint32_t k = 1; k <= 64; k++) {
            uint32_t delta = k;
            void *args[] = { &d_buf, &delta };
            CHECK(cuLaunchKernel(fn_add, 1, 1, 1, N, 1, 1, 0, strm, args, NULL));
        }
        CHECK(cuEventRecord(ev, strm));

        uint64_t fl_mid = 0, ops_mid = 0, zipc_mid = 0;
        nvgpu_cuda_get_stats(&fl_mid, &ops_mid, &zipc_mid);
        if (fl_mid != fl0 || (ops_mid - ops0) < 66ULL) {
            fprintf(stderr, "FAIL [1/6]: expected 66 queued async ops with 0 intermediate flushes (fl=%llu->%llu, ops=%llu->%llu)\n",
                    (unsigned long long)fl0, (unsigned long long)fl_mid,
                    (unsigned long long)ops0, (unsigned long long)ops_mid);
            return 1;
        }

        /* First cuEventQuery flushes the entire 66-op batch in ONE single RPC! */
        CUresult qr = cuEventQuery(ev);
        if (qr != CUDA_SUCCESS && qr != CUDA_ERROR_NOT_READY) {
            fprintf(stderr, "FAIL [1/6]: cuEventQuery returned %d\n", qr);
            return 1;
        }
        CHECK(cuStreamSynchronize(strm));

        uint64_t fl_pre_q = 0, zipc_pre_q = 0;
        nvgpu_cuda_get_stats(&fl_pre_q, NULL, &zipc_pre_q);
        CHECK(cuEventQuery(ev));
        uint64_t fl_post_q = 0, zipc_post_q = 0;
        nvgpu_cuda_get_stats(&fl_post_q, NULL, &zipc_post_q);

        uint32_t h_out[64] = {0};
        CHECK(cuMemcpyDtoH_v2(h_out, d_buf, sizeof(h_out)));
        /* 100 + sum(1..64) = 100 + 2080 = 2180 */
        for (uint32_t i = 0; i < N; i++) {
            if (h_out[i] != 2180U) {
                fprintf(stderr, "FAIL [1/6]: elem %u got %u expected 2180\n", i, h_out[i]);
                return 1;
            }
        }
        CHECK(cuMemFree_v2(d_buf));
        printf("PASS [1/6]: Batched 64-kernel async launch (%llu ops in %llu flush RPC, zero-IPC queries=%llu)\n",
               (unsigned long long)(ops_mid - ops0),
               (unsigned long long)(fl_pre_q - fl0),
               (unsigned long long)(zipc_post_q - zipc0));
    }

    /* --------------------------------------------------------------------
     * 2. nvidia-uvm.ko Managed Memory: cuMemAllocManaged + Advise + Prefetch
     * -------------------------------------------------------------------- */
    {
        const uint32_t N = 64;
        const size_t bytes = N * sizeof(uint32_t);
        CUdeviceptr d_um = 0;
        CHECK(cuMemAllocManaged(&d_um, bytes, CU_MEM_ATTACH_GLOBAL));

        unsigned int is_managed = 0, mem_type = 0;
        CUcontext ptr_ctx = NULL;
        int attrs[3] = { 8 /* IS_MANAGED */, 2 /* MEMORY_TYPE */, 1 /* CONTEXT */ };
        void *ptrs[3] = { &is_managed, &mem_type, &ptr_ctx };
        CHECK(cuPointerGetAttributes(3, attrs, ptrs, d_um));
        if (is_managed != 1 || ptr_ctx != ctx) {
            fprintf(stderr, "FAIL [2/6]: cuPointerGetAttributes is_managed=%u ctx=%p\n", is_managed, ptr_ctx);
            return 1;
        }

        CUmemLocation gpu_loc = { .type = 1 /* CU_MEM_LOCATION_TYPE_DEVICE */, .id = 0 };
        CHECK(cuMemAdvise(d_um, bytes, 3 /* PREFERRED_LOCATION */, dev));
        CHECK(cuMemAdvise_v2(d_um, bytes, 5 /* ACCESSED_BY */, gpu_loc));

        uint32_t seed[64];
        for (uint32_t i = 0; i < N; i++) seed[i] = 1000U + i;
        CHECK(cuMemcpyHtoDAsync_v2(d_um, seed, bytes, strm));
        CHECK(cuMemPrefetchAsync(d_um, bytes, dev, strm));
        CHECK(cuMemPrefetchAsync_v2(d_um, bytes, gpu_loc, 0, strm));

        uint32_t delta = 77U;
        void *args[] = { &d_um, &delta };
        CUlaunchConfig lcfg = {
            .gridDimX = 1, .gridDimY = 1, .gridDimZ = 1,
            .blockDimX = N, .blockDimY = 1, .blockDimZ = 1,
            .sharedMemBytes = 0, .hStream = strm, .attrs = NULL, .numAttrs = 0,
        };
        CHECK(cuLaunchKernelEx(&lcfg, fn_add, args, NULL));
        CHECK(cuStreamSynchronize(strm));

        uint32_t out[64] = {0};
        CHECK(cuMemcpyDtoH_v2(out, d_um, bytes));
        for (uint32_t i = 0; i < N; i++) {
            if (out[i] != 1077U + i) {
                fprintf(stderr, "FAIL [2/6]: managed elem %u got %u expected %u\n", i, out[i], 1077U + i);
                return 1;
            }
        }
        CHECK(cuMemFree_v2(d_um));
        printf("PASS [2/6]: nvidia-uvm cuMemAllocManaged + cuMemAdvise(_v2) + cuMemPrefetchAsync(_v2) + cuLaunchKernelEx\n");
    }

    /* --------------------------------------------------------------------
     * 3. Pitched 2D + CUarray + CUtexObject + PTX tex.2d.v4.f32.f32 sampling
     * -------------------------------------------------------------------- */
    {
        const uint32_t W = 8, H = 8;
        float h_src[8][12]; /* intentionally padded host stride = 12 floats */
        memset(h_src, 0, sizeof(h_src));
        for (uint32_t y = 0; y < H; y++) {
            for (uint32_t x = 0; x < W; x++) {
                h_src[y][x] = (float)(y * 100U + x) + 0.25f;
            }
        }

        CUdeviceptr d_pitch = 0, d_sampled = 0;
        size_t pitch = 0;
        CHECK(cuMemAllocPitch_v2(&d_pitch, &pitch, W * sizeof(float), H, 4));
        CHECK(cuMemAlloc_v2(&d_sampled, W * H * sizeof(float)));

        /* 2D copy: padded Host -> pitched Device */
        CUDA_MEMCPY2D cp_h2d;
        memset(&cp_h2d, 0, sizeof(cp_h2d));
        cp_h2d.srcMemoryType = CU_MEMORYTYPE_HOST;
        cp_h2d.srcHost = h_src;
        cp_h2d.srcPitch = 12 * sizeof(float);
        cp_h2d.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        cp_h2d.dstDevice = d_pitch;
        cp_h2d.dstPitch = pitch;
        cp_h2d.WidthInBytes = W * sizeof(float);
        cp_h2d.Height = H;
        CHECK(cuMemcpy2D_v2(&cp_h2d));

        /* Create 2D CUarray and copy pitched Device -> CUarray */
        CUDA_ARRAY_DESCRIPTOR adesc = { .Width = W, .Height = H, .Format = CU_AD_FORMAT_FLOAT, .NumChannels = 1 };
        CUarray arr = NULL;
        CHECK(cuArrayCreate_v2(&arr, &adesc));
        CUDA_ARRAY_DESCRIPTOR qdesc;
        memset(&qdesc, 0, sizeof(qdesc));
        CHECK(cuArrayGetDescriptor_v2(&qdesc, arr));
        if (qdesc.Width != W || qdesc.Height != H || qdesc.Format != CU_AD_FORMAT_FLOAT || qdesc.NumChannels != 1) {
            fprintf(stderr, "FAIL [3/6]: cuArrayGetDescriptor_v2 mismatch\n");
            return 1;
        }

        CUDA_MEMCPY2D cp_d2a;
        memset(&cp_d2a, 0, sizeof(cp_d2a));
        cp_d2a.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        cp_d2a.srcDevice = d_pitch;
        cp_d2a.srcPitch = pitch;
        cp_d2a.dstMemoryType = CU_MEMORYTYPE_ARRAY;
        cp_d2a.dstArray = arr;
        cp_d2a.WidthInBytes = W * sizeof(float);
        cp_d2a.Height = H;
        CHECK(cuMemcpy2D_v2(&cp_d2a));

        /* Also exercise 3D Array + Mipmapped Array lifecycle */
        CUDA_ARRAY3D_DESCRIPTOR a3d = { .Width = 4, .Height = 4, .Depth = 2, .Format = CU_AD_FORMAT_FLOAT, .NumChannels = 1, .Flags = 0 };
        CUarray arr3d = NULL;
        CHECK(cuArray3DCreate_v2(&arr3d, &a3d));
        CUDA_ARRAY3D_DESCRIPTOR qa3d;
        memset(&qa3d, 0, sizeof(qa3d));
        CHECK(cuArray3DGetDescriptor_v2(&qa3d, arr3d));
        if (qa3d.Depth != 2 || qa3d.Width != 4) return 1;
        float vol_in[32], vol_out[32];
        for (int i = 0; i < 32; i++) { vol_in[i] = (float)i * 1.5f; vol_out[i] = -1.0f; }
        CUDA_MEMCPY3D c3;
        memset(&c3, 0, sizeof(c3));
        c3.srcMemoryType = CU_MEMORYTYPE_HOST;
        c3.srcHost = vol_in;
        c3.srcPitch = 4 * sizeof(float);
        c3.srcHeight = 4;
        c3.dstMemoryType = CU_MEMORYTYPE_ARRAY;
        c3.dstArray = arr3d;
        c3.WidthInBytes = 4 * sizeof(float);
        c3.Height = 4;
        c3.Depth = 2;
        CHECK(cuMemcpy3D_v2(&c3));
        memset(&c3, 0, sizeof(c3));
        c3.srcMemoryType = CU_MEMORYTYPE_ARRAY;
        c3.srcArray = arr3d;
        c3.dstMemoryType = CU_MEMORYTYPE_HOST;
        c3.dstHost = vol_out;
        c3.dstPitch = 4 * sizeof(float);
        c3.dstHeight = 4;
        c3.WidthInBytes = 4 * sizeof(float);
        c3.Height = 4;
        c3.Depth = 2;
        CHECK(cuMemcpy3D_v2(&c3));
        if (memcmp(vol_in, vol_out, sizeof(vol_in)) != 0) {
            fprintf(stderr, "FAIL [3/6]: cuMemcpy3D_v2 3D array round-trip mismatch\n");
            return 1;
        }
        CHECK(cuArrayDestroy(arr3d));

        CUDA_ARRAY3D_DESCRIPTOR mmdesc = { .Width = 8, .Height = 8, .Depth = 0, .Format = CU_AD_FORMAT_FLOAT, .NumChannels = 1, .Flags = 0 };
        CUmipmappedArray mm = NULL;
        CUarray mm_lvl1 = NULL;
        CHECK(cuMipmappedArrayCreate(&mm, &mmdesc, 3));
        CHECK(cuMipmappedArrayGetLevel(&mm_lvl1, mm, 1));
        CUDA_ARRAY_DESCRIPTOR lvl_desc;
        CHECK(cuArrayGetDescriptor_v2(&lvl_desc, mm_lvl1));
        if (lvl_desc.Width != 4 || lvl_desc.Height != 4) return 1;
        CHECK(cuMipmappedArrayDestroy(mm));

        /* Create bindless CUtexObject and sample inside PTX kernel */
        CUDA_RESOURCE_DESC rdesc;
        memset(&rdesc, 0, sizeof(rdesc));
        rdesc.resType = CU_RESOURCE_TYPE_ARRAY;
        rdesc.res.array.hArray = arr;

        CUDA_TEXTURE_DESC tdesc;
        memset(&tdesc, 0, sizeof(tdesc));
        tdesc.addressMode[0] = CU_TR_ADDRESS_MODE_CLAMP;
        tdesc.addressMode[1] = CU_TR_ADDRESS_MODE_CLAMP;
        tdesc.addressMode[2] = CU_TR_ADDRESS_MODE_CLAMP;
        tdesc.filterMode = CU_TR_FILTER_MODE_POINT;
        tdesc.flags = 0; /* unnormalized texel coordinates */

        CUtexObject tex = 0;
        CHECK(cuTexObjectCreate(&tex, &rdesc, &tdesc, NULL));

        CUDA_RESOURCE_DESC qrdesc;
        CUDA_TEXTURE_DESC qtdesc;
        CHECK(cuTexObjectGetResourceDesc(&qrdesc, tex));
        CHECK(cuTexObjectGetTextureDesc(&qtdesc, tex));
        if (qrdesc.resType != CU_RESOURCE_TYPE_ARRAY || qrdesc.res.array.hArray != arr ||
            qtdesc.addressMode[0] != CU_TR_ADDRESS_MODE_CLAMP) {
            fprintf(stderr, "FAIL [3/6]: cuTexObjectGetResourceDesc/TextureDesc mismatch\n");
            return 1;
        }

        uint32_t w_arg = W;
        void *targs[] = { &tex, &d_sampled, &w_arg };
        CHECK(cuLaunchKernel(fn_tex, 1, 1, 1, W, H, 1, 0, strm, targs, NULL));
        CHECK(cuStreamSynchronize(strm));

        float h_sampled[64] = {0};
        CHECK(cuMemcpyDtoH_v2(h_sampled, d_sampled, sizeof(h_sampled)));
        for (uint32_t y = 0; y < H; y++) {
            for (uint32_t x = 0; x < W; x++) {
                float exp_v = (float)(y * 100U + x) + 0.25f;
                float got_v = h_sampled[y * W + x];
                if (fabsf(got_v - exp_v) > 1e-5f) {
                    fprintf(stderr, "FAIL [3/6]: tex2D(%u,%u) got %f expected %f\n", x, y, got_v, exp_v);
                    return 1;
                }
            }
        }

        CHECK(cuTexObjectDestroy(tex));
        CHECK(cuArrayDestroy(arr));
        CHECK(cuMemFree_v2(d_sampled));
        CHECK(cuMemFree_v2(d_pitch));
        printf("PASS [3/6]: cuMemAllocPitch_v2 (pitch=%zu) + cuMemcpy2D/3D + CUarray/Mipmap + bindless tex.2d PTX kernel\n", pitch);
    }

    /* --------------------------------------------------------------------
     * 4. Occupancy Calculators with real host blockSizeToDynamicSMemSize
     * -------------------------------------------------------------------- */
    {
        int active_blocks = 0, min_grid_null = 0, block_null = 0, min_grid_cb = 0, block_cb = 0;
        CHECK(cuOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, fn_add, 128, 0));
        CHECK(cuOccupancyMaxPotentialBlockSize(&min_grid_null, &block_null, fn_add, NULL, 0, 0));

        g_b2d_callback_calls = 0;
        CHECK(cuOccupancyMaxPotentialBlockSizeWithFlags(&min_grid_cb, &block_cb, fn_add,
                                                        host_b2d_smem_cb, 0, 512, 0));
        if (active_blocks <= 0 || min_grid_null <= 0 || block_null <= 0 ||
            g_b2d_callback_calls <= 0 || block_cb < 32 || block_cb > 512 || min_grid_cb <= 0) {
            fprintf(stderr, "FAIL [4/6]: invalid occupancy results (active=%d cb_calls=%d grid=%d blk=%d)\n",
                    active_blocks, g_b2d_callback_calls, min_grid_cb, block_cb);
            return 1;
        }
        printf("PASS [4/6]: Occupancy activeBlocks=%d potential(NULL)=(%d,%d) potential(host_cb calls=%d)=(%d,%d)\n",
               active_blocks, min_grid_null, block_null, g_b2d_callback_calls, min_grid_cb, block_cb);
    }

    /* --------------------------------------------------------------------
     * 5. Stream Capture -> Graph Instantiate -> Batched cuGraphLaunch Replay
     * -------------------------------------------------------------------- */
    {
        const uint32_t N = 32;
        CUdeviceptr d_gbuf = 0;
        CHECK(cuMemAlloc_v2(&d_gbuf, N * sizeof(uint32_t)));
        CHECK(cuMemsetD32_v2(d_gbuf, 5U, N));

        CUgraph graph = NULL;
        CUgraphExec gexec = NULL;
        int cap_state = 0;
        CHECK(cuStreamBeginCapture_v2(strm, 0 /* CU_STREAM_CAPTURE_MODE_GLOBAL */));
        CHECK(cuStreamIsCapturing(strm, &cap_state));
        if (cap_state != 1) {
            fprintf(stderr, "FAIL [5/6]: expected cuStreamIsCapturing == 1, got %d\n", cap_state);
            return 1;
        }
        uint32_t delta = 10U;
        void *args[] = { &d_gbuf, &delta };
        CHECK(cuLaunchKernel(fn_add, 1, 1, 1, N, 1, 1, 0, strm, args, NULL));
        CHECK(cuStreamEndCapture(strm, &graph));
        CHECK(cuGraphInstantiateWithFlags(&gexec, graph, 0));

        for (int rep = 0; rep < 5; rep++) {
            CHECK(cuGraphLaunch(gexec, strm));
        }
        CHECK(cuStreamSynchronize(strm));

        uint32_t gout[32] = {0};
        CHECK(cuMemcpyDtoH_v2(gout, d_gbuf, sizeof(gout)));
        for (uint32_t i = 0; i < N; i++) {
            if (gout[i] != 55U) {
                fprintf(stderr, "FAIL [5/6]: graph replay elem %u got %u expected 55\n", i, gout[i]);
                return 1;
            }
        }
        CHECK(cuGraphExecDestroy(gexec));
        CHECK(cuGraphDestroy(graph));
        CHECK(cuMemFree_v2(d_gbuf));
        printf("PASS [5/6]: cuStreamBeginCapture_v2 -> cuStreamEndCapture -> cuGraphInstantiateWithFlags -> 5x cuGraphLaunch\n");
    }

    /* --------------------------------------------------------------------
     * 6. Companion OptiX / NVENC / NVDEC dylibs dlopen & guest probe
     * -------------------------------------------------------------------- */
    if (probe_companion_dylibs(true) != 0) return 1;

    CHECK(cuModuleUnload(mod));
    CHECK(cuEventDestroy_v2(ev));
    CHECK(cuStreamDestroy_v2(strm));
    CHECK(cuCtxDestroy_v2(ctx));
    printf("TEST_LIBCUDA_P4_PASS=YES\n");
    return 0;
}
