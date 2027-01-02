/*
 * test_optix_rt.c — Standalone macOS (arm64 & x86_64) end-to-end hardware
 * raytracing + AI Denoiser verification test for OptiX 8.0 (ABI 87, 48 slots):
 *
 *   1. CUDA init (cuInit, cuCtxCreate) + libnvoptix.dylib ABI 87 (384 B) query
 *   2. OptixDeviceContextCreate with host OptixLogCallback + Blackwell RT-core
 *      version query (OPTIX_DEVICE_PROPERTY_RTCORE_VERSION)
 *   3. 3D triangle GAS build (optixAccelComputeMemoryUsage -> optixAccelBuild
 *      with ALLOW_COMPACTION + COMPACTED_SIZE -> optixAccelCompact)
 *   4. Async module compilation (optixModuleCreateWithTasks + optixTaskExecute
 *      loop + optixModuleGetCompilationState) AND optixBuiltinISModuleGet
 *      (ROUND_QUADRATIC_BSPLINE & SPHERE), program groups (__raygen__rg,
 *      __miss__ms, __closesthit__ch), stack sizes, optixPipelineCreate,
 *      32-byte SBT packing (optixSbtRecordPackHeader), and 64x64 optixLaunch
 *   5. OptiX AI Denoiser (optixDenoiserCreate + ComputeMemoryResources +
 *      Setup + Invoke on the rendered 64x64 float4 GPU buffer)
 *   6. cuMemcpyDtoH pixel verification (center hit vs corner miss), clean
 *      resource teardown, and OPTIX_RT_PASS=YES!
 */
#include <stdint.h>

#define NV_OPTIX_HAVE_CUDA_TYPES
typedef int      CUresult;
typedef int      CUdevice;
typedef uint64_t CUdeviceptr;
typedef void    *CUcontext;
typedef void    *CUstream;
typedef CUdeviceptr OptixCUdeviceptr;
typedef CUcontext   OptixCUcontext;
typedef CUstream    OptixCUstream;

#include "nv_optix_proto.h"

#include <dlfcn.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_SUCCESS 0

extern CUresult cuInit(unsigned int);
extern CUresult cuDriverGetVersion(int *);
extern CUresult cuDeviceGet(CUdevice *, int);
extern CUresult cuDeviceGetName(char *, int, CUdevice);
extern CUresult cuCtxCreate_v2(CUcontext *, unsigned int, CUdevice);
extern CUresult cuCtxDestroy_v2(CUcontext);
extern CUresult cuStreamCreate(CUstream *, unsigned int);
extern CUresult cuStreamDestroy_v2(CUstream);
extern CUresult cuStreamSynchronize(CUstream);
extern CUresult cuMemAlloc_v2(CUdeviceptr *, size_t);
extern CUresult cuMemFree_v2(CUdeviceptr);
extern CUresult cuMemsetD8_v2(CUdeviceptr, unsigned char, size_t);
extern CUresult cuMemcpyHtoD_v2(CUdeviceptr, const void *, size_t);
extern CUresult cuMemcpyDtoH_v2(void *, CUdeviceptr, size_t);

typedef OptixResult (*pfn_optixQueryFunctionTable)(int abiId,
                                                   unsigned int numOptions,
                                                   void *optionKeys,
                                                   const void **optionValues,
                                                   void *functionTable,
                                                   size_t sizeOfFunctionTable);

#define CU_CHECK(call) do {                                                    \
    CUresult _cr = (call);                                                     \
    if (_cr != CUDA_SUCCESS) {                                                 \
        fprintf(stderr, "CUDA FAIL at %s:%d: %s -> %d\n",                      \
                __FILE__, __LINE__, #call, (int)_cr);                          \
        return 1;                                                              \
    }                                                                          \
} while (0)

#define OPTIX_CHECK(tbl, call) do {                                            \
    OptixResult _or = (call);                                                  \
    if (_or != OPTIX_SUCCESS) {                                                \
        fprintf(stderr, "OPTIX FAIL at %s:%d: %s -> %d (%s: %s)\n",            \
                __FILE__, __LINE__, #call, (int)_or,                           \
                (tbl).optixGetErrorName(_or), (tbl).optixGetErrorString(_or)); \
        return 1;                                                              \
    }                                                                          \
} while (0)

/* Clean-room PTX 8.0 shader driving hardware RT traversal + barycentrics */
static const char *const k_optix_rt_ptx =
    ".version 8.0\n"
    ".target sm_80\n"
    ".address_size 64\n"
    "\n"
    ".const .align 8 .b8 params[24];\n"
    "\n"
    ".visible .entry __raygen__rg()\n"
    "{\n"
    "    .reg .u32 %ix, %iy, %dx, %dy, %idx;\n"
    "    .reg .u32 %p<32>, %ptype, %npay, %z;\n"
    "    .reg .u32 %vmask, %rflags, %sbtoff, %sbtstr, %missidx;\n"
    "    .reg .u64 %img, %trav, %off, %ptr;\n"
    "    .reg .f32 %fix, %fiy, %fdx, %fdy, %ox, %oy, %oz;\n"
    "    .reg .f32 %dirx, %diry, %dirz, %tmin, %tmax, %rtime;\n"
    "    .reg .f32 %fr, %fg, %fb, %fa;\n"
    "\n"
    "    call (%ix), _optix_get_launch_index_x, ();\n"
    "    call (%iy), _optix_get_launch_index_y, ();\n"
    "    call (%dx), _optix_get_launch_dimension_x, ();\n"
    "    call (%dy), _optix_get_launch_dimension_y, ();\n"
    "\n"
    "    cvt.rn.f32.u32 %fix, %ix;\n"
    "    cvt.rn.f32.u32 %fiy, %iy;\n"
    "    cvt.rn.f32.u32 %fdx, %dx;\n"
    "    cvt.rn.f32.u32 %fdy, %dy;\n"
    "    add.f32 %fix, %fix, 0f3f000000;\n"
    "    add.f32 %fiy, %fiy, 0f3f000000;\n"
    "    div.rn.f32 %ox, %fix, %fdx;\n"
    "    div.rn.f32 %oy, %fiy, %fdy;\n"
    "    fma.rn.f32 %ox, %ox, 0f40000000, 0fbf800000;\n"
    "    fma.rn.f32 %oy, %oy, 0f40000000, 0fbf800000;\n"
    "    mov.f32 %oz, 0fbf800000;\n"
    "\n"
    "    mov.f32 %dirx, 0f00000000;\n"
    "    mov.f32 %diry, 0f00000000;\n"
    "    mov.f32 %dirz, 0f3f800000;\n"
    "    mov.f32 %tmin, 0f38d1b717;\n"
    "    mov.f32 %tmax, 0f42c80000;\n"
    "    mov.f32 %rtime, 0f00000000;\n"
    "    mov.u32 %vmask, 255;\n"
    "    mov.u32 %rflags, 0;\n"
    "    mov.u32 %sbtoff, 0;\n"
    "    mov.u32 %sbtstr, 1;\n"
    "    mov.u32 %missidx, 0;\n"
    "    mov.u32 %ptype, 0;\n"
    "    mov.u32 %npay, 3;\n"
    "    mov.u32 %z, 0;\n"
    "    mov.u32 %p0, 0;\n"
    "    mov.u32 %p1, 0;\n"
    "    mov.u32 %p2, 0;\n"
    "\n"
    "    ld.const.u64 %trav, [params+8];\n"
    "    call (%p0,%p1,%p2,%p3,%p4,%p5,%p6,%p7,%p8,%p9,%p10,%p11,%p12,%p13,%p14,%p15,%p16,%p17,%p18,%p19,%p20,%p21,%p22,%p23,%p24,%p25,%p26,%p27,%p28,%p29,%p30,%p31), _optix_trace_typed_32, (%ptype,%trav,%ox,%oy,%oz,%dirx,%diry,%dirz,%tmin,%tmax,%rtime,%vmask,%rflags,%sbtoff,%sbtstr,%missidx,%npay,%p0,%p1,%p2,%z,%z,%z,%z,%z,%z,%z,%z,%z,%z,%z,%z,%z,%z,%z,%z,%z,%z,%z,%z,%z,%z,%z,%z,%z,%z,%z,%z,%z);\n"
    "\n"
    "    ld.const.u64 %img, [params+0];\n"
    "    mad.lo.u32 %idx, %iy, %dx, %ix;\n"
    "    mul.wide.u32 %off, %idx, 16;\n"
    "    add.u64 %ptr, %img, %off;\n"
    "    mov.b32 %fr, %p0;\n"
    "    mov.b32 %fg, %p1;\n"
    "    mov.b32 %fb, %p2;\n"
    "    mov.f32 %fa, 0f3f800000;\n"
    "    st.global.v4.f32 [%ptr], {%fr, %fg, %fb, %fa};\n"
    "    ret;\n"
    "}\n"
    "\n"
    ".visible .entry __miss__ms()\n"
    "{\n"
    "    .reg .u32 %c0, %c1, %c2, %v0, %v1, %v2;\n"
    "    mov.u32 %c0, 0;\n"
    "    mov.u32 %c1, 1;\n"
    "    mov.u32 %c2, 2;\n"
    "    mov.u32 %v0, 0x3d4ccccd;\n" /* 0.05f */
    "    mov.u32 %v1, 0x3d8f5c29;\n" /* 0.07f */
    "    mov.u32 %v2, 0x3dcccccd;\n" /* 0.10f */
    "    call _optix_set_payload, (%c0, %v0);\n"
    "    call _optix_set_payload, (%c1, %v1);\n"
    "    call _optix_set_payload, (%c2, %v2);\n"
    "    ret;\n"
    "}\n"
    "\n"
    ".visible .entry __closesthit__ch()\n"
    "{\n"
    "    .reg .f32 %bu, %bv, %fr, %fg, %fb;\n"
    "    .reg .u32 %c0, %c1, %c2, %v0, %v1, %v2;\n"
    "    call (%bu, %bv), _optix_get_triangle_barycentrics, ();\n"
    "    fma.rn.f32 %fr, %bu, 0f3dcCCCCd, 0f3f59999a;\n" /* 0.85 + 0.10*u */
    "    fma.rn.f32 %fg, %bv, 0f3e19999a, 0f3f4ccccd;\n" /* 0.80 + 0.15*v */
    "    mov.f32 %fb, 0f3f400000;\n"                     /* 0.75 */
    "    mov.b32 %v0, %fr;\n"
    "    mov.b32 %v1, %fg;\n"
    "    mov.b32 %v2, %fb;\n"
    "    mov.u32 %c0, 0;\n"
    "    mov.u32 %c1, 1;\n"
    "    mov.u32 %c2, 2;\n"
    "    call _optix_set_payload, (%c0, %v0);\n"
    "    call _optix_set_payload, (%c1, %v1);\n"
    "    call _optix_set_payload, (%c2, %v2);\n"
    "    ret;\n"
    "}\n";

struct launch_params {
    uint64_t image;
    uint64_t traversable;
    uint32_t width;
    uint32_t height;
};
_Static_assert(sizeof(struct launch_params) == 24, "launch_params layout");

struct __attribute__((aligned(16))) sbt_record {
    uint8_t header[NV_OPTIX_SBT_RECORD_HEADER_SIZE];
};
_Static_assert(sizeof(struct sbt_record) == 32, "sbt_record 32B aligned");

struct float4_px {
    float x, y, z, w;
};

static uint32_t g_log_count = 0;

static void test_optix_log_cb(unsigned int level, const char *tag,
                              const char *message, void *cbdata) {
    int *tag_cookie = (int *)cbdata;
    g_log_count++;
    printf("  [OptiX-Log lvl=%u cookie=%d][%s] %s\n",
           level, tag_cookie ? *tag_cookie : 0,
           tag ? tag : "", message ? message : "");
}

static void get_exe_dir(char *out_dir, size_t cap) {
    uint32_t sz = (uint32_t)cap;
    if (_NSGetExecutablePath(out_dir, &sz) == 0) {
        char *slash = strrchr(out_dir, '/');
        if (slash) { *slash = '\0'; return; }
    }
    snprintf(out_dir, cap, "build");
}

static void *load_libnvoptix(void) {
    char dir[PATH_MAX];
    get_exe_dir(dir, sizeof(dir));
    char path[PATH_MAX];
    snprintf(path, sizeof(path), "%s/libnvoptix.dylib", dir);
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) h = dlopen("@rpath/libnvoptix.dylib", RTLD_NOW | RTLD_LOCAL);
    if (!h) h = dlopen("libnvoptix.dylib", RTLD_NOW | RTLD_LOCAL);
    return h;
}

static int run_offline_check(void) {
    void *h = load_libnvoptix();
    if (!h) {
        fprintf(stderr, "FAIL: dlopen(libnvoptix.dylib): %s\n", dlerror());
        return 1;
    }
    pfn_optixQueryFunctionTable qft =
        (pfn_optixQueryFunctionTable)dlsym(h, "optixQueryFunctionTable");
    const char *(*err_name)(OptixResult) = dlsym(h, "optixGetErrorName");
    const char *(*err_str)(OptixResult)  = dlsym(h, "optixGetErrorString");
    if (!qft || !err_name || !err_str) {
        fprintf(stderr, "FAIL: missing OptiX exports in libnvoptix.dylib\n");
        return 1;
    }
    if (strcmp(err_name(OPTIX_SUCCESS), "OPTIX_SUCCESS") != 0 ||
        strcmp(err_name(OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH),
               "OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH") != 0) {
        fprintf(stderr, "FAIL: optixGetErrorName mismatch\n");
        return 1;
    }
    OptixFunctionTable tbl;
    if (qft(87, 0, NULL, NULL, &tbl, 16) != OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH) {
        fprintf(stderr, "FAIL: expected FUNCTION_TABLE_SIZE_MISMATCH for wrong size\n");
        return 1;
    }
    dlclose(h);
    printf("OPTIX_OFFLINE_ABI87_PASS=YES (sizeof(OptixFunctionTable)=%zu)\n",
           sizeof(OptixFunctionTable));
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
    printf("=== macOS %s OptiX 8.0 (ABI 87) Hardware RT-Core + AI Denoiser Test ===\n",
           arch_name);

    /* 1. Initialize CUDA & query OptiX ABI 87 (384 B, 48 slots) */
    CU_CHECK(cuInit(0));
    int drv_ver = 0;
    CUdevice dev = 0;
    char dev_name[128] = {0};
    CU_CHECK(cuDriverGetVersion(&drv_ver));
    CU_CHECK(cuDeviceGet(&dev, 0));
    CU_CHECK(cuDeviceGetName(dev_name, sizeof(dev_name), dev));
    printf("[1/6] CUDA initialized on '%s' (Driver %d)\n", dev_name, drv_ver);

    CUcontext cu_ctx = NULL;
    CUstream stream = NULL;
    CU_CHECK(cuCtxCreate_v2(&cu_ctx, 0, dev));
    CU_CHECK(cuStreamCreate(&stream, 0));

    void *h_optix = load_libnvoptix();
    if (!h_optix) {
        fprintf(stderr, "FAIL: dlopen(libnvoptix.dylib): %s\n", dlerror());
        return 1;
    }
    pfn_optixQueryFunctionTable qft =
        (pfn_optixQueryFunctionTable)dlsym(h_optix, "optixQueryFunctionTable");
    if (!qft) {
        fprintf(stderr, "FAIL: dlsym(optixQueryFunctionTable) failed\n");
        return 1;
    }

    OptixFunctionTable tbl;
    memset(&tbl, 0, sizeof(tbl));
    OptixResult qrc = qft(NV_OPTIX_ABI_VERSION, 0, NULL, NULL, &tbl, sizeof(tbl));
    if (qrc != OPTIX_SUCCESS) {
        fprintf(stderr, "FAIL: optixQueryFunctionTable(87, sz=%zu) -> %d\n",
                sizeof(tbl), (int)qrc);
        return 1;
    }
    void **raw_slots = (void **)&tbl;
    for (size_t i = 0; i < 48; i++) {
        if (!raw_slots[i]) {
            fprintf(stderr, "FAIL: OptixFunctionTable slot %zu is NULL\n", i);
            return 1;
        }
    }

    /* 2. Create OptixDeviceContext with log callback & query RT-Core version */
    int log_cookie = 5070;
    OptixDeviceContextOptions ctx_opts = {
        .logCallbackFunction = test_optix_log_cb,
        .logCallbackData = &log_cookie,
        .logCallbackLevel = 4,
        .validationMode = OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_OFF,
    };
    OptixDeviceContext optix_ctx = NULL;
    OPTIX_CHECK(tbl, tbl.optixDeviceContextCreate(cu_ctx, &ctx_opts, &optix_ctx));

    /* Test Windows/host cache path translation inside nv-vm */
    OPTIX_CHECK(tbl, tbl.optixDeviceContextSetCacheLocation(optix_ctx, "C:\\Temp\\OptiXCache"));
    char guest_cache_loc[256] = {0};
    OPTIX_CHECK(tbl, tbl.optixDeviceContextGetCacheLocation(
                         optix_ctx, guest_cache_loc, sizeof(guest_cache_loc)));

    unsigned int rtcore_ver = 0, max_graph_depth = 0, ser_flags = 0;
    OPTIX_CHECK(tbl, tbl.optixDeviceContextGetProperty(
                         optix_ctx, OPTIX_DEVICE_PROPERTY_RTCORE_VERSION,
                         &rtcore_ver, sizeof(rtcore_ver)));
    OPTIX_CHECK(tbl, tbl.optixDeviceContextGetProperty(
                         optix_ctx, OPTIX_DEVICE_PROPERTY_LIMIT_MAX_TRAVERSABLE_GRAPH_DEPTH,
                         &max_graph_depth, sizeof(max_graph_depth)));
    OPTIX_CHECK(tbl, tbl.optixDeviceContextGetProperty(
                         optix_ctx, OPTIX_DEVICE_PROPERTY_SHADER_EXECUTION_REORDERING,
                         &ser_flags, sizeof(ser_flags)));
    printf("[2/6] OptixDeviceContext ready: Blackwell RT-Core version=%u, maxGraphDepth=%u, SER=0x%x, cache='%s' (logs=%u)\n",
           rtcore_ver, max_graph_depth, ser_flags, guest_cache_loc, g_log_count);
    if (rtcore_ver == 0) {
        fprintf(stderr, "FAIL: expected non-zero hardware RT-Core version on RTX 5070\n");
        return 1;
    }

    /* 3. Build & compact hardware BVH (GAS) for 3D triangle */
    static const float k_tri_verts[9] = {
        -0.6f, -0.6f, 0.0f,
         0.6f, -0.6f, 0.0f,
         0.0f,  0.6f, 0.0f,
    };
    CUdeviceptr d_verts = 0;
    CU_CHECK(cuMemAlloc_v2(&d_verts, sizeof(k_tri_verts)));
    CU_CHECK(cuMemcpyHtoD_v2(d_verts, k_tri_verts, sizeof(k_tri_verts)));

    unsigned int tri_flags[1] = { OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT };
    OptixBuildInput bi;
    memset(&bi, 0, sizeof(bi));
    bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    bi.triangleArray.vertexBuffers = &d_verts;
    bi.triangleArray.numVertices = 3;
    bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    bi.triangleArray.vertexStrideInBytes = 3 * sizeof(float);
    bi.triangleArray.flags = tri_flags;
    bi.triangleArray.numSbtRecords = 1;

    OptixAccelBuildOptions accel_opts;
    memset(&accel_opts, 0, sizeof(accel_opts));
    accel_opts.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION | OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    accel_opts.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes gas_sizes;
    memset(&gas_sizes, 0, sizeof(gas_sizes));
    OPTIX_CHECK(tbl, tbl.optixAccelComputeMemoryUsage(optix_ctx, &accel_opts, &bi, 1, &gas_sizes));

    CUdeviceptr d_gas_temp = 0, d_gas_raw = 0, d_compacted_sz = 0, d_gas_compact = 0;
    CU_CHECK(cuMemAlloc_v2(&d_gas_temp, gas_sizes.tempSizeInBytes));
    CU_CHECK(cuMemAlloc_v2(&d_gas_raw, gas_sizes.outputSizeInBytes));
    CU_CHECK(cuMemAlloc_v2(&d_compacted_sz, sizeof(uint64_t)));

    OptixAccelEmitDesc emit_compact = {
        .result = d_compacted_sz,
        .type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE,
    };
    OptixTraversableHandle raw_gas_handle = 0;
    OPTIX_CHECK(tbl, tbl.optixAccelBuild(
                         optix_ctx, stream, &accel_opts, &bi, 1,
                         d_gas_temp, gas_sizes.tempSizeInBytes,
                         d_gas_raw, gas_sizes.outputSizeInBytes,
                         &raw_gas_handle, &emit_compact, 1));
    CU_CHECK(cuStreamSynchronize(stream));

    uint64_t compacted_bytes = 0;
    CU_CHECK(cuMemcpyDtoH_v2(&compacted_bytes, d_compacted_sz, sizeof(compacted_bytes)));
    if (compacted_bytes == 0) {
        fprintf(stderr, "FAIL: compacted GAS size is 0\n");
        return 1;
    }
    CU_CHECK(cuMemAlloc_v2(&d_gas_compact, (size_t)compacted_bytes));
    OptixTraversableHandle gas_handle = 0;
    OPTIX_CHECK(tbl, tbl.optixAccelCompact(
                         optix_ctx, stream, raw_gas_handle,
                         d_gas_compact, (size_t)compacted_bytes, &gas_handle));
    CU_CHECK(cuStreamSynchronize(stream));
    CU_CHECK(cuMemFree_v2(d_gas_temp));
    CU_CHECK(cuMemFree_v2(d_gas_raw));
    CU_CHECK(cuMemFree_v2(d_compacted_sz));
    printf("[3/6] Hardware BVH GAS built & compacted: raw=%zu B -> compact=%llu B (handle=0x%llx)\n",
           gas_sizes.outputSizeInBytes,
           (unsigned long long)compacted_bytes,
           (unsigned long long)gas_handle);

    /* 4. ModuleCreateWithTasks + TaskExecute + BuiltinISModuleGet + Pipeline + 64x64 Launch */
    OptixModuleCompileOptions mod_opts;
    memset(&mod_opts, 0, sizeof(mod_opts));
    mod_opts.maxRegisterCount = 0;
    mod_opts.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    mod_opts.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;

    OptixPipelineCompileOptions pipe_opts;
    memset(&pipe_opts, 0, sizeof(pipe_opts));
    pipe_opts.usesMotionBlur = 0;
    pipe_opts.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pipe_opts.numPayloadValues = 3;
    pipe_opts.numAttributeValues = 2;
    pipe_opts.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pipe_opts.pipelineLaunchParamsVariableName = "params";
    pipe_opts.usesPrimitiveTypeFlags =
        (unsigned int)OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE |
        (unsigned int)OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_QUADRATIC_BSPLINE |
        (unsigned int)OPTIX_PRIMITIVE_TYPE_FLAGS_SPHERE;

    char compile_log[2048] = {0};
    size_t compile_log_sz = sizeof(compile_log);
    OptixModule rt_mod = NULL;
    OptixTask first_task = NULL;
    OPTIX_CHECK(tbl, tbl.optixModuleCreateWithTasks(
                         optix_ctx, &mod_opts, &pipe_opts,
                         k_optix_rt_ptx, strlen(k_optix_rt_ptx),
                         compile_log, &compile_log_sz,
                         &rt_mod, &first_task));

    OptixTask task_queue[256];
    uint32_t q_head = 0, q_tail = 0, executed_tasks = 0;
    if (first_task) task_queue[q_tail++] = first_task;
    while (q_head < q_tail) {
        OptixTask cur = task_queue[q_head++];
        OptixTask spawned[32];
        unsigned int n_spawned = 0;
        OPTIX_CHECK(tbl, tbl.optixTaskExecute(cur, spawned, 32, &n_spawned));
        executed_tasks++;
        for (unsigned int i = 0; i < n_spawned && q_tail < 256; i++) {
            task_queue[q_tail++] = spawned[i];
        }
    }
    OptixModuleCompileState comp_state = OPTIX_MODULE_COMPILE_STATE_NOT_STARTED;
    OPTIX_CHECK(tbl, tbl.optixModuleGetCompilationState(rt_mod, &comp_state));
    if (comp_state != OPTIX_MODULE_COMPILE_STATE_COMPLETED) {
        fprintf(stderr, "FAIL: expected MODULE_COMPILE_STATE_COMPLETED (0x2364), got 0x%x\n",
                (unsigned)comp_state);
        return 1;
    }

    /* Verify built-in curve & sphere IS modules from /usr/share/nvidia/nvoptix.bin */
    OptixBuiltinISOptions curve_is_opts = {
        .builtinISModuleType = OPTIX_PRIMITIVE_TYPE_ROUND_QUADRATIC_BSPLINE,
        .usesMotionBlur = 0,
        .buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE,
        .curveEndcapFlags = 0,
    };
    OptixModule curve_is_mod = NULL;
    OPTIX_CHECK(tbl, tbl.optixBuiltinISModuleGet(
                         optix_ctx, &mod_opts, &pipe_opts, &curve_is_opts, &curve_is_mod));

    OptixBuiltinISOptions sphere_is_opts = {
        .builtinISModuleType = OPTIX_PRIMITIVE_TYPE_SPHERE,
        .usesMotionBlur = 0,
        .buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE,
        .curveEndcapFlags = 0,
    };
    OptixModule sphere_is_mod = NULL;
    OPTIX_CHECK(tbl, tbl.optixBuiltinISModuleGet(
                         optix_ctx, &mod_opts, &pipe_opts, &sphere_is_opts, &sphere_is_mod));
    if (!curve_is_mod || !sphere_is_mod) {
        fprintf(stderr, "FAIL: optixBuiltinISModuleGet returned NULL module\n");
        return 1;
    }

    OptixProgramGroupDesc pg_descs[3];
    memset(pg_descs, 0, sizeof(pg_descs));
    pg_descs[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    pg_descs[0].raygen.module = rt_mod;
    pg_descs[0].raygen.entryFunctionName = "__raygen__rg";

    pg_descs[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    pg_descs[1].miss.module = rt_mod;
    pg_descs[1].miss.entryFunctionName = "__miss__ms";

    pg_descs[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    pg_descs[2].hitgroup.moduleCH = rt_mod;
    pg_descs[2].hitgroup.entryFunctionNameCH = "__closesthit__ch";

    OptixProgramGroupOptions pg_opts = { .payloadType = NULL };
    OptixProgramGroup pgs[3] = { NULL, NULL, NULL };
    compile_log_sz = sizeof(compile_log);
    OPTIX_CHECK(tbl, tbl.optixProgramGroupCreate(
                         optix_ctx, pg_descs, 3, &pg_opts,
                         compile_log, &compile_log_sz, pgs));

    OptixPipelineLinkOptions link_opts = { .maxTraceDepth = 1 };
    OptixPipeline pipeline = NULL;
    compile_log_sz = sizeof(compile_log);
    OPTIX_CHECK(tbl, tbl.optixPipelineCreate(
                         optix_ctx, &pipe_opts, &link_opts, pgs, 3,
                         compile_log, &compile_log_sz, &pipeline));

    OptixStackSizes ss_rg, ss_ms, ss_hg;
    OPTIX_CHECK(tbl, tbl.optixProgramGroupGetStackSize(pgs[0], &ss_rg, pipeline));
    OPTIX_CHECK(tbl, tbl.optixProgramGroupGetStackSize(pgs[1], &ss_ms, pipeline));
    OPTIX_CHECK(tbl, tbl.optixProgramGroupGetStackSize(pgs[2], &ss_hg, pipeline));
    unsigned int max_trace_css = ss_ms.cssMS > ss_hg.cssCH ? ss_ms.cssMS : ss_hg.cssCH;
    unsigned int cont_stack = ss_rg.cssRG + max_trace_css;
    OPTIX_CHECK(tbl, tbl.optixPipelineSetStackSize(pipeline, 0, 0, cont_stack, 1));

    struct sbt_record h_sbt[3];
    memset(h_sbt, 0, sizeof(h_sbt));
    OPTIX_CHECK(tbl, tbl.optixSbtRecordPackHeader(pgs[0], &h_sbt[0]));
    OPTIX_CHECK(tbl, tbl.optixSbtRecordPackHeader(pgs[1], &h_sbt[1]));
    OPTIX_CHECK(tbl, tbl.optixSbtRecordPackHeader(pgs[2], &h_sbt[2]));

    CUdeviceptr d_sbt = 0;
    CU_CHECK(cuMemAlloc_v2(&d_sbt, sizeof(h_sbt)));
    CU_CHECK(cuMemcpyHtoD_v2(d_sbt, h_sbt, sizeof(h_sbt)));

    OptixShaderBindingTable sbt;
    memset(&sbt, 0, sizeof(sbt));
    sbt.raygenRecord = d_sbt + 0 * sizeof(struct sbt_record);
    sbt.missRecordBase = d_sbt + 1 * sizeof(struct sbt_record);
    sbt.missRecordStrideInBytes = sizeof(struct sbt_record);
    sbt.missRecordCount = 1;
    sbt.hitgroupRecordBase = d_sbt + 2 * sizeof(struct sbt_record);
    sbt.hitgroupRecordStrideInBytes = sizeof(struct sbt_record);
    sbt.hitgroupRecordCount = 1;

    const uint32_t W = 64, H = 64;
    const size_t img_bytes = (size_t)W * H * sizeof(struct float4_px);
    CUdeviceptr d_rendered = 0, d_denoised = 0, d_params = 0;
    CU_CHECK(cuMemAlloc_v2(&d_rendered, img_bytes));
    CU_CHECK(cuMemAlloc_v2(&d_denoised, img_bytes));
    CU_CHECK(cuMemsetD8_v2(d_rendered, 0, img_bytes));
    CU_CHECK(cuMemsetD8_v2(d_denoised, 0, img_bytes));

    struct launch_params h_params = {
        .image = d_rendered,
        .traversable = gas_handle,
        .width = W,
        .height = H,
    };
    CU_CHECK(cuMemAlloc_v2(&d_params, sizeof(h_params)));
    CU_CHECK(cuMemcpyHtoD_v2(d_params, &h_params, sizeof(h_params)));

    OPTIX_CHECK(tbl, tbl.optixLaunch(pipeline, stream, d_params, sizeof(h_params),
                                     &sbt, W, H, 1));
    CU_CHECK(cuStreamSynchronize(stream));
    printf("[4/6] optixModuleCreateWithTasks (%u tasks) + BuiltinIS (curve+sphere) + optixLaunch 64x64 succeeded (contStack=%u B)\n",
           executed_tasks, cont_stack);

    /* 5. Test OptiX AI Denoiser (weights from /usr/share/nvidia/nvoptix.bin) */
    OptixDenoiserOptions den_opts = {
        .guideAlbedo = 0,
        .guideNormal = 0,
        .denoiseAlpha = OPTIX_DENOISER_ALPHA_MODE_COPY,
    };
    OptixDenoiser denoiser = NULL;
    OPTIX_CHECK(tbl, tbl.optixDenoiserCreate(
                         optix_ctx, OPTIX_DENOISER_MODEL_KIND_HDR, &den_opts, &denoiser));

    OptixDenoiserSizes den_sizes;
    memset(&den_sizes, 0, sizeof(den_sizes));
    OPTIX_CHECK(tbl, tbl.optixDenoiserComputeMemoryResources(denoiser, W, H, &den_sizes));

    size_t scratch_sz = den_sizes.withoutOverlapScratchSizeInBytes;
    if (den_sizes.withOverlapScratchSizeInBytes > scratch_sz)
        scratch_sz = den_sizes.withOverlapScratchSizeInBytes;
    CUdeviceptr d_den_state = 0, d_den_scratch = 0;
    CU_CHECK(cuMemAlloc_v2(&d_den_state, den_sizes.stateSizeInBytes));
    CU_CHECK(cuMemAlloc_v2(&d_den_scratch, scratch_sz));

    OPTIX_CHECK(tbl, tbl.optixDenoiserSetup(
                         denoiser, stream, W, H,
                         d_den_state, den_sizes.stateSizeInBytes,
                         d_den_scratch, scratch_sz));

    OptixDenoiserParams den_params;
    memset(&den_params, 0, sizeof(den_params));
    den_params.blendFactor = 0.0f;

    OptixDenoiserGuideLayer guide_layer;
    memset(&guide_layer, 0, sizeof(guide_layer));

    OptixDenoiserLayer den_layer;
    memset(&den_layer, 0, sizeof(den_layer));
    den_layer.input.data = d_rendered;
    den_layer.input.width = W;
    den_layer.input.height = H;
    den_layer.input.rowStrideInBytes = W * sizeof(struct float4_px);
    den_layer.input.pixelStrideInBytes = sizeof(struct float4_px);
    den_layer.input.format = OPTIX_PIXEL_FORMAT_FLOAT4;
    den_layer.output = den_layer.input;
    den_layer.output.data = d_denoised;

    OPTIX_CHECK(tbl, tbl.optixDenoiserInvoke(
                         denoiser, stream, &den_params,
                         d_den_state, den_sizes.stateSizeInBytes,
                         &guide_layer, &den_layer, 1, 0, 0,
                         d_den_scratch, scratch_sz));
    CU_CHECK(cuStreamSynchronize(stream));
    printf("[5/6] OptiX AI Denoiser (HDR) invoked on 64x64 float4 (state=%zu B, scratch=%zu B)\n",
           den_sizes.stateSizeInBytes, scratch_sz);

    /* 6. Copy rendered & denoised pixels back to macOS host and verify */
    struct float4_px *h_rt  = (struct float4_px *)calloc(W * H, sizeof(struct float4_px));
    struct float4_px *h_den = (struct float4_px *)calloc(W * H, sizeof(struct float4_px));
    if (!h_rt || !h_den) return 1;
    CU_CHECK(cuMemcpyDtoH_v2(h_rt, d_rendered, img_bytes));
    CU_CHECK(cuMemcpyDtoH_v2(h_den, d_denoised, img_bytes));

    struct float4_px rt_center  = h_rt[32 * W + 32];
    struct float4_px rt_corner0 = h_rt[0];
    struct float4_px rt_corner1 = h_rt[63 * W + 63];
    struct float4_px dn_center  = h_den[32 * W + 32];
    struct float4_px dn_corner0 = h_den[0];

    printf("[6/6] RT center(32,32)=(%.3f, %.3f, %.3f, %.3f) corner(0,0)=(%.3f, %.3f, %.3f)\n",
           rt_center.x, rt_center.y, rt_center.z, rt_center.w,
           rt_corner0.x, rt_corner0.y, rt_corner0.z);
    printf("      Denoised center(32,32)=(%.3f, %.3f, %.3f, %.3f) corner(0,0)=(%.3f, %.3f, %.3f)\n",
           dn_center.x, dn_center.y, dn_center.z, dn_center.w,
           dn_corner0.x, dn_corner0.y, dn_corner0.z);

    bool rt_hit_ok  = (rt_center.x > 0.80f && rt_center.y > 0.75f && rt_center.z > 0.70f);
    bool rt_miss_ok = (rt_corner0.x < 0.10f && rt_corner0.y < 0.10f && rt_corner0.z < 0.15f &&
                       rt_corner1.x < 0.10f && rt_corner1.y < 0.10f && rt_corner1.z < 0.15f);
    bool dn_ok      = (isfinite(dn_center.x) && isfinite(dn_center.y) && isfinite(dn_center.z) &&
                       dn_center.x > 0.45f && dn_center.y > 0.45f && dn_center.z > 0.40f &&
                       dn_corner0.x < 0.25f && dn_corner0.y < 0.25f && dn_corner0.z < 0.30f);

    free(h_rt);
    free(h_den);

    if (!rt_hit_ok || !rt_miss_ok || !dn_ok) {
        fprintf(stderr, "FAIL: pixel validation failed (rt_hit=%d rt_miss=%d denoised=%d)\n",
                rt_hit_ok, rt_miss_ok, dn_ok);
        return 1;
    }

    /* Clean resource teardown */
    OPTIX_CHECK(tbl, tbl.optixDenoiserDestroy(denoiser));
    CU_CHECK(cuMemFree_v2(d_den_state));
    CU_CHECK(cuMemFree_v2(d_den_scratch));
    CU_CHECK(cuMemFree_v2(d_params));
    CU_CHECK(cuMemFree_v2(d_denoised));
    CU_CHECK(cuMemFree_v2(d_rendered));
    CU_CHECK(cuMemFree_v2(d_sbt));
    OPTIX_CHECK(tbl, tbl.optixPipelineDestroy(pipeline));
    for (int i = 0; i < 3; i++) {
        OPTIX_CHECK(tbl, tbl.optixProgramGroupDestroy(pgs[i]));
    }
    OPTIX_CHECK(tbl, tbl.optixModuleDestroy(rt_mod));
    CU_CHECK(cuMemFree_v2(d_gas_compact));
    CU_CHECK(cuMemFree_v2(d_verts));
    OPTIX_CHECK(tbl, tbl.optixDeviceContextDestroy(optix_ctx));
    CU_CHECK(cuStreamDestroy_v2(stream));
    CU_CHECK(cuCtxDestroy_v2(cu_ctx));
    dlclose(h_optix);

    printf("OPTIX_RT_PASS=YES\n");
    return 0;
}
