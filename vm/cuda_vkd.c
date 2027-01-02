/*
 * cuda_vkd.c — Guest ARM64 Linux CUDA Driver API worker inside nvidia-vkd.
 *
 * Drives unmodified NVIDIA 620.85.02 libcuda.so.1 + libnvidia-ptxjitcompiler.so
 * inside nv-vm, serving universal macOS libcuda.dylib and Wine nvcuda.dll
 * concurrently with Vulkan/DX12 on all 16 shared-memory bridge channels.
 */
#define _GNU_SOURCE
#include "cuda_vkd.h"
#include "nv_cuda_proto.h"

#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* CUDA Driver API ABI types (Linux ARM64 LP64 matches CUDA headers) */
typedef int      CUresult;
typedef int      CUdevice;
typedef uint64_t CUdeviceptr;
typedef void    *CUcontext;
typedef void    *CUmodule;
typedef void    *CUfunction;
typedef void    *CUstream;
typedef void    *CUevent;
typedef void    *CUlinkState;
typedef void    *CUgraph;
typedef void    *CUgraphExec;
typedef void    *CUexternalMemory;
typedef void    *CUexternalSemaphore;
typedef uint64_t CUmemGenericAllocationHandle;

#define CUDA_SUCCESS                    0
#define CUDA_ERROR_INVALID_VALUE        1
#define CUDA_ERROR_OUT_OF_MEMORY        2
#define CUDA_ERROR_NOT_INITIALIZED      3
#define CUDA_ERROR_INVALID_CONTEXT      201
#define CUDA_ERROR_NOT_SUPPORTED        801
#define CUDA_ERROR_UNKNOWN              999

#define CU_LAUNCH_PARAM_END             ((void *)0x00)
#define CU_LAUNCH_PARAM_BUFFER_POINTER  ((void *)0x01)
#define CU_LAUNCH_PARAM_BUFFER_SIZE     ((void *)0x02)

#define CU_MEMHOSTREGISTER_PORTABLE     0x01U
#define CU_MEMHOSTREGISTER_DEVICEMAP    0x02U

typedef struct { uint8_t bytes[16]; } CUuuid;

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
} CUDA_MEMCPY2D_v2;

typedef struct {
    int type;
    int id;
} CUmemLocation;

typedef struct {
    int           type;
    int           requestedHandleTypes;
    CUmemLocation location;
    void         *win32HandleMetaData;
    struct {
        unsigned char compressionType;
        unsigned char gpuDirectRDMACapable;
        unsigned short usage;
        unsigned char reserved[4];
    } allocFlags;
} CUmemAllocationProp;

typedef struct {
    CUmemLocation location;
    unsigned int  flags;
} CUmemAccessDesc;

typedef struct {
    int type;
    union {
        int fd;
        struct { void *handle; const void *name; } win32;
        const void *nvSciBufObject;
    } handle;
    uint64_t size;
    unsigned int flags;
    unsigned int reserved[16];
} CUDA_EXTERNAL_MEMORY_HANDLE_DESC;

typedef struct {
    uint64_t offset;
    uint64_t size;
    unsigned int flags;
    unsigned int reserved[16];
} CUDA_EXTERNAL_MEMORY_BUFFER_DESC;

typedef struct {
    int type;
    union {
        int fd;
        struct { void *handle; const void *name; } win32;
        const void *nvSciSyncObj;
    } handle;
    unsigned int flags;
    unsigned int reserved[16];
} CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC;

typedef struct {
    struct {
        struct { uint64_t value; } fence;
        union { void *fence; uint64_t reserved; } nvSciSync;
        struct { uint64_t key; } keyedMutex;
        unsigned int reserved[12];
    } params;
    unsigned int flags;
    unsigned int reserved[16];
} CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS;

typedef struct {
    struct {
        struct { uint64_t value; } fence;
        union { void *fence; uint64_t reserved; } nvSciSync;
        struct { uint64_t key; unsigned int timeoutMs; } keyedMutex;
        unsigned int reserved[10];
    } params;
    unsigned int flags;
    unsigned int reserved[16];
} CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS;

/* Dynamically loaded real NVIDIA libcuda.so.1 function table */
static struct {
    bool loaded;
    void *lib;

    CUresult (*cuInit)(unsigned int);
    CUresult (*cuDriverGetVersion)(int *);
    CUresult (*cuDeviceGetCount)(int *);
    CUresult (*cuDeviceGet)(CUdevice *, int);
    CUresult (*cuDeviceGetName)(char *, int, CUdevice);
    CUresult (*cuDeviceGetUuid)(CUuuid *, CUdevice);
    CUresult (*cuDeviceTotalMem)(size_t *, CUdevice);
    CUresult (*cuDeviceGetAttribute)(int *, int, CUdevice);
    CUresult (*cuDeviceGetPCIBusId)(char *, int, CUdevice);
    CUresult (*cuDeviceGetByPCIBusId)(CUdevice *, const char *);
    CUresult (*cuDeviceCanAccessPeer)(int *, CUdevice, CUdevice);

    CUresult (*cuCtxCreate)(CUcontext *, unsigned int, CUdevice);
    CUresult (*cuCtxDestroy)(CUcontext);
    CUresult (*cuCtxSetCurrent)(CUcontext);
    CUresult (*cuCtxSynchronize)(void);
    CUresult (*cuCtxGetApiVersion)(CUcontext, unsigned int *);
    CUresult (*cuCtxGetLimit)(size_t *, int);
    CUresult (*cuCtxSetLimit)(int, size_t);
    CUresult (*cuCtxGetCacheConfig)(int *);
    CUresult (*cuCtxSetCacheConfig)(int);
    CUresult (*cuCtxGetFlags)(unsigned int *);
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
    CUresult (*cuDevicePrimaryCtxRelease)(CUdevice);
    CUresult (*cuDevicePrimaryCtxReset)(CUdevice);
    CUresult (*cuDevicePrimaryCtxGetState)(CUdevice, unsigned int *, int *);
    CUresult (*cuDevicePrimaryCtxSetFlags)(CUdevice, unsigned int);

    CUresult (*cuMemAlloc)(CUdeviceptr *, size_t);
    CUresult (*cuMemAllocPitch)(CUdeviceptr *, size_t *, size_t, size_t, unsigned int);
    CUresult (*cuMemFree)(CUdeviceptr);
    CUresult (*cuMemGetInfo)(size_t *, size_t *);
    CUresult (*cuMemGetAddressRange)(CUdeviceptr *, size_t *, CUdeviceptr);
    CUresult (*cuPointerGetAttribute)(void *, int, CUdeviceptr);
    CUresult (*cuMemAllocManaged)(CUdeviceptr *, size_t, unsigned int);
    CUresult (*cuMemPrefetchAsync)(CUdeviceptr, size_t, CUdevice, CUstream);
    CUresult (*cuMemAdvise)(CUdeviceptr, size_t, int, CUdevice);

    CUresult (*cuMemHostRegister)(void *, size_t, unsigned int);
    CUresult (*cuMemHostUnregister)(void *);
    CUresult (*cuMemHostGetDevicePointer)(CUdeviceptr *, void *, unsigned int);

    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, CUstream);
    CUresult (*cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
    CUresult (*cuMemcpyDtoHAsync)(void *, CUdeviceptr, size_t, CUstream);
    CUresult (*cuMemcpyDtoD)(CUdeviceptr, CUdeviceptr, size_t);
    CUresult (*cuMemcpyDtoDAsync)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
    CUresult (*cuMemcpy2D)(const CUDA_MEMCPY2D_v2 *);
    CUresult (*cuMemcpy2DAsync)(const CUDA_MEMCPY2D_v2 *, CUstream);
    CUresult (*cuMemsetD8)(CUdeviceptr, unsigned char, size_t);
    CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream);
    CUresult (*cuMemsetD16)(CUdeviceptr, unsigned short, size_t);
    CUresult (*cuMemsetD16Async)(CUdeviceptr, unsigned short, size_t, CUstream);
    CUresult (*cuMemsetD32)(CUdeviceptr, unsigned int, size_t);
    CUresult (*cuMemsetD32Async)(CUdeviceptr, unsigned int, size_t, CUstream);

    CUresult (*cuModuleLoadData)(CUmodule *, const void *);
    CUresult (*cuModuleUnload)(CUmodule);
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*cuModuleGetGlobal)(CUdeviceptr *, size_t *, CUmodule, const char *);
    CUresult (*cuFuncGetAttribute)(int *, int, CUfunction);
    CUresult (*cuFuncSetAttribute)(CUfunction, int, int);
    CUresult (*cuFuncSetCacheConfig)(CUfunction, int);
    CUresult (*cuFuncGetParamInfo)(CUfunction, size_t, size_t *, size_t *);
    CUresult (*cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags)(int *, CUfunction, int, size_t, unsigned int);
    CUresult (*cuOccupancyMaxPotentialBlockSize)(int *, int *, CUfunction, void *, size_t, int);

    CUresult (*cuLinkCreate)(unsigned int, int *, void **, CUlinkState *);
    CUresult (*cuLinkAddData)(CUlinkState, int, void *, size_t, const char *, unsigned int, int *, void **);
    CUresult (*cuLinkComplete)(CUlinkState, void **, size_t *);
    CUresult (*cuLinkDestroy)(CUlinkState);

    CUresult (*cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, CUstream, void **, void **);
    CUresult (*cuLaunchCooperativeKernel)(CUfunction, unsigned int, unsigned int, unsigned int,
                                          unsigned int, unsigned int, unsigned int,
                                          unsigned int, CUstream, void **);

    CUresult (*cuStreamCreate)(CUstream *, unsigned int);
    CUresult (*cuStreamCreateWithPriority)(CUstream *, unsigned int, int);
    CUresult (*cuStreamDestroy)(CUstream);
    CUresult (*cuStreamSynchronize)(CUstream);
    CUresult (*cuStreamQuery)(CUstream);
    CUresult (*cuStreamWaitEvent)(CUstream, CUevent, unsigned int);
    CUresult (*cuStreamGetFlags)(CUstream, unsigned int *);
    CUresult (*cuStreamGetPriority)(CUstream, int *);
    CUresult (*cuEventCreate)(CUevent *, unsigned int);
    CUresult (*cuEventDestroy)(CUevent);
    CUresult (*cuEventRecord)(CUevent, CUstream);
    CUresult (*cuEventSynchronize)(CUevent);
    CUresult (*cuEventQuery)(CUevent);
    CUresult (*cuEventElapsedTime)(float *, CUevent, CUevent);

    CUresult (*cuMemGetAllocationGranularity)(size_t *, const CUmemAllocationProp *, int);
    CUresult (*cuMemAddressReserve)(CUdeviceptr *, size_t, size_t, CUdeviceptr, unsigned long long);
    CUresult (*cuMemAddressFree)(CUdeviceptr, size_t);
    CUresult (*cuMemCreate)(CUmemGenericAllocationHandle *, size_t, const CUmemAllocationProp *, unsigned long long);
    CUresult (*cuMemRelease)(CUmemGenericAllocationHandle);
    CUresult (*cuMemMap)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
    CUresult (*cuMemUnmap)(CUdeviceptr, size_t);
    CUresult (*cuMemSetAccess)(CUdeviceptr, size_t, const CUmemAccessDesc *, size_t);
    CUresult (*cuMemGetAccess)(unsigned long long *, const CUmemLocation *, CUdeviceptr);

    CUresult (*cuStreamBeginCapture)(CUstream, int);
    CUresult (*cuStreamEndCapture)(CUstream, CUgraph *);
    CUresult (*cuStreamIsCapturing)(CUstream, int *);
    CUresult (*cuGraphCreate)(CUgraph *, unsigned int);
    CUresult (*cuGraphDestroy)(CUgraph);
    CUresult (*cuGraphInstantiateWithFlags)(CUgraphExec *, CUgraph, unsigned long long);
    CUresult (*cuGraphInstantiate)(CUgraphExec *, CUgraph, void *, char *, size_t);
    CUresult (*cuGraphLaunch)(CUgraphExec, CUstream);
    CUresult (*cuGraphUpload)(CUgraphExec, CUstream);
    CUresult (*cuGraphExecDestroy)(CUgraphExec);
    CUresult (*cuGraphExecUpdate)(CUgraphExec, CUgraph, void *);

    CUresult (*cuImportExternalMemory)(CUexternalMemory *, const CUDA_EXTERNAL_MEMORY_HANDLE_DESC *);
    CUresult (*cuExternalMemoryGetMappedBuffer)(CUdeviceptr *, CUexternalMemory, const CUDA_EXTERNAL_MEMORY_BUFFER_DESC *);
    CUresult (*cuDestroyExternalMemory)(CUexternalMemory);
    CUresult (*cuImportExternalSemaphore)(CUexternalSemaphore *, const CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC *);
    CUresult (*cuSignalExternalSemaphoresAsync)(const CUexternalSemaphore *, const CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS *, unsigned int, CUstream);
    CUresult (*cuWaitExternalSemaphoresAsync)(const CUexternalSemaphore *, const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS *, unsigned int, CUstream);
    CUresult (*cuDestroyExternalSemaphore)(CUexternalSemaphore);
} g_cu;

static void *cu_sym(const char *s1, const char *s2) {
    void *p = dlsym(g_cu.lib, s1);
    if (!p && s2) p = dlsym(g_cu.lib, s2);
    return p;
}

bool cuda_vkd_init(void *libcuda_handle) {
    if (g_cu.loaded) return true;
    g_cu.lib = libcuda_handle ? libcuda_handle : dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!g_cu.lib) return false;

    #define LOAD(field, s1, s2) g_cu.field = cu_sym(s1, s2)
    LOAD(cuInit, "cuInit", NULL);
    LOAD(cuDriverGetVersion, "cuDriverGetVersion", NULL);
    LOAD(cuDeviceGetCount, "cuDeviceGetCount", NULL);
    LOAD(cuDeviceGet, "cuDeviceGet", NULL);
    LOAD(cuDeviceGetName, "cuDeviceGetName", NULL);
    LOAD(cuDeviceGetUuid, "cuDeviceGetUuid_v2", "cuDeviceGetUuid");
    LOAD(cuDeviceTotalMem, "cuDeviceTotalMem_v2", "cuDeviceTotalMem");
    LOAD(cuDeviceGetAttribute, "cuDeviceGetAttribute", NULL);
    LOAD(cuDeviceGetPCIBusId, "cuDeviceGetPCIBusId", NULL);
    LOAD(cuDeviceGetByPCIBusId, "cuDeviceGetByPCIBusId", NULL);
    LOAD(cuDeviceCanAccessPeer, "cuDeviceCanAccessPeer", NULL);

    LOAD(cuCtxCreate, "cuCtxCreate_v2", "cuCtxCreate");
    LOAD(cuCtxDestroy, "cuCtxDestroy_v2", "cuCtxDestroy");
    LOAD(cuCtxSetCurrent, "cuCtxSetCurrent", NULL);
    LOAD(cuCtxSynchronize, "cuCtxSynchronize", NULL);
    LOAD(cuCtxGetApiVersion, "cuCtxGetApiVersion", NULL);
    LOAD(cuCtxGetLimit, "cuCtxGetLimit", NULL);
    LOAD(cuCtxSetLimit, "cuCtxSetLimit", NULL);
    LOAD(cuCtxGetCacheConfig, "cuCtxGetCacheConfig", NULL);
    LOAD(cuCtxSetCacheConfig, "cuCtxSetCacheConfig", NULL);
    LOAD(cuCtxGetFlags, "cuCtxGetFlags", NULL);
    LOAD(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain", NULL);
    LOAD(cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease");
    LOAD(cuDevicePrimaryCtxReset, "cuDevicePrimaryCtxReset_v2", "cuDevicePrimaryCtxReset");
    LOAD(cuDevicePrimaryCtxGetState, "cuDevicePrimaryCtxGetState", NULL);
    LOAD(cuDevicePrimaryCtxSetFlags, "cuDevicePrimaryCtxSetFlags_v2", "cuDevicePrimaryCtxSetFlags");

    LOAD(cuMemAlloc, "cuMemAlloc_v2", "cuMemAlloc");
    LOAD(cuMemAllocPitch, "cuMemAllocPitch_v2", "cuMemAllocPitch");
    LOAD(cuMemFree, "cuMemFree_v2", "cuMemFree");
    LOAD(cuMemGetInfo, "cuMemGetInfo_v2", "cuMemGetInfo");
    LOAD(cuMemGetAddressRange, "cuMemGetAddressRange_v2", "cuMemGetAddressRange");
    LOAD(cuPointerGetAttribute, "cuPointerGetAttribute", NULL);
    LOAD(cuMemAllocManaged, "cuMemAllocManaged", NULL);
    LOAD(cuMemPrefetchAsync, "cuMemPrefetchAsync", NULL);
    LOAD(cuMemAdvise, "cuMemAdvise", NULL);

    LOAD(cuMemHostRegister, "cuMemHostRegister_v2", "cuMemHostRegister");
    LOAD(cuMemHostUnregister, "cuMemHostUnregister", NULL);
    LOAD(cuMemHostGetDevicePointer, "cuMemHostGetDevicePointer_v2", "cuMemHostGetDevicePointer");

    LOAD(cuMemcpyHtoD, "cuMemcpyHtoD_v2", "cuMemcpyHtoD");
    LOAD(cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync");
    LOAD(cuMemcpyDtoH, "cuMemcpyDtoH_v2", "cuMemcpyDtoH");
    LOAD(cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync");
    LOAD(cuMemcpyDtoD, "cuMemcpyDtoD_v2", "cuMemcpyDtoD");
    LOAD(cuMemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2", "cuMemcpyDtoDAsync");
    LOAD(cuMemcpy2D, "cuMemcpy2D_v2", "cuMemcpy2D");
    LOAD(cuMemcpy2DAsync, "cuMemcpy2DAsync_v2", "cuMemcpy2DAsync");
    LOAD(cuMemsetD8, "cuMemsetD8_v2", "cuMemsetD8");
    LOAD(cuMemsetD8Async, "cuMemsetD8Async", NULL);
    LOAD(cuMemsetD16, "cuMemsetD16_v2", "cuMemsetD16");
    LOAD(cuMemsetD16Async, "cuMemsetD16Async", NULL);
    LOAD(cuMemsetD32, "cuMemsetD32_v2", "cuMemsetD32");
    LOAD(cuMemsetD32Async, "cuMemsetD32Async", NULL);

    LOAD(cuModuleLoadData, "cuModuleLoadData", NULL);
    LOAD(cuModuleUnload, "cuModuleUnload", NULL);
    LOAD(cuModuleGetFunction, "cuModuleGetFunction", NULL);
    LOAD(cuModuleGetGlobal, "cuModuleGetGlobal_v2", "cuModuleGetGlobal");
    LOAD(cuFuncGetAttribute, "cuFuncGetAttribute", NULL);
    LOAD(cuFuncSetAttribute, "cuFuncSetAttribute", NULL);
    LOAD(cuFuncSetCacheConfig, "cuFuncSetCacheConfig", NULL);
    LOAD(cuFuncGetParamInfo, "cuFuncGetParamInfo", NULL);
    LOAD(cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags,
         "cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags", NULL);
    LOAD(cuOccupancyMaxPotentialBlockSize, "cuOccupancyMaxPotentialBlockSize", NULL);

    LOAD(cuLinkCreate, "cuLinkCreate_v2", "cuLinkCreate");
    LOAD(cuLinkAddData, "cuLinkAddData_v2", "cuLinkAddData");
    LOAD(cuLinkComplete, "cuLinkComplete", NULL);
    LOAD(cuLinkDestroy, "cuLinkDestroy", NULL);

    LOAD(cuLaunchKernel, "cuLaunchKernel", NULL);
    LOAD(cuLaunchCooperativeKernel, "cuLaunchCooperativeKernel", NULL);

    LOAD(cuStreamCreate, "cuStreamCreate", NULL);
    LOAD(cuStreamCreateWithPriority, "cuStreamCreateWithPriority", NULL);
    LOAD(cuStreamDestroy, "cuStreamDestroy_v2", "cuStreamDestroy");
    LOAD(cuStreamSynchronize, "cuStreamSynchronize", NULL);
    LOAD(cuStreamQuery, "cuStreamQuery", NULL);
    LOAD(cuStreamWaitEvent, "cuStreamWaitEvent", NULL);
    LOAD(cuStreamGetFlags, "cuStreamGetFlags", NULL);
    LOAD(cuStreamGetPriority, "cuStreamGetPriority", NULL);
    LOAD(cuEventCreate, "cuEventCreate", NULL);
    LOAD(cuEventDestroy, "cuEventDestroy_v2", "cuEventDestroy");
    LOAD(cuEventRecord, "cuEventRecord", NULL);
    LOAD(cuEventSynchronize, "cuEventSynchronize", NULL);
    LOAD(cuEventQuery, "cuEventQuery", NULL);
    LOAD(cuEventElapsedTime, "cuEventElapsedTime", NULL);

    LOAD(cuMemGetAllocationGranularity, "cuMemGetAllocationGranularity", NULL);
    LOAD(cuMemAddressReserve, "cuMemAddressReserve", NULL);
    LOAD(cuMemAddressFree, "cuMemAddressFree", NULL);
    LOAD(cuMemCreate, "cuMemCreate", NULL);
    LOAD(cuMemRelease, "cuMemRelease", NULL);
    LOAD(cuMemMap, "cuMemMap", NULL);
    LOAD(cuMemUnmap, "cuMemUnmap", NULL);
    LOAD(cuMemSetAccess, "cuMemSetAccess", NULL);
    LOAD(cuMemGetAccess, "cuMemGetAccess", NULL);

    LOAD(cuStreamBeginCapture, "cuStreamBeginCapture_v2", "cuStreamBeginCapture");
    LOAD(cuStreamEndCapture, "cuStreamEndCapture", NULL);
    LOAD(cuStreamIsCapturing, "cuStreamIsCapturing", NULL);
    LOAD(cuGraphCreate, "cuGraphCreate", NULL);
    LOAD(cuGraphDestroy, "cuGraphDestroy", NULL);
    LOAD(cuGraphInstantiateWithFlags, "cuGraphInstantiateWithFlags", NULL);
    LOAD(cuGraphInstantiate, "cuGraphInstantiate_v2", "cuGraphInstantiate");
    LOAD(cuGraphLaunch, "cuGraphLaunch", NULL);
    LOAD(cuGraphUpload, "cuGraphUpload", NULL);
    LOAD(cuGraphExecDestroy, "cuGraphExecDestroy", NULL);
    LOAD(cuGraphExecUpdate, "cuGraphExecUpdate_v2", "cuGraphExecUpdate");

    LOAD(cuImportExternalMemory, "cuImportExternalMemory", NULL);
    LOAD(cuExternalMemoryGetMappedBuffer, "cuExternalMemoryGetMappedBuffer", NULL);
    LOAD(cuDestroyExternalMemory, "cuDestroyExternalMemory", NULL);
    LOAD(cuImportExternalSemaphore, "cuImportExternalSemaphore", NULL);
    LOAD(cuSignalExternalSemaphoresAsync, "cuSignalExternalSemaphoresAsync", NULL);
    LOAD(cuWaitExternalSemaphoresAsync, "cuWaitExternalSemaphoresAsync", NULL);
    LOAD(cuDestroyExternalSemaphore, "cuDestroyExternalSemaphore", NULL);
    #undef LOAD

    g_cu.loaded = (g_cu.cuInit != NULL && g_cu.cuLaunchKernel != NULL);
    if (g_cu.loaded) {
        fprintf(stderr, "[cuda-vkd] Real NVIDIA libcuda.so.1 initialized (param_info=%d, vmm=%d, graph=%d, ext=%d)\n",
                g_cu.cuFuncGetParamInfo != NULL,
                g_cu.cuMemCreate != NULL,
                g_cu.cuGraphCreate != NULL,
                g_cu.cuImportExternalMemory != NULL);
    }
    return g_cu.loaded;
}

/* ============================================================================
 * Per-Session Resource Tracking (for leak-free cleanup on client disconnect)
 * ============================================================================ */
#define CU_MAX_SESSIONS   32
#define CU_MAX_CTX        32
#define CU_MAX_HOST_ALLOC 256
#define CU_MAX_FUNCS      1024

typedef struct {
    bool        in_use;
    bool        is_primary;
    CUdevice    dev;
    uint32_t    primary_ref;
    CUcontext   ctx;
} cu_ctx_ent_t;

typedef struct {
    bool        in_use;
    uint64_t    host_id;
    uint32_t    slab_idx;
    uint64_t    sub_off;
    uint64_t    g_ram_off;
    uint64_t    aligned_sz;
    uint64_t    req_sz;
    void       *va;
    CUdeviceptr dev_ptr;
    uint32_t    flags;
    bool        registered;
    CUcontext   reg_ctx;
} cu_host_ent_t;

typedef struct {
    bool       in_use;
    CUfunction fn;
    uint32_t   param_count;
    uint32_t   param_total;
    struct nv_cu_param_desc params[NV_CUDA_MAX_PARAMS];
    bool       has_param_info;
} cu_func_ent_t;

typedef struct {
    bool             in_use;
    uint64_t         session_id;
    pthread_mutex_t  mtx;
    cu_ctx_ent_t     ctxs[CU_MAX_CTX];
    cu_host_ent_t    hosts[CU_MAX_HOST_ALLOC];
    cu_func_ent_t    funcs[CU_MAX_FUNCS];
    uint64_t         next_host_id;
} cu_session_t;

static pthread_mutex_t g_sess_mtx = PTHREAD_MUTEX_INITIALIZER;
static cu_session_t    g_sessions[CU_MAX_SESSIONS];

static cu_session_t *sess_get(uint64_t sid, bool create) {
    pthread_mutex_lock(&g_sess_mtx);
    cu_session_t *free_slot = NULL;
    for (int i = 0; i < CU_MAX_SESSIONS; i++) {
        if (g_sessions[i].in_use && g_sessions[i].session_id == sid) {
            pthread_mutex_unlock(&g_sess_mtx);
            return &g_sessions[i];
        }
        if (!g_sessions[i].in_use && !free_slot) free_slot = &g_sessions[i];
    }
    if (create && free_slot) {
        memset(free_slot, 0, sizeof(*free_slot));
        free_slot->in_use = true;
        free_slot->session_id = sid;
        free_slot->next_host_id = 1;
        pthread_mutex_init(&free_slot->mtx, NULL);
        pthread_mutex_unlock(&g_sess_mtx);
        return free_slot;
    }
    pthread_mutex_unlock(&g_sess_mtx);
    return NULL;
}

static void sess_track_ctx(cu_session_t *s, CUcontext ctx, bool is_primary, CUdevice dev) {
    pthread_mutex_lock(&s->mtx);
    for (int i = 0; i < CU_MAX_CTX; i++) {
        if (s->ctxs[i].in_use && s->ctxs[i].ctx == ctx) {
            if (is_primary) s->ctxs[i].primary_ref++;
            pthread_mutex_unlock(&s->mtx);
            return;
        }
    }
    for (int i = 0; i < CU_MAX_CTX; i++) {
        if (!s->ctxs[i].in_use) {
            s->ctxs[i].in_use = true;
            s->ctxs[i].ctx = ctx;
            s->ctxs[i].is_primary = is_primary;
            s->ctxs[i].dev = dev;
            s->ctxs[i].primary_ref = is_primary ? 1U : 0U;
            break;
        }
    }
    pthread_mutex_unlock(&s->mtx);
}

static void sess_untrack_ctx(cu_session_t *s, CUcontext ctx, bool is_primary, CUdevice dev) {
    pthread_mutex_lock(&s->mtx);
    for (int i = 0; i < CU_MAX_CTX; i++) {
        if (!s->ctxs[i].in_use) continue;
        if ((!is_primary && s->ctxs[i].ctx == ctx) ||
            (is_primary && s->ctxs[i].is_primary && s->ctxs[i].dev == dev)) {
            if (is_primary && s->ctxs[i].primary_ref > 1) {
                s->ctxs[i].primary_ref--;
            } else {
                s->ctxs[i].in_use = false;
            }
            break;
        }
    }
    pthread_mutex_unlock(&s->mtx);
}

static cu_host_ent_t *sess_find_host_locked(cu_session_t *s, uint64_t host_id) {
    for (int i = 0; i < CU_MAX_HOST_ALLOC; i++) {
        if (s->hosts[i].in_use && s->hosts[i].host_id == host_id) return &s->hosts[i];
    }
    return NULL;
}

static void sess_cache_func(cu_session_t *s, CUfunction fn, const struct nv_cu_get_func_resp *fr) {
    pthread_mutex_lock(&s->mtx);
    int empty = -1;
    for (int i = 0; i < CU_MAX_FUNCS; i++) {
        if (s->funcs[i].in_use && s->funcs[i].fn == fn) { empty = i; break; }
        if (!s->funcs[i].in_use && empty < 0) empty = i;
    }
    if (empty >= 0) {
        s->funcs[empty].in_use = true;
        s->funcs[empty].fn = fn;
        s->funcs[empty].param_count = fr->param_count;
        s->funcs[empty].param_total = fr->param_total_bytes;
        s->funcs[empty].has_param_info = fr->has_param_info != 0;
        memcpy(s->funcs[empty].params, fr->params, sizeof(fr->params));
    }
    pthread_mutex_unlock(&s->mtx);
}

void cuda_vkd_destroy_session(uint64_t session_id) {
    cu_session_t *s = sess_get(session_id, false);
    if (!s) return;

    pthread_mutex_lock(&s->mtx);
    /* Unregister & release CMA host slabs BEFORE tearing down contexts */
    for (int i = 0; i < CU_MAX_HOST_ALLOC; i++) {
        if (!s->hosts[i].in_use) continue;
        if (s->hosts[i].registered && g_cu.cuMemHostUnregister) {
            if (s->hosts[i].reg_ctx && g_cu.cuCtxSetCurrent)
                g_cu.cuCtxSetCurrent(s->hosts[i].reg_ctx);
            g_cu.cuMemHostUnregister(s->hosts[i].va);
        }
        nv_vkd_cma_free(s->hosts[i].slab_idx, s->hosts[i].sub_off, s->hosts[i].aligned_sz);
        s->hosts[i].in_use = false;
    }
    /* Destroy explicit contexts & release retained primary contexts */
    for (int i = 0; i < CU_MAX_CTX; i++) {
        if (!s->ctxs[i].in_use) continue;
        if (s->ctxs[i].is_primary) {
            for (uint32_t r = 0; r < s->ctxs[i].primary_ref; r++) {
                if (g_cu.cuDevicePrimaryCtxRelease)
                    g_cu.cuDevicePrimaryCtxRelease(s->ctxs[i].dev);
            }
        } else if (s->ctxs[i].ctx && g_cu.cuCtxDestroy) {
            g_cu.cuCtxDestroy(s->ctxs[i].ctx);
        }
        s->ctxs[i].in_use = false;
    }
    pthread_mutex_unlock(&s->mtx);

    pthread_mutex_lock(&g_sess_mtx);
    s->in_use = false;
    pthread_mutex_unlock(&g_sess_mtx);
}

/* ============================================================================
 * Main CUDA RPC Dispatch
 * ============================================================================ */
static void finish_u64(struct nv_bridge_chan_hdr *ch, uint8_t *pay_buf,
                       CUresult res, uint64_t r0, uint64_t r1, uint64_t r2, uint64_t r3) {
    struct nv_cu_u64_resp resp = {
        .hdr = { .cu_result = res, .extra_len = 0 },
        .r0 = r0, .r1 = r1, .r2 = r2, .r3 = r3,
    };
    nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
}

static bool bind_ctx(uint64_t ctx_id) {
    if (!ctx_id || !g_cu.cuCtxSetCurrent) return true;
    return g_cu.cuCtxSetCurrent((CUcontext)(uintptr_t)ctx_id) == CUDA_SUCCESS;
}

void cuda_vkd_handle_call(uint64_t session_id,
                          struct nv_bridge_chan_hdr *ch,
                          uint8_t *pay_buf,
                          uint8_t *big_buf,
                          const uint8_t *req_buf,
                          uint32_t req_len) {
    if (req_len < sizeof(struct nv_cuda_req_hdr)) {
        finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
        return;
    }
    if (!g_cu.loaded && !cuda_vkd_init(NULL)) {
        finish_u64(ch, pay_buf, CUDA_ERROR_NOT_INITIALIZED, 0, 0, 0, 0);
        return;
    }

    struct nv_cuda_req_hdr hdr;
    memcpy(&hdr, req_buf, sizeof(hdr));
    cu_session_t *sess = sess_get(session_id, true);
    if (!sess) {
        finish_u64(ch, pay_buf, CUDA_ERROR_OUT_OF_MEMORY, 0, 0, 0, 0);
        return;
    }

    /* Bind thread-local CUDA context if caller provided one */
    if (hdr.ctx_id && hdr.fn != NV_CU_CTX_DESTROY && hdr.fn != NV_CU_PRIMARY_CTX_RELEASE) {
        if (!bind_ctx(hdr.ctx_id)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_CONTEXT, 0, 0, 0, 0);
            return;
        }
    }

    struct nv_cu_u64_req ureq;
    memset(&ureq, 0, sizeof(ureq));
    if (req_len >= sizeof(ureq)) memcpy(&ureq, req_buf, sizeof(ureq));

    switch (hdr.fn) {
    /* --- Driver & Device --- */
    case NV_CU_INIT: {
        CUresult r = g_cu.cuInit((unsigned int)ureq.a0);
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_DRIVER_GET_VERSION: {
        int v = 0;
        CUresult r = g_cu.cuDriverGetVersion(&v);
        finish_u64(ch, pay_buf, r, (uint64_t)(int64_t)v, 0, 0, 0);
        return;
    }
    case NV_CU_DEVICE_GET_COUNT: {
        int cnt = 0;
        CUresult r = g_cu.cuDeviceGetCount(&cnt);
        finish_u64(ch, pay_buf, r, (uint64_t)(int64_t)cnt, 0, 0, 0);
        return;
    }
    case NV_CU_DEVICE_GET: {
        CUdevice dev = 0;
        CUresult r = g_cu.cuDeviceGet(&dev, (int)ureq.a0);
        finish_u64(ch, pay_buf, r, (uint64_t)(int64_t)dev, 0, 0, 0);
        return;
    }
    case NV_CU_DEVICE_GET_NAME: {
        struct nv_cu_str_resp sr;
        memset(&sr, 0, sizeof(sr));
        sr.hdr.cu_result = g_cu.cuDeviceGetName(sr.str, sizeof(sr.str), (CUdevice)ureq.a0);
        nv_vkd_chan_finish(ch, pay_buf, 0, &sr, sizeof(sr), NV_BRIDGE_FD_NONE);
        return;
    }
    case NV_CU_DEVICE_GET_UUID: {
        struct nv_cu_str_resp sr;
        memset(&sr, 0, sizeof(sr));
        CUuuid u;
        memset(&u, 0, sizeof(u));
        sr.hdr.cu_result = g_cu.cuDeviceGetUuid ? g_cu.cuDeviceGetUuid(&u, (CUdevice)ureq.a0)
                                                : CUDA_ERROR_NOT_SUPPORTED;
        memcpy(sr.bytes, u.bytes, 16);
        nv_vkd_chan_finish(ch, pay_buf, 0, &sr, sizeof(sr), NV_BRIDGE_FD_NONE);
        return;
    }
    case NV_CU_DEVICE_TOTAL_MEM: {
        size_t bytes = 0;
        CUresult r = g_cu.cuDeviceTotalMem(&bytes, (CUdevice)ureq.a0);
        finish_u64(ch, pay_buf, r, (uint64_t)bytes, 0, 0, 0);
        return;
    }
    case NV_CU_DEVICE_GET_ATTRIBUTE: {
        int val = 0;
        CUresult r = g_cu.cuDeviceGetAttribute(&val, (int)ureq.a0, (CUdevice)ureq.a1);
        finish_u64(ch, pay_buf, r, (uint64_t)(int64_t)val, 0, 0, 0);
        return;
    }
    case NV_CU_DEVICE_GET_PCI_BUS_ID: {
        struct nv_cu_str_resp sr;
        memset(&sr, 0, sizeof(sr));
        sr.hdr.cu_result = g_cu.cuDeviceGetPCIBusId
                               ? g_cu.cuDeviceGetPCIBusId(sr.str, sizeof(sr.str), (CUdevice)ureq.a0)
                               : CUDA_ERROR_NOT_SUPPORTED;
        nv_vkd_chan_finish(ch, pay_buf, 0, &sr, sizeof(sr), NV_BRIDGE_FD_NONE);
        return;
    }
    case NV_CU_DEVICE_GET_BY_PCI_BUS_ID: {
        if (req_len <= sizeof(struct nv_cuda_req_hdr)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        char pci[64] = {0};
        size_t l = req_len - sizeof(struct nv_cuda_req_hdr);
        if (l >= sizeof(pci)) l = sizeof(pci) - 1;
        memcpy(pci, req_buf + sizeof(struct nv_cuda_req_hdr), l);
        CUdevice dev = 0;
        CUresult r = g_cu.cuDeviceGetByPCIBusId ? g_cu.cuDeviceGetByPCIBusId(&dev, pci)
                                                : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, (uint64_t)(int64_t)dev, 0, 0, 0);
        return;
    }
    case NV_CU_DEVICE_CAN_ACCESS_PEER: {
        int can = 0;
        CUresult r = g_cu.cuDeviceCanAccessPeer
                         ? g_cu.cuDeviceCanAccessPeer(&can, (CUdevice)ureq.a0, (CUdevice)ureq.a1)
                         : CUDA_SUCCESS;
        finish_u64(ch, pay_buf, r, (uint64_t)(int64_t)can, 0, 0, 0);
        return;
    }

    /* --- Context & Primary Context --- */
    case NV_CU_CTX_CREATE: {
        CUcontext ctx = NULL;
        CUresult r = g_cu.cuCtxCreate(&ctx, (unsigned int)ureq.a0, (CUdevice)ureq.a1);
        if (r == CUDA_SUCCESS && ctx) {
            sess_track_ctx(sess, ctx, false, (CUdevice)ureq.a1);
            g_cu.cuCtxSetCurrent(NULL);
        }
        finish_u64(ch, pay_buf, r, (uint64_t)(uintptr_t)ctx, 0, 0, 0);
        return;
    }
    case NV_CU_CTX_DESTROY: {
        CUcontext ctx = (CUcontext)(uintptr_t)ureq.a0;
        CUresult r = g_cu.cuCtxDestroy(ctx);
        if (r == CUDA_SUCCESS) sess_untrack_ctx(sess, ctx, false, 0);
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_CTX_SYNC: {
        CUresult r = g_cu.cuCtxSynchronize();
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_CTX_GET_API_VERSION: {
        unsigned int v = 0;
        CUresult r = g_cu.cuCtxGetApiVersion((CUcontext)(uintptr_t)ureq.a0, &v);
        finish_u64(ch, pay_buf, r, v, 0, 0, 0);
        return;
    }
    case NV_CU_CTX_GET_LIMIT: {
        size_t val = 0;
        CUresult r = g_cu.cuCtxGetLimit(&val, (int)ureq.a0);
        finish_u64(ch, pay_buf, r, val, 0, 0, 0);
        return;
    }
    case NV_CU_CTX_SET_LIMIT: {
        CUresult r = g_cu.cuCtxSetLimit((int)ureq.a0, (size_t)ureq.a1);
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_CTX_GET_CACHE_CONFIG: {
        int cfg = 0;
        CUresult r = g_cu.cuCtxGetCacheConfig(&cfg);
        finish_u64(ch, pay_buf, r, (uint64_t)(int64_t)cfg, 0, 0, 0);
        return;
    }
    case NV_CU_CTX_SET_CACHE_CONFIG: {
        CUresult r = g_cu.cuCtxSetCacheConfig((int)ureq.a0);
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_CTX_GET_FLAGS: {
        unsigned int f = 0;
        CUresult r = g_cu.cuCtxGetFlags(&f);
        finish_u64(ch, pay_buf, r, f, 0, 0, 0);
        return;
    }
    case NV_CU_PRIMARY_CTX_RETAIN: {
        CUcontext ctx = NULL;
        CUresult r = g_cu.cuDevicePrimaryCtxRetain(&ctx, (CUdevice)ureq.a0);
        if (r == CUDA_SUCCESS && ctx) sess_track_ctx(sess, ctx, true, (CUdevice)ureq.a0);
        finish_u64(ch, pay_buf, r, (uint64_t)(uintptr_t)ctx, 0, 0, 0);
        return;
    }
    case NV_CU_PRIMARY_CTX_RELEASE: {
        CUresult r = g_cu.cuDevicePrimaryCtxRelease((CUdevice)ureq.a0);
        if (r == CUDA_SUCCESS) sess_untrack_ctx(sess, NULL, true, (CUdevice)ureq.a0);
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_PRIMARY_CTX_RESET: {
        CUresult r = g_cu.cuDevicePrimaryCtxReset((CUdevice)ureq.a0);
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_PRIMARY_CTX_GET_STATE: {
        unsigned int fl = 0; int act = 0;
        CUresult r = g_cu.cuDevicePrimaryCtxGetState((CUdevice)ureq.a0, &fl, &act);
        finish_u64(ch, pay_buf, r, fl, (uint64_t)(int64_t)act, 0, 0);
        return;
    }
    case NV_CU_PRIMARY_CTX_SET_FLAGS: {
        CUresult r = g_cu.cuDevicePrimaryCtxSetFlags((CUdevice)ureq.a0, (unsigned int)ureq.a1);
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }

    /* --- Device Memory & Pointers --- */
    case NV_CU_MEM_ALLOC: {
        CUdeviceptr dp = 0;
        CUresult r = g_cu.cuMemAlloc(&dp, (size_t)ureq.a0);
        finish_u64(ch, pay_buf, r, dp, 0, 0, 0);
        return;
    }
    case NV_CU_MEM_ALLOC_PITCH: {
        CUdeviceptr dp = 0; size_t pitch = 0;
        CUresult r = g_cu.cuMemAllocPitch(&dp, &pitch, (size_t)ureq.a0, (size_t)ureq.a1, (unsigned int)ureq.a2);
        finish_u64(ch, pay_buf, r, dp, pitch, 0, 0);
        return;
    }
    case NV_CU_MEM_FREE: {
        CUresult r = g_cu.cuMemFree((CUdeviceptr)ureq.a0);
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_MEM_GET_INFO: {
        size_t fr = 0, tot = 0;
        CUresult r = g_cu.cuMemGetInfo(&fr, &tot);
        finish_u64(ch, pay_buf, r, fr, tot, 0, 0);
        return;
    }
    case NV_CU_MEM_GET_ADDR_RANGE: {
        CUdeviceptr base = 0; size_t sz = 0;
        CUresult r = g_cu.cuMemGetAddressRange(&base, &sz, (CUdeviceptr)ureq.a0);
        finish_u64(ch, pay_buf, r, base, sz, 0, 0);
        return;
    }
    case NV_CU_POINTER_GET_ATTRIBUTE: {
        uint64_t val = 0;
        CUresult r = g_cu.cuPointerGetAttribute
                         ? g_cu.cuPointerGetAttribute(&val, (int)ureq.a0, (CUdeviceptr)ureq.a1)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, val, 0, 0, 0);
        return;
    }
    case NV_CU_MEM_ALLOC_MANAGED: {
        CUdeviceptr dp = 0;
        CUresult r = g_cu.cuMemAllocManaged
                         ? g_cu.cuMemAllocManaged(&dp, (size_t)ureq.a0, (unsigned int)ureq.a1)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, dp, 0, 0, 0);
        return;
    }
    case NV_CU_MEM_PREFETCH_ASYNC: {
        CUresult r = g_cu.cuMemPrefetchAsync
                         ? g_cu.cuMemPrefetchAsync((CUdeviceptr)ureq.a0, (size_t)ureq.a1,
                                                   (CUdevice)ureq.a2, (CUstream)(uintptr_t)ureq.a3)
                         : CUDA_SUCCESS;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_MEM_ADVISE: {
        CUresult r = g_cu.cuMemAdvise
                         ? g_cu.cuMemAdvise((CUdeviceptr)ureq.a0, (size_t)ureq.a1,
                                            (int)ureq.a2, (CUdevice)ureq.a3)
                         : CUDA_SUCCESS;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }

    /* --- Zero-Copy CMA Pinned Host Memory --- */
    case NV_CU_MEM_HOST_ALLOC: {
        uint64_t req_sz = ureq.a0;
        uint32_t flags = (uint32_t)ureq.a1;
        uint32_t slab_idx = 0;
        uint64_t sub_off = 0, g_ram_off = 0, aligned_sz = 0;
        void *va = NULL;
        struct nv_cu_host_alloc_resp resp;
        memset(&resp, 0, sizeof(resp));
        if (!nv_vkd_cma_suballoc(req_sz, &slab_idx, &sub_off, &g_ram_off, &va, &aligned_sz)) {
            resp.hdr.cu_result = CUDA_ERROR_OUT_OF_MEMORY;
            nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
            return;
        }
        CUresult r = g_cu.cuMemHostRegister(va, (size_t)aligned_sz,
                                            CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP);
        CUdeviceptr dev_ptr = 0;
        if (r == CUDA_SUCCESS && g_cu.cuMemHostGetDevicePointer) {
            r = g_cu.cuMemHostGetDevicePointer(&dev_ptr, va, 0);
        }
        if (r != CUDA_SUCCESS) {
            if (g_cu.cuMemHostUnregister) g_cu.cuMemHostUnregister(va);
            nv_vkd_cma_free(slab_idx, sub_off, aligned_sz);
            resp.hdr.cu_result = r;
            nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
            return;
        }
        pthread_mutex_lock(&sess->mtx);
        cu_host_ent_t *slot = NULL;
        for (int i = 0; i < CU_MAX_HOST_ALLOC; i++) {
            if (!sess->hosts[i].in_use) { slot = &sess->hosts[i]; break; }
        }
        if (!slot) {
            pthread_mutex_unlock(&sess->mtx);
            g_cu.cuMemHostUnregister(va);
            nv_vkd_cma_free(slab_idx, sub_off, aligned_sz);
            resp.hdr.cu_result = CUDA_ERROR_OUT_OF_MEMORY;
            nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
            return;
        }
        slot->in_use = true;
        slot->host_id = sess->next_host_id++;
        slot->slab_idx = slab_idx;
        slot->sub_off = sub_off;
        slot->g_ram_off = g_ram_off;
        slot->aligned_sz = aligned_sz;
        slot->req_sz = req_sz;
        slot->va = va;
        slot->dev_ptr = dev_ptr;
        slot->flags = flags;
        slot->registered = true;
        slot->reg_ctx = (CUcontext)(uintptr_t)hdr.ctx_id;
        resp.host_id = slot->host_id;
        pthread_mutex_unlock(&sess->mtx);

        resp.hdr.cu_result = CUDA_SUCCESS;
        resp.g_ram_off = g_ram_off;
        resp.aligned_sz = aligned_sz;
        resp.dev_ptr = dev_ptr;
        resp.flags = flags;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_RAM);
        return;
    }
    case NV_CU_MEM_HOST_FREE: {
        uint64_t hid = ureq.a0;
        pthread_mutex_lock(&sess->mtx);
        cu_host_ent_t *e = sess_find_host_locked(sess, hid);
        if (!e) {
            pthread_mutex_unlock(&sess->mtx);
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        void *va = e->va;
        uint32_t slab = e->slab_idx;
        uint64_t sub = e->sub_off, asz = e->aligned_sz;
        bool reg = e->registered;
        e->in_use = false;
        pthread_mutex_unlock(&sess->mtx);
        CUresult r = CUDA_SUCCESS;
        if (reg && g_cu.cuMemHostUnregister) r = g_cu.cuMemHostUnregister(va);
        nv_vkd_cma_free(slab, sub, asz);
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_MEM_HOST_GET_DEV_PTR: {
        pthread_mutex_lock(&sess->mtx);
        cu_host_ent_t *e = sess_find_host_locked(sess, ureq.a0);
        CUdeviceptr dp = e ? (e->dev_ptr + ureq.a1) : 0;
        bool ok = (e != NULL && ureq.a1 <= e->aligned_sz);
        pthread_mutex_unlock(&sess->mtx);
        finish_u64(ch, pay_buf, ok ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE, dp, 0, 0, 0);
        return;
    }
    case NV_CU_MEM_HOST_GET_FLAGS: {
        pthread_mutex_lock(&sess->mtx);
        cu_host_ent_t *e = sess_find_host_locked(sess, ureq.a0);
        uint32_t fl = e ? e->flags : 0;
        bool ok = (e != NULL);
        pthread_mutex_unlock(&sess->mtx);
        finish_u64(ch, pay_buf, ok ? CUDA_SUCCESS : CUDA_ERROR_INVALID_VALUE, fl, 0, 0, 0);
        return;
    }

    /* --- Memory Copies & Memsets --- */
    case NV_CU_MEMCPY_H2D: {
        if (req_len < sizeof(struct nv_cu_memcpy_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_memcpy_req mr;
        memcpy(&mr, req_buf, sizeof(mr));
        bool async = (hdr.flags & NV_CU_COPY_FLAG_ASYNC) != 0;
        bool cma   = (hdr.flags & NV_CU_COPY_FLAG_CMA_HOST) != 0;
        const void *src_ptr = NULL;
        if (cma) {
            pthread_mutex_lock(&sess->mtx);
            cu_host_ent_t *e = sess_find_host_locked(sess, mr.src);
            if (e && mr.host_off + mr.size <= e->aligned_sz) {
                src_ptr = (const uint8_t *)e->va + mr.host_off;
            }
            pthread_mutex_unlock(&sess->mtx);
            if (!src_ptr) {
                finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
                return;
            }
        } else {
            if (req_len < sizeof(mr) + mr.size) {
                finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
                return;
            }
            src_ptr = req_buf + sizeof(mr);
        }
        /* For inline non-CMA async H2D, use sync copy on stream OR sync after copy so
         * the shared-memory channel buffer can be safely reused once RPC returns! */
        CUresult r;
        if (async && cma) {
            r = g_cu.cuMemcpyHtoDAsync((CUdeviceptr)mr.dst, src_ptr, (size_t)mr.size,
                                       (CUstream)(uintptr_t)mr.stream_id);
        } else if (async) {
            /* Inline payload lives in channel buffer; stream-ordered HtoDAsync + sync ensures safety */
            r = g_cu.cuMemcpyHtoDAsync((CUdeviceptr)mr.dst, src_ptr, (size_t)mr.size,
                                       (CUstream)(uintptr_t)mr.stream_id);
            if (r == CUDA_SUCCESS) {
                CUresult sr = g_cu.cuStreamSynchronize((CUstream)(uintptr_t)mr.stream_id);
                if (sr != CUDA_SUCCESS) r = sr;
            }
        } else {
            r = g_cu.cuMemcpyHtoD((CUdeviceptr)mr.dst, src_ptr, (size_t)mr.size);
        }
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_MEMCPY_D2H: {
        if (req_len < sizeof(struct nv_cu_memcpy_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_memcpy_req mr;
        memcpy(&mr, req_buf, sizeof(mr));
        bool async = (hdr.flags & NV_CU_COPY_FLAG_ASYNC) != 0;
        bool cma   = (hdr.flags & NV_CU_COPY_FLAG_CMA_HOST) != 0;
        if (cma) {
            void *dst_ptr = NULL;
            pthread_mutex_lock(&sess->mtx);
            cu_host_ent_t *e = sess_find_host_locked(sess, mr.dst);
            if (e && mr.host_off + mr.size <= e->aligned_sz) {
                dst_ptr = (uint8_t *)e->va + mr.host_off;
            }
            pthread_mutex_unlock(&sess->mtx);
            if (!dst_ptr) {
                finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
                return;
            }
            CUresult r = async
                             ? g_cu.cuMemcpyDtoHAsync(dst_ptr, (CUdeviceptr)mr.src, (size_t)mr.size,
                                                      (CUstream)(uintptr_t)mr.stream_id)
                             : g_cu.cuMemcpyDtoH(dst_ptr, (CUdeviceptr)mr.src, (size_t)mr.size);
            finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
            return;
        }
        if (mr.size > NV_CUDA_MAX_INLINE_COPY) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        size_t total_resp = sizeof(struct nv_cuda_resp_hdr) + (size_t)mr.size;
        bool use_big = (total_resp > NV_BRIDGE_CHAN_MAX_PAY);
        uint8_t *out = use_big ? big_buf : pay_buf;
        CUresult r;
        if (async) {
            r = g_cu.cuMemcpyDtoHAsync(out + sizeof(struct nv_cuda_resp_hdr),
                                       (CUdeviceptr)mr.src, (size_t)mr.size,
                                       (CUstream)(uintptr_t)mr.stream_id);
            if (r == CUDA_SUCCESS) {
                CUresult sr = g_cu.cuStreamSynchronize((CUstream)(uintptr_t)mr.stream_id);
                if (sr != CUDA_SUCCESS) r = sr;
            }
        } else {
            r = g_cu.cuMemcpyDtoH(out + sizeof(struct nv_cuda_resp_hdr),
                                  (CUdeviceptr)mr.src, (size_t)mr.size);
        }
        struct nv_cuda_resp_hdr rh = {
            .cu_result = r,
            .extra_len = (r == CUDA_SUCCESS) ? (uint32_t)mr.size : 0U,
        };
        memcpy(out, &rh, sizeof(rh));
        nv_vkd_chan_finish(ch, pay_buf, 0, out,
                           (r == CUDA_SUCCESS) ? (uint32_t)total_resp : (uint32_t)sizeof(rh),
                           NV_BRIDGE_FD_NONE);
        return;
    }
    case NV_CU_MEMCPY_D2D: {
        if (req_len < sizeof(struct nv_cu_memcpy_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_memcpy_req mr;
        memcpy(&mr, req_buf, sizeof(mr));
        bool async = (hdr.flags & NV_CU_COPY_FLAG_ASYNC) != 0;
        CUresult r = async
                         ? g_cu.cuMemcpyDtoDAsync((CUdeviceptr)mr.dst, (CUdeviceptr)mr.src,
                                                  (size_t)mr.size, (CUstream)(uintptr_t)mr.stream_id)
                         : g_cu.cuMemcpyDtoD((CUdeviceptr)mr.dst, (CUdeviceptr)mr.src, (size_t)mr.size);
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_MEMCPY_2D: {
        if (req_len < sizeof(struct nv_cu_memcpy2d_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_memcpy2d_req m2;
        memcpy(&m2, req_buf, sizeof(m2));
        CUDA_MEMCPY2D_v2 cp;
        memset(&cp, 0, sizeof(cp));
        cp.srcMemoryType = (int)m2.src_mem_type;
        cp.dstMemoryType = (int)m2.dst_mem_type;
        cp.WidthInBytes = (size_t)m2.width_bytes;
        cp.Height = (size_t)m2.height;
        cp.srcPitch = (size_t)m2.src_pitch;
        cp.dstPitch = (size_t)m2.dst_pitch;
        size_t flat_sz = cp.WidthInBytes * cp.Height;
        bool async = (hdr.flags & NV_CU_COPY_FLAG_ASYNC) != 0;
        bool cma   = (hdr.flags & NV_CU_COPY_FLAG_CMA_HOST) != 0;

        if (m2.src_mem_type == 2) {
            cp.srcDevice = (CUdeviceptr)m2.src_ptr;
        } else if (cma) {
            pthread_mutex_lock(&sess->mtx);
            cu_host_ent_t *e = sess_find_host_locked(sess, m2.src_ptr);
            cp.srcHost = e ? ((const uint8_t *)e->va + m2.src_off) : NULL;
            pthread_mutex_unlock(&sess->mtx);
            if (!cp.srcHost) { finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0); return; }
        } else {
            if (req_len < sizeof(m2) + flat_sz) {
                finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
                return;
            }
            cp.srcHost = req_buf + sizeof(m2);
            cp.srcPitch = cp.WidthInBytes;
        }

        if (m2.dst_mem_type == 2) {
            cp.dstDevice = (CUdeviceptr)m2.dst_ptr;
            CUresult r = async ? g_cu.cuMemcpy2DAsync(&cp, (CUstream)(uintptr_t)m2.stream_id)
                               : g_cu.cuMemcpy2D(&cp);
            if (r == CUDA_SUCCESS && async && m2.src_mem_type == 1 && !cma) {
                r = g_cu.cuStreamSynchronize((CUstream)(uintptr_t)m2.stream_id);
            }
            finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
            return;
        } else if (cma) {
            pthread_mutex_lock(&sess->mtx);
            cu_host_ent_t *e = sess_find_host_locked(sess, m2.dst_ptr);
            cp.dstHost = e ? ((uint8_t *)e->va + m2.dst_off) : NULL;
            pthread_mutex_unlock(&sess->mtx);
            if (!cp.dstHost) { finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0); return; }
            CUresult r = async ? g_cu.cuMemcpy2DAsync(&cp, (CUstream)(uintptr_t)m2.stream_id)
                               : g_cu.cuMemcpy2D(&cp);
            finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
            return;
        } else {
            if (flat_sz > NV_CUDA_MAX_INLINE_COPY) {
                finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
                return;
            }
            size_t total_resp = sizeof(struct nv_cuda_resp_hdr) + flat_sz;
            uint8_t *out = (total_resp > NV_BRIDGE_CHAN_MAX_PAY) ? big_buf : pay_buf;
            cp.dstHost = out + sizeof(struct nv_cuda_resp_hdr);
            cp.dstPitch = cp.WidthInBytes;
            CUresult r = async ? g_cu.cuMemcpy2DAsync(&cp, (CUstream)(uintptr_t)m2.stream_id)
                               : g_cu.cuMemcpy2D(&cp);
            if (r == CUDA_SUCCESS && async) {
                r = g_cu.cuStreamSynchronize((CUstream)(uintptr_t)m2.stream_id);
            }
            struct nv_cuda_resp_hdr rh = { r, r == CUDA_SUCCESS ? (uint32_t)flat_sz : 0U };
            memcpy(out, &rh, sizeof(rh));
            nv_vkd_chan_finish(ch, pay_buf, 0, out,
                               (r == CUDA_SUCCESS) ? (uint32_t)total_resp : (uint32_t)sizeof(rh),
                               NV_BRIDGE_FD_NONE);
            return;
        }
    }
    case NV_CU_MEMSET_D8:
    case NV_CU_MEMSET_D16:
    case NV_CU_MEMSET_D32: {
        if (req_len < sizeof(struct nv_cu_memset_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_memset_req ms;
        memcpy(&ms, req_buf, sizeof(ms));
        CUresult r = CUDA_ERROR_NOT_SUPPORTED;
        if (hdr.fn == NV_CU_MEMSET_D8) {
            r = ms.is_async ? g_cu.cuMemsetD8Async((CUdeviceptr)ms.dst, (unsigned char)ms.value,
                                                   (size_t)ms.count, (CUstream)(uintptr_t)ms.stream_id)
                            : g_cu.cuMemsetD8((CUdeviceptr)ms.dst, (unsigned char)ms.value, (size_t)ms.count);
        } else if (hdr.fn == NV_CU_MEMSET_D16) {
            r = ms.is_async ? g_cu.cuMemsetD16Async((CUdeviceptr)ms.dst, (unsigned short)ms.value,
                                                    (size_t)ms.count, (CUstream)(uintptr_t)ms.stream_id)
                            : g_cu.cuMemsetD16((CUdeviceptr)ms.dst, (unsigned short)ms.value, (size_t)ms.count);
        } else {
            r = ms.is_async ? g_cu.cuMemsetD32Async((CUdeviceptr)ms.dst, (unsigned int)ms.value,
                                                    (size_t)ms.count, (CUstream)(uintptr_t)ms.stream_id)
                            : g_cu.cuMemsetD32((CUdeviceptr)ms.dst, (unsigned int)ms.value, (size_t)ms.count);
        }
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }

    /* --- Modules, PTX JIT, Functions & Linker --- */
    case NV_CU_MODULE_LOAD_DATA: {
        if (req_len < sizeof(struct nv_cu_mod_load_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_mod_load_req ml;
        memcpy(&ml, req_buf, sizeof(ml));
        if (req_len < sizeof(ml) + ml.image_size || ml.image_size == 0) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        /* Copy image with trailing NUL guard so PTX strings are always safely NUL-terminated */
        uint8_t *img = (uint8_t *)malloc((size_t)ml.image_size + 1);
        if (!img) {
            finish_u64(ch, pay_buf, CUDA_ERROR_OUT_OF_MEMORY, 0, 0, 0, 0);
            return;
        }
        memcpy(img, req_buf + sizeof(ml), (size_t)ml.image_size);
        img[ml.image_size] = 0;
        CUmodule mod = NULL;
        CUresult r = g_cu.cuModuleLoadData(&mod, img);
        free(img);
        finish_u64(ch, pay_buf, r, (uint64_t)(uintptr_t)mod, 0, 0, 0);
        return;
    }
    case NV_CU_MODULE_UNLOAD: {
        CUresult r = g_cu.cuModuleUnload((CUmodule)(uintptr_t)ureq.a0);
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_MODULE_GET_FUNCTION: {
        if (req_len < sizeof(struct nv_cu_get_func_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_get_func_req gf;
        memcpy(&gf, req_buf, sizeof(gf));
        gf.name[sizeof(gf.name) - 1] = '\0';
        CUfunction fn = NULL;
        struct nv_cu_get_func_resp resp;
        memset(&resp, 0, sizeof(resp));
        resp.hdr.cu_result = g_cu.cuModuleGetFunction(&fn, (CUmodule)(uintptr_t)gf.mod_id, gf.name);
        if (resp.hdr.cu_result == CUDA_SUCCESS && fn) {
            resp.func_id = (uint64_t)(uintptr_t)fn;
            if (g_cu.cuFuncGetAttribute) {
                g_cu.cuFuncGetAttribute(&resp.max_threads,    0, fn);
                g_cu.cuFuncGetAttribute(&resp.smem_bytes,     1, fn);
                g_cu.cuFuncGetAttribute(&resp.const_bytes,    2, fn);
                g_cu.cuFuncGetAttribute(&resp.local_bytes,    3, fn);
                g_cu.cuFuncGetAttribute(&resp.num_regs,       4, fn);
                g_cu.cuFuncGetAttribute(&resp.ptx_version,    5, fn);
                g_cu.cuFuncGetAttribute(&resp.binary_version, 6, fn);
            }
            if (g_cu.cuFuncGetParamInfo) {
                uint32_t total = 0, cnt = 0;
                for (size_t i = 0; i < NV_CUDA_MAX_PARAMS; i++) {
                    size_t poff = 0, psz = 0;
                    CUresult pr = g_cu.cuFuncGetParamInfo(fn, i, &poff, &psz);
                    if (pr != CUDA_SUCCESS) break;
                    resp.params[cnt].offset = (uint32_t)poff;
                    resp.params[cnt].size   = (uint32_t)psz;
                    if (poff + psz > total) total = (uint32_t)(poff + psz);
                    cnt++;
                }
                resp.param_count = cnt;
                resp.param_total_bytes = total;
                resp.has_param_info = 1;
            }
            sess_cache_func(sess, fn, &resp);
        }
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }
    case NV_CU_MODULE_GET_GLOBAL: {
        if (req_len < sizeof(struct nv_cu_get_func_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_get_func_req gf;
        memcpy(&gf, req_buf, sizeof(gf));
        gf.name[sizeof(gf.name) - 1] = '\0';
        CUdeviceptr dp = 0; size_t bytes = 0;
        CUresult r = g_cu.cuModuleGetGlobal(&dp, &bytes, (CUmodule)(uintptr_t)gf.mod_id, gf.name);
        struct nv_cu_get_global_resp resp = { { r, 0 }, dp, bytes };
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }
    case NV_CU_FUNC_GET_ATTRIBUTE: {
        int val = 0;
        CUresult r = g_cu.cuFuncGetAttribute(&val, (int)ureq.a0, (CUfunction)(uintptr_t)ureq.a1);
        finish_u64(ch, pay_buf, r, (uint64_t)(int64_t)val, 0, 0, 0);
        return;
    }
    case NV_CU_FUNC_SET_ATTRIBUTE: {
        CUresult r = g_cu.cuFuncSetAttribute
                         ? g_cu.cuFuncSetAttribute((CUfunction)(uintptr_t)ureq.a0, (int)ureq.a1, (int)ureq.a2)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_FUNC_SET_CACHE_CONFIG: {
        CUresult r = g_cu.cuFuncSetCacheConfig
                         ? g_cu.cuFuncSetCacheConfig((CUfunction)(uintptr_t)ureq.a0, (int)ureq.a1)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_OCCUPANCY_MAX_BLOCKS: {
        int num_blocks = 0;
        CUresult r = g_cu.cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags
                         ? g_cu.cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                               &num_blocks, (CUfunction)(uintptr_t)ureq.a0,
                               (int)ureq.a1, (size_t)ureq.a2, (unsigned int)ureq.a3)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, (uint64_t)(int64_t)num_blocks, 0, 0, 0);
        return;
    }
    case NV_CU_OCCUPANCY_POTENTIAL_SIZE: {
        int min_grid = 0, block_sz = 0;
        CUresult r = g_cu.cuOccupancyMaxPotentialBlockSize
                         ? g_cu.cuOccupancyMaxPotentialBlockSize(
                               &min_grid, &block_sz, (CUfunction)(uintptr_t)ureq.a0,
                               NULL, (size_t)ureq.a1, (int)ureq.a2)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, (uint64_t)(int64_t)min_grid, (uint64_t)(int64_t)block_sz, 0, 0);
        return;
    }
    case NV_CU_LINK_CREATE: {
        CUlinkState ls = NULL;
        CUresult r = g_cu.cuLinkCreate ? g_cu.cuLinkCreate(0, NULL, NULL, &ls) : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, (uint64_t)(uintptr_t)ls, 0, 0, 0);
        return;
    }
    case NV_CU_LINK_ADD_DATA: {
        if (req_len < sizeof(struct nv_cu_link_add_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_link_add_req lr;
        memcpy(&lr, req_buf, sizeof(lr));
        lr.name[sizeof(lr.name) - 1] = '\0';
        if (req_len < sizeof(lr) + lr.data_size) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        uint8_t *tmp = (uint8_t *)malloc(lr.data_size + 1);
        if (!tmp) { finish_u64(ch, pay_buf, CUDA_ERROR_OUT_OF_MEMORY, 0, 0, 0, 0); return; }
        memcpy(tmp, req_buf + sizeof(lr), lr.data_size);
        tmp[lr.data_size] = 0;
        CUresult r = g_cu.cuLinkAddData
                         ? g_cu.cuLinkAddData((CUlinkState)(uintptr_t)lr.link_id,
                                              (int)lr.jit_input_type, tmp, lr.data_size,
                                              lr.name[0] ? lr.name : NULL, 0, NULL, NULL)
                         : CUDA_ERROR_NOT_SUPPORTED;
        free(tmp);
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_LINK_COMPLETE: {
        void *cubin = NULL; size_t sz = 0;
        CUresult r = g_cu.cuLinkComplete
                         ? g_cu.cuLinkComplete((CUlinkState)(uintptr_t)ureq.a0, &cubin, &sz)
                         : CUDA_ERROR_NOT_SUPPORTED;
        if (r != CUDA_SUCCESS || !cubin || sz > NV_CUDA_MAX_INLINE_COPY) {
            finish_u64(ch, pay_buf, r == CUDA_SUCCESS ? CUDA_ERROR_OUT_OF_MEMORY : r, 0, 0, 0, 0);
            return;
        }
        size_t total = sizeof(struct nv_cuda_resp_hdr) + sz;
        uint8_t *out = (total > NV_BRIDGE_CHAN_MAX_PAY) ? big_buf : pay_buf;
        struct nv_cuda_resp_hdr rh = { CUDA_SUCCESS, (uint32_t)sz };
        memcpy(out, &rh, sizeof(rh));
        memcpy(out + sizeof(rh), cubin, sz);
        nv_vkd_chan_finish(ch, pay_buf, 0, out, (uint32_t)total, NV_BRIDGE_FD_NONE);
        return;
    }
    case NV_CU_LINK_DESTROY: {
        CUresult r = g_cu.cuLinkDestroy ? g_cu.cuLinkDestroy((CUlinkState)(uintptr_t)ureq.a0)
                                        : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }

    /* --- Kernel Launch --- */
    case NV_CU_LAUNCH_KERNEL:
    case NV_CU_LAUNCH_COOP_KERNEL: {
        if (req_len < sizeof(struct nv_cu_launch_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_launch_req lr;
        memcpy(&lr, req_buf, sizeof(lr));
        if (req_len < sizeof(lr) + lr.param_buf_size) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        uint8_t pcopy[4096];
        void *pptr = NULL;
        size_t psz = lr.param_buf_size;
        if (psz > sizeof(pcopy)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        if (psz > 0) {
            memcpy(pcopy, req_buf + sizeof(lr), psz);
            pptr = pcopy;
        }
        CUresult r;
        if (hdr.fn == NV_CU_LAUNCH_KERNEL) {
            void *extra[5] = {
                CU_LAUNCH_PARAM_BUFFER_POINTER, pptr,
                CU_LAUNCH_PARAM_BUFFER_SIZE, &psz,
                CU_LAUNCH_PARAM_END
            };
            r = g_cu.cuLaunchKernel((CUfunction)(uintptr_t)lr.func_id,
                                    lr.grid_x, lr.grid_y, lr.grid_z,
                                    lr.block_x, lr.block_y, lr.block_z,
                                    lr.shared_mem_bytes,
                                    (CUstream)(uintptr_t)lr.stream_id,
                                    NULL, psz ? extra : NULL);
        } else {
            /* cuLaunchCooperativeKernel only takes kernelParams**, reconstruct from cached param info */
            void *kptrs[NV_CUDA_MAX_PARAMS];
            uint32_t np = 0;
            pthread_mutex_lock(&sess->mtx);
            for (int i = 0; i < CU_MAX_FUNCS; i++) {
                if (sess->funcs[i].in_use && sess->funcs[i].fn == (CUfunction)(uintptr_t)lr.func_id &&
                    sess->funcs[i].has_param_info) {
                    np = sess->funcs[i].param_count;
                    for (uint32_t k = 0; k < np; k++) {
                        kptrs[k] = pcopy + sess->funcs[i].params[k].offset;
                    }
                    break;
                }
            }
            pthread_mutex_unlock(&sess->mtx);
            r = g_cu.cuLaunchCooperativeKernel
                    ? g_cu.cuLaunchCooperativeKernel((CUfunction)(uintptr_t)lr.func_id,
                                                     lr.grid_x, lr.grid_y, lr.grid_z,
                                                     lr.block_x, lr.block_y, lr.block_z,
                                                     lr.shared_mem_bytes,
                                                     (CUstream)(uintptr_t)lr.stream_id,
                                                     np ? kptrs : NULL)
                    : CUDA_ERROR_NOT_SUPPORTED;
        }
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }

    /* --- Streams & Events --- */
    case NV_CU_STREAM_CREATE: {
        CUstream s = NULL;
        CUresult r = g_cu.cuStreamCreate(&s, (unsigned int)ureq.a0);
        finish_u64(ch, pay_buf, r, (uint64_t)(uintptr_t)s, 0, 0, 0);
        return;
    }
    case NV_CU_STREAM_CREATE_PRIO: {
        CUstream s = NULL;
        CUresult r = g_cu.cuStreamCreateWithPriority
                         ? g_cu.cuStreamCreateWithPriority(&s, (unsigned int)ureq.a0, (int)ureq.a1)
                         : g_cu.cuStreamCreate(&s, (unsigned int)ureq.a0);
        finish_u64(ch, pay_buf, r, (uint64_t)(uintptr_t)s, 0, 0, 0);
        return;
    }
    case NV_CU_STREAM_DESTROY: {
        CUresult r = g_cu.cuStreamDestroy((CUstream)(uintptr_t)ureq.a0);
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_STREAM_SYNC: {
        CUresult r = g_cu.cuStreamSynchronize((CUstream)(uintptr_t)ureq.a0);
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_STREAM_QUERY: {
        CUresult r = g_cu.cuStreamQuery((CUstream)(uintptr_t)ureq.a0);
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_STREAM_WAIT_EVENT: {
        CUresult r = g_cu.cuStreamWaitEvent((CUstream)(uintptr_t)ureq.a0,
                                            (CUevent)(uintptr_t)ureq.a1, (unsigned int)ureq.a2);
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_STREAM_GET_FLAGS: {
        unsigned int fl = 0;
        CUresult r = g_cu.cuStreamGetFlags((CUstream)(uintptr_t)ureq.a0, &fl);
        finish_u64(ch, pay_buf, r, fl, 0, 0, 0);
        return;
    }
    case NV_CU_STREAM_GET_PRIORITY: {
        int pr = 0;
        CUresult r = g_cu.cuStreamGetPriority((CUstream)(uintptr_t)ureq.a0, &pr);
        finish_u64(ch, pay_buf, r, (uint64_t)(int64_t)pr, 0, 0, 0);
        return;
    }
    case NV_CU_EVENT_CREATE: {
        CUevent ev = NULL;
        CUresult r = g_cu.cuEventCreate(&ev, (unsigned int)ureq.a0);
        finish_u64(ch, pay_buf, r, (uint64_t)(uintptr_t)ev, 0, 0, 0);
        return;
    }
    case NV_CU_EVENT_DESTROY: {
        CUresult r = g_cu.cuEventDestroy((CUevent)(uintptr_t)ureq.a0);
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_EVENT_RECORD: {
        CUresult r = g_cu.cuEventRecord((CUevent)(uintptr_t)ureq.a0, (CUstream)(uintptr_t)ureq.a1);
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_EVENT_SYNC: {
        CUresult r = g_cu.cuEventSynchronize((CUevent)(uintptr_t)ureq.a0);
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_EVENT_QUERY: {
        CUresult r = g_cu.cuEventQuery((CUevent)(uintptr_t)ureq.a0);
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_EVENT_ELAPSED_TIME: {
        float ms = 0.0f;
        CUresult r = g_cu.cuEventElapsedTime(&ms, (CUevent)(uintptr_t)ureq.a0,
                                             (CUevent)(uintptr_t)ureq.a1);
        uint32_t bits = 0;
        memcpy(&bits, &ms, 4);
        finish_u64(ch, pay_buf, r, bits, 0, 0, 0);
        return;
    }

    /* --- Virtual Memory Management (VMM) --- */
    case NV_CU_MEM_GET_GRANULARITY: {
        CUmemAllocationProp prop;
        memset(&prop, 0, sizeof(prop));
        prop.type = (int)ureq.a0;
        prop.location.type = (int)ureq.a1;
        prop.location.id = (int)ureq.a2;
        size_t gran = 0;
        CUresult r = g_cu.cuMemGetAllocationGranularity
                         ? g_cu.cuMemGetAllocationGranularity(&gran, &prop, (int)ureq.a3)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, gran, 0, 0, 0);
        return;
    }
    case NV_CU_MEM_ADDR_RESERVE: {
        CUdeviceptr ptr = 0;
        CUresult r = g_cu.cuMemAddressReserve
                         ? g_cu.cuMemAddressReserve(&ptr, (size_t)ureq.a0, (size_t)ureq.a1,
                                                    (CUdeviceptr)ureq.a2, (unsigned long long)ureq.a3)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, ptr, 0, 0, 0);
        return;
    }
    case NV_CU_MEM_ADDR_FREE: {
        CUresult r = g_cu.cuMemAddressFree
                         ? g_cu.cuMemAddressFree((CUdeviceptr)ureq.a0, (size_t)ureq.a1)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_MEM_CREATE: {
        CUmemAllocationProp prop;
        memset(&prop, 0, sizeof(prop));
        prop.type = (int)ureq.a1;
        prop.location.type = (int)ureq.a2;
        prop.location.id = (int)ureq.a3;
        prop.requestedHandleTypes = (int)ureq.a4;
        CUmemGenericAllocationHandle h = 0;
        CUresult r = g_cu.cuMemCreate
                         ? g_cu.cuMemCreate(&h, (size_t)ureq.a0, &prop, (unsigned long long)ureq.a5)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, h, 0, 0, 0);
        return;
    }
    case NV_CU_MEM_RELEASE: {
        CUresult r = g_cu.cuMemRelease ? g_cu.cuMemRelease((CUmemGenericAllocationHandle)ureq.a0)
                                       : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_MEM_MAP: {
        CUresult r = g_cu.cuMemMap
                         ? g_cu.cuMemMap((CUdeviceptr)ureq.a0, (size_t)ureq.a1, (size_t)ureq.a2,
                                         (CUmemGenericAllocationHandle)ureq.a3, (unsigned long long)ureq.a4)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_MEM_UNMAP: {
        CUresult r = g_cu.cuMemUnmap ? g_cu.cuMemUnmap((CUdeviceptr)ureq.a0, (size_t)ureq.a1)
                                     : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_MEM_SET_ACCESS: {
        if (req_len < sizeof(struct nv_cu_vmm_access_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_vmm_access_req ar;
        memcpy(&ar, req_buf, sizeof(ar));
        CUmemAccessDesc desc = { .location = { ar.loc_type, ar.loc_id }, .flags = (unsigned int)ar.access_flags };
        CUresult r = g_cu.cuMemSetAccess
                         ? g_cu.cuMemSetAccess((CUdeviceptr)ar.ptr, (size_t)ar.size, &desc, 1)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_MEM_GET_ACCESS: {
        CUmemLocation loc = { (int)ureq.a0, (int)ureq.a1 };
        unsigned long long flags = 0;
        CUresult r = g_cu.cuMemGetAccess
                         ? g_cu.cuMemGetAccess(&flags, &loc, (CUdeviceptr)ureq.a2)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, flags, 0, 0, 0);
        return;
    }

    /* --- CUDA Graphs --- */
    case NV_CU_STREAM_BEGIN_CAPTURE: {
        CUresult r = g_cu.cuStreamBeginCapture
                         ? g_cu.cuStreamBeginCapture((CUstream)(uintptr_t)ureq.a0, (int)ureq.a1)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_STREAM_END_CAPTURE: {
        CUgraph g = NULL;
        CUresult r = g_cu.cuStreamEndCapture
                         ? g_cu.cuStreamEndCapture((CUstream)(uintptr_t)ureq.a0, &g)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, (uint64_t)(uintptr_t)g, 0, 0, 0);
        return;
    }
    case NV_CU_STREAM_IS_CAPTURING: {
        int status = 0;
        CUresult r = g_cu.cuStreamIsCapturing
                         ? g_cu.cuStreamIsCapturing((CUstream)(uintptr_t)ureq.a0, &status)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, (uint64_t)(int64_t)status, 0, 0, 0);
        return;
    }
    case NV_CU_GRAPH_CREATE: {
        CUgraph g = NULL;
        CUresult r = g_cu.cuGraphCreate ? g_cu.cuGraphCreate(&g, (unsigned int)ureq.a0)
                                        : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, (uint64_t)(uintptr_t)g, 0, 0, 0);
        return;
    }
    case NV_CU_GRAPH_DESTROY: {
        CUresult r = g_cu.cuGraphDestroy ? g_cu.cuGraphDestroy((CUgraph)(uintptr_t)ureq.a0)
                                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_GRAPH_INSTANTIATE: {
        CUgraphExec ge = NULL;
        CUresult r;
        if (g_cu.cuGraphInstantiateWithFlags) {
            r = g_cu.cuGraphInstantiateWithFlags(&ge, (CUgraph)(uintptr_t)ureq.a0, (unsigned long long)ureq.a1);
        } else if (g_cu.cuGraphInstantiate) {
            r = g_cu.cuGraphInstantiate(&ge, (CUgraph)(uintptr_t)ureq.a0, NULL, NULL, 0);
        } else {
            r = CUDA_ERROR_NOT_SUPPORTED;
        }
        finish_u64(ch, pay_buf, r, (uint64_t)(uintptr_t)ge, 0, 0, 0);
        return;
    }
    case NV_CU_GRAPH_LAUNCH: {
        CUresult r = g_cu.cuGraphLaunch
                         ? g_cu.cuGraphLaunch((CUgraphExec)(uintptr_t)ureq.a0, (CUstream)(uintptr_t)ureq.a1)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_GRAPH_UPLOAD: {
        CUresult r = g_cu.cuGraphUpload
                         ? g_cu.cuGraphUpload((CUgraphExec)(uintptr_t)ureq.a0, (CUstream)(uintptr_t)ureq.a1)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_GRAPH_EXEC_DESTROY: {
        CUresult r = g_cu.cuGraphExecDestroy ? g_cu.cuGraphExecDestroy((CUgraphExec)(uintptr_t)ureq.a0)
                                             : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }

    /* --- Vulkan <-> CUDA External Memory / Semaphore Interop --- */
    case NV_CU_IMPORT_EXT_MEM: {
        if (req_len < sizeof(struct nv_cu_import_ext_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_import_ext_req ir;
        memcpy(&ir, req_buf, sizeof(ir));
        int fd = -1;
        if (nv_vkd_export_vk_mem_fd(session_id, ir.vk_handle, &fd) != 0 || fd < 0) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        CUDA_EXTERNAL_MEMORY_HANDLE_DESC desc;
        memset(&desc, 0, sizeof(desc));
        desc.type = 1; /* CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD */
        desc.handle.fd = fd;
        desc.size = ir.size;
        desc.flags = ir.ext_flags;
        CUexternalMemory em = NULL;
        CUresult r = g_cu.cuImportExternalMemory ? g_cu.cuImportExternalMemory(&em, &desc)
                                                 : CUDA_ERROR_NOT_SUPPORTED;
        if (r != CUDA_SUCCESS) close(fd);
        finish_u64(ch, pay_buf, r, (uint64_t)(uintptr_t)em, 0, 0, 0);
        return;
    }
    case NV_CU_EXT_MEM_GET_BUFFER: {
        CUDA_EXTERNAL_MEMORY_BUFFER_DESC bd;
        memset(&bd, 0, sizeof(bd));
        bd.offset = ureq.a1;
        bd.size = ureq.a2;
        bd.flags = (unsigned int)ureq.a3;
        CUdeviceptr dp = 0;
        CUresult r = g_cu.cuExternalMemoryGetMappedBuffer
                         ? g_cu.cuExternalMemoryGetMappedBuffer(&dp, (CUexternalMemory)(uintptr_t)ureq.a0, &bd)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, dp, 0, 0, 0);
        return;
    }
    case NV_CU_DESTROY_EXT_MEM: {
        CUresult r = g_cu.cuDestroyExternalMemory
                         ? g_cu.cuDestroyExternalMemory((CUexternalMemory)(uintptr_t)ureq.a0)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_IMPORT_EXT_SEM: {
        if (req_len < sizeof(struct nv_cu_import_ext_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_import_ext_req ir;
        memcpy(&ir, req_buf, sizeof(ir));
        int fd = -1;
        if (nv_vkd_export_vk_sem_fd(session_id, ir.vk_handle, &fd) != 0 || fd < 0) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC desc;
        memset(&desc, 0, sizeof(desc));
        desc.type = (int)ir.handle_type; /* 1=OPAQUE_FD, 9=TIMELINE_SEMAPHORE_FD */
        desc.handle.fd = fd;
        desc.flags = ir.ext_flags;
        CUexternalSemaphore es = NULL;
        CUresult r = g_cu.cuImportExternalSemaphore ? g_cu.cuImportExternalSemaphore(&es, &desc)
                                                    : CUDA_ERROR_NOT_SUPPORTED;
        if (r != CUDA_SUCCESS) close(fd);
        finish_u64(ch, pay_buf, r, (uint64_t)(uintptr_t)es, 0, 0, 0);
        return;
    }
    case NV_CU_SIGNAL_EXT_SEM_ASYNC: {
        if (req_len < sizeof(struct nv_cu_ext_sem_op_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_ext_sem_op_req sr;
        memcpy(&sr, req_buf, sizeof(sr));
        CUexternalSemaphore es = (CUexternalSemaphore)(uintptr_t)sr.ext_sem_id;
        CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS sp;
        memset(&sp, 0, sizeof(sp));
        if (sr.is_timeline) sp.params.fence.value = sr.timeline_value;
        CUresult r = g_cu.cuSignalExternalSemaphoresAsync
                         ? g_cu.cuSignalExternalSemaphoresAsync(&es, &sp, 1, (CUstream)(uintptr_t)sr.stream_id)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_WAIT_EXT_SEM_ASYNC: {
        if (req_len < sizeof(struct nv_cu_ext_sem_op_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_ext_sem_op_req wr;
        memcpy(&wr, req_buf, sizeof(wr));
        CUexternalSemaphore es = (CUexternalSemaphore)(uintptr_t)wr.ext_sem_id;
        CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS wp;
        memset(&wp, 0, sizeof(wp));
        if (wr.is_timeline) wp.params.fence.value = wr.timeline_value;
        CUresult r = g_cu.cuWaitExternalSemaphoresAsync
                         ? g_cu.cuWaitExternalSemaphoresAsync(&es, &wp, 1, (CUstream)(uintptr_t)wr.stream_id)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_DESTROY_EXT_SEM: {
        CUresult r = g_cu.cuDestroyExternalSemaphore
                         ? g_cu.cuDestroyExternalSemaphore((CUexternalSemaphore)(uintptr_t)ureq.a0)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }

    default:
        finish_u64(ch, pay_buf, CUDA_ERROR_NOT_SUPPORTED, 0, 0, 0, 0);
        return;
    }
}
