/*
 * cuda_vkd.c — Guest ARM64 Linux CUDA Driver API worker inside nvidia-vkd.
 *
 * Drives unmodified NVIDIA 620.85.02 libcuda.so.1 + libnvidia-ptxjitcompiler.so
 * (+ optional OptiX / NVENC / NVDEC guest runtime discovery) inside nv-vm,
 * serving universal macOS libcuda.dylib and Wine nvcuda.dll concurrently with
 * Vulkan/DX12 on all 16 shared-memory bridge channels.
 */
#define _GNU_SOURCE
#include "cuda_vkd.h"
#include "nv_cuda_proto.h"
#include "optix_vkd.h"
#include "video_vkd.h"

#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/types.h>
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
typedef void    *CUarray;
typedef void    *CUmipmappedArray;
typedef uint64_t CUtexObject;
typedef uint64_t CUmemGenericAllocationHandle;

#define CUDA_SUCCESS                    0
#define CUDA_ERROR_INVALID_VALUE        1
#define CUDA_ERROR_OUT_OF_MEMORY        2
#define CUDA_ERROR_NOT_INITIALIZED      3
#define CUDA_ERROR_INVALID_CONTEXT      201
#define CUDA_ERROR_NOT_READY            600
#define CUDA_ERROR_NOT_SUPPORTED        801
#define CUDA_ERROR_UNKNOWN              999

#define CU_LAUNCH_PARAM_END             ((void *)0x00)
#define CU_LAUNCH_PARAM_BUFFER_POINTER  ((void *)0x01)
#define CU_LAUNCH_PARAM_BUFFER_SIZE     ((void *)0x02)

#define CU_MEMHOSTREGISTER_PORTABLE     0x01U
#define CU_MEMHOSTREGISTER_DEVICEMAP    0x02U

typedef struct { uint8_t bytes[16]; } CUuuid;

typedef struct {
    size_t Width;
    size_t Height;
    int    Format;
    unsigned int NumChannels;
} CUDA_ARRAY_DESCRIPTOR_v2;

typedef struct {
    size_t Width;
    size_t Height;
    size_t Depth;
    int    Format;
    unsigned int NumChannels;
    unsigned int Flags;
} CUDA_ARRAY3D_DESCRIPTOR_v2;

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
} CUDA_MEMCPY2D_v2;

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
} CUDA_MEMCPY3D_v2;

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
    int          format;
    size_t       width;
    size_t       height;
    size_t       depth;
    unsigned int firstMipmapLevel;
    unsigned int lastMipmapLevel;
    unsigned int firstLayer;
    unsigned int lastLayer;
    unsigned int reserved[16];
} CUDA_RESOURCE_VIEW_DESC;

typedef struct {
    int  id;
    char pad[4];
    union {
        char pad[64];
    } value;
} CUlaunchAttribute;

typedef struct {
    unsigned int gridDimX;
    unsigned int gridDimY;
    unsigned int gridDimZ;
    unsigned int blockDimX;
    unsigned int blockDimY;
    unsigned int blockDimZ;
    unsigned int sharedMemBytes;
    CUstream     hStream;
    CUlaunchAttribute *attrs;
    unsigned int numAttrs;
} CUlaunchConfig;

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

_Static_assert(sizeof(CUDA_ARRAY_DESCRIPTOR_v2) == 24, "CUDA_ARRAY_DESCRIPTOR_v2 ABI");
_Static_assert(sizeof(CUDA_ARRAY3D_DESCRIPTOR_v2) == 40, "CUDA_ARRAY3D_DESCRIPTOR_v2 ABI");
_Static_assert(sizeof(CUDA_MEMCPY3D_v2) == 200, "CUDA_MEMCPY3D_v2 ABI");
_Static_assert(sizeof(CUDA_RESOURCE_DESC) == 144, "CUDA_RESOURCE_DESC ABI");
_Static_assert(sizeof(CUDA_TEXTURE_DESC) == 104, "CUDA_TEXTURE_DESC ABI");
_Static_assert(sizeof(CUDA_RESOURCE_VIEW_DESC) == 112, "CUDA_RESOURCE_VIEW_DESC ABI");
_Static_assert(sizeof(CUlaunchAttribute) == 72, "CUlaunchAttribute ABI");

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
    CUresult (*cuMemPrefetchAsync_v2)(CUdeviceptr, size_t, CUmemLocation, unsigned int, CUstream);
    CUresult (*cuMemAdvise)(CUdeviceptr, size_t, int, CUdevice);
    CUresult (*cuMemAdvise_v2)(CUdeviceptr, size_t, int, CUmemLocation);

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
    CUresult (*cuMemcpy2DUnaligned)(const CUDA_MEMCPY2D_v2 *);
    CUresult (*cuMemcpy2DAsync)(const CUDA_MEMCPY2D_v2 *, CUstream);
    CUresult (*cuMemcpy3D)(const CUDA_MEMCPY3D_v2 *);
    CUresult (*cuMemcpy3DAsync)(const CUDA_MEMCPY3D_v2 *, CUstream);
    CUresult (*cuMemsetD8)(CUdeviceptr, unsigned char, size_t);
    CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream);
    CUresult (*cuMemsetD16)(CUdeviceptr, unsigned short, size_t);
    CUresult (*cuMemsetD16Async)(CUdeviceptr, unsigned short, size_t, CUstream);
    CUresult (*cuMemsetD32)(CUdeviceptr, unsigned int, size_t);
    CUresult (*cuMemsetD32Async)(CUdeviceptr, unsigned int, size_t, CUstream);

    CUresult (*cuArrayCreate)(CUarray *, const CUDA_ARRAY_DESCRIPTOR_v2 *);
    CUresult (*cuArrayGetDescriptor)(CUDA_ARRAY_DESCRIPTOR_v2 *, CUarray);
    CUresult (*cuArray3DCreate)(CUarray *, const CUDA_ARRAY3D_DESCRIPTOR_v2 *);
    CUresult (*cuArray3DGetDescriptor)(CUDA_ARRAY3D_DESCRIPTOR_v2 *, CUarray);
    CUresult (*cuArrayDestroy)(CUarray);
    CUresult (*cuMipmappedArrayCreate)(CUmipmappedArray *, const CUDA_ARRAY3D_DESCRIPTOR_v2 *, unsigned int);
    CUresult (*cuMipmappedArrayGetLevel)(CUarray *, CUmipmappedArray, unsigned int);
    CUresult (*cuMipmappedArrayDestroy)(CUmipmappedArray);
    CUresult (*cuTexObjectCreate)(CUtexObject *, const CUDA_RESOURCE_DESC *, const CUDA_TEXTURE_DESC *, const CUDA_RESOURCE_VIEW_DESC *);
    CUresult (*cuTexObjectDestroy)(CUtexObject);
    CUresult (*cuTexObjectGetResourceDesc)(CUDA_RESOURCE_DESC *, CUtexObject);
    CUresult (*cuTexObjectGetTextureDesc)(CUDA_TEXTURE_DESC *, CUtexObject);
    CUresult (*cuTexObjectGetResourceViewDesc)(CUDA_RESOURCE_VIEW_DESC *, CUtexObject);

    CUresult (*cuModuleLoadData)(CUmodule *, const void *);
    CUresult (*cuModuleUnload)(CUmodule);
    CUresult (*cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*cuModuleGetGlobal)(CUdeviceptr *, size_t *, CUmodule, const char *);
    CUresult (*cuFuncGetAttribute)(int *, int, CUfunction);
    CUresult (*cuFuncSetAttribute)(CUfunction, int, int);
    CUresult (*cuFuncSetCacheConfig)(CUfunction, int);
    CUresult (*cuFuncGetParamInfo)(CUfunction, size_t, size_t *, size_t *);
    CUresult (*cuOccupancyMaxActiveBlocksPerMultiprocessor)(int *, CUfunction, int, size_t);
    CUresult (*cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags)(int *, CUfunction, int, size_t, unsigned int);
    CUresult (*cuOccupancyMaxPotentialBlockSize)(int *, int *, CUfunction, void *, size_t, int);
    CUresult (*cuOccupancyMaxPotentialBlockSizeWithFlags)(int *, int *, CUfunction, void *, size_t, int, unsigned int);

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
    CUresult (*cuLaunchKernelEx)(const CUlaunchConfig *, CUfunction, void **, void **);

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

/* Serializes cuEventRecord / cuEventQuery / cuEventDestroy across worker & sem_poller threads */
static pthread_mutex_t g_cu_ev_mtx = PTHREAD_MUTEX_INITIALIZER;

/* Ensure /dev/nvidia-uvm and /dev/nvidia-uvm-tools char nodes exist if nvidia-uvm.ko is loaded */
static void cuda_vkd_ensure_uvm_nodes(void) {
    struct stat st;
    if (stat("/dev/nvidia-uvm", &st) == 0 && S_ISCHR(st.st_mode)) return;
    FILE *fp = fopen("/proc/devices", "r");
    if (!fp) return;
    char line[128];
    unsigned int uvm_maj = 0;
    while (fgets(line, sizeof(line), fp)) {
        unsigned int maj = 0;
        char name[64] = {0};
        if (sscanf(line, "%u %63s", &maj, name) == 2 && strcmp(name, "nvidia-uvm") == 0) {
            uvm_maj = maj;
            break;
        }
    }
    fclose(fp);
    if (uvm_maj > 0) {
        (void)mknod("/dev/nvidia-uvm", S_IFCHR | 0666, makedev(uvm_maj, 0));
        (void)chmod("/dev/nvidia-uvm", 0666);
        (void)mknod("/dev/nvidia-uvm-tools", S_IFCHR | 0666, makedev(uvm_maj, 1));
        (void)chmod("/dev/nvidia-uvm-tools", 0666);
    }
}

static void *cu_sym(const char *s1, const char *s2) {
    void *p = dlsym(g_cu.lib, s1);
    if (!p && s2) p = dlsym(g_cu.lib, s2);
    return p;
}

bool cuda_vkd_init(void *libcuda_handle) {
    if (g_cu.loaded) return true;
    cuda_vkd_ensure_uvm_nodes();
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
    LOAD(cuMemPrefetchAsync_v2, "cuMemPrefetchAsync_v2", NULL);
    LOAD(cuMemAdvise, "cuMemAdvise", NULL);
    LOAD(cuMemAdvise_v2, "cuMemAdvise_v2", NULL);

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
    LOAD(cuMemcpy2DUnaligned, "cuMemcpy2DUnaligned_v2", "cuMemcpy2DUnaligned");
    LOAD(cuMemcpy2DAsync, "cuMemcpy2DAsync_v2", "cuMemcpy2DAsync");
    LOAD(cuMemcpy3D, "cuMemcpy3D_v2", "cuMemcpy3D");
    LOAD(cuMemcpy3DAsync, "cuMemcpy3DAsync_v2", "cuMemcpy3DAsync");
    LOAD(cuMemsetD8, "cuMemsetD8_v2", "cuMemsetD8");
    LOAD(cuMemsetD8Async, "cuMemsetD8Async", NULL);
    LOAD(cuMemsetD16, "cuMemsetD16_v2", "cuMemsetD16");
    LOAD(cuMemsetD16Async, "cuMemsetD16Async", NULL);
    LOAD(cuMemsetD32, "cuMemsetD32_v2", "cuMemsetD32");
    LOAD(cuMemsetD32Async, "cuMemsetD32Async", NULL);

    LOAD(cuArrayCreate, "cuArrayCreate_v2", "cuArrayCreate");
    LOAD(cuArrayGetDescriptor, "cuArrayGetDescriptor_v2", "cuArrayGetDescriptor");
    LOAD(cuArray3DCreate, "cuArray3DCreate_v2", "cuArray3DCreate");
    LOAD(cuArray3DGetDescriptor, "cuArray3DGetDescriptor_v2", "cuArray3DGetDescriptor");
    LOAD(cuArrayDestroy, "cuArrayDestroy", NULL);
    LOAD(cuMipmappedArrayCreate, "cuMipmappedArrayCreate", NULL);
    LOAD(cuMipmappedArrayGetLevel, "cuMipmappedArrayGetLevel", NULL);
    LOAD(cuMipmappedArrayDestroy, "cuMipmappedArrayDestroy", NULL);
    LOAD(cuTexObjectCreate, "cuTexObjectCreate", NULL);
    LOAD(cuTexObjectDestroy, "cuTexObjectDestroy", NULL);
    LOAD(cuTexObjectGetResourceDesc, "cuTexObjectGetResourceDesc", NULL);
    LOAD(cuTexObjectGetTextureDesc, "cuTexObjectGetTextureDesc", NULL);
    LOAD(cuTexObjectGetResourceViewDesc, "cuTexObjectGetResourceViewDesc", NULL);

    LOAD(cuModuleLoadData, "cuModuleLoadData", NULL);
    LOAD(cuModuleUnload, "cuModuleUnload", NULL);
    LOAD(cuModuleGetFunction, "cuModuleGetFunction", NULL);
    LOAD(cuModuleGetGlobal, "cuModuleGetGlobal_v2", "cuModuleGetGlobal");
    LOAD(cuFuncGetAttribute, "cuFuncGetAttribute", NULL);
    LOAD(cuFuncSetAttribute, "cuFuncSetAttribute", NULL);
    LOAD(cuFuncSetCacheConfig, "cuFuncSetCacheConfig", NULL);
    LOAD(cuFuncGetParamInfo, "cuFuncGetParamInfo", NULL);
    LOAD(cuOccupancyMaxActiveBlocksPerMultiprocessor,
         "cuOccupancyMaxActiveBlocksPerMultiprocessor", NULL);
    LOAD(cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags,
         "cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags", NULL);
    LOAD(cuOccupancyMaxPotentialBlockSize, "cuOccupancyMaxPotentialBlockSize", NULL);
    LOAD(cuOccupancyMaxPotentialBlockSizeWithFlags, "cuOccupancyMaxPotentialBlockSizeWithFlags", NULL);

    LOAD(cuLinkCreate, "cuLinkCreate_v2", "cuLinkCreate");
    LOAD(cuLinkAddData, "cuLinkAddData_v2", "cuLinkAddData");
    LOAD(cuLinkComplete, "cuLinkComplete", NULL);
    LOAD(cuLinkDestroy, "cuLinkDestroy", NULL);

    LOAD(cuLaunchKernel, "cuLaunchKernel", NULL);
    LOAD(cuLaunchCooperativeKernel, "cuLaunchCooperativeKernel", NULL);
    LOAD(cuLaunchKernelEx, "cuLaunchKernelEx", NULL);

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
        fprintf(stderr, "[cuda-vkd] Real NVIDIA libcuda.so.1 initialized (param_info=%d, uvm=%d, tex=%d, graph=%d, ext=%d)\n",
                g_cu.cuFuncGetParamInfo != NULL,
                g_cu.cuMemAllocManaged != NULL,
                g_cu.cuTexObjectCreate != NULL,
                g_cu.cuGraphCreate != NULL,
                g_cu.cuImportExternalMemory != NULL);
    }
    return g_cu.loaded;
}

int32_t cuda_vkd_poll_event(void *cu_event) {
    if (!cu_event || !g_cu.loaded || !g_cu.cuEventQuery) return CUDA_ERROR_NOT_INITIALIZED;
    pthread_mutex_lock(&g_cu_ev_mtx);
    CUresult r = g_cu.cuEventQuery((CUevent)cu_event);
    pthread_mutex_unlock(&g_cu_ev_mtx);
    return (int32_t)r;
}

/* ============================================================================
 * Pro / Creative & Hardware Media Discovery (OptiX, NVENC, NVDEC)
 * ============================================================================ */
typedef int (*pfn_optixQueryFunctionTable)(int abiId, unsigned int numOptions,
                                           void *optionKeys, const void **optionValues,
                                           void *functionTable, size_t sizeOfFunctionTable);
typedef int (*pfn_NvEncodeAPIGetMaxSupportedVersion)(uint32_t *version);
/* Full 80-byte CUVIDDECODECAPS buffer matching SDK 12.2+ libnvcuvid.so.1 ABI */
struct cuvid_caps_full_guest {
    int32_t  eCodecType;
    int32_t  eChromaFormat;
    uint32_t nBitDepthMinus8;
    uint32_t reserved1[3];
    uint8_t  bIsSupported;
    uint8_t  nNumNVDECs;
    uint16_t nOutputFormatMask;
    uint32_t nMaxWidth;
    uint32_t nMaxHeight;
    uint32_t nMaxMBCount;
    uint16_t nMinWidth;
    uint16_t nMinHeight;
    uint8_t  bIsHistogramSupported;
    uint8_t  nCounterBitDepth;
    uint16_t nMaxHistogramBins;
    uint32_t reserved3[10];
};
typedef CUresult (*pfn_cuvidGetDecoderCaps)(struct cuvid_caps_full_guest *pdc);

static pthread_mutex_t g_pro_mtx = PTHREAD_MUTEX_INITIALIZER;
static struct {
    bool probed;
    void *lib_optix;
    void *lib_rtcore;
    void *lib_nvenc;
    void *lib_cuvid;
    void *lib_optflow;
    pfn_optixQueryFunctionTable optixQueryFunctionTable;
    pfn_NvEncodeAPIGetMaxSupportedVersion NvEncodeAPIGetMaxSupportedVersion;
    pfn_cuvidGetDecoderCaps cuvidGetDecoderCaps;
    uint32_t flags;
    uint32_t optix_max_abi;
    uint32_t nvenc_max_version;
    uint32_t cuvid_codec_mask;
    uint32_t cuvid_max_width;
    uint32_t cuvid_max_height;
    char     rtcore_soname[64];
} g_pro;

static void pro_probe_locked(void) {
    if (g_pro.probed) return;
    g_pro.probed = true;

    cuda_vkd_ensure_uvm_nodes();
    struct stat st;
    if (stat("/dev/nvidia-uvm", &st) == 0 && S_ISCHR(st.st_mode)) {
        g_pro.flags |= NV_PRO_CAP_UVM_DEV;
    }

    static const char *const rtcore_cands[] = {
        "libnvidia-rtcore.so.620.85.02",
        "libnvidia-rtcore.so.1",
        "libnvidia-rtcore.so",
    };
    for (size_t i = 0; i < sizeof(rtcore_cands) / sizeof(rtcore_cands[0]); i++) {
        g_pro.lib_rtcore = dlopen(rtcore_cands[i], RTLD_LAZY | RTLD_LOCAL);
        if (g_pro.lib_rtcore) {
            g_pro.flags |= NV_PRO_CAP_RTCORE;
            snprintf(g_pro.rtcore_soname, sizeof(g_pro.rtcore_soname), "%s", rtcore_cands[i]);
            break;
        }
    }

    g_pro.lib_optix = dlopen("libnvoptix.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!g_pro.lib_optix) g_pro.lib_optix = dlopen("libnvoptix.so.620.85.02", RTLD_NOW | RTLD_GLOBAL);
    if (!g_pro.lib_optix) g_pro.lib_optix = dlopen("libnvoptix.so", RTLD_NOW | RTLD_GLOBAL);
    if (g_pro.lib_optix) {
        g_pro.optixQueryFunctionTable =
            (pfn_optixQueryFunctionTable)dlsym(g_pro.lib_optix, "optixQueryFunctionTable");
        if (g_pro.optixQueryFunctionTable) {
            g_pro.flags |= NV_PRO_CAP_OPTIX;
            static const int k_abis[] = { 105, 97, 95, 90, 87, 85, 80, 75, 68, 65, 60, 55, 47, 41, 36, 22 };
            uint8_t dummy_tbl[2048];
            for (size_t i = 0; i < sizeof(k_abis) / sizeof(k_abis[0]); i++) {
                /* Probe with size=0 first: unsupported ABI returns 7801 (UNSUPPORTED_ABI_VERSION),
                 * while a supported ABI with wrong table size returns 7802 (FUNCTION_TABLE_SIZE_MISMATCH)
                 * or 0 (OPTIX_SUCCESS). */
                int rc = g_pro.optixQueryFunctionTable(k_abis[i], 0, NULL, NULL, dummy_tbl, 0);
                if (rc == 0 || rc == 7802 || rc == 7804) {
                    g_pro.optix_max_abi = (uint32_t)k_abis[i];
                    break;
                }
            }
        }
    }

    g_pro.lib_nvenc = dlopen("libnvidia-encode.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!g_pro.lib_nvenc) g_pro.lib_nvenc = dlopen("libnvidia-encode.so", RTLD_NOW | RTLD_LOCAL);
    if (g_pro.lib_nvenc) {
        g_pro.NvEncodeAPIGetMaxSupportedVersion =
            (pfn_NvEncodeAPIGetMaxSupportedVersion)dlsym(g_pro.lib_nvenc, "NvEncodeAPIGetMaxSupportedVersion");
        if (g_pro.NvEncodeAPIGetMaxSupportedVersion) {
            g_pro.flags |= NV_PRO_CAP_NVENC;
            uint32_t ver = 0;
            if (g_pro.NvEncodeAPIGetMaxSupportedVersion(&ver) == 0) {
                g_pro.nvenc_max_version = ver;
            }
        }
    }

    g_pro.lib_cuvid = dlopen("libnvcuvid.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!g_pro.lib_cuvid) g_pro.lib_cuvid = dlopen("libnvcuvid.so", RTLD_NOW | RTLD_LOCAL);
    if (g_pro.lib_cuvid) {
        g_pro.cuvidGetDecoderCaps =
            (pfn_cuvidGetDecoderCaps)dlsym(g_pro.lib_cuvid, "cuvidGetDecoderCaps");
        if (g_pro.cuvidGetDecoderCaps) {
            g_pro.flags |= NV_PRO_CAP_NVCUVID;
            /* Probe standard codecs (4=H264, 8=HEVC, 9=VP9, 11=AV1) if a context is active */
            static const int k_codecs[] = { 4, 8, 9, 11 };
            for (size_t i = 0; i < sizeof(k_codecs) / sizeof(k_codecs[0]); i++) {
                struct cuvid_caps_full_guest dc;
                memset(&dc, 0, sizeof(dc));
                dc.eCodecType = k_codecs[i];
                dc.eChromaFormat = 1; /* 4:2:0 */
                dc.nBitDepthMinus8 = 0;
                if (g_pro.cuvidGetDecoderCaps(&dc) == CUDA_SUCCESS && dc.bIsSupported) {
                    g_pro.cuvid_codec_mask |= (1U << k_codecs[i]);
                    if (dc.nMaxWidth > g_pro.cuvid_max_width) g_pro.cuvid_max_width = dc.nMaxWidth;
                    if (dc.nMaxHeight > g_pro.cuvid_max_height) g_pro.cuvid_max_height = dc.nMaxHeight;
                }
            }
        }
    }

    g_pro.lib_optflow = dlopen("libnvidia-opticalflow.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (g_pro.lib_optflow) {
        g_pro.flags |= NV_PRO_CAP_OPTICALFLOW;
    }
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

void *cuda_vkd_lookup_cma_va(uint64_t session_id, uint64_t host_id, uint64_t min_end_offset) {
    if (!host_id) return NULL;
    cu_session_t *s = sess_get(session_id, false);
    if (!s) return NULL;
    void *va = NULL;
    pthread_mutex_lock(&s->mtx);
    cu_host_ent_t *e = sess_find_host_locked(s, host_id);
    if (e && min_end_offset <= e->aligned_sz) {
        va = e->va;
    }
    pthread_mutex_unlock(&s->mtx);
    return va;
}

/* ============================================================================
 * Chunked >16 MiB Staged Blob Table (up to 256 MiB per blob)
 * ============================================================================ */
#define CU_MAX_STAGED_BLOBS 64

typedef struct {
    bool     in_use;
    uint64_t blob_id;
    uint64_t session_id;
    uint8_t *data;
    size_t   total_size;
    uint32_t busy_writers;
} cu_staged_blob_t;

static pthread_mutex_t  g_blob_mtx = PTHREAD_MUTEX_INITIALIZER;
static cu_staged_blob_t g_staged_blobs[CU_MAX_STAGED_BLOBS];
static uint64_t         g_next_blob_id = 1ULL;

bool cuda_vkd_take_staged_blob(uint64_t blob_id, uint8_t **out_data, size_t *out_size) {
    if (!blob_id || !out_data || !out_size) return false;
    *out_data = NULL;
    *out_size = 0;
    pthread_mutex_lock(&g_blob_mtx);
    for (int i = 0; i < CU_MAX_STAGED_BLOBS; i++) {
        if (g_staged_blobs[i].in_use && g_staged_blobs[i].blob_id == blob_id) {
            if (g_staged_blobs[i].busy_writers != 0) {
                pthread_mutex_unlock(&g_blob_mtx);
                return false;
            }
            *out_data = g_staged_blobs[i].data;
            *out_size = g_staged_blobs[i].total_size;
            g_staged_blobs[i].in_use = false;
            g_staged_blobs[i].data = NULL;
            g_staged_blobs[i].total_size = 0;
            pthread_mutex_unlock(&g_blob_mtx);
            return true;
        }
    }
    pthread_mutex_unlock(&g_blob_mtx);
    return false;
}

static void staged_blobs_free_session(uint64_t session_id) {
    pthread_mutex_lock(&g_blob_mtx);
    for (int i = 0; i < CU_MAX_STAGED_BLOBS; i++) {
        if (!g_staged_blobs[i].in_use) continue;
        if ((session_id == 0 || g_staged_blobs[i].session_id == session_id) &&
            g_staged_blobs[i].busy_writers == 0) {
            free(g_staged_blobs[i].data);
            g_staged_blobs[i].data = NULL;
            g_staged_blobs[i].total_size = 0;
            g_staged_blobs[i].in_use = false;
        }
    }
    pthread_mutex_unlock(&g_blob_mtx);
}

__attribute__((destructor))
static void cuda_vkd_fini_blobs(void) {
    staged_blobs_free_session(0);
}

void *cuda_vkd_lookup_ctx(uint64_t ctx_id) {
    if (!ctx_id) return NULL;
    CUcontext target = (CUcontext)(uintptr_t)ctx_id;
    pthread_mutex_lock(&g_sess_mtx);
    for (int i = 0; i < CU_MAX_SESSIONS; i++) {
        if (!g_sessions[i].in_use) continue;
        cu_session_t *s = &g_sessions[i];
        pthread_mutex_lock(&s->mtx);
        for (int j = 0; j < CU_MAX_CTX; j++) {
            if (s->ctxs[j].in_use && s->ctxs[j].ctx == target) {
                pthread_mutex_unlock(&s->mtx);
                pthread_mutex_unlock(&g_sess_mtx);
                return (void *)target;
            }
        }
        pthread_mutex_unlock(&s->mtx);
    }
    pthread_mutex_unlock(&g_sess_mtx);
    return NULL;
}

void cuda_vkd_destroy_session(uint64_t session_id) {
    /* Destroy OptiX contexts/objects, video sessions & staged blobs BEFORE tearing down CUcontexts */
    optix_vkd_destroy_session(session_id);
    staged_blobs_free_session(session_id);
    video_vkd_destroy_session(session_id);
    cu_session_t *s = sess_get(session_id, false);
    if (!s) return;

    nv_vkd_cu_event_slot_free_session(session_id);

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
 * Texture Descriptor Wire <-> Native Helpers
 * ============================================================================ */
static void wire_to_res_desc(const struct nv_cu_res_desc_wire *w, CUDA_RESOURCE_DESC *out) {
    memset(out, 0, sizeof(*out));
    out->resType = w->res_type;
    out->flags = w->flags;
    switch (w->res_type) {
    case 0: /* CU_RESOURCE_TYPE_ARRAY */
        out->res.array.hArray = (CUarray)(uintptr_t)w->handle_or_devptr;
        break;
    case 1: /* CU_RESOURCE_TYPE_MIPMAPPED_ARRAY */
        out->res.mipmap.hMipmappedArray = (CUmipmappedArray)(uintptr_t)w->handle_or_devptr;
        break;
    case 2: /* CU_RESOURCE_TYPE_LINEAR */
        out->res.linear.devPtr = (CUdeviceptr)w->handle_or_devptr;
        out->res.linear.format = w->format;
        out->res.linear.numChannels = w->num_channels;
        out->res.linear.sizeInBytes = (size_t)w->size_or_width;
        break;
    case 3: /* CU_RESOURCE_TYPE_PITCH2D */
        out->res.pitch2D.devPtr = (CUdeviceptr)w->handle_or_devptr;
        out->res.pitch2D.format = w->format;
        out->res.pitch2D.numChannels = w->num_channels;
        out->res.pitch2D.width = (size_t)w->size_or_width;
        out->res.pitch2D.height = (size_t)w->height;
        out->res.pitch2D.pitchInBytes = (size_t)w->pitch_in_bytes;
        break;
    default:
        break;
    }
}

static void res_desc_to_wire(const CUDA_RESOURCE_DESC *in, struct nv_cu_res_desc_wire *w) {
    memset(w, 0, sizeof(*w));
    w->res_type = in->resType;
    w->flags = in->flags;
    switch (in->resType) {
    case 0:
        w->handle_or_devptr = (uint64_t)(uintptr_t)in->res.array.hArray;
        break;
    case 1:
        w->handle_or_devptr = (uint64_t)(uintptr_t)in->res.mipmap.hMipmappedArray;
        break;
    case 2:
        w->handle_or_devptr = (uint64_t)in->res.linear.devPtr;
        w->format = in->res.linear.format;
        w->num_channels = in->res.linear.numChannels;
        w->size_or_width = (uint64_t)in->res.linear.sizeInBytes;
        break;
    case 3:
        w->handle_or_devptr = (uint64_t)in->res.pitch2D.devPtr;
        w->format = in->res.pitch2D.format;
        w->num_channels = in->res.pitch2D.numChannels;
        w->size_or_width = (uint64_t)in->res.pitch2D.width;
        w->height = (uint64_t)in->res.pitch2D.height;
        w->pitch_in_bytes = (uint64_t)in->res.pitch2D.pitchInBytes;
        break;
    default:
        break;
    }
}

static void wire_to_tex_desc(const struct nv_cu_tex_desc_wire *w, CUDA_TEXTURE_DESC *out) {
    memset(out, 0, sizeof(*out));
    for (int i = 0; i < 3; i++) out->addressMode[i] = w->address_mode[i];
    out->filterMode = w->filter_mode;
    out->flags = w->flags;
    out->maxAnisotropy = w->max_anisotropy;
    out->mipmapFilterMode = w->mipmap_filter_mode;
    out->mipmapLevelBias = w->mipmap_level_bias;
    out->minMipmapLevelClamp = w->min_mipmap_level_clamp;
    out->maxMipmapLevelClamp = w->max_mipmap_level_clamp;
    for (int i = 0; i < 4; i++) out->borderColor[i] = w->border_color[i];
}

static void tex_desc_to_wire(const CUDA_TEXTURE_DESC *in, struct nv_cu_tex_desc_wire *w) {
    memset(w, 0, sizeof(*w));
    for (int i = 0; i < 3; i++) w->address_mode[i] = in->addressMode[i];
    w->filter_mode = in->filterMode;
    w->flags = in->flags;
    w->max_anisotropy = in->maxAnisotropy;
    w->mipmap_filter_mode = in->mipmapFilterMode;
    w->mipmap_level_bias = in->mipmapLevelBias;
    w->min_mipmap_level_clamp = in->minMipmapLevelClamp;
    w->max_mipmap_level_clamp = in->maxMipmapLevelClamp;
    for (int i = 0; i < 4; i++) w->border_color[i] = in->borderColor[i];
}

static void wire_to_view_desc(const struct nv_cu_res_view_wire *w, CUDA_RESOURCE_VIEW_DESC *out) {
    memset(out, 0, sizeof(*out));
    out->format = w->format;
    out->width = (size_t)w->width;
    out->height = (size_t)w->height;
    out->depth = (size_t)w->depth;
    out->firstMipmapLevel = w->first_mipmap_level;
    out->lastMipmapLevel = w->last_mipmap_level;
    out->firstLayer = w->first_layer;
    out->lastLayer = w->last_layer;
}

static void view_desc_to_wire(const CUDA_RESOURCE_VIEW_DESC *in, struct nv_cu_res_view_wire *w) {
    memset(w, 0, sizeof(*w));
    w->has_view = 1;
    w->format = in->format;
    w->width = (uint64_t)in->width;
    w->height = (uint64_t)in->height;
    w->depth = (uint64_t)in->depth;
    w->first_mipmap_level = in->firstMipmapLevel;
    w->last_mipmap_level = in->lastMipmapLevel;
    w->first_layer = in->firstLayer;
    w->last_layer = in->lastLayer;
}

/* ============================================================================
 * Shared Single-Command & Batched Async Command Execution Helpers
 * ============================================================================ */
static bool bind_ctx(uint64_t ctx_id) {
    if (!ctx_id || !g_cu.cuCtxSetCurrent) return true;
    return g_cu.cuCtxSetCurrent((CUcontext)(uintptr_t)ctx_id) == CUDA_SUCCESS;
}

bool cuda_vkd_bind_ctx(uint64_t ctx_id) {
    if (!g_cu.loaded && !cuda_vkd_init(NULL)) return false;
    return bind_ctx(ctx_id);
}

static bool stream_is_capturing(CUstream strm) {
    if (!g_cu.cuStreamIsCapturing) return false;
    int status = 0;
    return (g_cu.cuStreamIsCapturing(strm, &status) == CUDA_SUCCESS && status != 0);
}

static CUresult exec_launch_one(cu_session_t *sess, uint32_t fn_op,
                                const uint8_t *cmd_buf, uint32_t cmd_len) {
    if (fn_op == NV_CU_LAUNCH_KERNEL_EX) {
        if (cmd_len < sizeof(struct nv_cu_launch_ex_req)) return CUDA_ERROR_INVALID_VALUE;
        struct nv_cu_launch_ex_req lx;
        memcpy(&lx, cmd_buf, sizeof(lx));
        if (lx.num_attrs > NV_CUDA_MAX_LAUNCH_ATTRS || lx.param_buf_size > 4096U)
            return CUDA_ERROR_INVALID_VALUE;
        size_t attrs_bytes = (size_t)lx.num_attrs * sizeof(struct nv_cu_launch_attr_wire);
        if (cmd_len < sizeof(lx) + attrs_bytes + lx.param_buf_size)
            return CUDA_ERROR_INVALID_VALUE;

        CUlaunchAttribute attrs[NV_CUDA_MAX_LAUNCH_ATTRS];
        memset(attrs, 0, sizeof(attrs));
        const uint8_t *aptr = cmd_buf + sizeof(lx);
        for (uint32_t i = 0; i < lx.num_attrs; i++) {
            struct nv_cu_launch_attr_wire aw;
            memcpy(&aw, aptr + i * sizeof(aw), sizeof(aw));
            attrs[i].id = aw.id;
            memcpy(attrs[i].value.pad, aw.val, sizeof(attrs[i].value.pad));
        }

        uint8_t pcopy[4096];
        void *pptr = NULL;
        size_t psz = lx.param_buf_size;
        if (psz > 0) {
            memcpy(pcopy, aptr + attrs_bytes, psz);
            pptr = pcopy;
        }
        void *extra[5] = {
            CU_LAUNCH_PARAM_BUFFER_POINTER, pptr,
            CU_LAUNCH_PARAM_BUFFER_SIZE, &psz,
            CU_LAUNCH_PARAM_END
        };
        if (g_cu.cuLaunchKernelEx) {
            CUlaunchConfig cfg;
            memset(&cfg, 0, sizeof(cfg));
            cfg.gridDimX = lx.grid_x;
            cfg.gridDimY = lx.grid_y;
            cfg.gridDimZ = lx.grid_z;
            cfg.blockDimX = lx.block_x;
            cfg.blockDimY = lx.block_y;
            cfg.blockDimZ = lx.block_z;
            cfg.sharedMemBytes = lx.shared_mem_bytes;
            cfg.hStream = (CUstream)(uintptr_t)lx.stream_id;
            cfg.attrs = lx.num_attrs ? attrs : NULL;
            cfg.numAttrs = lx.num_attrs;
            return g_cu.cuLaunchKernelEx(&cfg, (CUfunction)(uintptr_t)lx.func_id,
                                         NULL, psz ? extra : NULL);
        }
        return g_cu.cuLaunchKernel((CUfunction)(uintptr_t)lx.func_id,
                                   lx.grid_x, lx.grid_y, lx.grid_z,
                                   lx.block_x, lx.block_y, lx.block_z,
                                   lx.shared_mem_bytes,
                                   (CUstream)(uintptr_t)lx.stream_id,
                                   NULL, psz ? extra : NULL);
    }

    if (cmd_len < sizeof(struct nv_cu_launch_req)) return CUDA_ERROR_INVALID_VALUE;
    struct nv_cu_launch_req lr;
    memcpy(&lr, cmd_buf, sizeof(lr));
    if (cmd_len < sizeof(lr) + lr.param_buf_size || lr.param_buf_size > 4096U)
        return CUDA_ERROR_INVALID_VALUE;

    uint8_t pcopy[4096];
    void *pptr = NULL;
    size_t psz = lr.param_buf_size;
    if (psz > 0) {
        memcpy(pcopy, cmd_buf + sizeof(lr), psz);
        pptr = pcopy;
    }
    if (fn_op == NV_CU_LAUNCH_KERNEL) {
        void *extra[5] = {
            CU_LAUNCH_PARAM_BUFFER_POINTER, pptr,
            CU_LAUNCH_PARAM_BUFFER_SIZE, &psz,
            CU_LAUNCH_PARAM_END
        };
        return g_cu.cuLaunchKernel((CUfunction)(uintptr_t)lr.func_id,
                                   lr.grid_x, lr.grid_y, lr.grid_z,
                                   lr.block_x, lr.block_y, lr.block_z,
                                   lr.shared_mem_bytes,
                                   (CUstream)(uintptr_t)lr.stream_id,
                                   NULL, psz ? extra : NULL);
    }

    /* cuLaunchCooperativeKernel reconstructs kernelParams** from cached param info */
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
    return g_cu.cuLaunchCooperativeKernel
               ? g_cu.cuLaunchCooperativeKernel((CUfunction)(uintptr_t)lr.func_id,
                                                lr.grid_x, lr.grid_y, lr.grid_z,
                                                lr.block_x, lr.block_y, lr.block_z,
                                                lr.shared_mem_bytes,
                                                (CUstream)(uintptr_t)lr.stream_id,
                                                np ? kptrs : NULL)
               : CUDA_ERROR_NOT_SUPPORTED;
}

static CUresult exec_async_subcmd(cu_session_t *sess, const struct nv_cuda_req_hdr *shdr,
                                  const uint8_t *cmd_buf, uint32_t cmd_len,
                                  bool in_batch, bool *out_armed_event) {
    struct nv_cu_u64_req ureq;
    memset(&ureq, 0, sizeof(ureq));
    if (cmd_len >= sizeof(ureq)) memcpy(&ureq, cmd_buf, sizeof(ureq));

    switch (shdr->fn) {
    case NV_CU_LAUNCH_KERNEL:
    case NV_CU_LAUNCH_COOP_KERNEL:
    case NV_CU_LAUNCH_KERNEL_EX:
        return exec_launch_one(sess, shdr->fn, cmd_buf, cmd_len);

    case NV_CU_MEMSET_D8:
    case NV_CU_MEMSET_D16:
    case NV_CU_MEMSET_D32: {
        if (cmd_len < sizeof(struct nv_cu_memset_req)) return CUDA_ERROR_INVALID_VALUE;
        struct nv_cu_memset_req ms;
        memcpy(&ms, cmd_buf, sizeof(ms));
        if (shdr->fn == NV_CU_MEMSET_D8) {
            return ms.is_async ? g_cu.cuMemsetD8Async((CUdeviceptr)ms.dst, (unsigned char)ms.value,
                                                      (size_t)ms.count, (CUstream)(uintptr_t)ms.stream_id)
                               : g_cu.cuMemsetD8((CUdeviceptr)ms.dst, (unsigned char)ms.value, (size_t)ms.count);
        }
        if (shdr->fn == NV_CU_MEMSET_D16) {
            return ms.is_async ? g_cu.cuMemsetD16Async((CUdeviceptr)ms.dst, (unsigned short)ms.value,
                                                       (size_t)ms.count, (CUstream)(uintptr_t)ms.stream_id)
                               : g_cu.cuMemsetD16((CUdeviceptr)ms.dst, (unsigned short)ms.value, (size_t)ms.count);
        }
        return ms.is_async ? g_cu.cuMemsetD32Async((CUdeviceptr)ms.dst, (unsigned int)ms.value,
                                                   (size_t)ms.count, (CUstream)(uintptr_t)ms.stream_id)
                           : g_cu.cuMemsetD32((CUdeviceptr)ms.dst, (unsigned int)ms.value, (size_t)ms.count);
    }

    case NV_CU_MEMCPY_D2D: {
        if (cmd_len < sizeof(struct nv_cu_memcpy_req)) return CUDA_ERROR_INVALID_VALUE;
        struct nv_cu_memcpy_req mr;
        memcpy(&mr, cmd_buf, sizeof(mr));
        bool async = (shdr->flags & NV_CU_COPY_FLAG_ASYNC) != 0;
        return async ? g_cu.cuMemcpyDtoDAsync((CUdeviceptr)mr.dst, (CUdeviceptr)mr.src,
                                              (size_t)mr.size, (CUstream)(uintptr_t)mr.stream_id)
                     : g_cu.cuMemcpyDtoD((CUdeviceptr)mr.dst, (CUdeviceptr)mr.src, (size_t)mr.size);
    }

    case NV_CU_MEMCPY_H2D: {
        if (cmd_len < sizeof(struct nv_cu_memcpy_req)) return CUDA_ERROR_INVALID_VALUE;
        struct nv_cu_memcpy_req mr;
        memcpy(&mr, cmd_buf, sizeof(mr));
        bool async = (shdr->flags & NV_CU_COPY_FLAG_ASYNC) != 0;
        bool cma   = (shdr->flags & NV_CU_COPY_FLAG_CMA_HOST) != 0;
        const void *src_ptr = NULL;
        if (cma) {
            pthread_mutex_lock(&sess->mtx);
            cu_host_ent_t *e = sess_find_host_locked(sess, mr.src);
            if (e && mr.host_off + mr.size <= e->aligned_sz) {
                src_ptr = (const uint8_t *)e->va + mr.host_off;
            }
            pthread_mutex_unlock(&sess->mtx);
            if (!src_ptr) return CUDA_ERROR_INVALID_VALUE;
        } else {
            if (cmd_len < sizeof(mr) + mr.size) return CUDA_ERROR_INVALID_VALUE;
            src_ptr = cmd_buf + sizeof(mr);
        }
        CUstream strm = (CUstream)(uintptr_t)mr.stream_id;
        if (async && cma) {
            return g_cu.cuMemcpyHtoDAsync((CUdeviceptr)mr.dst, src_ptr, (size_t)mr.size, strm);
        }
        if (async) {
            /* For <= 64 KiB batched inline H2D or capturing streams, libcuda.so.1 stages
             * unpinned pageable buffers synchronously into its internal pinned ring buffer
             * inside cuMemcpyHtoDAsync without breaking stream ordering or stream capture! */
            CUresult r = g_cu.cuMemcpyHtoDAsync((CUdeviceptr)mr.dst, src_ptr, (size_t)mr.size, strm);
            if (r == CUDA_SUCCESS && !in_batch && mr.size > NV_CUDA_BATCH_INLINE_H2D_MAX &&
                !stream_is_capturing(strm)) {
                CUresult sr = g_cu.cuStreamSynchronize(strm);
                if (sr != CUDA_SUCCESS) r = sr;
            }
            return r;
        }
        return g_cu.cuMemcpyHtoD((CUdeviceptr)mr.dst, src_ptr, (size_t)mr.size);
    }

    case NV_CU_EVENT_RECORD: {
        CUevent ev = (CUevent)(uintptr_t)ureq.a0;
        CUstream strm = (CUstream)(uintptr_t)ureq.a1;
        uint32_t sem_slot = (uint32_t)ureq.a2;
        uint64_t seq = ureq.a3;
        pthread_mutex_lock(&g_cu_ev_mtx);
        CUresult r = g_cu.cuEventRecord(ev, strm);
        pthread_mutex_unlock(&g_cu_ev_mtx);
        if (seq > 0 && sem_slot < NV_BRIDGE_SEM_MAX) {
            if (r == CUDA_SUCCESS) {
                nv_vkd_cu_event_slot_arm(sem_slot, ev, seq);
                if (out_armed_event) *out_armed_event = true;
            } else {
                nv_vkd_cu_event_slot_complete(sem_slot, ev, seq, r);
            }
        }
        return r;
    }

    case NV_CU_STREAM_WAIT_EVENT:
        return g_cu.cuStreamWaitEvent((CUstream)(uintptr_t)ureq.a0,
                                      (CUevent)(uintptr_t)ureq.a1, (unsigned int)ureq.a2);

    case NV_CU_GRAPH_LAUNCH:
        return g_cu.cuGraphLaunch
                   ? g_cu.cuGraphLaunch((CUgraphExec)(uintptr_t)ureq.a0, (CUstream)(uintptr_t)ureq.a1)
                   : CUDA_ERROR_NOT_SUPPORTED;

    case NV_CU_MEM_PREFETCH_ASYNC:
        return g_cu.cuMemPrefetchAsync
                   ? g_cu.cuMemPrefetchAsync((CUdeviceptr)ureq.a0, (size_t)ureq.a1,
                                             (CUdevice)ureq.a2, (CUstream)(uintptr_t)ureq.a3)
                   : CUDA_SUCCESS;

    case NV_CU_MEM_PREFETCH_ASYNC_V2: {
        CUmemLocation loc = { (int)ureq.a2, (int)ureq.a3 };
        if (g_cu.cuMemPrefetchAsync_v2) {
            return g_cu.cuMemPrefetchAsync_v2((CUdeviceptr)ureq.a0, (size_t)ureq.a1,
                                              loc, (unsigned int)ureq.a4,
                                              (CUstream)(uintptr_t)ureq.a5);
        }
        if (g_cu.cuMemPrefetchAsync) {
            CUdevice dst = (loc.type == 2 /* HOST */) ? (CUdevice)-1 : (CUdevice)loc.id;
            return g_cu.cuMemPrefetchAsync((CUdeviceptr)ureq.a0, (size_t)ureq.a1,
                                           dst, (CUstream)(uintptr_t)ureq.a5);
        }
        return CUDA_SUCCESS;
    }

    default:
        return CUDA_ERROR_NOT_SUPPORTED;
    }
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
    if (hdr.ctx_id && hdr.fn != NV_CU_CTX_DESTROY && hdr.fn != NV_CU_PRIMARY_CTX_RELEASE &&
        hdr.fn != NV_CU_STAGE_BLOB && hdr.fn != NV_CUDA_OP_OPTIX_CALL) {
        if (!bind_ctx(hdr.ctx_id)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_CONTEXT, 0, 0, 0, 0);
            return;
        }
    }

    struct nv_cu_u64_req ureq;
    memset(&ureq, 0, sizeof(ureq));
    if (req_len >= sizeof(ureq)) memcpy(&ureq, req_buf, sizeof(ureq));

    switch (hdr.fn) {
    /* --- Batched Asynchronous Stream Execution --- */
    case NV_CUDA_OP_BATCH_ASYNC: {
        if (req_len < sizeof(struct nv_cu_batch_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_batch_req br;
        memcpy(&br, req_buf, sizeof(br));
        if (req_len < sizeof(br) + br.payload_bytes || br.num_cmds > NV_CUDA_BATCH_MAX_CMDS * 4U) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        const uint8_t *cur = req_buf + sizeof(br);
        const uint8_t *end = cur + br.payload_bytes;
        uint64_t bound_ctx = hdr.ctx_id;
        CUresult first_err = CUDA_SUCCESS;
        uint32_t executed = 0;
        bool armed_any = false;

        for (uint32_t i = 0; i < br.num_cmds; i++) {
            if ((size_t)(end - cur) < sizeof(struct nv_cu_batch_cmd_hdr)) {
                if (first_err == CUDA_SUCCESS) first_err = CUDA_ERROR_INVALID_VALUE;
                break;
            }
            struct nv_cu_batch_cmd_hdr chdr;
            memcpy(&chdr, cur, sizeof(chdr));
            cur += sizeof(chdr);
            uint32_t aligned = (chdr.cmd_len + 7U) & ~7U;
            if (chdr.cmd_len < sizeof(struct nv_cuda_req_hdr) || (size_t)(end - cur) < aligned) {
                if (first_err == CUDA_SUCCESS) first_err = CUDA_ERROR_INVALID_VALUE;
                break;
            }
            struct nv_cuda_req_hdr shdr;
            memcpy(&shdr, cur, sizeof(shdr));
            if (first_err == CUDA_SUCCESS) {
                if (shdr.ctx_id && shdr.ctx_id != bound_ctx) {
                    if (!bind_ctx(shdr.ctx_id)) {
                        first_err = CUDA_ERROR_INVALID_CONTEXT;
                    } else {
                        bound_ctx = shdr.ctx_id;
                    }
                }
                if (first_err == CUDA_SUCCESS) {
                    CUresult sr = exec_async_subcmd(sess, &shdr, cur, chdr.cmd_len, true, &armed_any);
                    if (sr != CUDA_SUCCESS) first_err = sr;
                    else executed++;
                }
            }
            /* If an earlier batched op failed, propagate error to any queued event tickets
             * so zero-IPC host polling never waits forever on an aborted batch ticket. */
            if (first_err != CUDA_SUCCESS && shdr.fn == NV_CU_EVENT_RECORD &&
                chdr.cmd_len >= sizeof(struct nv_cu_u64_req)) {
                struct nv_cu_u64_req er;
                memcpy(&er, cur, sizeof(er));
                if (er.a3 > 0 && er.a2 < NV_BRIDGE_SEM_MAX) {
                    nv_vkd_cu_event_slot_complete((uint32_t)er.a2, (void *)(uintptr_t)er.a0,
                                                  er.a3, first_err);
                }
            }
            cur += aligned;
        }
        if (armed_any) nv_vkd_cu_events_refresh();
        finish_u64(ch, pay_buf, first_err, executed, 0, 0, 0);
        return;
    }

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
        nv_vkd_cu_events_refresh();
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

    /* --- Device Memory, Managed Memory (UVM) & Pointers --- */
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
        if (!g_cu.cuPointerGetAttribute) {
            finish_u64(ch, pay_buf, CUDA_ERROR_NOT_SUPPORTED, 0, 0, 0, 0);
            return;
        }
        uint8_t b0[32], b1[32];
        memset(b0, 0x00, sizeof(b0));
        memset(b1, 0xFF, sizeof(b1));
        int attr = (int)ureq.a0;
        CUdeviceptr ptr = (CUdeviceptr)ureq.a1;
        CUresult r = g_cu.cuPointerGetAttribute(b0, attr, ptr);
        uint64_t r0 = 0, r1 = 0, wlen = 0;
        if (r == CUDA_SUCCESS) {
            (void)g_cu.cuPointerGetAttribute(b1, attr, ptr);
            for (uint32_t i = 0; i < 16U; i++) {
                if (b0[i] == b1[i]) wlen = i + 1U;
            }
            if (wlen == 0) wlen = 4U;
            memcpy(&r0, b0, 8);
            memcpy(&r1, b0 + 8, 8);
        }
        finish_u64(ch, pay_buf, r, r0, r1, wlen, 0);
        return;
    }
    case NV_CU_MEM_ALLOC_MANAGED: {
        cuda_vkd_ensure_uvm_nodes();
        CUdeviceptr dp = 0;
        CUresult r = g_cu.cuMemAllocManaged
                         ? g_cu.cuMemAllocManaged(&dp, (size_t)ureq.a0, (unsigned int)ureq.a1)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, dp, 0, 0, 0);
        return;
    }
    case NV_CU_MEM_PREFETCH_ASYNC:
    case NV_CU_MEM_PREFETCH_ASYNC_V2: {
        CUresult r = exec_async_subcmd(sess, &hdr, req_buf, req_len, false, NULL);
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
    case NV_CU_MEM_ADVISE_V2: {
        CUmemLocation loc = { (int)ureq.a3, (int)ureq.a4 };
        CUresult r;
        if (g_cu.cuMemAdvise_v2) {
            r = g_cu.cuMemAdvise_v2((CUdeviceptr)ureq.a0, (size_t)ureq.a1, (int)ureq.a2, loc);
        } else if (g_cu.cuMemAdvise) {
            CUdevice dev = (loc.type == 2 /* HOST */) ? (CUdevice)-1 : (CUdevice)loc.id;
            r = g_cu.cuMemAdvise((CUdeviceptr)ureq.a0, (size_t)ureq.a1, (int)ureq.a2, dev);
        } else {
            r = CUDA_SUCCESS;
        }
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
    case NV_CU_MEMCPY_H2D:
    case NV_CU_MEMCPY_D2D:
    case NV_CU_MEMSET_D8:
    case NV_CU_MEMSET_D16:
    case NV_CU_MEMSET_D32: {
        CUresult r = exec_async_subcmd(sess, &hdr, req_buf, req_len, false, NULL);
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
        CUstream strm = (CUstream)(uintptr_t)mr.stream_id;
        if (async) {
            r = g_cu.cuMemcpyDtoHAsync(out + sizeof(struct nv_cuda_resp_hdr),
                                       (CUdeviceptr)mr.src, (size_t)mr.size, strm);
            if (r == CUDA_SUCCESS && !stream_is_capturing(strm)) {
                CUresult sr = g_cu.cuStreamSynchronize(strm);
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
    case NV_CU_MEMCPY_2D:
    case NV_CU_MEMCPY_2D_UNALIGNED: {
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
        cp.srcXInBytes = (size_t)m2.src_x_bytes;
        cp.srcY = (size_t)m2.src_y;
        cp.dstXInBytes = (size_t)m2.dst_x_bytes;
        cp.dstY = (size_t)m2.dst_y;
        cp.WidthInBytes = (size_t)m2.width_bytes;
        cp.Height = (size_t)m2.height;
        cp.srcPitch = (size_t)m2.src_pitch;
        cp.dstPitch = (size_t)m2.dst_pitch;
        size_t flat_sz = cp.WidthInBytes * cp.Height;
        bool async   = (hdr.flags & NV_CU_COPY_FLAG_ASYNC) != 0;
        bool cma_src = (hdr.flags & (NV_CU_COPY_FLAG_CMA_SRC | NV_CU_COPY_FLAG_CMA_HOST)) != 0;
        bool cma_dst = (hdr.flags & NV_CU_COPY_FLAG_CMA_DST) != 0;
        bool unaligned = (hdr.fn == NV_CU_MEMCPY_2D_UNALIGNED);

        if (m2.src_mem_type == 3 /* CU_MEMORYTYPE_ARRAY */) {
            cp.srcArray = (CUarray)(uintptr_t)m2.src_ptr;
        } else if (m2.src_mem_type == 2 || m2.src_mem_type == 4) {
            cp.srcDevice = (CUdeviceptr)m2.src_ptr;
        } else if (cma_src) {
            pthread_mutex_lock(&sess->mtx);
            cu_host_ent_t *e = sess_find_host_locked(sess, m2.src_ptr);
            cp.srcHost = (e && m2.src_off <= e->aligned_sz) ? ((const uint8_t *)e->va + m2.src_off) : NULL;
            pthread_mutex_unlock(&sess->mtx);
            if (!cp.srcHost) { finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0); return; }
        } else {
            if (req_len < sizeof(m2) + flat_sz) {
                finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
                return;
            }
            cp.srcHost = req_buf + sizeof(m2);
            cp.srcXInBytes = 0;
            cp.srcY = 0;
            cp.srcPitch = cp.WidthInBytes;
        }

        CUstream strm = (CUstream)(uintptr_t)m2.stream_id;
        if (m2.dst_mem_type == 3 /* CU_MEMORYTYPE_ARRAY */ ||
            m2.dst_mem_type == 2 || m2.dst_mem_type == 4) {
            if (m2.dst_mem_type == 3) cp.dstArray = (CUarray)(uintptr_t)m2.dst_ptr;
            else cp.dstDevice = (CUdeviceptr)m2.dst_ptr;
            CUresult r;
            if (async) {
                r = g_cu.cuMemcpy2DAsync(&cp, strm);
                if (r == CUDA_SUCCESS && m2.src_mem_type == 1 && !cma_src &&
                    flat_sz > NV_CUDA_BATCH_INLINE_H2D_MAX && !stream_is_capturing(strm)) {
                    r = g_cu.cuStreamSynchronize(strm);
                }
            } else if (unaligned && g_cu.cuMemcpy2DUnaligned) {
                r = g_cu.cuMemcpy2DUnaligned(&cp);
            } else {
                r = g_cu.cuMemcpy2D(&cp);
            }
            finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
            return;
        }
        if (cma_dst) {
            pthread_mutex_lock(&sess->mtx);
            cu_host_ent_t *e = sess_find_host_locked(sess, m2.dst_ptr);
            cp.dstHost = (e && m2.dst_off <= e->aligned_sz) ? ((uint8_t *)e->va + m2.dst_off) : NULL;
            pthread_mutex_unlock(&sess->mtx);
            if (!cp.dstHost) { finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0); return; }
            CUresult r = async ? g_cu.cuMemcpy2DAsync(&cp, strm)
                               : ((unaligned && g_cu.cuMemcpy2DUnaligned) ? g_cu.cuMemcpy2DUnaligned(&cp)
                                                                          : g_cu.cuMemcpy2D(&cp));
            finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
            return;
        }
        if (flat_sz > NV_CUDA_MAX_INLINE_COPY) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        size_t total_resp = sizeof(struct nv_cuda_resp_hdr) + flat_sz;
        uint8_t *out = (total_resp > NV_BRIDGE_CHAN_MAX_PAY) ? big_buf : pay_buf;
        cp.dstHost = out + sizeof(struct nv_cuda_resp_hdr);
        cp.dstXInBytes = 0;
        cp.dstY = 0;
        cp.dstPitch = cp.WidthInBytes;
        CUresult r = async ? g_cu.cuMemcpy2DAsync(&cp, strm)
                           : ((unaligned && g_cu.cuMemcpy2DUnaligned) ? g_cu.cuMemcpy2DUnaligned(&cp)
                                                                      : g_cu.cuMemcpy2D(&cp));
        if (r == CUDA_SUCCESS && async && !stream_is_capturing(strm)) {
            r = g_cu.cuStreamSynchronize(strm);
        }
        struct nv_cuda_resp_hdr rh = { r, r == CUDA_SUCCESS ? (uint32_t)flat_sz : 0U };
        memcpy(out, &rh, sizeof(rh));
        nv_vkd_chan_finish(ch, pay_buf, 0, out,
                           (r == CUDA_SUCCESS) ? (uint32_t)total_resp : (uint32_t)sizeof(rh),
                           NV_BRIDGE_FD_NONE);
        return;
    }
    case NV_CU_MEMCPY_3D: {
        if (req_len < sizeof(struct nv_cu_memcpy3d_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        if (!g_cu.cuMemcpy3D) {
            finish_u64(ch, pay_buf, CUDA_ERROR_NOT_SUPPORTED, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_memcpy3d_req m3;
        memcpy(&m3, req_buf, sizeof(m3));
        CUDA_MEMCPY3D_v2 cp;
        memset(&cp, 0, sizeof(cp));
        cp.srcMemoryType = (int)m3.src_mem_type;
        cp.dstMemoryType = (int)m3.dst_mem_type;
        cp.srcXInBytes = (size_t)m3.src_x_bytes;
        cp.srcY = (size_t)m3.src_y;
        cp.srcZ = (size_t)m3.src_z;
        cp.srcLOD = (size_t)m3.src_lod;
        cp.dstXInBytes = (size_t)m3.dst_x_bytes;
        cp.dstY = (size_t)m3.dst_y;
        cp.dstZ = (size_t)m3.dst_z;
        cp.dstLOD = (size_t)m3.dst_lod;
        cp.srcPitch = (size_t)m3.src_pitch;
        cp.srcHeight = (size_t)m3.src_height;
        cp.dstPitch = (size_t)m3.dst_pitch;
        cp.dstHeight = (size_t)m3.dst_height;
        cp.WidthInBytes = (size_t)m3.width_bytes;
        cp.Height = (size_t)m3.height;
        cp.Depth = (size_t)m3.depth;
        size_t flat_sz = cp.WidthInBytes * cp.Height * cp.Depth;
        bool async   = (hdr.flags & NV_CU_COPY_FLAG_ASYNC) != 0;
        bool cma_src = (hdr.flags & NV_CU_COPY_FLAG_CMA_SRC) != 0;
        bool cma_dst = (hdr.flags & NV_CU_COPY_FLAG_CMA_DST) != 0;

        if (m3.src_mem_type == 3) {
            cp.srcArray = (CUarray)(uintptr_t)m3.src_ptr;
        } else if (m3.src_mem_type == 2 || m3.src_mem_type == 4) {
            cp.srcDevice = (CUdeviceptr)m3.src_ptr;
        } else if (cma_src) {
            pthread_mutex_lock(&sess->mtx);
            cu_host_ent_t *e = sess_find_host_locked(sess, m3.src_ptr);
            cp.srcHost = (e && m3.src_off <= e->aligned_sz) ? ((const uint8_t *)e->va + m3.src_off) : NULL;
            pthread_mutex_unlock(&sess->mtx);
            if (!cp.srcHost) { finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0); return; }
        } else {
            if (req_len < sizeof(m3) + flat_sz) {
                finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
                return;
            }
            cp.srcHost = req_buf + sizeof(m3);
            cp.srcXInBytes = 0;
            cp.srcY = 0;
            cp.srcZ = 0;
            cp.srcPitch = cp.WidthInBytes;
            cp.srcHeight = cp.Height;
        }

        CUstream strm = (CUstream)(uintptr_t)m3.stream_id;
        if (m3.dst_mem_type == 3 || m3.dst_mem_type == 2 || m3.dst_mem_type == 4) {
            if (m3.dst_mem_type == 3) cp.dstArray = (CUarray)(uintptr_t)m3.dst_ptr;
            else cp.dstDevice = (CUdeviceptr)m3.dst_ptr;
            CUresult r = (async && g_cu.cuMemcpy3DAsync) ? g_cu.cuMemcpy3DAsync(&cp, strm)
                                                         : g_cu.cuMemcpy3D(&cp);
            if (r == CUDA_SUCCESS && async && m3.src_mem_type == 1 && !cma_src &&
                flat_sz > NV_CUDA_BATCH_INLINE_H2D_MAX && !stream_is_capturing(strm)) {
                r = g_cu.cuStreamSynchronize(strm);
            }
            finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
            return;
        }
        if (cma_dst) {
            pthread_mutex_lock(&sess->mtx);
            cu_host_ent_t *e = sess_find_host_locked(sess, m3.dst_ptr);
            cp.dstHost = (e && m3.dst_off <= e->aligned_sz) ? ((uint8_t *)e->va + m3.dst_off) : NULL;
            pthread_mutex_unlock(&sess->mtx);
            if (!cp.dstHost) { finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0); return; }
            CUresult r = (async && g_cu.cuMemcpy3DAsync) ? g_cu.cuMemcpy3DAsync(&cp, strm)
                                                         : g_cu.cuMemcpy3D(&cp);
            finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
            return;
        }
        if (flat_sz > NV_CUDA_MAX_INLINE_COPY) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        size_t total_resp = sizeof(struct nv_cuda_resp_hdr) + flat_sz;
        uint8_t *out = (total_resp > NV_BRIDGE_CHAN_MAX_PAY) ? big_buf : pay_buf;
        cp.dstHost = out + sizeof(struct nv_cuda_resp_hdr);
        cp.dstXInBytes = 0;
        cp.dstY = 0;
        cp.dstZ = 0;
        cp.dstPitch = cp.WidthInBytes;
        cp.dstHeight = cp.Height;
        CUresult r = (async && g_cu.cuMemcpy3DAsync) ? g_cu.cuMemcpy3DAsync(&cp, strm)
                                                     : g_cu.cuMemcpy3D(&cp);
        if (r == CUDA_SUCCESS && async && !stream_is_capturing(strm)) {
            r = g_cu.cuStreamSynchronize(strm);
        }
        struct nv_cuda_resp_hdr rh = { r, r == CUDA_SUCCESS ? (uint32_t)flat_sz : 0U };
        memcpy(out, &rh, sizeof(rh));
        nv_vkd_chan_finish(ch, pay_buf, 0, out,
                           (r == CUDA_SUCCESS) ? (uint32_t)total_resp : (uint32_t)sizeof(rh),
                           NV_BRIDGE_FD_NONE);
        return;
    }

    /* --- CUDA Arrays, Mipmapped Arrays & Bindless Texture Objects --- */
    case NV_CU_ARRAY_CREATE: {
        if (req_len < sizeof(struct nv_cu_array_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_array_req ar;
        memcpy(&ar, req_buf, sizeof(ar));
        CUDA_ARRAY_DESCRIPTOR_v2 desc = {
            .Width = (size_t)ar.width,
            .Height = (size_t)ar.height,
            .Format = ar.format,
            .NumChannels = ar.num_channels,
        };
        CUarray arr = NULL;
        CUresult r = g_cu.cuArrayCreate ? g_cu.cuArrayCreate(&arr, &desc) : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, (uint64_t)(uintptr_t)arr, 0, 0, 0);
        return;
    }
    case NV_CU_ARRAY_GET_DESC: {
        CUDA_ARRAY_DESCRIPTOR_v2 desc;
        memset(&desc, 0, sizeof(desc));
        CUresult r = g_cu.cuArrayGetDescriptor
                         ? g_cu.cuArrayGetDescriptor(&desc, (CUarray)(uintptr_t)ureq.a0)
                         : CUDA_ERROR_NOT_SUPPORTED;
        struct nv_cu_array_resp resp;
        memset(&resp, 0, sizeof(resp));
        resp.hdr.cu_result = r;
        resp.width = (uint64_t)desc.Width;
        resp.height = (uint64_t)desc.Height;
        resp.format = desc.Format;
        resp.num_channels = desc.NumChannels;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }
    case NV_CU_ARRAY3D_CREATE: {
        if (req_len < sizeof(struct nv_cu_array_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_array_req ar;
        memcpy(&ar, req_buf, sizeof(ar));
        CUDA_ARRAY3D_DESCRIPTOR_v2 desc = {
            .Width = (size_t)ar.width,
            .Height = (size_t)ar.height,
            .Depth = (size_t)ar.depth,
            .Format = ar.format,
            .NumChannels = ar.num_channels,
            .Flags = ar.array_flags,
        };
        CUarray arr = NULL;
        CUresult r = g_cu.cuArray3DCreate ? g_cu.cuArray3DCreate(&arr, &desc) : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, (uint64_t)(uintptr_t)arr, 0, 0, 0);
        return;
    }
    case NV_CU_ARRAY3D_GET_DESC: {
        CUDA_ARRAY3D_DESCRIPTOR_v2 desc;
        memset(&desc, 0, sizeof(desc));
        CUresult r = g_cu.cuArray3DGetDescriptor
                         ? g_cu.cuArray3DGetDescriptor(&desc, (CUarray)(uintptr_t)ureq.a0)
                         : CUDA_ERROR_NOT_SUPPORTED;
        struct nv_cu_array_resp resp;
        memset(&resp, 0, sizeof(resp));
        resp.hdr.cu_result = r;
        resp.width = (uint64_t)desc.Width;
        resp.height = (uint64_t)desc.Height;
        resp.depth = (uint64_t)desc.Depth;
        resp.format = desc.Format;
        resp.num_channels = desc.NumChannels;
        resp.array_flags = desc.Flags;
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }
    case NV_CU_ARRAY_DESTROY: {
        CUresult r = g_cu.cuArrayDestroy ? g_cu.cuArrayDestroy((CUarray)(uintptr_t)ureq.a0)
                                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_MIPMAPPED_ARRAY_CREATE: {
        if (req_len < sizeof(struct nv_cu_array_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_array_req ar;
        memcpy(&ar, req_buf, sizeof(ar));
        CUDA_ARRAY3D_DESCRIPTOR_v2 desc = {
            .Width = (size_t)ar.width,
            .Height = (size_t)ar.height,
            .Depth = (size_t)ar.depth,
            .Format = ar.format,
            .NumChannels = ar.num_channels,
            .Flags = ar.array_flags,
        };
        CUmipmappedArray mm = NULL;
        CUresult r = g_cu.cuMipmappedArrayCreate
                         ? g_cu.cuMipmappedArrayCreate(&mm, &desc, ar.num_mipmap_levels)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, (uint64_t)(uintptr_t)mm, 0, 0, 0);
        return;
    }
    case NV_CU_MIPMAPPED_ARRAY_GET_LEVEL: {
        CUarray lvl = NULL;
        CUresult r = g_cu.cuMipmappedArrayGetLevel
                         ? g_cu.cuMipmappedArrayGetLevel(&lvl, (CUmipmappedArray)(uintptr_t)ureq.a0,
                                                         (unsigned int)ureq.a1)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, (uint64_t)(uintptr_t)lvl, 0, 0, 0);
        return;
    }
    case NV_CU_MIPMAPPED_ARRAY_DESTROY: {
        CUresult r = g_cu.cuMipmappedArrayDestroy
                         ? g_cu.cuMipmappedArrayDestroy((CUmipmappedArray)(uintptr_t)ureq.a0)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_TEX_OBJECT_CREATE: {
        if (req_len < sizeof(struct nv_cu_tex_create_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_tex_create_req tr;
        memcpy(&tr, req_buf, sizeof(tr));
        CUDA_RESOURCE_DESC rd;
        CUDA_TEXTURE_DESC td;
        CUDA_RESOURCE_VIEW_DESC vd;
        wire_to_res_desc(&tr.res, &rd);
        wire_to_tex_desc(&tr.tex, &td);
        wire_to_view_desc(&tr.view, &vd);
        CUtexObject tex = 0;
        CUresult r = g_cu.cuTexObjectCreate
                         ? g_cu.cuTexObjectCreate(&tex, &rd, &td, tr.view.has_view ? &vd : NULL)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, tex, 0, 0, 0);
        return;
    }
    case NV_CU_TEX_OBJECT_DESTROY: {
        CUresult r = g_cu.cuTexObjectDestroy
                         ? g_cu.cuTexObjectDestroy((CUtexObject)ureq.a0)
                         : CUDA_ERROR_NOT_SUPPORTED;
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_TEX_OBJECT_GET_RES_DESC: {
        CUDA_RESOURCE_DESC rd;
        memset(&rd, 0, sizeof(rd));
        CUresult r = g_cu.cuTexObjectGetResourceDesc
                         ? g_cu.cuTexObjectGetResourceDesc(&rd, (CUtexObject)ureq.a0)
                         : CUDA_ERROR_NOT_SUPPORTED;
        struct nv_cu_tex_query_resp resp;
        memset(&resp, 0, sizeof(resp));
        resp.hdr.cu_result = r;
        if (r == CUDA_SUCCESS) res_desc_to_wire(&rd, &resp.res);
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }
    case NV_CU_TEX_OBJECT_GET_TEX_DESC: {
        CUDA_TEXTURE_DESC td;
        memset(&td, 0, sizeof(td));
        CUresult r = g_cu.cuTexObjectGetTextureDesc
                         ? g_cu.cuTexObjectGetTextureDesc(&td, (CUtexObject)ureq.a0)
                         : CUDA_ERROR_NOT_SUPPORTED;
        struct nv_cu_tex_query_resp resp;
        memset(&resp, 0, sizeof(resp));
        resp.hdr.cu_result = r;
        if (r == CUDA_SUCCESS) tex_desc_to_wire(&td, &resp.tex);
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }
    case NV_CU_TEX_OBJECT_GET_VIEW_DESC: {
        CUDA_RESOURCE_VIEW_DESC vd;
        memset(&vd, 0, sizeof(vd));
        CUresult r = g_cu.cuTexObjectGetResourceViewDesc
                         ? g_cu.cuTexObjectGetResourceViewDesc(&vd, (CUtexObject)ureq.a0)
                         : CUDA_ERROR_NOT_SUPPORTED;
        struct nv_cu_tex_query_resp resp;
        memset(&resp, 0, sizeof(resp));
        resp.hdr.cu_result = r;
        if (r == CUDA_SUCCESS) view_desc_to_wire(&vd, &resp.view);
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }

    /* --- Chunked >16 MiB Blob Staging (up to 256 MiB) --- */
    case NV_CU_STAGE_BLOB: {
        if (req_len < sizeof(struct nv_cu_stage_blob_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_stage_blob_req sr;
        memcpy(&sr, req_buf, sizeof(sr));
        if (sr.action == NV_STAGE_BLOB_BEGIN) {
            if (sr.total_size == 0 || sr.total_size > NV_CUDA_MAX_STAGE_BLOB_SIZE) {
                finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
                return;
            }
            uint8_t *buf = (uint8_t *)calloc(1, (size_t)sr.total_size + 4096U);
            if (!buf) {
                finish_u64(ch, pay_buf, CUDA_ERROR_OUT_OF_MEMORY, 0, 0, 0, 0);
                return;
            }
            uint64_t bid = 0;
            pthread_mutex_lock(&g_blob_mtx);
            for (int i = 0; i < CU_MAX_STAGED_BLOBS; i++) {
                if (!g_staged_blobs[i].in_use) {
                    bid = g_next_blob_id++;
                    if (bid == 0) bid = g_next_blob_id++;
                    g_staged_blobs[i].in_use = true;
                    g_staged_blobs[i].blob_id = bid;
                    g_staged_blobs[i].session_id = session_id;
                    g_staged_blobs[i].data = buf;
                    g_staged_blobs[i].total_size = (size_t)sr.total_size;
                    g_staged_blobs[i].busy_writers = 0;
                    break;
                }
            }
            pthread_mutex_unlock(&g_blob_mtx);
            if (!bid) {
                free(buf);
                finish_u64(ch, pay_buf, CUDA_ERROR_OUT_OF_MEMORY, 0, 0, 0, 0);
                return;
            }
            finish_u64(ch, pay_buf, CUDA_SUCCESS, bid, 0, 0, 0);
            return;
        }
        if (sr.action == NV_STAGE_BLOB_WRITE) {
            if (sr.blob_id == 0 || sr.chunk_len > NV_CUDA_STAGE_BLOB_CHUNK_MAX ||
                req_len < sizeof(sr) + sr.chunk_len) {
                finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
                return;
            }
            uint8_t *dst = NULL;
            cu_staged_blob_t *ent = NULL;
            pthread_mutex_lock(&g_blob_mtx);
            for (int i = 0; i < CU_MAX_STAGED_BLOBS; i++) {
                if (g_staged_blobs[i].in_use && g_staged_blobs[i].blob_id == sr.blob_id) {
                    if (sr.offset <= g_staged_blobs[i].total_size &&
                        sr.chunk_len <= g_staged_blobs[i].total_size - (size_t)sr.offset) {
                        ent = &g_staged_blobs[i];
                        ent->busy_writers++;
                        dst = ent->data + (size_t)sr.offset;
                    }
                    break;
                }
            }
            pthread_mutex_unlock(&g_blob_mtx);
            if (!ent || !dst) {
                finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
                return;
            }
            if (sr.chunk_len > 0) {
                memcpy(dst, req_buf + sizeof(sr), sr.chunk_len);
            }
            pthread_mutex_lock(&g_blob_mtx);
            ent->busy_writers--;
            pthread_mutex_unlock(&g_blob_mtx);
            finish_u64(ch, pay_buf, CUDA_SUCCESS, sr.chunk_len, 0, 0, 0);
            return;
        }
        if (sr.action == NV_STAGE_BLOB_FREE) {
            uint8_t *data = NULL;
            size_t sz = 0;
            if (!cuda_vkd_take_staged_blob(sr.blob_id, &data, &sz)) {
                finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
                return;
            }
            free(data);
            finish_u64(ch, pay_buf, CUDA_SUCCESS, 0, 0, 0, 0);
            return;
        }
        finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
        return;
    }

    /* --- Modules, PTX JIT, Functions, Occupancy & Linker --- */
    case NV_CU_MODULE_LOAD_DATA: {
        if (req_len < sizeof(struct nv_cu_mod_load_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_mod_load_req ml;
        memcpy(&ml, req_buf, sizeof(ml));
        uint8_t *img = NULL;
        if (hdr.flags & NV_CU_MOD_FLAG_STAGED_BLOB) {
            if (req_len < sizeof(ml) + sizeof(uint64_t) || ml.image_size == 0) {
                finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
                return;
            }
            uint64_t blob_id = 0;
            memcpy(&blob_id, req_buf + sizeof(ml), sizeof(blob_id));
            size_t staged_sz = 0;
            if (!cuda_vkd_take_staged_blob(blob_id, &img, &staged_sz) ||
                staged_sz != (size_t)ml.image_size) {
                free(img);
                finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
                return;
            }
            img[staged_sz] = 0;
        } else {
            if (req_len < sizeof(ml) + ml.image_size || ml.image_size == 0) {
                finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
                return;
            }
            img = (uint8_t *)malloc((size_t)ml.image_size + 1);
            if (!img) {
                finish_u64(ch, pay_buf, CUDA_ERROR_OUT_OF_MEMORY, 0, 0, 0, 0);
                return;
            }
            memcpy(img, req_buf + sizeof(ml), (size_t)ml.image_size);
            img[ml.image_size] = 0;
        }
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
        CUresult r;
        if (g_cu.cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags) {
            r = g_cu.cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                    &num_blocks, (CUfunction)(uintptr_t)ureq.a0,
                    (int)ureq.a1, (size_t)ureq.a2, (unsigned int)ureq.a3);
        } else if (g_cu.cuOccupancyMaxActiveBlocksPerMultiprocessor && ureq.a3 == 0) {
            r = g_cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                    &num_blocks, (CUfunction)(uintptr_t)ureq.a0,
                    (int)ureq.a1, (size_t)ureq.a2);
        } else {
            r = CUDA_ERROR_NOT_SUPPORTED;
        }
        finish_u64(ch, pay_buf, r, (uint64_t)(int64_t)num_blocks, 0, 0, 0);
        return;
    }
    case NV_CU_OCCUPANCY_POTENTIAL_SIZE: {
        int min_grid = 0, block_sz = 0;
        CUresult r;
        if (g_cu.cuOccupancyMaxPotentialBlockSizeWithFlags) {
            r = g_cu.cuOccupancyMaxPotentialBlockSizeWithFlags(
                    &min_grid, &block_sz, (CUfunction)(uintptr_t)ureq.a0,
                    NULL, (size_t)ureq.a1, (int)ureq.a2, (unsigned int)ureq.a3);
        } else if (g_cu.cuOccupancyMaxPotentialBlockSize) {
            r = g_cu.cuOccupancyMaxPotentialBlockSize(
                    &min_grid, &block_sz, (CUfunction)(uintptr_t)ureq.a0,
                    NULL, (size_t)ureq.a1, (int)ureq.a2);
        } else {
            r = CUDA_ERROR_NOT_SUPPORTED;
        }
        finish_u64(ch, pay_buf, r, (uint64_t)(int64_t)min_grid, (uint64_t)(int64_t)block_sz, 0, 0);
        return;
    }
    case NV_CU_OCCUPANCY_POTENTIAL_TABLE: {
        if (req_len < sizeof(struct nv_cu_occ_table_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        if (!g_cu.cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags) {
            finish_u64(ch, pay_buf, CUDA_ERROR_NOT_SUPPORTED, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_occ_table_req ot;
        memcpy(&ot, req_buf, sizeof(ot));
        if (ot.num_candidates == 0 || ot.num_candidates > NV_CUDA_OCC_MAX_CANDIDATES) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        int num_sms = 1;
        if (g_cu.cuDeviceGetAttribute) {
            int sm_val = 0;
            if (g_cu.cuDeviceGetAttribute(&sm_val, 16 /* MULTIPROCESSOR_COUNT */, 0) == CUDA_SUCCESS && sm_val > 0)
                num_sms = sm_val;
        }
        int best_threads = -1;
        int best_block = 0;
        int best_blocks_per_sm = 0;
        CUfunction fn = (CUfunction)(uintptr_t)ot.func_id;
        /* Evaluate from largest candidate downward so equal active-warp ties favor larger blockSize */
        for (int idx = (int)ot.num_candidates - 1; idx >= 0; idx--) {
            int bsz = ot.block_sizes[idx];
            if (bsz <= 0) continue;
            int nblk = 0;
            CUresult r = g_cu.cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                             &nblk, fn, bsz, (size_t)ot.dyn_smem[idx], ot.occ_flags);
            if (r != CUDA_SUCCESS) {
                finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
                return;
            }
            int active_threads = nblk * bsz;
            if (active_threads > best_threads) {
                best_threads = active_threads;
                best_block = bsz;
                best_blocks_per_sm = nblk;
            }
        }
        int min_grid = best_blocks_per_sm * num_sms;
        finish_u64(ch, pay_buf, CUDA_SUCCESS,
                   (uint64_t)(int64_t)min_grid, (uint64_t)(int64_t)best_block, 0, 0);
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
        uint8_t *tmp = NULL;
        if (hdr.flags & NV_CU_MOD_FLAG_STAGED_BLOB) {
            if (req_len < sizeof(lr) + sizeof(uint64_t) || lr.data_size == 0) {
                finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
                return;
            }
            uint64_t blob_id = 0;
            memcpy(&blob_id, req_buf + sizeof(lr), sizeof(blob_id));
            size_t staged_sz = 0;
            if (!cuda_vkd_take_staged_blob(blob_id, &tmp, &staged_sz) ||
                staged_sz != (size_t)lr.data_size) {
                free(tmp);
                finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
                return;
            }
            tmp[staged_sz] = 0;
        } else {
            if (req_len < sizeof(lr) + lr.data_size) {
                finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
                return;
            }
            tmp = (uint8_t *)malloc((size_t)lr.data_size + 1U);
            if (!tmp) { finish_u64(ch, pay_buf, CUDA_ERROR_OUT_OF_MEMORY, 0, 0, 0, 0); return; }
            memcpy(tmp, req_buf + sizeof(lr), lr.data_size);
            tmp[lr.data_size] = 0;
        }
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
    case NV_CU_LAUNCH_COOP_KERNEL:
    case NV_CU_LAUNCH_KERNEL_EX: {
        CUresult r = exec_launch_one(sess, hdr.fn, req_buf, req_len);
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
        nv_vkd_cu_events_refresh();
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_STREAM_QUERY: {
        CUresult r = g_cu.cuStreamQuery((CUstream)(uintptr_t)ureq.a0);
        if (r == CUDA_SUCCESS) nv_vkd_cu_events_refresh();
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
        uint32_t sem_slot = UINT32_MAX;
        if (r == CUDA_SUCCESS && ev) {
            sem_slot = nv_vkd_cu_event_slot_alloc(session_id, ev);
        }
        finish_u64(ch, pay_buf, r, (uint64_t)(uintptr_t)ev, sem_slot, 0, 0);
        return;
    }
    case NV_CU_EVENT_DESTROY: {
        CUevent ev = (CUevent)(uintptr_t)ureq.a0;
        nv_vkd_cu_event_slot_free(ev);
        pthread_mutex_lock(&g_cu_ev_mtx);
        CUresult r = g_cu.cuEventDestroy(ev);
        pthread_mutex_unlock(&g_cu_ev_mtx);
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_EVENT_RECORD: {
        bool armed = false;
        CUresult r = exec_async_subcmd(sess, &hdr, req_buf, req_len, false, &armed);
        if (armed) nv_vkd_cu_events_refresh();
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_EVENT_SYNC: {
        CUresult r = g_cu.cuEventSynchronize((CUevent)(uintptr_t)ureq.a0);
        nv_vkd_cu_events_refresh();
        finish_u64(ch, pay_buf, r, 0, 0, 0, 0);
        return;
    }
    case NV_CU_EVENT_QUERY: {
        CUevent ev = (CUevent)(uintptr_t)ureq.a0;
        pthread_mutex_lock(&g_cu_ev_mtx);
        CUresult r = g_cu.cuEventQuery(ev);
        pthread_mutex_unlock(&g_cu_ev_mtx);
        if (r != CUDA_ERROR_NOT_READY && ureq.a2 > 0 && ureq.a1 < NV_BRIDGE_SEM_MAX) {
            nv_vkd_cu_event_slot_complete((uint32_t)ureq.a1, ev, ureq.a2, r);
        }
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

    /* --- Pro / Creative & Hardware Media Discovery / RPC Bridge --- */
    case NV_CUDA_OP_PRO_CAPS: {
        pthread_mutex_lock(&g_pro_mtx);
        pro_probe_locked();
        struct nv_cu_pro_caps_resp resp;
        memset(&resp, 0, sizeof(resp));
        resp.hdr.cu_result = CUDA_SUCCESS;
        resp.flags = g_pro.flags;
        resp.optix_max_abi = g_pro.optix_max_abi;
        resp.nvenc_max_version = g_pro.nvenc_max_version;
        resp.cuvid_codec_mask = g_pro.cuvid_codec_mask;
        resp.cuvid_max_width = g_pro.cuvid_max_width;
        resp.cuvid_max_height = g_pro.cuvid_max_height;
        int drv_ver = 0;
        if (g_cu.cuDriverGetVersion && g_cu.cuDriverGetVersion(&drv_ver) == CUDA_SUCCESS)
            resp.driver_version = (uint32_t)drv_ver;
        memcpy(resp.rtcore_soname, g_pro.rtcore_soname, sizeof(resp.rtcore_soname));
        if (ureq.a0 != 0) {
            if (g_pro.optixQueryFunctionTable) {
                uint8_t dummy_tbl[2048];
                size_t probe_sz = (ureq.a1 > 0 && ureq.a1 <= sizeof(dummy_tbl)) ? (size_t)ureq.a1 : 0;
                resp.optix_probe_res =
                    g_pro.optixQueryFunctionTable((int)ureq.a0, 0, NULL, NULL, dummy_tbl, probe_sz);
            } else {
                resp.optix_probe_res = 7802; /* OPTIX_ERROR_LIBRARY_NOT_FOUND */
            }
        }
        pthread_mutex_unlock(&g_pro_mtx);
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }
    case NV_CUDA_OP_NVENC_VERSION: {
        pthread_mutex_lock(&g_pro_mtx);
        pro_probe_locked();
        uint32_t ver = 0;
        CUresult r = CUDA_ERROR_NOT_SUPPORTED;
        int nvenc_st = 1; /* NV_ENC_ERR_NO_ENCODE_DEVICE */
        if (g_pro.NvEncodeAPIGetMaxSupportedVersion) {
            nvenc_st = g_pro.NvEncodeAPIGetMaxSupportedVersion(&ver);
            r = (nvenc_st == 0) ? CUDA_SUCCESS : CUDA_ERROR_NOT_SUPPORTED;
        }
        pthread_mutex_unlock(&g_pro_mtx);
        finish_u64(ch, pay_buf, r, ver, (uint64_t)(uint32_t)nvenc_st, 0, 0);
        return;
    }
    case NV_CUDA_OP_CUVID_GET_CAPS: {
        if (req_len < sizeof(struct nv_cu_cuvid_caps_req)) {
            finish_u64(ch, pay_buf, CUDA_ERROR_INVALID_VALUE, 0, 0, 0, 0);
            return;
        }
        struct nv_cu_cuvid_caps_req cr;
        memcpy(&cr, req_buf, sizeof(cr));
        struct nv_cu_cuvid_caps_resp resp;
        memset(&resp, 0, sizeof(resp));
        resp.caps = cr.caps;
        pthread_mutex_lock(&g_pro_mtx);
        pro_probe_locked();
        if (g_pro.cuvidGetDecoderCaps) {
            /* Ensure a CUDA context is bound if caller passed ctx_id == 0 so cuvidGetDecoderCaps succeeds */
            bool temp_pushed = false;
            if (!cr.hdr.ctx_id &&
                g_cu.cuDeviceGet && g_cu.cuDevicePrimaryCtxRetain && g_cu.cuCtxSetCurrent) {
                CUdevice d0 = 0;
                CUcontext pctx = NULL;
                if (g_cu.cuDeviceGet(&d0, 0) == CUDA_SUCCESS &&
                    g_cu.cuDevicePrimaryCtxRetain(&pctx, d0) == CUDA_SUCCESS && pctx) {
                    (void)g_cu.cuCtxSetCurrent(pctx);
                    temp_pushed = true;
                }
            }
            struct cuvid_caps_full_guest full;
            memset(&full, 0, sizeof(full));
            full.eCodecType = cr.caps.eCodecType;
            full.eChromaFormat = cr.caps.eChromaFormat;
            full.nBitDepthMinus8 = cr.caps.nBitDepthMinus8;
            resp.hdr.cu_result = g_pro.cuvidGetDecoderCaps(&full);
            if (resp.hdr.cu_result == CUDA_SUCCESS) {
                resp.caps.bIsSupported = full.bIsSupported;
                resp.caps.nOutputFormatMask = (uint8_t)(full.nOutputFormatMask & 0xFFU);
                resp.caps.nMaxWidth = full.nMaxWidth;
                resp.caps.nMaxHeight = full.nMaxHeight;
                resp.caps.nMaxMBCount = full.nMaxMBCount;
                resp.caps.nMinWidth = full.nMinWidth;
                resp.caps.nMinHeight = full.nMinHeight;
            }
            if (temp_pushed && g_cu.cuDevicePrimaryCtxRelease) {
                (void)g_cu.cuCtxSetCurrent(NULL);
                (void)g_cu.cuDevicePrimaryCtxRelease(0);
            }
        } else {
            resp.caps.bIsSupported = 0;
            resp.hdr.cu_result = CUDA_ERROR_NOT_SUPPORTED;
        }
        pthread_mutex_unlock(&g_pro_mtx);
        nv_vkd_chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
        return;
    }
    case NV_CUDA_OP_OPTIX_QUERY: {
        pthread_mutex_lock(&g_pro_mtx);
        pro_probe_locked();
        int optix_rc = 7802; /* OPTIX_ERROR_LIBRARY_NOT_FOUND */
        if (g_pro.optixQueryFunctionTable) {
            size_t tbl_sz = (size_t)ureq.a1;
            void *tmp_tbl = (tbl_sz > 0 && tbl_sz <= 65536U) ? calloc(1, tbl_sz) : NULL;
            optix_rc = g_pro.optixQueryFunctionTable((int)ureq.a0, 0, NULL, NULL,
                                                     tmp_tbl, tmp_tbl ? tbl_sz : 0);
            free(tmp_tbl);
        }
        uint32_t flags = g_pro.flags;
        uint32_t max_abi = g_pro.optix_max_abi;
        pthread_mutex_unlock(&g_pro_mtx);
        finish_u64(ch, pay_buf, (optix_rc == 0) ? CUDA_SUCCESS : CUDA_ERROR_NOT_SUPPORTED,
                   (uint64_t)(uint32_t)optix_rc, flags, max_abi, 0);
        return;
    }
    case NV_CUDA_OP_OPTIX_CALL:
        optix_vkd_handle_call(session_id, ch, pay_buf, big_buf, req_buf, req_len);
        return;

    case NV_CUDA_OP_VIDEO_ENC_OPEN:
    case NV_CUDA_OP_VIDEO_ENC_FRAME:
    case NV_CUDA_OP_VIDEO_ENC_CLOSE:
    case NV_CUDA_OP_VIDEO_DEC_OPEN:
    case NV_CUDA_OP_VIDEO_DEC_PACKET:
    case NV_CUDA_OP_VIDEO_DEC_PULL:
    case NV_CUDA_OP_VIDEO_DEC_CLOSE:
        video_vkd_dispatch(session_id, ch, pay_buf, big_buf, req_buf, req_len);
        return;

    default:
        finish_u64(ch, pay_buf, CUDA_ERROR_NOT_SUPPORTED, 0, 0, 0, 0);
        return;
    }
}
