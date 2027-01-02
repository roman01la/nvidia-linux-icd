/*
 * nv_cuda_proto.h — Shared binary wire protocol for universal macOS libcuda.dylib
 * and Wine nvcuda.dll -> nv-vm guest nvidia-vkd (real NVIDIA 620.85.02 libcuda.so.1).
 *
 * Carried over NV_BRIDGE_OP_CUDA_CALL using either the 16-channel direct shared-memory
 * bridge (g_ctrl_shm, 2 MiB/channel + 24 MiB big_buf) or the AF_UNIX socket (for
 * SCM_RIGHTS NV_BRIDGE_FD_RAM zero-copy CMA slabs).
 */
#ifndef NV_CUDA_PROTO_H
#define NV_CUDA_PROTO_H

#include <stdint.h>

#define NV_CUDA_PROTO_VER   1U
#define NV_CUDA_MAX_PARAMS  64U
#define NV_CUDA_MAX_INLINE_COPY (16U * 1024U * 1024U)

enum nv_cuda_fn {
    /* Driver & Device */
    NV_CU_INIT                      = 1,
    NV_CU_DRIVER_GET_VERSION        = 2,
    NV_CU_DEVICE_GET_COUNT          = 3,
    NV_CU_DEVICE_GET                = 4,
    NV_CU_DEVICE_GET_NAME           = 5,
    NV_CU_DEVICE_GET_UUID           = 6,
    NV_CU_DEVICE_TOTAL_MEM          = 7,
    NV_CU_DEVICE_GET_ATTRIBUTE      = 8,
    NV_CU_DEVICE_GET_PCI_BUS_ID     = 9,
    NV_CU_DEVICE_GET_BY_PCI_BUS_ID  = 10,
    NV_CU_DEVICE_CAN_ACCESS_PEER    = 11,

    /* Context & Primary Context */
    NV_CU_CTX_CREATE                = 20,
    NV_CU_CTX_DESTROY               = 21,
    NV_CU_CTX_SYNC                  = 22,
    NV_CU_CTX_GET_API_VERSION       = 23,
    NV_CU_CTX_GET_LIMIT             = 24,
    NV_CU_CTX_SET_LIMIT             = 25,
    NV_CU_CTX_GET_CACHE_CONFIG      = 26,
    NV_CU_CTX_SET_CACHE_CONFIG      = 27,
    NV_CU_CTX_GET_FLAGS             = 28,
    NV_CU_PRIMARY_CTX_RETAIN        = 29,
    NV_CU_PRIMARY_CTX_RELEASE       = 30,
    NV_CU_PRIMARY_CTX_RESET         = 31,
    NV_CU_PRIMARY_CTX_GET_STATE     = 32,
    NV_CU_PRIMARY_CTX_SET_FLAGS     = 33,

    /* Device Memory & Pointers */
    NV_CU_MEM_ALLOC                 = 40,
    NV_CU_MEM_ALLOC_PITCH           = 41,
    NV_CU_MEM_FREE                  = 42,
    NV_CU_MEM_GET_INFO              = 43,
    NV_CU_MEM_GET_ADDR_RANGE        = 44,
    NV_CU_POINTER_GET_ATTRIBUTE     = 45,
    NV_CU_MEM_ALLOC_MANAGED         = 46,
    NV_CU_MEM_PREFETCH_ASYNC        = 47,
    NV_CU_MEM_ADVISE                = 48,

    /* Zero-Copy CMA Host Memory */
    NV_CU_MEM_HOST_ALLOC            = 50,
    NV_CU_MEM_HOST_FREE             = 51,
    NV_CU_MEM_HOST_GET_DEV_PTR      = 52,
    NV_CU_MEM_HOST_GET_FLAGS        = 53,

    /* Transfers & Memsets */
    NV_CU_MEMCPY_H2D                = 60,
    NV_CU_MEMCPY_D2H                = 61,
    NV_CU_MEMCPY_D2D                = 62,
    NV_CU_MEMCPY_2D                 = 63,
    NV_CU_MEMSET_D8                 = 64,
    NV_CU_MEMSET_D16                = 65,
    NV_CU_MEMSET_D32                = 66,

    /* Modules, PTX JIT, Linker & Functions */
    NV_CU_MODULE_LOAD_DATA          = 70,
    NV_CU_MODULE_UNLOAD             = 71,
    NV_CU_MODULE_GET_FUNCTION       = 72,
    NV_CU_MODULE_GET_GLOBAL         = 73,
    NV_CU_FUNC_GET_ATTRIBUTE        = 74,
    NV_CU_FUNC_SET_ATTRIBUTE        = 75,
    NV_CU_FUNC_SET_CACHE_CONFIG     = 76,
    NV_CU_OCCUPANCY_MAX_BLOCKS      = 77,
    NV_CU_OCCUPANCY_POTENTIAL_SIZE  = 78,
    NV_CU_LINK_CREATE               = 79,
    NV_CU_LINK_ADD_DATA             = 80,
    NV_CU_LINK_COMPLETE             = 81,
    NV_CU_LINK_DESTROY              = 82,

    /* Launches */
    NV_CU_LAUNCH_KERNEL             = 90,
    NV_CU_LAUNCH_COOP_KERNEL        = 91,

    /* Streams & Events */
    NV_CU_STREAM_CREATE             = 100,
    NV_CU_STREAM_CREATE_PRIO        = 101,
    NV_CU_STREAM_DESTROY            = 102,
    NV_CU_STREAM_SYNC               = 103,
    NV_CU_STREAM_QUERY              = 104,
    NV_CU_STREAM_WAIT_EVENT         = 105,
    NV_CU_STREAM_GET_FLAGS          = 106,
    NV_CU_STREAM_GET_PRIORITY       = 107,
    NV_CU_EVENT_CREATE              = 108,
    NV_CU_EVENT_DESTROY             = 109,
    NV_CU_EVENT_RECORD              = 110,
    NV_CU_EVENT_SYNC                = 111,
    NV_CU_EVENT_QUERY               = 112,
    NV_CU_EVENT_ELAPSED_TIME        = 113,

    /* Virtual Memory Management (VMM) */
    NV_CU_MEM_GET_GRANULARITY       = 120,
    NV_CU_MEM_ADDR_RESERVE          = 121,
    NV_CU_MEM_ADDR_FREE             = 122,
    NV_CU_MEM_CREATE                = 123,
    NV_CU_MEM_RELEASE               = 124,
    NV_CU_MEM_MAP                   = 125,
    NV_CU_MEM_UNMAP                 = 126,
    NV_CU_MEM_SET_ACCESS            = 127,
    NV_CU_MEM_GET_ACCESS            = 128,

    /* CUDA Graphs */
    NV_CU_STREAM_BEGIN_CAPTURE      = 130,
    NV_CU_STREAM_END_CAPTURE        = 131,
    NV_CU_STREAM_IS_CAPTURING       = 132,
    NV_CU_GRAPH_CREATE              = 133,
    NV_CU_GRAPH_DESTROY             = 134,
    NV_CU_GRAPH_INSTANTIATE         = 135,
    NV_CU_GRAPH_LAUNCH              = 136,
    NV_CU_GRAPH_UPLOAD              = 137,
    NV_CU_GRAPH_EXEC_DESTROY        = 138,
    NV_CU_GRAPH_EXEC_UPDATE         = 139,

    /* External Memory & Semaphores (Vulkan <-> CUDA same-VM interop) */
    NV_CU_IMPORT_EXT_MEM            = 150,
    NV_CU_EXT_MEM_GET_BUFFER        = 151,
    NV_CU_DESTROY_EXT_MEM           = 152,
    NV_CU_IMPORT_EXT_SEM            = 153,
    NV_CU_SIGNAL_EXT_SEM_ASYNC      = 154,
    NV_CU_WAIT_EXT_SEM_ASYNC        = 155,
    NV_CU_DESTROY_EXT_SEM           = 156,
};

struct nv_cuda_req_hdr {
    uint32_t fn;
    uint32_t flags;
    uint64_t ctx_id; /* 0 if no context required */
};

struct nv_cuda_resp_hdr {
    int32_t  cu_result;
    uint32_t extra_len;
};

/* --- Generic small argument payloads --- */
struct nv_cu_u64_req {
    struct nv_cuda_req_hdr hdr;
    uint64_t a0, a1, a2, a3, a4, a5;
};

struct nv_cu_u64_resp {
    struct nv_cuda_resp_hdr hdr;
    uint64_t r0, r1, r2, r3;
};

struct nv_cu_str_resp {
    struct nv_cuda_resp_hdr hdr;
    char     str[256];
    uint8_t  bytes[32];
};

/* --- Zero-copy CMA Host Memory --- */
struct nv_cu_host_alloc_resp {
    struct nv_cuda_resp_hdr hdr;
    uint64_t host_id;     /* guest-assigned handle */
    uint64_t g_ram_off;   /* byte offset inside g_ram_fd for host mmap */
    uint64_t aligned_sz;  /* 16 KiB aligned mapping size */
    uint64_t dev_ptr;     /* GPU CUdeviceptr */
    uint32_t flags;
    uint32_t _pad;
};

/* --- Memory Copy / Memset --- */
#define NV_CU_COPY_FLAG_ASYNC    (1U << 0)
#define NV_CU_COPY_FLAG_CMA_HOST (1U << 1) /* host side is CMA (host_id + host_off), zero payload */

struct nv_cu_memcpy_req {
    struct nv_cuda_req_hdr hdr;
    uint64_t dst;       /* GPU dev_ptr (H2D/D2D) or host_id (D2H CMA) */
    uint64_t src;       /* host_id (H2D CMA) or GPU dev_ptr (D2H/D2D) */
    uint64_t host_off;  /* offset inside CMA slab when NV_CU_COPY_FLAG_CMA_HOST */
    uint64_t size;
    uint64_t stream_id;
    /* For inline H2D (without CMA_HOST): followed by `size` raw bytes */
};

struct nv_cu_memcpy2d_req {
    struct nv_cuda_req_hdr hdr;
    uint32_t src_mem_type; /* 1=HOST, 2=DEVICE */
    uint32_t dst_mem_type;
    uint64_t src_ptr;      /* dev_ptr or cma host_id */
    uint64_t dst_ptr;
    uint64_t src_off;      /* offset inside CMA slab if CMA */
    uint64_t dst_off;
    uint64_t src_pitch;
    uint64_t dst_pitch;
    uint64_t width_bytes;
    uint64_t height;
    uint64_t stream_id;
    /* If inline HOST src: followed by height * width_bytes tightly packed bytes */
};

struct nv_cu_memset_req {
    struct nv_cuda_req_hdr hdr;
    uint64_t dst;
    uint64_t count;
    uint64_t stream_id;
    uint32_t value;
    uint32_t is_async;
};

/* --- Module / Function / Parameter Metadata --- */
struct nv_cu_mod_load_req {
    struct nv_cuda_req_hdr hdr;
    uint64_t image_size;
    /* Followed by image_size bytes (PTX NUL-terminated, CUBIN ELF, or fatbinary) */
};

struct nv_cu_get_func_req {
    struct nv_cuda_req_hdr hdr;
    uint64_t mod_id;
    char     name[256];
};

struct nv_cu_param_desc {
    uint32_t offset;
    uint32_t size;
};

struct nv_cu_get_func_resp {
    struct nv_cuda_resp_hdr hdr;
    uint64_t func_id;
    int32_t  num_regs;
    int32_t  smem_bytes;
    int32_t  const_bytes;
    int32_t  local_bytes;
    int32_t  max_threads;
    int32_t  ptx_version;
    int32_t  binary_version;
    uint32_t param_count;
    uint32_t param_total_bytes;
    uint32_t has_param_info;
    struct nv_cu_param_desc params[NV_CUDA_MAX_PARAMS];
};

struct nv_cu_get_global_resp {
    struct nv_cuda_resp_hdr hdr;
    uint64_t dev_ptr;
    uint64_t bytes;
};

/* --- Linker --- */
struct nv_cu_link_add_req {
    struct nv_cuda_req_hdr hdr;
    uint64_t link_id;
    uint32_t jit_input_type;
    uint32_t data_size;
    char     name[128];
    /* Followed by data_size bytes */
};

/* --- Kernel Launch --- */
struct nv_cu_launch_req {
    struct nv_cuda_req_hdr hdr;
    uint64_t func_id;
    uint64_t stream_id;
    uint32_t grid_x, grid_y, grid_z;
    uint32_t block_x, block_y, block_z;
    uint32_t shared_mem_bytes;
    uint32_t param_buf_size;
    /* Followed by param_buf_size bytes packed via CU_LAUNCH_PARAM_BUFFER_POINTER */
};

/* --- VMM --- */
struct nv_cu_vmm_access_req {
    struct nv_cuda_req_hdr hdr;
    uint64_t ptr;
    uint64_t size;
    int32_t  loc_type;
    int32_t  loc_id;
    uint64_t access_flags;
};

/* --- External Memory / Semaphore (Vulkan <-> CUDA same-VM interop) --- */
struct nv_cu_import_ext_req {
    struct nv_cuda_req_hdr hdr;
    uint64_t vk_handle;   /* VkDeviceMemory or VkSemaphore handle from same session */
    uint64_t size;
    uint32_t handle_type; /* CUexternalMemoryHandleType / CUexternalSemaphoreHandleType */
    uint32_t ext_flags;
};

struct nv_cu_ext_sem_op_req {
    struct nv_cuda_req_hdr hdr;
    uint64_t ext_sem_id;
    uint64_t stream_id;
    uint64_t timeline_value;
    uint32_t is_timeline;
    uint32_t _pad;
};

#endif /* NV_CUDA_PROTO_H */
