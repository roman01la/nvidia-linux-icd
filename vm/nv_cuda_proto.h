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

#define NV_CUDA_PROTO_VER            2U
#define NV_CUDA_MAX_PARAMS           64U
#define NV_CUDA_MAX_INLINE_COPY      (16U * 1024U * 1024U)
#define NV_CUDA_BATCH_MAX_BYTES      (256U * 1024U)
#define NV_CUDA_BATCH_MAX_CMDS       256U
#define NV_CUDA_BATCH_INLINE_H2D_MAX (64U * 1024U)
#define NV_CUDA_MAX_LAUNCH_ATTRS     16U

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

    /* Device Memory, Managed Memory (UVM) & Pointers */
    NV_CU_MEM_ALLOC                 = 40,
    NV_CU_MEM_ALLOC_PITCH           = 41,
    NV_CU_MEM_FREE                  = 42,
    NV_CU_MEM_GET_INFO              = 43,
    NV_CU_MEM_GET_ADDR_RANGE        = 44,
    NV_CU_POINTER_GET_ATTRIBUTE     = 45,
    NV_CU_MEM_ALLOC_MANAGED         = 46,
    NV_CU_MEM_PREFETCH_ASYNC        = 47,
    NV_CU_MEM_ADVISE                = 48,
    NV_CU_MEM_PREFETCH_ASYNC_V2     = 49,

    /* Zero-Copy CMA Host Memory */
    NV_CU_MEM_HOST_ALLOC            = 50,
    NV_CU_MEM_HOST_FREE             = 51,
    NV_CU_MEM_HOST_GET_DEV_PTR      = 52,
    NV_CU_MEM_HOST_GET_FLAGS        = 53,
    NV_CU_MEM_ADVISE_V2             = 54,

    /* Transfers & Memsets */
    NV_CU_MEMCPY_H2D                = 60,
    NV_CU_MEMCPY_D2H                = 61,
    NV_CU_MEMCPY_D2D                = 62,
    NV_CU_MEMCPY_2D                 = 63,
    NV_CU_MEMSET_D8                 = 64,
    NV_CU_MEMSET_D16                = 65,
    NV_CU_MEMSET_D32                = 66,
    NV_CU_MEMCPY_2D_UNALIGNED       = 67,
    NV_CU_MEMCPY_3D                 = 68,

    /* Modules, PTX JIT, Linker, Occupancy & Functions */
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
    NV_CU_OCCUPANCY_POTENTIAL_TABLE = 83,

    /* Launches */
    NV_CU_LAUNCH_KERNEL             = 90,
    NV_CU_LAUNCH_COOP_KERNEL        = 91,
    NV_CU_LAUNCH_KERNEL_EX          = 92,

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

    /* CUDA Arrays, Mipmapped Arrays & Bindless Texture Objects (Blender Cycles) */
    NV_CU_ARRAY_CREATE              = 160,
    NV_CU_ARRAY_GET_DESC            = 161,
    NV_CU_ARRAY3D_CREATE            = 162,
    NV_CU_ARRAY3D_GET_DESC          = 163,
    NV_CU_ARRAY_DESTROY             = 164,
    NV_CU_MIPMAPPED_ARRAY_CREATE    = 165,
    NV_CU_MIPMAPPED_ARRAY_GET_LEVEL = 166,
    NV_CU_MIPMAPPED_ARRAY_DESTROY   = 167,
    NV_CU_TEX_OBJECT_CREATE         = 170,
    NV_CU_TEX_OBJECT_DESTROY        = 171,
    NV_CU_TEX_OBJECT_GET_RES_DESC   = 172,
    NV_CU_TEX_OBJECT_GET_TEX_DESC   = 173,
    NV_CU_TEX_OBJECT_GET_VIEW_DESC  = 174,

    /* Batched Asynchronous Stream Execution & Chunked >16 MiB Blob Staging */
    NV_CUDA_OP_BATCH_ASYNC          = 200,
    NV_CU_STAGE_BLOB                = 205,

    /* Pro / Creative & Hardware Media Discovery / RPC Bridge (OptiX, NVENC, NVDEC) */
    NV_CUDA_OP_PRO_CAPS             = 210,
    NV_CUDA_OP_CUVID_GET_CAPS       = 211,
    NV_CUDA_OP_NVENC_VERSION        = 212,
    NV_CUDA_OP_OPTIX_QUERY          = 213,
    NV_CUDA_OP_OPTIX_CALL           = 214,

    /* Hardware Video Encode (NVENC) & Decode (NVDEC / CUVID) Session Execution */
    NV_CUDA_OP_VIDEO_ENC_OPEN       = 220,
    NV_CUDA_OP_VIDEO_ENC_FRAME      = 221,
    NV_CUDA_OP_VIDEO_ENC_CLOSE      = 222,
    NV_CUDA_OP_VIDEO_DEC_OPEN       = 223,
    NV_CUDA_OP_VIDEO_DEC_PACKET     = 224,
    NV_CUDA_OP_VIDEO_DEC_PULL       = 225,
    NV_CUDA_OP_VIDEO_DEC_CLOSE      = 226,
};

#define NV_CU_BATCH_ASYNC NV_CUDA_OP_BATCH_ASYNC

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
#define NV_CU_COPY_FLAG_CMA_HOST (1U << 1) /* 1D host side is CMA (host_id + host_off) */
#define NV_CU_COPY_FLAG_CMA_SRC  (1U << 2) /* 2D/3D src host is CMA (src_ptr=host_id + src_off) */
#define NV_CU_COPY_FLAG_CMA_DST  (1U << 3) /* 2D/3D dst host is CMA (dst_ptr=host_id + dst_off) */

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
    uint32_t src_mem_type; /* 1=HOST, 2=DEVICE, 3=ARRAY, 4=UNIFIED */
    uint32_t dst_mem_type;
    uint64_t src_x_bytes;
    uint64_t src_y;
    uint64_t dst_x_bytes;
    uint64_t dst_y;
    uint64_t src_ptr;      /* dev_ptr (DEVICE/UNIFIED), CUarray (ARRAY), or CMA host_id */
    uint64_t dst_ptr;
    uint64_t src_off;      /* offset inside CMA slab if NV_CU_COPY_FLAG_CMA_SRC */
    uint64_t dst_off;      /* offset inside CMA slab if NV_CU_COPY_FLAG_CMA_DST */
    uint64_t src_pitch;
    uint64_t dst_pitch;
    uint64_t width_bytes;
    uint64_t height;
    uint64_t stream_id;
    /* If inline HOST src (without CMA_SRC): followed by height * width_bytes tightly packed bytes */
};

struct nv_cu_memcpy3d_req {
    struct nv_cuda_req_hdr hdr;
    uint32_t src_mem_type; /* 1=HOST, 2=DEVICE, 3=ARRAY, 4=UNIFIED */
    uint32_t dst_mem_type;
    uint64_t src_x_bytes;
    uint64_t src_y;
    uint64_t src_z;
    uint64_t src_lod;
    uint64_t dst_x_bytes;
    uint64_t dst_y;
    uint64_t dst_z;
    uint64_t dst_lod;
    uint64_t src_ptr;
    uint64_t dst_ptr;
    uint64_t src_off;
    uint64_t dst_off;
    uint64_t src_pitch;
    uint64_t src_height;
    uint64_t dst_pitch;
    uint64_t dst_height;
    uint64_t width_bytes;
    uint64_t height;
    uint64_t depth;
    uint64_t stream_id;
    /* If inline HOST src (without CMA_SRC): followed by depth * height * width_bytes tightly packed bytes */
};

struct nv_cu_memset_req {
    struct nv_cuda_req_hdr hdr;
    uint64_t dst;
    uint64_t count;
    uint64_t stream_id;
    uint32_t value;
    uint32_t is_async;
};

/* --- CUDA Arrays & Bindless Texture Objects --- */
struct nv_cu_array_req {
    struct nv_cuda_req_hdr hdr;
    uint64_t handle;       /* CUarray / CUmipmappedArray for GetDescriptor */
    uint64_t width;
    uint64_t height;
    uint64_t depth;
    int32_t  format;
    uint32_t num_channels;
    uint32_t array_flags;
    uint32_t num_mipmap_levels;
};

struct nv_cu_array_resp {
    struct nv_cuda_resp_hdr hdr;
    uint64_t handle;
    uint64_t width;
    uint64_t height;
    uint64_t depth;
    int32_t  format;
    uint32_t num_channels;
    uint32_t array_flags;
    uint32_t _pad;
};

struct nv_cu_res_desc_wire {
    int32_t  res_type; /* 0=ARRAY, 1=MIPMAPPED_ARRAY, 2=LINEAR, 3=PITCH2D */
    uint32_t flags;
    uint64_t handle_or_devptr;
    int32_t  format;
    uint32_t num_channels;
    uint64_t size_or_width;
    uint64_t height;
    uint64_t pitch_in_bytes;
};

struct nv_cu_tex_desc_wire {
    int32_t  address_mode[3];
    int32_t  filter_mode;
    uint32_t flags;
    uint32_t max_anisotropy;
    int32_t  mipmap_filter_mode;
    float    mipmap_level_bias;
    float    min_mipmap_level_clamp;
    float    max_mipmap_level_clamp;
    float    border_color[4];
};

struct nv_cu_res_view_wire {
    int32_t  format;
    uint32_t has_view;
    uint64_t width;
    uint64_t height;
    uint64_t depth;
    uint32_t first_mipmap_level;
    uint32_t last_mipmap_level;
    uint32_t first_layer;
    uint32_t last_layer;
};

struct nv_cu_tex_create_req {
    struct nv_cuda_req_hdr     hdr;
    struct nv_cu_res_desc_wire res;
    struct nv_cu_tex_desc_wire tex;
    struct nv_cu_res_view_wire view;
};

struct nv_cu_tex_query_resp {
    struct nv_cuda_resp_hdr    hdr;
    struct nv_cu_res_desc_wire res;
    struct nv_cu_tex_desc_wire tex;
    struct nv_cu_res_view_wire view;
};

/* --- Chunked Large-Blob Staging (up to 256 MiB in <= 16 MiB chunks) --- */
#define NV_STAGE_BLOB_BEGIN          1U
#define NV_STAGE_BLOB_WRITE          2U
#define NV_STAGE_BLOB_FREE           3U
#define NV_CUDA_MAX_STAGE_BLOB_SIZE  (256U * 1024U * 1024U)
#define NV_CUDA_STAGE_BLOB_CHUNK_MAX (16U * 1024U * 1024U)

#define NV_CU_MOD_FLAG_STAGED_BLOB   (1U << 0)

struct nv_cu_stage_blob_req {
    struct nv_cuda_req_hdr hdr; /* fn = NV_CU_STAGE_BLOB */
    uint32_t action;            /* NV_STAGE_BLOB_BEGIN / WRITE / FREE */
    uint32_t chunk_len;         /* WRITE: inline byte count following this struct */
    uint64_t blob_id;           /* WRITE / FREE: staged blob handle */
    uint64_t total_size;        /* BEGIN: total blob size in bytes */
    uint64_t offset;            /* WRITE: destination byte offset in blob */
    /* For NV_STAGE_BLOB_WRITE: followed by chunk_len raw bytes */
};

/* --- Module / Function / Parameter Metadata --- */
struct nv_cu_mod_load_req {
    struct nv_cuda_req_hdr hdr;
    uint64_t image_size;
    /* If (hdr.flags & NV_CU_MOD_FLAG_STAGED_BLOB): followed by uint64_t blob_id.
     * Otherwise: followed by image_size bytes (PTX NUL-terminated, CUBIN ELF, or fatbinary). */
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

/* --- Host-evaluated Dynamic Shared Memory Table for Occupancy --- */
#define NV_CUDA_OCC_MAX_CANDIDATES 32U
struct nv_cu_occ_table_req {
    struct nv_cuda_req_hdr hdr;
    uint64_t func_id;
    uint32_t num_candidates;
    uint32_t occ_flags;
    int32_t  block_sizes[NV_CUDA_OCC_MAX_CANDIDATES];
    uint64_t dyn_smem[NV_CUDA_OCC_MAX_CANDIDATES];
};

/* --- Linker --- */
struct nv_cu_link_add_req {
    struct nv_cuda_req_hdr hdr;
    uint64_t link_id;
    uint32_t jit_input_type;
    uint32_t data_size;
    char     name[128];
    /* If (hdr.flags & NV_CU_MOD_FLAG_STAGED_BLOB): followed by uint64_t blob_id.
     * Otherwise: followed by data_size bytes. */
};

/* --- Kernel Launch & LaunchEx --- */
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

struct nv_cu_launch_attr_wire {
    int32_t  id;
    uint32_t _pad;
    uint8_t  val[64];
};

struct nv_cu_launch_ex_req {
    struct nv_cuda_req_hdr hdr;
    uint64_t func_id;
    uint64_t stream_id;
    uint32_t grid_x, grid_y, grid_z;
    uint32_t block_x, block_y, block_z;
    uint32_t shared_mem_bytes;
    uint32_t num_attrs;
    uint32_t param_buf_size;
    uint32_t _pad;
    /* Followed by num_attrs * sizeof(struct nv_cu_launch_attr_wire) bytes,
     * then param_buf_size bytes packed via CU_LAUNCH_PARAM_BUFFER_POINTER */
};

/* --- Batched Asynchronous Command Stream (NV_CUDA_OP_BATCH_ASYNC) --- */
struct nv_cu_batch_cmd_hdr {
    uint32_t cmd_len; /* unpadded byte length of the following nv_cu_*_req */
    uint32_t _pad;
};

struct nv_cu_batch_req {
    struct nv_cuda_req_hdr hdr; /* fn = NV_CUDA_OP_BATCH_ASYNC */
    uint32_t num_cmds;
    uint32_t payload_bytes;     /* total 8-byte-aligned payload bytes following this header */
    /* Followed by `num_cmds` records of:
     *   struct nv_cu_batch_cmd_hdr + uint8_t cmd[cmd_len] + 0..7 pad bytes (8B aligned) */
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

/* --- OptiX / NVENC / NVDEC Pro Capability & Bridge Wire Payloads --- */
#define NV_PRO_CAP_OPTIX       (1U << 0)
#define NV_PRO_CAP_RTCORE      (1U << 1)
#define NV_PRO_CAP_NVENC       (1U << 2)
#define NV_PRO_CAP_NVCUVID     (1U << 3)
#define NV_PRO_CAP_OPTICALFLOW (1U << 4)
#define NV_PRO_CAP_UVM_DEV     (1U << 5)

struct nv_cu_pro_caps_resp {
    struct nv_cuda_resp_hdr hdr;
    uint32_t flags;             /* NV_PRO_CAP_* bitmask */
    uint32_t optix_max_abi;     /* highest supported OptiX ABI ID if libnvoptix.so.1 present */
    uint32_t nvenc_max_version; /* NvEncodeAPIGetMaxSupportedVersion output */
    uint32_t cuvid_codec_mask;  /* bitmask of supported cudaVideoCodec enums */
    uint32_t cuvid_max_width;
    uint32_t cuvid_max_height;
    int32_t  optix_probe_res;   /* OptixResult for caller-requested abiId (0 if not probed) */
    uint32_t driver_version;    /* CUDA driver version (e.g. 13020) */
    char     rtcore_soname[64];
};

struct nv_cu_cuvid_caps_wire {
    int32_t  eCodecType;
    int32_t  eChromaFormat;
    uint32_t nBitDepthMinus8;
    uint32_t reserved1[3];
    uint8_t  bIsSupported;
    uint8_t  nOutputFormatMask;
    uint8_t  reserved2[2];
    uint32_t nMaxWidth;
    uint32_t nMaxHeight;
    uint32_t nMaxMBCount;
    uint32_t nMinWidth;
    uint32_t nMinHeight;
    uint32_t reserved3[3];
};

struct nv_cu_cuvid_caps_req {
    struct nv_cuda_req_hdr       hdr;
    struct nv_cu_cuvid_caps_wire caps;
};

struct nv_cu_cuvid_caps_resp {
    struct nv_cuda_resp_hdr      hdr;
    struct nv_cu_cuvid_caps_wire caps;
};

/* --- Hardware Video Encode (NVENC) & Decode (NVDEC / CUVID) Session Payloads --- */
#define NV_VIDEO_CODEC_H264            0U
#define NV_VIDEO_CODEC_HEVC            1U
#define NV_VIDEO_CODEC_AV1             2U

#define NV_VIDEO_PIXFMT_NV12           0U /* 8-bit 4:2:0 bi-planar (Y + interleaved UV) */
#define NV_VIDEO_PIXFMT_P010           1U /* 10-bit 4:2:0 bi-planar MSB in 16-bit words (P010/P016/x420) */

#define NV_VIDEO_RC_CONSTQP            0U
#define NV_VIDEO_RC_VBR                1U
#define NV_VIDEO_RC_CBR                2U

#define NV_VIDEO_ENC_FLAG_FORCE_IDR    (1U << 0)
#define NV_VIDEO_ENC_FLAG_EOS          (1U << 1)

#define NV_VIDEO_DEC_ORDER_DECODE      0U /* 1-to-1 decode order (for VideoToolbox CMSampleBuffer pairing) */
#define NV_VIDEO_DEC_ORDER_DISPLAY     1U /* Reordered presentation order (for CUVID parser clients) */

#define NV_VIDEO_DEC_PKT_EOS           (1U << 0)
#define NV_VIDEO_DEC_PKT_ENDOFPIC      (1U << 1)
#define NV_VIDEO_DEC_PKT_DISCONTINUITY (1U << 2)

#define NV_VIDEO_MAX_SEQ_HDR           1024U

struct nv_cu_video_enc_open_req {
    struct nv_cuda_req_hdr hdr;
    uint32_t codec;          /* NV_VIDEO_CODEC_* */
    uint32_t pix_fmt;        /* NV_VIDEO_PIXFMT_* */
    uint32_t width;
    uint32_t height;
    uint32_t fps_num;
    uint32_t fps_den;
    uint32_t bitrate;        /* bits/s (0 = auto/CQP) */
    uint32_t max_bitrate;    /* bits/s (0 = auto) */
    uint32_t vbv_size;       /* bits   (0 = auto) */
    uint32_t rc_mode;        /* NV_VIDEO_RC_* */
    uint32_t qp;             /* 0..51 when rc_mode == CONSTQP */
    uint32_t gop_len;        /* 0 = infinite / default */
    uint32_t max_b_frames;   /* 0 for low-latency / VideoToolbox */
    uint32_t profile;        /* 0=auto; H264: 66/77/100; HEVC: 1=Main, 2=Main10 */
    uint32_t preset;         /* 1..7 -> P1..P7 (0 = P4 default) */
    uint32_t tuning;         /* 0=HQ, 1=LowLatency, 2=UltraLowLatency */
    uint32_t full_range;     /* 0=video, 1=full */
    uint32_t color_primaries;
    uint32_t transfer_characteristics;
    uint32_t matrix_coeffs;
    uint32_t entropy_cabac;  /* H264: 0=CAVLC, 1=CABAC (default) */
    uint32_t _pad;
};

struct nv_cu_video_enc_open_resp {
    struct nv_cuda_resp_hdr hdr;
    uint64_t enc_id;
    int32_t  nvenc_status;
    uint32_t seq_hdr_len;
    uint8_t  seq_hdr[NV_VIDEO_MAX_SEQ_HDR];
};

struct nv_cu_video_enc_frame_req {
    struct nv_cuda_req_hdr hdr;
    uint64_t enc_id;
    uint64_t pts;
    uint64_t duration;
    uint64_t cma_host_id;    /* 0 = inline frame bytes follow this struct */
    uint64_t in_cma_off;     /* byte offset of Y plane inside CMA slab */
    uint64_t in_uv_off;      /* byte offset of UV plane inside CMA slab (or inline buffer) */
    uint64_t out_cma_off;    /* byte offset for encoded bitstream inside CMA slab */
    uint32_t in_y_pitch;     /* bytes per row for Y plane */
    uint32_t in_uv_pitch;    /* bytes per row for UV plane */
    uint32_t in_total_bytes; /* inline byte count when cma_host_id == 0 */
    uint32_t out_cma_cap;    /* max bitstream bytes in CMA (or inline cap) */
    uint32_t enc_flags;      /* NV_VIDEO_ENC_FLAG_* */
    uint32_t _pad;
};

struct nv_cu_video_enc_frame_resp {
    struct nv_cuda_resp_hdr hdr;
    int32_t  nvenc_status;
    uint32_t bitstream_len;
    uint32_t is_keyframe;
    uint32_t need_more_input;
    uint64_t pts;
    uint64_t dts;
    /* When cma_host_id == 0, followed by bitstream_len inline bytes */
};

struct nv_cu_video_dec_open_req {
    struct nv_cuda_req_hdr hdr;
    uint32_t codec;          /* NV_VIDEO_CODEC_* */
    uint32_t order_mode;     /* NV_VIDEO_DEC_ORDER_* */
    uint32_t width;          /* initial width hint (0 = parse from SPS) */
    uint32_t height;         /* initial height hint */
    uint32_t bit_depth;      /* 8 or 10 */
    uint32_t extradata_len;  /* Annex-B VPS/SPS/PPS bytes following this struct */
};

struct nv_cu_video_dec_open_resp {
    struct nv_cuda_resp_hdr hdr;
    uint64_t dec_id;
};

struct nv_cu_video_dec_pkt_req {
    struct nv_cuda_req_hdr hdr;
    uint64_t dec_id;
    int64_t  pts;
    uint64_t cma_host_id;    /* 0 = inline packet & inline decoded frame */
    uint64_t pkt_cma_off;    /* Annex-B packet offset inside CMA slab */
    uint64_t out_cma_off;    /* decoded Y+UV output offset inside CMA slab */
    uint32_t pkt_len;        /* Annex-B packet byte length */
    uint32_t pkt_flags;      /* NV_VIDEO_DEC_PKT_* */
    uint32_t out_cma_cap;    /* max bytes available at out_cma_off */
    uint32_t out_pitch;      /* requested output row pitch in bytes (0 = tight width * bpp) */
};

struct nv_cu_video_dec_frame_resp {
    struct nv_cuda_resp_hdr hdr;
    uint32_t got_frame;
    uint32_t more_frames;
    uint32_t pix_fmt;        /* NV_VIDEO_PIXFMT_NV12 or NV_VIDEO_PIXFMT_P010 */
    uint32_t bit_depth;      /* 8 or 10 */
    uint32_t coded_width;
    uint32_t coded_height;
    uint32_t crop_left;
    uint32_t crop_top;
    uint32_t crop_width;
    uint32_t crop_height;
    uint32_t pitch;          /* output row pitch in bytes for both Y and UV */
    uint32_t luma_bytes;     /* pitch * luma_rows */
    uint32_t chroma_bytes;   /* pitch * (luma_rows / 2) */
    uint32_t is_progressive;
    int64_t  pts;
    /* When cma_host_id == 0 and got_frame == 1, followed by (luma_bytes + chroma_bytes) inline bytes */
};

#endif /* NV_CUDA_PROTO_H */
