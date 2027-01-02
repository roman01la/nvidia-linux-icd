/*
 * nv_bridge_proto.h — Shared-memory control & SPSC ring layout between
 * host macOS nv-vm (relaying AF_UNIX NVK_VKD_* clients) and guest Linux
 * nvidia-vkd (driving unmodified NVIDIA 620.85.02 libGLX_nvidia.so.0).
 *
 * Physical GPA layout inside BRIDGE_GPA = 0x4_0000_0000 (128 MiB, MT_NORMAL):
 *   [0x0000_0000 .. 0x03F0_0000) (63 MiB): g_ctrl_shm
 *     - 0x0000_0000 (64 KiB):  struct nv_bridge_ctrl_hdr
 *     - 0x0001_0000 (32 MiB):  8 x 4 MiB concurrent RPC channel slots
 *     - 0x0201_0000 (24 MiB):  large-payload overflow buffer (channel 0)
 *     - 0x0381_0000 (6.9 MiB): reserved / host shader-cache staging
 *   [0x03F0_0000 .. 0x0800_0000) (65 MiB): g_ring_shm (backed by g_ring_fd!)
 *     - Exact 64.25 MiB NVK_VKD_RING_TOTAL_SHM_SIZE slab passed directly via
 *       SCM_RIGHTS to vk_thunk_client.c (zero-copy Wine -> guest SPSC rings!).
 */
#ifndef NV_BRIDGE_PROTO_H
#define NV_BRIDGE_PROTO_H

#include <stdint.h>

#define NV_BRIDGE_MAGIC        0x4E564252U /* "NVBR" */
#define NV_BRIDGE_VERSION      1U

#define NV_BRIDGE_GPA          0x400000000ULL
#define NV_BRIDGE_CTRL_SIZE    (63ULL << 20)
#define NV_BRIDGE_RING_OFF     (63ULL << 20)
#define NV_BRIDGE_RING_SIZE    (65ULL << 20)
#define NV_BRIDGE_TOTAL_SIZE   (128ULL << 20)

#define NV_BRIDGE_NUM_CHANS    16U
#define NV_BRIDGE_FAST_CHANS   4U             /* Channels 0..3 reserved for fast non-pipeline RPCs */
#define NV_BRIDGE_CHAN_OFF     0x00010000U
#define NV_BRIDGE_CHAN_STRIDE  (2U << 20)     /* 2 MiB per channel x 16 = 32 MiB */
#define NV_BRIDGE_CHAN_MAX_PAY (NV_BRIDGE_CHAN_STRIDE - 4096U)

#define NV_BRIDGE_BIG_OFF      0x02010000U
#define NV_BRIDGE_BIG_SIZE     (24U << 20)    /* 24 MiB overflow for giant SPIR-V/cache */

/* Shared zero-IPC timeline semaphore pool inside reserved tail (0x0381_0000 .. 0x0382_1000) */
#define NV_BRIDGE_SEM_OFF       0x03810000U
#define NV_BRIDGE_SEM_MAX       4096U         /* 4096 x 16 B = 64 KiB */
#define NV_BRIDGE_SEM_EPOCH_OFF (NV_BRIDGE_SEM_OFF + (NV_BRIDGE_SEM_MAX * 16U))
#define NV_BRIDGE_SEM_TOTAL_SZ  ((NV_BRIDGE_SEM_MAX * 16U) + 4096U)

/* Channel states */
#define NV_CHAN_IDLE           0U
#define NV_CHAN_REQ_READY      1U
#define NV_CHAN_RESP_READY     2U

/* Special internal bridge ops (in addition to NVK_VKD_OP_* from vk_thunk_proto.h) */
#define NV_BRIDGE_OP_CUDA_CALL    50U
#define NV_BRIDGE_OP_SHUTDOWN     0xFFFF0001U
#define NV_BRIDGE_OP_CLIENT_CLOSE 0xFFFF0002U
#define NV_BRIDGE_OP_CACHE_PUT    0xFFFF0010U
#define NV_BRIDGE_OP_CACHE_GET    0xFFFF0011U
#define NV_BRIDGE_OP_CACHE_CLEAR  0xFFFF0012U

#define NV_GLCACHE_PACK_MAGIC     0x4E564743U /* "NVGC" */

struct nv_bridge_cache_hdr {
    uint64_t offset;
    uint32_t length;
    uint32_t flags; /* PUT: bit0=start, bit1=finish; GET: out bit1=eof */
};

/* Response fd_kind values so host nv-vm knows which FD to attach via SCM_RIGHTS */
#define NV_BRIDGE_FD_NONE      0U
#define NV_BRIDGE_FD_RING      1U /* attach dup(g_ring_fd) */
#define NV_BRIDGE_FD_RAM       2U /* attach dup(g_ram_fd) for zero-copy CMA GART slab */

struct nv_bridge_chan_hdr {
    volatile uint32_t state;       /* NV_CHAN_IDLE / REQ_READY / RESP_READY */
    uint32_t          op;          /* NVK_VKD_OP_* or NV_BRIDGE_OP_* */
    uint64_t          session_id;  /* client session ID */
    uint32_t          req_len;     /* request bytes in payload (or big buf if use_big=1) */
    uint32_t          resp_len;    /* response bytes in payload (or big buf if use_big=1) */
    int32_t           status;      /* 0 or negative errno */
    uint32_t          use_big;     /* 1 = payload lives in NV_BRIDGE_BIG_OFF */
    uint32_t          resp_fd_kind;/* NV_BRIDGE_FD_NONE / RING / RAM */
    volatile uint32_t guest_sleeping; /* 1 when guest channel thread is blocked in WAIT_IRQ */
    volatile uint32_t host_sleeping;  /* 1 when host bridge_rpc thread is blocked in condvar */
    uint32_t          _pad[13];
    /* Followed at +4096 by channel payload buffer (NV_BRIDGE_CHAN_MAX_PAY bytes) */
};

struct nv_bridge_ctrl_hdr {
    volatile uint32_t magic;       /* written by host */
    uint32_t          version;
    volatile uint32_t guest_ready; /* set to 1 by guest nvidia-vkd once ICD is ready */
    volatile uint32_t host_stop;   /* set to 1 by host to ask guest nvidia-vkd to exit cleanly */
    uint64_t          ram_base;    /* 0x80000000 */
    uint64_t          ram_size;    /* actual pinned DART RAM size (e.g. 2016 MiB) */
    volatile uint32_t ring_active;     /* 1 when SPSC ring is mapped by a Wine device */
    volatile uint32_t chan_mask;       /* atomic bitmask of busy channels 0..15 (shared host + Wine!) */
    volatile uint32_t guest_wake_mask; /* atomic bitmask of channels to wake in guest IRQ handler */
    volatile uint32_t prof_flags;      /* bit 0: NV_D3D12_PROF enabled from host */
    uint32_t          _pad[10];
};

/* Optional zero-cost live GPU telemetry published at g_ctrl_shm + NV_BRIDGE_HUD_OFF.
 * Only updated at 500 ms cadence when a host HUD client increments hud_active > 0. */
#define NV_BRIDGE_HUD_OFF      0x00001000U
#define NV_HUD_MAGIC           0x4E564844U /* "NVHD" */

struct nv_hud_gpu_stats {
    volatile uint32_t magic;            /* NV_HUD_MAGIC once initialized */
    volatile uint32_t seq;              /* seqlock: odd = writing, even = stable */
    volatile uint32_t hud_active;       /* host refcount > 0 enables 500 ms NVML poll */
    uint32_t          gpu_util_pct;     /* 0..100 */
    uint32_t          mem_util_pct;     /* 0..100 */
    uint32_t          temp_c;           /* GPU die temp in C */
    uint32_t          power_mw;         /* board power in mW */
    uint32_t          gpc_mhz;          /* graphics clock in MHz */
    uint32_t          mclk_mhz;         /* memory clock in MHz */
    uint32_t          vram_used_mb;     /* allocated/used VRAM in MiB */
    uint32_t          vram_total_mb;    /* total VRAM in MiB */
    uint32_t          gart_used_mb;     /* pinned DART CMA / GART in MiB */
    uint32_t          pcie_tx_mbs;      /* PCIe TX throughput in MB/s */
    uint32_t          pcie_rx_mbs;      /* PCIe RX throughput in MB/s */
    uint32_t          pstate;           /* 0..15 */
    uint32_t          _pad;
    char              gpu_name[64];     /* e.g. "NVIDIA GeForce RTX 5070" */
    /* Offset 128 (0x80): lock-free PSO / shader compilation status for host UI */
    volatile uint32_t pso_active;         /* threads currently inside PSO / StateObject / VkPipeline compile */
    volatile uint32_t pso_queued;         /* async D3D12 PSO jobs queued in g_pso_q_head */
    volatile uint32_t pso_compiled_total; /* cumulative compiled pipelines/PSOs in current session */
    volatile uint32_t pso_last_ms;        /* guest CLOCK_MONOTONIC ms (| 1U) of last PSO compile activity */
    volatile uint32_t guest_mono_ms;      /* guest CLOCK_MONOTONIC ms (| 1U) heartbeat updated every 100 ms */
};

/* Host-to-guest optional env var forwarding block inside the 64 KiB control page */
#define NV_BRIDGE_ENV_OFF      0x00002000U
#define NV_BRIDGE_ENV_SIZE     4096U
#define NV_BRIDGE_ENV_MAGIC    0x4E564556U /* "NVEV" */

#endif /* NV_BRIDGE_PROTO_H */
