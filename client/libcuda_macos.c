/*
 * libcuda_macos.c — Universal macOS (arm64 + x86_64) CUDA 13 Driver API library.
 *
 * Connects to the running nv-vm Linux micro-VM over its direct shared-memory
 * 16-channel bridge (g_ctrl_shm, bypassing AF_UNIX on hot paths!) and drives
 * unmodified NVIDIA 620.85.02 libcuda.so.1 + libnvidia-ptxjitcompiler.so on
 * RTX 50-series Blackwell hardware.
 *
 * Features:
 *   - ~155 CUDA 12/13 Driver API entrypoints + cuGetProcAddress / _v2
 *   - Batched async command stream (NV_CUDA_OP_BATCH_ASYNC, up to 256 cmds / 256 KiB)
 *   - Zero-IPC shared-memory CUevent completion polling via sem_pool
 *   - Full PTX -> sm_120 JIT, CUBIN, Fatbinary, and cuLink* JIT linker
 *   - Zero-copy DART CMA cuMemHostAlloc / cuMemAllocHost (NV_BRIDGE_FD_RAM)
 *   - nvidia-uvm.ko Managed Memory (cuMemAllocManaged / PrefetchAsync_v2 / Advise_v2)
 *   - Blender Cycles 2D/3D pitched copies, CUarray, CUmipmappedArray & CUtexObject
 *   - Host-safe occupancy calculators (never leaking host callbacks to guest)
 *   - Virtual Memory Management (cuMemCreate / AddressReserve / Map / SetAccess)
 *   - CUDA Graphs (capture, instantiate, batched launch, upload)
 *   - Same-VM Vulkan <-> CUDA External Memory & Semaphore interop
 *   - OptiX / NVENC / NVDEC guest capability & RPC bridge hooks
 */
#include "nv_bridge_proto.h"
#include "nv_cuda_proto.h"
#include "vk_thunk_proto.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <unistd.h>

#define CUAPI __attribute__((visibility("default")))

/* ---- Public CUDA Driver API types ---- */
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
typedef size_t (*CUoccupancyB2DSize)(int blockSize);

#define CUDA_SUCCESS                    0
#define CUDA_ERROR_INVALID_VALUE        1
#define CUDA_ERROR_OUT_OF_MEMORY        2
#define CUDA_ERROR_NOT_INITIALIZED      3
#define CUDA_ERROR_DEINITIALIZED        4
#define CUDA_ERROR_NO_DEVICE            100
#define CUDA_ERROR_INVALID_DEVICE       101
#define CUDA_ERROR_INVALID_IMAGE        200
#define CUDA_ERROR_INVALID_CONTEXT      201
#define CUDA_ERROR_NO_BINARY_FOR_GPU    209
#define CUDA_ERROR_FILE_NOT_FOUND       301
#define CUDA_ERROR_INVALID_HANDLE       400
#define CUDA_ERROR_NOT_FOUND            500
#define CUDA_ERROR_NOT_READY            600
#define CUDA_ERROR_LAUNCH_FAILED        719
#define CUDA_ERROR_NOT_SUPPORTED        801
#define CUDA_ERROR_UNKNOWN              999

#define CU_LAUNCH_PARAM_END             ((void *)0x00)
#define CU_LAUNCH_PARAM_BUFFER_POINTER  ((void *)0x01)
#define CU_LAUNCH_PARAM_BUFFER_SIZE     ((void *)0x02)

typedef struct { uint8_t bytes[16]; } CUuuid;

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
    unsigned int       gridDimX;
    unsigned int       gridDimY;
    unsigned int       gridDimZ;
    unsigned int       blockDimX;
    unsigned int       blockDimY;
    unsigned int       blockDimZ;
    unsigned int       sharedMemBytes;
    CUstream           hStream;
    CUlaunchAttribute *attrs;
    unsigned int       numAttrs;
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

_Static_assert(sizeof(CUDA_ARRAY_DESCRIPTOR) == 24, "CUDA_ARRAY_DESCRIPTOR ABI");
_Static_assert(sizeof(CUDA_ARRAY3D_DESCRIPTOR) == 40, "CUDA_ARRAY3D_DESCRIPTOR ABI");
_Static_assert(sizeof(CUDA_MEMCPY3D) == 200, "CUDA_MEMCPY3D ABI");
_Static_assert(sizeof(CUDA_RESOURCE_DESC) == 144, "CUDA_RESOURCE_DESC ABI");
_Static_assert(sizeof(CUDA_TEXTURE_DESC) == 104, "CUDA_TEXTURE_DESC ABI");
_Static_assert(sizeof(CUDA_RESOURCE_VIEW_DESC) == 112, "CUDA_RESOURCE_VIEW_DESC ABI");
_Static_assert(sizeof(CUlaunchAttribute) == 72, "CUlaunchAttribute ABI");

/* ============================================================================
 * Transport Layer: Direct Shared-Memory Bridge (g_ctrl_shm) + AF_UNIX Fallback
 * ============================================================================ */
static pthread_mutex_t g_conn_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_sock_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_big_mtx  = PTHREAD_MUTEX_INITIALIZER;
static int             g_sock_fd = -1;
static uint64_t        g_session_id = 0;
static bool            g_connected = false;
static bool            g_inited = false;

/* Direct shared-memory bridge state (zero AF_UNIX hop!) */
static uint8_t                   *g_shm = NULL;
static size_t                     g_shm_size = 0;
static struct nv_bridge_ctrl_hdr *g_ctrl = NULL;
static uint32_t                   g_num_chans = 0;
static uint32_t                   g_chan_off = 0;
static uint32_t                   g_chan_stride = 0;
static uint32_t                   g_max_pay = 0;
static uint32_t                   g_big_off = 0;
static uint32_t                   g_big_size = 0;

/* Cached g_ram_fd from first cuMemHostAlloc */
static int g_ram_fd = -1;

/* Diagnostic telemetry counters */
static uint64_t g_stat_batch_flushes = 0;
static uint64_t g_stat_batched_ops = 0;
static uint64_t g_stat_zero_ipc_queries = 0;

static inline void cpu_pause(void) {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    __asm__ volatile("pause" ::: "memory");
#endif
}

static int sock_send_msg(int fd, const struct nvk_vkd_hdr *hdr, const void *payload) {
    struct iovec iov[2];
    int niov = 1;
    iov[0].iov_base = (void *)hdr;
    iov[0].iov_len = sizeof(*hdr);
    if (hdr->payload_len > 0 && payload) {
        iov[1].iov_base = (void *)payload;
        iov[1].iov_len = hdr->payload_len;
        niov = 2;
    }
    size_t total = sizeof(*hdr) + (niov == 2 ? hdr->payload_len : 0);
    size_t sent = 0;
    while (sent < total) {
        ssize_t n = writev(fd, iov, niov);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        sent += (size_t)n;
        size_t adv = (size_t)n;
        for (int i = 0; i < niov && adv > 0; i++) {
            if (adv >= iov[i].iov_len) {
                adv -= iov[i].iov_len;
                iov[i].iov_len = 0;
            } else {
                iov[i].iov_base = (uint8_t *)iov[i].iov_base + adv;
                iov[i].iov_len -= adv;
                adv = 0;
            }
        }
    }
    return 0;
}

static int sock_recv_exact(int fd, void *buf, size_t len, int *out_fd) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    bool want_fd = (out_fd != NULL);
    if (out_fd) *out_fd = -1;

    while (got < len) {
        struct msghdr msg;
        memset(&msg, 0, sizeof(msg));
        struct iovec iov = { .iov_base = p + got, .iov_len = len - got };
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        char cbuf[CMSG_SPACE(sizeof(int))];
        if (want_fd) {
            msg.msg_control = cbuf;
            msg.msg_controllen = sizeof(cbuf);
        }
        ssize_t n = recvmsg(fd, &msg, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        if (want_fd) {
            for (struct cmsghdr *cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm)) {
                if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) {
                    int rfd = -1;
                    memcpy(&rfd, CMSG_DATA(cm), sizeof(int));
                    *out_fd = rfd;
                    want_fd = false;
                }
            }
        }
        got += (size_t)n;
    }
    return 0;
}

static int sock_rpc_locked(uint32_t op, const void *req, uint32_t req_len,
                           void *resp, uint32_t resp_cap, uint32_t *out_len, int *out_fd) {
    if (g_sock_fd < 0) return -ENOTCONN;
    struct nvk_vkd_hdr hdr = { NVK_VKD_MAGIC, op, req_len, 0 };
    if (sock_send_msg(g_sock_fd, &hdr, req) != 0) return -EIO;
    struct nvk_vkd_hdr rh;
    int rfd = -1;
    if (sock_recv_exact(g_sock_fd, &rh, sizeof(rh), out_fd ? &rfd : NULL) != 0) return -EIO;
    if (rh.magic != NVK_VKD_MAGIC) {
        if (rfd >= 0) close(rfd);
        return -EPROTO;
    }
    if (rh.payload_len > 0) {
        uint32_t copy_len = (rh.payload_len <= resp_cap && resp) ? rh.payload_len : 0;
        if (copy_len > 0) {
            if (sock_recv_exact(g_sock_fd, resp, copy_len, (out_fd && rfd < 0) ? &rfd : NULL) != 0) {
                if (rfd >= 0) close(rfd);
                return -EIO;
            }
        }
        uint32_t rem = rh.payload_len - copy_len;
        uint8_t sink[4096];
        while (rem > 0) {
            uint32_t chunk = rem < sizeof(sink) ? rem : (uint32_t)sizeof(sink);
            if (sock_recv_exact(g_sock_fd, sink, chunk, (out_fd && rfd < 0) ? &rfd : NULL) != 0) {
                if (rfd >= 0) close(rfd);
                return -EIO;
            }
            rem -= chunk;
        }
    }
    if (out_len) *out_len = rh.payload_len;
    if (out_fd) *out_fd = rfd;
    return rh.status;
}

static void wake_guest_via_sock(void) {
    pthread_mutex_lock(&g_sock_mtx);
    if (g_sock_fd >= 0) {
        struct nvk_vkd_hdr hdr = { NVK_VKD_MAGIC, NVK_VKD_OP_WAKE_GUEST, 0, 1 /* no reply */ };
        (void)sock_send_msg(g_sock_fd, &hdr, NULL);
    }
    pthread_mutex_unlock(&g_sock_mtx);
}

static int try_connect_path(const char *path) {
    if (!path || !path[0]) return -1;
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static bool ensure_connected(void) {
    if (__atomic_load_n(&g_connected, __ATOMIC_ACQUIRE)) return true;
    pthread_mutex_lock(&g_conn_mtx);
    if (g_connected) { pthread_mutex_unlock(&g_conn_mtx); return true; }

    const char *env_sock = getenv("NVK_VKD_SOCK");
    int fd = -1;
    if (env_sock && env_sock[0]) {
        fd = try_connect_path(env_sock);
    } else {
        const char *cands[3] = {
            "/tmp/nvk_vkd.sock",
            "/tmp/nvgpu_vkd.sock",
            NULL
        };
        for (int i = 0; i < 2 && fd < 0; i++) {
            fd = try_connect_path(cands[i]);
        }
    }
    if (fd < 0) {
        pthread_mutex_unlock(&g_conn_mtx);
        return false;
    }
    g_sock_fd = fd;

    /* Handshake HELLO */
    struct nvk_vkd_hello_req hreq = {
        .version = NVK_VKD_PROTO_VER,
#if defined(__aarch64__)
        .client_is_arm64 = 1U,
#else
        .client_is_arm64 = 0U,
#endif
    };
    struct nvk_vkd_hello_resp hresp;
    memset(&hresp, 0, sizeof(hresp));
    uint32_t rlen = 0;
    pthread_mutex_lock(&g_sock_mtx);
    int st = sock_rpc_locked(NVK_VKD_OP_HELLO, &hreq, sizeof(hreq), &hresp, sizeof(hresp), &rlen, NULL);
    if (st != 0 || rlen < sizeof(hresp)) {
        pthread_mutex_unlock(&g_sock_mtx);
        close(g_sock_fd);
        g_sock_fd = -1;
        pthread_mutex_unlock(&g_conn_mtx);
        return false;
    }
    g_session_id = hresp.session_id;

    /* Optional direct shared-memory bridge for zero-AF_UNIX latency! */
    const char *nodirect = getenv("NVGPU_CUDA_NO_DIRECT_BRIDGE");
    if (!nodirect || strcmp(nodirect, "1") != 0) {
        struct nvk_vkd_direct_bridge_resp db;
        memset(&db, 0, sizeof(db));
        int shm_fd = -1;
        uint32_t dlen = 0;
        if (sock_rpc_locked(NVK_VKD_OP_SETUP_DIRECT_BRIDGE, NULL, 0,
                            &db, sizeof(db), &dlen, &shm_fd) == 0 &&
            shm_fd >= 0 && dlen >= sizeof(db) && db.ctrl_size >= NV_BRIDGE_CTRL_SIZE) {
            void *m = mmap(NULL, (size_t)db.ctrl_size, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
            close(shm_fd);
            if (m != MAP_FAILED) {
                g_shm = (uint8_t *)m;
                g_shm_size = (size_t)db.ctrl_size;
                g_ctrl = (struct nv_bridge_ctrl_hdr *)g_shm;
                g_num_chans = db.num_chans;
                g_chan_off = db.chan_off;
                g_chan_stride = db.chan_stride;
                g_max_pay = db.max_pay;
                g_big_off = db.big_off;
                g_big_size = db.big_size;
            }
        } else if (shm_fd >= 0) {
            close(shm_fd);
        }
    }
    pthread_mutex_unlock(&g_sock_mtx);

    __atomic_store_n(&g_connected, true, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&g_conn_mtx);
    return true;
}

/* Raw RPC send without batch-flush check (used by both batch flush and cuda_rpc). */
static int cuda_rpc_raw(const void *req, uint32_t req_len,
                        void *resp, uint32_t resp_cap, uint32_t *out_len,
                        bool need_fd, int *out_fd) {
    if (!ensure_connected()) return -ENOTCONN;

    /* Use AF_UNIX when caller needs SCM_RIGHTS FD (cuMemHostAlloc) or direct shm unavailable */
    if (need_fd || !g_ctrl || req_len > g_big_size) {
        pthread_mutex_lock(&g_sock_mtx);
        int st = sock_rpc_locked(NV_BRIDGE_OP_CUDA_CALL, req, req_len, resp, resp_cap, out_len, out_fd);
        pthread_mutex_unlock(&g_sock_mtx);
        return st;
    }

    bool use_big = (req_len > g_max_pay) || (resp_cap > g_max_pay);
    if (use_big) pthread_mutex_lock(&g_big_mtx);

    /* Acquire a free shared-memory channel slot atomically */
    uint32_t cid = UINT32_MAX;
    uint32_t first = use_big ? 0U : 1U;
    uint32_t last  = use_big ? 1U : (g_num_chans > 0 ? g_num_chans : 16U);
    for (int spins = 0; ; spins++) {
        if (__atomic_load_n(&g_ctrl->host_stop, __ATOMIC_ACQUIRE)) {
            if (use_big) pthread_mutex_unlock(&g_big_mtx);
            return -ESHUTDOWN;
        }
        uint32_t mask = __atomic_load_n(&g_ctrl->chan_mask, __ATOMIC_ACQUIRE);
        for (uint32_t i = first; i < last; i++) {
            uint32_t bit = 1U << i;
            if ((mask & bit) == 0) {
                uint32_t prev = __atomic_fetch_or(&g_ctrl->chan_mask, bit, __ATOMIC_ACQ_REL);
                if ((prev & bit) == 0) { cid = i; break; }
            }
        }
        if (cid != UINT32_MAX) break;
        if (spins < 500) cpu_pause();
        else usleep(50);
    }

    uint8_t *slot = g_shm + g_chan_off + (size_t)cid * g_chan_stride;
    struct nv_bridge_chan_hdr *ch = (struct nv_bridge_chan_hdr *)slot;
    uint8_t *pay = slot + 4096U;
    uint8_t *big = g_shm + g_big_off;

    if (req_len > 0) {
        if (req_len <= g_max_pay) {
            memcpy(pay, req, req_len);
            ch->use_big = 0;
        } else {
            memcpy(big, req, req_len);
            ch->use_big = 1;
        }
    } else {
        ch->use_big = 0;
    }
    ch->op = NV_BRIDGE_OP_CUDA_CALL;
    ch->session_id = g_session_id;
    ch->req_len = req_len;
    ch->resp_len = 0;
    ch->status = 0;
    ch->resp_fd_kind = NV_BRIDGE_FD_NONE;
    ch->host_sleeping = 0;
    __atomic_store_n(&ch->state, NV_CHAN_REQ_READY, __ATOMIC_SEQ_CST);

    if (__atomic_load_n(&ch->guest_sleeping, __ATOMIC_SEQ_CST)) {
        __atomic_fetch_or(&g_ctrl->guest_wake_mask, (1U << cid), __ATOMIC_SEQ_CST);
        wake_guest_via_sock();
    }

    /* Spin briefly then yield for response */
    int spins = 0;
    while (__atomic_load_n(&ch->state, __ATOMIC_ACQUIRE) != NV_CHAN_RESP_READY) {
        if (__atomic_load_n(&g_ctrl->host_stop, __ATOMIC_ACQUIRE)) {
            __atomic_store_n(&ch->state, NV_CHAN_IDLE, __ATOMIC_RELEASE);
            __atomic_fetch_and(&g_ctrl->chan_mask, ~(1U << cid), __ATOMIC_RELEASE);
            if (use_big) pthread_mutex_unlock(&g_big_mtx);
            return -ESHUTDOWN;
        }
        if (spins < 4000) { cpu_pause(); spins++; }
        else if (spins < 20000) { sched_yield(); spins++; }
        else { usleep(100); }
    }

    int st = ch->status;
    uint32_t rlen = ch->resp_len;
    if (st == 0 && rlen > 0 && resp && resp_cap > 0) {
        const uint8_t *src = ch->use_big ? big : pay;
        uint32_t n = rlen < resp_cap ? rlen : resp_cap;
        memcpy(resp, src, n);
    }
    if (out_len) *out_len = rlen;

    __atomic_store_n(&ch->state, NV_CHAN_IDLE, __ATOMIC_RELEASE);
    __atomic_fetch_and(&g_ctrl->chan_mask, ~(1U << cid), __ATOMIC_RELEASE);
    if (use_big) pthread_mutex_unlock(&g_big_mtx);
    return st;
}

/* ============================================================================
 * Host Async Command Batching (NV_CUDA_OP_BATCH_ASYNC)
 * ============================================================================ */
static pthread_mutex_t   g_batch_mtx = PTHREAD_MUTEX_INITIALIZER;
static volatile uint32_t g_batch_cmds = 0;
static uint32_t          g_batch_bytes = 0;
static uint64_t          g_batch_first_ctx = 0;
static CUresult          g_batch_sticky_err = CUDA_SUCCESS;
static uint8_t           g_batch_buf[sizeof(struct nv_cu_batch_req) + NV_CUDA_BATCH_MAX_BYTES + 64U];

static bool batch_is_enabled(void) {
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (v >= 0) return v != 0;
    const char *e = getenv("NVGPU_CUDA_BATCH");
    v = (e && (strcmp(e, "0") == 0 || strcasecmp(e, "false") == 0)) ? 0 : 1;
    __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
    return v != 0;
}

static bool sem_pool_is_enabled(void) {
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (v >= 0) return v != 0;
    const char *e = getenv("NVGPU_CUDA_NO_SEM_POOL");
    v = (e && strcmp(e, "1") == 0) ? 0 : 1;
    __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
    return v != 0;
}

static CUresult cuda_batch_flush_locked(void) {
    uint32_t ncmds = __atomic_load_n(&g_batch_cmds, __ATOMIC_RELAXED);
    if (ncmds == 0) return CUDA_SUCCESS;

    struct nv_cu_batch_req hdr = {
        .hdr = { .fn = NV_CUDA_OP_BATCH_ASYNC, .flags = 0, .ctx_id = g_batch_first_ctx },
        .num_cmds = ncmds,
        .payload_bytes = g_batch_bytes,
    };
    memcpy(g_batch_buf, &hdr, sizeof(hdr));
    uint32_t total_len = (uint32_t)sizeof(hdr) + g_batch_bytes;

    g_batch_bytes = 0;
    g_batch_first_ctx = 0;
    __atomic_store_n(&g_batch_cmds, 0U, __ATOMIC_RELEASE);

    struct nv_cu_u64_resp resp;
    memset(&resp, 0, sizeof(resp));
    uint32_t rlen = 0;
    int rc = cuda_rpc_raw(g_batch_buf, total_len, &resp, sizeof(resp), &rlen, false, NULL);
    __atomic_fetch_add(&g_stat_batch_flushes, 1ULL, __ATOMIC_RELAXED);

    CUresult res = (rc == 0 && rlen >= sizeof(struct nv_cuda_resp_hdr))
                       ? resp.hdr.cu_result : CUDA_ERROR_LAUNCH_FAILED;
    if (res != CUDA_SUCCESS && g_batch_sticky_err == CUDA_SUCCESS) {
        g_batch_sticky_err = res;
    }
    return res;
}

static CUresult cuda_batch_flush(void) {
    if (__atomic_load_n(&g_batch_cmds, __ATOMIC_ACQUIRE) == 0) return CUDA_SUCCESS;
    pthread_mutex_lock(&g_batch_mtx);
    CUresult r = cuda_batch_flush_locked();
    pthread_mutex_unlock(&g_batch_mtx);
    return r;
}

/* Queue one command (or two iovec segments: header + optional inline data) into the host batch. */
static CUresult cuda_batch_enqueue_2(uint64_t ctx_id,
                                     const void *part1, uint32_t len1,
                                     const void *part2, uint32_t len2) {
    uint32_t cmd_len = len1 + len2;
    uint32_t aligned = (cmd_len + 7U) & ~7U;
    uint32_t rec_sz = (uint32_t)sizeof(struct nv_cu_batch_cmd_hdr) + aligned;

    if (!batch_is_enabled() || rec_sz > NV_CUDA_BATCH_MAX_BYTES) {
        /* Fallback to immediate single RPC */
        CUresult fr = cuda_batch_flush();
        if (fr != CUDA_SUCCESS) return fr;
        uint8_t stack_buf[8192];
        uint8_t *pkt = (cmd_len <= sizeof(stack_buf)) ? stack_buf : (uint8_t *)malloc(cmd_len);
        if (!pkt) return CUDA_ERROR_OUT_OF_MEMORY;
        memcpy(pkt, part1, len1);
        if (len2 > 0 && part2) memcpy(pkt + len1, part2, len2);
        struct nv_cu_u64_resp resp;
        memset(&resp, 0, sizeof(resp));
        uint32_t rlen = 0;
        int rc = cuda_rpc_raw(pkt, cmd_len, &resp, sizeof(resp), &rlen, false, NULL);
        if (pkt != stack_buf) free(pkt);
        if (rc != 0 || rlen < sizeof(struct nv_cuda_resp_hdr)) return CUDA_ERROR_UNKNOWN;
        return resp.hdr.cu_result;
    }

    pthread_mutex_lock(&g_batch_mtx);
    if (g_batch_cmds >= NV_CUDA_BATCH_MAX_CMDS ||
        g_batch_bytes + rec_sz > NV_CUDA_BATCH_MAX_BYTES) {
        CUresult fr = cuda_batch_flush_locked();
        if (fr != CUDA_SUCCESS) {
            pthread_mutex_unlock(&g_batch_mtx);
            return fr;
        }
    }
    if (g_batch_cmds == 0) g_batch_first_ctx = ctx_id;

    uint8_t *dst = g_batch_buf + sizeof(struct nv_cu_batch_req) + g_batch_bytes;
    struct nv_cu_batch_cmd_hdr chdr = { .cmd_len = cmd_len, ._pad = 0 };
    memcpy(dst, &chdr, sizeof(chdr));
    dst += sizeof(chdr);
    memcpy(dst, part1, len1);
    if (len2 > 0 && part2) memcpy(dst + len1, part2, len2);
    if (aligned > cmd_len) memset(dst + cmd_len, 0, aligned - cmd_len);

    g_batch_bytes += rec_sz;
    __atomic_store_n(&g_batch_cmds, g_batch_cmds + 1U, __ATOMIC_RELEASE);
    __atomic_fetch_add(&g_stat_batched_ops, 1ULL, __ATOMIC_RELAXED);
    pthread_mutex_unlock(&g_batch_mtx);
    return CUDA_SUCCESS;
}

/* Perform one NV_BRIDGE_OP_CUDA_CALL after flushing any queued async batch in program order. */
static int cuda_rpc(const void *req, uint32_t req_len,
                    void *resp, uint32_t resp_cap, uint32_t *out_len,
                    bool need_fd, int *out_fd) {
    if (__atomic_load_n(&g_batch_cmds, __ATOMIC_ACQUIRE) > 0) {
        (void)cuda_batch_flush();
    }
    return cuda_rpc_raw(req, req_len, resp, resp_cap, out_len, need_fd, out_fd);
}

/* Exported diagnostic helpers for test harnesses */
CUAPI CUresult nvgpu_cuda_flush_batch(void) {
    return cuda_batch_flush();
}

CUAPI void nvgpu_cuda_get_stats(uint64_t *out_batch_flushes,
                                uint64_t *out_batched_ops,
                                uint64_t *out_zero_ipc_queries) {
    if (out_batch_flushes) *out_batch_flushes = __atomic_load_n(&g_stat_batch_flushes, __ATOMIC_RELAXED);
    if (out_batched_ops) *out_batched_ops = __atomic_load_n(&g_stat_batched_ops, __ATOMIC_RELAXED);
    if (out_zero_ipc_queries) *out_zero_ipc_queries = __atomic_load_n(&g_stat_zero_ipc_queries, __ATOMIC_RELAXED);
}

/* ============================================================================
 * Per-Thread Context Stack, Host CMA Table, Function Cache & Event Table
 * ============================================================================ */
typedef struct ctx_frame {
    CUcontext ctx;
    struct ctx_frame *prev;
} ctx_frame_t;

static _Thread_local ctx_frame_t *tls_ctx_top = NULL;

static CUcontext cur_ctx(void) {
    return tls_ctx_top ? tls_ctx_top->ctx : NULL;
}

static CUresult ctx_push_local(CUcontext c) {
    ctx_frame_t *f = (ctx_frame_t *)malloc(sizeof(*f));
    if (!f) return CUDA_ERROR_OUT_OF_MEMORY;
    f->ctx = c;
    f->prev = tls_ctx_top;
    tls_ctx_top = f;
    return CUDA_SUCCESS;
}

static CUcontext ctx_pop_local(void) {
    ctx_frame_t *f = tls_ctx_top;
    if (!f) return NULL;
    CUcontext c = f->ctx;
    tls_ctx_top = f->prev;
    free(f);
    return c;
}

typedef struct {
    bool      in_use;
    CUcontext ctx;
    CUdevice  dev;
    bool      is_primary;
    int       primary_ref;
} local_ctx_t;

typedef struct {
    bool        in_use;
    uint64_t    host_id;
    uint8_t    *host_va;
    uint64_t    aligned_sz;
    uint64_t    req_sz;
    CUdeviceptr dev_ptr;
    uint32_t    flags;
} local_host_t;

typedef struct {
    bool       in_use;
    CUfunction fn;
    int32_t    num_regs;
    int32_t    smem_bytes;
    int32_t    const_bytes;
    int32_t    local_bytes;
    int32_t    max_threads;
    int32_t    ptx_version;
    int32_t    binary_version;
    uint32_t   param_count;
    uint32_t   param_total;
    bool       has_param_info;
    struct nv_cu_param_desc params[NV_CUDA_MAX_PARAMS];
} local_func_t;

typedef struct {
    bool        in_use;
    CUlinkState ls;
    void       *cubin_buf;
    size_t      cubin_sz;
} local_link_t;

typedef struct {
    bool     in_use;
    CUevent  ev;
    uint32_t sem_slot;
    uint32_t spin_cnt;
    uint64_t host_ticket;
} local_event_t;

#define MAX_LOCAL_CTXS   64
#define MAX_LOCAL_HOSTS  256
#define MAX_LOCAL_FUNCS  1024
#define MAX_LOCAL_LINKS  32
#define MAX_LOCAL_EVENTS 2048

static pthread_mutex_t g_state_mtx = PTHREAD_MUTEX_INITIALIZER;
static local_ctx_t     g_ctxs[MAX_LOCAL_CTXS];
static local_host_t    g_hosts[MAX_LOCAL_HOSTS];
static local_func_t    g_funcs[MAX_LOCAL_FUNCS];
static local_link_t    g_links[MAX_LOCAL_LINKS];
static local_event_t   g_events[MAX_LOCAL_EVENTS];

static local_host_t *find_host_ptr_locked(const void *ptr, uint64_t *out_off) {
    uintptr_t p = (uintptr_t)ptr;
    for (int i = 0; i < MAX_LOCAL_HOSTS; i++) {
        if (!g_hosts[i].in_use) continue;
        uintptr_t base = (uintptr_t)g_hosts[i].host_va;
        if (p >= base && p < base + g_hosts[i].aligned_sz) {
            if (out_off) *out_off = (uint64_t)(p - base);
            return &g_hosts[i];
        }
    }
    return NULL;
}

static local_func_t *find_func_locked(CUfunction fn) {
    for (int i = 0; i < MAX_LOCAL_FUNCS; i++) {
        if (g_funcs[i].in_use && g_funcs[i].fn == fn) return &g_funcs[i];
    }
    return NULL;
}

static local_event_t *find_event_locked(CUevent ev) {
    for (int i = 0; i < MAX_LOCAL_EVENTS; i++) {
        if (g_events[i].in_use && g_events[i].ev == ev) return &g_events[i];
    }
    return NULL;
}

/* Helper for simple u64 request/response calls */
static CUresult rpc_u64(uint32_t fn, CUcontext ctx,
                        uint64_t a0, uint64_t a1, uint64_t a2,
                        uint64_t a3, uint64_t a4, uint64_t a5,
                        struct nv_cu_u64_resp *out) {
    struct nv_cu_u64_req req = {
        .hdr = { .fn = fn, .flags = 0, .ctx_id = (uint64_t)(uintptr_t)ctx },
        .a0 = a0, .a1 = a1, .a2 = a2, .a3 = a3, .a4 = a4, .a5 = a5,
    };
    struct nv_cu_u64_resp resp;
    memset(&resp, 0, sizeof(resp));
    uint32_t rlen = 0;
    if (cuda_rpc(&req, sizeof(req), &resp, sizeof(resp), &rlen, false, NULL) != 0 ||
        rlen < sizeof(struct nv_cuda_resp_hdr)) {
        return CUDA_ERROR_NO_DEVICE;
    }
    if (out) *out = resp;
    return resp.hdr.cu_result;
}

static CUresult consume_sticky_or(CUresult r) {
    if (r != CUDA_SUCCESS) return r;
    CUresult st = __atomic_exchange_n(&g_batch_sticky_err, CUDA_SUCCESS, __ATOMIC_ACQ_REL);
    return st;
}

static CUresult require_init(void) {
    return __atomic_load_n(&g_inited, __ATOMIC_ACQUIRE) ? CUDA_SUCCESS : CUDA_ERROR_NOT_INITIALIZED;
}

static CUresult require_ctx(CUcontext *out) {
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    CUcontext c = cur_ctx();
    if (!c) return CUDA_ERROR_INVALID_CONTEXT;
    if (out) *out = c;
    return CUDA_SUCCESS;
}

/* ============================================================================
 * Error Names & Strings
 * ============================================================================ */
CUAPI CUresult cuGetErrorName(CUresult error, const char **pStr) {
    if (!pStr) return CUDA_ERROR_INVALID_VALUE;
    switch (error) {
    case CUDA_SUCCESS:                *pStr = "CUDA_SUCCESS"; return CUDA_SUCCESS;
    case CUDA_ERROR_INVALID_VALUE:    *pStr = "CUDA_ERROR_INVALID_VALUE"; return CUDA_SUCCESS;
    case CUDA_ERROR_OUT_OF_MEMORY:    *pStr = "CUDA_ERROR_OUT_OF_MEMORY"; return CUDA_SUCCESS;
    case CUDA_ERROR_NOT_INITIALIZED:  *pStr = "CUDA_ERROR_NOT_INITIALIZED"; return CUDA_SUCCESS;
    case CUDA_ERROR_DEINITIALIZED:    *pStr = "CUDA_ERROR_DEINITIALIZED"; return CUDA_SUCCESS;
    case CUDA_ERROR_NO_DEVICE:        *pStr = "CUDA_ERROR_NO_DEVICE"; return CUDA_SUCCESS;
    case CUDA_ERROR_INVALID_DEVICE:   *pStr = "CUDA_ERROR_INVALID_DEVICE"; return CUDA_SUCCESS;
    case CUDA_ERROR_INVALID_IMAGE:    *pStr = "CUDA_ERROR_INVALID_IMAGE"; return CUDA_SUCCESS;
    case CUDA_ERROR_INVALID_CONTEXT:  *pStr = "CUDA_ERROR_INVALID_CONTEXT"; return CUDA_SUCCESS;
    case CUDA_ERROR_NO_BINARY_FOR_GPU:*pStr = "CUDA_ERROR_NO_BINARY_FOR_GPU"; return CUDA_SUCCESS;
    case CUDA_ERROR_FILE_NOT_FOUND:   *pStr = "CUDA_ERROR_FILE_NOT_FOUND"; return CUDA_SUCCESS;
    case CUDA_ERROR_INVALID_HANDLE:   *pStr = "CUDA_ERROR_INVALID_HANDLE"; return CUDA_SUCCESS;
    case CUDA_ERROR_NOT_FOUND:        *pStr = "CUDA_ERROR_NOT_FOUND"; return CUDA_SUCCESS;
    case CUDA_ERROR_NOT_READY:        *pStr = "CUDA_ERROR_NOT_READY"; return CUDA_SUCCESS;
    case CUDA_ERROR_LAUNCH_FAILED:    *pStr = "CUDA_ERROR_LAUNCH_FAILED"; return CUDA_SUCCESS;
    case CUDA_ERROR_NOT_SUPPORTED:    *pStr = "CUDA_ERROR_NOT_SUPPORTED"; return CUDA_SUCCESS;
    default:                          *pStr = "CUDA_ERROR_UNKNOWN"; return CUDA_SUCCESS;
    }
}

CUAPI CUresult cuGetErrorString(CUresult error, const char **pStr) {
    return cuGetErrorName(error, pStr);
}

/* ============================================================================
 * Driver & Device Management
 * ============================================================================ */
CUAPI CUresult cuInit(unsigned int Flags) {
    if (Flags != 0) return CUDA_ERROR_INVALID_VALUE;
    if (!ensure_connected()) return CUDA_ERROR_NO_DEVICE;
    CUresult r = rpc_u64(NV_CU_INIT, NULL, Flags, 0, 0, 0, 0, 0, NULL);
    if (r == CUDA_SUCCESS) __atomic_store_n(&g_inited, true, __ATOMIC_RELEASE);
    return r;
}

CUAPI CUresult cuDriverGetVersion(int *driverVersion) {
    if (!driverVersion) return CUDA_ERROR_INVALID_VALUE;
    if (!ensure_connected()) return CUDA_ERROR_NO_DEVICE;
    struct nv_cu_u64_resp resp;
    CUresult r = rpc_u64(NV_CU_DRIVER_GET_VERSION, NULL, 0, 0, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *driverVersion = (int)resp.r0;
    return r;
}

CUAPI CUresult cuDeviceGetCount(int *count) {
    if (!count) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_DEVICE_GET_COUNT, NULL, 0, 0, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *count = (int)resp.r0;
    return r;
}

CUAPI CUresult cuDeviceGet(CUdevice *device, int ordinal) {
    if (!device) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_DEVICE_GET, NULL, (uint64_t)(int64_t)ordinal, 0, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *device = (CUdevice)resp.r0;
    return r;
}

CUAPI CUresult cuDeviceGetName(char *name, int len, CUdevice dev) {
    if (!name || len <= 0) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_req req = { .hdr = { NV_CU_DEVICE_GET_NAME, 0, 0 }, .a0 = (uint64_t)(int64_t)dev };
    struct nv_cu_str_resp resp;
    memset(&resp, 0, sizeof(resp));
    uint32_t rlen = 0;
    if (cuda_rpc(&req, sizeof(req), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_NO_DEVICE;
    if (resp.hdr.cu_result == CUDA_SUCCESS) {
        snprintf(name, (size_t)len, "%s", resp.str);
    }
    return resp.hdr.cu_result;
}

CUAPI CUresult cuDeviceGetUuid(CUuuid *uuid, CUdevice dev) {
    if (!uuid) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_req req = { .hdr = { NV_CU_DEVICE_GET_UUID, 0, 0 }, .a0 = (uint64_t)(int64_t)dev };
    struct nv_cu_str_resp resp;
    memset(&resp, 0, sizeof(resp));
    uint32_t rlen = 0;
    if (cuda_rpc(&req, sizeof(req), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_NO_DEVICE;
    if (resp.hdr.cu_result == CUDA_SUCCESS) memcpy(uuid->bytes, resp.bytes, 16);
    return resp.hdr.cu_result;
}

CUAPI CUresult cuDeviceGetUuid_v2(CUuuid *uuid, CUdevice dev) {
    return cuDeviceGetUuid(uuid, dev);
}

CUAPI CUresult cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev) {
    if (!bytes) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_DEVICE_TOTAL_MEM, NULL, (uint64_t)(int64_t)dev, 0, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *bytes = (size_t)resp.r0;
    return r;
}

CUAPI CUresult cuDeviceTotalMem(size_t *bytes, CUdevice dev) {
    return cuDeviceTotalMem_v2(bytes, dev);
}

CUAPI CUresult cuDeviceGetAttribute(int *pi, int attrib, CUdevice dev) {
    if (!pi) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_DEVICE_GET_ATTRIBUTE, NULL, (uint64_t)(int64_t)attrib,
                (uint64_t)(int64_t)dev, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *pi = (int)resp.r0;
    return r;
}

CUAPI CUresult cuDeviceComputeCapability(int *major, int *minor, CUdevice dev) {
    if (!major && !minor) return CUDA_ERROR_INVALID_VALUE;
    if (major) {
        CUresult r = cuDeviceGetAttribute(major, 75, dev);
        if (r != CUDA_SUCCESS) return r;
    }
    if (minor) {
        CUresult r = cuDeviceGetAttribute(minor, 76, dev);
        if (r != CUDA_SUCCESS) return r;
    }
    return CUDA_SUCCESS;
}

CUAPI CUresult cuDeviceGetPCIBusId(char *pciBusId, int len, CUdevice dev) {
    if (!pciBusId || len <= 0) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_req req = { .hdr = { NV_CU_DEVICE_GET_PCI_BUS_ID, 0, 0 }, .a0 = (uint64_t)(int64_t)dev };
    struct nv_cu_str_resp resp;
    memset(&resp, 0, sizeof(resp));
    uint32_t rlen = 0;
    if (cuda_rpc(&req, sizeof(req), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_NO_DEVICE;
    if (resp.hdr.cu_result == CUDA_SUCCESS) snprintf(pciBusId, (size_t)len, "%s", resp.str);
    return resp.hdr.cu_result;
}

CUAPI CUresult cuDeviceGetByPCIBusId(CUdevice *dev, const char *pciBusId) {
    if (!dev || !pciBusId) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    uint8_t buf[sizeof(struct nv_cuda_req_hdr) + 64];
    struct nv_cuda_req_hdr h = { NV_CU_DEVICE_GET_BY_PCI_BUS_ID, 0, 0 };
    memcpy(buf, &h, sizeof(h));
    size_t l = strlen(pciBusId) + 1;
    if (l > 64) l = 64;
    memcpy(buf + sizeof(h), pciBusId, l);
    buf[sizeof(h) + l - 1] = '\0';
    struct nv_cu_u64_resp resp;
    uint32_t rlen = 0;
    if (cuda_rpc(buf, (uint32_t)(sizeof(h) + l), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_NO_DEVICE;
    if (resp.hdr.cu_result == CUDA_SUCCESS) *dev = (CUdevice)resp.r0;
    return resp.hdr.cu_result;
}

CUAPI CUresult cuDeviceCanAccessPeer(int *canAccessPeer, CUdevice dev, CUdevice peerDev) {
    if (!canAccessPeer) return CUDA_ERROR_INVALID_VALUE;
    struct nv_cu_u64_resp resp;
    CUresult r = rpc_u64(NV_CU_DEVICE_CAN_ACCESS_PEER, NULL, (uint64_t)(int64_t)dev,
                         (uint64_t)(int64_t)peerDev, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *canAccessPeer = (int)resp.r0;
    return r;
}

/* ============================================================================
 * Context & Primary Context Management
 * ============================================================================ */
static bool ctx_is_alive_locked(CUcontext ctx) {
    for (int i = 0; i < MAX_LOCAL_CTXS; i++) {
        if (g_ctxs[i].in_use && g_ctxs[i].ctx == ctx) return true;
    }
    return false;
}

CUAPI CUresult cuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev) {
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_CTX_CREATE, NULL, flags, (uint64_t)(int64_t)dev, 0, 0, 0, 0, &resp);
    if (r != CUDA_SUCCESS) return r;
    CUcontext ctx = (CUcontext)(uintptr_t)resp.r0;
    pthread_mutex_lock(&g_state_mtx);
    for (int i = 0; i < MAX_LOCAL_CTXS; i++) {
        if (!g_ctxs[i].in_use) {
            g_ctxs[i] = (local_ctx_t){ true, ctx, dev, false, 0 };
            break;
        }
    }
    pthread_mutex_unlock(&g_state_mtx);
    r = ctx_push_local(ctx);
    if (r != CUDA_SUCCESS) return r;
    *pctx = ctx;
    return CUDA_SUCCESS;
}

CUAPI CUresult cuCtxCreate(CUcontext *pctx, unsigned int flags, CUdevice dev) {
    return cuCtxCreate_v2(pctx, flags, dev);
}

CUAPI CUresult cuCtxCreate_v3(CUcontext *pctx, void *paramsArray, int numParams,
                              unsigned int flags, CUdevice dev) {
    (void)paramsArray; (void)numParams;
    return cuCtxCreate_v2(pctx, flags, dev);
}

CUAPI CUresult cuCtxDestroy_v2(CUcontext ctx) {
    if (!ctx) return CUDA_ERROR_INVALID_CONTEXT;
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    (void)cuda_batch_flush();
    r = rpc_u64(NV_CU_CTX_DESTROY, NULL, (uint64_t)(uintptr_t)ctx, 0, 0, 0, 0, 0, NULL);
    if (r == CUDA_SUCCESS) {
        pthread_mutex_lock(&g_state_mtx);
        for (int i = 0; i < MAX_LOCAL_CTXS; i++) {
            if (g_ctxs[i].in_use && g_ctxs[i].ctx == ctx) { g_ctxs[i].in_use = false; break; }
        }
        pthread_mutex_unlock(&g_state_mtx);
        if (cur_ctx() == ctx) ctx_pop_local();
    }
    return r;
}

CUAPI CUresult cuCtxDestroy(CUcontext ctx) { return cuCtxDestroy_v2(ctx); }

CUAPI CUresult cuCtxPushCurrent_v2(CUcontext ctx) {
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    if (ctx) {
        pthread_mutex_lock(&g_state_mtx);
        bool ok = ctx_is_alive_locked(ctx);
        pthread_mutex_unlock(&g_state_mtx);
        if (!ok) return CUDA_ERROR_INVALID_CONTEXT;
    }
    return ctx_push_local(ctx);
}

CUAPI CUresult cuCtxPushCurrent(CUcontext ctx) { return cuCtxPushCurrent_v2(ctx); }

CUAPI CUresult cuCtxPopCurrent_v2(CUcontext *pctx) {
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    CUcontext c = ctx_pop_local();
    if (pctx) *pctx = c;
    return CUDA_SUCCESS;
}

CUAPI CUresult cuCtxPopCurrent(CUcontext *pctx) { return cuCtxPopCurrent_v2(pctx); }

CUAPI CUresult cuCtxSetCurrent(CUcontext ctx) {
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    if (ctx) {
        pthread_mutex_lock(&g_state_mtx);
        bool ok = ctx_is_alive_locked(ctx);
        pthread_mutex_unlock(&g_state_mtx);
        if (!ok) return CUDA_ERROR_INVALID_CONTEXT;
    }
    if (tls_ctx_top) tls_ctx_top->ctx = ctx;
    else if (ctx) return ctx_push_local(ctx);
    return CUDA_SUCCESS;
}

CUAPI CUresult cuCtxGetCurrent(CUcontext *pctx) {
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    *pctx = cur_ctx();
    return CUDA_SUCCESS;
}

CUAPI CUresult cuCtxGetDevice(CUdevice *device) {
    if (!device) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    pthread_mutex_lock(&g_state_mtx);
    CUdevice d = 0;
    for (int i = 0; i < MAX_LOCAL_CTXS; i++) {
        if (g_ctxs[i].in_use && g_ctxs[i].ctx == c) { d = g_ctxs[i].dev; break; }
    }
    pthread_mutex_unlock(&g_state_mtx);
    *device = d;
    return CUDA_SUCCESS;
}

CUAPI CUresult cuCtxSynchronize(void) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    CUresult fr = cuda_batch_flush();
    r = rpc_u64(NV_CU_CTX_SYNC, c, 0, 0, 0, 0, 0, 0, NULL);
    if (fr != CUDA_SUCCESS && r == CUDA_SUCCESS) r = fr;
    return consume_sticky_or(r);
}

CUAPI CUresult cuCtxGetApiVersion(CUcontext ctx, unsigned int *version) {
    if (!version) return CUDA_ERROR_INVALID_VALUE;
    CUcontext use = ctx ? ctx : cur_ctx();
    if (!use) return CUDA_ERROR_INVALID_CONTEXT;
    struct nv_cu_u64_resp resp;
    CUresult r = rpc_u64(NV_CU_CTX_GET_API_VERSION, use, (uint64_t)(uintptr_t)use, 0, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *version = (unsigned int)resp.r0;
    return r;
}

CUAPI CUresult cuCtxGetLimit(size_t *pvalue, int limit) {
    if (!pvalue) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_CTX_GET_LIMIT, c, (uint64_t)(int64_t)limit, 0, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *pvalue = (size_t)resp.r0;
    return r;
}

CUAPI CUresult cuCtxSetLimit(int limit, size_t value) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_CTX_SET_LIMIT, c, (uint64_t)(int64_t)limit, value, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuCtxGetCacheConfig(int *pconfig) {
    if (!pconfig) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_CTX_GET_CACHE_CONFIG, c, 0, 0, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *pconfig = (int)resp.r0;
    return r;
}

CUAPI CUresult cuCtxSetCacheConfig(int config) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_CTX_SET_CACHE_CONFIG, c, (uint64_t)(int64_t)config, 0, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuCtxGetFlags(unsigned int *flags) {
    if (!flags) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_CTX_GET_FLAGS, c, 0, 0, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *flags = (unsigned int)resp.r0;
    return r;
}

CUAPI CUresult cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev) {
    if (!pctx) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_PRIMARY_CTX_RETAIN, NULL, (uint64_t)(int64_t)dev, 0, 0, 0, 0, 0, &resp);
    if (r != CUDA_SUCCESS) return r;
    CUcontext ctx = (CUcontext)(uintptr_t)resp.r0;
    pthread_mutex_lock(&g_state_mtx);
    bool found = false;
    for (int i = 0; i < MAX_LOCAL_CTXS; i++) {
        if (g_ctxs[i].in_use && g_ctxs[i].is_primary && g_ctxs[i].dev == dev) {
            g_ctxs[i].ctx = ctx;
            g_ctxs[i].primary_ref++;
            found = true;
            break;
        }
    }
    if (!found) {
        for (int i = 0; i < MAX_LOCAL_CTXS; i++) {
            if (!g_ctxs[i].in_use) {
                g_ctxs[i] = (local_ctx_t){ true, ctx, dev, true, 1 };
                break;
            }
        }
    }
    pthread_mutex_unlock(&g_state_mtx);
    *pctx = ctx;
    return CUDA_SUCCESS;
}

CUAPI CUresult cuDevicePrimaryCtxRelease_v2(CUdevice dev) {
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    (void)cuda_batch_flush();
    r = rpc_u64(NV_CU_PRIMARY_CTX_RELEASE, NULL, (uint64_t)(int64_t)dev, 0, 0, 0, 0, 0, NULL);
    if (r == CUDA_SUCCESS) {
        pthread_mutex_lock(&g_state_mtx);
        for (int i = 0; i < MAX_LOCAL_CTXS; i++) {
            if (g_ctxs[i].in_use && g_ctxs[i].is_primary && g_ctxs[i].dev == dev) {
                if (--g_ctxs[i].primary_ref <= 0) g_ctxs[i].in_use = false;
                break;
            }
        }
        pthread_mutex_unlock(&g_state_mtx);
    }
    return r;
}

CUAPI CUresult cuDevicePrimaryCtxRelease(CUdevice dev) { return cuDevicePrimaryCtxRelease_v2(dev); }

CUAPI CUresult cuDevicePrimaryCtxReset_v2(CUdevice dev) {
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    (void)cuda_batch_flush();
    r = rpc_u64(NV_CU_PRIMARY_CTX_RESET, NULL, (uint64_t)(int64_t)dev, 0, 0, 0, 0, 0, NULL);
    if (r == CUDA_SUCCESS) {
        pthread_mutex_lock(&g_state_mtx);
        for (int i = 0; i < MAX_LOCAL_CTXS; i++) {
            if (g_ctxs[i].in_use && g_ctxs[i].is_primary && g_ctxs[i].dev == dev) {
                g_ctxs[i].in_use = false;
                break;
            }
        }
        pthread_mutex_unlock(&g_state_mtx);
    }
    return r;
}

CUAPI CUresult cuDevicePrimaryCtxReset(CUdevice dev) { return cuDevicePrimaryCtxReset_v2(dev); }

CUAPI CUresult cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int *flags, int *active) {
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_PRIMARY_CTX_GET_STATE, NULL, (uint64_t)(int64_t)dev, 0, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) {
        if (flags) *flags = (unsigned int)resp.r0;
        if (active) *active = (int)resp.r1;
    }
    return r;
}

CUAPI CUresult cuDevicePrimaryCtxSetFlags_v2(CUdevice dev, unsigned int flags) {
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_PRIMARY_CTX_SET_FLAGS, NULL, (uint64_t)(int64_t)dev, flags, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuDevicePrimaryCtxSetFlags(CUdevice dev, unsigned int flags) {
    return cuDevicePrimaryCtxSetFlags_v2(dev, flags);
}

/* ============================================================================
 * Device Memory, Pointers, Managed Memory (UVM) & Zero-Copy CMA Host Memory
 * ============================================================================ */
CUAPI CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize) {
    if (!dptr || bytesize == 0) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_MEM_ALLOC, c, bytesize, 0, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *dptr = (CUdeviceptr)resp.r0;
    return r;
}

CUAPI CUresult cuMemAlloc(CUdeviceptr *dptr, size_t bytesize) { return cuMemAlloc_v2(dptr, bytesize); }

CUAPI CUresult cuMemAllocPitch_v2(CUdeviceptr *dptr, size_t *pPitch,
                                  size_t WidthInBytes, size_t Height, unsigned int ElementSizeBytes) {
    if (!dptr || !pPitch) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_MEM_ALLOC_PITCH, c, WidthInBytes, Height, ElementSizeBytes, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) { *dptr = (CUdeviceptr)resp.r0; *pPitch = (size_t)resp.r1; }
    return r;
}

CUAPI CUresult cuMemAllocPitch(CUdeviceptr *dptr, size_t *pPitch,
                               size_t WidthInBytes, size_t Height, unsigned int ElementSizeBytes) {
    return cuMemAllocPitch_v2(dptr, pPitch, WidthInBytes, Height, ElementSizeBytes);
}

CUAPI CUresult cuMemFree_v2(CUdeviceptr dptr) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    if (!dptr) return CUDA_SUCCESS;
    (void)cuda_batch_flush();
    return rpc_u64(NV_CU_MEM_FREE, c, dptr, 0, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuMemFree(CUdeviceptr dptr) { return cuMemFree_v2(dptr); }

CUAPI CUresult cuMemGetInfo_v2(size_t *free_b, size_t *total_b) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_MEM_GET_INFO, c, 0, 0, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) {
        if (free_b) *free_b = (size_t)resp.r0;
        if (total_b) *total_b = (size_t)resp.r1;
    }
    return r;
}

CUAPI CUresult cuMemGetInfo(size_t *free_b, size_t *total_b) { return cuMemGetInfo_v2(free_b, total_b); }

CUAPI CUresult cuMemGetAddressRange_v2(CUdeviceptr *pbase, size_t *psize, CUdeviceptr dptr) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_MEM_GET_ADDR_RANGE, c, dptr, 0, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) {
        if (pbase) *pbase = (CUdeviceptr)resp.r0;
        if (psize) *psize = (size_t)resp.r1;
    }
    return r;
}

CUAPI CUresult cuMemGetAddressRange(CUdeviceptr *pbase, size_t *psize, CUdeviceptr dptr) {
    return cuMemGetAddressRange_v2(pbase, psize, dptr);
}

CUAPI CUresult cuPointerGetAttribute(void *data, int attribute, CUdeviceptr ptr) {
    if (!data) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    /* Check if ptr is a local zero-copy CMA host pointer */
    pthread_mutex_lock(&g_state_mtx);
    uint64_t hoff = 0;
    local_host_t *lh = find_host_ptr_locked((const void *)(uintptr_t)ptr, &hoff);
    CUdeviceptr devp = lh ? (lh->dev_ptr + hoff) : 0;
    pthread_mutex_unlock(&g_state_mtx);
    if (lh) {
        if (attribute == 1 /* CU_POINTER_ATTRIBUTE_CONTEXT */) {
            *(CUcontext *)data = c;
            return CUDA_SUCCESS;
        }
        if (attribute == 2 /* CU_POINTER_ATTRIBUTE_MEMORY_TYPE */) {
            *(unsigned int *)data = 1; /* CU_MEMORYTYPE_HOST */
            return CUDA_SUCCESS;
        }
        if (attribute == 3 /* CU_POINTER_ATTRIBUTE_DEVICE_POINTER */) {
            *(CUdeviceptr *)data = devp;
            return CUDA_SUCCESS;
        }
        if (attribute == 4 /* CU_POINTER_ATTRIBUTE_HOST_POINTER */) {
            *(void **)data = (void *)(uintptr_t)ptr;
            return CUDA_SUCCESS;
        }
        if (attribute == 8 /* CU_POINTER_ATTRIBUTE_IS_MANAGED */) {
            *(unsigned int *)data = 0;
            return CUDA_SUCCESS;
        }
    }
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_POINTER_GET_ATTRIBUTE, c, (uint64_t)(int64_t)attribute, ptr, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) {
        uint8_t raw[16];
        memcpy(raw, &resp.r0, 8);
        memcpy(raw + 8, &resp.r1, 8);
        uint32_t wlen = (uint32_t)resp.r2;
        if (wlen == 0 || wlen > 16U) {
            wlen = (attribute == 2 || attribute == 8 || attribute == 9) ? 4U : 8U;
        }
        memcpy(data, raw, wlen);
    }
    return r;
}

CUAPI CUresult cuPointerGetAttributes(unsigned int numAttributes, int *attributes,
                                      void **data, CUdeviceptr ptr) {
    if (numAttributes == 0) return CUDA_SUCCESS;
    if (!attributes || !data) return CUDA_ERROR_INVALID_VALUE;
    for (unsigned int i = 0; i < numAttributes; i++) {
        if (!data[i]) return CUDA_ERROR_INVALID_VALUE;
    }
    for (unsigned int i = 0; i < numAttributes; i++) {
        CUresult r = cuPointerGetAttribute(data[i], attributes[i], ptr);
        if (r != CUDA_SUCCESS) return r;
    }
    return CUDA_SUCCESS;
}

CUAPI CUresult cuMemAllocManaged(CUdeviceptr *dptr, size_t bytesize, unsigned int flags) {
    if (!dptr || bytesize == 0) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_MEM_ALLOC_MANAGED, c, bytesize, flags, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *dptr = (CUdeviceptr)resp.r0;
    return r;
}

CUAPI CUresult cuMemPrefetchAsync(CUdeviceptr devPtr, size_t count, CUdevice dstDevice, CUstream hStream) {
    if (!devPtr || count == 0) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_req req = {
        .hdr = { NV_CU_MEM_PREFETCH_ASYNC, 0, (uint64_t)(uintptr_t)c },
        .a0 = devPtr, .a1 = count, .a2 = (uint64_t)(int64_t)dstDevice,
        .a3 = (uint64_t)(uintptr_t)hStream,
    };
    return cuda_batch_enqueue_2((uint64_t)(uintptr_t)c, &req, sizeof(req), NULL, 0);
}

CUAPI CUresult cuMemPrefetchAsync_v2(CUdeviceptr dptr, size_t count, CUmemLocation location,
                                     unsigned int flags, CUstream hStream) {
    if (!dptr || count == 0) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_req req = {
        .hdr = { NV_CU_MEM_PREFETCH_ASYNC_V2, 0, (uint64_t)(uintptr_t)c },
        .a0 = dptr, .a1 = count,
        .a2 = (uint64_t)(int64_t)location.type,
        .a3 = (uint64_t)(int64_t)location.id,
        .a4 = flags,
        .a5 = (uint64_t)(uintptr_t)hStream,
    };
    return cuda_batch_enqueue_2((uint64_t)(uintptr_t)c, &req, sizeof(req), NULL, 0);
}

CUAPI CUresult cuMemAdvise(CUdeviceptr devPtr, size_t count, int advice, CUdevice device) {
    if (!devPtr || count == 0) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_MEM_ADVISE, c, devPtr, count, (uint64_t)(int64_t)advice,
                   (uint64_t)(int64_t)device, 0, 0, NULL);
}

CUAPI CUresult cuMemAdvise_v2(CUdeviceptr devPtr, size_t count, int advice, CUmemLocation location) {
    if (!devPtr || count == 0) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_MEM_ADVISE_V2, c, devPtr, count, (uint64_t)(int64_t)advice,
                   (uint64_t)(int64_t)location.type, (uint64_t)(int64_t)location.id, 0, NULL);
}

CUAPI CUresult cuMemHostAlloc(void **pp, size_t bytesize, unsigned int Flags) {
    if (!pp || bytesize == 0) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_req req = {
        .hdr = { NV_CU_MEM_HOST_ALLOC, 0, (uint64_t)(uintptr_t)c },
        .a0 = bytesize, .a1 = Flags,
    };
    struct nv_cu_host_alloc_resp resp;
    memset(&resp, 0, sizeof(resp));
    uint32_t rlen = 0;
    int rfd = -1;
    bool need_fd = (g_ram_fd < 0);
    if (cuda_rpc(&req, sizeof(req), &resp, sizeof(resp), &rlen, need_fd, need_fd ? &rfd : NULL) != 0 ||
        rlen < sizeof(resp)) {
        if (rfd >= 0) close(rfd);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    if (resp.hdr.cu_result != CUDA_SUCCESS) {
        if (rfd >= 0) close(rfd);
        return resp.hdr.cu_result;
    }
    pthread_mutex_lock(&g_state_mtx);
    if (rfd >= 0) {
        if (g_ram_fd < 0) g_ram_fd = rfd;
        else close(rfd);
    }
    int map_fd = g_ram_fd;
    pthread_mutex_unlock(&g_state_mtx);
    if (map_fd < 0) return CUDA_ERROR_OUT_OF_MEMORY;

    void *va = mmap(NULL, (size_t)resp.aligned_sz, PROT_READ | PROT_WRITE, MAP_SHARED,
                    map_fd, (off_t)resp.g_ram_off);
    if (va == MAP_FAILED) {
        rpc_u64(NV_CU_MEM_HOST_FREE, c, resp.host_id, 0, 0, 0, 0, 0, NULL);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }

    pthread_mutex_lock(&g_state_mtx);
    local_host_t *slot = NULL;
    for (int i = 0; i < MAX_LOCAL_HOSTS; i++) {
        if (!g_hosts[i].in_use) { slot = &g_hosts[i]; break; }
    }
    if (!slot) {
        pthread_mutex_unlock(&g_state_mtx);
        munmap(va, (size_t)resp.aligned_sz);
        rpc_u64(NV_CU_MEM_HOST_FREE, c, resp.host_id, 0, 0, 0, 0, 0, NULL);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    slot->in_use = true;
    slot->host_id = resp.host_id;
    slot->host_va = (uint8_t *)va;
    slot->aligned_sz = resp.aligned_sz;
    slot->req_sz = bytesize;
    slot->dev_ptr = resp.dev_ptr;
    slot->flags = Flags;
    pthread_mutex_unlock(&g_state_mtx);

    *pp = va;
    return CUDA_SUCCESS;
}

CUAPI CUresult cuMemAllocHost_v2(void **pp, size_t bytesize) {
    return cuMemHostAlloc(pp, bytesize, 0);
}

CUAPI CUresult cuMemAllocHost(void **pp, size_t bytesize) {
    return cuMemHostAlloc(pp, bytesize, 0);
}

CUAPI CUresult cuMemFreeHost(void *p) {
    if (!p) return CUDA_SUCCESS;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    (void)cuda_batch_flush();
    pthread_mutex_lock(&g_state_mtx);
    uint64_t hid = 0, asz = 0;
    void *va = NULL;
    for (int i = 0; i < MAX_LOCAL_HOSTS; i++) {
        if (g_hosts[i].in_use && g_hosts[i].host_va == (uint8_t *)p) {
            hid = g_hosts[i].host_id;
            asz = g_hosts[i].aligned_sz;
            va = g_hosts[i].host_va;
            g_hosts[i].in_use = false;
            break;
        }
    }
    pthread_mutex_unlock(&g_state_mtx);
    if (!hid) return CUDA_ERROR_INVALID_VALUE;
    munmap(va, (size_t)asz);
    return rpc_u64(NV_CU_MEM_HOST_FREE, c, hid, 0, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuMemHostGetDevicePointer_v2(CUdeviceptr *pdptr, void *p, unsigned int Flags) {
    if (!pdptr || !p || Flags != 0) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = require_ctx(NULL);
    if (r != CUDA_SUCCESS) return r;
    pthread_mutex_lock(&g_state_mtx);
    uint64_t off = 0;
    local_host_t *lh = find_host_ptr_locked(p, &off);
    CUdeviceptr dp = lh ? (lh->dev_ptr + off) : 0;
    pthread_mutex_unlock(&g_state_mtx);
    if (!lh) return CUDA_ERROR_INVALID_VALUE;
    *pdptr = dp;
    return CUDA_SUCCESS;
}

CUAPI CUresult cuMemHostGetDevicePointer(CUdeviceptr *pdptr, void *p, unsigned int Flags) {
    return cuMemHostGetDevicePointer_v2(pdptr, p, Flags);
}

CUAPI CUresult cuMemHostGetFlags(unsigned int *pFlags, void *p) {
    if (!pFlags || !p) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = require_ctx(NULL);
    if (r != CUDA_SUCCESS) return r;
    pthread_mutex_lock(&g_state_mtx);
    local_host_t *lh = find_host_ptr_locked(p, NULL);
    unsigned int fl = lh ? lh->flags : 0;
    pthread_mutex_unlock(&g_state_mtx);
    if (!lh) return CUDA_ERROR_INVALID_VALUE;
    *pFlags = fl;
    return CUDA_SUCCESS;
}

/* ============================================================================
 * 1D, 2D & 3D Memory Transfers & Memsets (with Async Batching + Sub-Tiling)
 * ============================================================================ */
static CUresult do_memcpy_h2d(CUdeviceptr dst, const void *src, size_t bytes,
                              CUstream stream, bool is_async) {
    if (bytes == 0) return CUDA_SUCCESS;
    if (!src) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;

    pthread_mutex_lock(&g_state_mtx);
    uint64_t off = 0;
    local_host_t *lh = find_host_ptr_locked(src, &off);
    bool oob = (lh != NULL && off + bytes > lh->aligned_sz);
    bool is_cma = (lh != NULL && !oob);
    uint64_t hid = is_cma ? lh->host_id : 0;
    pthread_mutex_unlock(&g_state_mtx);
    if (oob) return CUDA_ERROR_INVALID_VALUE;

    if (is_cma) {
        struct nv_cu_memcpy_req mr = {
            .hdr = { NV_CU_MEMCPY_H2D, (is_async ? NV_CU_COPY_FLAG_ASYNC : 0U) | NV_CU_COPY_FLAG_CMA_HOST,
                     (uint64_t)(uintptr_t)c },
            .dst = dst, .src = hid, .host_off = off, .size = bytes,
            .stream_id = (uint64_t)(uintptr_t)stream,
        };
        if (is_async) {
            return cuda_batch_enqueue_2((uint64_t)(uintptr_t)c, &mr, sizeof(mr), NULL, 0);
        }
        struct nv_cu_u64_resp resp;
        uint32_t rlen = 0;
        if (cuda_rpc(&mr, sizeof(mr), &resp, sizeof(resp), &rlen, false, NULL) != 0)
            return CUDA_ERROR_UNKNOWN;
        return resp.hdr.cu_result;
    }

    if (is_async && bytes <= NV_CUDA_BATCH_INLINE_H2D_MAX) {
        struct nv_cu_memcpy_req mr = {
            .hdr = { NV_CU_MEMCPY_H2D, NV_CU_COPY_FLAG_ASYNC, (uint64_t)(uintptr_t)c },
            .dst = dst, .src = 0, .host_off = 0, .size = bytes,
            .stream_id = (uint64_t)(uintptr_t)stream,
        };
        return cuda_batch_enqueue_2((uint64_t)(uintptr_t)c, &mr, sizeof(mr), src, (uint32_t)bytes);
    }

    size_t done = 0;
    while (done < bytes) {
        size_t chunk = bytes - done;
        if (chunk > NV_CUDA_MAX_INLINE_COPY) chunk = NV_CUDA_MAX_INLINE_COPY;
        size_t pkt_sz = sizeof(struct nv_cu_memcpy_req) + chunk;
        uint8_t stack_buf[65536];
        uint8_t *pkt = (pkt_sz <= sizeof(stack_buf)) ? stack_buf : (uint8_t *)malloc(pkt_sz);
        if (!pkt) return CUDA_ERROR_OUT_OF_MEMORY;
        struct nv_cu_memcpy_req mr = {
            .hdr = { NV_CU_MEMCPY_H2D, is_async ? NV_CU_COPY_FLAG_ASYNC : 0U, (uint64_t)(uintptr_t)c },
            .dst = dst + done, .src = 0, .host_off = 0, .size = chunk,
            .stream_id = (uint64_t)(uintptr_t)stream,
        };
        memcpy(pkt, &mr, sizeof(mr));
        memcpy(pkt + sizeof(mr), (const uint8_t *)src + done, chunk);
        struct nv_cu_u64_resp resp;
        uint32_t rlen = 0;
        int rc = cuda_rpc(pkt, (uint32_t)pkt_sz, &resp, sizeof(resp), &rlen, false, NULL);
        if (pkt != stack_buf) free(pkt);
        if (rc != 0) return CUDA_ERROR_UNKNOWN;
        if (resp.hdr.cu_result != CUDA_SUCCESS) return resp.hdr.cu_result;
        done += chunk;
    }
    return CUDA_SUCCESS;
}

static CUresult do_memcpy_d2h(void *dst, CUdeviceptr src, size_t bytes,
                              CUstream stream, bool is_async) {
    if (bytes == 0) return CUDA_SUCCESS;
    if (!dst) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;

    pthread_mutex_lock(&g_state_mtx);
    uint64_t off = 0;
    local_host_t *lh = find_host_ptr_locked(dst, &off);
    bool oob = (lh != NULL && off + bytes > lh->aligned_sz);
    bool is_cma = (lh != NULL && !oob);
    uint64_t hid = is_cma ? lh->host_id : 0;
    pthread_mutex_unlock(&g_state_mtx);
    if (oob) return CUDA_ERROR_INVALID_VALUE;

    if (is_cma) {
        struct nv_cu_memcpy_req mr = {
            .hdr = { NV_CU_MEMCPY_D2H, (is_async ? NV_CU_COPY_FLAG_ASYNC : 0U) | NV_CU_COPY_FLAG_CMA_HOST,
                     (uint64_t)(uintptr_t)c },
            .dst = hid, .src = src, .host_off = off, .size = bytes,
            .stream_id = (uint64_t)(uintptr_t)stream,
        };
        struct nv_cu_u64_resp resp;
        uint32_t rlen = 0;
        if (cuda_rpc(&mr, sizeof(mr), &resp, sizeof(resp), &rlen, false, NULL) != 0)
            return CUDA_ERROR_UNKNOWN;
        return consume_sticky_or(resp.hdr.cu_result);
    }

    size_t done = 0;
    while (done < bytes) {
        size_t chunk = bytes - done;
        if (chunk > NV_CUDA_MAX_INLINE_COPY) chunk = NV_CUDA_MAX_INLINE_COPY;
        size_t rcap = sizeof(struct nv_cuda_resp_hdr) + chunk;
        uint8_t stack_buf[65536];
        uint8_t *rbuf = (rcap <= sizeof(stack_buf)) ? stack_buf : (uint8_t *)malloc(rcap);
        if (!rbuf) return CUDA_ERROR_OUT_OF_MEMORY;
        struct nv_cu_memcpy_req mr = {
            .hdr = { NV_CU_MEMCPY_D2H, is_async ? NV_CU_COPY_FLAG_ASYNC : 0U, (uint64_t)(uintptr_t)c },
            .dst = 0, .src = src + done, .host_off = 0, .size = chunk,
            .stream_id = (uint64_t)(uintptr_t)stream,
        };
        uint32_t rlen = 0;
        int rc = cuda_rpc(&mr, sizeof(mr), rbuf, (uint32_t)rcap, &rlen, false, NULL);
        if (rc != 0 || rlen < sizeof(struct nv_cuda_resp_hdr)) {
            if (rbuf != stack_buf) free(rbuf);
            return CUDA_ERROR_UNKNOWN;
        }
        struct nv_cuda_resp_hdr rh;
        memcpy(&rh, rbuf, sizeof(rh));
        if (rh.cu_result == CUDA_SUCCESS && rlen >= sizeof(rh) + chunk) {
            memcpy((uint8_t *)dst + done, rbuf + sizeof(rh), chunk);
        }
        if (rbuf != stack_buf) free(rbuf);
        if (rh.cu_result != CUDA_SUCCESS) return rh.cu_result;
        done += chunk;
    }
    return consume_sticky_or(CUDA_SUCCESS);
}

CUAPI CUresult cuMemcpyHtoD_v2(CUdeviceptr dst, const void *src, size_t bytes) {
    return do_memcpy_h2d(dst, src, bytes, NULL, false);
}
CUAPI CUresult cuMemcpyHtoD(CUdeviceptr dst, const void *src, size_t bytes) {
    return do_memcpy_h2d(dst, src, bytes, NULL, false);
}
CUAPI CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr dst, const void *src, size_t bytes, CUstream s) {
    return do_memcpy_h2d(dst, src, bytes, s, true);
}
CUAPI CUresult cuMemcpyHtoDAsync(CUdeviceptr dst, const void *src, size_t bytes, CUstream s) {
    return do_memcpy_h2d(dst, src, bytes, s, true);
}

CUAPI CUresult cuMemcpyDtoH_v2(void *dst, CUdeviceptr src, size_t bytes) {
    return do_memcpy_d2h(dst, src, bytes, NULL, false);
}
CUAPI CUresult cuMemcpyDtoH(void *dst, CUdeviceptr src, size_t bytes) {
    return do_memcpy_d2h(dst, src, bytes, NULL, false);
}
CUAPI CUresult cuMemcpyDtoHAsync_v2(void *dst, CUdeviceptr src, size_t bytes, CUstream s) {
    return do_memcpy_d2h(dst, src, bytes, s, true);
}
CUAPI CUresult cuMemcpyDtoHAsync(void *dst, CUdeviceptr src, size_t bytes, CUstream s) {
    return do_memcpy_d2h(dst, src, bytes, s, true);
}

CUAPI CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr dst, CUdeviceptr src, size_t bytes, CUstream s) {
    if (bytes == 0) return CUDA_SUCCESS;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_memcpy_req mr = {
        .hdr = { NV_CU_MEMCPY_D2D, NV_CU_COPY_FLAG_ASYNC, (uint64_t)(uintptr_t)c },
        .dst = dst, .src = src, .size = bytes, .stream_id = (uint64_t)(uintptr_t)s,
    };
    return cuda_batch_enqueue_2((uint64_t)(uintptr_t)c, &mr, sizeof(mr), NULL, 0);
}
CUAPI CUresult cuMemcpyDtoDAsync(CUdeviceptr dst, CUdeviceptr src, size_t bytes, CUstream s) {
    return cuMemcpyDtoDAsync_v2(dst, src, bytes, s);
}
CUAPI CUresult cuMemcpyDtoD_v2(CUdeviceptr dst, CUdeviceptr src, size_t bytes) {
    if (bytes == 0) return CUDA_SUCCESS;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_memcpy_req mr = {
        .hdr = { NV_CU_MEMCPY_D2D, 0, (uint64_t)(uintptr_t)c },
        .dst = dst, .src = src, .size = bytes,
    };
    struct nv_cu_u64_resp resp;
    uint32_t rlen = 0;
    if (cuda_rpc(&mr, sizeof(mr), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_UNKNOWN;
    return resp.hdr.cu_result;
}
CUAPI CUresult cuMemcpyDtoD(CUdeviceptr dst, CUdeviceptr src, size_t bytes) {
    return cuMemcpyDtoD_v2(dst, src, bytes);
}

/* Generic 1D peer/unified cuMemcpy & cuMemcpyAsync */
CUAPI CUresult cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount) {
    return cuMemcpyDtoD_v2(dst, src, ByteCount);
}
CUAPI CUresult cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount, CUstream hStream) {
    return cuMemcpyDtoDAsync_v2(dst, src, ByteCount, hStream);
}

/* 2D Memory Copy (HOST / CMA / DEVICE / ARRAY, aligned & unaligned, sync & async, row-chunked) */
static CUresult do_memcpy_2d_tile(CUcontext c, const CUDA_MEMCPY2D *p,
                                  size_t row_off, size_t rows,
                                  CUstream stream, bool is_async, bool unaligned) {
    size_t w = p->WidthInBytes;
    size_t flat_sz = w * rows;
    size_t spitch = p->srcPitch ? p->srcPitch : w;
    size_t dpitch = p->dstPitch ? p->dstPitch : w;

    if (p->srcMemoryType == 1 && p->dstMemoryType == 1) {
        if (!p->srcHost || !p->dstHost) return CUDA_ERROR_INVALID_VALUE;
        for (size_t y = 0; y < rows; y++) {
            const uint8_t *srow = (const uint8_t *)p->srcHost + (p->srcY + row_off + y) * spitch + p->srcXInBytes;
            uint8_t *drow = (uint8_t *)p->dstHost + (p->dstY + row_off + y) * dpitch + p->dstXInBytes;
            memcpy(drow, srow, w);
        }
        return CUDA_SUCCESS;
    }

    struct nv_cu_memcpy2d_req m2;
    memset(&m2, 0, sizeof(m2));
    m2.hdr.fn = unaligned ? NV_CU_MEMCPY_2D_UNALIGNED : NV_CU_MEMCPY_2D;
    m2.hdr.flags = is_async ? NV_CU_COPY_FLAG_ASYNC : 0U;
    m2.hdr.ctx_id = (uint64_t)(uintptr_t)c;
    m2.src_mem_type = (uint32_t)p->srcMemoryType;
    m2.dst_mem_type = (uint32_t)p->dstMemoryType;
    m2.src_x_bytes = p->srcXInBytes;
    m2.src_y = p->srcY + row_off;
    m2.dst_x_bytes = p->dstXInBytes;
    m2.dst_y = p->dstY + row_off;
    m2.src_pitch = p->srcPitch;
    m2.dst_pitch = p->dstPitch;
    m2.width_bytes = w;
    m2.height = rows;
    m2.stream_id = (uint64_t)(uintptr_t)stream;

    if (p->srcMemoryType == 3) {
        if (!p->srcArray) return CUDA_ERROR_INVALID_VALUE;
        m2.src_ptr = (uint64_t)(uintptr_t)p->srcArray;
    } else if (p->srcMemoryType == 2 || p->srcMemoryType == 4) {
        m2.src_ptr = p->srcDevice;
    } else if (p->srcMemoryType == 1) {
        if (!p->srcHost) return CUDA_ERROR_INVALID_VALUE;
    } else {
        return CUDA_ERROR_INVALID_VALUE;
    }

    if (p->dstMemoryType == 3) {
        if (!p->dstArray) return CUDA_ERROR_INVALID_VALUE;
        m2.dst_ptr = (uint64_t)(uintptr_t)p->dstArray;
    } else if (p->dstMemoryType == 2 || p->dstMemoryType == 4) {
        m2.dst_ptr = p->dstDevice;
    } else if (p->dstMemoryType == 1) {
        if (!p->dstHost) return CUDA_ERROR_INVALID_VALUE;
    } else {
        return CUDA_ERROR_INVALID_VALUE;
    }

    /* Pack inline HOST src if needed */
    uint8_t *req_pkt = NULL;
    uint32_t req_len = (uint32_t)sizeof(m2);
    if (p->srcMemoryType == 1) {
        req_len = (uint32_t)(sizeof(m2) + flat_sz);
        req_pkt = (uint8_t *)malloc(req_len);
        if (!req_pkt) return CUDA_ERROR_OUT_OF_MEMORY;
        m2.src_x_bytes = 0;
        m2.src_y = 0;
        m2.src_pitch = w;
        memcpy(req_pkt, &m2, sizeof(m2));
        uint8_t *pay = req_pkt + sizeof(m2);
        for (size_t y = 0; y < rows; y++) {
            const uint8_t *srow = (const uint8_t *)p->srcHost + (p->srcY + row_off + y) * spitch + p->srcXInBytes;
            memcpy(pay + y * w, srow, w);
        }
    }

    if (p->dstMemoryType == 1) {
        size_t rcap = sizeof(struct nv_cuda_resp_hdr) + flat_sz;
        uint8_t *rbuf = (uint8_t *)malloc(rcap);
        if (!rbuf) { free(req_pkt); return CUDA_ERROR_OUT_OF_MEMORY; }
        uint32_t rlen = 0;
        int rc = cuda_rpc(req_pkt ? (const void *)req_pkt : (const void *)&m2, req_len,
                          rbuf, (uint32_t)rcap, &rlen, false, NULL);
        free(req_pkt);
        if (rc != 0 || rlen < sizeof(struct nv_cuda_resp_hdr)) { free(rbuf); return CUDA_ERROR_UNKNOWN; }
        struct nv_cuda_resp_hdr rh;
        memcpy(&rh, rbuf, sizeof(rh));
        if (rh.cu_result == CUDA_SUCCESS && rlen >= sizeof(rh) + flat_sz) {
            const uint8_t *src_pay = rbuf + sizeof(rh);
            for (size_t y = 0; y < rows; y++) {
                uint8_t *drow = (uint8_t *)p->dstHost + (p->dstY + row_off + y) * dpitch + p->dstXInBytes;
                memcpy(drow, src_pay + y * w, w);
            }
        }
        free(rbuf);
        return rh.cu_result;
    }

    struct nv_cu_u64_resp resp;
    memset(&resp, 0, sizeof(resp));
    uint32_t rlen = 0;
    int rc = cuda_rpc(req_pkt ? (const void *)req_pkt : (const void *)&m2, req_len,
                      &resp, sizeof(resp), &rlen, false, NULL);
    free(req_pkt);
    if (rc != 0 || rlen < sizeof(struct nv_cuda_resp_hdr)) return CUDA_ERROR_UNKNOWN;
    return resp.hdr.cu_result;
}

static CUresult do_memcpy_2d(const CUDA_MEMCPY2D *pCopy, CUstream stream, bool is_async, bool unaligned) {
    if (!pCopy) return CUDA_ERROR_INVALID_VALUE;
    if (pCopy->WidthInBytes == 0 || pCopy->Height == 0) return CUDA_SUCCESS;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;

    bool has_host = (pCopy->srcMemoryType == 1 || pCopy->dstMemoryType == 1) &&
                    !(pCopy->srcMemoryType == 1 && pCopy->dstMemoryType == 1);
    if (has_host && pCopy->WidthInBytes > NV_CUDA_MAX_INLINE_COPY) return CUDA_ERROR_INVALID_VALUE;

    size_t max_rows = has_host ? (NV_CUDA_MAX_INLINE_COPY / pCopy->WidthInBytes) : pCopy->Height;
    if (max_rows == 0) max_rows = 1;

    size_t row_off = 0;
    while (row_off < pCopy->Height) {
        size_t rows = pCopy->Height - row_off;
        if (rows > max_rows) rows = max_rows;
        r = do_memcpy_2d_tile(c, pCopy, row_off, rows, stream, is_async, unaligned);
        if (r != CUDA_SUCCESS) return r;
        row_off += rows;
    }
    return CUDA_SUCCESS;
}

CUAPI CUresult cuMemcpy2D_v2(const CUDA_MEMCPY2D *pCopy) {
    return do_memcpy_2d(pCopy, NULL, false, false);
}
CUAPI CUresult cuMemcpy2D(const CUDA_MEMCPY2D *pCopy) {
    return do_memcpy_2d(pCopy, NULL, false, false);
}
CUAPI CUresult cuMemcpy2DUnaligned_v2(const CUDA_MEMCPY2D *pCopy) {
    return do_memcpy_2d(pCopy, NULL, false, true);
}
CUAPI CUresult cuMemcpy2DUnaligned(const CUDA_MEMCPY2D *pCopy) {
    return do_memcpy_2d(pCopy, NULL, false, true);
}
CUAPI CUresult cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D *pCopy, CUstream hStream) {
    return do_memcpy_2d(pCopy, hStream, true, false);
}
CUAPI CUresult cuMemcpy2DAsync(const CUDA_MEMCPY2D *pCopy, CUstream hStream) {
    return do_memcpy_2d(pCopy, hStream, true, false);
}

/* 3D Memory Copy (HOST / DEVICE / 3D ARRAY, sync & async, slice-chunked) */
static CUresult do_memcpy_3d_slices(CUcontext c, const CUDA_MEMCPY3D *p,
                                    size_t z_off, size_t z_cnt,
                                    CUstream stream, bool is_async) {
    size_t w = p->WidthInBytes;
    size_t h = p->Height;
    size_t flat_sz = w * h * z_cnt;
    size_t spitch = p->srcPitch ? p->srcPitch : w;
    size_t sheight = p->srcHeight ? p->srcHeight : h;
    size_t dpitch = p->dstPitch ? p->dstPitch : w;
    size_t dheight = p->dstHeight ? p->dstHeight : h;

    if (p->srcMemoryType == 1 && p->dstMemoryType == 1) {
        if (!p->srcHost || !p->dstHost) return CUDA_ERROR_INVALID_VALUE;
        for (size_t z = 0; z < z_cnt; z++) {
            for (size_t y = 0; y < h; y++) {
                const uint8_t *srow = (const uint8_t *)p->srcHost +
                    ((p->srcZ + z_off + z) * sheight + (p->srcY + y)) * spitch + p->srcXInBytes;
                uint8_t *drow = (uint8_t *)p->dstHost +
                    ((p->dstZ + z_off + z) * dheight + (p->dstY + y)) * dpitch + p->dstXInBytes;
                memcpy(drow, srow, w);
            }
        }
        return CUDA_SUCCESS;
    }

    struct nv_cu_memcpy3d_req m3;
    memset(&m3, 0, sizeof(m3));
    m3.hdr.fn = NV_CU_MEMCPY_3D;
    m3.hdr.flags = is_async ? NV_CU_COPY_FLAG_ASYNC : 0U;
    m3.hdr.ctx_id = (uint64_t)(uintptr_t)c;
    m3.src_mem_type = (uint32_t)p->srcMemoryType;
    m3.dst_mem_type = (uint32_t)p->dstMemoryType;
    m3.src_x_bytes = p->srcXInBytes;
    m3.src_y = p->srcY;
    m3.src_z = p->srcZ + z_off;
    m3.src_lod = p->srcLOD;
    m3.dst_x_bytes = p->dstXInBytes;
    m3.dst_y = p->dstY;
    m3.dst_z = p->dstZ + z_off;
    m3.dst_lod = p->dstLOD;
    m3.src_pitch = p->srcPitch;
    m3.src_height = p->srcHeight;
    m3.dst_pitch = p->dstPitch;
    m3.dst_height = p->dstHeight;
    m3.width_bytes = w;
    m3.height = h;
    m3.depth = z_cnt;
    m3.stream_id = (uint64_t)(uintptr_t)stream;

    if (p->srcMemoryType == 3) {
        if (!p->srcArray) return CUDA_ERROR_INVALID_VALUE;
        m3.src_ptr = (uint64_t)(uintptr_t)p->srcArray;
    } else if (p->srcMemoryType == 2 || p->srcMemoryType == 4) {
        m3.src_ptr = p->srcDevice;
    } else if (p->srcMemoryType == 1) {
        if (!p->srcHost) return CUDA_ERROR_INVALID_VALUE;
    } else {
        return CUDA_ERROR_INVALID_VALUE;
    }

    if (p->dstMemoryType == 3) {
        if (!p->dstArray) return CUDA_ERROR_INVALID_VALUE;
        m3.dst_ptr = (uint64_t)(uintptr_t)p->dstArray;
    } else if (p->dstMemoryType == 2 || p->dstMemoryType == 4) {
        m3.dst_ptr = p->dstDevice;
    } else if (p->dstMemoryType == 1) {
        if (!p->dstHost) return CUDA_ERROR_INVALID_VALUE;
    } else {
        return CUDA_ERROR_INVALID_VALUE;
    }

    uint8_t *req_pkt = NULL;
    uint32_t req_len = (uint32_t)sizeof(m3);
    if (p->srcMemoryType == 1) {
        req_len = (uint32_t)(sizeof(m3) + flat_sz);
        req_pkt = (uint8_t *)malloc(req_len);
        if (!req_pkt) return CUDA_ERROR_OUT_OF_MEMORY;
        m3.src_x_bytes = 0;
        m3.src_y = 0;
        m3.src_z = 0;
        m3.src_pitch = w;
        m3.src_height = h;
        memcpy(req_pkt, &m3, sizeof(m3));
        uint8_t *pay = req_pkt + sizeof(m3);
        for (size_t z = 0; z < z_cnt; z++) {
            for (size_t y = 0; y < h; y++) {
                const uint8_t *srow = (const uint8_t *)p->srcHost +
                    ((p->srcZ + z_off + z) * sheight + (p->srcY + y)) * spitch + p->srcXInBytes;
                memcpy(pay + (z * h + y) * w, srow, w);
            }
        }
    }

    if (p->dstMemoryType == 1) {
        size_t rcap = sizeof(struct nv_cuda_resp_hdr) + flat_sz;
        uint8_t *rbuf = (uint8_t *)malloc(rcap);
        if (!rbuf) { free(req_pkt); return CUDA_ERROR_OUT_OF_MEMORY; }
        uint32_t rlen = 0;
        int rc = cuda_rpc(req_pkt ? (const void *)req_pkt : (const void *)&m3, req_len,
                          rbuf, (uint32_t)rcap, &rlen, false, NULL);
        free(req_pkt);
        if (rc != 0 || rlen < sizeof(struct nv_cuda_resp_hdr)) { free(rbuf); return CUDA_ERROR_UNKNOWN; }
        struct nv_cuda_resp_hdr rh;
        memcpy(&rh, rbuf, sizeof(rh));
        if (rh.cu_result == CUDA_SUCCESS && rlen >= sizeof(rh) + flat_sz) {
            const uint8_t *src_pay = rbuf + sizeof(rh);
            for (size_t z = 0; z < z_cnt; z++) {
                for (size_t y = 0; y < h; y++) {
                    uint8_t *drow = (uint8_t *)p->dstHost +
                        ((p->dstZ + z_off + z) * dheight + (p->dstY + y)) * dpitch + p->dstXInBytes;
                    memcpy(drow, src_pay + (z * h + y) * w, w);
                }
            }
        }
        free(rbuf);
        return rh.cu_result;
    }

    struct nv_cu_u64_resp resp;
    memset(&resp, 0, sizeof(resp));
    uint32_t rlen = 0;
    int rc = cuda_rpc(req_pkt ? (const void *)req_pkt : (const void *)&m3, req_len,
                      &resp, sizeof(resp), &rlen, false, NULL);
    free(req_pkt);
    if (rc != 0 || rlen < sizeof(struct nv_cuda_resp_hdr)) return CUDA_ERROR_UNKNOWN;
    return resp.hdr.cu_result;
}

static CUresult do_memcpy_3d(const CUDA_MEMCPY3D *pCopy, CUstream stream, bool is_async) {
    if (!pCopy) return CUDA_ERROR_INVALID_VALUE;
    if (pCopy->WidthInBytes == 0 || pCopy->Height == 0 || pCopy->Depth == 0) return CUDA_SUCCESS;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;

    bool has_host = (pCopy->srcMemoryType == 1 || pCopy->dstMemoryType == 1) &&
                    !(pCopy->srcMemoryType == 1 && pCopy->dstMemoryType == 1);
    size_t slice_sz = pCopy->WidthInBytes * pCopy->Height;
    if (has_host && slice_sz > NV_CUDA_MAX_INLINE_COPY) return CUDA_ERROR_INVALID_VALUE;

    size_t max_slices = has_host ? (NV_CUDA_MAX_INLINE_COPY / slice_sz) : pCopy->Depth;
    if (max_slices == 0) max_slices = 1;

    size_t z_off = 0;
    while (z_off < pCopy->Depth) {
        size_t z_cnt = pCopy->Depth - z_off;
        if (z_cnt > max_slices) z_cnt = max_slices;
        r = do_memcpy_3d_slices(c, pCopy, z_off, z_cnt, stream, is_async);
        if (r != CUDA_SUCCESS) return r;
        z_off += z_cnt;
    }
    return CUDA_SUCCESS;
}

CUAPI CUresult cuMemcpy3D_v2(const CUDA_MEMCPY3D *pCopy) {
    return do_memcpy_3d(pCopy, NULL, false);
}
CUAPI CUresult cuMemcpy3D(const CUDA_MEMCPY3D *pCopy) {
    return do_memcpy_3d(pCopy, NULL, false);
}
CUAPI CUresult cuMemcpy3DAsync_v2(const CUDA_MEMCPY3D *pCopy, CUstream hStream) {
    return do_memcpy_3d(pCopy, hStream, true);
}
CUAPI CUresult cuMemcpy3DAsync(const CUDA_MEMCPY3D *pCopy, CUstream hStream) {
    return do_memcpy_3d(pCopy, hStream, true);
}

static CUresult do_memset(uint32_t fn, CUdeviceptr dst, uint32_t val, size_t count,
                          CUstream s, bool is_async) {
    if (count == 0) return CUDA_SUCCESS;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_memset_req mr = {
        .hdr = { fn, 0, (uint64_t)(uintptr_t)c },
        .dst = dst, .count = count, .stream_id = (uint64_t)(uintptr_t)s,
        .value = val, .is_async = is_async ? 1U : 0U,
    };
    if (is_async) {
        return cuda_batch_enqueue_2((uint64_t)(uintptr_t)c, &mr, sizeof(mr), NULL, 0);
    }
    struct nv_cu_u64_resp resp;
    uint32_t rlen = 0;
    if (cuda_rpc(&mr, sizeof(mr), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_UNKNOWN;
    return resp.hdr.cu_result;
}

CUAPI CUresult cuMemsetD8_v2(CUdeviceptr dst, unsigned char uc, size_t N) {
    return do_memset(NV_CU_MEMSET_D8, dst, uc, N, NULL, false);
}
CUAPI CUresult cuMemsetD8(CUdeviceptr dst, unsigned char uc, size_t N) { return cuMemsetD8_v2(dst, uc, N); }
CUAPI CUresult cuMemsetD8Async(CUdeviceptr dst, unsigned char uc, size_t N, CUstream s) {
    return do_memset(NV_CU_MEMSET_D8, dst, uc, N, s, true);
}
CUAPI CUresult cuMemsetD16_v2(CUdeviceptr dst, unsigned short us, size_t N) {
    return do_memset(NV_CU_MEMSET_D16, dst, us, N, NULL, false);
}
CUAPI CUresult cuMemsetD16(CUdeviceptr dst, unsigned short us, size_t N) { return cuMemsetD16_v2(dst, us, N); }
CUAPI CUresult cuMemsetD16Async(CUdeviceptr dst, unsigned short us, size_t N, CUstream s) {
    return do_memset(NV_CU_MEMSET_D16, dst, us, N, s, true);
}
CUAPI CUresult cuMemsetD32_v2(CUdeviceptr dst, unsigned int ui, size_t N) {
    return do_memset(NV_CU_MEMSET_D32, dst, ui, N, NULL, false);
}
CUAPI CUresult cuMemsetD32(CUdeviceptr dst, unsigned int ui, size_t N) { return cuMemsetD32_v2(dst, ui, N); }
CUAPI CUresult cuMemsetD32Async(CUdeviceptr dst, unsigned int ui, size_t N, CUstream s) {
    return do_memset(NV_CU_MEMSET_D32, dst, ui, N, s, true);
}

/* ============================================================================
 * CUDA Arrays, Mipmapped Arrays & Bindless Texture Objects (Blender Cycles)
 * ============================================================================ */
CUAPI CUresult cuArrayCreate_v2(CUarray *pHandle, const CUDA_ARRAY_DESCRIPTOR *pAllocateArray) {
    if (!pHandle || !pAllocateArray) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_array_req ar = {
        .hdr = { NV_CU_ARRAY_CREATE, 0, (uint64_t)(uintptr_t)c },
        .width = pAllocateArray->Width,
        .height = pAllocateArray->Height,
        .format = pAllocateArray->Format,
        .num_channels = pAllocateArray->NumChannels,
    };
    struct nv_cu_u64_resp resp;
    uint32_t rlen = 0;
    if (cuda_rpc(&ar, sizeof(ar), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_UNKNOWN;
    if (resp.hdr.cu_result == CUDA_SUCCESS) *pHandle = (CUarray)(uintptr_t)resp.r0;
    return resp.hdr.cu_result;
}
CUAPI CUresult cuArrayCreate(CUarray *pHandle, const CUDA_ARRAY_DESCRIPTOR *pAllocateArray) {
    return cuArrayCreate_v2(pHandle, pAllocateArray);
}

CUAPI CUresult cuArrayGetDescriptor_v2(CUDA_ARRAY_DESCRIPTOR *pArrayDescriptor, CUarray hArray) {
    if (!pArrayDescriptor || !hArray) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_req req = {
        .hdr = { NV_CU_ARRAY_GET_DESC, 0, (uint64_t)(uintptr_t)c },
        .a0 = (uint64_t)(uintptr_t)hArray,
    };
    struct nv_cu_array_resp resp;
    memset(&resp, 0, sizeof(resp));
    uint32_t rlen = 0;
    if (cuda_rpc(&req, sizeof(req), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_UNKNOWN;
    if (resp.hdr.cu_result == CUDA_SUCCESS) {
        pArrayDescriptor->Width = (size_t)resp.width;
        pArrayDescriptor->Height = (size_t)resp.height;
        pArrayDescriptor->Format = resp.format;
        pArrayDescriptor->NumChannels = resp.num_channels;
    }
    return resp.hdr.cu_result;
}
CUAPI CUresult cuArrayGetDescriptor(CUDA_ARRAY_DESCRIPTOR *pArrayDescriptor, CUarray hArray) {
    return cuArrayGetDescriptor_v2(pArrayDescriptor, hArray);
}

CUAPI CUresult cuArray3DCreate_v2(CUarray *pHandle, const CUDA_ARRAY3D_DESCRIPTOR *pAllocateArray) {
    if (!pHandle || !pAllocateArray) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_array_req ar = {
        .hdr = { NV_CU_ARRAY3D_CREATE, 0, (uint64_t)(uintptr_t)c },
        .width = pAllocateArray->Width,
        .height = pAllocateArray->Height,
        .depth = pAllocateArray->Depth,
        .format = pAllocateArray->Format,
        .num_channels = pAllocateArray->NumChannels,
        .array_flags = pAllocateArray->Flags,
    };
    struct nv_cu_u64_resp resp;
    uint32_t rlen = 0;
    if (cuda_rpc(&ar, sizeof(ar), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_UNKNOWN;
    if (resp.hdr.cu_result == CUDA_SUCCESS) *pHandle = (CUarray)(uintptr_t)resp.r0;
    return resp.hdr.cu_result;
}
CUAPI CUresult cuArray3DCreate(CUarray *pHandle, const CUDA_ARRAY3D_DESCRIPTOR *pAllocateArray) {
    return cuArray3DCreate_v2(pHandle, pAllocateArray);
}

CUAPI CUresult cuArray3DGetDescriptor_v2(CUDA_ARRAY3D_DESCRIPTOR *pArrayDescriptor, CUarray hArray) {
    if (!pArrayDescriptor || !hArray) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_req req = {
        .hdr = { NV_CU_ARRAY3D_GET_DESC, 0, (uint64_t)(uintptr_t)c },
        .a0 = (uint64_t)(uintptr_t)hArray,
    };
    struct nv_cu_array_resp resp;
    memset(&resp, 0, sizeof(resp));
    uint32_t rlen = 0;
    if (cuda_rpc(&req, sizeof(req), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_UNKNOWN;
    if (resp.hdr.cu_result == CUDA_SUCCESS) {
        pArrayDescriptor->Width = (size_t)resp.width;
        pArrayDescriptor->Height = (size_t)resp.height;
        pArrayDescriptor->Depth = (size_t)resp.depth;
        pArrayDescriptor->Format = resp.format;
        pArrayDescriptor->NumChannels = resp.num_channels;
        pArrayDescriptor->Flags = resp.array_flags;
    }
    return resp.hdr.cu_result;
}
CUAPI CUresult cuArray3DGetDescriptor(CUDA_ARRAY3D_DESCRIPTOR *pArrayDescriptor, CUarray hArray) {
    return cuArray3DGetDescriptor_v2(pArrayDescriptor, hArray);
}

CUAPI CUresult cuArrayDestroy(CUarray hArray) {
    if (!hArray) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_ARRAY_DESTROY, c, (uint64_t)(uintptr_t)hArray, 0, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuMipmappedArrayCreate(CUmipmappedArray *pHandle,
                                      const CUDA_ARRAY3D_DESCRIPTOR *pMipmappedArrayDesc,
                                      unsigned int numMipmapLevels) {
    if (!pHandle || !pMipmappedArrayDesc || numMipmapLevels == 0) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_array_req ar = {
        .hdr = { NV_CU_MIPMAPPED_ARRAY_CREATE, 0, (uint64_t)(uintptr_t)c },
        .width = pMipmappedArrayDesc->Width,
        .height = pMipmappedArrayDesc->Height,
        .depth = pMipmappedArrayDesc->Depth,
        .format = pMipmappedArrayDesc->Format,
        .num_channels = pMipmappedArrayDesc->NumChannels,
        .array_flags = pMipmappedArrayDesc->Flags,
        .num_mipmap_levels = numMipmapLevels,
    };
    struct nv_cu_u64_resp resp;
    uint32_t rlen = 0;
    if (cuda_rpc(&ar, sizeof(ar), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_UNKNOWN;
    if (resp.hdr.cu_result == CUDA_SUCCESS) *pHandle = (CUmipmappedArray)(uintptr_t)resp.r0;
    return resp.hdr.cu_result;
}

CUAPI CUresult cuMipmappedArrayGetLevel(CUarray *pLevelArray,
                                        CUmipmappedArray hMipmappedArray,
                                        unsigned int level) {
    if (!pLevelArray || !hMipmappedArray) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_MIPMAPPED_ARRAY_GET_LEVEL, c, (uint64_t)(uintptr_t)hMipmappedArray,
                level, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *pLevelArray = (CUarray)(uintptr_t)resp.r0;
    return r;
}

CUAPI CUresult cuMipmappedArrayDestroy(CUmipmappedArray hMipmappedArray) {
    if (!hMipmappedArray) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_MIPMAPPED_ARRAY_DESTROY, c, (uint64_t)(uintptr_t)hMipmappedArray, 0, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuTexObjectCreate(CUtexObject *pTexObject,
                                 const CUDA_RESOURCE_DESC *pResDesc,
                                 const CUDA_TEXTURE_DESC *pTexDesc,
                                 const CUDA_RESOURCE_VIEW_DESC *pResViewDesc) {
    if (!pTexObject || !pResDesc || !pTexDesc) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;

    struct nv_cu_tex_create_req tr;
    memset(&tr, 0, sizeof(tr));
    tr.hdr.fn = NV_CU_TEX_OBJECT_CREATE;
    tr.hdr.ctx_id = (uint64_t)(uintptr_t)c;

    tr.res.res_type = pResDesc->resType;
    tr.res.flags = pResDesc->flags;
    switch (pResDesc->resType) {
    case 0:
        tr.res.handle_or_devptr = (uint64_t)(uintptr_t)pResDesc->res.array.hArray;
        break;
    case 1:
        tr.res.handle_or_devptr = (uint64_t)(uintptr_t)pResDesc->res.mipmap.hMipmappedArray;
        break;
    case 2:
        tr.res.handle_or_devptr = pResDesc->res.linear.devPtr;
        tr.res.format = pResDesc->res.linear.format;
        tr.res.num_channels = pResDesc->res.linear.numChannels;
        tr.res.size_or_width = pResDesc->res.linear.sizeInBytes;
        break;
    case 3:
        tr.res.handle_or_devptr = pResDesc->res.pitch2D.devPtr;
        tr.res.format = pResDesc->res.pitch2D.format;
        tr.res.num_channels = pResDesc->res.pitch2D.numChannels;
        tr.res.size_or_width = pResDesc->res.pitch2D.width;
        tr.res.height = pResDesc->res.pitch2D.height;
        tr.res.pitch_in_bytes = pResDesc->res.pitch2D.pitchInBytes;
        break;
    default:
        return CUDA_ERROR_INVALID_VALUE;
    }

    for (int i = 0; i < 3; i++) tr.tex.address_mode[i] = pTexDesc->addressMode[i];
    tr.tex.filter_mode = pTexDesc->filterMode;
    tr.tex.flags = pTexDesc->flags;
    tr.tex.max_anisotropy = pTexDesc->maxAnisotropy;
    tr.tex.mipmap_filter_mode = pTexDesc->mipmapFilterMode;
    tr.tex.mipmap_level_bias = pTexDesc->mipmapLevelBias;
    tr.tex.min_mipmap_level_clamp = pTexDesc->minMipmapLevelClamp;
    tr.tex.max_mipmap_level_clamp = pTexDesc->maxMipmapLevelClamp;
    for (int i = 0; i < 4; i++) tr.tex.border_color[i] = pTexDesc->borderColor[i];

    if (pResViewDesc) {
        tr.view.has_view = 1;
        tr.view.format = pResViewDesc->format;
        tr.view.width = pResViewDesc->width;
        tr.view.height = pResViewDesc->height;
        tr.view.depth = pResViewDesc->depth;
        tr.view.first_mipmap_level = pResViewDesc->firstMipmapLevel;
        tr.view.last_mipmap_level = pResViewDesc->lastMipmapLevel;
        tr.view.first_layer = pResViewDesc->firstLayer;
        tr.view.last_layer = pResViewDesc->lastLayer;
    }

    struct nv_cu_u64_resp resp;
    memset(&resp, 0, sizeof(resp));
    uint32_t rlen = 0;
    if (cuda_rpc(&tr, sizeof(tr), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_UNKNOWN;
    if (resp.hdr.cu_result == CUDA_SUCCESS) *pTexObject = (CUtexObject)resp.r0;
    return resp.hdr.cu_result;
}

CUAPI CUresult cuTexObjectDestroy(CUtexObject texObject) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_TEX_OBJECT_DESTROY, c, texObject, 0, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuTexObjectGetResourceDesc(CUDA_RESOURCE_DESC *pResDesc, CUtexObject texObject) {
    if (!pResDesc) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_req req = {
        .hdr = { NV_CU_TEX_OBJECT_GET_RES_DESC, 0, (uint64_t)(uintptr_t)c },
        .a0 = texObject,
    };
    struct nv_cu_tex_query_resp resp;
    memset(&resp, 0, sizeof(resp));
    uint32_t rlen = 0;
    if (cuda_rpc(&req, sizeof(req), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_UNKNOWN;
    if (resp.hdr.cu_result == CUDA_SUCCESS) {
        memset(pResDesc, 0, sizeof(*pResDesc));
        pResDesc->resType = resp.res.res_type;
        pResDesc->flags = resp.res.flags;
        switch (resp.res.res_type) {
        case 0:
            pResDesc->res.array.hArray = (CUarray)(uintptr_t)resp.res.handle_or_devptr;
            break;
        case 1:
            pResDesc->res.mipmap.hMipmappedArray = (CUmipmappedArray)(uintptr_t)resp.res.handle_or_devptr;
            break;
        case 2:
            pResDesc->res.linear.devPtr = resp.res.handle_or_devptr;
            pResDesc->res.linear.format = resp.res.format;
            pResDesc->res.linear.numChannels = resp.res.num_channels;
            pResDesc->res.linear.sizeInBytes = (size_t)resp.res.size_or_width;
            break;
        case 3:
            pResDesc->res.pitch2D.devPtr = resp.res.handle_or_devptr;
            pResDesc->res.pitch2D.format = resp.res.format;
            pResDesc->res.pitch2D.numChannels = resp.res.num_channels;
            pResDesc->res.pitch2D.width = (size_t)resp.res.size_or_width;
            pResDesc->res.pitch2D.height = (size_t)resp.res.height;
            pResDesc->res.pitch2D.pitchInBytes = (size_t)resp.res.pitch_in_bytes;
            break;
        default:
            break;
        }
    }
    return resp.hdr.cu_result;
}

CUAPI CUresult cuTexObjectGetTextureDesc(CUDA_TEXTURE_DESC *pTexDesc, CUtexObject texObject) {
    if (!pTexDesc) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_req req = {
        .hdr = { NV_CU_TEX_OBJECT_GET_TEX_DESC, 0, (uint64_t)(uintptr_t)c },
        .a0 = texObject,
    };
    struct nv_cu_tex_query_resp resp;
    memset(&resp, 0, sizeof(resp));
    uint32_t rlen = 0;
    if (cuda_rpc(&req, sizeof(req), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_UNKNOWN;
    if (resp.hdr.cu_result == CUDA_SUCCESS) {
        memset(pTexDesc, 0, sizeof(*pTexDesc));
        for (int i = 0; i < 3; i++) pTexDesc->addressMode[i] = resp.tex.address_mode[i];
        pTexDesc->filterMode = resp.tex.filter_mode;
        pTexDesc->flags = resp.tex.flags;
        pTexDesc->maxAnisotropy = resp.tex.max_anisotropy;
        pTexDesc->mipmapFilterMode = resp.tex.mipmap_filter_mode;
        pTexDesc->mipmapLevelBias = resp.tex.mipmap_level_bias;
        pTexDesc->minMipmapLevelClamp = resp.tex.min_mipmap_level_clamp;
        pTexDesc->maxMipmapLevelClamp = resp.tex.max_mipmap_level_clamp;
        for (int i = 0; i < 4; i++) pTexDesc->borderColor[i] = resp.tex.border_color[i];
    }
    return resp.hdr.cu_result;
}

CUAPI CUresult cuTexObjectGetResourceViewDesc(CUDA_RESOURCE_VIEW_DESC *pResViewDesc, CUtexObject texObject) {
    if (!pResViewDesc) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_req req = {
        .hdr = { NV_CU_TEX_OBJECT_GET_VIEW_DESC, 0, (uint64_t)(uintptr_t)c },
        .a0 = texObject,
    };
    struct nv_cu_tex_query_resp resp;
    memset(&resp, 0, sizeof(resp));
    uint32_t rlen = 0;
    if (cuda_rpc(&req, sizeof(req), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_UNKNOWN;
    if (resp.hdr.cu_result == CUDA_SUCCESS) {
        memset(pResViewDesc, 0, sizeof(*pResViewDesc));
        pResViewDesc->format = resp.view.format;
        pResViewDesc->width = (size_t)resp.view.width;
        pResViewDesc->height = (size_t)resp.view.height;
        pResViewDesc->depth = (size_t)resp.view.depth;
        pResViewDesc->firstMipmapLevel = resp.view.first_mipmap_level;
        pResViewDesc->lastMipmapLevel = resp.view.last_mipmap_level;
        pResViewDesc->firstLayer = resp.view.first_layer;
        pResViewDesc->lastLayer = resp.view.last_layer;
    }
    return resp.hdr.cu_result;
}

/* ============================================================================
 * Modules, PTX JIT, Fatbinaries, Functions, Occupancy & Linker
 * ============================================================================ */
CUAPI CUresult nvgpu_cuda_pro_stage_blob(const void *data, size_t size, uint64_t *out_blob_id);
CUAPI CUresult nvgpu_cuda_pro_free_blob(uint64_t blob_id);

static size_t detect_image_size(const void *image) {
    const uint8_t *p = (const uint8_t *)image;
    const size_t limit = NV_CUDA_MAX_STAGE_BLOB_SIZE;
    uint32_t magic = 0;
    memcpy(&magic, p, 4);

    if (magic == 0xBA55ED50U) { /* CUDA Fatbin header */
        uint16_t hdr_sz = 0;
        uint64_t body_sz = 0;
        memcpy(&hdr_sz, p + 6, 2);
        memcpy(&body_sz, p + 8, 8);
        if (hdr_sz < 16 || body_sz > limit - hdr_sz) return 0;
        return (size_t)hdr_sz + (size_t)body_sz;
    }
    if (magic == 0x466243B1U) { /* __fatBinC_Wrapper_t -> dereference data ptr at +8 */
        const void *inner = NULL;
        memcpy(&inner, p + 8, sizeof(inner));
        return inner ? detect_image_size(inner) : 0;
    }
    if (memcmp(p, "\x7f""ELF", 4) == 0) {
        uint64_t e_phoff = 0, e_shoff = 0;
        uint16_t e_phentsize = 0, e_phnum16 = 0, e_shentsize = 0, e_shnum16 = 0;
        memcpy(&e_phoff, p + 32, 8);
        memcpy(&e_shoff, p + 40, 8);
        memcpy(&e_phentsize, p + 54, 2);
        memcpy(&e_phnum16, p + 56, 2);
        memcpy(&e_shentsize, p + 58, 2);
        memcpy(&e_shnum16, p + 60, 2);
        if (e_shentsize != 64 || e_shoff < 64 || e_shoff > limit - 64) return 0;
        uint64_t shnum = e_shnum16;
        if (shnum == 0) {
            /* ELF64 extended section numbering: real count lives in Shdr[0].sh_size */
            memcpy(&shnum, p + e_shoff + 32, 8);
        }
        if (shnum == 0 || shnum > (limit - e_shoff) / e_shentsize) return 0;
        size_t sz = (size_t)(e_shoff + shnum * e_shentsize);
        for (uint64_t i = 1; i < shnum; i++) {
            const uint8_t *sh = p + e_shoff + (size_t)(i * e_shentsize);
            uint32_t sh_type = 0;
            uint64_t sh_off = 0, sh_sz = 0;
            memcpy(&sh_type, sh + 4, 4);
            memcpy(&sh_off, sh + 24, 8);
            memcpy(&sh_sz, sh + 32, 8);
            if (sh_type != 0 && sh_type != 8 && sh_off <= limit &&
                sh_sz <= limit - sh_off && sh_off + sh_sz > sz)
                sz = (size_t)(sh_off + sh_sz);
        }
        if (e_phoff && e_phnum16) {
            uint64_t phnum = e_phnum16;
            if (phnum == 0xFFFFU) {
                uint32_t sh0_info = 0;
                memcpy(&sh0_info, p + e_shoff + 44, 4);
                phnum = sh0_info;
            }
            if (e_phentsize != 56 || e_phoff > limit || phnum > (limit - e_phoff) / e_phentsize)
                return 0;
            size_t ph_end = (size_t)(e_phoff + phnum * e_phentsize);
            if (ph_end > sz) sz = ph_end;
            for (uint64_t i = 0; i < phnum; i++) {
                const uint8_t *ph = p + e_phoff + (size_t)(i * e_phentsize);
                uint64_t p_off = 0, p_filesz = 0;
                memcpy(&p_off, ph + 8, 8);
                memcpy(&p_filesz, ph + 32, 8);
                if (p_off <= limit && p_filesz <= limit - p_off &&
                    p_filesz > 0 && p_off + p_filesz > sz)
                    sz = (size_t)(p_off + p_filesz);
            }
        }
        return sz;
    }
    /* Otherwise treat as NUL-terminated PTX source string */
    size_t slen = strnlen((const char *)p, limit);
    if (slen == 0 || slen >= limit) return 0;
    return slen + 1;
}

static CUresult load_module_bytes(CUmodule *module, const void *data, size_t sz) {
    if (!module || !data || sz == 0) return CUDA_ERROR_INVALID_IMAGE;
    if (sz > NV_CUDA_MAX_STAGE_BLOB_SIZE) return CUDA_ERROR_OUT_OF_MEMORY;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;

    if (sz > NV_CUDA_STAGE_BLOB_CHUNK_MAX) {
        uint64_t blob_id = 0;
        r = nvgpu_cuda_pro_stage_blob(data, sz, &blob_id);
        if (r != CUDA_SUCCESS) return r;
        uint8_t pkt[sizeof(struct nv_cu_mod_load_req) + sizeof(uint64_t)];
        struct nv_cu_mod_load_req ml = {
            .hdr = { NV_CU_MODULE_LOAD_DATA, NV_CU_MOD_FLAG_STAGED_BLOB, (uint64_t)(uintptr_t)c },
            .image_size = sz,
        };
        memcpy(pkt, &ml, sizeof(ml));
        memcpy(pkt + sizeof(ml), &blob_id, sizeof(blob_id));
        struct nv_cu_u64_resp resp;
        memset(&resp, 0, sizeof(resp));
        uint32_t rlen = 0;
        int rc = cuda_rpc(pkt, (uint32_t)sizeof(pkt), &resp, sizeof(resp), &rlen, false, NULL);
        if (rc != 0) {
            (void)nvgpu_cuda_pro_free_blob(blob_id);
            return CUDA_ERROR_UNKNOWN;
        }
        if (resp.hdr.cu_result == CUDA_SUCCESS) *module = (CUmodule)(uintptr_t)resp.r0;
        return resp.hdr.cu_result;
    }

    size_t pkt_sz = sizeof(struct nv_cu_mod_load_req) + sz;
    uint8_t *pkt = (uint8_t *)malloc(pkt_sz);
    if (!pkt) return CUDA_ERROR_OUT_OF_MEMORY;
    struct nv_cu_mod_load_req ml = {
        .hdr = { NV_CU_MODULE_LOAD_DATA, 0, (uint64_t)(uintptr_t)c },
        .image_size = sz,
    };
    memcpy(pkt, &ml, sizeof(ml));
    memcpy(pkt + sizeof(ml), data, sz);
    struct nv_cu_u64_resp resp;
    uint32_t rlen = 0;
    int rc = cuda_rpc(pkt, (uint32_t)pkt_sz, &resp, sizeof(resp), &rlen, false, NULL);
    free(pkt);
    if (rc != 0) return CUDA_ERROR_UNKNOWN;
    if (resp.hdr.cu_result == CUDA_SUCCESS) *module = (CUmodule)(uintptr_t)resp.r0;
    return resp.hdr.cu_result;
}

CUAPI CUresult cuModuleLoadData(CUmodule *module, const void *image) {
    if (!module || !image) return CUDA_ERROR_INVALID_VALUE;
    uint32_t magic = 0;
    memcpy(&magic, image, 4);
    if (magic == 0x466243B1U) {
        const void *inner = NULL;
        memcpy(&inner, (const uint8_t *)image + 8, sizeof(inner));
        if (!inner) return CUDA_ERROR_INVALID_IMAGE;
        image = inner;
    }
    size_t sz = detect_image_size(image);
    return load_module_bytes(module, image, sz);
}

CUAPI CUresult cuModuleLoadDataEx(CUmodule *module, const void *image,
                                  unsigned int numOptions, int *options, void **optionValues) {
    (void)numOptions; (void)options; (void)optionValues;
    return cuModuleLoadData(module, image);
}

CUAPI CUresult cuModuleLoadFatBinary(CUmodule *module, const void *fatCubin) {
    return cuModuleLoadData(module, fatCubin);
}

CUAPI CUresult cuModuleLoad(CUmodule *module, const char *fname) {
    if (!module || !fname) return CUDA_ERROR_INVALID_VALUE;
    FILE *fp = fopen(fname, "rb");
    if (!fp) return CUDA_ERROR_FILE_NOT_FOUND;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || (size_t)sz >= NV_CUDA_MAX_STAGE_BLOB_SIZE) { fclose(fp); return CUDA_ERROR_INVALID_IMAGE; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1);
    if (!buf) { fclose(fp); return CUDA_ERROR_OUT_OF_MEMORY; }
    size_t n = fread(buf, 1, (size_t)sz, fp);
    fclose(fp);
    if (n != (size_t)sz) { free(buf); return CUDA_ERROR_INVALID_IMAGE; }
    buf[sz] = 0;
    CUresult r = load_module_bytes(module, buf, (size_t)sz + 1);
    free(buf);
    return r;
}

CUAPI CUresult cuModuleUnload(CUmodule hmod) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    (void)cuda_batch_flush();
    return rpc_u64(NV_CU_MODULE_UNLOAD, c, (uint64_t)(uintptr_t)hmod, 0, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name) {
    if (!hfunc || !hmod || !name) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_get_func_req req;
    memset(&req, 0, sizeof(req));
    req.hdr.fn = NV_CU_MODULE_GET_FUNCTION;
    req.hdr.ctx_id = (uint64_t)(uintptr_t)c;
    req.mod_id = (uint64_t)(uintptr_t)hmod;
    snprintf(req.name, sizeof(req.name), "%s", name);
    struct nv_cu_get_func_resp resp;
    memset(&resp, 0, sizeof(resp));
    uint32_t rlen = 0;
    if (cuda_rpc(&req, sizeof(req), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_UNKNOWN;
    if (resp.hdr.cu_result != CUDA_SUCCESS) return resp.hdr.cu_result;

    CUfunction fn = (CUfunction)(uintptr_t)resp.func_id;
    pthread_mutex_lock(&g_state_mtx);
    int slot = -1;
    for (int i = 0; i < MAX_LOCAL_FUNCS; i++) {
        if (g_funcs[i].in_use && g_funcs[i].fn == fn) { slot = i; break; }
        if (!g_funcs[i].in_use && slot < 0) slot = i;
    }
    if (slot >= 0) {
        g_funcs[slot].in_use = true;
        g_funcs[slot].fn = fn;
        g_funcs[slot].num_regs = resp.num_regs;
        g_funcs[slot].smem_bytes = resp.smem_bytes;
        g_funcs[slot].const_bytes = resp.const_bytes;
        g_funcs[slot].local_bytes = resp.local_bytes;
        g_funcs[slot].max_threads = resp.max_threads;
        g_funcs[slot].ptx_version = resp.ptx_version;
        g_funcs[slot].binary_version = resp.binary_version;
        g_funcs[slot].param_count = resp.param_count;
        g_funcs[slot].param_total = resp.param_total_bytes;
        g_funcs[slot].has_param_info = resp.has_param_info != 0;
        memcpy(g_funcs[slot].params, resp.params, sizeof(resp.params));
    }
    pthread_mutex_unlock(&g_state_mtx);
    *hfunc = fn;
    return CUDA_SUCCESS;
}

CUAPI CUresult cuModuleGetGlobal_v2(CUdeviceptr *dptr, size_t *bytes, CUmodule hmod, const char *name) {
    if (!hmod || !name) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_get_func_req req;
    memset(&req, 0, sizeof(req));
    req.hdr.fn = NV_CU_MODULE_GET_GLOBAL;
    req.hdr.ctx_id = (uint64_t)(uintptr_t)c;
    req.mod_id = (uint64_t)(uintptr_t)hmod;
    snprintf(req.name, sizeof(req.name), "%s", name);
    struct nv_cu_get_global_resp resp;
    memset(&resp, 0, sizeof(resp));
    uint32_t rlen = 0;
    if (cuda_rpc(&req, sizeof(req), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_UNKNOWN;
    if (resp.hdr.cu_result == CUDA_SUCCESS) {
        if (dptr) *dptr = resp.dev_ptr;
        if (bytes) *bytes = (size_t)resp.bytes;
    }
    return resp.hdr.cu_result;
}

CUAPI CUresult cuModuleGetGlobal(CUdeviceptr *dptr, size_t *bytes, CUmodule hmod, const char *name) {
    return cuModuleGetGlobal_v2(dptr, bytes, hmod, name);
}

CUAPI CUresult cuFuncGetAttribute(int *pi, int attrib, CUfunction hfunc) {
    if (!pi || !hfunc) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_FUNC_GET_ATTRIBUTE, c, (uint64_t)(int64_t)attrib,
                (uint64_t)(uintptr_t)hfunc, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *pi = (int)resp.r0;
    return r;
}

CUAPI CUresult cuFuncSetAttribute(CUfunction hfunc, int attrib, int value) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_FUNC_SET_ATTRIBUTE, c, (uint64_t)(uintptr_t)hfunc,
                   (uint64_t)(int64_t)attrib, (uint64_t)(int64_t)value, 0, 0, 0, NULL);
}

CUAPI CUresult cuFuncSetCacheConfig(CUfunction hfunc, int config) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_FUNC_SET_CACHE_CONFIG, c, (uint64_t)(uintptr_t)hfunc,
                   (uint64_t)(int64_t)config, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int *numBlocks, CUfunction func, int blockSize, size_t dynamicSMemSize, unsigned int flags) {
    if (!numBlocks || !func || blockSize <= 0) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_OCCUPANCY_MAX_BLOCKS, c, (uint64_t)(uintptr_t)func,
                (uint64_t)(int64_t)blockSize, dynamicSMemSize, flags, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *numBlocks = (int)resp.r0;
    return r;
}

CUAPI CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(
    int *numBlocks, CUfunction func, int blockSize, size_t dynamicSMemSize) {
    return cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(numBlocks, func, blockSize, dynamicSMemSize, 0);
}

CUAPI CUresult cuOccupancyMaxPotentialBlockSizeWithFlags(
    int *minGridSize, int *blockSize, CUfunction func,
    CUoccupancyB2DSize blockSizeToDynamicSMemSize,
    size_t dynamicSMemSize, int blockSizeLimit, unsigned int flags) {
    if (!minGridSize || !blockSize || !func) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;

    if (!blockSizeToDynamicSMemSize) {
        struct nv_cu_u64_resp resp;
        r = rpc_u64(NV_CU_OCCUPANCY_POTENTIAL_SIZE, c, (uint64_t)(uintptr_t)func,
                    dynamicSMemSize, (uint64_t)(int64_t)blockSizeLimit, flags, 0, 0, &resp);
        if (r == CUDA_SUCCESS) {
            *minGridSize = (int)resp.r0;
            *blockSize = (int)resp.r1;
        }
        return r;
    }

    /* Evaluate host callback locally across warp-sized block candidates (32..1024)
     * so host function pointers are NEVER sent across the VM boundary into Linux! */
    int max_threads = 1024;
    pthread_mutex_lock(&g_state_mtx);
    local_func_t *lf = find_func_locked(func);
    if (lf && lf->max_threads > 0) max_threads = lf->max_threads;
    pthread_mutex_unlock(&g_state_mtx);
    if (max_threads > 1024) max_threads = 1024;

    int limit = (blockSizeLimit > 0 && blockSizeLimit < max_threads) ? blockSizeLimit : max_threads;
    struct nv_cu_occ_table_req ot;
    memset(&ot, 0, sizeof(ot));
    ot.hdr.fn = NV_CU_OCCUPANCY_POTENTIAL_TABLE;
    ot.hdr.ctx_id = (uint64_t)(uintptr_t)c;
    ot.func_id = (uint64_t)(uintptr_t)func;
    ot.occ_flags = flags;

    uint32_t n = 0;
    if (limit < 32) {
        ot.block_sizes[0] = limit;
        ot.dyn_smem[0] = (uint64_t)blockSizeToDynamicSMemSize(limit);
        n = 1;
    } else {
        for (int b = 32; b <= limit && n < NV_CUDA_OCC_MAX_CANDIDATES; b += 32) {
            ot.block_sizes[n] = b;
            ot.dyn_smem[n] = (uint64_t)blockSizeToDynamicSMemSize(b);
            n++;
        }
    }
    ot.num_candidates = n;

    struct nv_cu_u64_resp resp;
    memset(&resp, 0, sizeof(resp));
    uint32_t rlen = 0;
    if (cuda_rpc(&ot, sizeof(ot), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_UNKNOWN;
    if (resp.hdr.cu_result == CUDA_SUCCESS) {
        *minGridSize = (int)resp.r0;
        *blockSize = (int)resp.r1;
    }
    return resp.hdr.cu_result;
}

CUAPI CUresult cuOccupancyMaxPotentialBlockSize(
    int *minGridSize, int *blockSize, CUfunction func,
    CUoccupancyB2DSize blockSizeToDynamicSMemSize,
    size_t dynamicSMemSize, int blockSizeLimit) {
    return cuOccupancyMaxPotentialBlockSizeWithFlags(
        minGridSize, blockSize, func, blockSizeToDynamicSMemSize,
        dynamicSMemSize, blockSizeLimit, 0);
}

/* --- Linker --- */
CUAPI CUresult cuLinkCreate_v2(unsigned int numOptions, int *options, void **optionValues, CUlinkState *stateOut) {
    (void)numOptions; (void)options; (void)optionValues;
    if (!stateOut) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_LINK_CREATE, c, 0, 0, 0, 0, 0, 0, &resp);
    if (r != CUDA_SUCCESS) return r;
    CUlinkState ls = (CUlinkState)(uintptr_t)resp.r0;
    pthread_mutex_lock(&g_state_mtx);
    for (int i = 0; i < MAX_LOCAL_LINKS; i++) {
        if (!g_links[i].in_use) { g_links[i] = (local_link_t){ true, ls, NULL, 0 }; break; }
    }
    pthread_mutex_unlock(&g_state_mtx);
    *stateOut = ls;
    return CUDA_SUCCESS;
}
CUAPI CUresult cuLinkCreate(unsigned int n, int *o, void **ov, CUlinkState *s) {
    return cuLinkCreate_v2(n, o, ov, s);
}

CUAPI CUresult cuLinkAddData_v2(CUlinkState state, int type, void *data, size_t size,
                                const char *name, unsigned int numOptions, int *options, void **optionValues) {
    (void)numOptions; (void)options; (void)optionValues;
    if (!state || !data || size == 0) return CUDA_ERROR_INVALID_VALUE;
    if (size > NV_CUDA_MAX_STAGE_BLOB_SIZE) return CUDA_ERROR_OUT_OF_MEMORY;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;

    if (size > NV_CUDA_STAGE_BLOB_CHUNK_MAX) {
        uint64_t blob_id = 0;
        r = nvgpu_cuda_pro_stage_blob(data, size, &blob_id);
        if (r != CUDA_SUCCESS) return r;
        uint8_t pkt[sizeof(struct nv_cu_link_add_req) + sizeof(uint64_t)];
        struct nv_cu_link_add_req lr;
        memset(&lr, 0, sizeof(lr));
        lr.hdr.fn = NV_CU_LINK_ADD_DATA;
        lr.hdr.flags = NV_CU_MOD_FLAG_STAGED_BLOB;
        lr.hdr.ctx_id = (uint64_t)(uintptr_t)c;
        lr.link_id = (uint64_t)(uintptr_t)state;
        lr.jit_input_type = (uint32_t)type;
        lr.data_size = (uint32_t)size;
        if (name) snprintf(lr.name, sizeof(lr.name), "%s", name);
        memcpy(pkt, &lr, sizeof(lr));
        memcpy(pkt + sizeof(lr), &blob_id, sizeof(blob_id));
        struct nv_cu_u64_resp resp;
        memset(&resp, 0, sizeof(resp));
        uint32_t rlen = 0;
        int rc = cuda_rpc(pkt, (uint32_t)sizeof(pkt), &resp, sizeof(resp), &rlen, false, NULL);
        if (rc != 0) {
            (void)nvgpu_cuda_pro_free_blob(blob_id);
            return CUDA_ERROR_UNKNOWN;
        }
        return resp.hdr.cu_result;
    }

    size_t pkt_sz = sizeof(struct nv_cu_link_add_req) + size;
    uint8_t *pkt = (uint8_t *)malloc(pkt_sz);
    if (!pkt) return CUDA_ERROR_OUT_OF_MEMORY;
    struct nv_cu_link_add_req lr;
    memset(&lr, 0, sizeof(lr));
    lr.hdr.fn = NV_CU_LINK_ADD_DATA;
    lr.hdr.ctx_id = (uint64_t)(uintptr_t)c;
    lr.link_id = (uint64_t)(uintptr_t)state;
    lr.jit_input_type = (uint32_t)type;
    lr.data_size = (uint32_t)size;
    if (name) snprintf(lr.name, sizeof(lr.name), "%s", name);
    memcpy(pkt, &lr, sizeof(lr));
    memcpy(pkt + sizeof(lr), data, size);
    struct nv_cu_u64_resp resp;
    uint32_t rlen = 0;
    int rc = cuda_rpc(pkt, (uint32_t)pkt_sz, &resp, sizeof(resp), &rlen, false, NULL);
    free(pkt);
    if (rc != 0) return CUDA_ERROR_UNKNOWN;
    return resp.hdr.cu_result;
}
CUAPI CUresult cuLinkAddData(CUlinkState s, int t, void *d, size_t sz, const char *nm, unsigned int n, int *o, void **ov) {
    return cuLinkAddData_v2(s, t, d, sz, nm, n, o, ov);
}

CUAPI CUresult cuLinkComplete(CUlinkState state, void **cubinOut, size_t *sizeOut) {
    if (!state || !cubinOut) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_req req = { .hdr = { NV_CU_LINK_COMPLETE, 0, (uint64_t)(uintptr_t)c },
                                 .a0 = (uint64_t)(uintptr_t)state };
    size_t rcap = NV_CUDA_MAX_INLINE_COPY + sizeof(struct nv_cuda_resp_hdr);
    uint8_t *rbuf = (uint8_t *)malloc(rcap);
    if (!rbuf) return CUDA_ERROR_OUT_OF_MEMORY;
    uint32_t rlen = 0;
    int rc = cuda_rpc(&req, sizeof(req), rbuf, (uint32_t)rcap, &rlen, false, NULL);
    if (rc != 0 || rlen < sizeof(struct nv_cuda_resp_hdr)) { free(rbuf); return CUDA_ERROR_UNKNOWN; }
    struct nv_cuda_resp_hdr rh;
    memcpy(&rh, rbuf, sizeof(rh));
    if (rh.cu_result != CUDA_SUCCESS) { free(rbuf); return rh.cu_result; }
    void *cubin = malloc(rh.extra_len);
    if (!cubin) { free(rbuf); return CUDA_ERROR_OUT_OF_MEMORY; }
    memcpy(cubin, rbuf + sizeof(rh), rh.extra_len);
    free(rbuf);
    pthread_mutex_lock(&g_state_mtx);
    for (int i = 0; i < MAX_LOCAL_LINKS; i++) {
        if (g_links[i].in_use && g_links[i].ls == state) {
            free(g_links[i].cubin_buf);
            g_links[i].cubin_buf = cubin;
            g_links[i].cubin_sz = rh.extra_len;
            break;
        }
    }
    pthread_mutex_unlock(&g_state_mtx);
    *cubinOut = cubin;
    if (sizeOut) *sizeOut = rh.extra_len;
    return CUDA_SUCCESS;
}

CUAPI CUresult cuLinkDestroy(CUlinkState state) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    pthread_mutex_lock(&g_state_mtx);
    for (int i = 0; i < MAX_LOCAL_LINKS; i++) {
        if (g_links[i].in_use && g_links[i].ls == state) {
            free(g_links[i].cubin_buf);
            g_links[i].in_use = false;
            break;
        }
    }
    pthread_mutex_unlock(&g_state_mtx);
    return rpc_u64(NV_CU_LINK_DESTROY, c, (uint64_t)(uintptr_t)state, 0, 0, 0, 0, 0, NULL);
}

/* ============================================================================
 * Kernel Launches (exact parameter packing + NV_CUDA_OP_BATCH_ASYNC queueing)
 * ============================================================================ */
static CUresult pack_launch_params(CUfunction f, void **kernelParams, void **extra,
                                   uint8_t pbuf[4096], uint32_t *out_psz) {
    *out_psz = 0;
    if (extra) {
        const void *bptr = NULL;
        size_t bsz = 0;
        for (size_t i = 0; extra[i] != CU_LAUNCH_PARAM_END; i++) {
            if (extra[i] == CU_LAUNCH_PARAM_BUFFER_POINTER) bptr = extra[++i];
            else if (extra[i] == CU_LAUNCH_PARAM_BUFFER_SIZE && extra[i + 1]) bsz = *(const size_t *)extra[++i];
            else return CUDA_ERROR_INVALID_VALUE;
        }
        if (bsz > 4096U || (bsz && !bptr)) return CUDA_ERROR_INVALID_VALUE;
        if (bsz > 0) memcpy(pbuf, bptr, bsz);
        *out_psz = (uint32_t)bsz;
        return CUDA_SUCCESS;
    }
    if (kernelParams) {
        pthread_mutex_lock(&g_state_mtx);
        local_func_t *lf = find_func_locked(f);
        bool has_info = (lf != NULL && lf->has_param_info);
        uint32_t cnt = has_info ? lf->param_count : 0;
        uint32_t tot = has_info ? lf->param_total : 0;
        struct nv_cu_param_desc descs[NV_CUDA_MAX_PARAMS];
        if (has_info && cnt > 0) memcpy(descs, lf->params, cnt * sizeof(descs[0]));
        pthread_mutex_unlock(&g_state_mtx);

        if (!has_info || tot > 4096U) return CUDA_ERROR_INVALID_VALUE;
        if (tot > 0) {
            memset(pbuf, 0, tot);
            for (uint32_t i = 0; i < cnt; i++) {
                if (!kernelParams[i]) return CUDA_ERROR_INVALID_VALUE;
                if (descs[i].offset + descs[i].size > 4096U) return CUDA_ERROR_INVALID_VALUE;
                memcpy(pbuf + descs[i].offset, kernelParams[i], descs[i].size);
            }
            *out_psz = tot;
        }
    }
    return CUDA_SUCCESS;
}

static CUresult do_launch(uint32_t op, CUfunction f,
                          unsigned int gx, unsigned int gy, unsigned int gz,
                          unsigned int bx, unsigned int by, unsigned int bz,
                          unsigned int smem, CUstream stream,
                          void **kernelParams, void **extra) {
    if (!f || (kernelParams && extra)) return CUDA_ERROR_INVALID_VALUE;
    if (!gx || !gy || !gz || !bx || !by || !bz || (uint64_t)bx * by * bz > 1024ULL)
        return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;

    uint8_t pbuf[4096];
    uint32_t psz = 0;
    r = pack_launch_params(f, kernelParams, extra, pbuf, &psz);
    if (r != CUDA_SUCCESS) return r;

    struct nv_cu_launch_req lr = {
        .hdr = { op, 0, (uint64_t)(uintptr_t)c },
        .func_id = (uint64_t)(uintptr_t)f,
        .stream_id = (uint64_t)(uintptr_t)stream,
        .grid_x = gx, .grid_y = gy, .grid_z = gz,
        .block_x = bx, .block_y = by, .block_z = bz,
        .shared_mem_bytes = smem,
        .param_buf_size = psz,
    };

    if (op == NV_CU_LAUNCH_KERNEL) {
        return cuda_batch_enqueue_2((uint64_t)(uintptr_t)c, &lr, sizeof(lr), psz ? pbuf : NULL, psz);
    }

    uint8_t pkt[sizeof(struct nv_cu_launch_req) + 4096];
    memcpy(pkt, &lr, sizeof(lr));
    if (psz > 0) memcpy(pkt + sizeof(lr), pbuf, psz);
    struct nv_cu_u64_resp resp;
    uint32_t rlen = 0;
    if (cuda_rpc(pkt, (uint32_t)(sizeof(lr) + psz), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_LAUNCH_FAILED;
    return resp.hdr.cu_result;
}

CUAPI CUresult cuLaunchKernel(CUfunction f,
                              unsigned int gx, unsigned int gy, unsigned int gz,
                              unsigned int bx, unsigned int by, unsigned int bz,
                              unsigned int smem, CUstream stream,
                              void **kernelParams, void **extra) {
    return do_launch(NV_CU_LAUNCH_KERNEL, f, gx, gy, gz, bx, by, bz, smem, stream, kernelParams, extra);
}

CUAPI CUresult cuLaunchCooperativeKernel(CUfunction f,
                                         unsigned int gx, unsigned int gy, unsigned int gz,
                                         unsigned int bx, unsigned int by, unsigned int bz,
                                         unsigned int smem, CUstream stream,
                                         void **kernelParams) {
    return do_launch(NV_CU_LAUNCH_COOP_KERNEL, f, gx, gy, gz, bx, by, bz, smem, stream, kernelParams, NULL);
}

CUAPI CUresult cuLaunchKernelEx(const CUlaunchConfig *config, CUfunction f,
                                void **kernelParams, void **extra) {
    if (!config || !f || (kernelParams && extra)) return CUDA_ERROR_INVALID_VALUE;
    if (!config->gridDimX || !config->gridDimY || !config->gridDimZ ||
        !config->blockDimX || !config->blockDimY || !config->blockDimZ ||
        (uint64_t)config->blockDimX * config->blockDimY * config->blockDimZ > 1024ULL)
        return CUDA_ERROR_INVALID_VALUE;
    if (config->numAttrs > NV_CUDA_MAX_LAUNCH_ATTRS || (config->numAttrs > 0 && !config->attrs))
        return CUDA_ERROR_INVALID_VALUE;

    if (config->numAttrs == 0) {
        return cuLaunchKernel(f,
                              config->gridDimX, config->gridDimY, config->gridDimZ,
                              config->blockDimX, config->blockDimY, config->blockDimZ,
                              config->sharedMemBytes, config->hStream,
                              kernelParams, extra);
    }

    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;

    uint8_t pbuf[4096];
    uint32_t psz = 0;
    r = pack_launch_params(f, kernelParams, extra, pbuf, &psz);
    if (r != CUDA_SUCCESS) return r;

    uint8_t tail[NV_CUDA_MAX_LAUNCH_ATTRS * sizeof(struct nv_cu_launch_attr_wire) + 4096];
    size_t attrs_sz = (size_t)config->numAttrs * sizeof(struct nv_cu_launch_attr_wire);
    for (uint32_t i = 0; i < config->numAttrs; i++) {
        struct nv_cu_launch_attr_wire aw;
        memset(&aw, 0, sizeof(aw));
        aw.id = config->attrs[i].id;
        memcpy(aw.val, config->attrs[i].value.pad, sizeof(aw.val));
        memcpy(tail + i * sizeof(aw), &aw, sizeof(aw));
    }
    if (psz > 0) memcpy(tail + attrs_sz, pbuf, psz);

    struct nv_cu_launch_ex_req lx = {
        .hdr = { NV_CU_LAUNCH_KERNEL_EX, 0, (uint64_t)(uintptr_t)c },
        .func_id = (uint64_t)(uintptr_t)f,
        .stream_id = (uint64_t)(uintptr_t)config->hStream,
        .grid_x = config->gridDimX, .grid_y = config->gridDimY, .grid_z = config->gridDimZ,
        .block_x = config->blockDimX, .block_y = config->blockDimY, .block_z = config->blockDimZ,
        .shared_mem_bytes = config->sharedMemBytes,
        .num_attrs = config->numAttrs,
        .param_buf_size = psz,
    };
    return cuda_batch_enqueue_2((uint64_t)(uintptr_t)c, &lx, sizeof(lx),
                                tail, (uint32_t)(attrs_sz + psz));
}

/* ============================================================================
 * Streams & Events (with Zero-IPC sem_pool CUevent Completion)
 * ============================================================================ */
CUAPI CUresult cuStreamCreate(CUstream *phStream, unsigned int Flags) {
    if (!phStream) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_STREAM_CREATE, c, Flags, 0, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *phStream = (CUstream)(uintptr_t)resp.r0;
    return r;
}

CUAPI CUresult cuStreamCreateWithPriority(CUstream *phStream, unsigned int flags, int priority) {
    if (!phStream) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_STREAM_CREATE_PRIO, c, flags, (uint64_t)(int64_t)priority, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *phStream = (CUstream)(uintptr_t)resp.r0;
    return r;
}

CUAPI CUresult cuStreamDestroy_v2(CUstream hStream) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    (void)cuda_batch_flush();
    return rpc_u64(NV_CU_STREAM_DESTROY, c, (uint64_t)(uintptr_t)hStream, 0, 0, 0, 0, 0, NULL);
}
CUAPI CUresult cuStreamDestroy(CUstream s) { return cuStreamDestroy_v2(s); }

CUAPI CUresult cuStreamSynchronize(CUstream hStream) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    CUresult fr = cuda_batch_flush();
    r = rpc_u64(NV_CU_STREAM_SYNC, c, (uint64_t)(uintptr_t)hStream, 0, 0, 0, 0, 0, NULL);
    if (fr != CUDA_SUCCESS && r == CUDA_SUCCESS) r = fr;
    return consume_sticky_or(r);
}

CUAPI CUresult cuStreamQuery(CUstream hStream) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    CUresult fr = cuda_batch_flush();
    if (fr != CUDA_SUCCESS) return fr;
    return rpc_u64(NV_CU_STREAM_QUERY, c, (uint64_t)(uintptr_t)hStream, 0, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuStreamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int Flags) {
    if (!hEvent) return CUDA_ERROR_INVALID_HANDLE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_req req = {
        .hdr = { NV_CU_STREAM_WAIT_EVENT, 0, (uint64_t)(uintptr_t)c },
        .a0 = (uint64_t)(uintptr_t)hStream,
        .a1 = (uint64_t)(uintptr_t)hEvent,
        .a2 = Flags,
    };
    return cuda_batch_enqueue_2((uint64_t)(uintptr_t)c, &req, sizeof(req), NULL, 0);
}

CUAPI CUresult cuStreamGetFlags(CUstream hStream, unsigned int *flags) {
    if (!flags) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_STREAM_GET_FLAGS, c, (uint64_t)(uintptr_t)hStream, 0, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *flags = (unsigned int)resp.r0;
    return r;
}

CUAPI CUresult cuStreamGetPriority(CUstream hStream, int *priority) {
    if (!priority) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_STREAM_GET_PRIORITY, c, (uint64_t)(uintptr_t)hStream, 0, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *priority = (int)resp.r0;
    return r;
}

CUAPI CUresult cuEventCreate(CUevent *phEvent, unsigned int Flags) {
    if (!phEvent) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_EVENT_CREATE, c, Flags, 0, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) {
        CUevent ev = (CUevent)(uintptr_t)resp.r0;
        uint32_t sem_slot = (uint32_t)resp.r1;
        pthread_mutex_lock(&g_state_mtx);
        for (int i = 0; i < MAX_LOCAL_EVENTS; i++) {
            if (!g_events[i].in_use) {
                g_events[i] = (local_event_t){
                    .in_use = true,
                    .ev = ev,
                    .sem_slot = sem_slot,
                    .spin_cnt = 0,
                    .host_ticket = 0,
                };
                break;
            }
        }
        pthread_mutex_unlock(&g_state_mtx);
        *phEvent = ev;
    }
    return r;
}

CUAPI CUresult cuEventDestroy_v2(CUevent hEvent) {
    if (!hEvent) return CUDA_ERROR_INVALID_HANDLE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    (void)cuda_batch_flush();
    pthread_mutex_lock(&g_state_mtx);
    local_event_t *le = find_event_locked(hEvent);
    if (le) le->in_use = false;
    pthread_mutex_unlock(&g_state_mtx);
    return rpc_u64(NV_CU_EVENT_DESTROY, c, (uint64_t)(uintptr_t)hEvent, 0, 0, 0, 0, 0, NULL);
}
CUAPI CUresult cuEventDestroy(CUevent e) { return cuEventDestroy_v2(e); }

CUAPI CUresult cuEventRecord(CUevent hEvent, CUstream hStream) {
    if (!hEvent) return CUDA_ERROR_INVALID_HANDLE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;

    uint32_t sem_slot = UINT32_MAX;
    uint64_t ticket = 0;
    pthread_mutex_lock(&g_state_mtx);
    local_event_t *le = find_event_locked(hEvent);
    if (le) {
        sem_slot = le->sem_slot;
        ticket = ++le->host_ticket;
        le->spin_cnt = 0;
    }
    pthread_mutex_unlock(&g_state_mtx);

    struct nv_cu_u64_req req = {
        .hdr = { NV_CU_EVENT_RECORD, 0, (uint64_t)(uintptr_t)c },
        .a0 = (uint64_t)(uintptr_t)hEvent,
        .a1 = (uint64_t)(uintptr_t)hStream,
        .a2 = sem_slot,
        .a3 = ticket,
    };
    return cuda_batch_enqueue_2((uint64_t)(uintptr_t)c, &req, sizeof(req), NULL, 0);
}

CUAPI CUresult cuEventRecordWithFlags(CUevent hEvent, CUstream hStream, unsigned int flags) {
    (void)flags;
    return cuEventRecord(hEvent, hStream);
}

CUAPI CUresult cuEventSynchronize(CUevent hEvent) {
    if (!hEvent) return CUDA_ERROR_INVALID_HANDLE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    CUresult fr = cuda_batch_flush();
    r = rpc_u64(NV_CU_EVENT_SYNC, c, (uint64_t)(uintptr_t)hEvent, 0, 0, 0, 0, 0, NULL);
    if (fr != CUDA_SUCCESS && r == CUDA_SUCCESS) r = fr;
    return consume_sticky_or(r);
}

CUAPI CUresult cuEventQuery(CUevent hEvent) {
    if (!hEvent) return CUDA_ERROR_INVALID_HANDLE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;

    /* Flush any un-submitted async commands before polling completion */
    if (__atomic_load_n(&g_batch_cmds, __ATOMIC_ACQUIRE) > 0) {
        CUresult fr = cuda_batch_flush();
        if (fr != CUDA_SUCCESS) return fr;
    }

    uint32_t sem_slot = UINT32_MAX;
    uint64_t ticket = 0;
    uint32_t spins = 0;
    bool tracked = false;

    pthread_mutex_lock(&g_state_mtx);
    local_event_t *le = find_event_locked(hEvent);
    if (le) {
        tracked = true;
        sem_slot = le->sem_slot;
        ticket = le->host_ticket;
        spins = ++le->spin_cnt;
    }
    pthread_mutex_unlock(&g_state_mtx);

    /* Zero-IPC shared-memory completion check via g_shm + NV_BRIDGE_SEM_OFF */
    if (tracked && g_shm != NULL && g_shm_size >= (NV_BRIDGE_SEM_OFF + NV_BRIDGE_SEM_TOTAL_SZ) &&
        sem_slot < NV_BRIDGE_SEM_MAX && sem_pool_is_enabled()) {
        if (ticket == 0) {
            __atomic_fetch_add(&g_stat_zero_ipc_queries, 1ULL, __ATOMIC_RELAXED);
            return CUDA_SUCCESS;
        }
        const uint8_t *slot_ptr = g_shm + NV_BRIDGE_SEM_OFF + (size_t)sem_slot * 16U;
        uint64_t done = __atomic_load_n((const uint64_t *)slot_ptr, __ATOMIC_ACQUIRE);
        if (done >= ticket) {
            int32_t err = __atomic_load_n((const int32_t *)(slot_ptr + 8U), __ATOMIC_RELAXED);
            __atomic_fetch_add(&g_stat_zero_ipc_queries, 1ULL, __ATOMIC_RELAXED);
            return (CUresult)err;
        }
        /* Zero-RPC spin while guest sem_poller (25 us cadence) tracks active ticket;
         * periodic fallback every 65536 spins guarantees progress even under heavy VM load. */
        if ((spins & 0xFFFFU) != 0U) {
            __atomic_fetch_add(&g_stat_zero_ipc_queries, 1ULL, __ATOMIC_RELAXED);
            return CUDA_ERROR_NOT_READY;
        }
    }

    return rpc_u64(NV_CU_EVENT_QUERY, c, (uint64_t)(uintptr_t)hEvent, sem_slot, ticket, 0, 0, 0, NULL);
}

CUAPI CUresult cuEventElapsedTime(float *pMilliseconds, CUevent hStart, CUevent hEnd) {
    if (!pMilliseconds || !hStart || !hEnd) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_EVENT_ELAPSED_TIME, c, (uint64_t)(uintptr_t)hStart,
                (uint64_t)(uintptr_t)hEnd, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) {
        uint32_t bits = (uint32_t)resp.r0;
        memcpy(pMilliseconds, &bits, 4);
    }
    return r;
}

/* ============================================================================
 * Virtual Memory Management (VMM)
 * ============================================================================ */
CUAPI CUresult cuMemGetAllocationGranularity(size_t *granularity, const CUmemAllocationProp *prop, int option) {
    if (!granularity || !prop) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_MEM_GET_GRANULARITY, cur_ctx(),
                (uint64_t)(int64_t)prop->type, (uint64_t)(int64_t)prop->location.type,
                (uint64_t)(int64_t)prop->location.id, (uint64_t)(int64_t)option, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *granularity = (size_t)resp.r0;
    return r;
}

CUAPI CUresult cuMemAddressReserve(CUdeviceptr *ptr, size_t size, size_t alignment,
                                   CUdeviceptr addr, unsigned long long flags) {
    if (!ptr) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_MEM_ADDR_RESERVE, cur_ctx(), size, alignment, addr, flags, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *ptr = (CUdeviceptr)resp.r0;
    return r;
}

CUAPI CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size) {
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_MEM_ADDR_FREE, cur_ctx(), ptr, size, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuMemCreate(CUmemGenericAllocationHandle *handle, size_t size,
                           const CUmemAllocationProp *prop, unsigned long long flags) {
    if (!handle || !prop) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_MEM_CREATE, cur_ctx(), size, (uint64_t)(int64_t)prop->type,
                (uint64_t)(int64_t)prop->location.type, (uint64_t)(int64_t)prop->location.id,
                (uint64_t)(int64_t)prop->requestedHandleTypes, flags, &resp);
    if (r == CUDA_SUCCESS) *handle = (CUmemGenericAllocationHandle)resp.r0;
    return r;
}

CUAPI CUresult cuMemRelease(CUmemGenericAllocationHandle handle) {
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_MEM_RELEASE, cur_ctx(), handle, 0, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset,
                        CUmemGenericAllocationHandle handle, unsigned long long flags) {
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_MEM_MAP, cur_ctx(), ptr, size, offset, handle, flags, 0, NULL);
}

CUAPI CUresult cuMemUnmap(CUdeviceptr ptr, size_t size) {
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_MEM_UNMAP, cur_ctx(), ptr, size, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc *desc, size_t count) {
    if (!desc || count == 0) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    for (size_t i = 0; i < count; i++) {
        struct nv_cu_vmm_access_req ar = {
            .hdr = { NV_CU_MEM_SET_ACCESS, 0, (uint64_t)(uintptr_t)cur_ctx() },
            .ptr = ptr, .size = size,
            .loc_type = desc[i].location.type, .loc_id = desc[i].location.id,
            .access_flags = desc[i].flags,
        };
        struct nv_cu_u64_resp resp;
        uint32_t rlen = 0;
        if (cuda_rpc(&ar, sizeof(ar), &resp, sizeof(resp), &rlen, false, NULL) != 0)
            return CUDA_ERROR_UNKNOWN;
        if (resp.hdr.cu_result != CUDA_SUCCESS) return resp.hdr.cu_result;
    }
    return CUDA_SUCCESS;
}

CUAPI CUresult cuMemGetAccess(unsigned long long *flags, const CUmemLocation *location, CUdeviceptr ptr) {
    if (!flags || !location) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = require_init();
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_MEM_GET_ACCESS, cur_ctx(), (uint64_t)(int64_t)location->type,
                (uint64_t)(int64_t)location->id, ptr, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *flags = resp.r0;
    return r;
}

/* ============================================================================
 * CUDA Graphs (Stream Capture, Instantiate & Batched Launch)
 * ============================================================================ */
CUAPI CUresult cuStreamBeginCapture_v2(CUstream hStream, int mode) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    CUresult fr = cuda_batch_flush();
    if (fr != CUDA_SUCCESS) return fr;
    return rpc_u64(NV_CU_STREAM_BEGIN_CAPTURE, c, (uint64_t)(uintptr_t)hStream,
                   (uint64_t)(int64_t)mode, 0, 0, 0, 0, NULL);
}
CUAPI CUresult cuStreamBeginCapture(CUstream s, int m) { return cuStreamBeginCapture_v2(s, m); }

CUAPI CUresult cuStreamEndCapture(CUstream hStream, CUgraph *phGraph) {
    if (!phGraph) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    CUresult fr = cuda_batch_flush();
    if (fr != CUDA_SUCCESS) return fr;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_STREAM_END_CAPTURE, c, (uint64_t)(uintptr_t)hStream, 0, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *phGraph = (CUgraph)(uintptr_t)resp.r0;
    return r;
}

CUAPI CUresult cuStreamIsCapturing(CUstream hStream, int *captureStatus) {
    if (!captureStatus) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    CUresult fr = cuda_batch_flush();
    if (fr != CUDA_SUCCESS) return fr;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_STREAM_IS_CAPTURING, c, (uint64_t)(uintptr_t)hStream, 0, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *captureStatus = (int)resp.r0;
    return r;
}

CUAPI CUresult cuGraphCreate(CUgraph *phGraph, unsigned int flags) {
    if (!phGraph) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_GRAPH_CREATE, c, flags, 0, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *phGraph = (CUgraph)(uintptr_t)resp.r0;
    return r;
}

CUAPI CUresult cuGraphDestroy(CUgraph hGraph) {
    if (!hGraph) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    (void)cuda_batch_flush();
    return rpc_u64(NV_CU_GRAPH_DESTROY, c, (uint64_t)(uintptr_t)hGraph, 0, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuGraphInstantiateWithFlags(CUgraphExec *phGraphExec, CUgraph hGraph, unsigned long long flags) {
    if (!phGraphExec || !hGraph) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_GRAPH_INSTANTIATE, c, (uint64_t)(uintptr_t)hGraph, flags, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *phGraphExec = (CUgraphExec)(uintptr_t)resp.r0;
    return r;
}

CUAPI CUresult cuGraphInstantiate_v2(CUgraphExec *phGraphExec, CUgraph hGraph,
                                     void *phErrorNode, char *logBuffer, size_t bufferSize) {
    (void)phErrorNode; (void)logBuffer; (void)bufferSize;
    return cuGraphInstantiateWithFlags(phGraphExec, hGraph, 0);
}
CUAPI CUresult cuGraphInstantiate(CUgraphExec *pe, CUgraph g, void *en, char *lb, size_t bs) {
    return cuGraphInstantiate_v2(pe, g, en, lb, bs);
}

CUAPI CUresult cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream) {
    if (!hGraphExec) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_req req = {
        .hdr = { NV_CU_GRAPH_LAUNCH, 0, (uint64_t)(uintptr_t)c },
        .a0 = (uint64_t)(uintptr_t)hGraphExec,
        .a1 = (uint64_t)(uintptr_t)hStream,
    };
    return cuda_batch_enqueue_2((uint64_t)(uintptr_t)c, &req, sizeof(req), NULL, 0);
}

CUAPI CUresult cuGraphUpload(CUgraphExec hGraphExec, CUstream hStream) {
    if (!hGraphExec) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_GRAPH_UPLOAD, c, (uint64_t)(uintptr_t)hGraphExec,
                   (uint64_t)(uintptr_t)hStream, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuGraphExecDestroy(CUgraphExec hGraphExec) {
    if (!hGraphExec) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    (void)cuda_batch_flush();
    return rpc_u64(NV_CU_GRAPH_EXEC_DESTROY, c, (uint64_t)(uintptr_t)hGraphExec, 0, 0, 0, 0, 0, NULL);
}

/* ============================================================================
 * External Memory & Semaphore Interop (Vulkan <-> CUDA inside same nv-vm)
 * ============================================================================ */
CUAPI CUresult cuImportExternalMemory(CUexternalMemory *extMem_out, const CUDA_EXTERNAL_MEMORY_HANDLE_DESC *memHandleDesc) {
    if (!extMem_out || !memHandleDesc) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_import_ext_req ir = {
        .hdr = { NV_CU_IMPORT_EXT_MEM, 0, (uint64_t)(uintptr_t)c },
        .vk_handle = (uint64_t)(uintptr_t)memHandleDesc->handle.win32.handle,
        .size = memHandleDesc->size,
        .handle_type = (uint32_t)memHandleDesc->type,
        .ext_flags = memHandleDesc->flags,
    };
    struct nv_cu_u64_resp resp;
    uint32_t rlen = 0;
    if (cuda_rpc(&ir, sizeof(ir), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_UNKNOWN;
    if (resp.hdr.cu_result == CUDA_SUCCESS) *extMem_out = (CUexternalMemory)(uintptr_t)resp.r0;
    return resp.hdr.cu_result;
}

CUAPI CUresult cuExternalMemoryGetMappedBuffer(CUdeviceptr *devPtr, CUexternalMemory extMem,
                                               const CUDA_EXTERNAL_MEMORY_BUFFER_DESC *bufferDesc) {
    if (!devPtr || !extMem || !bufferDesc) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_EXT_MEM_GET_BUFFER, c, (uint64_t)(uintptr_t)extMem,
                bufferDesc->offset, bufferDesc->size, bufferDesc->flags, 0, 0, &resp);
    if (r == CUDA_SUCCESS) *devPtr = (CUdeviceptr)resp.r0;
    return r;
}

CUAPI CUresult cuDestroyExternalMemory(CUexternalMemory extMem) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_DESTROY_EXT_MEM, c, (uint64_t)(uintptr_t)extMem, 0, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuImportExternalSemaphore(CUexternalSemaphore *extSem_out, const CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC *semHandleDesc) {
    if (!extSem_out || !semHandleDesc) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_import_ext_req ir = {
        .hdr = { NV_CU_IMPORT_EXT_SEM, 0, (uint64_t)(uintptr_t)c },
        .vk_handle = (uint64_t)(uintptr_t)semHandleDesc->handle.win32.handle,
        .size = 0,
        .handle_type = (uint32_t)semHandleDesc->type,
        .ext_flags = semHandleDesc->flags,
    };
    struct nv_cu_u64_resp resp;
    uint32_t rlen = 0;
    if (cuda_rpc(&ir, sizeof(ir), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_UNKNOWN;
    if (resp.hdr.cu_result == CUDA_SUCCESS) *extSem_out = (CUexternalSemaphore)(uintptr_t)resp.r0;
    return resp.hdr.cu_result;
}

CUAPI CUresult cuSignalExternalSemaphoresAsync(const CUexternalSemaphore *extSemArray,
                                               const CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS *paramsArray,
                                               unsigned int numExtSems, CUstream stream) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    for (unsigned int i = 0; i < numExtSems; i++) {
        struct nv_cu_ext_sem_op_req sr = {
            .hdr = { NV_CU_SIGNAL_EXT_SEM_ASYNC, 0, (uint64_t)(uintptr_t)c },
            .ext_sem_id = (uint64_t)(uintptr_t)extSemArray[i],
            .stream_id = (uint64_t)(uintptr_t)stream,
            .timeline_value = paramsArray ? paramsArray[i].params.fence.value : 0,
            .is_timeline = (paramsArray && paramsArray[i].params.fence.value != 0) ? 1U : 0U,
        };
        struct nv_cu_u64_resp resp;
        uint32_t rlen = 0;
        if (cuda_rpc(&sr, sizeof(sr), &resp, sizeof(resp), &rlen, false, NULL) != 0)
            return CUDA_ERROR_UNKNOWN;
        if (resp.hdr.cu_result != CUDA_SUCCESS) return resp.hdr.cu_result;
    }
    return CUDA_SUCCESS;
}

CUAPI CUresult cuWaitExternalSemaphoresAsync(const CUexternalSemaphore *extSemArray,
                                             const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS *paramsArray,
                                             unsigned int numExtSems, CUstream stream) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    for (unsigned int i = 0; i < numExtSems; i++) {
        struct nv_cu_ext_sem_op_req wr = {
            .hdr = { NV_CU_WAIT_EXT_SEM_ASYNC, 0, (uint64_t)(uintptr_t)c },
            .ext_sem_id = (uint64_t)(uintptr_t)extSemArray[i],
            .stream_id = (uint64_t)(uintptr_t)stream,
            .timeline_value = paramsArray ? paramsArray[i].params.fence.value : 0,
            .is_timeline = (paramsArray && paramsArray[i].params.fence.value != 0) ? 1U : 0U,
        };
        struct nv_cu_u64_resp resp;
        uint32_t rlen = 0;
        if (cuda_rpc(&wr, sizeof(wr), &resp, sizeof(resp), &rlen, false, NULL) != 0)
            return CUDA_ERROR_UNKNOWN;
        if (resp.hdr.cu_result != CUDA_SUCCESS) return resp.hdr.cu_result;
    }
    return CUDA_SUCCESS;
}

CUAPI CUresult cuDestroyExternalSemaphore(CUexternalSemaphore extSem) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_DESTROY_EXT_SEM, c, (uint64_t)(uintptr_t)extSem, 0, 0, 0, 0, 0, NULL);
}

/* ============================================================================
 * Companion Pro/Media Library Bridge Exports (OptiX, NVENC, NVDEC)
 * ============================================================================ */
CUAPI uint64_t nvgpu_cuda_current_ctx_id(void) {
    return (uint64_t)(uintptr_t)cur_ctx();
}

CUAPI CUresult nvgpu_cuda_pro_rpc(const void *req, uint32_t req_len,
                                  void *resp, uint32_t resp_cap, uint32_t *out_len) {
    if (!req || req_len < sizeof(struct nv_cuda_req_hdr)) return CUDA_ERROR_INVALID_VALUE;
    if (!ensure_connected()) return CUDA_ERROR_NO_DEVICE;
    int rc = cuda_rpc(req, req_len, resp, resp_cap, out_len, false, NULL);
    return (rc == 0) ? CUDA_SUCCESS : CUDA_ERROR_NO_DEVICE;
}

CUAPI CUresult nvgpu_cuda_pro_free_blob(uint64_t blob_id) {
    if (blob_id == 0) return CUDA_SUCCESS;
    if (!ensure_connected()) return CUDA_ERROR_NO_DEVICE;
    struct nv_cu_stage_blob_req req;
    memset(&req, 0, sizeof(req));
    req.hdr.fn = NV_CU_STAGE_BLOB;
    req.action = NV_STAGE_BLOB_FREE;
    req.blob_id = blob_id;
    struct nv_cu_u64_resp resp;
    memset(&resp, 0, sizeof(resp));
    uint32_t rlen = 0;
    if (cuda_rpc(&req, sizeof(req), &resp, sizeof(resp), &rlen, false, NULL) != 0 ||
        rlen < sizeof(struct nv_cuda_resp_hdr)) {
        return CUDA_ERROR_NO_DEVICE;
    }
    return resp.hdr.cu_result;
}

CUAPI CUresult nvgpu_cuda_pro_stage_blob(const void *data, size_t size, uint64_t *out_blob_id) {
    if (!data || size == 0 || size > NV_CUDA_MAX_STAGE_BLOB_SIZE || !out_blob_id)
        return CUDA_ERROR_INVALID_VALUE;
    *out_blob_id = 0;
    if (!ensure_connected()) return CUDA_ERROR_NO_DEVICE;

    struct nv_cu_stage_blob_req breq;
    memset(&breq, 0, sizeof(breq));
    breq.hdr.fn = NV_CU_STAGE_BLOB;
    breq.action = NV_STAGE_BLOB_BEGIN;
    breq.total_size = (uint64_t)size;

    struct nv_cu_u64_resp bresp;
    memset(&bresp, 0, sizeof(bresp));
    uint32_t rlen = 0;
    if (cuda_rpc(&breq, sizeof(breq), &bresp, sizeof(bresp), &rlen, false, NULL) != 0 ||
        rlen < sizeof(struct nv_cuda_resp_hdr)) {
        return CUDA_ERROR_NO_DEVICE;
    }
    if (bresp.hdr.cu_result != CUDA_SUCCESS || bresp.r0 == 0) {
        return bresp.hdr.cu_result != CUDA_SUCCESS ? bresp.hdr.cu_result : CUDA_ERROR_OUT_OF_MEMORY;
    }
    uint64_t bid = bresp.r0;

    size_t max_chunk = size < NV_CUDA_STAGE_BLOB_CHUNK_MAX ? size : NV_CUDA_STAGE_BLOB_CHUNK_MAX;
    uint8_t *pkt = (uint8_t *)malloc(sizeof(struct nv_cu_stage_blob_req) + max_chunk);
    if (!pkt) {
        (void)nvgpu_cuda_pro_free_blob(bid);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }

    size_t off = 0;
    while (off < size) {
        size_t chunk = size - off;
        if (chunk > NV_CUDA_STAGE_BLOB_CHUNK_MAX) chunk = NV_CUDA_STAGE_BLOB_CHUNK_MAX;
        struct nv_cu_stage_blob_req wreq;
        memset(&wreq, 0, sizeof(wreq));
        wreq.hdr.fn = NV_CU_STAGE_BLOB;
        wreq.action = NV_STAGE_BLOB_WRITE;
        wreq.chunk_len = (uint32_t)chunk;
        wreq.blob_id = bid;
        wreq.offset = (uint64_t)off;
        memcpy(pkt, &wreq, sizeof(wreq));
        memcpy(pkt + sizeof(wreq), (const uint8_t *)data + off, chunk);

        struct nv_cu_u64_resp wresp;
        memset(&wresp, 0, sizeof(wresp));
        uint32_t wrlen = 0;
        if (cuda_rpc(pkt, (uint32_t)(sizeof(wreq) + chunk), &wresp, sizeof(wresp), &wrlen, false, NULL) != 0 ||
            wrlen < sizeof(struct nv_cuda_resp_hdr) || wresp.hdr.cu_result != CUDA_SUCCESS) {
            free(pkt);
            (void)nvgpu_cuda_pro_free_blob(bid);
            return (wrlen >= sizeof(struct nv_cuda_resp_hdr) && wresp.hdr.cu_result != CUDA_SUCCESS)
                       ? wresp.hdr.cu_result : CUDA_ERROR_UNKNOWN;
        }
        off += chunk;
    }

    free(pkt);
    *out_blob_id = bid;
    return CUDA_SUCCESS;
}

CUAPI CUresult nvgpu_cuda_pro_query_caps(uint32_t optix_abi_probe, size_t optix_table_sz,
                                         struct nv_cu_pro_caps_resp *out) {
    if (!out) return CUDA_ERROR_INVALID_VALUE;
    memset(out, 0, sizeof(*out));
    if (!ensure_connected()) return CUDA_ERROR_NO_DEVICE;
    struct nv_cu_u64_req req = {
        .hdr = { NV_CUDA_OP_PRO_CAPS, 0, (uint64_t)(uintptr_t)cur_ctx() },
        .a0 = optix_abi_probe,
        .a1 = (uint64_t)optix_table_sz,
    };
    uint32_t rlen = 0;
    if (cuda_rpc(&req, sizeof(req), out, sizeof(*out), &rlen, false, NULL) != 0 ||
        rlen < sizeof(struct nv_cuda_resp_hdr)) {
        return CUDA_ERROR_NO_DEVICE;
    }
    return out->hdr.cu_result;
}

CUAPI CUresult nvgpu_cuda_pro_nvenc_max_version(uint32_t *out_ver, int *out_nvenc_status) {
    if (!out_ver) return CUDA_ERROR_INVALID_VALUE;
    *out_ver = 0;
    if (out_nvenc_status) *out_nvenc_status = 1; /* NV_ENC_ERR_NO_ENCODE_DEVICE */
    if (!ensure_connected()) return CUDA_ERROR_NO_DEVICE;
    struct nv_cu_u64_resp resp;
    CUresult r = rpc_u64(NV_CUDA_OP_NVENC_VERSION, cur_ctx(), 0, 0, 0, 0, 0, 0, &resp);
    if (out_nvenc_status) *out_nvenc_status = (int)resp.r1;
    if (r == CUDA_SUCCESS) *out_ver = (uint32_t)resp.r0;
    return r;
}

CUAPI CUresult nvgpu_cuda_pro_cuvid_get_caps(struct nv_cu_cuvid_caps_wire *inout_caps) {
    if (!inout_caps) return CUDA_ERROR_INVALID_VALUE;
    if (!ensure_connected()) return CUDA_ERROR_NO_DEVICE;
    struct nv_cu_cuvid_caps_req req = {
        .hdr = { NV_CUDA_OP_CUVID_GET_CAPS, 0, (uint64_t)(uintptr_t)cur_ctx() },
        .caps = *inout_caps,
    };
    struct nv_cu_cuvid_caps_resp resp;
    memset(&resp, 0, sizeof(resp));
    uint32_t rlen = 0;
    if (cuda_rpc(&req, sizeof(req), &resp, sizeof(resp), &rlen, false, NULL) != 0 ||
        rlen < sizeof(struct nv_cuda_resp_hdr)) {
        return CUDA_ERROR_NO_DEVICE;
    }
    if (rlen >= sizeof(resp)) *inout_caps = resp.caps;
    return resp.hdr.cu_result;
}

CUAPI CUresult nvgpu_cuda_pro_optix_probe_abi(int abi_id, size_t table_sz,
                                              int *out_optix_rc, uint32_t *out_flags,
                                              uint32_t *out_max_abi) {
    if (out_optix_rc) *out_optix_rc = 7802; /* OPTIX_ERROR_LIBRARY_NOT_FOUND */
    if (out_flags) *out_flags = 0;
    if (out_max_abi) *out_max_abi = 0;
    if (!ensure_connected()) return CUDA_ERROR_NO_DEVICE;
    struct nv_cu_u64_resp resp;
    CUresult r = rpc_u64(NV_CUDA_OP_OPTIX_QUERY, cur_ctx(),
                         (uint64_t)(uint32_t)abi_id, (uint64_t)table_sz, 0, 0, 0, 0, &resp);
    if (out_optix_rc) *out_optix_rc = (int)resp.r0;
    if (out_flags) *out_flags = (uint32_t)resp.r1;
    if (out_max_abi) *out_max_abi = (uint32_t)resp.r2;
    return r;
}

/* --- Hardware Video Encode (NVENC) & Decode (NVDEC / CUVID) Session Bridge --- */
static CUresult ensure_video_host_ctx(CUcontext *out_ctx) {
    CUcontext c = cur_ctx();
    if (c) {
        if (out_ctx) *out_ctx = c;
        return CUDA_SUCCESS;
    }
    CUresult r = cuInit(0);
    if (r != CUDA_SUCCESS) return r;
    CUcontext pctx = NULL;
    r = cuDevicePrimaryCtxRetain(&pctx, 0);
    if (r != CUDA_SUCCESS || !pctx) return (r != CUDA_SUCCESS) ? r : CUDA_ERROR_INVALID_CONTEXT;
    (void)cuCtxSetCurrent(pctx);
    if (out_ctx) *out_ctx = pctx;
    return CUDA_SUCCESS;
}

CUAPI CUresult nvgpu_cuda_video_cma_alloc(size_t bytes, void **out_va, uint64_t *out_host_id) {
    if (!out_va || !out_host_id || bytes == 0) return CUDA_ERROR_INVALID_VALUE;
    *out_va = NULL;
    *out_host_id = 0;
    CUcontext c = NULL;
    CUresult r = ensure_video_host_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    void *va = NULL;
    r = cuMemHostAlloc(&va, bytes, 0);
    if (r != CUDA_SUCCESS || !va) return (r != CUDA_SUCCESS) ? r : CUDA_ERROR_OUT_OF_MEMORY;
    uint64_t hid = 0;
    pthread_mutex_lock(&g_state_mtx);
    for (int i = 0; i < MAX_LOCAL_HOSTS; i++) {
        if (g_hosts[i].in_use && g_hosts[i].host_va == (uint8_t *)va) {
            hid = g_hosts[i].host_id;
            break;
        }
    }
    pthread_mutex_unlock(&g_state_mtx);
    if (!hid) {
        (void)cuMemFreeHost(va);
        return CUDA_ERROR_INVALID_VALUE;
    }
    *out_va = va;
    *out_host_id = hid;
    return CUDA_SUCCESS;
}

CUAPI CUresult nvgpu_cuda_video_cma_free(void *va) {
    if (!va) return CUDA_SUCCESS;
    CUcontext c = NULL;
    (void)ensure_video_host_ctx(&c);
    return cuMemFreeHost(va);
}

CUAPI CUresult nvgpu_cuda_video_enc_open(const struct nv_cu_video_enc_open_req *in_req,
                                         struct nv_cu_video_enc_open_resp *out_resp) {
    if (!in_req || !out_resp) return CUDA_ERROR_INVALID_VALUE;
    memset(out_resp, 0, sizeof(*out_resp));
    if (!ensure_connected()) return CUDA_ERROR_NO_DEVICE;
    struct nv_cu_video_enc_open_req req = *in_req;
    req.hdr.fn = NV_CUDA_OP_VIDEO_ENC_OPEN;
    req.hdr.flags = 0;
    req.hdr.ctx_id = (uint64_t)(uintptr_t)cur_ctx();
    uint32_t rlen = 0;
    if (cuda_rpc(&req, sizeof(req), out_resp, sizeof(*out_resp), &rlen, false, NULL) != 0 ||
        rlen < sizeof(struct nv_cuda_resp_hdr)) {
        return CUDA_ERROR_NO_DEVICE;
    }
    return out_resp->hdr.cu_result;
}

CUAPI CUresult nvgpu_cuda_video_enc_frame(const struct nv_cu_video_enc_frame_req *in_req,
                                          const void *inline_in, uint32_t inline_in_len,
                                          struct nv_cu_video_enc_frame_resp *out_resp,
                                          void *inline_out, uint32_t inline_out_cap) {
    if (!in_req || !out_resp) return CUDA_ERROR_INVALID_VALUE;
    memset(out_resp, 0, sizeof(*out_resp));
    if (!ensure_connected()) return CUDA_ERROR_NO_DEVICE;

    struct nv_cu_video_enc_frame_req req = *in_req;
    req.hdr.fn = NV_CUDA_OP_VIDEO_ENC_FRAME;
    req.hdr.flags = 0;
    req.hdr.ctx_id = (uint64_t)(uintptr_t)cur_ctx();

    if (req.cma_host_id != 0 || inline_in_len == 0) {
        uint32_t rlen = 0;
        if (inline_out && inline_out_cap > 0 && req.cma_host_id == 0) {
            size_t rcap = sizeof(*out_resp) + inline_out_cap;
            uint8_t *rbuf = (uint8_t *)malloc(rcap);
            if (!rbuf) return CUDA_ERROR_OUT_OF_MEMORY;
            int st = cuda_rpc(&req, sizeof(req), rbuf, (uint32_t)rcap, &rlen, false, NULL);
            if (st != 0 || rlen < sizeof(*out_resp)) {
                free(rbuf);
                return CUDA_ERROR_NO_DEVICE;
            }
            memcpy(out_resp, rbuf, sizeof(*out_resp));
            if (out_resp->bitstream_len > 0 && out_resp->bitstream_len <= inline_out_cap &&
                rlen >= sizeof(*out_resp) + out_resp->bitstream_len) {
                memcpy(inline_out, rbuf + sizeof(*out_resp), out_resp->bitstream_len);
            }
            free(rbuf);
            return out_resp->hdr.cu_result;
        }
        if (cuda_rpc(&req, sizeof(req), out_resp, sizeof(*out_resp), &rlen, false, NULL) != 0 ||
            rlen < sizeof(struct nv_cuda_resp_hdr)) {
            return CUDA_ERROR_NO_DEVICE;
        }
        return out_resp->hdr.cu_result;
    }

    size_t send_len = sizeof(req) + inline_in_len;
    size_t rcap = sizeof(*out_resp) + inline_out_cap;
    uint8_t *sbuf = (uint8_t *)malloc(send_len);
    uint8_t *rbuf = (uint8_t *)malloc(rcap);
    if (!sbuf || !rbuf) {
        free(sbuf);
        free(rbuf);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    memcpy(sbuf, &req, sizeof(req));
    memcpy(sbuf + sizeof(req), inline_in, inline_in_len);
    uint32_t rlen = 0;
    int st = cuda_rpc(sbuf, (uint32_t)send_len, rbuf, (uint32_t)rcap, &rlen, false, NULL);
    free(sbuf);
    if (st != 0 || rlen < sizeof(struct nv_cuda_resp_hdr)) {
        free(rbuf);
        return CUDA_ERROR_NO_DEVICE;
    }
    memcpy(out_resp, rbuf, rlen < sizeof(*out_resp) ? rlen : sizeof(*out_resp));
    if (inline_out && out_resp->bitstream_len > 0) {
        if (out_resp->bitstream_len > inline_out_cap) {
            free(rbuf);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        if (rlen >= sizeof(*out_resp) + out_resp->bitstream_len) {
            memcpy(inline_out, rbuf + sizeof(*out_resp), out_resp->bitstream_len);
        }
    }
    free(rbuf);
    return out_resp->hdr.cu_result;
}

CUAPI CUresult nvgpu_cuda_video_enc_close(uint64_t enc_id) {
    if (!enc_id) return CUDA_SUCCESS;
    if (!ensure_connected()) return CUDA_ERROR_NO_DEVICE;
    return rpc_u64(NV_CUDA_OP_VIDEO_ENC_CLOSE, cur_ctx(), enc_id, 0, 0, 0, 0, 0, NULL);
}

CUAPI CUresult nvgpu_cuda_video_dec_open(const struct nv_cu_video_dec_open_req *in_req,
                                         const void *extradata,
                                         struct nv_cu_video_dec_open_resp *out_resp) {
    if (!in_req || !out_resp) return CUDA_ERROR_INVALID_VALUE;
    memset(out_resp, 0, sizeof(*out_resp));
    if (!ensure_connected()) return CUDA_ERROR_NO_DEVICE;

    struct nv_cu_video_dec_open_req req = *in_req;
    req.hdr.fn = NV_CUDA_OP_VIDEO_DEC_OPEN;
    req.hdr.flags = 0;
    req.hdr.ctx_id = (uint64_t)(uintptr_t)cur_ctx();
    if (!extradata) req.extradata_len = 0;

    size_t send_len = sizeof(req) + req.extradata_len;
    uint8_t *sbuf = (uint8_t *)malloc(send_len);
    if (!sbuf) return CUDA_ERROR_OUT_OF_MEMORY;
    memcpy(sbuf, &req, sizeof(req));
    if (req.extradata_len > 0) memcpy(sbuf + sizeof(req), extradata, req.extradata_len);

    uint32_t rlen = 0;
    int st = cuda_rpc(sbuf, (uint32_t)send_len, out_resp, sizeof(*out_resp), &rlen, false, NULL);
    free(sbuf);
    if (st != 0 || rlen < sizeof(struct nv_cuda_resp_hdr)) return CUDA_ERROR_NO_DEVICE;
    return out_resp->hdr.cu_result;
}

static CUresult video_dec_rpc_common(uint32_t op,
                                     const struct nv_cu_video_dec_pkt_req *in_req,
                                     const void *inline_pkt,
                                     struct nv_cu_video_dec_frame_resp *out_resp,
                                     void *inline_out, uint32_t inline_out_cap) {
    if (!in_req || !out_resp) return CUDA_ERROR_INVALID_VALUE;
    memset(out_resp, 0, sizeof(*out_resp));
    if (!ensure_connected()) return CUDA_ERROR_NO_DEVICE;

    struct nv_cu_video_dec_pkt_req req = *in_req;
    req.hdr.fn = op;
    req.hdr.flags = 0;
    req.hdr.ctx_id = (uint64_t)(uintptr_t)cur_ctx();

    if (req.cma_host_id != 0) {
        uint32_t rlen = 0;
        if (cuda_rpc(&req, sizeof(req), out_resp, sizeof(*out_resp), &rlen, false, NULL) != 0 ||
            rlen < sizeof(struct nv_cuda_resp_hdr)) {
            return CUDA_ERROR_NO_DEVICE;
        }
        return out_resp->hdr.cu_result;
    }

    uint32_t pkt_bytes = (op == NV_CUDA_OP_VIDEO_DEC_PACKET && inline_pkt) ? req.pkt_len : 0U;
    req.pkt_len = pkt_bytes;
    size_t send_len = sizeof(req) + pkt_bytes;
    size_t rcap = sizeof(*out_resp) + inline_out_cap;
    uint8_t *sbuf = (uint8_t *)malloc(send_len);
    uint8_t *rbuf = (uint8_t *)malloc(rcap);
    if (!sbuf || !rbuf) {
        free(sbuf);
        free(rbuf);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    memcpy(sbuf, &req, sizeof(req));
    if (pkt_bytes > 0) memcpy(sbuf + sizeof(req), inline_pkt, pkt_bytes);

    uint32_t rlen = 0;
    int st = cuda_rpc(sbuf, (uint32_t)send_len, rbuf, (uint32_t)rcap, &rlen, false, NULL);
    free(sbuf);
    if (st != 0 || rlen < sizeof(struct nv_cuda_resp_hdr)) {
        free(rbuf);
        return CUDA_ERROR_NO_DEVICE;
    }
    memcpy(out_resp, rbuf, rlen < sizeof(*out_resp) ? rlen : sizeof(*out_resp));
    if (out_resp->got_frame && inline_out) {
        uint32_t fbytes = out_resp->luma_bytes + out_resp->chroma_bytes;
        if (fbytes > inline_out_cap) {
            free(rbuf);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        if (rlen >= sizeof(*out_resp) + fbytes) {
            memcpy(inline_out, rbuf + sizeof(*out_resp), fbytes);
        }
    }
    free(rbuf);
    return out_resp->hdr.cu_result;
}

CUAPI CUresult nvgpu_cuda_video_dec_packet(const struct nv_cu_video_dec_pkt_req *in_req,
                                           const void *inline_pkt,
                                           struct nv_cu_video_dec_frame_resp *out_resp,
                                           void *inline_out, uint32_t inline_out_cap) {
    return video_dec_rpc_common(NV_CUDA_OP_VIDEO_DEC_PACKET, in_req, inline_pkt,
                                out_resp, inline_out, inline_out_cap);
}

CUAPI CUresult nvgpu_cuda_video_dec_pull(uint64_t dec_id, uint64_t cma_host_id,
                                         uint64_t out_cma_off, uint32_t out_cma_cap,
                                         uint32_t out_pitch,
                                         struct nv_cu_video_dec_frame_resp *out_resp,
                                         void *inline_out, uint32_t inline_out_cap) {
    struct nv_cu_video_dec_pkt_req req;
    memset(&req, 0, sizeof(req));
    req.dec_id = dec_id;
    req.cma_host_id = cma_host_id;
    req.out_cma_off = out_cma_off;
    req.out_cma_cap = out_cma_cap;
    req.out_pitch = out_pitch;
    return video_dec_rpc_common(NV_CUDA_OP_VIDEO_DEC_PULL, &req, NULL,
                                out_resp, inline_out, inline_out_cap);
}

CUAPI CUresult nvgpu_cuda_video_dec_close(uint64_t dec_id) {
    if (!dec_id) return CUDA_SUCCESS;
    if (!ensure_connected()) return CUDA_ERROR_NO_DEVICE;
    return rpc_u64(NV_CUDA_OP_VIDEO_DEC_CLOSE, cur_ctx(), dec_id, 0, 0, 0, 0, 0, NULL);
}

/* ============================================================================
 * cuGetProcAddress / cuGetProcAddress_v2 (CUDA 3.2 .. 13.x symbol table)
 * ============================================================================ */
CUAPI CUresult cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, uint64_t flags);
CUAPI CUresult cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion,
                                   uint64_t flags, int *symbolStatus);

static const struct { const char *name; void *fn; } g_proc_table[] = {
    { "cuGetProcAddress", (void *)cuGetProcAddress },
    { "cuGetProcAddress_v2", (void *)cuGetProcAddress_v2 },
    { "cuInit", (void *)cuInit },
    { "cuDriverGetVersion", (void *)cuDriverGetVersion },
    { "cuGetErrorName", (void *)cuGetErrorName },
    { "cuGetErrorString", (void *)cuGetErrorString },
    { "cuDeviceGetCount", (void *)cuDeviceGetCount },
    { "cuDeviceGet", (void *)cuDeviceGet },
    { "cuDeviceGetName", (void *)cuDeviceGetName },
    { "cuDeviceGetUuid", (void *)cuDeviceGetUuid },
    { "cuDeviceGetUuid_v2", (void *)cuDeviceGetUuid_v2 },
    { "cuDeviceTotalMem", (void *)cuDeviceTotalMem_v2 },
    { "cuDeviceTotalMem_v2", (void *)cuDeviceTotalMem_v2 },
    { "cuDeviceGetAttribute", (void *)cuDeviceGetAttribute },
    { "cuDeviceComputeCapability", (void *)cuDeviceComputeCapability },
    { "cuDeviceGetPCIBusId", (void *)cuDeviceGetPCIBusId },
    { "cuDeviceGetByPCIBusId", (void *)cuDeviceGetByPCIBusId },
    { "cuDeviceCanAccessPeer", (void *)cuDeviceCanAccessPeer },
    { "cuCtxCreate", (void *)cuCtxCreate_v2 },
    { "cuCtxCreate_v2", (void *)cuCtxCreate_v2 },
    { "cuCtxCreate_v3", (void *)cuCtxCreate_v3 },
    { "cuCtxDestroy", (void *)cuCtxDestroy_v2 },
    { "cuCtxDestroy_v2", (void *)cuCtxDestroy_v2 },
    { "cuCtxPushCurrent", (void *)cuCtxPushCurrent_v2 },
    { "cuCtxPushCurrent_v2", (void *)cuCtxPushCurrent_v2 },
    { "cuCtxPopCurrent", (void *)cuCtxPopCurrent_v2 },
    { "cuCtxPopCurrent_v2", (void *)cuCtxPopCurrent_v2 },
    { "cuCtxSetCurrent", (void *)cuCtxSetCurrent },
    { "cuCtxGetCurrent", (void *)cuCtxGetCurrent },
    { "cuCtxGetDevice", (void *)cuCtxGetDevice },
    { "cuCtxSynchronize", (void *)cuCtxSynchronize },
    { "cuCtxGetApiVersion", (void *)cuCtxGetApiVersion },
    { "cuCtxGetLimit", (void *)cuCtxGetLimit },
    { "cuCtxSetLimit", (void *)cuCtxSetLimit },
    { "cuCtxGetCacheConfig", (void *)cuCtxGetCacheConfig },
    { "cuCtxSetCacheConfig", (void *)cuCtxSetCacheConfig },
    { "cuCtxGetFlags", (void *)cuCtxGetFlags },
    { "cuDevicePrimaryCtxRetain", (void *)cuDevicePrimaryCtxRetain },
    { "cuDevicePrimaryCtxRelease", (void *)cuDevicePrimaryCtxRelease_v2 },
    { "cuDevicePrimaryCtxRelease_v2", (void *)cuDevicePrimaryCtxRelease_v2 },
    { "cuDevicePrimaryCtxReset", (void *)cuDevicePrimaryCtxReset_v2 },
    { "cuDevicePrimaryCtxReset_v2", (void *)cuDevicePrimaryCtxReset_v2 },
    { "cuDevicePrimaryCtxGetState", (void *)cuDevicePrimaryCtxGetState },
    { "cuDevicePrimaryCtxSetFlags", (void *)cuDevicePrimaryCtxSetFlags_v2 },
    { "cuDevicePrimaryCtxSetFlags_v2", (void *)cuDevicePrimaryCtxSetFlags_v2 },
    { "cuMemAlloc", (void *)cuMemAlloc_v2 },
    { "cuMemAlloc_v2", (void *)cuMemAlloc_v2 },
    { "cuMemAllocPitch", (void *)cuMemAllocPitch_v2 },
    { "cuMemAllocPitch_v2", (void *)cuMemAllocPitch_v2 },
    { "cuMemFree", (void *)cuMemFree_v2 },
    { "cuMemFree_v2", (void *)cuMemFree_v2 },
    { "cuMemGetInfo", (void *)cuMemGetInfo_v2 },
    { "cuMemGetInfo_v2", (void *)cuMemGetInfo_v2 },
    { "cuMemGetAddressRange", (void *)cuMemGetAddressRange_v2 },
    { "cuMemGetAddressRange_v2", (void *)cuMemGetAddressRange_v2 },
    { "cuPointerGetAttribute", (void *)cuPointerGetAttribute },
    { "cuPointerGetAttributes", (void *)cuPointerGetAttributes },
    { "cuMemAllocManaged", (void *)cuMemAllocManaged },
    { "cuMemPrefetchAsync", (void *)cuMemPrefetchAsync },
    { "cuMemPrefetchAsync_v2", (void *)cuMemPrefetchAsync_v2 },
    { "cuMemAdvise", (void *)cuMemAdvise },
    { "cuMemAdvise_v2", (void *)cuMemAdvise_v2 },
    { "cuMemHostAlloc", (void *)cuMemHostAlloc },
    { "cuMemAllocHost", (void *)cuMemAllocHost_v2 },
    { "cuMemAllocHost_v2", (void *)cuMemAllocHost_v2 },
    { "cuMemFreeHost", (void *)cuMemFreeHost },
    { "cuMemHostGetDevicePointer", (void *)cuMemHostGetDevicePointer_v2 },
    { "cuMemHostGetDevicePointer_v2", (void *)cuMemHostGetDevicePointer_v2 },
    { "cuMemHostGetFlags", (void *)cuMemHostGetFlags },
    { "cuMemcpy", (void *)cuMemcpy },
    { "cuMemcpyAsync", (void *)cuMemcpyAsync },
    { "cuMemcpyHtoD", (void *)cuMemcpyHtoD_v2 },
    { "cuMemcpyHtoD_v2", (void *)cuMemcpyHtoD_v2 },
    { "cuMemcpyHtoDAsync", (void *)cuMemcpyHtoDAsync_v2 },
    { "cuMemcpyHtoDAsync_v2", (void *)cuMemcpyHtoDAsync_v2 },
    { "cuMemcpyDtoH", (void *)cuMemcpyDtoH_v2 },
    { "cuMemcpyDtoH_v2", (void *)cuMemcpyDtoH_v2 },
    { "cuMemcpyDtoHAsync", (void *)cuMemcpyDtoHAsync_v2 },
    { "cuMemcpyDtoHAsync_v2", (void *)cuMemcpyDtoHAsync_v2 },
    { "cuMemcpyDtoD", (void *)cuMemcpyDtoD_v2 },
    { "cuMemcpyDtoD_v2", (void *)cuMemcpyDtoD_v2 },
    { "cuMemcpyDtoDAsync", (void *)cuMemcpyDtoDAsync_v2 },
    { "cuMemcpyDtoDAsync_v2", (void *)cuMemcpyDtoDAsync_v2 },
    { "cuMemcpy2D", (void *)cuMemcpy2D_v2 },
    { "cuMemcpy2D_v2", (void *)cuMemcpy2D_v2 },
    { "cuMemcpy2DUnaligned", (void *)cuMemcpy2DUnaligned_v2 },
    { "cuMemcpy2DUnaligned_v2", (void *)cuMemcpy2DUnaligned_v2 },
    { "cuMemcpy2DAsync", (void *)cuMemcpy2DAsync_v2 },
    { "cuMemcpy2DAsync_v2", (void *)cuMemcpy2DAsync_v2 },
    { "cuMemcpy3D", (void *)cuMemcpy3D_v2 },
    { "cuMemcpy3D_v2", (void *)cuMemcpy3D_v2 },
    { "cuMemcpy3DAsync", (void *)cuMemcpy3DAsync_v2 },
    { "cuMemcpy3DAsync_v2", (void *)cuMemcpy3DAsync_v2 },
    { "cuMemsetD8", (void *)cuMemsetD8_v2 },
    { "cuMemsetD8_v2", (void *)cuMemsetD8_v2 },
    { "cuMemsetD8Async", (void *)cuMemsetD8Async },
    { "cuMemsetD16", (void *)cuMemsetD16_v2 },
    { "cuMemsetD16_v2", (void *)cuMemsetD16_v2 },
    { "cuMemsetD16Async", (void *)cuMemsetD16Async },
    { "cuMemsetD32", (void *)cuMemsetD32_v2 },
    { "cuMemsetD32_v2", (void *)cuMemsetD32_v2 },
    { "cuMemsetD32Async", (void *)cuMemsetD32Async },
    { "cuArrayCreate", (void *)cuArrayCreate_v2 },
    { "cuArrayCreate_v2", (void *)cuArrayCreate_v2 },
    { "cuArrayGetDescriptor", (void *)cuArrayGetDescriptor_v2 },
    { "cuArrayGetDescriptor_v2", (void *)cuArrayGetDescriptor_v2 },
    { "cuArray3DCreate", (void *)cuArray3DCreate_v2 },
    { "cuArray3DCreate_v2", (void *)cuArray3DCreate_v2 },
    { "cuArray3DGetDescriptor", (void *)cuArray3DGetDescriptor_v2 },
    { "cuArray3DGetDescriptor_v2", (void *)cuArray3DGetDescriptor_v2 },
    { "cuArrayDestroy", (void *)cuArrayDestroy },
    { "cuMipmappedArrayCreate", (void *)cuMipmappedArrayCreate },
    { "cuMipmappedArrayGetLevel", (void *)cuMipmappedArrayGetLevel },
    { "cuMipmappedArrayDestroy", (void *)cuMipmappedArrayDestroy },
    { "cuTexObjectCreate", (void *)cuTexObjectCreate },
    { "cuTexObjectDestroy", (void *)cuTexObjectDestroy },
    { "cuTexObjectGetResourceDesc", (void *)cuTexObjectGetResourceDesc },
    { "cuTexObjectGetTextureDesc", (void *)cuTexObjectGetTextureDesc },
    { "cuTexObjectGetResourceViewDesc", (void *)cuTexObjectGetResourceViewDesc },
    { "cuModuleLoad", (void *)cuModuleLoad },
    { "cuModuleLoadData", (void *)cuModuleLoadData },
    { "cuModuleLoadDataEx", (void *)cuModuleLoadDataEx },
    { "cuModuleLoadFatBinary", (void *)cuModuleLoadFatBinary },
    { "cuModuleUnload", (void *)cuModuleUnload },
    { "cuModuleGetFunction", (void *)cuModuleGetFunction },
    { "cuModuleGetGlobal", (void *)cuModuleGetGlobal_v2 },
    { "cuModuleGetGlobal_v2", (void *)cuModuleGetGlobal_v2 },
    { "cuFuncGetAttribute", (void *)cuFuncGetAttribute },
    { "cuFuncSetAttribute", (void *)cuFuncSetAttribute },
    { "cuFuncSetCacheConfig", (void *)cuFuncSetCacheConfig },
    { "cuOccupancyMaxActiveBlocksPerMultiprocessor", (void *)cuOccupancyMaxActiveBlocksPerMultiprocessor },
    { "cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags", (void *)cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags },
    { "cuOccupancyMaxPotentialBlockSize", (void *)cuOccupancyMaxPotentialBlockSize },
    { "cuOccupancyMaxPotentialBlockSizeWithFlags", (void *)cuOccupancyMaxPotentialBlockSizeWithFlags },
    { "cuLinkCreate", (void *)cuLinkCreate_v2 },
    { "cuLinkCreate_v2", (void *)cuLinkCreate_v2 },
    { "cuLinkAddData", (void *)cuLinkAddData_v2 },
    { "cuLinkAddData_v2", (void *)cuLinkAddData_v2 },
    { "cuLinkComplete", (void *)cuLinkComplete },
    { "cuLinkDestroy", (void *)cuLinkDestroy },
    { "cuLaunchKernel", (void *)cuLaunchKernel },
    { "cuLaunchCooperativeKernel", (void *)cuLaunchCooperativeKernel },
    { "cuLaunchKernelEx", (void *)cuLaunchKernelEx },
    { "cuStreamCreate", (void *)cuStreamCreate },
    { "cuStreamCreateWithPriority", (void *)cuStreamCreateWithPriority },
    { "cuStreamDestroy", (void *)cuStreamDestroy_v2 },
    { "cuStreamDestroy_v2", (void *)cuStreamDestroy_v2 },
    { "cuStreamSynchronize", (void *)cuStreamSynchronize },
    { "cuStreamQuery", (void *)cuStreamQuery },
    { "cuStreamWaitEvent", (void *)cuStreamWaitEvent },
    { "cuStreamGetFlags", (void *)cuStreamGetFlags },
    { "cuStreamGetPriority", (void *)cuStreamGetPriority },
    { "cuEventCreate", (void *)cuEventCreate },
    { "cuEventDestroy", (void *)cuEventDestroy_v2 },
    { "cuEventDestroy_v2", (void *)cuEventDestroy_v2 },
    { "cuEventRecord", (void *)cuEventRecord },
    { "cuEventRecordWithFlags", (void *)cuEventRecordWithFlags },
    { "cuEventSynchronize", (void *)cuEventSynchronize },
    { "cuEventQuery", (void *)cuEventQuery },
    { "cuEventElapsedTime", (void *)cuEventElapsedTime },
    { "cuMemGetAllocationGranularity", (void *)cuMemGetAllocationGranularity },
    { "cuMemAddressReserve", (void *)cuMemAddressReserve },
    { "cuMemAddressFree", (void *)cuMemAddressFree },
    { "cuMemCreate", (void *)cuMemCreate },
    { "cuMemRelease", (void *)cuMemRelease },
    { "cuMemMap", (void *)cuMemMap },
    { "cuMemUnmap", (void *)cuMemUnmap },
    { "cuMemSetAccess", (void *)cuMemSetAccess },
    { "cuMemGetAccess", (void *)cuMemGetAccess },
    { "cuStreamBeginCapture", (void *)cuStreamBeginCapture_v2 },
    { "cuStreamBeginCapture_v2", (void *)cuStreamBeginCapture_v2 },
    { "cuStreamEndCapture", (void *)cuStreamEndCapture },
    { "cuStreamIsCapturing", (void *)cuStreamIsCapturing },
    { "cuGraphCreate", (void *)cuGraphCreate },
    { "cuGraphDestroy", (void *)cuGraphDestroy },
    { "cuGraphInstantiate", (void *)cuGraphInstantiate_v2 },
    { "cuGraphInstantiate_v2", (void *)cuGraphInstantiate_v2 },
    { "cuGraphInstantiateWithFlags", (void *)cuGraphInstantiateWithFlags },
    { "cuGraphLaunch", (void *)cuGraphLaunch },
    { "cuGraphUpload", (void *)cuGraphUpload },
    { "cuGraphExecDestroy", (void *)cuGraphExecDestroy },
    { "cuImportExternalMemory", (void *)cuImportExternalMemory },
    { "cuExternalMemoryGetMappedBuffer", (void *)cuExternalMemoryGetMappedBuffer },
    { "cuDestroyExternalMemory", (void *)cuDestroyExternalMemory },
    { "cuImportExternalSemaphore", (void *)cuImportExternalSemaphore },
    { "cuSignalExternalSemaphoresAsync", (void *)cuSignalExternalSemaphoresAsync },
    { "cuWaitExternalSemaphoresAsync", (void *)cuWaitExternalSemaphoresAsync },
    { "cuDestroyExternalSemaphore", (void *)cuDestroyExternalSemaphore },
    { NULL, NULL }
};

CUAPI CUresult cuGetProcAddress(const char *symbol, void **pfn, int cudaVersion, uint64_t flags) {
    if (!symbol || !pfn) return CUDA_ERROR_INVALID_VALUE;
    *pfn = NULL;
    if (flags > 2 || cudaVersion <= 0) return CUDA_ERROR_INVALID_VALUE;
    if (flags == 2 || cudaVersion < 3020 || cudaVersion > 13090) return CUDA_ERROR_NOT_SUPPORTED;
    /* CUDA 12.2+ / 13.x maps bare cuMemPrefetchAsync / cuMemAdvise to CUmemLocation (_v2) */
    if (cudaVersion >= 12020) {
        if (strcmp(symbol, "cuMemPrefetchAsync") == 0) {
            *pfn = (void *)cuMemPrefetchAsync_v2;
            return CUDA_SUCCESS;
        }
        if (strcmp(symbol, "cuMemAdvise") == 0) {
            *pfn = (void *)cuMemAdvise_v2;
            return CUDA_SUCCESS;
        }
    }
    for (size_t i = 0; g_proc_table[i].name != NULL; i++) {
        if (strcmp(symbol, g_proc_table[i].name) == 0) {
            *pfn = g_proc_table[i].fn;
            return CUDA_SUCCESS;
        }
    }
    return CUDA_ERROR_NOT_FOUND;
}

CUAPI CUresult cuGetProcAddress_v2(const char *symbol, void **pfn, int cudaVersion,
                                   uint64_t flags, int *symbolStatus) {
    CUresult r = cuGetProcAddress(symbol, pfn, cudaVersion, flags);
    if (symbolStatus) {
        *symbolStatus = (r == CUDA_SUCCESS) ? 0 : (r == CUDA_ERROR_NOT_SUPPORTED ? 2 : 1);
    }
    return r;
}

__attribute__((destructor))
static void libcuda_macos_fini(void) {
    if (__atomic_load_n(&g_connected, __ATOMIC_ACQUIRE) &&
        __atomic_load_n(&g_batch_cmds, __ATOMIC_ACQUIRE) > 0) {
        (void)cuda_batch_flush();
    }
    if (g_shm) { munmap(g_shm, g_shm_size); g_shm = NULL; g_ctrl = NULL; }
    if (g_ram_fd >= 0) { close(g_ram_fd); g_ram_fd = -1; }
    if (g_sock_fd >= 0) { close(g_sock_fd); g_sock_fd = -1; }
}
