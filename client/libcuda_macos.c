/*
 * libcuda_macos.c — Universal macOS (arm64 + x86_64) CUDA 13 Driver API library.
 *
 * Connects to the running nv-vm Linux micro-VM over its direct shared-memory
 * 16-channel bridge (g_ctrl_shm, bypassing AF_UNIX on hot paths!) and drives
 * unmodified NVIDIA 620.85.02 libcuda.so.1 + libnvidia-ptxjitcompiler.so on
 * RTX 50-series Blackwell hardware.
 *
 * Features:
 *   - ~120 CUDA 12/13 Driver API entrypoints + cuGetProcAddress / _v2
 *   - Full PTX -> sm_120 JIT, CUBIN, Fatbinary, and cuLink* JIT linker
 *   - Zero-copy DART CMA cuMemHostAlloc / cuMemAllocHost (NV_BRIDGE_FD_RAM)
 *   - Exact kernelParams** packing via cuFuncGetParamInfo (no guessing)
 *   - Virtual Memory Management (cuMemCreate / AddressReserve / Map / SetAccess)
 *   - CUDA Graphs (capture, instantiate, launch, upload)
 *   - Same-VM Vulkan <-> CUDA External Memory & Semaphore interop
 *   - Per-thread CUDA context stack + concurrent multi-channel execution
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
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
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
typedef uint64_t CUmemGenericAllocationHandle;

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
} CUDA_MEMCPY2D;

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

    const char *cands[4] = {
        getenv("NVK_VKD_SOCK"),
        "/tmp/nvk_vkd.sock",
        "/tmp/nvgpu_vkd.sock",
        NULL
    };
    int fd = -1;
    for (int i = 0; i < 3 && fd < 0; i++) {
        fd = try_connect_path(cands[i]);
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

/* Perform one NV_BRIDGE_OP_CUDA_CALL via direct shm (fast path) or AF_UNIX (for SCM_RIGHTS FD). */
static int cuda_rpc(const void *req, uint32_t req_len,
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
 * Per-Thread Context Stack, Host CMA Table & Function Parameter Cache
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

#define MAX_LOCAL_CTXS   64
#define MAX_LOCAL_HOSTS  256
#define MAX_LOCAL_FUNCS  1024
#define MAX_LOCAL_LINKS  32

typedef struct {
    bool        in_use;
    CUlinkState ls;
    void       *cubin_buf;
    size_t      cubin_sz;
} local_link_t;

static pthread_mutex_t g_state_mtx = PTHREAD_MUTEX_INITIALIZER;
static local_ctx_t     g_ctxs[MAX_LOCAL_CTXS];
static local_host_t    g_hosts[MAX_LOCAL_HOSTS];
static local_func_t    g_funcs[MAX_LOCAL_FUNCS];
static local_link_t    g_links[MAX_LOCAL_LINKS];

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
    case CUDA_ERROR_NO_DEVICE:        *pStr = "CUDA_ERROR_NO_DEVICE"; return CUDA_SUCCESS;
    case CUDA_ERROR_INVALID_DEVICE:   *pStr = "CUDA_ERROR_INVALID_DEVICE"; return CUDA_SUCCESS;
    case CUDA_ERROR_INVALID_IMAGE:    *pStr = "CUDA_ERROR_INVALID_IMAGE"; return CUDA_SUCCESS;
    case CUDA_ERROR_INVALID_CONTEXT:  *pStr = "CUDA_ERROR_INVALID_CONTEXT"; return CUDA_SUCCESS;
    case CUDA_ERROR_NO_BINARY_FOR_GPU:*pStr = "CUDA_ERROR_NO_BINARY_FOR_GPU"; return CUDA_SUCCESS;
    case CUDA_ERROR_FILE_NOT_FOUND:   *pStr = "CUDA_ERROR_FILE_NOT_FOUND"; return CUDA_SUCCESS;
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
    return rpc_u64(NV_CU_CTX_SYNC, c, 0, 0, 0, 0, 0, 0, NULL);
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
 * Device Memory, Pointers & Zero-Copy CMA Host Memory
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
    }
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_POINTER_GET_ATTRIBUTE, c, (uint64_t)(int64_t)attribute, ptr, 0, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) {
        if (attribute == 2 || attribute == 6 || attribute == 7 || attribute == 9) {
            *(unsigned int *)data = (unsigned int)resp.r0;
        } else {
            *(uint64_t *)data = resp.r0;
        }
    }
    return r;
}

CUAPI CUresult cuPointerGetAttributes(unsigned int numAttributes, int *attributes,
                                      void **data, CUdeviceptr ptr) {
    if (!attributes || !data) return CUDA_ERROR_INVALID_VALUE;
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
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_MEM_PREFETCH_ASYNC, c, devPtr, count, (uint64_t)(int64_t)dstDevice,
                   (uint64_t)(uintptr_t)hStream, 0, 0, NULL);
}

CUAPI CUresult cuMemAdvise(CUdeviceptr devPtr, size_t count, int advice, CUdevice device) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_MEM_ADVISE, c, devPtr, count, (uint64_t)(int64_t)advice,
                   (uint64_t)(int64_t)device, 0, 0, NULL);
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
 * Memory Transfers & Memsets (zero-copy CMA fast path + automatic chunking)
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
        struct nv_cu_u64_resp resp;
        uint32_t rlen = 0;
        if (cuda_rpc(&mr, sizeof(mr), &resp, sizeof(resp), &rlen, false, NULL) != 0)
            return CUDA_ERROR_UNKNOWN;
        return resp.hdr.cu_result;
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
        return resp.hdr.cu_result;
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
    return CUDA_SUCCESS;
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
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_memcpy_req mr = {
        .hdr = { NV_CU_MEMCPY_D2D, NV_CU_COPY_FLAG_ASYNC, (uint64_t)(uintptr_t)c },
        .dst = dst, .src = src, .size = bytes, .stream_id = (uint64_t)(uintptr_t)s,
    };
    struct nv_cu_u64_resp resp;
    uint32_t rlen = 0;
    if (cuda_rpc(&mr, sizeof(mr), &resp, sizeof(resp), &rlen, false, NULL) != 0)
        return CUDA_ERROR_UNKNOWN;
    return resp.hdr.cu_result;
}
CUAPI CUresult cuMemcpyDtoDAsync(CUdeviceptr dst, CUdeviceptr src, size_t bytes, CUstream s) {
    return cuMemcpyDtoDAsync_v2(dst, src, bytes, s);
}
CUAPI CUresult cuMemcpyDtoD_v2(CUdeviceptr dst, CUdeviceptr src, size_t bytes) {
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
 * Modules, PTX JIT, Fatbinaries, Functions & Linker
 * ============================================================================ */
static size_t detect_image_size(const void *image) {
    const uint8_t *p = (const uint8_t *)image;
    const size_t limit = NV_BRIDGE_BIG_SIZE - sizeof(struct nv_cu_mod_load_req) - 64;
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
        uint64_t e_shoff = 0;
        uint16_t e_shentsize = 0, e_shnum = 0;
        memcpy(&e_shoff, p + 40, 8);
        memcpy(&e_shentsize, p + 58, 2);
        memcpy(&e_shnum, p + 60, 2);
        if (e_shentsize != 64 || !e_shnum || e_shoff > limit ||
            (uint64_t)e_shnum * e_shentsize > limit - e_shoff) return 0;
        size_t sz = (size_t)(e_shoff + (uint64_t)e_shentsize * e_shnum);
        for (uint16_t i = 0; i < e_shnum; i++) {
            const uint8_t *sh = p + e_shoff + (size_t)i * e_shentsize;
            uint32_t sh_type = 0;
            uint64_t sh_off = 0, sh_sz = 0;
            memcpy(&sh_type, sh + 4, 4);
            memcpy(&sh_off, sh + 24, 8);
            memcpy(&sh_sz, sh + 32, 8);
            if (sh_type != 8 && sh_off <= limit && sh_sz <= limit - sh_off && sh_off + sh_sz > sz)
                sz = (size_t)(sh_off + sh_sz);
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
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    size_t pkt_sz = sizeof(struct nv_cu_mod_load_req) + sz;
    if (pkt_sz > NV_BRIDGE_BIG_SIZE) return CUDA_ERROR_OUT_OF_MEMORY;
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
    if (sz <= 0 || (size_t)sz > NV_BRIDGE_BIG_SIZE - 4096U) { fclose(fp); return CUDA_ERROR_INVALID_IMAGE; }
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
    if (!numBlocks) return CUDA_ERROR_INVALID_VALUE;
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

CUAPI CUresult cuOccupancyMaxPotentialBlockSize(
    int *minGridSize, int *blockSize, CUfunction func, void *cb, size_t dynamicSMemSize, int blockSizeLimit) {
    (void)cb;
    if (!minGridSize || !blockSize) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    struct nv_cu_u64_resp resp;
    r = rpc_u64(NV_CU_OCCUPANCY_POTENTIAL_SIZE, c, (uint64_t)(uintptr_t)func,
                dynamicSMemSize, (uint64_t)(int64_t)blockSizeLimit, 0, 0, 0, &resp);
    if (r == CUDA_SUCCESS) { *minGridSize = (int)resp.r0; *blockSize = (int)resp.r1; }
    return r;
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
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    size_t pkt_sz = sizeof(struct nv_cu_link_add_req) + size;
    if (pkt_sz > NV_BRIDGE_BIG_SIZE) return CUDA_ERROR_OUT_OF_MEMORY;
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
 * Kernel Launches (exact parameter packing via cuFuncGetParamInfo)
 * ============================================================================ */
static CUresult do_launch(uint32_t op, CUfunction f,
                          unsigned int gx, unsigned int gy, unsigned int gz,
                          unsigned int bx, unsigned int by, unsigned int bz,
                          unsigned int smem, CUstream stream,
                          void **kernelParams, void **extra) {
    if (!f || (kernelParams && extra)) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;

    uint8_t pbuf[4096];
    uint32_t psz = 0;

    if (extra) {
        const void *bptr = NULL;
        size_t bsz = 0;
        for (size_t i = 0; extra[i] != CU_LAUNCH_PARAM_END; i++) {
            if (extra[i] == CU_LAUNCH_PARAM_BUFFER_POINTER) bptr = extra[++i];
            else if (extra[i] == CU_LAUNCH_PARAM_BUFFER_SIZE && extra[i + 1]) bsz = *(const size_t *)extra[++i];
            else return CUDA_ERROR_INVALID_VALUE;
        }
        if (bsz > sizeof(pbuf) || (bsz && !bptr)) return CUDA_ERROR_INVALID_VALUE;
        if (bsz > 0) memcpy(pbuf, bptr, bsz);
        psz = (uint32_t)bsz;
    } else if (kernelParams) {
        pthread_mutex_lock(&g_state_mtx);
        local_func_t *lf = find_func_locked(f);
        bool has_info = (lf != NULL && lf->has_param_info);
        uint32_t cnt = has_info ? lf->param_count : 0;
        uint32_t tot = has_info ? lf->param_total : 0;
        struct nv_cu_param_desc descs[NV_CUDA_MAX_PARAMS];
        if (has_info && cnt > 0) memcpy(descs, lf->params, cnt * sizeof(descs[0]));
        pthread_mutex_unlock(&g_state_mtx);

        if (!has_info || tot > sizeof(pbuf)) return CUDA_ERROR_INVALID_VALUE;
        if (tot > 0) {
            memset(pbuf, 0, tot);
            for (uint32_t i = 0; i < cnt; i++) {
                if (!kernelParams[i]) return CUDA_ERROR_INVALID_VALUE;
                if (descs[i].offset + descs[i].size > sizeof(pbuf)) return CUDA_ERROR_INVALID_VALUE;
                memcpy(pbuf + descs[i].offset, kernelParams[i], descs[i].size);
            }
            psz = tot;
        }
    }

    uint8_t pkt[sizeof(struct nv_cu_launch_req) + 4096];
    struct nv_cu_launch_req lr = {
        .hdr = { op, 0, (uint64_t)(uintptr_t)c },
        .func_id = (uint64_t)(uintptr_t)f,
        .stream_id = (uint64_t)(uintptr_t)stream,
        .grid_x = gx, .grid_y = gy, .grid_z = gz,
        .block_x = bx, .block_y = by, .block_z = bz,
        .shared_mem_bytes = smem,
        .param_buf_size = psz,
    };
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

/* ============================================================================
 * Streams & Events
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
    return rpc_u64(NV_CU_STREAM_DESTROY, c, (uint64_t)(uintptr_t)hStream, 0, 0, 0, 0, 0, NULL);
}
CUAPI CUresult cuStreamDestroy(CUstream s) { return cuStreamDestroy_v2(s); }

CUAPI CUresult cuStreamSynchronize(CUstream hStream) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_STREAM_SYNC, c, (uint64_t)(uintptr_t)hStream, 0, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuStreamQuery(CUstream hStream) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_STREAM_QUERY, c, (uint64_t)(uintptr_t)hStream, 0, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuStreamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int Flags) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_STREAM_WAIT_EVENT, c, (uint64_t)(uintptr_t)hStream,
                   (uint64_t)(uintptr_t)hEvent, Flags, 0, 0, 0, NULL);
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
    if (r == CUDA_SUCCESS) *phEvent = (CUevent)(uintptr_t)resp.r0;
    return r;
}

CUAPI CUresult cuEventDestroy_v2(CUevent hEvent) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_EVENT_DESTROY, c, (uint64_t)(uintptr_t)hEvent, 0, 0, 0, 0, 0, NULL);
}
CUAPI CUresult cuEventDestroy(CUevent e) { return cuEventDestroy_v2(e); }

CUAPI CUresult cuEventRecord(CUevent hEvent, CUstream hStream) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_EVENT_RECORD, c, (uint64_t)(uintptr_t)hEvent,
                   (uint64_t)(uintptr_t)hStream, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuEventSynchronize(CUevent hEvent) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_EVENT_SYNC, c, (uint64_t)(uintptr_t)hEvent, 0, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuEventQuery(CUevent hEvent) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_EVENT_QUERY, c, (uint64_t)(uintptr_t)hEvent, 0, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuEventElapsedTime(float *pMilliseconds, CUevent hStart, CUevent hEnd) {
    if (!pMilliseconds) return CUDA_ERROR_INVALID_VALUE;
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
 * CUDA Graphs
 * ============================================================================ */
CUAPI CUresult cuStreamBeginCapture_v2(CUstream hStream, int mode) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_STREAM_BEGIN_CAPTURE, c, (uint64_t)(uintptr_t)hStream,
                   (uint64_t)(int64_t)mode, 0, 0, 0, 0, NULL);
}
CUAPI CUresult cuStreamBeginCapture(CUstream s, int m) { return cuStreamBeginCapture_v2(s, m); }

CUAPI CUresult cuStreamEndCapture(CUstream hStream, CUgraph *phGraph) {
    if (!phGraph) return CUDA_ERROR_INVALID_VALUE;
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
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
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_GRAPH_DESTROY, c, (uint64_t)(uintptr_t)hGraph, 0, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuGraphInstantiateWithFlags(CUgraphExec *phGraphExec, CUgraph hGraph, unsigned long long flags) {
    if (!phGraphExec) return CUDA_ERROR_INVALID_VALUE;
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
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_GRAPH_LAUNCH, c, (uint64_t)(uintptr_t)hGraphExec,
                   (uint64_t)(uintptr_t)hStream, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuGraphUpload(CUgraphExec hGraphExec, CUstream hStream) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
    return rpc_u64(NV_CU_GRAPH_UPLOAD, c, (uint64_t)(uintptr_t)hGraphExec,
                   (uint64_t)(uintptr_t)hStream, 0, 0, 0, 0, NULL);
}

CUAPI CUresult cuGraphExecDestroy(CUgraphExec hGraphExec) {
    CUcontext c = NULL;
    CUresult r = require_ctx(&c);
    if (r != CUDA_SUCCESS) return r;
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
    { "cuMemAdvise", (void *)cuMemAdvise },
    { "cuMemHostAlloc", (void *)cuMemHostAlloc },
    { "cuMemAllocHost", (void *)cuMemAllocHost_v2 },
    { "cuMemAllocHost_v2", (void *)cuMemAllocHost_v2 },
    { "cuMemFreeHost", (void *)cuMemFreeHost },
    { "cuMemHostGetDevicePointer", (void *)cuMemHostGetDevicePointer_v2 },
    { "cuMemHostGetDevicePointer_v2", (void *)cuMemHostGetDevicePointer_v2 },
    { "cuMemHostGetFlags", (void *)cuMemHostGetFlags },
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
    { "cuMemsetD8", (void *)cuMemsetD8_v2 },
    { "cuMemsetD8_v2", (void *)cuMemsetD8_v2 },
    { "cuMemsetD8Async", (void *)cuMemsetD8Async },
    { "cuMemsetD16", (void *)cuMemsetD16_v2 },
    { "cuMemsetD16_v2", (void *)cuMemsetD16_v2 },
    { "cuMemsetD16Async", (void *)cuMemsetD16Async },
    { "cuMemsetD32", (void *)cuMemsetD32_v2 },
    { "cuMemsetD32_v2", (void *)cuMemsetD32_v2 },
    { "cuMemsetD32Async", (void *)cuMemsetD32Async },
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
    { "cuLinkCreate", (void *)cuLinkCreate_v2 },
    { "cuLinkCreate_v2", (void *)cuLinkCreate_v2 },
    { "cuLinkAddData", (void *)cuLinkAddData_v2 },
    { "cuLinkAddData_v2", (void *)cuLinkAddData_v2 },
    { "cuLinkComplete", (void *)cuLinkComplete },
    { "cuLinkDestroy", (void *)cuLinkDestroy },
    { "cuLaunchKernel", (void *)cuLaunchKernel },
    { "cuLaunchCooperativeKernel", (void *)cuLaunchCooperativeKernel },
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
    if (g_shm) { munmap(g_shm, g_shm_size); g_shm = NULL; g_ctrl = NULL; }
    if (g_ram_fd >= 0) { close(g_ram_fd); g_ram_fd = -1; }
    if (g_sock_fd >= 0) { close(g_sock_fd); g_sock_fd = -1; }
}
