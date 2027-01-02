/*
 * optix_vkd.c — Guest ARM64 Linux OptiX 8.0 (ABI 87, 48-slot) RPC worker inside
 * nvidia-vkd.
 *
 * Drives unmodified NVIDIA 620.85.02 libnvoptix.so.1 + libnvidia-rtcore.so +
 * /usr/share/nvidia/nvoptix.bin on RTX 50-series Blackwell RT & Tensor Cores.
 */
#define _GNU_SOURCE
#include "optix_vkd.h"
#include "cuda_vkd.h"
#include "nv_optix_proto.h"

#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

typedef OptixResult (*pfn_optixQueryFunctionTable)(int abiId,
                                                   unsigned int numOptions,
                                                   void *optionKeys,
                                                   const void **optionValues,
                                                   void *functionTable,
                                                   size_t sizeOfFunctionTable);

static pthread_mutex_t    g_optix_init_mtx = PTHREAD_MUTEX_INITIALIZER;
static bool               g_optix_loaded   = false;
static bool               g_optix_init_tried = false;
static OptixResult        g_optix_init_rc  = OPTIX_ERROR_LIBRARY_NOT_FOUND;
static void              *g_optix_dl       = NULL;
static void              *g_rtcore_dl      = NULL;
static OptixFunctionTable g_guest_optix_tbl;

static OptixResult ensure_guest_optix(void) {
    if (__atomic_load_n(&g_optix_loaded, __ATOMIC_ACQUIRE)) return OPTIX_SUCCESS;
    pthread_mutex_lock(&g_optix_init_mtx);
    if (g_optix_loaded) {
        pthread_mutex_unlock(&g_optix_init_mtx);
        return OPTIX_SUCCESS;
    }
    if (g_optix_init_tried) {
        OptixResult r = g_optix_init_rc;
        pthread_mutex_unlock(&g_optix_init_mtx);
        return r;
    }
    g_optix_init_tried = true;

    (void)mkdir("/tmp/nv_optixcache", 0777);

    static const char *const k_rtcore[] = {
        "libnvidia-rtcore.so.620.85.02",
        "libnvidia-rtcore.so.1",
        "libnvidia-rtcore.so",
    };
    for (size_t i = 0; i < sizeof(k_rtcore) / sizeof(k_rtcore[0]) && !g_rtcore_dl; i++) {
        g_rtcore_dl = dlopen(k_rtcore[i], RTLD_NOW | RTLD_GLOBAL);
    }

    static const char *const k_optix[] = {
        "libnvoptix.so.1",
        "libnvoptix.so.620.85.02",
        "libnvoptix.so",
    };
    for (size_t i = 0; i < sizeof(k_optix) / sizeof(k_optix[0]) && !g_optix_dl; i++) {
        g_optix_dl = dlopen(k_optix[i], RTLD_NOW | RTLD_GLOBAL);
    }
    if (!g_optix_dl) {
        fprintf(stderr, "[optix-vkd] dlopen(libnvoptix.so.1) failed: %s\n", dlerror());
        g_optix_init_rc = OPTIX_ERROR_LIBRARY_NOT_FOUND;
        pthread_mutex_unlock(&g_optix_init_mtx);
        return g_optix_init_rc;
    }

    pfn_optixQueryFunctionTable qft =
        (pfn_optixQueryFunctionTable)dlsym(g_optix_dl, "optixQueryFunctionTable");
    if (!qft) {
        g_optix_init_rc = OPTIX_ERROR_ENTRY_SYMBOL_NOT_FOUND;
        pthread_mutex_unlock(&g_optix_init_mtx);
        return g_optix_init_rc;
    }

    memset(&g_guest_optix_tbl, 0, sizeof(g_guest_optix_tbl));
    OptixResult rc = qft(NV_OPTIX_ABI_VERSION, 0, NULL, NULL,
                         &g_guest_optix_tbl, sizeof(g_guest_optix_tbl));
    if (rc != OPTIX_SUCCESS) {
        fprintf(stderr, "[optix-vkd] optixQueryFunctionTable(ABI=%d, sz=%zu) failed: %d\n",
                NV_OPTIX_ABI_VERSION, sizeof(g_guest_optix_tbl), (int)rc);
        g_optix_init_rc = rc;
        pthread_mutex_unlock(&g_optix_init_mtx);
        return rc;
    }

    g_optix_init_rc = OPTIX_SUCCESS;
    __atomic_store_n(&g_optix_loaded, true, __ATOMIC_RELEASE);
    fprintf(stderr, "[optix-vkd] Loaded guest NVIDIA OptiX 8.0 (ABI %d, 48 slots)\n",
            NV_OPTIX_ABI_VERSION);
    pthread_mutex_unlock(&g_optix_init_mtx);
    return OPTIX_SUCCESS;
}

/* ============================================================================
 * Per-Session Resource & Log Callback Tracking
 * ============================================================================ */
#define MAX_GUEST_OPTIX_CTXS 64

typedef struct {
    bool                   in_use;
    uint64_t               session_id;
    uint64_t               cu_ctx_id;
    OptixDeviceContext     ctx;
    pthread_mutex_t        log_mtx;
    uint32_t               async_cnt;
    struct nv_optix_cb_log async_logs[NV_OPTIX_MAX_CB_LOGS];
} guest_optix_ctx_t;

typedef struct {
    size_t sz_io;
    size_t cap;
    char   buf[];
} retained_mod_log_t;

typedef struct {
    bool                in_use;
    uint64_t            session_id;
    uint64_t            cu_ctx_id;
    OptixDeviceContext  ctx;
    OptixModule         mod;
    bool                is_builtin;
    uint32_t            pending_tasks;
    uint8_t            *retained_input;
    void               *retained_opts;
    retained_mod_log_t *retained_log;
} guest_optix_mod_t;

typedef struct {
    bool               in_use;
    uint64_t           session_id;
    uint64_t           cu_ctx_id;
    OptixDeviceContext ctx;
    OptixModule        mod;
    OptixTask          task;
} guest_optix_task_t;

typedef struct {
    bool               in_use;
    uint64_t           session_id;
    uint64_t           cu_ctx_id;
    OptixDeviceContext ctx;
    OptixProgramGroup  pg;
} guest_optix_pg_t;

typedef struct {
    bool               in_use;
    uint64_t           session_id;
    uint64_t           cu_ctx_id;
    OptixDeviceContext ctx;
    OptixPipeline      pipe;
} guest_optix_pipe_t;

typedef struct {
    bool               in_use;
    uint64_t           session_id;
    uint64_t           cu_ctx_id;
    OptixDeviceContext ctx;
    OptixDenoiser      den;
} guest_optix_den_t;

static pthread_mutex_t    g_optix_mtx = PTHREAD_MUTEX_INITIALIZER;
static guest_optix_ctx_t  g_ctxs[MAX_GUEST_OPTIX_CTXS];

static guest_optix_mod_t  *g_mods = NULL;
static size_t              g_mods_cap = 0;

static guest_optix_task_t *g_tasks = NULL;
static size_t              g_tasks_cap = 0;

static guest_optix_pg_t   *g_pgs = NULL;
static size_t              g_pgs_cap = 0;

static guest_optix_pipe_t *g_pipes = NULL;
static size_t              g_pipes_cap = 0;

static guest_optix_den_t  *g_dens = NULL;
static size_t              g_dens_cap = 0;

/* TLS log capture active during synchronous OptiX calls on channel worker threads */
static _Thread_local bool                   tls_log_active = false;
static _Thread_local uint32_t               tls_log_cnt    = 0;
static _Thread_local struct nv_optix_cb_log tls_logs[NV_OPTIX_MAX_CB_LOGS];

static void guest_optix_log_trampoline(unsigned int level, const char *tag,
                                       const char *message, void *cbdata) {
    struct nv_optix_cb_log item;
    memset(&item, 0, sizeof(item));
    item.level = level;
    if (tag) snprintf(item.tag, sizeof(item.tag), "%s", tag);
    if (message) snprintf(item.msg, sizeof(item.msg), "%s", message);

    if (tls_log_active) {
        if (tls_log_cnt < NV_OPTIX_MAX_CB_LOGS) {
            tls_logs[tls_log_cnt++] = item;
        } else {
            /* Keep latest message in final slot if >8 logs emitted in one RPC */
            tls_logs[NV_OPTIX_MAX_CB_LOGS - 1U] = item;
        }
        return;
    }

    guest_optix_ctx_t *ce = (guest_optix_ctx_t *)cbdata;
    if (ce && ce->in_use) {
        pthread_mutex_lock(&ce->log_mtx);
        if (ce->async_cnt < NV_OPTIX_MAX_CB_LOGS) {
            ce->async_logs[ce->async_cnt++] = item;
        } else {
            ce->async_logs[NV_OPTIX_MAX_CB_LOGS - 1U] = item;
        }
        pthread_mutex_unlock(&ce->log_mtx);
    }
}

static void log_capture_begin(OptixDeviceContext ctx) {
    tls_log_cnt = 0;
    tls_log_active = true;
    if (!ctx) return;
    pthread_mutex_lock(&g_optix_mtx);
    for (int i = 0; i < MAX_GUEST_OPTIX_CTXS; i++) {
        if (g_ctxs[i].in_use && g_ctxs[i].ctx == ctx) {
            pthread_mutex_lock(&g_ctxs[i].log_mtx);
            for (uint32_t k = 0; k < g_ctxs[i].async_cnt && tls_log_cnt < NV_OPTIX_MAX_CB_LOGS; k++) {
                tls_logs[tls_log_cnt++] = g_ctxs[i].async_logs[k];
            }
            g_ctxs[i].async_cnt = 0;
            pthread_mutex_unlock(&g_ctxs[i].log_mtx);
            break;
        }
    }
    pthread_mutex_unlock(&g_optix_mtx);
}

static void log_capture_end(void) {
    tls_log_active = false;
}

static guest_optix_ctx_t *find_ctx_locked(OptixDeviceContext ctx) {
    for (int i = 0; i < MAX_GUEST_OPTIX_CTXS; i++) {
        if (g_ctxs[i].in_use && g_ctxs[i].ctx == ctx) return &g_ctxs[i];
    }
    return NULL;
}

static uint64_t lookup_ctx_cu_id(OptixDeviceContext ctx, uint64_t fallback) {
    uint64_t id = fallback;
    pthread_mutex_lock(&g_optix_mtx);
    guest_optix_ctx_t *ce = find_ctx_locked(ctx);
    if (ce && ce->cu_ctx_id) id = ce->cu_ctx_id;
    pthread_mutex_unlock(&g_optix_mtx);
    return id;
}

#define DEFINE_TRACK_HELPERS(NAME, TYPE, ARR, CAP, HANDLE_FIELD)                     \
static TYPE *alloc_##NAME##_locked(void) {                                           \
    for (size_t i = 0; i < (CAP); i++) {                                             \
        if (!(ARR)[i].in_use) return &(ARR)[i];                                      \
    }                                                                                \
    size_t ncap = (CAP) ? (CAP) * 2U : 128U;                                         \
    TYPE *narr = (TYPE *)realloc((ARR), ncap * sizeof(TYPE));                        \
    if (!narr) return NULL;                                                          \
    memset(narr + (CAP), 0, (ncap - (CAP)) * sizeof(TYPE));                          \
    (ARR) = narr;                                                                    \
    TYPE *res = &(ARR)[(CAP)];                                                       \
    (CAP) = ncap;                                                                    \
    return res;                                                                      \
}                                                                                    \
static TYPE *find_##NAME##_locked(void *h) {                                         \
    for (size_t i = 0; i < (CAP); i++) {                                             \
        if ((ARR)[i].in_use && (void *)(ARR)[i].HANDLE_FIELD == h) return &(ARR)[i]; \
    }                                                                                \
    return NULL;                                                                     \
}

DEFINE_TRACK_HELPERS(mod, guest_optix_mod_t, g_mods, g_mods_cap, mod)
DEFINE_TRACK_HELPERS(task, guest_optix_task_t, g_tasks, g_tasks_cap, task)
DEFINE_TRACK_HELPERS(pg, guest_optix_pg_t, g_pgs, g_pgs_cap, pg)
DEFINE_TRACK_HELPERS(pipe, guest_optix_pipe_t, g_pipes, g_pipes_cap, pipe)
DEFINE_TRACK_HELPERS(den, guest_optix_den_t, g_dens, g_dens_cap, den)

static void free_mod_retained_locked(guest_optix_mod_t *m) {
    if (!m) return;
    free(m->retained_input);
    m->retained_input = NULL;
    free(m->retained_opts);
    m->retained_opts = NULL;
    free(m->retained_log);
    m->retained_log = NULL;
}

void optix_vkd_destroy_session(uint64_t session_id) {
    if (!__atomic_load_n(&g_optix_loaded, __ATOMIC_ACQUIRE)) return;

    pthread_mutex_lock(&g_optix_mtx);
    for (size_t i = 0; i < g_tasks_cap; i++) {
        if (g_tasks[i].in_use && g_tasks[i].session_id == session_id) {
            g_tasks[i].in_use = false;
        }
    }
    for (size_t i = 0; i < g_dens_cap; i++) {
        if (g_dens[i].in_use && g_dens[i].session_id == session_id) {
            OptixDenoiser d = g_dens[i].den;
            uint64_t cid = g_dens[i].cu_ctx_id;
            g_dens[i].in_use = false;
            if (cid) (void)cuda_vkd_bind_ctx(cid);
            if (d && g_guest_optix_tbl.optixDenoiserDestroy)
                (void)g_guest_optix_tbl.optixDenoiserDestroy(d);
        }
    }
    for (size_t i = 0; i < g_pipes_cap; i++) {
        if (g_pipes[i].in_use && g_pipes[i].session_id == session_id) {
            OptixPipeline p = g_pipes[i].pipe;
            uint64_t cid = g_pipes[i].cu_ctx_id;
            g_pipes[i].in_use = false;
            if (cid) (void)cuda_vkd_bind_ctx(cid);
            if (p && g_guest_optix_tbl.optixPipelineDestroy)
                (void)g_guest_optix_tbl.optixPipelineDestroy(p);
        }
    }
    for (size_t i = 0; i < g_pgs_cap; i++) {
        if (g_pgs[i].in_use && g_pgs[i].session_id == session_id) {
            OptixProgramGroup pg = g_pgs[i].pg;
            uint64_t cid = g_pgs[i].cu_ctx_id;
            g_pgs[i].in_use = false;
            if (cid) (void)cuda_vkd_bind_ctx(cid);
            if (pg && g_guest_optix_tbl.optixProgramGroupDestroy)
                (void)g_guest_optix_tbl.optixProgramGroupDestroy(pg);
        }
    }
    for (size_t i = 0; i < g_mods_cap; i++) {
        if (g_mods[i].in_use && g_mods[i].session_id == session_id) {
            OptixModule m = g_mods[i].mod;
            bool builtin = g_mods[i].is_builtin;
            uint64_t cid = g_mods[i].cu_ctx_id;
            if (!builtin && m && g_guest_optix_tbl.optixModuleDestroy) {
                if (cid) (void)cuda_vkd_bind_ctx(cid);
                (void)g_guest_optix_tbl.optixModuleDestroy(m);
            }
            free_mod_retained_locked(&g_mods[i]);
            g_mods[i].in_use = false;
        }
    }
    for (int i = 0; i < MAX_GUEST_OPTIX_CTXS; i++) {
        if (g_ctxs[i].in_use && g_ctxs[i].session_id == session_id) {
            OptixDeviceContext c = g_ctxs[i].ctx;
            uint64_t cid = g_ctxs[i].cu_ctx_id;
            g_ctxs[i].in_use = false;
            if (cid) (void)cuda_vkd_bind_ctx(cid);
            if (c && g_guest_optix_tbl.optixDeviceContextDestroy)
                (void)g_guest_optix_tbl.optixDeviceContextDestroy(c);
        }
    }
    pthread_mutex_unlock(&g_optix_mtx);
}

/* ============================================================================
 * Response Builders (automatically attaching any captured OptixLogCallback msgs)
 * ============================================================================ */
static void finish_optix_packet(struct nv_bridge_chan_hdr *ch,
                                uint8_t *pay_buf,
                                uint8_t *big_buf,
                                OptixResult res,
                                OptixDeviceContext log_ctx,
                                void *base_hdr,
                                uint32_t base_len,
                                const void *extra1,
                                uint32_t extra1_len,
                                const void *extra2,
                                uint32_t extra2_len) {
    log_capture_end();
    uint32_t nlogs = tls_log_cnt;
    uint32_t logs_bytes = nlogs * (uint32_t)sizeof(struct nv_optix_cb_log);
    size_t total = (size_t)base_len + (size_t)extra1_len + (size_t)extra2_len + (size_t)logs_bytes;
    if (total > NV_BRIDGE_BIG_SIZE) {
        nlogs = 0;
        logs_bytes = 0;
        total = (size_t)base_len + (size_t)extra1_len + (size_t)extra2_len;
    }
    if (total > NV_BRIDGE_BIG_SIZE) {
        struct nv_optix_u64_resp err_r;
        memset(&err_r, 0, sizeof(err_r));
        err_r.hdr.res = OPTIX_ERROR_HOST_OUT_OF_MEMORY;
        nv_vkd_chan_finish(ch, pay_buf, 0, &err_r, sizeof(err_r), NV_BRIDGE_FD_NONE);
        return;
    }

    struct nv_optix_resp_hdr *rh = (struct nv_optix_resp_hdr *)base_hdr;
    rh->cu.cu_result = 0;
    rh->cu.extra_len = (uint32_t)(total - sizeof(struct nv_cuda_resp_hdr));
    rh->res = (int32_t)res;
    rh->num_logs = nlogs;
    rh->log_ctx = (uint64_t)(uintptr_t)log_ctx;

    uint8_t *out = (total > NV_BRIDGE_CHAN_MAX_PAY) ? big_buf : pay_buf;
    memcpy(out, base_hdr, base_len);
    size_t off = base_len;
    if (extra1_len > 0 && extra1) {
        memcpy(out + off, extra1, extra1_len);
        off += extra1_len;
    }
    if (extra2_len > 0 && extra2) {
        memcpy(out + off, extra2, extra2_len);
        off += extra2_len;
    }
    if (logs_bytes > 0) {
        memcpy(out + off, tls_logs, logs_bytes);
        off += logs_bytes;
    }
    tls_log_cnt = 0;
    nv_vkd_chan_finish(ch, pay_buf, 0, out, (uint32_t)off, NV_BRIDGE_FD_NONE);
}

static void finish_optix_u64(struct nv_bridge_chan_hdr *ch, uint8_t *pay_buf, uint8_t *big_buf,
                             OptixResult res, OptixDeviceContext log_ctx,
                             uint64_t r0, uint64_t r1, uint64_t r2, uint64_t r3) {
    struct nv_optix_u64_resp resp;
    memset(&resp, 0, sizeof(resp));
    resp.r0 = r0;
    resp.r1 = r1;
    resp.r2 = r2;
    resp.r3 = r3;
    finish_optix_packet(ch, pay_buf, big_buf, res, log_ctx, &resp, sizeof(resp), NULL, 0, NULL, 0);
}

/* ============================================================================
 * Deserialization Helpers for Compile Options & Build Inputs
 * ============================================================================ */
typedef struct {
    OptixModuleCompileOptions          mod_opts;
    OptixPipelineCompileOptions        pipe_opts;
    OptixModuleCompileBoundValueEntry *bound_vals;
    OptixPayloadType                  *payload_types;
    uint8_t                           *blob_copy;
} unpacked_compile_opts_t;

static bool unpack_compile_opts(const struct nv_optix_mod_opts_wire *mw,
                                const struct nv_optix_pipe_opts_wire *pw,
                                const uint8_t *blob,
                                uint32_t blob_len,
                                unpacked_compile_opts_t **out_arena) {
    *out_arena = NULL;
    uint32_t nbv = (mw && mw->present) ? mw->num_bound_values : 0;
    uint32_t npt = (mw && mw->present) ? mw->num_payload_types : 0;
    if (nbv > 4096U || npt > 64U) return false;

    size_t bv_wire_bytes = (size_t)nbv * sizeof(struct nv_optix_bound_val_wire);
    size_t pt_wire_bytes = (size_t)npt * sizeof(struct nv_optix_payload_type_wire);
    if (bv_wire_bytes + pt_wire_bytes > blob_len) return false;

    size_t arena_sz = sizeof(unpacked_compile_opts_t) +
                      (size_t)nbv * sizeof(OptixModuleCompileBoundValueEntry) +
                      (size_t)npt * sizeof(OptixPayloadType) +
                      (size_t)blob_len + 16U;
    uint8_t *mem = (uint8_t *)calloc(1, arena_sz);
    if (!mem) return false;

    unpacked_compile_opts_t *a = (unpacked_compile_opts_t *)mem;
    uint8_t *cur = mem + sizeof(unpacked_compile_opts_t);
    if (nbv > 0) {
        a->bound_vals = (OptixModuleCompileBoundValueEntry *)cur;
        cur += (size_t)nbv * sizeof(OptixModuleCompileBoundValueEntry);
    }
    if (npt > 0) {
        a->payload_types = (OptixPayloadType *)cur;
        cur += (size_t)npt * sizeof(OptixPayloadType);
    }
    a->blob_copy = cur;
    if (blob_len > 0 && blob) {
        memcpy(a->blob_copy, blob, blob_len);
    }

    if (mw && mw->present) {
        a->mod_opts.maxRegisterCount = mw->max_register_count;
        a->mod_opts.optLevel = (OptixCompileOptimizationLevel)mw->opt_level;
        a->mod_opts.debugLevel = (OptixCompileDebugLevel)mw->debug_level;
        a->mod_opts.numBoundValues = nbv;
        a->mod_opts.numPayloadTypes = npt;
        a->mod_opts.boundValues = nbv ? a->bound_vals : NULL;
        a->mod_opts.payloadTypes = npt ? a->payload_types : NULL;

        for (uint32_t i = 0; i < nbv; i++) {
            struct nv_optix_bound_val_wire bw;
            memcpy(&bw, a->blob_copy + i * sizeof(bw), sizeof(bw));
            if (bw.size_bytes > blob_len || bw.val_off > blob_len - bw.size_bytes) {
                free(mem);
                return false;
            }
            a->bound_vals[i].pipelineParamOffsetInBytes = (size_t)bw.param_offset;
            a->bound_vals[i].sizeInBytes = (size_t)bw.size_bytes;
            a->bound_vals[i].boundValuePtr = bw.size_bytes ? (a->blob_copy + bw.val_off) : NULL;
            if (bw.annot_len > 0) {
                if (bw.annot_len > blob_len || bw.annot_off > blob_len - bw.annot_len) {
                    free(mem);
                    return false;
                }
                a->blob_copy[bw.annot_off + bw.annot_len - 1U] = 0;
                a->bound_vals[i].annotation = (const char *)(a->blob_copy + bw.annot_off);
            } else {
                a->bound_vals[i].annotation = NULL;
            }
        }

        for (uint32_t i = 0; i < npt; i++) {
            struct nv_optix_payload_type_wire ptw;
            memcpy(&ptw, a->blob_copy + bv_wire_bytes + i * sizeof(ptw), sizeof(ptw));
            if (ptw.num_values > 64U) {
                free(mem);
                return false;
            }
            size_t sbytes = (size_t)ptw.num_values * sizeof(uint32_t);
            if (sbytes > blob_len || ptw.sem_off > blob_len - sbytes || (ptw.sem_off & 3U) != 0) {
                free(mem);
                return false;
            }
            a->payload_types[i].numPayloadValues = ptw.num_values;
            a->payload_types[i].payloadSemantics =
                ptw.num_values ? (const unsigned int *)(a->blob_copy + ptw.sem_off) : NULL;
        }
    }

    if (pw && pw->present) {
        a->pipe_opts.usesMotionBlur = pw->uses_motion_blur;
        a->pipe_opts.traversableGraphFlags = pw->traversable_graph_flags;
        a->pipe_opts.numPayloadValues = pw->num_payload_values;
        a->pipe_opts.numAttributeValues = pw->num_attribute_values;
        a->pipe_opts.exceptionFlags = pw->exception_flags;
        a->pipe_opts.usesPrimitiveTypeFlags = pw->uses_primitive_type_flags;
        a->pipe_opts.allowOpacityMicromaps = pw->allow_opacity_micromaps;
        if (pw->launch_param_name_len > 0) {
            if (pw->launch_param_name_len > blob_len ||
                pw->launch_param_name_off > blob_len - pw->launch_param_name_len) {
                free(mem);
                return false;
            }
            a->blob_copy[pw->launch_param_name_off + pw->launch_param_name_len - 1U] = 0;
            a->pipe_opts.pipelineLaunchParamsVariableName =
                (const char *)(a->blob_copy + pw->launch_param_name_off);
        } else {
            a->pipe_opts.pipelineLaunchParamsVariableName = NULL;
        }
    }

    *out_arena = a;
    return true;
}

static size_t align8_sz(size_t x) {
    return (x + 7U) & ~(size_t)7U;
}

static bool unpack_build_inputs(const OptixAccelBuildOptions *accel_opts,
                                uint32_t num_bi,
                                uint32_t num_emit,
                                const uint8_t *pay,
                                size_t pay_len,
                                OptixBuildInput **out_bis,
                                OptixAccelEmitDesc **out_emits,
                                uint8_t **out_aligned_copy) {
    *out_bis = NULL;
    *out_emits = NULL;
    *out_aligned_copy = NULL;

    uint32_t num_keys = (accel_opts->motionOptions.numKeys > 1)
                            ? (uint32_t)accel_opts->motionOptions.numKeys : 1U;
    uint8_t *acopy = NULL;
    if (pay_len > 0) {
        acopy = (uint8_t *)malloc(pay_len);
        if (!acopy) return false;
        memcpy(acopy, pay, pay_len);
    }

    OptixBuildInput *bis = NULL;
    if (num_bi > 0) {
        bis = (OptixBuildInput *)calloc(num_bi, sizeof(OptixBuildInput));
        if (!bis) { free(acopy); return false; }
    }

    size_t pos = 0;
    for (uint32_t i = 0; i < num_bi; i++) {
        if (pay_len - pos < sizeof(struct nv_optix_bi_item_hdr)) goto fail;
        struct nv_optix_bi_item_hdr ih;
        memcpy(&ih, acopy + pos, sizeof(ih));
        pos += sizeof(ih);
        if (pay_len - pos < (size_t)ih.base_bytes + (size_t)ih.ext_bytes) goto fail;

        const uint8_t *base_ptr = acopy + pos;
        const uint8_t *ext_base = base_ptr + ih.base_bytes;
        size_t ext_pos = 0;
        pos += (size_t)ih.base_bytes + (size_t)ih.ext_bytes;

        bis[i].type = (OptixBuildInputType)ih.type;
        switch (ih.type) {
        case OPTIX_BUILD_INPUT_TYPE_TRIANGLES: {
            if (ih.base_bytes != sizeof(OptixBuildInputTriangleArray)) goto fail;
            OptixBuildInputTriangleArray *t = &bis[i].triangleArray;
            memcpy(t, base_ptr, sizeof(*t));
            t->vertexBuffers = NULL;
            t->flags = NULL;
            t->opacityMicromap.micromapUsageCounts = NULL;
            t->displacementMicromap.displacementMicromapUsageCounts = NULL;

            if (ih.ptr_mask & NV_OPTIX_BI_HAS_VTX_BUFS) {
                size_t nb = (size_t)num_keys * sizeof(OptixCUdeviceptr);
                if (ih.ext_bytes - ext_pos < nb) goto fail;
                t->vertexBuffers = (const OptixCUdeviceptr *)(ext_base + ext_pos);
                ext_pos += align8_sz(nb);
            }
            if (ih.ptr_mask & NV_OPTIX_BI_HAS_FLAGS) {
                size_t nb = (size_t)t->numSbtRecords * sizeof(uint32_t);
                if (ih.ext_bytes - ext_pos < nb) goto fail;
                t->flags = (const unsigned int *)(ext_base + ext_pos);
                ext_pos += align8_sz(nb);
            }
            if (ih.ptr_mask & NV_OPTIX_BI_HAS_OMM_COUNTS) {
                size_t nb = (size_t)t->opacityMicromap.numMicromapUsageCounts *
                            sizeof(OptixOpacityMicromapUsageCount);
                if (ih.ext_bytes - ext_pos < nb) goto fail;
                t->opacityMicromap.micromapUsageCounts =
                    (const OptixOpacityMicromapUsageCount *)(ext_base + ext_pos);
                ext_pos += align8_sz(nb);
            }
            if (ih.ptr_mask & NV_OPTIX_BI_HAS_DMM_COUNTS) {
                size_t nb = (size_t)t->displacementMicromap.numDisplacementMicromapUsageCounts *
                            sizeof(OptixDisplacementMicromapUsageCount);
                if (ih.ext_bytes - ext_pos < nb) goto fail;
                t->displacementMicromap.displacementMicromapUsageCounts =
                    (const OptixDisplacementMicromapUsageCount *)(ext_base + ext_pos);
                ext_pos += align8_sz(nb);
            }
            break;
        }
        case OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES: {
            if (ih.base_bytes != sizeof(OptixBuildInputCustomPrimitiveArray)) goto fail;
            OptixBuildInputCustomPrimitiveArray *cp = &bis[i].customPrimitiveArray;
            memcpy(cp, base_ptr, sizeof(*cp));
            cp->aabbBuffers = NULL;
            cp->flags = NULL;
            if (ih.ptr_mask & NV_OPTIX_BI_HAS_AABB_BUFS) {
                size_t nb = (size_t)num_keys * sizeof(OptixCUdeviceptr);
                if (ih.ext_bytes - ext_pos < nb) goto fail;
                cp->aabbBuffers = (const OptixCUdeviceptr *)(ext_base + ext_pos);
                ext_pos += align8_sz(nb);
            }
            if (ih.ptr_mask & NV_OPTIX_BI_HAS_FLAGS) {
                size_t nb = (size_t)cp->numSbtRecords * sizeof(uint32_t);
                if (ih.ext_bytes - ext_pos < nb) goto fail;
                cp->flags = (const unsigned int *)(ext_base + ext_pos);
                ext_pos += align8_sz(nb);
            }
            break;
        }
        case OPTIX_BUILD_INPUT_TYPE_INSTANCES:
        case OPTIX_BUILD_INPUT_TYPE_INSTANCE_POINTERS: {
            if (ih.base_bytes != sizeof(OptixBuildInputInstanceArray)) goto fail;
            memcpy(&bis[i].instanceArray, base_ptr, sizeof(OptixBuildInputInstanceArray));
            break;
        }
        case OPTIX_BUILD_INPUT_TYPE_CURVES: {
            if (ih.base_bytes != sizeof(OptixBuildInputCurveArray)) goto fail;
            OptixBuildInputCurveArray *cv = &bis[i].curveArray;
            memcpy(cv, base_ptr, sizeof(*cv));
            cv->vertexBuffers = NULL;
            cv->widthBuffers = NULL;
            cv->normalBuffers = NULL;
            size_t nb = (size_t)num_keys * sizeof(OptixCUdeviceptr);
            if (ih.ptr_mask & NV_OPTIX_BI_HAS_VTX_BUFS) {
                if (ih.ext_bytes - ext_pos < nb) goto fail;
                cv->vertexBuffers = (const OptixCUdeviceptr *)(ext_base + ext_pos);
                ext_pos += align8_sz(nb);
            }
            if (ih.ptr_mask & NV_OPTIX_BI_HAS_WIDTH_BUFS) {
                if (ih.ext_bytes - ext_pos < nb) goto fail;
                cv->widthBuffers = (const OptixCUdeviceptr *)(ext_base + ext_pos);
                ext_pos += align8_sz(nb);
            }
            if (ih.ptr_mask & NV_OPTIX_BI_HAS_NORM_BUFS) {
                if (ih.ext_bytes - ext_pos < nb) goto fail;
                cv->normalBuffers = (const OptixCUdeviceptr *)(ext_base + ext_pos);
                ext_pos += align8_sz(nb);
            }
            break;
        }
        case OPTIX_BUILD_INPUT_TYPE_SPHERES: {
            if (ih.base_bytes != sizeof(OptixBuildInputSphereArray)) goto fail;
            OptixBuildInputSphereArray *sp = &bis[i].sphereArray;
            memcpy(sp, base_ptr, sizeof(*sp));
            sp->vertexBuffers = NULL;
            sp->radiusBuffers = NULL;
            sp->flags = NULL;
            size_t nb = (size_t)num_keys * sizeof(OptixCUdeviceptr);
            if (ih.ptr_mask & NV_OPTIX_BI_HAS_VTX_BUFS) {
                if (ih.ext_bytes - ext_pos < nb) goto fail;
                sp->vertexBuffers = (const OptixCUdeviceptr *)(ext_base + ext_pos);
                ext_pos += align8_sz(nb);
            }
            if (ih.ptr_mask & NV_OPTIX_BI_HAS_RAD_BUFS) {
                if (ih.ext_bytes - ext_pos < nb) goto fail;
                sp->radiusBuffers = (const OptixCUdeviceptr *)(ext_base + ext_pos);
                ext_pos += align8_sz(nb);
            }
            if (ih.ptr_mask & NV_OPTIX_BI_HAS_FLAGS) {
                size_t fnb = (size_t)sp->numSbtRecords * sizeof(uint32_t);
                if (ih.ext_bytes - ext_pos < fnb) goto fail;
                sp->flags = (const unsigned int *)(ext_base + ext_pos);
                ext_pos += align8_sz(fnb);
            }
            break;
        }
        default:
            goto fail;
        }
    }

    OptixAccelEmitDesc *emits = NULL;
    if (num_emit > 0) {
        size_t eb = (size_t)num_emit * sizeof(OptixAccelEmitDesc);
        if (pay_len - pos < eb) goto fail;
        emits = (OptixAccelEmitDesc *)(acopy + pos);
    }

    *out_bis = bis;
    *out_emits = emits;
    *out_aligned_copy = acopy;
    return true;

fail:
    free(bis);
    free(acopy);
    return false;
}

/* ============================================================================
 * Main Guest OptiX RPC Dispatcher
 * ============================================================================ */
void optix_vkd_handle_call(uint64_t session_id,
                           struct nv_bridge_chan_hdr *ch,
                           uint8_t *pay_buf,
                           uint8_t *big_buf,
                           const uint8_t *req_buf,
                           uint32_t req_len) {
    if (req_len < sizeof(struct nv_optix_req_hdr)) {
        finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, NULL, 0, 0, 0, 0);
        return;
    }

    struct nv_optix_req_hdr hdr;
    memcpy(&hdr, req_buf, sizeof(hdr));

    OptixResult init_rc = ensure_guest_optix();
    if (init_rc != OPTIX_SUCCESS) {
        finish_optix_u64(ch, pay_buf, big_buf, init_rc, NULL, 0, 0, 0, 0);
        return;
    }

    struct nv_optix_u64_req ureq;
    memset(&ureq, 0, sizeof(ureq));
    if (req_len >= sizeof(ureq)) memcpy(&ureq, req_buf, sizeof(ureq));

    switch (hdr.op) {
    /* --- 2..11: Device Context --- */
    case NV_OPTIX_OP_CTX_CREATE: {
        uint64_t cu_ctx_id = ureq.a0 ? ureq.a0 : hdr.cu.ctx_id;
        void *cu_ctx = NULL;
        if (cu_ctx_id) {
            if (!cuda_vkd_bind_ctx(cu_ctx_id)) {
                finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_CUDA_NOT_INITIALIZED, NULL, 0, 0, 0, 0);
                return;
            }
            cu_ctx = cuda_vkd_lookup_ctx(cu_ctx_id);
            if (!cu_ctx) cu_ctx = (void *)(uintptr_t)cu_ctx_id;
        }

        pthread_mutex_lock(&g_optix_mtx);
        guest_optix_ctx_t *ce = NULL;
        for (int i = 0; i < MAX_GUEST_OPTIX_CTXS; i++) {
            if (!g_ctxs[i].in_use) {
                ce = &g_ctxs[i];
                memset(ce, 0, sizeof(*ce));
                ce->in_use = true;
                ce->session_id = session_id;
                ce->cu_ctx_id = cu_ctx_id;
                pthread_mutex_init(&ce->log_mtx, NULL);
                break;
            }
        }
        pthread_mutex_unlock(&g_optix_mtx);
        if (!ce) {
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_HOST_OUT_OF_MEMORY, NULL, 0, 0, 0, 0);
            return;
        }

        bool has_opts = (ureq.a1 != 0);
        int log_level = (int)ureq.a2;
        int val_mode  = (int)ureq.a3;
        bool want_cb  = (ureq.a4 != 0);

        OptixDeviceContextOptions opts;
        memset(&opts, 0, sizeof(opts));
        if (has_opts) {
            opts.logCallbackFunction = want_cb ? guest_optix_log_trampoline : NULL;
            opts.logCallbackData = ce;
            opts.logCallbackLevel = log_level;
            opts.validationMode = (OptixDeviceContextValidationMode)val_mode;
        }

        (void)mkdir("/tmp/nv_optixcache", 0777);
        log_capture_begin(NULL);
        OptixDeviceContext gctx = NULL;
        OptixResult r = g_guest_optix_tbl.optixDeviceContextCreate(
            cu_ctx, has_opts ? &opts : NULL, &gctx);
        if (r == OPTIX_SUCCESS && gctx) {
            pthread_mutex_lock(&g_optix_mtx);
            ce->ctx = gctx;
            pthread_mutex_unlock(&g_optix_mtx);
            if (g_guest_optix_tbl.optixDeviceContextSetCacheLocation) {
                (void)g_guest_optix_tbl.optixDeviceContextSetCacheLocation(gctx, "/tmp/nv_optixcache");
            }
        } else {
            pthread_mutex_lock(&g_optix_mtx);
            ce->in_use = false;
            pthread_mutex_unlock(&g_optix_mtx);
        }
        finish_optix_u64(ch, pay_buf, big_buf, r, gctx, (uint64_t)(uintptr_t)gctx, 0, 0, 0);
        return;
    }

    case NV_OPTIX_OP_CTX_DESTROY: {
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)ureq.a0;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);
        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixDeviceContextDestroy(ctx);
        if (r == OPTIX_SUCCESS) {
            pthread_mutex_lock(&g_optix_mtx);
            guest_optix_ctx_t *ce = find_ctx_locked(ctx);
            if (ce) ce->in_use = false;
            pthread_mutex_unlock(&g_optix_mtx);
        }
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, 0, 0, 0, 0);
        return;
    }

    case NV_OPTIX_OP_CTX_GET_PROPERTY: {
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)ureq.a0;
        OptixDeviceProperty prop = (OptixDeviceProperty)ureq.a1;
        size_t sz = (size_t)ureq.a2;
        if (sz == 0 || sz > 4096U) {
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
            return;
        }
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);
        uint8_t val_buf[4096];
        memset(val_buf, 0, sz);
        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixDeviceContextGetProperty(ctx, prop, val_buf, sz);
        struct nv_optix_bytes_resp bresp;
        memset(&bresp, 0, sizeof(bresp));
        bresp.byte_len = (r == OPTIX_SUCCESS) ? (uint32_t)sz : 0U;
        finish_optix_packet(ch, pay_buf, big_buf, r, ctx,
                            &bresp, sizeof(bresp), val_buf, bresp.byte_len, NULL, 0);
        return;
    }

    case NV_OPTIX_OP_CTX_SET_LOG_CALLBACK: {
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)ureq.a0;
        bool want_cb = (ureq.a1 != 0);
        unsigned int level = (unsigned int)ureq.a2;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        pthread_mutex_lock(&g_optix_mtx);
        guest_optix_ctx_t *ce = find_ctx_locked(ctx);
        pthread_mutex_unlock(&g_optix_mtx);

        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixDeviceContextSetLogCallback(
            ctx, want_cb ? guest_optix_log_trampoline : NULL, ce, level);
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, 0, 0, 0, 0);
        return;
    }

    case NV_OPTIX_OP_CTX_SET_CACHE_ENABLED: {
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)ureq.a0;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);
        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixDeviceContextSetCacheEnabled(ctx, (int)ureq.a1);
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, 0, 0, 0, 0);
        return;
    }

    case NV_OPTIX_OP_CTX_SET_CACHE_LOCATION: {
        if (req_len < sizeof(struct nv_optix_str_req)) {
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, NULL, 0, 0, 0, 0);
            return;
        }
        struct nv_optix_str_req sr;
        memcpy(&sr, req_buf, sizeof(sr));
        sr.str[sizeof(sr.str) - 1U] = '\0';
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)sr.ctx;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        const char *loc = sr.str;
        if (!loc[0]) {
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
            return;
        }
        struct stat st;
        if (strchr(loc, ':') != NULL || strchr(loc, '\\') != NULL ||
            stat(loc, &st) != 0 || !S_ISDIR(st.st_mode)) {
            (void)mkdir("/tmp/nv_optixcache", 0777);
            loc = "/tmp/nv_optixcache";
        }
        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixDeviceContextSetCacheLocation(ctx, loc);
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, 0, 0, 0, 0);
        return;
    }

    case NV_OPTIX_OP_CTX_SET_CACHE_DB_SIZES: {
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)ureq.a0;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);
        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixDeviceContextSetCacheDatabaseSizes(
            ctx, (size_t)ureq.a1, (size_t)ureq.a2);
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, 0, 0, 0, 0);
        return;
    }

    case NV_OPTIX_OP_CTX_GET_CACHE_ENABLED: {
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)ureq.a0;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);
        int en = 0;
        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixDeviceContextGetCacheEnabled(ctx, &en);
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, (uint64_t)(uint32_t)en, 0, 0, 0);
        return;
    }

    case NV_OPTIX_OP_CTX_GET_CACHE_LOCATION: {
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)ureq.a0;
        size_t lsz = (size_t)ureq.a1;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);
        char lbuf[4096];
        memset(lbuf, 0, sizeof(lbuf));
        size_t cap = lsz < sizeof(lbuf) ? lsz : sizeof(lbuf);
        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixDeviceContextGetCacheLocation(ctx, lbuf, cap);
        uint32_t clen = (r == OPTIX_SUCCESS && cap > 0) ? (uint32_t)(strnlen(lbuf, cap - 1U) + 1U) : 0U;
        struct nv_optix_bytes_resp bresp;
        memset(&bresp, 0, sizeof(bresp));
        bresp.byte_len = clen;
        finish_optix_packet(ch, pay_buf, big_buf, r, ctx,
                            &bresp, sizeof(bresp), lbuf, clen, NULL, 0);
        return;
    }

    case NV_OPTIX_OP_CTX_GET_CACHE_DB_SIZES: {
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)ureq.a0;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);
        size_t lo = 0, hi = 0;
        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixDeviceContextGetCacheDatabaseSizes(ctx, &lo, &hi);
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, (uint64_t)lo, (uint64_t)hi, 0, 0);
        return;
    }

    /* --- 12..17: Modules & Tasks --- */
    case NV_OPTIX_OP_MODULE_CREATE:
    case NV_OPTIX_OP_MODULE_CREATE_WITH_TASKS:
    case NV_OPTIX_OP_BUILTIN_IS_MODULE_GET: {
        if (req_len < sizeof(struct nv_optix_module_create_req)) {
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, NULL, 0, 0, 0, 0);
            return;
        }
        struct nv_optix_module_create_req mr;
        memcpy(&mr, req_buf, sizeof(mr));
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)mr.ctx;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        if (req_len < sizeof(mr) + mr.opts_blob_len) {
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
            return;
        }
        unpacked_compile_opts_t *arena = NULL;
        if (!unpack_compile_opts(&mr.mod_opts, &mr.pipe_opts,
                                 req_buf + sizeof(mr), mr.opts_blob_len, &arena)) {
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
            return;
        }

        const bool is_builtin = (hdr.op == NV_OPTIX_OP_BUILTIN_IS_MODULE_GET);
        const bool with_tasks = (hdr.op == NV_OPTIX_OP_MODULE_CREATE_WITH_TASKS);
        uint8_t *input_buf = NULL;
        size_t input_sz = (size_t)mr.input_size;

        if (!is_builtin) {
            if (hdr.op_flags & NV_OPTIX_MOD_FLAG_STAGED_INPUT) {
                size_t staged_sz = 0;
                if (!cuda_vkd_take_staged_blob(mr.input_blob_id, &input_buf, &staged_sz) ||
                    staged_sz != input_sz) {
                    free(input_buf);
                    free(arena);
                    finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
                    return;
                }
                input_buf[staged_sz] = 0;
            } else {
                size_t in_off = sizeof(mr) + mr.opts_blob_len;
                if (input_sz == 0 || req_len < in_off + input_sz) {
                    free(arena);
                    finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
                    return;
                }
                input_buf = (uint8_t *)malloc(input_sz + 1U);
                if (!input_buf) {
                    free(arena);
                    finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_HOST_OUT_OF_MEMORY, ctx, 0, 0, 0, 0);
                    return;
                }
                memcpy(input_buf, req_buf + in_off, input_sz);
                input_buf[input_sz] = 0;
            }
        }

        bool want_log = (hdr.op_flags & NV_OPTIX_MOD_FLAG_WANT_LOG) != 0;
        size_t log_cap = mr.log_cap > NV_OPTIX_MAX_LOG_STRING ? NV_OPTIX_MAX_LOG_STRING : mr.log_cap;
        retained_mod_log_t *rlog = NULL;
        if (want_log) {
            rlog = (retained_mod_log_t *)calloc(1, sizeof(*rlog) + (log_cap > 0 ? log_cap : 8U) + 16U);
            if (!rlog) {
                free(input_buf);
                free(arena);
                finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_HOST_OUT_OF_MEMORY, ctx, 0, 0, 0, 0);
                return;
            }
            rlog->sz_io = log_cap;
            rlog->cap = log_cap;
        }

        OptixModule mod = NULL;
        OptixTask first_task = NULL;
        OptixResult r;
        log_capture_begin(ctx);
        if (is_builtin) {
            r = g_guest_optix_tbl.optixBuiltinISModuleGet(
                ctx,
                mr.mod_opts.present ? &arena->mod_opts : NULL,
                mr.pipe_opts.present ? &arena->pipe_opts : NULL,
                &mr.builtin_opts,
                &mod);
        } else if (with_tasks) {
            r = g_guest_optix_tbl.optixModuleCreateWithTasks(
                ctx,
                mr.mod_opts.present ? &arena->mod_opts : NULL,
                mr.pipe_opts.present ? &arena->pipe_opts : NULL,
                (const char *)input_buf,
                input_sz,
                want_log ? rlog->buf : NULL,
                want_log ? &rlog->sz_io : NULL,
                &mod,
                &first_task);
        } else {
            r = g_guest_optix_tbl.optixModuleCreate(
                ctx,
                mr.mod_opts.present ? &arena->mod_opts : NULL,
                mr.pipe_opts.present ? &arena->pipe_opts : NULL,
                (const char *)input_buf,
                input_sz,
                want_log ? rlog->buf : NULL,
                want_log ? &rlog->sz_io : NULL,
                &mod);
        }

        size_t cur_log_sz = (want_log && rlog) ? rlog->sz_io : 0U;
        uint32_t copy_log_len = 0;
        char *log_snap = NULL;
        if (want_log && log_cap > 0 && rlog) {
            size_t actual = cur_log_sz < log_cap ? cur_log_sz : log_cap;
            copy_log_len = (uint32_t)actual;
            if (copy_log_len > 0) {
                log_snap = (char *)malloc(copy_log_len);
                if (log_snap) memcpy(log_snap, rlog->buf, copy_log_len);
                else copy_log_len = 0;
            }
        }

        if (r == OPTIX_SUCCESS && mod) {
            pthread_mutex_lock(&g_optix_mtx);
            guest_optix_mod_t *me = find_mod_locked(mod);
            if (!me) me = alloc_mod_locked();
            if (me) {
                if (me->in_use) free_mod_retained_locked(me);
                me->in_use = true;
                me->session_id = session_id;
                me->cu_ctx_id = cid;
                me->ctx = ctx;
                me->mod = mod;
                me->is_builtin = is_builtin;
                me->pending_tasks = (with_tasks && first_task) ? 1U : 0U;
                if (with_tasks && first_task) {
                    /* Retain PTX/OptiX-IR input, options, AND log buffer/size on heap until tasks/module finish! */
                    me->retained_input = input_buf;
                    me->retained_opts = arena;
                    me->retained_log = rlog;
                    input_buf = NULL;
                    arena = NULL;
                    rlog = NULL;
                } else {
                    me->retained_input = NULL;
                    me->retained_opts = NULL;
                    me->retained_log = NULL;
                }
            }
            if (with_tasks && first_task) {
                guest_optix_task_t *te = alloc_task_locked();
                if (te) {
                    te->in_use = true;
                    te->session_id = session_id;
                    te->cu_ctx_id = cid;
                    te->ctx = ctx;
                    te->mod = mod;
                    te->task = first_task;
                }
            }
            pthread_mutex_unlock(&g_optix_mtx);
        }

        free(input_buf);
        free(arena);
        free(rlog);

        struct nv_optix_module_create_resp resp;
        memset(&resp, 0, sizeof(resp));
        resp.module_handle = (uint64_t)(uintptr_t)mod;
        resp.first_task_handle = (uint64_t)(uintptr_t)first_task;
        resp.log_total_size = want_log ? (uint64_t)cur_log_sz : 0ULL;
        resp.log_copy_len = copy_log_len;

        finish_optix_packet(ch, pay_buf, big_buf, r, ctx,
                            &resp, sizeof(resp),
                            (copy_log_len > 0) ? log_snap : NULL, copy_log_len,
                            NULL, 0);
        free(log_snap);
        return;
    }

    case NV_OPTIX_OP_MODULE_GET_COMP_STATE: {
        OptixModule mod = (OptixModule)(uintptr_t)ureq.a0;
        OptixDeviceContext ctx = NULL;
        uint64_t cid = hdr.cu.ctx_id;
        pthread_mutex_lock(&g_optix_mtx);
        guest_optix_mod_t *me = find_mod_locked(mod);
        if (me) { ctx = me->ctx; if (me->cu_ctx_id) cid = me->cu_ctx_id; }
        pthread_mutex_unlock(&g_optix_mtx);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        OptixModuleCompileState st = OPTIX_MODULE_COMPILE_STATE_NOT_STARTED;
        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixModuleGetCompilationState(mod, &st);
        if (r == OPTIX_SUCCESS &&
            (st == OPTIX_MODULE_COMPILE_STATE_COMPLETED || st == OPTIX_MODULE_COMPILE_STATE_FAILED)) {
            pthread_mutex_lock(&g_optix_mtx);
            me = find_mod_locked(mod);
            if (me && me->pending_tasks == 0) {
                /* Free large PTX/IR buffer once all tasks completed; keep opts/log until ModuleDestroy */
                free(me->retained_input);
                me->retained_input = NULL;
            }
            pthread_mutex_unlock(&g_optix_mtx);
        }
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, (uint64_t)(uint32_t)st, 0, 0, 0);
        return;
    }

    case NV_OPTIX_OP_MODULE_DESTROY: {
        OptixModule mod = (OptixModule)(uintptr_t)ureq.a0;
        OptixDeviceContext ctx = NULL;
        uint64_t cid = hdr.cu.ctx_id;
        pthread_mutex_lock(&g_optix_mtx);
        guest_optix_mod_t *me = find_mod_locked(mod);
        if (me) {
            ctx = me->ctx;
            if (me->cu_ctx_id) cid = me->cu_ctx_id;
        }
        pthread_mutex_unlock(&g_optix_mtx);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixModuleDestroy(mod);

        pthread_mutex_lock(&g_optix_mtx);
        me = find_mod_locked(mod);
        if (me) {
            free_mod_retained_locked(me);
            me->in_use = false;
        }
        for (size_t i = 0; i < g_tasks_cap; i++) {
            if (g_tasks[i].in_use && g_tasks[i].mod == mod) g_tasks[i].in_use = false;
        }
        pthread_mutex_unlock(&g_optix_mtx);

        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, 0, 0, 0, 0);
        return;
    }

    case NV_OPTIX_OP_TASK_EXECUTE: {
        OptixTask task = (OptixTask)(uintptr_t)ureq.a0;
        uint32_t max_add = (uint32_t)ureq.a1;
        if (max_add > NV_OPTIX_MAX_ADDITIONAL_TASKS) max_add = NV_OPTIX_MAX_ADDITIONAL_TASKS;

        OptixDeviceContext ctx = NULL;
        OptixModule mod = NULL;
        uint64_t cid = hdr.cu.ctx_id;
        pthread_mutex_lock(&g_optix_mtx);
        guest_optix_task_t *te = find_task_locked(task);
        if (te) {
            ctx = te->ctx;
            mod = te->mod;
            if (te->cu_ctx_id) cid = te->cu_ctx_id;
            te->in_use = false;
        }
        pthread_mutex_unlock(&g_optix_mtx);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        OptixTask add_tasks[NV_OPTIX_MAX_ADDITIONAL_TASKS];
        memset(add_tasks, 0, sizeof(add_tasks));
        unsigned int num_created = 0;

        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixTaskExecute(
            task, max_add > 0 ? add_tasks : NULL, max_add, &num_created);
        if (num_created > NV_OPTIX_MAX_ADDITIONAL_TASKS)
            num_created = NV_OPTIX_MAX_ADDITIONAL_TASKS;

        struct nv_optix_task_exec_resp resp;
        memset(&resp, 0, sizeof(resp));
        resp.num_created = num_created;

        pthread_mutex_lock(&g_optix_mtx);
        for (uint32_t i = 0; i < num_created; i++) {
            resp.additional_tasks[i] = (uint64_t)(uintptr_t)add_tasks[i];
            guest_optix_task_t *nte = alloc_task_locked();
            if (nte) {
                nte->in_use = true;
                nte->session_id = session_id;
                nte->cu_ctx_id = cid;
                nte->ctx = ctx;
                nte->mod = mod;
                nte->task = add_tasks[i];
            }
        }
        if (mod) {
            guest_optix_mod_t *me = find_mod_locked(mod);
            if (me) {
                me->pending_tasks += num_created;
                if (me->pending_tasks > 0) me->pending_tasks--;
            }
        }
        pthread_mutex_unlock(&g_optix_mtx);

        finish_optix_packet(ch, pay_buf, big_buf, r, ctx, &resp, sizeof(resp), NULL, 0, NULL, 0);
        return;
    }

    /* --- 18..20: Program Groups --- */
    case NV_OPTIX_OP_PG_CREATE: {
        if (req_len < sizeof(struct nv_optix_pg_create_req)) {
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, NULL, 0, 0, 0, 0);
            return;
        }
        struct nv_optix_pg_create_req pr;
        memcpy(&pr, req_buf, sizeof(pr));
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)pr.ctx;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        uint8_t *staged_pay = NULL;
        const uint8_t *pay = NULL;
        size_t pay_len = (size_t)pr.payload_total_len;
        if (hdr.op_flags & NV_OPTIX_PG_FLAG_STAGED_DESC) {
            size_t ssz = 0;
            if (!cuda_vkd_take_staged_blob(pr.staged_blob_id, &staged_pay, &ssz) || ssz != pay_len) {
                free(staged_pay);
                finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
                return;
            }
            pay = staged_pay;
        } else {
            if (req_len < sizeof(pr) + pay_len) {
                finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
                return;
            }
            pay = req_buf + sizeof(pr);
        }

        if (pr.num_pgs == 0 || pr.num_pgs > 500000U || pr.payload_num_values > 64U) {
            free(staged_pay);
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
            return;
        }
        size_t descs_bytes = (size_t)pr.num_pgs * sizeof(struct nv_optix_pg_desc_wire);
        size_t psem_bytes = ((hdr.op_flags & NV_OPTIX_PG_FLAG_HAS_PAYLOAD) != 0)
                                ? (size_t)pr.payload_num_values * sizeof(uint32_t) : 0U;
        if (descs_bytes + psem_bytes + pr.str_table_len > pay_len) {
            free(staged_pay);
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
            return;
        }

        char *str_copy = NULL;
        if (pr.str_table_len > 0) {
            str_copy = (char *)malloc(pr.str_table_len);
            if (!str_copy) {
                free(staged_pay);
                finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_HOST_OUT_OF_MEMORY, ctx, 0, 0, 0, 0);
                return;
            }
            memcpy(str_copy, pay + descs_bytes + psem_bytes, pr.str_table_len);
        }

        OptixProgramGroupDesc *descs =
            (OptixProgramGroupDesc *)calloc(pr.num_pgs, sizeof(OptixProgramGroupDesc));
        OptixProgramGroup *pgs_out =
            (OptixProgramGroup *)calloc(pr.num_pgs, sizeof(OptixProgramGroup));
        struct nv_optix_pg_out_item *items =
            (struct nv_optix_pg_out_item *)calloc(pr.num_pgs, sizeof(struct nv_optix_pg_out_item));
        if (!descs || !pgs_out || !items) {
            free(items); free(pgs_out); free(descs); free(str_copy); free(staged_pay);
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_HOST_OUT_OF_MEMORY, ctx, 0, 0, 0, 0);
            return;
        }

        bool bad = false;
        for (uint32_t i = 0; i < pr.num_pgs; i++) {
            struct nv_optix_pg_desc_wire dw;
            memcpy(&dw, pay + (size_t)i * sizeof(dw), sizeof(dw));
            const char *s0 = NULL, *s1 = NULL, *s2 = NULL;
            if (dw.name0_len > 0) {
                if (dw.name0_len > pr.str_table_len || dw.name0_off > pr.str_table_len - dw.name0_len) { bad = true; break; }
                str_copy[dw.name0_off + dw.name0_len - 1U] = '\0';
                s0 = str_copy + dw.name0_off;
            }
            if (dw.name1_len > 0) {
                if (dw.name1_len > pr.str_table_len || dw.name1_off > pr.str_table_len - dw.name1_len) { bad = true; break; }
                str_copy[dw.name1_off + dw.name1_len - 1U] = '\0';
                s1 = str_copy + dw.name1_off;
            }
            if (dw.name2_len > 0) {
                if (dw.name2_len > pr.str_table_len || dw.name2_off > pr.str_table_len - dw.name2_len) { bad = true; break; }
                str_copy[dw.name2_off + dw.name2_len - 1U] = '\0';
                s2 = str_copy + dw.name2_off;
            }

            descs[i].kind = (OptixProgramGroupKind)dw.kind;
            descs[i].flags = dw.flags;
            switch (dw.kind) {
            case OPTIX_PROGRAM_GROUP_KIND_RAYGEN:
            case OPTIX_PROGRAM_GROUP_KIND_MISS:
            case OPTIX_PROGRAM_GROUP_KIND_EXCEPTION:
                descs[i].raygen.module = (OptixModule)(uintptr_t)dw.mod0;
                descs[i].raygen.entryFunctionName = s0;
                break;
            case OPTIX_PROGRAM_GROUP_KIND_HITGROUP:
                descs[i].hitgroup.moduleCH = (OptixModule)(uintptr_t)dw.mod0;
                descs[i].hitgroup.entryFunctionNameCH = s0;
                descs[i].hitgroup.moduleAH = (OptixModule)(uintptr_t)dw.mod1;
                descs[i].hitgroup.entryFunctionNameAH = s1;
                descs[i].hitgroup.moduleIS = (OptixModule)(uintptr_t)dw.mod2;
                descs[i].hitgroup.entryFunctionNameIS = s2;
                break;
            case OPTIX_PROGRAM_GROUP_KIND_CALLABLES:
                descs[i].callables.moduleDC = (OptixModule)(uintptr_t)dw.mod0;
                descs[i].callables.entryFunctionNameDC = s0;
                descs[i].callables.moduleCC = (OptixModule)(uintptr_t)dw.mod1;
                descs[i].callables.entryFunctionNameCC = s1;
                break;
            default:
                break;
            }
        }
        if (bad) {
            free(items); free(pgs_out); free(descs); free(str_copy); free(staged_pay);
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
            return;
        }

        uint32_t psem_copy[64];
        memset(psem_copy, 0, sizeof(psem_copy));
        OptixPayloadType pt = { 0, NULL };
        OptixProgramGroupOptions pg_opts = { NULL };
        if (hdr.op_flags & NV_OPTIX_PG_FLAG_HAS_PAYLOAD) {
            if (psem_bytes > 0) memcpy(psem_copy, pay + descs_bytes, psem_bytes);
            pt.numPayloadValues = pr.payload_num_values;
            pt.payloadSemantics = pr.payload_num_values ? psem_copy : NULL;
            pg_opts.payloadType = &pt;
        }

        bool want_log = (hdr.op_flags & NV_OPTIX_PG_FLAG_WANT_LOG) != 0;
        size_t log_cap = pr.log_cap > NV_OPTIX_MAX_LOG_STRING ? NV_OPTIX_MAX_LOG_STRING : pr.log_cap;
        char *log_buf = NULL;
        size_t log_sz_io = log_cap;
        char dummy_log[2] = {0, 0};
        if (want_log) {
            if (log_cap > 0) {
                log_buf = (char *)calloc(1, log_cap);
                if (!log_buf) {
                    free(items); free(pgs_out); free(descs); free(str_copy); free(staged_pay);
                    finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_HOST_OUT_OF_MEMORY, ctx, 0, 0, 0, 0);
                    return;
                }
            } else {
                log_buf = dummy_log;
                log_sz_io = 0;
            }
        }

        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixProgramGroupCreate(
            ctx, descs, pr.num_pgs, &pg_opts,
            want_log ? log_buf : NULL,
            want_log ? &log_sz_io : NULL,
            pgs_out);

        if (r == OPTIX_SUCCESS) {
            pthread_mutex_lock(&g_optix_mtx);
            for (uint32_t i = 0; i < pr.num_pgs; i++) {
                items[i].handle = (uint64_t)(uintptr_t)pgs_out[i];
                if (pgs_out[i]) {
                    guest_optix_pg_t *pe = find_pg_locked(pgs_out[i]);
                    if (!pe) pe = alloc_pg_locked();
                    if (pe) {
                        pe->in_use = true;
                        pe->session_id = session_id;
                        pe->cu_ctx_id = cid;
                        pe->ctx = ctx;
                        pe->pg = pgs_out[i];
                    }
                }
            }
            pthread_mutex_unlock(&g_optix_mtx);

            /* Pre-pack 32-byte SBT headers on guest so host optixSbtRecordPackHeader is 0-RPC! */
            for (uint32_t i = 0; i < pr.num_pgs; i++) {
                if (pgs_out[i] && g_guest_optix_tbl.optixSbtRecordPackHeader &&
                    g_guest_optix_tbl.optixSbtRecordPackHeader(pgs_out[i], items[i].sbt_header) == OPTIX_SUCCESS) {
                    items[i].sbt_valid = 1U;
                }
            }
        }

        uint32_t copy_log_len = 0;
        if (want_log && log_cap > 0 && log_buf && log_buf != dummy_log) {
            size_t actual = log_sz_io < log_cap ? log_sz_io : log_cap;
            copy_log_len = (uint32_t)actual;
        }

        struct nv_optix_pg_create_resp resp;
        memset(&resp, 0, sizeof(resp));
        resp.num_pgs = (r == OPTIX_SUCCESS) ? pr.num_pgs : 0U;
        resp.log_copy_len = copy_log_len;
        resp.log_total_size = want_log ? (uint64_t)log_sz_io : 0ULL;

        uint32_t items_bytes = resp.num_pgs * (uint32_t)sizeof(struct nv_optix_pg_out_item);
        finish_optix_packet(ch, pay_buf, big_buf, r, ctx,
                            &resp, sizeof(resp),
                            items_bytes ? (const void *)items : NULL, items_bytes,
                            copy_log_len ? (const void *)log_buf : NULL, copy_log_len);

        if (log_buf && log_buf != dummy_log) free(log_buf);
        free(items);
        free(pgs_out);
        free(descs);
        free(str_copy);
        free(staged_pay);
        return;
    }

    case NV_OPTIX_OP_PG_DESTROY: {
        OptixProgramGroup pg = (OptixProgramGroup)(uintptr_t)ureq.a0;
        OptixDeviceContext ctx = NULL;
        uint64_t cid = hdr.cu.ctx_id;
        pthread_mutex_lock(&g_optix_mtx);
        guest_optix_pg_t *pe = find_pg_locked(pg);
        if (pe) {
            ctx = pe->ctx;
            if (pe->cu_ctx_id) cid = pe->cu_ctx_id;
            pe->in_use = false;
        }
        pthread_mutex_unlock(&g_optix_mtx);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixProgramGroupDestroy(pg);
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, 0, 0, 0, 0);
        return;
    }

    case NV_OPTIX_OP_PG_GET_STACK_SIZE: {
        OptixProgramGroup pg = (OptixProgramGroup)(uintptr_t)ureq.a0;
        OptixPipeline pipe = (OptixPipeline)(uintptr_t)ureq.a1;
        OptixDeviceContext ctx = NULL;
        uint64_t cid = hdr.cu.ctx_id;
        pthread_mutex_lock(&g_optix_mtx);
        guest_optix_pg_t *pe = find_pg_locked(pg);
        if (pe) { ctx = pe->ctx; if (pe->cu_ctx_id) cid = pe->cu_ctx_id; }
        pthread_mutex_unlock(&g_optix_mtx);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        OptixStackSizes ss;
        memset(&ss, 0, sizeof(ss));
        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixProgramGroupGetStackSize(pg, &ss, pipe);
        struct nv_optix_bytes_resp bresp;
        memset(&bresp, 0, sizeof(bresp));
        bresp.byte_len = sizeof(ss);
        finish_optix_packet(ch, pay_buf, big_buf, r, ctx,
                            &bresp, sizeof(bresp), &ss, sizeof(ss), NULL, 0);
        return;
    }

    /* --- 21..23: Pipeline --- */
    case NV_OPTIX_OP_PIPELINE_CREATE: {
        if (req_len < sizeof(struct nv_optix_pipeline_create_req)) {
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, NULL, 0, 0, 0, 0);
            return;
        }
        struct nv_optix_pipeline_create_req pr;
        memcpy(&pr, req_buf, sizeof(pr));
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)pr.ctx;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        uint8_t *staged_pay = NULL;
        const uint8_t *pay = NULL;
        size_t pay_len = (size_t)pr.payload_total_len;
        if (hdr.op_flags & NV_OPTIX_PIPE_FLAG_STAGED_PGS) {
            size_t ssz = 0;
            if (!cuda_vkd_take_staged_blob(pr.staged_blob_id, &staged_pay, &ssz) || ssz != pay_len) {
                free(staged_pay);
                finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
                return;
            }
            pay = staged_pay;
        } else {
            if (req_len < sizeof(pr) + pay_len) {
                finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
                return;
            }
            pay = req_buf + sizeof(pr);
        }

        size_t pgs_bytes = (size_t)pr.num_pgs * sizeof(uint64_t);
        if (pr.num_pgs > 500000U || (size_t)pr.opts_blob_len + pgs_bytes > pay_len) {
            free(staged_pay);
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
            return;
        }

        unpacked_compile_opts_t *arena = NULL;
        if (!unpack_compile_opts(NULL, &pr.pipe_opts, pay, pr.opts_blob_len, &arena)) {
            free(staged_pay);
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
            return;
        }

        OptixProgramGroup *pgs = NULL;
        if (pr.num_pgs > 0) {
            pgs = (OptixProgramGroup *)malloc(pr.num_pgs * sizeof(OptixProgramGroup));
            if (!pgs) {
                free(arena); free(staged_pay);
                finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_HOST_OUT_OF_MEMORY, ctx, 0, 0, 0, 0);
                return;
            }
            const uint8_t *pgh = pay + pr.opts_blob_len;
            for (uint32_t i = 0; i < pr.num_pgs; i++) {
                uint64_t h = 0;
                memcpy(&h, pgh + (size_t)i * sizeof(uint64_t), sizeof(uint64_t));
                pgs[i] = (OptixProgramGroup)(uintptr_t)h;
            }
        }

        OptixPipelineLinkOptions link_opts = { .maxTraceDepth = pr.max_trace_depth };

        bool want_log = (hdr.op_flags & NV_OPTIX_PIPE_FLAG_WANT_LOG) != 0;
        size_t log_cap = pr.log_cap > NV_OPTIX_MAX_LOG_STRING ? NV_OPTIX_MAX_LOG_STRING : pr.log_cap;
        char *log_buf = NULL;
        size_t log_sz_io = log_cap;
        char dummy_log[2] = {0, 0};
        if (want_log) {
            if (log_cap > 0) {
                log_buf = (char *)calloc(1, log_cap);
                if (!log_buf) {
                    free(pgs); free(arena); free(staged_pay);
                    finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_HOST_OUT_OF_MEMORY, ctx, 0, 0, 0, 0);
                    return;
                }
            } else {
                log_buf = dummy_log;
                log_sz_io = 0;
            }
        }

        OptixPipeline pipe = NULL;
        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixPipelineCreate(
            ctx,
            pr.pipe_opts.present ? &arena->pipe_opts : NULL,
            &link_opts,
            pgs,
            pr.num_pgs,
            want_log ? log_buf : NULL,
            want_log ? &log_sz_io : NULL,
            &pipe);

        if (r == OPTIX_SUCCESS && pipe) {
            pthread_mutex_lock(&g_optix_mtx);
            guest_optix_pipe_t *pe = find_pipe_locked(pipe);
            if (!pe) pe = alloc_pipe_locked();
            if (pe) {
                pe->in_use = true;
                pe->session_id = session_id;
                pe->cu_ctx_id = cid;
                pe->ctx = ctx;
                pe->pipe = pipe;
            }
            pthread_mutex_unlock(&g_optix_mtx);
        }

        uint32_t copy_log_len = 0;
        if (want_log && log_cap > 0 && log_buf && log_buf != dummy_log) {
            size_t actual = log_sz_io < log_cap ? log_sz_io : log_cap;
            copy_log_len = (uint32_t)actual;
        }
        struct nv_optix_pipeline_create_resp resp;
        memset(&resp, 0, sizeof(resp));
        resp.pipeline_handle = (uint64_t)(uintptr_t)pipe;
        resp.log_total_size = want_log ? (uint64_t)log_sz_io : 0ULL;
        resp.log_copy_len = copy_log_len;

        finish_optix_packet(ch, pay_buf, big_buf, r, ctx,
                            &resp, sizeof(resp),
                            copy_log_len ? log_buf : NULL, copy_log_len,
                            NULL, 0);

        if (log_buf && log_buf != dummy_log) free(log_buf);
        free(pgs);
        free(arena);
        free(staged_pay);
        return;
    }

    case NV_OPTIX_OP_PIPELINE_DESTROY: {
        OptixPipeline pipe = (OptixPipeline)(uintptr_t)ureq.a0;
        OptixDeviceContext ctx = NULL;
        uint64_t cid = hdr.cu.ctx_id;
        pthread_mutex_lock(&g_optix_mtx);
        guest_optix_pipe_t *pe = find_pipe_locked(pipe);
        if (pe) {
            ctx = pe->ctx;
            if (pe->cu_ctx_id) cid = pe->cu_ctx_id;
            pe->in_use = false;
        }
        pthread_mutex_unlock(&g_optix_mtx);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixPipelineDestroy(pipe);
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, 0, 0, 0, 0);
        return;
    }

    case NV_OPTIX_OP_PIPELINE_SET_STACK_SIZE: {
        OptixPipeline pipe = (OptixPipeline)(uintptr_t)ureq.a0;
        OptixDeviceContext ctx = NULL;
        uint64_t cid = hdr.cu.ctx_id;
        pthread_mutex_lock(&g_optix_mtx);
        guest_optix_pipe_t *pe = find_pipe_locked(pipe);
        if (pe) { ctx = pe->ctx; if (pe->cu_ctx_id) cid = pe->cu_ctx_id; }
        pthread_mutex_unlock(&g_optix_mtx);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixPipelineSetStackSize(
            pipe,
            (unsigned int)ureq.a1,
            (unsigned int)ureq.a2,
            (unsigned int)ureq.a3,
            (unsigned int)ureq.a4);
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, 0, 0, 0, 0);
        return;
    }

    /* --- 24..31: Acceleration Structures --- */
    case NV_OPTIX_OP_ACCEL_COMPUTE_MEM:
    case NV_OPTIX_OP_ACCEL_BUILD: {
        if (req_len < sizeof(struct nv_optix_accel_req)) {
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, NULL, 0, 0, 0, 0);
            return;
        }
        struct nv_optix_accel_req ar;
        memcpy(&ar, req_buf, sizeof(ar));
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)ar.ctx;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        uint8_t *staged_pay = NULL;
        const uint8_t *pay = NULL;
        size_t pay_len = (size_t)ar.payload_total_len;
        if (hdr.op_flags & NV_OPTIX_ACCEL_FLAG_STAGED) {
            size_t ssz = 0;
            if (!cuda_vkd_take_staged_blob(ar.staged_blob_id, &staged_pay, &ssz) || ssz != pay_len) {
                free(staged_pay);
                finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
                return;
            }
            pay = staged_pay;
        } else {
            if (req_len < sizeof(ar) + pay_len) {
                finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
                return;
            }
            pay = req_buf + sizeof(ar);
        }

        OptixBuildInput *bis = NULL;
        OptixAccelEmitDesc *emits = NULL;
        uint8_t *acopy = NULL;
        if (!unpack_build_inputs(&ar.accel_opts, ar.num_build_inputs,
                                 (hdr.op == NV_OPTIX_OP_ACCEL_BUILD) ? ar.num_emitted_props : 0U,
                                 pay, pay_len, &bis, &emits, &acopy)) {
            free(staged_pay);
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
            return;
        }
        free(staged_pay);

        log_capture_begin(ctx);
        if (hdr.op == NV_OPTIX_OP_ACCEL_COMPUTE_MEM) {
            OptixAccelBufferSizes sizes;
            memset(&sizes, 0, sizeof(sizes));
            OptixResult r = g_guest_optix_tbl.optixAccelComputeMemoryUsage(
                ctx, &ar.accel_opts, bis, ar.num_build_inputs, &sizes);
            free(bis);
            free(acopy);
            finish_optix_u64(ch, pay_buf, big_buf, r, ctx,
                             (uint64_t)sizes.outputSizeInBytes,
                             (uint64_t)sizes.tempSizeInBytes,
                             (uint64_t)sizes.tempUpdateSizeInBytes, 0);
            return;
        } else {
            OptixTraversableHandle out_handle = 0;
            OptixResult r = g_guest_optix_tbl.optixAccelBuild(
                ctx,
                (OptixCUstream)(uintptr_t)ar.stream,
                &ar.accel_opts,
                bis,
                ar.num_build_inputs,
                (OptixCUdeviceptr)ar.temp_buffer,
                (size_t)ar.temp_buffer_size,
                (OptixCUdeviceptr)ar.output_buffer,
                (size_t)ar.output_buffer_size,
                &out_handle,
                emits,
                ar.num_emitted_props);
            free(bis);
            free(acopy);
            finish_optix_u64(ch, pay_buf, big_buf, r, ctx, (uint64_t)out_handle, 0, 0, 0);
            return;
        }
    }

    case NV_OPTIX_OP_ACCEL_GET_RELOC_INFO: {
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)ureq.a0;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);
        OptixRelocationInfo info;
        memset(&info, 0, sizeof(info));
        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixAccelGetRelocationInfo(
            ctx, (OptixTraversableHandle)ureq.a1, &info);
        struct nv_optix_bytes_resp bresp;
        memset(&bresp, 0, sizeof(bresp));
        bresp.byte_len = sizeof(info);
        finish_optix_packet(ch, pay_buf, big_buf, r, ctx,
                            &bresp, sizeof(bresp), &info, sizeof(info), NULL, 0);
        return;
    }

    case NV_OPTIX_OP_CHECK_RELOC_COMPAT: {
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)ureq.a0;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);
        OptixRelocationInfo info;
        info.info[0] = ureq.a1;
        info.info[1] = ureq.a2;
        info.info[2] = ureq.a3;
        info.info[3] = ureq.a4;
        int compat = 0;
        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixCheckRelocationCompatibility(ctx, &info, &compat);
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, (uint64_t)(uint32_t)compat, 0, 0, 0);
        return;
    }

    case NV_OPTIX_OP_ACCEL_RELOCATE: {
        if (req_len < sizeof(struct nv_optix_accel_reloc_req)) {
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, NULL, 0, 0, 0, 0);
            return;
        }
        struct nv_optix_accel_reloc_req rr;
        memcpy(&rr, req_buf, sizeof(rr));
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)rr.ctx;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        uint8_t *staged_pay = NULL;
        const uint8_t *pay = NULL;
        size_t pay_len = (size_t)rr.payload_total_len;
        if (hdr.op_flags & NV_OPTIX_ACCEL_FLAG_STAGED) {
            size_t ssz = 0;
            if (!cuda_vkd_take_staged_blob(rr.staged_blob_id, &staged_pay, &ssz) || ssz != pay_len) {
                free(staged_pay);
                finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
                return;
            }
            pay = staged_pay;
        } else {
            if (req_len < sizeof(rr) + pay_len) {
                finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
                return;
            }
            pay = req_buf + sizeof(rr);
        }

        if (rr.num_relocate_inputs * sizeof(OptixRelocateInput) != pay_len) {
            free(staged_pay);
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
            return;
        }
        OptixRelocateInput *rins = NULL;
        if (rr.num_relocate_inputs > 0) {
            rins = (OptixRelocateInput *)malloc(pay_len);
            if (!rins) {
                free(staged_pay);
                finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_HOST_OUT_OF_MEMORY, ctx, 0, 0, 0, 0);
                return;
            }
            memcpy(rins, pay, pay_len);
        }
        free(staged_pay);

        OptixTraversableHandle th = 0;
        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixAccelRelocate(
            ctx,
            (OptixCUstream)(uintptr_t)rr.stream,
            &rr.info,
            rins,
            (size_t)rr.num_relocate_inputs,
            (OptixCUdeviceptr)rr.target_accel,
            (size_t)rr.target_accel_size,
            &th);
        free(rins);
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, th, 0, 0, 0);
        return;
    }

    case NV_OPTIX_OP_ACCEL_COMPACT: {
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)ureq.a0;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);
        OptixTraversableHandle out_h = 0;
        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixAccelCompact(
            ctx,
            (OptixCUstream)(uintptr_t)ureq.a1,
            (OptixTraversableHandle)ureq.a2,
            (OptixCUdeviceptr)ureq.a3,
            (size_t)ureq.a4,
            &out_h);
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, out_h, 0, 0, 0);
        return;
    }

    case NV_OPTIX_OP_ACCEL_EMIT_PROPERTY: {
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)ureq.a0;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);
        OptixAccelEmitDesc ed = {
            .result = (OptixCUdeviceptr)ureq.a3,
            .type = (OptixAccelPropertyType)ureq.a4,
        };
        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixAccelEmitProperty(
            ctx, (OptixCUstream)(uintptr_t)ureq.a1, (OptixTraversableHandle)ureq.a2, &ed);
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, 0, 0, 0, 0);
        return;
    }

    case NV_OPTIX_OP_CONVERT_PTR_TO_TRAV: {
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)ureq.a0;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);
        OptixTraversableHandle th = 0;
        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixConvertPointerToTraversableHandle(
            ctx, (OptixCUdeviceptr)ureq.a1, (OptixTraversableType)ureq.a2, &th);
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, th, 0, 0, 0);
        return;
    }

    /* --- 32..37: Opacity & Displacement Micromap Arrays --- */
    case NV_OPTIX_OP_OMM_COMPUTE_MEM:
    case NV_OPTIX_OP_OMM_BUILD:
    case NV_OPTIX_OP_DMM_COMPUTE_MEM:
    case NV_OPTIX_OP_DMM_BUILD: {
        if (req_len < sizeof(struct nv_optix_micromap_req)) {
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, NULL, 0, 0, 0, 0);
            return;
        }
        struct nv_optix_micromap_req mm;
        memcpy(&mm, req_buf, sizeof(mm));
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)mm.ctx;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        size_t hist_bytes = mm.has_hist ? (size_t)mm.num_hist * 12U : 0U;
        if (mm.num_hist > 65536U || req_len < sizeof(mm) + hist_bytes) {
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
            return;
        }
        void *hist_copy = NULL;
        if (hist_bytes > 0) {
            hist_copy = malloc(hist_bytes);
            if (!hist_copy) {
                finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_HOST_OUT_OF_MEMORY, ctx, 0, 0, 0, 0);
                return;
            }
            memcpy(hist_copy, req_buf + sizeof(mm), hist_bytes);
        }

        log_capture_begin(ctx);
        if (hdr.op == NV_OPTIX_OP_OMM_COMPUTE_MEM || hdr.op == NV_OPTIX_OP_OMM_BUILD) {
            OptixOpacityMicromapArrayBuildInput bi = {
                .flags = mm.flags,
                .inputBuffer = mm.values_or_input_buf,
                .perMicromapDescBuffer = mm.desc_buf,
                .perMicromapDescStrideInBytes = mm.stride_bytes,
                .numMicromapHistogramEntries = mm.num_hist,
                .micromapHistogramEntries = (const OptixOpacityMicromapHistogramEntry *)hist_copy,
            };
            if (hdr.op == NV_OPTIX_OP_OMM_COMPUTE_MEM) {
                OptixMicromapBufferSizes sz = {0, 0};
                OptixResult r = g_guest_optix_tbl.optixOpacityMicromapArrayComputeMemoryUsage(ctx, &bi, &sz);
                free(hist_copy);
                finish_optix_u64(ch, pay_buf, big_buf, r, ctx, sz.outputSizeInBytes, sz.tempSizeInBytes, 0, 0);
                return;
            }
            OptixResult r = g_guest_optix_tbl.optixOpacityMicromapArrayBuild(
                ctx, (OptixCUstream)(uintptr_t)mm.stream, &bi, &mm.buffers);
            free(hist_copy);
            finish_optix_u64(ch, pay_buf, big_buf, r, ctx, 0, 0, 0, 0);
            return;
        } else {
            OptixDisplacementMicromapArrayBuildInput bi = {
                .flags = (int)mm.flags,
                .displacementValuesBuffer = mm.values_or_input_buf,
                .perDisplacementMicromapDescBuffer = mm.desc_buf,
                .perDisplacementMicromapDescStrideInBytes = mm.stride_bytes,
                .numDisplacementMicromapHistogramEntries = mm.num_hist,
                .displacementMicromapHistogramEntries = (const OptixDisplacementMicromapHistogramEntry *)hist_copy,
            };
            if (hdr.op == NV_OPTIX_OP_DMM_COMPUTE_MEM) {
                OptixMicromapBufferSizes sz = {0, 0};
                OptixResult r = g_guest_optix_tbl.optixDisplacementMicromapArrayComputeMemoryUsage(ctx, &bi, &sz);
                free(hist_copy);
                finish_optix_u64(ch, pay_buf, big_buf, r, ctx, sz.outputSizeInBytes, sz.tempSizeInBytes, 0, 0);
                return;
            }
            OptixResult r = g_guest_optix_tbl.optixDisplacementMicromapArrayBuild(
                ctx, (OptixCUstream)(uintptr_t)mm.stream, &bi, &mm.buffers);
            free(hist_copy);
            finish_optix_u64(ch, pay_buf, big_buf, r, ctx, 0, 0, 0, 0);
            return;
        }
    }

    case NV_OPTIX_OP_OMM_GET_RELOC_INFO: {
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)ureq.a0;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);
        OptixRelocationInfo info;
        memset(&info, 0, sizeof(info));
        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixOpacityMicromapArrayGetRelocationInfo(
            ctx, (OptixCUdeviceptr)ureq.a1, &info);
        struct nv_optix_bytes_resp bresp;
        memset(&bresp, 0, sizeof(bresp));
        bresp.byte_len = sizeof(info);
        finish_optix_packet(ch, pay_buf, big_buf, r, ctx,
                            &bresp, sizeof(bresp), &info, sizeof(info), NULL, 0);
        return;
    }

    case NV_OPTIX_OP_OMM_RELOCATE: {
        if (req_len < sizeof(struct nv_optix_accel_reloc_req)) {
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, NULL, 0, 0, 0, 0);
            return;
        }
        struct nv_optix_accel_reloc_req rr;
        memcpy(&rr, req_buf, sizeof(rr));
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)rr.ctx;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);
        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixOpacityMicromapArrayRelocate(
            ctx, (OptixCUstream)(uintptr_t)rr.stream, &rr.info,
            (OptixCUdeviceptr)rr.target_accel, (size_t)rr.target_accel_size);
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, 0, 0, 0, 0);
        return;
    }

    /* --- 38..39: SBT & Launch --- */
    case NV_OPTIX_OP_SBT_PACK_HEADER: {
        OptixProgramGroup pg = (OptixProgramGroup)(uintptr_t)ureq.a0;
        OptixDeviceContext ctx = NULL;
        uint64_t cid = hdr.cu.ctx_id;
        pthread_mutex_lock(&g_optix_mtx);
        guest_optix_pg_t *pe = find_pg_locked(pg);
        if (pe) { ctx = pe->ctx; if (pe->cu_ctx_id) cid = pe->cu_ctx_id; }
        pthread_mutex_unlock(&g_optix_mtx);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        uint8_t sbt_hdr[NV_OPTIX_SBT_RECORD_HEADER_SIZE];
        memset(sbt_hdr, 0, sizeof(sbt_hdr));
        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixSbtRecordPackHeader(pg, sbt_hdr);
        struct nv_optix_bytes_resp bresp;
        memset(&bresp, 0, sizeof(bresp));
        bresp.byte_len = sizeof(sbt_hdr);
        finish_optix_packet(ch, pay_buf, big_buf, r, ctx,
                            &bresp, sizeof(bresp), sbt_hdr, sizeof(sbt_hdr), NULL, 0);
        return;
    }

    case NV_OPTIX_OP_LAUNCH: {
        if (req_len < sizeof(struct nv_optix_launch_req)) {
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, NULL, 0, 0, 0, 0);
            return;
        }
        struct nv_optix_launch_req lr;
        memcpy(&lr, req_buf, sizeof(lr));
        OptixPipeline pipe = (OptixPipeline)(uintptr_t)lr.pipeline;
        OptixDeviceContext ctx = NULL;
        uint64_t cid = hdr.cu.ctx_id;
        pthread_mutex_lock(&g_optix_mtx);
        guest_optix_pipe_t *pe = find_pipe_locked(pipe);
        if (pe) { ctx = pe->ctx; if (pe->cu_ctx_id) cid = pe->cu_ctx_id; }
        pthread_mutex_unlock(&g_optix_mtx);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixLaunch(
            pipe,
            (OptixCUstream)(uintptr_t)lr.stream,
            (OptixCUdeviceptr)lr.pipeline_params,
            (size_t)lr.pipeline_params_size,
            &lr.sbt,
            lr.width,
            lr.height,
            lr.depth);
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, 0, 0, 0, 0);
        return;
    }

    /* --- 40..47: AI Denoiser --- */
    case NV_OPTIX_OP_DENOISER_CREATE:
    case NV_OPTIX_OP_DENOISER_CREATE_USER_MDL: {
        if (req_len < sizeof(struct nv_optix_denoiser_create_req)) {
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, NULL, 0, 0, 0, 0);
            return;
        }
        struct nv_optix_denoiser_create_req dr;
        memcpy(&dr, req_buf, sizeof(dr));
        OptixDeviceContext ctx = (OptixDeviceContext)(uintptr_t)dr.ctx;
        uint64_t cid = lookup_ctx_cu_id(ctx, hdr.cu.ctx_id);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        OptixDenoiser den = NULL;
        OptixResult r;
        if (hdr.op == NV_OPTIX_OP_DENOISER_CREATE) {
            log_capture_begin(ctx);
            r = g_guest_optix_tbl.optixDenoiserCreate(
                ctx,
                (OptixDenoiserModelKind)dr.model_kind,
                dr.has_options ? &dr.options : NULL,
                &den);
        } else {
            uint8_t *staged_mdl = NULL;
            const void *mdl_ptr = NULL;
            size_t mdl_sz = (size_t)dr.user_data_size;
            if (hdr.op_flags & 1U) {
                size_t ssz = 0;
                if (!cuda_vkd_take_staged_blob(dr.staged_blob_id, &staged_mdl, &ssz) || ssz != mdl_sz) {
                    free(staged_mdl);
                    finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
                    return;
                }
                mdl_ptr = staged_mdl;
            } else {
                if (req_len < sizeof(dr) + mdl_sz) {
                    finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, ctx, 0, 0, 0, 0);
                    return;
                }
                mdl_ptr = mdl_sz ? (const void *)(req_buf + sizeof(dr)) : NULL;
            }
            log_capture_begin(ctx);
            r = g_guest_optix_tbl.optixDenoiserCreateWithUserModel(ctx, mdl_ptr, mdl_sz, &den);
            free(staged_mdl);
        }

        if (r == OPTIX_SUCCESS && den) {
            pthread_mutex_lock(&g_optix_mtx);
            guest_optix_den_t *de = find_den_locked(den);
            if (!de) de = alloc_den_locked();
            if (de) {
                de->in_use = true;
                de->session_id = session_id;
                de->cu_ctx_id = cid;
                de->ctx = ctx;
                de->den = den;
            }
            pthread_mutex_unlock(&g_optix_mtx);
        }
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, (uint64_t)(uintptr_t)den, 0, 0, 0);
        return;
    }

    case NV_OPTIX_OP_DENOISER_DESTROY: {
        OptixDenoiser den = (OptixDenoiser)(uintptr_t)ureq.a0;
        OptixDeviceContext ctx = NULL;
        uint64_t cid = hdr.cu.ctx_id;
        pthread_mutex_lock(&g_optix_mtx);
        guest_optix_den_t *de = find_den_locked(den);
        if (de) {
            ctx = de->ctx;
            if (de->cu_ctx_id) cid = de->cu_ctx_id;
            de->in_use = false;
        }
        pthread_mutex_unlock(&g_optix_mtx);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixDenoiserDestroy(den);
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, 0, 0, 0, 0);
        return;
    }

    case NV_OPTIX_OP_DENOISER_COMPUTE_MEM: {
        OptixDenoiser den = (OptixDenoiser)(uintptr_t)ureq.a0;
        OptixDeviceContext ctx = NULL;
        uint64_t cid = hdr.cu.ctx_id;
        pthread_mutex_lock(&g_optix_mtx);
        guest_optix_den_t *de = find_den_locked(den);
        if (de) { ctx = de->ctx; if (de->cu_ctx_id) cid = de->cu_ctx_id; }
        pthread_mutex_unlock(&g_optix_mtx);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        OptixDenoiserSizes sz;
        memset(&sz, 0, sizeof(sz));
        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixDenoiserComputeMemoryResources(
            den, (unsigned int)ureq.a1, (unsigned int)ureq.a2, &sz);
        struct nv_optix_bytes_resp bresp;
        memset(&bresp, 0, sizeof(bresp));
        bresp.byte_len = sizeof(sz);
        finish_optix_packet(ch, pay_buf, big_buf, r, ctx,
                            &bresp, sizeof(bresp), &sz, sizeof(sz), NULL, 0);
        return;
    }

    case NV_OPTIX_OP_DENOISER_SETUP: {
        if (req_len < sizeof(struct nv_optix_denoiser_setup_req)) {
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, NULL, 0, 0, 0, 0);
            return;
        }
        struct nv_optix_denoiser_setup_req sr;
        memcpy(&sr, req_buf, sizeof(sr));
        OptixDenoiser den = (OptixDenoiser)(uintptr_t)sr.denoiser;
        OptixDeviceContext ctx = NULL;
        uint64_t cid = hdr.cu.ctx_id;
        pthread_mutex_lock(&g_optix_mtx);
        guest_optix_den_t *de = find_den_locked(den);
        if (de) { ctx = de->ctx; if (de->cu_ctx_id) cid = de->cu_ctx_id; }
        pthread_mutex_unlock(&g_optix_mtx);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixDenoiserSetup(
            den,
            (OptixCUstream)(uintptr_t)sr.stream,
            sr.input_width,
            sr.input_height,
            (OptixCUdeviceptr)sr.state,
            (size_t)sr.state_size,
            (OptixCUdeviceptr)sr.scratch,
            (size_t)sr.scratch_size);
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, 0, 0, 0, 0);
        return;
    }

    case NV_OPTIX_OP_DENOISER_INVOKE: {
        if (req_len < sizeof(struct nv_optix_denoiser_invoke_req)) {
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, NULL, 0, 0, 0, 0);
            return;
        }
        struct nv_optix_denoiser_invoke_req ir;
        memcpy(&ir, req_buf, sizeof(ir));
        if (ir.num_layers > 256U ||
            req_len < sizeof(ir) + (size_t)ir.num_layers * sizeof(OptixDenoiserLayer)) {
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, NULL, 0, 0, 0, 0);
            return;
        }
        OptixDenoiser den = (OptixDenoiser)(uintptr_t)ir.denoiser;
        OptixDeviceContext ctx = NULL;
        uint64_t cid = hdr.cu.ctx_id;
        pthread_mutex_lock(&g_optix_mtx);
        guest_optix_den_t *de = find_den_locked(den);
        if (de) { ctx = de->ctx; if (de->cu_ctx_id) cid = de->cu_ctx_id; }
        pthread_mutex_unlock(&g_optix_mtx);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        OptixDenoiserLayer *layers = NULL;
        if (ir.num_layers > 0) {
            layers = (OptixDenoiserLayer *)malloc((size_t)ir.num_layers * sizeof(OptixDenoiserLayer));
            if (!layers) {
                finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_HOST_OUT_OF_MEMORY, ctx, 0, 0, 0, 0);
                return;
            }
            memcpy(layers, req_buf + sizeof(ir), (size_t)ir.num_layers * sizeof(OptixDenoiserLayer));
        }

        log_capture_begin(ctx);
        OptixResult r = g_guest_optix_tbl.optixDenoiserInvoke(
            den,
            (OptixCUstream)(uintptr_t)ir.stream,
            ir.has_params ? &ir.params : NULL,
            (OptixCUdeviceptr)ir.denoiser_state,
            (size_t)ir.denoiser_state_size,
            ir.has_guide_layer ? &ir.guide_layer : NULL,
            layers,
            ir.num_layers,
            ir.input_offset_x,
            ir.input_offset_y,
            (OptixCUdeviceptr)ir.scratch,
            (size_t)ir.scratch_size);
        free(layers);
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, 0, 0, 0, 0);
        return;
    }

    case NV_OPTIX_OP_DENOISER_COMPUTE_INTENS:
    case NV_OPTIX_OP_DENOISER_COMPUTE_AVG_COL: {
        if (req_len < sizeof(struct nv_optix_denoiser_img_stat_req)) {
            finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_INVALID_VALUE, NULL, 0, 0, 0, 0);
            return;
        }
        struct nv_optix_denoiser_img_stat_req sr;
        memcpy(&sr, req_buf, sizeof(sr));
        OptixDenoiser den = (OptixDenoiser)(uintptr_t)sr.denoiser;
        OptixDeviceContext ctx = NULL;
        uint64_t cid = hdr.cu.ctx_id;
        pthread_mutex_lock(&g_optix_mtx);
        guest_optix_den_t *de = find_den_locked(den);
        if (de) { ctx = de->ctx; if (de->cu_ctx_id) cid = de->cu_ctx_id; }
        pthread_mutex_unlock(&g_optix_mtx);
        if (cid) (void)cuda_vkd_bind_ctx(cid);

        log_capture_begin(ctx);
        OptixResult r;
        if (hdr.op == NV_OPTIX_OP_DENOISER_COMPUTE_INTENS) {
            r = g_guest_optix_tbl.optixDenoiserComputeIntensity(
                den,
                (OptixCUstream)(uintptr_t)sr.stream,
                sr.has_input_image ? &sr.input_image : NULL,
                (OptixCUdeviceptr)sr.output_ptr,
                (OptixCUdeviceptr)sr.scratch,
                (size_t)sr.scratch_size);
        } else {
            r = g_guest_optix_tbl.optixDenoiserComputeAverageColor(
                den,
                (OptixCUstream)(uintptr_t)sr.stream,
                sr.has_input_image ? &sr.input_image : NULL,
                (OptixCUdeviceptr)sr.output_ptr,
                (OptixCUdeviceptr)sr.scratch,
                (size_t)sr.scratch_size);
        }
        finish_optix_u64(ch, pay_buf, big_buf, r, ctx, 0, 0, 0, 0);
        return;
    }

    default:
        finish_optix_u64(ch, pay_buf, big_buf, OPTIX_ERROR_NOT_SUPPORTED, NULL, 0, 0, 0, 0);
        return;
    }
}
