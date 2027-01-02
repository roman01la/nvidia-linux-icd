/*
 * libnvoptix_macos.c — Universal macOS (arm64 + x86_64) NVIDIA OptiX 8.0
 * (ABI 87, 48-slot) hardware raytracing & AI Denoiser client library
 * (libnvoptix.dylib).
 *
 * Proxies all 48 OptiX 8.0 ABI 87 entrypoints over libcuda.dylib's shared-memory
 * RPC bridge (plus automatic >16 MiB chunked blob staging for 44+ MiB Blender
 * Cycles OSL PTX modules & large multi-geometry BVH scenes) into nv-vm's
 * unmodified ARM64 Linux libnvoptix.so.620.85.02 + libnvidia-rtcore.so +
 * /usr/share/nvidia/nvoptix.bin on RTX 50-series Blackwell RT & Tensor Cores.
 */
#include "nv_optix_proto.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define OPTIXAPI __attribute__((visibility("default")))

struct nvgpu_optix_guest_caps {
    uint32_t guest_connected;
    uint32_t optix_lib_present;
    uint32_t rtcore_lib_present;
    uint32_t uvm_dev_present;
    uint32_t max_abi_version;
    uint32_t driver_version;
    char     rtcore_soname[64];
};

typedef int      (*pfn_pro_query_caps)(uint32_t optix_abi_probe, size_t optix_table_sz,
                                       struct nv_cu_pro_caps_resp *out);
typedef int      (*pfn_pro_optix_probe)(int abi_id, size_t table_sz,
                                        int *out_optix_rc, uint32_t *out_flags,
                                        uint32_t *out_max_abi);
typedef int      (*pfn_pro_rpc)(const void *req, uint32_t req_len,
                                void *resp, uint32_t resp_cap, uint32_t *out_len);
typedef int      (*pfn_pro_stage_blob)(const void *data, size_t size, uint64_t *out_blob_id);
typedef int      (*pfn_pro_free_blob)(uint64_t blob_id);
typedef uint64_t (*pfn_cur_ctx_id)(void);

static pthread_mutex_t    g_optix_mtx   = PTHREAD_MUTEX_INITIALIZER;
static void              *g_cuda_dl     = NULL;
static pfn_pro_query_caps g_query_caps  = NULL;
static pfn_pro_optix_probe g_optix_probe = NULL;
static pfn_pro_rpc        g_pro_rpc     = NULL;
static pfn_pro_stage_blob g_stage_blob  = NULL;
static pfn_pro_free_blob  g_free_blob   = NULL;
static pfn_cur_ctx_id     g_cur_ctx_id  = NULL;

static void bind_syms_from(void *h) {
    if (!g_query_caps)  g_query_caps  = (pfn_pro_query_caps)dlsym(h, "nvgpu_cuda_pro_query_caps");
    if (!g_optix_probe) g_optix_probe = (pfn_pro_optix_probe)dlsym(h, "nvgpu_cuda_pro_optix_probe_abi");
    if (!g_pro_rpc)     g_pro_rpc     = (pfn_pro_rpc)dlsym(h, "nvgpu_cuda_pro_rpc");
    if (!g_stage_blob)  g_stage_blob  = (pfn_pro_stage_blob)dlsym(h, "nvgpu_cuda_pro_stage_blob");
    if (!g_free_blob)   g_free_blob   = (pfn_pro_free_blob)dlsym(h, "nvgpu_cuda_pro_free_blob");
    if (!g_cur_ctx_id)  g_cur_ctx_id  = (pfn_cur_ctx_id)dlsym(h, "nvgpu_cuda_current_ctx_id");
}

static bool have_all_syms(void) {
    return g_query_caps && g_optix_probe && g_pro_rpc &&
           g_stage_blob && g_free_blob && g_cur_ctx_id;
}

static bool resolve_bridge_locked(void) {
    if (have_all_syms()) return true;

    bind_syms_from(RTLD_DEFAULT);
    if (have_all_syms()) return true;

    const char *env_p = getenv("NVGPU_LIBCUDA_PATH");
    if (env_p && env_p[0] && !g_cuda_dl) {
        g_cuda_dl = dlopen(env_p, RTLD_NOW | RTLD_LOCAL);
    }
    if (!g_cuda_dl) {
        Dl_info dli;
        if (dladdr((const void *)&resolve_bridge_locked, &dli) && dli.dli_fname) {
            char dir[PATH_MAX];
            snprintf(dir, sizeof(dir), "%s", dli.dli_fname);
            char *slash = strrchr(dir, '/');
            if (slash) {
                *slash = '\0';
                char cand[PATH_MAX];
                snprintf(cand, sizeof(cand), "%s/libcuda.dylib", dir);
                g_cuda_dl = dlopen(cand, RTLD_NOW | RTLD_LOCAL);
            }
        }
    }
    if (!g_cuda_dl) {
        static const char *const k_cands[] = {
            "@loader_path/libcuda.dylib",
            "/Library/Application Support/NVGPU/lib/libcuda.dylib",
            "/usr/local/lib/libcuda.dylib",
            "libcuda.dylib",
        };
        for (size_t i = 0; i < sizeof(k_cands) / sizeof(k_cands[0]) && !g_cuda_dl; i++) {
            g_cuda_dl = dlopen(k_cands[i], RTLD_NOW | RTLD_LOCAL);
        }
    }
    if (g_cuda_dl) bind_syms_from(g_cuda_dl);
    return have_all_syms();
}

static bool ensure_bridge(void) {
    if (have_all_syms()) return true;
    pthread_mutex_lock(&g_optix_mtx);
    bool ok = resolve_bridge_locked();
    pthread_mutex_unlock(&g_optix_mtx);
    return ok;
}

/* ============================================================================
 * Slots 0..1: Complete OptiX Error Names & Descriptive Strings
 * ============================================================================ */
OPTIXAPI const char *optixGetErrorName(OptixResult result) {
    switch (result) {
    case OPTIX_SUCCESS:                               return "OPTIX_SUCCESS";
    case OPTIX_ERROR_INVALID_VALUE:                   return "OPTIX_ERROR_INVALID_VALUE";
    case OPTIX_ERROR_HOST_OUT_OF_MEMORY:              return "OPTIX_ERROR_HOST_OUT_OF_MEMORY";
    case OPTIX_ERROR_INVALID_OPERATION:               return "OPTIX_ERROR_INVALID_OPERATION";
    case OPTIX_ERROR_FILE_IO_ERROR:                   return "OPTIX_ERROR_FILE_IO_ERROR";
    case OPTIX_ERROR_INVALID_FILE_FORMAT:             return "OPTIX_ERROR_INVALID_FILE_FORMAT";
    case OPTIX_ERROR_DISK_CACHE_INVALID_PATH:         return "OPTIX_ERROR_DISK_CACHE_INVALID_PATH";
    case OPTIX_ERROR_DISK_CACHE_PERMISSION_ERROR:     return "OPTIX_ERROR_DISK_CACHE_PERMISSION_ERROR";
    case OPTIX_ERROR_DISK_CACHE_DATABASE_ERROR:       return "OPTIX_ERROR_DISK_CACHE_DATABASE_ERROR";
    case OPTIX_ERROR_DISK_CACHE_INVALID_DATA:         return "OPTIX_ERROR_DISK_CACHE_INVALID_DATA";
    case OPTIX_ERROR_LAUNCH_FAILURE:                  return "OPTIX_ERROR_LAUNCH_FAILURE";
    case OPTIX_ERROR_INVALID_DEVICE_CONTEXT:          return "OPTIX_ERROR_INVALID_DEVICE_CONTEXT";
    case OPTIX_ERROR_CUDA_NOT_INITIALIZED:            return "OPTIX_ERROR_CUDA_NOT_INITIALIZED";
    case OPTIX_ERROR_VALIDATION_FAILURE:              return "OPTIX_ERROR_VALIDATION_FAILURE";
    case OPTIX_ERROR_INVALID_INPUT:                   return "OPTIX_ERROR_INVALID_INPUT";
    case OPTIX_ERROR_INVALID_LAUNCH_PARAMETER:        return "OPTIX_ERROR_INVALID_LAUNCH_PARAMETER";
    case OPTIX_ERROR_INVALID_PAYLOAD_ACCESS:          return "OPTIX_ERROR_INVALID_PAYLOAD_ACCESS";
    case OPTIX_ERROR_INVALID_ATTRIBUTE_ACCESS:        return "OPTIX_ERROR_INVALID_ATTRIBUTE_ACCESS";
    case OPTIX_ERROR_INVALID_FUNCTION_USE:            return "OPTIX_ERROR_INVALID_FUNCTION_USE";
    case OPTIX_ERROR_INVALID_FUNCTION_ARGUMENTS:      return "OPTIX_ERROR_INVALID_FUNCTION_ARGUMENTS";
    case OPTIX_ERROR_PIPELINE_OUT_OF_CONSTANT_MEMORY: return "OPTIX_ERROR_PIPELINE_OUT_OF_CONSTANT_MEMORY";
    case OPTIX_ERROR_PIPELINE_LINK_ERROR:             return "OPTIX_ERROR_PIPELINE_LINK_ERROR";
    case OPTIX_ERROR_ILLEGAL_DURING_TASK_EXECUTE:     return "OPTIX_ERROR_ILLEGAL_DURING_TASK_EXECUTE";
    case OPTIX_ERROR_INTERNAL_COMPILER_ERROR:         return "OPTIX_ERROR_INTERNAL_COMPILER_ERROR";
    case OPTIX_ERROR_DENOISER_MODEL_NOT_SET:          return "OPTIX_ERROR_DENOISER_MODEL_NOT_SET";
    case OPTIX_ERROR_DENOISER_NOT_INITIALIZED:        return "OPTIX_ERROR_DENOISER_NOT_INITIALIZED";
    case OPTIX_ERROR_NOT_COMPATIBLE:                  return "OPTIX_ERROR_NOT_COMPATIBLE";
    case OPTIX_ERROR_PAYLOAD_TYPE_MISMATCH:           return "OPTIX_ERROR_PAYLOAD_TYPE_MISMATCH";
    case OPTIX_ERROR_PAYLOAD_TYPE_RESOLUTION_FAILED:  return "OPTIX_ERROR_PAYLOAD_TYPE_RESOLUTION_FAILED";
    case OPTIX_ERROR_PAYLOAD_TYPE_ID_INVALID:         return "OPTIX_ERROR_PAYLOAD_TYPE_ID_INVALID";
    case OPTIX_ERROR_NOT_SUPPORTED:                   return "OPTIX_ERROR_NOT_SUPPORTED";
    case OPTIX_ERROR_UNSUPPORTED_ABI_VERSION:         return "OPTIX_ERROR_UNSUPPORTED_ABI_VERSION";
    case OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH:    return "OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH";
    case OPTIX_ERROR_INVALID_ENTRY_FUNCTION_OPTIONS:  return "OPTIX_ERROR_INVALID_ENTRY_FUNCTION_OPTIONS";
    case OPTIX_ERROR_LIBRARY_NOT_FOUND:               return "OPTIX_ERROR_LIBRARY_NOT_FOUND";
    case OPTIX_ERROR_ENTRY_SYMBOL_NOT_FOUND:          return "OPTIX_ERROR_ENTRY_SYMBOL_NOT_FOUND";
    case OPTIX_ERROR_LIBRARY_UNLOAD_FAILURE:          return "OPTIX_ERROR_LIBRARY_UNLOAD_FAILURE";
    case OPTIX_ERROR_DEVICE_OUT_OF_MEMORY:            return "OPTIX_ERROR_DEVICE_OUT_OF_MEMORY";
    case OPTIX_ERROR_CUDA_ERROR:                      return "OPTIX_ERROR_CUDA_ERROR";
    case OPTIX_ERROR_INTERNAL_ERROR:                  return "OPTIX_ERROR_INTERNAL_ERROR";
    case OPTIX_ERROR_UNKNOWN:                         return "OPTIX_ERROR_UNKNOWN";
    default:                                          return "OPTIX_ERROR_UNKNOWN";
    }
}

OPTIXAPI const char *optixGetErrorString(OptixResult result) {
    switch (result) {
    case OPTIX_SUCCESS:                               return "Success";
    case OPTIX_ERROR_INVALID_VALUE:                   return "Invalid value";
    case OPTIX_ERROR_HOST_OUT_OF_MEMORY:              return "Host out of memory";
    case OPTIX_ERROR_INVALID_OPERATION:               return "Invalid operation";
    case OPTIX_ERROR_FILE_IO_ERROR:                   return "File I/O error";
    case OPTIX_ERROR_INVALID_FILE_FORMAT:             return "Invalid file format";
    case OPTIX_ERROR_DISK_CACHE_INVALID_PATH:         return "Invalid disk cache path";
    case OPTIX_ERROR_DISK_CACHE_PERMISSION_ERROR:     return "Disk cache permission error";
    case OPTIX_ERROR_DISK_CACHE_DATABASE_ERROR:       return "Disk cache database error";
    case OPTIX_ERROR_DISK_CACHE_INVALID_DATA:         return "Invalid disk cache data";
    case OPTIX_ERROR_LAUNCH_FAILURE:                  return "Launch failure";
    case OPTIX_ERROR_INVALID_DEVICE_CONTEXT:          return "Invalid device context";
    case OPTIX_ERROR_CUDA_NOT_INITIALIZED:            return "CUDA not initialized";
    case OPTIX_ERROR_VALIDATION_FAILURE:              return "Validation failure";
    case OPTIX_ERROR_INVALID_INPUT:                   return "Invalid PTX or OptiX-IR input";
    case OPTIX_ERROR_INVALID_LAUNCH_PARAMETER:        return "Invalid launch parameter";
    case OPTIX_ERROR_INVALID_PAYLOAD_ACCESS:          return "Invalid payload access";
    case OPTIX_ERROR_INVALID_ATTRIBUTE_ACCESS:        return "Invalid attribute access";
    case OPTIX_ERROR_INVALID_FUNCTION_USE:            return "Invalid function use";
    case OPTIX_ERROR_INVALID_FUNCTION_ARGUMENTS:      return "Invalid function arguments";
    case OPTIX_ERROR_PIPELINE_OUT_OF_CONSTANT_MEMORY: return "Pipeline out of constant memory";
    case OPTIX_ERROR_PIPELINE_LINK_ERROR:             return "Pipeline link error";
    case OPTIX_ERROR_ILLEGAL_DURING_TASK_EXECUTE:     return "Illegal call during task execution";
    case OPTIX_ERROR_INTERNAL_COMPILER_ERROR:         return "Internal compiler error";
    case OPTIX_ERROR_DENOISER_MODEL_NOT_SET:          return "Denoiser model not set";
    case OPTIX_ERROR_DENOISER_NOT_INITIALIZED:        return "Denoiser not initialized";
    case OPTIX_ERROR_NOT_COMPATIBLE:                  return "Not compatible";
    case OPTIX_ERROR_PAYLOAD_TYPE_MISMATCH:           return "Payload type mismatch";
    case OPTIX_ERROR_PAYLOAD_TYPE_RESOLUTION_FAILED:  return "Payload type resolution failed";
    case OPTIX_ERROR_PAYLOAD_TYPE_ID_INVALID:         return "Invalid payload type ID";
    case OPTIX_ERROR_NOT_SUPPORTED:                   return "Operation not supported";
    case OPTIX_ERROR_UNSUPPORTED_ABI_VERSION:         return "Unsupported OptiX ABI version";
    case OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH:    return "Function table size mismatch";
    case OPTIX_ERROR_INVALID_ENTRY_FUNCTION_OPTIONS:  return "Invalid entry function options";
    case OPTIX_ERROR_LIBRARY_NOT_FOUND:               return "OptiX library not found";
    case OPTIX_ERROR_ENTRY_SYMBOL_NOT_FOUND:          return "OptiX entry symbol not found";
    case OPTIX_ERROR_LIBRARY_UNLOAD_FAILURE:          return "OptiX library unload failure";
    case OPTIX_ERROR_DEVICE_OUT_OF_MEMORY:            return "Device out of memory";
    case OPTIX_ERROR_CUDA_ERROR:                      return "CUDA error";
    case OPTIX_ERROR_INTERNAL_ERROR:                  return "Internal OptiX error";
    case OPTIX_ERROR_UNKNOWN:                         return "Unknown OptiX error";
    default:                                          return "Unknown OptiX error";
    }
}

/* ============================================================================
 * Host Context Log Callback Table & Pre-Packed 32B SBT Header Cache
 * ============================================================================ */
#define MAX_HOST_OPTIX_CTXS 64

typedef struct {
    bool               in_use;
    OptixDeviceContext ctx;
    uint64_t           cu_ctx_id;
    OptixLogCallback   log_cb;
    void              *log_cb_data;
    unsigned int       log_level;
} host_optix_ctx_t;

typedef struct {
    bool               in_use;
    OptixDeviceContext ctx;
    OptixProgramGroup  pg;
    bool               sbt_valid;
    uint8_t            sbt_hdr[NV_OPTIX_SBT_RECORD_HEADER_SIZE];
} host_optix_pg_t;

static pthread_mutex_t   g_state_mtx = PTHREAD_MUTEX_INITIALIZER;
static host_optix_ctx_t  g_host_ctxs[MAX_HOST_OPTIX_CTXS];
static host_optix_pg_t  *g_host_pgs  = NULL;
static size_t            g_host_pgs_cap = 0;

static void register_host_ctx(OptixDeviceContext ctx, uint64_t cu_ctx_id,
                              OptixLogCallback cb, void *cb_data, unsigned int level) {
    pthread_mutex_lock(&g_state_mtx);
    int slot = -1;
    for (int i = 0; i < MAX_HOST_OPTIX_CTXS; i++) {
        if (g_host_ctxs[i].in_use && g_host_ctxs[i].ctx == ctx) { slot = i; break; }
        if (!g_host_ctxs[i].in_use && slot < 0) slot = i;
    }
    if (slot >= 0) {
        g_host_ctxs[slot].in_use = true;
        g_host_ctxs[slot].ctx = ctx;
        g_host_ctxs[slot].cu_ctx_id = cu_ctx_id;
        g_host_ctxs[slot].log_cb = cb;
        g_host_ctxs[slot].log_cb_data = cb_data;
        g_host_ctxs[slot].log_level = level;
    }
    pthread_mutex_unlock(&g_state_mtx);
}

static void unregister_host_ctx(OptixDeviceContext ctx) {
    pthread_mutex_lock(&g_state_mtx);
    for (int i = 0; i < MAX_HOST_OPTIX_CTXS; i++) {
        if (g_host_ctxs[i].in_use && g_host_ctxs[i].ctx == ctx) {
            g_host_ctxs[i].in_use = false;
        }
    }
    for (size_t i = 0; i < g_host_pgs_cap; i++) {
        if (g_host_pgs[i].in_use && g_host_pgs[i].ctx == ctx) {
            g_host_pgs[i].in_use = false;
        }
    }
    pthread_mutex_unlock(&g_state_mtx);
}

static void cache_host_pg_sbt(OptixDeviceContext ctx, OptixProgramGroup pg,
                              const uint8_t sbt_hdr[NV_OPTIX_SBT_RECORD_HEADER_SIZE]) {
    if (!pg) return;
    pthread_mutex_lock(&g_state_mtx);
    host_optix_pg_t *slot = NULL;
    for (size_t i = 0; i < g_host_pgs_cap; i++) {
        if (g_host_pgs[i].in_use && g_host_pgs[i].pg == pg) { slot = &g_host_pgs[i]; break; }
        if (!g_host_pgs[i].in_use && !slot) slot = &g_host_pgs[i];
    }
    if (!slot) {
        size_t ncap = g_host_pgs_cap ? g_host_pgs_cap * 2U : 128U;
        host_optix_pg_t *narr = (host_optix_pg_t *)realloc(g_host_pgs, ncap * sizeof(*narr));
        if (narr) {
            memset(narr + g_host_pgs_cap, 0, (ncap - g_host_pgs_cap) * sizeof(*narr));
            g_host_pgs = narr;
            slot = &g_host_pgs[g_host_pgs_cap];
            g_host_pgs_cap = ncap;
        }
    }
    if (slot) {
        slot->in_use = true;
        slot->ctx = ctx;
        slot->pg = pg;
        slot->sbt_valid = (sbt_hdr != NULL);
        if (sbt_hdr) memcpy(slot->sbt_hdr, sbt_hdr, NV_OPTIX_SBT_RECORD_HEADER_SIZE);
    }
    pthread_mutex_unlock(&g_state_mtx);
}

static bool lookup_cached_pg_sbt(OptixProgramGroup pg, void *dst) {
    bool found = false;
    pthread_mutex_lock(&g_state_mtx);
    for (size_t i = 0; i < g_host_pgs_cap; i++) {
        if (g_host_pgs[i].in_use && g_host_pgs[i].pg == pg && g_host_pgs[i].sbt_valid) {
            memcpy(dst, g_host_pgs[i].sbt_hdr, NV_OPTIX_SBT_RECORD_HEADER_SIZE);
            found = true;
            break;
        }
    }
    pthread_mutex_unlock(&g_state_mtx);
    return found;
}

static void uncache_host_pg(OptixProgramGroup pg) {
    pthread_mutex_lock(&g_state_mtx);
    for (size_t i = 0; i < g_host_pgs_cap; i++) {
        if (g_host_pgs[i].in_use && g_host_pgs[i].pg == pg) {
            g_host_pgs[i].in_use = false;
            break;
        }
    }
    pthread_mutex_unlock(&g_state_mtx);
}

static void dispatch_cb_logs(uint64_t log_ctx_u64,
                             const struct nv_optix_cb_log *logs,
                             uint32_t num_logs,
                             OptixLogCallback override_cb,
                             void *override_data,
                             unsigned int override_lvl) {
    if (!logs || num_logs == 0) return;
    OptixLogCallback cb = override_cb;
    void *cb_data = override_data;
    unsigned int max_lvl = override_lvl;

    if (!cb && log_ctx_u64 != 0) {
        OptixDeviceContext target = (OptixDeviceContext)(uintptr_t)log_ctx_u64;
        pthread_mutex_lock(&g_state_mtx);
        for (int i = 0; i < MAX_HOST_OPTIX_CTXS; i++) {
            if (g_host_ctxs[i].in_use && g_host_ctxs[i].ctx == target) {
                cb = g_host_ctxs[i].log_cb;
                cb_data = g_host_ctxs[i].log_cb_data;
                max_lvl = g_host_ctxs[i].log_level;
                break;
            }
        }
        pthread_mutex_unlock(&g_state_mtx);
    }
    if (!cb || max_lvl == 0) return;

    for (uint32_t i = 0; i < num_logs; i++) {
        if (logs[i].level <= max_lvl) {
            char tag[sizeof(logs[i].tag)];
            char msg[sizeof(logs[i].msg)];
            memcpy(tag, logs[i].tag, sizeof(tag));
            memcpy(msg, logs[i].msg, sizeof(msg));
            tag[sizeof(tag) - 1U] = '\0';
            msg[sizeof(msg) - 1U] = '\0';
            cb(logs[i].level, tag, msg, cb_data);
        }
    }
}

/* ============================================================================
 * Core Host -> Guest OptiX RPC Helper
 * ============================================================================ */
static void init_req_hdr(struct nv_optix_req_hdr *hdr, uint32_t op, uint32_t op_flags) {
    hdr->cu.fn = NV_CUDA_OP_OPTIX_CALL;
    hdr->cu.flags = 0;
    hdr->cu.ctx_id = g_cur_ctx_id ? g_cur_ctx_id() : 0ULL;
    hdr->op = op;
    hdr->op_flags = op_flags;
}

/* Sends an NV_CUDA_OP_OPTIX_CALL request, automatically strips & dispatches any
 * trailing OptixLogCallback items, and returns the payload buffer to the caller. */
static OptixResult optix_rpc_var(const void *req,
                                 uint32_t req_len,
                                 uint32_t expected_min_resp,
                                 uint32_t max_body_resp,
                                 OptixLogCallback override_cb,
                                 void *override_data,
                                 unsigned int override_lvl,
                                 uint8_t **out_buf,
                                 uint32_t *out_body_len) {
    if (out_buf) *out_buf = NULL;
    if (out_body_len) *out_body_len = 0;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    uint32_t rcap = max_body_resp + NV_OPTIX_MAX_CB_LOGS * (uint32_t)sizeof(struct nv_optix_cb_log);
    uint8_t *rbuf = (uint8_t *)malloc(rcap);
    if (!rbuf) return OPTIX_ERROR_HOST_OUT_OF_MEMORY;

    uint32_t rlen = 0;
    int cr = g_pro_rpc(req, req_len, rbuf, rcap, &rlen);
    if (cr != 0 || rlen < sizeof(struct nv_optix_resp_hdr)) {
        free(rbuf);
        return OPTIX_ERROR_CUDA_ERROR;
    }

    struct nv_optix_resp_hdr rh;
    memcpy(&rh, rbuf, sizeof(rh));
    if (rh.cu.cu_result != 0) {
        free(rbuf);
        return OPTIX_ERROR_CUDA_ERROR;
    }

    uint32_t body_len = rlen;
    if (rh.num_logs > 0 && rh.num_logs <= NV_OPTIX_MAX_CB_LOGS) {
        uint32_t logs_bytes = rh.num_logs * (uint32_t)sizeof(struct nv_optix_cb_log);
        if (rlen >= sizeof(struct nv_optix_resp_hdr) + logs_bytes) {
            body_len = rlen - logs_bytes;
            const struct nv_optix_cb_log *logs =
                (const struct nv_optix_cb_log *)(rbuf + body_len);
            dispatch_cb_logs(rh.log_ctx, logs, rh.num_logs,
                             override_cb, override_data, override_lvl);
        }
    }

    if (rh.res == OPTIX_SUCCESS && body_len < expected_min_resp) {
        free(rbuf);
        return OPTIX_ERROR_INTERNAL_ERROR;
    }

    if (out_buf) {
        *out_buf = rbuf;
        if (out_body_len) *out_body_len = body_len;
    } else {
        free(rbuf);
    }
    return (OptixResult)rh.res;
}

static OptixResult optix_rpc_u64(uint32_t op,
                                 uint64_t a0, uint64_t a1, uint64_t a2,
                                 uint64_t a3, uint64_t a4, uint64_t a5,
                                 struct nv_optix_u64_resp *out) {
    struct nv_optix_u64_req req;
    memset(&req, 0, sizeof(req));
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;
    init_req_hdr(&req.hdr, op, 0);
    req.a0 = a0; req.a1 = a1; req.a2 = a2;
    req.a3 = a3; req.a4 = a4; req.a5 = a5;

    uint8_t *rbuf = NULL;
    uint32_t blen = 0;
    OptixResult r = optix_rpc_var(&req, sizeof(req),
                                  sizeof(struct nv_optix_u64_resp),
                                  sizeof(struct nv_optix_u64_resp),
                                  NULL, NULL, 0, &rbuf, &blen);
    if (rbuf) {
        if (out && blen >= sizeof(*out)) memcpy(out, rbuf, sizeof(*out));
        free(rbuf);
    }
    return r;
}

static bool validate_log_args(char *logString, size_t *logStringSize,
                              bool *out_want_log, uint32_t *out_log_cap) {
    *out_want_log = false;
    *out_log_cap = 0;
    if (logString != NULL && logStringSize == NULL) return false;
    if (logString == NULL && logStringSize != NULL && *logStringSize != 0) return false;
    if (logString != NULL && logStringSize != NULL) {
        *out_want_log = true;
        size_t cap = *logStringSize;
        if (cap > NV_OPTIX_MAX_LOG_STRING) cap = NV_OPTIX_MAX_LOG_STRING;
        *out_log_cap = (uint32_t)cap;
    }
    return true;
}

static void write_back_log(char *logString, size_t *logStringSize,
                           uint64_t total_sz, const void *src, uint32_t copy_len) {
    if (!logString || !logStringSize) return;
    size_t caller_cap = *logStringSize;
    if (caller_cap > 0) {
        size_t n = copy_len < caller_cap ? copy_len : caller_cap;
        if (n > 0 && src) memcpy(logString, src, n);
        logString[n < caller_cap ? n : (caller_cap - 1U)] = '\0';
    }
    *logStringSize = (size_t)total_sz;
}

/* ============================================================================
 * Compile Options Serializer (Bound Values + Payload Types + Launch Param Name)
 * ============================================================================ */
static bool pack_compile_opts(const OptixModuleCompileOptions *mopts,
                              const OptixPipelineCompileOptions *popts,
                              struct nv_optix_mod_opts_wire *mw,
                              struct nv_optix_pipe_opts_wire *pw,
                              uint8_t **out_blob,
                              uint32_t *out_blob_len) {
    memset(mw, 0, sizeof(*mw));
    memset(pw, 0, sizeof(*pw));
    *out_blob = NULL;
    *out_blob_len = 0;

    uint32_t nbv = 0, npt = 0;
    size_t extra_sz = 0;

    if (mopts) {
        mw->present = 1U;
        mw->max_register_count = mopts->maxRegisterCount;
        mw->opt_level = (int32_t)mopts->optLevel;
        mw->debug_level = (int32_t)mopts->debugLevel;
        nbv = mopts->numBoundValues;
        npt = mopts->numPayloadTypes;
        if ((nbv > 0 && !mopts->boundValues) || (npt > 0 && !mopts->payloadTypes)) return false;
        if (nbv > 4096U || npt > 64U) return false;
        mw->num_bound_values = nbv;
        mw->num_payload_types = npt;

        extra_sz += (size_t)nbv * sizeof(struct nv_optix_bound_val_wire);
        extra_sz += (size_t)npt * sizeof(struct nv_optix_payload_type_wire);
        for (uint32_t i = 0; i < nbv; i++) {
            const OptixModuleCompileBoundValueEntry *be = &mopts->boundValues[i];
            if (be->sizeInBytes > 0 && !be->boundValuePtr) return false;
            if (be->sizeInBytes > (16U * 1024U * 1024U)) return false;
            extra_sz += (be->sizeInBytes + 3U) & ~(size_t)3U;
            if (be->annotation) extra_sz += strlen(be->annotation) + 1U;
        }
        for (uint32_t i = 0; i < npt; i++) {
            const OptixPayloadType *pt = &mopts->payloadTypes[i];
            if (pt->numPayloadValues > 64U || (pt->numPayloadValues > 0 && !pt->payloadSemantics))
                return false;
            extra_sz += ((size_t)pt->numPayloadValues * sizeof(uint32_t) + 3U) & ~(size_t)3U;
        }
    }

    size_t lp_len = 0;
    if (popts) {
        pw->present = 1U;
        pw->uses_motion_blur = popts->usesMotionBlur;
        pw->traversable_graph_flags = popts->traversableGraphFlags;
        pw->num_payload_values = popts->numPayloadValues;
        pw->num_attribute_values = popts->numAttributeValues;
        pw->exception_flags = popts->exceptionFlags;
        pw->uses_primitive_type_flags = popts->usesPrimitiveTypeFlags;
        pw->allow_opacity_micromaps = popts->allowOpacityMicromaps;
        if (popts->pipelineLaunchParamsVariableName) {
            lp_len = strlen(popts->pipelineLaunchParamsVariableName) + 1U;
            extra_sz += lp_len;
        }
    }

    if (extra_sz == 0) return true;
    uint8_t *blob = (uint8_t *)calloc(1, extra_sz);
    if (!blob) return false;

    size_t bv_hdr_off = 0;
    size_t pt_hdr_off = (size_t)nbv * sizeof(struct nv_optix_bound_val_wire);
    size_t data_off   = pt_hdr_off + (size_t)npt * sizeof(struct nv_optix_payload_type_wire);

    for (uint32_t i = 0; i < nbv; i++) {
        const OptixModuleCompileBoundValueEntry *be = &mopts->boundValues[i];
        struct nv_optix_bound_val_wire bw;
        memset(&bw, 0, sizeof(bw));
        bw.param_offset = be->pipelineParamOffsetInBytes;
        bw.size_bytes = be->sizeInBytes;
        bw.val_off = (uint32_t)data_off;
        if (be->sizeInBytes > 0) {
            memcpy(blob + data_off, be->boundValuePtr, be->sizeInBytes);
            data_off += (be->sizeInBytes + 3U) & ~(size_t)3U;
        }
        if (be->annotation) {
            size_t al = strlen(be->annotation) + 1U;
            bw.annot_off = (uint32_t)data_off;
            bw.annot_len = (uint32_t)al;
            memcpy(blob + data_off, be->annotation, al);
            data_off += al;
        }
        memcpy(blob + bv_hdr_off + (size_t)i * sizeof(bw), &bw, sizeof(bw));
    }

    for (uint32_t i = 0; i < npt; i++) {
        const OptixPayloadType *pt = &mopts->payloadTypes[i];
        data_off = (data_off + 3U) & ~(size_t)3U;
        struct nv_optix_payload_type_wire ptw;
        ptw.num_values = pt->numPayloadValues;
        ptw.sem_off = (uint32_t)data_off;
        if (pt->numPayloadValues > 0) {
            size_t sb = (size_t)pt->numPayloadValues * sizeof(uint32_t);
            memcpy(blob + data_off, pt->payloadSemantics, sb);
            data_off += sb;
        }
        memcpy(blob + pt_hdr_off + (size_t)i * sizeof(ptw), &ptw, sizeof(ptw));
    }

    if (lp_len > 0) {
        pw->launch_param_name_off = (uint32_t)data_off;
        pw->launch_param_name_len = (uint32_t)lp_len;
        memcpy(blob + data_off, popts->pipelineLaunchParamsVariableName, lp_len);
        data_off += lp_len;
    }

    *out_blob = blob;
    *out_blob_len = (uint32_t)data_off;
    return true;
}

/* ============================================================================
 * Slots 2..11: Device Context Implementations
 * ============================================================================ */
static OptixResult host_optixDeviceContextCreate(OptixCUcontext fromContext,
                                                 const OptixDeviceContextOptions *options,
                                                 OptixDeviceContext *context) {
    if (!context) return OPTIX_ERROR_INVALID_VALUE;
    *context = NULL;
    if (options && (options->logCallbackLevel < 0 || options->logCallbackLevel > 4))
        return OPTIX_ERROR_INVALID_VALUE;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    uint64_t cu_ctx_id = fromContext ? (uint64_t)(uintptr_t)fromContext : g_cur_ctx_id();

    struct nv_optix_u64_req req;
    memset(&req, 0, sizeof(req));
    init_req_hdr(&req.hdr, NV_OPTIX_OP_CTX_CREATE, 0);
    req.hdr.cu.ctx_id = cu_ctx_id;
    req.a0 = cu_ctx_id;
    req.a1 = options ? 1ULL : 0ULL;
    req.a2 = options ? (uint64_t)(uint32_t)options->logCallbackLevel : 0ULL;
    req.a3 = options ? (uint64_t)(uint32_t)options->validationMode : 0ULL;
    req.a4 = (options && options->logCallbackFunction) ? 1ULL : 0ULL;

    uint8_t *rbuf = NULL;
    uint32_t blen = 0;
    OptixResult r = optix_rpc_var(&req, sizeof(req),
                                  sizeof(struct nv_optix_u64_resp),
                                  sizeof(struct nv_optix_u64_resp),
                                  options ? options->logCallbackFunction : NULL,
                                  options ? options->logCallbackData : NULL,
                                  options ? (unsigned int)options->logCallbackLevel : 0U,
                                  &rbuf, &blen);
    if (r == OPTIX_SUCCESS && rbuf && blen >= sizeof(struct nv_optix_u64_resp)) {
        struct nv_optix_u64_resp resp;
        memcpy(&resp, rbuf, sizeof(resp));
        OptixDeviceContext gctx = (OptixDeviceContext)(uintptr_t)resp.r0;
        register_host_ctx(gctx, cu_ctx_id,
                          options ? options->logCallbackFunction : NULL,
                          options ? options->logCallbackData : NULL,
                          options ? (unsigned int)options->logCallbackLevel : 0U);
        *context = gctx;
    }
    free(rbuf);
    return r;
}

static OptixResult host_optixDeviceContextDestroy(OptixDeviceContext context) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    OptixResult r = optix_rpc_u64(NV_OPTIX_OP_CTX_DESTROY,
                                  (uint64_t)(uintptr_t)context, 0, 0, 0, 0, 0, NULL);
    if (r == OPTIX_SUCCESS) unregister_host_ctx(context);
    return r;
}

static OptixResult host_optixDeviceContextGetProperty(OptixDeviceContext context,
                                                      OptixDeviceProperty property,
                                                      void *value,
                                                      size_t sizeInBytes) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (!value || sizeInBytes == 0 || sizeInBytes > 4096U) return OPTIX_ERROR_INVALID_VALUE;

    struct nv_optix_u64_req req;
    memset(&req, 0, sizeof(req));
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;
    init_req_hdr(&req.hdr, NV_OPTIX_OP_CTX_GET_PROPERTY, 0);
    req.a0 = (uint64_t)(uintptr_t)context;
    req.a1 = (uint64_t)(uint32_t)property;
    req.a2 = (uint64_t)sizeInBytes;

    uint8_t *rbuf = NULL;
    uint32_t blen = 0;
    OptixResult r = optix_rpc_var(&req, sizeof(req),
                                  sizeof(struct nv_optix_bytes_resp),
                                  (uint32_t)(sizeof(struct nv_optix_bytes_resp) + sizeInBytes),
                                  NULL, NULL, 0, &rbuf, &blen);
    if (r == OPTIX_SUCCESS && rbuf) {
        struct nv_optix_bytes_resp br;
        memcpy(&br, rbuf, sizeof(br));
        if (br.byte_len == sizeInBytes && blen >= sizeof(br) + sizeInBytes) {
            memcpy(value, rbuf + sizeof(br), sizeInBytes);
        } else {
            r = OPTIX_ERROR_INTERNAL_ERROR;
        }
    }
    free(rbuf);
    return r;
}

static OptixResult host_optixDeviceContextSetLogCallback(OptixDeviceContext context,
                                                         OptixLogCallback callbackFunction,
                                                         void *callbackData,
                                                         unsigned int callbackLevel) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (callbackLevel > 4U) return OPTIX_ERROR_INVALID_VALUE;
    register_host_ctx(context, 0, callbackFunction, callbackData, callbackLevel);
    return optix_rpc_u64(NV_OPTIX_OP_CTX_SET_LOG_CALLBACK,
                         (uint64_t)(uintptr_t)context,
                         callbackFunction ? 1ULL : 0ULL,
                         callbackLevel, 0, 0, 0, NULL);
}

static OptixResult host_optixDeviceContextSetCacheEnabled(OptixDeviceContext context, int enabled) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    return optix_rpc_u64(NV_OPTIX_OP_CTX_SET_CACHE_ENABLED,
                         (uint64_t)(uintptr_t)context, (uint64_t)(uint32_t)enabled,
                         0, 0, 0, 0, NULL);
}

static OptixResult host_optixDeviceContextSetCacheLocation(OptixDeviceContext context,
                                                           const char *location) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (!location || !location[0]) return OPTIX_ERROR_INVALID_VALUE;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    struct nv_optix_str_req req;
    memset(&req, 0, sizeof(req));
    init_req_hdr(&req.hdr, NV_OPTIX_OP_CTX_SET_CACHE_LOCATION, 0);
    req.ctx = (uint64_t)(uintptr_t)context;
    snprintf(req.str, sizeof(req.str), "%s", location);
    return optix_rpc_var(&req, sizeof(req),
                         sizeof(struct nv_optix_u64_resp),
                         sizeof(struct nv_optix_u64_resp),
                         NULL, NULL, 0, NULL, NULL);
}

static OptixResult host_optixDeviceContextSetCacheDatabaseSizes(OptixDeviceContext context,
                                                                size_t lowWaterMark,
                                                                size_t highWaterMark) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    return optix_rpc_u64(NV_OPTIX_OP_CTX_SET_CACHE_DB_SIZES,
                         (uint64_t)(uintptr_t)context, lowWaterMark, highWaterMark,
                         0, 0, 0, NULL);
}

static OptixResult host_optixDeviceContextGetCacheEnabled(OptixDeviceContext context, int *enabled) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (!enabled) return OPTIX_ERROR_INVALID_VALUE;
    struct nv_optix_u64_resp resp;
    OptixResult r = optix_rpc_u64(NV_OPTIX_OP_CTX_GET_CACHE_ENABLED,
                                  (uint64_t)(uintptr_t)context, 0, 0, 0, 0, 0, &resp);
    if (r == OPTIX_SUCCESS) *enabled = (int)resp.r0;
    return r;
}

static OptixResult host_optixDeviceContextGetCacheLocation(OptixDeviceContext context,
                                                           char *location,
                                                           size_t locationSize) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (!location || locationSize == 0) return OPTIX_ERROR_INVALID_VALUE;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    struct nv_optix_u64_req req;
    memset(&req, 0, sizeof(req));
    init_req_hdr(&req.hdr, NV_OPTIX_OP_CTX_GET_CACHE_LOCATION, 0);
    req.a0 = (uint64_t)(uintptr_t)context;
    req.a1 = (uint64_t)locationSize;

    uint8_t *rbuf = NULL;
    uint32_t blen = 0;
    OptixResult r = optix_rpc_var(&req, sizeof(req),
                                  sizeof(struct nv_optix_bytes_resp),
                                  (uint32_t)(sizeof(struct nv_optix_bytes_resp) + 4096U),
                                  NULL, NULL, 0, &rbuf, &blen);
    if (r == OPTIX_SUCCESS && rbuf) {
        struct nv_optix_bytes_resp br;
        memcpy(&br, rbuf, sizeof(br));
        if (br.byte_len > 0 && br.byte_len <= locationSize && blen >= sizeof(br) + br.byte_len) {
            memcpy(location, rbuf + sizeof(br), br.byte_len);
            location[locationSize - 1U] = '\0';
        }
    }
    free(rbuf);
    return r;
}

static OptixResult host_optixDeviceContextGetCacheDatabaseSizes(OptixDeviceContext context,
                                                                size_t *lowWaterMark,
                                                                size_t *highWaterMark) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (!lowWaterMark || !highWaterMark) return OPTIX_ERROR_INVALID_VALUE;
    struct nv_optix_u64_resp resp;
    OptixResult r = optix_rpc_u64(NV_OPTIX_OP_CTX_GET_CACHE_DB_SIZES,
                                  (uint64_t)(uintptr_t)context, 0, 0, 0, 0, 0, &resp);
    if (r == OPTIX_SUCCESS) {
        *lowWaterMark = (size_t)resp.r0;
        *highWaterMark = (size_t)resp.r1;
    }
    return r;
}

/* ============================================================================
 * Slots 12..17: Modules, Builtin IS & Async Compile Tasks
 * ============================================================================ */
static OptixResult do_module_create_common(uint32_t op,
                                           OptixDeviceContext context,
                                           const OptixModuleCompileOptions *moduleCompileOptions,
                                           const OptixPipelineCompileOptions *pipelineCompileOptions,
                                           const OptixBuiltinISOptions *builtinISOptions,
                                           const char *input,
                                           size_t inputSize,
                                           char *logString,
                                           size_t *logStringSize,
                                           OptixModule *module,
                                           OptixTask *firstTask) {
    const bool is_builtin = (op == NV_OPTIX_OP_BUILTIN_IS_MODULE_GET);
    const bool with_tasks = (op == NV_OPTIX_OP_MODULE_CREATE_WITH_TASKS);

    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (!moduleCompileOptions || !pipelineCompileOptions || !module) return OPTIX_ERROR_INVALID_VALUE;
    if (is_builtin && !builtinISOptions) return OPTIX_ERROR_INVALID_VALUE;
    if (!is_builtin && (!input || inputSize == 0)) return OPTIX_ERROR_INVALID_VALUE;
    if (with_tasks && !firstTask) return OPTIX_ERROR_INVALID_VALUE;
    if (!is_builtin && inputSize > NV_CUDA_MAX_STAGE_BLOB_SIZE) return OPTIX_ERROR_HOST_OUT_OF_MEMORY;

    bool want_log = false;
    uint32_t log_cap = 0;
    if (!is_builtin && !validate_log_args(logString, logStringSize, &want_log, &log_cap))
        return OPTIX_ERROR_INVALID_VALUE;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    struct nv_optix_mod_opts_wire mw;
    struct nv_optix_pipe_opts_wire pw;
    uint8_t *opts_blob = NULL;
    uint32_t opts_blob_len = 0;
    if (!pack_compile_opts(moduleCompileOptions, pipelineCompileOptions,
                           &mw, &pw, &opts_blob, &opts_blob_len)) {
        return OPTIX_ERROR_INVALID_VALUE;
    }

    uint32_t op_flags = want_log ? NV_OPTIX_MOD_FLAG_WANT_LOG : 0U;
    uint64_t blob_id = 0;
    bool staged = (!is_builtin &&
                   (inputSize > NV_CUDA_STAGE_BLOB_CHUNK_MAX ||
                    sizeof(struct nv_optix_module_create_req) + opts_blob_len + inputSize > NV_CUDA_STAGE_BLOB_CHUNK_MAX));
    if (staged) {
        if (g_stage_blob(input, inputSize, &blob_id) != 0 || blob_id == 0) {
            free(opts_blob);
            return OPTIX_ERROR_HOST_OUT_OF_MEMORY;
        }
        op_flags |= NV_OPTIX_MOD_FLAG_STAGED_INPUT;
    }

    size_t pkt_sz = sizeof(struct nv_optix_module_create_req) + opts_blob_len +
                    ((is_builtin || staged) ? 0U : inputSize);
    uint8_t *pkt = (uint8_t *)malloc(pkt_sz);
    if (!pkt) {
        if (blob_id) (void)g_free_blob(blob_id);
        free(opts_blob);
        return OPTIX_ERROR_HOST_OUT_OF_MEMORY;
    }

    struct nv_optix_module_create_req mr;
    memset(&mr, 0, sizeof(mr));
    init_req_hdr(&mr.hdr, op, op_flags);
    mr.ctx = (uint64_t)(uintptr_t)context;
    mr.mod_opts = mw;
    mr.pipe_opts = pw;
    if (is_builtin) mr.builtin_opts = *builtinISOptions;
    mr.input_size = is_builtin ? 0ULL : (uint64_t)inputSize;
    mr.input_blob_id = blob_id;
    mr.opts_blob_len = opts_blob_len;
    mr.log_cap = log_cap;

    memcpy(pkt, &mr, sizeof(mr));
    if (opts_blob_len > 0) memcpy(pkt + sizeof(mr), opts_blob, opts_blob_len);
    if (!is_builtin && !staged) memcpy(pkt + sizeof(mr) + opts_blob_len, input, inputSize);
    free(opts_blob);

    uint8_t *rbuf = NULL;
    uint32_t blen = 0;
    OptixResult r = optix_rpc_var(pkt, (uint32_t)pkt_sz,
                                  sizeof(struct nv_optix_module_create_resp),
                                  (uint32_t)sizeof(struct nv_optix_module_create_resp) + log_cap + 64U,
                                  NULL, NULL, 0, &rbuf, &blen);
    free(pkt);

    if (!rbuf && blob_id) {
        (void)g_free_blob(blob_id);
    }
    if (rbuf && blen >= sizeof(struct nv_optix_module_create_resp)) {
        struct nv_optix_module_create_resp resp;
        memcpy(&resp, rbuf, sizeof(resp));
        if (want_log && blen >= sizeof(resp) + resp.log_copy_len) {
            write_back_log(logString, logStringSize, resp.log_total_size,
                           rbuf + sizeof(resp), resp.log_copy_len);
        }
        if (r == OPTIX_SUCCESS) {
            *module = (OptixModule)(uintptr_t)resp.module_handle;
            if (with_tasks && firstTask) {
                *firstTask = (OptixTask)(uintptr_t)resp.first_task_handle;
            }
        }
    }
    free(rbuf);
    return r;
}

static OptixResult host_optixModuleCreate(OptixDeviceContext context,
                                          const OptixModuleCompileOptions *moduleCompileOptions,
                                          const OptixPipelineCompileOptions *pipelineCompileOptions,
                                          const char *input,
                                          size_t inputSize,
                                          char *logString,
                                          size_t *logStringSize,
                                          OptixModule *module) {
    return do_module_create_common(NV_OPTIX_OP_MODULE_CREATE, context,
                                   moduleCompileOptions, pipelineCompileOptions, NULL,
                                   input, inputSize, logString, logStringSize, module, NULL);
}

static OptixResult host_optixModuleCreateWithTasks(
    OptixDeviceContext context,
    const OptixModuleCompileOptions *moduleCompileOptions,
    const OptixPipelineCompileOptions *pipelineCompileOptions,
    const char *input,
    size_t inputSize,
    char *logString,
    size_t *logStringSize,
    OptixModule *module,
    OptixTask *firstTask) {
    return do_module_create_common(NV_OPTIX_OP_MODULE_CREATE_WITH_TASKS, context,
                                   moduleCompileOptions, pipelineCompileOptions, NULL,
                                   input, inputSize, logString, logStringSize, module, firstTask);
}

static OptixResult host_optixModuleGetCompilationState(OptixModule module,
                                                       OptixModuleCompileState *state) {
    if (!module || !state) return OPTIX_ERROR_INVALID_VALUE;
    struct nv_optix_u64_resp resp;
    OptixResult r = optix_rpc_u64(NV_OPTIX_OP_MODULE_GET_COMP_STATE,
                                  (uint64_t)(uintptr_t)module, 0, 0, 0, 0, 0, &resp);
    if (r == OPTIX_SUCCESS) *state = (OptixModuleCompileState)resp.r0;
    return r;
}

static OptixResult host_optixModuleDestroy(OptixModule module) {
    if (!module) return OPTIX_ERROR_INVALID_VALUE;
    return optix_rpc_u64(NV_OPTIX_OP_MODULE_DESTROY,
                         (uint64_t)(uintptr_t)module, 0, 0, 0, 0, 0, NULL);
}

static OptixResult host_optixBuiltinISModuleGet(
    OptixDeviceContext context,
    const OptixModuleCompileOptions *moduleCompileOptions,
    const OptixPipelineCompileOptions *pipelineCompileOptions,
    const OptixBuiltinISOptions *builtinISOptions,
    OptixModule *builtinModule) {
    return do_module_create_common(NV_OPTIX_OP_BUILTIN_IS_MODULE_GET, context,
                                   moduleCompileOptions, pipelineCompileOptions, builtinISOptions,
                                   NULL, 0, NULL, NULL, builtinModule, NULL);
}

static OptixResult host_optixTaskExecute(OptixTask task,
                                         OptixTask *additionalTasks,
                                         unsigned int maxNumAdditionalTasks,
                                         unsigned int *numAdditionalTasksCreated) {
    if (!task || !numAdditionalTasksCreated) return OPTIX_ERROR_INVALID_VALUE;
    if (maxNumAdditionalTasks > 0 && !additionalTasks) return OPTIX_ERROR_INVALID_VALUE;
    *numAdditionalTasksCreated = 0;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    uint32_t clamped = maxNumAdditionalTasks > NV_OPTIX_MAX_ADDITIONAL_TASKS
                           ? NV_OPTIX_MAX_ADDITIONAL_TASKS : maxNumAdditionalTasks;

    struct nv_optix_u64_req req;
    memset(&req, 0, sizeof(req));
    init_req_hdr(&req.hdr, NV_OPTIX_OP_TASK_EXECUTE, 0);
    req.a0 = (uint64_t)(uintptr_t)task;
    req.a1 = clamped;

    uint8_t *rbuf = NULL;
    uint32_t blen = 0;
    OptixResult r = optix_rpc_var(&req, sizeof(req),
                                  sizeof(struct nv_optix_task_exec_resp),
                                  sizeof(struct nv_optix_task_exec_resp),
                                  NULL, NULL, 0, &rbuf, &blen);
    if (rbuf && blen >= sizeof(struct nv_optix_task_exec_resp)) {
        struct nv_optix_task_exec_resp resp;
        memcpy(&resp, rbuf, sizeof(resp));
        uint32_t n = resp.num_created;
        if (n > clamped) n = clamped;
        for (uint32_t i = 0; i < n; i++) {
            additionalTasks[i] = (OptixTask)(uintptr_t)resp.additional_tasks[i];
        }
        *numAdditionalTasksCreated = n;
    }
    free(rbuf);
    return r;
}

/* ============================================================================
 * Slots 18..20: Program Groups
 * ============================================================================ */
static bool str_tbl_append(char **buf, size_t *len, size_t *cap,
                           const char *s, uint32_t *out_off, uint32_t *out_len) {
    *out_off = 0;
    *out_len = 0;
    if (!s) return true;
    size_t sl = strlen(s) + 1U;
    if (*len + sl > *cap) {
        size_t ncap = (*cap == 0) ? 256U : (*cap * 2U);
        while (ncap < *len + sl) ncap *= 2U;
        char *nb = (char *)realloc(*buf, ncap);
        if (!nb) return false;
        *buf = nb;
        *cap = ncap;
    }
    *out_off = (uint32_t)*len;
    *out_len = (uint32_t)sl;
    memcpy(*buf + *len, s, sl);
    *len += sl;
    return true;
}

static OptixResult host_optixProgramGroupCreate(OptixDeviceContext context,
                                                const OptixProgramGroupDesc *programDescriptions,
                                                unsigned int numProgramGroups,
                                                const OptixProgramGroupOptions *options,
                                                char *logString,
                                                size_t *logStringSize,
                                                OptixProgramGroup *programGroups) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (!programDescriptions || numProgramGroups == 0 || !programGroups)
        return OPTIX_ERROR_INVALID_VALUE;

    bool want_log = false;
    uint32_t log_cap = 0;
    if (!validate_log_args(logString, logStringSize, &want_log, &log_cap))
        return OPTIX_ERROR_INVALID_VALUE;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    bool has_pt = (options && options->payloadType != NULL);
    uint32_t pt_nvals = 0;
    if (has_pt) {
        pt_nvals = options->payloadType->numPayloadValues;
        if (pt_nvals > 64U || (pt_nvals > 0 && !options->payloadType->payloadSemantics))
            return OPTIX_ERROR_INVALID_VALUE;
    }

    struct nv_optix_pg_desc_wire *dws = (struct nv_optix_pg_desc_wire *)
        calloc(numProgramGroups, sizeof(struct nv_optix_pg_desc_wire));
    if (!dws) return OPTIX_ERROR_HOST_OUT_OF_MEMORY;

    char *stbl = NULL;
    size_t slen = 0, scap = 0;
    for (unsigned int i = 0; i < numProgramGroups; i++) {
        const OptixProgramGroupDesc *d = &programDescriptions[i];
        dws[i].kind = (int32_t)d->kind;
        dws[i].flags = d->flags;
        bool ok = true;
        switch (d->kind) {
        case OPTIX_PROGRAM_GROUP_KIND_RAYGEN:
        case OPTIX_PROGRAM_GROUP_KIND_MISS:
        case OPTIX_PROGRAM_GROUP_KIND_EXCEPTION:
            dws[i].mod0 = (uint64_t)(uintptr_t)d->raygen.module;
            ok = str_tbl_append(&stbl, &slen, &scap, d->raygen.entryFunctionName,
                                &dws[i].name0_off, &dws[i].name0_len);
            break;
        case OPTIX_PROGRAM_GROUP_KIND_HITGROUP:
            dws[i].mod0 = (uint64_t)(uintptr_t)d->hitgroup.moduleCH;
            dws[i].mod1 = (uint64_t)(uintptr_t)d->hitgroup.moduleAH;
            dws[i].mod2 = (uint64_t)(uintptr_t)d->hitgroup.moduleIS;
            ok = str_tbl_append(&stbl, &slen, &scap, d->hitgroup.entryFunctionNameCH,
                                &dws[i].name0_off, &dws[i].name0_len) &&
                 str_tbl_append(&stbl, &slen, &scap, d->hitgroup.entryFunctionNameAH,
                                &dws[i].name1_off, &dws[i].name1_len) &&
                 str_tbl_append(&stbl, &slen, &scap, d->hitgroup.entryFunctionNameIS,
                                &dws[i].name2_off, &dws[i].name2_len);
            break;
        case OPTIX_PROGRAM_GROUP_KIND_CALLABLES:
            dws[i].mod0 = (uint64_t)(uintptr_t)d->callables.moduleDC;
            dws[i].mod1 = (uint64_t)(uintptr_t)d->callables.moduleCC;
            ok = str_tbl_append(&stbl, &slen, &scap, d->callables.entryFunctionNameDC,
                                &dws[i].name0_off, &dws[i].name0_len) &&
                 str_tbl_append(&stbl, &slen, &scap, d->callables.entryFunctionNameCC,
                                &dws[i].name1_off, &dws[i].name1_len);
            break;
        default:
            break;
        }
        if (!ok) {
            free(stbl);
            free(dws);
            return OPTIX_ERROR_HOST_OUT_OF_MEMORY;
        }
    }

    size_t descs_bytes = (size_t)numProgramGroups * sizeof(struct nv_optix_pg_desc_wire);
    size_t psem_bytes  = has_pt ? (size_t)pt_nvals * sizeof(uint32_t) : 0U;
    size_t pay_len     = descs_bytes + psem_bytes + slen;
    if (pay_len > NV_CUDA_MAX_STAGE_BLOB_SIZE) {
        free(stbl);
        free(dws);
        return OPTIX_ERROR_HOST_OUT_OF_MEMORY;
    }

    uint8_t *pay = (uint8_t *)malloc(pay_len ? pay_len : 1U);
    if (!pay) {
        free(stbl);
        free(dws);
        return OPTIX_ERROR_HOST_OUT_OF_MEMORY;
    }
    memcpy(pay, dws, descs_bytes);
    if (psem_bytes > 0) memcpy(pay + descs_bytes, options->payloadType->payloadSemantics, psem_bytes);
    if (slen > 0) memcpy(pay + descs_bytes + psem_bytes, stbl, slen);
    free(stbl);
    free(dws);

    uint32_t op_flags = (want_log ? NV_OPTIX_PG_FLAG_WANT_LOG : 0U) |
                        (has_pt ? NV_OPTIX_PG_FLAG_HAS_PAYLOAD : 0U);
    uint64_t blob_id = 0;
    bool staged = (sizeof(struct nv_optix_pg_create_req) + pay_len > NV_CUDA_STAGE_BLOB_CHUNK_MAX);
    if (staged) {
        if (g_stage_blob(pay, pay_len, &blob_id) != 0 || blob_id == 0) {
            free(pay);
            return OPTIX_ERROR_HOST_OUT_OF_MEMORY;
        }
        op_flags |= NV_OPTIX_PG_FLAG_STAGED_DESC;
    }

    size_t pkt_sz = sizeof(struct nv_optix_pg_create_req) + (staged ? 0U : pay_len);
    uint8_t *pkt = (uint8_t *)malloc(pkt_sz);
    if (!pkt) {
        if (blob_id) (void)g_free_blob(blob_id);
        free(pay);
        return OPTIX_ERROR_HOST_OUT_OF_MEMORY;
    }

    struct nv_optix_pg_create_req pr;
    memset(&pr, 0, sizeof(pr));
    init_req_hdr(&pr.hdr, NV_OPTIX_OP_PG_CREATE, op_flags);
    pr.ctx = (uint64_t)(uintptr_t)context;
    pr.num_pgs = numProgramGroups;
    pr.payload_num_values = pt_nvals;
    pr.str_table_len = (uint32_t)slen;
    pr.log_cap = log_cap;
    pr.staged_blob_id = blob_id;
    pr.payload_total_len = (uint64_t)pay_len;
    memcpy(pkt, &pr, sizeof(pr));
    if (!staged && pay_len > 0) memcpy(pkt + sizeof(pr), pay, pay_len);
    free(pay);

    size_t items_bytes = (size_t)numProgramGroups * sizeof(struct nv_optix_pg_out_item);
    size_t max_resp = sizeof(struct nv_optix_pg_create_resp) + items_bytes + log_cap + 64U;
    uint8_t *rbuf = NULL;
    uint32_t blen = 0;
    OptixResult r = optix_rpc_var(pkt, (uint32_t)pkt_sz,
                                  sizeof(struct nv_optix_pg_create_resp),
                                  (uint32_t)max_resp,
                                  NULL, NULL, 0, &rbuf, &blen);
    free(pkt);
    if (!rbuf && blob_id) (void)g_free_blob(blob_id);

    if (rbuf && blen >= sizeof(struct nv_optix_pg_create_resp)) {
        struct nv_optix_pg_create_resp resp;
        memcpy(&resp, rbuf, sizeof(resp));
        size_t actual_items_bytes = (size_t)resp.num_pgs * sizeof(struct nv_optix_pg_out_item);
        if (want_log && blen >= sizeof(resp) + actual_items_bytes + resp.log_copy_len) {
            write_back_log(logString, logStringSize, resp.log_total_size,
                           rbuf + sizeof(resp) + actual_items_bytes, resp.log_copy_len);
        }
        if (r == OPTIX_SUCCESS && resp.num_pgs == numProgramGroups &&
            blen >= sizeof(resp) + actual_items_bytes) {
            const uint8_t *ip = rbuf + sizeof(resp);
            for (uint32_t i = 0; i < numProgramGroups; i++) {
                struct nv_optix_pg_out_item item;
                memcpy(&item, ip + (size_t)i * sizeof(item), sizeof(item));
                OptixProgramGroup pg = (OptixProgramGroup)(uintptr_t)item.handle;
                programGroups[i] = pg;
                cache_host_pg_sbt(context, pg, item.sbt_valid ? item.sbt_header : NULL);
            }
        }
    }
    free(rbuf);
    return r;
}

static OptixResult host_optixProgramGroupDestroy(OptixProgramGroup programGroup) {
    if (!programGroup) return OPTIX_ERROR_INVALID_VALUE;
    uncache_host_pg(programGroup);
    return optix_rpc_u64(NV_OPTIX_OP_PG_DESTROY,
                         (uint64_t)(uintptr_t)programGroup, 0, 0, 0, 0, 0, NULL);
}

static OptixResult host_optixProgramGroupGetStackSize(OptixProgramGroup programGroup,
                                                      OptixStackSizes *stackSizes,
                                                      OptixPipeline pipeline) {
    if (!programGroup || !stackSizes) return OPTIX_ERROR_INVALID_VALUE;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    struct nv_optix_u64_req req;
    memset(&req, 0, sizeof(req));
    init_req_hdr(&req.hdr, NV_OPTIX_OP_PG_GET_STACK_SIZE, 0);
    req.a0 = (uint64_t)(uintptr_t)programGroup;
    req.a1 = (uint64_t)(uintptr_t)pipeline;

    uint8_t *rbuf = NULL;
    uint32_t blen = 0;
    OptixResult r = optix_rpc_var(&req, sizeof(req),
                                  sizeof(struct nv_optix_bytes_resp),
                                  sizeof(struct nv_optix_bytes_resp) + sizeof(OptixStackSizes),
                                  NULL, NULL, 0, &rbuf, &blen);
    if (r == OPTIX_SUCCESS && rbuf && blen >= sizeof(struct nv_optix_bytes_resp) + sizeof(OptixStackSizes)) {
        memcpy(stackSizes, rbuf + sizeof(struct nv_optix_bytes_resp), sizeof(OptixStackSizes));
    }
    free(rbuf);
    return r;
}

/* ============================================================================
 * Slots 21..23: Pipelines
 * ============================================================================ */
static OptixResult host_optixPipelineCreate(OptixDeviceContext context,
                                            const OptixPipelineCompileOptions *pipelineCompileOptions,
                                            const OptixPipelineLinkOptions *pipelineLinkOptions,
                                            const OptixProgramGroup *programGroups,
                                            unsigned int numProgramGroups,
                                            char *logString,
                                            size_t *logStringSize,
                                            OptixPipeline *pipeline) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (!pipelineCompileOptions || !pipelineLinkOptions || !pipeline)
        return OPTIX_ERROR_INVALID_VALUE;
    if (numProgramGroups > 0 && !programGroups) return OPTIX_ERROR_INVALID_VALUE;

    bool want_log = false;
    uint32_t log_cap = 0;
    if (!validate_log_args(logString, logStringSize, &want_log, &log_cap))
        return OPTIX_ERROR_INVALID_VALUE;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    struct nv_optix_mod_opts_wire mw;
    struct nv_optix_pipe_opts_wire pw;
    uint8_t *opts_blob = NULL;
    uint32_t opts_blob_len = 0;
    if (!pack_compile_opts(NULL, pipelineCompileOptions, &mw, &pw, &opts_blob, &opts_blob_len))
        return OPTIX_ERROR_INVALID_VALUE;

    size_t pgs_bytes = (size_t)numProgramGroups * sizeof(uint64_t);
    size_t pay_len = (size_t)opts_blob_len + pgs_bytes;
    uint8_t *pay = (uint8_t *)malloc(pay_len ? pay_len : 1U);
    if (!pay) {
        free(opts_blob);
        return OPTIX_ERROR_HOST_OUT_OF_MEMORY;
    }
    if (opts_blob_len > 0) memcpy(pay, opts_blob, opts_blob_len);
    free(opts_blob);
    for (unsigned int i = 0; i < numProgramGroups; i++) {
        uint64_t h = (uint64_t)(uintptr_t)programGroups[i];
        memcpy(pay + opts_blob_len + (size_t)i * sizeof(uint64_t), &h, sizeof(uint64_t));
    }

    uint32_t op_flags = want_log ? NV_OPTIX_PIPE_FLAG_WANT_LOG : 0U;
    uint64_t blob_id = 0;
    bool staged = (sizeof(struct nv_optix_pipeline_create_req) + pay_len > NV_CUDA_STAGE_BLOB_CHUNK_MAX);
    if (staged) {
        if (g_stage_blob(pay, pay_len, &blob_id) != 0 || blob_id == 0) {
            free(pay);
            return OPTIX_ERROR_HOST_OUT_OF_MEMORY;
        }
        op_flags |= NV_OPTIX_PIPE_FLAG_STAGED_PGS;
    }

    size_t pkt_sz = sizeof(struct nv_optix_pipeline_create_req) + (staged ? 0U : pay_len);
    uint8_t *pkt = (uint8_t *)malloc(pkt_sz);
    if (!pkt) {
        if (blob_id) (void)g_free_blob(blob_id);
        free(pay);
        return OPTIX_ERROR_HOST_OUT_OF_MEMORY;
    }

    struct nv_optix_pipeline_create_req pr;
    memset(&pr, 0, sizeof(pr));
    init_req_hdr(&pr.hdr, NV_OPTIX_OP_PIPELINE_CREATE, op_flags);
    pr.ctx = (uint64_t)(uintptr_t)context;
    pr.pipe_opts = pw;
    pr.max_trace_depth = pipelineLinkOptions->maxTraceDepth;
    pr.num_pgs = numProgramGroups;
    pr.opts_blob_len = opts_blob_len;
    pr.log_cap = log_cap;
    pr.staged_blob_id = blob_id;
    pr.payload_total_len = (uint64_t)pay_len;
    memcpy(pkt, &pr, sizeof(pr));
    if (!staged && pay_len > 0) memcpy(pkt + sizeof(pr), pay, pay_len);
    free(pay);

    uint8_t *rbuf = NULL;
    uint32_t blen = 0;
    OptixResult r = optix_rpc_var(pkt, (uint32_t)pkt_sz,
                                  sizeof(struct nv_optix_pipeline_create_resp),
                                  (uint32_t)sizeof(struct nv_optix_pipeline_create_resp) + log_cap + 64U,
                                  NULL, NULL, 0, &rbuf, &blen);
    free(pkt);
    if (!rbuf && blob_id) (void)g_free_blob(blob_id);

    if (rbuf && blen >= sizeof(struct nv_optix_pipeline_create_resp)) {
        struct nv_optix_pipeline_create_resp resp;
        memcpy(&resp, rbuf, sizeof(resp));
        if (want_log && blen >= sizeof(resp) + resp.log_copy_len) {
            write_back_log(logString, logStringSize, resp.log_total_size,
                           rbuf + sizeof(resp), resp.log_copy_len);
        }
        if (r == OPTIX_SUCCESS) {
            *pipeline = (OptixPipeline)(uintptr_t)resp.pipeline_handle;
        }
    }
    free(rbuf);
    return r;
}

static OptixResult host_optixPipelineDestroy(OptixPipeline pipeline) {
    if (!pipeline) return OPTIX_ERROR_INVALID_VALUE;
    return optix_rpc_u64(NV_OPTIX_OP_PIPELINE_DESTROY,
                         (uint64_t)(uintptr_t)pipeline, 0, 0, 0, 0, 0, NULL);
}

static OptixResult host_optixPipelineSetStackSize(
    OptixPipeline pipeline,
    unsigned int directCallableStackSizeFromTraversal,
    unsigned int directCallableStackSizeFromState,
    unsigned int continuationStackSize,
    unsigned int maxTraversableGraphDepth) {
    if (!pipeline) return OPTIX_ERROR_INVALID_VALUE;
    return optix_rpc_u64(NV_OPTIX_OP_PIPELINE_SET_STACK_SIZE,
                         (uint64_t)(uintptr_t)pipeline,
                         directCallableStackSizeFromTraversal,
                         directCallableStackSizeFromState,
                         continuationStackSize,
                         maxTraversableGraphDepth, 0, NULL);
}

/* ============================================================================
 * Slots 24..37: Deep-Serialized Acceleration Structures & Micromap Arrays
 * ============================================================================ */
static size_t align8_host(size_t x) {
    return (x + 7U) & ~(size_t)7U;
}

typedef struct {
    uint8_t *data;
    size_t   len;
    size_t   cap;
} byte_vec_t;

static bool bvec_append(byte_vec_t *v, const void *src, size_t n, bool pad8) {
    size_t padded = pad8 ? align8_host(n) : n;
    if (v->len + padded > v->cap) {
        size_t ncap = v->cap ? v->cap * 2U : 4096U;
        while (ncap < v->len + padded) ncap *= 2U;
        uint8_t *nb = (uint8_t *)realloc(v->data, ncap);
        if (!nb) return false;
        v->data = nb;
        v->cap = ncap;
    }
    if (n > 0 && src) memcpy(v->data + v->len, src, n);
    if (padded > n) memset(v->data + v->len + n, 0, padded - n);
    v->len += padded;
    return true;
}

static OptixResult pack_build_inputs(const OptixAccelBuildOptions *accelOptions,
                                     const OptixBuildInput *buildInputs,
                                     unsigned int numBuildInputs,
                                     const OptixAccelEmitDesc *emittedProperties,
                                     unsigned int numEmittedProperties,
                                     byte_vec_t *out) {
    memset(out, 0, sizeof(*out));
    uint32_t num_keys = (accelOptions->motionOptions.numKeys > 1)
                            ? (uint32_t)accelOptions->motionOptions.numKeys : 1U;
    size_t key_ptrs_bytes = (size_t)num_keys * sizeof(OptixCUdeviceptr);

    for (unsigned int i = 0; i < numBuildInputs; i++) {
        const OptixBuildInput *bi = &buildInputs[i];
        struct nv_optix_bi_item_hdr ih;
        memset(&ih, 0, sizeof(ih));
        ih.type = (int32_t)bi->type;

        switch (bi->type) {
        case OPTIX_BUILD_INPUT_TYPE_TRIANGLES: {
            const OptixBuildInputTriangleArray *t = &bi->triangleArray;
            ih.base_bytes = (uint32_t)sizeof(*t);
            size_t ext = 0;
            if (t->vertexBuffers) { ih.ptr_mask |= NV_OPTIX_BI_HAS_VTX_BUFS; ext += align8_host(key_ptrs_bytes); }
            if (t->flags && t->numSbtRecords > 0) {
                ih.ptr_mask |= NV_OPTIX_BI_HAS_FLAGS;
                ext += align8_host((size_t)t->numSbtRecords * sizeof(uint32_t));
            }
            if (t->opacityMicromap.micromapUsageCounts &&
                t->opacityMicromap.numMicromapUsageCounts > 0) {
                ih.ptr_mask |= NV_OPTIX_BI_HAS_OMM_COUNTS;
                ext += align8_host((size_t)t->opacityMicromap.numMicromapUsageCounts *
                                   sizeof(OptixOpacityMicromapUsageCount));
            }
            if (t->displacementMicromap.displacementMicromapUsageCounts &&
                t->displacementMicromap.numDisplacementMicromapUsageCounts > 0) {
                ih.ptr_mask |= NV_OPTIX_BI_HAS_DMM_COUNTS;
                ext += align8_host((size_t)t->displacementMicromap.numDisplacementMicromapUsageCounts *
                                   sizeof(OptixDisplacementMicromapUsageCount));
            }
            ih.ext_bytes = (uint32_t)ext;
            OptixBuildInputTriangleArray clean = *t;
            clean.vertexBuffers = NULL;
            clean.flags = NULL;
            clean.opacityMicromap.micromapUsageCounts = NULL;
            clean.displacementMicromap.displacementMicromapUsageCounts = NULL;

            if (!bvec_append(out, &ih, sizeof(ih), false) ||
                !bvec_append(out, &clean, sizeof(clean), false)) goto oom;
            if ((ih.ptr_mask & NV_OPTIX_BI_HAS_VTX_BUFS) &&
                !bvec_append(out, t->vertexBuffers, key_ptrs_bytes, true)) goto oom;
            if ((ih.ptr_mask & NV_OPTIX_BI_HAS_FLAGS) &&
                !bvec_append(out, t->flags, (size_t)t->numSbtRecords * sizeof(uint32_t), true)) goto oom;
            if ((ih.ptr_mask & NV_OPTIX_BI_HAS_OMM_COUNTS) &&
                !bvec_append(out, t->opacityMicromap.micromapUsageCounts,
                             (size_t)t->opacityMicromap.numMicromapUsageCounts *
                             sizeof(OptixOpacityMicromapUsageCount), true)) goto oom;
            if ((ih.ptr_mask & NV_OPTIX_BI_HAS_DMM_COUNTS) &&
                !bvec_append(out, t->displacementMicromap.displacementMicromapUsageCounts,
                             (size_t)t->displacementMicromap.numDisplacementMicromapUsageCounts *
                             sizeof(OptixDisplacementMicromapUsageCount), true)) goto oom;
            break;
        }
        case OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES: {
            const OptixBuildInputCustomPrimitiveArray *cp = &bi->customPrimitiveArray;
            ih.base_bytes = (uint32_t)sizeof(*cp);
            size_t ext = 0;
            if (cp->aabbBuffers) { ih.ptr_mask |= NV_OPTIX_BI_HAS_AABB_BUFS; ext += align8_host(key_ptrs_bytes); }
            if (cp->flags && cp->numSbtRecords > 0) {
                ih.ptr_mask |= NV_OPTIX_BI_HAS_FLAGS;
                ext += align8_host((size_t)cp->numSbtRecords * sizeof(uint32_t));
            }
            ih.ext_bytes = (uint32_t)ext;
            OptixBuildInputCustomPrimitiveArray clean = *cp;
            clean.aabbBuffers = NULL;
            clean.flags = NULL;
            if (!bvec_append(out, &ih, sizeof(ih), false) ||
                !bvec_append(out, &clean, sizeof(clean), false)) goto oom;
            if ((ih.ptr_mask & NV_OPTIX_BI_HAS_AABB_BUFS) &&
                !bvec_append(out, cp->aabbBuffers, key_ptrs_bytes, true)) goto oom;
            if ((ih.ptr_mask & NV_OPTIX_BI_HAS_FLAGS) &&
                !bvec_append(out, cp->flags, (size_t)cp->numSbtRecords * sizeof(uint32_t), true)) goto oom;
            break;
        }
        case OPTIX_BUILD_INPUT_TYPE_INSTANCES:
        case OPTIX_BUILD_INPUT_TYPE_INSTANCE_POINTERS: {
            ih.base_bytes = (uint32_t)sizeof(OptixBuildInputInstanceArray);
            ih.ext_bytes = 0;
            if (!bvec_append(out, &ih, sizeof(ih), false) ||
                !bvec_append(out, &bi->instanceArray, sizeof(bi->instanceArray), false)) goto oom;
            break;
        }
        case OPTIX_BUILD_INPUT_TYPE_CURVES: {
            const OptixBuildInputCurveArray *cv = &bi->curveArray;
            ih.base_bytes = (uint32_t)sizeof(*cv);
            size_t ext = 0;
            if (cv->vertexBuffers) { ih.ptr_mask |= NV_OPTIX_BI_HAS_VTX_BUFS; ext += align8_host(key_ptrs_bytes); }
            if (cv->widthBuffers)  { ih.ptr_mask |= NV_OPTIX_BI_HAS_WIDTH_BUFS; ext += align8_host(key_ptrs_bytes); }
            if (cv->normalBuffers) { ih.ptr_mask |= NV_OPTIX_BI_HAS_NORM_BUFS; ext += align8_host(key_ptrs_bytes); }
            ih.ext_bytes = (uint32_t)ext;
            OptixBuildInputCurveArray clean = *cv;
            clean.vertexBuffers = NULL;
            clean.widthBuffers = NULL;
            clean.normalBuffers = NULL;
            if (!bvec_append(out, &ih, sizeof(ih), false) ||
                !bvec_append(out, &clean, sizeof(clean), false)) goto oom;
            if ((ih.ptr_mask & NV_OPTIX_BI_HAS_VTX_BUFS) &&
                !bvec_append(out, cv->vertexBuffers, key_ptrs_bytes, true)) goto oom;
            if ((ih.ptr_mask & NV_OPTIX_BI_HAS_WIDTH_BUFS) &&
                !bvec_append(out, cv->widthBuffers, key_ptrs_bytes, true)) goto oom;
            if ((ih.ptr_mask & NV_OPTIX_BI_HAS_NORM_BUFS) &&
                !bvec_append(out, cv->normalBuffers, key_ptrs_bytes, true)) goto oom;
            break;
        }
        case OPTIX_BUILD_INPUT_TYPE_SPHERES: {
            const OptixBuildInputSphereArray *sp = &bi->sphereArray;
            ih.base_bytes = (uint32_t)sizeof(*sp);
            size_t ext = 0;
            if (sp->vertexBuffers) { ih.ptr_mask |= NV_OPTIX_BI_HAS_VTX_BUFS; ext += align8_host(key_ptrs_bytes); }
            if (sp->radiusBuffers) { ih.ptr_mask |= NV_OPTIX_BI_HAS_RAD_BUFS; ext += align8_host(key_ptrs_bytes); }
            if (sp->flags && sp->numSbtRecords > 0) {
                ih.ptr_mask |= NV_OPTIX_BI_HAS_FLAGS;
                ext += align8_host((size_t)sp->numSbtRecords * sizeof(uint32_t));
            }
            ih.ext_bytes = (uint32_t)ext;
            OptixBuildInputSphereArray clean = *sp;
            clean.vertexBuffers = NULL;
            clean.radiusBuffers = NULL;
            clean.flags = NULL;
            if (!bvec_append(out, &ih, sizeof(ih), false) ||
                !bvec_append(out, &clean, sizeof(clean), false)) goto oom;
            if ((ih.ptr_mask & NV_OPTIX_BI_HAS_VTX_BUFS) &&
                !bvec_append(out, sp->vertexBuffers, key_ptrs_bytes, true)) goto oom;
            if ((ih.ptr_mask & NV_OPTIX_BI_HAS_RAD_BUFS) &&
                !bvec_append(out, sp->radiusBuffers, key_ptrs_bytes, true)) goto oom;
            if ((ih.ptr_mask & NV_OPTIX_BI_HAS_FLAGS) &&
                !bvec_append(out, sp->flags, (size_t)sp->numSbtRecords * sizeof(uint32_t), true)) goto oom;
            break;
        }
        default:
            free(out->data);
            memset(out, 0, sizeof(*out));
            return OPTIX_ERROR_INVALID_VALUE;
        }
    }

    if (numEmittedProperties > 0) {
        if (!bvec_append(out, emittedProperties,
                         (size_t)numEmittedProperties * sizeof(OptixAccelEmitDesc), false))
            goto oom;
    }
    if (out->len > NV_CUDA_MAX_STAGE_BLOB_SIZE) goto oom;
    return OPTIX_SUCCESS;

oom:
    free(out->data);
    memset(out, 0, sizeof(*out));
    return OPTIX_ERROR_HOST_OUT_OF_MEMORY;
}

static OptixResult do_accel_rpc(uint32_t op,
                                OptixDeviceContext context,
                                OptixCUstream stream,
                                const OptixAccelBuildOptions *accelOptions,
                                const OptixBuildInput *buildInputs,
                                unsigned int numBuildInputs,
                                OptixCUdeviceptr tempBuffer,
                                size_t tempBufferSizeInBytes,
                                OptixCUdeviceptr outputBuffer,
                                size_t outputBufferSizeInBytes,
                                const OptixAccelEmitDesc *emittedProperties,
                                unsigned int numEmittedProperties,
                                struct nv_optix_u64_resp *out_resp) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (!accelOptions || (numBuildInputs > 0 && !buildInputs)) return OPTIX_ERROR_INVALID_VALUE;
    if (numEmittedProperties > 0 && !emittedProperties) return OPTIX_ERROR_INVALID_VALUE;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    byte_vec_t pay;
    OptixResult pr = pack_build_inputs(accelOptions, buildInputs, numBuildInputs,
                                       emittedProperties, numEmittedProperties, &pay);
    if (pr != OPTIX_SUCCESS) return pr;

    uint32_t op_flags = 0;
    uint64_t blob_id = 0;
    bool staged = (sizeof(struct nv_optix_accel_req) + pay.len > NV_CUDA_STAGE_BLOB_CHUNK_MAX);
    if (staged) {
        if (g_stage_blob(pay.data, pay.len, &blob_id) != 0 || blob_id == 0) {
            free(pay.data);
            return OPTIX_ERROR_HOST_OUT_OF_MEMORY;
        }
        op_flags |= NV_OPTIX_ACCEL_FLAG_STAGED;
    }

    size_t pkt_sz = sizeof(struct nv_optix_accel_req) + (staged ? 0U : pay.len);
    uint8_t *pkt = (uint8_t *)malloc(pkt_sz);
    if (!pkt) {
        if (blob_id) (void)g_free_blob(blob_id);
        free(pay.data);
        return OPTIX_ERROR_HOST_OUT_OF_MEMORY;
    }

    struct nv_optix_accel_req ar;
    memset(&ar, 0, sizeof(ar));
    init_req_hdr(&ar.hdr, op, op_flags);
    ar.ctx = (uint64_t)(uintptr_t)context;
    ar.stream = (uint64_t)(uintptr_t)stream;
    ar.accel_opts = *accelOptions;
    ar.num_build_inputs = numBuildInputs;
    ar.num_emitted_props = numEmittedProperties;
    ar.temp_buffer = tempBuffer;
    ar.temp_buffer_size = tempBufferSizeInBytes;
    ar.output_buffer = outputBuffer;
    ar.output_buffer_size = outputBufferSizeInBytes;
    ar.staged_blob_id = blob_id;
    ar.payload_total_len = (uint64_t)pay.len;
    memcpy(pkt, &ar, sizeof(ar));
    if (!staged && pay.len > 0) memcpy(pkt + sizeof(ar), pay.data, pay.len);
    free(pay.data);

    uint8_t *rbuf = NULL;
    uint32_t blen = 0;
    OptixResult r = optix_rpc_var(pkt, (uint32_t)pkt_sz,
                                  sizeof(struct nv_optix_u64_resp),
                                  sizeof(struct nv_optix_u64_resp),
                                  NULL, NULL, 0, &rbuf, &blen);
    free(pkt);
    if (!rbuf && blob_id) (void)g_free_blob(blob_id);
    if (rbuf) {
        if (out_resp && blen >= sizeof(*out_resp)) memcpy(out_resp, rbuf, sizeof(*out_resp));
        free(rbuf);
    }
    return r;
}

static OptixResult host_optixAccelComputeMemoryUsage(OptixDeviceContext context,
                                                     const OptixAccelBuildOptions *accelOptions,
                                                     const OptixBuildInput *buildInputs,
                                                     unsigned int numBuildInputs,
                                                     OptixAccelBufferSizes *bufferSizes) {
    if (!bufferSizes) return OPTIX_ERROR_INVALID_VALUE;
    struct nv_optix_u64_resp resp;
    memset(&resp, 0, sizeof(resp));
    OptixResult r = do_accel_rpc(NV_OPTIX_OP_ACCEL_COMPUTE_MEM, context, NULL,
                                 accelOptions, buildInputs, numBuildInputs,
                                 0, 0, 0, 0, NULL, 0, &resp);
    if (r == OPTIX_SUCCESS) {
        bufferSizes->outputSizeInBytes = (size_t)resp.r0;
        bufferSizes->tempSizeInBytes = (size_t)resp.r1;
        bufferSizes->tempUpdateSizeInBytes = (size_t)resp.r2;
    }
    return r;
}

static OptixResult host_optixAccelBuild(OptixDeviceContext context,
                                        OptixCUstream stream,
                                        const OptixAccelBuildOptions *accelOptions,
                                        const OptixBuildInput *buildInputs,
                                        unsigned int numBuildInputs,
                                        OptixCUdeviceptr tempBuffer,
                                        size_t tempBufferSizeInBytes,
                                        OptixCUdeviceptr outputBuffer,
                                        size_t outputBufferSizeInBytes,
                                        OptixTraversableHandle *outputHandle,
                                        const OptixAccelEmitDesc *emittedProperties,
                                        unsigned int numEmittedProperties) {
    if (!outputHandle) return OPTIX_ERROR_INVALID_VALUE;
    struct nv_optix_u64_resp resp;
    memset(&resp, 0, sizeof(resp));
    OptixResult r = do_accel_rpc(NV_OPTIX_OP_ACCEL_BUILD, context, stream,
                                 accelOptions, buildInputs, numBuildInputs,
                                 tempBuffer, tempBufferSizeInBytes,
                                 outputBuffer, outputBufferSizeInBytes,
                                 emittedProperties, numEmittedProperties, &resp);
    if (r == OPTIX_SUCCESS) *outputHandle = (OptixTraversableHandle)resp.r0;
    return r;
}

static OptixResult host_optixAccelGetRelocationInfo(OptixDeviceContext context,
                                                    OptixTraversableHandle handle,
                                                    OptixRelocationInfo *info) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (!info) return OPTIX_ERROR_INVALID_VALUE;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    struct nv_optix_u64_req req;
    memset(&req, 0, sizeof(req));
    init_req_hdr(&req.hdr, NV_OPTIX_OP_ACCEL_GET_RELOC_INFO, 0);
    req.a0 = (uint64_t)(uintptr_t)context;
    req.a1 = (uint64_t)handle;

    uint8_t *rbuf = NULL;
    uint32_t blen = 0;
    OptixResult r = optix_rpc_var(&req, sizeof(req),
                                  sizeof(struct nv_optix_bytes_resp),
                                  sizeof(struct nv_optix_bytes_resp) + sizeof(OptixRelocationInfo),
                                  NULL, NULL, 0, &rbuf, &blen);
    if (r == OPTIX_SUCCESS && rbuf && blen >= sizeof(struct nv_optix_bytes_resp) + sizeof(OptixRelocationInfo)) {
        memcpy(info, rbuf + sizeof(struct nv_optix_bytes_resp), sizeof(OptixRelocationInfo));
    }
    free(rbuf);
    return r;
}

static OptixResult host_optixCheckRelocationCompatibility(OptixDeviceContext context,
                                                          const OptixRelocationInfo *info,
                                                          int *compatible) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (!info || !compatible) return OPTIX_ERROR_INVALID_VALUE;
    struct nv_optix_u64_resp resp;
    OptixResult r = optix_rpc_u64(NV_OPTIX_OP_CHECK_RELOC_COMPAT,
                                  (uint64_t)(uintptr_t)context,
                                  info->info[0], info->info[1], info->info[2], info->info[3],
                                  0, &resp);
    if (r == OPTIX_SUCCESS) *compatible = (int)resp.r0;
    return r;
}

static OptixResult host_optixAccelRelocate(OptixDeviceContext context,
                                           OptixCUstream stream,
                                           const OptixRelocationInfo *info,
                                           const OptixRelocateInput *relocateInputs,
                                           size_t numRelocateInputs,
                                           OptixCUdeviceptr targetAccel,
                                           size_t targetAccelSizeInBytes,
                                           OptixTraversableHandle *targetHandle) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (!info || !targetHandle || (numRelocateInputs > 0 && !relocateInputs))
        return OPTIX_ERROR_INVALID_VALUE;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    size_t pay_len = numRelocateInputs * sizeof(OptixRelocateInput);
    if (pay_len > NV_CUDA_MAX_STAGE_BLOB_SIZE) return OPTIX_ERROR_HOST_OUT_OF_MEMORY;

    uint32_t op_flags = 0;
    uint64_t blob_id = 0;
    bool staged = (sizeof(struct nv_optix_accel_reloc_req) + pay_len > NV_CUDA_STAGE_BLOB_CHUNK_MAX);
    if (staged) {
        if (g_stage_blob(relocateInputs, pay_len, &blob_id) != 0 || blob_id == 0)
            return OPTIX_ERROR_HOST_OUT_OF_MEMORY;
        op_flags |= NV_OPTIX_ACCEL_FLAG_STAGED;
    }

    size_t pkt_sz = sizeof(struct nv_optix_accel_reloc_req) + (staged ? 0U : pay_len);
    uint8_t *pkt = (uint8_t *)malloc(pkt_sz);
    if (!pkt) {
        if (blob_id) (void)g_free_blob(blob_id);
        return OPTIX_ERROR_HOST_OUT_OF_MEMORY;
    }

    struct nv_optix_accel_reloc_req rr;
    memset(&rr, 0, sizeof(rr));
    init_req_hdr(&rr.hdr, NV_OPTIX_OP_ACCEL_RELOCATE, op_flags);
    rr.ctx = (uint64_t)(uintptr_t)context;
    rr.stream = (uint64_t)(uintptr_t)stream;
    rr.info = *info;
    rr.num_relocate_inputs = (uint64_t)numRelocateInputs;
    rr.target_accel = targetAccel;
    rr.target_accel_size = targetAccelSizeInBytes;
    rr.staged_blob_id = blob_id;
    rr.payload_total_len = (uint64_t)pay_len;
    memcpy(pkt, &rr, sizeof(rr));
    if (!staged && pay_len > 0) memcpy(pkt + sizeof(rr), relocateInputs, pay_len);

    uint8_t *rbuf = NULL;
    uint32_t blen = 0;
    OptixResult r = optix_rpc_var(pkt, (uint32_t)pkt_sz,
                                  sizeof(struct nv_optix_u64_resp),
                                  sizeof(struct nv_optix_u64_resp),
                                  NULL, NULL, 0, &rbuf, &blen);
    free(pkt);
    if (!rbuf && blob_id) (void)g_free_blob(blob_id);
    if (rbuf) {
        if (r == OPTIX_SUCCESS && blen >= sizeof(struct nv_optix_u64_resp)) {
            struct nv_optix_u64_resp resp;
            memcpy(&resp, rbuf, sizeof(resp));
            *targetHandle = (OptixTraversableHandle)resp.r0;
        }
        free(rbuf);
    }
    return r;
}

static OptixResult host_optixAccelCompact(OptixDeviceContext context,
                                          OptixCUstream stream,
                                          OptixTraversableHandle inputHandle,
                                          OptixCUdeviceptr outputBuffer,
                                          size_t outputBufferSizeInBytes,
                                          OptixTraversableHandle *outputHandle) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (!outputHandle) return OPTIX_ERROR_INVALID_VALUE;
    struct nv_optix_u64_resp resp;
    OptixResult r = optix_rpc_u64(NV_OPTIX_OP_ACCEL_COMPACT,
                                  (uint64_t)(uintptr_t)context,
                                  (uint64_t)(uintptr_t)stream,
                                  inputHandle,
                                  outputBuffer,
                                  outputBufferSizeInBytes, 0, &resp);
    if (r == OPTIX_SUCCESS) *outputHandle = (OptixTraversableHandle)resp.r0;
    return r;
}

static OptixResult host_optixAccelEmitProperty(OptixDeviceContext context,
                                               OptixCUstream stream,
                                               OptixTraversableHandle handle,
                                               const OptixAccelEmitDesc *emittedProperty) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (!emittedProperty) return OPTIX_ERROR_INVALID_VALUE;
    return optix_rpc_u64(NV_OPTIX_OP_ACCEL_EMIT_PROPERTY,
                         (uint64_t)(uintptr_t)context,
                         (uint64_t)(uintptr_t)stream,
                         handle,
                         emittedProperty->result,
                         (uint64_t)(uint32_t)emittedProperty->type, 0, NULL);
}

static OptixResult host_optixConvertPointerToTraversableHandle(
    OptixDeviceContext onDevice,
    OptixCUdeviceptr pointer,
    OptixTraversableType traversableType,
    OptixTraversableHandle *traversableHandle) {
    if (!onDevice) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (!traversableHandle) return OPTIX_ERROR_INVALID_VALUE;
    struct nv_optix_u64_resp resp;
    OptixResult r = optix_rpc_u64(NV_OPTIX_OP_CONVERT_PTR_TO_TRAV,
                                  (uint64_t)(uintptr_t)onDevice,
                                  pointer,
                                  (uint64_t)(uint32_t)traversableType,
                                  0, 0, 0, &resp);
    if (r == OPTIX_SUCCESS) *traversableHandle = (OptixTraversableHandle)resp.r0;
    return r;
}

static OptixResult do_micromap_rpc(uint32_t op,
                                   OptixDeviceContext context,
                                   OptixCUstream stream,
                                   uint32_t flags,
                                   OptixCUdeviceptr val_buf,
                                   OptixCUdeviceptr desc_buf,
                                   uint32_t stride,
                                   uint32_t num_hist,
                                   const void *hist_ptr,
                                   const OptixMicromapBuffers *buffers,
                                   OptixMicromapBufferSizes *out_sizes) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (num_hist > 65536U || (num_hist > 0 && !hist_ptr)) return OPTIX_ERROR_INVALID_VALUE;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    size_t hist_bytes = hist_ptr ? (size_t)num_hist * 12U : 0U;
    size_t pkt_sz = sizeof(struct nv_optix_micromap_req) + hist_bytes;
    uint8_t *pkt = (uint8_t *)malloc(pkt_sz);
    if (!pkt) return OPTIX_ERROR_HOST_OUT_OF_MEMORY;

    struct nv_optix_micromap_req mr;
    memset(&mr, 0, sizeof(mr));
    init_req_hdr(&mr.hdr, op, 0);
    mr.ctx = (uint64_t)(uintptr_t)context;
    mr.stream = (uint64_t)(uintptr_t)stream;
    mr.flags = flags;
    mr.stride_bytes = stride;
    mr.values_or_input_buf = val_buf;
    mr.desc_buf = desc_buf;
    mr.num_hist = num_hist;
    mr.has_hist = hist_ptr ? 1U : 0U;
    if (buffers) mr.buffers = *buffers;
    memcpy(pkt, &mr, sizeof(mr));
    if (hist_bytes > 0) memcpy(pkt + sizeof(mr), hist_ptr, hist_bytes);

    uint8_t *rbuf = NULL;
    uint32_t blen = 0;
    OptixResult r = optix_rpc_var(pkt, (uint32_t)pkt_sz,
                                  sizeof(struct nv_optix_u64_resp),
                                  sizeof(struct nv_optix_u64_resp),
                                  NULL, NULL, 0, &rbuf, &blen);
    free(pkt);
    if (rbuf) {
        if (r == OPTIX_SUCCESS && out_sizes && blen >= sizeof(struct nv_optix_u64_resp)) {
            struct nv_optix_u64_resp resp;
            memcpy(&resp, rbuf, sizeof(resp));
            out_sizes->outputSizeInBytes = (size_t)resp.r0;
            out_sizes->tempSizeInBytes = (size_t)resp.r1;
        }
        free(rbuf);
    }
    return r;
}

static OptixResult host_optixOpacityMicromapArrayComputeMemoryUsage(
    OptixDeviceContext context,
    const OptixOpacityMicromapArrayBuildInput *buildInput,
    OptixMicromapBufferSizes *bufferSizes) {
    if (!buildInput || !bufferSizes) return OPTIX_ERROR_INVALID_VALUE;
    return do_micromap_rpc(NV_OPTIX_OP_OMM_COMPUTE_MEM, context, NULL,
                           buildInput->flags, buildInput->inputBuffer,
                           buildInput->perMicromapDescBuffer,
                           buildInput->perMicromapDescStrideInBytes,
                           buildInput->numMicromapHistogramEntries,
                           buildInput->micromapHistogramEntries,
                           NULL, bufferSizes);
}

static OptixResult host_optixOpacityMicromapArrayBuild(
    OptixDeviceContext context,
    OptixCUstream stream,
    const OptixOpacityMicromapArrayBuildInput *buildInput,
    const OptixMicromapBuffers *buffers) {
    if (!buildInput || !buffers) return OPTIX_ERROR_INVALID_VALUE;
    return do_micromap_rpc(NV_OPTIX_OP_OMM_BUILD, context, stream,
                           buildInput->flags, buildInput->inputBuffer,
                           buildInput->perMicromapDescBuffer,
                           buildInput->perMicromapDescStrideInBytes,
                           buildInput->numMicromapHistogramEntries,
                           buildInput->micromapHistogramEntries,
                           buffers, NULL);
}

static OptixResult host_optixOpacityMicromapArrayGetRelocationInfo(
    OptixDeviceContext context,
    OptixCUdeviceptr opacityMicromapArray,
    OptixRelocationInfo *info) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (!info) return OPTIX_ERROR_INVALID_VALUE;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    struct nv_optix_u64_req req;
    memset(&req, 0, sizeof(req));
    init_req_hdr(&req.hdr, NV_OPTIX_OP_OMM_GET_RELOC_INFO, 0);
    req.a0 = (uint64_t)(uintptr_t)context;
    req.a1 = opacityMicromapArray;

    uint8_t *rbuf = NULL;
    uint32_t blen = 0;
    OptixResult r = optix_rpc_var(&req, sizeof(req),
                                  sizeof(struct nv_optix_bytes_resp),
                                  sizeof(struct nv_optix_bytes_resp) + sizeof(OptixRelocationInfo),
                                  NULL, NULL, 0, &rbuf, &blen);
    if (r == OPTIX_SUCCESS && rbuf && blen >= sizeof(struct nv_optix_bytes_resp) + sizeof(OptixRelocationInfo)) {
        memcpy(info, rbuf + sizeof(struct nv_optix_bytes_resp), sizeof(OptixRelocationInfo));
    }
    free(rbuf);
    return r;
}

static OptixResult host_optixOpacityMicromapArrayRelocate(
    OptixDeviceContext context,
    OptixCUstream stream,
    const OptixRelocationInfo *info,
    OptixCUdeviceptr targetOpacityMicromapArray,
    size_t targetOpacityMicromapArraySizeInBytes) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (!info) return OPTIX_ERROR_INVALID_VALUE;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    struct nv_optix_accel_reloc_req rr;
    memset(&rr, 0, sizeof(rr));
    init_req_hdr(&rr.hdr, NV_OPTIX_OP_OMM_RELOCATE, 0);
    rr.ctx = (uint64_t)(uintptr_t)context;
    rr.stream = (uint64_t)(uintptr_t)stream;
    rr.info = *info;
    rr.target_accel = targetOpacityMicromapArray;
    rr.target_accel_size = targetOpacityMicromapArraySizeInBytes;
    return optix_rpc_var(&rr, sizeof(rr),
                         sizeof(struct nv_optix_u64_resp),
                         sizeof(struct nv_optix_u64_resp),
                         NULL, NULL, 0, NULL, NULL);
}

static OptixResult host_optixDisplacementMicromapArrayComputeMemoryUsage(
    OptixDeviceContext context,
    const OptixDisplacementMicromapArrayBuildInput *buildInput,
    OptixMicromapBufferSizes *bufferSizes) {
    if (!buildInput || !bufferSizes) return OPTIX_ERROR_INVALID_VALUE;
    return do_micromap_rpc(NV_OPTIX_OP_DMM_COMPUTE_MEM, context, NULL,
                           (uint32_t)buildInput->flags,
                           buildInput->displacementValuesBuffer,
                           buildInput->perDisplacementMicromapDescBuffer,
                           buildInput->perDisplacementMicromapDescStrideInBytes,
                           buildInput->numDisplacementMicromapHistogramEntries,
                           buildInput->displacementMicromapHistogramEntries,
                           NULL, bufferSizes);
}

static OptixResult host_optixDisplacementMicromapArrayBuild(
    OptixDeviceContext context,
    OptixCUstream stream,
    const OptixDisplacementMicromapArrayBuildInput *buildInput,
    const OptixMicromapBuffers *buffers) {
    if (!buildInput || !buffers) return OPTIX_ERROR_INVALID_VALUE;
    return do_micromap_rpc(NV_OPTIX_OP_DMM_BUILD, context, stream,
                           (uint32_t)buildInput->flags,
                           buildInput->displacementValuesBuffer,
                           buildInput->perDisplacementMicromapDescBuffer,
                           buildInput->perDisplacementMicromapDescStrideInBytes,
                           buildInput->numDisplacementMicromapHistogramEntries,
                           buildInput->displacementMicromapHistogramEntries,
                           buffers, NULL);
}

/* ============================================================================
 * Slots 38..39: SBT Record Packing (0-RPC cached + RPC fallback) & optixLaunch
 * ============================================================================ */
static OptixResult host_optixSbtRecordPackHeader(OptixProgramGroup programGroup,
                                                 void *sbtRecordHeaderHostPointer) {
    if (!programGroup || !sbtRecordHeaderHostPointer) return OPTIX_ERROR_INVALID_VALUE;

    /* Fast path: 0-RPC lookup of pre-packed 32-byte SBT header from ProgramGroupCreate */
    if (lookup_cached_pg_sbt(programGroup, sbtRecordHeaderHostPointer))
        return OPTIX_SUCCESS;

    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    struct nv_optix_u64_req req;
    memset(&req, 0, sizeof(req));
    init_req_hdr(&req.hdr, NV_OPTIX_OP_SBT_PACK_HEADER, 0);
    req.a0 = (uint64_t)(uintptr_t)programGroup;

    uint8_t *rbuf = NULL;
    uint32_t blen = 0;
    OptixResult r = optix_rpc_var(
        &req, sizeof(req),
        sizeof(struct nv_optix_bytes_resp),
        sizeof(struct nv_optix_bytes_resp) + NV_OPTIX_SBT_RECORD_HEADER_SIZE,
        NULL, NULL, 0, &rbuf, &blen);
    if (r == OPTIX_SUCCESS && rbuf &&
        blen >= sizeof(struct nv_optix_bytes_resp) + NV_OPTIX_SBT_RECORD_HEADER_SIZE) {
        const uint8_t *hdr_bytes = rbuf + sizeof(struct nv_optix_bytes_resp);
        memcpy(sbtRecordHeaderHostPointer, hdr_bytes, NV_OPTIX_SBT_RECORD_HEADER_SIZE);
        cache_host_pg_sbt(NULL, programGroup, hdr_bytes);
    }
    free(rbuf);
    return r;
}

static OptixResult host_optixLaunch(OptixPipeline pipeline,
                                    OptixCUstream stream,
                                    OptixCUdeviceptr pipelineParams,
                                    size_t pipelineParamsSize,
                                    const OptixShaderBindingTable *sbt,
                                    unsigned int width,
                                    unsigned int height,
                                    unsigned int depth) {
    if (!pipeline || !sbt) return OPTIX_ERROR_INVALID_VALUE;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    struct nv_optix_launch_req lr;
    memset(&lr, 0, sizeof(lr));
    init_req_hdr(&lr.hdr, NV_OPTIX_OP_LAUNCH, 0);
    lr.pipeline = (uint64_t)(uintptr_t)pipeline;
    lr.stream = (uint64_t)(uintptr_t)stream;
    lr.pipeline_params = pipelineParams;
    lr.pipeline_params_size = pipelineParamsSize;
    lr.sbt = *sbt;
    lr.width = width;
    lr.height = height;
    lr.depth = depth;

    return optix_rpc_var(&lr, sizeof(lr),
                         sizeof(struct nv_optix_u64_resp),
                         sizeof(struct nv_optix_u64_resp),
                         NULL, NULL, 0, NULL, NULL);
}

/* ============================================================================
 * Slots 40..47: AI Denoiser
 * ============================================================================ */
static OptixResult host_optixDenoiserCreate(OptixDeviceContext context,
                                            OptixDenoiserModelKind modelKind,
                                            const OptixDenoiserOptions *options,
                                            OptixDenoiser *returnHandle) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (!options || !returnHandle) return OPTIX_ERROR_INVALID_VALUE;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    struct nv_optix_denoiser_create_req dr;
    memset(&dr, 0, sizeof(dr));
    init_req_hdr(&dr.hdr, NV_OPTIX_OP_DENOISER_CREATE, 0);
    dr.ctx = (uint64_t)(uintptr_t)context;
    dr.model_kind = (int32_t)modelKind;
    dr.has_options = 1U;
    dr.options = *options;

    uint8_t *rbuf = NULL;
    uint32_t blen = 0;
    OptixResult r = optix_rpc_var(&dr, sizeof(dr),
                                  sizeof(struct nv_optix_u64_resp),
                                  sizeof(struct nv_optix_u64_resp),
                                  NULL, NULL, 0, &rbuf, &blen);
    if (r == OPTIX_SUCCESS && rbuf && blen >= sizeof(struct nv_optix_u64_resp)) {
        struct nv_optix_u64_resp resp;
        memcpy(&resp, rbuf, sizeof(resp));
        *returnHandle = (OptixDenoiser)(uintptr_t)resp.r0;
    }
    free(rbuf);
    return r;
}

static OptixResult host_optixDenoiserDestroy(OptixDenoiser handle) {
    if (!handle) return OPTIX_ERROR_INVALID_VALUE;
    return optix_rpc_u64(NV_OPTIX_OP_DENOISER_DESTROY,
                         (uint64_t)(uintptr_t)handle, 0, 0, 0, 0, 0, NULL);
}

static OptixResult host_optixDenoiserComputeMemoryResources(const OptixDenoiser handle,
                                                            unsigned int maximumInputWidth,
                                                            unsigned int maximumInputHeight,
                                                            OptixDenoiserSizes *returnSizes) {
    if (!handle || !returnSizes) return OPTIX_ERROR_INVALID_VALUE;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    struct nv_optix_u64_req req;
    memset(&req, 0, sizeof(req));
    init_req_hdr(&req.hdr, NV_OPTIX_OP_DENOISER_COMPUTE_MEM, 0);
    req.a0 = (uint64_t)(uintptr_t)handle;
    req.a1 = maximumInputWidth;
    req.a2 = maximumInputHeight;

    uint8_t *rbuf = NULL;
    uint32_t blen = 0;
    OptixResult r = optix_rpc_var(&req, sizeof(req),
                                  sizeof(struct nv_optix_bytes_resp),
                                  sizeof(struct nv_optix_bytes_resp) + sizeof(OptixDenoiserSizes),
                                  NULL, NULL, 0, &rbuf, &blen);
    if (r == OPTIX_SUCCESS && rbuf &&
        blen >= sizeof(struct nv_optix_bytes_resp) + sizeof(OptixDenoiserSizes)) {
        memcpy(returnSizes, rbuf + sizeof(struct nv_optix_bytes_resp), sizeof(OptixDenoiserSizes));
    }
    free(rbuf);
    return r;
}

static OptixResult host_optixDenoiserSetup(OptixDenoiser denoiser,
                                           OptixCUstream stream,
                                           unsigned int inputWidth,
                                           unsigned int inputHeight,
                                           OptixCUdeviceptr state,
                                           size_t stateSizeInBytes,
                                           OptixCUdeviceptr scratch,
                                           size_t scratchSizeInBytes) {
    if (!denoiser) return OPTIX_ERROR_INVALID_VALUE;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    struct nv_optix_denoiser_setup_req sr;
    memset(&sr, 0, sizeof(sr));
    init_req_hdr(&sr.hdr, NV_OPTIX_OP_DENOISER_SETUP, 0);
    sr.denoiser = (uint64_t)(uintptr_t)denoiser;
    sr.stream = (uint64_t)(uintptr_t)stream;
    sr.input_width = inputWidth;
    sr.input_height = inputHeight;
    sr.state = state;
    sr.state_size = stateSizeInBytes;
    sr.scratch = scratch;
    sr.scratch_size = scratchSizeInBytes;

    return optix_rpc_var(&sr, sizeof(sr),
                         sizeof(struct nv_optix_u64_resp),
                         sizeof(struct nv_optix_u64_resp),
                         NULL, NULL, 0, NULL, NULL);
}

static OptixResult host_optixDenoiserInvoke(OptixDenoiser denoiser,
                                            OptixCUstream stream,
                                            const OptixDenoiserParams *params,
                                            OptixCUdeviceptr denoiserState,
                                            size_t denoiserStateSizeInBytes,
                                            const OptixDenoiserGuideLayer *guideLayer,
                                            const OptixDenoiserLayer *layers,
                                            unsigned int numLayers,
                                            unsigned int inputOffsetX,
                                            unsigned int inputOffsetY,
                                            OptixCUdeviceptr scratch,
                                            size_t scratchSizeInBytes) {
    if (!denoiser || !params || !guideLayer || !layers || numLayers == 0 || numLayers > 256U)
        return OPTIX_ERROR_INVALID_VALUE;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    size_t layers_bytes = (size_t)numLayers * sizeof(OptixDenoiserLayer);
    size_t pkt_sz = sizeof(struct nv_optix_denoiser_invoke_req) + layers_bytes;
    uint8_t *pkt = (uint8_t *)malloc(pkt_sz);
    if (!pkt) return OPTIX_ERROR_HOST_OUT_OF_MEMORY;

    struct nv_optix_denoiser_invoke_req ir;
    memset(&ir, 0, sizeof(ir));
    init_req_hdr(&ir.hdr, NV_OPTIX_OP_DENOISER_INVOKE, 0);
    ir.denoiser = (uint64_t)(uintptr_t)denoiser;
    ir.stream = (uint64_t)(uintptr_t)stream;
    ir.has_params = 1U;
    ir.has_guide_layer = 1U;
    ir.params = *params;
    ir.guide_layer = *guideLayer;
    ir.denoiser_state = denoiserState;
    ir.denoiser_state_size = denoiserStateSizeInBytes;
    ir.num_layers = numLayers;
    ir.input_offset_x = inputOffsetX;
    ir.input_offset_y = inputOffsetY;
    ir.scratch = scratch;
    ir.scratch_size = scratchSizeInBytes;
    memcpy(pkt, &ir, sizeof(ir));
    memcpy(pkt + sizeof(ir), layers, layers_bytes);

    OptixResult r = optix_rpc_var(pkt, (uint32_t)pkt_sz,
                                  sizeof(struct nv_optix_u64_resp),
                                  sizeof(struct nv_optix_u64_resp),
                                  NULL, NULL, 0, NULL, NULL);
    free(pkt);
    return r;
}

static OptixResult do_denoiser_img_stat(uint32_t op,
                                        OptixDenoiser handle,
                                        OptixCUstream stream,
                                        const OptixImage2D *inputImage,
                                        OptixCUdeviceptr outputPtr,
                                        OptixCUdeviceptr scratch,
                                        size_t scratchSizeInBytes) {
    if (!handle || !inputImage || !outputPtr) return OPTIX_ERROR_INVALID_VALUE;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    struct nv_optix_denoiser_img_stat_req sr;
    memset(&sr, 0, sizeof(sr));
    init_req_hdr(&sr.hdr, op, 0);
    sr.denoiser = (uint64_t)(uintptr_t)handle;
    sr.stream = (uint64_t)(uintptr_t)stream;
    sr.has_input_image = 1U;
    sr.input_image = *inputImage;
    sr.output_ptr = outputPtr;
    sr.scratch = scratch;
    sr.scratch_size = scratchSizeInBytes;

    return optix_rpc_var(&sr, sizeof(sr),
                         sizeof(struct nv_optix_u64_resp),
                         sizeof(struct nv_optix_u64_resp),
                         NULL, NULL, 0, NULL, NULL);
}

static OptixResult host_optixDenoiserComputeIntensity(OptixDenoiser handle,
                                                      OptixCUstream stream,
                                                      const OptixImage2D *inputImage,
                                                      OptixCUdeviceptr outputIntensity,
                                                      OptixCUdeviceptr scratch,
                                                      size_t scratchSizeInBytes) {
    return do_denoiser_img_stat(NV_OPTIX_OP_DENOISER_COMPUTE_INTENS,
                                handle, stream, inputImage, outputIntensity,
                                scratch, scratchSizeInBytes);
}

static OptixResult host_optixDenoiserComputeAverageColor(OptixDenoiser handle,
                                                         OptixCUstream stream,
                                                         const OptixImage2D *inputImage,
                                                         OptixCUdeviceptr outputAverageColor,
                                                         OptixCUdeviceptr scratch,
                                                         size_t scratchSizeInBytes) {
    return do_denoiser_img_stat(NV_OPTIX_OP_DENOISER_COMPUTE_AVG_COL,
                                handle, stream, inputImage, outputAverageColor,
                                scratch, scratchSizeInBytes);
}

static OptixResult host_optixDenoiserCreateWithUserModel(OptixDeviceContext context,
                                                         const void *data,
                                                         size_t dataSizeInBytes,
                                                         OptixDenoiser *returnHandle) {
    if (!context) return OPTIX_ERROR_INVALID_DEVICE_CONTEXT;
    if (!data || dataSizeInBytes == 0 || !returnHandle) return OPTIX_ERROR_INVALID_VALUE;
    if (dataSizeInBytes > NV_CUDA_MAX_STAGE_BLOB_SIZE) return OPTIX_ERROR_HOST_OUT_OF_MEMORY;
    if (!ensure_bridge()) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    uint32_t op_flags = 0;
    uint64_t blob_id = 0;
    bool staged = (sizeof(struct nv_optix_denoiser_create_req) + dataSizeInBytes > NV_CUDA_STAGE_BLOB_CHUNK_MAX);
    if (staged) {
        if (g_stage_blob(data, dataSizeInBytes, &blob_id) != 0 || blob_id == 0)
            return OPTIX_ERROR_HOST_OUT_OF_MEMORY;
        op_flags |= 1U;
    }

    size_t pkt_sz = sizeof(struct nv_optix_denoiser_create_req) + (staged ? 0U : dataSizeInBytes);
    uint8_t *pkt = (uint8_t *)malloc(pkt_sz);
    if (!pkt) {
        if (blob_id) (void)g_free_blob(blob_id);
        return OPTIX_ERROR_HOST_OUT_OF_MEMORY;
    }

    struct nv_optix_denoiser_create_req dr;
    memset(&dr, 0, sizeof(dr));
    init_req_hdr(&dr.hdr, NV_OPTIX_OP_DENOISER_CREATE_USER_MDL, op_flags);
    dr.ctx = (uint64_t)(uintptr_t)context;
    dr.user_data_size = dataSizeInBytes;
    dr.staged_blob_id = blob_id;
    memcpy(pkt, &dr, sizeof(dr));
    if (!staged) memcpy(pkt + sizeof(dr), data, dataSizeInBytes);

    uint8_t *rbuf = NULL;
    uint32_t blen = 0;
    OptixResult r = optix_rpc_var(pkt, (uint32_t)pkt_sz,
                                  sizeof(struct nv_optix_u64_resp),
                                  sizeof(struct nv_optix_u64_resp),
                                  NULL, NULL, 0, &rbuf, &blen);
    free(pkt);
    if (!rbuf && blob_id) (void)g_free_blob(blob_id);
    if (rbuf) {
        if (r == OPTIX_SUCCESS && blen >= sizeof(struct nv_optix_u64_resp)) {
            struct nv_optix_u64_resp resp;
            memcpy(&resp, rbuf, sizeof(resp));
            *returnHandle = (OptixDenoiser)(uintptr_t)resp.r0;
        }
        free(rbuf);
    }
    return r;
}

/* ============================================================================
 * Complete 48-Slot ABI 87 Host Function Table & ABI Negotiation
 * ============================================================================ */
static const OptixFunctionTable g_host_optix_tbl_87 = {
    .optixGetErrorName                                 = optixGetErrorName,
    .optixGetErrorString                               = optixGetErrorString,
    .optixDeviceContextCreate                          = host_optixDeviceContextCreate,
    .optixDeviceContextDestroy                         = host_optixDeviceContextDestroy,
    .optixDeviceContextGetProperty                     = host_optixDeviceContextGetProperty,
    .optixDeviceContextSetLogCallback                  = host_optixDeviceContextSetLogCallback,
    .optixDeviceContextSetCacheEnabled                 = host_optixDeviceContextSetCacheEnabled,
    .optixDeviceContextSetCacheLocation                = host_optixDeviceContextSetCacheLocation,
    .optixDeviceContextSetCacheDatabaseSizes           = host_optixDeviceContextSetCacheDatabaseSizes,
    .optixDeviceContextGetCacheEnabled                 = host_optixDeviceContextGetCacheEnabled,
    .optixDeviceContextGetCacheLocation                = host_optixDeviceContextGetCacheLocation,
    .optixDeviceContextGetCacheDatabaseSizes           = host_optixDeviceContextGetCacheDatabaseSizes,
    .optixModuleCreate                                 = host_optixModuleCreate,
    .optixModuleCreateWithTasks                        = host_optixModuleCreateWithTasks,
    .optixModuleGetCompilationState                    = host_optixModuleGetCompilationState,
    .optixModuleDestroy                                = host_optixModuleDestroy,
    .optixBuiltinISModuleGet                           = host_optixBuiltinISModuleGet,
    .optixTaskExecute                                  = host_optixTaskExecute,
    .optixProgramGroupCreate                           = host_optixProgramGroupCreate,
    .optixProgramGroupDestroy                          = host_optixProgramGroupDestroy,
    .optixProgramGroupGetStackSize                     = host_optixProgramGroupGetStackSize,
    .optixPipelineCreate                               = host_optixPipelineCreate,
    .optixPipelineDestroy                              = host_optixPipelineDestroy,
    .optixPipelineSetStackSize                         = host_optixPipelineSetStackSize,
    .optixAccelComputeMemoryUsage                      = host_optixAccelComputeMemoryUsage,
    .optixAccelBuild                                   = host_optixAccelBuild,
    .optixAccelGetRelocationInfo                       = host_optixAccelGetRelocationInfo,
    .optixCheckRelocationCompatibility                 = host_optixCheckRelocationCompatibility,
    .optixAccelRelocate                                = host_optixAccelRelocate,
    .optixAccelCompact                                 = host_optixAccelCompact,
    .optixAccelEmitProperty                            = host_optixAccelEmitProperty,
    .optixConvertPointerToTraversableHandle            = host_optixConvertPointerToTraversableHandle,
    .optixOpacityMicromapArrayComputeMemoryUsage       = host_optixOpacityMicromapArrayComputeMemoryUsage,
    .optixOpacityMicromapArrayBuild                    = host_optixOpacityMicromapArrayBuild,
    .optixOpacityMicromapArrayGetRelocationInfo        = host_optixOpacityMicromapArrayGetRelocationInfo,
    .optixOpacityMicromapArrayRelocate                 = host_optixOpacityMicromapArrayRelocate,
    .optixDisplacementMicromapArrayComputeMemoryUsage  = host_optixDisplacementMicromapArrayComputeMemoryUsage,
    .optixDisplacementMicromapArrayBuild               = host_optixDisplacementMicromapArrayBuild,
    .optixSbtRecordPackHeader                          = host_optixSbtRecordPackHeader,
    .optixLaunch                                       = host_optixLaunch,
    .optixDenoiserCreate                               = host_optixDenoiserCreate,
    .optixDenoiserDestroy                              = host_optixDenoiserDestroy,
    .optixDenoiserComputeMemoryResources               = host_optixDenoiserComputeMemoryResources,
    .optixDenoiserSetup                                = host_optixDenoiserSetup,
    .optixDenoiserInvoke                               = host_optixDenoiserInvoke,
    .optixDenoiserComputeIntensity                     = host_optixDenoiserComputeIntensity,
    .optixDenoiserComputeAverageColor                  = host_optixDenoiserComputeAverageColor,
    .optixDenoiserCreateWithUserModel                  = host_optixDenoiserCreateWithUserModel,
};

static OptixResult optix_stub_not_supported(void) {
    return OPTIX_ERROR_NOT_SUPPORTED;
}

OPTIXAPI int nvgpuOptixGetGuestCapabilities(struct nvgpu_optix_guest_caps *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    pthread_mutex_lock(&g_optix_mtx);
    bool ok = resolve_bridge_locked();
    pfn_pro_query_caps fn = g_query_caps;
    pthread_mutex_unlock(&g_optix_mtx);
    if (!ok || !fn) return -2;

    struct nv_cu_pro_caps_resp resp;
    memset(&resp, 0, sizeof(resp));
    int cr = fn(0, 0, &resp);
    if (cr != 0) return -cr;

    out->guest_connected = 1U;
    out->optix_lib_present = (resp.flags & NV_PRO_CAP_OPTIX) ? 1U : 0U;
    out->rtcore_lib_present = (resp.flags & NV_PRO_CAP_RTCORE) ? 1U : 0U;
    out->uvm_dev_present = (resp.flags & NV_PRO_CAP_UVM_DEV) ? 1U : 0U;
    out->max_abi_version = resp.optix_max_abi;
    out->driver_version = resp.driver_version;
    memcpy(out->rtcore_soname, resp.rtcore_soname, sizeof(out->rtcore_soname));
    return 0;
}

OPTIXAPI OptixResult optixQueryFunctionTable(int abiId,
                                             unsigned int numOptions,
                                             void *optionKeys,
                                             const void **optionValues,
                                             void *functionTable,
                                             size_t sizeOfFunctionTable) {
    if (numOptions != 0 && (!optionKeys || !optionValues))
        return OPTIX_ERROR_INVALID_ENTRY_FUNCTION_OPTIONS;
    if (!functionTable || sizeOfFunctionTable == 0 || (sizeOfFunctionTable % sizeof(void *)) != 0)
        return OPTIX_ERROR_INVALID_VALUE;
    if (abiId <= 0)
        return OPTIX_ERROR_UNSUPPORTED_ABI_VERSION;
    if (abiId == NV_OPTIX_ABI_VERSION && sizeOfFunctionTable != sizeof(OptixFunctionTable))
        return OPTIX_ERROR_FUNCTION_TABLE_SIZE_MISMATCH;

    pthread_mutex_lock(&g_optix_mtx);
    bool ok = resolve_bridge_locked();
    pfn_pro_optix_probe probe = g_optix_probe;
    pthread_mutex_unlock(&g_optix_mtx);
    if (!ok || !probe) return OPTIX_ERROR_LIBRARY_NOT_FOUND;

    int guest_rc = OPTIX_ERROR_LIBRARY_NOT_FOUND;
    uint32_t flags = 0, max_abi = 0;
    int cr = probe(abiId, sizeOfFunctionTable, &guest_rc, &flags, &max_abi);
    if (cr != 0 && flags == 0) return OPTIX_ERROR_LIBRARY_NOT_FOUND;
    if ((flags & NV_PRO_CAP_OPTIX) == 0) return OPTIX_ERROR_LIBRARY_NOT_FOUND;
    if (guest_rc != OPTIX_SUCCESS) return (OptixResult)guest_rc;

    if (sizeOfFunctionTable == sizeof(OptixFunctionTable)) {
        memcpy(functionTable, &g_host_optix_tbl_87, sizeof(OptixFunctionTable));
        return OPTIX_SUCCESS;
    }

    /* Subset-compatible fallback for non-48-slot ABI tables accepted by guest libnvoptix */
    void **slots = (void **)functionTable;
    const void *const *src87 = (const void *const *)&g_host_optix_tbl_87;
    size_t nslots = sizeOfFunctionTable / sizeof(void *);
    for (size_t i = 0; i < nslots; i++) {
        slots[i] = (void *)&optix_stub_not_supported;
    }
    /* Slots 0..11 (Error + DeviceContext) are invariant across OptiX 7.0..9.0 ABIs */
    size_t common_prefix = nslots < 12U ? nslots : 12U;
    for (size_t i = 0; i < common_prefix; i++) {
        slots[i] = (void *)src87[i];
    }
    return OPTIX_SUCCESS;
}
