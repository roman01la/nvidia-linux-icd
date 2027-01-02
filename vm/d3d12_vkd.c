/*
 * d3d12_vkd.c — Native ARM64 Linux vkd3d-proton 3.2 server running inside the
 * Hypervisor.framework micro-VM directly on top of NVIDIA 620.85.02 ARM64 Vulkan ICD!
 *
 * - Native VK_EXT_descriptor_heap, DX Ultimate, DXR 1.2, SM 6.8, NVX_binary_import
 * - Zero-copy 1:1 DART CMA slabs for every HOST_VISIBLE allocation (ID3D12Resource::Map)
 * - Zero-IPC ID3D12Fence completion values via nvidia_vkd.c's shared sem_pool
 * - Streaming SPSC CMD_RING command-list execution (slots 0..6) + single-FIFO CTRL_RING (slot 8)
 */
#define _GNU_SOURCE
#define COBJMACROS
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <linux/futex.h>
#include <time.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define D3D12_PROFILE_SLOW_SUBMIT 0

#include <vkd3d.h>
#include <vkd3d_d3d12.h>
#include <vkd3d_device_vkd3d_ext.h>
#include <vkd3d_command_list_vkd3d_ext.h>
#include <vkd3d_command_queue_vkd3d_ext.h>

#include "d3d12_vkd.h"
extern const uint32_t *nv_vkd_wsi_pack422_spv(size_t *out_bytes);
#include "d3d12_vm_proto.h"
#include "d3d12_vm_ser.h"

/* ============================================================================
 * Lightweight per-5s D3D12 RPC / Ring / Present profiler
 * ============================================================================ */
static uint64_t g_d3d_rpc_cnt[256];
static uint64_t g_d3d_rpc_ticks[256];
static uint64_t g_d3d_ring_cnt[512];
static uint64_t g_d3d_pres_cnt = 0;
static uint64_t g_d3d_pres_wait_ticks = 0;
static int g_d3d_prof_en = -1;

extern bool nv_vkd_prof_enabled(void);

static inline bool d3d12_prof_enabled(void) {
   if (__builtin_expect(g_d3d_prof_en < 0, 0)) {
      const char *e = getenv("NV_D3D12_PROF");
      g_d3d_prof_en = (e && e[0] == '1') ? 1 : 0;
   }
   return g_d3d_prof_en != 0 || nv_vkd_prof_enabled();
}

/* ---- UPLOAD-heap (GART) tracker + Unified GDDR7 VRAM Shadower V6 (256B NEON + Copy Engine!) ---- */
#define D3D12_MAX_UP_TRACK  4096U
#define D3D12_MAX_SH_ACTIVE 1024U
#define D3D12_CL_SH_BUCKETS 2048U
#define D3D12_CL_MAX_DIRTY  32U
#define D3D12_CL_STK_SLOTS  256U
#define D3D12_CL_MAX_SLOTS  65536U
#define D3D12_CL_MAX_VBRNG  512U
#define D3D12_Q_SH_SLOTS    64U
#define D3D12_MAX_QUEUES    64U
#define D3D12_SH_MAX_BYTES  (256ULL << 20) /* 256 MiB max shadowed UPLOAD ring buffer */
#define D3D12_SH_EVER_BYTES (16ULL << 20)  /* <= 16 MiB buffers track persistent CreateCBV/CreateSRV slots via NEON 4K page hash! */

struct d3d12_up_rec {
   uint64_t handle;
   uint64_t dev_handle;
   uint64_t va_start;
   uint64_t va_end;
   uint64_t size;
   const uint8_t *cpu_ptr;
   /* Primary GDDR7 VRAM shadow (inline 4KB for pure DIRECT RootCBV; HW DMA COPY CE for shared/CCBV/VB) */
   ID3D12Resource *vram_res;
   uint64_t vram_va;
   /* Private COMPUTE-only RootCBV mirror (lazily allocated for <=16 MiB pure RootCBV buffers:
    * eliminates 18k/s unmerged copies & 1.2k/s extra CE submits in UE5/multi-queue RootCBV engines!) */
   ID3D12Resource *vram_res_comp;
   uint64_t vram_va_comp;
   uint32_t bind_hits;
   uint32_t n_slots;        /* ceil(size / 256) */
   uint32_t n_words;        /* ceil(n_slots / 64) */
   uint32_t n_sum;          /* ceil(n_words / 64) */
   uint32_t n_p4k;          /* ceil(size / 4096) */
   uint32_t n_p4w;          /* ceil(n_p4k / 64) */
   uint64_t *slot_hash;     /* n_slots * 2 x u64 (128-bit NEON hash per 256B slot) */
   uint64_t *valid_bits;    /* n_words x u64: 1 = 256B slot hash valid & in VRAM */
   uint64_t *page4k_hash;   /* n_p4k * 2 x u64 (128-bit NEON hash per 4KiB page) */
   uint64_t *valid4k_bits;  /* n_p4w x u64: 1 = 4KiB page hash valid & in VRAM */
   uint64_t *seen_bits;     /* n_words x u64: 1 = RootCBV slot already checked this frame (DIRECT/shared) */
   uint64_t *dirty_bits;    /* n_words x u64: shared 256B slots pending hash+copy */
   uint64_t *dirty_sum;     /* n_sum x u64: 2-level summary for O(dirty) scan */
   uint32_t  dirty_any;
   uint32_t  full_dirty_gen;/* dedups repeated whole-ring VB binds within same submit! */
   uint64_t *dirty_p4k_gfx; /* n_p4w x u64: inline 4KiB dirty pages for pure DIRECT RootCBV */
   uint32_t  dirty_p4k_gfx_any;
   uint64_t *page4k_hash_comp;
   uint64_t *valid4k_bits_comp;
   uint64_t *seen_bits_comp;
   uint64_t *dirty_p4k_comp;/* n_p4w x u64: inline 4KiB dirty pages for private COMPUTE RootCBV */
   uint32_t  dirty_p4k_comp_any;
   uint64_t *ever_bits;     /* n_words x u64 (<= 16 MiB): persistent CreateCBV/CreateSRV safety net */
   uint64_t  ever_scan_pres;/* last g_d3d_pres_cnt epoch that scanned ever_bits on >256 KiB buffers */
   uint32_t  ever_any;
   uint8_t   q_mask;        /* bit0=DIRECT, bit1=COMPUTE, bit2=CreateCBV/shared */
   uint64_t  owner_gfx_q;   /* single DIRECT queue allowed inline dirty_p4k_gfx on vram_res */
   uint64_t  last_copy_seq; /* last g_sh_copy_seq referencing this buffer */
   uint64_t  last_dh_sync_val; /* last unified g_dh_sync_val referencing this buffer */
   uint64_t  last_q_seq[D3D12_MAX_QUEUES]; /* exact per-queue seq referencing this buffer */
   uint64_t  vk_buf_h;      /* underlying concurrent VkBuffer handle (for >= 2 MiB buffers) */
   uint64_t  vram_vk_buf_h; /* underlying concurrent VRAM shadow VkBuffer handle */
   uint32_t  vk_pend_refs;  /* active references in g_sh_vk_pend[] preventing premature zombie reap */
   uint32_t  bypass_hash_left; /* remaining flushes bypassing 256B NEON hash on >=75%-dirty bump rings */
   uint32_t  last_probe_ep;
   uint8_t   high_dirty_streak;
   bool      bypass_full_words;
   bool      used_as_large_vbrng;
   bool      addrefd;
   bool      dead;
   bool      seen_touched;
   bool      seen_comp_touched;
   uint32_t  seen_min_w;
   uint32_t  seen_max_w;
   uint32_t  seen_comp_min_w;
   uint32_t  seen_comp_max_w;
   struct d3d12_up_rec *zombie_next;
   /* 5s telemetry */
   uint64_t hits_shader;
   uint64_t hits_copy;
   uint64_t copy_bytes;
   uint64_t min_off;
   uint64_t max_off;
};

struct d3d12_cl_dirty {
   struct d3d12_up_rec *rec;
   uint32_t n_slots;
   uint32_t cap_slots;
   uint32_t last_slot;
   bool     overflow;
   bool     use_comp_vram;
   uint32_t *slots;
   uint32_t stk_slots[D3D12_CL_STK_SLOTS];
};

struct d3d12_cl_vbrng {
   struct d3d12_up_rec *rec;
   uint32_t s0;
   uint32_t s1;
};

struct d3d12_cl_sh {
   uint64_t cl_handle;
   uint64_t cur_alloc;
   uint32_t q_idx; /* 0=DIRECT, 1=COMPUTE, 2=OTHER */
   uint32_t work_ops;
   uint32_t n_dirty;
   uint32_t n_vbrng;
   uint32_t cnt_draw, cnt_ind, cnt_disp, cnt_cubin, cnt_cbv, cnt_copy;
   bool     has_shader_or_ia;
   bool     is_open;
   ID3D12GraphicsCommandListExt1 *ext; /* cached QI for LaunchCubinShaderEx! */
   struct d3d12_up_rec   *last_rec;
   struct d3d12_cl_dirty *last_de;
   struct d3d12_cl_dirty  dirty[D3D12_CL_MAX_DIRTY];
   struct d3d12_cl_vbrng  vb_ranges[D3D12_CL_MAX_VBRNG];
   struct d3d12_cl_sh *next;
   struct d3d12_cl_sh *zombie_next;
};

struct d3d12_q_sh_slot {
   ID3D12CommandAllocator *alloc;
   ID3D12GraphicsCommandList *cl;
   uint64_t fence_val;
};

#define D3D12_Q_COAL_MAX   64U
#define D3D12_Q_COAL_BATCH 12U
#define D3D12_Q_SIG_MAX    32U

struct d3d12_q_pend_sig {
   uint64_t fence_handle;
   uint64_t value;
};

struct d3d12_q_sh {
   uint64_t q_handle;
   uint64_t dev_handle;
   uint32_t q_type;
   uint32_t q_idx;
   uint32_t q_slot;
   bool     has_unsignaled_exec;
   ID3D12Fence *fence;
   uint64_t seq;
   uint64_t seen_sh_seq;
   uint32_t next_slot;
   uint32_t pend_cnt;
   uint32_t pend_work;
   uint32_t pend_sig_cnt;
   uint64_t first_pend_tick;
   uint64_t pend_hs[D3D12_Q_COAL_MAX];
   struct d3d12_q_pend_sig pend_sigs[D3D12_Q_SIG_MAX];
   struct d3d12_q_sh_slot slots[D3D12_Q_SH_SLOTS];
};

static pthread_mutex_t g_qcoal_mtx = PTHREAD_MUTEX_INITIALIZER;
static uint32_t g_q_pend_total = 0;
static uint64_t g_q_coal_saved = 0;
static uint64_t g_q_submits_actual = 0;
static uint64_t g_q_wait_elided = 0;

/* Dedicated async Hardware DMA COPY shadow-copy queue (VkQFam[1], 0% SM usage!):
 * - Zero SM/Compute preemption (restores full RT/GI Async Compute speed!)
 * - Zero DIRECT <-> ASYNC_COMPUTE serialization or deadlocks (never waits on app fences!) */
static uint64_t g_sh_copy_dev = 0;
static ID3D12CommandQueue *g_sh_copy_q = NULL;
static ID3D12Fence *g_sh_copy_fence = NULL;
static uint64_t g_sh_copy_seq = 0;
static uint32_t g_sh_copy_next_slot = 0;
static uint32_t g_sh_submit_epoch = 1;
static struct d3d12_q_sh_slot g_sh_copy_slots[D3D12_Q_SH_SLOTS];

/* Async-created DEFAULT-heap / UPLOAD-heap resource table (bit-63 proxy handles -> guest ID3D12Resource*) */
static ID3D12Resource *g_async_res[D3D12_ASYNC_RES_SLOTS];

static inline ID3D12Resource *res_ptr(uint64_t h) {
   if (__builtin_expect((h & D3D12_ASYNC_RES_FLAG) != 0, 0))
      return __atomic_load_n(&g_async_res[(uint32_t)(h & D3D12_ASYNC_RES_MASK)], __ATOMIC_ACQUIRE);
   return (ID3D12Resource *)(uintptr_t)h;
}

/* Async-created PSO table + dynamic multi-core background compiler pool (up to 12 workers, default 8 on 10-vCPU VM) */
#define D3D12_PSO_MIN_WORKERS 4U
#define D3D12_PSO_MAX_WORKERS 12U
struct d3d12_async_pso_slot {
   ID3D12PipelineState *pso;
   uint8_t              state; /* 0=EMPTY, 1=PENDING, 2=READY */
   bool                 release_on_done;
};
struct d3d12_pso_job {
   struct d3d12_pso_job *next;
   uint32_t              slot;
   uint32_t              op;
   uint32_t              blen;
   uint8_t               body[];
};
static struct d3d12_async_pso_slot g_async_pso[D3D12_ASYNC_PSO_SLOTS];
static pthread_once_t              g_pso_pool_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t             g_pso_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t              g_pso_work_cv = PTHREAD_COND_INITIALIZER;
static pthread_cond_t              g_pso_done_cv = PTHREAD_COND_INITIALIZER;
static struct d3d12_pso_job       *g_pso_q_head = NULL;
static struct d3d12_pso_job       *g_pso_q_tail = NULL;
static bool                        g_pso_pool_ok = false;

static ID3D12PipelineState *pso_compile_job_body(uint32_t op, const uint8_t *body, uint32_t blen, bool reset_tls_ext) {
   if (blen < 16U) return NULL;
   uint32_t nv_slot, nv_space;
   uint64_t dev_h;
   memcpy(&nv_slot, body, 4U);
   memcpy(&nv_space, body + 4U, 4U);
   memcpy(&dev_h, body + 8U, 8U);
   if (!dev_h) return NULL;
   static __thread uint64_t t_pso_ext_dev = 0;
   static __thread uint32_t t_pso_nv_slot = 0xFFFFFFFFU;
   static __thread uint32_t t_pso_nv_space = 0U;
   if (dev_h != t_pso_ext_dev || nv_slot != t_pso_nv_slot || nv_space != t_pso_nv_space) {
      if (nv_slot != 0xFFFFFFFFU || t_pso_nv_slot != 0xFFFFFFFFU) {
         ID3D12DeviceExt5 *ext = NULL;
         if (SUCCEEDED(IUnknown_QueryInterface((IUnknown *)(uintptr_t)dev_h, &IID_ID3D12DeviceExt5, (void **)&ext)) && ext) {
            ID3D12DeviceExt5_SetNvShaderExtnSlotSpace(ext, nv_slot, nv_space, TRUE);
            ID3D12DeviceExt5_Release(ext);
         }
      }
      t_pso_ext_dev = dev_h;
      t_pso_nv_slot = nv_slot;
      t_pso_nv_space = nv_space;
   }
   ID3D12Device14 *dev = (ID3D12Device14 *)(uintptr_t)dev_h;
   ID3D12PipelineState *pso = NULL;
   if (op == D3D12_OP_CREATE_GFX_PSO_ASYNC) {
      struct d3d12_rbuf r; struct d3d12_arena ar;
      rbuf_init(&r, body + 16U, blen - 16U); arena_init(&ar);
      D3D12_GRAPHICS_PIPELINE_STATE_DESC desc;
      if (ser_unpack_gfx_pso_desc(&r, &ar, &desc)) {
         nv_vkd_pso_compile_begin(1U);
         HRESULT hr = ID3D12Device14_CreateGraphicsPipelineState(dev, &desc, &IID_ID3D12PipelineState, (void **)&pso);
         nv_vkd_pso_compile_end(1U);
         if (FAILED(hr)) fprintf(stderr, "[d3d12-vkd] WARN: CREATE_GFX_PSO_ASYNC hr=0x%08x\n", (unsigned)hr);
      }
      arena_free(&ar);
   } else if (op == D3D12_OP_CREATE_COMP_PSO_ASYNC) {
      struct d3d12_rbuf r;
      rbuf_init(&r, body + 16U, blen - 16U);
      D3D12_COMPUTE_PIPELINE_STATE_DESC desc;
      if (ser_unpack_comp_pso_desc(&r, &desc)) {
         nv_vkd_pso_compile_begin(1U);
         HRESULT hr = ID3D12Device14_CreateComputePipelineState(dev, &desc, &IID_ID3D12PipelineState, (void **)&pso);
         nv_vkd_pso_compile_end(1U);
         if (FAILED(hr)) fprintf(stderr, "[d3d12-vkd] WARN: CREATE_COMP_PSO_ASYNC hr=0x%08x\n", (unsigned)hr);
      }
   } else if (op == D3D12_OP_CREATE_PSO_STREAM_ASYNC) {
      struct d3d12_rbuf r; struct d3d12_arena ar;
      rbuf_init(&r, body + 16U, blen - 16U); arena_init(&ar);
      D3D12_PIPELINE_STATE_STREAM_DESC sd;
      if (ser_unpack_pso_stream(&r, &ar, &sd)) {
         nv_vkd_pso_compile_begin(1U);
         HRESULT hr = ID3D12Device14_CreatePipelineState(dev, &sd, &IID_ID3D12PipelineState, (void **)&pso);
         nv_vkd_pso_compile_end(1U);
         if (FAILED(hr)) fprintf(stderr, "[d3d12-vkd] WARN: CREATE_PSO_STREAM_ASYNC hr=0x%08x\n", (unsigned)hr);
      }
      arena_free(&ar);
   }
   if (__builtin_expect(reset_tls_ext && t_pso_nv_slot != 0xFFFFFFFFU, 0)) {
      ID3D12DeviceExt5 *ext = NULL;
      if (SUCCEEDED(IUnknown_QueryInterface((IUnknown *)(uintptr_t)dev_h, &IID_ID3D12DeviceExt5, (void **)&ext)) && ext) {
         ID3D12DeviceExt5_SetNvShaderExtnSlotSpace(ext, 0xFFFFFFFFU, 0U, TRUE);
         ID3D12DeviceExt5_Release(ext);
      }
      t_pso_nv_slot = 0xFFFFFFFFU;
      t_pso_nv_space = 0U;
   }
   return pso;
}

static void pso_finish_popped_job(struct d3d12_pso_job *jb, bool reset_tls_ext) {
   ID3D12PipelineState *pso = pso_compile_job_body(jb->op, jb->body, jb->blen, reset_tls_ext);
   uint32_t slot = jb->slot;
   free(jb);

   ID3D12PipelineState *to_rel = NULL;
   pthread_mutex_lock(&g_pso_mtx);
   if (g_async_pso[slot].release_on_done) {
      to_rel = pso;
      g_async_pso[slot].pso = NULL;
      g_async_pso[slot].release_on_done = false;
      __atomic_store_n(&g_async_pso[slot].state, 0U, __ATOMIC_RELEASE);
   } else {
      g_async_pso[slot].pso = pso;
      __atomic_store_n(&g_async_pso[slot].state, 2U, __ATOMIC_RELEASE);
   }
   pthread_cond_broadcast(&g_pso_done_cv);
   pthread_mutex_unlock(&g_pso_mtx);
   if (to_rel) IUnknown_Release((IUnknown *)to_rel);
}

static void *pso_worker_main(void *arg) {
   (void)arg;
   for (;;) {
      pthread_mutex_lock(&g_pso_mtx);
      while (!g_pso_q_head)
         pthread_cond_wait(&g_pso_work_cv, &g_pso_mtx);
      struct d3d12_pso_job *jb = g_pso_q_head;
      g_pso_q_head = jb->next;
      if (!g_pso_q_head) g_pso_q_tail = NULL;
      nv_vkd_pso_queue_add(-1);
      pthread_mutex_unlock(&g_pso_mtx);

      pso_finish_popped_job(jb, false);
   }
   return NULL;
}

static uint32_t pso_configured_workers(void) {
   const char *e = getenv("NV_D3D12_PSO_WORKERS");
   if (e && e[0] != '\0') {
      int v = atoi(e);
      if (v < 1) return 1U;
      if ((uint32_t)v > D3D12_PSO_MAX_WORKERS) return D3D12_PSO_MAX_WORKERS;
      return (uint32_t)v;
   }
   long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
   if (ncpu <= (long)(D3D12_PSO_MIN_WORKERS + 2U))
      return D3D12_PSO_MIN_WORKERS;
   uint32_t w = (uint32_t)(ncpu - 2L);
   if (w > D3D12_PSO_MAX_WORKERS) w = D3D12_PSO_MAX_WORKERS;
   return w;
}

static void pso_pool_init_once(void) {
   uint32_t want = pso_configured_workers();
   uint32_t started = 0;
   for (uint32_t i = 0; i < want; i++) {
      pthread_t th;
      if (pthread_create(&th, NULL, pso_worker_main, NULL) == 0) {
         pthread_detach(th);
         started++;
      }
   }
   g_pso_pool_ok = (started > 0);
   if (g_pso_pool_ok)
      fprintf(stderr, "[d3d12-vkd] Async PSO compiler pool: %u workers active\n", started);
}

static void pso_async_enqueue(uint32_t op, const uint8_t *pay, uint32_t plen) {
   if (plen < 24U) return;
   uint64_t ah;
   memcpy(&ah, pay, 8U);
   if (!D3D12_IS_ASYNC_PSO(ah)) return;
   uint32_t slot = (uint32_t)(ah & D3D12_ASYNC_PSO_MASK);
   uint32_t blen = plen - 8U;
   pthread_once(&g_pso_pool_once, pso_pool_init_once);

   if (g_pso_pool_ok) {
      struct d3d12_pso_job *jb = malloc(sizeof(*jb) + blen);
      if (jb) {
         jb->next = NULL;
         jb->slot = slot;
         jb->op = op;
         jb->blen = blen;
         memcpy(jb->body, pay + 8U, blen);

         ID3D12PipelineState *old_pso = NULL;
         pthread_mutex_lock(&g_pso_mtx);
         while (g_async_pso[slot].state == 1U)
            pthread_cond_wait(&g_pso_done_cv, &g_pso_mtx);
         old_pso = g_async_pso[slot].pso;
         g_async_pso[slot].pso = NULL;
         g_async_pso[slot].release_on_done = false;
         __atomic_store_n(&g_async_pso[slot].state, 1U, __ATOMIC_RELEASE);
         if (g_pso_q_tail) g_pso_q_tail->next = jb;
         else g_pso_q_head = jb;
         g_pso_q_tail = jb;
         nv_vkd_pso_queue_add(1);
         pthread_mutex_unlock(&g_pso_mtx);
         pthread_cond_signal(&g_pso_work_cv);
         if (old_pso) IUnknown_Release((IUnknown *)old_pso);
         return;
      }
   }

   /* Synchronous fallback if worker pool unavailable or OOM */
   ID3D12PipelineState *pso = pso_compile_job_body(op, pay + 8U, blen, true);
   ID3D12PipelineState *old_pso = NULL;
   pthread_mutex_lock(&g_pso_mtx);
   while (g_async_pso[slot].state == 1U)
      pthread_cond_wait(&g_pso_done_cv, &g_pso_mtx);
   old_pso = g_async_pso[slot].pso;
   g_async_pso[slot].pso = pso;
   g_async_pso[slot].release_on_done = false;
   __atomic_store_n(&g_async_pso[slot].state, 2U, __ATOMIC_RELEASE);
   pthread_cond_broadcast(&g_pso_done_cv);
   pthread_mutex_unlock(&g_pso_mtx);
   if (old_pso) IUnknown_Release((IUnknown *)old_pso);
}

static ID3D12PipelineState *pso_wait_slot(uint32_t slot) {
   pthread_mutex_lock(&g_pso_mtx);
   if (g_async_pso[slot].state == 1U && g_pso_q_head != NULL) {
      /* Priority work-steal: if the exact PSO needed by SetPipelineState/Reset is still
       * queued behind background PSOPrecompilePool jobs, unlink and compile it immediately
       * so UI/progress-bar frames never suffer head-of-line FIFO stalls! */
      struct d3d12_pso_job *prev = NULL;
      struct d3d12_pso_job *cur = g_pso_q_head;
      while (cur) {
         if (cur->slot == slot) {
            if (prev) prev->next = cur->next;
            else g_pso_q_head = cur->next;
            if (!cur->next) g_pso_q_tail = prev;
            cur->next = NULL;
            nv_vkd_pso_queue_add(-1);
            pthread_mutex_unlock(&g_pso_mtx);
            pso_finish_popped_job(cur, true);
            pthread_mutex_lock(&g_pso_mtx);
            break;
         }
         prev = cur;
         cur = cur->next;
      }
   }
   while (g_async_pso[slot].state == 1U)
      pthread_cond_wait(&g_pso_done_cv, &g_pso_mtx);
   ID3D12PipelineState *p = g_async_pso[slot].pso;
   pthread_mutex_unlock(&g_pso_mtx);
   return p;
}

static inline ID3D12PipelineState *pso_ptr(uint64_t h) {
   if (__builtin_expect(!D3D12_IS_ASYNC_PSO(h), 1))
      return (ID3D12PipelineState *)(uintptr_t)h;
   uint32_t slot = (uint32_t)(h & D3D12_ASYNC_PSO_MASK);
   if (__builtin_expect(__atomic_load_n(&g_async_pso[slot].state, __ATOMIC_ACQUIRE) == 2U, 1))
      return g_async_pso[slot].pso;
   return pso_wait_slot(slot);
}

static void pso_async_release(uint64_t h) {
   uint32_t slot = (uint32_t)(h & D3D12_ASYNC_PSO_MASK);
   ID3D12PipelineState *to_rel = NULL;
   pthread_mutex_lock(&g_pso_mtx);
   if (g_async_pso[slot].state == 1U) {
      g_async_pso[slot].release_on_done = true;
   } else {
      to_rel = g_async_pso[slot].pso;
      g_async_pso[slot].pso = NULL;
      g_async_pso[slot].release_on_done = false;
      __atomic_store_n(&g_async_pso[slot].state, 0U, __ATOMIC_RELEASE);
   }
   pthread_mutex_unlock(&g_pso_mtx);
   if (to_rel) IUnknown_Release((IUnknown *)to_rel);
}

/* Flat L1-resident sorted UPLOAD VA range table for O(1) VRAM reject + O(log N) lookup! */
struct d3d12_up_range {
   uint64_t lo;
   uint64_t hi;
   struct d3d12_up_rec *rec;
};

static pthread_rwlock_t g_up_rwl = PTHREAD_RWLOCK_INITIALIZER;
static uint32_t g_up_seq = 0; /* seqlock for lock-free sh_rewrite_* fast path (odd = write in progress) */
static struct d3d12_up_rec *g_up_tab[D3D12_MAX_UP_TRACK];
static struct d3d12_up_range g_up_rng[D3D12_MAX_UP_TRACK];
static uint64_t g_up_va_min = UINT64_MAX;
static uint64_t g_up_va_max = 0;
static uint64_t g_up_h_min = UINT64_MAX;
static uint64_t g_up_h_max = 0;
static uint64_t g_up_h_bloom = 0;
static uint32_t g_up_cnt = 0;
static uint64_t g_ts_best_direct_q = 0;
static uint32_t g_ts_best_direct_work = 0;

static inline uint64_t up_h_bloom_mask(uint64_t h) {
   uint32_t b0 = (uint32_t)((h ^ (h >> 19)) & 63ULL);
   uint32_t b1 = (uint32_t)(((h >> 7) ^ (h >> 29)) & 63ULL);
   return (1ULL << b0) | (1ULL << b1);
}

static void up_rebuild_h_bounds_locked(void) {
   uint64_t mn = UINT64_MAX, mx = 0, bl = 0;
   for (uint32_t i = 0; i < g_up_cnt; i++) {
      uint64_t h = g_up_tab[i]->handle;
      if (h < mn) mn = h;
      if (h > mx) mx = h;
      bl |= up_h_bloom_mask(h);
   }
   g_up_h_min = mn;
   g_up_h_max = mx;
   g_up_h_bloom = bl;
}

static inline struct d3d12_up_rec *up_find_res_fast(uint64_t handle, uint32_t *mru) {
   uint32_t n = g_up_cnt;
   if (__builtin_expect(n == 0 || handle < g_up_h_min || handle > g_up_h_max, 1))
      return NULL;
   uint64_t mask = up_h_bloom_mask(handle);
   if (__builtin_expect((g_up_h_bloom & mask) != mask, 1))
      return NULL;
   uint32_t m = *mru;
   if (m < n && g_up_tab[m]->handle == handle)
      return g_up_tab[m];
   for (uint32_t i = 0; i < n; i++) {
      if (g_up_tab[i]->handle == handle) {
         *mru = i;
         return g_up_tab[i];
      }
   }
   return NULL;
}

static void up_rng_insert_locked(struct d3d12_up_rec *r, uint32_t old_n) {
   uint32_t lo = 0, hi = old_n;
   while (lo < hi) {
      uint32_t mid = (lo + hi) >> 1;
      if (g_up_rng[mid].lo < r->va_start) lo = mid + 1U;
      else hi = mid;
   }
   if (lo < old_n)
      memmove(&g_up_rng[lo + 1U], &g_up_rng[lo], (size_t)(old_n - lo) * sizeof(g_up_rng[0]));
   g_up_rng[lo].lo = r->va_start;
   g_up_rng[lo].hi = r->va_end;
   g_up_rng[lo].rec = r;
   if (r->va_start < g_up_va_min) g_up_va_min = r->va_start;
   if (r->va_end > g_up_va_max) g_up_va_max = r->va_end;
}

static void up_rng_remove_locked(struct d3d12_up_rec *r, uint32_t new_n) {
   uint32_t old_n = new_n + 1U;
   uint32_t lo = 0, hi = old_n;
   while (lo < hi) {
      uint32_t mid = (lo + hi) >> 1;
      if (g_up_rng[mid].lo < r->va_start) lo = mid + 1U;
      else hi = mid;
   }
   uint32_t found = UINT32_MAX;
   for (uint32_t i = lo; i < old_n && g_up_rng[i].lo == r->va_start; i++) {
      if (g_up_rng[i].rec == r) { found = i; break; }
   }
   if (found == UINT32_MAX) {
      for (uint32_t i = 0; i < old_n; i++) {
         if (g_up_rng[i].rec == r) { found = i; break; }
      }
   }
   if (found != UINT32_MAX && found < new_n)
      memmove(&g_up_rng[found], &g_up_rng[found + 1U], (size_t)(new_n - found) * sizeof(g_up_rng[0]));
   if (new_n == 0) {
      g_up_va_min = UINT64_MAX;
      g_up_va_max = 0;
   } else {
      g_up_va_min = g_up_rng[0].lo;
      if (r->va_end >= g_up_va_max) {
         uint64_t mx = 0;
         for (uint32_t i = 0; i < new_n; i++) {
            if (g_up_rng[i].hi > mx) mx = g_up_rng[i].hi;
         }
         g_up_va_max = mx;
      }
   }
}

static inline struct d3d12_up_rec *up_find_va_fast(uint64_t va, uint32_t *mru) {
   uint32_t n = g_up_cnt;
   if (__builtin_expect(n == 0 || va < g_up_va_min || va >= g_up_va_max, 1)) return NULL;
   uint32_t m = *mru;
   if (m < n && va >= g_up_rng[m].lo && va < g_up_rng[m].hi) return g_up_rng[m].rec;
   uint32_t lo = 0, hi = n;
   while (lo < hi) {
      uint32_t mid = (lo + hi) >> 1;
      if (va < g_up_rng[mid].lo) hi = mid;
      else if (va >= g_up_rng[mid].hi) lo = mid + 1U;
      else { *mru = mid; return g_up_rng[mid].rec; }
   }
   return NULL;
}
static struct d3d12_up_rec *g_sh_active_tab[D3D12_MAX_SH_ACTIVE];
static uint32_t g_sh_active_cnt = 0;
static struct d3d12_up_rec *g_up_zombies = NULL;
static struct d3d12_cl_sh *g_cl_sh_zombies = NULL;
static struct d3d12_cl_sh *g_cl_sh_tab[D3D12_CL_SH_BUCKETS];
static uint64_t g_cl_sh_gen = 1;
static struct d3d12_q_sh *g_q_sh_tab[D3D12_MAX_QUEUES];
static uint32_t g_q_sh_cnt = 0;
static int g_shadow_cbv_en = -1;
static int g_shadow_ccbv_en = -1;
static int g_shadow_csrv_en = -1;
static int g_shadow_vb_en = -1;

static uint64_t g_gart_cbv = 0, g_gart_vb = 0, g_gart_ib = 0, g_gart_srv = 0;
static uint64_t g_gart_ind = 0, g_gart_ccbv = 0, g_gart_csrv = 0;
static uint64_t g_gart_copy_cnt = 0, g_gart_copy_bytes = 0;
static uint64_t g_gart_cbv_total = 0, g_gart_vb_total = 0, g_gart_ib_total = 0, g_gart_ind_total = 0;
static uint64_t g_gart_ccbv_total = 0, g_gart_csrv_total = 0, g_gart_srv_total = 0, g_gart_rtas_up = 0;
static uint64_t g_vk_mt_bytes[8] = {0};
static uint64_t g_sh_copy_ops = 0, g_sh_copy_bytes = 0, g_sh_alloc_cnt = 0, g_sh_submits = 0;
static uint64_t g_sh_pages_chk = 0, g_sh_pages_dirty = 0;
static uint64_t g_sh_ccbv_rew = 0, g_sh_csrv_rew = 0, g_sh_vb_rew = 0;

static inline bool shadow_cbv_enabled(void) {
   if (g_shadow_cbv_en < 0) {
      const char *e = getenv("NV_D3D12_SHADOW_CBV");
      g_shadow_cbv_en = (e && e[0] == '0') ? 0 : 1;
      const char *ec = getenv("NV_D3D12_SHADOW_CCBV");
      g_shadow_ccbv_en = (g_shadow_cbv_en && !(ec && ec[0] == '0')) ? 1 : 0;
      const char *es = getenv("NV_D3D12_SHADOW_CSRV");
      g_shadow_csrv_en = (g_shadow_cbv_en && !(es && es[0] == '0')) ? 1 : 0;
      const char *ev = getenv("NV_D3D12_SHADOW_VB");
      g_shadow_vb_en = (g_shadow_cbv_en && !(ev && ev[0] == '0')) ? 1 : 0;
      fprintf(stderr, "[d3d12-vkd] Unified GDDR7 VRAM Shadowing V6.6 (strict submit-time per-Q inline vs HW DMA COPY CE, rcbv=%d ccbv=%d csrv=%d vb=%d max=%lluMB): %s\n",
              g_shadow_cbv_en, g_shadow_ccbv_en, g_shadow_csrv_en, g_shadow_vb_en,
              (unsigned long long)(D3D12_SH_MAX_BYTES >> 20),
              g_shadow_cbv_en ? "ENABLED" : "DISABLED");
   }
   return g_shadow_cbv_en != 0;
}
static inline bool shadow_ccbv_enabled(void) {
   if (__builtin_expect(g_shadow_cbv_en < 0, 0)) shadow_cbv_enabled();
   return g_shadow_ccbv_en != 0;
}
static inline bool shadow_csrv_enabled(void) {
   if (__builtin_expect(g_shadow_cbv_en < 0, 0)) shadow_cbv_enabled();
   return g_shadow_csrv_en != 0;
}
static inline bool shadow_vb_enabled(void) {
   if (__builtin_expect(g_shadow_cbv_en < 0, 0)) shadow_cbv_enabled();
   return g_shadow_vb_en != 0;
}

static inline uint32_t sh_cl_bk(uint64_t h) {
   h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
   return (uint32_t)(h & (D3D12_CL_SH_BUCKETS - 1U));
}

/* ARM64 NEON 128-bit content hash (64 bytes/iter, zero multiplies -> ~40 ns / 4 KiB) */
static inline void sh_hash_bytes(const uint8_t *p, uint64_t len, uint64_t *out_h0, uint64_t *out_h1) {
#if defined(__aarch64__)
   uint64x2_t s0 = { 0x9e3779b97f4a7c15ULL ^ len, 0xbf58476d1ce4e5b9ULL };
   uint64x2_t s1 = { 0x94d049bb133111ebULL, 0x2545f4914f6cdd1dULL };
   uint64x2_t s2 = { 0xd1b54a32d192ed03ULL, 0x94d049bb133111ebULL };
   uint64x2_t s3 = { 0x369dea0f31a53f85ULL, 0xdb4f0b9175ae2165ULL };
   const uint8_t *cur = p;
   uint64_t n64 = len >> 6;
   for (uint64_t i = 0; i < n64; i++) {
      uint64x2_t v0 = vld1q_u64((const uint64_t *)(cur + 0));
      uint64x2_t v1 = vld1q_u64((const uint64_t *)(cur + 16));
      uint64x2_t v2 = vld1q_u64((const uint64_t *)(cur + 32));
      uint64x2_t v3 = vld1q_u64((const uint64_t *)(cur + 48));
      s0 = veorq_u64(vaddq_u64(s0, v0), vshlq_n_u64(v1, 7));
      s1 = vaddq_u64(veorq_u64(s1, v1), vshrq_n_u64(v2, 5));
      s2 = veorq_u64(vaddq_u64(s2, v2), vshlq_n_u64(v3, 11));
      s3 = vaddq_u64(veorq_u64(s3, v3), vshrq_n_u64(v0, 3));
      cur += 64;
   }
   uint64x2_t m0 = veorq_u64(vaddq_u64(s0, s2), vshrq_n_u64(s1, 13));
   uint64x2_t m1 = vaddq_u64(veorq_u64(s1, s3), vshlq_n_u64(s2, 17));
   uint64_t a = vgetq_lane_u64(m0, 0) ^ (vgetq_lane_u64(m1, 1) * 0x9e3779b185ebca87ULL);
   uint64_t b = vgetq_lane_u64(m0, 1) ^ (vgetq_lane_u64(m1, 0) * 0xc2b2ae3d27d4eb4fULL);
   uint64_t rem = len & 63ULL;
   if (rem) {
      const uint8_t *end = p + len;
      while (cur + 8 <= end) {
         uint64_t v; memcpy(&v, cur, 8);
         a = (a ^ v) * 0x9e3779b185ebca87ULL;
         cur += 8;
      }
      if (cur < end) {
         uint64_t v = 0; memcpy(&v, cur, (size_t)(end - cur));
         b = (b ^ v) * 0xc2b2ae3d27d4eb4fULL;
      }
   }
   *out_h0 = a ^ (a >> 33);
   *out_h1 = b ^ (b >> 33);
#else
   uint64_t a = 0x9e3779b97f4a7c15ULL ^ len, b = 0xbf58476d1ce4e5b9ULL;
   const uint64_t *q = (const uint64_t *)p;
   for (uint64_t i = 0; i < (len >> 3); i++) { a = (a ^ q[i]) * 0x9e3779b185ebca87ULL; b += q[i]; }
   *out_h0 = a; *out_h1 = b;
#endif
}

/* Unrolled 256-byte ARM64 NEON 128-bit hash (~5 ns / 256B slot!) */
static inline void sh_hash_256(const uint8_t *p, uint64_t len, uint64_t *out_h0, uint64_t *out_h1) {
#if defined(__aarch64__)
   if (__builtin_expect(len == 256ULL, 1)) {
      uint64x2_t s0 = { 0x9e3779b97f4a7c15ULL ^ 256ULL, 0xbf58476d1ce4e5b9ULL };
      uint64x2_t s1 = { 0x94d049bb133111ebULL, 0x2545f4914f6cdd1dULL };
      uint64x2_t s2 = { 0xd1b54a32d192ed03ULL, 0x94d049bb133111ebULL };
      uint64x2_t s3 = { 0x369dea0f31a53f85ULL, 0xdb4f0b9175ae2165ULL };
      for (int i = 0; i < 4; i++) {
         const uint8_t *cur = p + i * 64;
         uint64x2_t v0 = vld1q_u64((const uint64_t *)(cur + 0));
         uint64x2_t v1 = vld1q_u64((const uint64_t *)(cur + 16));
         uint64x2_t v2 = vld1q_u64((const uint64_t *)(cur + 32));
         uint64x2_t v3 = vld1q_u64((const uint64_t *)(cur + 48));
         s0 = veorq_u64(vaddq_u64(s0, v0), vshlq_n_u64(v1, 7));
         s1 = vaddq_u64(veorq_u64(s1, v1), vshrq_n_u64(v2, 5));
         s2 = veorq_u64(vaddq_u64(s2, v2), vshlq_n_u64(v3, 11));
         s3 = vaddq_u64(veorq_u64(s3, v3), vshrq_n_u64(v0, 3));
      }
      uint64x2_t m0 = veorq_u64(vaddq_u64(s0, s2), vshrq_n_u64(s1, 13));
      uint64x2_t m1 = vaddq_u64(veorq_u64(s1, s3), vshlq_n_u64(s2, 17));
      uint64_t a = vgetq_lane_u64(m0, 0) ^ (vgetq_lane_u64(m1, 1) * 0x9e3779b185ebca87ULL);
      uint64_t b = vgetq_lane_u64(m0, 1) ^ (vgetq_lane_u64(m1, 0) * 0xc2b2ae3d27d4eb4fULL);
      *out_h0 = a ^ (a >> 33);
      *out_h1 = b ^ (b >> 33);
      return;
   }
#endif
   sh_hash_bytes(p, len, out_h0, out_h1);
}

static bool ts_ensure_init(uint64_t dev_h, uint64_t q_h);
static void ts_on_present_locked(uint64_t dev_h, uint64_t q_h);
static void sh_flush_qs_locked(struct d3d12_q_sh *qs);
static HRESULT alloc_reset_wait_ready(ID3D12CommandAllocator *al);
static void rel_quar_on_present(void);
static uint64_t g_q_slot_used_mask = 0ULL;
static int g_ts_state = 0; /* 0=idle, 1=recording, 2=resolving */
static uint64_t g_ts_q_h = 0;

static void sh_on_present(uint64_t dev_h, uint64_t q_h) {
   const bool prof = __builtin_expect(d3d12_prof_enabled(), 0);
   uint64_t ts_q = q_h;
   if (prof) {
      pthread_mutex_lock(&g_qcoal_mtx);
      ts_q = (g_ts_state != 0 && g_ts_q_h) ? g_ts_q_h : (g_ts_best_direct_q ? g_ts_best_direct_q : q_h);
      for (uint32_t i = 0; i < g_q_sh_cnt; i++) {
         struct d3d12_q_sh *qs = g_q_sh_tab[i];
         if (qs && qs->q_handle == ts_q && (qs->pend_cnt > 0 || qs->pend_sig_cnt > 0)) {
            sh_flush_qs_locked(qs);
            break;
         }
      }
   }
   pthread_rwlock_wrlock(&g_up_rwl);
   for (uint32_t i = 0; i < g_sh_active_cnt; i++) {
      struct d3d12_up_rec *r = g_sh_active_tab[i];
      if (!r || !r->seen_touched) continue;
      r->seen_touched = false;
      if (r->seen_bits && r->n_words)
         memset(r->seen_bits, 0, (size_t)r->n_words * sizeof(uint64_t));
      if (r->seen_bits_comp && r->n_words)
         memset(r->seen_bits_comp, 0, (size_t)r->n_words * sizeof(uint64_t));
   }
   if (prof)
      ts_on_present_locked(dev_h, ts_q);
   pthread_rwlock_unlock(&g_up_rwl);
   if (prof)
      pthread_mutex_unlock(&g_qcoal_mtx);
   rel_quar_on_present();
}

static void sh_reg_queue(uint64_t dev_h, uint64_t q_h, uint32_t q_type) {
   if (!q_h) return;
   pthread_mutex_lock(&g_qcoal_mtx);
   pthread_rwlock_wrlock(&g_up_rwl);
   uint64_t free_slots = ~g_q_slot_used_mask;
   if (g_q_sh_cnt < D3D12_MAX_QUEUES && free_slots != 0ULL) {
      struct d3d12_q_sh *qs = calloc(1, sizeof(*qs));
      if (qs) {
         uint32_t qslot = (uint32_t)__builtin_ctzll(free_slots);
         g_q_slot_used_mask |= (1ULL << qslot);
         qs->q_handle = q_h;
         qs->dev_handle = dev_h;
         qs->q_type = q_type;
         qs->q_idx = (q_type == D3D12_COMMAND_LIST_TYPE_DIRECT) ? 0U :
                     (q_type == D3D12_COMMAND_LIST_TYPE_COMPUTE) ? 1U : 2U;
         qs->q_slot = qslot;
         g_q_sh_tab[g_q_sh_cnt++] = qs;
      }
   }
   pthread_rwlock_unlock(&g_up_rwl);
   pthread_mutex_unlock(&g_qcoal_mtx);
}

static void     cl_s15_cache_invalidate(uint64_t cl_h);

static void sh_reg_cl(uint64_t cl_h, uint32_t cl_type, uint64_t alloc_h) {
   if (!cl_h) return;
   uint32_t q_idx = (cl_type == D3D12_COMMAND_LIST_TYPE_DIRECT) ? 0U :
                    (cl_type == D3D12_COMMAND_LIST_TYPE_COMPUTE) ? 1U : 2U;
   struct d3d12_cl_sh *cs = calloc(1, sizeof(*cs));
   if (!cs) return;
   cs->cl_handle = cl_h;
   cs->cur_alloc = alloc_h ? alloc_h : cl_h;
   cs->q_idx = q_idx;
   cs->is_open = (alloc_h != 0ULL);
   pthread_rwlock_wrlock(&g_up_rwl);
   __atomic_fetch_add(&g_up_seq, 1U, __ATOMIC_RELEASE);
   __atomic_thread_fence(__ATOMIC_RELEASE);
   uint32_t bk = sh_cl_bk(cl_h);
   cs->next = g_cl_sh_tab[bk];
   g_cl_sh_tab[bk] = cs;
   __atomic_fetch_add(&g_up_seq, 1U, __ATOMIC_RELEASE);
   pthread_rwlock_unlock(&g_up_rwl);
}

static void sh_reset_cl(uint64_t cl_h) {
   if (!cl_h) return;
   pthread_rwlock_rdlock(&g_up_rwl);
   for (struct d3d12_cl_sh *cs = g_cl_sh_tab[sh_cl_bk(cl_h)]; cs; cs = cs->next) {
      if (cs->cl_handle == cl_h) {
         cs->n_dirty = 0;
         cs->n_vbrng = 0;
         cs->work_ops = 0;
         cs->has_shader_or_ia = false;
         cs->last_rec = NULL;
         cs->last_de = NULL;
         cs->cnt_draw = cs->cnt_ind = cs->cnt_disp = cs->cnt_cubin = cs->cnt_cbv = cs->cnt_copy = 0;
         break;
      }
   }
   pthread_rwlock_unlock(&g_up_rwl);
}

static inline struct d3d12_cl_sh *sh_cl_lookup_fast(uint64_t cl_h) {
   if (!cl_h) return NULL;
   static __thread uint64_t t_cl_h = 0, t_cl_gen = 0;
   static __thread struct d3d12_cl_sh *t_cs = NULL;
   uint64_t cgen = __atomic_load_n(&g_cl_sh_gen, __ATOMIC_ACQUIRE);
   if (__builtin_expect(cl_h == t_cl_h && cgen == t_cl_gen && t_cs != NULL, 1))
      return t_cs;
   uint32_t seq0 = __atomic_load_n(&g_up_seq, __ATOMIC_ACQUIRE);
   if (__builtin_expect(!(seq0 & 1U), 1)) {
      struct d3d12_cl_sh *cs = NULL;
      for (struct d3d12_cl_sh *p = g_cl_sh_tab[sh_cl_bk(cl_h)]; p; p = p->next) {
         if (p->cl_handle == cl_h) { cs = p; break; }
      }
      __atomic_thread_fence(__ATOMIC_ACQUIRE);
      if (__atomic_load_n(&g_up_seq, __ATOMIC_ACQUIRE) == seq0) {
         if (cs) { t_cl_h = cl_h; t_cl_gen = cgen; t_cs = cs; }
         return cs;
      }
   }
   struct d3d12_cl_sh *cs = NULL;
   pthread_rwlock_rdlock(&g_up_rwl);
   cgen = __atomic_load_n(&g_cl_sh_gen, __ATOMIC_ACQUIRE);
   for (struct d3d12_cl_sh *p = g_cl_sh_tab[sh_cl_bk(cl_h)]; p; p = p->next) {
      if (p->cl_handle == cl_h) { cs = p; break; }
   }
   pthread_rwlock_unlock(&g_up_rwl);
   if (cs) { t_cl_h = cl_h; t_cl_gen = cgen; t_cs = cs; }
   return cs;
}

static inline void ts_cl_bump_n(uint64_t cl_h, int kind, uint32_t n) {
   struct d3d12_cl_sh *cs = sh_cl_lookup_fast(cl_h);
   if (!cs) return;
   cs->work_ops += n;
   if (kind != 4) cs->has_shader_or_ia = true;
   if (__builtin_expect(g_ts_state != 1, 1)) return;
   if (kind == 0) __atomic_fetch_add(&cs->cnt_draw, n, __ATOMIC_RELAXED);
   else if (kind == 1) __atomic_fetch_add(&cs->cnt_ind, n, __ATOMIC_RELAXED);
   else if (kind == 2) __atomic_fetch_add(&cs->cnt_disp, n, __ATOMIC_RELAXED);
   else if (kind == 3) __atomic_fetch_add(&cs->cnt_cubin, n, __ATOMIC_RELAXED);
   else if (kind == 4) __atomic_fetch_add(&cs->cnt_copy, n, __ATOMIC_RELAXED);
}

static inline void ts_cl_bump(uint64_t cl_h, int kind) {
   ts_cl_bump_n(cl_h, kind, 1U);
}

static inline void sh_cl_mark_shader_work(uint64_t cl_h) {
   struct d3d12_cl_sh *cs = sh_cl_lookup_fast(cl_h);
   if (cs) cs->has_shader_or_ia = true;
}

/* ---- Periodic 1-frame GPU Hardware Timestamp Profiler (DIRECT queue) ---- */
#define TS_MAX_SUBS 120U
struct d3d12_ts_sub_info {
   uint32_t draw, ind, disp, cubin, cbv, copy;
   uint32_t sh_kb;
   uint32_t cl_cnt;
   uint64_t cpu_ns;
   uint64_t s15_ticks;
   uint8_t  had_qwait;
};
extern uint64_t nv_vkd_slot15_busy_ticks(void);
static uint32_t g_ts_pending_qwait = 0;
static inline uint64_t ts_now_ns(void) {
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
static uint64_t g_ts_next_pres = 250;
static uint64_t g_ts_start_pres = 0;
static ID3D12QueryHeap *g_ts_qh = NULL;
static ID3D12Resource *g_ts_rb = NULL;
static const uint64_t *g_ts_ptr = NULL;
static ID3D12CommandAllocator *g_ts_alloc = NULL;
static ID3D12GraphicsCommandList *g_ts_pre[TS_MAX_SUBS];
static ID3D12GraphicsCommandList *g_ts_post[TS_MAX_SUBS];
static ID3D12GraphicsCommandList *g_ts_res_cl = NULL;
static ID3D12Fence *g_ts_fence = NULL;
static uint64_t g_ts_fval = 0;
static uint32_t g_ts_nsub = 0;
static struct d3d12_ts_sub_info g_ts_info[TS_MAX_SUBS];

static bool ts_ensure_init(uint64_t dev_h, uint64_t q_h) {
   if (g_ts_qh && g_ts_q_h == q_h) return true;
   if (g_ts_qh && g_ts_q_h != q_h) {
      /* Drain all prior GPU work on the old queue before releasing VkQueryPool / VkCommandPool! */
      if (g_ts_fence && g_ts_q_h) {
         bool old_q_live = false;
         for (uint32_t i = 0; i < g_q_sh_cnt; i++) {
            if (g_q_sh_tab[i] && g_q_sh_tab[i]->q_handle == g_ts_q_h) { old_q_live = true; break; }
         }
         if (old_q_live) {
            g_ts_fval++;
            ID3D12CommandQueue_Signal((ID3D12CommandQueue *)(uintptr_t)g_ts_q_h, g_ts_fence, g_ts_fval);
         }
      }
      if (g_ts_fence && g_ts_fval > 0) {
         uint32_t sp = 0;
         while (ID3D12Fence_GetCompletedValue(g_ts_fence) < g_ts_fval && sp++ < 50000U) {
            if (dev_h && ID3D12Device14_GetDeviceRemovedReason((ID3D12Device14 *)(uintptr_t)dev_h) != S_OK)
               break;
            usleep(100);
         }
      }
      for (uint32_t i = 0; i < TS_MAX_SUBS; i++) {
         if (g_ts_pre[i]) { ID3D12GraphicsCommandList_Release(g_ts_pre[i]); g_ts_pre[i] = NULL; }
         if (g_ts_post[i]) { ID3D12GraphicsCommandList_Release(g_ts_post[i]); g_ts_post[i] = NULL; }
      }
      if (g_ts_res_cl) { ID3D12GraphicsCommandList_Release(g_ts_res_cl); g_ts_res_cl = NULL; }
      if (g_ts_alloc) { ID3D12CommandAllocator_Release(g_ts_alloc); g_ts_alloc = NULL; }
      if (g_ts_fence) { ID3D12Fence_Release(g_ts_fence); g_ts_fence = NULL; }
      if (g_ts_rb) { ID3D12Resource_Release(g_ts_rb); g_ts_rb = NULL; }
      if (g_ts_qh) { ID3D12QueryHeap_Release(g_ts_qh); g_ts_qh = NULL; }
      g_ts_ptr = NULL; g_ts_fval = 0; g_ts_state = 0; g_ts_nsub = 0; g_ts_q_h = 0;
   }
   ID3D12Device14 *dev = (ID3D12Device14 *)(uintptr_t)dev_h;
   D3D12_QUERY_HEAP_DESC qhd = { D3D12_QUERY_HEAP_TYPE_TIMESTAMP, TS_MAX_SUBS * 2U, 0 };
   if (FAILED(ID3D12Device14_CreateQueryHeap(dev, &qhd, &IID_ID3D12QueryHeap, (void **)&g_ts_qh))) return false;
   D3D12_HEAP_PROPERTIES hp; memset(&hp, 0, sizeof(hp)); hp.Type = D3D12_HEAP_TYPE_READBACK;
   D3D12_RESOURCE_DESC rd; memset(&rd, 0, sizeof(rd));
   rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; rd.Width = TS_MAX_SUBS * 2U * 8U;
   rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1; rd.SampleDesc.Count = 1;
   rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
   if (FAILED(ID3D12Device14_CreateCommittedResource(dev, &hp, D3D12_HEAP_FLAG_NONE, &rd,
         D3D12_RESOURCE_STATE_COPY_DEST, NULL, &IID_ID3D12Resource, (void **)&g_ts_rb))) return false;
   void *mp = NULL;
   if (FAILED(ID3D12Resource_Map(g_ts_rb, 0, NULL, &mp)) || !mp) return false;
   g_ts_ptr = (const uint64_t *)mp;
   if (FAILED(ID3D12Device14_CreateCommandAllocator(dev, D3D12_COMMAND_LIST_TYPE_DIRECT,
         &IID_ID3D12CommandAllocator, (void **)&g_ts_alloc))) return false;
   if (FAILED(ID3D12Device14_CreateFence(dev, 0, D3D12_FENCE_FLAG_NONE, &IID_ID3D12Fence, (void **)&g_ts_fence))) return false;
   if (FAILED(ID3D12Device14_CreateCommandList(dev, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, g_ts_alloc, NULL,
         &IID_ID3D12GraphicsCommandList, (void **)&g_ts_res_cl))) return false;
   ID3D12GraphicsCommandList_Close(g_ts_res_cl);
   for (uint32_t i = 0; i < TS_MAX_SUBS; i++) {
      ID3D12Device14_CreateCommandList(dev, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, g_ts_alloc, NULL,
         &IID_ID3D12GraphicsCommandList, (void **)&g_ts_pre[i]);
      if (g_ts_pre[i]) ID3D12GraphicsCommandList_Close(g_ts_pre[i]);
      ID3D12Device14_CreateCommandList(dev, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, g_ts_alloc, NULL,
         &IID_ID3D12GraphicsCommandList, (void **)&g_ts_post[i]);
      if (g_ts_post[i]) ID3D12GraphicsCommandList_Close(g_ts_post[i]);
   }
   g_ts_q_h = q_h;
   return true;
}

static void ts_on_present_locked(uint64_t dev_h, uint64_t q_h) {
   if (__builtin_expect(!d3d12_prof_enabled(), 1)) return;
   /* Never switch g_ts_q_h while timestamp queries / CLs are in flight! */
   if (g_ts_state == 0 && dev_h && q_h && g_ts_q_h != q_h) ts_ensure_init(dev_h, q_h);
   uint64_t pc = __atomic_load_n(&g_d3d_pres_cnt, __ATOMIC_RELAXED);
   if (g_ts_state == 2 && g_ts_fence && ID3D12Fence_GetCompletedValue(g_ts_fence) >= g_ts_fval) {
      UINT64 freq = 1000000000ULL;
      ID3D12CommandQueue_GetTimestampFrequency((ID3D12CommandQueue *)(uintptr_t)g_ts_q_h, &freq);
      double to_ms = freq ? (1000.0 / (double)freq) : 1e-6;
      uint32_t n = g_ts_nsub;
      if (n > 0) {
         double span_ms = (double)(g_ts_ptr[2 * n - 1] - g_ts_ptr[0]) * to_ms;
         double active_ms = 0, gap_ms = 0;
         double s_ind = 0, s_disp = 0, s_cub = 0, s_draw = 0, s_other = 0;
         double durs[TS_MAX_SUBS], gaps[TS_MAX_SUBS];
         for (uint32_t i = 0; i < n; i++) {
            uint64_t t0 = g_ts_ptr[2 * i], t1 = g_ts_ptr[2 * i + 1];
            double d = (t1 >= t0) ? (double)(t1 - t0) * to_ms : 0.0;
            double g = (i > 0 && t0 >= g_ts_ptr[2 * i - 1]) ? (double)(t0 - g_ts_ptr[2 * i - 1]) * to_ms : 0.0;
            durs[i] = d; gaps[i] = g;
            active_ms += d; gap_ms += g;
            struct d3d12_ts_sub_info *in = &g_ts_info[i];
            if (in->cubin > 0) s_cub += d;
            else if (in->ind > 0) s_ind += d;
            else if (in->disp > 0) s_disp += d;
            else if (in->draw > 0) s_draw += d;
            else s_other += d;
         }
         fprintf(stderr, "[d3d12-gpu-ts] n=%u span=%.2fms active=%.2fms gaps=%.2fms | ind=%.2fms disp=%.2fms cubin=%.2fms draw=%.2fms other=%.2fms\n",
                 n, span_ms, active_ms, gap_ms, s_ind, s_disp, s_cub, s_draw, s_other);
         bool used[TS_MAX_SUBS] = {0};
         fprintf(stderr, "[d3d12-gpu-ts] top10: ");
         for (int k = 0; k < 10 && k < (int)n; k++) {
            int bi = -1; double bv = -1.0;
            for (uint32_t i = 0; i < n; i++) if (!used[i] && durs[i] > bv) { bv = durs[i]; bi = (int)i; }
            if (bi < 0) break;
            used[bi] = true;
            struct d3d12_ts_sub_info *in = &g_ts_info[bi];
            fprintf(stderr, "#%d(%.2fms,g=%.2f,ind=%u,ds=%u,dr=%u,cu=%u,cb=%u,sh=%uK) ",
                    bi, durs[bi], gaps[bi], in->ind, in->disp, in->draw, in->cubin, in->cbv, in->sh_kb);
         }
         fprintf(stderr, "\n[d3d12-gpu-ts] top8_gaps: ");
         bool gused[TS_MAX_SUBS] = {0};
         for (int k = 0; k < 8 && k < (int)n; k++) {
            int bi = -1; double bv = -1.0;
            for (uint32_t i = 1; i < n; i++) if (!gused[i] && gaps[i] > bv) { bv = gaps[i]; bi = (int)i; }
            if (bi < 0) break;
            gused[bi] = true;
            struct d3d12_ts_sub_info *in = &g_ts_info[bi];
            double cgap = (bi > 0 && in->cpu_ns >= g_ts_info[bi - 1].cpu_ns)
               ? (double)(in->cpu_ns - g_ts_info[bi - 1].cpu_ns) * 1e-6 : 0.0;
            uint64_t cntfrq = 24000000ULL;
#if defined(__aarch64__)
            __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(cntfrq));
#endif
            double s15m = (bi > 0 && in->s15_ticks >= g_ts_info[bi - 1].s15_ticks && cntfrq)
               ? (double)(in->s15_ticks - g_ts_info[bi - 1].s15_ticks) * 1000.0 / (double)cntfrq : 0.0;
            fprintf(stderr, "#%d(g=%.2fms,cpu=%.2f,s15=%.2f,qw=%u,act=%.2f,ind=%u,ds=%u,sh=%uK) ",
                    bi, gaps[bi], cgap, s15m, (unsigned)in->had_qwait, durs[bi], in->ind, in->disp, in->sh_kb);
         }
         fprintf(stderr, "\n");
      }
      g_ts_state = 0;
      g_ts_nsub = 0;
      g_ts_next_pres = pc + 350;
   } else if (g_ts_state == 1 && g_ts_q_h && g_ts_nsub >= 1U) {
      ID3D12GraphicsCommandList_Reset(g_ts_res_cl, g_ts_alloc, NULL);
      ID3D12GraphicsCommandList_ResolveQueryData(g_ts_res_cl, g_ts_qh, D3D12_QUERY_TYPE_TIMESTAMP,
                                                 0, g_ts_nsub * 2U, g_ts_rb, 0);
      ID3D12GraphicsCommandList_Close(g_ts_res_cl);
      ID3D12CommandList *arr[1] = { (ID3D12CommandList *)g_ts_res_cl };
      ID3D12CommandQueue_ExecuteCommandLists((ID3D12CommandQueue *)(uintptr_t)g_ts_q_h, 1, arr);
      g_ts_fval++;
      ID3D12CommandQueue_Signal((ID3D12CommandQueue *)(uintptr_t)g_ts_q_h, g_ts_fence, g_ts_fval);
      g_ts_state = 2;
   } else if (g_ts_state == 1 && g_ts_nsub == 0U && pc >= g_ts_start_pres + 4ULL) {
      g_ts_state = 0;
      g_ts_next_pres = pc + 60ULL;
   } else if (g_ts_state == 0 && pc >= g_ts_next_pres && g_ts_alloc) {
      (void)alloc_reset_wait_ready(g_ts_alloc);
      g_ts_nsub = 0;
      g_ts_start_pres = pc;
      g_ts_state = 1;
   }
}

static void up_track_add(uint64_t dev_handle, uint64_t handle, uint64_t gpu_va, uint64_t size, const void *cpu_ptr) {
   if (!handle || !gpu_va || !size) return;
   struct d3d12_up_rec *r = calloc(1, sizeof(*r));
   if (!r) return;
   r->handle = handle;
   r->dev_handle = dev_handle;
   r->va_start = gpu_va;
   r->va_end = gpu_va + size;
   r->size = size;
   r->cpu_ptr = (const uint8_t *)cpu_ptr;
   r->min_off = UINT64_MAX;
   pthread_rwlock_wrlock(&g_up_rwl);
   __atomic_fetch_add(&g_up_seq, 1U, __ATOMIC_RELEASE);
   __atomic_thread_fence(__ATOMIC_RELEASE);
   if (g_up_cnt < D3D12_MAX_UP_TRACK) {
      uint32_t old_n = g_up_cnt;
      g_up_tab[g_up_cnt++] = r;
      up_rng_insert_locked(r, old_n);
      if (handle < g_up_h_min) g_up_h_min = handle;
      if (handle > g_up_h_max) g_up_h_max = handle;
      g_up_h_bloom |= up_h_bloom_mask(handle);
   } else {
      free(r);
   }
   __atomic_fetch_add(&g_up_seq, 1U, __ATOMIC_RELEASE);
   pthread_rwlock_unlock(&g_up_rwl);
}

static uint64_t dh_get_completed_sync_val(void);
static void dh_resolve_shadow_vk_bufs(uint64_t src_va, uint64_t dst_va, uint64_t sz,
                                      uint64_t *out_src_buf, uint64_t *out_dst_buf);

static void sh_reap_zombies_locked(void) {
   uint64_t done_copy = g_sh_copy_fence ? ID3D12Fence_GetCompletedValue(g_sh_copy_fence) : UINT64_MAX;
   uint64_t done_dh = dh_get_completed_sync_val();
   uint64_t done_q[D3D12_MAX_QUEUES];
   for (uint32_t s = 0; s < D3D12_MAX_QUEUES; s++) done_q[s] = UINT64_MAX;
   for (uint32_t i = 0; i < g_q_sh_cnt; i++) {
      struct d3d12_q_sh *qs = g_q_sh_tab[i];
      if (qs && qs->fence && qs->q_idx < 2U && qs->q_slot < D3D12_MAX_QUEUES) {
         if (g_up_zombies && qs->has_unsignaled_exec && qs->q_handle) {
            qs->seq++;
            qs->has_unsignaled_exec = false;
            ID3D12CommandQueue_Signal((ID3D12CommandQueue *)(uintptr_t)qs->q_handle, qs->fence, qs->seq);
         }
         done_q[qs->q_slot] = ID3D12Fence_GetCompletedValue(qs->fence);
      }
   }
   struct d3d12_up_rec **pp = &g_up_zombies;
   while (*pp) {
      struct d3d12_up_rec *r = *pp;
      bool q_done = true;
      for (uint32_t i = 0; i < g_q_sh_cnt; i++) {
         struct d3d12_q_sh *qs = g_q_sh_tab[i];
         if (qs && qs->q_slot < D3D12_MAX_QUEUES && r->last_q_seq[qs->q_slot] > done_q[qs->q_slot]) {
            q_done = false;
            break;
         }
      }
      if (q_done &&
          __atomic_load_n(&r->vk_pend_refs, __ATOMIC_ACQUIRE) == 0U &&
          r->last_copy_seq <= done_copy &&
          __atomic_load_n(&r->last_dh_sync_val, __ATOMIC_ACQUIRE) <= done_dh) {
         *pp = r->zombie_next;
         if (r->vram_res) ID3D12Resource_Release(r->vram_res);
         if (r->vram_res_comp) ID3D12Resource_Release(r->vram_res_comp);
         free(r->slot_hash);
         free(r->valid_bits);
         free(r->page4k_hash);
         free(r->valid4k_bits);
         free(r->seen_bits);
         free(r->dirty_bits);
         free(r->dirty_sum);
         free(r->dirty_p4k_gfx);
         free(r->page4k_hash_comp);
         free(r->valid4k_bits_comp);
         free(r->seen_bits_comp);
         free(r->dirty_p4k_comp);
         free(r->ever_bits);
         if (r->addrefd && r->handle) IUnknown_Release((IUnknown *)(uintptr_t)r->handle);
         free(r);
      } else {
         pp = &r->zombie_next;
      }
   }
   while (g_cl_sh_zombies) {
      struct d3d12_cl_sh *cz = g_cl_sh_zombies;
      g_cl_sh_zombies = cz->zombie_next;
      for (uint32_t di = 0; di < D3D12_CL_MAX_DIRTY; di++) {
         if (cz->dirty[di].slots && cz->dirty[di].slots != cz->dirty[di].stk_slots)
            free(cz->dirty[di].slots);
      }
      free(cz);
   }
}

static void up_track_del(uint64_t handle) {
   if (!handle) return;
   static uint32_t del_reap_ctr = 0;
   cl_s15_cache_invalidate(handle);
   pthread_mutex_lock(&g_qcoal_mtx);
   pthread_rwlock_wrlock(&g_up_rwl);
   __atomic_fetch_add(&g_up_seq, 1U, __ATOMIC_RELEASE);
   __atomic_thread_fence(__ATOMIC_RELEASE);
   for (uint32_t i = 0; i < g_up_cnt; i++) {
      if (g_up_tab[i]->handle == handle) {
         struct d3d12_up_rec *r = g_up_tab[i];
         g_up_tab[i] = g_up_tab[--g_up_cnt];
         up_rng_remove_locked(r, g_up_cnt);
         up_rebuild_h_bounds_locked();
         __atomic_store_n(&r->dead, true, __ATOMIC_RELEASE);
         for (uint32_t j = 0; j < g_sh_active_cnt; j++) {
            if (g_sh_active_tab[j] == r) {
               g_sh_active_tab[j] = g_sh_active_tab[--g_sh_active_cnt];
               break;
            }
         }
         /* Always defer free via zombie list so lock-free seqlock readers never touch freed mem
          * and recording CLs on sibling worker rings safely ignore r via r->dead! */
         r->zombie_next = g_up_zombies;
         g_up_zombies = r;
         break;
      }
   }
   uint32_t bk = sh_cl_bk(handle);
   for (struct d3d12_cl_sh **pp = &g_cl_sh_tab[bk]; *pp; pp = &(*pp)->next) {
      if ((*pp)->cl_handle == handle) {
         struct d3d12_cl_sh *cs = *pp;
         *pp = cs->next;
         __atomic_fetch_add(&g_cl_sh_gen, 1, __ATOMIC_RELEASE);
         if (cs->ext) {
            ID3D12GraphicsCommandListExt1_Release(cs->ext);
            cs->ext = NULL;
         }
         cs->zombie_next = g_cl_sh_zombies;
         g_cl_sh_zombies = cs;
         break;
      }
   }
   if (handle == g_ts_best_direct_q) { g_ts_best_direct_q = 0; g_ts_best_direct_work = 0; }
   for (uint32_t i = 0; i < g_q_sh_cnt; i++) {
      if (g_q_sh_tab[i]->q_handle == handle) {
         struct d3d12_q_sh *qs = g_q_sh_tab[i];
         g_q_sh_tab[i] = g_q_sh_tab[--g_q_sh_cnt];
         uint32_t qslot = qs->q_slot;
         if (qs->fence) {
            if (qs->has_unsignaled_exec && qs->q_handle) {
               qs->seq++;
               qs->has_unsignaled_exec = false;
               ID3D12CommandQueue_Signal((ID3D12CommandQueue *)(uintptr_t)qs->q_handle, qs->fence, qs->seq);
            }
            uint32_t sp = 0;
            while (ID3D12Fence_GetCompletedValue(qs->fence) < qs->seq && sp++ < 4000U) usleep(50);
         }
         if (qslot < D3D12_MAX_QUEUES) {
            for (uint32_t ui = 0; ui < g_up_cnt; ui++)
               if (g_up_tab[ui]) g_up_tab[ui]->last_q_seq[qslot] = 0ULL;
            for (struct d3d12_up_rec *zr = g_up_zombies; zr; zr = zr->zombie_next)
               zr->last_q_seq[qslot] = 0ULL;
            g_q_slot_used_mask &= ~(1ULL << qslot);
         }
         for (uint32_t s = 0; s < D3D12_Q_SH_SLOTS; s++) {
            if (qs->slots[s].cl) ID3D12GraphicsCommandList_Release(qs->slots[s].cl);
            if (qs->slots[s].alloc) ID3D12CommandAllocator_Release(qs->slots[s].alloc);
         }
         if (qs->fence) ID3D12Fence_Release(qs->fence);
         free(qs);
         break;
      }
   }
   if (g_up_zombies && (++del_reap_ctr & 31U) == 0U) sh_reap_zombies_locked();
   __atomic_fetch_add(&g_up_seq, 1U, __ATOMIC_RELEASE);
   pthread_rwlock_unlock(&g_up_rwl);
   pthread_mutex_unlock(&g_qcoal_mtx);
}

static inline void up_atomic_min_u64(uint64_t *dst, uint64_t v) {
   uint64_t cur = __atomic_load_n(dst, __ATOMIC_RELAXED);
   while (v < cur && !__atomic_compare_exchange_n(dst, &cur, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}

static inline void up_atomic_max_u64(uint64_t *dst, uint64_t v) {
   uint64_t cur = __atomic_load_n(dst, __ATOMIC_RELAXED);
   while (v > cur && !__atomic_compare_exchange_n(dst, &cur, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
}

static bool up_track_hit_va(uint64_t va, uint64_t len) {
   if (!va) return false;
   static __thread uint32_t mru = 0;
   struct d3d12_up_rec *r = NULL;
   uint32_t seq0 = __atomic_load_n(&g_up_seq, __ATOMIC_ACQUIRE);
   if (__builtin_expect(!(seq0 & 1U), 1)) {
      struct d3d12_up_rec *cand = up_find_va_fast(va, &mru);
      if (__atomic_load_n(&g_up_seq, __ATOMIC_ACQUIRE) == seq0) {
         if (!cand) return false;
         r = cand;
      }
   }
   if (!r) {
      pthread_rwlock_rdlock(&g_up_rwl);
      r = up_find_va_fast(va, &mru);
      pthread_rwlock_unlock(&g_up_rwl);
      if (!r) return false;
   }
   __atomic_fetch_add(&r->hits_shader, 1ULL, __ATOMIC_RELAXED);
   uint64_t off = va - r->va_start;
   uint64_t end = off + (len ? len : 256ULL);
   if (end > r->size) end = r->size;
   up_atomic_min_u64(&r->min_off, off);
   up_atomic_max_u64(&r->max_off, end);
   return true;
}

static bool up_track_hit_res(uint64_t handle, bool is_copy, uint64_t off, uint64_t len) {
   if (!handle) return false;
   static __thread uint32_t mru = 0;
   struct d3d12_up_rec *r = NULL;
   uint32_t seq0 = __atomic_load_n(&g_up_seq, __ATOMIC_ACQUIRE);
   if (__builtin_expect(!(seq0 & 1U), 1)) {
      struct d3d12_up_rec *cand = up_find_res_fast(handle, &mru);
      if (__atomic_load_n(&g_up_seq, __ATOMIC_ACQUIRE) == seq0) {
         if (!cand) return false;
         r = cand;
      }
   }
   if (!r) {
      pthread_rwlock_rdlock(&g_up_rwl);
      r = up_find_res_fast(handle, &mru);
      pthread_rwlock_unlock(&g_up_rwl);
      if (!r) return false;
   }
   if (is_copy) {
      __atomic_fetch_add(&r->hits_copy, 1ULL, __ATOMIC_RELAXED);
      __atomic_fetch_add(&r->copy_bytes, len, __ATOMIC_RELAXED);
   } else {
      __atomic_fetch_add(&r->hits_shader, 1ULL, __ATOMIC_RELAXED);
      uint64_t end = off + (len ? len : 64ULL);
      if (end > r->size) end = r->size;
      up_atomic_min_u64(&r->min_off, off);
      up_atomic_max_u64(&r->max_off, end);
   }
   return true;
}

static inline void sh_mark_dirty_slots(struct d3d12_up_rec *r, uint32_t s0, uint32_t s1, bool mark_ever) {
   if (!r || !r->dirty_bits || !r->dirty_sum || r->n_slots == 0) return;
   if (s0 >= r->n_slots) return;
   if (s1 >= r->n_slots) s1 = r->n_slots - 1U;
   uint32_t w0 = s0 >> 6;
   uint32_t w1 = s1 >> 6;
   for (uint32_t w = w0; w <= w1; w++) {
      uint32_t b0 = (w == w0) ? (s0 & 63U) : 0U;
      uint32_t b1 = (w == w1) ? (s1 & 63U) : 63U;
      uint64_t bm = ((~0ULL) >> (63U - (b1 - b0))) << b0;
      __atomic_fetch_or(&r->dirty_bits[w], bm, __ATOMIC_RELEASE);
      uint32_t sw = w >> 6;
      uint64_t sm = 1ULL << (w & 63U);
      if ((__atomic_load_n(&r->dirty_sum[sw], __ATOMIC_RELAXED) & sm) == 0)
         __atomic_fetch_or(&r->dirty_sum[sw], sm, __ATOMIC_RELEASE);
      if (mark_ever && r->ever_bits) {
         if ((r->ever_bits[w] & bm) != bm) {
            __atomic_fetch_or(&r->ever_bits[w], bm, __ATOMIC_RELEASE);
            __atomic_store_n(&r->ever_any, 1U, __ATOMIC_RELEASE);
         }
      }
   }
   if (!__atomic_load_n(&r->dirty_any, __ATOMIC_RELAXED))
      __atomic_store_n(&r->dirty_any, 1U, __ATOMIC_RELEASE);
}

static inline void sh_mark_p4k_range(uint64_t *dmask, uint32_t *dany, uint32_t n_p4k, uint64_t off, uint64_t len, uint64_t buf_sz) {
   if (!dmask || n_p4k == 0 || off >= buf_sz) return;
   uint64_t end = off + len;
   if (end > buf_sz) end = buf_sz;
   if (end <= off) return;
   uint32_t p0 = (uint32_t)(off >> 12);
   uint32_t p1 = (uint32_t)((end - 1ULL) >> 12);
   if (p1 >= n_p4k) p1 = n_p4k - 1U;
   uint32_t w0 = p0 >> 6, w1 = p1 >> 6;
   for (uint32_t w = w0; w <= w1; w++) {
      uint32_t b0 = (w == w0) ? (p0 & 63U) : 0U;
      uint32_t b1 = (w == w1) ? (p1 & 63U) : 63U;
      uint64_t bm = ((~0ULL) >> (63U - (b1 - b0))) << b0;
      __atomic_fetch_or(&dmask[w], bm, __ATOMIC_RELEASE);
   }
   if (!__atomic_load_n(dany, __ATOMIC_RELAXED))
      __atomic_store_n(dany, 1U, __ATOMIC_RELEASE);
}

static void sh_promote_to_shared_locked(struct d3d12_up_rec *r) {
   if (!r) return;
   if (r->dirty_p4k_gfx && __atomic_exchange_n(&r->dirty_p4k_gfx_any, 0U, __ATOMIC_ACQ_REL)) {
      for (uint32_t w = 0; w < r->n_p4w; w++) {
         uint64_t bits = __atomic_exchange_n(&r->dirty_p4k_gfx[w], 0ULL, __ATOMIC_ACQ_REL);
         while (bits) {
            uint32_t tz = (uint32_t)__builtin_ctzll(bits);
            bits &= bits - 1ULL;
            uint32_t p4 = (w << 6) + tz;
            if (p4 < r->n_p4k) sh_mark_dirty_slots(r, p4 << 4, (p4 << 4) + 15U, false);
         }
      }
   }
   if (r->valid4k_bits && r->n_p4w)
      memset(r->valid4k_bits, 0, (size_t)r->n_p4w * sizeof(uint64_t));
}

static bool sh_ensure_vram_locked(struct d3d12_up_rec *r) {
   if (r->vram_res) return true;
   if (!r->dev_handle || !r->cpu_ptr || r->size == 0 || r->size > D3D12_SH_MAX_BYTES) return false;
   bool already_active = (r->vram_res_comp != NULL);
   if (!already_active && g_sh_active_cnt >= D3D12_MAX_SH_ACTIVE) return false;
   /* Avoid allocating VRAM shadows for short-lived ephemeral staging buffers! */
   if (!already_active && r->size < (1ULL << 20) && ++r->bind_hits < 16U) return false;
   uint32_t ns = (uint32_t)((r->size + 255ULL) >> 8);
   if (ns == 0) ns = 1U;
   uint32_t nw = (ns + 63U) >> 6;
   uint32_t nsum = (nw + 63U) >> 6;
   uint32_t np4 = (uint32_t)((r->size + 4095ULL) >> 12);
   if (np4 == 0) np4 = 1U;
   uint32_t np4w = (np4 + 63U) >> 6;

   D3D12_HEAP_PROPERTIES hp;
   memset(&hp, 0, sizeof(hp));
   hp.Type = D3D12_HEAP_TYPE_DEFAULT;
   D3D12_RESOURCE_DESC rd;
   memset(&rd, 0, sizeof(rd));
   rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
   rd.Width = r->size;
   rd.Height = 1;
   rd.DepthOrArraySize = 1;
   rd.MipLevels = 1;
   rd.Format = DXGI_FORMAT_UNKNOWN;
   rd.SampleDesc.Count = 1;
   rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
   rd.Flags = D3D12_RESOURCE_FLAG_NONE;
   ID3D12Resource *vres = NULL;
   HRESULT hr = ID3D12Device14_CreateCommittedResource(
      (ID3D12Device14 *)(uintptr_t)r->dev_handle, &hp, D3D12_HEAP_FLAG_NONE, &rd,
      D3D12_RESOURCE_STATE_COMMON, NULL,
      &IID_ID3D12Resource, (void **)&vres);
   if (FAILED(hr) || !vres) return false;
   uint64_t vva = ID3D12Resource_GetGPUVirtualAddress(vres);
   if (!vva) { ID3D12Resource_Release(vres); return false; }
   if (r->size >= (2ULL << 20))
      dh_resolve_shadow_vk_bufs(r->va_start, vva, r->size, &r->vk_buf_h, &r->vram_vk_buf_h);

   uint64_t *shash = calloc((size_t)ns * 2U, sizeof(uint64_t));
   uint64_t *vbits = calloc(nw, sizeof(uint64_t));
   uint64_t *p4h   = calloc((size_t)np4 * 2U, sizeof(uint64_t));
   uint64_t *v4b   = calloc(np4w, sizeof(uint64_t));
   uint64_t *sbits = calloc(nw, sizeof(uint64_t));
   uint64_t *dbits = calloc(nw, sizeof(uint64_t));
   uint64_t *dsum  = calloc(nsum, sizeof(uint64_t));
   uint64_t *dp4g  = calloc(np4w, sizeof(uint64_t));
   uint64_t *ebits = (r->size <= D3D12_SH_EVER_BYTES) ? calloc(nw, sizeof(uint64_t)) : NULL;
   if (!shash || !vbits || !p4h || !v4b || !sbits || !dbits || !dsum || !dp4g ||
       (r->size <= D3D12_SH_EVER_BYTES && !ebits)) {
      free(shash); free(vbits); free(p4h); free(v4b); free(sbits); free(dbits); free(dsum); free(dp4g); free(ebits);
      ID3D12Resource_Release(vres);
      return false;
   }
   __atomic_fetch_add(&g_up_seq, 1U, __ATOMIC_ACQ_REL);
   __atomic_thread_fence(__ATOMIC_RELEASE);
   r->vram_res = vres;
   r->vram_va = vva;
   r->n_slots = ns;
   r->n_words = nw;
   r->n_sum = nsum;
   r->n_p4k = np4;
   r->n_p4w = np4w;
   r->slot_hash = shash;
   r->valid_bits = vbits;
   r->page4k_hash = p4h;
   r->valid4k_bits = v4b;
   r->seen_bits = sbits;
   r->dirty_bits = dbits;
   r->dirty_sum = dsum;
   r->dirty_p4k_gfx = dp4g;
   r->ever_bits = ebits;
   r->ever_scan_pres = UINT64_MAX;
   if (!r->addrefd) {
      IUnknown_AddRef((IUnknown *)(uintptr_t)r->handle);
      r->addrefd = true;
   }
   if (!already_active) g_sh_active_tab[g_sh_active_cnt++] = r;
   __atomic_thread_fence(__ATOMIC_RELEASE);
   __atomic_fetch_add(&g_up_seq, 1U, __ATOMIC_RELEASE);
   __atomic_fetch_add(&g_sh_alloc_cnt, 1, __ATOMIC_RELAXED);
   return true;
}

static bool sh_ensure_comp_vram_locked(struct d3d12_up_rec *r) {
   if (r->vram_res_comp) return true;
   if (!r->dev_handle || !r->cpu_ptr || r->size == 0 || r->size > (16ULL << 20)) return false;
   bool already_active = (r->vram_res != NULL);
   if (!already_active && g_sh_active_cnt >= D3D12_MAX_SH_ACTIVE) return false;
   if (!already_active && r->size < (1ULL << 20) && ++r->bind_hits < 16U) return false;
   uint32_t ns = (uint32_t)((r->size + 255ULL) >> 8);
   if (ns == 0) ns = 1U;
   uint32_t nw = (ns + 63U) >> 6;
   uint32_t np4 = (uint32_t)((r->size + 4095ULL) >> 12);
   if (np4 == 0) np4 = 1U;
   uint32_t np4w = (np4 + 63U) >> 6;

   D3D12_HEAP_PROPERTIES hp;
   memset(&hp, 0, sizeof(hp));
   hp.Type = D3D12_HEAP_TYPE_DEFAULT;
   D3D12_RESOURCE_DESC rd;
   memset(&rd, 0, sizeof(rd));
   rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
   rd.Width = r->size;
   rd.Height = 1;
   rd.DepthOrArraySize = 1;
   rd.MipLevels = 1;
   rd.Format = DXGI_FORMAT_UNKNOWN;
   rd.SampleDesc.Count = 1;
   rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
   rd.Flags = D3D12_RESOURCE_FLAG_NONE;
   ID3D12Resource *vres = NULL;
   HRESULT hr = ID3D12Device14_CreateCommittedResource(
      (ID3D12Device14 *)(uintptr_t)r->dev_handle, &hp, D3D12_HEAP_FLAG_NONE, &rd,
      D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, NULL,
      &IID_ID3D12Resource, (void **)&vres);
   if (FAILED(hr) || !vres) return false;
   uint64_t vva = ID3D12Resource_GetGPUVirtualAddress(vres);
   if (!vva) { ID3D12Resource_Release(vres); return false; }

   uint64_t *p4h = calloc((size_t)np4 * 2U, sizeof(uint64_t));
   uint64_t *v4b = calloc(np4w, sizeof(uint64_t));
   uint64_t *sb  = calloc(nw, sizeof(uint64_t));
   uint64_t *dp4 = calloc(np4w, sizeof(uint64_t));
   if (!p4h || !v4b || !sb || !dp4) {
      free(p4h); free(v4b); free(sb); free(dp4);
      ID3D12Resource_Release(vres);
      return false;
   }
   __atomic_fetch_add(&g_up_seq, 1U, __ATOMIC_ACQ_REL);
   __atomic_thread_fence(__ATOMIC_RELEASE);
   r->vram_res_comp = vres;
   r->vram_va_comp = vva;
   if (!r->n_slots) r->n_slots = ns;
   if (!r->n_words) r->n_words = nw;
   if (!r->n_p4k) r->n_p4k = np4;
   if (!r->n_p4w) r->n_p4w = np4w;
   r->page4k_hash_comp = p4h;
   r->valid4k_bits_comp = v4b;
   r->seen_bits_comp = sb;
   r->dirty_p4k_comp = dp4;
   if (!r->addrefd) {
      IUnknown_AddRef((IUnknown *)(uintptr_t)r->handle);
      r->addrefd = true;
   }
   if (!already_active) g_sh_active_tab[g_sh_active_cnt++] = r;
   __atomic_thread_fence(__ATOMIC_RELEASE);
   __atomic_fetch_add(&g_up_seq, 1U, __ATOMIC_RELEASE);
   __atomic_fetch_add(&g_sh_alloc_cnt, 1, __ATOMIC_RELAXED);
   return true;
}

static uint64_t sh_inline_ce_limit_bytes(void) {
   static int cached = -1;
   static uint64_t limit_b = 65536ULL;
   if (cached < 0) {
      const char *e = getenv("NV_D3D12_SH_INLINE_KB");
      if (e && e[0] != '\0') {
         int kb = atoi(e);
         limit_b = (kb > 0) ? ((uint64_t)kb << 10) : 0ULL;
      }
      cached = 1;
   }
   return limit_b;
}

static bool sh_ensure_copy_q_locked(uint64_t dev_h) {
   if (g_sh_copy_q && g_sh_copy_fence && g_sh_copy_dev == dev_h) return true;
   if (g_sh_copy_q) {
      if (g_sh_copy_fence && g_sh_copy_seq > 0) {
         uint32_t sp = 0;
         while (ID3D12Fence_GetCompletedValue(g_sh_copy_fence) < g_sh_copy_seq && sp++ < 5000U) usleep(100);
      }
      for (uint32_t s = 0; s < D3D12_Q_SH_SLOTS; s++) {
         if (g_sh_copy_slots[s].cl) { ID3D12GraphicsCommandList_Release(g_sh_copy_slots[s].cl); g_sh_copy_slots[s].cl = NULL; }
         if (g_sh_copy_slots[s].alloc) { ID3D12CommandAllocator_Release(g_sh_copy_slots[s].alloc); g_sh_copy_slots[s].alloc = NULL; }
         g_sh_copy_slots[s].fence_val = 0;
      }
      if (g_sh_copy_fence) { ID3D12Fence_Release(g_sh_copy_fence); g_sh_copy_fence = NULL; }
      ID3D12CommandQueue_Release(g_sh_copy_q);
      g_sh_copy_q = NULL;
      g_sh_copy_dev = 0;
      g_sh_copy_seq = 0;
      g_sh_copy_next_slot = 0;
      for (uint32_t i = 0; i < g_q_sh_cnt; i++) g_q_sh_tab[i]->seen_sh_seq = 0;
   }
   if (!dev_h) return false;
   ID3D12Device14 *dev = (ID3D12Device14 *)(uintptr_t)dev_h;
   /* Dedicated Hardware DMA Copy Engine (VkQFam[1], 0% SM usage — zero RT/GI Compute contention!) */
   D3D12_COMMAND_QUEUE_DESC cqd = { D3D12_COMMAND_LIST_TYPE_COPY, 0, D3D12_COMMAND_QUEUE_FLAG_NONE, 0 };
   if (FAILED(ID3D12Device14_CreateCommandQueue(dev, &cqd, &IID_ID3D12CommandQueue, (void **)&g_sh_copy_q)) || !g_sh_copy_q)
      return false;
   if (FAILED(ID3D12Device14_CreateFence(dev, 0, D3D12_FENCE_FLAG_NONE, &IID_ID3D12Fence, (void **)&g_sh_copy_fence)) || !g_sh_copy_fence) {
      ID3D12CommandQueue_Release(g_sh_copy_q); g_sh_copy_q = NULL;
      return false;
   }
   g_sh_copy_dev = dev_h;
   g_sh_copy_seq = 0;
   g_sh_copy_next_slot = 0;
   return true;
}

/* Rewrite CreateConstantBufferView VA from UPLOAD GART -> GDDR7 VRAM shadow! */
static uint64_t sh_rewrite_ccbv(uint64_t va, uint64_t sz) {
   if (!va || !shadow_ccbv_enabled()) return va;
   static __thread uint32_t mru = 0;

   uint32_t seq0 = __atomic_load_n(&g_up_seq, __ATOMIC_ACQUIRE);
   if (__builtin_expect(!(seq0 & 1U), 1)) {
      struct d3d12_up_rec *r = up_find_va_fast(va, &mru);
      __atomic_thread_fence(__ATOMIC_ACQUIRE);
      if (!r) {
         if (__atomic_load_n(&g_up_seq, __ATOMIC_ACQUIRE) == seq0) return va;
      } else if (r->vram_res && r->vram_va && r->dirty_bits && (r->q_mask & 4U)) {
         uint64_t off = va - r->va_start;
         if (__builtin_expect((off & 255ULL) == 0ULL && va >= r->va_start && va < r->va_end &&
                              __atomic_load_n(&g_up_seq, __ATOMIC_ACQUIRE) == seq0, 1)) {
            uint64_t end = off + (sz ? sz : 256ULL);
            if (end > r->size) end = r->size;
            uint32_t s0 = (uint32_t)(off >> 8);
            uint32_t s1 = (uint32_t)((end - 1ULL) >> 8);
            sh_mark_dirty_slots(r, s0, s1, true);
            __atomic_fetch_add(&g_sh_ccbv_rew, 1, __ATOMIC_RELAXED);
            return r->vram_va + off;
         }
      }
   }

   /* Slow path: lazy GDDR7 shadow creation, shared promotion, or concurrent table update */
   pthread_rwlock_wrlock(&g_up_rwl);
   struct d3d12_up_rec *r = up_find_va_fast(va, &mru);
   if (!r || !r->cpu_ptr || r->size > D3D12_SH_MAX_BYTES) {
      pthread_rwlock_unlock(&g_up_rwl);
      return va;
   }
   uint64_t off = va - r->va_start;
   if ((off & 255ULL) != 0ULL || !sh_ensure_vram_locked(r)) {
      pthread_rwlock_unlock(&g_up_rwl);
      return va;
   }
   uint8_t old_qm = r->q_mask;
   r->q_mask |= 4U;
   if (!(old_qm & 4U)) sh_promote_to_shared_locked(r);
   uint64_t end = off + (sz ? sz : 256ULL);
   if (end > r->size) end = r->size;
   uint32_t s0 = (uint32_t)(off >> 8);
   uint32_t s1 = (uint32_t)((end - 1ULL) >> 8);
   sh_mark_dirty_slots(r, s0, s1, true);
   uint64_t out_va = r->vram_va + off;
   pthread_rwlock_unlock(&g_up_rwl);
   __atomic_fetch_add(&g_sh_ccbv_rew, 1, __ATOMIC_RELAXED);
   return out_va;
}

static inline uint32_t dxgi_srv_format_bytes(DXGI_FORMAT fmt) {
   switch (fmt) {
   case DXGI_FORMAT_R32G32B32A32_TYPELESS:
   case DXGI_FORMAT_R32G32B32A32_FLOAT:
   case DXGI_FORMAT_R32G32B32A32_UINT:
   case DXGI_FORMAT_R32G32B32A32_SINT:
      return 16U;
   case DXGI_FORMAT_R32G32B32_TYPELESS:
   case DXGI_FORMAT_R32G32B32_FLOAT:
   case DXGI_FORMAT_R32G32B32_UINT:
   case DXGI_FORMAT_R32G32B32_SINT:
      return 12U;
   case DXGI_FORMAT_R16G16B16A16_TYPELESS:
   case DXGI_FORMAT_R16G16B16A16_FLOAT:
   case DXGI_FORMAT_R16G16B16A16_UNORM:
   case DXGI_FORMAT_R16G16B16A16_UINT:
   case DXGI_FORMAT_R16G16B16A16_SNORM:
   case DXGI_FORMAT_R16G16B16A16_SINT:
   case DXGI_FORMAT_R32G32_TYPELESS:
   case DXGI_FORMAT_R32G32_FLOAT:
   case DXGI_FORMAT_R32G32_UINT:
   case DXGI_FORMAT_R32G32_SINT:
   case DXGI_FORMAT_R32G8X24_TYPELESS:
   case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
      return 8U;
   case DXGI_FORMAT_R10G10B10A2_TYPELESS:
   case DXGI_FORMAT_R10G10B10A2_UNORM:
   case DXGI_FORMAT_R10G10B10A2_UINT:
   case DXGI_FORMAT_R11G11B10_FLOAT:
   case DXGI_FORMAT_R8G8B8A8_TYPELESS:
   case DXGI_FORMAT_R8G8B8A8_UNORM:
   case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
   case DXGI_FORMAT_R8G8B8A8_UINT:
   case DXGI_FORMAT_R8G8B8A8_SNORM:
   case DXGI_FORMAT_R8G8B8A8_SINT:
   case DXGI_FORMAT_R16G16_TYPELESS:
   case DXGI_FORMAT_R16G16_FLOAT:
   case DXGI_FORMAT_R16G16_UNORM:
   case DXGI_FORMAT_R16G16_UINT:
   case DXGI_FORMAT_R16G16_SNORM:
   case DXGI_FORMAT_R16G16_SINT:
   case DXGI_FORMAT_R32_TYPELESS:
   case DXGI_FORMAT_R32_FLOAT:
   case DXGI_FORMAT_R32_UINT:
   case DXGI_FORMAT_R32_SINT:
   case DXGI_FORMAT_R24G8_TYPELESS:
   case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
   case DXGI_FORMAT_B8G8R8A8_UNORM:
   case DXGI_FORMAT_B8G8R8X8_UNORM:
   case DXGI_FORMAT_B8G8R8A8_TYPELESS:
   case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
   case DXGI_FORMAT_B8G8R8X8_TYPELESS:
   case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
      return 4U;
   case DXGI_FORMAT_R8G8_TYPELESS:
   case DXGI_FORMAT_R8G8_UNORM:
   case DXGI_FORMAT_R8G8_UINT:
   case DXGI_FORMAT_R8G8_SNORM:
   case DXGI_FORMAT_R8G8_SINT:
   case DXGI_FORMAT_R16_TYPELESS:
   case DXGI_FORMAT_R16_FLOAT:
   case DXGI_FORMAT_R16_UNORM:
   case DXGI_FORMAT_R16_UINT:
   case DXGI_FORMAT_R16_SNORM:
   case DXGI_FORMAT_R16_SINT:
   case DXGI_FORMAT_B5G6R5_UNORM:
   case DXGI_FORMAT_B5G5R5A1_UNORM:
   case DXGI_FORMAT_B4G4R4A4_UNORM:
      return 2U;
   case DXGI_FORMAT_R8_TYPELESS:
   case DXGI_FORMAT_R8_UNORM:
   case DXGI_FORMAT_R8_UINT:
   case DXGI_FORMAT_R8_SNORM:
   case DXGI_FORMAT_R8_SINT:
   case DXGI_FORMAT_A8_UNORM:
      return 1U;
   default:
      return 0U;
   }
}

/* Cap per-view dirty span at 8 MiB so whole-heap bindless ByteAddressBuffer views
 * never mark an entire 128 MiB UPLOAD ring dirty on every view creation. */
#define D3D12_SH_CSRV_MAX_SPAN (8ULL << 20)

static inline bool sh_srv_buffer_byte_range(const D3D12_SHADER_RESOURCE_VIEW_DESC *d,
                                            uint64_t res_size,
                                            uint64_t *out_off, uint64_t *out_sz) {
   if (!d || d->ViewDimension != D3D12_SRV_DIMENSION_BUFFER || d->Buffer.NumElements == 0U)
      return false;
   uint64_t elem_b = 0;
   if (d->Buffer.Flags & D3D12_BUFFER_SRV_FLAG_RAW)
      elem_b = 4ULL;
   else if (d->Buffer.StructureByteStride > 0U)
      elem_b = (uint64_t)d->Buffer.StructureByteStride;
   else
      elem_b = (uint64_t)dxgi_srv_format_bytes(d->Format);
   if (elem_b == 0ULL || elem_b > D3D12_SH_CSRV_MAX_SPAN)
      return false;
   if (d->Buffer.FirstElement > (UINT64_MAX / elem_b))
      return false;
   uint64_t off = d->Buffer.FirstElement * elem_b;
   uint64_t sz = (uint64_t)d->Buffer.NumElements * elem_b;
   if (off >= res_size || sz == 0ULL || sz > D3D12_SH_CSRV_MAX_SPAN)
      return false;
   if (off + sz > res_size)
      sz = res_size - off;
   *out_off = off;
   *out_sz = sz;
   return true;
}

/* Rewrite CreateShaderResourceView Buffer SRVs from UPLOAD GART -> GDDR7 VRAM shadow!
 * Eliminates 57k-71k/s live SM PCIe Non-Posted Read-Request + Completion TLPs in RDR2! */
static ID3D12Resource *sh_rewrite_csrv_res(ID3D12Resource *real_res,
                                           const D3D12_SHADER_RESOURCE_VIEW_DESC *d) {
   if (!real_res || !d || d->ViewDimension != D3D12_SRV_DIMENSION_BUFFER || !shadow_csrv_enabled())
      return real_res;
   uint64_t rh = (uint64_t)(uintptr_t)real_res;
   static __thread uint32_t mru = 0;

   uint32_t seq0 = __atomic_load_n(&g_up_seq, __ATOMIC_ACQUIRE);
   if (__builtin_expect(!(seq0 & 1U), 1)) {
      struct d3d12_up_rec *r = up_find_res_fast(rh, &mru);
      __atomic_thread_fence(__ATOMIC_ACQUIRE);
      if (__builtin_expect(!r, 1)) {
         if (__atomic_load_n(&g_up_seq, __ATOMIC_ACQUIRE) == seq0)
            return real_res;
      } else if (r->vram_res && r->dirty_bits && (r->q_mask & 4U)) {
         uint64_t off = 0, sz = 0;
         if (!sh_srv_buffer_byte_range(d, r->size, &off, &sz))
            return real_res;
         if (!r->ever_bits && sz > 65536ULL)
            return real_res;
         ID3D12Resource *vres = r->vram_res;
         if (__builtin_expect(__atomic_load_n(&g_up_seq, __ATOMIC_ACQUIRE) == seq0, 1)) {
            if (sz > 65536ULL && !r->used_as_large_vbrng)
               r->used_as_large_vbrng = true;
            uint32_t s0 = (uint32_t)(off >> 8);
            uint32_t s1 = (uint32_t)((off + sz - 1ULL) >> 8);
            sh_mark_dirty_slots(r, s0, s1, r->ever_bits != NULL);
            __atomic_fetch_add(&g_sh_csrv_rew, 1, __ATOMIC_RELAXED);
            return vres;
         }
      }
   }

   /* Slow path: lazy GDDR7 shadow creation, shared promotion, or concurrent table update */
   pthread_rwlock_wrlock(&g_up_rwl);
   struct d3d12_up_rec *r = up_find_res_fast(rh, &mru);
   if (!r || !r->cpu_ptr || r->size > D3D12_SH_MAX_BYTES) {
      pthread_rwlock_unlock(&g_up_rwl);
      return real_res;
   }
   uint64_t off = 0, sz = 0;
   if (!sh_srv_buffer_byte_range(d, r->size, &off, &sz) ||
       (r->size > D3D12_SH_EVER_BYTES && sz > 65536ULL) ||
       !sh_ensure_vram_locked(r)) {
      pthread_rwlock_unlock(&g_up_rwl);
      return real_res;
   }
   uint8_t old_qm = r->q_mask;
   r->q_mask |= 4U;
   if (!(old_qm & 4U)) sh_promote_to_shared_locked(r);
   if (sz > 65536ULL) r->used_as_large_vbrng = true;
   uint32_t s0 = (uint32_t)(off >> 8);
   uint32_t s1 = (uint32_t)((off + sz - 1ULL) >> 8);
   sh_mark_dirty_slots(r, s0, s1, r->ever_bits != NULL);
   ID3D12Resource *vres = r->vram_res;
   pthread_rwlock_unlock(&g_up_rwl);
   __atomic_fetch_add(&g_sh_csrv_rew, 1, __ATOMIC_RELAXED);
   return vres;
}

static inline bool sh_cl_record_vbrng(struct d3d12_cl_sh *cs, struct d3d12_up_rec *r,
                                      uint32_t s0, uint32_t s1) {
   cs->has_shader_or_ia = true;
   uint32_t n = cs->n_vbrng;
   if (n > 0) {
      struct d3d12_cl_vbrng *prev = &cs->vb_ranges[n - 1U];
      if (prev->rec == r && s0 <= prev->s1 + 1U && prev->s0 <= s1 + 1U) {
         if (s0 < prev->s0) prev->s0 = s0;
         if (s1 > prev->s1) prev->s1 = s1;
         return true;
      }
   }
   if (n < D3D12_CL_MAX_VBRNG) {
      cs->vb_ranges[n].rec = r;
      cs->vb_ranges[n].s0 = s0;
      cs->vb_ranges[n].s1 = s1;
      cs->n_vbrng = n + 1U;
      return true;
   }
   for (uint32_t i = 0; i < n; i++) {
      struct d3d12_cl_vbrng *e = &cs->vb_ranges[i];
      if (e->rec == r) {
         if (s0 < e->s0) e->s0 = s0;
         if (s1 > e->s1) e->s1 = s1;
         return true;
      }
   }
   return false;
}

/* Rewrite IASetVertexBuffers / IASetIndexBuffer / DXR RTAS & SBT UPLOAD VA -> GDDR7 VRAM shadow!
 * Strictly records 256B slot ranges onto cs->vb_ranges[] during CL recording — NEVER
 * mutates global r->dirty_* before ExecuteCommandLists(), eliminating multi-queue
 * stealing and aligned/unaligned hash desync (V6.5)! Supports both DIRECT (0) and COMPUTE (1). */
static uint64_t sh_rewrite_vb_range_ex(uint64_t cl_h, uint64_t va, uint64_t sz, bool is_large_vb) {
   if (!va || !sz || !shadow_vb_enabled()) return va;
   static __thread uint32_t mru = 0;
   static __thread uint64_t t_cl_h = 0, t_cl_gen = 0;
   static __thread struct d3d12_cl_sh *t_cs = NULL;

   uint32_t seq0 = __atomic_load_n(&g_up_seq, __ATOMIC_ACQUIRE);
   if (__builtin_expect(!(seq0 & 1U), 1)) {
      struct d3d12_up_rec *r = up_find_va_fast(va, &mru);
      __atomic_thread_fence(__ATOMIC_ACQUIRE);
      if (__builtin_expect(!r, 1)) {
         if (__atomic_load_n(&g_up_seq, __ATOMIC_ACQUIRE) == seq0) return va;
      } else if (r->vram_res && r->vram_va && r->dirty_bits &&
                 ((r->vram_va ^ r->va_start) & 255ULL) == 0ULL) {
         struct d3d12_cl_sh *cs = NULL;
         uint64_t cgen = __atomic_load_n(&g_cl_sh_gen, __ATOMIC_ACQUIRE);
         if (cl_h == t_cl_h && cgen == t_cl_gen && t_cs) cs = t_cs;
         else {
            for (struct d3d12_cl_sh *p = g_cl_sh_tab[sh_cl_bk(cl_h)]; p; p = p->next) {
               if (p->cl_handle == cl_h) { cs = p; t_cl_h = cl_h; t_cl_gen = cgen; t_cs = p; break; }
            }
         }
         __atomic_thread_fence(__ATOMIC_ACQUIRE);
         if (cs && cs->q_idx == 0U && va >= r->va_start && va < r->va_end &&
             __atomic_load_n(&g_up_seq, __ATOMIC_ACQUIRE) == seq0) {
            uint64_t off = va - r->va_start;
            uint64_t len = (off + sz <= r->size) ? sz : (r->size - off);
            if (len == 0ULL) return va;
            if (is_large_vb && !r->used_as_large_vbrng)
               r->used_as_large_vbrng = true;
            uint32_t s0 = (uint32_t)(off >> 8);
            uint32_t s1 = (uint32_t)((off + len - 1ULL) >> 8);
            if (sh_cl_record_vbrng(cs, r, s0, s1)) {
               if (__builtin_expect(d3d12_prof_enabled(), 0))
                  __atomic_fetch_add(&g_sh_vb_rew, 1, __ATOMIC_RELAXED);
               return r->vram_va + off;
            }
            return va;
         }
      }
   }

   /* Slow path: lazy shadow alloc */
   pthread_rwlock_wrlock(&g_up_rwl);
   struct d3d12_up_rec *r = up_find_va_fast(va, &mru);
   if (!r || !r->cpu_ptr || r->size > D3D12_SH_MAX_BYTES || !sh_ensure_vram_locked(r) ||
       ((r->vram_va ^ r->va_start) & 255ULL) != 0ULL) {
      pthread_rwlock_unlock(&g_up_rwl);
      return va;
   }
   uint64_t off = va - r->va_start;
   uint64_t len = (off + sz <= r->size) ? sz : (r->size - off);
   uint64_t out_va = va;
   if (len > 0ULL) {
      struct d3d12_cl_sh *cs = NULL;
      for (struct d3d12_cl_sh *p = g_cl_sh_tab[sh_cl_bk(cl_h)]; p; p = p->next) {
         if (p->cl_handle == cl_h) { cs = p; break; }
      }
      if (cs && cs->q_idx == 0U) {
         if (is_large_vb) r->used_as_large_vbrng = true;
         uint32_t s0 = (uint32_t)(off >> 8);
         uint32_t s1 = (uint32_t)((off + len - 1ULL) >> 8);
         if (sh_cl_record_vbrng(cs, r, s0, s1)) {
            out_va = r->vram_va + off;
            __atomic_fetch_add(&g_sh_vb_rew, 1, __ATOMIC_RELAXED);
         }
      }
   }
   pthread_rwlock_unlock(&g_up_rwl);
   return out_va;
}

static inline uint64_t sh_rewrite_vb_range(uint64_t cl_h, uint64_t va, uint64_t sz) {
   return sh_rewrite_vb_range_ex(cl_h, va, sz, sz > 65536ULL);
}

static inline void sh_cl_dirty_push_slot(struct d3d12_cl_dirty *de, uint32_t slot) {
   if (slot == de->last_slot) return;
   de->last_slot = slot;
   if (!de->slots) {
      de->slots = de->stk_slots;
      de->cap_slots = D3D12_CL_STK_SLOTS;
   }
   if (de->n_slots < de->cap_slots) {
      de->slots[de->n_slots++] = slot;
      return;
   }
   if (de->cap_slots < D3D12_CL_MAX_SLOTS) {
      uint32_t nc = de->cap_slots * 2U;
      if (nc < 2048U) nc = 2048U;
      if (nc > D3D12_CL_MAX_SLOTS) nc = D3D12_CL_MAX_SLOTS;
      uint32_t *ns = (de->slots == de->stk_slots)
         ? malloc((size_t)nc * sizeof(uint32_t))
         : realloc(de->slots, (size_t)nc * sizeof(uint32_t));
      if (ns) {
         if (de->slots == de->stk_slots)
            memcpy(ns, de->stk_slots, (size_t)de->n_slots * sizeof(uint32_t));
         de->slots = ns;
         de->cap_slots = nc;
         de->slots[de->n_slots++] = slot;
         return;
      }
   }
   de->overflow = true;
}

/* Rewrite root CBV VA from HOST_VISIBLE UPLOAD (4-hop TB4 GART) to GDDR7 VRAM shadow! */
static uint64_t sh_rewrite_cbv(uint64_t cl_h, uint64_t va) {
   if (!va) return va;
   static __thread uint32_t mru = 0;

   /* Ultra-fast lock-free seqlock path (record-time only; NEVER touches global dirty/seen state!) */
   uint32_t seq0 = __atomic_load_n(&g_up_seq, __ATOMIC_ACQUIRE);
   if (__builtin_expect(!(seq0 & 1U) && shadow_cbv_enabled(), 1)) {
      struct d3d12_up_rec *r = up_find_va_fast(va, &mru);
      __atomic_thread_fence(__ATOMIC_ACQUIRE);
      if (!r) {
         if (__atomic_load_n(&g_up_seq, __ATOMIC_ACQUIRE) == seq0) return va;
      } else if (r->cpu_ptr && r->size <= D3D12_SH_MAX_BYTES) {
         struct d3d12_cl_sh *cs = sh_cl_lookup_fast(cl_h);
         if (cs && cs->q_idx < 2U) {
            uint8_t qm = r->q_mask;
            bool want_comp = (cs->q_idx == 1U && !(qm & 4U) && r->size <= (16ULL << 20));
            uint64_t vva = want_comp ? r->vram_va_comp : r->vram_va;
            bool ok_res = want_comp ? (r->vram_res_comp != NULL && r->page4k_hash_comp != NULL)
                                    : (r->vram_res != NULL && r->slot_hash != NULL);
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            if (__builtin_expect(ok_res && vva && va >= r->va_start && va < r->va_end &&
                                 __atomic_load_n(&g_up_seq, __ATOMIC_ACQUIRE) == seq0, 1)) {
               uint64_t off = va - r->va_start;
               uint32_t slot = (uint32_t)(off >> 8);
               if (__builtin_expect(d3d12_prof_enabled(), 0))
                  __atomic_fetch_add(&g_gart_cbv, 1, __ATOMIC_RELAXED);
               cs->cnt_cbv++;
               cs->has_shader_or_ia = true;
               struct d3d12_cl_dirty *de = NULL;
               if (cs->last_rec == r && cs->last_de && cs->last_de->use_comp_vram == want_comp) {
                  de = cs->last_de;
               } else {
                  for (uint32_t i = 0; i < cs->n_dirty; i++) {
                     if (cs->dirty[i].rec == r && cs->dirty[i].use_comp_vram == want_comp) { de = &cs->dirty[i]; break; }
                  }
                  if (!de && cs->n_dirty < D3D12_CL_MAX_DIRTY) {
                     de = &cs->dirty[cs->n_dirty++];
                     de->rec = r;
                     de->n_slots = 0;
                     de->last_slot = UINT32_MAX;
                     de->overflow = false;
                     de->use_comp_vram = want_comp;
                     if (!de->slots) { de->slots = de->stk_slots; de->cap_slots = D3D12_CL_STK_SLOTS; }
                  }
                  if (de) { cs->last_rec = r; cs->last_de = de; }
               }
               if (de) {
                  sh_cl_dirty_push_slot(de, slot);
                  return vva + off;
               }
            }
         }
      }
   }

   /* Slow fallback path (lazy VRAM shadow allocation or concurrent table mutation) */
   pthread_rwlock_wrlock(&g_up_rwl);
   struct d3d12_up_rec *r = up_find_va_fast(va, &mru);
   if (!r) { pthread_rwlock_unlock(&g_up_rwl); return va; }
   if (__builtin_expect(d3d12_prof_enabled(), 0))
      __atomic_fetch_add(&g_gart_cbv, 1, __ATOMIC_RELAXED);
   uint64_t off = va - r->va_start;
   if (!shadow_cbv_enabled() || !r->cpu_ptr || r->size > D3D12_SH_MAX_BYTES) {
      pthread_rwlock_unlock(&g_up_rwl);
      return va;
   }
   struct d3d12_cl_sh *cs = NULL;
   for (struct d3d12_cl_sh *p = g_cl_sh_tab[sh_cl_bk(cl_h)]; p; p = p->next) {
      if (p->cl_handle == cl_h) { cs = p; break; }
   }
   if (cs) { cs->cnt_cbv++; cs->has_shader_or_ia = true; }
   if (!cs || cs->q_idx >= 2U) {
      pthread_rwlock_unlock(&g_up_rwl);
      return va;
   }
   bool want_comp = (cs->q_idx == 1U && !(r->q_mask & 4U) && r->size <= (16ULL << 20));
   bool ok = want_comp ? sh_ensure_comp_vram_locked(r) : sh_ensure_vram_locked(r);
   if (!ok) {
      pthread_rwlock_unlock(&g_up_rwl);
      return va;
   }
   uint32_t slot = (uint32_t)(off >> 8);
   struct d3d12_cl_dirty *de = NULL;
   for (uint32_t i = 0; i < cs->n_dirty; i++) {
      if (cs->dirty[i].rec == r && cs->dirty[i].use_comp_vram == want_comp) { de = &cs->dirty[i]; break; }
   }
   if (!de && cs->n_dirty < D3D12_CL_MAX_DIRTY) {
      de = &cs->dirty[cs->n_dirty++];
      de->rec = r;
      de->n_slots = 0;
      de->last_slot = UINT32_MAX;
      de->overflow = false;
      de->use_comp_vram = want_comp;
      if (!de->slots) { de->slots = de->stk_slots; de->cap_slots = D3D12_CL_STK_SLOTS; }
   }
   if (de) {
      cs->last_rec = r; cs->last_de = de;
      sh_cl_dirty_push_slot(de, slot);
      uint64_t out_va = (want_comp ? r->vram_va_comp : r->vram_va) + off;
      pthread_rwlock_unlock(&g_up_rwl);
      return out_va;
   }
   pthread_rwlock_unlock(&g_up_rwl);
   return va;
}

/* Helper to emit or gap-merge a copy span */
struct sh_copy_span {
   struct d3d12_up_rec *rec;
   ID3D12Resource *dst_res;
   uint64_t off;
   uint64_t len;
};

static inline void sh_push_span(struct sh_copy_span **spans, uint32_t *cnt, uint32_t *cap,
                                struct sh_copy_span *stk, struct d3d12_up_rec *r,
                                ID3D12Resource *dst_res,
                                uint64_t off, uint64_t len, uint64_t max_gap, uint64_t *tot_b) {
   if (len == 0) return;
   if (*cnt > 0) {
      struct sh_copy_span *prev = &(*spans)[*cnt - 1U];
      if (prev->rec == r && prev->dst_res == dst_res && off >= prev->off && off <= prev->off + prev->len + max_gap) {
         uint64_t nend = off + len;
         if (nend > prev->off + prev->len) {
            *tot_b += nend - (prev->off + prev->len);
            prev->len = nend - prev->off;
         }
         return;
      }
   }
   if (*cnt >= *cap) {
      uint32_t nc = (*cap) * 2U;
      struct sh_copy_span *ns = malloc((size_t)nc * sizeof(*ns));
      if (ns) {
         memcpy(ns, *spans, (size_t)(*cnt) * sizeof(*ns));
         if (*spans != stk) free(*spans);
         *spans = ns; *cap = nc;
      }
   }
   if (*cnt < *cap) {
      (*spans)[*cnt].rec = r;
      (*spans)[*cnt].dst_res = dst_res;
      (*spans)[*cnt].off = off;
      (*spans)[*cnt].len = len;
      (*cnt)++;
      *tot_b += len;
   }
}

static inline uint64_t sh_rotl64(uint64_t x, uint32_t r) {
   r &= 63U;
   return r ? ((x << r) | (x >> (64U - r))) : x;
}

/* Single-pass 16-slot NEON Hash for shared CCBV/VB buffers:
 * - Full 4 KiB pages (nb==0xFFFF): hashes 16x256B ONCE, folds 128-bit page digest in registers
 *   for O(1) unchanged-page skip AND reuses the 16 slot hashes on change (ZERO double-read!).
 * - Partial 4 KiB updates (nb!=0xFFFF): updates folded 4 KiB page digest incrementally in 2 XORs
 *   so partial CreateConstantBufferView updates NEVER invalidate valid4k_bits! */
static inline void sh_scan_dirty_word(struct d3d12_up_rec *r, uint32_t w, uint64_t bits,
                                      uint32_t *run_s, uint32_t *run_e,
                                      struct sh_copy_span **spans, uint32_t *sp_cnt, uint32_t *sp_cap,
                                      struct sh_copy_span *sp_stk,
                                      uint64_t *p_chk, uint64_t *p_dirty, uint64_t *tot_b) {
   uint64_t *shash = r->slot_hash;
   uint64_t *vbits = r->valid_bits;
   uint64_t *p4h   = r->page4k_hash;
   uint64_t *v4b   = r->valid4k_bits;

   for (uint32_t q = 0; q < 4U; q++) {
      uint32_t nb = (uint32_t)((bits >> (q * 16U)) & 0xFFFFU);
      if (!nb) continue;
      uint32_t p4 = (w << 2) + q;
      uint32_t s_base = p4 << 4;
      uint64_t p_off = (uint64_t)s_base << 8;
      if (p_off >= r->size) break;

      if (nb == 0xFFFFU && p4 < r->n_p4k && p_off + 4096ULL <= r->size) {
         uint64_t th0[16], th1[16];
         uint64_t fh0 = 0, fh1 = 0;
         const uint8_t *p_base = r->cpu_ptr + p_off;
         for (uint32_t t = 0; t < 16U; t++) {
            sh_hash_256(p_base + (t << 8), 256ULL, &th0[t], &th1[t]);
            fh0 ^= sh_rotl64(th0[t], t * 4U);
            fh1 ^= sh_rotl64(th1[t], t * 4U);
         }
         uint64_t v4bit = 1ULL << (p4 & 63U);
         bool v4 = (__atomic_load_n(&v4b[p4 >> 6], __ATOMIC_RELAXED) & v4bit) != 0;
         if (v4 && p4h[p4 * 2U] == fh0 && p4h[p4 * 2U + 1U] == fh1) {
            *p_chk += 1U;
            continue;
         }
         *p_chk += 16U;
         p4h[p4 * 2U] = fh0;
         p4h[p4 * 2U + 1U] = fh1;
         __atomic_fetch_or(&v4b[p4 >> 6], v4bit, __ATOMIC_RELAXED);
         for (uint32_t t = 0; t < 16U; t++) {
            uint32_t bit_in_w = q * 16U + t;
            uint32_t s = s_base + t;
            uint64_t vbit = 1ULL << bit_in_w;
            bool valid = (vbits[w] & vbit) != 0;
            if (!valid || shash[s * 2U] != th0[t] || shash[s * 2U + 1U] != th1[t]) {
               vbits[w] |= vbit;
               shash[s * 2U] = th0[t];
               shash[s * 2U + 1U] = th1[t];
               (*p_dirty)++;
               if (*run_s != UINT32_MAX && *run_e == s) {
                  *run_e = s + 1U;
               } else {
                  if (*run_s != UINT32_MAX) {
                     uint64_t roff = (uint64_t)(*run_s) << 8, rend = (uint64_t)(*run_e) << 8;
                     if (rend > r->size) rend = r->size;
                     if (rend > roff) sh_push_span(spans, sp_cnt, sp_cap, sp_stk, r, r->vram_res, roff, rend - roff, 0ULL, tot_b);
                  }
                  *run_s = s;
                  *run_e = s + 1U;
               }
            }
         }
         continue;
      }

      /* Fine-grained 256B slot hashing with O(1) incremental p4h maintenance */
      uint64_t v4bit = (p4 < r->n_p4k) ? (1ULL << (p4 & 63U)) : 0ULL;
      bool v4 = (v4bit != 0ULL) && ((__atomic_load_n(&v4b[p4 >> 6], __ATOMIC_RELAXED) & v4bit) != 0);
      bool became_invalid = false;
      uint32_t m = nb;
      while (m) {
         uint32_t tz = (uint32_t)__builtin_ctz(m);
         m &= m - 1U;
         uint32_t bit_in_w = q * 16U + tz;
         uint32_t s = s_base + tz;
         uint64_t off = (uint64_t)s << 8;
         if (off >= r->size) break;
         uint64_t len = (off + 256ULL <= r->size) ? 256ULL : (r->size - off);
         (*p_chk)++;
         uint64_t h0, h1;
         sh_hash_256(r->cpu_ptr + off, len, &h0, &h1);
         uint64_t vbit = 1ULL << bit_in_w;
         bool valid = (vbits[w] & vbit) != 0;
         uint64_t old0 = shash[s * 2U];
         uint64_t old1 = shash[s * 2U + 1U];
         if (!valid || old0 != h0 || old1 != h1) {
            if (v4 && valid) {
               p4h[p4 * 2U]     ^= sh_rotl64(old0 ^ h0, tz * 4U);
               p4h[p4 * 2U + 1U] ^= sh_rotl64(old1 ^ h1, tz * 4U);
            } else if (v4 && !valid) {
               became_invalid = true;
               v4 = false;
            }
            vbits[w] |= vbit;
            shash[s * 2U] = h0;
            shash[s * 2U + 1U] = h1;
            (*p_dirty)++;
            if (*run_s != UINT32_MAX && *run_e == s) {
               *run_e = s + 1U;
            } else {
               if (*run_s != UINT32_MAX) {
                  uint64_t roff = (uint64_t)(*run_s) << 8, rend = (uint64_t)(*run_e) << 8;
                  if (rend > r->size) rend = r->size;
                  if (rend > roff) sh_push_span(spans, sp_cnt, sp_cap, sp_stk, r, r->vram_res, roff, rend - roff, 0ULL, tot_b);
               }
               *run_s = s;
               *run_e = s + 1U;
            }
         }
      }
      if (v4bit != 0ULL) {
         if (became_invalid) {
            __atomic_fetch_and(&v4b[p4 >> 6], ~v4bit, __ATOMIC_RELAXED);
         } else if (!v4 && p_off + 4096ULL <= r->size &&
                    ((vbits[w] >> (q * 16U)) & 0xFFFFU) == 0xFFFFU) {
            uint64_t fh0 = 0, fh1 = 0;
            for (uint32_t t = 0; t < 16U; t++) {
               fh0 ^= sh_rotl64(shash[(s_base + t) * 2U],     t * 4U);
               fh1 ^= sh_rotl64(shash[(s_base + t) * 2U + 1U], t * 4U);
            }
            p4h[p4 * 2U] = fh0;
            p4h[p4 * 2U + 1U] = fh1;
            __atomic_fetch_or(&v4b[p4 >> 6], v4bit, __ATOMIC_RELAXED);
         }
      }
   }
}

/* WS1C: Persistent 3-worker NEON dirty-page hash pool (4 total threads with caller) */
#define SH_HASH_THREADS 4U
struct sh_word_job {
   struct d3d12_up_rec *r;
   uint32_t w;
   uint64_t bits;
};
struct sh_hash_slice {
   const struct sh_word_job *jobs;
   uint32_t start;
   uint32_t end;
   struct sh_copy_span stk[128];
   struct sh_copy_span *spans;
   uint32_t cnt, cap;
   uint64_t p_chk, p_dirty, bytes;
};
static pthread_once_t   g_sh_pool_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t  g_sh_pool_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t   g_sh_pool_cv = PTHREAD_COND_INITIALIZER;
static pthread_t        g_sh_pool_th[SH_HASH_THREADS - 1U];
static uint64_t         g_sh_pool_gen = 0;
static uint32_t         g_sh_pool_done = 0;
static struct sh_hash_slice g_sh_pool_slices[SH_HASH_THREADS];
static bool             g_sh_pool_ok = false;

static void sh_run_hash_slice(struct sh_hash_slice *sl) {
   sl->spans = sl->stk;
   sl->cnt = 0;
   sl->cap = 128U;
   sl->p_chk = 0;
   sl->p_dirty = 0;
   sl->bytes = 0;
   struct d3d12_up_rec *prev_r = NULL;
   uint32_t run_s = UINT32_MAX, run_e = 0;
   for (uint32_t j = sl->start; j < sl->end; j++) {
      const struct sh_word_job *jb = &sl->jobs[j];
      if (jb->r != prev_r) {
         if (prev_r && run_s != UINT32_MAX) {
            uint64_t roff = (uint64_t)run_s << 8, rend = (uint64_t)run_e << 8;
            if (rend > prev_r->size) rend = prev_r->size;
            if (rend > roff) sh_push_span(&sl->spans, &sl->cnt, &sl->cap, sl->stk, prev_r, prev_r->vram_res, roff, rend - roff, 0ULL, &sl->bytes);
            run_s = UINT32_MAX;
         }
         prev_r = jb->r;
      }
      sh_scan_dirty_word(jb->r, jb->w, jb->bits, &run_s, &run_e,
                         &sl->spans, &sl->cnt, &sl->cap, sl->stk,
                         &sl->p_chk, &sl->p_dirty, &sl->bytes);
   }
   if (prev_r && run_s != UINT32_MAX) {
      uint64_t roff = (uint64_t)run_s << 8, rend = (uint64_t)run_e << 8;
      if (rend > prev_r->size) rend = prev_r->size;
      if (rend > roff) sh_push_span(&sl->spans, &sl->cnt, &sl->cap, sl->stk, prev_r, prev_r->vram_res, roff, rend - roff, 0ULL, &sl->bytes);
   }
}

static void *sh_hash_worker_main(void *arg) {
   uint32_t tid = (uint32_t)(uintptr_t)arg;
   uint64_t my_gen = 0;
   for (;;) {
      pthread_mutex_lock(&g_sh_pool_mtx);
      while (__atomic_load_n(&g_sh_pool_gen, __ATOMIC_ACQUIRE) == my_gen)
         pthread_cond_wait(&g_sh_pool_cv, &g_sh_pool_mtx);
      my_gen = g_sh_pool_gen;
      pthread_mutex_unlock(&g_sh_pool_mtx);

      sh_run_hash_slice(&g_sh_pool_slices[tid]);
      __atomic_fetch_add(&g_sh_pool_done, 1U, __ATOMIC_RELEASE);
   }
   return NULL;
}

static void sh_pool_init_once(void) {
   const char *e = getenv("NV_D3D12_SH_THREADS");
   if (e && atoi(e) == 1) return;
   bool all_ok = true;
   for (uint32_t i = 0; i < SH_HASH_THREADS - 1U; i++) {
      if (pthread_create(&g_sh_pool_th[i], NULL, sh_hash_worker_main, (void *)(uintptr_t)(i + 1U)) != 0) {
         all_ok = false;
         break;
      }
   }
   g_sh_pool_ok = all_ok;
}

static bool dh_enqueue_shadow_ce_copies(const struct sh_copy_span *spans, uint32_t cnt);
static bool dh_has_any_dirty_fast(void);
static void dh_precollect_dirty_job(void *ctx);
static bool cl_pool_can_offload_s15(uint32_t *out_n_helpers);
static void cl_pool_submit_cb_s15(uint32_t helper_idx, void (*fn)(void *), void *ctx);
static void cl_pool_kick_active_s15(void);
void d3d12_vkd_cl_pool_join_all(void);

struct sh_p4k_word_job {
   struct d3d12_up_rec *r;
   ID3D12Resource      *dst_res;
   uint64_t            *p4h;
   uint64_t            *v4b;
   uint32_t             w;
   uint64_t             bits;
};

struct sh_p4k_slice {
   const struct sh_p4k_word_job *jobs;
   uint32_t start;
   uint32_t end;
   struct sh_copy_span stk[64];
   struct sh_copy_span *spans;
   uint32_t cnt, cap;
   uint64_t p_chk, p_dirty, bytes;
};

static void sh_run_p4k_slice(void *arg) {
   struct sh_p4k_slice *sl = (struct sh_p4k_slice *)arg;
   sl->spans = sl->stk;
   sl->cnt = 0;
   sl->cap = 64U;
   sl->p_chk = 0;
   sl->p_dirty = 0;
   sl->bytes = 0;
   struct d3d12_up_rec *prev_r = NULL;
   ID3D12Resource *prev_dst = NULL;
   uint32_t run_p0 = UINT32_MAX, run_p1 = 0;
   for (uint32_t j = sl->start; j < sl->end; j++) {
      const struct sh_p4k_word_job *jb = &sl->jobs[j];
      struct d3d12_up_rec *r = jb->r;
      if (r != prev_r || jb->dst_res != prev_dst) {
         if (prev_r && run_p0 != UINT32_MAX) {
            uint64_t roff = (uint64_t)run_p0 << 12, rend = (uint64_t)run_p1 << 12;
            if (rend > prev_r->size) rend = prev_r->size;
            if (rend > roff) sh_push_span(&sl->spans, &sl->cnt, &sl->cap, sl->stk, prev_r, prev_dst, roff, rend - roff, 0ULL, &sl->bytes);
            run_p0 = UINT32_MAX;
         }
         prev_r = r;
         prev_dst = jb->dst_res;
      }
      uint32_t w = jb->w;
      uint64_t bits = jb->bits;
      uint64_t v_word = jb->v4b[w];
      uint64_t v_add = 0ULL;
      while (bits) {
         uint32_t tz = (uint32_t)__builtin_ctzll(bits);
         bits &= bits - 1ULL;
         uint32_t p4 = (w << 6) + tz;
         if (p4 >= r->n_p4k) break;
         uint64_t off = (uint64_t)p4 << 12;
         uint64_t len = (off + 4096ULL <= r->size) ? 4096ULL : (r->size - off);
         sl->p_chk++;
         uint64_t h0, h1;
         sh_hash_bytes(r->cpu_ptr + off, len, &h0, &h1);
         uint64_t vbit = 1ULL << tz;
         bool valid = ((v_word | v_add) & vbit) != 0;
         if (!valid || jb->p4h[p4 * 2U] != h0 || jb->p4h[p4 * 2U + 1U] != h1) {
            v_add |= vbit;
            jb->p4h[p4 * 2U] = h0;
            jb->p4h[p4 * 2U + 1U] = h1;
            sl->p_dirty++;
            if (run_p0 != UINT32_MAX && run_p1 == p4) {
               run_p1 = p4 + 1U;
            } else {
               if (run_p0 != UINT32_MAX) {
                  uint64_t roff = (uint64_t)run_p0 << 12, rend = (uint64_t)run_p1 << 12;
                  if (rend > r->size) rend = r->size;
                  if (rend > roff) sh_push_span(&sl->spans, &sl->cnt, &sl->cap, sl->stk, r, jb->dst_res, roff, rend - roff, 0ULL, &sl->bytes);
               }
               run_p0 = p4;
               run_p1 = p4 + 1U;
            }
         }
      }
      if (v_add)
         __atomic_fetch_or(&jb->v4b[w], v_add, __ATOMIC_RELAXED);
   }
   if (prev_r && run_p0 != UINT32_MAX) {
      uint64_t roff = (uint64_t)run_p0 << 12, rend = (uint64_t)run_p1 << 12;
      if (rend > prev_r->size) rend = prev_r->size;
      if (rend > roff) sh_push_span(&sl->spans, &sl->cnt, &sl->cap, sl->stk, prev_r, prev_dst, roff, rend - roff, 0ULL, &sl->bytes);
   }
}

static void sh_run_hash_slice_cb(void *arg) {
   sh_run_hash_slice((struct sh_hash_slice *)arg);
}

static inline void sh_invalidate_word_hashes(struct d3d12_up_rec *r, uint32_t w, uint64_t bits) {
   if (w < r->n_words)
      r->valid_bits[w] &= ~bits;
   if (r->valid4k_bits) {
      uint32_t p4_base = w << 2;
      for (uint32_t q = 0; q < 4U; q++) {
         if (((bits >> (q * 16U)) & 0xFFFFU) == 0ULL) continue;
         uint32_t p4 = p4_base + q;
         if (p4 < r->n_p4k)
            __atomic_fetch_and(&r->valid4k_bits[p4 >> 6], ~(1ULL << (p4 & 63U)), __ATOMIC_RELAXED);
      }
   }
}

/* ExecuteCommandLists wrapper: Unified V6.3:
 * - Pure RootCBV buffers: per-queue private 4KB inline sl->cl (0 extra vkQueueSubmit2, ~1.2k merged ops/s!)
 * - Shared CCBV/VB buffers: 2-stage 4KB->256B NEON + dedicated Hardware DMA COPY CE (0% SM usage!) */
static void sh_queue_exec(uint64_t q_h, uint32_t count, const uint64_t *hs, ID3D12CommandList **cls) {
   if ((!shadow_cbv_enabled() && g_ts_state != 1) || count == 0) {
      ID3D12CommandQueue_ExecuteCommandLists((ID3D12CommandQueue *)(uintptr_t)q_h, count, cls);
      return;
   }

   struct sh_copy_span ce_stk[512], in_stk[256];
   struct sh_copy_span *ce_spans = ce_stk, *in_spans = in_stk;
   uint32_t ce_cnt = 0, ce_cap = 512U;
   uint32_t in_cnt = 0, in_cap = 256U;

   pthread_rwlock_wrlock(&g_up_rwl);
   __atomic_fetch_add(&g_sh_submit_epoch, 1U, __ATOMIC_RELAXED);
   struct d3d12_q_sh *qs = NULL;
   for (uint32_t i = 0; i < g_q_sh_cnt; i++) {
      if (g_q_sh_tab[i]->q_handle == q_h) { qs = g_q_sh_tab[i]; break; }
   }

   uint64_t p_chk = 0, p_dirty = 0, ce_bytes = 0, in_bytes = 0;
   bool any_shader_or_ia = false;
   uint32_t n_cl_helpers = 0U;
   bool use_s15_helpers = cl_pool_can_offload_s15(&n_cl_helpers);
   bool dh_precollect_active = false;
   if (use_s15_helpers && n_cl_helpers >= 1U && dh_has_any_dirty_fast()) {
      cl_pool_submit_cb_s15(n_cl_helpers - 1U, dh_precollect_dirty_job, NULL);
      cl_pool_kick_active_s15();
      dh_precollect_active = true;
   }
   if (qs && qs->q_idx < 2U && g_sh_active_cnt > 0) {
      uint32_t qi = qs->q_idx;
      uint8_t qbit = (uint8_t)(1U << qi);
      uint32_t ep = __atomic_load_n(&g_sh_submit_epoch, __ATOMIC_RELAXED);
      bool saw_real_work = false;
      bool has_inline_work = false;
      uint32_t submit_work = 0;
      struct d3d12_up_rec *touched_seen[D3D12_MAX_SH_ACTIVE];
      struct d3d12_up_rec *touched_comp[D3D12_MAX_SH_ACTIVE];
      uint32_t n_touched_seen = 0, n_touched_comp = 0;
      /* Step 1: Fold per-CL RootCBV slots (sorted-interval union) + unified VB/IB slot ranges */
      for (uint32_t ci = 0; ci < count; ci++) {
         uint64_t cl_h = hs[ci];
         struct d3d12_cl_sh *cs = NULL;
         for (struct d3d12_cl_sh *p = g_cl_sh_tab[sh_cl_bk(cl_h)]; p; p = p->next) {
            if (p->cl_handle == cl_h) { cs = p; break; }
         }
         if (!cs) { any_shader_or_ia = true; continue; }
         if (cs->has_shader_or_ia || cs->n_dirty > 0 || cs->n_vbrng > 0)
            any_shader_or_ia = true;
         if (cs->q_idx != qi) continue;
         submit_work += cs->work_ops;
         if (cs->n_dirty > 0 || cs->n_vbrng > 0) saw_real_work = true;
         for (uint32_t di = 0; di < cs->n_dirty; di++) {
            struct d3d12_cl_dirty *de = &cs->dirty[di];
            struct d3d12_up_rec *r = de->rec;
            if (!r || r->dead || !r->cpu_ptr) continue;
            r->q_mask |= qbit;
            if (qi == 0U && !(r->q_mask & 4U)) {
               if (r->owner_gfx_q == 0ULL) r->owner_gfx_q = q_h;
               else if (r->owner_gfx_q != q_h) {
                  r->q_mask |= 4U;
                  sh_promote_to_shared_locked(r);
               }
            }
            if (de->use_comp_vram && r->vram_res_comp && r->dirty_p4k_comp) {
               if (de->overflow) {
                  sh_mark_p4k_range(r->dirty_p4k_comp, &r->dirty_p4k_comp_any, r->n_p4k, 0ULL, r->size, r->size);
                  has_inline_work = true;
               } else if (r->seen_bits_comp) {
                  uint64_t *sbits = r->seen_bits_comp;
                  uint32_t nw = r->n_words;
                  for (uint32_t si = 0; si < de->n_slots; si++) {
                     uint32_t s = de->slots[si];
                     if (s >= r->n_slots) continue;
                     uint32_t wi = s >> 6;
                     if (wi >= nw) continue;
                     if (!r->seen_comp_touched) {
                        r->seen_comp_touched = true;
                        r->seen_comp_min_w = wi;
                        r->seen_comp_max_w = wi;
                        if (n_touched_comp < D3D12_MAX_SH_ACTIVE) touched_comp[n_touched_comp++] = r;
                     } else {
                        if (wi < r->seen_comp_min_w) r->seen_comp_min_w = wi;
                        if (wi > r->seen_comp_max_w) r->seen_comp_max_w = wi;
                     }
                     sbits[wi] |= (1ULL << (s & 63U));
                  }
               }
            } else if ((qi == 0U && !(r->q_mask & 4U) && r->owner_gfx_q == q_h && r->vram_res && r->dirty_p4k_gfx) ||
                       (r->vram_res && r->dirty_bits)) {
               if (qi != 0U && !(r->q_mask & 4U)) {
                  r->q_mask |= 4U;
                  sh_promote_to_shared_locked(r);
               }
               bool use_inline_p4k = (qi == 0U && !(r->q_mask & 4U) && r->owner_gfx_q == q_h &&
                                      r->vram_res && r->dirty_p4k_gfx);
               if (de->overflow) {
                  if (use_inline_p4k) {
                     sh_mark_p4k_range(r->dirty_p4k_gfx, &r->dirty_p4k_gfx_any, r->n_p4k, 0ULL, r->size, r->size);
                     has_inline_work = true;
                  } else if (r->full_dirty_gen != ep) {
                     r->full_dirty_gen = ep;
                     sh_mark_dirty_slots(r, 0U, r->n_slots - 1U, false);
                  }
               } else if (r->seen_bits) {
                  uint64_t *sbits = r->seen_bits;
                  uint32_t nw = r->n_words;
                  for (uint32_t si = 0; si < de->n_slots; si++) {
                     uint32_t s = de->slots[si];
                     if (s >= r->n_slots) continue;
                     uint32_t wi = s >> 6;
                     if (wi >= nw) continue;
                     if (!r->seen_touched) {
                        r->seen_touched = true;
                        r->seen_min_w = wi;
                        r->seen_max_w = wi;
                        if (n_touched_seen < D3D12_MAX_SH_ACTIVE) touched_seen[n_touched_seen++] = r;
                     } else {
                        if (wi < r->seen_min_w) r->seen_min_w = wi;
                        if (wi > r->seen_max_w) r->seen_max_w = wi;
                     }
                     sbits[wi] |= (1ULL << (s & 63U));
                  }
               }
            }
         }
         for (uint32_t vi = 0; vi < cs->n_vbrng; vi++) {
            struct d3d12_cl_vbrng *vr = &cs->vb_ranges[vi];
            struct d3d12_up_rec *r = vr->rec;
            if (!r || r->dead || !r->vram_res || !r->cpu_ptr) continue;
            r->q_mask |= qbit;
            if (!(r->q_mask & 4U)) {
               if (qi != 0U) {
                  r->q_mask |= 4U;
                  sh_promote_to_shared_locked(r);
               } else if (r->owner_gfx_q == 0ULL) {
                  r->owner_gfx_q = q_h;
               } else if (r->owner_gfx_q != q_h) {
                  r->q_mask |= 4U;
                  sh_promote_to_shared_locked(r);
               }
            }
            if (qi == 0U && !(r->q_mask & 4U) && r->owner_gfx_q == q_h && r->dirty_p4k_gfx) {
               if (vr->s0 == 0U && vr->s1 + 1U >= r->n_slots) {
                  if (r->full_dirty_gen != ep) {
                     r->full_dirty_gen = ep;
                     sh_mark_p4k_range(r->dirty_p4k_gfx, &r->dirty_p4k_gfx_any, r->n_p4k, 0ULL, r->size, r->size);
                  }
               } else {
                  sh_mark_p4k_range(r->dirty_p4k_gfx, &r->dirty_p4k_gfx_any, r->n_p4k,
                                    (uint64_t)vr->s0 << 8, (uint64_t)(vr->s1 - vr->s0 + 1U) << 8, r->size);
               }
               has_inline_work = true;
            } else if (r->dirty_bits) {
               if (vr->s0 == 0U && vr->s1 + 1U >= r->n_slots) {
                  if (r->full_dirty_gen != ep) {
                     r->full_dirty_gen = ep;
                     sh_mark_dirty_slots(r, 0U, r->n_slots - 1U, false);
                  }
               } else {
                  sh_mark_dirty_slots(r, vr->s0, vr->s1, false);
               }
            }
         }
      }
      /* Sweep sorted seen_bits[_comp] once per buffer, coalescing [s, s+255] runs & clearing in-place! */
      for (uint32_t ti = 0; ti < n_touched_comp; ti++) {
         struct d3d12_up_rec *r = touched_comp[ti];
         r->seen_comp_touched = false;
         uint64_t *sbits = r->seen_bits_comp;
         uint32_t run_s0 = UINT32_MAX, run_s1 = 0;
         for (uint32_t w = r->seen_comp_min_w; w <= r->seen_comp_max_w && w < r->n_words; w++) {
            uint64_t bits = sbits[w];
            if (!bits) continue;
            sbits[w] = 0ULL;
            while (bits) {
               uint32_t tz = (uint32_t)__builtin_ctzll(bits);
               bits &= bits - 1ULL;
               uint32_t s = (w << 6) + tz;
               if (s >= r->n_slots) break;
               uint32_t e = s + 255U;
               if (e >= r->n_slots) e = r->n_slots - 1U;
               if (run_s0 == UINT32_MAX) { run_s0 = s; run_s1 = e; }
               else if (s <= run_s1 + 1U) { if (e > run_s1) run_s1 = e; }
               else {
                  sh_mark_p4k_range(r->dirty_p4k_comp, &r->dirty_p4k_comp_any, r->n_p4k,
                                    (uint64_t)run_s0 << 8, (uint64_t)(run_s1 - run_s0 + 1U) << 8, r->size);
                  has_inline_work = true;
                  run_s0 = s; run_s1 = e;
               }
            }
         }
         if (run_s0 != UINT32_MAX) {
            sh_mark_p4k_range(r->dirty_p4k_comp, &r->dirty_p4k_comp_any, r->n_p4k,
                              (uint64_t)run_s0 << 8, (uint64_t)(run_s1 - run_s0 + 1U) << 8, r->size);
            has_inline_work = true;
         }
      }
      for (uint32_t ti = 0; ti < n_touched_seen; ti++) {
         struct d3d12_up_rec *r = touched_seen[ti];
         r->seen_touched = false;
         uint64_t *sbits = r->seen_bits;
         bool use_inline_p4k = (qi == 0U && !(r->q_mask & 4U) && r->owner_gfx_q == q_h &&
                                r->vram_res && r->dirty_p4k_gfx);
         uint32_t run_s0 = UINT32_MAX, run_s1 = 0;
         for (uint32_t w = r->seen_min_w; w <= r->seen_max_w && w < r->n_words; w++) {
            uint64_t bits = sbits[w];
            if (!bits) continue;
            sbits[w] = 0ULL;
            while (bits) {
               uint32_t tz = (uint32_t)__builtin_ctzll(bits);
               bits &= bits - 1ULL;
               uint32_t s = (w << 6) + tz;
               if (s >= r->n_slots) break;
               uint32_t e = s + 255U;
               if (e >= r->n_slots) e = r->n_slots - 1U;
               if (run_s0 == UINT32_MAX) { run_s0 = s; run_s1 = e; }
               else if (s <= run_s1 + 1U) { if (e > run_s1) run_s1 = e; }
               else {
                  if (use_inline_p4k) {
                     sh_mark_p4k_range(r->dirty_p4k_gfx, &r->dirty_p4k_gfx_any, r->n_p4k,
                                       (uint64_t)run_s0 << 8, (uint64_t)(run_s1 - run_s0 + 1U) << 8, r->size);
                     has_inline_work = true;
                  } else if (r->dirty_bits) {
                     sh_mark_dirty_slots(r, run_s0, run_s1, false);
                  }
                  run_s0 = s; run_s1 = e;
               }
            }
         }
         if (run_s0 != UINT32_MAX) {
            if (use_inline_p4k) {
               sh_mark_p4k_range(r->dirty_p4k_gfx, &r->dirty_p4k_gfx_any, r->n_p4k,
                                 (uint64_t)run_s0 << 8, (uint64_t)(run_s1 - run_s0 + 1U) << 8, r->size);
               has_inline_work = true;
            } else if (r->dirty_bits) {
               sh_mark_dirty_slots(r, run_s0, run_s1, false);
            }
         }
      }
      if (qi == 0U && (saw_real_work || submit_work > 0U) && g_ts_state == 0 &&
          (!g_ts_best_direct_q || submit_work > g_ts_best_direct_work)) {
         g_ts_best_direct_q = q_h;
         g_ts_best_direct_work = submit_work;
      }

      /* Step 2A: Scan per-queue private 4 KiB inline dirty pages -> in_spans (strictly owned by q_h!) */
      if (has_inline_work) {
         struct sh_p4k_word_job p4k_stk[256];
         struct sh_p4k_word_job *p4k_jobs = p4k_stk;
         uint32_t n_p4k_jobs = 0U, cap_p4k_jobs = 256U;
         for (uint32_t ai = 0; ai < g_sh_active_cnt; ai++) {
            struct d3d12_up_rec *r = g_sh_active_tab[ai];
            if (!r || r->dead || !r->cpu_ptr) continue;
            if (qi == 0U && r->owner_gfx_q != q_h) continue;
            uint64_t *dmask = (qi == 0U) ? r->dirty_p4k_gfx : r->dirty_p4k_comp;
            uint32_t *dany  = (qi == 0U) ? &r->dirty_p4k_gfx_any : &r->dirty_p4k_comp_any;
            ID3D12Resource *dst_res = (qi == 0U) ? r->vram_res : r->vram_res_comp;
            uint64_t *p4h = (qi == 0U) ? r->page4k_hash : r->page4k_hash_comp;
            uint64_t *v4b = (qi == 0U) ? r->valid4k_bits : r->valid4k_bits_comp;
            if (!dmask || !dst_res || !p4h || !v4b) continue;
            if (!__atomic_exchange_n(dany, 0U, __ATOMIC_ACQ_REL)) continue;
            for (uint32_t w = 0; w < r->n_p4w; w++) {
               uint64_t bits = __atomic_exchange_n(&dmask[w], 0ULL, __ATOMIC_ACQ_REL);
               if (!bits) continue;
               if (n_p4k_jobs >= cap_p4k_jobs) {
                  uint32_t nc = cap_p4k_jobs * 2U;
                  struct sh_p4k_word_job *nj = malloc((size_t)nc * sizeof(*nj));
                  if (!nj) break;
                  memcpy(nj, p4k_jobs, (size_t)n_p4k_jobs * sizeof(*nj));
                  if (p4k_jobs != p4k_stk) free(p4k_jobs);
                  p4k_jobs = nj; cap_p4k_jobs = nc;
               }
               p4k_jobs[n_p4k_jobs].r = r;
               p4k_jobs[n_p4k_jobs].dst_res = dst_res;
               p4k_jobs[n_p4k_jobs].p4h = p4h;
               p4k_jobs[n_p4k_jobs].v4b = v4b;
               p4k_jobs[n_p4k_jobs].w = w;
               p4k_jobs[n_p4k_jobs].bits = bits;
               n_p4k_jobs++;
            }
         }
         if (n_p4k_jobs > 0U) {
            uint32_t avail_h = dh_precollect_active ? (n_cl_helpers - 1U) : n_cl_helpers;
            if (use_s15_helpers && avail_h >= 1U && n_p4k_jobs >= 6U) {
               uint32_t n_lanes = 1U + avail_h;
               if (n_lanes > 4U) n_lanes = 4U;
               struct sh_p4k_slice p4_slices[4];
               uint32_t chunk = (n_p4k_jobs + n_lanes - 1U) / n_lanes;
               for (uint32_t l = 0; l < n_lanes; l++) {
                  uint32_t s0 = l * chunk;
                  uint32_t s1 = s0 + chunk;
                  if (s0 > n_p4k_jobs) s0 = n_p4k_jobs;
                  if (s1 > n_p4k_jobs) s1 = n_p4k_jobs;
                  p4_slices[l].jobs = p4k_jobs;
                  p4_slices[l].start = s0;
                  p4_slices[l].end = s1;
                  p4_slices[l].spans = p4_slices[l].stk;
                  p4_slices[l].cnt = 0;
                  p4_slices[l].p_chk = 0;
                  p4_slices[l].p_dirty = 0;
                  p4_slices[l].bytes = 0;
                  if (l > 0U && s0 < s1)
                     cl_pool_submit_cb_s15(l - 1U, sh_run_p4k_slice, &p4_slices[l]);
               }
               cl_pool_kick_active_s15();
               sh_run_p4k_slice(&p4_slices[0]);
               d3d12_vkd_cl_pool_join_all();
               dh_precollect_active = false;
               for (uint32_t l = 0; l < n_lanes; l++) {
                  p_chk += p4_slices[l].p_chk;
                  p_dirty += p4_slices[l].p_dirty;
                  for (uint32_t k = 0; k < p4_slices[l].cnt; k++) {
                     sh_push_span(&in_spans, &in_cnt, &in_cap, in_stk, p4_slices[l].spans[k].rec,
                                  p4_slices[l].spans[k].dst_res, p4_slices[l].spans[k].off,
                                  p4_slices[l].spans[k].len, 0ULL, &in_bytes);
                  }
                  if (p4_slices[l].spans && p4_slices[l].spans != p4_slices[l].stk)
                     free(p4_slices[l].spans);
               }
            } else {
               struct sh_p4k_slice sl0;
               sl0.jobs = p4k_jobs;
               sl0.start = 0U;
               sl0.end = n_p4k_jobs;
               sh_run_p4k_slice(&sl0);
               p_chk += sl0.p_chk;
               p_dirty += sl0.p_dirty;
               for (uint32_t k = 0; k < sl0.cnt; k++) {
                  sh_push_span(&in_spans, &in_cnt, &in_cap, in_stk, sl0.spans[k].rec,
                               sl0.spans[k].dst_res, sl0.spans[k].off, sl0.spans[k].len, 0ULL, &in_bytes);
               }
               if (sl0.spans && sl0.spans != sl0.stk) free(sl0.spans);
            }
         }
         if (p4k_jobs != p4k_stk) free(p4k_jobs);
      }

      /* Step 2B: Drain 2-level dirty_sum/dirty_bits across shared CCBV/VB/SRV buffers.
       * Adaptive bump-ring bypass: on >= 4 MiB ring buffers whose 256B probe dirty ratio is >= 75%
       * (e.g. RDR2's 94%-dirty 128 MiB UPLOAD ring), bit-run coalesce dirty_bits directly to CE DMA
       * for 63 flushes without reading cpu_ptr, NEON hashing, or waking the 4T condvar pool! */
      struct sh_word_job jobs_stk[256];
      struct sh_word_job *jobs = jobs_stk;
      uint32_t n_jobs = 0, cap_jobs = 256U;
      if (any_shader_or_ia) {
         const uint64_t cur_pres = __atomic_load_n(&g_d3d_pres_cnt, __ATOMIC_RELAXED);
         for (uint32_t ai = 0; ai < g_sh_active_cnt; ai++) {
         struct d3d12_up_rec *r = g_sh_active_tab[ai];
         if (!r || r->dead || !r->vram_res || !r->cpu_ptr || !r->slot_hash) continue;
         uint32_t had_dirty = __atomic_exchange_n(&r->dirty_any, 0U, __ATOMIC_ACQ_REL);
         bool has_ever = false;
         if (r->ever_bits != NULL && __atomic_load_n(&r->ever_any, __ATOMIC_ACQUIRE) != 0U) {
            if (r->size <= (256ULL << 10)) {
               has_ever = true;
            } else if (r->ever_scan_pres != cur_pres) {
               r->ever_scan_pres = cur_pres;
               has_ever = true;
            }
         }
         if (!had_dirty && !has_ever) continue;

         if (has_ever) {
            if (had_dirty) {
               for (uint32_t sw = 0; sw < r->n_sum; sw++)
                  __atomic_store_n(&r->dirty_sum[sw], 0ULL, __ATOMIC_RELEASE);
            }
            for (uint32_t w = 0; w < r->n_words; w++) {
               uint64_t bits = r->ever_bits[w];
               if (had_dirty) bits |= __atomic_exchange_n(&r->dirty_bits[w], 0ULL, __ATOMIC_ACQ_REL);
               if (!bits) continue;
               if (n_jobs >= cap_jobs) {
                  uint32_t nc = cap_jobs * 2U;
                  struct sh_word_job *nj = malloc((size_t)nc * sizeof(*nj));
                  if (!nj) break;
                  memcpy(nj, jobs, (size_t)n_jobs * sizeof(*nj));
                  if (jobs != jobs_stk) free(jobs);
                  jobs = nj; cap_jobs = nc;
               }
               jobs[n_jobs].r = r; jobs[n_jobs].w = w; jobs[n_jobs].bits = bits; n_jobs++;
            }
         } else {
            uint32_t r_j0 = n_jobs;
            for (uint32_t sw = 0; sw < r->n_sum; sw++) {
               uint64_t sbits = __atomic_exchange_n(&r->dirty_sum[sw], 0ULL, __ATOMIC_ACQ_REL);
               while (sbits) {
                  uint32_t sb = (uint32_t)__builtin_ctzll(sbits);
                  sbits &= sbits - 1ULL;
                  uint32_t w = (sw << 6) + sb;
                  if (w >= r->n_words) break;
                  uint64_t bits = __atomic_exchange_n(&r->dirty_bits[w], 0ULL, __ATOMIC_ACQ_REL);
                  if (!bits) continue;
                  if (n_jobs >= cap_jobs) {
                     uint32_t nc = cap_jobs * 2U;
                     struct sh_word_job *nj = malloc((size_t)nc * sizeof(*nj));
                     if (!nj) break;
                     memcpy(nj, jobs, (size_t)n_jobs * sizeof(*nj));
                     if (jobs != jobs_stk) free(jobs);
                     jobs = nj; cap_jobs = nc;
                  }
                  jobs[n_jobs].r = r; jobs[n_jobs].w = w; jobs[n_jobs].bits = bits; n_jobs++;
               }
            }
            /* Hybrid bump-ring bypass: skip 256B NEON hashing on bump-ring CBV/SRV dirty words!
             * When a >= 4 MiB pure CBV/SRV ring (!used_as_large_vbrng) sustains >= 85% dirty across
             * 2 consecutive probe submits (e.g. GTA V's 97%-dirty 90 MiB CBV ring or RDR2's 128 MiB
             * ring), also coalesce contiguous full 16 KiB (~0ULL) words directly to CE DMA for 63
             * flushes before re-probing, while keeping ~0ULL words on VB/IB buffers in Stage-1 4 KiB
             * NEON page-hash filtering so static geometry never pushes extra PCIe DMA! */
            if (r->size >= (4ULL << 20) && r->bypass_hash_left > 0U &&
                r->full_dirty_gen != ep && n_jobs > r_j0) {
               r->bypass_hash_left--;
               bool allow_full = r->bypass_full_words && !r->used_as_large_vbrng;
               uint32_t out_j = r_j0;
               uint32_t run_s = UINT32_MAX, run_e = 0;
               for (uint32_t j = r_j0; j < n_jobs; j++) {
                  if (jobs[j].bits == ~0ULL && !allow_full) {
                     /* Full 16 KiB word on VB/mixed buffer: keep in jobs[] for 4 KiB Stage-1 NEON filtering! */
                     if (run_s != UINT32_MAX) {
                        uint64_t roff = (uint64_t)run_s << 8, rend = (uint64_t)run_e << 8;
                        if (rend > r->size) rend = r->size;
                        if (rend > roff) sh_push_span(&ce_spans, &ce_cnt, &ce_cap, ce_stk, r, r->vram_res, roff, rend - roff, 0ULL, &ce_bytes);
                        run_s = UINT32_MAX;
                     }
                     jobs[out_j++] = jobs[j];
                     continue;
                  }
                  uint32_t w = jobs[j].w;
                  uint64_t bits = jobs[j].bits;
                  sh_invalidate_word_hashes(r, w, bits);
                  uint32_t wbase = w << 6;
                  if (bits == ~0ULL) {
                     uint32_t rs = wbase, re = rs + 64U;
                     if (rs < r->n_slots) {
                        if (re > r->n_slots) re = r->n_slots;
                        if (run_s != UINT32_MAX && run_e == rs) {
                           run_e = re;
                        } else {
                           if (run_s != UINT32_MAX) {
                              uint64_t roff = (uint64_t)run_s << 8, rend = (uint64_t)run_e << 8;
                              if (rend > r->size) rend = r->size;
                              if (rend > roff) sh_push_span(&ce_spans, &ce_cnt, &ce_cap, ce_stk, r, r->vram_res, roff, rend - roff, 0ULL, &ce_bytes);
                           }
                           run_s = rs;
                           run_e = re;
                        }
                     }
                     continue;
                  }
                  if (run_s != UINT32_MAX && run_e != wbase) {
                     uint64_t roff = (uint64_t)run_s << 8, rend = (uint64_t)run_e << 8;
                     if (rend > r->size) rend = r->size;
                     if (rend > roff) sh_push_span(&ce_spans, &ce_cnt, &ce_cap, ce_stk, r, r->vram_res, roff, rend - roff, 0ULL, &ce_bytes);
                     run_s = UINT32_MAX;
                  }
                  while (bits) {
                     uint32_t b0 = (uint32_t)__builtin_ctzll(bits);
                     uint64_t shifted = bits >> b0;
                     uint32_t rlen = (shifted == ~0ULL) ? (64U - b0) : (uint32_t)__builtin_ctzll(~shifted);
                     if (b0 + rlen > 64U) rlen = 64U - b0;
                     uint64_t rmask = (rlen == 64U) ? ~0ULL : (((1ULL << rlen) - 1ULL) << b0);
                     bits &= ~rmask;
                     uint32_t rs = wbase + b0, re = rs + rlen;
                     if (rs >= r->n_slots) break;
                     if (re > r->n_slots) re = r->n_slots;
                     if (run_s != UINT32_MAX && run_e == rs) {
                        run_e = re;
                     } else {
                        if (run_s != UINT32_MAX) {
                           uint64_t roff = (uint64_t)run_s << 8, rend = (uint64_t)run_e << 8;
                           if (rend > r->size) rend = r->size;
                           if (rend > roff) sh_push_span(&ce_spans, &ce_cnt, &ce_cap, ce_stk, r, r->vram_res, roff, rend - roff, 0ULL, &ce_bytes);
                        }
                        run_s = rs;
                        run_e = re;
                     }
                  }
               }
               if (run_s != UINT32_MAX) {
                  uint64_t roff = (uint64_t)run_s << 8, rend = (uint64_t)run_e << 8;
                  if (rend > r->size) rend = r->size;
                  if (rend > roff) sh_push_span(&ce_spans, &ce_cnt, &ce_cap, ce_stk, r, r->vram_res, roff, rend - roff, 0ULL, &ce_bytes);
               }
               n_jobs = out_j;
            }
         }
         }
      }
      if (n_jobs > 0) {
         uint32_t avail_h = dh_precollect_active ? (n_cl_helpers - 1U) : n_cl_helpers;
         if (use_s15_helpers && avail_h >= 1U && n_jobs >= 8U) {
            uint32_t n_lanes = 1U + avail_h;
            if (n_lanes > SH_HASH_THREADS) n_lanes = SH_HASH_THREADS;
            uint32_t chunk = (n_jobs + n_lanes - 1U) / n_lanes;
            for (uint32_t t = 0; t < n_lanes; t++) {
               uint32_t s0 = t * chunk;
               uint32_t s1 = s0 + chunk;
               if (s0 > n_jobs) s0 = n_jobs;
               if (s1 > n_jobs) s1 = n_jobs;
               g_sh_pool_slices[t].jobs = jobs;
               g_sh_pool_slices[t].start = s0;
               g_sh_pool_slices[t].end = s1;
               g_sh_pool_slices[t].spans = g_sh_pool_slices[t].stk;
               g_sh_pool_slices[t].cnt = 0;
               g_sh_pool_slices[t].p_chk = 0;
               g_sh_pool_slices[t].p_dirty = 0;
               g_sh_pool_slices[t].bytes = 0;
               if (t > 0U && s0 < s1)
                  cl_pool_submit_cb_s15(t - 1U, sh_run_hash_slice_cb, &g_sh_pool_slices[t]);
            }
            cl_pool_kick_active_s15();
            sh_run_hash_slice(&g_sh_pool_slices[0]);
            d3d12_vkd_cl_pool_join_all();
            dh_precollect_active = false;
            for (uint32_t t = 0; t < n_lanes; t++) {
               struct sh_hash_slice *sl = &g_sh_pool_slices[t];
               p_chk += sl->p_chk;
               p_dirty += sl->p_dirty;
               for (uint32_t k = 0; k < sl->cnt; k++) {
                  sh_push_span(&ce_spans, &ce_cnt, &ce_cap, ce_stk, sl->spans[k].rec,
                               sl->spans[k].dst_res, sl->spans[k].off, sl->spans[k].len, 0ULL, &ce_bytes);
               }
               if (sl->spans && sl->spans != sl->stk) free(sl->spans);
            }
         } else {
            if (!use_s15_helpers && n_jobs >= 24U) pthread_once(&g_sh_pool_once, sh_pool_init_once);
            if (!use_s15_helpers && n_jobs >= 24U && g_sh_pool_ok) {
               uint32_t chunk = (n_jobs + SH_HASH_THREADS - 1U) / SH_HASH_THREADS;
               for (uint32_t t = 0; t < SH_HASH_THREADS; t++) {
                  uint32_t s0 = t * chunk;
                  uint32_t s1 = s0 + chunk;
                  if (s0 > n_jobs) s0 = n_jobs;
                  if (s1 > n_jobs) s1 = n_jobs;
                  g_sh_pool_slices[t].jobs = jobs;
                  g_sh_pool_slices[t].start = s0;
                  g_sh_pool_slices[t].end = s1;
               }
               __atomic_store_n(&g_sh_pool_done, 0U, __ATOMIC_RELEASE);
               pthread_mutex_lock(&g_sh_pool_mtx);
               __atomic_fetch_add(&g_sh_pool_gen, 1ULL, __ATOMIC_RELEASE);
               pthread_cond_broadcast(&g_sh_pool_cv);
               pthread_mutex_unlock(&g_sh_pool_mtx);

               sh_run_hash_slice(&g_sh_pool_slices[0]);
               uint32_t sp = 0;
               while (__atomic_load_n(&g_sh_pool_done, __ATOMIC_ACQUIRE) < (SH_HASH_THREADS - 1U)) {
                  if (++sp < 4000U) __asm__ volatile("yield");
                  else sched_yield();
               }
               for (uint32_t t = 0; t < SH_HASH_THREADS; t++) {
                  struct sh_hash_slice *sl = &g_sh_pool_slices[t];
                  p_chk += sl->p_chk;
                  p_dirty += sl->p_dirty;
                  for (uint32_t k = 0; k < sl->cnt; k++) {
                     sh_push_span(&ce_spans, &ce_cnt, &ce_cap, ce_stk, sl->spans[k].rec,
                                  sl->spans[k].dst_res, sl->spans[k].off, sl->spans[k].len, 0ULL, &ce_bytes);
                  }
                  if (sl->spans && sl->spans != sl->stk) free(sl->spans);
               }
            } else {
               struct d3d12_up_rec *prev_r = NULL;
               uint32_t run_s = UINT32_MAX, run_e = 0;
               for (uint32_t j = 0; j < n_jobs; j++) {
                  if (jobs[j].r != prev_r) {
                     if (prev_r && run_s != UINT32_MAX) {
                        uint64_t roff = (uint64_t)run_s << 8, rend = (uint64_t)run_e << 8;
                        if (rend > prev_r->size) rend = prev_r->size;
                        if (rend > roff) sh_push_span(&ce_spans, &ce_cnt, &ce_cap, ce_stk, prev_r, prev_r->vram_res, roff, rend - roff, 0ULL, &ce_bytes);
                        run_s = UINT32_MAX;
                     }
                     prev_r = jobs[j].r;
                  }
                  sh_scan_dirty_word(jobs[j].r, jobs[j].w, jobs[j].bits, &run_s, &run_e,
                                     &ce_spans, &ce_cnt, &ce_cap, ce_stk, &p_chk, &p_dirty, &ce_bytes);
               }
               if (prev_r && run_s != UINT32_MAX) {
                  uint64_t roff = (uint64_t)run_s << 8, rend = (uint64_t)run_e << 8;
                  if (rend > prev_r->size) rend = prev_r->size;
                  if (rend > roff) sh_push_span(&ce_spans, &ce_cnt, &ce_cap, ce_stk, prev_r, prev_r->vram_res, roff, rend - roff, 0ULL, &ce_bytes);
               }
            }
         }
         if (p_chk >= 32ULL) {
            bool high_dirty = (p_dirty * 4ULL >= p_chk * 3ULL);
            bool very_high_dirty = (p_dirty * 20ULL >= p_chk * 17ULL);
            for (uint32_t j = 0; j < n_jobs; j++) {
               struct d3d12_up_rec *jr = jobs[j].r;
               if (!jr || jr->size < (4ULL << 20) || jr->last_probe_ep == ep)
                  continue;
               jr->last_probe_ep = ep;
               if (high_dirty) {
                  if (jr->high_dirty_streak < 255U) jr->high_dirty_streak++;
                  if (jr->high_dirty_streak >= 2U) {
                     jr->bypass_hash_left = 63U;
                     jr->bypass_full_words = (!jr->used_as_large_vbrng && very_high_dirty);
                  }
               } else {
                  jr->high_dirty_streak = 0U;
                  jr->bypass_full_words = false;
               }
            }
         }
         if (jobs != jobs_stk) free(jobs);
      }
      if (p_chk) {
         __atomic_fetch_add(&g_sh_pages_chk, p_chk, __ATOMIC_RELAXED);
         __atomic_fetch_add(&g_sh_pages_dirty, p_dirty, __ATOMIC_RELAXED);
      }
   }
   if (dh_precollect_active) {
      d3d12_vkd_cl_pool_join_all();
      dh_precollect_active = false;
   }

   /* WS2: Inline small single-queue shared VRAM shadow updates (<= NV_D3D12_SH_INLINE_KB,
    * default 64 KiB, <= 32 spans) directly onto target_q's sl->cl inside the same
    * ExecuteCommandLists call — eliminates g_sh_copy_q submit + cross-queue fence Wait! */
   uint64_t inline_lim = sh_inline_ce_limit_bytes();
   if (ce_cnt > 0 && ce_cnt <= 32U && qs && qs->q_idx < 2U && inline_lim > 0 && ce_bytes <= inline_lim) {
      bool can_inline = true;
      uint8_t my_bit = (uint8_t)(1U << qs->q_idx);
      for (uint32_t i = 0; i < ce_cnt; i++) {
         struct d3d12_up_rec *r = ce_spans[i].rec;
         if (!r || r->dead || !r->vram_res ||
             (r->q_mask & 4U) ||
             (r->q_mask & ~my_bit) != 0U ||
             (qs->q_idx == 0U && r->owner_gfx_q != 0ULL && r->owner_gfx_q != q_h) ||
             r->last_copy_seq > qs->seen_sh_seq) {
            can_inline = false;
            break;
         }
      }
      if (can_inline) {
         for (uint32_t i = 0; i < ce_cnt; i++) {
            struct d3d12_up_rec *r = ce_spans[i].rec;
            if (qs->q_idx == 0U && r->owner_gfx_q == 0ULL) r->owner_gfx_q = q_h;
            r->q_mask |= my_bit;
            sh_push_span(&in_spans, &in_cnt, &in_cap, in_stk, r, ce_spans[i].dst_res,
                         ce_spans[i].off, ce_spans[i].len, 0ULL, &in_bytes);
         }
         ce_cnt = 0;
         ce_bytes = 0;
      }
   }
   uint64_t tot_b = ce_bytes + in_bytes;

   /* Step 3A: Unified Vulkan Copy Engine Fast Path (fuses UPLOAD shadow DMA + Descriptor-Heap DMA
    * onto g_dh_xfer_q in ONE VkCommandBuffer + ONE g_dh_sync_sem wait, zero D3D12 COPY queue submit!).
    * Falls back to g_sh_copy_q only for < 2 MiB sub-allocated UPLOAD buffers. */
   if (ce_cnt > 0 && qs && qs->q_idx < 2U && dh_enqueue_shadow_ce_copies(ce_spans, ce_cnt)) {
      __atomic_fetch_add(&g_sh_copy_ops, ce_cnt, __ATOMIC_RELAXED);
      __atomic_fetch_add(&g_sh_copy_bytes, ce_bytes, __ATOMIC_RELAXED);
      ce_cnt = 0;
   }
   if (ce_cnt > 0 && qs && qs->q_idx < 2U && sh_ensure_copy_q_locked(qs->dev_handle)) {
      struct d3d12_q_sh_slot *csl = &g_sh_copy_slots[g_sh_copy_next_slot++ & (D3D12_Q_SH_SLOTS - 1U)];
      if (!csl->alloc) {
         if (SUCCEEDED(ID3D12Device14_CreateCommandAllocator(
                (ID3D12Device14 *)(uintptr_t)qs->dev_handle, D3D12_COMMAND_LIST_TYPE_COPY,
                &IID_ID3D12CommandAllocator, (void **)&csl->alloc))) {
            if (SUCCEEDED(ID3D12Device14_CreateCommandList(
                   (ID3D12Device14 *)(uintptr_t)qs->dev_handle, 0, D3D12_COMMAND_LIST_TYPE_COPY,
                   csl->alloc, NULL, &IID_ID3D12GraphicsCommandList, (void **)&csl->cl))) {
               ID3D12GraphicsCommandList_Close(csl->cl);
            }
         }
      }
      if (csl->alloc && csl->cl) {
         if (csl->fence_val > 0) {
            uint32_t sp = 0;
            while (ID3D12Fence_GetCompletedValue(g_sh_copy_fence) < csl->fence_val) {
               if (++sp < 2000U) __asm__ volatile("yield");
               else usleep(10);
            }
         }
         ID3D12CommandAllocator_Reset(csl->alloc);
         ID3D12GraphicsCommandList_Reset(csl->cl, csl->alloc, NULL);
         for (uint32_t i = 0; i < ce_cnt; i++) {
            ID3D12GraphicsCommandList_CopyBufferRegion(
               csl->cl, ce_spans[i].dst_res, ce_spans[i].off,
               (ID3D12Resource *)(uintptr_t)ce_spans[i].rec->handle, ce_spans[i].off, ce_spans[i].len);
         }
         ID3D12GraphicsCommandList_Close(csl->cl);
         ID3D12CommandList *ccl[1] = { (ID3D12CommandList *)csl->cl };
         ID3D12CommandQueue_ExecuteCommandLists(g_sh_copy_q, 1, ccl);
         uint64_t nseq = ++g_sh_copy_seq;
         ID3D12CommandQueue_Signal(g_sh_copy_q, g_sh_copy_fence, nseq);
         csl->fence_val = nseq;
         for (uint32_t i = 0; i < ce_cnt; i++) ce_spans[i].rec->last_copy_seq = nseq;
         __atomic_fetch_add(&g_sh_copy_ops, ce_cnt, __ATOMIC_RELAXED);
         __atomic_fetch_add(&g_sh_copy_bytes, ce_bytes, __ATOMIC_RELAXED);
         __atomic_fetch_add(&g_sh_submits, 1, __ATOMIC_RELAXED);
      }
   }

   /* Step 3B: Record private per-queue RootCBV 4KB spans inline on sl->cl (ZERO extra vkQueueSubmit2!) */
   struct d3d12_q_sh_slot *sl = NULL;
   if (in_cnt > 0 && qs && qs->q_idx < 2U) {
      if (!qs->fence && qs->dev_handle) {
         ID3D12Device14_CreateFence((ID3D12Device14 *)(uintptr_t)qs->dev_handle, 0,
                                    D3D12_FENCE_FLAG_NONE, &IID_ID3D12Fence, (void **)&qs->fence);
      }
      struct d3d12_q_sh_slot *cand_sl = &qs->slots[qs->next_slot++ & (D3D12_Q_SH_SLOTS - 1U)];
      if (!cand_sl->alloc && qs->dev_handle) {
         if (SUCCEEDED(ID3D12Device14_CreateCommandAllocator(
                (ID3D12Device14 *)(uintptr_t)qs->dev_handle, (D3D12_COMMAND_LIST_TYPE)qs->q_type,
                &IID_ID3D12CommandAllocator, (void **)&cand_sl->alloc))) {
            if (SUCCEEDED(ID3D12Device14_CreateCommandList(
                   (ID3D12Device14 *)(uintptr_t)qs->dev_handle, 0, (D3D12_COMMAND_LIST_TYPE)qs->q_type,
                   cand_sl->alloc, NULL, &IID_ID3D12GraphicsCommandList, (void **)&cand_sl->cl))) {
               ID3D12GraphicsCommandList_Close(cand_sl->cl);
            }
         }
      }
      if (qs->fence && cand_sl->alloc && cand_sl->cl) {
         sl = cand_sl;
         if (sl->fence_val > 0) {
            uint32_t sp = 0;
            while (ID3D12Fence_GetCompletedValue(qs->fence) < sl->fence_val) {
               if (++sp < 2000U) __asm__ volatile("yield");
               else usleep(10);
            }
         }
         ID3D12CommandAllocator_Reset(sl->alloc);
         ID3D12GraphicsCommandList_Reset(sl->cl, sl->alloc, NULL);
         ID3D12Resource *ubufs[256];
         uint32_t n_ub = 0;
         for (uint32_t i = 0; i < in_cnt; i++) {
            ID3D12Resource *vr = in_spans[i].dst_res;
            bool dup = false;
            for (uint32_t k = 0; k < n_ub; k++) if (ubufs[k] == vr) { dup = true; break; }
            if (!dup && n_ub < 256U) ubufs[n_ub++] = vr;
         }
         D3D12_RESOURCE_STATES read_st = (qs->q_idx == 0U)
            ? D3D12_RESOURCE_STATE_GENERIC_READ : D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
         D3D12_RESOURCE_BARRIER bars[256];
         for (uint32_t i = 0; i < n_ub; i++) {
            bars[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            bars[i].Flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
            bars[i].Transition.pResource = ubufs[i];
            bars[i].Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
            bars[i].Transition.StateBefore = read_st;
            bars[i].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
         }
         if (n_ub > 0) ID3D12GraphicsCommandList_ResourceBarrier(sl->cl, n_ub, bars);
         for (uint32_t i = 0; i < in_cnt; i++) {
            ID3D12GraphicsCommandList_CopyBufferRegion(
               sl->cl, in_spans[i].dst_res, in_spans[i].off,
               (ID3D12Resource *)(uintptr_t)in_spans[i].rec->handle, in_spans[i].off, in_spans[i].len);
         }
         for (uint32_t i = 0; i < n_ub; i++) {
            bars[i].Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
            bars[i].Transition.StateAfter = read_st;
         }
         if (n_ub > 0) ID3D12GraphicsCommandList_ResourceBarrier(sl->cl, n_ub, bars);
         ID3D12GraphicsCommandList_Close(sl->cl);
         __atomic_fetch_add(&g_sh_copy_ops, in_cnt, __ATOMIC_RELAXED);
         __atomic_fetch_add(&g_sh_copy_bytes, in_bytes, __ATOMIC_RELAXED);
      }
   }
   if (ce_spans != ce_stk) free(ce_spans);
   if (in_spans != in_stk) free(in_spans);

   /* Step 4: If async COMPUTE CE published newer shared shadow data, wait on g_sh_copy_fence! */
   if (any_shader_or_ia && qs && qs->q_idx < 2U && g_sh_copy_fence && g_sh_copy_dev == qs->dev_handle &&
       qs->seen_sh_seq < g_sh_copy_seq) {
      ID3D12CommandQueue_Wait((ID3D12CommandQueue *)(uintptr_t)q_h, g_sh_copy_fence, g_sh_copy_seq);
      qs->seen_sh_seq = g_sh_copy_seq;
   }

   /* Step 5: Execute [sl->cl +] app command lists in ONE single ExecuteCommandLists call! */
   bool do_ts = (qs && qs->q_idx == 0 && g_ts_state == 1 && q_h == g_ts_q_h &&
                 g_ts_nsub < TS_MAX_SUBS && g_ts_pre[g_ts_nsub] && g_ts_post[g_ts_nsub]);
   if (do_ts) {
      uint32_t si = g_ts_nsub++;
      struct d3d12_ts_sub_info *in = &g_ts_info[si];
      memset(in, 0, sizeof(*in));
      in->cl_cnt = count;
      in->sh_kb = (uint32_t)(tot_b >> 10);
      in->cpu_ns = ts_now_ns();
      in->s15_ticks = nv_vkd_slot15_busy_ticks();
      in->had_qwait = (uint8_t)__atomic_exchange_n(&g_ts_pending_qwait, 0U, __ATOMIC_ACQ_REL);
      for (uint32_t ci = 0; ci < count; ci++) {
         for (struct d3d12_cl_sh *p = g_cl_sh_tab[sh_cl_bk(hs[ci])]; p; p = p->next) {
            if (p->cl_handle == hs[ci]) {
               in->draw += p->cnt_draw; in->ind += p->cnt_ind; in->disp += p->cnt_disp;
               in->cubin += p->cnt_cubin; in->cbv += p->cnt_cbv; in->copy += p->cnt_copy;
               break;
            }
         }
      }
      ID3D12GraphicsCommandList_Reset(g_ts_pre[si], g_ts_alloc, NULL);
      ID3D12GraphicsCommandList_EndQuery(g_ts_pre[si], g_ts_qh, D3D12_QUERY_TYPE_TIMESTAMP, si * 2U);
      ID3D12GraphicsCommandList_Close(g_ts_pre[si]);
      ID3D12GraphicsCommandList_Reset(g_ts_post[si], g_ts_alloc, NULL);
      ID3D12GraphicsCommandList_EndQuery(g_ts_post[si], g_ts_qh, D3D12_QUERY_TYPE_TIMESTAMP, si * 2U + 1U);
      ID3D12GraphicsCommandList_Close(g_ts_post[si]);
      uint32_t extra = sl ? 3U : 2U;
      ID3D12CommandList *stk_ts[36];
      ID3D12CommandList **ts_sub = (count + extra <= 36U) ? stk_ts : malloc((size_t)(count + extra) * sizeof(*ts_sub));
      uint32_t idx = 0;
      ts_sub[idx++] = (ID3D12CommandList *)g_ts_pre[si];
      if (sl) ts_sub[idx++] = (ID3D12CommandList *)sl->cl;
      memcpy(&ts_sub[idx], cls, (size_t)count * sizeof(*cls));
      idx += count;
      ts_sub[idx++] = (ID3D12CommandList *)g_ts_post[si];
      ID3D12CommandQueue_ExecuteCommandLists((ID3D12CommandQueue *)(uintptr_t)q_h, idx, ts_sub);
      if (ts_sub != stk_ts) free(ts_sub);
   } else if (sl) {
      ID3D12CommandList *stk_sub[34];
      ID3D12CommandList **sub = (count + 1U <= 34U) ? stk_sub : malloc((size_t)(count + 1U) * sizeof(*sub));
      sub[0] = (ID3D12CommandList *)sl->cl;
      memcpy(&sub[1], cls, (size_t)count * sizeof(*cls));
      ID3D12CommandQueue_ExecuteCommandLists((ID3D12CommandQueue *)(uintptr_t)q_h, count + 1U, sub);
      if (sub != stk_sub) free(sub);
   } else {
      ID3D12CommandQueue_ExecuteCommandLists((ID3D12CommandQueue *)(uintptr_t)q_h, count, cls);
   }

   /* Step 6: Batch per-queue fence signals (1 per 8 submits) for sl slot reuse + zombie reaping */
   if (qs && qs->q_idx < 2U && (sl || g_sh_active_cnt > 0)) {
      if (!qs->fence && qs->dev_handle) {
         ID3D12Device14_CreateFence((ID3D12Device14 *)(uintptr_t)qs->dev_handle, 0,
                                    D3D12_FENCE_FLAG_NONE, &IID_ID3D12Fence, (void **)&qs->fence);
      }
      if (qs->fence) {
         uint64_t fv = qs->seq + 1ULL;
         if (!sl) qs->next_slot++;
         if ((qs->next_slot & 7U) == 0U) {
            qs->seq = fv;
            qs->has_unsignaled_exec = false;
            ID3D12CommandQueue_Signal((ID3D12CommandQueue *)(uintptr_t)q_h, qs->fence, fv);
         } else {
            qs->has_unsignaled_exec = true;
         }
         if (sl) sl->fence_val = fv;
         uint32_t qslot = qs->q_slot;
         if (qslot < D3D12_MAX_QUEUES) {
            for (uint32_t ai = 0; ai < g_sh_active_cnt; ai++)
               g_sh_active_tab[ai]->last_q_seq[qslot] = fv;
         }
      }
   }
   if (g_up_zombies) sh_reap_zombies_locked();
   pthread_rwlock_unlock(&g_up_rwl);
}

static inline uint64_t d3d_cntvct(void) {
#if defined(__aarch64__)
   uint64_t v;
   __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
   return v;
#else
   return 0;
#endif
}

static inline uint64_t d3d_cntfrq(void) {
#if defined(__aarch64__)
   uint64_t v;
   __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
   return v ? v : 24000000ULL;
#else
   return 24000000ULL;
#endif
}

static void sh_flush_qs_locked(struct d3d12_q_sh *qs) {
   if (!qs || (qs->pend_cnt == 0 && qs->pend_sig_cnt == 0)) return;
   uint32_t n = qs->pend_cnt;
   uint32_t ns = qs->pend_sig_cnt;
   qs->pend_cnt = 0;
   qs->pend_work = 0;
   qs->pend_sig_cnt = 0;
   qs->first_pend_tick = 0;
   __atomic_fetch_sub(&g_q_pend_total, n + ns, __ATOMIC_RELEASE);
   if (n > 0) {
      ID3D12CommandList *cls[D3D12_Q_COAL_MAX];
      for (uint32_t i = 0; i < n; i++) cls[i] = (ID3D12CommandList *)(uintptr_t)qs->pend_hs[i];
      __atomic_fetch_add(&g_q_submits_actual, 1, __ATOMIC_RELAXED);
      if (n > 1U) __atomic_fetch_add(&g_q_coal_saved, n - 1U, __ATOMIC_RELAXED);
      sh_queue_exec(qs->q_handle, n, qs->pend_hs, cls);
#if D3D12_PROFILE_SLOW_SUBMIT
      prof_on_exec(qs->q_handle, n, qs->pend_hs);
#endif
   }
   for (uint32_t i = 0; i < ns; i++) {
#if D3D12_PROFILE_SLOW_SUBMIT
      prof_on_q_sig(qs->q_handle, qs->pend_sigs[i].fence_handle, qs->pend_sigs[i].value);
#endif
      ID3D12CommandQueue_Signal((ID3D12CommandQueue *)(uintptr_t)qs->q_handle,
                                (ID3D12Fence *)(uintptr_t)qs->pend_sigs[i].fence_handle,
                                qs->pend_sigs[i].value);
   }
}

static uint32_t g_multiring_seen = 0;

void d3d12_vkd_note_multiring(void) {
   if (__builtin_expect(!__atomic_load_n(&g_multiring_seen, __ATOMIC_RELAXED), 0)) {
      if (__atomic_exchange_n(&g_multiring_seen, 1U, __ATOMIC_ACQ_REL) == 0U)
         d3d12_vkd_flush_pending_queues();
   }
}

void d3d12_vkd_flush_pending_queues(void) {
   if (__builtin_expect(__atomic_load_n(&g_q_pend_total, __ATOMIC_ACQUIRE) == 0, 1)) return;
   pthread_mutex_lock(&g_qcoal_mtx);
   for (uint32_t i = 0; i < g_q_sh_cnt; i++) {
      if (g_q_sh_tab[i]->pend_cnt > 0 || g_q_sh_tab[i]->pend_sig_cnt > 0)
         sh_flush_qs_locked(g_q_sh_tab[i]);
   }
   pthread_mutex_unlock(&g_qcoal_mtx);
}

static inline void sh_flush_aged_pending_queues(void) {
   if (__builtin_expect(__atomic_load_n(&g_q_pend_total, __ATOMIC_RELAXED) == 0U, 1)) return;
   const uint64_t now = d3d_cntvct();
   const uint64_t max_age = d3d_cntfrq() / 5000ULL; /* 200 us max coalesce hold */
   pthread_mutex_lock(&g_qcoal_mtx);
   for (uint32_t i = 0; i < g_q_sh_cnt; i++) {
      struct d3d12_q_sh *qs = g_q_sh_tab[i];
      if ((qs->pend_cnt > 0 || qs->pend_sig_cnt > 0) &&
          (qs->first_pend_tick == 0ULL || (now - qs->first_pend_tick) >= max_age))
         sh_flush_qs_locked(qs);
   }
   pthread_mutex_unlock(&g_qcoal_mtx);
}

static void sh_flush_queue_handle(uint64_t q_h) {
   if (__builtin_expect(__atomic_load_n(&g_q_pend_total, __ATOMIC_ACQUIRE) == 0, 1)) return;
   pthread_mutex_lock(&g_qcoal_mtx);
   for (uint32_t i = 0; i < g_q_sh_cnt; i++) {
      if (g_q_sh_tab[i]->q_handle == q_h) {
         if (g_q_sh_tab[i]->pend_cnt > 0 || g_q_sh_tab[i]->pend_sig_cnt > 0)
            sh_flush_qs_locked(g_q_sh_tab[i]);
         break;
      }
   }
   pthread_mutex_unlock(&g_qcoal_mtx);
}

static void sh_flush_if_cl_pending(uint64_t cl_h) {
   if (__builtin_expect(__atomic_load_n(&g_q_pend_total, __ATOMIC_ACQUIRE) == 0, 1)) return;
   pthread_mutex_lock(&g_qcoal_mtx);
   for (uint32_t i = 0; i < g_q_sh_cnt; i++) {
      struct d3d12_q_sh *qs = g_q_sh_tab[i];
      for (uint32_t j = 0; j < qs->pend_cnt; j++) {
         if (qs->pend_hs[j] == cl_h) {
            sh_flush_qs_locked(qs);
            break;
         }
      }
   }
   pthread_mutex_unlock(&g_qcoal_mtx);
}

static void sh_queue_exec_coalesced(uint64_t q_h, uint32_t count, const uint64_t *hs) {
   if (count == 0) return;
   pthread_mutex_lock(&g_qcoal_mtx);
   struct d3d12_q_sh *qs = NULL;
   for (uint32_t i = 0; i < g_q_sh_cnt; i++) {
      if (g_q_sh_tab[i]->q_handle == q_h) { qs = g_q_sh_tab[i]; break; }
   }
   if (qs && count <= D3D12_Q_COAL_MAX && !__atomic_load_n(&g_multiring_seen, __ATOMIC_ACQUIRE)) {
      /* Never append post-Signal command lists ahead of already-queued pend_sigs[]! */
      if (qs->pend_sig_cnt > 0 || qs->pend_cnt + count > D3D12_Q_COAL_MAX)
         sh_flush_qs_locked(qs);
      bool was_empty = (qs->pend_cnt == 0 && qs->pend_sig_cnt == 0);
      uint32_t batch_work = 0;
      for (uint32_t i = 0; i < count; i++) {
         qs->pend_hs[qs->pend_cnt++] = hs[i];
         struct d3d12_cl_sh *cs = sh_cl_lookup_fast(hs[i]);
         batch_work += cs ? cs->work_ops : 32U;
      }
      qs->pend_work += batch_work;
      if (was_empty) qs->first_pend_tick = d3d_cntvct();
      __atomic_fetch_add(&g_q_pend_total, count, __ATOMIC_RELEASE);
      /* Coalesce micro-submits (< 96 draws/dispatches, < 4 CLs), but kick real GPU passes
       * immediately so an idle GPU never stalls waiting for future CLs to finish replaying! */
      if (qs->pend_work >= 96U || qs->pend_cnt >= 4U)
         sh_flush_qs_locked(qs);
      pthread_mutex_unlock(&g_qcoal_mtx);
      return;
   }
   if (qs && (qs->pend_cnt > 0 || qs->pend_sig_cnt > 0)) sh_flush_qs_locked(qs);
   ID3D12CommandList *stk[64];
   ID3D12CommandList **cls = (count <= 64U) ? stk : malloc((size_t)count * sizeof(*cls));
   if (!cls) {
      pthread_mutex_unlock(&g_qcoal_mtx);
      return;
   }
   for (uint32_t i = 0; i < count; i++) cls[i] = (ID3D12CommandList *)(uintptr_t)hs[i];
   __atomic_fetch_add(&g_q_submits_actual, 1, __ATOMIC_RELAXED);
   sh_queue_exec(q_h, count, hs, cls);
#if D3D12_PROFILE_SLOW_SUBMIT
   prof_on_exec(q_h, count, hs);
#endif
   pthread_mutex_unlock(&g_qcoal_mtx);
   if (cls != stk) free(cls);
}

static void sh_queue_signal_coalesced(uint64_t q_h, uint64_t fence_h, uint64_t val) {
   pthread_mutex_lock(&g_qcoal_mtx);
   struct d3d12_q_sh *qs = NULL;
   for (uint32_t i = 0; i < g_q_sh_cnt; i++) {
      if (g_q_sh_tab[i]->q_handle == q_h) { qs = g_q_sh_tab[i]; break; }
   }
   if (!qs || !fence_h || __atomic_load_n(&g_multiring_seen, __ATOMIC_ACQUIRE)) {
      if (qs && (qs->pend_cnt > 0 || qs->pend_sig_cnt > 0)) sh_flush_qs_locked(qs);
      pthread_mutex_unlock(&g_qcoal_mtx);
#if D3D12_PROFILE_SLOW_SUBMIT
      prof_on_q_sig(q_h, fence_h, val);
#endif
      ID3D12CommandQueue_Signal((ID3D12CommandQueue *)(uintptr_t)q_h,
                                (ID3D12Fence *)(uintptr_t)fence_h, val);
      return;
   }
   for (uint32_t i = 0; i < qs->pend_sig_cnt; i++) {
      if (qs->pend_sigs[i].fence_handle == fence_h) {
         if (val >= qs->pend_sigs[i].value) {
            /* Collapse monotonic fence advance to latest value, preserving signal order */
            for (uint32_t j = i; j + 1U < qs->pend_sig_cnt; j++)
               qs->pend_sigs[j] = qs->pend_sigs[j + 1U];
            qs->pend_sigs[qs->pend_sig_cnt - 1U].fence_handle = fence_h;
            qs->pend_sigs[qs->pend_sig_cnt - 1U].value = val;
            pthread_mutex_unlock(&g_qcoal_mtx);
            return;
         }
         /* Non-monotonic fence rewind: flush prior batch before queueing rewound value */
         sh_flush_qs_locked(qs);
         break;
      }
   }
   if (qs->pend_sig_cnt >= D3D12_Q_SIG_MAX)
      sh_flush_qs_locked(qs);
   if (qs->pend_cnt == 0 && qs->pend_sig_cnt == 0)
      qs->first_pend_tick = d3d_cntvct();
   qs->pend_sigs[qs->pend_sig_cnt].fence_handle = fence_h;
   qs->pend_sigs[qs->pend_sig_cnt].value = val;
   qs->pend_sig_cnt++;
   __atomic_fetch_add(&g_q_pend_total, 1U, __ATOMIC_RELEASE);
   pthread_mutex_unlock(&g_qcoal_mtx);
}

static void sh_queue_wait_coalesced(uint64_t q_h, uint64_t fence_h, uint64_t val) {
   if (!q_h || !fence_h) return;
   if (val == 0ULL) {
      __atomic_fetch_add(&g_q_wait_elided, 1ULL, __ATOMIC_RELAXED);
      return;
   }
   if (!__atomic_load_n(&g_multiring_seen, __ATOMIC_ACQUIRE)) {
      pthread_mutex_lock(&g_qcoal_mtx);
      struct d3d12_q_sh *target_qs = NULL;
      bool self_pend_any = false;
      bool self_pend_ge_val = false;
      bool other_pend_any = false;
      bool other_pend_le_val = false;
      for (uint32_t i = 0; i < g_q_sh_cnt; i++) {
         struct d3d12_q_sh *qs = g_q_sh_tab[i];
         if (qs->q_handle == q_h) target_qs = qs;
      }
      for (uint32_t i = 0; i < g_q_sh_cnt; i++) {
         struct d3d12_q_sh *qs = g_q_sh_tab[i];
         for (uint32_t k = 0; k < qs->pend_sig_cnt; k++) {
            if (qs->pend_sigs[k].fence_handle == fence_h) {
               uint64_t sv = qs->pend_sigs[k].value;
               if (qs == target_qs) {
                  self_pend_any = true;
                  if (sv >= val) self_pend_ge_val = true;
               } else {
                  other_pend_any = true;
                  if (sv <= val) other_pend_le_val = true;
               }
            }
         }
      }
      /* Case A: Same-queue monotonic self-wait (q_h itself queued Signal(fence_h, >= val)
       * and no other queue has pending signals on fence_h). A D3D12 queue executes in strict
       * FIFO order with itself, so flushing target_qs + calling Wait on itself only splits batches! */
      if (self_pend_ge_val && !other_pend_any) {
         if (target_qs && (target_qs->pend_cnt > 0 || target_qs->pend_sig_cnt > 0) &&
             (d3d_cntvct() - target_qs->first_pend_tick) >= (d3d_cntfrq() / 12500ULL))
            sh_flush_qs_locked(target_qs);
         pthread_mutex_unlock(&g_qcoal_mtx);
         __atomic_fetch_add(&g_q_wait_elided, 1ULL, __ATOMIC_RELAXED);
         return;
      }
      /* Case B: No pending signal <= val on any queue (even if another queue already queued
       * Signal(fence_h, val + 1) for a later step!). If GPU has already completed >= val, elide! */
      if (!other_pend_le_val && !self_pend_any) {
         uint64_t cur_v = ID3D12Fence_GetCompletedValue((ID3D12Fence *)(uintptr_t)fence_h);
         if (cur_v >= val) {
            if (target_qs && (target_qs->pend_cnt > 0 || target_qs->pend_sig_cnt > 0) &&
                (d3d_cntvct() - target_qs->first_pend_tick) >= (d3d_cntfrq() / 12500ULL))
               sh_flush_qs_locked(target_qs);
            pthread_mutex_unlock(&g_qcoal_mtx);
            __atomic_fetch_add(&g_q_wait_elided, 1ULL, __ATOMIC_RELAXED);
            return;
         }
      }
      /* Flush any queue with a pending signal on fence_h, plus target_qs itself
       * so prior work on q_h is not delayed behind Wait(fence_h, val). */
      for (uint32_t i = 0; i < g_q_sh_cnt; i++) {
         struct d3d12_q_sh *qs = g_q_sh_tab[i];
         if (qs == target_qs) continue;
         for (uint32_t k = 0; k < qs->pend_sig_cnt; k++) {
            if (qs->pend_sigs[k].fence_handle == fence_h) {
               sh_flush_qs_locked(qs);
               break;
            }
         }
      }
      if (target_qs && (target_qs->pend_cnt > 0 || target_qs->pend_sig_cnt > 0))
         sh_flush_qs_locked(target_qs);
      pthread_mutex_unlock(&g_qcoal_mtx);
   } else {
      d3d12_vkd_flush_pending_queues();
   }
   if (q_h == g_ts_q_h && g_ts_state == 1)
      __atomic_store_n(&g_ts_pending_qwait, 1U, __ATOMIC_RELEASE);
#if D3D12_PROFILE_SLOW_SUBMIT
   prof_on_q_wait(q_h, fence_h, val);
#endif
   ID3D12CommandQueue_Wait((ID3D12CommandQueue *)(uintptr_t)q_h,
                           (ID3D12Fence *)(uintptr_t)fence_h, val);
}

static HRESULT alloc_reset_wait_ready(ID3D12CommandAllocator *al) {
   if (!al) return S_OK;
   /* vkd3d-proton 3.2 ARM64 LP64: struct d3d12_command_allocator stores
    * LONG internal_refcount at byte offset +0xc (after vtbl + LONG refcount).
    * Zero-IPC sem_pool notifies the host of GPU fence completion in <2 us, so
    * multi-ring D3D12_OP_ALLOC_RESET on CMD_RING can arrive 10-200 us before
    * vkd3d-proton's guest fence_worker wakes from vkWaitSemaphores to run
    * vkd3d_waiting_fence_release_submission() (internal_refcount 2 -> 1).
    * If internal_refcount > 1, vkd3d-proton silently skips vkResetCommandPool()
    * and leaks VkCommandBuffer pushbuffers in guest ZONE_DMA32! Yield briefly
    * (bounded 15 ms cap) so fence_worker retires the completed submission first. */
   const volatile int32_t *iref = (const volatile int32_t *)((const uint8_t *)al + 0xc);
   if (__builtin_expect(__atomic_load_n(iref, __ATOMIC_ACQUIRE) > 1, 0)) {
      const uint64_t t0 = d3d_cntvct();
      const uint64_t max_ticks = (d3d_cntfrq() * 500ULL) / 1000ULL;
      uint32_t spins = 0;
      while (__atomic_load_n(iref, __ATOMIC_ACQUIRE) > 1) {
         if ((d3d_cntvct() - t0) >= max_ticks) break;
         if (spins < 64U) { __asm__ __volatile__("yield" ::: "memory"); }
         else if (spins < 512U) { sched_yield(); }
         else { struct timespec ts = { 0, 50000 }; nanosleep(&ts, NULL); }
         spins++;
      }
   }
   return ID3D12CommandAllocator_Reset(al);
}

static const char *d3d_op_name(uint32_t idx) {
   switch (0xD3120000U + idx) {
   case D3D12_OP_RELEASE_OBJ:        return "Release";
   case D3D12_OP_CHECK_FEATURE:      return "CheckFeat";
   case D3D12_OP_CREATE_COMMITTED_EX:return "CreateResEx";
   case D3D12_OP_CREATE_COMMITTED_RES:return "CreateRes";
   case D3D12_OP_CREATE_PLACED_RES:  return "CreatePlaced";
   case D3D12_OP_CREATE_PLACED_RES_ASYNC: return "PlacedAsync";
   case D3D12_OP_CREATE_COMMITTED_RES_ASYNC: return "CommitAsync";
   case D3D12_OP_COPY_DESC_BATCH:    return "CopyDescBat";
   case D3D12_OP_COPY_DESC_MULTI:    return "CopyDescMul";
   case D3D12_OP_CREATE_CBV_BATCH:   return "CreateCBVBat";
   case D3D12_OP_CREATE_SRV_BATCH:   return "CreateSRVBat";
   case D3D12_OP_DESC_STREAM:        return "DescStream";
   case D3D12_OP_CREATE_GFX_PSO_ASYNC:    return "GfxPSOAsync";
   case D3D12_OP_CREATE_COMP_PSO_ASYNC:   return "CmpPSOAsync";
   case D3D12_OP_CREATE_PSO_STREAM_ASYNC: return "StmPSOAsync";
   case D3D12_OP_CREATE_HEAP:        return "CreateHeap";
   case D3D12_OP_CREATE_FENCE:       return "CreateFence";
   case D3D12_OP_CREATE_DESC_HEAP:   return "CreateDHeap";
   case D3D12_OP_CREATE_GFX_PSO:     return "CreateGfxPSO";
   case D3D12_OP_CREATE_COMP_PSO:    return "CreateCompPSO";
   case D3D12_OP_CREATE_PSO_STREAM:  return "CreatePSOStm";
   case D3D12_OP_GET_RES_ALLOC_INFO: return "GetAllocInfo";
   case D3D12_OP_GET_COPYABLE_FP:    return "GetCopyFP";
   case D3D12_OP_RES_MAP:            return "ResMap";
   case D3D12_OP_RES_UNMAP:          return "ResUnmap";
   case D3D12_OP_ALLOC_RESET:        return "AllocReset";
   case D3D12_OP_FENCE_SIGNAL:       return "FenceSig";
   case D3D12_OP_FENCE_GET_VAL:      return "FenceGetVal";
   case D3D12_OP_QUEUE_EXEC:         return "QueueExec";
   case D3D12_OP_QUEUE_SIGNAL:       return "QueueSig";
   case D3D12_OP_QUEUE_WAIT:         return "QueueWait";
   case D3D12_OP_QUEUE_UPDATE_TILES: return "UpdateTiles";
   case D3D12_OP_SC_PRESENT:         return "Present";
   case D3D12_OP_EXT_GET_CUDA_TEX:   return "CudaTex";
   case D3D12_OP_EXT_GET_CUDA_SURF:  return "CudaSurf";
   case D3D12_OP_EXT_CREATE_UAV_CAP: return "CreateUAVCap";
   case D3D12_OP_EXT_GET_CUDA_MERGED:return "CudaMerged";
   case D3D12_OP_EXT_GET_CUDA_INDEP: return "CudaIndep";
   case D3D12_OP_EXT_VERIFY_OMM:     return "VerifyOMM";
   case D3D12_OP_CREATE_RTV:         return "CreateRTV";
   case D3D12_OP_CREATE_DSV:         return "CreateDSV";
   case D3D12_OP_CREATE_SRV:         return "CreateSRV";
   case D3D12_OP_CREATE_UAV:         return "CreateUAV";
   case D3D12_OP_CREATE_CBV:         return "CreateCBV";
   case D3D12_OP_COPY_DESCRIPTORS:   return "CopyDescs";
   case D3D12_OP_COPY_DESC_SIMPLE:   return "CopyDescSimp";
   case D3D12_OP_CL_BARRIER:         return "Barrier";
   case D3D12_OP_CL_OM_SET_RTS:      return "OMSetRTs";
   case D3D12_OP_CL_CLEAR_RTV:       return "ClearRTV";
   case D3D12_OP_CL_CLEAR_DSV:       return "ClearDSV";
   case D3D12_OP_CL_SET_GFX_RS:      return "SetGfxRS";
   case D3D12_OP_CL_SET_PSO:         return "SetPSO";
   case D3D12_OP_CL_IA_SET_VBS:      return "IASetVBs";
   case D3D12_OP_CL_IA_SET_IB:       return "IASetIB";
   case D3D12_OP_CL_DRAW_INST:       return "DrawInst";
   case D3D12_OP_CL_DRAW_IDX_INST:   return "DrawIdx";
   case D3D12_OP_CL_DISPATCH:        return "Dispatch";
   case D3D12_OP_CL_EXEC_INDIRECT:   return "ExecInd";
   case D3D12_OP_CL_SET_GFX_TABLE:   return "SetGfxTbl";
   case D3D12_OP_CL_SET_COMP_TABLE:  return "SetCmpTbl";
   case D3D12_OP_CL_SET_GFX_32CS:    return "SetGfx32Cs";
   case D3D12_OP_CL_SET_COMP_32CS:   return "SetCmp32Cs";
   case D3D12_OP_CL_SET_GFX_CBV:     return "SetGfxCBV";
   case D3D12_OP_CL_SET_COMP_CBV:    return "SetCmpCBV";
   case D3D12_OP_CL_LAUNCH_CUBIN:    return "LaunchCubin";
   case D3D12_OP_CL_SET_GFX_ROOT_BATCH:  return "SetGfxRootB";
   case D3D12_OP_CL_SET_COMP_ROOT_BATCH: return "SetCmpRootB";
   case D3D12_OP_CL_GFX_DRAW_PACK:       return "GfxDrawPack";
   case D3D12_OP_CL_DRAW_IDX_BATCH:      return "DrawIdxBat";
   case D3D12_OP_CL_EXEC_IND_BATCH:      return "ExecIndBat";
   case D3D12_OP_CL_COMP_DISPATCH_PACK:  return "CompDispPk";
   default: return NULL;
   }
}

static void dh_log_prof_5s(void);

void d3d12_vkd_log_prof_5s(void) {
   if (!d3d12_prof_enabled()) return;
   static uint64_t p_rpc[256], p_ticks[256], p_ring[512], p_pres = 0, p_pwt = 0;
   uint64_t dr[256], dt[256], drg[512];
   uint64_t tot_rpc = 0, tot_ring = 0;
   for (uint32_t i = 0; i < 256; i++) {
      uint64_t c = __atomic_load_n(&g_d3d_rpc_cnt[i], __ATOMIC_RELAXED);
      uint64_t t = __atomic_load_n(&g_d3d_rpc_ticks[i], __ATOMIC_RELAXED);
      dr[i] = c - p_rpc[i]; p_rpc[i] = c;
      dt[i] = t - p_ticks[i]; p_ticks[i] = t;
      tot_rpc += dr[i];
   }
   for (uint32_t i = 0; i < 512; i++) {
      uint64_t c = __atomic_load_n(&g_d3d_ring_cnt[i], __ATOMIC_RELAXED);
      drg[i] = c - p_ring[i]; p_ring[i] = c;
      tot_ring += drg[i];
   }
   uint64_t pc = __atomic_load_n(&g_d3d_pres_cnt, __ATOMIC_RELAXED);
   uint64_t pwt = __atomic_load_n(&g_d3d_pres_wait_ticks, __ATOMIC_RELAXED);
   uint64_t dpc = pc - p_pres; p_pres = pc;
   uint64_t dpwt = pwt - p_pwt; p_pwt = pwt;
   if (tot_rpc == 0 && tot_ring == 0 && dpc == 0) return;

   double t_to_us = 1000000.0 / (double)d3d_cntfrq();
   char rbuf[512]; size_t rpos = 0; rbuf[0] = '\0';
   bool used[256] = {0};
   for (int k = 0; k < 8; k++) {
      uint32_t bi = 0; uint64_t bv = 0;
      for (uint32_t i = 0; i < 256; i++) {
         if (!used[i] && dr[i] > bv) { bv = dr[i]; bi = i; }
      }
      if (bv == 0) break;
      used[bi] = true;
      const char *nm = d3d_op_name(bi);
      double avg_us = (double)dt[bi] * t_to_us / (double)bv;
      int n;
      if (nm) n = snprintf(rbuf + rpos, sizeof(rbuf) - rpos, "%s%s=%llu/s(%.0fus)", k ? " " : "", nm, (unsigned long long)(bv / 5), avg_us);
      else    n = snprintf(rbuf + rpos, sizeof(rbuf) - rpos, "%s0x%02x=%llu/s(%.0fus)", k ? " " : "", bi, (unsigned long long)(bv / 5), avg_us);
      if (n > 0 && rpos + (size_t)n < sizeof(rbuf)) rpos += (size_t)n;
   }
   char gbuf[384]; size_t gpos = 0; gbuf[0] = '\0';
   bool gused[512] = {0};
   for (int k = 0; k < 6; k++) {
      uint32_t bi = 0; uint64_t bv = 0;
      for (uint32_t i = 0; i < 512; i++) {
         if (!gused[i] && drg[i] > bv) { bv = drg[i]; bi = i; }
      }
      if (bv == 0) break;
      gused[bi] = true;
      const char *nm = d3d_op_name(bi);
      int n;
      if (nm) n = snprintf(gbuf + gpos, sizeof(gbuf) - gpos, "%s%s=%llu/s", k ? " " : "", nm, (unsigned long long)(bv / 5));
      else    n = snprintf(gbuf + gpos, sizeof(gbuf) - gpos, "%s0x%x=%llu/s", k ? " " : "", bi, (unsigned long long)(bv / 5));
      if (n > 0 && gpos + (size_t)n < sizeof(gbuf)) gpos += (size_t)n;
   }
   double pres_wait_us = dpc ? ((double)dpwt * t_to_us / (double)dpc) : 0.0;
   uint64_t dcub = drg[D3D12_OP_CL_LAUNCH_CUBIN - D3D12_OP_BASE];
   uint64_t dexec = drg[D3D12_OP_QUEUE_EXEC - D3D12_OP_BASE] + dr[D3D12_OP_QUEUE_EXEC - D3D12_OP_BASE];
   uint64_t dpas = drg[D3D12_OP_CREATE_PLACED_RES_ASYNC - D3D12_OP_BASE];
   static uint64_t p_coal = 0, p_sub = 0, p_qwe = 0;
   uint64_t c_coal = __atomic_load_n(&g_q_coal_saved, __ATOMIC_RELAXED);
   uint64_t c_sub = __atomic_load_n(&g_q_submits_actual, __ATOMIC_RELAXED);
   uint64_t c_qwe = __atomic_load_n(&g_q_wait_elided, __ATOMIC_RELAXED);
   uint64_t d_coal = c_coal - p_coal; p_coal = c_coal;
   uint64_t d_sub = c_sub - p_sub; p_sub = c_sub;
   uint64_t d_qwe = c_qwe - p_qwe; p_qwe = c_qwe;
   fprintf(stderr, "[d3d12-prof] pres=%.1f/s(wait=%.0fus) cubin=%llu/s exec=%llu/s(sub=%llu coal=%llu qwe=%llu) placed_async=%llu/s | rpc(%llu/s): %s | ring: %s\n",
           (double)dpc / 5.0, pres_wait_us,
           (unsigned long long)(dcub / 5), (unsigned long long)(dexec / 5),
           (unsigned long long)(d_sub / 5), (unsigned long long)(d_coal / 5),
           (unsigned long long)(d_qwe / 5),
           (unsigned long long)(dpas / 5),
           (unsigned long long)(tot_rpc / 5), rbuf, gbuf);

   /* Print 5s UPLOAD/GART usage summary */
   static uint64_t p_cbv=0, p_vb=0, p_ib=0, p_srv=0, p_ind=0, p_ccbv=0, p_csrv=0, p_ccnt=0, p_cbyt=0;
   static uint64_t p_cbvt=0, p_vbt=0, p_ibt=0, p_indt=0;
   uint64_t c_cbv = __atomic_load_n(&g_gart_cbv, __ATOMIC_RELAXED);
   uint64_t c_vb  = __atomic_load_n(&g_gart_vb, __ATOMIC_RELAXED);
   uint64_t c_ib  = __atomic_load_n(&g_gart_ib, __ATOMIC_RELAXED);
   uint64_t c_srv = __atomic_load_n(&g_gart_srv, __ATOMIC_RELAXED);
   uint64_t c_ind = __atomic_load_n(&g_gart_ind, __ATOMIC_RELAXED);
   uint64_t c_ccbv = __atomic_load_n(&g_gart_ccbv, __ATOMIC_RELAXED);
   uint64_t c_csrv = __atomic_load_n(&g_gart_csrv, __ATOMIC_RELAXED);
   uint64_t c_ccnt = __atomic_load_n(&g_gart_copy_cnt, __ATOMIC_RELAXED);
   uint64_t c_cbyt = __atomic_load_n(&g_gart_copy_bytes, __ATOMIC_RELAXED);
   uint64_t c_cbvt = __atomic_load_n(&g_gart_cbv_total, __ATOMIC_RELAXED);
   uint64_t c_vbt  = __atomic_load_n(&g_gart_vb_total, __ATOMIC_RELAXED);
   uint64_t c_ibt  = __atomic_load_n(&g_gart_ib_total, __ATOMIC_RELAXED);
   uint64_t c_indt = __atomic_load_n(&g_gart_ind_total, __ATOMIC_RELAXED);
   uint64_t d_cbv=c_cbv-p_cbv, d_vb=c_vb-p_vb, d_ib=c_ib-p_ib, d_srv=c_srv-p_srv, d_ind=c_ind-p_ind;
   uint64_t d_ccbv=c_ccbv-p_ccbv, d_csrv=c_csrv-p_csrv, d_ccnt=c_ccnt-p_ccnt, d_cbyt=c_cbyt-p_cbyt;
   uint64_t d_cbvt=c_cbvt-p_cbvt, d_vbt=c_vbt-p_vbt, d_ibt=c_ibt-p_ibt, d_indt=c_indt-p_indt;
   p_cbv=c_cbv; p_vb=c_vb; p_ib=c_ib; p_srv=c_srv; p_ind=c_ind; p_ccbv=c_ccbv; p_csrv=c_csrv; p_ccnt=c_ccnt; p_cbyt=c_cbyt;
   p_cbvt=c_cbvt; p_vbt=c_vbt; p_ibt=c_ibt; p_indt=c_indt;

   uint32_t up_cnt = 0, sh_uniq = 0;
   uint64_t up_tot_b = 0, sh_tot_b = 0;
   uint64_t top_hits[4] = {0}, top_sz[4] = {0}, top_span[4] = {0};
   pthread_rwlock_wrlock(&g_up_rwl);
   up_cnt = g_up_cnt;
   for (uint32_t i = 0; i < g_up_cnt; i++) {
      struct d3d12_up_rec *r = g_up_tab[i];
      up_tot_b += r->size;
      if (r->hits_shader > 0) {
         sh_uniq++;
         sh_tot_b += r->size;
         uint64_t sp = (r->max_off > r->min_off) ? (r->max_off - r->min_off) : 0;
         for (int k = 0; k < 4; k++) {
            if (r->hits_shader > top_hits[k]) {
               for (int m = 3; m > k; m--) { top_hits[m]=top_hits[m-1]; top_sz[m]=top_sz[m-1]; top_span[m]=top_span[m-1]; }
               top_hits[k] = r->hits_shader; top_sz[k] = r->size; top_span[k] = sp;
               break;
            }
         }
         r->hits_shader = 0; r->min_off = UINT64_MAX; r->max_off = 0;
      }
      r->hits_copy = 0; r->copy_bytes = 0;
   }
   pthread_rwlock_unlock(&g_up_rwl);
   static uint64_t p_sops = 0, p_sb = 0, p_ssub = 0, p_pchk = 0, p_pdir = 0;
   uint64_t c_sops = __atomic_load_n(&g_sh_copy_ops, __ATOMIC_RELAXED);
   uint64_t c_sb   = __atomic_load_n(&g_sh_copy_bytes, __ATOMIC_RELAXED);
   uint64_t c_ssub = __atomic_load_n(&g_sh_submits, __ATOMIC_RELAXED);
   uint64_t c_pchk = __atomic_load_n(&g_sh_pages_chk, __ATOMIC_RELAXED);
   uint64_t c_pdir = __atomic_load_n(&g_sh_pages_dirty, __ATOMIC_RELAXED);
   uint64_t d_sops = c_sops - p_sops; p_sops = c_sops;
   uint64_t d_sb   = c_sb   - p_sb;   p_sb   = c_sb;
   uint64_t d_ssub = c_ssub - p_ssub; p_ssub = c_ssub;
   uint64_t d_pchk = c_pchk - p_pchk; p_pchk = c_pchk;
   uint64_t d_pdir = c_pdir - p_pdir; p_pdir = c_pdir;
   uint64_t sh_al  = __atomic_load_n(&g_sh_alloc_cnt, __ATOMIC_RELAXED);
   static uint64_t p_ccbvt=0, p_csrvt=0, p_srvt=0, p_rtasup=0, p_ccrew=0, p_csrew=0, p_vbrew=0;
   uint64_t c_ccbvt = __atomic_load_n(&g_gart_ccbv_total, __ATOMIC_RELAXED);
   uint64_t c_csrvt = __atomic_load_n(&g_gart_csrv_total, __ATOMIC_RELAXED);
   uint64_t c_srvt  = __atomic_load_n(&g_gart_srv_total, __ATOMIC_RELAXED);
   uint64_t c_rtup  = __atomic_load_n(&g_gart_rtas_up, __ATOMIC_RELAXED);
   uint64_t c_ccrew = __atomic_load_n(&g_sh_ccbv_rew, __ATOMIC_RELAXED);
   uint64_t c_csrew = __atomic_load_n(&g_sh_csrv_rew, __ATOMIC_RELAXED);
   uint64_t c_vbrew = __atomic_load_n(&g_sh_vb_rew, __ATOMIC_RELAXED);
   uint64_t d_ccbvt = c_ccbvt - p_ccbvt; p_ccbvt = c_ccbvt;
   uint64_t d_csrvt = c_csrvt - p_csrvt; p_csrvt = c_csrvt;
   uint64_t d_srvt  = c_srvt  - p_srvt;  p_srvt  = c_srvt;
   uint64_t d_rtup  = c_rtup  - p_rtasup; p_rtasup = c_rtup;
   uint64_t d_ccrew = c_ccrew - p_ccrew; p_ccrew = c_ccrew;
   uint64_t d_csrew = c_csrew - p_csrew; p_csrew = c_csrew;
   uint64_t d_vbrew = c_vbrew - p_vbrew; p_vbrew = c_vbrew;
   fprintf(stderr, "[d3d12-gart] up_bufs=%u(%.1fMB) sh_uniq=%u(sz=%.1fMB) sh_vram=%llu sh_sub=%llu/s sl256=%llu/%llu sh_copy=%llu/s(%.1fMB/s) rew=(ccbv=%llu/s csrv=%llu/s vb=%llu/s) | rcbv=%llu/%llu ccbv=%llu/%llu vb=%llu/%llu ib=%llu/%llu rsrv=%llu/%llu csrv=%llu/%llu ind=%llu/%llu copy=%llu(%.1fMB/s) | vkmt_MB=[%.0f,%.0f,%.0f,%.0f]\n",
           up_cnt, (double)up_tot_b / (1024.0 * 1024.0),
           sh_uniq, (double)sh_tot_b / (1024.0 * 1024.0),
           (unsigned long long)sh_al, (unsigned long long)(d_ssub/5),
           (unsigned long long)(d_pdir/5), (unsigned long long)(d_pchk/5),
           (unsigned long long)(d_sops/5), (double)d_sb / (5.0 * 1024.0 * 1024.0),
           (unsigned long long)(d_ccrew/5), (unsigned long long)(d_csrew/5), (unsigned long long)(d_vbrew/5),
           (unsigned long long)(d_cbv/5), (unsigned long long)(d_cbvt/5),
           (unsigned long long)(d_ccbv/5), (unsigned long long)(d_ccbvt/5),
           (unsigned long long)(d_vb/5), (unsigned long long)(d_vbt/5),
           (unsigned long long)(d_ib/5), (unsigned long long)(d_ibt/5),
           (unsigned long long)(d_srv/5), (unsigned long long)(d_srvt/5),
           (unsigned long long)(d_csrv/5), (unsigned long long)(d_csrvt/5),
           (unsigned long long)(d_ind/5), (unsigned long long)(d_indt/5),
           (unsigned long long)(d_ccnt/5), (double)d_cbyt / (5.0 * 1024.0 * 1024.0),
           (double)__atomic_load_n(&g_vk_mt_bytes[0], __ATOMIC_RELAXED) / (1024.0 * 1024.0),
           (double)__atomic_load_n(&g_vk_mt_bytes[1], __ATOMIC_RELAXED) / (1024.0 * 1024.0),
           (double)__atomic_load_n(&g_vk_mt_bytes[2], __ATOMIC_RELAXED) / (1024.0 * 1024.0),
           (double)__atomic_load_n(&g_vk_mt_bytes[3], __ATOMIC_RELAXED) / (1024.0 * 1024.0));
   (void)d_rtup;
   if (top_hits[0] > 0) {
      fprintf(stderr, "[d3d12-gart-top] #0(%llu/s sz=%.1fMB span=%.1fMB) #1(%llu/s sz=%.1fMB span=%.1fMB) #2(%llu/s sz=%.1fMB span=%.1fMB) #3(%llu/s sz=%.1fMB span=%.1fMB)\n",
              (unsigned long long)(top_hits[0]/5), (double)top_sz[0]/(1024.0*1024.0), (double)top_span[0]/(1024.0*1024.0),
              (unsigned long long)(top_hits[1]/5), (double)top_sz[1]/(1024.0*1024.0), (double)top_span[1]/(1024.0*1024.0),
              (unsigned long long)(top_hits[2]/5), (double)top_sz[2]/(1024.0*1024.0), (double)top_span[2]/(1024.0*1024.0),
              (unsigned long long)(top_hits[3]/5), (double)top_sz[3]/(1024.0*1024.0), (double)top_span[3]/(1024.0*1024.0));
   }
   dh_log_prof_5s();
}

/* ============================================================================
 * Vulkan hook for vkd3d-proton:
 *  1) Routes HOST_VISIBLE vkAllocateMemory -> 1:1 DART CMA
 *  2) Shadows VK_EXT_descriptor_heap buffers in 672 GB/s GDDR7 VRAM!
 * ============================================================================ */
struct d3d12_cma_mem_rec {
   uint64_t handle;
   uint32_t slab_idx;
   uint32_t mt_idx;
   uint64_t sub_off;
   uint64_t aligned_sz;
   uint64_t orig_sz;
   bool     is_cma;
   struct d3d12_cma_mem_rec *next;
};

#define D3D12_MEM_BUCKETS 512U
static pthread_mutex_t           g_d3d_mem_mtx = PTHREAD_MUTEX_INITIALIZER;
static struct d3d12_cma_mem_rec *g_d3d_mem_tab[D3D12_MEM_BUCKETS];

static PFN_vkGetInstanceProcAddr g_vk_gipa = NULL;
static PFN_vkCreateInstance      g_vk_create_inst = NULL;
static PFN_vkCreateDevice        g_vk_create_dev = NULL;
static PFN_vkDestroyDevice       g_vk_destroy_dev = NULL;
static PFN_vkGetDeviceProcAddr   g_vk_gdpa = NULL;
static PFN_vkEnumerateDeviceExtensionProperties g_vk_enum_dev_exts = NULL;
static PFN_vkGetPhysicalDeviceMemoryProperties  g_vk_get_mp = NULL;
static PFN_vkGetPhysicalDeviceMemoryProperties2 g_vk_get_mp2 = NULL;
static PFN_vkGetPhysicalDeviceQueueFamilyProperties g_vk_get_qfp = NULL;
static PFN_vkAllocateMemory      g_vk_alloc_mem = NULL;
static PFN_vkFreeMemory          g_vk_free_mem = NULL;
static PFN_vkGetMemoryHostPointerPropertiesEXT g_vk_get_hpp = NULL;
static PFN_vkCreateBuffer        g_vk_create_buf = NULL;
static PFN_vkDestroyBuffer       g_vk_destroy_buf = NULL;
static PFN_vkGetBufferMemoryRequirements g_vk_get_buf_mr = NULL;
static PFN_vkBindBufferMemory    g_vk_bind_buf_mem = NULL;
static PFN_vkBindBufferMemory2   g_vk_bind_buf_mem2 = NULL;
static PFN_vkMapMemory           g_vk_map_mem = NULL;
static PFN_vkUnmapMemory         g_vk_unmap_mem = NULL;
static PFN_vkGetBufferDeviceAddress g_vk_get_bda = NULL;
static PFN_vkGetDeviceQueue      g_vk_get_dev_q = NULL;
static PFN_vkGetDeviceQueue2     g_vk_get_dev_q2 = NULL;
static PFN_vkQueueSubmit2        g_vk_qsubmit2 = NULL;
static PFN_vkWriteResourceDescriptorsEXT g_vk_write_res_desc = NULL;
static PFN_vkWriteSamplerDescriptorsEXT  g_vk_write_smp_desc = NULL;
static PFN_vkCreateCommandPool   g_vk_create_cpool = NULL;
static PFN_vkDestroyCommandPool  g_vk_destroy_cpool = NULL;
static PFN_vkCreateImage         g_vk_create_img = NULL;
static PFN_vkCreateImageView     g_vk_create_iv = NULL;
static PFN_vkDestroyImageView    g_vk_destroy_iv = NULL;
static PFN_vkCreateShaderModule  g_vk_create_sm = NULL;
static PFN_vkDestroyShaderModule g_vk_destroy_sm = NULL;
static PFN_vkCreateDescriptorSetLayout g_vk_create_dsl = NULL;
static PFN_vkDestroyDescriptorSetLayout g_vk_destroy_dsl = NULL;
static PFN_vkCreatePipelineLayout g_vk_create_pl = NULL;
static PFN_vkDestroyPipelineLayout g_vk_destroy_pl = NULL;
static PFN_vkCreateComputePipelines g_vk_create_cpipes = NULL;
static PFN_vkDestroyPipeline     g_vk_destroy_pipe = NULL;
static PFN_vkCreateDescriptorPool g_vk_create_dpool = NULL;
static PFN_vkDestroyDescriptorPool g_vk_destroy_dpool = NULL;
static PFN_vkAllocateDescriptorSets g_vk_alloc_dsets = NULL;
static PFN_vkUpdateDescriptorSets g_vk_update_dsets = NULL;
static PFN_vkCmdBindPipeline     g_vk_cmd_bind_pipe = NULL;
static PFN_vkCmdBindDescriptorSets g_vk_cmd_bind_dsets = NULL;
static PFN_vkCmdPushConstants    g_vk_cmd_push_const = NULL;
static PFN_vkCmdDispatch         g_vk_cmd_dispatch = NULL;

/* Thread-local capture hooks for swapchain 2:1 YCoCg422 Vulkan compute pack */
static __thread VkImage         *g_sc_cap_img = NULL;
static __thread VkFormat        *g_sc_cap_img_fmt = NULL;
static __thread VkBuffer        *g_sc_cap_buf = NULL;
static __thread VkCommandBuffer *g_sc_cap_end_cb = NULL;
static VkDevice                  g_sc_pack_dev = VK_NULL_HANDLE;
static uint32_t                  g_sc_pack_fam = UINT32_MAX;

struct sc_cb_swap { VkCommandBuffer orig_cb; VkCommandBuffer repl_cb; };
static pthread_mutex_t           g_sc_swap_mtx = PTHREAD_MUTEX_INITIALIZER;
#define SC_CB_SWAPS_MAX 64U
static struct sc_cb_swap         g_sc_cb_swaps[SC_CB_SWAPS_MAX];
static uint32_t                  g_sc_cb_swap_cnt = 0;

static void sc_cb_swap_add(VkCommandBuffer orig_cb, VkCommandBuffer repl_cb) {
   if (!orig_cb || !repl_cb) return;
   pthread_mutex_lock(&g_sc_swap_mtx);
   if (g_sc_cb_swap_cnt < SC_CB_SWAPS_MAX) {
      g_sc_cb_swaps[g_sc_cb_swap_cnt].orig_cb = orig_cb;
      g_sc_cb_swaps[g_sc_cb_swap_cnt].repl_cb = repl_cb;
      __atomic_store_n(&g_sc_cb_swap_cnt, g_sc_cb_swap_cnt + 1U, __ATOMIC_RELEASE);
   }
   pthread_mutex_unlock(&g_sc_swap_mtx);
}

static void sc_cb_swap_remove(VkCommandBuffer orig_cb) {
   if (!orig_cb) return;
   pthread_mutex_lock(&g_sc_swap_mtx);
   for (uint32_t i = 0; i < g_sc_cb_swap_cnt; i++) {
      if (g_sc_cb_swaps[i].orig_cb == orig_cb) {
         uint32_t last = g_sc_cb_swap_cnt - 1U;
         g_sc_cb_swaps[i] = g_sc_cb_swaps[last];
         __atomic_store_n(&g_sc_cb_swap_cnt, last, __ATOMIC_RELEASE);
         break;
      }
   }
   pthread_mutex_unlock(&g_sc_swap_mtx);
}
static PFN_vkAllocateCommandBuffers g_vk_alloc_cbs = NULL;
static PFN_vkBeginCommandBuffer  g_vk_begin_cb = NULL;
static PFN_vkEndCommandBuffer    g_vk_end_cb = NULL;
static PFN_vkResetCommandBuffer  g_vk_reset_cb = NULL;
static PFN_vkCmdCopyBuffer       g_vk_cmd_copy_buf = NULL;
static PFN_vkCmdUpdateBuffer     g_vk_cmd_update_buf = NULL;
static PFN_vkCmdFillBuffer       g_vk_cmd_fill_buf = NULL;
static PFN_vkCmdPipelineBarrier2 g_vk_cmd_bar2 = NULL;
static PFN_vkCreateSemaphore     g_vk_create_sem = NULL;
static PFN_vkDestroySemaphore    g_vk_destroy_sem = NULL;
static PFN_vkGetSemaphoreCounterValue g_vk_get_sem_val = NULL;
static PFN_vkWaitSemaphores      g_vk_wait_sems = NULL;

static VkInstance                g_vk_inst = VK_NULL_HANDLE;
static VkPhysicalDeviceMemoryProperties g_vk_mp;
static bool                      g_vk_mp_valid = false;
static bool                      g_vk_ext_host = false;
static VkQueueFlags              g_vk_qfam_flags[32];
static uint32_t                  g_vk_qfam_cnt = 0;

/* ---- Transparent GDDR7 VRAM Shadowing V2 for VK_EXT_descriptor_heap ----
 * 32-byte exact descriptor granularity (2-level summary bitmap, zero false sharing)
 * + dedicated private TRANSFER (hardware Copy Engine) VkQueue so DIRECT & ASYNC_COMPUTE
 * never head-of-line block each other or stall behind long graphics/compute passes. */
#define DH_MAX_HEAPS  256U
#define DH_MAX_QUEUES 64U
#define DH_Q_CBS      64U
#define DH_GRAN_SHIFT 5U  /* 32-byte exact descriptor granularity (zero false sharing!) */

struct dh_vram_heap {
   bool            active;
   bool            need_zero_init;
   bool            is_virtual;
   VkDevice        dev;
   VkBuffer        host_buf;
   VkBuffer        vram_buf;
   VkDeviceMemory  host_mem;
   VkDeviceMemory  vram_mem;
   VkDeviceAddress vram_va;
   void           *virt_cpu;
   uint64_t        size;
   uint64_t        cpu_start;
   uint64_t        cpu_end;
   uint32_t        n_slots;
   uint32_t        n_words;
   uint32_t        n_sum;
   uint32_t        dirty_any;
   uint64_t       *dirty_bits;
   uint64_t       *dirty_sum;
   VkBufferCopy   *pre_regs;
   uint32_t        pre_cnt;
   uint32_t        pre_cap;
   uint64_t        pre_slots;
   uint64_t        pre_bytes;
};

struct dh_q_state {
   bool            active;
   VkDevice        dev;
   VkQueue         queue;
   uint32_t        family;
   bool            is_gfx_or_comp;
   VkCommandPool   pool;
   VkCommandBuffer cbs[DH_Q_CBS];
   uint64_t        cb_seq[DH_Q_CBS];
   VkSemaphore     done_sem;
   uint64_t        seq;
   uint32_t        next_cb;
   uint64_t        seen_dh_val;
   pthread_mutex_t submit_mtx;
};

static pthread_mutex_t    g_vk_unreg_q_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t    g_dh_mtx = PTHREAD_MUTEX_INITIALIZER;
static struct dh_vram_heap g_dh_tab[DH_MAX_HEAPS];
static uint32_t           g_dh_hwm = 0;
static struct dh_q_state  g_dh_qs[DH_MAX_QUEUES];
static uint32_t           g_dh_q_cnt = 0;
static VkDevice           g_dh_sync_dev = VK_NULL_HANDLE;
static VkSemaphore        g_dh_sync_sem = VK_NULL_HANDLE;
static uint64_t           g_dh_sync_val = 0;
static VkQueue            g_dh_last_writer_q = VK_NULL_HANDLE;
static VkDevice           g_dh_xfer_dev = VK_NULL_HANDLE;
static VkQueue            g_dh_xfer_q = VK_NULL_HANDLE;
static uint32_t           g_dh_xfer_fam = UINT32_MAX;
static VkCommandPool      g_dh_xfer_pool = VK_NULL_HANDLE;
static VkCommandBuffer    g_dh_xfer_cbs[DH_Q_CBS];
static uint64_t           g_dh_xfer_cb_seq[DH_Q_CBS];
static uint32_t           g_dh_xfer_next_cb = 0;
static uint32_t           g_dh_qfam_list[8];
static uint32_t           g_dh_qfam_cnt = 0;
static uint32_t           g_dh_inc[4] = { 32U, 32U, 32U, 32U };
static int                g_dh_shadow_en = -1;
static int64_t            g_dh_virt_thresh = -1;
static VkDevice           g_dh_stage_dev = VK_NULL_HANDLE;
static VkBuffer           g_dh_stage_buf = VK_NULL_HANDLE;
static VkDeviceMemory     g_dh_stage_mem = VK_NULL_HANDLE;
static void              *g_dh_stage_ptr = NULL;
#define DH_STAGE_BYTES    (4U << 20) /* 4 MiB reusable staging buffer for bulk virtual DH uploads */
static uint64_t           g_dh_stat_syncs = 0, g_dh_stat_slots = 0, g_dh_stat_bytes = 0, g_dh_stat_ops = 0;

static inline bool dh_shadow_enabled(void) {
   if (g_dh_shadow_en < 0) {
      const char *e = getenv("NV_D3D12_SHADOW_DH");
      g_dh_shadow_en = (e && e[0] == '0') ? 0 : 1;
      fprintf(stderr, "[d3d12-vkd] VK_EXT_descriptor_heap GDDR7 VRAM shadowing V2 (32B+CE): %s\n",
              g_dh_shadow_en ? "ENABLED" : "DISABLED");
   }
   return g_dh_shadow_en != 0;
}

static inline uint64_t dh_virt_thresh_bytes(void) {
   if (g_dh_virt_thresh < 0) {
      const char *e = getenv("NV_D3D12_DH_VIRT_THRESH_MB");
      g_dh_virt_thresh = (e && e[0]) ? ((int64_t)strtoull(e, NULL, 10) << 20) : (int64_t)(64ULL << 20);
   }
   return (uint64_t)g_dh_virt_thresh;
}

static inline void dh_mark_dirty_heap(struct dh_vram_heap *h, uint64_t ptr, uint64_t len) {
   uint64_t off = ptr - h->cpu_start;
   uint64_t end = off + len;
   if (end > h->size) end = h->size;
   uint32_t s0 = (uint32_t)(off >> DH_GRAN_SHIFT);
   uint32_t s1 = (uint32_t)((end - 1ULL) >> DH_GRAN_SHIFT);
   if (s1 >= h->n_slots) s1 = h->n_slots - 1U;
   uint32_t w0 = s0 >> 6;
   uint32_t w1 = s1 >> 6;
   uint32_t cur_sw = w0 >> 6;
   uint64_t cur_sm = 0ULL;
   for (uint32_t w = w0; w <= w1; w++) {
      uint32_t b0 = (w == w0) ? (s0 & 63U) : 0U;
      uint32_t b1 = (w == w1) ? (s1 & 63U) : 63U;
      uint64_t bm = ((~0ULL) >> (63U - (b1 - b0))) << b0;
      __atomic_fetch_or(&h->dirty_bits[w], bm, __ATOMIC_RELEASE);
      uint32_t sw = w >> 6;
      if (sw != cur_sw) {
         __atomic_fetch_or(&h->dirty_sum[cur_sw], cur_sm, __ATOMIC_RELEASE);
         cur_sw = sw;
         cur_sm = 0ULL;
      }
      cur_sm |= (1ULL << (w & 63U));
   }
   __atomic_fetch_or(&h->dirty_sum[cur_sw], cur_sm, __ATOMIC_RELEASE);
   __atomic_store_n(&h->dirty_any, 1U, __ATOMIC_SEQ_CST);
}

static inline bool dh_range_overlaps_dirty(uint64_t ptr, uint64_t len) {
   if (!ptr || !len) return false;
   static __thread uint32_t dh_ov_mru = 0;
   uint32_t n = __atomic_load_n(&g_dh_hwm, __ATOMIC_ACQUIRE);
   struct dh_vram_heap *hit = NULL;
   if (__builtin_expect(dh_ov_mru < n, 1)) {
      struct dh_vram_heap *h = &g_dh_tab[dh_ov_mru];
      if (__atomic_load_n(&h->active, __ATOMIC_ACQUIRE)) {
         uint64_t cs = __atomic_load_n(&h->cpu_start, __ATOMIC_ACQUIRE);
         uint64_t ce = __atomic_load_n(&h->cpu_end, __ATOMIC_ACQUIRE);
         if (cs && ptr >= cs && ptr < ce) hit = h;
      }
   }
   if (!hit) {
      for (uint32_t i = 0; i < n; i++) {
         struct dh_vram_heap *h = &g_dh_tab[i];
         if (!__atomic_load_n(&h->active, __ATOMIC_ACQUIRE)) continue;
         uint64_t cs = __atomic_load_n(&h->cpu_start, __ATOMIC_ACQUIRE);
         uint64_t ce = __atomic_load_n(&h->cpu_end, __ATOMIC_ACQUIRE);
         if (cs && ptr >= cs && ptr < ce) { dh_ov_mru = i; hit = h; break; }
      }
   }
   if (!hit) return false;
   if (!__atomic_load_n(&hit->dirty_any, __ATOMIC_RELAXED) && hit->pre_cnt == 0U)
      return false;
   uint64_t off = ptr - hit->cpu_start;
   uint64_t end = off + len;
   if (end > hit->size) end = hit->size;
   uint32_t s0 = (uint32_t)(off >> DH_GRAN_SHIFT);
   uint32_t s1 = (uint32_t)((end - 1ULL) >> DH_GRAN_SHIFT);
   if (s1 >= hit->n_slots) s1 = hit->n_slots - 1U;
   uint32_t w0 = s0 >> 6;
   uint32_t w1 = s1 >> 6;
   for (uint32_t w = w0; w <= w1; w++) {
      uint32_t b0 = (w == w0) ? (s0 & 63U) : 0U;
      uint32_t b1 = (w == w1) ? (s1 & 63U) : 63U;
      uint64_t bm = ((~0ULL) >> (63U - (b1 - b0))) << b0;
      if (__atomic_load_n(&hit->dirty_bits[w], __ATOMIC_RELAXED) & bm)
         return true;
   }
   return hit->pre_cnt > 0U;
}

static inline void dh_flush_pending_if_overwriting(uint64_t ptr, uint64_t len) {
   if (__builtin_expect(__atomic_load_n(&g_q_pend_total, __ATOMIC_ACQUIRE) != 0U, 0)) {
      if (dh_range_overlaps_dirty(ptr, len))
         d3d12_vkd_flush_pending_queues();
   }
}

static bool dh_has_any_dirty_fast(void) {
   uint32_t n = __atomic_load_n(&g_dh_hwm, __ATOMIC_ACQUIRE);
   for (uint32_t i = 0; i < n; i++) {
      struct dh_vram_heap *h = &g_dh_tab[i];
      if (__atomic_load_n(&h->active, __ATOMIC_RELAXED) &&
          __atomic_load_n(&h->dirty_any, __ATOMIC_RELAXED) != 0U)
         return true;
   }
   return false;
}

static inline void dh_mark_dirty(uint64_t ptr, uint64_t len) {
   if (!ptr || !len) return;
   static __thread uint32_t dh_mru = 0;
   uint32_t n = __atomic_load_n(&g_dh_hwm, __ATOMIC_ACQUIRE);
   if (__builtin_expect(dh_mru < n, 1)) {
      struct dh_vram_heap *h = &g_dh_tab[dh_mru];
      if (__atomic_load_n(&h->active, __ATOMIC_ACQUIRE)) {
         uint64_t cs = __atomic_load_n(&h->cpu_start, __ATOMIC_ACQUIRE);
         uint64_t ce = __atomic_load_n(&h->cpu_end, __ATOMIC_ACQUIRE);
         if (cs && ptr >= cs && ptr < ce) {
            dh_mark_dirty_heap(h, ptr, len);
            return;
         }
      }
   }
   for (uint32_t i = 0; i < n; i++) {
      struct dh_vram_heap *h = &g_dh_tab[i];
      if (!__atomic_load_n(&h->active, __ATOMIC_ACQUIRE)) continue;
      uint64_t cs = __atomic_load_n(&h->cpu_start, __ATOMIC_ACQUIRE);
      uint64_t ce = __atomic_load_n(&h->cpu_end, __ATOMIC_ACQUIRE);
      if (cs && ptr >= cs && ptr < ce) {
         dh_mru = i;
         dh_mark_dirty_heap(h, ptr, len);
         return;
      }
   }
}

static void dh_log_prof_5s(void) {
   static uint64_t p_sy = 0, p_sl = 0, p_by = 0, p_op = 0;
   uint64_t c_sy = __atomic_load_n(&g_dh_stat_syncs, __ATOMIC_RELAXED);
   uint64_t c_sl = __atomic_load_n(&g_dh_stat_slots, __ATOMIC_RELAXED);
   uint64_t c_by = __atomic_load_n(&g_dh_stat_bytes, __ATOMIC_RELAXED);
   uint64_t c_op = __atomic_load_n(&g_dh_stat_ops, __ATOMIC_RELAXED);
   uint64_t d_sy = c_sy - p_sy; p_sy = c_sy;
   uint64_t d_sl = c_sl - p_sl; p_sl = c_sl;
   uint64_t d_by = c_by - p_by; p_by = c_by;
   uint64_t d_op = c_op - p_op; p_op = c_op;
   uint32_t act = 0;
   uint64_t tot_mb = 0;
   uint32_t n = __atomic_load_n(&g_dh_hwm, __ATOMIC_ACQUIRE);
   for (uint32_t i = 0; i < n; i++) {
      if (g_dh_tab[i].active) { act++; tot_mb += g_dh_tab[i].size; }
   }
   if (act > 0) {
      fprintf(stderr, "[d3d12-dh-vram] heaps=%u(%.1fMB) ce=%d syncs=%llu/s ops=%llu/s slots32=%llu/s copy=%.1fMB/s\n",
              act, (double)tot_mb / (1024.0 * 1024.0), g_dh_xfer_q ? 1 : 0,
              (unsigned long long)(d_sy / 5), (unsigned long long)(d_op / 5),
              (unsigned long long)(d_sl / 5), (double)d_by / (5.0 * 1024.0 * 1024.0));
   }
}

static uint32_t dh_find_vram_mem_type(uint32_t type_bits) {
   if (!g_vk_mp_valid) return UINT32_MAX;
   for (uint32_t i = 0; i < g_vk_mp.memoryTypeCount; i++) {
      if ((type_bits & (1U << i)) &&
          (g_vk_mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
          !(g_vk_mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
         return i;
   }
   for (uint32_t i = 0; i < g_vk_mp.memoryTypeCount; i++) {
      if ((type_bits & (1U << i)) &&
          (g_vk_mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
         return i;
   }
   return UINT32_MAX;
}

static VkSemaphore dh_create_timeline_sem(VkDevice dev) {
   if (!g_vk_create_sem) return VK_NULL_HANDLE;
   VkSemaphoreTypeCreateInfo tci = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .pNext = NULL,
      .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
      .initialValue = 0,
   };
   VkSemaphoreCreateInfo sci = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
      .pNext = &tci,
      .flags = 0,
   };
   VkSemaphore s = VK_NULL_HANDLE;
   if (g_vk_create_sem(dev, &sci, NULL, &s) != VK_SUCCESS) return VK_NULL_HANDLE;
   return s;
}

static VKAPI_ATTR VkResult VKAPI_CALL d3d_hook_vkCreateImage(
   VkDevice device, const VkImageCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator, VkImage *pImage)
{
   VkImageCreateInfo mod;
   const VkImageCreateInfo *ci = pCreateInfo;
   if (g_sc_cap_img && pCreateInfo) {
      mod = *pCreateInfo;
      mod.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
      ci = &mod;
   }
   VkResult vr = g_vk_create_img(device, ci, pAllocator, pImage);
   if (vr == VK_SUCCESS && g_sc_cap_img && pImage && *pImage) {
      *g_sc_cap_img = *pImage;
      if (g_sc_cap_img_fmt && pCreateInfo) *g_sc_cap_img_fmt = pCreateInfo->format;
   }
   return vr;
}

static VKAPI_ATTR VkResult VKAPI_CALL d3d_hook_vkEndCommandBuffer(VkCommandBuffer cb) {
   if (g_sc_cap_end_cb && cb) *g_sc_cap_end_cb = cb;
   return g_vk_end_cb(cb);
}

#define VK_BIG_BUF_MAX 512U
struct vk_big_buf_entry {
   VkDevice        dev;
   VkBuffer        buf;
   VkDeviceAddress va;
   VkDeviceSize    size;
   bool            is_concurrent;
};
static struct vk_big_buf_entry g_vk_big_bufs[VK_BIG_BUF_MAX];

struct sh_vk_pend_copy {
   VkBuffer             src_buf;
   VkBuffer             dst_buf;
   VkDeviceSize         off;
   VkDeviceSize         len;
   struct d3d12_up_rec *rec;
};
static struct sh_vk_pend_copy *g_sh_vk_pend = NULL;
static uint32_t                g_sh_vk_pend_cnt = 0;
static uint32_t                g_sh_vk_pend_cap = 0;
static uint32_t                g_sh_vk_pend_any = 0;

static uint64_t dh_get_completed_sync_val(void) {
   uint64_t v = UINT64_MAX;
   pthread_mutex_lock(&g_dh_mtx);
   if (g_dh_sync_dev && g_dh_sync_sem && g_vk_get_sem_val) {
      uint64_t cur = 0;
      if (g_vk_get_sem_val(g_dh_sync_dev, g_dh_sync_sem, &cur) == VK_SUCCESS)
         v = cur;
   }
   pthread_mutex_unlock(&g_dh_mtx);
   return v;
}

static void dh_resolve_shadow_vk_bufs(uint64_t src_va, uint64_t dst_va, uint64_t sz,
                                      uint64_t *out_src_buf, uint64_t *out_dst_buf) {
   *out_src_buf = 0ULL;
   *out_dst_buf = 0ULL;
   if (!src_va || !dst_va || sz < (2ULL << 20)) return;
   pthread_mutex_lock(&g_dh_mtx);
   uint64_t sb = 0ULL, db = 0ULL;
   for (uint32_t i = 0; i < VK_BIG_BUF_MAX; i++) {
      if (!g_vk_big_bufs[i].buf || !g_vk_big_bufs[i].is_concurrent) continue;
      if (g_vk_big_bufs[i].va == src_va && g_vk_big_bufs[i].size >= sz)
         sb = (uint64_t)(uintptr_t)g_vk_big_bufs[i].buf;
      if (g_vk_big_bufs[i].va == dst_va && g_vk_big_bufs[i].size >= sz)
         db = (uint64_t)(uintptr_t)g_vk_big_bufs[i].buf;
   }
   if (sb && db) {
      *out_src_buf = sb;
      *out_dst_buf = db;
   }
   pthread_mutex_unlock(&g_dh_mtx);
}

static bool dh_enqueue_shadow_ce_copies(const struct sh_copy_span *spans, uint32_t cnt) {
   if (cnt == 0) return true;
   for (uint32_t i = 0; i < cnt; i++) {
      struct d3d12_up_rec *r = spans[i].rec;
      if (!r || !r->vk_buf_h || !r->vram_vk_buf_h || spans[i].dst_res != r->vram_res)
         return false;
   }
   pthread_mutex_lock(&g_dh_mtx);
   if (!g_dh_xfer_q || !g_dh_xfer_dev || !g_vk_cmd_copy_buf) {
      pthread_mutex_unlock(&g_dh_mtx);
      return false;
   }
   if (g_sh_vk_pend_cnt + cnt > g_sh_vk_pend_cap) {
      uint32_t nc = g_sh_vk_pend_cap ? g_sh_vk_pend_cap * 2U : 512U;
      while (nc < g_sh_vk_pend_cnt + cnt) nc *= 2U;
      struct sh_vk_pend_copy *np = realloc(g_sh_vk_pend, (size_t)nc * sizeof(*np));
      if (!np) {
         pthread_mutex_unlock(&g_dh_mtx);
         return false;
      }
      g_sh_vk_pend = np;
      g_sh_vk_pend_cap = nc;
   }
   for (uint32_t i = 0; i < cnt; i++) {
      struct d3d12_up_rec *r = spans[i].rec;
      __atomic_add_fetch(&r->vk_pend_refs, 1U, __ATOMIC_ACQ_REL);
      struct sh_vk_pend_copy *dst = &g_sh_vk_pend[g_sh_vk_pend_cnt++];
      dst->src_buf = (VkBuffer)(uintptr_t)r->vk_buf_h;
      dst->dst_buf = (VkBuffer)(uintptr_t)r->vram_vk_buf_h;
      dst->off = spans[i].off;
      dst->len = spans[i].len;
      dst->rec = r;
   }
   __atomic_store_n(&g_sh_vk_pend_any, 1U, __ATOMIC_RELEASE);
   pthread_mutex_unlock(&g_dh_mtx);
   return true;
}

static VKAPI_ATTR VkResult VKAPI_CALL d3d_hook_vkCreateBuffer(
   VkDevice device, const VkBufferCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator, VkBuffer *pBuffer)
{
   if (g_sc_cap_buf && pCreateInfo && g_vk_create_buf) {
      VkBufferCreateInfo bci = *pCreateInfo;
      bci.usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      VkResult svr = g_vk_create_buf(device, &bci, pAllocator, pBuffer);
      if (svr == VK_SUCCESS && pBuffer && *pBuffer) *g_sc_cap_buf = *pBuffer;
      return svr;
   }
   if (!dh_shadow_enabled() || !pCreateInfo || !g_vk_create_buf || !g_vk_get_buf_mr || !g_vk_get_bda)
      return g_vk_create_buf(device, pCreateInfo, pAllocator, pBuffer);

   VkBufferUsageFlags2 u2_val = (VkBufferUsageFlags2)pCreateInfo->usage;
   const VkBufferUsageFlags2CreateInfo *orig_u2 = NULL;
   for (const VkBaseInStructure *pn = (const VkBaseInStructure *)pCreateInfo->pNext; pn; pn = pn->pNext) {
      if (pn->sType == VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO) {
         orig_u2 = (const VkBufferUsageFlags2CreateInfo *)pn;
         u2_val = orig_u2->usage;
         break;
      }
   }
   if (!(u2_val & VK_BUFFER_USAGE_2_DESCRIPTOR_HEAP_BIT_EXT)) {
      if (pCreateInfo->size >= (2ULL << 20)) {
         bool can_conc = (g_dh_xfer_q != VK_NULL_HANDLE && g_dh_xfer_dev == device && g_dh_qfam_cnt >= 2U);
         bool is_conc = (pCreateInfo->sharingMode == VK_SHARING_MODE_CONCURRENT);
         VkResult bvr = VK_ERROR_INITIALIZATION_FAILED;
         if (can_conc && !is_conc) {
            VkBufferCreateInfo bci = *pCreateInfo;
            bci.sharingMode = VK_SHARING_MODE_CONCURRENT;
            bci.queueFamilyIndexCount = g_dh_qfam_cnt;
            bci.pQueueFamilyIndices = g_dh_qfam_list;
            bvr = g_vk_create_buf(device, &bci, pAllocator, pBuffer);
            if (bvr == VK_SUCCESS) is_conc = true;
         }
         if (bvr != VK_SUCCESS)
            bvr = g_vk_create_buf(device, pCreateInfo, pAllocator, pBuffer);
         if (bvr == VK_SUCCESS && pBuffer && *pBuffer) {
            pthread_mutex_lock(&g_dh_mtx);
            for (uint32_t i = 0; i < VK_BIG_BUF_MAX; i++) {
               if (!g_vk_big_bufs[i].buf) {
                  g_vk_big_bufs[i].dev = device;
                  g_vk_big_bufs[i].buf = *pBuffer;
                  g_vk_big_bufs[i].va = 0ULL;
                  g_vk_big_bufs[i].size = pCreateInfo->size;
                  g_vk_big_bufs[i].is_concurrent = is_conc;
                  break;
               }
            }
            pthread_mutex_unlock(&g_dh_mtx);
         }
         return bvr;
      }
      return g_vk_create_buf(device, pCreateInfo, pAllocator, pBuffer);
   }

   bool use_conc = (g_dh_xfer_q != VK_NULL_HANDLE && g_dh_xfer_dev == device && g_dh_qfam_cnt >= 2U);
   bool want_virt = (pCreateInfo->size > dh_virt_thresh_bytes());

   /* For large descriptor heaps (> 64 MiB, e.g. 256-512 MiB UE5 Tier 3 heaps),
    * back the CPU mirror with demand-paged anonymous mmap (0 B CMA!) and bind a tiny
    * 4 KiB dummy host_buf for vkd3d's internal VkDeviceMemory handle. */
   if (want_virt) {
      VkBufferCreateInfo vci = *pCreateInfo;
      VkBufferUsageFlags2CreateInfo vu2;
      if (orig_u2 && (const void *)pCreateInfo->pNext == (const void *)orig_u2) {
         vu2 = *orig_u2;
         vu2.usage |= VK_BUFFER_USAGE_2_TRANSFER_DST_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT;
         vci.pNext = &vu2;
      } else if (!orig_u2) {
         vci.usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
      }
      if (use_conc) {
         vci.sharingMode = VK_SHARING_MODE_CONCURRENT;
         vci.queueFamilyIndexCount = g_dh_qfam_cnt;
         vci.pQueueFamilyIndices = g_dh_qfam_list;
      }
      VkBuffer vbuf = VK_NULL_HANDLE;
      VkResult vr = g_vk_create_buf(device, &vci, NULL, &vbuf);
      if (vr != VK_SUCCESS && use_conc) {
         use_conc = false;
         vci.sharingMode = pCreateInfo->sharingMode;
         vci.queueFamilyIndexCount = pCreateInfo->queueFamilyIndexCount;
         vci.pQueueFamilyIndices = pCreateInfo->pQueueFamilyIndices;
         vr = g_vk_create_buf(device, &vci, NULL, &vbuf);
      }
      if (vr != VK_SUCCESS || !vbuf) return (vr != VK_SUCCESS) ? vr : VK_ERROR_OUT_OF_DEVICE_MEMORY;

      VkMemoryRequirements mr;
      g_vk_get_buf_mr(device, vbuf, &mr);
      uint32_t vmt = dh_find_vram_mem_type(mr.memoryTypeBits);
      if (vmt == UINT32_MAX) { g_vk_destroy_buf(device, vbuf, NULL); return VK_ERROR_OUT_OF_DEVICE_MEMORY; }
      VkMemoryAllocateFlagsInfo afi = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
         .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
      };
      VkMemoryAllocateInfo mai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .pNext = &afi,
         .allocationSize = mr.size,
         .memoryTypeIndex = vmt,
      };
      VkDeviceMemory vmem = VK_NULL_HANDLE;
      vr = g_vk_alloc_mem(device, &mai, NULL, &vmem);
      if (vr != VK_SUCCESS || !vmem) { g_vk_destroy_buf(device, vbuf, NULL); return (vr != VK_SUCCESS) ? vr : VK_ERROR_OUT_OF_DEVICE_MEMORY; }
      vr = g_vk_bind_buf_mem(device, vbuf, vmem, 0);
      if (vr != VK_SUCCESS) { g_vk_free_mem(device, vmem, NULL); g_vk_destroy_buf(device, vbuf, NULL); return vr; }
      VkBufferDeviceAddressInfo bda_i = { .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = vbuf };
      VkDeviceAddress vva = g_vk_get_bda(device, &bda_i);
      if (!vva) { g_vk_free_mem(device, vmem, NULL); g_vk_destroy_buf(device, vbuf, NULL); return VK_ERROR_OUT_OF_DEVICE_MEMORY; }

      void *vcpu = mmap(NULL, (size_t)pCreateInfo->size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (vcpu == MAP_FAILED) { g_vk_free_mem(device, vmem, NULL); g_vk_destroy_buf(device, vbuf, NULL); return VK_ERROR_OUT_OF_HOST_MEMORY; }

      uint32_t ns = (uint32_t)((pCreateInfo->size + ((1ULL << DH_GRAN_SHIFT) - 1ULL)) >> DH_GRAN_SHIFT);
      if (ns == 0) ns = 1U;
      uint32_t nw = (ns + 63U) >> 6;
      uint32_t nsum = (nw + 63U) >> 6;
      uint64_t *dbits = calloc(nw, sizeof(uint64_t));
      uint64_t *dsum = calloc(nsum, sizeof(uint64_t));
      if (!dbits || !dsum) {
         free(dbits); free(dsum); munmap(vcpu, (size_t)pCreateInfo->size);
         g_vk_free_mem(device, vmem, NULL); g_vk_destroy_buf(device, vbuf, NULL);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }

      /* Create tiny 4 KiB dummy host_buf so vkd3d's vkAllocateMemory/vkBindBufferMemory uses 4 KiB instead of 512 MiB CMA */
      VkBufferCreateInfo dci = *pCreateInfo;
      VkBufferUsageFlags2CreateInfo du2;
      if (orig_u2 && (const void *)pCreateInfo->pNext == (const void *)orig_u2) {
         du2 = *orig_u2;
         dci.pNext = &du2;
      }
      dci.size = 4096ULL;
      vr = g_vk_create_buf(device, &dci, pAllocator, pBuffer);
      if (vr != VK_SUCCESS || !pBuffer || !*pBuffer) {
         free(dbits); free(dsum); munmap(vcpu, (size_t)pCreateInfo->size);
         g_vk_free_mem(device, vmem, NULL); g_vk_destroy_buf(device, vbuf, NULL);
         return (vr != VK_SUCCESS) ? vr : VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }

      pthread_mutex_lock(&g_dh_mtx);
      uint32_t slot = UINT32_MAX;
      for (uint32_t i = 0; i < DH_MAX_HEAPS; i++) {
         if (!g_dh_tab[i].active && !g_dh_tab[i].dirty_bits) { slot = i; break; }
      }
      if (slot == UINT32_MAX) {
         for (uint32_t i = 0; i < DH_MAX_HEAPS; i++) {
            if (!g_dh_tab[i].active) {
               free(g_dh_tab[i].dirty_bits); g_dh_tab[i].dirty_bits = NULL;
               free(g_dh_tab[i].dirty_sum);  g_dh_tab[i].dirty_sum = NULL;
               free(g_dh_tab[i].pre_regs);   g_dh_tab[i].pre_regs = NULL;
               g_dh_tab[i].pre_cnt = g_dh_tab[i].pre_cap = 0U;
               g_dh_tab[i].pre_slots = g_dh_tab[i].pre_bytes = 0ULL;
               slot = i; break;
            }
         }
      }
      if (slot != UINT32_MAX) {
         struct dh_vram_heap *h = &g_dh_tab[slot];
         h->dev = device;
         h->host_buf = *pBuffer;
         h->vram_buf = vbuf;
         h->host_mem = VK_NULL_HANDLE;
         h->vram_mem = vmem;
         h->vram_va = vva;
         h->virt_cpu = vcpu;
         h->is_virtual = true;
         h->size = pCreateInfo->size;
         h->cpu_start = 0;
         h->cpu_end = 0;
         h->n_slots = ns;
         h->n_words = nw;
         h->n_sum = nsum;
         h->dirty_bits = dbits;
         h->dirty_sum = dsum;
         h->dirty_any = 0;
         h->pre_cnt = 0;
         h->pre_slots = 0;
         h->pre_bytes = 0;
         h->need_zero_init = true;
         __atomic_store_n(&h->active, true, __ATOMIC_RELEASE);
         if (slot + 1U > g_dh_hwm) __atomic_store_n(&g_dh_hwm, slot + 1U, __ATOMIC_RELEASE);
         pthread_mutex_unlock(&g_dh_mtx);
         if (pCreateInfo->size >= (64ULL << 20) || d3d12_prof_enabled()) {
            fprintf(stderr, "[d3d12-vkd] DH-VRAM virtual shadow[%u]: size=%llu MiB (0B CMA) vram_va=0x%llx\n",
                    slot, (unsigned long long)(pCreateInfo->size >> 20), (unsigned long long)vva);
         }
         return VK_SUCCESS;
      }
      pthread_mutex_unlock(&g_dh_mtx);
      g_vk_destroy_buf(device, *pBuffer, pAllocator); *pBuffer = VK_NULL_HANDLE;
      free(dbits); free(dsum); munmap(vcpu, (size_t)pCreateInfo->size);
      g_vk_free_mem(device, vmem, NULL); g_vk_destroy_buf(device, vbuf, NULL);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   /* Clone pCreateInfo adding TRANSFER_SRC for host_buf (and CONCURRENT across gfx/comp/xfer if CE enabled) */
   VkBufferCreateInfo hci = *pCreateInfo;
   VkBufferUsageFlags2CreateInfo hu2;
   if (orig_u2 && (const void *)pCreateInfo->pNext == (const void *)orig_u2) {
      hu2 = *orig_u2;
      hu2.usage |= VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT;
      hci.pNext = &hu2;
   } else if (!orig_u2) {
      hci.usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
   }
   if (use_conc) {
      hci.sharingMode = VK_SHARING_MODE_CONCURRENT;
      hci.queueFamilyIndexCount = g_dh_qfam_cnt;
      hci.pQueueFamilyIndices = g_dh_qfam_list;
   }
   VkResult vr = g_vk_create_buf(device, &hci, pAllocator, pBuffer);
   if (vr != VK_SUCCESS && use_conc) {
      use_conc = false;
      hci.sharingMode = pCreateInfo->sharingMode;
      hci.queueFamilyIndexCount = pCreateInfo->queueFamilyIndexCount;
      hci.pQueueFamilyIndices = pCreateInfo->pQueueFamilyIndices;
      vr = g_vk_create_buf(device, &hci, pAllocator, pBuffer);
   }
   if (vr != VK_SUCCESS || !pBuffer || !*pBuffer) {
      fprintf(stderr, "[d3d12-vkd] DH-VRAM host vkCreateBuffer FAILED vr=%d size=%llu usage=0x%llx\n",
              (int)vr, (unsigned long long)pCreateInfo->size, (unsigned long long)u2_val);
      return vr;
   }

   /* Create matching pure-DEVICE_LOCAL GDDR7 VRAM shadow buffer */
   VkBufferCreateInfo vci = *pCreateInfo;
   VkBufferUsageFlags2CreateInfo vu2;
   if (orig_u2 && (const void *)pCreateInfo->pNext == (const void *)orig_u2) {
      vu2 = *orig_u2;
      vu2.usage |= VK_BUFFER_USAGE_2_TRANSFER_DST_BIT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT;
      vci.pNext = &vu2;
   } else if (!orig_u2) {
      vci.usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
   }
   if (use_conc) {
      vci.sharingMode = VK_SHARING_MODE_CONCURRENT;
      vci.queueFamilyIndexCount = g_dh_qfam_cnt;
      vci.pQueueFamilyIndices = g_dh_qfam_list;
   }
   VkBuffer vbuf = VK_NULL_HANDLE;
   if (g_vk_create_buf(device, &vci, NULL, &vbuf) != VK_SUCCESS || !vbuf) return VK_SUCCESS;

   VkMemoryRequirements mr;
   g_vk_get_buf_mr(device, vbuf, &mr);
   uint32_t vmt = dh_find_vram_mem_type(mr.memoryTypeBits);
   if (vmt == UINT32_MAX) {
      g_vk_destroy_buf(device, vbuf, NULL);
      return VK_SUCCESS;
   }
   VkMemoryAllocateFlagsInfo afi = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .pNext = NULL,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
      .deviceMask = 0,
   };
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &afi,
      .allocationSize = mr.size,
      .memoryTypeIndex = vmt,
   };
   VkDeviceMemory vmem = VK_NULL_HANDLE;
   if (g_vk_alloc_mem(device, &mai, NULL, &vmem) != VK_SUCCESS || !vmem) {
      g_vk_destroy_buf(device, vbuf, NULL);
      return VK_SUCCESS;
   }
   if (g_vk_bind_buf_mem(device, vbuf, vmem, 0) != VK_SUCCESS) {
      g_vk_free_mem(device, vmem, NULL);
      g_vk_destroy_buf(device, vbuf, NULL);
      return VK_SUCCESS;
   }
   VkBufferDeviceAddressInfo bda_i = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .pNext = NULL,
      .buffer = vbuf,
   };
   VkDeviceAddress vva = g_vk_get_bda(device, &bda_i);
   if (!vva) {
      g_vk_free_mem(device, vmem, NULL);
      g_vk_destroy_buf(device, vbuf, NULL);
      return VK_SUCCESS;
   }

   uint32_t ns = (uint32_t)((pCreateInfo->size + ((1ULL << DH_GRAN_SHIFT) - 1ULL)) >> DH_GRAN_SHIFT);
   if (ns == 0) ns = 1U;
   uint32_t nw = (ns + 63U) >> 6;
   uint32_t nsum = (nw + 63U) >> 6;
   uint64_t *dbits = calloc(nw, sizeof(uint64_t));
   uint64_t *dsum = calloc(nsum, sizeof(uint64_t));
   if (!dbits || !dsum) {
      free(dbits);
      free(dsum);
      g_vk_free_mem(device, vmem, NULL);
      g_vk_destroy_buf(device, vbuf, NULL);
      return VK_SUCCESS;
   }

   pthread_mutex_lock(&g_dh_mtx);
   uint32_t slot = UINT32_MAX;
   for (uint32_t i = 0; i < DH_MAX_HEAPS; i++) {
      if (!g_dh_tab[i].active && !g_dh_tab[i].dirty_bits) { slot = i; break; }
   }
   if (slot == UINT32_MAX) {
      for (uint32_t i = 0; i < DH_MAX_HEAPS; i++) {
         if (!g_dh_tab[i].active) {
            free(g_dh_tab[i].dirty_bits); g_dh_tab[i].dirty_bits = NULL;
            free(g_dh_tab[i].dirty_sum);  g_dh_tab[i].dirty_sum = NULL;
            free(g_dh_tab[i].pre_regs);   g_dh_tab[i].pre_regs = NULL;
            g_dh_tab[i].pre_cnt = g_dh_tab[i].pre_cap = 0U;
            g_dh_tab[i].pre_slots = g_dh_tab[i].pre_bytes = 0ULL;
            slot = i; break;
         }
      }
   }
   if (slot != UINT32_MAX) {
      struct dh_vram_heap *h = &g_dh_tab[slot];
      h->dev = device;
      h->host_buf = *pBuffer;
      h->vram_buf = vbuf;
      h->host_mem = VK_NULL_HANDLE;
      h->vram_mem = vmem;
      h->vram_va = vva;
      h->virt_cpu = NULL;
      h->is_virtual = false;
      h->size = pCreateInfo->size;
      h->cpu_start = 0;
      h->cpu_end = 0;
      h->n_slots = ns;
      h->n_words = nw;
      h->n_sum = nsum;
      h->dirty_bits = dbits;
      h->dirty_sum = dsum;
      h->dirty_any = 0;
      h->pre_cnt = 0;
      h->pre_slots = 0;
      h->pre_bytes = 0;
      h->need_zero_init = true;
      __atomic_store_n(&h->active, true, __ATOMIC_RELEASE);
      if (slot + 1U > g_dh_hwm) __atomic_store_n(&g_dh_hwm, slot + 1U, __ATOMIC_RELEASE);
      if (d3d12_prof_enabled()) {
         fprintf(stderr, "[d3d12-vkd] DH-VRAM shadow[%u]: host=%p vram=%p size=%lluKB mt=%u vram_va=0x%llx\n",
                 slot, (void *)*pBuffer, (void *)vbuf, (unsigned long long)(pCreateInfo->size >> 10),
                 vmt, (unsigned long long)vva);
      }
   } else {
      free(dbits);
      free(dsum);
      g_vk_free_mem(device, vmem, NULL);
      g_vk_destroy_buf(device, vbuf, NULL);
   }
   pthread_mutex_unlock(&g_dh_mtx);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL d3d_hook_vkDestroyBuffer(
   VkDevice device, VkBuffer buffer, const VkAllocationCallbacks *pAllocator)
{
   if (buffer && __atomic_load_n(&g_dh_hwm, __ATOMIC_ACQUIRE) > 0) {
      VkBuffer vbuf = VK_NULL_HANDLE;
      VkDeviceMemory vmem = VK_NULL_HANDLE;
      void *vcpu = NULL;
      uint64_t vsz = 0;
      VkSemaphore wait_sem = VK_NULL_HANDLE;
      uint64_t wait_val = 0;
      pthread_mutex_lock(&g_dh_mtx);
      for (uint32_t i = 0; i < g_dh_hwm; i++) {
         if (g_dh_tab[i].active && g_dh_tab[i].dev == device && g_dh_tab[i].host_buf == buffer) {
            __atomic_store_n(&g_dh_tab[i].active, false, __ATOMIC_RELEASE);
            __atomic_store_n(&g_dh_tab[i].cpu_start, 0, __ATOMIC_RELEASE);
            __atomic_store_n(&g_dh_tab[i].cpu_end, 0, __ATOMIC_RELEASE);
            vbuf = g_dh_tab[i].vram_buf; g_dh_tab[i].vram_buf = VK_NULL_HANDLE;
            vmem = g_dh_tab[i].vram_mem; g_dh_tab[i].vram_mem = VK_NULL_HANDLE;
            if (g_dh_tab[i].is_virtual) {
               vcpu = g_dh_tab[i].virt_cpu; g_dh_tab[i].virt_cpu = NULL;
               vsz = g_dh_tab[i].size;
               g_dh_tab[i].is_virtual = false;
            }
            g_dh_tab[i].host_buf = VK_NULL_HANDLE;
            g_dh_tab[i].host_mem = VK_NULL_HANDLE;
            if (g_dh_sync_dev == device && g_dh_sync_sem && g_dh_sync_val > 0) {
               wait_sem = g_dh_sync_sem;
               wait_val = g_dh_sync_val;
            }
            break;
         }
      }
      pthread_mutex_unlock(&g_dh_mtx);
      if (wait_sem && wait_val > 0 && g_vk_get_sem_val && g_vk_wait_sems) {
         uint64_t cur = 0;
         if (g_vk_get_sem_val(device, wait_sem, &cur) == VK_SUCCESS && cur < wait_val) {
            VkSemaphoreWaitInfo wi = {
               .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
               .semaphoreCount = 1,
               .pSemaphores = &wait_sem,
               .pValues = &wait_val,
            };
            g_vk_wait_sems(device, &wi, UINT64_MAX);
         }
      }
      if (vbuf) g_vk_destroy_buf(device, vbuf, NULL);
      if (vmem) g_vk_free_mem(device, vmem, NULL);
      if (vcpu && vsz) munmap(vcpu, (size_t)vsz);
   }
   if (buffer) {
      pthread_mutex_lock(&g_dh_mtx);
      for (uint32_t i = 0; i < VK_BIG_BUF_MAX; i++) {
         if (g_vk_big_bufs[i].buf == buffer && g_vk_big_bufs[i].dev == device) {
            memset(&g_vk_big_bufs[i], 0, sizeof(g_vk_big_bufs[i]));
            break;
         }
      }
      if (g_sh_vk_pend_cnt > 0) {
         uint32_t dst_k = 0;
         for (uint32_t k = 0; k < g_sh_vk_pend_cnt; k++) {
            if (g_sh_vk_pend[k].src_buf != buffer && g_sh_vk_pend[k].dst_buf != buffer) {
               g_sh_vk_pend[dst_k++] = g_sh_vk_pend[k];
            } else if (g_sh_vk_pend[k].rec) {
               __atomic_sub_fetch(&g_sh_vk_pend[k].rec->vk_pend_refs, 1U, __ATOMIC_RELEASE);
            }
         }
         g_sh_vk_pend_cnt = dst_k;
         if (dst_k == 0) __atomic_store_n(&g_sh_vk_pend_any, 0U, __ATOMIC_RELEASE);
      }
      pthread_mutex_unlock(&g_dh_mtx);
   }
   g_vk_destroy_buf(device, buffer, pAllocator);
}

static VKAPI_ATTR VkResult VKAPI_CALL d3d_hook_vkBindBufferMemory(
   VkDevice device, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize memoryOffset)
{
   VkResult vr = g_vk_bind_buf_mem(device, buffer, memory, memoryOffset);
   if (vr == VK_SUCCESS && buffer && __atomic_load_n(&g_dh_hwm, __ATOMIC_ACQUIRE) > 0) {
      pthread_mutex_lock(&g_dh_mtx);
      for (uint32_t i = 0; i < g_dh_hwm; i++) {
         if (g_dh_tab[i].active && g_dh_tab[i].dev == device && g_dh_tab[i].host_buf == buffer) {
            g_dh_tab[i].host_mem = memory;
            break;
         }
      }
      pthread_mutex_unlock(&g_dh_mtx);
   }
   return vr;
}

static VKAPI_ATTR VkResult VKAPI_CALL d3d_hook_vkBindBufferMemory2(
   VkDevice device, uint32_t bindInfoCount, const VkBindBufferMemoryInfo *pBindInfos)
{
   VkResult vr = g_vk_bind_buf_mem2(device, bindInfoCount, pBindInfos);
   if (vr == VK_SUCCESS && pBindInfos && __atomic_load_n(&g_dh_hwm, __ATOMIC_ACQUIRE) > 0) {
      pthread_mutex_lock(&g_dh_mtx);
      for (uint32_t b = 0; b < bindInfoCount; b++) {
         for (uint32_t i = 0; i < g_dh_hwm; i++) {
            if (g_dh_tab[i].active && g_dh_tab[i].dev == device && g_dh_tab[i].host_buf == pBindInfos[b].buffer) {
               g_dh_tab[i].host_mem = pBindInfos[b].memory;
               break;
            }
         }
      }
      pthread_mutex_unlock(&g_dh_mtx);
   }
   return vr;
}

static VKAPI_ATTR VkResult VKAPI_CALL d3d_hook_vkMapMemory(
   VkDevice device, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size,
   VkMemoryMapFlags flags, void **ppData)
{
   if (ppData && __atomic_load_n(&g_dh_hwm, __ATOMIC_ACQUIRE) > 0) {
      pthread_mutex_lock(&g_dh_mtx);
      for (uint32_t i = 0; i < g_dh_hwm; i++) {
         if (g_dh_tab[i].active && g_dh_tab[i].is_virtual &&
             g_dh_tab[i].dev == device && g_dh_tab[i].host_mem == memory && g_dh_tab[i].virt_cpu) {
            uint8_t *base = (uint8_t *)g_dh_tab[i].virt_cpu;
            *ppData = base + offset;
            if (offset == 0) {
               uint64_t p = (uint64_t)(uintptr_t)base;
               __atomic_store_n(&g_dh_tab[i].cpu_end, p + g_dh_tab[i].size, __ATOMIC_RELEASE);
               __atomic_store_n(&g_dh_tab[i].cpu_start, p, __ATOMIC_RELEASE);
            }
            pthread_mutex_unlock(&g_dh_mtx);
            return VK_SUCCESS;
         }
      }
      pthread_mutex_unlock(&g_dh_mtx);
   }
   VkResult vr = g_vk_map_mem(device, memory, offset, size, flags, ppData);
   if (vr == VK_SUCCESS && ppData && *ppData && __atomic_load_n(&g_dh_hwm, __ATOMIC_ACQUIRE) > 0) {
      pthread_mutex_lock(&g_dh_mtx);
      for (uint32_t i = 0; i < g_dh_hwm; i++) {
         if (g_dh_tab[i].active && g_dh_tab[i].dev == device && g_dh_tab[i].host_mem == memory) {
            uint64_t p = (uint64_t)(uintptr_t)(*ppData);
            __atomic_store_n(&g_dh_tab[i].cpu_end, p + g_dh_tab[i].size, __ATOMIC_RELEASE);
            __atomic_store_n(&g_dh_tab[i].cpu_start, p, __ATOMIC_RELEASE);
            break;
         }
      }
      pthread_mutex_unlock(&g_dh_mtx);
   }
   return vr;
}

static VKAPI_ATTR void VKAPI_CALL d3d_hook_vkUnmapMemory(VkDevice device, VkDeviceMemory memory)
{
   if (__atomic_load_n(&g_dh_hwm, __ATOMIC_ACQUIRE) > 0) {
      pthread_mutex_lock(&g_dh_mtx);
      for (uint32_t i = 0; i < g_dh_hwm; i++) {
         if (g_dh_tab[i].active && g_dh_tab[i].is_virtual &&
             g_dh_tab[i].dev == device && g_dh_tab[i].host_mem == memory) {
            pthread_mutex_unlock(&g_dh_mtx);
            return;
         }
      }
      pthread_mutex_unlock(&g_dh_mtx);
   }
   if (g_vk_unmap_mem) g_vk_unmap_mem(device, memory);
}

static VKAPI_ATTR VkDeviceAddress VKAPI_CALL d3d_hook_vkGetBufferDeviceAddress(
   VkDevice device, const VkBufferDeviceAddressInfo *pInfo)
{
   if (pInfo && pInfo->buffer && __atomic_load_n(&g_dh_hwm, __ATOMIC_ACQUIRE) > 0) {
      uint32_t n = __atomic_load_n(&g_dh_hwm, __ATOMIC_ACQUIRE);
      for (uint32_t i = 0; i < n; i++) {
         if (__atomic_load_n(&g_dh_tab[i].active, __ATOMIC_ACQUIRE) &&
             g_dh_tab[i].dev == device && g_dh_tab[i].host_buf == pInfo->buffer)
            return g_dh_tab[i].vram_va;
      }
   }
   VkDeviceAddress bda = g_vk_get_bda(device, pInfo);
   if (bda && pInfo && pInfo->buffer) {
      pthread_mutex_lock(&g_dh_mtx);
      for (uint32_t i = 0; i < VK_BIG_BUF_MAX; i++) {
         if (g_vk_big_bufs[i].buf == pInfo->buffer && g_vk_big_bufs[i].dev == device) {
            g_vk_big_bufs[i].va = bda;
            break;
         }
      }
      pthread_mutex_unlock(&g_dh_mtx);
   }
   return bda;
}

static VKAPI_ATTR VkResult VKAPI_CALL d3d_hook_vkWriteResourceDescriptorsEXT(
   VkDevice device, uint32_t resourceCount,
   const VkResourceDescriptorInfoEXT *pResources, const VkHostAddressRangeEXT *pDescriptors)
{
   VkResult vr = g_vk_write_res_desc(device, resourceCount, pResources, pDescriptors);
   if (pDescriptors) {
      for (uint32_t i = 0; i < resourceCount; i++)
         dh_mark_dirty((uint64_t)(uintptr_t)pDescriptors[i].address, (uint64_t)pDescriptors[i].size);
   }
   return vr;
}

static VKAPI_ATTR VkResult VKAPI_CALL d3d_hook_vkWriteSamplerDescriptorsEXT(
   VkDevice device, uint32_t samplerCount,
   const VkSamplerCreateInfo *pSamplers, const VkHostAddressRangeEXT *pDescriptors)
{
   VkResult vr = g_vk_write_smp_desc(device, samplerCount, pSamplers, pDescriptors);
   if (pDescriptors) {
      for (uint32_t i = 0; i < samplerCount; i++)
         dh_mark_dirty((uint64_t)(uintptr_t)pDescriptors[i].address, (uint64_t)pDescriptors[i].size);
   }
   return vr;
}

static void dh_reg_vk_queue(VkDevice dev, uint32_t family, VkQueue q) {
   if (!q) return;
   bool is_gc = (family < g_vk_qfam_cnt) &&
      ((g_vk_qfam_flags[family] & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) != 0);
   pthread_mutex_lock(&g_dh_mtx);
   for (uint32_t i = 0; i < g_dh_q_cnt; i++) {
      if (g_dh_qs[i].active && g_dh_qs[i].queue == q) { pthread_mutex_unlock(&g_dh_mtx); return; }
   }
   if (g_dh_q_cnt < DH_MAX_QUEUES) {
      uint32_t idx = g_dh_q_cnt;
      struct dh_q_state *qs = &g_dh_qs[idx];
      memset(qs, 0, sizeof(*qs));
      qs->dev = dev;
      qs->queue = q;
      qs->family = family;
      qs->is_gfx_or_comp = is_gc;
      pthread_mutex_init(&qs->submit_mtx, NULL);
      __atomic_store_n(&qs->active, true, __ATOMIC_RELEASE);
      __atomic_store_n(&g_dh_q_cnt, idx + 1U, __ATOMIC_RELEASE);
   }
   pthread_mutex_unlock(&g_dh_mtx);
}

static VKAPI_ATTR void VKAPI_CALL d3d_hook_vkGetDeviceQueue(
   VkDevice device, uint32_t queueFamilyIndex, uint32_t queueIndex, VkQueue *pQueue)
{
   g_vk_get_dev_q(device, queueFamilyIndex, queueIndex, pQueue);
   if (pQueue && *pQueue) dh_reg_vk_queue(device, queueFamilyIndex, *pQueue);
}

static VKAPI_ATTR void VKAPI_CALL d3d_hook_vkGetDeviceQueue2(
   VkDevice device, const VkDeviceQueueInfo2 *pQueueInfo, VkQueue *pQueue)
{
   g_vk_get_dev_q2(device, pQueueInfo, pQueue);
   if (pQueueInfo && pQueue && *pQueue) dh_reg_vk_queue(device, pQueueInfo->queueFamilyIndex, *pQueue);
}

static bool dh_q_ensure_pool_locked(struct dh_q_state *qs) {
   if (qs->pool && qs->done_sem) return true;
   if (!g_vk_create_cpool || !g_vk_alloc_cbs) return false;
   if (!qs->pool) {
      VkCommandPoolCreateInfo pci = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
         .pNext = NULL,
         .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
         .queueFamilyIndex = qs->family,
      };
      if (g_vk_create_cpool(qs->dev, &pci, NULL, &qs->pool) != VK_SUCCESS) return false;
      VkCommandBufferAllocateInfo ai = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .pNext = NULL,
         .commandPool = qs->pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = DH_Q_CBS,
      };
      if (g_vk_alloc_cbs(qs->dev, &ai, qs->cbs) != VK_SUCCESS) {
         g_vk_destroy_cpool(qs->dev, qs->pool, NULL);
         qs->pool = VK_NULL_HANDLE;
         return false;
      }
   }
   if (!qs->done_sem) {
      qs->done_sem = dh_create_timeline_sem(qs->dev);
      if (!qs->done_sem) return false;
   }
   if (g_dh_sync_dev != qs->dev || !g_dh_sync_sem) {
      if (g_dh_sync_sem && g_dh_sync_dev) g_vk_destroy_sem(g_dh_sync_dev, g_dh_sync_sem, NULL);
      g_dh_sync_dev = qs->dev;
      g_dh_sync_sem = dh_create_timeline_sem(qs->dev);
      g_dh_sync_val = 0;
      g_dh_last_writer_q = VK_NULL_HANDLE;
   }
   return g_dh_sync_sem != VK_NULL_HANDLE;
}

static bool dh_xfer_ensure_pool_locked(VkDevice dev) {
   if (g_dh_xfer_dev != dev || !g_dh_xfer_q || g_dh_xfer_fam == UINT32_MAX) return false;
   if (g_dh_sync_dev != dev || !g_dh_sync_sem) {
      if (g_dh_sync_sem && g_dh_sync_dev) g_vk_destroy_sem(g_dh_sync_dev, g_dh_sync_sem, NULL);
      g_dh_sync_dev = dev;
      g_dh_sync_sem = dh_create_timeline_sem(dev);
      g_dh_sync_val = 0;
      g_dh_last_writer_q = VK_NULL_HANDLE;
   }
   if (!g_dh_sync_sem) return false;
   if (g_dh_xfer_pool) return true;
   if (!g_vk_create_cpool || !g_vk_alloc_cbs) return false;
   VkCommandPoolCreateInfo pci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .pNext = NULL,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
      .queueFamilyIndex = g_dh_xfer_fam,
   };
   if (g_vk_create_cpool(dev, &pci, NULL, &g_dh_xfer_pool) != VK_SUCCESS) return false;
   VkCommandBufferAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .pNext = NULL,
      .commandPool = g_dh_xfer_pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = DH_Q_CBS,
   };
   if (g_vk_alloc_cbs(dev, &ai, g_dh_xfer_cbs) != VK_SUCCESS) {
      g_vk_destroy_cpool(dev, g_dh_xfer_pool, NULL);
      g_dh_xfer_pool = VK_NULL_HANDLE;
      return false;
   }
   memset(g_dh_xfer_cb_seq, 0, sizeof(g_dh_xfer_cb_seq));
   g_dh_xfer_next_cb = 0;
   return true;
}

static VKAPI_ATTR VkResult VKAPI_CALL d3d_hook_vkAllocateMemory(
   VkDevice device, const VkMemoryAllocateInfo *pAllocateInfo,
   const VkAllocationCallbacks *pAllocator, VkDeviceMemory *pMemory);
static VKAPI_ATTR void VKAPI_CALL d3d_hook_vkFreeMemory(
   VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks *pAllocator);

static uint32_t dh_find_host_mem_type(uint32_t type_bits) {
   if (!g_vk_mp_valid) return UINT32_MAX;
   VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   for (uint32_t i = 0; i < g_vk_mp.memoryTypeCount; i++) {
      if ((type_bits & (1U << i)) &&
          (g_vk_mp.memoryTypes[i].propertyFlags & want) == want &&
          !(g_vk_mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
         return i;
   }
   for (uint32_t i = 0; i < g_vk_mp.memoryTypeCount; i++) {
      if ((type_bits & (1U << i)) && (g_vk_mp.memoryTypes[i].propertyFlags & want) == want)
         return i;
   }
   return UINT32_MAX;
}

static bool dh_stage_ensure_locked(VkDevice dev) {
   if (g_dh_stage_dev == dev && g_dh_stage_buf && g_dh_stage_mem && g_dh_stage_ptr) return true;
   if (g_dh_stage_dev && g_dh_stage_dev != dev) return false;
   if (!g_vk_create_buf || !g_vk_get_buf_mr || !g_vk_bind_buf_mem || !g_vk_map_mem) return false;
   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = DH_STAGE_BYTES,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
      .sharingMode = (g_dh_qfam_cnt >= 2U) ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
      .queueFamilyIndexCount = (g_dh_qfam_cnt >= 2U) ? g_dh_qfam_cnt : 0U,
      .pQueueFamilyIndices = (g_dh_qfam_cnt >= 2U) ? g_dh_qfam_list : NULL,
   };
   VkBuffer buf = VK_NULL_HANDLE;
   if (g_vk_create_buf(dev, &bci, NULL, &buf) != VK_SUCCESS || !buf) return false;
   VkMemoryRequirements mr;
   g_vk_get_buf_mr(dev, buf, &mr);
   uint32_t mt = dh_find_host_mem_type(mr.memoryTypeBits);
   if (mt == UINT32_MAX) { g_vk_destroy_buf(dev, buf, NULL); return false; }
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex = mt,
   };
   VkDeviceMemory mem = VK_NULL_HANDLE;
   if (d3d_hook_vkAllocateMemory(dev, &mai, NULL, &mem) != VK_SUCCESS || !mem) {
      g_vk_destroy_buf(dev, buf, NULL);
      return false;
   }
   if (g_vk_bind_buf_mem(dev, buf, mem, 0) != VK_SUCCESS) {
      d3d_hook_vkFreeMemory(dev, mem, NULL);
      g_vk_destroy_buf(dev, buf, NULL);
      return false;
   }
   void *ptr = NULL;
   if (g_vk_map_mem(dev, mem, 0, DH_STAGE_BYTES, 0, &ptr) != VK_SUCCESS || !ptr) {
      d3d_hook_vkFreeMemory(dev, mem, NULL);
      g_vk_destroy_buf(dev, buf, NULL);
      return false;
   }
   g_dh_stage_dev = dev;
   g_dh_stage_buf = buf;
   g_dh_stage_mem = mem;
   g_dh_stage_ptr = ptr;
   return true;
}

static void dh_upload_virtual_bulk_locked(
   VkDevice dev, struct dh_vram_heap *h,
   const VkBufferCopy *regs, uint32_t n_regs, bool do_zero_first)
{
   /* Wait for any prior transfer work so g_dh_stage_buf is idle and ordered. */
   if (g_dh_sync_val > 0 && g_dh_sync_sem && g_vk_get_sem_val && g_vk_wait_sems) {
      uint64_t cur = 0;
      if (g_vk_get_sem_val(dev, g_dh_sync_sem, &cur) == VK_SUCCESS && cur < g_dh_sync_val) {
         VkSemaphoreWaitInfo wi = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .semaphoreCount = 1,
            .pSemaphores = &g_dh_sync_sem,
            .pValues = &g_dh_sync_val,
         };
         g_vk_wait_sems(dev, &wi, UINT64_MAX);
      }
   }

   VkBufferCopy sregs_stk[256];
   uint32_t r_idx = 0;
   uint64_t r_off = 0;
   bool need_zero = do_zero_first;

   while (r_idx < n_regs || need_zero) {
      uint64_t staged = 0;
      uint32_t n_sregs = 0;
      while (r_idx < n_regs && staged < DH_STAGE_BYTES && n_sregs < 256U) {
         uint64_t rem = regs[r_idx].size - r_off;
         uint64_t space = DH_STAGE_BYTES - staged;
         uint64_t take = (rem < space) ? rem : space;
         uint64_t src_off = regs[r_idx].srcOffset + r_off;
         memcpy((uint8_t *)g_dh_stage_ptr + staged, (const uint8_t *)h->virt_cpu + src_off, (size_t)take);
         sregs_stk[n_sregs].srcOffset = staged;
         sregs_stk[n_sregs].dstOffset = src_off;
         sregs_stk[n_sregs].size = take;
         n_sregs++;
         staged += take;
         r_off += take;
         if (r_off >= regs[r_idx].size) { r_idx++; r_off = 0; }
      }

      uint32_t scbi = g_dh_xfer_next_cb++ & (DH_Q_CBS - 1U);
      if (g_dh_xfer_cb_seq[scbi] > 0) {
         uint64_t dv = 0;
         if (g_vk_get_sem_val(dev, g_dh_sync_sem, &dv) == VK_SUCCESS && dv < g_dh_xfer_cb_seq[scbi]) {
            VkSemaphoreWaitInfo wi = {
               .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
               .semaphoreCount = 1,
               .pSemaphores = &g_dh_sync_sem,
               .pValues = &g_dh_xfer_cb_seq[scbi],
            };
            g_vk_wait_sems(dev, &wi, UINT64_MAX);
         }
      }
      VkCommandBuffer scb = g_dh_xfer_cbs[scbi];
      g_vk_reset_cb(scb, 0);
      VkCommandBufferBeginInfo bi = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      };
      g_vk_begin_cb(scb, &bi);
      if (need_zero) {
         need_zero = false;
         g_vk_cmd_fill_buf(scb, h->vram_buf, 0, h->size, 0);
         VkMemoryBarrier2 zb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         };
         VkDependencyInfo zdi = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &zb,
         };
         g_vk_cmd_bar2(scb, &zdi);
      }
      if (n_sregs > 0)
         g_vk_cmd_copy_buf(scb, g_dh_stage_buf, h->vram_buf, n_sregs, sregs_stk);
      g_vk_end_cb(scb);

      uint64_t nval = ++g_dh_sync_val;
      g_dh_xfer_cb_seq[scbi] = nval;
      VkCommandBufferSubmitInfo cbi_s = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
         .commandBuffer = scb,
      };
      VkSemaphoreSubmitInfo sig_s = {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = g_dh_sync_sem,
         .value = nval,
         .stageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      };
      VkSubmitInfo2 xsi = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
         .commandBufferInfoCount = 1,
         .pCommandBufferInfos = &cbi_s,
         .signalSemaphoreInfoCount = 1,
         .pSignalSemaphoreInfos = &sig_s,
      };
      g_vk_qsubmit2(g_dh_xfer_q, 1, &xsi, VK_NULL_HANDLE);
      VkSemaphoreWaitInfo wi = {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
         .semaphoreCount = 1,
         .pSemaphores = &g_dh_sync_sem,
         .pValues = &nval,
      };
      g_vk_wait_sems(dev, &wi, UINT64_MAX);
   }
}

static inline void dh_push_pre_reg(struct dh_vram_heap *h, uint32_t s0, uint32_t s1) {
   uint64_t off = (uint64_t)s0 << DH_GRAN_SHIFT;
   uint64_t end = (uint64_t)s1 << DH_GRAN_SHIFT;
   if (end > h->size) end = h->size;
   if (end <= off) return;
   uint64_t len = end - off;
   if (h->pre_cnt > 0U) {
      VkBufferCopy *prev = &h->pre_regs[h->pre_cnt - 1U];
      if (prev->srcOffset + prev->size == off) {
         prev->size += len;
         h->pre_slots += (s1 - s0);
         h->pre_bytes += len;
         return;
      }
   }
   if (h->pre_cnt >= h->pre_cap) {
      uint32_t nc = h->pre_cap ? h->pre_cap * 2U : 256U;
      VkBufferCopy *nr = realloc(h->pre_regs, (size_t)nc * sizeof(*nr));
      if (!nr) return;
      h->pre_regs = nr;
      h->pre_cap = nc;
   }
   h->pre_regs[h->pre_cnt].srcOffset = off;
   h->pre_regs[h->pre_cnt].dstOffset = off;
   h->pre_regs[h->pre_cnt].size = len;
   h->pre_cnt++;
   h->pre_slots += (s1 - s0);
   h->pre_bytes += len;
}

static void dh_collect_heap_dirty_locked(struct dh_vram_heap *h) {
   if (!__atomic_exchange_n(&h->dirty_any, 0U, __ATOMIC_SEQ_CST))
      return;
   uint32_t s_run_start = UINT32_MAX;
   uint32_t s_run_end = 0;
   for (uint32_t sw = 0; sw < h->n_sum; sw++) {
      uint64_t sbits = __atomic_exchange_n(&h->dirty_sum[sw], 0ULL, __ATOMIC_ACQ_REL);
      if (!sbits) {
         if (s_run_start != UINT32_MAX) {
            dh_push_pre_reg(h, s_run_start, s_run_end);
            s_run_start = UINT32_MAX;
         }
         continue;
      }
      while (sbits) {
         uint32_t sb = (uint32_t)__builtin_ctzll(sbits);
         sbits &= sbits - 1ULL;
         uint32_t w = (sw << 6) + sb;
         if (w >= h->n_words) break;
         uint64_t bits = __atomic_exchange_n(&h->dirty_bits[w], 0ULL, __ATOMIC_ACQ_REL);
         if (!bits) continue;

         uint32_t wbase = w << 6;
         if (s_run_start != UINT32_MAX && s_run_end != wbase) {
            dh_push_pre_reg(h, s_run_start, s_run_end);
            s_run_start = UINT32_MAX;
         }
         if (bits == ~0ULL && wbase + 64U <= h->n_slots) {
            if (s_run_start == UINT32_MAX) s_run_start = wbase;
            s_run_end = wbase + 64U;
            continue;
         }
         while (bits) {
            uint32_t b0 = (uint32_t)__builtin_ctzll(bits);
            uint64_t shifted = bits >> b0;
            uint32_t rlen = (shifted == ~0ULL) ? (64U - b0) : (uint32_t)__builtin_ctzll(~shifted);
            if (b0 + rlen > 64U) rlen = 64U - b0;
            uint64_t rmask = (rlen == 64U) ? ~0ULL : (((1ULL << rlen) - 1ULL) << b0);
            bits &= ~rmask;
            uint32_t rs = wbase + b0;
            uint32_t re = rs + rlen;
            if (rs >= h->n_slots) break;
            if (re > h->n_slots) re = h->n_slots;
            if (s_run_start != UINT32_MAX && s_run_end == rs) {
               s_run_end = re;
            } else {
               if (s_run_start != UINT32_MAX)
                  dh_push_pre_reg(h, s_run_start, s_run_end);
               s_run_start = rs;
               s_run_end = re;
            }
         }
      }
   }
   if (s_run_start != UINT32_MAX)
      dh_push_pre_reg(h, s_run_start, s_run_end);
}

static void dh_precollect_dirty_job(void *ctx) {
   (void)ctx;
   if (pthread_mutex_trylock(&g_dh_mtx) != 0)
      return;
   for (uint32_t i = 0; i < g_dh_hwm; i++) {
      struct dh_vram_heap *h = &g_dh_tab[i];
      if (!h->active) continue;
      if (__atomic_load_n(&h->dirty_any, __ATOMIC_RELAXED))
         dh_collect_heap_dirty_locked(h);
   }
   pthread_mutex_unlock(&g_dh_mtx);
}

/* Record strictly-contiguous dirty runs (consuming any pre-collected worker spans) into cb. */
static void dh_record_dirty_copies_locked(
   VkDevice dev, VkCommandBuffer cb, bool allow_stage_submit,
   uint64_t *out_slots, uint64_t *out_bytes, uint64_t *out_ops)
{
   uint64_t tot_slots = 0, tot_bytes = 0, tot_ops = 0;

   for (uint32_t i = 0; i < g_dh_hwm; i++) {
      struct dh_vram_heap *h = &g_dh_tab[i];
      if (!h->active || h->dev != dev) continue;
      dh_collect_heap_dirty_locked(h);
      bool want_zero = h->need_zero_init;
      uint32_t n_regs = h->pre_cnt;
      if (!want_zero && n_regs == 0U) continue;

      const VkBufferCopy *regs = h->pre_regs;
      uint64_t h_bytes = h->pre_bytes;
      tot_slots += h->pre_slots;
      tot_bytes += h->pre_bytes;
      h->pre_cnt = 0U;
      h->pre_slots = 0ULL;
      h->pre_bytes = 0ULL;

      if (h->is_virtual && h->virt_cpu) {
         if (h_bytes > (256U << 10) && allow_stage_submit && dh_stage_ensure_locked(dev)) {
            bool do_zero = h->need_zero_init;
            h->need_zero_init = false;
            dh_upload_virtual_bulk_locked(dev, h, regs, n_regs, do_zero);
            continue;
         }
         bool did_zero = false;
         if (h->need_zero_init) {
            h->need_zero_init = false;
            g_vk_cmd_fill_buf(cb, h->vram_buf, 0, h->size, 0);
            VkMemoryBarrier2 zb = {
               .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
               .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
               .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
               .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
               .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            };
            VkDependencyInfo zdi = {
               .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
               .memoryBarrierCount = 1,
               .pMemoryBarriers = &zb,
            };
            g_vk_cmd_bar2(cb, &zdi);
            did_zero = true;
         }
         if (n_regs > 0 && g_vk_cmd_update_buf) {
            for (uint32_t r = 0; r < n_regs; r++) {
               uint64_t off = regs[r].srcOffset;
               uint64_t rem = regs[r].size;
               while (rem > 0) {
                  uint64_t chunk = (rem > 65536ULL) ? 65536ULL : rem;
                  g_vk_cmd_update_buf(cb, h->vram_buf, off, chunk, (const uint8_t *)h->virt_cpu + off);
                  off += chunk;
                  rem -= chunk;
                  tot_ops++;
               }
            }
         } else if (did_zero) {
            tot_ops++;
         }
         continue;
      }

      bool did_zero = false;
      if (h->need_zero_init) {
         h->need_zero_init = false;
         g_vk_cmd_fill_buf(cb, h->vram_buf, 0, h->size, 0);
         VkMemoryBarrier2 zb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         };
         VkDependencyInfo zdi = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &zb,
         };
         g_vk_cmd_bar2(cb, &zdi);
         did_zero = true;
      }
      if (n_regs > 0) {
         g_vk_cmd_copy_buf(cb, h->host_buf, h->vram_buf, n_regs, regs);
         tot_ops += n_regs;
      } else if (did_zero) {
         tot_ops++;
      }
   }
   *out_slots = tot_slots;
   *out_bytes = tot_bytes;
   *out_ops = tot_ops;
}

static inline VkResult vk_qsubmit2_locked(VkQueue queue, uint32_t submitCount,
                                          const VkSubmitInfo2 *pSubmits, VkFence fence)
{
   uint32_t n = __atomic_load_n(&g_dh_q_cnt, __ATOMIC_ACQUIRE);
   pthread_mutex_t *mtx = &g_vk_unreg_q_mtx;
   for (uint32_t i = 0; i < n; i++) {
      if (g_dh_qs[i].queue == queue && __atomic_load_n(&g_dh_qs[i].active, __ATOMIC_ACQUIRE)) {
         mtx = &g_dh_qs[i].submit_mtx;
         break;
      }
   }
   pthread_mutex_lock(mtx);
   VkResult vr = g_vk_qsubmit2(queue, submitCount, pSubmits, fence);
   pthread_mutex_unlock(mtx);
   return vr;
}

static VKAPI_ATTR VkResult VKAPI_CALL d3d_hook_vkQueueSubmit2(
   VkQueue queue, uint32_t submitCount, const VkSubmitInfo2 *pSubmits, VkFence fence)
{
   /* Fast-path swap for WSI 2:1 YCoCg422 pre-recorded compute pack + DMA CBs */
   if (submitCount > 0 && pSubmits && __atomic_load_n(&g_sc_cb_swap_cnt, __ATOMIC_ACQUIRE) > 0) {
      bool matched = false;
      uint32_t nsw = __atomic_load_n(&g_sc_cb_swap_cnt, __ATOMIC_ACQUIRE);
      for (uint32_t s = 0; s < submitCount && !matched; s++) {
         for (uint32_t c = 0; c < pSubmits[s].commandBufferInfoCount && !matched; c++) {
            VkCommandBuffer cb = pSubmits[s].pCommandBufferInfos[c].commandBuffer;
            for (uint32_t k = 0; k < nsw; k++) {
               if (g_sc_cb_swaps[k].orig_cb == cb) { matched = true; break; }
            }
         }
      }
      if (matched) {
         VkSubmitInfo2 s_stk[8];
         VkCommandBufferSubmitInfo c_stk[32];
         VkSubmitInfo2 *subs = (submitCount <= 8U) ? s_stk : malloc((size_t)submitCount * sizeof(*subs));
         memcpy(subs, pSubmits, (size_t)submitCount * sizeof(*subs));
         uint32_t c_used = 0;
         pthread_mutex_lock(&g_sc_swap_mtx);
         for (uint32_t s = 0; s < submitCount; s++) {
            uint32_t nc = subs[s].commandBufferInfoCount;
            if (nc > 0 && c_used + nc <= 32U) {
               VkCommandBufferSubmitInfo *dst = &c_stk[c_used];
               memcpy(dst, subs[s].pCommandBufferInfos, (size_t)nc * sizeof(*dst));
               for (uint32_t c = 0; c < nc; c++) {
                  for (uint32_t k = 0; k < g_sc_cb_swap_cnt; k++) {
                     if (g_sc_cb_swaps[k].orig_cb == dst[c].commandBuffer) {
                        dst[c].commandBuffer = g_sc_cb_swaps[k].repl_cb;
                        break;
                     }
                  }
               }
               subs[s].pCommandBufferInfos = dst;
               c_used += nc;
            }
         }
         pthread_mutex_unlock(&g_sc_swap_mtx);
         VkResult svr = vk_qsubmit2_locked(queue, submitCount, subs, fence);
         if (subs != s_stk) free(subs);
         return svr;
      }
   }
   if (submitCount == 0 || !pSubmits ||
       (__atomic_load_n(&g_dh_hwm, __ATOMIC_ACQUIRE) == 0 &&
        __atomic_load_n(&g_sh_vk_pend_any, __ATOMIC_ACQUIRE) == 0))
      return vk_qsubmit2_locked(queue, submitCount, pSubmits, fence);

   /* Find first submit that actually runs command buffers */
   uint32_t first_cb_sub = UINT32_MAX;
   for (uint32_t i = 0; i < submitCount; i++) {
      if (pSubmits[i].commandBufferInfoCount > 0) { first_cb_sub = i; break; }
   }
   if (first_cb_sub == UINT32_MAX)
      return vk_qsubmit2_locked(queue, submitCount, pSubmits, fence);

   pthread_mutex_lock(&g_dh_mtx);
   struct dh_q_state *qs = NULL;
   for (uint32_t i = 0; i < g_dh_q_cnt; i++) {
      if (g_dh_qs[i].active && g_dh_qs[i].queue == queue) { qs = &g_dh_qs[i]; break; }
   }
   if (!qs || !qs->is_gfx_or_comp) {
      pthread_mutex_unlock(&g_dh_mtx);
      return vk_qsubmit2_locked(queue, submitCount, pSubmits, fence);
   }

   bool any_dirty = false;
   for (uint32_t i = 0; i < g_dh_hwm; i++) {
      struct dh_vram_heap *h = &g_dh_tab[i];
      if (!h->active || h->dev != qs->dev) continue;
      if (h->need_zero_init || h->pre_cnt > 0U || __atomic_load_n(&h->dirty_any, __ATOMIC_SEQ_CST)) {
         any_dirty = true;
         break;
      }
   }

   /* Fast Path (V2): Dedicated hardware TRANSFER (Copy Engine) VkQueue!
    * Unified DMA batch: fuses both UPLOAD shadow buffer copies (g_sh_vk_pend) AND
    * descriptor-heap shadow copies into ONE single VkCommandBuffer + ONE g_dh_sync_sem! */
   if (g_dh_xfer_q != VK_NULL_HANDLE && g_dh_xfer_dev == qs->dev) {
      uint64_t wait_sync_val = 0;
      uint64_t tot_slots = 0, tot_bytes = 0, tot_ops = 0;
      uint32_t sh_vk_ops = 0;
      bool has_sh_pend = (g_sh_vk_pend_cnt > 0);
      bool did_ce_submit = false;
      if ((any_dirty || has_sh_pend) && dh_xfer_ensure_pool_locked(qs->dev)) {
         uint32_t cbi = g_dh_xfer_next_cb++ & (DH_Q_CBS - 1U);
         if (g_dh_xfer_cb_seq[cbi] > 0) {
            uint64_t dv = 0;
            if (g_vk_get_sem_val(qs->dev, g_dh_sync_sem, &dv) == VK_SUCCESS && dv < g_dh_xfer_cb_seq[cbi]) {
               VkSemaphoreWaitInfo wi = {
                  .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
                  .pNext = NULL,
                  .flags = 0,
                  .semaphoreCount = 1,
                  .pSemaphores = &g_dh_sync_sem,
                  .pValues = &g_dh_xfer_cb_seq[cbi],
               };
               g_vk_wait_sems(qs->dev, &wi, UINT64_MAX);
            }
         }
         VkCommandBuffer xcb = g_dh_xfer_cbs[cbi];
         g_vk_reset_cb(xcb, 0);
         VkCommandBufferBeginInfo bi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .pNext = NULL,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            .pInheritanceInfo = NULL,
         };
         g_vk_begin_cb(xcb, &bi);
         if (has_sh_pend) {
            uint64_t next_sv = g_dh_sync_val + 1ULL;
            VkBufferCopy bregs[256];
            uint32_t nb = 0;
            VkBuffer cur_s = VK_NULL_HANDLE, cur_d = VK_NULL_HANDLE;
            for (uint32_t k = 0; k < g_sh_vk_pend_cnt; k++) {
               struct sh_vk_pend_copy *pc = &g_sh_vk_pend[k];
               if (pc->rec) {
                  __atomic_store_n(&pc->rec->last_dh_sync_val, next_sv, __ATOMIC_RELEASE);
                  __atomic_sub_fetch(&pc->rec->vk_pend_refs, 1U, __ATOMIC_RELEASE);
               }
               if ((pc->src_buf != cur_s || pc->dst_buf != cur_d || nb == 256U) && nb > 0) {
                  g_vk_cmd_copy_buf(xcb, cur_s, cur_d, nb, bregs);
                  sh_vk_ops++;
                  nb = 0;
               }
               cur_s = pc->src_buf;
               cur_d = pc->dst_buf;
               bregs[nb].srcOffset = pc->off;
               bregs[nb].dstOffset = pc->off;
               bregs[nb].size = pc->len;
               nb++;
            }
            if (nb > 0) {
               g_vk_cmd_copy_buf(xcb, cur_s, cur_d, nb, bregs);
               sh_vk_ops++;
            }
            g_sh_vk_pend_cnt = 0;
            __atomic_store_n(&g_sh_vk_pend_any, 0U, __ATOMIC_RELEASE);
         }
         if (any_dirty)
            dh_record_dirty_copies_locked(qs->dev, xcb, true, &tot_slots, &tot_bytes, &tot_ops);
         g_vk_end_cb(xcb);
         if (tot_ops > 0 || sh_vk_ops > 0) {
            uint64_t nval = ++g_dh_sync_val;
            g_dh_xfer_cb_seq[cbi] = nval;
            VkCommandBufferSubmitInfo cbi_s = {
               .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
               .commandBuffer = xcb,
            };
            VkSemaphoreSubmitInfo sig_s = {
               .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
               .semaphore = g_dh_sync_sem,
               .value = nval,
               .stageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            };
            VkSubmitInfo2 xsi = {
               .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
               .commandBufferInfoCount = 1,
               .pCommandBufferInfos = &cbi_s,
               .signalSemaphoreInfoCount = 1,
               .pSignalSemaphoreInfos = &sig_s,
            };
            g_vk_qsubmit2(g_dh_xfer_q, 1, &xsi, VK_NULL_HANDLE);
            wait_sync_val = nval;
            did_ce_submit = true;
         } else {
            g_dh_xfer_next_cb--;
         }
      }
      if (wait_sync_val == 0 && g_dh_sync_dev == qs->dev && g_dh_sync_sem &&
          qs->seen_dh_val < g_dh_sync_val) {
         wait_sync_val = g_dh_sync_val;
      }
      VkSemaphore wait_sem = g_dh_sync_sem;
      if (wait_sync_val > 0) qs->seen_dh_val = wait_sync_val;
      pthread_mutex_unlock(&g_dh_mtx);

      if (did_ce_submit) {
         if (sh_vk_ops > 0) __atomic_fetch_add(&g_sh_submits, 1, __ATOMIC_RELAXED);
         if (tot_ops > 0) {
            __atomic_fetch_add(&g_dh_stat_syncs, 1, __ATOMIC_RELAXED);
            __atomic_fetch_add(&g_dh_stat_slots, tot_slots, __ATOMIC_RELAXED);
            __atomic_fetch_add(&g_dh_stat_bytes, tot_bytes, __ATOMIC_RELAXED);
            __atomic_fetch_add(&g_dh_stat_ops, tot_ops, __ATOMIC_RELAXED);
         }
      }

      if (wait_sync_val == 0 || !wait_sem)
         return vk_qsubmit2_locked(queue, submitCount, pSubmits, fence);

      VkSubmitInfo2 sub_stk[8];
      VkSubmitInfo2 *subs = (submitCount <= 8U) ? sub_stk : malloc((size_t)submitCount * sizeof(*subs));
      memcpy(subs, pSubmits, (size_t)submitCount * sizeof(*subs));
      VkSemaphoreSubmitInfo wait_stk[16];
      uint32_t nw = subs[first_cb_sub].waitSemaphoreInfoCount + 1U;
      VkSemaphoreSubmitInfo *waits = (nw <= 16U) ? wait_stk : malloc((size_t)nw * sizeof(*waits));
      if (subs[first_cb_sub].waitSemaphoreInfoCount)
         memcpy(waits, subs[first_cb_sub].pWaitSemaphoreInfos,
                (size_t)subs[first_cb_sub].waitSemaphoreInfoCount * sizeof(*waits));
      memset(&waits[nw - 1U], 0, sizeof(waits[0]));
      waits[nw - 1U].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
      waits[nw - 1U].semaphore = wait_sem;
      waits[nw - 1U].value = wait_sync_val;
      /* Covers VERTEX_INPUT (shadowed VB/IB), ACCELERATION_STRUCTURE_BUILD/COPY (shadowed RTAS
       * geometry/instances/transforms), and all shader stages (shadowed CBV/SRV/SBT + descriptor heaps);
       * leaves TOP_OF_PIPE, DRAW_INDIRECT, COMMAND_PREPROCESS_EXT, and TRANSFER unblocked! */
      waits[nw - 1U].stageMask =
         VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
         VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
         VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR |
         VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
         VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR;
      subs[first_cb_sub].waitSemaphoreInfoCount = nw;
      subs[first_cb_sub].pWaitSemaphoreInfos = waits;

      VkResult vr = vk_qsubmit2_locked(queue, submitCount, subs, fence);
      if (waits != wait_stk) free(waits);
      if (subs != sub_stk) free(subs);
      return vr;
   }

   /* Fallback path if no dedicated TRANSFER queue was available */
   bool need_cross_wait = (g_dh_sync_dev == qs->dev && g_dh_sync_sem &&
                           g_dh_last_writer_q != VK_NULL_HANDLE &&
                           g_dh_last_writer_q != queue &&
                           qs->seen_dh_val < g_dh_sync_val);

   if (!any_dirty && !need_cross_wait) {
      pthread_mutex_unlock(&g_dh_mtx);
      return vk_qsubmit2_locked(queue, submitCount, pSubmits, fence);
   }

   VkCommandBuffer prep_cb = VK_NULL_HANDLE;
   uint64_t new_q_seq = 0;
   uint64_t new_sync_val = 0;
   uint64_t wait_sync_val = need_cross_wait ? g_dh_sync_val : 0;
   uint64_t tot_slots = 0, tot_bytes = 0, tot_ops = 0;

   if (any_dirty && dh_q_ensure_pool_locked(qs)) {
      uint32_t cbi = qs->next_cb++ & (DH_Q_CBS - 1U);
      if (qs->cb_seq[cbi] > 0) {
         uint64_t dv = 0;
         if (g_vk_get_sem_val(qs->dev, qs->done_sem, &dv) == VK_SUCCESS && dv < qs->cb_seq[cbi]) {
            VkSemaphoreWaitInfo wi = {
               .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
               .pNext = NULL,
               .flags = 0,
               .semaphoreCount = 1,
               .pSemaphores = &qs->done_sem,
               .pValues = &qs->cb_seq[cbi],
            };
            g_vk_wait_sems(qs->dev, &wi, UINT64_MAX);
         }
      }
      prep_cb = qs->cbs[cbi];
      g_vk_reset_cb(prep_cb, 0);
      VkCommandBufferBeginInfo bi = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .pNext = NULL,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
         .pInheritanceInfo = NULL,
      };
      g_vk_begin_cb(prep_cb, &bi);
      /* Pre-copy WAR barrier: prevent inline CE from overwriting live VRAM descriptors
       * still being read by prior graphics/compute/CUBIN passes on this queue! */
      {
         VkMemoryBarrier2 pre_mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT | VK_ACCESS_2_SHADER_READ_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         };
         VkDependencyInfo pre_di = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &pre_mb,
         };
         g_vk_cmd_bar2(prep_cb, &pre_di);
      }
      dh_record_dirty_copies_locked(qs->dev, prep_cb, false, &tot_slots, &tot_bytes, &tot_ops);

      if (tot_ops > 0) {
         VkMemoryBarrier2 mb = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
            .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT | VK_ACCESS_2_SHADER_READ_BIT,
         };
         VkDependencyInfo di = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .memoryBarrierCount = 1,
            .pMemoryBarriers = &mb,
         };
         g_vk_cmd_bar2(prep_cb, &di);
         g_vk_end_cb(prep_cb);
         new_q_seq = ++qs->seq;
         qs->cb_seq[cbi] = new_q_seq;
         new_sync_val = ++g_dh_sync_val;
         g_dh_last_writer_q = queue;
         qs->seen_dh_val = new_sync_val;
      } else {
         g_vk_end_cb(prep_cb);
         prep_cb = VK_NULL_HANDLE;
         qs->next_cb--;
      }
   }

   if (!prep_cb && !need_cross_wait) {
      pthread_mutex_unlock(&g_dh_mtx);
      return vk_qsubmit2_locked(queue, submitCount, pSubmits, fence);
   }

   /* Patch pSubmits[first_cb_sub] with prep_cb + timeline sync semaphores */
   VkSubmitInfo2 sub_stk[8];
   VkSubmitInfo2 *subs = (submitCount <= 8U) ? sub_stk : malloc((size_t)submitCount * sizeof(*subs));
   memcpy(subs, pSubmits, (size_t)submitCount * sizeof(*subs));

   VkCommandBufferSubmitInfo cb_stk[32];
   VkCommandBufferSubmitInfo *cbs = NULL;
   if (prep_cb) {
      uint32_t nc = subs[first_cb_sub].commandBufferInfoCount + 1U;
      cbs = (nc <= 32U) ? cb_stk : malloc((size_t)nc * sizeof(*cbs));
      memset(&cbs[0], 0, sizeof(cbs[0]));
      cbs[0].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
      cbs[0].commandBuffer = prep_cb;
      memcpy(&cbs[1], subs[first_cb_sub].pCommandBufferInfos,
             (size_t)subs[first_cb_sub].commandBufferInfoCount * sizeof(*cbs));
      subs[first_cb_sub].commandBufferInfoCount = nc;
      subs[first_cb_sub].pCommandBufferInfos = cbs;
   }

   VkSemaphoreSubmitInfo wait_stk[16];
   VkSemaphoreSubmitInfo *waits = NULL;
   if (wait_sync_val > 0 && g_dh_sync_sem) {
      uint32_t nw = subs[first_cb_sub].waitSemaphoreInfoCount + 1U;
      waits = (nw <= 16U) ? wait_stk : malloc((size_t)nw * sizeof(*waits));
      if (subs[first_cb_sub].waitSemaphoreInfoCount)
         memcpy(waits, subs[first_cb_sub].pWaitSemaphoreInfos,
                (size_t)subs[first_cb_sub].waitSemaphoreInfoCount * sizeof(*waits));
      memset(&waits[nw - 1U], 0, sizeof(waits[0]));
      waits[nw - 1U].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
      waits[nw - 1U].semaphore = g_dh_sync_sem;
      waits[nw - 1U].value = wait_sync_val;
      waits[nw - 1U].stageMask = prep_cb ? VK_PIPELINE_STAGE_2_TRANSFER_BIT : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      subs[first_cb_sub].waitSemaphoreInfoCount = nw;
      subs[first_cb_sub].pWaitSemaphoreInfos = waits;
      if (!prep_cb) qs->seen_dh_val = wait_sync_val;
   }

   VkSemaphoreSubmitInfo sig_stk[16];
   VkSemaphoreSubmitInfo *sigs = NULL;
   if (prep_cb) {
      uint32_t add_s = (g_dh_sync_sem ? 2U : 1U);
      uint32_t ns = subs[first_cb_sub].signalSemaphoreInfoCount + add_s;
      sigs = (ns <= 16U) ? sig_stk : malloc((size_t)ns * sizeof(*sigs));
      if (subs[first_cb_sub].signalSemaphoreInfoCount)
         memcpy(sigs, subs[first_cb_sub].pSignalSemaphoreInfos,
                (size_t)subs[first_cb_sub].signalSemaphoreInfoCount * sizeof(*sigs));
      uint32_t k = subs[first_cb_sub].signalSemaphoreInfoCount;
      memset(&sigs[k], 0, sizeof(sigs[k]));
      sigs[k].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
      sigs[k].semaphore = qs->done_sem;
      sigs[k].value = new_q_seq;
      sigs[k].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
      k++;
      if (g_dh_sync_sem) {
         memset(&sigs[k], 0, sizeof(sigs[k]));
         sigs[k].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
         sigs[k].semaphore = g_dh_sync_sem;
         sigs[k].value = new_sync_val;
         sigs[k].stageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
      }
      subs[first_cb_sub].signalSemaphoreInfoCount = ns;
      subs[first_cb_sub].pSignalSemaphoreInfos = sigs;
   }

   /* Submit under g_dh_mtx + per-queue submit_mtx so g_dh_sync_sem signals always enter Vulkan in monotonic order! */
   VkResult vr = vk_qsubmit2_locked(queue, submitCount, subs, fence);
   pthread_mutex_unlock(&g_dh_mtx);

   if (sigs && sigs != sig_stk) free(sigs);
   if (waits && waits != wait_stk) free(waits);
   if (cbs && cbs != cb_stk) free(cbs);
   if (subs != sub_stk) free(subs);

   if (prep_cb) {
      __atomic_fetch_add(&g_dh_stat_syncs, 1, __ATOMIC_RELAXED);
      __atomic_fetch_add(&g_dh_stat_slots, tot_slots, __ATOMIC_RELAXED);
      __atomic_fetch_add(&g_dh_stat_bytes, tot_bytes, __ATOMIC_RELAXED);
      __atomic_fetch_add(&g_dh_stat_ops, tot_ops, __ATOMIC_RELAXED);
   }
   return vr;
}

static VKAPI_ATTR void VKAPI_CALL d3d_hook_vkDestroyDevice(
   VkDevice device, const VkAllocationCallbacks *pAllocator)
{
   pthread_mutex_lock(&g_dh_mtx);
   for (uint32_t i = 0; i < g_dh_hwm; i++) {
      if (g_dh_tab[i].active && g_dh_tab[i].dev == device) {
         __atomic_store_n(&g_dh_tab[i].active, false, __ATOMIC_RELEASE);
         __atomic_store_n(&g_dh_tab[i].cpu_start, 0, __ATOMIC_RELEASE);
         __atomic_store_n(&g_dh_tab[i].cpu_end, 0, __ATOMIC_RELEASE);
         if (g_dh_tab[i].vram_buf) g_vk_destroy_buf(device, g_dh_tab[i].vram_buf, NULL);
         if (g_dh_tab[i].vram_mem) g_vk_free_mem(device, g_dh_tab[i].vram_mem, NULL);
         if (g_dh_tab[i].is_virtual && g_dh_tab[i].virt_cpu && g_dh_tab[i].size)
            munmap(g_dh_tab[i].virt_cpu, (size_t)g_dh_tab[i].size);
         g_dh_tab[i].vram_buf = VK_NULL_HANDLE;
         g_dh_tab[i].vram_mem = VK_NULL_HANDLE;
         g_dh_tab[i].virt_cpu = NULL;
         g_dh_tab[i].is_virtual = false;
      }
   }
   if (g_dh_stage_dev == device) {
      if (g_dh_stage_buf) g_vk_destroy_buf(device, g_dh_stage_buf, NULL);
      if (g_dh_stage_mem) d3d_hook_vkFreeMemory(device, g_dh_stage_mem, NULL);
      g_dh_stage_buf = VK_NULL_HANDLE;
      g_dh_stage_mem = VK_NULL_HANDLE;
      g_dh_stage_ptr = NULL;
      g_dh_stage_dev = VK_NULL_HANDLE;
   }
   for (uint32_t i = 0; i < g_dh_q_cnt; i++) {
      if (g_dh_qs[i].active && g_dh_qs[i].dev == device) {
         if (g_dh_qs[i].pool) g_vk_destroy_cpool(device, g_dh_qs[i].pool, NULL);
         if (g_dh_qs[i].done_sem) g_vk_destroy_sem(device, g_dh_qs[i].done_sem, NULL);
         g_dh_qs[i].active = false;
      }
   }
   if (g_dh_xfer_dev == device) {
      if (g_dh_xfer_pool) g_vk_destroy_cpool(device, g_dh_xfer_pool, NULL);
      g_dh_xfer_pool = VK_NULL_HANDLE;
      g_dh_xfer_q = VK_NULL_HANDLE;
      g_dh_xfer_dev = VK_NULL_HANDLE;
      g_dh_xfer_fam = UINT32_MAX;
      g_dh_xfer_next_cb = 0;
      memset(g_dh_xfer_cb_seq, 0, sizeof(g_dh_xfer_cb_seq));
   }
   if (g_sc_pack_dev == device) {
      g_sc_pack_dev = VK_NULL_HANDLE;
      g_sc_pack_fam = UINT32_MAX;
   }
   if (g_dh_sync_dev == device) {
      if (g_dh_sync_sem) g_vk_destroy_sem(device, g_dh_sync_sem, NULL);
      g_dh_sync_sem = VK_NULL_HANDLE;
      g_dh_sync_dev = VK_NULL_HANDLE;
      g_dh_last_writer_q = VK_NULL_HANDLE;
      g_dh_sync_val = 0;
   }
   memset(g_vk_big_bufs, 0, sizeof(g_vk_big_bufs));
   for (uint32_t k = 0; k < g_sh_vk_pend_cnt; k++) {
      if (g_sh_vk_pend[k].rec)
         __atomic_sub_fetch(&g_sh_vk_pend[k].rec->vk_pend_refs, 1U, __ATOMIC_RELEASE);
   }
   g_sh_vk_pend_cnt = 0;
   __atomic_store_n(&g_sh_vk_pend_any, 0U, __ATOMIC_RELEASE);
   pthread_mutex_unlock(&g_dh_mtx);
   if (g_vk_destroy_dev) g_vk_destroy_dev(device, pAllocator);
}

static inline uint32_t d3d_u64_bk(uint64_t k) {
   k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33;
   return (uint32_t)(k & (D3D12_MEM_BUCKETS - 1U));
}

static VKAPI_ATTR VkResult VKAPI_CALL d3d_hook_vkAllocateMemory(
   VkDevice device, const VkMemoryAllocateInfo *pAllocateInfo,
   const VkAllocationCallbacks *pAllocator, VkDeviceMemory *pMemory)
{
   uint32_t orig_mt = pAllocateInfo ? pAllocateInfo->memoryTypeIndex : UINT32_MAX;
   uint64_t orig_sz = pAllocateInfo ? pAllocateInfo->allocationSize : 0ULL;
   if (g_vk_ext_host && g_vk_mp_valid && pAllocateInfo &&
       pAllocateInfo->memoryTypeIndex < g_vk_mp.memoryTypeCount) {
      VkMemoryPropertyFlags flags = g_vk_mp.memoryTypes[pAllocateInfo->memoryTypeIndex].propertyFlags;
      bool has_import = false;
      for (const VkBaseInStructure *pn = (const VkBaseInStructure *)pAllocateInfo->pNext; pn; pn = pn->pNext) {
         if (pn->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT ||
             pn->sType == VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR) {
            has_import = true;
            break;
         }
      }
      if ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
          !(flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !has_import) {
         uint32_t slab_idx = 0;
         uint64_t sub_off = 0, gram_off = 0, aligned_sz = 0;
         void *host_ptr = NULL;
         if (nv_vkd_cma_alloc(pAllocateInfo->allocationSize, &slab_idx, &sub_off,
                              &gram_off, &host_ptr, &aligned_sz) && host_ptr) {
            uint32_t mt = pAllocateInfo->memoryTypeIndex;
            if (g_vk_get_hpp) {
               VkMemoryHostPointerPropertiesEXT hpp = {
                  .sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT,
               };
               if (g_vk_get_hpp(device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                host_ptr, &hpp) == VK_SUCCESS) {
                  if (!(hpp.memoryTypeBits & (1U << mt))) {
                     VkMemoryPropertyFlags req = (flags & ~VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) |
                                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                     uint32_t chosen = UINT32_MAX;
                     for (uint32_t i = 0; i < g_vk_mp.memoryTypeCount; i++) {
                        if ((hpp.memoryTypeBits & (1U << i)) &&
                            (g_vk_mp.memoryTypes[i].propertyFlags & req) == req) {
                           chosen = i; break;
                        }
                     }
                     if (chosen == UINT32_MAX) {
                        VkMemoryPropertyFlags min_req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                        for (uint32_t i = 0; i < g_vk_mp.memoryTypeCount; i++) {
                           if ((hpp.memoryTypeBits & (1U << i)) &&
                               (g_vk_mp.memoryTypes[i].propertyFlags & min_req) == min_req) {
                              chosen = i; break;
                           }
                        }
                     }
                     if (chosen != UINT32_MAX) mt = chosen;
                  }
               }
            }
            VkImportMemoryHostPointerInfoEXT imp = {
               .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
               .pNext = pAllocateInfo->pNext,
               .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
               .pHostPointer = host_ptr,
            };
            VkMemoryAllocateInfo mod = *pAllocateInfo;
            mod.pNext = &imp;
            mod.allocationSize = aligned_sz;
            mod.memoryTypeIndex = mt;
            VkResult vr = g_vk_alloc_mem(device, &mod, pAllocator, pMemory);
            if (vr == VK_SUCCESS && pMemory && *pMemory) {
               if (orig_mt < 8U)
                  __atomic_fetch_add(&g_vk_mt_bytes[orig_mt], orig_sz, __ATOMIC_RELAXED);
               struct d3d12_cma_mem_rec *r = malloc(sizeof(*r));
               if (r) {
                  r->handle = (uint64_t)*pMemory;
                  r->slab_idx = slab_idx;
                  r->mt_idx = orig_mt;
                  r->sub_off = sub_off;
                  r->aligned_sz = aligned_sz;
                  r->orig_sz = orig_sz;
                  r->is_cma = true;
                  pthread_mutex_lock(&g_d3d_mem_mtx);
                  uint32_t bk = d3d_u64_bk(r->handle);
                  r->next = g_d3d_mem_tab[bk];
                  g_d3d_mem_tab[bk] = r;
                  pthread_mutex_unlock(&g_d3d_mem_mtx);
               }
               return VK_SUCCESS;
            }
            nv_vkd_cma_free(slab_idx, sub_off, aligned_sz);
         } else {
            fprintf(stderr, "[d3d12-vkd] WARN: CMA alloc failed for size=%llu MiB, falling back to DMA32!\n",
                    (unsigned long long)(pAllocateInfo->allocationSize >> 20));
         }
      }
   }
   VkResult vr = g_vk_alloc_mem(device, pAllocateInfo, pAllocator, pMemory);
   if (vr == VK_SUCCESS && pMemory && *pMemory) {
      if (orig_mt < 8U)
         __atomic_fetch_add(&g_vk_mt_bytes[orig_mt], orig_sz, __ATOMIC_RELAXED);
      struct d3d12_cma_mem_rec *r = malloc(sizeof(*r));
      if (r) {
         r->handle = (uint64_t)*pMemory;
         r->slab_idx = 0;
         r->mt_idx = orig_mt;
         r->sub_off = 0;
         r->aligned_sz = 0;
         r->orig_sz = orig_sz;
         r->is_cma = false;
         pthread_mutex_lock(&g_d3d_mem_mtx);
         uint32_t bk = d3d_u64_bk(r->handle);
         r->next = g_d3d_mem_tab[bk];
         g_d3d_mem_tab[bk] = r;
         pthread_mutex_unlock(&g_d3d_mem_mtx);
      }
   }
   return vr;
}

static VKAPI_ATTR void VKAPI_CALL d3d_hook_vkFreeMemory(
   VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks *pAllocator)
{
   g_vk_free_mem(device, memory, pAllocator);
   if (memory) {
      uint64_t mh = (uint64_t)memory;
      struct d3d12_cma_mem_rec *found = NULL;
      pthread_mutex_lock(&g_d3d_mem_mtx);
      uint32_t bk = d3d_u64_bk(mh);
      for (struct d3d12_cma_mem_rec **pp = &g_d3d_mem_tab[bk]; *pp; pp = &(*pp)->next) {
         if ((*pp)->handle == mh) { found = *pp; *pp = found->next; break; }
      }
      pthread_mutex_unlock(&g_d3d_mem_mtx);
      if (found) {
         if (found->mt_idx < 8U) {
            uint64_t cur = __atomic_load_n(&g_vk_mt_bytes[found->mt_idx], __ATOMIC_RELAXED);
            if (cur >= found->orig_sz)
               __atomic_fetch_sub(&g_vk_mt_bytes[found->mt_idx], found->orig_sz, __ATOMIC_RELAXED);
            else
               __atomic_store_n(&g_vk_mt_bytes[found->mt_idx], 0ULL, __ATOMIC_RELAXED);
         }
         if (found->is_cma)
            nv_vkd_cma_free(found->slab_idx, found->sub_off, found->aligned_sz);
         free(found);
      }
   }
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL d3d_hook_vkGetDeviceProcAddr(VkDevice device, const char *pName) {
   if (pName) {
      if (strcmp(pName, "vkAllocateMemory") == 0) return (PFN_vkVoidFunction)d3d_hook_vkAllocateMemory;
      if (strcmp(pName, "vkFreeMemory") == 0) return (PFN_vkVoidFunction)d3d_hook_vkFreeMemory;
      if (strcmp(pName, "vkDestroyDevice") == 0 && g_vk_destroy_dev) return (PFN_vkVoidFunction)d3d_hook_vkDestroyDevice;
      if (strcmp(pName, "vkCreateImage") == 0 && g_vk_create_img) return (PFN_vkVoidFunction)d3d_hook_vkCreateImage;
      if (strcmp(pName, "vkEndCommandBuffer") == 0 && g_vk_end_cb) return (PFN_vkVoidFunction)d3d_hook_vkEndCommandBuffer;
      if (dh_shadow_enabled()) {
         if (strcmp(pName, "vkCreateBuffer") == 0 && g_vk_create_buf) return (PFN_vkVoidFunction)d3d_hook_vkCreateBuffer;
         if (strcmp(pName, "vkDestroyBuffer") == 0 && g_vk_destroy_buf) return (PFN_vkVoidFunction)d3d_hook_vkDestroyBuffer;
         if (strcmp(pName, "vkBindBufferMemory") == 0 && g_vk_bind_buf_mem) return (PFN_vkVoidFunction)d3d_hook_vkBindBufferMemory;
         if (strcmp(pName, "vkBindBufferMemory2") == 0 && g_vk_bind_buf_mem2) return (PFN_vkVoidFunction)d3d_hook_vkBindBufferMemory2;
         if (strcmp(pName, "vkMapMemory") == 0 && g_vk_map_mem) return (PFN_vkVoidFunction)d3d_hook_vkMapMemory;
         if (strcmp(pName, "vkUnmapMemory") == 0 && g_vk_unmap_mem) return (PFN_vkVoidFunction)d3d_hook_vkUnmapMemory;
         if ((strcmp(pName, "vkGetBufferDeviceAddress") == 0 || strcmp(pName, "vkGetBufferDeviceAddressKHR") == 0) && g_vk_get_bda)
            return (PFN_vkVoidFunction)d3d_hook_vkGetBufferDeviceAddress;
         if (strcmp(pName, "vkGetDeviceQueue") == 0 && g_vk_get_dev_q) return (PFN_vkVoidFunction)d3d_hook_vkGetDeviceQueue;
         if (strcmp(pName, "vkGetDeviceQueue2") == 0 && g_vk_get_dev_q2) return (PFN_vkVoidFunction)d3d_hook_vkGetDeviceQueue2;
         if ((strcmp(pName, "vkQueueSubmit2") == 0 || strcmp(pName, "vkQueueSubmit2KHR") == 0) && g_vk_qsubmit2)
            return (PFN_vkVoidFunction)d3d_hook_vkQueueSubmit2;
         if (strcmp(pName, "vkWriteResourceDescriptorsEXT") == 0 && g_vk_write_res_desc)
            return (PFN_vkVoidFunction)d3d_hook_vkWriteResourceDescriptorsEXT;
         if (strcmp(pName, "vkWriteSamplerDescriptorsEXT") == 0 && g_vk_write_smp_desc)
            return (PFN_vkVoidFunction)d3d_hook_vkWriteSamplerDescriptorsEXT;
      }
   }
   return g_vk_gdpa(device, pName);
}

static VKAPI_ATTR VkResult VKAPI_CALL d3d_hook_vkCreateDevice(
   VkPhysicalDevice pd, const VkDeviceCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator, VkDevice *pDevice)
{
   if (g_vk_inst) {
      PFN_vkGetPhysicalDeviceMemoryProperties fn_mp =
         (PFN_vkGetPhysicalDeviceMemoryProperties)g_vk_gipa(g_vk_inst, "vkGetPhysicalDeviceMemoryProperties");
      if (fn_mp) {
         fn_mp(pd, &g_vk_mp);
         g_vk_mp_valid = true;
         static bool logged_mp = false;
         if (!logged_mp) {
            logged_mp = true;
            for (uint32_t i = 0; i < g_vk_mp.memoryHeapCount; i++) {
               fprintf(stderr, "[d3d12-vkd] VkHeap[%u]: %llu MiB flags=0x%x\n",
                       i, (unsigned long long)(g_vk_mp.memoryHeaps[i].size >> 20),
                       g_vk_mp.memoryHeaps[i].flags);
            }
            for (uint32_t i = 0; i < g_vk_mp.memoryTypeCount; i++) {
               fprintf(stderr, "[d3d12-vkd] VkMemType[%u]: heap=%u flags=0x%x\n",
                       i, g_vk_mp.memoryTypes[i].heapIndex, g_vk_mp.memoryTypes[i].propertyFlags);
            }
         }
      }
      if (!g_vk_get_qfp)
         g_vk_get_qfp = (PFN_vkGetPhysicalDeviceQueueFamilyProperties)g_vk_gipa(g_vk_inst, "vkGetPhysicalDeviceQueueFamilyProperties");
   }
   VkQueueFamilyProperties qfp[32];
   uint32_t qc = 0;
   if (g_vk_get_qfp) {
      qc = 32;
      g_vk_get_qfp(pd, &qc, qfp);
      if (qc > 32U) qc = 32U;
      g_vk_qfam_cnt = qc;
      for (uint32_t i = 0; i < qc; i++) g_vk_qfam_flags[i] = qfp[i].queueFlags;
      static bool logged_qf = false;
      if (!logged_qf) {
         logged_qf = true;
         for (uint32_t i = 0; i < qc; i++)
            fprintf(stderr, "[d3d12-vkd] VkQFam[%u]: flags=0x%x count=%u\n", i, qfp[i].queueFlags, qfp[i].queueCount);
         for (uint32_t i = 0; i < pCreateInfo->queueCreateInfoCount; i++)
            fprintf(stderr, "[d3d12-vkd] VkQReq[%u]: fam=%u count=%u flags=0x%x\n",
                    i, pCreateInfo->pQueueCreateInfos[i].queueFamilyIndex,
                    pCreateInfo->pQueueCreateInfos[i].queueCount, pCreateInfo->pQueueCreateInfos[i].flags);
      }
   }
   bool has_ext = false;
   for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; i++) {
      if (strcmp(pCreateInfo->ppEnabledExtensionNames[i], VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) {
         has_ext = true; break;
      }
   }
   VkDeviceCreateInfo mod = *pCreateInfo;
   const char **exts = NULL;
   if (!has_ext) {
      exts = malloc((pCreateInfo->enabledExtensionCount + 1U) * sizeof(const char *));
      if (exts) {
         memcpy(exts, pCreateInfo->ppEnabledExtensionNames, pCreateInfo->enabledExtensionCount * sizeof(const char *));
         exts[pCreateInfo->enabledExtensionCount] = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
         mod.enabledExtensionCount = pCreateInfo->enabledExtensionCount + 1U;
         mod.ppEnabledExtensionNames = exts;
      }
   }
   /* Reserve up to 2 private hardware queues on COMPUTE|TRANSFER (VkQFam[2] has 3 free on GB205):
    * queue #0 -> DH-VRAM CE copies, queue #1 -> WSI 2:1 YCoCg422 compute pack + DMA! */
   uint32_t req_xfer_fam = UINT32_MAX, req_xfer_idx = 0;
   VkDeviceQueueCreateFlags req_xfer_flags = 0;
   VkDeviceQueueCreateInfo *mod_qci = NULL;
   float *mod_prios = NULL;
   if (dh_shadow_enabled() && qc > 0) {
      uint32_t nqci = pCreateInfo->queueCreateInfoCount;
      uint32_t xfam = UINT32_MAX;
      int found = -1;
      for (int pass = 0; pass < 3 && xfam == UINT32_MAX; pass++) {
         for (uint32_t i = 0; i < qc; i++) {
            if (!(qfp[i].queueFlags & VK_QUEUE_TRANSFER_BIT) || qfp[i].queueCount == 0) continue;
            /* Never pick video decode/encode/optical-flow queues! */
            if (qfp[i].queueFlags & (0x20U | 0x40U | 0x100U)) continue;
            bool is_gfx = (qfp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
            bool is_cmp = (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
            if (pass == 0 && (is_gfx || !is_cmp)) continue;
            if (pass == 1 && (is_gfx || is_cmp)) continue;
            int fi = -1;
            for (uint32_t k = 0; k < nqci; k++) {
               if (pCreateInfo->pQueueCreateInfos[k].queueFamilyIndex == i) { fi = (int)k; break; }
            }
            uint32_t used_q = (fi >= 0) ? pCreateInfo->pQueueCreateInfos[fi].queueCount : 0U;
            if (used_q < qfp[i].queueCount) { xfam = i; found = fi; break; }
         }
      }
      if (xfam != UINT32_MAX) {
         if (found >= 0) {
            uint32_t oc = pCreateInfo->pQueueCreateInfos[found].queueCount;
            mod_qci = malloc((size_t)nqci * sizeof(*mod_qci));
            mod_prios = malloc((size_t)(oc + 1U) * sizeof(float));
            if (mod_qci && mod_prios) {
               memcpy(mod_qci, pCreateInfo->pQueueCreateInfos, (size_t)nqci * sizeof(*mod_qci));
               memcpy(mod_prios, pCreateInfo->pQueueCreateInfos[found].pQueuePriorities, (size_t)oc * sizeof(float));
               mod_prios[oc] = 1.0f;
               mod_qci[found].queueCount = oc + 1U;
               mod_qci[found].pQueuePriorities = mod_prios;
               mod.pQueueCreateInfos = mod_qci;
               req_xfer_fam = xfam;
               req_xfer_idx = oc;
               req_xfer_flags = mod_qci[found].flags;
            }
         } else {
            mod_qci = malloc((size_t)(nqci + 1U) * sizeof(*mod_qci));
            mod_prios = malloc(sizeof(float));
            if (mod_qci && mod_prios) {
               memcpy(mod_qci, pCreateInfo->pQueueCreateInfos, (size_t)nqci * sizeof(*mod_qci));
               mod_prios[0] = 1.0f;
               memset(&mod_qci[nqci], 0, sizeof(mod_qci[nqci]));
               mod_qci[nqci].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
               mod_qci[nqci].queueFamilyIndex = xfam;
               mod_qci[nqci].queueCount = 1U;
               mod_qci[nqci].pQueuePriorities = mod_prios;
               mod.queueCreateInfoCount = nqci + 1U;
               mod.pQueueCreateInfos = mod_qci;
               req_xfer_fam = xfam;
               req_xfer_idx = 0U;
            }
         }
      }
   }
   VkResult vr = g_vk_create_dev(pd, &mod, pAllocator, pDevice);
   if (vr == VK_SUCCESS && pDevice && *pDevice) {
      g_dh_qfam_cnt = 0;
      for (uint32_t i = 0; i < mod.queueCreateInfoCount && g_dh_qfam_cnt < 8U; i++) {
         uint32_t f = mod.pQueueCreateInfos[i].queueFamilyIndex;
         bool dup = false;
         for (uint32_t j = 0; j < g_dh_qfam_cnt; j++) { if (g_dh_qfam_list[j] == f) { dup = true; break; } }
         if (!dup) g_dh_qfam_list[g_dh_qfam_cnt++] = f;
      }
   }
   free(mod_qci);
   free(mod_prios);
   free(exts);
   if (vr == VK_SUCCESS && pDevice && *pDevice) {
      VkDevice d = *pDevice;
      g_vk_alloc_mem      = (PFN_vkAllocateMemory)g_vk_gdpa(d, "vkAllocateMemory");
      g_vk_free_mem       = (PFN_vkFreeMemory)g_vk_gdpa(d, "vkFreeMemory");
      g_vk_destroy_dev    = (PFN_vkDestroyDevice)g_vk_gdpa(d, "vkDestroyDevice");
      g_vk_get_hpp        = (PFN_vkGetMemoryHostPointerPropertiesEXT)g_vk_gdpa(d, "vkGetMemoryHostPointerPropertiesEXT");
      g_vk_create_buf     = (PFN_vkCreateBuffer)g_vk_gdpa(d, "vkCreateBuffer");
      g_vk_destroy_buf    = (PFN_vkDestroyBuffer)g_vk_gdpa(d, "vkDestroyBuffer");
      g_vk_get_buf_mr     = (PFN_vkGetBufferMemoryRequirements)g_vk_gdpa(d, "vkGetBufferMemoryRequirements");
      g_vk_bind_buf_mem   = (PFN_vkBindBufferMemory)g_vk_gdpa(d, "vkBindBufferMemory");
      g_vk_bind_buf_mem2  = (PFN_vkBindBufferMemory2)g_vk_gdpa(d, "vkBindBufferMemory2");
      g_vk_map_mem        = (PFN_vkMapMemory)g_vk_gdpa(d, "vkMapMemory");
      g_vk_unmap_mem      = (PFN_vkUnmapMemory)g_vk_gdpa(d, "vkUnmapMemory");
      g_vk_get_bda        = (PFN_vkGetBufferDeviceAddress)g_vk_gdpa(d, "vkGetBufferDeviceAddress");
      if (!g_vk_get_bda) g_vk_get_bda = (PFN_vkGetBufferDeviceAddress)g_vk_gdpa(d, "vkGetBufferDeviceAddressKHR");
      g_vk_get_dev_q      = (PFN_vkGetDeviceQueue)g_vk_gdpa(d, "vkGetDeviceQueue");
      g_vk_get_dev_q2     = (PFN_vkGetDeviceQueue2)g_vk_gdpa(d, "vkGetDeviceQueue2");
      g_vk_qsubmit2       = (PFN_vkQueueSubmit2)g_vk_gdpa(d, "vkQueueSubmit2");
      if (!g_vk_qsubmit2) g_vk_qsubmit2 = (PFN_vkQueueSubmit2)g_vk_gdpa(d, "vkQueueSubmit2KHR");
      g_vk_write_res_desc = (PFN_vkWriteResourceDescriptorsEXT)g_vk_gdpa(d, "vkWriteResourceDescriptorsEXT");
      g_vk_write_smp_desc = (PFN_vkWriteSamplerDescriptorsEXT)g_vk_gdpa(d, "vkWriteSamplerDescriptorsEXT");
      g_vk_create_cpool   = (PFN_vkCreateCommandPool)g_vk_gdpa(d, "vkCreateCommandPool");
      g_vk_destroy_cpool  = (PFN_vkDestroyCommandPool)g_vk_gdpa(d, "vkDestroyCommandPool");
      g_vk_alloc_cbs      = (PFN_vkAllocateCommandBuffers)g_vk_gdpa(d, "vkAllocateCommandBuffers");
      g_vk_begin_cb       = (PFN_vkBeginCommandBuffer)g_vk_gdpa(d, "vkBeginCommandBuffer");
      g_vk_end_cb         = (PFN_vkEndCommandBuffer)g_vk_gdpa(d, "vkEndCommandBuffer");
      g_vk_reset_cb       = (PFN_vkResetCommandBuffer)g_vk_gdpa(d, "vkResetCommandBuffer");
      g_vk_cmd_copy_buf   = (PFN_vkCmdCopyBuffer)g_vk_gdpa(d, "vkCmdCopyBuffer");
      g_vk_cmd_update_buf = (PFN_vkCmdUpdateBuffer)g_vk_gdpa(d, "vkCmdUpdateBuffer");
      g_vk_cmd_fill_buf   = (PFN_vkCmdFillBuffer)g_vk_gdpa(d, "vkCmdFillBuffer");
      g_vk_cmd_bar2       = (PFN_vkCmdPipelineBarrier2)g_vk_gdpa(d, "vkCmdPipelineBarrier2");
      g_vk_create_sem     = (PFN_vkCreateSemaphore)g_vk_gdpa(d, "vkCreateSemaphore");
      g_vk_destroy_sem    = (PFN_vkDestroySemaphore)g_vk_gdpa(d, "vkDestroySemaphore");
      g_vk_get_sem_val    = (PFN_vkGetSemaphoreCounterValue)g_vk_gdpa(d, "vkGetSemaphoreCounterValue");
      g_vk_wait_sems      = (PFN_vkWaitSemaphores)g_vk_gdpa(d, "vkWaitSemaphores");
      g_vk_create_img     = (PFN_vkCreateImage)g_vk_gdpa(d, "vkCreateImage");
      g_vk_create_iv      = (PFN_vkCreateImageView)g_vk_gdpa(d, "vkCreateImageView");
      g_vk_destroy_iv     = (PFN_vkDestroyImageView)g_vk_gdpa(d, "vkDestroyImageView");
      g_vk_create_sm      = (PFN_vkCreateShaderModule)g_vk_gdpa(d, "vkCreateShaderModule");
      g_vk_destroy_sm     = (PFN_vkDestroyShaderModule)g_vk_gdpa(d, "vkDestroyShaderModule");
      g_vk_create_dsl     = (PFN_vkCreateDescriptorSetLayout)g_vk_gdpa(d, "vkCreateDescriptorSetLayout");
      g_vk_destroy_dsl    = (PFN_vkDestroyDescriptorSetLayout)g_vk_gdpa(d, "vkDestroyDescriptorSetLayout");
      g_vk_create_pl      = (PFN_vkCreatePipelineLayout)g_vk_gdpa(d, "vkCreatePipelineLayout");
      g_vk_destroy_pl     = (PFN_vkDestroyPipelineLayout)g_vk_gdpa(d, "vkDestroyPipelineLayout");
      g_vk_create_cpipes  = (PFN_vkCreateComputePipelines)g_vk_gdpa(d, "vkCreateComputePipelines");
      g_vk_destroy_pipe   = (PFN_vkDestroyPipeline)g_vk_gdpa(d, "vkDestroyPipeline");
      g_vk_create_dpool   = (PFN_vkCreateDescriptorPool)g_vk_gdpa(d, "vkCreateDescriptorPool");
      g_vk_destroy_dpool  = (PFN_vkDestroyDescriptorPool)g_vk_gdpa(d, "vkDestroyDescriptorPool");
      g_vk_alloc_dsets    = (PFN_vkAllocateDescriptorSets)g_vk_gdpa(d, "vkAllocateDescriptorSets");
      g_vk_update_dsets   = (PFN_vkUpdateDescriptorSets)g_vk_gdpa(d, "vkUpdateDescriptorSets");
      g_vk_cmd_bind_pipe  = (PFN_vkCmdBindPipeline)g_vk_gdpa(d, "vkCmdBindPipeline");
      g_vk_cmd_bind_dsets = (PFN_vkCmdBindDescriptorSets)g_vk_gdpa(d, "vkCmdBindDescriptorSets");
      g_vk_cmd_push_const = (PFN_vkCmdPushConstants)g_vk_gdpa(d, "vkCmdPushConstants");
      g_vk_cmd_dispatch   = (PFN_vkCmdDispatch)g_vk_gdpa(d, "vkCmdDispatch");
      g_vk_ext_host       = (g_vk_alloc_mem && g_vk_free_mem && g_vk_get_hpp);
      if (req_xfer_fam != UINT32_MAX && (g_vk_get_dev_q || g_vk_get_dev_q2)) {
         VkQueue xq = VK_NULL_HANDLE;
         if (req_xfer_flags && g_vk_get_dev_q2) {
            VkDeviceQueueInfo2 qi2 = {
               .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2,
               .flags = req_xfer_flags,
               .queueFamilyIndex = req_xfer_fam,
               .queueIndex = req_xfer_idx,
            };
            g_vk_get_dev_q2(d, &qi2, &xq);
         } else if (g_vk_get_dev_q) {
            g_vk_get_dev_q(d, req_xfer_fam, req_xfer_idx, &xq);
         }
         if (xq) {
            pthread_mutex_lock(&g_dh_mtx);
            g_dh_xfer_dev = d;
            g_dh_xfer_q = xq;
            g_dh_xfer_fam = req_xfer_fam;
            g_dh_xfer_pool = VK_NULL_HANDLE;
            g_dh_xfer_next_cb = 0;
            memset(g_dh_xfer_cb_seq, 0, sizeof(g_dh_xfer_cb_seq));
            pthread_mutex_unlock(&g_dh_mtx);
            fprintf(stderr, "[d3d12-vkd] DH-VRAM V2 dedicated TRANSFER queue: fam=%u idx=%u q=%p (qfams=%u)\n",
                    req_xfer_fam, req_xfer_idx, (void *)xq, g_dh_qfam_cnt);
         }
      }
      /* Log enabled advanced extensions for startup visibility */
      if (pCreateInfo && pCreateInfo->ppEnabledExtensionNames) {
         static const char *const k_watch[] = {
            "VK_EXT_descriptor_heap",
            "VK_EXT_device_generated_commands",
            "VK_KHR_device_address_commands",
            "VK_KHR_maintenance11",
            "VK_EXT_ray_tracing_invocation_reorder",
            "VK_NV_ray_tracing_invocation_reorder",
            "VK_KHR_opacity_micromap",
            "VK_EXT_opacity_micromap",
            "VK_NV_ray_tracing_linear_swept_spheres",
            "VK_NV_memory_decompression",
            "VK_KHR_cooperative_matrix",
            "VK_EXT_cooperative_matrix_maintenance1",
            "VK_NV_cooperative_matrix2",
            NULL
         };
         char ebuf[512]; size_t epos = 0; ebuf[0] = '\0';
         for (size_t wi = 0; k_watch[wi]; wi++) {
            for (uint32_t ei = 0; ei < pCreateInfo->enabledExtensionCount; ei++) {
               if (strcmp(pCreateInfo->ppEnabledExtensionNames[ei], k_watch[wi]) == 0) {
                  int n = snprintf(ebuf + epos, sizeof(ebuf) - epos, "%s%s", epos ? ", " : "", k_watch[wi]);
                  if (n > 0 && epos + (size_t)n < sizeof(ebuf)) epos += (size_t)n;
                  break;
               }
            }
         }
         fprintf(stderr, "[d3d12-vkd] Enabled key VK exts (%u total): %s\n",
                 pCreateInfo->enabledExtensionCount, ebuf[0] ? ebuf : "(none)");
      }
      /* Record COMPUTE|TRANSFER family for WSI 2:1 YCoCg422 compute pack CBs on D3D12 COMPUTE queue */
      for (uint32_t i = 0; i < qc; i++) {
         if ((qfp[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT)) == (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT) &&
             !(qfp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
             !(qfp[i].queueFlags & (0x20U | 0x40U | 0x100U))) {
            g_sc_pack_dev = d;
            g_sc_pack_fam = i;
            fprintf(stderr, "[d3d12-vkd] WSI 2:1 YCoCg422 ready on COMPUTE family %u (dev=%p)\n", i, (void *)d);
            break;
         }
      }
   }
   return vr;
}

static VKAPI_ATTR VkResult VKAPI_CALL d3d_hook_vkEnumerateDeviceExtensionProperties(
   VkPhysicalDevice pd, const char *pLayerName, uint32_t *pPropertyCount, VkExtensionProperties *pProperties)
{
   if (!g_vk_enum_dev_exts || !pPropertyCount) return VK_ERROR_INITIALIZATION_FAILED;
   uint32_t raw_cnt = 0;
   VkResult vr = g_vk_enum_dev_exts(pd, pLayerName, &raw_cnt, NULL);
   if (vr != VK_SUCCESS) return vr;
   VkExtensionProperties *raw = raw_cnt ? malloc((size_t)raw_cnt * sizeof(*raw)) : NULL;
   if (raw_cnt && !raw) return VK_ERROR_OUT_OF_HOST_MEMORY;
   if (raw_cnt) {
      vr = g_vk_enum_dev_exts(pd, pLayerName, &raw_cnt, raw);
      if (vr != VK_SUCCESS) { free(raw); return vr; }
   }
   /* All vkd3d-proton 3.2 recommended extensions are exposed directly to NVIDIA 620.85.02:
    * VK_EXT_descriptor_heap, VK_EXT_descriptor_buffer, VK_EXT_device_generated_commands,
    * VK_KHR_device_address_commands, VK_KHR_maintenance11, VK_EXT/NV_ray_tracing_invocation_reorder,
    * VK_KHR/EXT_opacity_micromap, VK_NV_ray_tracing_linear_swept_spheres, VK_NV_memory_decompression,
    * VK_KHR_cooperative_matrix, VK_EXT_cooperative_matrix_maintenance1.
    * Keep only legacy VK_NV_device_generated_commands* and unused extensions hidden. */
   static const char *const k_hidden[] = {
      "VK_EXT_shader_object",
      "VK_KHR_pipeline_binary",
      "VK_KHR_copy_memory_indirect", "VK_NV_copy_memory_indirect",
      "VK_NV_device_generated_commands", "VK_NV_device_generated_commands_compute",
      "VK_EXT_host_image_copy",
      "VK_NV_partitioned_acceleration_structure",
      "VK_NV_ray_tracing_motion_blur",
      "VK_NV_cluster_acceleration_structure",
      "VK_NV_cooperative_vector", "VK_NV_cooperative_matrix_decode_vector",
      NULL
   };
   uint32_t kept = 0;
   uint32_t cap = pProperties ? *pPropertyCount : 0;
   bool trunc = false;
   for (uint32_t i = 0; i < raw_cnt; i++) {
      const char *en = raw[i].extensionName;
      bool hide = false;
      for (size_t j = 0; k_hidden[j]; j++) {
         if (strcmp(en, k_hidden[j]) == 0) { hide = true; break; }
      }
      if (hide) continue;
      if (pProperties) {
         if (kept < cap) pProperties[kept] = raw[i];
         else trunc = true;
      }
      kept++;
   }
   free(raw);
   *pPropertyCount = pProperties ? (kept < cap ? kept : cap) : kept;
   return (pProperties && trunc) ? VK_INCOMPLETE : VK_SUCCESS;
}

/* Cap non-DEVICE_LOCAL (system RAM) heap size & budget to ~1024 MiB so vkd3d-proton
 * and UE5 budget against our real DART DMA32/CMA pool instead of the 8 GiB non-DART HIGH_RAM! */
#define D3D12_SYSMEM_HEAP_CAP_BYTES (1024ULL << 20)

static void cap_sysmem_heaps(VkPhysicalDeviceMemoryProperties *mp,
                             VkPhysicalDeviceMemoryBudgetPropertiesEXT *bud)
{
   for (uint32_t i = 0; i < mp->memoryHeapCount; i++) {
      if (!(mp->memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) {
         if (mp->memoryHeaps[i].size > D3D12_SYSMEM_HEAP_CAP_BYTES)
            mp->memoryHeaps[i].size = D3D12_SYSMEM_HEAP_CAP_BYTES;
         if (bud && bud->heapBudget[i] > D3D12_SYSMEM_HEAP_CAP_BYTES)
            bud->heapBudget[i] = D3D12_SYSMEM_HEAP_CAP_BYTES;
      }
   }
}

static VKAPI_ATTR void VKAPI_CALL d3d_hook_vkGetPhysicalDeviceMemoryProperties(
   VkPhysicalDevice pd, VkPhysicalDeviceMemoryProperties *pMemoryProperties)
{
   if (g_vk_get_mp && pMemoryProperties) {
      g_vk_get_mp(pd, pMemoryProperties);
      cap_sysmem_heaps(pMemoryProperties, NULL);
   }
}

static VKAPI_ATTR void VKAPI_CALL d3d_hook_vkGetPhysicalDeviceMemoryProperties2(
   VkPhysicalDevice pd, VkPhysicalDeviceMemoryProperties2 *pMemoryProperties)
{
   if (g_vk_get_mp2 && pMemoryProperties) {
      g_vk_get_mp2(pd, pMemoryProperties);
      VkPhysicalDeviceMemoryBudgetPropertiesEXT *bud = NULL;
      for (VkBaseOutStructure *pn = (VkBaseOutStructure *)pMemoryProperties->pNext; pn; pn = pn->pNext) {
         if (pn->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT) {
            bud = (VkPhysicalDeviceMemoryBudgetPropertiesEXT *)pn;
            break;
         }
      }
      cap_sysmem_heaps(&pMemoryProperties->memoryProperties, bud);
   }
}

static VKAPI_ATTR VkResult VKAPI_CALL d3d_hook_vkCreateInstance(
   const VkInstanceCreateInfo *pCreateInfo, const VkAllocationCallbacks *pAllocator, VkInstance *pInstance)
{
   VkResult vr = g_vk_create_inst(pCreateInfo, pAllocator, pInstance);
   if (vr == VK_SUCCESS && pInstance && *pInstance) {
      g_vk_inst = *pInstance;
      g_vk_create_dev = (PFN_vkCreateDevice)g_vk_gipa(g_vk_inst, "vkCreateDevice");
      g_vk_gdpa = (PFN_vkGetDeviceProcAddr)g_vk_gipa(g_vk_inst, "vkGetDeviceProcAddr");
      g_vk_enum_dev_exts = (PFN_vkEnumerateDeviceExtensionProperties)g_vk_gipa(g_vk_inst, "vkEnumerateDeviceExtensionProperties");
      g_vk_get_mp = (PFN_vkGetPhysicalDeviceMemoryProperties)g_vk_gipa(g_vk_inst, "vkGetPhysicalDeviceMemoryProperties");
      g_vk_get_mp2 = (PFN_vkGetPhysicalDeviceMemoryProperties2)g_vk_gipa(g_vk_inst, "vkGetPhysicalDeviceMemoryProperties2");
   }
   return vr;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL d3d_hook_vkGetInstanceProcAddr(VkInstance instance, const char *pName) {
   if (!pName) return NULL;
   if (strcmp(pName, "vkCreateInstance") == 0) {
      g_vk_create_inst = (PFN_vkCreateInstance)g_vk_gipa(instance, pName);
      return (PFN_vkVoidFunction)d3d_hook_vkCreateInstance;
   }
   if (strcmp(pName, "vkCreateDevice") == 0) {
      if (!g_vk_create_dev && instance) g_vk_create_dev = (PFN_vkCreateDevice)g_vk_gipa(instance, pName);
      return (PFN_vkVoidFunction)d3d_hook_vkCreateDevice;
   }
   if (strcmp(pName, "vkGetDeviceProcAddr") == 0) {
      if (!g_vk_gdpa && instance) g_vk_gdpa = (PFN_vkGetDeviceProcAddr)g_vk_gipa(instance, pName);
      return (PFN_vkVoidFunction)d3d_hook_vkGetDeviceProcAddr;
   }
   if (strcmp(pName, "vkEnumerateDeviceExtensionProperties") == 0) {
      if (!g_vk_enum_dev_exts && instance)
         g_vk_enum_dev_exts = (PFN_vkEnumerateDeviceExtensionProperties)g_vk_gipa(instance, pName);
      return (PFN_vkVoidFunction)d3d_hook_vkEnumerateDeviceExtensionProperties;
   }
   if (strcmp(pName, "vkGetPhysicalDeviceMemoryProperties") == 0) {
      if (!g_vk_get_mp && instance)
         g_vk_get_mp = (PFN_vkGetPhysicalDeviceMemoryProperties)g_vk_gipa(instance, pName);
      return (PFN_vkVoidFunction)d3d_hook_vkGetPhysicalDeviceMemoryProperties;
   }
   if (strcmp(pName, "vkGetPhysicalDeviceMemoryProperties2") == 0 ||
       strcmp(pName, "vkGetPhysicalDeviceMemoryProperties2KHR") == 0) {
      if (!g_vk_get_mp2 && instance)
         g_vk_get_mp2 = (PFN_vkGetPhysicalDeviceMemoryProperties2)g_vk_gipa(instance, pName);
      return (PFN_vkVoidFunction)d3d_hook_vkGetPhysicalDeviceMemoryProperties2;
   }
   return g_vk_gipa(instance, pName);
}

/* ============================================================================
 * Helpers: wire <-> D3D12 struct conversion
 * ============================================================================ */
static void w_to_res_desc(const struct d3d12_w_res_desc *w, D3D12_RESOURCE_DESC *d) {
   memset(d, 0, sizeof(*d));
   d->Dimension = (D3D12_RESOURCE_DIMENSION)w->dimension;
   d->Alignment = w->alignment;
   d->Width = w->width;
   d->Height = w->height;
   d->DepthOrArraySize = w->depth_or_array;
   d->MipLevels = w->mip_levels;
   d->Format = (DXGI_FORMAT)w->format;
   d->SampleDesc.Count = w->sample_count ? w->sample_count : 1;
   d->SampleDesc.Quality = w->sample_quality;
   d->Layout = (D3D12_TEXTURE_LAYOUT)w->layout;
   d->Flags = (D3D12_RESOURCE_FLAGS)w->flags;
}

static void res_desc_to_w(const D3D12_RESOURCE_DESC *d, struct d3d12_w_res_desc *w) {
   memset(w, 0, sizeof(*w));
   w->dimension = (uint32_t)d->Dimension;
   w->alignment = d->Alignment;
   w->width = d->Width;
   w->height = d->Height;
   w->depth_or_array = d->DepthOrArraySize;
   w->mip_levels = d->MipLevels;
   w->format = (uint32_t)d->Format;
   w->sample_count = d->SampleDesc.Count;
   w->sample_quality = d->SampleDesc.Quality;
   w->layout = (uint32_t)d->Layout;
   w->flags = (uint32_t)d->Flags;
}

static void w_to_heap_props(const struct d3d12_w_heap_props *w, D3D12_HEAP_PROPERTIES *h) {
   memset(h, 0, sizeof(*h));
   h->Type = (D3D12_HEAP_TYPE)w->type;
   h->CPUPageProperty = (D3D12_CPU_PAGE_PROPERTY)w->cpu_page_prop;
   h->MemoryPoolPreference = (D3D12_MEMORY_POOL)w->mem_pool_pref;
   h->CreationNodeMask = w->creation_node_mask;
   h->VisibleNodeMask = w->visible_node_mask;
}

static void w_to_tex_copy_loc(const struct d3d12_w_tex_copy_loc *w, D3D12_TEXTURE_COPY_LOCATION *loc) {
   memset(loc, 0, sizeof(*loc));
   loc->pResource = res_ptr(w->res_handle);
   loc->Type = (D3D12_TEXTURE_COPY_TYPE)w->type;
   if (w->type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX) {
      loc->SubresourceIndex = w->subresource;
   } else {
      loc->PlacedFootprint.Offset = w->fp_offset;
      loc->PlacedFootprint.Footprint.Format = (DXGI_FORMAT)w->fp_format;
      loc->PlacedFootprint.Footprint.Width = w->fp_width;
      loc->PlacedFootprint.Footprint.Height = w->fp_height;
      loc->PlacedFootprint.Footprint.Depth = w->fp_depth;
      loc->PlacedFootprint.Footprint.RowPitch = w->fp_row_pitch;
   }
}

/* ============================================================================
 * Guest Swapchain (D3D12 backbuffers + 1:1 DART CMA READBACK staging -> host Metal)
 * ============================================================================ */
struct d3d12_guest_sc {
   ID3D12Device10           *dev;
   ID3D12CommandQueue       *queue;
   ID3D12CommandQueue       *copy_queue;   /* dedicated hardware DMA Copy Engine (CE) */
   ID3D12CommandQueue       *pack_queue;   /* dedicated D3D12 COMPUTE queue for 2:1 YCoCg422 pack */
   ID3D12Fence              *ready_fence;  /* graphics queue -> copy/pack queue handoff */
   uint64_t                  ready_fence_val;
   uint32_t                  width;
   uint32_t                  height;
   DXGI_FORMAT               format;
   uint32_t                  row_pitch;
   uint32_t                  buffer_count;
   uint32_t                  packed_mode; /* 0=raw 32bpp, 1=2:1 YCoCg422, 2=4:1 4x4 Tile YCoCg */
   ID3D12Resource           *backbufs[D3D12_SC_MAX_BUFS];
   ID3D12Resource           *staging[D3D12_SC_MAX_BUFS];
   uint64_t                  staging_gram_off[D3D12_SC_MAX_BUFS];
   uint64_t                  staging_size;
   ID3D12CommandAllocator   *copy_alloc[D3D12_SC_MAX_BUFS];
   ID3D12GraphicsCommandList *copy_cl[D3D12_SC_MAX_BUFS];
   ID3D12Fence              *copy_fence;
   uint32_t                  copy_sem_id;
   uint64_t                  copy_fence_val;
   uint64_t                  slot_fence[D3D12_SC_MAX_BUFS];
   uint32_t                  prev_idx;
   D3D12_RESOURCE_DESC       buf_desc;
   /* 2:1 YCoCg422 GPU compute pack resources (halves TB4 pcie_tx!) */
   VkDevice                  vk_dev;
   VkImage                   vk_backbuf[D3D12_SC_MAX_BUFS];
   VkFormat                  vk_backbuf_fmt;
   VkBuffer                  vk_staging[D3D12_SC_MAX_BUFS];
   VkBuffer                  pack_vram_buf[D3D12_SC_MAX_BUFS];
   VkDeviceMemory            pack_vram_mem[D3D12_SC_MAX_BUFS];
   VkImageView               pack_views[D3D12_SC_MAX_BUFS];
   VkDescriptorSet           pack_dsets[D3D12_SC_MAX_BUFS];
   VkCommandBuffer           pack_cbs[D3D12_SC_MAX_BUFS];
   VkCommandBuffer           trigger_vk_cb[D3D12_SC_MAX_BUFS];
   VkDescriptorSetLayout     pack_dsl;
   VkPipelineLayout          pack_pl;
   VkPipeline                pack_pipe;
   VkDescriptorPool          pack_dpool;
   VkCommandPool             pack_cpool;
};

static void sc_destroy_pack422(struct d3d12_guest_sc *sc) {
   VkDevice d = sc->vk_dev;
   for (uint32_t i = 0; i < D3D12_SC_MAX_BUFS; i++) {
      if (sc->trigger_vk_cb[i]) {
         sc_cb_swap_remove(sc->trigger_vk_cb[i]);
         sc->trigger_vk_cb[i] = VK_NULL_HANDLE;
      }
   }
   if (!d) { sc->packed_mode = 0U; return; }
   if (sc->pack_cpool && g_vk_destroy_cpool) g_vk_destroy_cpool(d, sc->pack_cpool, NULL);
   sc->pack_cpool = VK_NULL_HANDLE;
   if (sc->pack_dpool && g_vk_destroy_dpool) g_vk_destroy_dpool(d, sc->pack_dpool, NULL);
   sc->pack_dpool = VK_NULL_HANDLE;
   for (uint32_t i = 0; i < D3D12_SC_MAX_BUFS; i++) {
      if (sc->pack_views[i] && g_vk_destroy_iv) g_vk_destroy_iv(d, sc->pack_views[i], NULL);
      sc->pack_views[i] = VK_NULL_HANDLE;
      if (sc->pack_vram_buf[i] && g_vk_destroy_buf) g_vk_destroy_buf(d, sc->pack_vram_buf[i], NULL);
      sc->pack_vram_buf[i] = VK_NULL_HANDLE;
      if (sc->pack_vram_mem[i] && g_vk_free_mem) g_vk_free_mem(d, sc->pack_vram_mem[i], NULL);
      sc->pack_vram_mem[i] = VK_NULL_HANDLE;
      sc->vk_backbuf[i] = VK_NULL_HANDLE;
      sc->vk_staging[i] = VK_NULL_HANDLE;
      sc->pack_dsets[i] = VK_NULL_HANDLE;
      sc->pack_cbs[i] = VK_NULL_HANDLE;
   }
   if (sc->pack_pipe && g_vk_destroy_pipe) g_vk_destroy_pipe(d, sc->pack_pipe, NULL);
   sc->pack_pipe = VK_NULL_HANDLE;
   if (sc->pack_pl && g_vk_destroy_pl) g_vk_destroy_pl(d, sc->pack_pl, NULL);
   sc->pack_pl = VK_NULL_HANDLE;
   if (sc->pack_dsl && g_vk_destroy_dsl) g_vk_destroy_dsl(d, sc->pack_dsl, NULL);
   sc->pack_dsl = VK_NULL_HANDLE;
   sc->vk_dev = VK_NULL_HANDLE;
   sc->packed_mode = 0U;
}

static void sc_drain_one_queue(ID3D12CommandQueue *q, ID3D12Fence *f, uint64_t *val) {
   if (!q || !f || !val) return;
   uint64_t v = ++(*val);
   if (SUCCEEDED(ID3D12CommandQueue_Signal(q, f, v))) {
      while (ID3D12Fence_GetCompletedValue(f) < v)
         usleep(25);
   }
}

static void sc_drain_queues(struct d3d12_guest_sc *sc) {
   if (!sc) return;
   d3d12_vkd_flush_pending_queues();
   if (sc->copy_fence && sc->copy_fence_val > 0) {
      while (ID3D12Fence_GetCompletedValue(sc->copy_fence) < sc->copy_fence_val)
         usleep(25);
   }
   if (sc->ready_fence) {
      sc_drain_one_queue(sc->queue, sc->ready_fence, &sc->ready_fence_val);
      sc_drain_one_queue(sc->pack_queue, sc->ready_fence, &sc->ready_fence_val);
      sc_drain_one_queue(sc->copy_queue, sc->ready_fence, &sc->ready_fence_val);
      ID3D12CommandQueue *dev_qs[D3D12_MAX_QUEUES];
      uint32_t n_dev_qs = 0;
      pthread_mutex_lock(&g_qcoal_mtx);
      for (uint32_t i = 0; i < g_q_sh_cnt && n_dev_qs < D3D12_MAX_QUEUES; i++) {
         struct d3d12_q_sh *qs = g_q_sh_tab[i];
         if (qs && qs->dev_handle == (uint64_t)(uintptr_t)sc->dev && qs->q_handle) {
            ID3D12CommandQueue *cand = (ID3D12CommandQueue *)(uintptr_t)qs->q_handle;
            if (cand != sc->queue && cand != sc->pack_queue && cand != sc->copy_queue)
               dev_qs[n_dev_qs++] = cand;
         }
      }
      pthread_mutex_unlock(&g_qcoal_mtx);
      for (uint32_t i = 0; i < n_dev_qs; i++)
         sc_drain_one_queue(dev_qs[i], sc->ready_fence, &sc->ready_fence_val);
   }
}

static void sc_free_buffers(struct d3d12_guest_sc *sc) {
   sc_drain_queues(sc);
   if (sc->packed_mode != 0U) sc_destroy_pack422(sc);
   for (uint32_t i = 0; i < D3D12_SC_MAX_BUFS; i++) {
      if (sc->copy_cl[i]) { ID3D12GraphicsCommandList_Release(sc->copy_cl[i]); sc->copy_cl[i] = NULL; }
      if (sc->copy_alloc[i]) { ID3D12CommandAllocator_Release(sc->copy_alloc[i]); sc->copy_alloc[i] = NULL; }
      if (sc->staging[i]) {
         ID3D12Resource_Unmap(sc->staging[i], 0, NULL);
         ID3D12Resource_Release(sc->staging[i]);
         sc->staging[i] = NULL;
      }
      if (sc->backbufs[i]) { ID3D12Resource_Release(sc->backbufs[i]); sc->backbufs[i] = NULL; }
      sc->staging_gram_off[i] = 0;
   }
}

static HRESULT sc_alloc_buffers_inner(struct d3d12_guest_sc *sc, uint32_t w, uint32_t h,
                                      DXGI_FORMAT fmt, uint32_t count, bool allow_pack422)
{
   if (count < 2U) count = 2U;
   if (count > D3D12_SC_MAX_BUFS) count = D3D12_SC_MAX_BUFS;
   if (w == 0) w = 1280;
   if (h == 0) h = 720;
   if (fmt == DXGI_FORMAT_UNKNOWN) fmt = DXGI_FORMAT_R8G8B8A8_UNORM;

   const char *pack_env = getenv("NV_D3D12_WSI_PACK");
   const char *p422_env = getenv("NV_D3D12_WSI_PACK_422");
   uint32_t req_mode = 2U; /* default: 4:1 (8 bpp) Adaptive 4x4 Tile YCoCg */
   if (pack_env && pack_env[0] != '\0') {
      if (strcmp(pack_env, "0") == 0 || strcmp(pack_env, "raw") == 0) req_mode = 0U;
      else if (strcmp(pack_env, "422") == 0 || strcmp(pack_env, "1") == 0) req_mode = 1U;
      else req_mode = 2U;
   } else if (p422_env && p422_env[0] == '0') {
      req_mode = 0U;
   }
   bool fmt_ok = (fmt == DXGI_FORMAT_R10G10B10A2_UNORM ||
                  fmt == DXGI_FORMAT_R8G8B8A8_UNORM ||
                  fmt == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB ||
                  fmt == DXGI_FORMAT_B8G8R8A8_UNORM ||
                  fmt == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB);
   bool can_pack = allow_pack422 && (req_mode != 0U) &&
                   fmt_ok && (w >= 64U) && ((req_mode == 2U) || ((w & 1U) == 0U)) &&
                   g_sc_pack_dev && g_sc_pack_fam != UINT32_MAX &&
                   sc->ready_fence && sc->pack_queue &&
                   g_vk_create_sm && g_vk_create_dsl && g_vk_create_pl &&
                   g_vk_create_cpipes && g_vk_create_dpool && g_vk_alloc_dsets &&
                   g_vk_update_dsets && g_vk_create_iv && g_vk_cmd_bind_pipe &&
                   g_vk_cmd_bind_dsets && g_vk_cmd_push_const && g_vk_cmd_dispatch &&
                   g_vk_cmd_copy_buf && g_vk_cmd_bar2;
   uint32_t want_mode = can_pack ? req_mode : 0U;
   bool want_pack = (want_mode != 0U);

   sc->width = w;
   sc->height = h;
   sc->format = fmt;
   sc->buffer_count = count;
   sc->packed_mode = 0U;
   if (want_mode == 2U) {
      uint32_t tiles_x = (w + 3U) / 4U;
      uint32_t tiles_y = (h + 3U) / 4U;
      sc->row_pitch = (tiles_x * 16U + 255U) & ~255U;
      sc->staging_size = ((uint64_t)sc->row_pitch * (uint64_t)tiles_y + 16383ULL) & ~16383ULL;
   } else if (want_mode == 1U) {
      sc->row_pitch = ((w / 2U) * 4U + 255U) & ~255U;
      sc->staging_size = ((uint64_t)sc->row_pitch * (uint64_t)h + 16383ULL) & ~16383ULL;
   } else {
      sc->row_pitch = (w * 4U + 255U) & ~255U;
      sc->staging_size = ((uint64_t)sc->row_pitch * (uint64_t)h + 16383ULL) & ~16383ULL;
   }

   D3D12_RESOURCE_DESC td;
   memset(&td, 0, sizeof(td));
   td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
   td.Width = w;
   td.Height = h;
   td.DepthOrArraySize = 1;
   td.MipLevels = 1;
   td.Format = fmt;
   td.SampleDesc.Count = 1;
   td.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
   /* Allow UAV on non-sRGB swapchain backbuffers so DLSS Frame Generation (sl.dlss_g.dll)
    * can write generated frames directly into swapchain backbuffers via compute/CUBIN UAVs. */
   bool is_srgb = (fmt == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB || fmt == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB);
   td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
              (is_srgb ? D3D12_RESOURCE_FLAG_NONE : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
   sc->buf_desc = td;

   D3D12_RESOURCE_DESC bd;
   memset(&bd, 0, sizeof(bd));
   bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
   /* Ensure >= 2 MiB (VKD3D_VA_BLOCK_SIZE) when want_pack is true so vkd3d-proton
    * allocates a dedicated VkBuffer per slot (captured by g_sc_cap_buf at offset 0)
    * instead of sub-allocating slots 1..N from a shared 2 MiB chunk!
    * VkBufferCopy still transfers only sc->staging_size bytes over PCIe/USB4. */
   bd.Width = (want_pack && sc->staging_size < (2ULL << 20)) ? (2ULL << 20) : sc->staging_size;
   bd.Height = 1;
   bd.DepthOrArraySize = 1;
   bd.MipLevels = 1;
   bd.SampleDesc.Count = 1;
   bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

   D3D12_HEAP_PROPERTIES hp_def = { .Type = D3D12_HEAP_TYPE_DEFAULT };
   D3D12_HEAP_PROPERTIES hp_rb  = { .Type = D3D12_HEAP_TYPE_READBACK };

   sc->vk_backbuf_fmt = VK_FORMAT_UNDEFINED;
   for (uint32_t i = 0; i < count; i++) {
      sc->vk_backbuf[i] = VK_NULL_HANDLE;
      sc->vk_staging[i] = VK_NULL_HANDLE;
      if (want_pack) { g_sc_cap_img = &sc->vk_backbuf[i]; g_sc_cap_img_fmt = &sc->vk_backbuf_fmt; }
      HRESULT hr = ID3D12Device10_CreateCommittedResource(
         sc->dev, &hp_def, D3D12_HEAP_FLAG_NONE, &td,
         D3D12_RESOURCE_STATE_PRESENT, NULL, &IID_ID3D12Resource, (void **)&sc->backbufs[i]);
      g_sc_cap_img = NULL; g_sc_cap_img_fmt = NULL;
      if (FAILED(hr)) { sc_free_buffers(sc); return hr; }

      if (want_pack) g_sc_cap_buf = &sc->vk_staging[i];
      hr = ID3D12Device10_CreateCommittedResource(
         sc->dev, &hp_rb, D3D12_HEAP_FLAG_NONE, &bd,
         D3D12_RESOURCE_STATE_COPY_DEST, NULL, &IID_ID3D12Resource, (void **)&sc->staging[i]);
      g_sc_cap_buf = NULL;
      if (FAILED(hr)) { sc_free_buffers(sc); return hr; }

      void *mp = NULL;
      hr = ID3D12Resource_Map(sc->staging[i], 0, NULL, &mp);
      if (FAILED(hr) || !mp || !nv_vkd_cma_ptr_to_gram_off(mp, &sc->staging_gram_off[i])) {
         fprintf(stderr, "[d3d12-vkd] SC staging[%u] not in 1:1 DART CMA! hr=0x%x mp=%p\n", i, (unsigned)hr, mp);
         sc_free_buffers(sc);
         return E_FAIL;
      }
      sc->slot_fence[i] = 0;
   }

   if (want_pack) {
      bool all_cap = (sc->vk_backbuf_fmt != VK_FORMAT_UNDEFINED);
      for (uint32_t i = 0; i < count; i++) {
         if (!sc->vk_backbuf[i] || !sc->vk_staging[i]) all_cap = false;
      }
      if (all_cap) {
         VkDevice d = g_sc_pack_dev;
         sc->vk_dev = d;
         VkResult pres = VK_SUCCESS;
         VkShaderModule sm = VK_NULL_HANDLE;
         const VkDescriptorSetLayoutBinding bindings[2] = {
            { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
            { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
         };
         const VkDescriptorSetLayoutCreateInfo dsl_ci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = bindings };
         const VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 16 };
         pres = g_vk_create_dsl(d, &dsl_ci, NULL, &sc->pack_dsl);
         if (pres == VK_SUCCESS) {
            const VkPipelineLayoutCreateInfo pl_ci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &sc->pack_dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
            pres = g_vk_create_pl(d, &pl_ci, NULL, &sc->pack_pl);
         }
         if (pres == VK_SUCCESS) {
            size_t spv_sz = 0;
            const uint32_t *spv_code = (want_mode == 2U)
               ? nv_vkd_wsi_pack4x4_spv(&spv_sz)
               : nv_vkd_wsi_pack422_spv(&spv_sz);
            const VkShaderModuleCreateInfo sm_ci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spv_sz, .pCode = spv_code };
            pres = g_vk_create_sm(d, &sm_ci, NULL, &sm);
         }
         if (pres == VK_SUCCESS) {
            const VkComputePipelineCreateInfo cp_ci = {
               .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
               .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" },
               .layout = sc->pack_pl,
            };
            pres = g_vk_create_cpipes(d, VK_NULL_HANDLE, 1, &cp_ci, NULL, &sc->pack_pipe);
         }
         if (sm && g_vk_destroy_sm) g_vk_destroy_sm(d, sm, NULL);
         if (pres == VK_SUCCESS) {
            const VkDescriptorPoolSize sizes[2] = { { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, count }, { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, count } };
            const VkDescriptorPoolCreateInfo dp_ci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = count, .poolSizeCount = 2, .pPoolSizes = sizes };
            pres = g_vk_create_dpool(d, &dp_ci, NULL, &sc->pack_dpool);
         }
         if (pres == VK_SUCCESS) {
            const VkCommandPoolCreateInfo pcp_ci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = g_sc_pack_fam };
            pres = g_vk_create_cpool(d, &pcp_ci, NULL, &sc->pack_cpool);
         }
         if (pres == VK_SUCCESS) {
            const VkCommandBufferAllocateInfo pcb_ai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = sc->pack_cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = count };
            pres = g_vk_alloc_cbs(d, &pcb_ai, sc->pack_cbs);
         }
         const uint32_t pc[4] = {
            w, h,
            (want_mode == 2U) ? (sc->row_pitch / 16U) : (sc->row_pitch / 4U),
            is_srgb ? 1U : 0U
         };
         const uint32_t gx = (want_mode == 2U) ? ((((w + 3U) / 4U) + 7U) / 8U) : (((w / 2U) + 15U) / 16U);
         const uint32_t gy = (want_mode == 2U) ? ((((h + 3U) / 4U) + 7U) / 8U) : ((h + 7U) / 8U);
         for (uint32_t i = 0; i < count && pres == VK_SUCCESS; i++) {
            const VkBufferCreateInfo vb_ci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = sc->staging_size, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT };
            pres = g_vk_create_buf(d, &vb_ci, NULL, &sc->pack_vram_buf[i]);
            if (pres == VK_SUCCESS) {
               VkMemoryRequirements mr; memset(&mr, 0, sizeof(mr));
               g_vk_get_buf_mr(d, sc->pack_vram_buf[i], &mr);
               uint32_t vmt = dh_find_vram_mem_type(mr.memoryTypeBits);
               if (vmt == UINT32_MAX) pres = VK_ERROR_OUT_OF_DEVICE_MEMORY;
               else {
                  VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size > sc->staging_size ? mr.size : sc->staging_size, .memoryTypeIndex = vmt };
                  pres = g_vk_alloc_mem(d, &mai, NULL, &sc->pack_vram_mem[i]);
                  if (pres == VK_SUCCESS) pres = g_vk_bind_buf_mem(d, sc->pack_vram_buf[i], sc->pack_vram_mem[i], 0);
               }
            }
            if (pres == VK_SUCCESS) {
               const VkImageViewCreateInfo iv_ci = {
                  .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                  .image = sc->vk_backbuf[i],
                  .viewType = VK_IMAGE_VIEW_TYPE_2D,
                  .format = sc->vk_backbuf_fmt,
                  .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
               };
               pres = g_vk_create_iv(d, &iv_ci, NULL, &sc->pack_views[i]);
            }
            if (pres == VK_SUCCESS) {
               const VkDescriptorSetAllocateInfo dsa_ci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = sc->pack_dpool, .descriptorSetCount = 1, .pSetLayouts = &sc->pack_dsl };
               pres = g_vk_alloc_dsets(d, &dsa_ci, &sc->pack_dsets[i]);
            }
            if (pres == VK_SUCCESS) {
               const VkDescriptorImageInfo dii = { .imageView = sc->pack_views[i], .imageLayout = VK_IMAGE_LAYOUT_GENERAL };
               const VkDescriptorBufferInfo dbi = { .buffer = sc->pack_vram_buf[i], .offset = 0, .range = sc->staging_size };
               const VkWriteDescriptorSet writes[2] = {
                  { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sc->pack_dsets[i], .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &dii },
                  { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sc->pack_dsets[i], .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi },
               };
               g_vk_update_dsets(d, 2, writes, 0, NULL);

               VkCommandBuffer pcb = sc->pack_cbs[i];
               const VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT };
               g_vk_begin_cb(pcb, &bi);
               g_vk_cmd_bind_pipe(pcb, VK_PIPELINE_BIND_POINT_COMPUTE, sc->pack_pipe);
               g_vk_cmd_bind_dsets(pcb, VK_PIPELINE_BIND_POINT_COMPUTE, sc->pack_pl, 0, 1, &sc->pack_dsets[i], 0, NULL);
               g_vk_cmd_push_const(pcb, sc->pack_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
               g_vk_cmd_dispatch(pcb, gx, gy, 1);
               const VkBufferMemoryBarrier2 bmb = {
                  .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                  .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
                  .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                  .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
                  .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                  .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                  .buffer = sc->pack_vram_buf[i],
                  .offset = 0,
                  .size = sc->staging_size,
               };
               const VkDependencyInfo di = {
                  .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                  .bufferMemoryBarrierCount = 1,
                  .pBufferMemoryBarriers = &bmb,
               };
               g_vk_cmd_bar2(pcb, &di);
               const VkBufferCopy creg = { .srcOffset = 0, .dstOffset = 0, .size = sc->staging_size };
               g_vk_cmd_copy_buf(pcb, sc->pack_vram_buf[i], sc->vk_staging[i], 1, &creg);
               g_vk_end_cb(pcb);
            }
         }
         if (pres == VK_SUCCESS) {
            /* Create 1-barrier D3D12 COMPUTE trigger CLs whose VkCommandBuffer is swapped in-place
             * inside d3d_hook_vkQueueSubmit2 to sc->pack_cbs[i] — 100% native vkd3d fence sync! */
            bool ok_trig = true;
            for (uint32_t i = 0; i < count; i++) {
               sc->trigger_vk_cb[i] = VK_NULL_HANDLE;
               if (FAILED(ID3D12Device10_CreateCommandAllocator(
                      sc->dev, D3D12_COMMAND_LIST_TYPE_COMPUTE,
                      &IID_ID3D12CommandAllocator, (void **)&sc->copy_alloc[i])) ||
                   FAILED(ID3D12Device10_CreateCommandList(
                      sc->dev, 0, D3D12_COMMAND_LIST_TYPE_COMPUTE, sc->copy_alloc[i], NULL,
                      &IID_ID3D12GraphicsCommandList, (void **)&sc->copy_cl[i]))) {
                  ok_trig = false; break;
               }
               D3D12_RESOURCE_BARRIER ub;
               memset(&ub, 0, sizeof(ub));
               ub.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
               ID3D12GraphicsCommandList_ResourceBarrier(sc->copy_cl[i], 1, &ub);
               g_sc_cap_end_cb = &sc->trigger_vk_cb[i];
               HRESULT chr = ID3D12GraphicsCommandList_Close(sc->copy_cl[i]);
               g_sc_cap_end_cb = NULL;
               if (FAILED(chr) || !sc->trigger_vk_cb[i]) { ok_trig = false; break; }
            }
            if (ok_trig) {
               for (uint32_t i = 0; i < count; i++)
                  sc_cb_swap_add(sc->trigger_vk_cb[i], sc->pack_cbs[i]);
               sc->packed_mode = want_mode;
               sc->prev_idx = UINT32_MAX;
               fprintf(stderr, "[d3d12-vkd] WSI %s GPU compute pack ENABLED (%ux%u vkfmt=%d pitch=%uB %.2fMB/frame)\n",
                       (want_mode == 2U) ? "4:1 YCoCg4x4" : "2:1 YCoCg422",
                       w, h, (int)sc->vk_backbuf_fmt, sc->row_pitch, (double)sc->staging_size / (1024.0 * 1024.0));
               return S_OK;
            }
            fprintf(stderr, "[d3d12-vkd] WARN: WSI pack (mode=%u) trigger CL capture failed, falling back to 32bpp\n", want_mode);
         } else {
            fprintf(stderr, "[d3d12-vkd] WARN: WSI pack (mode=%u) setup failed (vr=%d), falling back to 32bpp\n", want_mode, (int)pres);
         }
         sc_destroy_pack422(sc);
      } else {
         fprintf(stderr, "[d3d12-vkd] WARN: WSI pack (mode=%u %ux%u) handle capture incomplete (fmt=%d), falling back to 32bpp\n",
                 want_mode, w, h, (int)sc->vk_backbuf_fmt);
      }
      /* Fallback: free 422-sized staging buffers and re-allocate uncompressed 32bpp */
      sc_free_buffers(sc);
      return sc_alloc_buffers_inner(sc, w, h, fmt, count, false);
   }

   for (uint32_t i = 0; i < count; i++) {
      D3D12_COMMAND_LIST_TYPE cl_type = sc->copy_queue ? D3D12_COMMAND_LIST_TYPE_COPY : D3D12_COMMAND_LIST_TYPE_DIRECT;
      HRESULT hr = ID3D12Device10_CreateCommandAllocator(
         sc->dev, cl_type, &IID_ID3D12CommandAllocator, (void **)&sc->copy_alloc[i]);
      if (FAILED(hr)) { sc_free_buffers(sc); return hr; }

      hr = ID3D12Device10_CreateCommandList(
         sc->dev, 0, cl_type, sc->copy_alloc[i], NULL,
         &IID_ID3D12GraphicsCommandList, (void **)&sc->copy_cl[i]);
      if (FAILED(hr)) { sc_free_buffers(sc); return hr; }

      if (!sc->copy_queue) {
         D3D12_RESOURCE_BARRIER b;
         memset(&b, 0, sizeof(b));
         b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
         b.Transition.pResource = sc->backbufs[i];
         b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
         b.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
         b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
         ID3D12GraphicsCommandList_ResourceBarrier(sc->copy_cl[i], 1, &b);
      }

      D3D12_TEXTURE_COPY_LOCATION src_loc, dst_loc;
      memset(&src_loc, 0, sizeof(src_loc));
      src_loc.pResource = sc->backbufs[i];
      src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
      memset(&dst_loc, 0, sizeof(dst_loc));
      dst_loc.pResource = sc->staging[i];
      dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
      dst_loc.PlacedFootprint.Footprint.Format = sc->format;
      dst_loc.PlacedFootprint.Footprint.Width = sc->width;
      dst_loc.PlacedFootprint.Footprint.Height = sc->height;
      dst_loc.PlacedFootprint.Footprint.Depth = 1;
      dst_loc.PlacedFootprint.Footprint.RowPitch = sc->row_pitch;
      ID3D12GraphicsCommandList_CopyTextureRegion(sc->copy_cl[i], &dst_loc, 0, 0, 0, &src_loc, NULL);

      if (!sc->copy_queue) {
         D3D12_RESOURCE_BARRIER b;
         memset(&b, 0, sizeof(b));
         b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
         b.Transition.pResource = sc->backbufs[i];
         b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
         b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
         b.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
         ID3D12GraphicsCommandList_ResourceBarrier(sc->copy_cl[i], 1, &b);
      }
      ID3D12GraphicsCommandList_Close(sc->copy_cl[i]);
      sc->slot_fence[i] = 0;
   }
   sc->prev_idx = UINT32_MAX;
   return S_OK;
}

static HRESULT sc_alloc_buffers(struct d3d12_guest_sc *sc, uint32_t w, uint32_t h,
                                DXGI_FORMAT fmt, uint32_t count)
{
   return sc_alloc_buffers_inner(sc, w, h, fmt, count, true);
}

static void sc_fill_resp(struct d3d12_guest_sc *sc, struct d3d12_w_sc_create_resp *r) {
   memset(r, 0, sizeof(*r));
   r->sc_handle = (uint64_t)(uintptr_t)sc;
   r->width = sc->width;
   r->height = sc->height;
   r->row_pitch = sc->row_pitch;
   r->buffer_count = sc->buffer_count;
   r->staging_size = sc->staging_size;
   for (uint32_t i = 0; i < sc->buffer_count; i++) {
      r->buf_handles[i] = (uint64_t)(uintptr_t)sc->backbufs[i];
      r->staging_gram_off[i] = sc->staging_gram_off[i];
   }
   res_desc_to_w(&sc->buf_desc, &r->buf_desc);
   r->present_sem_id = sc->copy_sem_id;
   r->packed_422 = sc->packed_mode;
}

/* ============================================================================
 * Fence poller callback (invoked by nvidia_vkd.c's sem_poller_thread_main)
 * ============================================================================ */
uint64_t d3d12_vkd_fence_get_completed(void *d3d12_fence) {
   if (!d3d12_fence) return 0;
   return ID3D12Fence_GetCompletedValue((ID3D12Fence *)d3d12_fence);
}

#if D3D12_PROFILE_SLOW_SUBMIT
/* ============================================================================
 * Non-blocking GPU slow-submit profiler (pinpoints exact draw/dispatch >500ms)
 * ============================================================================ */
static uint64_t prof_now_ns(void) {
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

struct prof_cl_log {
   uint64_t cl;
   uint32_t n_cmds;
   uint32_t pos;
   char     buf[480];
};
struct prof_sub_rec {
   uint64_t val;
   uint64_t submit_ns;
   uint32_t cl_count;
   uint32_t n_cmds;
   bool     active;
   bool     warned;
   char     desc[512];
};
struct prof_q_rec {
   uint64_t            q;
   uint32_t            type;
   ID3D12Fence        *fence;
   uint64_t            seq;
   uint64_t            last_done_ns;
   uint64_t            last_wait_fence;
   uint64_t            last_wait_val;
   uint64_t            last_sig_fence;
   uint64_t            last_sig_val;
   uint32_t            sub_wr;
   bool                active;
   struct prof_sub_rec subs[64];
};

static pthread_mutex_t    g_prof_mtx = PTHREAD_MUTEX_INITIALIZER;
static struct prof_cl_log g_prof_cls[512];
static struct prof_q_rec  g_prof_qs[32];
static bool               g_prof_th_started = false;

static struct prof_cl_log *prof_cl_get(uint64_t cl, bool reset) {
   uint32_t h = (uint32_t)((cl >> 4) ^ (cl >> 16)) & 511U;
   for (uint32_t i = 0; i < 512U; i++) {
      uint32_t idx = (h + i) & 511U;
      if (g_prof_cls[idx].cl == cl || g_prof_cls[idx].cl == 0) {
         if (g_prof_cls[idx].cl == 0 || reset) {
            g_prof_cls[idx].cl = cl;
            g_prof_cls[idx].n_cmds = 0;
            g_prof_cls[idx].pos = 0;
            g_prof_cls[idx].buf[0] = '\0';
         }
         return &g_prof_cls[idx];
      }
   }
   return NULL;
}

static void prof_cl_reset(uint64_t cl) {
   pthread_mutex_lock(&g_prof_mtx);
   prof_cl_get(cl, true);
   pthread_mutex_unlock(&g_prof_mtx);
}

static void prof_cl_add(uint64_t cl, const char *fmt, ...) {
   pthread_mutex_lock(&g_prof_mtx);
   struct prof_cl_log *l = prof_cl_get(cl, false);
   if (l) {
      l->n_cmds++;
      if (l->pos + 32U < sizeof(l->buf)) {
         va_list ap;
         va_start(ap, fmt);
         int n = vsnprintf(l->buf + l->pos, sizeof(l->buf) - l->pos, fmt, ap);
         va_end(ap);
         if (n > 0) {
            uint32_t add = (uint32_t)n;
            if (l->pos + add >= sizeof(l->buf)) l->pos = (uint32_t)sizeof(l->buf) - 1U;
            else l->pos += add;
         }
      }
   }
   pthread_mutex_unlock(&g_prof_mtx);
}

static void *prof_watchdog_main(void *arg) {
   (void)arg;
   uint32_t tick = 0;
   for (;;) {
      usleep(100000);
      tick++;
      uint64_t now = prof_now_ns();
      pthread_mutex_lock(&g_prof_mtx);
      for (int qi = 0; qi < 32; qi++) {
         struct prof_q_rec *qr = &g_prof_qs[qi];
         if (!qr->active || !qr->fence) continue;
         uint64_t done_v = ID3D12Fence_GetCompletedValue(qr->fence);
         struct prof_sub_rec *head = NULL;
         for (int i = 0; i < 64; i++) {
            struct prof_sub_rec *s = &qr->subs[i];
            if (!s->active) continue;
            if (done_v >= s->val) {
               double dt_ms = (double)(now - s->submit_ns) * 1e-6;
               if (s->warned || dt_ms > 2000.0) {
                  fprintf(stderr, "[d3d12-prof] SLOW-DONE q[%d](type=%u) val=%llu total=%.0fms cls=%u cmds=%u: %s\n",
                          qi, qr->type, (unsigned long long)s->val, dt_ms, s->cl_count, s->n_cmds, s->desc);
               }
               qr->last_done_ns = now;
               s->active = false;
            } else {
               if (!head || s->val < head->val) head = s;
            }
         }
         if (head && !head->warned && (now - head->submit_ns) > 3000000000ULL) {
            head->warned = true;
            uint64_t wf_cur = qr->last_wait_fence ? ID3D12Fence_GetCompletedValue((ID3D12Fence *)(uintptr_t)qr->last_wait_fence) : 0;
            fprintf(stderr, "[d3d12-prof] HEAD-STALL q[%d](type=%u) head_val=%llu done=%llu seq=%llu elapsed=%.0fms "
                            "last_wait=(%p cur=%llu tgt=%llu) cls=%u cmds=%u: %s\n",
                    qi, qr->type, (unsigned long long)head->val, (unsigned long long)done_v,
                    (unsigned long long)qr->seq, (double)(now - head->submit_ns) * 1e-6,
                    (void *)(uintptr_t)qr->last_wait_fence, (unsigned long long)wf_cur,
                    (unsigned long long)qr->last_wait_val, head->cl_count, head->n_cmds, head->desc);
         } else if ((tick % 50U) == 0 && done_v < qr->seq) {
            uint64_t wf_cur = qr->last_wait_fence ? ID3D12Fence_GetCompletedValue((ID3D12Fence *)(uintptr_t)qr->last_wait_fence) : 0;
            fprintf(stderr, "[d3d12-prof] STILL-STUCK q[%d](type=%u) done=%llu seq=%llu head=%llu last_wait=(%p cur=%llu tgt=%llu)\n",
                    qi, qr->type, (unsigned long long)done_v, (unsigned long long)qr->seq,
                    head ? (unsigned long long)head->val : 0ULL,
                    (void *)(uintptr_t)qr->last_wait_fence, (unsigned long long)wf_cur,
                    (unsigned long long)qr->last_wait_val);
         }
      }
      pthread_mutex_unlock(&g_prof_mtx);
   }
   return NULL;
}

static void prof_register_queue(uint64_t dev_h, uint64_t q_h, uint32_t type) {
   ID3D12Fence *f = NULL;
   if (FAILED(ID3D12Device10_CreateFence((ID3D12Device10 *)(uintptr_t)dev_h, 0,
                                         D3D12_FENCE_FLAG_NONE, &IID_ID3D12Fence, (void **)&f)) || !f)
      return;
   pthread_mutex_lock(&g_prof_mtx);
   for (int i = 0; i < 32; i++) {
      if (!g_prof_qs[i].active) {
         memset(&g_prof_qs[i], 0, sizeof(g_prof_qs[i]));
         g_prof_qs[i].q = q_h;
         g_prof_qs[i].type = type;
         g_prof_qs[i].fence = f;
         g_prof_qs[i].active = true;
         fprintf(stderr, "[d3d12-prof] Registered q[%d]=%p type=%u\n", i, (void *)(uintptr_t)q_h, type);
         break;
      }
   }
   if (!g_prof_th_started) {
      g_prof_th_started = true;
      pthread_t th;
      if (pthread_create(&th, NULL, prof_watchdog_main, NULL) == 0) pthread_detach(th);
   }
   pthread_mutex_unlock(&g_prof_mtx);
}

static void prof_on_q_wait(uint64_t q_h, uint64_t f_h, uint64_t val) {
   pthread_mutex_lock(&g_prof_mtx);
   for (int i = 0; i < 32; i++) {
      if (g_prof_qs[i].active && g_prof_qs[i].q == q_h) {
         g_prof_qs[i].last_wait_fence = f_h;
         g_prof_qs[i].last_wait_val = val;
         break;
      }
   }
   pthread_mutex_unlock(&g_prof_mtx);
}

static void prof_on_q_sig(uint64_t q_h, uint64_t f_h, uint64_t val) {
   pthread_mutex_lock(&g_prof_mtx);
   for (int i = 0; i < 32; i++) {
      if (g_prof_qs[i].active && g_prof_qs[i].q == q_h) {
         g_prof_qs[i].last_sig_fence = f_h;
         g_prof_qs[i].last_sig_val = val;
         break;
      }
   }
   pthread_mutex_unlock(&g_prof_mtx);
}

static void prof_unregister_obj(uint64_t h) {
   pthread_mutex_lock(&g_prof_mtx);
   for (int i = 0; i < 32; i++) {
      if (g_prof_qs[i].active && g_prof_qs[i].q == h) {
         g_prof_qs[i].active = false;
         if (g_prof_qs[i].fence) { ID3D12Fence_Release(g_prof_qs[i].fence); g_prof_qs[i].fence = NULL; }
      }
   }
   pthread_mutex_unlock(&g_prof_mtx);
}

static void prof_on_exec(uint64_t q_h, uint32_t count, const uint64_t *cl_hs) {
   pthread_mutex_lock(&g_prof_mtx);
   int qi = -1;
   for (int i = 0; i < 32; i++) {
      if (g_prof_qs[i].active && g_prof_qs[i].q == q_h) { qi = i; break; }
   }
   if (qi >= 0 && g_prof_qs[qi].fence) {
      struct prof_q_rec *qr = &g_prof_qs[qi];
      uint64_t nv = ++qr->seq;
      ID3D12Fence *pf = qr->fence;
      struct prof_sub_rec *s = &qr->subs[(qr->sub_wr++) & 63U];
      s->val = nv;
      s->submit_ns = prof_now_ns();
      s->cl_count = count;
      s->n_cmds = 0;
      s->warned = false;
      s->desc[0] = '\0';
      uint32_t dpos = 0;
      for (uint32_t c = 0; c < count; c++) {
         struct prof_cl_log *l = prof_cl_get(cl_hs[c], false);
         if (l) {
            s->n_cmds += l->n_cmds;
            if (dpos + 8U < sizeof(s->desc)) {
               int n = snprintf(s->desc + dpos, sizeof(s->desc) - dpos, "[%s] ", l->buf);
               if (n > 0) dpos = (dpos + (uint32_t)n < sizeof(s->desc)) ? (dpos + (uint32_t)n) : (uint32_t)sizeof(s->desc) - 1U;
            }
         }
      }
      s->active = true;
      pthread_mutex_unlock(&g_prof_mtx);
      ID3D12CommandQueue_Signal((ID3D12CommandQueue *)(uintptr_t)q_h, pf, nv);
      return;
   }
   pthread_mutex_unlock(&g_prof_mtx);
}
#endif /* D3D12_PROFILE_SLOW_SUBMIT */

/* ============================================================================
 * Pre-Scanned Chunked Self+Helper CommandList Replay Pool (sync_mode==2 FIFO)
 *
 * - Zero overhead on single-CL batches (executes 100% inline on slot 15 in L1,
 *   zero atomics, zero futex wakeups, zero Hypervisor.framework vGIC IPI exits).
 * - On genuine multi-CL bursts (>= 2 distinct allocator lanes & >= 128 CL ops):
 *   1) Pass 1 executes all non-CL records in the window on slot 15 first,
 *   2) Pass 2 assigns the largest lane to slot 15 itself and dispatches whole
 *      contiguous spans (1 atomic store per span!) of sibling lanes to helpers,
 *   3) Joins helpers before executing the window-ending barrier op.
 * ============================================================================ */
#define D3D12_CL_MAX_LANES       4U
#define D3D12_CL_MAX_HELPERS     (D3D12_CL_MAX_LANES - 1U)
#define D3D12_CL_DEFAULT_LANES   4U
#define D3D12_CL_SPAN_RING_CAP   2048U
#define D3D12_CL_SPAN_RING_MASK  (D3D12_CL_SPAN_RING_CAP - 1U)
#define D3D12_CL_WIN_MAX_RECS    16384U
#define D3D12_CL_WIN_MAX_SPANS   1024U
#define D3D12_CL_WIN_MAX_NONCL   2048U
#define D3D12_CL_WIN_MAX_GRPS    64U

struct cl_raw_ring_rec {
   uint32_t opcode;
   uint32_t payload_len;
   uint32_t rec_size;
   uint32_t _pad;
};

enum cl_job_kind {
   CL_JOB_RING_SPAN = 0,
   CL_JOB_RP_LIST   = 1,
   CL_JOB_CALLBACK  = 2,
};

struct cl_span_job {
   uint8_t *ring_data;
   uint32_t ring_mask;
   uint32_t start_rp;
   uint32_t end_rp;
   uint32_t kind;
   void   (*cb_fn)(void *);
   void    *cb_ctx;
   const uint32_t *rps;
   uint32_t n_rps;
};

struct cl_replay_helper {
   uint32_t tail __attribute__((aligned(128)));
   uint32_t futex_seq;
   uint32_t head __attribute__((aligned(128)));
   uint32_t sleeping;
   uint64_t busy_ticks;
   pthread_t th;
   bool     started;
   struct cl_span_job jobs[D3D12_CL_SPAN_RING_CAP];
};

struct cl_s15_cache_slot {
   uint64_t cl_handle;
   uint64_t cur_alloc;
};

static pthread_once_t           g_cl_pool_once = PTHREAD_ONCE_INIT;
static uint32_t                 g_cl_n_lanes = 1U;
static uint32_t                 g_cl_n_helpers = 0U;
static bool                     g_cl_pool_ok = false;
static uint32_t                 g_cl_active_helpers = 0U;
static struct cl_replay_helper  g_cl_helpers[D3D12_CL_MAX_HELPERS];
static struct cl_s15_cache_slot g_cl_s15_cache[64];
static __thread bool            t_is_slot15 = false;

static uint32_t cl_configured_lanes(void) {
   static int cached = -1;
   static uint32_t nl = D3D12_CL_DEFAULT_LANES;
   if (__builtin_expect(cached < 0, 0)) {
      const char *e = getenv("NV_D3D12_CL_WORKERS");
      if (e && e[0] != '\0') {
         int v = atoi(e);
         if (v <= 1) nl = 1U;
         else if ((uint32_t)v > D3D12_CL_MAX_LANES) nl = D3D12_CL_MAX_LANES;
         else nl = (uint32_t)v;
      }
      cached = 1;
   }
   return nl;
}

static void cl_s15_cache_invalidate(uint64_t cl_h) {
   if (!cl_h) return;
   uint32_t idx = (uint32_t)((cl_h >> 4) & 63U);
   if (__atomic_load_n(&g_cl_s15_cache[idx].cl_handle, __ATOMIC_RELAXED) == cl_h)
      __atomic_store_n(&g_cl_s15_cache[idx].cl_handle, 0ULL, __ATOMIC_RELEASE);
}

static inline void cl_exec_span(uint8_t *ring_data, uint32_t ring_mask,
                                uint32_t start_rp, uint32_t end_rp) {
   uint32_t cur = start_rp;
   while (cur != end_rp) {
      struct cl_raw_ring_rec *rec = (struct cl_raw_ring_rec *)(ring_data + (cur & ring_mask));
      uint32_t op = rec->opcode;
      uint32_t plen = rec->payload_len;
      if (op != 0xFFFFFFFFU /* WRAP */ && op != 0xFFFFFFFEU /* SYNC_MARKER */ && plen > 0U)
         d3d12_vkd_dispatch_ring(op, (uint8_t *)(rec + 1), plen);
      cur += rec->rec_size;
   }
}

static inline void cl_exec_rp_list(uint8_t *ring_data, uint32_t ring_mask,
                                   const uint32_t *rps, uint32_t n_rps) {
   for (uint32_t i = 0; i < n_rps; i++) {
      struct cl_raw_ring_rec *rec = (struct cl_raw_ring_rec *)(ring_data + (rps[i] & ring_mask));
      if (rec->opcode != 0xFFFFFFFFU && rec->opcode != 0xFFFFFFFEU && rec->payload_len > 0U)
         d3d12_vkd_dispatch_ring(rec->opcode, (uint8_t *)(rec + 1), rec->payload_len);
   }
}

static bool cl_pool_can_offload_s15(uint32_t *out_n_helpers) {
   if (__builtin_expect(!t_is_slot15 || !g_cl_pool_ok || g_cl_active_helpers != 0U ||
                        __atomic_load_n(&g_multiring_seen, __ATOMIC_RELAXED) != 0U, 0)) {
      *out_n_helpers = 0U;
      return false;
   }
   *out_n_helpers = g_cl_n_helpers;
   return g_cl_n_helpers > 0U;
}

static void cl_pool_submit_cb_s15(uint32_t helper_idx, void (*fn)(void *), void *ctx) {
   struct cl_replay_helper *hp = &g_cl_helpers[helper_idx];
   uint32_t t = hp->tail;
   while ((uint32_t)(t - __atomic_load_n(&hp->head, __ATOMIC_ACQUIRE)) >= D3D12_CL_SPAN_RING_CAP) {
      if (__atomic_load_n(&hp->sleeping, __ATOMIC_RELAXED) != 0U) {
         __atomic_fetch_add(&hp->futex_seq, 1U, __ATOMIC_RELEASE);
         syscall(SYS_futex, &hp->futex_seq, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0);
      }
      __asm__ volatile("yield" ::: "memory");
   }
   uint32_t idx = t & D3D12_CL_SPAN_RING_MASK;
   hp->jobs[idx].kind = CL_JOB_CALLBACK;
   hp->jobs[idx].cb_fn = fn;
   hp->jobs[idx].cb_ctx = ctx;
   __atomic_store_n(&hp->tail, t + 1U, __ATOMIC_RELEASE);
   g_cl_active_helpers |= (1U << helper_idx);
}

static void cl_pool_kick_active_s15(void) {
   uint32_t wm = g_cl_active_helpers;
   if (!wm) return;
   __atomic_thread_fence(__ATOMIC_SEQ_CST);
   while (wm) {
      uint32_t hi = (uint32_t)__builtin_ctz(wm);
      wm &= wm - 1U;
      struct cl_replay_helper *hp = &g_cl_helpers[hi];
      if (__atomic_load_n(&hp->sleeping, __ATOMIC_RELAXED) != 0U) {
         __atomic_fetch_add(&hp->futex_seq, 1U, __ATOMIC_RELEASE);
         syscall(SYS_futex, &hp->futex_seq, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0);
      }
   }
}

static void *cl_helper_main(void *arg) {
   struct cl_replay_helper *hp = (struct cl_replay_helper *)arg;
   const uint64_t spin_ticks = d3d_cntfrq() / 13333ULL; /* 75 us @ 24 MHz: keeps helpers warm across frame bursts! */
   for (;;) {
      uint32_t h = __atomic_load_n(&hp->head, __ATOMIC_RELAXED);
      uint32_t t = __atomic_load_n(&hp->tail, __ATOMIC_ACQUIRE);
      if (__builtin_expect(h != t, 1)) {
         uint64_t bt0 = d3d_cntvct();
         do {
            while (h != t) {
               struct cl_span_job jb = hp->jobs[h & D3D12_CL_SPAN_RING_MASK];
               if (__builtin_expect(jb.kind == CL_JOB_RING_SPAN, 1))
                  cl_exec_span(jb.ring_data, jb.ring_mask, jb.start_rp, jb.end_rp);
               else if (jb.kind == CL_JOB_RP_LIST)
                  cl_exec_rp_list(jb.ring_data, jb.ring_mask, jb.rps, jb.n_rps);
               else if (jb.cb_fn)
                  jb.cb_fn(jb.cb_ctx);
               h++;
               __atomic_store_n(&hp->head, h, __ATOMIC_RELEASE);
            }
            t = __atomic_load_n(&hp->tail, __ATOMIC_ACQUIRE);
         } while (h != t);
         __atomic_fetch_add(&hp->busy_ticks, d3d_cntvct() - bt0, __ATOMIC_RELAXED);
         continue;
      }
      uint64_t st0 = d3d_cntvct();
      bool got = false;
      while ((d3d_cntvct() - st0) < spin_ticks) {
         if (__atomic_load_n(&hp->tail, __ATOMIC_ACQUIRE) != h) { got = true; break; }
         __asm__ volatile("yield" ::: "memory");
      }
      if (got) continue;
      uint32_t fseq = __atomic_load_n(&hp->futex_seq, __ATOMIC_RELAXED);
      __atomic_store_n(&hp->sleeping, 1U, __ATOMIC_SEQ_CST);
      if (__atomic_load_n(&hp->tail, __ATOMIC_SEQ_CST) == h) {
         syscall(SYS_futex, &hp->futex_seq, FUTEX_WAIT_PRIVATE, fseq, NULL, NULL, 0);
      }
      __atomic_store_n(&hp->sleeping, 0U, __ATOMIC_RELEASE);
   }
   return NULL;
}

static void cl_pool_init_once(void) {
   uint32_t want_lanes = cl_configured_lanes();
   if (want_lanes <= 1U) return;
   uint32_t want_helpers = want_lanes - 1U;
   uint32_t started = 0;
   for (uint32_t i = 0; i < want_helpers; i++) {
      memset(&g_cl_helpers[i], 0, sizeof(g_cl_helpers[i]));
      if (pthread_create(&g_cl_helpers[i].th, NULL, cl_helper_main, &g_cl_helpers[i]) == 0) {
         pthread_detach(g_cl_helpers[i].th);
         g_cl_helpers[i].started = true;
         started++;
      } else {
         break;
      }
   }
   if (started > 0) {
      g_cl_n_helpers = started;
      g_cl_n_lanes = started + 1U;
      g_cl_pool_ok = true;
      fprintf(stderr, "[d3d12-vkd] Chunked self+helper slot15 CL replay pool: 1+%u lanes active\n", started);
   }
}

void d3d12_vkd_cl_pool_join_all(void) {
   uint32_t m = g_cl_active_helpers;
   if (__builtin_expect(m == 0U, 1)) return;
   while (m) {
      uint32_t idx = (uint32_t)__builtin_ctz(m);
      m &= m - 1U;
      struct cl_replay_helper *hp = &g_cl_helpers[idx];
      uint32_t target = hp->tail;
      uint32_t sp = 0;
      while (__atomic_load_n(&hp->head, __ATOMIC_ACQUIRE) != target) {
         if (__builtin_expect(__atomic_load_n(&hp->sleeping, __ATOMIC_ACQUIRE) != 0U, 0)) {
            __atomic_fetch_add(&hp->futex_seq, 1U, __ATOMIC_RELEASE);
            syscall(SYS_futex, &hp->futex_seq, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0);
         }
         if (++sp < 8000U) __asm__ volatile("yield" ::: "memory");
         else sched_yield();
      }
   }
   g_cl_active_helpers = 0U;
}

static void cl_pool_wait_external(void) {
   if (!g_cl_pool_ok) return;
   for (uint32_t i = 0; i < g_cl_n_helpers; i++) {
      struct cl_replay_helper *hp = &g_cl_helpers[i];
      uint32_t sp = 0;
      while (__atomic_load_n(&hp->head, __ATOMIC_ACQUIRE) != __atomic_load_n(&hp->tail, __ATOMIC_ACQUIRE)) {
         if (++sp < 8000U) __asm__ volatile("yield" ::: "memory");
         else sched_yield();
      }
   }
}

uint64_t d3d12_vkd_cl_workers_busy_ticks(void) {
   uint64_t sum = 0;
   for (uint32_t i = 0; i < g_cl_n_helpers; i++)
      sum += __atomic_load_n(&g_cl_helpers[i].busy_ticks, __ATOMIC_RELAXED);
   return sum;
}

static inline uint64_t cl_lookup_alloc_s15(uint64_t cl_h) {
   uint32_t cidx = (uint32_t)((cl_h >> 4) & 63U);
   if (__builtin_expect(__atomic_load_n(&g_cl_s15_cache[cidx].cl_handle, __ATOMIC_ACQUIRE) == cl_h, 1))
      return g_cl_s15_cache[cidx].cur_alloc;
   struct d3d12_cl_sh *cs = sh_cl_lookup_fast(cl_h);
   if (__builtin_expect(!cs, 0)) return 0ULL;
   uint64_t al = cs->cur_alloc ? cs->cur_alloc : cl_h;
   g_cl_s15_cache[cidx].cur_alloc = al;
   __atomic_store_n(&g_cl_s15_cache[cidx].cl_handle, cl_h, __ATOMIC_RELEASE);
   return al;
}

uint32_t d3d12_vkd_slot15_drain_window(uint8_t *ring_data, uint32_t ring_mask,
                                       uint32_t rp, uint32_t wp,
                                       const volatile uint32_t *wp_ptr,
                                       uint64_t *out_recs, bool *out_hit_ring_barrier) {
   pthread_once(&g_cl_pool_once, cl_pool_init_once);
   t_is_slot15 = true;
   *out_hit_ring_barrier = false;

   /* Direct inline fallback if pool disabled or legacy multiring active */
   if (__builtin_expect(!g_cl_pool_ok || __atomic_load_n(&g_multiring_seen, __ATOMIC_RELAXED) != 0U, 0)) {
      uint32_t cur = rp, cnt = 0;
      uint64_t recs = 0;
      while (cur != wp && cnt < 4096U) {
         struct cl_raw_ring_rec *rec = (struct cl_raw_ring_rec *)(ring_data + (cur & ring_mask));
         uint32_t op = rec->opcode, plen = rec->payload_len, rsz = rec->rec_size;
         if (op == 0xFFFFFFFFU /* WRAP */) { cur += rsz; continue; }
         if (op == D3D12_OP_RING_BARRIER) { *out_hit_ring_barrier = true; break; }
         if (op != 0xFFFFFFFEU /* SYNC_MARKER */ && plen > 0U && D3D12_IS_OP(op)) {
            d3d12_vkd_dispatch_ring(op, (uint8_t *)(rec + 1), plen);
            recs++;
         } else if (!D3D12_IS_OP(op) && op != 0xFFFFFFFEU) {
            break;
         }
         cur += rsz;
         cnt++;
      }
      *out_recs = recs;
      return cur;
   }

   /* Phase 1: Ultra-fast header pre-scan up to next barrier (up to 16384 records)
    * grouping spans by exact ID3D12CommandAllocator (VkCommandPool) for dynamic bin-packing! */
   struct win_span { uint32_t start_rp; uint32_t end_rp; uint8_t grp; };
   struct win_span spans[D3D12_CL_WIN_MAX_SPANS];
   uint32_t n_spans = 0;
   uint32_t pre_noncl_rps[D3D12_CL_WIN_MAX_NONCL];
   uint32_t n_pre_noncl = 0;
   uint32_t par_desc_rps[D3D12_CL_WIN_MAX_NONCL];
   uint32_t n_par_desc = 0;
   struct post_desc_op { uint32_t rp; uint16_t q_epoch; };
   struct post_desc_op post_desc_ops[D3D12_CL_WIN_MAX_NONCL];
   uint32_t n_post_desc = 0;
   uint32_t qop_rps[128];
   uint32_t n_qops = 0;
   uint64_t grp_alloc[D3D12_CL_WIN_MAX_GRPS];
   uint32_t grp_ops[D3D12_CL_WIN_MAX_GRPS];
   bool     grp_has_rtas[D3D12_CL_WIN_MAX_GRPS] = { false };
   bool     any_rtas_grp = false;
   uint32_t n_grps = 0;
   uint64_t seen_cls[D3D12_CL_WIN_MAX_GRPS];
   uint32_t n_seen_cls = 0;
   uint32_t total_cl_ops = 0U;
   uint32_t seen_cpudesc_read_mask = 0U; /* bit 0=CBV_SRV_UAV, 1=SAMPLER, 2=RTV, 3=DSV */
   uint32_t deferred_desc_mask = 0U;
   bool has_trailing_d3d_barrier = false;

   uint32_t cur = rp;
   uint32_t scanned = 0;
   uint64_t recs = 0;
   uint64_t last_cl_h = 0ULL;
   uint8_t  last_grp = 0U;

   while (cur != wp && scanned < D3D12_CL_WIN_MAX_RECS) {
      struct cl_raw_ring_rec *rec = (struct cl_raw_ring_rec *)(ring_data + (cur & ring_mask));
      uint32_t op = rec->opcode;
      uint32_t plen = rec->payload_len;
      uint32_t rsz = rec->rec_size;

      if (op == 0xFFFFFFFFU /* NVK_VKD_REC_WRAP */) {
         cur += rsz;
         continue;
      }
      if (op == 0xFFFFFFFEU /* NVK_VKD_REC_SYNC_MARKER */ || plen == 0U) {
         cur += rsz;
         scanned++;
         continue;
      }
      if (op == D3D12_OP_RING_BARRIER) {
         if (cur == rp) *out_hit_ring_barrier = true;
         break;
      }
      if (!D3D12_IS_OP(op)) {
         break;
      }

      uint8_t *pay = (uint8_t *)(rec + 1);
      if (op >= D3D12_OP_CL_RESET && op <= D3D12_OP_CL_COMP_DISPATCH_PACK &&
          op != D3D12_OP_CL_EXEC_BUNDLE && plen >= 8U) {
         uint32_t op_cpudesc_read = 0U;
         if (op == D3D12_OP_CL_OM_SET_RTS || op == D3D12_OP_CL_BEGIN_RPASS)
            op_cpudesc_read = (1U << 2) | (1U << 3);
         else if (op == D3D12_OP_CL_CLEAR_RTV)
            op_cpudesc_read = (1U << 2);
         else if (op == D3D12_OP_CL_CLEAR_DSV)
            op_cpudesc_read = (1U << 3);
         else if (op == D3D12_OP_CL_CLEAR_UAV_UINT || op == D3D12_OP_CL_CLEAR_UAV_FLOAT)
            op_cpudesc_read = (1U << 0);
         /* RAW hazard guard: if an earlier post-submit/WAR descriptor write to this heap type was
          * deferred until Step 4 (after CL join), end this window before reading that CPU descriptor. */
         if (__builtin_expect((op_cpudesc_read & deferred_desc_mask) != 0U, 0))
            break;

         uint64_t cl_h;
         memcpy(&cl_h, pay, 8U);
         uint8_t grp_idx = 0U;

         if (__builtin_expect(op == D3D12_OP_CL_RESET, 0)) {
            if (plen < sizeof(struct d3d12_w_cl_reset)) break;
            const struct d3d12_w_cl_reset *a = (const struct d3d12_w_cl_reset *)pay;
            bool already_seen_cl = false;
            for (uint32_t i = 0; i < n_seen_cls; i++) {
               if (seen_cls[i] == a->cl) { already_seen_cl = true; break; }
            }
            /* If this CL already recorded ops earlier in THIS window, split window before Reset! */
            if (already_seen_cl) break;
            struct d3d12_cl_sh *cs = sh_cl_lookup_fast(a->cl);
            if (!cs) break;
            if (__builtin_expect(__atomic_load_n(&g_q_pend_total, __ATOMIC_ACQUIRE) != 0U, 0))
               sh_flush_if_cl_pending(a->cl);
            uint64_t al_h = a->alloc ? a->alloc : a->cl;
            cs->cur_alloc = al_h;
            uint32_t cidx = (uint32_t)((a->cl >> 4) & 63U);
            g_cl_s15_cache[cidx].cur_alloc = al_h;
            __atomic_store_n(&g_cl_s15_cache[cidx].cl_handle, a->cl, __ATOMIC_RELEASE);

            uint32_t g = 0;
            for (; g < n_grps; g++) {
               if (grp_alloc[g] == al_h) break;
            }
            if (g == n_grps) {
               if (n_grps >= D3D12_CL_WIN_MAX_GRPS) break;
               grp_alloc[n_grps] = al_h;
               grp_ops[n_grps] = 0U;
               n_grps++;
            }
            if (n_seen_cls >= D3D12_CL_WIN_MAX_GRPS) break;
            seen_cls[n_seen_cls++] = a->cl;
            grp_idx = (uint8_t)g;
            last_cl_h = a->cl;
            last_grp = grp_idx;
         } else if (__builtin_expect(cl_h == last_cl_h && last_cl_h != 0ULL, 1)) {
            grp_idx = last_grp;
         } else {
            uint64_t al_h = cl_lookup_alloc_s15(cl_h);
            if (__builtin_expect(!al_h, 0)) break;
            uint32_t g = 0;
            for (; g < n_grps; g++) {
               if (grp_alloc[g] == al_h) break;
            }
            if (g == n_grps) {
               if (n_grps >= D3D12_CL_WIN_MAX_GRPS) break;
               grp_alloc[n_grps] = al_h;
               grp_ops[n_grps] = 0U;
               n_grps++;
            }
            bool already_seen_cl = false;
            for (uint32_t i = 0; i < n_seen_cls; i++) {
               if (seen_cls[i] == cl_h) { already_seen_cl = true; break; }
            }
            if (!already_seen_cl) {
               if (n_seen_cls >= D3D12_CL_WIN_MAX_GRPS) break;
               seen_cls[n_seen_cls++] = cl_h;
            }
            grp_idx = (uint8_t)g;
            last_cl_h = cl_h;
            last_grp = grp_idx;
         }

         seen_cpudesc_read_mask |= op_cpudesc_read;
         if (op == D3D12_OP_CL_BUILD_RTAS || op == D3D12_OP_CL_COPY_RTAS || op == D3D12_OP_CL_EMIT_RTAS_INFO) {
            grp_has_rtas[grp_idx] = true;
            any_rtas_grp = true;
         }

         if (n_spans > 0 && spans[n_spans - 1U].grp == grp_idx && spans[n_spans - 1U].end_rp == cur) {
            spans[n_spans - 1U].end_rp = cur + rsz;
         } else {
            if (n_spans >= D3D12_CL_WIN_MAX_SPANS) break;
            spans[n_spans].start_rp = cur;
            spans[n_spans].end_rp = cur + rsz;
            spans[n_spans].grp = grp_idx;
            n_spans++;
         }
         grp_ops[grp_idx]++;
         total_cl_ops++;
         cur += rsz;
         scanned++;
         recs++;
         continue;
      }

      /* Non-CL D3D12 record: check heap-type-exact CPU-descriptor WAR & async creates */
      uint32_t desc_write_mask = 0U;
      if (op == D3D12_OP_CREATE_RTV) {
         desc_write_mask = (1U << 2);
      } else if (op == D3D12_OP_CREATE_DSV) {
         desc_write_mask = (1U << 3);
      } else if (op == D3D12_OP_DESC_STREAM && plen >= sizeof(struct d3d12_w_desc_stream_hdr)) {
         desc_write_mask = ((const struct d3d12_w_desc_stream_hdr *)pay)->heap_mask & 0xFU;
         if (desc_write_mask == 0U) desc_write_mask = (1U << 0);
      } else if (op == D3D12_OP_CREATE_SRV || op == D3D12_OP_CREATE_SRV_BATCH ||
                 op == D3D12_OP_CREATE_UAV ||
                 op == D3D12_OP_CREATE_CBV || op == D3D12_OP_CREATE_CBV_BATCH) {
         desc_write_mask = (1U << 0);
      } else if (op == D3D12_OP_CREATE_SAMPLER || op == D3D12_OP_CREATE_SAMPLER2) {
         desc_write_mask = (1U << 1);
      } else if (op == D3D12_OP_COPY_DESC_MULTI && plen >= sizeof(struct d3d12_w_copy_desc_multi)) {
         desc_write_mask = 1U << (((const struct d3d12_w_copy_desc_multi *)pay)->heap_type & 3U);
      } else if (op == D3D12_OP_COPY_DESC_BATCH && plen >= sizeof(struct d3d12_w_copy_desc_batch)) {
         desc_write_mask = 1U << (((const struct d3d12_w_copy_desc_batch *)pay)->heap_type & 3U);
      } else if (op == D3D12_OP_COPY_DESC_SIMPLE && plen >= sizeof(struct d3d12_w_copy_desc_simple)) {
         desc_write_mask = 1U << (((const struct d3d12_w_copy_desc_simple *)pay)->heap_type & 3U);
      } else if (op == D3D12_OP_COPY_DESCRIPTORS && plen >= sizeof(struct d3d12_w_copy_descs)) {
         desc_write_mask = 1U << (((const struct d3d12_w_copy_descs *)pay)->heap_type & 3U);
      }

      bool is_async_create = (op == D3D12_OP_CREATE_GFX_PSO_ASYNC ||
                              op == D3D12_OP_CREATE_COMP_PSO_ASYNC ||
                              op == D3D12_OP_CREATE_PSO_STREAM_ASYNC ||
                              op == D3D12_OP_CREATE_COMMITTED_RES_ASYNC ||
                              op == D3D12_OP_CREATE_PLACED_RES_ASYNC);

      if (is_async_create) {
         /* Never hoist post-submit async resource/PSO creates ahead of queued qop_rps[]! */
         if (n_qops > 0U || n_pre_noncl >= D3D12_CL_WIN_MAX_NONCL) break;
         pre_noncl_rps[n_pre_noncl++] = cur;
         cur += rsz;
         scanned++;
         recs++;
         continue;
      }
      if (desc_write_mask != 0U) {
         if ((n_qops == 0U || (!any_rtas_grp && (desc_write_mask & ~3U) == 0U)) &&
             (seen_cpudesc_read_mask & desc_write_mask) == 0U) {
            if ((desc_write_mask & ~3U) == 0U) {
               if (n_par_desc >= D3D12_CL_WIN_MAX_NONCL) break;
               par_desc_rps[n_par_desc++] = cur;
            } else {
               if (n_pre_noncl >= D3D12_CL_WIN_MAX_NONCL) break;
               pre_noncl_rps[n_pre_noncl++] = cur;
            }
         } else {
            /* Defer post-submit or WAR descriptor mutations until after CL join, replayed in
             * exact q_epoch FIFO order right before qop_rps[q_epoch]! */
            if (n_post_desc >= D3D12_CL_WIN_MAX_NONCL) break;
            post_desc_ops[n_post_desc].rp = cur;
            post_desc_ops[n_post_desc].q_epoch = (uint16_t)n_qops;
            n_post_desc++;
            deferred_desc_mask |= desc_write_mask;
         }
         cur += rsz;
         scanned++;
         recs++;
         continue;
      }

      /* Scan across 1-CL ExecuteCommandLists + QueueSignal + QueueWait boundaries so multi-CL frames
       * coalesce into one multi-allocator parallel window across cross-queue fence handoffs!
       * Every executed CL is registered into seen_cls[] so any subsequent CL_RESET on it cleanly
       * ends the window, and qop_rps[] replays in exact FIFO order right after parallel CLs join! */
      if (op == D3D12_OP_QUEUE_EXEC && plen >= sizeof(struct d3d12_w_queue_exec_req) && n_qops < 128U) {
         const struct d3d12_w_queue_exec_req *qe = (const struct d3d12_w_queue_exec_req *)pay;
         if (qe->count <= 64U && sizeof(*qe) + (size_t)qe->count * 8U <= plen) {
            const uint64_t *hs = (const uint64_t *)(pay + sizeof(*qe));
            bool room_ok = true;
            uint32_t tmp_n = n_seen_cls;
            for (uint32_t k = 0; k < qe->count; k++) {
               bool seen = false;
               for (uint32_t m = 0; m < tmp_n; m++) {
                  if (seen_cls[m] == hs[k]) { seen = true; break; }
               }
               if (!seen) {
                  if (tmp_n >= D3D12_CL_WIN_MAX_GRPS) { room_ok = false; break; }
                  seen_cls[tmp_n++] = hs[k];
               }
            }
            if (room_ok) {
               n_seen_cls = tmp_n;
               qop_rps[n_qops++] = cur;
               cur += rsz;
               scanned++;
               recs++;
               continue;
            }
         }
      } else if ((op == D3D12_OP_QUEUE_SIGNAL || op == D3D12_OP_QUEUE_WAIT) &&
                 plen >= sizeof(struct d3d12_w_queue_fence_req) && n_qops < 128U) {
         qop_rps[n_qops++] = cur;
         cur += rsz;
         scanned++;
         recs++;
         continue;
      }

      /* Barrier op (QUEUE_WAIT, ALLOC_RESET, RELEASE_OBJ, SC_PRESENT, etc.):
       * include it as the single trailing barrier of this window and stop scanning! */
      has_trailing_d3d_barrier = true;
      break;
   }

   uint32_t max_grp_ops = 0U;
   for (uint32_t g = 0; g < n_grps; g++) {
      if (grp_ops[g] > max_grp_ops) max_grp_ops = grp_ops[g];
   }
   uint32_t offloadable_ops = total_cl_ops - max_grp_ops;
   bool can_overlap_1grp_desc = (n_grps == 1U && !any_rtas_grp &&
                                 ((seen_cpudesc_read_mask & 3U) == 0U) &&
                                 total_cl_ops >= 96U && n_par_desc >= 4U);

   /* Phase 2A: Single-allocator (without heavy DescStream overlap) or < 96 offloadable-op fast path. */
   if (!can_overlap_1grp_desc && (n_grps <= 1U || offloadable_ops < 96U)) {
      uint32_t p = rp;
      uint32_t exec_scanned = 0U;
      uint64_t exec_recs = 0ULL;
      while (p != cur) {
         struct cl_raw_ring_rec *rec = (struct cl_raw_ring_rec *)(ring_data + (p & ring_mask));
         uint32_t op = rec->opcode, plen = rec->payload_len, rsz = rec->rec_size;
         if (op == 0xFFFFFFFFU) { p += rsz; continue; }
         if (op != 0xFFFFFFFEU && plen > 0U) {
            d3d12_vkd_dispatch_ring(op, (uint8_t *)(rec + 1), plen);
            exec_recs++;
         }
         p += rsz;
         exec_scanned++;
         if (__builtin_expect((exec_scanned & 255U) == 0U, 0)) {
            sh_flush_aged_pending_queues();
            if (total_cl_ops >= 1024U && wp_ptr && (scanned - exec_scanned) >= 256U &&
                __atomic_load_n(wp_ptr, __ATOMIC_ACQUIRE) != wp) {
               *out_recs = exec_recs;
               return p;
            }
         }
      }
      if (has_trailing_d3d_barrier || (cur == rp && cur != wp && !*out_hit_ring_barrier)) {
         struct cl_raw_ring_rec *brec = (struct cl_raw_ring_rec *)(ring_data + (cur & ring_mask));
         if (D3D12_IS_OP(brec->opcode) && brec->payload_len > 0U) {
            d3d12_vkd_dispatch_ring(brec->opcode, (uint8_t *)(brec + 1), brec->payload_len);
            exec_recs++;
            cur += brec->rec_size;
         }
      }
      sh_flush_aged_pending_queues();
      *out_recs = exec_recs;
      return cur;
   }

   /* Phase 2B: Multi-allocator parallel burst!
    * Step 1: Execute only pre-CL prerequisites (async PSOs/resources, RTV/DSV CPU descriptors) first. */
   for (uint32_t i = 0; i < n_pre_noncl; i++) {
      struct cl_raw_ring_rec *rec = (struct cl_raw_ring_rec *)(ring_data + (pre_noncl_rps[i] & ring_mask));
      d3d12_vkd_dispatch_ring(rec->opcode, (uint8_t *)(rec + 1), rec->payload_len);
   }
   bool run_desc_pre = ((seen_cpudesc_read_mask & 3U) != 0U);
   if (run_desc_pre) {
      for (uint32_t i = 0; i < n_par_desc; i++) {
         struct cl_raw_ring_rec *rec = (struct cl_raw_ring_rec *)(ring_data + (par_desc_rps[i] & ring_mask));
         d3d12_vkd_dispatch_ring(rec->opcode, (uint8_t *)(rec + 1), rec->payload_len);
      }
   }

   /* Step 2: Dynamic Greedy LPT Bin-Packing across helper lanes (>= 96 packed CL ops/lane),
    * pre-seeding lane 0's load with slot15's concurrent DescStream budget (~16 CL-op weight each)! */
   uint32_t s15_extra_load = run_desc_pre ? 0U : (n_par_desc * 16U);
   uint32_t max_use_lanes = 1U + ((offloadable_ops + s15_extra_load) / 96U);
   if (max_use_lanes < 2U) max_use_lanes = 2U;
   if (max_use_lanes > g_cl_n_lanes) max_use_lanes = g_cl_n_lanes;

   uint8_t grp_to_lane[D3D12_CL_WIN_MAX_GRPS];
   bool    grp_assigned[D3D12_CL_WIN_MAX_GRPS] = { false };
   uint32_t lane_load[D3D12_CL_MAX_LANES] = { 0 };
   lane_load[0] = s15_extra_load;
   uint32_t assigned_cnt = 0U;
   if (any_rtas_grp) {
      /* Pin all RTAS-building/copying/querying CL groups to lane 0 (slot 15) in strict ring FIFO
       * span order so BuildRTAS always populates va_map before cross-CL CopyRTAS/EmitRTASInfo/SRV! */
      for (uint32_t g = 0; g < n_grps; g++) {
         if (grp_has_rtas[g]) {
            grp_assigned[g] = true;
            grp_to_lane[g] = 0U;
            lane_load[0] += grp_ops[g];
            assigned_cnt++;
         }
      }
   }
   for (uint32_t step = assigned_cnt; step < n_grps; step++) {
      uint32_t best_g = UINT32_MAX, best_ops = 0U;
      for (uint32_t g = 0; g < n_grps; g++) {
         if (!grp_assigned[g] && (best_g == UINT32_MAX || grp_ops[g] > best_ops)) {
            best_g = g;
            best_ops = grp_ops[g];
         }
      }
      uint32_t best_l = 0U, min_load = lane_load[0];
      for (uint32_t l = 1U; l < max_use_lanes; l++) {
         if (lane_load[l] < min_load) {
            min_load = lane_load[l];
            best_l = l;
         }
      }
      grp_assigned[best_g] = true;
      grp_to_lane[best_g] = (uint8_t)best_l;
      lane_load[best_l] += best_ops;
   }
   for (uint32_t g = 0; g < n_grps; g++) {
      uint8_t l = grp_to_lane[g];
      if (l != 0U && lane_load[l] < 64U)
         grp_to_lane[g] = 0U;
   }

   uint32_t wake_mask = 0U;
   for (uint32_t s = 0; s < n_spans; s++) {
      uint8_t lane = grp_to_lane[spans[s].grp];
      if (lane == 0U) continue;
      uint32_t hi = (uint32_t)(lane - 1U);
      struct cl_replay_helper *hp = &g_cl_helpers[hi];
      uint32_t t = hp->tail;
      while ((uint32_t)(t - __atomic_load_n(&hp->head, __ATOMIC_ACQUIRE)) >= D3D12_CL_SPAN_RING_CAP) {
         if (__atomic_load_n(&hp->sleeping, __ATOMIC_RELAXED) != 0U) {
            __atomic_fetch_add(&hp->futex_seq, 1U, __ATOMIC_RELEASE);
            syscall(SYS_futex, &hp->futex_seq, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0);
         }
         __asm__ volatile("yield" ::: "memory");
      }
      uint32_t idx = t & D3D12_CL_SPAN_RING_MASK;
      hp->jobs[idx].kind = CL_JOB_RING_SPAN;
      hp->jobs[idx].ring_data = ring_data;
      hp->jobs[idx].ring_mask = ring_mask;
      hp->jobs[idx].start_rp = spans[s].start_rp;
      hp->jobs[idx].end_rp = spans[s].end_rp;
      __atomic_store_n(&hp->tail, t + 1U, __ATOMIC_RELEASE);
      wake_mask |= (1U << hi);
   }
   g_cl_active_helpers |= wake_mask;
   if (wake_mask) {
      __atomic_thread_fence(__ATOMIC_SEQ_CST);
      uint32_t wm = wake_mask;
      while (wm) {
         uint32_t hi = (uint32_t)__builtin_ctz(wm);
         wm &= wm - 1U;
         struct cl_replay_helper *hp = &g_cl_helpers[hi];
         if (__atomic_load_n(&hp->sleeping, __ATOMIC_RELAXED) != 0U) {
            __atomic_fetch_add(&hp->futex_seq, 1U, __ATOMIC_RELEASE);
            syscall(SYS_futex, &hp->futex_seq, FUTEX_WAKE_PRIVATE, 1, NULL, NULL, 0);
         }
      }
   }

   /* Step 3: Execute lane 0's spans + CBV_SRV_UAV/SAMPLER DescStreams on slot 15 CONCURRENTLY with helpers!
    * When any_rtas_grp is set, run lane 0's RTAS spans BEFORE par_desc_rps[] so BuildRTAS places ASes in va_map first. */
   if (any_rtas_grp) {
      for (uint32_t s = 0; s < n_spans; s++) {
         if (grp_to_lane[spans[s].grp] == 0U)
            cl_exec_span(ring_data, ring_mask, spans[s].start_rp, spans[s].end_rp);
      }
      if (!run_desc_pre) {
         for (uint32_t i = 0; i < n_par_desc; i++) {
            struct cl_raw_ring_rec *rec = (struct cl_raw_ring_rec *)(ring_data + (par_desc_rps[i] & ring_mask));
            d3d12_vkd_dispatch_ring(rec->opcode, (uint8_t *)(rec + 1), rec->payload_len);
         }
      }
   } else {
      if (!run_desc_pre) {
         for (uint32_t i = 0; i < n_par_desc; i++) {
            struct cl_raw_ring_rec *rec = (struct cl_raw_ring_rec *)(ring_data + (par_desc_rps[i] & ring_mask));
            d3d12_vkd_dispatch_ring(rec->opcode, (uint8_t *)(rec + 1), rec->payload_len);
         }
      }
      for (uint32_t s = 0; s < n_spans; s++) {
         if (grp_to_lane[spans[s].grp] == 0U)
            cl_exec_span(ring_data, ring_mask, spans[s].start_rp, spans[s].end_rp);
      }
   }

   /* Step 4: Join helpers, then replay post-join descriptor ops & QUEUE_EXEC/QUEUE_SIGNAL in exact FIFO order! */
   d3d12_vkd_cl_pool_join_all();

   uint32_t pd_idx = 0U;
   for (uint32_t i = 0; i <= n_qops; i++) {
      while (pd_idx < n_post_desc && post_desc_ops[pd_idx].q_epoch <= i) {
         struct cl_raw_ring_rec *drec = (struct cl_raw_ring_rec *)(ring_data + (post_desc_ops[pd_idx].rp & ring_mask));
         d3d12_vkd_dispatch_ring(drec->opcode, (uint8_t *)(drec + 1), drec->payload_len);
         pd_idx++;
      }
      if (i < n_qops) {
         struct cl_raw_ring_rec *qrec = (struct cl_raw_ring_rec *)(ring_data + (qop_rps[i] & ring_mask));
         d3d12_vkd_dispatch_ring(qrec->opcode, (uint8_t *)(qrec + 1), qrec->payload_len);
      }
   }

   if (has_trailing_d3d_barrier) {
      struct cl_raw_ring_rec *brec = (struct cl_raw_ring_rec *)(ring_data + (cur & ring_mask));
      if (D3D12_IS_OP(brec->opcode) && brec->payload_len > 0U) {
         d3d12_vkd_dispatch_ring(brec->opcode, (uint8_t *)(brec + 1), brec->payload_len);
         recs++;
         cur += brec->rec_size;
      }
   }
   sh_flush_aged_pending_queues();
   *out_recs = recs;
   return cur;
}

#define D3D12_REL_QUAR_CAP       16384U
#define D3D12_REL_QUAR_MASK      (D3D12_REL_QUAR_CAP - 1U)
#define D3D12_REL_QUAR_VRAM_MAX  (1536ULL << 20)
#define D3D12_REL_QUAR_UP_MAX    (96ULL << 20)
struct d3d12_rel_quar_entry {
   IUnknown *obj;
   uint64_t  pres_cnt;
   uint64_t  tick;
   uint64_t  bytes;
   bool      is_upload;
};
static pthread_mutex_t g_rel_quar_mtx = PTHREAD_MUTEX_INITIALIZER;
static struct d3d12_rel_quar_entry g_rel_quar[D3D12_REL_QUAR_CAP];
static uint32_t g_rel_quar_head = 0U;
static uint32_t g_rel_quar_tail = 0U;
static uint64_t g_rel_quar_vram_bytes = 0ULL;
static uint64_t g_rel_quar_up_bytes = 0ULL;
static uint64_t g_rel_last_pres_tick = 0ULL;

static void rel_quar_drain(bool force_all) {
   if (!force_all &&
       __atomic_load_n(&g_rel_quar_head, __ATOMIC_ACQUIRE) ==
       __atomic_load_n(&g_rel_quar_tail, __ATOMIC_ACQUIRE))
      return;
   const uint64_t cur_pres = __atomic_load_n(&g_d3d_pres_cnt, __ATOMIC_RELAXED);
   const uint64_t now_tick = d3d_cntvct();
   const uint64_t idle_ticks = d3d_cntfrq() * 2ULL; /* 2.0 s non-presenting loading screen fallback */
   const uint64_t last_pres = __atomic_load_n(&g_rel_last_pres_tick, __ATOMIC_RELAXED);
   const bool pres_stalled = (last_pres == 0ULL) || ((now_tick - last_pres) >= idle_ticks);
   for (;;) {
      IUnknown *batch[64];
      uint32_t n = 0U;
      pthread_mutex_lock(&g_rel_quar_mtx);
      while (g_rel_quar_head != g_rel_quar_tail && n < 64U) {
         struct d3d12_rel_quar_entry *e = &g_rel_quar[g_rel_quar_head & D3D12_REL_QUAR_MASK];
         uint32_t qlen = g_rel_quar_tail - g_rel_quar_head;
         bool over_budget = (qlen >= D3D12_REL_QUAR_CAP - 32U) ||
                            (g_rel_quar_vram_bytes > D3D12_REL_QUAR_VRAM_MAX) ||
                            (g_rel_quar_up_bytes > D3D12_REL_QUAR_UP_MAX && cur_pres >= e->pres_cnt + 4ULL);
         bool mature = force_all ||
                       over_budget ||
                       (cur_pres >= e->pres_cnt + 24ULL) ||
                       (pres_stalled && (now_tick - e->tick >= idle_ticks));
         if (!mature) break;
         batch[n++] = e->obj;
         if (e->is_upload) {
            g_rel_quar_up_bytes = (g_rel_quar_up_bytes >= e->bytes) ? (g_rel_quar_up_bytes - e->bytes) : 0ULL;
         } else {
            g_rel_quar_vram_bytes = (g_rel_quar_vram_bytes >= e->bytes) ? (g_rel_quar_vram_bytes - e->bytes) : 0ULL;
         }
         e->obj = NULL;
         e->bytes = 0ULL;
         __atomic_store_n(&g_rel_quar_head, g_rel_quar_head + 1U, __ATOMIC_RELEASE);
      }
      pthread_mutex_unlock(&g_rel_quar_mtx);
      if (n == 0U) break;
      for (uint32_t i = 0; i < n; i++) {
         if (batch[i]) IUnknown_Release(batch[i]);
      }
      if (n < 64U) break;
   }
}

static void rel_quar_on_present(void) {
   __atomic_store_n(&g_rel_last_pres_tick, d3d_cntvct(), __ATOMIC_RELAXED);
   rel_quar_drain(false);
}

static void rel_quar_enqueue(IUnknown *retained_obj, uint64_t est_bytes, bool is_upload) {
   if (!retained_obj) return;
   rel_quar_drain(false);
   IUnknown *evict = NULL;
   pthread_mutex_lock(&g_rel_quar_mtx);
   if ((g_rel_quar_tail - g_rel_quar_head) >= D3D12_REL_QUAR_CAP) {
      struct d3d12_rel_quar_entry *old = &g_rel_quar[g_rel_quar_head & D3D12_REL_QUAR_MASK];
      evict = old->obj;
      if (old->is_upload) {
         g_rel_quar_up_bytes = (g_rel_quar_up_bytes >= old->bytes) ? (g_rel_quar_up_bytes - old->bytes) : 0ULL;
      } else {
         g_rel_quar_vram_bytes = (g_rel_quar_vram_bytes >= old->bytes) ? (g_rel_quar_vram_bytes - old->bytes) : 0ULL;
      }
      old->obj = NULL;
      old->bytes = 0ULL;
      __atomic_store_n(&g_rel_quar_head, g_rel_quar_head + 1U, __ATOMIC_RELEASE);
   }
   struct d3d12_rel_quar_entry *dst = &g_rel_quar[g_rel_quar_tail & D3D12_REL_QUAR_MASK];
   dst->obj = retained_obj;
   dst->pres_cnt = __atomic_load_n(&g_d3d_pres_cnt, __ATOMIC_RELAXED);
   dst->tick = d3d_cntvct();
   dst->bytes = est_bytes;
   dst->is_upload = is_upload;
   if (is_upload) g_rel_quar_up_bytes += est_bytes;
   else g_rel_quar_vram_bytes += est_bytes;
   __atomic_store_n(&g_rel_quar_tail, g_rel_quar_tail + 1U, __ATOMIC_RELEASE);
   pthread_mutex_unlock(&g_rel_quar_mtx);
   if (evict) IUnknown_Release(evict);
}

static void rel_quar_release_or_defer(uint64_t obj_handle, uint32_t obj_kind) {
   if (!obj_handle) return;
   if (obj_kind == 1U) nv_vkd_fence_slot_free((void *)(uintptr_t)obj_handle);
   up_track_del(obj_handle);
   IUnknown *unk = (IUnknown *)(uintptr_t)obj_handle;
   if (obj_kind == 0U) {
      ID3D12Resource *res = NULL;
      if (SUCCEEDED(IUnknown_QueryInterface(unk, &IID_ID3D12Resource, (void **)&res)) && res) {
         D3D12_HEAP_PROPERTIES hp;
         memset(&hp, 0, sizeof(hp));
         ID3D12Resource_GetHeapProperties(res, &hp, NULL);
         D3D12_RESOURCE_DESC rd = ID3D12Resource_GetDesc(res);
         bool is_dev_local = (hp.Type == D3D12_HEAP_TYPE_DEFAULT) ||
                             (hp.Type == D3D12_HEAP_TYPE_CUSTOM &&
                              hp.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE);
         bool is_up_buf = (!is_dev_local && hp.Type == D3D12_HEAP_TYPE_UPLOAD &&
                           rd.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER &&
                           rd.Width <= (32ULL << 20));
         uint64_t est_b = (rd.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
            ? rd.Width
            : ((uint64_t)rd.Width * (uint64_t)(rd.Height ? rd.Height : 1U) *
               (uint64_t)(rd.DepthOrArraySize ? rd.DepthOrArraySize : 1U) * 4ULL);
         IUnknown_Release(unk);
         if (is_dev_local || is_up_buf)
            rel_quar_enqueue((IUnknown *)res, est_b, is_up_buf);
         else
            IUnknown_Release((IUnknown *)res);
         return;
      }
      ID3D12Heap *heap = NULL;
      if (SUCCEEDED(IUnknown_QueryInterface(unk, &IID_ID3D12Heap, (void **)&heap)) && heap) {
         D3D12_HEAP_DESC hd = ID3D12Heap_GetDesc(heap);
         bool is_dev_local = (hd.Properties.Type == D3D12_HEAP_TYPE_DEFAULT) ||
                             (hd.Properties.Type == D3D12_HEAP_TYPE_CUSTOM &&
                              hd.Properties.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE);
         bool is_up_heap = (!is_dev_local && hd.Properties.Type == D3D12_HEAP_TYPE_UPLOAD &&
                            hd.SizeInBytes <= (32ULL << 20));
         IUnknown_Release(unk);
         if (is_dev_local || is_up_heap)
            rel_quar_enqueue((IUnknown *)heap, hd.SizeInBytes, is_up_heap);
         else
            IUnknown_Release((IUnknown *)heap);
         return;
      }
      ID3D12Device *dev_q = NULL;
      if (SUCCEEDED(IUnknown_QueryInterface(unk, &IID_ID3D12Device, (void **)&dev_q)) && dev_q) {
         IUnknown_Release((IUnknown *)dev_q);
         rel_quar_drain(true);
      }
   }
   IUnknown_Release(unk);
}

/* ============================================================================
 * Streaming Ring Dispatch (slots 0..6 CMD_RING, slot 8 CTRL_RING)
 * ============================================================================ */
__thread uint32_t g_tls_last_d3d_op = 0;
__thread uint32_t g_tls_last_d3d_len = 0;
__thread uint32_t g_tls_last_d3d_ring = 0;

void d3d12_vkd_dispatch_ring(uint32_t op, uint8_t *pay, uint32_t plen) {
   g_tls_last_d3d_op = op;
   g_tls_last_d3d_len = plen;
   g_tls_last_d3d_ring = 1;
   uint32_t ridx = op - D3D12_OP_BASE;
   if (__builtin_expect(d3d12_prof_enabled(), 0) && ridx < 512U)
      __atomic_fetch_add(&g_d3d_ring_cnt[ridx], 1ULL, __ATOMIC_RELAXED);
   switch (op) {
   case D3D12_OP_CL_RESET: {
      if (plen < sizeof(struct d3d12_w_cl_reset)) return;
      const struct d3d12_w_cl_reset *a = (const struct d3d12_w_cl_reset *)pay;
      sh_flush_if_cl_pending(a->cl);
#if D3D12_PROFILE_SLOW_SUBMIT
      prof_cl_reset(a->cl);
#endif
      sh_reset_cl(a->cl);
      struct d3d12_cl_sh *cs = sh_cl_lookup_fast(a->cl);
      if (cs) {
         cs->cur_alloc = a->alloc ? a->alloc : a->cl;
         cs->is_open = true;
      }
      ID3D12GraphicsCommandList_Reset((ID3D12GraphicsCommandList *)(uintptr_t)a->cl,
                                      (ID3D12CommandAllocator *)(uintptr_t)a->alloc,
                                      pso_ptr(a->pso));
      return;
   }
   case D3D12_OP_CL_CLOSE: {
      if (plen < sizeof(struct d3d12_w_cl_close)) return;
      const struct d3d12_w_cl_close *a = (const struct d3d12_w_cl_close *)pay;
      struct d3d12_cl_sh *cs = sh_cl_lookup_fast(a->cl);
      if (cs) cs->is_open = false;
      ID3D12GraphicsCommandList_Close((ID3D12GraphicsCommandList *)(uintptr_t)a->cl);
      return;
   }
   case D3D12_OP_CL_BARRIER: {
      if (plen < sizeof(struct d3d12_w_cl_barrier)) return;
      const struct d3d12_w_cl_barrier *a = (const struct d3d12_w_cl_barrier *)pay;
      uint32_t n = a->count;
      if (n == 0 || sizeof(*a) + (size_t)n * sizeof(struct d3d12_w_barrier_item) > plen) return;
      const struct d3d12_w_barrier_item *src = (const struct d3d12_w_barrier_item *)(pay + sizeof(*a));
      D3D12_RESOURCE_BARRIER stk[32];
      D3D12_RESOURCE_BARRIER *bs = (n <= 32U) ? stk : malloc(n * sizeof(*bs));
      if (!bs) return;
      for (uint32_t i = 0; i < n; i++) {
         memset(&bs[i], 0, sizeof(bs[i]));
         bs[i].Type = (D3D12_RESOURCE_BARRIER_TYPE)src[i].type;
         bs[i].Flags = (D3D12_RESOURCE_BARRIER_FLAGS)src[i].flags;
         if (bs[i].Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) {
            bs[i].Transition.pResource = res_ptr(src[i].res0);
            bs[i].Transition.Subresource = src[i].subresource;
            bs[i].Transition.StateBefore = (D3D12_RESOURCE_STATES)src[i].state_before;
            bs[i].Transition.StateAfter = (D3D12_RESOURCE_STATES)src[i].state_after;
         } else if (bs[i].Type == D3D12_RESOURCE_BARRIER_TYPE_ALIASING) {
            bs[i].Aliasing.pResourceBefore = res_ptr(src[i].res0);
            bs[i].Aliasing.pResourceAfter = res_ptr(src[i].res1);
         } else {
            bs[i].UAV.pResource = res_ptr(src[i].res0);
         }
      }
      ID3D12GraphicsCommandList_ResourceBarrier((ID3D12GraphicsCommandList *)(uintptr_t)a->cl, n, bs);
      if (bs != stk) free(bs);
      return;
   }
   case D3D12_OP_CL_OM_SET_RTS: {
      if (plen < sizeof(struct d3d12_w_cl_om_rts)) return;
      const struct d3d12_w_cl_om_rts *a = (const struct d3d12_w_cl_om_rts *)pay;
      D3D12_CPU_DESCRIPTOR_HANDLE rtvs[8];
      uint32_t cnt = a->num_rtvs <= 8U ? a->num_rtvs : 8U;
      for (uint32_t i = 0; i < cnt; i++) rtvs[i].ptr = a->rtvs[i];
      D3D12_CPU_DESCRIPTOR_HANDLE dsv = { .ptr = a->dsv_cpu };
      ID3D12GraphicsCommandList_OMSetRenderTargets(
         (ID3D12GraphicsCommandList *)(uintptr_t)a->cl,
         cnt, cnt ? rtvs : NULL, a->single_handle ? TRUE : FALSE,
         a->has_dsv ? &dsv : NULL);
      return;
   }
   case D3D12_OP_CL_RS_SET_VIEWPORTS: {
      if (plen < sizeof(struct d3d12_w_cl_viewports)) return;
      const struct d3d12_w_cl_viewports *a = (const struct d3d12_w_cl_viewports *)pay;
      if (sizeof(*a) + (size_t)a->count * sizeof(D3D12_VIEWPORT) > plen) return;
      ID3D12GraphicsCommandList_RSSetViewports(
         (ID3D12GraphicsCommandList *)(uintptr_t)a->cl, a->count,
         (const D3D12_VIEWPORT *)(pay + sizeof(*a)));
      return;
   }
   case D3D12_OP_CL_RS_SET_SCISSORS: {
      if (plen < sizeof(struct d3d12_w_cl_scissors)) return;
      const struct d3d12_w_cl_scissors *a = (const struct d3d12_w_cl_scissors *)pay;
      if (sizeof(*a) + (size_t)a->count * sizeof(D3D12_RECT) > plen) return;
      ID3D12GraphicsCommandList_RSSetScissorRects(
         (ID3D12GraphicsCommandList *)(uintptr_t)a->cl, a->count,
         (const D3D12_RECT *)(pay + sizeof(*a)));
      return;
   }
   case D3D12_OP_CL_CLEAR_RTV: {
      if (plen < sizeof(struct d3d12_w_cl_clear_rtv)) return;
      const struct d3d12_w_cl_clear_rtv *a = (const struct d3d12_w_cl_clear_rtv *)pay;
      D3D12_CPU_DESCRIPTOR_HANDLE h = { .ptr = a->rtv_cpu };
      const D3D12_RECT *rects = (a->num_rects && sizeof(*a) + (size_t)a->num_rects * sizeof(D3D12_RECT) <= plen)
         ? (const D3D12_RECT *)(pay + sizeof(*a)) : NULL;
      ID3D12GraphicsCommandList_ClearRenderTargetView(
         (ID3D12GraphicsCommandList *)(uintptr_t)a->cl, h, a->color, rects ? a->num_rects : 0, rects);
      return;
   }
   case D3D12_OP_CL_CLEAR_DSV: {
      if (plen < sizeof(struct d3d12_w_cl_clear_dsv)) return;
      const struct d3d12_w_cl_clear_dsv *a = (const struct d3d12_w_cl_clear_dsv *)pay;
      D3D12_CPU_DESCRIPTOR_HANDLE h = { .ptr = a->dsv_cpu };
      const D3D12_RECT *rects = (a->num_rects && sizeof(*a) + (size_t)a->num_rects * sizeof(D3D12_RECT) <= plen)
         ? (const D3D12_RECT *)(pay + sizeof(*a)) : NULL;
      ID3D12GraphicsCommandList_ClearDepthStencilView(
         (ID3D12GraphicsCommandList *)(uintptr_t)a->cl, h,
         (D3D12_CLEAR_FLAGS)a->flags, a->depth, a->stencil, rects ? a->num_rects : 0, rects);
      return;
   }
   case D3D12_OP_CL_SET_GFX_RS: {
      if (plen < sizeof(struct d3d12_w_cl_set_obj)) return;
      const struct d3d12_w_cl_set_obj *a = (const struct d3d12_w_cl_set_obj *)pay;
      ID3D12GraphicsCommandList_SetGraphicsRootSignature(
         (ID3D12GraphicsCommandList *)(uintptr_t)a->cl, (ID3D12RootSignature *)(uintptr_t)a->obj);
      return;
   }
   case D3D12_OP_CL_SET_COMP_RS: {
      if (plen < sizeof(struct d3d12_w_cl_set_obj)) return;
      const struct d3d12_w_cl_set_obj *a = (const struct d3d12_w_cl_set_obj *)pay;
      ID3D12GraphicsCommandList_SetComputeRootSignature(
         (ID3D12GraphicsCommandList *)(uintptr_t)a->cl, (ID3D12RootSignature *)(uintptr_t)a->obj);
      return;
   }
   case D3D12_OP_CL_SET_PSO: {
      if (plen < sizeof(struct d3d12_w_cl_set_obj)) return;
      const struct d3d12_w_cl_set_obj *a = (const struct d3d12_w_cl_set_obj *)pay;
      ID3D12GraphicsCommandList_SetPipelineState(
         (ID3D12GraphicsCommandList *)(uintptr_t)a->cl, pso_ptr(a->obj));
      return;
   }
   case D3D12_OP_CL_IA_SET_TOPO: {
      if (plen < sizeof(struct d3d12_w_cl_set_u32)) return;
      const struct d3d12_w_cl_set_u32 *a = (const struct d3d12_w_cl_set_u32 *)pay;
      ID3D12GraphicsCommandList_IASetPrimitiveTopology(
         (ID3D12GraphicsCommandList *)(uintptr_t)a->cl, (D3D12_PRIMITIVE_TOPOLOGY)a->val);
      return;
   }
   case D3D12_OP_CL_IA_SET_VBS: {
      if (plen < sizeof(struct d3d12_w_cl_ia_vbs)) return;
      const struct d3d12_w_cl_ia_vbs *a = (const struct d3d12_w_cl_ia_vbs *)pay;
      if (sizeof(*a) + (size_t)a->num_views * sizeof(D3D12_VERTEX_BUFFER_VIEW) > plen) return;
      const D3D12_VERTEX_BUFFER_VIEW *vbs = (const D3D12_VERTEX_BUFFER_VIEW *)(pay + sizeof(*a));
      D3D12_VERTEX_BUFFER_VIEW vbs_mod[32];
      const D3D12_VERTEX_BUFFER_VIEW *use_vbs = vbs;
      if (a->num_views > 0 && a->num_views <= 32U && shadow_vb_enabled()) {
         bool any_mod = false;
         for (uint32_t i = 0; i < a->num_views; i++) {
            uint64_t orig = vbs[i].BufferLocation;
            if (!orig || !vbs[i].SizeInBytes) continue;
            if (__builtin_expect(d3d12_prof_enabled(), 0)) {
               __atomic_fetch_add(&g_gart_vb_total, 1, __ATOMIC_RELAXED);
               if (up_track_hit_va(orig, vbs[i].SizeInBytes))
                  __atomic_fetch_add(&g_gart_vb, 1, __ATOMIC_RELAXED);
            }
            uint64_t nva = sh_rewrite_vb_range(a->cl, orig, vbs[i].SizeInBytes);
            if (nva != orig) {
               if (!any_mod) { memcpy(vbs_mod, vbs, (size_t)a->num_views * sizeof(D3D12_VERTEX_BUFFER_VIEW)); any_mod = true; }
               vbs_mod[i].BufferLocation = nva;
            }
         }
         if (any_mod) use_vbs = vbs_mod;
      } else if (__builtin_expect(d3d12_prof_enabled(), 0)) {
         for (uint32_t i = 0; i < a->num_views; i++) {
            if (!vbs[i].BufferLocation) continue;
            __atomic_fetch_add(&g_gart_vb_total, 1, __ATOMIC_RELAXED);
            if (up_track_hit_va(vbs[i].BufferLocation, vbs[i].SizeInBytes))
               __atomic_fetch_add(&g_gart_vb, 1, __ATOMIC_RELAXED);
         }
      }
      ID3D12GraphicsCommandList_IASetVertexBuffers(
         (ID3D12GraphicsCommandList *)(uintptr_t)a->cl, a->start_slot, a->num_views, use_vbs);
      return;
   }
   case D3D12_OP_CL_IA_SET_IB: {
      if (plen < sizeof(struct d3d12_w_cl_ia_ib)) return;
      const struct d3d12_w_cl_ia_ib *a = (const struct d3d12_w_cl_ia_ib *)pay;
      uint64_t loc = a->buf_loc;
      if (a->size_bytes && loc) {
         if (__builtin_expect(d3d12_prof_enabled(), 0)) {
            __atomic_fetch_add(&g_gart_ib_total, 1, __ATOMIC_RELAXED);
            if (up_track_hit_va(loc, a->size_bytes))
               __atomic_fetch_add(&g_gart_ib, 1, __ATOMIC_RELAXED);
         }
         loc = sh_rewrite_vb_range(a->cl, loc, a->size_bytes);
      }
      D3D12_INDEX_BUFFER_VIEW ibv = { loc, a->size_bytes, (DXGI_FORMAT)a->format };
      ID3D12GraphicsCommandList_IASetIndexBuffer(
         (ID3D12GraphicsCommandList *)(uintptr_t)a->cl, a->size_bytes ? &ibv : NULL);
      return;
   }
   case D3D12_OP_CL_DRAW_INST: {
      if (plen < sizeof(struct d3d12_w_cl_draw_inst)) return;
      const struct d3d12_w_cl_draw_inst *a = (const struct d3d12_w_cl_draw_inst *)pay;
      ts_cl_bump(a->cl, 0);
#if D3D12_PROFILE_SLOW_SUBMIT
      prof_cl_add(a->cl, "D(%u,%u) ", a->vtx_cnt, a->inst_cnt);
#endif
      ID3D12GraphicsCommandList_DrawInstanced(
         (ID3D12GraphicsCommandList *)(uintptr_t)a->cl,
         a->vtx_cnt, a->inst_cnt, a->start_vtx, a->start_inst);
      return;
   }
   case D3D12_OP_CL_DRAW_IDX_INST: {
      if (plen < sizeof(struct d3d12_w_cl_draw_idx)) return;
      const struct d3d12_w_cl_draw_idx *a = (const struct d3d12_w_cl_draw_idx *)pay;
      ts_cl_bump(a->cl, 0);
#if D3D12_PROFILE_SLOW_SUBMIT
      prof_cl_add(a->cl, "DI(%u,%u) ", a->idx_cnt, a->inst_cnt);
#endif
      ID3D12GraphicsCommandList_DrawIndexedInstanced(
         (ID3D12GraphicsCommandList *)(uintptr_t)a->cl,
         a->idx_cnt, a->inst_cnt, a->start_idx, a->base_vtx, a->start_inst);
      return;
   }
   case D3D12_OP_CL_DISPATCH: {
      if (plen < sizeof(struct d3d12_w_cl_dispatch)) return;
      const struct d3d12_w_cl_dispatch *a = (const struct d3d12_w_cl_dispatch *)pay;
      ts_cl_bump(a->cl, 2);
#if D3D12_PROFILE_SLOW_SUBMIT
      prof_cl_add(a->cl, "CS(%u,%u,%u) ", a->x, a->y, a->z);
#endif
      ID3D12GraphicsCommandList_Dispatch((ID3D12GraphicsCommandList *)(uintptr_t)a->cl, a->x, a->y, a->z);
      return;
   }
   case D3D12_OP_CL_COPY_BUF_REG: {
      if (plen < sizeof(struct d3d12_w_cl_copy_buf)) return;
      const struct d3d12_w_cl_copy_buf *a = (const struct d3d12_w_cl_copy_buf *)pay;
      if (__builtin_expect(d3d12_prof_enabled(), 0) && up_track_hit_res(a->src, true, a->src_off, a->num_bytes)) {
         __atomic_fetch_add(&g_gart_copy_cnt, 1, __ATOMIC_RELAXED);
         __atomic_fetch_add(&g_gart_copy_bytes, a->num_bytes, __ATOMIC_RELAXED);
      }
#if D3D12_PROFILE_SLOW_SUBMIT
      prof_cl_add(a->cl, "CB(%llu) ", (unsigned long long)a->num_bytes);
#endif
      ID3D12GraphicsCommandList_CopyBufferRegion(
         (ID3D12GraphicsCommandList *)(uintptr_t)a->cl,
         res_ptr(a->dst), a->dst_off,
         res_ptr(a->src), a->src_off, a->num_bytes);
      return;
   }
   case D3D12_OP_CL_COPY_RES: {
      if (plen < sizeof(struct d3d12_w_cl_copy_res)) return;
      const struct d3d12_w_cl_copy_res *a = (const struct d3d12_w_cl_copy_res *)pay;
#if D3D12_PROFILE_SLOW_SUBMIT
      prof_cl_add(a->cl, "CR ");
#endif
      ID3D12GraphicsCommandList_CopyResource(
         (ID3D12GraphicsCommandList *)(uintptr_t)a->cl,
         res_ptr(a->dst), res_ptr(a->src));
      return;
   }
   case D3D12_OP_CL_COPY_TEX_REG: {
      if (plen < sizeof(struct d3d12_w_cl_copy_tex)) return;
      const struct d3d12_w_cl_copy_tex *a = (const struct d3d12_w_cl_copy_tex *)pay;
#if D3D12_PROFILE_SLOW_SUBMIT
      prof_cl_add(a->cl, "CT ");
#endif
      D3D12_TEXTURE_COPY_LOCATION dloc, sloc;
      w_to_tex_copy_loc(&a->dst, &dloc);
      w_to_tex_copy_loc(&a->src, &sloc);
      D3D12_BOX box = { a->box_left, a->box_top, a->box_front, a->box_right, a->box_bottom, a->box_back };
      ID3D12GraphicsCommandList_CopyTextureRegion(
         (ID3D12GraphicsCommandList *)(uintptr_t)a->cl,
         &dloc, a->dst_x, a->dst_y, a->dst_z, &sloc, a->has_box ? &box : NULL);
      return;
   }
   case D3D12_OP_CL_SET_DESC_HEAPS: {
      if (plen < sizeof(struct d3d12_w_cl_set_heaps)) return;
      const struct d3d12_w_cl_set_heaps *a = (const struct d3d12_w_cl_set_heaps *)pay;
      struct d3d12_cl_sh *cs = sh_cl_lookup_fast(a->cl);
      if (__builtin_expect(cs && !cs->is_open, 0)) return;
      ID3D12DescriptorHeap *hs[2] = {
         (ID3D12DescriptorHeap *)(uintptr_t)a->heaps[0],
         (ID3D12DescriptorHeap *)(uintptr_t)a->heaps[1],
      };
      ID3D12GraphicsCommandList_SetDescriptorHeaps(
         (ID3D12GraphicsCommandList *)(uintptr_t)a->cl, a->count <= 2U ? a->count : 2U, hs);
      return;
   }
   case D3D12_OP_CL_SET_GFX_TABLE: {
      const struct d3d12_w_cl_root_u64 *a = (const struct d3d12_w_cl_root_u64 *)pay;
      D3D12_GPU_DESCRIPTOR_HANDLE h = { .ptr = a->val };
      ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable((ID3D12GraphicsCommandList *)(uintptr_t)a->cl, a->root_idx, h);
      return;
   }
   case D3D12_OP_CL_SET_COMP_TABLE: {
      const struct d3d12_w_cl_root_u64 *a = (const struct d3d12_w_cl_root_u64 *)pay;
      D3D12_GPU_DESCRIPTOR_HANDLE h = { .ptr = a->val };
      ID3D12GraphicsCommandList_SetComputeRootDescriptorTable((ID3D12GraphicsCommandList *)(uintptr_t)a->cl, a->root_idx, h);
      return;
   }
   case D3D12_OP_CL_SET_GFX_32C: {
      const struct d3d12_w_cl_root_32c *a = (const struct d3d12_w_cl_root_32c *)pay;
      ID3D12GraphicsCommandList_SetGraphicsRoot32BitConstant((ID3D12GraphicsCommandList *)(uintptr_t)a->cl, a->root_idx, a->src_data, a->dst_off);
      return;
   }
   case D3D12_OP_CL_SET_GFX_32CS: {
      const struct d3d12_w_cl_root_32cs *a = (const struct d3d12_w_cl_root_32cs *)pay;
      if (sizeof(*a) + (size_t)a->num_vals * 4U > plen) return;
      ID3D12GraphicsCommandList_SetGraphicsRoot32BitConstants((ID3D12GraphicsCommandList *)(uintptr_t)a->cl, a->root_idx, a->num_vals, pay + sizeof(*a), a->dst_off);
      return;
   }
   case D3D12_OP_CL_SET_COMP_32C: {
      const struct d3d12_w_cl_root_32c *a = (const struct d3d12_w_cl_root_32c *)pay;
      ID3D12GraphicsCommandList_SetComputeRoot32BitConstant((ID3D12GraphicsCommandList *)(uintptr_t)a->cl, a->root_idx, a->src_data, a->dst_off);
      return;
   }
   case D3D12_OP_CL_SET_COMP_32CS: {
      const struct d3d12_w_cl_root_32cs *a = (const struct d3d12_w_cl_root_32cs *)pay;
      if (sizeof(*a) + (size_t)a->num_vals * 4U > plen) return;
      ID3D12GraphicsCommandList_SetComputeRoot32BitConstants((ID3D12GraphicsCommandList *)(uintptr_t)a->cl, a->root_idx, a->num_vals, pay + sizeof(*a), a->dst_off);
      return;
   }
   case D3D12_OP_CL_SET_GFX_CBV: {
      const struct d3d12_w_cl_root_u64 *a = (const struct d3d12_w_cl_root_u64 *)pay;
      if (__builtin_expect(d3d12_prof_enabled(), 0))
         __atomic_fetch_add(&g_gart_cbv_total, 1, __ATOMIC_RELAXED);
      uint64_t va = sh_rewrite_cbv(a->cl, a->val);
      ID3D12GraphicsCommandList_SetGraphicsRootConstantBufferView((ID3D12GraphicsCommandList *)(uintptr_t)a->cl, a->root_idx, va);
      return;
   }
   case D3D12_OP_CL_SET_GFX_SRV: {
      const struct d3d12_w_cl_root_u64 *a = (const struct d3d12_w_cl_root_u64 *)pay;
      if (__builtin_expect(d3d12_prof_enabled(), 0) && a->val) {
         __atomic_fetch_add(&g_gart_srv_total, 1, __ATOMIC_RELAXED);
         if (up_track_hit_va(a->val, 256ULL)) __atomic_fetch_add(&g_gart_srv, 1, __ATOMIC_RELAXED);
      }
      ID3D12GraphicsCommandList_SetGraphicsRootShaderResourceView((ID3D12GraphicsCommandList *)(uintptr_t)a->cl, a->root_idx, a->val);
      return;
   }
   case D3D12_OP_CL_SET_GFX_UAV: {
      const struct d3d12_w_cl_root_u64 *a = (const struct d3d12_w_cl_root_u64 *)pay;
      ID3D12GraphicsCommandList_SetGraphicsRootUnorderedAccessView((ID3D12GraphicsCommandList *)(uintptr_t)a->cl, a->root_idx, a->val);
      return;
   }
   case D3D12_OP_CL_SET_COMP_CBV: {
      const struct d3d12_w_cl_root_u64 *a = (const struct d3d12_w_cl_root_u64 *)pay;
      if (__builtin_expect(d3d12_prof_enabled(), 0))
         __atomic_fetch_add(&g_gart_cbv_total, 1, __ATOMIC_RELAXED);
      uint64_t va = sh_rewrite_cbv(a->cl, a->val);
      ID3D12GraphicsCommandList_SetComputeRootConstantBufferView((ID3D12GraphicsCommandList *)(uintptr_t)a->cl, a->root_idx, va);
      return;
   }
   case D3D12_OP_CL_SET_COMP_SRV: {
      const struct d3d12_w_cl_root_u64 *a = (const struct d3d12_w_cl_root_u64 *)pay;
      if (__builtin_expect(d3d12_prof_enabled(), 0) && a->val) {
         __atomic_fetch_add(&g_gart_srv_total, 1, __ATOMIC_RELAXED);
         if (up_track_hit_va(a->val, 256ULL)) __atomic_fetch_add(&g_gart_srv, 1, __ATOMIC_RELAXED);
      }
      ID3D12GraphicsCommandList_SetComputeRootShaderResourceView((ID3D12GraphicsCommandList *)(uintptr_t)a->cl, a->root_idx, a->val);
      return;
   }
   case D3D12_OP_CL_SET_COMP_UAV: {
      const struct d3d12_w_cl_root_u64 *a = (const struct d3d12_w_cl_root_u64 *)pay;
      ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView((ID3D12GraphicsCommandList *)(uintptr_t)a->cl, a->root_idx, a->val);
      return;
   }
   case D3D12_OP_CL_SET_GFX_ROOT_BATCH:
   case D3D12_OP_CL_SET_COMP_ROOT_BATCH: {
      if (plen < sizeof(struct d3d12_w_cl_root_batch_hdr)) return;
      const struct d3d12_w_cl_root_batch_hdr *bh = (const struct d3d12_w_cl_root_batch_hdr *)pay;
      if (bh->count > D3D12_ROOT_BATCH_MAX ||
          sizeof(*bh) + (size_t)bh->count * sizeof(struct d3d12_w_root_batch_item) > plen)
         return;
      bool is_comp = (op == D3D12_OP_CL_SET_COMP_ROOT_BATCH);
      ID3D12GraphicsCommandList *cl = (ID3D12GraphicsCommandList *)(uintptr_t)bh->cl;
      const struct d3d12_w_root_batch_item *items = (const struct d3d12_w_root_batch_item *)(bh + 1);
      bool prof = __builtin_expect(d3d12_prof_enabled(), 0);
      for (uint32_t i = 0; i < bh->count; i++) {
         const struct d3d12_w_root_batch_item *it = &items[i];
         switch (it->kind) {
         case D3D12_ROOT_KIND_CBV: {
            if (prof) __atomic_fetch_add(&g_gart_cbv_total, 1, __ATOMIC_RELAXED);
            uint64_t va = sh_rewrite_cbv(bh->cl, it->val);
            if (is_comp) ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, it->root_idx, va);
            else         ID3D12GraphicsCommandList_SetGraphicsRootConstantBufferView(cl, it->root_idx, va);
            break;
         }
         case D3D12_ROOT_KIND_TABLE: {
            D3D12_GPU_DESCRIPTOR_HANDLE h = { .ptr = it->val };
            if (is_comp) ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, it->root_idx, h);
            else         ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(cl, it->root_idx, h);
            break;
         }
         case D3D12_ROOT_KIND_SRV: {
            if (prof && it->val) {
               __atomic_fetch_add(&g_gart_srv_total, 1, __ATOMIC_RELAXED);
               if (up_track_hit_va(it->val, 256ULL)) __atomic_fetch_add(&g_gart_srv, 1, __ATOMIC_RELAXED);
            }
            if (is_comp) ID3D12GraphicsCommandList_SetComputeRootShaderResourceView(cl, it->root_idx, it->val);
            else         ID3D12GraphicsCommandList_SetGraphicsRootShaderResourceView(cl, it->root_idx, it->val);
            break;
         }
         case D3D12_ROOT_KIND_UAV:
            if (is_comp) ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(cl, it->root_idx, it->val);
            else         ID3D12GraphicsCommandList_SetGraphicsRootUnorderedAccessView(cl, it->root_idx, it->val);
            break;
         case D3D12_ROOT_KIND_32C:
         case D3D12_ROOT_KIND_32C2: {
            uint32_t cbuf[64];
            uint32_t start_off = it->_pad;
            uint32_t n_u32 = 0;
            uint32_t ridx_c = it->root_idx;
            for (uint32_t k = i; k < bh->count; k++) {
               const struct d3d12_w_root_batch_item *ck = &items[k];
               if ((ck->kind != D3D12_ROOT_KIND_32C && ck->kind != D3D12_ROOT_KIND_32C2) ||
                   ck->root_idx != ridx_c || (uint32_t)ck->_pad != start_off + n_u32 ||
                   n_u32 + 2U > 64U)
                  break;
               cbuf[n_u32++] = (uint32_t)ck->val;
               if (ck->kind == D3D12_ROOT_KIND_32C2)
                  cbuf[n_u32++] = (uint32_t)(ck->val >> 32);
               i = k;
            }
            if (n_u32 == 1U) {
               if (is_comp) ID3D12GraphicsCommandList_SetComputeRoot32BitConstant(cl, ridx_c, cbuf[0], start_off);
               else         ID3D12GraphicsCommandList_SetGraphicsRoot32BitConstant(cl, ridx_c, cbuf[0], start_off);
            } else if (n_u32 > 1U) {
               if (is_comp) ID3D12GraphicsCommandList_SetComputeRoot32BitConstants(cl, ridx_c, n_u32, cbuf, start_off);
               else         ID3D12GraphicsCommandList_SetGraphicsRoot32BitConstants(cl, ridx_c, n_u32, cbuf, start_off);
            }
            break;
         }
         default:
            break;
         }
      }
      return;
   }
   case D3D12_OP_CL_GFX_DRAW_PACK: {
      if (plen < sizeof(struct d3d12_w_cl_gfx_pack_hdr)) return;
      const struct d3d12_w_cl_gfx_pack_hdr *gh = (const struct d3d12_w_cl_gfx_pack_hdr *)pay;
      uint16_t fl = gh->flags;
      uint16_t vbm = gh->vb_mask;
      uint32_t nr = gh->n_roots;
      uint32_t n_vbs = (uint32_t)__builtin_popcount((unsigned)vbm);
      uint16_t act = fl & D3D12_GFX_PACK_ACT_MASK;
      size_t need = sizeof(*gh);
      if (fl & D3D12_GFX_PACK_HAS_RS)      need += 8U;
      if (fl & D3D12_GFX_PACK_HAS_PSO)     need += 8U;
      if (fl & D3D12_GFX_PACK_HAS_TOPO)    need += 8U;
      if (fl & D3D12_GFX_PACK_HAS_STENCIL) need += 8U;
      if (fl & D3D12_GFX_PACK_HAS_DBOUNDS) need += 8U;
      if (fl & D3D12_GFX_PACK_HAS_VP1)     need += sizeof(D3D12_VIEWPORT);
      if (fl & D3D12_GFX_PACK_HAS_SC1)     need += sizeof(D3D12_RECT);
      need += (size_t)nr * sizeof(struct d3d12_w_root_batch_item);
      need += (size_t)n_vbs * sizeof(D3D12_VERTEX_BUFFER_VIEW);
      if (fl & D3D12_GFX_PACK_HAS_IB)   need += sizeof(struct d3d12_w_gfx_pack_ib);
      if (act == D3D12_GFX_PACK_ACT_DRAW_IDX)       need += sizeof(struct d3d12_w_gfx_pack_draw_idx);
      else if (act == D3D12_GFX_PACK_ACT_DRAW_INST) need += sizeof(struct d3d12_w_gfx_pack_draw_inst);
      else if (act == D3D12_GFX_PACK_ACT_EXEC_IND)  need += sizeof(struct d3d12_w_gfx_pack_exec_ind);
      if (nr > D3D12_ROOT_BATCH_MAX || need > plen) return;

      uint64_t cl_h = gh->cl;
      ID3D12GraphicsCommandList *cl = (ID3D12GraphicsCommandList *)(uintptr_t)cl_h;
      const uint8_t *cur = pay + sizeof(*gh);
      bool prof = __builtin_expect(d3d12_prof_enabled(), 0);

      if (fl & D3D12_GFX_PACK_HAS_RS) {
         uint64_t rs_h; memcpy(&rs_h, cur, 8U); cur += 8U;
         ID3D12GraphicsCommandList_SetGraphicsRootSignature(cl, (ID3D12RootSignature *)(uintptr_t)rs_h);
      }
      if (fl & D3D12_GFX_PACK_HAS_PSO) {
         uint64_t pso_h; memcpy(&pso_h, cur, 8U); cur += 8U;
         ID3D12GraphicsCommandList_SetPipelineState(cl, pso_ptr(pso_h));
      }
      if (fl & D3D12_GFX_PACK_HAS_TOPO) {
         uint32_t topo; memcpy(&topo, cur, 4U); cur += 8U;
         ID3D12GraphicsCommandList_IASetPrimitiveTopology(cl, (D3D12_PRIMITIVE_TOPOLOGY)topo);
      }
      if (fl & D3D12_GFX_PACK_HAS_STENCIL) {
         uint32_t sref; memcpy(&sref, cur, 4U); cur += 8U;
         ID3D12GraphicsCommandList10_OMSetStencilRef((ID3D12GraphicsCommandList10 *)(uintptr_t)cl_h, sref);
      }
      if (fl & D3D12_GFX_PACK_HAS_DBOUNDS) {
         float db[2]; memcpy(db, cur, 8U); cur += 8U;
         ID3D12GraphicsCommandList10_OMSetDepthBounds((ID3D12GraphicsCommandList10 *)(uintptr_t)cl_h, db[0], db[1]);
      }
      if (fl & D3D12_GFX_PACK_HAS_VP1) {
         D3D12_VIEWPORT vp; memcpy(&vp, cur, sizeof(vp)); cur += sizeof(vp);
         ID3D12GraphicsCommandList_RSSetViewports(cl, 1U, &vp);
      }
      if (fl & D3D12_GFX_PACK_HAS_SC1) {
         D3D12_RECT sc; memcpy(&sc, cur, sizeof(sc)); cur += sizeof(sc);
         ID3D12GraphicsCommandList_RSSetScissorRects(cl, 1U, &sc);
      }
      if (nr > 0) {
         const struct d3d12_w_root_batch_item *items = (const struct d3d12_w_root_batch_item *)cur;
         cur += (size_t)nr * sizeof(*items);
         for (uint32_t i = 0; i < nr; i++) {
            const struct d3d12_w_root_batch_item *it = &items[i];
            switch (it->kind) {
            case D3D12_ROOT_KIND_CBV: {
               if (prof) __atomic_fetch_add(&g_gart_cbv_total, 1, __ATOMIC_RELAXED);
               uint64_t va = sh_rewrite_cbv(cl_h, it->val);
               ID3D12GraphicsCommandList_SetGraphicsRootConstantBufferView(cl, it->root_idx, va);
               break;
            }
            case D3D12_ROOT_KIND_TABLE: {
               D3D12_GPU_DESCRIPTOR_HANDLE h = { .ptr = it->val };
               ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(cl, it->root_idx, h);
               break;
            }
            case D3D12_ROOT_KIND_SRV: {
               if (prof && it->val) {
                  __atomic_fetch_add(&g_gart_srv_total, 1, __ATOMIC_RELAXED);
                  if (up_track_hit_va(it->val, 256ULL)) __atomic_fetch_add(&g_gart_srv, 1, __ATOMIC_RELAXED);
               }
               ID3D12GraphicsCommandList_SetGraphicsRootShaderResourceView(cl, it->root_idx, it->val);
               break;
            }
            case D3D12_ROOT_KIND_UAV:
               ID3D12GraphicsCommandList_SetGraphicsRootUnorderedAccessView(cl, it->root_idx, it->val);
               break;
            case D3D12_ROOT_KIND_32C:
            case D3D12_ROOT_KIND_32C2: {
               uint32_t cbuf[64];
               uint32_t start_off = it->_pad;
               uint32_t n_u32 = 0;
               uint32_t ridx_c = it->root_idx;
               for (uint32_t k = i; k < nr; k++) {
                  const struct d3d12_w_root_batch_item *ck = &items[k];
                  if ((ck->kind != D3D12_ROOT_KIND_32C && ck->kind != D3D12_ROOT_KIND_32C2) ||
                      ck->root_idx != ridx_c || (uint32_t)ck->_pad != start_off + n_u32 ||
                      n_u32 + 2U > 64U)
                     break;
                  cbuf[n_u32++] = (uint32_t)ck->val;
                  if (ck->kind == D3D12_ROOT_KIND_32C2)
                     cbuf[n_u32++] = (uint32_t)(ck->val >> 32);
                  i = k;
               }
               if (n_u32 == 1U)
                  ID3D12GraphicsCommandList_SetGraphicsRoot32BitConstant(cl, ridx_c, cbuf[0], start_off);
               else if (n_u32 > 1U)
                  ID3D12GraphicsCommandList_SetGraphicsRoot32BitConstants(cl, ridx_c, n_u32, cbuf, start_off);
               break;
            }
            default:
               break;
            }
         }
      }
      if (vbm != 0) {
         D3D12_VERTEX_BUFFER_VIEW vbs[D3D12_GFX_PACK_MAX_VBS];
         memcpy(vbs, cur, (size_t)n_vbs * sizeof(D3D12_VERTEX_BUFFER_VIEW));
         cur += (size_t)n_vbs * sizeof(D3D12_VERTEX_BUFFER_VIEW);
         bool do_sh_vb = shadow_vb_enabled();
         for (uint32_t i = 0; i < n_vbs; i++) {
            uint64_t orig = vbs[i].BufferLocation;
            if (!orig || !vbs[i].SizeInBytes) continue;
            if (prof) {
               __atomic_fetch_add(&g_gart_vb_total, 1, __ATOMIC_RELAXED);
               if (up_track_hit_va(orig, vbs[i].SizeInBytes))
                  __atomic_fetch_add(&g_gart_vb, 1, __ATOMIC_RELAXED);
            }
            if (do_sh_vb)
               vbs[i].BufferLocation = sh_rewrite_vb_range(cl_h, orig, vbs[i].SizeInBytes);
         }
         /* Emit contiguous VB slot spans in minimal IASetVertexBuffers calls */
         uint32_t m = vbm, v_idx = 0;
         while (m) {
            uint32_t s0 = (uint32_t)__builtin_ctz(m);
            uint32_t shifted = m >> s0;
            uint32_t rlen = (uint32_t)__builtin_ctz(~shifted);
            m &= ~(((1U << rlen) - 1U) << s0);
            ID3D12GraphicsCommandList_IASetVertexBuffers(cl, s0, rlen, &vbs[v_idx]);
            v_idx += rlen;
         }
      }
      if (fl & D3D12_GFX_PACK_HAS_IB) {
         struct d3d12_w_gfx_pack_ib ib;
         memcpy(&ib, cur, sizeof(ib));
         cur += sizeof(ib);
         uint64_t loc = ib.buf_loc;
         if (ib.size_bytes && loc) {
            if (prof) {
               __atomic_fetch_add(&g_gart_ib_total, 1, __ATOMIC_RELAXED);
               if (up_track_hit_va(loc, ib.size_bytes))
                  __atomic_fetch_add(&g_gart_ib, 1, __ATOMIC_RELAXED);
            }
            loc = sh_rewrite_vb_range(cl_h, loc, ib.size_bytes);
         }
         D3D12_INDEX_BUFFER_VIEW ibv = { loc, ib.size_bytes, (DXGI_FORMAT)ib.format };
         ID3D12GraphicsCommandList_IASetIndexBuffer(cl, ib.size_bytes ? &ibv : NULL);
      } else if (fl & D3D12_GFX_PACK_NULL_IB) {
         ID3D12GraphicsCommandList_IASetIndexBuffer(cl, NULL);
      }

      if (act == D3D12_GFX_PACK_ACT_DRAW_IDX) {
         const struct d3d12_w_gfx_pack_draw_idx *dx = (const struct d3d12_w_gfx_pack_draw_idx *)cur;
         ts_cl_bump(cl_h, 0);
         ID3D12GraphicsCommandList_DrawIndexedInstanced(
            cl, dx->idx_cnt, dx->inst_cnt, dx->start_idx, dx->base_vtx, dx->start_inst);
      } else if (act == D3D12_GFX_PACK_ACT_DRAW_INST) {
         const struct d3d12_w_gfx_pack_draw_inst *di = (const struct d3d12_w_gfx_pack_draw_inst *)cur;
         ts_cl_bump(cl_h, 0);
         ID3D12GraphicsCommandList_DrawInstanced(
            cl, di->vtx_cnt, di->inst_cnt, di->start_vtx, di->start_inst);
      } else if (act == D3D12_GFX_PACK_ACT_EXEC_IND) {
         const struct d3d12_w_gfx_pack_exec_ind *ei = (const struct d3d12_w_gfx_pack_exec_ind *)cur;
         if (prof) {
            __atomic_fetch_add(&g_gart_ind_total, 1, __ATOMIC_RELAXED);
            if ((ei->arg_buf && up_track_hit_res(ei->arg_buf, false, ei->arg_off, 64ULL)) ||
                (ei->cnt_buf && up_track_hit_res(ei->cnt_buf, false, ei->cnt_off, 4ULL)))
               __atomic_fetch_add(&g_gart_ind, 1, __ATOMIC_RELAXED);
         }
         ts_cl_bump(cl_h, 1);
         ID3D12GraphicsCommandList10_ExecuteIndirect(
            (ID3D12GraphicsCommandList10 *)(uintptr_t)cl_h,
            (ID3D12CommandSignature *)(uintptr_t)ei->cmd_sig, ei->max_cmd_count,
            res_ptr(ei->arg_buf), ei->arg_off,
            res_ptr(ei->cnt_buf), ei->cnt_off);
      }
      return;
   }
   case D3D12_OP_CL_COMP_DISPATCH_PACK: {
      if (plen < sizeof(struct d3d12_w_cl_comp_pack_hdr)) return;
      const struct d3d12_w_cl_comp_pack_hdr *ch = (const struct d3d12_w_cl_comp_pack_hdr *)pay;
      uint16_t fl = ch->flags;
      uint32_t nr = ch->n_roots;
      uint16_t act = fl & D3D12_COMP_PACK_ACT_MASK;
      size_t need = sizeof(*ch);
      if (fl & D3D12_COMP_PACK_HAS_RS)  need += 8U;
      if (fl & D3D12_COMP_PACK_HAS_PSO) need += 8U;
      need += (size_t)nr * sizeof(struct d3d12_w_root_batch_item);
      if (act == D3D12_COMP_PACK_ACT_DISPATCH)      need += sizeof(struct d3d12_w_comp_pack_dispatch);
      else if (act == D3D12_COMP_PACK_ACT_EXEC_IND) need += sizeof(struct d3d12_w_gfx_pack_exec_ind);
      if (nr > D3D12_ROOT_BATCH_MAX || need > plen) return;

      uint64_t cl_h = ch->cl;
      ID3D12GraphicsCommandList *cl = (ID3D12GraphicsCommandList *)(uintptr_t)cl_h;
      const uint8_t *cur = pay + sizeof(*ch);
      bool prof = __builtin_expect(d3d12_prof_enabled(), 0);

      if (fl & D3D12_COMP_PACK_HAS_RS) {
         uint64_t rs_h; memcpy(&rs_h, cur, 8U); cur += 8U;
         ID3D12GraphicsCommandList_SetComputeRootSignature(cl, (ID3D12RootSignature *)(uintptr_t)rs_h);
      }
      if (fl & D3D12_COMP_PACK_HAS_PSO) {
         uint64_t pso_h; memcpy(&pso_h, cur, 8U); cur += 8U;
         ID3D12GraphicsCommandList_SetPipelineState(cl, pso_ptr(pso_h));
      }
      if (nr > 0) {
         const struct d3d12_w_root_batch_item *items = (const struct d3d12_w_root_batch_item *)cur;
         cur += (size_t)nr * sizeof(*items);
         for (uint32_t i = 0; i < nr; i++) {
            const struct d3d12_w_root_batch_item *it = &items[i];
            switch (it->kind) {
            case D3D12_ROOT_KIND_CBV: {
               if (prof) __atomic_fetch_add(&g_gart_cbv_total, 1, __ATOMIC_RELAXED);
               uint64_t va = sh_rewrite_cbv(cl_h, it->val);
               ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(cl, it->root_idx, va);
               break;
            }
            case D3D12_ROOT_KIND_TABLE: {
               D3D12_GPU_DESCRIPTOR_HANDLE h = { .ptr = it->val };
               ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(cl, it->root_idx, h);
               break;
            }
            case D3D12_ROOT_KIND_SRV: {
               if (prof && it->val) {
                  __atomic_fetch_add(&g_gart_srv_total, 1, __ATOMIC_RELAXED);
                  if (up_track_hit_va(it->val, 256ULL)) __atomic_fetch_add(&g_gart_srv, 1, __ATOMIC_RELAXED);
               }
               ID3D12GraphicsCommandList_SetComputeRootShaderResourceView(cl, it->root_idx, it->val);
               break;
            }
            case D3D12_ROOT_KIND_UAV:
               ID3D12GraphicsCommandList_SetComputeRootUnorderedAccessView(cl, it->root_idx, it->val);
               break;
            case D3D12_ROOT_KIND_32C:
            case D3D12_ROOT_KIND_32C2: {
               uint32_t cbuf[64];
               uint32_t start_off = it->_pad;
               uint32_t n_u32 = 0;
               uint32_t ridx_c = it->root_idx;
               for (uint32_t k = i; k < nr; k++) {
                  const struct d3d12_w_root_batch_item *ck = &items[k];
                  if ((ck->kind != D3D12_ROOT_KIND_32C && ck->kind != D3D12_ROOT_KIND_32C2) ||
                      ck->root_idx != ridx_c || (uint32_t)ck->_pad != start_off + n_u32 ||
                      n_u32 + 2U > 64U)
                     break;
                  cbuf[n_u32++] = (uint32_t)ck->val;
                  if (ck->kind == D3D12_ROOT_KIND_32C2)
                     cbuf[n_u32++] = (uint32_t)(ck->val >> 32);
                  i = k;
               }
               if (n_u32 == 1U)
                  ID3D12GraphicsCommandList_SetComputeRoot32BitConstant(cl, ridx_c, cbuf[0], start_off);
               else if (n_u32 > 1U)
                  ID3D12GraphicsCommandList_SetComputeRoot32BitConstants(cl, ridx_c, n_u32, cbuf, start_off);
               break;
            }
            default:
               break;
            }
         }
      }
      if (act == D3D12_COMP_PACK_ACT_DISPATCH) {
         const struct d3d12_w_comp_pack_dispatch *dp = (const struct d3d12_w_comp_pack_dispatch *)cur;
         ts_cl_bump(cl_h, 2);
         ID3D12GraphicsCommandList_Dispatch(cl, dp->x, dp->y, dp->z);
      } else if (act == D3D12_COMP_PACK_ACT_EXEC_IND) {
         const struct d3d12_w_gfx_pack_exec_ind *ei = (const struct d3d12_w_gfx_pack_exec_ind *)cur;
         if (prof) {
            __atomic_fetch_add(&g_gart_ind_total, 1, __ATOMIC_RELAXED);
            if ((ei->arg_buf && up_track_hit_res(ei->arg_buf, false, ei->arg_off, 64ULL)) ||
                (ei->cnt_buf && up_track_hit_res(ei->cnt_buf, false, ei->cnt_off, 4ULL)))
               __atomic_fetch_add(&g_gart_ind, 1, __ATOMIC_RELAXED);
         }
         ts_cl_bump(cl_h, 1);
         ID3D12GraphicsCommandList10_ExecuteIndirect(
            (ID3D12GraphicsCommandList10 *)(uintptr_t)cl_h,
            (ID3D12CommandSignature *)(uintptr_t)ei->cmd_sig, ei->max_cmd_count,
            res_ptr(ei->arg_buf), ei->arg_off,
            res_ptr(ei->cnt_buf), ei->cnt_off);
      }
      return;
   }
   case D3D12_OP_CL_DRAW_IDX_BATCH: {
      if (plen < sizeof(struct d3d12_w_cl_draw_idx_batch_hdr)) return;
      const struct d3d12_w_cl_draw_idx_batch_hdr *bh = (const struct d3d12_w_cl_draw_idx_batch_hdr *)pay;
      if (bh->count == 0 || bh->count > D3D12_CL_ACTION_BATCH_MAX ||
          sizeof(*bh) + (size_t)bh->count * sizeof(struct d3d12_w_gfx_pack_draw_idx) > plen)
         return;
      const struct d3d12_w_gfx_pack_draw_idx *it = (const struct d3d12_w_gfx_pack_draw_idx *)(bh + 1);
      ID3D12GraphicsCommandList *cl = (ID3D12GraphicsCommandList *)(uintptr_t)bh->cl;
      ts_cl_bump_n(bh->cl, 0, bh->count);
      for (uint32_t i = 0; i < bh->count; i++) {
         ID3D12GraphicsCommandList_DrawIndexedInstanced(
            cl, it[i].idx_cnt, it[i].inst_cnt, it[i].start_idx, it[i].base_vtx, it[i].start_inst);
      }
      return;
   }
   case D3D12_OP_CL_EXEC_IND_BATCH: {
      if (plen < sizeof(struct d3d12_w_cl_exec_ind_batch_hdr)) return;
      const struct d3d12_w_cl_exec_ind_batch_hdr *bh = (const struct d3d12_w_cl_exec_ind_batch_hdr *)pay;
      if (bh->count == 0 || bh->count > D3D12_CL_ACTION_BATCH_MAX ||
          sizeof(*bh) + (size_t)bh->count * sizeof(struct d3d12_w_exec_ind_item) > plen)
         return;
      const struct d3d12_w_exec_ind_item *it = (const struct d3d12_w_exec_ind_item *)(bh + 1);
      ID3D12GraphicsCommandList10 *cl = (ID3D12GraphicsCommandList10 *)(uintptr_t)bh->cl;
      ID3D12CommandSignature *csig = (ID3D12CommandSignature *)(uintptr_t)bh->cmd_sig;
      ID3D12Resource *arg_r = res_ptr(bh->arg_buf);
      ID3D12Resource *cnt_r = res_ptr(bh->cnt_buf);
      bool prof = __builtin_expect(d3d12_prof_enabled(), 0);
      if (prof)
         __atomic_fetch_add(&g_gart_ind_total, bh->count, __ATOMIC_RELAXED);
      ts_cl_bump_n(bh->cl, 1, bh->count);
      for (uint32_t i = 0; i < bh->count; i++) {
         if (prof &&
             ((bh->arg_buf && up_track_hit_res(bh->arg_buf, false, it[i].arg_off, 64ULL)) ||
              (bh->cnt_buf && up_track_hit_res(bh->cnt_buf, false, it[i].cnt_off, 4ULL))))
            __atomic_fetch_add(&g_gart_ind, 1, __ATOMIC_RELAXED);
         ID3D12GraphicsCommandList10_ExecuteIndirect(
            cl, csig, it[i].max_cmd_count, arg_r, it[i].arg_off, cnt_r, it[i].cnt_off);
      }
      return;
   }
   case D3D12_OP_CL_OM_STENCIL_REF: {
      const struct d3d12_w_cl_set_u32 *a = (const struct d3d12_w_cl_set_u32 *)pay;
      ID3D12GraphicsCommandList10_OMSetStencilRef((ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl, a->val);
      return;
   }
   case D3D12_OP_CL_OM_BLEND_FACTOR: {
      if (plen < 24U) return;
      uint64_t cl; float bf[4];
      memcpy(&cl, pay, 8); memcpy(bf, pay + 8, 16);
      ID3D12GraphicsCommandList10_OMSetBlendFactor((ID3D12GraphicsCommandList10 *)(uintptr_t)cl, bf);
      return;
   }
   case D3D12_OP_CL_CLEAR_STATE: {
      if (plen < sizeof(struct d3d12_w_cl_set_obj)) return;
      const struct d3d12_w_cl_set_obj *a = (const struct d3d12_w_cl_set_obj *)pay;
      ID3D12GraphicsCommandList10_ClearState((ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl,
                                             pso_ptr(a->obj));
      return;
   }
   case D3D12_OP_CL_EXEC_INDIRECT: {
      if (plen < sizeof(struct d3d12_w_cl_exec_indirect)) return;
      const struct d3d12_w_cl_exec_indirect *a = (const struct d3d12_w_cl_exec_indirect *)pay;
      if (__builtin_expect(d3d12_prof_enabled(), 0)) {
         __atomic_fetch_add(&g_gart_ind_total, 1, __ATOMIC_RELAXED);
         if ((a->arg_buf && up_track_hit_res(a->arg_buf, false, a->arg_off, 64ULL)) ||
             (a->cnt_buf && up_track_hit_res(a->cnt_buf, false, a->cnt_off, 4ULL)))
            __atomic_fetch_add(&g_gart_ind, 1, __ATOMIC_RELAXED);
      }
      ts_cl_bump(a->cl, 1);
#if D3D12_PROFILE_SLOW_SUBMIT
      prof_cl_add(a->cl, "IND(%u,cnt=%d) ", a->max_cmd_count, a->cnt_buf ? 1 : 0);
#endif
      ID3D12GraphicsCommandList10_ExecuteIndirect(
         (ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl,
         (ID3D12CommandSignature *)(uintptr_t)a->cmd_sig, a->max_cmd_count,
         res_ptr(a->arg_buf), a->arg_off,
         res_ptr(a->cnt_buf), a->cnt_off);
      return;
   }
   case D3D12_OP_CL_BEGIN_QUERY: {
      if (plen < sizeof(struct d3d12_w_cl_query)) return;
      const struct d3d12_w_cl_query *a = (const struct d3d12_w_cl_query *)pay;
      ID3D12GraphicsCommandList10_BeginQuery(
         (ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl,
         (ID3D12QueryHeap *)(uintptr_t)a->qheap, (D3D12_QUERY_TYPE)a->type, a->idx);
      return;
   }
   case D3D12_OP_CL_END_QUERY: {
      if (plen < sizeof(struct d3d12_w_cl_query)) return;
      const struct d3d12_w_cl_query *a = (const struct d3d12_w_cl_query *)pay;
      ID3D12GraphicsCommandList10_EndQuery(
         (ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl,
         (ID3D12QueryHeap *)(uintptr_t)a->qheap, (D3D12_QUERY_TYPE)a->type, a->idx);
      return;
   }
   case D3D12_OP_CL_RESOLVE_QUERY: {
      if (plen < sizeof(struct d3d12_w_cl_resolve_query)) return;
      const struct d3d12_w_cl_resolve_query *a = (const struct d3d12_w_cl_resolve_query *)pay;
      ID3D12GraphicsCommandList10_ResolveQueryData(
         (ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl,
         (ID3D12QueryHeap *)(uintptr_t)a->qheap, (D3D12_QUERY_TYPE)a->type,
         a->start_idx, a->num_queries, res_ptr(a->dst_buf), a->dst_off);
      return;
   }
   case D3D12_OP_CL_CLEAR_UAV_UINT: {
      if (plen < sizeof(struct d3d12_w_cl_clear_uav)) return;
      const struct d3d12_w_cl_clear_uav *a = (const struct d3d12_w_cl_clear_uav *)pay;
      D3D12_GPU_DESCRIPTOR_HANDLE gh = { .ptr = a->gpu_handle };
      D3D12_CPU_DESCRIPTOR_HANDLE ch = { .ptr = a->cpu_handle };
      const D3D12_RECT *rects = (a->num_rects && sizeof(*a) + (size_t)a->num_rects * sizeof(D3D12_RECT) <= plen)
         ? (const D3D12_RECT *)(pay + sizeof(*a)) : NULL;
      ID3D12GraphicsCommandList10_ClearUnorderedAccessViewUint(
         (ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl, gh, ch,
         res_ptr(a->res_handle), a->vals, rects ? a->num_rects : 0, rects);
      return;
   }
   case D3D12_OP_CL_CLEAR_UAV_FLOAT: {
      if (plen < sizeof(struct d3d12_w_cl_clear_uav)) return;
      const struct d3d12_w_cl_clear_uav *a = (const struct d3d12_w_cl_clear_uav *)pay;
      D3D12_GPU_DESCRIPTOR_HANDLE gh = { .ptr = a->gpu_handle };
      D3D12_CPU_DESCRIPTOR_HANDLE ch = { .ptr = a->cpu_handle };
      FLOAT fvals[4]; memcpy(fvals, a->vals, 16);
      const D3D12_RECT *rects = (a->num_rects && sizeof(*a) + (size_t)a->num_rects * sizeof(D3D12_RECT) <= plen)
         ? (const D3D12_RECT *)(pay + sizeof(*a)) : NULL;
      ID3D12GraphicsCommandList10_ClearUnorderedAccessViewFloat(
         (ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl, gh, ch,
         res_ptr(a->res_handle), fvals, rects ? a->num_rects : 0, rects);
      return;
   }
   case D3D12_OP_CL_DISCARD_RES: {
      if (plen < sizeof(struct d3d12_w_cl_discard_res)) return;
      const struct d3d12_w_cl_discard_res *a = (const struct d3d12_w_cl_discard_res *)pay;
      D3D12_DISCARD_REGION reg;
      memset(&reg, 0, sizeof(reg));
      if (a->has_region) {
         reg.NumRects = a->num_rects;
         reg.pRects = (a->num_rects && sizeof(*a) + (size_t)a->num_rects * sizeof(D3D12_RECT) <= plen)
            ? (const D3D12_RECT *)(pay + sizeof(*a)) : NULL;
         reg.FirstSubresource = a->first_subres;
         reg.NumSubresources = a->num_subres;
      }
      ID3D12GraphicsCommandList10_DiscardResource(
         (ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl,
         res_ptr(a->res_handle), a->has_region ? &reg : NULL);
      return;
   }
   case D3D12_OP_CL_SET_PREDICATION: {
      if (plen < sizeof(struct d3d12_w_cl_predication)) return;
      const struct d3d12_w_cl_predication *a = (const struct d3d12_w_cl_predication *)pay;
      ID3D12GraphicsCommandList10_SetPredication(
         (ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl,
         res_ptr(a->buf_handle), a->aligned_off, (D3D12_PREDICATION_OP)a->op);
      return;
   }
   case D3D12_OP_CL_RESOLVE_SUBRES: {
      if (plen < sizeof(struct d3d12_w_cl_resolve_subres)) return;
      const struct d3d12_w_cl_resolve_subres *a = (const struct d3d12_w_cl_resolve_subres *)pay;
      ID3D12GraphicsCommandList10_ResolveSubresource(
         (ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl,
         res_ptr(a->dst_res), a->dst_sub,
         res_ptr(a->src_res), a->src_sub, (DXGI_FORMAT)a->format);
      return;
   }
   case D3D12_OP_CL_RESOLVE_SUBRES_RG: {
      if (plen < sizeof(struct d3d12_w_cl_resolve_subres_rg)) return;
      const struct d3d12_w_cl_resolve_subres_rg *a = (const struct d3d12_w_cl_resolve_subres_rg *)pay;
      D3D12_RECT r = { a->rect[0], a->rect[1], a->rect[2], a->rect[3] };
      ID3D12GraphicsCommandList10_ResolveSubresourceRegion(
         (ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl,
         res_ptr(a->dst_res), a->dst_sub, a->dst_x, a->dst_y,
         res_ptr(a->src_res), a->src_sub,
         a->has_rect ? &r : NULL, (DXGI_FORMAT)a->format, (D3D12_RESOLVE_MODE)a->mode);
      return;
   }
   case D3D12_OP_CL_SO_SET_TARGETS: {
      if (plen < sizeof(struct d3d12_w_cl_so_targets)) return;
      const struct d3d12_w_cl_so_targets *a = (const struct d3d12_w_cl_so_targets *)pay;
      if (sizeof(*a) + (size_t)a->num_views * sizeof(D3D12_STREAM_OUTPUT_BUFFER_VIEW) > plen) return;
      ID3D12GraphicsCommandList10_SOSetTargets(
         (ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl, a->start_slot, a->num_views,
         a->num_views ? (const D3D12_STREAM_OUTPUT_BUFFER_VIEW *)(pay + sizeof(*a)) : NULL);
      return;
   }
   case D3D12_OP_CL_EXEC_BUNDLE: {
      if (plen < sizeof(struct d3d12_w_cl_set_obj)) return;
      const struct d3d12_w_cl_set_obj *a = (const struct d3d12_w_cl_set_obj *)pay;
      sh_cl_mark_shader_work(a->cl);
      ID3D12GraphicsCommandList10_ExecuteBundle(
         (ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl,
         (ID3D12GraphicsCommandList *)(uintptr_t)a->obj);
      return;
   }
   case D3D12_OP_CL_OM_DEPTH_BOUNDS: {
      if (plen < sizeof(struct d3d12_w_cl_depth_bounds)) return;
      const struct d3d12_w_cl_depth_bounds *a = (const struct d3d12_w_cl_depth_bounds *)pay;
      ID3D12GraphicsCommandList10_OMSetDepthBounds((ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl, a->fmin, a->fmax);
      return;
   }
   case D3D12_OP_CL_SET_SAMPLE_POS: {
      if (plen < 16U) return;
      uint64_t cl; uint32_t ns, np;
      memcpy(&cl, pay, 8); memcpy(&ns, pay + 8, 4); memcpy(&np, pay + 12, 4);
      size_t sz = (size_t)ns * (size_t)np * sizeof(D3D12_SAMPLE_POSITION);
      const D3D12_SAMPLE_POSITION *pos = (sz && 16U + sz <= plen) ? (const D3D12_SAMPLE_POSITION *)(pay + 16U) : NULL;
      ID3D12GraphicsCommandList10_SetSamplePositions((ID3D12GraphicsCommandList10 *)(uintptr_t)cl, ns, np, (D3D12_SAMPLE_POSITION *)pos);
      return;
   }
   case D3D12_OP_CL_SET_VIEW_INST: {
      const struct d3d12_w_cl_set_u32 *a = (const struct d3d12_w_cl_set_u32 *)pay;
      ID3D12GraphicsCommandList10_SetViewInstanceMask((ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl, a->val);
      return;
   }
   case D3D12_OP_CL_WRITE_BUF_IMM: {
      if (plen < 16U) return;
      uint64_t cl; uint32_t cnt, has_modes;
      memcpy(&cl, pay, 8); memcpy(&cnt, pay + 8, 4); memcpy(&has_modes, pay + 12, 4);
      size_t psz = (size_t)cnt * sizeof(D3D12_WRITEBUFFERIMMEDIATE_PARAMETER);
      size_t msz = has_modes ? (size_t)cnt * sizeof(D3D12_WRITEBUFFERIMMEDIATE_MODE) : 0;
      if (16U + psz + msz > plen) return;
      static uint32_t s_wbi_logs = 0;
      uint32_t wbi_n = __atomic_load_n(&s_wbi_logs, __ATOMIC_RELAXED);
      if (wbi_n < 8U && cnt > 0) {
         uint32_t wn = __atomic_add_fetch(&s_wbi_logs, 1U, __ATOMIC_RELAXED);
         if (wn <= 8U) {
            const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER *wp = (const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER *)(pay + 16U);
            fprintf(stderr, "[d3d12-vkd] WriteBufferImmediate #%u: cl=%p cnt=%u dest[0]=0x%llx val[0]=0x%x\n",
                    wn, (void *)(uintptr_t)cl, cnt, (unsigned long long)wp[0].Dest, wp[0].Value);
         }
      }
      ID3D12GraphicsCommandList10_WriteBufferImmediate(
         (ID3D12GraphicsCommandList10 *)(uintptr_t)cl, cnt,
         (const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER *)(pay + 16U),
         has_modes ? (const D3D12_WRITEBUFFERIMMEDIATE_MODE *)(pay + 16U + psz) : NULL);
      return;
   }
   case D3D12_OP_CL_BEGIN_RPASS: {
      struct d3d12_rbuf r; struct d3d12_arena ar;
      rbuf_init(&r, pay, plen); arena_init(&ar);
      uint64_t cl = 0; UINT nrt = 0;
      D3D12_RENDER_PASS_RENDER_TARGET_DESC *rts = NULL;
      D3D12_RENDER_PASS_DEPTH_STENCIL_DESC *ds = NULL;
      D3D12_RENDER_PASS_FLAGS fl = 0;
      if (ser_unpack_begin_rpass(&r, &ar, &cl, &nrt, &rts, &ds, &fl)) {
         for (UINT i = 0; i < nrt; i++) {
            if (rts[i].EndingAccess.Type == D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_RESOLVE) {
               rts[i].EndingAccess.Resolve.pSrcResource = res_ptr((uint64_t)(uintptr_t)rts[i].EndingAccess.Resolve.pSrcResource);
               rts[i].EndingAccess.Resolve.pDstResource = res_ptr((uint64_t)(uintptr_t)rts[i].EndingAccess.Resolve.pDstResource);
            }
         }
         if (ds) {
            if (ds->DepthEndingAccess.Type == D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_RESOLVE) {
               ds->DepthEndingAccess.Resolve.pSrcResource = res_ptr((uint64_t)(uintptr_t)ds->DepthEndingAccess.Resolve.pSrcResource);
               ds->DepthEndingAccess.Resolve.pDstResource = res_ptr((uint64_t)(uintptr_t)ds->DepthEndingAccess.Resolve.pDstResource);
            }
            if (ds->StencilEndingAccess.Type == D3D12_RENDER_PASS_ENDING_ACCESS_TYPE_RESOLVE) {
               ds->StencilEndingAccess.Resolve.pSrcResource = res_ptr((uint64_t)(uintptr_t)ds->StencilEndingAccess.Resolve.pSrcResource);
               ds->StencilEndingAccess.Resolve.pDstResource = res_ptr((uint64_t)(uintptr_t)ds->StencilEndingAccess.Resolve.pDstResource);
            }
         }
         ID3D12GraphicsCommandList10_BeginRenderPass((ID3D12GraphicsCommandList10 *)(uintptr_t)cl, nrt, rts, ds, fl);
      }
      arena_free(&ar);
      return;
   }
   case D3D12_OP_CL_END_RPASS: {
      if (plen < 8U) return;
      uint64_t cl; memcpy(&cl, pay, 8);
      ID3D12GraphicsCommandList10_EndRenderPass((ID3D12GraphicsCommandList10 *)(uintptr_t)cl);
      return;
   }
   case D3D12_OP_CL_BUILD_RTAS: {
      struct d3d12_rbuf r; struct d3d12_arena ar;
      rbuf_init(&r, pay, plen); arena_init(&ar);
      uint64_t cl = rbuf_u64(&r);
      D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC bd;
      memset(&bd, 0, sizeof(bd));
      bd.DestAccelerationStructureData = rbuf_u64(&r);
      bd.SourceAccelerationStructureData = rbuf_u64(&r);
      bd.ScratchAccelerationStructureData = rbuf_u64(&r);
      uint32_t npb = rbuf_u32(&r);
      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC *pbs = NULL;
      if (npb) {
         pbs = (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC *)arena_alloc(&ar, (size_t)npb * sizeof(*pbs));
         rbuf_bytes(&r, pbs, (size_t)npb * sizeof(*pbs));
      }
      if (ser_unpack_rtas_inputs(&r, &ar, &bd.Inputs)) {
         sh_cl_mark_shader_work(cl);
         ts_cl_bump(cl, 2);
         ID3D12GraphicsCommandList10_BuildRaytracingAccelerationStructure(
            (ID3D12GraphicsCommandList10 *)(uintptr_t)cl, &bd, npb, pbs);
      }
      arena_free(&ar);
      return;
   }
   case D3D12_OP_CL_EMIT_RTAS_INFO: {
      if (plen < sizeof(struct d3d12_w_cl_emit_rtas)) return;
      const struct d3d12_w_cl_emit_rtas *a = (const struct d3d12_w_cl_emit_rtas *)pay;
      if (sizeof(*a) + (size_t)a->num_src * 8U > plen) return;
      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC pb = {
         a->dst_va, (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE)a->info_type
      };
      ID3D12GraphicsCommandList10_EmitRaytracingAccelerationStructurePostbuildInfo(
         (ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl, &pb, a->num_src,
         (const D3D12_GPU_VIRTUAL_ADDRESS *)(pay + sizeof(*a)));
      return;
   }
   case D3D12_OP_CL_COPY_RTAS: {
      if (plen < sizeof(struct d3d12_w_cl_copy_rtas)) return;
      const struct d3d12_w_cl_copy_rtas *a = (const struct d3d12_w_cl_copy_rtas *)pay;
      ID3D12GraphicsCommandList10_CopyRaytracingAccelerationStructure(
         (ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl, a->dst, a->src,
         (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE)a->mode);
      return;
   }
   case D3D12_OP_CL_SET_PSO1: {
      if (plen < sizeof(struct d3d12_w_cl_set_obj)) return;
      const struct d3d12_w_cl_set_obj *a = (const struct d3d12_w_cl_set_obj *)pay;
      ID3D12GraphicsCommandList10_SetPipelineState1(
         (ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl, (ID3D12StateObject *)(uintptr_t)a->obj);
      return;
   }
   case D3D12_OP_CL_DISPATCH_RAYS: {
      if (plen < 8U + sizeof(D3D12_DISPATCH_RAYS_DESC)) return;
      uint64_t cl; memcpy(&cl, pay, 8);
      D3D12_DISPATCH_RAYS_DESC d; memcpy(&d, pay + 8, sizeof(d));
      sh_cl_mark_shader_work(cl);
      ts_cl_bump(cl, 2);
#if D3D12_PROFILE_SLOW_SUBMIT
      prof_cl_add(cl, "RAY(%u,%u,%u) ", d.Width, d.Height, d.Depth);
#endif
      ID3D12GraphicsCommandList10_DispatchRays((ID3D12GraphicsCommandList10 *)(uintptr_t)cl, &d);
      return;
   }
   case D3D12_OP_CL_RS_SHADING_RATE: {
      if (plen < sizeof(struct d3d12_w_cl_shading_rate)) return;
      const struct d3d12_w_cl_shading_rate *a = (const struct d3d12_w_cl_shading_rate *)pay;
      D3D12_SHADING_RATE_COMBINER comb[2] = { (D3D12_SHADING_RATE_COMBINER)a->c0, (D3D12_SHADING_RATE_COMBINER)a->c1 };
      ID3D12GraphicsCommandList10_RSSetShadingRate(
         (ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl, (D3D12_SHADING_RATE)a->rate,
         a->has_comb ? comb : NULL);
      return;
   }
   case D3D12_OP_CL_RS_SHADING_IMG: {
      if (plen < sizeof(struct d3d12_w_cl_set_obj)) return;
      const struct d3d12_w_cl_set_obj *a = (const struct d3d12_w_cl_set_obj *)pay;
      ID3D12GraphicsCommandList10_RSSetShadingRateImage(
         (ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl, res_ptr(a->obj));
      return;
   }
   case D3D12_OP_CL_DISPATCH_MESH: {
      if (plen < sizeof(struct d3d12_w_cl_dispatch_mesh)) return;
      const struct d3d12_w_cl_dispatch_mesh *a = (const struct d3d12_w_cl_dispatch_mesh *)pay;
      ts_cl_bump(a->cl, 0);
#if D3D12_PROFILE_SLOW_SUBMIT
      prof_cl_add(a->cl, "MS(%u,%u,%u) ", a->x, a->y, a->z);
#endif
      ID3D12GraphicsCommandList10_DispatchMesh((ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl, a->x, a->y, a->z);
      return;
   }
   case D3D12_OP_CL_ENHANCED_BARRIER: {
      struct d3d12_rbuf r; struct d3d12_arena ar;
      rbuf_init(&r, pay, plen); arena_init(&ar);
      uint64_t cl = 0; UINT ng = 0; D3D12_BARRIER_GROUP *gs = NULL;
      if (ser_unpack_barrier_groups(&r, &ar, &cl, &ng, &gs)) {
         for (UINT g = 0; g < ng; g++) {
            if (gs[g].Type == D3D12_BARRIER_TYPE_TEXTURE && gs[g].pTextureBarriers) {
               D3D12_TEXTURE_BARRIER *tb = (D3D12_TEXTURE_BARRIER *)gs[g].pTextureBarriers;
               for (UINT i = 0; i < gs[g].NumBarriers; i++)
                  tb[i].pResource = res_ptr((uint64_t)(uintptr_t)tb[i].pResource);
            } else if (gs[g].Type == D3D12_BARRIER_TYPE_BUFFER && gs[g].pBufferBarriers) {
               D3D12_BUFFER_BARRIER *bb = (D3D12_BUFFER_BARRIER *)gs[g].pBufferBarriers;
               for (UINT i = 0; i < gs[g].NumBarriers; i++)
                  bb[i].pResource = res_ptr((uint64_t)(uintptr_t)bb[i].pResource);
            }
         }
         ID3D12GraphicsCommandList10_Barrier((ID3D12GraphicsCommandList10 *)(uintptr_t)cl, ng, gs);
      }
      arena_free(&ar);
      return;
   }
   case D3D12_OP_CL_OM_STENCIL_FB: {
      if (plen < sizeof(struct d3d12_w_cl_u32_pair)) return;
      const struct d3d12_w_cl_u32_pair *a = (const struct d3d12_w_cl_u32_pair *)pay;
      ID3D12GraphicsCommandList10_OMSetFrontAndBackStencilRef((ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl, a->a, a->b);
      return;
   }
   case D3D12_OP_CL_RS_DEPTH_BIAS: {
      if (plen < sizeof(struct d3d12_w_cl_depth_bias)) return;
      const struct d3d12_w_cl_depth_bias *a = (const struct d3d12_w_cl_depth_bias *)pay;
      ID3D12GraphicsCommandList10_RSSetDepthBias((ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl, a->bias, a->clamp, a->slope);
      return;
   }
   case D3D12_OP_CL_IA_STRIP_CUT: {
      const struct d3d12_w_cl_set_u32 *a = (const struct d3d12_w_cl_set_u32 *)pay;
      ID3D12GraphicsCommandList10_IASetIndexBufferStripCutValue(
         (ID3D12GraphicsCommandList10 *)(uintptr_t)a->cl, (D3D12_INDEX_BUFFER_STRIP_CUT_VALUE)a->val);
      return;
   }
   case D3D12_OP_CL_LAUNCH_CUBIN: {
      if (plen < 40U) return;
      uint64_t cl_h, ch_h; uint32_t bx, by, bz, smem, psz;
      memcpy(&cl_h, pay + 0, 8); memcpy(&ch_h, pay + 8, 8);
      memcpy(&bx, pay + 16, 4); memcpy(&by, pay + 20, 4); memcpy(&bz, pay + 24, 4);
      memcpy(&smem, pay + 28, 4); memcpy(&psz, pay + 32, 4);
      if (40U + (size_t)psz > plen || !cl_h || !ch_h) return;
      ts_cl_bump(cl_h, 3);
      /* Lock-free TLS lookup of cached ID3D12GraphicsCommandListExt1 on cl_sh (saves 9,000/s rwlocks!) */
      ID3D12GraphicsCommandListExt1 *ext = NULL;
      bool own_ext = false;
      struct d3d12_cl_sh *cs = sh_cl_lookup_fast(cl_h);
      if (cs) {
         ext = __atomic_load_n(&cs->ext, __ATOMIC_ACQUIRE);
         if (__builtin_expect(!ext, 0)) {
            ID3D12GraphicsCommandListExt1 *ne = NULL;
            if (SUCCEEDED(IUnknown_QueryInterface((IUnknown *)(uintptr_t)cl_h,
                                                  &IID_ID3D12GraphicsCommandListExt1, (void **)&ne)) && ne) {
               ID3D12GraphicsCommandListExt1 *exp = NULL;
               if (__atomic_compare_exchange_n(&cs->ext, &exp, ne, false, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {
                  ext = ne;
               } else {
                  ID3D12GraphicsCommandListExt1_Release(ne);
                  ext = exp;
               }
            }
         }
      }
      if (!ext) {
         if (SUCCEEDED(IUnknown_QueryInterface((IUnknown *)(uintptr_t)cl_h,
                                               &IID_ID3D12GraphicsCommandListExt1, (void **)&ext)) && ext)
            own_ext = true;
      }
      if (ext) {
         static uint64_t s_cubin_launches = 0;
         uint64_t cl_n = __atomic_add_fetch(&s_cubin_launches, 1ULL, __ATOMIC_RELAXED);
         if (cl_n == 1ULL || (d3d12_prof_enabled() && (cl_n % 1000ULL) == 0ULL)) {
            fprintf(stderr, "[d3d12-vkd] DLSS CUBIN launch #%llu (grid=%ux%ux%u smem=%u psz=%u)\n",
                    (unsigned long long)cl_n, bx, by, bz, smem, psz);
         }
         ID3D12GraphicsCommandListExt1_LaunchCubinShaderEx(
            ext, (D3D12_CUBIN_DATA_HANDLE *)(uintptr_t)ch_h,
            bx, by, bz, smem, pay + 40U, psz, NULL, 0);
         if (own_ext) ID3D12GraphicsCommandListExt1_Release(ext);
      }
      return;
   }
   case D3D12_OP_CL_COPY_TILES: {
      if (plen < 8 + 8 + sizeof(D3D12_TILED_RESOURCE_COORDINATE) + sizeof(D3D12_TILE_REGION_SIZE) + 8 + 8 + 4) return;
      size_t o = 0;
      uint64_t cl, tres, buf, boff; uint32_t fl;
      D3D12_TILED_RESOURCE_COORDINATE tc; D3D12_TILE_REGION_SIZE trs;
      memcpy(&cl, pay + o, 8); o += 8;
      memcpy(&tres, pay + o, 8); o += 8;
      memcpy(&tc, pay + o, sizeof(tc)); o += sizeof(tc);
      memcpy(&trs, pay + o, sizeof(trs)); o += sizeof(trs);
      memcpy(&buf, pay + o, 8); o += 8;
      memcpy(&boff, pay + o, 8); o += 8;
      memcpy(&fl, pay + o, 4);
      ID3D12GraphicsCommandList10_CopyTiles((ID3D12GraphicsCommandList10 *)(uintptr_t)cl,
         res_ptr(tres), &tc, &trs, res_ptr(buf), boff, (D3D12_TILE_COPY_FLAGS)fl);
      return;
   }
   /* Async CTRL_RING PSO creation, resource ops & releases */
   case D3D12_OP_CREATE_GFX_PSO_ASYNC:
   case D3D12_OP_CREATE_COMP_PSO_ASYNC:
   case D3D12_OP_CREATE_PSO_STREAM_ASYNC: {
      pso_async_enqueue(op, pay, plen);
      return;
   }
   case D3D12_OP_CREATE_PLACED_RES_ASYNC: {
      if (plen < sizeof(struct d3d12_w_create_placed_async_req) + sizeof(D3D12_RESOURCE_DESC1)) return;
      const struct d3d12_w_create_placed_async_req *arq = (const struct d3d12_w_create_placed_async_req *)pay;
      const struct d3d12_w_create_placed_res_req *rq = &arq->base;
      if (!(arq->async_handle & D3D12_ASYNC_RES_FLAG)) return;
      uint32_t slot = (uint32_t)(arq->async_handle & D3D12_ASYNC_RES_MASK);
      D3D12_RESOURCE_DESC1 rd1;
      memcpy(&rd1, pay + sizeof(*arq), sizeof(rd1));
      const DXGI_FORMAT *cf = (rq->num_castable_fmts &&
         sizeof(*arq) + sizeof(rd1) + (size_t)rq->num_castable_fmts * 4U <= plen)
         ? (const DXGI_FORMAT *)(pay + sizeof(*arq) + sizeof(rd1)) : NULL;
      D3D12_CLEAR_VALUE cv;
      memset(&cv, 0, sizeof(cv));
      if (rq->has_clear) {
         cv.Format = (DXGI_FORMAT)rq->clear_format;
         memcpy(cv.Color, rq->clear_color, 16);
         if (rq->has_clear == 2U) { cv.DepthStencil.Depth = rq->clear_color[0]; cv.DepthStencil.Stencil = rq->clear_stencil; }
      }
      ID3D12Device14 *dev = (ID3D12Device14 *)(uintptr_t)rq->dev_handle;
      ID3D12Heap *heap = (ID3D12Heap *)(uintptr_t)rq->heap_handle;
      ID3D12Resource *res = NULL;
      HRESULT hr;
      if (rq->api_ver >= 2U) {
         hr = ID3D12Device14_CreatePlacedResource2(dev, heap, rq->heap_offset, &rd1,
            (D3D12_BARRIER_LAYOUT)rq->initial_state, rq->has_clear ? &cv : NULL,
            cf ? rq->num_castable_fmts : 0, cf, &IID_ID3D12Resource, (void **)&res);
      } else if (rq->api_ver == 1U) {
         hr = ID3D12Device14_CreatePlacedResource1(dev, heap, rq->heap_offset, &rd1,
            (D3D12_RESOURCE_STATES)rq->initial_state, rq->has_clear ? &cv : NULL,
            &IID_ID3D12Resource, (void **)&res);
      } else {
         D3D12_RESOURCE_DESC rd0;
         memcpy(&rd0, &rd1, sizeof(rd0));
         hr = ID3D12Device14_CreatePlacedResource(dev, heap, rq->heap_offset, &rd0,
            (D3D12_RESOURCE_STATES)rq->initial_state, rq->has_clear ? &cv : NULL,
            &IID_ID3D12Resource, (void **)&res);
      }
      if (FAILED(hr) || !res) {
         fprintf(stderr, "[d3d12-vkd] ERR: CREATE_PLACED_RES_ASYNC slot=%u hr=0x%08x\n", slot, (unsigned)hr);
      } else if (rd1.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
         D3D12_HEAP_DESC hd = ID3D12Heap_GetDesc(heap);
         if (hd.Properties.Type == D3D12_HEAP_TYPE_UPLOAD) {
            void *mp = NULL;
            if (SUCCEEDED(ID3D12Resource_Map(res, 0, NULL, &mp)) && mp) {
               uint64_t va = ID3D12Resource_GetGPUVirtualAddress(res);
               if (va) up_track_add(rq->dev_handle, (uint64_t)(uintptr_t)res, va, rd1.Width, mp);
            }
         }
      }
      ID3D12Resource *prev = __atomic_exchange_n(&g_async_res[slot], res, __ATOMIC_ACQ_REL);
      if (prev) {
         up_track_del((uint64_t)(uintptr_t)prev);
         IUnknown_Release((IUnknown *)prev);
      }
      return;
   }
   case D3D12_OP_CREATE_COMMITTED_RES_ASYNC: {
      if (plen < sizeof(struct d3d12_w_create_committed_async_req) + sizeof(D3D12_RESOURCE_DESC1)) return;
      const struct d3d12_w_create_committed_async_req *arq = (const struct d3d12_w_create_committed_async_req *)pay;
      const struct d3d12_w_create_committed_ex_req *rq = &arq->base;
      if (!(arq->async_handle & D3D12_ASYNC_RES_FLAG)) return;
      uint32_t slot = (uint32_t)(arq->async_handle & D3D12_ASYNC_RES_MASK);
      D3D12_HEAP_PROPERTIES hp = {
         (D3D12_HEAP_TYPE)rq->heap_type, (D3D12_CPU_PAGE_PROPERTY)rq->cpu_page_prop,
         (D3D12_MEMORY_POOL)rq->mem_pool_pref, rq->creation_node_mask, rq->visible_node_mask
      };
      D3D12_RESOURCE_DESC1 rd1;
      memcpy(&rd1, pay + sizeof(*arq), sizeof(rd1));
      const DXGI_FORMAT *cf = (rq->num_castable_fmts &&
         sizeof(*arq) + sizeof(rd1) + (size_t)rq->num_castable_fmts * 4U <= plen)
         ? (const DXGI_FORMAT *)(pay + sizeof(*arq) + sizeof(rd1)) : NULL;
      D3D12_CLEAR_VALUE cv;
      memset(&cv, 0, sizeof(cv));
      if (rq->has_clear) {
         cv.Format = (DXGI_FORMAT)rq->clear_format;
         memcpy(cv.Color, rq->clear_color, 16);
         if (rq->has_clear == 2U) { cv.DepthStencil.Depth = rq->clear_color[0]; cv.DepthStencil.Stencil = rq->clear_stencil; }
      }
      ID3D12Device14 *dev = (ID3D12Device14 *)(uintptr_t)rq->dev_handle;
      ID3D12Resource *res = NULL;
      HRESULT hr;
      if (rq->api_ver >= 3U) {
         hr = ID3D12Device14_CreateCommittedResource3(dev, &hp, (D3D12_HEAP_FLAGS)rq->heap_flags, &rd1,
            (D3D12_BARRIER_LAYOUT)rq->initial_state, rq->has_clear ? &cv : NULL, NULL,
            cf ? rq->num_castable_fmts : 0, cf, &IID_ID3D12Resource, (void **)&res);
      } else if (rq->api_ver == 2U) {
         hr = ID3D12Device14_CreateCommittedResource2(dev, &hp, (D3D12_HEAP_FLAGS)rq->heap_flags, &rd1,
            (D3D12_RESOURCE_STATES)rq->initial_state, rq->has_clear ? &cv : NULL, NULL,
            &IID_ID3D12Resource, (void **)&res);
      } else {
         D3D12_RESOURCE_DESC rd0;
         memcpy(&rd0, &rd1, sizeof(rd0));
         hr = ID3D12Device14_CreateCommittedResource(dev, &hp, (D3D12_HEAP_FLAGS)rq->heap_flags, &rd0,
            (D3D12_RESOURCE_STATES)rq->initial_state, rq->has_clear ? &cv : NULL,
            &IID_ID3D12Resource, (void **)&res);
      }
      if (FAILED(hr) || !res) {
         fprintf(stderr, "[d3d12-vkd] ERR: CREATE_COMMITTED_RES_ASYNC slot=%u hr=0x%08x\n", slot, (unsigned)hr);
      }
      ID3D12Resource *prev = __atomic_exchange_n(&g_async_res[slot], res, __ATOMIC_ACQ_REL);
      if (prev) {
         up_track_del((uint64_t)(uintptr_t)prev);
         IUnknown_Release((IUnknown *)prev);
      }
      return;
   }
   case D3D12_OP_CREATE_RTV: {
      if (plen < sizeof(struct d3d12_w_create_rtv_req)) return;
      const struct d3d12_w_create_rtv_req *a = (const struct d3d12_w_create_rtv_req *)pay;
      D3D12_CPU_DESCRIPTOR_HANDLE h = { .ptr = a->cpu_dest };
      D3D12_RENDER_TARGET_VIEW_DESC d;
      if (a->has_desc) memcpy(&d, a->desc_bytes, sizeof(d));
      ID3D12Device10_CreateRenderTargetView((ID3D12Device10 *)(uintptr_t)a->dev_handle,
                                            res_ptr(a->res_handle),
                                            a->has_desc ? &d : NULL, h);
      return;
   }
   case D3D12_OP_CREATE_DSV: {
      if (plen < sizeof(struct d3d12_w_create_dsv_req)) return;
      const struct d3d12_w_create_dsv_req *a = (const struct d3d12_w_create_dsv_req *)pay;
      D3D12_CPU_DESCRIPTOR_HANDLE h = { .ptr = a->cpu_dest };
      D3D12_DEPTH_STENCIL_VIEW_DESC d;
      if (a->has_desc) memcpy(&d, a->desc_bytes, sizeof(d));
      ID3D12Device10_CreateDepthStencilView((ID3D12Device10 *)(uintptr_t)a->dev_handle,
                                            res_ptr(a->res_handle),
                                            a->has_desc ? &d : NULL, h);
      return;
   }
   case D3D12_OP_CREATE_SRV: {
      if (plen < sizeof(struct d3d12_w_create_srv_req)) return;
      const struct d3d12_w_create_srv_req *a = (const struct d3d12_w_create_srv_req *)pay;
      dh_flush_pending_if_overwriting(a->cpu_dest, g_dh_inc[0]);
      ID3D12Resource *real_res = res_ptr(a->res_handle);
      D3D12_SHADER_RESOURCE_VIEW_DESC d;
      if (a->has_desc) memcpy(&d, a->desc_bytes, sizeof(d));
      if (__builtin_expect(d3d12_prof_enabled(), 0) && real_res) {
         __atomic_fetch_add(&g_gart_csrv_total, 1, __ATOMIC_RELAXED);
         uint64_t tr_off = 0, tr_sz = 256ULL;
         if (a->has_desc) sh_srv_buffer_byte_range(&d, D3D12_SH_MAX_BYTES, &tr_off, &tr_sz);
         if (up_track_hit_res((uint64_t)(uintptr_t)real_res, false, tr_off, tr_sz))
            __atomic_fetch_add(&g_gart_csrv, 1, __ATOMIC_RELAXED);
      }
      ID3D12Resource *srv_res = (a->has_desc && real_res) ? sh_rewrite_csrv_res(real_res, &d) : real_res;
      D3D12_CPU_DESCRIPTOR_HANDLE h = { .ptr = a->cpu_dest };
      ID3D12Device10_CreateShaderResourceView((ID3D12Device10 *)(uintptr_t)a->dev_handle,
                                              srv_res,
                                              a->has_desc ? &d : NULL, h);
      dh_mark_dirty(a->cpu_dest, g_dh_inc[0]);
      return;
   }
   case D3D12_OP_CREATE_SRV_BATCH: {
      if (plen < sizeof(struct d3d12_w_create_srv_batch)) return;
      const struct d3d12_w_create_srv_batch *b = (const struct d3d12_w_create_srv_batch *)pay;
      if (b->count == 0 || b->count > D3D12_DESC_BATCH_MAX) return;
      if (sizeof(*b) + (size_t)b->count * sizeof(struct d3d12_w_create_srv_item) > plen) return;
      const struct d3d12_w_create_srv_item *it = (const struct d3d12_w_create_srv_item *)(pay + sizeof(*b));
      if (__builtin_expect(__atomic_load_n(&g_q_pend_total, __ATOMIC_ACQUIRE) != 0U, 0)) {
         for (uint32_t i = 0; i < b->count; i++) {
            if (dh_range_overlaps_dirty(it[i].cpu_dest, g_dh_inc[0]) ||
                (it[i].copy_dst && dh_range_overlaps_dirty(it[i].copy_dst, g_dh_inc[0]))) {
               d3d12_vkd_flush_pending_queues();
               break;
            }
         }
      }
      ID3D12Device10 *dev = (ID3D12Device10 *)(uintptr_t)b->dev_handle;
      uint64_t inc = (uint64_t)g_dh_inc[0];
      uint64_t run_s = 0, run_e = 0;
      uint64_t crun_s = 0, crun_e = 0;
      bool prof = __builtin_expect(d3d12_prof_enabled(), 0);
      for (uint32_t i = 0; i < b->count; i++) {
         ID3D12Resource *real_res = res_ptr(it[i].res_handle);
         D3D12_SHADER_RESOURCE_VIEW_DESC d;
         if (it[i].has_desc) memcpy(&d, it[i].desc_bytes, sizeof(d));
         if (prof && real_res) {
            __atomic_fetch_add(&g_gart_csrv_total, 1, __ATOMIC_RELAXED);
            uint64_t tr_off = 0, tr_sz = 256ULL;
            if (it[i].has_desc) sh_srv_buffer_byte_range(&d, D3D12_SH_MAX_BYTES, &tr_off, &tr_sz);
            if (up_track_hit_res((uint64_t)(uintptr_t)real_res, false, tr_off, tr_sz))
               __atomic_fetch_add(&g_gart_csrv, 1, __ATOMIC_RELAXED);
         }
         ID3D12Resource *srv_res = (it[i].has_desc && real_res) ? sh_rewrite_csrv_res(real_res, &d) : real_res;
         D3D12_CPU_DESCRIPTOR_HANDLE h = { .ptr = it[i].cpu_dest };
         ID3D12Device10_CreateShaderResourceView(dev, srv_res, it[i].has_desc ? &d : NULL, h);
         if (it[i].cpu_dest) {
            if (run_e && it[i].cpu_dest == run_e) {
               run_e += inc;
            } else {
               if (run_e > run_s) dh_mark_dirty(run_s, run_e - run_s);
               run_s = it[i].cpu_dest;
               run_e = run_s + inc;
            }
         }
         if (it[i].copy_dst) {
            D3D12_CPU_DESCRIPTOR_HANDLE cd = { .ptr = it[i].copy_dst };
            ID3D12Device14_CopyDescriptorsSimple((ID3D12Device14 *)dev, 1U, cd, h,
                                                 D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            if (crun_e && it[i].copy_dst == crun_e) {
               crun_e += inc;
            } else {
               if (crun_e > crun_s) dh_mark_dirty(crun_s, crun_e - crun_s);
               crun_s = it[i].copy_dst;
               crun_e = crun_s + inc;
            }
         }
      }
      if (run_e > run_s) dh_mark_dirty(run_s, run_e - run_s);
      if (crun_e > crun_s) dh_mark_dirty(crun_s, crun_e - crun_s);
      return;
   }
   case D3D12_OP_DESC_STREAM: {
      if (plen < sizeof(struct d3d12_w_desc_stream_hdr)) return;
      const struct d3d12_w_desc_stream_hdr *sh = (const struct d3d12_w_desc_stream_hdr *)pay;
      if (sh->count == 0 || sh->count > D3D12_DESC_STREAM_MAX_OPS) return;
      bool check_pend = ((sh->heap_mask == 0U || (sh->heap_mask & 3U) != 0U) &&
                         __atomic_load_n(&g_q_pend_total, __ATOMIC_ACQUIRE) != 0U);
      ID3D12Device10 *dev = (ID3D12Device10 *)(uintptr_t)sh->dev_handle;
      ID3D12Device14 *dev14 = (ID3D12Device14 *)(uintptr_t)sh->dev_handle;
      const uint8_t *cur = pay + sizeof(*sh);
      const uint8_t *end = pay + plen;
      uint64_t inc0 = (uint64_t)g_dh_inc[0];
      uint64_t run0_s = 0, run0_e = 0;
      uint64_t crun0_s = 0, crun0_e = 0;
      uint64_t run1_s = 0, run1_e = 0;
      bool prof = __builtin_expect(d3d12_prof_enabled(), 0);

      #define MARK_H0(addr, len_b) do { \
         uint64_t _a = (addr), _l = (len_b); \
         if (_a && _l) { \
            if (run0_e && _a == run0_e) run0_e += _l; \
            else { if (run0_e > run0_s) dh_mark_dirty(run0_s, run0_e - run0_s); run0_s = _a; run0_e = _a + _l; } \
         } \
      } while (0)
      #define MARK_CH0(addr, len_b) do { \
         uint64_t _a = (addr), _l = (len_b); \
         if (_a && _l) { \
            if (crun0_e && _a == crun0_e) crun0_e += _l; \
            else { if (crun0_e > crun0_s) dh_mark_dirty(crun0_s, crun0_e - crun0_s); crun0_s = _a; crun0_e = _a + _l; } \
         } \
      } while (0)

      for (uint32_t i = 0; i < sh->count && cur < end; i++) {
         uint8_t kind = cur[0];
         if (kind == D3D12_DESC_SUB_CBV) {
            if ((size_t)(end - cur) < sizeof(struct d3d12_w_desc_sub_cbv)) break;
            const struct d3d12_w_desc_sub_cbv *c = (const struct d3d12_w_desc_sub_cbv *)cur;
            cur += sizeof(*c);
            uint64_t loc = c->buf_location;
            if (c->has_desc && loc) {
               if (prof) {
                  __atomic_fetch_add(&g_gart_ccbv_total, 1, __ATOMIC_RELAXED);
                  if (up_track_hit_va(loc, c->size_in_bytes))
                     __atomic_fetch_add(&g_gart_ccbv, 1, __ATOMIC_RELAXED);
               }
               loc = sh_rewrite_ccbv(loc, c->size_in_bytes);
            }
            if (__builtin_expect(check_pend, 0) &&
                (dh_range_overlaps_dirty(c->cpu_dest, inc0) ||
                 (c->copy_dst && dh_range_overlaps_dirty(c->copy_dst, inc0)))) {
               d3d12_vkd_flush_pending_queues();
               check_pend = false;
            }
            D3D12_CPU_DESCRIPTOR_HANDLE h = { .ptr = c->cpu_dest };
            D3D12_CONSTANT_BUFFER_VIEW_DESC d = { loc, c->size_in_bytes };
            ID3D12Device10_CreateConstantBufferView(dev, c->has_desc ? &d : NULL, h);
            MARK_H0(c->cpu_dest, inc0);
            if (c->copy_dst) {
               D3D12_CPU_DESCRIPTOR_HANDLE cd = { .ptr = c->copy_dst };
               ID3D12Device14_CopyDescriptorsSimple(dev14, 1U, cd, h, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
               MARK_CH0(c->copy_dst, inc0);
            }
         } else if (kind == D3D12_DESC_SUB_SRV) {
            if ((size_t)(end - cur) < sizeof(struct d3d12_w_desc_sub_srv)) break;
            const struct d3d12_w_desc_sub_srv *s = (const struct d3d12_w_desc_sub_srv *)cur;
            cur += sizeof(*s);
            D3D12_SHADER_RESOURCE_VIEW_DESC d;
            if (s->has_desc) {
               if ((size_t)(end - cur) < 48U) break;
               memcpy(&d, cur, sizeof(d));
               cur += 48U;
            }
            ID3D12Resource *real_res = res_ptr(s->res_handle);
            if (prof && real_res) {
               __atomic_fetch_add(&g_gart_csrv_total, 1, __ATOMIC_RELAXED);
               uint64_t tr_off = 0, tr_sz = 256ULL;
               if (s->has_desc) sh_srv_buffer_byte_range(&d, D3D12_SH_MAX_BYTES, &tr_off, &tr_sz);
               if (up_track_hit_res((uint64_t)(uintptr_t)real_res, false, tr_off, tr_sz))
                  __atomic_fetch_add(&g_gart_csrv, 1, __ATOMIC_RELAXED);
            }
            if (__builtin_expect(check_pend, 0) &&
                (dh_range_overlaps_dirty(s->cpu_dest, inc0) ||
                 (s->copy_dst && dh_range_overlaps_dirty(s->copy_dst, inc0)))) {
               d3d12_vkd_flush_pending_queues();
               check_pend = false;
            }
            ID3D12Resource *srv_res = (s->has_desc && real_res) ? sh_rewrite_csrv_res(real_res, &d) : real_res;
            D3D12_CPU_DESCRIPTOR_HANDLE h = { .ptr = s->cpu_dest };
            ID3D12Device10_CreateShaderResourceView(dev, srv_res, s->has_desc ? &d : NULL, h);
            MARK_H0(s->cpu_dest, inc0);
            if (s->copy_dst) {
               D3D12_CPU_DESCRIPTOR_HANDLE cd = { .ptr = s->copy_dst };
               ID3D12Device14_CopyDescriptorsSimple(dev14, 1U, cd, h, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
               MARK_CH0(s->copy_dst, inc0);
            }
         } else if (kind == D3D12_DESC_SUB_UAV) {
            if ((size_t)(end - cur) < sizeof(struct d3d12_w_desc_sub_uav)) break;
            const struct d3d12_w_desc_sub_uav *u = (const struct d3d12_w_desc_sub_uav *)cur;
            cur += sizeof(*u);
            D3D12_UNORDERED_ACCESS_VIEW_DESC d;
            if (u->has_desc) {
               if ((size_t)(end - cur) < 48U) break;
               memcpy(&d, cur, sizeof(d));
               cur += 48U;
            }
            if (__builtin_expect(check_pend, 0) &&
                (dh_range_overlaps_dirty(u->cpu_dest, inc0) ||
                 (u->copy_dst && dh_range_overlaps_dirty(u->copy_dst, inc0)))) {
               d3d12_vkd_flush_pending_queues();
               check_pend = false;
            }
            D3D12_CPU_DESCRIPTOR_HANDLE h = { .ptr = u->cpu_dest };
            ID3D12Device10_CreateUnorderedAccessView(dev, res_ptr(u->res_handle), res_ptr(u->counter_handle),
                                                     u->has_desc ? &d : NULL, h);
            MARK_H0(u->cpu_dest, inc0);
            if (u->copy_dst) {
               D3D12_CPU_DESCRIPTOR_HANDLE cd = { .ptr = u->copy_dst };
               ID3D12Device14_CopyDescriptorsSimple(dev14, 1U, cd, h, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
               MARK_CH0(u->copy_dst, inc0);
            }
         } else if (kind == D3D12_DESC_SUB_COPY_SPAN) {
            if ((size_t)(end - cur) < sizeof(struct d3d12_w_desc_sub_copy_span)) break;
            const struct d3d12_w_desc_sub_copy_span *sp = (const struct d3d12_w_desc_sub_copy_span *)cur;
            cur += sizeof(*sp);
            if (__builtin_expect(check_pend, 0) && sp->heap_type < 2U && sp->num_descs &&
                dh_range_overlaps_dirty(sp->dst_start, (uint64_t)sp->num_descs * (uint64_t)g_dh_inc[sp->heap_type])) {
               d3d12_vkd_flush_pending_queues();
               check_pend = false;
            }
            D3D12_CPU_DESCRIPTOR_HANDLE dst = { .ptr = sp->dst_start };
            D3D12_CPU_DESCRIPTOR_HANDLE src = { .ptr = sp->src_start };
            ID3D12Device14_CopyDescriptorsSimple(dev14, sp->num_descs, dst, src,
                                                 (D3D12_DESCRIPTOR_HEAP_TYPE)sp->heap_type);
            if (sp->heap_type == 0U && sp->num_descs) {
               MARK_CH0(sp->dst_start, (uint64_t)sp->num_descs * inc0);
            } else if (sp->heap_type == 1U && sp->num_descs) {
               uint64_t len1 = (uint64_t)sp->num_descs * (uint64_t)g_dh_inc[1];
               if (run1_e && sp->dst_start == run1_e) run1_e += len1;
               else {
                  if (run1_e > run1_s) dh_mark_dirty(run1_s, run1_e - run1_s);
                  run1_s = sp->dst_start; run1_e = sp->dst_start + len1;
               }
            }
         } else {
            break;
         }
      }
      #undef MARK_H0
      #undef MARK_CH0
      if (run0_e > run0_s) dh_mark_dirty(run0_s, run0_e - run0_s);
      if (crun0_e > crun0_s) dh_mark_dirty(crun0_s, crun0_e - crun0_s);
      if (run1_e > run1_s) dh_mark_dirty(run1_s, run1_e - run1_s);
      return;
   }
   case D3D12_OP_CREATE_UAV: {
      if (plen < sizeof(struct d3d12_w_create_uav_req)) return;
      const struct d3d12_w_create_uav_req *a = (const struct d3d12_w_create_uav_req *)pay;
      dh_flush_pending_if_overwriting(a->cpu_dest, g_dh_inc[0]);
      D3D12_CPU_DESCRIPTOR_HANDLE h = { .ptr = a->cpu_dest };
      D3D12_UNORDERED_ACCESS_VIEW_DESC d;
      if (a->has_desc) memcpy(&d, a->desc_bytes, sizeof(d));
      ID3D12Device10_CreateUnorderedAccessView((ID3D12Device10 *)(uintptr_t)a->dev_handle,
                                               res_ptr(a->res_handle),
                                               res_ptr(a->counter_handle),
                                               a->has_desc ? &d : NULL, h);
      dh_mark_dirty(a->cpu_dest, g_dh_inc[0]);
      return;
   }
   case D3D12_OP_CREATE_CBV: {
      if (plen < sizeof(struct d3d12_w_create_cbv_req)) return;
      const struct d3d12_w_create_cbv_req *a = (const struct d3d12_w_create_cbv_req *)pay;
      dh_flush_pending_if_overwriting(a->cpu_dest, g_dh_inc[0]);
      uint64_t loc = a->buf_location;
      if (a->has_desc && loc) {
         if (__builtin_expect(d3d12_prof_enabled(), 0)) {
            __atomic_fetch_add(&g_gart_ccbv_total, 1, __ATOMIC_RELAXED);
            if (up_track_hit_va(loc, a->size_in_bytes))
               __atomic_fetch_add(&g_gart_ccbv, 1, __ATOMIC_RELAXED);
         }
         loc = sh_rewrite_ccbv(loc, a->size_in_bytes);
      }
      D3D12_CPU_DESCRIPTOR_HANDLE h = { .ptr = a->cpu_dest };
      D3D12_CONSTANT_BUFFER_VIEW_DESC d = { loc, a->size_in_bytes };
      ID3D12Device10_CreateConstantBufferView((ID3D12Device10 *)(uintptr_t)a->dev_handle,
                                              a->has_desc ? &d : NULL, h);
      dh_mark_dirty(a->cpu_dest, g_dh_inc[0]);
      return;
   }
   case D3D12_OP_CREATE_SAMPLER: {
      if (plen < sizeof(struct d3d12_w_create_sampler_req)) return;
      const struct d3d12_w_create_sampler_req *a = (const struct d3d12_w_create_sampler_req *)pay;
      dh_flush_pending_if_overwriting(a->cpu_dest, g_dh_inc[1]);
      D3D12_CPU_DESCRIPTOR_HANDLE h = { .ptr = a->cpu_dest };
      D3D12_SAMPLER_DESC d;
      memcpy(&d, a->desc_bytes, sizeof(d));
      ID3D12Device14_CreateSampler((ID3D12Device14 *)(uintptr_t)a->dev_handle, &d, h);
      dh_mark_dirty(a->cpu_dest, g_dh_inc[1]);
      return;
   }
   case D3D12_OP_CREATE_SAMPLER2: {
      if (plen < sizeof(struct d3d12_w_create_sampler) + sizeof(D3D12_SAMPLER_DESC2)) return;
      const struct d3d12_w_create_sampler *a = (const struct d3d12_w_create_sampler *)pay;
      dh_flush_pending_if_overwriting(a->cpu_desc, g_dh_inc[1]);
      D3D12_CPU_DESCRIPTOR_HANDLE h = { .ptr = a->cpu_desc };
      D3D12_SAMPLER_DESC2 d;
      memcpy(&d, pay + sizeof(*a), sizeof(d));
      ID3D12Device14_CreateSampler2((ID3D12Device14 *)(uintptr_t)a->dev_handle, &d, h);
      dh_mark_dirty(a->cpu_desc, g_dh_inc[1]);
      return;
   }
   case D3D12_OP_COPY_DESC_SIMPLE: {
      if (plen < sizeof(struct d3d12_w_copy_desc_simple)) return;
      const struct d3d12_w_copy_desc_simple *a = (const struct d3d12_w_copy_desc_simple *)pay;
      if (a->heap_type < 2U && a->num_descs)
         dh_flush_pending_if_overwriting(a->dst_start, (uint64_t)a->num_descs * (uint64_t)g_dh_inc[a->heap_type]);
      D3D12_CPU_DESCRIPTOR_HANDLE dst = { .ptr = a->dst_start };
      D3D12_CPU_DESCRIPTOR_HANDLE src = { .ptr = a->src_start };
      ID3D12Device14_CopyDescriptorsSimple((ID3D12Device14 *)(uintptr_t)a->dev_handle,
         a->num_descs, dst, src, (D3D12_DESCRIPTOR_HEAP_TYPE)a->heap_type);
      if (a->heap_type < 2U && a->num_descs)
         dh_mark_dirty(a->dst_start, (uint64_t)a->num_descs * (uint64_t)g_dh_inc[a->heap_type]);
      return;
   }
   case D3D12_OP_COPY_DESC_BATCH: {
      if (plen < sizeof(struct d3d12_w_copy_desc_batch)) return;
      const struct d3d12_w_copy_desc_batch *b = (const struct d3d12_w_copy_desc_batch *)pay;
      if (b->num_spans == 0 || b->num_spans > D3D12_DESC_BATCH_MAX) return;
      if (sizeof(*b) + (size_t)b->num_spans * sizeof(struct d3d12_w_copy_desc_span) > plen) return;
      if (b->heap_type < 2U && b->total_descs)
         dh_flush_pending_if_overwriting(b->dst_start, (uint64_t)b->total_descs * (uint64_t)g_dh_inc[b->heap_type]);
      const struct d3d12_w_copy_desc_span *sp = (const struct d3d12_w_copy_desc_span *)(pay + sizeof(*b));
      D3D12_CPU_DESCRIPTOR_HANDLE dst_range = { .ptr = b->dst_start };
      UINT dst_sz = b->total_descs;
      D3D12_CPU_DESCRIPTOR_HANDLE srcs[D3D12_DESC_BATCH_MAX];
      UINT src_szs[D3D12_DESC_BATCH_MAX];
      for (uint32_t i = 0; i < b->num_spans; i++) {
         srcs[i].ptr = sp[i].src_start;
         src_szs[i] = sp[i].num_descs;
      }
      ID3D12Device14_CopyDescriptors((ID3D12Device14 *)(uintptr_t)b->dev_handle,
         1U, &dst_range, &dst_sz, b->num_spans, srcs, src_szs,
         (D3D12_DESCRIPTOR_HEAP_TYPE)b->heap_type);
      if (b->heap_type < 2U && b->total_descs)
         dh_mark_dirty(b->dst_start, (uint64_t)b->total_descs * (uint64_t)g_dh_inc[b->heap_type]);
      return;
   }
   case D3D12_OP_COPY_DESC_MULTI: {
      if (plen < sizeof(struct d3d12_w_copy_desc_multi)) return;
      const struct d3d12_w_copy_desc_multi *m = (const struct d3d12_w_copy_desc_multi *)pay;
      if (m->count == 0 || m->count > D3D12_COPY_MULTI_MAX) return;
      if (sizeof(*m) + (size_t)m->count * sizeof(struct d3d12_w_copy_multi_item) > plen) return;
      const struct d3d12_w_copy_multi_item *it = (const struct d3d12_w_copy_multi_item *)(pay + sizeof(*m));
      if (m->heap_type < 2U && __builtin_expect(__atomic_load_n(&g_q_pend_total, __ATOMIC_ACQUIRE) != 0U, 0)) {
         uint64_t inc = (uint64_t)g_dh_inc[m->heap_type];
         for (uint32_t i = 0; i < m->count; i++) {
            if (it[i].num_descs && dh_range_overlaps_dirty(it[i].dst_start, (uint64_t)it[i].num_descs * inc)) {
               d3d12_vkd_flush_pending_queues();
               break;
            }
         }
      }
      D3D12_CPU_DESCRIPTOR_HANDLE dsts[D3D12_COPY_MULTI_MAX];
      D3D12_CPU_DESCRIPTOR_HANDLE srcs[D3D12_COPY_MULTI_MAX];
      UINT szs[D3D12_COPY_MULTI_MAX];
      for (uint32_t i = 0; i < m->count; i++) {
         dsts[i].ptr = it[i].dst_start;
         srcs[i].ptr = it[i].src_start;
         szs[i] = it[i].num_descs;
      }
      ID3D12Device14_CopyDescriptors((ID3D12Device14 *)(uintptr_t)m->dev_handle,
         m->count, dsts, szs, m->count, srcs, szs,
         (D3D12_DESCRIPTOR_HEAP_TYPE)m->heap_type);
      if (m->heap_type < 2U) {
         uint64_t inc = (uint64_t)g_dh_inc[m->heap_type];
         uint64_t run_s = 0, run_e = 0;
         for (uint32_t i = 0; i < m->count; i++) {
            if (!it[i].num_descs || !it[i].dst_start) continue;
            uint64_t s0 = it[i].dst_start;
            uint64_t s1 = s0 + (uint64_t)it[i].num_descs * inc;
            if (run_e && s0 == run_e) {
               run_e = s1;
            } else {
               if (run_e > run_s) dh_mark_dirty(run_s, run_e - run_s);
               run_s = s0;
               run_e = s1;
            }
         }
         if (run_e > run_s) dh_mark_dirty(run_s, run_e - run_s);
      }
      return;
   }
   case D3D12_OP_CREATE_CBV_BATCH: {
      if (plen < sizeof(struct d3d12_w_create_cbv_batch)) return;
      const struct d3d12_w_create_cbv_batch *b = (const struct d3d12_w_create_cbv_batch *)pay;
      if (b->count == 0 || b->count > D3D12_DESC_BATCH_MAX) return;
      if (sizeof(*b) + (size_t)b->count * sizeof(struct d3d12_w_create_cbv_item) > plen) return;
      const struct d3d12_w_create_cbv_item *it = (const struct d3d12_w_create_cbv_item *)(pay + sizeof(*b));
      if (__builtin_expect(__atomic_load_n(&g_q_pend_total, __ATOMIC_ACQUIRE) != 0U, 0)) {
         for (uint32_t i = 0; i < b->count; i++) {
            if (dh_range_overlaps_dirty(it[i].cpu_dest, g_dh_inc[0]) ||
                (it[i].copy_dst && dh_range_overlaps_dirty(it[i].copy_dst, g_dh_inc[0]))) {
               d3d12_vkd_flush_pending_queues();
               break;
            }
         }
      }
      ID3D12Device10 *dev = (ID3D12Device10 *)(uintptr_t)b->dev_handle;
      uint64_t inc = (uint64_t)g_dh_inc[0];
      uint64_t run_s = 0, run_e = 0;
      uint64_t crun_s = 0, crun_e = 0;
      bool prof = __builtin_expect(d3d12_prof_enabled(), 0);
      for (uint32_t i = 0; i < b->count; i++) {
         uint64_t loc = it[i].buf_location;
         if (it[i].has_desc && loc) {
            if (prof) {
               __atomic_fetch_add(&g_gart_ccbv_total, 1, __ATOMIC_RELAXED);
               if (up_track_hit_va(loc, it[i].size_in_bytes))
                  __atomic_fetch_add(&g_gart_ccbv, 1, __ATOMIC_RELAXED);
            }
            loc = sh_rewrite_ccbv(loc, it[i].size_in_bytes);
         }
         D3D12_CPU_DESCRIPTOR_HANDLE h = { .ptr = it[i].cpu_dest };
         D3D12_CONSTANT_BUFFER_VIEW_DESC d = { loc, it[i].size_in_bytes };
         ID3D12Device10_CreateConstantBufferView(dev, it[i].has_desc ? &d : NULL, h);
         if (it[i].cpu_dest) {
            if (run_e && it[i].cpu_dest == run_e) {
               run_e += inc;
            } else {
               if (run_e > run_s) dh_mark_dirty(run_s, run_e - run_s);
               run_s = it[i].cpu_dest;
               run_e = run_s + inc;
            }
         }
         if (it[i].copy_dst) {
            D3D12_CPU_DESCRIPTOR_HANDLE cd = { .ptr = it[i].copy_dst };
            ID3D12Device14_CopyDescriptorsSimple((ID3D12Device14 *)dev, 1U, cd, h,
                                                 D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            if (crun_e && it[i].copy_dst == crun_e) {
               crun_e += inc;
            } else {
               if (crun_e > crun_s) dh_mark_dirty(crun_s, crun_e - crun_s);
               crun_s = it[i].copy_dst;
               crun_e = crun_s + inc;
            }
         }
      }
      if (run_e > run_s) dh_mark_dirty(run_s, run_e - run_s);
      if (crun_e > crun_s) dh_mark_dirty(crun_s, crun_e - crun_s);
      return;
   }
   case D3D12_OP_COPY_DESCRIPTORS: {
      if (plen < sizeof(struct d3d12_w_copy_descs)) return;
      const struct d3d12_w_copy_descs *a = (const struct d3d12_w_copy_descs *)pay;
      size_t off = sizeof(*a);
      size_t ds_b = (size_t)a->num_dst * 8U;
      size_t dsz_b = a->has_dst_sizes ? (size_t)a->num_dst * 4U : 0;
      size_t ss_b = (size_t)a->num_src * 8U;
      size_t ssz_b = a->has_src_sizes ? (size_t)a->num_src * 4U : 0;
      if (off + ds_b + dsz_b + ss_b + ssz_b > plen) return;
      /* Copy into aligned buffers so odd num_dst with dst_sizes never misaligns srcs on ARM64! */
      D3D12_CPU_DESCRIPTOR_HANDLE dst_stk[64], src_stk[64];
      UINT dsz_stk[64], ssz_stk[64];
      D3D12_CPU_DESCRIPTOR_HANDLE *dsts = NULL, *srcs = NULL;
      UINT *dszs = NULL, *sszs = NULL;
      if (a->num_dst) {
         dsts = (a->num_dst <= 64U) ? dst_stk : malloc(ds_b);
         if (!dsts) return;
         memcpy(dsts, pay + off, ds_b);
         off += ds_b;
      }
      if (a->has_dst_sizes && a->num_dst) {
         dszs = (a->num_dst <= 64U) ? dsz_stk : malloc(dsz_b);
         if (!dszs) { if (dsts && dsts != dst_stk) free(dsts); return; }
         memcpy(dszs, pay + off, dsz_b);
         off += dsz_b;
      }
      if (a->num_src) {
         srcs = (a->num_src <= 64U) ? src_stk : malloc(ss_b);
         if (!srcs) {
            if (dsts && dsts != dst_stk) free(dsts);
            if (dszs && dszs != dsz_stk) free(dszs);
            return;
         }
         memcpy(srcs, pay + off, ss_b);
         off += ss_b;
      }
      if (a->has_src_sizes && a->num_src) {
         sszs = (a->num_src <= 64U) ? ssz_stk : malloc(ssz_b);
         if (!sszs) {
            if (dsts && dsts != dst_stk) free(dsts);
            if (dszs && dszs != dsz_stk) free(dszs);
            if (srcs && srcs != src_stk) free(srcs);
            return;
         }
         memcpy(sszs, pay + off, ssz_b);
      }
      if (a->heap_type < 2U && a->num_dst && dsts &&
          __builtin_expect(__atomic_load_n(&g_q_pend_total, __ATOMIC_ACQUIRE) != 0U, 0)) {
         uint64_t inc = (uint64_t)g_dh_inc[a->heap_type];
         for (uint32_t i = 0; i < a->num_dst; i++) {
            uint32_t cnt = dszs ? dszs[i] : 1U;
            if (cnt && dh_range_overlaps_dirty((uint64_t)dsts[i].ptr, (uint64_t)cnt * inc)) {
               d3d12_vkd_flush_pending_queues();
               break;
            }
         }
      }
      ID3D12Device14_CopyDescriptors((ID3D12Device14 *)(uintptr_t)a->dev_handle,
         a->num_dst, dsts, dszs, a->num_src, srcs, sszs, (D3D12_DESCRIPTOR_HEAP_TYPE)a->heap_type);
      if (a->heap_type < 2U && a->num_dst && dsts) {
         uint64_t inc = (uint64_t)g_dh_inc[a->heap_type];
         for (uint32_t i = 0; i < a->num_dst; i++) {
            uint32_t cnt = dszs ? dszs[i] : 1U;
            if (cnt) dh_mark_dirty((uint64_t)dsts[i].ptr, (uint64_t)cnt * inc);
         }
      }
      if (dsts && dsts != dst_stk) free(dsts);
      if (dszs && dszs != dsz_stk) free(dszs);
      if (srcs && srcs != src_stk) free(srcs);
      if (sszs && sszs != ssz_stk) free(sszs);
      return;
   }
   case D3D12_OP_RELEASE_OBJ: {
      if (plen < sizeof(struct d3d12_w_release_req)) return;
      const struct d3d12_w_release_req *a = (const struct d3d12_w_release_req *)pay;
      if (!a->obj_handle) return;
      d3d12_vkd_flush_pending_queues();
      if (a->obj_handle & D3D12_ASYNC_RES_FLAG) {
         uint32_t slot = (uint32_t)(a->obj_handle & D3D12_ASYNC_RES_MASK);
         ID3D12Resource *ar = __atomic_exchange_n(&g_async_res[slot], NULL, __ATOMIC_ACQ_REL);
         if (ar)
            rel_quar_release_or_defer((uint64_t)(uintptr_t)ar, 0U);
         return;
      }
      if (D3D12_IS_ASYNC_PSO(a->obj_handle)) {
         pso_async_release(a->obj_handle);
         return;
      }
#if D3D12_PROFILE_SLOW_SUBMIT
      prof_unregister_obj(a->obj_handle);
#endif
      rel_quar_release_or_defer(a->obj_handle, a->obj_kind);
      return;
   }
   case D3D12_OP_ALLOC_RESET: {
      if (plen < 8U) return;
      uint64_t ah; memcpy(&ah, pay, 8);
      d3d12_vkd_flush_pending_queues();
      if (ah) (void)alloc_reset_wait_ready((ID3D12CommandAllocator *)(uintptr_t)ah);
      return;
   }
   case D3D12_OP_QUEUE_EXEC: {
      if (plen < sizeof(struct d3d12_w_queue_exec_req)) return;
      const struct d3d12_w_queue_exec_req *rq = (const struct d3d12_w_queue_exec_req *)pay;
      if (sizeof(*rq) + (size_t)rq->count * 8U > plen) return;
      const uint64_t *hs = (const uint64_t *)(pay + sizeof(*rq));
      sh_queue_exec_coalesced(rq->queue_handle, rq->count, hs);
      return;
   }
   case D3D12_OP_QUEUE_SIGNAL: {
      if (plen < sizeof(struct d3d12_w_queue_fence_req)) return;
      const struct d3d12_w_queue_fence_req *rq = (const struct d3d12_w_queue_fence_req *)pay;
      sh_queue_signal_coalesced(rq->queue_handle, rq->fence_handle, rq->value);
      return;
   }
   case D3D12_OP_FENCE_SIGNAL: {
      if (plen < 16U) return;
      uint64_t fh, val; memcpy(&fh, pay, 8); memcpy(&val, pay + 8, 8);
      d3d12_vkd_flush_pending_queues();
      if (fh) {
         HRESULT hr = ID3D12Fence_Signal((ID3D12Fence *)(uintptr_t)fh, val);
         if (SUCCEEDED(hr)) nv_vkd_fence_slot_update((void *)(uintptr_t)fh, val);
      }
      return;
   }
   case D3D12_OP_QUEUE_WAIT: {
      if (plen < sizeof(struct d3d12_w_queue_fence_req)) return;
      const struct d3d12_w_queue_fence_req *rq = (const struct d3d12_w_queue_fence_req *)pay;
      sh_queue_wait_coalesced(rq->queue_handle, rq->fence_handle, rq->value);
      return;
   }
   case D3D12_OP_SC_PRESENT: {
      /* Zero-RPC async ring Present (strictly FIFO after all QueueExecs on slot 15!).
       * Host waits directly on sc->copy_fence via zero-IPC sem_pool for prev frame! */
      if (plen < sizeof(struct d3d12_w_sc_present_req)) return;
      d3d12_vkd_flush_pending_queues();
      const struct d3d12_w_sc_present_req *rq = (const struct d3d12_w_sc_present_req *)pay;
      struct d3d12_guest_sc *sc = (struct d3d12_guest_sc *)(uintptr_t)rq->sc_handle;
      if (!sc || rq->buf_idx >= sc->buffer_count) return;
      uint32_t idx = rq->buf_idx;
      uint64_t next_v = ++sc->copy_fence_val;
      ID3D12CommandList *cl_arr[1] = { (ID3D12CommandList *)sc->copy_cl[idx] };
      ID3D12CommandQueue *async_q = (sc->packed_mode != 0U && sc->pack_queue) ? sc->pack_queue : sc->copy_queue;
      if (async_q && sc->ready_fence) {
         uint64_t rv = ++sc->ready_fence_val;
         ID3D12CommandQueue_Signal(sc->queue, sc->ready_fence, rv);
         ID3D12CommandQueue_Wait(async_q, sc->ready_fence, rv);
         ID3D12CommandQueue_ExecuteCommandLists(async_q, 1, cl_arr);
         ID3D12CommandQueue_Signal(async_q, sc->copy_fence, next_v);
      } else {
         ID3D12CommandQueue_ExecuteCommandLists(sc->queue, 1, cl_arr);
         ID3D12CommandQueue_Signal(sc->queue, sc->copy_fence, next_v);
      }
      sc->slot_fence[idx] = next_v;
      sc->prev_idx = idx;
      __atomic_fetch_add(&g_d3d_pres_cnt, 1, __ATOMIC_RELAXED);
      nv_vkd_perf_sc_present(sc->width, sc->height);
      if (sc->width >= 640U && sc->height >= 360U)
         sh_on_present((uint64_t)(uintptr_t)sc->dev, (uint64_t)(uintptr_t)sc->queue);
      return;
   }
   default:
      fprintf(stderr, "[d3d12-vkd] WARN: unhandled ring op 0x%x (plen=%u)\n", op, plen);
      return;
   }
}

/* ============================================================================
 * Synchronous RPC Dispatch (direct-SHM channels 1..15)
 * ============================================================================ */
static uint8_t *alloc_resp(uint32_t sz, uint8_t **out_resp, uint32_t *out_rlen) {
   uint8_t *p = malloc(sz ? sz : 1);
   *out_resp = p;
   *out_rlen = p ? sz : 0;
   return p;
}

static int d3d12_vkd_dispatch_rpc_inner(uint64_t session_id, uint32_t op,
                                        uint8_t *body, uint32_t blen,
                                        uint8_t **out_resp, uint32_t *out_rlen,
                                        int64_t *out_hr)
{
   (void)session_id;
   *out_resp = NULL;
   *out_rlen = 0;
   *out_hr = (int64_t)S_OK;

   switch (op) {
   case D3D12_OP_CREATE_DEVICE: {
      if (blen < sizeof(struct d3d12_w_create_device_req)) return -EINVAL;
      const struct d3d12_w_create_device_req *rq = (const struct d3d12_w_create_device_req *)body;
      g_vk_gipa = nv_vkd_get_real_gipa();
      if (!g_vk_gipa) { *out_hr = (int64_t)E_FAIL; return 0; }
      static char g_d3d12_app_prog_name[256];
      if (blen > sizeof(struct d3d12_w_create_device_req)) {
         const char *raw_app = (const char *)(body + sizeof(struct d3d12_w_create_device_req));
         size_t max_l = blen - sizeof(struct d3d12_w_create_device_req);
         size_t lim = max_l < sizeof(g_d3d12_app_prog_name) ? max_l : (sizeof(g_d3d12_app_prog_name) - 1U);
         size_t al = strnlen(raw_app, lim);
         if (al > 0) {
            char tmp[256];
            memcpy(tmp, raw_app, al);
            tmp[al] = '\0';
            const char *s1 = strrchr(tmp, '/');
            const char *s2 = strrchr(tmp, '\\');
            const char *base = (s1 > s2) ? (s1 + 1) : (s2 ? (s2 + 1) : tmp);
            size_t bl = strlen(base);
            if (bl > 0 && bl < sizeof(g_d3d12_app_prog_name)) {
               memcpy(g_d3d12_app_prog_name, base, bl + 1U);
               program_invocation_name = g_d3d12_app_prog_name;
               program_invocation_short_name = g_d3d12_app_prog_name;
            }
         }
      }
      setenv("VKD3D_CONFIG",
             "no_gpu_upload_heap,no_staggered_submit,extra_rtas_sync,defer_resource_destruction,rtas_allow_blas_rebuild_sizes", 0);
      setenv("VKD3D_DEBUG", "err", 0);
      if (dh_shadow_enabled()) setenv("VKD3D_DH_VRAM_SHADOW", "1", 0);
      /* Store vkd3d-proton's pipeline cache under /tmp/nv_glcache/vkd3d_cache so
       * nv-vm-daemon persists BOTH NVIDIA GLCache and vkd3d SPIR-V cache in glcache.pack! */
      mkdir("/tmp/nv_glcache", 0755);
      mkdir("/tmp/nv_glcache/vkd3d_cache", 0755);
      setenv("VKD3D_SHADER_CACHE_PATH", "/tmp/nv_glcache/vkd3d_cache", 0);
      struct vkd3d_instance_create_info ici;
      memset(&ici, 0, sizeof(ici));
      ici.pfn_vkGetInstanceProcAddr = d3d_hook_vkGetInstanceProcAddr;
      struct vkd3d_device_create_info dci;
      memset(&dci, 0, sizeof(dci));
      dci.minimum_feature_level = rq->min_feature_level ? (D3D_FEATURE_LEVEL)rq->min_feature_level : D3D_FEATURE_LEVEL_12_0;
      dci.instance_create_info = &ici;
      if (blen >= sizeof(struct d3d12_w_create_device_req)) {
         dci.adapter_luid.LowPart = rq->adapter_luid_lo;
         dci.adapter_luid.HighPart = rq->adapter_luid_hi;
      }
      ID3D12Device14 *dev = NULL;
      HRESULT hr = vkd3d_create_device(&dci, &IID_ID3D12Device14, (void **)&dev);
      *out_hr = (int64_t)hr;
      fprintf(stderr, "[d3d12-vkd] vkd3d_create_device(app='%s', fl=0x%x, luid=0x%x:0x%x) -> hr=0x%08x dev=%p\n",
              g_d3d12_app_prog_name[0] ? g_d3d12_app_prog_name : program_invocation_short_name,
              rq->min_feature_level, (unsigned)dci.adapter_luid.HighPart, (unsigned)dci.adapter_luid.LowPart,
              (unsigned)hr, (void *)dev);
      if (SUCCEEDED(hr) && dev) {
         struct d3d12_w_create_device_resp *rp = (struct d3d12_w_create_device_resp *)
            alloc_resp(sizeof(*rp), out_resp, out_rlen);
         if (!rp) return -ENOMEM;
         memset(rp, 0, sizeof(*rp));
         rp->dev_handle = (uint64_t)(uintptr_t)dev;
         for (uint32_t t = 0; t < 4U; t++) {
            rp->desc_inc[t] = ID3D12Device14_GetDescriptorHandleIncrementSize(dev, (D3D12_DESCRIPTOR_HEAP_TYPE)t);
            if (rp->desc_inc[t]) g_dh_inc[t] = rp->desc_inc[t];
         }
         LUID luid = ID3D12Device14_GetAdapterLuid(dev);
         rp->adapter_luid_lo = luid.LowPart;
         rp->adapter_luid_hi = luid.HighPart;
         rp->node_count = ID3D12Device14_GetNodeCount(dev);
         /* Log NVX / DLSS 4 capability probe on guest device creation */
         ID3D12DeviceExt5 *ext = NULL;
         if (SUCCEEDED(ID3D12Device14_QueryInterface(dev, &IID_ID3D12DeviceExt5, (void **)&ext)) && ext) {
            BOOL bi = ID3D12DeviceExt5_GetExtensionSupport(ext, D3D12_VK_NVX_BINARY_IMPORT);
            BOOL ivh = ID3D12DeviceExt5_GetExtensionSupport(ext, D3D12_VK_NVX_IMAGE_VIEW_HANDLE);
            BOOL c64 = ID3D12DeviceExt5_SupportsCubin64bit(ext);
            fprintf(stderr, "[d3d12-vkd] DLSS/NVX ext: binary_import=%d image_view_handle=%d cubin64=%d\n",
                    (int)bi, (int)ivh, (int)c64);
            ID3D12DeviceExt5_Release(ext);
         }
      }
      return 0;
   }
   case D3D12_OP_RELEASE_OBJ: {
      if (blen < sizeof(struct d3d12_w_release_req)) return -EINVAL;
      const struct d3d12_w_release_req *rq = (const struct d3d12_w_release_req *)body;
      if (rq->obj_handle) {
         d3d12_vkd_flush_pending_queues();
         if (rq->obj_handle & D3D12_ASYNC_RES_FLAG) {
            uint32_t slot = (uint32_t)(rq->obj_handle & D3D12_ASYNC_RES_MASK);
            ID3D12Resource *ar = __atomic_exchange_n(&g_async_res[slot], NULL, __ATOMIC_ACQ_REL);
            if (ar)
               rel_quar_release_or_defer((uint64_t)(uintptr_t)ar, 0U);
            return 0;
         }
         if (D3D12_IS_ASYNC_PSO(rq->obj_handle)) {
            pso_async_release(rq->obj_handle);
            return 0;
         }
         rel_quar_release_or_defer(rq->obj_handle, rq->obj_kind);
      }
      return 0;
   }
   case D3D12_OP_CHECK_FEATURE: {
      if (blen < sizeof(struct d3d12_w_check_feature_req)) return -EINVAL;
      const struct d3d12_w_check_feature_req *rq = (const struct d3d12_w_check_feature_req *)body;
      if (sizeof(*rq) + rq->data_size > blen) return -EINVAL;
      uint8_t *buf = alloc_resp(rq->data_size, out_resp, out_rlen);
      if (!buf) return -ENOMEM;
      if (rq->data_size > 0) memcpy(buf, body + sizeof(*rq), rq->data_size);
      ID3D12Device10 *dev = (ID3D12Device10 *)(uintptr_t)rq->dev_handle;
      HRESULT hr = ID3D12Device10_CheckFeatureSupport(dev, (D3D12_FEATURE)rq->feature, buf, rq->data_size);
      *out_hr = (int64_t)hr;
      return 0;
   }
   case D3D12_OP_SERIALIZE_RS: {
      /* Wire format: u32 version, u32 flags, u32 num_params, u32 num_samplers,
       * followed by serialized root params & static samplers.
       * For Milestone 2 we also support empty root sig + full param/range/sampler deserialization! */
      if (blen < 16U) return -EINVAL;
      uint32_t ver, flags, num_params, num_samplers;
      memcpy(&ver, body + 0, 4);
      memcpy(&flags, body + 4, 4);
      memcpy(&num_params, body + 8, 4);
      memcpy(&num_samplers, body + 12, 4);
      D3D12_ROOT_SIGNATURE_DESC rsd;
      memset(&rsd, 0, sizeof(rsd));
      rsd.Flags = (D3D12_ROOT_SIGNATURE_FLAGS)flags;
      /* Deserialize params if any (Milestone 2+ full support) */
      D3D12_ROOT_PARAMETER *params = NULL;
      D3D12_DESCRIPTOR_RANGE **ranges_arr = NULL;
      D3D12_STATIC_SAMPLER_DESC *samplers = NULL;
      size_t off = 16U;
      if (num_params > 0) {
         params = calloc(num_params, sizeof(*params));
         ranges_arr = calloc(num_params, sizeof(*ranges_arr));
         for (uint32_t i = 0; i < num_params && off + 16U <= blen; i++) {
            uint32_t ptype, pvis, a0, a1;
            memcpy(&ptype, body + off, 4); memcpy(&pvis, body + off + 4, 4);
            memcpy(&a0, body + off + 8, 4); memcpy(&a1, body + off + 12, 4);
            off += 16U;
            params[i].ParameterType = (D3D12_ROOT_PARAMETER_TYPE)ptype;
            params[i].ShaderVisibility = (D3D12_SHADER_VISIBILITY)pvis;
            if (ptype == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE) {
               params[i].DescriptorTable.NumDescriptorRanges = a0;
               size_t rsz = (size_t)a0 * sizeof(D3D12_DESCRIPTOR_RANGE);
               if (a0 > 0 && off + rsz <= blen) {
                  ranges_arr[i] = malloc(rsz);
                  memcpy(ranges_arr[i], body + off, rsz);
                  params[i].DescriptorTable.pDescriptorRanges = ranges_arr[i];
                  off += rsz;
               }
            } else if (ptype == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS) {
               uint32_t a2 = 0;
               if (off + 4U <= blen) { memcpy(&a2, body + off, 4); off += 4U; }
               params[i].Constants.ShaderRegister = a0;
               params[i].Constants.RegisterSpace = a1;
               params[i].Constants.Num32BitValues = a2;
            } else {
               params[i].Descriptor.ShaderRegister = a0;
               params[i].Descriptor.RegisterSpace = a1;
            }
         }
         rsd.NumParameters = num_params;
         rsd.pParameters = params;
      }
      if (num_samplers > 0 && off + (size_t)num_samplers * sizeof(D3D12_STATIC_SAMPLER_DESC) <= blen) {
         samplers = malloc((size_t)num_samplers * sizeof(*samplers));
         memcpy(samplers, body + off, (size_t)num_samplers * sizeof(*samplers));
         rsd.NumStaticSamplers = num_samplers;
         rsd.pStaticSamplers = samplers;
      }
      ID3DBlob *blob = NULL, *err = NULL;
      HRESULT hr = vkd3d_serialize_root_signature(&rsd, (D3D_ROOT_SIGNATURE_VERSION)ver, &blob, &err);
      *out_hr = (int64_t)hr;
      if (SUCCEEDED(hr) && blob) {
         SIZE_T bsz = ID3D10Blob_GetBufferSize(blob);
         void *bptr = ID3D10Blob_GetBufferPointer(blob);
         uint8_t *rp = alloc_resp((uint32_t)bsz, out_resp, out_rlen);
         if (rp && bsz > 0) memcpy(rp, bptr, bsz);
      }
      if (blob) ID3D10Blob_Release(blob);
      if (err) ID3D10Blob_Release(err);
      if (ranges_arr) { for (uint32_t i = 0; i < num_params; i++) free(ranges_arr[i]); free(ranges_arr); }
      free(params); free(samplers);
      return 0;
   }
   case D3D12_OP_CREATE_CMD_QUEUE: {
      if (blen < sizeof(struct d3d12_w_create_queue_req)) return -EINVAL;
      const struct d3d12_w_create_queue_req *rq = (const struct d3d12_w_create_queue_req *)body;
      D3D12_COMMAND_QUEUE_DESC qd = {
         (D3D12_COMMAND_LIST_TYPE)rq->type, rq->priority,
         (D3D12_COMMAND_QUEUE_FLAGS)rq->flags, rq->node_mask
      };
      ID3D12CommandQueue *q = NULL;
      HRESULT hr = ID3D12Device10_CreateCommandQueue(
         (ID3D12Device10 *)(uintptr_t)rq->dev_handle, &qd, &IID_ID3D12CommandQueue, (void **)&q);
      *out_hr = (int64_t)hr;
      uint64_t h = (uint64_t)(uintptr_t)q;
      if (SUCCEEDED(hr) && q) sh_reg_queue(rq->dev_handle, h, rq->type);
#if D3D12_PROFILE_SLOW_SUBMIT
      if (SUCCEEDED(hr) && q) prof_register_queue(rq->dev_handle, h, rq->type);
#endif
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &h, 8);
      return 0;
   }
   case D3D12_OP_CREATE_CMD_ALLOC: {
      if (blen < sizeof(struct d3d12_w_create_alloc_req)) return -EINVAL;
      const struct d3d12_w_create_alloc_req *rq = (const struct d3d12_w_create_alloc_req *)body;
      ID3D12CommandAllocator *al = NULL;
      HRESULT hr = ID3D12Device10_CreateCommandAllocator(
         (ID3D12Device10 *)(uintptr_t)rq->dev_handle, (D3D12_COMMAND_LIST_TYPE)rq->type,
         &IID_ID3D12CommandAllocator, (void **)&al);
      *out_hr = (int64_t)hr;
      uint64_t h = (uint64_t)(uintptr_t)al;
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &h, 8);
      return 0;
   }
   case D3D12_OP_CREATE_CMD_LIST: {
      if (blen < sizeof(struct d3d12_w_create_cl_req)) return -EINVAL;
      const struct d3d12_w_create_cl_req *rq = (const struct d3d12_w_create_cl_req *)body;
      cl_pool_wait_external();
      ID3D12GraphicsCommandList10 *cl = NULL;
      HRESULT hr = ID3D12Device14_CreateCommandList(
         (ID3D12Device14 *)(uintptr_t)rq->dev_handle, rq->node_mask,
         (D3D12_COMMAND_LIST_TYPE)rq->type,
         (ID3D12CommandAllocator *)(uintptr_t)rq->alloc_handle,
         pso_ptr(rq->pso_handle),
         &IID_ID3D12GraphicsCommandList10, (void **)&cl);
      *out_hr = (int64_t)hr;
      uint64_t h = (uint64_t)(uintptr_t)cl;
      if (SUCCEEDED(hr) && cl) sh_reg_cl(h, rq->type, rq->alloc_handle);
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &h, 8);
      return 0;
   }
   case D3D12_OP_CREATE_CMD_LIST1: {
      if (blen < sizeof(struct d3d12_w_create_cl1_req)) return -EINVAL;
      const struct d3d12_w_create_cl1_req *rq = (const struct d3d12_w_create_cl1_req *)body;
      ID3D12GraphicsCommandList10 *cl = NULL;
      HRESULT hr = ID3D12Device14_CreateCommandList1(
         (ID3D12Device14 *)(uintptr_t)rq->dev_handle, rq->node_mask,
         (D3D12_COMMAND_LIST_TYPE)rq->type, (D3D12_COMMAND_LIST_FLAGS)rq->flags,
         &IID_ID3D12GraphicsCommandList10, (void **)&cl);
      *out_hr = (int64_t)hr;
      uint64_t h = (uint64_t)(uintptr_t)cl;
      if (SUCCEEDED(hr) && cl) sh_reg_cl(h, rq->type, 0ULL);
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &h, 8);
      return 0;
   }
   case D3D12_OP_CREATE_DESC_HEAP: {
      if (blen < sizeof(struct d3d12_w_create_desc_heap_req)) return -EINVAL;
      const struct d3d12_w_create_desc_heap_req *rq = (const struct d3d12_w_create_desc_heap_req *)body;
      D3D12_DESCRIPTOR_HEAP_DESC hd = {
         (D3D12_DESCRIPTOR_HEAP_TYPE)rq->type, rq->num_descriptors,
         (D3D12_DESCRIPTOR_HEAP_FLAGS)rq->flags, rq->node_mask
      };
      ID3D12Device10 *dev10 = (ID3D12Device10 *)(uintptr_t)rq->dev_handle;
      ID3D12DescriptorHeap *heap = NULL;
      HRESULT hr = ID3D12Device10_CreateDescriptorHeap(
         dev10, &hd, &IID_ID3D12DescriptorHeap, (void **)&heap);
      if (hr == E_INVALIDARG && hd.Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV &&
          (hd.Flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) && hd.NumDescriptors > 1000000U) {
         D3D12_FEATURE_DATA_D3D12_OPTIONS19 o19;
         memset(&o19, 0, sizeof(o19));
         UINT hw_max = 1000000U;
         if (SUCCEEDED(ID3D12Device10_CheckFeatureSupport(dev10, D3D12_FEATURE_D3D12_OPTIONS19, &o19, sizeof(o19))) &&
             o19.MaxViewDescriptorHeapSize >= 1000000U)
            hw_max = o19.MaxViewDescriptorHeapSize;
         if (hd.NumDescriptors > hw_max) {
            fprintf(stderr, "[d3d12-vkd] WARN: Clamping oversized shader-visible CBV_SRV_UAV heap %u -> %u (hw max)\n",
                    hd.NumDescriptors, hw_max);
            hd.NumDescriptors = hw_max;
            hr = ID3D12Device10_CreateDescriptorHeap(
               dev10, &hd, &IID_ID3D12DescriptorHeap, (void **)&heap);
         }
      }
      if (FAILED(hr) || (d3d12_prof_enabled() && rq->num_descriptors >= 4096U)) {
         fprintf(stderr, "[d3d12-vkd] CreateDescriptorHeap hr=0x%08x type=%u num=%u flags=0x%x node=0x%x\n",
                 (unsigned)hr, rq->type, rq->num_descriptors, rq->flags, rq->node_mask);
      }
      *out_hr = (int64_t)hr;
      if (SUCCEEDED(hr) && heap) {
         struct d3d12_w_create_desc_heap_resp *rp = (struct d3d12_w_create_desc_heap_resp *)
            alloc_resp(sizeof(*rp), out_resp, out_rlen);
         if (!rp) return -ENOMEM;
         rp->heap_handle = (uint64_t)(uintptr_t)heap;
         rp->cpu_start = ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(heap).ptr;
         rp->gpu_start = (rq->flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE)
            ? ID3D12DescriptorHeap_GetGPUDescriptorHandleForHeapStart(heap).ptr : 0ULL;
      }
      return 0;
   }
   case D3D12_OP_CREATE_ROOT_SIG: {
      if (blen < sizeof(struct d3d12_w_create_rs_req)) return -EINVAL;
      const struct d3d12_w_create_rs_req *rq = (const struct d3d12_w_create_rs_req *)body;
      if (sizeof(*rq) + rq->blob_size > blen) return -EINVAL;
      ID3D12RootSignature *rs = NULL;
      HRESULT hr = ID3D12Device10_CreateRootSignature(
         (ID3D12Device10 *)(uintptr_t)rq->dev_handle, rq->node_mask,
         body + sizeof(*rq), rq->blob_size, &IID_ID3D12RootSignature, (void **)&rs);
      *out_hr = (int64_t)hr;
      uint64_t h = (uint64_t)(uintptr_t)rs;
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &h, 8);
      return 0;
   }
   case D3D12_OP_CREATE_GFX_PSO: {
      if (blen < 8U) return -EINVAL;
      uint64_t dev_h; memcpy(&dev_h, body, 8);
      struct d3d12_rbuf r; struct d3d12_arena ar;
      rbuf_init(&r, body + 8, blen - 8); arena_init(&ar);
      D3D12_GRAPHICS_PIPELINE_STATE_DESC desc;
      if (!ser_unpack_gfx_pso_desc(&r, &ar, &desc)) { arena_free(&ar); *out_hr = (int64_t)E_INVALIDARG; return 0; }
      ID3D12PipelineState *pso = NULL;
      nv_vkd_pso_compile_begin(1U);
      HRESULT hr = ID3D12Device14_CreateGraphicsPipelineState(
         (ID3D12Device14 *)(uintptr_t)dev_h, &desc, &IID_ID3D12PipelineState, (void **)&pso);
      nv_vkd_pso_compile_end(1U);
      *out_hr = (int64_t)hr;
      arena_free(&ar);
      uint64_t h = (uint64_t)(uintptr_t)pso;
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &h, 8);
      return 0;
   }
   case D3D12_OP_CREATE_COMP_PSO: {
      if (blen < 8U) return -EINVAL;
      uint64_t dev_h; memcpy(&dev_h, body, 8);
      struct d3d12_rbuf r;
      rbuf_init(&r, body + 8, blen - 8);
      D3D12_COMPUTE_PIPELINE_STATE_DESC desc;
      if (!ser_unpack_comp_pso_desc(&r, &desc)) { *out_hr = (int64_t)E_INVALIDARG; return 0; }
      ID3D12PipelineState *pso = NULL;
      nv_vkd_pso_compile_begin(1U);
      HRESULT hr = ID3D12Device14_CreateComputePipelineState(
         (ID3D12Device14 *)(uintptr_t)dev_h, &desc, &IID_ID3D12PipelineState, (void **)&pso);
      nv_vkd_pso_compile_end(1U);
      *out_hr = (int64_t)hr;
      uint64_t h = (uint64_t)(uintptr_t)pso;
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &h, 8);
      return 0;
   }
   case D3D12_OP_CREATE_COMMITTED_RES: {
      if (blen < sizeof(struct d3d12_w_create_committed_res_req)) return -EINVAL;
      const struct d3d12_w_create_committed_res_req *rq = (const struct d3d12_w_create_committed_res_req *)body;
      D3D12_HEAP_PROPERTIES hp;
      D3D12_RESOURCE_DESC rd;
      D3D12_CLEAR_VALUE cv;
      w_to_heap_props(&rq->heap_props, &hp);
      w_to_res_desc(&rq->desc, &rd);
      memset(&cv, 0, sizeof(cv));
      if (rq->has_clear_val) {
         cv.Format = (DXGI_FORMAT)rq->clear_val.format;
         if (rq->clear_val.is_depth) {
            cv.DepthStencil.Depth = rq->clear_val.depth;
            cv.DepthStencil.Stencil = rq->clear_val.stencil;
         } else {
            memcpy(cv.Color, rq->clear_val.color, 16);
         }
      }
      ID3D12Resource *res = NULL;
      HRESULT hr = ID3D12Device10_CreateCommittedResource(
         (ID3D12Device10 *)(uintptr_t)rq->dev_handle, &hp,
         (D3D12_HEAP_FLAGS)rq->heap_flags, &rd,
         (D3D12_RESOURCE_STATES)rq->initial_state,
         rq->has_clear_val ? &cv : NULL, &IID_ID3D12Resource, (void **)&res);
      *out_hr = (int64_t)hr;
      if (SUCCEEDED(hr) && res) {
         struct d3d12_w_create_res_resp *rp = (struct d3d12_w_create_res_resp *)
            alloc_resp(sizeof(*rp), out_resp, out_rlen);
         if (!rp) return -ENOMEM;
         memset(rp, 0, sizeof(*rp));
         rp->res_handle = (uint64_t)(uintptr_t)res;
         D3D12_RESOURCE_DESC actual = ID3D12Resource_GetDesc(res);
         res_desc_to_w(&actual, &rp->actual_desc);
         rp->gpu_va = (actual.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
            ? ID3D12Resource_GetGPUVirtualAddress(res) : 0ULL;
         rp->map_gram_off = UINT64_MAX;
         rp->map_size = actual.Width;
         /* Pre-probe 1:1 DART CMA offset for UPLOAD/READBACK buffers so Map() is ZERO-RPC! */
         if (hp.Type == D3D12_HEAP_TYPE_UPLOAD || hp.Type == D3D12_HEAP_TYPE_READBACK) {
            void *mp = NULL;
            if (SUCCEEDED(ID3D12Resource_Map(res, 0, NULL, &mp)) && mp) {
               uint64_t goff = UINT64_MAX;
               if (nv_vkd_cma_ptr_to_gram_off(mp, &goff)) {
                  rp->map_gram_off = goff;
               }
               /* Keep permanently mapped on guest for zero-overhead CPU access */
               if (hp.Type == D3D12_HEAP_TYPE_UPLOAD && rp->gpu_va)
                  up_track_add(rq->dev_handle, rp->res_handle, rp->gpu_va, actual.Width, mp);
            }
         }
      }
      return 0;
   }
   case D3D12_OP_RES_MAP: {
      if (blen < sizeof(struct d3d12_w_res_map_req)) return -EINVAL;
      const struct d3d12_w_res_map_req *rq = (const struct d3d12_w_res_map_req *)body;
      ID3D12Resource *res = res_ptr(rq->res_handle);
      D3D12_RANGE rng = { (SIZE_T)rq->read_begin, (SIZE_T)rq->read_end };
      void *mp = NULL;
      HRESULT hr = ID3D12Resource_Map(res, rq->subresource, rq->has_read_range ? &rng : NULL, &mp);
      *out_hr = (int64_t)hr;
      if (SUCCEEDED(hr) && mp) {
         D3D12_RESOURCE_DESC rdesc = ID3D12Resource_GetDesc(res);
         uint64_t map_bytes = rdesc.Width;
         if (rdesc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
            ID3D12Device *rdev = NULL;
            if (SUCCEEDED(ID3D12Resource_GetDevice(res, &IID_ID3D12Device, (void **)&rdev)) && rdev) {
               UINT64 fp_bytes = 0;
               ID3D12Device_GetCopyableFootprints(rdev, &rdesc, rq->subresource, 1, 0,
                                                  NULL, NULL, NULL, &fp_bytes);
               ID3D12Device_Release(rdev);
               if (fp_bytes > map_bytes) map_bytes = fp_bytes;
            }
         }
         if (map_bytes == 0) map_bytes = 1ULL;
         uint64_t goff = UINT64_MAX;
         if (nv_vkd_cma_ptr_to_gram_off(mp, &goff)) {
            struct d3d12_w_res_map_resp *rp = (struct d3d12_w_res_map_resp *)
               alloc_resp(sizeof(*rp), out_resp, out_rlen);
            if (!rp) return -ENOMEM;
            rp->gram_off = goff;
            rp->size = map_bytes;
            return 0;
         }

         /* Zero-copy ZONE_DMA32 fallback when CMA is fragmented or full:
          * translate guest VA pages (installed via nvidia_mmap_sysmem vm_insert_page)
          * through /proc/self/pagemap into coalesced 4 KiB g_ram page extents. */
         static int s_pagemap_fd = -1;
         int pm_fd = __atomic_load_n(&s_pagemap_fd, __ATOMIC_ACQUIRE);
         if (pm_fd < 0) {
            int nfd = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
            if (nfd >= 0) {
               int exp = -1;
               if (__atomic_compare_exchange_n(&s_pagemap_fd, &exp, nfd, false,
                                               __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                  pm_fd = nfd;
               } else {
                  close(nfd);
                  pm_fd = exp;
               }
            }
         }
         uintptr_t u0 = (uintptr_t)mp & ~0xFFFULL;
         uint32_t page_sub_off = (uint32_t)((uintptr_t)mp & 0xFFFULL);
         uint64_t npages = ((uint64_t)page_sub_off + map_bytes + 0xFFFULL) >> 12;
         if (pm_fd < 0 || npages == 0 || npages > (512ULL << 8)) {
            fprintf(stderr, "[d3d12-vkd] WARN: RES_MAP res=%p mp=%p NOT in CMA (pm_fd=%d npages=%llu)!\n",
                    (void *)res, mp, pm_fd, (unsigned long long)npages);
            *out_hr = (int64_t)E_FAIL;
            return 0;
         }
         for (uint64_t p = 0; p < npages; p++) {
            (void)*(volatile const uint8_t *)(u0 + (p << 12));
         }
         uint32_t cap = (npages < 1024ULL) ? (uint32_t)npages : 1024U;
         struct d3d12_gram_page_extent *exts =
            (struct d3d12_gram_page_extent *)malloc((size_t)cap * sizeof(*exts));
         if (!exts) return -ENOMEM;
         uint32_t nexts = 0;
         uint64_t pm_buf[512];
         bool ok = true;
         for (uint64_t p = 0; p < npages && ok; ) {
            uint64_t batch = (npages - p > 512ULL) ? 512ULL : (npages - p);
            ssize_t need = (ssize_t)(batch * sizeof(uint64_t));
            off_t poff = (off_t)((((uint64_t)u0 >> 12) + p) * sizeof(uint64_t));
            if (pread(pm_fd, pm_buf, (size_t)need, poff) != need) {
               ok = false;
               break;
            }
            for (uint64_t k = 0; k < batch; k++) {
               uint64_t ent = pm_buf[k];
               if (!(ent & (1ULL << 63))) { ok = false; break; }
               uint64_t gpa = (ent & ((1ULL << 55) - 1ULL)) << 12;
               uint64_t page_goff = 0;
               if (!nv_vkd_gpa_to_gram_off(gpa, &page_goff)) { ok = false; break; }
               uint32_t gpage = (uint32_t)(page_goff >> 12);
               if (nexts > 0 && exts[nexts - 1].gram_page + exts[nexts - 1].num_pages == gpage) {
                  exts[nexts - 1].num_pages++;
               } else {
                  if (nexts == cap) {
                     uint32_t ncap = (cap <= (uint32_t)npages / 2U) ? (cap * 2U) : (uint32_t)npages;
                     if (ncap <= cap) ncap = cap + 1024U;
                     struct d3d12_gram_page_extent *ne =
                        (struct d3d12_gram_page_extent *)realloc(exts, (size_t)ncap * sizeof(*ne));
                     if (!ne) { ok = false; break; }
                     exts = ne;
                     cap = ncap;
                  }
                  exts[nexts].gram_page = gpage;
                  exts[nexts].num_pages = 1U;
                  nexts++;
               }
            }
            p += batch;
         }
         if (!ok || nexts == 0) {
            free(exts);
            fprintf(stderr, "[d3d12-vkd] WARN: RES_MAP res=%p mp=%p DMA32 pagemap translation failed!\n",
                    (void *)res, mp);
            *out_hr = (int64_t)E_FAIL;
            return 0;
         }
         size_t total_resp = sizeof(struct d3d12_w_res_map_resp) + 8U +
                             (size_t)nexts * sizeof(struct d3d12_gram_page_extent);
         uint8_t *raw = alloc_resp((uint32_t)total_resp, out_resp, out_rlen);
         if (!raw) {
            free(exts);
            return -ENOMEM;
         }
         struct d3d12_w_res_map_resp rp_hdr = {
            .gram_off = D3D12_GRAM_STITCHED_SENTINEL,
            .size = map_bytes,
         };
         memcpy(raw, &rp_hdr, sizeof(rp_hdr));
         memcpy(raw + sizeof(rp_hdr), &page_sub_off, 4U);
         memcpy(raw + sizeof(rp_hdr) + 4U, &nexts, 4U);
         memcpy(raw + sizeof(rp_hdr) + 8U, exts, (size_t)nexts * sizeof(*exts));
         free(exts);
         fprintf(stderr, "[d3d12-vkd] Stitched DMA32 RES_MAP res=%p size=%llu KiB (%llu pages -> %u extents)\n",
                 (void *)res, (unsigned long long)(map_bytes >> 10),
                 (unsigned long long)npages, nexts);
      }
      return 0;
   }
   case D3D12_OP_CREATE_FENCE: {
      if (blen < sizeof(struct d3d12_w_create_fence_req)) return -EINVAL;
      const struct d3d12_w_create_fence_req *rq = (const struct d3d12_w_create_fence_req *)body;
      ID3D12Fence *f = NULL;
      HRESULT hr = ID3D12Device10_CreateFence(
         (ID3D12Device10 *)(uintptr_t)rq->dev_handle, rq->init_value,
         (D3D12_FENCE_FLAGS)rq->flags, &IID_ID3D12Fence, (void **)&f);
      *out_hr = (int64_t)hr;
      if (SUCCEEDED(hr) && f) {
         uint32_t sid = nv_vkd_fence_slot_alloc(f, rq->init_value);
         struct d3d12_w_create_fence_resp *rp = (struct d3d12_w_create_fence_resp *)
            alloc_resp(sizeof(*rp), out_resp, out_rlen);
         if (!rp) return -ENOMEM;
         rp->fence_handle = (uint64_t)(uintptr_t)f;
         rp->sem_id = sid;
         rp->_pad = 0;
      }
      return 0;
   }
   case D3D12_OP_ALLOC_RESET: {
      if (blen < 8U) return -EINVAL;
      uint64_t ah; memcpy(&ah, body, 8);
      d3d12_vkd_flush_pending_queues();
      *out_hr = (int64_t)alloc_reset_wait_ready((ID3D12CommandAllocator *)(uintptr_t)ah);
      return 0;
   }
   case D3D12_OP_QUEUE_EXEC: {
      if (blen < sizeof(struct d3d12_w_queue_exec_req)) return -EINVAL;
      const struct d3d12_w_queue_exec_req *rq = (const struct d3d12_w_queue_exec_req *)body;
      if (sizeof(*rq) + (size_t)rq->count * 8U > blen) return -EINVAL;
      sh_flush_queue_handle(rq->queue_handle);
      ID3D12CommandList *stk[32];
      ID3D12CommandList **cls = (rq->count <= 32U) ? stk : malloc((size_t)rq->count * sizeof(*cls));
      if (!cls) return -ENOMEM;
      const uint64_t *hs = (const uint64_t *)(body + sizeof(*rq));
      for (uint32_t i = 0; i < rq->count; i++) cls[i] = (ID3D12CommandList *)(uintptr_t)hs[i];
      __atomic_fetch_add(&g_q_submits_actual, 1, __ATOMIC_RELAXED);
      sh_queue_exec(rq->queue_handle, rq->count, hs, cls);
#if D3D12_PROFILE_SLOW_SUBMIT
      prof_on_exec(rq->queue_handle, rq->count, hs);
#endif
      if (cls != stk) free(cls);
      return 0;
   }
   case D3D12_OP_QUEUE_SIGNAL: {
      if (blen < sizeof(struct d3d12_w_queue_fence_req)) return -EINVAL;
      const struct d3d12_w_queue_fence_req *rq = (const struct d3d12_w_queue_fence_req *)body;
      sh_flush_queue_handle(rq->queue_handle);
#if D3D12_PROFILE_SLOW_SUBMIT
      prof_on_q_sig(rq->queue_handle, rq->fence_handle, rq->value);
#endif
      *out_hr = (int64_t)ID3D12CommandQueue_Signal(
         (ID3D12CommandQueue *)(uintptr_t)rq->queue_handle,
         (ID3D12Fence *)(uintptr_t)rq->fence_handle, rq->value);
      return 0;
   }
   case D3D12_OP_QUEUE_WAIT: {
      if (blen < sizeof(struct d3d12_w_queue_fence_req)) return -EINVAL;
      const struct d3d12_w_queue_fence_req *rq = (const struct d3d12_w_queue_fence_req *)body;
      d3d12_vkd_flush_pending_queues();
#if D3D12_PROFILE_SLOW_SUBMIT
      prof_on_q_wait(rq->queue_handle, rq->fence_handle, rq->value);
#endif
      *out_hr = (int64_t)ID3D12CommandQueue_Wait(
         (ID3D12CommandQueue *)(uintptr_t)rq->queue_handle,
         (ID3D12Fence *)(uintptr_t)rq->fence_handle, rq->value);
      return 0;
   }
   case D3D12_OP_FENCE_SIGNAL: {
      if (blen < 16U) return -EINVAL;
      d3d12_vkd_flush_pending_queues();
      uint64_t fh, val; memcpy(&fh, body, 8); memcpy(&val, body + 8, 8);
      HRESULT hr = ID3D12Fence_Signal((ID3D12Fence *)(uintptr_t)fh, val);
      *out_hr = (int64_t)hr;
      if (SUCCEEDED(hr)) nv_vkd_fence_slot_update((void *)(uintptr_t)fh, val);
      return 0;
   }
   case D3D12_OP_FENCE_GET_VAL: {
      if (blen < 8U) return -EINVAL;
      d3d12_vkd_flush_pending_queues();
      uint64_t fh; memcpy(&fh, body, 8);
      uint64_t v = ID3D12Fence_GetCompletedValue((ID3D12Fence *)(uintptr_t)fh);
      nv_vkd_fence_slot_update((void *)(uintptr_t)fh, v);
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &v, 8);
      return 0;
   }
   case D3D12_OP_SC_CREATE: {
      if (blen < sizeof(struct d3d12_w_sc_create_req)) return -EINVAL;
      const struct d3d12_w_sc_create_req *rq = (const struct d3d12_w_sc_create_req *)body;
      struct d3d12_guest_sc *sc = calloc(1, sizeof(*sc));
      if (!sc) return -ENOMEM;
      sc->dev = (ID3D12Device10 *)(uintptr_t)rq->dev_handle;
      sc->queue = (ID3D12CommandQueue *)(uintptr_t)rq->queue_handle;
      sc->copy_sem_id = UINT32_MAX;
      HRESULT hr = ID3D12Device10_CreateFence(sc->dev, 0, D3D12_FENCE_FLAG_NONE,
                                              &IID_ID3D12Fence, (void **)&sc->copy_fence);
      if (SUCCEEDED(hr) && sc->copy_fence)
         sc->copy_sem_id = nv_vkd_fence_slot_alloc(sc->copy_fence, 0);
      /* Create dedicated COPY queue + COMPUTE pack queue + ready_fence for async WSI readback */
      if (SUCCEEDED(hr)) {
         HRESULT rhr = ID3D12Device10_CreateFence(sc->dev, 0, D3D12_FENCE_FLAG_NONE,
                                                  &IID_ID3D12Fence, (void **)&sc->ready_fence);
         if (SUCCEEDED(rhr) && sc->ready_fence) {
            D3D12_COMMAND_QUEUE_DESC cqd = { D3D12_COMMAND_LIST_TYPE_COPY, 0, D3D12_COMMAND_QUEUE_FLAG_NONE, 0 };
            if (FAILED(ID3D12Device10_CreateCommandQueue(sc->dev, &cqd, &IID_ID3D12CommandQueue, (void **)&sc->copy_queue)))
               sc->copy_queue = NULL;
            D3D12_COMMAND_QUEUE_DESC pqd = { D3D12_COMMAND_LIST_TYPE_COMPUTE, 0, D3D12_COMMAND_QUEUE_FLAG_NONE, 0 };
            if (FAILED(ID3D12Device10_CreateCommandQueue(sc->dev, &pqd, &IID_ID3D12CommandQueue, (void **)&sc->pack_queue)))
               sc->pack_queue = NULL;
         }
      }
      if (SUCCEEDED(hr))
         hr = sc_alloc_buffers(sc, rq->width, rq->height, (DXGI_FORMAT)rq->format, rq->buffer_count);
      *out_hr = (int64_t)hr;
      if (FAILED(hr)) {
         if (sc->ready_fence) ID3D12Fence_Release(sc->ready_fence);
         if (sc->pack_queue) ID3D12CommandQueue_Release(sc->pack_queue);
         if (sc->copy_queue) ID3D12CommandQueue_Release(sc->copy_queue);
         if (sc->copy_fence) {
            nv_vkd_fence_slot_free(sc->copy_fence);
            ID3D12Fence_Release(sc->copy_fence);
         }
         free(sc);
         return 0;
      }
      struct d3d12_w_sc_create_resp *rp = (struct d3d12_w_sc_create_resp *)
         alloc_resp(sizeof(*rp), out_resp, out_rlen);
      if (!rp) return -ENOMEM;
      sc_fill_resp(sc, rp);
      nv_vkd_perf_sc_open(sc->width, sc->height);
      fprintf(stderr, "[d3d12-vkd] SC_CREATE sc=%p queue=%p copy_q=%p %ux%u fmt=%u bufs=%u flags=0x%x sem_id=%u\n",
              (void *)sc, (void *)sc->queue, (void *)sc->copy_queue, sc->width, sc->height, (unsigned)sc->format,
              sc->buffer_count, (unsigned)sc->buf_desc.Flags, sc->copy_sem_id);
      return 0;
   }
   case D3D12_OP_SC_RESIZE: {
      if (blen < sizeof(struct d3d12_w_sc_resize_req)) return -EINVAL;
      d3d12_vkd_flush_pending_queues();
      const struct d3d12_w_sc_resize_req *rq = (const struct d3d12_w_sc_resize_req *)body;
      struct d3d12_guest_sc *sc = (struct d3d12_guest_sc *)(uintptr_t)rq->sc_handle;
      if (!sc) { *out_hr = (int64_t)E_INVALIDARG; return 0; }
      DXGI_FORMAT fmt = (rq->format != 0) ? (DXGI_FORMAT)rq->format : sc->format;
      uint32_t cnt = (rq->buffer_count != 0) ? rq->buffer_count : sc->buffer_count;
      uint32_t w = rq->width ? rq->width : 1280U;
      uint32_t h = rq->height ? rq->height : 720U;
      if (cnt < 2U) cnt = 2U;
      if (cnt > D3D12_SC_MAX_BUFS) cnt = D3D12_SC_MAX_BUFS;
      if (w == sc->width && h == sc->height && fmt == sc->format &&
          cnt == sc->buffer_count && sc->backbufs[0] != NULL) {
         sc_drain_queues(sc);
         sc->prev_idx = UINT32_MAX;
         memset(sc->slot_fence, 0, sizeof(sc->slot_fence));
         *out_hr = (int64_t)S_OK;
         struct d3d12_w_sc_create_resp *rp = (struct d3d12_w_sc_create_resp *)
            alloc_resp(sizeof(*rp), out_resp, out_rlen);
         if (!rp) return -ENOMEM;
         sc_fill_resp(sc, rp);
         return 0;
      }
      sc_free_buffers(sc);
      HRESULT hr = sc_alloc_buffers(sc, rq->width, rq->height, fmt, cnt);
      *out_hr = (int64_t)hr;
      if (SUCCEEDED(hr)) {
         struct d3d12_w_sc_create_resp *rp = (struct d3d12_w_sc_create_resp *)
            alloc_resp(sizeof(*rp), out_resp, out_rlen);
         if (!rp) return -ENOMEM;
         sc_fill_resp(sc, rp);
      }
      return 0;
   }
   case D3D12_OP_SC_PRESENT: {
      if (blen < sizeof(struct d3d12_w_sc_present_req)) return -EINVAL;
      d3d12_vkd_flush_pending_queues();
      const struct d3d12_w_sc_present_req *rq = (const struct d3d12_w_sc_present_req *)body;
      struct d3d12_guest_sc *sc = (struct d3d12_guest_sc *)(uintptr_t)rq->sc_handle;
      if (!sc || rq->buf_idx >= sc->buffer_count) { *out_hr = (int64_t)E_INVALIDARG; return 0; }
      uint32_t idx = rq->buf_idx;
      /* 1-frame pipelined async readback: either 2:1 YCoCg422 compute pack + 3.86 MB DMA on
       * sc->pack_queue (halves TB4 pcie_tx via native vkd3d fence sync!), or COPY-queue fallback. */
      uint64_t next_v = ++sc->copy_fence_val;
      ID3D12CommandList *cl_arr[1] = { (ID3D12CommandList *)sc->copy_cl[idx] };
      ID3D12CommandQueue *async_q = (sc->packed_mode != 0U && sc->pack_queue) ? sc->pack_queue : sc->copy_queue;
      if (async_q && sc->ready_fence) {
         uint64_t rv = ++sc->ready_fence_val;
         ID3D12CommandQueue_Signal(sc->queue, sc->ready_fence, rv);
         ID3D12CommandQueue_Wait(async_q, sc->ready_fence, rv);
         ID3D12CommandQueue_ExecuteCommandLists(async_q, 1, cl_arr);
         ID3D12CommandQueue_Signal(async_q, sc->copy_fence, next_v);
      } else {
         ID3D12CommandQueue_ExecuteCommandLists(sc->queue, 1, cl_arr);
         ID3D12CommandQueue_Signal(sc->queue, sc->copy_fence, next_v);
      }
      sc->slot_fence[idx] = next_v;

      uint32_t ready_idx = (sc->prev_idx < sc->buffer_count) ? sc->prev_idx : idx;
      uint64_t wait_v = sc->slot_fence[ready_idx];
      uint64_t wt0 = d3d_cntvct();
      if (wait_v > 0) {
         uint32_t spins = 0;
         bool warned = false;
         uint64_t cur_v;
         while ((cur_v = ID3D12Fence_GetCompletedValue(sc->copy_fence)) < wait_v) {
            if (++spins < 2000U) __asm__ volatile("yield");
            else {
               usleep(10);
               if (!warned && spins > 500000U) {
                  warned = true;
                  fprintf(stderr, "[d3d12-vkd] WARN: sc_Present copy_fence stalled >5s cur=%llu wait=%llu\n",
                          (unsigned long long)cur_v, (unsigned long long)wait_v);
               }
            }
         }
      }
      __atomic_fetch_add(&g_d3d_pres_wait_ticks, d3d_cntvct() - wt0, __ATOMIC_RELAXED);
      __atomic_fetch_add(&g_d3d_pres_cnt, 1, __ATOMIC_RELAXED);
      nv_vkd_perf_sc_present(sc->width, sc->height);
      if (sc->width >= 640U && sc->height >= 360U)
         sh_on_present((uint64_t)(uintptr_t)sc->dev, (uint64_t)(uintptr_t)sc->queue);
      sc->prev_idx = idx;
      uint8_t *rp = alloc_resp(4, out_resp, out_rlen);
      if (rp) memcpy(rp, &ready_idx, 4);
      return 0;
   }
   case D3D12_OP_SC_DESTROY: {
      if (blen < 8U) return -EINVAL;
      uint64_t sh; memcpy(&sh, body, 8);
      struct d3d12_guest_sc *sc = (struct d3d12_guest_sc *)(uintptr_t)sh;
      if (sc) {
         fprintf(stderr, "[d3d12-vkd] SC_DESTROY sc=%p queue=%p\n", (void *)sc, (void *)sc->queue);
         nv_vkd_perf_sc_close(sc->width, sc->height);
         sc_free_buffers(sc);
         if (sc->ready_fence) ID3D12Fence_Release(sc->ready_fence);
         if (sc->pack_queue) ID3D12CommandQueue_Release(sc->pack_queue);
         if (sc->copy_queue) ID3D12CommandQueue_Release(sc->copy_queue);
         if (sc->copy_fence) {
            nv_vkd_fence_slot_free(sc->copy_fence);
            ID3D12Fence_Release(sc->copy_fence);
         }
         free(sc);
      }
      return 0;
   }

   /* ---- Milestone 3: Full D3D12.14 / UE5.5.4 RPCs ---- */
   case D3D12_OP_SERIALIZE_VRS: {
      struct d3d12_rbuf r; struct d3d12_arena ar;
      rbuf_init(&r, body, blen); arena_init(&ar);
      D3D12_VERSIONED_ROOT_SIGNATURE_DESC vrs;
      if (!ser_unpack_vrs(&r, &ar, &vrs)) { arena_free(&ar); return -EINVAL; }
      ID3DBlob *blob = NULL, *err = NULL;
      HRESULT hr = vkd3d_serialize_versioned_root_signature(&vrs, &blob, &err);
      *out_hr = (int64_t)hr;
      if (SUCCEEDED(hr) && blob) {
         SIZE_T bsz = ID3D10Blob_GetBufferSize(blob);
         uint8_t *rp = alloc_resp((uint32_t)bsz, out_resp, out_rlen);
         if (rp && bsz) memcpy(rp, ID3D10Blob_GetBufferPointer(blob), bsz);
      }
      if (blob) ID3D10Blob_Release(blob);
      if (err) ID3D10Blob_Release(err);
      arena_free(&ar);
      return 0;
   }
   case D3D12_OP_DESERIALIZE_VRS: {
      ID3D12VersionedRootSignatureDeserializer *des = NULL;
      HRESULT hr = vkd3d_create_versioned_root_signature_deserializer(
         body, blen, &IID_ID3D12VersionedRootSignatureDeserializer, (void **)&des);
      *out_hr = (int64_t)hr;
      if (SUCCEEDED(hr) && des) {
         const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *desc =
            ID3D12VersionedRootSignatureDeserializer_GetUnconvertedRootSignatureDesc(des);
         if (desc) {
            struct d3d12_wbuf wb; wbuf_init(&wb, 1024);
            ser_pack_vrs(&wb, desc);
            if (!wb.oom && wb.len) {
               uint8_t *rp = alloc_resp((uint32_t)wb.len, out_resp, out_rlen);
               if (rp) memcpy(rp, wb.data, wb.len);
            }
            wbuf_free(&wb);
         }
         ID3D12VersionedRootSignatureDeserializer_Release(des);
      }
      return 0;
   }
   case D3D12_OP_CREATE_RS_SUBOBJ: {
      struct d3d12_rbuf r; struct d3d12_arena ar;
      rbuf_init(&r, body, blen); arena_init(&ar);
      uint64_t dev_h = rbuf_u64(&r);
      uint32_t nmask = rbuf_u32(&r);
      const WCHAR *name = rbuf_wstr(&r, &ar);
      uint64_t bsz = rbuf_u64(&r);
      const uint8_t *bp = bsz ? rbuf_ptr(&r, (size_t)bsz) : NULL;
      if (r.err) { arena_free(&ar); return -EINVAL; }
      ID3D12RootSignature *rs = NULL;
      HRESULT hr = ID3D12Device14_CreateRootSignatureFromSubobjectInLibrary(
         (ID3D12Device14 *)(uintptr_t)dev_h, nmask, bp, (SIZE_T)bsz, name,
         &IID_ID3D12RootSignature, (void **)&rs);
      *out_hr = (int64_t)hr;
      uint64_t h = (uint64_t)(uintptr_t)rs;
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &h, 8);
      arena_free(&ar);
      return 0;
   }
   case D3D12_OP_CREATE_PSO_STREAM: {
      if (blen < 8U) return -EINVAL;
      uint64_t dev_h; memcpy(&dev_h, body, 8);
      struct d3d12_rbuf r; struct d3d12_arena ar;
      rbuf_init(&r, body + 8, blen - 8); arena_init(&ar);
      D3D12_PIPELINE_STATE_STREAM_DESC sd;
      if (!ser_unpack_pso_stream(&r, &ar, &sd)) { arena_free(&ar); *out_hr = (int64_t)E_INVALIDARG; return 0; }
      ID3D12PipelineState *pso = NULL;
      nv_vkd_pso_compile_begin(1U);
      HRESULT hr = ID3D12Device14_CreatePipelineState(
         (ID3D12Device14 *)(uintptr_t)dev_h, &sd, &IID_ID3D12PipelineState, (void **)&pso);
      nv_vkd_pso_compile_end(1U);
      *out_hr = (int64_t)hr;
      uint64_t h = (uint64_t)(uintptr_t)pso;
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &h, 8);
      arena_free(&ar);
      return 0;
   }
   case D3D12_OP_PSO_GET_CACHED_BLOB: {
      if (blen < 8U) return -EINVAL;
      uint64_t ph; memcpy(&ph, body, 8);
      ID3D12PipelineState *pso = pso_ptr(ph);
      if (!pso) { *out_hr = (int64_t)E_INVALIDARG; return 0; }
      ID3DBlob *blob = NULL;
      HRESULT hr = ID3D12PipelineState_GetCachedBlob(pso, &blob);
      *out_hr = (int64_t)hr;
      if (SUCCEEDED(hr) && blob) {
         SIZE_T bsz = ID3D10Blob_GetBufferSize(blob);
         uint8_t *rp = alloc_resp((uint32_t)bsz, out_resp, out_rlen);
         if (rp && bsz) memcpy(rp, ID3D10Blob_GetBufferPointer(blob), bsz);
         ID3D10Blob_Release(blob);
      }
      return 0;
   }
   case D3D12_OP_CREATE_HEAP: {
      if (blen < sizeof(struct d3d12_w_create_heap_req)) return -EINVAL;
      const struct d3d12_w_create_heap_req *rq = (const struct d3d12_w_create_heap_req *)body;
      D3D12_HEAP_DESC hd;
      memset(&hd, 0, sizeof(hd));
      hd.SizeInBytes = rq->size_in_bytes;
      hd.Properties.Type = (D3D12_HEAP_TYPE)rq->heap_type;
      hd.Properties.CPUPageProperty = (D3D12_CPU_PAGE_PROPERTY)rq->cpu_page_prop;
      hd.Properties.MemoryPoolPreference = (D3D12_MEMORY_POOL)rq->mem_pool_pref;
      hd.Properties.CreationNodeMask = rq->creation_node_mask;
      hd.Properties.VisibleNodeMask = rq->visible_node_mask;
      hd.Alignment = rq->alignment;
      hd.Flags = (D3D12_HEAP_FLAGS)rq->heap_flags;
      ID3D12Device14 *dev = (ID3D12Device14 *)(uintptr_t)rq->dev_handle;
      ID3D12Heap1 *heap = NULL;
      HRESULT hr = ID3D12Device14_CreateHeap(dev, &hd, &IID_ID3D12Heap1, (void **)&heap);
      *out_hr = (int64_t)hr;
      struct d3d12_w_create_heap_resp *rp = (struct d3d12_w_create_heap_resp *)
         alloc_resp(sizeof(*rp), out_resp, out_rlen);
      if (rp) {
         rp->heap_handle = (uint64_t)(uintptr_t)heap;
         rp->base_gpu_va = 0ULL;
         rp->base_gram_off = UINT64_MAX;
         bool is_cpu_vis = (hd.Properties.Type == D3D12_HEAP_TYPE_UPLOAD ||
                            hd.Properties.Type == D3D12_HEAP_TYPE_READBACK ||
                            (hd.Properties.Type == D3D12_HEAP_TYPE_CUSTOM &&
                             hd.Properties.CPUPageProperty != D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE));
         if (SUCCEEDED(hr) && heap &&
             !(hd.Flags & D3D12_HEAP_FLAG_DENY_BUFFERS) && hd.SizeInBytes >= 256ULL) {
            D3D12_RESOURCE_DESC pd;
            memset(&pd, 0, sizeof(pd));
            pd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            pd.Width = 256ULL;
            pd.Height = 1U;
            pd.DepthOrArraySize = 1U;
            pd.MipLevels = 1U;
            pd.Format = DXGI_FORMAT_UNKNOWN;
            pd.SampleDesc.Count = 1U;
            pd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            D3D12_RESOURCE_STATES pstate = D3D12_RESOURCE_STATE_COMMON;
            if (hd.Properties.Type == D3D12_HEAP_TYPE_UPLOAD) pstate = D3D12_RESOURCE_STATE_GENERIC_READ;
            else if (hd.Properties.Type == D3D12_HEAP_TYPE_READBACK) pstate = D3D12_RESOURCE_STATE_COPY_DEST;
            ID3D12Resource *pres = NULL;
            if (SUCCEEDED(ID3D12Device14_CreatePlacedResource(dev, (ID3D12Heap *)heap, 0, &pd,
                  pstate, NULL, &IID_ID3D12Resource, (void **)&pres)) && pres) {
               rp->base_gpu_va = ID3D12Resource_GetGPUVirtualAddress(pres);
               if (is_cpu_vis) {
                  void *mp = NULL;
                  if (SUCCEEDED(ID3D12Resource_Map(pres, 0, NULL, &mp)) && mp) {
                     uint64_t goff = UINT64_MAX;
                     if (nv_vkd_cma_ptr_to_gram_off(mp, &goff)) rp->base_gram_off = goff;
                     ID3D12Resource_Unmap(pres, 0, NULL);
                  }
               }
               ID3D12Resource_Release(pres);
            }
         }
      }
      return 0;
   }
   case D3D12_OP_CREATE_COMMITTED_EX: {
      if (blen < sizeof(struct d3d12_w_create_committed_ex_req) + sizeof(D3D12_RESOURCE_DESC1)) return -EINVAL;
      const struct d3d12_w_create_committed_ex_req *rq = (const struct d3d12_w_create_committed_ex_req *)body;
      D3D12_HEAP_PROPERTIES hp = {
         (D3D12_HEAP_TYPE)rq->heap_type, (D3D12_CPU_PAGE_PROPERTY)rq->cpu_page_prop,
         (D3D12_MEMORY_POOL)rq->mem_pool_pref, rq->creation_node_mask, rq->visible_node_mask
      };
      D3D12_RESOURCE_DESC1 rd1;
      memcpy(&rd1, body + sizeof(*rq), sizeof(rd1));
      const DXGI_FORMAT *cf = (rq->num_castable_fmts &&
         sizeof(*rq) + sizeof(rd1) + (size_t)rq->num_castable_fmts * 4U <= blen)
         ? (const DXGI_FORMAT *)(body + sizeof(*rq) + sizeof(rd1)) : NULL;
      D3D12_CLEAR_VALUE cv;
      memset(&cv, 0, sizeof(cv));
      if (rq->has_clear) {
         cv.Format = (DXGI_FORMAT)rq->clear_format;
         memcpy(cv.Color, rq->clear_color, 16);
         if (rq->has_clear == 2U) { cv.DepthStencil.Depth = rq->clear_color[0]; cv.DepthStencil.Stencil = rq->clear_stencil; }
      }
      ID3D12Device14 *dev = (ID3D12Device14 *)(uintptr_t)rq->dev_handle;
      ID3D12Resource *res = NULL;
      HRESULT hr;
      if (rq->api_ver >= 3U) {
         hr = ID3D12Device14_CreateCommittedResource3(dev, &hp, (D3D12_HEAP_FLAGS)rq->heap_flags, &rd1,
            (D3D12_BARRIER_LAYOUT)rq->initial_state, rq->has_clear ? &cv : NULL, NULL,
            cf ? rq->num_castable_fmts : 0, cf, &IID_ID3D12Resource, (void **)&res);
      } else if (rq->api_ver == 2U) {
         hr = ID3D12Device14_CreateCommittedResource2(dev, &hp, (D3D12_HEAP_FLAGS)rq->heap_flags, &rd1,
            (D3D12_RESOURCE_STATES)rq->initial_state, rq->has_clear ? &cv : NULL, NULL,
            &IID_ID3D12Resource, (void **)&res);
      } else {
         D3D12_RESOURCE_DESC rd0; memcpy(&rd0, &rd1, sizeof(rd0));
         hr = ID3D12Device14_CreateCommittedResource(dev, &hp, (D3D12_HEAP_FLAGS)rq->heap_flags, &rd0,
            (D3D12_RESOURCE_STATES)rq->initial_state, rq->has_clear ? &cv : NULL,
            &IID_ID3D12Resource, (void **)&res);
      }
      *out_hr = (int64_t)hr;
      if (SUCCEEDED(hr) && res) {
         struct d3d12_w_create_res_resp *rp = (struct d3d12_w_create_res_resp *)
            alloc_resp(sizeof(*rp), out_resp, out_rlen);
         if (!rp) return -ENOMEM;
         memset(rp, 0, sizeof(*rp));
         rp->res_handle = (uint64_t)(uintptr_t)res;
         D3D12_RESOURCE_DESC actual = ID3D12Resource_GetDesc(res);
         res_desc_to_w(&actual, &rp->actual_desc);
         rp->gpu_va = (actual.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
            ? ID3D12Resource_GetGPUVirtualAddress(res) : 0ULL;
         rp->map_gram_off = UINT64_MAX;
         rp->map_size = actual.Width;
         if (hp.Type == D3D12_HEAP_TYPE_UPLOAD || hp.Type == D3D12_HEAP_TYPE_READBACK ||
             (hp.Type == D3D12_HEAP_TYPE_CUSTOM && hp.CPUPageProperty != D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE)) {
            void *mp = NULL;
            if (SUCCEEDED(ID3D12Resource_Map(res, 0, NULL, &mp)) && mp) {
               uint64_t goff = UINT64_MAX;
               if (nv_vkd_cma_ptr_to_gram_off(mp, &goff)) rp->map_gram_off = goff;
               if (hp.Type == D3D12_HEAP_TYPE_UPLOAD && rp->gpu_va)
                  up_track_add(rq->dev_handle, rp->res_handle, rp->gpu_va, actual.Width, mp);
            }
         }
      }
      return 0;
   }
   case D3D12_OP_CREATE_PLACED_RES: {
      if (blen < sizeof(struct d3d12_w_create_placed_res_req) + sizeof(D3D12_RESOURCE_DESC1)) return -EINVAL;
      const struct d3d12_w_create_placed_res_req *rq = (const struct d3d12_w_create_placed_res_req *)body;
      D3D12_RESOURCE_DESC1 rd1;
      memcpy(&rd1, body + sizeof(*rq), sizeof(rd1));
      const DXGI_FORMAT *cf = (rq->num_castable_fmts &&
         sizeof(*rq) + sizeof(rd1) + (size_t)rq->num_castable_fmts * 4U <= blen)
         ? (const DXGI_FORMAT *)(body + sizeof(*rq) + sizeof(rd1)) : NULL;
      D3D12_CLEAR_VALUE cv;
      memset(&cv, 0, sizeof(cv));
      if (rq->has_clear) {
         cv.Format = (DXGI_FORMAT)rq->clear_format;
         memcpy(cv.Color, rq->clear_color, 16);
         if (rq->has_clear == 2U) { cv.DepthStencil.Depth = rq->clear_color[0]; cv.DepthStencil.Stencil = rq->clear_stencil; }
      }
      ID3D12Device14 *dev = (ID3D12Device14 *)(uintptr_t)rq->dev_handle;
      ID3D12Heap *heap = (ID3D12Heap *)(uintptr_t)rq->heap_handle;
      ID3D12Resource *res = NULL;
      HRESULT hr;
      if (rq->api_ver >= 2U) {
         hr = ID3D12Device14_CreatePlacedResource2(dev, heap, rq->heap_offset, &rd1,
            (D3D12_BARRIER_LAYOUT)rq->initial_state, rq->has_clear ? &cv : NULL,
            cf ? rq->num_castable_fmts : 0, cf, &IID_ID3D12Resource, (void **)&res);
      } else if (rq->api_ver == 1U) {
         hr = ID3D12Device14_CreatePlacedResource1(dev, heap, rq->heap_offset, &rd1,
            (D3D12_RESOURCE_STATES)rq->initial_state, rq->has_clear ? &cv : NULL,
            &IID_ID3D12Resource, (void **)&res);
      } else {
         D3D12_RESOURCE_DESC rd0;
         memcpy(&rd0, &rd1, sizeof(rd0));
         hr = ID3D12Device14_CreatePlacedResource(dev, heap, rq->heap_offset, &rd0,
            (D3D12_RESOURCE_STATES)rq->initial_state, rq->has_clear ? &cv : NULL,
            &IID_ID3D12Resource, (void **)&res);
      }
      *out_hr = (int64_t)hr;
      if (SUCCEEDED(hr) && res) {
         struct d3d12_w_create_res_resp *rp = (struct d3d12_w_create_res_resp *)
            alloc_resp(sizeof(*rp), out_resp, out_rlen);
         if (!rp) return -ENOMEM;
         memset(rp, 0, sizeof(*rp));
         rp->res_handle = (uint64_t)(uintptr_t)res;
         D3D12_RESOURCE_DESC actual = ID3D12Resource_GetDesc(res);
         res_desc_to_w(&actual, &rp->actual_desc);
         rp->gpu_va = (actual.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
            ? ID3D12Resource_GetGPUVirtualAddress(res) : 0ULL;
         rp->map_gram_off = UINT64_MAX;
         rp->map_size = actual.Width;
         D3D12_HEAP_DESC hd = ID3D12Heap_GetDesc(heap);
         if (hd.Properties.Type == D3D12_HEAP_TYPE_UPLOAD ||
             hd.Properties.Type == D3D12_HEAP_TYPE_READBACK ||
             (hd.Properties.Type == D3D12_HEAP_TYPE_CUSTOM &&
              hd.Properties.CPUPageProperty != D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE)) {
            void *mp = NULL;
            if (SUCCEEDED(ID3D12Resource_Map(res, 0, NULL, &mp)) && mp) {
               uint64_t goff = UINT64_MAX;
               if (nv_vkd_cma_ptr_to_gram_off(mp, &goff)) rp->map_gram_off = goff;
               if (hd.Properties.Type == D3D12_HEAP_TYPE_UPLOAD && rp->gpu_va)
                  up_track_add(rq->dev_handle, rp->res_handle, rp->gpu_va, actual.Width, mp);
            }
         }
      }
      return 0;
   }
   case D3D12_OP_CREATE_RESERVED_RES: {
      if (blen < sizeof(struct d3d12_w_create_reserved_res_req) + sizeof(D3D12_RESOURCE_DESC1)) return -EINVAL;
      const struct d3d12_w_create_reserved_res_req *rq = (const struct d3d12_w_create_reserved_res_req *)body;
      D3D12_RESOURCE_DESC1 rd1;
      memcpy(&rd1, body + sizeof(*rq), sizeof(rd1));
      const DXGI_FORMAT *cf = (rq->num_castable_fmts &&
         sizeof(*rq) + sizeof(rd1) + (size_t)rq->num_castable_fmts * 4U <= blen)
         ? (const DXGI_FORMAT *)(body + sizeof(*rq) + sizeof(rd1)) : NULL;
      D3D12_CLEAR_VALUE cv;
      memset(&cv, 0, sizeof(cv));
      if (rq->has_clear) {
         cv.Format = (DXGI_FORMAT)rq->clear_format;
         memcpy(cv.Color, rq->clear_color, 16);
         if (rq->has_clear == 2U) { cv.DepthStencil.Depth = rq->clear_color[0]; cv.DepthStencil.Stencil = rq->clear_stencil; }
      }
      ID3D12Device14 *dev = (ID3D12Device14 *)(uintptr_t)rq->dev_handle;
      ID3D12Resource *res = NULL;
      HRESULT hr;
      if (rq->api_ver >= 2U) {
         D3D12_RESOURCE_DESC rd0; memcpy(&rd0, &rd1, sizeof(rd0));
         hr = ID3D12Device14_CreateReservedResource2(dev, &rd0,
            (D3D12_BARRIER_LAYOUT)rq->initial_state, rq->has_clear ? &cv : NULL, NULL,
            cf ? rq->num_castable_fmts : 0, cf, &IID_ID3D12Resource, (void **)&res);
      } else {
         D3D12_RESOURCE_DESC rd0; memcpy(&rd0, &rd1, sizeof(rd0));
         hr = ID3D12Device14_CreateReservedResource(dev, &rd0,
            (D3D12_RESOURCE_STATES)rq->initial_state, rq->has_clear ? &cv : NULL,
            &IID_ID3D12Resource, (void **)&res);
      }
      *out_hr = (int64_t)hr;
      if (SUCCEEDED(hr) && res) {
         struct d3d12_w_create_res_resp *rp = (struct d3d12_w_create_res_resp *)
            alloc_resp(sizeof(*rp), out_resp, out_rlen);
         if (!rp) return -ENOMEM;
         memset(rp, 0, sizeof(*rp));
         rp->res_handle = (uint64_t)(uintptr_t)res;
         D3D12_RESOURCE_DESC actual = ID3D12Resource_GetDesc(res);
         res_desc_to_w(&actual, &rp->actual_desc);
         rp->gpu_va = (actual.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
            ? ID3D12Resource_GetGPUVirtualAddress(res) : 0ULL;
         rp->map_gram_off = UINT64_MAX;
         rp->map_size = actual.Width;
      }
      return 0;
   }
   case D3D12_OP_CREATE_QUERY_HEAP: {
      if (blen < sizeof(struct d3d12_w_create_qheap_req)) return -EINVAL;
      const struct d3d12_w_create_qheap_req *rq = (const struct d3d12_w_create_qheap_req *)body;
      D3D12_QUERY_HEAP_DESC qd = { (D3D12_QUERY_HEAP_TYPE)rq->type, rq->count, rq->node_mask };
      ID3D12QueryHeap *qh = NULL;
      HRESULT hr = ID3D12Device14_CreateQueryHeap(
         (ID3D12Device14 *)(uintptr_t)rq->dev_handle, &qd, &IID_ID3D12QueryHeap, (void **)&qh);
      *out_hr = (int64_t)hr;
      uint64_t h = (uint64_t)(uintptr_t)qh;
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &h, 8);
      return 0;
   }
   case D3D12_OP_CREATE_CMD_SIG: {
      if (blen < sizeof(struct d3d12_w_create_cmd_sig_req)) return -EINVAL;
      const struct d3d12_w_create_cmd_sig_req *rq = (const struct d3d12_w_create_cmd_sig_req *)body;
      if (sizeof(*rq) + (size_t)rq->num_args * sizeof(D3D12_INDIRECT_ARGUMENT_DESC) > blen) return -EINVAL;
      D3D12_COMMAND_SIGNATURE_DESC csd = {
         rq->byte_stride, rq->num_args,
         rq->num_args ? (const D3D12_INDIRECT_ARGUMENT_DESC *)(body + sizeof(*rq)) : NULL,
         rq->node_mask
      };
      ID3D12CommandSignature *cs = NULL;
      HRESULT hr = ID3D12Device14_CreateCommandSignature(
         (ID3D12Device14 *)(uintptr_t)rq->dev_handle, &csd,
         (ID3D12RootSignature *)(uintptr_t)rq->root_sig_handle,
         &IID_ID3D12CommandSignature, (void **)&cs);
      *out_hr = (int64_t)hr;
      uint64_t h = (uint64_t)(uintptr_t)cs;
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &h, 8);
      return 0;
   }
   case D3D12_OP_GET_COPYABLE_FP: {
      if (blen < sizeof(struct d3d12_w_get_copyable_fp_req) + sizeof(D3D12_RESOURCE_DESC1)) return -EINVAL;
      const struct d3d12_w_get_copyable_fp_req *rq = (const struct d3d12_w_get_copyable_fp_req *)body;
      D3D12_RESOURCE_DESC1 rd1;
      memcpy(&rd1, body + sizeof(*rq), sizeof(rd1));
      uint32_t n = rq->num_subres;
      size_t l_sz = rq->want_layouts ? (size_t)n * sizeof(D3D12_PLACED_SUBRESOURCE_FOOTPRINT) : 0;
      size_t r_sz = rq->want_num_rows ? (size_t)n * sizeof(UINT) : 0;
      size_t s_sz = rq->want_row_sizes ? (size_t)n * sizeof(UINT64) : 0;
      uint8_t *rp = alloc_resp((uint32_t)(8U + l_sz + r_sz + s_sz), out_resp, out_rlen);
      if (!rp) return -ENOMEM;
      UINT64 total = 0;
      D3D12_PLACED_SUBRESOURCE_FOOTPRINT *layouts = l_sz ? (D3D12_PLACED_SUBRESOURCE_FOOTPRINT *)(rp + 8U) : NULL;
      UINT *nrows = r_sz ? (UINT *)(rp + 8U + l_sz) : NULL;
      UINT64 *rszs = s_sz ? (UINT64 *)(rp + 8U + l_sz + r_sz) : NULL;
      ID3D12Device14_GetCopyableFootprints1(
         (ID3D12Device14 *)(uintptr_t)rq->dev_handle, &rd1,
         rq->first_subres, n, rq->base_offset, layouts, nrows, rszs, &total);
      memcpy(rp, &total, 8);
      return 0;
   }
   case D3D12_OP_GET_RES_ALLOC_INFO: {
      if (blen < sizeof(struct d3d12_w_get_alloc_info_req)) return -EINVAL;
      const struct d3d12_w_get_alloc_info_req *rq = (const struct d3d12_w_get_alloc_info_req *)body;
      uint32_t n = rq->num_descs;
      if (sizeof(*rq) + (size_t)n * sizeof(D3D12_RESOURCE_DESC1) > blen) return -EINVAL;
      const D3D12_RESOURCE_DESC1 *descs = (const D3D12_RESOURCE_DESC1 *)(body + sizeof(*rq));
      size_t i1_sz = rq->want_info1 ? (size_t)n * sizeof(D3D12_RESOURCE_ALLOCATION_INFO1) : 0;
      uint8_t *rp = alloc_resp((uint32_t)(sizeof(D3D12_RESOURCE_ALLOCATION_INFO) + i1_sz), out_resp, out_rlen);
      if (!rp) return -ENOMEM;
      D3D12_RESOURCE_ALLOCATION_INFO1 *i1 = i1_sz ? (D3D12_RESOURCE_ALLOCATION_INFO1 *)(rp + sizeof(D3D12_RESOURCE_ALLOCATION_INFO)) : NULL;
      D3D12_RESOURCE_ALLOCATION_INFO info = ID3D12Device14_GetResourceAllocationInfo2(
         (ID3D12Device14 *)(uintptr_t)rq->dev_handle, rq->visible_mask, n, descs, i1);
      memcpy(rp, &info, sizeof(info));
      return 0;
   }
   case D3D12_OP_GET_RES_ALLOC_INFO3: {
      struct d3d12_rbuf r; struct d3d12_arena ar;
      rbuf_init(&r, body, blen); arena_init(&ar);
      uint64_t dev_h = rbuf_u64(&r);
      uint32_t vm = rbuf_u32(&r), n = rbuf_u32(&r), want_i1 = rbuf_u32(&r), has_cf = rbuf_u32(&r);
      if (r.err) { arena_free(&ar); return -EINVAL; }
      D3D12_RESOURCE_DESC1 *descs = n ? (D3D12_RESOURCE_DESC1 *)arena_alloc(&ar, (size_t)n * sizeof(*descs)) : NULL;
      if (n && (!descs || !rbuf_bytes(&r, descs, (size_t)n * sizeof(*descs)))) { arena_free(&ar); return -EINVAL; }
      UINT32 *ncf = NULL;
      const DXGI_FORMAT **cf_ptrs = NULL;
      if (has_cf && n) {
         ncf = (UINT32 *)arena_alloc(&ar, (size_t)n * sizeof(UINT32));
         cf_ptrs = (const DXGI_FORMAT **)arena_alloc(&ar, (size_t)n * sizeof(const DXGI_FORMAT *));
         if (!ncf || !cf_ptrs || !rbuf_bytes(&r, ncf, (size_t)n * sizeof(UINT32))) { arena_free(&ar); return -EINVAL; }
         for (uint32_t i = 0; i < n; i++) {
            uint32_t cnt = rbuf_u32(&r);
            if (r.err) { arena_free(&ar); return -EINVAL; }
            if (cnt) {
               DXGI_FORMAT *fmts = (DXGI_FORMAT *)arena_alloc(&ar, (size_t)cnt * sizeof(DXGI_FORMAT));
               if (!fmts || !rbuf_bytes(&r, fmts, (size_t)cnt * sizeof(DXGI_FORMAT))) { arena_free(&ar); return -EINVAL; }
               cf_ptrs[i] = fmts;
               ncf[i] = cnt;
            } else {
               cf_ptrs[i] = NULL;
               ncf[i] = 0;
            }
         }
      }
      size_t i1_sz = want_i1 ? (size_t)n * sizeof(D3D12_RESOURCE_ALLOCATION_INFO1) : 0;
      uint8_t *rp = alloc_resp((uint32_t)(sizeof(D3D12_RESOURCE_ALLOCATION_INFO) + i1_sz), out_resp, out_rlen);
      if (!rp) { arena_free(&ar); return -ENOMEM; }
      D3D12_RESOURCE_ALLOCATION_INFO1 *i1 = i1_sz ? (D3D12_RESOURCE_ALLOCATION_INFO1 *)(rp + sizeof(D3D12_RESOURCE_ALLOCATION_INFO)) : NULL;
      D3D12_RESOURCE_ALLOCATION_INFO info = ID3D12Device14_GetResourceAllocationInfo3(
         (ID3D12Device14 *)(uintptr_t)dev_h, vm, n, descs, ncf, cf_ptrs, i1);
      memcpy(rp, &info, sizeof(info));
      arena_free(&ar);
      return 0;
   }
   case D3D12_OP_GET_CUSTOM_HEAP_PROPS: {
      if (blen < 16U) return -EINVAL;
      uint64_t dev_h; uint32_t nm, ht;
      memcpy(&dev_h, body, 8); memcpy(&nm, body + 8, 4); memcpy(&ht, body + 12, 4);
      D3D12_HEAP_PROPERTIES hp = ID3D12Device14_GetCustomHeapProperties(
         (ID3D12Device14 *)(uintptr_t)dev_h, nm, (D3D12_HEAP_TYPE)ht);
      uint8_t *rp = alloc_resp((uint32_t)sizeof(hp), out_resp, out_rlen);
      if (rp) memcpy(rp, &hp, sizeof(hp));
      return 0;
   }
   case D3D12_OP_DEV_GET_REMOVED_REASON: {
      if (blen < 8U) return -EINVAL;
      uint64_t dev_h; memcpy(&dev_h, body, 8);
      *out_hr = (int64_t)ID3D12Device14_GetDeviceRemovedReason((ID3D12Device14 *)(uintptr_t)dev_h);
      return 0;
   }
   case D3D12_OP_GET_RES_TILING: {
      if (blen < 24U) return -EINVAL;
      uint64_t dev_h, res_h; uint32_t num_sub, first_sub;
      memcpy(&dev_h, body, 8); memcpy(&res_h, body + 8, 8);
      memcpy(&num_sub, body + 16, 4); memcpy(&first_sub, body + 20, 4);
      UINT total_tiles = 0, out_num = num_sub;
      D3D12_PACKED_MIP_INFO pm; D3D12_TILE_SHAPE ts;
      memset(&pm, 0, sizeof(pm)); memset(&ts, 0, sizeof(ts));
      size_t tsz = (size_t)num_sub * sizeof(D3D12_SUBRESOURCE_TILING);
      uint8_t *rp = alloc_resp((uint32_t)(8U + sizeof(pm) + sizeof(ts) + tsz), out_resp, out_rlen);
      if (!rp) return -ENOMEM;
      D3D12_SUBRESOURCE_TILING *til = num_sub ? (D3D12_SUBRESOURCE_TILING *)(rp + 8U + sizeof(pm) + sizeof(ts)) : NULL;
      ID3D12Device14_GetResourceTiling(
         (ID3D12Device14 *)(uintptr_t)dev_h, res_ptr(res_h),
         &total_tiles, &pm, &ts, &out_num, first_sub, til);
      memcpy(rp, &total_tiles, 4); memcpy(rp + 4, &out_num, 4);
      memcpy(rp + 8, &pm, sizeof(pm)); memcpy(rp + 8 + sizeof(pm), &ts, sizeof(ts));
      return 0;
   }
   case D3D12_OP_CREATE_STATE_OBJ:
   case D3D12_OP_ADD_TO_STATE_OBJ: {
      bool is_add = (op == D3D12_OP_ADD_TO_STATE_OBJ);
      size_t hdr_sz = is_add ? 16U : 8U;
      if (blen < hdr_sz) return -EINVAL;
      uint64_t dev_h, base_so = 0;
      memcpy(&dev_h, body, 8);
      if (is_add) memcpy(&base_so, body + 8, 8);
      struct d3d12_rbuf r; struct d3d12_arena ar;
      rbuf_init(&r, body + hdr_sz, blen - hdr_sz); arena_init(&ar);
      D3D12_STATE_OBJECT_DESC desc;
      if (!ser_unpack_state_object(&r, &ar, &desc)) { arena_free(&ar); *out_hr = (int64_t)E_INVALIDARG; return 0; }
      ID3D12StateObject *so = NULL;
      nv_vkd_pso_compile_begin(1U);
      HRESULT hr = is_add
         ? ID3D12Device14_AddToStateObject((ID3D12Device14 *)(uintptr_t)dev_h, &desc,
              (ID3D12StateObject *)(uintptr_t)base_so, &IID_ID3D12StateObject, (void **)&so)
         : ID3D12Device14_CreateStateObject((ID3D12Device14 *)(uintptr_t)dev_h, &desc,
              &IID_ID3D12StateObject, (void **)&so);
      nv_vkd_pso_compile_end(1U);
      *out_hr = (int64_t)hr;
      uint64_t out_hs[2] = { (uint64_t)(uintptr_t)so, 0ULL };
      if (SUCCEEDED(hr) && so) {
         ID3D12StateObjectProperties *sop = NULL;
         if (SUCCEEDED(ID3D12StateObject_QueryInterface(so, &IID_ID3D12StateObjectProperties, (void **)&sop)))
            out_hs[1] = (uint64_t)(uintptr_t)sop;
      }
      uint8_t *rp = alloc_resp(16, out_resp, out_rlen);
      if (rp) memcpy(rp, out_hs, 16);
      arena_free(&ar);
      return 0;
   }
   case D3D12_OP_SO_GET_SHADER_ID: {
      struct d3d12_rbuf r; struct d3d12_arena ar;
      rbuf_init(&r, body, blen); arena_init(&ar);
      uint64_t sop_h = rbuf_u64(&r);
      const WCHAR *name = rbuf_wstr(&r, &ar);
      void *id = (!r.err && sop_h && name)
         ? ID3D12StateObjectProperties_GetShaderIdentifier((ID3D12StateObjectProperties *)(uintptr_t)sop_h, name) : NULL;
      if (id) {
         uint8_t *rp = alloc_resp(D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES, out_resp, out_rlen);
         if (rp) memcpy(rp, id, D3D12_SHADER_IDENTIFIER_SIZE_IN_BYTES);
      }
      arena_free(&ar);
      return 0;
   }
   case D3D12_OP_SO_GET_STACK_SIZE: {
      struct d3d12_rbuf r; struct d3d12_arena ar;
      rbuf_init(&r, body, blen); arena_init(&ar);
      uint64_t sop_h = rbuf_u64(&r);
      const WCHAR *name = rbuf_wstr(&r, &ar);
      UINT64 sz = (!r.err && sop_h && name)
         ? ID3D12StateObjectProperties_GetShaderStackSize((ID3D12StateObjectProperties *)(uintptr_t)sop_h, name) : 0;
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &sz, 8);
      arena_free(&ar);
      return 0;
   }
   case D3D12_OP_SO_SET_STACK_SIZE: {
      if (blen < 16U) return -EINVAL;
      uint64_t sop_h, sz; memcpy(&sop_h, body, 8); memcpy(&sz, body + 8, 8);
      if (sop_h) ID3D12StateObjectProperties_SetPipelineStackSize((ID3D12StateObjectProperties *)(uintptr_t)sop_h, sz);
      return 0;
   }
   case D3D12_OP_SO_GET_PIPE_STACK: {
      if (blen < 8U) return -EINVAL;
      uint64_t sop_h; memcpy(&sop_h, body, 8);
      UINT64 sz = sop_h ? ID3D12StateObjectProperties_GetPipelineStackSize((ID3D12StateObjectProperties *)(uintptr_t)sop_h) : 0;
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &sz, 8);
      return 0;
   }
   case D3D12_OP_GET_RTAS_PREBUILD: {
      if (blen < 8U) return -EINVAL;
      uint64_t dev_h; memcpy(&dev_h, body, 8);
      struct d3d12_rbuf r; struct d3d12_arena ar;
      rbuf_init(&r, body + 8, blen - 8); arena_init(&ar);
      D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS in;
      if (!ser_unpack_rtas_inputs(&r, &ar, &in)) { arena_free(&ar); return -EINVAL; }
      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info;
      memset(&info, 0, sizeof(info));
      ID3D12Device14_GetRaytracingAccelerationStructurePrebuildInfo((ID3D12Device14 *)(uintptr_t)dev_h, &in, &info);
      uint8_t *rp = alloc_resp((uint32_t)sizeof(info), out_resp, out_rlen);
      if (rp) memcpy(rp, &info, sizeof(info));
      arena_free(&ar);
      return 0;
   }
   case D3D12_OP_QUEUE_GET_TS_FREQ: {
      if (blen < 8U) return -EINVAL;
      uint64_t qh; memcpy(&qh, body, 8);
      UINT64 freq = 0;
      *out_hr = (int64_t)ID3D12CommandQueue_GetTimestampFrequency((ID3D12CommandQueue *)(uintptr_t)qh, &freq);
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &freq, 8);
      return 0;
   }
   case D3D12_OP_QUEUE_GET_CLOCK_CAL: {
      if (blen < 8U) return -EINVAL;
      uint64_t qh; memcpy(&qh, body, 8);
      UINT64 ts[2] = { 0, 0 };
      *out_hr = (int64_t)ID3D12CommandQueue_GetClockCalibration((ID3D12CommandQueue *)(uintptr_t)qh, &ts[0], &ts[1]);
      uint8_t *rp = alloc_resp(16, out_resp, out_rlen);
      if (rp) memcpy(rp, ts, 16);
      return 0;
   }
   case D3D12_OP_QUEUE_UPDATE_TILES: {
      struct d3d12_rbuf r; struct d3d12_arena ar;
      rbuf_init(&r, body, blen); arena_init(&ar);
      uint64_t qh = rbuf_u64(&r), resh = rbuf_u64(&r), heaph = rbuf_u64(&r);
      uint32_t nreg = rbuf_u32(&r), nrng = rbuf_u32(&r), fl = rbuf_u32(&r), mask = rbuf_u32(&r);
      const D3D12_TILED_RESOURCE_COORDINATE *coords = (mask & 1U) ? (const D3D12_TILED_RESOURCE_COORDINATE *)rbuf_ptr(&r, (size_t)nreg * sizeof(*coords)) : NULL;
      const D3D12_TILE_REGION_SIZE *rszs = (mask & 2U) ? (const D3D12_TILE_REGION_SIZE *)rbuf_ptr(&r, (size_t)nreg * sizeof(*rszs)) : NULL;
      const D3D12_TILE_RANGE_FLAGS *rfls = (mask & 4U) ? (const D3D12_TILE_RANGE_FLAGS *)rbuf_ptr(&r, (size_t)nrng * sizeof(*rfls)) : NULL;
      const UINT *hoffs = (mask & 8U) ? (const UINT *)rbuf_ptr(&r, (size_t)nrng * sizeof(UINT)) : NULL;
      const UINT *rcnts = (mask & 16U) ? (const UINT *)rbuf_ptr(&r, (size_t)nrng * sizeof(UINT)) : NULL;
      if (!r.err) {
         ID3D12CommandQueue_UpdateTileMappings((ID3D12CommandQueue *)(uintptr_t)qh,
            res_ptr(resh), nreg, coords, rszs,
            (ID3D12Heap *)(uintptr_t)heaph, nrng, rfls, hoffs, rcnts, (D3D12_TILE_MAPPING_FLAGS)fl);
      }
      arena_free(&ar);
      return 0;
   }
   case D3D12_OP_QUEUE_COPY_TILES: {
      if (blen < 24U + 2 * sizeof(D3D12_TILED_RESOURCE_COORDINATE) + sizeof(D3D12_TILE_REGION_SIZE) + 4U) return -EINVAL;
      size_t o = 0;
      uint64_t qh, dst, src; uint32_t fl;
      D3D12_TILED_RESOURCE_COORDINATE dc, sc; D3D12_TILE_REGION_SIZE sz;
      memcpy(&qh, body + o, 8); o += 8;
      memcpy(&dst, body + o, 8); o += 8;
      memcpy(&dc, body + o, sizeof(dc)); o += sizeof(dc);
      memcpy(&src, body + o, 8); o += 8;
      memcpy(&sc, body + o, sizeof(sc)); o += sizeof(sc);
      memcpy(&sz, body + o, sizeof(sz)); o += sizeof(sz);
      memcpy(&fl, body + o, 4);
      ID3D12CommandQueue_CopyTileMappings((ID3D12CommandQueue *)(uintptr_t)qh,
         res_ptr(dst), &dc, res_ptr(src), &sc, &sz, (D3D12_TILE_MAPPING_FLAGS)fl);
      return 0;
   }
   case D3D12_OP_CREATE_PIPE_LIB: {
      if (blen < 16U) return -EINVAL;
      uint64_t dev_h, bsz; memcpy(&dev_h, body, 8); memcpy(&bsz, body + 8, 8);
      if (16U + bsz > blen) return -EINVAL;
      ID3D12PipelineLibrary1 *pl = NULL;
      HRESULT hr = ID3D12Device14_CreatePipelineLibrary(
         (ID3D12Device14 *)(uintptr_t)dev_h, bsz ? (body + 16U) : NULL, (SIZE_T)bsz,
         &IID_ID3D12PipelineLibrary1, (void **)&pl);
      *out_hr = (int64_t)hr;
      uint64_t h = (uint64_t)(uintptr_t)pl;
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &h, 8);
      return 0;
   }
   case D3D12_OP_PLIB_STORE: {
      struct d3d12_rbuf r; struct d3d12_arena ar;
      rbuf_init(&r, body, blen); arena_init(&ar);
      uint64_t pl_h = rbuf_u64(&r), pso_h = rbuf_u64(&r);
      const WCHAR *name = rbuf_wstr(&r, &ar);
      if (r.err) { arena_free(&ar); return -EINVAL; }
      ID3D12PipelineState *pso = pso_ptr(pso_h);
      if (!pl_h || !pso) { arena_free(&ar); *out_hr = (int64_t)E_INVALIDARG; return 0; }
      *out_hr = (int64_t)ID3D12PipelineLibrary1_StorePipeline(
         (ID3D12PipelineLibrary1 *)(uintptr_t)pl_h, name, pso);
      arena_free(&ar);
      return 0;
   }
   case D3D12_OP_PLIB_LOAD_GFX: {
      struct d3d12_rbuf r; struct d3d12_arena ar;
      rbuf_init(&r, body, blen); arena_init(&ar);
      uint64_t pl_h = rbuf_u64(&r);
      const WCHAR *name = rbuf_wstr(&r, &ar);
      D3D12_GRAPHICS_PIPELINE_STATE_DESC desc;
      if (r.err || !ser_unpack_gfx_pso_desc(&r, &ar, &desc)) { arena_free(&ar); *out_hr = (int64_t)E_INVALIDARG; return 0; }
      ID3D12PipelineState *pso = NULL;
      HRESULT hr = ID3D12PipelineLibrary1_LoadGraphicsPipeline(
         (ID3D12PipelineLibrary1 *)(uintptr_t)pl_h, name, &desc, &IID_ID3D12PipelineState, (void **)&pso);
      *out_hr = (int64_t)hr;
      uint64_t h = (uint64_t)(uintptr_t)pso;
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &h, 8);
      arena_free(&ar);
      return 0;
   }
   case D3D12_OP_PLIB_LOAD_COMP: {
      struct d3d12_rbuf r; struct d3d12_arena ar;
      rbuf_init(&r, body, blen); arena_init(&ar);
      uint64_t pl_h = rbuf_u64(&r);
      const WCHAR *name = rbuf_wstr(&r, &ar);
      D3D12_COMPUTE_PIPELINE_STATE_DESC desc;
      if (r.err || !ser_unpack_comp_pso_desc(&r, &desc)) { arena_free(&ar); *out_hr = (int64_t)E_INVALIDARG; return 0; }
      ID3D12PipelineState *pso = NULL;
      HRESULT hr = ID3D12PipelineLibrary1_LoadComputePipeline(
         (ID3D12PipelineLibrary1 *)(uintptr_t)pl_h, name, &desc, &IID_ID3D12PipelineState, (void **)&pso);
      *out_hr = (int64_t)hr;
      uint64_t h = (uint64_t)(uintptr_t)pso;
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &h, 8);
      arena_free(&ar);
      return 0;
   }
   case D3D12_OP_PLIB_LOAD_STREAM: {
      struct d3d12_rbuf r; struct d3d12_arena ar;
      rbuf_init(&r, body, blen); arena_init(&ar);
      uint64_t pl_h = rbuf_u64(&r);
      const WCHAR *name = rbuf_wstr(&r, &ar);
      D3D12_PIPELINE_STATE_STREAM_DESC sd;
      if (r.err || !ser_unpack_pso_stream(&r, &ar, &sd)) { arena_free(&ar); return -EINVAL; }
      ID3D12PipelineState *pso = NULL;
      HRESULT hr = ID3D12PipelineLibrary1_LoadPipeline(
         (ID3D12PipelineLibrary1 *)(uintptr_t)pl_h, name, &sd, &IID_ID3D12PipelineState, (void **)&pso);
      *out_hr = (int64_t)hr;
      uint64_t h = (uint64_t)(uintptr_t)pso;
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &h, 8);
      arena_free(&ar);
      return 0;
   }
   case D3D12_OP_PLIB_GET_SIZE: {
      if (blen < 8U) return -EINVAL;
      uint64_t pl_h; memcpy(&pl_h, body, 8);
      uint64_t sz = (uint64_t)ID3D12PipelineLibrary1_GetSerializedSize((ID3D12PipelineLibrary1 *)(uintptr_t)pl_h);
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &sz, 8);
      return 0;
   }
   case D3D12_OP_PLIB_SERIALIZE: {
      if (blen < 16U) return -EINVAL;
      uint64_t pl_h, cap; memcpy(&pl_h, body, 8); memcpy(&cap, body + 8, 8);
      uint8_t *rp = alloc_resp((uint32_t)cap, out_resp, out_rlen);
      if (!rp) return -ENOMEM;
      *out_hr = (int64_t)ID3D12PipelineLibrary1_Serialize((ID3D12PipelineLibrary1 *)(uintptr_t)pl_h, rp, (SIZE_T)cap);
      return 0;
   }
   case D3D12_OP_RES_WRITE_SUBRES: {
      if (blen < 24U + sizeof(D3D12_BOX)) return -EINVAL;
      uint64_t rh; uint32_t sub, has_box, rpitch, dpitch;
      D3D12_BOX box;
      memcpy(&rh, body, 8); memcpy(&sub, body + 8, 4); memcpy(&has_box, body + 12, 4);
      memcpy(&rpitch, body + 16, 4); memcpy(&dpitch, body + 20, 4);
      memcpy(&box, body + 24, sizeof(box));
      const void *src = body + 24U + sizeof(box);
      *out_hr = (int64_t)ID3D12Resource_WriteToSubresource(
         res_ptr(rh), sub, has_box ? &box : NULL, src, rpitch, dpitch);
      return 0;
   }
   case D3D12_OP_RES_READ_SUBRES: {
      if (blen < 28U + sizeof(D3D12_BOX)) return -EINVAL;
      uint64_t rh; uint32_t sub, has_box, rpitch, dpitch, out_sz;
      D3D12_BOX box;
      memcpy(&rh, body, 8); memcpy(&sub, body + 8, 4); memcpy(&has_box, body + 12, 4);
      memcpy(&rpitch, body + 16, 4); memcpy(&dpitch, body + 20, 4); memcpy(&out_sz, body + 24, 4);
      memcpy(&box, body + 28, sizeof(box));
      uint8_t *rp = alloc_resp(out_sz, out_resp, out_rlen);
      if (!rp) return -ENOMEM;
      *out_hr = (int64_t)ID3D12Resource_ReadFromSubresource(
         res_ptr(rh), rp, rpitch, dpitch, sub, has_box ? &box : NULL);
      return 0;
   }

   /* ---- Milestone 4: NVIDIA / DLSS 4 / vkd3d-proton COM Extension RPCs ---- */
   case D3D12_OP_EXT_GET_SUPPORT: {
      if (blen < 12U) return -EINVAL;
      uint64_t dev_h; uint32_t ext_id;
      memcpy(&dev_h, body, 8); memcpy(&ext_id, body + 8, 4);
      uint32_t sup = 0;
      ID3D12DeviceExt5 *ext = NULL;
      if (dev_h && SUCCEEDED(IUnknown_QueryInterface((IUnknown *)(uintptr_t)dev_h, &IID_ID3D12DeviceExt5, (void **)&ext)) && ext) {
         sup = ID3D12DeviceExt5_GetExtensionSupport(ext, (D3D12_VK_EXTENSION)ext_id) ? 1U : 0U;
         ID3D12DeviceExt5_Release(ext);
      }
      uint8_t *rp = alloc_resp(4, out_resp, out_rlen);
      if (rp) memcpy(rp, &sup, 4);
      return 0;
   }
   case D3D12_OP_EXT_CREATE_CUBIN: {
      struct d3d12_rbuf r; struct d3d12_arena ar;
      rbuf_init(&r, body, blen); arena_init(&ar);
      uint64_t dev_h = rbuf_u64(&r);
      uint32_t is_ex2 = rbuf_u32(&r);
      uint32_t bx = rbuf_u32(&r), by = rbuf_u32(&r), bz = rbuf_u32(&r);
      uint32_t smem = rbuf_u32(&r), flags = rbuf_u32(&r);
      const char *name = rbuf_str(&r, &ar);
      uint64_t csz = rbuf_u64(&r);
      const uint8_t *cdata = csz ? rbuf_ptr(&r, (size_t)csz) : NULL;
      if (r.err || !dev_h || !name || !cdata) { arena_free(&ar); *out_hr = (int64_t)E_INVALIDARG; return 0; }
      ID3D12DeviceExt5 *ext = NULL;
      HRESULT hr = IUnknown_QueryInterface((IUnknown *)(uintptr_t)dev_h, &IID_ID3D12DeviceExt5, (void **)&ext);
      D3D12_CUBIN_DATA_HANDLE *ch = NULL;
      if (SUCCEEDED(hr) && ext) {
         if (is_ex2) {
            D3D12_CREATE_CUBIN_SHADER_PARAMS p;
            memset(&p, 0, sizeof(p));
            p.pCubin = cdata; p.size = (UINT32)csz;
            p.blockX = bx; p.blockY = by; p.blockZ = bz;
            p.dynSharedMemBytes = smem; p.pShaderName = name; p.flags = flags;
            hr = ID3D12DeviceExt5_CreateCubinComputeShaderExV2(ext, &p);
            ch = p.hShader;
         } else {
            hr = ID3D12DeviceExt5_CreateCubinComputeShaderWithName(ext, cdata, (UINT32)csz, bx, by, bz, name, &ch);
         }
         ID3D12DeviceExt5_Release(ext);
      }
      *out_hr = (int64_t)hr;
      uint64_t h = (uint64_t)(uintptr_t)ch;
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &h, 8);
      arena_free(&ar);
      return 0;
   }
   case D3D12_OP_EXT_DESTROY_CUBIN: {
      if (blen < 16U) return -EINVAL;
      uint64_t dev_h, ch_h;
      memcpy(&dev_h, body, 8); memcpy(&ch_h, body + 8, 8);
      ID3D12DeviceExt5 *ext = NULL;
      if (dev_h && ch_h && SUCCEEDED(IUnknown_QueryInterface((IUnknown *)(uintptr_t)dev_h, &IID_ID3D12DeviceExt5, (void **)&ext)) && ext) {
         *out_hr = (int64_t)ID3D12DeviceExt5_DestroyCubinComputeShader(ext, (D3D12_CUBIN_DATA_HANDLE *)(uintptr_t)ch_h);
         ID3D12DeviceExt5_Release(ext);
      }
      return 0;
   }
   case D3D12_OP_EXT_GET_CUDA_TEX: {
      if (blen < 24U) return -EINVAL;
      uint64_t dev_h, srv_p, smp_p;
      memcpy(&dev_h, body, 8); memcpy(&srv_p, body + 8, 8); memcpy(&smp_p, body + 16, 8);
      UINT32 out = 0;
      ID3D12DeviceExt5 *ext = NULL;
      HRESULT hr = dev_h ? IUnknown_QueryInterface((IUnknown *)(uintptr_t)dev_h, &IID_ID3D12DeviceExt5, (void **)&ext) : E_INVALIDARG;
      if (SUCCEEDED(hr) && ext) {
         D3D12_CPU_DESCRIPTOR_HANDLE sh = { .ptr = (SIZE_T)srv_p };
         D3D12_CPU_DESCRIPTOR_HANDLE mh = { .ptr = (SIZE_T)smp_p };
         hr = ID3D12DeviceExt5_GetCudaTextureObject(ext, sh, mh, &out);
         ID3D12DeviceExt5_Release(ext);
      }
      *out_hr = (int64_t)hr;
      uint8_t *rp = alloc_resp(4, out_resp, out_rlen);
      if (rp) memcpy(rp, &out, 4);
      return 0;
   }
   case D3D12_OP_EXT_GET_CUDA_SURF: {
      if (blen < 16U) return -EINVAL;
      uint64_t dev_h, uav_p;
      memcpy(&dev_h, body, 8); memcpy(&uav_p, body + 8, 8);
      UINT32 out = 0;
      ID3D12DeviceExt5 *ext = NULL;
      HRESULT hr = dev_h ? IUnknown_QueryInterface((IUnknown *)(uintptr_t)dev_h, &IID_ID3D12DeviceExt5, (void **)&ext) : E_INVALIDARG;
      if (SUCCEEDED(hr) && ext) {
         D3D12_CPU_DESCRIPTOR_HANDLE uh = { .ptr = (SIZE_T)uav_p };
         hr = ID3D12DeviceExt5_GetCudaSurfaceObject(ext, uh, &out);
         ID3D12DeviceExt5_Release(ext);
      }
      *out_hr = (int64_t)hr;
      uint8_t *rp = alloc_resp(4, out_resp, out_rlen);
      if (rp) memcpy(rp, &out, 4);
      return 0;
   }
   case D3D12_OP_EXT_CREATE_UAV_CAP: {
      if (blen < sizeof(struct d3d12_w_create_uav_req)) return -EINVAL;
      const struct d3d12_w_create_uav_req *a = (const struct d3d12_w_create_uav_req *)body;
      D3D12_UAV_INFO info; memset(&info, 0, sizeof(info));
      ID3D12DeviceExt5 *ext = NULL;
      HRESULT hr = a->dev_handle ? IUnknown_QueryInterface((IUnknown *)(uintptr_t)a->dev_handle, &IID_ID3D12DeviceExt5, (void **)&ext) : E_INVALIDARG;
      if (SUCCEEDED(hr) && ext) {
         hr = ID3D12DeviceExt5_CaptureUAVInfo(ext, &info);
         D3D12_CPU_DESCRIPTOR_HANDLE h = { .ptr = a->cpu_dest };
         D3D12_UNORDERED_ACCESS_VIEW_DESC d;
         if (a->has_desc) memcpy(&d, a->desc_bytes, sizeof(d));
         ID3D12Device14_CreateUnorderedAccessView((ID3D12Device14 *)(uintptr_t)a->dev_handle,
            res_ptr(a->res_handle),
            res_ptr(a->counter_handle),
            a->has_desc ? &d : NULL, h);
         dh_mark_dirty(a->cpu_dest, g_dh_inc[0]);
         ID3D12DeviceExt5_Release(ext);
      }
      *out_hr = (int64_t)hr;
      uint8_t *rp = alloc_resp((uint32_t)sizeof(info), out_resp, out_rlen);
      if (rp) memcpy(rp, &info, sizeof(info));
      return 0;
   }
   case D3D12_OP_EXT_SUPPORTS_CUBIN64: {
      if (blen < 8U) return -EINVAL;
      uint64_t dev_h; memcpy(&dev_h, body, 8);
      uint32_t sup = 0;
      ID3D12DeviceExt5 *ext = NULL;
      if (dev_h && SUCCEEDED(IUnknown_QueryInterface((IUnknown *)(uintptr_t)dev_h, &IID_ID3D12DeviceExt5, (void **)&ext)) && ext) {
         sup = ID3D12DeviceExt5_SupportsCubin64bit(ext) ? 1U : 0U;
         ID3D12DeviceExt5_Release(ext);
      }
      uint8_t *rp = alloc_resp(4, out_resp, out_rlen);
      if (rp) memcpy(rp, &sup, 4);
      return 0;
   }
   case D3D12_OP_EXT_GET_CUDA_MERGED: {
      if (blen < 24U) return -EINVAL;
      uint64_t dev_h, td, sd;
      memcpy(&dev_h, body, 8); memcpy(&td, body + 8, 8); memcpy(&sd, body + 16, 8);
      D3D12_GET_CUDA_MERGED_TEXTURE_SAMPLER_OBJECT_PARAMS p;
      memset(&p, 0, sizeof(p)); p.texDesc = (SIZE_T)td; p.smpDesc = (SIZE_T)sd;
      ID3D12DeviceExt5 *ext = NULL;
      HRESULT hr = dev_h ? IUnknown_QueryInterface((IUnknown *)(uintptr_t)dev_h, &IID_ID3D12DeviceExt5, (void **)&ext) : E_INVALIDARG;
      if (SUCCEEDED(hr) && ext) {
         hr = ID3D12DeviceExt5_GetCudaMergedTextureSamplerObject(ext, &p);
         ID3D12DeviceExt5_Release(ext);
      }
      *out_hr = (int64_t)hr;
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &p.textureHandle, 8);
      return 0;
   }
   case D3D12_OP_EXT_GET_CUDA_INDEP: {
      if (blen < 24U) return -EINVAL;
      uint64_t dev_h, desc_p; uint32_t ty;
      memcpy(&dev_h, body, 8); memcpy(&desc_p, body + 8, 8); memcpy(&ty, body + 16, 4);
      D3D12_GET_CUDA_INDEPENDENT_DESCRIPTOR_OBJECT_PARAMS p;
      memset(&p, 0, sizeof(p)); p.type = (D3D12_GET_CUDA_INDEPENDENT_DESCRIPTOR_OBJECT_TYPE)ty; p.desc = (SIZE_T)desc_p;
      ID3D12DeviceExt5 *ext = NULL;
      HRESULT hr = dev_h ? IUnknown_QueryInterface((IUnknown *)(uintptr_t)dev_h, &IID_ID3D12DeviceExt5, (void **)&ext) : E_INVALIDARG;
      if (SUCCEEDED(hr) && ext) {
         hr = ID3D12DeviceExt5_GetCudaIndependentDescriptorObject(ext, &p);
         ID3D12DeviceExt5_Release(ext);
      }
      *out_hr = (int64_t)hr;
      uint8_t *rp = alloc_resp(8, out_resp, out_rlen);
      if (rp) memcpy(rp, &p.handle, 8);
      return 0;
   }
   case D3D12_OP_EXT_NV_SHADER_OP: {
      if (blen < 12U) return -EINVAL;
      uint64_t dev_h; uint32_t opc;
      memcpy(&dev_h, body, 8); memcpy(&opc, body + 8, 4);
      uint32_t sup = 0;
      ID3D12DeviceExt5 *ext = NULL;
      if (dev_h && SUCCEEDED(IUnknown_QueryInterface((IUnknown *)(uintptr_t)dev_h, &IID_ID3D12DeviceExt5, (void **)&ext)) && ext) {
         sup = ID3D12DeviceExt5_IsNvShaderExtnOpCodeSupported(ext, opc) ? 1U : 0U;
         ID3D12DeviceExt5_Release(ext);
      }
      uint8_t *rp = alloc_resp(4, out_resp, out_rlen);
      if (rp) memcpy(rp, &sup, 4);
      return 0;
   }
   case D3D12_OP_EXT_SET_NV_SLOT: {
      if (blen < 20U) return -EINVAL;
      uint64_t dev_h; uint32_t slot, space, loc;
      memcpy(&dev_h, body, 8); memcpy(&slot, body + 8, 4); memcpy(&space, body + 12, 4); memcpy(&loc, body + 16, 4);
      (void)loc;
      ID3D12DeviceExt5 *ext = NULL;
      HRESULT hr = dev_h ? IUnknown_QueryInterface((IUnknown *)(uintptr_t)dev_h, &IID_ID3D12DeviceExt5, (void **)&ext) : E_INVALIDARG;
      if (SUCCEEDED(hr) && ext) {
         /* Use global (local_thread=FALSE) so subsequent CreatePipelineState on any RPC worker sees it */
         hr = ID3D12DeviceExt5_SetNvShaderExtnSlotSpace(ext, slot, space, FALSE);
         ID3D12DeviceExt5_Release(ext);
      }
      *out_hr = (int64_t)hr;
      return 0;
   }
   case D3D12_OP_EXT_SET_PSO_FLAGS: {
      if (blen < 12U) return -EINVAL;
      uint64_t dev_h; uint32_t fl;
      memcpy(&dev_h, body, 8); memcpy(&fl, body + 8, 4);
      uint32_t ok = 0;
      ID3D12DeviceExt5 *ext = NULL;
      if (dev_h && SUCCEEDED(IUnknown_QueryInterface((IUnknown *)(uintptr_t)dev_h, &IID_ID3D12DeviceExt5, (void **)&ext)) && ext) {
         ok = ID3D12DeviceExt5_SetCreatePipelineStateFlagsNVAPI(ext, (D3D12_VK_EXT_PIPELINE_CREATION_STATE_FLAG)fl) ? 1U : 0U;
         ID3D12DeviceExt5_Release(ext);
      }
      uint8_t *rp = alloc_resp(4, out_resp, out_rlen);
      if (rp) memcpy(rp, &ok, 4);
      return 0;
   }
   case D3D12_OP_EXT_NOTIFY_OOB_Q: {
      if (blen < 12U) return -EINVAL;
      uint64_t q_h; uint32_t ty;
      memcpy(&q_h, body, 8); memcpy(&ty, body + 8, 4);
      ID3D12CommandQueueExt *ext = NULL;
      HRESULT hr = q_h ? IUnknown_QueryInterface((IUnknown *)(uintptr_t)q_h, &IID_ID3D12CommandQueueExt, (void **)&ext) : E_INVALIDARG;
      if (SUCCEEDED(hr) && ext) {
         hr = ID3D12CommandQueueExt_NotifyOutOfBandCommandQueue(ext, (D3D12_OUT_OF_BAND_CQ_TYPE)ty);
         ID3D12CommandQueueExt_Release(ext);
         /* Headless Linux guest has no VkSwapchainKHR/VK_NV_low_latency2; PE handles Reflex natively */
         if (hr == E_NOTIMPL) hr = S_OK;
      }
      *out_hr = (int64_t)hr;
      return 0;
   }
   case D3D12_OP_EXT_VERIFY_OMM: {
      if (blen < 16U) return -EINVAL;
      uint64_t cl_h, va;
      memcpy(&cl_h, body, 8); memcpy(&va, body + 8, 8);
      uint32_t ok = 0;
      ID3D12GraphicsCommandListExt2 *ext = NULL;
      if (cl_h && SUCCEEDED(IUnknown_QueryInterface((IUnknown *)(uintptr_t)cl_h,
                                                    &IID_ID3D12GraphicsCommandListExt2, (void **)&ext)) && ext) {
         ok = ID3D12GraphicsCommandListExt2_VerifyOpacityMicromapArrayNVAPI(ext, va) ? 1U : 0U;
         ID3D12GraphicsCommandListExt2_Release(ext);
      }
      uint8_t *rp = alloc_resp(4, out_resp, out_rlen);
      if (rp) memcpy(rp, &ok, 4);
      return 0;
   }
   /* Fallback: allow any ring op to also be sent via RPC if oversized or ring full */
   default:
      if (op >= D3D12_OP_CL_RESET ||
          (op >= D3D12_OP_CREATE_RTV && op <= D3D12_OP_CREATE_SAMPLER2) ||
          op == D3D12_OP_CREATE_PLACED_RES_ASYNC ||
          op == D3D12_OP_CREATE_COMMITTED_RES_ASYNC ||
          op == D3D12_OP_CREATE_GFX_PSO_ASYNC ||
          op == D3D12_OP_CREATE_COMP_PSO_ASYNC ||
          op == D3D12_OP_CREATE_PSO_STREAM_ASYNC ||
          op == D3D12_OP_COPY_DESC_BATCH ||
          op == D3D12_OP_COPY_DESC_MULTI ||
          op == D3D12_OP_CREATE_CBV_BATCH ||
          op == D3D12_OP_CREATE_SRV_BATCH ||
          op == D3D12_OP_DESC_STREAM ||
          op == D3D12_OP_ALLOC_RESET ||
          op == D3D12_OP_QUEUE_EXEC ||
          op == D3D12_OP_QUEUE_SIGNAL ||
          op == D3D12_OP_QUEUE_WAIT) {
         cl_pool_wait_external();
         d3d12_vkd_dispatch_ring(op, body, blen);
         return 0;
      }
      fprintf(stderr, "[d3d12-vkd] WARN: unhandled RPC op 0x%x\n", op);
      *out_hr = (int64_t)E_NOTIMPL;
      return 0;
   }
}

int d3d12_vkd_dispatch_rpc(uint64_t session_id, uint32_t op,
                           uint8_t *body, uint32_t blen,
                           uint8_t **out_resp, uint32_t *out_rlen,
                           int64_t *out_hr)
{
   g_tls_last_d3d_op = op;
   g_tls_last_d3d_len = blen;
   g_tls_last_d3d_ring = 0;
   uint64_t t0 = d3d_cntvct();
   int rc = d3d12_vkd_dispatch_rpc_inner(session_id, op, body, blen, out_resp, out_rlen, out_hr);
   uint32_t idx = op - D3D12_OP_BASE;
   if (idx < 256U) {
      __atomic_fetch_add(&g_d3d_rpc_cnt[idx], 1, __ATOMIC_RELAXED);
      __atomic_fetch_add(&g_d3d_rpc_ticks[idx], d3d_cntvct() - t0, __ATOMIC_RELAXED);
   }
   return rc;
}

void d3d12_vkd_destroy_session(uint64_t session_id) {
   (void)session_id;
   cl_pool_wait_external();
   d3d12_vkd_flush_pending_queues();
   rel_quar_drain(true);
   memset(g_cl_s15_cache, 0, sizeof(g_cl_s15_cache));
   __atomic_store_n(&g_multiring_seen, 0U, __ATOMIC_RELEASE);
}
