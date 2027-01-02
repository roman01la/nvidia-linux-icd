/*
 * nvidia_vkd.c — Guest ARM64 Linux Vulkan daemon inside nv-vm micro-VM.
 *
 * Loads unmodified NVIDIA 620.85.02 ARM64 Linux ICD (libGLX_nvidia.so.0) on
 * top of real open-gpu-kernel-modules (nvidia.ko), serves the exact binary
 * wire protocol of win-stack/vk-arm64-thunk (vk_thunk_client.c) over the
 * zero-copy /dev/nvbridge shared memory aperture (MT_NORMAL), and backs all
 * HOST_VISIBLE Vulkan allocations + WSI staging buffers with contiguous 1:1
 * DART-pinned CMA slabs imported via VK_EXT_external_memory_host so host
 * macOS Wine maps them with ZERO copies, ZERO mprotect, and ZERO Device-GRE faults!
 */

#define _GNU_SOURCE
#include <vulkan/vulkan.h>

#include "vk_thunk_proto.h"
#include "vk_thunk_ring_linux.h"
#include "wsi_pack_ycocg422_spv.h"
#include "wsi_pack_ycocg_tile4x4_spv.h"
#include "gen_vk_thunk_ops.h"
#include "gen_vk_thunk_structs.h"
#include "gen_vk_thunk_procs.h"
#include "nv_bridge_proto.h"
#include "nvbridge.h"
#include "d3d12_vkd.h"
#include "d3d12_vm_proto.h"
#include "cuda_vkd.h"

#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <execinfo.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

typedef VkResult (*PFN_vk_icdNegotiateLoaderICDInterfaceVersion)(uint32_t *pVer);

/* ============================================================================
 * Global bridge & NVIDIA ICD handles
 * ============================================================================ */
static int                         g_nb_fd = -1;
static uint8_t                    *g_bridge = NULL;
static struct nv_bridge_ctrl_hdr  *g_ctrl = NULL;
static volatile sig_atomic_t       g_stop = 0;

/* Live RPC / ring / DLSS telemetry counters */
static uint64_t g_stat_rpcs = 0;
static uint64_t g_stat_ring_recs = 0;
static uint64_t g_stat_submits = 0;
static uint64_t g_stat_cu_launches = 0;
static uint64_t g_stat_get_sem = 0;
static uint64_t g_stat_wait_sem = 0;
static uint64_t g_stat_cma_mb = 0;
static uint64_t g_stat_sub_cbar_ticks = 0;
static uint64_t g_stat_sub_xbar_ticks = 0;
static uint64_t g_stat_sub_vk_ticks = 0;
static uint64_t g_stat_sub_bar_hits = 0;
static uint64_t g_stat_ring_busy_ticks[NVK_VKD_TOTAL_RING_SLOTS];
uint64_t nv_vkd_slot15_busy_ticks(void) {
   return __atomic_load_n(&g_stat_ring_busy_ticks[15], __ATOMIC_RELAXED);
}
bool nv_vkd_prof_enabled(void) {
   return g_ctrl && (__atomic_load_n(&g_ctrl->prof_flags, __ATOMIC_RELAXED) & 1U) != 0U;
}
const uint32_t *nv_vkd_wsi_pack422_spv(size_t *out_bytes) {
   if (out_bytes) *out_bytes = sizeof(wsi_pack_ycocg422_spv);
   return wsi_pack_ycocg422_spv;
}
const uint32_t *nv_vkd_wsi_pack4x4_spv(size_t *out_bytes) {
   if (out_bytes) *out_bytes = sizeof(wsi_pack_ycocg_tile4x4_spv);
   return wsi_pack_ycocg_tile4x4_spv;
}
static uint64_t g_op_gen_cnt[512];
static uint64_t g_op_hi_cnt[64];
static uint64_t g_ring_op_cnt[512];

struct vkd_backend {
   void                                    *vk_lib;
   PFN_vkGetInstanceProcAddr                gipa;
   PFN_vkCreateInstance                     create_instance;
   PFN_vkDestroyInstance                    destroy_instance;
   PFN_vkEnumeratePhysicalDevices           enum_pdevs;
   PFN_vkEnumerateDeviceExtensionProperties enum_dev_exts;
};

static struct vkd_backend g_be;

void nvbridge_kick_host(uint32_t code) {
   if (g_nb_fd >= 0) {
      ioctl(g_nb_fd, NVBRIDGE_IOC_KICK_HOST, &code);
   }
}

void nvbridge_wait_ring(uint32_t slot, uint32_t *irq_seq) {
   if (g_nb_fd >= 0) {
      struct nvbridge_wait_req wr = {
         .timeout_ms = 20,
         .seq_in = *irq_seq,
         .chan_id = 16U + (slot & 15U),
      };
      ioctl(g_nb_fd, NVBRIDGE_IOC_WAIT_IRQ, &wr);
      *irq_seq = wr.seq_out;
   } else {
      usleep(200);
   }
}

static void on_sig(int sig) {
   (void)sig;
   g_stop = 1;
}

static void on_crash_sig(int sig, siginfo_t *si, void *uctx) {
   ucontext_t *uc = (ucontext_t *)uctx;
   uint64_t pc = uc ? (uint64_t)uc->uc_mcontext.pc : 0;
   uint64_t lr = uc ? (uint64_t)uc->uc_mcontext.regs[30] : 0;
   uint64_t sp = uc ? (uint64_t)uc->uc_mcontext.sp : 0;
   Dl_info dpc, dlr;
   memset(&dpc, 0, sizeof(dpc));
   memset(&dlr, 0, sizeof(dlr));
   dladdr((void *)(uintptr_t)pc, &dpc);
   dladdr((void *)(uintptr_t)lr, &dlr);
   fprintf(stderr,
           "\n[nvidia-vkd] FATAL CRASH sig=%d code=%d addr=%p tid=%lu last_op=0x%x(ring=%u len=%u)\n"
           "[nvidia-vkd]   pc=0x%llx (%s +0x%llx sym=%s) lr=0x%llx (%s +0x%llx sym=%s) sp=0x%llx\n",
           sig, si ? si->si_code : 0, si ? si->si_addr : NULL,
           (unsigned long)pthread_self(),
           g_tls_last_d3d_op, g_tls_last_d3d_ring, g_tls_last_d3d_len,
           (unsigned long long)pc, dpc.dli_fname ? dpc.dli_fname : "?",
           (unsigned long long)(dpc.dli_fbase ? (pc - (uintptr_t)dpc.dli_fbase) : 0),
           dpc.dli_sname ? dpc.dli_sname : "?",
           (unsigned long long)lr, dlr.dli_fname ? dlr.dli_fname : "?",
           (unsigned long long)(dlr.dli_fbase ? (lr - (uintptr_t)dlr.dli_fbase) : 0),
           dlr.dli_sname ? dlr.dli_sname : "?",
           (unsigned long long)sp);
   void *bt[24];
   int n = backtrace(bt, 24);
   for (int i = 0; i < n; i++) {
      Dl_info di;
      memset(&di, 0, sizeof(di));
      dladdr(bt[i], &di);
      fprintf(stderr, "[nvidia-vkd]   #%02d %p (%s +0x%llx %s)\n",
              i, bt[i], di.dli_fname ? di.dli_fname : "?",
              (unsigned long long)(di.dli_fbase ? ((uintptr_t)bt[i] - (uintptr_t)di.dli_fbase) : 0),
              di.dli_sname ? di.dli_sname : "?");
   }
   fflush(stderr);
   signal(sig, SIG_DFL);
   raise(sig);
}

/* ============================================================================
 * Contiguous CMA Slab Sub-Allocator (16 KiB aligned for macOS mach_vm_remap!)
 * Every slab lives inside 1:1 DART-pinned g_ram (0x80000000..0xFE000000),
 * mapped into guest VA via nvbridge.ko vm_insert_page() (GUP-capable!), and
 * imported into NVIDIA 620.85.02 via VK_EXT_external_memory_host.
 * ============================================================================ */
#define CMA_ALIGN            16384ULL
#define CMA_DEFAULT_SLAB_SZ  (32ULL << 20)
#define CMA_MAX_RANGES       4096
#define CMA_WARM_EMPTY_SLABS 2U

struct cma_free_range {
   uint64_t off;
   uint64_t len;
};

struct cma_slab {
   bool                   active;
   uint32_t               nb_slab_id;
   uint64_t               phys_addr;
   uint64_t               g_ram_off;
   uint64_t               size;
   uint8_t               *va;
   uint32_t               alloc_count;
   struct cma_free_range  free_list[CMA_MAX_RANGES];
   uint32_t               free_cnt;
};

static pthread_mutex_t g_cma_mtx = PTHREAD_MUTEX_INITIALIZER;
static struct cma_slab g_cma_slabs[NVBRIDGE_MAX_SLABS];

static bool cma_create_slab_locked(uint64_t min_size, uint32_t *out_idx) {
   uint32_t idx = UINT32_MAX;
   for (uint32_t i = 0; i < NVBRIDGE_MAX_SLABS; i++) {
      if (!g_cma_slabs[i].active) { idx = i; break; }
   }
   if (idx == UINT32_MAX) return false;

   uint64_t req_sz = CMA_DEFAULT_SLAB_SZ;
   if (min_size > req_sz) {
      req_sz = (min_size + (1ULL << 20) - 1ULL) & ~((1ULL << 20) - 1ULL);
   }
   struct nvbridge_slab_req req;
   memset(&req, 0, sizeof(req));
   req.size = req_sz;
   if (ioctl(g_nb_fd, NVBRIDGE_IOC_ALLOC_SLAB, &req) != 0) {
      fprintf(stderr, "[nvidia-vkd] CMA alloc slab (%llu MiB) failed: %s\n",
              (unsigned long long)(req_sz >> 20), strerror(errno));
      return false;
   }
   void *va = mmap(NULL, (size_t)req.size, PROT_READ | PROT_WRITE, MAP_SHARED,
                   g_nb_fd, (off_t)req.mmap_off);
   if (va == MAP_FAILED) {
      fprintf(stderr, "[nvidia-vkd] CMA mmap slab %u failed: %s\n",
              req.slab_id, strerror(errno));
      ioctl(g_nb_fd, NVBRIDGE_IOC_FREE_SLAB, &req);
      return false;
   }
   struct cma_slab *s = &g_cma_slabs[idx];
   s->active = true;
   s->nb_slab_id = req.slab_id;
   s->phys_addr = req.phys_addr;
   s->g_ram_off = req.phys_addr - g_ctrl->ram_base;
   s->size = req.size;
   s->va = (uint8_t *)va;
   s->alloc_count = 0;
   s->free_cnt = 1;
   s->free_list[0].off = 0;
   s->free_list[0].len = req.size;
   *out_idx = idx;
   __atomic_fetch_add(&g_stat_cma_mb, req.size >> 20, __ATOMIC_RELAXED);
   fprintf(stderr, "[nvidia-vkd] CMA slab #%u allocated: %llu MiB @ GPA=0x%llx (g_ram_off=0x%llx)\n",
           idx, (unsigned long long)(req.size >> 20),
           (unsigned long long)req.phys_addr, (unsigned long long)s->g_ram_off);
   return true;
}

static bool cma_suballoc(uint64_t size, uint32_t *out_slab, uint64_t *out_sub_off,
                         uint64_t *out_g_ram_off, void **out_va, uint64_t *out_aligned_sz) {
   uint64_t sz = (size + CMA_ALIGN - 1ULL) & ~(CMA_ALIGN - 1ULL);
   if (sz == 0) sz = CMA_ALIGN;

   pthread_mutex_lock(&g_cma_mtx);
   for (int attempt = 0; attempt < 2; attempt++) {
      for (uint32_t i = 0; i < NVBRIDGE_MAX_SLABS; i++) {
         struct cma_slab *s = &g_cma_slabs[i];
         if (!s->active) continue;
         for (uint32_t j = 0; j < s->free_cnt; j++) {
            if (s->free_list[j].len >= sz) {
               uint64_t off = s->free_list[j].off;
               if (s->free_list[j].len == sz) {
                  s->free_list[j] = s->free_list[--s->free_cnt];
               } else {
                  s->free_list[j].off += sz;
                  s->free_list[j].len -= sz;
               }
               s->alloc_count++;
               *out_slab = i;
               *out_sub_off = off;
               *out_g_ram_off = s->g_ram_off + off;
               *out_va = s->va + off;
               *out_aligned_sz = sz;
               pthread_mutex_unlock(&g_cma_mtx);
               return true;
            }
         }
      }
      uint32_t new_idx = 0;
      if (!cma_create_slab_locked(sz, &new_idx)) break;
   }
   pthread_mutex_unlock(&g_cma_mtx);
   return false;
}

static void cma_subfree(uint32_t slab_idx, uint64_t sub_off, uint64_t sz) {
   if (slab_idx >= NVBRIDGE_MAX_SLABS) return;
   pthread_mutex_lock(&g_cma_mtx);
   struct cma_slab *s = &g_cma_slabs[slab_idx];
   if (!s->active) { pthread_mutex_unlock(&g_cma_mtx); return; }

   /* Insert & coalesce into free_list */
   uint64_t start = sub_off;
   uint64_t end = sub_off + sz;
   for (uint32_t j = 0; j < s->free_cnt; ) {
      uint64_t f0 = s->free_list[j].off;
      uint64_t f1 = f0 + s->free_list[j].len;
      if (f1 == start) {
         start = f0;
         s->free_list[j] = s->free_list[--s->free_cnt];
      } else if (end == f0) {
         end = f1;
         s->free_list[j] = s->free_list[--s->free_cnt];
      } else {
         j++;
      }
   }
   if (s->free_cnt < CMA_MAX_RANGES) {
      s->free_list[s->free_cnt].off = start;
      s->free_list[s->free_cnt].len = end - start;
      s->free_cnt++;
   }
   if (s->alloc_count > 0) s->alloc_count--;

   if (s->alloc_count == 0) {
      /* Guarantee zero leak / fragmentation residue whenever a slab drains completely */
      s->free_cnt = 1;
      s->free_list[0].off = 0;
      s->free_list[0].len = s->size;

      /* Free empty oversized slabs (> 32 MiB) immediately, and keep at most CMA_WARM_EMPTY_SLABS
       * (2 x 32 MiB = 64 MiB) warm idle slabs so transient GART bursts return CMA pages cleanly. */
      bool should_free = (s->size > CMA_DEFAULT_SLAB_SZ);
      if (!should_free) {
         uint32_t other_warm_empty = 0;
         for (uint32_t i = 0; i < NVBRIDGE_MAX_SLABS; i++) {
            if (i != slab_idx && g_cma_slabs[i].active &&
                g_cma_slabs[i].alloc_count == 0 &&
                g_cma_slabs[i].size <= CMA_DEFAULT_SLAB_SZ)
               other_warm_empty++;
         }
         if (other_warm_empty >= CMA_WARM_EMPTY_SLABS)
            should_free = true;
      }
      if (should_free) {
         uint64_t fsz = s->size;
         uint32_t sid = s->nb_slab_id;
         void *va = s->va;
         s->active = false;
         s->va = NULL;
         s->size = 0;
         s->free_cnt = 0;
         if (va) munmap(va, (size_t)fsz);
         struct nvbridge_slab_req req;
         memset(&req, 0, sizeof(req));
         req.slab_id = sid;
         ioctl(g_nb_fd, NVBRIDGE_IOC_FREE_SLAB, &req);
         __atomic_fetch_sub(&g_stat_cma_mb, fsz >> 20, __ATOMIC_RELAXED);
         fprintf(stderr, "[nvidia-vkd] CMA slab #%u freed (%llu MiB returned to CMA)\n",
                 slab_idx, (unsigned long long)(fsz >> 20));
      }
   }
   pthread_mutex_unlock(&g_cma_mtx);
}

bool nv_vkd_cma_alloc(uint64_t req_size, uint32_t *out_slab, uint64_t *out_sub_off,
                      uint64_t *out_g_ram_off, void **out_host_ptr, uint64_t *out_aligned_sz) {
   return cma_suballoc(req_size, out_slab, out_sub_off, out_g_ram_off, out_host_ptr, out_aligned_sz);
}

void nv_vkd_cma_free(uint32_t slab_idx, uint64_t sub_off, uint64_t size) {
   cma_subfree(slab_idx, sub_off, size);
}

bool nv_vkd_cma_ptr_to_gram_off(const void *ptr, uint64_t *out_g_ram_off) {
   uintptr_t a = (uintptr_t)ptr;
   pthread_mutex_lock(&g_cma_mtx);
   for (uint32_t i = 0; i < NVBRIDGE_MAX_SLABS; i++) {
      struct cma_slab *s = &g_cma_slabs[i];
      if (!s->active || !s->va) continue;
      uintptr_t base = (uintptr_t)s->va;
      if (a >= base && a < base + s->size) {
         if (out_g_ram_off) *out_g_ram_off = s->g_ram_off + (uint64_t)(a - base);
         pthread_mutex_unlock(&g_cma_mtx);
         return true;
      }
   }
   pthread_mutex_unlock(&g_cma_mtx);
   return false;
}

bool nv_vkd_gpa_to_gram_off(uint64_t gpa, uint64_t *out_g_ram_off) {
   if (!g_ctrl || !g_ctrl->ram_size) return false;
   uint64_t base = g_ctrl->ram_base;
   uint64_t size = g_ctrl->ram_size;
   if (gpa >= base && gpa + 4096ULL <= base + size) {
      if (out_g_ram_off) *out_g_ram_off = gpa - base;
      return true;
   }
   return false;
}

PFN_vkGetInstanceProcAddr nv_vkd_get_real_gipa(void) {
   return g_be.gipa;
}

/* ============================================================================
 * Per-device host-visible CMA memory tracking
 * ============================================================================ */
struct nv_mem_rec {
   uint64_t           mem_handle;
   uint32_t           slab_idx;
   uint64_t           sub_off;
   uint64_t           g_ram_off;
   uint64_t           alloc_size;
   struct nv_mem_rec *next;
};

#define MEM_HASH_BITS 10
#define MEM_HASH_SIZE (1U << MEM_HASH_BITS)

static inline uint32_t mem_hash(uint64_t h) {
   return (uint32_t)((h ^ (h >> 12) ^ (h >> 24)) & (MEM_HASH_SIZE - 1U));
}

/* ============================================================================
 * Swapchain, Device, Ring Worker, and Session state (matches nvk_vkd.c)
 * ============================================================================ */
struct vkd_swapchain {
   uint64_t              id;
   VkDevice              dev;
   uint32_t              width, height, row_pitch, bpp, image_count;
   VkImage               images[NVK_VKD_WSI_MAX_IMAGES];
   VkDeviceMemory        img_mems[NVK_VKD_WSI_MAX_IMAGES];
   VkBuffer              staging_bufs[NVK_VKD_WSI_MAX_IMAGES];
   VkDeviceMemory        staging_mems[NVK_VKD_WSI_MAX_IMAGES];
   uint64_t              staging_size;
   VkSemaphore           present_sem;
   uint32_t              present_sem_id;
   uint64_t              present_seq;
   VkCommandPool         cmd_pool;
   VkCommandBuffer       cmd_bufs[NVK_VKD_WSI_MAX_IMAGES];
   uint32_t              pack_mode;
   bool                  is_srgb;
   VkSemaphore           pack_sem;
   VkDescriptorSetLayout pack_ds_layout;
   VkPipelineLayout      pack_pipe_layout;
   VkPipeline            pack_pipeline;
   VkDescriptorPool      pack_desc_pool;
   VkCommandPool         pack_cmd_pool;
   VkCommandBuffer       pack_cmd_bufs[NVK_VKD_WSI_MAX_IMAGES];
   VkImageView           pack_views[NVK_VKD_WSI_MAX_IMAGES];
   VkBuffer              pack_vram_bufs[NVK_VKD_WSI_MAX_IMAGES];
   VkDeviceMemory        pack_vram_mems[NVK_VKD_WSI_MAX_IMAGES];
   VkDescriptorSet       pack_desc_sets[NVK_VKD_WSI_MAX_IMAGES];
   uint64_t              img_present_seq[NVK_VKD_WSI_MAX_IMAGES];
   uint32_t              next_idx;
   struct vkd_swapchain *next;
};

struct vkd_dev_state;
struct vkd_ring_worker {
   struct vkd_dev_state    *ds;
   uint32_t                 slot;
   struct nvk_vkd_ring_view view;
   pthread_t                thread;
   bool                     started;
};

#define VKD_MAX_QWORKERS 32
#define VKD_QWORK_INLINE 2048
#define VKD_QWORK_MAX_DEPS 8
#define VKD_BSEM_BUCKETS 512U

struct vkd_qworker;
struct vkd_qwork_dep {
   struct vkd_qworker *qw;
   uint64_t            seq;
};

struct vkd_bsem_entry {
   uint64_t            sem;
   struct vkd_qworker *sig_qw;
   uint64_t            sig_seq;
};

struct vkd_qwork_item {
   struct vkd_qwork_item *next;
   uint32_t               op;
   uint32_t               blen;
   uint32_t               dep_cnt;
   struct vkd_qwork_dep   deps[VKD_QWORK_MAX_DEPS];
   uint8_t               *heap_buf;
   uint8_t                inline_buf[VKD_QWORK_INLINE];
};

struct vkd_qworker {
   uint64_t               queue_handle;
   uint32_t               q_slot_idx;
   struct vkd_dev_state  *ds;
   pthread_t              thread;
   bool                   started;
   bool                   stop;
   bool                   busy;
   bool                   pausing;
   uint64_t               pause_target;
   pthread_mutex_t        mtx;
   pthread_cond_t         cond_work;
   pthread_cond_t         cond_done;
   uint64_t               enq_seq;
   uint64_t               done_seq;
   uint32_t               state; /* 0=IDLE 1=DEP_WAIT 2=BAR_WAIT 3=VK_SUBMIT */
   uint32_t               _pad_st;
   uint64_t               wait_dep_q;
   uint64_t               wait_dep_seq;
   int64_t                last_err;
   struct vkd_qwork_item *head;
   struct vkd_qwork_item *tail;
   struct vkd_qwork_item *free_list;
   uint32_t               free_cnt;
};

struct vkd_client;
struct vkd_dev_state {
   struct vkd_client                  *client;
   VkDevice                            dev;
   VkPhysicalDevice                    pd;
   VkPhysicalDeviceMemoryProperties    mem_props;
   struct vkd_gen_procs                procs;
   PFN_vkGetMemoryHostPointerPropertiesEXT get_mem_host_ptr_props;
   bool                                has_ext_host_mem;
   bool                                owns_ring;
   uint8_t                            *ring_slab;
   struct vkd_ring_worker              workers[NVK_VKD_TOTAL_RING_SLOTS];
   pthread_mutex_t                     qw_mtx;
   uint32_t                            qw_cnt;
   struct vkd_qworker                 *qworkers[VKD_MAX_QWORKERS];
   pthread_mutex_t                     bsem_mtx;
   struct vkd_bsem_entry               bsem_tab[VKD_BSEM_BUCKETS];
   int64_t                             dev_lost_err;
   VkQueue                             copy_queue;
   uint32_t                            copy_qfi;
   VkQueue                             default_queue;
   uint32_t                            default_qfi;
   VkSemaphore                         wsi_order_sem;
   uint64_t                            wsi_order_seq;
   struct vkd_swapchain               *swapchains;
   uint64_t                            next_sc_id;
   pthread_mutex_t                     mem_mtx;
   struct nv_mem_rec                  *mem_hash[MEM_HASH_SIZE];
   struct vkd_dev_state               *next;
};

struct vkd_client {
   uint64_t              session_id;
   VkInstance            inst;
   struct vkd_gen_procs  inst_procs;
   struct vkd_dev_state *devs;
   pthread_rwlock_t      devs_lock;
   pthread_mutex_t       lock;
};

#define VKD_MAX_SESSIONS 512
static pthread_mutex_t    g_sess_mtx = PTHREAD_MUTEX_INITIALIZER;
static struct vkd_client *g_sessions[VKD_MAX_SESSIONS];

/* Shared zero-IPC timeline semaphore pool (g_bridge + NV_BRIDGE_SEM_OFF) */
struct nv_sem_slot {
   struct vkd_dev_state *ds;
   VkSemaphore           sem;
   void                 *d3d12_fence;
   void                 *cu_event;
   uint64_t              cu_armed_seq;
   uint64_t              cu_session_id;
   uint64_t              val;
   bool                  active;
   bool                  is_d3d12_fence;
   bool                  is_cu_event;
};
static pthread_mutex_t    g_sem_mtx = PTHREAD_MUTEX_INITIALIZER;
static struct nv_sem_slot g_sem_slots[NV_BRIDGE_SEM_MAX];
static uint32_t           g_sem_hi = 0;

static inline void sem_pool_write(uint32_t sid, uint64_t v) {
   if (g_bridge && sid < NV_BRIDGE_SEM_MAX) {
      __atomic_store_n((uint64_t *)(g_bridge + NV_BRIDGE_SEM_OFF + (size_t)sid * 16U), v, __ATOMIC_RELEASE);
   }
}

static inline void sem_pool_write_with_err(uint32_t sid, uint64_t v, int32_t err) {
   if (g_bridge && sid < NV_BRIDGE_SEM_MAX) {
      uint8_t *base = g_bridge + NV_BRIDGE_SEM_OFF + (size_t)sid * 16U;
      __atomic_store_n((int32_t *)(base + 8U), err, __ATOMIC_RELAXED);
      __atomic_store_n((uint64_t *)base, v, __ATOMIC_RELEASE);
   }
}

static inline void sem_pool_notify_host(void) {
   if (g_bridge) {
      __atomic_fetch_add((uint32_t *)(g_bridge + NV_BRIDGE_SEM_EPOCH_OFF), 1U, __ATOMIC_SEQ_CST);
      nvbridge_kick_host(0x300U);
   }
}

static uint32_t sem_pool_alloc(struct vkd_dev_state *ds, VkSemaphore sem, uint64_t init_val) {
   pthread_mutex_lock(&g_sem_mtx);
   uint32_t sid = UINT32_MAX;
   for (uint32_t i = 0; i < NV_BRIDGE_SEM_MAX; i++) {
      if (!g_sem_slots[i].active) {
         g_sem_slots[i].ds = ds;
         g_sem_slots[i].sem = sem;
         g_sem_slots[i].d3d12_fence = NULL;
         g_sem_slots[i].is_d3d12_fence = false;
         g_sem_slots[i].val = init_val;
         g_sem_slots[i].active = true;
         if (i + 1U > g_sem_hi) g_sem_hi = i + 1U;
         sem_pool_write(i, init_val);
         sid = i;
         break;
      }
   }
   pthread_mutex_unlock(&g_sem_mtx);
   return sid;
}

static void sem_pool_free_one(struct vkd_dev_state *ds, VkSemaphore sem) {
   pthread_mutex_lock(&g_sem_mtx);
   for (uint32_t i = 0; i < g_sem_hi; i++) {
      if (g_sem_slots[i].active && g_sem_slots[i].ds == ds && g_sem_slots[i].sem == sem) {
         g_sem_slots[i].active = false;
         g_sem_slots[i].ds = NULL;
         g_sem_slots[i].sem = VK_NULL_HANDLE;
         break;
      }
   }
   while (g_sem_hi > 0 && !g_sem_slots[g_sem_hi - 1U].active) g_sem_hi--;
   pthread_mutex_unlock(&g_sem_mtx);
}

static void sem_pool_free_dev(struct vkd_dev_state *ds) {
   pthread_mutex_lock(&g_sem_mtx);
   for (uint32_t i = 0; i < g_sem_hi; i++) {
      if (g_sem_slots[i].active && g_sem_slots[i].ds == ds) {
         g_sem_slots[i].active = false;
         g_sem_slots[i].ds = NULL;
         g_sem_slots[i].sem = VK_NULL_HANDLE;
      }
   }
   while (g_sem_hi > 0 && !g_sem_slots[g_sem_hi - 1U].active) g_sem_hi--;
   pthread_mutex_unlock(&g_sem_mtx);
}

static void sem_pool_update_handle(struct vkd_dev_state *ds, VkSemaphore sem, uint64_t val) {
   bool changed = false;
   pthread_mutex_lock(&g_sem_mtx);
   for (uint32_t i = 0; i < g_sem_hi; i++) {
      if (g_sem_slots[i].active && g_sem_slots[i].ds == ds && g_sem_slots[i].sem == sem) {
         if (val > g_sem_slots[i].val) {
            g_sem_slots[i].val = val;
            sem_pool_write(i, val);
            changed = true;
         }
         break;
      }
   }
   pthread_mutex_unlock(&g_sem_mtx);
   if (changed) sem_pool_notify_host();
}

uint32_t nv_vkd_fence_slot_alloc(void *d3d12_fence, uint64_t init_val) {
   pthread_mutex_lock(&g_sem_mtx);
   uint32_t sid = UINT32_MAX;
   for (uint32_t i = 0; i < NV_BRIDGE_SEM_MAX; i++) {
      if (!g_sem_slots[i].active) {
         g_sem_slots[i].ds = NULL;
         g_sem_slots[i].sem = VK_NULL_HANDLE;
         g_sem_slots[i].d3d12_fence = d3d12_fence;
         g_sem_slots[i].is_d3d12_fence = true;
         g_sem_slots[i].val = init_val;
         g_sem_slots[i].active = true;
         if (i + 1U > g_sem_hi) g_sem_hi = i + 1U;
         sem_pool_write(i, init_val);
         sid = i;
         break;
      }
   }
   pthread_mutex_unlock(&g_sem_mtx);
   return sid;
}

void nv_vkd_fence_slot_free(void *d3d12_fence) {
   pthread_mutex_lock(&g_sem_mtx);
   for (uint32_t i = 0; i < g_sem_hi; i++) {
      if (g_sem_slots[i].active && g_sem_slots[i].is_d3d12_fence && g_sem_slots[i].d3d12_fence == d3d12_fence) {
         g_sem_slots[i].active = false;
         g_sem_slots[i].d3d12_fence = NULL;
         g_sem_slots[i].is_d3d12_fence = false;
         break;
      }
   }
   while (g_sem_hi > 0 && !g_sem_slots[g_sem_hi - 1U].active) g_sem_hi--;
   pthread_mutex_unlock(&g_sem_mtx);
}

void nv_vkd_fence_slot_update(void *d3d12_fence, uint64_t val) {
   bool changed = false;
   pthread_mutex_lock(&g_sem_mtx);
   for (uint32_t i = 0; i < g_sem_hi; i++) {
      if (g_sem_slots[i].active && g_sem_slots[i].is_d3d12_fence && g_sem_slots[i].d3d12_fence == d3d12_fence) {
         if (val > g_sem_slots[i].val) {
            g_sem_slots[i].val = val;
            sem_pool_write(i, val);
            changed = true;
         }
         break;
      }
   }
   pthread_mutex_unlock(&g_sem_mtx);
   if (changed) sem_pool_notify_host();
}

static volatile uint32_t g_cu_event_burst = 0;

uint32_t nv_vkd_cu_event_slot_alloc(uint64_t session_id, void *cu_event) {
   if (!cu_event) return UINT32_MAX;
   pthread_mutex_lock(&g_sem_mtx);
   uint32_t sid = UINT32_MAX;
   for (uint32_t i = 0; i < NV_BRIDGE_SEM_MAX; i++) {
      if (!g_sem_slots[i].active) {
         memset(&g_sem_slots[i], 0, sizeof(g_sem_slots[i]));
         g_sem_slots[i].cu_event = cu_event;
         g_sem_slots[i].cu_session_id = session_id;
         g_sem_slots[i].is_cu_event = true;
         g_sem_slots[i].active = true;
         if (i + 1U > g_sem_hi) g_sem_hi = i + 1U;
         sem_pool_write_with_err(i, 0ULL, 0);
         sid = i;
         break;
      }
   }
   pthread_mutex_unlock(&g_sem_mtx);
   return sid;
}

void nv_vkd_cu_event_slot_arm(uint32_t sid, void *cu_event, uint64_t seq) {
   if (sid >= NV_BRIDGE_SEM_MAX || !cu_event || seq == 0) return;
   pthread_mutex_lock(&g_sem_mtx);
   struct nv_sem_slot *s = &g_sem_slots[sid];
   if (s->active && s->is_cu_event && s->cu_event == cu_event) {
      if (seq > s->cu_armed_seq) s->cu_armed_seq = seq;
   }
   pthread_mutex_unlock(&g_sem_mtx);
   __atomic_store_n(&g_cu_event_burst, 400U, __ATOMIC_RELEASE);
}

void nv_vkd_cu_event_slot_complete(uint32_t sid, void *cu_event, uint64_t seq, int32_t cu_err) {
   if (sid >= NV_BRIDGE_SEM_MAX || !cu_event || seq == 0) return;
   bool changed = false;
   pthread_mutex_lock(&g_sem_mtx);
   struct nv_sem_slot *s = &g_sem_slots[sid];
   if (s->active && s->is_cu_event && s->cu_event == cu_event) {
      if (seq > s->cu_armed_seq) s->cu_armed_seq = seq;
      if (seq > s->val) {
         s->val = seq;
         sem_pool_write_with_err(sid, seq, cu_err);
         changed = true;
      }
   }
   pthread_mutex_unlock(&g_sem_mtx);
   if (changed) sem_pool_notify_host();
}

void nv_vkd_cu_event_slot_free(void *cu_event) {
   if (!cu_event) return;
   pthread_mutex_lock(&g_sem_mtx);
   for (uint32_t i = 0; i < g_sem_hi; i++) {
      if (g_sem_slots[i].active && g_sem_slots[i].is_cu_event && g_sem_slots[i].cu_event == cu_event) {
         g_sem_slots[i].active = false;
         g_sem_slots[i].is_cu_event = false;
         g_sem_slots[i].cu_event = NULL;
         break;
      }
   }
   while (g_sem_hi > 0 && !g_sem_slots[g_sem_hi - 1U].active) g_sem_hi--;
   pthread_mutex_unlock(&g_sem_mtx);
}

void nv_vkd_cu_event_slot_free_session(uint64_t session_id) {
   pthread_mutex_lock(&g_sem_mtx);
   for (uint32_t i = 0; i < g_sem_hi; i++) {
      if (g_sem_slots[i].active && g_sem_slots[i].is_cu_event &&
          g_sem_slots[i].cu_session_id == session_id) {
         g_sem_slots[i].active = false;
         g_sem_slots[i].is_cu_event = false;
         g_sem_slots[i].cu_event = NULL;
      }
   }
   while (g_sem_hi > 0 && !g_sem_slots[g_sem_hi - 1U].active) g_sem_hi--;
   pthread_mutex_unlock(&g_sem_mtx);
}

void nv_vkd_cu_events_refresh(void) {
   bool changed = false;
   pthread_mutex_lock(&g_sem_mtx);
   uint32_t hi = g_sem_hi;
   for (uint32_t i = 0; i < hi; i++) {
      struct nv_sem_slot *s = &g_sem_slots[i];
      if (!s->active || !s->is_cu_event || !s->cu_event || s->cu_armed_seq <= s->val) continue;
      int32_t q = cuda_vkd_poll_event(s->cu_event);
      if (q != 600 /* CUDA_ERROR_NOT_READY */) {
         s->val = s->cu_armed_seq;
         sem_pool_write_with_err(i, s->val, q);
         changed = true;
      }
   }
   pthread_mutex_unlock(&g_sem_mtx);
   if (changed) sem_pool_notify_host();
}

static void *sem_poller_thread_main(void *arg) {
   (void)arg;
   int active_burst = 0;
   while (!g_stop && !__atomic_load_n(&g_ctrl->host_stop, __ATOMIC_ACQUIRE)) {
      bool any_changed = false;
      bool any_active = false;
      uint32_t cu_b = __atomic_exchange_n(&g_cu_event_burst, 0U, __ATOMIC_ACQ_REL);
      if ((int)cu_b > active_burst) active_burst = (int)cu_b;
      pthread_mutex_lock(&g_sem_mtx);
      uint32_t hi = g_sem_hi;
      for (uint32_t i = 0; i < hi; i++) {
         struct nv_sem_slot *s = &g_sem_slots[i];
         if (!s->active) continue;
         if (s->is_cu_event && s->cu_event) {
            if (s->cu_armed_seq > s->val) {
               any_active = true;
               int32_t q = cuda_vkd_poll_event(s->cu_event);
               if (q != 600 /* CUDA_ERROR_NOT_READY */) {
                  s->val = s->cu_armed_seq;
                  sem_pool_write_with_err(i, s->val, q);
                  any_changed = true;
               }
            }
            continue;
         }
         if (s->is_d3d12_fence && s->d3d12_fence) {
            any_active = true;
            uint64_t v = d3d12_vkd_fence_get_completed(s->d3d12_fence);
            if (v > s->val) {
               s->val = v;
               sem_pool_write(i, v);
               any_changed = true;
            }
            continue;
         }
         if (!s->ds || !s->ds->procs.vkGetSemaphoreCounterValue) continue;
         any_active = true;
         uint64_t v = 0;
         if (s->ds->procs.vkGetSemaphoreCounterValue(s->ds->dev, s->sem, &v) == VK_SUCCESS && v > s->val) {
            s->val = v;
            sem_pool_write(i, v);
            any_changed = true;
         }
      }
      pthread_mutex_unlock(&g_sem_mtx);
      if (any_changed) {
         sem_pool_notify_host();
         active_burst = 200; /* Stay at 50 us cadence for 10 ms after GPU activity */
      }
      if (!any_active) {
         usleep(2000);
      } else if (active_burst > 0) {
         active_burst--;
         usleep(25);
      } else {
         usleep(500);
      }
   }
   return NULL;
}

static struct vkd_client *get_or_create_session(uint64_t sid) {
   pthread_mutex_lock(&g_sess_mtx);
   for (int i = 0; i < VKD_MAX_SESSIONS; i++) {
      if (g_sessions[i] && g_sessions[i]->session_id == sid) {
         struct vkd_client *c = g_sessions[i];
         pthread_mutex_unlock(&g_sess_mtx);
         return c;
      }
   }
   struct vkd_client *c = calloc(1, sizeof(*c));
   if (c) {
      c->session_id = sid;
      pthread_rwlock_init(&c->devs_lock, NULL);
      pthread_mutex_init(&c->lock, NULL);
      for (int i = 0; i < VKD_MAX_SESSIONS; i++) {
         if (!g_sessions[i]) { g_sessions[i] = c; break; }
      }
   }
   pthread_mutex_unlock(&g_sess_mtx);
   return c;
}

static void destroy_dev_state(struct vkd_dev_state *ds);

static void destroy_session(uint64_t sid) {
   cuda_vkd_destroy_session(sid);
   struct vkd_client *c = NULL;
   pthread_mutex_lock(&g_sess_mtx);
   for (int i = 0; i < VKD_MAX_SESSIONS; i++) {
      if (g_sessions[i] && g_sessions[i]->session_id == sid) {
         c = g_sessions[i];
         g_sessions[i] = NULL;
         break;
      }
   }
   pthread_mutex_unlock(&g_sess_mtx);
   if (!c) { d3d12_vkd_destroy_session(sid); return; }
   d3d12_vkd_destroy_session(sid);
   while (c->devs) {
      struct vkd_dev_state *d = c->devs;
      c->devs = d->next;
      destroy_dev_state(d);
   }
   if (c->inst && g_be.destroy_instance) g_be.destroy_instance(c->inst, NULL);
   pthread_rwlock_destroy(&c->devs_lock);
   pthread_mutex_destroy(&c->lock);
   free(c);

   if (g_bridge) {
      bool any_left = false;
      pthread_mutex_lock(&g_sess_mtx);
      for (int i = 0; i < VKD_MAX_SESSIONS; i++) {
         if (g_sessions[i] != NULL) { any_left = true; break; }
      }
      pthread_mutex_unlock(&g_sess_mtx);
      if (!any_left) {
         struct nv_hud_gpu_stats *hud = (struct nv_hud_gpu_stats *)(g_bridge + NV_BRIDGE_HUD_OFF);
         if (__atomic_load_n(&hud->pso_active, __ATOMIC_RELAXED) == 0U &&
             __atomic_load_n(&hud->pso_queued, __ATOMIC_RELAXED) == 0U) {
            __atomic_store_n(&hud->pso_compiled_total, 0U, __ATOMIC_RELAXED);
            __atomic_store_n(&hud->pso_last_ms, 0U, __ATOMIC_RELAXED);
         }
      }
   }
}

static struct vkd_dev_state *find_dev(struct vkd_client *c, uint64_t h) {
   struct vkd_dev_state *found = NULL;
   pthread_rwlock_rdlock(&c->devs_lock);
   for (struct vkd_dev_state *d = c->devs; d; d = d->next) {
      if ((uint64_t)d->dev == h) { found = d; break; }
   }
   pthread_rwlock_unlock(&c->devs_lock);
   return found;
}

static struct vkd_dev_state *first_dev(struct vkd_client *c) {
   pthread_rwlock_rdlock(&c->devs_lock);
   struct vkd_dev_state *d = c->devs;
   pthread_rwlock_unlock(&c->devs_lock);
   return d;
}

static void dev_mem_insert(struct vkd_dev_state *ds, uint64_t mh, uint32_t slab_idx,
                           uint64_t sub_off, uint64_t g_ram_off, uint64_t alloc_size) {
   struct nv_mem_rec *r = calloc(1, sizeof(*r));
   if (!r) return;
   r->mem_handle = mh;
   r->slab_idx = slab_idx;
   r->sub_off = sub_off;
   r->g_ram_off = g_ram_off;
   r->alloc_size = alloc_size;
   uint32_t b = mem_hash(mh);
   pthread_mutex_lock(&ds->mem_mtx);
   r->next = ds->mem_hash[b];
   ds->mem_hash[b] = r;
   pthread_mutex_unlock(&ds->mem_mtx);
}

static bool dev_mem_lookup(struct vkd_dev_state *ds, uint64_t mh,
                           uint64_t *out_g_ram_off, uint64_t *out_alloc_size) {
   uint32_t b = mem_hash(mh);
   pthread_mutex_lock(&ds->mem_mtx);
   for (struct nv_mem_rec *r = ds->mem_hash[b]; r; r = r->next) {
      if (r->mem_handle == mh) {
         *out_g_ram_off = r->g_ram_off;
         *out_alloc_size = r->alloc_size;
         pthread_mutex_unlock(&ds->mem_mtx);
         return true;
      }
   }
   pthread_mutex_unlock(&ds->mem_mtx);
   return false;
}

static void dev_mem_remove_and_free_cma(struct vkd_dev_state *ds, uint64_t mh) {
   uint32_t b = mem_hash(mh);
   struct nv_mem_rec *doomed = NULL;
   pthread_mutex_lock(&ds->mem_mtx);
   for (struct nv_mem_rec **pp = &ds->mem_hash[b]; *pp; pp = &(*pp)->next) {
      if ((*pp)->mem_handle == mh) {
         doomed = *pp;
         *pp = doomed->next;
         break;
      }
   }
   pthread_mutex_unlock(&ds->mem_mtx);
   if (doomed) {
      cma_subfree(doomed->slab_idx, doomed->sub_off, doomed->alloc_size);
      free(doomed);
   }
}

/* Allocate HOST_VISIBLE Vulkan memory backed by a zero-copy 1:1 DART CMA slab! */
static VkResult alloc_host_visible_cma(struct vkd_dev_state *ds,
                                       const VkMemoryAllocateInfo *ai,
                                       VkDeviceMemory *out_mem) {
   uint32_t slab_idx = 0;
   uint64_t sub_off = 0, g_ram_off = 0, aligned_sz = 0;
   void *host_ptr = NULL;
   if (!ds->has_ext_host_mem ||
       !cma_suballoc(ai->allocationSize, &slab_idx, &sub_off, &g_ram_off, &host_ptr, &aligned_sz)) {
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   uint32_t mt = ai->memoryTypeIndex;
   if (ds->get_mem_host_ptr_props) {
      VkMemoryHostPointerPropertiesEXT hpp = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT,
      };
      if (ds->get_mem_host_ptr_props(ds->dev,
             VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
             host_ptr, &hpp) == VK_SUCCESS) {
         if (!(hpp.memoryTypeBits & (1U << mt))) {
            /* Pick a compatible HOST_VISIBLE type */
            uint32_t want = ds->mem_props.memoryTypes[mt].propertyFlags;
            uint32_t chosen = UINT32_MAX;
            for (uint32_t i = 0; i < ds->mem_props.memoryTypeCount; i++) {
               if ((hpp.memoryTypeBits & (1U << i)) &&
                   (ds->mem_props.memoryTypes[i].propertyFlags & want) == want) {
                  chosen = i; break;
               }
            }
            if (chosen == UINT32_MAX) {
               for (uint32_t i = 0; i < ds->mem_props.memoryTypeCount; i++) {
                  if (hpp.memoryTypeBits & (1U << i)) { chosen = i; break; }
               }
            }
            if (chosen != UINT32_MAX) mt = chosen;
         }
      }
   }

   VkImportMemoryHostPointerInfoEXT imp = {
      .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
      .pNext = ai->pNext,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
      .pHostPointer = host_ptr,
   };
   VkMemoryAllocateInfo ai_mod = *ai;
   ai_mod.pNext = &imp;
   ai_mod.allocationSize = aligned_sz;
   ai_mod.memoryTypeIndex = mt;

   VkDeviceMemory mem = VK_NULL_HANDLE;
   VkResult vr = ds->procs.vkAllocateMemory(ds->dev, &ai_mod, NULL, &mem);
   if (vr != VK_SUCCESS) {
      fprintf(stderr, "[nvidia-vkd] ImportHostPointer(sz=%llu mt=%u ptr=%p) failed: %d\n",
              (unsigned long long)aligned_sz, mt, host_ptr, (int)vr);
      cma_subfree(slab_idx, sub_off, aligned_sz);
      return vr;
   }
   dev_mem_insert(ds, (uint64_t)mem, slab_idx, sub_off, g_ram_off, aligned_sz);
   *out_mem = mem;
   return VK_SUCCESS;
}

#include "gen_vk_thunk_server.inc"

static int64_t vkd_exec_fused_submit(struct vkd_dev_state *ds0, bool is_submit2,
                                     uint8_t *body, uint32_t blen, struct vkd_qworker *qw_diag);
static int64_t vkd_qworker_enqueue(struct vkd_dev_state *ds, uint64_t qh,
                                   uint32_t op, const uint8_t *body, uint32_t blen);
static void    vkd_qworker_drain_all(struct vkd_dev_state *ds);

/* ============================================================================
 * SPSC Command Ring Workers (reads Wine's direct hv_vm_map ring slab!)
 * Zero-copy in-place dispatch + batched read_pos/telemetry updates (eliminates
 * ~7.5M/s cross-core atomic cache-line bounces & 3.7M/s scratch memcpys!).
 * ============================================================================ */
static struct vkd_ring_worker g_d3d12_ring_workers[NVK_VKD_TOTAL_RING_SLOTS];
static bool                   g_d3d12_ring_active = false;

static void *vkd_ring_worker_main(void *arg) {
   struct vkd_ring_worker *w = (struct vkd_ring_worker *)arg;
   uint32_t irq_seq = 0;
   bool had_work = false;
   uint64_t local_recs = 0;

   /* Dedicated window-batched slot 15 loop: zero overhead on single-CL flushes,
    * chunked self+helper multi-core replay on multi-CL bursts, and per-window
    * g_stat_ring_busy_ticks[15] updates for accurate [d3d12-gpu-ts] s15 accounting! */
   if (w->slot == 15U) {
      for (;;) {
         uint32_t rp = 0;
         const struct nvk_vkd_ring_rec *first_rec = nvk_vkd_ring_peek(w->view, &rp, &irq_seq, &had_work);
         if (!first_rec) {
            d3d12_vkd_cl_pool_join_all();
            d3d12_vkd_flush_pending_queues();
            break;
         }

         for (;;) {
            uint32_t wp = __atomic_load_n(&w->view.hdr->write_pos, __ATOMIC_ACQUIRE);
            if (rp == wp) break;

            uint64_t bt0 = nvk_vkd_cntvct();
            uint32_t rp_commit = rp;
            uint64_t win_recs = 0;
            bool hit_ring_barrier = false;
            rp = d3d12_vkd_slot15_drain_window(w->view.data, w->view.mask, rp, wp,
                                               &w->view.hdr->write_pos,
                                               &win_recs, &hit_ring_barrier);
            local_recs += win_recs;

            if (__builtin_expect(hit_ring_barrier, 0)) {
               struct nvk_vkd_ring_rec *rec =
                  (struct nvk_vkd_ring_rec *)(w->view.data + (rp & w->view.mask));
               uint32_t rsz = rec->rec_size;
               d3d12_vkd_cl_pool_join_all();
               d3d12_vkd_note_multiring();
               d3d12_vkd_flush_pending_queues();
               if (rp != rp_commit) {
                  nvk_vkd_ring_consume(w->view, rp_commit, rp - rp_commit);
                  rp_commit = rp;
               }
               __atomic_fetch_add(&g_stat_ring_busy_ticks[15], nvk_vkd_cntvct() - bt0, __ATOMIC_RELAXED);
               if (rec->payload_len >= sizeof(struct d3d12_w_ring_barrier)) {
                  struct d3d12_w_ring_barrier bar;
                  memcpy(&bar, (const uint8_t *)(rec + 1), sizeof(bar));
                  uint32_t rem = bar.mask & ((1U << NVK_VKD_TOTAL_RING_SLOTS) - 1U) & ~(1U << 15U);
                  uint32_t spins = 0;
                  while (rem) {
                     if (g_stop || __atomic_load_n(&g_ctrl->host_stop, __ATOMIC_ACQUIRE) ||
                         __atomic_load_n(&w->view.hdr->closed, __ATOMIC_ACQUIRE))
                        break;
                     uint32_t next_rem = 0;
                     for (uint32_t s = 0; s < NVK_VKD_TOTAL_RING_SLOTS; s++) {
                        if (!(rem & (1U << s))) continue;
                        struct vkd_ring_worker *tw = &g_d3d12_ring_workers[s];
                        if (!tw->started || !tw->view.hdr) continue;
                        uint32_t trp = __atomic_load_n(&tw->view.hdr->read_pos, __ATOMIC_ACQUIRE);
                        if ((int32_t)(trp - bar.target_wp[s]) < 0 &&
                            !__atomic_load_n(&tw->view.hdr->closed, __ATOMIC_ACQUIRE)) {
                           next_rem |= (1U << s);
                        }
                     }
                     rem = next_rem;
                     if (!rem) break;
                     if (spins < 4000U) { __asm__ __volatile__("yield" ::: "memory"); }
                     else if (spins < 8000U) { sched_yield(); }
                     else { struct timespec ts = { 0, 50000 }; nanosleep(&ts, NULL); }
                     spins++;
                  }
               }
               rp += rsz;
               local_recs++;
               bt0 = nvk_vkd_cntvct();
            } else if (rp == rp_commit && rp != wp) {
               /* Non-D3D12 record on slot 15 */
               struct nvk_vkd_ring_rec *rec =
                  (struct nvk_vkd_ring_rec *)(w->view.data + (rp & w->view.mask));
               if (rec->opcode != NVK_VKD_REC_WRAP && rec->opcode != NVK_VKD_REC_SYNC_MARKER && rec->payload_len > 0) {
                  int64_t rv = 0;
                  bool is_pso = (rec->opcode == VK_THUNK_FN_vkCreateGraphicsPipelines ||
                                 rec->opcode == VK_THUNK_FN_vkCreateComputePipelines ||
                                 rec->opcode == VK_THUNK_FN_vkCreateRayTracingPipelinesKHR ||
                                 rec->opcode == VK_THUNK_FN_vkCreateRayTracingPipelinesNV);
                  if (is_pso) nv_vkd_pso_compile_begin(1U);
                  vkd_gen_dispatch(w->ds->client, &w->ds->procs, rec->opcode,
                                   (uint8_t *)(rec + 1), rec->payload_len, NULL, &rv);
                  if (is_pso) nv_vkd_pso_compile_end(1U);
                  local_recs++;
               }
               rp += rec->rec_size;
            }

            /* Update busy ticks per window so [d3d12-gpu-ts] s15_ticks reflects every submit! */
            __atomic_fetch_add(&g_stat_ring_busy_ticks[15], nvk_vkd_cntvct() - bt0, __ATOMIC_RELAXED);

            /* If we caught up to write_pos, flush any remaining micro-submits before advancing read_pos */
            uint32_t wp_now = __atomic_load_n(&w->view.hdr->write_pos, __ATOMIC_ACQUIRE);
            if (rp == wp_now)
               d3d12_vkd_flush_pending_queues();
            if (rp != rp_commit)
               nvk_vkd_ring_consume(w->view, rp_commit, rp - rp_commit);
            if (local_recs >= 256U || rp == wp_now) {
               __atomic_fetch_add(&g_stat_ring_recs, local_recs, __ATOMIC_RELAXED);
               local_recs = 0;
            }
            if (rp == wp_now) break;
         }
      }
      if (local_recs > 0)
         __atomic_fetch_add(&g_stat_ring_recs, local_recs, __ATOMIC_RELAXED);
      return NULL;
   }

   for (;;) {
      uint32_t rp = 0;
      const struct nvk_vkd_ring_rec *first_rec = nvk_vkd_ring_peek(w->view, &rp, &irq_seq, &had_work);
      if (!first_rec) break;

      /* Snapshot write_pos once and drain up to 2048 records without bouncing producer cache line! */
      uint64_t bt0 = nvk_vkd_cntvct();
      uint32_t wp = __atomic_load_n(&w->view.hdr->write_pos, __ATOMIC_ACQUIRE);
      uint32_t rp_commit = rp;
      uint32_t batch_cnt = 0;
      while (rp != wp && batch_cnt < 2048U) {
         struct nvk_vkd_ring_rec *rec =
            (struct nvk_vkd_ring_rec *)(w->view.data + (rp & w->view.mask));
         uint32_t rsz = rec->rec_size;
         uint32_t op = rec->opcode;
         uint32_t plen = rec->payload_len;
         if (op == NVK_VKD_REC_WRAP) {
            rp += rsz;
            continue;
         }
         bool flush_now = false;
         if (op == D3D12_OP_RING_BARRIER && plen >= sizeof(struct d3d12_w_ring_barrier)) {
            /* Commit all records consumed BEFORE this barrier so sibling ring workers
             * waiting on our slot observe read_pos advance (deadlock-free DAG!). */
            d3d12_vkd_note_multiring();
            if (w->slot == 15U) d3d12_vkd_flush_pending_queues();
            if (rp != rp_commit) {
               nvk_vkd_ring_consume(w->view, rp_commit, rp - rp_commit);
               rp_commit = rp;
            }
            __atomic_fetch_add(&g_stat_ring_busy_ticks[w->slot], nvk_vkd_cntvct() - bt0, __ATOMIC_RELAXED);
            struct d3d12_w_ring_barrier bar;
            memcpy(&bar, (const uint8_t *)(rec + 1), sizeof(bar));
            uint32_t rem = bar.mask & ((1U << NVK_VKD_TOTAL_RING_SLOTS) - 1U) & ~(1U << w->slot);
            uint32_t spins = 0;
            while (rem) {
               if (g_stop || __atomic_load_n(&g_ctrl->host_stop, __ATOMIC_ACQUIRE) ||
                   __atomic_load_n(&w->view.hdr->closed, __ATOMIC_ACQUIRE))
                  break;
               uint32_t next_rem = 0;
               for (uint32_t s = 0; s < NVK_VKD_TOTAL_RING_SLOTS; s++) {
                  if (!(rem & (1U << s))) continue;
                  struct vkd_ring_worker *tw = &g_d3d12_ring_workers[s];
                  if (!tw->started || !tw->view.hdr) continue;
                  uint32_t trp = __atomic_load_n(&tw->view.hdr->read_pos, __ATOMIC_ACQUIRE);
                  if ((int32_t)(trp - bar.target_wp[s]) < 0 &&
                      !__atomic_load_n(&tw->view.hdr->closed, __ATOMIC_ACQUIRE)) {
                     next_rem |= (1U << s);
                  }
               }
               rem = next_rem;
               if (!rem) break;
               if (spins < 4000U) { __asm__ __volatile__("yield" ::: "memory"); }
               else if (spins < 8000U) { sched_yield(); }
               else { struct timespec ts = { 0, 50000 }; nanosleep(&ts, NULL); }
               spins++;
            }
            bt0 = nvk_vkd_cntvct();
            local_recs++;
         } else if (op != NVK_VKD_REC_SYNC_MARKER && plen > 0) {
            uint8_t *pay = (uint8_t *)(rec + 1);
            if (D3D12_IS_OP(op)) {
               d3d12_vkd_dispatch_ring(op, pay, plen);
               if (op == D3D12_OP_SC_PRESENT)
                  flush_now = true;
            } else if (op == 0xFFFF000DU /* END_CMDBUF */) {
               if (plen >= 8 && w->ds->procs.vkEndCommandBuffer) {
                  VkCommandBuffer cb_h;
                  memcpy(&cb_h, pay, 8);
                  w->ds->procs.vkEndCommandBuffer(cb_h);
               }
               flush_now = true;
            } else if (op == 0xFFFF000EU /* RESET_CMDBUF */) {
               struct { uint64_t cb; uint32_t flags, _p; } req2;
               if (plen >= sizeof(req2) && w->ds->procs.vkResetCommandBuffer) {
                  memcpy(&req2, pay, sizeof(req2));
                  w->ds->procs.vkResetCommandBuffer((VkCommandBuffer)req2.cb, req2.flags);
               }
            } else if (op == 0xFFFF000AU /* RESET_CMD_POOL */) {
               struct { uint64_t dev, pool; uint32_t flags, _p; } req2;
               if (plen >= sizeof(req2) && w->ds->procs.vkResetCommandPool) {
                  memcpy(&req2, pay, sizeof(req2));
                  w->ds->procs.vkResetCommandPool(w->ds->dev, (VkCommandPool)req2.pool, req2.flags);
               }
            } else if (op == 0xFFFF0034U /* DESTROY_IVIEW */) {
               struct { uint64_t dev, v; } req2;
               if (plen >= sizeof(req2) && w->ds->procs.vkDestroyImageView) {
                  memcpy(&req2, pay, sizeof(req2));
                  w->ds->procs.vkDestroyImageView(w->ds->dev, (VkImageView)req2.v, NULL);
               }
            } else if (op == 0xFFFF0026U /* ASYNC_QUEUE_SUBMIT */ ||
                       op == 0xFFFF0027U /* ASYNC_QUEUE_SUBMIT2 */ ||
                       op == 0xFFFF0028U /* ASYNC_QUEUE_SUBMIT_BARRIER */ ||
                       op == 0xFFFF0029U /* ASYNC_QUEUE_SUBMIT2_BARRIER */) {
               const uint32_t bar_sz = 8U + NVK_VKD_TOTAL_RING_SLOTS * 4U;
               if (plen >= bar_sz + 24U) {
                  uint64_t qh = 0;
                  memcpy(&qh, pay + bar_sz, 8);
                  uint32_t sub_op = (op == 0xFFFF0027U || op == 0xFFFF0029U) ? 0xFFFF0027U : 0xFFFF0026U;
                  /* Always non-blocking handoff (<300 ns) to qh's dedicated guest submit thread!
                   * Cross-queue binary semaphore dependencies are recorded in bsem_tab and
                   * waited on inside qh's own thread so ring_worker[7] NEVER stalls and
                   * cross-queue timeline wait-before-signal can NEVER deadlock! */
                  vkd_qworker_enqueue(w->ds, qh, sub_op, pay, plen);
               }
               flush_now = true;
            } else if (op == NVK_VKD_REC_HINT_BDA_VA) {
               /* NVK-only BDA hint; ignore cleanly */
            } else {
               if (op == VK_THUNK_FN_vkCmdCuLaunchKernelNVX)
                  __atomic_fetch_add(&g_stat_cu_launches, 1, __ATOMIC_RELAXED);
               int64_t rv = 0;
               bool is_pso = (op == VK_THUNK_FN_vkCreateGraphicsPipelines ||
                              op == VK_THUNK_FN_vkCreateComputePipelines ||
                              op == VK_THUNK_FN_vkCreateRayTracingPipelinesKHR ||
                              op == VK_THUNK_FN_vkCreateRayTracingPipelinesNV);
               if (is_pso) nv_vkd_pso_compile_begin(1U);
               vkd_gen_dispatch(w->ds->client, &w->ds->procs, op, pay, plen, NULL, &rv);
               if (is_pso) nv_vkd_pso_compile_end(1U);
            }
            local_recs++;
         }
         rp += rsz;
         batch_cnt++;
         if (flush_now) break;
      }
      /* Always flush any coalesced D3D12 QueueExecs BEFORE advancing slot 15 read_pos
       * so both host vm_ring_drain() and sibling ring workers waiting on slot 15's
       * read_pos observe ExecuteCommandLists already submitted! */
      if (w->slot == 15U)
         d3d12_vkd_flush_pending_queues();
      nvk_vkd_ring_consume(w->view, rp_commit, rp - rp_commit);
      __atomic_fetch_add(&g_stat_ring_busy_ticks[w->slot], nvk_vkd_cntvct() - bt0, __ATOMIC_RELAXED);
      if (local_recs >= 256U || rp == wp) {
         __atomic_fetch_add(&g_stat_ring_recs, local_recs, __ATOMIC_RELAXED);
         local_recs = 0;
      }
   }
   if (local_recs > 0)
      __atomic_fetch_add(&g_stat_ring_recs, local_recs, __ATOMIC_RELAXED);
   return NULL;
}

static void destroy_swapchain_pack_resources(struct vkd_dev_state *ds, struct vkd_swapchain *sc) {
   if (sc->pack_cmd_pool && ds->procs.vkDestroyCommandPool)
      ds->procs.vkDestroyCommandPool(ds->dev, sc->pack_cmd_pool, NULL);
   sc->pack_cmd_pool = VK_NULL_HANDLE;
   if (sc->pack_sem && ds->procs.vkDestroySemaphore)
      ds->procs.vkDestroySemaphore(ds->dev, sc->pack_sem, NULL);
   sc->pack_sem = VK_NULL_HANDLE;
   for (uint32_t i = 0; i < sc->image_count; i++) {
      if (sc->pack_views[i] && ds->procs.vkDestroyImageView)
         ds->procs.vkDestroyImageView(ds->dev, sc->pack_views[i], NULL);
      sc->pack_views[i] = VK_NULL_HANDLE;
      if (sc->pack_vram_bufs[i] && ds->procs.vkDestroyBuffer)
         ds->procs.vkDestroyBuffer(ds->dev, sc->pack_vram_bufs[i], NULL);
      sc->pack_vram_bufs[i] = VK_NULL_HANDLE;
      if (sc->pack_vram_mems[i] && ds->procs.vkFreeMemory)
         ds->procs.vkFreeMemory(ds->dev, sc->pack_vram_mems[i], NULL);
      sc->pack_vram_mems[i] = VK_NULL_HANDLE;
      sc->pack_desc_sets[i] = VK_NULL_HANDLE;
      sc->pack_cmd_bufs[i] = VK_NULL_HANDLE;
   }
   if (sc->pack_desc_pool && ds->procs.vkDestroyDescriptorPool)
      ds->procs.vkDestroyDescriptorPool(ds->dev, sc->pack_desc_pool, NULL);
   sc->pack_desc_pool = VK_NULL_HANDLE;
   if (sc->pack_pipeline && ds->procs.vkDestroyPipeline)
      ds->procs.vkDestroyPipeline(ds->dev, sc->pack_pipeline, NULL);
   sc->pack_pipeline = VK_NULL_HANDLE;
   if (sc->pack_pipe_layout && ds->procs.vkDestroyPipelineLayout)
      ds->procs.vkDestroyPipelineLayout(ds->dev, sc->pack_pipe_layout, NULL);
   sc->pack_pipe_layout = VK_NULL_HANDLE;
   if (sc->pack_ds_layout && ds->procs.vkDestroyDescriptorSetLayout)
      ds->procs.vkDestroyDescriptorSetLayout(ds->dev, sc->pack_ds_layout, NULL);
   sc->pack_ds_layout = VK_NULL_HANDLE;
   sc->pack_mode = 0U;
}

/* ============================================================================
 * Per-VkQueue Async Submit Workers (0xFFFF0026/0xFFFF0027)
 * Every VkQueue gets its own dedicated guest thread (strict FIFO per queue,
 * 100% concurrent across queues -> zero timeline wait-before-signal deadlock,
 * and Wine's vkd3d_queue returns in ~3 us instead of stalling 180 us/submit!).
 * ============================================================================ */
static void vkd_strip_pnext(const void **head, VkStructureType st) {
   const VkBaseInStructure **pp = (const VkBaseInStructure **)head;
   while (*pp) {
      if ((*pp)->sType == st) {
         *pp = (*pp)->pNext;
      } else {
         pp = (const VkBaseInStructure **)&((VkBaseOutStructure *)(*pp))->pNext;
      }
   }
}

static int64_t vkd_exec_fused_submit(struct vkd_dev_state *ds0, bool is_submit2,
                                     uint8_t *body, uint32_t blen, struct vkd_qworker *qw_diag) {
   struct { uint32_t wait_mask; uint32_t _pad; uint32_t req_wp[NVK_VKD_TOTAL_RING_SLOTS]; } bar;
   if (blen < sizeof(bar) + 24U) return VK_ERROR_DEVICE_LOST;
   if (qw_diag) __atomic_store_n(&qw_diag->state, 2U, __ATOMIC_RELEASE);
   memcpy(&bar, body, sizeof(bar));
   bool bar_waited = false;
   uint64_t cbar_t = 0, xbar_t = 0;
   uint32_t wm = bar.wait_mask;
   while (wm) {
      uint32_t s = (uint32_t)__builtin_ctz(wm);
      wm &= ~(1U << s);
      if (s < NVK_VKD_TOTAL_RING_SLOTS && ds0->workers[s].view.hdr) {
         struct nvk_vkd_ring_hdr *rh = ds0->workers[s].view.hdr;
         if ((int32_t)(__atomic_load_n(&rh->read_pos, __ATOMIC_ACQUIRE) - bar.req_wp[s]) < 0) {
            uint64_t ts0 = nvk_vkd_cntvct();
            bar_waited = true;
            uint32_t spins = 0;
            bool warned = false;
            const uint64_t warn_ticks = nvk_vkd_cntfrq() * 2ULL;
            while ((int32_t)(__atomic_load_n(&rh->read_pos, __ATOMIC_ACQUIRE) - bar.req_wp[s]) < 0) {
               if (__atomic_load_n(&rh->closed, __ATOMIC_ACQUIRE) || g_stop) break;
               if (!warned && (nvk_vkd_cntvct() - ts0) > warn_ticks) {
                  warned = true;
                  fprintf(stderr, "[nvidia-vkd] WARN: fused_submit barrier stall >2s on slot=%u rp=%u req_wp=%u wp=%u\n",
                          s, __atomic_load_n(&rh->read_pos, __ATOMIC_ACQUIRE), bar.req_wp[s],
                          __atomic_load_n(&rh->write_pos, __ATOMIC_ACQUIRE));
               }
               if (++spins >= 128U) { sched_yield(); spins = 0; }
               else { nvk_vkd_cpu_pause(); }
            }
            uint64_t dt = nvk_vkd_cntvct() - ts0;
            if (s < 8U) cbar_t += dt; else xbar_t += dt;
         }
      }
   }
   if (bar_waited) {
      __atomic_fetch_add(&g_stat_sub_bar_hits, 1, __ATOMIC_RELAXED);
      if (cbar_t) __atomic_fetch_add(&g_stat_sub_cbar_ticks, cbar_t, __ATOMIC_RELAXED);
      if (xbar_t) __atomic_fetch_add(&g_stat_sub_xbar_ticks, xbar_t, __ATOMIC_RELAXED);
   }
   uint8_t *sbody = body + sizeof(bar);
   uint32_t sblen = blen - (uint32_t)sizeof(bar);
   struct { uint64_t q; uint32_t cnt, _p; uint64_t fence; } shdr;
   memcpy(&shdr, sbody, sizeof(shdr));
   uint64_t arr_off = 0; memcpy(&arr_off, sbody + sblen - 8, 8);
   __atomic_fetch_add(&g_stat_submits, 1, __ATOMIC_RELAXED);
   if (qw_diag) __atomic_store_n(&qw_diag->state, 3U, __ATOMIC_RELEASE);
   uint64_t t_vk0 = nvk_vkd_cntvct();
   int64_t ret = VK_ERROR_DEVICE_LOST;
   if (!is_submit2) {
      VkSubmitInfo *sis = NULL;
      if (arr_off > 0 && shdr.cnt > 0) {
         void *vp = (void *)arr_off;
         if (thunk_reloc_ptr(sbody, sblen, &vp, shdr.cnt * sizeof(VkSubmitInfo))) {
            sis = (VkSubmitInfo *)vp;
            for (uint32_t i = 0; i < shdr.cnt; i++) {
               thunk_reloc_VkSubmitInfo(sbody, sblen, &sis[i]);
               vkd_strip_pnext(&sis[i].pNext, VK_STRUCTURE_TYPE_LATENCY_SUBMISSION_PRESENT_ID_NV);
            }
         }
      }
      ret = ds0->procs.vkQueueSubmit ? (int64_t)ds0->procs.vkQueueSubmit((VkQueue)shdr.q, shdr.cnt, sis, (VkFence)shdr.fence) : VK_ERROR_DEVICE_LOST;
   } else {
      VkSubmitInfo2 *sis = NULL;
      if (arr_off > 0 && shdr.cnt > 0) {
         void *vp = (void *)arr_off;
         if (thunk_reloc_ptr(sbody, sblen, &vp, shdr.cnt * sizeof(VkSubmitInfo2))) {
            sis = (VkSubmitInfo2 *)vp;
            for (uint32_t i = 0; i < shdr.cnt; i++) {
               thunk_reloc_VkSubmitInfo2(sbody, sblen, &sis[i]);
               vkd_strip_pnext(&sis[i].pNext, VK_STRUCTURE_TYPE_LATENCY_SUBMISSION_PRESENT_ID_NV);
            }
         }
      }
      ret = ds0->procs.vkQueueSubmit2 ? (int64_t)ds0->procs.vkQueueSubmit2((VkQueue)shdr.q, shdr.cnt, sis, (VkFence)shdr.fence) : VK_ERROR_DEVICE_LOST;
   }
   __atomic_fetch_add(&g_stat_sub_vk_ticks, nvk_vkd_cntvct() - t_vk0, __ATOMIC_RELAXED);
   return ret;
}

static inline uint32_t vkd_bsem_hash(uint64_t h) {
   h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
   return (uint32_t)(h & (VKD_BSEM_BUCKETS - 1U));
}

static void vkd_bsem_record_signal(struct vkd_dev_state *ds, uint64_t sem,
                                   struct vkd_qworker *qw, uint64_t seq) {
   if (!ds || !sem) return;
   pthread_mutex_lock(&ds->bsem_mtx);
   uint32_t h = vkd_bsem_hash(sem);
   uint32_t free_idx = UINT32_MAX;
   for (uint32_t probe = 0; probe < 16U; probe++) {
      uint32_t idx = (h + probe) & (VKD_BSEM_BUCKETS - 1U);
      if (ds->bsem_tab[idx].sem == sem) {
         ds->bsem_tab[idx].sig_qw = qw;
         ds->bsem_tab[idx].sig_seq = seq;
         pthread_mutex_unlock(&ds->bsem_mtx);
         return;
      }
      if (ds->bsem_tab[idx].sem == 0 && free_idx == UINT32_MAX)
         free_idx = idx;
   }
   uint32_t dst = (free_idx != UINT32_MAX) ? free_idx : h;
   ds->bsem_tab[dst].sem = sem;
   ds->bsem_tab[dst].sig_qw = qw;
   ds->bsem_tab[dst].sig_seq = seq;
   pthread_mutex_unlock(&ds->bsem_mtx);
}

static bool vkd_bsem_lookup(struct vkd_dev_state *ds, uint64_t sem,
                            struct vkd_qworker **out_qw, uint64_t *out_seq) {
   if (!ds || !sem) return false;
   pthread_mutex_lock(&ds->bsem_mtx);
   uint32_t h = vkd_bsem_hash(sem);
   for (uint32_t probe = 0; probe < 16U; probe++) {
      uint32_t idx = (h + probe) & (VKD_BSEM_BUCKETS - 1U);
      if (ds->bsem_tab[idx].sem == sem) {
         *out_qw = ds->bsem_tab[idx].sig_qw;
         *out_seq = ds->bsem_tab[idx].sig_seq;
         pthread_mutex_unlock(&ds->bsem_mtx);
         return (*out_qw != NULL && *out_seq > 0);
      }
   }
   pthread_mutex_unlock(&ds->bsem_mtx);
   return false;
}

static void vkd_bsem_forget(struct vkd_dev_state *ds, uint64_t sem) {
   if (!ds || !sem) return;
   pthread_mutex_lock(&ds->bsem_mtx);
   uint32_t h = vkd_bsem_hash(sem);
   for (uint32_t probe = 0; probe < 16U; probe++) {
      uint32_t idx = (h + probe) & (VKD_BSEM_BUCKETS - 1U);
      if (ds->bsem_tab[idx].sem == sem) {
         ds->bsem_tab[idx].sem = 0;
         ds->bsem_tab[idx].sig_qw = NULL;
         ds->bsem_tab[idx].sig_seq = 0;
         break;
      }
   }
   pthread_mutex_unlock(&ds->bsem_mtx);
}

static void vkd_qwork_add_dep(struct vkd_qwork_item *it, struct vkd_qworker *self,
                              struct vkd_qworker *sig_qw, uint64_t sig_seq) {
   if (!sig_qw || sig_qw == self || sig_seq == 0) return;
   for (uint32_t i = 0; i < it->dep_cnt; i++) {
      if (it->deps[i].qw == sig_qw) {
         if (sig_seq > it->deps[i].seq) it->deps[i].seq = sig_seq;
         return;
      }
   }
   if (it->dep_cnt < VKD_QWORK_MAX_DEPS) {
      it->deps[it->dep_cnt].qw = sig_qw;
      it->deps[it->dep_cnt].seq = sig_seq;
      it->dep_cnt++;
   }
}

/* Scan packed submit payload (before pointer relocation) to:
 *  1) Collect exact (sig_qw, sig_seq) dependencies for any cross-queue binary semaphore waits
 *  2) Record (qw, next_seq) for any binary semaphore signals in this submit. */
static void vkd_qwork_scan_bsems(struct vkd_dev_state *ds, struct vkd_qworker *qw,
                                 uint64_t next_seq, bool is_submit2,
                                 const uint8_t *body, uint32_t blen,
                                 struct vkd_qwork_item *it) {
   const uint32_t bar_sz = 8U + NVK_VKD_TOTAL_RING_SLOTS * 4U;
   if (blen < bar_sz + 32U) return;
   const uint8_t *sbody = body + bar_sz;
   uint32_t sblen = blen - bar_sz;
   struct { uint64_t q; uint32_t cnt, _p; uint64_t fence; } shdr;
   memcpy(&shdr, sbody, sizeof(shdr));
   uint64_t arr_off = 0;
   memcpy(&arr_off, sbody + sblen - 8U, 8);
   if (arr_off == 0 || shdr.cnt == 0) return;
   if (is_submit2) {
      size_t off = (size_t)(arr_off - 1U);
      if (off + (size_t)shdr.cnt * sizeof(VkSubmitInfo2) > sblen) return;
      const VkSubmitInfo2 *sis = (const VkSubmitInfo2 *)(sbody + off);
      for (uint32_t i = 0; i < shdr.cnt; i++) {
         uint64_t woff = (uint64_t)(uintptr_t)sis[i].pWaitSemaphoreInfos;
         if (woff > 0 && sis[i].waitSemaphoreInfoCount > 0 &&
             (size_t)(woff - 1U) + (size_t)sis[i].waitSemaphoreInfoCount * sizeof(VkSemaphoreSubmitInfo) <= sblen) {
            const VkSemaphoreSubmitInfo *ws = (const VkSemaphoreSubmitInfo *)(sbody + (woff - 1U));
            for (uint32_t w = 0; w < sis[i].waitSemaphoreInfoCount; w++) {
               if (ws[w].value == 0) {
                  struct vkd_qworker *sqw = NULL; uint64_t sseq = 0;
                  if (vkd_bsem_lookup(ds, (uint64_t)ws[w].semaphore, &sqw, &sseq))
                     vkd_qwork_add_dep(it, qw, sqw, sseq);
               }
            }
         }
         uint64_t soff = (uint64_t)(uintptr_t)sis[i].pSignalSemaphoreInfos;
         if (soff > 0 && sis[i].signalSemaphoreInfoCount > 0 &&
             (size_t)(soff - 1U) + (size_t)sis[i].signalSemaphoreInfoCount * sizeof(VkSemaphoreSubmitInfo) <= sblen) {
            const VkSemaphoreSubmitInfo *ss = (const VkSemaphoreSubmitInfo *)(sbody + (soff - 1U));
            for (uint32_t s = 0; s < sis[i].signalSemaphoreInfoCount; s++) {
               if (ss[s].value == 0)
                  vkd_bsem_record_signal(ds, (uint64_t)ss[s].semaphore, qw, next_seq);
            }
         }
      }
   } else {
      size_t off = (size_t)(arr_off - 1U);
      if (off + (size_t)shdr.cnt * sizeof(VkSubmitInfo) > sblen) return;
      const VkSubmitInfo *sis = (const VkSubmitInfo *)(sbody + off);
      for (uint32_t i = 0; i < shdr.cnt; i++) {
         uint64_t woff = (uint64_t)(uintptr_t)sis[i].pWaitSemaphores;
         if (woff > 0 && sis[i].waitSemaphoreCount > 0 &&
             (size_t)(woff - 1U) + (size_t)sis[i].waitSemaphoreCount * sizeof(VkSemaphore) <= sblen) {
            const VkSemaphore *ws = (const VkSemaphore *)(sbody + (woff - 1U));
            for (uint32_t w = 0; w < sis[i].waitSemaphoreCount; w++) {
               struct vkd_qworker *sqw = NULL; uint64_t sseq = 0;
               if (vkd_bsem_lookup(ds, (uint64_t)ws[w], &sqw, &sseq))
                  vkd_qwork_add_dep(it, qw, sqw, sseq);
            }
         }
         uint64_t soff = (uint64_t)(uintptr_t)sis[i].pSignalSemaphores;
         if (sis[i].pNext == NULL && soff > 0 && sis[i].signalSemaphoreCount > 0 &&
             (size_t)(soff - 1U) + (size_t)sis[i].signalSemaphoreCount * sizeof(VkSemaphore) <= sblen) {
            const VkSemaphore *ss = (const VkSemaphore *)(sbody + (soff - 1U));
            for (uint32_t s = 0; s < sis[i].signalSemaphoreCount; s++) {
               vkd_bsem_record_signal(ds, (uint64_t)ss[s], qw, next_seq);
            }
         }
      }
   }
}

static void *vkd_qworker_main(void *arg) {
   struct vkd_qworker *qw = (struct vkd_qworker *)arg;
   for (;;) {
      pthread_mutex_lock(&qw->mtx);
      for (;;) {
         if (qw->pausing && qw->done_seq >= qw->pause_target) {
            qw->busy = false;
            pthread_cond_broadcast(&qw->cond_done);
            pthread_cond_wait(&qw->cond_work, &qw->mtx);
            continue;
         }
         if (qw->head != NULL)
            break;
         if (qw->stop) {
            qw->busy = false;
            pthread_cond_broadcast(&qw->cond_done);
            pthread_mutex_unlock(&qw->mtx);
            return NULL;
         }
         qw->busy = false;
         pthread_cond_broadcast(&qw->cond_done);
         pthread_cond_wait(&qw->cond_work, &qw->mtx);
      }
      qw->busy = true;
      struct vkd_qwork_item *it = qw->head;
      qw->head = it->next;
      if (!qw->head) qw->tail = NULL;
      it->next = NULL;
      pthread_mutex_unlock(&qw->mtx);

      /* Wait for any exact cross-queue binary semaphore signaler to finish calling
       * vkQueueSubmit2 BEFORE this queue submits its wait(bin_sem). Never blocks slot 7! */
      for (uint32_t d = 0; d < it->dep_cnt; d++) {
         struct vkd_qworker *dqw = it->deps[d].qw;
         uint64_t dseq = it->deps[d].seq;
         if (dqw && dqw != qw && dseq > 0) {
            __atomic_store_n(&qw->wait_dep_q, dqw->queue_handle, __ATOMIC_RELAXED);
            __atomic_store_n(&qw->wait_dep_seq, dseq, __ATOMIC_RELAXED);
            __atomic_store_n(&qw->state, 1U, __ATOMIC_RELEASE);
            pthread_mutex_lock(&dqw->mtx);
            while (dqw->done_seq < dseq && !dqw->stop) {
               pthread_cond_wait(&dqw->cond_done, &dqw->mtx);
            }
            pthread_mutex_unlock(&dqw->mtx);
         }
      }

      uint8_t *buf = it->heap_buf ? it->heap_buf : it->inline_buf;
      int64_t res = vkd_exec_fused_submit(qw->ds, it->op == 0xFFFF0027U, buf, it->blen, qw);
      __atomic_store_n(&qw->state, 0U, __ATOMIC_RELEASE);
      if (res != VK_SUCCESS) {
         fprintf(stderr, "[nvidia-vkd] qworker submit FAILED: q=0x%llx op=0x%x res=%lld\n",
                 (unsigned long long)qw->queue_handle, it->op, (long long)res);
         __atomic_store_n(&qw->last_err, res, __ATOMIC_RELEASE);
         if (res == VK_ERROR_DEVICE_LOST)
            __atomic_store_n(&qw->ds->dev_lost_err, res, __ATOMIC_RELEASE);
      }
      if (it->heap_buf) { free(it->heap_buf); it->heap_buf = NULL; }

      pthread_mutex_lock(&qw->mtx);
      if (qw->free_cnt < 64U) {
         it->next = qw->free_list;
         qw->free_list = it;
         qw->free_cnt++;
      } else {
         free(it);
      }
      qw->done_seq++;
      if (qw->q_slot_idx < 32U && qw->ds->ring_slab && qw->ds->workers[7].view.hdr) {
         __atomic_store_n(&qw->ds->workers[7].view.hdr->q_done[qw->q_slot_idx],
                          qw->done_seq, __ATOMIC_RELEASE);
      }
      qw->busy = false;
      pthread_cond_broadcast(&qw->cond_done);
      pthread_mutex_unlock(&qw->mtx);
   }
   return NULL;
}

static struct vkd_qworker *vkd_qworker_find(struct vkd_dev_state *ds, uint64_t qh) {
   uint32_t n = __atomic_load_n(&ds->qw_cnt, __ATOMIC_ACQUIRE);
   for (uint32_t i = 0; i < n; i++) {
      if (ds->qworkers[i] && ds->qworkers[i]->queue_handle == qh)
         return ds->qworkers[i];
   }
   return NULL;
}

static struct vkd_qworker *vkd_qworker_get_or_create(struct vkd_dev_state *ds, uint64_t qh) {
   struct vkd_qworker *qw = vkd_qworker_find(ds, qh);
   if (qw) return qw;
   pthread_mutex_lock(&ds->qw_mtx);
   qw = vkd_qworker_find(ds, qh);
   if (!qw && ds->qw_cnt < VKD_MAX_QWORKERS) {
      qw = calloc(1, sizeof(*qw));
      if (qw) {
         qw->queue_handle = qh;
         qw->q_slot_idx = UINT32_MAX;
         qw->ds = ds;
         pthread_mutex_init(&qw->mtx, NULL);
         pthread_cond_init(&qw->cond_work, NULL);
         pthread_cond_init(&qw->cond_done, NULL);
         if (pthread_create(&qw->thread, NULL, vkd_qworker_main, qw) == 0) {
            qw->started = true;
            ds->qworkers[ds->qw_cnt] = qw;
            __atomic_store_n(&ds->qw_cnt, ds->qw_cnt + 1U, __ATOMIC_RELEASE);
         } else {
            pthread_cond_destroy(&qw->cond_done);
            pthread_cond_destroy(&qw->cond_work);
            pthread_mutex_destroy(&qw->mtx);
            free(qw);
            qw = NULL;
         }
      }
   }
   pthread_mutex_unlock(&ds->qw_mtx);
   return qw;
}

/* Drain all previously-enqueued submits on qh AND pause its worker thread so caller
 * has exclusive Vulkan host-sync ownership of VkQueue qh until release_queue(). */
static struct vkd_qworker *vkd_qworker_acquire_queue(struct vkd_dev_state *ds, uint64_t qh) {
   if (!ds || !qh) return NULL;
   struct vkd_qworker *qw = vkd_qworker_get_or_create(ds, qh);
   if (!qw) return NULL;
   pthread_mutex_lock(&qw->mtx);
   while (qw->pausing) {
      pthread_cond_wait(&qw->cond_done, &qw->mtx);
   }
   qw->pausing = true;
   qw->pause_target = qw->enq_seq;
   pthread_cond_signal(&qw->cond_work);
   while (qw->done_seq < qw->pause_target || qw->busy) {
      pthread_cond_wait(&qw->cond_done, &qw->mtx);
   }
   pthread_mutex_unlock(&qw->mtx);
   return qw;
}

static void vkd_qworker_release_queue(struct vkd_qworker *qw) {
   if (!qw) return;
   pthread_mutex_lock(&qw->mtx);
   qw->pausing = false;
   pthread_cond_broadcast(&qw->cond_work);
   pthread_cond_broadcast(&qw->cond_done);
   pthread_mutex_unlock(&qw->mtx);
}

static void vkd_qworker_drain_all(struct vkd_dev_state *ds) {
   if (!ds) return;
   uint32_t n = __atomic_load_n(&ds->qw_cnt, __ATOMIC_ACQUIRE);
   for (uint32_t i = 0; i < n; i++) {
      struct vkd_qworker *qw = ds->qworkers[i];
      if (!qw) continue;
      pthread_mutex_lock(&qw->mtx);
      uint64_t target = qw->enq_seq;
      while (qw->done_seq < target) {
         pthread_cond_wait(&qw->cond_done, &qw->mtx);
      }
      pthread_mutex_unlock(&qw->mtx);
   }
}

static void vkd_qworker_stop_all(struct vkd_dev_state *ds) {
   if (!ds) return;
   vkd_qworker_drain_all(ds);
   uint32_t n = __atomic_load_n(&ds->qw_cnt, __ATOMIC_ACQUIRE);
   for (uint32_t i = 0; i < n; i++) {
      struct vkd_qworker *qw = ds->qworkers[i];
      if (!qw) continue;
      pthread_mutex_lock(&qw->mtx);
      qw->stop = true;
      pthread_cond_signal(&qw->cond_work);
      pthread_mutex_unlock(&qw->mtx);
      if (qw->started) pthread_join(qw->thread, NULL);
      while (qw->free_list) { struct vkd_qwork_item *n2 = qw->free_list->next; free(qw->free_list); qw->free_list = n2; }
      while (qw->head) { struct vkd_qwork_item *n2 = qw->head->next; free(qw->head->heap_buf); free(qw->head); qw->head = n2; }
      pthread_cond_destroy(&qw->cond_done);
      pthread_cond_destroy(&qw->cond_work);
      pthread_mutex_destroy(&qw->mtx);
      free(qw);
      ds->qworkers[i] = NULL;
   }
   ds->qw_cnt = 0;
}

/* Always non-blocking (freelist-backed unbounded FIFO) so slot 7 submit dispatcher can NEVER stall! */
static int64_t vkd_qworker_enqueue(struct vkd_dev_state *ds, uint64_t qh,
                                   uint32_t op, const uint8_t *body, uint32_t blen) {
   struct vkd_qworker *qw = vkd_qworker_get_or_create(ds, qh);
   if (!qw) return vkd_exec_fused_submit(ds, op == 0xFFFF0027U, (uint8_t *)body, blen, NULL);
   const uint32_t bar_sz = 8U + NVK_VKD_TOTAL_RING_SLOTS * 4U;
   if (qw->q_slot_idx == UINT32_MAX && blen >= bar_sz + 16U) {
      uint32_t q_tag = 0;
      memcpy(&q_tag, body + bar_sz + 12U, 4);
      if (q_tag >= 1U && q_tag <= 32U) qw->q_slot_idx = q_tag - 1U;
   }
   uint8_t *hbuf = NULL;
   if (blen > VKD_QWORK_INLINE) {
      hbuf = malloc(blen);
      if (!hbuf) {
         struct vkd_qworker *qw_fb = vkd_qworker_acquire_queue(ds, qh);
         int64_t r = vkd_exec_fused_submit(ds, op == 0xFFFF0027U, (uint8_t *)body, blen, NULL);
         vkd_qworker_release_queue(qw_fb);
         return r;
      }
      memcpy(hbuf, body, blen);
   }
   pthread_mutex_lock(&qw->mtx);
   struct vkd_qwork_item *it = qw->free_list;
   if (it) {
      qw->free_list = it->next;
      qw->free_cnt--;
   } else {
      pthread_mutex_unlock(&qw->mtx);
      it = malloc(sizeof(*it));
      if (!it) {
         free(hbuf);
         struct vkd_qworker *qw_fb = vkd_qworker_acquire_queue(ds, qh);
         int64_t r = vkd_exec_fused_submit(ds, op == 0xFFFF0027U, (uint8_t *)body, blen, NULL);
         vkd_qworker_release_queue(qw_fb);
         return r;
      }
      pthread_mutex_lock(&qw->mtx);
   }
   it->next = NULL;
   it->op = op;
   it->blen = blen;
   it->dep_cnt = 0;
   it->heap_buf = hbuf;
   if (!hbuf) memcpy(it->inline_buf, body, blen);
   uint64_t next_seq = qw->enq_seq + 1ULL;
   vkd_qwork_scan_bsems(ds, qw, next_seq, op == 0xFFFF0027U, body, blen, it);
   if (qw->tail) qw->tail->next = it; else qw->head = it;
   qw->tail = it;
   qw->enq_seq = next_seq;
   pthread_cond_signal(&qw->cond_work);
   pthread_mutex_unlock(&qw->mtx);
   return __atomic_load_n(&qw->last_err, __ATOMIC_ACQUIRE);
}

static void destroy_dev_state(struct vkd_dev_state *ds) {
   /* 1. Stop submit-dispatch ring (slot 7) first so no new items enter qworkers */
   if (ds->owns_ring && ds->ring_slab && ds->workers[7].started) {
      __atomic_store_n(&ds->workers[7].view.hdr->closed, 1U, __ATOMIC_RELEASE);
      pthread_join(ds->workers[7].thread, NULL);
      ds->workers[7].started = false;
   }
   /* 2. Drain & join per-queue submit workers while cmd/ctrl rings (0..6, 8..15) are still active */
   vkd_qworker_stop_all(ds);
   if (ds->owns_ring && ds->ring_slab) {
      for (uint32_t i = 0; i < NVK_VKD_TOTAL_RING_SLOTS; i++) {
         __atomic_store_n(&ds->workers[i].view.hdr->closed, 1U, __ATOMIC_RELEASE);
      }
      for (uint32_t i = 0; i < NVK_VKD_TOTAL_RING_SLOTS; i++) {
         if (ds->workers[i].started) pthread_join(ds->workers[i].thread, NULL);
      }
      if (!g_d3d12_ring_active)
         __atomic_store_n(&g_ctrl->ring_active, 0U, __ATOMIC_RELEASE);
      ds->owns_ring = false;
   }
   if (ds->procs.vkDeviceWaitIdle) ds->procs.vkDeviceWaitIdle(ds->dev);
   for (struct vkd_swapchain *sc = ds->swapchains; sc; ) {
      struct vkd_swapchain *nx = sc->next;
      nv_vkd_perf_sc_close(sc->width, sc->height);
      destroy_swapchain_pack_resources(ds, sc);
      if (sc->cmd_pool && ds->procs.vkDestroyCommandPool)
         ds->procs.vkDestroyCommandPool(ds->dev, sc->cmd_pool, NULL);
      if (sc->present_sem && ds->procs.vkDestroySemaphore)
         ds->procs.vkDestroySemaphore(ds->dev, sc->present_sem, NULL);
      for (uint32_t i = 0; i < sc->image_count; i++) {
         if (sc->staging_bufs[i] && ds->procs.vkDestroyBuffer) ds->procs.vkDestroyBuffer(ds->dev, sc->staging_bufs[i], NULL);
         if (sc->staging_mems[i]) {
            if (ds->procs.vkFreeMemory) ds->procs.vkFreeMemory(ds->dev, sc->staging_mems[i], NULL);
            dev_mem_remove_and_free_cma(ds, (uint64_t)sc->staging_mems[i]);
         }
         if (sc->images[i] && ds->procs.vkDestroyImage) ds->procs.vkDestroyImage(ds->dev, sc->images[i], NULL);
         if (sc->img_mems[i] && ds->procs.vkFreeMemory) ds->procs.vkFreeMemory(ds->dev, sc->img_mems[i], NULL);
      }
      free(sc);
      sc = nx;
   }
   if (ds->wsi_order_sem && ds->procs.vkDestroySemaphore)
      ds->procs.vkDestroySemaphore(ds->dev, ds->wsi_order_sem, NULL);

   sem_pool_free_dev(ds);

   /* Free any remaining tracked HOST_VISIBLE VkDeviceMemory handles BEFORE
    * vkDestroyDevice so nvidia.ko unpins all GUP CMA pages cleanly. */
   pthread_mutex_lock(&ds->mem_mtx);
   for (uint32_t b = 0; b < MEM_HASH_SIZE; b++) {
      for (struct nv_mem_rec *r = ds->mem_hash[b]; r; ) {
         struct nv_mem_rec *nx = r->next;
         if (r->mem_handle && ds->procs.vkFreeMemory) {
            ds->procs.vkFreeMemory(ds->dev, (VkDeviceMemory)r->mem_handle, NULL);
         }
         cma_subfree(r->slab_idx, r->sub_off, r->alloc_size);
         free(r);
         r = nx;
      }
      ds->mem_hash[b] = NULL;
   }
   pthread_mutex_unlock(&ds->mem_mtx);

   if (ds->procs.vkDestroyDevice) ds->procs.vkDestroyDevice(ds->dev, NULL);
   pthread_mutex_destroy(&ds->mem_mtx);
   pthread_mutex_destroy(&ds->bsem_mtx);
   pthread_mutex_destroy(&ds->qw_mtx);
   free(ds);
}

static uint32_t find_mem_type(struct vkd_dev_state *ds, uint32_t bits, VkMemoryPropertyFlags req) {
   for (uint32_t i = 0; i < ds->mem_props.memoryTypeCount; i++) {
      if ((bits & (1U << i)) && (ds->mem_props.memoryTypes[i].propertyFlags & req) == req)
         return i;
   }
   for (uint32_t i = 0; i < ds->mem_props.memoryTypeCount; i++) {
      if (bits & (1U << i)) return i;
   }
   return 0;
}

/* ============================================================================
 * Channel Response Helper
 * ============================================================================ */
static inline uint32_t chan_id_of(const struct nv_bridge_chan_hdr *ch) {
   return (uint32_t)(((uintptr_t)ch - (uintptr_t)(g_bridge + NV_BRIDGE_CHAN_OFF)) / NV_BRIDGE_CHAN_STRIDE);
}

static void chan_finish(struct nv_bridge_chan_hdr *ch, uint8_t *pay_buf,
                        int32_t status, const void *resp_data, uint32_t resp_len,
                        uint32_t fd_kind) {
   ch->status = status;
   ch->resp_len = resp_len;
   ch->resp_fd_kind = fd_kind;
   if (resp_len > 0 && resp_data) {
      if (resp_len <= NV_BRIDGE_CHAN_MAX_PAY) {
         ch->use_big = 0;
         if (resp_data != pay_buf) memcpy(pay_buf, resp_data, resp_len);
      } else if (resp_len <= NV_BRIDGE_BIG_SIZE) {
         ch->use_big = 1;
         uint8_t *big = g_bridge + NV_BRIDGE_BIG_OFF;
         if (resp_data != big) memcpy(big, resp_data, resp_len);
      } else {
         ch->status = -E2BIG;
         ch->resp_len = 0;
      }
   } else {
      ch->use_big = 0;
   }
   __atomic_store_n(&ch->state, NV_CHAN_RESP_READY, __ATOMIC_SEQ_CST);
   if (__atomic_load_n(&ch->host_sleeping, __ATOMIC_SEQ_CST))
      nvbridge_kick_host(0x200U | chan_id_of(ch));
}

bool nv_vkd_cma_suballoc(uint64_t size, uint32_t *out_slab, uint64_t *out_sub_off,
                         uint64_t *out_g_ram_off, void **out_va, uint64_t *out_aligned_sz) {
   return cma_suballoc(size, out_slab, out_sub_off, out_g_ram_off, out_va, out_aligned_sz);
}

void nv_vkd_chan_finish(struct nv_bridge_chan_hdr *ch, uint8_t *pay_buf,
                        int32_t status, const void *resp, uint32_t rlen,
                        uint32_t fd_kind) {
   chan_finish(ch, pay_buf, status, resp, rlen, fd_kind);
}

int nv_vkd_export_vk_mem_fd(uint64_t session_id, uint64_t vk_mem, int *out_fd) {
   if (!out_fd) return -EINVAL;
   *out_fd = -1;
   struct vkd_client *c = get_or_create_session(session_id);
   if (!c) return -ENOENT;
   pthread_rwlock_rdlock(&c->devs_lock);
   int rc = -ENOENT;
   for (struct vkd_dev_state *ds = c->devs; ds; ds = ds->next) {
      PFN_vkGetMemoryFdKHR pfn = (PFN_vkGetMemoryFdKHR)g_be.gipa(c->inst, "vkGetMemoryFdKHR");
      if (!pfn) continue;
      VkMemoryGetFdInfoKHR info = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
         .memory = (VkDeviceMemory)(uintptr_t)vk_mem,
         .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
      };
      int fd = -1;
      if (pfn(ds->dev, &info, &fd) == VK_SUCCESS && fd >= 0) {
         *out_fd = fd;
         rc = 0;
         break;
      }
   }
   pthread_rwlock_unlock(&c->devs_lock);
   return rc;
}

int nv_vkd_export_vk_sem_fd(uint64_t session_id, uint64_t vk_sem, int *out_fd) {
   if (!out_fd) return -EINVAL;
   *out_fd = -1;
   struct vkd_client *c = get_or_create_session(session_id);
   if (!c) return -ENOENT;
   pthread_rwlock_rdlock(&c->devs_lock);
   int rc = -ENOENT;
   for (struct vkd_dev_state *ds = c->devs; ds; ds = ds->next) {
      PFN_vkGetSemaphoreFdKHR pfn = (PFN_vkGetSemaphoreFdKHR)g_be.gipa(c->inst, "vkGetSemaphoreFdKHR");
      if (!pfn) continue;
      VkSemaphoreGetFdInfoKHR info = {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
         .semaphore = (VkSemaphore)(uintptr_t)vk_sem,
         .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
      };
      int fd = -1;
      if (pfn(ds->dev, &info, &fd) == VK_SUCCESS && fd >= 0) {
         *out_fd = fd;
         rc = 0;
         break;
      }
   }
   pthread_rwlock_unlock(&c->devs_lock);
   return rc;
}

/* ============================================================================
 * RPC Handlers (ported 1:1 from nvk_vkd.c with CMA zero-copy memory!)
 * ============================================================================ */

static void handle_setup_ring(struct vkd_client *c, struct nv_bridge_chan_hdr *ch,
                              uint8_t *pay_buf, const uint8_t *req, uint32_t rlen) {
   if (rlen != sizeof(struct nvk_vkd_ring_setup_req)) {
      chan_finish(ch, pay_buf, -EINVAL, NULL, 0, NV_BRIDGE_FD_NONE);
      return;
   }
   const struct nvk_vkd_ring_setup_req *sr = (const struct nvk_vkd_ring_setup_req *)req;
   if (sr->device == D3D12_RAM_FD_SENTINEL_DEV) {
      if (!g_d3d12_ring_active) {
         uint32_t expected = 0;
         if (!__atomic_compare_exchange_n(&g_ctrl->ring_active, &expected, 1U, false,
                                          __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            chan_finish(ch, pay_buf, -EBUSY, NULL, 0, NV_BRIDGE_FD_NONE);
            return;
         }
         uint8_t *slab = g_bridge + NV_BRIDGE_RING_OFF;
         for (uint32_t i = 0; i < NVK_VKD_TOTAL_RING_SLOTS; i++) {
            g_d3d12_ring_workers[i].ds = NULL;
            g_d3d12_ring_workers[i].slot = i;
            g_d3d12_ring_workers[i].view = nvk_vkd_ring_slot_view(slab, i);
            nvk_vkd_ring_init(g_d3d12_ring_workers[i].view);
            if (pthread_create(&g_d3d12_ring_workers[i].thread, NULL, vkd_ring_worker_main, &g_d3d12_ring_workers[i]) == 0)
               g_d3d12_ring_workers[i].started = true;
         }
         g_d3d12_ring_active = true;
      }
      struct nvk_vkd_ring_setup_resp resp = {
         .total_size = NVK_VKD_RING_TOTAL_SHM_SIZE,
         .slot_count = NVK_VKD_TOTAL_RING_SLOTS,
         .slot_size  = NVK_VKD_RING_SLOT_SIZE,
         .hdr_size   = NVK_VKD_RING_HDR_SIZE,
         .data_size  = NVK_VKD_RING_DATA_SIZE,
      };
      chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_RING);
      return;
   }
   struct vkd_dev_state *ds = find_dev(c, sr->device);
   if (!ds) {
      chan_finish(ch, pay_buf, -ENOENT, NULL, 0, NV_BRIDGE_FD_NONE);
      return;
   }
   uint32_t expected = 0;
   if (!__atomic_compare_exchange_n(&g_ctrl->ring_active, &expected, 1U, false,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
      /* Another concurrent VkDevice already owns the SPSC ring; client falls back to RPC */
      chan_finish(ch, pay_buf, -EBUSY, NULL, 0, NV_BRIDGE_FD_NONE);
      return;
   }
   ds->owns_ring = true;
   ds->ring_slab = g_bridge + NV_BRIDGE_RING_OFF;
   for (uint32_t i = 0; i < NVK_VKD_TOTAL_RING_SLOTS; i++) {
      ds->workers[i].ds = ds;
      ds->workers[i].slot = i;
      ds->workers[i].view = nvk_vkd_ring_slot_view(ds->ring_slab, i);
      nvk_vkd_ring_init(ds->workers[i].view);
      if (pthread_create(&ds->workers[i].thread, NULL, vkd_ring_worker_main, &ds->workers[i]) == 0)
         ds->workers[i].started = true;
   }
   struct nvk_vkd_ring_setup_resp resp = {
      .total_size = NVK_VKD_RING_TOTAL_SHM_SIZE,
      .slot_count = NVK_VKD_TOTAL_RING_SLOTS,
      .slot_size  = NVK_VKD_RING_SLOT_SIZE,
      .hdr_size   = NVK_VKD_RING_HDR_SIZE,
      .data_size  = NVK_VKD_RING_DATA_SIZE,
   };
   chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_RING);
}

static void handle_query_mem(struct vkd_client *c, struct nv_bridge_chan_hdr *ch,
                             uint8_t *pay_buf, const uint8_t *req, uint32_t rlen) {
   if (rlen != sizeof(struct nvk_thunk_mem_bridge_req)) {
      chan_finish(ch, pay_buf, -EINVAL, NULL, 0, NV_BRIDGE_FD_NONE);
      return;
   }
   const struct nvk_thunk_mem_bridge_req *mr = (const struct nvk_thunk_mem_bridge_req *)req;
   if (mr->device == D3D12_RAM_FD_SENTINEL_DEV && mr->memory == D3D12_RAM_FD_SENTINEL_MEM) {
      struct nvk_thunk_mem_bridge_info bi;
      memset(&bi, 0, sizeof(bi));
      bi.kind      = NVK_THUNK_MEM_GART;
      bi.slab_id   = 0;
      bi.size_B    = g_ctrl->ram_size;
      bi.slab_off  = 0;
      bi.slab_size = g_ctrl->ram_size;
      chan_finish(ch, pay_buf, 0, &bi, sizeof(bi),
                  mr->want_fd ? NV_BRIDGE_FD_RAM : NV_BRIDGE_FD_NONE);
      return;
   }
   struct vkd_dev_state *ds = find_dev(c, mr->device);
   uint64_t g_ram_off = 0, alloc_size = 0;
   if (!ds || !dev_mem_lookup(ds, mr->memory, &g_ram_off, &alloc_size)) {
      chan_finish(ch, pay_buf, -ENOENT, NULL, 0, NV_BRIDGE_FD_NONE);
      return;
   }
   struct nvk_thunk_mem_bridge_info bi;
   memset(&bi, 0, sizeof(bi));
   bi.kind      = NVK_THUNK_MEM_GART;
   bi.slab_id   = 0;
   bi.size_B    = alloc_size;
   bi.slab_off  = g_ram_off;
   bi.slab_size = g_ctrl->ram_size;
   chan_finish(ch, pay_buf, 0, &bi, sizeof(bi),
               mr->want_fd ? NV_BRIDGE_FD_RAM : NV_BRIDGE_FD_NONE);
}

static bool is_hidden_nvidia_ext(const char *en) {
   if (!en) return true;
   static const char *const k_hidden[] = {
      /* WSI extensions emulated client-side in vk_thunk_client.c (no Linux VK_KHR_swapchain in guest) */
      "VK_KHR_present_id", "VK_KHR_present_id2",
      "VK_KHR_present_wait", "VK_KHR_present_wait2",
      "VK_NV_low_latency", "VK_NV_low_latency2",
      "VK_KHR_present_mode_fifo_latest_ready",
      "VK_KHR_swapchain_maintenance1", "VK_EXT_swapchain_maintenance1",
      "VK_KHR_incremental_present", "VK_KHR_shared_presentable_image",
      "VK_EXT_full_screen_exclusive", "VK_EXT_hdr_metadata",
      "VK_NV_present_metering", "VK_NV_internal_nvpresent",
      /* Newer NVIDIA / Linux extensions without generated thunk entrypoints */
      "VK_EXT_descriptor_heap",
      "VK_EXT_descriptor_buffer",
      "VK_EXT_physical_device_drm",
      "VK_KHR_maintenance11",
      "VK_KHR_copy_memory_indirect", "VK_NV_copy_memory_indirect",
      "VK_NV_memory_decompression",
      "VK_NV_device_generated_commands", "VK_NV_device_generated_commands_compute",
      "VK_NV_cuda_kernel_launch", "VK_NV_internal_handle",
      "VK_NV_partitioned_acceleration_structure",
      "VK_NV_ray_tracing_linear_swept_spheres", "VK_NV_ray_tracing_motion_blur",
      "VK_NV_cooperative_vector", "VK_NV_cooperative_matrix_decode_vector",
      "VK_KHR_cooperative_matrix", "VK_EXT_cooperative_matrix_maintenance1",
      "VK_NV_cluster_acceleration_structure",
      "VK_EXT_ray_tracing_invocation_reorder", "VK_NV_ray_tracing_invocation_reorder",
      "VK_KHR_opacity_micromap",
      /* All RT (VK_KHR_acceleration_structure/ray_query/ray_tracing_pipeline) and
       * DLSS 4 (VK_NVX_binary_import/image_view_handle) extensions are enabled! */
      NULL
   };
   for (size_t i = 0; k_hidden[i]; i++) {
      if (strcmp(en, k_hidden[i]) == 0) return true;
   }
   return false;
}

static void handle_vk_call(struct vkd_client *c, struct nv_bridge_chan_hdr *ch,
                           uint8_t *pay_buf, uint8_t *req, uint32_t rlen) {
   struct nvk_vk_resp_hdr vrh = { 0, 0, 0 };
   if (rlen < sizeof(struct nvk_vk_call_hdr)) {
      chan_finish(ch, pay_buf, -EINVAL, NULL, 0, NV_BRIDGE_FD_NONE);
      return;
   }
   struct nvk_vk_call_hdr call_hdr;
   memcpy(&call_hdr, req, sizeof(call_hdr));
   if (call_hdr.opcode < 512U) {
      __atomic_fetch_add(&g_op_gen_cnt[call_hdr.opcode], 1, __ATOMIC_RELAXED);
   } else if (call_hdr.opcode >= 0xFFFF0000U && call_hdr.opcode < 0xFFFF0040U) {
      __atomic_fetch_add(&g_op_hi_cnt[call_hdr.opcode & 0x3FU], 1, __ATOMIC_RELAXED);
   }
   uint8_t *body = req + sizeof(call_hdr);
   uint32_t blen = rlen - (uint32_t)sizeof(call_hdr);

   uint8_t resp_stack[4096];
   struct thunk_buf resp;
   thunk_buf_init_stack(&resp, resp_stack, sizeof(resp_stack));
   int32_t rpc_status = 0;

   if (D3D12_IS_OP(call_hdr.opcode)) {
      uint8_t *d_resp = NULL;
      uint32_t d_rlen = 0;
      rpc_status = d3d12_vkd_dispatch_rpc(c->session_id, call_hdr.opcode, body, blen,
                                          &d_resp, &d_rlen, &vrh.ret_val);
      if (d_resp && d_rlen > 0) thunk_pack_bytes(&resp, d_resp, d_rlen);
      free(d_resp);
      size_t total = sizeof(vrh) + resp.len;
      uint8_t *out = (total <= sizeof(resp_stack)) ? resp_stack : malloc(total);
      if (out) {
         if (out != resp_stack && resp.len > 0) memcpy(out + sizeof(vrh), resp.data, resp.len);
         else if (out == resp_stack && resp.len > 0) memmove(out + sizeof(vrh), resp.data, resp.len);
         memcpy(out, &vrh, sizeof(vrh));
         chan_finish(ch, pay_buf, rpc_status, out, (uint32_t)total, NV_BRIDGE_FD_NONE);
         if (out != resp_stack) free(out);
      } else {
         chan_finish(ch, pay_buf, -ENOMEM, NULL, 0, NV_BRIDGE_FD_NONE);
      }
      thunk_buf_fini(&resp);
      return;
   }

   switch (call_hdr.opcode) {
   case 0xFFFF0001U: { /* CREATE_INSTANCE */
      if (blen < sizeof(VkInstanceCreateInfo) ||
          !thunk_reloc_VkInstanceCreateInfo(body, blen, (VkInstanceCreateInfo *)body)) {
         vrh.ret_val = VK_ERROR_INITIALIZATION_FAILED;
         break;
      }
      /* Strip macOS-only / client-emulated WSI instance extensions before passing to Linux NVIDIA ICD */
      VkInstanceCreateInfo *ici = (VkInstanceCreateInfo *)body;
      VkInstanceCreateInfo ici_mod = *ici;
      const char **inst_exts = NULL;
      if (ici->enabledExtensionCount > 0 && ici->ppEnabledExtensionNames) {
         inst_exts = calloc(ici->enabledExtensionCount, sizeof(char *));
         uint32_t kept = 0;
         for (uint32_t i = 0; i < ici->enabledExtensionCount; i++) {
            const char *en = ici->ppEnabledExtensionNames[i];
            if (!en) continue;
            if (strcmp(en, "VK_EXT_metal_surface") == 0 ||
                strcmp(en, "VK_MVK_macos_surface") == 0 ||
                strcmp(en, "VK_KHR_portability_enumeration") == 0 ||
                strcmp(en, "VK_KHR_surface") == 0 ||
                strcmp(en, "VK_KHR_get_surface_capabilities2") == 0 ||
                strcmp(en, "VK_EXT_surface_maintenance1") == 0 ||
                strcmp(en, "VK_EXT_swapchain_colorspace") == 0 ||
                strcmp(en, "VK_KHR_display") == 0 ||
                strcmp(en, "VK_EXT_headless_surface") == 0) {
               continue;
            }
            inst_exts[kept++] = en;
         }
         ici_mod.enabledExtensionCount = kept;
         ici_mod.ppEnabledExtensionNames = kept ? inst_exts : NULL;
      }
      ici_mod.flags &= ~0x1U; /* Clear VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR */
      pthread_mutex_lock(&c->lock);
      VkInstance inst = VK_NULL_HANDLE;
      vrh.ret_val = (int64_t)g_be.create_instance(&ici_mod, NULL, &inst);
      free(inst_exts);
      if (vrh.ret_val != VK_SUCCESS) {
         fprintf(stderr, "[nvidia-vkd] vkCreateInstance failed: %lld\n", (long long)vrh.ret_val);
      }
      if (vrh.ret_val == VK_SUCCESS) {
         c->inst = inst;
         vkd_gen_load_inst_procs(&c->inst_procs, g_be.gipa, inst);
         g_be.destroy_instance = (PFN_vkDestroyInstance)g_be.gipa(inst, "vkDestroyInstance");
         g_be.enum_pdevs = (PFN_vkEnumeratePhysicalDevices)g_be.gipa(inst, "vkEnumeratePhysicalDevices");
         g_be.enum_dev_exts = (PFN_vkEnumerateDeviceExtensionProperties)g_be.gipa(inst, "vkEnumerateDeviceExtensionProperties");
         uint64_t h = (uint64_t)inst;
         thunk_pack_bytes(&resp, &h, 8);
      }
      pthread_mutex_unlock(&c->lock);
      break;
   }
   case 0xFFFF0002U: /* DESTROY_INSTANCE */
      pthread_mutex_lock(&c->lock);
      if (c->inst && g_be.destroy_instance) g_be.destroy_instance(c->inst, NULL);
      c->inst = VK_NULL_HANDLE;
      pthread_mutex_unlock(&c->lock);
      break;
   case 0xFFFF0003U: { /* ENUM_PDEVS */
      uint32_t cnt = 0;
      vrh.ret_val = g_be.enum_pdevs ? (int64_t)g_be.enum_pdevs(c->inst, &cnt, NULL) : VK_ERROR_INITIALIZATION_FAILED;
      if (vrh.ret_val == VK_SUCCESS) {
         VkPhysicalDevice pds[16];
         if (cnt > 16) cnt = 16;
         vrh.ret_val = (int64_t)g_be.enum_pdevs(c->inst, &cnt, pds);
         struct { uint32_t cnt, pad; } ch2 = { cnt, 0 };
         thunk_pack_bytes(&resp, &ch2, sizeof(ch2));
         for (uint32_t i = 0; i < cnt; i++) {
            uint64_t h = (uint64_t)pds[i];
            thunk_pack_bytes(&resp, &h, 8);
         }
      }
      break;
   }
   case 0xFFFF0004U: { /* ENUM_DEV_EXTS */
      if (blen < 8) { vrh.ret_val = VK_ERROR_DEVICE_LOST; break; }
      VkPhysicalDevice pd; memcpy(&pd, body, 8);
      uint32_t cnt = 0;
      vrh.ret_val = g_be.enum_dev_exts ? (int64_t)g_be.enum_dev_exts(pd, NULL, &cnt, NULL) : VK_ERROR_INITIALIZATION_FAILED;
      if (vrh.ret_val == VK_SUCCESS) {
         VkExtensionProperties *exts = calloc(cnt ? cnt : 1, sizeof(*exts));
         vrh.ret_val = (int64_t)g_be.enum_dev_exts(pd, NULL, &cnt, exts);
         uint32_t kept = 0;
         for (uint32_t i = 0; i < cnt; i++) {
            if (!is_hidden_nvidia_ext(exts[i].extensionName)) {
               exts[kept++] = exts[i];
            }
         }
         struct { uint32_t cnt, pad; } ch2 = { kept, 0 };
         thunk_pack_bytes(&resp, &ch2, sizeof(ch2));
         thunk_pack_bytes(&resp, exts, (size_t)kept * sizeof(*exts));
         free(exts);
      }
      break;
   }
   case 0xFFFF0005U: { /* CREATE_DEVICE */
      if (blen < 8 + sizeof(VkDeviceCreateInfo)) { vrh.ret_val = VK_ERROR_INITIALIZATION_FAILED; break; }
      VkPhysicalDevice pd; memcpy(&pd, body, 8);
      VkDeviceCreateInfo *ci = (VkDeviceCreateInfo *)(body + 8);
      if (!thunk_reloc_VkDeviceCreateInfo(body, blen, ci)) {
         fprintf(stderr, "[nvidia-vkd] CREATE_DEVICE: thunk_reloc_VkDeviceCreateInfo failed (blen=%u)\n", blen);
         vrh.ret_val = VK_ERROR_INITIALIZATION_FAILED;
         break;
      }
      PFN_vkCreateDevice fn = (PFN_vkCreateDevice)g_be.gipa(c->inst, "vkCreateDevice");
      PFN_vkGetPhysicalDeviceQueueFamilyProperties gqfp =
         (PFN_vkGetPhysicalDeviceQueueFamilyProperties)g_be.gipa(c->inst, "vkGetPhysicalDeviceQueueFamilyProperties");

      /* Strip client-emulated WSI / placed-map extensions and inject VK_EXT_external_memory_host! */
      const char **ext_mod = calloc(ci->enabledExtensionCount + 2, sizeof(char *));
      uint32_t ext_cnt = 0;
      bool has_host_ext = false;
      for (uint32_t i = 0; i < ci->enabledExtensionCount; i++) {
         const char *en = ci->ppEnabledExtensionNames[i];
         if (!en) continue;
         if (strcmp(en, "VK_KHR_swapchain") == 0 ||
             strcmp(en, "VK_KHR_swapchain_mutable_format") == 0 ||
             is_hidden_nvidia_ext(en)) {
            continue;
         }
         if (strcmp(en, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) has_host_ext = true;
         ext_mod[ext_cnt++] = en;
      }
      if (!has_host_ext) {
         ext_mod[ext_cnt++] = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
      }

      uint32_t transfer_qfi = UINT32_MAX;
      uint32_t vkd_copy_qi = 0;
      bool have_copy_q = false;
      VkDeviceCreateInfo ci_mod = *ci;
      vkd_strip_pnext(&ci_mod.pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR);
      vkd_strip_pnext(&ci_mod.pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR);
      ci_mod.enabledExtensionCount = ext_cnt;
      ci_mod.ppEnabledExtensionNames = ext_mod;
      VkDeviceQueueCreateInfo *qinfos_mod = NULL;
      float *bumped_prios = NULL;
      static const float k_prio_one = 1.0f;

      VkQueueFamilyProperties qfps[64];
      uint32_t qfcnt = 0;
      if (gqfp) {
         gqfp(pd, &qfcnt, NULL);
         if (qfcnt > 0 && qfcnt <= 64) {
            gqfp(pd, &qfcnt, qfps);
            for (uint32_t i = 0; i < qfcnt; i++) {
               VkQueueFlags fl = qfps[i].queueFlags;
               if ((fl & VK_QUEUE_TRANSFER_BIT) &&
                   !(fl & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) &&
                   qfps[i].queueCount > 0) {
                  transfer_qfi = i;
                  break;
               }
            }
            if (transfer_qfi != UINT32_MAX) {
               uint32_t existing_idx = UINT32_MAX;
               for (uint32_t i = 0; i < ci->queueCreateInfoCount; i++) {
                  if (ci->pQueueCreateInfos &&
                      ci->pQueueCreateInfos[i].queueFamilyIndex == transfer_qfi) {
                     existing_idx = i; break;
                  }
               }
               if (existing_idx == UINT32_MAX) {
                  qinfos_mod = calloc(ci->queueCreateInfoCount + 1, sizeof(*qinfos_mod));
                  if (qinfos_mod) {
                     if (ci->queueCreateInfoCount > 0 && ci->pQueueCreateInfos)
                        memcpy(qinfos_mod, ci->pQueueCreateInfos, ci->queueCreateInfoCount * sizeof(*qinfos_mod));
                     qinfos_mod[ci->queueCreateInfoCount] = (VkDeviceQueueCreateInfo) {
                        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                        .queueFamilyIndex = transfer_qfi,
                        .queueCount = 1,
                        .pQueuePriorities = &k_prio_one,
                     };
                     ci_mod.queueCreateInfoCount = ci->queueCreateInfoCount + 1;
                     ci_mod.pQueueCreateInfos = qinfos_mod;
                     vkd_copy_qi = 0;
                     have_copy_q = true;
                  }
               } else {
                  const VkDeviceQueueCreateInfo *eq = &ci->pQueueCreateInfos[existing_idx];
                  uint32_t max_q = qfps[transfer_qfi].queueCount;
                  if (max_q > 8) max_q = 8;
                  if (eq->queueCount < max_q) {
                     qinfos_mod = calloc(ci->queueCreateInfoCount, sizeof(*qinfos_mod));
                     bumped_prios = calloc(eq->queueCount + 1, sizeof(float));
                     if (qinfos_mod && bumped_prios) {
                        memcpy(qinfos_mod, ci->pQueueCreateInfos, ci->queueCreateInfoCount * sizeof(*qinfos_mod));
                        if (eq->queueCount > 0 && eq->pQueuePriorities)
                           memcpy(bumped_prios, eq->pQueuePriorities, eq->queueCount * sizeof(float));
                        bumped_prios[eq->queueCount] = 1.0f;
                        qinfos_mod[existing_idx].queueCount = eq->queueCount + 1;
                        qinfos_mod[existing_idx].pQueuePriorities = bumped_prios;
                        ci_mod.pQueueCreateInfos = qinfos_mod;
                        vkd_copy_qi = eq->queueCount;
                        have_copy_q = true;
                     }
                  } else {
                     vkd_copy_qi = 0;
                     have_copy_q = true;
                  }
               }
            }
         }
      }

      VkDevice dev = VK_NULL_HANDLE;
      bool ext_host_ok = true;
      if (fn) {
         vrh.ret_val = (int64_t)fn(pd, &ci_mod, NULL, &dev);
         if (vrh.ret_val != VK_SUCCESS) {
            fprintf(stderr, "[nvidia-vkd] vkCreateDevice(ci_mod, exts=%u qcis=%u) failed: %lld\n",
                    ci_mod.enabledExtensionCount, ci_mod.queueCreateInfoCount, (long long)vrh.ret_val);
            /* Diagnostic: log enabled extensions and test without RT vs without NVX */
            for (uint32_t k = 0; k < ci_mod.enabledExtensionCount; k++) {
               if (strstr(ci_mod.ppEnabledExtensionNames[k], "ray") ||
                   strstr(ci_mod.ppEnabledExtensionNames[k], "accel") ||
                   strstr(ci_mod.ppEnabledExtensionNames[k], "NVX") ||
                   strstr(ci_mod.ppEnabledExtensionNames[k], "deferred") ||
                   strstr(ci_mod.ppEnabledExtensionNames[k], "pipeline_library")) {
                  fprintf(stderr, "  [ext] %s\n", ci_mod.ppEnabledExtensionNames[k]);
               }
            }
            for (const VkBaseInStructure *pn = (const VkBaseInStructure *)ci_mod.pNext; pn; pn = pn->pNext) {
               fprintf(stderr, "  [pNext] sType=%u\n", (unsigned)pn->sType);
            }
            have_copy_q = false;
            ext_host_ok = false;
            dev = VK_NULL_HANDLE;
            vrh.ret_val = (int64_t)fn(pd, ci, NULL, &dev);
            if (vrh.ret_val != VK_SUCCESS) {
               fprintf(stderr, "[nvidia-vkd] vkCreateDevice(ci fallback) failed: %lld\n", (long long)vrh.ret_val);
            }
         }
      } else {
         vrh.ret_val = VK_ERROR_INITIALIZATION_FAILED;
      }
      free(qinfos_mod);
      free(bumped_prios);
      free(ext_mod);

      if (vrh.ret_val == VK_SUCCESS && dev) {
         struct vkd_dev_state *ds = calloc(1, sizeof(*ds));
         ds->client = c;
         ds->dev = dev;
         ds->pd = pd;
         ds->has_ext_host_mem = ext_host_ok;
         pthread_mutex_init(&ds->qw_mtx, NULL);
         pthread_mutex_init(&ds->bsem_mtx, NULL);
         pthread_mutex_init(&ds->mem_mtx, NULL);
         if (c->inst_procs.vkGetPhysicalDeviceMemoryProperties)
            c->inst_procs.vkGetPhysicalDeviceMemoryProperties(pd, &ds->mem_props);
         PFN_vkGetDeviceProcAddr gdpa = (PFN_vkGetDeviceProcAddr)g_be.gipa(c->inst, "vkGetDeviceProcAddr");
         ds->procs = c->inst_procs;
         vkd_gen_load_dev_procs(&ds->procs, gdpa, dev);
         ds->get_mem_host_ptr_props =
            (PFN_vkGetMemoryHostPointerPropertiesEXT)gdpa(dev, "vkGetMemoryHostPointerPropertiesEXT");
         PFN_vkGetDeviceQueue gdq = (PFN_vkGetDeviceQueue)g_be.gipa(c->inst, "vkGetDeviceQueue");
         if (gdq && ci->queueCreateInfoCount > 0 && ci->pQueueCreateInfos) {
            uint32_t dq_qfi = ci->pQueueCreateInfos[0].queueFamilyIndex;
            for (uint32_t k = 0; k < ci->queueCreateInfoCount; k++) {
               uint32_t qfi = ci->pQueueCreateInfos[k].queueFamilyIndex;
               if (qfi < qfcnt && (qfps[qfi].queueFlags & VK_QUEUE_COMPUTE_BIT)) { dq_qfi = qfi; break; }
            }
            VkQueue dq = VK_NULL_HANDLE;
            gdq(dev, dq_qfi, 0, &dq);
            ds->default_queue = dq;
            ds->default_qfi = dq_qfi;
         }
         if (have_copy_q && transfer_qfi != UINT32_MAX && gdq) {
            VkQueue cq = VK_NULL_HANDLE;
            gdq(dev, transfer_qfi, vkd_copy_qi, &cq);
            if (cq) { ds->copy_queue = cq; ds->copy_qfi = transfer_qfi; }
         }
         pthread_rwlock_wrlock(&c->devs_lock);
         ds->next = c->devs; c->devs = ds;
         pthread_rwlock_unlock(&c->devs_lock);
         uint64_t h = (uint64_t)dev;
         thunk_pack_bytes(&resp, &h, 8);
      }
      break;
   }
   case 0xFFFF0006U: { /* DESTROY_DEVICE */
      uint64_t h = 0; if (blen >= 8) memcpy(&h, body, 8);
      struct vkd_dev_state *doomed = NULL;
      pthread_rwlock_wrlock(&c->devs_lock);
      for (struct vkd_dev_state **pp = &c->devs; *pp; pp = &(*pp)->next) {
         if ((uint64_t)(*pp)->dev == h) { doomed = *pp; *pp = doomed->next; break; }
      }
      pthread_rwlock_unlock(&c->devs_lock);
      if (doomed) destroy_dev_state(doomed);
      break;
   }
   case 0xFFFF0007U: { /* GET_QUEUE */
      struct { uint64_t dev; uint32_t qfi, qi; } req2;
      if (blen < sizeof(req2)) break;
      memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      VkQueue q = VK_NULL_HANDLE;
      PFN_vkGetDeviceQueue fn = (PFN_vkGetDeviceQueue)g_be.gipa(c->inst, "vkGetDeviceQueue");
      if (ds && fn) fn(ds->dev, req2.qfi, req2.qi, &q);
      if (ds && !ds->copy_queue && q) { ds->copy_queue = q; ds->copy_qfi = req2.qfi; }
      uint64_t h = (uint64_t)q;
      thunk_pack_bytes(&resp, &h, 8);
      break;
   }
   case 0xFFFF0008U: { /* CREATE_CMD_POOL */
      struct { uint64_t dev; VkCommandPoolCreateInfo ci; } req2;
      if (blen < sizeof(req2)) { vrh.ret_val = VK_ERROR_DEVICE_LOST; break; }
      memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      VkCommandPool pool = VK_NULL_HANDLE;
      vrh.ret_val = (ds && ds->procs.vkCreateCommandPool) ? (int64_t)ds->procs.vkCreateCommandPool(ds->dev, &req2.ci, NULL, &pool) : VK_ERROR_DEVICE_LOST;
      uint64_t h = (uint64_t)pool;
      thunk_pack_bytes(&resp, &h, 8);
      break;
   }
   case 0xFFFF0009U: { /* DESTROY_CMD_POOL */
      struct { uint64_t dev, pool; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      if (ds) vkd_qworker_drain_all(ds);
      if (ds && ds->procs.vkDestroyCommandPool) ds->procs.vkDestroyCommandPool(ds->dev, (VkCommandPool)req2.pool, NULL);
      break;
   }
   case 0xFFFF000AU: { /* RESET_CMD_POOL */
      struct { uint64_t dev, pool; uint32_t flags, _p; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      if (ds) vkd_qworker_drain_all(ds);
      vrh.ret_val = (ds && ds->procs.vkResetCommandPool) ? (int64_t)ds->procs.vkResetCommandPool(ds->dev, (VkCommandPool)req2.pool, req2.flags) : VK_ERROR_DEVICE_LOST;
      break;
   }
   case 0xFFFF000BU: { /* ALLOC_CMDBUFS */
      struct { uint64_t dev; VkCommandBufferAllocateInfo ai; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      if (ds && ds->procs.vkAllocateCommandBuffers) {
         VkCommandBuffer *cbs = calloc(req2.ai.commandBufferCount ? req2.ai.commandBufferCount : 1, sizeof(*cbs));
         vrh.ret_val = (int64_t)ds->procs.vkAllocateCommandBuffers(ds->dev, &req2.ai, cbs);
         for (uint32_t i = 0; i < req2.ai.commandBufferCount; i++) {
            uint64_t h = (uint64_t)cbs[i];
            thunk_pack_bytes(&resp, &h, 8);
         }
         free(cbs);
      } else vrh.ret_val = VK_ERROR_DEVICE_LOST;
      break;
   }
   case 0xFFFF000CU: { /* FREE_CMDBUFS */
      uint64_t d, p; uint32_t cnt;
      memcpy(&d, body, 8); memcpy(&p, body + 8, 8); memcpy(&cnt, body + 16, 4);
      struct vkd_dev_state *ds = find_dev(c, d);
      if (ds) vkd_qworker_drain_all(ds);
      if (ds && ds->procs.vkFreeCommandBuffers && blen >= 24 + cnt * 8) {
         VkCommandBuffer *cbs = calloc(cnt ? cnt : 1, sizeof(*cbs));
         for (uint32_t i = 0; i < cnt; i++) { uint64_t h; memcpy(&h, body + 24 + i * 8, 8); cbs[i] = (VkCommandBuffer)h; }
         ds->procs.vkFreeCommandBuffers(ds->dev, (VkCommandPool)p, cnt, cbs);
         free(cbs);
      }
      break;
   }
   case 0xFFFF000DU: { /* END_CMDBUF */
      VkCommandBuffer cb; memcpy(&cb, body, 8);
      struct vkd_dev_state *ds0 = first_dev(c);
      PFN_vkEndCommandBuffer fn = ds0 ? ds0->procs.vkEndCommandBuffer : NULL;
      vrh.ret_val = fn ? (int64_t)fn(cb) : VK_ERROR_DEVICE_LOST;
      break;
   }
   case 0xFFFF000EU: { /* RESET_CMDBUF */
      struct { uint64_t cb; uint32_t flags, _p; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds0 = first_dev(c);
      if (ds0) vkd_qworker_drain_all(ds0);
      PFN_vkResetCommandBuffer fn = ds0 ? ds0->procs.vkResetCommandBuffer : NULL;
      vrh.ret_val = fn ? (int64_t)fn((VkCommandBuffer)req2.cb, req2.flags) : VK_ERROR_DEVICE_LOST;
      break;
   }
   case 0xFFFF0010U: { /* ALLOC_MEM — zero-copy CMA slab for HOST_VISIBLE! */
      uint64_t d; memcpy(&d, body, 8);
      VkMemoryAllocateInfo *ai = (VkMemoryAllocateInfo *)(body + 8);
      struct vkd_dev_state *ds = find_dev(c, d);
      if (ds && ds->procs.vkAllocateMemory && thunk_reloc_VkMemoryAllocateInfo(body, blen, ai)) {
         VkDeviceMemory mem = VK_NULL_HANDLE;
         bool is_host_vis = (ai->memoryTypeIndex < ds->mem_props.memoryTypeCount) &&
                            ((ds->mem_props.memoryTypes[ai->memoryTypeIndex].propertyFlags &
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0);
         if (is_host_vis) {
            vrh.ret_val = (int64_t)alloc_host_visible_cma(ds, ai, &mem);
         } else {
            vrh.ret_val = (int64_t)ds->procs.vkAllocateMemory(ds->dev, ai, NULL, &mem);
         }
         uint64_t h = (uint64_t)mem;
         thunk_pack_bytes(&resp, &h, 8);
      } else {
         vrh.ret_val = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      }
      break;
   }
   case 0xFFFF0011U: { /* FREE_MEM */
      struct { uint64_t dev, mem; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      if (ds) {
         if (ds->procs.vkFreeMemory) ds->procs.vkFreeMemory(ds->dev, (VkDeviceMemory)req2.mem, NULL);
         dev_mem_remove_and_free_cma(ds, req2.mem);
      }
      break;
   }
   case 0xFFFF0020U: { /* QUEUE_SUBMIT */
      __atomic_fetch_add(&g_stat_submits, 1, __ATOMIC_RELAXED);
      struct { uint64_t q; uint32_t cnt, _p; uint64_t fence; } hdr;
      memcpy(&hdr, body, sizeof(hdr));
      uint64_t arr_off = 0; memcpy(&arr_off, body + blen - 8, 8);
      VkSubmitInfo *sis = NULL;
      if (arr_off > 0 && hdr.cnt > 0) {
         void *vp = (void *)arr_off;
         if (thunk_reloc_ptr(body, blen, &vp, hdr.cnt * sizeof(VkSubmitInfo))) {
            sis = (VkSubmitInfo *)vp;
            for (uint32_t i = 0; i < hdr.cnt; i++) {
               thunk_reloc_VkSubmitInfo(body, blen, &sis[i]);
               vkd_strip_pnext(&sis[i].pNext, VK_STRUCTURE_TYPE_LATENCY_SUBMISSION_PRESENT_ID_NV);
            }
         }
      }
      struct vkd_dev_state *ds0 = first_dev(c);
      struct vkd_qworker *qw0 = vkd_qworker_acquire_queue(ds0, hdr.q);
      PFN_vkQueueSubmit fn = ds0 ? ds0->procs.vkQueueSubmit : NULL;
      vrh.ret_val = fn ? (int64_t)fn((VkQueue)hdr.q, hdr.cnt, sis, (VkFence)hdr.fence) : VK_ERROR_DEVICE_LOST;
      vkd_qworker_release_queue(qw0);
      break;
   }
   case 0xFFFF0021U: { /* QUEUE_SUBMIT2 */
      __atomic_fetch_add(&g_stat_submits, 1, __ATOMIC_RELAXED);
      struct { uint64_t q; uint32_t cnt, _p; uint64_t fence; } hdr;
      memcpy(&hdr, body, sizeof(hdr));
      uint64_t arr_off = 0; memcpy(&arr_off, body + blen - 8, 8);
      VkSubmitInfo2 *sis = NULL;
      if (arr_off > 0 && hdr.cnt > 0) {
         void *vp = (void *)arr_off;
         if (thunk_reloc_ptr(body, blen, &vp, hdr.cnt * sizeof(VkSubmitInfo2))) {
            sis = (VkSubmitInfo2 *)vp;
            for (uint32_t i = 0; i < hdr.cnt; i++) {
               thunk_reloc_VkSubmitInfo2(body, blen, &sis[i]);
               vkd_strip_pnext(&sis[i].pNext, VK_STRUCTURE_TYPE_LATENCY_SUBMISSION_PRESENT_ID_NV);
            }
         }
      }
      struct vkd_dev_state *ds0 = first_dev(c);
      struct vkd_qworker *qw0 = vkd_qworker_acquire_queue(ds0, hdr.q);
      PFN_vkQueueSubmit2 fn = ds0 ? ds0->procs.vkQueueSubmit2 : NULL;
      vrh.ret_val = fn ? (int64_t)fn((VkQueue)hdr.q, hdr.cnt, sis, (VkFence)hdr.fence) : VK_ERROR_DEVICE_LOST;
      vkd_qworker_release_queue(qw0);
      break;
   }
   case 0xFFFF0024U: /* FUSED_QUEUE_SUBMIT (sync, e.g. fence != NULL) */
   case 0xFFFF0025U: { /* FUSED_QUEUE_SUBMIT2 (sync, e.g. fence != NULL) */
      struct vkd_dev_state *ds0 = first_dev(c);
      if (!ds0 || blen < (8U + NVK_VKD_TOTAL_RING_SLOTS * 4U) + 24U) {
         vrh.ret_val = VK_ERROR_DEVICE_LOST;
         break;
      }
      int64_t lost = __atomic_load_n(&ds0->dev_lost_err, __ATOMIC_ACQUIRE);
      if (lost != VK_SUCCESS) { vrh.ret_val = lost; break; }
      uint64_t qh = 0;
      memcpy(&qh, body + (8U + NVK_VKD_TOTAL_RING_SLOTS * 4U), 8);
      /* Acquire ONLY qh (NOT drain_all!), because another queue's qworker may be
       * blocked inside NVIDIA's vkQueueSubmit2 waiting on a timeline semaphore
       * that THIS submit signals! */
      struct vkd_qworker *qw0 = vkd_qworker_acquire_queue(ds0, qh);
      vrh.ret_val = vkd_exec_fused_submit(ds0, call_hdr.opcode == 0xFFFF0025U, body, blen, NULL);
      if (vrh.ret_val == VK_ERROR_DEVICE_LOST)
         __atomic_store_n(&ds0->dev_lost_err, vrh.ret_val, __ATOMIC_RELEASE);
      vkd_qworker_release_queue(qw0);
      break;
   }
   case VK_THUNK_FN_vkQueueBindSparse: {
      struct { VkQueue queue; uint32_t bindInfoCount; uint64_t pBindInfo; VkFence fence; } _a;
      if (blen < sizeof(_a)) { rpc_status = -EINVAL; break; }
      memcpy(&_a, body, sizeof(_a));
      struct vkd_dev_state *ds0 = first_dev(c);
      struct vkd_qworker *qw0 = ds0 ? vkd_qworker_acquire_queue(ds0, (uint64_t)_a.queue) : NULL;
      if (ds0)
         rpc_status = vkd_gen_dispatch(c, &ds0->procs, call_hdr.opcode, body, blen, &resp, &vrh.ret_val);
      else
         vrh.ret_val = VK_ERROR_DEVICE_LOST;
      vkd_qworker_release_queue(qw0);
      break;
   }
   case 0xFFFF0026U:
   case 0xFFFF0027U:
   case 0xFFFF0028U:
   case 0xFFFF0029U: {
      struct vkd_dev_state *ds0 = first_dev(c);
      if (!ds0 || blen < (8U + NVK_VKD_TOTAL_RING_SLOTS * 4U) + 24U) {
         vrh.ret_val = VK_ERROR_DEVICE_LOST;
         break;
      }
      uint64_t qh = 0;
      memcpy(&qh, body + (8U + NVK_VKD_TOTAL_RING_SLOTS * 4U), 8);
      uint32_t sub_op = (call_hdr.opcode == 0xFFFF0027U || call_hdr.opcode == 0xFFFF0029U) ? 0xFFFF0027U : 0xFFFF0026U;
      vrh.ret_val = vkd_qworker_enqueue(ds0, qh, sub_op, body, blen);
      break;
   }
   case 0xFFFF0022U: { /* QUEUE_WAIT_IDLE */
      VkQueue q; memcpy(&q, body, 8);
      struct vkd_dev_state *ds0 = first_dev(c);
      struct vkd_qworker *qw0 = vkd_qworker_acquire_queue(ds0, (uint64_t)q);
      PFN_vkQueueWaitIdle fn = ds0 ? ds0->procs.vkQueueWaitIdle : NULL;
      vrh.ret_val = fn ? (int64_t)fn(q) : VK_ERROR_DEVICE_LOST;
      vkd_qworker_release_queue(qw0);
      break;
   }
   case 0xFFFF0023U: { /* DEVICE_WAIT_IDLE */
      uint64_t d; memcpy(&d, body, 8);
      struct vkd_dev_state *ds = find_dev(c, d);
      vkd_qworker_drain_all(ds);
      vrh.ret_val = (ds && ds->procs.vkDeviceWaitIdle) ? (int64_t)ds->procs.vkDeviceWaitIdle(ds->dev) : VK_ERROR_DEVICE_LOST;
      break;
   }
   case 0xFFFF0030U: { /* BIND_BUF_MEM */
      struct { uint64_t dev, buf, mem, off; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      vrh.ret_val = (ds && ds->procs.vkBindBufferMemory) ? (int64_t)ds->procs.vkBindBufferMemory(ds->dev, (VkBuffer)req2.buf, (VkDeviceMemory)req2.mem, req2.off) : VK_ERROR_DEVICE_LOST;
      uint64_t bda = 0;
      if (vrh.ret_val == VK_SUCCESS && ds->procs.vkGetBufferDeviceAddress) {
         VkBufferDeviceAddressInfo ai = { .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = (VkBuffer)req2.buf };
         bda = ds->procs.vkGetBufferDeviceAddress(ds->dev, &ai);
      }
      thunk_pack_bytes(&resp, &bda, 8);
      break;
   }
   case 0xFFFF0031U: { /* GET_BDA_BUF */
      struct { uint64_t dev, buf; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      VkBufferDeviceAddressInfo ai = { .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = (VkBuffer)req2.buf };
      vrh.ret_val = (ds && ds->procs.vkGetBufferDeviceAddress) ? (int64_t)ds->procs.vkGetBufferDeviceAddress(ds->dev, &ai) : 0;
      break;
   }
   case 0xFFFF0032U: { /* GET_BDA_AS */
      struct { uint64_t dev, as; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      VkAccelerationStructureDeviceAddressInfoKHR ai = { .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, .accelerationStructure = (VkAccelerationStructureKHR)req2.as };
      vrh.ret_val = (ds && ds->procs.vkGetAccelerationStructureDeviceAddressKHR) ? (int64_t)ds->procs.vkGetAccelerationStructureDeviceAddressKHR(ds->dev, &ai) : 0;
      break;
   }
   case 0xFFFF0033U: { /* CREATE_IVIEW */
      uint64_t d; memcpy(&d, body, 8);
      VkImageViewCreateInfo *ci = (VkImageViewCreateInfo *)(body + 8);
      struct vkd_dev_state *ds = find_dev(c, d);
      if (ds && ds->procs.vkCreateImageView && thunk_reloc_VkImageViewCreateInfo(body, blen, ci)) {
         VkImageView v = VK_NULL_HANDLE;
         vrh.ret_val = (int64_t)ds->procs.vkCreateImageView(ds->dev, ci, NULL, &v);
         uint64_t h = (uint64_t)v; thunk_pack_bytes(&resp, &h, 8);
         struct nvk_thunk_iview_bridge_info bi; memset(&bi, 0, sizeof(bi));
         thunk_pack_bytes(&resp, &bi, sizeof(bi));
      } else vrh.ret_val = VK_ERROR_DEVICE_LOST;
      break;
   }
   case 0xFFFF0034U: { /* DESTROY_IVIEW */
      struct { uint64_t dev, v; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      if (ds && ds->procs.vkDestroyImageView) ds->procs.vkDestroyImageView(ds->dev, (VkImageView)req2.v, NULL);
      break;
   }
   case 0xFFFF0035U: { /* CREATE_SAMPLER */
      uint64_t d; memcpy(&d, body, 8);
      VkSamplerCreateInfo *ci = (VkSamplerCreateInfo *)(body + 8);
      struct vkd_dev_state *ds = find_dev(c, d);
      if (ds && ds->procs.vkCreateSampler && thunk_reloc_VkSamplerCreateInfo(body, blen, ci)) {
         VkSampler s = VK_NULL_HANDLE;
         vrh.ret_val = (int64_t)ds->procs.vkCreateSampler(ds->dev, ci, NULL, &s);
         uint64_t h = (uint64_t)s; thunk_pack_bytes(&resp, &h, 8);
         struct nvk_thunk_sampler_bridge_info bi; memset(&bi, 0, sizeof(bi));
         thunk_pack_bytes(&resp, &bi, sizeof(bi));
      } else vrh.ret_val = VK_ERROR_DEVICE_LOST;
      break;
   }
   case 0xFFFF0036U: { /* DESTROY_SAMPLER */
      struct { uint64_t dev, s; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      if (ds && ds->procs.vkDestroySampler) ds->procs.vkDestroySampler(ds->dev, (VkSampler)req2.s, NULL);
      break;
   }
   case 0xFFFF0037U: { /* GET_DESC_TEXEL */
      struct { uint64_t dev; uint32_t type, _p; VkDescriptorAddressInfoEXT ai; } req2;
      memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      uint8_t out[64] = { 0 };
      if (ds && ds->procs.vkGetDescriptorEXT) {
         VkDescriptorGetInfoEXT gi = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT, .type = (VkDescriptorType)req2.type };
         if (req2.type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER) gi.data.pUniformTexelBuffer = &req2.ai;
         else gi.data.pStorageTexelBuffer = &req2.ai;
         ds->procs.vkGetDescriptorEXT(ds->dev, &gi, 16, out);
      }
      thunk_pack_bytes(&resp, out, 16);
      break;
   }
   case 0xFFFF0038U: { /* CREATE_SEM */
      uint64_t d; memcpy(&d, body, 8);
      VkSemaphoreCreateInfo *ci = (VkSemaphoreCreateInfo *)(body + 8);
      struct vkd_dev_state *ds = find_dev(c, d);
      if (ds && ds->procs.vkCreateSemaphore && thunk_reloc_VkSemaphoreCreateInfo(body, blen, ci)) {
         VkSemaphore sem = VK_NULL_HANDLE;
         vrh.ret_val = (int64_t)ds->procs.vkCreateSemaphore(ds->dev, ci, NULL, &sem);
         uint64_t h = (uint64_t)sem; thunk_pack_bytes(&resp, &h, 8);
         uint32_t sem_id = UINT32_MAX;
         if (vrh.ret_val == VK_SUCCESS && sem != VK_NULL_HANDLE) {
            const VkBaseInStructure *pn = (const VkBaseInStructure *)ci->pNext;
            while (pn) {
               if (pn->sType == VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO) {
                  const VkSemaphoreTypeCreateInfo *tci = (const VkSemaphoreTypeCreateInfo *)pn;
                  if (tci->semaphoreType == VK_SEMAPHORE_TYPE_TIMELINE) {
                     sem_id = sem_pool_alloc(ds, sem, tci->initialValue);
                  }
                  break;
               }
               pn = pn->pNext;
            }
         }
         thunk_pack_bytes(&resp, &sem_id, 4);
      } else vrh.ret_val = VK_ERROR_DEVICE_LOST;
      break;
   }
   case 0xFFFF003EU: { /* CREATE_IMAGE_EX — fused vkCreateImage + vkGetImageMemoryRequirements */
      uint64_t d; memcpy(&d, body, 8);
      VkImageCreateInfo *ci = (VkImageCreateInfo *)(body + 8);
      struct vkd_dev_state *ds = find_dev(c, d);
      if (ds && ds->procs.vkCreateImage && thunk_reloc_VkImageCreateInfo(body, blen, ci)) {
         VkImage img = VK_NULL_HANDLE;
         vrh.ret_val = (int64_t)ds->procs.vkCreateImage(ds->dev, ci, NULL, &img);
         uint64_t ih = (uint64_t)img;
         thunk_pack_bytes(&resp, &ih, 8);
         if (vrh.ret_val == VK_SUCCESS && img != VK_NULL_HANDLE && ds->procs.vkGetImageMemoryRequirements) {
            VkMemoryRequirements reqs;
            memset(&reqs, 0, sizeof(reqs));
            ds->procs.vkGetImageMemoryRequirements(ds->dev, img, &reqs);
            thunk_pack_bytes(&resp, &reqs, sizeof(reqs));
         }
      } else {
         vrh.ret_val = VK_ERROR_DEVICE_LOST;
      }
      break;
   }
   case 0xFFFF0039U: { /* DESTROY_SEM */
      struct { uint64_t dev, s; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      if (ds) {
         vkd_bsem_forget(ds, req2.s);
         sem_pool_free_one(ds, (VkSemaphore)req2.s);
         if (ds->procs.vkDestroySemaphore) ds->procs.vkDestroySemaphore(ds->dev, (VkSemaphore)req2.s, NULL);
      }
      break;
   }
   case VK_THUNK_FN_vkSignalSemaphore:
   case VK_THUNK_FN_vkSignalSemaphoreKHR: {
      struct { VkDevice device; uint64_t pSignalInfo; } _a;
      if (blen < sizeof(_a)) { rpc_status = -EINVAL; break; }
      memcpy(&_a, body, sizeof(_a));
      struct vkd_dev_state *ds = find_dev(c, (uint64_t)_a.device);
      void *_vp = (void *)_a.pSignalInfo;
      if (!ds || !ds->procs.vkSignalSemaphore || !_a.pSignalInfo ||
          !thunk_reloc_ptr(body, blen, &_vp, sizeof(VkSemaphoreSignalInfo)) ||
          !thunk_reloc_VkSemaphoreSignalInfo(body, blen, (VkSemaphoreSignalInfo *)_vp)) {
         rpc_status = -EINVAL;
         break;
      }
      const VkSemaphoreSignalInfo *si = (const VkSemaphoreSignalInfo *)_vp;
      vrh.ret_val = (int64_t)ds->procs.vkSignalSemaphore(ds->dev, si);
      if (vrh.ret_val == VK_SUCCESS) {
         sem_pool_update_handle(ds, si->semaphore, si->value);
      }
      thunk_pack_bytes(&resp, body, blen);
      break;
   }
   case 0xFFFF003AU: { /* GET_SEM_VAL */
      __atomic_fetch_add(&g_stat_get_sem, 1, __ATOMIC_RELAXED);
      struct { uint64_t dev, s; } req2; memcpy(&req2, body, sizeof(req2));
      struct vkd_dev_state *ds = find_dev(c, req2.dev);
      uint64_t val = 0;
      vrh.ret_val = (ds && ds->procs.vkGetSemaphoreCounterValue) ? (int64_t)ds->procs.vkGetSemaphoreCounterValue(ds->dev, (VkSemaphore)req2.s, &val) : VK_ERROR_DEVICE_LOST;
      thunk_pack_bytes(&resp, &val, 8);
      break;
   }
   case 0xFFFF003BU: { /* WAIT_SEMS */
      __atomic_fetch_add(&g_stat_wait_sem, 1, __ATOMIC_RELAXED);
      uint64_t d, to; memcpy(&d, body, 8); memcpy(&to, body + 8, 8);
      VkSemaphoreWaitInfo *wi = (VkSemaphoreWaitInfo *)(body + 16);
      struct vkd_dev_state *ds = find_dev(c, d);
      if (ds && ds->procs.vkWaitSemaphores && thunk_reloc_VkSemaphoreWaitInfo(body, blen, wi))
         vrh.ret_val = (int64_t)ds->procs.vkWaitSemaphores(ds->dev, wi, to);
      else vrh.ret_val = VK_ERROR_DEVICE_LOST;
      break;
   }
   case 0xFFFF003CU: { /* WAIT_FENCES */
      struct { uint64_t dev; uint32_t cnt; uint32_t wait_all; uint64_t timeout; } hdr;
      if (blen < sizeof(hdr)) { vrh.ret_val = VK_ERROR_DEVICE_LOST; break; }
      memcpy(&hdr, body, sizeof(hdr));
      if (hdr.cnt > (blen - sizeof(hdr)) / sizeof(uint64_t)) { vrh.ret_val = VK_ERROR_DEVICE_LOST; break; }
      struct vkd_dev_state *ds = find_dev(c, hdr.dev);
      if (!ds || !ds->procs.vkWaitForFences) { vrh.ret_val = VK_ERROR_DEVICE_LOST; break; }
      VkFence stack_f[16];
      VkFence *fences = (hdr.cnt <= 16) ? stack_f : malloc((size_t)hdr.cnt * sizeof(VkFence));
      if (!fences) { vrh.ret_val = VK_ERROR_OUT_OF_HOST_MEMORY; break; }
      for (uint32_t i = 0; i < hdr.cnt; i++) {
         uint64_t fh = 0;
         memcpy(&fh, body + sizeof(hdr) + (size_t)i * 8U, 8U);
         fences[i] = (VkFence)fh;
      }
      vrh.ret_val = (int64_t)ds->procs.vkWaitForFences(ds->dev, hdr.cnt, fences, hdr.wait_all ? VK_TRUE : VK_FALSE, hdr.timeout);
      if (fences != stack_f) free(fences);
      break;
   }
   case VK_THUNK_FN_vkSetDebugUtilsObjectNameEXT:
   case VK_THUNK_FN_vkSetDebugUtilsObjectTagEXT: {
      /* Host dispatchable handles in objectHandle are client-local pointers; never pass to guest ICD. */
      vrh.ret_val = VK_SUCCESS;
      break;
   }
   default: {
      struct vkd_dev_state *ds = first_dev(c);
      bool is_pso = (call_hdr.opcode == VK_THUNK_FN_vkCreateGraphicsPipelines ||
                     call_hdr.opcode == VK_THUNK_FN_vkCreateComputePipelines ||
                     call_hdr.opcode == VK_THUNK_FN_vkCreateRayTracingPipelinesKHR ||
                     call_hdr.opcode == VK_THUNK_FN_vkCreateRayTracingPipelinesNV);
      if (is_pso) nv_vkd_pso_compile_begin(1U);
      int rc = vkd_gen_dispatch(c, ds ? &ds->procs : &c->inst_procs, call_hdr.opcode, body, blen, &resp, &vrh.ret_val);
      if (rc == -ENOSYS || rc == -ENOTSUP)
         rc = vkd_gen_dispatch(c, &c->inst_procs, call_hdr.opcode, body, blen, &resp, &vrh.ret_val);
      if (is_pso) nv_vkd_pso_compile_end(1U);
      if (rc != 0) rpc_status = rc;
      break;
   }
   }

   vrh.payload_len = (uint32_t)resp.len;
   uint32_t total = (uint32_t)(sizeof(vrh) + resp.len);
   uint8_t *dst = (total <= NV_BRIDGE_CHAN_MAX_PAY) ? pay_buf : (g_bridge + NV_BRIDGE_BIG_OFF);
   if (total > NV_BRIDGE_BIG_SIZE) {
      chan_finish(ch, pay_buf, -E2BIG, NULL, 0, NV_BRIDGE_FD_NONE);
   } else {
      ch->status = rpc_status;
      ch->resp_len = total;
      ch->resp_fd_kind = NV_BRIDGE_FD_NONE;
      ch->use_big = (total > NV_BRIDGE_CHAN_MAX_PAY) ? 1U : 0U;
      memcpy(dst, &vrh, sizeof(vrh));
      if (resp.len > 0) memcpy(dst + sizeof(vrh), resp.data, resp.len);
      __atomic_store_n(&ch->state, NV_CHAN_RESP_READY, __ATOMIC_SEQ_CST);
      if (__atomic_load_n(&ch->host_sleeping, __ATOMIC_SEQ_CST))
         nvbridge_kick_host(0x200U | chan_id_of(ch));
   }
   thunk_buf_fini(&resp);
}

/* ============================================================================
 * WSI Swapchain Handlers (with 2:1 YCoCg422 compute pack + zero-copy CMA staging!)
 * ============================================================================ */
static void handle_wsi_create(struct vkd_client *c, struct nv_bridge_chan_hdr *ch,
                              uint8_t *pay_buf, const uint8_t *req, uint32_t rlen) {
   struct nvk_vkd_wsi_create_resp resp;
   memset(&resp, 0, sizeof(resp));
   resp.vk_result = VK_ERROR_INITIALIZATION_FAILED;
   if (rlen != sizeof(struct nvk_vkd_wsi_create_req)) {
      chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
      return;
   }
   const struct nvk_vkd_wsi_create_req *wr = (const struct nvk_vkd_wsi_create_req *)req;
   struct vkd_dev_state *ds = find_dev(c, wr->device);
   if (!ds) {
      chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
      return;
   }

   uint32_t n = wr->min_image_count;
   if (n < 3) n = 3;
   if (n > NVK_VKD_WSI_MAX_IMAGES) n = NVK_VKD_WSI_MAX_IMAGES;
   uint32_t bpp = (wr->format == VK_FORMAT_R16G16B16A16_SFLOAT) ? 8U : 4U;

   const char *pack_env = getenv("NVK_VKD_WSI_PACK");
   if (!pack_env || !pack_env[0]) pack_env = getenv("NV_D3D12_WSI_PACK");
   const char *p422_env = getenv("NVK_VKD_WSI_PACK_422");
   uint32_t req_mode = 2U; /* default: 4:1 (8 bpp) Adaptive 4x4 Tile YCoCg */
   if (pack_env && pack_env[0] != '\0') {
      if (strcmp(pack_env, "0") == 0 || strcmp(pack_env, "raw") == 0) req_mode = 0U;
      else if (strcmp(pack_env, "422") == 0 || strcmp(pack_env, "1") == 0) req_mode = 1U;
      else req_mode = 2U;
   } else if (p422_env && p422_env[0] != '\0') {
      req_mode = (p422_env[0] == '0') ? 0U : 1U;
   }
   const bool pack_fmt_ok = (wr->format == VK_FORMAT_B8G8R8A8_UNORM ||
                             wr->format == VK_FORMAT_B8G8R8A8_SRGB ||
                             wr->format == VK_FORMAT_R8G8B8A8_UNORM ||
                             wr->format == VK_FORMAT_R8G8B8A8_SRGB ||
                             wr->format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
                             wr->format == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
   const bool is_srgb = (wr->format == VK_FORMAT_B8G8R8A8_SRGB ||
                         wr->format == VK_FORMAT_R8G8B8A8_SRGB);
   bool can_pack = (req_mode != 0U) &&
                   pack_fmt_ok &&
                   (wr->width >= 64U) && ((req_mode == 2U) || ((wr->width & 1U) == 0U)) &&
                   ds->default_queue != VK_NULL_HANDLE &&
                   ds->procs.vkCreateShaderModule &&
                   ds->procs.vkCreateDescriptorSetLayout &&
                   ds->procs.vkCreatePipelineLayout &&
                   ds->procs.vkCreateComputePipelines &&
                   ds->procs.vkCreateDescriptorPool &&
                   ds->procs.vkAllocateDescriptorSets &&
                   ds->procs.vkUpdateDescriptorSets &&
                   ds->procs.vkCreateImageView &&
                   ds->procs.vkCmdBindPipeline &&
                   ds->procs.vkCmdBindDescriptorSets &&
                   ds->procs.vkCmdPushConstants &&
                   ds->procs.vkCmdDispatch &&
                   ds->procs.vkCmdPipelineBarrier &&
                   ds->procs.vkCmdCopyBuffer2;
   uint32_t want_mode = can_pack ? req_mode : 0U;
   bool want_pack = (want_mode != 0U);

   uint32_t pitch = 0U;
   uint64_t staging_sz = 0ULL;
   if (want_mode == 2U) {
      uint32_t tiles_x = (wr->width + 3U) / 4U;
      uint32_t tiles_y = (wr->height + 3U) / 4U;
      pitch = (tiles_x * 16U + 255U) & ~255U;
      staging_sz = ((uint64_t)pitch * (uint64_t)tiles_y + 16383ULL) & ~16383ULL;
   } else if (want_mode == 1U) {
      pitch = (((wr->width / 2U) * 4U + 255U) & ~255U);
      staging_sz = ((uint64_t)pitch * wr->height + 16383ULL) & ~16383ULL;
   } else {
      pitch = ((wr->width * bpp + 255U) & ~255U);
      staging_sz = ((uint64_t)pitch * wr->height + 16383ULL) & ~16383ULL;
   }

   struct vkd_swapchain *sc = calloc(1, sizeof(*sc));
   sc->id = ++ds->next_sc_id;
   sc->dev = ds->dev;
   sc->width = wr->width;
   sc->height = wr->height;
   sc->row_pitch = pitch;
   sc->bpp = bpp;
   sc->image_count = n;
   sc->staging_size = staging_sz;
   sc->present_sem_id = UINT32_MAX;
   sc->is_srgb = is_srgb;

   VkSemaphoreTypeCreateInfo tci = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
   };
   VkSemaphoreCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &tci };
   if (ds->procs.vkCreateSemaphore) ds->procs.vkCreateSemaphore(ds->dev, &sci, NULL, &sc->present_sem);

   VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = ds->copy_qfi,
   };
   if (ds->procs.vkCreateCommandPool) ds->procs.vkCreateCommandPool(ds->dev, &cpci, NULL, &sc->cmd_pool);
   if (sc->cmd_pool && ds->procs.vkAllocateCommandBuffers) {
      VkCommandBufferAllocateInfo cbai = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .commandPool = sc->cmd_pool,
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = n,
      };
      ds->procs.vkAllocateCommandBuffers(ds->dev, &cbai, sc->cmd_bufs);
   }

   VkMemoryPropertyFlags staging_req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                       VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
   for (uint32_t i = 0; i < n; i++) {
      VkFormat view_fmts[2] = { (VkFormat)wr->format, (VkFormat)wr->format };
      uint32_t vfmt_cnt = 0;
      if (wr->format == VK_FORMAT_B8G8R8A8_UNORM || wr->format == VK_FORMAT_B8G8R8A8_SRGB) {
         view_fmts[0] = VK_FORMAT_B8G8R8A8_UNORM; view_fmts[1] = VK_FORMAT_B8G8R8A8_SRGB; vfmt_cnt = 2;
      } else if (wr->format == VK_FORMAT_R8G8B8A8_UNORM || wr->format == VK_FORMAT_R8G8B8A8_SRGB) {
         view_fmts[0] = VK_FORMAT_R8G8B8A8_UNORM; view_fmts[1] = VK_FORMAT_R8G8B8A8_SRGB; vfmt_cnt = 2;
      }
      VkImageFormatListCreateInfo flci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
         .viewFormatCount = vfmt_cnt, .pViewFormats = view_fmts,
      };
      VkImageCreateFlags icf = 0;
      const void *ipnext = NULL;
      if ((wr->swapchain_flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR) || vfmt_cnt > 0) {
         icf |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
         if (vfmt_cnt > 0) ipnext = &flci;
      }
      VkImageCreateInfo ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .pNext = ipnext, .flags = icf, .imageType = VK_IMAGE_TYPE_2D,
         .format = (VkFormat)wr->format, .extent = { wr->width, wr->height, 1 },
         .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
         .tiling = VK_IMAGE_TILING_OPTIMAL,
         .usage = wr->image_usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                  (want_pack ? VK_IMAGE_USAGE_SAMPLED_BIT : 0U),
         .sharingMode = (wr->image_sharing_mode == VK_SHARING_MODE_CONCURRENT)
                           ? VK_SHARING_MODE_EXCLUSIVE
                           : (VkSharingMode)wr->image_sharing_mode,
         .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      };
      if (ds->procs.vkCreateImage) ds->procs.vkCreateImage(ds->dev, &ici, NULL, &sc->images[i]);
      if (sc->images[i] && ds->procs.vkGetImageMemoryRequirements && ds->procs.vkAllocateMemory && ds->procs.vkBindImageMemory) {
         VkMemoryRequirements mr; memset(&mr, 0, sizeof(mr));
         ds->procs.vkGetImageMemoryRequirements(ds->dev, sc->images[i], &mr);
         VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = mr.size,
            .memoryTypeIndex = find_mem_type(ds, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
         };
         ds->procs.vkAllocateMemory(ds->dev, &mai, NULL, &sc->img_mems[i]);
         if (sc->img_mems[i]) ds->procs.vkBindImageMemory(ds->dev, sc->images[i], sc->img_mems[i], 0);
      }

      VkExternalMemoryBufferCreateInfo embci = {
         .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
         .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
      };
      VkBufferCreateInfo bci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .pNext = ds->has_ext_host_mem ? &embci : NULL,
         .size = staging_sz,
         .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      };
      if (ds->procs.vkCreateBuffer) ds->procs.vkCreateBuffer(ds->dev, &bci, NULL, &sc->staging_bufs[i]);
      if (sc->staging_bufs[i] && ds->procs.vkGetBufferMemoryRequirements && ds->procs.vkBindBufferMemory) {
         VkMemoryRequirements mr; memset(&mr, 0, sizeof(mr));
         ds->procs.vkGetBufferMemoryRequirements(ds->dev, sc->staging_bufs[i], &mr);
         uint32_t staging_mt = find_mem_type(ds, mr.memoryTypeBits, staging_req);
         if ((ds->mem_props.memoryTypes[staging_mt].propertyFlags & staging_req) != staging_req)
            staging_mt = find_mem_type(ds, mr.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
         VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = mr.size > staging_sz ? mr.size : staging_sz,
            .memoryTypeIndex = staging_mt,
         };
         alloc_host_visible_cma(ds, &mai, &sc->staging_mems[i]);
         if (sc->staging_mems[i]) ds->procs.vkBindBufferMemory(ds->dev, sc->staging_bufs[i], sc->staging_mems[i], 0);
      }
      resp.images[i] = (uint64_t)sc->images[i];
      resp.staging_bufs[i] = (uint64_t)sc->staging_bufs[i];
      resp.staging_mems[i] = (uint64_t)sc->staging_mems[i];
   }

   if (want_pack) {
      VkResult pres = VK_SUCCESS;
      VkShaderModule sm = VK_NULL_HANDLE;
      const VkDescriptorSetLayoutBinding bindings[2] = {
         { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
         { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
      };
      const VkDescriptorSetLayoutCreateInfo dsl_ci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = bindings };
      const VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 16 };
      pres = ds->procs.vkCreateDescriptorSetLayout(ds->dev, &dsl_ci, NULL, &sc->pack_ds_layout);
      if (pres == VK_SUCCESS) {
         const VkPipelineLayoutCreateInfo pl_ci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &sc->pack_ds_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
         pres = ds->procs.vkCreatePipelineLayout(ds->dev, &pl_ci, NULL, &sc->pack_pipe_layout);
      }
      if (pres == VK_SUCCESS) {
         size_t spv_sz = (want_mode == 2U) ? sizeof(wsi_pack_ycocg_tile4x4_spv) : sizeof(wsi_pack_ycocg422_spv);
         const uint32_t *spv_code = (want_mode == 2U) ? wsi_pack_ycocg_tile4x4_spv : wsi_pack_ycocg422_spv;
         const VkShaderModuleCreateInfo sm_ci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spv_sz, .pCode = spv_code };
         pres = ds->procs.vkCreateShaderModule(ds->dev, &sm_ci, NULL, &sm);
      }
      if (pres == VK_SUCCESS) {
         const VkComputePipelineCreateInfo cp_ci = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" },
            .layout = sc->pack_pipe_layout,
         };
         pres = ds->procs.vkCreateComputePipelines(ds->dev, VK_NULL_HANDLE, 1, &cp_ci, NULL, &sc->pack_pipeline);
      }
      if (sm && ds->procs.vkDestroyShaderModule) ds->procs.vkDestroyShaderModule(ds->dev, sm, NULL);
      if (pres == VK_SUCCESS) {
         const VkDescriptorPoolSize sizes[2] = { { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, n }, { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, n } };
         const VkDescriptorPoolCreateInfo dp_ci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = n, .poolSizeCount = 2, .pPoolSizes = sizes };
         pres = ds->procs.vkCreateDescriptorPool(ds->dev, &dp_ci, NULL, &sc->pack_desc_pool);
      }
      if (pres == VK_SUCCESS) {
         pres = ds->procs.vkCreateSemaphore(ds->dev, &sci, NULL, &sc->pack_sem);
      }
      if (pres == VK_SUCCESS) {
         const VkCommandPoolCreateInfo pcp_ci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = ds->default_qfi };
         pres = ds->procs.vkCreateCommandPool(ds->dev, &pcp_ci, NULL, &sc->pack_cmd_pool);
      }
      if (pres == VK_SUCCESS) {
         const VkCommandBufferAllocateInfo pcb_ai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = sc->pack_cmd_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = n };
         pres = ds->procs.vkAllocateCommandBuffers(ds->dev, &pcb_ai, sc->pack_cmd_bufs);
      }
      const uint32_t pc[4] = {
         wr->width, wr->height,
         (want_mode == 2U) ? (pitch / 16U) : (pitch / 4U),
         is_srgb ? 1U : 0U
      };
      const uint32_t gx = (want_mode == 2U)
                             ? ((((wr->width + 3U) / 4U) + 7U) / 8U)
                             : (((wr->width / 2U) + 15U) / 16U);
      const uint32_t gy = (want_mode == 2U)
                             ? ((((wr->height + 3U) / 4U) + 7U) / 8U)
                             : ((wr->height + 7U) / 8U);
      for (uint32_t i = 0; i < n && pres == VK_SUCCESS; i++) {
         const VkBufferCreateInfo vb_ci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = staging_sz, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT };
         pres = ds->procs.vkCreateBuffer(ds->dev, &vb_ci, NULL, &sc->pack_vram_bufs[i]);
         if (pres == VK_SUCCESS) {
            VkMemoryRequirements mr; memset(&mr, 0, sizeof(mr));
            ds->procs.vkGetBufferMemoryRequirements(ds->dev, sc->pack_vram_bufs[i], &mr);
            VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size > staging_sz ? mr.size : staging_sz, .memoryTypeIndex = find_mem_type(ds, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) };
            pres = ds->procs.vkAllocateMemory(ds->dev, &mai, NULL, &sc->pack_vram_mems[i]);
            if (pres == VK_SUCCESS) pres = ds->procs.vkBindBufferMemory(ds->dev, sc->pack_vram_bufs[i], sc->pack_vram_mems[i], 0);
         }
         if (pres == VK_SUCCESS) {
            const VkImageViewCreateInfo iv_ci = { .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = sc->images[i], .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = (VkFormat)wr->format, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } };
            pres = ds->procs.vkCreateImageView(ds->dev, &iv_ci, NULL, &sc->pack_views[i]);
         }
         if (pres == VK_SUCCESS) {
            const VkDescriptorSetAllocateInfo dsa_ci = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = sc->pack_desc_pool, .descriptorSetCount = 1, .pSetLayouts = &sc->pack_ds_layout };
            pres = ds->procs.vkAllocateDescriptorSets(ds->dev, &dsa_ci, &sc->pack_desc_sets[i]);
         }
         if (pres == VK_SUCCESS) {
            const VkDescriptorImageInfo dii = { .imageView = sc->pack_views[i], .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
            const VkDescriptorBufferInfo dbi = { .buffer = sc->pack_vram_bufs[i], .offset = 0, .range = staging_sz };
            const VkWriteDescriptorSet writes[2] = {
               { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sc->pack_desc_sets[i], .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, .pImageInfo = &dii },
               { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sc->pack_desc_sets[i], .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbi },
            };
            ds->procs.vkUpdateDescriptorSets(ds->dev, 2, writes, 0, NULL);

            VkCommandBuffer pcb = sc->pack_cmd_bufs[i];
            const VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT };
            ds->procs.vkBeginCommandBuffer(pcb, &bi);
            VkImageMemoryBarrier img_bar = {
               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = 0, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
               .oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
               .image = sc->images[i], .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            };
            ds->procs.vkCmdPipelineBarrier(pcb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 0, NULL, 1, &img_bar);
            ds->procs.vkCmdBindPipeline(pcb, VK_PIPELINE_BIND_POINT_COMPUTE, sc->pack_pipeline);
            ds->procs.vkCmdBindDescriptorSets(pcb, VK_PIPELINE_BIND_POINT_COMPUTE, sc->pack_pipe_layout, 0, 1, &sc->pack_desc_sets[i], 0, NULL);
            ds->procs.vkCmdPushConstants(pcb, sc->pack_pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
            ds->procs.vkCmdDispatch(pcb, gx, gy, 1);
            img_bar.srcAccessMask = VK_ACCESS_SHADER_READ_BIT; img_bar.dstAccessMask = 0;
            img_bar.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL; img_bar.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            const VkBufferMemoryBarrier buf_bar = {
               .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
               .buffer = sc->pack_vram_bufs[i], .offset = 0, .size = staging_sz,
            };
            ds->procs.vkCmdPipelineBarrier(pcb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 1, &buf_bar, 1, &img_bar);
            ds->procs.vkEndCommandBuffer(pcb);

            VkCommandBuffer ccb = sc->cmd_bufs[i];
            if (ccb) {
               ds->procs.vkBeginCommandBuffer(ccb, &bi);
               const VkBufferCopy2 creg = { .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2, .size = staging_sz };
               const VkCopyBufferInfo2 cbi = { .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2, .srcBuffer = sc->pack_vram_bufs[i], .dstBuffer = sc->staging_bufs[i], .regionCount = 1, .pRegions = &creg };
               ds->procs.vkCmdCopyBuffer2(ccb, &cbi);
               ds->procs.vkEndCommandBuffer(ccb);
            }
         }
      }
      if (pres == VK_SUCCESS) {
         sc->pack_mode = want_mode;
         fprintf(stderr, "[nvidia-vkd][wsi-pack] %s GPU compute pack enabled (%ux%u, stride=%u B, %.2f MB/frame)\n",
                 (want_mode == 2U) ? "4:1 YCoCg-4x4" : "2:1 YCoCg422",
                 wr->width, wr->height, pitch, staging_sz / (1024.0 * 1024.0));
      } else {
         destroy_swapchain_pack_resources(ds, sc);
      }
   }

   sc->next = ds->swapchains; ds->swapchains = sc;
   nv_vkd_perf_sc_open(sc->width, sc->height);
   resp.vk_result = VK_SUCCESS;
   resp.image_count = n;
   resp.swapchain_id = sc->id;
   resp.present_sem = (uint64_t)sc->present_sem;
   resp.present_sem_id = UINT32_MAX;
   resp.row_pitch = pitch;
   resp.staging_size = staging_sz;
   resp.wsi_flags = ((sc->pack_mode == 2U) ? NVK_VKD_WSI_FLAG_PACK_4X4
                     : ((sc->pack_mode == 1U) ? NVK_VKD_WSI_FLAG_PACK_422 : 0U)) |
                    (sc->is_srgb ? NVK_VKD_WSI_FLAG_SRGB : 0U);
   chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
}

static void handle_wsi_acquire(struct vkd_client *c, struct nv_bridge_chan_hdr *ch,
                               uint8_t *pay_buf, const uint8_t *req, uint32_t rlen) {
   struct nvk_vkd_wsi_acquire_resp resp = { VK_ERROR_SURFACE_LOST_KHR, 0 };
   if (rlen == sizeof(struct nvk_vkd_wsi_acquire_req)) {
      const struct nvk_vkd_wsi_acquire_req *ar = (const struct nvk_vkd_wsi_acquire_req *)req;
      struct vkd_dev_state *ds = find_dev(c, ar->device);
      for (struct vkd_swapchain *sc = ds ? ds->swapchains : NULL; sc; sc = sc->next) {
         if (sc->id == ar->swapchain_id) {
            uint32_t idx = sc->next_idx % sc->image_count;
            sc->next_idx = (idx + 1) % sc->image_count;
            resp.image_index = idx;
            resp.vk_result = VK_SUCCESS;
            uint64_t wait_seq = sc->img_present_seq[idx];
            if ((ar->semaphore != 0 || ar->fence != 0 || wait_seq > 0) && ds->procs.vkQueueSubmit2) {
               VkQueue sq = ds->copy_queue ? ds->copy_queue : ds->default_queue;
               if (sq) {
                  int64_t lost = __atomic_load_n(&ds->dev_lost_err, __ATOMIC_ACQUIRE);
                  if (lost != VK_SUCCESS) { resp.vk_result = (int32_t)lost; break; }
                  vkd_qworker_drain_all(ds);
                  struct vkd_qworker *qw_sq = vkd_qworker_acquire_queue(ds, (uint64_t)sq);
                  VkSemaphoreSubmitInfo wi = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = sc->present_sem, .value = wait_seq, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT };
                  VkSemaphoreSubmitInfo si_sig = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = (VkSemaphore)ar->semaphore, .value = 0, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT };
                  bool has_wait = (wait_seq > 0 && sc->present_sem != VK_NULL_HANDLE);
                  bool has_sig = (ar->semaphore != 0);
                  VkSubmitInfo2 sub = {
                     .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
                     .waitSemaphoreInfoCount = has_wait ? 1U : 0U, .pWaitSemaphoreInfos = has_wait ? &wi : NULL,
                     .signalSemaphoreInfoCount = has_sig ? 1U : 0U, .pSignalSemaphoreInfos = has_sig ? &si_sig : NULL,
                  };
                  VkResult ar_vr = ds->procs.vkQueueSubmit2(sq, 1, &sub, (VkFence)ar->fence);
                  if (has_sig) vkd_bsem_record_signal(ds, ar->semaphore, NULL, 0);
                  if (ar_vr == VK_ERROR_DEVICE_LOST) {
                     __atomic_store_n(&ds->dev_lost_err, ar_vr, __ATOMIC_RELEASE);
                     resp.vk_result = (int32_t)ar_vr;
                  }
                  vkd_qworker_release_queue(qw_sq);
               }
            }
            break;
         }
      }
   }
   chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
}

static void handle_wsi_present(struct vkd_client *c, struct nv_bridge_chan_hdr *ch,
                               uint8_t *pay_buf, const uint8_t *req, uint32_t rlen) {
   struct nvk_vkd_wsi_present_resp resp = { VK_ERROR_SURFACE_LOST_KHR, 0, 0 };
   if (rlen >= sizeof(struct nvk_vkd_wsi_present_req)) {
      const struct nvk_vkd_wsi_present_req *pr = (const struct nvk_vkd_wsi_present_req *)req;
      struct vkd_dev_state *ds = find_dev(c, pr->device);
      for (struct vkd_swapchain *sc = ds ? ds->swapchains : NULL; sc; sc = sc->next) {
         if (sc->id == pr->swapchain_id && pr->image_index < sc->image_count) {
            uint64_t seq = ++sc->present_seq;
            VkCommandBuffer cb = sc->cmd_bufs[pr->image_index];
            uint32_t wait_cnt = pr->wait_sem_count;
            const uint32_t avail_sems = (rlen - (uint32_t)sizeof(*pr)) / (uint32_t)sizeof(uint64_t);
            if (wait_cnt > avail_sems) wait_cnt = avail_sems;
            VkSemaphoreSubmitInfo stack_waits[16];
            VkSemaphoreSubmitInfo *waits = (wait_cnt <= 16) ? stack_waits : calloc(wait_cnt, sizeof(*waits));
            for (uint32_t wi = 0; wi < wait_cnt; wi++) {
               uint64_t sem_h = 0;
               memcpy(&sem_h, req + sizeof(*pr) + (size_t)wi * sizeof(uint64_t), sizeof(sem_h));
               waits[wi] = (VkSemaphoreSubmitInfo) {
                  .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                  .semaphore = (VkSemaphore)sem_h, .value = 0,
                  .stageMask = sc->pack_mode ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
               };
            }
            if (__atomic_load_n(&ds->dev_lost_err, __ATOMIC_ACQUIRE) != VK_SUCCESS) {
               if (waits != stack_waits) free(waits);
               resp.vk_result = VK_ERROR_DEVICE_LOST;
               break;
            }
            if (sc->pack_mode && sc->pack_cmd_bufs[pr->image_index] && cb && ds->procs.vkQueueSubmit2) {
               vkd_qworker_drain_all(ds);
               VkQueue gfx_q = pr->queue ? (VkQueue)pr->queue : ds->default_queue;
               VkQueue copy_q = ds->copy_queue ? ds->copy_queue : gfx_q;
               uint64_t q1 = (uint64_t)gfx_q, q2 = (uint64_t)copy_q;
               if (q2 != 0 && q2 < q1) { uint64_t t = q1; q1 = q2; q2 = t; }
               struct vkd_qworker *qw1 = vkd_qworker_acquire_queue(ds, q1);
               struct vkd_qworker *qw2 = (q2 != q1) ? vkd_qworker_acquire_queue(ds, q2) : NULL;
               VkSemaphoreSubmitInfo psig = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = sc->pack_sem, .value = seq, .stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT };
               VkCommandBufferSubmitInfo pcbsi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = sc->pack_cmd_bufs[pr->image_index] };
               VkSubmitInfo2 psi = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .waitSemaphoreInfoCount = wait_cnt, .pWaitSemaphoreInfos = wait_cnt ? waits : NULL, .commandBufferInfoCount = 1, .pCommandBufferInfos = &pcbsi, .signalSemaphoreInfoCount = 1, .pSignalSemaphoreInfos = &psig };
               ds->procs.vkQueueSubmit2(gfx_q, 1, &psi, VK_NULL_HANDLE);

               VkSemaphoreSubmitInfo pwait = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = sc->pack_sem, .value = seq, .stageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT };
               VkSemaphoreSubmitInfo sig = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = sc->present_sem, .value = seq, .stageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT };
               VkCommandBufferSubmitInfo cbsi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb };
               VkSubmitInfo2 si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .waitSemaphoreInfoCount = 1, .pWaitSemaphoreInfos = &pwait, .commandBufferInfoCount = 1, .pCommandBufferInfos = &cbsi, .signalSemaphoreInfoCount = sc->present_sem ? 1 : 0, .pSignalSemaphoreInfos = &sig };
               ds->procs.vkQueueSubmit2(copy_q, 1, &si, (VkFence)pr->present_fence);
               vkd_qworker_release_queue(qw2);
               vkd_qworker_release_queue(qw1);
            } else if (cb && ds->procs.vkBeginCommandBuffer && ds->procs.vkCmdCopyImageToBuffer2 &&
                       ds->procs.vkEndCommandBuffer && ds->procs.vkQueueSubmit2) {
               VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
               ds->procs.vkBeginCommandBuffer(cb, &bi);
               VkBufferImageCopy2 reg = {
                  .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
                  .bufferRowLength = sc->row_pitch / (sc->bpp ? sc->bpp : 4U),
                  .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
                  .imageExtent = { sc->width, sc->height, 1 },
               };
               VkCopyImageToBufferInfo2 ci = {
                  .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
                  .srcImage = sc->images[pr->image_index], .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  .dstBuffer = sc->staging_bufs[pr->image_index], .regionCount = 1, .pRegions = &reg,
               };
               ds->procs.vkCmdCopyImageToBuffer2(cb, &ci);
               ds->procs.vkEndCommandBuffer(cb);
               VkSemaphoreSubmitInfo sig = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = sc->present_sem, .value = seq, .stageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT };
               VkQueue submit_q = ds->copy_queue ? ds->copy_queue : (VkQueue)pr->queue;
               vkd_qworker_drain_all(ds);
               struct vkd_qworker *qw_s = vkd_qworker_acquire_queue(ds, (uint64_t)submit_q);
               VkCommandBufferSubmitInfo cbsi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb };
               VkSubmitInfo2 si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .waitSemaphoreInfoCount = wait_cnt, .pWaitSemaphoreInfos = wait_cnt ? waits : NULL, .commandBufferInfoCount = 1, .pCommandBufferInfos = &cbsi, .signalSemaphoreInfoCount = sc->present_sem ? 1 : 0, .pSignalSemaphoreInfos = &sig };
               ds->procs.vkQueueSubmit2(submit_q, 1, &si, (VkFence)pr->present_fence);
               vkd_qworker_release_queue(qw_s);
            }
            if (waits != stack_waits) free(waits);
            resp.vk_result = VK_SUCCESS;
            resp.present_seq = seq;
            sc->img_present_seq[pr->image_index] = seq;
            nv_vkd_perf_sc_present(sc->width, sc->height);
            break;
         }
      }
   }
   chan_finish(ch, pay_buf, 0, &resp, sizeof(resp), NV_BRIDGE_FD_NONE);
}

static void handle_wsi_destroy(struct vkd_client *c, struct nv_bridge_chan_hdr *ch,
                               uint8_t *pay_buf, const uint8_t *req, uint32_t rlen) {
   if (rlen == sizeof(struct nvk_vkd_wsi_destroy_req)) {
      const struct nvk_vkd_wsi_destroy_req *dr = (const struct nvk_vkd_wsi_destroy_req *)req;
      struct vkd_dev_state *ds = find_dev(c, dr->device);
      if (ds) {
         for (struct vkd_swapchain **pp = &ds->swapchains; *pp; pp = &(*pp)->next) {
            if ((*pp)->id == dr->swapchain_id) {
               struct vkd_swapchain *sc = *pp; *pp = sc->next;
               nv_vkd_perf_sc_close(sc->width, sc->height);
               if (ds->copy_queue && ds->procs.vkQueueWaitIdle) {
                  struct vkd_qworker *qw_c = vkd_qworker_acquire_queue(ds, (uint64_t)ds->copy_queue);
                  ds->procs.vkQueueWaitIdle(ds->copy_queue);
                  vkd_qworker_release_queue(qw_c);
               }
               if (sc->pack_mode && ds->default_queue && ds->procs.vkQueueWaitIdle) {
                  struct vkd_qworker *qw_d = vkd_qworker_acquire_queue(ds, (uint64_t)ds->default_queue);
                  ds->procs.vkQueueWaitIdle(ds->default_queue);
                  vkd_qworker_release_queue(qw_d);
               }
               destroy_swapchain_pack_resources(ds, sc);
               if (sc->cmd_pool && ds->procs.vkDestroyCommandPool) ds->procs.vkDestroyCommandPool(ds->dev, sc->cmd_pool, NULL);
               if (sc->present_sem && ds->procs.vkDestroySemaphore) ds->procs.vkDestroySemaphore(ds->dev, sc->present_sem, NULL);
               for (uint32_t i = 0; i < sc->image_count; i++) {
                  if (sc->staging_bufs[i] && ds->procs.vkDestroyBuffer) ds->procs.vkDestroyBuffer(ds->dev, sc->staging_bufs[i], NULL);
                  if (sc->staging_mems[i]) {
                     if (ds->procs.vkFreeMemory) ds->procs.vkFreeMemory(ds->dev, sc->staging_mems[i], NULL);
                     dev_mem_remove_and_free_cma(ds, (uint64_t)sc->staging_mems[i]);
                  }
                  if (sc->images[i] && ds->procs.vkDestroyImage) ds->procs.vkDestroyImage(ds->dev, sc->images[i], NULL);
                  if (sc->img_mems[i] && ds->procs.vkFreeMemory) ds->procs.vkFreeMemory(ds->dev, sc->img_mems[i], NULL);
               }
               free(sc);
               break;
            }
         }
      }
   }
   chan_finish(ch, pay_buf, 0, NULL, 0, NV_BRIDGE_FD_NONE);
}

/* ============================================================================
 * Live NVML GPU + RPC Telemetry Thread & Swapchain P0 Performance Clock Lock
 * ============================================================================ */
typedef int (*pfn_nvmlInit)(void);
typedef int (*pfn_nvmlShutdown)(void);
typedef int (*pfn_nvmlDeviceGetHandleByIndex)(unsigned int, void **);
typedef int (*pfn_nvmlDeviceGetClockInfo)(void *, unsigned int, unsigned int *);
typedef int (*pfn_nvmlDeviceGetUtilizationRates)(void *, void *);
typedef int (*pfn_nvmlDeviceGetPowerUsage)(void *, unsigned int *);
typedef int (*pfn_nvmlDeviceGetTemperature)(void *, unsigned int, unsigned int *);
typedef int (*pfn_nvmlDeviceGetMemoryInfo)(void *, void *);
typedef int (*pfn_nvmlDeviceGetPerformanceState)(void *, unsigned int *);
typedef int (*pfn_nvmlDeviceSetPersistenceMode)(void *, unsigned int);
typedef int (*pfn_nvmlDeviceGetMinMaxClockOfPState)(void *, unsigned int, unsigned int, unsigned int *, unsigned int *);
typedef int (*pfn_nvmlDeviceSetGpuLockedClocks)(void *, unsigned int, unsigned int);
typedef int (*pfn_nvmlDeviceResetGpuLockedClocks)(void *);
typedef int (*pfn_nvmlDeviceSetMemoryLockedClocks)(void *, unsigned int, unsigned int);
typedef int (*pfn_nvmlDeviceResetMemoryLockedClocks)(void *);

static volatile int32_t  g_perf_active_sc = 0;
static volatile uint64_t g_perf_lease_until_ticks = 0;

static inline void perf_extend_lease_sec(uint32_t sec) {
   uint64_t deadline = nvk_vkd_cntvct() + nvk_vkd_cntfrq() * (uint64_t)sec;
   uint64_t cur = __atomic_load_n(&g_perf_lease_until_ticks, __ATOMIC_RELAXED);
   while (deadline > cur &&
          !__atomic_compare_exchange_n(&g_perf_lease_until_ticks, &cur, deadline,
                                       true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
   }
}

void nv_vkd_perf_sc_open(uint32_t width, uint32_t height) {
   if (width < 640U || height < 360U) return;
   __atomic_add_fetch(&g_perf_active_sc, 1, __ATOMIC_RELAXED);
   perf_extend_lease_sec(30U);
}

void nv_vkd_perf_sc_present(uint32_t width, uint32_t height) {
   if (width < 640U || height < 360U) return;
   if (__atomic_load_n(&g_perf_active_sc, __ATOMIC_RELAXED) <= 0)
      __atomic_store_n(&g_perf_active_sc, 1, __ATOMIC_RELAXED);
   perf_extend_lease_sec(15U);
}

void nv_vkd_perf_sc_close(uint32_t width, uint32_t height) {
   if (width < 640U || height < 360U) return;
   int32_t rem = __atomic_sub_fetch(&g_perf_active_sc, 1, __ATOMIC_RELAXED);
   if (rem <= 0) {
      __atomic_store_n(&g_perf_active_sc, 0, __ATOMIC_RELAXED);
      __atomic_store_n(&g_perf_lease_until_ticks, 0ULL, __ATOMIC_RELAXED);
   }
}

_Static_assert(offsetof(struct nv_hud_gpu_stats, pso_active) == 128U, "nv_hud_gpu_stats.pso_active offset");
_Static_assert(offsetof(struct nv_hud_gpu_stats, guest_mono_ms) == 144U, "nv_hud_gpu_stats.guest_mono_ms offset");

static inline uint32_t vkd_mono_ms_nonzero(void) {
   struct timespec ts;
   if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 1U;
   uint64_t ms = (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
   return ((uint32_t)ms) | 1U;
}

void nv_vkd_pso_queue_add(int32_t delta) {
   if (!g_bridge || delta == 0) return;
   struct nv_hud_gpu_stats *hud = (struct nv_hud_gpu_stats *)(g_bridge + NV_BRIDGE_HUD_OFF);
   if (delta > 0) {
      __atomic_add_fetch(&hud->pso_queued, (uint32_t)delta, __ATOMIC_RELAXED);
      __atomic_store_n(&hud->pso_last_ms, vkd_mono_ms_nonzero(), __ATOMIC_RELAXED);
   } else {
      uint32_t sub = (uint32_t)(-delta);
      uint32_t cur = __atomic_load_n(&hud->pso_queued, __ATOMIC_RELAXED);
      for (;;) {
         uint32_t next = (cur > sub) ? (cur - sub) : 0U;
         if (__atomic_compare_exchange_n(&hud->pso_queued, &cur, next,
                                         true, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            break;
      }
   }
}

void nv_vkd_pso_compile_begin(uint32_t count) {
   if (!g_bridge) return;
   if (count == 0U) count = 1U;
   struct nv_hud_gpu_stats *hud = (struct nv_hud_gpu_stats *)(g_bridge + NV_BRIDGE_HUD_OFF);
   __atomic_add_fetch(&hud->pso_active, count, __ATOMIC_RELAXED);
   __atomic_store_n(&hud->pso_last_ms, vkd_mono_ms_nonzero(), __ATOMIC_RELAXED);
   if (__atomic_load_n(&g_perf_active_sc, __ATOMIC_RELAXED) > 0)
      perf_extend_lease_sec(15U);
}

void nv_vkd_pso_compile_end(uint32_t count) {
   if (!g_bridge) return;
   if (count == 0U) count = 1U;
   struct nv_hud_gpu_stats *hud = (struct nv_hud_gpu_stats *)(g_bridge + NV_BRIDGE_HUD_OFF);
   uint32_t cur = __atomic_load_n(&hud->pso_active, __ATOMIC_RELAXED);
   for (;;) {
      uint32_t next = (cur > count) ? (cur - count) : 0U;
      if (__atomic_compare_exchange_n(&hud->pso_active, &cur, next,
                                      true, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
         break;
   }
   __atomic_add_fetch(&hud->pso_compiled_total, count, __ATOMIC_RELAXED);
   __atomic_store_n(&hud->pso_last_ms, vkd_mono_ms_nonzero(), __ATOMIC_RELAXED);
}

static void read_guest_dma32_cma_free_mb(double *out_dma32_mb, double *out_cma_mb) {
   *out_dma32_mb = -1.0;
   *out_cma_mb = -1.0;
   FILE *f = fopen("/proc/meminfo", "r");
   if (f) {
      char line[128];
      while (fgets(line, sizeof(line), f)) {
         unsigned long kb = 0;
         if (sscanf(line, "CmaFree: %lu kB", &kb) == 1) {
            *out_cma_mb = (double)kb / 1024.0;
            break;
         }
      }
      fclose(f);
   }
   f = fopen("/proc/zoneinfo", "r");
   if (f) {
      char line[128];
      bool in_dma = false;
      unsigned long dma_pages = 0;
      bool got_any = false;
      while (fgets(line, sizeof(line), f)) {
         if (strncmp(line, "Node ", 5) == 0) {
            in_dma = (strstr(line, "DMA") != NULL);
            continue;
         }
         if (in_dma) {
            unsigned long pages = 0;
            if (sscanf(line, " pages free %lu", &pages) == 1 ||
                sscanf(line, " nr_free_pages %lu", &pages) == 1) {
               dma_pages += pages;
               got_any = true;
               in_dma = false;
            }
         }
      }
      fclose(f);
      if (got_any) {
         double total_dma_free_mb = (double)dma_pages * 4.0 / 1024.0;
         /* DMA/DMA32 pages free includes CmaFree; subtract CmaFree for unmovable DMA headroom */
         *out_dma32_mb = (*out_cma_mb >= 0.0 && total_dma_free_mb >= *out_cma_mb)
            ? (total_dma_free_mb - *out_cma_mb) : total_dma_free_mb;
      }
   }
}

static void *telemetry_thread_main(void *arg) {
   (void)arg;
   void *ml = dlopen("libnvidia-ml.so.1", RTLD_NOW);
   pfn_nvmlInit init_fn = ml ? (pfn_nvmlInit)dlsym(ml, "nvmlInit_v2") : NULL;
   pfn_nvmlShutdown shut_fn = ml ? (pfn_nvmlShutdown)dlsym(ml, "nvmlShutdown") : NULL;
   pfn_nvmlDeviceGetHandleByIndex get_dev = ml ? (pfn_nvmlDeviceGetHandleByIndex)dlsym(ml, "nvmlDeviceGetHandleByIndex_v2") : NULL;
   pfn_nvmlDeviceGetClockInfo get_clk = ml ? (pfn_nvmlDeviceGetClockInfo)dlsym(ml, "nvmlDeviceGetClockInfo") : NULL;
   pfn_nvmlDeviceGetUtilizationRates get_util = ml ? (pfn_nvmlDeviceGetUtilizationRates)dlsym(ml, "nvmlDeviceGetUtilizationRates") : NULL;
   pfn_nvmlDeviceGetPowerUsage get_pwr = ml ? (pfn_nvmlDeviceGetPowerUsage)dlsym(ml, "nvmlDeviceGetPowerUsage") : NULL;
   pfn_nvmlDeviceGetTemperature get_temp = ml ? (pfn_nvmlDeviceGetTemperature)dlsym(ml, "nvmlDeviceGetTemperature") : NULL;
   pfn_nvmlDeviceGetMemoryInfo get_mem = ml ? (pfn_nvmlDeviceGetMemoryInfo)dlsym(ml, "nvmlDeviceGetMemoryInfo") : NULL;
   typedef int (*pfn_nvmlDeviceGetPcieThroughput)(void *, unsigned int, unsigned int *);
   typedef int (*pfn_nvmlDeviceGetClocksEventReasons)(void *, unsigned long long *);
   typedef int (*pfn_nvmlDeviceGetPowerManagementLimit)(void *, unsigned int *);
   typedef int (*pfn_nvmlDeviceGetName)(void *, char *, unsigned int);
   pfn_nvmlDeviceGetPerformanceState get_ps = ml ? (pfn_nvmlDeviceGetPerformanceState)dlsym(ml, "nvmlDeviceGetPerformanceState") : NULL;
   pfn_nvmlDeviceGetPcieThroughput get_pcie = ml ? (pfn_nvmlDeviceGetPcieThroughput)dlsym(ml, "nvmlDeviceGetPcieThroughput") : NULL;
   pfn_nvmlDeviceGetClocksEventReasons get_thr = ml ? (pfn_nvmlDeviceGetClocksEventReasons)dlsym(ml, "nvmlDeviceGetCurrentClocksEventReasons") : NULL;
   pfn_nvmlDeviceGetPowerManagementLimit get_plim = ml ? (pfn_nvmlDeviceGetPowerManagementLimit)dlsym(ml, "nvmlDeviceGetPowerManagementLimit") : NULL;
   pfn_nvmlDeviceGetName get_name = ml ? (pfn_nvmlDeviceGetName)dlsym(ml, "nvmlDeviceGetName") : NULL;
   pfn_nvmlDeviceSetPersistenceMode set_persist = ml ? (pfn_nvmlDeviceSetPersistenceMode)dlsym(ml, "nvmlDeviceSetPersistenceMode") : NULL;
   pfn_nvmlDeviceGetMinMaxClockOfPState get_pstate_clk = ml ? (pfn_nvmlDeviceGetMinMaxClockOfPState)dlsym(ml, "nvmlDeviceGetMinMaxClockOfPState") : NULL;
   pfn_nvmlDeviceSetGpuLockedClocks set_gpu_clks = ml ? (pfn_nvmlDeviceSetGpuLockedClocks)dlsym(ml, "nvmlDeviceSetGpuLockedClocks") : NULL;
   pfn_nvmlDeviceResetGpuLockedClocks rst_gpu_clks = ml ? (pfn_nvmlDeviceResetGpuLockedClocks)dlsym(ml, "nvmlDeviceResetGpuLockedClocks") : NULL;
   pfn_nvmlDeviceSetMemoryLockedClocks set_mem_clks = ml ? (pfn_nvmlDeviceSetMemoryLockedClocks)dlsym(ml, "nvmlDeviceSetMemoryLockedClocks") : NULL;
   pfn_nvmlDeviceResetMemoryLockedClocks rst_mem_clks = ml ? (pfn_nvmlDeviceResetMemoryLockedClocks)dlsym(ml, "nvmlDeviceResetMemoryLockedClocks") : NULL;

   const char *plock_env = getenv("NVGPU_PERF_LOCK");
   bool perf_lock_enabled = (!plock_env || strcmp(plock_env, "0") != 0);
   bool persist_active = false;
   bool gpu_clks_locked = false;
   bool mem_clks_locked = false;
   unsigned int p0_gpc_min = 0, p0_gpc_max = 0;
   unsigned int p0_mem_min = 0, p0_mem_max = 0;

   void *dev = NULL;
   bool nvml_ok = (init_fn && get_dev && init_fn() == 0 && get_dev(0, &dev) == 0);
   struct nv_hud_gpu_stats *hud = (struct nv_hud_gpu_stats *)(g_bridge + NV_BRIDGE_HUD_OFF);
   if (nvml_ok) {
      char gname[64] = "NVIDIA GPU";
      if (get_name) get_name(dev, gname, sizeof(gname));
      gname[sizeof(gname) - 1] = '\0';
      struct { unsigned long long total, free, used; } init_mem = { 0, 0, 0 };
      if (get_mem) get_mem(dev, &init_mem);
      uint32_t s = __atomic_load_n(&hud->seq, __ATOMIC_RELAXED);
      __atomic_store_n(&hud->seq, (s + 1U) | 1U, __ATOMIC_RELEASE);
      memcpy(hud->gpu_name, gname, sizeof(hud->gpu_name));
      hud->vram_total_mb = (uint32_t)(init_mem.total >> 20);
      hud->vram_used_mb  = (uint32_t)(init_mem.used >> 20);
      hud->gart_used_mb  = (uint32_t)__atomic_load_n(&g_stat_cma_mb, __ATOMIC_RELAXED);
      __atomic_store_n(&hud->magic, NV_HUD_MAGIC, __ATOMIC_RELEASE);
      __atomic_store_n(&hud->seq, ((s + 1U) | 1U) + 1U, __ATOMIC_RELEASE);

      if (perf_lock_enabled) {
         if (set_persist && set_persist(dev, 1U /* NVML_FEATURE_ENABLED */) == 0)
            persist_active = true;
         if (get_pstate_clk) {
            if (get_pstate_clk(dev, 0U /* GRAPHICS */, 0U /* P0 */, &p0_gpc_min, &p0_gpc_max) != 0)
               p0_gpc_min = p0_gpc_max = 0;
            if (get_pstate_clk(dev, 2U /* MEM */, 0U /* P0 */, &p0_mem_min, &p0_mem_max) != 0)
               p0_mem_min = p0_mem_max = 0;
         }
         fprintf(stderr, "[nv-diag] NVML Persistence=%s P0_bounds=(GPC %u..%u MHz, MEM %u..%u MHz)\n",
                 persist_active ? "ON" : "OFF", p0_gpc_min, p0_gpc_max, p0_mem_min, p0_mem_max);
      }
   }
   if (nvml_ok && get_plim) {
      unsigned int plim_mw = 0;
      if (get_plim(dev, &plim_mw) == 0)
         fprintf(stderr, "[nv-diag] NVML PowerManagementLimit = %.1f W\n", (double)plim_mw / 1000.0);
   }
   uint64_t prev_rpcs = 0, prev_ring = 0, prev_sub = 0, prev_cu = 0, prev_gs = 0, prev_ws = 0;
   uint64_t last_tick_work = 0;
   uint64_t prev_gen[512] = {0}, prev_hi[64] = {0}, prev_rop[512] = {0};

   while (!g_stop && !__atomic_load_n(&g_ctrl->host_stop, __ATOMIC_ACQUIRE)) {
      for (int i = 0; i < 50 && !g_stop && !__atomic_load_n(&g_ctrl->host_stop, __ATOMIC_ACQUIRE); i++) {
         __atomic_store_n(&hud->guest_mono_ms, vkd_mono_ms_nonzero(), __ATOMIC_RELAXED);
         if (nvml_ok && perf_lock_enabled) {
            uint64_t cur_work = __atomic_load_n(&g_stat_submits, __ATOMIC_RELAXED) +
                                __atomic_load_n(&g_stat_ring_recs, __ATOMIC_RELAXED);
            int32_t sc_cnt = __atomic_load_n(&g_perf_active_sc, __ATOMIC_RELAXED);
            if (sc_cnt > 0 && cur_work != last_tick_work) {
               /* Keep lease alive during long shader-compile / level-load screens */
               perf_extend_lease_sec(15U);
            }
            last_tick_work = cur_work;

            uint64_t lease_t = __atomic_load_n(&g_perf_lease_until_ticks, __ATOMIC_RELAXED);
            uint64_t now_t = nvk_vkd_cntvct();
            bool want_lock = (sc_cnt > 0 && lease_t > now_t);
            if (sc_cnt > 0 && lease_t <= now_t) {
               /* Orphaned swapchain (e.g. game called ExitProcess without SC_DESTROY) went idle */
               __atomic_store_n(&g_perf_active_sc, 0, __ATOMIC_RELAXED);
            }

            if (want_lock && !gpu_clks_locked && set_gpu_clks && p0_gpc_max > 0) {
               /* On Blackwell VF curves, P0 min is 180 MHz; try NVML_CLOCK_LIMIT_ID_TDP (0xfffffffe)
                * first to pin >= rated TDP base clock while keeping full boost + thermal throttling,
                * falling back to 75% of P0 max (~2317 MHz base on RTX 5070) if symbolic ID unsupported. */
               unsigned int target_min = (p0_gpc_min >= 1500U) ? p0_gpc_min : (p0_gpc_max * 75U / 100U);
               int grc = set_gpu_clks(dev, 0xfffffffeU /* NVML_CLOCK_LIMIT_ID_TDP */, p0_gpc_max);
               bool used_tdp_id = (grc == 0);
               if (grc != 0)
                  grc = set_gpu_clks(dev, target_min, p0_gpc_max);
               gpu_clks_locked = (grc == 0);
               if (set_mem_clks && p0_mem_max > 0)
                  mem_clks_locked = (set_mem_clks(dev, p0_mem_min, p0_mem_max) == 0);
               if (gpu_clks_locked || mem_clks_locked) {
                  if (used_tdp_id) {
                     fprintf(stderr, "[nv-diag] NVML P0 Performance Lock ENGAGED (gpc=TDP_BASE..%u MHz [OK], mem=%u..%u MHz [%s])\n",
                             p0_gpc_max, p0_mem_min, p0_mem_max, mem_clks_locked ? "OK" : "skip");
                  } else {
                     fprintf(stderr, "[nv-diag] NVML P0 Performance Lock ENGAGED (gpc=%u..%u MHz [%s], mem=%u..%u MHz [%s])\n",
                             target_min, p0_gpc_max, gpu_clks_locked ? "OK" : "skip",
                             p0_mem_min, p0_mem_max, mem_clks_locked ? "OK" : "skip");
                  }
               } else {
                  perf_lock_enabled = false;
               }
            } else if (!want_lock && (gpu_clks_locked || mem_clks_locked)) {
               if (gpu_clks_locked && rst_gpu_clks) rst_gpu_clks(dev);
               if (mem_clks_locked && rst_mem_clks) rst_mem_clks(dev);
               gpu_clks_locked = false;
               mem_clks_locked = false;
               fprintf(stderr, "[nv-diag] NVML P0 Performance Lock RELEASED (idle P-states restored)\n");
            }
         }
         if (nvml_ok && (i % 5 == 0) && __atomic_load_n(&hud->hud_active, __ATOMIC_RELAXED) > 0) {
            unsigned int hgpc = 0, hmclk = 0, hpwr = 0, htemp = 0, hps = 0, htx = 0, hrx = 0;
            struct { unsigned int gpu, memory; } hutil = { 0, 0 };
            struct { unsigned long long total, free, used; } hmem = { 0, 0, 0 };
            if (get_clk) { get_clk(dev, 0, &hgpc); get_clk(dev, 2, &hmclk); }
            if (get_util) get_util(dev, &hutil);
            if (get_pwr) get_pwr(dev, &hpwr);
            if (get_temp) get_temp(dev, 0, &htemp);
            if (get_mem) get_mem(dev, &hmem);
            if (get_ps) get_ps(dev, &hps);
            if (get_pcie) { get_pcie(dev, 0, &htx); get_pcie(dev, 1, &hrx); }
            uint32_t s = __atomic_load_n(&hud->seq, __ATOMIC_RELAXED);
            uint32_t odd = (s + 1U) | 1U;
            __atomic_store_n(&hud->seq, odd, __ATOMIC_RELEASE);
            hud->gpu_util_pct  = hutil.gpu;
            hud->mem_util_pct  = hutil.memory;
            hud->temp_c        = htemp;
            hud->power_mw      = hpwr;
            hud->gpc_mhz       = hgpc;
            hud->mclk_mhz      = hmclk;
            hud->vram_used_mb  = (uint32_t)(hmem.used >> 20);
            hud->vram_total_mb = (uint32_t)(hmem.total >> 20);
            hud->gart_used_mb  = (uint32_t)__atomic_load_n(&g_stat_cma_mb, __ATOMIC_RELAXED);
            hud->pcie_tx_mbs   = htx >> 10;
            hud->pcie_rx_mbs   = hrx >> 10;
            hud->pstate        = hps;
            __atomic_store_n(&hud->seq, odd + 1U, __ATOMIC_RELEASE);
         }
         usleep(100000);
      }
      if (g_stop || __atomic_load_n(&g_ctrl->host_stop, __ATOMIC_ACQUIRE)) break;

      uint64_t rpcs = __atomic_load_n(&g_stat_rpcs, __ATOMIC_RELAXED);
      uint64_t ring = __atomic_load_n(&g_stat_ring_recs, __ATOMIC_RELAXED);
      uint64_t sub  = __atomic_load_n(&g_stat_submits, __ATOMIC_RELAXED);
      uint64_t cu   = __atomic_load_n(&g_stat_cu_launches, __ATOMIC_RELAXED);
      uint64_t gs   = __atomic_load_n(&g_stat_get_sem, __ATOMIC_RELAXED);
      uint64_t ws   = __atomic_load_n(&g_stat_wait_sem, __ATOMIC_RELAXED);
      uint64_t dr = rpcs - prev_rpcs, drg = ring - prev_ring, dsub = sub - prev_sub;
      uint64_t dcu = cu - prev_cu, dgs = gs - prev_gs, dws = ws - prev_ws;
      prev_rpcs = rpcs; prev_ring = ring; prev_sub = sub; prev_cu = cu; prev_gs = gs; prev_ws = ws;
      if (dr == 0 && drg == 0) continue;

      /* Compute top 5 RPC opcodes/sec in this 5s window */
      uint32_t top_op[5] = {0}; uint64_t top_v[5] = {0};
      for (uint32_t i = 0; i < 512; i++) {
         uint64_t c = __atomic_load_n(&g_op_gen_cnt[i], __ATOMIC_RELAXED);
         uint64_t d = c - prev_gen[i]; prev_gen[i] = c;
         if (d > top_v[4]) {
            int p = 4; while (p > 0 && d > top_v[p - 1]) { top_v[p] = top_v[p - 1]; top_op[p] = top_op[p - 1]; p--; }
            top_v[p] = d; top_op[p] = i;
         }
      }
      for (uint32_t i = 0; i < 64; i++) {
         uint64_t c = __atomic_load_n(&g_op_hi_cnt[i], __ATOMIC_RELAXED);
         uint64_t d = c - prev_hi[i]; prev_hi[i] = c;
         if (d > top_v[4]) {
            int p = 4; while (p > 0 && d > top_v[p - 1]) { top_v[p] = top_v[p - 1]; top_op[p] = top_op[p - 1]; p--; }
            top_v[p] = d; top_op[p] = 0xFFFF0000U | i;
         }
      }
      char top_str[192] = "";
      size_t tp = 0;
      for (int i = 0; i < 5 && top_v[i] >= 5; i++) {
         if (top_op[i] >= 0xFFFF0000U)
            tp += (size_t)snprintf(top_str + tp, sizeof(top_str) - tp, "%s0x%x=%llu", i ? " " : "", top_op[i], (unsigned long long)(top_v[i] / 5));
         else
            tp += (size_t)snprintf(top_str + tp, sizeof(top_str) - tp, "%sop%u=%llu", i ? " " : "", top_op[i], (unsigned long long)(top_v[i] / 5));
      }

      uint32_t rtop_op[5] = {0}; uint64_t rtop_v[5] = {0};
      for (uint32_t i = 0; i < 512; i++) {
         uint64_t c = __atomic_load_n(&g_ring_op_cnt[i], __ATOMIC_RELAXED);
         uint64_t d = c - prev_rop[i]; prev_rop[i] = c;
         if (d > rtop_v[4]) {
            int p = 4; while (p > 0 && d > rtop_v[p - 1]) { rtop_v[p] = rtop_v[p - 1]; rtop_op[p] = rtop_op[p - 1]; p--; }
            rtop_v[p] = d; rtop_op[p] = i;
         }
      }
      char rtop_str[192] = "";
      size_t rtp = 0;
      for (int i = 0; i < 5 && rtop_v[i] >= 5; i++) {
         rtp += (size_t)snprintf(rtop_str + rtp, sizeof(rtop_str) - rtp, "%sop%u=%llu", i ? " " : "", rtop_op[i], (unsigned long long)(rtop_v[i] / 5));
      }

      unsigned int gpc = 0, mclk = 0, pwr_mw = 0, temp = 0, ps = 99, pcie_tx_kb = 0, pcie_rx_kb = 0;
      unsigned long long thr_reasons = 0;
      struct { unsigned int gpu, memory; } util = { 0, 0 };
      struct { unsigned long long total, free, used; } mem = { 0, 0, 0 };
      if (nvml_ok) {
         if (get_clk) { get_clk(dev, 0 /* NVML_CLOCK_GRAPHICS */, &gpc); get_clk(dev, 2 /* NVML_CLOCK_MEM */, &mclk); }
         if (get_util) get_util(dev, &util);
         if (get_pwr) get_pwr(dev, &pwr_mw);
         if (get_temp) get_temp(dev, 0 /* NVML_TEMPERATURE_GPU */, &temp);
         if (get_mem) get_mem(dev, &mem);
         if (get_ps) get_ps(dev, &ps);
         if (get_pcie) { get_pcie(dev, 0 /* TX */, &pcie_tx_kb); get_pcie(dev, 1 /* RX */, &pcie_rx_kb); }
         if (get_thr) get_thr(dev, &thr_reasons);
      }
      uint64_t cma_mb = __atomic_load_n(&g_stat_cma_mb, __ATOMIC_RELAXED);
      static uint64_t prev_cbt = 0, prev_xbt = 0, prev_vt = 0, prev_bh = 0;
      uint64_t cbt = __atomic_load_n(&g_stat_sub_cbar_ticks, __ATOMIC_RELAXED);
      uint64_t xbt = __atomic_load_n(&g_stat_sub_xbar_ticks, __ATOMIC_RELAXED);
      uint64_t vt = __atomic_load_n(&g_stat_sub_vk_ticks, __ATOMIC_RELAXED);
      uint64_t bh = __atomic_load_n(&g_stat_sub_bar_hits, __ATOMIC_RELAXED);
      uint64_t dcbt = cbt - prev_cbt; prev_cbt = cbt;
      uint64_t dxbt = xbt - prev_xbt; prev_xbt = xbt;
      uint64_t dvt = vt - prev_vt; prev_vt = vt;
      uint64_t dbh = bh - prev_bh; prev_bh = bh;
      double t_to_us = 1000000.0 / (double)nvk_vkd_cntfrq();
      double cbar_us = dsub ? ((double)dcbt * t_to_us / (double)dsub) : 0.0;
      double xbar_us = dsub ? ((double)dxbt * t_to_us / (double)dsub) : 0.0;
      double vk_us = dsub ? ((double)dvt * t_to_us / (double)dsub) : 0.0;
      double bh_pct = dsub ? (100.0 * (double)dbh / (double)dsub) : 0.0;
      double dma32_free_mb = -1.0, cma_free_mb = -1.0;
      read_guest_dma32_cma_free_mb(&dma32_free_mb, &cma_free_mb);
      fprintf(stderr,
              "[nv-diag] P%u gpc_mhz=%.1f mclk=%u gpu%%=%u fb%%=%u pwr_w=%.1f temp=%uC pcie_tx=%.0fMB/s pcie_rx=%.0fMB/s thr=0x%llx vram_used_mb=%.1f gart_used_mb=%.1f dma32_free_mb=%.0f cma_free_mb=%.0f | rpc/s=%llu ring/s=%llu sub/s=%llu(cbar=%.0fus xbar=%.0fus/%.0f%% vk=%.0fus) getsem/s=%llu waitsem/s=%llu cu/s=%llu | top: %s | rtop: %s\n",
              ps, (double)gpc, mclk, util.gpu, util.memory, (double)pwr_mw / 1000.0, temp,
              (double)pcie_tx_kb / 1024.0, (double)pcie_rx_kb / 1024.0, thr_reasons,
              (double)mem.used / (1024.0 * 1024.0), (double)cma_mb, dma32_free_mb, cma_free_mb,
              (unsigned long long)(dr / 5), (unsigned long long)(drg / 5),
              (unsigned long long)(dsub / 5), cbar_us, xbar_us, bh_pct, vk_us,
              (unsigned long long)(dgs / 5),
              (unsigned long long)(dws / 5), (unsigned long long)(dcu / 5), top_str, rtop_str);
      {
         static uint64_t p_rb[NVK_VKD_TOTAL_RING_SLOTS];
         static uint64_t p_clw = 0;
         double freq5 = (double)nvk_vkd_cntfrq() * 5.0;
         uint64_t b15 = __atomic_load_n(&g_stat_ring_busy_ticks[15], __ATOMIC_RELAXED);
         double pct15 = 100.0 * (double)(b15 - p_rb[15]) / freq5;
         p_rb[15] = b15;
         uint64_t bclw = d3d12_vkd_cl_workers_busy_ticks();
         double pct_clw = 100.0 * (double)(bclw - p_clw) / freq5;
         p_clw = bclw;
         double sum_cmd = 0.0;
         for (uint32_t si = 0; si < 15U; si++) {
            uint64_t b = __atomic_load_n(&g_stat_ring_busy_ticks[si], __ATOMIC_RELAXED);
            sum_cmd += 100.0 * (double)(b - p_rb[si]) / freq5;
            p_rb[si] = b;
         }
         if (pct15 > 0.1 || pct_clw > 0.1 || sum_cmd > 0.1) {
            fprintf(stderr, "[nv-ring-busy] slot15=%.1f%% cl_workers=%.1f%% cmd_slots_sum=%.1f%%\n",
                    pct15, pct_clw, sum_cmd);
         }
      }
      d3d12_vkd_log_prof_5s();
      /* Report any qworker with in-flight submits when GPU/RPCs look stalled */
      if (dsub == 0) {
         pthread_mutex_lock(&g_sess_mtx);
         for (int si = 0; si < VKD_MAX_SESSIONS; si++) {
            struct vkd_client *sc = g_sessions[si];
            if (!sc) continue;
            pthread_rwlock_rdlock(&sc->devs_lock);
            for (struct vkd_dev_state *ds = sc->devs; ds; ds = ds->next) {
               uint32_t qn = __atomic_load_n(&ds->qw_cnt, __ATOMIC_ACQUIRE);
               for (uint32_t qi = 0; qi < qn; qi++) {
                  struct vkd_qworker *qw = ds->qworkers[qi];
                  if (!qw) continue;
                  uint32_t st = __atomic_load_n(&qw->state, __ATOMIC_ACQUIRE);
                  if (st != 0U || qw->enq_seq != qw->done_seq) {
                     fprintf(stderr, "[nv-diag-qw] q=0x%llx slot=%u enq=%llu done=%llu state=%u dep_q=0x%llx dep_seq=%llu\n",
                             (unsigned long long)qw->queue_handle, qw->q_slot_idx,
                             (unsigned long long)qw->enq_seq, (unsigned long long)qw->done_seq,
                             st, (unsigned long long)qw->wait_dep_q, (unsigned long long)qw->wait_dep_seq);
                  }
               }
            }
            pthread_rwlock_unlock(&sc->devs_lock);
         }
         pthread_mutex_unlock(&g_sess_mtx);
      }
   }
   if (nvml_ok) {
      if (gpu_clks_locked && rst_gpu_clks) rst_gpu_clks(dev);
      if (mem_clks_locked && rst_mem_clks) rst_mem_clks(dev);
      if (persist_active && set_persist) set_persist(dev, 0U /* NVML_FEATURE_DISABLED */);
      if (shut_fn) shut_fn();
   }
   if (ml) dlclose(ml);
   return NULL;
}

/* ============================================================================
 * Zero-Malloc Streaming NVIDIA GLCache Pack / Unpack (/tmp/nv_glcache <-> host)
 * Never allocates a whole-archive heap buffer so even >1 GiB caches cannot OOM!
 * ============================================================================ */
static void glcache_mkdirs(const char *path) {
   char tmp[512];
   snprintf(tmp, sizeof(tmp), "%s", path);
   for (char *p = tmp + 1; *p; p++) {
      if (*p == '/') {
         *p = '\0';
         mkdir(tmp, 0755);
         *p = '/';
      }
   }
}

/* Streaming unpack state (CACHE_PUT) */
struct glc_put_state {
   int      stage;       /* 0=hdr(8B), 1=ent_hdr(12B), 2=path(plen), 3=data(flen), 4=done/err */
   uint8_t  buf[512];
   uint32_t buf_pos;
   uint32_t files_rem;
   uint32_t restored;
   uint32_t plen;
   uint64_t flen_rem;
   uint64_t total_in;
   FILE    *fp;
};
static struct glc_put_state g_glc_put;

static void glc_put_reset(void) {
   if (g_glc_put.fp) { fclose(g_glc_put.fp); g_glc_put.fp = NULL; }
   memset(&g_glc_put, 0, sizeof(g_glc_put));
}

static void glc_snapshot_restored_fp(void);
static void handle_cache_put(struct nv_bridge_chan_hdr *ch, uint8_t *pay_buf,
                             const uint8_t *req, uint32_t rlen) {
   if (rlen < sizeof(struct nv_bridge_cache_hdr)) {
      chan_finish(ch, pay_buf, -EINVAL, NULL, 0, NV_BRIDGE_FD_NONE);
      return;
   }
   struct nv_bridge_cache_hdr chdr;
   memcpy(&chdr, req, sizeof(chdr));
   if (chdr.flags & 1U) glc_put_reset();

   const uint8_t *p = req + sizeof(chdr);
   uint32_t rem = rlen - (uint32_t)sizeof(chdr);
   g_glc_put.total_in += rem;

   while (rem > 0 && g_glc_put.stage < 4) {
      if (g_glc_put.stage == 0) {
         uint32_t need = 8U - g_glc_put.buf_pos;
         uint32_t take = rem < need ? rem : need;
         memcpy(g_glc_put.buf + g_glc_put.buf_pos, p, take);
         g_glc_put.buf_pos += take; p += take; rem -= take;
         if (g_glc_put.buf_pos == 8U) {
            uint32_t magic = 0, cnt = 0;
            memcpy(&magic, g_glc_put.buf, 4);
            memcpy(&cnt, g_glc_put.buf + 4, 4);
            g_glc_put.buf_pos = 0;
            if (magic != NV_GLCACHE_PACK_MAGIC || cnt == 0) {
               g_glc_put.stage = 4;
            } else {
               g_glc_put.files_rem = cnt;
               g_glc_put.stage = 1;
            }
         }
      } else if (g_glc_put.stage == 1) {
         uint32_t need = 12U - g_glc_put.buf_pos;
         uint32_t take = rem < need ? rem : need;
         memcpy(g_glc_put.buf + g_glc_put.buf_pos, p, take);
         g_glc_put.buf_pos += take; p += take; rem -= take;
         if (g_glc_put.buf_pos == 12U) {
            memcpy(&g_glc_put.plen, g_glc_put.buf, 4);
            memcpy(&g_glc_put.flen_rem, g_glc_put.buf + 4, 8);
            g_glc_put.buf_pos = 0;
            if (g_glc_put.plen == 0 || g_glc_put.plen >= 400) {
               g_glc_put.stage = 4;
            } else {
               g_glc_put.stage = 2;
            }
         }
      } else if (g_glc_put.stage == 2) {
         uint32_t need = g_glc_put.plen - g_glc_put.buf_pos;
         uint32_t take = rem < need ? rem : need;
         memcpy(g_glc_put.buf + g_glc_put.buf_pos, p, take);
         g_glc_put.buf_pos += take; p += take; rem -= take;
         if (g_glc_put.buf_pos == g_glc_put.plen) {
            g_glc_put.buf[g_glc_put.plen] = '\0';
            g_glc_put.buf_pos = 0;
            if (!strstr((const char *)g_glc_put.buf, "..")) {
               char full[512];
               snprintf(full, sizeof(full), "/tmp/nv_glcache/%s", (const char *)g_glc_put.buf);
               glcache_mkdirs(full);
               g_glc_put.fp = fopen(full, "wb");
            }
            if (g_glc_put.flen_rem == 0) {
               if (g_glc_put.fp) { fclose(g_glc_put.fp); g_glc_put.fp = NULL; g_glc_put.restored++; }
               g_glc_put.stage = (--g_glc_put.files_rem > 0) ? 1 : 4;
            } else {
               g_glc_put.stage = 3;
            }
         }
      } else if (g_glc_put.stage == 3) {
         uint32_t take = (rem < g_glc_put.flen_rem) ? rem : (uint32_t)g_glc_put.flen_rem;
         if (g_glc_put.fp && take > 0) (void)fwrite(p, 1, take, g_glc_put.fp);
         p += take; rem -= take; g_glc_put.flen_rem -= take;
         if (g_glc_put.flen_rem == 0) {
            if (g_glc_put.fp) { fclose(g_glc_put.fp); g_glc_put.fp = NULL; g_glc_put.restored++; }
            g_glc_put.stage = (--g_glc_put.files_rem > 0) ? 1 : 4;
         }
      }
   }

   if (chdr.flags & 2U) {
      fprintf(stderr, "[nvidia-vkd] Unpacked %u GLCache files (%.2f MiB, streaming) into /tmp/nv_glcache\n",
              g_glc_put.restored, (double)g_glc_put.total_in / (1024.0 * 1024.0));
      glc_put_reset();
      glc_snapshot_restored_fp();
   }
   chan_finish(ch, pay_buf, 0, NULL, 0, NV_BRIDGE_FD_NONE);
}

/* Streaming pack state (CACHE_GET) + dirty-check fingerprint */
#define GLC_MAX_FILES 128
struct glc_file_ent {
   char     rel[320];
   uint32_t plen;
   uint64_t flen;
   int64_t  mt_sec;
   int64_t  mt_nsec;
};
struct glc_get_state {
   struct glc_file_ent files[GLC_MAX_FILES];
   uint32_t            cnt;
   uint32_t            idx;
   int                 stage;   /* 0=hdr(8B), 1=ent_hdr+path, 2=data, 3=eof */
   uint32_t            meta_pos;
   uint64_t            file_rem;
   uint64_t            total_out;
   FILE               *fp;
};
static struct glc_get_state g_glc_get;
static bool                 g_glc_has_restored_fp = false;
static uint32_t             g_glc_restored_cnt = 0;
static uint64_t             g_glc_restored_bytes = 0;
static uint64_t             g_glc_restored_hash = 0;

static void glc_get_reset(void) {
   if (g_glc_get.fp) { fclose(g_glc_get.fp); g_glc_get.fp = NULL; }
   memset(&g_glc_get, 0, sizeof(g_glc_get));
}

static void glcache_walk_collect(const char *root, const char *rel) {
   char dpath[512];
   if (rel[0]) snprintf(dpath, sizeof(dpath), "%s/%s", root, rel);
   else snprintf(dpath, sizeof(dpath), "%s", root);
   DIR *d = opendir(dpath);
   if (!d) return;
   struct dirent *de;
   while ((de = readdir(d)) != NULL) {
      if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
      char subrel[320], full[512];
      if (rel[0]) snprintf(subrel, sizeof(subrel), "%s/%s", rel, de->d_name);
      else snprintf(subrel, sizeof(subrel), "%s", de->d_name);
      snprintf(full, sizeof(full), "%s/%s", root, subrel);
      struct stat st;
      if (lstat(full, &st) != 0) continue;
      if (S_ISDIR(st.st_mode)) {
         glcache_walk_collect(root, subrel);
      } else if (S_ISREG(st.st_mode) && st.st_size > 0 && g_glc_get.cnt < GLC_MAX_FILES) {
         struct glc_file_ent *e = &g_glc_get.files[g_glc_get.cnt++];
         snprintf(e->rel, sizeof(e->rel), "%s", subrel);
         e->plen = (uint32_t)strlen(e->rel);
         e->flen = (uint64_t)st.st_size;
         e->mt_sec = (int64_t)st.st_mtim.tv_sec;
         e->mt_nsec = (int64_t)st.st_mtim.tv_nsec;
      }
   }
   closedir(d);
}

static uint64_t glcache_compute_fp(uint32_t *out_cnt, uint64_t *out_bytes) {
   uint64_t tot = 0, hsum = 0;
   for (uint32_t i = 0; i < g_glc_get.cnt; i++) {
      const struct glc_file_ent *e = &g_glc_get.files[i];
      tot += e->flen;
      uint64_t h = 14695981039346656037ULL;
      for (uint32_t j = 0; j < e->plen; j++) { h ^= (uint8_t)e->rel[j]; h *= 1099511628211ULL; }
      h ^= e->flen; h *= 1099511628211ULL;
      h ^= (uint64_t)e->mt_sec; h *= 1099511628211ULL;
      h ^= (uint64_t)e->mt_nsec; h *= 1099511628211ULL;
      hsum += h; /* order-independent commutative sum */
   }
   if (out_cnt) *out_cnt = g_glc_get.cnt;
   if (out_bytes) *out_bytes = tot;
   return hsum;
}

static void glc_snapshot_restored_fp(void) {
   glc_get_reset();
   glcache_walk_collect("/tmp/nv_glcache", "");
   g_glc_restored_hash = glcache_compute_fp(&g_glc_restored_cnt, &g_glc_restored_bytes);
   g_glc_has_restored_fp = (g_glc_restored_cnt > 0);
   glc_get_reset();
}

static void glcache_clear_dir(const char *dpath) {
   DIR *d = opendir(dpath);
   if (!d) return;
   struct dirent *de;
   while ((de = readdir(d)) != NULL) {
      if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
      char full[512];
      snprintf(full, sizeof(full), "%s/%s", dpath, de->d_name);
      struct stat st;
      if (lstat(full, &st) != 0) continue;
      if (S_ISDIR(st.st_mode)) {
         glcache_clear_dir(full);
         rmdir(full);
      } else {
         unlink(full);
      }
   }
   closedir(d);
}

static void handle_cache_clear(struct nv_bridge_chan_hdr *ch, uint8_t *pay_buf) {
   glc_put_reset();
   glc_get_reset();
   glcache_clear_dir("/tmp/nv_glcache");
   g_glc_has_restored_fp = false;
   g_glc_restored_cnt = 0;
   g_glc_restored_bytes = 0;
   g_glc_restored_hash = 0;
   if (g_bridge) {
      struct nv_hud_gpu_stats *hud = (struct nv_hud_gpu_stats *)(g_bridge + NV_BRIDGE_HUD_OFF);
      if (__atomic_load_n(&hud->pso_active, __ATOMIC_RELAXED) == 0U &&
          __atomic_load_n(&hud->pso_queued, __ATOMIC_RELAXED) == 0U) {
         __atomic_store_n(&hud->pso_compiled_total, 0U, __ATOMIC_RELAXED);
         __atomic_store_n(&hud->pso_last_ms, 0U, __ATOMIC_RELAXED);
      }
   }
   chan_finish(ch, pay_buf, 0, NULL, 0, NV_BRIDGE_FD_NONE);
}

static void handle_cache_get(struct nv_bridge_chan_hdr *ch, uint8_t *pay_buf,
                             const uint8_t *req, uint32_t rlen) {
   if (rlen < sizeof(struct nv_bridge_cache_hdr)) {
      chan_finish(ch, pay_buf, -EINVAL, NULL, 0, NV_BRIDGE_FD_NONE);
      return;
   }
   struct nv_bridge_cache_hdr chdr;
   memcpy(&chdr, req, sizeof(chdr));
   bool skipped_clean = false;
   if (chdr.offset == 0) {
      glc_get_reset();
      glcache_walk_collect("/tmp/nv_glcache", "");
      if (g_glc_get.cnt == 0) {
         g_glc_get.stage = 3;
      } else if (g_glc_has_restored_fp) {
         uint32_t c_cnt = 0; uint64_t c_bytes = 0;
         uint64_t c_hash = glcache_compute_fp(&c_cnt, &c_bytes);
         if (c_cnt == g_glc_restored_cnt && c_bytes == g_glc_restored_bytes && c_hash == g_glc_restored_hash) {
            fprintf(stderr, "[nvidia-vkd] GLCache unchanged (%u files, %.2f MiB) — skipping re-pack\n",
                    c_cnt, (double)c_bytes / (1024.0 * 1024.0));
            g_glc_get.stage = 3;
            skipped_clean = true;
         }
      }
   }

   uint32_t cap = chdr.length;
   if (cap > NV_BRIDGE_BIG_SIZE - (uint32_t)sizeof(chdr))
      cap = NV_BRIDGE_BIG_SIZE - (uint32_t)sizeof(chdr);

   uint8_t *dst_base = (cap + sizeof(chdr) <= NV_BRIDGE_CHAN_MAX_PAY)
                       ? pay_buf : (g_bridge + NV_BRIDGE_BIG_OFF);
   uint8_t *out = dst_base + sizeof(struct nv_bridge_cache_hdr);
   uint32_t produced = 0;

   while (produced < cap && g_glc_get.stage < 3) {
      if (g_glc_get.stage == 0) {
         uint8_t hdr[8];
         uint32_t magic = NV_GLCACHE_PACK_MAGIC;
         memcpy(hdr, &magic, 4);
         memcpy(hdr + 4, &g_glc_get.cnt, 4);
         uint32_t need = 8U - g_glc_get.meta_pos;
         uint32_t take = (cap - produced < need) ? (cap - produced) : need;
         memcpy(out + produced, hdr + g_glc_get.meta_pos, take);
         produced += take; g_glc_get.meta_pos += take;
         if (g_glc_get.meta_pos == 8U) { g_glc_get.meta_pos = 0; g_glc_get.stage = 1; }
      } else if (g_glc_get.stage == 1) {
         if (g_glc_get.idx >= g_glc_get.cnt) { g_glc_get.stage = 3; break; }
         struct glc_file_ent *e = &g_glc_get.files[g_glc_get.idx];
         uint8_t meta[12 + 320];
         uint32_t mlen = 12U + e->plen;
         memcpy(meta, &e->plen, 4);
         memcpy(meta + 4, &e->flen, 8);
         memcpy(meta + 12, e->rel, e->plen);
         uint32_t need = mlen - g_glc_get.meta_pos;
         uint32_t take = (cap - produced < need) ? (cap - produced) : need;
         memcpy(out + produced, meta + g_glc_get.meta_pos, take);
         produced += take; g_glc_get.meta_pos += take;
         if (g_glc_get.meta_pos == mlen) {
            g_glc_get.meta_pos = 0;
            g_glc_get.file_rem = e->flen;
            char full[512];
            snprintf(full, sizeof(full), "/tmp/nv_glcache/%s", e->rel);
            g_glc_get.fp = fopen(full, "rb");
            g_glc_get.stage = 2;
         }
      } else if (g_glc_get.stage == 2) {
         uint32_t space = cap - produced;
         uint32_t want = (g_glc_get.file_rem < space) ? (uint32_t)g_glc_get.file_rem : space;
         size_t got = g_glc_get.fp ? fread(out + produced, 1, want, g_glc_get.fp) : 0;
         if (got < want) memset(out + produced + got, 0, want - got);
         produced += want;
         g_glc_get.file_rem -= want;
         if (g_glc_get.file_rem == 0) {
            if (g_glc_get.fp) { fclose(g_glc_get.fp); g_glc_get.fp = NULL; }
            g_glc_get.idx++;
            g_glc_get.stage = (g_glc_get.idx < g_glc_get.cnt) ? 1 : 3;
         }
      }
   }

   g_glc_get.total_out += produced;
   bool eof = (g_glc_get.stage >= 3);
   struct nv_bridge_cache_hdr rh = { .offset = chdr.offset, .length = produced, .flags = eof ? 2U : 0U };
   memcpy(dst_base, &rh, sizeof(rh));
   uint32_t total = (uint32_t)sizeof(rh) + produced;
   ch->status = 0;
   ch->resp_len = total;
   ch->resp_fd_kind = NV_BRIDGE_FD_NONE;
   ch->use_big = (dst_base == (g_bridge + NV_BRIDGE_BIG_OFF)) ? 1U : 0U;
   if (eof) {
      if (!skipped_clean) {
         fprintf(stderr, "[nvidia-vkd] Streamed %u GLCache files (%.2f MiB, 0 B heap) from /tmp/nv_glcache\n",
                 g_glc_get.cnt, (double)g_glc_get.total_out / (1024.0 * 1024.0));
      }
      glc_get_reset();
   }
   __atomic_store_n(&ch->state, NV_CHAN_RESP_READY, __ATOMIC_SEQ_CST);
   if (__atomic_load_n(&ch->host_sleeping, __ATOMIC_SEQ_CST))
      nvbridge_kick_host(0x200U | chan_id_of(ch));
}

/* ============================================================================
 * 16 Concurrent Channel Worker Threads (4 fast-lane + 12 compiler/general!)
 * ============================================================================ */
static void *chan_worker_main(void *arg) {
   uint32_t cid = (uint32_t)(uintptr_t)arg;
   uint8_t *slot_base = g_bridge + NV_BRIDGE_CHAN_OFF + (size_t)cid * NV_BRIDGE_CHAN_STRIDE;
   struct nv_bridge_chan_hdr *ch = (struct nv_bridge_chan_hdr *)slot_base;
   uint8_t *pay_buf = slot_base + 4096U;
   uint32_t irq_seq = 0;
   /* Keep primary RPC lane (cid 1) warm for 2.5 ms and lane 2 for 500 us to eliminate
    * ~160 us AF_UNIX + GIC SPI IRQ wakeup latency on 450/s CreatePlaced/Present RPCs! */
   const uint64_t spin_ticks = (cid == 1U) ? (nvk_vkd_cntfrq() / 400ULL)
                             : (cid == 2U) ? (nvk_vkd_cntfrq() / 2000ULL)
                             : (cid >= 3U && cid <= 4U) ? (nvk_vkd_cntfrq() / 20000ULL) : 0ULL;

   while (!g_stop && !__atomic_load_n(&g_ctrl->host_stop, __ATOMIC_ACQUIRE)) {
      uint64_t t0 = nvk_vkd_cntvct();
      while (__atomic_load_n(&ch->state, __ATOMIC_ACQUIRE) != NV_CHAN_REQ_READY) {
         if (g_stop || __atomic_load_n(&g_ctrl->host_stop, __ATOMIC_ACQUIRE)) return NULL;
         if ((nvk_vkd_cntvct() - t0) < spin_ticks) {
            nvk_vkd_cpu_pause();
         } else {
            __atomic_store_n(&ch->guest_sleeping, 1U, __ATOMIC_SEQ_CST);
            if (__atomic_load_n(&ch->state, __ATOMIC_SEQ_CST) == NV_CHAN_REQ_READY) {
               __atomic_store_n(&ch->guest_sleeping, 0U, __ATOMIC_RELEASE);
               break;
            }
            struct nvbridge_wait_req wr = { .timeout_ms = 20, .seq_in = irq_seq, .chan_id = cid };
            ioctl(g_nb_fd, NVBRIDGE_IOC_WAIT_IRQ, &wr);
            irq_seq = wr.seq_out;
            __atomic_store_n(&ch->guest_sleeping, 0U, __ATOMIC_RELEASE);
            t0 = nvk_vkd_cntvct();
         }
      }
      __atomic_fetch_add(&g_stat_rpcs, 1, __ATOMIC_RELAXED);

      uint8_t *req_buf = ch->use_big ? (g_bridge + NV_BRIDGE_BIG_OFF) : pay_buf;
      uint32_t req_len = ch->req_len;
      uint32_t op = ch->op;
      uint64_t sid = ch->session_id;

      if (op == NV_BRIDGE_OP_SHUTDOWN) {
         g_stop = 1;
         chan_finish(ch, pay_buf, 0, NULL, 0, NV_BRIDGE_FD_NONE);
         break;
      } else if (op == NV_BRIDGE_OP_CLIENT_CLOSE) {
         destroy_session(sid);
         chan_finish(ch, pay_buf, 0, NULL, 0, NV_BRIDGE_FD_NONE);
         continue;
      } else if (op == NV_BRIDGE_OP_CACHE_PUT) {
         handle_cache_put(ch, pay_buf, req_buf, req_len);
         continue;
      } else if (op == NV_BRIDGE_OP_CACHE_GET) {
         handle_cache_get(ch, pay_buf, req_buf, req_len);
         continue;
      } else if (op == NV_BRIDGE_OP_CACHE_CLEAR) {
         handle_cache_clear(ch, pay_buf);
         continue;
      } else if (op == NV_BRIDGE_OP_CUDA_CALL) {
         cuda_vkd_handle_call(sid, ch, pay_buf, g_bridge + NV_BRIDGE_BIG_OFF, req_buf, req_len);
         continue;
      }

      struct vkd_client *c = get_or_create_session(sid);
      if (!c) {
         chan_finish(ch, pay_buf, -ENOMEM, NULL, 0, NV_BRIDGE_FD_NONE);
         continue;
      }

      switch (op) {
      case NVK_VKD_OP_SETUP_DEV_RING:
         handle_setup_ring(c, ch, pay_buf, req_buf, req_len);
         break;
      case NVK_VKD_OP_BRIDGE_QUERY_MEM:
         handle_query_mem(c, ch, pay_buf, req_buf, req_len);
         break;
      case NVK_VKD_OP_VK_CALL:
         handle_vk_call(c, ch, pay_buf, req_buf, req_len);
         break;
      case NVK_VKD_OP_WSI_CREATE_SWAPCHAIN:
         handle_wsi_create(c, ch, pay_buf, req_buf, req_len);
         break;
      case NVK_VKD_OP_WSI_ACQUIRE:
         handle_wsi_acquire(c, ch, pay_buf, req_buf, req_len);
         break;
      case NVK_VKD_OP_WSI_PRESENT:
         handle_wsi_present(c, ch, pay_buf, req_buf, req_len);
         break;
      case NVK_VKD_OP_WSI_DESTROY_SWAPCHAIN:
         handle_wsi_destroy(c, ch, pay_buf, req_buf, req_len);
         break;
      default:
         chan_finish(ch, pay_buf, -ENOSYS, NULL, 0, NV_BRIDGE_FD_NONE);
         break;
      }
   }
   return NULL;
}

int main(void) {
   setvbuf(stdout, NULL, _IONBF, 0);
   setvbuf(stderr, NULL, _IONBF, 0);
   signal(SIGINT, on_sig);
   signal(SIGTERM, on_sig);
   {
      struct sigaction sa;
      memset(&sa, 0, sizeof(sa));
      sa.sa_sigaction = on_crash_sig;
      sa.sa_flags = SA_SIGINFO | SA_RESETHAND;
      sigaction(SIGSEGV, &sa, NULL);
      sigaction(SIGBUS, &sa, NULL);
      sigaction(SIGILL, &sa, NULL);
      sigaction(SIGABRT, &sa, NULL);
      sigaction(SIGFPE, &sa, NULL);
   }

   g_nb_fd = open("/dev/nvbridge", O_RDWR);
   if (g_nb_fd < 0) {
      fprintf(stderr, "[nvidia-vkd] ERROR: open(/dev/nvbridge): %s\n", strerror(errno));
      return 1;
   }
   g_bridge = (uint8_t *)mmap(NULL, (size_t)NV_BRIDGE_TOTAL_SIZE,
                              PROT_READ | PROT_WRITE, MAP_SHARED, g_nb_fd, 0);
   if (g_bridge == MAP_FAILED) {
      fprintf(stderr, "[nvidia-vkd] ERROR: mmap(/dev/nvbridge): %s\n", strerror(errno));
      close(g_nb_fd);
      return 1;
   }
   g_ctrl = (struct nv_bridge_ctrl_hdr *)g_bridge;
   if (g_ctrl->magic != NV_BRIDGE_MAGIC) {
      fprintf(stderr, "[nvidia-vkd] ERROR: bad bridge magic=0x%08x\n", g_ctrl->magic);
      return 1;
   }
   {
      struct nv_hud_gpu_stats *hud = (struct nv_hud_gpu_stats *)(g_bridge + NV_BRIDGE_HUD_OFF);
      __atomic_store_n(&hud->pso_active, 0U, __ATOMIC_RELAXED);
      __atomic_store_n(&hud->pso_queued, 0U, __ATOMIC_RELAXED);
      __atomic_store_n(&hud->pso_compiled_total, 0U, __ATOMIC_RELAXED);
      __atomic_store_n(&hud->pso_last_ms, 0U, __ATOMIC_RELAXED);
      __atomic_store_n(&hud->guest_mono_ms, vkd_mono_ms_nonzero(), __ATOMIC_RELAXED);
      __atomic_store_n(&hud->magic, NV_HUD_MAGIC, __ATOMIC_RELEASE);
   }

   /* Apply optional host-forwarded NV_D3D12_* / VKD3D_* env vars before ICD init */
   {
      const uint8_t *env_blk = g_bridge + NV_BRIDGE_ENV_OFF;
      uint32_t env_magic = 0, env_len = 0;
      memcpy(&env_magic, env_blk, 4);
      memcpy(&env_len, env_blk + 4, 4);
      if (env_magic == NV_BRIDGE_ENV_MAGIC && env_len > 0 && env_len <= (NV_BRIDGE_ENV_SIZE - 8U)) {
         const char *p = (const char *)(env_blk + 8);
         const char *end = p + env_len;
         while (p < end && *p) {
            size_t slen = strnlen(p, (size_t)(end - p));
            if (slen == 0 || (p + slen) >= end) break;
            const char *eq = memchr(p, '=', slen);
            if (eq && eq > p) {
               char key[128];
               size_t klen = (size_t)(eq - p);
               if (klen < sizeof(key)) {
                  memcpy(key, p, klen);
                  key[klen] = '\0';
                  const char *val = eq + 1;
                  setenv(key, val, 1);
                  fprintf(stderr, "[nvidia-vkd] host env %s=%s\n", key, val);
               }
            }
            p += slen + 1;
         }
      }
   }

   /* Check libnvidia-rtcore & libcuda loadability for diagnostics */
   void *rth = dlopen("libnvidia-rtcore.so.620.85.02", RTLD_NOW);
   fprintf(stderr, "[nvidia-vkd] rtcore dlopen: %s\n", rth ? "OK" : dlerror());
   void *cuh = dlopen("libcuda.so.1", RTLD_NOW);
   fprintf(stderr, "[nvidia-vkd] libcuda dlopen: %s\n", cuh ? "OK" : dlerror());
   if (cuh) cuda_vkd_init(cuh);

   /* Load unmodified NVIDIA 620.85.02 ARM64 Linux ICD */
   g_be.vk_lib = dlopen("libGLX_nvidia.so.0", RTLD_NOW | RTLD_GLOBAL);
   if (!g_be.vk_lib) {
      fprintf(stderr, "[nvidia-vkd] ERROR: dlopen(libGLX_nvidia.so.0): %s\n", dlerror());
      return 1;
   }
   PFN_vk_icdNegotiateLoaderICDInterfaceVersion neg =
      (PFN_vk_icdNegotiateLoaderICDInterfaceVersion)dlsym(g_be.vk_lib, "vk_icdNegotiateLoaderICDInterfaceVersion");
   g_be.gipa = (PFN_vkGetInstanceProcAddr)dlsym(g_be.vk_lib, "vk_icdGetInstanceProcAddr");
   if (!neg || !g_be.gipa) {
      fprintf(stderr, "[nvidia-vkd] ERROR: missing ICD entrypoints\n");
      return 1;
   }
   uint32_t ver = 5;
   neg(&ver);
   g_be.create_instance = (PFN_vkCreateInstance)g_be.gipa(NULL, "vkCreateInstance");
   if (!g_be.create_instance) {
      fprintf(stderr, "[nvidia-vkd] ERROR: missing vkCreateInstance\n");
      return 1;
   }

   /* Spawn 16 concurrent RPC channel workers (8 MiB stack for LLVM/OptiX JIT) + NVML telemetry thread */
   pthread_attr_t chan_attr;
   pthread_attr_init(&chan_attr);
   pthread_attr_setstacksize(&chan_attr, 8U * 1024U * 1024U);
   pthread_t threads[NV_BRIDGE_NUM_CHANS];
   for (uint32_t i = 0; i < NV_BRIDGE_NUM_CHANS; i++) {
      pthread_create(&threads[i], &chan_attr, chan_worker_main, (void *)(uintptr_t)i);
   }
   pthread_attr_destroy(&chan_attr);
   pthread_t tel_th, sem_th;
   pthread_create(&tel_th, NULL, telemetry_thread_main, NULL);
   pthread_create(&sem_th, NULL, sem_poller_thread_main, NULL);

   fprintf(stderr, "[nvidia-vkd] READY: NVIDIA 620.85.02 ARM64 ICD (ver=%u) + %u bridge channels + zero-IPC sem_pool + CMA\n",
           ver, (unsigned)NV_BRIDGE_NUM_CHANS);
   __atomic_store_n(&g_ctrl->guest_ready, 1U, __ATOMIC_RELEASE);
   nvbridge_kick_host(2U);

   for (uint32_t i = 0; i < NV_BRIDGE_NUM_CHANS; i++) {
      pthread_join(threads[i], NULL);
   }
   if (g_d3d12_ring_active) {
      for (uint32_t i = 0; i < NVK_VKD_TOTAL_RING_SLOTS; i++) {
         if (g_d3d12_ring_workers[i].started)
            __atomic_store_n(&g_d3d12_ring_workers[i].view.hdr->closed, 1U, __ATOMIC_RELEASE);
      }
      for (uint32_t i = 0; i < NVK_VKD_TOTAL_RING_SLOTS; i++) {
         if (g_d3d12_ring_workers[i].started) {
            pthread_join(g_d3d12_ring_workers[i].thread, NULL);
            g_d3d12_ring_workers[i].started = false;
         }
      }
      g_d3d12_ring_active = false;
      __atomic_store_n(&g_ctrl->ring_active, 0U, __ATOMIC_RELEASE);
   }
   pthread_join(sem_th, NULL);
   pthread_join(tel_th, NULL);

   /* Clean up all sessions before exiting; leave CMA slabs to be freed by
    * nvbridge_remove() AFTER nvidia-vkd exits and rmmod nvidia completes so
    * zero pages remain pinned by nvidia.ko during dma_free_coherent(). */
   for (int i = 0; i < VKD_MAX_SESSIONS; i++) {
      if (g_sessions[i]) destroy_session(g_sessions[i]->session_id);
   }

   munmap(g_bridge, (size_t)NV_BRIDGE_TOTAL_SIZE);
   close(g_nb_fd);
   fprintf(stderr, "[nvidia-vkd] Exited cleanly.\n");
   return 0;
}
