/*
 * vk_thunk_ring_linux.h — Linux guest consumer side of win-stack/vk-arm64-thunk's
 * lock-free SPSC shared-memory ring buffer (exact binary layout match with
 * macOS vk_thunk_ring.h, replacing os_sync_wait_on_address with ARM64 yield +
 * /dev/nvbridge host doorbell kicks).
 */
#ifndef VK_THUNK_RING_LINUX_H
#define VK_THUNK_RING_LINUX_H 1

#include "vk_thunk_proto.h"

#include <stdalign.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

extern void nvbridge_kick_host(uint32_t code);
extern void nvbridge_wait_ring(uint32_t slot, uint32_t *irq_seq);

struct nvk_vkd_ring_hdr {
   /* Producer-owned cache line (macOS Wine vk_thunk_client.c) */
   alignas(128) uint32_t magic;
   uint32_t data_size;
   uint32_t write_pos;
   uint32_t prod_waiting;

   /* Consumer-owned cache line (Linux guest nvidia-vkd) */
   alignas(128) uint32_t read_pos;
   uint32_t cons_waiting;
   uint32_t closed;
   uint32_t _pad_cons;

   /* Per-VkQueue async submit completion counters (slot 7 consumer -> client) */
   alignas(128) uint64_t q_done[32];
};

_Static_assert(sizeof(struct nvk_vkd_ring_hdr) <= NVK_VKD_RING_HDR_SIZE,
               "ring header fits in 4 KB");

struct nvk_vkd_ring_rec {
   uint32_t opcode;
   uint32_t payload_len;
   uint32_t rec_size;
   uint32_t _pad;
};
_Static_assert(sizeof(struct nvk_vkd_ring_rec) == 16, "ring rec size");

struct nvk_vkd_ring_view {
   struct nvk_vkd_ring_hdr *hdr;
   uint8_t                 *data;
   uint32_t                 mask;
   uint32_t                 slot;
};

static inline struct nvk_vkd_ring_view nvk_vkd_ring_slot_view(uint8_t *slab_base, uint32_t slot) {
   uint8_t *base = slab_base + (size_t)slot * NVK_VKD_RING_SLOT_SIZE;
   struct nvk_vkd_ring_view v = {
      .hdr  = (struct nvk_vkd_ring_hdr *)base,
      .data = base + NVK_VKD_RING_HDR_SIZE,
      .mask = NVK_VKD_RING_DATA_SIZE - 1U,
      .slot = slot,
   };
   return v;
}

static inline void nvk_vkd_ring_init(struct nvk_vkd_ring_view v) {
   memset(v.hdr, 0, sizeof(*v.hdr));
   v.hdr->magic = NVK_VKD_RING_MAGIC;
   v.hdr->data_size = NVK_VKD_RING_DATA_SIZE;
}

static inline void nvk_vkd_cpu_pause(void) {
#if defined(__aarch64__)
   __asm__ volatile("yield" ::: "memory");
#endif
}

static inline uint64_t nvk_vkd_cntvct(void) {
#if defined(__aarch64__)
   uint64_t v;
   __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
   return v;
#else
   return 0;
#endif
}

static inline uint64_t nvk_vkd_cntfrq(void) {
#if defined(__aarch64__)
   uint64_t v;
   __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
   return v ? v : 24000000ULL;
#else
   return 24000000ULL;
#endif
}

static inline const struct nvk_vkd_ring_rec *nvk_vkd_ring_peek(struct nvk_vkd_ring_view v,
                                                               uint32_t *out_rp,
                                                               uint32_t *irq_seq,
                                                               bool *had_work) {
   uint32_t rp = __atomic_load_n(&v.hdr->read_pos, __ATOMIC_RELAXED);
   /* Fast path: check immediately before reading timer */
   uint32_t wp = __atomic_load_n(&v.hdr->write_pos, __ATOMIC_ACQUIRE);
   if (__builtin_expect(wp != rp, 1)) {
      const struct nvk_vkd_ring_rec *rec =
         (const struct nvk_vkd_ring_rec *)(v.data + (rp & v.mask));
      if (rec->opcode != NVK_VKD_REC_WRAP) {
         *out_rp = rp;
         *had_work = true;
         return rec;
      }
   }

   /* Lean 30 us spin on active rings so 16 ring workers never oversubscribe 10 vCPUs! */
   const uint64_t spin_ticks = *had_work ? (nvk_vkd_cntfrq() / 33333ULL) : 0ULL; /* 30 us @ 24 MHz */
   uint64_t t0 = nvk_vkd_cntvct();
   for (;;) {
      wp = __atomic_load_n(&v.hdr->write_pos, __ATOMIC_ACQUIRE);
      if (wp != rp) {
         const struct nvk_vkd_ring_rec *rec =
            (const struct nvk_vkd_ring_rec *)(v.data + (rp & v.mask));
         if (rec->opcode == NVK_VKD_REC_WRAP) {
            uint32_t next_rp = rp + rec->rec_size;
            __atomic_store_n(&v.hdr->read_pos, next_rp, __ATOMIC_RELEASE);
            if (__builtin_expect(__atomic_load_n(&v.hdr->prod_waiting, __ATOMIC_SEQ_CST) != 0, 0)) {
               nvbridge_kick_host(0x100U | v.slot);
            }
            rp = next_rp;
            t0 = nvk_vkd_cntvct();
            continue;
         }
         *out_rp = rp;
         *had_work = true;
         return rec;
      }
      if (__atomic_load_n(&v.hdr->closed, __ATOMIC_ACQUIRE))
         return NULL;
      if (spin_ticks > 0 && (nvk_vkd_cntvct() - t0) < spin_ticks) {
         nvk_vkd_cpu_pause();
      } else {
         __atomic_store_n(&v.hdr->cons_waiting, 1U, __ATOMIC_SEQ_CST);
         if (__atomic_load_n(&v.hdr->write_pos, __ATOMIC_SEQ_CST) != rp ||
             __atomic_load_n(&v.hdr->closed, __ATOMIC_ACQUIRE)) {
            __atomic_store_n(&v.hdr->cons_waiting, 0U, __ATOMIC_RELEASE);
            continue;
         }
         nvbridge_wait_ring(v.slot, irq_seq);
         __atomic_store_n(&v.hdr->cons_waiting, 0U, __ATOMIC_RELEASE);
         t0 = nvk_vkd_cntvct();
      }
   }
}

static inline void nvk_vkd_ring_consume(struct nvk_vkd_ring_view v,
                                        uint32_t rp_before, uint32_t rec_size) {
   uint32_t new_rp = rp_before + rec_size;
   __atomic_store_n(&v.hdr->read_pos, new_rp, __ATOMIC_RELEASE);
   /* Called once per batch (up to 64 records): if any host producer is sleeping
    * on read_pos (prod_waiting > 0), wake ALL waiters immediately even if other
    * producers appended newer records (fixes 1.0 ms lost-wakeup stalls!). */
   if (__builtin_expect(__atomic_load_n(&v.hdr->prod_waiting, __ATOMIC_SEQ_CST) != 0, 0)) {
      nvbridge_kick_host(0x100U | v.slot);
   }
}

#endif /* VK_THUNK_RING_LINUX_H */
