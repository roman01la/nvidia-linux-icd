/* d3d12_vkd.h — Interface between nvidia_vkd.c and native ARM64 vkd3d-proton server (d3d12_vkd.c) */
#ifndef D3D12_VKD_H
#define D3D12_VKD_H

#include <stdbool.h>
#include <stdint.h>
#include <vulkan/vulkan.h>

/* Helpers exported by nvidia_vkd.c for d3d12_vkd.c */
bool nv_vkd_cma_alloc(uint64_t req_size, uint32_t *out_slab, uint64_t *out_sub_off,
                      uint64_t *out_g_ram_off, void **out_host_ptr, uint64_t *out_aligned_sz);
void nv_vkd_cma_free(uint32_t slab_idx, uint64_t sub_off, uint64_t size);
bool nv_vkd_cma_ptr_to_gram_off(const void *ptr, uint64_t *out_g_ram_off);
bool nv_vkd_gpa_to_gram_off(uint64_t gpa, uint64_t *out_g_ram_off);

uint32_t nv_vkd_fence_slot_alloc(void *d3d12_fence, uint64_t init_val);
void     nv_vkd_fence_slot_free(void *d3d12_fence);
void     nv_vkd_fence_slot_update(void *d3d12_fence, uint64_t val);
PFN_vkGetInstanceProcAddr nv_vkd_get_real_gipa(void);
const uint32_t *nv_vkd_wsi_pack422_spv(size_t *out_bytes);
const uint32_t *nv_vkd_wsi_pack4x4_spv(size_t *out_bytes);
void     nv_vkd_perf_sc_open(uint32_t width, uint32_t height);
void     nv_vkd_perf_sc_present(uint32_t width, uint32_t height);
void     nv_vkd_perf_sc_close(uint32_t width, uint32_t height);
void     nv_vkd_pso_queue_add(int32_t delta);
void     nv_vkd_pso_compile_begin(uint32_t count);
void     nv_vkd_pso_compile_end(uint32_t count);

/* Entrypoints implemented by d3d12_vkd.c */
uint64_t d3d12_vkd_fence_get_completed(void *d3d12_fence);
void     d3d12_vkd_dispatch_ring(uint32_t op, uint8_t *pay, uint32_t plen);
uint32_t d3d12_vkd_slot15_drain_window(uint8_t *ring_data, uint32_t ring_mask,
                                       uint32_t rp, uint32_t wp,
                                       const volatile uint32_t *wp_ptr,
                                       uint64_t *out_recs, bool *out_hit_ring_barrier);
void     d3d12_vkd_cl_pool_join_all(void);
uint64_t d3d12_vkd_cl_workers_busy_ticks(void);
int      d3d12_vkd_dispatch_rpc(uint64_t session_id, uint32_t op,
                                uint8_t *body, uint32_t blen,
                                uint8_t **out_resp, uint32_t *out_rlen,
                                int64_t *out_hr);
void     d3d12_vkd_destroy_session(uint64_t session_id);
void     d3d12_vkd_flush_pending_queues(void);
void     d3d12_vkd_note_multiring(void);
void     d3d12_vkd_log_prof_5s(void);

extern __thread uint32_t g_tls_last_d3d_op;
extern __thread uint32_t g_tls_last_d3d_len;
extern __thread uint32_t g_tls_last_d3d_ring;

#endif /* D3D12_VKD_H */
