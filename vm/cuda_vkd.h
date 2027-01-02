#ifndef NV_CUDA_VKD_H
#define NV_CUDA_VKD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "nv_bridge_proto.h"

/* Initialize CUDA worker by resolving real NVIDIA libcuda.so.1 inside guest */
bool cuda_vkd_init(void *libcuda_handle);

/* Handle one NV_BRIDGE_OP_CUDA_CALL RPC on any of the 16 concurrent channel threads */
void cuda_vkd_handle_call(uint64_t session_id,
                          struct nv_bridge_chan_hdr *ch,
                          uint8_t *pay_buf,
                          uint8_t *big_buf,
                          const uint8_t *req_buf,
                          uint32_t req_len);

/* Tear down all CUDA resources belonging to a disconnected host session */
void cuda_vkd_destroy_session(uint64_t session_id);

/* Non-blocking poll of a guest CUevent (returns CUresult: 0=CUDA_SUCCESS, 600=NOT_READY) */
int32_t cuda_vkd_poll_event(void *cu_event);

/* Staged >16 MiB blob & CUcontext helpers exported for optix_vkd.c */
bool  cuda_vkd_take_staged_blob(uint64_t blob_id, uint8_t **out_data, size_t *out_size);
void *cuda_vkd_lookup_ctx(uint64_t ctx_id);
bool  cuda_vkd_bind_ctx(uint64_t ctx_id);

/* Helpers exported by nvidia_vkd.c for zero-copy CMA, sem_pool events & Vulkan interop */
bool nv_vkd_cma_suballoc(uint64_t size, uint32_t *out_slab, uint64_t *out_sub_off,
                         uint64_t *out_g_ram_off, void **out_va, uint64_t *out_aligned_sz);
void nv_vkd_cma_free(uint32_t slab_idx, uint64_t sub_off, uint64_t aligned_sz);
void nv_vkd_chan_finish(struct nv_bridge_chan_hdr *ch, uint8_t *pay_buf,
                        int32_t status, const void *resp, uint32_t rlen,
                        uint32_t fd_kind);
int  nv_vkd_export_vk_mem_fd(uint64_t session_id, uint64_t vk_mem, int *out_fd);
int  nv_vkd_export_vk_sem_fd(uint64_t session_id, uint64_t vk_sem, int *out_fd);

/* Shared zero-IPC sem_pool slots for CUevent completion polling */
uint32_t nv_vkd_cu_event_slot_alloc(uint64_t session_id, void *cu_event);
void     nv_vkd_cu_event_slot_arm(uint32_t sid, void *cu_event, uint64_t seq);
void     nv_vkd_cu_event_slot_complete(uint32_t sid, void *cu_event, uint64_t seq, int32_t cu_err);
void     nv_vkd_cu_event_slot_free(void *cu_event);
void     nv_vkd_cu_event_slot_free_session(uint64_t session_id);
void     nv_vkd_cu_events_refresh(void);

#endif /* NV_CUDA_VKD_H */
