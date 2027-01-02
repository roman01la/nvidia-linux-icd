#ifndef NV_CUDA_VKD_H
#define NV_CUDA_VKD_H

#include <stdbool.h>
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

/* Helpers exported by nvidia_vkd.c for zero-copy CMA & Vulkan interop */
bool nv_vkd_cma_suballoc(uint64_t size, uint32_t *out_slab, uint64_t *out_sub_off,
                         uint64_t *out_g_ram_off, void **out_va, uint64_t *out_aligned_sz);
void nv_vkd_cma_free(uint32_t slab_idx, uint64_t sub_off, uint64_t aligned_sz);
void nv_vkd_chan_finish(struct nv_bridge_chan_hdr *ch, uint8_t *pay_buf,
                        int32_t status, const void *resp, uint32_t rlen,
                        uint32_t fd_kind);
int  nv_vkd_export_vk_mem_fd(uint64_t session_id, uint64_t vk_mem, int *out_fd);
int  nv_vkd_export_vk_sem_fd(uint64_t session_id, uint64_t vk_sem, int *out_fd);

#endif /* NV_CUDA_VKD_H */
