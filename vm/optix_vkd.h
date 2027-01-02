/*
 * optix_vkd.h — Guest ARM64 Linux OptiX 8.0 (ABI 87, 48-slot) RPC execution
 * engine inside nvidia-vkd, driving unmodified 620.85.02 libnvoptix.so.1 +
 * libnvidia-rtcore.so.620.85.02 + /usr/share/nvidia/nvoptix.bin on Blackwell RT
 * and Tensor Cores.
 */
#ifndef NV_OPTIX_VKD_H
#define NV_OPTIX_VKD_H

#include <stdint.h>
#include "nv_bridge_proto.h"

/* Dispatch one NV_CUDA_OP_OPTIX_CALL RPC on any of the 16 concurrent channels */
void optix_vkd_handle_call(uint64_t session_id,
                           struct nv_bridge_chan_hdr *ch,
                           uint8_t *pay_buf,
                           uint8_t *big_buf,
                           const uint8_t *req_buf,
                           uint32_t req_len);

/* Tear down all OptiX resources belonging to a disconnected host session */
void optix_vkd_destroy_session(uint64_t session_id);

#endif /* NV_OPTIX_VKD_H */
