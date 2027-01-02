/*
 * video_vkd.h — Guest ARM64 Linux Hardware NVENC & NVDEC/CUVID session engine
 * inside nvidia-vkd (driving unmodified 620.85.02 libnvidia-encode.so.1 and
 * libnvcuvid.so.1 on Blackwell GB20x hardware).
 */
#ifndef VIDEO_VKD_H
#define VIDEO_VKD_H

#include <stddef.h>
#include <stdint.h>
#include "nv_bridge_proto.h"

/* Lookup a zero-copy CMA host allocation mapped into guest VA space for session_id. */
void *cuda_vkd_lookup_cma_va(uint64_t session_id, uint64_t host_id, uint64_t min_end_offset);

/* Dispatch NV_CUDA_OP_VIDEO_* RPCs. */
void video_vkd_dispatch(uint64_t session_id,
                        struct nv_bridge_chan_hdr *ch,
                        uint8_t *pay_buf,
                        uint8_t *big_buf,
                        const uint8_t *req_buf,
                        uint32_t req_len);

/* Destroy all active NVENC and NVDEC sessions owned by session_id on client disconnect. */
void video_vkd_destroy_session(uint64_t session_id);

#endif /* VIDEO_VKD_H */
