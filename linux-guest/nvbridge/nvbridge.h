/* Shared UAPI header between Linux guest nvbridge.ko, guest nvidia-vkd, and host nv_vm.c */
#ifndef NVBRIDGE_H
#define NVBRIDGE_H

#include <linux/ioctl.h>
#include <linux/types.h>

#define NVBRIDGE_BRIDGE_GPA    0x400000000ULL
#define NVBRIDGE_BRIDGE_SIZE   (128ULL << 20) /* 128 MiB: RPC + 64.25 MiB SPSC rings + cache */
#define NVBRIDGE_MAX_SLABS     48U            /* Up to 48 CMA slabs (e.g. 32 MiB each) */
#define NVBRIDGE_MAX_CHANS     32U            /* 0..15 RPC channels + 16..31 SPSC ring slots */

/* mmap pgoff layout on /dev/nvbridge:
 *   offset 0                              -> BRIDGE_GPA (128 MiB, MT_NORMAL)
 *   offset (slab_id + 1) * 0x10000000ULL  -> CMA slab #slab_id (vm_insert_page, GUP-capable!)
 */
#define NVBRIDGE_SLAB_MMAP_STRIDE 0x20000000ULL /* 512 MiB stride per slab */

struct nvbridge_slab_req {
    __u64 size;       /* in: requested bytes (multiple of 4 KB, up to 512 MiB) */
    __u32 slab_id;    /* out (alloc) / in (free) */
    __u32 _pad;
    __u64 phys_addr;  /* out: guest physical address inside g_ram (0x80000000+...) */
    __u64 mmap_off;   /* out: offset to pass to mmap(/dev/nvbridge) */
};

struct nvbridge_wait_req {
    __u32 timeout_ms; /* in: max wait in ms (0 = default 50ms) */
    __u32 seq_in;     /* in: last observed doorbell sequence */
    __u32 seq_out;    /* out: current doorbell sequence */
    __u32 chan_id;    /* in: 0..31 for per-channel/ring wait, >=32 for global wait */
};

#define NVBRIDGE_IOC_MAGIC       'N'
#define NVBRIDGE_IOC_ALLOC_SLAB  _IOWR(NVBRIDGE_IOC_MAGIC, 1, struct nvbridge_slab_req)
#define NVBRIDGE_IOC_FREE_SLAB   _IOW(NVBRIDGE_IOC_MAGIC,  2, struct nvbridge_slab_req)
#define NVBRIDGE_IOC_WAIT_IRQ    _IOWR(NVBRIDGE_IOC_MAGIC, 3, struct nvbridge_wait_req)
#define NVBRIDGE_IOC_KICK_HOST   _IOW(NVBRIDGE_IOC_MAGIC,  4, __u32)

#endif /* NVBRIDGE_H */
