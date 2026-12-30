#ifndef NV_LINUX_SHIM_H
#define NV_LINUX_SHIM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef enum {
    NV_DEV_NONE = 0,
    NV_DEV_CTL,       /* /dev/nvidiactl */
    NV_DEV_GPU0,      /* /dev/nvidia0 */
    NV_DEV_MODESET,   /* /dev/nvidia-modeset */
    NV_DEV_UVM,       /* /dev/nvidia-uvm */
    NV_DEV_DRI_CARD0, /* /dev/dri/card0 */
    NV_DEV_DRI_REND,  /* /dev/dri/renderD128 */
    NV_DEV_PROC_FILE, /* virtual /proc or /sys text file */
} nv_vdev_kind_t;

/* Pluggable backend callback for Milestone 2 (open-gpu-kernel-modules RM core) */
typedef int (*nv_ioctl_handler_fn)(int vfd, nv_vdev_kind_t kind,
                                   unsigned long req, void *arg);
typedef void *(*nv_mmap_handler_fn)(int vfd, nv_vdev_kind_t kind,
                                    void *addr, size_t len, int prot,
                                    int flags, uint64_t offset);

void nv_linux_shim_init(void);
void nv_linux_shim_set_handlers(nv_ioctl_handler_fn ioctl_fn,
                                nv_mmap_handler_fn mmap_fn);

/* Resolver callback passed to nv_elf_loader_init() */
void *nv_linux_shim_resolve(const char *sym_name, bool *is_data_out);

/* Diagnostics: count of /dev/nvidia* opens & ioctls observed */
typedef struct {
    uint64_t dev_opens;
    uint64_t dev_ioctls;
    uint64_t dev_mmaps;
    uint64_t proc_opens;
} nv_shim_stats_t;

void nv_linux_shim_get_stats(nv_shim_stats_t *out);

#endif /* NV_LINUX_SHIM_H */
