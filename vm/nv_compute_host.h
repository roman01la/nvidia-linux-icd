#ifndef NV_COMPUTE_HOST_H
#define NV_COMPUTE_HOST_H

#include <stdbool.h>
#include <stdint.h>

#include "virtio_pci.h"

typedef struct {
    uint16_t host_port;
    uint16_t guest_port;
} nv_port_fwd_t;

int  nv_compute_host_init(virtio_pci_dev_t *con_dev,
                          const char *sock_path,
                          const char *share_guest_path,
                          const nv_port_fwd_t *ports,
                          int num_ports);

/* Callback passed to virtio_console_init() */
void nv_compute_host_on_console_rx(const uint8_t *data, size_t len, void *ctx);

/* Ask guest nvgpu-guestd to stop children, sync, and umount /opt/nvgpu before VM halt */
void nv_compute_host_request_stop(void);

void nv_compute_host_shutdown(void);

#endif /* NV_COMPUTE_HOST_H */
