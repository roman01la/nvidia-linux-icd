#ifndef NV_VM_DAEMON_H
#define NV_VM_DAEMON_H

#include <stdbool.h>
#include <stdint.h>

#define NVBRIDGE_SPI 37U /* IRQ 5 + 32 */

int  nv_daemon_init(const char *sock_path, int ram_fd, uint64_t ram_base, uint64_t ram_size);
void nv_daemon_on_guest_kick(uint32_t code);
void nv_daemon_on_irq_ack(void);
void nv_daemon_request_stop(void);
void nv_daemon_shutdown(void);

#endif /* NV_VM_DAEMON_H */
