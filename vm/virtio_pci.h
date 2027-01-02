#ifndef NV_VM_VIRTIO_PCI_H
#define NV_VM_VIRTIO_PCI_H

#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Modern Virtio 1.0 PCI Vendor/Device IDs */
#define VIRTIO_PCI_VENDOR_ID       0x1AF4U
#define VIRTIO_PCI_DEV_BLK         0x1042U /* 0x1040 + 2 (block) */
#define VIRTIO_PCI_DEV_CONSOLE     0x1043U /* 0x1040 + 3 (console) */
#define VIRTIO_PCI_DEV_FS          0x105AU /* 0x1040 + 26 (virtio-fs) */

#define VIRTIO_F_VERSION_1         (1ULL << 32)
#define VIRTIO_F_RING_INDIRECT_DESC (1ULL << 28)

/* Split virtqueue descriptor flags */
#define VRING_DESC_F_NEXT          1U
#define VRING_DESC_F_WRITE         2U
#define VRING_DESC_F_INDIRECT      4U

#define VIRTIO_PCI_BAR0_SIZE       0x4000U
#define VIRTIO_MAX_QUEUES          4U
#define VIRTIO_MAX_IOV             128U

typedef struct {
    void    *base;
    uint32_t len;
    bool     writable;
} virtio_iov_t;

typedef struct {
    uint16_t max_size;
    uint16_t size;
    uint16_t enable;
    uint16_t msix_vector;
    uint64_t desc_gpa;
    uint64_t avail_gpa;
    uint64_t used_gpa;
    uint16_t last_avail_idx;
    uint16_t used_idx;
    pthread_mutex_t lock;
} virtio_queue_t;

typedef struct virtio_pci_dev virtio_pci_dev_t;

typedef struct {
    void (*on_notify)(virtio_pci_dev_t *dev, uint16_t qidx);
    void (*on_reset)(virtio_pci_dev_t *dev);
    uint64_t (*cfg_read)(virtio_pci_dev_t *dev, uint32_t off, uint32_t size);
    void (*cfg_write)(virtio_pci_dev_t *dev, uint32_t off, uint32_t size, uint64_t val);
} virtio_pci_ops_t;

struct virtio_pci_dev {
    bool             active;
    const char      *name;
    uint8_t          pci_dev;       /* PCI bus 0 device number (2=blk, 3=fs, 4=console) */
    uint16_t         device_id;     /* 0x1042, 0x105A, 0x1043 */
    uint16_t         subsys_id;     /* 2, 26, 3 */
    uint32_t         class_rev;     /* (class << 16) | (subclass << 8) | rev=1 */
    uint32_t         spi_intid;     /* GIC INTID (32 + SPI) */

    uint64_t         device_features;
    uint64_t         driver_features;
    uint32_t         dev_feat_sel;
    uint32_t         drv_feat_sel;

    uint16_t         pci_cmd;
    uint8_t          int_line;
    uint64_t         bar0_gpa;
    bool             bar0_sizing;

    uint8_t          device_status;
    uint8_t          config_gen;
    uint16_t         config_msix_vec;
    uint16_t         queue_sel;
    uint16_t         num_queues;
    virtio_queue_t   queues[VIRTIO_MAX_QUEUES];

    uint8_t          isr_status;
    pthread_mutex_t  isr_lock;
    pthread_mutex_t  cfg_lock;

    const virtio_pci_ops_t *ops;
    void            *priv;
};

/* Exported by nv_vm.c: translate guest physical address (low DART or high ZONE_NORMAL) to host pointer */
void *nv_vm_gpa_to_host(uint64_t gpa, size_t len);
/* Exported by nv_vm.c: assert/deassert GIC SPI */
void nv_vm_set_spi(uint32_t intid, bool level);

/* Initialize a Virtio-PCI 1.0 device */
void virtio_pci_init(virtio_pci_dev_t *dev,
                     const char *name,
                     uint8_t pci_dev,
                     uint16_t device_id,
                     uint16_t subsys_id,
                     uint32_t class_code,
                     uint64_t bar0_gpa,
                     uint32_t spi_intid,
                     uint64_t features,
                     uint16_t num_queues,
                     uint16_t queue_size,
                     const virtio_pci_ops_t *ops,
                     void *priv);

/* Reset virtqueues & ISR (called on status=0 write) */
void virtio_pci_reset(virtio_pci_dev_t *dev);

/* PCI ECAM config space access (bus 0, dev == dev->pci_dev, fn == 0) */
uint64_t virtio_pci_ecam_read(virtio_pci_dev_t *dev, uint32_t reg, uint32_t size);
void     virtio_pci_ecam_write(virtio_pci_dev_t *dev, uint32_t reg, uint32_t size, uint64_t val);

/* BAR0 MMIO access: returns true if ipa fell inside this device's BAR0 */
bool virtio_pci_mmio_access(virtio_pci_dev_t *dev, uint64_t ipa, uint32_t size,
                            bool is_write, uint64_t *val);

/* Pop next descriptor chain from virtqueue qidx.
 * Returns true if a chain was popped; populates *out_head, out_iov[0..*out_niov-1],
 * *out_nread (readable descriptors count), *out_nwrite (writable descriptors count). */
bool virtio_vq_pop(virtio_pci_dev_t *dev, uint16_t qidx,
                   uint16_t *out_head,
                   virtio_iov_t *out_iov, uint32_t max_iov,
                   uint32_t *out_niov,
                   uint32_t *out_nread, uint32_t *out_nwrite);

/* Push completed descriptor chain to used ring and raise INTx if needed */
void virtio_vq_push(virtio_pci_dev_t *dev, uint16_t qidx, uint16_t head, uint32_t bytes_written);
/* Batched push without IRQ; call virtio_vq_flush_irq() once after batch */
bool virtio_vq_push_noirq(virtio_pci_dev_t *dev, uint16_t qidx, uint16_t head, uint32_t bytes_written);
void virtio_vq_flush_irq(virtio_pci_dev_t *dev);

/* Helper: copy from readable iovs / to writable iovs */
size_t virtio_iov_read(const virtio_iov_t *iov, uint32_t niov, size_t off, void *dst, size_t len);
size_t virtio_iov_write(const virtio_iov_t *iov, uint32_t niov, size_t off, const void *src, size_t len);

/* Concrete Virtio device lifecycles */
int  virtio_blk_init(virtio_pci_dev_t *dev, const char *img_path, uint8_t pci_dev,
                     uint64_t bar0_gpa, uint32_t spi_intid);
void virtio_blk_shutdown(virtio_pci_dev_t *dev);

int  virtio_fs_init(virtio_pci_dev_t *dev, const char *tag, const char *host_dir,
                    uint8_t pci_dev, uint64_t bar0_gpa, uint32_t spi_intid);
void virtio_fs_shutdown(virtio_pci_dev_t *dev);

typedef void (*virtio_con_rx_cb_t)(const uint8_t *data, size_t len, void *ctx);
int  virtio_console_init(virtio_pci_dev_t *dev, uint8_t pci_dev, uint64_t bar0_gpa,
                         uint32_t spi_intid, virtio_con_rx_cb_t rx_cb, void *rx_ctx);
/* Queue host->guest bytes (thread-safe, blocks briefly if guest RX queue is full) */
int  virtio_console_send(virtio_pci_dev_t *dev, const uint8_t *data, size_t len);
bool virtio_console_is_ready(virtio_pci_dev_t *dev);
void virtio_console_shutdown(virtio_pci_dev_t *dev);

#endif /* NV_VM_VIRTIO_PCI_H */
