/*
 * virtio_pci.c — Modern Virtio 1.0 PCI Transport (ECAM capabilities, BAR0 MMIO,
 * split virtqueues with direct & indirect descriptors, level-triggered GIC SPI).
 */
#include "virtio_pci.h"

#include <stdio.h>
#include <string.h>

/* BAR0 sub-region layout (16 KiB total) */
#define BAR0_COMMON_OFF   0x0000U
#define BAR0_COMMON_LEN   0x0100U
#define BAR0_NOTIFY_OFF   0x1000U
#define BAR0_NOTIFY_LEN   0x1000U
#define BAR0_ISR_OFF      0x2000U
#define BAR0_ISR_LEN      0x0100U
#define BAR0_DEVICE_OFF   0x3000U
#define BAR0_DEVICE_LEN   0x0100U
#define NOTIFY_MULT       4U

/* Virtio 1.0 split ring structures in guest RAM (little-endian, naturally aligned) */
struct vring_desc {
    uint64_t addr;
    uint32_t len;
    uint16_t flags;
    uint16_t next;
};

struct vring_avail {
    uint16_t flags;
    uint16_t idx;
    uint16_t ring[];
};

struct vring_used_elem {
    uint32_t id;
    uint32_t len;
};

struct vring_used {
    uint16_t flags;
    uint16_t idx;
    struct vring_used_elem ring[];
};

static void virtio_raise_irq(virtio_pci_dev_t *dev, uint8_t bits) {
    pthread_mutex_lock(&dev->isr_lock);
    dev->isr_status |= bits;
    if ((dev->pci_cmd & 0x0400U) == 0) { /* Interrupt Disable bit clear */
        nv_vm_set_spi(dev->spi_intid, true);
    }
    pthread_mutex_unlock(&dev->isr_lock);
}

static uint8_t virtio_read_clear_isr(virtio_pci_dev_t *dev) {
    pthread_mutex_lock(&dev->isr_lock);
    uint8_t v = dev->isr_status;
    dev->isr_status = 0;
    nv_vm_set_spi(dev->spi_intid, false);
    pthread_mutex_unlock(&dev->isr_lock);
    return v;
}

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
                     void *priv) {
    memset(dev, 0, sizeof(*dev));
    dev->active = true;
    dev->name = name;
    dev->pci_dev = pci_dev;
    dev->device_id = device_id;
    dev->subsys_id = subsys_id;
    dev->class_rev = (class_code << 8) | 0x01U; /* rev 1 = Virtio 1.0 modern */
    dev->bar0_gpa = bar0_gpa;
    dev->spi_intid = spi_intid;
    dev->device_features = features | VIRTIO_F_VERSION_1;
    dev->pci_cmd = 0x0006U; /* Memory Space + Bus Master */
    dev->config_msix_vec = 0xFFFFU;
    dev->num_queues = (num_queues <= VIRTIO_MAX_QUEUES) ? num_queues : VIRTIO_MAX_QUEUES;
    dev->ops = ops;
    dev->priv = priv;

    pthread_mutex_init(&dev->isr_lock, NULL);
    pthread_mutex_init(&dev->cfg_lock, NULL);

    for (uint16_t i = 0; i < dev->num_queues; i++) {
        dev->queues[i].max_size = queue_size;
        dev->queues[i].size = queue_size;
        dev->queues[i].msix_vector = 0xFFFFU;
        pthread_mutex_init(&dev->queues[i].lock, NULL);
    }
}

void virtio_pci_reset(virtio_pci_dev_t *dev) {
    dev->device_status = 0;
    dev->driver_features = 0;
    dev->dev_feat_sel = 0;
    dev->drv_feat_sel = 0;
    dev->queue_sel = 0;
    for (uint16_t i = 0; i < dev->num_queues; i++) {
        virtio_queue_t *vq = &dev->queues[i];
        pthread_mutex_lock(&vq->lock);
        vq->size = vq->max_size;
        vq->enable = 0;
        vq->desc_gpa = 0;
        vq->avail_gpa = 0;
        vq->used_gpa = 0;
        vq->last_avail_idx = 0;
        vq->used_idx = 0;
        pthread_mutex_unlock(&vq->lock);
    }
    virtio_read_clear_isr(dev);
    if (dev->ops && dev->ops->on_reset) {
        dev->ops->on_reset(dev);
    }
}

/* Build 32-bit word from PCI configuration space (0x00..0xFF) */
static uint32_t virtio_ecam_read32_locked(virtio_pci_dev_t *dev, uint32_t off) {
    off &= ~3U;
    switch (off) {
    case 0x00: return ((uint32_t)dev->device_id << 16) | VIRTIO_PCI_VENDOR_ID;
    case 0x04: return (0x0010U << 16) | dev->pci_cmd; /* Status: Capabilities List */
    case 0x08: return dev->class_rev;
    case 0x0C: return 0x00000000U; /* Type 0 single-function header */
    case 0x10:
        if (dev->bar0_sizing) return (uint32_t)(~(VIRTIO_PCI_BAR0_SIZE - 1U));
        return (uint32_t)(dev->bar0_gpa & 0xFFFFFFF0U);
    case 0x14: case 0x18: case 0x1C: case 0x20: case 0x24:
    case 0x28: case 0x30:
        return 0;
    case 0x2C: return ((uint32_t)dev->subsys_id << 16) | VIRTIO_PCI_VENDOR_ID;
    case 0x34: return 0x00000040U; /* Capabilities pointer */
    case 0x3C: return 0x00000100U | dev->int_line; /* Interrupt Pin = INTA# */

    /* Cap 1 @ 0x40: VIRTIO_PCI_CAP_COMMON_CFG (next=0x50, len=16, type=1) */
    case 0x40: return 0x01105009U;
    case 0x44: return 0x00000000U; /* bar=0 */
    case 0x48: return BAR0_COMMON_OFF;
    case 0x4C: return BAR0_COMMON_LEN;

    /* Cap 2 @ 0x50: VIRTIO_PCI_CAP_NOTIFY_CFG (next=0x64, len=20, type=2) */
    case 0x50: return 0x02146409U;
    case 0x54: return 0x00000000U; /* bar=0 */
    case 0x58: return BAR0_NOTIFY_OFF;
    case 0x5C: return BAR0_NOTIFY_LEN;
    case 0x60: return NOTIFY_MULT;

    /* Cap 3 @ 0x64: VIRTIO_PCI_CAP_ISR_CFG (next=0x74, len=16, type=3) */
    case 0x64: return 0x03107409U;
    case 0x68: return 0x00000000U; /* bar=0 */
    case 0x6C: return BAR0_ISR_OFF;
    case 0x70: return BAR0_ISR_LEN;

    /* Cap 4 @ 0x74: VIRTIO_PCI_CAP_DEVICE_CFG (next=0x00, len=16, type=4) */
    case 0x74: return 0x04100009U;
    case 0x78: return 0x00000000U; /* bar=0 */
    case 0x7C: return BAR0_DEVICE_OFF;
    case 0x80: return BAR0_DEVICE_LEN;

    default:   return 0;
    }
}

uint64_t virtio_pci_ecam_read(virtio_pci_dev_t *dev, uint32_t reg, uint32_t size) {
    pthread_mutex_lock(&dev->cfg_lock);
    uint32_t v32 = virtio_ecam_read32_locked(dev, reg & ~3U);
    pthread_mutex_unlock(&dev->cfg_lock);
    uint32_t shift = (reg & 3U) * 8U;
    uint32_t v = v32 >> shift;
    if (size == 1) return v & 0xFFU;
    if (size == 2) return v & 0xFFFFU;
    return v;
}

void virtio_pci_ecam_write(virtio_pci_dev_t *dev, uint32_t reg, uint32_t size, uint64_t val) {
    uint32_t off = reg & ~3U;
    uint32_t shift = (reg & 3U) * 8U;
    uint32_t mask = (size == 1) ? (0xFFU << shift)
                  : ((size == 2) ? (0xFFFFU << shift) : 0xFFFFFFFFU);
    pthread_mutex_lock(&dev->cfg_lock);
    uint32_t cur = virtio_ecam_read32_locked(dev, off);
    uint32_t merged = (cur & ~mask) | (((uint32_t)val << shift) & mask);
    switch (off) {
    case 0x04:
        dev->pci_cmd = (uint16_t)(merged & 0xFFFFU);
        break;
    case 0x10:
        if (val == 0xFFFFFFFFU && size == 4) {
            dev->bar0_sizing = true;
        } else {
            dev->bar0_sizing = false;
            dev->bar0_gpa = merged & ~(VIRTIO_PCI_BAR0_SIZE - 1U);
        }
        break;
    case 0x3C:
        dev->int_line = (uint8_t)(merged & 0xFFU);
        break;
    default:
        break;
    }
    pthread_mutex_unlock(&dev->cfg_lock);
}

static uint64_t common_cfg_read(virtio_pci_dev_t *dev, uint32_t off, uint32_t size) {
    (void)size;
    pthread_mutex_lock(&dev->cfg_lock);
    uint64_t v = 0;
    virtio_queue_t *vq = (dev->queue_sel < dev->num_queues) ? &dev->queues[dev->queue_sel] : NULL;
    switch (off) {
    case 0x00: v = dev->dev_feat_sel; break;
    case 0x04:
        if (dev->dev_feat_sel == 0) v = (uint32_t)(dev->device_features & 0xFFFFFFFFU);
        else if (dev->dev_feat_sel == 1) v = (uint32_t)(dev->device_features >> 32);
        else v = 0;
        break;
    case 0x08: v = dev->drv_feat_sel; break;
    case 0x0C:
        if (dev->drv_feat_sel == 0) v = (uint32_t)(dev->driver_features & 0xFFFFFFFFU);
        else if (dev->drv_feat_sel == 1) v = (uint32_t)(dev->driver_features >> 32);
        else v = 0;
        break;
    case 0x10: v = dev->config_msix_vec; break;
    case 0x12: v = dev->num_queues; break;
    case 0x14: v = dev->device_status; break;
    case 0x15: v = dev->config_gen; break;
    case 0x16: v = dev->queue_sel; break;
    case 0x18: v = vq ? vq->size : 0; break;
    case 0x1A: v = vq ? vq->msix_vector : 0xFFFFU; break;
    case 0x1C: v = vq ? vq->enable : 0; break;
    case 0x1E: v = vq ? dev->queue_sel : 0; break;
    case 0x20: v = vq ? (size == 8 ? vq->desc_gpa : (uint32_t)vq->desc_gpa) : 0; break;
    case 0x24: v = vq ? (uint32_t)(vq->desc_gpa >> 32) : 0; break;
    case 0x28: v = vq ? (size == 8 ? vq->avail_gpa : (uint32_t)vq->avail_gpa) : 0; break;
    case 0x2C: v = vq ? (uint32_t)(vq->avail_gpa >> 32) : 0; break;
    case 0x30: v = vq ? (size == 8 ? vq->used_gpa : (uint32_t)vq->used_gpa) : 0; break;
    case 0x34: v = vq ? (uint32_t)(vq->used_gpa >> 32) : 0; break;
    default:   v = 0; break;
    }
    pthread_mutex_unlock(&dev->cfg_lock);
    return v;
}

static void common_cfg_write(virtio_pci_dev_t *dev, uint32_t off, uint32_t size, uint64_t val) {
    bool do_reset = false;
    pthread_mutex_lock(&dev->cfg_lock);
    virtio_queue_t *vq = (dev->queue_sel < dev->num_queues) ? &dev->queues[dev->queue_sel] : NULL;
    switch (off) {
    case 0x00: dev->dev_feat_sel = (uint32_t)val; break;
    case 0x08: dev->drv_feat_sel = (uint32_t)val; break;
    case 0x0C:
        if (dev->drv_feat_sel == 0) {
            dev->driver_features = (dev->driver_features & 0xFFFFFFFF00000000ULL) | (val & 0xFFFFFFFFULL);
        } else if (dev->drv_feat_sel == 1) {
            dev->driver_features = (dev->driver_features & 0x00000000FFFFFFFFULL) | (val << 32);
        }
        break;
    case 0x10: dev->config_msix_vec = (uint16_t)val; break;
    case 0x14:
        if ((uint8_t)val == 0) {
            do_reset = true;
        } else {
            dev->device_status = (uint8_t)val;
        }
        break;
    case 0x16: dev->queue_sel = (uint16_t)val; break;
    case 0x18:
        if (vq) {
            uint16_t sz = (uint16_t)val;
            if (sz > 0 && sz <= vq->max_size) vq->size = sz;
        }
        break;
    case 0x1A: if (vq) vq->msix_vector = (uint16_t)val; break;
    case 0x1C:
        if (vq) {
            pthread_mutex_lock(&vq->lock);
            vq->enable = (uint16_t)(val ? 1 : 0);
            if (!vq->enable) {
                vq->last_avail_idx = 0;
                vq->used_idx = 0;
            }
            pthread_mutex_unlock(&vq->lock);
        }
        break;
    case 0x20:
        if (vq) {
            if (size == 8) vq->desc_gpa = val;
            else vq->desc_gpa = (vq->desc_gpa & 0xFFFFFFFF00000000ULL) | (val & 0xFFFFFFFFULL);
        }
        break;
    case 0x24:
        if (vq) vq->desc_gpa = (vq->desc_gpa & 0xFFFFFFFFULL) | (val << 32);
        break;
    case 0x28:
        if (vq) {
            if (size == 8) vq->avail_gpa = val;
            else vq->avail_gpa = (vq->avail_gpa & 0xFFFFFFFF00000000ULL) | (val & 0xFFFFFFFFULL);
        }
        break;
    case 0x2C:
        if (vq) vq->avail_gpa = (vq->avail_gpa & 0xFFFFFFFFULL) | (val << 32);
        break;
    case 0x30:
        if (vq) {
            if (size == 8) vq->used_gpa = val;
            else vq->used_gpa = (vq->used_gpa & 0xFFFFFFFF00000000ULL) | (val & 0xFFFFFFFFULL);
        }
        break;
    case 0x34:
        if (vq) vq->used_gpa = (vq->used_gpa & 0xFFFFFFFFULL) | (val << 32);
        break;
    default:
        break;
    }
    pthread_mutex_unlock(&dev->cfg_lock);
    if (do_reset) {
        virtio_pci_reset(dev);
    }
}

bool virtio_pci_mmio_access(virtio_pci_dev_t *dev, uint64_t ipa, uint32_t size,
                            bool is_write, uint64_t *val) {
    if (!dev->active || dev->bar0_sizing) return false;
    if (ipa < dev->bar0_gpa || ipa + size > dev->bar0_gpa + VIRTIO_PCI_BAR0_SIZE)
        return false;

    uint32_t off = (uint32_t)(ipa - dev->bar0_gpa);
    if (off < BAR0_COMMON_OFF + BAR0_COMMON_LEN) {
        if (is_write) common_cfg_write(dev, off - BAR0_COMMON_OFF, size, *val);
        else          *val = common_cfg_read(dev, off - BAR0_COMMON_OFF, size);
        return true;
    }
    if (off >= BAR0_NOTIFY_OFF && off < BAR0_NOTIFY_OFF + BAR0_NOTIFY_LEN) {
        if (is_write) {
            uint16_t qidx = (uint16_t)((off - BAR0_NOTIFY_OFF) / NOTIFY_MULT);
            if (qidx < dev->num_queues && dev->ops && dev->ops->on_notify) {
                dev->ops->on_notify(dev, qidx);
            }
        } else {
            *val = 0;
        }
        return true;
    }
    if (off >= BAR0_ISR_OFF && off < BAR0_ISR_OFF + BAR0_ISR_LEN) {
        if (!is_write) *val = virtio_read_clear_isr(dev);
        return true;
    }
    if (off >= BAR0_DEVICE_OFF && off < BAR0_DEVICE_OFF + BAR0_DEVICE_LEN) {
        uint32_t doff = off - BAR0_DEVICE_OFF;
        if (is_write) {
            if (dev->ops && dev->ops->cfg_write) dev->ops->cfg_write(dev, doff, size, *val);
        } else {
            if (dev->ops && dev->ops->cfg_read) *val = dev->ops->cfg_read(dev, doff, size);
            else *val = 0;
        }
        return true;
    }
    if (!is_write) *val = 0;
    return true;
}

bool virtio_vq_pop(virtio_pci_dev_t *dev, uint16_t qidx,
                   uint16_t *out_head,
                   virtio_iov_t *out_iov, uint32_t max_iov,
                   uint32_t *out_niov,
                   uint32_t *out_nread, uint32_t *out_nwrite) {
    if (qidx >= dev->num_queues) return false;
    virtio_queue_t *vq = &dev->queues[qidx];

    pthread_mutex_lock(&vq->lock);
    if (!vq->enable || vq->size == 0 || !vq->desc_gpa || !vq->avail_gpa || !vq->used_gpa) {
        pthread_mutex_unlock(&vq->lock);
        return false;
    }

    struct vring_avail *avail = (struct vring_avail *)nv_vm_gpa_to_host(
        vq->avail_gpa, sizeof(struct vring_avail) + (size_t)vq->size * sizeof(uint16_t));
    struct vring_desc *desc_tbl = (struct vring_desc *)nv_vm_gpa_to_host(
        vq->desc_gpa, (size_t)vq->size * sizeof(struct vring_desc));
    if (!avail || !desc_tbl) {
        pthread_mutex_unlock(&vq->lock);
        return false;
    }

    uint16_t avail_idx = __atomic_load_n(&avail->idx, __ATOMIC_ACQUIRE);
    if (avail_idx == vq->last_avail_idx) {
        pthread_mutex_unlock(&vq->lock);
        return false;
    }

    uint16_t head = avail->ring[vq->last_avail_idx % vq->size];
    vq->last_avail_idx++;
    uint16_t qsize = vq->size;
    pthread_mutex_unlock(&vq->lock);

    if (head >= qsize) return false;

    uint32_t niov = 0, nread = 0, nwrite = 0;
    const struct vring_desc *cur_tbl = desc_tbl;
    uint32_t cur_max = qsize;
    uint32_t idx = head;
    uint32_t steps = 0;

    for (;;) {
        if (idx >= cur_max || ++steps > VIRTIO_MAX_IOV + 4U) {
            fprintf(stderr, "[virtio:%s] malformed desc chain (idx=%u max=%u)\n",
                    dev->name, idx, cur_max);
            return false;
        }
        struct vring_desc d = cur_tbl[idx];
        if (d.flags & VRING_DESC_F_INDIRECT) {
            if (d.len == 0 || (d.len % sizeof(struct vring_desc)) != 0) return false;
            struct vring_desc *ind = (struct vring_desc *)nv_vm_gpa_to_host(d.addr, d.len);
            if (!ind) return false;
            cur_tbl = ind;
            cur_max = d.len / (uint32_t)sizeof(struct vring_desc);
            idx = 0;
            continue;
        }
        if (niov >= max_iov) {
            fprintf(stderr, "[virtio:%s] desc chain exceeds max_iov (%u)\n", dev->name, max_iov);
            return false;
        }
        void *hptr = (d.len > 0) ? nv_vm_gpa_to_host(d.addr, d.len) : NULL;
        if (d.len > 0 && !hptr) {
            fprintf(stderr, "[virtio:%s] unmapped desc GPA=0x%llx len=%u\n",
                    dev->name, (unsigned long long)d.addr, d.len);
            return false;
        }
        bool wr = (d.flags & VRING_DESC_F_WRITE) != 0;
        out_iov[niov].base = hptr;
        out_iov[niov].len = d.len;
        out_iov[niov].writable = wr;
        niov++;
        if (wr) nwrite++;
        else    nread++;

        if (d.flags & VRING_DESC_F_NEXT) {
            idx = d.next;
        } else {
            break;
        }
    }

    *out_head = head;
    *out_niov = niov;
    if (out_nread) *out_nread = nread;
    if (out_nwrite) *out_nwrite = nwrite;
    return true;
}

bool virtio_vq_push_noirq(virtio_pci_dev_t *dev, uint16_t qidx, uint16_t head, uint32_t bytes_written) {
    if (qidx >= dev->num_queues) return false;
    virtio_queue_t *vq = &dev->queues[qidx];

    pthread_mutex_lock(&vq->lock);
    if (!vq->enable || vq->size == 0 || !vq->used_gpa || !vq->avail_gpa) {
        pthread_mutex_unlock(&vq->lock);
        return false;
    }
    struct vring_used *used = (struct vring_used *)nv_vm_gpa_to_host(
        vq->used_gpa, sizeof(struct vring_used) + (size_t)vq->size * sizeof(struct vring_used_elem));
    struct vring_avail *avail = (struct vring_avail *)nv_vm_gpa_to_host(
        vq->avail_gpa, sizeof(struct vring_avail));
    if (!used || !avail) {
        pthread_mutex_unlock(&vq->lock);
        return false;
    }
    uint16_t slot = vq->used_idx % vq->size;
    used->ring[slot].id = head;
    used->ring[slot].len = bytes_written;
    __atomic_thread_fence(__ATOMIC_RELEASE);
    vq->used_idx++;
    __atomic_store_n(&used->idx, vq->used_idx, __ATOMIC_RELEASE);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    bool suppress = (__atomic_load_n(&avail->flags, __ATOMIC_ACQUIRE) & 1U) != 0;
    pthread_mutex_unlock(&vq->lock);
    return !suppress;
}

void virtio_vq_flush_irq(virtio_pci_dev_t *dev) {
    virtio_raise_irq(dev, 1U);
}

void virtio_vq_push(virtio_pci_dev_t *dev, uint16_t qidx, uint16_t head, uint32_t bytes_written) {
    if (virtio_vq_push_noirq(dev, qidx, head, bytes_written)) {
        virtio_raise_irq(dev, 1U);
    }
}

size_t virtio_iov_read(const virtio_iov_t *iov, uint32_t niov, size_t off, void *dst, size_t len) {
    uint8_t *out = (uint8_t *)dst;
    size_t copied = 0;
    size_t cur = 0;
    for (uint32_t i = 0; i < niov && copied < len; i++) {
        if (iov[i].writable) continue;
        if (cur + iov[i].len <= off) {
            cur += iov[i].len;
            continue;
        }
        size_t in_off = (off > cur) ? (off - cur) : 0;
        size_t take = iov[i].len - in_off;
        if (take > len - copied) take = len - copied;
        memcpy(out + copied, (const uint8_t *)iov[i].base + in_off, take);
        copied += take;
        cur += iov[i].len;
    }
    return copied;
}

size_t virtio_iov_write(const virtio_iov_t *iov, uint32_t niov, size_t off, const void *src, size_t len) {
    const uint8_t *in = (const uint8_t *)src;
    size_t copied = 0;
    size_t cur = 0;
    for (uint32_t i = 0; i < niov && copied < len; i++) {
        if (!iov[i].writable) continue;
        if (cur + iov[i].len <= off) {
            cur += iov[i].len;
            continue;
        }
        size_t out_off = (off > cur) ? (off - cur) : 0;
        size_t take = iov[i].len - out_off;
        if (take > len - copied) take = len - copied;
        memcpy((uint8_t *)iov[i].base + out_off, in + copied, take);
        copied += take;
        cur += iov[i].len;
    }
    return copied;
}
