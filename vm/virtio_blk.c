/*
 * virtio_blk.c — Virtio 1.0 Block Device backed by a host sparse ext4 image
 * (PCI 00:02.0, Device 0x1042, persistent /opt/nvgpu storage for compute mode).
 */
#include "virtio_pci.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define VIRTIO_BLK_F_SIZE_MAX   (1ULL << 1)
#define VIRTIO_BLK_F_SEG_MAX    (1ULL << 2)
#define VIRTIO_BLK_F_BLK_SIZE   (1ULL << 6)
#define VIRTIO_BLK_F_FLUSH      (1ULL << 9)

#define VIRTIO_BLK_T_IN         0U
#define VIRTIO_BLK_T_OUT        1U
#define VIRTIO_BLK_T_FLUSH      4U
#define VIRTIO_BLK_T_GET_ID     8U

#define VIRTIO_BLK_S_OK         0U
#define VIRTIO_BLK_S_IOERR      1U
#define VIRTIO_BLK_S_UNSUPP     2U

struct virtio_blk_req_hdr {
    uint32_t type;
    uint32_t reserved;
    uint64_t sector;
} __attribute__((packed));

struct virtio_blk_config {
    uint64_t capacity;     /* 512-byte sectors */
    uint32_t size_max;
    uint32_t seg_max;
    uint16_t cylinders;
    uint8_t  heads;
    uint8_t  sectors;
    uint32_t blk_size;
} __attribute__((packed));

typedef struct {
    virtio_pci_dev_t *dev;
    int               fd;
    uint64_t          file_size;
    struct virtio_blk_config cfg;

    pthread_t         worker;
    bool              worker_started;
    pthread_mutex_t   mtx;
    pthread_cond_t    cond;
    bool              stop;
    uint64_t          kick_seq;
    uint64_t          ops_read;
    uint64_t          ops_write;
    uint64_t          ops_flush;
} virtio_blk_state_t;

static uint64_t blk_cfg_read(virtio_pci_dev_t *dev, uint32_t off, uint32_t size) {
    virtio_blk_state_t *st = (virtio_blk_state_t *)dev->priv;
    if (off >= sizeof(st->cfg)) return 0;
    uint64_t v = 0;
    uint32_t n = size;
    if (off + n > sizeof(st->cfg)) n = (uint32_t)(sizeof(st->cfg) - off);
    memcpy(&v, (const uint8_t *)&st->cfg + off, n);
    return v;
}

static void blk_on_notify(virtio_pci_dev_t *dev, uint16_t qidx) {
    (void)qidx;
    virtio_blk_state_t *st = (virtio_blk_state_t *)dev->priv;
    pthread_mutex_lock(&st->mtx);
    st->kick_seq++;
    pthread_cond_signal(&st->cond);
    pthread_mutex_unlock(&st->mtx);
}

static void blk_handle_req(virtio_blk_state_t *st, uint16_t head,
                           const virtio_iov_t *iov, uint32_t niov) {
    if (niov < 2 || iov[0].writable || iov[0].len < sizeof(struct virtio_blk_req_hdr) ||
        !iov[niov - 1].writable || iov[niov - 1].len < 1) {
        virtio_vq_push(st->dev, 0, head, 0);
        return;
    }

    struct virtio_blk_req_hdr hdr;
    memcpy(&hdr, iov[0].base, sizeof(hdr));
    uint8_t status = VIRTIO_BLK_S_OK;
    uint32_t written = 1; /* status byte */
    uint64_t offset = hdr.sector * 512ULL;

    switch (hdr.type) {
    case VIRTIO_BLK_T_IN: {
        st->ops_read++;
        for (uint32_t i = 1; i + 1 < niov; i++) {
            if (!iov[i].writable) { status = VIRTIO_BLK_S_IOERR; break; }
            uint8_t *dst = (uint8_t *)iov[i].base;
            size_t rem = iov[i].len;
            while (rem > 0) {
                ssize_t n = pread(st->fd, dst, rem, (off_t)offset);
                if (n < 0) {
                    if (errno == EINTR) continue;
                    status = VIRTIO_BLK_S_IOERR;
                    break;
                }
                if (n == 0) {
                    memset(dst, 0, rem);
                    offset += rem;
                    written += (uint32_t)rem;
                    rem = 0;
                    break;
                }
                dst += n;
                offset += (uint64_t)n;
                written += (uint32_t)n;
                rem -= (size_t)n;
            }
            if (status != VIRTIO_BLK_S_OK) break;
        }
        break;
    }
    case VIRTIO_BLK_T_OUT: {
        st->ops_write++;
        for (uint32_t i = 1; i + 1 < niov; i++) {
            if (iov[i].writable) { status = VIRTIO_BLK_S_IOERR; break; }
            const uint8_t *src = (const uint8_t *)iov[i].base;
            size_t rem = iov[i].len;
            if (offset + rem > st->file_size) {
                status = VIRTIO_BLK_S_IOERR;
                break;
            }
            while (rem > 0) {
                ssize_t n = pwrite(st->fd, src, rem, (off_t)offset);
                if (n < 0) {
                    if (errno == EINTR) continue;
                    status = VIRTIO_BLK_S_IOERR;
                    break;
                }
                src += n;
                offset += (uint64_t)n;
                rem -= (size_t)n;
            }
            if (status != VIRTIO_BLK_S_OK) break;
        }
        break;
    }
    case VIRTIO_BLK_T_FLUSH:
        st->ops_flush++;
        if (fsync(st->fd) != 0) status = VIRTIO_BLK_S_IOERR;
        break;
    case VIRTIO_BLK_T_GET_ID: {
        static const char k_id[20] = "nvgpu-compute-disk";
        if (niov >= 3 && iov[1].writable) {
            size_t n = iov[1].len < sizeof(k_id) ? iov[1].len : sizeof(k_id);
            memcpy(iov[1].base, k_id, n);
            written += (uint32_t)n;
        }
        break;
    }
    default:
        status = VIRTIO_BLK_S_UNSUPP;
        break;
    }

    *((uint8_t *)iov[niov - 1].base) = status;
    virtio_vq_push(st->dev, 0, head, written);
}

static void *blk_worker_main(void *arg) {
    virtio_blk_state_t *st = (virtio_blk_state_t *)arg;
    virtio_iov_t iov[VIRTIO_MAX_IOV];
    uint64_t last_seq = 0;

    for (;;) {
        bool did_work = false;
        uint16_t head = 0;
        uint32_t niov = 0;
        while (!st->stop && virtio_vq_pop(st->dev, 0, &head, iov, VIRTIO_MAX_IOV, &niov, NULL, NULL)) {
            did_work = true;
            blk_handle_req(st, head, iov, niov);
        }
        if (did_work) continue;

        pthread_mutex_lock(&st->mtx);
        while (!st->stop && st->kick_seq == last_seq) {
            pthread_cond_wait(&st->cond, &st->mtx);
        }
        last_seq = st->kick_seq;
        bool stop = st->stop;
        pthread_mutex_unlock(&st->mtx);
        if (stop) break;
    }
    return NULL;
}

static const virtio_pci_ops_t k_blk_ops = {
    .on_notify = blk_on_notify,
    .on_reset  = NULL,
    .cfg_read  = blk_cfg_read,
    .cfg_write = NULL,
};

int virtio_blk_init(virtio_pci_dev_t *dev, const char *img_path, uint8_t pci_dev,
                    uint64_t bar0_gpa, uint32_t spi_intid) {
    int fd = open(img_path, O_RDWR);
    if (fd < 0) {
        fprintf(stderr, "[virtio-blk] open('%s') failed: %s\n", img_path, strerror(errno));
        return -1;
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < 4096) {
        fprintf(stderr, "[virtio-blk] invalid image '%s' (size=%lld)\n",
                img_path, (long long)sb.st_size);
        close(fd);
        return -1;
    }

    virtio_blk_state_t *st = (virtio_blk_state_t *)calloc(1, sizeof(*st));
    if (!st) { close(fd); return -1; }
    st->dev = dev;
    st->fd = fd;
    st->file_size = (uint64_t)sb.st_size;
    st->cfg.capacity = st->file_size / 512ULL;
    st->cfg.size_max = 1U << 20;
    st->cfg.seg_max = VIRTIO_MAX_IOV - 2U;
    st->cfg.blk_size = 4096U;
    pthread_mutex_init(&st->mtx, NULL);
    pthread_cond_init(&st->cond, NULL);

    uint64_t feats = VIRTIO_BLK_F_SIZE_MAX | VIRTIO_BLK_F_SEG_MAX |
                     VIRTIO_BLK_F_BLK_SIZE | VIRTIO_BLK_F_FLUSH | VIRTIO_F_VERSION_1;
    virtio_pci_init(dev, "blk", pci_dev, VIRTIO_PCI_DEV_BLK, 0x0002U, 0x018000U,
                    bar0_gpa, spi_intid, feats, 1, 256, &k_blk_ops, st);

    if (pthread_create(&st->worker, NULL, blk_worker_main, st) == 0) {
        st->worker_started = true;
    }
    fprintf(stderr, "[virtio-blk] Attached '%s' (%.2f GiB, %llu sectors) at PCI 00:%02x.0 BAR0=0x%llx SPI=%u\n",
            img_path, (double)st->file_size / (1024.0 * 1024.0 * 1024.0),
            (unsigned long long)st->cfg.capacity, pci_dev,
            (unsigned long long)bar0_gpa, spi_intid);
    return 0;
}

void virtio_blk_shutdown(virtio_pci_dev_t *dev) {
    if (!dev->active || !dev->priv) return;
    virtio_blk_state_t *st = (virtio_blk_state_t *)dev->priv;
    pthread_mutex_lock(&st->mtx);
    st->stop = true;
    pthread_cond_broadcast(&st->cond);
    pthread_mutex_unlock(&st->mtx);
    if (st->worker_started) {
        pthread_join(st->worker, NULL);
        st->worker_started = false;
    }
    if (st->fd >= 0) {
        fsync(st->fd);
        close(st->fd);
        st->fd = -1;
    }
    fprintf(stderr, "[virtio-blk] Closed cleanly (reads=%llu writes=%llu flushes=%llu)\n",
            (unsigned long long)st->ops_read, (unsigned long long)st->ops_write,
            (unsigned long long)st->ops_flush);
    free(st);
    dev->priv = NULL;
    dev->active = false;
}
