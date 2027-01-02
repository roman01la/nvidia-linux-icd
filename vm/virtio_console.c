/*
 * virtio_console.c — Virtio 1.0 Console Device (PCI 00:04.0, Device 0x1043)
 * Provides a raw, high-throughput bidirectional byte stream (/dev/hvc0 in guest)
 * for nvgpu-guestd <-> nv-vm compute PTY, localhost port forwarding, and outbound
 * HTTP CONNECT proxy multiplexing.
 */
#include "virtio_pci.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CON_RX_VQ   0U  /* Host -> Guest */
#define CON_TX_VQ   1U  /* Guest -> Host */

#define CON_RING_CAP (2U << 20) /* 2 MiB host->guest staging ring */

typedef struct {
    virtio_pci_dev_t  *dev;
    virtio_con_rx_cb_t rx_cb;
    void              *rx_ctx;

    /* Host -> Guest ring buffer drained into CON_RX_VQ */
    uint8_t           *h2g_buf;
    uint32_t           h2g_head;
    uint32_t           h2g_tail;
    uint32_t           h2g_len;
    pthread_mutex_t    h2g_mtx;
    pthread_cond_t     h2g_cond;

    /* Guest -> Host worker thread */
    pthread_t          tx_worker;
    bool               tx_started;
    pthread_mutex_t    tx_mtx;
    pthread_cond_t     tx_cond;
    uint64_t           tx_kick_seq;

    bool               stop;
} virtio_con_state_t;

static void con_flush_h2g_locked(virtio_con_state_t *st) {
    virtio_iov_t iov[VIRTIO_MAX_IOV];
    bool need_irq = false;
    bool pushed_any = false;
    while (st->h2g_len > 0 && !st->stop) {
        uint16_t head = 0;
        uint32_t niov = 0;
        if (!virtio_vq_pop(st->dev, CON_RX_VQ, &head, iov, VIRTIO_MAX_IOV, &niov, NULL, NULL)) {
            break;
        }
        uint32_t total = 0;
        for (uint32_t i = 0; i < niov && st->h2g_len > 0; i++) {
            if (!iov[i].writable) continue;
            uint8_t *dst = (uint8_t *)iov[i].base;
            uint32_t cap = iov[i].len;
            while (cap > 0 && st->h2g_len > 0) {
                uint32_t contig = CON_RING_CAP - st->h2g_tail;
                uint32_t take = st->h2g_len;
                if (take > cap) take = cap;
                if (take > contig) take = contig;
                memcpy(dst, st->h2g_buf + st->h2g_tail, take);
                st->h2g_tail = (st->h2g_tail + take) % CON_RING_CAP;
                st->h2g_len -= take;
                dst += take;
                cap -= take;
                total += take;
            }
        }
        if (virtio_vq_push_noirq(st->dev, CON_RX_VQ, head, total)) need_irq = true;
        pushed_any = true;
    }
    if (need_irq) virtio_vq_flush_irq(st->dev);
    if (pushed_any) pthread_cond_broadcast(&st->h2g_cond);
}

static void con_on_notify(virtio_pci_dev_t *dev, uint16_t qidx) {
    virtio_con_state_t *st = (virtio_con_state_t *)dev->priv;
    if (qidx == CON_RX_VQ) {
        pthread_mutex_lock(&st->h2g_mtx);
        con_flush_h2g_locked(st);
        pthread_mutex_unlock(&st->h2g_mtx);
    } else if (qidx == CON_TX_VQ) {
        pthread_mutex_lock(&st->tx_mtx);
        st->tx_kick_seq++;
        pthread_cond_signal(&st->tx_cond);
        pthread_mutex_unlock(&st->tx_mtx);
    }
}

static void *con_tx_worker_main(void *arg) {
    virtio_con_state_t *st = (virtio_con_state_t *)arg;
    virtio_iov_t iov[VIRTIO_MAX_IOV];
    uint64_t last_seq = 0;

    for (;;) {
        bool did_work = false;
        uint16_t head = 0;
        uint32_t niov = 0;
        while (!st->stop && virtio_vq_pop(st->dev, CON_TX_VQ, &head, iov, VIRTIO_MAX_IOV, &niov, NULL, NULL)) {
            did_work = true;
            if (st->rx_cb) {
                for (uint32_t i = 0; i < niov; i++) {
                    if (!iov[i].writable && iov[i].len > 0) {
                        st->rx_cb((const uint8_t *)iov[i].base, iov[i].len, st->rx_ctx);
                    }
                }
            }
            virtio_vq_push(st->dev, CON_TX_VQ, head, 0);
        }
        if (did_work) continue;

        pthread_mutex_lock(&st->tx_mtx);
        while (!st->stop && st->tx_kick_seq == last_seq) {
            pthread_cond_wait(&st->tx_cond, &st->tx_mtx);
        }
        last_seq = st->tx_kick_seq;
        bool stop = st->stop;
        pthread_mutex_unlock(&st->tx_mtx);
        if (stop) break;
    }
    return NULL;
}

static const virtio_pci_ops_t k_con_ops = {
    .on_notify = con_on_notify,
    .on_reset  = NULL,
    .cfg_read  = NULL,
    .cfg_write = NULL,
};

int virtio_console_init(virtio_pci_dev_t *dev, uint8_t pci_dev, uint64_t bar0_gpa,
                        uint32_t spi_intid, virtio_con_rx_cb_t rx_cb, void *rx_ctx) {
    virtio_con_state_t *st = (virtio_con_state_t *)calloc(1, sizeof(*st));
    if (!st) return -1;
    st->h2g_buf = (uint8_t *)malloc(CON_RING_CAP);
    if (!st->h2g_buf) { free(st); return -1; }
    st->dev = dev;
    st->rx_cb = rx_cb;
    st->rx_ctx = rx_ctx;
    pthread_mutex_init(&st->h2g_mtx, NULL);
    pthread_cond_init(&st->h2g_cond, NULL);
    pthread_mutex_init(&st->tx_mtx, NULL);
    pthread_cond_init(&st->tx_cond, NULL);

    virtio_pci_init(dev, "console", pci_dev, VIRTIO_PCI_DEV_CONSOLE, 0x0003U, 0x078000U,
                    bar0_gpa, spi_intid, VIRTIO_F_VERSION_1, 2, 256, &k_con_ops, st);

    if (pthread_create(&st->tx_worker, NULL, con_tx_worker_main, st) == 0) {
        st->tx_started = true;
    }
    fprintf(stderr, "[virtio-console] Ready at PCI 00:%02x.0 BAR0=0x%llx SPI=%u\n",
            pci_dev, (unsigned long long)bar0_gpa, spi_intid);
    return 0;
}

int virtio_console_send(virtio_pci_dev_t *dev, const uint8_t *data, size_t len) {
    if (!dev->active || !dev->priv) return -1;
    virtio_con_state_t *st = (virtio_con_state_t *)dev->priv;
    pthread_mutex_lock(&st->h2g_mtx);
    size_t sent = 0;
    while (sent < len && !st->stop) {
        uint32_t space = CON_RING_CAP - st->h2g_len;
        if (space == 0) {
            con_flush_h2g_locked(st);
            space = CON_RING_CAP - st->h2g_len;
            if (space == 0) {
                struct timespec ts;
                clock_gettime(CLOCK_REALTIME, &ts);
                ts.tv_sec += 1;
                pthread_cond_timedwait(&st->h2g_cond, &st->h2g_mtx, &ts);
                continue;
            }
        }
        uint32_t chunk = (uint32_t)(len - sent);
        if (chunk > space) chunk = space;
        uint32_t contig = CON_RING_CAP - st->h2g_head;
        if (chunk > contig) chunk = contig;
        memcpy(st->h2g_buf + st->h2g_head, data + sent, chunk);
        st->h2g_head = (st->h2g_head + chunk) % CON_RING_CAP;
        st->h2g_len += chunk;
        sent += chunk;
        con_flush_h2g_locked(st);
    }
    pthread_mutex_unlock(&st->h2g_mtx);
    return (sent == len) ? 0 : -1;
}

bool virtio_console_is_ready(virtio_pci_dev_t *dev) {
    if (!dev->active) return false;
    return dev->queues[CON_RX_VQ].enable != 0 && dev->queues[CON_TX_VQ].enable != 0;
}

void virtio_console_shutdown(virtio_pci_dev_t *dev) {
    if (!dev->active || !dev->priv) return;
    virtio_con_state_t *st = (virtio_con_state_t *)dev->priv;
    pthread_mutex_lock(&st->h2g_mtx);
    st->stop = true;
    pthread_cond_broadcast(&st->h2g_cond);
    pthread_mutex_unlock(&st->h2g_mtx);

    pthread_mutex_lock(&st->tx_mtx);
    pthread_cond_broadcast(&st->tx_cond);
    pthread_mutex_unlock(&st->tx_mtx);

    if (st->tx_started) {
        pthread_join(st->tx_worker, NULL);
        st->tx_started = false;
    }
    free(st->h2g_buf);
    free(st);
    dev->priv = NULL;
    dev->active = false;
}
