/*
 * nv_compute_host.c — Host-side compute multiplexer inside nv-vm.
 * Bridges:
 *   1. AF_UNIX /tmp/nvgpu_compute.sock (PTY / pipe exec & status queries)
 *   2. Localhost TCP port forwarders (127.0.0.1:8188/8888/8000/6006 -> guest)
 *   3. Outbound TCP connector for guest HTTP/CONNECT proxy (uv/pip/HF with zero vmnet!)
 * over the Virtio-Console byte stream (/dev/hvc0 <-> nvgpu-guestd).
 */
#include "nv_compute_host.h"
#include "nv_compute_proto.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#define MAX_EXEC_STREAMS  64
#define MAX_TCP_STREAMS   256
#define MAX_PORT_FWDS     16

typedef struct {
    bool     in_use;
    uint32_t stream_id;
    int      cli_fd;
    pthread_mutex_t wr_mtx;
} exec_stream_t;

typedef struct {
    bool     in_use;
    uint32_t stream_id;
    int      sock_fd;
    bool     open_acked;
    int32_t  open_status;
    pthread_mutex_t mtx;
    pthread_cond_t  cond;
} tcp_stream_t;

typedef struct {
    uint16_t host_port;
    uint16_t guest_port;
    int      listen_fd;
    pthread_t th;
    bool     started;
} port_fwd_state_t;

static virtio_pci_dev_t *g_con_dev = NULL;
static char              g_sock_path[256] = {0};
static char              g_share_guest_path[256] = {0};
static int               g_listen_fd = -1;
static pthread_t         g_accept_th;
static bool              g_accept_started = false;
static volatile bool     g_stop = false;

static pthread_mutex_t   g_tx_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t   g_tbl_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t    g_state_cond = PTHREAD_COND_INITIALIZER;

static bool              g_guest_ready = false;
static struct nvc_hello_msg g_guest_hello = {0};
static bool              g_shutdown_acked = false;

static uint32_t          g_next_stream_id = 1;
static exec_stream_t     g_execs[MAX_EXEC_STREAMS];
static tcp_stream_t      g_tcps[MAX_TCP_STREAMS];
static port_fwd_state_t  g_fwds[MAX_PORT_FWDS];
static int               g_num_fwds = 0;

/* Reassembly buffer for incoming guest->host virtio-console frames */
static uint8_t          *g_rx_buf = NULL;
static size_t            g_rx_len = 0;
static size_t            g_rx_cap = 0;

static int write_exact(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = send(fd, p + done, len - done, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

static int read_exact(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = recv(fd, p + done, len - done, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

static int con_send_frame(uint16_t type, uint16_t flags, uint32_t stream_id,
                          const void *payload, uint32_t len) {
    if (!g_con_dev || len > NVC_MAX_PAYLOAD) return -1;
    uint8_t stack_pkt[4096 + sizeof(struct nvc_frame_hdr)];
    uint8_t *pkt = stack_pkt;
    size_t total = sizeof(struct nvc_frame_hdr) + len;
    if (total > sizeof(stack_pkt)) {
        pkt = (uint8_t *)malloc(total);
        if (!pkt) return -1;
    }
    struct nvc_frame_hdr hdr = {
        .magic = NVC_MAGIC,
        .type = type,
        .flags = flags,
        .stream_id = stream_id,
        .payload_len = len,
    };
    memcpy(pkt, &hdr, sizeof(hdr));
    if (len > 0 && payload) memcpy(pkt + sizeof(hdr), payload, len);
    pthread_mutex_lock(&g_tx_mtx);
    int rc = virtio_console_send(g_con_dev, pkt, total);
    pthread_mutex_unlock(&g_tx_mtx);
    if (pkt != stack_pkt) free(pkt);
    return rc;
}

static int cli_send_frame(int fd, uint16_t type, uint16_t flags, uint32_t stream_id,
                          const void *payload, uint32_t len) {
    struct nvc_frame_hdr hdr = {
        .magic = NVC_MAGIC,
        .type = type,
        .flags = flags,
        .stream_id = stream_id,
        .payload_len = len,
    };
    if (write_exact(fd, &hdr, sizeof(hdr)) != 0) return -1;
    if (len > 0 && payload && write_exact(fd, payload, len) != 0) return -1;
    return 0;
}

static exec_stream_t *exec_find_locked(uint32_t sid) {
    for (int i = 0; i < MAX_EXEC_STREAMS; i++) {
        if (g_execs[i].in_use && g_execs[i].stream_id == sid) return &g_execs[i];
    }
    return NULL;
}

static tcp_stream_t *tcp_find_locked(uint32_t sid) {
    for (int i = 0; i < MAX_TCP_STREAMS; i++) {
        if (g_tcps[i].in_use && g_tcps[i].stream_id == sid) return &g_tcps[i];
    }
    return NULL;
}

static tcp_stream_t *tcp_alloc_locked(uint32_t sid, int fd) {
    for (int i = 0; i < MAX_TCP_STREAMS; i++) {
        if (!g_tcps[i].in_use) {
            g_tcps[i].in_use = true;
            g_tcps[i].stream_id = sid;
            g_tcps[i].sock_fd = fd;
            g_tcps[i].open_acked = false;
            g_tcps[i].open_status = 0;
            pthread_mutex_init(&g_tcps[i].mtx, NULL);
            pthread_cond_init(&g_tcps[i].cond, NULL);
            return &g_tcps[i];
        }
    }
    return NULL;
}

static void tcp_release_by_id(uint32_t sid) {
    pthread_mutex_lock(&g_tbl_mtx);
    tcp_stream_t *ts = tcp_find_locked(sid);
    if (ts) {
        if (ts->sock_fd >= 0) {
            shutdown(ts->sock_fd, SHUT_RDWR);
            close(ts->sock_fd);
            ts->sock_fd = -1;
        }
        ts->in_use = false;
    }
    pthread_mutex_unlock(&g_tbl_mtx);
}

/* =========================================================================
 * Guest -> Host Outbound TCP Connector (for guest HTTP CONNECT proxy)
 * ========================================================================= */
typedef struct {
    uint32_t stream_id;
    char     host[256];
    uint16_t port;
} outbound_arg_t;

static void *outbound_tcp_thread(void *arg) {
    outbound_arg_t *oa = (outbound_arg_t *)arg;
    uint32_t sid = oa->stream_id;
    char port_str[16];
    snprintf(port_str, sizeof(port_str), "%u", oa->port);

    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    int sfd = -1;
    int err = EHOSTUNREACH;
    if (getaddrinfo(oa->host, port_str, &hints, &res) == 0) {
        for (struct addrinfo *ai = res; ai; ai = ai->ai_next) {
            int fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
            if (fd < 0) continue;
            int one = 1;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            if (connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) {
                sfd = fd;
                err = 0;
                break;
            }
            err = errno;
            close(fd);
        }
        freeaddrinfo(res);
    }
    free(oa);

    if (sfd < 0) {
        struct nvc_tcp_open_ack ack = { .status = -err };
        con_send_frame(NVC_TCP_OPEN_ACK, 0, sid, &ack, sizeof(ack));
        return NULL;
    }

    pthread_mutex_lock(&g_tbl_mtx);
    tcp_stream_t *ts = tcp_alloc_locked(sid, sfd);
    pthread_mutex_unlock(&g_tbl_mtx);
    if (!ts) {
        close(sfd);
        struct nvc_tcp_open_ack ack = { .status = -EMFILE };
        con_send_frame(NVC_TCP_OPEN_ACK, 0, sid, &ack, sizeof(ack));
        return NULL;
    }

    struct nvc_tcp_open_ack ack = { .status = 0 };
    con_send_frame(NVC_TCP_OPEN_ACK, 0, sid, &ack, sizeof(ack));

    uint8_t buf[32768];
    for (;;) {
        ssize_t n = recv(sfd, buf, sizeof(buf), 0);
        if (n > 0) {
            if (con_send_frame(NVC_TCP_DATA, 0, sid, buf, (uint32_t)n) != 0) break;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    con_send_frame(NVC_TCP_CLOSE, 0, sid, NULL, 0);
    tcp_release_by_id(sid);
    return NULL;
}

/* =========================================================================
 * Host -> Guest Localhost TCP Port Forwarder (ComfyUI/Jupyter/vLLM/etc.)
 * ========================================================================= */
typedef struct {
    int      cli_fd;
    uint16_t guest_port;
} fwd_conn_arg_t;

static void *fwd_conn_thread(void *arg) {
    fwd_conn_arg_t *fa = (fwd_conn_arg_t *)arg;
    int fd = fa->cli_fd;
    uint16_t gport = fa->guest_port;
    free(fa);

    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    pthread_mutex_lock(&g_tbl_mtx);
    uint32_t sid = (g_next_stream_id++) & 0x7FFFFFFFU;
    if (sid == 0) sid = g_next_stream_id++;
    tcp_stream_t *ts = tcp_alloc_locked(sid, fd);
    pthread_mutex_unlock(&g_tbl_mtx);
    if (!ts) { close(fd); return NULL; }

    struct nvc_tcp_open req;
    memset(&req, 0, sizeof(req));
    req.port = gport;
    strcpy(req.host, "127.0.0.1");
    con_send_frame(NVC_TCP_OPEN, 0, sid, &req, sizeof(req));

    /* Wait for guest connect ack */
    pthread_mutex_lock(&ts->mtx);
    struct timespec dl;
    clock_gettime(CLOCK_REALTIME, &dl);
    dl.tv_sec += 5;
    while (!ts->open_acked && !g_stop) {
        if (pthread_cond_timedwait(&ts->cond, &ts->mtx, &dl) == ETIMEDOUT) break;
    }
    bool ok = ts->open_acked && ts->open_status == 0;
    pthread_mutex_unlock(&ts->mtx);

    if (!ok) {
        tcp_release_by_id(sid);
        return NULL;
    }

    uint8_t buf[32768];
    for (;;) {
        ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n > 0) {
            if (con_send_frame(NVC_TCP_DATA, 0, sid, buf, (uint32_t)n) != 0) break;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    con_send_frame(NVC_TCP_CLOSE, 0, sid, NULL, 0);
    tcp_release_by_id(sid);
    return NULL;
}

static void *port_fwd_listen_thread(void *arg) {
    port_fwd_state_t *pf = (port_fwd_state_t *)arg;
    while (!g_stop && pf->listen_fd >= 0) {
        int cfd = accept(pf->listen_fd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (!g_guest_ready) {
            close(cfd);
            continue;
        }
        fwd_conn_arg_t *fa = (fwd_conn_arg_t *)malloc(sizeof(*fa));
        if (!fa) { close(cfd); continue; }
        fa->cli_fd = cfd;
        fa->guest_port = pf->guest_port;
        pthread_t th;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&th, &attr, fwd_conn_thread, fa) != 0) {
            free(fa);
            close(cfd);
        }
        pthread_attr_destroy(&attr);
    }
    return NULL;
}

/* =========================================================================
 * Guest -> Host Frame Dispatch
 * ========================================================================= */
static void handle_guest_frame(const struct nvc_frame_hdr *hdr, const uint8_t *pay) {
    switch (hdr->type) {
    case NVC_HELLO: {
        pthread_mutex_lock(&g_tbl_mtx);
        if (hdr->payload_len >= sizeof(g_guest_hello)) {
            memcpy(&g_guest_hello, pay, sizeof(g_guest_hello));
        }
        g_guest_ready = true;
        pthread_cond_broadcast(&g_state_cond);
        pthread_mutex_unlock(&g_tbl_mtx);

        struct nvc_hello_ack_msg ack;
        memset(&ack, 0, sizeof(ack));
        ack.version = NVC_VERSION;
        ack.proxy_port = NVC_GUEST_PROXY_PORT;
        strncpy(ack.share_guest_path, g_share_guest_path, sizeof(ack.share_guest_path) - 1);
        con_send_frame(NVC_HELLO_ACK, 0, 0, &ack, sizeof(ack));
        fprintf(stderr, "[nv-compute] Guest nvgpu-guestd READY (mem=%llu MiB, cpus=%u, disk=%u, share=%u)\n",
                (unsigned long long)(g_guest_hello.mem_total_kb / 1024ULL),
                g_guest_hello.num_cpus,
                g_guest_hello.flags & 1U,
                (g_guest_hello.flags >> 1) & 1U);
        break;
    }
    case NVC_SHUTDOWN_ACK:
        pthread_mutex_lock(&g_tbl_mtx);
        g_shutdown_acked = true;
        pthread_cond_broadcast(&g_state_cond);
        pthread_mutex_unlock(&g_tbl_mtx);
        break;

    case NVC_EXEC_OPEN_ACK:
    case NVC_EXEC_DATA:
    case NVC_EXEC_EXIT: {
        pthread_mutex_lock(&g_tbl_mtx);
        exec_stream_t *es = exec_find_locked(hdr->stream_id);
        if (es && es->cli_fd >= 0) {
            pthread_mutex_lock(&es->wr_mtx);
            int cfd = es->cli_fd;
            pthread_mutex_unlock(&g_tbl_mtx);
            if (cfd >= 0) {
                cli_send_frame(cfd, hdr->type, hdr->flags, hdr->stream_id, pay, hdr->payload_len);
            }
            pthread_mutex_unlock(&es->wr_mtx);
        } else {
            pthread_mutex_unlock(&g_tbl_mtx);
        }
        break;
    }

    case NVC_TCP_OPEN: {
        if (hdr->payload_len >= sizeof(struct nvc_tcp_open)) {
            struct nvc_tcp_open req;
            memcpy(&req, pay, sizeof(req));
            req.host[sizeof(req.host) - 1] = '\0';
            outbound_arg_t *oa = (outbound_arg_t *)calloc(1, sizeof(*oa));
            if (oa) {
                oa->stream_id = hdr->stream_id;
                oa->port = req.port;
                strncpy(oa->host, req.host, sizeof(oa->host) - 1);
                pthread_t th;
                pthread_attr_t attr;
                pthread_attr_init(&attr);
                pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
                if (pthread_create(&th, &attr, outbound_tcp_thread, oa) != 0) {
                    free(oa);
                    struct nvc_tcp_open_ack ack = { .status = -EAGAIN };
                    con_send_frame(NVC_TCP_OPEN_ACK, 0, hdr->stream_id, &ack, sizeof(ack));
                }
                pthread_attr_destroy(&attr);
            }
        }
        break;
    }

    case NVC_TCP_OPEN_ACK: {
        if (hdr->payload_len >= sizeof(struct nvc_tcp_open_ack)) {
            struct nvc_tcp_open_ack ack;
            memcpy(&ack, pay, sizeof(ack));
            pthread_mutex_lock(&g_tbl_mtx);
            tcp_stream_t *ts = tcp_find_locked(hdr->stream_id);
            if (ts) {
                pthread_mutex_lock(&ts->mtx);
                ts->open_status = ack.status;
                ts->open_acked = true;
                pthread_cond_broadcast(&ts->cond);
                pthread_mutex_unlock(&ts->mtx);
            }
            pthread_mutex_unlock(&g_tbl_mtx);
        }
        break;
    }

    case NVC_TCP_DATA: {
        pthread_mutex_lock(&g_tbl_mtx);
        tcp_stream_t *ts = tcp_find_locked(hdr->stream_id);
        int fd = ts ? ts->sock_fd : -1;
        pthread_mutex_unlock(&g_tbl_mtx);
        if (fd >= 0 && hdr->payload_len > 0) {
            if (write_exact(fd, pay, hdr->payload_len) != 0) {
                shutdown(fd, SHUT_RDWR);
            }
        }
        break;
    }

    case NVC_TCP_CLOSE: {
        pthread_mutex_lock(&g_tbl_mtx);
        tcp_stream_t *ts = tcp_find_locked(hdr->stream_id);
        if (ts && ts->sock_fd >= 0) {
            shutdown(ts->sock_fd, SHUT_WR);
        }
        pthread_mutex_unlock(&g_tbl_mtx);
        break;
    }

    default:
        break;
    }
}

void nv_compute_host_on_console_rx(const uint8_t *data, size_t len, void *ctx) {
    (void)ctx;
    if (len == 0) return;
    if (g_rx_len + len > g_rx_cap) {
        size_t ncap = g_rx_cap ? g_rx_cap * 2 : 131072;
        while (ncap < g_rx_len + len) ncap *= 2;
        uint8_t *nb = (uint8_t *)realloc(g_rx_buf, ncap);
        if (!nb) return;
        g_rx_buf = nb;
        g_rx_cap = ncap;
    }
    memcpy(g_rx_buf + g_rx_len, data, len);
    g_rx_len += len;

    size_t off = 0;
    while (g_rx_len - off >= sizeof(struct nvc_frame_hdr)) {
        struct nvc_frame_hdr hdr;
        memcpy(&hdr, g_rx_buf + off, sizeof(hdr));
        if (hdr.magic != NVC_MAGIC || hdr.payload_len > NVC_MAX_PAYLOAD) {
            /* Resync byte-by-byte in case kernel printed boot garbage on hvc0 */
            off++;
            continue;
        }
        size_t frame_sz = sizeof(hdr) + hdr.payload_len;
        if (g_rx_len - off < frame_sz) break;
        handle_guest_frame(&hdr, g_rx_buf + off + sizeof(hdr));
        off += frame_sz;
    }
    if (off > 0) {
        if (off < g_rx_len) memmove(g_rx_buf, g_rx_buf + off, g_rx_len - off);
        g_rx_len -= off;
    }
}

/* =========================================================================
 * Host AF_UNIX Client Handler (nvgpu-exec / CLI)
 * ========================================================================= */
static void *unix_client_thread(void *arg) {
    int cfd = (int)(intptr_t)arg;
    uint32_t my_sid = 0;
    uint8_t *buf = (uint8_t *)malloc(NVC_MAX_PAYLOAD);
    if (!buf) { close(cfd); return NULL; }

    for (;;) {
        struct nvc_frame_hdr hdr;
        if (read_exact(cfd, &hdr, sizeof(hdr)) != 0) break;
        if (hdr.magic != NVC_MAGIC || hdr.payload_len > NVC_MAX_PAYLOAD) break;
        if (hdr.payload_len > 0 && read_exact(cfd, buf, hdr.payload_len) != 0) break;

        if (hdr.type == NVC_HELLO) {
            struct nvc_hello_ack_msg ack;
            memset(&ack, 0, sizeof(ack));
            pthread_mutex_lock(&g_tbl_mtx);
            ack.version = NVC_VERSION;
            ack.flags = g_guest_ready ? (0x80000000U | g_guest_hello.flags) : 0U;
            ack.proxy_port = NVC_GUEST_PROXY_PORT;
            strncpy(ack.share_guest_path, g_share_guest_path, sizeof(ack.share_guest_path) - 1);
            snprintf(ack.guest_home_info, sizeof(ack.guest_home_info),
                     "ready=%d mem_mb=%llu cpus=%u disk=%u share=%u",
                     (int)g_guest_ready,
                     (unsigned long long)(g_guest_hello.mem_total_kb / 1024ULL),
                     g_guest_hello.num_cpus,
                     g_guest_hello.flags & 1U,
                     (g_guest_hello.flags >> 1) & 1U);
            pthread_mutex_unlock(&g_tbl_mtx);
            cli_send_frame(cfd, NVC_HELLO_ACK, 0, 0, &ack, sizeof(ack));
            continue;
        }

        if (hdr.type == NVC_EXEC_OPEN && my_sid == 0) {
            /* Wait briefly if guest is still booting */
            pthread_mutex_lock(&g_tbl_mtx);
            struct timespec dl;
            clock_gettime(CLOCK_REALTIME, &dl);
            dl.tv_sec += 10;
            while (!g_guest_ready && !g_stop) {
                if (pthread_cond_timedwait(&g_state_cond, &g_tbl_mtx, &dl) == ETIMEDOUT) break;
            }
            if (!g_guest_ready) {
                pthread_mutex_unlock(&g_tbl_mtx);
                struct nvc_exec_open_ack ack = { .status = -EAGAIN, .pid = 0 };
                cli_send_frame(cfd, NVC_EXEC_OPEN_ACK, 0, 0, &ack, sizeof(ack));
                break;
            }
            for (int i = 0; i < MAX_EXEC_STREAMS; i++) {
                if (!g_execs[i].in_use) {
                    my_sid = (g_next_stream_id++) & 0x7FFFFFFFU;
                    if (my_sid == 0) my_sid = g_next_stream_id++;
                    g_execs[i].in_use = true;
                    g_execs[i].stream_id = my_sid;
                    g_execs[i].cli_fd = cfd;
                    pthread_mutex_init(&g_execs[i].wr_mtx, NULL);
                    break;
                }
            }
            pthread_mutex_unlock(&g_tbl_mtx);
            if (my_sid == 0) {
                struct nvc_exec_open_ack ack = { .status = -EMFILE, .pid = 0 };
                cli_send_frame(cfd, NVC_EXEC_OPEN_ACK, 0, 0, &ack, sizeof(ack));
                break;
            }
            con_send_frame(NVC_EXEC_OPEN, hdr.flags, my_sid, buf, hdr.payload_len);
            continue;
        }

        if (my_sid != 0 &&
            (hdr.type == NVC_EXEC_DATA || hdr.type == NVC_EXEC_RESIZE ||
             hdr.type == NVC_EXEC_SIGNAL || hdr.type == NVC_EXEC_EOF)) {
            con_send_frame(hdr.type, hdr.flags, my_sid, buf, hdr.payload_len);
        }
    }

    if (my_sid != 0) {
        /* If client disconnected abruptly, tell guest child SIGHUP */
        struct nvc_exec_signal sig = { .signo = 1 /* SIGHUP */ };
        con_send_frame(NVC_EXEC_SIGNAL, 0, my_sid, &sig, sizeof(sig));
        pthread_mutex_lock(&g_tbl_mtx);
        exec_stream_t *es = exec_find_locked(my_sid);
        if (es) {
            pthread_mutex_lock(&es->wr_mtx);
            es->cli_fd = -1;
            es->in_use = false;
            pthread_mutex_unlock(&es->wr_mtx);
        }
        pthread_mutex_unlock(&g_tbl_mtx);
    }
    free(buf);
    close(cfd);
    return NULL;
}

static void *unix_accept_thread(void *arg) {
    (void)arg;
    while (!g_stop && g_listen_fd >= 0) {
        int cfd = accept(g_listen_fd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        pthread_t th;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&th, &attr, unix_client_thread, (void *)(intptr_t)cfd) != 0) {
            close(cfd);
        }
        pthread_attr_destroy(&attr);
    }
    return NULL;
}

int nv_compute_host_init(virtio_pci_dev_t *con_dev,
                         const char *sock_path,
                         const char *share_guest_path,
                         const nv_port_fwd_t *ports,
                         int num_ports) {
    g_con_dev = con_dev;
    g_stop = false;
    g_guest_ready = false;
    g_shutdown_acked = false;
    strncpy(g_sock_path, sock_path ? sock_path : NVC_DEFAULT_SOCK, sizeof(g_sock_path) - 1);
    if (share_guest_path && share_guest_path[0]) {
        strncpy(g_share_guest_path, share_guest_path, sizeof(g_share_guest_path) - 1);
    }

    unlink(g_sock_path);
    int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (lfd < 0) {
        fprintf(stderr, "[nv-compute] socket('%s') failed: %s\n", g_sock_path, strerror(errno));
        return -1;
    }
    signal(SIGPIPE, SIG_IGN);
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, g_sock_path, sizeof(addr.sun_path) - 1);
    if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(lfd, 64) != 0) {
        fprintf(stderr, "[nv-compute] bind/listen('%s') failed: %s\n", g_sock_path, strerror(errno));
        close(lfd);
        return -1;
    }
    chmod(g_sock_path, 0600);
    g_listen_fd = lfd;

    if (pthread_create(&g_accept_th, NULL, unix_accept_thread, NULL) == 0) {
        g_accept_started = true;
    }

    /* Bind requested localhost TCP port forwarders (e.g. 8188, 8888, 8000, 6006) */
    g_num_fwds = 0;
    for (int i = 0; i < num_ports && g_num_fwds < MAX_PORT_FWDS; i++) {
        int sfd = socket(AF_INET, SOCK_STREAM, 0);
        if (sfd < 0) continue;
        int one = 1;
        setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in sin;
        memset(&sin, 0, sizeof(sin));
        sin.sin_family = AF_INET;
        sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        sin.sin_port = htons(ports[i].host_port);
        if (bind(sfd, (struct sockaddr *)&sin, sizeof(sin)) != 0 || listen(sfd, 32) != 0) {
            fprintf(stderr, "[nv-compute] WARN: cannot bind 127.0.0.1:%u (%s), skipping port forward\n",
                    ports[i].host_port, strerror(errno));
            close(sfd);
            continue;
        }
        port_fwd_state_t *pf = &g_fwds[g_num_fwds++];
        pf->host_port = ports[i].host_port;
        pf->guest_port = ports[i].guest_port;
        pf->listen_fd = sfd;
        if (pthread_create(&pf->th, NULL, port_fwd_listen_thread, pf) == 0) {
            pf->started = true;
            fprintf(stderr, "[nv-compute] Forwarding 127.0.0.1:%u -> guest 127.0.0.1:%u\n",
                    pf->host_port, pf->guest_port);
        }
    }

    fprintf(stderr, "[nv-compute] Control socket listening at %s\n", g_sock_path);
    return 0;
}

void nv_compute_host_request_stop(void) {
    if (!g_con_dev || !g_guest_ready) return;
    con_send_frame(NVC_SHUTDOWN, 0, 0, NULL, 0);
    pthread_mutex_lock(&g_tbl_mtx);
    struct timespec dl;
    clock_gettime(CLOCK_REALTIME, &dl);
    dl.tv_sec += 4;
    while (!g_shutdown_acked) {
        if (pthread_cond_timedwait(&g_state_cond, &g_tbl_mtx, &dl) == ETIMEDOUT) break;
    }
    pthread_mutex_unlock(&g_tbl_mtx);
}

void nv_compute_host_shutdown(void) {
    if (g_stop) return;
    g_stop = true;
    if (g_listen_fd >= 0) {
        shutdown(g_listen_fd, SHUT_RDWR);
        close(g_listen_fd);
        g_listen_fd = -1;
    }
    if (g_sock_path[0]) unlink(g_sock_path);
    if (g_accept_started) {
        pthread_join(g_accept_th, NULL);
        g_accept_started = false;
    }
    for (int i = 0; i < g_num_fwds; i++) {
        if (g_fwds[i].listen_fd >= 0) {
            shutdown(g_fwds[i].listen_fd, SHUT_RDWR);
            close(g_fwds[i].listen_fd);
            g_fwds[i].listen_fd = -1;
        }
        if (g_fwds[i].started) {
            pthread_join(g_fwds[i].th, NULL);
            g_fwds[i].started = false;
        }
    }
    pthread_mutex_lock(&g_tbl_mtx);
    for (int i = 0; i < MAX_TCP_STREAMS; i++) {
        if (g_tcps[i].in_use && g_tcps[i].sock_fd >= 0) {
            shutdown(g_tcps[i].sock_fd, SHUT_RDWR);
        }
    }
    pthread_mutex_unlock(&g_tbl_mtx);
    free(g_rx_buf);
    g_rx_buf = NULL;
    g_rx_len = g_rx_cap = 0;
}
