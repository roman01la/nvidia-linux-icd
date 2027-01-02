/*
 * nvgpu_guestd.c — Linux ARM64 guest compute agent running inside nv-vm.
 * Communicates with host nv-vm over /dev/hvc0 (virtio-console):
 *   1. PTY & pipe exec multiplexer (full signals, TIOCSWINSZ, cwd, env, exit code)
 *   2. Host -> guest localhost TCP port forwarder (ComfyUI, Jupyter, vLLM, etc.)
 *   3. Local HTTP/CONNECT proxy on 127.0.0.1:18080 tunneled to host macOS outbound TCP
 *   4. Clean shutdown RPC: terminates child processes, sync(), umount("/opt/nvgpu")
 */
#define _GNU_SOURCE
#include "nv_compute_proto.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <pty.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mount.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>

#define MAX_EXECS  64
#define MAX_TCPS   256

typedef struct {
    bool     in_use;
    bool     is_pty;
    uint32_t stream_id;
    pid_t    pid;
    int      in_fd;    /* pty master or stdin pipe write end */
    int      out_fd;   /* pty master or stdout pipe read end */
    int      err_fd;   /* -1 for pty, or stderr pipe read end */
} guest_exec_t;

typedef struct {
    bool     in_use;
    uint32_t stream_id;
    int      sock_fd;
    bool     open_acked;
    int32_t  open_status;
    pthread_mutex_t mtx;
    pthread_cond_t  cond;
} guest_tcp_t;

static int             g_con_fd = -1;
static pthread_mutex_t g_tx_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_tbl_mtx = PTHREAD_MUTEX_INITIALIZER;
static volatile bool   g_stop = false;

static guest_exec_t    g_execs[MAX_EXECS];
static guest_tcp_t     g_tcps[MAX_TCPS];
static uint32_t        g_next_guest_sid = 1;
static char            g_share_path[256] = {0};
static uint32_t        g_proxy_port = NVC_GUEST_PROXY_PORT;
static int             g_proxy_lfd = -1;

static int sock_write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = send(fd, p + done, len - done, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

static int fd_write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = write(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

static int fd_read_all(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = read(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

static int send_frame(uint16_t type, uint16_t flags, uint32_t sid,
                      const void *pay, uint32_t len) {
    if (g_con_fd < 0 || len > NVC_MAX_PAYLOAD) return -1;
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
        .stream_id = sid,
        .payload_len = len,
    };
    memcpy(pkt, &hdr, sizeof(hdr));
    if (len > 0 && pay) memcpy(pkt + sizeof(hdr), pay, len);
    pthread_mutex_lock(&g_tx_mtx);
    int rc = fd_write_all(g_con_fd, pkt, total);
    pthread_mutex_unlock(&g_tx_mtx);
    if (pkt != stack_pkt) free(pkt);
    return rc;
}

static guest_exec_t *exec_find_locked(uint32_t sid) {
    for (int i = 0; i < MAX_EXECS; i++) {
        if (g_execs[i].in_use && g_execs[i].stream_id == sid) return &g_execs[i];
    }
    return NULL;
}

static guest_tcp_t *tcp_find_locked(uint32_t sid) {
    for (int i = 0; i < MAX_TCPS; i++) {
        if (g_tcps[i].in_use && g_tcps[i].stream_id == sid) return &g_tcps[i];
    }
    return NULL;
}

static guest_tcp_t *tcp_alloc_locked(uint32_t sid, int fd) {
    for (int i = 0; i < MAX_TCPS; i++) {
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

static void tcp_release(uint32_t sid) {
    pthread_mutex_lock(&g_tbl_mtx);
    guest_tcp_t *t = tcp_find_locked(sid);
    if (t) {
        if (t->sock_fd >= 0) {
            shutdown(t->sock_fd, SHUT_RDWR);
            close(t->sock_fd);
            t->sock_fd = -1;
        }
        t->in_use = false;
    }
    pthread_mutex_unlock(&g_tbl_mtx);
}

/* =========================================================================
 * Helper: detect system info & mkdir -p for share symlink
 * ========================================================================= */
static uint64_t read_mem_total_kb(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    uint64_t kb = 0;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemTotal: %llu kB", (unsigned long long *)&kb) == 1) break;
    }
    fclose(f);
    return kb;
}

static bool is_mountpoint(const char *path) {
    FILE *f = fopen("/proc/mounts", "r");
    if (!f) return false;
    char dev[128], mnt[256];
    bool found = false;
    while (fscanf(f, "%127s %255s %*[^\n]\n", dev, mnt) == 2) {
        if (strcmp(mnt, path) == 0) { found = true; break; }
    }
    fclose(f);
    return found;
}

static void mkdir_p(const char *path) {
    char tmp[256];
    strncpy(tmp, path, sizeof(tmp) - 1);
    tmp[sizeof(tmp) - 1] = '\0';
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0755);
            *p = '/';
        }
    }
    mkdir(tmp, 0755);
}

/* =========================================================================
 * Exec Session Pump Thread
 * ========================================================================= */
typedef struct {
    uint32_t stream_id;
} exec_pump_arg_t;

static void *exec_pump_thread(void *arg) {
    uint32_t sid = ((exec_pump_arg_t *)arg)->stream_id;
    free(arg);

    pthread_mutex_lock(&g_tbl_mtx);
    guest_exec_t *e = exec_find_locked(sid);
    if (!e) { pthread_mutex_unlock(&g_tbl_mtx); return NULL; }
    bool is_pty = e->is_pty;
    pid_t pid = e->pid;
    int out_fd = e->out_fd;
    int err_fd = e->err_fd;
    pthread_mutex_unlock(&g_tbl_mtx);

    uint8_t buf[32768];
    bool out_open = (out_fd >= 0);
    bool err_open = (!is_pty && err_fd >= 0);

    while (out_open || err_open) {
        struct pollfd pfds[2];
        int nfds = 0;
        int out_i = -1, err_i = -1;
        if (out_open) { out_i = nfds; pfds[nfds].fd = out_fd; pfds[nfds].events = POLLIN; nfds++; }
        if (err_open) { err_i = nfds; pfds[nfds].fd = err_fd; pfds[nfds].events = POLLIN; nfds++; }

        int pr = poll(pfds, (nfds_t)nfds, 250);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (out_i >= 0 && (pfds[out_i].revents & (POLLIN | POLLHUP | POLLERR))) {
            ssize_t n = read(out_fd, buf, sizeof(buf));
            if (n > 0) {
                send_frame(NVC_EXEC_DATA, 0, sid, buf, (uint32_t)n);
            } else if (n == 0 || (n < 0 && errno != EINTR && errno != EAGAIN)) {
                out_open = false;
            }
        }
        if (err_i >= 0 && (pfds[err_i].revents & (POLLIN | POLLHUP | POLLERR))) {
            ssize_t n = read(err_fd, buf, sizeof(buf));
            if (n > 0) {
                send_frame(NVC_EXEC_DATA, 1, sid, buf, (uint32_t)n);
            } else if (n == 0 || (n < 0 && errno != EINTR && errno != EAGAIN)) {
                err_open = false;
            }
        }
    }

    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}

    struct nvc_exec_exit ex = {0, 0};
    if (WIFEXITED(status)) {
        ex.exit_code = WEXITSTATUS(status);
    } else if (WIFSIGNALED(status)) {
        ex.term_sig = WTERMSIG(status);
        ex.exit_code = 128 + ex.term_sig;
    }
    send_frame(NVC_EXEC_EXIT, 0, sid, &ex, sizeof(ex));

    pthread_mutex_lock(&g_tbl_mtx);
    e = exec_find_locked(sid);
    if (e) {
        if (e->is_pty) {
            if (e->out_fd >= 0) close(e->out_fd);
        } else {
            if (e->in_fd >= 0) close(e->in_fd);
            if (e->out_fd >= 0) close(e->out_fd);
            if (e->err_fd >= 0) close(e->err_fd);
        }
        e->in_use = false;
    }
    pthread_mutex_unlock(&g_tbl_mtx);
    return NULL;
}

static void handle_exec_open(uint32_t sid, const uint8_t *pay, uint32_t len) {
    if (len < sizeof(struct nvc_exec_open_hdr)) {
        struct nvc_exec_open_ack ack = { .status = -EINVAL, .pid = 0 };
        send_frame(NVC_EXEC_OPEN_ACK, 0, sid, &ack, sizeof(ack));
        return;
    }
    struct nvc_exec_open_hdr oh;
    memcpy(&oh, pay, sizeof(oh));
    const char *p = (const char *)(pay + sizeof(oh));
    const char *end = (const char *)(pay + len);

    const char *cwd = "/";
    if (oh.cwd_len > 0 && p + oh.cwd_len <= end) {
        if (p[0]) cwd = p;
        p += oh.cwd_len;
    }
    if (oh.argc == 0 || oh.argc > 512 || oh.envc > 512) {
        struct nvc_exec_open_ack ack = { .status = -EINVAL, .pid = 0 };
        send_frame(NVC_EXEC_OPEN_ACK, 0, sid, &ack, sizeof(ack));
        return;
    }

    char **argv = (char **)calloc(oh.argc + 1U, sizeof(char *));
    char **env_extra = (char **)calloc(oh.envc + 1U, sizeof(char *));
    if (!argv || !env_extra) {
        free(argv); free(env_extra);
        struct nvc_exec_open_ack ack = { .status = -ENOMEM, .pid = 0 };
        send_frame(NVC_EXEC_OPEN_ACK, 0, sid, &ack, sizeof(ack));
        return;
    }
    for (uint16_t i = 0; i < oh.argc && p < end; i++) {
        size_t sl = strnlen(p, (size_t)(end - p));
        argv[i] = (char *)p;
        p += sl + 1;
    }
    for (uint16_t i = 0; i < oh.envc && p < end; i++) {
        size_t sl = strnlen(p, (size_t)(end - p));
        env_extra[i] = (char *)p;
        p += sl + 1;
    }

    bool use_pty = (oh.exec_flags & NVC_EXEC_FLAG_PTY) != 0;
    int master_fd = -1, slave_fd = -1;
    int p_in[2] = {-1, -1}, p_out[2] = {-1, -1}, p_err[2] = {-1, -1};

    if (use_pty) {
        struct winsize ws = { .ws_row = oh.rows ? oh.rows : 24, .ws_col = oh.cols ? oh.cols : 80 };
        if (openpty(&master_fd, &slave_fd, NULL, NULL, &ws) != 0) {
            int err = errno;
            free(argv); free(env_extra);
            struct nvc_exec_open_ack ack = { .status = -err, .pid = 0 };
            send_frame(NVC_EXEC_OPEN_ACK, 0, sid, &ack, sizeof(ack));
            return;
        }
    } else {
        if (pipe(p_in) != 0 || pipe(p_out) != 0 || pipe(p_err) != 0) {
            int err = errno;
            if (p_in[0] >= 0) { close(p_in[0]); close(p_in[1]); }
            if (p_out[0] >= 0) { close(p_out[0]); close(p_out[1]); }
            if (p_err[0] >= 0) { close(p_err[0]); close(p_err[1]); }
            free(argv); free(env_extra);
            struct nvc_exec_open_ack ack = { .status = -err, .pid = 0 };
            send_frame(NVC_EXEC_OPEN_ACK, 0, sid, &ack, sizeof(ack));
            return;
        }
    }

    pid_t pid = fork();
    if (pid < 0) {
        int err = errno;
        if (use_pty) { close(master_fd); close(slave_fd); }
        else {
            close(p_in[0]); close(p_in[1]);
            close(p_out[0]); close(p_out[1]);
            close(p_err[0]); close(p_err[1]);
        }
        free(argv); free(env_extra);
        struct nvc_exec_open_ack ack = { .status = -err, .pid = 0 };
        send_frame(NVC_EXEC_OPEN_ACK, 0, sid, &ack, sizeof(ack));
        return;
    }

    if (pid == 0) {
        /* Child process */
        signal(SIGPIPE, SIG_DFL);
        signal(SIGINT, SIG_DFL);
        signal(SIGTERM, SIG_DFL);
        setsid();
        if (use_pty) {
            close(master_fd);
            ioctl(slave_fd, TIOCSCTTY, 0);
            dup2(slave_fd, 0);
            dup2(slave_fd, 1);
            dup2(slave_fd, 2);
            if (slave_fd > 2) close(slave_fd);
        } else {
            close(p_in[1]); close(p_out[0]); close(p_err[0]);
            dup2(p_in[0], 0);
            dup2(p_out[1], 1);
            dup2(p_err[1], 2);
            if (p_in[0] > 2) close(p_in[0]);
            if (p_out[1] > 2) close(p_out[1]);
            if (p_err[1] > 2) close(p_err[1]);
        }
        /* Close inherited control fds */
        for (int fd = 3; fd < 256; fd++) close(fd);

        /* Default compute environment */
        setenv("PATH", "/opt/nvgpu/venv/bin:/opt/nvgpu/bin:/bin:/usr/bin:/sbin:/usr/sbin", 1);
        setenv("LD_LIBRARY_PATH", "/usr/lib/aarch64-linux-gnu:/lib/aarch64-linux-gnu:/opt/nvgpu/lib", 1);
        setenv("HOME", g_share_path[0] ? g_share_path : "/opt/nvgpu", 1);
        setenv("TERM", "xterm-256color", 0);
        setenv("VIRTUAL_ENV", "/opt/nvgpu/venv", 0);
        setenv("HF_HOME", "/opt/nvgpu/cache/hf", 0);
        setenv("TORCH_HOME", "/opt/nvgpu/cache/torch", 0);
        setenv("TRITON_CACHE_DIR", "/opt/nvgpu/cache/triton", 0);
        setenv("UV_CACHE_DIR", "/opt/nvgpu/cache/uv", 0);
        setenv("PIP_CACHE_DIR", "/opt/nvgpu/cache/pip", 0);
        setenv("TMPDIR", "/opt/nvgpu/tmp", 0);
        if (g_proxy_port > 0) {
            char pxy[64];
            snprintf(pxy, sizeof(pxy), "http://127.0.0.1:%u", g_proxy_port);
            setenv("HTTP_PROXY", pxy, 0);
            setenv("HTTPS_PROXY", pxy, 0);
            setenv("http_proxy", pxy, 0);
            setenv("https_proxy", pxy, 0);
            setenv("NO_PROXY", "127.0.0.1,localhost", 0);
            setenv("no_proxy", "127.0.0.1,localhost", 0);
        }
        for (uint16_t i = 0; i < oh.envc && env_extra[i]; i++) {
            char *eq = strchr(env_extra[i], '=');
            if (eq) {
                *eq = '\0';
                setenv(env_extra[i], eq + 1, 1);
            }
        }
        if (cwd && cwd[0]) {
            if (chdir(cwd) != 0 && g_share_path[0]) (void)chdir(g_share_path);
        }
        execvp(argv[0], argv);
        fprintf(stderr, "nvgpu-guestd: execvp('%s') failed: %s\n", argv[0], strerror(errno));
        _exit(127);
    }

    /* Parent */
    free(argv);
    free(env_extra);
    if (use_pty) close(slave_fd);
    else { close(p_in[0]); close(p_out[1]); close(p_err[1]); }

    pthread_mutex_lock(&g_tbl_mtx);
    guest_exec_t *slot = NULL;
    for (int i = 0; i < MAX_EXECS; i++) {
        if (!g_execs[i].in_use) { slot = &g_execs[i]; break; }
    }
    if (slot) {
        slot->in_use = true;
        slot->is_pty = use_pty;
        slot->stream_id = sid;
        slot->pid = pid;
        slot->in_fd = use_pty ? master_fd : p_in[1];
        slot->out_fd = use_pty ? master_fd : p_out[0];
        slot->err_fd = use_pty ? -1 : p_err[0];
    }
    pthread_mutex_unlock(&g_tbl_mtx);

    if (!slot) {
        kill(-pid, SIGKILL);
        if (use_pty) close(master_fd);
        else { close(p_in[1]); close(p_out[0]); close(p_err[0]); }
        struct nvc_exec_open_ack ack = { .status = -EMFILE, .pid = 0 };
        send_frame(NVC_EXEC_OPEN_ACK, 0, sid, &ack, sizeof(ack));
        return;
    }

    struct nvc_exec_open_ack ack = { .status = 0, .pid = (int32_t)pid };
    send_frame(NVC_EXEC_OPEN_ACK, 0, sid, &ack, sizeof(ack));

    exec_pump_arg_t *pa = (exec_pump_arg_t *)malloc(sizeof(*pa));
    if (pa) {
        pa->stream_id = sid;
        pthread_t th;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&th, &attr, exec_pump_thread, pa) != 0) free(pa);
        pthread_attr_destroy(&attr);
    }
}

/* =========================================================================
 * Host -> Guest Localhost TCP Port Forwarding (connect to guest 127.0.0.1:port)
 * ========================================================================= */
typedef struct {
    uint32_t stream_id;
    uint16_t port;
} inbound_tcp_arg_t;

static void *inbound_tcp_thread(void *arg) {
    inbound_tcp_arg_t *ia = (inbound_tcp_arg_t *)arg;
    uint32_t sid = ia->stream_id;
    uint16_t port = ia->port;
    free(ia);

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        struct nvc_tcp_open_ack ack = { .status = -errno };
        send_frame(NVC_TCP_OPEN_ACK, 0, sid, &ack, sizeof(ack));
        return NULL;
    }
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sin.sin_port = htons(port);
    if (connect(fd, (struct sockaddr *)&sin, sizeof(sin)) != 0) {
        int e = errno;
        close(fd);
        struct nvc_tcp_open_ack ack = { .status = -e };
        send_frame(NVC_TCP_OPEN_ACK, 0, sid, &ack, sizeof(ack));
        return NULL;
    }

    pthread_mutex_lock(&g_tbl_mtx);
    guest_tcp_t *t = tcp_alloc_locked(sid, fd);
    pthread_mutex_unlock(&g_tbl_mtx);
    if (!t) {
        close(fd);
        struct nvc_tcp_open_ack ack = { .status = -EMFILE };
        send_frame(NVC_TCP_OPEN_ACK, 0, sid, &ack, sizeof(ack));
        return NULL;
    }
    struct nvc_tcp_open_ack ack = { .status = 0 };
    send_frame(NVC_TCP_OPEN_ACK, 0, sid, &ack, sizeof(ack));

    uint8_t buf[32768];
    for (;;) {
        ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n > 0) {
            if (send_frame(NVC_TCP_DATA, 0, sid, buf, (uint32_t)n) != 0) break;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    send_frame(NVC_TCP_CLOSE, 0, sid, NULL, 0);
    tcp_release(sid);
    return NULL;
}

/* =========================================================================
 * Built-in Guest HTTP/CONNECT Proxy (127.0.0.1:18080 -> Host Outbound TCP)
 * Enables uv, pip, curl, git, huggingface-cli without vmnet or root!
 * ========================================================================= */
static void *proxy_client_thread(void *arg) {
    int cfd = (int)(intptr_t)arg;
    int one = 1;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    char hdr_buf[8192];
    size_t hlen = 0;
    char *hdr_end = NULL;
    while (hlen < sizeof(hdr_buf) - 1) {
        ssize_t n = recv(cfd, hdr_buf + hlen, sizeof(hdr_buf) - 1 - hlen, 0);
        if (n <= 0) { close(cfd); return NULL; }
        hlen += (size_t)n;
        hdr_buf[hlen] = '\0';
        hdr_end = strstr(hdr_buf, "\r\n\r\n");
        if (hdr_end) break;
    }
    if (!hdr_end) { close(cfd); return NULL; }
    size_t head_bytes = (size_t)((hdr_end + 4) - hdr_buf);

    /* Parse first line: METHOD TARGET VERSION */
    char method[16] = {0}, target[1024] = {0};
    if (sscanf(hdr_buf, "%15s %1023s", method, target) != 2) {
        close(cfd);
        return NULL;
    }

    char host[256] = {0};
    uint16_t port = 80;
    bool is_connect = (strcmp(method, "CONNECT") == 0);
    char rewrite_req[8192];
    size_t rewrite_len = 0;

    if (is_connect) {
        port = 443;
        char *colon = strrchr(target, ':');
        if (colon && colon > target) {
            size_t hl = (size_t)(colon - target);
            if (hl >= sizeof(host)) hl = sizeof(host) - 1;
            memcpy(host, target, hl);
            port = (uint16_t)atoi(colon + 1);
        } else {
            strncpy(host, target, sizeof(host) - 1);
        }
        /* Strip IPv6 brackets if present */
        if (host[0] == '[') {
            size_t l = strlen(host);
            if (l > 2 && host[l - 1] == ']') {
                memmove(host, host + 1, l - 2);
                host[l - 2] = '\0';
            }
        }
    } else {
        /* Plain HTTP proxy request: GET http://host[:port]/path HTTP/1.1 */
        const char *u = target;
        if (strncmp(u, "http://", 7) == 0) u += 7;
        const char *slash = strchr(u, '/');
        const char *hp_end = slash ? slash : (u + strlen(u));
        const char *colon = memchr(u, ':', (size_t)(hp_end - u));
        size_t hl = colon ? (size_t)(colon - u) : (size_t)(hp_end - u);
        if (hl >= sizeof(host)) hl = sizeof(host) - 1;
        memcpy(host, u, hl);
        if (colon) port = (uint16_t)atoi(colon + 1);
        const char *path = slash ? slash : "/";
        const char *eol = strstr(hdr_buf, "\r\n");
        if (!eol) { close(cfd); return NULL; }
        int n = snprintf(rewrite_req, sizeof(rewrite_req), "%s %s HTTP/1.1", method, path);
        if (n < 0 || (size_t)n >= sizeof(rewrite_req)) { close(cfd); return NULL; }
        size_t rest_len = hlen - (size_t)(eol - hdr_buf);
        if ((size_t)n + rest_len > sizeof(rewrite_req)) { close(cfd); return NULL; }
        memcpy(rewrite_req + n, eol, rest_len);
        rewrite_len = (size_t)n + rest_len;
    }

    if (!host[0] || port == 0) { close(cfd); return NULL; }

    pthread_mutex_lock(&g_tbl_mtx);
    uint32_t sid = NVC_STREAM_GUEST_BIT | ((g_next_guest_sid++) & 0x7FFFFFFFU);
    guest_tcp_t *t = tcp_alloc_locked(sid, cfd);
    pthread_mutex_unlock(&g_tbl_mtx);
    if (!t) { close(cfd); return NULL; }

    struct nvc_tcp_open req;
    memset(&req, 0, sizeof(req));
    req.port = port;
    strncpy(req.host, host, sizeof(req.host) - 1);
    send_frame(NVC_TCP_OPEN, 0, sid, &req, sizeof(req));

    pthread_mutex_lock(&t->mtx);
    struct timespec dl;
    clock_gettime(CLOCK_REALTIME, &dl);
    dl.tv_sec += 15;
    while (!t->open_acked && !g_stop) {
        if (pthread_cond_timedwait(&t->cond, &t->mtx, &dl) == ETIMEDOUT) break;
    }
    bool ok = t->open_acked && t->open_status == 0;
    pthread_mutex_unlock(&t->mtx);

    if (!ok) {
        const char *fail_rep = "HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n";
        (void)send(cfd, fail_rep, strlen(fail_rep), MSG_NOSIGNAL);
        tcp_release(sid);
        return NULL;
    }

    if (is_connect) {
        const char *ok_rep = "HTTP/1.1 200 Connection Established\r\n\r\n";
        if (send(cfd, ok_rep, strlen(ok_rep), MSG_NOSIGNAL) < 0) {
            send_frame(NVC_TCP_CLOSE, 0, sid, NULL, 0);
            tcp_release(sid);
            return NULL;
        }
        /* Forward any pipelined TLS ClientHello bytes after header */
        if (hlen > head_bytes) {
            send_frame(NVC_TCP_DATA, 0, sid, hdr_buf + head_bytes, (uint32_t)(hlen - head_bytes));
        }
    } else if (rewrite_len > 0) {
        send_frame(NVC_TCP_DATA, 0, sid, rewrite_req, (uint32_t)rewrite_len);
    }

    uint8_t buf[32768];
    for (;;) {
        ssize_t n = recv(cfd, buf, sizeof(buf), 0);
        if (n > 0) {
            if (send_frame(NVC_TCP_DATA, 0, sid, buf, (uint32_t)n) != 0) break;
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    send_frame(NVC_TCP_CLOSE, 0, sid, NULL, 0);
    tcp_release(sid);
    return NULL;
}

static void *proxy_listen_thread(void *arg) {
    (void)arg;
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) return NULL;
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in sin;
    memset(&sin, 0, sizeof(sin));
    sin.sin_family = AF_INET;
    sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sin.sin_port = htons((uint16_t)g_proxy_port);
    if (bind(lfd, (struct sockaddr *)&sin, sizeof(sin)) != 0 || listen(lfd, 64) != 0) {
        close(lfd);
        return NULL;
    }
    g_proxy_lfd = lfd;
    while (!g_stop) {
        int cfd = accept(lfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        pthread_t th;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&th, &attr, proxy_client_thread, (void *)(intptr_t)cfd) != 0) {
            close(cfd);
        }
        pthread_attr_destroy(&attr);
    }
    close(lfd);
    g_proxy_lfd = -1;
    return NULL;
}

/* =========================================================================
 * Main Console Frame Loop
 * ========================================================================= */
int main(void) {
    signal(SIGPIPE, SIG_IGN);

    const char *dev_path = "/dev/hvc0";
    for (int i = 0; i < 40; i++) {
        g_con_fd = open(dev_path, O_RDWR | O_NOCTTY);
        if (g_con_fd >= 0) break;
        usleep(50000);
    }
    if (g_con_fd < 0) {
        fprintf(stderr, "[nvgpu-guestd] %s unavailable (%s) — compute agent disabled\n",
                dev_path, strerror(errno));
        return 0;
    }

    struct termios tio;
    if (tcgetattr(g_con_fd, &tio) == 0) {
        cfmakeraw(&tio);
        tcsetattr(g_con_fd, TCSANOW, &tio);
    }

    /* Start localhost HTTP/CONNECT proxy */
    pthread_t proxy_th;
    pthread_create(&proxy_th, NULL, proxy_listen_thread, NULL);
    pthread_detach(proxy_th);

    /* Announce READY to host */
    struct nvc_hello_msg hello;
    memset(&hello, 0, sizeof(hello));
    hello.version = NVC_VERSION;
    if (is_mountpoint("/opt/nvgpu")) hello.flags |= 1U;
    if (is_mountpoint("/mnt/host"))  hello.flags |= 2U;
    hello.mem_total_kb = read_mem_total_kb();
    hello.num_cpus = (uint32_t)sysconf(_SC_NPROCESSORS_ONLN);
    send_frame(NVC_HELLO, 0, 0, &hello, sizeof(hello));

    uint8_t *pay = (uint8_t *)malloc(NVC_MAX_PAYLOAD + 1);
    if (!pay) return 1;

    while (!g_stop) {
        struct nvc_frame_hdr hdr;
        if (fd_read_all(g_con_fd, &hdr, sizeof(hdr)) != 0) break;
        if (hdr.magic != NVC_MAGIC || hdr.payload_len > NVC_MAX_PAYLOAD) {
            continue;
        }
        if (hdr.payload_len > 0 && fd_read_all(g_con_fd, pay, hdr.payload_len) != 0) break;
        pay[hdr.payload_len] = 0;

        switch (hdr.type) {
        case NVC_HELLO_ACK: {
            if (hdr.payload_len >= sizeof(struct nvc_hello_ack_msg)) {
                struct nvc_hello_ack_msg ack;
                memcpy(&ack, pay, sizeof(ack));
                ack.share_guest_path[sizeof(ack.share_guest_path) - 1] = '\0';
                if (ack.share_guest_path[0] && is_mountpoint("/mnt/host")) {
                    strncpy(g_share_path, ack.share_guest_path, sizeof(g_share_path) - 1);
                    mkdir_p(g_share_path);
                    if (mount("/mnt/host", g_share_path, NULL, MS_BIND, NULL) == 0) {
                        fprintf(stderr, "[nvgpu-guestd] Bind-mounted %s -> /mnt/host\n", g_share_path);
                    } else {
                        rmdir(g_share_path);
                        unlink(g_share_path);
                        if (symlink("/mnt/host", g_share_path) == 0) {
                            fprintf(stderr, "[nvgpu-guestd] Linked %s -> /mnt/host\n", g_share_path);
                        }
                    }
                }
            }
            break;
        }

        case NVC_EXEC_OPEN:
            handle_exec_open(hdr.stream_id, pay, hdr.payload_len);
            break;

        case NVC_EXEC_DATA: {
            pthread_mutex_lock(&g_tbl_mtx);
            guest_exec_t *e = exec_find_locked(hdr.stream_id);
            int fd = e ? e->in_fd : -1;
            pthread_mutex_unlock(&g_tbl_mtx);
            if (fd >= 0 && hdr.payload_len > 0) {
                (void)fd_write_all(fd, pay, hdr.payload_len);
            }
            break;
        }

        case NVC_EXEC_EOF: {
            pthread_mutex_lock(&g_tbl_mtx);
            guest_exec_t *e = exec_find_locked(hdr.stream_id);
            if (e && !e->is_pty && e->in_fd >= 0) {
                close(e->in_fd);
                e->in_fd = -1;
            }
            pthread_mutex_unlock(&g_tbl_mtx);
            break;
        }

        case NVC_EXEC_RESIZE: {
            if (hdr.payload_len >= sizeof(struct nvc_exec_resize)) {
                struct nvc_exec_resize r;
                memcpy(&r, pay, sizeof(r));
                pthread_mutex_lock(&g_tbl_mtx);
                guest_exec_t *e = exec_find_locked(hdr.stream_id);
                int fd = (e && e->is_pty) ? e->in_fd : -1;
                pthread_mutex_unlock(&g_tbl_mtx);
                if (fd >= 0) {
                    struct winsize ws = { .ws_row = r.rows, .ws_col = r.cols };
                    ioctl(fd, TIOCSWINSZ, &ws);
                }
            }
            break;
        }

        case NVC_EXEC_SIGNAL: {
            if (hdr.payload_len >= sizeof(struct nvc_exec_signal)) {
                struct nvc_exec_signal s;
                memcpy(&s, pay, sizeof(s));
                pthread_mutex_lock(&g_tbl_mtx);
                guest_exec_t *e = exec_find_locked(hdr.stream_id);
                pid_t pid = e ? e->pid : 0;
                pthread_mutex_unlock(&g_tbl_mtx);
                if (pid > 0 && s.signo > 0 && s.signo < 64) {
                    kill(-pid, s.signo);
                }
            }
            break;
        }

        case NVC_TCP_OPEN: {
            if (hdr.payload_len >= sizeof(struct nvc_tcp_open)) {
                struct nvc_tcp_open req;
                memcpy(&req, pay, sizeof(req));
                inbound_tcp_arg_t *ia = (inbound_tcp_arg_t *)malloc(sizeof(*ia));
                if (ia) {
                    ia->stream_id = hdr.stream_id;
                    ia->port = req.port;
                    pthread_t th;
                    pthread_attr_t attr;
                    pthread_attr_init(&attr);
                    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
                    if (pthread_create(&th, &attr, inbound_tcp_thread, ia) != 0) free(ia);
                    pthread_attr_destroy(&attr);
                }
            }
            break;
        }

        case NVC_TCP_OPEN_ACK: {
            if (hdr.payload_len >= sizeof(struct nvc_tcp_open_ack)) {
                struct nvc_tcp_open_ack ack;
                memcpy(&ack, pay, sizeof(ack));
                pthread_mutex_lock(&g_tbl_mtx);
                guest_tcp_t *t = tcp_find_locked(hdr.stream_id);
                if (t) {
                    pthread_mutex_lock(&t->mtx);
                    t->open_status = ack.status;
                    t->open_acked = true;
                    pthread_cond_broadcast(&t->cond);
                    pthread_mutex_unlock(&t->mtx);
                }
                pthread_mutex_unlock(&g_tbl_mtx);
            }
            break;
        }

        case NVC_TCP_DATA: {
            pthread_mutex_lock(&g_tbl_mtx);
            guest_tcp_t *t = tcp_find_locked(hdr.stream_id);
            int fd = t ? t->sock_fd : -1;
            pthread_mutex_unlock(&g_tbl_mtx);
            if (fd >= 0 && hdr.payload_len > 0) {
                if (sock_write_all(fd, pay, hdr.payload_len) != 0) {
                    shutdown(fd, SHUT_RDWR);
                }
            }
            break;
        }

        case NVC_TCP_CLOSE: {
            pthread_mutex_lock(&g_tbl_mtx);
            guest_tcp_t *t = tcp_find_locked(hdr.stream_id);
            if (t && t->sock_fd >= 0) shutdown(t->sock_fd, SHUT_WR);
            pthread_mutex_unlock(&g_tbl_mtx);
            break;
        }

        case NVC_SHUTDOWN: {
            fprintf(stderr, "[nvgpu-guestd] Clean shutdown requested — stopping children & unmounting /opt/nvgpu\n");
            pthread_mutex_lock(&g_tbl_mtx);
            for (int i = 0; i < MAX_EXECS; i++) {
                if (g_execs[i].in_use && g_execs[i].pid > 0) {
                    kill(-g_execs[i].pid, SIGTERM);
                }
            }
            pthread_mutex_unlock(&g_tbl_mtx);
            for (int w = 0; w < 20; w++) {
                bool any = false;
                pthread_mutex_lock(&g_tbl_mtx);
                for (int i = 0; i < MAX_EXECS; i++) {
                    if (g_execs[i].in_use) { any = true; break; }
                }
                pthread_mutex_unlock(&g_tbl_mtx);
                if (!any) break;
                usleep(50000);
            }
            pthread_mutex_lock(&g_tbl_mtx);
            for (int i = 0; i < MAX_EXECS; i++) {
                if (g_execs[i].in_use && g_execs[i].pid > 0) {
                    kill(-g_execs[i].pid, SIGKILL);
                }
            }
            pthread_mutex_unlock(&g_tbl_mtx);
            usleep(100000);
            sync();
            if (is_mountpoint("/opt/nvgpu")) {
                if (umount("/opt/nvgpu") != 0) {
                    fprintf(stderr, "[nvgpu-guestd] umount(/opt/nvgpu) busy (%s), trying MNT_DETACH\n",
                            strerror(errno));
                    umount2("/opt/nvgpu", MNT_DETACH);
                } else {
                    fprintf(stderr, "[nvgpu-guestd] /opt/nvgpu unmounted cleanly\n");
                }
            }
            if (g_share_path[0] && is_mountpoint(g_share_path)) {
                umount2(g_share_path, MNT_DETACH);
            }
            if (is_mountpoint("/mnt/host")) {
                umount2("/mnt/host", MNT_DETACH);
            }
            sync();
            send_frame(NVC_SHUTDOWN_ACK, 0, 0, NULL, 0);
            g_stop = true;
            break;
        }

        default:
            break;
        }
    }

    free(pay);
    close(g_con_fd);
    return 0;
}
