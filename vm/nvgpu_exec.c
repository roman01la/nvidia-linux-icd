/*
 * nvgpu_exec.c — Lightweight macOS client for nv-vm compute mode (/tmp/nvgpu_compute.sock).
 * Supports interactive PTY sessions (raw termios, SIGWINCH resize), non-interactive
 * stdin/stdout/stderr pipes, cwd/env forwarding, and --status health queries.
 */
#include "nv_compute_proto.h"

#include <errno.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <termios.h>
#include <unistd.h>

static volatile sig_atomic_t g_winch = 0;
static volatile sig_atomic_t g_fwd_sig = 0;
static struct termios        g_orig_tio;
static bool                  g_raw_mode = false;

static void on_winch(int s) { (void)s; g_winch = 1; }
static void on_sig(int s)   { g_fwd_sig = s; }

static void restore_term(void) {
    if (g_raw_mode) {
        tcsetattr(STDIN_FILENO, TCSANOW, &g_orig_tio);
        g_raw_mode = false;
    }
}

static int write_all(int fd, const void *buf, size_t len) {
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

static int read_all(int fd, void *buf, size_t len) {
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

static int send_frame(int fd, uint16_t type, uint16_t flags, const void *pay, uint32_t len) {
    struct nvc_frame_hdr hdr = {
        .magic = NVC_MAGIC,
        .type = type,
        .flags = flags,
        .stream_id = 0,
        .payload_len = len,
    };
    if (write_all(fd, &hdr, sizeof(hdr)) != 0) return -1;
    if (len > 0 && pay && write_all(fd, pay, len) != 0) return -1;
    return 0;
}

static int connect_sock(const char *path) {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

int main(int argc, char **argv) {
    const char *sock_path = getenv("NVGPU_COMPUTE_SOCK");
    if (!sock_path || !sock_path[0]) sock_path = NVC_DEFAULT_SOCK;

    bool status_only = false;
    int force_pty = -1; /* -1=auto, 0=no, 1=yes */
    const char *cwd_opt = NULL;
    const char *envs[128];
    int nenvs = 0;

    int cmd_idx = 1;
    while (cmd_idx < argc) {
        if (strcmp(argv[cmd_idx], "--sock") == 0 && cmd_idx + 1 < argc) {
            sock_path = argv[cmd_idx + 1];
            cmd_idx += 2;
        } else if (strcmp(argv[cmd_idx], "--status") == 0) {
            status_only = true;
            cmd_idx++;
        } else if (strcmp(argv[cmd_idx], "-t") == 0 || strcmp(argv[cmd_idx], "--tty") == 0) {
            force_pty = 1;
            cmd_idx++;
        } else if (strcmp(argv[cmd_idx], "-T") == 0 || strcmp(argv[cmd_idx], "--no-tty") == 0) {
            force_pty = 0;
            cmd_idx++;
        } else if (strcmp(argv[cmd_idx], "--cwd") == 0 && cmd_idx + 1 < argc) {
            cwd_opt = argv[cmd_idx + 1];
            cmd_idx += 2;
        } else if ((strcmp(argv[cmd_idx], "-e") == 0 || strcmp(argv[cmd_idx], "--env") == 0) &&
                   cmd_idx + 1 < argc) {
            if (nenvs < 128) envs[nenvs++] = argv[cmd_idx + 1];
            cmd_idx += 2;
        } else if (strcmp(argv[cmd_idx], "--") == 0) {
            cmd_idx++;
            break;
        } else if (argv[cmd_idx][0] == '-') {
            fprintf(stderr, "Usage: %s [--sock PATH] [--status] [-t|-T] [--cwd DIR] [-e K=V] [--] <cmd> [args...]\n",
                    argv[0]);
            return 2;
        } else {
            break;
        }
    }

    int fd = connect_sock(sock_path);
    if (fd < 0) {
        fprintf(stderr, "[nvgpu-exec] Cannot connect to %s: %s\n", sock_path, strerror(errno));
        return 1;
    }

    if (status_only) {
        if (send_frame(fd, NVC_HELLO, 0, NULL, 0) != 0) { close(fd); return 1; }
        struct nvc_frame_hdr rh;
        struct nvc_hello_ack_msg ack;
        if (read_all(fd, &rh, sizeof(rh)) != 0 || rh.type != NVC_HELLO_ACK ||
            rh.payload_len < sizeof(ack) || read_all(fd, &ack, sizeof(ack)) != 0) {
            close(fd);
            return 1;
        }
        ack.guest_home_info[sizeof(ack.guest_home_info) - 1] = '\0';
        ack.share_guest_path[sizeof(ack.share_guest_path) - 1] = '\0';
        printf("%s share_path=%s proxy_port=%u\n",
               ack.guest_home_info, ack.share_guest_path, ack.proxy_port);
        close(fd);
        return (ack.flags & 0x80000000U) ? 0 : 1;
    }

    if (cmd_idx >= argc) {
        fprintf(stderr, "Usage: %s [--sock PATH] [--status] [-t|-T] [--cwd DIR] [-e K=V] [--] <cmd> [args...]\n",
                argv[0]);
        close(fd);
        return 2;
    }

    char cur_cwd[512] = "/";
    if (cwd_opt) {
        strncpy(cur_cwd, cwd_opt, sizeof(cur_cwd) - 1);
    } else if (getcwd(cur_cwd, sizeof(cur_cwd)) == NULL) {
        strcpy(cur_cwd, "/");
    }

    bool use_pty = (force_pty == 1) || (force_pty == -1 && isatty(STDIN_FILENO) && isatty(STDOUT_FILENO));
    struct winsize ws = { .ws_row = 24, .ws_col = 80 };
    if (use_pty) ioctl(STDIN_FILENO, TIOCGWINSZ, &ws);

    /* Build NVC_EXEC_OPEN payload */
    uint8_t *open_buf = (uint8_t *)malloc(NVC_MAX_PAYLOAD);
    if (!open_buf) { close(fd); return 1; }
    struct nvc_exec_open_hdr oh;
    memset(&oh, 0, sizeof(oh));
    oh.exec_flags = use_pty ? NVC_EXEC_FLAG_PTY : 0U;
    oh.cols = ws.ws_col ? ws.ws_col : 80;
    oh.rows = ws.ws_row ? ws.ws_row : 24;
    oh.argc = (uint16_t)(argc - cmd_idx);
    oh.envc = (uint16_t)nenvs;
    oh.cwd_len = (uint32_t)(strlen(cur_cwd) + 1);

    size_t pos = sizeof(oh);
    if (pos + oh.cwd_len >= NVC_MAX_PAYLOAD) { free(open_buf); close(fd); return 2; }
    memcpy(open_buf + pos, cur_cwd, oh.cwd_len);
    pos += oh.cwd_len;

    for (int i = cmd_idx; i < argc; i++) {
        size_t l = strlen(argv[i]) + 1;
        if (pos + l >= NVC_MAX_PAYLOAD) { free(open_buf); close(fd); return 2; }
        memcpy(open_buf + pos, argv[i], l);
        pos += l;
    }
    for (int i = 0; i < nenvs; i++) {
        size_t l = strlen(envs[i]) + 1;
        if (pos + l >= NVC_MAX_PAYLOAD) { free(open_buf); close(fd); return 2; }
        memcpy(open_buf + pos, envs[i], l);
        pos += l;
    }
    memcpy(open_buf, &oh, sizeof(oh));

    if (send_frame(fd, NVC_EXEC_OPEN, 0, open_buf, (uint32_t)pos) != 0) {
        free(open_buf);
        close(fd);
        return 1;
    }
    free(open_buf);

    /* Read NVC_EXEC_OPEN_ACK */
    struct nvc_frame_hdr rh;
    struct nvc_exec_open_ack oack;
    if (read_all(fd, &rh, sizeof(rh)) != 0 || rh.type != NVC_EXEC_OPEN_ACK ||
        rh.payload_len < sizeof(oack) || read_all(fd, &oack, sizeof(oack)) != 0) {
        fprintf(stderr, "[nvgpu-exec] Handshake failed\n");
        close(fd);
        return 1;
    }
    if (oack.status != 0) {
        fprintf(stderr, "[nvgpu-exec] Remote exec failed: %s\n", strerror(-oack.status));
        close(fd);
        return 1;
    }

    if (use_pty) {
        if (tcgetattr(STDIN_FILENO, &g_orig_tio) == 0) {
            struct termios raw = g_orig_tio;
            cfmakeraw(&raw);
            if (tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0) {
                g_raw_mode = true;
                atexit(restore_term);
            }
        }
        signal(SIGWINCH, on_winch);
    } else {
        signal(SIGINT, on_sig);
        signal(SIGTERM, on_sig);
    }

    uint8_t *io_buf = (uint8_t *)malloc(NVC_MAX_PAYLOAD);
    bool stdin_open = true;
    int exit_code = 1;

    for (;;) {
        if (g_winch && use_pty) {
            g_winch = 0;
            struct winsize nws;
            if (ioctl(STDIN_FILENO, TIOCGWINSZ, &nws) == 0) {
                struct nvc_exec_resize rz = { .cols = nws.ws_col, .rows = nws.ws_row };
                send_frame(fd, NVC_EXEC_RESIZE, 0, &rz, sizeof(rz));
            }
        }
        if (g_fwd_sig && !use_pty) {
            struct nvc_exec_signal sg = { .signo = (int32_t)g_fwd_sig };
            g_fwd_sig = 0;
            send_frame(fd, NVC_EXEC_SIGNAL, 0, &sg, sizeof(sg));
        }

        struct pollfd pfds[2];
        int nfds = 0;
        int sock_i = nfds++;
        pfds[sock_i].fd = fd;
        pfds[sock_i].events = POLLIN;
        int in_i = -1;
        if (stdin_open) {
            in_i = nfds++;
            pfds[in_i].fd = STDIN_FILENO;
            pfds[in_i].events = POLLIN;
        }

        int pr = poll(pfds, (nfds_t)nfds, 100);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }

        if (in_i >= 0 && (pfds[in_i].revents & (POLLIN | POLLHUP | POLLERR))) {
            ssize_t n = read(STDIN_FILENO, io_buf, 16384);
            if (n > 0) {
                if (send_frame(fd, NVC_EXEC_DATA, 0, io_buf, (uint32_t)n) != 0) break;
            } else {
                stdin_open = false;
                if (!use_pty) send_frame(fd, NVC_EXEC_EOF, 0, NULL, 0);
            }
        }

        if (pfds[sock_i].revents & (POLLIN | POLLHUP | POLLERR)) {
            struct nvc_frame_hdr fh;
            if (read_all(fd, &fh, sizeof(fh)) != 0) break;
            if (fh.magic != NVC_MAGIC || fh.payload_len > NVC_MAX_PAYLOAD) break;
            if (fh.payload_len > 0 && read_all(fd, io_buf, fh.payload_len) != 0) break;
            if (fh.type == NVC_EXEC_DATA) {
                int out_fd = (fh.flags & 1U) ? STDERR_FILENO : STDOUT_FILENO;
                (void)write_all(out_fd, io_buf, fh.payload_len);
            } else if (fh.type == NVC_EXEC_EXIT) {
                if (fh.payload_len >= sizeof(struct nvc_exec_exit)) {
                    struct nvc_exec_exit ex;
                    memcpy(&ex, io_buf, sizeof(ex));
                    exit_code = ex.exit_code;
                }
                break;
            }
        }
    }

    restore_term();
    free(io_buf);
    close(fd);
    return exit_code;
}
