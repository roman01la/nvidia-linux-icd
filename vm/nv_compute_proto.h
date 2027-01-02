#ifndef NV_COMPUTE_PROTO_H
#define NV_COMPUTE_PROTO_H

#include <stdint.h>

#define NVC_MAGIC           0x4E564331U /* 'NVC1' */
#define NVC_VERSION         1U
#define NVC_MAX_PAYLOAD     (64U * 1024U)
#define NVC_DEFAULT_SOCK    "/tmp/nvgpu_compute.sock"
#define NVC_GUEST_PROXY_PORT 18080U

enum nvc_msg_type {
    NVC_HELLO         = 1,  /* guest -> host (or client -> host status query) */
    NVC_HELLO_ACK     = 2,  /* host -> guest (config: share path) / host -> client status */
    NVC_EXEC_OPEN     = 3,  /* host/client -> guest: spawn command */
    NVC_EXEC_OPEN_ACK = 4,  /* guest -> host/client: pid / error */
    NVC_EXEC_DATA     = 5,  /* bidirectional: flags=0 stdin/stdout, flags=1 stderr */
    NVC_EXEC_RESIZE   = 6,  /* host/client -> guest: cols/rows */
    NVC_EXEC_SIGNAL   = 7,  /* host/client -> guest: signo */
    NVC_EXEC_EOF      = 8,  /* host/client -> guest: close child stdin */
    NVC_EXEC_EXIT     = 9,  /* guest -> host/client: exit_code/term_sig */

    /* Bidirectional TCP stream tunneling:
     * - stream_id bit 31 = 0: host -> guest localhost port forward (ComfyUI/Jupyter/vLLM)
     * - stream_id bit 31 = 1: guest -> host outbound TCP (HTTP CONNECT proxy for uv/pip/HF) */
    NVC_TCP_OPEN      = 10,
    NVC_TCP_OPEN_ACK  = 11,
    NVC_TCP_DATA      = 12,
    NVC_TCP_CLOSE     = 13,

    NVC_SHUTDOWN      = 14, /* host -> guest: stop children, sync, umount /opt/nvgpu */
    NVC_SHUTDOWN_ACK  = 15, /* guest -> host: safe to halt VM */
};

#define NVC_STREAM_GUEST_BIT  0x80000000U

struct nvc_frame_hdr {
    uint32_t magic;
    uint16_t type;
    uint16_t flags;
    uint32_t stream_id;
    uint32_t payload_len;
} __attribute__((packed));

/* NVC_HELLO (guest -> host): reports ready state + mount status */
struct nvc_hello_msg {
    uint32_t version;
    uint32_t flags; /* bit 0: disk_mounted (/opt/nvgpu), bit 1: share_mounted (/mnt/host) */
    uint64_t mem_total_kb;
    uint32_t num_cpus;
    uint32_t reserved;
} __attribute__((packed));

/* NVC_HELLO_ACK (host -> guest): tells guest the host home path to symlink to /mnt/host */
struct nvc_hello_ack_msg {
    uint32_t version;
    uint32_t flags;
    uint32_t proxy_port;       /* guest localhost HTTP proxy port (18080) */
    uint32_t reserved;
    char     share_guest_path[256]; /* e.g. "/Users/romanliutikov" */
    char     guest_home_info[128];  /* status summary when returned to CLI --status */
} __attribute__((packed));

/* NVC_EXEC_OPEN payload:
 *   struct nvc_exec_open_hdr + cwd (NUL) + argc * arg (NUL) + envc * "K=V" (NUL) */
#define NVC_EXEC_FLAG_PTY   (1U << 0)

struct nvc_exec_open_hdr {
    uint32_t exec_flags;
    uint16_t cols;
    uint16_t rows;
    uint16_t argc;
    uint16_t envc;
    uint32_t cwd_len; /* bytes including NUL */
} __attribute__((packed));

struct nvc_exec_open_ack {
    int32_t  status; /* 0 on success, -errno on failure */
    int32_t  pid;
} __attribute__((packed));

struct nvc_exec_resize {
    uint16_t cols;
    uint16_t rows;
} __attribute__((packed));

struct nvc_exec_signal {
    int32_t signo;
} __attribute__((packed));

struct nvc_exec_exit {
    int32_t exit_code;
    int32_t term_sig;
} __attribute__((packed));

struct nvc_tcp_open {
    uint16_t port;
    uint16_t reserved;
    char     host[256]; /* NUL-terminated hostname or IPv4/IPv6 literal */
} __attribute__((packed));

struct nvc_tcp_open_ack {
    int32_t status; /* 0 on success, -errno on failure */
} __attribute__((packed));

#endif /* NV_COMPUTE_PROTO_H */
