/*
 * nv_vm_daemon.c — Host macOS AF_UNIX NVK_VKD relay daemon integrated into nv-vm.
 *
 * Bridges Wine x86_64 vk_thunk_client.c (AF_UNIX NVK_VKD_* + SCM_RIGHTS shm FDs)
 * directly to guest Linux nvidia-vkd over zero-copy hv_vm_map memory:
 *   - 0x4_0000_0000 (63 MiB): 8 concurrent lock-free RPC channels + 24 MiB big buf
 *   - 0x4_03F0_0000 (65 MiB): g_ring_fd (exact 64.25 MiB SPSC command ring slab)
 *   - 0x8000_0000 (2016 MiB): g_ram_fd (exact 1:1 DART RAM holding zero-copy CMA slabs)
 *   - Direct macOS ARM64 libvkd3d_shader_arm64.dylib offload for DXIL -> SPIR-V
 */

#include "nv_vm_daemon.h"
#include "nv_bridge_proto.h"
#include "vk_thunk_proto.h"
#include "vk_thunk_ring.h"

#include <Hypervisor/Hypervisor.h>
#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <libgen.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <os/os_sync_wait_on_address.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

typedef int (*pfn_vkd3d_compile_host)(const uint8_t *, uint32_t, uint8_t **, uint32_t *);

static char                       g_sock_path[256] = {0};
static int                        g_listen_fd = -1;
static int                        g_ram_fd = -1;
static int                        g_ctrl_fd = -1;
static int                        g_ring_fd = -1;
static uint8_t                   *g_ctrl_shm = NULL;
static uint8_t                   *g_ring_shm = NULL;
static struct nv_bridge_ctrl_hdr *g_ctrl = NULL;
static bool                       g_mapped_s2 = false;
static volatile bool              g_daemon_stop = false;

static pthread_t                  g_accept_thread;
static bool                       g_accept_started = false;

/* Shared atomic channel pool (0..7 via g_ctrl->chan_mask) + response condvar */
static pthread_mutex_t            g_big_mtx = PTHREAD_MUTEX_INITIALIZER;

static pthread_mutex_t            g_resp_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t             g_resp_cond = PTHREAD_COND_INITIALIZER;
static uint64_t                   g_kick_seq = 0;

/* Session tracking (mirrors nvk_vkd.c multi-socket sessions!) */
#define MAX_SESSIONS 512
struct host_sess {
    uint64_t sid;
    int      refs;
};
static pthread_mutex_t            g_sess_mtx = PTHREAD_MUTEX_INITIALIZER;
static uint64_t                   g_next_sid = 1;
static struct host_sess           g_sessions[MAX_SESSIONS];

/* Active client sockets for clean drain on shutdown */
#define MAX_CLIENTS 1024
static pthread_mutex_t            g_cli_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t             g_cli_cond = PTHREAD_COND_INITIALIZER;
static int                        g_cli_socks[MAX_CLIENTS];
static int                        g_cli_cnt = 0;

/* Optional native macOS ARM64 vkd3d-shader DXIL -> SPIR-V compiler */
static void                      *g_vkd3d_lib = NULL;
static pfn_vkd3d_compile_host     g_vkd3d_dxil = NULL;
static pfn_vkd3d_compile_host     g_vkd3d_dxil_export = NULL;

_Static_assert(sizeof(struct nv_bridge_ctrl_hdr) == sizeof(struct nvk_vkd_direct_ctrl_hdr), "direct ctrl hdr size mismatch");
_Static_assert(offsetof(struct nv_bridge_ctrl_hdr, host_stop) == 12, "host_stop offset mismatch");
_Static_assert(offsetof(struct nv_bridge_ctrl_hdr, chan_mask) == offsetof(struct nvk_vkd_direct_ctrl_hdr, chan_mask), "chan_mask offset mismatch");
_Static_assert(offsetof(struct nv_bridge_ctrl_hdr, guest_wake_mask) == 40, "guest_wake_mask offset mismatch");
_Static_assert(offsetof(struct nv_bridge_ctrl_hdr, guest_wake_mask) == offsetof(struct nvk_vkd_direct_ctrl_hdr, guest_wake_mask), "direct guest_wake_mask offset mismatch");
_Static_assert(sizeof(struct nv_bridge_chan_hdr) == sizeof(struct nvk_vkd_direct_chan_hdr), "direct chan hdr size mismatch");
_Static_assert(offsetof(struct nv_bridge_chan_hdr, host_sleeping) == offsetof(struct nvk_vkd_direct_chan_hdr, host_sleeping), "host_sleeping offset mismatch");

static void load_vkd3d_shader_lib(void) {
    const char *env = getenv("NVK_VKD_VKD3D_SHADER_LIB");
    if (env && strcmp(env, "/nonexistent") == 0) return;
    char rel_buf[PATH_MAX] = {0};
    char exe_buf[PATH_MAX] = {0};
    uint32_t exe_sz = sizeof(exe_buf);
    if (_NSGetExecutablePath(exe_buf, &exe_sz) == 0) {
        char real_exe[PATH_MAX] = {0};
        const char *ep = realpath(exe_buf, real_exe) ? real_exe : exe_buf;
        char dir_tmp[PATH_MAX];
        snprintf(dir_tmp, sizeof(dir_tmp), "%s", ep);
        char *bdir = dirname(dir_tmp);
        snprintf(rel_buf, sizeof(rel_buf), "%s/../../win-stack/vkd3d-arm64-offload/build/libvkd3d_shader_arm64.dylib", bdir);
    }
    const char *candidates[] = {
        env,
        rel_buf[0] ? rel_buf : NULL,
        "../win-stack/vkd3d-arm64-offload/build/libvkd3d_shader_arm64.dylib",
    };
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
        if (!candidates[i] || !candidates[i][0]) continue;
        g_vkd3d_lib = dlopen(candidates[i], RTLD_NOW);
        if (g_vkd3d_lib) {
            g_vkd3d_dxil = (pfn_vkd3d_compile_host)dlsym(g_vkd3d_lib, "vkd3d_arm64_host_compile_dxil");
            g_vkd3d_dxil_export = (pfn_vkd3d_compile_host)dlsym(g_vkd3d_lib, "vkd3d_arm64_host_compile_dxil_export");
            if (!g_vkd3d_dxil) g_vkd3d_dxil = (pfn_vkd3d_compile_host)dlsym(g_vkd3d_lib, "vkd3d_arm64_compile_dxil");
            if (g_vkd3d_dxil) {
                fprintf(stderr, "[nv-vm-daemon] Loaded native ARM64 vkd3d-shader: %s\n", candidates[i]);
                return;
            }
            dlclose(g_vkd3d_lib);
            g_vkd3d_lib = NULL;
        }
    }
}

static volatile uint32_t g_spi_pending = 0;

static void kick_guest_irq(void) {
    if (__atomic_exchange_n(&g_spi_pending, 1U, __ATOMIC_SEQ_CST) == 0) {
        hv_gic_set_spi(NVBRIDGE_SPI, true);
    }
}

void nv_daemon_on_irq_ack(void) {
    __atomic_store_n(&g_spi_pending, 0U, __ATOMIC_SEQ_CST);
    hv_gic_set_spi(NVBRIDGE_SPI, false);
}

void nv_daemon_on_guest_kick(uint32_t code) {
    if (code == 0x300U && g_ctrl_shm) {
        os_sync_wake_by_address_all(g_ctrl_shm + NV_BRIDGE_SEM_EPOCH_OFF, sizeof(uint32_t),
                                    OS_SYNC_WAKE_BY_ADDRESS_SHARED);
        return;
    }
    if ((code & 0x100U) && g_ring_shm) {
        uint32_t slot = code & 0xFFU;
        if (slot < NVK_VKD_TOTAL_RING_SLOTS) {
            struct nvk_vkd_ring_view v = nvk_vkd_ring_slot_view(g_ring_shm, slot);
            os_sync_wake_by_address_all(&v.hdr->read_pos, sizeof(uint32_t),
                                        OS_SYNC_WAKE_BY_ADDRESS_SHARED);
        }
        return;
    }
    if ((code & 0x200U) && g_ctrl_shm) {
        uint32_t cid = code & 0xFFU;
        if (cid < NV_BRIDGE_NUM_CHANS) {
            struct nv_bridge_chan_hdr *ch =
                (struct nv_bridge_chan_hdr *)(g_ctrl_shm + NV_BRIDGE_CHAN_OFF + (size_t)cid * NV_BRIDGE_CHAN_STRIDE);
            os_sync_wake_by_address_all((void *)&ch->state, sizeof(uint32_t),
                                        OS_SYNC_WAKE_BY_ADDRESS_SHARED);
            if (cid != 0) return;
        }
    }
    pthread_mutex_lock(&g_resp_mtx);
    g_kick_seq++;
    pthread_cond_broadcast(&g_resp_cond);
    pthread_mutex_unlock(&g_resp_mtx);
}

static uint64_t sess_create(void) {
    pthread_mutex_lock(&g_sess_mtx);
    uint64_t sid = g_next_sid++;
    if (sid == 0) sid = g_next_sid++;
    for (int i = 0; i < MAX_SESSIONS; i++) {
        if (g_sessions[i].sid == 0) {
            g_sessions[i].sid = sid;
            g_sessions[i].refs = 1;
            break;
        }
    }
    pthread_mutex_unlock(&g_sess_mtx);
    return sid;
}

static bool sess_join(uint64_t sid) {
    if (sid == 0) return false;
    bool ok = false;
    pthread_mutex_lock(&g_sess_mtx);
    for (int i = 0; i < MAX_SESSIONS; i++) {
        if (g_sessions[i].sid == sid) {
            g_sessions[i].refs++;
            ok = true;
            break;
        }
    }
    pthread_mutex_unlock(&g_sess_mtx);
    return ok;
}

static bool sess_release_is_last(uint64_t sid) {
    if (sid == 0) return false;
    bool last = false;
    pthread_mutex_lock(&g_sess_mtx);
    for (int i = 0; i < MAX_SESSIONS; i++) {
        if (g_sessions[i].sid == sid) {
            if (--g_sessions[i].refs <= 0) {
                g_sessions[i].sid = 0;
                g_sessions[i].refs = 0;
                last = true;
            }
            break;
        }
    }
    pthread_mutex_unlock(&g_sess_mtx);
    return last;
}

static void reclaim_leaked_channels(uint64_t sid, bool reclaim_all) {
    if (!g_ctrl_shm || !g_ctrl) return;
    uint32_t mask = __atomic_load_n(&g_ctrl->chan_mask, __ATOMIC_ACQUIRE);
    for (uint32_t cid = 1; cid < NV_BRIDGE_NUM_CHANS; cid++) {
        if (!(mask & (1U << cid))) continue;
        struct nv_bridge_chan_hdr *ch =
            (struct nv_bridge_chan_hdr *)(g_ctrl_shm + NV_BRIDGE_CHAN_OFF + (size_t)cid * NV_BRIDGE_CHAN_STRIDE);
        if (!reclaim_all && ch->session_id != sid) continue;
        /* Wait briefly if guest is still finishing an in-flight RPC on this slot */
        for (int w = 0; w < 200; w++) {
            uint32_t st = __atomic_load_n(&ch->state, __ATOMIC_ACQUIRE);
            if (st != NV_CHAN_REQ_READY) break;
            usleep(5000);
        }
        if (__atomic_load_n(&ch->state, __ATOMIC_ACQUIRE) != NV_CHAN_REQ_READY) {
            __atomic_store_n(&ch->state, NV_CHAN_IDLE, __ATOMIC_RELEASE);
            __atomic_fetch_and(&g_ctrl->chan_mask, ~(1U << cid), __ATOMIC_RELEASE);
        }
    }
}

static int bridge_rpc(uint32_t op, uint64_t sid,
                      const uint8_t *req_data, uint32_t req_len,
                      uint8_t **out_resp, uint32_t *out_resp_len,
                      int *out_send_fd) {
    if (!g_ctrl_shm || !g_ctrl) return -ENODEV;
    if (out_resp) *out_resp = NULL;
    if (out_resp_len) *out_resp_len = 0;
    if (out_send_fd) *out_send_fd = -1;

    bool use_big = (req_len > NV_BRIDGE_CHAN_MAX_PAY);
    if (req_len > NV_BRIDGE_BIG_SIZE) return -E2BIG;

    if (use_big) pthread_mutex_lock(&g_big_mtx);

    /* Acquire a free channel atomically from shared g_ctrl->chan_mask.
     * Channel 0 is exclusively reserved for host nv-vm (Wine never claims bit 0),
     * so __builtin_ctz always grabs channel 0 first and can never be starved! */
    uint32_t cid = 0;
    const uint32_t all_bits = (1U << NV_BRIDGE_NUM_CHANS) - 1U;
    for (;;) {
        uint32_t mask = __atomic_load_n(&g_ctrl->chan_mask, __ATOMIC_ACQUIRE);
        uint32_t avail = (~mask) & all_bits;
        if (avail != 0) {
            cid = (uint32_t)__builtin_ctz(avail);
            if (__atomic_compare_exchange_n(&g_ctrl->chan_mask, &mask, mask | (1U << cid),
                                            false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                break;
            }
            continue;
        }
        usleep(50);
    }

    uint8_t *slot_base = g_ctrl_shm + NV_BRIDGE_CHAN_OFF + (size_t)cid * NV_BRIDGE_CHAN_STRIDE;
    struct nv_bridge_chan_hdr *ch = (struct nv_bridge_chan_hdr *)slot_base;
    uint8_t *pay_buf = slot_base + 4096U;

    ch->op = op;
    ch->session_id = sid;
    ch->req_len = req_len;
    ch->resp_len = 0;
    ch->status = 0;
    ch->use_big = use_big ? 1U : 0U;
    ch->resp_fd_kind = NV_BRIDGE_FD_NONE;
    if (req_len > 0 && req_data) {
        memcpy(use_big ? (g_ctrl_shm + NV_BRIDGE_BIG_OFF) : pay_buf, req_data, req_len);
    }

    __atomic_store_n(&ch->state, NV_CHAN_REQ_READY, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&ch->guest_sleeping, __ATOMIC_SEQ_CST)) {
        __atomic_fetch_or(&g_ctrl->guest_wake_mask, 1U << cid, __ATOMIC_SEQ_CST);
        kick_guest_irq();
    }

    /* Hybrid adaptive spin (~100 us) + condvar wait with zero-doorbell fast path */
    uint64_t t0 = 0;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(t0));
    const uint64_t start_ticks = t0;
    const uint64_t spin_ticks = 2400ULL; /* ~100 us @ 24 MHz */
    const uint64_t stop_timeout_ticks = 5ULL * 24000000ULL; /* 5s safety cap during shutdown */
    while (__atomic_load_n(&ch->state, __ATOMIC_ACQUIRE) != NV_CHAN_RESP_READY) {
        uint64_t now = 0;
        __asm__ volatile("mrs %0, cntvct_el0" : "=r"(now));
        if (g_daemon_stop) {
            if (op != NV_BRIDGE_OP_SHUTDOWN &&
                op != NV_BRIDGE_OP_CLIENT_CLOSE && op != NV_BRIDGE_OP_CACHE_GET) {
                break;
            }
            if ((now - start_ticks) > stop_timeout_ticks) {
                fprintf(stderr, "[nv-vm-daemon] bridge_rpc op=0x%x timed out during shutdown\n", op);
                break;
            }
        }
        if ((now - t0) < spin_ticks) {
            __asm__ volatile("yield" ::: "memory");
        } else {
            pthread_mutex_lock(&g_resp_mtx);
            uint64_t seq = g_kick_seq;
            __atomic_store_n(&ch->host_sleeping, 1U, __ATOMIC_SEQ_CST);
            if (__atomic_load_n(&ch->state, __ATOMIC_SEQ_CST) != NV_CHAN_RESP_READY) {
                struct timespec ts;
                clock_gettime(CLOCK_REALTIME, &ts);
                ts.tv_nsec += 5000000; /* 5 ms */
                if (ts.tv_nsec >= 1000000000) { ts.tv_sec++; ts.tv_nsec -= 1000000000; }
                if (g_kick_seq == seq) {
                    pthread_cond_timedwait(&g_resp_cond, &g_resp_mtx, &ts);
                }
            }
            __atomic_store_n(&ch->host_sleeping, 0U, __ATOMIC_RELEASE);
            pthread_mutex_unlock(&g_resp_mtx);
            __asm__ volatile("mrs %0, cntvct_el0" : "=r"(t0));
        }
    }

    int status = -EIO;
    if (__atomic_load_n(&ch->state, __ATOMIC_ACQUIRE) == NV_CHAN_RESP_READY) {
        status = ch->status;
        uint32_t rlen = ch->resp_len;
        const uint8_t *rsrc = ch->use_big ? (g_ctrl_shm + NV_BRIDGE_BIG_OFF) : pay_buf;
        if (rlen > 0 && out_resp) {
            uint8_t *copy = (uint8_t *)malloc(rlen);
            if (copy) {
                memcpy(copy, rsrc, rlen);
                *out_resp = copy;
                if (out_resp_len) *out_resp_len = rlen;
            } else {
                status = -ENOMEM;
            }
        }
        if (out_send_fd) {
            if (ch->resp_fd_kind == NV_BRIDGE_FD_RING && g_ring_fd >= 0) {
                *out_send_fd = dup(g_ring_fd);
            } else if (ch->resp_fd_kind == NV_BRIDGE_FD_RAM && g_ram_fd >= 0) {
                *out_send_fd = dup(g_ram_fd);
            }
        }
    }

    __atomic_store_n(&ch->state, NV_CHAN_IDLE, __ATOMIC_RELEASE);
    __atomic_fetch_and(&g_ctrl->chan_mask, ~(1U << cid), __ATOMIC_RELEASE);

    if (use_big) pthread_mutex_unlock(&g_big_mtx);
    return status;
}

/* ============================================================================
 * Host <-> Guest Persistent Per-Game NVIDIA GLCache Sync
 * (~/.cache/nvidia-linux-icd/glcache_<slug>.pack)
 * ============================================================================ */
static pthread_mutex_t g_glcache_mtx = PTHREAD_MUTEX_INITIALIZER;
static char            g_active_glcache_path[512] = {0};
static bool            g_glcache_loaded = false;
static bool            g_glcache_restore_ok = true;

static void glcache_ensure_dir(char *dir_out, size_t dir_sz) {
    const char *home = getenv("HOME");
    if (!home || !home[0]) home = "/tmp";
    char cdir[512];
    snprintf(cdir, sizeof(cdir), "%s/.cache", home);
    mkdir(cdir, 0755);
    snprintf(dir_out, dir_sz, "%s/.cache/nvidia-linux-icd", home);
    mkdir(dir_out, 0755);
}

static bool glcache_slugify(const char *src, char *out, size_t out_sz) {
    size_t j = 0;
    bool prev_us = true;
    for (size_t i = 0; src && src[i] && j + 1 < out_sz && j < 80; i++) {
        unsigned char c = (unsigned char)src[i];
        if (isalnum(c)) {
            out[j++] = (char)tolower(c);
            prev_us = false;
        } else if (!prev_us && j + 1 < out_sz && j < 80) {
            out[j++] = '_';
            prev_us = true;
        }
    }
    while (j > 0 && out[j - 1] == '_') j--;
    out[j] = '\0';
    return j > 0;
}

static bool glcache_is_helper_exe(const char *base_lower) {
    static const char *const k_ignore[] = {
        "steam.exe", "steamwebhelper.exe", "steamservice.exe", "steamerrorreporter.exe",
        "services.exe", "explorer.exe", "plugplay.exe", "svchost.exe", "rpcss.exe",
        "winedevice.exe", "conhost.exe", "rundll32.exe", "reg.exe", "cmd.exe",
        "crashreporter.exe", "redengineerrorreporter.exe", "crs-handler.exe",
        "redprelauncher.exe", "ueprereqsetup_x64.exe", "vc_redist.x64.exe",
        "wineboot.exe", "winemenubuilder.exe", "start.exe",
    };
    for (size_t i = 0; i < sizeof(k_ignore) / sizeof(k_ignore[0]); i++) {
        if (strcmp(base_lower, k_ignore[i]) == 0) return true;
    }
    return false;
}

static bool glcache_derive_from_exe(const char *exe_path, char *out, size_t out_sz) {
    if (!exe_path || !exe_path[0]) return false;
    char norm[1024];
    size_t n = 0;
    for (; exe_path[n] && n + 1 < sizeof(norm); n++)
        norm[n] = (exe_path[n] == '\\') ? '/' : exe_path[n];
    norm[n] = '\0';

    const char *base = strrchr(norm, '/');
    base = base ? base + 1 : norm;
    char base_low[256];
    size_t bl = 0;
    for (; base[bl] && bl + 1 < sizeof(base_low); bl++)
        base_low[bl] = (char)tolower((unsigned char)base[bl]);
    base_low[bl] = '\0';
    if (!base_low[0] || glcache_is_helper_exe(base_low)) return false;

    /* Prefer steamapps/common/<InstallDir>/ so direct .exe and --steam-app match */
    char norm_low[1024];
    for (size_t i = 0; i <= n; i++)
        norm_low[i] = (char)tolower((unsigned char)norm[i]);
    char name_src[256] = {0};
    const char *sc = strstr(norm_low, "steamapps/common/");
    if (sc) {
        size_t off = (size_t)(sc - norm_low) + strlen("steamapps/common/");
        const char *seg = norm + off;
        const char *sl = strchr(seg, '/');
        if (sl && sl > seg) {
            size_t len = (size_t)(sl - seg);
            if (len >= sizeof(name_src)) len = sizeof(name_src) - 1;
            memcpy(name_src, seg, len);
            name_src[len] = '\0';
        }
    }
    if (!name_src[0]) {
        snprintf(name_src, sizeof(name_src), "%s", base);
        size_t nl = strlen(name_src);
        if (nl > 4 && strcasecmp(name_src + nl - 4, ".exe") == 0)
            name_src[nl - 4] = '\0';
    }
    char slug[96];
    if (!glcache_slugify(name_src, slug, sizeof(slug))) return false;
    char dir[512];
    glcache_ensure_dir(dir, sizeof(dir));
    snprintf(out, out_sz, "%s/glcache_%s.pack", dir, slug);
    return true;
}

static bool glcache_auto_enabled(void) {
    const char *env = getenv("NV_GLCACHE_FILE");
    const char *auto_env = getenv("NV_GLCACHE_AUTO");
    if (auto_env && strcmp(auto_env, "1") == 0) return true;
    return !(env && env[0]);
}

static void sync_glcache_to_guest(const char *path) {
    if (!path || !path[0]) return;
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        g_glcache_restore_ok = true;
        fprintf(stderr, "[nv-vm-daemon] No existing shader cache yet (%s) — starting cold\n", path);
        return;
    }
    fseeko(fp, 0, SEEK_END);
    off_t fsz = ftello(fp);
    fseeko(fp, 0, SEEK_SET);
    if (fsz <= 8) { fclose(fp); g_glcache_restore_ok = true; return; }

    const uint32_t chunk_max = (NV_BRIDGE_BIG_SIZE > (1U << 20)) ? (NV_BRIDGE_BIG_SIZE - (1U << 20)) : (16U << 20);
    uint8_t *buf = (uint8_t *)malloc(sizeof(struct nv_bridge_cache_hdr) + chunk_max);
    if (!buf) { fclose(fp); g_glcache_restore_ok = false; return; }

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    uint64_t off = 0;
    bool ok = true;
    while (off < (uint64_t)fsz) {
        if (g_daemon_stop) { ok = false; break; }
        uint64_t rem64 = (uint64_t)fsz - off;
        uint32_t n = (rem64 > (uint64_t)chunk_max) ? chunk_max : (uint32_t)rem64;
        if (n == 0) { ok = false; break; }
        if (fread(buf + sizeof(struct nv_bridge_cache_hdr), 1, n, fp) != n) { ok = false; break; }
        struct nv_bridge_cache_hdr chdr = {
            .offset = off,
            .length = n,
            .flags = (off == 0 ? 1U : 0U) | ((off + n >= (uint64_t)fsz) ? 2U : 0U),
        };
        memcpy(buf, &chdr, sizeof(chdr));
        int st = bridge_rpc(NV_BRIDGE_OP_CACHE_PUT, 0, buf, (uint32_t)(sizeof(chdr) + n), NULL, NULL, NULL);
        if (st != 0) { ok = false; break; }
        off += n;
    }
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double ms = (double)(ts1.tv_sec - ts0.tv_sec) * 1000.0 + (double)(ts1.tv_nsec - ts0.tv_nsec) / 1e6;
    free(buf);
    fclose(fp);
    g_glcache_restore_ok = ok;
    fprintf(stderr, "[nv-vm-daemon] Restored NVIDIA GLCache to guest (%s: %.2f MiB in %.0f ms, %s)\n",
            path, (double)fsz / (1024.0 * 1024.0), ms, ok ? "OK" : "FAILED");
}

static void sync_glcache_from_guest(const char *path) {
    if (!path || !path[0]) return;
    if (!g_glcache_restore_ok) {
        fprintf(stderr, "[nv-vm-daemon] Skipping GLCache save (restore was incomplete)\n");
        return;
    }
    if (!g_ctrl || __atomic_load_n(&g_ctrl->guest_ready, __ATOMIC_ACQUIRE) == 0) return;
    char tmp_path[544];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);

    const uint32_t chunk_max = (NV_BRIDGE_BIG_SIZE > (1U << 20)) ? (NV_BRIDGE_BIG_SIZE - (1U << 20)) : (16U << 20);
    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    FILE *fp = NULL;
    uint64_t off = 0;
    bool ok = false;
    for (;;) {
        struct nv_bridge_cache_hdr req = { .offset = off, .length = chunk_max, .flags = 0 };
        uint8_t *resp = NULL;
        uint32_t rlen = 0;
        int st = bridge_rpc(NV_BRIDGE_OP_CACHE_GET, 0, (const uint8_t *)&req, sizeof(req), &resp, &rlen, NULL);
        if (st != 0 || !resp || rlen < sizeof(struct nv_bridge_cache_hdr)) {
            free(resp);
            break;
        }
        struct nv_bridge_cache_hdr rh;
        memcpy(&rh, resp, sizeof(rh));
        uint32_t pay = rlen - (uint32_t)sizeof(rh);
        if (pay > 0) {
            if (!fp) {
                fp = fopen(tmp_path, "wb");
                if (!fp) { free(resp); break; }
            }
            if (fwrite(resp + sizeof(rh), 1, pay, fp) != pay) {
                free(resp);
                break;
            }
            off += pay;
        }
        free(resp);
        if (rh.flags & 2U) { ok = true; break; }
        if (pay == 0) { ok = (off > 0); break; }
    }
    if (fp) {
        fclose(fp);
        clock_gettime(CLOCK_MONOTONIC, &ts1);
        double ms = (double)(ts1.tv_sec - ts0.tv_sec) * 1000.0 + (double)(ts1.tv_nsec - ts0.tv_nsec) / 1e6;
        if (ok && off > 8) {
            rename(tmp_path, path);
            fprintf(stderr, "[nv-vm-daemon] Saved persistent NVIDIA GLCache (%s: %.2f MiB in %.0f ms)\n",
                    path, (double)off / (1024.0 * 1024.0), ms);
        } else {
            unlink(tmp_path);
        }
    } else if (ok) {
        fprintf(stderr, "[nv-vm-daemon] Persistent NVIDIA GLCache unchanged — skipped re-pack (%s)\n", path);
    }
}

static void handle_set_app_cache(const uint8_t *buf, uint32_t len) {
    if (!glcache_auto_enabled() || !buf || len == 0) return;
    char exe[1024];
    size_t cpy = (len < sizeof(exe) - 1) ? len : (sizeof(exe) - 1);
    memcpy(exe, buf, cpy);
    exe[cpy] = '\0';
    char derived[512];
    if (!glcache_derive_from_exe(exe, derived, sizeof(derived))) return;

    pthread_mutex_lock(&g_glcache_mtx);
    if (strcmp(derived, g_active_glcache_path) != 0) {
        if (g_glcache_loaded && g_active_glcache_path[0]) {
            sync_glcache_from_guest(g_active_glcache_path);
            bridge_rpc(NV_BRIDGE_OP_CACHE_CLEAR, 0, NULL, 0, NULL, NULL, NULL);
        }
        snprintf(g_active_glcache_path, sizeof(g_active_glcache_path), "%s", derived);
        g_glcache_restore_ok = true;
        g_glcache_loaded = true;
        sync_glcache_to_guest(g_active_glcache_path);
    }
    pthread_mutex_unlock(&g_glcache_mtx);
}

static bool cli_register(int fd) {
    pthread_mutex_lock(&g_cli_mtx);
    bool ok = !g_daemon_stop && g_cli_cnt < MAX_CLIENTS;
    if (ok) {
        g_cli_socks[g_cli_cnt++] = fd;
    } else if (!g_daemon_stop) {
        fprintf(stderr, "[nv-vm-daemon] WARN: MAX_CLIENTS (%d) reached, rejecting client fd=%d\n",
                MAX_CLIENTS, fd);
    }
    pthread_mutex_unlock(&g_cli_mtx);
    return ok;
}

static void cli_unregister(int fd) {
    pthread_mutex_lock(&g_cli_mtx);
    for (int i = 0; i < g_cli_cnt; i++) {
        if (g_cli_socks[i] == fd) {
            g_cli_socks[i] = g_cli_socks[--g_cli_cnt];
            close(fd);
            break;
        }
    }
    if (g_cli_cnt == 0) pthread_cond_broadcast(&g_cli_cond);
    pthread_mutex_unlock(&g_cli_mtx);
}

static void *client_thread_main(void *arg) {
    int fd = (int)(intptr_t)arg;
    nvk_vkd_tune_sock(fd);
    uint64_t sid = 0;
    uint8_t *buf = NULL;
    uint32_t buf_cap = 0;

    for (;;) {
        struct nvk_vkd_hdr hdr;
        if (nvk_vkd_recv_hdr(fd, &hdr, NULL) != 0) break;
        if (hdr.payload_len > buf_cap) {
            buf_cap = hdr.payload_len;
            buf = (uint8_t *)realloc(buf, buf_cap);
            if (!buf) break;
        }
        if (hdr.payload_len > 0 && nvk_vkd_recv_exact(fd, buf, hdr.payload_len, NULL) != 0) break;

        switch (hdr.op) {
        case NVK_VKD_OP_PING: {
            struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, NVK_VKD_OP_PING, 0, 0 };
            nvk_vkd_send_msg(fd, &rh, NULL, -1);
            break;
        }
        case NVK_VKD_OP_HELLO: {
            if (sid == 0) sid = sess_create();
            struct nvk_vkd_hello_resp resp = {
                .version = NVK_VKD_PROTO_VER,
                .icd_version = 5,
                .server_is_arm64 = 1U,
                .server_translated = 0U,
                .has_host_bridge = 0U,
                .has_vkd3d_shader = g_vkd3d_dxil ? 1U : 0U,
                .session_id = sid,
            };
            struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, NVK_VKD_OP_HELLO, sizeof(resp), 0 };
            nvk_vkd_send_msg(fd, &rh, &resp, -1);
            break;
        }
        case NVK_VKD_OP_JOIN_SESSION: {
            int st = -EINVAL;
            if (hdr.payload_len == sizeof(struct nvk_vkd_join_req)) {
                struct nvk_vkd_join_req jr;
                memcpy(&jr, buf, sizeof(jr));
                if (sess_join(jr.session_id)) {
                    if (sid != 0 && sess_release_is_last(sid)) {
                        bridge_rpc(NV_BRIDGE_OP_CLIENT_CLOSE, sid, NULL, 0, NULL, NULL, NULL);
                    }
                    sid = jr.session_id;
                    st = 0;
                } else {
                    st = -ENOENT;
                }
            }
            struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, NVK_VKD_OP_JOIN_SESSION, 0, st };
            nvk_vkd_send_msg(fd, &rh, NULL, -1);
            break;
        }
        case NVK_VKD_OP_SETUP_DIRECT_BRIDGE: {
            struct nvk_vkd_direct_bridge_resp dresp = {
                .ctrl_size   = NV_BRIDGE_CTRL_SIZE,
                .num_chans   = NV_BRIDGE_NUM_CHANS,
                .chan_off    = NV_BRIDGE_CHAN_OFF,
                .chan_stride = NV_BRIDGE_CHAN_STRIDE,
                .max_pay     = NV_BRIDGE_CHAN_MAX_PAY,
                .big_off     = NV_BRIDGE_BIG_OFF,
                .big_size    = NV_BRIDGE_BIG_SIZE,
            };
            int sfd = (g_ctrl_fd >= 0) ? dup(g_ctrl_fd) : -1;
            int st = (sfd >= 0) ? 0 : -ENOTSUP;
            struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, hdr.op, st == 0 ? (uint32_t)sizeof(dresp) : 0, st };
            nvk_vkd_send_msg(fd, &rh, st == 0 ? &dresp : NULL, st == 0 ? sfd : -1);
            if (sfd >= 0) close(sfd);
            break;
        }
        case NVK_VKD_OP_WAKE_GUEST: {
            kick_guest_irq();
            if (hdr.status == 0) {
                struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, hdr.op, 0, 0 };
                nvk_vkd_send_msg(fd, &rh, NULL, -1);
            }
            break;
        }
        case NVK_VKD_OP_SET_APP_CACHE: {
            handle_set_app_cache(buf, hdr.payload_len);
            struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, hdr.op, 0, 0 };
            nvk_vkd_send_msg(fd, &rh, NULL, -1);
            break;
        }
        case NVK_VKD_OP_BIND_CMD_POOL_RING:
        case NVK_VKD_OP_UNBIND_CMD_POOL_RING:
        case NVK_VKD_OP_DRAIN_RING_SYNC: {
            struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, hdr.op, 0, 0 };
            nvk_vkd_send_msg(fd, &rh, NULL, -1);
            break;
        }
        case NVK_VKD_OP_BRIDGE_QUERY_DEVICE:
        case NVK_VKD_OP_BRIDGE_DUP_SEM_POOL: {
            struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, hdr.op, 0, -ENOTSUP };
            nvk_vkd_send_msg(fd, &rh, NULL, -1);
            break;
        }
        case NVK_VKD_OP_VKD3D_COMPILE_DXIL:
        case NVK_VKD_OP_VKD3D_COMPILE_DXIL_EXPORT: {
            pfn_vkd3d_compile_host fn = (hdr.op == NVK_VKD_OP_VKD3D_COMPILE_DXIL)
                ? g_vkd3d_dxil : g_vkd3d_dxil_export;
            uint8_t *out_buf = NULL; uint32_t out_len = 0;
            int st = fn ? fn(buf, hdr.payload_len, &out_buf, &out_len) : -ENOSYS;
            struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, hdr.op, st == 0 ? out_len : 0, st };
            nvk_vkd_send_msg(fd, &rh, st == 0 ? out_buf : NULL, -1);
            free(out_buf);
            break;
        }
        case NVK_VKD_OP_SETUP_DEV_RING:
        case NVK_VKD_OP_BRIDGE_QUERY_MEM:
        case NVK_VKD_OP_VK_CALL:
        case NVK_VKD_OP_WSI_CREATE_SWAPCHAIN:
        case NVK_VKD_OP_WSI_ACQUIRE:
        case NVK_VKD_OP_WSI_PRESENT:
        case NVK_VKD_OP_WSI_DESTROY_SWAPCHAIN: {
            if (sid == 0) sid = sess_create();
            uint8_t *resp = NULL;
            uint32_t rlen = 0;
            int send_fd = -1;
            int st = bridge_rpc(hdr.op, sid, buf, hdr.payload_len, &resp, &rlen, &send_fd);
            struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, hdr.op, rlen, st };
            nvk_vkd_send_msg(fd, &rh, rlen ? resp : NULL, st == 0 ? send_fd : -1);
            if (send_fd >= 0) close(send_fd);
            free(resp);
            break;
        }
        default: {
            struct nvk_vkd_hdr rh = { NVK_VKD_MAGIC, hdr.op, 0, -ENOSYS };
            nvk_vkd_send_msg(fd, &rh, NULL, -1);
            break;
        }
        }
    }

    free(buf);
    if (sid != 0 && sess_release_is_last(sid)) {
        reclaim_leaked_channels(sid, false);
        bridge_rpc(NV_BRIDGE_OP_CLIENT_CLOSE, sid, NULL, 0, NULL, NULL, NULL);
    }
    cli_unregister(fd);
    return NULL;
}

static void *accept_thread_main(void *arg) {
    (void)arg;
    /* Wait until guest nvidia-vkd signals READY before listening on AF_UNIX */
    while (!g_daemon_stop && __atomic_load_n(&g_ctrl->guest_ready, __ATOMIC_ACQUIRE) == 0) {
        usleep(10000);
    }
    if (g_daemon_stop) return NULL;

    /* Restore host-persisted NVIDIA GLCache if explicitly configured (per-game auto
     * mode loads on NVK_VKD_OP_SET_APP_CACHE when a game starts inside Steam). */
    {
        const char *env = getenv("NV_GLCACHE_FILE");
        if (env && env[0]) {
            pthread_mutex_lock(&g_glcache_mtx);
            snprintf(g_active_glcache_path, sizeof(g_active_glcache_path), "%s", env);
            g_glcache_loaded = true;
            sync_glcache_to_guest(g_active_glcache_path);
            pthread_mutex_unlock(&g_glcache_mtx);
        }
    }

    unlink(g_sock_path);
    int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (lfd < 0) {
        fprintf(stderr, "[nv-vm-daemon] socket() failed: %s\n", strerror(errno));
        return NULL;
    }
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, g_sock_path, sizeof(addr.sun_path) - 1);
    if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(lfd, 256) != 0) {
        fprintf(stderr, "[nv-vm-daemon] bind/listen('%s') failed: %s\n", g_sock_path, strerror(errno));
        close(lfd);
        return NULL;
    }
    chmod(g_sock_path, 0600);
    g_listen_fd = lfd;
    fprintf(stderr, "[nv-vm-daemon] Listening on %s (NVIDIA 620.85.02 ARM64 Linux backend READY)\n",
            g_sock_path);

    while (!g_daemon_stop) {
        int cfd = accept(lfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (!cli_register(cfd)) {
            close(cfd);
            continue;
        }
        pthread_t th;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&th, &attr, client_thread_main, (void *)(intptr_t)cfd) != 0) {
            cli_unregister(cfd);
        }
        pthread_attr_destroy(&attr);
    }
    return NULL;
}

int nv_daemon_init(const char *sock_path, int ram_fd, uint64_t ram_base, uint64_t ram_size) {
    strncpy(g_sock_path, sock_path, sizeof(g_sock_path) - 1);
    g_ram_fd = ram_fd;
    load_vkd3d_shader_lib();

    /* 1. Control + 8 RPC channels + 24 MiB big buf (63 MiB POSIX shm @ 0x4_0000_0000)
     *    Backed by shm_open(MAP_SHARED) so Wine can map it directly for zero-AF_UNIX RPC! */
    char cname[48];
    snprintf(cname, sizeof(cname), "/nvvm_ctrl_%d", (int)getpid());
    shm_unlink(cname);
    g_ctrl_fd = shm_open(cname, O_RDWR | O_CREAT | O_EXCL, 0600);
    if (g_ctrl_fd >= 0) shm_unlink(cname);
    if (g_ctrl_fd < 0 || ftruncate(g_ctrl_fd, (off_t)NV_BRIDGE_CTRL_SIZE) != 0) {
        fprintf(stderr, "[nv-vm-daemon] shm_open(ctrl) failed: %s\n", strerror(errno));
        return -1;
    }
    g_ctrl_shm = (uint8_t *)mmap(NULL, (size_t)NV_BRIDGE_CTRL_SIZE,
                                 PROT_READ | PROT_WRITE, MAP_SHARED, g_ctrl_fd, 0);
    if (g_ctrl_shm == MAP_FAILED) { g_ctrl_shm = NULL; return -1; }
    memset(g_ctrl_shm, 0, 65536);
    g_ctrl = (struct nv_bridge_ctrl_hdr *)g_ctrl_shm;
    g_ctrl->magic = NV_BRIDGE_MAGIC;
    g_ctrl->version = NV_BRIDGE_VERSION;
    g_ctrl->ram_base = ram_base;
    g_ctrl->ram_size = ram_size;
    {
        const char *pe = getenv("NV_D3D12_PROF");
        if (pe && atoi(pe) != 0)
            g_ctrl->prof_flags = 1U;
    }
    /* Forward optional host NV_D3D12_* / VKD3D_* env vars to guest nvidia-vkd */
    {
        static const char *const k_fwd_env[] = {
            "NV_D3D12_WSI_PACK",
            "NV_D3D12_WSI_PACK_422",
            "NV_D3D12_SH_INLINE_KB",
            "NV_D3D12_SH_THREADS",
            "NV_D3D12_PROF",
            "VKD3D_CONFIG",
            "VKD3D_DEBUG",
            "VKD3D_SHADER_DEBUG",
        };
        uint8_t *eb = g_ctrl_shm + NV_BRIDGE_ENV_OFF;
        uint32_t pos = 0;
        const uint32_t cap = NV_BRIDGE_ENV_SIZE - 8U;
        for (size_t i = 0; i < sizeof(k_fwd_env) / sizeof(k_fwd_env[0]); i++) {
            const char *v = getenv(k_fwd_env[i]);
            if (!v || !v[0]) continue;
            int n = snprintf((char *)(eb + 8U + pos), cap - pos, "%s=%s", k_fwd_env[i], v);
            if (n > 0 && (uint32_t)n + 1U < cap - pos) {
                pos += (uint32_t)n + 1U;
            }
        }
        if (pos > 0) {
            if (pos < cap) eb[8U + pos] = 0;
            memcpy(eb + 4U, &pos, 4);
            uint32_t magic = NV_BRIDGE_ENV_MAGIC;
            __atomic_store_n((uint32_t *)eb, magic, __ATOMIC_RELEASE);
        }
    }

    /* 2. Exact 65 MiB POSIX shm for SPSC ring slab (0x4_03F0_0000) */
    char rname[48];
    snprintf(rname, sizeof(rname), "/nvvm_ring_%d", (int)getpid());
    shm_unlink(rname);
    g_ring_fd = shm_open(rname, O_RDWR | O_CREAT | O_EXCL, 0600);
    if (g_ring_fd >= 0) shm_unlink(rname);
    if (g_ring_fd < 0 || ftruncate(g_ring_fd, (off_t)NV_BRIDGE_RING_SIZE) != 0) {
        fprintf(stderr, "[nv-vm-daemon] shm_open(ring) failed: %s\n", strerror(errno));
        return -1;
    }
    g_ring_shm = (uint8_t *)mmap(NULL, (size_t)NV_BRIDGE_RING_SIZE,
                                 PROT_READ | PROT_WRITE, MAP_SHARED, g_ring_fd, 0);
    if (g_ring_shm == MAP_FAILED) { g_ring_shm = NULL; return -1; }

    /* 3. Map both into guest Stage-2 at NV_BRIDGE_GPA (128 MiB contiguous!) */
    hv_return_t r1 = hv_vm_map(g_ctrl_shm, NV_BRIDGE_GPA, NV_BRIDGE_CTRL_SIZE,
                               HV_MEMORY_READ | HV_MEMORY_WRITE);
    hv_return_t r2 = hv_vm_map(g_ring_shm, NV_BRIDGE_GPA + NV_BRIDGE_RING_OFF, NV_BRIDGE_RING_SIZE,
                               HV_MEMORY_READ | HV_MEMORY_WRITE);
    if (r1 != HV_SUCCESS || r2 != HV_SUCCESS) {
        fprintf(stderr, "[nv-vm-daemon] hv_vm_map(bridge) failed: r1=0x%x r2=0x%x\n",
                (unsigned)r1, (unsigned)r2);
        return -1;
    }
    g_mapped_s2 = true;

    if (pthread_create(&g_accept_thread, NULL, accept_thread_main, NULL) == 0) {
        g_accept_started = true;
    }
    return 0;
}

void nv_daemon_request_stop(void) {
    if (g_daemon_stop) return;
    g_daemon_stop = true;
    if (g_listen_fd >= 0) {
        shutdown(g_listen_fd, SHUT_RDWR);
        close(g_listen_fd);
        g_listen_fd = -1;
    }
    if (g_sock_path[0]) unlink(g_sock_path);

    /* Drain connected Wine/thunk clients BEFORE syncing GLCache & stopping guest */
    pthread_mutex_lock(&g_cli_mtx);
    for (int i = 0; i < g_cli_cnt; i++) shutdown(g_cli_socks[i], SHUT_RDWR);
    while (g_cli_cnt > 0) {
        struct timespec dl;
        clock_gettime(CLOCK_REALTIME, &dl);
        dl.tv_sec += 2;
        if (pthread_cond_timedwait(&g_cli_cond, &g_cli_mtx, &dl) == ETIMEDOUT) break;
    }
    pthread_mutex_unlock(&g_cli_mtx);

    /* Reclaim any direct-RPC channel slots leaked if Wine was SIGKILL'd mid-call */
    reclaim_leaked_channels(0, true);

    /* Pull updated NVIDIA GLCache from guest ramfs to macOS host disk! */
    pthread_mutex_lock(&g_glcache_mtx);
    if (g_glcache_loaded && g_active_glcache_path[0])
        sync_glcache_from_guest(g_active_glcache_path);
    pthread_mutex_unlock(&g_glcache_mtx);

    /* Tell guest nvidia-vkd to exit cleanly so /init runs rmmod nvidia + poweroff! */
    if (g_ctrl) {
        __atomic_store_n(&g_ctrl->host_stop, 1U, __ATOMIC_SEQ_CST);
        __atomic_fetch_or(&g_ctrl->guest_wake_mask, 0xFFFFFFFFU, __ATOMIC_SEQ_CST);
        __atomic_store_n(&g_spi_pending, 0U, __ATOMIC_SEQ_CST);
        kick_guest_irq();
    }
    pthread_mutex_lock(&g_resp_mtx);
    pthread_cond_broadcast(&g_resp_cond);
    pthread_mutex_unlock(&g_resp_mtx);
}

void nv_daemon_shutdown(void) {
    nv_daemon_request_stop();
    if (g_accept_started) {
        pthread_join(g_accept_thread, NULL);
        g_accept_started = false;
    }
    pthread_mutex_lock(&g_cli_mtx);
    int rem_cli = g_cli_cnt;
    pthread_mutex_unlock(&g_cli_mtx);
    if (g_mapped_s2) {
        hv_vm_unmap(NV_BRIDGE_GPA, NV_BRIDGE_CTRL_SIZE);
        hv_vm_unmap(NV_BRIDGE_GPA + NV_BRIDGE_RING_OFF, NV_BRIDGE_RING_SIZE);
        g_mapped_s2 = false;
    }
    if (rem_cli == 0) {
        if (g_ring_shm) { munmap(g_ring_shm, (size_t)NV_BRIDGE_RING_SIZE); g_ring_shm = NULL; }
        if (g_ring_fd >= 0) { close(g_ring_fd); g_ring_fd = -1; }
        if (g_ctrl_shm) { munmap(g_ctrl_shm, (size_t)NV_BRIDGE_CTRL_SIZE); g_ctrl_shm = NULL; g_ctrl = NULL; }
        if (g_ctrl_fd >= 0) { close(g_ctrl_fd); g_ctrl_fd = -1; }
    }
    if (g_vkd3d_lib) { dlclose(g_vkd3d_lib); g_vkd3d_lib = NULL; }
}
