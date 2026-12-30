#include "linux_shim.h"
#include "elf_loader.h"

#include <ctype.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <fenv.h>
#include <libgen.h>
#include <locale.h>
#include <malloc/malloc.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <pwd.h>
#include <sched.h>
#include <setjmp.h>
#include <signal.h>
#include <xlocale.h>
#include <spawn.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/param.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <wchar.h>
#include <wctype.h>

/* =========================================================================
 * Linux errno & global stdio/stack-guard symbols
 * ========================================================================= */
static __thread int g_linux_errno = 0;

static int darwin_to_linux_errno(int e) {
    switch (e) {
    case 0:            return 0;
    case EAGAIN:       return 11;
    case EDEADLK:      return 35;
    case ENAMETOOLONG: return 36;
    case ENOLCK:       return 37;
    case ENOSYS:       return 38;
    case ENOTEMPTY:    return 39;
    case ELOOP:        return 40;
    case ENODATA:      return 61;
    case EOVERFLOW:    return 75;
    case EOPNOTSUPP:   return 95;
    case EADDRINUSE:   return 98;
    case EADDRNOTAVAIL:return 99;
    case ECONNRESET:   return 104;
    case ENOBUFS:      return 105;
    case ETIMEDOUT:    return 110;
    case ECONNREFUSED: return 111;
    case EALREADY:     return 114;
    case EINPROGRESS:  return 115;
    default:           return e;
    }
}

static int *shim_errno_location(void) {
    return &g_linux_errno;
}

static int set_linux_err_from_darwin(void) {
    g_linux_errno = darwin_to_linux_errno(errno);
    return -1;
}

static FILE *g_shim_stdin  = NULL;
static FILE *g_shim_stdout = NULL;
static FILE *g_shim_stderr = NULL;
static uintptr_t g_shim_stack_chk_guard = 0x595e9fbd94fda766ULL;

/* =========================================================================
 * Stats & pluggable RM handlers
 * ========================================================================= */
static nv_ioctl_handler_fn g_ioctl_handler = NULL;
static nv_mmap_handler_fn  g_mmap_handler  = NULL;
static nv_shim_stats_t     g_stats         = {0};

void nv_linux_shim_init(void) {
    g_shim_stdin  = stdin;
    g_shim_stdout = stdout;
    g_shim_stderr = stderr;
}

void nv_linux_shim_set_handlers(nv_ioctl_handler_fn ioctl_fn,
                                nv_mmap_handler_fn mmap_fn) {
    g_ioctl_handler = ioctl_fn;
    g_mmap_handler  = mmap_fn;
}

void nv_linux_shim_get_stats(nv_shim_stats_t *out) {
    if (out) *out = g_stats;
}

/* =========================================================================
 * Virtual /dev/nvidia* and /proc / /sys VFS
 * ========================================================================= */
#define NV_VFD_BASE 10000
#define NV_VFD_MAX  256

typedef struct {
    bool           in_use;
    nv_vdev_kind_t kind;
    char           path[256];
    char          *buf;
    size_t         len;
    size_t         pos;
} nv_vfd_entry_t;

static pthread_mutex_t g_vfd_lock = PTHREAD_MUTEX_INITIALIZER;
static nv_vfd_entry_t  g_vfds[NV_VFD_MAX];

static int vfd_alloc(nv_vdev_kind_t kind, const char *path, const char *text) {
    pthread_mutex_lock(&g_vfd_lock);
    for (int i = 0; i < NV_VFD_MAX; i++) {
        if (!g_vfds[i].in_use) {
            g_vfds[i].in_use = true;
            g_vfds[i].kind   = kind;
            strlcpy(g_vfds[i].path, path ? path : "", sizeof(g_vfds[i].path));
            if (text) {
                g_vfds[i].buf = strdup(text);
                g_vfds[i].len = strlen(text);
            } else {
                g_vfds[i].buf = NULL;
                g_vfds[i].len = 0;
            }
            g_vfds[i].pos = 0;
            pthread_mutex_unlock(&g_vfd_lock);
            return NV_VFD_BASE + i;
        }
    }
    pthread_mutex_unlock(&g_vfd_lock);
    g_linux_errno = EMFILE;
    return -1;
}

static nv_vfd_entry_t *vfd_get(int fd) {
    int idx = fd - NV_VFD_BASE;
    if (idx < 0 || idx >= NV_VFD_MAX) return NULL;
    if (!g_vfds[idx].in_use) return NULL;
    return &g_vfds[idx];
}

static const char *nv_esc_name(uint32_t nr) {
    switch (nr) {
    case 0xc8: return "NV_ESC_CARD_INFO";
    case 0xc9: return "NV_ESC_REGISTER_FD";
    case 0xca: return "NV_ESC_ALLOC_OS_EVENT";
    case 0xcb: return "NV_ESC_FREE_OS_EVENT";
    case 0xcc: return "NV_ESC_STATUS_CODE";
    case 0xd2: return "NV_ESC_CHECK_VERSION_STR";
    case 0xd3: return "NV_ESC_IOCTL_XFER_CMD";
    case 0xd4: return "NV_ESC_ATTACH_GPUS_TO_FD";
    case 0xd5: return "NV_ESC_QUERY_DEVICE_INTR";
    case 0xd6: return "NV_ESC_SYS_PARAMS";
    case 0xd7: return "NV_ESC_NUMA_INFO";
    case 0xd8: return "NV_ESC_SET_NUMA_STATUS";
    case 0xd9: return "NV_ESC_EXPORT_TO_DMABUF_FD";
    case 0xda: return "NV_ESC_WAIT_OPEN_COMPLETE";
    case 0x20: return "NV_ESC_RM_ALLOC_MEMORY";
    case 0x21: return "NV_ESC_RM_ALLOC_OBJECT";
    case 0x29: return "NV_ESC_RM_FREE";
    case 0x2a: return "NV_ESC_RM_CONTROL";
    case 0x2b: return "NV_ESC_RM_ALLOC";
    case 0x2c: return "NV_ESC_RM_CONFIG_GET";
    case 0x2d: return "NV_ESC_RM_CONFIG_SET";
    case 0x34: return "NV_ESC_RM_DUP_OBJECT";
    case 0x35: return "NV_ESC_RM_SHARE";
    case 0x38: return "NV_ESC_RM_I2C_ACCESS";
    case 0x41: return "NV_ESC_RM_IDLE_CHANNELS";
    case 0x4a: return "NV_ESC_RM_VID_HEAP_CONTROL";
    case 0x4e: return "NV_ESC_RM_MAP_MEMORY";
    case 0x4f: return "NV_ESC_RM_UNMAP_MEMORY";
    case 0x57: return "NV_ESC_RM_MAP_MEMORY_DMA";
    case 0x58: return "NV_ESC_RM_UNMAP_MEMORY_DMA";
    case 0x5b: return "NV_ESC_RM_ALLOC_CONTEXT_DMA2";
    case 0x5c: return "NV_ESC_RM_ADD_VBLANK_CALLBACK";
    case 0x5d: return "NV_ESC_RM_GET_EVENT_DATA";
    case 0x5e: return "NV_ESC_RM_UPDATE_DEVICE_MAPPING_INFO";
    default:   return "NV_ESC_UNKNOWN";
    }
}

static int translate_linux_open_flags(int lflags) {
    int dflags = lflags & 3; /* O_RDONLY=0, O_WRONLY=1, O_RDWR=2 */
    if (lflags & 00000100) dflags |= O_CREAT;
    if (lflags & 00000200) dflags |= O_EXCL;
    if (lflags & 00000400) dflags |= O_NOCTTY;
    if (lflags & 00001000) dflags |= O_TRUNC;
    if (lflags & 00002000) dflags |= O_APPEND;
    if (lflags & 00004000) dflags |= O_NONBLOCK;
    if (lflags & 00040000) dflags |= O_DIRECTORY;
    if (lflags & 00100000) dflags |= O_NOFOLLOW;
    if (lflags & 02000000) dflags |= O_CLOEXEC;
    return dflags;
}

static int try_open_virtual_path(const char *path) {
    if (!path) return -2;

    if (strcmp(path, "/dev/nvidiactl") == 0) {
        g_stats.dev_opens++;
        int vfd = vfd_alloc(NV_DEV_CTL, path, NULL);
        fprintf(stderr, "[linux-shim] open('%s') -> vfd=%d\n", path, vfd);
        return vfd;
    }
    if (strcmp(path, "/dev/nvidia0") == 0) {
        g_stats.dev_opens++;
        int vfd = vfd_alloc(NV_DEV_GPU0, path, NULL);
        fprintf(stderr, "[linux-shim] open('%s') -> vfd=%d\n", path, vfd);
        return vfd;
    }
    if (strncmp(path, "/dev/nvidia", 11) == 0 && isdigit((unsigned char)path[11])) {
        /* Only GPU0 exists */
        g_linux_errno = ENOENT;
        return -1;
    }
    if (strcmp(path, "/dev/nvidia-modeset") == 0) {
        g_stats.dev_opens++;
        int vfd = vfd_alloc(NV_DEV_MODESET, path, NULL);
        fprintf(stderr, "[linux-shim] open('%s') -> vfd=%d\n", path, vfd);
        return vfd;
    }
    if (strcmp(path, "/dev/nvidia-uvm") == 0) {
        g_stats.dev_opens++;
        int vfd = vfd_alloc(NV_DEV_UVM, path, NULL);
        fprintf(stderr, "[linux-shim] open('%s') -> vfd=%d\n", path, vfd);
        return vfd;
    }
    if (strcmp(path, "/proc/driver/nvidia/version") == 0) {
        g_stats.proc_opens++;
        return vfd_alloc(NV_DEV_PROC_FILE, path,
            "NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  620.85.02  Release Build\n"
            "GCC version:  clang version 17.0.0\n");
    }
    if (strcmp(path, "/proc/driver/nvidia/params") == 0) {
        g_stats.proc_opens++;
        return vfd_alloc(NV_DEV_PROC_FILE, path,
            "Mobile: 4294967295\n"
            "ResmanDebugLevel: 4294967295\n"
            "RmLogonRC: 1\n"
            "ModifyDeviceFiles: 1\n"
            "DeviceFileUID: 0\n"
            "DeviceFileGID: 0\n"
            "DeviceFileMode: 438\n"
            "EnablePCIeGen3: 0\n"
            "EnableMSI: 1\n"
            "EnablePCIERelaxedOrderingMode: 0\n"
            "MemoryPoolSize: 0\n"
            "KMallocHeapMaxSize: 0\n"
            "VMallocHeapMaxSize: 0\n"
            "IgnoreMMIOCheck: 0\n"
            "TCEBypassMode: 0\n"
            "EnableStreamMemOPs: 0\n"
            "RegistryDwords: \"\"\n"
            "RmMsg: \"\"\n");
    }
    if (strcmp(path, "/proc/self/cmdline") == 0) {
        g_stats.proc_opens++;
        return vfd_alloc(NV_DEV_PROC_FILE, path, "nvidia-linux-icd");
    }
    if (strcmp(path, "/proc/self/comm") == 0) {
        g_stats.proc_opens++;
        return vfd_alloc(NV_DEV_PROC_FILE, path, "nvidia-linux-icd\n");
    }
    if (strcmp(path, "/proc/cpuinfo") == 0) {
        g_stats.proc_opens++;
        return vfd_alloc(NV_DEV_PROC_FILE, path,
            "processor\t: 0\n"
            "BogoMIPS\t: 48.00\n"
            "Features\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm jscvt fcma lrcpc dcpop sha3 asimddp sha512 asimdfhm dit uscat ilrcpc flagm ssbs sb paca pacg dcpodp flagm2 frint\n"
            "CPU implementer\t: 0x61\n"
            "CPU architecture: 8\n");
    }
    if (strncmp(path, "/proc/", 6) == 0 || strncmp(path, "/sys/", 5) == 0 ||
        strncmp(path, "/dev/dri/", 9) == 0) {
        g_linux_errno = ENOENT;
        return -1;
    }
    return -2; /* Not virtual: fall through to real macOS open */
}

static int shim_open(const char *path, int flags, ...) {
    mode_t mode = 0;
    if (flags & 00000100) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    int vrc = try_open_virtual_path(path);
    if (vrc != -2) return vrc;
    int fd = open(path, translate_linux_open_flags(flags), mode);
    if (fd < 0) return set_linux_err_from_darwin();
    return fd;
}

static int shim_openat(int dirfd, const char *path, int flags, ...) {
    mode_t mode = 0;
    if (flags & 00000100) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    if (dirfd == -100 /* Linux AT_FDCWD */) dirfd = AT_FDCWD;
    if (path && path[0] == '/') {
        int vrc = try_open_virtual_path(path);
        if (vrc != -2) return vrc;
    }
    int fd = openat(dirfd, path, translate_linux_open_flags(flags), mode);
    if (fd < 0) return set_linux_err_from_darwin();
    return fd;
}

static int shim_close(int fd) {
    if (fd >= NV_VFD_BASE) {
        pthread_mutex_lock(&g_vfd_lock);
        nv_vfd_entry_t *e = vfd_get(fd);
        if (e) {
            free(e->buf);
            e->buf = NULL;
            e->in_use = false;
        }
        pthread_mutex_unlock(&g_vfd_lock);
        return 0;
    }
    int rc = close(fd);
    if (rc < 0) return set_linux_err_from_darwin();
    return rc;
}

static ssize_t shim_read(int fd, void *buf, size_t count) {
    nv_vfd_entry_t *e = vfd_get(fd);
    if (e) {
        if (!e->buf || e->pos >= e->len) return 0;
        size_t avail = e->len - e->pos;
        size_t n = count < avail ? count : avail;
        memcpy(buf, e->buf + e->pos, n);
        e->pos += n;
        return (ssize_t)n;
    }
    ssize_t rc = read(fd, buf, count);
    if (rc < 0) return set_linux_err_from_darwin();
    return rc;
}

static ssize_t shim_write(int fd, const void *buf, size_t count) {
    if (vfd_get(fd)) return (ssize_t)count;
    ssize_t rc = write(fd, buf, count);
    if (rc < 0) return set_linux_err_from_darwin();
    return rc;
}

static int shim_ioctl(int fd, unsigned long req, ...) {
    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);

    nv_vfd_entry_t *e = vfd_get(fd);
    if (e) {
        g_stats.dev_ioctls++;
        uint32_t ioc_type = (uint32_t)((req >> 8) & 0xffU);
        uint32_t ioc_nr   = (uint32_t)(req & 0xffU);
        uint32_t ioc_size = (uint32_t)((req >> 16) & 0x3fffU);
        fprintf(stderr, "[linux-shim] ioctl(vfd=%d '%s', req=0x%lx type='%c'(0x%02x) nr=0x%02x(%s) sz=%u arg=%p)\n",
                fd, e->path, req,
                (ioc_type >= 32 && ioc_type < 127) ? (char)ioc_type : '?',
                ioc_type, ioc_nr,
                (ioc_type == 'F') ? nv_esc_name(ioc_nr) : "?",
                ioc_size, arg);

        if (g_ioctl_handler) {
            int rc = g_ioctl_handler(fd, e->kind, req, arg);
            if (rc < 0) {
                g_linux_errno = -rc;
                return -1;
            }
            return rc;
        }

        /* Default Milestone 1 probe responses so libnvidia-glcore gets through
         * initial version/sys-params checks and logs its full startup sequence */
        if (ioc_type == 'F') {
            if (ioc_nr == 0xd2 /* NV_ESC_CHECK_VERSION_STR */ && arg && ioc_size >= 68) {
                /* nv_ioctl_rm_api_version_t: cmd(u32), reply(u32), versionString[64] */
                uint32_t *u = (uint32_t *)arg;
                fprintf(stderr, "             CHECK_VERSION_STR cmd=%u ver='%.*s'\n",
                        u[0], 64, (const char *)(u + 2));
                u[1] = 1; /* NV_RM_API_VERSION_REPLY_RECOGNIZED */
                return 0;
            }
            if (ioc_nr == 0xd6 /* NV_ESC_SYS_PARAMS */ && arg && ioc_size >= 8) {
                /* memblock_size */
                *(uint64_t *)arg = 0;
                return 0;
            }
            if (ioc_nr == 0xda /* NV_ESC_WAIT_OPEN_COMPLETE */ && arg && ioc_size >= 8) {
                uint32_t *u = (uint32_t *)arg;
                u[1] = 1; /* adapterStatus = ready? wait: return ENODEV below for card_info */
                return 0;
            }
            if (ioc_nr == 0xc8 /* NV_ESC_CARD_INFO */ && arg && ioc_size > 0) {
                /* Milestone 1 (no GPU attached yet): zero card_info array -> 0 GPUs */
                memset(arg, 0, ioc_size);
                return 0;
            }
        }
        g_linux_errno = ENOSYS;
        return -1;
    }

    int rc = ioctl(fd, req, arg);
    if (rc < 0) return set_linux_err_from_darwin();
    return rc;
}

static void *shim_mmap(void *addr, size_t length, int prot, int lflags, int fd, int64_t offset) {
    nv_vfd_entry_t *e = vfd_get(fd);
    if (e) {
        g_stats.dev_mmaps++;
        fprintf(stderr, "[linux-shim] mmap(vfd=%d '%s', len=%zu, prot=0x%x, lflags=0x%x, off=0x%llx)\n",
                fd, e->path, length, prot, lflags, (unsigned long long)offset);
        if (g_mmap_handler) {
            void *p = g_mmap_handler(fd, e->kind, addr, length, prot, lflags, (uint64_t)offset);
            if (!p || p == MAP_FAILED) {
                g_linux_errno = EINVAL;
                return MAP_FAILED;
            }
            return p;
        }
        g_linux_errno = ENODEV;
        return MAP_FAILED;
    }

    int dflags = 0;
    if (lflags & 0x01) dflags |= MAP_SHARED;
    if (lflags & 0x02) dflags |= MAP_PRIVATE;
    if (lflags & 0x10) dflags |= MAP_FIXED;
    if (lflags & 0x20) dflags |= MAP_ANON;
    void *p = mmap(addr, length, prot, dflags, (lflags & 0x20) ? -1 : fd, (off_t)offset);
    if (p == MAP_FAILED) {
        g_linux_errno = darwin_to_linux_errno(errno);
    }
    return p;
}

static int shim_madvise(void *addr, size_t len, int ladvice) {
    int dadvice = MADV_NORMAL;
    switch (ladvice) {
    case 0: dadvice = MADV_NORMAL; break;
    case 1: dadvice = MADV_RANDOM; break;
    case 2: dadvice = MADV_SEQUENTIAL; break;
    case 3: dadvice = MADV_WILLNEED; break;
    case 4: dadvice = MADV_DONTNEED; break;
    case 8: dadvice = MADV_FREE; break;
    default: return 0; /* Ignore Linux-only hints like MADV_DONTDUMP/HUGEPAGE */
    }
    int rc = madvise(addr, len, dadvice);
    if (rc < 0) return set_linux_err_from_darwin();
    return rc;
}

static int shim_fcntl(int fd, int lcmd, ...) {
    va_list ap;
    va_start(ap, lcmd);
    long arg = va_arg(ap, long);
    va_end(ap);

    if (vfd_get(fd)) {
        if (lcmd == 1 /* F_GETFD */) return FD_CLOEXEC;
        if (lcmd == 2 /* F_SETFD */) return 0;
        if (lcmd == 3 /* F_GETFL */) return O_RDWR;
        if (lcmd == 4 /* F_SETFL */) return 0;
        return 0;
    }
    int dcmd = lcmd;
    if (lcmd == 1030 /* F_DUPFD_CLOEXEC */) dcmd = F_DUPFD_CLOEXEC;
    int rc = fcntl(fd, dcmd, arg);
    if (rc < 0) return set_linux_err_from_darwin();
    return rc;
}

/* =========================================================================
 * Linux AArch64 struct stat (128 bytes)
 * ========================================================================= */
struct linux_aarch64_stat {
    uint64_t st_dev;
    uint64_t st_ino;
    uint32_t st_mode;
    uint32_t st_nlink;
    uint32_t st_uid;
    uint32_t st_gid;
    uint64_t st_rdev;
    uint64_t __pad1;
    int64_t  st_size;
    int32_t  st_blksize;
    int32_t  __pad2;
    int64_t  st_blocks;
    int64_t  st_atime_sec;
    int64_t  st_atime_nsec;
    int64_t  st_mtime_sec;
    int64_t  st_mtime_nsec;
    int64_t  st_ctime_sec;
    int64_t  st_ctime_nsec;
    uint32_t pad3[2];
};

static void fill_linux_stat(struct linux_aarch64_stat *dst, const struct stat *src) {
    memset(dst, 0, sizeof(*dst));
    dst->st_dev        = (uint64_t)src->st_dev;
    dst->st_ino        = (uint64_t)src->st_ino;
    dst->st_mode       = (uint32_t)src->st_mode;
    dst->st_nlink      = (uint32_t)src->st_nlink;
    dst->st_uid        = (uint32_t)src->st_uid;
    dst->st_gid        = (uint32_t)src->st_gid;
    dst->st_rdev       = (uint64_t)src->st_rdev;
    dst->st_size       = (int64_t)src->st_size;
    dst->st_blksize    = (int32_t)src->st_blksize;
    dst->st_blocks     = (int64_t)src->st_blocks;
    dst->st_atime_sec  = (int64_t)src->st_atimespec.tv_sec;
    dst->st_atime_nsec = (int64_t)src->st_atimespec.tv_nsec;
    dst->st_mtime_sec  = (int64_t)src->st_mtimespec.tv_sec;
    dst->st_mtime_nsec = (int64_t)src->st_mtimespec.tv_nsec;
    dst->st_ctime_sec  = (int64_t)src->st_ctimespec.tv_sec;
    dst->st_ctime_nsec = (int64_t)src->st_ctimespec.tv_nsec;
}

static bool try_stat_virtual(const char *path, struct linux_aarch64_stat *dst) {
    if (!path) return false;
    if (strcmp(path, "/dev/nvidiactl") == 0) {
        memset(dst, 0, sizeof(*dst));
        dst->st_mode = S_IFCHR | 0666;
        dst->st_rdev = (195ULL << 8) | 255ULL;
        dst->st_nlink = 1;
        return true;
    }
    if (strcmp(path, "/dev/nvidia0") == 0) {
        memset(dst, 0, sizeof(*dst));
        dst->st_mode = S_IFCHR | 0666;
        dst->st_rdev = (195ULL << 8) | 0ULL;
        dst->st_nlink = 1;
        return true;
    }
    if (strcmp(path, "/dev/nvidia-modeset") == 0) {
        memset(dst, 0, sizeof(*dst));
        dst->st_mode = S_IFCHR | 0666;
        dst->st_rdev = (195ULL << 8) | 254ULL;
        dst->st_nlink = 1;
        return true;
    }
    return false;
}

static int shim_xstat(int ver, const char *path, struct linux_aarch64_stat *buf) {
    (void)ver;
    if (try_stat_virtual(path, buf)) return 0;
    struct stat st;
    if (stat(path, &st) != 0) return set_linux_err_from_darwin();
    fill_linux_stat(buf, &st);
    return 0;
}

static int shim_lxstat(int ver, const char *path, struct linux_aarch64_stat *buf) {
    (void)ver;
    if (try_stat_virtual(path, buf)) return 0;
    struct stat st;
    if (lstat(path, &st) != 0) return set_linux_err_from_darwin();
    fill_linux_stat(buf, &st);
    return 0;
}

static int shim_fxstat(int ver, int fd, struct linux_aarch64_stat *buf) {
    (void)ver;
    nv_vfd_entry_t *e = vfd_get(fd);
    if (e) {
        if (try_stat_virtual(e->path, buf)) return 0;
        memset(buf, 0, sizeof(*buf));
        buf->st_mode = S_IFREG | 0444;
        buf->st_size = (int64_t)e->len;
        buf->st_nlink = 1;
        return 0;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) return set_linux_err_from_darwin();
    fill_linux_stat(buf, &st);
    return 0;
}

static int shim_access(const char *path, int mode) {
    if (path && (strcmp(path, "/dev/nvidiactl") == 0 ||
                 strcmp(path, "/dev/nvidia0") == 0 ||
                 strcmp(path, "/dev/nvidia-modeset") == 0 ||
                 strcmp(path, "/proc/driver/nvidia/version") == 0 ||
                 strcmp(path, "/proc/driver/nvidia/params") == 0)) {
        return 0;
    }
    int rc = access(path, mode);
    if (rc < 0) return set_linux_err_from_darwin();
    return rc;
}

static int shim_faccessat(int dirfd, const char *path, int mode, int flags) {
    if (dirfd == -100) dirfd = AT_FDCWD;
    if (path && path[0] == '/' && shim_access(path, mode) == 0) return 0;
    int rc = faccessat(dirfd, path, mode, flags ? AT_EACCESS : 0);
    if (rc < 0) return set_linux_err_from_darwin();
    return rc;
}

static FILE *shim_fopen(const char *path, const char *mode) {
    int vrc = try_open_virtual_path(path);
    if (vrc >= NV_VFD_BASE) {
        nv_vfd_entry_t *e = vfd_get(vrc);
        if (e && e->buf) {
            /* Return a real FILE* backed by fmemopen so fgets/fscanf/fclose work! */
            char *copy = strdup(e->buf);
            size_t len = e->len;
            shim_close(vrc);
            return fmemopen(copy, len, "r");
        }
        shim_close(vrc);
    } else if (vrc == -1) {
        return NULL;
    }
    FILE *f = fopen(path, mode);
    if (!f) g_linux_errno = darwin_to_linux_errno(errno);
    return f;
}

/* =========================================================================
 * Linux pthread_* ABI wrappers (avoid 48 B vs 64 B / 56 B vs 200 B overflow!)
 * ========================================================================= */
#define SHIM_MTX_MAGIC  0x4e564d5458000001ULL
#define SHIM_CND_MAGIC  0x4e56434e44000002ULL
#define SHIM_RWL_MAGIC  0x4e5652574c000003ULL
#define SHIM_ATTR_MAGIC 0x4e56415454000004ULL
#define SHIM_SEM_MAGIC  0x4e5653454d000005ULL

static pthread_mutex_t g_pthread_init_lock = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    uint64_t         magic;
    pthread_mutex_t *real;
    int32_t          linux_kind; /* offset 16 matches glibc aarch64 __kind */
} shim_mtx_box_t;

typedef struct {
    uint64_t        magic;
    pthread_cond_t *real;
} shim_cnd_box_t;

typedef struct {
    uint64_t          magic;
    pthread_rwlock_t *real;
} shim_rwl_box_t;

typedef struct {
    int type;
} shim_mtxattr_t;

static pthread_mutex_t *ensure_mtx(void *lmtx) {
    shim_mtx_box_t *box = (shim_mtx_box_t *)lmtx;
    if (__atomic_load_n(&box->magic, __ATOMIC_ACQUIRE) == SHIM_MTX_MAGIC)
        return box->real;

    pthread_mutex_lock(&g_pthread_init_lock);
    if (box->magic != SHIM_MTX_MAGIC) {
        int lkind = box->linux_kind & 3; /* 1=RECURSIVE, 2=ERRORCHECK */
        pthread_mutex_t *m = (pthread_mutex_t *)malloc(sizeof(pthread_mutex_t));
        pthread_mutexattr_t attr;
        pthread_mutexattr_init(&attr);
        if (lkind == 1)
            pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
        else if (lkind == 2)
            pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_ERRORCHECK);
        else
            pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_NORMAL);
        pthread_mutex_init(m, &attr);
        pthread_mutexattr_destroy(&attr);
        box->real = m;
        __atomic_store_n(&box->magic, SHIM_MTX_MAGIC, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&g_pthread_init_lock);
    return box->real;
}

static int shim_pthread_mutexattr_init(void *lattr) {
    shim_mtxattr_t *a = (shim_mtxattr_t *)lattr;
    a->type = 0;
    return 0;
}
static int shim_pthread_mutexattr_destroy(void *lattr) { (void)lattr; return 0; }
static int shim_pthread_mutexattr_settype(void *lattr, int ltype) {
    shim_mtxattr_t *a = (shim_mtxattr_t *)lattr;
    a->type = ltype;
    return 0;
}
static int shim_pthread_mutexattr_setprotocol(void *lattr, int proto) {
    (void)lattr; (void)proto; return 0;
}

static int shim_pthread_mutex_init(void *lmtx, const void *lattr) {
    shim_mtx_box_t *box = (shim_mtx_box_t *)lmtx;
    memset(box, 0, sizeof(*box));
    if (lattr) box->linux_kind = ((const shim_mtxattr_t *)lattr)->type;
    (void)ensure_mtx(lmtx);
    return 0;
}

static int shim_pthread_mutex_destroy(void *lmtx) {
    shim_mtx_box_t *box = (shim_mtx_box_t *)lmtx;
    if (box->magic == SHIM_MTX_MAGIC && box->real) {
        pthread_mutex_destroy(box->real);
        free(box->real);
        box->real = NULL;
        box->magic = 0;
    }
    return 0;
}

static int shim_pthread_mutex_lock(void *lmtx) {
    return darwin_to_linux_errno(pthread_mutex_lock(ensure_mtx(lmtx)));
}
static int shim_pthread_mutex_trylock(void *lmtx) {
    return darwin_to_linux_errno(pthread_mutex_trylock(ensure_mtx(lmtx)));
}
static int shim_pthread_mutex_unlock(void *lmtx) {
    return darwin_to_linux_errno(pthread_mutex_unlock(ensure_mtx(lmtx)));
}

static pthread_cond_t *ensure_cnd(void *lcnd) {
    shim_cnd_box_t *box = (shim_cnd_box_t *)lcnd;
    if (__atomic_load_n(&box->magic, __ATOMIC_ACQUIRE) == SHIM_CND_MAGIC)
        return box->real;
    pthread_mutex_lock(&g_pthread_init_lock);
    if (box->magic != SHIM_CND_MAGIC) {
        pthread_cond_t *c = (pthread_cond_t *)malloc(sizeof(pthread_cond_t));
        pthread_cond_init(c, NULL);
        box->real = c;
        __atomic_store_n(&box->magic, SHIM_CND_MAGIC, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&g_pthread_init_lock);
    return box->real;
}

static int shim_pthread_cond_init(void *lcnd, const void *lattr) {
    (void)lattr;
    shim_cnd_box_t *box = (shim_cnd_box_t *)lcnd;
    box->magic = 0;
    box->real = NULL;
    (void)ensure_cnd(lcnd);
    return 0;
}
static int shim_pthread_cond_destroy(void *lcnd) {
    shim_cnd_box_t *box = (shim_cnd_box_t *)lcnd;
    if (box->magic == SHIM_CND_MAGIC && box->real) {
        pthread_cond_destroy(box->real);
        free(box->real);
        box->real = NULL;
        box->magic = 0;
    }
    return 0;
}
static int shim_pthread_cond_signal(void *lcnd) {
    return darwin_to_linux_errno(pthread_cond_signal(ensure_cnd(lcnd)));
}
static int shim_pthread_cond_broadcast(void *lcnd) {
    return darwin_to_linux_errno(pthread_cond_broadcast(ensure_cnd(lcnd)));
}
static int shim_pthread_cond_wait(void *lcnd, void *lmtx) {
    return darwin_to_linux_errno(pthread_cond_wait(ensure_cnd(lcnd), ensure_mtx(lmtx)));
}
static int shim_pthread_cond_timedwait(void *lcnd, void *lmtx, const struct timespec *ts) {
    return darwin_to_linux_errno(pthread_cond_timedwait(ensure_cnd(lcnd), ensure_mtx(lmtx), ts));
}

static pthread_rwlock_t *ensure_rwl(void *lrwl) {
    shim_rwl_box_t *box = (shim_rwl_box_t *)lrwl;
    if (__atomic_load_n(&box->magic, __ATOMIC_ACQUIRE) == SHIM_RWL_MAGIC)
        return box->real;
    pthread_mutex_lock(&g_pthread_init_lock);
    if (box->magic != SHIM_RWL_MAGIC) {
        pthread_rwlock_t *r = (pthread_rwlock_t *)malloc(sizeof(pthread_rwlock_t));
        pthread_rwlock_init(r, NULL);
        box->real = r;
        __atomic_store_n(&box->magic, SHIM_RWL_MAGIC, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&g_pthread_init_lock);
    return box->real;
}

static int shim_pthread_rwlock_init(void *lrwl, const void *lattr) {
    (void)lattr;
    shim_rwl_box_t *box = (shim_rwl_box_t *)lrwl;
    box->magic = 0;
    box->real = NULL;
    (void)ensure_rwl(lrwl);
    return 0;
}
static int shim_pthread_rwlock_destroy(void *lrwl) {
    shim_rwl_box_t *box = (shim_rwl_box_t *)lrwl;
    if (box->magic == SHIM_RWL_MAGIC && box->real) {
        pthread_rwlock_destroy(box->real);
        free(box->real);
        box->real = NULL;
        box->magic = 0;
    }
    return 0;
}
static int shim_pthread_rwlock_rdlock(void *lrwl) {
    return darwin_to_linux_errno(pthread_rwlock_rdlock(ensure_rwl(lrwl)));
}
static int shim_pthread_rwlock_wrlock(void *lrwl) {
    return darwin_to_linux_errno(pthread_rwlock_wrlock(ensure_rwl(lrwl)));
}
static int shim_pthread_rwlock_unlock(void *lrwl) {
    return darwin_to_linux_errno(pthread_rwlock_unlock(ensure_rwl(lrwl)));
}

/* Linux pthread_once_t is 4-byte int (0=init, 1=in-progress, 2=done) */
static pthread_mutex_t g_once_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_once_cnd = PTHREAD_COND_INITIALIZER;

static int shim_pthread_once(int *once_ctrl, void (*init_fn)(void)) {
    if (__atomic_load_n(once_ctrl, __ATOMIC_ACQUIRE) == 2) return 0;
    pthread_mutex_lock(&g_once_mtx);
    while (*once_ctrl == 1) {
        pthread_cond_wait(&g_once_cnd, &g_once_mtx);
    }
    if (*once_ctrl == 0) {
        *once_ctrl = 1;
        pthread_mutex_unlock(&g_once_mtx);
        init_fn();
        pthread_mutex_lock(&g_once_mtx);
        __atomic_store_n(once_ctrl, 2, __ATOMIC_RELEASE);
        pthread_cond_broadcast(&g_once_cnd);
    }
    pthread_mutex_unlock(&g_once_mtx);
    return 0;
}

/* Linux pthread_attr_t (64 bytes) -> boxed macOS pthread_attr_t */
typedef struct {
    uint64_t        magic;
    pthread_attr_t *real;
} shim_attr_box_t;

static int shim_pthread_attr_init(void *lattr) {
    shim_attr_box_t *b = (shim_attr_box_t *)lattr;
    b->real = (pthread_attr_t *)malloc(sizeof(pthread_attr_t));
    pthread_attr_init(b->real);
    b->magic = SHIM_ATTR_MAGIC;
    return 0;
}
static int shim_pthread_attr_destroy(void *lattr) {
    shim_attr_box_t *b = (shim_attr_box_t *)lattr;
    if (b->magic == SHIM_ATTR_MAGIC && b->real) {
        pthread_attr_destroy(b->real);
        free(b->real);
        b->real = NULL;
        b->magic = 0;
    }
    return 0;
}
static int shim_pthread_attr_setdetachstate(void *lattr, int state) {
    shim_attr_box_t *b = (shim_attr_box_t *)lattr;
    if (b->magic != SHIM_ATTR_MAGIC) return EINVAL;
    /* Linux: PTHREAD_CREATE_JOINABLE=0, DETACHED=1; macOS: JOINABLE=1, DETACHED=2 */
    int dstate = (state == 1) ? PTHREAD_CREATE_DETACHED : PTHREAD_CREATE_JOINABLE;
    return darwin_to_linux_errno(pthread_attr_setdetachstate(b->real, dstate));
}
static int shim_pthread_attr_setstacksize(void *lattr, size_t sz) {
    shim_attr_box_t *b = (shim_attr_box_t *)lattr;
    if (b->magic != SHIM_ATTR_MAGIC) return EINVAL;
    if (sz < PTHREAD_STACK_MIN) sz = PTHREAD_STACK_MIN;
    return darwin_to_linux_errno(pthread_attr_setstacksize(b->real, sz));
}
static int shim_pthread_attr_setinheritsched(void *lattr, int x) { (void)lattr; (void)x; return 0; }
static int shim_pthread_attr_setschedpolicy(void *lattr, int x)  { (void)lattr; (void)x; return 0; }
static int shim_pthread_attr_setschedparam(void *lattr, const void *x) { (void)lattr; (void)x; return 0; }

static int shim_pthread_create(pthread_t *thread, const void *lattr,
                               void *(*start)(void *), void *arg) {
    const pthread_attr_t *real_attr = NULL;
    if (lattr) {
        const shim_attr_box_t *b = (const shim_attr_box_t *)lattr;
        if (b->magic == SHIM_ATTR_MAGIC) real_attr = b->real;
    }
    return darwin_to_linux_errno(pthread_create(thread, real_attr, start, arg));
}

/* Linux pthread_key_t is uint32_t (4 bytes), macOS pthread_key_t is unsigned long (8 bytes)! */
static int shim_pthread_key_create(uint32_t *key_out, void (*dtor)(void *)) {
    pthread_key_t k = 0;
    int rc = pthread_key_create(&k, dtor);
    if (rc == 0 && key_out) *key_out = (uint32_t)k;
    return darwin_to_linux_errno(rc);
}
static int shim_pthread_key_delete(uint32_t key) {
    return darwin_to_linux_errno(pthread_key_delete((pthread_key_t)key));
}
static void *shim_pthread_getspecific(uint32_t key) {
    return pthread_getspecific((pthread_key_t)key);
}
static int shim_pthread_setspecific(uint32_t key, const void *val) {
    return darwin_to_linux_errno(pthread_setspecific((pthread_key_t)key, val));
}

/* Unnamed POSIX semaphore (Linux sem_t = 32 B) */
typedef struct {
    pthread_mutex_t mtx;
    pthread_cond_t  cnd;
    unsigned int    val;
} shim_sem_impl_t;

typedef struct {
    uint64_t         magic;
    shim_sem_impl_t *impl;
} shim_sem_box_t;

static int shim_sem_init(void *lsem, int pshared, unsigned int val) {
    (void)pshared;
    shim_sem_box_t *b = (shim_sem_box_t *)lsem;
    b->impl = (shim_sem_impl_t *)malloc(sizeof(shim_sem_impl_t));
    pthread_mutex_init(&b->impl->mtx, NULL);
    pthread_cond_init(&b->impl->cnd, NULL);
    b->impl->val = val;
    b->magic = SHIM_SEM_MAGIC;
    return 0;
}
static int shim_sem_destroy(void *lsem) {
    shim_sem_box_t *b = (shim_sem_box_t *)lsem;
    if (b->magic == SHIM_SEM_MAGIC && b->impl) {
        pthread_cond_destroy(&b->impl->cnd);
        pthread_mutex_destroy(&b->impl->mtx);
        free(b->impl);
        b->impl = NULL;
        b->magic = 0;
    }
    return 0;
}
static int shim_sem_post(void *lsem) {
    shim_sem_box_t *b = (shim_sem_box_t *)lsem;
    if (b->magic != SHIM_SEM_MAGIC) { g_linux_errno = EINVAL; return -1; }
    pthread_mutex_lock(&b->impl->mtx);
    b->impl->val++;
    pthread_cond_signal(&b->impl->cnd);
    pthread_mutex_unlock(&b->impl->mtx);
    return 0;
}
static int shim_sem_wait(void *lsem) {
    shim_sem_box_t *b = (shim_sem_box_t *)lsem;
    if (b->magic != SHIM_SEM_MAGIC) { g_linux_errno = EINVAL; return -1; }
    pthread_mutex_lock(&b->impl->mtx);
    while (b->impl->val == 0) pthread_cond_wait(&b->impl->cnd, &b->impl->mtx);
    b->impl->val--;
    pthread_mutex_unlock(&b->impl->mtx);
    return 0;
}
static int shim_sem_trywait(void *lsem) {
    shim_sem_box_t *b = (shim_sem_box_t *)lsem;
    if (b->magic != SHIM_SEM_MAGIC) { g_linux_errno = EINVAL; return -1; }
    pthread_mutex_lock(&b->impl->mtx);
    if (b->impl->val == 0) {
        pthread_mutex_unlock(&b->impl->mtx);
        g_linux_errno = 11; /* EAGAIN */
        return -1;
    }
    b->impl->val--;
    pthread_mutex_unlock(&b->impl->mtx);
    return 0;
}

/* =========================================================================
 * dlopen / dlsym / dladdr / dl_iterate_phdr routing into nv_elf_loader
 * ========================================================================= */
#define SHIM_DL_ELF_TAG 0x1ULL
static __thread char g_dlerror_buf[256];
static __thread bool g_dlerror_set = false;

static void *shim_dlopen(const char *filename, int flags) {
    (void)flags;
    if (!filename) return NULL;
    if (strstr(filename, "libnvidia-") || strstr(filename, "libGLX_nvidia")) {
        nv_elf_module_t *m = nv_elf_load(filename);
        if (!m) {
            snprintf(g_dlerror_buf, sizeof(g_dlerror_buf), "nv_elf_load(%s) failed", filename);
            g_dlerror_set = true;
            return NULL;
        }
        return (void *)((uintptr_t)m | SHIM_DL_ELF_TAG);
    }
    void *h = dlopen(filename, RTLD_LAZY | RTLD_LOCAL);
    if (!h) {
        snprintf(g_dlerror_buf, sizeof(g_dlerror_buf), "dlopen(%s) failed", filename);
        g_dlerror_set = true;
    }
    return h;
}

static void *shim_dlsym(void *handle, const char *symbol) {
    if (!symbol) return NULL;
    if (handle == NULL || handle == (void *)-1 /* RTLD_NEXT */) {
        void *p = nv_elf_dlsym(NULL, symbol);
        if (p) return p;
        return nv_linux_shim_resolve(symbol, NULL);
    }
    if ((uintptr_t)handle & SHIM_DL_ELF_TAG) {
        nv_elf_module_t *m = (nv_elf_module_t *)((uintptr_t)handle & ~SHIM_DL_ELF_TAG);
        return nv_elf_dlsym(m, symbol);
    }
    return dlsym(handle, symbol);
}

static void *shim_dlvsym(void *handle, const char *symbol, const char *ver) {
    (void)ver;
    return shim_dlsym(handle, symbol);
}

static int shim_dlclose(void *handle) {
    if (!handle || ((uintptr_t)handle & SHIM_DL_ELF_TAG)) return 0;
    return dlclose(handle);
}

static char *shim_dlerror(void) {
    if (!g_dlerror_set) return NULL;
    g_dlerror_set = false;
    return g_dlerror_buf;
}

typedef struct {
    const char *dli_fname;
    void       *dli_fbase;
    const char *dli_sname;
    void       *dli_saddr;
} linux_dl_info_t;

static int shim_dladdr(const void *addr, linux_dl_info_t *info) {
    if (!info) return 0;
    if (nv_elf_dladdr(addr, &info->dli_fname, &info->dli_fbase,
                      &info->dli_sname, &info->dli_saddr)) {
        return 1;
    }
    Dl_info di;
    if (dladdr(addr, &di)) {
        info->dli_fname = di.dli_fname;
        info->dli_fbase = di.dli_fbase;
        info->dli_sname = di.dli_sname;
        info->dli_saddr = di.dli_saddr;
        return 1;
    }
    return 0;
}

static int shim_dladdr1(const void *addr, linux_dl_info_t *info, void **extra, int flags) {
    (void)flags;
    if (extra) *extra = NULL;
    return shim_dladdr(addr, info);
}

static int shim_dlinfo(void *handle, int req, void *info) {
    (void)handle; (void)req; (void)info;
    return -1;
}

struct linux_dl_phdr_info {
    uint64_t          dlpi_addr;
    const char       *dlpi_name;
    const Elf64_Phdr *dlpi_phdr;
    uint16_t          dlpi_phnum;
};

struct iterate_wrap {
    int (*cb)(struct linux_dl_phdr_info *, size_t, void *);
    void *data;
};

static int iterate_trampoline(void *base, const char *name,
                              const Elf64_Phdr *phdrs, uint16_t phnum, void *ud) {
    struct iterate_wrap *w = (struct iterate_wrap *)ud;
    struct linux_dl_phdr_info info = {
        .dlpi_addr  = (uint64_t)(uintptr_t)base,
        .dlpi_name  = name,
        .dlpi_phdr  = phdrs,
        .dlpi_phnum = phnum,
    };
    return w->cb(&info, sizeof(info), w->data);
}

static int shim_dl_iterate_phdr(int (*cb)(struct linux_dl_phdr_info *, size_t, void *), void *data) {
    struct iterate_wrap w = { .cb = cb, .data = data };
    return nv_elf_iterate_phdr(iterate_trampoline, &w);
}

/* =========================================================================
 * Linux misc syscalls, clock_gettime, sysconf, getauxval, poll, uname
 * ========================================================================= */
static int shim_clock_gettime(int lclk, struct timespec *ts) {
    clockid_t dclk = CLOCK_MONOTONIC;
    switch (lclk) {
    case 0: dclk = CLOCK_REALTIME; break;
    case 1: dclk = CLOCK_MONOTONIC; break;
    case 2: dclk = CLOCK_PROCESS_CPUTIME_ID; break;
    case 3: dclk = CLOCK_THREAD_CPUTIME_ID; break;
    case 4: dclk = CLOCK_MONOTONIC_RAW; break;
    case 5: dclk = CLOCK_REALTIME; break;
    case 6: dclk = CLOCK_MONOTONIC_RAW_APPROX; break;
    case 7: dclk = CLOCK_UPTIME_RAW; break;
    default: dclk = CLOCK_MONOTONIC; break;
    }
    int rc = clock_gettime(dclk, ts);
    if (rc < 0) return set_linux_err_from_darwin();
    return rc;
}

static long shim_sysconf(int lname) {
    switch (lname) {
    case 2:  return sysconf(_SC_CLK_TCK);
    case 30: return (long)getpagesize();
    case 83: return sysconf(_SC_NPROCESSORS_CONF);
    case 84: return sysconf(_SC_NPROCESSORS_ONLN);
    case 85: {
        uint64_t mem = 0;
        size_t sz = sizeof(mem);
        sysctlbyname("hw.memsize", &mem, &sz, NULL, 0);
        return (long)(mem / (uint64_t)getpagesize());
    }
    case 86: {
        uint64_t mem = 0;
        size_t sz = sizeof(mem);
        sysctlbyname("hw.memsize", &mem, &sz, NULL, 0);
        return (long)((mem / 2ULL) / (uint64_t)getpagesize());
    }
    default:
        return sysconf(lname);
    }
}

static unsigned long shim_getauxval(unsigned long type) {
    switch (type) {
    case 6:  return (unsigned long)getpagesize(); /* AT_PAGESZ */
    case 16: return 0x1fffUL;                     /* AT_HWCAP (FP/ASIMD/CRC32/ATOMICS) */
    case 23: return 0UL;                          /* AT_SECURE */
    default: return 0UL;
    }
}

static int shim_get_nprocs(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return (n > 0) ? (int)n : 8;
}

static const char *shim_gnu_get_libc_version(void) {
    return "2.39";
}

static long shim_syscall(long num, ...) {
    va_list ap;
    va_start(ap, num);
    long a0 = va_arg(ap, long);
    long a1 = va_arg(ap, long);
    long a2 = va_arg(ap, long);
    long a3 = va_arg(ap, long);
    va_end(ap);

    switch (num) {
    case 178: /* SYS_gettid on Linux aarch64 */ {
        uint64_t tid = 0;
        pthread_threadid_np(NULL, &tid);
        return (long)(tid & 0x7fffffffULL);
    }
    case 172: /* SYS_getpid */
        return (long)getpid();
    case 278: /* SYS_getrandom */
        arc4random_buf((void *)a0, (size_t)a1);
        return a1;
    case 98:  /* SYS_futex */
        /* Minimal fallback: yield for FUTEX_WAIT / return 0 for FUTEX_WAKE */
        (void)a2; (void)a3;
        if ((a1 & 0x7f) == 0) { usleep(100); return 0; }
        return 0;
    default:
        fprintf(stderr, "[linux-shim] unhandled linux syscall(%ld)\n", num);
        g_linux_errno = ENOSYS;
        return -1;
    }
}

struct linux_utsname {
    char sysname[65];
    char nodename[65];
    char release[65];
    char version[65];
    char machine[65];
    char domainname[65];
};

static int shim_uname(struct linux_utsname *u) {
    if (!u) { g_linux_errno = EFAULT; return -1; }
    memset(u, 0, sizeof(*u));
    strlcpy(u->sysname,  "Linux",   sizeof(u->sysname));
    strlcpy(u->nodename, "macos",   sizeof(u->nodename));
    strlcpy(u->release,  "6.8.0",   sizeof(u->release));
    strlcpy(u->version,  "#1 SMP",  sizeof(u->version));
    strlcpy(u->machine,  "aarch64", sizeof(u->machine));
    return 0;
}

static int shim_poll(struct pollfd *fds, nfds_t nfds, int timeout) {
    for (nfds_t i = 0; i < nfds; i++) {
        if (vfd_get(fds[i].fd)) {
            fds[i].revents = 0;
            if (timeout > 0) usleep((useconds_t)(timeout * 1000));
            return 0;
        }
    }
    int rc = poll(fds, nfds, timeout);
    if (rc < 0) return set_linux_err_from_darwin();
    return rc;
}

static int shim_ppoll(struct pollfd *fds, nfds_t nfds, const struct timespec *ts, const void *sigmask) {
    (void)sigmask;
    int timeout_ms = ts ? (int)(ts->tv_sec * 1000 + ts->tv_nsec / 1000000) : -1;
    return shim_poll(fds, nfds, timeout_ms);
}

/* =========================================================================
 * Fortified glibc, math, alloc, cxa, unwind, X11 stubs
 * ========================================================================= */
static void shim_stack_chk_fail(void) {
    fprintf(stderr, "[linux-shim] FATAL: __stack_chk_fail!\n");
    abort();
}

static int shim_cxa_atexit(void (*fn)(void *), void *arg, void *dso) {
    (void)fn; (void)arg; (void)dso;
    return 0;
}
static void shim_cxa_finalize(void *dso) { (void)dso; }

static void *shim_memcpy_chk(void *dst, const void *src, size_t len, size_t dstlen) {
    (void)dstlen;
    return memcpy(dst, src, len);
}

static int shim_sprintf_chk(char *str, int flag, size_t slen, const char *fmt, ...) {
    (void)flag;
    va_list ap;
    va_start(ap, fmt);
    int r = (slen == (size_t)-1) ? vsprintf(str, fmt, ap) : vsnprintf(str, slen, fmt, ap);
    va_end(ap);
    return r;
}

static void shim_sincos(double x, double *s, double *c) {
    *s = sin(x);
    *c = cos(x);
}
static void shim_sincosf(float x, float *s, float *c) {
    *s = sinf(x);
    *c = cosf(x);
}
static int shim_finite(double x) {
    return isfinite(x);
}

static void *shim_memalign(size_t alignment, size_t size) {
    if (alignment < sizeof(void *)) alignment = sizeof(void *);
    void *p = NULL;
    if (posix_memalign(&p, alignment, size) != 0) return NULL;
    return p;
}

static size_t shim_malloc_usable_size(void *ptr) {
    return ptr ? malloc_size(ptr) : 0;
}

static int shim_io_getc(FILE *f) { return getc(f); }
static int shim_io_putc(int c, FILE *f) { return putc(c, f); }

static int shim_sched_getaffinity(pid_t pid, size_t cpusetsize, void *mask) {
    (void)pid;
    if (mask && cpusetsize > 0) {
        memset(mask, 0, cpusetsize);
        int n = shim_get_nprocs();
        uint8_t *b = (uint8_t *)mask;
        for (int i = 0; i < n && (size_t)(i / 8) < cpusetsize; i++) {
            b[i / 8] |= (uint8_t)(1U << (i & 7));
        }
    }
    return 0;
}

static void *shim_sched_cpualloc(size_t count) {
    return calloc((count + 63) / 64, sizeof(uint64_t));
}
static void shim_sched_cpufree(void *set) { free(set); }
static int shim_sched_cpucount(size_t sz, const void *set) {
    const uint8_t *b = (const uint8_t *)set;
    int c = 0;
    for (size_t i = 0; i < sz; i++) c += __builtin_popcount(b[i]);
    return c;
}

static int shim_sigaction_noop(int sig, const void *act, void *oact) {
    (void)sig; (void)act;
    if (oact) memset(oact, 0, 152);
    return 0;
}
static int shim_sigprocmask_noop(int how, const void *set, void *oset) {
    (void)how; (void)set;
    if (oset) memset(oset, 0, 128);
    return 0;
}
static int shim_sigemptyset(void *set) { if (set) memset(set, 0, 128); return 0; }
static int shim_sigfillset(void *set)  { if (set) memset(set, 0xff, 128); return 0; }
static int shim_sigaddset(void *set, int sig) {
    if (set && sig > 0 && sig <= 64) {
        uint64_t *m = (uint64_t *)set;
        m[0] |= 1ULL << (sig - 1);
    }
    return 0;
}

static int shim_isoc99_sscanf(const char *s, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = vsscanf(s, fmt, ap);
    va_end(ap);
    return r;
}

static int shim_isoc99_fscanf(FILE *f, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = vfscanf(f, fmt, ap);
    va_end(ap);
    return r;
}

static int shim_pipe2(int fds[2], int lflags) {
    int rc = pipe(fds);
    if (rc < 0) return set_linux_err_from_darwin();
    if (lflags & 02000000) {
        fcntl(fds[0], F_SETFD, FD_CLOEXEC);
        fcntl(fds[1], F_SETFD, FD_CLOEXEC);
    }
    if (lflags & 00004000) {
        fcntl(fds[0], F_SETFL, O_NONBLOCK);
        fcntl(fds[1], F_SETFL, O_NONBLOCK);
    }
    return 0;
}

static int shim_fallocate(int fd, int mode, off_t off, off_t len) {
    (void)mode;
    return (ftruncate(fd, off + len) == 0) ? 0 : set_linux_err_from_darwin();
}

static int shim_posix_fallocate(int fd, off_t off, off_t len) {
    return (ftruncate(fd, off + len) == 0) ? 0 : darwin_to_linux_errno(errno);
}

static int shim_posix_madvise(void *addr, size_t len, int adv) {
    (void)addr; (void)len; (void)adv;
    return 0;
}

static char *shim_strerror_r(int errnum, char *buf, size_t buflen) {
    if (strerror_r(errnum, buf, buflen) != 0 && buflen > 0) {
        snprintf(buf, buflen, "errno %d", errnum);
    }
    return buf;
}

static char *shim_dgettext(const char *domain, const char *msg) {
    (void)domain;
    return (char *)msg;
}
static char *shim_bind_textdomain_codeset(const char *d, const char *c) {
    (void)d; return (char *)c;
}

/* Locale shims: return a real non-NULL C locale_t so libstdc++ static ctors succeed */
static locale_t shim_c_locale(void) {
    static locale_t c_loc = NULL;
    if (!c_loc) {
        c_loc = newlocale(LC_ALL_MASK, "C", NULL);
        if (!c_loc) c_loc = (locale_t)0x1;
    }
    return c_loc;
}
static locale_t shim_newlocale(int mask, const char *loc, locale_t base) {
    (void)mask; (void)base;
    if (loc && loc[0] != '\0' && strcmp(loc, "C") != 0 && strcmp(loc, "POSIX") != 0) {
        locale_t l = newlocale(LC_ALL_MASK, loc, NULL);
        if (l) return l;
    }
    return shim_c_locale();
}
static locale_t shim_duplocale(locale_t loc) {
    return loc ? loc : shim_c_locale();
}
static void shim_freelocale(locale_t loc) { (void)loc; }
static locale_t shim_uselocale(locale_t loc) {
    (void)loc;
    return shim_c_locale();
}
static size_t shim_ctype_get_mb_cur_max(void) { return 1; }

static int shim_stub_zero(void) { return 0; }
static void *shim_stub_null(void) { return NULL; }
static void shim_stub_void(void) {}

/* Minimal IEEE-754 binary128 (soft-fp) stubs for compiler-rt quad ops */
typedef struct { uint64_t lo, hi; } f128_t;
static double f128_to_f64(f128_t a) {
    int sign = (int)(a.hi >> 63);
    int exp  = (int)((a.hi >> 48) & 0x7fff);
    uint64_t frac = a.hi & ((1ULL << 48) - 1ULL);
    if (exp == 0) return sign ? -0.0 : 0.0;
    int dexp = exp - 16383 + 1023;
    if (dexp <= 0) return sign ? -0.0 : 0.0;
    if (dexp >= 2047) return sign ? -INFINITY : INFINITY;
    uint64_t bits = ((uint64_t)sign << 63) | ((uint64_t)dexp << 52) | (frac << 4) | (a.lo >> 60);
    double d;
    memcpy(&d, &bits, 8);
    return d;
}
static f128_t f64_to_f128(double d) {
    uint64_t bits;
    memcpy(&bits, &d, 8);
    uint64_t sign = bits >> 63;
    int dexp = (int)((bits >> 52) & 0x7ff);
    uint64_t dfrac = bits & ((1ULL << 52) - 1ULL);
    if (dexp == 0) return (f128_t){ 0, sign << 63 };
    uint64_t exp = (uint64_t)(dexp - 1023 + 16383);
    return (f128_t){ dfrac << 60, (sign << 63) | (exp << 48) | (dfrac >> 4) };
}
static f128_t shim_addtf3(f128_t a, f128_t b) { return f64_to_f128(f128_to_f64(a) + f128_to_f64(b)); }
static f128_t shim_multf3(f128_t a, f128_t b) { return f64_to_f128(f128_to_f64(a) * f128_to_f64(b)); }
static f128_t shim_divtf3(f128_t a, f128_t b) { return f64_to_f128(f128_to_f64(a) / f128_to_f64(b)); }
static int    shim_eqtf2(f128_t a, f128_t b)  { return !(f128_to_f64(a) == f128_to_f64(b)); }
static int    shim_letf2(f128_t a, f128_t b)  { double x = f128_to_f64(a), y = f128_to_f64(b); return (x <= y) ? 0 : 1; }
static f128_t shim_extendsftf2(float a)       { return f64_to_f128((double)a); }
static f128_t shim_floatsitf(int32_t a)       { return f64_to_f128((double)a); }
static f128_t shim_floatunditf(uint64_t a)    { return f64_to_f128((double)a); }
static uint64_t shim_fixunstfdi(f128_t a)     { return (uint64_t)f128_to_f64(a); }

/* =========================================================================
 * Symbol dispatch table
 * ========================================================================= */
typedef struct {
    const char *name;
    void       *addr;
    bool        is_data;
} shim_sym_t;

static const shim_sym_t g_shim_syms[] = {
    /* Globals / data */
    { "stdin",              &g_shim_stdin,              true  },
    { "stdout",             &g_shim_stdout,             true  },
    { "stderr",             &g_shim_stderr,             true  },
    { "__stack_chk_guard",  &g_shim_stack_chk_guard,    true  },

    /* errno & stack / cxa */
    { "__errno_location",   (void *)shim_errno_location, false },
    { "__stack_chk_fail",   (void *)shim_stack_chk_fail, false },
    { "__cxa_atexit",       (void *)shim_cxa_atexit,     false },
    { "__cxa_finalize",     (void *)shim_cxa_finalize,   false },

    /* VFS / IO / ioctl / mmap */
    { "open",               (void *)shim_open,           false },
    { "open64",             (void *)shim_open,           false },
    { "openat",             (void *)shim_openat,         false },
    { "openat64",           (void *)shim_openat,         false },
    { "close",              (void *)shim_close,          false },
    { "read",               (void *)shim_read,           false },
    { "write",              (void *)shim_write,          false },
    { "ioctl",              (void *)shim_ioctl,          false },
    { "mmap",               (void *)shim_mmap,           false },
    { "mmap64",             (void *)shim_mmap,           false },
    { "madvise",            (void *)shim_madvise,        false },
    { "posix_madvise",      (void *)shim_posix_madvise,  false },
    { "fcntl",              (void *)shim_fcntl,          false },
    { "__xstat",            (void *)shim_xstat,          false },
    { "__xstat64",          (void *)shim_xstat,          false },
    { "__lxstat",           (void *)shim_lxstat,         false },
    { "__lxstat64",         (void *)shim_lxstat,         false },
    { "__fxstat",           (void *)shim_fxstat,         false },
    { "__fxstat64",         (void *)shim_fxstat,         false },
    { "access",             (void *)shim_access,         false },
    { "faccessat",          (void *)shim_faccessat,      false },
    { "fopen",              (void *)shim_fopen,          false },
    { "fopen64",            (void *)shim_fopen,          false },
    { "poll",               (void *)shim_poll,           false },
    { "ppoll",              (void *)shim_ppoll,          false },
    { "pipe2",              (void *)shim_pipe2,          false },
    { "fallocate64",        (void *)shim_fallocate,      false },
    { "posix_fallocate",    (void *)shim_posix_fallocate,false },
    { "lseek64",            (void *)lseek,               false },
    { "fseeko64",           (void *)fseeko,              false },
    { "ftello64",           (void *)ftello,              false },
    { "ftruncate64",        (void *)ftruncate,           false },
    { "alphasort64",        (void *)alphasort,           false },
    { "scandir64",          (void *)scandir,             false },
    { "statfs64",           (void *)statfs,              false },

    /* pthread & semaphores */
    { "pthread_mutexattr_init",        (void *)shim_pthread_mutexattr_init,        false },
    { "pthread_mutexattr_destroy",     (void *)shim_pthread_mutexattr_destroy,     false },
    { "pthread_mutexattr_settype",     (void *)shim_pthread_mutexattr_settype,     false },
    { "pthread_mutexattr_setprotocol", (void *)shim_pthread_mutexattr_setprotocol, false },
    { "pthread_mutex_init",            (void *)shim_pthread_mutex_init,            false },
    { "pthread_mutex_destroy",         (void *)shim_pthread_mutex_destroy,         false },
    { "pthread_mutex_lock",            (void *)shim_pthread_mutex_lock,            false },
    { "pthread_mutex_trylock",         (void *)shim_pthread_mutex_trylock,         false },
    { "pthread_mutex_unlock",          (void *)shim_pthread_mutex_unlock,          false },
    { "pthread_cond_init",             (void *)shim_pthread_cond_init,             false },
    { "pthread_cond_destroy",          (void *)shim_pthread_cond_destroy,          false },
    { "pthread_cond_signal",           (void *)shim_pthread_cond_signal,           false },
    { "pthread_cond_broadcast",        (void *)shim_pthread_cond_broadcast,        false },
    { "pthread_cond_wait",             (void *)shim_pthread_cond_wait,             false },
    { "pthread_cond_timedwait",        (void *)shim_pthread_cond_timedwait,        false },
    { "pthread_rwlock_init",           (void *)shim_pthread_rwlock_init,           false },
    { "pthread_rwlock_destroy",        (void *)shim_pthread_rwlock_destroy,        false },
    { "pthread_rwlock_rdlock",         (void *)shim_pthread_rwlock_rdlock,         false },
    { "pthread_rwlock_wrlock",         (void *)shim_pthread_rwlock_wrlock,         false },
    { "pthread_rwlock_unlock",         (void *)shim_pthread_rwlock_unlock,         false },
    { "pthread_once",                  (void *)shim_pthread_once,                  false },
    { "pthread_attr_init",             (void *)shim_pthread_attr_init,             false },
    { "pthread_attr_destroy",          (void *)shim_pthread_attr_destroy,          false },
    { "pthread_attr_setdetachstate",   (void *)shim_pthread_attr_setdetachstate,   false },
    { "pthread_attr_setstacksize",     (void *)shim_pthread_attr_setstacksize,     false },
    { "pthread_attr_setinheritsched",  (void *)shim_pthread_attr_setinheritsched,  false },
    { "pthread_attr_setschedpolicy",   (void *)shim_pthread_attr_setschedpolicy,   false },
    { "pthread_attr_setschedparam",    (void *)shim_pthread_attr_setschedparam,    false },
    { "pthread_create",                (void *)shim_pthread_create,                false },
    { "pthread_key_create",            (void *)shim_pthread_key_create,            false },
    { "__pthread_key_create",          (void *)shim_pthread_key_create,            false },
    { "pthread_key_delete",            (void *)shim_pthread_key_delete,            false },
    { "pthread_getspecific",           (void *)shim_pthread_getspecific,           false },
    { "pthread_setspecific",           (void *)shim_pthread_setspecific,           false },
    { "pthread_sigmask",               (void *)shim_sigprocmask_noop,              false },
    { "sem_init",                      (void *)shim_sem_init,                      false },
    { "sem_destroy",                   (void *)shim_sem_destroy,                   false },
    { "sem_post",                      (void *)shim_sem_post,                      false },
    { "sem_wait",                      (void *)shim_sem_wait,                      false },
    { "sem_trywait",                   (void *)shim_sem_trywait,                   false },

    /* Dynamic linker */
    { "dlopen",              (void *)shim_dlopen,          false },
    { "dlsym",               (void *)shim_dlsym,           false },
    { "dlvsym",              (void *)shim_dlvsym,          false },
    { "dlclose",             (void *)shim_dlclose,         false },
    { "dlerror",             (void *)shim_dlerror,         false },
    { "dladdr",              (void *)shim_dladdr,          false },
    { "dladdr1",             (void *)shim_dladdr1,         false },
    { "dlinfo",              (void *)shim_dlinfo,          false },
    { "dl_iterate_phdr",     (void *)shim_dl_iterate_phdr, false },

    /* Linux system info / clocks / syscalls */
    { "clock_gettime",       (void *)shim_clock_gettime,        false },
    { "sysconf",             (void *)shim_sysconf,              false },
    { "getauxval",           (void *)shim_getauxval,            false },
    { "__getauxval",         (void *)shim_getauxval,            false },
    { "get_nprocs",          (void *)shim_get_nprocs,           false },
    { "gnu_get_libc_version",(void *)shim_gnu_get_libc_version, false },
    { "syscall",             (void *)shim_syscall,              false },
    { "uname",               (void *)shim_uname,                false },
    { "sched_getaffinity",   (void *)shim_sched_getaffinity,    false },
    { "__sched_cpualloc",    (void *)shim_sched_cpualloc,       false },
    { "__sched_cpufree",     (void *)shim_sched_cpufree,        false },
    { "__sched_cpucount",    (void *)shim_sched_cpucount,       false },
    { "sched_getscheduler",  (void *)shim_stub_zero,            false },
    { "sigaction",           (void *)shim_sigaction_noop,       false },
    { "sigprocmask",         (void *)shim_sigprocmask_noop,     false },
    { "sigemptyset",         (void *)shim_sigemptyset,          false },
    { "sigfillset",          (void *)shim_sigfillset,           false },
    { "sigaddset",           (void *)shim_sigaddset,            false },

    /* Fortified / glibc helpers */
    { "__memcpy_chk",        (void *)shim_memcpy_chk,           false },
    { "__sprintf_chk",       (void *)shim_sprintf_chk,          false },
    { "__isoc99_sscanf",     (void *)shim_isoc99_sscanf,        false },
    { "__isoc99_fscanf",     (void *)shim_isoc99_fscanf,        false },
    { "__strtok_r",          (void *)strtok_r,                  false },
    { "__getdelim",          (void *)getdelim,                  false },
    { "__longjmp_chk",       (void *)longjmp,                   false },
    { "strerror_r",          (void *)shim_strerror_r,           false },
    { "sincos",              (void *)shim_sincos,               false },
    { "sincosf",             (void *)shim_sincosf,              false },
    { "finite",              (void *)shim_finite,               false },
    { "memalign",            (void *)shim_memalign,             false },
    { "malloc_usable_size",  (void *)shim_malloc_usable_size,   false },
    { "mallinfo",            (void *)shim_stub_zero,            false },
    { "_IO_getc",            (void *)shim_io_getc,              false },
    { "_IO_putc",            (void *)shim_io_putc,              false },
    { "dgettext",            (void *)shim_dgettext,             false },
    { "bind_textdomain_codeset", (void *)shim_bind_textdomain_codeset, false },
    { "__newlocale",         (void *)shim_newlocale,            false },
    { "__duplocale",         (void *)shim_duplocale,            false },
    { "__freelocale",        (void *)shim_freelocale,           false },
    { "__uselocale",         (void *)shim_uselocale,            false },
    { "__ctype_get_mb_cur_max", (void *)shim_ctype_get_mb_cur_max, false },
    { "__strtod_l",          (void *)strtod_l,                  false },
    { "__strtof_l",          (void *)strtof_l,                  false },
    { "__strcoll_l",         (void *)strcoll_l,                 false },
    { "__strxfrm_l",         (void *)strxfrm_l,                 false },
    { "__strftime_l",        (void *)strftime_l,                false },
    { "__wcscoll_l",         (void *)wcscoll_l,                 false },
    { "__wcsxfrm_l",         (void *)wcsxfrm_l,                 false },
    { "__wcsftime_l",        (void *)wcsftime_l,                false },
    { "__towlower_l",        (void *)towlower_l,                false },
    { "__towupper_l",        (void *)towupper_l,                false },
    { "__iswctype_l",        (void *)iswctype_l,                false },
    { "__wctype_l",          (void *)wctype_l,                  false },
    { "__nl_langinfo_l",     (void *)shim_stub_null,            false },
    { "__xmknod",            (void *)shim_stub_zero,            false },

    /* Quad-float compiler-rt helpers */
    { "__addtf3",            (void *)shim_addtf3,               false },
    { "__multf3",            (void *)shim_multf3,               false },
    { "__divtf3",            (void *)shim_divtf3,               false },
    { "__eqtf2",             (void *)shim_eqtf2,                false },
    { "__letf2",             (void *)shim_letf2,                false },
    { "__extendsftf2",       (void *)shim_extendsftf2,          false },
    { "__floatsitf",         (void *)shim_floatsitf,            false },
    { "__floatunditf",       (void *)shim_floatunditf,          false },
    { "__fixunstfdi",        (void *)shim_fixunstfdi,           false },

    /* Optional weak/ITM/gmon stubs */
    { "_ITM_registerTMCloneTable",   (void *)shim_stub_void, false },
    { "_ITM_deregisterTMCloneTable", (void *)shim_stub_void, false },
    { "__gmon_start__",              (void *)shim_stub_void, false },

    { NULL, NULL, false }
};

void *nv_linux_shim_resolve(const char *sym_name, bool *is_data_out) {
    if (!sym_name) return NULL;
    if (is_data_out) *is_data_out = false;

    for (size_t i = 0; g_shim_syms[i].name != NULL; i++) {
        if (strcmp(g_shim_syms[i].name, sym_name) == 0) {
            if (is_data_out) *is_data_out = g_shim_syms[i].is_data;
            return g_shim_syms[i].addr;
        }
    }

    /* Stub all X11/GLX symbols (Vulkan headless/WSI does not use X11) */
    if ((sym_name[0] == 'X' && (isupper((unsigned char)sym_name[1]) || strncmp(sym_name, "Xext", 4) == 0)) ||
        strncmp(sym_name, "_X", 2) == 0) {
        return (void *)shim_stub_null;
    }

    /* Fall back directly to macOS libSystem / libunwind for ABI-identical libc/libm symbols */
    void *p = dlsym(RTLD_DEFAULT, sym_name);
    if (p) return p;

    return NULL;
}
