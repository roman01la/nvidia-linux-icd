/*
 * nv_ioctl_trace.c — Lightweight LD_PRELOAD tracer for Milestone 1B inside the
 * ARM64 Linux micro-VM. Logs all /dev/nvidia*, /proc/driver/nvidia*, /sys*
 * checks and intercepts /dev/nvidiactl & /dev/nvidia0 before Milestone 2.
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>

#define VFD_BASE 900
#define VFD_CTL  900
#define VFD_GPU0 901

static int (*real_open)(const char *, int, ...) = NULL;
static int (*real_open64)(const char *, int, ...) = NULL;
static int (*real_openat)(int, const char *, int, ...) = NULL;
static int (*real_openat64)(int, const char *, int, ...) = NULL;
static int (*real_close)(int) = NULL;
static int (*real_ioctl)(int, unsigned long, ...) = NULL;
static int (*real_access)(const char *, int) = NULL;
static int (*real_stat)(const char *, struct stat *) = NULL;
static int (*real_stat64)(const char *, struct stat *) = NULL;
static int (*real_xstat)(int, const char *, struct stat *) = NULL;
static int (*real_xstat64)(int, const char *, struct stat *) = NULL;
static int (*real_fstat)(int, struct stat *) = NULL;
static int (*real_fxstat)(int, int, struct stat *) = NULL;
static int (*real_fxstat64)(int, int, struct stat *) = NULL;
static int (*real_fcntl)(int, int, ...) = NULL;
static FILE *(*real_fopen)(const char *, const char *) = NULL;
static FILE *(*real_fopen64)(const char *, const char *) = NULL;

static void init_syms(void) {
    if (!real_open)     real_open     = dlsym(RTLD_NEXT, "open");
    if (!real_open64)   real_open64   = dlsym(RTLD_NEXT, "open64");
    if (!real_openat)   real_openat   = dlsym(RTLD_NEXT, "openat");
    if (!real_openat64) real_openat64 = dlsym(RTLD_NEXT, "openat64");
    if (!real_close)    real_close    = dlsym(RTLD_NEXT, "close");
    if (!real_ioctl)    real_ioctl    = dlsym(RTLD_NEXT, "ioctl");
    if (!real_access)   real_access   = dlsym(RTLD_NEXT, "access");
    if (!real_stat)     real_stat     = dlsym(RTLD_NEXT, "stat");
    if (!real_stat64)   real_stat64   = dlsym(RTLD_NEXT, "stat64");
    if (!real_xstat)    real_xstat    = dlsym(RTLD_NEXT, "__xstat");
    if (!real_xstat64)  real_xstat64  = dlsym(RTLD_NEXT, "__xstat64");
    if (!real_fstat)    real_fstat    = dlsym(RTLD_NEXT, "fstat");
    if (!real_fxstat)   real_fxstat   = dlsym(RTLD_NEXT, "__fxstat");
    if (!real_fxstat64) real_fxstat64 = dlsym(RTLD_NEXT, "__fxstat64");
    if (!real_fcntl)    real_fcntl    = dlsym(RTLD_NEXT, "fcntl");
    if (!real_fopen)    real_fopen    = dlsym(RTLD_NEXT, "fopen");
    if (!real_fopen64)  real_fopen64  = dlsym(RTLD_NEXT, "fopen64");
}

static int interesting(const char *p) {
    if (!p) return 0;
    return strstr(p, "nvidia") || strstr(p, "dri") || strstr(p, "tegra") ||
           strstr(p, "nvhost") || strstr(p, "nvmap") || strstr(p, "/dev/") ||
           strstr(p, "/proc/driver");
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
    case 0xd6: return "NV_ESC_SYS_PARAMS";
    case 0xda: return "NV_ESC_WAIT_OPEN_COMPLETE";
    case 0x29: return "NV_ESC_RM_FREE";
    case 0x2a: return "NV_ESC_RM_CONTROL";
    case 0x2b: return "NV_ESC_RM_ALLOC";
    default:   return "NV_ESC_OTHER";
    }
}

static int maybe_open_nv(const char *path) {
    if (!path) return -2;
    if (interesting(path)) fprintf(stderr, "[nv-trace] open('%s')\n", path);
    if (strcmp(path, "/dev/nvidiactl") == 0) return VFD_CTL;
    if (strcmp(path, "/dev/nvidia0") == 0) return VFD_GPU0;
    return -2;
}

int open(const char *path, int flags, ...) {
    init_syms();
    int v = maybe_open_nv(path);
    if (v != -2) return v;
    mode_t mode = 0;
    if (flags & O_CREAT) { va_list ap; va_start(ap, flags); mode = va_arg(ap, mode_t); va_end(ap); }
    return real_open(path, flags, mode);
}

int open64(const char *path, int flags, ...) {
    init_syms();
    int v = maybe_open_nv(path);
    if (v != -2) return v;
    mode_t mode = 0;
    if (flags & O_CREAT) { va_list ap; va_start(ap, flags); mode = va_arg(ap, mode_t); va_end(ap); }
    return real_open64 ? real_open64(path, flags, mode) : real_open(path, flags, mode);
}

int openat(int dirfd, const char *path, int flags, ...) {
    init_syms();
    int v = maybe_open_nv(path);
    if (v != -2) return v;
    mode_t mode = 0;
    if (flags & O_CREAT) { va_list ap; va_start(ap, flags); mode = va_arg(ap, mode_t); va_end(ap); }
    return real_openat(dirfd, path, flags, mode);
}

int openat64(int dirfd, const char *path, int flags, ...) {
    init_syms();
    int v = maybe_open_nv(path);
    if (v != -2) return v;
    mode_t mode = 0;
    if (flags & O_CREAT) { va_list ap; va_start(ap, flags); mode = va_arg(ap, mode_t); va_end(ap); }
    return real_openat64 ? real_openat64(dirfd, path, flags, mode) : real_openat(dirfd, path, flags, mode);
}

int access(const char *path, int mode) {
    init_syms();
    if (interesting(path)) fprintf(stderr, "[nv-trace] access('%s', %d)\n", path, mode);
    if (strcmp(path, "/dev/nvidiactl") == 0 || strcmp(path, "/dev/nvidia0") == 0 ||
        strcmp(path, "/sys/module/nvidia/initstate") == 0)
        return 0;
    return real_access(path, mode);
}

static int fill_vfd_stat(int fd, struct stat *st) {
    if (fd == VFD_CTL) {
        memset(st, 0, sizeof(*st));
        st->st_mode = S_IFCHR | 0666;
        st->st_rdev = (195 << 8) | 255;
        return 0;
    }
    if (fd == VFD_GPU0) {
        memset(st, 0, sizeof(*st));
        st->st_mode = S_IFCHR | 0666;
        st->st_rdev = (195 << 8) | 0;
        return 0;
    }
    return -2;
}

int fstat(int fd, struct stat *st) {
    init_syms();
    int v = fill_vfd_stat(fd, st);
    if (v != -2) return v;
    return real_fstat ? real_fstat(fd, st) : -1;
}

int __fxstat(int ver, int fd, struct stat *st) {
    init_syms();
    int v = fill_vfd_stat(fd, st);
    if (v != -2) return v;
    return real_fxstat ? real_fxstat(ver, fd, st) : -1;
}

int __fxstat64(int ver, int fd, struct stat *st) {
    init_syms();
    int v = fill_vfd_stat(fd, st);
    if (v != -2) return v;
    return real_fxstat64 ? real_fxstat64(ver, fd, st) : -1;
}

int fcntl(int fd, int cmd, ...) {
    init_syms();
    va_list ap;
    va_start(ap, cmd);
    long arg = va_arg(ap, long);
    va_end(ap);
    if (fd >= VFD_BASE && fd <= VFD_GPU0) return 0;
    return real_fcntl(fd, cmd, arg);
}

static int maybe_stat_nv(const char *path, struct stat *st) {
    if (!path) return -2;
    if (interesting(path)) fprintf(stderr, "[nv-trace] stat('%s')\n", path);
    if (strcmp(path, "/dev/nvidiactl") == 0) {
        memset(st, 0, sizeof(*st));
        st->st_mode = S_IFCHR | 0666;
        st->st_rdev = (195 << 8) | 255;
        return 0;
    }
    if (strcmp(path, "/dev/nvidia0") == 0) {
        memset(st, 0, sizeof(*st));
        st->st_mode = S_IFCHR | 0666;
        st->st_rdev = (195 << 8) | 0;
        return 0;
    }
    return -2;
}

int stat(const char *path, struct stat *st) {
    init_syms();
    int v = maybe_stat_nv(path, st);
    if (v != -2) return v;
    return real_stat ? real_stat(path, st) : -1;
}

int __xstat(int ver, const char *path, struct stat *st) {
    init_syms();
    int v = maybe_stat_nv(path, st);
    if (v != -2) return v;
    return real_xstat ? real_xstat(ver, path, st) : -1;
}

int __xstat64(int ver, const char *path, struct stat *st) {
    init_syms();
    int v = maybe_stat_nv(path, st);
    if (v != -2) return v;
    return real_xstat64 ? real_xstat64(ver, path, st) : -1;
}

static FILE *maybe_fopen_nv(const char *path) {
    if (path && strcmp(path, "/proc/driver/nvidia/params") == 0) {
        static const char params[] =
            "ModifyDeviceFiles: 0\nDeviceFileUID: 0\nDeviceFileGID: 0\nDeviceFileMode: 438\n";
        return fmemopen((void *)params, sizeof(params) - 1, "r");
    }
    if (path && strcmp(path, "/proc/driver/nvidia/version") == 0) {
        static const char ver[] =
            "NVRM version: NVIDIA UNIX Open Kernel Module for aarch64  620.85.02  Release Build\n";
        return fmemopen((void *)ver, sizeof(ver) - 1, "r");
    }
    return NULL;
}

FILE *fopen(const char *path, const char *mode) {
    init_syms();
    if (interesting(path)) fprintf(stderr, "[nv-trace] fopen('%s', '%s')\n", path, mode);
    FILE *vf = maybe_fopen_nv(path);
    if (vf) return vf;
    return real_fopen(path, mode);
}

FILE *fopen64(const char *path, const char *mode) {
    init_syms();
    if (interesting(path)) fprintf(stderr, "[nv-trace] fopen64('%s', '%s')\n", path, mode);
    FILE *vf = maybe_fopen_nv(path);
    if (vf) return vf;
    return real_fopen64 ? real_fopen64(path, mode) : real_fopen(path, mode);
}

int close(int fd) {
    init_syms();
    if (fd >= VFD_BASE && fd <= VFD_GPU0) return 0;
    return real_close(fd);
}

int ioctl(int fd, unsigned long req, ...) {
    init_syms();
    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);

    if (fd >= VFD_BASE && fd <= VFD_GPU0) {
        uint32_t ty = (uint32_t)((req >> 8) & 0xffU);
        uint32_t nr = (uint32_t)(req & 0xffU);
        uint32_t sz = (uint32_t)((req >> 16) & 0x3fffU);
        fprintf(stderr, "[nv-trace] ioctl(vfd=%d, type='%c' nr=0x%02x(%s) sz=%u)\n",
                fd, (ty >= 32 && ty < 127) ? (char)ty : '?', nr,
                (ty == 'F') ? nv_esc_name(nr) : "?", sz);
        if (ty == 'F') {
            if (nr == 0xd2 && arg && sz >= 68) {
                uint32_t *u = (uint32_t *)arg;
                fprintf(stderr, "           CHECK_VERSION_STR cmd=%u ver='%.*s'\n",
                        u[0], 64, (const char *)(u + 2));
                u[1] = 1;
                return 0;
            }
            if (nr == 0xd6 && arg && sz >= 8) {
                *(uint64_t *)arg = 0;
                return 0;
            }
            if (nr == 0xc8 && arg && sz > 0) {
                memset(arg, 0, sz);
                return 0;
            }
            if (nr == 0x2b /* NV_ESC_RM_ALLOC */ && arg && sz >= 44) {
                uint32_t *u = (uint32_t *)arg;
                uint32_t hClass = u[3];
                fprintf(stderr, "           RM_ALLOC hRoot=0x%x hParent=0x%x hNew=0x%x hClass=0x%x\n",
                        u[0], u[1], u[2], hClass);
                if (hClass == 0x41 /* NV01_ROOT_CLIENT */ || hClass == 0x0 /* NV01_ROOT */) {
                    static uint32_t next_client = 0xc1d00001U;
                    if (u[2] == 0) u[2] = next_client++;
                    u[10] = 0; /* NV_OK */
                    return 0;
                }
                u[10] = 0x56; /* NV_ERR_NOT_SUPPORTED */
                return 0;
            }
            if (nr == 0x2a /* NV_ESC_RM_CONTROL */ && arg && sz >= 32) {
                uint32_t *u = (uint32_t *)arg;
                uint32_t cmd = u[2];
                void *params = (void *)(uintptr_t)(*(uint64_t *)(u + 4));
                uint32_t psz = u[6];
                fprintf(stderr, "           RM_CONTROL hClient=0x%x hObj=0x%x cmd=0x%x psz=%u\n",
                        u[0], u[1], cmd, psz);
                if ((cmd == 0x201 || cmd == 0x214) && params && psz >= 128) {
                    /* NV0000_CTRL_CMD_GPU_GET_ATTACHED_IDS / GET_PROBED_IDS: 32 x NV0000_CTRL_GPU_INVALID_ID */
                    memset(params, 0xff, 128);
                }
                u[7] = 0; /* NV_OK */
                return 0;
            }
            if (nr == 0x29 /* NV_ESC_RM_FREE */ && arg && sz >= 16) {
                uint32_t *u = (uint32_t *)arg;
                u[3] = 0; /* NV_OK */
                return 0;
            }
        }
        errno = ENOSYS;
        return -1;
    }
    return real_ioctl(fd, req, arg);
}
