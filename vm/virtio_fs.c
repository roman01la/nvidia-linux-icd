/*
 * virtio_fs.c — Modern Virtio 1.0 Filesystem Device (PCI 00:03.0, Device 0x105A)
 * Exposes a host macOS directory (e.g. /Users/<user>) to guest Linux via
 * native in-kernel virtio-fs (FUSE v7.31) with POSIX mmap/rename/symlink support,
 * Darwin<->Linux errno & open-flag translation, and UID/GID mapping to host user.
 */
#include "virtio_pci.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/param.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

/* Virtio-FS config space (40 bytes) */
struct virtio_fs_config {
    char     tag[36];
    uint32_t num_request_queues;
} __attribute__((packed));

/* FUSE v7.31 opcodes */
#define FUSE_LOOKUP         1U
#define FUSE_FORGET         2U
#define FUSE_GETATTR        3U
#define FUSE_SETATTR        4U
#define FUSE_READLINK       5U
#define FUSE_SYMLINK        6U
#define FUSE_MKNOD          8U
#define FUSE_MKDIR          9U
#define FUSE_UNLINK         10U
#define FUSE_RMDIR          11U
#define FUSE_RENAME         12U
#define FUSE_LINK           13U
#define FUSE_OPEN           14U
#define FUSE_READ           15U
#define FUSE_WRITE          16U
#define FUSE_STATFS         17U
#define FUSE_RELEASE        18U
#define FUSE_FSYNC          20U
#define FUSE_SETXATTR       21U
#define FUSE_GETXATTR       22U
#define FUSE_LISTXATTR      23U
#define FUSE_REMOVEXATTR    24U
#define FUSE_FLUSH          25U
#define FUSE_INIT           26U
#define FUSE_OPENDIR        27U
#define FUSE_READDIR        28U
#define FUSE_RELEASEDIR     29U
#define FUSE_FSYNCDIR       30U
#define FUSE_ACCESS         34U
#define FUSE_CREATE         35U
#define FUSE_INTERRUPT      36U
#define FUSE_DESTROY        38U
#define FUSE_BATCH_FORGET   42U
#define FUSE_FALLOCATE      43U
#define FUSE_READDIRPLUS    44U
#define FUSE_RENAME2        45U
#define FUSE_LSEEK          46U
#define FUSE_SYNCFS         50U
#define FUSE_STATX          52U

/* FUSE_INIT flags */
#define FUSE_ASYNC_READ         (1U << 0)
#define FUSE_BIG_WRITES         (1U << 5)
#define FUSE_ATOMIC_O_TRUNC     (1U << 3)
#define FUSE_DO_READDIRPLUS     (1U << 13)
#define FUSE_READDIRPLUS_AUTO   (1U << 14)
#define FUSE_ASYNC_DIO          (1U << 15)
#define FUSE_PARALLEL_DIROPS    (1U << 18)
#define FUSE_MAX_PAGES          (1U << 22)

/* FUSE_SETATTR valid bits */
#define FATTR_MODE      (1U << 0)
#define FATTR_UID       (1U << 1)
#define FATTR_GID       (1U << 2)
#define FATTR_SIZE      (1U << 3)
#define FATTR_ATIME     (1U << 4)
#define FATTR_MTIME     (1U << 5)
#define FATTR_FH        (1U << 6)
#define FATTR_ATIME_NOW (1U << 7)
#define FATTR_MTIME_NOW (1U << 8)

/* FUSE_GETATTR flags */
#define FUSE_GETATTR_FH (1U << 0)

/* FUSE wire structs (exact Linux 6.12 kernel ABI) */
struct fuse_in_header {
    uint32_t len;
    uint32_t opcode;
    uint64_t unique;
    uint64_t nodeid;
    uint32_t uid;
    uint32_t gid;
    uint32_t pid;
    uint16_t total_extlen;
    uint16_t padding;
} __attribute__((packed));

struct fuse_out_header {
    uint32_t len;
    int32_t  error;
    uint64_t unique;
} __attribute__((packed));

struct fuse_attr {
    uint64_t ino;
    uint64_t size;
    uint64_t blocks;
    uint64_t atime;
    uint64_t mtime;
    uint64_t ctime;
    uint32_t atimensec;
    uint32_t mtimensec;
    uint32_t ctimensec;
    uint32_t mode;
    uint32_t nlink;
    uint32_t uid;
    uint32_t gid;
    uint32_t rdev;
    uint32_t blksize;
    uint32_t flags;
} __attribute__((packed));

struct fuse_entry_out {
    uint64_t nodeid;
    uint64_t generation;
    uint64_t entry_valid;
    uint64_t attr_valid;
    uint32_t entry_valid_nsec;
    uint32_t attr_valid_nsec;
    struct fuse_attr attr;
} __attribute__((packed));

struct fuse_attr_out {
    uint64_t attr_valid;
    uint32_t attr_valid_nsec;
    uint32_t dummy;
    struct fuse_attr attr;
} __attribute__((packed));

struct fuse_init_in {
    uint32_t major;
    uint32_t minor;
    uint32_t max_readahead;
    uint32_t flags;
} __attribute__((packed));

struct fuse_init_out {
    uint32_t major;
    uint32_t minor;
    uint32_t max_readahead;
    uint32_t flags;
    uint16_t max_background;
    uint16_t congestion_threshold;
    uint32_t max_write;
    uint32_t time_gran;
    uint16_t max_pages;
    uint16_t map_alignment;
    uint32_t flags2;
    uint32_t unused[7];
} __attribute__((packed));

struct fuse_open_in {
    uint32_t flags;
    uint32_t open_flags;
} __attribute__((packed));

struct fuse_open_out {
    uint64_t fh;
    uint32_t open_flags;
    int32_t  backing_id;
} __attribute__((packed));

struct fuse_create_in {
    uint32_t flags;
    uint32_t mode;
    uint32_t umask;
    uint32_t open_flags;
} __attribute__((packed));

struct fuse_create_out {
    struct fuse_entry_out entry;
    struct fuse_open_out  open;
} __attribute__((packed));

struct fuse_read_in {
    uint64_t fh;
    uint64_t offset;
    uint32_t size;
    uint32_t read_flags;
    uint64_t lock_owner;
    uint32_t flags;
    uint32_t padding;
} __attribute__((packed));

struct fuse_write_in {
    uint64_t fh;
    uint64_t offset;
    uint32_t size;
    uint32_t write_flags;
    uint64_t lock_owner;
    uint32_t flags;
    uint32_t padding;
} __attribute__((packed));

struct fuse_write_out {
    uint32_t size;
    uint32_t padding;
} __attribute__((packed));

struct fuse_release_in {
    uint64_t fh;
    uint32_t flags;
    uint32_t release_flags;
    uint64_t lock_owner;
} __attribute__((packed));

struct fuse_flush_in {
    uint64_t fh;
    uint32_t unused;
    uint32_t padding;
    uint64_t lock_owner;
} __attribute__((packed));

struct fuse_fsync_in {
    uint64_t fh;
    uint32_t fsync_flags;
    uint32_t padding;
} __attribute__((packed));

struct fuse_getattr_in {
    uint32_t getattr_flags;
    uint32_t dummy;
    uint64_t fh;
} __attribute__((packed));

struct fuse_setattr_in {
    uint32_t valid;
    uint32_t padding;
    uint64_t fh;
    uint64_t size;
    uint64_t lock_owner;
    uint64_t atime;
    uint64_t mtime;
    uint64_t ctime;
    uint32_t atimensec;
    uint32_t mtimensec;
    uint32_t ctimensec;
    uint32_t mode;
    uint32_t unused4;
    uint32_t uid;
    uint32_t gid;
    uint32_t unused5;
} __attribute__((packed));

struct fuse_mkdir_in {
    uint32_t mode;
    uint32_t umask;
} __attribute__((packed));

struct fuse_mknod_in {
    uint32_t mode;
    uint32_t rdev;
    uint32_t umask;
    uint32_t padding;
} __attribute__((packed));

struct fuse_rename_in {
    uint64_t newdir;
} __attribute__((packed));

struct fuse_rename2_in {
    uint64_t newdir;
    uint32_t flags;
    uint32_t padding;
} __attribute__((packed));

struct fuse_link_in {
    uint64_t oldnodeid;
} __attribute__((packed));

struct fuse_access_in {
    uint32_t mask;
    uint32_t padding;
} __attribute__((packed));

struct fuse_fallocate_in {
    uint64_t fh;
    uint64_t offset;
    uint64_t length;
    uint32_t mode;
    uint32_t padding;
} __attribute__((packed));

struct fuse_lseek_in {
    uint64_t fh;
    uint64_t offset;
    uint32_t whence;
    uint32_t padding;
} __attribute__((packed));

struct fuse_lseek_out {
    uint64_t offset;
} __attribute__((packed));

struct fuse_forget_in {
    uint64_t nlookup;
} __attribute__((packed));

struct fuse_batch_forget_in {
    uint32_t count;
    uint32_t dummy;
} __attribute__((packed));

struct fuse_forget_one {
    uint64_t nodeid;
    uint64_t nlookup;
} __attribute__((packed));

struct fuse_dirent {
    uint64_t ino;
    uint64_t off;
    uint32_t namelen;
    uint32_t type;
    char     name[];
} __attribute__((packed));

struct fuse_kstatfs {
    uint64_t blocks;
    uint64_t bfree;
    uint64_t bavail;
    uint64_t files;
    uint64_t ffree;
    uint32_t bsize;
    uint32_t namelen;
    uint32_t frsize;
    uint32_t padding;
    uint32_t spare[6];
} __attribute__((packed));

/* =========================================================================
 * Darwin <-> Linux Errno & Open Flag Translation
 * ========================================================================= */
static int32_t darwin_errno_to_linux(int e) {
    if (e <= 0) return 0;
    /* 1..34 are identical between Darwin and Linux ARM64 */
    if (e <= 34) return e;
    switch (e) {
    case EAGAIN:        return 11;  /* Linux EAGAIN */
    case EDEADLK:       return 35;  /* Linux EDEADLK */
    case ENAMETOOLONG:  return 36;  /* Linux ENAMETOOLONG */
    case ENOLCK:        return 37;  /* Linux ENOLCK */
    case ENOSYS:        return 38;  /* Linux ENOSYS */
    case ENOTEMPTY:     return 39;  /* Linux ENOTEMPTY */
    case ELOOP:         return 40;  /* Linux ELOOP */
    case ENODATA:       return 61;  /* Linux ENODATA */
    case EOVERFLOW:     return 75;  /* Linux EOVERFLOW */
    case EOPNOTSUPP:    return 95;  /* Linux EOPNOTSUPP */
    case EDQUOT:        return 122; /* Linux EDQUOT */
    case ESTALE:        return 116; /* Linux ESTALE */
    default:            return 5;   /* EIO */
    }
}

static int linux_flags_to_darwin(uint32_t lf) {
    int df = 0;
    switch (lf & 3U) {
    case 0: df = O_RDONLY; break;
    case 1: df = O_WRONLY; break;
    case 2: df = O_RDWR;   break;
    default: df = O_RDONLY; break;
    }
    if (lf & 00000100U) df |= O_CREAT;
    if (lf & 00000200U) df |= O_EXCL;
    if (lf & 00001000U) df |= O_TRUNC;
    if (lf & 00002000U) df |= O_APPEND;
    if (lf & 00004000U) df |= O_NONBLOCK;
    if (lf & 00040000U) df |= O_DIRECTORY;
    if (lf & 00100000U) df |= O_NOFOLLOW;
    return df;
}

/* =========================================================================
 * Inode & Open-File Handle Tables
 * ========================================================================= */
#define VFS_INODE_BUCKETS 4096U
#define VFS_MAX_OPEN_FH   2048U

typedef struct vfs_inode {
    uint64_t          nodeid;
    uint64_t          dev;
    uint64_t          ino;
    uint64_t          nlookup;
    char             *relpath; /* "" for root, otherwise "sub/dir/file" */
    struct vfs_inode *next_id;
    struct vfs_inode *next_key;
} vfs_inode_t;

typedef struct {
    char    *name;
    uint64_t ino;
    uint32_t type;
} vfs_dir_ent_t;

typedef struct {
    bool           in_use;
    bool           is_dir;
    int            fd;
    uint64_t       nodeid;
    vfs_dir_ent_t *ents;
    size_t         nent;
} vfs_fh_t;

typedef struct {
    virtio_pci_dev_t      *dev;
    struct virtio_fs_config cfg;
    char                   root_dir[PATH_MAX];
    size_t                 root_len;
    uid_t                  host_uid;
    gid_t                  host_gid;

    pthread_mutex_t        fs_mtx;
    uint64_t               next_nodeid;
    vfs_inode_t           *by_id[VFS_INODE_BUCKETS];
    vfs_inode_t           *by_key[VFS_INODE_BUCKETS];
    vfs_fh_t               fhs[VFS_MAX_OPEN_FH];
    uint64_t               next_fh_gen;

    pthread_t              worker;
    bool                   worker_started;
    pthread_mutex_t        q_mtx;
    pthread_cond_t         q_cond;
    bool                   stop;
    uint64_t               kick_seq;
    uint64_t               req_count;
} virtio_fs_state_t;

static uint32_t hash_u64(uint64_t v) {
    v ^= v >> 33;
    v *= 0xff51afd7ed558ccdULL;
    v ^= v >> 33;
    return (uint32_t)(v & (VFS_INODE_BUCKETS - 1U));
}

static uint32_t hash_dev_ino(uint64_t dev, uint64_t ino) {
    return hash_u64((dev * 11400714819323198485ULL) ^ ino);
}

static vfs_inode_t *inode_find_by_id(virtio_fs_state_t *st, uint64_t nodeid) {
    for (vfs_inode_t *n = st->by_id[hash_u64(nodeid)]; n; n = n->next_id) {
        if (n->nodeid == nodeid) return n;
    }
    return NULL;
}

static vfs_inode_t *inode_find_by_key(virtio_fs_state_t *st, uint64_t dev, uint64_t ino) {
    for (vfs_inode_t *n = st->by_key[hash_dev_ino(dev, ino)]; n; n = n->next_key) {
        if (n->dev == dev && n->ino == ino) return n;
    }
    return NULL;
}

static vfs_inode_t *inode_get_or_create(virtio_fs_state_t *st, const struct stat *sb,
                                        const char *relpath, bool bump_lookup) {
    vfs_inode_t *n = inode_find_by_key(st, (uint64_t)sb->st_dev, (uint64_t)sb->st_ino);
    if (n) {
        if (bump_lookup) n->nlookup++;
        if (relpath && strcmp(n->relpath, relpath) != 0) {
            char *dup = strdup(relpath);
            if (dup) { free(n->relpath); n->relpath = dup; }
        }
        return n;
    }
    n = (vfs_inode_t *)calloc(1, sizeof(*n));
    if (!n) return NULL;
    n->nodeid = st->next_nodeid++;
    n->dev = (uint64_t)sb->st_dev;
    n->ino = (uint64_t)sb->st_ino;
    n->nlookup = bump_lookup ? 1 : 0;
    n->relpath = strdup(relpath ? relpath : "");
    if (!n->relpath) { free(n); return NULL; }

    uint32_t bi = hash_u64(n->nodeid);
    n->next_id = st->by_id[bi];
    st->by_id[bi] = n;

    uint32_t bk = hash_dev_ino(n->dev, n->ino);
    n->next_key = st->by_key[bk];
    st->by_key[bk] = n;
    return n;
}

static void inode_forget(virtio_fs_state_t *st, uint64_t nodeid, uint64_t nlookup) {
    if (nodeid <= 1) return; /* Never evict root inode 1 */
    uint32_t bi = hash_u64(nodeid);
    vfs_inode_t **pp = &st->by_id[bi];
    while (*pp && (*pp)->nodeid != nodeid) pp = &(*pp)->next_id;
    vfs_inode_t *n = *pp;
    if (!n) return;
    if (n->nlookup > nlookup) {
        n->nlookup -= nlookup;
        return;
    }
    /* Remove from both hash tables */
    *pp = n->next_id;
    uint32_t bk = hash_dev_ino(n->dev, n->ino);
    vfs_inode_t **pk = &st->by_key[bk];
    while (*pk && *pk != n) pk = &(*pk)->next_key;
    if (*pk == n) *pk = n->next_key;
    free(n->relpath);
    free(n);
}

static void inode_rename_prefix(virtio_fs_state_t *st, const char *old_rel, const char *new_rel) {
    size_t olen = strlen(old_rel);
    size_t nlen = strlen(new_rel);
    for (uint32_t b = 0; b < VFS_INODE_BUCKETS; b++) {
        for (vfs_inode_t *n = st->by_id[b]; n; n = n->next_id) {
            if (n->nodeid == 1) continue;
            if (strcmp(n->relpath, old_rel) == 0) {
                char *dup = strdup(new_rel);
                if (dup) { free(n->relpath); n->relpath = dup; }
            } else if (olen > 0 && strncmp(n->relpath, old_rel, olen) == 0 && n->relpath[olen] == '/') {
                size_t tail_len = strlen(n->relpath + olen);
                char *dup = (char *)malloc(nlen + tail_len + 1);
                if (dup) {
                    memcpy(dup, new_rel, nlen);
                    memcpy(dup + nlen, n->relpath + olen, tail_len + 1);
                    free(n->relpath);
                    n->relpath = dup;
                }
            }
        }
    }
}

static bool valid_name_component(const char *name) {
    if (!name || !name[0]) return false;
    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) return false;
    if (strchr(name, '/') != NULL) return false;
    return true;
}

static bool build_full_path(virtio_fs_state_t *st, const char *rel, char *out, size_t cap) {
    if (!rel || !rel[0]) {
        if (st->root_len >= cap) return false;
        memcpy(out, st->root_dir, st->root_len + 1);
        return true;
    }
    int n = snprintf(out, cap, "%s/%s", st->root_dir, rel);
    return n > 0 && (size_t)n < cap;
}

static bool join_relpath(const char *parent_rel, const char *name, char *out, size_t cap) {
    if (!valid_name_component(name)) return false;
    if (!parent_rel || !parent_rel[0]) {
        int n = snprintf(out, cap, "%s", name);
        return n > 0 && (size_t)n < cap;
    }
    int n = snprintf(out, cap, "%s/%s", parent_rel, name);
    return n > 0 && (size_t)n < cap;
}

static void stat_to_fuse_attr(virtio_fs_state_t *st, const struct stat *sb, struct fuse_attr *a) {
    memset(a, 0, sizeof(*a));
    a->ino       = (uint64_t)sb->st_ino;
    a->size      = (uint64_t)sb->st_size;
    a->blocks    = (uint64_t)sb->st_blocks;
    a->atime     = (uint64_t)sb->st_atimespec.tv_sec;
    a->atimensec = (uint32_t)sb->st_atimespec.tv_nsec;
    a->mtime     = (uint64_t)sb->st_mtimespec.tv_sec;
    a->mtimensec = (uint32_t)sb->st_mtimespec.tv_nsec;
    a->ctime     = (uint64_t)sb->st_ctimespec.tv_sec;
    a->ctimensec = (uint32_t)sb->st_ctimespec.tv_nsec;
    a->mode      = (uint32_t)sb->st_mode;
    a->nlink     = (uint32_t)sb->st_nlink;
    /* Map host user's files to guest root (0:0) so guest scripts/Python have seamless RW */
    a->uid       = (sb->st_uid == st->host_uid) ? 0U : (uint32_t)sb->st_uid;
    a->gid       = (sb->st_gid == st->host_gid) ? 0U : (uint32_t)sb->st_gid;
    a->rdev      = (uint32_t)sb->st_rdev;
    a->blksize   = (uint32_t)(sb->st_blksize ? sb->st_blksize : 4096);
}

static uint64_t fh_alloc(virtio_fs_state_t *st, int fd, bool is_dir, uint64_t nodeid) {
    for (uint32_t i = 1; i < VFS_MAX_OPEN_FH; i++) {
        if (!st->fhs[i].in_use) {
            st->fhs[i].in_use = true;
            st->fhs[i].is_dir = is_dir;
            st->fhs[i].fd = fd;
            st->fhs[i].nodeid = nodeid;
            st->fhs[i].ents = NULL;
            st->fhs[i].nent = 0;
            return (uint64_t)i;
        }
    }
    return 0;
}

static vfs_fh_t *fh_get(virtio_fs_state_t *st, uint64_t fh) {
    if (fh == 0 || fh >= VFS_MAX_OPEN_FH) return NULL;
    if (!st->fhs[fh].in_use) return NULL;
    return &st->fhs[fh];
}

static void fh_free_dir_ents(vfs_fh_t *f) {
    if (f->ents) {
        for (size_t i = 0; i < f->nent; i++) free(f->ents[i].name);
        free(f->ents);
        f->ents = NULL;
        f->nent = 0;
    }
}

static void fh_release(virtio_fs_state_t *st, uint64_t fh) {
    vfs_fh_t *f = fh_get(st, fh);
    if (!f) return;
    fh_free_dir_ents(f);
    if (f->fd >= 0) close(f->fd);
    f->fd = -1;
    f->in_use = false;
}

static int fh_load_dir_ents(vfs_fh_t *f, const char *full_path) {
    fh_free_dir_ents(f);
    DIR *dp = opendir(full_path);
    if (!dp) return -errno;
    size_t cap = 64, n = 0;
    vfs_dir_ent_t *ents = (vfs_dir_ent_t *)malloc(cap * sizeof(*ents));
    if (!ents) { closedir(dp); return -ENOMEM; }
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (n == cap) {
            cap *= 2;
            vfs_dir_ent_t *nb = (vfs_dir_ent_t *)realloc(ents, cap * sizeof(*ents));
            if (!nb) break;
            ents = nb;
        }
        ents[n].name = strdup(de->d_name);
        ents[n].ino  = (uint64_t)de->d_ino;
        ents[n].type = (uint32_t)de->d_type;
        n++;
    }
    closedir(dp);
    f->ents = ents;
    f->nent = n;
    return 0;
}

/* =========================================================================
 * FUSE Request Dispatch
 * ========================================================================= */
static void send_fuse_reply(virtio_pci_dev_t *dev, uint16_t qidx, uint16_t head,
                            const virtio_iov_t *iov, uint32_t niov,
                            uint64_t unique, int32_t linux_err,
                            const void *payload, size_t pay_len) {
    struct fuse_out_header oh;
    oh.unique = unique;
    oh.error  = linux_err ? -abs(linux_err) : 0;
    oh.len    = (uint32_t)(sizeof(oh) + (oh.error == 0 ? pay_len : 0));

    size_t written = virtio_iov_write(iov, niov, 0, &oh, sizeof(oh));
    if (oh.error == 0 && pay_len > 0 && payload) {
        written += virtio_iov_write(iov, niov, sizeof(oh), payload, pay_len);
    }
    virtio_vq_push(dev, qidx, head, (uint32_t)written);
}

static void fs_handle_req(virtio_fs_state_t *st, uint16_t qidx, uint16_t head,
                          const virtio_iov_t *iov, uint32_t niov) {
    struct fuse_in_header ih;
    if (virtio_iov_read(iov, niov, 0, &ih, sizeof(ih)) < sizeof(ih)) {
        virtio_vq_push(st->dev, qidx, head, 0);
        return;
    }
    st->req_count++;

    size_t body_len = (ih.len > sizeof(ih)) ? (ih.len - sizeof(ih)) : 0;
    if (ih.total_extlen > 0 && body_len >= ih.total_extlen) {
        body_len -= ih.total_extlen;
    }

    uint8_t stack_buf[4096];
    uint8_t *body = stack_buf;
    if (body_len > sizeof(stack_buf)) {
        body = (uint8_t *)malloc(body_len + 1);
        if (!body) {
            send_fuse_reply(st->dev, qidx, head, iov, niov, ih.unique, ENOMEM, NULL, 0);
            return;
        }
    }
    if (body_len > 0) {
        virtio_iov_read(iov, niov, sizeof(ih), body, body_len);
    }
    if (body_len < sizeof(stack_buf)) body[body_len] = 0;

    /* No-reply opcodes */
    if (ih.opcode == FUSE_FORGET) {
        if (body_len >= sizeof(struct fuse_forget_in)) {
            struct fuse_forget_in fin;
            memcpy(&fin, body, sizeof(fin));
            pthread_mutex_lock(&st->fs_mtx);
            inode_forget(st, ih.nodeid, fin.nlookup);
            pthread_mutex_unlock(&st->fs_mtx);
        }
        if (body != stack_buf) free(body);
        virtio_vq_push(st->dev, qidx, head, 0);
        return;
    }
    if (ih.opcode == FUSE_BATCH_FORGET) {
        if (body_len >= sizeof(struct fuse_batch_forget_in)) {
            struct fuse_batch_forget_in bfin;
            memcpy(&bfin, body, sizeof(bfin));
            const struct fuse_forget_one *ones =
                (const struct fuse_forget_one *)(body + sizeof(bfin));
            size_t max_cnt = (body_len - sizeof(bfin)) / sizeof(struct fuse_forget_one);
            uint32_t cnt = bfin.count < max_cnt ? bfin.count : (uint32_t)max_cnt;
            pthread_mutex_lock(&st->fs_mtx);
            for (uint32_t i = 0; i < cnt; i++) {
                inode_forget(st, ones[i].nodeid, ones[i].nlookup);
            }
            pthread_mutex_unlock(&st->fs_mtx);
        }
        if (body != stack_buf) free(body);
        virtio_vq_push(st->dev, qidx, head, 0);
        return;
    }
    if (ih.opcode == FUSE_INTERRUPT) {
        if (body != stack_buf) free(body);
        virtio_vq_push(st->dev, qidx, head, 0);
        return;
    }

    int32_t err = 0;
    uint8_t rep_stack[4096];
    uint8_t *rep = rep_stack;
    size_t rep_len = 0;

    pthread_mutex_lock(&st->fs_mtx);

    switch (ih.opcode) {
    case FUSE_INIT: {
        struct fuse_init_in in;
        memset(&in, 0, sizeof(in));
        if (body_len >= sizeof(in)) memcpy(&in, body, sizeof(in));
        struct fuse_init_out out;
        memset(&out, 0, sizeof(out));
        out.major = 7;
        out.minor = (in.minor < 31U) ? in.minor : 31U;
        out.max_readahead = 128U * 1024U;
        uint32_t want = FUSE_ASYNC_READ | FUSE_BIG_WRITES | FUSE_ATOMIC_O_TRUNC |
                        FUSE_DO_READDIRPLUS | FUSE_READDIRPLUS_AUTO |
                        FUSE_PARALLEL_DIROPS | FUSE_MAX_PAGES;
        out.flags = in.flags & want;
        out.max_background = 32;
        out.congestion_threshold = 24;
        out.max_write = 128U * 1024U;
        out.time_gran = 1;
        out.max_pages = 32; /* 128 KiB */
        memcpy(rep, &out, sizeof(out));
        rep_len = sizeof(out);
        break;
    }
    case FUSE_DESTROY:
        rep_len = 0;
        break;

    case FUSE_LOOKUP: {
        vfs_inode_t *parent = inode_find_by_id(st, ih.nodeid);
        const char *name = (const char *)body;
        char rel[PATH_MAX], full[PATH_MAX];
        if (!parent || !join_relpath(parent->relpath, name, rel, sizeof(rel)) ||
            !build_full_path(st, rel, full, sizeof(full))) {
            err = ENOENT;
            break;
        }
        struct stat sb;
        if (lstat(full, &sb) != 0) {
            err = darwin_errno_to_linux(errno);
            break;
        }
        vfs_inode_t *child = inode_get_or_create(st, &sb, rel, true);
        if (!child) { err = ENOMEM; break; }
        struct fuse_entry_out eo;
        memset(&eo, 0, sizeof(eo));
        eo.nodeid = child->nodeid;
        eo.generation = 1;
        eo.entry_valid = 1;
        eo.attr_valid = 1;
        stat_to_fuse_attr(st, &sb, &eo.attr);
        memcpy(rep, &eo, sizeof(eo));
        rep_len = sizeof(eo);
        break;
    }

    case FUSE_GETATTR: {
        struct fuse_getattr_in gin;
        memset(&gin, 0, sizeof(gin));
        if (body_len >= sizeof(gin)) memcpy(&gin, body, sizeof(gin));
        struct stat sb;
        int rc = -1;
        if ((gin.getattr_flags & FUSE_GETATTR_FH) && gin.fh) {
            vfs_fh_t *f = fh_get(st, gin.fh);
            if (f && f->fd >= 0) rc = fstat(f->fd, &sb);
        }
        if (rc != 0) {
            vfs_inode_t *n = inode_find_by_id(st, ih.nodeid);
            char full[PATH_MAX];
            if (!n || !build_full_path(st, n->relpath, full, sizeof(full))) {
                err = ENOENT;
                break;
            }
            rc = lstat(full, &sb);
        }
        if (rc != 0) { err = darwin_errno_to_linux(errno); break; }
        struct fuse_attr_out ao;
        memset(&ao, 0, sizeof(ao));
        ao.attr_valid = 1;
        stat_to_fuse_attr(st, &sb, &ao.attr);
        memcpy(rep, &ao, sizeof(ao));
        rep_len = sizeof(ao);
        break;
    }

    case FUSE_SETATTR: {
        if (body_len < sizeof(struct fuse_setattr_in)) { err = EINVAL; break; }
        struct fuse_setattr_in sin;
        memcpy(&sin, body, sizeof(sin));
        vfs_inode_t *n = inode_find_by_id(st, ih.nodeid);
        char full[PATH_MAX];
        if (!n || !build_full_path(st, n->relpath, full, sizeof(full))) {
            err = ENOENT;
            break;
        }
        int open_fd = -1;
        if ((sin.valid & FATTR_FH) && sin.fh) {
            vfs_fh_t *f = fh_get(st, sin.fh);
            if (f && f->fd >= 0) open_fd = f->fd;
        }
        if (sin.valid & FATTR_SIZE) {
            int rc = (open_fd >= 0) ? ftruncate(open_fd, (off_t)sin.size)
                                    : truncate(full, (off_t)sin.size);
            if (rc != 0) { err = darwin_errno_to_linux(errno); break; }
        }
        if (sin.valid & FATTR_MODE) {
            int rc = (open_fd >= 0) ? fchmod(open_fd, (mode_t)(sin.mode & 07777U))
                                    : chmod(full, (mode_t)(sin.mode & 07777U));
            if (rc != 0) { err = darwin_errno_to_linux(errno); break; }
        }
        if (sin.valid & (FATTR_ATIME | FATTR_MTIME | FATTR_ATIME_NOW | FATTR_MTIME_NOW)) {
            struct timespec ts[2];
            ts[0].tv_sec = (time_t)sin.atime;
            ts[0].tv_nsec = (sin.valid & FATTR_ATIME_NOW) ? UTIME_NOW
                          : ((sin.valid & FATTR_ATIME) ? (long)sin.atimensec : UTIME_OMIT);
            ts[1].tv_sec = (time_t)sin.mtime;
            ts[1].tv_nsec = (sin.valid & FATTR_MTIME_NOW) ? UTIME_NOW
                          : ((sin.valid & FATTR_MTIME) ? (long)sin.mtimensec : UTIME_OMIT);
            int rc = (open_fd >= 0) ? futimens(open_fd, ts)
                                    : utimensat(AT_FDCWD, full, ts, AT_SYMLINK_NOFOLLOW);
            if (rc != 0) { err = darwin_errno_to_linux(errno); break; }
        }
        struct stat sb;
        int rc = (open_fd >= 0) ? fstat(open_fd, &sb) : lstat(full, &sb);
        if (rc != 0) { err = darwin_errno_to_linux(errno); break; }
        struct fuse_attr_out ao;
        memset(&ao, 0, sizeof(ao));
        ao.attr_valid = 1;
        stat_to_fuse_attr(st, &sb, &ao.attr);
        memcpy(rep, &ao, sizeof(ao));
        rep_len = sizeof(ao);
        break;
    }

    case FUSE_READLINK: {
        vfs_inode_t *n = inode_find_by_id(st, ih.nodeid);
        char full[PATH_MAX];
        if (!n || !build_full_path(st, n->relpath, full, sizeof(full))) {
            err = ENOENT;
            break;
        }
        ssize_t r = readlink(full, (char *)rep, sizeof(rep_stack) - 1);
        if (r < 0) { err = darwin_errno_to_linux(errno); break; }
        rep_len = (size_t)r;
        break;
    }

    case FUSE_SYMLINK: {
        vfs_inode_t *parent = inode_find_by_id(st, ih.nodeid);
        const char *name = (const char *)body;
        size_t nlen = strnlen(name, body_len);
        if (!parent || nlen + 1 >= body_len) { err = EINVAL; break; }
        const char *target = (const char *)(body + nlen + 1);
        char rel[PATH_MAX], full[PATH_MAX];
        if (!join_relpath(parent->relpath, name, rel, sizeof(rel)) ||
            !build_full_path(st, rel, full, sizeof(full))) {
            err = EINVAL;
            break;
        }
        if (symlink(target, full) != 0) { err = darwin_errno_to_linux(errno); break; }
        struct stat sb;
        if (lstat(full, &sb) != 0) { err = darwin_errno_to_linux(errno); break; }
        vfs_inode_t *child = inode_get_or_create(st, &sb, rel, true);
        if (!child) { err = ENOMEM; break; }
        struct fuse_entry_out eo;
        memset(&eo, 0, sizeof(eo));
        eo.nodeid = child->nodeid;
        eo.generation = 1;
        eo.entry_valid = 1;
        eo.attr_valid = 1;
        stat_to_fuse_attr(st, &sb, &eo.attr);
        memcpy(rep, &eo, sizeof(eo));
        rep_len = sizeof(eo);
        break;
    }

    case FUSE_MKNOD: {
        if (body_len <= sizeof(struct fuse_mknod_in)) { err = EINVAL; break; }
        struct fuse_mknod_in mn;
        memcpy(&mn, body, sizeof(mn));
        const char *name = (const char *)(body + sizeof(mn));
        vfs_inode_t *parent = inode_find_by_id(st, ih.nodeid);
        char rel[PATH_MAX], full[PATH_MAX];
        if (!parent || !join_relpath(parent->relpath, name, rel, sizeof(rel)) ||
            !build_full_path(st, rel, full, sizeof(full))) {
            err = EINVAL;
            break;
        }
        mode_t mode = (mode_t)(mn.mode & ~mn.umask & 07777U);
        if (S_ISREG(mn.mode)) {
            int fd = open(full, O_CREAT | O_EXCL | O_WRONLY, mode ? mode : 0644);
            if (fd < 0) { err = darwin_errno_to_linux(errno); break; }
            close(fd);
        } else if (S_ISFIFO(mn.mode)) {
            if (mkfifo(full, mode ? mode : 0644) != 0) { err = darwin_errno_to_linux(errno); break; }
        } else {
            err = EPERM;
            break;
        }
        struct stat sb;
        if (lstat(full, &sb) != 0) { err = darwin_errno_to_linux(errno); break; }
        vfs_inode_t *child = inode_get_or_create(st, &sb, rel, true);
        if (!child) { err = ENOMEM; break; }
        struct fuse_entry_out eo;
        memset(&eo, 0, sizeof(eo));
        eo.nodeid = child->nodeid;
        eo.generation = 1;
        eo.entry_valid = 1;
        eo.attr_valid = 1;
        stat_to_fuse_attr(st, &sb, &eo.attr);
        memcpy(rep, &eo, sizeof(eo));
        rep_len = sizeof(eo);
        break;
    }

    case FUSE_MKDIR: {
        if (body_len <= sizeof(struct fuse_mkdir_in)) { err = EINVAL; break; }
        struct fuse_mkdir_in min;
        memcpy(&min, body, sizeof(min));
        const char *name = (const char *)(body + sizeof(min));
        vfs_inode_t *parent = inode_find_by_id(st, ih.nodeid);
        char rel[PATH_MAX], full[PATH_MAX];
        if (!parent || !join_relpath(parent->relpath, name, rel, sizeof(rel)) ||
            !build_full_path(st, rel, full, sizeof(full))) {
            err = EINVAL;
            break;
        }
        if (mkdir(full, (mode_t)(min.mode & ~min.umask & 07777U)) != 0) {
            err = darwin_errno_to_linux(errno);
            break;
        }
        struct stat sb;
        if (lstat(full, &sb) != 0) { err = darwin_errno_to_linux(errno); break; }
        vfs_inode_t *child = inode_get_or_create(st, &sb, rel, true);
        if (!child) { err = ENOMEM; break; }
        struct fuse_entry_out eo;
        memset(&eo, 0, sizeof(eo));
        eo.nodeid = child->nodeid;
        eo.generation = 1;
        eo.entry_valid = 1;
        eo.attr_valid = 1;
        stat_to_fuse_attr(st, &sb, &eo.attr);
        memcpy(rep, &eo, sizeof(eo));
        rep_len = sizeof(eo);
        break;
    }

    case FUSE_UNLINK: {
        vfs_inode_t *parent = inode_find_by_id(st, ih.nodeid);
        const char *name = (const char *)body;
        char rel[PATH_MAX], full[PATH_MAX];
        if (!parent || !join_relpath(parent->relpath, name, rel, sizeof(rel)) ||
            !build_full_path(st, rel, full, sizeof(full))) {
            err = ENOENT;
            break;
        }
        if (unlink(full) != 0) err = darwin_errno_to_linux(errno);
        break;
    }

    case FUSE_RMDIR: {
        vfs_inode_t *parent = inode_find_by_id(st, ih.nodeid);
        const char *name = (const char *)body;
        char rel[PATH_MAX], full[PATH_MAX];
        if (!parent || !join_relpath(parent->relpath, name, rel, sizeof(rel)) ||
            !build_full_path(st, rel, full, sizeof(full))) {
            err = ENOENT;
            break;
        }
        if (rmdir(full) != 0) err = darwin_errno_to_linux(errno);
        break;
    }

    case FUSE_RENAME:
    case FUSE_RENAME2: {
        uint64_t newdir = 0;
        uint32_t rflags = 0;
        size_t hdr_sz = (ih.opcode == FUSE_RENAME)
                            ? sizeof(struct fuse_rename_in)
                            : sizeof(struct fuse_rename2_in);
        if (body_len <= hdr_sz) { err = EINVAL; break; }
        if (ih.opcode == FUSE_RENAME) {
            struct fuse_rename_in ri;
            memcpy(&ri, body, sizeof(ri));
            newdir = ri.newdir;
        } else {
            struct fuse_rename2_in r2;
            memcpy(&r2, body, sizeof(r2));
            newdir = r2.newdir;
            rflags = r2.flags;
        }
        const char *oldname = (const char *)(body + hdr_sz);
        size_t olen = strnlen(oldname, body_len - hdr_sz);
        if (hdr_sz + olen + 1 >= body_len) { err = EINVAL; break; }
        const char *newname = (const char *)(body + hdr_sz + olen + 1);

        vfs_inode_t *op = inode_find_by_id(st, ih.nodeid);
        vfs_inode_t *np = inode_find_by_id(st, newdir);
        char orel[PATH_MAX], nrel[PATH_MAX], ofull[PATH_MAX], nfull[PATH_MAX];
        if (!op || !np ||
            !join_relpath(op->relpath, oldname, orel, sizeof(orel)) ||
            !join_relpath(np->relpath, newname, nrel, sizeof(nrel)) ||
            !build_full_path(st, orel, ofull, sizeof(ofull)) ||
            !build_full_path(st, nrel, nfull, sizeof(nfull))) {
            err = ENOENT;
            break;
        }
        int rc = 0;
        if (rflags == 0) {
            rc = rename(ofull, nfull);
        } else if (rflags == 1U /* RENAME_NOREPLACE */) {
            rc = renamex_np(ofull, nfull, RENAME_EXCL);
        } else if (rflags == 2U /* RENAME_EXCHANGE */) {
            rc = renamex_np(ofull, nfull, RENAME_SWAP);
        } else {
            err = EINVAL;
            break;
        }
        if (rc != 0) {
            err = darwin_errno_to_linux(errno);
            break;
        }
        if (rflags != 2U) {
            inode_rename_prefix(st, orel, nrel);
        }
        break;
    }

    case FUSE_LINK: {
        if (body_len <= sizeof(struct fuse_link_in)) { err = EINVAL; break; }
        struct fuse_link_in li;
        memcpy(&li, body, sizeof(li));
        const char *newname = (const char *)(body + sizeof(li));
        vfs_inode_t *oldn = inode_find_by_id(st, li.oldnodeid);
        vfs_inode_t *newp = inode_find_by_id(st, ih.nodeid);
        char nrel[PATH_MAX], ofull[PATH_MAX], nfull[PATH_MAX];
        if (!oldn || !newp ||
            !build_full_path(st, oldn->relpath, ofull, sizeof(ofull)) ||
            !join_relpath(newp->relpath, newname, nrel, sizeof(nrel)) ||
            !build_full_path(st, nrel, nfull, sizeof(nfull))) {
            err = ENOENT;
            break;
        }
        if (link(ofull, nfull) != 0) { err = darwin_errno_to_linux(errno); break; }
        struct stat sb;
        if (lstat(nfull, &sb) != 0) { err = darwin_errno_to_linux(errno); break; }
        vfs_inode_t *child = inode_get_or_create(st, &sb, nrel, true);
        if (!child) { err = ENOMEM; break; }
        struct fuse_entry_out eo;
        memset(&eo, 0, sizeof(eo));
        eo.nodeid = child->nodeid;
        eo.generation = 1;
        eo.entry_valid = 1;
        eo.attr_valid = 1;
        stat_to_fuse_attr(st, &sb, &eo.attr);
        memcpy(rep, &eo, sizeof(eo));
        rep_len = sizeof(eo);
        break;
    }

    case FUSE_CREATE: {
        if (body_len <= sizeof(struct fuse_create_in)) { err = EINVAL; break; }
        struct fuse_create_in ci;
        memcpy(&ci, body, sizeof(ci));
        const char *name = (const char *)(body + sizeof(ci));
        vfs_inode_t *parent = inode_find_by_id(st, ih.nodeid);
        char rel[PATH_MAX], full[PATH_MAX];
        if (!parent || !join_relpath(parent->relpath, name, rel, sizeof(rel)) ||
            !build_full_path(st, rel, full, sizeof(full))) {
            err = EINVAL;
            break;
        }
        int dflags = linux_flags_to_darwin(ci.flags) | O_CREAT;
        mode_t mode = (mode_t)((ci.mode & ~ci.umask) & 07777U);
        if (mode == 0) mode = 0644;
        int fd = open(full, dflags, mode);
        if (fd < 0) { err = darwin_errno_to_linux(errno); break; }
        struct stat sb;
        if (fstat(fd, &sb) != 0) { int e = errno; close(fd); err = darwin_errno_to_linux(e); break; }
        vfs_inode_t *child = inode_get_or_create(st, &sb, rel, true);
        if (!child) { close(fd); err = ENOMEM; break; }
        uint64_t fh = fh_alloc(st, fd, false, child->nodeid);
        if (!fh) { close(fd); err = EMFILE; break; }
        struct fuse_create_out co;
        memset(&co, 0, sizeof(co));
        co.entry.nodeid = child->nodeid;
        co.entry.generation = 1;
        co.entry.entry_valid = 1;
        co.entry.attr_valid = 1;
        stat_to_fuse_attr(st, &sb, &co.entry.attr);
        co.open.fh = fh;
        memcpy(rep, &co, sizeof(co));
        rep_len = sizeof(co);
        break;
    }

    case FUSE_OPEN: {
        struct fuse_open_in oi;
        memset(&oi, 0, sizeof(oi));
        if (body_len >= sizeof(oi)) memcpy(&oi, body, sizeof(oi));
        vfs_inode_t *n = inode_find_by_id(st, ih.nodeid);
        char full[PATH_MAX];
        if (!n || !build_full_path(st, n->relpath, full, sizeof(full))) {
            err = ENOENT;
            break;
        }
        int dflags = linux_flags_to_darwin(oi.flags) & ~O_CREAT;
        int fd = open(full, dflags);
        if (fd < 0) { err = darwin_errno_to_linux(errno); break; }
        uint64_t fh = fh_alloc(st, fd, false, ih.nodeid);
        if (!fh) { close(fd); err = EMFILE; break; }
        struct fuse_open_out oo;
        memset(&oo, 0, sizeof(oo));
        oo.fh = fh;
        memcpy(rep, &oo, sizeof(oo));
        rep_len = sizeof(oo);
        break;
    }

    case FUSE_READ: {
        if (body_len < sizeof(struct fuse_read_in)) { err = EINVAL; break; }
        struct fuse_read_in ri;
        memcpy(&ri, body, sizeof(ri));
        vfs_fh_t *f = fh_get(st, ri.fh);
        if (!f || f->fd < 0) { err = EBADF; break; }
        int fd = f->fd;
        uint32_t sz = ri.size;
        if (sz > 1024U * 1024U) sz = 1024U * 1024U;
        if (sz > sizeof(rep_stack)) {
            rep = (uint8_t *)malloc(sz);
            if (!rep) { rep = rep_stack; err = ENOMEM; break; }
        }
        /* Drop lock during blocking pread */
        pthread_mutex_unlock(&st->fs_mtx);
        ssize_t n = pread(fd, rep, sz, (off_t)ri.offset);
        int saved_e = errno;
        pthread_mutex_lock(&st->fs_mtx);
        if (n < 0) { err = darwin_errno_to_linux(saved_e); break; }
        rep_len = (size_t)n;
        break;
    }

    case FUSE_WRITE: {
        if (body_len < sizeof(struct fuse_write_in)) { err = EINVAL; break; }
        struct fuse_write_in wi;
        memcpy(&wi, body, sizeof(wi));
        vfs_fh_t *f = fh_get(st, wi.fh);
        if (!f || f->fd < 0) { err = EBADF; break; }
        int fd = f->fd;
        size_t avail = body_len - sizeof(wi);
        size_t wlen = (wi.size < avail) ? wi.size : avail;
        const uint8_t *wbuf = body + sizeof(wi);
        pthread_mutex_unlock(&st->fs_mtx);
        ssize_t n = pwrite(fd, wbuf, wlen, (off_t)wi.offset);
        int saved_e = errno;
        pthread_mutex_lock(&st->fs_mtx);
        if (n < 0) { err = darwin_errno_to_linux(saved_e); break; }
        struct fuse_write_out wo = { .size = (uint32_t)n, .padding = 0 };
        memcpy(rep, &wo, sizeof(wo));
        rep_len = sizeof(wo);
        break;
    }

    case FUSE_FLUSH:
        rep_len = 0;
        break;

    case FUSE_FSYNC:
    case FUSE_FSYNCDIR: {
        if (body_len < sizeof(struct fuse_fsync_in)) { err = EINVAL; break; }
        struct fuse_fsync_in fi;
        memcpy(&fi, body, sizeof(fi));
        vfs_fh_t *f = fh_get(st, fi.fh);
        if (f && f->fd >= 0) {
            if (fsync(f->fd) != 0 && errno != EINVAL) err = darwin_errno_to_linux(errno);
        }
        break;
    }

    case FUSE_RELEASE:
    case FUSE_RELEASEDIR: {
        if (body_len >= sizeof(struct fuse_release_in)) {
            struct fuse_release_in ri;
            memcpy(&ri, body, sizeof(ri));
            fh_release(st, ri.fh);
        }
        break;
    }

    case FUSE_OPENDIR: {
        vfs_inode_t *n = inode_find_by_id(st, ih.nodeid);
        char full[PATH_MAX];
        if (!n || !build_full_path(st, n->relpath, full, sizeof(full))) {
            err = ENOENT;
            break;
        }
        int fd = open(full, O_RDONLY | O_DIRECTORY);
        if (fd < 0) { err = darwin_errno_to_linux(errno); break; }
        uint64_t fh = fh_alloc(st, fd, true, ih.nodeid);
        if (!fh) { close(fd); err = EMFILE; break; }
        vfs_fh_t *f = fh_get(st, fh);
        int lrc = fh_load_dir_ents(f, full);
        if (lrc < 0) {
            fh_release(st, fh);
            err = darwin_errno_to_linux(-lrc);
            break;
        }
        struct fuse_open_out oo;
        memset(&oo, 0, sizeof(oo));
        oo.fh = fh;
        memcpy(rep, &oo, sizeof(oo));
        rep_len = sizeof(oo);
        break;
    }

    case FUSE_READDIR:
    case FUSE_READDIRPLUS: {
        if (body_len < sizeof(struct fuse_read_in)) { err = EINVAL; break; }
        struct fuse_read_in ri;
        memcpy(&ri, body, sizeof(ri));
        vfs_fh_t *f = fh_get(st, ri.fh);
        vfs_inode_t *dir_in = inode_find_by_id(st, ih.nodeid);
        if (!f || !f->is_dir || !dir_in) { err = EBADF; break; }
        if (ri.offset == 0) {
            char full[PATH_MAX];
            if (build_full_path(st, dir_in->relpath, full, sizeof(full))) {
                fh_load_dir_ents(f, full);
            }
        }
        uint32_t max_sz = ri.size;
        if (max_sz > 256U * 1024U) max_sz = 256U * 1024U;
        if (max_sz > sizeof(rep_stack)) {
            rep = (uint8_t *)malloc(max_sz);
            if (!rep) { rep = rep_stack; err = ENOMEM; break; }
        }
        size_t pos = 0;
        bool plus = (ih.opcode == FUSE_READDIRPLUS);
        for (size_t idx = (size_t)ri.offset; idx < f->nent; idx++) {
            const vfs_dir_ent_t *e = &f->ents[idx];
            size_t nlen = strlen(e->name);
            size_t ent_sz = (plus ? sizeof(struct fuse_entry_out) : 0) +
                            sizeof(struct fuse_dirent) + nlen;
            ent_sz = (ent_sz + 7U) & ~7ULL;
            if (pos + ent_sz > max_sz) break;

            memset(rep + pos, 0, ent_sz);
            size_t cur = pos;
            if (plus) {
                struct fuse_entry_out eo;
                memset(&eo, 0, sizeof(eo));
                if (strcmp(e->name, ".") != 0 && strcmp(e->name, "..") != 0) {
                    char crel[PATH_MAX], cfull[PATH_MAX];
                    struct stat sb;
                    if (join_relpath(dir_in->relpath, e->name, crel, sizeof(crel)) &&
                        build_full_path(st, crel, cfull, sizeof(cfull)) &&
                        lstat(cfull, &sb) == 0) {
                        vfs_inode_t *cn = inode_get_or_create(st, &sb, crel, true);
                        if (cn) {
                            eo.nodeid = cn->nodeid;
                            eo.generation = 1;
                            eo.entry_valid = 1;
                            eo.attr_valid = 1;
                            stat_to_fuse_attr(st, &sb, &eo.attr);
                        }
                    }
                }
                memcpy(rep + cur, &eo, sizeof(eo));
                cur += sizeof(eo);
            }
            struct fuse_dirent de;
            de.ino = e->ino;
            de.off = (uint64_t)(idx + 1);
            de.namelen = (uint32_t)nlen;
            de.type = e->type;
            memcpy(rep + cur, &de, sizeof(de));
            memcpy(rep + cur + sizeof(de), e->name, nlen);
            pos += ent_sz;
        }
        rep_len = pos;
        break;
    }

    case FUSE_STATFS: {
        struct statfs sfs;
        if (statfs(st->root_dir, &sfs) != 0) { err = darwin_errno_to_linux(errno); break; }
        struct fuse_kstatfs ks;
        memset(&ks, 0, sizeof(ks));
        ks.blocks  = sfs.f_blocks;
        ks.bfree   = sfs.f_bfree;
        ks.bavail  = sfs.f_bavail;
        ks.files   = sfs.f_files;
        ks.ffree   = sfs.f_ffree;
        ks.bsize   = sfs.f_bsize;
        ks.namelen = 255;
        ks.frsize  = sfs.f_bsize;
        memcpy(rep, &ks, sizeof(ks));
        rep_len = sizeof(ks);
        break;
    }

    case FUSE_ACCESS: {
        if (body_len < sizeof(struct fuse_access_in)) { err = EINVAL; break; }
        struct fuse_access_in ai;
        memcpy(&ai, body, sizeof(ai));
        vfs_inode_t *n = inode_find_by_id(st, ih.nodeid);
        char full[PATH_MAX];
        if (!n || !build_full_path(st, n->relpath, full, sizeof(full))) {
            err = ENOENT;
            break;
        }
        int mode = F_OK;
        if (ai.mask & 4U) mode |= R_OK;
        if (ai.mask & 2U) mode |= W_OK;
        if (ai.mask & 1U) mode |= X_OK;
        if (access(full, mode) != 0) err = darwin_errno_to_linux(errno);
        break;
    }

    case FUSE_FALLOCATE: {
        if (body_len < sizeof(struct fuse_fallocate_in)) { err = EINVAL; break; }
        struct fuse_fallocate_in fi;
        memcpy(&fi, body, sizeof(fi));
        if (fi.mode != 0) { err = 95 /* EOPNOTSUPP */; break; }
        vfs_fh_t *f = fh_get(st, fi.fh);
        if (!f || f->fd < 0) { err = EBADF; break; }
        struct stat sb;
        if (fstat(f->fd, &sb) != 0) { err = darwin_errno_to_linux(errno); break; }
        uint64_t end_off = fi.offset + fi.length;
        if ((uint64_t)sb.st_size < end_off) {
            if (ftruncate(f->fd, (off_t)end_off) != 0) err = darwin_errno_to_linux(errno);
        }
        break;
    }

    case FUSE_LSEEK: {
        if (body_len < sizeof(struct fuse_lseek_in)) { err = EINVAL; break; }
        struct fuse_lseek_in li;
        memcpy(&li, body, sizeof(li));
        vfs_fh_t *f = fh_get(st, li.fh);
        if (!f || f->fd < 0) { err = EBADF; break; }
        off_t r = lseek(f->fd, (off_t)li.offset, (int)li.whence);
        if (r < 0) { err = darwin_errno_to_linux(errno); break; }
        struct fuse_lseek_out lo = { .offset = (uint64_t)r };
        memcpy(rep, &lo, sizeof(lo));
        rep_len = sizeof(lo);
        break;
    }

    case FUSE_GETXATTR:
    case FUSE_LISTXATTR:
    case FUSE_SETXATTR:
    case FUSE_REMOVEXATTR:
    case FUSE_STATX:
    case FUSE_SYNCFS:
    default:
        err = 38; /* Linux ENOSYS */
        break;
    }

    pthread_mutex_unlock(&st->fs_mtx);

    send_fuse_reply(st->dev, qidx, head, iov, niov, ih.unique, err, rep, rep_len);
    if (rep != rep_stack) free(rep);
    if (body != stack_buf) free(body);
}

static uint64_t fs_cfg_read(virtio_pci_dev_t *dev, uint32_t off, uint32_t size) {
    virtio_fs_state_t *st = (virtio_fs_state_t *)dev->priv;
    if (off >= sizeof(st->cfg)) return 0;
    uint64_t v = 0;
    uint32_t n = size;
    if (off + n > sizeof(st->cfg)) n = (uint32_t)(sizeof(st->cfg) - off);
    memcpy(&v, (const uint8_t *)&st->cfg + off, n);
    return v;
}

static void fs_on_notify(virtio_pci_dev_t *dev, uint16_t qidx) {
    (void)qidx;
    virtio_fs_state_t *st = (virtio_fs_state_t *)dev->priv;
    pthread_mutex_lock(&st->q_mtx);
    st->kick_seq++;
    pthread_cond_signal(&st->q_cond);
    pthread_mutex_unlock(&st->q_mtx);
}

static void *fs_worker_main(void *arg) {
    virtio_fs_state_t *st = (virtio_fs_state_t *)arg;
    virtio_iov_t iov[VIRTIO_MAX_IOV];
    uint64_t last_seq = 0;

    for (;;) {
        bool did_work = false;
        for (uint16_t q = 0; q < 2; q++) {
            uint16_t head = 0;
            uint32_t niov = 0;
            while (!st->stop && virtio_vq_pop(st->dev, q, &head, iov, VIRTIO_MAX_IOV, &niov, NULL, NULL)) {
                did_work = true;
                fs_handle_req(st, q, head, iov, niov);
            }
        }
        if (did_work) continue;

        pthread_mutex_lock(&st->q_mtx);
        while (!st->stop && st->kick_seq == last_seq) {
            pthread_cond_wait(&st->q_cond, &st->q_mtx);
        }
        last_seq = st->kick_seq;
        bool stop = st->stop;
        pthread_mutex_unlock(&st->q_mtx);
        if (stop) break;
    }
    return NULL;
}

static const virtio_pci_ops_t k_fs_ops = {
    .on_notify = fs_on_notify,
    .on_reset  = NULL,
    .cfg_read  = fs_cfg_read,
    .cfg_write = NULL,
};

int virtio_fs_init(virtio_pci_dev_t *dev, const char *tag, const char *host_dir,
                   uint8_t pci_dev, uint64_t bar0_gpa, uint32_t spi_intid) {
    char resolved[PATH_MAX];
    if (!realpath(host_dir, resolved)) {
        fprintf(stderr, "[virtio-fs] realpath('%s') failed: %s\n", host_dir, strerror(errno));
        return -1;
    }
    struct stat sb;
    if (lstat(resolved, &sb) != 0 || !S_ISDIR(sb.st_mode)) {
        fprintf(stderr, "[virtio-fs] '%s' is not a directory\n", resolved);
        return -1;
    }

    virtio_fs_state_t *st = (virtio_fs_state_t *)calloc(1, sizeof(*st));
    if (!st) return -1;
    st->dev = dev;
    strncpy(st->cfg.tag, tag, sizeof(st->cfg.tag) - 1);
    st->cfg.num_request_queues = 1;
    strncpy(st->root_dir, resolved, sizeof(st->root_dir) - 1);
    st->root_len = strlen(st->root_dir);
    st->host_uid = getuid();
    st->host_gid = getgid();
    st->next_nodeid = 1;

    pthread_mutex_init(&st->fs_mtx, NULL);
    pthread_mutex_init(&st->q_mtx, NULL);
    pthread_cond_init(&st->q_cond, NULL);

    /* Root inode is always nodeid=1 */
    vfs_inode_t *root = inode_get_or_create(st, &sb, "", true);
    if (!root || root->nodeid != 1) {
        free(st);
        return -1;
    }

    virtio_pci_init(dev, "fs", pci_dev, VIRTIO_PCI_DEV_FS, 0x001AU, 0x018000U,
                    bar0_gpa, spi_intid, VIRTIO_F_VERSION_1, 2, 256, &k_fs_ops, st);

    if (pthread_create(&st->worker, NULL, fs_worker_main, st) == 0) {
        st->worker_started = true;
    }
    fprintf(stderr, "[virtio-fs] Shared tag='%s' -> '%s' at PCI 00:%02x.0 BAR0=0x%llx SPI=%u\n",
            st->cfg.tag, st->root_dir, pci_dev, (unsigned long long)bar0_gpa, spi_intid);
    return 0;
}

void virtio_fs_shutdown(virtio_pci_dev_t *dev) {
    if (!dev->active || !dev->priv) return;
    virtio_fs_state_t *st = (virtio_fs_state_t *)dev->priv;
    pthread_mutex_lock(&st->q_mtx);
    st->stop = true;
    pthread_cond_broadcast(&st->q_cond);
    pthread_mutex_unlock(&st->q_mtx);
    if (st->worker_started) {
        pthread_join(st->worker, NULL);
        st->worker_started = false;
    }
    for (uint32_t i = 1; i < VFS_MAX_OPEN_FH; i++) {
        if (st->fhs[i].in_use) fh_release(st, i);
    }
    for (uint32_t b = 0; b < VFS_INODE_BUCKETS; b++) {
        vfs_inode_t *n = st->by_id[b];
        while (n) {
            vfs_inode_t *nx = n->next_id;
            free(n->relpath);
            free(n);
            n = nx;
        }
    }
    fprintf(stderr, "[virtio-fs] Closed cleanly (requests=%llu)\n",
            (unsigned long long)st->req_count);
    free(st);
    dev->priv = NULL;
    dev->active = false;
}
