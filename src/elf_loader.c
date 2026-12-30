#include "elf_loader.h"

#include <errno.h>
#include <fcntl.h>
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAX_ELF_MODS     64
#define MAX_TLS_MODS     32
#define STATIC_TLS_SLOTS 16 /* 128 bytes of contiguous macOS TSD slots */

struct nv_tlsdesc_arg {
    uint32_t mod_id;
    uint32_t sym_off;
};

struct nv_elf_module {
    char       name[256];
    char       soname[256];
    char       path[512];
    uint8_t   *base;        /* load bias (vaddr 0 -> base) */
    uint8_t   *map_addr;    /* actual mmap start */
    size_t     map_size;
    uint64_t   min_vaddr;
    uint64_t   max_vaddr;

    Elf64_Phdr *phdrs;
    uint16_t    phnum;

    const Elf64_Sym *symtab;
    const char      *strtab;
    uint32_t         sym_count;
    const uint32_t  *sysv_hash;
    const uint32_t  *gnu_hash;

    const Elf64_Rela *rela;
    size_t            rela_sz;
    const Elf64_Rela *jmprel;
    size_t            jmprel_sz;

    void (*init_fn)(void);
    void (**init_array)(void);
    size_t init_array_count;

    bool is_symbolic;
    bool relocated;
    bool initialized;

    /* TLS metadata */
    bool     has_tls;
    bool     use_static_tls;
    uint64_t static_tls_off; /* byte offset from TPIDRRO_EL0 */
    uint32_t tls_mod_id;     /* 1..MAX_TLS_MODS-1 for TLSDESC */
    uint8_t *tls_init_data;
    size_t   tls_filesz;
    size_t   tls_memsz;
    size_t   tls_align;

    uint64_t mrs_patched_count;
};

/* Assembly TLSDESC resolver & shared TSD offset */
extern void nv_tlsdesc_resolver(void);
uint64_t g_tlsdesc_tsd_off = 0;

static pthread_key_t g_static_tls_keys[STATIC_TLS_SLOTS];
static uint64_t      g_static_tls_base_off = 0;
static size_t        g_static_tls_used = 0;

static pthread_key_t g_tlsdesc_key;
static nv_elf_module_t *g_tls_mods[MAX_TLS_MODS];
static uint32_t         g_next_tls_mod_id = 1;

static char               g_search_dir[512];
static nv_shim_resolve_fn g_shim_resolver = NULL;
static pthread_mutex_t    g_loader_lock = PTHREAD_MUTEX_INITIALIZER;
static nv_elf_module_t   *g_mods[MAX_ELF_MODS];
static int                g_mod_count = 0;

static uint64_t g_total_relocs = 0;
static uint64_t g_total_mrs_patched = 0;
static uint64_t g_unresolved_weak = 0;
static uint64_t g_unresolved_strong = 0;

static void tlsdesc_thread_destructor(void *ptr) {
    void **table = (void **)ptr;
    if (!table) return;
    for (uint32_t i = 1; i < MAX_TLS_MODS; i++) {
        free(table[i]);
    }
    free(table);
}

/* Called from tlsdesc_asm.S slow path on first access per thread/module */
int64_t nv_tlsdesc_alloc_slow(const struct nv_tlsdesc_arg *arg) {
    uint64_t tpidrro = 0;
    __asm__ volatile("mrs %0, tpidrro_el0" : "=r"(tpidrro));

    void **table = (void **)pthread_getspecific(g_tlsdesc_key);
    if (!table) {
        table = (void **)calloc(MAX_TLS_MODS, sizeof(void *));
        if (!table) {
            fprintf(stderr, "[elf-loader] FATAL: OOM allocating TLSDESC table\n");
            abort();
        }
        pthread_setspecific(g_tlsdesc_key, table);
    }

    uint32_t mid = arg->mod_id;
    if (mid == 0 || mid >= MAX_TLS_MODS || !g_tls_mods[mid]) {
        fprintf(stderr, "[elf-loader] FATAL: invalid TLSDESC mod_id=%u\n", mid);
        abort();
    }

    uint8_t *blk = (uint8_t *)table[mid];
    if (!blk) {
        nv_elf_module_t *m = g_tls_mods[mid];
        size_t align = m->tls_align < 16 ? 16 : m->tls_align;
        size_t sz = m->tls_memsz < 16 ? 16 : m->tls_memsz;
        sz = (sz + align - 1) & ~(align - 1);
        if (posix_memalign((void **)&blk, align, sz) != 0 || !blk) {
            fprintf(stderr, "[elf-loader] FATAL: OOM allocating TLS block (%zu B)\n", sz);
            abort();
        }
        memset(blk, 0, sz);
        if (m->tls_filesz > 0 && m->tls_init_data) {
            memcpy(blk, m->tls_init_data, m->tls_filesz);
        }
        table[mid] = blk;
    }

    return (int64_t)((uintptr_t)(blk + arg->sym_off) - (uintptr_t)tpidrro);
}

static bool is_system_linux_lib(const char *name) {
    static const char *const sys_prefixes[] = {
        "libc.so", "libm.so", "libpthread.so", "libdl.so", "librt.so",
        "libgcc_s.so", "ld-linux-aarch64.so", "libstdc++.so",
        "libX11.so", "libXext.so", "libxcb.so", "libdrm.so",
        "libwayland-", "libz.so",
        NULL
    };
    for (int i = 0; sys_prefixes[i]; i++) {
        if (strncmp(name, sys_prefixes[i], strlen(sys_prefixes[i])) == 0)
            return true;
    }
    return false;
}

int nv_elf_loader_init(const char *search_dir, nv_shim_resolve_fn shim_resolver) {
    if (search_dir) {
        strlcpy(g_search_dir, search_dir, sizeof(g_search_dir));
    }
    g_shim_resolver = shim_resolver;

    /* Allocate dynamic TLSDESC table key first */
    if (pthread_key_create(&g_tlsdesc_key, tlsdesc_thread_destructor) != 0) {
        fprintf(stderr, "[elf-loader] pthread_key_create(tlsdesc) failed\n");
        return -1;
    }
    g_tlsdesc_tsd_off = (uint64_t)g_tlsdesc_key * 8ULL;

    /* Allocate contiguous pthread keys for static TLS (libnvidia-tls.so 0x38 B block) */
    for (int i = 0; i < STATIC_TLS_SLOTS; i++) {
        if (pthread_key_create(&g_static_tls_keys[i], NULL) != 0) {
            fprintf(stderr, "[elf-loader] pthread_key_create(static %d) failed\n", i);
            return -1;
        }
        if (i > 0 && g_static_tls_keys[i] != g_static_tls_keys[i - 1] + 1) {
            fprintf(stderr, "[elf-loader] FATAL: non-contiguous pthread_key_t (%lu vs %lu)\n",
                    (unsigned long)g_static_tls_keys[i - 1],
                    (unsigned long)g_static_tls_keys[i]);
            return -1;
        }
    }
    g_static_tls_base_off = (uint64_t)g_static_tls_keys[0] * 8ULL;
    g_static_tls_used = 0;

    /* Sanity-verify TPIDRRO_EL0 TSD addressing matches key * 8 */
    uint64_t tpidrro = 0;
    __asm__ volatile("mrs %0, tpidrro_el0" : "=r"(tpidrro));
    if (tpidrro & 7ULL) {
        fprintf(stderr, "[elf-loader] FATAL: TPIDRRO_EL0 unaligned: 0x%llx\n",
                (unsigned long long)tpidrro);
        return -1;
    }
    pthread_setspecific(g_static_tls_keys[0], (void *)0x5a5a12345678ULL);
    uint64_t check = *(uint64_t *)(tpidrro + g_static_tls_base_off);
    pthread_setspecific(g_static_tls_keys[0], NULL);
    if (check != 0x5a5a12345678ULL) {
        fprintf(stderr, "[elf-loader] FATAL: TPIDRRO_EL0 TSD mismatch (got 0x%llx)\n",
                (unsigned long long)check);
        return -1;
    }

    fprintf(stderr, "[elf-loader] Initialized: static_tls_off=0x%llx (%d B), tlsdesc_off=0x%llx\n",
            (unsigned long long)g_static_tls_base_off, STATIC_TLS_SLOTS * 8,
            (unsigned long long)g_tlsdesc_tsd_off);
    return 0;
}

static uint32_t elf_sysv_hash(const char *name) {
    uint32_t h = 0, g;
    for (const unsigned char *s = (const unsigned char *)name; *s; s++) {
        h = (h << 4) + *s;
        if ((g = h & 0xf0000000U) != 0)
            h ^= g >> 24;
        h &= ~g;
    }
    return h;
}

static uint32_t elf_gnu_hash(const char *name) {
    uint32_t h = 5381;
    for (const unsigned char *s = (const unsigned char *)name; *s; s++)
        h = (h << 5) + h + *s;
    return h;
}

static const Elf64_Sym *mod_lookup_sym(const nv_elf_module_t *m, const char *name) {
    if (!m || !m->symtab || !m->strtab) return NULL;

    if (m->gnu_hash) {
        uint32_t nbuckets  = m->gnu_hash[0];
        uint32_t symoffset = m->gnu_hash[1];
        uint32_t bloom_sz  = m->gnu_hash[2];
        uint32_t bloom_sh  = m->gnu_hash[3];
        const uint64_t *bloom   = (const uint64_t *)(m->gnu_hash + 4);
        const uint32_t *buckets = (const uint32_t *)(bloom + bloom_sz);
        const uint32_t *chain   = buckets + nbuckets;

        uint32_t h = elf_gnu_hash(name);
        uint64_t word = bloom[(h / 64) % bloom_sz];
        uint64_t mask = (1ULL << (h % 64)) | (1ULL << ((h >> bloom_sh) % 64));
        if ((word & mask) != mask) return NULL;

        uint32_t idx = buckets[h % nbuckets];
        if (idx < symoffset) return NULL;

        for (;;) {
            const Elf64_Sym *s = &m->symtab[idx];
            uint32_t ch = chain[idx - symoffset];
            if ((h | 1U) == (ch | 1U) && s->st_shndx != SHN_UNDEF) {
                if (strcmp(m->strtab + s->st_name, name) == 0)
                    return s;
            }
            if (ch & 1U) break;
            idx++;
        }
        return NULL;
    }

    if (m->sysv_hash) {
        uint32_t nbucket = m->sysv_hash[0];
        const uint32_t *buckets = m->sysv_hash + 2;
        const uint32_t *chains  = buckets + nbucket;
        uint32_t h = elf_sysv_hash(name);
        for (uint32_t idx = buckets[h % nbucket]; idx != 0; idx = chains[idx]) {
            const Elf64_Sym *s = &m->symtab[idx];
            if (s->st_shndx != SHN_UNDEF && strcmp(m->strtab + s->st_name, name) == 0)
                return s;
        }
        return NULL;
    }

    return NULL;
}

static bool resolve_elf_symbol(const nv_elf_module_t *req_mod, const char *name,
                               const Elf64_Sym **out_sym, const nv_elf_module_t **out_mod) {
    /* Respect DT_SYMBOLIC: check requesting module first */
    if (req_mod && req_mod->is_symbolic) {
        const Elf64_Sym *s = mod_lookup_sym(req_mod, name);
        if (s && ELF64_ST_BIND(s->st_info) != STB_LOCAL) {
            *out_sym = s;
            *out_mod = req_mod;
            return true;
        }
    }

    const Elf64_Sym *weak_sym = NULL;
    const nv_elf_module_t *weak_mod = NULL;
    for (int i = 0; i < g_mod_count; i++) {
        const Elf64_Sym *s = mod_lookup_sym(g_mods[i], name);
        if (!s || ELF64_ST_BIND(s->st_info) == STB_LOCAL) continue;
        if (ELF64_ST_BIND(s->st_info) == STB_WEAK) {
            if (!weak_sym) { weak_sym = s; weak_mod = g_mods[i]; }
            continue;
        }
        *out_sym = s;
        *out_mod = g_mods[i];
        return true;
    }
    if (weak_sym) {
        *out_sym = weak_sym;
        *out_mod = weak_mod;
        return true;
    }
    return false;
}

static nv_elf_module_t *find_loaded_module(const char *name) {
    const char *base_name = strrchr(name, '/');
    base_name = base_name ? base_name + 1 : name;
    for (int i = 0; i < g_mod_count; i++) {
        if (strcmp(g_mods[i]->name, base_name) == 0 ||
            (g_mods[i]->soname[0] && strcmp(g_mods[i]->soname, base_name) == 0) ||
            strcmp(g_mods[i]->path, name) == 0) {
            return g_mods[i];
        }
    }
    return NULL;
}

static void *resolve_any_symbol(const nv_elf_module_t *req_mod, const char *name,
                                bool is_weak) {
    const Elf64_Sym *sym = NULL;
    const nv_elf_module_t *def_mod = NULL;
    if (resolve_elf_symbol(req_mod, name, &sym, &def_mod)) {
        return def_mod->base + sym->st_value;
    }
    if (g_shim_resolver) {
        bool is_data = false;
        void *p = g_shim_resolver(name, &is_data);
        if (p) return p;
    }
    if (is_weak) {
        g_unresolved_weak++;
        return NULL;
    }
    g_unresolved_strong++;
    fprintf(stderr, "[elf-loader] WARNING: unresolved strong symbol '%s' in %s\n",
            name, req_mod ? req_mod->name : "<global>");
    return NULL;
}

static int apply_rela_table(nv_elf_module_t *m, const Elf64_Rela *relas, size_t bytes) {
    size_t count = bytes / sizeof(Elf64_Rela);
    for (size_t i = 0; i < count; i++) {
        const Elf64_Rela *r = &relas[i];
        uint32_t rtype = (uint32_t)ELF64_R_TYPE(r->r_info);
        uint32_t rsym  = (uint32_t)ELF64_R_SYM(r->r_info);
        uint64_t *loc  = (uint64_t *)(m->base + r->r_offset);
        g_total_relocs++;

        switch (rtype) {
        case R_AARCH64_NONE:
            break;

        case R_AARCH64_RELATIVE:
            *loc = (uint64_t)(uintptr_t)(m->base + r->r_addend);
            break;

        case R_AARCH64_ABS64:
        case R_AARCH64_GLOB_DAT:
        case R_AARCH64_JUMP_SLOT: {
            const Elf64_Sym *s = &m->symtab[rsym];
            const char *sname = m->strtab + s->st_name;
            bool is_weak = (ELF64_ST_BIND(s->st_info) == STB_WEAK);
            void *addr = NULL;
            if (rsym == 0) {
                addr = m->base;
            } else if (ELF64_ST_BIND(s->st_info) == STB_LOCAL && s->st_shndx != SHN_UNDEF) {
                addr = m->base + s->st_value;
            } else {
                addr = resolve_any_symbol(m, sname, is_weak);
            }
            *loc = addr ? (uint64_t)((uintptr_t)addr + (intptr_t)r->r_addend) : 0ULL;
            break;
        }

        case R_AARCH64_TLS_TPREL64: {
            uint64_t off = 0;
            if (rsym == 0) {
                if (!m->use_static_tls) {
                    fprintf(stderr, "[elf-loader] ERROR: local TPREL64 without static TLS in %s\n", m->name);
                    return -1;
                }
                off = m->static_tls_off + (uint64_t)r->r_addend;
            } else {
                const Elf64_Sym *s = &m->symtab[rsym];
                const char *sname = m->strtab + s->st_name;
                const Elf64_Sym *ds = NULL;
                const nv_elf_module_t *dm = NULL;
                if (!resolve_elf_symbol(m, sname, &ds, &dm) || !dm->use_static_tls) {
                    fprintf(stderr, "[elf-loader] ERROR: unresolved TLS_TPREL64 '%s' in %s\n",
                            sname, m->name);
                    return -1;
                }
                off = dm->static_tls_off + ds->st_value + (uint64_t)r->r_addend;
            }
            *loc = off;
            break;
        }

        case R_AARCH64_TLSDESC: {
            const nv_elf_module_t *dm = m;
            uint64_t sym_val = 0;
            if (rsym != 0) {
                const Elf64_Sym *s = &m->symtab[rsym];
                const char *sname = m->strtab + s->st_name;
                if (s->st_shndx == SHN_UNDEF) {
                    const Elf64_Sym *ds = NULL;
                    if (!resolve_elf_symbol(m, sname, &ds, &dm)) {
                        fprintf(stderr, "[elf-loader] ERROR: unresolved TLSDESC '%s' in %s\n",
                                sname, m->name);
                        return -1;
                    }
                    sym_val = ds->st_value;
                } else {
                    sym_val = s->st_value;
                }
            }
            struct nv_tlsdesc_arg *arg = (struct nv_tlsdesc_arg *)malloc(sizeof(*arg));
            if (!arg) return -1;
            arg->mod_id  = dm->tls_mod_id;
            arg->sym_off = (uint32_t)(sym_val + (uint64_t)r->r_addend);
            loc[0] = (uint64_t)(uintptr_t)nv_tlsdesc_resolver;
            loc[1] = (uint64_t)(uintptr_t)arg;
            break;
        }

        case R_AARCH64_IRELATIVE: {
            typedef void *(*ifunc_t)(void);
            ifunc_t fn = (ifunc_t)(uintptr_t)(m->base + r->r_addend);
            *loc = (uint64_t)(uintptr_t)fn();
            break;
        }

        default:
            fprintf(stderr, "[elf-loader] ERROR: unsupported AArch64 reloc type %u in %s\n",
                    rtype, m->name);
            return -1;
        }
    }
    return 0;
}

static bool has_tprel64_relocs(const Elf64_Rela *relas, size_t bytes) {
    size_t count = bytes / sizeof(Elf64_Rela);
    for (size_t i = 0; i < count; i++) {
        if ((uint32_t)ELF64_R_TYPE(relas[i].r_info) == R_AARCH64_TLS_TPREL64)
            return true;
    }
    return false;
}

static nv_elf_module_t *elf_load_locked(const char *name_or_path) {
    nv_elf_module_t *existing = find_loaded_module(name_or_path);
    if (existing) return existing;

    if (g_mod_count >= MAX_ELF_MODS) {
        fprintf(stderr, "[elf-loader] MAX_ELF_MODS reached\n");
        return NULL;
    }

    char full_path[512];
    if (name_or_path[0] == '/' && access(name_or_path, R_OK) == 0) {
        strlcpy(full_path, name_or_path, sizeof(full_path));
    } else {
        const char *bn = strrchr(name_or_path, '/');
        bn = bn ? bn + 1 : name_or_path;
        snprintf(full_path, sizeof(full_path), "%s/%s", g_search_dir, bn);
        if (access(full_path, R_OK) != 0) {
            /* Try stripping trailing .0 -> .620.85.02 */
            const char *so_pos = strstr(bn, ".so");
            if (so_pos) {
                char stem[256];
                size_t slen = (size_t)(so_pos - bn) + 3;
                if (slen < sizeof(stem)) {
                    memcpy(stem, bn, slen);
                    stem[slen] = '\0';
                    snprintf(full_path, sizeof(full_path), "%s/%s.620.85.02", g_search_dir, stem);
                }
            }
        }
    }

    int fd = open(full_path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[elf-loader] cannot open '%s' (from '%s'): %s\n",
                full_path, name_or_path, strerror(errno));
        return NULL;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(Elf64_Ehdr)) {
        close(fd);
        return NULL;
    }
    size_t file_sz = (size_t)st.st_size;
    uint8_t *file_buf = (uint8_t *)mmap(NULL, file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (file_buf == MAP_FAILED) return NULL;

    const Elf64_Ehdr *eh = (const Elf64_Ehdr *)file_buf;
    if (eh->e_ident[0] != ELFMAG0 || eh->e_ident[1] != ELFMAG1 ||
        eh->e_ident[2] != ELFMAG2 || eh->e_ident[3] != ELFMAG3 ||
        eh->e_ident[4] != ELFCLASS64 || eh->e_ident[5] != ELFDATA2LSB ||
        eh->e_machine != EM_AARCH64) {
        fprintf(stderr, "[elf-loader] invalid AArch64 ELF: %s\n", full_path);
        munmap(file_buf, file_sz);
        return NULL;
    }

    const Elf64_Phdr *phdrs = (const Elf64_Phdr *)(file_buf + eh->e_phoff);
    uint64_t min_va = UINT64_MAX, max_va = 0;
    uint64_t dyn_vaddr = 0;
    const Elf64_Phdr *tls_ph = NULL;

    for (uint16_t i = 0; i < eh->e_phnum; i++) {
        if (phdrs[i].p_type == PT_LOAD) {
            if (phdrs[i].p_vaddr < min_va) min_va = phdrs[i].p_vaddr;
            uint64_t end = phdrs[i].p_vaddr + phdrs[i].p_memsz;
            if (end > max_va) max_va = end;
        } else if (phdrs[i].p_type == PT_DYNAMIC) {
            dyn_vaddr = phdrs[i].p_vaddr;
        } else if (phdrs[i].p_type == PT_TLS) {
            tls_ph = &phdrs[i];
        }
    }
    if (min_va == UINT64_MAX || max_va <= min_va) {
        munmap(file_buf, file_sz);
        return NULL;
    }

    const uint64_t page_sz = (uint64_t)getpagesize();
    min_va &= ~(page_sz - 1ULL);
    max_va = (max_va + page_sz - 1ULL) & ~(page_sz - 1ULL);
    size_t map_sz = (size_t)(max_va - min_va);

    uint8_t *map_addr = (uint8_t *)mmap(NULL, map_sz, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANON, -1, 0);
    if (map_addr == MAP_FAILED) {
        fprintf(stderr, "[elf-loader] mmap(%zu) failed for %s\n", map_sz, full_path);
        munmap(file_buf, file_sz);
        return NULL;
    }

    nv_elf_module_t *m = (nv_elf_module_t *)calloc(1, sizeof(*m));
    if (!m) {
        munmap(map_addr, map_sz);
        munmap(file_buf, file_sz);
        return NULL;
    }

    const char *bn = strrchr(full_path, '/');
    strlcpy(m->name, bn ? bn + 1 : full_path, sizeof(m->name));
    strlcpy(m->path, full_path, sizeof(m->path));
    m->map_addr  = map_addr;
    m->map_size  = map_sz;
    m->min_vaddr = min_va;
    m->max_vaddr = max_va;
    m->base      = map_addr - min_va;
    m->phnum     = eh->e_phnum;
    m->phdrs     = (Elf64_Phdr *)malloc(sizeof(Elf64_Phdr) * eh->e_phnum);
    memcpy(m->phdrs, phdrs, sizeof(Elf64_Phdr) * eh->e_phnum);

    /* Copy PT_LOAD segments and patch mrs xN, tpidr_el0 -> mrs xN, tpidrro_el0 in PF_X */
    for (uint16_t i = 0; i < eh->e_phnum; i++) {
        if (phdrs[i].p_type != PT_LOAD) continue;
        uint8_t *dst = m->base + phdrs[i].p_vaddr;
        if (phdrs[i].p_filesz > 0) {
            memcpy(dst, file_buf + phdrs[i].p_offset, (size_t)phdrs[i].p_filesz);
        }
        if (phdrs[i].p_flags & PF_X) {
            uint32_t *insns = (uint32_t *)dst;
            size_t n = (size_t)(phdrs[i].p_filesz / 4ULL);
            for (size_t k = 0; k < n; k++) {
                if ((insns[k] & 0xffffffe0U) == 0xd53bd040U) {
                    insns[k] |= 0x20U; /* TPIDR_EL0 -> TPIDRRO_EL0 */
                    m->mrs_patched_count++;
                }
            }
        }
    }
    g_total_mrs_patched += m->mrs_patched_count;

    /* Copy PT_TLS init image if present */
    if (tls_ph && tls_ph->p_memsz > 0) {
        m->has_tls    = true;
        m->tls_filesz = (size_t)tls_ph->p_filesz;
        m->tls_memsz  = (size_t)tls_ph->p_memsz;
        m->tls_align  = (size_t)(tls_ph->p_align ? tls_ph->p_align : 8);
        if (m->tls_filesz > 0) {
            m->tls_init_data = (uint8_t *)malloc(m->tls_filesz);
            memcpy(m->tls_init_data, file_buf + tls_ph->p_offset, m->tls_filesz);
        }
    }

    munmap(file_buf, file_sz);

    /* Parse PT_DYNAMIC */
    const char *needed_names[32];
    int needed_count = 0;
    uint64_t soname_off = UINT64_MAX;
    if (dyn_vaddr) {
        const Elf64_Dyn *dyn = (const Elf64_Dyn *)(m->base + dyn_vaddr);
        for (; dyn->d_tag != DT_NULL; dyn++) {
            switch (dyn->d_tag) {
            case DT_STRTAB:       m->strtab = (const char *)(m->base + dyn->d_val); break;
            case DT_SYMTAB:       m->symtab = (const Elf64_Sym *)(m->base + dyn->d_val); break;
            case DT_HASH:         m->sysv_hash = (const uint32_t *)(m->base + dyn->d_val); break;
            case DT_GNU_HASH:     m->gnu_hash  = (const uint32_t *)(m->base + dyn->d_val); break;
            case DT_RELA:         m->rela = (const Elf64_Rela *)(m->base + dyn->d_val); break;
            case DT_RELASZ:       m->rela_sz = (size_t)dyn->d_val; break;
            case DT_JMPREL:       m->jmprel = (const Elf64_Rela *)(m->base + dyn->d_val); break;
            case DT_PLTRELSZ:     m->jmprel_sz = (size_t)dyn->d_val; break;
            case DT_INIT:         m->init_fn = (void (*)(void))(uintptr_t)(m->base + dyn->d_val); break;
            case DT_INIT_ARRAY:   m->init_array = (void (**)(void))(uintptr_t)(m->base + dyn->d_val); break;
            case DT_INIT_ARRAYSZ: m->init_array_count = (size_t)(dyn->d_val / sizeof(void *)); break;
            case DT_SONAME:       soname_off = dyn->d_val; break;
            case DT_SYMBOLIC:     m->is_symbolic = true; break;
            case DT_FLAGS:        if (dyn->d_val & DF_SYMBOLIC) m->is_symbolic = true; break;
            default: break;
            }
        }
        if (m->strtab && soname_off != UINT64_MAX) {
            strlcpy(m->soname, m->strtab + soname_off, sizeof(m->soname));
        }
        if (m->strtab) {
            dyn = (const Elf64_Dyn *)(m->base + dyn_vaddr);
            for (; dyn->d_tag != DT_NULL; dyn++) {
                if (dyn->d_tag == DT_NEEDED && needed_count < 32) {
                    needed_names[needed_count++] = m->strtab + dyn->d_val;
                }
            }
        }
    }

    /* Assign TLS model: static TSD slots for TPREL64 (e.g. libnvidia-tls.so), TLSDESC for others */
    if (m->has_tls) {
        bool wants_static = has_tprel64_relocs(m->rela, m->rela_sz) ||
                            strstr(m->name, "libnvidia-tls") != NULL;
        if (wants_static) {
            size_t align = m->tls_align < 8 ? 8 : m->tls_align;
            size_t off = (g_static_tls_used + align - 1) & ~(align - 1);
            if (off + m->tls_memsz > STATIC_TLS_SLOTS * 8) {
                fprintf(stderr, "[elf-loader] FATAL: static TLS overflow in %s (%zu B)\n",
                        m->name, m->tls_memsz);
                return NULL;
            }
            m->use_static_tls = true;
            m->static_tls_off = g_static_tls_base_off + off;
            g_static_tls_used = off + m->tls_memsz;
        } else {
            if (g_next_tls_mod_id >= MAX_TLS_MODS) {
                fprintf(stderr, "[elf-loader] FATAL: MAX_TLS_MODS overflow\n");
                return NULL;
            }
            m->tls_mod_id = g_next_tls_mod_id++;
            g_tls_mods[m->tls_mod_id] = m;
        }
    }

    /* Register module before loading deps so cyclic/self symbol lookups work */
    g_mods[g_mod_count++] = m;

    /* Load DT_NEEDED non-system ELF dependencies first */
    nv_elf_module_t *deps[32];
    int dep_cnt = 0;
    for (int i = 0; i < needed_count; i++) {
        if (is_system_linux_lib(needed_names[i])) continue;
        nv_elf_module_t *dep = elf_load_locked(needed_names[i]);
        if (dep) deps[dep_cnt++] = dep;
    }

    /* Apply relocations */
    if (m->rela && m->rela_sz) {
        if (apply_rela_table(m, m->rela, m->rela_sz) != 0) return NULL;
    }
    if (m->jmprel && m->jmprel_sz) {
        if (apply_rela_table(m, m->jmprel, m->jmprel_sz) != 0) return NULL;
    }
    m->relocated = true;

    /* Set final segment protections & flush instruction cache for PF_X */
    for (uint16_t i = 0; i < m->phnum; i++) {
        if (m->phdrs[i].p_type != PT_LOAD) continue;
        uint64_t seg_start = m->phdrs[i].p_vaddr & ~(page_sz - 1ULL);
        uint64_t seg_end   = (m->phdrs[i].p_vaddr + m->phdrs[i].p_memsz + page_sz - 1ULL) & ~(page_sz - 1ULL);
        int prot = 0;
        if (m->phdrs[i].p_flags & PF_R) prot |= PROT_READ;
        if (m->phdrs[i].p_flags & PF_W) prot |= PROT_WRITE;
        if (m->phdrs[i].p_flags & PF_X) prot |= PROT_EXEC;
        if (m->phdrs[i].p_flags & PF_X) {
            sys_icache_invalidate(m->base + seg_start, (size_t)(seg_end - seg_start));
        }
        if (mprotect(m->base + seg_start, (size_t)(seg_end - seg_start), prot) != 0) {
            fprintf(stderr, "[elf-loader] mprotect(0x%llx, %llu, %d) failed in %s: %s\n",
                    (unsigned long long)seg_start, (unsigned long long)(seg_end - seg_start),
                    prot, m->name, strerror(errno));
            return NULL;
        }
    }

    fprintf(stderr, "[elf-loader] Loaded %-34s @ %p (%6.2f MB, mrs_patched=%llu, tls=%s)\n",
            m->name, (void *)m->map_addr, (double)m->map_size / (1024.0 * 1024.0),
            (unsigned long long)m->mrs_patched_count,
            !m->has_tls ? "none" : (m->use_static_tls ? "static-TSD" : "TLSDESC"));

    /* Run constructors in dependency order (unlocking during init so dlopen inside ctors works) */
    for (int i = 0; i < dep_cnt; i++) {
        nv_elf_module_t *d = deps[i];
        if (!d->initialized) {
            d->initialized = true;
            pthread_mutex_unlock(&g_loader_lock);
            if (d->init_fn) d->init_fn();
            for (size_t k = 0; k < d->init_array_count; k++) {
                if (d->init_array[k]) d->init_array[k]();
            }
            pthread_mutex_lock(&g_loader_lock);
        }
    }
    if (!m->initialized) {
        m->initialized = true;
        pthread_mutex_unlock(&g_loader_lock);
        if (m->init_fn) m->init_fn();
        for (size_t k = 0; k < m->init_array_count; k++) {
            if (m->init_array[k]) m->init_array[k]();
        }
        pthread_mutex_lock(&g_loader_lock);
    }

    return m;
}

nv_elf_module_t *nv_elf_load(const char *name_or_path) {
    pthread_mutex_lock(&g_loader_lock);
    nv_elf_module_t *m = elf_load_locked(name_or_path);
    pthread_mutex_unlock(&g_loader_lock);
    return m;
}

void *nv_elf_dlsym(nv_elf_module_t *mod, const char *name) {
    if (!name) return NULL;
    pthread_mutex_lock(&g_loader_lock);
    void *res = NULL;
    if (mod) {
        const Elf64_Sym *s = mod_lookup_sym(mod, name);
        if (s && s->st_shndx != SHN_UNDEF) {
            res = mod->base + s->st_value;
        }
    } else {
        const Elf64_Sym *s = NULL;
        const nv_elf_module_t *dm = NULL;
        if (resolve_elf_symbol(NULL, name, &s, &dm)) {
            res = dm->base + s->st_value;
        }
    }
    pthread_mutex_unlock(&g_loader_lock);
    return res;
}

bool nv_elf_dladdr(const void *addr, const char **out_fname, void **out_fbase,
                   const char **out_sname, void **out_saddr) {
    uintptr_t a = (uintptr_t)addr;
    pthread_mutex_lock(&g_loader_lock);
    for (int i = 0; i < g_mod_count; i++) {
        nv_elf_module_t *m = g_mods[i];
        uintptr_t lo = (uintptr_t)m->map_addr;
        uintptr_t hi = lo + m->map_size;
        if (a >= lo && a < hi) {
            if (out_fname) *out_fname = m->path;
            if (out_fbase) *out_fbase = m->map_addr;
            if (out_sname) *out_sname = NULL;
            if (out_saddr) *out_saddr = NULL;
            pthread_mutex_unlock(&g_loader_lock);
            return true;
        }
    }
    pthread_mutex_unlock(&g_loader_lock);
    return false;
}

int nv_elf_iterate_phdr(nv_elf_phdr_cb cb, void *data) {
    if (!cb) return 0;
    pthread_mutex_lock(&g_loader_lock);
    int rc = 0;
    for (int i = 0; i < g_mod_count; i++) {
        nv_elf_module_t *m = g_mods[i];
        rc = cb(m->base, m->path, m->phdrs, m->phnum, data);
        if (rc != 0) break;
    }
    pthread_mutex_unlock(&g_loader_lock);
    return rc;
}

void nv_elf_dump_stats(void) {
    fprintf(stderr, "[elf-loader] Stats: modules=%d relocs=%llu mrs_patched=%llu unresolved_strong=%llu unresolved_weak=%llu\n",
            g_mod_count, (unsigned long long)g_total_relocs,
            (unsigned long long)g_total_mrs_patched,
            (unsigned long long)g_unresolved_strong,
            (unsigned long long)g_unresolved_weak);
}
