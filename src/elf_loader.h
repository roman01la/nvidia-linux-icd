#ifndef NV_ELF_LOADER_H
#define NV_ELF_LOADER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Minimal ELF64 AArch64 definitions (macOS has no <elf.h>) */
#define EI_NIDENT 16
#define ELFMAG0   0x7f
#define ELFMAG1   'E'
#define ELFMAG2   'L'
#define ELFMAG3   'F'
#define ELFCLASS64  2
#define ELFDATA2LSB 1
#define EM_AARCH64  183

#define PT_NULL    0
#define PT_LOAD    1
#define PT_DYNAMIC 2
#define PT_TLS     7
#define PT_GNU_EH_FRAME 0x6474e550U
#define PT_GNU_RELRO    0x6474e552U

#define PF_X 1
#define PF_W 2
#define PF_R 4

#define DT_NULL         0
#define DT_NEEDED       1
#define DT_PLTRELSZ     2
#define DT_PLTGOT       3
#define DT_HASH         4
#define DT_STRTAB       5
#define DT_SYMTAB       6
#define DT_RELA         7
#define DT_RELASZ       8
#define DT_RELAENT      9
#define DT_STRSZ        10
#define DT_SYMENT       11
#define DT_INIT         12
#define DT_FINI         13
#define DT_SONAME       14
#define DT_SYMBOLIC     16
#define DT_PLTREL       20
#define DT_JMPREL       23
#define DT_INIT_ARRAY   25
#define DT_FINI_ARRAY   26
#define DT_INIT_ARRAYSZ 27
#define DT_FINI_ARRAYSZ 28
#define DT_FLAGS        30
#define DT_GNU_HASH     0x6ffffef5U

#define DF_SYMBOLIC 0x2

#define STB_LOCAL  0
#define STB_GLOBAL 1
#define STB_WEAK   2
#define ELF64_ST_BIND(i) ((i) >> 4)
#define ELF64_ST_TYPE(i) ((i) & 0xf)
#define SHN_UNDEF  0

#define ELF64_R_SYM(i)  ((i) >> 32)
#define ELF64_R_TYPE(i) ((i) & 0xffffffffULL)

#define R_AARCH64_NONE        0
#define R_AARCH64_ABS64       257
#define R_AARCH64_COPY        1024
#define R_AARCH64_GLOB_DAT    1025
#define R_AARCH64_JUMP_SLOT   1026
#define R_AARCH64_RELATIVE    1027
#define R_AARCH64_TLS_TPREL64 1030
#define R_AARCH64_TLSDESC     1031
#define R_AARCH64_IRELATIVE   1032

typedef struct {
    uint8_t  e_ident[EI_NIDENT];
    uint16_t e_type;
    uint16_t e_machine;
    uint32_t e_version;
    uint64_t e_entry;
    uint64_t e_phoff;
    uint64_t e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize;
    uint16_t e_phentsize;
    uint16_t e_phnum;
    uint16_t e_shentsize;
    uint16_t e_shnum;
    uint16_t e_shstrndx;
} Elf64_Ehdr;

typedef struct {
    uint32_t p_type;
    uint32_t p_flags;
    uint64_t p_offset;
    uint64_t p_vaddr;
    uint64_t p_paddr;
    uint64_t p_filesz;
    uint64_t p_memsz;
    uint64_t p_align;
} Elf64_Phdr;

typedef struct {
    int64_t  d_tag;
    uint64_t d_val;
} Elf64_Dyn;

typedef struct {
    uint32_t st_name;
    uint8_t  st_info;
    uint8_t  st_other;
    uint16_t st_shndx;
    uint64_t st_value;
    uint64_t st_size;
} Elf64_Sym;

typedef struct {
    uint64_t r_offset;
    uint64_t r_info;
    int64_t  r_addend;
} Elf64_Rela;

typedef struct nv_elf_module nv_elf_module_t;

/* Callback provided by linux_shim to resolve non-ELF (libc/pthread/X11) symbols */
typedef void *(*nv_shim_resolve_fn)(const char *sym_name, bool *is_data_out);

/* Initialize ELF loader (allocates macOS TPIDRRO_EL0 TSD slots for static + dynamic TLS) */
int nv_elf_loader_init(const char *search_dir, nv_shim_resolve_fn shim_resolver);

/* Load an ELF shared library by path or SONAME (returns cached handle if already loaded) */
nv_elf_module_t *nv_elf_load(const char *name_or_path);

/* Look up a symbol in a specific module (or globally if mod == NULL) */
void *nv_elf_dlsym(nv_elf_module_t *mod, const char *name);

/* Reverse lookup an address in loaded ELF modules (for dladdr) */
bool nv_elf_dladdr(const void *addr, const char **out_fname, void **out_fbase,
                   const char **out_sname, void **out_saddr);

/* Iterate loaded ELF modules (for dl_iterate_phdr) */
typedef int (*nv_elf_phdr_cb)(void *base, const char *name, const Elf64_Phdr *phdrs,
                              uint16_t phnum, void *data);
int nv_elf_iterate_phdr(nv_elf_phdr_cb cb, void *data);

/* Get load stats for diagnostics */
void nv_elf_dump_stats(void);

#endif /* NV_ELF_LOADER_H */
