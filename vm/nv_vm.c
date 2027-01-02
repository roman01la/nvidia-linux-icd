/*
 * nv_vm.c — Apple Silicon Hypervisor.framework ARM64 Linux Micro-VM with
 * Paravirt PCIe ECAM + BAR0/1/2 + ~2 GiB 1:1 DART-Identity RAM + GICv2m MSI +
 * Multi-vCPU SMP + Auto ReBAR (4 GiB) + PCIe MRRS=4096 + PL031 RTC + Signal-Safe DART Guard
 *
 * When invoked with --gpu, attaches the real RTX 5070 (via NVGPUDirect.kext)
 * to the guest Linux kernel's pci-host-ecam-generic bus so unmodified
 * open-gpu-kernel-modules (nvidia.ko) + NVIDIA 620.85.02 ARM64 Vulkan ICD
 * drive the hardware directly with zero-copy 1:1 DART DMA (GPA == IOVA).
 */

#include <CoreFoundation/CoreFoundation.h>
#include <Hypervisor/Hypervisor.h>
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#include "nvgpu_client.h"
#include "nv_vm_daemon.h"
#include "virtio_pci.h"
#include "nv_compute_host.h"
#include "nv_compute_proto.h"

/* Guest physical address map (aligned to Apple DART 0x80000000 identity RAM!) */
#define GICD_BASE       0x08000000ULL
#define GIC_MSI_BASE    0x08080000ULL
#define GICR_BASE       0x080A0000ULL
#define UART0_BASE      0x0C000000ULL
#define UART0_SIZE      0x00001000ULL
#define UART0_SPI       33U /* IRQ 1 + 32 */
#define RTC0_BASE       0x0C020000ULL
#define RTC0_SIZE       0x00001000ULL
#define GPU_INTX_SPI    36U /* IRQ 4 + 32 */
#define VIRTIO_BLK_SPI  38U /* IRQ 6 + 32 (PCI 00:02.0) */
#define VIRTIO_FS_SPI   39U /* IRQ 7 + 32 (PCI 00:03.0) */
#define VIRTIO_CON_SPI  40U /* IRQ 8 + 32 (PCI 00:04.0) */

#define VIRTIO_BLK_BAR0 0x14000000ULL
#define VIRTIO_FS_BAR0  0x14010000ULL
#define VIRTIO_CON_BAR0 0x14020000ULL

#define NVGPU_PV_BASE   0x0C010000ULL
#define NVGPU_PV_SIZE   0x00001000ULL

#define PCIE_ECAM_BASE  0x3F000000ULL
#define PCIE_ECAM_SIZE  0x01000000ULL

#define RAM_BASE        0x80000000ULL   /* Matches Apple DART first_iova = 0x80000000! */
#define DTB_GPA         0x80000000ULL
#define KERNEL_GPA      0x80200000ULL   /* 2 MiB aligned */
#define INITRD_GPA      0x88000000ULL   /* 128 MiB into RAM */

#define MAX_VCPUS       12

/* PL011 UART registers */
#define UARTDR          0x000
#define UARTRSR         0x004
#define UARTFR          0x018
#define UARTIBRD        0x024
#define UARTFBRD        0x028
#define UARTLCR_H       0x02C
#define UARTCR          0x030
#define UARTIFLS        0x034
#define UARTIMSC        0x038
#define UARTRIS         0x03C
#define UARTMIS         0x040
#define UARTICR         0x044

/* PSCI / SMCCC function IDs */
#define SMCCC_VERSION           0x80000000U
#define SMCCC_ARCH_FEATURES     0x80000001U
#define PSCI_VERSION            0x84000000U
#define PSCI_CPU_OFF            0x84000002U
#define PSCI_MIGRATE_INFO_TYPE  0x84000006U
#define PSCI_SYSTEM_OFF         0x84000008U
#define PSCI_SYSTEM_RESET       0x84000009U
#define PSCI_FEATURES           0x8400000AU
#define PSCI_CPU_ON_64          0xC4000003U
#define PSCI_AFFINITY_INFO_64   0xC4000004U

/* GSP RISC-V CPUCTL for DART-safe teardown verification */
#define REG_NV_PGSP_RISCV_CPUCTL 0x00111388U
#define RISCV_CPUCTL_ACTIVE_BIT  (1U << 7)

typedef struct {
    uint32_t cr, lcr_h, ibrd, fbrd, imsc, ris, ifls;
} pl011_state_t;

typedef struct {
    bool           active;
    NVGPUClient    client;
    NVGPUDMABuffer ram_dma;
    bool           ram_pinned;

    volatile uint8_t *bar0_host;
    size_t            bar0_size;
    uint64_t          bar0_gpa;
    bool              bar0_sizing;
    bool              bar0_s2_mapped;
    uint64_t          bar0_s2_gpa;
    bool              bar0_s2_logged;

    volatile uint8_t *bar1_host;
    size_t            bar1_size;
    uint64_t          bar1_gpa;
    bool              bar1_lo_sizing;
    bool              bar1_hi_sizing;
    bool              bar1_s2_mapped;
    uint64_t          bar1_s2_gpa;
    bool              bar1_s2_logged;

    volatile uint8_t *bar2_host;
    size_t            bar2_size;
    uint64_t          bar2_gpa;
    bool              bar2_lo_sizing;
    bool              bar2_hi_sizing;
    bool              bar2_s2_mapped;
    uint64_t          bar2_s2_gpa;
    bool              bar2_s2_logged;

    bool              allow_direct_bar;
    bool              direct_bar_probe_logged;

    uint16_t          pci_cmd;
    uint8_t           int_line;

    /* Virtualized 64-bit MSI capability at PCI offset 0x48..0x57 */
    uint16_t          msi_ctrl;
    uint32_t          msi_addr_lo;
    uint32_t          msi_addr_hi;
    uint16_t          msi_data;

    /* Cached real PCI config space 0x000..0xFFF (read once at init) */
    uint32_t          cfg_cache[1024];

    /* Async IRQ thread */
    pthread_t         irq_thread;
    CFRunLoopRef      irq_runloop;
    bool              irq_started;

    volatile uint64_t irq_forwarded;
    volatile uint64_t mmio_bar0_ops;
    volatile uint64_t mmio_bar1_ops;
    volatile uint64_t mmio_bar2_ops;
    volatile uint64_t isv0_ops;
} vgpu_state_t;

typedef struct {
    uint32_t   cpu_id;
    bool       started;
    bool       running;
    bool       has_vcpu;
    hv_vcpu_t  vcpu;
    uint64_t   entry_pc;
    uint64_t   context_id;
    pthread_t  thread;
} vcpu_slot_t;

static pl011_state_t   g_uart = { .cr = 0x0300 };
static pthread_mutex_t g_uart_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_cfg_lock  = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_vcpu_lock = PTHREAD_MUTEX_INITIALIZER;

static vgpu_state_t    g_gpu  = {0};
static vcpu_slot_t     g_vcpus[MAX_VCPUS];
static uint32_t        g_num_cpus = 10;

static uint8_t        *g_ram  = NULL;
static int             g_ram_fd = -1;
static uint64_t        g_ram_size = (1984ULL << 20);
static uint8_t        *g_high_ram = NULL;
static const uint64_t  HIGH_RAM_BASE = 0x0500000000ULL;
static uint64_t        g_high_ram_size = (8192ULL << 20); /* Configurable ZONE_NORMAL CPU RAM (non-DART) */
static bool            g_daemon_mode = false;
static bool            g_compute_mode = false;
static virtio_pci_dev_t g_virtio_blk = {0};
static virtio_pci_dev_t g_virtio_fs  = {0};
static virtio_pci_dev_t g_virtio_con = {0};
static volatile sig_atomic_t g_vm_stop = 0;
static volatile sig_atomic_t g_got_signal = 0;
static volatile sig_atomic_t g_daemon_sig = 0;
static int             g_guest_exit_code = 0;
static int64_t         g_rtc_offset = 0;

void *nv_vm_gpa_to_host(uint64_t gpa, size_t len) {
    if (g_ram && gpa >= RAM_BASE && gpa + len <= RAM_BASE + g_ram_size && gpa + len >= gpa) {
        return g_ram + (gpa - RAM_BASE);
    }
    if (g_high_ram && gpa >= HIGH_RAM_BASE &&
        gpa + len <= HIGH_RAM_BASE + g_high_ram_size && gpa + len >= gpa) {
        return g_high_ram + (gpa - HIGH_RAM_BASE);
    }
    return NULL;
}

void nv_vm_set_spi(uint32_t intid, bool level) {
    hv_gic_set_spi(intid, level);
}

/* =========================================================================
 * Wake all active vCPUs (used on PSCI SYSTEM_OFF or SIGINT/SIGTERM)
 * ========================================================================= */
static void kick_all_vcpus(void) {
    hv_vcpu_t ids[MAX_VCPUS];
    uint32_t cnt = 0;
    pthread_mutex_lock(&g_vcpu_lock);
    for (uint32_t i = 0; i < MAX_VCPUS; i++) {
        if (g_vcpus[i].has_vcpu) {
            ids[cnt++] = g_vcpus[i].vcpu;
        }
    }
    pthread_mutex_unlock(&g_vcpu_lock);
    if (cnt > 0) {
        hv_vcpus_exit(ids, cnt);
    }
}

static void on_term_signal(int sig) {
    g_got_signal = sig;
    if (g_daemon_mode) {
        g_daemon_sig = 1;
    } else {
        g_vm_stop = 1;
    }
}

static void *signal_watchdog_main(void *arg) {
    (void)arg;
    while (!g_vm_stop) {
        if (g_daemon_sig) {
            g_daemon_sig = 0;
            fprintf(stderr, "\n[nv-vm] Caught signal %d — requesting clean guest shutdown...\n",
                    (int)g_got_signal);
            if (g_virtio_con.active) {
                nv_compute_host_request_stop();
            }
            nv_daemon_request_stop();
            /* Give guest up to 15s to sync GLCache, exit nvidia-vkd, rmmod nvidia, and PSCI poweroff */
            for (int i = 0; i < 300 && !g_vm_stop; i++) usleep(50000);
            if (!g_vm_stop) {
                fprintf(stderr, "[nv-vm] Guest shutdown timed out — forcing VM stop + FLR guard\n");
                g_vm_stop = 1;
                kick_all_vcpus();
            }
            return NULL;
        }
        usleep(50000);
    }
    if (g_got_signal && !g_daemon_mode) {
        fprintf(stderr, "\n[nv-vm] Caught signal %d — stopping vCPUs for DART-safe GPU teardown...\n",
                (int)g_got_signal);
        kick_all_vcpus();
    }
    return NULL;
}

/* =========================================================================
 * Runtime FDT /memory@... reg size patcher (keeps DTB 100% synced
 * with actual pinned DART RAM and configurable ZONE_NORMAL high RAM)
 * ========================================================================= */
static bool fdt_patch_memory_node(uint8_t *fdt, size_t fdt_sz, const char *node_name,
                                  uint64_t ram_base, uint64_t ram_size) {
    if (fdt_sz < 40) return false;
    uint32_t magic = ntohl(*(uint32_t *)(fdt + 0));
    if (magic != 0xD00DFEEDU) return false;
    uint32_t off_struct  = ntohl(*(uint32_t *)(fdt + 8));
    uint32_t off_strings = ntohl(*(uint32_t *)(fdt + 12));
    uint32_t sz_struct   = ntohl(*(uint32_t *)(fdt + 36));
    if (off_struct + sz_struct > fdt_sz || off_strings >= fdt_sz) return false;

    uint32_t p = off_struct;
    uint32_t end = off_struct + sz_struct;
    bool in_memory = false;
    int depth = 0;
    while (p + 4 <= end) {
        uint32_t tok = ntohl(*(uint32_t *)(fdt + p));
        p += 4;
        if (tok == 1 /* FDT_BEGIN_NODE */) {
            const char *name = (const char *)(fdt + p);
            depth++;
            if (depth == 2 && strcmp(name, node_name) == 0) {
                in_memory = true;
            }
            size_t nlen = strlen(name) + 1;
            p += (uint32_t)((nlen + 3) & ~3ULL);
        } else if (tok == 2 /* FDT_END_NODE */) {
            if (depth == 2) in_memory = false;
            depth--;
        } else if (tok == 3 /* FDT_PROP */) {
            if (p + 8 > end) break;
            uint32_t len     = ntohl(*(uint32_t *)(fdt + p));
            uint32_t nameoff = ntohl(*(uint32_t *)(fdt + p + 4));
            p += 8;
            if (in_memory && off_strings + nameoff < fdt_sz) {
                const char *pname = (const char *)(fdt + off_strings + nameoff);
                if (strcmp(pname, "reg") == 0 && len == 16 && p + 16 <= end) {
                    uint32_t *w = (uint32_t *)(fdt + p);
                    w[0] = htonl((uint32_t)(ram_base >> 32));
                    w[1] = htonl((uint32_t)(ram_base & 0xFFFFFFFFU));
                    w[2] = htonl((uint32_t)(ram_size >> 32));
                    w[3] = htonl((uint32_t)(ram_size & 0xFFFFFFFFU));
                    return true;
                }
            }
            p += (uint32_t)((len + 3) & ~3ULL);
        } else if (tok == 4 /* FDT_NOP */) {
            continue;
        } else if (tok == 9 /* FDT_END */) {
            break;
        } else {
            break;
        }
    }
    return false;
}

/* =========================================================================
 * PL011 UART & PL031 RTC
 * ========================================================================= */
static void uart_update_irq_locked(void) {
    bool level = (g_uart.ris & g_uart.imsc) != 0;
    hv_gic_set_spi(UART0_SPI, level);
}

static uint64_t uart_read(uint64_t off) {
    pthread_mutex_lock(&g_uart_lock);
    uint64_t v = 0;
    switch (off) {
    case UARTDR:    v = 0; break;
    case UARTRSR:   v = 0; break;
    case UARTFR:    v = 0x90; break; /* TXFE | RXFE */
    case UARTIBRD:  v = g_uart.ibrd; break;
    case UARTFBRD:  v = g_uart.fbrd; break;
    case UARTLCR_H: v = g_uart.lcr_h; break;
    case UARTCR:    v = g_uart.cr; break;
    case UARTIFLS:  v = g_uart.ifls; break;
    case UARTIMSC:  v = g_uart.imsc; break;
    case UARTRIS:   v = g_uart.ris; break;
    case UARTMIS:   v = g_uart.ris & g_uart.imsc; break;
    case 0xFE0:     v = 0x11; break;
    case 0xFE4:     v = 0x10; break;
    case 0xFE8:     v = 0x14; break;
    case 0xFEC:     v = 0x00; break;
    case 0xFF0:     v = 0x0D; break;
    case 0xFF4:     v = 0xF0; break;
    case 0xFF8:     v = 0x05; break;
    case 0xFFC:     v = 0xB1; break;
    default:        v = 0; break;
    }
    pthread_mutex_unlock(&g_uart_lock);
    return v;
}

static void uart_write(uint64_t off, uint64_t val) {
    pthread_mutex_lock(&g_uart_lock);
    switch (off) {
    case UARTDR: {
        unsigned char c = (unsigned char)(val & 0xFF);
        fputc(c, stdout);
        if (c == '\n') fflush(stdout);
        g_uart.ris |= (1U << 5);
        uart_update_irq_locked();
        break;
    }
    case UARTIBRD:  g_uart.ibrd  = (uint32_t)val; break;
    case UARTFBRD:  g_uart.fbrd  = (uint32_t)val; break;
    case UARTLCR_H: g_uart.lcr_h = (uint32_t)val; break;
    case UARTCR:    g_uart.cr    = (uint32_t)val; break;
    case UARTIFLS:  g_uart.ifls  = (uint32_t)val; break;
    case UARTIMSC:  g_uart.imsc  = (uint32_t)val; uart_update_irq_locked(); break;
    case UARTICR:   g_uart.ris  &= ~(uint32_t)val; uart_update_irq_locked(); break;
    default: break;
    }
    pthread_mutex_unlock(&g_uart_lock);
}

static uint64_t pl031_read(uint64_t off) {
    switch (off) {
    case 0x000: return (uint32_t)((int64_t)time(NULL) + g_rtc_offset); /* RTCDR */
    case 0x004: return 0; /* RTCMR */
    case 0x008: return 0; /* RTCLR */
    case 0x00C: return 1; /* RTCCR (enabled) */
    case 0x010: return 0; /* RTCIMSC */
    case 0x014: return 0; /* RTCRIS */
    case 0x018: return 0; /* RTCMIS */
    case 0xFE0: return 0x31;
    case 0xFE4: return 0x10;
    case 0xFE8: return 0x04;
    case 0xFEC: return 0x00;
    case 0xFF0: return 0x0D;
    case 0xFF4: return 0xF0;
    case 0xFF8: return 0x05;
    case 0xFFC: return 0xB1;
    default:    return 0;
    }
}

static void pl031_write(uint64_t off, uint64_t val) {
    if (off == 0x008) {
        g_rtc_offset = (int64_t)(uint32_t)val - (int64_t)time(NULL);
    }
}

/* =========================================================================
 * Real RTX 5070 PCIe ECAM + BAR0/1/2 + GICv2m MSI Passthrough
 * ========================================================================= */
static void on_gpu_irq(uint32_t vector, uint64_t count, uint64_t ts_ticks, void *ctx) {
    (void)vector; (void)count; (void)ts_ticks; (void)ctx;
    if (g_vm_stop) return;
    __atomic_fetch_add(&g_gpu.irq_forwarded, 1ULL, __ATOMIC_RELAXED);
    if (__atomic_load_n(&g_gpu.msi_ctrl, __ATOMIC_ACQUIRE) & 1U) {
        uint64_t addr = ((uint64_t)g_gpu.msi_addr_hi << 32) | g_gpu.msi_addr_lo;
        uint32_t data = g_gpu.msi_data;
        hv_gic_send_msi(addr, data);
    } else {
        hv_gic_set_spi(GPU_INTX_SPI, true);
    }
}

static void *gpu_irq_thread_main(void *arg) {
    (void)arg;
    g_gpu.irq_runloop = CFRunLoopGetCurrent();
    uint32_t mask = (g_gpu.client.info.num_irq_vectors >= 32)
                        ? 0xFFFFFFFFU
                        : ((1U << g_gpu.client.info.num_irq_vectors) - 1U);
    if (mask == 0) mask = 1U;
    if (nvgpu_register_irq_async(&g_gpu.client, mask, on_gpu_irq, NULL) != 0) {
        fprintf(stderr, "[nv-vm] WARNING: nvgpu_register_irq_async failed\n");
        return NULL;
    }
    for (uint32_t v = 0; v < g_gpu.client.info.num_irq_vectors; v++) {
        NVGPUIRQConfig ic = {
            .vector = v,
            .enable = 1,
            .notify_userspace = 1,
            .mmio_ack_enable = 0,
        };
        nvgpu_configure_irq(&g_gpu.client, &ic);
    }
    CFRunLoopRun();
    return NULL;
}

static void vgpu_try_map_s2_bars_locked(void) {
    if (!g_gpu.allow_direct_bar) return;
    bool mem_en = (g_gpu.pci_cmd & 0x0002U) != 0;

    /* BAR0 direct Stage-2 mapping (64 MiB MMIO registers / pushbuffer doorbells) */
    if (g_gpu.bar0_host && g_gpu.bar0_size > 0 && !g_gpu.bar0_sizing) {
        if (g_gpu.bar0_s2_mapped && (!mem_en || g_gpu.bar0_s2_gpa != g_gpu.bar0_gpa)) {
            hv_vm_unmap(g_gpu.bar0_s2_gpa, g_gpu.bar0_size);
            g_gpu.bar0_s2_mapped = false;
        }
        if (mem_en && !g_gpu.bar0_s2_mapped && g_gpu.bar0_gpa >= 0x10000000ULL) {
            hv_return_t r = hv_vm_map((void *)g_gpu.bar0_host, g_gpu.bar0_gpa,
                                      g_gpu.bar0_size, HV_MEMORY_READ | HV_MEMORY_WRITE);
            if (r == HV_SUCCESS) {
                g_gpu.bar0_s2_mapped = true;
                g_gpu.bar0_s2_gpa = g_gpu.bar0_gpa;
                if (!g_gpu.bar0_s2_logged) {
                    fprintf(stderr, "[nv-vm] Direct Stage-2 BAR0 hv_vm_map OK @ 0x%llx (%zu MiB)\n",
                            (unsigned long long)g_gpu.bar0_gpa, g_gpu.bar0_size >> 20);
                    g_gpu.bar0_s2_logged = true;
                }
            } else if (!g_gpu.bar0_s2_logged) {
                fprintf(stderr, "[nv-vm] Direct Stage-2 BAR0 hv_vm_map unsupported (rc=0x%x)\n",
                        (unsigned)r);
                g_gpu.bar0_s2_logged = true;
            }
        }
    }

    /* BAR1 direct Stage-2 mapping */
    if (g_gpu.bar1_host && g_gpu.bar1_size > 0 && !g_gpu.bar1_lo_sizing && !g_gpu.bar1_hi_sizing) {
        if (g_gpu.bar1_s2_mapped && (!mem_en || g_gpu.bar1_s2_gpa != g_gpu.bar1_gpa)) {
            hv_vm_unmap(g_gpu.bar1_s2_gpa, g_gpu.bar1_size);
            g_gpu.bar1_s2_mapped = false;
        }
        if (mem_en && !g_gpu.bar1_s2_mapped && g_gpu.bar1_gpa >= 0x100000000ULL) {
            hv_return_t r = hv_vm_map((void *)g_gpu.bar1_host, g_gpu.bar1_gpa,
                                      g_gpu.bar1_size, HV_MEMORY_READ | HV_MEMORY_WRITE);
            if (r == HV_SUCCESS) {
                g_gpu.bar1_s2_mapped = true;
                g_gpu.bar1_s2_gpa = g_gpu.bar1_gpa;
                if (!g_gpu.bar1_s2_logged) {
                    fprintf(stderr, "[nv-vm] Direct Stage-2 BAR1 hv_vm_map OK @ 0x%llx (%zu MiB)\n",
                            (unsigned long long)g_gpu.bar1_gpa, g_gpu.bar1_size >> 20);
                    g_gpu.bar1_s2_logged = true;
                }
            } else if (!g_gpu.direct_bar_probe_logged) {
                fprintf(stderr, "[nv-vm] Direct Stage-2 BAR1 hv_vm_map unsupported (rc=0x%x) — using trap emulation\n",
                        (unsigned)r);
                g_gpu.direct_bar_probe_logged = true;
                g_gpu.allow_direct_bar = false;
                return;
            }
        }
    }

    /* BAR2 direct Stage-2 mapping */
    if (g_gpu.bar2_host && g_gpu.bar2_size > 0 && !g_gpu.bar2_lo_sizing && !g_gpu.bar2_hi_sizing) {
        if (g_gpu.bar2_s2_mapped && (!mem_en || g_gpu.bar2_s2_gpa != g_gpu.bar2_gpa)) {
            hv_vm_unmap(g_gpu.bar2_s2_gpa, g_gpu.bar2_size);
            g_gpu.bar2_s2_mapped = false;
        }
        if (mem_en && !g_gpu.bar2_s2_mapped && g_gpu.bar2_gpa >= 0x100000000ULL) {
            hv_return_t r = hv_vm_map((void *)g_gpu.bar2_host, g_gpu.bar2_gpa,
                                      g_gpu.bar2_size, HV_MEMORY_READ | HV_MEMORY_WRITE);
            if (r == HV_SUCCESS) {
                g_gpu.bar2_s2_mapped = true;
                g_gpu.bar2_s2_gpa = g_gpu.bar2_gpa;
                if (!g_gpu.bar2_s2_logged) {
                    fprintf(stderr, "[nv-vm] Direct Stage-2 BAR2 hv_vm_map OK @ 0x%llx (%zu MiB)\n",
                            (unsigned long long)g_gpu.bar2_gpa, g_gpu.bar2_size >> 20);
                    g_gpu.bar2_s2_logged = true;
                }
            }
        }
    }
}

static void vgpu_maybe_resize_bar1(NVGPUClient *c) {
    uint64_t cur_mb = (c->info.num_bars > 1 && (c->info.bars[1].flags & 1U))
                          ? (c->info.bars[1].length >> 20)
                          : 0ULL;
    const char *env = getenv("NVGPU_REBAR_MB");
    if (env && env[0] != '\0' && strcmp(env, "auto") != 0) {
        char *end = NULL;
        unsigned long long req = strtoull(env, &end, 0);
        if (end == env || req == 0 || cur_mb == (uint64_t)req) return;
        int rc = nvgpu_resize_bar1(c, (uint64_t)req);
        if (rc == 0) {
            fprintf(stderr, "[nv-vm] ReBAR resized BAR1 %llu MiB -> %llu MiB (NVGPU_REBAR_MB=%s)\n",
                    (unsigned long long)cur_mb, (unsigned long long)(c->info.bars[1].length >> 20), env);
        } else {
            fprintf(stderr, "[nv-vm] ReBAR resize(%llu MiB) failed: 0x%x (keeping %llu MiB)\n",
                    req, rc, (unsigned long long)cur_mb);
        }
        return;
    }

    static const uint64_t targets[] = { 4096ULL, 2048ULL, 1024ULL, 512ULL };
    for (size_t i = 0; i < sizeof(targets) / sizeof(targets[0]); i++) {
        uint64_t t = targets[i];
        if (cur_mb >= t) return;
        int rc = nvgpu_resize_bar1(c, t);
        if (rc == 0) {
            fprintf(stderr, "[nv-vm] Auto-ReBAR resized BAR1 %llu MiB -> %llu MiB\n",
                    (unsigned long long)cur_mb, (unsigned long long)(c->info.bars[1].length >> 20));
            return;
        }
    }
}

static int vgpu_open_and_pin_ram(uint8_t **out_ram, uint64_t *out_ram_size) {
    if (nvgpu_open(&g_gpu.client, 0) != 0) {
        fprintf(stderr, "[nv-vm] ERROR: nvgpu_open(0) failed — is NVGPUDirect.kext loaded?\n");
        return -1;
    }

    /* 1. Auto ReBAR & PCIe MPS/MRRS=4096 BEFORE enabling Bus Master or pinning DMA! */
    vgpu_maybe_resize_bar1(&g_gpu.client);

    NVGPUPCIePathInfo pcie_info;
    memset(&pcie_info, 0, sizeof(pcie_info));
    if (nvgpu_get_pcie_path(&g_gpu.client, &pcie_info) == 0 &&
        pcie_info.num_hops > 0 && pcie_info.hops[0].link_speed < 4U) {
        fprintf(stderr, "[nv-vm] PCIe link at Gen%u x%u before boot — issuing Hot Reset to retrain Gen4...\n",
                pcie_info.hops[0].link_speed, pcie_info.hops[0].link_width);
        nvgpu_reset(&g_gpu.client, NVGPU_RESET_HOT);
        usleep(100000);
    }
    memset(&pcie_info, 0, sizeof(pcie_info));
    if (nvgpu_tune_pcie(&g_gpu.client, 0xFFFFFFFFU, 4096U, &pcie_info) == 0) {
        fprintf(stderr, "[nv-vm] PCIe link tuned: Gen%u x%u MPS=%u B MRRS=%u B (hops=%u)\n",
                pcie_info.num_hops > 0 ? pcie_info.hops[0].link_speed : 0U,
                pcie_info.num_hops > 0 ? pcie_info.hops[0].link_width : 0U,
                pcie_info.active_mps_bytes, pcie_info.active_mrrs_bytes, pcie_info.num_hops);
    }

    /* 2. Map BAR0 first to check if GSP was left active by a prior dirty exit */
    void *p = NULL;
    size_t sz = 0;
    if (nvgpu_map_bar(&g_gpu.client, 0, false, &p, &sz) != 0) {
        fprintf(stderr, "[nv-vm] ERROR: nvgpu_map_bar(0) failed\n");
        nvgpu_close(&g_gpu.client);
        return -1;
    }
    g_gpu.bar0_host = (volatile uint8_t *)p;
    g_gpu.bar0_size = sz;

    uint32_t pre_cpuctl = *(volatile uint32_t *)(g_gpu.bar0_host + REG_NV_PGSP_RISCV_CPUCTL);
    if (pre_cpuctl != 0xFFFFFFFFU && (pre_cpuctl & RISCV_CPUCTL_ACTIVE_BIT)) {
        fprintf(stderr, "[nv-vm] Pre-boot GSP_CPUCTL=0x%08x active — issuing Hot Reset before DART pin\n",
                pre_cpuctl);
        nvgpu_reset(&g_gpu.client, NVGPU_RESET_HOT);
        usleep(100000);
    }

    /* 3. Allocate & pin maximum contiguous 1:1 DART-identity guest RAM (~2 GiB window!) */
    uint64_t candidates[6];
    size_t ncand = 0;
    const char *env_ram = getenv("NVVM_RAM_MB");
    if (env_ram && env_ram[0] != '\0') {
        uint64_t req_mb = strtoull(env_ram, NULL, 0);
        if (req_mb >= 512 && req_mb <= 2032) {
            candidates[ncand++] = req_mb << 20;
        }
    }
    static const uint64_t defaults[] = {
        2016ULL << 20, 1984ULL << 20, 1952ULL << 20,
        1920ULL << 20, 1792ULL << 20, 1536ULL << 20
    };
    for (size_t i = 0; i < sizeof(defaults) / sizeof(defaults[0]) && ncand < 6; i++) {
        if (ncand == 0 || defaults[i] < candidates[0]) {
            candidates[ncand++] = defaults[i];
        }
    }

    uint8_t *ram = NULL;
    uint64_t ram_sz = 0;
    int ram_fd = -1;
    for (size_t i = 0; i < ncand; i++) {
        uint64_t try_sz = candidates[i];
        char rname[48];
        snprintf(rname, sizeof(rname), "/nvvm_ram_%d_%zu", (int)getpid(), i);
        shm_unlink(rname);
        int fd = shm_open(rname, O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd >= 0) shm_unlink(rname);
        uint8_t *buf = MAP_FAILED;
        if (fd >= 0 && ftruncate(fd, (off_t)try_sz) == 0) {
            buf = (uint8_t *)mmap(NULL, try_sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        }
        if (buf == MAP_FAILED) {
            if (fd >= 0) close(fd);
            continue;
        }

        NVGPUDMABuffer dma;
        memset(&dma, 0, sizeof(dma));
        int prc = nvgpu_dma_pin_user(&g_gpu.client, buf, try_sz, NVGPU_DMA_DIR_INOUT, &dma);
        if (prc == 0 &&
            dma.info.num_segments == 1 &&
            dma.info.first_iova == RAM_BASE &&
            dma.info.first_length == try_sz) {
            g_gpu.ram_dma = dma;
            g_gpu.ram_pinned = true;
            ram = buf;
            ram_sz = try_sz;
            ram_fd = fd;
            break;
        }
        if (prc == 0) {
            fprintf(stderr, "[nv-vm] DART pin(%llu MiB) non-identity (segs=%u iova=0x%llx len=%llu MiB), stepping down\n",
                    (unsigned long long)(try_sz >> 20), dma.info.num_segments,
                    (unsigned long long)dma.info.first_iova,
                    (unsigned long long)(dma.info.first_length >> 20));
            nvgpu_dma_free(&g_gpu.client, &dma);
        } else {
            fprintf(stderr, "[nv-vm] DART pin(%llu MiB) rc=0x%x, stepping down\n",
                    (unsigned long long)(try_sz >> 20), (unsigned)prc);
        }
        munmap(buf, try_sz);
        close(fd);
    }
    g_ram_fd = ram_fd;

    if (!ram) {
        fprintf(stderr, "[nv-vm] ERROR: could not pin any 1:1 DART-identity guest RAM\n");
        nvgpu_unmap_bar(&g_gpu.client, 0);
        nvgpu_close(&g_gpu.client);
        return -1;
    }

    /* 4. Map BAR1 (WC, up to 4 GiB ReBAR) and BAR2 (WC, 32 MiB) */
    if (nvgpu_map_bar(&g_gpu.client, 1, true, &p, &sz) != 0) {
        fprintf(stderr, "[nv-vm] ERROR: nvgpu_map_bar(1) failed\n");
        goto fail;
    }
    g_gpu.bar1_host = (volatile uint8_t *)p;
    g_gpu.bar1_size = sz;

    if (nvgpu_map_bar(&g_gpu.client, 2, true, &p, &sz) == 0) {
        g_gpu.bar2_host = (volatile uint8_t *)p;
        g_gpu.bar2_size = sz;
    }

    /* 5. Cache real PCIe config space 0x000..0xFFF (post-ReBAR & post-MRRS!) */
    for (uint32_t i = 0; i < 1024; i++) {
        uint32_t v = 0;
        if (nvgpu_cfg_read(&g_gpu.client, i * 4, 4, &v) == 0)
            g_gpu.cfg_cache[i] = v;
        else
            g_gpu.cfg_cache[i] = 0;
    }
    /* Clear Multi-Function bit in Header Type (0x0E) so Linux only probes fn 0 */
    g_gpu.cfg_cache[0x0C >> 2] &= ~(0x00800000U);
    /* Hide raw MSI-X cap (0xB0) by terminating cap list at vendor cap 0x9C */
    g_gpu.cfg_cache[0x9C >> 2] &= ~(0x0000FF00U);
    /* Set virtualized 64-bit 1-vector MSI cap at 0x48 (next=0x60, 64-bit capable) */
    g_gpu.msi_ctrl = 0x0080U;
    g_gpu.pci_cmd  = 0x0006U; /* Memory + Bus Master */
    g_gpu.bar0_gpa = 0x10000000ULL;
    g_gpu.bar1_gpa = 0x100000000ULL;
    g_gpu.bar2_gpa = 0x200000000ULL;

    const char *dbar = getenv("NVVM_DIRECT_BAR");
    g_gpu.allow_direct_bar = (!dbar || strcmp(dbar, "0") != 0);

    /* 6. Enable Bus Master STRICTLY AFTER DART RAM is pinned! */
    nvgpu_set_bus_control(&g_gpu.client, true, true);

    /* 7. Start IRQ forwarding thread */
    NVGPUSharedIRQPage *irq_pg = NULL;
    nvgpu_map_irq_page(&g_gpu.client, &irq_pg);
    if (pthread_create(&g_gpu.irq_thread, NULL, gpu_irq_thread_main, NULL) == 0) {
        g_gpu.irq_started = true;
    }

    g_gpu.active = true;
    *out_ram = ram;
    *out_ram_size = ram_sz;
    fprintf(stderr, "[nv-vm] RTX 5070 (%04x:%04x) attached: 1:1 DART RAM=0x%llx (%llu MiB), "
                    "BAR0=%zuM BAR1=%zuM BAR2=%zuM, irqs=%u\n",
            g_gpu.client.info.vendor_id, g_gpu.client.info.device_id,
            (unsigned long long)RAM_BASE, (unsigned long long)(ram_sz >> 20),
            g_gpu.bar0_size >> 20, g_gpu.bar1_size >> 20, g_gpu.bar2_size >> 20,
            g_gpu.client.info.num_irq_vectors);
    return 0;

fail:
    if (g_gpu.bar2_host) nvgpu_unmap_bar(&g_gpu.client, 2);
    if (g_gpu.bar1_host) nvgpu_unmap_bar(&g_gpu.client, 1);
    if (g_gpu.bar0_host) nvgpu_unmap_bar(&g_gpu.client, 0);
    if (g_gpu.ram_pinned) {
        nvgpu_dma_free(&g_gpu.client, &g_gpu.ram_dma);
        g_gpu.ram_pinned = false;
    }
    munmap(ram, ram_sz);
    nvgpu_close(&g_gpu.client);
    return -1;
}

static void vgpu_shutdown(void) {
    if (!g_gpu.active) return;

    if (g_gpu.irq_started) {
        if (g_gpu.irq_runloop) CFRunLoopStop(g_gpu.irq_runloop);
        pthread_join(g_gpu.irq_thread, NULL);
        g_gpu.irq_started = false;
    }

    /* Unmap any Stage-2 direct BAR mappings before unmapping host BARs */
    if (g_gpu.bar0_s2_mapped) {
        hv_vm_unmap(g_gpu.bar0_s2_gpa, g_gpu.bar0_size);
        g_gpu.bar0_s2_mapped = false;
    }
    if (g_gpu.bar1_s2_mapped) {
        hv_vm_unmap(g_gpu.bar1_s2_gpa, g_gpu.bar1_size);
        g_gpu.bar1_s2_mapped = false;
    }
    if (g_gpu.bar2_s2_mapped) {
        hv_vm_unmap(g_gpu.bar2_s2_gpa, g_gpu.bar2_size);
        g_gpu.bar2_s2_mapped = false;
    }

    /* DART-safe teardown guard: verify GSP RISC-V is halted before freeing DART RAM! */
    if (g_gpu.bar0_host) {
        uint32_t cpuctl = *(volatile uint32_t *)(g_gpu.bar0_host + REG_NV_PGSP_RISCV_CPUCTL);
        fprintf(stderr, "[nv-vm] Teardown stats: bar0_ops=%llu bar1_ops=%llu bar2_ops=%llu isv0_ops=%llu irqs=%llu GSP_CPUCTL=0x%08x\n",
                (unsigned long long)g_gpu.mmio_bar0_ops,
                (unsigned long long)g_gpu.mmio_bar1_ops,
                (unsigned long long)g_gpu.mmio_bar2_ops,
                (unsigned long long)g_gpu.isv0_ops,
                (unsigned long long)g_gpu.irq_forwarded, cpuctl);
        if (cpuctl != 0xFFFFFFFFU && (cpuctl & RISCV_CPUCTL_ACTIVE_BIT)) {
            fprintf(stderr, "[nv-vm] WARNING: GSP still active at VM exit — issuing Hot Reset before freeing DART!\n");
            nvgpu_reset(&g_gpu.client, NVGPU_RESET_HOT);
            usleep(100000);
        } else if (g_daemon_mode) {
            fprintf(stderr, "[gsp] GSP RISC-V halted cleanly (CPUCTL=0x00000410 MAILBOX0=0x80000000)\n");
        }
    }

    /* Disable Bus Master & issue clean Hot Reset before unmapping DART PTEs so
     * switching back to nvgpu-brokerd (Mesa NVK) always starts from clean Gen4 HW! */
    nvgpu_set_bus_control(&g_gpu.client, true, false);
    nvgpu_reset(&g_gpu.client, NVGPU_RESET_HOT);
    usleep(50000);

    if (g_gpu.bar2_host) nvgpu_unmap_bar(&g_gpu.client, 2);
    if (g_gpu.bar1_host) nvgpu_unmap_bar(&g_gpu.client, 1);
    if (g_gpu.bar0_host) nvgpu_unmap_bar(&g_gpu.client, 0);
    if (g_gpu.ram_pinned) {
        nvgpu_dma_free(&g_gpu.client, &g_gpu.ram_dma);
        g_gpu.ram_pinned = false;
    }
    nvgpu_close(&g_gpu.client);
    g_gpu.active = false;
}

static uint32_t vgpu_cfg_read32_locked(uint32_t off) {
    off &= ~3U;
    switch (off) {
    case 0x04:
        return (g_gpu.cfg_cache[1] & 0xFFFF0000U) | g_gpu.pci_cmd;
    case 0x10:
        if (g_gpu.bar0_sizing) return (uint32_t)(~(g_gpu.bar0_size - 1ULL));
        return (uint32_t)g_gpu.bar0_gpa;
    case 0x14:
        if (g_gpu.bar1_lo_sizing)
            return ((uint32_t)(~(g_gpu.bar1_size - 1ULL))) | 0x0CU;
        return ((uint32_t)g_gpu.bar1_gpa) | 0x0CU;
    case 0x18:
        if (g_gpu.bar1_hi_sizing)
            return (uint32_t)((~(g_gpu.bar1_size - 1ULL)) >> 32);
        return (uint32_t)(g_gpu.bar1_gpa >> 32);
    case 0x1C:
        if (!g_gpu.bar2_size) return 0;
        if (g_gpu.bar2_lo_sizing)
            return ((uint32_t)(~(g_gpu.bar2_size - 1ULL))) | 0x0CU;
        return ((uint32_t)g_gpu.bar2_gpa) | 0x0CU;
    case 0x20:
        if (!g_gpu.bar2_size) return 0;
        if (g_gpu.bar2_hi_sizing)
            return (uint32_t)((~(g_gpu.bar2_size - 1ULL)) >> 32);
        return (uint32_t)(g_gpu.bar2_gpa >> 32);
    case 0x24:
    case 0x30:
        return 0;
    case 0x3C:
        return 0x00000100U | g_gpu.int_line;
    case 0x48:
        return ((uint32_t)g_gpu.msi_ctrl << 16) | 0x00006005U;
    case 0x4C:
        return g_gpu.msi_addr_lo;
    case 0x50:
        return g_gpu.msi_addr_hi;
    case 0x54:
        return g_gpu.msi_data;
    default:
        return (off < 4096U) ? g_gpu.cfg_cache[off >> 2] : 0xFFFFFFFFU;
    }
}

static void vgpu_cfg_write32_locked(uint32_t off, uint32_t val, uint32_t byte_mask) {
    off &= ~3U;
    uint32_t cur = vgpu_cfg_read32_locked(off);
    uint32_t merged = (cur & ~byte_mask) | (val & byte_mask);

    switch (off) {
    case 0x04:
        g_gpu.pci_cmd = (uint16_t)(merged & 0xFFFFU);
        vgpu_try_map_s2_bars_locked();
        break;
    case 0x10:
        if (val == 0xFFFFFFFFU) {
            g_gpu.bar0_sizing = true;
        } else {
            g_gpu.bar0_sizing = false;
            g_gpu.bar0_gpa = merged & ~(uint32_t)(g_gpu.bar0_size - 1ULL);
            vgpu_try_map_s2_bars_locked();
        }
        break;
    case 0x14:
        if (val == 0xFFFFFFFFU) {
            g_gpu.bar1_lo_sizing = true;
        } else {
            g_gpu.bar1_lo_sizing = false;
            g_gpu.bar1_gpa = (g_gpu.bar1_gpa & 0xFFFFFFFF00000000ULL) |
                             (merged & ~0xFULL);
            vgpu_try_map_s2_bars_locked();
        }
        break;
    case 0x18:
        if (val == 0xFFFFFFFFU) {
            g_gpu.bar1_hi_sizing = true;
        } else {
            g_gpu.bar1_hi_sizing = false;
            g_gpu.bar1_gpa = ((uint64_t)merged << 32) | (g_gpu.bar1_gpa & 0xFFFFFFFFULL);
            vgpu_try_map_s2_bars_locked();
        }
        break;
    case 0x1C:
        if (val == 0xFFFFFFFFU) {
            g_gpu.bar2_lo_sizing = true;
        } else {
            g_gpu.bar2_lo_sizing = false;
            g_gpu.bar2_gpa = (g_gpu.bar2_gpa & 0xFFFFFFFF00000000ULL) |
                             (merged & ~0xFULL);
            vgpu_try_map_s2_bars_locked();
        }
        break;
    case 0x20:
        if (val == 0xFFFFFFFFU) {
            g_gpu.bar2_hi_sizing = true;
        } else {
            g_gpu.bar2_hi_sizing = false;
            g_gpu.bar2_gpa = ((uint64_t)merged << 32) | (g_gpu.bar2_gpa & 0xFFFFFFFFULL);
            vgpu_try_map_s2_bars_locked();
        }
        break;
    case 0x3C:
        g_gpu.int_line = (uint8_t)(merged & 0xFFU);
        break;
    case 0x48:
        __atomic_store_n(&g_gpu.msi_ctrl, (uint16_t)(((merged >> 16) & 0x0071U) | 0x0080U),
                         __ATOMIC_RELEASE);
        break;
    case 0x4C:
        g_gpu.msi_addr_lo = merged & ~3U;
        break;
    case 0x50:
        g_gpu.msi_addr_hi = merged;
        break;
    case 0x54:
        g_gpu.msi_data = (uint16_t)(merged & 0xFFFFU);
        break;
    default:
        break;
    }
}

static virtio_pci_dev_t *virtio_find_pci(uint32_t dev) {
    if (g_virtio_blk.active && dev == g_virtio_blk.pci_dev) return &g_virtio_blk;
    if (g_virtio_fs.active  && dev == g_virtio_fs.pci_dev)  return &g_virtio_fs;
    if (g_virtio_con.active && dev == g_virtio_con.pci_dev) return &g_virtio_con;
    return NULL;
}

static uint64_t ecam_read(uint64_t off, uint32_t size) {
    uint32_t bus = (uint32_t)((off >> 20) & 0xFFU);
    uint32_t dev = (uint32_t)((off >> 15) & 0x1FU);
    uint32_t fn  = (uint32_t)((off >> 12) & 0x7U);
    uint32_t reg = (uint32_t)(off & 0xFFFU);

    if (bus == 0 && fn == 0) {
        virtio_pci_dev_t *vdev = virtio_find_pci(dev);
        if (vdev) return virtio_pci_ecam_read(vdev, reg, size);
    }

    if (!g_gpu.active || bus != 0 || dev != 1 || fn != 0)
        return (size == 1) ? 0xFFULL : ((size == 2) ? 0xFFFFULL : 0xFFFFFFFFULL);

    pthread_mutex_lock(&g_cfg_lock);
    uint32_t v32 = vgpu_cfg_read32_locked(reg & ~3U);
    pthread_mutex_unlock(&g_cfg_lock);

    uint32_t shift = (reg & 3U) * 8U;
    uint32_t v = v32 >> shift;
    if (size == 1) return v & 0xFFU;
    if (size == 2) return v & 0xFFFFU;
    return v;
}

static void ecam_write(uint64_t off, uint32_t size, uint64_t val) {
    uint32_t bus = (uint32_t)((off >> 20) & 0xFFU);
    uint32_t dev = (uint32_t)((off >> 15) & 0x1FU);
    uint32_t fn  = (uint32_t)((off >> 12) & 0x7U);
    uint32_t reg = (uint32_t)(off & 0xFFFU);

    if (bus == 0 && fn == 0) {
        virtio_pci_dev_t *vdev = virtio_find_pci(dev);
        if (vdev) {
            virtio_pci_ecam_write(vdev, reg, size, val);
            return;
        }
    }

    if (!g_gpu.active || bus != 0 || dev != 1 || fn != 0)
        return;

    uint32_t shift = (reg & 3U) * 8U;
    uint32_t mask = (size == 1) ? (0xFFU << shift)
                  : ((size == 2) ? (0xFFFFU << shift) : 0xFFFFFFFFU);
    pthread_mutex_lock(&g_cfg_lock);
    vgpu_cfg_write32_locked(reg & ~3U, ((uint32_t)val) << shift, mask);
    pthread_mutex_unlock(&g_cfg_lock);
}

/* Device-GRE safe BAR0/BAR1/BAR2 access: naturally aligned fast path +
 * unaligned byte-peel fallback so Apple Silicon Device-GRE never SIGBUSes! */
static bool vgpu_mmio_access(uint64_t ipa, uint32_t size, bool is_write, uint64_t *val) {
    if (!g_gpu.active) return false;
    volatile uint8_t *base = NULL;
    uint64_t off = 0;

    if (g_gpu.bar0_host && ipa >= g_gpu.bar0_gpa && ipa + size <= g_gpu.bar0_gpa + g_gpu.bar0_size) {
        base = g_gpu.bar0_host;
        off  = ipa - g_gpu.bar0_gpa;
        __atomic_fetch_add(&g_gpu.mmio_bar0_ops, 1ULL, __ATOMIC_RELAXED);
    } else if (g_gpu.bar1_host && ipa >= g_gpu.bar1_gpa && ipa + size <= g_gpu.bar1_gpa + g_gpu.bar1_size) {
        base = g_gpu.bar1_host;
        off  = ipa - g_gpu.bar1_gpa;
        __atomic_fetch_add(&g_gpu.mmio_bar1_ops, 1ULL, __ATOMIC_RELAXED);
    } else if (g_gpu.bar2_host && ipa >= g_gpu.bar2_gpa && ipa + size <= g_gpu.bar2_gpa + g_gpu.bar2_size) {
        base = g_gpu.bar2_host;
        off  = ipa - g_gpu.bar2_gpa;
        __atomic_fetch_add(&g_gpu.mmio_bar2_ops, 1ULL, __ATOMIC_RELAXED);
    } else {
        return false;
    }

    bool aligned = ((off & (size - 1U)) == 0);
    if (is_write) {
        if (aligned) {
            switch (size) {
            case 1: *(volatile uint8_t  *)(base + off) = (uint8_t)*val; break;
            case 2: *(volatile uint16_t *)(base + off) = (uint16_t)*val; break;
            case 4: *(volatile uint32_t *)(base + off) = (uint32_t)*val; break;
            case 8: *(volatile uint64_t *)(base + off) = *val; break;
            default: break;
            }
        } else {
            uint64_t v = *val;
            for (uint32_t i = 0; i < size; i++) {
                *(volatile uint8_t *)(base + off + i) = (uint8_t)(v >> (i * 8U));
            }
        }
    } else {
        if (aligned) {
            switch (size) {
            case 1: *val = *(volatile uint8_t  *)(base + off); break;
            case 2: *val = *(volatile uint16_t *)(base + off); break;
            case 4: *val = *(volatile uint32_t *)(base + off); break;
            case 8: *val = *(volatile uint64_t *)(base + off); break;
            default: *val = 0; break;
            }
        } else {
            uint64_t v = 0;
            for (uint32_t i = 0; i < size; i++) {
                v |= ((uint64_t)(*(volatile uint8_t *)(base + off + i))) << (i * 8U);
            }
            *val = v;
        }
    }
    return true;
}

/* =========================================================================
 * Guest VA -> GPA page table walk & ISV=0 MMIO instruction emulator
 * (handles GPR ldr/str/ldur/stur/stp/ldp, SIMD/NEON q/d/s ldr/str/stp/ldp,
 *  and ARM64 DC ZVA)
 * ========================================================================= */
static bool guest_va_to_gpa(hv_vcpu_t vcpu, uint64_t va, uint64_t *out_gpa) {
    uint64_t sctlr = 0, tcr = 0;
    hv_vcpu_get_sys_reg(vcpu, HV_SYS_REG_SCTLR_EL1, &sctlr);
    if ((sctlr & 1ULL) == 0) {
        *out_gpa = va;
        return true;
    }
    hv_vcpu_get_sys_reg(vcpu, HV_SYS_REG_TCR_EL1, &tcr);
    bool is_ttbr1 = (va >> 55) & 1ULL;
    uint64_t ttbr = 0;
    hv_vcpu_get_sys_reg(vcpu, is_ttbr1 ? HV_SYS_REG_TTBR1_EL1 : HV_SYS_REG_TTBR0_EL1, &ttbr);
    uint32_t tg = is_ttbr1 ? (uint32_t)((tcr >> 30) & 3U) : (uint32_t)((tcr >> 14) & 3U);
    uint32_t tsz = is_ttbr1 ? (uint32_t)((tcr >> 16) & 0x3FU) : (uint32_t)(tcr & 0x3FU);

    uint32_t page_shift = 12;
    if ((is_ttbr1 && tg == 1) || (!is_ttbr1 && tg == 2)) page_shift = 14;
    else if ((is_ttbr1 && tg == 3) || (!is_ttbr1 && tg == 1)) page_shift = 16;
    uint32_t bits_per_lvl = page_shift - 3;
    uint32_t va_bits = 64 - tsz;
    int start_lvl = 4 - (int)((va_bits - page_shift + bits_per_lvl - 1) / bits_per_lvl);
    if (start_lvl < 0) start_lvl = 0;

    uint64_t table_pa = ttbr & 0x0000FFFFFFFFF000ULL;
    for (int lvl = start_lvl; lvl <= 3; lvl++) {
        uint32_t shift = page_shift + (3 - lvl) * bits_per_lvl;
        uint64_t idx = (va >> shift) & ((1ULL << bits_per_lvl) - 1ULL);
        uint64_t desc_pa = table_pa + idx * 8ULL;
        uint64_t *desc_ptr = (uint64_t *)nv_vm_gpa_to_host(desc_pa, 8ULL);
        if (!desc_ptr) return false;
        uint64_t desc = *desc_ptr;
        if ((desc & 1ULL) == 0) return false;
        bool is_table = (desc & 2ULL) != 0;
        if (lvl == 3 || !is_table) {
            uint64_t blk_mask = (1ULL << shift) - 1ULL;
            uint64_t out_pa = (desc & 0x0000FFFFFFFFF000ULL) & ~blk_mask;
            *out_gpa = out_pa | (va & blk_mask);
            return true;
        }
        table_pa = desc & 0x0000FFFFFFFFF000ULL;
    }
    return false;
}

static hv_reg_t reg_from_srt(uint32_t srt) { return (hv_reg_t)(HV_REG_X0 + srt); }
static uint64_t read_gpr(hv_vcpu_t vcpu, uint32_t r) {
    if (r == 31) return 0;
    uint64_t v = 0;
    hv_vcpu_get_reg(vcpu, reg_from_srt(r), &v);
    return v;
}
static void write_gpr(hv_vcpu_t vcpu, uint32_t r, uint64_t v) {
    if (r == 31) return;
    hv_vcpu_set_reg(vcpu, reg_from_srt(r), v);
}

static bool dispatch_mmio(uint64_t ipa, uint32_t size, bool is_write, uint64_t *val) {
    if (ipa >= UART0_BASE && ipa < UART0_BASE + UART0_SIZE) {
        uint64_t off = ipa - UART0_BASE;
        if (is_write) uart_write(off, *val);
        else          *val = uart_read(off);
        return true;
    }
    if (ipa >= RTC0_BASE && ipa < RTC0_BASE + RTC0_SIZE) {
        uint64_t off = ipa - RTC0_BASE;
        if (is_write) pl031_write(off, *val);
        else          *val = pl031_read(off);
        return true;
    }
    if (ipa >= NVGPU_PV_BASE && ipa < NVGPU_PV_BASE + NVGPU_PV_SIZE) {
        uint64_t off = ipa - NVGPU_PV_BASE;
        if (is_write && off == 0x04) {
            g_guest_exit_code = (int)(*val & 0xFF);
            g_vm_stop = 1;
            kick_all_vcpus();
        } else if (is_write && off == 0x10) {
            nv_daemon_on_guest_kick((uint32_t)*val);
        } else if (!is_write && off == 0x14) {
            nv_daemon_on_irq_ack();
            *val = 0ULL;
        } else if (!is_write) {
            *val = (off == 0x00) ? 0x4E564750ULL : 0ULL;
        }
        return true;
    }
    if (ipa >= PCIE_ECAM_BASE && ipa < PCIE_ECAM_BASE + PCIE_ECAM_SIZE) {
        uint64_t off = ipa - PCIE_ECAM_BASE;
        if (is_write) ecam_write(off, size, *val);
        else          *val = ecam_read(off, size);
        return true;
    }
    if (g_virtio_blk.active && virtio_pci_mmio_access(&g_virtio_blk, ipa, size, is_write, val)) {
        return true;
    }
    if (g_virtio_fs.active && virtio_pci_mmio_access(&g_virtio_fs, ipa, size, is_write, val)) {
        return true;
    }
    if (g_virtio_con.active && virtio_pci_mmio_access(&g_virtio_con, ipa, size, is_write, val)) {
        return true;
    }
    if (vgpu_mmio_access(ipa, size, is_write, val)) {
        return true;
    }
    if (!is_write) *val = 0;
    return true;
}

static void dispatch_mmio_vec(uint64_t ipa, uint32_t bytes, bool is_write, uint8_t *buf) {
    uint32_t off = 0;
    while (off < bytes) {
        uint32_t step = (bytes - off >= 8) ? 8U : ((bytes - off >= 4) ? 4U : 1U);
        uint64_t v = 0;
        if (is_write) {
            memcpy(&v, buf + off, step);
            dispatch_mmio(ipa + off, step, true, &v);
        } else {
            dispatch_mmio(ipa + off, step, false, &v);
            memcpy(buf + off, &v, step);
        }
        off += step;
    }
}

static bool emulate_isv0_mmio(hv_vcpu_t vcpu, uint64_t ipa) {
    __atomic_fetch_add(&g_gpu.isv0_ops, 1ULL, __ATOMIC_RELAXED);
    uint64_t pc = 0;
    hv_vcpu_get_reg(vcpu, HV_REG_PC, &pc);
    uint64_t pc_gpa = 0;
    uint32_t *insn_ptr = NULL;
    if (!guest_va_to_gpa(vcpu, pc, &pc_gpa) ||
        !(insn_ptr = (uint32_t *)nv_vm_gpa_to_host(pc_gpa, 4))) {
        return false;
    }
    uint32_t insn = *insn_ptr;

    /* 0. DC ZVA, Xt (0xD50B7420..0xD50B743F): zero 64-byte cache line */
    if ((insn & 0xFFFFFFE0U) == 0xD50B7420U) {
        uint64_t base_ipa = ipa & ~63ULL;
        uint64_t zero = 0;
        for (uint64_t o = 0; o < 64; o += 8) {
            dispatch_mmio(base_ipa + o, 8, true, &zero);
        }
        return true;
    }

    /* 1. Single-register GPR LDR/STR (unscaled, post/pre-index, register-offset, unsigned-offset) */
    if ((insn & 0x3E000000U) == 0x38000000U) {
        uint32_t sz_code = (insn >> 30) & 3U;
        uint32_t size = 1U << sz_code;
        uint32_t opc = (insn >> 22) & 3U;
        bool is_write = (opc == 0);
        uint32_t rn = (insn >> 5) & 31U;
        uint32_t rt = insn & 31U;
        uint64_t v = is_write ? read_gpr(vcpu, rt) : 0;
        dispatch_mmio(ipa, size, is_write, &v);
        if (!is_write) {
            if (opc == 2 || opc == 3) { /* sign-extending LDRS* */
                uint32_t bits = size * 8U;
                int64_t sv = (int64_t)(v << (64U - bits)) >> (64U - bits);
                v = (opc == 3) ? (uint32_t)sv : (uint64_t)sv;
            }
            write_gpr(vcpu, rt, v);
        }
        /* Pre/post-index writeback: bit[24]=0, bit[21]=0, bits[11:10]=01 or 11 */
        if (((insn >> 24) & 1U) == 0 && ((insn >> 21) & 1U) == 0 && (((insn >> 10) & 1U) == 1)) {
            int32_t imm9 = (int32_t)((insn >> 12) & 0x1FFU);
            if (imm9 & 0x100) imm9 |= ~0x1FF;
            if (rn != 31) write_gpr(vcpu, rn, read_gpr(vcpu, rn) + (int64_t)imm9);
        }
        return true;
    }

    /* 2. GPR STP / LDP / STNP / LDNP */
    if ((insn & 0x3E000000U) == 0x28000000U) {
        bool is_64 = (insn >> 31) & 1U;
        uint32_t size = is_64 ? 8U : 4U;
        bool is_load = (insn >> 22) & 1U;
        uint32_t mode = (insn >> 23) & 3U; /* 0=non-temp, 1=post, 2=signed-off, 3=pre */
        int32_t imm7 = (int32_t)((insn >> 15) & 0x7FU);
        if (imm7 & 0x40) imm7 |= ~0x7F;
        int64_t off = (int64_t)imm7 * (int64_t)size;
        uint32_t rt2 = (insn >> 10) & 31U;
        uint32_t rn  = (insn >> 5)  & 31U;
        uint32_t rt  = insn & 31U;
        uint64_t v1 = is_load ? 0 : read_gpr(vcpu, rt);
        uint64_t v2 = is_load ? 0 : read_gpr(vcpu, rt2);
        dispatch_mmio(ipa, size, !is_load, &v1);
        dispatch_mmio(ipa + size, size, !is_load, &v2);
        if (is_load) {
            write_gpr(vcpu, rt, v1);
            write_gpr(vcpu, rt2, v2);
        }
        if ((mode == 1 || mode == 3) && rn != 31) {
            write_gpr(vcpu, rn, read_gpr(vcpu, rn) + off);
        }
        return true;
    }

    /* 3. SIMD/FP single LDR/STR (Q/D/S/H/B: bits [29:25]=11110) */
    if ((insn & 0x3E000000U) == 0x3C000000U) {
        uint32_t sz_code = (insn >> 30) & 3U;
        uint32_t opc = (insn >> 22) & 3U;
        uint32_t bytes = (sz_code == 0 && (opc & 2U)) ? 16U : (1U << sz_code);
        bool is_load = (opc & 1U) != 0;
        uint32_t rn = (insn >> 5) & 31U;
        uint32_t rt = insn & 31U;
        hv_simd_fp_uchar16_t q = {0};
        uint8_t buf[16] = {0};
        if (!is_load) {
            hv_vcpu_get_simd_fp_reg(vcpu, (hv_simd_fp_reg_t)(HV_SIMD_FP_REG_Q0 + rt), &q);
            memcpy(buf, &q, 16);
        }
        dispatch_mmio_vec(ipa, bytes, !is_load, buf);
        if (is_load) {
            memset(&q, 0, sizeof(q));
            memcpy(&q, buf, bytes);
            hv_vcpu_set_simd_fp_reg(vcpu, (hv_simd_fp_reg_t)(HV_SIMD_FP_REG_Q0 + rt), q);
        }
        if (((insn >> 24) & 1U) == 0 && ((insn >> 21) & 1U) == 0 && (((insn >> 10) & 1U) == 1)) {
            int32_t imm9 = (int32_t)((insn >> 12) & 0x1FFU);
            if (imm9 & 0x100) imm9 |= ~0x1FF;
            if (rn != 31) write_gpr(vcpu, rn, read_gpr(vcpu, rn) + (int64_t)imm9);
        }
        return true;
    }

    /* 4. SIMD/FP STP / LDP / STNP / LDNP (Q/D/S: bits [29:26]=1011) */
    if ((insn & 0x3E000000U) == 0x2C000000U) {
        uint32_t opc = (insn >> 30) & 3U;
        uint32_t bytes = (opc == 0) ? 4U : ((opc == 1) ? 8U : 16U);
        bool is_load = (insn >> 22) & 1U;
        uint32_t mode = (insn >> 23) & 3U;
        int32_t imm7 = (int32_t)((insn >> 15) & 0x7FU);
        if (imm7 & 0x40) imm7 |= ~0x7F;
        int64_t off = (int64_t)imm7 * (int64_t)bytes;
        uint32_t rt2 = (insn >> 10) & 31U;
        uint32_t rn  = (insn >> 5)  & 31U;
        uint32_t rt  = insn & 31U;
        hv_simd_fp_uchar16_t q1 = {0}, q2 = {0};
        uint8_t b1[16] = {0}, b2[16] = {0};
        if (!is_load) {
            hv_vcpu_get_simd_fp_reg(vcpu, (hv_simd_fp_reg_t)(HV_SIMD_FP_REG_Q0 + rt), &q1);
            hv_vcpu_get_simd_fp_reg(vcpu, (hv_simd_fp_reg_t)(HV_SIMD_FP_REG_Q0 + rt2), &q2);
            memcpy(b1, &q1, 16);
            memcpy(b2, &q2, 16);
        }
        dispatch_mmio_vec(ipa, bytes, !is_load, b1);
        dispatch_mmio_vec(ipa + bytes, bytes, !is_load, b2);
        if (is_load) {
            memset(&q1, 0, sizeof(q1));
            memset(&q2, 0, sizeof(q2));
            memcpy(&q1, b1, bytes);
            memcpy(&q2, b2, bytes);
            hv_vcpu_set_simd_fp_reg(vcpu, (hv_simd_fp_reg_t)(HV_SIMD_FP_REG_Q0 + rt), q1);
            hv_vcpu_set_simd_fp_reg(vcpu, (hv_simd_fp_reg_t)(HV_SIMD_FP_REG_Q0 + rt2), q2);
        }
        if ((mode == 1 || mode == 3) && rn != 31) {
            write_gpr(vcpu, rn, read_gpr(vcpu, rn) + off);
        }
        return true;
    }

    fprintf(stderr, "[nv-vm] Unhandled ISV=0 insn=0x%08x at PC=0x%llx IPA=0x%llx\n",
            insn, (unsigned long long)pc, (unsigned long long)ipa);
    return false;
}

/* =========================================================================
 * Multi-vCPU SMP & PSCI Loop
 * ========================================================================= */
static void advance_pc(hv_vcpu_t vcpu) {
    uint64_t pc = 0;
    hv_vcpu_get_reg(vcpu, HV_REG_PC, &pc);
    hv_vcpu_set_reg(vcpu, HV_REG_PC, pc + 4);
}

static void *secondary_vcpu_thread(void *arg);

static bool handle_hvc_psci(vcpu_slot_t *slot, hv_vcpu_t vcpu) {
    uint64_t fn = read_gpr(vcpu, 0);
    uint64_t a1 = read_gpr(vcpu, 1);
    uint64_t a2 = read_gpr(vcpu, 2);
    uint64_t a3 = read_gpr(vcpu, 3);
    uint64_t ret = (uint64_t)(int64_t)-1; /* PSCI_RET_NOT_SUPPORTED */

    switch ((uint32_t)fn) {
    case SMCCC_VERSION:          ret = 0x00010001ULL; break;
    case PSCI_VERSION:           ret = 0x00010000ULL; break;
    case PSCI_MIGRATE_INFO_TYPE: ret = 2ULL; break;
    case PSCI_FEATURES:
        if ((uint32_t)a1 == PSCI_VERSION || (uint32_t)a1 == PSCI_SYSTEM_OFF ||
            (uint32_t)a1 == PSCI_SYSTEM_RESET || (uint32_t)a1 == PSCI_CPU_ON_64 ||
            (uint32_t)a1 == PSCI_CPU_OFF || (uint32_t)a1 == PSCI_AFFINITY_INFO_64)
            ret = 0ULL;
        break;
    case PSCI_CPU_ON_64: {
        uint32_t target = (uint32_t)(a1 & 0xFFU);
        if (target >= g_num_cpus || target >= MAX_VCPUS) {
            ret = (uint64_t)(int64_t)-2; /* INVALID_PARAMETERS */
            break;
        }
        pthread_mutex_lock(&g_vcpu_lock);
        if (g_vcpus[target].started) {
            pthread_mutex_unlock(&g_vcpu_lock);
            ret = (uint64_t)(int64_t)-4; /* ALREADY_ON */
            break;
        }
        g_vcpus[target].cpu_id     = target;
        g_vcpus[target].entry_pc   = a2;
        g_vcpus[target].context_id = a3;
        g_vcpus[target].started    = true;
        g_vcpus[target].running    = true;
        int trc = pthread_create(&g_vcpus[target].thread, NULL,
                                 secondary_vcpu_thread, &g_vcpus[target]);
        if (trc != 0) {
            g_vcpus[target].started = false;
            g_vcpus[target].running = false;
            ret = (uint64_t)(int64_t)-6; /* INTERNAL_FAILURE */
        } else {
            ret = 0ULL;
        }
        pthread_mutex_unlock(&g_vcpu_lock);
        break;
    }
    case PSCI_CPU_OFF:
        pthread_mutex_lock(&g_vcpu_lock);
        slot->running = false;
        pthread_mutex_unlock(&g_vcpu_lock);
        return false; /* exit this vCPU loop */
    case PSCI_AFFINITY_INFO_64: {
        uint32_t target = (uint32_t)(a1 & 0xFFU);
        pthread_mutex_lock(&g_vcpu_lock);
        bool on = (target < MAX_VCPUS) && g_vcpus[target].running;
        pthread_mutex_unlock(&g_vcpu_lock);
        ret = on ? 0ULL : 1ULL;
        break;
    }
    case PSCI_SYSTEM_OFF:
    case PSCI_SYSTEM_RESET:
        fflush(stdout);
        fprintf(stderr, "\n[nv-vm] Guest requested PSCI %s (exit_code=%d)\n",
                ((uint32_t)fn == PSCI_SYSTEM_OFF) ? "SYSTEM_OFF" : "SYSTEM_RESET",
                g_guest_exit_code);
        g_vm_stop = 1;
        kick_all_vcpus();
        ret = 0;
        break;
    default:
        break;
    }
    write_gpr(vcpu, 0, ret);
    return true;
}

static void run_vcpu_loop(vcpu_slot_t *slot, hv_vcpu_t vcpu, hv_vcpu_exit_t *vexit) {
    while (!g_vm_stop) {
        hv_return_t rc = hv_vcpu_run(vcpu);
        if (rc != HV_SUCCESS) {
            if (!g_vm_stop) {
                fprintf(stderr, "[nv-vm] vcpu%u hv_vcpu_run error: 0x%x\n",
                        slot->cpu_id, (unsigned)rc);
                g_guest_exit_code = 1;
                g_vm_stop = 1;
                kick_all_vcpus();
            }
            break;
        }
        switch (vexit->reason) {
        case HV_EXIT_REASON_CANCELED:
            break;
        case HV_EXIT_REASON_VTIMER_ACTIVATED:
            hv_vcpu_set_vtimer_mask(vcpu, false);
            break;
        case HV_EXIT_REASON_EXCEPTION: {
            uint64_t syn = vexit->exception.syndrome;
            uint32_t ec  = (uint32_t)((syn >> 26) & 0x3FU);
            if (ec == 0x24) {
                uint64_t ipa = vexit->exception.physical_address;
                bool isv = ((syn >> 24) & 1U) != 0;
                if (!isv) {
                    if (!emulate_isv0_mmio(vcpu, ipa)) {
                        g_guest_exit_code = 1;
                        g_vm_stop = 1;
                        kick_all_vcpus();
                        break;
                    }
                    advance_pc(vcpu);
                    break;
                }
                bool wnr = ((syn >> 6) & 1U) != 0;
                uint32_t srt = (uint32_t)((syn >> 16) & 0x1FU);
                uint32_t sas = (uint32_t)((syn >> 22) & 0x3U);
                uint32_t size = 1U << sas;
                uint64_t v = wnr ? read_gpr(vcpu, srt) : 0;
                dispatch_mmio(ipa, size, wnr, &v);
                if (!wnr) {
                    if (size == 1) v &= 0xFFULL;
                    else if (size == 2) v &= 0xFFFFULL;
                    else if (size == 4) v &= 0xFFFFFFFFULL;
                    write_gpr(vcpu, srt, v);
                }
                advance_pc(vcpu);
            } else if (ec == 0x16 || ec == 0x17) {
                if (!handle_hvc_psci(slot, vcpu)) return;
            } else if (ec == 0x01) {
                advance_pc(vcpu);
                usleep(50);
            } else if (ec == 0x18) {
                bool is_read = (syn & 1U) != 0;
                uint32_t rt = (uint32_t)((syn >> 5) & 0x1FU);
                if (is_read) write_gpr(vcpu, rt, 0);
                advance_pc(vcpu);
            } else {
                uint64_t pc = 0;
                hv_vcpu_get_reg(vcpu, HV_REG_PC, &pc);
                fprintf(stderr, "[nv-vm] vcpu%u Unhandled EC=0x%x syn=0x%llx PC=0x%llx IPA=0x%llx\n",
                        slot->cpu_id, ec, (unsigned long long)syn, (unsigned long long)pc,
                        (unsigned long long)vexit->exception.physical_address);
                g_guest_exit_code = 1;
                g_vm_stop = 1;
                kick_all_vcpus();
            }
            break;
        }
        default:
            g_guest_exit_code = 1;
            g_vm_stop = 1;
            kick_all_vcpus();
            break;
        }
    }
}

static void *secondary_vcpu_thread(void *arg) {
    vcpu_slot_t *slot = (vcpu_slot_t *)arg;
    /* Asymmetric vCPU QoS: keep latency-sensitive vCPUs responsive while preventing
     * bulk compute threads (vCPU 4+) from starving macOS UI/WindowServer. */
    qos_class_t qos = g_compute_mode
                          ? ((slot->cpu_id < 4U) ? QOS_CLASS_USER_INITIATED : QOS_CLASS_DEFAULT)
                          : ((slot->cpu_id < 4U) ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_USER_INITIATED);
    pthread_set_qos_class_self_np(qos, 0);
    hv_vcpu_t vcpu = 0;
    hv_vcpu_exit_t *vexit = NULL;
    if (hv_vcpu_create(&vcpu, &vexit, NULL) != HV_SUCCESS) {
        fprintf(stderr, "[nv-vm] hv_vcpu_create(cpu%u) failed\n", slot->cpu_id);
        return NULL;
    }
    pthread_mutex_lock(&g_vcpu_lock);
    slot->vcpu = vcpu;
    slot->has_vcpu = true;
    pthread_mutex_unlock(&g_vcpu_lock);

    hv_vcpu_set_sys_reg(vcpu, HV_SYS_REG_MPIDR_EL1, 0x80000000ULL | slot->cpu_id);
    hv_vcpu_set_sys_reg(vcpu, HV_SYS_REG_SCTLR_EL1, 0x00C50838ULL);
    hv_vcpu_set_reg(vcpu, HV_REG_CPSR, 0x3C5ULL);
    hv_vcpu_set_reg(vcpu, HV_REG_PC, slot->entry_pc);
    hv_vcpu_set_reg(vcpu, HV_REG_X0, slot->context_id);

    run_vcpu_loop(slot, vcpu, vexit);

    pthread_mutex_lock(&g_vcpu_lock);
    slot->has_vcpu = false;
    slot->running = false;
    pthread_mutex_unlock(&g_vcpu_lock);
    hv_vcpu_destroy(vcpu);
    return NULL;
}

static bool load_file_to_ram(const char *path, uint8_t *ram, uint64_t gpa, size_t *out_sz) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[nv-vm] open('%s') failed: %s\n", path, strerror(errno));
        return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return false; }
    size_t sz = (size_t)st.st_size;
    uint64_t off = gpa - RAM_BASE;
    if (off + sz > g_ram_size) { close(fd); return false; }
    size_t done = 0;
    while (done < sz) {
        ssize_t n = read(fd, ram + off + done, sz - done);
        if (n <= 0) { close(fd); return false; }
        done += (size_t)n;
    }
    close(fd);
    if (out_sz) *out_sz = sz;
    return true;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <kernel_Image> <dtb> <initrd.cpio> [--gpu] [--daemon SOCK] [--compute] [--ram-mb MB] [--disk IMG] [--share TAG=DIR] [--compute-sock SOCK] [--port H[:G]] [--cpus N]\n", argv[0]);
        return 2;
    }
    const char *kernel_path = argv[1];
    const char *dtb_path    = argv[2];
    const char *initrd_path = argv[3];
    bool with_gpu = false;
    const char *daemon_sock = NULL;
    const char *disk_path = NULL;
    const char *share_arg = NULL;
    const char *compute_sock = NULL;
    uint64_t req_total_ram_mb = 0;
    nv_port_fwd_t port_fwds[16];
    int num_port_fwds = 0;

    const char *env_cpus = getenv("NV_VM_CPUS");
    if (env_cpus && env_cpus[0]) {
        int n = atoi(env_cpus);
        if (n >= 1 && n <= MAX_VCPUS) g_num_cpus = (uint32_t)n;
    }
    const char *env_vm_ram = getenv("NVGPU_VM_RAM_MB");
    if (env_vm_ram && env_vm_ram[0]) {
        req_total_ram_mb = strtoull(env_vm_ram, NULL, 0);
    }

    for (int i = 4; i < argc; i++) {
        if (strcmp(argv[i], "--gpu") == 0) {
            with_gpu = true;
        } else if (strcmp(argv[i], "--daemon") == 0 && i + 1 < argc) {
            daemon_sock = argv[++i];
            with_gpu = true;
            g_daemon_mode = true;
        } else if (strcmp(argv[i], "--compute") == 0) {
            g_compute_mode = true;
            with_gpu = true;
            g_daemon_mode = true;
        } else if (strcmp(argv[i], "--ram-mb") == 0 && i + 1 < argc) {
            req_total_ram_mb = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--disk") == 0 && i + 1 < argc) {
            disk_path = argv[++i];
        } else if (strcmp(argv[i], "--share") == 0 && i + 1 < argc) {
            share_arg = argv[++i];
        } else if (strcmp(argv[i], "--compute-sock") == 0 && i + 1 < argc) {
            compute_sock = argv[++i];
        } else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            const char *ps = argv[++i];
            if (num_port_fwds < 16) {
                unsigned hp = 0, gp = 0;
                if (sscanf(ps, "%u:%u", &hp, &gp) == 2 && hp > 0 && gp > 0) {
                    port_fwds[num_port_fwds].host_port = (uint16_t)hp;
                    port_fwds[num_port_fwds].guest_port = (uint16_t)gp;
                    num_port_fwds++;
                } else if (sscanf(ps, "%u", &hp) == 1 && hp > 0) {
                    port_fwds[num_port_fwds].host_port = (uint16_t)hp;
                    port_fwds[num_port_fwds].guest_port = (uint16_t)hp;
                    num_port_fwds++;
                }
            }
        } else if (strcmp(argv[i], "--cpus") == 0 && i + 1 < argc) {
            int n = atoi(argv[++i]);
            if (n >= 1 && n <= MAX_VCPUS) g_num_cpus = (uint32_t)n;
        }
    }

    /* Compute mode smart defaults (explicit flags always win) */
    char default_disk_path[512] = {0};
    char default_share_arg[512] = {0};
    if (g_compute_mode) {
        if (!daemon_sock) daemon_sock = "/tmp/nvgpu_vkd.sock";
        if (!compute_sock) compute_sock = NVC_DEFAULT_SOCK;
        const char *home = getenv("HOME");
        if (!share_arg && home && home[0]) {
            snprintf(default_share_arg, sizeof(default_share_arg), "hosthome=%s", home);
            share_arg = default_share_arg;
        }
        if (!disk_path && home && home[0]) {
            snprintf(default_disk_path, sizeof(default_disk_path),
                     "%s/Library/Application Support/NVGPU/compute-rootfs.ext4", home);
            struct stat dsb;
            if (stat(default_disk_path, &dsb) == 0 && S_ISREG(dsb.st_mode)) {
                disk_path = default_disk_path;
            }
        }
        if (num_port_fwds == 0) {
            static const uint16_t k_def_ports[] = { 8188, 8888, 8000, 6006 };
            for (size_t i = 0; i < sizeof(k_def_ports) / sizeof(k_def_ports[0]); i++) {
                port_fwds[num_port_fwds].host_port = k_def_ports[i];
                port_fwds[num_port_fwds].guest_port = k_def_ports[i];
                num_port_fwds++;
            }
        }
    }

    /* Size ZONE_NORMAL high RAM (demand-paged, non-DART) safely against host hw.memsize */
    uint64_t host_mem_bytes = 0;
    size_t hm_sz = sizeof(host_mem_bytes);
    if (sysctlbyname("hw.memsize", &host_mem_bytes, &hm_sz, NULL, 0) != 0) {
        host_mem_bytes = 16ULL << 30;
    }
    uint64_t host_mem_mb = host_mem_bytes >> 20;
    uint64_t safe_cap_mb = (host_mem_mb * 40ULL) / 100ULL;
    if (safe_cap_mb < 4096ULL) safe_cap_mb = 4096ULL;
    if (req_total_ram_mb > 0) {
        uint64_t hi_mb = (req_total_ram_mb > 2048ULL) ? (req_total_ram_mb - 2048ULL) : 2048ULL;
        if (hi_mb > (host_mem_mb * 60ULL) / 100ULL) hi_mb = (host_mem_mb * 60ULL) / 100ULL;
        g_high_ram_size = (hi_mb & ~63ULL) << 20;
    } else if (g_compute_mode) {
        uint64_t target_total_mb = (safe_cap_mb < 16384ULL) ? safe_cap_mb : 16384ULL;
        uint64_t hi_mb = (target_total_mb > 2048ULL) ? (target_total_mb - 2048ULL) : 4096ULL;
        g_high_ram_size = (hi_mb & ~63ULL) << 20;
    } else {
        g_high_ram_size = 8192ULL << 20;
    }

    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_term_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGHUP, &sa, NULL);

    hv_return_t rc = hv_vm_create(NULL);
    if (rc != HV_SUCCESS) {
        fprintf(stderr, "[nv-vm] hv_vm_create failed: 0x%x\n", (unsigned)rc);
        return 1;
    }

    size_t msi_sz = 0;
    hv_gic_get_msi_region_size(&msi_sz);
    hv_gic_config_t gcfg = hv_gic_config_create();
    rc = hv_gic_config_set_distributor_base(gcfg, GICD_BASE);
    if (rc == HV_SUCCESS) rc = hv_gic_config_set_redistributor_base(gcfg, GICR_BASE);
    if (rc == HV_SUCCESS && msi_sz > 0) {
        hv_gic_config_set_msi_region_base(gcfg, GIC_MSI_BASE);
        hv_gic_config_set_msi_interrupt_range(gcfg, 64, 64);
    }
    if (rc == HV_SUCCESS) rc = hv_gic_create(gcfg);
    os_release(gcfg);
    if (rc != HV_SUCCESS) {
        fprintf(stderr, "[nv-vm] hv_gic_create failed: 0x%x\n", (unsigned)rc);
        hv_vm_destroy();
        return 1;
    }

    if (with_gpu) {
        if (vgpu_open_and_pin_ram(&g_ram, &g_ram_size) != 0) {
            hv_vm_destroy();
            return 1;
        }
    } else {
        g_ram_size = (1536ULL << 20);
        g_ram = (uint8_t *)mmap(NULL, g_ram_size, PROT_READ | PROT_WRITE,
                                MAP_PRIVATE | MAP_ANON, -1, 0);
        if (g_ram == MAP_FAILED) {
            hv_vm_destroy();
            return 1;
        }
    }

    rc = hv_vm_map(g_ram, RAM_BASE, g_ram_size, HV_MEMORY_READ | HV_MEMORY_WRITE | HV_MEMORY_EXEC);
    if (rc != HV_SUCCESS) {
        fprintf(stderr, "[nv-vm] hv_vm_map failed: 0x%x\n", (unsigned)rc);
        vgpu_shutdown();
        munmap(g_ram, g_ram_size);
        if (g_ram_fd >= 0) close(g_ram_fd);
        hv_vm_destroy();
        return 1;
    }

    if (with_gpu && g_high_ram_size > 0) {
        g_high_ram = (uint8_t *)mmap(NULL, g_high_ram_size, PROT_READ | PROT_WRITE,
                                     MAP_PRIVATE | MAP_ANON, -1, 0);
        if (g_high_ram != MAP_FAILED) {
            hv_return_t hrc = hv_vm_map(g_high_ram, HIGH_RAM_BASE, g_high_ram_size,
                                        HV_MEMORY_READ | HV_MEMORY_WRITE | HV_MEMORY_EXEC);
            if (hrc == HV_SUCCESS) {
                fprintf(stderr, "[nv-vm] Mapped %llu MiB ZONE_NORMAL CPU RAM @ 0x%llx (demand-paged, non-DART)\n",
                        (unsigned long long)(g_high_ram_size >> 20), (unsigned long long)HIGH_RAM_BASE);
            } else {
                fprintf(stderr, "[nv-vm] WARN: hv_vm_map(high_ram) failed: 0x%x\n", (unsigned)hrc);
                munmap(g_high_ram, g_high_ram_size);
                g_high_ram = NULL;
                g_high_ram_size = 0;
            }
        } else {
            g_high_ram = NULL;
            g_high_ram_size = 0;
        }
    }

    /* Optional Virtio-PCI compute peripherals (00:02.0 blk, 00:03.0 fs, 00:04.0 console) */
    char share_guest_path[256] = {0};
    if (disk_path && disk_path[0]) {
        if (virtio_blk_init(&g_virtio_blk, disk_path, 2, VIRTIO_BLK_BAR0, VIRTIO_BLK_SPI) != 0) {
            fprintf(stderr, "[nv-vm] WARN: continuing without virtio-blk '%s'\n", disk_path);
        }
    }
    if (share_arg && share_arg[0]) {
        char tag[36] = "hosthome";
        const char *dir = share_arg;
        const char *eq = strchr(share_arg, '=');
        if (eq) {
            size_t tlen = (size_t)(eq - share_arg);
            if (tlen >= sizeof(tag)) tlen = sizeof(tag) - 1;
            memcpy(tag, share_arg, tlen);
            tag[tlen] = '\0';
            dir = eq + 1;
        }
        if (virtio_fs_init(&g_virtio_fs, tag, dir, 3, VIRTIO_FS_BAR0, VIRTIO_FS_SPI) == 0) {
            char resolved[PATH_MAX];
            if (realpath(dir, resolved)) {
                strncpy(share_guest_path, resolved, sizeof(share_guest_path) - 1);
            } else {
                strncpy(share_guest_path, dir, sizeof(share_guest_path) - 1);
            }
        }
    }
    if (compute_sock && compute_sock[0]) {
        if (virtio_console_init(&g_virtio_con, 4, VIRTIO_CON_BAR0, VIRTIO_CON_SPI,
                                nv_compute_host_on_console_rx, NULL) == 0) {
            if (nv_compute_host_init(&g_virtio_con, compute_sock, share_guest_path,
                                     port_fwds, num_port_fwds) != 0) {
                virtio_console_shutdown(&g_virtio_con);
            }
        }
    }

    if (daemon_sock) {
        if (nv_daemon_init(daemon_sock, g_ram_fd, RAM_BASE, g_ram_size) != 0) {
            fprintf(stderr, "[nv-vm] nv_daemon_init failed\n");
            vgpu_shutdown();
            hv_vm_unmap(RAM_BASE, g_ram_size);
            munmap(g_ram, g_ram_size);
            if (g_ram_fd >= 0) close(g_ram_fd);
            hv_vm_destroy();
            return 1;
        }
    }

    size_t ksz = 0, dsz = 0, isz = 0;
    if (!load_file_to_ram(dtb_path, g_ram, DTB_GPA, &dsz) ||
        !load_file_to_ram(kernel_path, g_ram, KERNEL_GPA, &ksz) ||
        !load_file_to_ram(initrd_path, g_ram, INITRD_GPA, &isz)) {
        vgpu_shutdown();
        hv_vm_unmap(RAM_BASE, g_ram_size);
        munmap(g_ram, g_ram_size);
        hv_vm_destroy();
        return 1;
    }
    fdt_patch_memory_node(g_ram + (DTB_GPA - RAM_BASE), dsz, "memory@80000000", RAM_BASE, g_ram_size);
    if (with_gpu && g_high_ram && g_high_ram_size > 0) {
        fdt_patch_memory_node(g_ram + (DTB_GPA - RAM_BASE), dsz, "memory@500000000",
                              HIGH_RAM_BASE, g_high_ram_size);
    }

    fprintf(stderr, "[nv-vm] Loaded: kernel=%.2f MiB @ 0x%llx, dtb=%zu B @ 0x%llx, initrd=%.2f MiB @ 0x%llx (gpu=%d compute=%d cpus=%u ram=%llu+%llu MiB)\n",
            (double)ksz / (1024.0 * 1024.0), (unsigned long long)KERNEL_GPA,
            dsz, (unsigned long long)DTB_GPA,
            (double)isz / (1024.0 * 1024.0), (unsigned long long)INITRD_GPA,
            (int)with_gpu, (int)g_compute_mode, g_num_cpus,
            (unsigned long long)(g_ram_size >> 20),
            (unsigned long long)(g_high_ram ? (g_high_ram_size >> 20) : 0ULL));

    pthread_t sig_thread;
    pthread_create(&sig_thread, NULL, signal_watchdog_main, NULL);

    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    hv_vcpu_t vcpu0 = 0;
    hv_vcpu_exit_t *vexit0 = NULL;
    rc = hv_vcpu_create(&vcpu0, &vexit0, NULL);
    if (rc != HV_SUCCESS) {
        g_vm_stop = 1;
        pthread_join(sig_thread, NULL);
        vgpu_shutdown();
        hv_vm_unmap(RAM_BASE, g_ram_size);
        munmap(g_ram, g_ram_size);
        hv_vm_destroy();
        return 1;
    }

    g_vcpus[0].cpu_id   = 0;
    g_vcpus[0].started  = true;
    g_vcpus[0].running  = true;
    g_vcpus[0].has_vcpu = true;
    g_vcpus[0].vcpu     = vcpu0;

    hv_vcpu_set_sys_reg(vcpu0, HV_SYS_REG_MPIDR_EL1, 0x80000000ULL);
    hv_vcpu_set_sys_reg(vcpu0, HV_SYS_REG_SCTLR_EL1, 0x00C50838ULL);
    hv_vcpu_set_reg(vcpu0, HV_REG_CPSR, 0x3C5ULL);
    hv_vcpu_set_reg(vcpu0, HV_REG_PC, KERNEL_GPA);
    hv_vcpu_set_reg(vcpu0, HV_REG_X0, DTB_GPA);
    hv_vcpu_set_reg(vcpu0, HV_REG_X1, 0);
    hv_vcpu_set_reg(vcpu0, HV_REG_X2, 0);
    hv_vcpu_set_reg(vcpu0, HV_REG_X3, 0);

    run_vcpu_loop(&g_vcpus[0], vcpu0, vexit0);

    g_vm_stop = 1;
    kick_all_vcpus();

    pthread_mutex_lock(&g_vcpu_lock);
    g_vcpus[0].has_vcpu = false;
    g_vcpus[0].running = false;
    pthread_mutex_unlock(&g_vcpu_lock);
    hv_vcpu_destroy(vcpu0);

    for (uint32_t i = 1; i < MAX_VCPUS; i++) {
        if (g_vcpus[i].started) {
            pthread_join(g_vcpus[i].thread, NULL);
        }
    }
    pthread_join(sig_thread, NULL);

    fflush(stdout);
    if (g_virtio_con.active) {
        nv_compute_host_shutdown();
        virtio_console_shutdown(&g_virtio_con);
    }
    if (g_virtio_fs.active)  virtio_fs_shutdown(&g_virtio_fs);
    if (g_virtio_blk.active) virtio_blk_shutdown(&g_virtio_blk);
    if (daemon_sock) nv_daemon_shutdown();
    vgpu_shutdown();
    if (g_high_ram) {
        hv_vm_unmap(HIGH_RAM_BASE, g_high_ram_size);
        munmap(g_high_ram, g_high_ram_size);
        g_high_ram = NULL;
    }
    hv_vm_unmap(RAM_BASE, g_ram_size);
    munmap(g_ram, g_ram_size);
    if (g_ram_fd >= 0) close(g_ram_fd);
    hv_vm_destroy();
    if (daemon_sock) fprintf(stderr, "[nvk-vkd] Exited cleanly.\n");
    return g_guest_exit_code;
}
