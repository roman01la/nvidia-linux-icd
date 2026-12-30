/*
 * nvbridge.c — Tiny Linux 6.12 platform/misc driver for nv_vm.c host<->guest
 * zero-copy shared memory bridge & CMA zero-copy Vulkan memory slabs.
 *
 *   1. mmap(off=0): maps BRIDGE_GPA (0x4_0000_0000, 128 MiB) as MT_NORMAL
 *      inner-shareable write-back cacheable memory (full ARM64 atomics & NEON).
 *   2. ioctl(ALLOC_SLAB) + mmap(mmap_off): allocates contiguous struct-page-backed
 *      CMA memory inside 1:1 DART-mapped g_ram and maps it via vm_insert_page()
 *      so nvidia.ko get_user_pages() (VK_EXT_external_memory_host) works natively!
 *   3. ioctl(WAIT_IRQ) / ioctl(KICK_HOST): zero-CPU-spin host<->guest doorbells
 *      over GIC SPI 37 and NVGPU_PV_BASE+0x10.
 */

#include <linux/atomic.h>
#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/of.h>
#include <linux/platform_device.h>
#include <linux/uaccess.h>
#include <linux/wait.h>

#include "nvbridge.h"

struct nvbridge_slab {
    bool       in_use;
    void      *cpu_addr;
    dma_addr_t dma_addr;
    size_t     size;
};

struct nvbridge_dev {
    struct device       *dev;
    void __iomem        *pv_mmio;
    void                *ctrl_page;      /* MEMREMAP_WB mapping of BRIDGE_GPA + 0 (ctrl_hdr) */
    phys_addr_t          bridge_phys;
    resource_size_t      bridge_size;
    int                  irq;
    atomic_t             irq_seq;
    wait_queue_head_t    irq_wq;
    atomic_t             chan_seq[NVBRIDGE_MAX_CHANS];
    wait_queue_head_t    chan_wq[NVBRIDGE_MAX_CHANS];
    struct mutex         slab_lock;
    struct nvbridge_slab slabs[NVBRIDGE_MAX_SLABS];
    struct miscdevice    misc;
};

static struct nvbridge_dev *g_nb;

/* Byte offsets matching nv_bridge_ctrl_hdr (verified by _Static_assert in nv_vm_daemon.c) */
#define NVBRIDGE_CTRL_OFF_HOST_STOP       12U
#define NVBRIDGE_CTRL_OFF_GUEST_WAKE_MASK 40U

static irqreturn_t nvbridge_irq_handler(int irq, void *data)
{
    struct nvbridge_dev *nb = data;
    u32 wake_mask = 0;
    u32 host_stop = 0;

    /* Clear host IRQ latch FIRST so any concurrent host wake after this point re-triggers SPI */
    if (nb->pv_mmio)
        (void)readl(nb->pv_mmio + 0x14);

    if (nb->ctrl_page) {
        u32 *stop_p = (u32 *)((u8 *)nb->ctrl_page + NVBRIDGE_CTRL_OFF_HOST_STOP);
        u32 *mask_p = (u32 *)((u8 *)nb->ctrl_page + NVBRIDGE_CTRL_OFF_GUEST_WAKE_MASK);
        host_stop = READ_ONCE(*stop_p);
        wake_mask = xchg(mask_p, 0U);
    }

    atomic_inc(&nb->irq_seq);
    wake_up_interruptible_all(&nb->irq_wq);

    if (host_stop || wake_mask == 0) {
        for (int i = 0; i < NVBRIDGE_MAX_CHANS; i++) {
            atomic_inc(&nb->chan_seq[i]);
            wake_up_interruptible(&nb->chan_wq[i]);
        }
    } else {
        while (wake_mask) {
            int cid = __ffs(wake_mask);
            wake_mask &= ~(1U << cid);
            if (cid < NVBRIDGE_MAX_CHANS) {
                atomic_inc(&nb->chan_seq[cid]);
                wake_up_interruptible(&nb->chan_wq[cid]);
            }
        }
    }
    return IRQ_HANDLED;
}

static int nvbridge_mmap(struct file *filp, struct vm_area_struct *vma)
{
    struct nvbridge_dev *nb = g_nb;
    unsigned long off = vma->vm_pgoff << PAGE_SHIFT;
    unsigned long len = vma->vm_end - vma->vm_start;

    if (!nb)
        return -ENODEV;

    /* 1. Main host<->guest bridge aperture (MT_NORMAL, write-back cacheable!) */
    if (off < NVBRIDGE_SLAB_MMAP_STRIDE) {
        if (off + len > nb->bridge_size)
            return -EINVAL;
        /* Keep default vma->vm_page_prot (MT_NORMAL cacheable!) so ARM64 atomics
         * and NEON memcpy run natively at full hardware coherency! */
        return remap_pfn_range(vma, vma->vm_start,
                               (nb->bridge_phys + off) >> PAGE_SHIFT,
                               len, vma->vm_page_prot);
    }

    /* 2. Contiguous CMA slab mapped with vm_insert_page() so GUP /
     *    VK_EXT_external_memory_host works natively with nvidia.ko! */
    {
        unsigned long slot_idx = (off / NVBRIDGE_SLAB_MMAP_STRIDE) - 1;
        unsigned long sub_off  = off % NVBRIDGE_SLAB_MMAP_STRIDE;
        struct nvbridge_slab *s;
        unsigned long nr_pages, i;
        struct page *base_page;
        int rc = 0;

        if (slot_idx >= NVBRIDGE_MAX_SLABS)
            return -EINVAL;

        mutex_lock(&nb->slab_lock);
        s = &nb->slabs[slot_idx];
        if (!s->in_use || sub_off + len > s->size) {
            mutex_unlock(&nb->slab_lock);
            return -EINVAL;
        }
        base_page = virt_to_page((unsigned long)s->cpu_addr + sub_off);
        nr_pages = len >> PAGE_SHIFT;
        vm_flags_set(vma, VM_DONTEXPAND | VM_DONTDUMP);
        for (i = 0; i < nr_pages; i++) {
            rc = vm_insert_page(vma, vma->vm_start + (i << PAGE_SHIFT), base_page + i);
            if (rc)
                break;
        }
        mutex_unlock(&nb->slab_lock);
        return rc;
    }
}

static long nvbridge_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
    struct nvbridge_dev *nb = g_nb;
    if (!nb)
        return -ENODEV;

    switch (cmd) {
    case NVBRIDGE_IOC_ALLOC_SLAB: {
        struct nvbridge_slab_req req;
        int slot = -1;
        void *cpu;
        dma_addr_t dma = 0;
        size_t sz;

        if (copy_from_user(&req, (void __user *)arg, sizeof(req)))
            return -EFAULT;
        sz = PAGE_ALIGN((size_t)req.size);
        if (sz == 0 || sz > (512UL << 20))
            return -EINVAL;

        mutex_lock(&nb->slab_lock);
        for (int i = 0; i < NVBRIDGE_MAX_SLABS; i++) {
            if (!nb->slabs[i].in_use) {
                slot = i;
                break;
            }
        }
        if (slot < 0) {
            mutex_unlock(&nb->slab_lock);
            return -ENOSPC;
        }
        cpu = dma_alloc_coherent(nb->dev, sz, &dma, GFP_KERNEL);
        if (!cpu) {
            mutex_unlock(&nb->slab_lock);
            return -ENOMEM;
        }
        nb->slabs[slot].in_use   = true;
        nb->slabs[slot].cpu_addr = cpu;
        nb->slabs[slot].dma_addr = dma;
        nb->slabs[slot].size     = sz;
        mutex_unlock(&nb->slab_lock);

        req.slab_id   = (u32)slot;
        req.phys_addr = (u64)virt_to_phys(cpu);
        req.mmap_off  = (u64)(slot + 1) * NVBRIDGE_SLAB_MMAP_STRIDE;
        req.size      = sz;
        if (copy_to_user((void __user *)arg, &req, sizeof(req)))
            return -EFAULT;
        return 0;
    }
    case NVBRIDGE_IOC_FREE_SLAB: {
        struct nvbridge_slab_req req;
        if (copy_from_user(&req, (void __user *)arg, sizeof(req)))
            return -EFAULT;
        if (req.slab_id >= NVBRIDGE_MAX_SLABS)
            return -EINVAL;
        mutex_lock(&nb->slab_lock);
        if (nb->slabs[req.slab_id].in_use) {
            dma_free_coherent(nb->dev, nb->slabs[req.slab_id].size,
                              nb->slabs[req.slab_id].cpu_addr,
                              nb->slabs[req.slab_id].dma_addr);
            nb->slabs[req.slab_id].in_use = false;
        }
        mutex_unlock(&nb->slab_lock);
        return 0;
    }
    case NVBRIDGE_IOC_WAIT_IRQ: {
        struct nvbridge_wait_req req;
        unsigned long jiff;
        if (copy_from_user(&req, (void __user *)arg, sizeof(req)))
            return -EFAULT;
        jiff = msecs_to_jiffies(req.timeout_ms ? req.timeout_ms : 50);
        if (jiff == 0) jiff = 1;
        if (req.chan_id < NVBRIDGE_MAX_CHANS) {
            u32 cid = req.chan_id;
            wait_event_interruptible_timeout(nb->chan_wq[cid],
                (u32)atomic_read(&nb->chan_seq[cid]) != req.seq_in, jiff);
            req.seq_out = (u32)atomic_read(&nb->chan_seq[cid]);
        } else {
            wait_event_interruptible_timeout(nb->irq_wq,
                (u32)atomic_read(&nb->irq_seq) != req.seq_in, jiff);
            req.seq_out = (u32)atomic_read(&nb->irq_seq);
        }
        if (copy_to_user((void __user *)arg, &req, sizeof(req)))
            return -EFAULT;
        return 0;
    }
    case NVBRIDGE_IOC_KICK_HOST: {
        u32 val = 1;
        (void)get_user(val, (u32 __user *)arg);
        if (nb->pv_mmio)
            writel(val, nb->pv_mmio + 0x10);
        return 0;
    }
    default:
        return -ENOTTY;
    }
}

static const struct file_operations nvbridge_fops = {
    .owner          = THIS_MODULE,
    .mmap           = nvbridge_mmap,
    .unlocked_ioctl = nvbridge_ioctl,
};

static int nvbridge_probe(struct platform_device *pdev)
{
    struct nvbridge_dev *nb;
    struct resource *res0, *res1;
    int rc;

    nb = devm_kzalloc(&pdev->dev, sizeof(*nb), GFP_KERNEL);
    if (!nb)
        return -ENOMEM;

    nb->dev = &pdev->dev;
    mutex_init(&nb->slab_lock);
    init_waitqueue_head(&nb->irq_wq);
    atomic_set(&nb->irq_seq, 0);
    for (int i = 0; i < NVBRIDGE_MAX_CHANS; i++) {
        init_waitqueue_head(&nb->chan_wq[i]);
        atomic_set(&nb->chan_seq[i], 0);
    }

    rc = dma_set_mask_and_coherent(&pdev->dev, DMA_BIT_MASK(32));
    if (rc)
        dev_warn(&pdev->dev, "dma_set_mask_and_coherent(32) rc=%d\n", rc);

    res0 = platform_get_resource(pdev, IORESOURCE_MEM, 0);
    if (res0) {
        nb->pv_mmio = devm_ioremap(&pdev->dev, res0->start, resource_size(res0));
    }
    res1 = platform_get_resource(pdev, IORESOURCE_MEM, 1);
    if (res1) {
        nb->bridge_phys = res1->start;
        nb->bridge_size = resource_size(res1);
    } else {
        nb->bridge_phys = NVBRIDGE_BRIDGE_GPA;
        nb->bridge_size = NVBRIDGE_BRIDGE_SIZE;
    }
    nb->ctrl_page = devm_memremap(&pdev->dev, nb->bridge_phys, PAGE_SIZE, MEMREMAP_WB);
    if (IS_ERR(nb->ctrl_page)) {
        dev_warn(&pdev->dev, "devm_memremap(ctrl_page) failed: %ld\n", PTR_ERR(nb->ctrl_page));
        nb->ctrl_page = NULL;
    }

    nb->irq = platform_get_irq(pdev, 0);
    if (nb->irq > 0) {
        rc = devm_request_irq(&pdev->dev, nb->irq, nvbridge_irq_handler,
                              IRQF_SHARED, "nvbridge", nb);
        if (rc)
            dev_warn(&pdev->dev, "request_irq(%d) failed: %d\n", nb->irq, rc);
    }

    nb->misc.minor = MISC_DYNAMIC_MINOR;
    nb->misc.name  = "nvbridge";
    nb->misc.fops  = &nvbridge_fops;
    nb->misc.mode  = 0666;
    rc = misc_register(&nb->misc);
    if (rc)
        return rc;

    g_nb = nb;
    platform_set_drvdata(pdev, nb);
    dev_info(&pdev->dev, "nvbridge ready: bridge=0x%llx (%llu MiB) irq=%d\n",
             (unsigned long long)nb->bridge_phys,
             (unsigned long long)(nb->bridge_size >> 20), nb->irq);
    return 0;
}

static void nvbridge_remove(struct platform_device *pdev)
{
    struct nvbridge_dev *nb = platform_get_drvdata(pdev);
    if (!nb)
        return;
    misc_deregister(&nb->misc);
    mutex_lock(&nb->slab_lock);
    for (int i = 0; i < NVBRIDGE_MAX_SLABS; i++) {
        if (nb->slabs[i].in_use) {
            dma_free_coherent(nb->dev, nb->slabs[i].size,
                              nb->slabs[i].cpu_addr, nb->slabs[i].dma_addr);
            nb->slabs[i].in_use = false;
        }
    }
    mutex_unlock(&nb->slab_lock);
    g_nb = NULL;
}

static const struct of_device_id nvbridge_of_match[] = {
    { .compatible = "nvvm,nvbridge" },
    { }
};
MODULE_DEVICE_TABLE(of, nvbridge_of_match);

static struct platform_driver nvbridge_driver = {
    .probe  = nvbridge_probe,
    .remove = nvbridge_remove,
    .driver = {
        .name           = "nvbridge",
        .of_match_table = nvbridge_of_match,
    },
};

module_platform_driver(nvbridge_driver);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("nv-vm zero-copy shared memory and CMA slab bridge");
