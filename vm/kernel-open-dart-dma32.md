# Patch summary for open-gpu-kernel-modules 620.85.02 on Apple Silicon nv-vm
#
# When nv-vm exposes split guest RAM:
#   - 2016 MiB 1:1 DART-identity ZONE_DMA32 @ 0x80000000..0xFE000000 (pcie dma-ranges)
#   - 8-16 GiB non-DART ZONE_NORMAL CPU RAM @ 0x5_0000_0000+
#
# All GPU-DMA-mapped kernel allocations (nvidia.ko /dev/nvidiactl + os_alloc_pages_node +
# nvidia-uvm.ko sysmem/pmm/migrate) and pinned userspace ranges (cuMemHostRegister via
# os_lock_user_pages) must reside in ZONE_DMA32 so dma_map_sg/dma_map_page never
# exhausts the 64 MiB SWIOTLB or creates incoherent bounce copies.
#
# Modified files under linux-guest/kernel-open/:
#   1. nvidia/nv.c:
#      - Export `NvU64 nv_dart_dma_limit = 0;`
#      - In `nv_set_dma_address_size()`, when `bus_dma_limit` clamps `new_mask`, also set
#        `nv_ctl_device.nv_state.force_dma32_alloc = NV_TRUE` and `nv_dart_dma_limit = new_mask`.
#   2. nvidia/nv-vm.c:
#      - In `nv_compute_gfp_mask()`, force `NV_GFP_KERNEL | NV_GFP_DMA32` whenever
#        `nv_ctl_device.nv_state.force_dma32_alloc` is set (covers /dev/nvidiactl & nv==NULL).
#   3. nvidia/os-interface.c:
#      - In `os_alloc_pages_node()`, strip `__GFP_HIGHMEM` and add `GFP_DMA32` when
#        `nv_ctl_device.nv_state.force_dma32_alloc` is set.
#   4. nvidia/os-mlock.c:
#      - In `os_lock_user_pages()`, if any pinned user page lies above `nv_dart_dma_limit`,
#        transparently migrate out-of-range anonymous user pages into ZONE_DMA32 using
#        Linux `migrate_vma_setup` / `migrate_vma_pages` / `migrate_vma_finalize`
#        (`alloc_page(GFP_USER | GFP_DMA32 | __GFP_ZERO)` + `copy_highpage`), then re-pin.
#   5. nvidia-uvm/uvm_mem.c:
#      - In `sysmem_allocation_gfp_flags()`, OR `GFP_DMA32` into `NV_UVM_GFP_FLAGS`.
#   6. nvidia-uvm/uvm_pmm_sysmem.c & nvidia-uvm/uvm_migrate_pageable.c:
#      - Replace `GFP_HIGHUSER[_MOVABLE]` with `GFP_USER [| __GFP_MOVABLE] | GFP_DMA32`.
