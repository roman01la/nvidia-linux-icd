# nvidia-linux-icd

> **Full Setup Guide & `.pkg` Installer:** See **[nvgpu-apple-kext/README.md](https://github.com/roman01la/nvgpu-apple-kext#readme)** for the complete hardware, macOS/Recovery OS, and gaming setup guide, or install **[`NVGPU-macOS-1.3.0-macOS15-arm64.pkg`](https://github.com/roman01la/nvgpu-installer/releases/latest)** directly for a zero-toolchain setup.

Hypervisor.framework ARM64 Linux micro-VM (`nv-vm`), kernel bridge (`nvbridge.ko`), and guest Vulkan/D3D12 daemon (`nvidia-vkd` + `d3d12_vkd.c`) that runs the **official NVIDIA ARM64 Linux 620.85.02 Vulkan ICD** and **native ARM64 Linux VKD3D-Proton 3.2** directly against an external **NVIDIA GeForce RTX 5070 (Blackwell `GB205`, 12 GB GDDR7)** passed through from Apple Silicon macOS via [`NVGPUDirect.kext`](https://github.com/roman01la/nvgpu-apple-kext).

This repository is part of the four-repo NVGPU stack:

- **[nvgpu-apple-kext](https://github.com/roman01la/nvgpu-apple-kext)** — `NVGPUDirect.kext` v1.3.0 (BAR0/ReBAR BAR1/BAR2 passthrough, DART DMA, primary ISR, PCIe HDA), GSP-RM bare-metal CUDA 13 / compute stack, and `nvgpu-brokerd`.
- **nvidia-linux-icd** *(this repo)* — Hypervisor.framework ARM64 Linux micro-VM (`nv-vm`), `nvbridge.ko`, universal `libcuda.dylib`, Blackwell 9th-Gen `NVENC`/`NVDEC` + macOS `VideoToolbox` (`libnvgpu_videotoolbox.dylib`, `libnvidia-encode.dylib`, `libnvcuvid.dylib`), and `nvidia-vkd` / `d3d12_vkd.c` running official NVIDIA 620.85.02 ARM64 Vulkan + CUDA 13 + native ARM64 VKD3D-Proton 3.2.
- **[win-stack](https://github.com/roman01la/win-stack)** — Non-destructive Wine/Sikarugir launchers, `d3d12-vm-proxy`, `vk-arm64-thunk`, `hags-shim`, `nvngx`, `nvcuda-shim`, and verification tests.
- **[nvgpu-installer](https://github.com/roman01la/nvgpu-installer)** — Self-contained macOS `.pkg` installer, `nvgpu` CLI, and zero-Terminal **NVGPU Monitor** menu-bar app (automatic first-run runtime setup, CUDA 13 compute controls, live MetalFX / 2× FG / HUD controls, and self-updater).

---

## Architecture

```mermaid
flowchart TB
    subgraph Host["macOS Apple Silicon Host"]
        WINE["Windows x86_64 Game (Rosetta 2 + Wine 11)<br/>d3d12.dll / d3d12core.dll → d3d12core.so"]
        THUNK["Vulkan / DX11 Clients (Optional)<br/>vk-arm64-thunk (NVK_BACKEND=nvidia-linux)"]
        DAEMON["nv-vm (Hypervisor.framework ARM64 Micro-VM + Daemon)<br/>/tmp/nvk_vkd.sock · 16 direct shm RPC channels · SPSC cmd rings · zero-IPC sem_pool"]
        METAL["Metal WSI Presenter (CAMetalLayer)<br/>2:1 YCoCg-422 compute unpack & triple-buffered present"]
        WINE -->|"Direct shm rings + RPCs"| DAEMON
        THUNK --> DAEMON
        DAEMON -.->|"YCoCg-422 host readback"| METAL
    end

    subgraph Guest["ARM64 Linux Micro-VM (10 vCPUs · 2016 MiB DART RAM + 8 GiB ZONE_NORMAL)"]
        NVVKD["nvidia-vkd + d3d12_vkd.c<br/>Native ARM64 VKD3D-Proton 3.2 · DH-VRAM V2 shadowing · 2:1 YCoCg-422 WSI pack"]
        NVICD["Official NVIDIA 620.85.02 ARM64 Vulkan ICD<br/>75 device exts (VK_EXT_descriptor_heap, DGC, SER, OMM, NVX_binary_import)"]
        KMODS["nvbridge.ko · nvidia.ko · nvidia-uvm.ko"]
        NVVKD --> NVICD --> KMODS
    end

    DAEMON <-->|"Shared-memory bridge + GICv3 IRQs"| KMODS

    KEXT["NVGPUDirect.kext v1.3.0 (arm64e)<br/>Stage-2 BAR0 (64M) / ReBAR BAR1 (4G) / BAR2 (32M) · 1:1 DART DMA"]
    HW["USB4 / TB4 PCIe Gen4 x4 → NVIDIA GeForce RTX 5070 (GB205, 12 GB GDDR7)"]
    DAEMON --> KEXT --> HW
```

---

## Key Features

- **Direct Stage-2 PCIe Passthrough (`vm/nv_vm.c`):** Maps RTX 5070 BAR0 (`64 MiB`), ReBAR BAR1 (up to `4096 MiB`), and BAR2 (`32 MiB`) directly into the ARM64 guest via `hv_vm_map`, paired with `2016 MiB` of 1:1 DART-mapped DMA RAM, `8192 MiB` of demand-paged `ZONE_NORMAL` CPU RAM, GICv3 MSI/IRQ injection, and clean PSCI shutdown with verified GSP RISC-V halt (`CPUCTL=0x00000410`).
- **Native ARM64 VKD3D-Proton 3.2 Server & Parallel Multi-Allocator Replay (`vm/d3d12_vkd.c`):** Runs the entire D3D12→Vulkan translation layer and DXIL→SPIR-V compilation natively on ARM64 inside the VM (off Rosetta 2). Fuses graphics state+draw (`D3D12_OP_CL_GFX_DRAW_PACK`), compute state+dispatch (`D3D12_OP_CL_COMP_DISPATCH_PACK`), and mixed descriptor streams (`D3D12_OP_DESC_STREAM`), bin-packs multi-allocator `VkCommandBuffer` recording across parallel ARM64 `cl_workers` lanes while overlapping `slot15` descriptor updates, elides completed-fence `QueueWait` ops via zero-IPC `sem_pool`, and compiles PSOs asynchronously on a background worker pool.
- **Stage-1 `4 KiB` NEON Shadow Page Hashing & `DH-VRAM V2` Descriptor Shadowing:** Mirrors shader-visible `VK_EXT_descriptor_heap` heaps and hot `UPLOAD` buffers into 12 GB GDDR7 VRAM over a dedicated hardware Copy Engine (`TRANSFER`) `VkQueue`. Combines `4 KiB` Stage-1 NEON page-hash pre-filtering on coarse VB/IB/SRV sweeps with a zero-hash fast path on scattered `256B` bump-ring CBVs, plus demand-paged anonymous `mmap` + `4 MiB` staging ring fallback for oversized (`> 64 MiB`) descriptor heaps (`0 B` CMA pressure).
- **Multi-Process Client Isolation & Automatic NVML `P0` Boost (`vm/nv_vm_daemon.c`, `vm/nvidia_vkd.c`):** Isolates per-process Unix socket and shared-memory ring sessions across multi-launcher trees (e.g. Steam → Rockstar Games Launcher → DX12 game) and automatically locks RTX 5070 `P0` performance clocks + persistence mode while swapchains are active.
- **2:1 `YCoCg-422` GPU Compute WSI Readback:** Packs swapchain frames on an async compute queue into 2:1 `YCoCg-422` (`~3.83 MB/frame` at `1728×1117`, cutting USB4 PCIe TX bandwidth in half) for sub-0.2 ms Metal presentation on the host Mac display.
- **Full Blackwell Vulkan Extension Coverage (75 Device Extensions):** Exposes `VK_EXT_descriptor_heap`, `VK_EXT_device_generated_commands`, `VK_KHR_device_address_commands`, `VK_KHR_maintenance11`, `VK_EXT/NV_ray_tracing_invocation_reorder` (SER), `VK_KHR_opacity_micromap` (OMM), `VK_NV_ray_tracing_linear_swept_spheres`, `VK_NV_memory_decompression`, `VK_KHR_cooperative_matrix`, and `VK_NVX_binary_import` (powering DLSS 4 Super Resolution and 2×–4× Multi-Frame Generation).
- **Blackwell 9th-Gen Hardware `NVENC` / `NVDEC` & macOS `VideoToolbox` (`vm/video_vkd.c`, `client/libnvgpu_videotoolbox.cpp`):** End-to-end zero-copy CMA shared-memory H.264 & HEVC (8-bit NV12 and 10-bit P010 `Main10`) hardware video encoding and decoding via guest `libnvidia-encode.so.1` and `libnvcuvid.so.1`, exposed both as Universal macOS `libnvidia-encode.dylib` / `libnvcuvid.dylib` bridges and as a macOS `VideoToolbox` encoder/decoder plugin (`nvgpu video ffmpeg -hwaccel videotoolbox ... -c:v hevc_videotoolbox`).
- **Dirty-Aware Persistent Shader & Pipeline Cache (`vm/nv_vm_daemon.c`, `vm/nvidia_vkd.c`):** Persists both NVIDIA's `GLCache` and `vkd3d-proton`'s SPIR-V pipeline cache in `~/.cache/nvidia-linux-icd/glcache.pack` using `23 MiB` streaming chunks (~680 ms restore for 1.2 GiB) and an order-independent `(count, size, mtime)` fingerprint that skips re-packing on clean exit when unchanged.
- **1:1 DART CMA + Zero-Copy `ZONE_DMA32` Page-Stitched Allocator (`linux-guest/nvbridge/`, `vm/d3d12_vkd.c`):** Custom guest kernel module providing contiguous `DMA32/CMA` slabs imported via `VK_EXT_external_memory_host`, paired with `/proc/self/pagemap` → `g_ram_fd` 4 KB `MAP_FIXED` extent stitching so non-CMA `nvidia.ko` `ZONE_DMA32` allocations also map zero-copy into Wine (`ID3D12Resource::Map`) across the full `2016 MiB` 1:1 DART pool.

---

## Repository Layout

| Path | Description |
| --- | --- |
| `Makefile` | Builds host `build/nv-vm`, guest `build/nvidia-vkd` (via `zig cc` `aarch64-linux-gnu.2.36`), `daemon-assets` (`initrd_vkd.cpio` + `nv_vm_vkd.dtb`), and bring-up tests. |
| `vm/nv_vm.c` | Hypervisor.framework ARM64 VMM (vCPU loop, GICv3, PL011 UART, Stage-2 BAR/RAM mapping, PCIe/GSP teardown). |
| `vm/nv_vm_daemon.c`, `.h` | Host `/tmp/nvk_vkd.sock` multi-client relay, isolated shared-memory channel/ring handoff, and persistent `glcache.pack` sync. |
| `vm/nvidia_vkd.c` | Guest ARM64 daemon: 16 concurrent RPC channel workers, Vulkan thunk server, CMA slab pool, zero-IPC `sem_pool`, NVML `P0` boost, and streaming cache sync. |
| `vm/d3d12_vkd.c`, `.h` | Guest native ARM64 VKD3D-Proton 3.2 server: fused `GfxDrawPack`/`CompDispPk`/`DescStream` replay, parallel LPT `cl_workers`, Stage-1 `4 KiB` shadow hashing, `DH-VRAM V2`, 2:1 `YCoCg-422` WSI pack, and DLSS/NVX/OMM extensions. |
| `vm/build_initrd.py`, `vm/gen_dtb.py` | Packages guest kernel modules, NVIDIA 620.85.02 firmware/ICD, and `nvidia-vkd` into zstd initrd + flattened device tree. |
| `vm/vkd3d-cross/` | Zig cross-compilation wrappers and Meson cross file for building `libvkd3d-proton.a` targeting `aarch64-linux-gnu.2.36`. |
| `linux-guest/nvbridge/` | Guest Linux kernel module (`nvbridge.ko`) exposing the host↔guest shared-memory bridge, IRQ doorbell, and CMA slab allocator. |
| `vm/test_*.c` | Guest/host Vulkan, RT/DLSS thunk, and VKD3D-Proton bring-up verification tests. |

---

## Prerequisites & Uncommitted Third-Party Inputs

Proprietary NVIDIA driver blobs, Linux kernel binaries, rootfs archives, and build outputs are excluded via `.gitignore`. Populate locally before building `daemon-assets`:

- Sibling checkouts of [nvgpu-apple-kext](https://github.com/roman01la/nvgpu-apple-kext) and [win-stack](https://github.com/roman01la/win-stack).
- `zig` (tested with `0.17.1`, override via `ZIG=/path/to/zig`) for cross-compiling `aarch64-linux-gnu.2.36` guest binaries and `libvkd3d-proton.a`.
- `vendor/nv620/` — extracted ARM64 userspace libraries from NVIDIA Linux driver `620.85.02` (`libGLX_nvidia.so`, `libnvidia-glcore.so`, `libnvidia-gpucomp.so`, `libnvidia-rtcore.so`, `nvidia_icd.json`, etc.).
- `linux-guest/` — ARM64 Linux kernel `Image`, minimal `rootfs/`, `firmware/` (`gsp_ga10x.bin`), and built `modules/` (`nvidia.ko`, `nvidia-uvm.ko`, `nvbridge.ko`).
- `build/vkd3d-arm64-linux/` — VKD3D-Proton 3.2 cross-built with `vm/vkd3d-cross/aarch64-linux-zig.txt` (with [`win-stack/d3d12-vm-proxy/vkd3d-proton-dh-vram.patch`](https://github.com/roman01la/win-stack/blob/main/d3d12-vm-proxy/vkd3d-proton-dh-vram.patch) applied to `libs/vkd3d/`).

---

## Building

```bash
# Build host Hypervisor.framework VM binary (signed with Hypervisor entitlement)
make build/nv-vm

# Build guest nvidia-vkd (linking libvkd3d-proton.a) and pack initrd_vkd.cpio + nv_vm_vkd.dtb
make daemon-assets
```

---

## Running & Verification

Launch any Windows DX12/DX11/Vulkan game or test via [`win-stack`](https://github.com/roman01la/win-stack) (`nvidia-linux-d3d12` is the default backend):

```bash
cd ../win-stack

# Smoke test D3D12-in-VM on RTX 5070
./sikarugir-rtx5070 tests/dx12_rtx5070_test.exe

# Launch Steam on RTX 5070
./sikarugir-rtx5070 --steam
```

### Runtime Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `NV_GLCACHE_FILE` | `~/.cache/nvidia-linux-icd/glcache.pack` | Host path for persistent NVIDIA `GLCache` + `vkd3d-proton` shader cache pack. |
| `NV_D3D12_PROF` | unset (`0`) | Set `1` to enable detailed guest/host D3D12 RPC, ring, GPU timestamp, and `DH-VRAM` diagnostics. |
| `NV_D3D12_SHADOW_DH` | enabled (`1`) | Transparent GDDR7 VRAM shadowing V2 for `VK_EXT_descriptor_heap`; set `0` to disable. |
| `NV_D3D12_DH_VIRT_THRESH_MB` | `64` | Threshold (MiB) above which shadowed descriptor heaps use zero-CMA demand-paged anonymous `mmap` + staging ring. |
| `VKD3D_DEBUG` | `err` (in guest) | Override guest `vkd3d-proton` log verbosity (`none`, `err`, `warn`, `fixme`, `info`). |

### Safe Shutdown Rule

- **Never run `kill -9` on `nv-vm`.** Always let `sikarugir-rtx5070` / `wineserver -k` or `kill -TERM <nv-vm-pid>` trigger clean guest `rmmod nvidia` + PSCI `SYSTEM_OFF` so the RTX 5070 GSP halts cleanly (`CPUCTL=0x00000410 MAILBOX0=0x80000000`) and all DART DMA mappings tear down safely.

---

## License

MIT License.
