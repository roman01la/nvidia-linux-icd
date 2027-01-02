# AGENTS.md — nvidia-linux-icd

Hypervisor.framework ARM64 Linux micro-VM (`nv-vm`), guest kernel bridge (`nvbridge.ko`), guest Vulkan/D3D12/CUDA daemon (`nvidia-vkd`, `d3d12_vkd.c`, `cuda_vkd.c`), compute guest executor (`nvgpu-guestd` / `nvgpu-exec`), and universal macOS `libcuda.dylib` driving an external NVIDIA Blackwell eGPU over `../nvgpu-apple-kext`.

## Repository Layout

| Path | Description |
| --- | --- |
| `vm/nv_vm.c`, `vm/nv_vm_daemon.c` | Hypervisor.framework ARM64 VMM, Stage-2 BAR/RAM passthrough, `/tmp/nvk_vkd.sock` multi-client relay, and persistent `glcache.pack` sync. |
| `vm/nvidia_vkd.c`, `vm/d3d12_vkd.c`, `vm/cuda_vkd.c` | Guest ARM64 daemon: Vulkan thunk server, native ARM64 VKD3D-Proton 3.2 server, `2:1 YCoCg-422` WSI pack, and CUDA 13 worker. |
| `vm/virtio_*.c`, `vm/nv_compute_host.c`, `vm/nvgpu_guestd.c`, `vm/nvgpu_exec.c` | Compute VM mode (`virtio-blk`, `virtio-fs`, `virtio-console`, PTY/TCP proxy) powering `nvgpu python`, `comfyui`, `jupyter`, and `vllm`. |
| `client/` | Universal macOS `libcuda.dylib` (`libcuda_macos.c`) and companion client shims proxying to `nv-vm`. |
| `linux-guest/nvbridge/` | Guest kernel module (`nvbridge.ko`) for host↔guest shared memory, IRQ doorbell, and CMA slab allocation. |
| `vm/build_initrd.py`, `vm/gen_dtb.py`, `vm/compute_bootstrap.py` | Guest initramfs/DTB builders and ext4 Python/PyTorch/Triton bootstrapper. |

## Safety & Development Rules

- **NEVER `kill -9` `nv-vm`.** Always stop `nv-vm` with `SIGTERM` so the guest runs clean `rmmod nvidia` + PSCI `SYSTEM_OFF` and halts GSP RISC-V (`CPUCTL=0x00000410 MAILBOX0=0x80000000`) before DART DMA mappings tear down.
- **Exclusive GPU ownership:** Never run `nv-vm` concurrently with `nvgpu-brokerd`.
- **No `mesa-nvk-macos` dependency:** Vulkan headers come from `../win-stack/include` (`VK_INC`), and `vm/wsi_pack_ycocg422_spv.h` lives directly in `vm/`.
- **Preserve `com.apple.security.hypervisor` entitlement** when signing `build/nv-vm`.
- **Repo hygiene:** Never commit proprietary NVIDIA blobs (`vendor/nv620/`), kernel binaries, initrd images, or build outputs.

## Building

```bash
make build/nv-vm daemon-assets
```

## Documentation Website (`../nvgpu-docs`)

Keep the public documentation website (`../nvgpu-docs`, deployed to `https://nvgpu.romanliutikov.com`) up to date whenever changes in this repo affect `nv-vm`, D3D12/Vulkan gaming behavior, Compute VM (`nvgpu compute` / PyTorch / Triton / ComfyUI / vLLM), universal `libcuda.dylib`, environment variables, architecture, or build instructions.

- **Style rules:** No buzzwords or marketing copy. Keep instructions plain and approachable for non-technical users, and place deeper technical details in the dedicated architecture/reference pages (`docs/architecture/index.md`, `docs/compute/index.md`, `docs/gaming/index.md`, `docs/reference/cli.md`, `docs/reference/building.md`).
- **Build & deploy after doc updates:**
  ```bash
  cd ../nvgpu-docs && npm run build && npm run deploy
  ```
