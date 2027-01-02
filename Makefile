CC = clang
ZIG ?= $(or $(shell command -v zig 2>/dev/null),$(lastword $(wildcard $(HOME)/.local/share/mise/installs/zig/*/bin/zig)),zig)
KEXT_ROOT ?= $(abspath ../nvgpu-apple-kext)
WIN_STACK_ROOT ?= $(abspath ../win-stack)
VK_INC ?= $(WIN_STACK_ROOT)/include
THUNK_ROOT ?= $(WIN_STACK_ROOT)/vk-arm64-thunk
D3D12_PROXY_ROOT ?= $(WIN_STACK_ROOT)/d3d12-vm-proxy
VKD3D_SRC ?= $(WIN_STACK_ROOT)/vkd3d-arm64-offload/build/vkd3d-proton-src
VKD3D_ARM64 = $(BUILD)/vkd3d-arm64-linux

BUILD = build

all: $(BUILD)/nv-vm $(BUILD)/nvgpu-exec $(BUILD)/nvgpu-guestd $(BUILD)/nvidia-vkd $(BUILD)/libcuda.dylib $(BUILD)/libnvoptix.dylib $(BUILD)/libnvidia-encode.dylib $(BUILD)/libnvcuvid.dylib $(BUILD)/libnvgpu_videotoolbox.dylib $(BUILD)/test_libcuda_p4_arm64 $(BUILD)/test_libcuda_p4_x86_64 $(BUILD)/test_optix_rt_arm64 $(BUILD)/test_optix_rt_x86_64 $(BUILD)/test_m2_gpu $(BUILD)/test_m3_vk_linux $(BUILD)/test_m3_vk_macos

$(BUILD):
	mkdir -p $(BUILD)

# Hypervisor.framework ARM64 Linux Micro-VM + RTX 5070 passthrough + AF_UNIX NVK_VKD daemon + Virtio Compute
$(BUILD)/nv-vm: vm/nv_vm.c vm/nv_vm_daemon.c vm/nv_vm_daemon.h vm/nv_bridge_proto.h \
                vm/virtio_pci.c vm/virtio_pci.h vm/virtio_blk.c vm/virtio_fs.c vm/virtio_console.c \
                vm/nv_compute_host.c vm/nv_compute_host.h vm/nv_compute_proto.h \
                vm/nv_vm.entitlements $(KEXT_ROOT)/userspace/nvgpu_client.c | $(BUILD)
	$(CC) -arch arm64 -O2 -Wall -Wextra -Wno-unused-function -Wno-gnu-variable-sized-type-not-at-end \
	  -Ivm -I$(THUNK_ROOT) -I$(KEXT_ROOT)/userspace -I$(KEXT_ROOT)/include \
	  vm/nv_vm.c vm/nv_vm_daemon.c vm/virtio_pci.c vm/virtio_blk.c vm/virtio_fs.c vm/virtio_console.c vm/nv_compute_host.c \
	  $(KEXT_ROOT)/userspace/nvgpu_client.c \
	  -framework Hypervisor -framework IOKit -framework CoreFoundation -lpthread -o $@
	codesign -f -s - --entitlements vm/nv_vm.entitlements $@

$(BUILD)/nvgpu-exec: vm/nvgpu_exec.c vm/nv_compute_proto.h | $(BUILD)
	$(CC) -arch arm64 -O2 -Wall -Wextra -Ivm vm/nvgpu_exec.c -o $@

$(BUILD)/nvgpu-guestd: vm/nvgpu_guestd.c vm/nv_compute_proto.h | $(BUILD)
	$(ZIG) cc -target aarch64-linux-gnu.2.36 -O2 -s -Wall -Wextra -Wno-unused-parameter \
	  -Ivm vm/nvgpu_guestd.c -lutil -lpthread -o $@

$(BUILD)/nvidia-vkd: vm/nvidia_vkd.c vm/d3d12_vkd.c vm/d3d12_vkd.h vm/cuda_vkd.c vm/cuda_vkd.h vm/optix_vkd.c vm/optix_vkd.h vm/nv_optix_proto.h vm/video_vkd.c vm/video_vkd.h vm/nv_cuda_proto.h vm/wsi_pack_ycocg422_spv.h vm/wsi_pack_ycocg_tile4x4_spv.h $(D3D12_PROXY_ROOT)/d3d12_vm_proto.h $(D3D12_PROXY_ROOT)/d3d12_vm_ser.h vm/vk_thunk_ring_linux.h vm/nv_bridge_proto.h linux-guest/nvbridge/nvbridge.h $(THUNK_ROOT)/build/gen/gen_vk_thunk_server.inc $(THUNK_ROOT)/build/gen/gen_vk_thunk_ops.h $(VKD3D_ARM64)/libs/vkd3d/libvkd3d-proton.a | $(BUILD)
	$(ZIG) cc -target aarch64-linux-gnu.2.36 -g -O2 -c -Wall -Wno-unused-parameter -Wno-unused-function -Wno-missing-field-initializers -Wno-gnu-variable-sized-type-not-at-end \
	  -DVK_ENABLE_BETA_EXTENSIONS \
	  -Ivm -Ilinux-guest/nvbridge -I$(D3D12_PROXY_ROOT) -I$(THUNK_ROOT) -I$(THUNK_ROOT)/build/gen -I$(VK_INC) \
	  vm/nvidia_vkd.c -o $(BUILD)/nvidia_vkd.o
	$(ZIG) cc -target aarch64-linux-gnu.2.36 -g -O2 -c -Wall -Wno-unused-parameter -Wno-unused-function -Wno-missing-field-initializers \
	  -Ivm -I$(D3D12_PROXY_ROOT) -I$(VKD3D_ARM64)/include -I$(VKD3D_SRC)/include -I$(VKD3D_ARM64)/libs/vkd3d-common/libvkd3d_common.a.p -I$(VKD3D_SRC)/khronos/Vulkan-Headers/include \
	  vm/d3d12_vkd.c -o $(BUILD)/d3d12_vkd.o
	$(ZIG) cc -target aarch64-linux-gnu.2.36 -g -O2 -c -Wall -Wno-unused-parameter -Wno-unused-function -Wno-missing-field-initializers \
	  -Ivm vm/cuda_vkd.c -o $(BUILD)/cuda_vkd.o
	$(ZIG) cc -target aarch64-linux-gnu.2.36 -g -O2 -c -Wall -Wno-unused-parameter -Wno-unused-function -Wno-missing-field-initializers \
	  -Ivm vm/optix_vkd.c -o $(BUILD)/optix_vkd.o
	$(ZIG) cc -target aarch64-linux-gnu.2.36 -g -O2 -c -Wall -Wno-unused-parameter -Wno-unused-function -Wno-missing-field-initializers \
	  -Ivm -Iinclude vm/video_vkd.c -o $(BUILD)/video_vkd.o
	$(ZIG) c++ -target aarch64-linux-gnu.2.36 -g -O2 \
	  $(BUILD)/nvidia_vkd.o $(BUILD)/d3d12_vkd.o $(BUILD)/cuda_vkd.o $(BUILD)/optix_vkd.o $(BUILD)/video_vkd.o \
	  $(VKD3D_ARM64)/libs/d3d12core/libvkd3d-proton-d3d12core.so.p/main.c.o \
	  $(VKD3D_ARM64)/libs/d3d12core/libvkd3d-proton-d3d12core.so.p/debug.c.o \
	  -Wl,--start-group \
	  $(VKD3D_ARM64)/libs/vkd3d/libvkd3d-proton.a \
	  $(VKD3D_ARM64)/libs/vkd3d-shader/libvkd3d-shader.a \
	  $(VKD3D_ARM64)/libs/vkd3d-common/libvkd3d_common.a \
	  $(VKD3D_ARM64)/subprojects/dxil-spirv/libdxil-spirv.a \
	  $(VKD3D_ARM64)/subprojects/dxil-spirv/libdxbc_spv_module.a \
	  $(VKD3D_ARM64)/subprojects/dxil-spirv/subprojects/dxbc-spirv/libdxbc_spv.a \
	  -Wl,--end-group \
	  -ldl -lm -lpthread -o $(BUILD)/nvidia-vkd.sym
	$(ZIG) c++ -target aarch64-linux-gnu.2.36 -O2 -s \
	  $(BUILD)/nvidia_vkd.o $(BUILD)/d3d12_vkd.o $(BUILD)/cuda_vkd.o $(BUILD)/optix_vkd.o $(BUILD)/video_vkd.o \
	  $(VKD3D_ARM64)/libs/d3d12core/libvkd3d-proton-d3d12core.so.p/main.c.o \
	  $(VKD3D_ARM64)/libs/d3d12core/libvkd3d-proton-d3d12core.so.p/debug.c.o \
	  -Wl,--start-group \
	  $(VKD3D_ARM64)/libs/vkd3d/libvkd3d-proton.a \
	  $(VKD3D_ARM64)/libs/vkd3d-shader/libvkd3d-shader.a \
	  $(VKD3D_ARM64)/libs/vkd3d-common/libvkd3d_common.a \
	  $(VKD3D_ARM64)/subprojects/dxil-spirv/libdxil-spirv.a \
	  $(VKD3D_ARM64)/subprojects/dxil-spirv/libdxbc_spv_module.a \
	  $(VKD3D_ARM64)/subprojects/dxil-spirv/subprojects/dxbc-spirv/libdxbc_spv.a \
	  -Wl,--end-group \
	  -ldl -lm -lpthread -o $@

# Universal macOS libcuda.dylib (arm64 + x86_64) proxying real CUDA 13 Driver API over nv-vm
$(BUILD)/libcuda.dylib: client/libcuda_macos.c vm/nv_cuda_proto.h vm/nv_bridge_proto.h $(THUNK_ROOT)/vk_thunk_proto.h | $(BUILD)
	$(CC) -arch arm64 -O2 -Wall -Wextra -Wno-unused-function -Wno-gnu-variable-sized-type-not-at-end -dynamiclib \
	  -Ivm -I$(THUNK_ROOT) client/libcuda_macos.c -lpthread \
	  -install_name @rpath/libcuda.dylib -o $(BUILD)/libcuda_arm64.dylib
	$(CC) -arch x86_64 -O2 -Wall -Wextra -Wno-unused-function -Wno-gnu-variable-sized-type-not-at-end -dynamiclib \
	  -Ivm -I$(THUNK_ROOT) client/libcuda_macos.c -lpthread \
	  -install_name @rpath/libcuda.dylib -o $(BUILD)/libcuda_x86_64.dylib
	lipo -create $(BUILD)/libcuda_arm64.dylib $(BUILD)/libcuda_x86_64.dylib -output $@
	ln -sf libcuda.dylib $(BUILD)/libcuda.1.dylib
	codesign -f -s - $@

# Universal macOS OptiX / NVENC / NVDEC companion discovery & bridge shims
$(BUILD)/libnvoptix.dylib: client/libnvoptix_macos.c vm/nv_optix_proto.h vm/nv_cuda_proto.h | $(BUILD)
	$(CC) -arch arm64 -O2 -Wall -Wextra -dynamiclib -Ivm client/libnvoptix_macos.c -lpthread \
	  -install_name @rpath/libnvoptix.dylib -o $(BUILD)/libnvoptix_arm64.dylib
	$(CC) -arch x86_64 -O2 -Wall -Wextra -dynamiclib -Ivm client/libnvoptix_macos.c -lpthread \
	  -install_name @rpath/libnvoptix.dylib -o $(BUILD)/libnvoptix_x86_64.dylib
	lipo -create $(BUILD)/libnvoptix_arm64.dylib $(BUILD)/libnvoptix_x86_64.dylib -output $@
	ln -sf libnvoptix.dylib $(BUILD)/libnvoptix.1.dylib
	codesign -f -s - $@

$(BUILD)/libnvidia-encode.dylib: client/libnvidia_encode_macos.c vm/nv_cuda_proto.h include/ffnvcodec/nvEncodeAPI.h | $(BUILD)
	$(CC) -arch arm64 -O2 -Wall -Wextra -Wno-deprecated-declarations -dynamiclib -Ivm -Iinclude client/libnvidia_encode_macos.c -lpthread \
	  -install_name @rpath/libnvidia-encode.dylib -o $(BUILD)/libnvidia-encode_arm64.dylib
	$(CC) -arch x86_64 -O2 -Wall -Wextra -Wno-deprecated-declarations -dynamiclib -Ivm -Iinclude client/libnvidia_encode_macos.c -lpthread \
	  -install_name @rpath/libnvidia-encode.dylib -o $(BUILD)/libnvidia-encode_x86_64.dylib
	lipo -create $(BUILD)/libnvidia-encode_arm64.dylib $(BUILD)/libnvidia-encode_x86_64.dylib -output $@
	ln -sf libnvidia-encode.dylib $(BUILD)/libnvidia-encode.1.dylib
	codesign -f -s - $@

$(BUILD)/libnvcuvid.dylib: client/libnvcuvid_macos.c vm/nv_cuda_proto.h | $(BUILD)
	$(CC) -arch arm64 -O2 -Wall -Wextra -dynamiclib -Ivm -Iinclude client/libnvcuvid_macos.c -lpthread \
	  -install_name @rpath/libnvcuvid.dylib -o $(BUILD)/libnvcuvid_arm64.dylib
	$(CC) -arch x86_64 -O2 -Wall -Wextra -dynamiclib -Ivm -Iinclude client/libnvcuvid_macos.c -lpthread \
	  -install_name @rpath/libnvcuvid.dylib -o $(BUILD)/libnvcuvid_x86_64.dylib
	lipo -create $(BUILD)/libnvcuvid_arm64.dylib $(BUILD)/libnvcuvid_x86_64.dylib -output $@
	ln -sf libnvcuvid.dylib $(BUILD)/libnvcuvid.1.dylib
	codesign -f -s - $@

# Universal macOS VideoToolbox Hardware NVENC + NVDEC Plugin (preloaded via `nvgpu video <cmd>`)
$(BUILD)/libnvgpu_videotoolbox.dylib: client/libnvgpu_videotoolbox.cpp vm/nv_cuda_proto.h | $(BUILD)
	$(CC)++ -std=c++17 -arch arm64 -O2 -Wall -Wextra -dynamiclib -Ivm \
	  client/libnvgpu_videotoolbox.cpp \
	  -framework CoreFoundation -framework CoreMedia -framework CoreVideo -framework VideoToolbox \
	  -Wl,-U,_VTRegisterVideoEncoderWithInfo -Wl,-U,_VTEncoderSessionEmitEncodedFrame \
	  -Wl,-U,_VTEncoderSessionSetPixelBufferAttributes -Wl,-U,_VTVideoEncoderGetClassID \
	  -Wl,-U,_VTRegisterVideoDecoder -Wl,-U,_VTDecoderSessionGetPixelBufferPool \
	  -Wl,-U,_VTDecoderSessionSetPixelBufferAttributes -Wl,-U,_VTDecoderSessionEmitDecodedFrame \
	  -Wl,-U,_VTVideoDecoderGetClassID -Wl,-U,_CMDerivedObjectCreate -Wl,-U,_CMBaseObjectGetDerivedStorage \
	  -lpthread -install_name @rpath/libnvgpu_videotoolbox.dylib -o $(BUILD)/libnvgpu_videotoolbox_arm64.dylib
	$(CC)++ -std=c++17 -arch x86_64 -O2 -Wall -Wextra -dynamiclib -Ivm \
	  client/libnvgpu_videotoolbox.cpp \
	  -framework CoreFoundation -framework CoreMedia -framework CoreVideo -framework VideoToolbox \
	  -Wl,-U,_VTRegisterVideoEncoderWithInfo -Wl,-U,_VTEncoderSessionEmitEncodedFrame \
	  -Wl,-U,_VTEncoderSessionSetPixelBufferAttributes -Wl,-U,_VTVideoEncoderGetClassID \
	  -Wl,-U,_VTRegisterVideoDecoder -Wl,-U,_VTDecoderSessionGetPixelBufferPool \
	  -Wl,-U,_VTDecoderSessionSetPixelBufferAttributes -Wl,-U,_VTDecoderSessionEmitDecodedFrame \
	  -Wl,-U,_VTVideoDecoderGetClassID -Wl,-U,_CMDerivedObjectCreate -Wl,-U,_CMBaseObjectGetDerivedStorage \
	  -lpthread -install_name @rpath/libnvgpu_videotoolbox.dylib -o $(BUILD)/libnvgpu_videotoolbox_x86_64.dylib
	lipo -create $(BUILD)/libnvgpu_videotoolbox_arm64.dylib $(BUILD)/libnvgpu_videotoolbox_x86_64.dylib -output $@
	codesign -f -s - $@

$(BUILD)/test_libcuda_p4_arm64: tests/test_libcuda_roadmap.c $(BUILD)/libcuda.dylib $(BUILD)/libnvoptix.dylib $(BUILD)/libnvidia-encode.dylib $(BUILD)/libnvcuvid.dylib | $(BUILD)
	$(CC) -arch arm64 -O2 -Wall -Wextra tests/test_libcuda_roadmap.c \
	  -L$(BUILD) -lcuda -Wl,-rpath,@executable_path -lm -o $@
	codesign -f -s - $@

$(BUILD)/test_libcuda_p4_x86_64: tests/test_libcuda_roadmap.c $(BUILD)/libcuda.dylib $(BUILD)/libnvoptix.dylib $(BUILD)/libnvidia-encode.dylib $(BUILD)/libnvcuvid.dylib | $(BUILD)
	$(CC) -arch x86_64 -O2 -Wall -Wextra tests/test_libcuda_roadmap.c \
	  -L$(BUILD) -lcuda -Wl,-rpath,@executable_path -lm -o $@
	codesign -f -s - $@

$(BUILD)/test_optix_rt_arm64: tests/test_optix_rt.c vm/nv_optix_proto.h $(BUILD)/libcuda.dylib $(BUILD)/libnvoptix.dylib | $(BUILD)
	$(CC) -arch arm64 -O2 -Wall -Wextra -Ivm tests/test_optix_rt.c \
	  -L$(BUILD) -lcuda -Wl,-rpath,@executable_path -lm -o $@
	codesign -f -s - $@

$(BUILD)/test_optix_rt_x86_64: tests/test_optix_rt.c vm/nv_optix_proto.h $(BUILD)/libcuda.dylib $(BUILD)/libnvoptix.dylib | $(BUILD)
	$(CC) -arch x86_64 -O2 -Wall -Wextra -Ivm tests/test_optix_rt.c \
	  -L$(BUILD) -lcuda -Wl,-rpath,@executable_path -lm -o $@
	codesign -f -s - $@

$(BUILD)/m3_shaders.h: vm/gen_m3_shaders.py | $(BUILD)
	python3 vm/gen_m3_shaders.py $@

$(BUILD)/test_m2_gpu: vm/test_m2_gpu.c | $(BUILD)
	$(ZIG) cc -target aarch64-linux-gnu.2.36 -O2 $< -ldl -lpthread -o $@

$(BUILD)/test_m3_vk_linux: vm/test_m3_vk.c $(BUILD)/m3_shaders.h | $(BUILD)
	$(ZIG) cc -target aarch64-linux-gnu.2.36 -O2 -Wall -Wextra \
	  -I$(VK_INC) -I$(BUILD) vm/test_m3_vk.c -ldl -lm -lpthread -o $@

$(BUILD)/test_m3_vk_macos: vm/test_m3_vk.c $(BUILD)/m3_shaders.h | $(BUILD)
	$(CC) -arch arm64 -O2 -Wall -Wextra \
	  -I$(VK_INC) -I$(BUILD) vm/test_m3_vk.c -ldl -lm -lpthread -o $@

$(BUILD)/initrd_gpu.cpio: $(BUILD)/test_m2_gpu vm/build_initrd.py linux-guest/modules/nvidia.ko
	python3 vm/build_initrd.py --gpu

$(BUILD)/nv_vm_gpu.dtb: $(BUILD)/initrd_gpu.cpio vm/gen_dtb.py
	python3 vm/gen_dtb.py $(BUILD)/initrd_gpu.cpio $@ --gpu

$(BUILD)/initrd_m3.cpio: $(BUILD)/test_m2_gpu $(BUILD)/test_m3_vk_linux vm/build_initrd.py linux-guest/modules/nvidia.ko
	python3 vm/build_initrd.py --gpu --m3 && mv $(BUILD)/initrd_gpu.cpio $@

$(BUILD)/nv_vm_m3.dtb: $(BUILD)/initrd_m3.cpio vm/gen_dtb.py
	python3 vm/gen_dtb.py $(BUILD)/initrd_m3.cpio $@ --gpu

$(BUILD)/initrd_vkd.cpio: $(BUILD)/nvidia-vkd $(BUILD)/nvgpu-guestd vm/build_initrd.py linux-guest/modules/nvidia.ko linux-guest/modules/nvbridge.ko
	python3 vm/build_initrd.py --daemon

$(BUILD)/nv_vm_vkd.dtb: $(BUILD)/initrd_vkd.cpio vm/gen_dtb.py
	python3 vm/gen_dtb.py $(BUILD)/initrd_vkd.cpio $@ --gpu

test-gpu: $(BUILD)/nv-vm $(BUILD)/nv_vm_gpu.dtb $(BUILD)/initrd_gpu.cpio
	./$(BUILD)/nv-vm linux-guest/kernel/Image $(BUILD)/nv_vm_gpu.dtb $(BUILD)/initrd_gpu.cpio --gpu

test-m3: $(BUILD)/nv-vm $(BUILD)/nv_vm_m3.dtb $(BUILD)/initrd_m3.cpio
	./$(BUILD)/nv-vm linux-guest/kernel/Image $(BUILD)/nv_vm_m3.dtb $(BUILD)/initrd_m3.cpio --gpu

daemon-assets: $(BUILD)/nv-vm $(BUILD)/nvgpu-exec $(BUILD)/nvgpu-guestd $(BUILD)/nvidia-vkd $(BUILD)/libcuda.dylib $(BUILD)/libnvoptix.dylib $(BUILD)/libnvidia-encode.dylib $(BUILD)/libnvcuvid.dylib $(BUILD)/libnvgpu_videotoolbox.dylib $(BUILD)/nv_vm_vkd.dtb $(BUILD)/initrd_vkd.cpio

clean:
	rm -rf $(BUILD)

.PHONY: all daemon-assets test-gpu test-m3 clean
