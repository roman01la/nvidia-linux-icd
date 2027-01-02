#!/usr/bin/env python3
"""Build a self-contained initramfs containing Debian glibc, busybox,
unmodified NVIDIA 620.85.02 ARM64 Vulkan/CUDA libraries, and either:
  - --daemon (default): nvidia.ko + nvidia-uvm.ko + nvbridge.ko + nvidia-vkd
  - --gpu    (M2/M3):   nvidia.ko + gsp_ga10x.bin firmware + test_m2_gpu / test_m3_vk"""
import os
import stat
import sys
from pathlib import Path

PROJ      = Path(__file__).resolve().parent.parent
ROOTFS    = PROJ / "linux-guest" / "rootfs"
VENDOR    = PROJ / "vendor" / "nv620"
MODULES   = PROJ / "linux-guest" / "modules"
FIRMWARE  = PROJ / "linux-guest" / "firmware"
GUEST_M2  = PROJ / "build" / "test_m2_gpu"
GUEST_M3  = PROJ / "build" / "test_m3_vk_linux"
GUEST_D3D12 = PROJ / "build" / "test_vkd3d_guest.stripped"
GUEST_VKD = PROJ / "build" / "nvidia-vkd"
GUEST_COMPUTED = PROJ / "build" / "nvgpu-guestd"

INIT_M2_GPU = b"""#!/bin/sh
export PATH=/bin:/usr/bin:/sbin:/usr/sbin
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:/lib/aarch64-linux-gnu
/bin/busybox mount -t proc proc /proc
/bin/busybox mount -t sysfs sysfs /sys
/bin/busybox mount -t devtmpfs devtmpfs /dev 2>/dev/null || true
/bin/busybox mkdir -p /tmp /dev/shm
/bin/busybox mount -t tmpfs tmpfs /dev/shm 2>/dev/null || true

echo "[init] PCI devices:"
for d in /sys/bus/pci/devices/*; do
    if [ -e "$d/vendor" ]; then
        echo "  $d: $(/bin/busybox cat $d/vendor):$(/bin/busybox cat $d/device) irq=$(/bin/busybox cat $d/irq)"
    fi
done

# Load kernel dependencies (if any) then real open-gpu-kernel-modules nvidia.ko
for dep in /lib/modules/deps/*.ko; do
    if [ -f "$dep" ]; then
        echo "[init] insmod $dep"
        /bin/busybox insmod "$dep" || echo "[init] WARN: insmod $dep failed"
    fi
done

echo "[init] Loading open-gpu-kernel-modules 620.85.02 nvidia.ko ..."
/bin/busybox insmod /lib/modules/nvidia.ko NVreg_OpenRmEnableUnsupportedGpus=1 NVreg_EnableGpuFirmware=1 NVreg_EnablePCIERelaxedOrderingMode=1
RC_INS=$?
echo "[init] insmod nvidia.ko -> RC=$RC_INS"

# Ensure /dev/nvidiactl and /dev/nvidia0 char nodes exist
[ -e /dev/nvidiactl ] || /bin/busybox mknod -m 666 /dev/nvidiactl c 195 255
[ -e /dev/nvidia0 ]   || /bin/busybox mknod -m 666 /dev/nvidia0   c 195 0

if [ -f /proc/driver/nvidia/version ]; then
    echo "[init] /proc/driver/nvidia/version:"
    /bin/busybox cat /proc/driver/nvidia/version
fi
if [ -f /proc/driver/nvidia/gpus/0000:00:01.0/information ]; then
    echo "[init] /proc/driver/nvidia/gpus/0000:00:01.0/information:"
    /bin/busybox cat /proc/driver/nvidia/gpus/0000:00:01.0/information
fi

RC=1
if [ "$RC_INS" = "0" ]; then
    echo "[init] Online CPUs: $(/bin/busybox grep -c '^processor' /proc/cpuinfo), MemTotal: $(/bin/busybox grep '^MemTotal' /proc/meminfo)"
    echo "[init] PCI 0000:00:01.0 resource:"
    /bin/busybox head -n 6 /sys/bus/pci/devices/0000:00:01.0/resource 2>/dev/null || true
    if [ -x /bin/test_vkd3d_guest ]; then
        /bin/busybox insmod /lib/modules/nvbridge.ko 2>/dev/null || true
        if [ -f /lib/modules/nvidia-uvm.ko ]; then
            /bin/busybox insmod /lib/modules/nvidia-uvm.ko || true
            UVM_MAJ=""
            while read -r _maj _name; do
                if [ "$_name" = "nvidia-uvm" ]; then
                    UVM_MAJ="$_maj"
                    break
                fi
            done < /proc/devices
            if [ -n "$UVM_MAJ" ]; then
                [ -c /dev/nvidia-uvm ]       || { /bin/busybox rm -f /dev/nvidia-uvm;       /bin/busybox mknod -m 666 /dev/nvidia-uvm       c "$UVM_MAJ" 0; }
                [ -c /dev/nvidia-uvm-tools ] || { /bin/busybox rm -f /dev/nvidia-uvm-tools; /bin/busybox mknod -m 666 /dev/nvidia-uvm-tools c "$UVM_MAJ" 1; }
                /bin/busybox chmod 666 /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidiactl /dev/nvidia0 2>/dev/null || true
            fi
        fi
        export VKD3D_DEBUG=info
        /bin/test_vkd3d_guest
        RC=$?
        /bin/busybox rmmod nvidia-uvm 2>/dev/null || true
    elif [ -x /bin/test_m3_vk ]; then
        /bin/test_m3_vk
        RC=$?
    else
        /bin/test_m2_gpu
        RC=$?
    fi
fi
echo "[init] GPU guest test exited with RC=$RC"

# Cleanly unload nvidia.ko so GSP-RM halts before DART RAM teardown
/bin/busybox rmmod nvidia 2>/dev/null || true
/bin/busybox sync
/bin/busybox poweroff -f
"""

INIT_VKD_DAEMON = b"""#!/bin/sh
export PATH=/bin:/usr/bin:/sbin:/usr/sbin
export LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu:/lib/aarch64-linux-gnu
export __GL_SHADER_DISK_CACHE=1
export __GL_SHADER_DISK_CACHE_SIZE=1073741824
export __GL_SHADER_DISK_CACHE_SKIP_CLEANUP=1
export __GL_SHADER_DISK_CACHE_PATH=/tmp/nv_glcache
export MALLOC_ARENA_MAX=2
/bin/busybox mount -t proc proc /proc
/bin/busybox mount -t sysfs sysfs /sys
/bin/busybox mount -t devtmpfs devtmpfs /dev 2>/dev/null || true
/bin/busybox mkdir -p /tmp /tmp/nv_glcache /tmp/nv_optixcache /dev/shm /dev/pts /opt/nvgpu /mnt/host /root /run /var/tmp
/bin/busybox mount -t tmpfs tmpfs /dev/shm 2>/dev/null || true
/bin/busybox mount -t devpts devpts /dev/pts 2>/dev/null || true

# Install standard POSIX utility symlinks (ls, tar, gzip, find, env, ip, etc.)
/bin/busybox --install -s /bin 2>/dev/null || true
/bin/busybox ln -sf /bin/busybox /usr/bin/env 2>/dev/null || true
/bin/busybox ip link set lo up 2>/dev/null || /bin/busybox ifconfig lo 127.0.0.1 up 2>/dev/null || true
/bin/busybox hostname nvgpu-vm 2>/dev/null || true

/bin/busybox insmod /lib/modules/nvbridge.ko
for dep in /lib/modules/deps/*.ko; do
    [ -f "$dep" ] && /bin/busybox insmod "$dep"
done
/bin/busybox insmod /lib/modules/nvidia.ko NVreg_OpenRmEnableUnsupportedGpus=1 NVreg_EnableGpuFirmware=1 NVreg_EnablePCIERelaxedOrderingMode=1
RC_INS=$?
[ -e /dev/nvidiactl ] || /bin/busybox mknod -m 666 /dev/nvidiactl c 195 255
[ -e /dev/nvidia0 ]   || /bin/busybox mknod -m 666 /dev/nvidia0   c 195 0
if [ "$RC_INS" = "0" ] && [ -f /lib/modules/nvidia-uvm.ko ]; then
    /bin/busybox insmod /lib/modules/nvidia-uvm.ko || echo "[init] WARN: insmod nvidia-uvm.ko failed"
    UVM_MAJ=""
    while read -r _maj _name; do
        if [ "$_name" = "nvidia-uvm" ]; then
            UVM_MAJ="$_maj"
            break
        fi
    done < /proc/devices
    if [ -n "$UVM_MAJ" ]; then
        [ -c /dev/nvidia-uvm ]       || { /bin/busybox rm -f /dev/nvidia-uvm;       /bin/busybox mknod -m 666 /dev/nvidia-uvm       c "$UVM_MAJ" 0; }
        [ -c /dev/nvidia-uvm-tools ] || { /bin/busybox rm -f /dev/nvidia-uvm-tools; /bin/busybox mknod -m 666 /dev/nvidia-uvm-tools c "$UVM_MAJ" 1; }
        /bin/busybox chmod 666 /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidiactl /dev/nvidia0 2>/dev/null || true
        echo "[init] nvidia-uvm ready (major=$UVM_MAJ)"
    fi
fi
if [ "$RC_INS" = "0" ] && [ -f /lib/modules/nvidia-modeset.ko ]; then
    /bin/busybox insmod /lib/modules/nvidia-modeset.ko || echo "[init] WARN: insmod nvidia-modeset.ko failed"
    [ -e /dev/nvidia-modeset ] || /bin/busybox mknod -m 666 /dev/nvidia-modeset c 195 254
fi

# Compute mode: load virtio-blk + ext4 if compute disk or virtio-console is attached
if [ -d /lib/modules/compute ] && [ -e /sys/bus/pci/devices/0000:00:02.0 ]; then
    for mod in /lib/modules/compute/*.ko; do
        [ -f "$mod" ] && /bin/busybox insmod "$mod" 2>/dev/null || true
    done
    # Wait briefly for /dev/vda device node
    for i in 1 2 3 4 5 6 7 8 9 10; do
        [ -b /dev/vda ] && break
        /bin/busybox usleep 50000 2>/dev/null || /bin/busybox sleep 1
    done
    if [ -b /dev/vda ]; then
        if /bin/busybox mount -t ext4 -o noatime /dev/vda /opt/nvgpu; then
            /bin/busybox mkdir -p /opt/nvgpu/bin /opt/nvgpu/lib /opt/nvgpu/tmp \
                /opt/nvgpu/cache/hf /opt/nvgpu/cache/torch /opt/nvgpu/cache/triton \
                /opt/nvgpu/cache/uv /opt/nvgpu/cache/pip
            echo "[init] Mounted /dev/vda (ext4) at /opt/nvgpu"
        else
            echo "[init] WARN: mount /dev/vda /opt/nvgpu failed"
        fi
    fi
fi

# Mount host directory over virtio-fs if PCI 00:03.0 is present
if [ -e /sys/bus/pci/devices/0000:00:03.0 ]; then
    if /bin/busybox mount -t virtiofs hosthome /mnt/host 2>/dev/null; then
        echo "[init] Mounted virtiofs 'hosthome' at /mnt/host"
    else
        echo "[init] WARN: mount -t virtiofs hosthome /mnt/host failed"
    fi
fi

# Reclaim ~160 MiB of DART RAM from loaded firmware & module copies in ramfs
/bin/busybox rm -rf /lib/firmware/nvidia /lib/modules

echo "[init] Online CPUs: $(/bin/busybox grep -c '^processor' /proc/cpuinfo), $(/bin/busybox grep '^MemTotal' /proc/meminfo), $(/bin/busybox grep '^MemAvailable' /proc/meminfo), $(/bin/busybox grep '^CmaFree' /proc/meminfo)"
echo "[init] CPU $(/bin/busybox grep -m1 '^Features' /proc/cpuinfo)"

GUESTD_PID=""
if [ -x /bin/nvgpu-guestd ] && [ -e /dev/hvc0 ]; then
    /bin/nvgpu-guestd &
    GUESTD_PID=$!
    echo "[init] Started nvgpu-guestd (pid=$GUESTD_PID)"
fi

RC=1
if [ "$RC_INS" = "0" ]; then
    /bin/nvidia-vkd
    RC=$?
fi
echo "[init] nvidia-vkd exited with RC=$RC"

if [ -n "$GUESTD_PID" ]; then
    /bin/busybox kill -TERM "$GUESTD_PID" 2>/dev/null || true
    wait "$GUESTD_PID" 2>/dev/null || true
fi
/bin/busybox sync
/bin/busybox umount /opt/nvgpu 2>/dev/null || true
/bin/busybox umount /mnt/host 2>/dev/null || true
/bin/busybox rmmod nvidia-modeset 2>/dev/null || true
/bin/busybox rmmod nvidia-uvm 2>/dev/null || true
/bin/busybox rmmod nvidia 2>/dev/null || true
/bin/busybox rmmod nvbridge 2>/dev/null || true
/bin/busybox sync
/bin/busybox poweroff -f
"""

def pad4(n: int) -> int:
    return (4 - (n % 4)) % 4

class CpioBuilder:
    def __init__(self, out_path: Path):
        self.f = out_path.open("wb")
        self.ino = 1
        self.seen = set()

    def _write_entry(self, name: str, mode: int, data: bytes = b"", rdev_maj: int = 0, rdev_min: int = 0):
        name = name.lstrip("/")
        if not name or name in self.seen:
            return
        self.seen.add(name)
        name_b = name.encode("utf-8") + b"\x00"
        nlink = 2 if stat.S_ISDIR(mode) else 1
        hdr = (
            f"070701"
            f"{self.ino:08x}"
            f"{mode:08x}"
            f"{0:08x}{0:08x}"
            f"{nlink:08x}"
            f"{0:08x}"
            f"{len(data):08x}"
            f"{0:08x}{0:08x}"
            f"{rdev_maj:08x}{rdev_min:08x}"
            f"{len(name_b):08x}"
            f"{0:08x}"
        ).encode("ascii")
        self.ino += 1
        self.f.write(hdr)
        self.f.write(name_b)
        self.f.write(b"\x00" * pad4(len(hdr) + len(name_b)))
        if data:
            self.f.write(data)
            self.f.write(b"\x00" * pad4(len(data)))

    def ensure_dirs(self, path: str):
        parts = path.strip("/").split("/")
        cur = ""
        for p in parts:
            if not p:
                continue
            cur = f"{cur}/{p}" if cur else p
            self._write_entry(cur, stat.S_IFDIR | 0o755)

    def add_dir(self, path: str, mode: int = 0o755):
        self.ensure_dirs(path)

    def add_file(self, path: str, data: bytes, mode: int = 0o644):
        parent = str(Path(path).parent)
        if parent not in (".", "/"):
            self.ensure_dirs(parent)
        self._write_entry(path, stat.S_IFREG | mode, data)

    def add_symlink(self, path: str, target: str):
        parent = str(Path(path).parent)
        if parent not in (".", "/"):
            self.ensure_dirs(parent)
        self._write_entry(path, stat.S_IFLNK | 0o777, target.encode("utf-8"))

    def add_tree(self, src_root: Path):
        for dirpath, dirnames, filenames in os.walk(src_root):
            rel_dir = Path(dirpath).relative_to(src_root)
            if str(rel_dir) != ".":
                parts = rel_dir.parts
                if any(x in parts for x in ("doc", "man", "locale", "gconv", "lintian", "bug", "menu")):
                    dirnames[:] = []
                    continue
                self.add_dir(str(rel_dir))
            for fn in filenames:
                fp = Path(dirpath) / fn
                rel = str(fp.relative_to(src_root))
                st = os.lstat(fp)
                if stat.S_ISLNK(st.st_mode):
                    self.add_symlink(rel, os.readlink(fp))
                elif stat.S_ISREG(st.st_mode):
                    mode = st.st_mode & 0o777
                    self.add_file(rel, fp.read_bytes(), mode)

    def finish(self):
        self._write_entry("TRAILER!!!", 0)
        self.f.close()

def main():
    gpu_mode = ("--gpu" in sys.argv[1:])
    daemon_mode = ("--daemon" in sys.argv[1:])
    d3d12_test = ("--d3d12-test" in sys.argv[1:])
    if not gpu_mode and not d3d12_test:
        daemon_mode = True
    gpu_mode = True
    out_cpio = PROJ / "build" / ("initrd_vkd.cpio" if daemon_mode else "initrd_gpu.cpio")
    out_cpio.parent.mkdir(parents=True, exist_ok=True)
    cb = CpioBuilder(out_cpio)

    for d in ("bin", "sbin", "dev", "proc", "sys", "tmp", "lib", "lib/aarch64-linux-gnu",
              "lib/modules", "lib/modules/deps", "lib/modules/compute",
              "lib/firmware/nvidia/620.85.02",
              "usr", "usr/bin", "usr/lib", "usr/lib/aarch64-linux-gnu", "etc"):
        cb.add_dir(d)

    cb.add_file("etc/hosts", b"127.0.0.1 localhost nvgpu-vm\n::1 localhost\n", 0o644)
    cb.add_file("etc/passwd", b"root:x:0:0:root:/root:/bin/sh\n", 0o644)
    cb.add_file("etc/group", b"root:x:0:\n", 0o644)
    cb.add_file("etc/nsswitch.conf", b"passwd: files\ngroup: files\nhosts: files dns\n", 0o644)
    cb.add_file("sbin/ldconfig", b"""#!/bin/sh
if [ "$1" = "-p" ]; then
    echo "libs in cache:"
    for d in /usr/lib/aarch64-linux-gnu /lib/aarch64-linux-gnu /opt/nvgpu/lib; do
        [ -d "$d" ] || continue
        for f in "$d"/*.so*; do
            [ -e "$f" ] || continue
            b=$(/bin/busybox basename "$f")
            printf '\\t%s (libc6,AArch64) => %s\\n' "$b" "$f"
        done
    done
fi
exit 0
""", 0o755)

    cb.add_tree(ROOTFS)

    if (ROOTFS / "bin" / "busybox").exists():
        cb.add_symlink("bin/sh", "busybox")
    elif (ROOTFS / "usr" / "bin" / "busybox").exists():
        cb.add_symlink("bin/busybox", "/usr/bin/busybox")
        cb.add_symlink("bin/sh", "/usr/bin/busybox")

    if (ROOTFS / "lib" / "aarch64-linux-gnu" / "ld-linux-aarch64.so.1").exists():
        cb.add_symlink("lib/ld-linux-aarch64.so.1", "aarch64-linux-gnu/ld-linux-aarch64.so.1")
    elif (ROOTFS / "usr" / "lib" / "aarch64-linux-gnu" / "ld-linux-aarch64.so.1").exists():
        cb.add_symlink("lib/ld-linux-aarch64.so.1", "/usr/lib/aarch64-linux-gnu/ld-linux-aarch64.so.1")

    # Add all unmodified NVIDIA 620.85.02 ARM64 libraries + GLVND EGL vendor JSON
    nv_libs = sorted(p for p in VENDOR.iterdir() if ".so" in p.name)
    for so in nv_libs:
        if not (daemon_mode or d3d12_test) and (so.name.startswith("libcuda") or "ptxjitcompiler" in so.name):
            continue
        cb.add_file(f"usr/lib/aarch64-linux-gnu/{so.name}", so.read_bytes(), 0o755)
    cb.add_symlink("usr/lib/aarch64-linux-gnu/libGLX_nvidia.so.0", "libGLX_nvidia.so.620.85.02")
    cb.add_symlink("usr/lib/aarch64-linux-gnu/libEGL_nvidia.so.0", "libEGL_nvidia.so.620.85.02")
    cb.add_symlink("usr/lib/aarch64-linux-gnu/libEGL.so.1", "libEGL.so.1.1.0")
    if (VENDOR / "libEGL.so.1.1.0").exists():
        cb.add_symlink("usr/lib/aarch64-linux-gnu/libEGL.so", "libEGL.so.1")
    if (VENDOR / "libOpenGL.so.0").exists():
        cb.add_symlink("usr/lib/aarch64-linux-gnu/libOpenGL.so", "libOpenGL.so.0")
    if (VENDOR / "libGLX.so.0").exists():
        cb.add_symlink("usr/lib/aarch64-linux-gnu/libGLX.so", "libGLX.so.0")
    if (VENDOR / "libGL.so.1.7.0").exists():
        cb.add_symlink("usr/lib/aarch64-linux-gnu/libGL.so.1", "libGL.so.1.7.0")
        cb.add_symlink("usr/lib/aarch64-linux-gnu/libGL.so", "libGL.so.1")
    if (daemon_mode or d3d12_test) and (VENDOR / "libcuda.so.620.85.02").exists():
        cb.add_symlink("usr/lib/aarch64-linux-gnu/libcuda.so.1", "libcuda.so.620.85.02")
        cb.add_symlink("usr/lib/aarch64-linux-gnu/libcuda.so", "libcuda.so.1")
    if (daemon_mode or d3d12_test) and (VENDOR / "libnvidia-ptxjitcompiler.so.620.85.02").exists():
        cb.add_symlink("usr/lib/aarch64-linux-gnu/libnvidia-ptxjitcompiler.so.1", "libnvidia-ptxjitcompiler.so.620.85.02")
    if daemon_mode and (VENDOR / "libnvidia-ml.so.620.85.02").exists():
        cb.add_symlink("usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1", "libnvidia-ml.so.620.85.02")

    # Optional OptiX & hardware media (NVENC / NVDEC / OpticalFlow / RTcore) guest libraries
    if daemon_mode or d3d12_test:
        for base in ("libnvoptix", "libnvidia-encode", "libnvcuvid", "libnvidia-opticalflow", "libnvidia-rtcore"):
            matches = sorted(
                p.name for p in nv_libs
                if p.name == f"{base}.so" or p.name.startswith(f"{base}.so.")
            )
            if not matches:
                continue
            # Prefer a versioned file (e.g. libnvoptix.so.620.85.02) as the symlink target
            versioned = [m for m in matches if m not in (f"{base}.so", f"{base}.so.1")]
            soname1 = f"{base}.so.1"
            soname0 = f"{base}.so"
            target1 = versioned[-1] if versioned else matches[-1]
            if soname1 not in matches and target1 != soname1:
                cb.add_symlink(f"usr/lib/aarch64-linux-gnu/{soname1}", target1)
            if soname0 not in matches:
                cb.add_symlink(f"usr/lib/aarch64-linux-gnu/{soname0}",
                               soname1 if (soname1 in matches or target1 != soname0) else target1)

    if (daemon_mode or d3d12_test) and (VENDOR / "nvoptix.bin").exists():
        cb.add_file("usr/share/nvidia/nvoptix.bin",
                    (VENDOR / "nvoptix.bin").read_bytes(), 0o644)

    if (VENDOR / "nvidia_icd.json").exists():
        icd_bytes = (VENDOR / "nvidia_icd.json").read_bytes()
        cb.add_file("etc/vulkan/icd.d/nvidia_icd.json", icd_bytes, 0o644)
        cb.add_file("usr/share/vulkan/icd.d/nvidia_icd.json", icd_bytes, 0o644)

    if (VENDOR / "10_nvidia.json").exists():
        cb.add_file("usr/share/glvnd/egl_vendor.d/10_nvidia.json",
                    (VENDOR / "10_nvidia.json").read_bytes(), 0o644)

    if gpu_mode:
        kos = ("nvbridge.ko", "nvidia.ko", "nvidia-uvm.ko", "nvidia-modeset.ko") if (daemon_mode or d3d12_test) else ("nvbridge.ko", "nvidia.ko", "nvidia-modeset.ko")
        for ko in kos:
            p = MODULES / ko
            if p.exists():
                cb.add_file(f"lib/modules/{ko}", p.read_bytes(), 0o644)
        deps_dir = MODULES / "deps"
        if deps_dir.exists():
            for dep in sorted(deps_dir.glob("*.ko")):
                cb.add_file(f"lib/modules/deps/{dep.name}", dep.read_bytes(), 0o644)
        compute_dir = MODULES / "compute"
        if daemon_mode and compute_dir.exists():
            for cm in sorted(compute_dir.glob("*.ko")):
                cb.add_file(f"lib/modules/compute/{cm.name}", cm.read_bytes(), 0o644)
        for fw in ("gsp_ga10x.bin", "ucodes_ga10x.bin"):
            fp = FIRMWARE / fw
            if fp.exists():
                cb.add_file(f"lib/firmware/nvidia/620.85.02/{fw}", fp.read_bytes(), 0o644)
        if daemon_mode:
            cb.add_file("bin/nvidia-vkd", GUEST_VKD.read_bytes(), 0o755)
            if GUEST_COMPUTED.exists():
                cb.add_file("bin/nvgpu-guestd", GUEST_COMPUTED.read_bytes(), 0o755)
            cb.add_file("init", INIT_VKD_DAEMON, 0o755)
        else:
            cb.add_file("bin/test_m2_gpu", GUEST_M2.read_bytes(), 0o755)
            if ("--d3d12-test" in sys.argv[1:]) and GUEST_D3D12.exists():
                cb.add_file("bin/test_vkd3d_guest", GUEST_D3D12.read_bytes(), 0o755)
            elif ("--m3" in sys.argv[1:]) and GUEST_M3.exists():
                cb.add_file("bin/test_m3_vk", GUEST_M3.read_bytes(), 0o755)
            cb.add_file("init", INIT_M2_GPU, 0o755)

    cb.finish()
    raw_sz = out_cpio.stat().st_size
    if daemon_mode or d3d12_test:
        import subprocess
        zst_tmp = out_cpio.with_suffix(".cpio.zst")
        subprocess.run(["zstd", "-1", "-f", "-q", "-T0", str(out_cpio), "-o", str(zst_tmp)], check=True)
        zst_tmp.replace(out_cpio)
        print(f"[build_initrd] Wrote {out_cpio} ({out_cpio.stat().st_size / (1024*1024):.2f} MiB zstd, raw={raw_sz / (1024*1024):.2f} MiB, gpu={gpu_mode})")
    else:
        print(f"[build_initrd] Wrote {out_cpio} ({raw_sz / (1024*1024):.2f} MiB, gpu={gpu_mode})")

if __name__ == "__main__":
    main()
