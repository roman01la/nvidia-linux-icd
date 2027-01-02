#!/usr/bin/env python3
"""Bootstrap the persistent /opt/nvgpu compute rootfs inside nv-vm:
  1. Ensures sparse ext4 image exists (default 64 GiB at ~/Library/Application Support/NVGPU/compute-rootfs.ext4)
  2. Downloads static Linux aarch64 `uv` and self-contained `zig` C compiler (for Triton JIT)
     into a host staging folder under $HOME and installs them into /opt/nvgpu inside the running VM
  3. Runs `uv python install 3.12`, creates `/opt/nvgpu/venv`, and installs PyTorch CUDA 13.0 + Triton
     using the guest's built-in virtio-console HTTPS proxy (127.0.0.1:18080)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

UV_URL = "https://github.com/astral-sh/uv/releases/latest/download/uv-aarch64-unknown-linux-musl.tar.gz"
ZIG_INDEX = "https://ziglang.org/download/index.json"
PYTORCH_INDEX = "https://download.pytorch.org/whl/cu130"


def find_mkfs_ext4() -> str:
    for cand in (
        shutil.which("mkfs.ext4"),
        shutil.which("mke2fs"),
        "/opt/homebrew/opt/e2fsprogs/sbin/mkfs.ext4",
        "/usr/local/opt/e2fsprogs/sbin/mkfs.ext4",
    ):
        if cand and os.path.isfile(cand):
            return cand
    raise SystemExit("mkfs.ext4 not found. Install e2fsprogs (`brew install e2fsprogs`).")


def ensure_disk(disk_path: Path, size_gb: int) -> None:
    if disk_path.exists():
        print(f"[compute-bootstrap] Using existing compute disk: {disk_path}")
        return
    disk_path.parent.mkdir(parents=True, exist_ok=True)
    mkfs = find_mkfs_ext4()
    print(f"[compute-bootstrap] Creating sparse {size_gb} GiB ext4 image at {disk_path} ...")
    with open(disk_path, "wb") as f:
        f.truncate(size_gb * (1024 ** 3))
    cmd = [mkfs, "-F", "-m", "1", "-L", "nvgpu-compute", str(disk_path)]
    if os.path.basename(mkfs) == "mke2fs":
        cmd = [mkfs, "-t", "ext4", "-F", "-m", "1", "-L", "nvgpu-compute", str(disk_path)]
    subprocess.run(cmd, check=True)


def run_guest(nvgpu_exec: Path, sock: str, cmd: list[str], cwd: str = "/opt/nvgpu") -> None:
    full = [str(nvgpu_exec), "--sock", sock, "-T", "--cwd", cwd, "--"] + cmd
    subprocess.run(full, check=True)


def download_file(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 1024:
        print(f"[compute-bootstrap] Reusing cached {dst.name}")
        return
    print(f"[compute-bootstrap] Downloading {url} ...")
    subprocess.run(["curl", "-fSL", "--retry", "3", "-o", str(dst), url], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exec-bin", type=Path,
                    default=Path(__file__).resolve().parent.parent / "build" / "nvgpu-exec")
    ap.add_argument("--sock", default="/tmp/nvgpu_compute.sock")
    ap.add_argument("--disk", type=Path,
                    default=Path.home() / "Library/Application Support/NVGPU/compute-rootfs.ext4")
    ap.add_argument("--disk-gb", type=int, default=64)
    ap.add_argument("--disk-only", action="store_true", help="Only create sparse ext4 image and exit")
    ap.add_argument("--skip-torch", action="store_true")
    ap.add_argument("--extra-pkg", action="append", default=[])
    args = ap.parse_args()

    ensure_disk(args.disk, args.disk_gb)
    if args.disk_only:
        return

    # Verify guest is online
    subprocess.run([str(args.exec_bin), "--sock", args.sock, "--status"], check=True)

    # Stage uv (static musl aarch64) and zig (self-contained C compiler for Triton JIT)
    # under $HOME/.cache/nvgpu-bootstrap so the guest reads them over virtio-fs directly!
    stage = Path.home() / ".cache" / "nvgpu-bootstrap"
    stage.mkdir(parents=True, exist_ok=True)
    uv_tar = stage / "uv-aarch64-unknown-linux-musl.tar.gz"
    download_file(UV_URL, uv_tar)

    with urllib.request.urlopen(ZIG_INDEX, timeout=15) as r:
        zig_idx = json.load(r)
    zig_ver = next(k for k in zig_idx if k != "master")
    zig_url = zig_idx[zig_ver]["aarch64-linux"]["tarball"]
    zig_tar = stage / os.path.basename(zig_url)
    download_file(zig_url, zig_tar)

    print("[compute-bootstrap] Installing uv & zig C toolchain into /opt/nvgpu ...")
    install_sh = f"""
set -eu
mkdir -p /opt/nvgpu/bin /opt/nvgpu/lib /opt/nvgpu/tmp /opt/nvgpu/zig \
         /opt/nvgpu/cache/hf /opt/nvgpu/cache/torch /opt/nvgpu/cache/triton \
         /opt/nvgpu/cache/uv /opt/nvgpu/cache/pip /opt/nvgpu/python

if [ ! -x /opt/nvgpu/bin/uv ]; then
    tar -xzf "{uv_tar}" -C /opt/nvgpu/tmp
    cp /opt/nvgpu/tmp/uv-aarch64-unknown-linux-musl/uv /opt/nvgpu/bin/uv
    cp /opt/nvgpu/tmp/uv-aarch64-unknown-linux-musl/uvx /opt/nvgpu/bin/uvx
    chmod 755 /opt/nvgpu/bin/uv /opt/nvgpu/bin/uvx
    rm -rf /opt/nvgpu/tmp/uv-aarch64-unknown-linux-musl
fi

if [ ! -x /opt/nvgpu/zig/zig ]; then
    tar -xJf "{zig_tar}" -C /opt/nvgpu/tmp
    ZDIR=$(ls -d /opt/nvgpu/tmp/zig-*aarch64-linux* | head -n 1)
    rm -rf /opt/nvgpu/zig
    mv "$ZDIR" /opt/nvgpu/zig
fi

cat > /opt/nvgpu/bin/gcc <<'EOF'
#!/bin/sh
export ZIG_GLOBAL_CACHE_DIR=/opt/nvgpu/cache/zig
export ZIG_LOCAL_CACHE_DIR=/opt/nvgpu/cache/zig
exec /opt/nvgpu/zig/zig cc -target aarch64-linux-gnu.2.36 "$@"
EOF
chmod 755 /opt/nvgpu/bin/gcc
ln -sf /opt/nvgpu/bin/gcc /opt/nvgpu/bin/cc

/opt/nvgpu/bin/uv --version
/opt/nvgpu/bin/gcc --version | head -n 1
"""
    run_guest(args.exec_bin, args.sock, ["sh", "-c", install_sh])

    print("[compute-bootstrap] Installing Python 3.12 via uv (over virtio-console HTTPS proxy) ...")
    py_sh = """
set -eu
export UV_PYTHON_INSTALL_DIR=/opt/nvgpu/python
export UV_CACHE_DIR=/opt/nvgpu/cache/uv
export UV_HTTP_TIMEOUT=180
/opt/nvgpu/bin/uv python install 3.12
if [ ! -x /opt/nvgpu/venv/bin/python ]; then
    /opt/nvgpu/bin/uv venv /opt/nvgpu/venv --python 3.12
fi
ln -sf /opt/nvgpu/venv/bin/python /opt/nvgpu/bin/python
ln -sf /opt/nvgpu/venv/bin/python /opt/nvgpu/bin/python3
/opt/nvgpu/venv/bin/python --version
"""
    run_guest(args.exec_bin, args.sock, ["sh", "-c", py_sh])

    if not args.skip_torch:
        pkgs = ["torch", "triton", "numpy"] + args.extra_pkg
        pkg_args = " ".join(pkgs)
        print(f"[compute-bootstrap] Installing {pkg_args} from {PYTORCH_INDEX} ...")
        torch_sh = f"""
set -eu
export UV_PYTHON_INSTALL_DIR=/opt/nvgpu/python
export UV_CACHE_DIR=/opt/nvgpu/cache/uv
export UV_HTTP_TIMEOUT=300
/opt/nvgpu/bin/uv pip install --python /opt/nvgpu/venv/bin/python \
    --index-url {PYTORCH_INDEX} --extra-index-url https://pypi.org/simple \
    --index-strategy unsafe-best-match {pkg_args}
"""
        run_guest(args.exec_bin, args.sock, ["sh", "-c", torch_sh])

    print("[compute-bootstrap] Done! /opt/nvgpu is ready.")


if __name__ == "__main__":
    main()
