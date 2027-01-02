#!/usr/bin/env python3
"""Bootstrap the persistent /opt/nvgpu compute rootfs inside nv-vm:
  1. Ensures sparse ext4 image exists (default 64 GiB at ~/Library/Application Support/NVGPU/compute-rootfs.ext4)
  2. Downloads static Linux aarch64 `uv` and self-contained `zig` C compiler (for Triton JIT)
     into a host staging folder under $HOME and installs them into /opt/nvgpu inside the running VM
  3. Runs `uv python install 3.12`, creates `/opt/nvgpu/venv`, and installs PyTorch CUDA 13 + Triton
     using the guest's built-in virtio-console HTTPS proxy (127.0.0.1:18080)
  4. Supports turnkey ML profiles via `--profile <default|comfyui|vllm|jupyter|all>`
     (repeatable or comma-separated) while pinning the CUDA 13 PyTorch wheel.
"""
import argparse
import json
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

UV_URL = "https://github.com/astral-sh/uv/releases/latest/download/uv-aarch64-unknown-linux-musl.tar.gz"
ZIG_INDEX = "https://ziglang.org/download/index.json"
PYTORCH_INDEX = "https://download.pytorch.org/whl/cu130"
COMFYUI_REPO = "https://github.com/comfyanonymous/ComfyUI.git"
VALID_PROFILES = ("default", "jupyter", "comfyui", "vllm", "all")


def parse_profiles(raw_profiles: list[str]) -> list[str]:
    if not raw_profiles:
        return ["default"]
    ordered: list[str] = []
    for entry in raw_profiles:
        for tok in entry.split(","):
            name = tok.strip().lower()
            if not name:
                continue
            if name not in VALID_PROFILES:
                raise SystemExit(
                    f"Unknown --profile '{name}'. Choose from: {', '.join(VALID_PROFILES)}"
                )
            if name == "all":
                for p in ("default", "jupyter", "comfyui", "vllm"):
                    if p not in ordered:
                        ordered.append(p)
            elif name not in ordered:
                ordered.append(name)
    return ordered or ["default"]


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


def stage_comfyui_on_host(stage: Path) -> Path:
    repo_dir = stage / "ComfyUI"
    if (repo_dir / ".git").is_dir():
        print(f"[compute-bootstrap] Updating cached ComfyUI clone at {repo_dir} ...")
        subprocess.run(["git", "-C", str(repo_dir), "pull", "--ff-only"], check=False)
    else:
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        print(f"[compute-bootstrap] Cloning {COMFYUI_REPO} into {repo_dir} ...")
        subprocess.run(["git", "clone", "--depth", "1", COMFYUI_REPO, str(repo_dir)], check=True)
    return repo_dir


# Shell snippet that writes /opt/nvgpu/tmp/torch_constraints.txt pinning existing CUDA 13 torch/triton
PIN_TORCH_CONSTRAINTS_SH = """
/opt/nvgpu/venv/bin/python - <<'PY'
import importlib.metadata as md
from pathlib import Path

pins = []
for pkg in ("torch", "triton", "torchvision", "torchaudio"):
    try:
        ver = md.version(pkg)
        pins.append(f"{pkg}=={ver}")
    except md.PackageNotFoundError:
        pass
Path("/opt/nvgpu/tmp/torch_constraints.txt").write_text("\\n".join(pins) + ("\\n" if pins else ""))
if pins:
    print("[compute-bootstrap] Pinned CUDA 13 wheels:", ", ".join(pins))
PY
"""


def install_profile_jupyter(exec_bin: Path, sock: str) -> None:
    print("[compute-bootstrap] Installing profile 'jupyter' (jupyterlab, ipywidgets, matplotlib) ...")
    sh = f"""
set -eu
export UV_PYTHON_INSTALL_DIR=/opt/nvgpu/python
export UV_CACHE_DIR=/opt/nvgpu/cache/uv
export UV_HTTP_TIMEOUT=300
{PIN_TORCH_CONSTRAINTS_SH}
C_ARG=""
if [ -s /opt/nvgpu/tmp/torch_constraints.txt ]; then
    C_ARG="-c /opt/nvgpu/tmp/torch_constraints.txt"
fi
/opt/nvgpu/bin/uv pip install --python /opt/nvgpu/venv/bin/python $C_ARG \
    jupyterlab ipywidgets matplotlib
ln -sf /opt/nvgpu/venv/bin/jupyter /opt/nvgpu/bin/jupyter
ln -sf /opt/nvgpu/venv/bin/jupyter-lab /opt/nvgpu/bin/jupyter-lab
/opt/nvgpu/venv/bin/jupyter --version
"""
    run_guest(exec_bin, sock, ["sh", "-c", sh])


def install_profile_comfyui(exec_bin: Path, sock: str, stage: Path) -> None:
    host_repo = stage_comfyui_on_host(stage)
    print("[compute-bootstrap] Installing profile 'comfyui' into /opt/nvgpu/apps/ComfyUI ...")
    sh = f"""
set -eu
export UV_PYTHON_INSTALL_DIR=/opt/nvgpu/python
export UV_CACHE_DIR=/opt/nvgpu/cache/uv
export UV_HTTP_TIMEOUT=300
mkdir -p /opt/nvgpu/apps

if command -v git >/dev/null 2>&1; then
    if [ -d /opt/nvgpu/apps/ComfyUI/.git ]; then
        git -C /opt/nvgpu/apps/ComfyUI pull --ff-only || true
    else
        rm -rf /opt/nvgpu/apps/ComfyUI
        git clone --depth 1 "{COMFYUI_REPO}" /opt/nvgpu/apps/ComfyUI
    fi
else
    mkdir -p /opt/nvgpu/apps/ComfyUI
    cp -a "{host_repo}/." /opt/nvgpu/apps/ComfyUI/
fi

# Install matching CUDA 13 torchvision/torchaudio from PyTorch cu130 index first if not yet present
/opt/nvgpu/bin/uv pip install --python /opt/nvgpu/venv/bin/python \
    --index-url {PYTORCH_INDEX} --extra-index-url https://pypi.org/simple \
    --index-strategy unsafe-best-match torchvision torchaudio || true

{PIN_TORCH_CONSTRAINTS_SH}

# Strip bare torch/torchvision/torchaudio lines from requirements.txt so PyPI never downgrades cu130 torch
/opt/nvgpu/venv/bin/python - <<'PY'
import re
from pathlib import Path

req_in = Path("/opt/nvgpu/apps/ComfyUI/requirements.txt")
filtered = []
for raw in req_in.read_text().splitlines():
    line = raw.strip()
    if not line or line.startswith("#"):
        continue
    pkg = re.split(r"[<>=!~;\\s\\[]", line, maxsplit=1)[0].lower()
    if pkg in ("torch", "torchvision", "torchaudio", "triton"):
        continue
    filtered.append(line)
Path("/opt/nvgpu/tmp/comfyui_requirements_pinned.txt").write_text("\\n".join(filtered) + "\\n")
PY

C_ARG=""
if [ -s /opt/nvgpu/tmp/torch_constraints.txt ]; then
    C_ARG="-c /opt/nvgpu/tmp/torch_constraints.txt"
fi
/opt/nvgpu/bin/uv pip install --python /opt/nvgpu/venv/bin/python \
    --index-url https://pypi.org/simple --extra-index-url {PYTORCH_INDEX} \
    --index-strategy unsafe-best-match $C_ARG \
    -r /opt/nvgpu/tmp/comfyui_requirements_pinned.txt \
    safetensors einops accelerate

cat > /opt/nvgpu/bin/comfyui <<'EOF'
#!/bin/sh
exec /opt/nvgpu/venv/bin/python /opt/nvgpu/apps/ComfyUI/main.py "$@"
EOF
chmod 755 /opt/nvgpu/bin/comfyui

/opt/nvgpu/venv/bin/python -c "import torch, safetensors, einops, accelerate; print('[comfyui] torch=' + torch.__version__)"
"""
    run_guest(exec_bin, sock, ["sh", "-c", sh])


def install_profile_vllm(exec_bin: Path, sock: str) -> None:
    print("[compute-bootstrap] Installing profile 'vllm' ...")
    sh = f"""
set -eu
export UV_PYTHON_INSTALL_DIR=/opt/nvgpu/python
export UV_CACHE_DIR=/opt/nvgpu/cache/uv
export UV_HTTP_TIMEOUT=300
{PIN_TORCH_CONSTRAINTS_SH}
C_ARG=""
if [ -s /opt/nvgpu/tmp/torch_constraints.txt ]; then
    C_ARG="-c /opt/nvgpu/tmp/torch_constraints.txt"
fi

if /opt/nvgpu/bin/uv pip install --python /opt/nvgpu/venv/bin/python \
    --index-url https://pypi.org/simple --extra-index-url {PYTORCH_INDEX} \
    --index-strategy unsafe-best-match --only-binary vllm $C_ARG vllm; then
    /opt/nvgpu/venv/bin/python -c "import vllm; print('[vllm] installed version=' + getattr(vllm, '__version__', 'ok'))"
else
    echo "[compute-bootstrap] DIAGNOSTIC: Upstream prebuilt linux_aarch64 wheel for vllm (Python 3.12 + CUDA 13/cu132) is not published on PyPI yet."
    echo "[compute-bootstrap] Falling back to OpenAI-compatible Transformers inference server stack (fastapi, uvicorn, transformers, accelerate) ..."
    /opt/nvgpu/bin/uv pip install --python /opt/nvgpu/venv/bin/python \
        --index-url https://pypi.org/simple --extra-index-url {PYTORCH_INDEX} \
        --index-strategy unsafe-best-match $C_ARG \
        fastapi uvicorn transformers accelerate safetensors sentencepiece
    /opt/nvgpu/venv/bin/python -c "import fastapi, uvicorn, transformers, accelerate; print('[vllm-fallback] OpenAI server stack ready: transformers=' + transformers.__version__)"
fi
"""
    run_guest(exec_bin, sock, ["sh", "-c", sh])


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
    ap.add_argument(
        "--profile",
        action="append",
        default=[],
        help="Turnkey ML profile(s): default, comfyui, vllm, jupyter, or all (repeatable or comma-separated)",
    )
    args = ap.parse_args()
    profiles = parse_profiles(args.profile)
    print(f"[compute-bootstrap] Selected profiles: {', '.join(profiles)}")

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
mkdir -p /opt/nvgpu/bin /opt/nvgpu/lib /opt/nvgpu/tmp /opt/nvgpu/zig /opt/nvgpu/apps \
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
        print(f"[compute-bootstrap] Installing base CUDA 13 stack ({pkg_args}) from {PYTORCH_INDEX} ...")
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

    if "jupyter" in profiles:
        install_profile_jupyter(args.exec_bin, args.sock)
    if "comfyui" in profiles:
        install_profile_comfyui(args.exec_bin, args.sock, stage)
    if "vllm" in profiles:
        install_profile_vllm(args.exec_bin, args.sock)

    print(f"[compute-bootstrap] Done! /opt/nvgpu profiles ({', '.join(profiles)}) are ready.")


if __name__ == "__main__":
    main()
