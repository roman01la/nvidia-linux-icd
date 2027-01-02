#!/usr/bin/env python3
"""Extract virtio-blk and ext4 kernel modules (and dependencies) from the
Trixie 6.12.117+deb13-arm64 linux-image .deb into linux-guest/modules/compute/."""
import lzma
import os
import subprocess
import tempfile
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
DEB_DIR = PROJ / "linux-guest" / "debs-trixie"
OUT_DIR = PROJ / "linux-guest" / "modules" / "compute"

MODULES = [
    ("01_virtio_blk.ko",     "./usr/lib/modules/6.12.117+deb13-arm64/kernel/drivers/block/virtio_blk.ko.xz"),
    ("02_crc16.ko",          "./usr/lib/modules/6.12.117+deb13-arm64/kernel/lib/crc16.ko.xz"),
    ("03_crc32c_generic.ko", "./usr/lib/modules/6.12.117+deb13-arm64/kernel/crypto/crc32c_generic.ko.xz"),
    ("04_libcrc32c.ko",      "./usr/lib/modules/6.12.117+deb13-arm64/kernel/lib/libcrc32c.ko.xz"),
    ("05_mbcache.ko",        "./usr/lib/modules/6.12.117+deb13-arm64/kernel/fs/mbcache.ko.xz"),
    ("06_jbd2.ko",           "./usr/lib/modules/6.12.117+deb13-arm64/kernel/fs/jbd2/jbd2.ko.xz"),
    ("07_ext4.ko",           "./usr/lib/modules/6.12.117+deb13-arm64/kernel/fs/ext4/ext4.ko.xz"),
]


def main() -> None:
    debs = sorted(DEB_DIR.glob("linux-image-6.12.117+deb13-arm64_*.deb"))
    if not debs:
        raise SystemExit(f"No linux-image-6.12.117+deb13-arm64 .deb found in {DEB_DIR}")
    deb = debs[0]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["ar", "x", str(deb)], cwd=td, check=True)
        data_tar = os.path.join(td, "data.tar.xz")
        for dst_name, member in MODULES:
            raw = lzma.decompress(subprocess.check_output(["tar", "-xOf", data_tar, member]))
            dst = OUT_DIR / dst_name
            dst.write_bytes(raw)
            print(f"[extract_compute_modules] {dst.name}: {len(raw)} B")


if __name__ == "__main__":
    main()
