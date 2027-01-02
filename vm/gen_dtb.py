#!/usr/bin/env python3
"""Generate ARM64 virt Device Tree Blob for nv_vm.c with SMP CPUs, GICv3,
GICv2m MSI, PL011 UART, PL031 RTC, and generic PCIe ECAM host bridge
(for RTX 5070 passthrough)."""
import argparse
import subprocess
import sys
from pathlib import Path

RAM_BASE   = 0x80000000
INITRD_GPA = 0x88000000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("initrd", type=Path)
    ap.add_argument("out_dtb", type=Path)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--cpus", type=int, default=10)
    ap.add_argument("--ram-mb", type=int, default=1984)
    args = ap.parse_args()

    initrd_sz = args.initrd.stat().st_size
    initrd_end = INITRD_GPA + initrd_sz
    ram_size = args.ram_mb * 1024 * 1024

    loglevel = "6" if args.verbose else "4"
    quiet = "" if args.verbose else "quiet "
    perf_args = "mitigations=off apparmor=0 audit=0"

    cpu_nodes = []
    for i in range(args.cpus):
        cpu_nodes.append(f"""        cpu@{i} {{
            device_type = "cpu";
            compatible = "arm,armv8";
            reg = <{i}>;
            enable-method = "psci";
        }};""")
    cpus_str = "\n\n".join(cpu_nodes)

    cma_arg = " cma=1280M@0x80000000-0xfe000000 rootfstype=ramfs" if args.gpu else ""

    high_mem_node = """
    memory@500000000 {
        device_type = "memory";
        reg = <0x5 0x00000000 0x2 0x00000000>;
    };
""" if args.gpu else ""

    pci_node = """
    nvbridge@c010000 {
        compatible = "nvvm,nvbridge";
        reg = <0x0 0x0c010000 0x0 0x1000>,
              <0x4 0x00000000 0x0 0x08000000>;
        interrupts = <0 5 4>;
        dma-coherent;
    };

    pcie@3f000000 {
        compatible = "pci-host-ecam-generic";
        device_type = "pci";
        #address-cells = <3>;
        #size-cells = <2>;
        #interrupt-cells = <1>;
        linux,pci-domain = <0>;
        bus-range = <0x00 0x0f>;
        reg = <0x0 0x3f000000 0x0 0x01000000>;
        dma-coherent;
        msi-parent = <&v2m>;
        dma-ranges = <0x02000000 0x0 0x80000000  0x0 0x80000000  0x0 0x7e000000>;
        ranges = <0x02000000 0x0 0x10000000  0x0 0x10000000  0x0 0x2f000000>,
                 <0x43000000 0x1 0x00000000  0x1 0x00000000  0x2 0x00000000>;
        interrupt-map-mask = <0x3800 0 0 7>;
        interrupt-map = <0x0000 0 0 1 &intc 0 0 0 4 4>,
                        <0x0800 0 0 1 &intc 0 0 0 4 4>,
                        <0x1000 0 0 1 &intc 0 0 0 6 4>,
                        <0x1800 0 0 1 &intc 0 0 0 7 4>,
                        <0x2000 0 0 1 &intc 0 0 0 8 4>;
    };
""" if args.gpu else ""

    dts = f"""/dts-v1/;

/ {{
    compatible = "linux,dummy-virt";
    #address-cells = <2>;
    #size-cells = <2>;
    interrupt-parent = <&intc>;

    chosen {{
        bootargs = "console=ttyAMA0 earlycon=pl011,0x0c000000 rdinit=/init {quiet}loglevel={loglevel} {perf_args} pci=pcie_bus_perf{cma_arg}";
        stdout-path = "/pl011@c000000";
        linux,initrd-start = <0x0 {hex(INITRD_GPA)}>;
        linux,initrd-end = <0x0 {hex(initrd_end)}>;
    }};

    memory@80000000 {{
        device_type = "memory";
        reg = <0x0 {hex(RAM_BASE)} 0x0 {hex(ram_size)}>;
    }};
{high_mem_node}

    cpus {{
        #address-cells = <1>;
        #size-cells = <0>;

{cpus_str}
    }};

    psci {{
        compatible = "arm,psci-1.0", "arm,psci-0.2";
        method = "hvc";
    }};

    intc: intc@8000000 {{
        compatible = "arm,gic-v3";
        #interrupt-cells = <3>;
        #address-cells = <2>;
        #size-cells = <2>;
        ranges;
        interrupt-controller;
        reg = <0x0 0x08000000 0x0 0x00010000>,
              <0x0 0x080A0000 0x0 0x02000000>;

        v2m: v2m@8080000 {{
            compatible = "arm,gic-v2m-frame";
            msi-controller;
            reg = <0x0 0x08080000 0x0 0x00010000>;
        }};
    }};

    timer {{
        compatible = "arm,armv8-timer";
        interrupts = <1 13 0x08>,
                     <1 14 0x08>,
                     <1 11 0x08>,
                     <1 10 0x08>;
        always-on;
    }};

    apb_pclk: apb-pclk {{
        compatible = "fixed-clock";
        #clock-cells = <0>;
        clock-frequency = <24000000>;
        clock-output-names = "clk24mhz";
    }};

    pl011@c000000 {{
        compatible = "arm,pl011", "arm,primecell";
        reg = <0x0 0x0c000000 0x0 0x1000>;
        interrupts = <0 1 4>;
        clocks = <&apb_pclk>, <&apb_pclk>;
        clock-names = "uartclk", "apb_pclk";
    }};

    pl031@c020000 {{
        compatible = "arm,pl031", "arm,primecell";
        reg = <0x0 0x0c020000 0x0 0x1000>;
        interrupts = <0 2 4>;
        clocks = <&apb_pclk>;
        clock-names = "apb_pclk";
    }};
{pci_node}
}};
"""
    dts_path = args.out_dtb.with_suffix(".dts")
    dts_path.write_text(dts)
    subprocess.run(["dtc", "-I", "dts", "-O", "dtb", "-o", str(args.out_dtb), str(dts_path)], check=True)
    print(f"[gen_dtb] Wrote {args.out_dtb} (gpu={args.gpu}, cpus={args.cpus}, ram={args.ram_mb} MiB, "
          f"initrd 0x{INITRD_GPA:x}..0x{initrd_end:x}, {initrd_sz/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
