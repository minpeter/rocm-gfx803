# rocm-gfx803

Production configuration, runtime patches, native HIP kernels, and verified benchmarks for running a full compute, rendering, AI, and virtualized-GPU stack simultaneously on a single **AMD Radeon RX 570 8GB (Polaris 10 / `gfx803`)** passed through via Proxmox VE to Ubuntu 26.04.1 LTS (`workstation`, Linux 7.0). Because upstream ROCm 7+ and Blender dropped Polaris support, this repository bridges the gap across host **ROCm 6.4.4**, a Docker-free, private-namespace **ROCm 10.1** (`Schaka/rocm-gfx803`) chroot with restored `r800` addrlib image support, and **Mesa RADV / `radeonsi` / VA-API** — enabling Blender 5.2.2 LTS Cycles HIP, a zero-PyTorch native HIP 3DGS/2DGS trainer, an OpenAI-compatible Triton wave64 Korean ASR server, PyTorch 3D inference, and nested macOS Tahoe (`macbox`/`reims-vgpu`) + Android GPU emulation on one 8 GiB card.

## Architecture

```mermaid
flowchart TB
    subgraph Host["Proxmox VE 9.3 Host (Threadripper PRO 3945WX)"]
        GPU["AMD Radeon RX 570 8GB (Polaris 10 / gfx803) — VFIO .0 + custom-host-invtsc"]
    end

    subgraph Guest["workstation VM 1053 (Ubuntu 26.04.1 LTS / Linux 7.0)"]
        subgraph Runtime["Shared GPU Runtime Layer"]
            R6["Host ROCm 6.4.4 (amdgpu / amdkfd)"]
            R10["ROCm 10.1 + PyTorch 2.14 (unshare chroot)"]
            Mesa["Mesa RADV / radeonsi / VA-API (renderD128)"]
        end

        subgraph Workloads["Workloads"]
            Blender["Blender 5.2.2 LTS (Cycles HIP COV4 & EEVEE)"]
            GS["Native HIP 3DGS / 2DGS (<760 MiB VRAM)"]
            ASR["Korean ASR API (Triton wave64 FP16 & 17-Model Bakeoff)"]
            Torch["PyTorch 3D Inference (gfx803_ops, Idol & TripoSR)"]
            Mac["macbox / reims-vgpu & Android GPU (macOS Tahoe + VA-API + Simlock)"]
        end
    end

    GPU --> R6
    GPU --> R10
    GPU --> Mesa
    R6 --> Blender
    R6 --> GS
    R10 --> ASR
    R10 --> Torch
    Mesa --> Blender
    Mesa --> Mac
```

## Repository Overview

| Directory | Status | Summary & Verified Highlights | Docs |
|---|---|---|---|
| `proxmox/` | **Active** | Proxmox VE 9.3.0 VFIO single-function `.0` passthrough, `custom-host-invtsc` (nested QEMU `invtsc` warnings `12 → 0`, L2 macOS `TSCI`), `kvm_amd.avic=N`, and sanitized VM `1053` (`workstation`) / retired VM `130` (`llm-lab`) configs. | [proxmox/README.md](proxmox/README.md) |
| `rocm/` | **Active** | Unified ROCm infrastructure: host ROCm 6.4.4 installer (`setup-rocm.sh` with Ubuntu 26.04 GCC 16 / `libxml2.so.16` fixes & ROCm 7.1 coexistence), private-namespace `rocm10-chroot`, `oci_pull.py`, and 18-file `rocm-systems-gfx803.patch` (`+608/-112`) restoring `r800` addrlib image/texture support. | [rocm/README.md](rocm/README.md) |
| `blender/workstation-5.2/` | **Active** | Zero-wrapper Blender 5.2.2 LTS Cycles HIP setup (`$ORIGIN/lib` shim, precompiled `-mcode-object-version=4` `256/84` kernel fixing LLVM 19 COV5 page-0 fault, OIDN ROCm 7.1 isolation). **2.53×** vs 24T CPU on PBR+TexCoord+Glass+SSS (`13.03s` vs `33.01s`), **2.26×** at 1080p + OIDN (`36.05s` vs `81.31s`). | [blender/workstation-5.2/README.md](blender/workstation-5.2/README.md) |
| `3dgs-hip/` | **Active** | Zero-PyTorch native ROCm 6.4.4 HIP 3DGS / 2DGS flat-surfel trainer (wave64 reductions with 64× fewer global atomics, AbsGS, PPISP-lite, fused SH-rest backward+Adam, 3D hull pruner). Runs under **`<760 MiB` VRAM** alongside ASR; v3 `1061×1891` reaches **`29.181 dB` ALCC-PSNR** (`237,444` splats, `6.028 MiB` SPZ, `9.41 it/s`). | [3dgs-hip/README.md](3dgs-hip/README.md) |
| `asr/` | **Active** | OpenAI-compatible Korean ASR API server (`TeamUNIVA/qwen3_asr_1.7b_ko`) with custom Triton wave64 FP16 engine (~32× faster decode attention, ~199 GB/s effective bandwidth, **`14.30–15.36×` realtime** at `B=8` in `6.08–6.47 GiB` VRAM, ~12–18 s BACO reset recovery) + 17-model 8 GiB STT bakeoff (#1 `2.08%` CER, 0 OOMs). | [asr/README.md](asr/README.md) |
| `macbox/` | **Active** | Nested macOS Tahoe 26.7.3 (`reims-vgpu` + `metal2vulkan` + `qemu-reims-vgpu`) + Xcode 26.6 + iOS 26.5 Simulator Pool + headless Xwayland Android GPU + Simlock `0.8.0`. **`14 s`** cold boot, **`27.1 fps`** `GlassBench` 1x (`gt100ms=0`), **`60 fps / 8000 kbps`** VA-API encode (`0.946 ms` avg), `0.0%` idle HID CPU, Linux 7.0 `udmabuf` mTHP guard (`ShmemPmdMapped: 0 kB`), `macbox.slice` (`CPUWeight=400`, `16 GiB` RAM). | [macbox/README.md](macbox/README.md) |
| `blender/` | **Reference** | Legacy `llm-lab` (Ubuntu 24.04) `blender-gfx803` wrapper with adaptive kernel compilation and source tuning; Blender 5.0.0 Open Data score **395.5** (`326.3` full kernel) and COV5/ROCm 10.1 debugging notes. | [blender/README.md](blender/README.md) |
| `torch/` | **Reference** | PyTorch 2.14 on ROCm 10.1 chroot (`2.2 TFLOPS` fp16 / `1.3 TFLOPS` fp32): `gfx803_ops` (`deform_conv2d` HIP kernel, `2.6s` chunked FP16 block SDPA) and image-to-3D ports/bakeoff (`Idol → TSDF` vs `TripoSR` `13.1–15.6s`). | [torch/README.md](torch/README.md) |
| `llm-lab-archive/` | **Archived** | Retirement archive of former Proxmox VM `130` (`llm-lab`, Ubuntu 24.04): `llama.cpp` / `ik_llama.cpp` / `decision-index` patches, helper scripts, retired systemd units, models inventory, and archived experiments. | [llm-lab-archive/README.md](llm-lab-archive/README.md) |

## Directory Tree

```text
rocm-gfx803/
├── proxmox/                      # PVE host VFIO modprobe, host-invtsc CPU model, VM 1053 & retired VM 130 configs
├── rocm/                         # Unified ROCm runtime tooling & patches
│   ├── setup-rocm.sh             # Host ROCm 6.4.4 installer (Ubuntu 24.04 & 26.04 GCC 16 / libxml2 fixes)
│   ├── rocm10-chroot             # Private mount-namespace (unshare -m) wrapper for ROCm 10.1 rootfs
│   ├── rocm10-bin/               # Chroot compiler shim (hipcc via ROCm 10.1 AMD clang 24)
│   ├── build-rocr10.sh           # Rebuilds libhsa-runtime64.so with restored r800 addrlib image support
│   ├── oci_pull.py               # Unprivileged OCI image rootfs puller (no Docker required)
│   ├── rocm-systems-gfx803.patch # 18-file patch (+608/-112) on ROCm/rocm-systems@7da43026
│   └── UPSTREAM.txt              # Pinned upstream commits for rocm-systems, ROCR-Runtime 6.4.4, Schaka fork
├── blender/
│   ├── workstation-5.2/          # Active Blender 5.2.2 LTS zero-wrapper $ORIGIN/lib COV4 stack & benchmarks
│   ├── scripts/                  # Legacy llm-lab wrapper (blender-gfx803), kernel tuning & Open Data bench
│   ├── shim/                     # Legacy hipshim.c compute capability override
│   └── tests/                    # HIP smoke, scratch, flatpriv, memory & SoA microbenchmarks
├── 3dgs-hip/                     # Native HIP 3DGS/2DGS trainer (v3 kernels, prototypes, hull_prune.py, benchmarks)
├── asr/                          # Korean ASR FastAPI server (Triton wave64), systemd template & 17-model bakeoff
├── macbox/                       # Pinned upstream reims-vgpu/QEMU patches, guest scripts, config & systemd units
├── torch/                        # gfx803_ops, Idol/TripoSR/Hunyuan3D patches, bakeoff & helper scripts
└── llm-lab-archive/              # Retired VM 130 archive (bin/, patches/, system/, misc/)
```

## Proxmox VE RX 570 (`gfx803`) Passthrough Quick Notes

See [proxmox/README.md](proxmox/README.md) for the full `llm-lab` (VM 130) → `workstation` (VM 1053) migration, `custom-host-invtsc`, and nested KVM details.

1. **PVE Host VFIO Binding** ([proxmox/pve-modprobe.conf](proxmox/pve-modprobe.conf)):
   - Bind both GPU (`1002:67df`) and Ellesmere HDMI Audio (`1002:aaf0`) to `vfio-pci` on the host so `amdgpu` and `snd_hda_intel` never claim the card:
     ```text
     options vfio-pci ids=1002:67df,1002:aaf0 disable_vga=1
     ```
   - Dump your card's own VBIOS to `/usr/share/kvm/rx570-4100.rom` on the PVE host (vendor firmware `.rom` binaries are intentionally excluded from git).
2. **VM Config — Critical Single-Function `.0` Rule for ROCm KFD AtomicOps**:
   - Use `machine: q35` and pass **only function `.0`** (single-function, without HDMI audio `.1` or `all-functions=1`) with `pcie=1`:
     ```text
     hostpci0: 0000:41:00.0,pcie=1,romfile=rx570-4100.rom
     ```
   - QEMU only enables the PCIe Root Port AtomicOps Completer for single-function devices; passing multifunction causes guest `amdkfd` to reject the GPU (`PCI rejects atomics`).
   - For nested KVM (`macbox` + Android), enable `+invtsc` via `custom-host-invtsc` and keep `kvm_amd.avic=N` on Zen 2 hosts.
3. **Guest Linux Requirements**:
   - Install `linux-firmware` (`/lib/firmware/amdgpu/polaris10_*.bin*`), `amdgpu`, and `mesa-vulkan-drivers`.
   - Add your user to the `render` and `video` groups (`sudo usermod -aG render,video $USER`), then run `rocm/setup-rocm.sh` for host ROCm 6.4.4.

## License

This repository is licensed under the MIT License — see [`LICENSE`](LICENSE) for details.

Note: Upstream patches under `rocm/`, `torch/patches/`, `macbox/patches/`, and
`llm-lab-archive/patches/` remain subject to their respective upstream project
licenses.
