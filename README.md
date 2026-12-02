# rocm-gfx803

Production configuration, runtime patches, native HIP kernels, and verified benchmarks for running a full compute, rendering, AI, and virtualized-GPU stack simultaneously on a single **AMD Radeon RX 570 8GB (Polaris 10 / `gfx803`)** passed through via Proxmox VE to Ubuntu 26.04.1 LTS (`workstation`, Linux 7.0). Because upstream ROCm 7+ and Blender dropped Polaris support, this repository bridges the gap across host **ROCm 6.4.4**, a Docker-free, private-namespace **ROCm 10.1** (`Schaka/rocm-gfx803`) chroot with restored `r800` addrlib image support, and **Mesa RADV / `radeonsi` / VA-API** — enabling Blender 5.2.2 LTS Cycles HIP, a zero-PyTorch native HIP 3DGS/2DGS trainer, GPU-accelerated LLM serving (Vulkan `llama.cpp` + ROCm 10.1 `vLLM`), an OpenAI-compatible Triton wave64 Korean ASR server, PyTorch 3D inference, and nested macOS Tahoe (`macbox`/`reims-vgpu`) + Android GPU emulation on one 8 GiB card.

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
            LLM["GPU-Accelerated LLM (Vulkan llama.cpp & ROCm 10.1 vLLM)"]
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
    R10 --> LLM
    R10 --> ASR
    R10 --> Torch
    Mesa --> Blender
    Mesa --> LLM
    Mesa --> Mac
```

## Quick Start

```bash
# 1. Install host ROCm 6.4.4 (Ubuntu 24.04 / 26.04)
bash rocm/setup-rocm.sh

# 2. Pull the ROCm 10.1 + PyTorch 2.14 rootfs Docker-free
python3 rocm/oci_pull.py schaka/rocm-migraphx-ort-torch-builder latest-gfx803 ~/rocm10/rootfs

# 3. Verify host + chroot end-to-end (add --check-r800 after `bash rocm/build-rocr10.sh`)
bash rocm/verify-gfx803.sh
```

## Repository Overview

| Directory | Status | Summary & Verified Highlights | Docs |
|---|---|---|---|
| `proxmox/` | **Active** | Proxmox VE 9.3.0 VFIO single-function `.0` passthrough, `custom-host-invtsc` (nested QEMU `invtsc` warnings `12 → 0`, L2 macOS `TSCI`), `kvm_amd.avic=N`, and sanitized VM `1053` (`workstation`) / retired VM `130` (`llm-lab`) configs. | [proxmox/README.md](proxmox/README.md) |
| `rocm/` | **Active** | Unified ROCm infrastructure: host ROCm 6.4.4 installer (`setup-rocm.sh` with Ubuntu 26.04 GCC 16 / `libxml2.so.16` fixes & ROCm 7.1 coexistence), Docker-free `oci_pull.py` + private-namespace `rocm10-chroot` (with default Linux 7.0 H2D hang mitigation `GPU_PINNED_MIN_XFER_SIZE=4096`), clean-room 3-file `rocr-r800-addrlib.patch` restoring `r800` addrlib image/texture support (Schaka's ROCr patches fetched upstream by `build-rocr10.sh`), `verify-gfx803.sh` end-to-end host + chroot verification, preinstalled vLLM/ORT/MIGraphX chroot workflows, and Linux kernel/hardware diagnostics. | [rocm/README.md](rocm/README.md) |
| `blender/workstation-5.2/` | **Active** | Zero-wrapper Blender 5.2.2 LTS Cycles HIP setup (`$ORIGIN/lib` shim, precompiled `-mcode-object-version=4` `256/84` kernel fixing LLVM 19 COV5 page-0 fault, OIDN ROCm 7.1 isolation). **2.53×** vs 24T CPU on PBR+TexCoord+Glass+SSS (`13.03s` vs `33.01s`), **2.26×** at 1080p + OIDN (`36.05s` vs `81.31s`). | [blender/workstation-5.2/README.md](blender/workstation-5.2/README.md) |
| `3dgs-hip/` | **Active** | Zero-PyTorch native ROCm 6.4.4 HIP 3DGS / 2DGS flat-surfel trainer (wave64 reductions with 64× fewer global atomics, AbsGS, PPISP-lite, fused SH-rest backward+Adam, 3D hull pruner). Runs under **`<760 MiB` VRAM** alongside ASR; v3 `1061×1891` reaches **`29.181 dB` ALCC-PSNR** (`237,444` splats, `6.028 MiB` SPZ, `9.41 it/s`). | [3dgs-hip/README.md](3dgs-hip/README.md) |
| `asr/` | **Active** | OpenAI-compatible Korean ASR API server (`TeamUNIVA/qwen3_asr_1.7b_ko`) with custom Triton wave64 FP16 engine (~32× faster decode attention, ~199 GB/s effective bandwidth, **`14.30–15.36×` realtime** at `B=8` in `6.08–6.47 GiB` VRAM, ~12–18 s BACO reset recovery) + 17-model 8 GiB STT bakeoff (#1 `2.08%` CER, 0 OOMs). | [asr/README.md](asr/README.md) |
| `macbox/` | **Active** | Nested macOS Tahoe 26.7.3 (`reims-vgpu` + `metal2vulkan` + `qemu-reims-vgpu`) + Xcode 26.6 + iOS 26.5 Simulator Pool + headless Xwayland Android GPU + Simlock `0.8.0`. **`14 s`** cold boot, **`27.1 fps`** `GlassBench` 1x (`gt100ms=0`), **`60 fps / 8000 kbps`** VA-API encode (`0.946 ms` avg), `0.0%` idle HID CPU, Linux 7.0 `udmabuf` mTHP guard (`ShmemPmdMapped: 0 kB`), `macbox.slice` (`CPUWeight=400`, `16 GiB` RAM). | [macbox/README.md](macbox/README.md) |
| `blender/` | **Active** | Adaptive `blender-gfx803` wrapper with kernel source tuning & Open Data bench (Blender 5.0.0 score **395.5**, `326.3` full kernel) plus COV5/ROCm 10.1 debugging notes (originally built on Ubuntu 24.04 `llm-lab`). | [blender/README.md](blender/README.md) |
| `torch/` | **Active** | PyTorch 2.14 on ROCm 10.1 chroot (`2.2 TFLOPS` fp16 / `1.3 TFLOPS` fp32): `gfx803_ops` (pure-PyTorch `deform_conv2d` on HIP dispatch, `2.6s` chunked FP16 block SDPA) and image-to-3D ports/bakeoff (`Idol → TSDF` vs `TripoSR` `13.1–15.6s`). | [torch/README.md](torch/README.md) |
| `llm/` | **Active** | GPU-accelerated LLM serving on RX 570 8GB — Mesa RADV Vulkan `llama.cpp` (`build-llama-vulkan.sh`, `run-llama-vulkan.sh`, `bench-llm.sh`) for quantized GGUFs (avoiding Polaris `v_dot4` HIP gaps), ROCm 10.1 chroot `vLLM v0.29.0+gfx803` (`run-vllm.sh`), systemd templates, `ik_llama.cpp`/decision-index patches, and retired VM 130 `archive/`. | [llm/README.md](llm/README.md) |

## Directory Tree

```text
rocm-gfx803/
├── proxmox/                      # PVE host VFIO modprobe, host-invtsc CPU model, VM 1053 & retired VM 130 configs
├── rocm/                         # Unified ROCm runtime tooling, verification & patches
│   ├── setup-rocm.sh             # Host ROCm 6.4.4 installer (Ubuntu 24.04 & 26.04 GCC 16 / libxml2 fixes)
│   ├── rocm10-chroot             # Private mount-namespace (unshare -m) wrapper + Linux 7.0 H2D mitigation
│   ├── rocm10-bin/               # Chroot compiler shim (hipcc via ROCm 10.1 AMD clang 24)
│   ├── build-rocr10.sh           # Fetches Schaka ROCr patches upstream & builds r800 libhsa-runtime64.so
│   ├── oci_pull.py               # Unprivileged OCI image rootfs puller (no Docker required)
│   ├── verify-gfx803.sh          # End-to-end host + ROCm 10.1 chroot verification (PyTorch/Triton/ORT/vLLM)
│   ├── rocr-r800-addrlib.patch   # Clean-room 3-file r800 addrlib image/texture restoration patch
│   └── UPSTREAM.txt              # Pinned upstream commits for rocm-systems, ROCR-Runtime 6.4.4, Schaka fork
├── blender/
│   ├── workstation-5.2/          # Active Blender 5.2.2 LTS zero-wrapper $ORIGIN/lib COV4 stack & benchmarks
│   ├── scripts/                  # Adaptive wrapper (blender-gfx803), kernel tuning & Open Data bench
│   ├── shim/                     # HIP compute-capability shim (hipshim.c)
│   └── tests/                    # HIP smoke, scratch, flatpriv, memory & SoA microbenchmarks
├── 3dgs-hip/                     # Native HIP 3DGS/2DGS trainer (v3 kernels, prototypes, hull_prune.py, benchmarks)
├── asr/                          # Korean ASR FastAPI server (Triton wave64), systemd template & 17-model bakeoff
├── macbox/                       # Pinned upstream reims-vgpu/QEMU patches, guest scripts, config & systemd units
├── torch/                        # gfx803_ops, Idol/TripoSR/Hunyuan3D patches, bakeoff & helper scripts
└── llm/                          # Active GPU-accelerated LLM serving (Vulkan llama.cpp & ROCm 10.1 vLLM)
    ├── build-llama-vulkan.sh     # Mesa RADV Vulkan llama.cpp builder
    ├── run-llama-vulkan.sh       # Vulkan llama-server launcher for quantized GGUFs
    ├── run-vllm.sh               # ROCm 10.1 chroot vLLM v0.29.0+gfx803 launcher
    ├── bench-llm.sh              # LLM throughput/latency benchmark runner
    ├── systemd/                  # Systemd service templates for Vulkan llama.cpp & vLLM
    ├── patches/                  # llama.cpp, ik_llama.cpp & decision-index patches
    └── archive/                  # Retired VM 130 (llm-lab) archive (bin/, system/, misc/)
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

## Ecosystem Comparison & Upstream Credits

This repository is a **complementary downstream consumer** of [`Schaka/rocm-gfx803`](https://github.com/Schaka/rocm-gfx803), not a competing ROCm distribution. Credit goes to **`Schaka/rocm-gfx803`** for the foundational upstream ROCm 10.1 / PyTorch 2.14 / Triton / MIGraphX / ONNX Runtime / vLLM compiler & runtime fixes and prebuilt GHCR OCI images — we pull their published image Docker-free via `rocm/oci_pull.py` + `rocm/rocm10-chroot` (and fetch their ROCr patches upstream in `rocm/build-rocr10.sh`) rather than duplicating their CI build pipeline. For users specifically looking for standalone DIY ROCm 6.4.0 Dockerfiles for self-hosted AI web apps (**Ollama + Open WebUI**, **ComfyUI**, **WhisperX**), see [`robertrosenbusch/gfx803_rocm`](https://github.com/robertrosenbusch/gfx803_rocm).

| Dimension | [`Schaka/rocm-gfx803`](https://github.com/Schaka/rocm-gfx803) | [`robertrosenbusch/gfx803_rocm`](https://github.com/robertrosenbusch/gfx803_rocm) | `minpeter/rocm-gfx803` (this repo) |
|---|---|---|---|
| **Primary Focus** | Prebuilt modern ROCm 10.x compute/AI stack & low-level correctness fixes for RX 460–590 | DIY Dockerfiles for self-hosted AI web apps with zero host ROCm install | End-to-end single-GPU multi-tenant RX 570 8GB workstation stack (compute, rendering, AI, virtualized GPU) |
| **ROCm / Base OS** | **ROCm 10.1.0** (`ubuntu-26.04`; archived `6.4.4` / `7.14`) | **ROCm 6.4.0** (`ubuntu-24.04`; archived `5.4–6.3.4`, experimental `6.4.1`/`7.0`) | Dual runtime: Host **ROCm 6.4.4** (Ubuntu 26.04.1 / Linux 7.0 + ROCm 7.1 isolation) + **ROCm 10.1** chroot (via Schaka) + Mesa RADV/VA-API |
| **Packaging** | Prebuilt **GHCR OCI / Docker images** (`docker buildx bake` CI) | **DIY Dockerfiles** (local build ~1–3 h, 40–50 GB disk; no prebuilt registry images) | **Docker-free** host APT script (`setup-rocm.sh`) + `oci_pull.py` + `unshare -m` chroot + native HIP/C/systemd (Docker only for `macbox`) |
| **Runtime & Patches** | Extensive `rocm-systems` fixes (legacy doorbell, TC fence, H2D/D2H staged copies, SDMA `sfence`, 131K AQL ring), `libgfx803_sgemm_shim.so`, Tensile/MIOpen/rocSOLVER fixes, validation suites | Recompiled stock `rocBLAS` (`rocm-6.4.0`) + env overrides (`HSA_OVERRIDE_GFX_VERSION`, `ROC_ENABLE_PRE_VEGA`); no ROCr/MIOpen/Tensile patches | Consumes Schaka's ROCm 10.1 stack + clean-room 3-file **`rocr-r800-addrlib.patch`** (HSA image/texture support), Linux 7.0 H2D mitigation (`GPU_PINNED_MIN_XFER_SIZE=4096`), Blender `$ORIGIN/lib` + COV4, `verify-gfx803.sh` |
| **PyTorch / Triton / ORT / vLLM** | **PyTorch 2.14** (`torchvision 0.28`, `torchaudio 2.11`), **4 core Triton GCN3 patches**, **MIGraphX**, **ORT `1.29.0`** on `latest-gfx803` (`1.31.1` on PR #13), vendored **vLLM `v0.29.0`**, `llama-cpp-gfx803` packed-`dp4a` patch | **PyTorch 2.6.0** (local wheel build), **Ollama `v0.9.0` + Open WebUI**, `llama.cpp` HIP Dockerfile; no Triton / MIGraphX / ORT / vLLM | Uses Schaka's **PyTorch 2.14 / ORT / MIGraphX / vLLM** rootfs + **`gfx803_ops`** (`deform_conv2d`, chunked FP16 SDPA) & **custom Triton wave64 FP16 kernels** (~32× decode attention, ~199 GB/s) |
| **LLM Serving** | Vendored **vLLM `v0.29.0`** in ROCm 10.1 rootfs + `llama-cpp-gfx803` packed-`dp4a` HIP patch | **Ollama `v0.9.0` + Open WebUI** and `llama.cpp` HIP Dockerfiles (no vLLM) | **Active** Mesa RADV Vulkan `llama.cpp` builder/launcher/bench (`llm/`), **ROCm 10.1 chroot `vLLM v0.29.0+gfx803`** launcher, systemd templates, and **`ik_llama.cpp`** hybrid MoE patches |
| **2D / 3D / Speech Workloads** | Not packaged (underlying PyTorch/MIOpen/ORT stack works) | **ComfyUI** (+ Manager) and **WhisperX** (`CTranslate2-rocm` + WebUI) Dockerfiles | **Korean ASR API** (`qwen3_asr_1.7b_ko`, 14.30–15.36× RT, 17-model bakeoff), **PyTorch 3D** (`Idol → TSDF`, `TripoSR`), optional **ComfyUI** chroot recipe |
| **Blender & Native HIP 3DGS** | No (no `r800` addrlib image support on ROCm 10.1) | No | **Blender 5.2.2 LTS Cycles HIP** (COV4, 2.53× vs 24T CPU, OIDN isolation) + **zero-PyTorch native HIP 3DGS/2DGS** (`<760 MiB` VRAM, `29.181 dB` ALCC-PSNR) |
| **macOS vGPU / Android GPU / Proxmox VFIO** | Bare-metal hardware tooling (PCIe ASPM, mining VBIOS MCLK study, reference `amdkfd` patches); no VFIO / macOS / Android | Linux kernel regression matrix (`6.13–6.14` vs `>=6.12.21` / `>=6.15.8`), PCIe atomics & multi-GPU notes; no VFIO / macOS / Android | **Proxmox VE 9.3 VFIO** (single-function `.0` AtomicOps, `custom-host-invtsc`, `kvm_amd.avic=N`), nested **macOS Tahoe 26.7.3** (`macbox`/`reims-vgpu`, VA-API), headless **Android GPU** + Simlock, host/kernel diagnostics |

## License

This repository is licensed under the MIT License — see [`LICENSE`](LICENSE) for details.

Note: Upstream patches under `rocm/`, `torch/patches/`, `macbox/patches/`, and
`llm/patches/` remain subject to their respective upstream project
licenses.
