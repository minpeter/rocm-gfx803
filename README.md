![rocm-gfx803 — A $50 Polaris card running ROCm 10.1, PyTorch 2.14, Blender 5.2 LTS, and native HIP 3DGS on Radeon RX 570 8 GiB](assets/hero.png)

*Right: rendered live on Radeon RX 570 8 GiB in 52.5s with Blender 5.2.2 LTS Cycles HIP (Thin-Film Interference, MNEE Shadow Caustics, Metallic F82 tint, AgX).*

# rocm-gfx803

**Turnkey ROCm 10.1 + PyTorch 2.14 runtime and verified workstation stack for AMD Polaris (`gfx803`: RX 470 / 480 / 570 / 580 / 590)** — available as a **1-command GHCR Docker image (`ghcr.io/minpeter/rocm-gfx803`)**, a **Docker-free `unshare -m` chroot (`rocm/rocm-run`)**, and **prebuilt GitHub Releases** on bare-metal Linux or Proxmox VE VFIO.

Built on top of [`Schaka/rocm-gfx803`](https://github.com/Schaka/rocm-gfx803)'s ROCm 10.1 compiler/runtime fixes, this distribution adds restored **`r800` addrlib HSA image/texture support (`imageSupport=1`)**, zero-overhead auto-loaded **`gfx803_ops`** (eliminating the live `torch.topk` page-0 GPU VM fault and providing `deform_conv2d` + chunked FP16 SDPA), **Linux 7.0 KFD H2D hang mitigation**, and an **18-check hardware verifier (`--json`)** — then proves the stack end-to-end across Blender 5.2 Cycles HIP, native HIP 3DGS/2DGS, Triton wave64 `Qwen3-ASR`, vLLM/Vulkan LLMs, PyTorch 3D inference, and shared macOS Tahoe + Android GPU acceleration on a single $50 8 GiB card.

## Why Start Here? (Turnkey Fixes Beyond Stock Upstream)

| Capability | Stock `Schaka/rocm-gfx803` (`latest-gfx803`) | `minpeter/rocm-gfx803` (`ghcr.io/minpeter/rocm-gfx803` / `rocm/rocm-run`) |
|---|---|---|
| **HSA Image / Texture Support** | `imageSupport=0` (`r800` addrlib removed in ROCm 7+) | **`imageSupport=1`, `maxTex2D=16384`** via clean-room 3-file `rocr-r800-addrlib.patch` (prebuilt in image & Releases) |
| **`torch.topk` on Small Inputs** | Page-0 GPU VM fault (`hipErrorIllegalAddress`) on `[2, 4], k=2` (PR #8 open) | **Fixed out of the box** via zero-overhead lazy `gfx803_ops` `aten::topk` override (full `AutogradCUDA` backward parity) |
| **Missing Ops, FlashAttn-2, Split-KV & W4A16** | No GPU `torchvision::deform_conv2d`; O(N²) math SDPA takes `4.9 GiB` / OOMs on long sequences; no native INT4 or zero-JIT fused ops | **`gfx803_ops` + 3 ABI-independent native HIP libs (60 zero-spill kernels)**: Wave64 **FlashAttention-2** `L=8192` causal **`35.05 ms`** (`1.96 TF`, **`8.70×` faster, `308×` less VRAM** vs `305.1 ms / 4,936 MiB`), **Split-KV FlashDecoding** `Sq=1, Skv=8192` GQA **`0.357 ms`** (**`19.64×`** vs Math / **`16.84×`** vs FA2, `94.0 GB/s`), **W4A16 INT4 GEMV** (**`2.28×`** `M=1` FFN, `109.5 GB/s`, **`3.88×`** weight VRAM), 1-line **`optimize_model()`** (**`1.93×`** decode `167.5→323.0 tok/s`, **`2.44×`** VRAM), & zero-JIT **SwiGLU `180.6 GB/s` / RMSNorm `162.6 GB/s` / RoPE `156.9 GB/s`** |
| **Why Upgrade Base (PR #13)** | Default `latest-gfx803` still sits on `8fdcf7b1` (Linux 7.0 H2D hang without `GPU_PINNED_MIN_XFER_SIZE=4096`) | **Pinned to PR #13 (`rocm10.1-gfx803-pr13@sha256:e4f59cf9...`)**: **live-verified native Linux 7.0 `h2d-staged-copy`** (`GPU_PINNED_MIN_XFER_SIZE=0` passes `4MB H2D+D2H` with `0.0` error) + D2H non-zero offset fix + **pre-baked 1,449-shape MIOpen `gfx803_32`/`36` FindDB** |
| **PyTorch Version** | **PyTorch `2.14.0`** (`torch.topk` crashes on `[2,4], k=2`; `2.15` still draft PR #10) | **`:latest` (`PyTorch 2.14` + `vLLM`/`ORT`) AND `:pytorch2.15` (`PyTorch 2.15.0 + torchvision 0.29.2 + torchaudio 2.11.1`, native C++ `torch.topk`, Wave64, `_int_mm`, 0 VM faults)** |
| **Unified FP32 + FP16 GEMM & GEMV Shim** | Stock rocBLAS FP16 (`2.26 TF` NN, `0.05 TF` @ `4096³ TN`, `27 GB/s` decode GEMV) + opaque FP32 shim (`0.17–0.57 TF`) | **Clean-room MIT 4-tier `v_mac_f32` zero-spill HIP shim ([`rocm/sgemm-shim/`](rocm/sgemm-shim/README.md), 124 kernels / 0 spills)**: **`4.33 TFLOPS`** FP16 (`84.6%` peak, **`86.6×`** @ `4096³ TN`), **`4.00 TFLOPS`** FP32 (`23.4×` TN), **`192.5 GB/s`** Tier-0 Wave64 LLM decode GEMV (`85.9%` GDDR5 peak, **`6.8×`** vs rocBLAS, `121.4 tok/s`), **`27×`** Split-K, **`8.46×`** FP16 LLM training (`816→96.5 ms`), baked into GHCR |
| **Zero-Boilerplate Launch & QA** | Manual env vars (`HSA_OVERRIDE_GFX_VERSION`, `LD_PRELOAD`, `TORCH_BLAS_PREFER_HIPBLASLT`) | **1-line `curl \| sh` / Nix Flake / Arch AUR zero-clone Rust [`gfx803`](cli/README.md) CLI `v0.5` (`doctor`/`top`/`guard`/`perf`/`tune`/`bench v2`/`report`/`run --pytorch215`), 184-kernel 0-spill/0-`v_fma_f32` CI gate, 5 Compose apps, 10 live [`examples/`](examples/README.md), [Interactive Dashboard](https://v1.minpeter.uk/rocm-gfx803/), & [4.33 TFLOPS Deep-Dive](docs/HOW_WE_HIT_4_33_TFLOPS_ON_RX570.md) ([한국어](docs/HOW_WE_HIT_4_33_TFLOPS_ON_RX570.ko.md))** |

## 5-Minute Quick Start

Tested on **Ubuntu 24.04 / 26.04 LTS** (bare-metal Linux or inside a **Proxmox VE VFIO guest** — see [Proxmox VE RX 570 (`gfx803`) Passthrough Quick Notes](#proxmox-ve-rx-570-gfx803-passthrough-quick-notes)). Ensure your user belongs to `render` and `video` (`sudo usermod -aG render,video $USER`).

### Option A — 1-Command Docker & 1-Click Apps *(Fastest, Zero Env Boilerplate)*

```bash
# Quick PyTorch 2.14 (:latest) OR PyTorch 2.15.0+gfx803 (:pytorch2.15) smoke test
docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add=video --group-add=render \
  ghcr.io/minpeter/rocm-gfx803:latest \
  python -c "import torch; print(torch.cuda.get_device_name(0), torch.topk(torch.randn(2,4,device='cuda'), 2))"

# Or pull the dedicated PyTorch 2.15.0 + torchvision 0.29.2 + torchaudio 2.11.1 image directly
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add=video --group-add=render \
  ghcr.io/minpeter/rocm-gfx803:pytorch2.15 \
  python -c "import torch, torchvision, torchaudio; print(torch.__version__, torchvision.__version__, torchaudio.__version__)"

# Or install the zero-clone Rust CLI (auto-uses local rootfs or falls back to Docker)
curl -fsSL https://raw.githubusercontent.com/minpeter/rocm-gfx803/main/cli/install.sh | sh
gfx803 doctor --strict && gfx803 report

# Run the full in-container hardware & ROCm 10.1 + r800 verification suite
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add=video --group-add=render \
  ghcr.io/minpeter/rocm-gfx803:latest verify-gfx803 --check-r800

# 1-Click Web Apps (ComfyUI :8188, Vulkan llama.cpp :8080 + Open WebUI :3000, vLLM :8000, Qwen3-ASR :8787)
docker compose -f rocm/compose.comfyui.yml up
# docker compose -f rocm/compose.llama-vulkan.yml --profile webui up
# VLLM_MODEL=Qwen/Qwen2.5-3B-Instruct docker compose -f rocm/compose.vllm.yml up
# docker compose -f rocm/compose.qwen3-asr.yml up
```

### Option B — Docker-Free `unshare -m` Chroot + 1-Command `rocm/rocm-run`

```bash
git clone https://github.com/minpeter/rocm-gfx803.git && cd rocm-gfx803

# Pull the turnkey OCI rootfs without Docker (or pull Schaka + build/download r800 ROCr)
python3 rocm/oci_pull.py minpeter/rocm-gfx803 latest ~/rocm10/rootfs

# Run Python, PyTorch, vLLM, or an interactive shell with r800 + SGEMM shim + gfx803_ops preconfigured
./rocm/rocm-run python -c "import torch; print(torch.cuda.get_device_name(0), torch.topk(torch.randn(2,4,device='cuda'), 2))"

# Run all 18 live host + ROCm 10.1 + r800 checks (optional: --json verify.json)
./rocm/verify-gfx803.sh --check-r800

# Or use the zero-dependency Rust CLI (doctor, run, verify, pull, 5 live GPU examples)
cargo build --manifest-path cli/Cargo.toml --release
./cli/target/release/gfx803 doctor --strict
./cli/target/release/gfx803 examples --all
```

### Option C — Host ROCm 6.4.4 *(for Bare-Metal Blender 5.2 Cycles HIP & Native HIP 3DGS)*

```bash
./rocm/setup-rocm.sh        # Ubuntu 24.04 / 26.04 APT + pin (run 'newgrp render' after first install)
./rocm/verify-gfx803.sh --host-only
```

*Prebuilt **`PyTorch 2.15.0 + torchvision 0.29.2 + torchaudio 2.11.1` (`+gfx803`) wheels** (`cp312`, Linux x86_64, ROCm 10.1), **zero-dependency Rust `gfx803` CLI `v0.5`** (`gfx803-linux-x86_64`, plus [Nix Flake & Arch AUR](packaging/README.md)), `libgfx803_sgemm_shim.so` (4.33 TF), `libgfx803_flash_attn.so` (`8.70×` prefill / `19.64×` Split-KV decode), `libgfx803_w4a16.so` (`2.28×` INT4 decode / `3.88×` VRAM), `libgfx803_fused_ops.so` (`180.6 GB/s` zero-JIT SwiGLU), `libhsa-runtime64` (`r800`) tarballs, `gfx803_ops` wheels, Blender 5.2.2 Cycles HIP COV4 kits, and zero-PyTorch `hip_3dgs_v3` binaries are published on [GitHub Releases](https://github.com/minpeter/rocm-gfx803/releases). For 10 live-verified GPU workloads see **[`examples/`](examples/README.md)**; for the hardware RCA ledger see **[`docs/GFX803_ENGINEERING_REFERENCE.md`](docs/GFX803_ENGINEERING_REFERENCE.md)**; for the full kernel engineering write-up see **[`docs/HOW_WE_HIT_4_33_TFLOPS_ON_RX570.md`](docs/HOW_WE_HIT_4_33_TFLOPS_ON_RX570.md)** ([한국어](docs/HOW_WE_HIT_4_33_TFLOPS_ON_RX570.ko.md)) & **[`docs/UPSTREAM_PR_PACK.md`](docs/UPSTREAM_PR_PACK.md)**.*

## Proven Workloads — Verified Highlights on RX 570 8 GiB

| Workload | Engineering Breakthrough | Verified on RX 570 8 GiB | Module |
|---|---|---|---|
| **ROCm 10.1 Turnkey Runtime + PyTorch 2.14 / 2.15** | `rocm/Dockerfile` + `Dockerfile.pytorch215` (GHCR) + `r800` addrlib + 184 zero-spill Wave64 HIP kernels (GEMM/GEMV/Split-K, FlashAttn-2/Split-KV, W4A16 INT4, zero-JIT fused ops) + 1-line `optimize_model()` + pre-baked MIOpen FindDB + Rust `gfx803` CLI | **`4.33 TF`** FP16 (**`86.6×`** TN), **`4.00 TF`** FP32, **`192.5 GB/s`** GEMV, **`35.05 ms` (`8.70×`)** FlashAttn-2 `L=8192`, **`0.357 ms` (`19.64×`)** Split-KV `8K`, **`2.28×`** W4A16 (`3.88×` VRAM), **`1.93×`** `optimize_model()`, **`180.6 GB/s`** SwiGLU, **`18/18`** checks | [`rocm/`](rocm/README.md), [`rocm/sgemm-shim/`](rocm/sgemm-shim/README.md), [`torch/`](torch/README.md) |
| **Blender 5.2.2 LTS Cycles HIP** | `-mcode-object-version=4` (COV4) fix for LLVM 19 page-0 fault, `$ORIGIN/lib` shim, OIDN ROCm 7.1 isolation | **`52.5s`** optical caustics (1600×900, 176 spp + OIDN); **`13.03s`** PBR+Glass+SSS; **`36.05s`** 1080p + OIDN *(2.53× / 2.26× vs contended 24T CPU under 3 bg renders)* | [`blender/workstation-5.2/`](blender/workstation-5.2/README.md) |
| **Zero-PyTorch Native HIP 3DGS / 2DGS** | Wave64 `__shfl` reductions (64× fewer global atomics), `-99.2% v_fma_f32` / `0 HW_REG_MODE` ISA opt, AbsGS, PPISP-lite, 2DGS flat-surfel + 3D hull pruner | **`<760 MiB` VRAM**, **`29.181 dB` ALCC-PSNR**, `9.41 it/s` (`237,444` splats, `6.028 MiB` SPZ), **9/9** GPU finite-diff grad selftest PASS | [`3dgs-hip/`](3dgs-hip/README.md) |
| **`Qwen3-ASR` (0.6B/1.7B) Triton Wave64 Engine** | Custom Triton FP16 GQA flash-decode (~32× faster) & small-M GEMM/GEMV kernels + BACO reset recovery | **`~199 GB/s`** (~90% peak BW), **`14.3–15.4×` realtime** @ `B=8`, #1 **`2.08%` CER** (17-model bakeoff) | [`asr/`](asr/README.md) |
| **GPU-Accelerated LLM Serving** | Mesa RADV Vulkan `llama.cpp` (bypassing Polaris `v_dot4` HIP gaps) + ROCm 10.1 `vLLM 0.29.0+gfx803` | Live `RADV POLARIS10` (Mesa 26.0.8) + `vLLM 0.29.0+gfx803`; 7B–9B `Q4_K_M` offload, `bench-llm.sh` & hybrid MoE | [`llm/`](llm/README.md) |
| **Shared macOS Tahoe + Android GPU** | `macbox`/`reims-vgpu` Linux 7.0 `udmabuf` mTHP guard (`ShmemPmdMapped: 0 kB`) + VA-API + headless Xwayland `-gpu host` | **`14s`** cold boot, **`27.1 fps`** GlassBench (`gt100ms=0`), **`60 fps / 8000 kbps`** VA-API | [`macbox/`](macbox/README.md) |

![Measured Korean STT and Native HIP 3DGS benchmarks on Radeon RX 570 8 GiB](assets/benchmarks.png)

## Live RX 570 Proof — Modern Blender 5.2 Cycles

![Blender 5.2.2 LTS Cycles HIP features rendered live on Radeon RX 570 8 GiB](assets/blender52-features.png)

Both renders exercise Cycles features introduced after AMD Polaris OpenCL support ended in Blender 3.0 (2021) — Blender 4.2+ Thin-Film Interference and Ray Portal BSDF, plus Blender 5.0+ Unbiased Null-Scattering heterogeneous volumes (`volume_estimate_extrema`) — running natively on one RX 570 8 GiB via [`blender/workstation-5.2/`](blender/workstation-5.2/README.md). Re-render both scenes on your own Polaris GPU with [`optical_caustics.py`](blender/workstation-5.2/scenes/optical_caustics.py) (hero & left) and [`null_volume_portal.py`](blender/workstation-5.2/scenes/null_volume_portal.py) (right).

## Reproducibility Scope

| Tier | Modules | What to Expect |
|---|---|---|
| **Scripted & reproducible on Ubuntu 24.04 / 26.04 Polaris 8 GiB** | [`rocm/`](rocm/README.md), [`blender/workstation-5.2/`](blender/workstation-5.2/README.md), [`llm/`](llm/README.md) | Scripted setup for host ROCm 6.4.4 (Ubuntu APT) + `unshare -m` ROCm 10.1 OCI chroot + `r800` addrlib patch + 18-check verifier, source/script build for Blender 5.2.2 LTS Cycles HIP COV4 (no prebuilt release binaries), and Mesa RADV Vulkan `llama.cpp` + ROCm 10.1 `vLLM` serving. |
| **Reference engineering blueprints** *(bring your own weights, COLMAP scene, or kernel/host config)* | [`3dgs-hip/`](3dgs-hip/README.md), [`asr/`](asr/README.md), [`torch/`](torch/README.md), [`macbox/`](macbox/README.md), [`proxmox/`](proxmox/README.md) | Working source, custom HIP/Triton kernels, patches, and benchmark harnesses for native HIP 3DGS/2DGS, Triton wave64 `Qwen3-ASR`, `gfx803_ops` & 3D pipelines, Linux 7.0 `udmabuf` `macbox` vGPU, and optional Proxmox VFIO. |

## Architecture

```mermaid
flowchart TB
    subgraph Host["Hardware / Host Layer"]
        HostMode["Bare-Metal Linux OR Proxmox VE VFIO (Optional)"]
        GPU["AMD Polaris 8GB (gfx803: RX 470 / 480 / 570 / 580 / 590)"]
        HostMode --> GPU
    end

    subgraph Linux["Linux Environment (Ubuntu 24.04 / 26.04 LTS)"]
        subgraph Runtime["Shared GPU Runtime Layer"]
            R6["Host ROCm 6.4.4 (amdgpu / amdkfd)"]
            R10["ROCm 10.1 + PyTorch 2.14 (unshare chroot)"]
            Mesa["Mesa RADV / radeonsi / VA-API (renderD128)"]
        end

        subgraph Workloads["Workloads"]
            Blender["Blender 5.2.2 LTS (Cycles HIP COV4 & EEVEE)"]
            GS["Native HIP 3DGS / 2DGS (<760 MiB VRAM)"]
            LLM["GPU-Accelerated LLM (Vulkan llama.cpp & ROCm 10.1 vLLM)"]
            ASR["Qwen3-ASR Engine & API (Triton Wave64 FP16 & 17-Model Bakeoff)"]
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

## Repository Overview

| Directory | Status | Module Role & Key Components | Docs |
|---|---|---|---|
| `proxmox/` | **Active** | Optional Proxmox VE 9.3.0 VFIO single-function `.0` passthrough (`pve-modprobe.conf`), `custom-host-invtsc` CPU model for nested KVM, `kvm_amd.avic=N`, and sanitized reference VM configs. | [proxmox/README.md](proxmox/README.md) |
| `rocm/` | **Active** | Unified ROCm runtime layer: host ROCm 6.4.4 installer (`setup-rocm.sh` for Ubuntu 24.04/26.04 with ROCm 7.1 coexistence), `oci_pull.py` + private-namespace `rocm10-chroot` (no Docker daemon, with Linux 7.0 H2D hang mitigation), clean-room 3-file `rocr-r800-addrlib.patch` restoring HSA image/texture support, `verify-gfx803.sh`, and kernel/hardware diagnostics. | [rocm/README.md](rocm/README.md) |
| `blender/workstation-5.2/` | **Active (Recommended)** | Recommended Blender 5.2+ Cycles HIP stack: zero-wrapper `$ORIGIN/lib` shim, precompiled `-mcode-object-version=4` (`256/84`) kernel fixing the LLVM 19 COV5 page-0 fault, OIDN ROCm 7.1 isolation, and reproducible CPU-vs-HIP render suites. | [blender/workstation-5.2/README.md](blender/workstation-5.2/README.md) |
| `blender/` | **Active (Wrapper & 5.0 Tools)** | Adaptive `blender-gfx803` wrapper, kernel source tuning, Blender 5.0 Open Data benchmark harness, HIP compute-capability shim (`hipshim.c`), and COV5/ROCm 10.1 debugging notes. | [blender/README.md](blender/README.md) |
| `3dgs-hip/` | **Active** | Zero-PyTorch native ROCm 6.4.4 HIP 3DGS / 2DGS flat-surfel trainer (wave64 reductions, AbsGS, PPISP-lite, fused SH-rest backward+Adam, SPZ export, and 3D hull pruner), sized to coexist alongside ASR on one 8 GiB card. | [3dgs-hip/README.md](3dgs-hip/README.md) |
| `asr/` | **Active** | `Qwen3-ASR` (0.6B/1.7B) custom Triton wave64 FP16 inference engine, production OpenAI-compatible API server with unattended BACO GPU reset auto-recovery, and the 17-model 8 GiB Korean STT bakeoff harness. | [asr/README.md](asr/README.md) |
| `macbox/` | **Active** | Nested macOS Tahoe (`reims-vgpu` + `metal2vulkan` + `qemu-reims-vgpu`) with Xcode + iOS Simulator pool, headless Xwayland Android GPU, Simlock, VA-API streaming, Linux 7.0 `udmabuf` mTHP guard, and systemd resource isolation (`macbox.slice`). | [macbox/README.md](macbox/README.md) |
| `torch/` | **Active** | PyTorch 2.14 workflows on the ROCm 10.1 chroot: `gfx803_ops` (pure-PyTorch `deform_conv2d` on HIP dispatch, sort-backed `aten::topk` workaround for the `Schaka #8` page-0 VM fault, and chunked FP16 block SDPA) plus image-to-3D ports, patches, and turntable bakeoffs (`Idol → TSDF`, `TripoSR`, `Hunyuan3D-2.1`, `TripoSG`, `InstantMesh`, `SF3D`, `SPAR3D`). | [torch/README.md](torch/README.md) |
| `llm/` | **Active** | Dual-path LLM serving on Polaris 8GB: Mesa RADV Vulkan `llama.cpp` builder/launcher/bench (avoiding Polaris `v_dot4` HIP gaps), ROCm 10.1 chroot `vLLM` launcher, systemd templates, `ik_llama.cpp`/decision-index patches, and standalone diagnostics (`tools/`). | [llm/README.md](llm/README.md) |

## Directory Tree

```text
rocm-gfx803/
├── proxmox/                      # Optional PVE host VFIO modprobe, host-invtsc CPU model, reference Proxmox VM configs
├── rocm/                         # Unified ROCm runtime tooling, verification & patches
│   ├── Dockerfile                # Turnkey GHCR ROCm 10.1 PR #13 image (digest-pinned, +r800, +gfx803_ops autoload)
│   ├── compose.comfyui.yml       # 1-click Docker Compose for ComfyUI on ghcr.io/minpeter/rocm-gfx803 (:8188)
│   ├── compose.llama-vulkan.yml  # 1-click Mesa RADV Vulkan llama-server (:8080) + optional Open WebUI (:3000)
│   ├── compose.qwen3-asr.yml     # 1-click Qwen3-ASR Triton Wave64 OpenAI STT API (:8787)
│   ├── compose.vllm.yml          # 1-click Docker Compose for OpenAI-compatible vLLM 0.29.0+gfx803 (:8000)
│   ├── setup-rocm.sh             # Host ROCm 6.4.4 installer (Ubuntu 24.04 & 26.04 GCC 16 / libxml2 fixes)
│   ├── rocm-run                  # 1-command chroot runner (auto-sets env, /opt/venv/bin, r800, SGEMM shim, gfx803_ops)
│   ├── rocm10-chroot             # Private mount-namespace (unshare -m) wrapper + Linux 7.0 H2D mitigation
│   ├── rocm10-bin/               # Chroot compiler shim (hipcc via ROCm 10.1 AMD clang 24)
│   ├── build-rocr10.sh           # Fetches Schaka ROCr patches upstream & builds r800 libhsa-runtime64.so
│   ├── oci_pull.py               # Unprivileged OCI image rootfs puller (no Docker required)
│   ├── verify-gfx803.sh          # 18-check end-to-end verifier (--host-only, --check-r800, --json)
│   ├── rocr-r800-addrlib.patch   # Clean-room 3-file r800 addrlib image/texture restoration patch
│   └── UPSTREAM.txt              # Pinned upstream commits for rocm-systems, ROCR-Runtime 6.4.4, Schaka fork
├── blender/
│   ├── workstation-5.2/          # Active (Recommended): Blender 5.2.2 LTS zero-wrapper $ORIGIN/lib COV4 stack & benchmarks
│   ├── scripts/                  # Active (Wrapper & 5.0 Tools): blender-gfx803 wrapper, kernel tuning & Open Data bench
│   ├── shim/                     # HIP compute-capability shim (hipshim.c)
│   └── tests/                    # HIP smoke, scratch, flatpriv, memory & SoA microbenchmarks
├── 3dgs-hip/                     # Native HIP 3DGS/2DGS trainer (v3 kernels, prototypes, hull_prune.py, benchmarks)
├── asr/                          # Qwen3-ASR (0.6B/1.7B) Triton wave64 FP16 engine, OpenAI-compatible API & Korean 17-model bakeoff
├── macbox/                       # Pinned upstream reims-vgpu/QEMU patches, guest scripts, config & systemd units
├── torch/                        # gfx803_ops, Idol/TripoSR/Hunyuan3D patches, bakeoff & helper scripts
└── llm/                          # Active GPU-accelerated LLM serving (Vulkan llama.cpp & ROCm 10.1 vLLM)
    ├── build-llama-vulkan.sh     # Mesa RADV Vulkan llama.cpp builder
    ├── run-llama-vulkan.sh       # Vulkan llama-server launcher for quantized GGUFs
    ├── run-vllm.sh               # ROCm 10.1 chroot vLLM v0.29.0+gfx803 launcher
    ├── bench-llm.sh              # LLM throughput/latency benchmark runner
    ├── systemd/                  # Systemd service templates for Vulkan llama.cpp & vLLM
    ├── patches/                  # llama.cpp, ik_llama.cpp & decision-index patches
    └── tools/                    # Standalone diagnostics (gguf-meta.py, hybrid-diag.sh, stream.c)
```

## Proxmox VE RX 570 (`gfx803`) Passthrough Quick Notes

*Optional for bare-metal Linux users.* Applies to AMD Polaris 10/20 (`gfx803`: **RX 470 / 480 / 570 / 580 / 590 8GB**; verified on an RX 570 8GB). See [proxmox/README.md](proxmox/README.md) for the full reference Proxmox VM configuration, `custom-host-invtsc`, and nested KVM details.

1. **PVE Host VFIO Binding** ([proxmox/pve-modprobe.conf](proxmox/pve-modprobe.conf)):
   - Bind both the Polaris GPU (`1002:67df` — shared across Ellesmere / Polaris 10 & 20 RX 470/480/570/580/590) and Ellesmere HDMI Audio (`1002:aaf0`) to `vfio-pci` on the host so `amdgpu` and `snd_hda_intel` never claim the card:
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

This repository is a **complementary downstream consumer** of [`Schaka/rocm-gfx803`](https://github.com/Schaka/rocm-gfx803), not a competing ROCm distribution. Credit goes to **`Schaka/rocm-gfx803`** for the foundational upstream ROCm 10.1 / PyTorch 2.14 / Triton / MIGraphX / ONNX Runtime / vLLM compiler & runtime fixes and prebuilt GHCR OCI images — we pull their published OCI rootfs without a Docker daemon via `rocm/oci_pull.py` + `rocm/rocm10-chroot` (`unshare -m`, and fetch their ROCr patches upstream in `rocm/build-rocr10.sh`) rather than duplicating their CI build pipeline. For other community angles, see [`robertrosenbusch/gfx803_rocm`](https://github.com/robertrosenbusch/gfx803_rocm) (standalone DIY ROCm 6.4.0 Dockerfiles for **Ollama + Open WebUI**, **ComfyUI**, **WhisperX**), [`chboishabba/gfx803_compat_graph`](https://github.com/chboishabba/gfx803_compat_graph) (Nix/Cachix Schaka integration, `torch.topk` PR #8, and MIOpen determinism probes), and [`NULL0xFF/rocm-gfx803`](https://github.com/NULL0xFF/rocm-gfx803) (Debian 13 ROCm 6.3.4 + PyTorch 2.9.1 source build notes and `LayerNorm`/cross-type GEMM diagnostics).

| Dimension | [`Schaka/rocm-gfx803`](https://github.com/Schaka/rocm-gfx803) | [`robertrosenbusch/gfx803_rocm`](https://github.com/robertrosenbusch/gfx803_rocm) | `minpeter/rocm-gfx803` (this repo) |
|---|---|---|---|
| **Primary Focus** | Prebuilt modern ROCm 10.x compute/AI stack & low-level correctness fixes for RX 460–590 | DIY Dockerfiles for self-hosted AI web apps with zero host ROCm install | End-to-end single-GPU AMD Polaris 8 GiB (RX 470/480/570/580/590) bare-metal & Proxmox VFIO workstation stack (compute, rendering, AI, virtualized GPU) |
| **ROCm / Base OS** | **ROCm 10.1.0** (`ubuntu-26.04`; archived `6.4.4` / `7.14`) | **ROCm 6.4.0** (`ubuntu-24.04`; archived `5.4–6.3.4`, experimental `6.4.1`/`7.0`) | Dual runtime: Host **ROCm 6.4.4** (Ubuntu 24.04 / 26.04 LTS, Linux 7.0 + ROCm 7.1 isolation) + **ROCm 10.1** OCI chroot (via Schaka) + Mesa RADV/VA-API |
| **Packaging** | Prebuilt **GHCR OCI / Docker images** (`docker buildx bake` CI) | **DIY Dockerfiles** (local build ~1–3 h, 40–50 GB disk; no prebuilt registry images) | **Prebuilt GHCR image (`ghcr.io/minpeter/rocm-gfx803`)** + **GitHub Releases** (`r800` ROCr tarball, `gfx803_ops` wheel) + Docker-free `oci_pull.py`/`rocm-run` + host Ubuntu APT (`setup-rocm.sh`) |
| **Runtime & Patches** | Extensive `rocm-systems` fixes (legacy doorbell, TC fence, H2D/D2H staged copies, SDMA `sfence`, 131K AQL ring), `libgfx803_sgemm_shim.so`, Tensile/MIOpen/rocSOLVER fixes, validation suites | Recompiled stock `rocBLAS` (`rocm-6.4.0`) + env overrides (`HSA_OVERRIDE_GFX_VERSION`, `ROC_ENABLE_PRE_VEGA`); no ROCr/MIOpen/Tensile patches | Consumes Schaka's ROCm 10.1 stack + clean-room 3-file **`rocr-r800-addrlib.patch`** (HSA image/texture support), Linux 7.0 H2D mitigation (`GPU_PINNED_MIN_XFER_SIZE=4096`), Blender `$ORIGIN/lib` + COV4, `verify-gfx803.sh` |
| **PyTorch / Triton / ORT / vLLM** | **PyTorch 2.14** (`torchvision 0.28`, `torchaudio 2.11`), **4 core Triton GCN3 patches**, **MIGraphX**, **ORT `1.29.0`** (PR #13 Dockerfile targets `1.31.1` on source rebuild), vendored **vLLM `v0.29.0`**, `llama-cpp-gfx803` packed-`dp4a` patch | **PyTorch 2.6.0** (local wheel build), **Ollama `v0.9.0` + Open WebUI**, `llama.cpp` HIP Dockerfile; no Triton / MIGraphX / ORT / vLLM | Consumes Schaka's **PyTorch 2.14 / ORT / MIGraphX / vLLM** rootfs + **prebuilt live-verified `PyTorch 2.15.0+gfx803` wheel** (native C++ `topk` + Wave64 + `_int_mm` + OpenBLAS/LAPACK) + **`gfx803_ops`** & **custom Triton wave64 FP16 decode/GEMM kernels** |
| **LLM Serving** | Vendored **vLLM `v0.29.0`** in ROCm 10.1 rootfs + `llama-cpp-gfx803` packed-`dp4a` HIP patch | **Ollama `v0.9.0` + Open WebUI** and `llama.cpp` HIP Dockerfiles (no vLLM) | Mesa RADV Vulkan `llama.cpp` builder/launcher/bench (`llm/`), **ROCm 10.1 chroot `vLLM v0.29.0+gfx803`** launcher, systemd templates, `ik_llama.cpp` hybrid MoE patches & diagnostics (`tools/`) |
| **2D / 3D / Speech Workloads** | Not packaged (underlying PyTorch/MIOpen/ORT stack works) | **ComfyUI** (+ Manager) and **WhisperX** (`CTranslate2-rocm` + WebUI) Dockerfiles | **`Qwen3-ASR` (0.6B/1.7B) Triton wave64 engine, OpenAI API & 17-model STT bakeoff**, **PyTorch image-to-3D** (`Idol → TSDF`, `TripoSR`, `Hunyuan3D-2.1`), optional **ComfyUI** chroot recipe |
| **Blender & Native HIP 3DGS** | No (no `r800` addrlib image support on ROCm 10.1) | No | **Blender 5.2.2 LTS Cycles HIP** (`$ORIGIN/lib` + COV4 + OIDN isolation) + **zero-PyTorch native HIP 3DGS/2DGS** (wave64 flat-surfel trainer & SPZ pipeline) |
| **macOS vGPU / Android GPU / Proxmox VFIO** | Bare-metal hardware tooling (PCIe ASPM, mining VBIOS MCLK study, reference `amdkfd` patches); no VFIO / macOS / Android | Linux kernel regression matrix (`6.13–6.14` vs `>=6.12.21` / `>=6.15.8`), PCIe atomics & multi-GPU notes; no VFIO / macOS / Android | **Proxmox VE 9.3 VFIO** (single-function `.0` AtomicOps, `custom-host-invtsc`, `kvm_amd.avic=N`), nested **macOS Tahoe 26.7.3** (`macbox`/`reims-vgpu`, VA-API), headless **Android GPU** + Simlock, host/kernel diagnostics |

## License

This repository is licensed under the MIT License — see [`LICENSE`](LICENSE) for details.

Note: Upstream patches under `rocm/`, `torch/patches/`, `macbox/patches/`, and
`llm/patches/` remain subject to their respective upstream project
licenses.
