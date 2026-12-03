# ROCm on AMD Polaris 10 (`gfx803` / RX 570)

Runtime patches, upstream commit pins, and setup notes for running both **host ROCm 6.4.4** (Ubuntu 26.04.1 LTS / Linux 7.0) and the **ROCm 10.1 (`Schaka/rocm-gfx803`) rootfs** with restored `r800` addrlib image support on an **AMD Radeon RX 570 8GB (`gfx803`)**.

## Contents

```text
rocm/
├── README.md                  # Host ROCm 6.4.4, ROCm 10.1 turnkey image/rootfs, verification, workloads & diagnostics
├── Dockerfile                 # Turnkey GHCR image (digest-pinned ROCm 10.1 PR #13 + r800 + gfx803_ops autoload)
├── compose.comfyui.yml        # 1-click Docker Compose for ComfyUI on ghcr.io/minpeter/rocm-gfx803 (:8188)
├── compose.llama-vulkan.yml   # 1-click Mesa RADV Vulkan llama-server (:8080) + optional Open WebUI (:3000)
├── compose.qwen3-asr.yml      # 1-click Qwen3-ASR Triton Wave64 OpenAI STT API (:8787)
├── compose.vllm.yml           # 1-click Docker Compose for OpenAI-compatible vLLM 0.29.0+gfx803 (:8000)
├── UPSTREAM.txt               # Pinned upstream commits for ROCm/rocm-systems, ROCm/ROCR-Runtime (6.4.4), and Schaka/rocm-gfx803
├── rocr-r800-addrlib.patch    # Clean-room 3-file patch (+22/-0) on ROCm/rocm-systems@7da43026 restoring r800 addrlib support
├── setup-rocm.sh              # Installs & pins AMD ROCm 6.4.4 HIP runtime + compiler (idempotent on Ubuntu 24.04 & 26.04)
├── oci_pull.py                # Docker-free GHCR OCI rootfs puller (parallel 64 MB resumable HTTP ranges + sha256 verify)
├── rocm-run                   # Turnkey 1-command chroot launcher (auto-sets env, /opt/venv/bin, r800, SGEMM shim, gfx803_ops)
├── rocm10-chroot              # Private mount-namespace chroot wrapper (unshare -m) with Linux 7.0 H2D hang mitigation
├── verify-gfx803.sh           # 18-check end-to-end verifier (--host-only, --check-r800, --json <path>)
├── rocm10-bin/
│   └── hipcc                  # Runs ROCm 10.1 hipcc (LLVM 24) via rocm10-chroot for host ROCm 6.4.4 / COV4 builds
└── build-rocr10.sh            # Fetches upstream ROCr patches & builds libhsa-runtime64.so (+r800 addrlib) -> ~/rocm10/rocr-gfx803
```

---

## 1. Host ROCm 6.4.4 on Ubuntu 26.04.1 LTS (`workstation`, Linux 7.0)

Host HIP workloads (Blender 5.2.2 LTS Cycles HIP, standalone HIP kernels) use **AMD ROCm 6.4.4** `noble` userspace packages paired with Ubuntu's in-tree `amdgpu`/`amdkfd` kernel driver (no DKMS).

### Installation & Pinning

Run [`setup-rocm.sh`](setup-rocm.sh) (idempotent on both Ubuntu 24.04 and Ubuntu 26.04):

- Adds AMD's `https://repo.radeon.com/rocm/apt/6.4.4 noble main` APT repository with pin priority `600` (`/etc/apt/preferences.d/rocm-pin-600`).
- Installs `hip-runtime-amd`, `hipcc`, `rocm-llvm`, `rocm-device-libs`, `rocminfo`, `rocm-smi-lib`, and `hip-dev` into `/opt/rocm-6.4.4` (`/opt/rocm -> /etc/alternatives/rocm -> /opt/rocm-6.4.4`).
- Adds `$USER` to the `render` and `video` groups. Run `newgrp render` (or log out and back in) in your current shell before invoking `/opt/rocm/bin/rocminfo` or GPU workloads so `/dev/kfd` and `/dev/dri/renderD128` group permissions take effect immediately.

### Required Ubuntu 26.04 Compatibility Fixes (Verified Live on `workstation`)

Ubuntu 26.04 ships GCC 16 and `libxml2-16`, requiring two fixes for ROCm 6.4.4 `noble` packages (both automated by `rocm/setup-rocm.sh`):

1. **C++ standard library headers for `hipcc`**:
   ```bash
   sudo apt install libstdc++-16-dev
   ```
   Without `libstdc++-16-dev`, `hipcc` (LLVM 19) cannot locate host C++ headers when GCC 16 is the active system toolchain.
2. **`libxml2.so.2` SONAME shim for `rocm-llvm`**:
   ```bash
   sudo ln -sf /usr/lib/x86_64-linux-gnu/libxml2.so.16 /opt/rocm-6.4.4/lib/llvm/lib/libxml2.so.2
   ```
   ROCm 6.4.4's `rocm-llvm` links against `libxml2.so.2`, whereas Ubuntu 26.04 provides `libxml2.so.16`.

Verify the host runtime:

```bash
/opt/rocm/bin/rocminfo | grep -E "Name: +gfx|Marketing Name"
# Name:                    gfx803
# Marketing Name:          AMD Radeon RX 570 Series
```

### Coexistence with System ROCm 7.1 (`libhsa-runtime64.so.1.18.0`)

Ubuntu 26.04 can have distro ROCm 7.1 libraries installed (`libhsa-runtime64-1` `7.1.0+dfsg-0ubuntu9` → `/usr/lib/x86_64-linux-gnu/libhsa-runtime64.so.1.18.0`). **Upstream ROCm 7.1 rejects `gfx803`'s legacy doorbell and fails on Polaris 10.**

To avoid silent fallback or HSA initialization failure:
- Bind `gfx803` binaries and shims explicitly to **`/opt/rocm-6.4.4/lib`** (via `RPATH`/`RUNPATH`, e.g., `-Wl,-rpath,/opt/rocm-6.4.4/lib`, as done in [`../blender/workstation-5.2/hip_gfx803_shim.c`](../blender/workstation-5.2/hip_gfx803_shim.c)).
- Isolate any dynamically loaded plugins that carry `DT_NEEDED: libamdhip64.so.7` (such as Blender's bundled `libOpenImageDenoise_device_hip.so*`, moved to `lib-gfx803/disabled/` by [`../blender/workstation-5.2/rebuild_gfx803.sh`](../blender/workstation-5.2/rebuild_gfx803.sh)). If a plugin pulls system ROCm 7.1 HSA into the process link-map before ROCm 6.4.4 loads, subsequent Cycles/HIP device discovery fails.

---

## 2. ROCm 10.1 (`Schaka/rocm-gfx803`) Rootfs + Custom `r800` Addrlib ROCr

For PyTorch 2.x/3D inference, modern `hipcc` (AMD clang 24), rocBLAS/MIOpen-enabled AI stacks, and ROCm 10.1 runtime testing, we run the [`Schaka/rocm-gfx803`](https://github.com/Schaka/rocm-gfx803) Ubuntu 26.04 OCI image unpacked as an unprivileged rootfs (no Docker required).

### Pulling the Rootfs (`oci_pull.py`)

[`oci_pull.py`](oci_pull.py) pulls OCI layers from GHCR using parallel 64 MiB resumable HTTP range requests with SHA-256 verification, validates archive members and OCI whiteouts against path traversal / symlink escape, and unpacks them directly without Docker:

```bash
python3 rocm/oci_pull.py \
  schaka/rocm-migraphx-ort-torch-builder \
  latest-gfx803 \
  ~/rocm10/rootfs
```

- **Automatic layer cache cleanup (`--keep-layers`)**: After all layers extract cleanly, `oci_pull.py` automatically deletes the temporary `<rootfs>.layers` blob cache (~17 GB). Pass `--keep-layers` if you want to retain the compressed layer blobs for debugging or re-extraction.
- **Pinning an immutable OCI digest or tag**: `latest-gfx803` is a moving tag. If upstream advances `latest-gfx803` beyond ROCm 10.1 (for example, to ROCm 10.2), pin a versioned tag (such as `rocm10.1-gfx803-pr13`) or an immutable manifest digest (`sha256:...`) as the second argument so your rootfs stays matched to the pinned ROCm 10.1 commits in [`UPSTREAM.txt`](UPSTREAM.txt).

### Running Inside the Rootfs (`rocm-run`, `rocm10-chroot`, & Turnkey GHCR Image)

For zero-boilerplate execution, use either the turnkey GHCR image ([`Dockerfile`](Dockerfile), published by [`.github/workflows/ghcr.yml`](../.github/workflows/ghcr.yml)) or the 1-command chroot launcher [`rocm-run`](rocm-run):

```bash
# Option 1: Docker (preconfigured env, r800 addrlib, SGEMM shim, and lazy gfx803_ops autoload)
docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add=video --group-add=render \
  ghcr.io/minpeter/rocm-gfx803:latest \
  python -c "import torch; print(torch.cuda.get_device_name(0), torch.topk(torch.randn(2,4,device='cuda'), 2))"

# Option 2: Docker-free unshare -m chroot via rocm-run
rocm/rocm-run python -c "import torch; print(torch.cuda.get_device_name(0))"
rocm/rocm-run rocminfo
rocm/rocm-run --raw python ...   # bypass r800, SGEMM shim, and gfx803_ops autoload for upstream A/B tests
```

Under the hood, [`rocm10-chroot`](rocm10-chroot) uses `sudo unshare --mount --propagation private` so `/proc`, `/sys`, `/dev`, `/run`, `/tmp`, and `$HOME` bind mounts exist **only** inside a private mount namespace for that command and never leak into host systemd `PrivateTmp`/`ProtectHome` namespaces. It also exports `GPU_PINNED_MIN_XFER_SIZE="${GPU_PINNED_MIN_XFER_SIZE:-4096}"` by default to mitigate Linux 7.0 KFD H2D hangs on the pinned `8fdcf7b1` rootfs (caller-overridable; see [Section 4](#4-linux-70-kfd-h2d-hang-mitigation-and-rootfs-upgrade-path)).

Standard `gfx803` environment inside the ROCm 10.1 rootfs (PyTorch / rocBLAS / MIOpen workloads):

```bash
rocm/rocm10-chroot env \
  HSA_OVERRIDE_GFX_VERSION=8.0.3 \
  ROC_ENABLE_PRE_VEGA=1 \
  TORCH_BLAS_PREFER_HIPBLASLT=0 \
  LD_PRELOAD=/opt/rocm/lib/libgfx803_sgemm_shim.so \
  rocminfo
```

- `HSA_OVERRIDE_GFX_VERSION=8.0.3` / `ROC_ENABLE_PRE_VEGA=1`: enable Polaris 10 agent discovery and legacy pre-Vega paths.
- `TORCH_BLAS_PREFER_HIPBLASLT=0`: keep PyTorch on `rocBLAS` instead of unsupported `hipBLASLt`.
- `LD_PRELOAD=/opt/rocm/lib/libgfx803_sgemm_shim.so`: loads the fork's `gfx803` SGEMM shim inside `/opt/rocm/lib`.
- [`rocm10-bin/hipcc`](rocm10-bin/hipcc): thin wrapper invoking `/opt/rocm/bin/hipcc` (AMD clang 24) through `rocm10-chroot` so host ROCm 6.4.4 workloads can compile COV4 kernels with ROCm 10.1's newer compiler by prepending `rocm/rocm10-bin` to `PATH`.

### Rebuilding `libhsa-runtime64` with Restored `r800` Addrlib (`build-rocr10.sh`)

ROCm 7+ removed addrlib's `r800` backend (`siaddrlib.cpp`, `ciaddrlib.cpp`, `egbaddrlib.cpp`) from ROCr's image extension. On `gfx803`, `ImageManagerKv` then fails every HSA image dimension query with `HSA_STATUS_ERROR_OUT_OF_RESOURCES`, causing CLR to disable image/texture support (breaking Blender Cycles textures and HIP/OpenCL image apps).

[`rocr-r800-addrlib.patch`](rocr-r800-addrlib.patch) records our clean-room 3-file restoration (`+22/-0` on `ROCm/rocm-systems@7da43026`: `projects/rocr-runtime/runtime/hsa-runtime/CMakeLists.txt` `+3`, `image/addrlib/src/core/addrlib.cpp` `+17`, and `image/addrlib/src/core/addrlib.h` `+2`). Upstream `Schaka/rocm-gfx803` ROCr patches are **not** vendored in git; [`build-rocr10.sh`](build-rocr10.sh) clones `Schaka/rocm-gfx803` (`8fdcf7b1`) at build time, applies its ROCr patch stack on `ROCm/rocm-systems@7da43026`, copies `r800` addrlib back from `ROCm/ROCR-Runtime@rocm-6.4.4`, applies `rocr-r800-addrlib.patch` via `git apply`, builds `libhsa-runtime64.so` inside the ROCm 10.1 rootfs (invoking `rocm/rocm10-chroot` alongside itself), and installs it to **`$ROCR10_PREFIX`** (default: **`~/rocm10/rocr-gfx803`**; legacy alias `PREFIX` is also accepted) without modifying the rootfs's own `/opt/rocm`.

Prerequisites inside `~/rocm10/rootfs`: `cmake`, `ninja-build`, `pkg-config`, `xxd`, `libdrm-dev`, `libnuma-dev`, `libelf-dev`.

```bash
# Default build workspace (WORK=~/rocr-build) and install prefix (ROCR10_PREFIX=~/rocm10/rocr-gfx803)
bash rocm/build-rocr10.sh

# Custom prefix (both WORK and ROCR10_PREFIX must resolve under $HOME, which rocm10-chroot bind-mounts)
ROCR10_PREFIX=~/rocm10/rocr-gfx803-custom bash rocm/build-rocr10.sh
```

To use the rebuilt ROCr inside `rocm10-chroot`, prepend `~/rocm10/rocr-gfx803/lib` to `LD_LIBRARY_PATH`:

```bash
rocm/rocm10-chroot env \
  LD_LIBRARY_PATH="$HOME/rocm10/rocr-gfx803/lib:/opt/rocm/lib" \
  HSA_NO_SCRATCH_RECLAIM=1 \
  HSA_DISABLE_FRAGMENT_ALLOCATOR=0 \
  ...
```

- `HSA_NO_SCRATCH_RECLAIM=1`: prevents repeated scratch reallocation stalls between large- and small-scratch kernels.
- `HSA_DISABLE_FRAGMENT_ALLOCATOR=0`: re-enables ROCr's 2 MiB fragment allocator (disabled by default in the fork's `va-reuse-defer` patch for PyTorch caching allocator safety), restoring full bandwidth for small-BO SoA workloads such as Blender Cycles.

---

## 3. End-to-End Verification (`verify-gfx803.sh`)

[`verify-gfx803.sh`](verify-gfx803.sh) is a clean-room verification script covering host ROCm 6.4.4 health, hardware/kernel diagnostics, ROCm 10.1 chroot compute accuracy, and optional `r800` addrlib image/texture support. Peak GPU VRAM during the suite stays under 256 MiB, so it can run safely alongside active GPU services.

### Usage

```bash
# Full host + ROCm 10.1 chroot verification
bash rocm/verify-gfx803.sh

# Host-only diagnostics (skips ROCm 10.1 chroot checks)
bash rocm/verify-gfx803.sh --host-only

# Full suite + r800 addrlib HIP image/texture probe + machine-readable JSON receipt
bash rocm/verify-gfx803.sh --check-r800 --json verify-receipt.json

# Or run natively inside the turnkey Docker container (auto-detects in-container ROCm 10.1):
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add=video --group-add=render \
  ghcr.io/minpeter/rocm-gfx803:latest verify-gfx803 --check-r800 --json -
```

### What It Verifies

- **Host checks**:
  - Kernel version advisory (`6.13.*`/`6.14.*` KFD regression warning; `7.0.*` H2D mitigation note).
  - Read/write access on `/dev/kfd` and `/dev/dri/renderD128`, plus `render`/`video` group membership.
  - KFD PCIe AtomicOps (`flags` in `/sys/class/kfd/kfd/topology/nodes/*/io_links/0/properties`, verifying 32-bit and 64-bit atomics are enabled).
  - VRAM MCLK ceiling (`pp_dpm_mclk ≤ 1750 MHz` mining-VBIOS guard) and current VRAM used/total/free readout.
  - PCIe ASPM policy (`/sys/module/pcie_aspm/parameters/policy`).
  - Host `/opt/rocm/bin/rocminfo` (`gfx803` agent with `KERNEL_DISPATCH`) and Ubuntu 26.04 `libxml2.so.2` shim presence.
- **ROCm 10.1 chroot checks** (skipped with `--host-only`, or warned/skipped if `$ROCM10_ROOT/opt/rocm` is absent without `--check-r800`; passing `--check-r800` with a missing rootfs or missing `$ROCR_R800_LIB/libhsa-runtime64.so.1` fails with a non-zero exit code):
  - PyTorch HIP visibility and `LD_PRELOAD=/opt/rocm/lib/libgfx803_sgemm_shim.so` presence.
  - FP32 and FP16 GEMM accuracy against CPU FP64 across 9 shapes — tiny/non-aligned (`1×1×1`, `3×5×7`, `15×31×33`, `33×65×17`, `127×255×63`) plus large (`512³`, `1024³`, `2048³`, `1024×64×1024`) — with immediate `SGEMM → HGEMM` cross-type checks.
  - H2D/D2H round-trip copies with non-zero slice offsets and repeated `Conv2d` host-readback coherence.
  - `F.layer_norm` and `F.rms_norm` parity against CPU (`fp32`/`fp16`, widths `64`–`1280`, contiguous and unaligned strided views) guarding against `gfx803` silent normalization corruption.
  - 50-iteration interleaved `Conv2d`/`ConvTranspose2d` state-poisoning probe (verifying zero drift on a `1×1 Conv2d` monitor) and GPU `torch.sort`-backed TopK parity.
  - `torch.linalg` (`qr`, `cholesky`, `svd`) in an isolated subprocess.
  - Triton FP16 `tl.dot` canary in an isolated subprocess.
  - ONNX Runtime `MIGraphXExecutionProvider` inference with profiling verification (catches silent CPU fallback).
  - `vllm` Python import and `/opt/venv/bin/vllm` CLI presence.
  - Optional `--check-r800`: compiles and runs a minimal HIP probe against `$ROCR_R800_LIB` checking `hipDeviceAttributeImageSupport == 1`, `hipDeviceAttributeMaxTexture2DWidth > 0`, and `hipMallocArray == hipSuccess`.
- **Trailing kernel log delta**: checks `journalctl -k --since` for any new `amdgpu` GPU resets, ring timeouts, or VM faults during the run.

### Live-Verified RX 570 Baseline (`workstation`, Linux `7.0.0-44-generic`)

| Mode | Result | Key Verified Outputs |
|---|---|---|
| `--host-only` | **10 passed, 0 warnings, 0 failed** | `node1` KFD AtomicOps `flags=1`, MCLK max `1750 MHz`, ASPM `[default]`, host `rocminfo` `gfx803`/`KERNEL_DISPATCH`, `libxml2.so.2` shim OK, clean `journalctl -k` delta |
| Default | **17 passed, 0 warnings, 0 failed** | PyTorch `2.14.0+gitd70fd61` (HIP `7.16.26385`), 9 GEMM shapes (`1×1×1`–`2048³`), LayerNorm/RMSNorm `64`–`1280` (`max_fp32=2.08e-07`, `max_fp16=6.84e-04`), 50× interleaved Conv2d (`max_drift=0.00e+00`) + sort-TopK, Triton `3.8.0` (FP16 `tl.dot` `max_err=0.00e+00`), ONNX Runtime `1.29.0` + MIGraphX `2.18.0` (`MIGraphXExecutionProvider` verified, `max_err=1.43e-06`), vLLM `0.29.0+gfx803` |
| `--check-r800` | **18 passed, 0 warnings, 0 failed** | `imageSupport=1`, `maxTex2D=16384`, `hipMallocArray=0` using `~/rocm10/rocr-gfx803/lib` (or `/opt/rocr-r800/lib` inside the turnkey image) |

### Community Hardware Verification Matrix (`--json`)

Run `verify-gfx803 --check-r800 --json -` (in Docker) or `bash rocm/verify-gfx803.sh --check-r800 --json -` (on host) and submit the JSON receipt via the **[Hardware Verification Report](../.github/ISSUE_TEMPLATE/hardware-report.yml)** issue form to expand verified card/kernel coverage:

| GPU (`gfx803`) | Host OS & Kernel | Virtualization | Runtime | `verify-gfx803.sh --check-r800` |
|---|---|---|---|---|
| **Radeon RX 570 8 GiB** (`32 CU`, stock `1750 MHz` MCLK) | Ubuntu `26.04.1 LTS`, Linux `7.0.0-44-generic` | Proxmox VE `9.3.0` VFIO (single-function `.0`) | Host ROCm `6.4.4` + ROCm `10.1` (`2.14.0+gitd70fd61`) + `r800` | **18/18 passed, 0 warnings, 0 failed** (`imageSupport=1`, `0` VM faults) |

---

## 4. Linux 7.0 KFD H2D Hang Mitigation and Rootfs Upgrade Path

On Linux `7.0.0`, large pinned-memory H2D transfers in ROCm 10.1 CLR (`Schaka/rocm-gfx803@8fdcf7b1`) can trigger KFD MMU-notifier queue-eviction permanent hangs.

- **Default turnkey GHCR image (`ghcr.io/minpeter/rocm-gfx803:latest` / `v2026.12.1+`)**: Pinned directly to upstream `Schaka/rocm-gfx803` PR #12 (`c0cd2bae`) / PR #13 (`8a28235d`, `rocm10.1-gfx803-pr13@sha256:e4f59cf9...`; see [`UPSTREAM.txt`](UPSTREAM.txt)), which adds:
  - **live-verified native `h2d-staged-copy` in CLR** (tested on RX 570 + Linux `7.0.0-44-generic` with `GPU_PINNED_MIN_XFER_SIZE=0`: `18 passed, 0 warnings, 0 failed` and `4MB H2D+D2H max_err=0.0`),
  - D2H non-zero offset fix (preventing silent offset-0 writes on non-zero-offset host copies).
  *(Note: the published `rocm10.1-gfx803-pr13@sha256:e4f59cf9...` digest carries `torch 2.14.0+gitd70fd61`, `ort 1.29.0`, `MIGraphX 2.18.0`, `triton 3.8.0`, and `vllm 0.29.0+gfx803`; upstream PR #13's Dockerfile additionally bumped its source build recipe to ORT `1.31.1` / PyTorch `03e0481f`.)*
- **Immediate mitigation on older `8fdcf7b1` local rootfs**: [`rocm10-chroot`](rocm10-chroot) still exports `GPU_PINNED_MIN_XFER_SIZE="${GPU_PINNED_MIN_XFER_SIZE:-4096}"` by default so existing `8fdcf7b1` rootfs installs remain hang-free on Linux 7.0 without rebuilding (caller-overridable).
- **100% `r800` ROCr compatibility**: `8fdcf7b1 -> 8a28235d` introduces **zero changes under `projects/rocr-runtime/`** — our custom `r800` addrlib `libhsa-runtime64.so` in `~/rocm10/rocr-gfx803/lib` drops cleanly onto `rocm10.1-gfx803-pr13` (and future ROCm 10.1 rebuilds) without rebuilding ROCr.

To pull and verify `rocm10.1-gfx803-pr13` alongside your existing rootfs:

```bash
python3 rocm/oci_pull.py \
  schaka/rocm-migraphx-ort-torch-builder \
  rocm10.1-gfx803-pr13 \
  ~/rocm10/rootfs-pr13

ROCM10_ROOT=~/rocm10/rootfs-pr13 bash rocm/verify-gfx803.sh --check-r800
```

---

## 5. Preinstalled Chroot Workloads Quick-Start

All commands below reuse the ROCm 10.1 `/opt/venv` already unpacked in `~/rocm10/rootfs` — no Docker daemon and no multi-hour local ROCm/PyTorch builds.

### vLLM (`0.29.0+gfx803`, preinstalled at `/opt/venv/bin/vllm`)

`/opt/venv/bin/vllm` is preinstalled inside `~/rocm10/rootfs` (`vllm 0.29.0+gfx803` import and CLI presence verified live by [`verify-gfx803.sh`](verify-gfx803.sh)). For an 8 GiB RX 570/580, pass `libgfx803_sgemm_shim.so`, constrain VRAM/context explicitly, and use `--enforce-eager`:

```bash
rocm/rocm10-chroot env \
  PYTHONPATH=/opt/rocm/share/amd_smi \
  HSA_OVERRIDE_GFX_VERSION=8.0.3 \
  ROC_ENABLE_PRE_VEGA=1 \
  TORCH_BLAS_PREFER_HIPBLASLT=0 \
  VLLM_USE_TRITON_FLASH_ATTN=0 \
  LD_PRELOAD=/opt/rocm/lib/libgfx803_sgemm_shim.so \
  /opt/venv/bin/vllm serve <hf-model-id> \
    --dtype float16 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 4096 \
    --enforce-eager \
    --host 127.0.0.1 \
    --port 8000
```

> Lower `--gpu-memory-utilization` (or pause competing GPU services) if sharing the 8 GiB card with another workload.

For the ready-to-use `vLLM` launcher ([`../llm/run-vllm.sh`](../llm/run-vllm.sh)), systemd templates, 8 GiB VRAM sizing guide, and the recommended Mesa RADV Vulkan `llama.cpp` path for quantized GGUF models, see [`../llm/README.md`](../llm/README.md).

### ONNX Runtime (`MIGraphXExecutionProvider`)

ONNX Runtime (`1.29.0` + MIGraphX `2.18.0`, verified on both `8fdcf7b1` and `rocm10.1-gfx803-pr13@sha256:e4f59cf9...`) is preinstalled in `/opt/venv` and verified live by [`verify-gfx803.sh`](verify-gfx803.sh) (`MIGraphXExecutionProvider` confirmed active via ORT profiling JSON, `max_err=1.43e-06`).

Minimal smoke test against an existing `.onnx` model (confirming `MIGraphXExecutionProvider` executes without silently falling back to CPU):

```bash
rocm/rocm10-chroot /opt/venv/bin/python - <<'PY'
import json, os, tempfile, numpy as np, onnxruntime as ort

print("ORT:", ort.__version__, "Providers:", ort.get_available_providers())
with tempfile.TemporaryDirectory() as td:
    so = ort.SessionOptions()
    so.enable_profiling = True
    so.profile_file_prefix = os.path.join(td, "ort_prof")
    sess = ort.InferenceSession("model.onnx", sess_options=so, providers=["MIGraphXExecutionProvider"])
    feeds = {i.name: np.zeros([d if isinstance(d, int) else 1 for d in i.shape], dtype=np.float32) for i in sess.get_inputs()}
    _ = sess.run(None, feeds)
    eps = {e.get("args", {}).get("provider") for e in json.load(open(sess.end_profiling()))}
    assert "MIGraphXExecutionProvider" in eps, f"Unexpected EPs: {eps}"
    print("Verified MIGraphXExecutionProvider:", sorted(ep for ep in eps if ep))
PY
```

### ComfyUI on ROCm 10.1 Chroot *(Optional Recipe)*

> **Optional recipe**: ComfyUI is not preinstalled in `~/rocm10/rootfs`; this recipe layers it onto the chroot's patched PyTorch 2.14 / MIOpen / rocBLAS stack.

Running ComfyUI inside `rocm10-chroot` avoids multi-hour ROCm 6.4 Docker builds and avoids unpatched ROCm 6.4 kernel/LayerNorm/WGM8/TC-coherence image corruption reported on Polaris GPUs. Because `/opt/venv` is itself a virtual environment, `venv --system-site-packages` exposes `/usr` rather than `/opt/venv`'s ROCm PyTorch; instead, create a venv and write a `.pth` file pointing to `/opt/venv/lib/python3.12/site-packages` (matching [`../torch/scripts/setup-env.sh`](../torch/scripts/setup-env.sh)) so PyPI does not overwrite the rootfs's ROCm `torch*` wheels:

```bash
# 1. Clone ComfyUI and create a venv layered over /opt/venv via .pth files
git clone https://github.com/comfyanonymous/ComfyUI.git ~/ComfyUI
rocm/rocm-run bash -euc '
  /opt/venv/bin/python -m venv ~/comfyui-venv
  echo /opt/venv/lib/python3.12/site-packages > ~/comfyui-venv/lib/python3.12/site-packages/rootfs-torch.pth
  echo "import _gfx803_ops_autoload; _gfx803_ops_autoload.install_hook()" > ~/comfyui-venv/lib/python3.12/site-packages/zzz_gfx803_ops.pth
'

# 2. Install ComfyUI dependencies while pinning rootfs torch/torchvision/torchaudio
#    (-c /opt/pip-constraints.txt prevents transitive deps such as spandrel/kornia from pulling PyPI CUDA wheels)
rocm/rocm-run bash -euc '
  grep -Ev "^(torch|torchvision|torchaudio)($|[<>=!~])" ~/ComfyUI/requirements.txt > /tmp/comfy-reqs.txt
  ~/comfyui-venv/bin/pip install -c /opt/pip-constraints.txt -r /tmp/comfy-reqs.txt
'

# 3. Launch with --lowvram for 8 GiB Polaris cards (or use `docker compose -f rocm/compose.comfyui.yml up`)
rocm/rocm-run ~/comfyui-venv/bin/python ~/ComfyUI/main.py \
  --listen 127.0.0.1 \
  --port 8188 \
  --lowvram
```

> Add `--fp32-vae` if a specific checkpoint's VAE produces FP16 NaNs on your model.

---

## 6. Host Diagnostics, Hardware Traps, and Linux Kernel Compatibility

### Linux Kernel Compatibility Matrix (`amdgpu` / `amdkfd` on `gfx803`)

| Kernel Range | Status on Polaris (`gfx803`) | Notes |
|---|---|---|
| **`≤ 6.11`** | Working | Stable baseline `amdgpu`/`amdkfd` behavior. |
| **`6.12.x` (`≥ 6.12.21`)** | Working | LTS branch with Polaris KFD fixes backported by `6.12.21`. |
| **`6.13` – `6.14`** | **Broken (avoid)** | Known `/dev/kfd` and `/dev/dri` segfault regressions on `gfx803`. |
| **`≥ 6.15.8`** | Working | `6.13`–`6.14` KFD regression resolved. |
| **`7.0.0`** | **Working (verified live)** | Verified on `workstation` (`7.0.0-44-generic`) with `GPU_PINNED_MIN_XFER_SIZE=4096` (default in `rocm10-chroot`) or upstream `h2d-staged-copy` (`rocm10.1-gfx803-pr13`). |

- **`cik_event_interrupt` caveat (Linux `≥ 6.14.1`, including `7.x`)**: Upstream `amdkfd` (`cik_event_interrupt.c`) assumes mailbox updates on GFX7/GFX8 without hardware confirmation, which can rarely cause a silent permanent wait in `InterruptSignal::WaitRelaxed()` with an empty `dmesg`.

### PCIe AtomicOps `sysfs` Check

ROCm KFD requires 32-bit and 64-bit PCIe AtomicOps between the GPU and its upstream root port. Check directly via `sysfs`:

```bash
grep -H '^flags' /sys/class/kfd/kfd/topology/nodes/*/io_links/0/properties
# Healthy output has bits 2 (0x4, NO_ATOMICS_32_BIT) and 3 (0x8, NO_ATOMICS_64_BIT) clear:
# e.g., (flags & 12) == 0  ->  flags 1 on workstation
```

If bit 2 or bit 3 is set, `amdkfd` rejects atomics. On bare metal, inspect BIOS PCIe settings and try a CPU-attached x16 slot; in Proxmox/QEMU VFIO passthrough, pass **only** single-function `.0` with `pcie=1` (see [`../proxmox/README.md`](../proxmox/README.md#2-critical-single-function-0-rule-rocm-kfd-atomicops)).

### VRAM MCLK Ceiling (`pp_dpm_mclk ≤ 1750 MHz`) vs. Mining-VBIOS Instability

Many secondhand RX 570/580 cards carry mining-flashed VBIOSes that push 7 Gbps Hynix VRAM to `2000`–`2100 MHz` with aggressive memory timing straps. Under sustained ROCm compute, marginal VRAM timings trigger intermittent VM faults and unrecoverable `s_waitcnt vmcnt(0)` hangs.

```bash
cat /sys/class/drm/card*/device/pp_dpm_mclk
# Stock RX 570 ceiling should be <= 1750Mhz (verified max 1750Mhz on workstation)
```

If the top DPM state exceeds `1750 MHz`, cap MCLK or flash a stock VBIOS matching your card's exact memory vendor and strap (a mismatched Samsung vs. Hynix strap fails `amdgpu` driver probe with `-22`).

### PCIe ASPM BIOS / Dual-End `setpci` Note

Passing `pcie_aspm=off` on the Linux kernel command line alone can be silently ignored when the motherboard's ACPI FADT withholds OS ASPM control, leaving firmware-programmed L0s/L1 bits enabled in PCIe Link Control.

- **Preferred fix**: disable PCIe ASPM directly in BIOS/UEFI.
- **Fallback**: if BIOS lacks an ASPM toggle and compute workloads stall, clear bits `0..1` of PCIe Link Control (`CAP_EXP+10.w`) via `setpci` on **both** the GPU endpoint and its upstream CPU PCIe Root Port.

### Multi-GPU / APU iGPU (`HIP_VISIBLE_DEVICES`) & 16 GiB Card MMIO

On systems with an integrated AMD APU GPU or multiple GPUs, KFD/HIP can enumerate the wrong device or segfault during agent initialization. Pin workloads explicitly to the Polaris card with `HIP_VISIBLE_DEVICES` (or `ROCR_VISIBLE_DEVICES`), or disable an unused iGPU in BIOS. On aftermarket 16 GiB Polaris cards (e.g., `RX 580 2048SP 16GB`), enable **Above 4G Decoding** in BIOS/UEFI so the full BAR maps cleanly.

### Hung GPU Process Warning (Inspect Before `kill -9`)

If a `gfx803` compute process stalls silently on the GPU, sending `kill -9` immediately can trigger a KFD queue preemption failure (`qcm fence wait loop timeout expired`) that wedges the GPU until a reboot or power cycle. Inspect `rocm-smi`, `journalctl -k`, and process/GPU state before force-killing.

### Why Vulkan Beats HIP for GGUF `llama.cpp` on Polaris

Polaris (GCN 3 / `gfx803`) lacks the `v_dot4` (`dp4a`) and `v_add3_u32` instructions that `llama.cpp`'s quantized HIP/MMQ kernels rely on, forcing multi-instruction `v_mul_i32_i24` software emulation. For GGUF quantized LLM inference on Polaris, Vulkan substantially outperforms HIP; reserve the ROCm 10.1 chroot for FP16/FP32 PyTorch, Triton, MIGraphX/ONNX Runtime, and vLLM workloads.

### Upstream Watchlist

Tracked in [`UPSTREAM.txt`](UPSTREAM.txt) (informational — not yet adopted):

- **`Schaka/rocm-gfx803` Draft PR #10 (ROCm 10.2 bring-up)**: Currently open and unverified on hardware. Future migration impacts to watch include ROCr `__fmm_release` and GTT AQL ring changes (which will likely require rebasing `build-rocr10.sh` and `rocr-r800-addrlib.patch`), MIOpen dropping `gfx803` Winograd and adding a LightGBM solver selector (`MIOPEN_ENABLE_LGBM_SELECTOR=0`), and Triton 3.9 changes.
- **`Schaka/rocm-gfx803` PR #8 (`torch.topk`)**: Tracks a live-reproduced ROCm 10.1 / PyTorch 2.14 page-0 GPU VM fault (`hipErrorIllegalAddress` / `VM fault at page 0` on `TC4`) for small FP32 `torch.topk` shapes (such as `[2, 4], k=2`). Until merged upstream, importing [`../torch/gfx803_ops/`](../torch/gfx803_ops/__init__.py) registers a pure-PyTorch GPU `torch.sort`-backed `aten::topk` / `aten::topk.values` CUDA dispatch override with full `AutogradCUDA` backward parity.
- **Additional `d70fd61` OpInfo / MIOpen fault caveats (community-reported)**: [`chboishabba/gfx803_compat_graph`](https://github.com/chboishabba/gfx803_compat_graph)'s full 1,774-node PyTorch `d70fd61` OpInfo sweep and 23-suite MIOpen run on RX 580 additionally recorded page-0 `TC4` VM faults on `complex64` inverse-unary eager variants (`acos`, `acosh`, `asin`, `asinh`) and one MIOpen `pool_sweep` pooling case. Keep those operations off unguarded `gfx803` GPU paths unless validated on a newer upstream image.
