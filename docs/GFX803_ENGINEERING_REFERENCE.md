# AMD Polaris (`gfx803`) Hardware, ROCm & PyTorch Engineering Reference

A single-page patch ledger, root-cause index, and from-source build guide for keeping **AMD Polaris (`gfx803`: RX 460 / 470 / 480 / 560 / 570 / 580 / 590)** running reliably on modern **ROCm 6.4.4 / 10.1+**, **PyTorch 2.14 / 2.15**, **Triton**, **Blender 5.2 Cycles HIP**, **native HIP 3DGS**, and **Linux 7.0**.

---

## 1. Polaris (`gfx803` / GCN 3–4) Architectural Constraints

Understanding these six hardware facts explains almost every failure mode on `gfx803`:

| Hardware Property | Polaris (`gfx803`) Reality | Practical Consequence |
|---|---|---|
| **Wavefront Width** | **Wave64 only** (no Wave32 mode) | Any kernel assuming `warpSize == 32` silently drops half of every wave (28–48% silent corruption in reductions/norms). |
| **BF16 / MFMA / Tensor Cores & `v_fma_f32`** | **None**; consumer Polaris runs `v_fma_f32` at **1/4 rate (~1.27 TFLOPS)**, while `v_mac_f32` runs at **full rate (5.12 TFLOPS)** | `bf16` must be cast to `fp16`/`fp32`; no FlashAttention/CK/MFMA; avoiding `fmaf()` in favor of `v_mac_f32` + zero-spill register tiling unlocks **`4.12 TFLOPS` FP16 (80.5% peak)** and **`3.99 TFLOPS` FP32 (78% peak)** via [`rocm/sgemm-shim/`](../rocm/sgemm-shim/README.md). |
| **INT8 Dot (`v_dot4` / `dp4a`)** | **None** (and no `v_add3_u32`) | Quantized HIP/MMQ LLM kernels fall back to multi-instruction `v_mul_i32_i24` emulation; **Mesa RADV Vulkan `llama.cpp`** beats HIP for GGUF LLMs, and fused FP16 beats W8A16 on `Qwen3-ASR`. |
| **Doorbell & AQL Ring** | **Legacy 32-bit doorbell** | Upstream ROCm 7+ rejects `gfx803` agents at HSA init without legacy doorbell + AQL ring patches. |
| **Addrlib Image Extension** | **Requires `r800` (`si`/`ci`/`egb`)** | ROCm 7+ deleted `r800` addrlib, turning `hipDeviceAttributeImageSupport` to `0` unless restored. |
| **PCIe AtomicOps** | **32-bit & 64-bit required by `amdkfd`** | VFIO multifunction passthrough or non-atomic PCIe switches cause `amdkfd` to reject the GPU (`flags & 12 != 0`). |

---

## 2. Complete Failure Mode & Patch Ledger

| # | Layer | Symptom / Failure Signature | Root Cause | Verified Fix in This Repo | Verification |
|---|---|---|---|---|---|
| 1 | **PCIe / VFIO** | `amdkfd`: `PCI rejects atomics`; KFD node missing | QEMU disables PCIe Root Port AtomicOps Completer on multifunction passthrough | Pass **only single-function `.0`** (`hostpci0: ...,pcie=1`, no `.1` HDMI audio) ([`proxmox/README.md`](../proxmox/README.md)) | `verify-gfx803.sh`: `flags & 12 == 0` |
| 2 | **VBIOS / VRAM** | Intermittent VM faults, `s_waitcnt vmcnt(0)` hangs under compute | Mining-flashed VBIOS pushes Hynix GDDR5 to `2000–2100 MHz` with unstable straps | Keep stock VBIOS / MCLK ceiling `≤ 1750 MHz` ([`rocm/README.md`](../rocm/README.md)) | `verify-gfx803.sh`: `pp_dpm_mclk ≤ 1750` |
| 3 | **Linux Kernel / CLR** | `6.13–6.14` `/dev/kfd` segfault; Linux `7.0` pinned H2D queue-eviction hang | KFD MMU-notifier eviction bug on pinned H2D copies in `8fdcf7b1` | Use kernel `≤ 6.12.21` or `≥ 6.15.8` / `7.0`; `GPU_PINNED_MIN_XFER_SIZE=4096` ([`rocm/rocm10-chroot`](../rocm/rocm10-chroot)) or native CLR `h2d-staged-copy` (PR #13 in [`rocm/Dockerfile`](../rocm/Dockerfile)) | `verify-gfx803.sh`: H2D/D2H offset copy + `journalctl -k` delta |
| 4 | **ROCr Addrlib** | `HSA_STATUS_ERROR_OUT_OF_RESOURCES` in `ImageManagerKv`; `imageSupport=0` | ROCm 7+ deleted `image/addrlib/src/r800/` (`siaddrlib`, `ciaddrlib`, `egbaddrlib`) | Clean-room 3-file patch restoring `r800` from ROCm 6.4.4 ([`rocm/rocr-r800-addrlib.patch`](../rocm/rocr-r800-addrlib.patch), [`rocm/build-rocr10.sh`](../rocm/build-rocr10.sh)); verified zero context drift on ROCm 10.2 `release/therock-10.2` | `verify-gfx803.sh --check-r800`: `imageSupport=1`, `maxTex2D=16384`, `hipMallocArray=0` |
| 5 | **Host ROCm 6.4 / 7.1** | Distro ROCm 7.1 `libhsa-runtime64.so` preempts ROCm 6.4.4 and breaks HIP discovery | System plugins (e.g. Blender's OIDN HIP) pull `libamdhip64.so.7` into link map | Explicit `-Wl,-rpath,/opt/rocm-6.4.4/lib` `$ORIGIN/lib-gfx803` shim + isolate OIDN HIP plugin ([`blender/workstation-5.2/hip_gfx803_shim.c`](../blender/workstation-5.2/hip_gfx803_shim.c)) | [`blender/workstation-5.2/regression_verify.py`](../blender/workstation-5.2/regression_verify.py) |
| 6 | **LLVM 19 / Cycles** | Blender 5.2 Cycles HIP page-0 GPU VM fault | LLVM 19 COV5 code-object ABI regression on `gfx803` | Compile Cycles HIP kernel with `-mcode-object-version=4` (`256` threads / `84` VGPRs) ([`blender/workstation-5.2/rebuild_gfx803.sh`](../blender/workstation-5.2/rebuild_gfx803.sh)) | Live optical caustics (`52.5s`) & null-scattering renders |
| 7 | **PyTorch Wave64** | Silent **28–48% error** in `LayerNorm`/`RMSNorm` for normalized widths `≥ 256` | `C10_WARP_SIZE_INTERNAL()` returns `64` only for `__GFX9__`, falling back to `32` on `__GFX8__` | Extend macro to `#if defined(__GFX8__) \|\| defined(__GFX9__)` ([`torch/patches/pytorch-2.15/gfx803-c10-warp-size-wave64.patch`](../torch/patches/pytorch-2.15/gfx803-c10-warp-size-wave64.patch)) | `verify-gfx803.sh` & [`torch/tests/test_ops.py`](../torch/tests/test_ops.py) (`64..2048`, strided) |
| 8 | **PyTorch `TensorTopK`** | Page-0 GPU VM fault (`VM fault at page 0` on `TC4`, `hipErrorIllegalAddress`) on small inputs like `[2, 4], k=2`; clang 24 OOMs compiling `TensorTopK.hip` at `-O1+` | `WarpMergeSortTopK` & `sbtopk::gatherTopK` fault on `gfx803`; clang 24 SelectionDAG loops on 16-bit `BUILD_VECTOR` | **Compile-time (PyTorch 2.15):** C++ `should_use_sort` fallback ([`gfx803-topk-sort-fallback.patch`](../torch/patches/pytorch-2.15/gfx803-topk-sort-fallback.patch)) + ephemeral `clang++` `-O0` overlay for `TensorTopK.hip` ([`build-pytorch-2.15.sh`](../torch/scripts/build-pytorch-2.15.sh)). **Runtime (PyTorch 2.14):** zero-overhead lazy `aten::topk` override ([`torch/gfx803_ops/__init__.py`](../torch/gfx803_ops/__init__.py), [`torch/_gfx803_ops_autoload.py`](../torch/_gfx803_ops_autoload.py)) | [`torch/tests/test_ops.py`](../torch/tests/test_ops.py) (`test_topk_matches_cpu`, autograd parity) |
| 9 | **PyTorch INT8 GEMM** | `torch._int_mm` fails with `HIPBLAS_STATUS_INVALID_VALUE` | `int8_gemm` calls `hipBLASLt` unconditionally, which lacks `gfx803` kernels | Route non-`hipBLASLt` arches to `rocblas_gemm_ex` I8I_HPA ([`torch/patches/pytorch-2.15/gfx803-int8-gemm-rocblas.patch`](../torch/patches/pytorch-2.15/gfx803-int8-gemm-rocblas.patch)) | Live `torch._int_mm` parity check vs CPU |
| 10 | **PyTorch Vision / SDPA** | `deform_conv2d` lacks GPU kernel; math SDPA materializes 1.3–34 GB score matrices and OOMs | Custom CUDA ops absent on `gfx803`; no FlashAttention kernel | Pure-PyTorch `grid_sample`+`im2col` `deform_conv2d` & query-block FP16 `chunked_sdpa` with automatic FP32 overflow fallback ([`torch/gfx803_ops/__init__.py`](../torch/gfx803_ops/__init__.py)) | [`torch/tests/test_ops.py`](../torch/tests/test_ops.py) (`test_chunked_sdpa_routing_and_guards`) |
| 11 | **rocBLAS / MIOpen** | Small/non-aligned FP32 GEMM miscompute; cross-type `SGEMM→HGEMM` or interleaved `Conv2d` drift | Broken assembly Tensile kernels / MIOpen solver state poisoning on unpatched builds | `LD_PRELOAD=/opt/rocm/lib/libgfx803_sgemm_shim.so` + `TORCH_BLAS_PREFER_HIPBLASLT=0` (auto-configured by `rocm/rocm-run` & `rocm/Dockerfile`) | `verify-gfx803.sh`: 9 GEMM shapes (`1³..2048³`) + 50× interleaved Conv2d (`max_drift=0.00e+00`) |
| 12 | **Virtual GPU (`macbox`)** | Linux `7.0` `udmabuf` mTHP guest display corruption | Non-zero `ShmemPmdMapped` folio splits on `udmabuf` | `macbox` mTHP guard (`ShmemPmdMapped: 0 kB`) ([`macbox/README.md`](../macbox/README.md)) | GlassBench `27.1 fps`, `gt100ms=0`, `60 fps` VA-API |

### Known Unpatched Upstream Caveats (PyTorch `2.14` / `d70fd61`)
- **`complex64` inverse-unary eager variants (`acos`, `acosh`, `asin`, `asinh`)** and **one MIOpen `pool_sweep` case** have community-reported page-0 `TC4` VM faults on `d70fd61` (`chboishabba/gfx803_compat_graph`). Keep those off unguarded GPU paths unless validated on a newer upstream compiler/ROCm release.

---

## 3. Reproducible From-Source Build Map

Every binary distributed in [GitHub Releases](https://github.com/minpeter/rocm-gfx803/releases) and [`ghcr.io/minpeter/rocm-gfx803`](https://github.com/minpeter/rocm-gfx803/pkgs/container/rocm-gfx803) is reproducible directly from this repository:

| Component | Script / Recipe | Base Toolchain | Output |
|---|---|---|---|
| **Turnkey ROCm 10.1 OCI Image (`:latest`)** | [`rocm/Dockerfile`](../rocm/Dockerfile) + [`.github/workflows/ghcr.yml`](../.github/workflows/ghcr.yml) | Digest-pinned `Schaka` PR #13 (`8a28235d`, native Linux 7.0 `h2d-staged-copy`, `18/18` live-verified) | `ghcr.io/minpeter/rocm-gfx803:latest` |
| **Turnkey PyTorch 2.15 OCI Image (`:pytorch2.15`)** | [`rocm/Dockerfile.pytorch215`](../rocm/Dockerfile.pytorch215) + [`.github/workflows/ghcr.yml`](../.github/workflows/ghcr.yml) | Layers SHA256-verified `torch 2.15.0` + `torchvision 0.29.2` + `torchaudio 2.11.1` (`+gfx803`) on `:latest` | `ghcr.io/minpeter/rocm-gfx803:pytorch2.15` |
| **`r800` Addrlib `libhsa-runtime64.so`** | `bash rocm/build-rocr10.sh` ([`rocm/build-rocr10.sh`](../rocm/build-rocr10.sh)) | `ROCm/rocm-systems@7da43026` + `ROCR-Runtime@rocm-6.4.4` + [`rocr-r800-addrlib.patch`](../rocm/rocr-r800-addrlib.patch) | `~/rocm10/rocr-gfx803/lib/libhsa-runtime64.so.1.21.0` |
| **PyTorch `2.15.0+gfx803` Suite** | `bash torch/scripts/build-pytorch-2.15.sh` + `bash torch/scripts/build-vision-audio-2.15.sh` | `pytorch@v2.15.0` + `vision@v0.29.2` + `audio@v2.11.1` + 3 patches + OpenBLAS/LAPACK | `torch-2.15.0+gfx803` (164 MB), `torchvision-0.29.2+gfx803` (1.2 MB), `torchaudio-2.11.1+gfx803` (988 KB) — live-verified on RX 570 (`nms`, `roi_align`, `MelSpectrogram`, native C++ `topk`, `_int_mm`, 0 VM faults) |
| **`gfx803_ops` Wheel** | `./rocm/rocm-run pip wheel --no-deps --no-build-isolation ./torch` | [`torch/pyproject.toml`](../torch/pyproject.toml) | `gfx803_ops-0.1.0-py3-none-any.whl` |
| **Blender 5.2.2 Cycles HIP COV4** | `bash blender/workstation-5.2/rebuild_gfx803.sh` | Host ROCm 6.4.4 `hipcc` (`-mcode-object-version=4`) | `libamdhip64.so` + `kernel_gfx803.fatbin.zst` |
| **Zero-PyTorch Native HIP 3DGS v3** | `make -C 3dgs-hip/native_trainer_v3` | Host ROCm 6.4.4 `hipcc` (`--offload-arch=gfx803`) | `hip_3dgs_v3` (verified by `--mode selftest`) |
| **Mesa RADV Vulkan `llama.cpp`** | `bash llm/build-llama-vulkan.sh` | Host `cmake` + Mesa RADV Vulkan SDK | `llama-server` / `llama-cli` |
| **Zero-Dependency Rust CLI (`gfx803`)** | `cargo build --manifest-path cli/Cargo.toml --release` ([`cli/`](../cli/README.md)) | Rust 2021 (`std` only, 0 crates, 28 unit tests) | `gfx803` (~513 KB binary: `doctor`, `info`, `bench`, `perf`, `report`, `run`, `verify`, `pull`, `examples`) |
| **ROCm 10.2 Readiness & Weekly Watchdog** | `bash rocm/check-rocm10.2-readiness.sh` + [`.github/workflows/rocm10.2-watch.yml`](../.github/workflows/rocm10.2-watch.yml) | `ROCm/rocm-systems@release/therock-10.2` (`43fa692e568e`), weekly cron | Zero patch drift **and** full compile+link verified (`libhsa-runtime64.so.1.21.0`, 5.3 MB) |
| **Clean-Room Unified FP32+FP16 GEMM Shim (MIT)** | `make -C rocm/sgemm-shim` ([`rocm/sgemm-shim/`](../rocm/sgemm-shim/README.md)) | 3-tier zero-spill `v_mac_f32` HIP kernels (`--offload-arch=gfx803`, L2-bank K-tile stagger, 24 kernels / 0 spills) | `libgfx803_sgemm_shim.so` (193 KB): **`4.12 TFLOPS`** FP16 (`80.5%` peak, **`82.3×`** @ `4096³ TN`), **`3.99 TFLOPS`** FP32 (`23.4×` TN), **`8.46×`** FP16 LLM training (`816→96.5 ms`), **`1.66×`** SDPA `seq=8192` (`326.5 ms`) |
| **MIOpen FindDB Tuner** | `bash rocm/tune-miopen-gfx803.sh [--quick \| --check]` ([`tune-miopen-gfx803.sh`](../rocm/tune-miopen-gfx803.sh)) | `MIOPEN_FIND_MODE=NORMAL`, `DB_UPDATE` (`--exhaustive` for `SEARCH_DB_UPDATE`) | Populates persistent `~/.config/miopen` (12 shapes in `4.3s`, SD UNet `1147 ms → 6.64 ms`) |
| **Independent ROCm 10.2 (`TheRock`) Build** | `bash rocm/build-rocm10.2-independent.sh [--preflight]` ([`build-rocm10.2-independent.sh`](../rocm/build-rocm10.2-independent.sh)) | `ROCm/TheRock@release/therock-10.2` (`9a27442c51d1`) + `r800` + MIT GEMM shim | Zero-Schaka independent ROCm 10.2 toolchain (`--preflight` live-verified) |

---

## 4. Polaris (`gfx803`) Performance Engineering Deep-Dive (Live RX 570 Findings)

### 4.1 Breaking the 4 TFLOPS Barrier (`v_mac_f32` + Zero-Spill + L2-Bank Staggering)
Three GCN4 microarchitectural findings unlocked **80.5% of RX 570 peak compute (`4.12 TFLOPS` FP16 / `3.99 TFLOPS` FP32)** in [`rocm/sgemm-shim/gfx803_sgemm_shim.hip`](../rocm/sgemm-shim/gfx803_sgemm_shim.hip):
1. **`v_fma_f32` vs `v_mac_f32`**: Consumer Polaris (`gfx803`) executes IEEE fused `v_fma_f32` at **1/4 rate (~1.27 TFLOPS ceiling)**, whereas unfused `v_mac_f32_e32` executes at **full rate (5.12 TFLOPS)**. Avoiding `fmaf()` and accumulating via `acc += a * b` emits `1,536 v_mac_f32` / `0 v_fma_f32` in ISA.
2. **LLVM Register-Hoisting Spill Avoidance**: Fully unrolling the inner `kk` loop causes AMDGPU LLVM to hoist all `BK` `ds_read_b128` loads simultaneously (spilling 280–400 VGPRs). Marking `#pragma unroll 1` on `kk` with 4×4 sub-tiled FMA ordering achieves **0 VGPR spills and 0 scratch bytes/lane across all 24 kernel instantiations** (`99–102` VGPRs FP16 Tier 1, `108–111` VGPRs FP32 Tier 1).
3. **Power-of-2 `K` L2-Bank Camping (`NT` / `nn.Linear` & `TN` Backward)**: On strided-by-`K` layouts (`TransA || !TransB`), power-of-2 `K` (`512`, `1024`, `2048`, `4096`) maps every workgroup to Polaris L2 bank 0 / GDDR5 channel 0 simultaneously. Staggering the starting `K`-tile per `bx` (`((bx & 15) * 4) % num_tiles` FP32; `* 8` FP16) lifted FP32 `512³ NT` by **+83%** (`1.21 → 2.22 TF`) and `1024³ NT` by **+42%** (`2.47 → 3.51 TF`), while fixing stock rocBLAS's catastrophic `0.05–0.13 TF` FP16 `TN` weight-gradient backward (**`82.3×`** @ `4096³ TN`).
4. **Measured Real-World App Gains (RX 570, Zero PyTorch Code Changes)**:
   - **FP16 LLM Transformer Training (`fwd+bwd`, `seq=1024, d=2048, ffn=5504` SwiGLU + QKV + SDPA):** `816.03 ms → 96.47 ms` (**`8.46×` faster**!)
   - **FP16 LLM Prefill (`fwd`):** `59.08 ms → 34.36 ms` (**`1.72×` faster**, `29,800 tok/s/layer`)
   - **Long-Context FP16 SDPA (`B1·H8·L8192·D64`):** `541.3 ms → 326.5 ms` (**`1.66×` faster**)
   - **4-Layer FP16 Transformer Top-k Decode (`02_transformer_topk_decode.py`):** `97.0 → 105.8 tok/s` (**`+9.1%`**)
   - **FP16 AMP CNN Training (`01_cnn_amp_training.py`):** `483.0 → 502.6 img/s` (**`+4.1%`**)

### 4.2 Empirical D2H Bandwidth Audit (`1.55–1.65 GB/s` vs `10.53 GB/s` H2D)
In ROCm 10.1 CLR (`rocm-systems@7da43026`), `d2h-staged-copy` and `h2d-staged-copy` keep `enablePin = false` (`rocblit.cpp:71,146`) and `rocsettings.cpp:40` sets `GPU_STAGING_BUFFER_SIZE` to `1 MiB` by default. Live RX 570 A/B sweeps across `4 / 16 / 64 MiB` (fresh `.cpu()`, pre-faulted `copy_()`, and `pin_memory=True` `copy_()`) established:
- **Keep default `GPU_STAGING_BUFFER_SIZE=1` (unset):** Increasing `GPU_STAGING_BUFFER_SIZE` to `8` or `16` (with or without `GPU_FORCE_BLIT_COPY_SIZE=65536`) **regresses both D2H (`1.53 → 1.30–1.43 GB/s`) and H2D (`7.60 → 5.04 GB/s`)** because larger buffers lose H2D ring pipelining and overflow CPU caches.
- **Hardware/ROCr ceiling:** Even single-chunk `16 MiB` `pin_memory=True` copies cap at `~1.43–1.55 GB/s` under `HSA_ENABLE_SDMA=0` (required on Polaris/VFIO to prevent SDMA hangs) due to uncached/WC-mapped GTT CPU readback and single-unroll compute-blit writes (`amd_blit_kernel.cpp:86`). Do **not** override `GPU_STAGING_BUFFER_SIZE` or enable `HSA_ENABLE_SDMA=1`.
