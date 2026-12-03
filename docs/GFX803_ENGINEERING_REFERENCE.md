# AMD Polaris (`gfx803`) Hardware, ROCm & PyTorch Engineering Reference

A single-page patch ledger, root-cause index, and from-source build guide for keeping **AMD Polaris (`gfx803`: RX 460 / 470 / 480 / 560 / 570 / 580 / 590)** running reliably on modern **ROCm 6.4.4 / 10.1+**, **PyTorch 2.14 / 2.15**, **Triton**, **Blender 5.2 Cycles HIP**, **native HIP 3DGS**, and **Linux 7.0**.

---

## 1. Polaris (`gfx803` / GCN 3–4) Architectural Constraints

Understanding these six hardware facts explains almost every failure mode on `gfx803`:

| Hardware Property | Polaris (`gfx803`) Reality | Practical Consequence |
|---|---|---|
| **Wavefront Width** | **Wave64 only** (no Wave32 mode) | Any kernel assuming `warpSize == 32` silently drops half of every wave (28–48% silent corruption in reductions/norms). |
| **BF16 / MFMA / Tensor Cores & `v_fma_f32`** | **None**; consumer Polaris runs `v_fma_f32` at **1/4 rate (~1.27 TFLOPS)**, while `v_mac_f32` runs at **full rate (5.12 TFLOPS)** | `bf16` must be cast to `fp16`/`fp32`; no FlashAttention/CK/MFMA; avoiding `fmaf()` in favor of `v_mac_f32` + zero-spill register pipelining unlocks **`4.33 TFLOPS` FP16 (84.6% peak)**, **`4.00 TFLOPS` FP32**, **`192.5 GB/s` GEMV**, and **`7.99×` native HIP FlashAttention-2** via [`rocm/sgemm-shim/`](../rocm/sgemm-shim/README.md) & [`torch/gfx803_ops/`](../torch/gfx803_ops/). |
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
| **Clean-Room Unified FP32+FP16 GEMM/GEMV/Split-K Shim (MIT)** | `make -C rocm/sgemm-shim` ([`rocm/sgemm-shim/`](../rocm/sgemm-shim/README.md)) | 4-tier (Tier-0 Wave64 GEMV + 2-pass Split-K + 2-stage register-pipelined Tier-1/2/3) zero-spill `v_mac_f32` (`124` kernels / `0` spills / `0 v_fma_f32`) | `libgfx803_sgemm_shim.so`: **`4.33 TFLOPS`** FP16 (`84.6%` peak, **`86.6×`** @ `4096³ TN`), **`4.00 TFLOPS`** FP32, **`192.5 GB/s`** LLM decode GEMV (`85.9%` GDDR5 peak, **`6.8×`** vs rocBLAS), **`27×`** Split-K, **`8.46×`** FP16 LLM train |
| **Native HIP Wave64 FlashAttention-2 (MIT)** | `make -C torch/gfx803_ops/csrc` ([`flash_attn_gfx803.hip`](../torch/gfx803_ops/csrc/flash_attn_gfx803.hip)) | ABI-independent `ctypes` HIP shared library (`16` kernels / `0` spills / `0 v_fma_f32` / `496 ds_swizzle_b32`, `1 ≤ D ≤ 128`, GQA/causal/masks) | `libgfx803_flash_attn.so` (272 KB): `L=8192` causal **`38.2 ms` / `16.0 MiB`** (**`7.99×` faster, `308×` less VRAM** vs `305.1 ms / 4,936 MiB`), non-causal **`70.4 ms`** (`3.78×`, `1.95 TF`), GQA `L=4096 D=128` **`132.2 ms`** (`1.82×`, `78×` less VRAM) |
| **Pre-Baked MIOpen `gfx803_32`/`36` FindDB & Tuner** | [`rocm/miopen-db/gfx803_32.HIP.fdb.txt`](../rocm/miopen-db/gfx803_32.HIP.fdb.txt) + [`tune-miopen-gfx803.sh`](../rocm/tune-miopen-gfx803.sh) | 1,449 live RX 570 tuned shapes converted via [`ufdb_to_fdb.py`](../rocm/miopen-db/ufdb_to_fdb.py) into system FindDB format (symlinked to `gfx803_36` for RX 480/580/590) | Eliminates MIOpen `File is unreadable` warning & cold-start Conv2d stall in GHCR images (`SD UNet 1147 ms → 6.64 ms`) |
| **Independent ROCm 10.2 (`TheRock`) Build** | `bash rocm/build-rocm10.2-independent.sh [--preflight]` ([`build-rocm10.2-independent.sh`](../rocm/build-rocm10.2-independent.sh)) | `ROCm/TheRock@release/therock-10.2` (`9a27442c51d1`) + `r800` + MIT GEMM shim | Zero-Schaka independent ROCm 10.2 toolchain (`--preflight` live-verified) |

---

## 4. Polaris (`gfx803`) Performance Engineering Deep-Dive (Live RX 570 Findings)

### 4.1 Breaking the 4.3 TFLOPS, 192 GB/s GEMV & 7.99× FlashAttention-2 Barriers
Five GCN4 microarchitectural techniques unlocked **84.6% of RX 570 peak compute (`4.33 TFLOPS` FP16 / `4.00 TFLOPS` FP32)**, **85.9% of GDDR5 bandwidth (`192.5 GB/s` LLM decode GEMV)**, and **`7.99×` faster / `308×` lower-VRAM FlashAttention-2** in [`rocm/sgemm-shim/gfx803_sgemm_shim.hip`](../rocm/sgemm-shim/gfx803_sgemm_shim.hip) and [`torch/gfx803_ops/csrc/flash_attn_gfx803.hip`](../torch/gfx803_ops/csrc/flash_attn_gfx803.hip):
1. **`v_fma_f32` vs `v_mac_f32`**: Consumer Polaris (`gfx803`) executes IEEE fused `v_fma_f32` at **1/4 rate (~1.27 TFLOPS ceiling)**, whereas unfused `v_mac_f32_e32` executes at **full rate (5.12 TFLOPS)**. Avoiding `fmaf()` (`-ffp-contract=off` / `acc += a * b`) emits **`11,699 v_mac_f32` / `0 v_fma_f32`** in the GEMM shim and **`4,960 v_mac_f32` / `0 v_fma_f32`** in FlashAttention-2.
2. **2-Stage Register Pipelining & Zero-Spill Allocation**: Explicit `kk += 2` register-fragment double-buffering (`__builtin_amdgcn_sched_barrier(0)`) overlaps `ds_read_b128` loads with 64 `v_mac_f32` ops while maintaining **0 VGPR spills and 0 scratch bytes/lane across all 124 GEMM kernels and all 16 FlashAttention-2 kernels**, pushing FP16 `4096³ TN` to **`4.33 TFLOPS` (84.6% peak)** and FP32 `2048³ TN` to **`4.00 TFLOPS`**.
3. **Power-of-2 `K` L2-Bank Staggering + Tier-0 Wave64 GEMV + Deterministic 2-Pass Split-K**:
   - L2-bank K-tile staggering fixes `NT`/`TN` bank-0 camping (`512³ NT +83%`, `4096³ FP16 TN 86.6×`).
   - **Tier-0 Wave64 GEMV (`M/N ≤ 16`)**: 64 lanes coalesced across `K` via `uint4`/`float4` + LDS `B`-staging + 6-step `__shfl_down` hits **`191.7 GB/s` FP16 (`6.7–6.8×` vs rocBLAS)** and **`192.5 GB/s` FP32 (85.9% GDDR5 peak)** on LLM decode (`4096→11008`, `4096→4096`, `2048→5504`).
   - **Deterministic 2-Pass Split-K**: Saturates all 32 CUs when `tiles_m * tiles_n < 64` and `k >= 1024` (`64×256×8192 NT`: **`2.15 TF` = `27×` vs rocBLAS**; `256×256×8192`: **`3.30 TF` = `6.6×`**).
4. **ABI-Independent Native HIP Wave64 FlashAttention-2 (`libgfx803_flash_attn.so`)**: Split-`D` Wave64 cooperative tiling (`G = 4/8`) using single-instruction GCN4 `ds_swizzle_b32` (`0 ds_bpermute`), `v_exp_f32`, zero-copy strided dispatch, GQA, causal early-exit, and `O(N)` VRAM via `ctypes` (works identically across PyTorch 2.14, 2.15, and 2.16+ without recompilation):
   - **`B1·H8·L8192·D64` causal:** `305.1 ms (4,936 MiB)` → **`38.2 ms` (`16.0 MiB`)** — **`7.99×` faster, `308×` less VRAM** (`max_err=4.9e-4`)
   - **`B1·H8·L8192·D64` non-causal:** `266.4 ms (4,712 MiB)` → **`70.4 ms` (`16.0 MiB`, `1.95 TF`)** — **`3.78×` vs Math / `2.09×` vs Python chunked**
   - **`B1·H32/8·L4096·D128` GQA causal:** `240.7 ms (4,992 MiB)` → **`132.2 ms` (`64.0 MiB`)** — **`1.82×` faster, `78×` less VRAM**
   - **`B2·H12·L2048·D64` non-causal:** `27.8 ms (918 MiB)` → **`13.0 ms` (`12.0 MiB`, `1.98 TF`)** — **`2.13×` faster, `76×` less VRAM**
5. **Measured End-to-End PyTorch App Gains (RX 570, Zero Model Code Changes)**:
   - **FP16 LLM Transformer Training (`fwd+bwd`, `seq=1024, d=2048, ffn=5504` SwiGLU + QKV + SDPA):** `816.03 ms → 96.47 ms` (**`8.46×` faster**!)
   - **FP16 LLM Prefill (`fwd`):** `59.08 ms → 34.36 ms` (**`1.72×` faster**, `29,800 tok/s/layer`)
   - **4-Layer FP16 Transformer Top-k Decode (`02_transformer_topk_decode.py`):** `97.0 → 121.4 tok/s` (**`+25.2%`** via Tier-0 Wave64 GEMV)
   - **FP16 AMP CNN Training (`01_cnn_amp_training.py`):** `483.0 → 502.6 img/s` (**`+4.1%`**)

### 4.2 Empirical D2H Bandwidth Audit (`1.55–1.65 GB/s` vs `10.53 GB/s` H2D)
In ROCm 10.1 CLR (`rocm-systems@7da43026`), `d2h-staged-copy` and `h2d-staged-copy` keep `enablePin = false` (`rocblit.cpp:71,146`) and `rocsettings.cpp:40` sets `GPU_STAGING_BUFFER_SIZE` to `1 MiB` by default. Live RX 570 A/B sweeps across `4 / 16 / 64 MiB` (fresh `.cpu()`, pre-faulted `copy_()`, and `pin_memory=True` `copy_()`) established:
- **Keep default `GPU_STAGING_BUFFER_SIZE=1` (unset):** Increasing `GPU_STAGING_BUFFER_SIZE` to `8` or `16` (with or without `GPU_FORCE_BLIT_COPY_SIZE=65536`) **regresses both D2H (`1.53 → 1.30–1.43 GB/s`) and H2D (`7.60 → 5.04 GB/s`)** because larger buffers lose H2D ring pipelining and overflow CPU caches.
- **Hardware/ROCr ceiling:** Even single-chunk `16 MiB` `pin_memory=True` copies cap at `~1.43–1.55 GB/s` under `HSA_ENABLE_SDMA=0` (required on Polaris/VFIO to prevent SDMA hangs) due to uncached/WC-mapped GTT CPU readback and single-unroll compute-blit writes (`amd_blit_kernel.cpp:86`). Do **not** override `GPU_STAGING_BUFFER_SIZE` or enable `HSA_ENABLE_SDMA=1`.
