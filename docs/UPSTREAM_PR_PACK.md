# Upstream Contribution Pack for `Schaka/rocm-gfx803` & the ROCm Polaris Ecosystem

> **Upstream Credit:** Every piece of work in this repository builds directly on [`Schaka/rocm-gfx803`](https://github.com/Schaka/rocm-gfx803)'s foundational ROCm 10.1 / PyTorch / Triton / MIGraphX / ONNX Runtime / vLLM compiler and runtime fixes — including the legacy 32-bit doorbell, TC invalidate fence, 131K AQL ring, and the PR #12 / PR #13 native Linux 7.0 `h2d-staged-copy` and D2H non-zero offset fixes (`8a28235d` / `rocm-systems@7da43026`).
>
> This document packages our four cleanest, self-contained, MIT-licensed downstream breakthroughs into **ready-to-submit upstream Pull Requests** so `Schaka/rocm-gfx803` (and the wider `gfx803` community) can adopt any subset independently with zero cross-PR coupling.

---

## Contribution Overview

| PR # | Title / Scope | Target Upstream Area | License | Risk / Blast Radius |
|---|---|---|---|---|
| **PR 1** | Clean-room 3-file `r800` addrlib restoration (`imageSupport=1`) | `patches/rocm-systems/` & `scripts/build/rocr-clr.sh` | Upstream ROCr / MIT patch | **Minimal** — 3 files (`55` diff lines) + `r800` dir from `ROCR-Runtime@rocm-6.4.4`; zero drift on ROCm 10.1 & 10.2 |
| **PR 2** | Clean-room MIT 4-tier `v_mac_f32` GEMM/GEMV/Split-K `LD_PRELOAD` shim | Drop-in source replacement for opaque prebuilt `libgfx803_sgemm_shim.so` | **MIT** | **Low** — 100% auditable `.hip` source, drop-in ABI, `GFX803_SHIM_DISABLE_HGEMM=1` escape hatch |
| **PR 3** | PyTorch 2.15 `TensorTopK` C++ `should_use_sort` + ephemeral `-O0` clang 24 overlay | Closes `Schaka #8` cleanly & unblocks Draft PR #10 (`release/2.15`) | BSD / MIT | **Minimal** — `gfx803`-gated C++ guard + build-time-only `TensorTopK.hip` `-O0` flag |
| **PR 4** | Pre-baked 1,449-shape MIOpen `gfx803_32`/`36` FindDB + ABI-independent Wave64 FlashAttention-2 | `/opt/rocm/share/miopen/db/` + optional `ctypes` SDPA kernel | **MIT** | **Zero-risk additive** — text FindDB + standalone 272 KB `.so` with zero `libtorch` ABI coupling |

---

## PR 1: Restore HSA Image / Texture Support (`r800` Addrlib, `imageSupport=1`)

### Suggested PR Title
`rocr: restore r800 addrlib from ROCm 6.4.4 (imageSupport=1, maxTex2D=16384)`

### Problem & Motivation
ROCm 7+ removed `image/addrlib/src/r800/` (`siaddrlib.cpp`, `ciaddrlib.cpp`, `egbaddrlib.cpp`) from `ROCR-Runtime`. On Polaris (`gfx803`), `ImageManagerKv` fails with `HSA_STATUS_ERROR_OUT_OF_RESOURCES` during address-library initialization, causing CLR to disable image support (`hipDeviceAttributeImageSupport == 0`) and breaking texture/array workloads (HIP `hipMallocArray`, Blender Cycles HIP textures, OpenCL/HIP image sampling).

### Exact Files & Patch Scope (from This Repo)
- Patch: [`rocm/rocr-r800-addrlib.patch`](../rocm/rocr-r800-addrlib.patch) (clean-room 3-file diff, 55 lines total):
  1. `projects/rocr-runtime/runtime/hsa-runtime/CMakeLists.txt` (+3 lines: register `ciaddrlib.cpp`, `egbaddrlib.cpp`, `siaddrlib.cpp` under `if(${IMAGE_SUPPORT})`)
  2. `projects/rocr-runtime/runtime/hsa-runtime/image/addrlib/src/core/addrlib.cpp` (+17 lines: restore `CIASICIDGFXENGINE_SOUTHERNISLAND` switch dispatching `SiHwlInit` / `CiHwlInit`)
  3. `projects/rocr-runtime/runtime/hsa-runtime/image/addrlib/src/core/addrlib.h` (+2 lines: forward-declare `SiHwlInit` and `CiHwlInit`)
- Unmodified upstream `r800` source directory copied during build:
  - `ROCm/ROCR-Runtime@rocm-6.4.4` (`044c4226baf27401483b2903400647eae96e6f44`): `runtime/hsa-runtime/image/addrlib/src/r800/` → `projects/rocr-runtime/runtime/hsa-runtime/image/addrlib/src/r800/`
- Reference build & ROCm 10.2 readiness scripts:
  - [`rocm/build-rocr10.sh`](../rocm/build-rocr10.sh)
  - [`rocm/check-rocm10.2-readiness.sh`](../rocm/check-rocm10.2-readiness.sh)

### Verification Commands
```bash
# 1. Verify zero context drift on ROCm 10.1 (7da43026) and ROCm 10.2 (release/therock-10.2)
bash rocm/check-rocm10.2-readiness.sh

# 2. Rebuild libhsa-runtime64.so with Schaka's PR #13 ROCr patch stack + r800
bash rocm/build-rocr10.sh

# 3. Live hardware verification (checks imageSupport=1, maxTex2D=16384, hipMallocArray=0)
./rocm/verify-gfx803.sh --check-r800
```

### Live RX 570 Proof Summary
- **ROCm 10.1 (`rocm-systems@7da43026` + Schaka PR #13 `8a28235d`):** Compiles cleanly with Ninja/GCC, passes `18/18` host+container checks, restores **`imageSupport=1`**, **`maxTex2D=16384`**, **`hipMallocArray=0`**, **0 AMDGPU VM faults**.
- **ROCm 10.2 (`ROCm/rocm-systems@release/therock-10.2`, `43fa692e568e`):** Audited with **zero context drift** and **full compile + link verified** (`libhsa-runtime64.so.1.21.0`, `5.3 MB`), continuously monitored by [`.github/workflows/rocm10.2-watch.yml`](../.github/workflows/rocm10.2-watch.yml).

---

## PR 2: Clean-Room MIT 4-Tier `v_mac_f32` GEMM / Wave64 GEMV / Split-K Shim

### Suggested PR Title
`rocblas: replace prebuilt SGEMM shim with auditable MIT 4-tier v_mac_f32 FP32+FP16 GEMM/GEMV/Split-K shim`

### Problem & Motivation
Upstream images currently rely on an opaque prebuilt FP32 SGEMM shim (`0.17–0.92 TFLOPS`) while stock `rocBLAS` FP16 Tensile kernels cap around `1.8–2.26 TFLOPS`, collapse to `0.05–0.13 TFLOPS` on `TN`, drop to `0.08–0.60 TFLOPS` on small-`M×N`/large-`K` shapes, and achieve only `25.9–38.2 GB/s` on LLM decode GEMV.

Replacing the opaque binary with a **single-file, zero-external-dependency MIT `.hip` source** built directly in CI makes the runtime 100% reproducible and auditable while unlocking **84.6% of RX 570 peak compute** and **85.9% of GDDR5 bandwidth**.

### Exact Files & Patch Scope (from This Repo)
- [`rocm/sgemm-shim/gfx803_sgemm_shim.hip`](../rocm/sgemm-shim/gfx803_sgemm_shim.hip) (standalone MIT HIP source)
- [`rocm/sgemm-shim/Makefile`](../rocm/sgemm-shim/Makefile) (`hipcc -O3 -Wall -Wextra -fPIC -shared --offload-arch=gfx803 -lrocblas -ldl`)
- [`rocm/sgemm-shim/README.md`](../rocm/sgemm-shim/README.md) (full architecture notes & benchmark tables)
- Intercepted symbols: `rocblas_sgemm[_strided_batched]`, `rocblas_hgemm[_strided_batched]`, `rocblas_gemm[_strided_batched]_ex` (`f32_r` and `f16_r` with `f32_r`/`f16_r` compute, host & device pointer modes). All other dtypes (`i8_r` / `torch._int_mm`, `bf16_r`, `f64_r`, mixed precision) pass untouched via `dlsym(RTLD_NEXT, ...)`.
- Runtime opt-out: `GFX803_SHIM_DISABLE_HGEMM=1` forwards FP16 HGEMM to stock `librocblas.so` while retaining FP32 SGEMM interception.

### Key Technical Highlights
- **124 kernel instantiations, 0 VGPR spills, 0 SGPR spills, 0 scratch bytes/lane, `11,699 v_mac_f32` / `0 v_fma_f32`** (audited via `-Rpass-analysis=kernel-resource-usage` and GCN4 disassembly).
- **Tier 0 Wave64 GEMV / Skinny-GEMM (`m <= 16` or `n <= 16`):** 16B `uint4`/`float4` K-coalesced loads, cooperative LDS `B`-staging (`8–16 KB` for `B = 5..16`), 6-step `__shfl_down` reduction.
- **Deterministic 2-Pass Split-K (`k >= 1024`, `tiles < 64`, `batch == 1`):** Thread/multi-stream-safe lazily allocated FP32 workspace (`≤ 16 MiB`, freed via `atexit`), coalesced `vec4` Pass-2 reduction (zero `atomicAdd` nondeterminism).
- **Tier 1/2/3 Aligned & Boundary-Guarded GEMM:** 2-stage register double-buffering (`mma_8x8_k16_pipelined` + `#pragma unroll 1` + `__builtin_amdgcn_sched_barrier(0)`), 256-byte L2-bank K-tile staggering (`(bx & 15) * 4` FP32 / `* 8` FP16), safe arbitrary odd/unaligned `1×1×1`..`4096³` tail handling.

### Verification Commands
```bash
# 1. Build cleanly with 0 warnings under -Wall -Wextra (~1.07 MB output)
make -C rocm/sgemm-shim

# 2. Verify zero spills & zero v_fma_f32
/opt/rocm/bin/hipcc -O3 -Wall -Wextra -fPIC -shared --offload-arch=gfx803 \
  -Rpass-analysis=kernel-resource-usage -I/opt/rocm/include \
  rocm/sgemm-shim/gfx803_sgemm_shim.hip -o /tmp/libgfx803_sgemm_shim.so \
  -L/opt/rocm/lib -lrocblas -ldl

# 3. End-to-end GEMM correctness & Conv2d non-interference check
LD_PRELOAD=$PWD/rocm/sgemm-shim/libgfx803_sgemm_shim.so ./rocm/verify-gfx803.sh --check-r800
```

### Live RX 570 Proof Summary
- **FP16 HGEMM:** **`4.32–4.33 TFLOPS`** (`84.6%` peak, **`86.6×`** vs stock rocBLAS `0.05 TF` @ `4096³ TN`); `4.20 TF` @ `4096³ NT` (`2.35×`); `3.66 TF` @ SDPA `bmm(12,1024,64)` (`2.19×`).
- **FP32 SGEMM:** **`4.00 TFLOPS`** @ `2048³ TN` (`4.12 TF` @ `3840³ TN`); `3.78 TF` @ `4096³ NN` (`16.4×` vs upstream shim).
- **Tier-0 Wave64 GEMV:** **`191.7 GB/s`** FP16 (`6.7–6.8×` vs rocBLAS on `4096→4096` / `2048→5504`) and **`192.5 GB/s`** FP32 (`85.9%` GDDR5 peak); boosts `02_transformer_topk_decode.py` from `97.0 → 121.4 tok/s` (`+25.2%`).
- **Split-K:** **`2.15–3.34 TFLOPS`** FP16 (**`26.9×`** @ `64×256×8192 NT`), **`1.87–3.16 TFLOPS`** FP32.
- **End-to-End LLM Training (`fwd+bwd`, `seq=1024, d=2048, ffn=5504`):** `816.03 ms → 96.47 ms` (**`8.46×` faster**); **0 AMDGPU VM faults**.

---

## PR 3: PyTorch 2.15 `TensorTopK` C++ Sort Fallback + Ephemeral `-O0` Clang 24 Build Overlay

### Suggested PR Title
`pytorch-2.15: native C++ gfx803 TensorTopK sort fallback, Wave64 C10_WARP_SIZE, rocBLAS _int_mm & clang 24 -O0 overlay`

### Problem & Motivation
This PR directly addresses **`Schaka/rocm-gfx803` open PR #8** (`torch.topk` page-0 GPU VM fault on small inputs like `float32 [2, 4], k=2`) and unblocks **Draft PR #10** (PyTorch `release/2.15` bring-up) on ROCm 10.1's AMD clang 24:
1. Both `WarpMergeSortTopK` and `sbtopk::gatherTopK` fault (`VM fault at page 0` on `TC4`, `hipErrorIllegalAddress`) on `gfx803`.
2. Compiling `TensorTopK.hip` at `-O1+` with ROCm 10.1's clang 24 triggers a SelectionDAG infinite loop / OOM on 16-bit `BUILD_VECTOR` lowering for `gfx803`.
3. Upstream `pytorch@v2.15.0` also requires two small `gfx803` fixes (`__GFX8__` Wave64 `C10_WARP_SIZE_INTERNAL() == 64` to eliminate 28–48% silent `LayerNorm`/`RMSNorm` corruption, and `int8_gemm` fallback to `rocblas_gemm_ex` I8I_HPA when `!isGPUArch(getHipblasltSupportedArchs())`).

### Exact Files & Patch Scope (from This Repo)
- [`torch/patches/pytorch-2.15/gfx803-topk-sort-fallback.patch`](../torch/patches/pytorch-2.15/gfx803-topk-sort-fallback.patch) (`aten/src/ATen/native/cuda/TensorTopK.cpp`):
  - Handles `self.dim() == 0` and ROCm `kBool` (via `kByte` sort) cleanly inside `topk_out_with_sort`.
  - Routes all non-empty tensors on `gfx803` (`at::detail::getCUDAHooks().isGPUArch({"gfx803"})`) through GPU sort in `should_use_sort`.
  - Moves the `if (k == 0) return;` guard ahead of `should_use_sort` so `k == 0` never launches a sort kernel.
- Companion PyTorch 2.15 patches (can be bundled or split as sub-commits):
  - [`torch/patches/pytorch-2.15/gfx803-c10-warp-size-wave64.patch`](../torch/patches/pytorch-2.15/gfx803-c10-warp-size-wave64.patch) (`torch/headeronly/macros/Macros.h`: `#if defined(__GFX8__) || defined(__GFX9__)`)
  - [`torch/patches/pytorch-2.15/gfx803-int8-gemm-rocblas.patch`](../torch/patches/pytorch-2.15/gfx803-int8-gemm-rocblas.patch) (`aten/src/ATen/cuda/CUDABlas.cpp`: `int8_gemm_rocblas` fallback)
- Ephemeral build-time clang 24 `-O0` overlay (no permanent rootfs mutation):
  - Reference implementation in [`torch/scripts/build-pytorch-2.15.sh`](../torch/scripts/build-pytorch-2.15.sh) (lines 115–130): mounts a private-namespace `overlayfs` over `/opt/rocm/core-10.1/lib/llvm/bin` wrapping `clang++` to append `-O0` **only** when `$*` matches `*TensorTopK.hip*` (preserving `$ORIGIN/../lib` resolution). In a Dockerfile build stage, the same 5-line wrapper can be placed on `PATH` or installed in the builder stage only.

### Verification Commands
```bash
# 1. Confirm all 3 patches apply cleanly on pytorch/pytorch@v2.15.0
for p in gfx803-c10-warp-size-wave64.patch gfx803-int8-gemm-rocblas.patch gfx803-topk-sort-fallback.patch; do
  git -C /path/to/pytorch apply --check "torch/patches/pytorch-2.15/$p"
done

# 2. Full reproducible wheel build (torch 2.15.0 + torchvision 0.29.2 + torchaudio 2.11.1)
bash torch/scripts/build-pytorch-2.15.sh
bash torch/scripts/build-vision-audio-2.15.sh

# 3. Live GPU parity & zero-VM-fault check with runtime autoload disabled
GFX803_OPS_AUTOLOAD=0 python -c "
import torch
x = torch.randn(2, 4, device='cuda', requires_grad=True)
v, idx = torch.topk(x, 2)
v.sum().backward()
assert torch.allclose(v.cpu(), torch.topk(x.detach().cpu(), 2).values)
a = torch.randint(-10, 10, (64, 64), dtype=torch.int8, device='cuda')
b = torch.randint(-10, 10, (64, 64), dtype=torch.int8, device='cuda')
assert torch.equal(torch._int_mm(a, b).cpu(), torch._int_mm(a.cpu(), b.cpu()))
print('PyTorch 2.15 native C++ topk + _int_mm PASS')
"
```

### Live RX 570 Proof Summary
- Built and published full wheel trio: `torch-2.15.0+gfx803` (`164 MB`), `torchvision-0.29.2+gfx803` (`1.2 MB`), `torchaudio-2.11.1+gfx803` (`988 KB`), also layered as `ghcr.io/minpeter/rocm-gfx803:pytorch2.15`.
- Live-verified on RX 570 with `GFX803_OPS_AUTOLOAD=0`: **native C++ `torch.topk`** (including `[2, 4], k=2`, `0-d`, `k=0`, `bool`, and autograd backward), **Wave64 `LayerNorm`/`RMSNorm` (`64..2048` & strided)**, **`torch._int_mm`**, `torchvision` (`nms`, `roi_align`), and `torchaudio` (`MelSpectrogram`) — **bit-identical decode parity vs PyTorch 2.14 and 0 AMDGPU VM faults**.

---

## PR 4: Pre-Baked MIOpen `gfx803_32`/`36` FindDB + ABI-Independent Wave64 FlashAttention-2

### Suggested PR Title
`miopen & sdpa: ship pre-baked 1,449-shape gfx803_32/36 FindDB + ABI-independent Wave64 FlashAttention-2`

### Problem & Motivation
Two major UX and performance gaps remain on a fresh `gfx803` container:
1. **MIOpen cold-start stalls & unreadable DB warnings:** Upstream ROCm 10.1 deleted `/opt/rocm/share/miopen/db/gfx803_32.HIP.fdb.txt` and `gfx803_36.HIP.fdb.txt`, triggering `File is unreadable` warnings and multi-second cold-start Conv2d searches (e.g., Stable Diffusion UNet stalling for `1,147 ms` on cold runs).
2. **Long-context SDPA OOM & latency:** Because `gfx803` lacks FlashAttention/CK kernels, PyTorch's math SDPA materializes `O(N²)` score matrices (`4,936 MiB` / `305.1 ms` on `B1·H8·L8192·D64` causal), exhausting 8 GiB VRAM.

### Exact Files & Patch Scope (from This Repo)
- **Part A — Pre-baked MIOpen System FindDB (269 KB text):**
  - [`rocm/miopen-db/gfx803_32.HIP.fdb.txt`](../rocm/miopen-db/gfx803_32.HIP.fdb.txt) (1,449 live RX 570 tuned FP16 & FP32 Conv2d / ConvTranspose2d shapes)
  - [`rocm/miopen-db/ufdb_to_fdb.py`](../rocm/miopen-db/ufdb_to_fdb.py) (reproducible `.ufdb.txt` → system `.fdb.txt` converter)
  - [`rocm/tune-miopen-gfx803.sh`](../rocm/tune-miopen-gfx803.sh) (audit & warmup helper)
  - Install step (from [`rocm/Dockerfile:90-98`](../rocm/Dockerfile)): copy `gfx803_32.HIP.fdb.txt` into `/opt/rocm/share/miopen/db/` and symlink `gfx803_36.HIP.fdb.txt → gfx803_32.HIP.fdb.txt` for 36-CU RX 480 / 580 / 590 cards.
- **Part B — ABI-Independent Native HIP Wave64 FlashAttention-2 (MIT):**
  - [`torch/gfx803_ops/csrc/flash_attn_gfx803.hip`](../torch/gfx803_ops/csrc/flash_attn_gfx803.hip) (standalone MIT HIP kernel, **0 `libtorch` dependency**)
  - [`torch/gfx803_ops/csrc/Makefile`](../torch/gfx803_ops/csrc/Makefile) (`hipcc -O3 -Wall -Wextra -ffp-contract=off -fPIC -shared --offload-arch=gfx803`)
  - [`torch/gfx803_ops/_flash_attn.py`](../torch/gfx803_ops/_flash_attn.py) (`ctypes.CDLL` wrapper passing raw device pointers + `torch.cuda.current_stream().cuda_stream`; opt-out via `GFX803_DISABLE_NATIVE_FLASH_ATTN=1`)
  - Works identically across **PyTorch 2.14, 2.15, and 2.16+** with zero C++ ABI lock-in.

### Verification Commands
```bash
# 1. Verify MIOpen FindDB loads with zero "File is unreadable" warnings
bash rocm/tune-miopen-gfx803.sh --check

# 2. Build & audit FlashAttention-2 (16 kernels, 0 spills, 0 v_fma_f32, 0 ds_bpermute)
make -C torch/gfx803_ops/csrc audit

# 3. Verify FlashAttention-2 parity, causal/GQA/mask/strided dispatch, and fallback guards
./rocm/rocm-run python torch/tests/test_ops.py
```

### Live RX 570 Proof Summary
- **MIOpen FindDB:** Eliminates MIOpen `File is unreadable` warning and cuts cold-start Stable Diffusion UNet Conv2d latency from **`1,147 ms → 6.64 ms`** (`1,449` tuned shapes).
- **Native HIP Wave64 FlashAttention-2 (`libgfx803_flash_attn.so`, `272 KB`, 16 kernels, 0 spills, `4,960 v_mac_f32 / 0 v_fma_f32`, `496 ds_swizzle_b32 / 0 ds_bpermute`):**
  - `B1·H8·L8192·D64` causal: `305.1 ms (4,936 MiB)` → **`38.2 ms` (`16.0 MiB`)** — **`7.99×` faster, `308×` less VRAM** (`max_err=4.9e-4`)
  - `B1·H8·L8192·D64` non-causal: `266.4 ms (4,712 MiB)` → **`70.4 ms` (`16.0 MiB`, `1.95 TF`)** — **`3.78×` vs Math / `2.09×` vs Python chunked**
  - `B1·H32/8·L4096·D128` GQA causal: `240.7 ms (4,992 MiB)` → **`132.2 ms` (`64.0 MiB`)** — **`1.82×` faster, `78×` less VRAM**
  - `B2·H12·L2048·D64` non-causal: `27.8 ms (918 MiB)` → **`13.0 ms` (`12.0 MiB`, `1.98 TF`)** — **`2.13×` faster, `76×` less VRAM**

---

## Suggested Upstream Submission Order

1. **PR 1 (`rocr-r800-addrlib.patch`)** — smallest diff (3 files, 55 lines), immediate value for ROCm 10.1 and already compile-verified for ROCm 10.2 (`release/therock-10.2`).
2. **PR 3 (`TensorTopK` C++ fallback + PyTorch 2.15 patches + clang 24 `-O0` overlay)** — directly resolves open PR #8 and accelerates Draft PR #10.
3. **PR 2 (MIT 4-tier `v_mac_f32` GEMM/GEMV/Split-K shim)** — eliminates opaque binary shims in CI while delivering `4.33 TFLOPS` / `192.5 GB/s` across every downstream PyTorch, vLLM, and MIGraphX user.
4. **PR 4 (Pre-baked MIOpen FindDB + ABI-independent Wave64 FlashAttention-2)** — purely additive quality-of-life and long-context SDPA win that survives future PyTorch upgrades without ABI churn.
