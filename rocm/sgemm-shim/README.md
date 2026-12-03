# Standalone Clean-Room `libgfx803_sgemm_shim.so` (MIT)

A clean-room, auditable, zero-external-dependency HIP `LD_PRELOAD` **FP32 SGEMM + FP16 HGEMM** shim for AMD Polaris (`gfx803`: RX 470 / 480 / 570 / 580 / 590), eliminating the opaque prebuilt shim binary inherited from upstream images while pushing:
- **FP32 SGEMM** to **`3.51–3.86 TFLOPS`** across all 4 layouts (`NN`, `NT`/`nn.Linear`, `TN`, `TT`) — up to **`22×`** faster than the stock upstream shim.
- **FP16 HGEMM** (`f16_r` in/out, FP32 accumulate) to **`3.92–4.12 TFLOPS` (~80.5% of RX 570 theoretical peak)** across all 4 layouts — **`1.4–2.9×`** faster than stock rocBLAS/upstream shim on `NN`/`NT`/`TT`, **`2.0×`** faster on batched SDPA `bmm`, and **`32–82×`** faster on `TN` (where stock rocBLAS Tensile collapses to `0.05–0.13 TFLOPS`).

## Why It Exists

ROCm 10.x `rocBLAS` / Tensile removed `gfx803` FP32 SGEMM assembly kernels, and its remaining `gfx803` FP16 Tensile kernels cap around `1.8–2.3 TFLOPS` (and collapse to `0.05–0.13 TFLOPS` on `TN`). Preloading this shared library intercepts:
- `rocblas_sgemm` and `rocblas_sgemm_strided_batched`
- `rocblas_hgemm` and `rocblas_hgemm_strided_batched`
- `rocblas_gemm_ex` and `rocblas_gemm_strided_batched_ex` when:
  - FP32: `a/b/c/d/compute == rocblas_datatype_f32_r`
  - FP16: `a/b/c/d == rocblas_datatype_f16_r` and `compute ∈ {rocblas_datatype_f32_r, rocblas_datatype_f16_r}` (handling `alpha`/`beta` as `float` or `rocblas_half` in both host and device pointer modes)

and dispatches custom Polaris-tuned GCN4 HIP kernels compiled directly with `--offload-arch=gfx803`. All other dtypes (INT8 `torch._int_mm`, BF16, FP64, mixed precision) forward untouched via `dlsym(RTLD_NEXT, ...)` to real `librocblas.so`.

### Optional Escape Hatch
- Set `GFX803_SHIM_DISABLE_HGEMM=1` (default `0`, enabled) to forward FP16 HGEMM calls to real `librocblas.so` while keeping FP32 SGEMM interception active.

## Polaris (`gfx803`) Microarchitecture Optimizations

1. **Full-rate `v_mac_f32` instead of quarter-rate `v_fma_f32`**: Consumer Polaris GPUs execute IEEE `v_fma_f32` (forced by `fmaf()`) at 1/4 rate (~1.27 TFLOPS ceiling on RX 570), whereas `acc += a * b` compiles to 32-bit `v_mac_f32_e32` at full FP32 rate (~5.12 TFLOPS peak @ 1250 MHz). Audited ISA across all 24 kernel instantiations (12 FP32 + 12 FP16) confirms **0 `v_fma_f32`** and **1,536 `v_mac_f32`** instructions.
2. **Convert-once FP16 HGEMM with single-load `uint4` prefetch**: Because Polaris (`gfx803`) has no packed FP16x2 FMA (`v_pk_fma_f16` arrived in Vega), Tier 1 FP16 loads **8 halfs/thread in a single 16-byte `uint4` (`flat_load_dwordx4`) per matrix** (half the global loads and half the prefetch VGPRs of FP32), converts `__half -> float` once on LDS store (`v_cvt_f32_f16`), runs the exact bank-conflict-free `ds_read_b128` + `v_mac_f32` inner loop with zero inner-loop conversion overhead, and writes 4-half `uint2` (`flat_store_dwordx2`) vectors in the epilogue (`v_cvt_f16_f32`, IEEE RN rounding).
3. **3-tier zero-spill kernel dispatch** (verified via `-Rpass-analysis=kernel-resource-usage`, **0 VGPR spills, 0 SGPR spills, 0 bytes/lane scratch across all 24 kernels**):
   - **Tier 1 — Large Aligned (`128×128×16`, 8×8/thread, 256 threads)**: Double-buffered exact `32,768 B` LDS (`1 __syncthreads()` per K-tile), register prefetching overlapped with 1,024 FMAs/tile, `108–111` VGPRs (FP32) / `99–102` VGPRs (FP16), `2 waves/SIMD` (`8 waves/CU`), 2×2 Wave64 tiling for bank-conflict-free `ds_read_b128`, 4×4 sub-tiled FMA ordering, and `SWIZZLE_M = 8` L2 workgroup swizzling. Dispatched when `m % 128 == 0`, `n % 128 == 0`, `k >= 16 && k % 16 == 0`, aligned pointers/strides, and at least 64 blocks.
   - **Tier 2 — Small/Medium Aligned (`64×64×16`, 4×4/thread, 256 threads)**: Double-buffered exact `16,384 B` LDS, `43–46` VGPRs (FP32) / `39–42` VGPRs (FP16), `4 waves/SIMD` (`16 waves/CU`), saturating all 32 CUs on `256..768` and batched SDPA shapes.
   - **Tier 3 — Generic Boundary-Guarded (`64×64×16`, 4×4/thread, 256 threads)**: `34–53` VGPRs, `8,704 B` LDS (`4–7 waves/SIMD`), transpose-aware coalesced loads, bank-conflict-free `ds_read_b128`, and `v_mac_f32`. Safely handles arbitrary odd sizes (`1×1×1`, `13×17×19`, `1000³`, `k = 0`), non-aligned slices, and odd leading dimensions.
4. **256-Byte L2-Bank / GDDR5-Channel K-Tile Staggering for `NT` (`nn.Linear`)**: On power-of-2 `K` (`512`, `1024`, `2048`, `4096`), strided-by-K layouts (`TransA || !TransB`, notably PyTorch `NT` / `nn.Linear` which calls col-major `T, N`) previously camped all workgroups simultaneously on Polaris L2 bank 0 / GDDR5 channel 0. Staggering each block's starting K-tile by `(bx & 15) * 4` tiles (FP32) or `(bx & 15) * 8` tiles (FP16) — exact multiples of the 256-byte Polaris bank interleave — spreads traffic across all 16 banks while keeping identical K-tile phase across matching `bx` for full L2 `A`-matrix reuse, boosting FP32 `NT` by **+83% at `512³`**, **+42% at `1024³`**, and **+15–18% at `2048³`**.

## Build

```bash
# Inside ROCm 10.1 container or via ./rocm/rocm-run
make -C rocm/sgemm-shim
# Output: rocm/sgemm-shim/libgfx803_sgemm_shim.so (~193 KB, 0 warnings under -Wall -Wextra)
```

## Live Measured Performance (Radeon RX 570 8 GiB, 32 CUs @ 1250 MHz, 5.12 TFLOPS Peak)

Measured via PyTorch `torch.mm` / `torch.bmm` / `nn.Linear` (`cuda.Event` timing, warmed clocks, random normal inputs):

### FP32 SGEMM

| Shape | PyTorch Layout | Stock Upstream Shim | **Unified Clean-Room Shim** | Speedup vs Stock |
|---|---|---:|---:|---:|
| **`512³`** (Tier 2) | `NN` / `NT` / `TN` / `TT` | `0.53` / `0.71` / `0.72` / `0.84 TF` | **`2.27`** / **`2.22`** / **`2.33`** / **`2.27 TF`** (`0.12 ms`) | **`4.3×` / `3.1×` / `3.2×` / `2.7×`** |
| **`1000³`** (Tier 3 odd) | `NN` / `NT` / `TN` / `TT` | `0.62` / `0.77` / `0.80` / `0.82 TF` | **`2.14`** / **`2.28`** / **`2.01`** / **`2.13 TF`** (`0.88–1.00 ms`) | **`3.5×` / `3.0×` / `2.5×` / `2.6×`** |
| **`1024³`** | `NN` | `0.54 TFLOPS` (`3.97 ms`) | **`3.59 TFLOPS`** (`0.60 ms`) | **`6.6×`** |
| **`1024³`** | `NT` (`nn.Linear`) | `0.80 TFLOPS` (`2.70 ms`) | **`3.51 TFLOPS`** (`0.61 ms`) | **`4.4×`** |
| **`1024³`** | `TN` | `0.65 TFLOPS` (`3.33 ms`) | **`3.73 TFLOPS`** (`0.58 ms`) | **`5.8×`** |
| **`1024³`** | `TT` | `0.90 TFLOPS` (`2.39 ms`) | **`3.62 TFLOPS`** (`0.59 ms`) | **`4.0×`** |
| **`2048³`** | `NN` | `0.57 TFLOPS` (`30.07 ms`) | **`3.68 TFLOPS`** (`4.67 ms`) | **`6.4×`** |
| **`2048³`** | `NT` (`nn.Linear`) | `0.84 TFLOPS` (`20.37 ms`) | **`3.68 TFLOPS`** (`4.67 ms`) | **`4.4×`** |
| **`2048³`** | `TN` | `0.60 TFLOPS` (`28.84 ms`) | **`3.86 TFLOPS`** (`4.45 ms`) | **`6.5×`** |
| **`2048³`** | `TT` | `0.92 TFLOPS` (`18.58 ms`) | **`3.71 TFLOPS`** (`4.63 ms`) | **`4.0×`** |
| **`4096³`** | `NN` | `0.23 TFLOPS` (`610.04 ms`) | **`3.71 TFLOPS`** (`37.09 ms`) | **`16.4×`** |
| **`4096³`** | `NT` (`nn.Linear`) | `0.82 TFLOPS` (`166.71 ms`) | **`3.56 TFLOPS`** (`38.58 ms`) | **`4.3×`** |
| **`4096³`** | `TN` | `0.17 TFLOPS` (`819.64 ms`) | **`3.68 TFLOPS`** (`37.32 ms`) | **`22.0×`** |
| **`4096³`** | `TT` | `0.92 TFLOPS` (`149.39 ms`) | **`3.68 TFLOPS`** (`37.32 ms`) | **`4.0×`** |
| **`bmm(12,1024,64)@(12,64,1024)`** | `NT` (SDPA) | `1.15 TFLOPS` (`1.40 ms`) | **`3.03 TFLOPS`** (`0.53 ms`) | **`2.6×`** |
| **`nn.Linear(2048→2048, bs=2048)`** | `NT` + bias | `0.84 TFLOPS` (`20.52 ms`) | **`3.75 TFLOPS`** (`4.59 ms`) | **`4.5×`** |

### FP16 HGEMM (`f16_r` in/out, FP32 accumulate)

| Shape | PyTorch Layout | Stock rocBLAS (`DISABLE_HGEMM=1`) | Stock Upstream Shim | **Unified Clean-Room Shim** | Speedup vs rocBLAS / Stock Shim |
|---|---|---:|---:|---:|---:|
| **`512³`** (Tier 2) | `NN` / `NT` / `TN` / `TT` | `1.56` / `1.60` / `1.56` / `1.54 TF` | `1.97` / `1.58` / `1.55` / `1.54 TF` | **`2.24`** / **`2.22`** / **`2.44`** / **`2.25 TF`** (`0.11–0.12 ms`) | **`1.4–1.6×`** / **`1.1–1.6×`** |
| **`1000³`** (Tier 3 odd) | `NN` / `NT` / `TN` / `TT` | `1.96` / `2.06` / `0.13` / `1.94 TF` | `2.53` / `2.10` / `0.13` / `1.94 TF` | **`2.15`** / **`2.34`** / **`2.03`** / **`2.19 TF`** (`0.86–0.98 ms`) | **`1.1–15.6×`** / **`0.85–15.6×`** |
| **`1024³`** | `NN` | `2.06 TFLOPS` (`1.04 ms`) | `2.65 TFLOPS` (`0.81 ms`) | **`3.68 TFLOPS`** (`0.58 ms`) | **`1.79×`** / **`1.39×`** |
| **`1024³`** | `NT` (`nn.Linear`) | `1.99 TFLOPS` (`1.08 ms`) | `2.00 TFLOPS` (`1.07 ms`) | **`3.71 TFLOPS`** (`0.58 ms`) | **`1.86×`** / **`1.85×`** |
| **`1024³`** | `TN` | `0.12 TFLOPS` (`18.66 ms`) | `0.12 TFLOPS` (`18.65 ms`) | **`3.78 TFLOPS`** (`0.57 ms`) | **`32.7×`** / **`32.7×`** |
| **`1024³`** | `TT` | `2.03 TFLOPS` (`1.06 ms`) | `2.03 TFLOPS` (`1.06 ms`) | **`3.72 TFLOPS`** (`0.58 ms`) | **`1.83×`** / **`1.83×`** |
| **`2048³`** | `NN` | `2.26 TFLOPS` (`7.60 ms`) | `2.90 TFLOPS` (`5.93 ms`) | **`4.12 TFLOPS`** (`4.17 ms`) | **`1.82×`** / **`1.42×`** |
| **`2048³`** | `NT` (`nn.Linear`) | `2.10 TFLOPS` (`8.17 ms`) | `2.09 TFLOPS` (`8.24 ms`) | **`3.92 TFLOPS`** (`4.39 ms`) | **`1.86×`** / **`1.88×`** |
| **`2048³`** | `TN` | `0.13 TFLOPS` (`137.29 ms`) | `0.13 TFLOPS` (`137.22 ms`) | **`4.03 TFLOPS`** (`4.27 ms`) | **`32.2×`** / **`32.1×`** |
| **`2048³`** | `TT` | `2.17 TFLOPS` (`7.91 ms`) | `2.17 TFLOPS` (`7.92 ms`) | **`3.94 TFLOPS`** (`4.37 ms`) | **`1.81×`** / **`1.81×`** |
| **`4096³`** | `NN` | `2.25 TFLOPS` (`61.12 ms`) | `2.84 TFLOPS` (`48.47 ms`) | **`4.05 TFLOPS`** (`33.96 ms`) | **`1.80×`** / **`1.43×`** |
| **`4096³`** | `NT` (`nn.Linear`) | `1.79 TFLOPS` (`76.57 ms`) | `1.78 TFLOPS` (`77.03 ms`) | **`4.03 TFLOPS`** (`34.07 ms`) | **`2.25×`** / **`2.26×`** |
| **`4096³`** | `TN` | `0.05 TFLOPS` (`2745.44 ms`) | `0.05 TFLOPS` (`2617.39 ms`) | **`4.12 TFLOPS`** (`33.36 ms`) | **`82.3×`** / **`78.5×`** |
| **`4096³`** | `TT` | `1.39 TFLOPS` (`98.55 ms`) | `1.40 TFLOPS` (`97.97 ms`) | **`4.02 TFLOPS`** (`34.23 ms`) | **`2.88×`** / **`2.86×`** |
| **`bmm(12,1024,64)@(12,64,1024)`** | `NT` (SDPA) | `1.67 TFLOPS` (`0.96 ms`) | `1.67 TFLOPS` (`0.96 ms`) | **`3.42 TFLOPS`** (`0.47 ms`) | **`2.04×`** / **`2.04×`** |
| **`nn.Linear(2048→2048, bs=2048)`** | `NT` + bias | `2.11 TFLOPS` (`8.13 ms`) | `2.12 TFLOPS` (`8.12 ms`) | **`4.00 TFLOPS`** (`4.29 ms`) | **`1.90×`** / **`1.89×`** |

## Verification Summary

- **Correctness (FP32 & FP16)**: Verified across all 4 transposes (`NN`, `NT`, `TN`, `TT`) × 17 shapes (`1×1×1` through `2048³`, odd/rectangular/aligned), unaligned sub-tensor views, `k = 0` and `alpha = 0` edge cases, `torch.addmm` / `addmm_`, batched `torch.bmm` (`NN` & `NT` across 7 shapes including SDPA `(12, 512/1024, 64)`), `nn.Linear` forward + backward autograd, direct C API tests for `rocblas_hgemm` / `rocblas_hgemm_strided_batched` / `rocblas_gemm_ex` / `rocblas_gemm_strided_batched_ex` (both `f32_r` and `f16_r` compute types, host & device pointer modes, `C != D`), `GFX803_SHIM_DISABLE_HGEMM=1` escape hatch, and INT8 `torch._int_mm` + FP64 passthrough.
- **FP16 Numerical Accuracy**: Identical `max_err` to stock rocBLAS Tensile FP16 vs CPU FP32 reference (`0.000031` at `2048³`, `0.000059–0.000061` at `1024³`, `0.000085–0.000112` at `256³`).
- **Kernel Health**: **0 AMDGPU VM faults / page faults / GPU resets** in `journalctl -k`.
