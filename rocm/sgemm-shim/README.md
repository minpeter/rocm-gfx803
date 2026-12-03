# Standalone Clean-Room `libgfx803_sgemm_shim.so` (MIT)

A clean-room, auditable, zero-external-dependency HIP `LD_PRELOAD` FP32 SGEMM shim for AMD Polaris (`gfx803`: RX 470 / 480 / 570 / 580 / 590), eliminating the opaque prebuilt SGEMM shim binary inherited from upstream images while pushing FP32 SGEMM to **~3.6–3.94 TFLOPS (~77% of RX 570 theoretical peak)**.

## Why It Exists

ROCm 10.x `rocBLAS` / Tensile removed `gfx803` FP32 SGEMM assembly kernels. Preloading this shared library intercepts FP32 calls to:
- `rocblas_sgemm`
- `rocblas_sgemm_strided_batched`
- `rocblas_gemm_ex` (only when `a/b/c/d/compute == rocblas_datatype_f32_r`)
- `rocblas_gemm_strided_batched_ex` (only when `a/b/c/d/compute == rocblas_datatype_f32_r`)

and dispatches custom Polaris-tuned GCN4 HIP kernels compiled directly with `--offload-arch=gfx803`. All non-FP32 GEMMs (FP16, INT8, BF16, FP64) forward untouched via `dlsym(RTLD_NEXT, ...)` to real `librocblas.so`.

## Polaris (`gfx803`) Microarchitecture Optimizations

1. **Full-rate `v_mac_f32` instead of quarter-rate `v_fma_f32`**: Consumer Polaris GPUs execute IEEE `v_fma_f32` (forced by `fmaf()`) at 1/4 rate (~1.27 TFLOPS ceiling on RX 570), whereas `acc += a * b` compiles to 32-bit `v_mac_f32_e32` at full FP32 rate (~5.12 TFLOPS peak @ 1250 MHz). Audited ISA confirms **0 `v_fma_f32`** and **768 `v_mac_f32`** instructions across all 12 kernel instantiations.
2. **3-tier zero-spill kernel dispatch** (verified via `-Rpass-analysis=kernel-resource-usage`, **0 VGPR spills, 0 SGPR spills, 0 bytes/lane scratch**):
   - **Tier 1 — Large Aligned (`128×128×16`, 8×8/thread, 256 threads)**: Double-buffered exact `32,768 B` LDS (`1 __syncthreads()` per K-tile), register prefetching overlapped with 1,024 FMAs/tile, `108–109` VGPRs, `2 waves/SIMD` (`8 waves/CU`), 2×2 Wave64 tiling for bank-conflict-free `ds_read_b128`, 4×4 sub-tiled FMA ordering, and `SWIZZLE_M = 8` L2 workgroup swizzling. Dispatched when `m % 128 == 0`, `n % 128 == 0`, `k >= 16 && k % 16 == 0`, 16-byte aligned pointers/strides, and at least 64 blocks.
   - **Tier 2 — Small/Medium Aligned (`64×64×16`, 4×4/thread, 256 threads)**: Double-buffered exact `16,384 B` LDS, `44` VGPRs, `4 waves/SIMD` (`16 waves/CU`), saturating all 32 CUs on `256..768` and small batched shapes.
   - **Tier 3 — Generic Boundary-Guarded (`64×64×16`, 4×4/thread, 256 threads)**: `46` VGPRs, `8,704 B` LDS (`5–7 waves/SIMD`), transpose-aware coalesced loads, bank-conflict-free `ds_read_b128`, and `v_mac_f32`. Safely handles arbitrary odd sizes (`1×1×1`, `13×17×19`, `1000³`, `k = 0`), non-16B-aligned slices, and odd leading dimensions.
3. **Transpose-aware coalescing across all 4 layouts (`NN`, `NT`, `TN`, `TT`)**: Global `float4` loads (`flat_load_dwordx4`) always map consecutive lanes along each matrix's contiguous dimension (`M` for `!TransA`, `K` for `TransA`/`!TransB`, `N` for `TransB`).

## Build

```bash
# Inside ROCm 10.1 container or via ./rocm/rocm-run
make -C rocm/sgemm-shim
# Output: rocm/sgemm-shim/libgfx803_sgemm_shim.so (~97 KB)
```

## Live Measured Performance (Radeon RX 570 8 GiB, 32 CUs @ 1250 MHz, 5.12 TFLOPS Peak)

Measured via PyTorch `torch.mm` (`cuda.Event` timing, warmed clocks, random normal FP32 inputs):

| Shape | PyTorch Layout | Stock Upstream Shim | Previous Clean-Room Shim | **Optimized Clean-Room Shim** | Speedup vs Stock |
|---|---|---:|---:|---:|---:|
| **`1024³`** | `NN` | `0.54 TFLOPS` (`3.96 ms`) | `0.82 TFLOPS` (`2.61 ms`) | **`3.62 TFLOPS`** (`0.59 ms`) | **`6.7×`** |
| **`1024³`** | `NT` (`nn.Linear`) | `0.80 TFLOPS` (`2.68 ms`) | `0.54 TFLOPS` (`3.96 ms`) | **`2.47 TFLOPS`** (`0.87 ms`) | **`3.1×`** |
| **`1024³`** | `TN` | `0.65 TFLOPS` (`3.32 ms`) | `0.99 TFLOPS` (`2.18 ms`) | **`3.74 TFLOPS`** (`0.57 ms`) | **`5.8×`** |
| **`1024³`** | `TT` | `0.90 TFLOPS` (`2.39 ms`) | `0.81 TFLOPS` (`2.64 ms`) | **`3.48 TFLOPS`** (`0.62 ms`) | **`3.9×`** |
| **`2048³`** | `NN` | `0.51 TFLOPS` (`33.83 ms`) | `1.00 TFLOPS` (`17.25 ms`) | **`3.77 TFLOPS`** (`4.55 ms`) | **`7.4×`** |
| **`2048³`** | `NT` (`nn.Linear`) | `0.84 TFLOPS` (`20.40 ms`) | `0.78 TFLOPS` (`22.06 ms`) | **`3.19 TFLOPS`** (`5.39 ms`) | **`3.8×`** |
| **`2048³`** | `TN` | `0.60 TFLOPS` (`28.83 ms`) | `1.05 TFLOPS` (`16.30 ms`) | **`3.85 TFLOPS`** (`4.47 ms`) | **`6.5×`** |
| **`2048³`** | `TT` | `0.92 TFLOPS` (`18.67 ms`) | `0.94 TFLOPS` (`18.36 ms`) | **`3.67 TFLOPS`** (`4.68 ms`) | **`4.0×`** |
| **`4096³`** | `NN` | `0.23 TFLOPS` (`608.14 ms`) | `1.04 TFLOPS` (`131.83 ms`) | **`3.84 TFLOPS`** (`35.78 ms`) | **`17.0×`** |
| **`4096³`** | `NT` (`nn.Linear`) | `0.83 TFLOPS` (`166.59 ms`) | `0.89 TFLOPS` (`154.32 ms`) | **`3.36 TFLOPS`** (`40.94 ms`) | **`4.1×`** |
| **`4096³`** | `TN` | `0.17 TFLOPS` (`818.05 ms`) | `1.07 TFLOPS` (`127.92 ms`) | **`3.94 TFLOPS`** (`34.91 ms`) | **`23.4×`** |
| **`4096³`** | `TT` | `0.92 TFLOPS` (`149.37 ms`) | `0.95 TFLOPS` (`144.22 ms`) | **`3.61 TFLOPS`** (`38.12 ms`) | **`3.9×`** |
| **`1000³`** (odd Tier 3) | `NN` / `NT` | `0.62` / `0.77 TFLOPS` | — | **`2.15`** / **`2.29 TFLOPS`** | **`3.5×` / `3.0×`** |
| **`512³`** (Tier 2) | `NN` / `NT` | `0.53` / `0.72 TFLOPS` | — | **`2.22`** / **`1.21 TFLOPS`** | **`4.2×` / `1.7×`** |

Verified across all 4 transpose combinations (`NN`, `NT`, `TN`, `TT`), 19 odd & aligned shapes (`1×1×1` through `1152×1280×192`, `k = 0`), unaligned sub-tensor views, `torch.addmm` and in-place `addmm_` (`alpha = 1.5, beta = 0.75`), batched `torch.bmm` (`(8, 73, 65)@(8, 65, 91)`, `(4, 256, 256)`, `(4, 512, 512)`), `nn.Linear(1024, 1024)` forward + backward autograd, and immediate FP16 HGEMM + INT8 `torch._int_mm` passthrough with **0 AMDGPU VM faults** in `journalctl -k`.
