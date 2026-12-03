# Standalone Clean-Room `libgfx803_sgemm_shim.so` (MIT)

A clean-room, auditable, zero-external-dependency HIP `LD_PRELOAD` FP32 SGEMM shim for AMD Polaris (`gfx803`: RX 470 / 480 / 570 / 580 / 590), eliminating the opaque prebuilt SGEMM shim binary inherited from upstream images while dramatically accelerating large FP32 SGEMM workloads.

## Why It Exists

ROCm 10.x `rocBLAS` / Tensile removed `gfx803` FP32 SGEMM assembly kernels. Preloading this shared library intercepts FP32 calls to:
- `rocblas_sgemm`
- `rocblas_sgemm_strided_batched`
- `rocblas_gemm_ex` (only when `a/b/c/d/compute == rocblas_datatype_f32_r`)
- `rocblas_gemm_strided_batched_ex` (only when `a/b/c/d/compute == rocblas_datatype_f32_r`)

and dispatches a custom register-tiled shared-memory HIP kernel compiled directly with `--offload-arch=gfx803` (4 Wave64s / 256 threads per block, bank-conflict-free LDS padding). All non-FP32 GEMMs (FP16, INT8, BF16, FP64) forward untouched via `dlsym(RTLD_NEXT, ...)` to real `librocblas.so`.

## Build

```bash
# Inside ROCm 10.1 container or via ./rocm/rocm-run
make -C rocm/sgemm-shim
# Output: rocm/sgemm-shim/libgfx803_sgemm_shim.so (~57 KB)
```

## Live Measured Speedup vs Stock Upstream Shim (Radeon RX 570 8 GiB)

| Shape | Stock Upstream `libgfx803_sgemm_shim.so` | `minpeter` Clean-Room Shim | Speedup |
|---|---:|---:|---:|
| **FP32 `2048³` SGEMM** | `0.57 TFLOPS` (`30.21 ms`) | **`1.00 TFLOPS`** (`17.20 ms`) | **`1.75×`** |
| **FP32 `4096³` SGEMM** | `0.23 TFLOPS` (`608.82 ms`) | **`1.04 TFLOPS`** (`131.87 ms`) | **`4.62×`** |

Verified across all 4 transpose combinations (`NN`, `NT`, `TN`, `TT`), non-aligned shapes (`1..256`), `torch.addmm` (`alpha`/`beta`), batched `torch.bmm`, and immediate FP16 HGEMM + INT8 `torch._int_mm` passthrough with **0 AMDGPU VM faults**.
