# Polaris (`gfx803`) ISA & VGPR Spill Audit — `native_trainer_v3`

Compiled with `/opt/rocm-6.4.4/bin/hipcc --offload-arch=gfx803 -O3 -std=c++17 -Rpass-analysis=kernel-resource-usage`, unbundled via `clang-offload-bundler`, and disassembled with `llvm-objdump -d --mcpu=gfx803 -C`.

## Root Cause Findings

1. **Consumer Polaris `v_fma_f32` (1/4-rate) & `HW_REG_MODE` pipeline stalls**:
   - Regular multiply-adds (`a * b + c`) already lowered to full-rate `v_mac_f32` / `v_mad_f32`, **but** default IEEE correctly-rounded FP32 divide and `sqrtf` lowered every `/` and `sqrtf` into `s_setreg_imm32_b32 hwreg(HW_REG_MODE, ...)` + **5× quarter-rate `v_fma_f32`** (262 total `v_fma_f32`, 68 `HW_REG_MODE` stalls across the 20 kernels — including inside the hottest `rasterize_bwd_kernel` inner loop `ra = 1.0f / (1.0f - alpha)`).
   - Adding `-ffp-contract=off -fno-hip-fp32-correctly-rounded-divide-sqrt` in [`Makefile`](Makefile) converts all normal-range divisions/sqrts to single-instruction `v_rcp_f32` / `v_sqrt_f32`, eliminating **99.2%** of `v_fma_f32` (`262 → 2`, leaving only 2 inside `__ocml_pow_f32` in the 1-thread-per-view `affine_exposure_adam_kernel`) and **100%** of `HW_REG_MODE` stalls (`68 → 0`), while reducing total device instructions by **666 (`-8.5%`)**.
   - All denominators and `sqrtf` inputs in [`gsplat_gfx803.cuh`](gsplat_gfx803.cuh) are strictly clamped/guarded well within normal FP32 range (`1 - alpha >= 0.001`, `det > 1e-6`, `vz > clip_near`, Adam `eps = 1e-15`, SSIM `C1 = 1e-4`, `C2 = 9e-4`); host double-precision COLMAP geometry in [`colmap_io.hpp`](colmap_io.hpp) is unaffected.

2. **VGPR spills & `__launch_bounds__(256)`**:
   - Every kernel in [`gsplat_gfx803.cuh`](gsplat_gfx803.cuh) is launched with exactly `256` threads/block (4 GCN4 Wave64 wavefronts).
   - Adding `__launch_bounds__(256)` (`GS_N_THREADS` / `GS_BLOCK_SIZE` / `LOSS_BX * LOSS_BY`) keeps **0 VGPR spills and 0 bytes/lane scratch** across all 20 kernels while unlocking **10 waves/SIMD** (GCN4 hardware max) on 10 kernels and **9 waves/SIMD** on `compute_sh_fwd_kernel`.
   - Forcing a higher `minBlocksPerCU` bound (`__launch_bounds__(256, 5)` on `rasterize_bwd_kernel`, `(256, 6)` on `project_gaussians_bwd_kernel`, `(256, 8)` on `compute_sh_bwd_fused_adam_kernel`) was tested and rejected because it induced VGPR/scratch spills (`12–64` bytes/lane).

## BEFORE vs AFTER ISA & Resource-Usage Table (All 20 Kernels)

| Kernel | `v_fma_f32` (B→A) | `v_mac`+`v_mad` (B→A) | `HW_MODE` (B→A) | VGPR (B→A) | SGPR (B→A) | VSpill (B→A) | Occ [w/SIMD] (B→A) | Insns (B→A) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `accum_grad_stats_kernel` | 10 → 0 | 2 → 2 | 0 → 0 | 19 → 17 | 18 → 18 | 0 → 0 | 8 → 10 | 107 → 77 |
| `accum_view_contrib_kernel` | 0 → 0 | 0 → 0 | 0 → 0 | 9 → 9 | 9 → 9 | 0 → 0 | 8 → 10 | 113 → 113 |
| `affine_exposure_adam_kernel` | 72 → 2 | 138 → 144 | 16 → 0 | 31 → 31 | 28 → 26 | 0 → 0 | 8 → 8 | 1105 → 903 |
| `affine_exposure_bwd_reduce_kernel` | 0 → 0 | 3 → 3 | 0 → 0 | 20 → 20 | 19 → 19 | 0 → 0 | 8 → 10 | 317 → 317 |
| `compute_sh_bwd_fused_adam_kernel` | 30 → 0 | 16 → 19 | 6 → 0 | 36 → 36 | 26 → 30 | 0 → 0 | 7 → 7 | 474 → 394 |
| `compute_sh_bwd_kernel` | 0 → 0 | 10 → 10 | 0 → 0 | 26 → 21 | 14 → 14 | 0 → 0 | 8 → 10 | 317 → 317 |
| `compute_sh_fwd_kernel` | 0 → 0 | 46 → 46 | 0 → 0 | 32 → 28 | 19 → 16 | 0 → 0 | 8 → 9 | 320 → 320 |
| `dense_adam_update_kernel` | 10 → 0 | 2 → 3 | 2 → 0 | 16 → 15 | 18 → 18 | 0 → 0 | 8 → 10 | 149 → 101 |
| `fused_loss_bwd_kernel` | 5 → 0 | 103 → 103 | 2 → 0 | 25 → 25 | 78 → 78 | 0 → 0 | 8 → 5\* | 508 → 522 |
| `fused_loss_fwd_kernel` | 35 → 0 | 172 → 176 | 14 → 0 | 22 → 23 | 86 → 87 | 0 → 0 | 8 → 4\* | 752 → 630 |
| `fused_loss_reduce_blocks_kernel` | 0 → 0 | 10 → 10 | 0 → 0 | 22 → 23 | 25 → 25 | 0 → 0 | 8 → 10 | 354 → 354 |
| `get_tile_bin_edges_kernel` | 0 → 0 | 0 → 0 | 0 → 0 | 8 → 8 | 10 → 10 | 0 → 0 | 8 → 10 | 114 → 114 |
| `map_gaussian_to_intersects_kernel` | 0 → 0 | 0 → 0 | 0 → 0 | 14 → 14 | 16 → 16 | 0 → 0 | 8 → 10 | 153 → 153 |
| `opacity_adam_binary_kernel` | 15 → 0 | 7 → 8 | 4 → 0 | 16 → 12 | 18 → 18 | 0 → 0 | 8 → 10 | 186 → 149 |
| `project_gaussians_bwd_kernel` | 15 → 0 | 204 → 204 | 6 → 0 | 46 → 48 | 42 → 42 | 0 → 0 | 5 → 5 | 605 → 572 |
| `project_gaussians_fwd_kernel` | 35 → 0 | 98 → 98 | 10 → 0 | 32 → 32 | 38 → 34 | 0 → 0 | 8 → 8 | 508 → 449 |
| `rasterize_bwd_kernel` | 5 → 0 | 16 → 16 | 2 → 0 | 53 → 52 | 50 → 50 | 0 → 0 | 4 → 4 | 777 → 788 |
| `rasterize_contrib_kernel` | 0 → 0 | 2 → 2 | 0 → 0 | 24 → 24 | 38 → 38 | 0 → 0 | 8 → 8 | 369 → 369 |
| `rasterize_fwd_kernel` | 0 → 0 | 8 → 8 | 0 → 0 | 27 → 27 | 60 → 60 | 0 → 0 | 8 → 6\* | 374 → 374 |
| `scales_adam_2dgs_kernel` | 30 → 0 | 7 → 10 | 6 → 0 | 21 → 17 | 18 → 18 | 0 → 0 | 8 → 10 | 274 → 194 |
| **TOTAL (20 kernels)** | **262 → 2** | **844 → 862** | **68 → 0** | — | — | **0 → 0** | — | **7876 → 7210** |

\*`fused_loss_fwd_kernel` (`13,728` B LDS), `fused_loss_bwd_kernel` (`13,104` B LDS), and `rasterize_fwd_kernel` (`9,472` B LDS) were always LDS-bounded at `4`, `5`, and `6` blocks/CU (`65,536 / LDS` on Polaris = `4/5/6` waves/SIMD for 256-thread blocks); BEFORE omitted `__launch_bounds__(256)`, so LLVM's estimator used a default 1024-thread workgroup cap and misreported `8`.
