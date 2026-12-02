# Native ROCm HIP 3DGS / 2DGS Trainer for `gfx803` (Polaris RX 570)

**Zero-PyTorch, Zero-CUDA** native ROCm HIP 3D Gaussian Splatting (3DGS) and 2DGS flat-surfel trainer compiled directly with `/opt/rocm-6.4.4/bin/hipcc -O3 --offload-arch=gfx803` for **AMD Radeon RX 570 8GB (Polaris 10 / `gfx803`, 32 CUs, Wavefront-64)**.

Designed to run full multi-view COLMAP training, finite-difference gradient self-tests, and transmittance-weighted visibility audits within a **`<760 MiB` VRAM budget** so it cleanly coexists on a single RX 570 alongside heavy KFD HIP services (`korean-asr-api`, ~5.58–6.47 GiB).

---

## Directory Layout

```text
3dgs-hip/
├── README.md                              # Architecture, gfx803 engineering notes, build instructions, verified benchmarks
├── prototypes/
│   ├── hip_3dgs_rasterizer.hip            # Minimal standalone EWA projection + 16x16 tiled forward rasterizer (PPM output)
│   └── hip_3dgs_trainer.hip               # Minimal standalone differentiable single-view forward + backward + GPU Adam proof
├── native_trainer_v3/
│   ├── gsplat_gfx803.cuh                  # All gfx803 HIP kernels: EWA proj/bwd, SH fwd/bwd/fused-Adam, tiled rast/bwd/contrib, fused L1+SSIM+PPISP-lite, 2DGS flat-surfel & binary-opacity Adam
│   ├── hip_3dgs_v3.hip                    # Full multi-view trainer (`--mode selftest | train | contrib`), AbsGS ADC, progressive 3-stage pyramid, PLY I/O, VRAM guard
│   ├── colmap_io.hpp                      # Binary COLMAP reader, OpenCV 3-level progressive pyramid, nanoflann k-NN scale init, Inria-compatible 3DGS PLY I/O
│   ├── ply_to_spz.cpp                     # Optional PLY -> SPZ v3 converter (Niantic SPZ C++ SDK, 6-bit SH1 / 5-bit SH-rest)
│   └── Makefile                           # Overridable (`?=`) hipcc build rules for `hip_3dgs_v3`
├── postprocess/
│   └── hull_prune.py                      # 3D photogrammetry surface-hull KD-tree + unoccluded visibility floater surgery + tangent-plane subdivision
└── benchmarks/
    ├── metrics_v1_b3.json                 # v1 baseline (539x960, 12,000 iters, 290,405 splats)
    ├── metrics_v2_absgs.json              # v2 AbsGS native full-res (1061x1891 cooldown, 416,524 splats + Spirula 18-view eval)
    └── metrics_v3_2dgs_hull.json          # v3 2DGS+Hull final anneal (1061x1891, 237,444 splats + Spirula 18-view eval)
```

> Compiled binaries (`hip_3dgs_v3`, `ply_to_spz`, etc.), vendor header trees (`rocm_headers/`), point clouds (`.ply`/`.spz`/`.sog`), and rendered images are intentionally excluded from git.

---

## Key `gfx803` Engineering Highlights

1. **Wavefront-64 Reductions & 16×16 Tiled LDS Rasterization** ([`gsplat_gfx803.cuh`](native_trainer_v3/gsplat_gfx803.cuh))
   - Rasterization tiles use `16×16 = 256` threads (`GS_BLOCK_SIZE = 256`, exactly **4 GCN wavefronts of 64 lanes**, `GS_WAVE_SIZE = 64`) with cooperative 256-splat LDS batching (`id_batch`, `xy_op_batch`, `conic_batch`, `color_batch`).
   - `wave_reduce_sum` uses 6-stage `__shfl_down(val, 32..1, 64)` and `wave_reduce_max` uses `__shfl_xor(val, 32..1, 64)` (skipping trailing tile splats past `wave_bin_final`).
   - Both `rasterize_bwd_kernel` and `rasterize_contrib_kernel` reduce per-pixel gradients (`v_colors`, `v_conic`, `v_xy`, `v_xy_abs`, `v_opacity`) and visibility contributions across each 64-lane wavefront before issuing a single `lane_id == 0` `atomicAdd` (**64× fewer global atomics** on Polaris).

2. **ECCV 2024 AbsGS, PPISP-lite, & Fused SH-Rest Backward + GPU Adam** ([`gsplat_gfx803.cuh`](native_trainer_v3/gsplat_gfx803.cuh), [`hip_3dgs_v3.hip`](native_trainer_v3/hip_3dgs_v3.hip))
   - **AbsGS**: `rasterize_bwd_kernel` accumulates per-pixel absolute screen-space mean gradients `(|dL/du|, |dL/dv|)` into `v_xy_abs` alongside signed `v_xy`, avoiding opposite-sign gradient cancellation on sharp edges and text. `accum_grad_stats_kernel` applies independent NDC normalization `(0.5 * W, 0.5 * H)` so thresholds remain resolution-invariant across the 3-stage pyramid (`530×945 → 796×1418 → 1061×1891`). `densify_and_prune` drives both splitting and cloning from AbsGS gradients (65% split / 35% clone budget priority, antithetic symmetric `±dx` split with scale `/ 1.6`, and MCMC opacity conservation `1 - sqrt(1 - op)`).
   - **PPISP-lite Per-Camera Affine Exposure/WB**: Optional per-train-view `(gain_c, bias_c)` (`~26 KB` GPU memory total, enabled when `--ppisp-lambda >= 0`) fused directly into the zero-atomic 11-tap separable Gaussian D-SSIM + L1 kernels (`fused_loss_fwd_kernel`, `fused_loss_bwd_kernel`), updated 100% asynchronously on GPU (`affine_exposure_bwd_reduce_kernel`, `affine_exposure_adam_kernel`, clamped `gain ∈ [0.60, 1.50]`, `bias ∈ [-0.25, 0.25]`) with periodic zero-mean canonical `recenter_ppisp()` every 500 steps. Strictly disabled (`cam_idx = -1`) during held-out evaluation and PLY export.
   - **Visibility-Masked Backward & Fused SH-Rest Bwd+Adam**: `project_gaussians_bwd_kernel` and `compute_sh_bwd_fused_adam_kernel` skip culled splats (`radii[idx] <= 0`). `compute_sh_bwd_fused_adam_kernel` fuses degree 1–3 SH backward directly with GPU Adam updates into `d_sh_rest`/`m_rest`/`v_rest` — eliminating the ~95 MiB `g_rest` gradient buffer while preserving exact Inria 3DGS dense Adam semantics (`dense_adam_update_kernel`, `scales_adam_2dgs_kernel`, `opacity_adam_binary_kernel` inside `backward_and_selective_adam`, evolved from v2's per-splat SelectiveAdam).

3. **2DGS Flat-Surfel & Binary Opacity Regularization + Visibility Audit + 3D Hull Pruning** ([`gsplat_gfx803.cuh`](native_trainer_v3/gsplat_gfx803.cuh), [`hip_3dgs_v3.hip`](native_trainer_v3/hip_3dgs_v3.hip), [`hull_prune.py`](postprocess/hull_prune.py))
   - **`scales_adam_2dgs_kernel`**: Pulls each splat's smallest log-scale axis toward `log(target_smin)` (`--target-smin`, default `0.0015 m`) with strength `--lambda-flat`, and enforces a hard per-step upper clamp `--max-scale-abs` (`0.038 m`).
   - **`opacity_adam_binary_kernel`**: Applies binary opacity entropy regularization `R(op) = lambda_bin * op * (1 - op)` (`dR/dlogit = lambda_bin * (1 - 2*op) * op * (1 - op)`), driving opacities cleanly toward 0 or 1 (`op_median = 0.9667`, `op < 0.05 = 0.09%` in v3).
   - **Exact Visibility Audit (`--mode contrib`)**: Runs `rasterize_contrib_kernel` + `accum_view_contrib_kernel` across training views only (530×945 pass, strictly excluding held-out frames) to record exact transmittance-weighted contribution `(total_contrib, max_view_contrib, active_views)` per splat (`active_views` incremented when view contribution `>= 0.15`).
   - **3D Surface-Hull Floater Surgery & Tangent-Plane Subdivision (`postprocess/hull_prune.py`)**: Builds a KD-tree from 1.5M mesh surface samples + mesh vertices + COLMAP-verified points, fuses `--contrib-bin` visibility with multi-criteria floater filters (`d_hull`, foreground air `d_cam < 0.45 m`, `s_max_kill`, low-opacity fog blobs, high aspect ratio, low opacity, occluded/low-vis splats) while exempting strongly unoccluded distant walls (`far_exempt`), and subdivides surviving opaque wall splats `> 0.036 m` along their tangent plane (`subdivide_large_solid`) so `s_max <= 0.038 m` holds strictly without holes.

4. **Tight `<760 MiB` VRAM Budget for Multi-Tenant RX 570** ([`hip_3dgs_v3.hip`](native_trainer_v3/hip_3dgs_v3.hip))
   - `GpuBuf::ensure` uses ultra-tight **2% allocation slack** (`n + n / 50 + 512`).
   - `hipcub::DoubleBuffer` radix sort (`DeviceRadixSort::SortPairs`) sorts only `[0, 32 + ceil(log2(num_tiles)))` bits, reducing sort temp workspace to ~2 MiB instead of ~70 MiB.
   - `MAX_ISECT_CAP = 6,000,000` (~144 MiB peak tile-pair arrays) combined with a 3-attempt dynamic `max_radius` fallback (`cam.max_radius → 144 → 96`) prevents giant close-up splats from causing OOM.
   - Per-step `HIP_CHECK(hipStreamSynchronize(0))` prevents the KFD command queue from starving co-resident workloads (`korean-asr-api`).

---

## Build Dependencies & Usage

### Dependencies
- **ROCm 6.4.4 `hipcc`**: `/opt/rocm-6.4.4/bin/hipcc` (`--offload-arch=gfx803`)
- **ROCm 6.4.4 `hipcub` & `rocprim` headers**: `ROCM_LOCAL_INC` pointing to `hipcub/` and `rocprim/` (either `/opt/rocm-6.4.4/include` if installed via `hipcub-dev`/`rocprim-dev`, or extracted from ROCm 6.4.4 `.deb` packages)
- **Header-only C++ libraries (`OPENSPLAT_VENDOR`)**: `tinyglm`, `nanoflann`, and `nlohmann/json` (e.g., from `OpenSplat/vendor/`)
- **OpenCV C++**: `sudo apt install libopencv-dev` (`opencv_core`, `opencv_imgcodecs`, `opencv_imgproc`)
- **Optional (SPZ export)**: Niantic `spz` C++ SDK (`load-spz.h`, `load-spz.cc`, `splat-types.cc` + `miniz`/`zstd` or `zlib`) for [`ply_to_spz.cpp`](native_trainer_v3/ply_to_spz.cpp)
- **Optional (Postprocessing)**: Python 3 with `numpy`, `scipy`, `trimesh`, `plyfile` for [`postprocess/hull_prune.py`](postprocess/hull_prune.py)

### Build & Run

```bash
# 1. Build native trainer v3 (override paths as needed)
make -C 3dgs-hip/native_trainer_v3 \
  HIPCC=/opt/rocm-6.4.4/bin/hipcc \
  ARCH=gfx803 \
  OPENSPLAT_VENDOR=/path/to/OpenSplat/vendor \
  ROCM_LOCAL_INC=/path/to/rocm-6.4.4/include

# 2. Verify all analytical GPU gradients (means, scales, quats, opacity, SH0..3, PPISP-lite, AbsGS, fused SSIM)
./3dgs-hip/native_trainer_v3/hip_3dgs_v3 --mode selftest

# 3. Train progressive native full-res 3DGS / 2DGS from a COLMAP dataset
./3dgs-hip/native_trainer_v3/hip_3dgs_v3 --mode train \
  --data /path/to/colmap_dataset \
  --heldout-json /path/to/heldout_frames.json \
  --iters 22000 --max-splats 480000 --sh-degree 3 \
  --out-ply out_v2.ply --out-metrics train_metrics.json

# 4. Run transmittance-weighted visibility audit (train views only) & 3D hull floater surgery
./3dgs-hip/native_trainer_v3/hip_3dgs_v3 --mode contrib \
  --data /path/to/colmap_dataset \
  --heldout-json /path/to/heldout_frames.json \
  --init-ply out_v2.ply --out-ply v2_contrib.bin

python3 3dgs-hip/postprocess/hull_prune.py \
  --in-ply out_v2.ply --out-ply out_hull_pruned.ply \
  --contrib-bin v2_contrib.bin \
  --mesh /path/to/repaired_welded_colmap.ply \
  --sparse-dir /path/to/colmap_dataset/sparse/0 \
  --heldout-json /path/to/heldout_frames.json

# 5. Final 2DGS flat-surfel + binary-opacity cooldown anneal
./3dgs-hip/native_trainer_v3/hip_3dgs_v3 --mode train --cooldown-only \
  --data /path/to/colmap_dataset --heldout-json /path/to/heldout_frames.json \
  --init-ply out_hull_pruned.ply --iters 1000 \
  --lambda-flat 0.10 --target-smin 0.0015 --lambda-bin 0.05 --max-scale-abs 0.038 \
  --lr-scale 0.35 --prune-min-op 0.0 --export-min-op 0.04 \
  --out-ply out_v3.ply --out-metrics v3_metrics.json

# Optional: build standalone prototypes directly with hipcc
/opt/rocm-6.4.4/bin/hipcc -O3 --offload-arch=gfx803 3dgs-hip/prototypes/hip_3dgs_rasterizer.hip -o hip_3dgs_rasterizer
/opt/rocm-6.4.4/bin/hipcc -O3 --offload-arch=gfx803 3dgs-hip/prototypes/hip_3dgs_trainer.hip -o hip_3dgs_trainer
```

> `hull_prune.py` accepts `--mesh`, `--sparse-dir`, and `--heldout-json` via CLI flags (or defaults relative to `GS_WORK_ROOT`, defaulting to `.`).

---

## Verified Benchmarks (AMD RX 570 8GB `gfx803`, Full-Room COLMAP Dataset)

Dataset: 343 undistorted room frames (**325 train / 18 strictly unseen held-out**, interval=20), SH degree 3, measured on **AMD Radeon RX 570 (`gfx803`)** while coexisting with `korean-asr-api`. All numbers match [`benchmarks/metrics_v1_b3.json`](benchmarks/metrics_v1_b3.json), [`benchmarks/metrics_v2_absgs.json`](benchmarks/metrics_v2_absgs.json), and [`benchmarks/metrics_v3_2dgs_hull.json`](benchmarks/metrics_v3_2dgs_hull.json) verbatim.

### Quality, Geometry & Deliverable Size Comparison

| Metric | v1 Baseline (`metrics_v1_b3.json`) | v2 AbsGS Full-Res (`metrics_v2_absgs.json`) | v3 2DGS + Hull (`metrics_v3_2dgs_hull.json`) |
|---|---:|---:|---:|
| **Resolution** | `539 × 960` | `530×945 → 796×1418 → 1061×1891` | `1061 × 1891` (2DGS+Hull anneal) |
| **Logged Run Iters / Time** | `12,000` / `490.47 s` | `3,500` cooldown / `484.28 s` | `1,000` anneal / `106.26 s` |
| **Throughput (`ms/iter` / `it/s`)** | `40.87 ms` / `24.47 it/s` | `138.36 ms` / `7.23 it/s` | `106.26 ms` / `9.41 it/s` |
| **Exported Splats (`N`)** | `290,405` | `416,524` | **`237,444`**† (`-43.0%` vs v2) |
| **Radius Guard Triggers** | — | `130` | **`0`** |
| **Native 18-View Raw PSNR / SSIM** | `26.04 dB` / `0.9014` | **`27.31 dB`** / **`0.9303`** | `26.23 dB` / `0.9231` |
| **Spirula 18-Unseen Raw PSNR / SSIM** | `25.673 dB` / `0.9005`\* | **`26.776 dB`** / **`0.9208`** | `26.701 dB` / `0.9162` |
| **Spirula 18-Unseen CC-PSNR** | `26.441 dB`\* | **`27.393 dB`** | `27.235 dB` |
| **Spirula 18-Unseen ALCC-PSNR / SSIM** | `28.183 dB` / `0.9138`\* | `28.910 dB` / **`0.9287`** | **`29.181 dB`** (`+0.271`) / `0.9275` |
| **Spirula 18-Unseen L1** | — | `0.0300` | **`0.0285`** |
| **Dead Haze (`opacity < 0.05`)** | — | `10.91%` | **`0.09%`** (`op_median = 0.9667`) |
| **Max Splat Scale (`smax_p99` / `smax_max`)** | — | `0.093 m` / `0.4111 m` | **`0.038 m`** / **`0.038 m`** |
| **Surfel Thickness (`smin_median` / `p90`)** | — | — | **`1.48 mm`** / **`1.86 mm`** |
| **Needle Ratio (`>12×`)** | — | — | **`0.05%`** |
| **SPZ / SOG Deliverable Size** | — | `10.214 MiB` / `5.089 MiB` | **`6.028 MiB`** / **`3.016 MiB`** |

\*v1 Spirula zero-LR 18-view figures are exact back-calculations from `deltas_vs_hip_v1_b3` recorded in [`benchmarks/metrics_v2_absgs.json`](benchmarks/metrics_v2_absgs.json) (`v2 - delta`).
†v3 `n_splats = 237,444` is the exported PLY splat count after `--export-min-op 0.04` opacity filtering, versus `final_splats = 237,499` pre-filter at the end of training (both recorded in [`benchmarks/metrics_v3_2dgs_hull.json`](benchmarks/metrics_v3_2dgs_hull.json)).

### Per-Stage GPU Timing Breakdown (`ms/iter`)

| Stage | v1 Baseline (`539×960`, 290K) | v2 AbsGS (`1061×1891`, 417K) | v3 2DGS+Hull (`1061×1891`, 237K) |
|---|---:|---:|---:|
| **Projection + SH (`proj`)** | `0.26 ms` | `0.45 ms` | `0.28 ms` |
| **Radix Sort + Tile Bin (`sort_bin`)** | `4.26 ms` | `8.16 ms` | `34.01 ms` |
| **Tiled Forward Raster (`rast_fwd`)** | `3.94 ms` | `11.16 ms` | `8.73 ms` |
| **Loss + SSIM / PPISP (`loss_*`)** | `3.83 ms` | `6.69 ms` | `8.55 ms` |
| **Backward (+ Fused Adam)** | `22.22 ms` (+ `3.26 ms` Adam) | `114.45 ms` (`bwd_sel_adam`) | `71.32 ms` (`bwd_sel_adam`) |
| **Total Wall `ms/iter`** | **`40.87 ms`** | **`138.36 ms`** | **`106.26 ms`** |

> [!NOTE]
> **Why per-stage sums exceed `Total Wall ms/iter`**: In [`hip_3dgs_v3.hip`](native_trainer_v3/hip_3dgs_v3.hip), per-stage GPU breakdown is profiled only every 250 steps (`do_prof = (step % 250 == 0)` — 4 sampled views in the 1,000-step v3 anneal, 14 views in the 3,500-step v2 cooldown) with explicit `hipDeviceSynchronize()` barriers between stages. That sparse, synchronized sample sums to `122.89 ms` for v3 (`0.28 + 34.01 + 8.73 + 8.55 + 71.32`) and `140.91 ms` for v2 (`0.45 + 8.16 + 11.16 + 6.69 + 114.45`), whereas **`Total Wall ms/iter`** (`106.26 ms` for v3, `138.36 ms` for v2) is the true wall-clock average across all `1,000` / `3,500` iterations (`train_sec / iters`).

---

## Known RX 570 Coexistence Caveat (Vulkan 3DGS vs KFD HIP)

On AMD Radeon RX 570 (`gfx803`, 8 GiB VRAM), running **Vulkan-based 3DGS trainers** (`spirula`, `brush_app` via Burn/wgpu) concurrently with a heavy **ROCm KFD HIP workload** (such as `korean-asr-api` holding ~5.58–6.47 GiB VRAM) can trigger `amdgpu ring gfx` timeouts and **BACO GPU resets** (`VRAM is lost due to GPU reset`), tearing down co-resident GPU processes.

In contrast, this native ROCm HIP trainer (`hip_3dgs_v3`) stays exclusively on the KFD compute path, keeps its working set under **`<760 MiB`** via 2%-slack `GpuBuf` allocations, `hipCUB` DoubleBuffer sorting, fused SH-rest backward+Adam, and dynamic `max_radius` capping, and synchronizes per step (`hipStreamSynchronize(0)`) — allowing sustained multi-thousand-iteration training to coexist cleanly alongside `korean-asr-api` without GPU resets.
