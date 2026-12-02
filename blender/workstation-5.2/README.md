# Blender 5.2.2 LTS `gfx803` (Workstation / Ubuntu 26.04.1)

Configuration for rendering Cycles HIP and EEVEE on AMD Polaris GPUs (`gfx803`: RX 470/480/570/580/590 8GB) on bare-metal Linux or Proxmox VFIO with **Blender 5.2.2 LTS** — **with no wrapper script and no `LD_LIBRARY_PATH`** (verified on Ubuntu 26.04.1 LTS / Linux kernel 7.0 with an RX 570 8GB, coexisting with system ROCm 7.1).

Unlike the earlier `llm-lab` VM setup (`../README.md`), this leverages the official Blender binary's `DT_RUNPATH: [$ORIGIN/lib]` together with a `$ORIGIN/lib/libamdhip64.so` shim, a precompiled COV4 kernel (`kernel_gfx803.fatbin.zst`), and OIDN HIP plugin isolation so it works automatically from every entry point (`blender`, BlenderMCP, desktop launchers, and subprocesses).

## Files

| File | Description |
|---|---|
| `hip_gfx803_shim.c` | Source for the `$ORIGIN/lib/libamdhip64.so` shim. Pins bindings to `/opt/rocm-6.4.4`, reports `major 8 → 10` for `gfx803` only, forwards `blockSizeLimit` to `hipModuleOccupancyMaxPotentialBlockSize`, and recomputes `*gridSize` consistently |
| `rebuild_gfx803.sh` | Builds the shim and `kernel_gfx803.fatbin.zst` (`-mcode-object-version=4 -O3`, 256 threads / 84 VGPR), runs ELF regression gate checks, isolates the OIDN ROCm 7.1 plugin, and installs atomically (`mv -f`) |
| `build_info.txt` | Verified Blender 5.2.2 LTS (`d13f752e3b9c`) / ROCm 6.4.4 build metadata and SHA256 checksums |
| `regression_verify.py` | Regression verification script covering 32-bit Linear OpenEXR `np.isfinite()`, OIDN-first initialization, `TexCoord`, volumes, AO, Bevel, SSS, MNEE, Displacement, Hair Motion, and Bake |
| `bench_suite.py` | Cycles HIP vs CPU and EEVEE OpenGL vs Vulkan benchmark script |
| `scenes/optical_caustics.py` | Reproducible Blender 5.2 showcase scene: MNEE refractive caustics, physical thin-film AR lens, dichroic filter, F82 titanium, and Multiple Scattering sky (`1600×900`, 176 spp) |
| `scenes/null_volume_portal.py` | Reproducible Blender 5.2 showcase scene: unbiased null-scattering heterogeneous volume, Ray Portal BSDF, thin-film crystal sphere, and Multiple Scattering sky (`1600×900`, 160 spp) |

> Binary artifacts (`libamdhip64.so`, `kernel_gfx803.fatbin.zst`) are excluded from the repository. They can be reproduced in under 3 minutes using `rebuild_gfx803.sh`.

## Key Fixes

1. **LLVM 19 COV5 `gfx803` Page-0 Fault Root-Caused and Fixed**
   - When building `gfx803` kernels with ROCm 6.4.4 (LLVM 19)'s default Code Object v5 (`amdhsa.version 1.2`), GCN3 lacks the GFX9+ `src_private_base` register, causing `ccl_device_noinline` functions (`svm_node_tex_coord`, `volume_estimate_extrema`, `svm_node_closure_bsdf`, etc.) to drop the `implicitarg_ptr` base and emit a direct page-0 dereference:
     ```asm
     s_mov_b64 s[4:5], 0xc0
     s_load_dword s6, s[4:5], 0x0   ; GPU VM fault at page 0
     ```
   - Compiling with **`-mcode-object-version=4`** (`amdhsa.version 1.1`, ELF ABI v2) properly loads the private aperture from the HSA `queue_ptr` SGPR (`0x44`), reducing `0xc0`/`0xc8` faults to **0**. No modifications to upstream Blender sources (`ao.h`, `bevel.h`, `raycast.h`, etc.) are needed.
2. **Preventing System ROCm 7.1 Contamination When OIDN Initializes First**
   - Ubuntu 26.04 ships `libamdhip64.so.7` / `libhsa-runtime64.so.1.18.0` (ROCm 7.1, which fails on `gfx803` with doorbell errors), and Blender's bundled `libOpenImageDenoise_device_hip.so.2.5.0` lists `libamdhip64.so.7` in `DT_NEEDED`.
   - If OIDN initializes before Cycles (e.g., EEVEE compositor denoising), system ROCm 7.1 HSA enters the process link-map first and causes Cycles HIP to silently fall back to CPU.
   - Isolating `libOpenImageDenoise_device_hip.so*` (which does not support `gfx803` anyway) into `lib-gfx803/disabled/` completely blocks ROCm 7.1 from loading regardless of initialization order.
3. **Polaris (wave64, 4 SIMD/CU) Kernel Tuning**
   - Temporarily overrides only `config.h` to compile with `GPU_KERNEL_BLOCK_NUM_THREADS=256` and `GPU_KERNEL_MAX_REGISTERS=84` (3 waves/SIMD).
   - Results in `3` VGPR spills in `shade_surface`, `56` VGPR spills in `shade_volume`, and a compressed kernel size of `961 KiB`.
   - Keeps `block_sizes.h` untouched at its upstream value (`1024`).

## Installation / Rebuild

Run once after installing or patch-updating Blender 5.2.x:

```bash
bash blender/workstation-5.2/rebuild_gfx803.sh "$HOME/.local/opt/blender-5.2"
```

In Blender user preferences (`userpref.blend`), **HIP (RX 570 only, CPU unchecked)** is recommended for Cycles and **OpenGL (`radeonsi` ACO)** for EEVEE. To force HIP in headless CLI mode:

```bash
blender -b scene.blend -E CYCLES -o /path/to/out_#### -f 1 -- --cycles-device HIP
```

## Reproducible Showcase Renders

Reproduce the two Blender 5.2 Cycles HIP showcase scenes rendered on the RX 570 (`gfx803`) in the repository root README (`assets/hero.png` and `assets/blender52-features.png`):

```bash
# Scene 1: Optical Caustics & Thin-Film AR Lens (1600x900, 176 spp, ~52.5s on RX 570)
blender --background --python blender/workstation-5.2/scenes/optical_caustics.py -- --out optical_caustics.png

# Scene 2: Unbiased Null-Scattering Volume & Ray Portal BSDF (1600x900, 160 spp, ~115.6s on RX 570)
blender --background --python blender/workstation-5.2/scenes/null_volume_portal.py -- --out null_volume_portal.png

# Fast 800x450 48 spp preview (also configurable via OUT_PNG and RENDER_MODE=preview|final)
OUT_PNG=/tmp/caustics_preview.png RENDER_MODE=preview \
  blender --background --python blender/workstation-5.2/scenes/optical_caustics.py
```

## Regression Verification & Benchmarks

```bash
# Full regression suite (OIDN-first init, TexCoord, heterogeneous volume unbiased/biased, AO/Bevel/SSS, MNEE/Disp/Hair/Motion, Bake)
blender --background --python blender/workstation-5.2/regression_verify.py

# Benchmark example (960x540 128spp PBR + TexCoord + Glass + SSS)
blender --background --python blender/workstation-5.2/bench_suite.py -- pbr HIP /tmp/pbr_hip.png 128 960 540 false
```

Test environment: Ubuntu 26.04.1 LTS (kernel `7.0.0-44-generic`), Blender 5.2.2 LTS, ROCm 6.4.4, AMD Ryzen Threadripper PRO 3945WX (12c/24t), AMD Radeon RX 570 8GB (`gfx803`).

> [!NOTE]
> **Contended CPU baseline**: The 24-thread CPU numbers below were captured while 3 concurrent background batch renders were running on the host, so the reported speedup ratios (`2.53×`, `2.26×`, `1.58×`) reflect real contended workstation load rather than an idle 24T CPU baseline.

| Scenario | CPU (24T, contended) | HIP `gfx803` (COV4 256/84) | Speedup | MAE vs CPU |
|---|---:|---:|---:|---:|
| PBR + `TexCoord` + Glass + SSS (960×540, 128 spp) | 33.01s | **13.03s** | **2.53×** | 0.002 / 255 |
| PBR + `TexCoord` + Glass + SSS Full HD (1920×1080, 64 spp + OIDN) | 81.31s | **36.05s** | **2.26×** | 0.003 / 255 |
| Complex scene: PBR + heterogeneous volume + AO + Bevel (960×540, 64 spp + OIDN) | 34.68s | **21.98s** | **1.58×** | 0.405 / 255 |
| EEVEE 960×540 (64 TAA) | OpenGL `radeonsi`: **1.96s** | Vulkan `radv`: 2.51s | OpenGL 1.28× | — |
