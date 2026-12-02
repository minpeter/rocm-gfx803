# Blender Cycles HIP on gfx803 (RX 570)

Run Blender Cycles via HIP on AMD Polaris (`gfx803`: RX 470/480/570/580/590). Official Blender only accepts RDNA (`gfx10`) and newer as HIP devices, and upstream ROCm dropped `gfx803` support. This module resolves each blocker along the path.

> [!IMPORTANT]
> **Two Active Blender Setups**
> - **Recommended for Blender 5.2+ (`workstation-5.2/`)**: [`workstation-5.2/README.md`](workstation-5.2/README.md) — zero-wrapper **Blender 5.2.2 LTS** (`$ORIGIN/lib/libamdhip64.so` shim, precompiled COV4 `256` threads / `84` VGPR kernel, OIDN ROCm 7.1 plugin isolation; works on bare-metal Linux or Proxmox VFIO, verified on Ubuntu 26.04.1 LTS / Linux 7.0).
> - **Adaptive Wrapper & Kernel-Tuning Toolkit (`scripts/blender-gfx803`, documented below)**: active adaptive compilation wrapper, per-kernel source tuning (`scripts/tune_kernels.py`), Blender 5.0 Open Data benchmark runner (`scripts/opendata-bench.sh`), and COV5 / ROCm 10.1 debugging notes (originally built and benchmarked on retired `llm-lab` / VM 130, Ubuntu 24.04). Shared ROCm setup, chroot, and OCI utilities live in [`../rocm/`](../rocm/README.md).

Target machine (for the wrapper benchmarks below): Proxmox VM `llm-lab` (VM 130, Ubuntu 24.04, kernel 6.8, retired) + PowerColor RX 570 8GB passthrough.

## Progress

| Step | Status | Details |
|---|---|---|
| 1. Make kernel KFD accept the GPU | Done | The VM's PCIe root port did not advertise AtomicOps, so KFD rejected the GPU with `PCI rejects atomics`. Cause: passing the GPU together with its HDMI audio function (multifunction). QEMU only enables the root port AtomicOps completer for single-function devices. Fixed with `hostpci0: 0000:41:00.0,pcie=1` (function `.0` only). Host root port already supports `Routing+ 32bit+ 64bit+`. |
| 2. ROCm runtime | Done | AMD ROCm 6.4.4 HIP runtime + `hipcc` (`../rocm/setup-rocm.sh`). `rocminfo` reports `gfx803 / AMD Radeon RX 570 Series`. `tests/smoke.hip` (kernel launch, device atomics, host-mapped memory writes) passes. |
| 3. Make Blender recognize the device | Done | Cycles `hipSupportsDevice()` only accepts compute capability `major >= 10`. `shim/hipshim.c` interposes in front of `libamdhip64` and reports `major = 10` while keeping the real ISA name (`gfx803`), so kernels still compile for `gfx803`. |
| 4. Cycles kernel compilation | Done | Linux Cycles invokes `hipcc` at runtime when no precompiled kernel exists. Compiling for `gfx803` takes ~`176s` and caches in `~/.cache/cycles/kernels`. |
| 5. Rendering | Done | Kernels compiled with `hipcc`'s default (Code Object v5) hit a null-address fault in `shade_surface`. Compiling with `-mcode-object-version=4` renders cleanly (enabled by default in the wrapper). Output matches CPU pixel-for-pixel. |

## Usage (`scripts/blender-gfx803` Wrapper)

```sh
bash ../rocm/setup-rocm.sh                       # ROCm 6.4.4 (one-time)
gcc -shared -fPIC -O2 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include shim/hipshim.c -o shim/libamdhip64.so \
  -Wl,-soname,libamdhip64_gfx803_shim.so -Wl,--no-as-needed -L/opt/rocm/lib -l:libamdhip64.so.6 \
  -Wl,-rpath,/opt/rocm/lib -ldl
scripts/blender-gfx803 -b --factory-startup --python tests/list_devices.py     # HIP 'AMD Radeon RX 570 Series'
scripts/blender-gfx803 -b --factory-startup --python tests/render_gpu.py -- --device HIP
scripts/opendata-bench.sh                                                     # Blender Open Data score (below)
```

Without `--no-as-needed`, the linker drops the dependency on the real `libamdhip64`, causing symbol resolution through the shim to fail.

## Performance (`room-wp26` Production Scenes, `756×1008`, 128 Samples, Denoise)

| Device | `9846` (Interior) | `0161` (Exterior) |
|---|---|---|
| RX 570 8GB (HIP) | 67.2s | 23.9s |
| `llm-lab` CPU 16 threads | 148.2s | 40.0s |
| Workstation VM CPU (3945WX 24 threads, earlier record) | ~226s | ~60s |
| RX 570 + CPU simultaneous (HIP+CPU) | 73.7s | 24.1s |

Light baking (lightmap atlas, `339` objects) and environment maps:

| Setting | Bake GPU | Bake CPU | Envmap GPU | Envmap CPU |
|---|---|---|---|---|
| 2048px, 64 samples (full pass) | 1,365s | 876s | | |
| 1024px, 32 samples | 352s | 186s | 23s | 44s |
| 512px, 4 samples | 248s | 125s | 23s | 43s |

The bottleneck was Blender's baking workflow rather than the GPU: `bpy.ops.object.bake` creates a brand-new Cycles session per selected object (scene sync, BVH build, device upload, kernel load). Cycles debug logs showed ~`0.75s` per object, of which only `0.03–0.08s` was actual sampling and the rest was setup overhead — which costs more on GPU (device upload). After temporarily joining objects in `room-wp26` to bake in a single pass:

| 2048px, 64 samples | GPU | CPU |
|---|---|---|
| Per-object bake (before) | 1,365s | 876s |
| Joined single-pass bake | 38s | 65s |

Output matches per-object baking (CPU vs. CPU mean diff `0.03/255`), and GPU vs. CPU differs by `0.81/255` (sampling noise).

GPU vs. CPU render difference: mean `0.15/255` (99th percentile `1/255`). The first run takes ~`3` extra minutes to compile kernels; subsequent runs reuse the cache.

## Blender Open Data Benchmark (`scripts/opendata-bench.sh`)

Uses the official launcher (`benchmark-launcher-cli 3.3.0`), official Blender `5.0.0` build, and official benchmark scenes (`monster`, `junkshop`, `classroom`) verbatim, adding only the wrapper environment (shim + `gfx803` kernel compilation settings via `blender-gfx803 --exec`). Scores are the sum of per-scene `samples/min`, matching the device "Median Score" scale on [opendata.blender.org](https://opendata.blender.org). Measured on Blender `5.0.0` (the newest build the launcher downloads); results were not submitted since the environment is modified.

```sh
scripts/opendata-bench.sh                      # wrapper defaults (tuned kernel + adaptive compile), 1 warmup + 2 measured runs/scene
CYCLES_GFX803_TUNED=0 CYCLES_HIP_ADAPTIVE_COMPILE=0 scripts/opendata-bench.sh   # full kernel matching official builds
```

2026-11-11, RX 570 8GB, ROCm 6.4.4 runtime + 10.1 `hipcc`, median of 2 runs each (`samples/min`):

| Configuration | `monster` | `junkshop` | `classroom` | **Score** |
|---|---|---|---|---|
| Full kernel (matches official builds) | 152.00 | 70.37 | 103.97 | **326.3** |
| 　+ `HSA_NO_SCRATCH_RECLAIM=0` | 151.12 | 69.68 | 101.80 | 322.6 |
| 　+ `CYCLES_CONCURRENT_STATES_FACTOR=0.5` | 149.64 | 68.54 | 102.12 | 320.3 |
| Adaptive compile, stock kernel source (`CYCLES_GFX803_TUNED=0`) | 170.61 | 82.05 | 123.21 | **375.9** |
| Adaptive compile + tuned kernel (wrapper default) | 188.26 | 77.40 | 129.80 | **395.5** |

- Existing Open Data RX 570 records (`329.21`, 22 submissions) are from Blender 2.9x OpenCL. The HIP full-kernel score (`326.3`) nearly matches it, while the wrapper defaults are ~`20%` faster. For reference, site medians are RX 6600 `966.5`, GTX 1080 Ti `859.4`, and RTX 3060 `2,286.5`.
- The tuned kernel is `6%` slower than stock on `junkshop` alone (`+5–10%` faster on the other scenes).
- VRAM: `junkshop` peaks at `4,889MB` Cycles memory + ~`0.5GB` local (scratch) memory, fitting comfortably inside 8GB. Even the full kernel only uses up to `10.8KB`/lane scratch (`shade_volume`) vs. `7.1–7.9KB` for adaptive builds, so VRAM is not a bottleneck. An early full-kernel `junkshop` run failed once with `HSA_STATUS_ERROR_OUT_OF_RESOURCES` (`88MB` free) but never reproduced under the same settings `[Hypothesis: another GPU job was occupying VRAM at the time]`.
- Official builds populate `CYCLES_HIP_BINARIES_ARCH` with RDNA1 (`gfx1010`) and newer only ("pre-Vega suffers render artifacts and crashes") and precompile full-feature kernels with `hipcc --genco -O3 -ffast-math`. No special memory flags are used; state array sizing is controlled solely via `CYCLES_CONCURRENT_STATES_FACTOR` (`0.5` only reduced speed by `1–2%` above).

### Adaptive Compilation Compatibility Fixes (`scripts/kernel_compat.py`)

Adaptive compilation enables only the features a scene uses. Because official builds always compile all features, compile errors hidden behind disabled-feature combinations remain in upstream Blender. The wrapper applies the fixes below to its copied kernel source (both tuned and stock), skipping patches whose target strings do not exist in a given version:

| Fix | Version | Symptom |
|---|---|---|
| `volume_event_enum` | 5.0 | Scenes without volumes: `unknown type name 'VolumeIntegrateEvent'` (moves the enum outside `#ifdef __VOLUME__`, matching 5.2). |
| `principled_subsurf_unused` | 5.0 | Scenes without SSS: `use of undeclared identifier 'data_subsurf'`. |
| `volume_state_albedo` | 5.0, 5.2 | Scenes with volumes but no denoising data: `no member named 'albedo' in 'VolumeIntegrateState'` (always keeps the member, matching full builds). |

Verification: compiled 65 feature masks (all off, all on, each single feature off, each single feature on, plus all 3 benchmark scenes) on both Blender 5.0 and 5.2; all passed.

Other wrapper details: Blender enables adaptive compilation whenever `CYCLES_HIP_ADAPTIVE_COMPILE` is present in the environment (even if set to `0`), so the wrapper only exports it when set to `1` — ensuring `CYCLES_HIP_ADAPTIVE_COMPILE=0` genuinely builds the full kernel. Kernel source copies are isolated per Blender installation (`~/.cache/cycles-gfx803-src/<tuned|stock>-<version>-<path-hash>`), so alternating between Blender versions does not trigger rebuilds.

## Debugging Notes (Step 5: COV5 Fault)

- Failure point: with `AMD_LOG_LEVEL=3 AMD_SERIALIZE_KERNEL=3`, `reset`, `init_from_camera`, `intersect_closest`, and `shade_background` succeed, then `shade_surface` fails with `Memory access fault ... on address (nil)`.
- Material-independent: emission-only, diffuse-only, and Principled BSDF all fail identically. `-O1` (Cycles' Vega workaround) fails the same way.
- Scratch size is not the cause: `shade_surface` uses a fixed `7,928B`/lane (no dynamic stack). `tests/scratch.hip` verified up to `16KB`/lane cleanly.
- Flat-pointer private memory access also works: `tests/flatpriv.hip` passes on both COV4 and COV5.
- Stage-by-stage early returns (`scripts/bisect_insert.py`, `-DGFX803_STAGE=N`): passes right after shader evaluation (`2`), faults right after `surface_shader_prepare_closures` (`21`). Stage `2` writes a result-dependent global atomic so the compiler cannot optimize away shader evaluation.
- Smoking gun: halted the GPU at the exact fault with `amdgpu vm_fault_stop=2` and dumped 66 waves via `umr` (`-g polaris10@0 -O halt_waves,bits -wa`). Mapping wave PCs and instruction bytes back to the code object (`scripts/map_pcs.py`) showed every wave inside the non-inlined `integrate_surface<1979>` — a non-kernel function accessing scratch at large offsets (`0x6aa00`, etc.) from `s33` (frame pointer).
- Resolution: compiling with Code Object v4 renders cleanly. (A later `workstation-5.2` disassembly audit pinpointed the exact offending instruction: LLVM 19 COV5 omits the `implicitarg_ptr` base inside `noinline` functions on `gfx803` — which lacks `src_private_base` — emitting `s_mov_b64 s[4:5], 0xc0; s_load_dword s6, s[4:5], 0x0` and directly dereferencing page 0. COV4 loads it properly from the HSA `queue_ptr` SGPR at offset `0x44`.)
- Caution: faulting under `vm_fault_stop=2` can cause KFD to reset the GPU and hang subsequent processes. Return to normal mode afterward with `sudo modprobe -r amdgpu && sudo modprobe amdgpu`.

## GPU Performance Tuning Log (`room-wp26` `9846`, `756×1008`, 128 Samples)

`rocprofv3` kernel time breakdown (adaptive compile): `shade_surface` `62%`, `intersect_closest` `21%`, `intersect_shadow` `9%`, `shade_light_nee` `3%`. During rendering the GPU holds max clocks (`1250/1750MHz`), `100%` utilization, and `PCIe 8GT/s` with zero throttling. Denoising (OIDN, CPU) takes `1.9s`.

| Attempt | Path Tracing Time | Outcome |
|---|---|---|
| Baseline (full-feature kernel) | 61.8s | |
| **Adaptive compile** (`CYCLES_HIP_ADAPTIVE_COMPILE=1`, wrapper default) | **43.8–44.5s** | **Adopted**. Matches CPU (mean diff `0.15/255`). |
| + Closure array 64→16 (`-D__MAX_CLOSURE__=16`) | 44.4s | No effect. |
| + Block 512, VGPR 128 | 47.6s | Slower. |
| + Block 256, VGPR 128 | 46.1s | Slower. |

- Block/register experiments: Cycles HIP uses `__launch_bounds__(1024, 1)`, capping every kernel at 64 VGPRs and causing `intersect_shadow` to spill 34 VGPRs. Overriding installed `config.h` values via `-D` (later superseded by per-kernel settings in `scripts/tune_kernels.py`) showed that losing occupancy by raising VGPRs hurt more than reducing spills helped.
- ROCm 6.4 bug discovered along the way: `hipModuleOccupancyMaxPotentialBlockSize` ignores kernel launch bounds and always returns `1024`, causing `Launch failed` in Cycles for kernels with block sizes under `1024`. The shim clamps the returned value to the kernel's maximum thread count.
- Runtime & compiler flags (64 samples on `9846`: `24.5–25.0s` baseline, measurement noise `±0.4s`). None helped and images were identical:
  - `HIP_FORCE_DEV_KERNARG=1`, `HSA_ENABLE_INTERRUPT=0`, `HSA_ENABLE_SDMA=0`: kernel launch/sync latency is not the bottleneck.
  - `CYCLES_CONCURRENT_STATES_FACTOR` `0.5`/`2`/`4`: `25.4`/`24.5`/`24.9s`.
  - Compiler flags: Cycles invokes `hipcc` without `-O`, which equals `-O3` (`24.8s`). `-O2` took `28.3s`, `-amdgpu-early-inline-all` took `26.5s`; `-munsafe-fp-atomics`, `-unroll-threshold=600`, and `-inline-threshold=100` stayed at `24.7–24.8s`.
- Clock sensitivity (`power_dpm_force_performance_level=manual`): memory `1750→1000MHz` (`-43%`) slowed `24.8→30.1s` (`+21%`); core `1250→1046MHz` (`-16%`) slowed to `26.5s` (`+7%`). The workload is split evenly between compute and memory bandwidth. A typical RX 570 overclock (memory `+10%`, core `+5%`) would yield an estimated ~`5%` gain, but was not pursued because `amdgpu.ppfeaturemask` has the OverDrive bit (`0x4000`) disabled (`0xfff7bfff`), requiring a kernel parameter change and reboot, and unstable overclocks can silently corrupt pixels.

### Kernel Source Tuning (`scripts/tune_kernels.py`, Wrapper Default)

The wrapper copies Blender's installed Cycles kernel sources into `~/.cache/cycles-gfx803-src`, patches them, and sets `CYCLES_KERNEL_PATH` to compile from that copy (rebuilt automatically whenever the scripts or Blender install change; set `CYCLES_GFX803_TUNED=0` for stock sources). The patched copy exposes per-kernel launch bounds (`-DGPU_KT_<kernel>=threads`, `-DGPU_KW_<kernel>=min_waves_per_simd`) and per-group function inlining (`-DGPU_INLINE_<group>`).

Root cause: kernel resource metadata (`llvm-readelf --notes`) shows `shade_surface` only spills 3 registers yet consumes `7.7KB`/lane of scratch (64 closures in `ShaderData`), while intersection kernels call non-inlined BVH traversal functions (`ccl_device_noinline`). Any function call spills all live registers to scratch around the call and pins the kernel's register ceiling to the callee, preventing launch-bound changes from improving occupancy.

Path tracing time (64 samples, `9846`, average of 3 interleaved runs per round; baseline re-measured per round due to `±1s` inter-round drift):

| Attempt | Time | Outcome |
|---|---|---|
| Intersection kernel block 512 (VGPR 128, 0 spills) | 22.41 → 23.62s | Slower |
| Intersection kernel block 256 (VGPR 256) | 22.41 → 22.69s | Slower |
| Inline BVH traversal (`bvh_traversal`) | 22.41 → 21.64s | Faster |
| + Intersection kernel 5/6/8 waves per SIMD (VGPR 48/40/32) | 23.66 / 28.00 / 54.26s | Much slower (spill explosion) |
| + Inline `integrate_surface` | 21.69 → 20.20s | Faster |
| **+ Inline `shader_setup_from_ray` (`geom_shader_data`)** | **21.69 → 19.85s (-8.5%)** | **Adopted** |
| + Inline image/mapping nodes, BSDF closure nodes | +1.0s | Slower |
| + Inline BSDF sampling, MIS evaluation | +0.6 / +1.5s | Slower |
| + Inline microfacet albedo, light tree PDF | -0.2 / +0.1s | Within noise |
| Scratch limits (`HSA_SCRATCH_SINGLE_LIMIT`, `HSA_NO_SCRATCH_THREAD_LIMITER`, etc.) | ±0.3s | No effect |

- Result: `9846`, `0161`, and `9319` renders match stock kernels pixel-for-pixel (max `1/255`), and lightmap baking matches (mean `0.006/255`). Total `9846` render dropped `25.9 → 24.4s`; lightmap baking (`2048px`, 64 samples) stayed at `27s`.
- Caveat: Cycles' `shader_setup_from_ray` carries a comment noting "HIP on Linux needs noinline due to a suspected compiler bug." Although all tested scenes matched identically, if another feature (motion blur, hair, etc.) produces artifacts, compare against `CYCLES_GFX803_TUNED=0`.
- The Code Object v5 fault in "Debugging Notes" above occurred inside non-inlined `integrate_surface`; in the tuned kernel, this function is inlined into the kernel.

### ROCm 10.1 (`Schaka/rocm-gfx803` Fork): Compiler Adopted (Wrapper Default)

[Schaka/rocm-gfx803](https://github.com/Schaka/rocm-gfx803) is a patched ROCm 10.x build reviving `gfx7`/`gfx8` support removed after ROCm 7 (focused on AI workloads). Its Docker image (Ubuntu 26.04, glibc 2.43) is unpacked without Docker and used via chroot:

```sh
python3 ../rocm/oci_pull.py schaka/rocm-migraphx-ort-torch-builder latest-gfx803 ~/rocm10/rootfs   # ~17GB download, 25GB unpacked
../rocm/rocm10-chroot rocminfo        # requires sudo: binds /proc /sys /dev $HOME /tmp and runs as the calling user
```

Test results (64 samples, path tracing time):

| Configuration | `9846` | `0161` | `9319` | Outcome |
|---|---|---|---|---|
| ROCm 10.1 runtime + 10.1 compiler (production scene) | Failed | | | Runtime disables `gfx803` image/texture support (`Image extension queries failed`); Cycles cannot create textures. |
| Texture-free scene: 6.4.4 runtime + 6.4.4 compiler | 13.94s | | | Baseline |
| Texture-free scene: 10.1 runtime + 10.1 compiler | 14.80s | | | Slower. Disabling the fork's gfx8 cache invalidation (`CLR_GFX8_TC_INVALIDATE`) gave `14.78s`, ruling that out. |
| Texture-free scene: 6.4.4 runtime + 10.1-compiled kernel | 13.35s | | | Isolating the compiler alone is faster. |
| **Production scene: 6.4.4 runtime + 10.1 compiler (adopted)** | **20.65 → 19.62s** | **21.45 → 20.44s** | **6.37 → 5.91s** | **-5–7%** |

- Setup: keeps the host ROCm 6.4.4 runtime and uses ROCm 10.1's `hipcc` (AMD clang 24 vs. clang 19 in 6.4.4) solely to compile kernels. The wrapper prepends `../rocm/rocm10-bin/hipcc` (which invokes `hipcc` inside the chroot) to `PATH`. Because it emits Code Object v4, the 6.4.4 runtime loads it directly. Setting `CYCLES_GFX803_HIPCC=rocm6` or omitting the rootfs falls back to 6.4.4 `hipcc`.
- Output diff: `9846` mean `0.056/255`. Pixels differing by `>4/255`: `26` on `9846`, `8` on `9319`, `256` on `0161` — all floating-point rounding along thin geometric edges (ceiling molding, door/window frames) with no structural or brightness differences.
- Cost: first compile after changing scene features rises from ~`62s` to `113s`, then hits cache.
- Methodology: 3 interleaved runs each of 6.4.4 and 10.1 within the same session (shown in the table for `9846` and `9319`).
- Why the runtime stays on 6.4.4 by default: stock 10.1 lacks textures and was slower even without textures, while 6.4.4's bugs (COV5 fault, block size query) are already worked around by the wrapper and shim.
- To run Blender itself inside the rootfs (for the runtime comparison above), install `libsm6 libice6 libgl1` inside the chroot (not needed when only using the compiler).
- Mount hygiene: `rocm10-chroot` creates a fresh private mount namespace (`unshare -m`, private propagation) per invocation so bind mounts disappear automatically on exit and never leak to the host or other namespaces. An earlier version bound on the host, propagating into systemd services' private namespaces (`PrivateTmp`/`ProtectHome`); because the rootfs lived under `$HOME`, recursive `rbind` multiplied mounts until hitting `fs.mount-max` (`100000`) and failing new mounts with `ENOSPC`. If a service hits that state, restart the affected service (`ProtectHome` prevents unmounting by path from inside).

#### Root-Cause Analysis: Why the 10.1 Runtime Was Slower

Using the exact same kernel binary (`cycles_kernel_gfx803_89D8…`, compiled with 10.1) on both runtimes, profiled with `rocprofv3` kernel traces (texture-free `9846`):

| Metric | 6.4.4 | 10.1 |
|---|---|---|
| Path tracing | 12.81s | 15.20s |
| Kernel execution sum | 12,377ms | 13,866ms |
| Inter-kernel idle gaps | 428ms (median 10µs) | 1,334ms (median 91µs) |
| `shade_surface` median/call (278 calls) | 27.75ms | 33.35ms (+20%) |
| `intersect_closest` / `intersect_shadow` | 8.71 / 6.14ms | 8.94 / 6.22ms |

- Idle gaps: caused by scratch reclamation. As Cycles alternates heavy-scratch `shade_surface` (`7.1KB`/lane) with light-scratch kernels, the runtime repeatedly shrinks and regrows queue scratch. Setting `HSA_NO_SCRATCH_RECLAIM=1` cuts 10.1 gaps from `1,163 → 372ms` (disabling the fork's cache invalidation gave `753ms`). This setting also speeds up 6.4.4 and is now a wrapper default (see below).
- Why `shade_surface` itself was slower: **the fork disables ROCr's 2MB-block fragment allocator by default.**
  - Per-kernel ratios pointed the way: only path-state-heavy kernels slowed down (`init_from_camera` `1.30×`, `compact_states` `1.20×`, `shade_surface` `1.18×`), while state-light kernels (`shade_light_nee`, `sorted_paths_array`, `shade_shadow`) stayed at `1.00–1.02×`. Grid sizes were identical per dispatch; coherent primary camera rays were `1.04×`, while scattered bounce rays were `1.10–1.20×`.
  - Cycles stores path states as per-field SoA arrays mostly `0.7–3MB` in size. A reproducer (`tests/soabench.hip`, scatter-copying across 128 × 1MB buffers) ran `2×` slower on 10.1 (`13.0` on 6.4.4 vs. `6.3GB/s` on 10.1), with no difference for buffers `>=4MB`.
  - `256` × `1MB` allocations produced `128` × `2MB` BOs on 6.4.4 vs. `256` × `1MB` BOs on 10.1 (`amdgpu_vm_info`). Calling `hsa_amd_memory_pool_allocate` directly without HIP reproduced it, and pool `ALLOC_REC_GRANULE` reported `2MB` on 6.4.4 vs. `4KB` on 10.1 — confirming ROCr's fragment allocator was off in 10.1.
  - Offending patch: the fork's `patches/rocm-systems/va-reuse-defer.patch` flips the default of `HSA_DISABLE_FRAGMENT_ALLOCATOR` so anything other than `"0"` disables it (a workaround for stale reads when PyTorch's caching allocator immediately reuses a VA on `gfx803`).
  - Impact: small allocations become separate small BOs, losing 2MB alignment/contiguity and shrinking GPU page-table fragments, which increases TLB misses on scattered accesses.
  - Confirmation: setting `HSA_DISABLE_FRAGMENT_ALLOCATOR=0` on 10.1 restores `soabench` to `13.0GB/s` and matches 6.4.4 kernel times (`shade_surface` sum: 6.4.4 `7,788ms`, 10.1 default `8,963ms`, 10.1 + flag `7,792ms`; total kernel execution `12,420` vs. `12,424ms`).
  - Residual gap: path tracing `12.66s` (6.4.4) vs. `12.83s` (10.1 + both flags); inter-kernel gaps `250` vs. `400ms` due to per-dispatch host overhead in 10.1 CLR (unchanged even with fork cache invalidation disabled).
- Previously ruled out: ~10 dispatch env vars, GPU clocks (`1250/1750MHz` on both), ROCr scratch code, `hipGetDeviceProperties`, single-buffer memory microbenchmarks (`tests/membench.hip`: streaming, scratch, flat private, globals, atomics, random reads — a single 1GB buffer is 2MB-aligned on both runtimes). `gfx803` does not support `rocprofv3` hardware counters (`AGENT_ARCH_NOT_SUPPORTED`).
- Conclusion: with `HSA_NO_SCRATCH_RECLAIM=1` and `HSA_DISABLE_FRAGMENT_ALLOCATOR=0`, the 10.1 runtime matches 6.4.4 kernel speed. Real-scene results with restored textures follow in "ROCm 10.1 Runtime (Optional)" below. Re-enabling the fragment allocator could re-expose the VA-reuse issue the fork works around, but Cycles allocates once at render start and frees on exit rather than churning VAs `[INFERENCE]`.

### ROCm 10.1 Runtime (Optional, `CYCLES_GFX803_RUNTIME=rocm10`)

Why textures failed: ROCm 7+ deleted the `r800` addrlib backend (`siaddrlib`, `ciaddrlib`, `egbaddrlib`) from ROCr's image extension. Although `ImageManagerKv` for `gfx803` remained, it could not construct an addrlib instance, causing all image capability queries to fail with `HSA_STATUS_ERROR_OUT_OF_RESOURCES` and making the fork's CLR disable image support (`opencl-gfx8-hardcoded-rejection.patch` only suppressed the failure instead of fixing the root cause).

`../rocm/build-rocr10.sh` checks out the fork's pinned `rocm-systems` commit (`7da4302`), applies the fork patches in order, restores the ROCm 6.4.4 `r800` addrlib backend (addrlib factory switch, declarations, CMake sources), and rebuilds ROCr alone. The build runs inside the rootfs (~1 min; requires `cmake ninja-build pkg-config xxd libdrm-dev libnuma-dev libelf-dev` in the rootfs) and installs into `~/rocm10/rocr-gfx803` without modifying `/opt/rocm`. A HIP 7 shim is also required:

```sh
mkdir -p shim/hip7
../rocm/rocm10-chroot bash -c "gcc -shared -fPIC -O2 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include shim/hipshim.c \
  -o shim/hip7/libamdhip64.so -Wl,-soname,libamdhip64_gfx803_shim.so -Wl,--no-as-needed -L/opt/rocm/lib \
  -l:libamdhip64.so.7 -Wl,-rpath,/opt/rocm/lib -ldl"
../rocm/build-rocr10.sh
CYCLES_GFX803_RUNTIME=rocm10 scripts/blender-gfx803 -b ...   # runs inside rootfs, requires sudo
```

Results (production scenes with textures, 3 interleaved runs each of 6.4.4 vs. 10.1, both using the 10.1 compiler):

| Scene | 6.4.4 Runtime | 10.1 Runtime |
|---|---|---|
| `9846` | 18.93s | 18.77s (-0.9%) |
| `9319` | 19.73s | 19.66s (-0.4%) |
| `0161` | 5.62s | 5.52s (-1.8%) |

- Image queries: 1D/2D/3D/array/1DB max dimensions all succeed with the same values as 6.4.4 (`16384`, etc.).
- Render output: `9846` and `9319` match 6.4.4 pixel-for-pixel (max `1/255`). `0161` has a mean diff of `0.015/255` (`239` pixels along the same thin window-frame lines seen in the compiler comparison).
- Lightmap baking: identical at `27s`. Within the same environment, GPU vs. CPU diff is `0.78/255` (vs. `0.79` on 6.4.4), confirming correctness. Note that inside the rootfs (Ubuntu 26.04), `smart_project` produces a different UV layout than on the host, so lightmap images cannot be directly pixel-diffed across host vs. rootfs; the GLB and lightmap from the same run match each other.
- Default remains the 6.4.4 runtime: the `1–2%` gain is modest and requires `sudo` chroot per run plus a single-maintainer fork runtime. If future Blender or OS updates drop 6.4.4 compatibility, this path is ready to switch over.

### Disabling Scratch Reclamation (`HSA_NO_SCRATCH_RECLAIM=1`, Wrapper Default)

Applying the finding above to the 6.4.4 runtime (production scenes, 3 interleaved runs average path tracing time):

| Scene | Default | No Scratch Reclaim |
|---|---|---|
| `9846` | 19.80s | 19.31s (-2.5%) |
| `9319` | 20.78s | 19.96s (-4.0%) |
| `0161` | 6.04s | 5.72s (-5.3%) |

Images match pixel-for-pixel (max `1/255`). Trade-off: `shade_surface` scratch (up to ~`0.6GB` VRAM) stays reserved for the duration of the render.
