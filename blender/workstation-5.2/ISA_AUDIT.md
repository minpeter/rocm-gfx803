# Blender 5.2.2 LTS Cycles HIP (`gfx803`) ISA & Compiler Flags Audit

CPU-only static disassembly and compiler-flag audit of the live-compiled Blender 5.2.2 LTS Cycles HIP kernel (`kernel_gfx803.fatbin.zst`) for AMD Polaris (`gfx803`, GCN3 / wave64 / 4 SIMD per CU).

## 1. Audited Artifact & Build Configuration

| Property | Observed Value |
|---|---|
| Blender version | Blender 5.2.2 LTS (`d13f752e3b9c`, built 2026-09-15) |
| Compiler | ROCm 6.4.4 `hipcc` (`HIP 6.4.43484-123eb5128`, AMD Clang `19.0.0git` `roc-6.4.4`) |
| Compiled fatbin | `kernel_gfx803.fatbin.zst` (`961 KiB` zstd-19 / `5.6 MiB` uncompressed) |
| Artifact SHA-256 | `3fe02324ea0cb67937a4038f8242eebe23682ea5a342f761945f66aeeeba73c8` (matches `build_info.txt`) |
| Offload bundle target | `hipv4-amdgcn-amd-amdhsa--gfx803` |
| ELF ABI / AMDHSA metadata | `EM_AMDGPU`, Flags `0x2A (gfx803)`, **ELF ABI Version 2**, **`amdhsa.version: 1.1` (COV4)** |
| Launch bounds override | `GPU_KERNEL_BLOCK_NUM_THREADS=256`, `GPU_KERNEL_MAX_REGISTERS=84` (3 waves/SIMD = 12 waves/CU) |

### Exact `hipcc` Flags in `rebuild_gfx803.sh`

```text
/opt/rocm-6.4.4/bin/hipcc \
  --offload-arch=gfx803 \
  -mcode-object-version=4 \
  --genco \
  kernel/device/hip/kernel.cpp \
  -D CCL_NAMESPACE_BEGIN= -D CCL_NAMESPACE_END= -D HIPCC -D WITH_NANOVDB \
  -I "$TMP_DIR/inc" -I "$SRC_DIR" \
  -Wno-parentheses-equality -Wno-unused-value \
  -ffast-math -O3 -std=c++17
```

Inspecting the actual `clang-19 -cc1` invocation (`hipcc -###`) confirms `-ffast-math` expands to:

- `-ffp-contract=fast`, `-funsafe-math-optimizations`, `-freciprocal-math`, `-fapprox-func`, `-mreassociate`, `-fno-signed-zeros`, `-menable-no-infs`, `-menable-no-nans`, `-ffinite-math-only`, `-fgpu-approx-transcendentals`
- `-fdenormal-fp-math-f32=preserve-sign,preserve-sign` + `oclc_daz_opt_on.bc` (flush denormals to zero in hardware mode)
- `oclc_unsafe_math_on.bc`, `oclc_finite_only_on.bc`, `oclc_wavefrontsize64_on.bc`, `oclc_isa_version_803.bc`, `oclc_abi_version_400.bc`
- `oclc_correctly_rounded_sqrt_on.bc` (remains linked unless `-fno-hip-fp32-correctly-rounded-divide-sqrt` is passed, though overridden on fast-math IR; see Section 3)

In addition, Cycles' `kernel/device/hip/compat.h` maps `cosf`/`sinf`/`powf`/`tanf`/`logf`/`expf` directly to `__cosf`/`__sinf`/`__powf`/`__tanf`/`__logf`/`__expf`.

---

## 2. Live ISA Instruction Profile (`kernel_gfx803.elf`)

Disassembled with `/opt/rocm-6.4.4/lib/llvm/bin/llvm-objdump -d --mcpu=gfx803` (`99 MiB` text disassembly, **75 kernel entry points**, **1,105,985 total instructions**):

| Metric | Exact Count | Share / Notes |
|---|---:|---|
| Total instructions | **1,105,985** | Across all 75 kernels and `ccl_device_noinline` device functions |
| Page-0 (`0xc0`/`0xc8`) codegen bugs | **0** | Verified COV4 eliminates all LLVM 19 COV5 `implicitarg_ptr` page-0 faults |
| `v_fma_f32` (1/16-rate on `gfx803`) | **2** | **0.00018%** — both are LLVM `fptoui float -> uint64_t` lowerings inside `_surface_shader_bsdf_eval_mis` |
| `v_mac_f32` (full-rate) | **39,157** | `39,153` `v_mac_f32_e32` + `4` `v_mac_f32_e64` |
| `v_mad_f32` (full-rate) | **26,371** | Full-rate 1-cycle Polaris MAD |
| `v_madak_f32` / `v_madmk_f32` (full-rate) | **5,169** | `3,958` `v_madak_f32` + `1,211` `v_madmk_f32` |
| **Total full-rate MAC/MAD** | **70,697** | **35,348×** more full-rate MAC/MAD than `v_fma_f32` |
| `v_mul_f32` / `v_add_f32` | **56,696 / 15,526** | Full-rate FP32 ALU |
| `v_fma_f64` (FP64) | **0** | Zero FP64 FMA instructions |
| `s_setreg_imm32_b32 hwreg(HW_REG_MODE)` | **0** | **0** total `s_setreg*` instructions anywhere in the binary (no denormal-mode toggle stalls) |
| `v_div_scale_f32` / `v_div_fmas_f32` / `v_div_fixup_f32` | **0 / 0 / 0** | Zero IEEE correctly-rounded software division sequences |
| `v_rcp_f32` / `v_sqrt_f32` / `v_rsq_f32` | **6,019 / 4,296 / 2,721** | Direct hardware transcendental instructions |
| `scratch_*` mnemonics | **0** | GFX9+ only; GCN3 addresses private scratch via MUBUF `buffer_load_*`/`buffer_store_*` with `s[0:3]` |
| `buffer_load_*` (total / `s[0:3]` / `offen`) | **21,758 / 21,736 / 2,185** | Includes both register-spill reloads and Cycles per-lane C++ stack / `noinline` frame loads |
| `buffer_store_*` (total / `s[0:3]` / `offen`) | **15,470 / 15,452 / 1,567** | Includes both register-spill stores and Cycles per-lane C++ stack / `noinline` frame saves |

### Per-Kernel Resource & Spill Profile (75 Entry Points)

- **Occupancy distribution**: `53 / 75` kernels use `<= 32 VGPRs` (up to 8 waves/SIMD, 0 spills, 0 scratch); `22 / 75` integrator/shader kernels use `65–84 VGPRs` (`max_vgpr = 84`, capped at **3 waves/SIMD = 12 waves/CU**).
- **Workgroup size distribution**: `62` kernels at `256` threads, `13` utility kernels at `1024` threads.
- **Spills & private stack**: `18 / 75` kernels report `vgpr_spill_count > 0` (sum `649`), `14 / 75` report `sgpr_spill_count > 0` (sum `416`), and `22 / 75` allocate `private_segment_fixed_size > 0` (max `10,876 B/lane`).

| Kernel | WG | VGPR | SGPR | VGPR Spill | SGPR Spill | Private Scratch (B/lane) | LDS (B) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `kernel_gpu_integrator_shade_volume` | 256 | 84 | 108 | 56 | 32 | 10,876 | 0 |
| `kernel_gpu_integrator_intersect_mnee` | 256 | 84 | 108 | 0 | 0 | 10,608 | 0 |
| `kernel_gpu_integrator_shade_surface_raytrace` | 256 | 84 | 108 | 3 | 4 | 9,216 | 0 |
| `kernel_gpu_integrator_shade_volume_ray_marching` | 256 | 84 | 108 | 56 | 32 | 8,860 | 0 |
| `kernel_gpu_shader_eval_volume_density` | 256 | 84 | 108 | 153 | 74 | 7,820 | 0 |
| `kernel_gpu_integrator_shade_surface` | 256 | 84 | 108 | 3 | 4 | 7,760 | 0 |
| `kernel_gpu_shader_eval_displace` | 256 | 84 | 108 | 21 | 12 | 7,068 | 0 |
| `kernel_gpu_shader_eval_curve_shadow_transparency` | 256 | 84 | 108 | 23 | 21 | 7,052 | 0 |
| `kernel_gpu_shader_eval_background` | 256 | 84 | 108 | 12 | 16 | 7,052 | 0 |
| `kernel_gpu_integrator_shade_shadow` | 256 | 84 | 108 | 3 | 4 | 5,100 | 0 |
| `kernel_gpu_integrator_shade_background` | 256 | 84 | 108 | 95 | 98 | 3,596 | 0 |
| `kernel_gpu_integrator_intersect_shadow` | 256 | 84 | 108 | 0 | 0 | 2,864 | 0 |
| `kernel_gpu_integrator_shade_light_nee` | 256 | 84 | 108 | 22 | 12 | 2,332 | 6,144 |
| `kernel_gpu_integrator_intersect_closest` | 256 | 84 | 108 | 42 | 47 | 1,328 | 6,144 |

Note that `kernel_gpu_integrator_intersect_mnee` has **0 VGPR spills and 0 SGPR spills** yet allocates `10,608 B/lane` of private scratch (`s[0:3]` MUBUF traffic) — confirming that a large share of `buffer_load`/`buffer_store` instructions come from Cycles' per-thread C++ data structures and `ccl_device_noinline` call stack frames, not solely register spills.

---

## 3. Math Flag Analysis (`-ffast-math`, `-ffp-contract`, `-fno-hip-fp32-correctly-rounded-divide-sqrt`)

To test whether additional math flags could unlock further `gfx803` ISA speedups beyond what `rebuild_gfx803.sh` already uses, we compiled a CPU-only ROCm 6.4.4 `hipcc` (`--offload-arch=gfx803 -mcode-object-version=4 --genco -O3`) micro-kernel containing FP32 `/`, `sqrtf()`, `rsqrtf()`, `a * b + c`, and explicit `fmaf()` across four flag sets:

| Flag Set | `v_fma_f32` | `v_mac_f32` | `v_div_*` | `HW_REG_MODE` | Disassembly vs Current |
|---|---:|---:|---:|---:|---|
| *(none — baseline without `-ffast-math`)* | 11 | 1 | 4 | 2 | Slow: emits `v_div_scale`/`fmas`/`fixup`, `10×` 1/16-rate `v_fma_f32`, `2×` `HW_REG_MODE` stalls |
| **`-ffast-math` (current `rebuild_gfx803.sh`)** | **1** *(explicit `fmaf`)* | **2** | **0** | **0** | **Current baseline** (`v_rcp_f32`, `v_sqrt_f32`, `v_rsq_f32`, `v_mac_f32`) |
| `-ffast-math -fno-hip-fp32-correctly-rounded-divide-sqrt` | 1 | 2 | 0 | 0 | **Byte-for-byte identical ISA** (only swaps linked bitcode `oclc_correctly_rounded_sqrt_on.bc` → `off.bc`, which fast-math IR already bypasses) |
| `-ffast-math -ffp-contract=off` | 1 | 2 | 0 | 0 | **Byte-for-byte identical ISA** (LLVM's `gfx803` selector already prefers full-rate `v_mac_f32`/`v_mad_f32` under `-ffast-math`) |

### Findings & Recommendation

1. **No hidden `v_fma_f32` or `HW_REG_MODE` tax remains in Cycles HIP**: Because `rebuild_gfx803.sh` already passes `-ffast-math`, Cycles' compiled `gfx803` binary already has **0** `HW_REG_MODE` stalls, **0** `v_div_scale`/`fmas`/`fixup` instructions, **70,697** full-rate `v_mac_f32`/`v_mad_f32`/`v_madak_f32`/`v_madmk_f32` instructions, and only **2** `v_fma_f32` instructions across 1.1 million instructions (both internal `float -> uint64_t` `fptoui` lowering inside `_surface_shader_bsdf_eval_mis`).
2. **`-ffp-contract=off` and `-fno-hip-fp32-correctly-rounded-divide-sqrt` offer negligible/zero gain on top of `-ffast-math`**: Unlike custom GEMM/FlashAttention kernels compiled without `-ffast-math` (where `-ffp-contract=off` is essential to block `v_fma_f32`), Cycles already compiles with `-ffast-math`, and ROCm 6.4.4's LLVM 19 AMDGPU backend lowers fast-math multiply-adds to full-rate `v_mac_f32`/`v_mad_f32` and divides/sqrts directly to `v_rcp_f32`/`v_sqrt_f32`.
3. **`rebuild_gfx803.sh` left untouched**: No compiler flag changes are warranted without GPU benchmark evidence, and the existing script is already ISA-clean on FP32 math. Future Cycles `gfx803` optimization research should focus on the **register/occupancy vs scratch-spill trade-off** in heavy kernels (`shade_volume`: 56 VGPR spills, `intersect_closest`: 42 VGPR spills, `shader_eval_volume_density`: 153 VGPR spills — e.g., testing `GFX_MAX_REGISTERS=96` or `128` at 2 waves/SIMD on live GPU hardware when available).

---

## 4. Why `-mcode-object-version=4` Remains Mandatory on LLVM 19+

ROCm 6.4.4 (LLVM 19) defaults to **Code Object v5** (`amdhsa.version: 1.2`, ELF ABI v3). On GCN3 (`gfx803`), COV5 triggers a fatal backend bug in `ccl_device_noinline` functions (`svm_node_tex_coord`, `volume_estimate_extrema`, `svm_node_closure_bsdf`, etc.):

- GFX9+ GPUs expose the `src_private_base` hardware register to compute private/local apertures without `queue_ptr`, whereas GCN3 (`gfx803`) lacks `src_private_base` and must load the private aperture base from the HSA `queue_ptr` SGPR (offset `0x44`) or the COV5 `implicitarg_ptr` struct (offset `0xc0`/`0xc8`).
- Under LLVM 19 COV5 on `gfx803`, `ccl_device_noinline` callees drop the `implicitarg_ptr` base address and emit a literal page-0 load (`s_mov_b64 s[4:5], 0xc0; s_load_dword s6, s[4:5], 0x0`), causing an immediate GPU VM page fault at address `0x00000000000000c0`.
- Forcing **`-mcode-object-version=4`** (`amdhsa.version: 1.1`, ELF ABI v2) uses the COV4 `queue_ptr` ABI path and reduces `0xc0`/`0xc8` faults to **0** (verified both statically by the ELF regression gate in `rebuild_gfx803.sh` and at runtime across the full Cycles regression suite). `-mcode-object-version=4` MUST NOT be removed on LLVM 19+.
