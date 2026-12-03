# Squeezing 4.33 TFLOPS (84.6% Peak), 192.5 GB/s GEMV, and 7.99× FlashAttention-2 Out of a $50 2017 AMD RX 570 (`gfx803`)

> **TL;DR:** By treating a 2017 AMD Polaris (`gfx803`, GCN4) GPU as a first-class bare-metal target instead of a legacy fallback, we built a clean-room MIT **4-tier `v_mac_f32` GEMM/GEMV/Split-K `LD_PRELOAD` shim** and an **ABI-independent native HIP Wave64 FlashAttention-2 kernel** (`140` kernels total, **`0` VGPR spills**, **`0` `v_fma_f32` instructions**). On a single $50 Radeon RX 570 8 GiB (32 CUs @ 1250 MHz, 5.12 TFLOPS / 224 GB/s theoretical peak), that lifts FP16 `4096³ TN` by **86.6×** (`0.05 → 4.33 TFLOPS`, **84.6% peak**), FP32 `2048³ TN` to **`4.00 TFLOPS`** (`4.12 TFLOPS` on `3840³`), LLM decode GEMV to **`192.5 GB/s`** (**85.9% GDDR5 peak**, faster than PyTorch D2D `clone()`), `L=8192` causal SDPA to **`38.2 ms` / `16.0 MiB`** (**7.99× faster, 308× less VRAM**), and end-to-end FP16 LLM training by **8.46×** (`816.03 → 96.47 ms`) with zero model code changes.

---

## 1. The Hardware & The Problem: Why Stock ROCm Leaves 80–98% of Polaris on the Table

An AMD Radeon RX 570 8 GiB (`gfx803`, Polaris 10 / GCN4) costs roughly $50 on the used market, draws under 150 W, and ships with **8 GiB of 256-bit GDDR5**. On paper, its raw silicon is still surprisingly capable:

| Spec | Radeon RX 570 8 GiB (`gfx803`) |
|---|---|
| Architecture / ISA | GCN4 (Polaris 10, `gfx803`) |
| Compute Units & Boost Clock | 32 CUs (2,048 Stream Processors) @ 1250 MHz |
| Theoretical FP32 Peak (`2 × 2048 × 1.25 GHz`) | **5.12 TFLOPS** |
| Memory Bandwidth (256-bit GDDR5 @ 1750 MHz) | **224 GB/s** *(raw PyTorch `clone()` D2D copy: `168.5 GB/s`)* |
| Wavefront Width | **Wave64 only** (no Wave32 mode) |
| Matrix / Packed Hardware | **No MFMA, no Tensor Cores, no `v_pk_fma_f16`, no `v_dot4` (`dp4a`), no `v_add3_u32`, no native BF16** |

Because Polaris lacks MFMA matrix cores, packed FP16x2 FMA (introduced in Vega/`gfx900`), and `v_dot4` INT8 dot products, upstream ROCm dropped `gfx803` support years ago. Even with community ROCm 10.1 bring-up (built on [`Schaka/rocm-gfx803`](https://github.com/Schaka/rocm-gfx803)'s essential compiler and runtime fixes), stock math libraries left **80% to 98%** of the silicon idle:

- **FP16 `4096³ TN` GEMM (stock rocBLAS):** `0.05 TFLOPS` (`2,745.44 ms`) — **1.0% of peak**. Even `NN` topped out at `2.25 TFLOPS` (`43.9%` of peak) and `NT` (`nn.Linear`) fell to `1.79 TFLOPS`.
- **FP32 `4096³ TN` GEMM (stock upstream shim):** `0.17 TFLOPS` (`819.64 ms`) — **3.3% of peak**, with `2048³ NN` stuck at `0.57 TFLOPS`.
- **Single-Token LLM Decode GEMV (`1, 4096 → 4096`, `F.linear`):** `1.220 ms` (**`27.5 GB/s`** — **12.3% of GDDR5 peak**).
- **Small `M×N`, Large `K` (`64×256×8192` FP16 `NT`):** `0.08 TFLOPS` (`3.24 ms`) — **1.6% of peak**.
- **Long-Context Attention (`B1·H8·L8192·D64` causal FP16):** No FlashAttention or Composable Kernel backend exists for `gfx803`. PyTorch falls back to O(N²) math SDPA, materializing massive score matrices and burning **`305.1 ms`** and **`4,936 MiB`** of VRAM — over half of an 8 GiB card for a single attention call.

The conventional wisdom was that Polaris simply couldn't run modern AI workloads fast without MFMA or `v_pk_fma_f16`. That turned out to be wrong. The bottleneck wasn't silicon age — it was **four GCN4 microarchitectural traps** that generic GPU code trips over every time.

---

## Architecture Overview: The 4-Tier GEMM + FlashAttention-2 Dispatch Pipeline

Before diving into each hardware trap, here is how a standard PyTorch model transparently hits bare-metal GCN4 code with **zero changes to user model code**:

```mermaid
flowchart LR
    PT["PyTorch Model (F.linear / torch.mm / bmm / F.scaled_dot_product_attention)"]

    subgraph SHIM["LD_PRELOAD: libgfx803_sgemm_shim.so (124 kernels, 0 spills, 0 v_fma_f32)"]
        direction TB
        INT["rocBLAS Intercept (sgemm / hgemm / gemm_ex FP32 & FP16)"]
        T0["Tier 0: Wave64 GEMV / Skinny-GEMM (m<=16 or n<=16) -> 192.5 GB/s"]
        SK["Deterministic 2-Pass Split-K (tiles<64, k>=1024) -> 3.34 TFLOPS / 27x"]
        T1["Tier 1: 128x128x16 Aligned (2-Stage Reg DB + L2 Stagger) -> 4.33 TFLOPS"]
        T2["Tier 2: 64x64x16 Medium Aligned (4 waves/SIMD) -> 2.43 TFLOPS"]
        T3["Tier 3: 64x64x16 Boundary-Guarded Tail (odd M/N/K & strides)"]
        NEXT["dlsym(RTLD_NEXT) -> stock librocblas.so (INT8 / FP64 / BF16)"]
        INT --> T0
        INT --> SK
        INT --> T1
        INT --> T2
        INT --> T3
        INT --> NEXT
    end

    subgraph FA2["ctypes CDLL: libgfx803_flash_attn.so (16 kernels, 0 spills, ABI-independent)"]
        direction TB
        GATE["gfx803_ops SDPA Gate (FP16/FP32, 1<=D<=128, GQA, causal, mask, strided)"]
        KFA["Wave64 Split-D FlashAttention-2 (ds_swizzle_b32 + v_exp_f32 + v_mac_f32) -> 7.99x / 16 MiB"]
        FB["Fallback: Query-Block Chunked SDPA or PyTorch Math SDPA"]
        GATE --> KFA
        GATE --> FB
    end

    PT -->|"BLAS calls"| INT
    PT -->|"SDPA calls"| GATE
```

---

## 2. Secret #1 — The Quarter-Rate `v_fma_f32` Trap

Every modern CUDA/HIP performance guide tells you to write `fmaf(a, b, acc)` for precision and throughput. On **consumer AMD Polaris (`gfx803`)**, that single piece of advice **cuts your peak compute by 4×**.

On GCN4 consumer silicon (Ellesmere / Baffin):
- IEEE 754 fused multiply-add (`v_fma_f32`) executes at **1/4 rate** — capping an RX 570 at **~1.27 TFLOPS** regardless of how perfect your tiling, LDS layout, or occupancy is.
- Unfused multiply-accumulate (`v_mac_f32_e32`, 32-bit VOP2 encoding) executes at **full rate** — unlocking the full **5.12 TFLOPS** ALU throughput at 1250 MHz.

Worse, modern LLVM/Clang with `-O3` can contract `acc += a * b` into `v_fma_f32` unless FP contraction is explicitly controlled (`-ffp-contract=off` and avoiding `fmaf()`). In our kernels ([`rocm/sgemm-shim/gfx803_sgemm_shim.hip`](../rocm/sgemm-shim/gfx803_sgemm_shim.hip) and [`torch/gfx803_ops/csrc/flash_attn_gfx803.hip`](../torch/gfx803_ops/csrc/flash_attn_gfx803.hip)), every inner-loop multiply-accumulate is written explicitly as `acc += a * b`, and we audit the compiled GCN4 ISA disassembly after every build:

| Binary | Kernel Instantiations | `v_mac_f32` Instructions | `v_fma_f32` Instructions | VGPR Spills | Scratch Bytes/Lane |
|---|---:|---:|---:|---:|---:|
| [`libgfx803_sgemm_shim.so`](../rocm/sgemm-shim/README.md) | **124** | **11,699** | **0** | **0** | **0** |
| [`libgfx803_flash_attn.so`](../torch/gfx803_ops/csrc/flash_attn_gfx803.hip) | **16** | **4,960** | **0** | **0** | **0** |
| **Combined Total** | **140** | **16,659** | **0** | **0** | **0** |

The FP16 GEMM path leverages a companion insight: because Polaris has no packed `v_pk_fma_f16`, trying to compute in FP16 buys zero ALU throughput — **but** FP16 cuts global memory traffic and prefetch register pressure in half. Our Tier-1 FP16 kernel loads **8 `__half` elements per thread in a single 16-byte `uint4` (`flat_load_dwordx4`) per matrix**, converts `__half → float` **once** on LDS store (`v_cvt_f32_f16`), then runs the exact same bank-conflict-free `ds_read_b128` + full-rate `v_mac_f32` inner loop with zero inner-loop conversion overhead, and writes packed 4-half `uint2` (`flat_store_dwordx2`) vectors in the epilogue (`v_cvt_f16_f32`, IEEE RN rounding).

---

## 3. Secret #2 — Defeating AMDGPU LLVM Register Hoisting & Power-of-2 `K` L2 Bank Camping

Fixing `v_fma_f32 → v_mac_f32` lifts the ceiling from 1.27 TFLOPS to 5.12 TFLOPS, but naive `128×128×16` kernels still slam into two walls on GCN4:

### Wall A: Register Pressure & AMDGPU LLVM Hoisting (`0` Spills Across 140 Kernels)

Each Polaris SIMD has 256 VGPRs per thread slot budget; to sustain **2 waves/SIMD (8 waves/CU)** on a `128×128` block tile with an `8×8` thread accumulator (`64` VGPRs just for `acc[8][8]`), the entire kernel must fit in **≤ 128 VGPRs**. If LLVM unrolls the `k = 0..15` inner loop automatically, the instruction scheduler hoists `ds_read_b128` loads far ahead of their consumers, pushing live ranges past 128 VGPRs and silently spilling to slow scratch memory.

Our solution in `mma_8x8_k16_pipelined` ([`rocm/sgemm-shim/gfx803_sgemm_shim.hip:94-177`](../rocm/sgemm-shim/gfx803_sgemm_shim.hip)) combines **`#pragma unroll 1`** with **explicit 2-stage register-fragment double-buffering (`kk += 2`)** fenced by `__builtin_amdgcn_sched_barrier(0)`:

```cpp
// Full 2-stage register double-buffering (kk += 2, 0 branch inside inner step):
// Overlaps all 4 ds_read_b128 loads of kk+1 with all 64 v_mac_f32 (256 cycles) of kk.
#pragma unroll 1
for (int kk = 0; kk < 14; kk += 2) {
  const float4 ra0_b = *reinterpret_cast<const float4*>(pAs);
  const float4 rb0_b = *reinterpret_cast<const float4*>(pBs);
  const float4 ra1_b = *reinterpret_cast<const float4*>(pAs + 32);
  const float4 rb1_b = *reinterpret_cast<const float4*>(pBs + 32);
  pAs += stride_a;
  pBs += stride_b;
  __builtin_amdgcn_sched_barrier(0);
  mma_8x8_subtiled(acc, ra0_a, ra1_a, rb0_a, rb1_a);
  __builtin_amdgcn_sched_barrier(0);
  ra0_a = *reinterpret_cast<const float4*>(pAs);
  rb0_a = *reinterpret_cast<const float4*>(pBs);
  ra1_a = *reinterpret_cast<const float4*>(pAs + 32);
  rb1_a = *reinterpret_cast<const float4*>(pBs + 32);
  pAs += stride_a;
  pBs += stride_b;
  __builtin_amdgcn_sched_barrier(0);
  mma_8x8_subtiled(acc, ra0_b, ra1_b, rb0_b, rb1_b);
  __builtin_amdgcn_sched_barrier(0);
}
```

Why this works so cleanly on GCN4:
- **`#pragma unroll 1`** stops LLVM from flattening all 16 K-steps into one giant basic block and exploding register lifetimes.
- **`__builtin_amdgcn_sched_barrier(0)`** pins the exact overlap window: all four `ds_read_b128` LDS fetches for step `kk+1` sit in flight behind the 64 `v_mac_f32` instructions (256 cycles) of step `kk`, completely hiding LDS latency.
- **Sub-tiled 4×4 ordering (`ra0*rb0`, `ra1*rb0`, `ra0*rb1`, `ra1*rb1`)** minimizes `s_waitcnt lgkmcnt` stalls.
- For FP32 Split-K kernels that need extra slice-index registers, `FullDoubleBuf=false` drops 1 of the 4 double-buffered `float4` vectors (`12` VGPRs instead of `16`), keeping peak usage at **≤ 125 VGPRs with 0 spills**.
- Verified via `-Rpass-analysis=kernel-resource-usage`: Tier-1 uses **`122–125` VGPRs (FP16)** and **`122–128` VGPRs (FP32)**, double-buffered exact **`32,768 B` LDS** (`1 __syncthreads()` per K-tile), `2 waves/SIMD` (`8 waves/CU`), `SWIZZLE_M = 8` L2 workgroup swizzling, and **0 VGPR spills across all 124 GEMM kernels**.

### Wall B: Power-of-2 `K` L2-Bank / GDDR5-Channel Camping

Polaris interleaves its 16 L2 cache banks / GDDR5 channels at **256-byte** granularity. On transformer dimensions where `K` is a power of two (`512`, `1024`, `2048`, `4096`, `8192`), strided-by-K layouts (`TransA || !TransB` — including PyTorch's ubiquitous `NT` `nn.Linear` and `TN` weight-gradient GEMMs) cause every workgroup starting at `k = 0` to hammer **L2 bank 0** simultaneously while the other 15 banks sit idle.

Staggering each workgroup's starting K-tile by **`(bx & 15) * 4` (FP32)** or **`(bx & 15) * 8` (FP16)** — an exact **256-byte bank stride** — spreads concurrent memory traffic evenly across all 16 L2 banks while keeping identical K-tile phase across matching `bx` for full L2 `A`-matrix reuse. That single change lifted `512³ NT` by **+83%** and combined with register pipelining to deliver up to **86.6×** speedup on `4096³ FP16 TN`:

#### Live RX 570 Large & Medium GEMM Benchmarks (`cuda.Event`, Warmed Clocks)

| Shape | Layout | Dtype | Stock Baseline *(rocBLAS FP16 / Upstream Shim FP32)* | **Clean-Room MIT Shim** | % of 5.12 TF Peak | Speedup |
|---|---|---|---:|---:|---:|---:|
| **`4096³`** | `TN` | FP16 | `0.05 TFLOPS` (`2,745.44 ms`) | **`4.32–4.33 TFLOPS`** (`31.76 ms`) | **84.6%** | **86.6×** |
| **`4096³`** | `NN` | FP16 | `2.25 TFLOPS` (`61.12 ms`) | **`4.19–4.26 TFLOPS`** (`32.28 ms`) | **83.2%** | **1.89×** |
| **`4096³`** | `NT` (`nn.Linear`) | FP16 | `1.79 TFLOPS` (`76.57 ms`) | **`4.20 TFLOPS`** (`32.69 ms`) | **82.0%** | **2.35×** |
| **`4096³`** | `TT` | FP16 | `1.39 TFLOPS` (`98.55 ms`) | **`4.19 TFLOPS`** (`32.80 ms`) | **81.8%** | **3.01×** |
| **`2048³`** | `TN` | FP16 | `0.13 TFLOPS` (`137.29 ms`) | **`4.26 TFLOPS`** (`4.03 ms`) | **83.2%** | **34.1×** |
| **`bmm(12,1024,64)`** | `NT` (SDPA) | FP16 | `1.67 TFLOPS` (`0.96 ms`) | **`3.66 TFLOPS`** (`0.44 ms`) | **71.5%** | **2.19×** |
| **`2048³`** | `TN` | FP32 | `0.60 TFLOPS` (`28.84 ms`) | **`4.00 TFLOPS`** (`4.29 ms`) | **78.1%** | **6.7×** |
| **`4096³`** | `NN` | FP32 | `0.23 TFLOPS` (`610.04 ms`) | **`3.78 TFLOPS`** (`36.37 ms`) | **73.8%** | **16.4×** |
| **`4096³`** | `TN` | FP32 | `0.17 TFLOPS` (`819.64 ms`) | **`3.52 TFLOPS`** *(`4.12 TF` @ `3840³`)* | **68.8%** *(80.5%)* | **20.0×+** |

---

## 4. Secret #3 — Tier-0 Wave64 LLM Decode GEMV (`192.5 GB/s`, 85.9% GDDR5 Peak) & Deterministic 2-Pass Split-K (`27×`)

Peak `4096³` TFLOPS wins prefill and training, but **autoregressive LLM token generation (`M = 1..16`) is purely memory-bandwidth bound**. Routing an `M = 1` projection (`X[1, 4096] @ W[11008, 4096]^T`) through a `64×64` or `128×128` GEMM tile wastes **up to 98% of the output tile**, destroys memory coalescing, and leaves stock rocBLAS crawling at **`25.9–38.2 GB/s`**.

### Tier-0 Wave64 Skinny-GEMM / Decode GEMV (`m <= 16` or `n <= 16`)

We canonicalize both skinny axes (`m <= 16` and `n <= 16` via output-stride swap) across all 4 transposes and batched decode attention (`batch_count >= 1`) into two specialized Wave64 families:

1. **Row Family (`TA_big == true`, e.g., PyTorch `F.linear` / `nn.Linear` decode `X[B,K] @ W[O,K]^T`):**
   - All **64 lanes of a Wave64** coalesce linearly across `K`, issuing **16-byte `uint4` (512 `__half` = 1,024 B/wave-step)** or **`float4` (256 `float` = 1,024 B/wave-step)** streaming loads with L2-bank chunk staggering (`(stagger_src & 15) % num_chunks`).
   - For multi-token decode batches (`B = 5..16`), the 4 waves in a workgroup cooperatively stage the activation chunk `B` into **LDS (`8–16 KB`)** once per chunk — eliminating 16 KB L1D cache thrashing and cutting L2 `B`-matrix traffic by **4×**.
   - At the end of `K`, a **6-step Wave64 `__shfl_down` reduction** (`32, 16, 8, 4, 2, 1`) collapses the dot product in registers with zero LDS sync overhead.
2. **Col Family (`TA_big == false`, e.g., `NN` decode `X[B,K] @ W[K,O]`):**
   - Coalesces 64 lanes along `M_big` × 4 waves along `K` with Split-K to keep all 32 CUs busy.

The result is **`191.7 GB/s` FP16** and **`192.5 GB/s` FP32** — **85.9% of theoretical 224 GB/s GDDR5 bandwidth** (and measurably faster than PyTorch's own `tensor.clone()` D2D copy on this card at `168.5 GB/s`!):

| Decode Shape (`B, K → O`) | Dtype / Layout | Stock rocBLAS | **Tier-0 Wave64 Shim** | Effective BW | Speedup vs rocBLAS |
|---|---|---:|---:|---:|---:|
| **`1, 2048 → 5504`** | FP16 `F.linear` | `0.870 ms` (`25.9 GB/s`) | **`0.128 ms`** | **`176.0 GB/s`** | **6.8×** |
| **`1, 4096 → 4096`** | FP16 `F.linear` | `1.220 ms` (`27.5 GB/s`) | **`0.183 ms`** | **`183.4 GB/s`** | **6.7×** |
| **`1, 4096 → 11008`** | FP16 `F.linear` | `2.359 ms` (`38.2 GB/s`) | **`0.471 ms`** | **`191.7 GB/s`** | **5.0×** |
| **`4, 4096 → 4096`** | FP16 `F.linear` | `1.224 ms` (`27.5 GB/s`) | **`0.192 ms`** | **`174.8 GB/s`** | **6.4×** |
| **`1, 512 → 1536`** | FP16 `F.linear` | `0.163 ms` (`9.7 GB/s`) | **`0.017 ms`** | **`91.3 GB/s`** | **9.6×** |
| **`1, 4096 → 11008`** | FP32 `F.linear` | `5.560 ms` *(prev shim)* | **`0.937 ms`** | **`192.5 GB/s`** | **5.9×** *(vs prev)* |
| **`1, 4096 → 4096`** | FP32 `X @ W` (`NN`) | `1.348 ms` *(prev shim)* | **`0.349 ms`** | **`192.4 GB/s`** | **3.9×** *(vs prev)* |

### Deterministic 2-Pass Split-K (`batch_count == 1`, `k >= 1024`, `tiles_m * tiles_n < 64`)

A second under-occupancy trap hits small-batch backward passes and long-context projections like `64×256×8192`: a standard `128×128` grid spawns only **2 workgroups across 32 CUs**, leaving 30 CUs completely dark.

Our **Deterministic 2-Pass Split-K** splits `K` across `S` slices (up to `64` blocks on Tier-1 `128×128` or `128` blocks on Tier-2 `64×64`), writes FP32 partial tiles `[S, m, n]` into a thread- and multi-stream-safe lazily allocated device workspace (capped at `16 MiB`, freed via `atexit`), and launches a coalesced `vec4` Pass-2 reduction kernel applying `alpha`/`beta` and FP16/FP32 conversion. Avoiding `atomicAdd` guarantees **bitwise determinism** and full `C != D` / arbitrary `alpha`/`beta` support:

| Shape (`M×N×K`) | Dtype | Stock rocBLAS (`NN` / `NT`) | **Split-K Shim (`NN` / `NT`)** | Speedup vs rocBLAS |
|---|---|---:|---:|---:|
| **`64×256×8192`** | FP16 | `0.12` / `0.08 TF` (`2.20` / `3.24 ms`) | **`2.18`** / **`2.15 TF`** (`0.123` / `0.125 ms`) | **18.2× – 26.9×** |
| **`128×128×8192`** | FP16 | `0.11` / `0.13 TF` (`2.47` / `2.02 ms`) | **`2.01`** / **`1.97 TF`** (`0.133` / `0.136 ms`) | **15.2× – 18.3×** |
| **`128×256×8192`** | FP16 | `0.27` / `0.32 TF` (`1.99` / `1.70 ms`) | **`2.78`** / **`2.73 TF`** (`0.193` / `0.197 ms`) | **8.5× – 10.3×** |
| **`256×256×8192`** | FP16 | `0.50` / `0.60 TF` (`2.13` / `1.80 ms`) | **`3.30`** / **`3.24 TF`** (`0.325` / `0.332 ms`) | **5.4× – 6.6×** |
| **`256×512×4096`** | FP16 | `1.09` / `1.12 TF` (`0.99` / `0.95 ms`) | **`3.34`** / **`3.28 TF`** (`0.322` / `0.327 ms`) | **2.9× – 3.1×** |
| **`256×512×4096`** | FP32 | `1.64` / `1.61 TF` *(prev shim)* | **`3.16`** / **`3.08 TF`** (`0.340` / `0.348 ms`) | **1.9×** *(vs prev)* |

---

## 5. Secret #4 — Clean-Room ABI-Independent Native HIP Wave64 FlashAttention-2 (`7.99×` Faster, `308×` Less VRAM)

Even with 4.33 TFLOPS GEMM, long-context SDPA on Polaris still OOMs or stalls if PyTorch materializes the `[B, H, L, L]` attention score matrix (`4,936 MiB` at `L = 8192`). Existing FlashAttention-2 and Composable Kernel implementations require MFMA/WMMA or Wave32 and couple directly to `libtorch`'s C++ ABI (breaking on every PyTorch minor upgrade).

We wrote [`torch/gfx803_ops/csrc/flash_attn_gfx803.hip`](../torch/gfx803_ops/csrc/flash_attn_gfx803.hip) — a **272 KB standalone clean-room MIT HIP shared library (`libgfx803_flash_attn.so`)** with **zero `libtorch` dependency**. Python loads it via `ctypes.CDLL` ([`torch/gfx803_ops/_flash_attn.py`](../torch/gfx803_ops/_flash_attn.py)), passing raw tensor device pointers and `torch.cuda.current_stream().cuda_stream`, so **the exact same binary runs across PyTorch 2.14, 2.15, and 2.16+ without recompilation**.

### How the GCN4 Wave64 Split-`D` Kernel Works

1. **Split-`D` Wave64 Cooperative Tiling (`G ∈ {4, 8}`, `Br = 64`):**
   - Four zero-spill templates (`D_PAD ∈ {32, 64, 96, 128}`) cover any arbitrary head dimension `1 ≤ D ≤ 128` (`G = 4`, `128` threads, `4.5–8.5 KB` LDS for `D ≤ 64`; `G = 8`, `256` threads, `12.5–16.5 KB` LDS for `64 < D ≤ 128`).
   - Each thread holds **2 query rows** (`q0`, `q1`) and **2 output accumulators** (`o0`, `o1`) across `D_PAD / G` elements in FP32 registers, so every `ds_read_b128` from `K_lds`/`V_lds` (padded to `D_PAD + 4` for bank-conflict-free access) feeds **8 `v_mac_f32` instructions** (2× ALU-to-LDS ratio).
   - Workgroup-uniform 64-bit tensor base pointers are pushed back into SGPRs via `__builtin_amdgcn_readfirstlane`, costing **0 VGPRs** across the entire KV loop.
2. **Single-Instruction `ds_swizzle_b32` Reductions (`0 ds_bpermute`):**
   - Because `G ∈ {4, 8}`, all `XOR_MASK ∈ {1, 2, 4}` butterfly reductions stay strictly inside each 32-lane half of Wave64. Our `shfl_xor_swizzle<XOR_MASK>` emits single-instruction GCN4 **`ds_swizzle_b32`** (`pattern = 0x1F | (XOR_MASK << 10)`): ISA audit confirms **`496 ds_swizzle_b32` and `0 ds_bpermute`** across all 16 kernels.
3. **Hardware Transcendentals & Strict FP32 Online Softmax:**
   - Exponentials use single-instruction **`v_exp_f32_e32`** (`__builtin_amdgcn_exp2f`), reciprocals use **`v_rcp_f32`** + 1 Newton-Raphson step written without `v_fma_f32`, and online softmax is branchless and NaN-free (fully masked rows cleanly output `0.0f`).
   - Supports **GQA (`Hq % Hkv == 0`)**, **causal masking with upper-triangle tile early exit**, broadcastable **FP16/FP32 additive or `bool`/`uint8` `attn_mask`**, and **zero-copy arbitrary 4D strided layouts** (such as `.transpose(1, 2)`).
   - ISA audit across all **16 kernels**: **`4,960 v_mac_f32` / `0 v_fma_f32`**, **`496 ds_swizzle_b32` / `0 ds_bpermute`**, **0 VGPR spills, 0 SGPR spills, 0 scratch bytes/lane**.

#### Live RX 570 3-Way SDPA Comparison (FP16)

| Attention Shape | PyTorch Math SDPA (`O(N²)`) | Python Block-Chunked SDPA (`gfx803_ops`) | **Native HIP Wave64 FlashAttn-2 (`O(N)`)** | Speedup & VRAM Win |
|---|---|---|---|---|
| **`B1·H8·L8192·D64` causal** | `305.1 ms` / `4,936 MiB` | *Falls back to Math (causal)* | **`38.2 ms` / `16.0 MiB`** (`max_err=4.9e-4`) | **`7.99×` faster · `308×` less VRAM** |
| **`B1·H8·L8192·D64` non-causal** | `266.4 ms` / `4,712 MiB` | `256 MiB` budget *(2.09× slower than native)* | **`70.4 ms` / `16.0 MiB`** (`1.95 TF`) | **`3.78×` vs Math · `2.09×` vs Chunk · `294×` less VRAM** |
| **`B1·H32/8·L4096·D128` GQA causal** | `240.7 ms` / `4,992 MiB` | *Falls back to Math (GQA/causal)* | **`132.2 ms` / `64.0 MiB`** | **`1.82×` faster · `78×` less VRAM** |
| **`B2·H12·L2048·D64` non-causal** | `27.8 ms` / `918 MiB` | `256 MiB` budget | **`13.0 ms` / `12.0 MiB`** (`1.98 TF`) | **`2.13×` faster · `76×` less VRAM** |

---

## 6. Real-World End-to-End Impact & Honest Hardware Limits

### Measured End-to-End PyTorch Gains (RX 570, Zero Model Code Changes)

| End-to-End Workload | Stock Upstream Baseline | **Unified Shim + FlashAttn-2 + Pre-Baked FindDB** | Measured Gain |
|---|---:|---:|---:|
| **FP16 LLM Transformer Training** (`fwd+bwd`, `seq=1024, d=2048, ffn=5504` SwiGLU + QKV + SDPA) | `816.03 ms` | **`96.47 ms`** | **`8.46×` faster** |
| **FP16 LLM Prefill (`fwd`)** (`seq=1024, d=2048, ffn=5504`) | `59.08 ms` | **`34.36 ms`** (`29,800 tok/s/layer`) | **`1.72×` faster** |
| **4-Layer FP16 Transformer Top-k Decode** ([`02_transformer_topk_decode.py`](../examples/02_transformer_topk_decode.py), `d=512`, 128 prefill + 64 top-k(40) tokens) | `97.0 tok/s` (`658.7 ms`) | **`121.4 tok/s`** (`527.1–538.3 ms`) | **`+25.2%`** |
| **FP16 AMP CNN Training** ([`01_cnn_amp_training.py`](../examples/01_cnn_amp_training.py)) | `483.0 img/s` | **`502.6 img/s`** | **`+4.1%`** |
| **Cold-Start Conv2d / Stable Diffusion UNet** (Pre-baked **1,449-shape** MIOpen `gfx803_32`/`36` FindDB via [`rocm/miopen-db/`](../rocm/miopen-db/)) | `1,147 ms` *(cold search + unreadable DB warning)* | **`6.64 ms`** *(pre-baked FindDB, symlinked for 36-CU RX 480/580/590)* | **Cold-start stall eliminated** |

### Honest Hardware Limits: Our Empirical D2H Bandwidth Audit

Good performance engineering reports the walls you **can't** break as clearly as the ones you can. On our RX 570 under ROCm 10.1, **H2D transfer hits `10.53 GB/s`**, while **D2H readback plateaus at `1.55–1.65 GB/s`**.

We audited ROCm 10.1 CLR (`rocm-systems@7da43026`, where `d2h-staged-copy` and `h2d-staged-copy` keep `enablePin = false` in `rocblit.cpp:71,146` and `rocsettings.cpp:40` sets `GPU_STAGING_BUFFER_SIZE` to `1 MiB`) and ran live RX 570 A/B sweeps across `4 / 16 / 64 MiB` transfers (fresh `.cpu()`, pre-faulted `copy_()`, and `pin_memory=True` `copy_()`):

- **Raising `GPU_STAGING_BUFFER_SIZE` to `8` or `16` makes things *worse*:** Both **D2H (`1.53 → 1.30–1.43 GB/s`)** and **H2D (`7.60 → 5.04 GB/s`)** *regress* (with or without `GPU_FORCE_BLIT_COPY_SIZE=65536`), because oversized staging buffers lose H2D ring pipelining and overflow CPU caches.
- **Why `1.55–1.65 GB/s` is the real floor/ceiling:** Even single-chunk `16 MiB` `pin_memory=True` copies cap at `~1.43–1.55 GB/s` under `HSA_ENABLE_SDMA=0` (required on Polaris and VFIO passthrough to prevent SDMA engine hangs) due to uncached/Write-Combining (WC) mapped GTT CPU readback and single-unroll compute-blit writes (`amd_blit_kernel.cpp:86`).
- **Practical takeaway:** Leave `GPU_STAGING_BUFFER_SIZE` unset (default `1 MiB`), never enable `HSA_ENABLE_SDMA=1` on Polaris/VFIO, and keep training loops and token-sampling state on-device.

---

## 7. Beyond Compute: A Complete $50 Polaris Workstation

The same single RX 570 8 GiB running these compute kernels also serves as a verified daily workstation stack across rendering, 3D reconstruction, speech, and virtualized desktop acceleration: **Blender 5.2.2 LTS Cycles HIP** compiled with `-mcode-object-version=4` (`256/84`, `$ORIGIN/lib` shim, OIDN ROCm 7.1 isolation) renders modern Thin-Film Interference and MNEE optical caustics in **`52.5s`** (1600×900, 176 spp + OIDN) and 1080p PBR+Glass+SSS in **`36.05s`**; our zero-PyTorch **native HIP 2DGS/3DGS trainer (`hip_3dgs_v3`)** trains `237,444` flat surfels in **`<760 MiB` VRAM** at `9.41 it/s` (`29.181 dB` ALCC-PSNR, `6.028 MiB` SPZ); our custom **Triton Wave64 `Qwen3-ASR`** engine hits **`~199 GB/s`** (~90% peak BW), **`14.3–15.4×` realtime** @ `B=8`, and **#1 `2.08%` CER** in a 17-model Korean STT bakeoff; **PyTorch `2.15.0+gfx803`** (`torchvision 0.29.2`, `torchaudio 2.11.1`) runs with native C++ `torch.topk`, Wave64 `C10_WARP_SIZE=64`, and rocBLAS `_int_mm` with **0 AMDGPU VM faults**; and **shared macOS Tahoe (`macbox`/`reims-vgpu`, Linux 7.0 `udmabuf` mTHP guard `ShmemPmdMapped: 0 kB`, `14s` boot, `27.1 fps` GlassBench, `60 fps / 8000 kbps` VA-API) + headless Xwayland Android GPU** run alongside compute on the very same card.

### Reproduce Everything in One Command

Everything above — the `r800` addrlib `imageSupport=1` ROCr runtime, the 124-kernel MIT GEMM/GEMV/Split-K shim, the 16-kernel ABI-independent FlashAttention-2 `.so`, and the 1,449-shape pre-baked MIOpen FindDB — is baked into our public GHCR images and zero-dependency Rust CLI:

```bash
# 1. Run PyTorch 2.14 (:latest) or PyTorch 2.15.0+gfx803 (:pytorch2.15) with zero env boilerplate
docker run --rm -it --device=/dev/kfd --device=/dev/dri --group-add=video --group-add=render \
  ghcr.io/minpeter/rocm-gfx803:pytorch2.15 \
  python -c "import torch; print(torch.cuda.get_device_name(0), torch.__version__, torch.topk(torch.randn(2,4,device='cuda'), 2))"

# 2. Run the full 18-check hardware + ROCm 10.1 + r800 verification suite
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add=video --group-add=render \
  ghcr.io/minpeter/rocm-gfx803:latest verify-gfx803 --check-r800

# 3. Or install the zero-clone Rust CLI (auto-uses local rootfs or falls back to Docker)
curl -fsSL https://raw.githubusercontent.com/minpeter/rocm-gfx803/main/cli/install.sh | sh
gfx803 doctor --strict && gfx803 perf && gfx803 report
```

*For the complete patch-by-patch hardware RCA ledger and from-source build map, see [`docs/GFX803_ENGINEERING_REFERENCE.md`](GFX803_ENGINEERING_REFERENCE.md). For upstream contribution packages targeting [`Schaka/rocm-gfx803`](https://github.com/Schaka/rocm-gfx803), see [`docs/UPSTREAM_PR_PACK.md`](UPSTREAM_PR_PACK.md). Korean edition: [`docs/HOW_WE_HIT_4_33_TFLOPS_ON_RX570.ko.md`](HOW_WE_HIT_4_33_TFLOPS_ON_RX570.ko.md).*
