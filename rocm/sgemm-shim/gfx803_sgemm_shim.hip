// Clean-room, standalone, high-throughput FP32 SGEMM + FP16 HGEMM LD_PRELOAD shim
// for AMD Polaris (gfx803).
//
// Why this exists:
//   ROCm 10.x rocBLAS/Tensile dropped gfx803 FP32 SGEMM assembly kernels, causing Tensile lookup
//   failures or slow fallbacks on Polaris, while stock rocBLAS FP16 HGEMM caps around ~2.9 TFLOPS
//   on RX 570. This standalone MIT-licensed HIP library intercepts FP32 and FP16 calls to:
//     - rocblas_sgemm / rocblas_sgemm_strided_batched
//     - rocblas_hgemm / rocblas_hgemm_strided_batched
//     - rocblas_gemm_ex / rocblas_gemm_strided_batched_ex (f32_r and f16_r with f32/f16 compute)
//   via LD_PRELOAD and dispatches Polaris-tuned GCN4 HIP kernels compiled directly for gfx803,
//   while forwarding all other dtypes (INT8 _int_mm, BF16, FP64, mixed precision, etc.) untouched
//   to the real librocblas.so via dlsym(RTLD_NEXT, ...).
//
//   Optional escape hatch: set GFX803_SHIM_DISABLE_HGEMM=1 to forward FP16 HGEMM calls to
//   stock librocblas.so (default: 0, FP16 interception enabled).
//
// Polaris (gfx803) Microarchitecture Optimizations:
//   1. Full-rate v_mac_f32 (`acc += a * b`) instead of quarter-rate v_fma_f32 (`fmaf`).
//      Both FP32 SGEMM and FP16 HGEMM accumulate in FP32 via v_mac_f32 (0 v_fma_f32).
//   2. 4-tier zero-spill kernel dispatch + deterministic 2-pass Split-K (FP32 and FP16):
//      - Tier 0 (skinny-GEMM / LLM decode GEMV, m <= 16 or n <= 16): canonicalized across all
//        4 transposes & both skinny axes (m <= 16 and n <= 16). Row family (TA_big, e.g. PyTorch
//        F.linear / nn.Linear decode) assigns Wave64 lanes coalesced across K via 16B float4 /
//        uint4 (1024 B/wave-step) with bank staggering, cooperative LDS B-staging for B=5..16,
//        and 6-step Wave64 __shfl_down reduction (~175-193 GB/s on RX 570). Col family (!TA_big,
//        e.g. X @ W NN decode) coalesces 64 lanes along M_big x 4 waves along K + Split-K.
//      - Deterministic 2-Pass Split-K (small M*N < 64 tiles, K >= 1024, batch_count == 1):
//        splits K across slices into a thread/stream-safe lazily allocated FP32 workspace
//        (<= 16 MiB cap), followed by a coalesced vec4 reduction applying alpha/beta & FP16 cast.
//      - Tier 1 (large aligned): 128x128x16 block tile, 8x8 thread micro-tile, 256 threads
//        (4 Wave64s, 2x2 wave tiling), double-buffered 32 KB LDS + explicit 2-stage register
//        double-buffering (`mma_8x8_k16_pipelined` with __builtin_amdgcn_sched_barrier),
//        <=128 VGPRs, 0 spills, 2 waves/SIMD (8 waves/CU), L2 workgroup swizzling.
//        FP16 loads 8 halfs/thread via a single 16B uint4 (`flat_load_dwordx4`) per matrix,
//        converts once on LDS store (`v_cvt_f32_f16`), and runs the exact zero-spill FP32
//        v_mac_f32 inner loop with vectorized 4-half (`uint2`) epilogue stores (~4.13-4.33 TFLOPS).
//      - Tier 2 (small/medium aligned): 64x64x16 block tile, 4x4 thread micro-tile, 256 threads,
//        double-buffered 16 KB LDS + register prefetching, <=48 VGPRs, 0 spills, 4 waves/SIMD.
//      - Tier 3 (generic tail / unaligned): 64x64x16 boundary-guarded kernel with coalesced
//        global loads for all 4 transpose layouts, bank-conflict-free float4 LDS reads, and
//        v_mac_f32. Safely handles arbitrary M/N/K (including K=0), odd strides, and unaligned
//        pointers with zero AMDGPU VM faults.
//   3. L2-bank / GDDR5-channel K-tile staggering (`(bx & 15) * 4` for FP32, `(bx & 15) * 8` for
//      FP16 = 256-byte bank stride) on strided-by-K layouts (`TransA || !TransB`), eliminating
//      power-of-2 channel camping on `NT` (`nn.Linear`, `X @ W^T`) without hurting L2 A-reuse.
//
// Build:
//   make -C rocm/sgemm-shim
// Use:
//   LD_PRELOAD=/path/to/libgfx803_sgemm_shim.so python ...

#include <dlfcn.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {

// ============================================================================
// Common Device Helpers
// ============================================================================

__device__ __forceinline__ void mma_4x4_tile(
    float (&acc)[8][8], int r0, int c0,
    const float4& ra, const float4& rb) {
  acc[r0 + 0][c0 + 0] += ra.x * rb.x; acc[r0 + 0][c0 + 1] += ra.x * rb.y;
  acc[r0 + 0][c0 + 2] += ra.x * rb.z; acc[r0 + 0][c0 + 3] += ra.x * rb.w;
  acc[r0 + 1][c0 + 0] += ra.y * rb.x; acc[r0 + 1][c0 + 1] += ra.y * rb.y;
  acc[r0 + 1][c0 + 2] += ra.y * rb.z; acc[r0 + 1][c0 + 3] += ra.y * rb.w;
  acc[r0 + 2][c0 + 0] += ra.z * rb.x; acc[r0 + 2][c0 + 1] += ra.z * rb.y;
  acc[r0 + 2][c0 + 2] += ra.z * rb.z; acc[r0 + 2][c0 + 3] += ra.z * rb.w;
  acc[r0 + 3][c0 + 0] += ra.w * rb.x; acc[r0 + 3][c0 + 1] += ra.w * rb.y;
  acc[r0 + 3][c0 + 2] += ra.w * rb.z; acc[r0 + 3][c0 + 3] += ra.w * rb.w;
}

__device__ __forceinline__ void mma_8x8_subtiled(
    float (&acc)[8][8],
    const float4& ra0, const float4& ra1,
    const float4& rb0, const float4& rb1) {
  // Ordered as 4x4 sub-tiles (ra0*rb0, ra1*rb0, ra0*rb1, ra1*rb1) to minimize lgkmcnt stalls.
  // Uses `+= a * b` (NOT fmaf) so LLVM emits full-rate GCN4 `v_mac_f32_e32` on gfx803.
  mma_4x4_tile(acc, 0, 0, ra0, rb0);
  mma_4x4_tile(acc, 4, 0, ra1, rb0);
  mma_4x4_tile(acc, 0, 4, ra0, rb1);
  mma_4x4_tile(acc, 4, 4, ra1, rb1);
}

template <bool FullDoubleBuf>
__device__ __forceinline__ void mma_8x8_k16_pipelined(
    float (&acc)[8][8], const float* pAs, const float* pBs, int stride_a, int stride_b) {
  if constexpr (FullDoubleBuf) {
    // Full 2-stage register double-buffering (kk += 2, 0 branch in loop):
    // Overlaps all 4 ds_read_b128 of kk+1 with all 64 v_mac_f32 (256 cycles) of kk,
    // driving RX 570 FP16 to 4.13-4.33 TFLOPS and FP32 to 3.76-4.02 TFLOPS with 0 spills.
    float4 ra0_a = *reinterpret_cast<const float4*>(pAs);
    float4 rb0_a = *reinterpret_cast<const float4*>(pBs);
    float4 ra1_a = *reinterpret_cast<const float4*>(pAs + 32);
    float4 rb1_a = *reinterpret_cast<const float4*>(pBs + 32);
    pAs += stride_a;
    pBs += stride_b;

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
    const float4 ra0_b = *reinterpret_cast<const float4*>(pAs);
    const float4 rb0_b = *reinterpret_cast<const float4*>(pBs);
    const float4 ra1_b = *reinterpret_cast<const float4*>(pAs + 32);
    const float4 rb1_b = *reinterpret_cast<const float4*>(pBs + 32);
    __builtin_amdgcn_sched_barrier(0);
    mma_8x8_subtiled(acc, ra0_a, ra1_a, rb0_a, rb1_a);
    __builtin_amdgcn_sched_barrier(0);
    mma_8x8_subtiled(acc, ra0_b, ra1_b, rb0_b, rb1_b);
  } else {
    // 12-VGPR 2-stage double-buffer (saves 4 VGPRs for FP32 Split-K to stay <= 125 VGPRs, 0 spills)
    float4 ra0_a = *reinterpret_cast<const float4*>(pAs);
    float4 rb0_a = *reinterpret_cast<const float4*>(pBs);
    float4 ra1_a = *reinterpret_cast<const float4*>(pAs + 32);
    float4 rb1 = *reinterpret_cast<const float4*>(pBs + 32);
    pAs += stride_a;
    pBs += stride_b;

#pragma unroll 1
    for (int kk = 0; kk < 14; kk += 2) {
      const float4 ra0_b = *reinterpret_cast<const float4*>(pAs);
      const float4 rb0_b = *reinterpret_cast<const float4*>(pBs);
      const float4 ra1_b = *reinterpret_cast<const float4*>(pAs + 32);
      __builtin_amdgcn_sched_barrier(0);
      mma_8x8_subtiled(acc, ra0_a, ra1_a, rb0_a, rb1);
      __builtin_amdgcn_sched_barrier(0);
      rb1 = *reinterpret_cast<const float4*>(pBs + 32);
      pAs += stride_a;
      pBs += stride_b;
      ra0_a = *reinterpret_cast<const float4*>(pAs);
      rb0_a = *reinterpret_cast<const float4*>(pBs);
      ra1_a = *reinterpret_cast<const float4*>(pAs + 32);
      __builtin_amdgcn_sched_barrier(0);
      mma_8x8_subtiled(acc, ra0_b, ra1_b, rb0_b, rb1);
      __builtin_amdgcn_sched_barrier(0);
      rb1 = *reinterpret_cast<const float4*>(pBs + 32);
      pAs += stride_a;
      pBs += stride_b;
    }
    const float4 ra0_b = *reinterpret_cast<const float4*>(pAs);
    const float4 rb0_b = *reinterpret_cast<const float4*>(pBs);
    const float4 ra1_b = *reinterpret_cast<const float4*>(pAs + 32);
    __builtin_amdgcn_sched_barrier(0);
    mma_8x8_subtiled(acc, ra0_a, ra1_a, rb0_a, rb1);
    __builtin_amdgcn_sched_barrier(0);
    rb1 = *reinterpret_cast<const float4*>(pBs + 32);
    __builtin_amdgcn_sched_barrier(0);
    mma_8x8_subtiled(acc, ra0_b, ra1_b, rb0_b, rb1);
  }
}

__device__ __forceinline__ float4 unpack_half4(uint2 v) {
  __half2 h01, h23;
  memcpy(&h01, &v.x, sizeof(uint32_t));
  memcpy(&h23, &v.y, sizeof(uint32_t));
  const float2 f01 = __half22float2(h01);
  const float2 f23 = __half22float2(h23);
  return make_float4(f01.x, f01.y, f23.x, f23.y);
}

__device__ __forceinline__ uint2 pack_half4(float v0, float v1, float v2, float v3) {
  const __half2 h01 = __floats2half2_rn(v0, v1);
  const __half2 h23 = __floats2half2_rn(v2, v3);
  uint2 out;
  memcpy(&out.x, &h01, sizeof(uint32_t));
  memcpy(&out.y, &h23, sizeof(uint32_t));
  return out;
}

__device__ __forceinline__ float wave64_reduce_sum(float v) {
  v += __shfl_down(v, 32);
  v += __shfl_down(v, 16);
  v += __shfl_down(v, 8);
  v += __shfl_down(v, 4);
  v += __shfl_down(v, 2);
  v += __shfl_down(v, 1);
  return v;
}

__device__ __forceinline__ void mac4(float& dst, const float4& a, const float4& b) {
  dst += a.x * b.x;
  dst += a.y * b.y;
  dst += a.z * b.z;
  dst += a.w * b.w;
}

__device__ __forceinline__ void mac8(
    float& dst, const float4& a0, const float4& a1, const float4& b0, const float4& b1) {
  dst += a0.x * b0.x;
  dst += a0.y * b0.y;
  dst += a0.z * b0.z;
  dst += a0.w * b0.w;
  dst += a1.x * b1.x;
  dst += a1.y * b1.y;
  dst += a1.z * b1.z;
  dst += a1.w * b1.w;
}

// ============================================================================
// Tier 0: Wave64 Skinny-GEMM / GEMV (m <= 16 or n <= 16) — FP32 & FP16
//   Canonicalized so M_big is the large dimension and N_small <= 16:
//   - Row family (TA_big == true): A_big is contiguous along K (covers PyTorch
//     F.linear / nn.Linear decode X[B,K] @ W[O,K]^T -> col-major TA=T, TB=N!).
//     64 lanes coalesced across K using 16B float4 (FP32) / uint4 (FP16) =
//     1024 B/wave-step with L2-bank chunk staggering (blockIdx.x & 3).
//   - Col family (TA_big == false): A_big is contiguous along M_big (covers
//     PyTorch NN decode X[B,K] @ W[K,O] -> col-major TA=N, TB=N!).
//     64 lanes coalesced along M_big x 4 waves along K + optional Split-K.
// ============================================================================

template <bool TB_small, int N_MAX, int ROWS_PER_WAVE, int MIN_BLOCKS = 4>
__global__ __launch_bounds__(256, MIN_BLOCKS) void gfx803_sgemv_row_vec_kernel(
    int m_big, int n_small, int k,
    float alpha,
    const float* __restrict__ A, int lda, int64_t stride_a,
    const float* __restrict__ B, int ldb, int64_t stride_b,
    float beta,
    const float* C, int c_rstride, int c_cstride, int64_t stride_c,
    float* D, int d_rstride, int d_cstride, int64_t stride_d) {
  const int batch = blockIdx.z;
  const float* Ab = A + static_cast<int64_t>(batch) * stride_a;
  const float* Bb = B + static_cast<int64_t>(batch) * stride_b;
  const float* Cb = C ? (C + static_cast<int64_t>(batch) * stride_c) : nullptr;
  float* Db = D + static_cast<int64_t>(batch) * stride_d;

  const int tid = threadIdx.x;
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  const int wave_global = blockIdx.x * 4 + wave_id;
  const int row_base = wave_global * ROWS_PER_WAVE;
  if constexpr (N_MAX < 8) {
    if (row_base >= m_big) return;
  } else {
    if (static_cast<int>(blockIdx.x) * 4 * ROWS_PER_WAVE >= m_big) return;
  }

  const float* row_ptr[ROWS_PER_WAVE];
#pragma unroll
  for (int r = 0; r < ROWS_PER_WAVE; ++r) {
    const int rr = (row_base + r < m_big) ? (row_base + r) : (m_big - 1);
    row_ptr[r] = Ab + static_cast<int64_t>(rr) * lda;
  }

  float acc[ROWS_PER_WAVE][N_MAX];
#pragma unroll
  for (int r = 0; r < ROWS_PER_WAVE; ++r)
#pragma unroll
    for (int j = 0; j < N_MAX; ++j)
      acc[r][j] = 0.0f;

  // For N_MAX >= 8, cooperatively stage B[chunk, 0..n_small-1] in LDS once per workgroup
  // (8 KB for N_MAX=8, 16 KB for N_MAX=16) to eliminate L1D thrashing and cut L2 B-traffic by 4x.
  __shared__ float4 sB[(N_MAX >= 8) ? N_MAX : 1][64];

  // Full 256-float (1024 B = 4 Polaris L2 banks) chunks with bank staggering
  const int num_chunks = k >> 8;
  const int stagger_src = (N_MAX >= 8) ? static_cast<int>(blockIdx.x) : wave_global;
  int chunk = (num_chunks > 1) ? ((stagger_src & 15) % num_chunks) : 0;
  for (int ci = 0; ci < num_chunks; ++ci) {
    const int k_off = (chunk << 8) + (lane << 2);
    float4 a_vec[ROWS_PER_WAVE];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
      a_vec[r] = *reinterpret_cast<const float4*>(row_ptr[r] + k_off);
    }

    if constexpr (N_MAX == 1) {
      float4 b_vec;
      if constexpr (!TB_small) {
        b_vec = *reinterpret_cast<const float4*>(Bb + k_off);
      } else {
        const float* bp = Bb + static_cast<int64_t>(k_off) * ldb;
        const int64_t s1 = static_cast<int64_t>(ldb);
        b_vec = make_float4(bp[0], bp[s1], bp[2 * s1], bp[3 * s1]);
      }
#pragma unroll
      for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        mac4(acc[r][0], a_vec[r], b_vec);
      }
    } else if constexpr (N_MAX >= 8) {
      for (int j = wave_id; j < n_small; j += 4) {
        if constexpr (!TB_small) {
          sB[j][lane] = *reinterpret_cast<const float4*>(Bb + k_off + static_cast<int64_t>(j) * ldb);
        } else {
          const float* bp = Bb + j + static_cast<int64_t>(k_off) * ldb;
          const int64_t s1 = static_cast<int64_t>(ldb);
          sB[j][lane] = make_float4(bp[0], bp[s1], bp[2 * s1], bp[3 * s1]);
        }
      }
      __syncthreads();
#pragma unroll
      for (int j = 0; j < N_MAX; ++j) {
        if (j < n_small) {
          const float4 b_vec = sB[j][lane];
#pragma unroll
          for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            mac4(acc[r][j], a_vec[r], b_vec);
          }
        }
      }
      if (ci + 1 < num_chunks) __syncthreads();
    } else {
#pragma unroll
      for (int j = 0; j < N_MAX; ++j) {
        if (j < n_small) {
          float4 b_vec;
          if constexpr (!TB_small) {
            b_vec = *reinterpret_cast<const float4*>(Bb + k_off + static_cast<int64_t>(j) * ldb);
          } else {
            const float* bp = Bb + j + static_cast<int64_t>(k_off) * ldb;
            const int64_t s1 = static_cast<int64_t>(ldb);
            b_vec = make_float4(bp[0], bp[s1], bp[2 * s1], bp[3 * s1]);
          }
#pragma unroll
          for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            mac4(acc[r][j], a_vec[r], b_vec);
          }
        }
      }
    }

    ++chunk;
    if (chunk == num_chunks) chunk = 0;
  }

  // Vectorized remainder for (k % 256) in multiples of 4
  const int k_rem_off = (num_chunks << 8) + (lane << 2);
  if (k_rem_off + 4 <= k) {
    float4 a_vec[ROWS_PER_WAVE];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
      a_vec[r] = *reinterpret_cast<const float4*>(row_ptr[r] + k_rem_off);
    }
#pragma unroll
    for (int j = 0; j < N_MAX; ++j) {
      if (j < n_small) {
        float4 b_vec;
        if constexpr (!TB_small) {
          b_vec = *reinterpret_cast<const float4*>(Bb + k_rem_off + static_cast<int64_t>(j) * ldb);
        } else {
          const float* bp = Bb + j + static_cast<int64_t>(k_rem_off) * ldb;
          const int64_t s1 = static_cast<int64_t>(ldb);
          b_vec = make_float4(bp[0], bp[s1], bp[2 * s1], bp[3 * s1]);
        }
#pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
          mac4(acc[r][j], a_vec[r], b_vec);
        }
      }
    }
  }

  // Scalar tail for (k % 4)
  const int k_tail = (k & ~3) + lane;
  if (k_tail < k) {
    float a_sc[ROWS_PER_WAVE];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
      a_sc[r] = row_ptr[r][k_tail];
    }
#pragma unroll
    for (int j = 0; j < N_MAX; ++j) {
      if (j < n_small) {
        const float bv = TB_small
            ? Bb[j + static_cast<int64_t>(k_tail) * ldb]
            : Bb[k_tail + static_cast<int64_t>(j) * ldb];
#pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
          acc[r][j] += a_sc[r] * bv;
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < ROWS_PER_WAVE; ++r) {
    const int gm = row_base + r;
    if (gm < m_big) {
#pragma unroll
      for (int j = 0; j < N_MAX; ++j) {
        if (j < n_small) {
          const float sum = wave64_reduce_sum(acc[r][j]);
          if (lane == 0) {
            float out = alpha * sum;
            if (beta != 0.0f && Cb != nullptr) {
              const int64_t ic = static_cast<int64_t>(gm) * c_rstride + static_cast<int64_t>(j) * c_cstride;
              out += beta * Cb[ic];
            }
            const int64_t id = static_cast<int64_t>(gm) * d_rstride + static_cast<int64_t>(j) * d_cstride;
            Db[id] = out;
          }
        }
      }
    }
  }
}

template <bool TB_small, int N_MAX>
__global__ __launch_bounds__(256, 4) void gfx803_sgemv_row_generic_kernel(
    int m_big, int n_small, int k,
    float alpha,
    const float* __restrict__ A, int lda, int64_t stride_a,
    const float* __restrict__ B, int ldb, int64_t stride_b,
    float beta,
    const float* C, int c_rstride, int c_cstride, int64_t stride_c,
    float* D, int d_rstride, int d_cstride, int64_t stride_d) {
  const int batch = blockIdx.z;
  const float* Ab = A + static_cast<int64_t>(batch) * stride_a;
  const float* Bb = B + static_cast<int64_t>(batch) * stride_b;
  const float* Cb = C ? (C + static_cast<int64_t>(batch) * stride_c) : nullptr;
  float* Db = D + static_cast<int64_t>(batch) * stride_d;

  const int tid = threadIdx.x;
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  const int gm = blockIdx.x * 4 + wave_id;
  if (gm >= m_big) return;

  const float* a_row = Ab + static_cast<int64_t>(gm) * lda;
  float acc[N_MAX];
#pragma unroll
  for (int j = 0; j < N_MAX; ++j) acc[j] = 0.0f;

  for (int kk = lane; kk < k; kk += 64) {
    const float av = a_row[kk];
#pragma unroll
    for (int j = 0; j < N_MAX; ++j) {
      if (j < n_small) {
        const float bv = TB_small
            ? Bb[j + static_cast<int64_t>(kk) * ldb]
            : Bb[kk + static_cast<int64_t>(j) * ldb];
        acc[j] += av * bv;
      }
    }
  }

#pragma unroll
  for (int j = 0; j < N_MAX; ++j) {
    if (j < n_small) {
      const float sum = wave64_reduce_sum(acc[j]);
      if (lane == 0) {
        float out = alpha * sum;
        if (beta != 0.0f && Cb != nullptr) {
          const int64_t ic = static_cast<int64_t>(gm) * c_rstride + static_cast<int64_t>(j) * c_cstride;
          out += beta * Cb[ic];
        }
        const int64_t id = static_cast<int64_t>(gm) * d_rstride + static_cast<int64_t>(j) * d_cstride;
        Db[id] = out;
      }
    }
  }
}

template <bool TB_small, int N_MAX, bool IsSplitK>
__global__ __launch_bounds__(256, 4) void gfx803_sgemv_col_kernel(
    int m_big, int n_small, int k,
    float alpha,
    const float* __restrict__ A, int lda, int64_t stride_a,
    const float* __restrict__ B, int ldb, int64_t stride_b,
    float beta,
    const float* C, int c_rstride, int c_cstride, int64_t stride_c,
    float* D, int d_rstride, int d_cstride, int64_t stride_d) {
  const int batch = IsSplitK ? 0 : blockIdx.z;
  const float* Ab = A + static_cast<int64_t>(batch) * stride_a;
  const float* Bb = B + static_cast<int64_t>(batch) * stride_b;
  const float* Cb = (!IsSplitK && C) ? (C + static_cast<int64_t>(batch) * stride_c) : nullptr;
  float* Db = IsSplitK ? D : (D + static_cast<int64_t>(batch) * stride_d);

  const int tid = threadIdx.x;
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  const int gm = blockIdx.x * 64 + lane;
  const bool active = (gm < m_big);

  int k_start = 0;
  int k_end = k;
  if constexpr (IsSplitK) {
    const int s = blockIdx.y;
    const int S = gridDim.y;
    const int base_k = k / S;
    const int rem_k = k % S;
    k_start = s * base_k + min(s, rem_k);
    k_end = k_start + base_k + (s < rem_k ? 1 : 0);
  }

  float acc[N_MAX];
#pragma unroll
  for (int j = 0; j < N_MAX; ++j) acc[j] = 0.0f;

  // 4 waves split [k_start, k_end) in steps of 4; unroll x4 in K for 4x MLP along M_big
  const int64_t lda64 = static_cast<int64_t>(lda);
  const float* ap = Ab + gm;
  int kk = k_start + wave_id * 4;
  const int k_unroll_end = k_end - 3;
  for (; kk < k_unroll_end; kk += 16) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (active) {
      const float* p0 = ap + static_cast<int64_t>(kk) * lda64;
      a0 = p0[0];
      a1 = p0[lda64];
      a2 = p0[2 * lda64];
      a3 = p0[3 * lda64];
    }
#pragma unroll
    for (int j = 0; j < N_MAX; ++j) {
      if (j < n_small) {
        float b0, b1, b2, b3;
        if constexpr (!TB_small) {
          const float* bp = Bb + kk + static_cast<int64_t>(j) * ldb;
          b0 = bp[0]; b1 = bp[1]; b2 = bp[2]; b3 = bp[3];
        } else {
          const int64_t ldb64 = static_cast<int64_t>(ldb);
          const float* bp = Bb + j + static_cast<int64_t>(kk) * ldb64;
          b0 = bp[0]; b1 = bp[ldb64]; b2 = bp[2 * ldb64]; b3 = bp[3 * ldb64];
        }
        acc[j] += a0 * b0;
        acc[j] += a1 * b1;
        acc[j] += a2 * b2;
        acc[j] += a3 * b3;
      }
    }
  }
  // Exact remaining elements for this wave_id (starting at kk)
  for (; kk < k_end; ++kk) {
    if (((kk - k_start) & 15) >= wave_id * 4 && ((kk - k_start) & 15) < wave_id * 4 + 4) {
      const float a0 = active ? ap[static_cast<int64_t>(kk) * lda64] : 0.0f;
#pragma unroll 4
      for (int j = 0; j < N_MAX; ++j) {
        if (j < n_small) {
          const float b0 = TB_small
              ? Bb[j + static_cast<int64_t>(kk) * ldb]
              : Bb[kk + static_cast<int64_t>(j) * ldb];
          acc[j] += a0 * b0;
        }
      }
    }
  }

  __shared__ float smem[4][N_MAX][64];
#pragma unroll
  for (int j = 0; j < N_MAX; ++j) {
    if (j < n_small) {
      smem[wave_id][j][lane] = acc[j];
    }
  }
  __syncthreads();

  if (wave_id == 0 && active) {
#pragma unroll
    for (int j = 0; j < N_MAX; ++j) {
      if (j < n_small) {
        const float sum = smem[0][j][lane] + smem[1][j][lane] + smem[2][j][lane] + smem[3][j][lane];
        if constexpr (IsSplitK) {
          const int64_t slice_elems = static_cast<int64_t>(m_big) * n_small;
          Db[static_cast<int64_t>(blockIdx.y) * slice_elems + gm + static_cast<int64_t>(j) * m_big] = sum;
        } else {
          float out = alpha * sum;
          if (beta != 0.0f && Cb != nullptr) {
            const int64_t ic = static_cast<int64_t>(gm) * c_rstride + static_cast<int64_t>(j) * c_cstride;
            out += beta * Cb[ic];
          }
          const int64_t id = static_cast<int64_t>(gm) * d_rstride + static_cast<int64_t>(j) * d_cstride;
          Db[id] = out;
        }
      }
    }
  }
}

template <bool TB_small, int N_MAX, int ROWS_PER_WAVE, int MIN_BLOCKS = 4>
__global__ __launch_bounds__(256, MIN_BLOCKS) void gfx803_hgemv_row_vec_kernel(
    int m_big, int n_small, int k,
    float alpha,
    const __half* __restrict__ A, int lda, int64_t stride_a,
    const __half* __restrict__ B, int ldb, int64_t stride_b,
    float beta,
    const __half* C, int c_rstride, int c_cstride, int64_t stride_c,
    __half* D, int d_rstride, int d_cstride, int64_t stride_d) {
  const int batch = blockIdx.z;
  const __half* Ab = A + static_cast<int64_t>(batch) * stride_a;
  const __half* Bb = B + static_cast<int64_t>(batch) * stride_b;
  const __half* Cb = C ? (C + static_cast<int64_t>(batch) * stride_c) : nullptr;
  __half* Db = D + static_cast<int64_t>(batch) * stride_d;

  const int tid = threadIdx.x;
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  const int wave_global = blockIdx.x * 4 + wave_id;
  const int row_base = wave_global * ROWS_PER_WAVE;
  if constexpr (N_MAX < 8) {
    if (row_base >= m_big) return;
  } else {
    if (static_cast<int>(blockIdx.x) * 4 * ROWS_PER_WAVE >= m_big) return;
  }

  const __half* row_ptr[ROWS_PER_WAVE];
#pragma unroll
  for (int r = 0; r < ROWS_PER_WAVE; ++r) {
    const int rr = (row_base + r < m_big) ? (row_base + r) : (m_big - 1);
    row_ptr[r] = Ab + static_cast<int64_t>(rr) * lda;
  }

  float acc[ROWS_PER_WAVE][N_MAX];
#pragma unroll
  for (int r = 0; r < ROWS_PER_WAVE; ++r)
#pragma unroll
    for (int j = 0; j < N_MAX; ++j)
      acc[r][j] = 0.0f;

  // Cooperatively stage packed uint4 B[chunk, 0..n_small-1] in LDS for N_MAX >= 8
  __shared__ uint4 sB[(N_MAX >= 8) ? N_MAX : 1][64];

  // Full 512-half (1024 B = 4 Polaris L2 banks) chunks with bank staggering
  const int num_chunks = k >> 9;
  const int stagger_src = (N_MAX >= 8) ? static_cast<int>(blockIdx.x) : wave_global;
  int chunk = (num_chunks > 1) ? ((stagger_src & 15) % num_chunks) : 0;
  for (int ci = 0; ci < num_chunks; ++ci) {
    const int k_off = (chunk << 9) + (lane << 3);
    uint4 rawA[ROWS_PER_WAVE];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
      rawA[r] = *reinterpret_cast<const uint4*>(row_ptr[r] + k_off);
    }

    if constexpr (N_MAX == 1) {
      float4 b0, b1;
      if constexpr (!TB_small) {
        const uint4 rawB = *reinterpret_cast<const uint4*>(Bb + k_off);
        b0 = unpack_half4(make_uint2(rawB.x, rawB.y));
        b1 = unpack_half4(make_uint2(rawB.z, rawB.w));
      } else {
        const int64_t s1 = static_cast<int64_t>(ldb);
        const __half* bp = Bb + static_cast<int64_t>(k_off) * s1;
        b0 = make_float4(__half2float(bp[0]), __half2float(bp[s1]),
                         __half2float(bp[2 * s1]), __half2float(bp[3 * s1]));
        b1 = make_float4(__half2float(bp[4 * s1]), __half2float(bp[5 * s1]),
                         __half2float(bp[6 * s1]), __half2float(bp[7 * s1]));
      }
#pragma unroll
      for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        const float4 a0 = unpack_half4(make_uint2(rawA[r].x, rawA[r].y));
        const float4 a1 = unpack_half4(make_uint2(rawA[r].z, rawA[r].w));
        mac8(acc[r][0], a0, a1, b0, b1);
      }
    } else if constexpr (N_MAX >= 8) {
      for (int j = wave_id; j < n_small; j += 4) {
        if constexpr (!TB_small) {
          sB[j][lane] = *reinterpret_cast<const uint4*>(Bb + k_off + static_cast<int64_t>(j) * ldb);
        } else {
          const int64_t s1 = static_cast<int64_t>(ldb);
          const __half* bp = Bb + j + static_cast<int64_t>(k_off) * s1;
          __half tmp[8] = {bp[0], bp[s1], bp[2 * s1], bp[3 * s1],
                           bp[4 * s1], bp[5 * s1], bp[6 * s1], bp[7 * s1]};
          uint4 packed;
          memcpy(&packed, tmp, sizeof(uint4));
          sB[j][lane] = packed;
        }
      }
      __syncthreads();
      float4 a0[ROWS_PER_WAVE], a1[ROWS_PER_WAVE];
#pragma unroll
      for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        a0[r] = unpack_half4(make_uint2(rawA[r].x, rawA[r].y));
        a1[r] = unpack_half4(make_uint2(rawA[r].z, rawA[r].w));
      }
#pragma unroll
      for (int j = 0; j < N_MAX; ++j) {
        if (j < n_small) {
          const uint4 rawB = sB[j][lane];
          const float4 b0 = unpack_half4(make_uint2(rawB.x, rawB.y));
          const float4 b1 = unpack_half4(make_uint2(rawB.z, rawB.w));
#pragma unroll
          for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            mac8(acc[r][j], a0[r], a1[r], b0, b1);
          }
        }
      }
      if (ci + 1 < num_chunks) __syncthreads();
    } else {
      float4 a0[ROWS_PER_WAVE], a1[ROWS_PER_WAVE];
#pragma unroll
      for (int r = 0; r < ROWS_PER_WAVE; ++r) {
        a0[r] = unpack_half4(make_uint2(rawA[r].x, rawA[r].y));
        a1[r] = unpack_half4(make_uint2(rawA[r].z, rawA[r].w));
      }
#pragma unroll
      for (int j = 0; j < N_MAX; ++j) {
        if (j < n_small) {
          float4 b0, b1;
          if constexpr (!TB_small) {
            const uint4 rawB = *reinterpret_cast<const uint4*>(Bb + k_off + static_cast<int64_t>(j) * ldb);
            b0 = unpack_half4(make_uint2(rawB.x, rawB.y));
            b1 = unpack_half4(make_uint2(rawB.z, rawB.w));
          } else {
            const int64_t s1 = static_cast<int64_t>(ldb);
            const __half* bp = Bb + j + static_cast<int64_t>(k_off) * s1;
            b0 = make_float4(__half2float(bp[0]), __half2float(bp[s1]),
                             __half2float(bp[2 * s1]), __half2float(bp[3 * s1]));
            b1 = make_float4(__half2float(bp[4 * s1]), __half2float(bp[5 * s1]),
                             __half2float(bp[6 * s1]), __half2float(bp[7 * s1]));
          }
#pragma unroll
          for (int r = 0; r < ROWS_PER_WAVE; ++r) {
            mac8(acc[r][j], a0[r], a1[r], b0, b1);
          }
        }
      }
    }

    ++chunk;
    if (chunk == num_chunks) chunk = 0;
  }

  // Vectorized remainder for (k % 512) in multiples of 8
  const int k_rem_off = (num_chunks << 9) + (lane << 3);
  if (k_rem_off + 8 <= k) {
    float4 a0[ROWS_PER_WAVE], a1[ROWS_PER_WAVE];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
      const uint4 rawA = *reinterpret_cast<const uint4*>(row_ptr[r] + k_rem_off);
      a0[r] = unpack_half4(make_uint2(rawA.x, rawA.y));
      a1[r] = unpack_half4(make_uint2(rawA.z, rawA.w));
    }
#pragma unroll
    for (int j = 0; j < N_MAX; ++j) {
      if (j < n_small) {
        float4 b0, b1;
        if constexpr (!TB_small) {
          const uint4 rawB = *reinterpret_cast<const uint4*>(Bb + k_rem_off + static_cast<int64_t>(j) * ldb);
          b0 = unpack_half4(make_uint2(rawB.x, rawB.y));
          b1 = unpack_half4(make_uint2(rawB.z, rawB.w));
        } else {
          const int64_t s1 = static_cast<int64_t>(ldb);
          const __half* bp = Bb + j + static_cast<int64_t>(k_rem_off) * s1;
          b0 = make_float4(__half2float(bp[0]), __half2float(bp[s1]),
                           __half2float(bp[2 * s1]), __half2float(bp[3 * s1]));
          b1 = make_float4(__half2float(bp[4 * s1]), __half2float(bp[5 * s1]),
                           __half2float(bp[6 * s1]), __half2float(bp[7 * s1]));
        }
#pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
          mac8(acc[r][j], a0[r], a1[r], b0, b1);
        }
      }
    }
  }

  // Scalar tail for (k % 8)
  const int k_tail = (k & ~7) + lane;
  if (k_tail < k) {
    float a_sc[ROWS_PER_WAVE];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {
      a_sc[r] = __half2float(row_ptr[r][k_tail]);
    }
#pragma unroll
    for (int j = 0; j < N_MAX; ++j) {
      if (j < n_small) {
        const float bv = __half2float(TB_small
            ? Bb[j + static_cast<int64_t>(k_tail) * ldb]
            : Bb[k_tail + static_cast<int64_t>(j) * ldb]);
#pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {
          acc[r][j] += a_sc[r] * bv;
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < ROWS_PER_WAVE; ++r) {
    const int gm = row_base + r;
    if (gm < m_big) {
#pragma unroll
      for (int j = 0; j < N_MAX; ++j) {
        if (j < n_small) {
          const float sum = wave64_reduce_sum(acc[r][j]);
          if (lane == 0) {
            float out = alpha * sum;
            if (beta != 0.0f && Cb != nullptr) {
              const int64_t ic = static_cast<int64_t>(gm) * c_rstride + static_cast<int64_t>(j) * c_cstride;
              out += beta * __half2float(Cb[ic]);
            }
            const int64_t id = static_cast<int64_t>(gm) * d_rstride + static_cast<int64_t>(j) * d_cstride;
            Db[id] = __float2half(out);
          }
        }
      }
    }
  }
}

template <bool TB_small, int N_MAX>
__global__ __launch_bounds__(256, 4) void gfx803_hgemv_row_generic_kernel(
    int m_big, int n_small, int k,
    float alpha,
    const __half* __restrict__ A, int lda, int64_t stride_a,
    const __half* __restrict__ B, int ldb, int64_t stride_b,
    float beta,
    const __half* C, int c_rstride, int c_cstride, int64_t stride_c,
    __half* D, int d_rstride, int d_cstride, int64_t stride_d) {
  const int batch = blockIdx.z;
  const __half* Ab = A + static_cast<int64_t>(batch) * stride_a;
  const __half* Bb = B + static_cast<int64_t>(batch) * stride_b;
  const __half* Cb = C ? (C + static_cast<int64_t>(batch) * stride_c) : nullptr;
  __half* Db = D + static_cast<int64_t>(batch) * stride_d;

  const int tid = threadIdx.x;
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  const int gm = blockIdx.x * 4 + wave_id;
  if (gm >= m_big) return;

  const __half* a_row = Ab + static_cast<int64_t>(gm) * lda;
  float acc[N_MAX];
#pragma unroll
  for (int j = 0; j < N_MAX; ++j) acc[j] = 0.0f;

  for (int kk = lane; kk < k; kk += 64) {
    const float av = __half2float(a_row[kk]);
#pragma unroll
    for (int j = 0; j < N_MAX; ++j) {
      if (j < n_small) {
        const float bv = __half2float(TB_small
            ? Bb[j + static_cast<int64_t>(kk) * ldb]
            : Bb[kk + static_cast<int64_t>(j) * ldb]);
        acc[j] += av * bv;
      }
    }
  }

#pragma unroll
  for (int j = 0; j < N_MAX; ++j) {
    if (j < n_small) {
      const float sum = wave64_reduce_sum(acc[j]);
      if (lane == 0) {
        float out = alpha * sum;
        if (beta != 0.0f && Cb != nullptr) {
          const int64_t ic = static_cast<int64_t>(gm) * c_rstride + static_cast<int64_t>(j) * c_cstride;
          out += beta * __half2float(Cb[ic]);
        }
        const int64_t id = static_cast<int64_t>(gm) * d_rstride + static_cast<int64_t>(j) * d_cstride;
        Db[id] = __float2half(out);
      }
    }
  }
}

template <bool TB_small, int N_MAX, bool IsSplitK>
__global__ __launch_bounds__(256, 4) void gfx803_hgemv_col_kernel(
    int m_big, int n_small, int k,
    float alpha,
    const __half* __restrict__ A, int lda, int64_t stride_a,
    const __half* __restrict__ B, int ldb, int64_t stride_b,
    float beta,
    const __half* C, int c_rstride, int c_cstride, int64_t stride_c,
    __half* D, int d_rstride, int d_cstride, int64_t stride_d) {
  const int batch = IsSplitK ? 0 : blockIdx.z;
  const __half* Ab = A + static_cast<int64_t>(batch) * stride_a;
  const __half* Bb = B + static_cast<int64_t>(batch) * stride_b;
  const __half* Cb = (!IsSplitK && C) ? (C + static_cast<int64_t>(batch) * stride_c) : nullptr;
  __half* Db = IsSplitK ? nullptr : (D + static_cast<int64_t>(batch) * stride_d);
  float* P = IsSplitK ? reinterpret_cast<float*>(D) : nullptr;

  const int tid = threadIdx.x;
  const int wave_id = tid >> 6;
  const int lane = tid & 63;
  const int gm = blockIdx.x * 64 + lane;
  const bool active = (gm < m_big);

  int k_start = 0;
  int k_end = k;
  if constexpr (IsSplitK) {
    const int s = blockIdx.y;
    const int S = gridDim.y;
    const int base_k = k / S;
    const int rem_k = k % S;
    k_start = s * base_k + min(s, rem_k);
    k_end = k_start + base_k + (s < rem_k ? 1 : 0);
  }

  float acc[N_MAX];
#pragma unroll
  for (int j = 0; j < N_MAX; ++j) acc[j] = 0.0f;

  const int64_t lda64 = static_cast<int64_t>(lda);
  const __half* ap = Ab + gm;
  int kk = k_start + wave_id * 4;
  const int k_unroll_end = k_end - 3;
  for (; kk < k_unroll_end; kk += 16) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (active) {
      const __half* p0 = ap + static_cast<int64_t>(kk) * lda64;
      a0 = __half2float(p0[0]);
      a1 = __half2float(p0[lda64]);
      a2 = __half2float(p0[2 * lda64]);
      a3 = __half2float(p0[3 * lda64]);
    }
#pragma unroll
    for (int j = 0; j < N_MAX; ++j) {
      if (j < n_small) {
        float b0, b1, b2, b3;
        if constexpr (!TB_small) {
          const __half* bp = Bb + kk + static_cast<int64_t>(j) * ldb;
          b0 = __half2float(bp[0]); b1 = __half2float(bp[1]);
          b2 = __half2float(bp[2]); b3 = __half2float(bp[3]);
        } else {
          const int64_t ldb64 = static_cast<int64_t>(ldb);
          const __half* bp = Bb + j + static_cast<int64_t>(kk) * ldb64;
          b0 = __half2float(bp[0]); b1 = __half2float(bp[ldb64]);
          b2 = __half2float(bp[2 * ldb64]); b3 = __half2float(bp[3 * ldb64]);
        }
        acc[j] += a0 * b0;
        acc[j] += a1 * b1;
        acc[j] += a2 * b2;
        acc[j] += a3 * b3;
      }
    }
  }
  for (; kk < k_end; ++kk) {
    if (((kk - k_start) & 15) >= wave_id * 4 && ((kk - k_start) & 15) < wave_id * 4 + 4) {
      const float a0 = active ? __half2float(ap[static_cast<int64_t>(kk) * lda64]) : 0.0f;
#pragma unroll 4
      for (int j = 0; j < N_MAX; ++j) {
        if (j < n_small) {
          const float b0 = __half2float(TB_small
              ? Bb[j + static_cast<int64_t>(kk) * ldb]
              : Bb[kk + static_cast<int64_t>(j) * ldb]);
          acc[j] += a0 * b0;
        }
      }
    }
  }

  __shared__ float smem[4][N_MAX][64];
#pragma unroll
  for (int j = 0; j < N_MAX; ++j) {
    if (j < n_small) {
      smem[wave_id][j][lane] = acc[j];
    }
  }
  __syncthreads();

  if (wave_id == 0 && active) {
#pragma unroll
    for (int j = 0; j < N_MAX; ++j) {
      if (j < n_small) {
        const float sum = smem[0][j][lane] + smem[1][j][lane] + smem[2][j][lane] + smem[3][j][lane];
        if constexpr (IsSplitK) {
          const int64_t slice_elems = static_cast<int64_t>(m_big) * n_small;
          P[static_cast<int64_t>(blockIdx.y) * slice_elems + gm + static_cast<int64_t>(j) * m_big] = sum;
        } else {
          float out = alpha * sum;
          if (beta != 0.0f && Cb != nullptr) {
            const int64_t ic = static_cast<int64_t>(gm) * c_rstride + static_cast<int64_t>(j) * c_cstride;
            out += beta * __half2float(Cb[ic]);
          }
          const int64_t id = static_cast<int64_t>(gm) * d_rstride + static_cast<int64_t>(j) * d_cstride;
          Db[id] = __float2half(out);
        }
      }
    }
  }
}

// ============================================================================
// Deterministic 2-Pass Split-K Reduction Kernels
// ============================================================================

template <bool IsFP16>
__global__ __launch_bounds__(256, 4) void gfx803_splitk_reduce_vec4_kernel(
    int m, int n, int split_k,
    float alpha,
    const float* __restrict__ partial,
    float beta,
    const void* C, int ldc,
    void* D, int ldd) {
  const int m4 = m >> 2;
  const int total_vec4 = m4 * n;
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= total_vec4) return;

  const int col = idx / m4;
  const int row4 = (idx - col * m4) << 2;
  const int64_t slice_stride = static_cast<int64_t>(m) * n;
  const float* p = partial + row4 + static_cast<int64_t>(col) * m;

  float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int s = 0; s < split_k; ++s) {
    const float4 v = *reinterpret_cast<const float4*>(p + static_cast<int64_t>(s) * slice_stride);
    sum.x += v.x;
    sum.y += v.y;
    sum.z += v.z;
    sum.w += v.w;
  }

  float o0 = alpha * sum.x;
  float o1 = alpha * sum.y;
  float o2 = alpha * sum.z;
  float o3 = alpha * sum.w;

  if constexpr (!IsFP16) {
    if (beta != 0.0f && C != nullptr) {
      const float* Cf = static_cast<const float*>(C);
      const float4 cv = *reinterpret_cast<const float4*>(Cf + row4 + static_cast<int64_t>(col) * ldc);
      o0 += beta * cv.x;
      o1 += beta * cv.y;
      o2 += beta * cv.z;
      o3 += beta * cv.w;
    }
    float* Df = static_cast<float*>(D);
    *reinterpret_cast<float4*>(Df + row4 + static_cast<int64_t>(col) * ldd) = make_float4(o0, o1, o2, o3);
  } else {
    if (beta != 0.0f && C != nullptr) {
      const __half* Ch = static_cast<const __half*>(C);
      const float4 cv = unpack_half4(*reinterpret_cast<const uint2*>(Ch + row4 + static_cast<int64_t>(col) * ldc));
      o0 += beta * cv.x;
      o1 += beta * cv.y;
      o2 += beta * cv.z;
      o3 += beta * cv.w;
    }
    __half* Dh = static_cast<__half*>(D);
    *reinterpret_cast<uint2*>(Dh + row4 + static_cast<int64_t>(col) * ldd) = pack_half4(o0, o1, o2, o3);
  }
}

template <bool IsFP16>
__global__ __launch_bounds__(256, 4) void gfx803_splitk_reduce_strided_kernel(
    int m_big, int n_small, int split_k,
    float alpha,
    const float* __restrict__ partial,
    float beta,
    const void* C, int c_rstride, int c_cstride,
    void* D, int d_rstride, int d_cstride) {
  const int gm = blockIdx.x * 256 + threadIdx.x;
  const int gn = blockIdx.y;
  if (gm >= m_big || gn >= n_small) return;

  const int64_t slice_stride = static_cast<int64_t>(m_big) * n_small;
  const float* p = partial + gm + static_cast<int64_t>(gn) * m_big;
  float sum = 0.0f;
  for (int s = 0; s < split_k; ++s) {
    sum += p[static_cast<int64_t>(s) * slice_stride];
  }

  float out = alpha * sum;
  const int64_t id = static_cast<int64_t>(gm) * d_rstride + static_cast<int64_t>(gn) * d_cstride;
  if constexpr (!IsFP16) {
    if (beta != 0.0f && C != nullptr) {
      const int64_t ic = static_cast<int64_t>(gm) * c_rstride + static_cast<int64_t>(gn) * c_cstride;
      out += beta * static_cast<const float*>(C)[ic];
    }
    static_cast<float*>(D)[id] = out;
  } else {
    if (beta != 0.0f && C != nullptr) {
      const int64_t ic = static_cast<int64_t>(gm) * c_rstride + static_cast<int64_t>(gn) * c_cstride;
      out += beta * __half2float(static_cast<const __half*>(C)[ic]);
    }
    static_cast<__half*>(D)[id] = __float2half(out);
  }
}

// ============================================================================
// FP32 SGEMM — Tier 1: Aligned 128x128x16 Double-Buffered Fast Kernel
//   - Exact 32 KB LDS (2 blocks/CU = 8 waves/CU = 2 waves/SIMD on Polaris)
//   - ~108 VGPRs, 0 spills, 1 __syncthreads() per K-tile
//   - Full float4 global loads & stores + bank-conflict-free ds_read_b128
//   - L2 workgroup swizzling (SWIZZLE_M = 8) + 256B L2-bank K-tile staggering
// ============================================================================
template <bool TransA, bool TransB, bool IsSplitK = false>
__global__ __launch_bounds__(256, 2) void gfx803_sgemm_128x128_fast_kernel(
    int m, int n, int k,
    float alpha,
    const float* __restrict__ A, int lda, int64_t stride_a,
    const float* __restrict__ B, int ldb, int64_t stride_b,
    float beta,
    const float* C, int ldc, int64_t stride_c,
    float* D, int ldd, int64_t stride_d) {
  constexpr int BM = 128;
  constexpr int BN = 128;
  constexpr int BK = 16;
  constexpr int SWIZZLE_M = 8;

  const int batch = IsSplitK ? 0 : blockIdx.z;
  const float* Ab = A + static_cast<int64_t>(batch) * stride_a;
  const float* Bb = B + static_cast<int64_t>(batch) * stride_b;
  const float* Cb = (!IsSplitK && C) ? (C + static_cast<int64_t>(batch) * stride_c) : nullptr;
  float* Db = IsSplitK
      ? (D + static_cast<int64_t>(blockIdx.z) * (static_cast<int64_t>(m) * n))
      : (D + static_cast<int64_t>(batch) * stride_d);

  // L2 cache-friendly workgroup swizzling across M strips of SWIZZLE_M
  const int grid_m = gridDim.x;
  const int grid_n = gridDim.y;
  const int linear = blockIdx.y * grid_m + blockIdx.x;
  const int tiles_per_group = SWIZZLE_M * grid_n;
  const int group_id = linear / tiles_per_group;
  const int first_m = group_id * SWIZZLE_M;
  const int group_m = min(grid_m - first_m, SWIZZLE_M);
  const int in_group = linear - group_id * tiles_per_group;
  const int bx = first_m + (in_group % group_m);
  const int by = in_group / group_m;

  const int block_m = bx * BM;
  const int block_n = by * BN;

  // 4 Wave64s arranged 2x2 (each wave owns a 64x64 tile; 8x8 lanes, each lane owns 2x2 of 4x4)
  const int tid = threadIdx.x;
  const int wave_id = tid >> 6;
  const int lane_id = tid & 63;
  // Pack (out_m0, out_n0) into 1 VGPR and precompute flat LDS write offsets to keep VGPRs <= 125 (0 spills!)
  const int out_mn = ((wave_id & 1) * 64 + (lane_id & 7) * 4) |
                     (((wave_id >> 1) * 64 + (lane_id >> 3) * 4) << 8);

  // Double-buffered LDS: 2 * 16 * 128 * 4 * 2 = 32,768 bytes exact (2 blocks/CU)
  __shared__ float As[2][BK][BM];
  __shared__ float Bs[2][BK][BN];

  // Coalesced float4 load coordinates along each matrix's contiguous dimension:
  //   !TransA: 32 float4 along M, 16 along K (2 loads/thread, +8 in K)
  //    TransA:  4 float4 along K (64B cacheline), 128 along M (2 loads/thread, +64 in M)
  //   !TransB:  4 float4 along K (64B cacheline), 128 along N (2 loads/thread, +64 in N)
  //    TransB: 32 float4 along N, 16 along K (2 loads/thread, +8 in K)
  const int a_m0 = TransA ? (tid >> 2) : ((tid & 31) * 4);
  const int a_k  = TransA ? ((tid & 3) * 4) : (tid >> 5);
  const int b_n0 = TransB ? ((tid & 31) * 4) : (tid >> 2);
  const int b_k  = TransB ? (tid >> 5) : ((tid & 3) * 4);
  const int lds_a_off = a_k * BM + a_m0;
  const int lds_b_off = b_k * BN + b_n0;

  const float* ptrA = TransA
      ? (Ab + static_cast<int64_t>(a_k) + static_cast<int64_t>(block_m + a_m0) * lda)
      : (Ab + static_cast<int64_t>(block_m + a_m0) + static_cast<int64_t>(a_k) * lda);
  const int64_t deltaA = TransA ? (static_cast<int64_t>(64) * lda) : (static_cast<int64_t>(8) * lda);

  const float* ptrB = TransB
      ? (Bb + static_cast<int64_t>(block_n + b_n0) + static_cast<int64_t>(b_k) * ldb)
      : (Bb + static_cast<int64_t>(b_k) + static_cast<int64_t>(block_n + b_n0) * ldb);
  const int64_t deltaB = TransB ? (static_cast<int64_t>(8) * ldb) : (static_cast<int64_t>(64) * ldb);

  const int64_t stepA = TransA ? BK : static_cast<int64_t>(BK) * lda;
  const int64_t stepB = TransB ? static_cast<int64_t>(BK) * ldb : BK;

  auto storeAs = [&](int buf, float4 v0, float4 v1) {
    float* dst = &As[buf][0][0] + lds_a_off;
    if constexpr (!TransA) {
      *reinterpret_cast<float4*>(dst) = v0;
      *reinterpret_cast<float4*>(dst + 8 * BM) = v1;
    } else {
      dst[0 * BM] = v0.x;
      dst[1 * BM] = v0.y;
      dst[2 * BM] = v0.z;
      dst[3 * BM] = v0.w;
      dst[0 * BM + 64] = v1.x;
      dst[1 * BM + 64] = v1.y;
      dst[2 * BM + 64] = v1.z;
      dst[3 * BM + 64] = v1.w;
    }
  };
  auto storeBs = [&](int buf, float4 v0, float4 v1) {
    float* dst = &Bs[buf][0][0] + lds_b_off;
    if constexpr (TransB) {
      *reinterpret_cast<float4*>(dst) = v0;
      *reinterpret_cast<float4*>(dst + 8 * BN) = v1;
    } else {
      dst[0 * BN] = v0.x;
      dst[1 * BN] = v0.y;
      dst[2 * BN] = v0.z;
      dst[3 * BN] = v0.w;
      dst[0 * BN + 64] = v1.x;
      dst[1 * BN + 64] = v1.y;
      dst[2 * BN + 64] = v1.z;
      dst[3 * BN + 64] = v1.w;
    }
  };

  float acc[8][8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j)
      acc[i][j] = 0.0f;

  // Stagger starting K-tile across 256B Polaris L2 banks / GDDR5 channels (4 tiles = 64 floats = 256B)
  // for strided-by-K layouts (TransA || !TransB) while preserving L2 A-reuse across matching bx.
  const int total_tiles = k / BK;
  int tile_start = 0;
  int num_tiles = total_tiles;
  if constexpr (IsSplitK) {
    const int s = blockIdx.z;
    const int S = gridDim.z;
    const int base_t = total_tiles / S;
    const int rem_t = total_tiles % S;
    tile_start = s * base_t + min(s, rem_t);
    num_tiles = base_t + (s < rem_t ? 1 : 0);
  }
  int cur_tile = 0;
  if constexpr (TransA || !TransB) {
    const int stagger_id = IsSplitK ? ((bx + static_cast<int>(blockIdx.z)) & 15) : (bx & 15);
    cur_tile = (stagger_id * 4) % num_tiles;
  }
  const int64_t wrapA = static_cast<int64_t>(num_tiles - 1) * stepA;
  const int64_t wrapB = static_cast<int64_t>(num_tiles - 1) * stepB;
  ptrA += static_cast<int64_t>(tile_start + cur_tile) * stepA;
  ptrB += static_cast<int64_t>(tile_start + cur_tile) * stepB;

  // Prologue: load first BK tile into LDS buffer 0
  float4 pA0 = *reinterpret_cast<const float4*>(ptrA);
  float4 pA1 = *reinterpret_cast<const float4*>(ptrA + deltaA);
  float4 pB0 = *reinterpret_cast<const float4*>(ptrB);
  float4 pB1 = *reinterpret_cast<const float4*>(ptrB + deltaB);
  storeAs(0, pA0, pA1);
  storeBs(0, pB0, pB1);
  __syncthreads();

  int buf = 0;
  for (int tile = 0; tile < num_tiles; ++tile) {
    // Issue global prefetches for next K-tile to overlap with 1024 FMAs below
    if (tile + 1 < num_tiles) {
      if constexpr (TransA || !TransB) {
        ++cur_tile;
        if (cur_tile == num_tiles) {
          cur_tile = 0;
          ptrA -= wrapA;
          ptrB -= wrapB;
        } else {
          ptrA += stepA;
          ptrB += stepB;
        }
      } else {
        ptrA += stepA;
        ptrB += stepB;
      }
      pA0 = *reinterpret_cast<const float4*>(ptrA);
      pA1 = *reinterpret_cast<const float4*>(ptrA + deltaA);
      pB0 = *reinterpret_cast<const float4*>(ptrB);
      pB1 = *reinterpret_cast<const float4*>(ptrB + deltaB);
    }

    const float* pAs = &As[buf][0][out_mn & 0xFF];
    const float* pBs = &Bs[buf][0][out_mn >> 8];
    mma_8x8_k16_pipelined<!IsSplitK>(acc, pAs, pBs, BM, BN);

    if (tile + 1 < num_tiles) {
      const int next_buf = buf ^ 1;
      storeAs(next_buf, pA0, pA1);
      storeBs(next_buf, pB0, pB1);
      __syncthreads();
      buf = next_buf;
    }
  }

  const int out_m0 = out_mn & 0xFF;
  const int out_n0 = out_mn >> 8;

  // Vectorized float4 epilogue along M (contiguous in column-major D)
  auto store_col4 = [&](int col, int row4, float v0, float v1, float v2, float v3) {
    if constexpr (IsSplitK) {
      const int64_t idx_d = static_cast<int64_t>(block_m + row4) + static_cast<int64_t>(block_n + col) * m;
      *reinterpret_cast<float4*>(Db + idx_d) = make_float4(v0, v1, v2, v3);
    } else {
      const int64_t idx_d = static_cast<int64_t>(block_m + row4) + static_cast<int64_t>(block_n + col) * ldd;
      float4 out = make_float4(alpha * v0, alpha * v1, alpha * v2, alpha * v3);
      if (beta != 0.0f && Cb != nullptr) {
        const int64_t idx_c = static_cast<int64_t>(block_m + row4) + static_cast<int64_t>(block_n + col) * ldc;
        const float4 cv = *reinterpret_cast<const float4*>(Cb + idx_c);
        out.x += beta * cv.x;
        out.y += beta * cv.y;
        out.z += beta * cv.z;
        out.w += beta * cv.w;
      }
      *reinterpret_cast<float4*>(Db + idx_d) = out;
    }
  };

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    store_col4(out_n0 + j, out_m0,      acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
    store_col4(out_n0 + j, out_m0 + 32, acc[4][j], acc[5][j], acc[6][j], acc[7][j]);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    store_col4(out_n0 + 32 + j, out_m0,      acc[0][j + 4], acc[1][j + 4], acc[2][j + 4], acc[3][j + 4]);
    store_col4(out_n0 + 32 + j, out_m0 + 32, acc[4][j + 4], acc[5][j + 4], acc[6][j + 4], acc[7][j + 4]);
  }
}

// ============================================================================
// FP32 SGEMM — Tier 2: Aligned 64x64x16 Double-Buffered Fast Kernel
//   - Exact 16 KB LDS, ~44 VGPRs, 0 spills, 4 waves/SIMD (16 waves/CU)
//   - Saturates all 32 CUs on small/medium aligned shapes (256..768, batched)
// ============================================================================
template <bool TransA, bool TransB, bool IsSplitK = false>
__global__ __launch_bounds__(256, 4) void gfx803_sgemm_64x64_fast_kernel(
    int m, int n, int k,
    float alpha,
    const float* __restrict__ A, int lda, int64_t stride_a,
    const float* __restrict__ B, int ldb, int64_t stride_b,
    float beta,
    const float* C, int ldc, int64_t stride_c,
    float* D, int ldd, int64_t stride_d) {
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int BK = 16;

  const int batch = IsSplitK ? 0 : blockIdx.z;
  const float* Ab = A + static_cast<int64_t>(batch) * stride_a;
  const float* Bb = B + static_cast<int64_t>(batch) * stride_b;
  const float* Cb = (!IsSplitK && C) ? (C + static_cast<int64_t>(batch) * stride_c) : nullptr;
  float* Db = IsSplitK
      ? (D + static_cast<int64_t>(blockIdx.z) * (static_cast<int64_t>(m) * n))
      : (D + static_cast<int64_t>(batch) * stride_d);

  const int block_m = blockIdx.x * BM;
  const int block_n = blockIdx.y * BN;

  const int tid = threadIdx.x;
  const int wave_id = tid >> 6;
  const int lane_id = tid & 63;
  const int out_m = (wave_id & 1) * 32 + (lane_id & 7) * 4;
  const int out_n = (wave_id >> 1) * 32 + (lane_id >> 3) * 4;

  __shared__ float As[2][BK][BM];
  __shared__ float Bs[2][BK][BN];

  const int a_m = TransA ? (tid >> 2) : ((tid & 15) * 4);
  const int a_k = TransA ? ((tid & 3) * 4) : (tid >> 4);
  const int b_n = TransB ? ((tid & 15) * 4) : (tid >> 2);
  const int b_k = TransB ? (tid >> 4) : ((tid & 3) * 4);

  const float* ptrA = TransA
      ? (Ab + static_cast<int64_t>(a_k) + static_cast<int64_t>(block_m + a_m) * lda)
      : (Ab + static_cast<int64_t>(block_m + a_m) + static_cast<int64_t>(a_k) * lda);
  const float* ptrB = TransB
      ? (Bb + static_cast<int64_t>(block_n + b_n) + static_cast<int64_t>(b_k) * ldb)
      : (Bb + static_cast<int64_t>(b_k) + static_cast<int64_t>(block_n + b_n) * ldb);

  const int64_t stepA = TransA ? BK : static_cast<int64_t>(BK) * lda;
  const int64_t stepB = TransB ? static_cast<int64_t>(BK) * ldb : BK;

  auto storeAs = [&](int buf, float4 v) {
    if constexpr (!TransA) {
      *reinterpret_cast<float4*>(&As[buf][a_k][a_m]) = v;
    } else {
      As[buf][a_k + 0][a_m] = v.x;
      As[buf][a_k + 1][a_m] = v.y;
      As[buf][a_k + 2][a_m] = v.z;
      As[buf][a_k + 3][a_m] = v.w;
    }
  };
  auto storeBs = [&](int buf, float4 v) {
    if constexpr (TransB) {
      *reinterpret_cast<float4*>(&Bs[buf][b_k][b_n]) = v;
    } else {
      Bs[buf][b_k + 0][b_n] = v.x;
      Bs[buf][b_k + 1][b_n] = v.y;
      Bs[buf][b_k + 2][b_n] = v.z;
      Bs[buf][b_k + 3][b_n] = v.w;
    }
  };

  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[i][j] = 0.0f;

  const int total_tiles = k / BK;
  int tile_start = 0;
  int num_tiles = total_tiles;
  if constexpr (IsSplitK) {
    const int s = blockIdx.z;
    const int S = gridDim.z;
    const int base_t = total_tiles / S;
    const int rem_t = total_tiles % S;
    tile_start = s * base_t + min(s, rem_t);
    num_tiles = base_t + (s < rem_t ? 1 : 0);
  }
  int cur_tile = 0;
  if constexpr (TransA || !TransB) {
    const int stagger_id = IsSplitK ? ((static_cast<int>(blockIdx.x) + static_cast<int>(blockIdx.z)) & 15)
                                    : (static_cast<int>(blockIdx.x) & 15);
    cur_tile = (stagger_id * 4) % num_tiles;
  }
  const int64_t wrapA = static_cast<int64_t>(num_tiles - 1) * stepA;
  const int64_t wrapB = static_cast<int64_t>(num_tiles - 1) * stepB;
  ptrA += static_cast<int64_t>(tile_start + cur_tile) * stepA;
  ptrB += static_cast<int64_t>(tile_start + cur_tile) * stepB;

  float4 pA = *reinterpret_cast<const float4*>(ptrA);
  float4 pB = *reinterpret_cast<const float4*>(ptrB);
  storeAs(0, pA);
  storeBs(0, pB);
  __syncthreads();

  int buf = 0;
  for (int tile = 0; tile < num_tiles; ++tile) {
    if (tile + 1 < num_tiles) {
      if constexpr (TransA || !TransB) {
        ++cur_tile;
        if (cur_tile == num_tiles) {
          cur_tile = 0;
          ptrA -= wrapA;
          ptrB -= wrapB;
        } else {
          ptrA += stepA;
          ptrB += stepB;
        }
      } else {
        ptrA += stepA;
        ptrB += stepB;
      }
      pA = *reinterpret_cast<const float4*>(ptrA);
      pB = *reinterpret_cast<const float4*>(ptrB);
    }

    const float* pAs = &As[buf][0][out_m];
    const float* pBs = &Bs[buf][0][out_n];

#pragma unroll 1
    for (int kk = 0; kk < BK; ++kk) {
      const float4 ra = *reinterpret_cast<const float4*>(pAs);
      const float4 rb = *reinterpret_cast<const float4*>(pBs);
      pAs += BM;
      pBs += BN;
      acc[0][0] += ra.x * rb.x; acc[0][1] += ra.x * rb.y; acc[0][2] += ra.x * rb.z; acc[0][3] += ra.x * rb.w;
      acc[1][0] += ra.y * rb.x; acc[1][1] += ra.y * rb.y; acc[1][2] += ra.y * rb.z; acc[1][3] += ra.y * rb.w;
      acc[2][0] += ra.z * rb.x; acc[2][1] += ra.z * rb.y; acc[2][2] += ra.z * rb.z; acc[2][3] += ra.z * rb.w;
      acc[3][0] += ra.w * rb.x; acc[3][1] += ra.w * rb.y; acc[3][2] += ra.w * rb.z; acc[3][3] += ra.w * rb.w;
    }

    if (tile + 1 < num_tiles) {
      const int next_buf = buf ^ 1;
      storeAs(next_buf, pA);
      storeBs(next_buf, pB);
      __syncthreads();
      buf = next_buf;
    }
  }

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if constexpr (IsSplitK) {
      const int64_t idx_d = static_cast<int64_t>(block_m + out_m) + static_cast<int64_t>(block_n + out_n + j) * m;
      *reinterpret_cast<float4*>(Db + idx_d) = make_float4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
    } else {
      const int64_t idx_d = static_cast<int64_t>(block_m + out_m) + static_cast<int64_t>(block_n + out_n + j) * ldd;
      float4 out = make_float4(alpha * acc[0][j], alpha * acc[1][j], alpha * acc[2][j], alpha * acc[3][j]);
      if (beta != 0.0f && Cb != nullptr) {
        const int64_t idx_c = static_cast<int64_t>(block_m + out_m) + static_cast<int64_t>(block_n + out_n + j) * ldc;
        const float4 cv = *reinterpret_cast<const float4*>(Cb + idx_c);
        out.x += beta * cv.x;
        out.y += beta * cv.y;
        out.z += beta * cv.z;
        out.w += beta * cv.w;
      }
      *reinterpret_cast<float4*>(Db + idx_d) = out;
    }
  }
}

// ============================================================================
// FP32 SGEMM — Tier 3: Generic Boundary-Guarded 64x64x16 Kernel
// ============================================================================
template <bool TransA, bool TransB>
__global__ __launch_bounds__(256, 4) void gfx803_sgemm_generic_kernel(
    int m, int n, int k,
    float alpha,
    const float* __restrict__ A, int lda, int64_t stride_a,
    const float* __restrict__ B, int ldb, int64_t stride_b,
    float beta,
    const float* C, int ldc, int64_t stride_c,
    float* D, int ldd, int64_t stride_d) {
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int BK = 16;
  constexpr int AS_STRIDE = BM + 4;
  constexpr int BS_STRIDE = BN + 4;

  const int batch = blockIdx.z;
  const float* Ab = A + static_cast<int64_t>(batch) * stride_a;
  const float* Bb = B + static_cast<int64_t>(batch) * stride_b;
  const float* Cb = C ? (C + static_cast<int64_t>(batch) * stride_c) : nullptr;
  float* Db = D + static_cast<int64_t>(batch) * stride_d;

  __shared__ float As[BK][AS_STRIDE];
  __shared__ float Bs[BK][BS_STRIDE];

  const int tid = threadIdx.x;
  const int wave_id = tid >> 6;
  const int lane_id = tid & 63;
  const int out_m = (wave_id & 1) * 32 + (lane_id & 7) * 4;
  const int out_n = (wave_id >> 1) * 32 + (lane_id >> 3) * 4;

  const int block_m = blockIdx.x * BM;
  const int block_n = blockIdx.y * BN;

  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[i][j] = 0.0f;

  const int a_m_base = TransA ? (tid >> 4) : (tid & 63);
  const int a_k_base = TransA ? (tid & 15) : ((tid >> 6) * 4);
  const int b_n_base = TransB ? (tid & 63) : (tid >> 4);
  const int b_k_base = TransB ? ((tid >> 6) * 4) : (tid & 15);

  for (int kb = 0; kb < k; kb += BK) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int lm = TransA ? (a_m_base + s * 16) : a_m_base;
      const int lk = TransA ? a_k_base : (a_k_base + s);
      const int gm = block_m + lm;
      const int gk = kb + lk;
      float va = 0.0f;
      if (gm < m && gk < k) {
        va = TransA ? Ab[static_cast<int64_t>(gk) + static_cast<int64_t>(gm) * lda]
                    : Ab[static_cast<int64_t>(gm) + static_cast<int64_t>(gk) * lda];
      }
      As[lk][lm] = va;

      const int ln = TransB ? b_n_base : (b_n_base + s * 16);
      const int lkb = TransB ? (b_k_base + s) : b_k_base;
      const int gn = block_n + ln;
      const int gkb = kb + lkb;
      float vb = 0.0f;
      if (gkb < k && gn < n) {
        vb = TransB ? Bb[static_cast<int64_t>(gn) + static_cast<int64_t>(gkb) * ldb]
                    : Bb[static_cast<int64_t>(gkb) + static_cast<int64_t>(gn) * ldb];
      }
      Bs[lkb][ln] = vb;
    }

    __syncthreads();

    const float* pAs = &As[0][out_m];
    const float* pBs = &Bs[0][out_n];

#pragma unroll 1
    for (int kk = 0; kk < BK; ++kk) {
      const float4 ra = *reinterpret_cast<const float4*>(pAs);
      const float4 rb = *reinterpret_cast<const float4*>(pBs);
      pAs += AS_STRIDE;
      pBs += BS_STRIDE;
      acc[0][0] += ra.x * rb.x; acc[0][1] += ra.x * rb.y; acc[0][2] += ra.x * rb.z; acc[0][3] += ra.x * rb.w;
      acc[1][0] += ra.y * rb.x; acc[1][1] += ra.y * rb.y; acc[1][2] += ra.y * rb.z; acc[1][3] += ra.y * rb.w;
      acc[2][0] += ra.z * rb.x; acc[2][1] += ra.z * rb.y; acc[2][2] += ra.z * rb.z; acc[2][3] += ra.z * rb.w;
      acc[3][0] += ra.w * rb.x; acc[3][1] += ra.w * rb.y; acc[3][2] += ra.w * rb.z; acc[3][3] += ra.w * rb.w;
    }

    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int gn = block_n + out_n + j;
    if (gn >= n) continue;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int gm = block_m + out_m + i;
      if (gm >= m) continue;
      float out = alpha * acc[i][j];
      if (beta != 0.0f && Cb != nullptr) {
        out += beta * Cb[static_cast<int64_t>(gm) + static_cast<int64_t>(gn) * ldc];
      }
      Db[static_cast<int64_t>(gm) + static_cast<int64_t>(gn) * ldd] = out;
    }
  }
}

// ============================================================================
// FP16 HGEMM — Tier 1: Aligned 128x128x16 Double-Buffered Fast Kernel (FP32 acc)
//   - Single 16B uint4 (8 __half) global load per thread per matrix (half the loads of FP32!)
//   - Converts __half -> float once on LDS store (v_cvt_f32_f16), keeping inner loop 100% pure
//     bank-conflict-free ds_read_b128 + full-rate v_mac_f32 (0 v_fma_f32, 0 spills!)
//   - Exact 32 KB LDS (2 blocks/CU = 8 waves/CU = 2 waves/SIMD on Polaris)
//   - Vectorized 4-half (uint2) epilogue loads/stores along M
//   - L2 workgroup swizzling (SWIZZLE_M = 8) + 256B L2-bank K-tile staggering ((bx & 15) * 8)
// ============================================================================
template <bool TransA, bool TransB, bool IsSplitK = false>
__global__ __launch_bounds__(256, 2) void gfx803_hgemm_128x128_fast_kernel(
    int m, int n, int k,
    float alpha,
    const __half* __restrict__ A, int lda, int64_t stride_a,
    const __half* __restrict__ B, int ldb, int64_t stride_b,
    float beta,
    const __half* C, int ldc, int64_t stride_c,
    __half* D, int ldd, int64_t stride_d) {
  constexpr int BM = 128;
  constexpr int BN = 128;
  constexpr int BK = 16;
  constexpr int SWIZZLE_M = 8;

  const int batch = IsSplitK ? 0 : blockIdx.z;
  const __half* Ab = A + static_cast<int64_t>(batch) * stride_a;
  const __half* Bb = B + static_cast<int64_t>(batch) * stride_b;
  const __half* Cb = (!IsSplitK && C) ? (C + static_cast<int64_t>(batch) * stride_c) : nullptr;
  __half* Db = IsSplitK ? nullptr : (D + static_cast<int64_t>(batch) * stride_d);
  float* Pb = IsSplitK
      ? (reinterpret_cast<float*>(D) + static_cast<int64_t>(blockIdx.z) * (static_cast<int64_t>(m) * n))
      : nullptr;

  // L2 cache-friendly workgroup swizzling across M strips of SWIZZLE_M
  const int grid_m = gridDim.x;
  const int grid_n = gridDim.y;
  const int linear = blockIdx.y * grid_m + blockIdx.x;
  const int tiles_per_group = SWIZZLE_M * grid_n;
  const int group_id = linear / tiles_per_group;
  const int first_m = group_id * SWIZZLE_M;
  const int group_m = min(grid_m - first_m, SWIZZLE_M);
  const int in_group = linear - group_id * tiles_per_group;
  const int bx = first_m + (in_group % group_m);
  const int by = in_group / group_m;

  const int block_m = bx * BM;
  const int block_n = by * BN;

  const int tid = threadIdx.x;
  const int wave_id = tid >> 6;
  const int lane_id = tid & 63;
  const int out_m0 = (wave_id & 1) * 64 + (lane_id & 7) * 4;
  const int out_n0 = (wave_id >> 1) * 64 + (lane_id >> 3) * 4;

  // Double-buffered FP32 LDS: 2 * 16 * 128 * 4 * 2 = 32,768 bytes exact (2 blocks/CU)
  __shared__ float As[2][BK][BM];
  __shared__ float Bs[2][BK][BN];

  // Coalesced uint4 (8 __half = 16B) load coordinates (1 load/thread/matrix!):
  //   !TransA: 16 uint4 along M (128 halfs), 16 along K -> 256 threads exact
  //    TransA:  2 uint4 along K (16 halfs), 128 along M -> 256 threads exact
  //   !TransB:  2 uint4 along K (16 halfs), 128 along N -> 256 threads exact
  //    TransB: 16 uint4 along N (128 halfs), 16 along K -> 256 threads exact
  const int a_m0 = TransA ? (tid >> 1) : ((tid & 15) * 8);
  const int a_k  = TransA ? ((tid & 1) * 8) : (tid >> 4);
  const int b_n0 = TransB ? ((tid & 15) * 8) : (tid >> 1);
  const int b_k  = TransB ? (tid >> 4) : ((tid & 1) * 8);

  const __half* ptrA = TransA
      ? (Ab + static_cast<int64_t>(a_k) + static_cast<int64_t>(block_m + a_m0) * lda)
      : (Ab + static_cast<int64_t>(block_m + a_m0) + static_cast<int64_t>(a_k) * lda);
  const __half* ptrB = TransB
      ? (Bb + static_cast<int64_t>(block_n + b_n0) + static_cast<int64_t>(b_k) * ldb)
      : (Bb + static_cast<int64_t>(b_k) + static_cast<int64_t>(block_n + b_n0) * ldb);

  const int64_t stepA = TransA ? BK : static_cast<int64_t>(BK) * lda;
  const int64_t stepB = TransB ? static_cast<int64_t>(BK) * ldb : BK;

  auto storeAs = [&](int buf, uint4 raw) {
    const float4 v0 = unpack_half4(make_uint2(raw.x, raw.y));
    const float4 v1 = unpack_half4(make_uint2(raw.z, raw.w));
    if constexpr (!TransA) {
      *reinterpret_cast<float4*>(&As[buf][a_k][a_m0]) = v0;
      *reinterpret_cast<float4*>(&As[buf][a_k][a_m0 + 4]) = v1;
    } else {
      As[buf][a_k + 0][a_m0] = v0.x;
      As[buf][a_k + 1][a_m0] = v0.y;
      As[buf][a_k + 2][a_m0] = v0.z;
      As[buf][a_k + 3][a_m0] = v0.w;
      As[buf][a_k + 4][a_m0] = v1.x;
      As[buf][a_k + 5][a_m0] = v1.y;
      As[buf][a_k + 6][a_m0] = v1.z;
      As[buf][a_k + 7][a_m0] = v1.w;
    }
  };
  auto storeBs = [&](int buf, uint4 raw) {
    const float4 v0 = unpack_half4(make_uint2(raw.x, raw.y));
    const float4 v1 = unpack_half4(make_uint2(raw.z, raw.w));
    if constexpr (TransB) {
      *reinterpret_cast<float4*>(&Bs[buf][b_k][b_n0]) = v0;
      *reinterpret_cast<float4*>(&Bs[buf][b_k][b_n0 + 4]) = v1;
    } else {
      Bs[buf][b_k + 0][b_n0] = v0.x;
      Bs[buf][b_k + 1][b_n0] = v0.y;
      Bs[buf][b_k + 2][b_n0] = v0.z;
      Bs[buf][b_k + 3][b_n0] = v0.w;
      Bs[buf][b_k + 4][b_n0] = v1.x;
      Bs[buf][b_k + 5][b_n0] = v1.y;
      Bs[buf][b_k + 6][b_n0] = v1.z;
      Bs[buf][b_k + 7][b_n0] = v1.w;
    }
  };

  float acc[8][8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j)
      acc[i][j] = 0.0f;

  // Stagger starting K-tile across 256B Polaris L2 banks (8 tiles = 128 halfs = 256B)
  const int total_tiles = k / BK;
  int tile_start = 0;
  int num_tiles = total_tiles;
  if constexpr (IsSplitK) {
    const int s = blockIdx.z;
    const int S = gridDim.z;
    const int base_t = total_tiles / S;
    const int rem_t = total_tiles % S;
    tile_start = s * base_t + min(s, rem_t);
    num_tiles = base_t + (s < rem_t ? 1 : 0);
  }
  int cur_tile = 0;
  if constexpr (TransA || !TransB) {
    const int stagger_id = IsSplitK ? ((bx + static_cast<int>(blockIdx.z)) & 15) : (bx & 15);
    cur_tile = (stagger_id * 8) % num_tiles;
  }
  const int64_t wrapA = static_cast<int64_t>(num_tiles - 1) * stepA;
  const int64_t wrapB = static_cast<int64_t>(num_tiles - 1) * stepB;
  ptrA += static_cast<int64_t>(tile_start + cur_tile) * stepA;
  ptrB += static_cast<int64_t>(tile_start + cur_tile) * stepB;

  // Prologue: load first BK tile (only 2 uint4 loads/thread!) into LDS buffer 0
  uint4 pA = *reinterpret_cast<const uint4*>(ptrA);
  uint4 pB = *reinterpret_cast<const uint4*>(ptrB);
  storeAs(0, pA);
  storeBs(0, pB);
  __syncthreads();

  int buf = 0;
  for (int tile = 0; tile < num_tiles; ++tile) {
    if (tile + 1 < num_tiles) {
      if constexpr (TransA || !TransB) {
        ++cur_tile;
        if (cur_tile == num_tiles) {
          cur_tile = 0;
          ptrA -= wrapA;
          ptrB -= wrapB;
        } else {
          ptrA += stepA;
          ptrB += stepB;
        }
      } else {
        ptrA += stepA;
        ptrB += stepB;
      }
      pA = *reinterpret_cast<const uint4*>(ptrA);
      pB = *reinterpret_cast<const uint4*>(ptrB);
    }

    const float* pAs = &As[buf][0][out_m0];
    const float* pBs = &Bs[buf][0][out_n0];
    mma_8x8_k16_pipelined<true>(acc, pAs, pBs, BM, BN);

    if (tile + 1 < num_tiles) {
      const int next_buf = buf ^ 1;
      storeAs(next_buf, pA);
      storeBs(next_buf, pB);
      __syncthreads();
      buf = next_buf;
    }
  }

  // Vectorized 4-half (uint2 = 8B) epilogue along M (or FP32 float4 partial store for Split-K)
  auto store_col4 = [&](int col, int row4, float v0, float v1, float v2, float v3) {
    if constexpr (IsSplitK) {
      const int64_t idx_d = static_cast<int64_t>(block_m + row4) + static_cast<int64_t>(block_n + col) * m;
      *reinterpret_cast<float4*>(Pb + idx_d) = make_float4(v0, v1, v2, v3);
    } else {
      const int64_t idx_d = static_cast<int64_t>(block_m + row4) + static_cast<int64_t>(block_n + col) * ldd;
      float o0 = alpha * v0;
      float o1 = alpha * v1;
      float o2 = alpha * v2;
      float o3 = alpha * v3;
      if (beta != 0.0f && Cb != nullptr) {
        const int64_t idx_c = static_cast<int64_t>(block_m + row4) + static_cast<int64_t>(block_n + col) * ldc;
        const float4 cv = unpack_half4(*reinterpret_cast<const uint2*>(Cb + idx_c));
        o0 += beta * cv.x;
        o1 += beta * cv.y;
        o2 += beta * cv.z;
        o3 += beta * cv.w;
      }
      *reinterpret_cast<uint2*>(Db + idx_d) = pack_half4(o0, o1, o2, o3);
    }
  };

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    store_col4(out_n0 + j, out_m0,      acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
    store_col4(out_n0 + j, out_m0 + 32, acc[4][j], acc[5][j], acc[6][j], acc[7][j]);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    store_col4(out_n0 + 32 + j, out_m0,      acc[0][j + 4], acc[1][j + 4], acc[2][j + 4], acc[3][j + 4]);
    store_col4(out_n0 + 32 + j, out_m0 + 32, acc[4][j + 4], acc[5][j + 4], acc[6][j + 4], acc[7][j + 4]);
  }
}

// ============================================================================
// FP16 HGEMM — Tier 2: Aligned 64x64x16 Double-Buffered Fast Kernel (FP32 acc)
//   - Single 8B uint2 (4 __half) global load per thread per matrix
//   - Exact 16 KB LDS, ~44 VGPRs, 0 spills, 4 waves/SIMD (16 waves/CU)
//   - Saturates all 32 CUs on small/medium aligned shapes (256..768, batched SDPA)
// ============================================================================
template <bool TransA, bool TransB, bool IsSplitK = false>
__global__ __launch_bounds__(256, 4) void gfx803_hgemm_64x64_fast_kernel(
    int m, int n, int k,
    float alpha,
    const __half* __restrict__ A, int lda, int64_t stride_a,
    const __half* __restrict__ B, int ldb, int64_t stride_b,
    float beta,
    const __half* C, int ldc, int64_t stride_c,
    __half* D, int ldd, int64_t stride_d) {
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int BK = 16;

  const int batch = IsSplitK ? 0 : blockIdx.z;
  const __half* Ab = A + static_cast<int64_t>(batch) * stride_a;
  const __half* Bb = B + static_cast<int64_t>(batch) * stride_b;
  const __half* Cb = (!IsSplitK && C) ? (C + static_cast<int64_t>(batch) * stride_c) : nullptr;
  __half* Db = IsSplitK ? nullptr : (D + static_cast<int64_t>(batch) * stride_d);
  float* Pb = IsSplitK
      ? (reinterpret_cast<float*>(D) + static_cast<int64_t>(blockIdx.z) * (static_cast<int64_t>(m) * n))
      : nullptr;

  const int block_m = blockIdx.x * BM;
  const int block_n = blockIdx.y * BN;

  const int tid = threadIdx.x;
  const int wave_id = tid >> 6;
  const int lane_id = tid & 63;
  const int out_m = (wave_id & 1) * 32 + (lane_id & 7) * 4;
  const int out_n = (wave_id >> 1) * 32 + (lane_id >> 3) * 4;

  __shared__ float As[2][BK][BM];
  __shared__ float Bs[2][BK][BN];

  const int a_m = TransA ? (tid >> 2) : ((tid & 15) * 4);
  const int a_k = TransA ? ((tid & 3) * 4) : (tid >> 4);
  const int b_n = TransB ? ((tid & 15) * 4) : (tid >> 2);
  const int b_k = TransB ? (tid >> 4) : ((tid & 3) * 4);

  const __half* ptrA = TransA
      ? (Ab + static_cast<int64_t>(a_k) + static_cast<int64_t>(block_m + a_m) * lda)
      : (Ab + static_cast<int64_t>(block_m + a_m) + static_cast<int64_t>(a_k) * lda);
  const __half* ptrB = TransB
      ? (Bb + static_cast<int64_t>(block_n + b_n) + static_cast<int64_t>(b_k) * ldb)
      : (Bb + static_cast<int64_t>(b_k) + static_cast<int64_t>(block_n + b_n) * ldb);

  const int64_t stepA = TransA ? BK : static_cast<int64_t>(BK) * lda;
  const int64_t stepB = TransB ? static_cast<int64_t>(BK) * ldb : BK;

  auto storeAs = [&](int buf, uint2 raw) {
    const float4 v = unpack_half4(raw);
    if constexpr (!TransA) {
      *reinterpret_cast<float4*>(&As[buf][a_k][a_m]) = v;
    } else {
      As[buf][a_k + 0][a_m] = v.x;
      As[buf][a_k + 1][a_m] = v.y;
      As[buf][a_k + 2][a_m] = v.z;
      As[buf][a_k + 3][a_m] = v.w;
    }
  };
  auto storeBs = [&](int buf, uint2 raw) {
    const float4 v = unpack_half4(raw);
    if constexpr (TransB) {
      *reinterpret_cast<float4*>(&Bs[buf][b_k][b_n]) = v;
    } else {
      Bs[buf][b_k + 0][b_n] = v.x;
      Bs[buf][b_k + 1][b_n] = v.y;
      Bs[buf][b_k + 2][b_n] = v.z;
      Bs[buf][b_k + 3][b_n] = v.w;
    }
  };

  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[i][j] = 0.0f;

  const int total_tiles = k / BK;
  int tile_start = 0;
  int num_tiles = total_tiles;
  if constexpr (IsSplitK) {
    const int s = blockIdx.z;
    const int S = gridDim.z;
    const int base_t = total_tiles / S;
    const int rem_t = total_tiles % S;
    tile_start = s * base_t + min(s, rem_t);
    num_tiles = base_t + (s < rem_t ? 1 : 0);
  }
  int cur_tile = 0;
  if constexpr (TransA || !TransB) {
    const int stagger_id = IsSplitK ? ((static_cast<int>(blockIdx.x) + static_cast<int>(blockIdx.z)) & 15)
                                    : (static_cast<int>(blockIdx.x) & 15);
    cur_tile = (stagger_id * 8) % num_tiles;
  }
  const int64_t wrapA = static_cast<int64_t>(num_tiles - 1) * stepA;
  const int64_t wrapB = static_cast<int64_t>(num_tiles - 1) * stepB;
  ptrA += static_cast<int64_t>(tile_start + cur_tile) * stepA;
  ptrB += static_cast<int64_t>(tile_start + cur_tile) * stepB;

  uint2 pA = *reinterpret_cast<const uint2*>(ptrA);
  uint2 pB = *reinterpret_cast<const uint2*>(ptrB);
  storeAs(0, pA);
  storeBs(0, pB);
  __syncthreads();

  int buf = 0;
  for (int tile = 0; tile < num_tiles; ++tile) {
    if (tile + 1 < num_tiles) {
      if constexpr (TransA || !TransB) {
        ++cur_tile;
        if (cur_tile == num_tiles) {
          cur_tile = 0;
          ptrA -= wrapA;
          ptrB -= wrapB;
        } else {
          ptrA += stepA;
          ptrB += stepB;
        }
      } else {
        ptrA += stepA;
        ptrB += stepB;
      }
      pA = *reinterpret_cast<const uint2*>(ptrA);
      pB = *reinterpret_cast<const uint2*>(ptrB);
    }

    const float* pAs = &As[buf][0][out_m];
    const float* pBs = &Bs[buf][0][out_n];

#pragma unroll 1
    for (int kk = 0; kk < BK; ++kk) {
      const float4 ra = *reinterpret_cast<const float4*>(pAs);
      const float4 rb = *reinterpret_cast<const float4*>(pBs);
      pAs += BM;
      pBs += BN;
      acc[0][0] += ra.x * rb.x; acc[0][1] += ra.x * rb.y; acc[0][2] += ra.x * rb.z; acc[0][3] += ra.x * rb.w;
      acc[1][0] += ra.y * rb.x; acc[1][1] += ra.y * rb.y; acc[1][2] += ra.y * rb.z; acc[1][3] += ra.y * rb.w;
      acc[2][0] += ra.z * rb.x; acc[2][1] += ra.z * rb.y; acc[2][2] += ra.z * rb.z; acc[2][3] += ra.z * rb.w;
      acc[3][0] += ra.w * rb.x; acc[3][1] += ra.w * rb.y; acc[3][2] += ra.w * rb.z; acc[3][3] += ra.w * rb.w;
    }

    if (tile + 1 < num_tiles) {
      const int next_buf = buf ^ 1;
      storeAs(next_buf, pA);
      storeBs(next_buf, pB);
      __syncthreads();
      buf = next_buf;
    }
  }

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if constexpr (IsSplitK) {
      const int64_t idx_d = static_cast<int64_t>(block_m + out_m) + static_cast<int64_t>(block_n + out_n + j) * m;
      *reinterpret_cast<float4*>(Pb + idx_d) = make_float4(acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
    } else {
      const int64_t idx_d = static_cast<int64_t>(block_m + out_m) + static_cast<int64_t>(block_n + out_n + j) * ldd;
      float o0 = alpha * acc[0][j];
      float o1 = alpha * acc[1][j];
      float o2 = alpha * acc[2][j];
      float o3 = alpha * acc[3][j];
      if (beta != 0.0f && Cb != nullptr) {
        const int64_t idx_c = static_cast<int64_t>(block_m + out_m) + static_cast<int64_t>(block_n + out_n + j) * ldc;
        const float4 cv = unpack_half4(*reinterpret_cast<const uint2*>(Cb + idx_c));
        o0 += beta * cv.x;
        o1 += beta * cv.y;
        o2 += beta * cv.z;
        o3 += beta * cv.w;
      }
      *reinterpret_cast<uint2*>(Db + idx_d) = pack_half4(o0, o1, o2, o3);
    }
  }
}

// ============================================================================
// FP16 HGEMM — Tier 3: Generic Boundary-Guarded 64x64x16 Kernel (FP32 acc)
// ============================================================================
template <bool TransA, bool TransB>
__global__ __launch_bounds__(256, 4) void gfx803_hgemm_generic_kernel(
    int m, int n, int k,
    float alpha,
    const __half* __restrict__ A, int lda, int64_t stride_a,
    const __half* __restrict__ B, int ldb, int64_t stride_b,
    float beta,
    const __half* C, int ldc, int64_t stride_c,
    __half* D, int ldd, int64_t stride_d) {
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int BK = 16;
  constexpr int AS_STRIDE = BM + 4;
  constexpr int BS_STRIDE = BN + 4;

  const int batch = blockIdx.z;
  const __half* Ab = A + static_cast<int64_t>(batch) * stride_a;
  const __half* Bb = B + static_cast<int64_t>(batch) * stride_b;
  const __half* Cb = C ? (C + static_cast<int64_t>(batch) * stride_c) : nullptr;
  __half* Db = D + static_cast<int64_t>(batch) * stride_d;

  __shared__ float As[BK][AS_STRIDE];
  __shared__ float Bs[BK][BS_STRIDE];

  const int tid = threadIdx.x;
  const int wave_id = tid >> 6;
  const int lane_id = tid & 63;
  const int out_m = (wave_id & 1) * 32 + (lane_id & 7) * 4;
  const int out_n = (wave_id >> 1) * 32 + (lane_id >> 3) * 4;

  const int block_m = blockIdx.x * BM;
  const int block_n = blockIdx.y * BN;

  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[i][j] = 0.0f;

  const int a_m_base = TransA ? (tid >> 4) : (tid & 63);
  const int a_k_base = TransA ? (tid & 15) : ((tid >> 6) * 4);
  const int b_n_base = TransB ? (tid & 63) : (tid >> 4);
  const int b_k_base = TransB ? ((tid >> 6) * 4) : (tid & 15);

  for (int kb = 0; kb < k; kb += BK) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int lm = TransA ? (a_m_base + s * 16) : a_m_base;
      const int lk = TransA ? a_k_base : (a_k_base + s);
      const int gm = block_m + lm;
      const int gk = kb + lk;
      float va = 0.0f;
      if (gm < m && gk < k) {
        const __half ha = TransA ? Ab[static_cast<int64_t>(gk) + static_cast<int64_t>(gm) * lda]
                                 : Ab[static_cast<int64_t>(gm) + static_cast<int64_t>(gk) * lda];
        va = __half2float(ha);
      }
      As[lk][lm] = va;

      const int ln = TransB ? b_n_base : (b_n_base + s * 16);
      const int lkb = TransB ? (b_k_base + s) : b_k_base;
      const int gn = block_n + ln;
      const int gkb = kb + lkb;
      float vb = 0.0f;
      if (gkb < k && gn < n) {
        const __half hb = TransB ? Bb[static_cast<int64_t>(gn) + static_cast<int64_t>(gkb) * ldb]
                                 : Bb[static_cast<int64_t>(gkb) + static_cast<int64_t>(gn) * ldb];
        vb = __half2float(hb);
      }
      Bs[lkb][ln] = vb;
    }

    __syncthreads();

    const float* pAs = &As[0][out_m];
    const float* pBs = &Bs[0][out_n];

#pragma unroll 1
    for (int kk = 0; kk < BK; ++kk) {
      const float4 ra = *reinterpret_cast<const float4*>(pAs);
      const float4 rb = *reinterpret_cast<const float4*>(pBs);
      pAs += AS_STRIDE;
      pBs += BS_STRIDE;
      acc[0][0] += ra.x * rb.x; acc[0][1] += ra.x * rb.y; acc[0][2] += ra.x * rb.z; acc[0][3] += ra.x * rb.w;
      acc[1][0] += ra.y * rb.x; acc[1][1] += ra.y * rb.y; acc[1][2] += ra.y * rb.z; acc[1][3] += ra.y * rb.w;
      acc[2][0] += ra.z * rb.x; acc[2][1] += ra.z * rb.y; acc[2][2] += ra.z * rb.z; acc[2][3] += ra.z * rb.w;
      acc[3][0] += ra.w * rb.x; acc[3][1] += ra.w * rb.y; acc[3][2] += ra.w * rb.z; acc[3][3] += ra.w * rb.w;
    }

    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int gn = block_n + out_n + j;
    if (gn >= n) continue;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int gm = block_m + out_m + i;
      if (gm >= m) continue;
      float out = alpha * acc[i][j];
      if (beta != 0.0f && Cb != nullptr) {
        out += beta * __half2float(Cb[static_cast<int64_t>(gm) + static_cast<int64_t>(gn) * ldc]);
      }
      Db[static_cast<int64_t>(gm) + static_cast<int64_t>(gn) * ldd] = __float2half(out);
    }
  }
}

// ============================================================================
// Host Helpers & Dispatch
// ============================================================================

inline bool is_aligned8(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u;
}

inline bool is_aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline bool hgemm_shim_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("GFX803_SHIM_DISABLE_HGEMM");
    return !(env != nullptr && env[0] != '\0' && env[0] != '0');
  }();
  return enabled;
}

inline float f16_bits_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp  = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      // Subnormal binary16 -> normalized binary32
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(float));
  return out;
}

bool read_scalar_f32(rocblas_handle handle, const void* ptr, float* out) {
  if (!ptr) {
    *out = 0.0f;
    return true;
  }
  rocblas_pointer_mode mode = rocblas_pointer_mode_host;
  rocblas_get_pointer_mode(handle, &mode);
  if (mode == rocblas_pointer_mode_device) {
    hipStream_t stream = nullptr;
    rocblas_get_stream(handle, &stream);
    if (hipMemcpyAsync(out, ptr, sizeof(float), hipMemcpyDeviceToHost, stream) != hipSuccess) {
      return false;
    }
    return hipStreamSynchronize(stream) == hipSuccess;
  }
  *out = *static_cast<const float*>(ptr);
  return true;
}

bool read_scalar_f16(rocblas_handle handle, const void* ptr, float* out) {
  if (!ptr) {
    *out = 0.0f;
    return true;
  }
  uint16_t raw = 0;
  rocblas_pointer_mode mode = rocblas_pointer_mode_host;
  rocblas_get_pointer_mode(handle, &mode);
  if (mode == rocblas_pointer_mode_device) {
    hipStream_t stream = nullptr;
    rocblas_get_stream(handle, &stream);
    if (hipMemcpyAsync(&raw, ptr, sizeof(uint16_t), hipMemcpyDeviceToHost, stream) != hipSuccess) {
      return false;
    }
    if (hipStreamSynchronize(stream) != hipSuccess) {
      return false;
    }
  } else {
    std::memcpy(&raw, ptr, sizeof(uint16_t));
  }
  *out = f16_bits_to_f32(raw);
  return true;
}

struct SplitKWorkspace {
  static constexpr size_t kMaxBytes = 16ULL * 1024ULL * 1024ULL;  // 16 MiB cap
  std::mutex mu;
  float* ptr = nullptr;
  size_t capacity_bytes = 0;
  hipStream_t last_stream = nullptr;
  bool atexit_registered = false;

  static SplitKWorkspace& instance() {
    static SplitKWorkspace ws;
    return ws;
  }

  static void cleanup_on_exit() {
    SplitKWorkspace& ws = instance();
    std::lock_guard<std::mutex> lock(ws.mu);
    if (ws.ptr != nullptr) {
      (void)hipFree(ws.ptr);
      ws.ptr = nullptr;
      ws.capacity_bytes = 0;
      ws.last_stream = nullptr;
    }
  }

  // Caller MUST hold `mu` across acquire_locked() and both Pass-1 & Pass-2 launches.
  float* acquire_locked(size_t needed_bytes, hipStream_t stream) {
    if (needed_bytes == 0 || needed_bytes > kMaxBytes) return nullptr;
    if (needed_bytes > capacity_bytes) {
      size_t alloc_bytes = needed_bytes < (4ULL * 1024ULL * 1024ULL)
                               ? (4ULL * 1024ULL * 1024ULL)
                               : needed_bytes;
      if (alloc_bytes > kMaxBytes) alloc_bytes = kMaxBytes;
      if (ptr != nullptr) {
        if (last_stream != nullptr) {
          (void)hipStreamSynchronize(last_stream);
        } else {
          (void)hipDeviceSynchronize();
        }
        (void)hipFree(ptr);
        ptr = nullptr;
        capacity_bytes = 0;
      }
      if (hipMalloc(reinterpret_cast<void**>(&ptr), alloc_bytes) != hipSuccess) {
        ptr = nullptr;
        capacity_bytes = 0;
        return nullptr;
      }
      if (!atexit_registered) {
        std::atexit(&SplitKWorkspace::cleanup_on_exit);
        atexit_registered = true;
      }
      capacity_bytes = alloc_bytes;
      last_stream = stream;
      return ptr;
    }
    if (stream != last_stream) {
      if (last_stream != nullptr) {
        (void)hipStreamSynchronize(last_stream);
      } else {
        (void)hipDeviceSynchronize();
      }
      last_stream = stream;
    }
    return ptr;
  }
};

inline int compute_split_k(
    int m, int n, int k, int base_blocks, int target_blocks, int min_k_per_slice, int max_splits) {
  if (base_blocks <= 0 || base_blocks >= target_blocks) return 1;
  const int64_t elem_bytes =
      static_cast<int64_t>(m) * static_cast<int64_t>(n) * static_cast<int64_t>(sizeof(float));
  if (elem_bytes <= 0 || elem_bytes > static_cast<int64_t>(SplitKWorkspace::kMaxBytes)) return 1;
  int s = (target_blocks + base_blocks - 1) / base_blocks;
  const int s_k = k / min_k_per_slice;
  const int s_mem = static_cast<int>(SplitKWorkspace::kMaxBytes / static_cast<size_t>(elem_bytes));
  if (s > s_k) s = s_k;
  if (s > s_mem) s = s_mem;
  if (s > max_splits) s = max_splits;
  return (s >= 2) ? s : 1;
}

template <bool TA_big, bool TB_small, int N_MAX>
void launch_tier0_sgemm_bucket(
    hipStream_t stream,
    int m_big, int n_small, int k,
    float alpha,
    const float* A, int lda, int64_t stride_a,
    const float* B, int ldb, int64_t stride_b,
    float beta,
    const float* C, int c_rstride, int c_cstride, int64_t stride_c,
    float* D, int d_rstride, int d_cstride, int64_t stride_d,
    int batch_count) {
  const dim3 block(256, 1, 1);
  if constexpr (TA_big) {
    const bool vec_ok =
        is_aligned16(A) && (lda & 3) == 0 && (batch_count == 1 || (stride_a & 3) == 0) &&
        (TB_small || (is_aligned16(B) && (ldb & 3) == 0 && (batch_count == 1 || (stride_b & 3) == 0)));
    if (vec_ok) {
      if constexpr (N_MAX == 1) {
        if (m_big >= 1024) {
          const dim3 grid((m_big + 7) >> 3, 1, batch_count);
          hipLaunchKernelGGL((gfx803_sgemv_row_vec_kernel<TB_small, 1, 2, 4>), grid, block, 0, stream,
                             m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                             beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d);
          return;
        }
      } else if constexpr (N_MAX == 4) {
        if (m_big >= 1024) {
          const dim3 grid((m_big + 7) >> 3, 1, batch_count);
          hipLaunchKernelGGL((gfx803_sgemv_row_vec_kernel<TB_small, 4, 2, 4>), grid, block, 0, stream,
                             m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                             beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d);
          return;
        }
      } else if constexpr (N_MAX == 8) {
        if (m_big >= 1024) {
          const dim3 grid((m_big + 15) >> 4, 1, batch_count);
          hipLaunchKernelGGL((gfx803_sgemv_row_vec_kernel<TB_small, 8, 4, 2>), grid, block, 0, stream,
                             m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                             beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d);
          return;
        }
      } else {
        if (m_big >= 1024) {
          const dim3 grid((m_big + 7) >> 3, 1, batch_count);
          hipLaunchKernelGGL((gfx803_sgemv_row_vec_kernel<TB_small, 16, 2, 2>), grid, block, 0, stream,
                             m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                             beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d);
          return;
        }
      }
      const dim3 grid((m_big + 3) >> 2, 1, batch_count);
      hipLaunchKernelGGL((gfx803_sgemv_row_vec_kernel<TB_small, N_MAX, 1, 2>), grid, block, 0, stream,
                         m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                         beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d);
    } else {
      const dim3 grid((m_big + 3) >> 2, 1, batch_count);
      hipLaunchKernelGGL((gfx803_sgemv_row_generic_kernel<TB_small, N_MAX>), grid, block, 0, stream,
                         m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                         beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d);
    }
  } else {
    const int grid_m = (m_big + 63) >> 6;
    if (batch_count == 1 && k >= 256 && grid_m < 128) {
      const int S = compute_split_k(m_big, n_small, k, grid_m, 256, 64, 32);
      if (S >= 2) {
        const size_t need = static_cast<size_t>(S) * static_cast<size_t>(m_big) *
                            static_cast<size_t>(n_small) * sizeof(float);
        SplitKWorkspace& ws = SplitKWorkspace::instance();
        std::lock_guard<std::mutex> lock(ws.mu);
        float* partial = ws.acquire_locked(need, stream);
        if (partial != nullptr) {
          const dim3 grid1(grid_m, S, 1);
          hipLaunchKernelGGL((gfx803_sgemv_col_kernel<TB_small, N_MAX, true>), grid1, block, 0, stream,
                             m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                             beta, C, c_rstride, c_cstride, stride_c, partial, d_rstride, d_cstride, stride_d);
          const dim3 grid2((m_big + 255) >> 8, n_small, 1);
          hipLaunchKernelGGL((gfx803_splitk_reduce_strided_kernel<false>), grid2, block, 0, stream,
                             m_big, n_small, S, alpha, partial, beta,
                             C, c_rstride, c_cstride, D, d_rstride, d_cstride);
          return;
        }
      }
    }
    const dim3 grid(grid_m, 1, batch_count);
    hipLaunchKernelGGL((gfx803_sgemv_col_kernel<TB_small, N_MAX, false>), grid, block, 0, stream,
                       m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                       beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d);
  }
}

template <bool TA_big, bool TB_small>
void dispatch_tier0_sgemm_canon(
    hipStream_t stream,
    int m_big, int n_small, int k,
    float alpha,
    const float* A, int lda, int64_t stride_a,
    const float* B, int ldb, int64_t stride_b,
    float beta,
    const float* C, int c_rstride, int c_cstride, int64_t stride_c,
    float* D, int d_rstride, int d_cstride, int64_t stride_d,
    int batch_count) {
  if (n_small == 1) {
    launch_tier0_sgemm_bucket<TA_big, TB_small, 1>(
        stream, m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
        beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d, batch_count);
  } else if (n_small <= 4) {
    launch_tier0_sgemm_bucket<TA_big, TB_small, 4>(
        stream, m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
        beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d, batch_count);
  } else if (n_small <= 8) {
    launch_tier0_sgemm_bucket<TA_big, TB_small, 8>(
        stream, m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
        beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d, batch_count);
  } else {
    launch_tier0_sgemm_bucket<TA_big, TB_small, 16>(
        stream, m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
        beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d, batch_count);
  }
}

template <bool TA_big, bool TB_small, int N_MAX>
void launch_tier0_hgemm_bucket(
    hipStream_t stream,
    int m_big, int n_small, int k,
    float alpha,
    const __half* A, int lda, int64_t stride_a,
    const __half* B, int ldb, int64_t stride_b,
    float beta,
    const __half* C, int c_rstride, int c_cstride, int64_t stride_c,
    __half* D, int d_rstride, int d_cstride, int64_t stride_d,
    int batch_count) {
  const dim3 block(256, 1, 1);
  if constexpr (TA_big) {
    const bool vec_ok =
        is_aligned16(A) && (lda & 7) == 0 && (batch_count == 1 || (stride_a & 7) == 0) &&
        (TB_small || (is_aligned16(B) && (ldb & 7) == 0 && (batch_count == 1 || (stride_b & 7) == 0)));
    if (vec_ok) {
      if constexpr (N_MAX == 1) {
        if (m_big >= 1024) {
          const dim3 grid((m_big + 7) >> 3, 1, batch_count);
          hipLaunchKernelGGL((gfx803_hgemv_row_vec_kernel<TB_small, 1, 2, 4>), grid, block, 0, stream,
                             m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                             beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d);
          return;
        }
      } else if constexpr (N_MAX == 4) {
        if (m_big >= 1024) {
          const dim3 grid((m_big + 7) >> 3, 1, batch_count);
          hipLaunchKernelGGL((gfx803_hgemv_row_vec_kernel<TB_small, 4, 2, 4>), grid, block, 0, stream,
                             m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                             beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d);
          return;
        }
      } else if constexpr (N_MAX == 8) {
        if (m_big >= 1024) {
          const dim3 grid((m_big + 15) >> 4, 1, batch_count);
          hipLaunchKernelGGL((gfx803_hgemv_row_vec_kernel<TB_small, 8, 4, 2>), grid, block, 0, stream,
                             m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                             beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d);
          return;
        }
      } else {
        if (m_big >= 1024) {
          const dim3 grid((m_big + 7) >> 3, 1, batch_count);
          hipLaunchKernelGGL((gfx803_hgemv_row_vec_kernel<TB_small, 16, 2, 2>), grid, block, 0, stream,
                             m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                             beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d);
          return;
        }
      }
      const dim3 grid((m_big + 3) >> 2, 1, batch_count);
      hipLaunchKernelGGL((gfx803_hgemv_row_vec_kernel<TB_small, N_MAX, 1, 2>), grid, block, 0, stream,
                         m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                         beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d);
    } else {
      const dim3 grid((m_big + 3) >> 2, 1, batch_count);
      hipLaunchKernelGGL((gfx803_hgemv_row_generic_kernel<TB_small, N_MAX>), grid, block, 0, stream,
                         m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                         beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d);
    }
  } else {
    const int grid_m = (m_big + 63) >> 6;
    if (batch_count == 1 && k >= 256 && grid_m < 128) {
      const int S = compute_split_k(m_big, n_small, k, grid_m, 256, 64, 32);
      if (S >= 2) {
        const size_t need = static_cast<size_t>(S) * static_cast<size_t>(m_big) *
                            static_cast<size_t>(n_small) * sizeof(float);
        SplitKWorkspace& ws = SplitKWorkspace::instance();
        std::lock_guard<std::mutex> lock(ws.mu);
        float* partial = ws.acquire_locked(need, stream);
        if (partial != nullptr) {
          const dim3 grid1(grid_m, S, 1);
          hipLaunchKernelGGL((gfx803_hgemv_col_kernel<TB_small, N_MAX, true>), grid1, block, 0, stream,
                             m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                             beta, C, c_rstride, c_cstride, stride_c,
                             reinterpret_cast<__half*>(partial), d_rstride, d_cstride, stride_d);
          const dim3 grid2((m_big + 255) >> 8, n_small, 1);
          hipLaunchKernelGGL((gfx803_splitk_reduce_strided_kernel<true>), grid2, block, 0, stream,
                             m_big, n_small, S, alpha, partial, beta,
                             C, c_rstride, c_cstride, D, d_rstride, d_cstride);
          return;
        }
      }
    }
    const dim3 grid(grid_m, 1, batch_count);
    hipLaunchKernelGGL((gfx803_hgemv_col_kernel<TB_small, N_MAX, false>), grid, block, 0, stream,
                       m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                       beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d);
  }
}

template <bool TA_big, bool TB_small>
void dispatch_tier0_hgemm_canon(
    hipStream_t stream,
    int m_big, int n_small, int k,
    float alpha,
    const __half* A, int lda, int64_t stride_a,
    const __half* B, int ldb, int64_t stride_b,
    float beta,
    const __half* C, int c_rstride, int c_cstride, int64_t stride_c,
    __half* D, int d_rstride, int d_cstride, int64_t stride_d,
    int batch_count) {
  if (n_small == 1) {
    launch_tier0_hgemm_bucket<TA_big, TB_small, 1>(
        stream, m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
        beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d, batch_count);
  } else if (n_small <= 4) {
    launch_tier0_hgemm_bucket<TA_big, TB_small, 4>(
        stream, m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
        beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d, batch_count);
  } else if (n_small <= 8) {
    launch_tier0_hgemm_bucket<TA_big, TB_small, 8>(
        stream, m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
        beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d, batch_count);
  } else {
    launch_tier0_hgemm_bucket<TA_big, TB_small, 16>(
        stream, m_big, n_small, k, alpha, A, lda, stride_a, B, ldb, stride_b,
        beta, C, c_rstride, c_cstride, stride_c, D, d_rstride, d_cstride, stride_d, batch_count);
  }
}

template <bool TA, bool TB>
void dispatch_sgemm_impl(
    hipStream_t stream,
    int m, int n, int k,
    float alpha,
    const float* A, int lda, int64_t stride_a,
    const float* B, int ldb, int64_t stride_b,
    float beta,
    const float* C, int ldc, int64_t stride_c,
    float* D, int ldd, int64_t stride_d,
    int batch_count) {
  if (alpha == 0.0f) k = 0;

  // Tier 0: Wave64 Skinny-GEMM / GEMV for m <= 16 or n <= 16
  if (k > 0 && A != nullptr && B != nullptr && D != nullptr && (n <= 16 || m <= 16)) {
    if (n <= 16) {
      dispatch_tier0_sgemm_canon<TA, TB>(
          stream, m, n, k, alpha, A, lda, stride_a, B, ldb, stride_b,
          beta, C, 1, ldc, stride_c, D, 1, ldd, stride_d, batch_count);
    } else {
      dispatch_tier0_sgemm_canon<!TB, !TA>(
          stream, n, m, k, alpha, B, ldb, stride_b, A, lda, stride_a,
          beta, C, ldc, 1, stride_c, D, ldd, 1, stride_d, batch_count);
    }
    return;
  }

  const bool ptrs_ok =
      A != nullptr && B != nullptr && D != nullptr &&
      is_aligned16(A) && is_aligned16(B) && is_aligned16(D) &&
      (lda & 3) == 0 && (ldb & 3) == 0 && (ldd & 3) == 0 &&
      (batch_count == 1 || (((stride_a & 3) == 0) && ((stride_b & 3) == 0) && ((stride_d & 3) == 0))) &&
      (beta == 0.0f || C == nullptr ||
       (is_aligned16(C) && (ldc & 3) == 0 && (batch_count == 1 || (stride_c & 3) == 0)));

  const dim3 block(256, 1, 1);

  if (ptrs_ok && k >= 16 && (k & 15) == 0) {
    // Tier 1 (aligned 128x128) & Split-K Tier 1 (small M*N, large K)
    if ((m & 127) == 0 && (n & 127) == 0) {
      const int64_t blocks_128 =
          static_cast<int64_t>(m >> 7) * static_cast<int64_t>(n >> 7) * static_cast<int64_t>(batch_count);
      if (blocks_128 >= 64) {
        const dim3 grid(m >> 7, n >> 7, batch_count);
        hipLaunchKernelGGL((gfx803_sgemm_128x128_fast_kernel<TA, TB, false>), grid, block, 0, stream,
                           m, n, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                           beta, C, ldc, stride_c, D, ldd, stride_d);
        return;
      }
      if (batch_count == 1 && k >= 1024 && blocks_128 < 64) {
        const int S = compute_split_k(m, n, k, static_cast<int>(blocks_128), 64, 128, 64);
        if (S >= 2) {
          const size_t need = static_cast<size_t>(S) * static_cast<size_t>(m) *
                              static_cast<size_t>(n) * sizeof(float);
          SplitKWorkspace& ws = SplitKWorkspace::instance();
          std::lock_guard<std::mutex> lock(ws.mu);
          float* partial = ws.acquire_locked(need, stream);
          if (partial != nullptr) {
            const dim3 grid1(m >> 7, n >> 7, S);
            hipLaunchKernelGGL((gfx803_sgemm_128x128_fast_kernel<TA, TB, true>), grid1, block, 0, stream,
                               m, n, k, alpha, A, lda, 0, B, ldb, 0,
                               0.0f, nullptr, 0, 0, partial, m, 0);
            const int total_vec4 = (m >> 2) * n;
            const dim3 grid2((total_vec4 + 255) >> 8, 1, 1);
            hipLaunchKernelGGL((gfx803_splitk_reduce_vec4_kernel<false>), grid2, block, 0, stream,
                               m, n, S, alpha, partial, beta, C, ldc, D, ldd);
            return;
          }
        }
      }
    }
    // Tier 2 (aligned 64x64) & Split-K Tier 2 (small M*N, large K)
    if ((m & 63) == 0 && (n & 63) == 0) {
      const int64_t blocks_64 =
          static_cast<int64_t>(m >> 6) * static_cast<int64_t>(n >> 6) * static_cast<int64_t>(batch_count);
      if (batch_count == 1 && k >= 1024 && blocks_64 < 64) {
        const int S = compute_split_k(m, n, k, static_cast<int>(blocks_64), 128, 128, 32);
        if (S >= 2) {
          const size_t need = static_cast<size_t>(S) * static_cast<size_t>(m) *
                              static_cast<size_t>(n) * sizeof(float);
          SplitKWorkspace& ws = SplitKWorkspace::instance();
          std::lock_guard<std::mutex> lock(ws.mu);
          float* partial = ws.acquire_locked(need, stream);
          if (partial != nullptr) {
            const dim3 grid1(m >> 6, n >> 6, S);
            hipLaunchKernelGGL((gfx803_sgemm_64x64_fast_kernel<TA, TB, true>), grid1, block, 0, stream,
                               m, n, k, alpha, A, lda, 0, B, ldb, 0,
                               0.0f, nullptr, 0, 0, partial, m, 0);
            const int total_vec4 = (m >> 2) * n;
            const dim3 grid2((total_vec4 + 255) >> 8, 1, 1);
            hipLaunchKernelGGL((gfx803_splitk_reduce_vec4_kernel<false>), grid2, block, 0, stream,
                               m, n, S, alpha, partial, beta, C, ldc, D, ldd);
            return;
          }
        }
      }
      const dim3 grid(m >> 6, n >> 6, batch_count);
      hipLaunchKernelGGL((gfx803_sgemm_64x64_fast_kernel<TA, TB, false>), grid, block, 0, stream,
                         m, n, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                         beta, C, ldc, stride_c, D, ldd, stride_d);
      return;
    }
  }

  const dim3 grid((m + 63) >> 6, (n + 63) >> 6, batch_count);
  hipLaunchKernelGGL((gfx803_sgemm_generic_kernel<TA, TB>), grid, block, 0, stream,
                     m, n, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                     beta, C, ldc, stride_c, D, ldd, stride_d);
}

rocblas_status launch_gfx803_sgemm(
    rocblas_handle handle,
    rocblas_operation trans_a,
    rocblas_operation trans_b,
    int m, int n, int k,
    float alpha,
    const float* A, int lda, int64_t stride_a,
    const float* B, int ldb, int64_t stride_b,
    float beta,
    const float* C, int ldc, int64_t stride_c,
    float* D, int ldd, int64_t stride_d,
    int batch_count) {
  if (m < 0 || n < 0 || k < 0 || batch_count < 0) return rocblas_status_invalid_size;
  if (m == 0 || n == 0 || batch_count == 0) return rocblas_status_success;

  hipStream_t stream = nullptr;
  rocblas_get_stream(handle, &stream);

  const bool ta = (trans_a != rocblas_operation_none);
  const bool tb = (trans_b != rocblas_operation_none);

  if (!ta && !tb) {
    dispatch_sgemm_impl<false, false>(stream, m, n, k, alpha, A, lda, stride_a,
                                      B, ldb, stride_b, beta, C, ldc, stride_c, D, ldd, stride_d, batch_count);
  } else if (ta && !tb) {
    dispatch_sgemm_impl<true, false>(stream, m, n, k, alpha, A, lda, stride_a,
                                     B, ldb, stride_b, beta, C, ldc, stride_c, D, ldd, stride_d, batch_count);
  } else if (!ta && tb) {
    dispatch_sgemm_impl<false, true>(stream, m, n, k, alpha, A, lda, stride_a,
                                     B, ldb, stride_b, beta, C, ldc, stride_c, D, ldd, stride_d, batch_count);
  } else {
    dispatch_sgemm_impl<true, true>(stream, m, n, k, alpha, A, lda, stride_a,
                                    B, ldb, stride_b, beta, C, ldc, stride_c, D, ldd, stride_d, batch_count);
  }
  return (hipGetLastError() == hipSuccess) ? rocblas_status_success : rocblas_status_internal_error;
}

template <bool TA, bool TB>
void dispatch_hgemm_impl(
    hipStream_t stream,
    int m, int n, int k,
    float alpha,
    const __half* A, int lda, int64_t stride_a,
    const __half* B, int ldb, int64_t stride_b,
    float beta,
    const __half* C, int ldc, int64_t stride_c,
    __half* D, int ldd, int64_t stride_d,
    int batch_count) {
  if (alpha == 0.0f) k = 0;

  // Tier 0: Wave64 Skinny-GEMM / GEMV for m <= 16 or n <= 16
  if (k > 0 && A != nullptr && B != nullptr && D != nullptr && (n <= 16 || m <= 16)) {
    if (n <= 16) {
      dispatch_tier0_hgemm_canon<TA, TB>(
          stream, m, n, k, alpha, A, lda, stride_a, B, ldb, stride_b,
          beta, C, 1, ldc, stride_c, D, 1, ldd, stride_d, batch_count);
    } else {
      dispatch_tier0_hgemm_canon<!TB, !TA>(
          stream, n, m, k, alpha, B, ldb, stride_b, A, lda, stride_a,
          beta, C, ldc, 1, stride_c, D, ldd, 1, stride_d, batch_count);
    }
    return;
  }

  const bool cd_ok8 =
      D != nullptr && is_aligned8(D) && (ldd & 3) == 0 &&
      (batch_count == 1 || (stride_d & 3) == 0) &&
      (beta == 0.0f || C == nullptr ||
       (is_aligned8(C) && (ldc & 3) == 0 && (batch_count == 1 || (stride_c & 3) == 0)));

  const bool ab_ok16 =
      A != nullptr && B != nullptr &&
      is_aligned16(A) && is_aligned16(B) &&
      (lda & 7) == 0 && (ldb & 7) == 0 &&
      (batch_count == 1 || (((stride_a & 7) == 0) && ((stride_b & 7) == 0)));

  const bool ab_ok8 =
      A != nullptr && B != nullptr &&
      is_aligned8(A) && is_aligned8(B) &&
      (lda & 3) == 0 && (ldb & 3) == 0 &&
      (batch_count == 1 || (((stride_a & 3) == 0) && ((stride_b & 3) == 0)));

  const dim3 block(256, 1, 1);

  if (cd_ok8 && k >= 16 && (k & 15) == 0) {
    // Tier 1: 128x128x16 fast path & Split-K Tier 1
    if (ab_ok16 && (m & 127) == 0 && (n & 127) == 0) {
      const int64_t blocks_128 =
          static_cast<int64_t>(m >> 7) * static_cast<int64_t>(n >> 7) * static_cast<int64_t>(batch_count);
      if (blocks_128 >= 64) {
        const dim3 grid(m >> 7, n >> 7, batch_count);
        hipLaunchKernelGGL((gfx803_hgemm_128x128_fast_kernel<TA, TB, false>), grid, block, 0, stream,
                           m, n, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                           beta, C, ldc, stride_c, D, ldd, stride_d);
        return;
      }
      if (batch_count == 1 && k >= 1024 && blocks_128 < 64) {
        const int S = compute_split_k(m, n, k, static_cast<int>(blocks_128), 64, 128, 64);
        if (S >= 2) {
          const size_t need = static_cast<size_t>(S) * static_cast<size_t>(m) *
                              static_cast<size_t>(n) * sizeof(float);
          SplitKWorkspace& ws = SplitKWorkspace::instance();
          std::lock_guard<std::mutex> lock(ws.mu);
          float* partial = ws.acquire_locked(need, stream);
          if (partial != nullptr) {
            const dim3 grid1(m >> 7, n >> 7, S);
            hipLaunchKernelGGL((gfx803_hgemm_128x128_fast_kernel<TA, TB, true>), grid1, block, 0, stream,
                               m, n, k, alpha, A, lda, 0, B, ldb, 0,
                               0.0f, nullptr, 0, 0, reinterpret_cast<__half*>(partial), m, 0);
            const int total_vec4 = (m >> 2) * n;
            const dim3 grid2((total_vec4 + 255) >> 8, 1, 1);
            hipLaunchKernelGGL((gfx803_splitk_reduce_vec4_kernel<true>), grid2, block, 0, stream,
                               m, n, S, alpha, partial, beta, C, ldc, D, ldd);
            return;
          }
        }
      }
    }
    // Tier 2: 64x64x16 fast path & Split-K Tier 2
    if (ab_ok8 && (m & 63) == 0 && (n & 63) == 0) {
      const int64_t blocks_64 =
          static_cast<int64_t>(m >> 6) * static_cast<int64_t>(n >> 6) * static_cast<int64_t>(batch_count);
      if (batch_count == 1 && k >= 1024 && blocks_64 < 64) {
        const int S = compute_split_k(m, n, k, static_cast<int>(blocks_64), 128, 128, 32);
        if (S >= 2) {
          const size_t need = static_cast<size_t>(S) * static_cast<size_t>(m) *
                              static_cast<size_t>(n) * sizeof(float);
          SplitKWorkspace& ws = SplitKWorkspace::instance();
          std::lock_guard<std::mutex> lock(ws.mu);
          float* partial = ws.acquire_locked(need, stream);
          if (partial != nullptr) {
            const dim3 grid1(m >> 6, n >> 6, S);
            hipLaunchKernelGGL((gfx803_hgemm_64x64_fast_kernel<TA, TB, true>), grid1, block, 0, stream,
                               m, n, k, alpha, A, lda, 0, B, ldb, 0,
                               0.0f, nullptr, 0, 0, reinterpret_cast<__half*>(partial), m, 0);
            const int total_vec4 = (m >> 2) * n;
            const dim3 grid2((total_vec4 + 255) >> 8, 1, 1);
            hipLaunchKernelGGL((gfx803_splitk_reduce_vec4_kernel<true>), grid2, block, 0, stream,
                               m, n, S, alpha, partial, beta, C, ldc, D, ldd);
            return;
          }
        }
      }
      const dim3 grid(m >> 6, n >> 6, batch_count);
      hipLaunchKernelGGL((gfx803_hgemm_64x64_fast_kernel<TA, TB, false>), grid, block, 0, stream,
                         m, n, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                         beta, C, ldc, stride_c, D, ldd, stride_d);
      return;
    }
  }

  // Tier 3: Generic boundary-guarded 64x64x16 kernel
  const dim3 grid((m + 63) >> 6, (n + 63) >> 6, batch_count);
  hipLaunchKernelGGL((gfx803_hgemm_generic_kernel<TA, TB>), grid, block, 0, stream,
                     m, n, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                     beta, C, ldc, stride_c, D, ldd, stride_d);
}

rocblas_status launch_gfx803_hgemm(
    rocblas_handle handle,
    rocblas_operation trans_a,
    rocblas_operation trans_b,
    int m, int n, int k,
    float alpha,
    const __half* A, int lda, int64_t stride_a,
    const __half* B, int ldb, int64_t stride_b,
    float beta,
    const __half* C, int ldc, int64_t stride_c,
    __half* D, int ldd, int64_t stride_d,
    int batch_count) {
  if (m < 0 || n < 0 || k < 0 || batch_count < 0) return rocblas_status_invalid_size;
  if (m == 0 || n == 0 || batch_count == 0) return rocblas_status_success;

  hipStream_t stream = nullptr;
  rocblas_get_stream(handle, &stream);

  const bool ta = (trans_a != rocblas_operation_none);
  const bool tb = (trans_b != rocblas_operation_none);

  if (!ta && !tb) {
    dispatch_hgemm_impl<false, false>(stream, m, n, k, alpha, A, lda, stride_a,
                                      B, ldb, stride_b, beta, C, ldc, stride_c, D, ldd, stride_d, batch_count);
  } else if (ta && !tb) {
    dispatch_hgemm_impl<true, false>(stream, m, n, k, alpha, A, lda, stride_a,
                                     B, ldb, stride_b, beta, C, ldc, stride_c, D, ldd, stride_d, batch_count);
  } else if (!ta && tb) {
    dispatch_hgemm_impl<false, true>(stream, m, n, k, alpha, A, lda, stride_a,
                                     B, ldb, stride_b, beta, C, ldc, stride_c, D, ldd, stride_d, batch_count);
  } else {
    dispatch_hgemm_impl<true, true>(stream, m, n, k, alpha, A, lda, stride_a,
                                    B, ldb, stride_b, beta, C, ldc, stride_c, D, ldd, stride_d, batch_count);
  }
  return (hipGetLastError() == hipSuccess) ? rocblas_status_success : rocblas_status_internal_error;
}

template <typename Fn>
Fn resolve_next(const char* name) {
  return reinterpret_cast<Fn>(dlsym(RTLD_NEXT, name));
}

}  // namespace

extern "C" {

rocblas_status rocblas_sgemm(
    rocblas_handle handle,
    rocblas_operation trans_a,
    rocblas_operation trans_b,
    rocblas_int m,
    rocblas_int n,
    rocblas_int k,
    const float* alpha,
    const float* A,
    rocblas_int lda,
    const float* B,
    rocblas_int ldb,
    const float* beta,
    float* C,
    rocblas_int ldc) {
  float a_val = 1.0f, b_val = 0.0f;
  if (!read_scalar_f32(handle, alpha, &a_val) || !read_scalar_f32(handle, beta, &b_val)) {
    return rocblas_status_internal_error;
  }
  return launch_gfx803_sgemm(handle, trans_a, trans_b, m, n, k, a_val,
                             A, lda, 0, B, ldb, 0, b_val, C, ldc, 0, C, ldc, 0, 1);
}

rocblas_status rocblas_sgemm_strided_batched(
    rocblas_handle handle,
    rocblas_operation trans_a,
    rocblas_operation trans_b,
    rocblas_int m,
    rocblas_int n,
    rocblas_int k,
    const float* alpha,
    const float* A,
    rocblas_int lda,
    rocblas_stride stride_a,
    const float* B,
    rocblas_int ldb,
    rocblas_stride stride_b,
    const float* beta,
    float* C,
    rocblas_int ldc,
    rocblas_stride stride_c,
    rocblas_int batch_count) {
  float a_val = 1.0f, b_val = 0.0f;
  if (!read_scalar_f32(handle, alpha, &a_val) || !read_scalar_f32(handle, beta, &b_val)) {
    return rocblas_status_internal_error;
  }
  return launch_gfx803_sgemm(handle, trans_a, trans_b, m, n, k, a_val,
                             A, lda, stride_a, B, ldb, stride_b, b_val, C, ldc, stride_c, C, ldc, stride_c, batch_count);
}

rocblas_status rocblas_hgemm(
    rocblas_handle handle,
    rocblas_operation trans_a,
    rocblas_operation trans_b,
    rocblas_int m,
    rocblas_int n,
    rocblas_int k,
    const rocblas_half* alpha,
    const rocblas_half* A,
    rocblas_int lda,
    const rocblas_half* B,
    rocblas_int ldb,
    const rocblas_half* beta,
    rocblas_half* C,
    rocblas_int ldc) {
  if (hgemm_shim_enabled()) {
    float a_val = 1.0f, b_val = 0.0f;
    if (!read_scalar_f16(handle, alpha, &a_val) || !read_scalar_f16(handle, beta, &b_val)) {
      return rocblas_status_internal_error;
    }
    return launch_gfx803_hgemm(handle, trans_a, trans_b, m, n, k, a_val,
                               reinterpret_cast<const __half*>(A), lda, 0,
                               reinterpret_cast<const __half*>(B), ldb, 0,
                               b_val,
                               reinterpret_cast<const __half*>(C), ldc, 0,
                               reinterpret_cast<__half*>(C), ldc, 0, 1);
  }
  using Fn = decltype(&rocblas_hgemm);
  static Fn real_fn = resolve_next<Fn>("rocblas_hgemm");
  if (!real_fn) return rocblas_status_internal_error;
  return real_fn(handle, trans_a, trans_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}

rocblas_status rocblas_hgemm_strided_batched(
    rocblas_handle handle,
    rocblas_operation trans_a,
    rocblas_operation trans_b,
    rocblas_int m,
    rocblas_int n,
    rocblas_int k,
    const rocblas_half* alpha,
    const rocblas_half* A,
    rocblas_int lda,
    rocblas_stride stride_a,
    const rocblas_half* B,
    rocblas_int ldb,
    rocblas_stride stride_b,
    const rocblas_half* beta,
    rocblas_half* C,
    rocblas_int ldc,
    rocblas_stride stride_c,
    rocblas_int batch_count) {
  if (hgemm_shim_enabled()) {
    float a_val = 1.0f, b_val = 0.0f;
    if (!read_scalar_f16(handle, alpha, &a_val) || !read_scalar_f16(handle, beta, &b_val)) {
      return rocblas_status_internal_error;
    }
    return launch_gfx803_hgemm(handle, trans_a, trans_b, m, n, k, a_val,
                               reinterpret_cast<const __half*>(A), lda, stride_a,
                               reinterpret_cast<const __half*>(B), ldb, stride_b,
                               b_val,
                               reinterpret_cast<const __half*>(C), ldc, stride_c,
                               reinterpret_cast<__half*>(C), ldc, stride_c, batch_count);
  }
  using Fn = decltype(&rocblas_hgemm_strided_batched);
  static Fn real_fn = resolve_next<Fn>("rocblas_hgemm_strided_batched");
  if (!real_fn) return rocblas_status_internal_error;
  return real_fn(handle, trans_a, trans_b, m, n, k, alpha, A, lda, stride_a,
                 B, ldb, stride_b, beta, C, ldc, stride_c, batch_count);
}

rocblas_status rocblas_gemm_ex(
    rocblas_handle handle,
    rocblas_operation trans_a,
    rocblas_operation trans_b,
    rocblas_int m,
    rocblas_int n,
    rocblas_int k,
    const void* alpha,
    const void* a,
    rocblas_datatype a_type,
    rocblas_int lda,
    const void* b,
    rocblas_datatype b_type,
    rocblas_int ldb,
    const void* beta,
    const void* c,
    rocblas_datatype c_type,
    rocblas_int ldc,
    void* d,
    rocblas_datatype d_type,
    rocblas_int ldd,
    rocblas_datatype compute_type,
    rocblas_gemm_algo algo,
    int32_t solution_index,
    uint32_t flags) {
  if (a_type == rocblas_datatype_f32_r && b_type == rocblas_datatype_f32_r &&
      c_type == rocblas_datatype_f32_r && d_type == rocblas_datatype_f32_r &&
      compute_type == rocblas_datatype_f32_r) {
    float a_val = 1.0f, b_val = 0.0f;
    if (!read_scalar_f32(handle, alpha, &a_val) || !read_scalar_f32(handle, beta, &b_val)) {
      return rocblas_status_internal_error;
    }
    return launch_gfx803_sgemm(
        handle, trans_a, trans_b, m, n, k, a_val,
        static_cast<const float*>(a), lda, 0,
        static_cast<const float*>(b), ldb, 0,
        b_val,
        static_cast<const float*>(c), ldc, 0,
        static_cast<float*>(d), ldd, 0, 1);
  }
  if (hgemm_shim_enabled() &&
      a_type == rocblas_datatype_f16_r && b_type == rocblas_datatype_f16_r &&
      c_type == rocblas_datatype_f16_r && d_type == rocblas_datatype_f16_r &&
      (compute_type == rocblas_datatype_f32_r || compute_type == rocblas_datatype_f16_r)) {
    float a_val = 1.0f, b_val = 0.0f;
    const bool ok = (compute_type == rocblas_datatype_f32_r)
        ? (read_scalar_f32(handle, alpha, &a_val) && read_scalar_f32(handle, beta, &b_val))
        : (read_scalar_f16(handle, alpha, &a_val) && read_scalar_f16(handle, beta, &b_val));
    if (!ok) return rocblas_status_internal_error;
    return launch_gfx803_hgemm(
        handle, trans_a, trans_b, m, n, k, a_val,
        static_cast<const __half*>(a), lda, 0,
        static_cast<const __half*>(b), ldb, 0,
        b_val,
        static_cast<const __half*>(c), ldc, 0,
        static_cast<__half*>(d), ldd, 0, 1);
  }
  using Fn = decltype(&rocblas_gemm_ex);
  static Fn real_fn = resolve_next<Fn>("rocblas_gemm_ex");
  if (!real_fn) return rocblas_status_internal_error;
  return real_fn(handle, trans_a, trans_b, m, n, k, alpha, a, a_type, lda,
                 b, b_type, ldb, beta, c, c_type, ldc, d, d_type, ldd,
                 compute_type, algo, solution_index, flags);
}

rocblas_status rocblas_gemm_strided_batched_ex(
    rocblas_handle handle,
    rocblas_operation trans_a,
    rocblas_operation trans_b,
    rocblas_int m,
    rocblas_int n,
    rocblas_int k,
    const void* alpha,
    const void* a,
    rocblas_datatype a_type,
    rocblas_int lda,
    rocblas_stride stride_a,
    const void* b,
    rocblas_datatype b_type,
    rocblas_int ldb,
    rocblas_stride stride_b,
    const void* beta,
    const void* c,
    rocblas_datatype c_type,
    rocblas_int ldc,
    rocblas_stride stride_c,
    void* d,
    rocblas_datatype d_type,
    rocblas_int ldd,
    rocblas_stride stride_d,
    rocblas_int batch_count,
    rocblas_datatype compute_type,
    rocblas_gemm_algo algo,
    int32_t solution_index,
    uint32_t flags) {
  if (a_type == rocblas_datatype_f32_r && b_type == rocblas_datatype_f32_r &&
      c_type == rocblas_datatype_f32_r && d_type == rocblas_datatype_f32_r &&
      compute_type == rocblas_datatype_f32_r) {
    float a_val = 1.0f, b_val = 0.0f;
    if (!read_scalar_f32(handle, alpha, &a_val) || !read_scalar_f32(handle, beta, &b_val)) {
      return rocblas_status_internal_error;
    }
    return launch_gfx803_sgemm(
        handle, trans_a, trans_b, m, n, k, a_val,
        static_cast<const float*>(a), lda, stride_a,
        static_cast<const float*>(b), ldb, stride_b,
        b_val,
        static_cast<const float*>(c), ldc, stride_c,
        static_cast<float*>(d), ldd, stride_d, batch_count);
  }
  if (hgemm_shim_enabled() &&
      a_type == rocblas_datatype_f16_r && b_type == rocblas_datatype_f16_r &&
      c_type == rocblas_datatype_f16_r && d_type == rocblas_datatype_f16_r &&
      (compute_type == rocblas_datatype_f32_r || compute_type == rocblas_datatype_f16_r)) {
    float a_val = 1.0f, b_val = 0.0f;
    const bool ok = (compute_type == rocblas_datatype_f32_r)
        ? (read_scalar_f32(handle, alpha, &a_val) && read_scalar_f32(handle, beta, &b_val))
        : (read_scalar_f16(handle, alpha, &a_val) && read_scalar_f16(handle, beta, &b_val));
    if (!ok) return rocblas_status_internal_error;
    return launch_gfx803_hgemm(
        handle, trans_a, trans_b, m, n, k, a_val,
        static_cast<const __half*>(a), lda, stride_a,
        static_cast<const __half*>(b), ldb, stride_b,
        b_val,
        static_cast<const __half*>(c), ldc, stride_c,
        static_cast<__half*>(d), ldd, stride_d, batch_count);
  }
  using Fn = decltype(&rocblas_gemm_strided_batched_ex);
  static Fn real_fn = resolve_next<Fn>("rocblas_gemm_strided_batched_ex");
  if (!real_fn) return rocblas_status_internal_error;
  return real_fn(handle, trans_a, trans_b, m, n, k, alpha, a, a_type, lda, stride_a,
                 b, b_type, ldb, stride_b, beta, c, c_type, ldc, stride_c,
                 d, d_type, ldd, stride_d, batch_count, compute_type, algo, solution_index, flags);
}

}  // extern "C"
