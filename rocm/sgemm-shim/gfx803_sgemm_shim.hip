// Clean-room, standalone, high-throughput FP32 SGEMM LD_PRELOAD shim for AMD Polaris (gfx803).
//
// Why this exists:
//   ROCm 10.x rocBLAS/Tensile dropped gfx803 FP32 SGEMM assembly kernels, causing Tensile lookup
//   failures or slow fallbacks on Polaris. This standalone MIT-licensed HIP library intercepts
//   FP32 rocblas_sgemm, rocblas_sgemm_strided_batched, rocblas_gemm_ex, and
//   rocblas_gemm_strided_batched_ex calls via LD_PRELOAD and dispatches Polaris-tuned GCN4 HIP
//   kernels compiled directly for gfx803, while forwarding all non-FP32 calls (FP16, INT8, BF16,
//   FP64) untouched to the real librocblas.so via dlsym(RTLD_NEXT, ...).
//
// Polaris (gfx803) Microarchitecture Optimizations:
//   1. Full-rate v_mac_f32 (`acc += a * b`) instead of quarter-rate v_fma_f32 (`fmaf`).
//   2. 3-tier kernel dispatch:
//      - Tier 1 (large aligned): 128x128x16 block tile, 8x8 thread micro-tile, 256 threads
//        (4 Wave64s, 2x2 wave tiling), double-buffered 32 KB LDS + register prefetching,
//        108-109 VGPRs, 0 spills, 2 waves/SIMD (8 waves/CU), L2 workgroup swizzling.
//      - Tier 2 (small/medium aligned): 64x64x16 block tile, 4x4 thread micro-tile, 256 threads,
//        double-buffered 16 KB LDS + register prefetching, ~44 VGPRs, 0 spills, 4 waves/SIMD.
//      - Tier 3 (generic tail / unaligned): 64x64x16 boundary-guarded kernel with coalesced
//        global loads for all 4 transpose layouts, bank-conflict-free float4 LDS reads, and
//        v_mac_f32. Safely handles arbitrary M/N/K (including K=0), odd strides, and unaligned
//        pointers with zero AMDGPU VM faults.
//   3. Transpose-aware coalesced float4 global loads (`flat_load_dwordx4`) and bank-conflict-free
//      float4 LDS reads (`ds_read_b128`) across all 4 layouts (NN, NT, TN, TT).
//
// Build:
//   make -C rocm/sgemm-shim
// Use:
//   LD_PRELOAD=/path/to/libgfx803_sgemm_shim.so python ...

#include <dlfcn.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

__device__ __forceinline__ void mma_8x8_subtiled(
    float (&acc)[8][8],
    const float4& ra0, const float4& ra1,
    const float4& rb0, const float4& rb1) {
  // Ordered as 4x4 sub-tiles (ra0*rb0, ra1*rb0, ra0*rb1, ra1*rb1) to minimize lgkmcnt stalls.
  // Uses `+= a * b` (NOT fmaf) so LLVM emits full-rate GCN4 `v_mac_f32_e32` on gfx803.
  acc[0][0] += ra0.x * rb0.x; acc[0][1] += ra0.x * rb0.y; acc[0][2] += ra0.x * rb0.z; acc[0][3] += ra0.x * rb0.w;
  acc[1][0] += ra0.y * rb0.x; acc[1][1] += ra0.y * rb0.y; acc[1][2] += ra0.y * rb0.z; acc[1][3] += ra0.y * rb0.w;
  acc[2][0] += ra0.z * rb0.x; acc[2][1] += ra0.z * rb0.y; acc[2][2] += ra0.z * rb0.z; acc[2][3] += ra0.z * rb0.w;
  acc[3][0] += ra0.w * rb0.x; acc[3][1] += ra0.w * rb0.y; acc[3][2] += ra0.w * rb0.z; acc[3][3] += ra0.w * rb0.w;

  acc[4][0] += ra1.x * rb0.x; acc[4][1] += ra1.x * rb0.y; acc[4][2] += ra1.x * rb0.z; acc[4][3] += ra1.x * rb0.w;
  acc[5][0] += ra1.y * rb0.x; acc[5][1] += ra1.y * rb0.y; acc[5][2] += ra1.y * rb0.z; acc[5][3] += ra1.y * rb0.w;
  acc[6][0] += ra1.z * rb0.x; acc[6][1] += ra1.z * rb0.y; acc[6][2] += ra1.z * rb0.z; acc[6][3] += ra1.z * rb0.w;
  acc[7][0] += ra1.w * rb0.x; acc[7][1] += ra1.w * rb0.y; acc[7][2] += ra1.w * rb0.z; acc[7][3] += ra1.w * rb0.w;

  acc[0][4] += ra0.x * rb1.x; acc[0][5] += ra0.x * rb1.y; acc[0][6] += ra0.x * rb1.z; acc[0][7] += ra0.x * rb1.w;
  acc[1][4] += ra0.y * rb1.x; acc[1][5] += ra0.y * rb1.y; acc[1][6] += ra0.y * rb1.z; acc[1][7] += ra0.y * rb1.w;
  acc[2][4] += ra0.z * rb1.x; acc[2][5] += ra0.z * rb1.y; acc[2][6] += ra0.z * rb1.z; acc[2][7] += ra0.z * rb1.w;
  acc[3][4] += ra0.w * rb1.x; acc[3][5] += ra0.w * rb1.y; acc[3][6] += ra0.w * rb1.z; acc[3][7] += ra0.w * rb1.w;

  acc[4][4] += ra1.x * rb1.x; acc[4][5] += ra1.x * rb1.y; acc[4][6] += ra1.x * rb1.z; acc[4][7] += ra1.x * rb1.w;
  acc[5][4] += ra1.y * rb1.x; acc[5][5] += ra1.y * rb1.y; acc[5][6] += ra1.y * rb1.z; acc[5][7] += ra1.y * rb1.w;
  acc[6][4] += ra1.z * rb1.x; acc[6][5] += ra1.z * rb1.y; acc[6][6] += ra1.z * rb1.z; acc[6][7] += ra1.z * rb1.w;
  acc[7][4] += ra1.w * rb1.x; acc[7][5] += ra1.w * rb1.y; acc[7][6] += ra1.w * rb1.z; acc[7][7] += ra1.w * rb1.w;
}

// ============================================================================
// Tier 1: Aligned 128x128x16 Double-Buffered Fast Kernel (256 threads, 8x8/thread)
//   - Exact 32 KB LDS (2 blocks/CU = 8 waves/CU = 2 waves/SIMD on Polaris)
//   - 108-109 VGPRs, 0 spills, 1 __syncthreads() per K-tile
//   - Full float4 global loads & stores + bank-conflict-free ds_read_b128
//   - L2 workgroup swizzling (SWIZZLE_M = 8)
//   Requires: m % 128 == 0, n % 128 == 0, k >= 16 && k % 16 == 0,
//             16-byte aligned pointers and 4-element aligned ld/strides.
// ============================================================================
template <bool TransA, bool TransB>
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

  const int batch = blockIdx.z;
  const float* Ab = A + static_cast<int64_t>(batch) * stride_a;
  const float* Bb = B + static_cast<int64_t>(batch) * stride_b;
  const float* Cb = C ? (C + static_cast<int64_t>(batch) * stride_c) : nullptr;
  float* Db = D + static_cast<int64_t>(batch) * stride_d;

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
  const int out_m0 = (wave_id & 1) * 64 + (lane_id & 7) * 4;
  const int out_n0 = (wave_id >> 1) * 64 + (lane_id >> 3) * 4;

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
    if constexpr (!TransA) {
      *reinterpret_cast<float4*>(&As[buf][a_k][a_m0]) = v0;
      *reinterpret_cast<float4*>(&As[buf][a_k + 8][a_m0]) = v1;
    } else {
      As[buf][a_k + 0][a_m0] = v0.x;
      As[buf][a_k + 1][a_m0] = v0.y;
      As[buf][a_k + 2][a_m0] = v0.z;
      As[buf][a_k + 3][a_m0] = v0.w;
      As[buf][a_k + 0][a_m0 + 64] = v1.x;
      As[buf][a_k + 1][a_m0 + 64] = v1.y;
      As[buf][a_k + 2][a_m0 + 64] = v1.z;
      As[buf][a_k + 3][a_m0 + 64] = v1.w;
    }
  };
  auto storeBs = [&](int buf, float4 v0, float4 v1) {
    if constexpr (TransB) {
      *reinterpret_cast<float4*>(&Bs[buf][b_k][b_n0]) = v0;
      *reinterpret_cast<float4*>(&Bs[buf][b_k + 8][b_n0]) = v1;
    } else {
      Bs[buf][b_k + 0][b_n0] = v0.x;
      Bs[buf][b_k + 1][b_n0] = v0.y;
      Bs[buf][b_k + 2][b_n0] = v0.z;
      Bs[buf][b_k + 3][b_n0] = v0.w;
      Bs[buf][b_k + 0][b_n0 + 64] = v1.x;
      Bs[buf][b_k + 1][b_n0 + 64] = v1.y;
      Bs[buf][b_k + 2][b_n0 + 64] = v1.z;
      Bs[buf][b_k + 3][b_n0 + 64] = v1.w;
    }
  };

  float acc[8][8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j)
      acc[i][j] = 0.0f;

  // Prologue: load first BK tile into LDS buffer 0
  float4 pA0 = *reinterpret_cast<const float4*>(ptrA);
  float4 pA1 = *reinterpret_cast<const float4*>(ptrA + deltaA);
  float4 pB0 = *reinterpret_cast<const float4*>(ptrB);
  float4 pB1 = *reinterpret_cast<const float4*>(ptrB + deltaB);
  storeAs(0, pA0, pA1);
  storeBs(0, pB0, pB1);
  __syncthreads();

  int buf = 0;
  const int num_tiles = k / BK;
  for (int tile = 0; tile < num_tiles; ++tile) {
    // Issue global prefetches for next K-tile to overlap with 1024 FMAs below
    if (tile + 1 < num_tiles) {
      ptrA += stepA;
      ptrB += stepB;
      pA0 = *reinterpret_cast<const float4*>(ptrA);
      pA1 = *reinterpret_cast<const float4*>(ptrA + deltaA);
      pB0 = *reinterpret_cast<const float4*>(ptrB);
      pB1 = *reinterpret_cast<const float4*>(ptrB + deltaB);
    }

    const float* pAs = &As[buf][0][out_m0];
    const float* pBs = &Bs[buf][0][out_n0];

    // Keep unroll=1 so LLVM does not hoist all 16 kk loads and blow past 128 VGPRs
#pragma unroll 1
    for (int kk = 0; kk < BK; ++kk) {
      const float4 ra0 = *reinterpret_cast<const float4*>(pAs);
      const float4 rb0 = *reinterpret_cast<const float4*>(pBs);
      const float4 ra1 = *reinterpret_cast<const float4*>(pAs + 32);
      const float4 rb1 = *reinterpret_cast<const float4*>(pBs + 32);
      pAs += BM;
      pBs += BN;
      mma_8x8_subtiled(acc, ra0, ra1, rb0, rb1);
    }

    if (tile + 1 < num_tiles) {
      const int next_buf = buf ^ 1;
      storeAs(next_buf, pA0, pA1);
      storeBs(next_buf, pB0, pB1);
      __syncthreads();
      buf = next_buf;
    }
  }

  // Vectorized float4 epilogue along M (contiguous in column-major D)
  auto store_col4 = [&](int col, int row4, float v0, float v1, float v2, float v3) {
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
// Tier 2: Aligned 64x64x16 Double-Buffered Fast Kernel (256 threads, 4x4/thread)
//   - Exact 16 KB LDS, ~44 VGPRs, 0 spills, 4 waves/SIMD (16 waves/CU)
//   - Saturates all 32 CUs on small/medium aligned shapes (256..768, batched)
// ============================================================================
template <bool TransA, bool TransB>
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

  const int batch = blockIdx.z;
  const float* Ab = A + static_cast<int64_t>(batch) * stride_a;
  const float* Bb = B + static_cast<int64_t>(batch) * stride_b;
  const float* Cb = C ? (C + static_cast<int64_t>(batch) * stride_c) : nullptr;
  float* Db = D + static_cast<int64_t>(batch) * stride_d;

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

  float4 pA = *reinterpret_cast<const float4*>(ptrA);
  float4 pB = *reinterpret_cast<const float4*>(ptrB);
  storeAs(0, pA);
  storeBs(0, pB);
  __syncthreads();

  int buf = 0;
  const int num_tiles = k / BK;
  for (int tile = 0; tile < num_tiles; ++tile) {
    if (tile + 1 < num_tiles) {
      ptrA += stepA;
      ptrB += stepB;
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

// ============================================================================
// Tier 3: Generic Boundary-Guarded 64x64x16 Kernel (handles ALL odd/unaligned cases)
//   - Coalesced global loads for all 4 transpose layouts (NN, NT, TN, TT)
//   - Vectorized float4 LDS reads (`ds_read_b128`) + full-rate `v_mac_f32`
//   - Handles arbitrary M, N, K (including K=0), arbitrary ld/stride, unaligned ptrs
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
  constexpr int AS_STRIDE = BM + 4;  // 16-byte aligned for ds_read_b128, bank-conflict-free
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

  // Map threads along each matrix's contiguous dimension for coalesced loads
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

inline bool is_aligned16(const void* p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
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
  const bool ptrs_ok =
      A != nullptr && B != nullptr && D != nullptr &&
      is_aligned16(A) && is_aligned16(B) && is_aligned16(D) &&
      (lda & 3) == 0 && (ldb & 3) == 0 && (ldd & 3) == 0 &&
      (batch_count == 1 || (((stride_a & 3) == 0) && ((stride_b & 3) == 0) && ((stride_d & 3) == 0))) &&
      (beta == 0.0f || C == nullptr ||
       (is_aligned16(C) && (ldc & 3) == 0 && (batch_count == 1 || (stride_c & 3) == 0)));

  const dim3 block(256, 1, 1);

  if (ptrs_ok && k >= 16 && (k & 15) == 0) {
    // Tier 1: 128x128 fast path when enough blocks exist to saturate 32 Polaris CUs (>= 64 blocks)
    if ((m & 127) == 0 && (n & 127) == 0) {
      const int64_t blocks_128 =
          static_cast<int64_t>(m >> 7) * static_cast<int64_t>(n >> 7) * static_cast<int64_t>(batch_count);
      if (blocks_128 >= 64) {
        const dim3 grid(m >> 7, n >> 7, batch_count);
        hipLaunchKernelGGL((gfx803_sgemm_128x128_fast_kernel<TA, TB>), grid, block, 0, stream,
                           m, n, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                           beta, C, ldc, stride_c, D, ldd, stride_d);
        return;
      }
    }
    // Tier 2: 64x64 fast path (4 waves/SIMD, 16 KB LDS) for small/medium aligned shapes
    if ((m & 63) == 0 && (n & 63) == 0) {
      const dim3 grid(m >> 6, n >> 6, batch_count);
      hipLaunchKernelGGL((gfx803_sgemm_64x64_fast_kernel<TA, TB>), grid, block, 0, stream,
                         m, n, k, alpha, A, lda, stride_a, B, ldb, stride_b,
                         beta, C, ldc, stride_c, D, ldd, stride_d);
      return;
    }
  }

  // Tier 3: Generic boundary-guarded 64x64 kernel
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
  using Fn = decltype(&rocblas_gemm_strided_batched_ex);
  static Fn real_fn = resolve_next<Fn>("rocblas_gemm_strided_batched_ex");
  if (!real_fn) return rocblas_status_internal_error;
  return real_fn(handle, trans_a, trans_b, m, n, k, alpha, a, a_type, lda, stride_a,
                 b, b_type, ldb, stride_b, beta, c, c_type, ldc, stride_c,
                 d, d_type, ldd, stride_d, batch_count, compute_type, algo, solution_index, flags);
}

}  // extern "C"
