// Clean-room MIT native HIP Wave64 W4A16 (INT4 packed weight, FP16 activation)
// on-the-fly dequantization + GEMV/Linear kernel for AMD Polaris (gfx803).
//
// Design goals:
//   1. Zero PyTorch / libtorch C++ ABI dependency: exports a plain `extern "C"` C ABI
//      (`gfx803_w4a16_linear_f16`) loaded via ctypes.CDLL so the compiled `.so` works
//      across PyTorch versions without rebuilds.
//   2. Compact, standard, zero-padding packed weight layout:
//        - qweight: uint32_t[N, K/8] row-major (8x unsigned 4-bit nibbles q0..q7,
//                   q_i = (word >> (4 * i)) & 0xF)
//        - scales:  __half[N, K/group_size] row-major
//        - zeros:   NULL (symmetric zero=8.0f) or __half[N, K/group_size] row-major
//        - bias:    NULL or __half[N] fused into the epilogue
//        - dequant: w = (float(q) - z) * scale
//   3. Polaris GCN4 (gfx803) microarchitecture tuning:
//        - Wave64 native (warpSize == 64): 1 Wave64 per output row, 4 waves (256 threads)
//          per workgroup -> 4 output rows/workgroup sharing L1-cached X rows.
//        - Tier-0 vectorized decode/small-batch GEMV:
//            * VEC32 (`uint4`, 32 INT4 weights/lane = 2048 weights/Wave64 step) for K >= 2048
//              (K % 32 == 0, power-of-two group_size >= 32, 16-byte aligned).
//            * VEC16 (`uint2`, 16 INT4 weights/lane = 1024 weights/Wave64 step) for smaller K
//              (K % 16 == 0, power-of-two group_size >= 16).
//            * Generic fallback for arbitrary K % 8 == 0, arbitrary group_size, or unaligned ptrs.
//        - Because every lane processes 16 or 32 contiguous K weights aligned to group_size,
//          all weights in one lane step belong to ONE quantization group (zero boundary checks).
//        - Specialized M_TILE in {1, 2, 4, 8}:
//            * M_TILE == 1 uses algebraic group factoring:
//                acc_q += x * float(q); sum_x += x;
//                acc   += scale * (acc_q + (-zero) * sum_x);
//              saving 32 subtracts + 32 multiplies per lane per group with pure `v_mac_f32`.
//            * M_TILE in {2, 4, 8} dequantizes 4-weight half-words (`w = (-z*s) + q*s`)
//              once in registers and reuses them across all M_TILE input rows with pure `v_mac_f32`.
//        - Full-rate 1-cycle `v_mac_f32` (compiled with `-ffp-contract=off` -> 0 `v_fma_f32`).
//        - Zero-LDS Wave64 reduction via 5x `ds_swizzle_b32` + 1x `ds_bpermute_b32`.
//        - Zero VGPR spills, zero SGPR spills, zero scratch memory across every emitted kernel.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kWaveSize = 64;
constexpr int kWavesPerBlock = 4;
constexpr int kThreadsPerBlock = kWaveSize * kWavesPerBlock;  // 256

template <typename T>
__device__ __forceinline__ T* make_uniform_ptr(T* ptr) {
  // Move wave-uniform 64-bit addresses into SGPRs to keep VGPR pressure minimal.
  const uintptr_t u = reinterpret_cast<uintptr_t>(ptr);
  const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u));
  const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32));
  return reinterpret_cast<T*>((static_cast<uintptr_t>(hi) << 32) | lo);
}

template <int XOR_MASK>
__device__ __forceinline__ float shfl_xor_swizzle(float val) {
  // Single-instruction GCN4 `ds_swizzle_b32` within each 32-lane half of Wave64.
  constexpr int kPattern = 0x1F | (XOR_MASK << 10);
  int bits;
  memcpy(&bits, &val, sizeof(bits));
  bits = __builtin_amdgcn_ds_swizzle(bits, kPattern);
  float out;
  memcpy(&out, &bits, sizeof(out));
  return out;
}

__device__ __forceinline__ float wave64_reduce_sum(float val, int lane) {
  val += shfl_xor_swizzle<16>(val);
  val += shfl_xor_swizzle<8>(val);
  val += shfl_xor_swizzle<4>(val);
  val += shfl_xor_swizzle<2>(val);
  val += shfl_xor_swizzle<1>(val);

  int bits;
  memcpy(&bits, &val, sizeof(bits));
  const int other_bits = __builtin_amdgcn_ds_bpermute((lane ^ 32) << 2, bits);
  float other;
  memcpy(&other, &other_bits, sizeof(other));
  return val + other;
}

__device__ __forceinline__ float2 unpack_half2_bits(uint32_t bits) {
  __half2 h2;
  memcpy(&h2, &bits, sizeof(uint32_t));
  return __half22float2(h2);
}

// Factored accumulation for a single 32-bit packed word (8 INT4 weights) against 8 FP16 inputs.
// Computes acc_q += sum(x_i * float(q_i)) and sum_x += sum(x_i) using pure v_mac_f32 + v_add_f32.
__device__ __forceinline__ void accum_word_factored(
    uint32_t word, uint4 x8, float& acc_q, float& sum_x) {
  const float2 x01 = unpack_half2_bits(x8.x);
  acc_q += x01.x * static_cast<float>((word >>  0) & 0xFu);
  acc_q += x01.y * static_cast<float>((word >>  4) & 0xFu);
  sum_x += x01.x;
  sum_x += x01.y;

  const float2 x23 = unpack_half2_bits(x8.y);
  acc_q += x23.x * static_cast<float>((word >>  8) & 0xFu);
  acc_q += x23.y * static_cast<float>((word >> 12) & 0xFu);
  sum_x += x23.x;
  sum_x += x23.y;

  const float2 x45 = unpack_half2_bits(x8.z);
  acc_q += x45.x * static_cast<float>((word >> 16) & 0xFu);
  acc_q += x45.y * static_cast<float>((word >> 20) & 0xFu);
  sum_x += x45.x;
  sum_x += x45.y;

  const float2 x67 = unpack_half2_bits(x8.w);
  acc_q += x67.x * static_cast<float>((word >> 24) & 0xFu);
  acc_q += x67.y * static_cast<float>((word >> 28) & 0xFu);
  sum_x += x67.x;
  sum_x += x67.y;
}

// Dequantize 4 INT4 weights (16 bits) into 4 float registers: w_i = neg_zs + float(q_i) * s.
__device__ __forceinline__ void dequant_halfword_4(
    uint32_t hw16, float s, float neg_zs, float& w0, float& w1, float& w2, float& w3) {
  w0 = neg_zs;
  w0 += static_cast<float>((hw16 >>  0) & 0xFu) * s;
  w1 = neg_zs;
  w1 += static_cast<float>((hw16 >>  4) & 0xFu) * s;
  w2 = neg_zs;
  w2 += static_cast<float>((hw16 >>  8) & 0xFu) * s;
  w3 = neg_zs;
  w3 += static_cast<float>((hw16 >> 12) & 0xFu) * s;
}

__device__ __forceinline__ void accum_x4_dot_w4(
    uint2 x4, float w0, float w1, float w2, float w3, float& acc) {
  const float2 x01 = unpack_half2_bits(x4.x);
  acc += x01.x * w0;
  acc += x01.y * w1;
  const float2 x23 = unpack_half2_bits(x4.y);
  acc += x23.x * w2;
  acc += x23.y * w3;
}

template <int M_TILE>
__device__ __forceinline__ void process_word_multi_m(
    uint32_t word,
    float s,
    float neg_zs,
    const __half* const x_rows[M_TILE],
    int k_word,
    float acc[M_TILE]) {
  // Low 4 weights (nibbles 0..3) reused across all M_TILE rows (2 VGPRs/row for uint2 X loads)
  float w0, w1, w2, w3;
  dequant_halfword_4(word & 0xFFFFu, s, neg_zs, w0, w1, w2, w3);
  #pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    const uint2 x4 = *reinterpret_cast<const uint2*>(x_rows[m] + k_word);
    accum_x4_dot_w4(x4, w0, w1, w2, w3, acc[m]);
  }
  // High 4 weights (nibbles 4..7) reused across all M_TILE rows
  dequant_halfword_4(word >> 16, s, neg_zs, w0, w1, w2, w3);
  #pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    const uint2 x4 = *reinterpret_cast<const uint2*>(x_rows[m] + k_word + 4);
    accum_x4_dot_w4(x4, w0, w1, w2, w3, acc[m]);
  }
}

template <int M_TILE>
__device__ __forceinline__ void process_vec32_lane(
    const uint32_t* qw_row,
    const __half* s_row,
    const __half* z_row,
    const __half* const x_rows[M_TILE],
    int k_lane,
    int group_shift,
    float acc[M_TILE]) {
  const int g = k_lane >> group_shift;
  const uint4 qw = *reinterpret_cast<const uint4*>(qw_row + (k_lane >> 3));
  const float s = __half2float(s_row[g]);
  const float z = (z_row != nullptr) ? __half2float(z_row[g]) : 8.0f;

  if constexpr (M_TILE == 1) {
    float acc_q = 0.0f;
    float sum_x = 0.0f;
    const uint4* xv = reinterpret_cast<const uint4*>(x_rows[0] + k_lane);
    #pragma nounroll
    for (int wi = 0; wi < 4; ++wi) {
      const uint32_t w = (wi == 0) ? qw.x : ((wi == 1) ? qw.y : ((wi == 2) ? qw.z : qw.w));
      accum_word_factored(w, xv[wi], acc_q, sum_x);
    }
    acc_q += (-z) * sum_x;
    acc[0] += s * acc_q;
  } else {
    const float neg_zs = (-z) * s;
    #pragma nounroll
    for (int wi = 0; wi < 4; ++wi) {
      const uint32_t w = (wi == 0) ? qw.x : ((wi == 1) ? qw.y : ((wi == 2) ? qw.z : qw.w));
      process_word_multi_m<M_TILE>(w, s, neg_zs, x_rows, k_lane + wi * 8, acc);
    }
  }
}

template <int M_TILE>
__device__ __forceinline__ void process_vec16_lane(
    const uint32_t* qw_row,
    const __half* s_row,
    const __half* z_row,
    const __half* const x_rows[M_TILE],
    int k_lane,
    int group_shift,
    float acc[M_TILE]) {
  const int g = k_lane >> group_shift;
  const uint2 qw = *reinterpret_cast<const uint2*>(qw_row + (k_lane >> 3));
  const float s = __half2float(s_row[g]);
  const float z = (z_row != nullptr) ? __half2float(z_row[g]) : 8.0f;

  if constexpr (M_TILE == 1) {
    float acc_q = 0.0f;
    float sum_x = 0.0f;
    const uint4* xv = reinterpret_cast<const uint4*>(x_rows[0] + k_lane);
    #pragma nounroll
    for (int wi = 0; wi < 2; ++wi) {
      const uint32_t w = (wi == 0) ? qw.x : qw.y;
      accum_word_factored(w, xv[wi], acc_q, sum_x);
    }
    acc_q += (-z) * sum_x;
    acc[0] += s * acc_q;
  } else {
    const float neg_zs = (-z) * s;
    #pragma nounroll
    for (int wi = 0; wi < 2; ++wi) {
      const uint32_t w = (wi == 0) ? qw.x : qw.y;
      process_word_multi_m<M_TILE>(w, s, neg_zs, x_rows, k_lane + wi * 8, acc);
    }
  }
}

// -----------------------------------------------------------------------------
// Tier-0 Fast Vectorized Kernel: VEC32 (`uint4` = 32 INT4 weights / lane)
//   - 1 Wave64 per output row n, 4 waves/block -> 4 output rows/block.
//   - 2,048 weights per Wave64 step in the unguarded main loop + 1 guarded tail.
//   - Preconditions: K % 32 == 0, power-of-two group_size >= 32, K % group_size == 0,
//                    16-byte aligned X and qweight.
// -----------------------------------------------------------------------------
template <int M_TILE>
__global__ __launch_bounds__(kThreadsPerBlock, 4) void w4a16_vec32_kernel(
    const __half* __restrict__ X,
    const uint32_t* __restrict__ qweight,
    const __half* __restrict__ scales,
    const __half* __restrict__ zeros,
    const __half* __restrict__ bias,
    __half* __restrict__ Y,
    int M,
    int N,
    int K,
    int group_shift) {
  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 6;
  const int lane = tid & 63;

  const int n = static_cast<int>(blockIdx.x) * kWavesPerBlock + wave_id;
  if (n >= N) {
    return;
  }

  const int m_base = static_cast<int>(blockIdx.y) * M_TILE;
  const int num_groups = K >> group_shift;
  const int k_words = K >> 3;

  const uint32_t* qw_row =
      make_uniform_ptr(qweight + static_cast<int64_t>(n) * k_words);
  const __half* s_row =
      make_uniform_ptr(scales + static_cast<int64_t>(n) * num_groups);
  const __half* z_row = (zeros != nullptr)
      ? make_uniform_ptr(zeros + static_cast<int64_t>(n) * num_groups)
      : nullptr;

  const __half* x_rows[M_TILE];
  #pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    const int row = (m_base + m < M) ? (m_base + m) : (M - 1);
    x_rows[m] = make_uniform_ptr(X + static_cast<int64_t>(row) * K);
  }

  float acc[M_TILE];
  #pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    acc[m] = 0.0f;
  }

  constexpr int kStepK = kWaveSize * 32;  // 2048 weights / Wave64 step
  int k_base = 0;

  // Main unguarded loop over full 2048-weight tiles.
  for (; k_base + kStepK <= K; k_base += kStepK) {
    process_vec32_lane<M_TILE>(
        qw_row, s_row, z_row, x_rows, k_base + lane * 32, group_shift, acc);
  }

  // Single guarded tail step for K % 2048 != 0 (e.g., K = 5504, 11008).
  if (k_base < K) {
    const int k_lane = k_base + lane * 32;
    if (k_lane < K) {
      process_vec32_lane<M_TILE>(
          qw_row, s_row, z_row, x_rows, k_lane, group_shift, acc);
    }
  }

  const float b_val = (bias != nullptr) ? __half2float(bias[n]) : 0.0f;

  #pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    const float sum = wave64_reduce_sum(acc[m], lane);
    if (lane == 0 && (m_base + m < M)) {
      Y[static_cast<int64_t>(m_base + m) * N + n] = __float2half_rn(sum + b_val);
    }
  }
}

// -----------------------------------------------------------------------------
// Tier-0 Fast Vectorized Kernel: VEC16 (`uint2` = 16 INT4 weights / lane)
//   - Ideal for K < 2048 (e.g., K = 1024 keeps all 64 lanes active) or K % 32 != 0.
//   - 1,024 weights per Wave64 step in the unguarded main loop + 1 guarded tail.
//   - Preconditions: K % 16 == 0, power-of-two group_size >= 16, K % group_size == 0,
//                    16-byte aligned X and 8-byte aligned qweight.
// -----------------------------------------------------------------------------
template <int M_TILE>
__global__ __launch_bounds__(kThreadsPerBlock, 4) void w4a16_vec16_kernel(
    const __half* __restrict__ X,
    const uint32_t* __restrict__ qweight,
    const __half* __restrict__ scales,
    const __half* __restrict__ zeros,
    const __half* __restrict__ bias,
    __half* __restrict__ Y,
    int M,
    int N,
    int K,
    int group_shift) {
  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 6;
  const int lane = tid & 63;

  const int n = static_cast<int>(blockIdx.x) * kWavesPerBlock + wave_id;
  if (n >= N) {
    return;
  }

  const int m_base = static_cast<int>(blockIdx.y) * M_TILE;
  const int num_groups = K >> group_shift;
  const int k_words = K >> 3;

  const uint32_t* qw_row =
      make_uniform_ptr(qweight + static_cast<int64_t>(n) * k_words);
  const __half* s_row =
      make_uniform_ptr(scales + static_cast<int64_t>(n) * num_groups);
  const __half* z_row = (zeros != nullptr)
      ? make_uniform_ptr(zeros + static_cast<int64_t>(n) * num_groups)
      : nullptr;

  const __half* x_rows[M_TILE];
  #pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    const int row = (m_base + m < M) ? (m_base + m) : (M - 1);
    x_rows[m] = make_uniform_ptr(X + static_cast<int64_t>(row) * K);
  }

  float acc[M_TILE];
  #pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    acc[m] = 0.0f;
  }

  constexpr int kStepK = kWaveSize * 16;  // 1024 weights / Wave64 step
  int k_base = 0;

  for (; k_base + kStepK <= K; k_base += kStepK) {
    process_vec16_lane<M_TILE>(
        qw_row, s_row, z_row, x_rows, k_base + lane * 16, group_shift, acc);
  }

  if (k_base < K) {
    const int k_lane = k_base + lane * 16;
    if (k_lane < K) {
      process_vec16_lane<M_TILE>(
          qw_row, s_row, z_row, x_rows, k_lane, group_shift, acc);
    }
  }

  const float b_val = (bias != nullptr) ? __half2float(bias[n]) : 0.0f;

  #pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    const float sum = wave64_reduce_sum(acc[m], lane);
    if (lane == 0 && (m_base + m < M)) {
      Y[static_cast<int64_t>(m_base + m) * N + n] = __float2half_rn(sum + b_val);
    }
  }
}

// -----------------------------------------------------------------------------
// Generic Fallback Kernel: handles arbitrary K % 8 == 0, arbitrary group_size
// (K % group_size == 0), and arbitrary pointer alignment.
// -----------------------------------------------------------------------------
template <int M_TILE>
__global__ __launch_bounds__(kThreadsPerBlock, 4) void w4a16_generic_kernel(
    const __half* __restrict__ X,
    const uint32_t* __restrict__ qweight,
    const __half* __restrict__ scales,
    const __half* __restrict__ zeros,
    const __half* __restrict__ bias,
    __half* __restrict__ Y,
    int M,
    int N,
    int K,
    int group_size) {
  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 6;
  const int lane = tid & 63;

  const int n = static_cast<int>(blockIdx.x) * kWavesPerBlock + wave_id;
  if (n >= N) {
    return;
  }

  const int m_base = static_cast<int>(blockIdx.y) * M_TILE;
  const int k_words = K >> 3;
  const int num_groups = K / group_size;

  const uint32_t* qw_row =
      make_uniform_ptr(qweight + static_cast<int64_t>(n) * k_words);
  const __half* s_row =
      make_uniform_ptr(scales + static_cast<int64_t>(n) * num_groups);
  const __half* z_row = (zeros != nullptr)
      ? make_uniform_ptr(zeros + static_cast<int64_t>(n) * num_groups)
      : nullptr;

  const __half* x_rows[M_TILE];
  #pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    const int row = (m_base + m < M) ? (m_base + m) : (M - 1);
    x_rows[m] = make_uniform_ptr(X + static_cast<int64_t>(row) * K);
  }

  float acc[M_TILE];
  #pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    acc[m] = 0.0f;
  }

  const bool group_aligned8 = ((group_size & 7) == 0);

  for (int kw = lane; kw < k_words; kw += kWaveSize) {
    const uint32_t word = qw_row[kw];
    const int k0 = kw << 3;

    if (group_aligned8) {
      const int g = k0 / group_size;
      const float s = __half2float(s_row[g]);
      const float z = (z_row != nullptr) ? __half2float(z_row[g]) : 8.0f;
      const float neg_zs = (-z) * s;

      float w0, w1, w2, w3;
      dequant_halfword_4(word & 0xFFFFu, s, neg_zs, w0, w1, w2, w3);
      #pragma unroll
      for (int m = 0; m < M_TILE; ++m) {
        const __half* xp = x_rows[m] + k0;
        acc[m] += __half2float(xp[0]) * w0;
        acc[m] += __half2float(xp[1]) * w1;
        acc[m] += __half2float(xp[2]) * w2;
        acc[m] += __half2float(xp[3]) * w3;
      }
      dequant_halfword_4(word >> 16, s, neg_zs, w0, w1, w2, w3);
      #pragma unroll
      for (int m = 0; m < M_TILE; ++m) {
        const __half* xp = x_rows[m] + k0 + 4;
        acc[m] += __half2float(xp[0]) * w0;
        acc[m] += __half2float(xp[1]) * w1;
        acc[m] += __half2float(xp[2]) * w2;
        acc[m] += __half2float(xp[3]) * w3;
      }
    } else {
      #pragma nounroll
      for (int i = 0; i < 8; ++i) {
        const int g = (k0 + i) / group_size;
        const float s = __half2float(s_row[g]);
        const float z = (z_row != nullptr) ? __half2float(z_row[g]) : 8.0f;
        const float q = static_cast<float>((word >> (4 * i)) & 0xFu);
        const float w = (q - z) * s;
        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
          acc[m] += __half2float(x_rows[m][k0 + i]) * w;
        }
      }
    }
  }

  const float b_val = (bias != nullptr) ? __half2float(bias[n]) : 0.0f;

  #pragma unroll
  for (int m = 0; m < M_TILE; ++m) {
    const float sum = wave64_reduce_sum(acc[m], lane);
    if (lane == 0 && (m_base + m < M)) {
      Y[static_cast<int64_t>(m_base + m) * N + n] = __float2half_rn(sum + b_val);
    }
  }
}

template <int M_TILE>
void launch_vec32(
    const __half* X,
    const uint32_t* qweight,
    const __half* scales,
    const __half* zeros,
    const __half* bias,
    __half* Y,
    int M,
    int N,
    int K,
    int group_shift,
    hipStream_t stream) {
  const dim3 grid(
      static_cast<unsigned int>((N + kWavesPerBlock - 1) / kWavesPerBlock),
      static_cast<unsigned int>((M + M_TILE - 1) / M_TILE),
      1u);
  const dim3 block(static_cast<unsigned int>(kThreadsPerBlock), 1u, 1u);
  hipLaunchKernelGGL(
      HIP_KERNEL_NAME(w4a16_vec32_kernel<M_TILE>),
      grid,
      block,
      0,
      stream,
      X,
      qweight,
      scales,
      zeros,
      bias,
      Y,
      M,
      N,
      K,
      group_shift);
}

template <int M_TILE>
void launch_vec16(
    const __half* X,
    const uint32_t* qweight,
    const __half* scales,
    const __half* zeros,
    const __half* bias,
    __half* Y,
    int M,
    int N,
    int K,
    int group_shift,
    hipStream_t stream) {
  const dim3 grid(
      static_cast<unsigned int>((N + kWavesPerBlock - 1) / kWavesPerBlock),
      static_cast<unsigned int>((M + M_TILE - 1) / M_TILE),
      1u);
  const dim3 block(static_cast<unsigned int>(kThreadsPerBlock), 1u, 1u);
  hipLaunchKernelGGL(
      HIP_KERNEL_NAME(w4a16_vec16_kernel<M_TILE>),
      grid,
      block,
      0,
      stream,
      X,
      qweight,
      scales,
      zeros,
      bias,
      Y,
      M,
      N,
      K,
      group_shift);
}

template <int M_TILE>
void launch_generic(
    const __half* X,
    const uint32_t* qweight,
    const __half* scales,
    const __half* zeros,
    const __half* bias,
    __half* Y,
    int M,
    int N,
    int K,
    int group_size,
    hipStream_t stream) {
  const dim3 grid(
      static_cast<unsigned int>((N + kWavesPerBlock - 1) / kWavesPerBlock),
      static_cast<unsigned int>((M + M_TILE - 1) / M_TILE),
      1u);
  const dim3 block(static_cast<unsigned int>(kThreadsPerBlock), 1u, 1u);
  hipLaunchKernelGGL(
      HIP_KERNEL_NAME(w4a16_generic_kernel<M_TILE>),
      grid,
      block,
      0,
      stream,
      X,
      qweight,
      scales,
      zeros,
      bias,
      Y,
      M,
      N,
      K,
      group_size);
}

}  // namespace

extern "C" int gfx803_w4a16_linear_f16(
    const void* X,
    const void* qweight,
    const void* scales,
    const void* zeros,
    const void* bias,
    void* Y,
    int M,
    int N,
    int K,
    int group_size,
    void* hip_stream) {
  if (M == 0 || N == 0) {
    return 0;
  }
  if (M < 0 || N < 0 || K <= 0 || group_size <= 0) {
    return -1;
  }
  if ((K % 8) != 0 || (K % group_size) != 0) {
    return -2;
  }
  if (X == nullptr || qweight == nullptr || scales == nullptr || Y == nullptr) {
    return -3;
  }

  const auto* x_ptr = reinterpret_cast<const __half*>(X);
  const auto* qw_ptr = reinterpret_cast<const uint32_t*>(qweight);
  const auto* s_ptr = reinterpret_cast<const __half*>(scales);
  const auto* z_ptr = reinterpret_cast<const __half*>(zeros);
  const auto* b_ptr = reinterpret_cast<const __half*>(bias);
  auto* y_ptr = reinterpret_cast<__half*>(Y);
  auto stream = reinterpret_cast<hipStream_t>(hip_stream);

  const bool gs_pow2 = (group_size & (group_size - 1)) == 0;
  const int group_shift = gs_pow2 ? __builtin_ctz(static_cast<unsigned int>(group_size)) : 0;
  const bool x_aligned16 = (reinterpret_cast<uintptr_t>(X) & 15u) == 0;
  const bool qw_aligned16 = (reinterpret_cast<uintptr_t>(qweight) & 15u) == 0;
  const bool qw_aligned8 = (reinterpret_cast<uintptr_t>(qweight) & 7u) == 0;

  if (K >= 2048 && (K % 32) == 0 && gs_pow2 && group_size >= 32 && x_aligned16 && qw_aligned16) {
    if (M == 1) {
      launch_vec32<1>(x_ptr, qw_ptr, s_ptr, z_ptr, b_ptr, y_ptr, M, N, K, group_shift, stream);
    } else if (M == 2) {
      launch_vec32<2>(x_ptr, qw_ptr, s_ptr, z_ptr, b_ptr, y_ptr, M, N, K, group_shift, stream);
    } else if (M <= 4) {
      launch_vec32<4>(x_ptr, qw_ptr, s_ptr, z_ptr, b_ptr, y_ptr, M, N, K, group_shift, stream);
    } else {
      launch_vec32<8>(x_ptr, qw_ptr, s_ptr, z_ptr, b_ptr, y_ptr, M, N, K, group_shift, stream);
    }
  } else if ((K % 16) == 0 && gs_pow2 && group_size >= 16 && x_aligned16 && qw_aligned8) {
    if (M == 1) {
      launch_vec16<1>(x_ptr, qw_ptr, s_ptr, z_ptr, b_ptr, y_ptr, M, N, K, group_shift, stream);
    } else if (M == 2) {
      launch_vec16<2>(x_ptr, qw_ptr, s_ptr, z_ptr, b_ptr, y_ptr, M, N, K, group_shift, stream);
    } else if (M <= 4) {
      launch_vec16<4>(x_ptr, qw_ptr, s_ptr, z_ptr, b_ptr, y_ptr, M, N, K, group_shift, stream);
    } else {
      launch_vec16<8>(x_ptr, qw_ptr, s_ptr, z_ptr, b_ptr, y_ptr, M, N, K, group_shift, stream);
    }
  } else {
    if (M == 1) {
      launch_generic<1>(x_ptr, qw_ptr, s_ptr, z_ptr, b_ptr, y_ptr, M, N, K, group_size, stream);
    } else {
      launch_generic<4>(x_ptr, qw_ptr, s_ptr, z_ptr, b_ptr, y_ptr, M, N, K, group_size, stream);
    }
  }

  const hipError_t err = hipGetLastError();
  return (err == hipSuccess) ? 0 : static_cast<int>(err);
}
