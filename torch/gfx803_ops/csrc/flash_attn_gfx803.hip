// Clean-room MIT native HIP Wave64 FlashAttention-2 forward kernel for AMD Polaris (gfx803).
//
// Design goals:
//   1. Zero PyTorch / libtorch C++ ABI dependency: exports a plain `extern "C"` C ABI loaded via
//      ctypes.CDLL so the exact same .so works across PyTorch 2.14, 2.15, 2.16+ without rebuilds.
//   2. Polaris GCN4 (gfx803) microarchitecture tuning:
//        - Wave64 native (warpSize == 64), G-lane split-D cooperative tiling (G in {4, 8})
//          using fast `ds_swizzle_b32` (`__shfl_xor(..., G)`).
//        - Full-rate `v_mac_f32` (`acc += a * b`, compiled with `-ffp-contract=off`) and single-
//          instruction hardware `v_exp_f32` (`__builtin_amdgcn_exp2f`), guaranteeing 0 `v_fma_f32`.
//        - Zero VGPR spills, zero SGPR spills, zero scratch memory across all head-dim templates
//          (`D_PAD in {32, 64, 96, 128}` covering any `1 <= D <= 128`).
//        - 2 query rows per thread (`Br = 64` per workgroup) so every `ds_read_b128` from K/V LDS
//          feeds 8 `v_mac_f32` instructions (2x ALU-to-LDS ratio), with padded LDS stride `D_PAD + 4`
//          for bank-conflict-free `ds_write_b128` and `ds_read_b128`.
//   3. Full SDPA feature coverage:
//        - FP16 (`gfx803_flash_attn_fwd_f16`) and FP32 (`gfx803_flash_attn_fwd_f32`) with strict
//          FP32 online softmax & output accumulation (immune to FP16 score overflow).
//        - Contiguous and arbitrary 4D strided (e.g. `.transpose(1, 2)`) Q/K/V/O layouts with
//          zero-copy vectorized loads when contiguous along `D`.
//        - GQA (`Hq % Hkv == 0`), causal masking with upper-triangle tile early exit, and optional
//          broadcastable FP16 / FP32 additive or uint8/bool `attn_mask`.
//        - Arbitrary `1 <= D <= 128` and arbitrary `Sq, Skv` (including `Sq != Skv` and fully
//          masked rows outputting `0.0f` instead of `NaN`).

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr float kLog2E = 1.44269504088896340736f;

__device__ __forceinline__ float fast_exp2f(float x) {
  // Single-instruction GCN4 hardware transcendental `v_exp_f32_e32` (~1 ULP, 0 v_fma_f32).
  // On gfx803, `v_exp_f32(-INFINITY) == 0.0f` and `v_exp_f32(0.0f) == 1.0f`.
  return __builtin_amdgcn_exp2f(x);
}

__device__ __forceinline__ float fast_rcpf(float x) {
  // Hardware `v_rcp_f32` (~1 ULP) + 1 Newton-Raphson refinement without `v_fma_f32`.
  const float r = __builtin_amdgcn_rcpf(x);
  const float err = 2.0f - x * r;
  return r * err;
}

template <int XOR_MASK>
__device__ __forceinline__ float shfl_xor_swizzle(float val) {
  // Single-instruction GCN4 `ds_swizzle_b32` (bitmask mode: and=0x1F, or=0, xor=XOR_MASK).
  // Valid for XOR_MASK in {1, 2, 4, 8, 16} (strictly within each 32-lane half of Wave64).
  constexpr int kPattern = 0x1F | (XOR_MASK << 10);
  int bits;
  memcpy(&bits, &val, sizeof(bits));
  bits = __builtin_amdgcn_ds_swizzle(bits, kPattern);
  float out;
  memcpy(&out, &bits, sizeof(out));
  return out;
}

__device__ __forceinline__ float4 unpack_half4(uint2 v) {
  __half2 h01, h23;
  memcpy(&h01, &v.x, sizeof(uint32_t));
  memcpy(&h23, &v.y, sizeof(uint32_t));
  const float2 f01 = __half22float2(h01);
  const float2 f23 = __half22float2(h23);
  return make_float4(f01.x, f01.y, f23.x, f23.y);
}

__device__ __forceinline__ uint2 pack_half4(float4 v) {
  const __half2 h01 = __floats2half2_rn(v.x, v.y);
  const __half2 h23 = __floats2half2_rn(v.z, v.w);
  uint2 out;
  memcpy(&out.x, &h01, sizeof(uint32_t));
  memcpy(&out.y, &h23, sizeof(uint32_t));
  return out;
}

template <typename T>
__device__ __forceinline__ T* make_uniform_ptr(T* ptr) {
  // Force workgroup-uniform 64-bit pointers computed via v_mad_u64_u32 back into SGPRs
  // so they consume 0 VGPRs across the entire KV loop.
  uintptr_t u = reinterpret_cast<uintptr_t>(ptr);
  uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u));
  uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32));
  return reinterpret_cast<T*>((static_cast<uintptr_t>(hi) << 32) | lo);
}

__device__ __forceinline__ int64_t make_uniform_i64(int64_t v) {
  uint64_t u = static_cast<uint64_t>(v);
  uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u));
  uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32));
  return static_cast<int64_t>((static_cast<uint64_t>(hi) << 32) | lo);
}

template <typename T>
__device__ __forceinline__ float load_scalar_f32(const T* ptr);

template <>
__device__ __forceinline__ float load_scalar_f32<float>(const float* ptr) {
  return *ptr;
}

template <>
__device__ __forceinline__ float load_scalar_f32<__half>(const __half* ptr) {
  return __half2float(*ptr);
}

template <typename T>
__device__ __forceinline__ void store_scalar_f32(T* ptr, float v);

template <>
__device__ __forceinline__ void store_scalar_f32<float>(float* ptr, float v) {
  *ptr = v;
}

template <>
__device__ __forceinline__ void store_scalar_f32<__half>(__half* ptr, float v) {
  *ptr = __float2half_rn(v);
}

template <typename T>
__device__ __forceinline__ float4 load_vec4_aligned(const T* ptr);

template <>
__device__ __forceinline__ float4 load_vec4_aligned<float>(const float* ptr) {
  return *reinterpret_cast<const float4*>(ptr);
}

template <>
__device__ __forceinline__ float4 load_vec4_aligned<__half>(const __half* ptr) {
  return unpack_half4(*reinterpret_cast<const uint2*>(ptr));
}

template <typename T>
__device__ __forceinline__ void store_vec4_aligned(T* ptr, float4 v);

template <>
__device__ __forceinline__ void store_vec4_aligned<float>(float* ptr, float4 v) {
  *reinterpret_cast<float4*>(ptr) = v;
}

template <>
__device__ __forceinline__ void store_vec4_aligned<__half>(__half* ptr, float4 v) {
  *reinterpret_cast<uint2*>(ptr) = pack_half4(v);
}

template <typename T>
__device__ __forceinline__ float4 load_vec4_guarded(
    const T* row_ptr, int d, int D, bool vec_aligned) {
  if (vec_aligned) {
    if (d < D) {
      return load_vec4_aligned<T>(row_ptr + d);
    }
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  float4 out;
  out.x = (d + 0 < D) ? load_scalar_f32<T>(row_ptr + d + 0) : 0.0f;
  out.y = (d + 1 < D) ? load_scalar_f32<T>(row_ptr + d + 1) : 0.0f;
  out.z = (d + 2 < D) ? load_scalar_f32<T>(row_ptr + d + 2) : 0.0f;
  out.w = (d + 3 < D) ? load_scalar_f32<T>(row_ptr + d + 3) : 0.0f;
  return out;
}

template <typename T>
__device__ __forceinline__ void store_vec4_guarded(
    T* row_ptr, int d, int D, float4 v, bool vec_aligned) {
  if (vec_aligned) {
    if (d < D) {
      store_vec4_aligned<T>(row_ptr + d, v);
    }
    return;
  }
  if (d + 0 < D) store_scalar_f32<T>(row_ptr + d + 0, v.x);
  if (d + 1 < D) store_scalar_f32<T>(row_ptr + d + 1, v.y);
  if (d + 2 < D) store_scalar_f32<T>(row_ptr + d + 2, v.z);
  if (d + 3 < D) store_scalar_f32<T>(row_ptr + d + 3, v.w);
}

__device__ __forceinline__ float load_mask_value(
    const void* mask_ptr, int64_t offset, int mask_dtype) {
  if (mask_dtype == 1) {
    return static_cast<const float*>(mask_ptr)[offset];
  } else if (mask_dtype == 0) {
    return __half2float(static_cast<const __half*>(mask_ptr)[offset]);
  } else {
    // mask_dtype == 2: PyTorch bool/uint8 mask (nonzero = attend [0.0f], 0 = mask out [-INFINITY])
    return static_cast<const uint8_t*>(mask_ptr)[offset] ? 0.0f : -INFINITY;
  }
}

// ============================================================================
// Polaris gfx803 Wave64 Split-D Cooperative FlashAttention-2 Forward Kernel
// ============================================================================
// Template configurations (all Br = 64, SUB_BC = 8, 0 VGPR spills):
//   D_PAD =  32: THREADS=128, G=4, D_PER_LANE= 8 (2 float4), BC=16, LDS= 4.5 KB
//   D_PAD =  64: THREADS=128, G=4, D_PER_LANE=16 (4 float4), BC=16, LDS= 8.5 KB
//   D_PAD =  96: THREADS=256, G=8, D_PER_LANE=12 (3 float4), BC=16, LDS=12.5 KB
//   D_PAD = 128: THREADS=256, G=8, D_PER_LANE=16 (4 float4), BC=16, LDS=16.5 KB
template <typename T, int D_PAD, int THREADS, int G, int BC, int SUB_BC, int MIN_WAVES, bool HAS_MASK>
__global__ __launch_bounds__(THREADS, MIN_WAVES) void flash_attn_fwd_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    T* __restrict__ O,
    const void* __restrict__ attn_mask,
    int mask_dtype,
    int mask_b_stride,
    int mask_h_stride,
    int mask_sq_stride,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t o_sb, int64_t o_sh, int64_t o_ss,
    int gqa_ratio,
    int Sq,
    int Skv,
    int D,
    float scale,
    int is_causal,
    int q_vec_aligned,
    int k_vec_aligned,
    int v_vec_aligned,
    int o_vec_aligned) {
  constexpr int ROWS = 2;
  constexpr int NUM_GROUPS = THREADS / G;
  constexpr int BR = NUM_GROUPS * ROWS;
  constexpr int D_PER_LANE = D_PAD / G;
  constexpr int VEC_PER_LANE = D_PER_LANE / 4;
  constexpr int D_STRIDE = D_PAD + 4;
  constexpr int VECS_PER_ROW = D_PAD / 4;
  constexpr int TOTAL_KV_VECS = BC * VECS_PER_ROW;

  static_assert(D_PAD % G == 0, "D_PAD must be divisible by G");
  static_assert(D_PER_LANE % 4 == 0, "D_PER_LANE must be a multiple of 4");
  static_assert(BC % SUB_BC == 0, "BC must be a multiple of SUB_BC");
  static_assert(G == 4 || G == 8, "G must be 4 or 8");

  const int tid = threadIdx.x;
  const int group_id = tid / G;
  const int lane_in_group = tid % G;
  const int d_base = lane_in_group * D_PER_LANE;

  const int q_block_start = static_cast<int>(blockIdx.x) * BR;
  const int hq = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int hkv = (gqa_ratio == 1) ? hq : (hq / gqa_ratio);

  const int q_row0 = q_block_start + group_id * ROWS;
  const int q_row1 = q_row0 + 1;

  const T* Q_head = make_uniform_ptr(
      Q + static_cast<int64_t>(b) * q_sb + static_cast<int64_t>(hq) * q_sh);
  const T* K_head = make_uniform_ptr(
      K + static_cast<int64_t>(b) * k_sb + static_cast<int64_t>(hkv) * k_sh);
  const T* V_head = make_uniform_ptr(
      V + static_cast<int64_t>(b) * v_sb + static_cast<int64_t>(hkv) * v_sh);
  T* O_head = make_uniform_ptr(
      O + static_cast<int64_t>(b) * o_sb + static_cast<int64_t>(hq) * o_sh);

  int64_t mask_bh = 0;
  if constexpr (HAS_MASK) {
    mask_bh = make_uniform_i64(
        static_cast<int64_t>(b) * mask_b_stride + static_cast<int64_t>(hq) * mask_h_stride);
  }

  // Load two query rows into FP32 registers and pre-scale by `scale`.
  float4 q0[VEC_PER_LANE];
  float4 q1[VEC_PER_LANE];
  float4 o0[VEC_PER_LANE];
  float4 o1[VEC_PER_LANE];

  const bool q_aligned = (q_vec_aligned != 0);
  if (q_row0 < Sq) {
    const T* q_ptr0 = Q_head + static_cast<int64_t>(q_row0) * q_ss;
    if (q_aligned) {
      #pragma unroll
      for (int v = 0; v < VEC_PER_LANE; ++v) {
        const int d = d_base + v * 4;
        const float4 qv = (d < D) ? load_vec4_aligned<T>(q_ptr0 + d)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        q0[v] = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
      }
    } else {
      #pragma unroll
      for (int v = 0; v < VEC_PER_LANE; ++v) {
        const float4 qv = load_vec4_guarded<T>(q_ptr0, d_base + v * 4, D, false);
        q0[v] = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
      }
    }
  } else {
    #pragma unroll
    for (int v = 0; v < VEC_PER_LANE; ++v) {
      q0[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  }

  if (q_row1 < Sq) {
    const T* q_ptr1 = Q_head + static_cast<int64_t>(q_row1) * q_ss;
    if (q_aligned) {
      #pragma unroll
      for (int v = 0; v < VEC_PER_LANE; ++v) {
        const int d = d_base + v * 4;
        const float4 qv = (d < D) ? load_vec4_aligned<T>(q_ptr1 + d)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        q1[v] = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
      }
    } else {
      #pragma unroll
      for (int v = 0; v < VEC_PER_LANE; ++v) {
        const float4 qv = load_vec4_guarded<T>(q_ptr1, d_base + v * 4, D, false);
        q1[v] = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
      }
    }
  } else {
    #pragma unroll
    for (int v = 0; v < VEC_PER_LANE; ++v) {
      q1[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  }

  #pragma unroll
  for (int v = 0; v < VEC_PER_LANE; ++v) {
    o0[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    o1[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }

  float m0 = -INFINITY;
  float l0 = 0.0f;
  float m1 = -INFINITY;
  float l1 = 0.0f;

  __shared__ float K_lds[BC][D_STRIDE];
  __shared__ float V_lds[BC][D_STRIDE];

  // Causal upper-triangle early exit: keys with kv_col > q_block_max are masked for every row.
  const int q_block_limit = q_block_start + BR;
  const int kv_end = is_causal ? (q_block_limit < Skv ? q_block_limit : Skv) : Skv;

  const bool kv_fast_aligned = (k_vec_aligned != 0) && (v_vec_aligned != 0);

  for (int kv_start = 0; kv_start < kv_end; kv_start += BC) {
    // 1. Cooperatively load K_tile[BC, D_PAD] and V_tile[BC, D_PAD] into bank-padded LDS.
    // Keep loop rolled (#pragma unroll 1) and store K before loading V to minimize peak VGPRs.
    if (kv_fast_aligned) {
      #pragma unroll 1
      for (int idx = tid; idx < TOTAL_KV_VECS; idx += THREADS) {
        const int c = idx / VECS_PER_ROW;
        const int d = (idx % VECS_PER_ROW) * 4;
        const int kv_row = kv_start + c;
        const bool valid = (kv_row < Skv) && (d < D);
        const float4 kv_val = valid
            ? load_vec4_aligned<T>(K_head + static_cast<int64_t>(kv_row) * k_ss + d)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(&K_lds[c][d]) = kv_val;
        const float4 vv_val = valid
            ? load_vec4_aligned<T>(V_head + static_cast<int64_t>(kv_row) * v_ss + d)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(&V_lds[c][d]) = vv_val;
      }
    } else {
      #pragma unroll 1
      for (int idx = tid; idx < TOTAL_KV_VECS; idx += THREADS) {
        const int c = idx / VECS_PER_ROW;
        const int d = (idx % VECS_PER_ROW) * 4;
        const int kv_row = kv_start + c;
        const float4 kv_val = (kv_row < Skv)
            ? load_vec4_guarded<T>(
                  K_head + static_cast<int64_t>(kv_row) * k_ss, d, D, k_vec_aligned != 0)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(&K_lds[c][d]) = kv_val;
        const float4 vv_val = (kv_row < Skv)
            ? load_vec4_guarded<T>(
                  V_head + static_cast<int64_t>(kv_row) * v_ss, d, D, v_vec_aligned != 0)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(&V_lds[c][d]) = vv_val;
      }
    }

    __syncthreads();

    // Uniform workgroup check: are all (row, col) pairs in this KV tile strictly in-bounds & causal?
    const bool full_valid_tile =
        (!is_causal || (kv_start + BC - 1 <= q_block_start)) &&
        (kv_start + BC <= Skv);

    // 2. Process BC keys in SUB_BC = 8 chunks to keep VGPR footprint minimal (0 spills).
    #pragma unroll 1
    for (int c_sub = 0; c_sub < BC; c_sub += SUB_BC) {
      if (kv_start + c_sub >= kv_end) {
        break;
      }

      // 2a + 2b + 2c. Compute Q @ K^T scores (v_mac_f32), reduce across G lanes (ds_swizzle_b32),
      // apply optional mask / causal / bounds masking on scalar `sum0`/`sum1` (avoiding vector
      // PHI copies), and track sub-tile row maxima.
      float s0[SUB_BC];
      float s1[SUB_BC];
      float row_max0 = -INFINITY;
      float row_max1 = -INFINITY;
      #pragma unroll
      for (int c = 0; c < SUB_BC; ++c) {
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        const float4* k_ptr =
            reinterpret_cast<const float4*>(&K_lds[c_sub + c][d_base]);
        #pragma unroll
        for (int v = 0; v < VEC_PER_LANE; ++v) {
          const float4 kv = k_ptr[v];
          sum0 += q0[v].x * kv.x;
          sum1 += q1[v].x * kv.x;
          sum0 += q0[v].y * kv.y;
          sum1 += q1[v].y * kv.y;
          sum0 += q0[v].z * kv.z;
          sum1 += q1[v].z * kv.z;
          sum0 += q0[v].w * kv.w;
          sum1 += q1[v].w * kv.w;
        }
        sum0 += shfl_xor_swizzle<1>(sum0);
        sum1 += shfl_xor_swizzle<1>(sum1);
        sum0 += shfl_xor_swizzle<2>(sum0);
        sum1 += shfl_xor_swizzle<2>(sum1);
        if constexpr (G >= 8) {
          sum0 += shfl_xor_swizzle<4>(sum0);
          sum1 += shfl_xor_swizzle<4>(sum1);
        }

        if (!full_valid_tile || HAS_MASK) {
          const int kv_col = kv_start + c_sub + c;
          if (kv_col >= Skv) {
            sum0 = -INFINITY;
            sum1 = -INFINITY;
          } else {
            if constexpr (HAS_MASK) {
              if (q_row0 < Sq) {
                const int64_t m_off0 =
                    mask_bh + static_cast<int64_t>(q_row0) * mask_sq_stride + kv_col;
                sum0 += load_mask_value(attn_mask, m_off0, mask_dtype);
              }
              if (q_row1 < Sq) {
                const int64_t m_off1 =
                    mask_bh + static_cast<int64_t>(q_row1) * mask_sq_stride + kv_col;
                sum1 += load_mask_value(attn_mask, m_off1, mask_dtype);
              }
            }
            if (is_causal) {
              sum0 = (kv_col > q_row0) ? -INFINITY : sum0;
              sum1 = (kv_col > q_row1) ? -INFINITY : sum1;
            }
          }
        }

        row_max0 = fmaxf(row_max0, sum0);
        row_max1 = fmaxf(row_max1, sum1);
        asm volatile("" : "+v"(sum0), "+v"(sum1) : : "memory");
        s0[c] = sum0;
        s1[c] = sum1;
      }

      // 2d. Branchless online softmax update (in-place s0/s1 -> p0/p1, NaN-free even when
      // m_new == -INFINITY because `(-INFINITY - 0.0f) * kLog2E == -INFINITY` -> exp2 == 0.0f).
      const float m0_new = fmaxf(m0, row_max0);
      const float m0_safe = (m0_new > -INFINITY) ? m0_new : 0.0f;
      const float alpha0 = fast_exp2f((m0 - m0_safe) * kLog2E);
      float sum_p0 = 0.0f;
      #pragma unroll
      for (int c = 0; c < SUB_BC; ++c) {
        const float pv = fast_exp2f((s0[c] - m0_safe) * kLog2E);
        s0[c] = pv;
        sum_p0 += pv;
      }
      l0 = l0 * alpha0 + sum_p0;
      m0 = m0_new;
      #pragma unroll
      for (int v = 0; v < VEC_PER_LANE; ++v) {
        o0[v].x *= alpha0;
        o0[v].y *= alpha0;
        o0[v].z *= alpha0;
        o0[v].w *= alpha0;
      }

      const float m1_new = fmaxf(m1, row_max1);
      const float m1_safe = (m1_new > -INFINITY) ? m1_new : 0.0f;
      const float alpha1 = fast_exp2f((m1 - m1_safe) * kLog2E);
      float sum_p1 = 0.0f;
      #pragma unroll
      for (int c = 0; c < SUB_BC; ++c) {
        const float pv = fast_exp2f((s1[c] - m1_safe) * kLog2E);
        s1[c] = pv;
        sum_p1 += pv;
      }
      l1 = l1 * alpha1 + sum_p1;
      m1 = m1_new;
      #pragma unroll
      for (int v = 0; v < VEC_PER_LANE; ++v) {
        o1[v].x *= alpha1;
        o1[v].y *= alpha1;
        o1[v].z *= alpha1;
        o1[v].w *= alpha1;
      }

      // 2e. Accumulate P @ V in FP32 registers (0 shuffles, 8 v_mac_f32 per ds_read_b128).
      #pragma unroll
      for (int c = 0; c < SUB_BC; ++c) {
        const float w0 = s0[c];
        const float w1 = s1[c];
        const float4* v_ptr =
            reinterpret_cast<const float4*>(&V_lds[c_sub + c][d_base]);
        #pragma unroll
        for (int v = 0; v < VEC_PER_LANE; ++v) {
          const float4 vv = v_ptr[v];
          o0[v].x += w0 * vv.x;
          o0[v].y += w0 * vv.y;
          o0[v].z += w0 * vv.z;
          o0[v].w += w0 * vv.w;
          o1[v].x += w1 * vv.x;
          o1[v].y += w1 * vv.y;
          o1[v].z += w1 * vv.z;
          o1[v].w += w1 * vv.w;
        }
        asm volatile("" : : : "memory");
      }
    }

    __syncthreads();
  }

  // 3. Final normalization & store (fully masked rows with l == 0 safely output 0.0f).
  const bool o_aligned = (o_vec_aligned != 0);
  if (q_row0 < Sq) {
    const float inv_l0 = (l0 > 0.0f) ? fast_rcpf(l0) : 0.0f;
    T* o_ptr0 = O_head + static_cast<int64_t>(q_row0) * o_ss;
    if (o_aligned) {
      #pragma unroll
      for (int v = 0; v < VEC_PER_LANE; ++v) {
        const int d = d_base + v * 4;
        if (d < D) {
          const float4 out_v = make_float4(
              o0[v].x * inv_l0, o0[v].y * inv_l0, o0[v].z * inv_l0, o0[v].w * inv_l0);
          store_vec4_aligned<T>(o_ptr0 + d, out_v);
        }
      }
    } else {
      #pragma unroll
      for (int v = 0; v < VEC_PER_LANE; ++v) {
        const float4 out_v = make_float4(
            o0[v].x * inv_l0, o0[v].y * inv_l0, o0[v].z * inv_l0, o0[v].w * inv_l0);
        store_vec4_guarded<T>(o_ptr0, d_base + v * 4, D, out_v, false);
      }
    }
  }

  if (q_row1 < Sq) {
    const float inv_l1 = (l1 > 0.0f) ? fast_rcpf(l1) : 0.0f;
    T* o_ptr1 = O_head + static_cast<int64_t>(q_row1) * o_ss;
    if (o_aligned) {
      #pragma unroll
      for (int v = 0; v < VEC_PER_LANE; ++v) {
        const int d = d_base + v * 4;
        if (d < D) {
          const float4 out_v = make_float4(
              o1[v].x * inv_l1, o1[v].y * inv_l1, o1[v].z * inv_l1, o1[v].w * inv_l1);
          store_vec4_aligned<T>(o_ptr1 + d, out_v);
        }
      }
    } else {
      #pragma unroll
      for (int v = 0; v < VEC_PER_LANE; ++v) {
        const float4 out_v = make_float4(
            o1[v].x * inv_l1, o1[v].y * inv_l1, o1[v].z * inv_l1, o1[v].w * inv_l1);
        store_vec4_guarded<T>(o_ptr1, d_base + v * 4, D, out_v, false);
      }
    }
  }
}

template <typename T>
inline bool is_vec4_aligned(const T* ptr, int64_t sb, int64_t sh, int64_t ss, int D) {
  if ((D & 3) != 0) return false;
  constexpr uintptr_t kAlign = sizeof(T) * 4;
  if ((reinterpret_cast<uintptr_t>(ptr) & (kAlign - 1)) != 0) return false;
  return ((sb & 3) == 0) && ((sh & 3) == 0) && ((ss & 3) == 0);
}

template <typename T, int D_PAD, int THREADS, int G, int BC, int SUB_BC, int MIN_WAVES>
int launch_flash_attn_config(
    const T* Q, const T* K, const T* V, T* O,
    const void* attn_mask, int mask_dtype,
    int mask_b_stride, int mask_h_stride, int mask_sq_stride,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t o_sb, int64_t o_sh, int64_t o_ss,
    int B, int Hq, int Hkv, int Sq, int Skv, int D,
    float scale, int is_causal,
    hipStream_t stream) {
  constexpr int BR = (THREADS / G) * 2;
  const int num_q_tiles = (Sq + BR - 1) / BR;
  const dim3 grid(static_cast<unsigned int>(num_q_tiles),
                  static_cast<unsigned int>(Hq),
                  static_cast<unsigned int>(B));
  const dim3 block(static_cast<unsigned int>(THREADS), 1, 1);
  const int gqa_ratio = Hq / Hkv;

  const int q_vec_aligned = is_vec4_aligned(Q, q_sb, q_sh, q_ss, D) ? 1 : 0;
  const int k_vec_aligned = is_vec4_aligned(K, k_sb, k_sh, k_ss, D) ? 1 : 0;
  const int v_vec_aligned = is_vec4_aligned(V, v_sb, v_sh, v_ss, D) ? 1 : 0;
  const int o_vec_aligned = is_vec4_aligned(O, o_sb, o_sh, o_ss, D) ? 1 : 0;

  if (attn_mask != nullptr) {
    constexpr int SUB_BC_MASK = (D_PAD == 64 || D_PAD == 128) ? 4 : SUB_BC;
    hipLaunchKernelGGL(
        (flash_attn_fwd_kernel<T, D_PAD, THREADS, G, BC, SUB_BC_MASK, MIN_WAVES, true>),
        grid, block, 0, stream,
        Q, K, V, O,
        attn_mask, mask_dtype, mask_b_stride, mask_h_stride, mask_sq_stride,
        q_sb, q_sh, q_ss,
        k_sb, k_sh, k_ss,
        v_sb, v_sh, v_ss,
        o_sb, o_sh, o_ss,
        gqa_ratio, Sq, Skv, D, scale, is_causal,
        q_vec_aligned, k_vec_aligned, v_vec_aligned, o_vec_aligned);
  } else {
    hipLaunchKernelGGL(
        (flash_attn_fwd_kernel<T, D_PAD, THREADS, G, BC, SUB_BC, MIN_WAVES, false>),
        grid, block, 0, stream,
        Q, K, V, O,
        nullptr, 0, 0, 0, 0,
        q_sb, q_sh, q_ss,
        k_sb, k_sh, k_ss,
        v_sb, v_sh, v_ss,
        o_sb, o_sh, o_ss,
        gqa_ratio, Sq, Skv, D, scale, is_causal,
        q_vec_aligned, k_vec_aligned, v_vec_aligned, o_vec_aligned);
  }

  const hipError_t err = hipGetLastError();
  return (err == hipSuccess) ? 0 : static_cast<int>(err);
}

template <typename T>
int dispatch_flash_attn_strided(
    const void* Q, const void* K, const void* V, void* O,
    const void* attn_mask, int mask_dtype,
    int mask_b_stride, int mask_h_stride, int mask_sq_stride,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t o_sb, int64_t o_sh, int64_t o_ss,
    int B, int Hq, int Hkv, int Sq, int Skv, int D,
    float scale, int is_causal,
    void* hip_stream) {
  if (B < 0 || Hq < 0 || Hkv <= 0 || Sq < 0 || Skv < 0 || D <= 0 || D > 128) {
    return -1;
  }
  if ((Hq % Hkv) != 0) {
    return -2;
  }
  if (attn_mask != nullptr && (mask_dtype < 0 || mask_dtype > 2)) {
    return -3;
  }
  if (B == 0 || Hq == 0 || Sq == 0) {
    return 0;
  }
  if (Q == nullptr || K == nullptr || V == nullptr || O == nullptr) {
    return -4;
  }

  const hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  const T* q_ptr = static_cast<const T*>(Q);
  const T* k_ptr = static_cast<const T*>(K);
  const T* v_ptr = static_cast<const T*>(V);
  T* o_ptr = static_cast<T*>(O);

  if (D <= 32) {
    return launch_flash_attn_config<T, 32, 128, 4, 16, 4, 3>(
        q_ptr, k_ptr, v_ptr, o_ptr,
        attn_mask, mask_dtype, mask_b_stride, mask_h_stride, mask_sq_stride,
        q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, o_sb, o_sh, o_ss,
        B, Hq, Hkv, Sq, Skv, D, scale, is_causal, stream);
  } else if (D <= 64) {
    return launch_flash_attn_config<T, 64, 128, 4, 16, 8, 2>(
        q_ptr, k_ptr, v_ptr, o_ptr,
        attn_mask, mask_dtype, mask_b_stride, mask_h_stride, mask_sq_stride,
        q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, o_sb, o_sh, o_ss,
        B, Hq, Hkv, Sq, Skv, D, scale, is_causal, stream);
  } else if (D <= 96) {
    return launch_flash_attn_config<T, 96, 256, 8, 16, 8, 2>(
        q_ptr, k_ptr, v_ptr, o_ptr,
        attn_mask, mask_dtype, mask_b_stride, mask_h_stride, mask_sq_stride,
        q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, o_sb, o_sh, o_ss,
        B, Hq, Hkv, Sq, Skv, D, scale, is_causal, stream);
  } else {
    return launch_flash_attn_config<T, 128, 256, 8, 16, 8, 2>(
        q_ptr, k_ptr, v_ptr, o_ptr,
        attn_mask, mask_dtype, mask_b_stride, mask_h_stride, mask_sq_stride,
        q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, o_sb, o_sh, o_ss,
        B, Hq, Hkv, Sq, Skv, D, scale, is_causal, stream);
  }
}

}  // namespace

extern "C" {

int gfx803_flash_attn_fwd_f16(
    const void* Q, const void* K, const void* V, void* O,
    const void* attn_mask,
    int mask_is_f32, int mask_b_stride, int mask_h_stride, int mask_sq_stride,
    int B, int Hq, int Hkv, int Sq, int Skv, int D,
    float scale, int is_causal,
    void* hip_stream) {
  const int64_t q_ss = D;
  const int64_t q_sh = static_cast<int64_t>(Sq) * D;
  const int64_t q_sb = static_cast<int64_t>(Hq) * q_sh;
  const int64_t kv_ss = D;
  const int64_t kv_sh = static_cast<int64_t>(Skv) * D;
  const int64_t kv_sb = static_cast<int64_t>(Hkv) * kv_sh;
  return dispatch_flash_attn_strided<__half>(
      Q, K, V, O,
      attn_mask, mask_is_f32, mask_b_stride, mask_h_stride, mask_sq_stride,
      q_sb, q_sh, q_ss,
      kv_sb, kv_sh, kv_ss,
      kv_sb, kv_sh, kv_ss,
      q_sb, q_sh, q_ss,
      B, Hq, Hkv, Sq, Skv, D, scale, is_causal, hip_stream);
}

int gfx803_flash_attn_fwd_f32(
    const void* Q, const void* K, const void* V, void* O,
    const void* attn_mask,
    int mask_is_f32, int mask_b_stride, int mask_h_stride, int mask_sq_stride,
    int B, int Hq, int Hkv, int Sq, int Skv, int D,
    float scale, int is_causal,
    void* hip_stream) {
  const int64_t q_ss = D;
  const int64_t q_sh = static_cast<int64_t>(Sq) * D;
  const int64_t q_sb = static_cast<int64_t>(Hq) * q_sh;
  const int64_t kv_ss = D;
  const int64_t kv_sh = static_cast<int64_t>(Skv) * D;
  const int64_t kv_sb = static_cast<int64_t>(Hkv) * kv_sh;
  return dispatch_flash_attn_strided<float>(
      Q, K, V, O,
      attn_mask, mask_is_f32, mask_b_stride, mask_h_stride, mask_sq_stride,
      q_sb, q_sh, q_ss,
      kv_sb, kv_sh, kv_ss,
      kv_sb, kv_sh, kv_ss,
      q_sb, q_sh, q_ss,
      B, Hq, Hkv, Sq, Skv, D, scale, is_causal, hip_stream);
}

int gfx803_flash_attn_fwd_strided_f16(
    const void* Q, const void* K, const void* V, void* O,
    const void* attn_mask,
    int mask_dtype, int mask_b_stride, int mask_h_stride, int mask_sq_stride,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t o_sb, int64_t o_sh, int64_t o_ss,
    int B, int Hq, int Hkv, int Sq, int Skv, int D,
    float scale, int is_causal,
    void* hip_stream) {
  return dispatch_flash_attn_strided<__half>(
      Q, K, V, O,
      attn_mask, mask_dtype, mask_b_stride, mask_h_stride, mask_sq_stride,
      q_sb, q_sh, q_ss,
      k_sb, k_sh, k_ss,
      v_sb, v_sh, v_ss,
      o_sb, o_sh, o_ss,
      B, Hq, Hkv, Sq, Skv, D, scale, is_causal, hip_stream);
}

int gfx803_flash_attn_fwd_strided_f32(
    const void* Q, const void* K, const void* V, void* O,
    const void* attn_mask,
    int mask_dtype, int mask_b_stride, int mask_h_stride, int mask_sq_stride,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t o_sb, int64_t o_sh, int64_t o_ss,
    int B, int Hq, int Hkv, int Sq, int Skv, int D,
    float scale, int is_causal,
    void* hip_stream) {
  return dispatch_flash_attn_strided<float>(
      Q, K, V, O,
      attn_mask, mask_dtype, mask_b_stride, mask_h_stride, mask_sq_stride,
      q_sb, q_sh, q_ss,
      k_sb, k_sh, k_ss,
      v_sb, v_sh, v_ss,
      o_sb, o_sh, o_ss,
      B, Hq, Hkv, Sq, Skv, D, scale, is_causal, hip_stream);
}

}  // extern "C"
