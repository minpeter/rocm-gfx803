// Clean-room MIT native HIP Wave64 FlashAttention-2 + Split-KV FlashDecoding forward kernels
// for AMD Polaris (gfx803).
//
// Design goals:
//   1. Zero PyTorch / libtorch C++ ABI dependency: exports a plain `extern "C"` C ABI loaded via
//      ctypes.CDLL so the exact same .so works across PyTorch 2.14, 2.15, 2.16+ without rebuilds.
//   2. Polaris GCN4 (gfx803) microarchitecture tuning:
//        - Wave64 native (warpSize == 64), G-lane split-D cooperative tiling (G in {4, 8, 16})
//          using fast `ds_swizzle_b32` (`__builtin_amdgcn_ds_swizzle`), guaranteeing 0 `ds_bpermute`.
//        - Full-rate `v_mac_f32` (`acc += a * b`, compiled with `-ffp-contract=off`) and single-
//          instruction hardware `v_exp_f32` (`__builtin_amdgcn_exp2f`), guaranteeing 0 `v_fma_f32`.
//        - Zero VGPR spills, zero SGPR spills, zero scratch memory across every emitted kernel
//          (`D_PAD in {32, 64, 96, 128}` covering any `1 <= D <= 128`).
//        - Interleaved `float4` lane mapping (`d = v * (G * 4) + lane_in_group * 4`) eliminates
//          LDS bank conflicts (0-way on `ds_read_b128` for both `D=64` and `D=128`) AND yields
//          100% coalesced global Q loads and O stores.
//        - `D_PAD = 128` uses `ROWS = 1, G = 8, THREADS = 256, BC = 16, D_STRIDE = 128`
//          (`16,384 B` LDS = 4 WGs/CU), slashing VGPRs to hit 3-4 waves/SIMD (12-16 waves/CU).
//        - Wave64 Split-KV FlashDecoding (`Sq <= 8`, `Skv >= 128`) splits the KV sequence across
//          `2..32` workgroups per `(b, hq, q)` to saturate all 32-36 CUs during LLM decode, with
//          coalesced `uint4`/`float4` K/V streaming and a mutex/stream-safe 16 MiB workspace.
//   3. Full SDPA feature coverage:
//        - FP16 (`gfx803_flash_attn_fwd_f16`) and FP32 (`gfx803_flash_attn_fwd_f32`) with strict
//          FP32 online softmax & output accumulation (immune to FP16 score overflow).
//        - Contiguous and arbitrary 4D strided (e.g. `.transpose(1, 2)`) Q/K/V/O layouts with
//          zero-copy vectorized loads when contiguous along `D`.
//        - GQA (`Hq % Hkv == 0`), causal masking with upper-triangle tile early exit, and optional
//          broadcastable FP16 / FP32 additive or uint8/bool `attn_mask`.
//        - Arbitrary `1 <= D <= 128` and arbitrary `Sq, Skv` (including `Sq != Skv` and fully
//          masked rows outputting `0.0f` instead of `NaN`).
//
// Runtime env vars:
//   GFX803_DISABLE_FLASH_DECODE=1   Disable Split-KV FlashDecoding (force standard FA2 kernel).

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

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

__device__ __forceinline__ void unpack_half8(uint4 v, float4& lo, float4& hi) {
  lo = unpack_half4(make_uint2(v.x, v.y));
  hi = unpack_half4(make_uint2(v.z, v.w));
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
// Interleaved float4 lane mapping: `d(v) = v * (G * 4) + lane_in_group * 4`.
//   - Eliminates LDS bank conflicts on `ds_read_b128` across all head dimensions
//     (0-way conflicts for both G=4 and G=8; previously 4-way on D=128!).
//   - Produces 100% coalesced global Q loads and O stores across adjacent lanes.
//
// Template configurations (0 VGPR spills, 0 SGPR spills, 0 scratch, 0 v_fma_f32):
//   D_PAD =  32: THREADS=128, G=4, ROWS=2 (Br=64), D_PER_LANE= 8, BC=16, LDS= 4.5 KiB, 3 w/SIMD
//   D_PAD =  64: THREADS=128, G=4, ROWS=2 (Br=64), D_PER_LANE=16, BC=16, LDS= 8.0 KiB, 2 w/SIMD
//   D_PAD =  96: THREADS=256, G=8, ROWS=1 (Br=32), D_PER_LANE=12, BC=16, LDS=12.0 KiB, 4 w/SIMD
//   D_PAD = 128: THREADS=256, G=8, ROWS=1 (Br=32), D_PER_LANE=16, BC=16, LDS=16.0 KiB, 3-4 w/SIMD
template <
    typename T, int D_PAD, int THREADS, int G, int ROWS, int BC, int SUB_BC, int MIN_BLOCKS,
    bool HAS_MASK>
__global__ __launch_bounds__(THREADS, MIN_BLOCKS) void flash_attn_fwd_kernel(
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
  constexpr int NUM_GROUPS = THREADS / G;
  constexpr int BR = NUM_GROUPS * ROWS;
  constexpr int D_PER_LANE = D_PAD / G;
  constexpr int VEC_PER_LANE = D_PER_LANE / 4;
  // With interleaved `d(v) = v*(G*4) + lane_in_group*4`, rows are read uniformly by all lanes
  // (0-way conflict for any multiple-of-32 stride) and written row-by-row for D_PAD >= 64.
  // Keeping D_STRIDE = D_PAD for D_PAD >= 64 packs D=128 into exactly 16,384 B (4 WGs/CU!).
  constexpr int D_STRIDE = (D_PAD >= 64) ? D_PAD : (D_PAD + 4);
  constexpr int VECS_PER_ROW = D_PAD / 4;
  constexpr int TOTAL_KV_VECS = BC * VECS_PER_ROW;

  static_assert(D_PAD % G == 0, "D_PAD must be divisible by G");
  static_assert(D_PER_LANE % 4 == 0, "D_PER_LANE must be a multiple of 4");
  static_assert(BC % SUB_BC == 0, "BC must be a multiple of SUB_BC");
  static_assert(G == 4 || G == 8, "G must be 4 or 8");
  static_assert(ROWS == 1 || ROWS == 2, "ROWS must be 1 or 2");

  const int tid = threadIdx.x;
  const int group_id = tid / G;
  const int lane_in_group = tid % G;
  const int lane_d0 = lane_in_group * 4;

  const int q_block_start = static_cast<int>(blockIdx.x) * BR;
  const int hq = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int hkv = (gqa_ratio == 1) ? hq : (hq / gqa_ratio);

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

  float4 q_reg[ROWS][VEC_PER_LANE];
  float4 o_reg[ROWS][VEC_PER_LANE];
  float m_reg[ROWS];
  float l_reg[ROWS];

  const bool q_aligned = (q_vec_aligned != 0);
  #pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    const int q_row = q_block_start + group_id * ROWS + r;
    if (q_row < Sq) {
      const T* q_ptr = Q_head + static_cast<int64_t>(q_row) * q_ss;
      if (q_aligned) {
        #pragma unroll
        for (int v = 0; v < VEC_PER_LANE; ++v) {
          const int d = v * (G * 4) + lane_d0;
          const float4 qv = (d < D) ? load_vec4_aligned<T>(q_ptr + d)
                                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          q_reg[r][v] = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
        }
      } else {
        #pragma unroll
        for (int v = 0; v < VEC_PER_LANE; ++v) {
          const int d = v * (G * 4) + lane_d0;
          const float4 qv = load_vec4_guarded<T>(q_ptr, d, D, false);
          q_reg[r][v] = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
        }
      }
    } else {
      #pragma unroll
      for (int v = 0; v < VEC_PER_LANE; ++v) {
        q_reg[r][v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
    #pragma unroll
    for (int v = 0; v < VEC_PER_LANE; ++v) {
      o_reg[r][v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    m_reg[r] = -INFINITY;
    l_reg[r] = 0.0f;
  }

  __shared__ float K_lds[BC][D_STRIDE];
  __shared__ float V_lds[BC][D_STRIDE];

  // Causal upper-triangle early exit: keys with kv_col > q_block_max are masked for every row.
  const int q_block_limit = q_block_start + BR;
  const int kv_end = is_causal ? (q_block_limit < Skv ? q_block_limit : Skv) : Skv;

  const bool kv_fast_aligned = (k_vec_aligned != 0) && (v_vec_aligned != 0);

  for (int kv_start = 0; kv_start < kv_end; kv_start += BC) {
    // 1. Cooperatively load K_tile[BC, D_PAD] and V_tile[BC, D_PAD] into LDS.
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

    // 2. Process BC keys in SUB_BC chunks to keep VGPR footprint minimal (0 spills).
    #pragma unroll 1
    for (int c_sub = 0; c_sub < BC; c_sub += SUB_BC) {
      if (kv_start + c_sub >= kv_end) {
        break;
      }

      float s_reg[ROWS][SUB_BC];
      float row_max[ROWS];
      #pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        row_max[r] = -INFINITY;
      }

      // 2a + 2b + 2c. Bank-conflict-free Q @ K^T scores (v_mac_f32), ds_swizzle_b32 reduction,
      // optional mask / causal / bounds masking, and sub-tile row maxima.
      #pragma unroll
      for (int c = 0; c < SUB_BC; ++c) {
        float sum[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
          sum[r] = 0.0f;
        }
        const float4* k_ptr =
            reinterpret_cast<const float4*>(&K_lds[c_sub + c][lane_d0]);
        #pragma unroll
        for (int v = 0; v < VEC_PER_LANE; ++v) {
          const float4 kv = k_ptr[v * G];
          #pragma unroll
          for (int r = 0; r < ROWS; ++r) {
            sum[r] += q_reg[r][v].x * kv.x;
            sum[r] += q_reg[r][v].y * kv.y;
            sum[r] += q_reg[r][v].z * kv.z;
            sum[r] += q_reg[r][v].w * kv.w;
          }
        }
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
          sum[r] += shfl_xor_swizzle<1>(sum[r]);
          sum[r] += shfl_xor_swizzle<2>(sum[r]);
          if constexpr (G >= 8) {
            sum[r] += shfl_xor_swizzle<4>(sum[r]);
          }
        }

        if (!full_valid_tile || HAS_MASK) {
          const int kv_col = kv_start + c_sub + c;
          if (kv_col >= Skv) {
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
              sum[r] = -INFINITY;
            }
          } else {
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) {
              const int q_row = q_block_start + group_id * ROWS + r;
              if constexpr (HAS_MASK) {
                if (q_row < Sq) {
                  const int64_t m_off =
                      mask_bh + static_cast<int64_t>(q_row) * mask_sq_stride + kv_col;
                  sum[r] += load_mask_value(attn_mask, m_off, mask_dtype);
                }
              }
              if (is_causal) {
                sum[r] = (kv_col > q_row) ? -INFINITY : sum[r];
              }
            }
          }
        }

        #pragma unroll
        for (int r = 0; r < ROWS; ++r) {
          row_max[r] = fmaxf(row_max[r], sum[r]);
          asm volatile("" : "+v"(sum[r]) : : "memory");
          s_reg[r][c] = sum[r];
        }
      }

      // 2d. Branchless online softmax update (in-place s_reg -> p_reg, NaN-free even when
      // m_new == -INFINITY because `(-INFINITY - 0.0f) * kLog2E == -INFINITY` -> exp2 == 0.0f).
      #pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        const float m_new = fmaxf(m_reg[r], row_max[r]);
        const float m_safe = (m_new > -INFINITY) ? m_new : 0.0f;
        const float alpha = fast_exp2f((m_reg[r] - m_safe) * kLog2E);
        float sum_p = 0.0f;
        #pragma unroll
        for (int c = 0; c < SUB_BC; ++c) {
          const float pv = fast_exp2f((s_reg[r][c] - m_safe) * kLog2E);
          s_reg[r][c] = pv;
          sum_p += pv;
        }
        l_reg[r] = l_reg[r] * alpha + sum_p;
        m_reg[r] = m_new;
        #pragma unroll
        for (int v = 0; v < VEC_PER_LANE; ++v) {
          o_reg[r][v].x *= alpha;
          o_reg[r][v].y *= alpha;
          o_reg[r][v].z *= alpha;
          o_reg[r][v].w *= alpha;
        }
      }

      // 2e. Accumulate P @ V in FP32 registers (0 shuffles, 0-way LDS bank conflicts).
      #pragma unroll
      for (int c = 0; c < SUB_BC; ++c) {
        const float4* v_ptr =
            reinterpret_cast<const float4*>(&V_lds[c_sub + c][lane_d0]);
        #pragma unroll
        for (int v = 0; v < VEC_PER_LANE; ++v) {
          const float4 vv = v_ptr[v * G];
          #pragma unroll
          for (int r = 0; r < ROWS; ++r) {
            const float w = s_reg[r][c];
            o_reg[r][v].x += w * vv.x;
            o_reg[r][v].y += w * vv.y;
            o_reg[r][v].z += w * vv.z;
            o_reg[r][v].w += w * vv.w;
          }
        }
        asm volatile("" : : : "memory");
      }
    }

    __syncthreads();
  }

  // 3. Final normalization & coalesced store (fully masked rows with l == 0 safely output 0.0f).
  const bool o_aligned = (o_vec_aligned != 0);
  #pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    const int q_row = q_block_start + group_id * ROWS + r;
    if (q_row < Sq) {
      const float inv_l = (l_reg[r] > 0.0f) ? fast_rcpf(l_reg[r]) : 0.0f;
      T* o_ptr = O_head + static_cast<int64_t>(q_row) * o_ss;
      if (o_aligned) {
        #pragma unroll
        for (int v = 0; v < VEC_PER_LANE; ++v) {
          const int d = v * (G * 4) + lane_d0;
          if (d < D) {
            const float4 out_v = make_float4(
                o_reg[r][v].x * inv_l, o_reg[r][v].y * inv_l,
                o_reg[r][v].z * inv_l, o_reg[r][v].w * inv_l);
            store_vec4_aligned<T>(o_ptr + d, out_v);
          }
        }
      } else {
        #pragma unroll
        for (int v = 0; v < VEC_PER_LANE; ++v) {
          const int d = v * (G * 4) + lane_d0;
          const float4 out_v = make_float4(
              o_reg[r][v].x * inv_l, o_reg[r][v].y * inv_l,
              o_reg[r][v].z * inv_l, o_reg[r][v].w * inv_l);
          store_vec4_guarded<T>(o_ptr, d, D, out_v, false);
        }
      }
    }
  }
}

// ============================================================================
// Polaris gfx803 Wave64 Split-KV FlashDecoding (Pass 1 + Pass 2 + Workspace)
// ============================================================================
// Activates automatically for decode regime (`Sq <= 8`, effective `Skv >= 128`)
// unless `GFX803_DISABLE_FLASH_DECODE=1`.
//
// Pass 1 (`flash_decode_splitkv_kernel`):
//   - Grid: (B * Hq, Sq, num_splits), Block: 256 threads (4 Wave64s).
//   - Splits the KV sequence across `num_splits in [2, 32]` workgroups per (b, hq, q).
//   - Within each workgroup, `NUM_GROUPS = 256 / G` groups stream KV tokens directly from
//     global memory with 100% coalesced `uint4` (FP16 fast path) or `float4` (FP32) loads,
//     0 inner-loop barriers, 0 `v_fma_f32`, 0 `ds_bpermute`, and 0 spills.
//   - Reduces the `NUM_GROUPS` partial online-softmax states once via LDS into
//     `(O_partial[slot, D_PAD], m_partial[slot], l_partial[slot])` (FP32).
//
// Pass 2 (`flash_decode_combine_kernel`):
//   - Grid: (B * Hq, Sq, 1), Block: (D_PAD <= 64 ? 64 : 128).
//   - Log-sum-exp merges the `num_splits` FP32 partials and writes final FP16/FP32 output
//     directly to `O` (supporting arbitrary strided output and `0.0f` all-masked guard).

struct FlashDecodeWorkspace {
  static constexpr size_t kMaxBytes = 16ULL * 1024ULL * 1024ULL;  // 16 MiB cap
  std::mutex mu;
  float* ptr = nullptr;
  size_t capacity_bytes = 0;
  hipStream_t last_stream = nullptr;
  bool atexit_registered = false;

  static FlashDecodeWorkspace& instance() {
    static FlashDecodeWorkspace ws;
    return ws;
  }

  static void cleanup_on_exit() {
    FlashDecodeWorkspace& ws = instance();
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
      size_t alloc_bytes = needed_bytes < (2ULL * 1024ULL * 1024ULL)
                               ? (2ULL * 1024ULL * 1024ULL)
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
        std::atexit(&FlashDecodeWorkspace::cleanup_on_exit);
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

constexpr int kFlashDecodeMaxSplits = 32;

template <typename T>
__device__ __forceinline__ bool use_half8_fast_path() {
  return false;
}

template <>
__device__ __forceinline__ bool use_half8_fast_path<__half>() {
  return true;
}

template <typename T>
__device__ __forceinline__ void load_half8_pair(const T* ptr, float4& lo, float4& hi);

template <>
__device__ __forceinline__ void load_half8_pair<__half>(
    const __half* ptr, float4& lo, float4& hi) {
  unpack_half8(*reinterpret_cast<const uint4*>(ptr), lo, hi);
}

template <>
__device__ __forceinline__ void load_half8_pair<float>(
    const float* ptr, float4& lo, float4& hi) {
  lo = *reinterpret_cast<const float4*>(ptr);
  hi = *reinterpret_cast<const float4*>(ptr + 4);
}

template <typename T, int D_PAD, int G, bool HAS_MASK>
__global__ __launch_bounds__(256, 3) void flash_decode_splitkv_kernel(
    const T* __restrict__ Q,
    const T* __restrict__ K,
    const T* __restrict__ V,
    float* __restrict__ O_partial,
    float* __restrict__ m_partial,
    float* __restrict__ l_partial,
    const void* __restrict__ attn_mask,
    int mask_dtype,
    int mask_b_stride,
    int mask_h_stride,
    int mask_sq_stride,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int Hq,
    int gqa_ratio,
    int Sq,
    int Skv,
    int D,
    float scale,
    int is_causal,
    int num_splits,
    int q_vec_aligned,
    int k_vec_aligned,
    int v_vec_aligned,
    int k_vec8_aligned,
    int v_vec8_aligned) {
  constexpr int THREADS = 256;
  constexpr int NUM_GROUPS = THREADS / G;
  constexpr int D_PER_LANE = D_PAD / G;
  constexpr int VEC_PER_LANE = D_PER_LANE / 4;
  constexpr bool CAN_HALF8 = (D_PER_LANE == 8);

  static_assert(D_PAD % G == 0, "D_PAD must be divisible by G");
  static_assert(D_PER_LANE % 4 == 0, "D_PER_LANE must be a multiple of 4");
  static_assert(G == 4 || G == 8 || G == 16, "G must be 4, 8, or 16");
  static_assert(NUM_GROUPS <= 64, "NUM_GROUPS must be <= 64");

  const int tid = threadIdx.x;
  const int group_id = tid / G;
  const int lane_in_group = tid % G;

  const int bh = static_cast<int>(blockIdx.x);
  const int b = bh / Hq;
  const int hq = bh - b * Hq;
  const int q_idx = static_cast<int>(blockIdx.y);
  const int split_idx = static_cast<int>(blockIdx.z);
  const int hkv = (gqa_ratio == 1) ? hq : (hq / gqa_ratio);

  const T* Q_row = make_uniform_ptr(
      Q + static_cast<int64_t>(b) * q_sb + static_cast<int64_t>(hq) * q_sh +
      static_cast<int64_t>(q_idx) * q_ss);
  const T* K_head = make_uniform_ptr(
      K + static_cast<int64_t>(b) * k_sb + static_cast<int64_t>(hkv) * k_sh);
  const T* V_head = make_uniform_ptr(
      V + static_cast<int64_t>(b) * v_sb + static_cast<int64_t>(hkv) * v_sh);

  int64_t mask_row_off = 0;
  if constexpr (HAS_MASK) {
    mask_row_off = make_uniform_i64(
        static_cast<int64_t>(b) * mask_b_stride +
        static_cast<int64_t>(hq) * mask_h_stride +
        static_cast<int64_t>(q_idx) * mask_sq_stride);
  }

  // For FP16 with D_PER_LANE == 8 (D_PAD in {32, 64, 128}), contiguous 8-half (`uint4`)
  // lane layout `d = lane_in_group * 8` issues a single coalesced 128-bit load per K/V token!
  // For FP32 or D_PAD == 96, interleaved `float4` layout `d = v * (G * 4) + lane_in_group * 4`
  // keeps every `float4` load 100% coalesced across all G lanes.
  const bool half8_mode =
      CAN_HALF8 && use_half8_fast_path<T>() && (k_vec8_aligned != 0) && (v_vec8_aligned != 0);

  float4 q_reg[VEC_PER_LANE];
  float4 o_acc[VEC_PER_LANE];

  const bool q_aligned = (q_vec_aligned != 0);
  if (half8_mode) {
    if constexpr (CAN_HALF8) {
      const int d0 = lane_in_group * 8;
      float4 qlo = load_vec4_guarded<T>(Q_row, d0 + 0, D, q_aligned);
      float4 qhi = load_vec4_guarded<T>(Q_row, d0 + 4, D, q_aligned);
      q_reg[0] = make_float4(qlo.x * scale, qlo.y * scale, qlo.z * scale, qlo.w * scale);
      q_reg[1] = make_float4(qhi.x * scale, qhi.y * scale, qhi.z * scale, qhi.w * scale);
    }
  } else {
    #pragma unroll
    for (int v = 0; v < VEC_PER_LANE; ++v) {
      const int d = v * (G * 4) + lane_in_group * 4;
      const float4 qv = load_vec4_guarded<T>(Q_row, d, D, q_aligned);
      q_reg[v] = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
    }
  }

  #pragma unroll
  for (int v = 0; v < VEC_PER_LANE; ++v) {
    o_acc[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  float m_acc = -INFINITY;
  float l_acc = 0.0f;

  const int tokens_per_split = (Skv + num_splits - 1) / num_splits;
  const int kv_start = split_idx * tokens_per_split;
  int kv_end = kv_start + tokens_per_split;
  if (kv_end > Skv) kv_end = Skv;
  if (is_causal && (q_idx + 1) < kv_end) kv_end = q_idx + 1;

  if (half8_mode) {
    if constexpr (CAN_HALF8) {
      const int d0 = lane_in_group * 8;
      #pragma unroll 1
      for (int kv_col = kv_start + group_id; kv_col < kv_end; kv_col += NUM_GROUPS) {
        const T* k_row = K_head + static_cast<int64_t>(kv_col) * k_ss;
        float4 klo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 khi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (d0 < D) {
          load_half8_pair<T>(k_row + d0, klo, khi);
        }
        float score = 0.0f;
        score += q_reg[0].x * klo.x;
        score += q_reg[0].y * klo.y;
        score += q_reg[0].z * klo.z;
        score += q_reg[0].w * klo.w;
        score += q_reg[1].x * khi.x;
        score += q_reg[1].y * khi.y;
        score += q_reg[1].z * khi.z;
        score += q_reg[1].w * khi.w;

        score += shfl_xor_swizzle<1>(score);
        score += shfl_xor_swizzle<2>(score);
        if constexpr (G >= 8) score += shfl_xor_swizzle<4>(score);
        if constexpr (G >= 16) score += shfl_xor_swizzle<8>(score);

        if constexpr (HAS_MASK) {
          score += load_mask_value(attn_mask, mask_row_off + kv_col, mask_dtype);
        }

        const float m_new = fmaxf(m_acc, score);
        const float m_safe = (m_new > -INFINITY) ? m_new : 0.0f;
        const float alpha = fast_exp2f((m_acc - m_safe) * kLog2E);
        const float p = fast_exp2f((score - m_safe) * kLog2E);
        l_acc = l_acc * alpha + p;
        m_acc = m_new;

        const T* v_row = V_head + static_cast<int64_t>(kv_col) * v_ss;
        float4 vlo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 vhi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (d0 < D) {
          load_half8_pair<T>(v_row + d0, vlo, vhi);
        }
        o_acc[0].x *= alpha; o_acc[0].x += p * vlo.x;
        o_acc[0].y *= alpha; o_acc[0].y += p * vlo.y;
        o_acc[0].z *= alpha; o_acc[0].z += p * vlo.z;
        o_acc[0].w *= alpha; o_acc[0].w += p * vlo.w;
        o_acc[1].x *= alpha; o_acc[1].x += p * vhi.x;
        o_acc[1].y *= alpha; o_acc[1].y += p * vhi.y;
        o_acc[1].z *= alpha; o_acc[1].z += p * vhi.z;
        o_acc[1].w *= alpha; o_acc[1].w += p * vhi.w;
      }
    }
  } else {
    const bool k_aligned = (k_vec_aligned != 0);
    const bool v_aligned = (v_vec_aligned != 0);
    #pragma unroll 1
    for (int kv_col = kv_start + group_id; kv_col < kv_end; kv_col += NUM_GROUPS) {
      const T* k_row = K_head + static_cast<int64_t>(kv_col) * k_ss;
      float score = 0.0f;
      #pragma unroll
      for (int v = 0; v < VEC_PER_LANE; ++v) {
        const int d = v * (G * 4) + lane_in_group * 4;
        const float4 kv = load_vec4_guarded<T>(k_row, d, D, k_aligned);
        score += q_reg[v].x * kv.x;
        score += q_reg[v].y * kv.y;
        score += q_reg[v].z * kv.z;
        score += q_reg[v].w * kv.w;
      }

      score += shfl_xor_swizzle<1>(score);
      score += shfl_xor_swizzle<2>(score);
      if constexpr (G >= 8) score += shfl_xor_swizzle<4>(score);
      if constexpr (G >= 16) score += shfl_xor_swizzle<8>(score);

      if constexpr (HAS_MASK) {
        score += load_mask_value(attn_mask, mask_row_off + kv_col, mask_dtype);
      }

      const float m_new = fmaxf(m_acc, score);
      const float m_safe = (m_new > -INFINITY) ? m_new : 0.0f;
      const float alpha = fast_exp2f((m_acc - m_safe) * kLog2E);
      const float p = fast_exp2f((score - m_safe) * kLog2E);
      l_acc = l_acc * alpha + p;
      m_acc = m_new;

      const T* v_row = V_head + static_cast<int64_t>(kv_col) * v_ss;
      #pragma unroll
      for (int v = 0; v < VEC_PER_LANE; ++v) {
        const int d = v * (G * 4) + lane_in_group * 4;
        const float4 vv = load_vec4_guarded<T>(v_row, d, D, v_aligned);
        o_acc[v].x *= alpha; o_acc[v].x += p * vv.x;
        o_acc[v].y *= alpha; o_acc[v].y += p * vv.y;
        o_acc[v].z *= alpha; o_acc[v].z += p * vv.z;
        o_acc[v].w *= alpha; o_acc[v].w += p * vv.w;
      }
    }
  }

  // Workgroup reduction across NUM_GROUPS partial online-softmax accumulators (0 ds_bpermute).
  __shared__ float O_red[NUM_GROUPS][D_PAD];
  __shared__ float m_red[NUM_GROUPS];
  __shared__ float l_red[NUM_GROUPS];
  __shared__ float w_red[NUM_GROUPS];
  __shared__ float inv_l_split_s;

  if (half8_mode) {
    if constexpr (CAN_HALF8) {
      const int d0 = lane_in_group * 8;
      *reinterpret_cast<float4*>(&O_red[group_id][d0 + 0]) = o_acc[0];
      *reinterpret_cast<float4*>(&O_red[group_id][d0 + 4]) = o_acc[1];
    }
  } else {
    #pragma unroll
    for (int v = 0; v < VEC_PER_LANE; ++v) {
      const int d = v * (G * 4) + lane_in_group * 4;
      *reinterpret_cast<float4*>(&O_red[group_id][d]) = o_acc[v];
    }
  }
  if (lane_in_group == 0) {
    m_red[group_id] = m_acc;
    l_red[group_id] = l_acc;
  }
  __syncthreads();

  const int64_t slot =
      (static_cast<int64_t>(bh) * Sq + q_idx) * num_splits + split_idx;

  if (tid == 0) {
    float m_sp = -INFINITY;
    #pragma unroll 1
    for (int g = 0; g < NUM_GROUPS; ++g) {
      m_sp = fmaxf(m_sp, m_red[g]);
    }
    const float m_safe = (m_sp > -INFINITY) ? m_sp : 0.0f;
    float l_sp = 0.0f;
    #pragma unroll 1
    for (int g = 0; g < NUM_GROUPS; ++g) {
      const float lg = l_red[g];
      const float sg =
          (lg > 0.0f) ? fast_exp2f((m_red[g] - m_safe) * kLog2E) : 0.0f;
      w_red[g] = sg;
      l_sp += lg * sg;
    }
    m_partial[slot] = m_sp;
    l_partial[slot] = l_sp;
    inv_l_split_s = (l_sp > 0.0f) ? fast_rcpf(l_sp) : 0.0f;
  }
  __syncthreads();

  if (tid < D_PAD) {
    float o_sum = 0.0f;
    #pragma unroll 4
    for (int g = 0; g < NUM_GROUPS; ++g) {
      o_sum += O_red[g][tid] * w_red[g];
    }
    O_partial[slot * D_PAD + tid] = o_sum * inv_l_split_s;
  }
}

template <typename T>
__global__ __launch_bounds__(128, 4) void flash_decode_combine_kernel(
    const float* __restrict__ O_partial,
    const float* __restrict__ m_partial,
    const float* __restrict__ l_partial,
    T* __restrict__ O,
    int64_t o_sb, int64_t o_sh, int64_t o_ss,
    int Hq,
    int Sq,
    int D,
    int D_PAD,
    int num_splits) {
  const int tid = threadIdx.x;
  const int bh = static_cast<int>(blockIdx.x);
  const int b = bh / Hq;
  const int hq = bh - b * Hq;
  const int q_idx = static_cast<int>(blockIdx.y);

  const int64_t slot_base = (static_cast<int64_t>(bh) * Sq + q_idx) * num_splits;

  __shared__ float w_split[kFlashDecodeMaxSplits];
  __shared__ float inv_l_global_s;

  if (tid == 0) {
    float m_global = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
      m_global = fmaxf(m_global, m_partial[slot_base + s]);
    }
    const float m_safe = (m_global > -INFINITY) ? m_global : 0.0f;
    float l_global = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      const float ls = l_partial[slot_base + s];
      const float ws =
          (ls > 0.0f) ? (ls * fast_exp2f((m_partial[slot_base + s] - m_safe) * kLog2E)) : 0.0f;
      w_split[s] = ws;
      l_global += ws;
    }
    inv_l_global_s = (l_global > 0.0f) ? fast_rcpf(l_global) : 0.0f;
  }
  __syncthreads();

  if (tid < D) {
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
      acc += w_split[s] * O_partial[(slot_base + s) * D_PAD + tid];
    }
    const float out_val = acc * inv_l_global_s;
    T* o_row = O + static_cast<int64_t>(b) * o_sb + static_cast<int64_t>(hq) * o_sh +
               static_cast<int64_t>(q_idx) * o_ss;
    store_scalar_f32<T>(o_row + tid, out_val);
  }
}

template <typename T>
inline bool is_vec4_aligned(const T* ptr, int64_t sb, int64_t sh, int64_t ss, int D) {
  if ((D & 3) != 0) return false;
  constexpr uintptr_t kAlign = sizeof(T) * 4;
  if ((reinterpret_cast<uintptr_t>(ptr) & (kAlign - 1)) != 0) return false;
  return ((sb & 3) == 0) && ((sh & 3) == 0) && ((ss & 3) == 0);
}

template <typename T>
inline bool is_vec8_aligned(const T* ptr, int64_t sb, int64_t sh, int64_t ss, int D) {
  if ((D & 7) != 0) return false;
  constexpr uintptr_t kAlign = sizeof(T) * 8;
  if ((reinterpret_cast<uintptr_t>(ptr) & (kAlign - 1)) != 0) return false;
  return ((sb & 7) == 0) && ((sh & 7) == 0) && ((ss & 7) == 0);
}

inline bool is_flash_decode_enabled() {
  const char* env = std::getenv("GFX803_DISABLE_FLASH_DECODE");
  return (env == nullptr || env[0] != '1' || env[1] != '\0');
}

inline int64_t align4_i64(int64_t n) {
  return (n + 3) & ~static_cast<int64_t>(3);
}

inline int choose_flash_decode_splits(int B, int Hq, int Sq, int Skv, int D_PAD) {
  const int64_t bhq = static_cast<int64_t>(B) * Hq * Sq;
  if (bhq <= 0 || Skv < 128) return 0;

  const int max_s_kv = Skv / 64;
  if (max_s_kv < 2) return 0;

  // Target >= 128 blocks (256 for long KV) across 32-36 CUs, capped to [2, 32] and 16 MiB.
  const int target_blocks = (Skv >= 2048) ? 256 : 128;
  int s = static_cast<int>((target_blocks + bhq - 1) / bhq);
  if (s < 2 && (bhq < 64 || Skv >= 256)) {
    s = 2;
  }
  if (s < 2) return 0;
  if (s > max_s_kv) s = max_s_kv;
  if (s > kFlashDecodeMaxSplits) s = kFlashDecodeMaxSplits;

  while (s >= 2) {
    const int64_t total_slots = bhq * s;
    const int64_t total_floats = total_slots * D_PAD + 2 * align4_i64(total_slots);
    const size_t bytes = static_cast<size_t>(total_floats) * sizeof(float);
    if (total_floats > 0 && bytes <= FlashDecodeWorkspace::kMaxBytes) {
      return s;
    }
    s /= 2;
  }
  return 0;
}

template <typename T, int D_PAD, int G>
int try_launch_flash_decode(
    const T* Q, const T* K, const T* V, T* O,
    const void* attn_mask, int mask_dtype,
    int mask_b_stride, int mask_h_stride, int mask_sq_stride,
    int64_t q_sb, int64_t q_sh, int64_t q_ss,
    int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t v_sb, int64_t v_sh, int64_t v_ss,
    int64_t o_sb, int64_t o_sh, int64_t o_ss,
    int B, int Hq, int Hkv, int Sq, int Skv, int D,
    float scale, int is_causal,
    hipStream_t stream,
    bool& handled) {
  handled = false;
  const int num_splits = choose_flash_decode_splits(B, Hq, Sq, Skv, D_PAD);
  if (num_splits < 2) {
    return 0;
  }

  const int64_t bh = static_cast<int64_t>(B) * Hq;
  const int64_t total_slots = bh * Sq * num_splits;
  const int64_t m_off = total_slots * D_PAD;
  const int64_t l_off = m_off + align4_i64(total_slots);
  const size_t needed_bytes =
      static_cast<size_t>(l_off + align4_i64(total_slots)) * sizeof(float);

  FlashDecodeWorkspace& ws = FlashDecodeWorkspace::instance();
  std::lock_guard<std::mutex> lock(ws.mu);
  float* base = ws.acquire_locked(needed_bytes, stream);
  if (base == nullptr) {
    return 0;  // Fall back cleanly to standard FA2 if workspace allocation fails.
  }

  float* O_partial = base;
  float* m_partial = base + m_off;
  float* l_partial = base + l_off;

  const int gqa_ratio = Hq / Hkv;
  const int q_vec_aligned = is_vec4_aligned(Q, q_sb, q_sh, q_ss, D) ? 1 : 0;
  const int k_vec_aligned = is_vec4_aligned(K, k_sb, k_sh, k_ss, D) ? 1 : 0;
  const int v_vec_aligned = is_vec4_aligned(V, v_sb, v_sh, v_ss, D) ? 1 : 0;
  const int k_vec8_aligned = is_vec8_aligned(K, k_sb, k_sh, k_ss, D) ? 1 : 0;
  const int v_vec8_aligned = is_vec8_aligned(V, v_sb, v_sh, v_ss, D) ? 1 : 0;

  const dim3 grid1(static_cast<unsigned int>(bh),
                   static_cast<unsigned int>(Sq),
                   static_cast<unsigned int>(num_splits));
  const dim3 block1(256, 1, 1);

  if (attn_mask != nullptr) {
    hipLaunchKernelGGL(
        (flash_decode_splitkv_kernel<T, D_PAD, G, true>),
        grid1, block1, 0, stream,
        Q, K, V, O_partial, m_partial, l_partial,
        attn_mask, mask_dtype, mask_b_stride, mask_h_stride, mask_sq_stride,
        q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss,
        Hq, gqa_ratio, Sq, Skv, D, scale, is_causal, num_splits,
        q_vec_aligned, k_vec_aligned, v_vec_aligned, k_vec8_aligned, v_vec8_aligned);
  } else {
    hipLaunchKernelGGL(
        (flash_decode_splitkv_kernel<T, D_PAD, G, false>),
        grid1, block1, 0, stream,
        Q, K, V, O_partial, m_partial, l_partial,
        nullptr, 0, 0, 0, 0,
        q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss,
        Hq, gqa_ratio, Sq, Skv, D, scale, is_causal, num_splits,
        q_vec_aligned, k_vec_aligned, v_vec_aligned, k_vec8_aligned, v_vec8_aligned);
  }

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    handled = true;
    return static_cast<int>(err);
  }

  const dim3 grid2(static_cast<unsigned int>(bh),
                   static_cast<unsigned int>(Sq),
                   1);
  const dim3 block2(static_cast<unsigned int>(D_PAD <= 64 ? 64 : 128), 1, 1);
  hipLaunchKernelGGL(
      (flash_decode_combine_kernel<T>),
      grid2, block2, 0, stream,
      O_partial, m_partial, l_partial, O,
      o_sb, o_sh, o_ss,
      Hq, Sq, D, D_PAD, num_splits);

  err = hipGetLastError();
  handled = true;
  return (err == hipSuccess) ? 0 : static_cast<int>(err);
}

template <
    typename T, int D_PAD, int THREADS, int G, int ROWS, int BC, int SUB_BC, int MIN_BLOCKS,
    int MIN_BLOCKS_MASK>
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
  constexpr int BR = (THREADS / G) * ROWS;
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
        (flash_attn_fwd_kernel<T, D_PAD, THREADS, G, ROWS, BC, SUB_BC_MASK, MIN_BLOCKS_MASK, true>),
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
        (flash_attn_fwd_kernel<T, D_PAD, THREADS, G, ROWS, BC, SUB_BC, MIN_BLOCKS, false>),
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

  // Decode regime: Wave64 Split-KV FlashDecoding when Sq <= 8 and effective KV length >= 128.
  const int eff_kv = is_causal ? (Sq < Skv ? Sq : Skv) : Skv;
  if (Sq <= 8 && eff_kv >= 128 && is_flash_decode_enabled()) {
    bool handled = false;
    int rc = 0;
    if (D <= 32) {
      rc = try_launch_flash_decode<T, 32, 4>(
          q_ptr, k_ptr, v_ptr, o_ptr,
          attn_mask, mask_dtype, mask_b_stride, mask_h_stride, mask_sq_stride,
          q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, o_sb, o_sh, o_ss,
          B, Hq, Hkv, Sq, Skv, D, scale, is_causal, stream, handled);
    } else if (D <= 64) {
      rc = try_launch_flash_decode<T, 64, 8>(
          q_ptr, k_ptr, v_ptr, o_ptr,
          attn_mask, mask_dtype, mask_b_stride, mask_h_stride, mask_sq_stride,
          q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, o_sb, o_sh, o_ss,
          B, Hq, Hkv, Sq, Skv, D, scale, is_causal, stream, handled);
    } else if (D <= 96) {
      rc = try_launch_flash_decode<T, 96, 8>(
          q_ptr, k_ptr, v_ptr, o_ptr,
          attn_mask, mask_dtype, mask_b_stride, mask_h_stride, mask_sq_stride,
          q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, o_sb, o_sh, o_ss,
          B, Hq, Hkv, Sq, Skv, D, scale, is_causal, stream, handled);
    } else {
      rc = try_launch_flash_decode<T, 128, 16>(
          q_ptr, k_ptr, v_ptr, o_ptr,
          attn_mask, mask_dtype, mask_b_stride, mask_h_stride, mask_sq_stride,
          q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, o_sb, o_sh, o_ss,
          B, Hq, Hkv, Sq, Skv, D, scale, is_causal, stream, handled);
    }
    if (handled) {
      return rc;
    }
  }

  if (D <= 32) {
    return launch_flash_attn_config<T, 32, 128, 4, 2, 16, 4, 3, 3>(
        q_ptr, k_ptr, v_ptr, o_ptr,
        attn_mask, mask_dtype, mask_b_stride, mask_h_stride, mask_sq_stride,
        q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, o_sb, o_sh, o_ss,
        B, Hq, Hkv, Sq, Skv, D, scale, is_causal, stream);
  } else if (D <= 64) {
    return launch_flash_attn_config<T, 64, 128, 4, 2, 16, 8, 2, 2>(
        q_ptr, k_ptr, v_ptr, o_ptr,
        attn_mask, mask_dtype, mask_b_stride, mask_h_stride, mask_sq_stride,
        q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, o_sb, o_sh, o_ss,
        B, Hq, Hkv, Sq, Skv, D, scale, is_causal, stream);
  } else if (D <= 96) {
    return launch_flash_attn_config<T, 96, 256, 8, 1, 16, 8, 4, 3>(
        q_ptr, k_ptr, v_ptr, o_ptr,
        attn_mask, mask_dtype, mask_b_stride, mask_h_stride, mask_sq_stride,
        q_sb, q_sh, q_ss, k_sb, k_sh, k_ss, v_sb, v_sh, v_ss, o_sb, o_sh, o_ss,
        B, Hq, Hkv, Sq, Skv, D, scale, is_causal, stream);
  } else {
    constexpr int kMinBlocksD128 = (sizeof(T) == 4) ? 4 : 3;
    return launch_flash_attn_config<T, 128, 256, 8, 1, 16, 8, kMinBlocksD128, 3>(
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
