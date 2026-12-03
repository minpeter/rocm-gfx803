// Clean-room MIT native HIP Wave64 fused transformer elementwise & normalization kernels
// for AMD Polaris (gfx803).
//
// Design goals:
//   1. Zero PyTorch / libtorch C++ ABI dependency: exports a plain `extern "C"` C ABI loaded
//      via ctypes.CDLL (`libgfx803_fused_ops.so`) with 0 ms JIT startup latency.
//   2. Polaris GCN4 (gfx803) microarchitecture tuning:
//        - Wave64 native (warpSize == 64), 256 threads (4 Wave64s) per workgroup.
//        - Single-instruction `ds_swizzle_b32` (`XOR 16/8/4/2/1`) half-wave reductions +
//          minimal 32-byte / 64-byte LDS cross-half-wave combine (0 `ds_bpermute`, single
//          barrier per reduction).
//        - Full-rate 1-cycle `v_mac_f32` (`acc += a * b`, compiled with `-ffp-contract=off`)
//          and hardware `v_rsq_f32` / `v_rcp_f32` / `v_exp_f32` with non-FMA Newton-Raphson
//          refinement, guaranteeing `v_fma_f32 == 0` and `v_mac_f32 > 0`.
//        - Zero VGPR spills, zero SGPR spills, zero scratch bytes/lane across every kernel.
//        - Coalesced 16-byte vectorized loads/stores (`uint4` = 8 FP16, `float4` = 4 FP32)
//          when aligned, with clean scalar fallbacks for arbitrary widths and alignments.
//   3. Exported C ABI (FP16 + FP32):
//        - gfx803_rms_norm_f16 / gfx803_rms_norm_f32
//        - gfx803_layer_norm_f16 / gfx803_layer_norm_f32
//        - gfx803_swiglu_f16 / gfx803_swiglu_f32
//        - gfx803_rope_f16 / gfx803_rope_f32

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kBlockThreads = 256;
constexpr int kHalfWavesPerBlock = kBlockThreads / 32;  // 8 half-waves of 32 lanes
constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kMaxFiniteF32 = 3.402823466e+38f;

// ---------------------------------------------------------------------------
// Polaris (gfx803) low-level intrinsics & vector packing helpers
// ---------------------------------------------------------------------------

template <typename T>
__device__ __forceinline__ T* make_uniform_ptr(T* ptr) {
  const uintptr_t u = reinterpret_cast<uintptr_t>(ptr);
  const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u));
  const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32));
  return reinterpret_cast<T*>((static_cast<uintptr_t>(hi) << 32) | lo);
}

__device__ __forceinline__ float fast_rsqrtf(float x) {
  // Hardware `v_rsq_f32` (~1 ULP) + 1 non-FMA Newton-Raphson refinement step:
  //   y1 = y0 * (1.5f - (0.5f * x * y0) * y0)
  // Computing `(half_x * y) * y` avoids `y * y` overflow/underflow at extreme exponents,
  // and guarding finite positive x keeps x == 0 -> +inf, x == +inf -> 0, NaN -> NaN.
  const float y = __builtin_amdgcn_rsqf(x);
  const float half_x = 0.5f * x;
  const float hy = half_x * y;
  float corr = 1.5f;
  corr += (-hy) * y;
  const float refined = y * corr;
  return (x > 0.0f && x <= kMaxFiniteF32) ? refined : y;
}

__device__ __forceinline__ float fast_silu(float g) {
  // silu(g) = g / (1 + exp2(-g * LOG2E))
  // Clamp exponent to [-125.5, +125.5] so exp2 and Newton rcp stay strictly finite/normal,
  // and mask g <= -87.0f directly to 0.0f so g = -100 / -1e6 / -inf never yields 0 * inf = NaN.
  const float neg_e = fminf(fmaxf(-g * kLog2E, -125.5f), 125.5f);
  const float d = 1.0f + __builtin_amdgcn_exp2f(neg_e);
  const float r0 = __builtin_amdgcn_rcpf(d);
  float corr = 2.0f;
  corr += (-d) * r0;
  const float r = r0 * corr;
  return (g <= -87.0f) ? 0.0f : (g * r);
}

template <int XOR_MASK>
__device__ __forceinline__ float shfl_xor_swizzle(float val) {
  // Single-instruction GCN4 `ds_swizzle_b32` (bitmask mode: and=0x1F, or=0, xor=XOR_MASK).
  // Valid for XOR_MASK in {1, 2, 4, 8, 16} (within each 32-lane half of Wave64).
  constexpr int kPattern = 0x1F | (XOR_MASK << 10);
  int bits;
  memcpy(&bits, &val, sizeof(bits));
  bits = __builtin_amdgcn_ds_swizzle(bits, kPattern);
  float out;
  memcpy(&out, &bits, sizeof(out));
  return out;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
  // Reduce within each 32-lane half-wave via 5x `ds_swizzle_b32` (0 `ds_bpermute`).
  val += shfl_xor_swizzle<16>(val);
  val += shfl_xor_swizzle<8>(val);
  val += shfl_xor_swizzle<4>(val);
  val += shfl_xor_swizzle<2>(val);
  val += shfl_xor_swizzle<1>(val);

  const int tid = threadIdx.x;
  if ((tid & 31) == 0) {
    smem[tid >> 5] = val;
  }
  __syncthreads();

  // All lanes broadcast-read the 8 half-wave partials (0 bank conflicts, no 2nd barrier).
  const float s01 = smem[0] + smem[1];
  const float s23 = smem[2] + smem[3];
  const float s45 = smem[4] + smem[5];
  const float s67 = smem[6] + smem[7];
  return (s01 + s23) + (s45 + s67);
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

__device__ __forceinline__ uint4 pack_half8(float4 lo, float4 hi) {
  const uint2 p0 = pack_half4(lo);
  const uint2 p1 = pack_half4(hi);
  return make_uint4(p0.x, p0.y, p1.x, p1.y);
}

template <typename T>
__device__ __forceinline__ float load_scalar(const T* ptr);

template <>
__device__ __forceinline__ float load_scalar<float>(const float* ptr) {
  return *ptr;
}

template <>
__device__ __forceinline__ float load_scalar<__half>(const __half* ptr) {
  return __half2float(*ptr);
}

template <typename T>
__device__ __forceinline__ void store_scalar(T* ptr, float v);

template <>
__device__ __forceinline__ void store_scalar<float>(float* ptr, float v) {
  *ptr = v;
}

template <>
__device__ __forceinline__ void store_scalar<__half>(__half* ptr, float v) {
  *ptr = __float2half_rn(v);
}

__host__ __forceinline__ bool is_aligned_16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

// Fast exact unsigned 32-bit divider (Granlund-Montgomery) for RoPE `row % seq_len`
// without emitting GPU integer-division helper calls.
struct FastU32Div {
  uint32_t divisor;
  uint32_t magic;
  uint32_t shift;
  uint32_t mask;  // non-zero iff divisor is power-of-two (mask = divisor - 1)
};

__host__ __forceinline__ FastU32Div make_fast_u32_div(uint32_t d) {
  FastU32Div fd{d, 0u, 0u, 0u};
  if (d <= 1u) {
    return fd;
  }
  if ((d & (d - 1u)) == 0u) {
    fd.mask = d - 1u;
    return fd;
  }
  const uint32_t l = 32u - static_cast<uint32_t>(__builtin_clz(d - 1u));
  const uint64_t m64 = ((1ULL << (32u + l)) + static_cast<uint64_t>(d) - 1ULL) /
                       static_cast<uint64_t>(d);
  fd.magic = static_cast<uint32_t>(m64 - (1ULL << 32));
  fd.shift = l - 1u;
  return fd;
}

__device__ __forceinline__ uint32_t fast_u32_mod(uint32_t n, FastU32Div fd) {
  if (fd.divisor <= 1u) {
    return 0u;
  }
  if (fd.mask != 0u) {
    return n & fd.mask;
  }
  const uint32_t t = __umulhi(fd.magic, n);
  const uint32_t q = (t + ((n - t) >> 1)) >> fd.shift;
  return n - q * fd.divisor;
}

// ---------------------------------------------------------------------------
// 1. RMSNorm kernels (FP16 / FP32, vectorized 16B & scalar fallback)
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(kBlockThreads) void rms_norm_f16_vec8_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    int cols,
    float inv_cols,
    float eps) {
  __shared__ float smem[kHalfWavesPerBlock];

  const int64_t row_off = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(cols);
  const uint4* x_row = make_uniform_ptr(reinterpret_cast<const uint4*>(x + row_off));
  uint4* out_row = make_uniform_ptr(reinterpret_cast<uint4*>(out + row_off));
  const uint4* w_vec = reinterpret_cast<const uint4*>(weight);
  const int vec_cols = cols >> 3;
  const int tid = threadIdx.x;

  float sum_sq = 0.0f;
  for (int v = tid; v < vec_cols; v += kBlockThreads) {
    float4 lo, hi;
    unpack_half8(x_row[v], lo, hi);
    sum_sq += lo.x * lo.x;
    sum_sq += lo.y * lo.y;
    sum_sq += lo.z * lo.z;
    sum_sq += lo.w * lo.w;
    sum_sq += hi.x * hi.x;
    sum_sq += hi.y * hi.y;
    sum_sq += hi.z * hi.z;
    sum_sq += hi.w * hi.w;
  }

  const float total_sq = block_reduce_sum(sum_sq, smem);
  const float inv_rms = fast_rsqrtf(total_sq * inv_cols + eps);

  if (w_vec != nullptr) {
    for (int v = tid; v < vec_cols; v += kBlockThreads) {
      float4 lo, hi, wlo, whi;
      unpack_half8(x_row[v], lo, hi);
      unpack_half8(w_vec[v], wlo, whi);
      lo.x = (lo.x * inv_rms) * wlo.x;
      lo.y = (lo.y * inv_rms) * wlo.y;
      lo.z = (lo.z * inv_rms) * wlo.z;
      lo.w = (lo.w * inv_rms) * wlo.w;
      hi.x = (hi.x * inv_rms) * whi.x;
      hi.y = (hi.y * inv_rms) * whi.y;
      hi.z = (hi.z * inv_rms) * whi.z;
      hi.w = (hi.w * inv_rms) * whi.w;
      out_row[v] = pack_half8(lo, hi);
    }
  } else {
    for (int v = tid; v < vec_cols; v += kBlockThreads) {
      float4 lo, hi;
      unpack_half8(x_row[v], lo, hi);
      lo.x *= inv_rms;
      lo.y *= inv_rms;
      lo.z *= inv_rms;
      lo.w *= inv_rms;
      hi.x *= inv_rms;
      hi.y *= inv_rms;
      hi.z *= inv_rms;
      hi.w *= inv_rms;
      out_row[v] = pack_half8(lo, hi);
    }
  }
}

__global__ __launch_bounds__(kBlockThreads) void rms_norm_f32_vec4_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int cols,
    float inv_cols,
    float eps) {
  __shared__ float smem[kHalfWavesPerBlock];

  const int64_t row_off = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(cols);
  const float4* x_row = make_uniform_ptr(reinterpret_cast<const float4*>(x + row_off));
  float4* out_row = make_uniform_ptr(reinterpret_cast<float4*>(out + row_off));
  const float4* w_vec = reinterpret_cast<const float4*>(weight);
  const int vec_cols = cols >> 2;
  const int tid = threadIdx.x;

  float sum_sq = 0.0f;
  for (int v = tid; v < vec_cols; v += kBlockThreads) {
    const float4 xv = x_row[v];
    sum_sq += xv.x * xv.x;
    sum_sq += xv.y * xv.y;
    sum_sq += xv.z * xv.z;
    sum_sq += xv.w * xv.w;
  }

  const float total_sq = block_reduce_sum(sum_sq, smem);
  const float inv_rms = fast_rsqrtf(total_sq * inv_cols + eps);

  if (w_vec != nullptr) {
    for (int v = tid; v < vec_cols; v += kBlockThreads) {
      const float4 xv = x_row[v];
      const float4 wv = w_vec[v];
      float4 yv;
      yv.x = (xv.x * inv_rms) * wv.x;
      yv.y = (xv.y * inv_rms) * wv.y;
      yv.z = (xv.z * inv_rms) * wv.z;
      yv.w = (xv.w * inv_rms) * wv.w;
      out_row[v] = yv;
    }
  } else {
    for (int v = tid; v < vec_cols; v += kBlockThreads) {
      const float4 xv = x_row[v];
      float4 yv;
      yv.x = xv.x * inv_rms;
      yv.y = xv.y * inv_rms;
      yv.z = xv.z * inv_rms;
      yv.w = xv.w * inv_rms;
      out_row[v] = yv;
    }
  }
}

template <typename T>
__global__ __launch_bounds__(kBlockThreads) void rms_norm_scalar_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    T* __restrict__ out,
    int cols,
    float inv_cols,
    float eps) {
  __shared__ float smem[kHalfWavesPerBlock];

  const int64_t row_off = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(cols);
  const T* x_row = make_uniform_ptr(x + row_off);
  T* out_row = make_uniform_ptr(out + row_off);
  const int tid = threadIdx.x;

  float sum_sq = 0.0f;
  for (int c = tid; c < cols; c += kBlockThreads) {
    const float xv = load_scalar<T>(x_row + c);
    sum_sq += xv * xv;
  }

  const float total_sq = block_reduce_sum(sum_sq, smem);
  const float inv_rms = fast_rsqrtf(total_sq * inv_cols + eps);

  if (weight != nullptr) {
    for (int c = tid; c < cols; c += kBlockThreads) {
      const float yv = (load_scalar<T>(x_row + c) * inv_rms) * load_scalar<T>(weight + c);
      store_scalar<T>(out_row + c, yv);
    }
  } else {
    for (int c = tid; c < cols; c += kBlockThreads) {
      const float yv = load_scalar<T>(x_row + c) * inv_rms;
      store_scalar<T>(out_row + c, yv);
    }
  }
}

// ---------------------------------------------------------------------------
// 2. LayerNorm kernels (FP16 / FP32, two-pass exact centered variance)
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(kBlockThreads) void layer_norm_f16_vec8_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ weight,
    const __half* __restrict__ bias,
    __half* __restrict__ out,
    int cols,
    float inv_cols,
    float eps) {
  __shared__ float smem_mean[kHalfWavesPerBlock];
  __shared__ float smem_var[kHalfWavesPerBlock];

  const int64_t row_off = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(cols);
  const uint4* x_row = make_uniform_ptr(reinterpret_cast<const uint4*>(x + row_off));
  uint4* out_row = make_uniform_ptr(reinterpret_cast<uint4*>(out + row_off));
  const uint4* w_vec = reinterpret_cast<const uint4*>(weight);
  const uint4* b_vec = reinterpret_cast<const uint4*>(bias);
  const int vec_cols = cols >> 3;
  const int tid = threadIdx.x;

  // Pass 1: mean
  float sum = 0.0f;
  for (int v = tid; v < vec_cols; v += kBlockThreads) {
    float4 lo, hi;
    unpack_half8(x_row[v], lo, hi);
    sum += (lo.x + lo.y) + (lo.z + lo.w);
    sum += (hi.x + hi.y) + (hi.z + hi.w);
  }
  const float mean = block_reduce_sum(sum, smem_mean) * inv_cols;

  // Pass 2: centered variance (immune to catastrophic cancellation)
  float sum_sq = 0.0f;
  for (int v = tid; v < vec_cols; v += kBlockThreads) {
    float4 lo, hi;
    unpack_half8(x_row[v], lo, hi);
    const float d0 = lo.x - mean;
    const float d1 = lo.y - mean;
    const float d2 = lo.z - mean;
    const float d3 = lo.w - mean;
    const float d4 = hi.x - mean;
    const float d5 = hi.y - mean;
    const float d6 = hi.z - mean;
    const float d7 = hi.w - mean;
    sum_sq += d0 * d0;
    sum_sq += d1 * d1;
    sum_sq += d2 * d2;
    sum_sq += d3 * d3;
    sum_sq += d4 * d4;
    sum_sq += d5 * d5;
    sum_sq += d6 * d6;
    sum_sq += d7 * d7;
  }
  const float inv_std = fast_rsqrtf(block_reduce_sum(sum_sq, smem_var) * inv_cols + eps);

  // Pass 3: normalize + optional affine transform (lo then hi halves to minimize VGPRs)
  for (int v = tid; v < vec_cols; v += kBlockThreads) {
    const uint4 xv = x_row[v];
    const uint4 wv = (w_vec != nullptr) ? w_vec[v] : make_uint4(0u, 0u, 0u, 0u);
    const uint4 bv = (b_vec != nullptr) ? b_vec[v] : make_uint4(0u, 0u, 0u, 0u);

    auto apply_half4 = [&](uint2 x4, uint2 w4, uint2 b4) -> uint2 {
      float4 y = unpack_half4(x4);
      y.x = (y.x - mean) * inv_std;
      y.y = (y.y - mean) * inv_std;
      y.z = (y.z - mean) * inv_std;
      y.w = (y.w - mean) * inv_std;
      if (w_vec != nullptr && b_vec != nullptr) {
        const float4 wf = unpack_half4(w4);
        float4 bf = unpack_half4(b4);
        bf.x += y.x * wf.x;
        bf.y += y.y * wf.y;
        bf.z += y.z * wf.z;
        bf.w += y.w * wf.w;
        y = bf;
      } else if (w_vec != nullptr) {
        const float4 wf = unpack_half4(w4);
        y.x *= wf.x;
        y.y *= wf.y;
        y.z *= wf.z;
        y.w *= wf.w;
      } else if (b_vec != nullptr) {
        const float4 bf = unpack_half4(b4);
        y.x += bf.x;
        y.y += bf.y;
        y.z += bf.z;
        y.w += bf.w;
      }
      return pack_half4(y);
    };

    const uint2 p0 = apply_half4(
        make_uint2(xv.x, xv.y), make_uint2(wv.x, wv.y), make_uint2(bv.x, bv.y));
    const uint2 p1 = apply_half4(
        make_uint2(xv.z, xv.w), make_uint2(wv.z, wv.w), make_uint2(bv.z, bv.w));
    out_row[v] = make_uint4(p0.x, p0.y, p1.x, p1.y);
  }
}

__global__ __launch_bounds__(kBlockThreads) void layer_norm_f32_vec4_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int cols,
    float inv_cols,
    float eps) {
  __shared__ float smem_mean[kHalfWavesPerBlock];
  __shared__ float smem_var[kHalfWavesPerBlock];

  const int64_t row_off = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(cols);
  const float4* x_row = make_uniform_ptr(reinterpret_cast<const float4*>(x + row_off));
  float4* out_row = make_uniform_ptr(reinterpret_cast<float4*>(out + row_off));
  const float4* w_vec = reinterpret_cast<const float4*>(weight);
  const float4* b_vec = reinterpret_cast<const float4*>(bias);
  const int vec_cols = cols >> 2;
  const int tid = threadIdx.x;

  float sum = 0.0f;
  for (int v = tid; v < vec_cols; v += kBlockThreads) {
    const float4 xv = x_row[v];
    sum += (xv.x + xv.y) + (xv.z + xv.w);
  }
  const float mean = block_reduce_sum(sum, smem_mean) * inv_cols;

  float sum_sq = 0.0f;
  for (int v = tid; v < vec_cols; v += kBlockThreads) {
    const float4 xv = x_row[v];
    const float d0 = xv.x - mean;
    const float d1 = xv.y - mean;
    const float d2 = xv.z - mean;
    const float d3 = xv.w - mean;
    sum_sq += d0 * d0;
    sum_sq += d1 * d1;
    sum_sq += d2 * d2;
    sum_sq += d3 * d3;
  }
  const float inv_std = fast_rsqrtf(block_reduce_sum(sum_sq, smem_var) * inv_cols + eps);

  for (int v = tid; v < vec_cols; v += kBlockThreads) {
    const float4 xv = x_row[v];
    float4 yv;
    yv.x = (xv.x - mean) * inv_std;
    yv.y = (xv.y - mean) * inv_std;
    yv.z = (xv.z - mean) * inv_std;
    yv.w = (xv.w - mean) * inv_std;

    if (w_vec != nullptr && b_vec != nullptr) {
      const float4 wv = w_vec[v];
      float4 bv = b_vec[v];
      bv.x += yv.x * wv.x;
      bv.y += yv.y * wv.y;
      bv.z += yv.z * wv.z;
      bv.w += yv.w * wv.w;
      yv = bv;
    } else if (w_vec != nullptr) {
      const float4 wv = w_vec[v];
      yv.x *= wv.x;
      yv.y *= wv.y;
      yv.z *= wv.z;
      yv.w *= wv.w;
    } else if (b_vec != nullptr) {
      const float4 bv = b_vec[v];
      yv.x += bv.x;
      yv.y += bv.y;
      yv.z += bv.z;
      yv.w += bv.w;
    }
    out_row[v] = yv;
  }
}

template <typename T>
__global__ __launch_bounds__(kBlockThreads) void layer_norm_scalar_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    T* __restrict__ out,
    int cols,
    float inv_cols,
    float eps) {
  __shared__ float smem_mean[kHalfWavesPerBlock];
  __shared__ float smem_var[kHalfWavesPerBlock];

  const int64_t row_off = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(cols);
  const T* x_row = make_uniform_ptr(x + row_off);
  T* out_row = make_uniform_ptr(out + row_off);
  const int tid = threadIdx.x;

  float sum = 0.0f;
  for (int c = tid; c < cols; c += kBlockThreads) {
    sum += load_scalar<T>(x_row + c);
  }
  const float mean = block_reduce_sum(sum, smem_mean) * inv_cols;

  float sum_sq = 0.0f;
  for (int c = tid; c < cols; c += kBlockThreads) {
    const float d = load_scalar<T>(x_row + c) - mean;
    sum_sq += d * d;
  }
  const float inv_std = fast_rsqrtf(block_reduce_sum(sum_sq, smem_var) * inv_cols + eps);

  for (int c = tid; c < cols; c += kBlockThreads) {
    float y = (load_scalar<T>(x_row + c) - mean) * inv_std;
    if (weight != nullptr && bias != nullptr) {
      float b = load_scalar<T>(bias + c);
      b += y * load_scalar<T>(weight + c);
      y = b;
    } else if (weight != nullptr) {
      y *= load_scalar<T>(weight + c);
    } else if (bias != nullptr) {
      y += load_scalar<T>(bias + c);
    }
    store_scalar<T>(out_row + c, y);
  }
}

// ---------------------------------------------------------------------------
// 3. SwiGLU kernels (FP16 / FP32, vectorized 16B grid-stride + scalar tail)
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(kBlockThreads) void swiglu_f16_vec8_kernel(
    const __half* __restrict__ gate,
    const __half* __restrict__ up,
    __half* __restrict__ out,
    int64_t numel) {
  const int64_t vec_n = numel >> 3;
  const uint4* g_vec = reinterpret_cast<const uint4*>(gate);
  const uint4* u_vec = reinterpret_cast<const uint4*>(up);
  uint4* o_vec = reinterpret_cast<uint4*>(out);

  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(kBlockThreads);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
       idx < vec_n;
       idx += stride) {
    const uint4 gv = g_vec[idx];
    const uint4 uv = u_vec[idx];
    auto swiglu_h4 = [](uint2 g4, uint2 u4) -> uint2 {
      const float4 gf = unpack_half4(g4);
      const float4 uf = unpack_half4(u4);
      float4 of;
      of.x = fast_silu(gf.x) * uf.x;
      of.y = fast_silu(gf.y) * uf.y;
      of.z = fast_silu(gf.z) * uf.z;
      of.w = fast_silu(gf.w) * uf.w;
      return pack_half4(of);
    };
    const uint2 p0 = swiglu_h4(make_uint2(gv.x, gv.y), make_uint2(uv.x, uv.y));
    const uint2 p1 = swiglu_h4(make_uint2(gv.z, gv.w), make_uint2(uv.z, uv.w));
    o_vec[idx] = make_uint4(p0.x, p0.y, p1.x, p1.y);
  }

  const int64_t tail_base = vec_n << 3;
  if (blockIdx.x == 0 && (tail_base + threadIdx.x) < numel) {
    const int64_t i = tail_base + threadIdx.x;
    const float g = __half2float(gate[i]);
    const float u = __half2float(up[i]);
    out[i] = __float2half_rn(fast_silu(g) * u);
  }
}

__global__ __launch_bounds__(kBlockThreads) void swiglu_f32_vec4_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int64_t numel) {
  const int64_t vec_n = numel >> 2;
  const float4* g_vec = reinterpret_cast<const float4*>(gate);
  const float4* u_vec = reinterpret_cast<const float4*>(up);
  float4* o_vec = reinterpret_cast<float4*>(out);

  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(kBlockThreads);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
       idx < vec_n;
       idx += stride) {
    const float4 gv = g_vec[idx];
    const float4 uv = u_vec[idx];
    float4 ov;
    ov.x = fast_silu(gv.x) * uv.x;
    ov.y = fast_silu(gv.y) * uv.y;
    ov.z = fast_silu(gv.z) * uv.z;
    ov.w = fast_silu(gv.w) * uv.w;
    o_vec[idx] = ov;
  }

  const int64_t tail_base = vec_n << 2;
  if (blockIdx.x == 0 && (tail_base + threadIdx.x) < numel) {
    const int64_t i = tail_base + threadIdx.x;
    out[i] = fast_silu(gate[i]) * up[i];
  }
}

template <typename T>
__global__ __launch_bounds__(kBlockThreads) void swiglu_scalar_kernel(
    const T* __restrict__ gate,
    const T* __restrict__ up,
    T* __restrict__ out,
    int64_t numel) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(kBlockThreads);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
       idx < numel;
       idx += stride) {
    const float g = load_scalar<T>(gate + idx);
    const float u = load_scalar<T>(up + idx);
    store_scalar<T>(out + idx, fast_silu(g) * u);
  }
}

// ---------------------------------------------------------------------------
// 4. NeoX half-split RoPE kernels (FP16 / FP32, vectorized 16B & scalar)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void rope_rotate_f4(
    float4 x1, float4 x2, float4 c1, float4 s1, float4 c2, float4 s2,
    float4& o1, float4& o2) {
  // o1 = x1 * c1 - x2 * s1  (pure v_mul_f32 + v_mac_f32, 0 v_fma_f32)
  // o2 = x2 * c2 + x1 * s2  (pure v_mul_f32 + v_mac_f32, 0 v_fma_f32)
  o1.x = x1.x * c1.x;
  o1.x += (-x2.x) * s1.x;
  o1.y = x1.y * c1.y;
  o1.y += (-x2.y) * s1.y;
  o1.z = x1.z * c1.z;
  o1.z += (-x2.z) * s1.z;
  o1.w = x1.w * c1.w;
  o1.w += (-x2.w) * s1.w;

  o2.x = x2.x * c2.x;
  o2.x += x1.x * s2.x;
  o2.y = x2.y * c2.y;
  o2.y += x1.y * s2.y;
  o2.z = x2.z * c2.z;
  o2.z += x1.z * s2.z;
  o2.w = x2.w * c2.w;
  o2.w += x1.w * s2.w;
}

__global__ __launch_bounds__(kBlockThreads) void rope_f16_vec8_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ cos_ptr,
    const __half* __restrict__ sin_ptr,
    __half* __restrict__ out,
    int total_rows,
    FastU32Div seq_div,
    int head_dim,
    int cos_stride_row,
    int cos_has_full_dim) {
  const int row = static_cast<int>(blockIdx.x * blockDim.y + threadIdx.y);
  if (row >= total_rows) {
    return;
  }

  const int half = head_dim >> 1;
  const int vec_half = half >> 3;
  const uint32_t cs_row = fast_u32_mod(static_cast<uint32_t>(row), seq_div);

  const int64_t x_row_off = static_cast<int64_t>(row) * static_cast<int64_t>(head_dim);
  const int64_t cs_row_off = static_cast<int64_t>(cs_row) * static_cast<int64_t>(cos_stride_row);

  const uint4* x1_vec = reinterpret_cast<const uint4*>(x + x_row_off);
  const uint4* x2_vec = reinterpret_cast<const uint4*>(x + x_row_off + half);
  uint4* o1_vec = reinterpret_cast<uint4*>(out + x_row_off);
  uint4* o2_vec = reinterpret_cast<uint4*>(out + x_row_off + half);

  const uint4* c1_vec = reinterpret_cast<const uint4*>(cos_ptr + cs_row_off);
  const uint4* s1_vec = reinterpret_cast<const uint4*>(sin_ptr + cs_row_off);
  const uint4* c2_vec = cos_has_full_dim ? (c1_vec + vec_half) : c1_vec;
  const uint4* s2_vec = cos_has_full_dim ? (s1_vec + vec_half) : s1_vec;

  for (int v = threadIdx.x; v < vec_half; v += blockDim.x) {
    const uint4 x1_raw = x1_vec[v];
    const uint4 x2_raw = x2_vec[v];
    const uint4 c1_raw = c1_vec[v];
    const uint4 s1_raw = s1_vec[v];
    const uint4 c2_raw = cos_has_full_dim ? c2_vec[v] : c1_raw;
    const uint4 s2_raw = cos_has_full_dim ? s2_vec[v] : s1_raw;

    auto rot_h4 = [](uint2 x1_h, uint2 x2_h, uint2 c1_h, uint2 s1_h, uint2 c2_h, uint2 s2_h,
                     uint2& o1_h, uint2& o2_h) {
      float4 o1, o2;
      rope_rotate_f4(
          unpack_half4(x1_h), unpack_half4(x2_h),
          unpack_half4(c1_h), unpack_half4(s1_h),
          unpack_half4(c2_h), unpack_half4(s2_h),
          o1, o2);
      o1_h = pack_half4(o1);
      o2_h = pack_half4(o2);
    };

    uint2 o1_lo, o2_lo, o1_hi, o2_hi;
    rot_h4(
        make_uint2(x1_raw.x, x1_raw.y), make_uint2(x2_raw.x, x2_raw.y),
        make_uint2(c1_raw.x, c1_raw.y), make_uint2(s1_raw.x, s1_raw.y),
        make_uint2(c2_raw.x, c2_raw.y), make_uint2(s2_raw.x, s2_raw.y),
        o1_lo, o2_lo);
    rot_h4(
        make_uint2(x1_raw.z, x1_raw.w), make_uint2(x2_raw.z, x2_raw.w),
        make_uint2(c1_raw.z, c1_raw.w), make_uint2(s1_raw.z, s1_raw.w),
        make_uint2(c2_raw.z, c2_raw.w), make_uint2(s2_raw.z, s2_raw.w),
        o1_hi, o2_hi);
    o1_vec[v] = make_uint4(o1_lo.x, o1_lo.y, o1_hi.x, o1_hi.y);
    o2_vec[v] = make_uint4(o2_lo.x, o2_lo.y, o2_hi.x, o2_hi.y);
  }
}

__global__ __launch_bounds__(kBlockThreads) void rope_f32_vec4_kernel(
    const float* __restrict__ x,
    const float* __restrict__ cos_ptr,
    const float* __restrict__ sin_ptr,
    float* __restrict__ out,
    int total_rows,
    FastU32Div seq_div,
    int head_dim,
    int cos_stride_row,
    int cos_has_full_dim) {
  const int row = static_cast<int>(blockIdx.x * blockDim.y + threadIdx.y);
  if (row >= total_rows) {
    return;
  }

  const int half = head_dim >> 1;
  const int vec_half = half >> 2;
  const uint32_t cs_row = fast_u32_mod(static_cast<uint32_t>(row), seq_div);

  const int64_t x_row_off = static_cast<int64_t>(row) * static_cast<int64_t>(head_dim);
  const int64_t cs_row_off = static_cast<int64_t>(cs_row) * static_cast<int64_t>(cos_stride_row);

  const float4* x1_vec = reinterpret_cast<const float4*>(x + x_row_off);
  const float4* x2_vec = reinterpret_cast<const float4*>(x + x_row_off + half);
  float4* o1_vec = reinterpret_cast<float4*>(out + x_row_off);
  float4* o2_vec = reinterpret_cast<float4*>(out + x_row_off + half);

  const float4* c1_vec = reinterpret_cast<const float4*>(cos_ptr + cs_row_off);
  const float4* s1_vec = reinterpret_cast<const float4*>(sin_ptr + cs_row_off);
  const float4* c2_vec = cos_has_full_dim ? (c1_vec + vec_half) : c1_vec;
  const float4* s2_vec = cos_has_full_dim ? (s1_vec + vec_half) : s1_vec;

  for (int v = threadIdx.x; v < vec_half; v += blockDim.x) {
    const float4 x1 = x1_vec[v];
    const float4 x2 = x2_vec[v];
    const float4 c1 = c1_vec[v];
    const float4 s1 = s1_vec[v];
    const float4 c2 = cos_has_full_dim ? c2_vec[v] : c1;
    const float4 s2 = cos_has_full_dim ? s2_vec[v] : s1;

    float4 o1, o2;
    rope_rotate_f4(x1, x2, c1, s1, c2, s2, o1, o2);
    o1_vec[v] = o1;
    o2_vec[v] = o2;
  }
}

template <typename T>
__global__ __launch_bounds__(kBlockThreads) void rope_scalar_kernel(
    const T* __restrict__ x,
    const T* __restrict__ cos_ptr,
    const T* __restrict__ sin_ptr,
    T* __restrict__ out,
    int total_rows,
    FastU32Div seq_div,
    int head_dim,
    int cos_stride_row,
    int cos_has_full_dim) {
  const int row = static_cast<int>(blockIdx.x * blockDim.y + threadIdx.y);
  if (row >= total_rows) {
    return;
  }

  const int half = head_dim >> 1;
  const uint32_t cs_row = fast_u32_mod(static_cast<uint32_t>(row), seq_div);

  const int64_t x_row_off = static_cast<int64_t>(row) * static_cast<int64_t>(head_dim);
  const int64_t cs_row_off = static_cast<int64_t>(cs_row) * static_cast<int64_t>(cos_stride_row);

  const T* x1_p = x + x_row_off;
  const T* x2_p = x1_p + half;
  T* o1_p = out + x_row_off;
  T* o2_p = o1_p + half;

  const T* c1_p = cos_ptr + cs_row_off;
  const T* s1_p = sin_ptr + cs_row_off;
  const T* c2_p = cos_has_full_dim ? (c1_p + half) : c1_p;
  const T* s2_p = cos_has_full_dim ? (s1_p + half) : s1_p;

  for (int j = threadIdx.x; j < half; j += blockDim.x) {
    const float x1 = load_scalar<T>(x1_p + j);
    const float x2 = load_scalar<T>(x2_p + j);
    const float c1 = load_scalar<T>(c1_p + j);
    const float s1 = load_scalar<T>(s1_p + j);
    const float c2 = cos_has_full_dim ? load_scalar<T>(c2_p + j) : c1;
    const float s2 = cos_has_full_dim ? load_scalar<T>(s2_p + j) : s1;

    float o1 = x1 * c1;
    o1 += (-x2) * s1;
    float o2 = x2 * c2;
    o2 += x1 * s2;

    store_scalar<T>(o1_p + j, o1);
    store_scalar<T>(o2_p + j, o2);
  }
}

__host__ __forceinline__ void choose_rope_2d_block(int width, dim3& block, dim3& grid, int total_rows) {
  int bx = 256;
  if (width <= 4) {
    bx = 4;
  } else if (width <= 8) {
    bx = 8;
  } else if (width <= 16) {
    bx = 16;
  } else if (width <= 32) {
    bx = 32;
  } else if (width <= 64) {
    bx = 64;
  } else if (width <= 128) {
    bx = 128;
  }
  const int by = kBlockThreads / bx;
  block = dim3(static_cast<uint32_t>(bx), static_cast<uint32_t>(by));
  const int grid_x = (total_rows + by - 1) / by;
  grid = dim3(static_cast<uint32_t>(grid_x));
}

__host__ __forceinline__ int check_launch() {
  const hipError_t err = hipGetLastError();
  return (err == hipSuccess) ? 0 : static_cast<int>(err);
}

}  // namespace

// ---------------------------------------------------------------------------
// Exported C ABI (zero libtorch dependency)
// ---------------------------------------------------------------------------

extern "C" {

int gfx803_rms_norm_f16(
    const void* x,
    const void* weight,
    void* out,
    int rows,
    int cols,
    float eps,
    void* hip_stream) {
  if (rows == 0 || cols == 0) {
    return 0;
  }
  if (rows < 0 || cols < 0 || x == nullptr || out == nullptr) {
    return -1;
  }
  const hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  const float inv_cols = 1.0f / static_cast<float>(cols);
  const dim3 grid(static_cast<uint32_t>(rows));
  const dim3 block(kBlockThreads);

  const bool vec_ok = ((cols & 7) == 0) &&
                      is_aligned_16(x) &&
                      is_aligned_16(out) &&
                      (weight == nullptr || is_aligned_16(weight));
  if (vec_ok) {
    hipLaunchKernelGGL(
        rms_norm_f16_vec8_kernel, grid, block, 0, stream,
        reinterpret_cast<const __half*>(x),
        reinterpret_cast<const __half*>(weight),
        reinterpret_cast<__half*>(out),
        cols, inv_cols, eps);
  } else {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(rms_norm_scalar_kernel<__half>), grid, block, 0, stream,
        reinterpret_cast<const __half*>(x),
        reinterpret_cast<const __half*>(weight),
        reinterpret_cast<__half*>(out),
        cols, inv_cols, eps);
  }
  return check_launch();
}

int gfx803_rms_norm_f32(
    const void* x,
    const void* weight,
    void* out,
    int rows,
    int cols,
    float eps,
    void* hip_stream) {
  if (rows == 0 || cols == 0) {
    return 0;
  }
  if (rows < 0 || cols < 0 || x == nullptr || out == nullptr) {
    return -1;
  }
  const hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  const float inv_cols = 1.0f / static_cast<float>(cols);
  const dim3 grid(static_cast<uint32_t>(rows));
  const dim3 block(kBlockThreads);

  const bool vec_ok = ((cols & 3) == 0) &&
                      is_aligned_16(x) &&
                      is_aligned_16(out) &&
                      (weight == nullptr || is_aligned_16(weight));
  if (vec_ok) {
    hipLaunchKernelGGL(
        rms_norm_f32_vec4_kernel, grid, block, 0, stream,
        reinterpret_cast<const float*>(x),
        reinterpret_cast<const float*>(weight),
        reinterpret_cast<float*>(out),
        cols, inv_cols, eps);
  } else {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(rms_norm_scalar_kernel<float>), grid, block, 0, stream,
        reinterpret_cast<const float*>(x),
        reinterpret_cast<const float*>(weight),
        reinterpret_cast<float*>(out),
        cols, inv_cols, eps);
  }
  return check_launch();
}

int gfx803_layer_norm_f16(
    const void* x,
    const void* weight,
    const void* bias,
    void* out,
    int rows,
    int cols,
    float eps,
    void* hip_stream) {
  if (rows == 0 || cols == 0) {
    return 0;
  }
  if (rows < 0 || cols < 0 || x == nullptr || out == nullptr) {
    return -1;
  }
  const hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  const float inv_cols = 1.0f / static_cast<float>(cols);
  const dim3 grid(static_cast<uint32_t>(rows));
  const dim3 block(kBlockThreads);

  const bool vec_ok = ((cols & 7) == 0) &&
                      is_aligned_16(x) &&
                      is_aligned_16(out) &&
                      (weight == nullptr || is_aligned_16(weight)) &&
                      (bias == nullptr || is_aligned_16(bias));
  if (vec_ok) {
    hipLaunchKernelGGL(
        layer_norm_f16_vec8_kernel, grid, block, 0, stream,
        reinterpret_cast<const __half*>(x),
        reinterpret_cast<const __half*>(weight),
        reinterpret_cast<const __half*>(bias),
        reinterpret_cast<__half*>(out),
        cols, inv_cols, eps);
  } else {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(layer_norm_scalar_kernel<__half>), grid, block, 0, stream,
        reinterpret_cast<const __half*>(x),
        reinterpret_cast<const __half*>(weight),
        reinterpret_cast<const __half*>(bias),
        reinterpret_cast<__half*>(out),
        cols, inv_cols, eps);
  }
  return check_launch();
}

int gfx803_layer_norm_f32(
    const void* x,
    const void* weight,
    const void* bias,
    void* out,
    int rows,
    int cols,
    float eps,
    void* hip_stream) {
  if (rows == 0 || cols == 0) {
    return 0;
  }
  if (rows < 0 || cols < 0 || x == nullptr || out == nullptr) {
    return -1;
  }
  const hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  const float inv_cols = 1.0f / static_cast<float>(cols);
  const dim3 grid(static_cast<uint32_t>(rows));
  const dim3 block(kBlockThreads);

  const bool vec_ok = ((cols & 3) == 0) &&
                      is_aligned_16(x) &&
                      is_aligned_16(out) &&
                      (weight == nullptr || is_aligned_16(weight)) &&
                      (bias == nullptr || is_aligned_16(bias));
  if (vec_ok) {
    hipLaunchKernelGGL(
        layer_norm_f32_vec4_kernel, grid, block, 0, stream,
        reinterpret_cast<const float*>(x),
        reinterpret_cast<const float*>(weight),
        reinterpret_cast<const float*>(bias),
        reinterpret_cast<float*>(out),
        cols, inv_cols, eps);
  } else {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(layer_norm_scalar_kernel<float>), grid, block, 0, stream,
        reinterpret_cast<const float*>(x),
        reinterpret_cast<const float*>(weight),
        reinterpret_cast<const float*>(bias),
        reinterpret_cast<float*>(out),
        cols, inv_cols, eps);
  }
  return check_launch();
}

int gfx803_swiglu_f16(
    const void* gate,
    const void* up,
    void* out,
    int64_t numel,
    void* hip_stream) {
  if (numel == 0) {
    return 0;
  }
  if (numel < 0 || gate == nullptr || up == nullptr || out == nullptr) {
    return -1;
  }
  const hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  const dim3 block(kBlockThreads);

  const bool vec_ok = is_aligned_16(gate) && is_aligned_16(up) && is_aligned_16(out);
  if (vec_ok) {
    const int64_t vec_n = numel >> 3;
    int64_t blocks = (vec_n + kBlockThreads - 1) / kBlockThreads;
    if (blocks < 1) {
      blocks = 1;
    } else if (blocks > 65535) {
      blocks = 65535;
    }
    hipLaunchKernelGGL(
        swiglu_f16_vec8_kernel, dim3(static_cast<uint32_t>(blocks)), block, 0, stream,
        reinterpret_cast<const __half*>(gate),
        reinterpret_cast<const __half*>(up),
        reinterpret_cast<__half*>(out),
        numel);
  } else {
    int64_t blocks = (numel + kBlockThreads - 1) / kBlockThreads;
    if (blocks > 65535) {
      blocks = 65535;
    }
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(swiglu_scalar_kernel<__half>),
        dim3(static_cast<uint32_t>(blocks)), block, 0, stream,
        reinterpret_cast<const __half*>(gate),
        reinterpret_cast<const __half*>(up),
        reinterpret_cast<__half*>(out),
        numel);
  }
  return check_launch();
}

int gfx803_swiglu_f32(
    const void* gate,
    const void* up,
    void* out,
    int64_t numel,
    void* hip_stream) {
  if (numel == 0) {
    return 0;
  }
  if (numel < 0 || gate == nullptr || up == nullptr || out == nullptr) {
    return -1;
  }
  const hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  const dim3 block(kBlockThreads);

  const bool vec_ok = is_aligned_16(gate) && is_aligned_16(up) && is_aligned_16(out);
  if (vec_ok) {
    const int64_t vec_n = numel >> 2;
    int64_t blocks = (vec_n + kBlockThreads - 1) / kBlockThreads;
    if (blocks < 1) {
      blocks = 1;
    } else if (blocks > 65535) {
      blocks = 65535;
    }
    hipLaunchKernelGGL(
        swiglu_f32_vec4_kernel, dim3(static_cast<uint32_t>(blocks)), block, 0, stream,
        reinterpret_cast<const float*>(gate),
        reinterpret_cast<const float*>(up),
        reinterpret_cast<float*>(out),
        numel);
  } else {
    int64_t blocks = (numel + kBlockThreads - 1) / kBlockThreads;
    if (blocks > 65535) {
      blocks = 65535;
    }
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(swiglu_scalar_kernel<float>),
        dim3(static_cast<uint32_t>(blocks)), block, 0, stream,
        reinterpret_cast<const float*>(gate),
        reinterpret_cast<const float*>(up),
        reinterpret_cast<float*>(out),
        numel);
  }
  return check_launch();
}

int gfx803_rope_f16(
    const void* x,
    const void* cos_ptr,
    const void* sin_ptr,
    void* out,
    int total_rows,
    int seq_len,
    int head_dim,
    int cos_stride_row,
    int cos_has_full_dim,
    void* hip_stream) {
  if (total_rows == 0 || head_dim == 0) {
    return 0;
  }
  if (total_rows < 0 || seq_len <= 0 || head_dim < 0 || (head_dim & 1) != 0 ||
      cos_stride_row < 0 || x == nullptr || cos_ptr == nullptr ||
      sin_ptr == nullptr || out == nullptr) {
    return -1;
  }
  const hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  const FastU32Div seq_div = make_fast_u32_div(static_cast<uint32_t>(seq_len));
  const int half = head_dim >> 1;

  const bool vec_ok = ((half & 7) == 0) &&
                      ((cos_stride_row & 7) == 0) &&
                      is_aligned_16(x) &&
                      is_aligned_16(cos_ptr) &&
                      is_aligned_16(sin_ptr) &&
                      is_aligned_16(out);
  dim3 block, grid;
  if (vec_ok) {
    choose_rope_2d_block(half >> 3, block, grid, total_rows);
    hipLaunchKernelGGL(
        rope_f16_vec8_kernel, grid, block, 0, stream,
        reinterpret_cast<const __half*>(x),
        reinterpret_cast<const __half*>(cos_ptr),
        reinterpret_cast<const __half*>(sin_ptr),
        reinterpret_cast<__half*>(out),
        total_rows, seq_div, head_dim, cos_stride_row, cos_has_full_dim);
  } else {
    choose_rope_2d_block(half, block, grid, total_rows);
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(rope_scalar_kernel<__half>), grid, block, 0, stream,
        reinterpret_cast<const __half*>(x),
        reinterpret_cast<const __half*>(cos_ptr),
        reinterpret_cast<const __half*>(sin_ptr),
        reinterpret_cast<__half*>(out),
        total_rows, seq_div, head_dim, cos_stride_row, cos_has_full_dim);
  }
  return check_launch();
}

int gfx803_rope_f32(
    const void* x,
    const void* cos_ptr,
    const void* sin_ptr,
    void* out,
    int total_rows,
    int seq_len,
    int head_dim,
    int cos_stride_row,
    int cos_has_full_dim,
    void* hip_stream) {
  if (total_rows == 0 || head_dim == 0) {
    return 0;
  }
  if (total_rows < 0 || seq_len <= 0 || head_dim < 0 || (head_dim & 1) != 0 ||
      cos_stride_row < 0 || x == nullptr || cos_ptr == nullptr ||
      sin_ptr == nullptr || out == nullptr) {
    return -1;
  }
  const hipStream_t stream = reinterpret_cast<hipStream_t>(hip_stream);
  const FastU32Div seq_div = make_fast_u32_div(static_cast<uint32_t>(seq_len));
  const int half = head_dim >> 1;

  const bool vec_ok = ((half & 3) == 0) &&
                      ((cos_stride_row & 3) == 0) &&
                      is_aligned_16(x) &&
                      is_aligned_16(cos_ptr) &&
                      is_aligned_16(sin_ptr) &&
                      is_aligned_16(out);
  dim3 block, grid;
  if (vec_ok) {
    choose_rope_2d_block(half >> 2, block, grid, total_rows);
    hipLaunchKernelGGL(
        rope_f32_vec4_kernel, grid, block, 0, stream,
        reinterpret_cast<const float*>(x),
        reinterpret_cast<const float*>(cos_ptr),
        reinterpret_cast<const float*>(sin_ptr),
        reinterpret_cast<float*>(out),
        total_rows, seq_div, head_dim, cos_stride_row, cos_has_full_dim);
  } else {
    choose_rope_2d_block(half, block, grid, total_rows);
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(rope_scalar_kernel<float>), grid, block, 0, stream,
        reinterpret_cast<const float*>(x),
        reinterpret_cast<const float*>(cos_ptr),
        reinterpret_cast<const float*>(sin_ptr),
        reinterpret_cast<float*>(out),
        total_rows, seq_div, head_dim, cos_stride_row, cos_has_full_dim);
  }
  return check_launch();
}

}  // extern "C"
