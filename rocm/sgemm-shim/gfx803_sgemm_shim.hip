// Clean-room, standalone, register-tiled FP32 SGEMM LD_PRELOAD shim for AMD Polaris (gfx803).
//
// Why this exists:
//   ROCm 10.x rocBLAS/Tensile dropped gfx803 FP32 SGEMM assembly kernels, causing Tensile lookup
//   failures or broken fallbacks on Polaris. This standalone MIT-licensed HIP library intercepts
//   FP32 rocblas_sgemm, rocblas_gemm_ex, and rocblas_gemm_strided_batched_ex calls via LD_PRELOAD
//   and dispatches a 64x64 shared-memory + 4x4 register-tiled HIP kernel compiled directly for
//   gfx803 (4 wave64s / 256 threads per block), while forwarding all non-FP32 calls (FP16, INT8,
//   BF16, FP64) untouched to the real librocblas.so via dlsym(RTLD_NEXT, ...).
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

constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 16;
constexpr int TM = 4;
constexpr int TN = 4;
// 16 x 16 = 256 threads (4 wave64s on Polaris gfx803)
static_assert(BM / TM == 16 && BN / TN == 16, "256-thread tile invariant");

// Column-major SGEMM matching BLAS/rocBLAS layout:
//   D = alpha * op(A) * op(B) + beta * C
//   op(A): m x k, op(B): k x n, C/D: m x n
//   A(row, col) = transA ? A[col + row * lda] : A[row + col * lda]
//   B(row, col) = transB ? B[col + row * ldb] : B[row + col * ldb]
template <bool TransA, bool TransB>
__global__ __launch_bounds__(256) void gfx803_sgemm_tiled64_kernel(
    int m, int n, int k,
    float alpha,
    const float* __restrict__ A, int lda, int64_t stride_a,
    const float* __restrict__ B, int ldb, int64_t stride_b,
    float beta,
    const float* __restrict__ C, int ldc, int64_t stride_c,
    float* __restrict__ D, int ldd, int64_t stride_d) {
  const int batch = blockIdx.z;
  const float* Ab = A + static_cast<int64_t>(batch) * stride_a;
  const float* Bb = B + static_cast<int64_t>(batch) * stride_b;
  const float* Cb = C ? (C + static_cast<int64_t>(batch) * stride_c) : nullptr;
  float* Db = D + static_cast<int64_t>(batch) * stride_d;

  // +1 padding avoids LDS 32-bank conflicts on Polaris
  __shared__ float As[BK][BM + 1];
  __shared__ float Bs[BK][BN + 1];

  const int tx = threadIdx.x;  // 0..15 (M tile index)
  const int ty = threadIdx.y;  // 0..15 (N tile index)
  const int tid = ty * 16 + tx;  // 0..255

  const int block_m = blockIdx.x * BM;
  const int block_n = blockIdx.y * BN;

  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i) {
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      acc[i][j] = 0.0f;
    }
  }

  // Each of 256 threads loads 4 elements of As (64*16 = 1024) and 4 elements of Bs (16*64 = 1024)
  const int a_row_base = (tid & 63);      // 0..63
  const int a_col_base = (tid >> 6) * 4;  // 0, 4, 8, 12
  const int b_col_base = (tid & 63);      // 0..63
  const int b_row_base = (tid >> 6) * 4;  // 0, 4, 8, 12

  for (int kb = 0; kb < k; kb += BK) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int gm = block_m + a_row_base;
      const int gk = kb + a_col_base + s;
      float va = 0.0f;
      if (gm < m && gk < k) {
        va = TransA ? Ab[static_cast<int64_t>(gk) + static_cast<int64_t>(gm) * lda]
                    : Ab[static_cast<int64_t>(gm) + static_cast<int64_t>(gk) * lda];
      }
      As[a_col_base + s][a_row_base] = va;

      const int gn = block_n + b_col_base;
      const int gkb = kb + b_row_base + s;
      float vb = 0.0f;
      if (gkb < k && gn < n) {
        vb = TransB ? Bb[static_cast<int64_t>(gn) + static_cast<int64_t>(gkb) * ldb]
                    : Bb[static_cast<int64_t>(gkb) + static_cast<int64_t>(gn) * ldb];
      }
      Bs[b_row_base + s][b_col_base] = vb;
    }

    __syncthreads();

#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      float ra[TM];
      float rb[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) {
        ra[i] = As[kk][tx + i * 16];
      }
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        rb[j] = Bs[kk][ty + j * 16];
      }
#pragma unroll
      for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
          acc[i][j] = fmaf(ra[i], rb[j], acc[i][j]);
        }
      }
    }

    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int gm = block_m + tx + i * 16;
    if (gm >= m) continue;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int gn = block_n + ty + j * 16;
      if (gn >= n) continue;
      float out = alpha * acc[i][j];
      if (beta != 0.0f && Cb != nullptr) {
        out = fmaf(beta, Cb[static_cast<int64_t>(gm) + static_cast<int64_t>(gn) * ldc], out);
      }
      Db[static_cast<int64_t>(gm) + static_cast<int64_t>(gn) * ldd] = out;
    }
  }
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

  const dim3 block(16, 16, 1);
  const dim3 grid((m + BM - 1) / BM, (n + BN - 1) / BN, batch_count);
  const bool ta = (trans_a != rocblas_operation_none);
  const bool tb = (trans_b != rocblas_operation_none);

  if (!ta && !tb) {
    hipLaunchKernelGGL((gfx803_sgemm_tiled64_kernel<false, false>), grid, block, 0, stream,
                       m, n, k, alpha, A, lda, stride_a, B, ldb, stride_b, beta, C, ldc, stride_c, D, ldd, stride_d);
  } else if (ta && !tb) {
    hipLaunchKernelGGL((gfx803_sgemm_tiled64_kernel<true, false>), grid, block, 0, stream,
                       m, n, k, alpha, A, lda, stride_a, B, ldb, stride_b, beta, C, ldc, stride_c, D, ldd, stride_d);
  } else if (!ta && tb) {
    hipLaunchKernelGGL((gfx803_sgemm_tiled64_kernel<false, true>), grid, block, 0, stream,
                       m, n, k, alpha, A, lda, stride_a, B, ldb, stride_b, beta, C, ldc, stride_c, D, ldd, stride_d);
  } else {
    hipLaunchKernelGGL((gfx803_sgemm_tiled64_kernel<true, true>), grid, block, 0, stream,
                       m, n, k, alpha, A, lda, stride_a, B, ldb, stride_b, beta, C, ldc, stride_c, D, ldd, stride_d);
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
