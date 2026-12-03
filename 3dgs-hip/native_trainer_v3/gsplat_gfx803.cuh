#pragma once
// Native ROCm HIP 3D Gaussian Splatting Kernels v2 for AMD Polaris (gfx803, Wavefront-64)
// Zero PyTorch / Zero CUDA dependency.
// v2 SOTA Upgrades over v1:
//   1. True ECCV 2024 AbsGS: per-pixel |dL/du|, |dL/dv| accumulation with exact NDC (0.5*W, 0.5*H)
//      normalization -> eliminates gradient cancellation on high-frequency edges/text/keycaps.
//   2. Per-Camera Lightweight Affine Exposure/WB Compensation (PPISP-lite):
//      Zero-extra-VRAM fused affine (gain_c * R + bias_c) in L1+SSIM forward/backward +
//      100% async GPU block-reduce & L2-regularized Adam update (lambda=0.05).
//   3. Visibility-Masked SelectiveAdam (per-splat vis_step & op_step) + Fused SH-Rest Bwd+Adam
//      (eliminates 95 MiB g_rest buffer + 200 MB/step BW, eliminates invisible-splat drift).
//   4. Dynamic max_radius tile-bbox cap for VRAM-safe native 1061x1891 rasterization (<800 MiB).

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <tinyglm.hpp>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <algorithm>

#define GS_BLOCK_X 16
#define GS_BLOCK_Y 16
#define GS_BLOCK_SIZE (GS_BLOCK_X * GS_BLOCK_Y) // 256 threads = 4 wavefronts of 64 on gfx803
#define GS_WAVE_SIZE 64
#define GS_N_THREADS 256

#define HIP_CHECK(expr) do {                                                        \
    hipError_t _err = (expr);                                                       \
    if (_err != hipSuccess) {                                                       \
        fprintf(stderr, "[HIP ERROR] %s:%d: %s (%d)\n",                             \
                __FILE__, __LINE__, hipGetErrorString(_err), (int)_err);            \
        exit(EXIT_FAILURE);                                                         \
    }                                                                               \
} while (0)

// ============================================================================
// Wavefront-64 Reduction Primitives for AMD GCN4 Polaris (gfx803)
// ============================================================================
__device__ __forceinline__ float wave_reduce_sum(float val) {
    val += __shfl_down(val, 32, GS_WAVE_SIZE);
    val += __shfl_down(val, 16, GS_WAVE_SIZE);
    val += __shfl_down(val, 8,  GS_WAVE_SIZE);
    val += __shfl_down(val, 4,  GS_WAVE_SIZE);
    val += __shfl_down(val, 2,  GS_WAVE_SIZE);
    val += __shfl_down(val, 1,  GS_WAVE_SIZE);
    return val;
}

__device__ __forceinline__ int wave_reduce_max(int val) {
    val = max(val, __shfl_xor(val, 32, GS_WAVE_SIZE));
    val = max(val, __shfl_xor(val, 16, GS_WAVE_SIZE));
    val = max(val, __shfl_xor(val, 8,  GS_WAVE_SIZE));
    val = max(val, __shfl_xor(val, 4,  GS_WAVE_SIZE));
    val = max(val, __shfl_xor(val, 2,  GS_WAVE_SIZE));
    val = max(val, __shfl_xor(val, 1,  GS_WAVE_SIZE));
    return val;
}

__device__ __forceinline__ void wave_reduce_sum3(float3& v) {
    v.x = wave_reduce_sum(v.x);
    v.y = wave_reduce_sum(v.y);
    v.z = wave_reduce_sum(v.z);
}

__device__ __forceinline__ void wave_reduce_sum2(float2& v) {
    v.x = wave_reduce_sum(v.x);
    v.y = wave_reduce_sum(v.y);
}

__device__ __forceinline__ float sigmoid_dev(float x) {
    return 1.0f / (1.0f + expf(-fminf(fmaxf(x, -20.f), 20.f)));
}

// ============================================================================
// Geometry & Covariance Math Helpers (Quaternion stored as (w, x, y, z) in .x,.y,.z,.w)
// ============================================================================
__device__ __forceinline__ glm::mat3 quat_to_rotmat(const float4 q) {
    float norm2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w + 1e-12f;
    float s = rsqrtf(norm2);
    float w = q.x * s, x = q.y * s, y = q.z * s, z = q.w * s;
    return glm::mat3(
        1.f - 2.f * (y * y + z * z), 2.f * (x * y + w * z),       2.f * (x * z - w * y),
        2.f * (x * y - w * z),       1.f - 2.f * (x * x + z * z), 2.f * (y * z + w * x),
        2.f * (x * z + w * y),       2.f * (y * z - w * x),       1.f - 2.f * (x * x + y * y)
    );
}

__device__ __forceinline__ float4 quat_to_rotmat_vjp_full(const float4 q, const glm::mat3& v_R) {
    float norm2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w + 1e-12f;
    float s = rsqrtf(norm2);
    float w = q.x * s, x = q.y * s, y = q.z * s, z = q.w * s;

    float4 v_qhat;
    v_qhat.x = 2.f * (x * (v_R[1][2] - v_R[2][1]) + y * (v_R[2][0] - v_R[0][2]) + z * (v_R[0][1] - v_R[1][0]));
    v_qhat.y = 2.f * (-2.f * x * (v_R[1][1] + v_R[2][2]) + y * (v_R[0][1] + v_R[1][0]) +
                       z * (v_R[0][2] + v_R[2][0]) + w * (v_R[1][2] - v_R[2][1]));
    v_qhat.z = 2.f * (x * (v_R[0][1] + v_R[1][0]) - 2.f * y * (v_R[0][0] + v_R[2][2]) +
                      z * (v_R[1][2] + v_R[2][1]) + w * (v_R[2][0] - v_R[0][2]));
    v_qhat.w = 2.f * (x * (v_R[0][2] + v_R[2][0]) + y * (v_R[1][2] + v_R[2][1]) -
                      2.f * z * (v_R[0][0] + v_R[1][1]) + w * (v_R[0][1] - v_R[1][0]));

    float dot = w * v_qhat.x + x * v_qhat.y + y * v_qhat.z + z * v_qhat.w;
    return make_float4(
        s * (v_qhat.x - dot * w),
        s * (v_qhat.y - dot * x),
        s * (v_qhat.z - dot * y),
        s * (v_qhat.w - dot * z)
    );
}

__device__ __forceinline__ void scale_rot_to_cov3d(
    const float3 scale, const float4 quat, float* cov3d
) {
    glm::mat3 R = quat_to_rotmat(quat);
    glm::mat3 S(1.f);
    S[0][0] = scale.x; S[1][1] = scale.y; S[2][2] = scale.z;
    glm::mat3 M = R * S;
    glm::mat3 tmp = M * glm::transpose(M);
    cov3d[0] = tmp[0][0]; cov3d[1] = tmp[0][1]; cov3d[2] = tmp[0][2];
    cov3d[3] = tmp[1][1]; cov3d[4] = tmp[1][2]; cov3d[5] = tmp[2][2];
}

__device__ __forceinline__ void scale_rot_to_cov3d_vjp(
    const float3 scale, const float4 quat, const float* v_cov3d,
    float3& v_scale, float4& v_quat
) {
    glm::mat3 v_V(
        v_cov3d[0],        0.5f * v_cov3d[1], 0.5f * v_cov3d[2],
        0.5f * v_cov3d[1], v_cov3d[3],        0.5f * v_cov3d[4],
        0.5f * v_cov3d[2], 0.5f * v_cov3d[4], v_cov3d[5]
    );
    glm::mat3 R = quat_to_rotmat(quat);
    glm::mat3 S(1.f);
    S[0][0] = scale.x; S[1][1] = scale.y; S[2][2] = scale.z;
    glm::mat3 M = R * S;
    glm::mat3 v_M = 2.f * v_V * M;

    v_scale.x = (float)glm::dot(R[0], v_M[0]);
    v_scale.y = (float)glm::dot(R[1], v_M[1]);
    v_scale.z = (float)glm::dot(R[2], v_M[2]);

    glm::mat3 v_R = v_M * S;
    v_quat = quat_to_rotmat_vjp_full(quat, v_R);
}

__device__ __forceinline__ void get_tile_bbox(
    const float2 pix_center, const float pix_radius,
    const int tiles_x, const int tiles_y,
    uint2& tile_min, uint2& tile_max
) {
    int x0 = (int)floorf((pix_center.x - pix_radius) / (float)GS_BLOCK_X);
    int x1 = (int)floorf((pix_center.x + pix_radius) / (float)GS_BLOCK_X) + 1;
    int y0 = (int)floorf((pix_center.y - pix_radius) / (float)GS_BLOCK_Y);
    int y1 = (int)floorf((pix_center.y + pix_radius) / (float)GS_BLOCK_Y) + 1;
    tile_min.x = (uint32_t)min(max(0, x0), tiles_x);
    tile_max.x = (uint32_t)min(max(0, x1), tiles_x);
    tile_min.y = (uint32_t)min(max(0, y0), tiles_y);
    tile_max.y = (uint32_t)min(max(0, y1), tiles_y);
}

// ============================================================================
// Camera Struct (OpenCV/COLMAP convention: +X right, +Y down, +Z forward)
// ============================================================================
struct CamParams {
    float w2c[12];
    float campos[3];
    float fx, fy, cx, cy;
    int W, H;
    int tiles_x, tiles_y;
    float clip_near;
    int max_radius; // Dynamic safety cap for full-res tile-pair memory budget
};

// ============================================================================
// Kernel 1: Project 3D Gaussians -> 2D Ellipses + Conics + Tile Counts
// ============================================================================
__global__ __launch_bounds__(GS_N_THREADS) void project_gaussians_fwd_kernel(
    const int N,
    const float3* __restrict__ means3d,
    const float3* __restrict__ log_scales,
    const float4* __restrict__ quats,
    const float*  __restrict__ op_logits,
    const CamParams cam,
    float*   __restrict__ covs3d,
    float2*  __restrict__ xys,
    float*   __restrict__ depths,
    int*     __restrict__ radii,
    float3*  __restrict__ conics,
    float*   __restrict__ opacities_act,
    int32_t* __restrict__ num_tiles_hit
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    radii[idx] = 0;
    num_tiles_hit[idx] = 0;

    float op = sigmoid_dev(op_logits[idx]);
    opacities_act[idx] = op;

    float3 p = means3d[idx];
    float vx = cam.w2c[0] * p.x + cam.w2c[1] * p.y + cam.w2c[2]  * p.z + cam.w2c[3];
    float vy = cam.w2c[4] * p.x + cam.w2c[5] * p.y + cam.w2c[6]  * p.z + cam.w2c[7];
    float vz = cam.w2c[8] * p.x + cam.w2c[9] * p.y + cam.w2c[10] * p.z + cam.w2c[11];

    if (vz <= cam.clip_near || op < (1.0f / 255.0f)) return;

    float3 ls = log_scales[idx];
    float3 sc = make_float3(
        expf(fminf(fmaxf(ls.x, -12.f), 3.f)),
        expf(fminf(fmaxf(ls.y, -12.f), 3.f)),
        expf(fminf(fmaxf(ls.z, -12.f), 3.f))
    );
    float* cur_cov3d = &covs3d[6 * idx];
    scale_rot_to_cov3d(sc, quats[idx], cur_cov3d);

    float tan_fovx = 0.5f * (float)cam.W / cam.fx;
    float tan_fovy = 0.5f * (float)cam.H / cam.fy;
    float lim_x = 1.3f * tan_fovx;
    float lim_y = 1.3f * tan_fovy;
    float rz = 1.0f / vz;
    float rz2 = rz * rz;
    float tx = vz * fminf(lim_x, fmaxf(-lim_x, vx * rz));
    float ty = vz * fminf(lim_y, fmaxf(-lim_y, vy * rz));

    glm::mat3 W(
        cam.w2c[0], cam.w2c[4], cam.w2c[8],
        cam.w2c[1], cam.w2c[5], cam.w2c[9],
        cam.w2c[2], cam.w2c[6], cam.w2c[10]
    );
    glm::mat3 J(
        cam.fx * rz, 0.f, 0.f,
        0.f, cam.fy * rz, 0.f,
        -cam.fx * tx * rz2, -cam.fy * ty * rz2, 0.f
    );
    glm::mat3 T = J * W;
    glm::mat3 V(
        cur_cov3d[0], cur_cov3d[1], cur_cov3d[2],
        cur_cov3d[1], cur_cov3d[3], cur_cov3d[4],
        cur_cov3d[2], cur_cov3d[4], cur_cov3d[5]
    );
    glm::mat3 cov = T * V * glm::transpose(T);
    float c00 = float(cov[0][0]) + 0.3f;
    float c01 = float(cov[0][1]);
    float c11 = float(cov[1][1]) + 0.3f;

    float det = c00 * c11 - c01 * c01;
    if (det <= 1e-6f) return;
    float inv_det = 1.0f / det;

    float3 conic = make_float3(c11 * inv_det, -c01 * inv_det, c00 * inv_det);
    float mid = 0.5f * (c00 + c11);
    float disc = sqrtf(fmaxf(0.1f, mid * mid - det));
    float radius = ceilf(3.0f * sqrtf(mid + disc));
    if (radius <= 0.f || radius > 512.f) return;

    // VRAM-safe radius cap for native 1061x1891 (prevents giant floater tile-pair explosions)
    if (cam.max_radius > 0 && radius > (float)cam.max_radius) {
        radius = (float)cam.max_radius;
    }

    float2 center = make_float2(cam.fx * vx * rz + cam.cx - 0.5f,
                                cam.fy * vy * rz + cam.cy - 0.5f);
    uint2 tmin, tmax;
    get_tile_bbox(center, radius, cam.tiles_x, cam.tiles_y, tmin, tmax);
    int32_t tile_area = (int32_t)((tmax.x - tmin.x) * (tmax.y - tmin.y));
    if (tile_area <= 0) return;

    conics[idx] = conic;
    xys[idx] = center;
    depths[idx] = vz;
    radii[idx] = (int)radius;
    num_tiles_hit[idx] = tile_area;
}

// ============================================================================
// Kernel 2: Spherical Harmonics Forward, Backward & Fused SH-Rest SelectiveAdam
// ============================================================================
__device__ __constant__ float SH_C0 = 0.28209479177387814f;
__device__ __constant__ float SH_C1 = 0.4886025119029199f;
__device__ __constant__ float SH_C2[5] = {
    1.0925484305920792f, -1.0925484305920792f, 0.31539156525252005f,
    -1.0925484305920792f, 0.5462742152960396f
};
__device__ __constant__ float SH_C3[7] = {
    -0.5900435899266435f, 2.890611442640554f, -0.4570457994644658f,
    0.3731763325901154f, -0.4570457994644658f, 1.445305721320277f,
    -0.5900435899266435f
};

__global__ __launch_bounds__(GS_N_THREADS) void compute_sh_fwd_kernel(
    const int N,
    const int deg_active,
    const float3* __restrict__ means3d,
    const int*    __restrict__ radii,
    const float*  __restrict__ sh_dc,
    const float*  __restrict__ sh_rest,
    const CamParams cam,
    float3*  __restrict__ colors_out,
    uint8_t* __restrict__ clamped_mask
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N || radii[idx] <= 0) return;

    const float* dc = &sh_dc[idx * 3];
    float col[3] = { SH_C0 * dc[0], SH_C0 * dc[1], SH_C0 * dc[2] };

    if (deg_active >= 1) {
        float3 p = means3d[idx];
        float dx = p.x - cam.campos[0];
        float dy = p.y - cam.campos[1];
        float dz = p.z - cam.campos[2];
        float inv_n = rsqrtf(dx * dx + dy * dy + dz * dz + 1e-12f);
        float x = dx * inv_n, y = dy * inv_n, z = dz * inv_n;
        const float* r = &sh_rest[idx * 45];

        float b1 = -SH_C1 * y, b2 = SH_C1 * z, b3 = -SH_C1 * x;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            col[c] += b1 * r[0 * 3 + c] + b2 * r[1 * 3 + c] + b3 * r[2 * 3 + c];
        }
        if (deg_active >= 2) {
            float xx = x * x, yy = y * y, zz = z * z, xy = x * y, yz = y * z, xz = x * z;
            float b4 = SH_C2[0] * xy;
            float b5 = SH_C2[1] * yz;
            float b6 = SH_C2[2] * (2.f * zz - xx - yy);
            float b7 = SH_C2[3] * xz;
            float b8 = SH_C2[4] * (xx - yy);
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                col[c] += b4 * r[3 * 3 + c] + b5 * r[4 * 3 + c] + b6 * r[5 * 3 + c]
                        + b7 * r[6 * 3 + c] + b8 * r[7 * 3 + c];
            }
            if (deg_active >= 3) {
                float b9  = SH_C3[0] * y * (3.f * xx - yy);
                float b10 = SH_C3[1] * xy * z;
                float b11 = SH_C3[2] * y * (4.f * zz - xx - yy);
                float b12 = SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy);
                float b13 = SH_C3[4] * x * (4.f * zz - xx - yy);
                float b14 = SH_C3[5] * z * (xx - yy);
                float b15 = SH_C3[6] * x * (xx - 3.f * yy);
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    col[c] += b9 * r[8 * 3 + c] + b10 * r[9 * 3 + c] + b11 * r[10 * 3 + c]
                            + b12 * r[11 * 3 + c] + b13 * r[12 * 3 + c] + b14 * r[13 * 3 + c]
                            + b15 * r[14 * 3 + c];
                }
            }
        }
    }

    float3 out_c;
    float c0 = col[0] + 0.5f; clamped_mask[idx * 3 + 0] = (c0 <= 0.f) ? 1 : 0; out_c.x = fmaxf(0.f, c0);
    float c1 = col[1] + 0.5f; clamped_mask[idx * 3 + 1] = (c1 <= 0.f) ? 1 : 0; out_c.y = fmaxf(0.f, c1);
    float c2 = col[2] + 0.5f; clamped_mask[idx * 3 + 2] = (c2 <= 0.f) ? 1 : 0; out_c.z = fmaxf(0.f, c2);
    colors_out[idx] = out_c;
}

// Explicit SH backward (used by selftest for finite-diff verification)
__global__ __launch_bounds__(GS_N_THREADS) void compute_sh_bwd_kernel(
    const int N,
    const int deg_active,
    const float3*  __restrict__ means3d,
    const int*     __restrict__ radii,
    const float3*  __restrict__ v_colors,
    const uint8_t* __restrict__ clamped_mask,
    const CamParams cam,
    float* __restrict__ v_sh_dc,
    float* __restrict__ v_sh_rest
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N || radii[idx] <= 0) return;

    float vc[3] = {
        clamped_mask[idx * 3 + 0] ? 0.f : v_colors[idx].x,
        clamped_mask[idx * 3 + 1] ? 0.f : v_colors[idx].y,
        clamped_mask[idx * 3 + 2] ? 0.f : v_colors[idx].z
    };

    float* gdc = &v_sh_dc[idx * 3];
    gdc[0] = SH_C0 * vc[0];
    gdc[1] = SH_C0 * vc[1];
    gdc[2] = SH_C0 * vc[2];

    if (deg_active < 1 || v_sh_rest == nullptr) return;

    float3 p = means3d[idx];
    float dx = p.x - cam.campos[0];
    float dy = p.y - cam.campos[1];
    float dz = p.z - cam.campos[2];
    float inv_n = rsqrtf(dx * dx + dy * dy + dz * dz + 1e-12f);
    float x = dx * inv_n, y = dy * inv_n, z = dz * inv_n;

    float* gr = &v_sh_rest[idx * 45];
    float b1 = -SH_C1 * y, b2 = SH_C1 * z, b3 = -SH_C1 * x;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        gr[0 * 3 + c] = b1 * vc[c];
        gr[1 * 3 + c] = b2 * vc[c];
        gr[2 * 3 + c] = b3 * vc[c];
    }
    if (deg_active < 2) return;

    float xx = x * x, yy = y * y, zz = z * z, xy = x * y, yz = y * z, xz = x * z;
    float b4 = SH_C2[0] * xy;
    float b5 = SH_C2[1] * yz;
    float b6 = SH_C2[2] * (2.f * zz - xx - yy);
    float b7 = SH_C2[3] * xz;
    float b8 = SH_C2[4] * (xx - yy);
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        gr[3 * 3 + c] = b4 * vc[c];
        gr[4 * 3 + c] = b5 * vc[c];
        gr[5 * 3 + c] = b6 * vc[c];
        gr[6 * 3 + c] = b7 * vc[c];
        gr[7 * 3 + c] = b8 * vc[c];
    }
    if (deg_active < 3) return;

    float b9  = SH_C3[0] * y * (3.f * xx - yy);
    float b10 = SH_C3[1] * xy * z;
    float b11 = SH_C3[2] * y * (4.f * zz - xx - yy);
    float b12 = SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy);
    float b13 = SH_C3[4] * x * (4.f * zz - xx - yy);
    float b14 = SH_C3[5] * z * (xx - yy);
    float b15 = SH_C3[6] * x * (xx - 3.f * yy);
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        gr[8 * 3 + c]  = b9  * vc[c];
        gr[9 * 3 + c]  = b10 * vc[c];
        gr[10 * 3 + c] = b11 * vc[c];
        gr[11 * 3 + c] = b12 * vc[c];
        gr[12 * 3 + c] = b13 * vc[c];
        gr[13 * 3 + c] = b14 * vc[c];
        gr[14 * 3 + c] = b15 * vc[c];
    }
}

__device__ __forceinline__ void adam_scalar_step(
    float& param, float& exp_avg, float& exp_avg_sq,
    float g, float lr, float bc1_inv, float bc2_inv
) {
    if (!isfinite(g)) return;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-15f;
    float m = b1 * exp_avg + (1.0f - b1) * g;
    float v = b2 * exp_avg_sq + (1.0f - b2) * g * g;
    exp_avg = m;
    exp_avg_sq = v;
    param -= lr * (m * bc1_inv) / (sqrtf(v * bc2_inv) + eps);
}

// Fused SH backward + Standard Dense Adam for sh_rest (saves ~95 MiB g_rest VRAM while matching exact Inria 3DGS Adam!)
__global__ __launch_bounds__(GS_N_THREADS) void compute_sh_bwd_fused_adam_kernel(
    const int N,
    const int deg_active,
    const float3*   __restrict__ means3d,
    const int*      __restrict__ radii,
    const float3*   __restrict__ v_colors,
    const uint8_t*  __restrict__ clamped_mask,
    const CamParams cam,
    const float lr_rest,
    const float bc1_inv,
    const float bc2_inv,
    float* __restrict__ v_sh_dc,
    float* __restrict__ sh_rest,
    float* __restrict__ m_rest,
    float* __restrict__ v_rest
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const bool vis = (radii[idx] > 0);
    float vc[3] = {
        (vis && !clamped_mask[idx * 3 + 0]) ? v_colors[idx].x : 0.f,
        (vis && !clamped_mask[idx * 3 + 1]) ? v_colors[idx].y : 0.f,
        (vis && !clamped_mask[idx * 3 + 2]) ? v_colors[idx].z : 0.f
    };

    float* gdc = &v_sh_dc[idx * 3];
    gdc[0] = SH_C0 * vc[0];
    gdc[1] = SH_C0 * vc[1];
    gdc[2] = SH_C0 * vc[2];

    if (deg_active < 1) return;

    float b[15] = {0.f};
    int nb = (deg_active == 1) ? 3 : ((deg_active == 2) ? 8 : 15);
    if (vis) {
        float3 p = means3d[idx];
        float dx = p.x - cam.campos[0];
        float dy = p.y - cam.campos[1];
        float dz = p.z - cam.campos[2];
        float inv_n = rsqrtf(dx * dx + dy * dy + dz * dz + 1e-12f);
        float x = dx * inv_n, y = dy * inv_n, z = dz * inv_n;

        b[0] = -SH_C1 * y; b[1] = SH_C1 * z; b[2] = -SH_C1 * x;
        if (deg_active >= 2) {
            float xx = x * x, yy = y * y, zz = z * z, xy = x * y, yz = y * z, xz = x * z;
            b[3] = SH_C2[0] * xy;
            b[4] = SH_C2[1] * yz;
            b[5] = SH_C2[2] * (2.f * zz - xx - yy);
            b[6] = SH_C2[3] * xz;
            b[7] = SH_C2[4] * (xx - yy);
            if (deg_active >= 3) {
                b[8]  = SH_C3[0] * y * (3.f * xx - yy);
                b[9]  = SH_C3[1] * xy * z;
                b[10] = SH_C3[2] * y * (4.f * zz - xx - yy);
                b[11] = SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy);
                b[12] = SH_C3[4] * x * (4.f * zz - xx - yy);
                b[13] = SH_C3[5] * z * (xx - yy);
                b[14] = SH_C3[6] * x * (xx - 3.f * yy);
            }
        }
    }

    float* pr = &sh_rest[idx * 45];
    float* mr = &m_rest[idx * 45];
    float* vr = &v_rest[idx * 45];
    for (int k = 0; k < nb; ++k) {
        float bk = b[k];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            int off = k * 3 + c;
            adam_scalar_step(pr[off], mr[off], vr[off], bk * vc[c], lr_rest, bc1_inv, bc2_inv);
        }
    }
}

// ============================================================================
// Kernel 3 & 4: GPU Tile-Intersection Key Generation & Sorted Bin Edges
// ============================================================================
__global__ __launch_bounds__(GS_N_THREADS) void map_gaussian_to_intersects_kernel(
    const int N,
    const float2*  __restrict__ xys,
    const float*   __restrict__ depths,
    const int*     __restrict__ radii,
    const int32_t* __restrict__ cum_tiles_hit,
    const int tiles_x, const int tiles_y,
    uint64_t* __restrict__ isect_keys,
    int32_t*  __restrict__ gaussian_ids
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N || radii[idx] <= 0) return;

    uint2 tmin, tmax;
    get_tile_bbox(xys[idx], (float)radii[idx], tiles_x, tiles_y, tmin, tmax);

    int32_t cur = (idx == 0) ? 0 : cum_tiles_hit[idx - 1];
    uint64_t depth_bits = (uint64_t)__float_as_uint(depths[idx]);
    for (uint32_t ty = tmin.y; ty < tmax.y; ++ty) {
        for (uint32_t tx = tmin.x; tx < tmax.x; ++tx) {
            uint64_t tile_id = (uint64_t)(ty * (uint32_t)tiles_x + tx);
            isect_keys[cur] = (tile_id << 32) | depth_bits;
            gaussian_ids[cur] = idx;
            ++cur;
        }
    }
}

__global__ __launch_bounds__(GS_N_THREADS) void get_tile_bin_edges_kernel(
    const int num_intersects,
    const uint64_t* __restrict__ isect_keys_sorted,
    int2* __restrict__ tile_bins
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_intersects) return;

    uint32_t cur_tile = (uint32_t)(isect_keys_sorted[idx] >> 32);
    if (idx == 0) {
        tile_bins[cur_tile].x = 0;
    } else {
        uint32_t prev_tile = (uint32_t)(isect_keys_sorted[idx - 1] >> 32);
        if (prev_tile != cur_tile) {
            tile_bins[prev_tile].y = idx;
            tile_bins[cur_tile].x = idx;
        }
    }
    if (idx == num_intersects - 1) {
        tile_bins[cur_tile].y = num_intersects;
    }
}

// ============================================================================
// Kernel 5: 16x16 Tiled Forward Rasterizer (LDS Shared Memory Cooperative Load)
// ============================================================================
__global__ __launch_bounds__(GS_BLOCK_SIZE) void rasterize_fwd_kernel(
    const int W, const int H, const int tiles_x,
    const int32_t* __restrict__ gaussian_ids_sorted,
    const int2*    __restrict__ tile_bins,
    const float2*  __restrict__ xys,
    const float3*  __restrict__ conics,
    const float3*  __restrict__ colors,
    const float*   __restrict__ opacities,
    const float3   background,
    float*  __restrict__ final_Ts,
    int*    __restrict__ final_idx,
    float3* __restrict__ out_img
) {
    const int tx = blockIdx.x, ty = blockIdx.y;
    const int px_i = tx * GS_BLOCK_X + threadIdx.x;
    const int py_i = ty * GS_BLOCK_Y + threadIdx.y;
    const int tr = threadIdx.y * GS_BLOCK_X + threadIdx.x;
    const int tile_id = ty * tiles_x + tx;

    const bool inside = (px_i < W && py_i < H);
    bool done = !inside;
    const float px = (float)px_i;
    const float py = (float)py_i;

    const int2 range = tile_bins[tile_id];
    const int num_batches = (range.y - range.x + GS_BLOCK_SIZE - 1) / GS_BLOCK_SIZE;

    __shared__ int32_t id_batch[GS_BLOCK_SIZE];
    __shared__ float3  xy_op_batch[GS_BLOCK_SIZE];
    __shared__ float3  conic_batch[GS_BLOCK_SIZE];
    __shared__ float3  color_batch[GS_BLOCK_SIZE];

    float T = 1.0f;
    float3 pix_out = make_float3(0.f, 0.f, 0.f);
    int cur_idx = -1;

    for (int b = 0; b < num_batches; ++b) {
        if (__syncthreads_count(done) >= GS_BLOCK_SIZE) break;

        int batch_start = range.x + GS_BLOCK_SIZE * b;
        int idx = batch_start + tr;
        if (idx < range.y) {
            int32_t g = gaussian_ids_sorted[idx];
            id_batch[tr] = g;
            float2 xy = xys[g];
            xy_op_batch[tr] = make_float3(xy.x, xy.y, opacities[g]);
            conic_batch[tr] = conics[g];
            color_batch[tr] = colors[g];
        }
        __syncthreads();

        int batch_size = min(GS_BLOCK_SIZE, range.y - batch_start);
        for (int t = 0; (t < batch_size) && !done; ++t) {
            float3 conic = conic_batch[t];
            float3 xyo = xy_op_batch[t];
            float dx = xyo.x - px;
            float dy = xyo.y - py;
            float sigma = 0.5f * (conic.x * dx * dx + conic.z * dy * dy) + conic.y * dx * dy;
            if (sigma < 0.f) continue;
            float alpha = fminf(0.999f, xyo.z * __expf(-sigma));
            if (alpha < (1.0f / 255.0f)) continue;

            float next_T = T * (1.0f - alpha);
            if (next_T <= 1e-4f) {
                done = true;
                break;
            }
            float vis = alpha * T;
            float3 c = color_batch[t];
            pix_out.x += c.x * vis;
            pix_out.y += c.y * vis;
            pix_out.z += c.z * vis;
            T = next_T;
            cur_idx = batch_start + t;
        }
    }

    if (inside) {
        int pid = py_i * W + px_i;
        final_Ts[pid] = T;
        final_idx[pid] = cur_idx;
        out_img[pid] = make_float3(
            pix_out.x + T * background.x,
            pix_out.y + T * background.y,
            pix_out.z + T * background.z
        );
    }
}

// Forward Transmittance-Weighted Contribution Kernel (for exact unoccluded visibility auditing)
__global__ __launch_bounds__(GS_BLOCK_SIZE) void rasterize_contrib_kernel(
    const int W, const int H, const int tiles_x,
    const int32_t* __restrict__ gaussian_ids_sorted,
    const int2*    __restrict__ tile_bins,
    const float2*  __restrict__ xys,
    const float3*  __restrict__ conics,
    const float*   __restrict__ opacities,
    float*         __restrict__ view_contrib
) {
    const int tx = blockIdx.x, ty = blockIdx.y;
    const int px_i = tx * GS_BLOCK_X + threadIdx.x;
    const int py_i = ty * GS_BLOCK_Y + threadIdx.y;
    const int tr = threadIdx.y * GS_BLOCK_X + threadIdx.x;
    const int tile_id = ty * tiles_x + tx;

    const bool inside = (px_i < W && py_i < H);
    bool done = !inside;
    const float px = (float)px_i;
    const float py = (float)py_i;

    const int2 range = tile_bins[tile_id];
    const int num_batches = (range.y - range.x + GS_BLOCK_SIZE - 1) / GS_BLOCK_SIZE;

    __shared__ int32_t id_batch[GS_BLOCK_SIZE];
    __shared__ float3  xy_op_batch[GS_BLOCK_SIZE];
    __shared__ float3  conic_batch[GS_BLOCK_SIZE];

    float T = 1.0f;
    for (int b = 0; b < num_batches; ++b) {
        if (__syncthreads_count(done) >= GS_BLOCK_SIZE) break;
        int batch_start = range.x + GS_BLOCK_SIZE * b;
        int idx = batch_start + tr;
        if (idx < range.y) {
            int32_t g = gaussian_ids_sorted[idx];
            id_batch[tr] = g;
            float2 xy = xys[g];
            xy_op_batch[tr] = make_float3(xy.x, xy.y, opacities[g]);
            conic_batch[tr] = conics[g];
        }
        __syncthreads();

        int batch_size = min(GS_BLOCK_SIZE, range.y - batch_start);
        for (int t = 0; t < batch_size; ++t) {
            float vis = 0.0f;
            if (!done) {
                float3 conic = conic_batch[t];
                float3 xyo = xy_op_batch[t];
                float dx = xyo.x - px;
                float dy = xyo.y - py;
                float sigma = 0.5f * (conic.x * dx * dx + conic.z * dy * dy) + conic.y * dx * dy;
                if (sigma >= 0.f) {
                    float alpha = fminf(0.999f, xyo.z * __expf(-sigma));
                    if (alpha >= (1.0f / 255.0f)) {
                        float next_T = T * (1.0f - alpha);
                        if (next_T <= 1e-4f) {
                            done = true;
                        } else {
                            vis = alpha * T;
                            T = next_T;
                        }
                    }
                }
            }
            // Wavefront-64 reduction before single atomicAdd
            for (int off = 32; off > 0; off >>= 1) {
                vis += __shfl_down(vis, off, 64);
            }
            if ((tr & 63) == 0 && vis > 0.0f) {
                atomicAdd(&view_contrib[id_batch[t]], vis);
            }
        }
    }
}

__global__ __launch_bounds__(GS_N_THREADS) void accum_view_contrib_kernel(
    const int N,
    const float* __restrict__ view_contrib,
    float*       __restrict__ total_contrib,
    float*       __restrict__ max_view_contrib,
    int*         __restrict__ active_views
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float c = view_contrib[i];
    if (c > 0.0f) {
        total_contrib[i] += c;
        if (c > max_view_contrib[i]) max_view_contrib[i] = c;
        if (c >= 0.15f) active_views[i] += 1;
    }
}

// ============================================================================
// Kernel 6: 16x16 Tiled Backward Rasterizer with Wavefront-64 Reduction + AbsGS
// ============================================================================
__global__ __launch_bounds__(GS_BLOCK_SIZE) void rasterize_bwd_kernel(
    const int W, const int H, const int tiles_x,
    const int32_t* __restrict__ gaussian_ids_sorted,
    const int2*    __restrict__ tile_bins,
    const float2*  __restrict__ xys,
    const float3*  __restrict__ conics,
    const float3*  __restrict__ colors,
    const float*   __restrict__ opacities,
    const float3   background,
    const float*   __restrict__ final_Ts,
    const int*     __restrict__ final_idx,
    const float3*  __restrict__ v_out_img,
    float2* __restrict__ v_xy,
    float2* __restrict__ v_xy_abs,
    float3* __restrict__ v_conic,
    float3* __restrict__ v_colors,
    float*  __restrict__ v_opacity
) {
    const int tx = blockIdx.x, ty = blockIdx.y;
    const int px_i = tx * GS_BLOCK_X + threadIdx.x;
    const int py_i = ty * GS_BLOCK_Y + threadIdx.y;
    const int tr = threadIdx.y * GS_BLOCK_X + threadIdx.x;
    const int lane_id = tr & (GS_WAVE_SIZE - 1);
    const int tile_id = ty * tiles_x + tx;

    const bool inside = (px_i < W && py_i < H);
    const int pid = min(py_i * W + px_i, W * H - 1);
    const float px = (float)px_i;
    const float py = (float)py_i;

    const float T_final = inside ? final_Ts[pid] : 1.0f;
    float T = T_final;
    float3 accum_S = make_float3(0.f, 0.f, 0.f);
    const int bin_final = inside ? final_idx[pid] : -1;
    const float3 v_out = inside ? v_out_img[pid] : make_float3(0.f, 0.f, 0.f);

    const int2 range = tile_bins[tile_id];
    const int num_batches = (range.y - range.x + GS_BLOCK_SIZE - 1) / GS_BLOCK_SIZE;

    __shared__ int32_t id_batch[GS_BLOCK_SIZE];
    __shared__ float3  xy_op_batch[GS_BLOCK_SIZE];
    __shared__ float3  conic_batch[GS_BLOCK_SIZE];
    __shared__ float3  color_batch[GS_BLOCK_SIZE];

    const int wave_bin_final = wave_reduce_max(bin_final);

    for (int b = 0; b < num_batches; ++b) {
        __syncthreads();
        const int batch_end = range.y - 1 - GS_BLOCK_SIZE * b;
        const int batch_size = min(GS_BLOCK_SIZE, batch_end + 1 - range.x);
        const int idx = batch_end - tr;
        if (idx >= range.x) {
            int32_t g = gaussian_ids_sorted[idx];
            id_batch[tr] = g;
            float2 xy = xys[g];
            xy_op_batch[tr] = make_float3(xy.x, xy.y, opacities[g]);
            conic_batch[tr] = conics[g];
            color_batch[tr] = colors[g];
        }
        __syncthreads();

        int t_start = max(0, batch_end - wave_bin_final);
        for (int t = t_start; t < batch_size; ++t) {
            int valid = (inside && (batch_end - t <= bin_final)) ? 1 : 0;
            float alpha = 0.f, opac = 0.f, vis = 0.f;
            float2 delta = make_float2(0.f, 0.f);
            float3 conic = make_float3(0.f, 0.f, 0.f);
            if (valid) {
                conic = conic_batch[t];
                float3 xyo = xy_op_batch[t];
                opac = xyo.z;
                delta = make_float2(xyo.x - px, xyo.y - py);
                float sigma = 0.5f * (conic.x * delta.x * delta.x + conic.z * delta.y * delta.y)
                            + conic.y * delta.x * delta.y;
                if (sigma < 0.f) {
                    valid = 0;
                } else {
                    vis = __expf(-sigma);
                    alpha = fminf(0.999f, opac * vis);
                    if (alpha < (1.0f / 255.0f)) valid = 0;
                }
            }
            if (!__any(valid)) continue;

            float3 v_rgb_loc   = make_float3(0.f, 0.f, 0.f);
            float3 v_conic_loc = make_float3(0.f, 0.f, 0.f);
            float2 v_xy_loc    = make_float2(0.f, 0.f);
            float2 v_xy_abs_l  = make_float2(0.f, 0.f);
            float  v_op_loc    = 0.f;

            if (valid) {
                float ra = 1.0f / (1.0f - alpha);
                T *= ra;
                float fac = alpha * T;
                v_rgb_loc = make_float3(fac * v_out.x, fac * v_out.y, fac * v_out.z);

                float3 rgb = color_batch[t];
                float v_alpha = 0.f;
                v_alpha += (rgb.x * T - accum_S.x * ra) * v_out.x;
                v_alpha += (rgb.y * T - accum_S.y * ra) * v_out.y;
                v_alpha += (rgb.z * T - accum_S.z * ra) * v_out.z;
                v_alpha -= T_final * ra * (background.x * v_out.x + background.y * v_out.y + background.z * v_out.z);

                accum_S.x += rgb.x * fac;
                accum_S.y += rgb.y * fac;
                accum_S.z += rgb.z * fac;

                v_op_loc = vis * v_alpha;
                float v_sigma = -opac * vis * v_alpha;
                v_conic_loc = make_float3(
                    0.5f * v_sigma * delta.x * delta.x,
                    0.5f * v_sigma * delta.x * delta.y,
                    0.5f * v_sigma * delta.y * delta.y
                );
                v_xy_loc = make_float2(
                    v_sigma * (conic.x * delta.x + conic.y * delta.y),
                    v_sigma * (conic.y * delta.x + conic.z * delta.y)
                );
                // AbsGS (ECCV 2024): accumulate per-pixel absolute 2D mean gradient
                // to prevent opposite-sign gradient cancellation on fine edges/text!
                if (v_xy_abs != nullptr) {
                    v_xy_abs_l = make_float2(fabsf(v_xy_loc.x), fabsf(v_xy_loc.y));
                }
            }

            wave_reduce_sum3(v_rgb_loc);
            wave_reduce_sum3(v_conic_loc);
            wave_reduce_sum2(v_xy_loc);
            v_op_loc = wave_reduce_sum(v_op_loc);
            if (v_xy_abs != nullptr) wave_reduce_sum2(v_xy_abs_l);

            if (lane_id == 0) {
                int32_t g = id_batch[t];
                float* p_rgb = (float*)v_colors;
                atomicAdd(p_rgb + 3 * g + 0, v_rgb_loc.x);
                atomicAdd(p_rgb + 3 * g + 1, v_rgb_loc.y);
                atomicAdd(p_rgb + 3 * g + 2, v_rgb_loc.z);

                float* p_con = (float*)v_conic;
                atomicAdd(p_con + 3 * g + 0, v_conic_loc.x);
                atomicAdd(p_con + 3 * g + 1, v_conic_loc.y);
                atomicAdd(p_con + 3 * g + 2, v_conic_loc.z);

                float* p_xy = (float*)v_xy;
                atomicAdd(p_xy + 2 * g + 0, v_xy_loc.x);
                atomicAdd(p_xy + 2 * g + 1, v_xy_loc.y);

                atomicAdd(v_opacity + g, v_op_loc);

                if (v_xy_abs != nullptr) {
                    float* p_xya = (float*)v_xy_abs;
                    atomicAdd(p_xya + 2 * g + 0, v_xy_abs_l.x);
                    atomicAdd(p_xya + 2 * g + 1, v_xy_abs_l.y);
                }
            }
        }
    }
}

// ============================================================================
// Kernel 7: Project 3D Gaussians Backward (EXACT VJP)
// ============================================================================
__global__ __launch_bounds__(GS_N_THREADS) void project_gaussians_bwd_kernel(
    const int N,
    const float3* __restrict__ means3d,
    const float3* __restrict__ log_scales,
    const float4* __restrict__ quats,
    const float*  __restrict__ opacities_act,
    const CamParams cam,
    const float*  __restrict__ covs3d,
    const int*    __restrict__ radii,
    const float3* __restrict__ conics,
    const float2* __restrict__ v_xy,
    const float3* __restrict__ v_conic,
    const float*  __restrict__ v_opacity_act,
    float3* __restrict__ v_means3d,
    float3* __restrict__ v_log_scales,
    float4* __restrict__ v_quats,
    float*  __restrict__ v_op_logits
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N || radii[idx] <= 0) return;

    float op = opacities_act[idx];
    v_op_logits[idx] = v_opacity_act[idx] * op * (1.0f - op);

    float3 p = means3d[idx];
    float vx = cam.w2c[0] * p.x + cam.w2c[1] * p.y + cam.w2c[2]  * p.z + cam.w2c[3];
    float vy = cam.w2c[4] * p.x + cam.w2c[5] * p.y + cam.w2c[6]  * p.z + cam.w2c[7];
    float vz = cam.w2c[8] * p.x + cam.w2c[9] * p.y + cam.w2c[10] * p.z + cam.w2c[11];
    float rz = 1.0f / vz;
    float rz2 = rz * rz;
    float rz3 = rz2 * rz;

    float2 gxy = v_xy[idx];
    float v_px = cam.fx * rz * gxy.x;
    float v_py = cam.fy * rz * gxy.y;
    float v_pz = -cam.fx * vx * rz2 * gxy.x - cam.fy * vy * rz2 * gxy.y;

    float3 con = conics[idx];
    float3 vc = v_conic[idx];
    glm::mat2 X(con.x, con.y, con.y, con.z);
    glm::mat2 G(vc.x, vc.y, vc.y, vc.z);
    glm::mat2 v_Sig2 = -X * G * X;
    float3 v_cov2d = make_float3(v_Sig2[0][0], v_Sig2[1][0] + v_Sig2[0][1], v_Sig2[1][1]);

    float tan_fovx = 0.5f * (float)cam.W / cam.fx;
    float tan_fovy = 0.5f * (float)cam.H / cam.fy;
    float lim_x = 1.3f * tan_fovx;
    float lim_y = 1.3f * tan_fovy;
    float rx = vx * rz, ry = vy * rz;
    bool cx_clamped = (rx < -lim_x || rx > lim_x);
    bool cy_clamped = (ry < -lim_y || ry > lim_y);
    float tx = vz * fminf(lim_x, fmaxf(-lim_x, rx));
    float ty = vz * fminf(lim_y, fmaxf(-lim_y, ry));

    glm::mat3 W(
        cam.w2c[0], cam.w2c[4], cam.w2c[8],
        cam.w2c[1], cam.w2c[5], cam.w2c[9],
        cam.w2c[2], cam.w2c[6], cam.w2c[10]
    );
    glm::mat3 J(
        cam.fx * rz, 0.f, 0.f,
        0.f, cam.fy * rz, 0.f,
        -cam.fx * tx * rz2, -cam.fy * ty * rz2, 0.f
    );
    const float* cur_cov3d = &covs3d[6 * idx];
    glm::mat3 V(
        cur_cov3d[0], cur_cov3d[1], cur_cov3d[2],
        cur_cov3d[1], cur_cov3d[3], cur_cov3d[4],
        cur_cov3d[2], cur_cov3d[4], cur_cov3d[5]
    );
    glm::mat3 v_cov(
        v_cov2d.x,        0.5f * v_cov2d.y, 0.f,
        0.5f * v_cov2d.y, v_cov2d.z,        0.f,
        0.f,              0.f,              0.f
    );

    glm::mat3 T = J * W;
    glm::mat3 v_V = glm::transpose(T) * v_cov * T;
    glm::mat3 v_T = v_cov * T * glm::transpose(V) + glm::transpose(v_cov) * T * V;
    glm::mat3 v_J = v_T * glm::transpose(W);

    float v_cov3d[6] = {
        v_V[0][0],
        v_V[0][1] + v_V[1][0],
        v_V[0][2] + v_V[2][0],
        v_V[1][1],
        v_V[1][2] + v_V[2][1],
        v_V[2][2]
    };

    float v_tx = -cam.fx * rz2 * v_J[2][0];
    float v_ty = -cam.fy * rz2 * v_J[2][1];
    float v_tz = -cam.fx * rz2 * v_J[0][0] + 2.f * cam.fx * tx * rz3 * v_J[2][0]
                 -cam.fy * rz2 * v_J[1][1] + 2.f * cam.fy * ty * rz3 * v_J[2][1];
    if (!cx_clamped) v_px += v_tx; else v_pz += v_tx * (tx * rz);
    if (!cy_clamped) v_py += v_ty; else v_pz += v_ty * (ty * rz);
    v_pz += v_tz;

    v_means3d[idx] = make_float3(
        cam.w2c[0] * v_px + cam.w2c[4] * v_py + cam.w2c[8]  * v_pz,
        cam.w2c[1] * v_px + cam.w2c[5] * v_py + cam.w2c[9]  * v_pz,
        cam.w2c[2] * v_px + cam.w2c[6] * v_py + cam.w2c[10] * v_pz
    );

    float3 ls = log_scales[idx];
    float3 sc = make_float3(
        expf(fminf(fmaxf(ls.x, -12.f), 3.f)),
        expf(fminf(fmaxf(ls.y, -12.f), 3.f)),
        expf(fminf(fmaxf(ls.z, -12.f), 3.f))
    );
    float3 v_sc;
    float4 v_q;
    scale_rot_to_cov3d_vjp(sc, quats[idx], v_cov3d, v_sc, v_q);
    v_log_scales[idx] = make_float3(v_sc.x * sc.x, v_sc.y * sc.y, v_sc.z * sc.z);
    v_quats[idx] = v_q;
}

// ============================================================================
// Kernel 8: Zero-Atomic Fused L1 + 11-tap Gaussian D-SSIM + PPISP-lite Affine
// ============================================================================
#define LOSS_BX 16
#define LOSS_BY 16
#define LOSS_HALO 5
#define LOSS_SX (LOSS_BX + 2 * LOSS_HALO)
#define LOSS_SY (LOSS_BY + 2 * LOSS_HALO)
#define LOSS_C1 0.0001f
#define LOSS_C2 0.0009f

__device__ __constant__ float LOSS_GAUSS[11] = {
    0.001028380123898387f, 0.0075987582094967365f, 0.036000773310661316f,
    0.10936068743467331f,  0.21300552785396576f,   0.26601171493530273f,
    0.21300552785396576f,  0.10936068743467331f,   0.036000773310661316f,
    0.0075987582094967365f, 0.001028380123898387f
};

__device__ __forceinline__ float read_pix_f_aff(
    const float* img, int y, int x, int c, int H, int W, float gain_c, float bias_c
) {
    if (x < 0 || x >= W || y < 0 || y >= H) return 0.f;
    return gain_c * img[(y * W + x) * 3 + c] + bias_c;
}
__device__ __forceinline__ float read_pix_u8(const uint8_t* img, int y, int x, int c, int H, int W) {
    if (x < 0 || x >= W || y < 0 || y >= H) return 0.f;
    return (float)img[(y * W + x) * 3 + c] * (1.0f / 255.0f);
}

__global__ __launch_bounds__(LOSS_BX * LOSS_BY) void fused_loss_fwd_kernel(
    const int H, const int W,
    const float*   __restrict__ rendered,
    const uint8_t* __restrict__ gt,
    const float3*  __restrict__ d_cam_gain, // nullptr or [num_train]
    const float3*  __restrict__ d_cam_bias, // nullptr or [num_train]
    const int cam_idx,                      // < 0 disables affine
    float* __restrict__ ssimMap,
    float* __restrict__ pMu,
    float* __restrict__ pS1,
    float* __restrict__ pS12
) {
    const int px = blockIdx.x * LOSS_BX + threadIdx.x;
    const int py = blockIdx.y * LOSS_BY + threadIdx.y;
    const int tileX = blockIdx.x * LOSS_BX;
    const int tileY = blockIdx.y * LOSS_BY;

    float3 gv = (d_cam_gain && cam_idx >= 0) ? d_cam_gain[cam_idx] : make_float3(1.f, 1.f, 1.f);
    float3 bv = (d_cam_bias && cam_idx >= 0) ? d_cam_bias[cam_idx] : make_float3(0.f, 0.f, 0.f);
    float gain_arr[3] = {gv.x, gv.y, gv.z};
    float bias_arr[3] = {bv.x, bv.y, bv.z};

    __shared__ float sTile[LOSS_SY][LOSS_SX][2];
    __shared__ float sConv[LOSS_SY][LOSS_BX][5];

    float ssimSum = 0.f;
    for (int c = 0; c < 3; ++c) {
        float gc = gain_arr[c], bc = bias_arr[c];
        const int tileSize = LOSS_SY * LOSS_SX;
        const int tRank = threadIdx.y * LOSS_BX + threadIdx.x;
        for (int tid = tRank; tid < tileSize; tid += LOSS_BX * LOSS_BY) {
            int ly = tid / LOSS_SX, lx = tid % LOSS_SX;
            int gy = tileY + ly - LOSS_HALO, gx = tileX + lx - LOSS_HALO;
            sTile[ly][lx][0] = read_pix_f_aff(rendered, gy, gx, c, H, W, gc, bc);
            sTile[ly][lx][1] = read_pix_u8(gt, gy, gx, c, H, W);
        }
        __syncthreads();

        const int lx = threadIdx.x + LOSS_HALO;
        for (int pass = 0; pass < 2; ++pass) {
            int ly = threadIdx.y + pass * LOSS_BY;
            if (ly >= LOSS_SY) break;
            float sX = 0.f, sX2 = 0.f, sY = 0.f, sY2 = 0.f, sXY = 0.f;
            #pragma unroll
            for (int d = -LOSS_HALO; d <= LOSS_HALO; ++d) {
                float w = LOSS_GAUSS[LOSS_HALO + d];
                float x = sTile[ly][lx + d][0];
                float y = sTile[ly][lx + d][1];
                sX += x * w; sX2 += x * x * w;
                sY += y * w; sY2 += y * y * w; sXY += x * y * w;
            }
            sConv[ly][threadIdx.x][0] = sX;  sConv[ly][threadIdx.x][1] = sX2;
            sConv[ly][threadIdx.x][2] = sY;  sConv[ly][threadIdx.x][3] = sY2;
            sConv[ly][threadIdx.x][4] = sXY;
        }
        __syncthreads();

        if (px < W && py < H) {
            int ly = threadIdx.y + LOSS_HALO;
            float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f, m4 = 0.f;
            #pragma unroll
            for (int d = -LOSS_HALO; d <= LOSS_HALO; ++d) {
                float w = LOSS_GAUSS[LOSS_HALO + d];
                const float* row = sConv[ly + d][threadIdx.x];
                m0 += row[0] * w; m1 += row[1] * w;
                m2 += row[2] * w; m3 += row[3] * w; m4 += row[4] * w;
            }
            float muX = m0, muY = m2;
            float sigX = m1 - muX * muX;
            float sigY = m3 - muY * muY;
            float sigXY = m4 - muX * muY;
            float A = muX * muX + muY * muY + LOSS_C1;
            float B = sigX + sigY + LOSS_C2;
            float Cc = 2.f * muX * muY + LOSS_C1;
            float Dc = 2.f * sigXY + LOSS_C2;
            ssimSum += (Cc * Dc) / (A * B);

            if (pMu) {
                int idx = (py * W + px) * 3 + c;
                float dMu = (muY * 2.f * Dc) / (A * B) - (muY * 2.f * Cc) / (A * B)
                          - (muX * 2.f * Cc * Dc) / (A * A * B) + (muX * 2.f * Cc * Dc) / (A * B * B);
                pMu[idx]  = dMu;
                pS1[idx]  = (-Cc * Dc) / (A * B * B);
                pS12[idx] = (2.f * Cc) / (A * B);
            }
        }
        __syncthreads();
    }
    if (px < W && py < H && ssimMap) ssimMap[py * W + px] = ssimSum * (1.0f / 3.0f);
}

__global__ __launch_bounds__(GS_N_THREADS) void fused_loss_reduce_blocks_kernel(
    const int numPix,
    const float*   __restrict__ rendered,
    const uint8_t* __restrict__ gt,
    const float*   __restrict__ ssimMap,
    const float3*  __restrict__ d_cam_gain,
    const float3*  __restrict__ d_cam_bias,
    const int cam_idx,
    const float ssimWeight,
    float* __restrict__ block_out
) {
    float3 gv = (d_cam_gain && cam_idx >= 0) ? d_cam_gain[cam_idx] : make_float3(1.f, 1.f, 1.f);
    float3 bv = (d_cam_bias && cam_idx >= 0) ? d_cam_bias[cam_idx] : make_float3(0.f, 0.f, 0.f);
    float gain_arr[3] = {gv.x, gv.y, gv.z};
    float bias_arr[3] = {bv.x, bv.y, bv.z};

    float lSum = 0.f, mSum = 0.f, sSum = 0.f;
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < numPix; p += blockDim.x * gridDim.x) {
        float l1 = 0.f, mse = 0.f;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float r = gain_arr[c] * rendered[p * 3 + c] + bias_arr[c];
            float d = r - (float)gt[p * 3 + c] * (1.0f / 255.0f);
            l1 += fabsf(d);
            mse += d * d;
        }
        float ss = ssimMap[p];
        lSum += (1.0f - ssimWeight) * (l1 * (1.0f / 3.0f)) + ssimWeight * (1.0f - ss);
        mSum += mse * (1.0f / 3.0f);
        sSum += ss;
    }
    __shared__ float sL[256], sM[256], sS[256];
    sL[threadIdx.x] = lSum; sM[threadIdx.x] = mSum; sS[threadIdx.x] = sSum;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (threadIdx.x < st) {
            sL[threadIdx.x] += sL[threadIdx.x + st];
            sM[threadIdx.x] += sM[threadIdx.x + st];
            sS[threadIdx.x] += sS[threadIdx.x + st];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        block_out[blockIdx.x * 3 + 0] = sL[0];
        block_out[blockIdx.x * 3 + 1] = sM[0];
        block_out[blockIdx.x * 3 + 2] = sS[0];
    }
}

__global__ __launch_bounds__(LOSS_BX * LOSS_BY) void fused_loss_bwd_kernel(
    const int H, const int W,
    const float ssimWeight,
    const float*   __restrict__ rendered,
    const uint8_t* __restrict__ gt,
    const float3*  __restrict__ d_cam_gain,
    const float3*  __restrict__ d_cam_bias,
    const int cam_idx,
    const float*   __restrict__ pMu,
    const float*   __restrict__ pS1,
    const float*   __restrict__ pS12,
    float* __restrict__ vRendered
) {
    const int px = blockIdx.x * LOSS_BX + threadIdx.x;
    const int py = blockIdx.y * LOSS_BY + threadIdx.y;
    const int tileX = blockIdx.x * LOSS_BX;
    const int tileY = blockIdx.y * LOSS_BY;
    const float chainScale = 1.0f / (float)(H * W * 3);

    float3 gv = (d_cam_gain && cam_idx >= 0) ? d_cam_gain[cam_idx] : make_float3(1.f, 1.f, 1.f);
    float3 bv = (d_cam_bias && cam_idx >= 0) ? d_cam_bias[cam_idx] : make_float3(0.f, 0.f, 0.f);
    float gain_arr[3] = {gv.x, gv.y, gv.z};
    float bias_arr[3] = {bv.x, bv.y, bv.z};

    __shared__ float sData[LOSS_SY][LOSS_SX][3];
    __shared__ float sConv[LOSS_SY][LOSS_BX][3];

    for (int c = 0; c < 3; ++c) {
        float gc = gain_arr[c], bc = bias_arr[c];
        float p1 = 0.f, p2 = 0.f;
        if (px < W && py < H) {
            p1 = gc * rendered[(py * W + px) * 3 + c] + bc;
            p2 = (float)gt[(py * W + px) * 3 + c] * (1.0f / 255.0f);
        }

        const int tileSize = LOSS_SY * LOSS_SX;
        const int tRank = threadIdx.y * LOSS_BX + threadIdx.x;
        const float chain = -ssimWeight * chainScale;
        for (int tid = tRank; tid < tileSize; tid += LOSS_BX * LOSS_BY) {
            int ly = tid / LOSS_SX, lx = tid % LOSS_SX;
            int gy = tileY + ly - LOSS_HALO, gx = tileX + lx - LOSS_HALO;
            bool inside = (gx >= 0 && gx < W && gy >= 0 && gy < H);
            int idx = (gy * W + gx) * 3 + c;
            sData[ly][lx][0] = inside ? pMu[idx]  * chain : 0.f;
            sData[ly][lx][1] = inside ? pS1[idx]  * chain : 0.f;
            sData[ly][lx][2] = inside ? pS12[idx] * chain : 0.f;
        }
        __syncthreads();

        const int lx = threadIdx.x + LOSS_HALO;
        for (int pass = 0; pass < 2; ++pass) {
            int ly = threadIdx.y + pass * LOSS_BY;
            if (ly >= LOSS_SY) break;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f;
            #pragma unroll
            for (int d = -LOSS_HALO; d <= LOSS_HALO; ++d) {
                float w = LOSS_GAUSS[LOSS_HALO + d];
                a0 += sData[ly][lx + d][0] * w;
                a1 += sData[ly][lx + d][1] * w;
                a2 += sData[ly][lx + d][2] * w;
            }
            sConv[ly][threadIdx.x][0] = a0;
            sConv[ly][threadIdx.x][1] = a1;
            sConv[ly][threadIdx.x][2] = a2;
        }
        __syncthreads();

        if (px < W && py < H) {
            int ly = threadIdx.y + LOSS_HALO;
            float s0 = 0.f, s1 = 0.f, s2 = 0.f;
            #pragma unroll
            for (int d = -LOSS_HALO; d <= LOSS_HALO; ++d) {
                float w = LOSS_GAUSS[LOSS_HALO + d];
                const float* row = sConv[ly + d][threadIdx.x];
                s0 += row[0] * w; s1 += row[1] * w; s2 += row[2] * w;
            }
            float gradSsim = s0 + 2.f * p1 * s1 + p2 * s2;
            float sign = (p1 == p2) ? 0.f : copysignf(1.f, p1 - p2);
            float gradL1 = (1.0f - ssimWeight) * sign * chainScale;
            // Outputs dL_photo / d(A_{p,c}) where A = g * R + b
            vRendered[(py * W + px) * 3 + c] = gradSsim + gradL1;
        }
        __syncthreads();
    }
}

// ============================================================================
// Kernel 8b & 8c: PPISP-lite Per-Camera Affine Exposure/WB Backward & GPU Adam
// ============================================================================
__global__ __launch_bounds__(GS_N_THREADS) void affine_exposure_bwd_reduce_kernel(
    const int numPix,
    const float*  __restrict__ rendered,
    const float3* __restrict__ d_cam_gain,
    const int cam_idx,
    float* __restrict__ vRendered, // IN: dL/dA, OUT: dL/dR = gain * dL/dA
    float* __restrict__ block_aff  // [gridDim.x * 6]: dg[3], db[3]
) {
    float3 gv = d_cam_gain[cam_idx];
    float g_arr[3] = {gv.x, gv.y, gv.z};
    float dg[3] = {0.f, 0.f, 0.f};
    float db[3] = {0.f, 0.f, 0.f};

    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < numPix; p += blockDim.x * gridDim.x) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float vA = vRendered[p * 3 + c];
            float R  = rendered[p * 3 + c];
            dg[c] += vA * R;
            db[c] += vA;
            vRendered[p * 3 + c] = vA * g_arr[c];
        }
    }

    __shared__ float sBuf[256][6];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        sBuf[threadIdx.x][k]     = dg[k];
        sBuf[threadIdx.x][k + 3] = db[k];
    }
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (threadIdx.x < st) {
            #pragma unroll
            for (int k = 0; k < 6; ++k) sBuf[threadIdx.x][k] += sBuf[threadIdx.x + st][k];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int k = 0; k < 6; ++k) block_aff[blockIdx.x * 6 + k] = sBuf[0][k];
    }
}

__global__ __launch_bounds__(GS_N_THREADS) void affine_exposure_adam_kernel(
    const int num_blocks,
    const float* __restrict__ block_aff,
    const int cam_idx,
    const float reg_lambda,
    const float lr_gain,
    const float lr_bias,
    const int do_update,
    float3*   __restrict__ d_cam_gain,
    float3*   __restrict__ d_cam_bias,
    float*    __restrict__ d_cam_m,     // [num_train * 6]
    float*    __restrict__ d_cam_v,     // [num_train * 6]
    uint32_t* __restrict__ d_cam_step,  // [num_train]
    float*    __restrict__ d_out_grad   // optional [6] for selftest
) {
    __shared__ float sSum[256][6];
    float loc[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
        #pragma unroll
        for (int k = 0; k < 6; ++k) loc[k] += block_aff[i * 6 + k];
    }
    #pragma unroll
    for (int k = 0; k < 6; ++k) sSum[threadIdx.x][k] = loc[k];
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (threadIdx.x < st) {
            #pragma unroll
            for (int k = 0; k < 6; ++k) sSum[threadIdx.x][k] += sSum[threadIdx.x + st][k];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float3 gv = d_cam_gain[cam_idx];
        float3 bv = d_cam_bias[cam_idx];
        float p[6] = {gv.x, gv.y, gv.z, bv.x, bv.y, bv.z};
        float g[6];
        // L2 anchor regularization: lambda * sum_c ((gain_c - 1)^2 + bias_c^2)
        for (int c = 0; c < 3; ++c) {
            g[c]     = sSum[0][c]     + 2.0f * reg_lambda * (p[c] - 1.0f);
            g[c + 3] = sSum[0][c + 3] + 2.0f * reg_lambda * p[c + 3];
        }
        if (d_out_grad != nullptr) {
            for (int k = 0; k < 6; ++k) d_out_grad[k] = g[k];
        }
        if (do_update) {
            uint32_t stp = d_cam_step[cam_idx] + 1;
            d_cam_step[cam_idx] = stp;
            float bc1_inv = 1.0f / (1.0f - powf(0.9f, (float)stp));
            float bc2_inv = 1.0f / (1.0f - powf(0.999f, (float)stp));
            float* cm = &d_cam_m[cam_idx * 6];
            float* cv = &d_cam_v[cam_idx * 6];
            for (int c = 0; c < 3; ++c) {
                adam_scalar_step(p[c],     cm[c],     cv[c],     g[c],     lr_gain, bc1_inv, bc2_inv);
                adam_scalar_step(p[c + 3], cm[c + 3], cv[c + 3], g[c + 3], lr_bias, bc1_inv, bc2_inv);
                p[c]     = fminf(fmaxf(p[c],     0.60f), 1.50f);
                p[c + 3] = fminf(fmaxf(p[c + 3], -0.25f), 0.25f);
            }
            d_cam_gain[cam_idx] = make_float3(p[0], p[1], p[2]);
            d_cam_bias[cam_idx] = make_float3(p[3], p[4], p[5]);
        }
    }
}

// ============================================================================
// Kernel 9 & 10: Standard Inria 3DGS Dense GPU Adam + AbsGS Stats Accumulator
// ============================================================================
__global__ __launch_bounds__(GS_N_THREADS) void dense_adam_update_kernel(
    const int n_elems,
    float*       __restrict__ param,
    const float* __restrict__ grad,
    float*       __restrict__ exp_avg,
    float*       __restrict__ exp_avg_sq,
    const float lr,
    const float bc1_inv,
    const float bc2_inv,
    const float clamp_lo,
    const float clamp_hi
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    float g = grad[i];
    if (!isfinite(g)) return;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-15f;
    float m = b1 * exp_avg[i] + (1.0f - b1) * g;
    float v = b2 * exp_avg_sq[i] + (1.0f - b2) * g * g;
    exp_avg[i] = m;
    exp_avg_sq[i] = v;
    float upd = lr * (m * bc1_inv) / (sqrtf(v * bc2_inv) + eps);
    float val = param[i] - upd;
    if (clamp_lo < clamp_hi) val = fminf(fmaxf(val, clamp_lo), clamp_hi);
    param[i] = val;
}

// 2DGS-Style Flat-Surfel + Hard Max-Scale Barrier GPU Adam Kernel (1 thread/splat)
__global__ __launch_bounds__(GS_N_THREADS) void scales_adam_2dgs_kernel(
    const int N,
    float*       __restrict__ log_scales, // [N * 3]
    const float* __restrict__ grad,       // [N * 3]
    float*       __restrict__ exp_avg,    // [N * 3]
    float*       __restrict__ exp_avg_sq, // [N * 3]
    const float lr,
    const float bc1_inv,
    const float bc2_inv,
    const float clamp_lo,
    const float max_log_scale,
    const float lambda_flat,
    const float target_log_smin
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-15f;
    float s[3];
    int base = i * 3;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int idx = base + k;
        float g = grad[idx];
        float val = log_scales[idx];
        if (isfinite(g)) {
            float m = b1 * exp_avg[idx] + (1.0f - b1) * g;
            float v = b2 * exp_avg_sq[idx] + (1.0f - b2) * g * g;
            exp_avg[idx] = m;
            exp_avg_sq[idx] = v;
            val -= lr * (m * bc1_inv) / (sqrtf(v * bc2_inv) + eps);
        }
        s[k] = val;
    }
    // 2DGS Flat-Surfel Regularizer: pull smallest log-scale axis toward target_log_smin (<= 0.0015m)
    if (lambda_flat > 0.0f) {
        int k_min = 0;
        if (s[1] < s[k_min]) k_min = 1;
        if (s[2] < s[k_min]) k_min = 2;
        if (s[k_min] > target_log_smin) {
            s[k_min] -= lr * lambda_flat * (s[k_min] - target_log_smin);
        }
    }
    // Hard Max-Scale Barrier every single step
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        log_scales[base + k] = fminf(fmaxf(s[k], clamp_lo), max_log_scale);
    }
}

// Binary Opacity Entropy Regularizer GPU Adam Kernel (1 thread/splat)
// R(op) = lambda_bin * op * (1 - op) => dR/dlogit = lambda_bin * (1 - 2*op) * op * (1 - op)
__global__ __launch_bounds__(GS_N_THREADS) void opacity_adam_binary_kernel(
    const int N,
    float*       __restrict__ op_logits,
    const float* __restrict__ grad,
    float*       __restrict__ exp_avg,
    float*       __restrict__ exp_avg_sq,
    const float lr,
    const float bc1_inv,
    const float bc2_inv,
    const float clamp_lo,
    const float clamp_hi,
    const float lambda_bin
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-15f;
    float g = grad[i];
    float val = op_logits[i];
    if (isfinite(g)) {
        float m = b1 * exp_avg[i] + (1.0f - b1) * g;
        float v = b2 * exp_avg_sq[i] + (1.0f - b2) * g * g;
        exp_avg[i] = m;
        exp_avg_sq[i] = v;
        val -= lr * (m * bc1_inv) / (sqrtf(v * bc2_inv) + eps);
    }
    if (lambda_bin > 0.0f) {
        float op = 1.0f / (1.0f + expf(-fminf(20.0f, fmaxf(-20.0f, val))));
        float reg_g = lambda_bin * (1.0f - 2.0f * op) * op * (1.0f - op);
        val -= lr * reg_g;
    }
    op_logits[i] = fminf(fmaxf(val, clamp_lo), clamp_hi);
}

__global__ __launch_bounds__(GS_N_THREADS) void accum_grad_stats_kernel(
    const int N,
    const int*    __restrict__ radii,
    const float2* __restrict__ v_xy,
    const float2* __restrict__ v_xy_abs,
    const float   grad_scale_x, // 0.5f * W (exact NDC x scaling)
    const float   grad_scale_y, // 0.5f * H (exact NDC y scaling)
    float* __restrict__ xy_grad_accum,
    float* __restrict__ xy_abs_accum,
    float* __restrict__ grad_denom,
    int*   __restrict__ max_radii2d
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N || radii[i] <= 0) return;
    float2 g  = v_xy[i];
    float2 ga = v_xy_abs[i];
    float gx  = g.x  * grad_scale_x, gy  = g.y  * grad_scale_y;
    float gax = ga.x * grad_scale_x, gay = ga.y * grad_scale_y;
    xy_grad_accum[i] += sqrtf(gx * gx + gy * gy);
    xy_abs_accum[i]  += sqrtf(gax * gax + gay * gay);
    grad_denom[i]    += 1.0f;
    if (radii[i] > max_radii2d[i]) max_radii2d[i] = radii[i];
}
