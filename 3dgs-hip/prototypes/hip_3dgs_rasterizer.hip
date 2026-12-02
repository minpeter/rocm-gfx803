// Native CUDA->HIP 3D Gaussian Splatting Forward Rasterizer ported for AMD Polaris (gfx803)
// Implements exact EWA 3D->2D projection, conic covariance inversion, depth sorting, and
// 16x16 tiled front-to-back alpha compositing directly on RX 570 ROCm HIP hardware.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

struct SplatIn {
    float x, y, z;
    float r, g, b;
    float opacity;
    float s0, s1, s2;
    float q0, q1, q2, q3; // w, x, y, z
};

struct Splat2D {
    float u, v;
    float depth;
    float conic_a, conic_b, conic_c;
    float r, g, b, opacity;
    float radius;
    int valid;
};

__device__ __forceinline__ void quat_to_mat3(float w, float x, float y, float z, float R[9]) {
    float n = rsqrtf(w*w + x*x + y*y + z*z + 1e-12f);
    w *= n; x *= n; y *= n; z *= n;
    R[0] = 1.f - 2.f*(y*y + z*z); R[1] = 2.f*(x*y - w*z);       R[2] = 2.f*(x*z + w*y);
    R[3] = 2.f*(x*y + w*z);       R[4] = 1.f - 2.f*(x*x + z*z); R[5] = 2.f*(y*z - w*x);
    R[6] = 2.f*(x*z - w*y);       R[7] = 2.f*(y*z + w*x);       R[8] = 1.f - 2.f*(x*x + y*y);
}

// Kernel 1: Project 3D Gaussians -> 2D EWA ellipses + inverse conic matrices on RX 570 gfx803
__global__ void project_gaussians_kernel(
    const SplatIn* __restrict__ in_splats,
    Splat2D* __restrict__ out2d,
    int N,
    // World-to-camera (row-major 3x4, OpenCV-like: +X right, +Y down, +Z forward)
    float w00, float w01, float w02, float tx,
    float w10, float w11, float w12, float ty,
    float w20, float w21, float w22, float tz,
    float fx, float fy, float cx, float cy,
    int W, int H
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    SplatIn s = in_splats[i];
    Splat2D o;
    o.valid = 0;

    // Transform mean to camera space
    float vx = w00*s.x + w01*s.y + w02*s.z + tx;
    float vy = w10*s.x + w11*s.y + w12*s.z + ty;
    float vz = w20*s.x + w21*s.y + w22*s.z + tz;

    if (vz <= 0.05f || s.opacity < 0.01f) {
        out2d[i] = o;
        return;
    }

    float inv_z = 1.0f / vz;
    float u = fx * vx * inv_z + cx;
    float v = fy * vy * inv_z + cy;

    // 3D Covariance Sigma = R * S * S^T * R^T
    float R[9];
    quat_to_mat3(s.q0, s.q1, s.q2, s.q3, R);
    float M[9]; // R * diag(s0, s1, s2)
    M[0]=R[0]*s.s0; M[1]=R[1]*s.s1; M[2]=R[2]*s.s2;
    M[3]=R[3]*s.s0; M[4]=R[4]*s.s1; M[5]=R[5]*s.s2;
    M[6]=R[6]*s.s0; M[7]=R[7]*s.s1; M[8]=R[8]*s.s2;

    // Symmetric 3D cov entries
    float s00 = M[0]*M[0] + M[1]*M[1] + M[2]*M[2];
    float s01 = M[0]*M[3] + M[1]*M[4] + M[2]*M[5];
    float s02 = M[0]*M[6] + M[1]*M[7] + M[2]*M[8];
    float s11 = M[3]*M[3] + M[4]*M[4] + M[5]*M[5];
    float s12 = M[3]*M[6] + M[4]*M[7] + M[5]*M[8];
    float s22 = M[6]*M[6] + M[7]*M[7] + M[8]*M[8];

    // Clamp view coords to avoid extreme Jacobian stretch outside frustum
    float limx = 1.3f * cx / fx;
    float limy = 1.3f * cy / fy;
    float tx_c = fminf(limx, fmaxf(-limx, vx * inv_z)) * vz;
    float ty_c = fminf(limy, fmaxf(-limy, vy * inv_z)) * vz;

    // T = J * W (2x3 matrix)
    float inv_z2 = inv_z * inv_z;
    float j00 = fx * inv_z, j02 = -fx * tx_c * inv_z2;
    float j11 = fy * inv_z, j12 = -fy * ty_c * inv_z2;

    float t00 = j00*w00 + j02*w20, t01 = j00*w01 + j02*w21, t02 = j00*w02 + j02*w22;
    float t10 = j11*w10 + j12*w20, t11 = j11*w11 + j12*w21, t12 = j11*w12 + j12*w22;

    // 2D Cov = T * Sigma * T^T + 0.3 * I (low-pass filter from EWA splatting)
    float ts00 = t00*s00 + t01*s01 + t02*s02;
    float ts01 = t00*s01 + t01*s11 + t02*s12;
    float ts02 = t00*s02 + t01*s12 + t02*s22;
    float ts10 = t10*s00 + t11*s01 + t12*s02;
    float ts11 = t10*s01 + t11*s11 + t12*s12;
    float ts12 = t10*s02 + t11*s12 + t12*s22;

    float c00 = ts00*t00 + ts01*t01 + ts02*t02 + 0.3f;
    float c01 = ts00*t10 + ts01*t11 + ts02*t12;
    float c11 = ts10*t10 + ts11*t11 + ts12*t12 + 0.3f;

    float det = c00 * c11 - c01 * c01;
    if (det <= 1e-6f) {
        out2d[i] = o;
        return;
    }

    float mid = 0.5f * (c00 + c11);
    float disc = sqrtf(fmaxf(0.01f, mid*mid - det));
    float lmax = mid + disc;
    float radius = ceilf(3.0f * sqrtf(lmax));
    if (radius > 256.0f || u + radius < 0 || u - radius >= W || v + radius < 0 || v - radius >= H) {
        out2d[i] = o;
        return;
    }

    float inv_det = 1.0f / det;
    o.u = u; o.v = v; o.depth = vz;
    o.conic_a =  c11 * inv_det;
    o.conic_b = -c01 * inv_det;
    o.conic_c =  c00 * inv_det;
    o.r = s.r; o.g = s.g; o.b = s.b; o.opacity = s.opacity;
    o.radius = radius;
    o.valid = 1;
    out2d[i] = o;
}

// Kernel 2: 16x16 Tiled Front-to-Back Alpha Compositing on RX 570 gfx803
__global__ void rasterize_tiles_kernel(
    const Splat2D* __restrict__ splats,
    const int* __restrict__ tile_ranges, // [num_tiles * 2]: start, end
    const int* __restrict__ tile_ids,
    uint8_t* __restrict__ out_rgb,
    int W, int H, int tiles_x
) {
    int tx = blockIdx.x, ty = blockIdx.y;
    int px = tx * 16 + threadIdx.x;
    int py = ty * 16 + threadIdx.y;
    int tile_idx = ty * tiles_x + tx;

    int start = tile_ranges[tile_idx * 2];
    int end   = tile_ranges[tile_idx * 2 + 1];

    bool inside = (px < W && py < H);
    float fx = (float)px + 0.5f;
    float fy = (float)py + 0.5f;

    float T = 1.0f;
    float cr = 0.0f, cg = 0.0f, cb = 0.0f;

    __shared__ Splat2D smem[256];
    int tid = threadIdx.y * 16 + threadIdx.x;

    for (int base = start; base < end; base += 256) {
        int count = min(256, end - base);
        if (tid < count) {
            smem[tid] = splats[tile_ids[base + tid]];
        }
        __syncthreads();

        if (inside && T > 0.001f) {
            for (int k = 0; k < count; ++k) {
                Splat2D g = smem[k];
                float dx = fx - g.u;
                float dy = fy - g.v;
                float power = -0.5f * (g.conic_a*dx*dx + 2.0f*g.conic_b*dx*dy + g.conic_c*dy*dy);
                if (power > 0.0f) continue;
                float alpha = fminf(0.99f, g.opacity * expf(power));
                if (alpha < 1.0f / 255.0f) continue;
                float w = alpha * T;
                cr += w * g.r;
                cg += w * g.g;
                cb += w * g.b;
                T *= (1.0f - alpha);
                if (T < 0.001f) break;
            }
        }
        __syncthreads();
    }

    if (inside) {
        int idx = (py * W + px) * 3;
        out_rgb[idx + 0] = (uint8_t)fminf(255.f, fmaxf(0.f, cr * 255.f));
        out_rgb[idx + 1] = (uint8_t)fminf(255.f, fmaxf(0.f, cg * 255.f));
        out_rgb[idx + 2] = (uint8_t)fminf(255.f, fmaxf(0.f, cb * 255.f));
    }
}

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <splats.bin> <W> <H> <out.ppm> [w2c 12 floats] [fx fy cx cy]\n", argv[0]);
        return 1;
    }
    std::ifstream fin(argv[1], std::ios::binary | std::ios::ate);
    size_t sz = fin.tellg();
    fin.seekg(0);
    int N = (int)(sz / sizeof(SplatIn));
    std::vector<SplatIn> h_in(N);
    fin.read((char*)h_in.data(), N * sizeof(SplatIn));

    int W = atoi(argv[2]), H = atoi(argv[3]);
    const char* out_ppm = argv[4];
    float w2c[12], intr[4];
    for (int i = 0; i < 12; ++i) w2c[i] = atof(argv[5 + i]);
    for (int i = 0; i < 4; ++i)  intr[i] = atof(argv[17 + i]);

    hipDeviceProp_t prop;
    hipGetDeviceProperties(&prop, 0);
    printf("[HIP gfx803 3DGS] Device: %s (%s, %d CUs) | N=%d splats | %dx%d\n",
           prop.name, prop.gcnArchName, prop.multiProcessorCount, N, W, H);

    SplatIn* d_in = nullptr;
    Splat2D* d_2d = nullptr;
    hipMalloc(&d_in, N * sizeof(SplatIn));
    hipMalloc(&d_2d, N * sizeof(Splat2D));
    hipMemcpy(d_in, h_in.data(), N * sizeof(SplatIn), hipMemcpyHostToDevice);

    hipEvent_t e0, e1, e2, e3;
    hipEventCreate(&e0); hipEventCreate(&e1); hipEventCreate(&e2); hipEventCreate(&e3);

    hipEventRecord(e0);
    int threads = 256, blocks = (N + threads - 1) / threads;
    hipLaunchKernelGGL(project_gaussians_kernel, dim3(blocks), dim3(threads), 0, 0,
        d_in, d_2d, N,
        w2c[0], w2c[1], w2c[2], w2c[3],
        w2c[4], w2c[5], w2c[6], w2c[7],
        w2c[8], w2c[9], w2c[10], w2c[11],
        intr[0], intr[1], intr[2], intr[3], W, H);
    hipEventRecord(e1);
    hipEventSynchronize(e1);
    float proj_ms = 0;
    hipEventElapsedTime(&proj_ms, e0, e1);

    std::vector<Splat2D> h_2d(N);
    hipMemcpy(h_2d.data(), d_2d, N * sizeof(Splat2D), hipMemcpyDeviceToHost);

    // Tile binning + front-to-back depth sort
    int tiles_x = (W + 15) / 16, tiles_y = (H + 15) / 16;
    int num_tiles = tiles_x * tiles_y;
    std::vector<std::vector<std::pair<float, int>>> bins(num_tiles);
    int n_vis = 0;
    for (int i = 0; i < N; ++i) {
        if (!h_2d[i].valid) continue;
        n_vis++;
        int x0 = std::max(0, (int)floorf((h_2d[i].u - h_2d[i].radius) / 16.f));
        int x1 = std::min(tiles_x - 1, (int)floorf((h_2d[i].u + h_2d[i].radius) / 16.f));
        int y0 = std::max(0, (int)floorf((h_2d[i].v - h_2d[i].radius) / 16.f));
        int y1 = std::min(tiles_y - 1, (int)floorf((h_2d[i].v + h_2d[i].radius) / 16.f));
        for (int ty = y0; ty <= y1; ++ty)
            for (int tx = x0; tx <= x1; ++tx)
                bins[ty * tiles_x + tx].push_back({h_2d[i].depth, i});
    }

    std::vector<int> h_ranges(num_tiles * 2, 0);
    std::vector<int> h_ids;
    h_ids.reserve(n_vis * 6);
    for (int t = 0; t < num_tiles; ++t) {
        auto& b = bins[t];
        std::sort(b.begin(), b.end(), [](const auto& a, const auto& c){ return a.first < c.first; });
        h_ranges[t * 2] = (int)h_ids.size();
        for (auto& kv : b) h_ids.push_back(kv.second);
        h_ranges[t * 2 + 1] = (int)h_ids.size();
    }

    int *d_ranges = nullptr, *d_ids = nullptr;
    uint8_t* d_rgb = nullptr;
    hipMalloc(&d_ranges, h_ranges.size() * sizeof(int));
    hipMalloc(&d_ids, std::max<size_t>(1, h_ids.size()) * sizeof(int));
    hipMalloc(&d_rgb, W * H * 3);
    hipMemcpy(d_ranges, h_ranges.data(), h_ranges.size() * sizeof(int), hipMemcpyHostToDevice);
    if (!h_ids.empty()) hipMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int), hipMemcpyHostToDevice);

    hipEventRecord(e2);
    hipLaunchKernelGGL(rasterize_tiles_kernel, dim3(tiles_x, tiles_y), dim3(16, 16), 0, 0,
        d_2d, d_ranges, d_ids, d_rgb, W, H, tiles_x);
    hipEventRecord(e3);
    hipEventSynchronize(e3);
    float rast_ms = 0;
    hipEventElapsedTime(&rast_ms, e2, e3);

    printf("[HIP gfx803 3DGS] Visible=%d/%d | Tile-Splat Pairs=%zu | Project=%.2f ms | Rasterize=%.2f ms (GPU total=%.2f ms, ~%.1f FPS)\n",
           n_vis, N, h_ids.size(), proj_ms, rast_ms, proj_ms + rast_ms, 1000.f / (proj_ms + rast_ms + 1e-4f));

    std::vector<uint8_t> h_rgb(W * H * 3);
    hipMemcpy(h_rgb.data(), d_rgb, W * H * 3, hipMemcpyDeviceToHost);

    std::ofstream fout(out_ppm, std::ios::binary);
    fout << "P6\n" << W << " " << H << "\n255\n";
    fout.write((char*)h_rgb.data(), h_rgb.size());
    fout.close();
    return 0;
}
