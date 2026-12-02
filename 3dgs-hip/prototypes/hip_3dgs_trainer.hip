// Native CUDA->ROCm HIP Differentiable 3D Gaussian Splatting Trainer for AMD Polaris (gfx803)
// Proves kernel-level porting of BOTH Forward AND Backward passes + GPU Adam optimizer
// directly onto RX 570 (gfx803, 32 CUs) with ZERO CUDA and ZERO PyTorch ROCm dependency.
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

struct SplatParam {
    float x, y, z;
    float r, g, b;     // logit space (sigmoid -> [0,1])
    float opacity;     // logit space
    float ls0, ls1, ls2; // log scale
    float q0, q1, q2, q3;
};

struct Splat2D {
    float u, v, depth;
    float ca, cb, cc;  // inverse 2D covariance (conic)
    float r, g, b, op; // activated [0,1]
    float radius;
    int valid;
};

struct SplatGrad {
    float dr, dg, db, dop;
    float dca, dcb, dcc;
    float du, dv;
};

__device__ __forceinline__ float sigmoidf_dev(float x) {
    return 1.0f / (1.0f + expf(-fminf(fmaxf(x, -15.f), 15.f)));
}

__device__ __forceinline__ void quat_to_mat3(float w, float x, float y, float z, float R[9]) {
    float n = rsqrtf(w*w + x*x + y*y + z*z + 1e-12f);
    w *= n; x *= n; y *= n; z *= n;
    R[0] = 1.f - 2.f*(y*y + z*z); R[1] = 2.f*(x*y - w*z);       R[2] = 2.f*(x*z + w*y);
    R[3] = 2.f*(x*y + w*z);       R[4] = 1.f - 2.f*(x*x + z*z); R[5] = 2.f*(y*z - w*x);
    R[6] = 2.f*(x*z - w*y);       R[7] = 2.f*(y*z + w*x);       R[8] = 1.f - 2.f*(x*x + y*y);
}

// Kernel 1: Forward EWA 3D -> 2D projection
__global__ void project_fwd_kernel(
    const SplatParam* __restrict__ params, Splat2D* __restrict__ out2d, int N,
    float w00, float w01, float w02, float tx,
    float w10, float w11, float w12, float ty,
    float w20, float w21, float w22, float tz,
    float fx, float fy, float cx, float cy, int W, int H
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    SplatParam s = params[i];
    Splat2D o; o.valid = 0;

    float vx = w00*s.x + w01*s.y + w02*s.z + tx;
    float vy = w10*s.x + w11*s.y + w12*s.z + ty;
    float vz = w20*s.x + w21*s.y + w22*s.z + tz;
    if (vz <= 0.08f) { out2d[i] = o; return; }

    float op = sigmoidf_dev(s.opacity);
    if (op < 0.005f) { out2d[i] = o; return; }

    float inv_z = 1.0f / vz;
    float u = fx * vx * inv_z + cx;
    float v = fy * vy * inv_z + cy;

    float R[9];
    quat_to_mat3(s.q0, s.q1, s.q2, s.q3, R);
    float s0 = expf(fminf(fmaxf(s.ls0, -10.f), 1.5f));
    float s1 = expf(fminf(fmaxf(s.ls1, -10.f), 1.5f));
    float s2 = expf(fminf(fmaxf(s.ls2, -10.f), 1.5f));

    float M[9];
    M[0] = R[0]*s0; M[1] = R[1]*s1; M[2] = R[2]*s2;
    M[3] = R[3]*s0; M[4] = R[4]*s1; M[5] = R[5]*s2;
    M[6] = R[6]*s0; M[7] = R[7]*s1; M[8] = R[8]*s2;

    float Sig[6];
    Sig[0] = M[0]*M[0] + M[1]*M[1] + M[2]*M[2];
    Sig[1] = M[0]*M[3] + M[1]*M[4] + M[2]*M[5];
    Sig[2] = M[0]*M[6] + M[1]*M[7] + M[2]*M[8];
    Sig[3] = M[3]*M[3] + M[4]*M[4] + M[5]*M[5];
    Sig[4] = M[3]*M[6] + M[4]*M[7] + M[5]*M[8];
    Sig[5] = M[6]*M[6] + M[7]*M[7] + M[8]*M[8];

    float j00 = fx * inv_z, j02 = -fx * vx * inv_z * inv_z;
    float j11 = fy * inv_z, j12 = -fy * vy * inv_z * inv_z;

    float t00 = j00*w00 + j02*w20, t01 = j00*w01 + j02*w21, t02 = j00*w02 + j02*w22;
    float t10 = j11*w10 + j12*w20, t11 = j11*w11 + j12*w21, t12 = j11*w12 + j12*w22;

    float q00 = t00*Sig[0] + t01*Sig[1] + t02*Sig[2];
    float q01 = t00*Sig[1] + t01*Sig[3] + t02*Sig[4];
    float q02 = t00*Sig[2] + t01*Sig[4] + t02*Sig[5];
    float q10 = t10*Sig[0] + t11*Sig[1] + t12*Sig[2];
    float q11 = t10*Sig[1] + t11*Sig[3] + t12*Sig[4];
    float q12 = t10*Sig[2] + t11*Sig[4] + t12*Sig[5];

    float c00 = q00*t00 + q01*t01 + q02*t02 + 0.3f;
    float c01 = q00*t10 + q01*t11 + q02*t12;
    float c11 = q10*t10 + q11*t11 + q12*t12 + 0.3f;

    float det = c00*c11 - c01*c01;
    if (det <= 1e-6f) { out2d[i] = o; return; }
    float inv_det = 1.0f / det;

    float mid = 0.5f * (c00 + c11);
    float disc = fmaxf(0.1f, mid*mid - det);
    float lam = mid + sqrtf(disc);
    float rad = ceilf(3.0f * sqrtf(lam));
    if (rad > 128.f) rad = 128.f;
    if (u + rad < 0.f || u - rad >= W || v + rad < 0.f || v - rad >= H) { out2d[i] = o; return; }

    o.u = u; o.v = v; o.depth = vz;
    o.ca = c11 * inv_det;
    o.cb = -c01 * inv_det;
    o.cc = c00 * inv_det;
    o.r = sigmoidf_dev(s.r);
    o.g = sigmoidf_dev(s.g);
    o.b = sigmoidf_dev(s.b);
    o.op = op;
    o.radius = rad;
    o.valid = 1;
    out2d[i] = o;
}

// Kernel 2: 16x16 tiled forward rasterizer (stores final T and n_contrib for exact backward pass)
__global__ void rasterize_fwd_kernel(
    const Splat2D* __restrict__ splats2d,
    const int* __restrict__ tile_offsets,
    const int* __restrict__ tile_indices,
    float* __restrict__ out_rgb,
    float* __restrict__ out_final_T,
    int* __restrict__ out_n_contrib,
    int W, int H, int tiles_x
) {
    int px = blockIdx.x * 16 + threadIdx.x;
    int py = blockIdx.y * 16 + threadIdx.y;
    if (px >= W || py >= H) return;

    int tid = blockIdx.y * tiles_x + blockIdx.x;
    int start = tile_offsets[tid];
    int end   = tile_offsets[tid + 1];

    float fx = (float)px + 0.5f, fy = (float)py + 0.5f;
    float T = 1.0f, cr = 0.f, cg = 0.f, cb = 0.f;
    int last_k = 0;

    for (int k = start; k < end; ++k) {
        int idx = tile_indices[k];
        Splat2D s = splats2d[idx];
        float dx = fx - s.u, dy = fy - s.v;
        float power = -0.5f * (s.ca*dx*dx + 2.f*s.cb*dx*dy + s.cc*dy*dy);
        if (power > 0.f || power < -9.f) continue;
        float alpha = fminf(0.99f, s.op * expf(power));
        if (alpha < (1.f / 255.f)) continue;
        float w = alpha * T;
        cr += w * s.r;
        cg += w * s.g;
        cb += w * s.b;
        T *= (1.f - alpha);
        last_k = k - start + 1;
        if (T < 0.0005f) break;
    }

    int pid = py * W + px;
    out_rgb[pid*3 + 0] = cr;
    out_rgb[pid*3 + 1] = cg;
    out_rgb[pid*3 + 2] = cb;
    out_final_T[pid]   = T;
    out_n_contrib[pid] = last_k;
}

// Kernel 3: Exact Kerbl et al. / diff-gaussian-rasterization Backward Kernel on RX 570 gfx803!
// Walks Gaussians back-to-front per pixel, computes exact analytical gradients for
// RGB, opacity, 2D mean (u,v), and inverse conic (ca,cb,cc), and accumulates via atomicAdd.
__global__ void rasterize_bwd_kernel(
    const Splat2D* __restrict__ splats2d,
    const int* __restrict__ tile_offsets,
    const int* __restrict__ tile_indices,
    const float* __restrict__ out_rgb,
    const float* __restrict__ gt_rgb,
    const float* __restrict__ final_T_buf,
    const int* __restrict__ n_contrib_buf,
    SplatGrad* __restrict__ grads,
    float* __restrict__ loss_accum,
    int W, int H, int tiles_x
) {
    int px = blockIdx.x * 16 + threadIdx.x;
    int py = blockIdx.y * 16 + threadIdx.y;
    if (px >= W || py >= H) return;

    int pid = py * W + px;
    float inv_npix = 1.0f / (float)(W * H * 3);

    float dr_pix = out_rgb[pid*3+0] - gt_rgb[pid*3+0];
    float dg_pix = out_rgb[pid*3+1] - gt_rgb[pid*3+1];
    float db_pix = out_rgb[pid*3+2] - gt_rgb[pid*3+2];
    float pix_mse = (dr_pix*dr_pix + dg_pix*dg_pix + db_pix*db_pix) * inv_npix;
    atomicAdd(loss_accum, pix_mse);

    // dL/dC for MSE loss
    float dL_dR = 2.0f * dr_pix * inv_npix;
    float dL_dG = 2.0f * dg_pix * inv_npix;
    float dL_dB = 2.0f * db_pix * inv_npix;

    int tid = blockIdx.y * tiles_x + blockIdx.x;
    int start = tile_offsets[tid];
    int last_k = n_contrib_buf[pid];
    if (last_k <= 0) return;

    float T = final_T_buf[pid];
    float accum_r = 0.f, accum_g = 0.f, accum_b = 0.f;
    float fx = (float)px + 0.5f, fy = (float)py + 0.5f;

    for (int k = start + last_k - 1; k >= start; --k) {
        int idx = tile_indices[k];
        Splat2D s = splats2d[idx];
        float dx = fx - s.u, dy = fy - s.v;
        float power = -0.5f * (s.ca*dx*dx + 2.f*s.cb*dx*dy + s.cc*dy*dy);
        if (power > 0.f || power < -9.f) continue;
        float G = expf(power);
        float alpha = fminf(0.99f, s.op * G);
        if (alpha < (1.f / 255.f)) continue;

        // Recover T_before = T_after / (1 - alpha)
        T = T / fmaxf(1.f - alpha, 1e-4f);
        float w = alpha * T;

        // Gradients wrt RGB
        atomicAdd(&grads[idx].dr, w * dL_dR);
        atomicAdd(&grads[idx].dg, w * dL_dG);
        atomicAdd(&grads[idx].db, w * dL_dB);

        // Gradient wrt alpha: dL/dalpha = T * dot(dL/dC, c_i - accum_behind)
        float dL_dalpha = T * (
            dL_dR * (s.r - accum_r) +
            dL_dG * (s.g - accum_g) +
            dL_dB * (s.b - accum_b)
        );
        // Gradient wrt opacity & Gaussian power
        atomicAdd(&grads[idx].dop, dL_dalpha * G);

        float dL_dpower = dL_dalpha * alpha;
        // dpower/du = ca*dx + cb*dy, dpower/dv = cb*dx + cc*dy
        atomicAdd(&grads[idx].du,  dL_dpower * (s.ca*dx + s.cb*dy));
        atomicAdd(&grads[idx].dv,  dL_dpower * (s.cb*dx + s.cc*dy));
        // dpower/dconic
        atomicAdd(&grads[idx].dca, -0.5f * dL_dpower * dx * dx);
        atomicAdd(&grads[idx].dcb, -1.0f * dL_dpower * dx * dy);
        atomicAdd(&grads[idx].dcc, -0.5f * dL_dpower * dy * dy);

        // Update suffix color accumulation
        accum_r = alpha * s.r + (1.f - alpha) * accum_r;
        accum_g = alpha * s.g + (1.f - alpha) * accum_g;
        accum_b = alpha * s.b + (1.f - alpha) * accum_b;
    }
}

// Kernel 4: GPU Adam Optimizer directly updating 3DGS parameters on RX 570 gfx803
__global__ void adam_step_kernel(
    SplatParam* __restrict__ p,
    const Splat2D* __restrict__ s2d,
    const SplatGrad* __restrict__ g,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    int N, int step, float lr_color, float lr_op, float lr_scale
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N || !s2d[i].valid) return;

    float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float bc1 = 1.f - powf(b1, (float)step);
    float bc2 = 1.f - powf(b2, (float)step);

    // Chain rule through sigmoid: d(sigmoid)/dx = y*(1-y)
    float gr = g[i].dr * s2d[i].r * (1.f - s2d[i].r);
    float gg = g[i].dg * s2d[i].g * (1.f - s2d[i].g);
    float gb = g[i].db * s2d[i].b * (1.f - s2d[i].b);
    float go = g[i].dop * s2d[i].op * (1.f - s2d[i].op);
    // Isotropic log-scale gradient proxy from trace(conic * dconic): d(conic)/d(log s) = -2 * conic
    float gs = -2.0f * (s2d[i].ca * g[i].dca + 2.f * s2d[i].cb * g[i].dcb + s2d[i].cc * g[i].dcc);
    gs = fminf(fmaxf(gs, -1.f), 1.f);

    float grads_arr[5] = {gr, gg, gb, go, gs};
    float lrs[5]       = {lr_color, lr_color, lr_color, lr_op, lr_scale};
    float* ptrs[5]     = {&p[i].r, &p[i].g, &p[i].b, &p[i].opacity, nullptr};

    for (int k = 0; k < 5; ++k) {
        int slot = i * 5 + k;
        float m = b1 * m_buf[slot] + (1.f - b1) * grads_arr[k];
        float v = b2 * v_buf[slot] + (1.f - b2) * grads_arr[k] * grads_arr[k];
        m_buf[slot] = m;
        v_buf[slot] = v;
        float upd = lrs[k] * (m / bc1) / (sqrtf(v / bc2) + eps);
        if (k < 4) {
            *ptrs[k] = fminf(fmaxf(*ptrs[k] - upd, -10.f), 10.f);
        } else {
            p[i].ls0 = fminf(fmaxf(p[i].ls0 - upd, -9.f), 0.5f);
            p[i].ls1 = fminf(fmaxf(p[i].ls1 - upd, -9.f), 0.5f);
            p[i].ls2 = fminf(fmaxf(p[i].ls2 - upd, -9.f), 0.5f);
        }
    }
}

static void save_ppm(const char* path, const std::vector<float>& rgb, int W, int H) {
    std::ofstream f(path, std::ios::binary);
    f << "P6\n" << W << " " << H << "\n255\n";
    std::vector<uint8_t> out(W * H * 3);
    for (size_t i = 0; i < out.size(); ++i)
        out[i] = (uint8_t)std::round(std::min(1.f, std::max(0.f, rgb[i])) * 255.f);
    f.write((const char*)out.data(), out.size());
}

int main(int argc, char** argv) {
    if (argc < 22) {
        fprintf(stderr, "Usage: %s <init_splats.bin> <gt.ppm> <iters> <out_before.ppm> <out_after.ppm> <w2c 12> <fx fy cx cy>\n", argv[0]);
        return 1;
    }
    // Load init splats (14 floats each: xyz, r,g,b in [0,1], op in [0,1], s0,s1,s2 linear, q0..3)
    std::ifstream fin(argv[1], std::ios::binary | std::ios::ate);
    size_t nbytes = fin.tellg(); fin.seekg(0);
    int N = (int)(nbytes / (14 * sizeof(float)));
    std::vector<float> raw(N * 14);
    fin.read((char*)raw.data(), nbytes);

    auto logit = [](float p) {
        p = std::min(0.995f, std::max(0.005f, p));
        return std::log(p / (1.f - p));
    };
    std::vector<SplatParam> h_params(N);
    for (int i = 0; i < N; ++i) {
        const float* a = &raw[i * 14];
        h_params[i] = {
            a[0], a[1], a[2],
            logit(a[3]), logit(a[4]), logit(a[5]),
            logit(a[6]),
            std::log(std::max(1e-5f, a[7])),
            std::log(std::max(1e-5f, a[8])),
            std::log(std::max(1e-5f, a[9])),
            a[10], a[11], a[12], a[13]
        };
    }

    // Load ground-truth PPM
    std::ifstream gtf(argv[2], std::ios::binary);
    std::string magic; int W, H, maxv;
    gtf >> magic >> W >> H >> maxv; gtf.get();
    std::vector<uint8_t> gt_u8(W * H * 3);
    gtf.read((char*)gt_u8.data(), gt_u8.size());
    std::vector<float> h_gt(W * H * 3);
    for (size_t i = 0; i < h_gt.size(); ++i) h_gt[i] = gt_u8[i] / 255.f;

    int iters = atoi(argv[3]);
    const char* out_before = argv[4];
    const char* out_after  = argv[5];
    float w2c[12], intr[4];
    for (int i = 0; i < 12; ++i) w2c[i] = atof(argv[6 + i]);
    for (int i = 0; i < 4; ++i)  intr[i] = atof(argv[18 + i]);

    hipDeviceProp_t prop; hipGetDeviceProperties(&prop, 0);
    printf("[HIP gfx803 Trainer] Device: %s (%s, %d CUs) | N=%d splats | %dx%d | %d iters\n",
           prop.name, prop.gcnArchName, prop.multiProcessorCount, N, W, H, iters);

    int tiles_x = (W + 15) / 16, tiles_y = (H + 15) / 16, num_tiles = tiles_x * tiles_y;
    SplatParam* d_params; Splat2D* d_s2d; SplatGrad* d_grads;
    float *d_rgb, *d_gt, *d_final_T, *d_loss, *d_m, *d_v;
    int *d_n_contrib, *d_offsets = nullptr, *d_indices = nullptr;
    size_t cap_indices = 0;

    hipMalloc(&d_params, N * sizeof(SplatParam));
    hipMalloc(&d_s2d, N * sizeof(Splat2D));
    hipMalloc(&d_grads, N * sizeof(SplatGrad));
    hipMalloc(&d_rgb, W * H * 3 * sizeof(float));
    hipMalloc(&d_gt,  W * H * 3 * sizeof(float));
    hipMalloc(&d_final_T, W * H * sizeof(float));
    hipMalloc(&d_n_contrib, W * H * sizeof(int));
    hipMalloc(&d_loss, sizeof(float));
    hipMalloc(&d_m, (size_t)N * 5 * sizeof(float));
    hipMalloc(&d_v, (size_t)N * 5 * sizeof(float));
    hipMalloc(&d_offsets, (num_tiles + 1) * sizeof(int));

    hipMemcpy(d_params, h_params.data(), N * sizeof(SplatParam), hipMemcpyHostToDevice);
    hipMemcpy(d_gt, h_gt.data(), W * H * 3 * sizeof(float), hipMemcpyHostToDevice);
    hipMemset(d_m, 0, (size_t)N * 5 * sizeof(float));
    hipMemset(d_v, 0, (size_t)N * 5 * sizeof(float));

    std::vector<Splat2D> h_s2d(N);
    std::vector<float> h_rgb(W * H * 3);
    hipEvent_t t0, t1; hipEventCreate(&t0); hipEventCreate(&t1);
    float total_gpu_ms = 0.f;

    dim3 grid2d(tiles_x, tiles_y), block2d(16, 16);
    int blk1d = 256, grd1d = (N + blk1d - 1) / blk1d;

    for (int step = 1; step <= iters; ++step) {
        hipEventRecord(t0);
        hipLaunchKernelGGL(project_fwd_kernel, dim3(grd1d), dim3(blk1d), 0, 0,
            d_params, d_s2d, N,
            w2c[0],w2c[1],w2c[2],w2c[3], w2c[4],w2c[5],w2c[6],w2c[7], w2c[8],w2c[9],w2c[10],w2c[11],
            intr[0],intr[1],intr[2],intr[3], W, H);
        hipMemcpy(h_s2d.data(), d_s2d, N * sizeof(Splat2D), hipMemcpyDeviceToHost);

        std::vector<int> vis; vis.reserve(N);
        for (int i = 0; i < N; ++i) if (h_s2d[i].valid) vis.push_back(i);
        std::sort(vis.begin(), vis.end(), [&](int a, int b){ return h_s2d[a].depth < h_s2d[b].depth; });

        std::vector<int> counts(num_tiles, 0);
        for (int idx : vis) {
            const Splat2D& s = h_s2d[idx];
            int x0 = std::max(0, (int)std::floor((s.u - s.radius) / 16.f));
            int x1 = std::min(tiles_x - 1, (int)std::floor((s.u + s.radius) / 16.f));
            int y0 = std::max(0, (int)std::floor((s.v - s.radius) / 16.f));
            int y1 = std::min(tiles_y - 1, (int)std::floor((s.v + s.radius) / 16.f));
            for (int ty = y0; ty <= y1; ++ty)
                for (int tx = x0; tx <= x1; ++tx) counts[ty * tiles_x + tx]++;
        }
        std::vector<int> offsets(num_tiles + 1, 0);
        for (int t = 0; t < num_tiles; ++t) offsets[t+1] = offsets[t] + counts[t];
        std::vector<int> cursor = offsets;
        std::vector<int> indices(offsets[num_tiles]);
        for (int idx : vis) {
            const Splat2D& s = h_s2d[idx];
            int x0 = std::max(0, (int)std::floor((s.u - s.radius) / 16.f));
            int x1 = std::min(tiles_x - 1, (int)std::floor((s.u + s.radius) / 16.f));
            int y0 = std::max(0, (int)std::floor((s.v - s.radius) / 16.f));
            int y1 = std::min(tiles_y - 1, (int)std::floor((s.v + s.radius) / 16.f));
            for (int ty = y0; ty <= y1; ++ty)
                for (int tx = x0; tx <= x1; ++tx) indices[cursor[ty*tiles_x+tx]++] = idx;
        }
        if (indices.size() > cap_indices) {
            if (d_indices) hipFree(d_indices);
            cap_indices = indices.size() + 65536;
            hipMalloc(&d_indices, cap_indices * sizeof(int));
        }
        hipMemcpy(d_offsets, offsets.data(), (num_tiles + 1) * sizeof(int), hipMemcpyHostToDevice);
        hipMemcpy(d_indices, indices.data(), indices.size() * sizeof(int), hipMemcpyHostToDevice);

        hipMemset(d_grads, 0, N * sizeof(SplatGrad));
        hipMemset(d_loss, 0, sizeof(float));

        hipLaunchKernelGGL(rasterize_fwd_kernel, grid2d, block2d, 0, 0,
            d_s2d, d_offsets, d_indices, d_rgb, d_final_T, d_n_contrib, W, H, tiles_x);

        if (step == 1) {
            hipMemcpy(h_rgb.data(), d_rgb, W * H * 3 * sizeof(float), hipMemcpyDeviceToHost);
            save_ppm(out_before, h_rgb, W, H);
        }

        hipLaunchKernelGGL(rasterize_bwd_kernel, grid2d, block2d, 0, 0,
            d_s2d, d_offsets, d_indices, d_rgb, d_gt, d_final_T, d_n_contrib, d_grads, d_loss, W, H, tiles_x);

        hipLaunchKernelGGL(adam_step_kernel, dim3(grd1d), dim3(blk1d), 0, 0,
            d_params, d_s2d, d_grads, d_m, d_v, N, step, 0.08f, 0.06f, 0.015f);

        hipEventRecord(t1); hipEventSynchronize(t1);
        float ms = 0.f; hipEventElapsedTime(&ms, t0, t1);
        total_gpu_ms += ms;

        if (step == 1 || step == 25 || step == 50 || step == 100 || step == iters) {
            float mse = 0.f; hipMemcpy(&mse, d_loss, sizeof(float), hipMemcpyDeviceToHost);
            float psnr = -10.f * std::log10(std::max(1e-8f, mse));
            printf("  Step %3d/%d | MSE=%.6f | PSNR=%.2f dB | step=%.2f ms (%.1f it/s)\n",
                   step, iters, mse, psnr, ms, 1000.f / std::max(0.01f, ms));
        }
    }

    hipMemcpy(h_rgb.data(), d_rgb, W * H * 3 * sizeof(float), hipMemcpyDeviceToHost);
    save_ppm(out_after, h_rgb, W, H);
    printf("[HIP gfx803 Trainer] DONE %d steps in %.2f s (avg %.2f ms/iter = %.1f it/s on RX 570)\n",
           iters, total_gpu_ms / 1000.f, total_gpu_ms / iters, 1000.f / (total_gpu_ms / iters));
    return 0;
}
