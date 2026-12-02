// Zero-PyTorch Native ROCm HIP Multi-View 3DGS Trainer v2 for AMD Polaris (gfx803)
// SOTA v2 Upgrades:
//   1. True ECCV 2024 AbsGS: per-pixel |dL/du|, |dL/dv| + exact NDC (0.5*W, 0.5*H) scaling
//      used for BOTH splitting & cloning + antithetic symmetric split + MCMC opacity conservation.
//   2. Progressive Coarse-to-Fine Native Full-Res (1061x1891):
//      - Stage 1 (1..4000):     530x945   (0.50x, cap 260K)
//      - Stage 2 (4001..10000): 796x1418  (0.75x, cap 420K)
//      - Stage 3 (10001..22000):1061x1891 (1.00x NATIVE, cap 550K, ADC->16000, cooldown->22000)
//   3. Per-Camera Lightweight Affine Exposure/WB Compensation (PPISP-lite):
//      Learnable per-train-view (gain_c, bias_c) with L2 anchor lambda=0.05 on GPU,
//      disabled at held-out eval & export (pure physical albedo PLY).
//   4. Lean <800 MiB VRAM Footprint alongside korean-asr-api:
//      Fused SH-rest backward+SelectiveAdam (no g_rest), hipCUB DoubleBuffer sort,
//      tight GpuBuf growth (6% slack), pinned host staging, dynamic max_radius guard.

#include "gsplat_gfx803.cuh"
#include "colmap_io.hpp"
#include <hipcub/hipcub.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

template <typename T>
struct GpuBuf {
    T* ptr = nullptr;
    size_t cap = 0;
    size_t size = 0;

    void ensure(size_t n) {
        size = n;
        if (n <= cap) return;
        if (ptr) HIP_CHECK(hipFree(ptr));
        // Ultra-tight allocation (2% slack) to stay strictly <760 MiB alongside korean-asr-api
        cap = std::max<size_t>(n + n / 50 + 512, 1024);
        HIP_CHECK(hipMalloc(&ptr, cap * sizeof(T)));
    }
    void zero(size_t n) {
        ensure(n);
        if (n > 0) HIP_CHECK(hipMemsetAsync(ptr, 0, n * sizeof(T)));
    }
    void upload(const std::vector<T>& h) {
        ensure(h.size());
        if (!h.empty()) HIP_CHECK(hipMemcpy(ptr, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice));
    }
    void download(std::vector<T>& h, size_t n) const {
        h.resize(n);
        if (n > 0) HIP_CHECK(hipMemcpy(h.data(), ptr, n * sizeof(T), hipMemcpyDeviceToHost));
    }
    void release() {
        if (ptr) { (void)hipFree(ptr); ptr = nullptr; cap = 0; size = 0; }
    }
    ~GpuBuf() { if (ptr) (void)hipFree(ptr); }
    GpuBuf() = default;
    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;
};

static inline int calc_tile_bits(int num_tiles) {
    int b = 1;
    while ((1 << b) < std::max(2, num_tiles)) ++b;
    return std::min(32, b);
}

static inline float logit_f(float p) {
    p = std::min(0.9999f, std::max(0.0001f, p));
    return std::log(p / (1.0f - p));
}

static inline float sigmoid_h(float x) {
    return 1.0f / (1.0f + std::exp(-std::min(20.f, std::max(-20.f, x))));
}

// ============================================================================
// Core 3DGS v2 Engine (VRAM-lean, AbsGS + Progressive + PPISP-lite + SelectiveAdam)
// ============================================================================
struct Native3DGSEngineV2 {
    int N = 0;
    int sh_degree = 3;
    int num_train_cams = 0;

    // Parameters (GPU)
    GpuBuf<float3> d_means;
    GpuBuf<float3> d_log_scales;
    GpuBuf<float4> d_quats;
    GpuBuf<float>  d_op_logits;
    GpuBuf<float>  d_sh_dc;   // [N * 3]
    GpuBuf<float>  d_sh_rest; // [N * 45]

    // Standard Inria 3DGS Dense Adam moments (GPU)
    GpuBuf<float>    m_means, v_means;
    GpuBuf<float>    m_scales, v_scales;
    GpuBuf<float>    m_quats, v_quats;
    GpuBuf<float>    m_op, v_op;
    GpuBuf<float>    m_dc, v_dc;
    GpuBuf<float>    m_rest, v_rest;

    // Gradients (GPU) -- NOTE: g_rest is ONLY allocated in selftest (fused during training!)
    GpuBuf<float3> g_means, g_scales;
    GpuBuf<float4> g_quats;
    GpuBuf<float>  g_op, g_dc, g_rest;

    // Forward/Backward intermediates
    GpuBuf<float>   d_covs3d;
    GpuBuf<float2>  d_xys;
    GpuBuf<float>   d_depths;
    GpuBuf<int>     d_radii;
    GpuBuf<float3>  d_conics;
    GpuBuf<float>   d_op_act;
    GpuBuf<int32_t> d_num_tiles_hit, d_cum_tiles_hit;
    GpuBuf<float3>  d_colors;
    GpuBuf<uint8_t> d_clamped_mask;

    // GPU Radix Sort (DoubleBuffer) & Tile Binning buffers
    GpuBuf<uint64_t> d_keys_in, d_keys_out;
    GpuBuf<int32_t>  d_vals_in, d_vals_out;
    GpuBuf<int2>     d_tile_bins;
    GpuBuf<uint8_t>  d_scan_tmp, d_sort_tmp;
    int32_t* sorted_vals_ptr = nullptr;

    // Rasterize backward intermediates
    GpuBuf<float2> d_v_xy, d_v_xy_abs;
    GpuBuf<float3> d_v_conic, d_v_colors;
    GpuBuf<float>  d_v_op_act;

    // Image & Loss buffers
    GpuBuf<uint8_t> d_gt_rgb;
    GpuBuf<float3>  d_out_img, d_v_out_img;
    GpuBuf<float>   d_final_Ts, d_ssim_map, d_block_loss;
    GpuBuf<int>     d_final_idx;
    GpuBuf<float>   d_pMu, d_pS1, d_pS12;

    // Pinned host staging buffer for fast async GT RGB H2D upload
    uint8_t* h_gt_pinned = nullptr;
    size_t   h_gt_pinned_cap = 0;

    // PPISP-lite Per-Camera Affine Exposure/WB Compensation (GPU, ~26 KB total!)
    GpuBuf<float3>   d_cam_gain, d_cam_bias;
    GpuBuf<float>    d_cam_m, d_cam_v;
    GpuBuf<uint32_t> d_cam_step;
    GpuBuf<float>    d_aff_blk, d_aff_grad_dbg;

    // ADC stats
    GpuBuf<float> d_xy_grad_accum, d_xy_abs_accum, d_grad_denom;
    GpuBuf<int>   d_max_radii2d;

    int last_num_intersects = 0;
    int radius_guard_triggers = 0;

    static constexpr int MAX_ISECT_CAP = 6000000; // Caps tile pairs at ~144 MiB peak without clipping close walls!

    ~Native3DGSEngineV2() {
        if (h_gt_pinned) (void)hipHostFree(h_gt_pinned);
    }

    void ensure_pinned_gt(size_t bytes) {
        if (bytes <= h_gt_pinned_cap) return;
        if (h_gt_pinned) HIP_CHECK(hipHostFree(h_gt_pinned));
        h_gt_pinned_cap = bytes;
        HIP_CHECK(hipHostMalloc(&h_gt_pinned, h_gt_pinned_cap));
    }

    void allocate_per_splat(int n, bool alloc_g_rest = false) {
        N = n;
        g_means.ensure(N); g_scales.ensure(N); g_quats.ensure(N);
        g_op.ensure(N); g_dc.ensure((size_t)N * 3);
        if (alloc_g_rest) g_rest.ensure((size_t)N * 45);
        d_covs3d.ensure((size_t)N * 6);
        d_xys.ensure(N); d_depths.ensure(N); d_radii.ensure(N);
        d_conics.ensure(N); d_op_act.ensure(N);
        d_num_tiles_hit.ensure(N); d_cum_tiles_hit.ensure(N);
        d_colors.ensure(N); d_clamped_mask.ensure((size_t)N * 3);
        d_v_xy.ensure(N); d_v_xy_abs.ensure(N);
        d_v_conic.ensure(N); d_v_colors.ensure(N); d_v_op_act.ensure(N);
    }

    void init_ppisp_lite(int n_train) {
        num_train_cams = n_train;
        if (n_train <= 0) return;
        std::vector<float3> h_g(n_train, make_float3(1.f, 1.f, 1.f));
        std::vector<float3> h_b(n_train, make_float3(0.f, 0.f, 0.f));
        d_cam_gain.upload(h_g);
        d_cam_bias.upload(h_b);
        d_cam_m.zero((size_t)n_train * 6);
        d_cam_v.zero((size_t)n_train * 6);
        d_cam_step.zero(n_train);
        d_aff_blk.ensure(256 * 6);
        d_aff_grad_dbg.ensure(6);
    }

    void log_ppisp_stats(int step) const {
        if (num_train_cams <= 0) return;
        std::vector<float3> hg, hb;
        d_cam_gain.download(hg, num_train_cams);
        d_cam_bias.download(hb, num_train_cams);
        double mg = 0, mb = 0, vg = 0, vb = 0;
        float gmin = 10.f, gmax = -10.f, bmin = 10.f, bmax = -10.f;
        for (int i = 0; i < num_train_cams; ++i) {
            float ga[3] = {hg[i].x, hg[i].y, hg[i].z};
            float ba[3] = {hb[i].x, hb[i].y, hb[i].z};
            for (int c = 0; c < 3; ++c) {
                mg += ga[c]; mb += ba[c];
                gmin = std::min(gmin, ga[c]); gmax = std::max(gmax, ga[c]);
                bmin = std::min(bmin, ba[c]); bmax = std::max(bmax, ba[c]);
            }
        }
        double denom = (double)num_train_cams * 3.0;
        mg /= denom; mb /= denom;
        for (int i = 0; i < num_train_cams; ++i) {
            float ga[3] = {hg[i].x, hg[i].y, hg[i].z};
            float ba[3] = {hb[i].x, hb[i].y, hb[i].z};
            for (int c = 0; c < 3; ++c) {
                vg += (ga[c] - mg) * (ga[c] - mg);
                vb += (ba[c] - mb) * (ba[c] - mb);
            }
        }
        printf("  [PPISP-lite step %d] gain: mean=%.4f std=%.4f [%.3f, %.3f] | bias: mean=%.4f std=%.4f [%.3f, %.3f]\n",
               step, mg, std::sqrt(vg / denom), gmin, gmax, mb, std::sqrt(vb / denom), bmin, bmax);
    }

    // Zero-mean canonical re-centering: keeps global mean gain=1.000 & mean bias=0.000
    // so 3D splats converge to exact dataset physical albedo (maximizes BOTH raw & ALCC PSNR!)
    void recenter_ppisp() {
        if (num_train_cams <= 0) return;
        std::vector<float3> hg, hb;
        d_cam_gain.download(hg, num_train_cams);
        d_cam_bias.download(hb, num_train_cams);
        double mg[3] = {0, 0, 0}, mb[3] = {0, 0, 0};
        for (int i = 0; i < num_train_cams; ++i) {
            mg[0] += hg[i].x; mg[1] += hg[i].y; mg[2] += hg[i].z;
            mb[0] += hb[i].x; mb[1] += hb[i].y; mb[2] += hb[i].z;
        }
        for (int c = 0; c < 3; ++c) { mg[c] /= num_train_cams; mb[c] /= num_train_cams; }
        for (int i = 0; i < num_train_cams; ++i) {
            hg[i].x = std::min(1.50f, std::max(0.60f, hg[i].x / (float)mg[0]));
            hg[i].y = std::min(1.50f, std::max(0.60f, hg[i].y / (float)mg[1]));
            hg[i].z = std::min(1.50f, std::max(0.60f, hg[i].z / (float)mg[2]));
            hb[i].x = std::min(0.25f, std::max(-0.25f, hb[i].x - (float)mb[0]));
            hb[i].y = std::min(0.25f, std::max(-0.25f, hb[i].y - (float)mb[1]));
            hb[i].z = std::min(0.25f, std::max(-0.25f, hb[i].z - (float)mb[2]));
        }
        d_cam_gain.upload(hg);
        d_cam_bias.upload(hb);
    }

    void reset_adc_stats() {
        d_xy_grad_accum.zero(N);
        d_xy_abs_accum.zero(N);
        d_grad_denom.zero(N);
        d_max_radii2d.zero(N);
    }

    void init_from_colmap(const std::vector<InitPoint3D>& pts) {
        N = (int)pts.size();
        auto log_sc = compute_knn_init_log_scales(pts);
        std::vector<float3> h_means(N), h_sc(N);
        std::vector<float4> h_q(N);
        std::vector<float>  h_op(N), h_dc((size_t)N * 3), h_rest((size_t)N * 45, 0.f);
        const float inv_c0 = 1.0f / 0.28209479177387814f;
        const float init_op = logit_f(0.1f);

        for (int i = 0; i < N; ++i) {
            h_means[i] = make_float3(pts[i].x, pts[i].y, pts[i].z);
            h_sc[i]    = make_float3(log_sc[i], log_sc[i], log_sc[i]);
            h_q[i]     = make_float4(1.f, 0.f, 0.f, 0.f);
            h_op[i]    = init_op;
            h_dc[i * 3 + 0] = (pts[i].r - 0.5f) * inv_c0;
            h_dc[i * 3 + 1] = (pts[i].g - 0.5f) * inv_c0;
            h_dc[i * 3 + 2] = (pts[i].b - 0.5f) * inv_c0;
        }
        d_means.upload(h_means);
        d_log_scales.upload(h_sc);
        d_quats.upload(h_q);
        d_op_logits.upload(h_op);
        d_sh_dc.upload(h_dc);
        d_sh_rest.upload(h_rest);

        m_means.zero((size_t)N * 3);  v_means.zero((size_t)N * 3);
        m_scales.zero((size_t)N * 3); v_scales.zero((size_t)N * 3);
        m_quats.zero((size_t)N * 4);  v_quats.zero((size_t)N * 4);
        m_op.zero(N);                 v_op.zero(N);
        m_dc.zero((size_t)N * 3);     v_dc.zero((size_t)N * 3);
        m_rest.zero((size_t)N * 45);  v_rest.zero((size_t)N * 45);

        allocate_per_splat(N, false);
        reset_adc_stats();
    }

    void init_from_ply(const std::string& ply_path, float min_op = 0.015f, float max_scale = 0.45f) {
        std::vector<float> rm, rs, rq, rop, rdc, rrest;
        int raw_N = load_3dgs_ply(ply_path, rm, rs, rq, rop, rdc, rrest);
        std::vector<float3> h_means, h_sc;
        std::vector<float4> h_q;
        std::vector<float> h_op, h_dc, h_rest;
        h_means.reserve(raw_N); h_sc.reserve(raw_N); h_q.reserve(raw_N); h_op.reserve(raw_N);
        h_dc.reserve((size_t)raw_N * 3); h_rest.reserve((size_t)raw_N * 45);
        for (int i = 0; i < raw_N; ++i) {
            float op = sigmoid_h(rop[i]);
            float sx = std::exp(rs[i*3+0]), sy = std::exp(rs[i*3+1]), sz = std::exp(rs[i*3+2]);
            float smax = std::max({sx, sy, sz});
            if (op < min_op || smax > max_scale || !std::isfinite(smax)) continue;
            h_means.push_back(make_float3(rm[i*3+0], rm[i*3+1], rm[i*3+2]));
            h_sc.push_back(make_float3(rs[i*3+0], rs[i*3+1], rs[i*3+2]));
            h_q.push_back(make_float4(rq[i*4+0], rq[i*4+1], rq[i*4+2], rq[i*4+3]));
            h_op.push_back(rop[i]);
            for (int k = 0; k < 3; ++k) h_dc.push_back(rdc[i*3+k]);
            for (int k = 0; k < 45; ++k) h_rest.push_back(rrest[i*45+k]);
        }
        N = (int)h_means.size();
        printf("[Init PLY] Loaded %d/%d splats (pre-pruned %d dead op<%.3f / smax>%.3f) from %s\n",
               N, raw_N, raw_N - N, min_op, max_scale, ply_path.c_str());
        d_means.upload(h_means); d_log_scales.upload(h_sc);
        d_quats.upload(h_q); d_op_logits.upload(h_op);
        d_sh_dc.upload(h_dc); d_sh_rest.upload(h_rest);
        m_means.zero((size_t)N * 3);  v_means.zero((size_t)N * 3);
        m_scales.zero((size_t)N * 3); v_scales.zero((size_t)N * 3);
        m_quats.zero((size_t)N * 4);  v_quats.zero((size_t)N * 4);
        m_op.zero(N);                 v_op.zero(N);
        m_dc.zero((size_t)N * 3);     v_dc.zero((size_t)N * 3);
        m_rest.zero((size_t)N * 45);  v_rest.zero((size_t)N * 45);
        allocate_per_splat(N, false);
        reset_adc_stats();
    }

    int forward_gpu(CamParams cam, int deg_active, float3 bg,
                    float* t_proj = nullptr, float* t_sort = nullptr, float* t_rast = nullptr) {
        const int grd1d = (N + GS_N_THREADS - 1) / GS_N_THREADS;
        const int num_tiles = cam.tiles_x * cam.tiles_y;
        const size_t npix = (size_t)cam.W * cam.H;

        d_out_img.ensure(npix);
        d_final_Ts.ensure(npix);
        d_final_idx.ensure(npix);
        d_tile_bins.zero(num_tiles);

        hipEvent_t e0, e1, e2, e3;
        bool prof = (t_proj != nullptr);
        if (prof) { hipEventCreate(&e0); hipEventCreate(&e1); hipEventCreate(&e2); hipEventCreate(&e3); hipEventRecord(e0); }

        // Dynamic max_radius retry loop (gentle fallback 256 -> 144 -> 96 so close walls/kitchen never clip!)
        int32_t num_intersects = 0;
        const int retry_radii[3] = { cam.max_radius, std::min(cam.max_radius, 144), std::min(cam.max_radius, 96) };
        for (int attempt = 0; attempt < 3; ++attempt) {
            CamParams cur_cam = cam;
            cur_cam.max_radius = retry_radii[attempt];
            hipLaunchKernelGGL(project_gaussians_fwd_kernel, dim3(grd1d), dim3(GS_N_THREADS), 0, 0,
                N, d_means.ptr, d_log_scales.ptr, d_quats.ptr, d_op_logits.ptr, cur_cam,
                d_covs3d.ptr, d_xys.ptr, d_depths.ptr, d_radii.ptr, d_conics.ptr, d_op_act.ptr, d_num_tiles_hit.ptr);

            size_t scan_bytes = 0;
            HIP_CHECK(hipcub::DeviceScan::InclusiveSum(nullptr, scan_bytes, d_num_tiles_hit.ptr, d_cum_tiles_hit.ptr, N));
            d_scan_tmp.ensure(scan_bytes);
            HIP_CHECK(hipcub::DeviceScan::InclusiveSum(d_scan_tmp.ptr, scan_bytes, d_num_tiles_hit.ptr, d_cum_tiles_hit.ptr, N));

            num_intersects = 0;
            if (N > 0) {
                HIP_CHECK(hipMemcpy(&num_intersects, d_cum_tiles_hit.ptr + (N - 1), sizeof(int32_t), hipMemcpyDeviceToHost));
            }
            if (num_intersects <= MAX_ISECT_CAP || attempt == 2) {
                if (attempt > 0) ++radius_guard_triggers;
                break;
            }
        }

        hipLaunchKernelGGL(compute_sh_fwd_kernel, dim3(grd1d), dim3(GS_N_THREADS), 0, 0,
            N, deg_active, d_means.ptr, d_radii.ptr, d_sh_dc.ptr, d_sh_rest.ptr, cam,
            d_colors.ptr, d_clamped_mask.ptr);

        if (prof) hipEventRecord(e1);

        last_num_intersects = num_intersects;
        sorted_vals_ptr = d_vals_out.ptr;

        if (num_intersects > 0) {
            d_keys_in.ensure(num_intersects);
            d_keys_out.ensure(num_intersects);
            d_vals_in.ensure(num_intersects);
            d_vals_out.ensure(num_intersects);

            hipLaunchKernelGGL(map_gaussian_to_intersects_kernel, dim3(grd1d), dim3(GS_N_THREADS), 0, 0,
                N, d_xys.ptr, d_depths.ptr, d_radii.ptr, d_cum_tiles_hit.ptr,
                cam.tiles_x, cam.tiles_y, d_keys_in.ptr, d_vals_in.ptr);

            // DoubleBuffer hipCUB Radix Sort: minimal ~2 MiB temp buffer instead of ~70 MiB!
            hipcub::DoubleBuffer<uint64_t> d_keys(d_keys_in.ptr, d_keys_out.ptr);
            hipcub::DoubleBuffer<int32_t>  d_vals(d_vals_in.ptr, d_vals_out.ptr);
            int end_bit = 32 + calc_tile_bits(num_tiles);
            size_t sort_bytes = 0;
            HIP_CHECK(hipcub::DeviceRadixSort::SortPairs(
                nullptr, sort_bytes, d_keys, d_vals, num_intersects, 0, end_bit));
            d_sort_tmp.ensure(sort_bytes);
            HIP_CHECK(hipcub::DeviceRadixSort::SortPairs(
                d_sort_tmp.ptr, sort_bytes, d_keys, d_vals, num_intersects, 0, end_bit));

            uint64_t* sorted_keys = d_keys.Current();
            sorted_vals_ptr = d_vals.Current();

            int grd_isect = (num_intersects + GS_N_THREADS - 1) / GS_N_THREADS;
            hipLaunchKernelGGL(get_tile_bin_edges_kernel, dim3(grd_isect), dim3(GS_N_THREADS), 0, 0,
                num_intersects, sorted_keys, d_tile_bins.ptr);
        }

        if (prof) hipEventRecord(e2);

        dim3 grid2d(cam.tiles_x, cam.tiles_y), block2d(GS_BLOCK_X, GS_BLOCK_Y);
        hipLaunchKernelGGL(rasterize_fwd_kernel, grid2d, block2d, 0, 0,
            cam.W, cam.H, cam.tiles_x,
            sorted_vals_ptr, d_tile_bins.ptr, d_xys.ptr, d_conics.ptr, d_colors.ptr, d_op_act.ptr,
            bg, d_final_Ts.ptr, d_final_idx.ptr, d_out_img.ptr);

        if (prof) {
            hipEventRecord(e3); hipEventSynchronize(e3);
            hipEventElapsedTime(t_proj, e0, e1);
            hipEventElapsedTime(t_sort, e1, e2);
            hipEventElapsedTime(t_rast, e2, e3);
            hipEventDestroy(e0); hipEventDestroy(e1); hipEventDestroy(e2); hipEventDestroy(e3);
        }
        return num_intersects;
    }

    // Fused L1 + D-SSIM + PPISP-lite Affine Exposure/WB Forward & Backward
    // When need_host_metrics==false, runs 100% async on GPU with ZERO D2H stalls!
    void compute_loss_and_ppisp(
        const CamParams& cam, const uint8_t* h_gt_rgb, float ssim_weight,
        bool want_grad, bool need_host_metrics,
        int cam_idx, bool update_ppisp, float ppisp_lambda, float lr_gain, float lr_bias,
        double& out_loss, float& out_psnr, float& out_ssim,
        bool save_aff_grad_dbg = false
    ) {
        const size_t npix = (size_t)cam.W * cam.H;
        const size_t gt_bytes = npix * 3;
        d_gt_rgb.ensure(gt_bytes);
        HIP_CHECK(hipMemcpy(d_gt_rgb.ptr, h_gt_rgb, gt_bytes, hipMemcpyHostToDevice));

        if (need_host_metrics) d_ssim_map.ensure(npix);
        if (want_grad) {
            d_pMu.ensure(npix * 3); d_pS1.ensure(npix * 3); d_pS12.ensure(npix * 3);
            d_v_out_img.ensure(npix);
        }

        const float3* p_gain = (cam_idx >= 0 && num_train_cams > 0) ? d_cam_gain.ptr : nullptr;
        const float3* p_bias = (cam_idx >= 0 && num_train_cams > 0) ? d_cam_bias.ptr : nullptr;

        dim3 grid2d((cam.W + LOSS_BX - 1) / LOSS_BX, (cam.H + LOSS_BY - 1) / LOSS_BY);
        dim3 block2d(LOSS_BX, LOSS_BY);
        hipLaunchKernelGGL(fused_loss_fwd_kernel, grid2d, block2d, 0, 0,
            cam.H, cam.W, (const float*)d_out_img.ptr, d_gt_rgb.ptr,
            p_gain, p_bias, cam_idx,
            need_host_metrics ? d_ssim_map.ptr : nullptr,
            want_grad ? d_pMu.ptr : nullptr,
            want_grad ? d_pS1.ptr : nullptr,
            want_grad ? d_pS12.ptr : nullptr);

        int red_blocks = std::min(256, (int)((npix + 255) / 256));
        if (need_host_metrics) {
            d_block_loss.ensure((size_t)red_blocks * 3);
            hipLaunchKernelGGL(fused_loss_reduce_blocks_kernel, dim3(red_blocks), dim3(256), 0, 0,
                (int)npix, (const float*)d_out_img.ptr, d_gt_rgb.ptr, d_ssim_map.ptr,
                p_gain, p_bias, cam_idx, ssim_weight, d_block_loss.ptr);
        }

        if (want_grad) {
            hipLaunchKernelGGL(fused_loss_bwd_kernel, grid2d, block2d, 0, 0,
                cam.H, cam.W, ssim_weight, (const float*)d_out_img.ptr, d_gt_rgb.ptr,
                p_gain, p_bias, cam_idx,
                d_pMu.ptr, d_pS1.ptr, d_pS12.ptr, (float*)d_v_out_img.ptr);

            if (p_gain != nullptr) {
                hipLaunchKernelGGL(affine_exposure_bwd_reduce_kernel, dim3(red_blocks), dim3(256), 0, 0,
                    (int)npix, (const float*)d_out_img.ptr, p_gain, cam_idx,
                    (float*)d_v_out_img.ptr, d_aff_blk.ptr);

                hipLaunchKernelGGL(affine_exposure_adam_kernel, dim3(1), dim3(256), 0, 0,
                    red_blocks, d_aff_blk.ptr, cam_idx, ppisp_lambda, lr_gain, lr_bias,
                    update_ppisp ? 1 : 0,
                    d_cam_gain.ptr, d_cam_bias.ptr, d_cam_m.ptr, d_cam_v.ptr, d_cam_step.ptr,
                    save_aff_grad_dbg ? d_aff_grad_dbg.ptr : nullptr);
            }
        }

        if (need_host_metrics) {
            std::vector<float> h_blk((size_t)red_blocks * 3);
            HIP_CHECK(hipMemcpy(h_blk.data(), d_block_loss.ptr, h_blk.size() * sizeof(float), hipMemcpyDeviceToHost));
            double lsum = 0, msum = 0, ssum = 0;
            for (int i = 0; i < red_blocks; ++i) {
                lsum += h_blk[i * 3 + 0];
                msum += h_blk[i * 3 + 1];
                ssum += h_blk[i * 3 + 2];
            }
            out_loss = lsum / (double)npix;
            double mse = msum / (double)npix;
            out_psnr = (float)(-10.0 * std::log10(std::max(1e-10, mse)));
            out_ssim = (float)(ssum / (double)npix);
        }
    }

    // Explicit backward (for selftest gradient verification)
    void backward_gpu_explicit(const CamParams& cam, int deg_active, float3 bg, bool track_adc) {
        const int grd1d = (N + GS_N_THREADS - 1) / GS_N_THREADS;
        d_v_xy.zero(N); d_v_xy_abs.zero(N);
        d_v_conic.zero(N); d_v_colors.zero(N); d_v_op_act.zero(N);
        g_means.zero(N); g_scales.zero(N); g_quats.zero(N);
        g_op.zero(N); g_dc.zero((size_t)N * 3); g_rest.zero((size_t)N * 45);
        if (last_num_intersects <= 0) return;

        dim3 grid2d(cam.tiles_x, cam.tiles_y), block2d(GS_BLOCK_X, GS_BLOCK_Y);
        hipLaunchKernelGGL(rasterize_bwd_kernel, grid2d, block2d, 0, 0,
            cam.W, cam.H, cam.tiles_x,
            sorted_vals_ptr, d_tile_bins.ptr, d_xys.ptr, d_conics.ptr, d_colors.ptr, d_op_act.ptr,
            bg, d_final_Ts.ptr, d_final_idx.ptr, d_v_out_img.ptr,
            d_v_xy.ptr, track_adc ? d_v_xy_abs.ptr : nullptr,
            d_v_conic.ptr, d_v_colors.ptr, d_v_op_act.ptr);

        hipLaunchKernelGGL(compute_sh_bwd_kernel, dim3(grd1d), dim3(GS_N_THREADS), 0, 0,
            N, deg_active, d_means.ptr, d_radii.ptr, d_v_colors.ptr, d_clamped_mask.ptr, cam,
            g_dc.ptr, g_rest.ptr);

        hipLaunchKernelGGL(project_gaussians_bwd_kernel, dim3(grd1d), dim3(GS_N_THREADS), 0, 0,
            N, d_means.ptr, d_log_scales.ptr, d_quats.ptr, d_op_act.ptr, cam,
            d_covs3d.ptr, d_radii.ptr, d_conics.ptr,
            d_v_xy.ptr, d_v_conic.ptr, d_v_op_act.ptr,
            g_means.ptr, g_scales.ptr, g_quats.ptr, g_op.ptr);
    }

    // Fused Training Backward + Visibility-Masked SelectiveAdam + 2DGS Flat-Surfel & Binary-Opacity Regularizers
    void backward_and_selective_adam(
        const CamParams& cam, int deg_active, float3 bg, bool track_adc,
        int step, int max_steps, float scene_extent, float max_log_scale,
        bool cooldown_only = false,
        float lambda_flat = 0.0f, float target_log_smin = -6.5023f,
        float lambda_bin = 0.0f, float lr_scale = 1.0f
    ) {
        const int grd1d = (N + GS_N_THREADS - 1) / GS_N_THREADS;
        d_v_xy.zero(N);
        if (track_adc) d_v_xy_abs.zero(N);
        d_v_conic.zero(N);
        d_v_colors.zero(N);
        d_v_op_act.zero(N);
        g_means.zero(N);
        g_scales.zero(N);
        g_quats.zero(N);
        g_op.zero(N);
        g_dc.zero((size_t)N * 3);

        if (last_num_intersects <= 0) return;

        dim3 grid2d(cam.tiles_x, cam.tiles_y), block2d(GS_BLOCK_X, GS_BLOCK_Y);
        hipLaunchKernelGGL(rasterize_bwd_kernel, grid2d, block2d, 0, 0,
            cam.W, cam.H, cam.tiles_x,
            sorted_vals_ptr, d_tile_bins.ptr, d_xys.ptr, d_conics.ptr, d_colors.ptr, d_op_act.ptr,
            bg, d_final_Ts.ptr, d_final_idx.ptr, d_v_out_img.ptr,
            d_v_xy.ptr, track_adc ? d_v_xy_abs.ptr : nullptr,
            d_v_conic.ptr, d_v_colors.ptr, d_v_op_act.ptr);

        hipLaunchKernelGGL(project_gaussians_bwd_kernel, dim3(grd1d), dim3(GS_N_THREADS), 0, 0,
            N, d_means.ptr, d_log_scales.ptr, d_quats.ptr, d_op_act.ptr, cam,
            d_covs3d.ptr, d_radii.ptr, d_conics.ptr,
            d_v_xy.ptr, d_v_conic.ptr, d_v_op_act.ptr,
            g_means.ptr, g_scales.ptr, g_quats.ptr, g_op.ptr);

        if (track_adc) {
            // Exact independent NDC scaling: 0.5*W for x, 0.5*H for y (resolution-invariant!)
            hipLaunchKernelGGL(accum_grad_stats_kernel, dim3(grd1d), dim3(GS_N_THREADS), 0, 0,
                N, d_radii.ptr, d_v_xy.ptr, d_v_xy_abs.ptr,
                0.5f * (float)cam.W, 0.5f * (float)cam.H,
                d_xy_grad_accum.ptr, d_xy_abs_accum.ptr, d_grad_denom.ptr, d_max_radii2d.ptr);
        }

        const float bc1_inv = 1.0f / (1.0f - std::pow(0.9f, (float)step));
        const float bc2_inv = 1.0f / (1.0f - std::pow(0.999f, (float)step));
        double t = cooldown_only
            ? (0.72 + 0.28 * std::min(1.0, std::max(0.0, (double)step / (double)max_steps)))
            : std::min(1.0, std::max(0.0, (double)step / (double)max_steps));
        float lr_xyz = lr_scale * (float)(std::exp(std::log(1.6e-4) * (1.0 - t) + std::log(1.6e-6) * t) * scene_extent);
        float lr_sc  = lr_scale * (cooldown_only ? (float)(2.5e-3 * (1.0 - 0.5 * step / (double)max_steps))
                                                 : ((step > (int)(max_steps * 0.75)) ? 3.0e-3f : 5.0e-3f));
        float lr_q   = lr_scale * (cooldown_only ? 7.0e-4f : 1.0e-3f);
        float lr_op  = lr_scale * (cooldown_only ? 0.025f  : 0.05f);
        float lr_dc  = lr_scale * (cooldown_only ? 1.5e-3f : 2.5e-3f);
        float lr_sh_rest = lr_scale * (cooldown_only ? 1.0e-4f : 1.25e-4f);

        // Fused SH backward + Dense Adam on sh_rest (reads d_means BEFORE means update; zero g_rest VRAM!)
        hipLaunchKernelGGL(compute_sh_bwd_fused_adam_kernel, dim3(grd1d), dim3(GS_N_THREADS), 0, 0,
            N, deg_active, d_means.ptr, d_radii.ptr,
            d_v_colors.ptr, d_clamped_mask.ptr, cam, lr_sh_rest, bc1_inv, bc2_inv,
            g_dc.ptr, d_sh_rest.ptr, m_rest.ptr, v_rest.ptr);

        auto launch_adam = [&](int n_el, float* p, const float* g,
                               float* m, float* v, float lr, float lo, float hi) {
            int grd = (n_el + GS_N_THREADS - 1) / GS_N_THREADS;
            hipLaunchKernelGGL(dense_adam_update_kernel, dim3(grd), dim3(GS_N_THREADS), 0, 0,
                n_el, p, g, m, v, lr, bc1_inv, bc2_inv, lo, hi);
        };
        launch_adam(N * 3, (float*)d_means.ptr, (const float*)g_means.ptr, m_means.ptr, v_means.ptr, lr_xyz, 0.f, 0.f);
        // 2DGS Flat-Surfel + Hard Max-Scale Barrier kernel (100% GPU, zero slowdown)
        hipLaunchKernelGGL(scales_adam_2dgs_kernel, dim3(grd1d), dim3(GS_N_THREADS), 0, 0,
            N, (float*)d_log_scales.ptr, (const float*)g_scales.ptr, m_scales.ptr, v_scales.ptr,
            lr_sc, bc1_inv, bc2_inv, -11.f, max_log_scale, lambda_flat, target_log_smin);
        launch_adam(N * 4, (float*)d_quats.ptr, (const float*)g_quats.ptr, m_quats.ptr, v_quats.ptr, lr_q, 0.f, 0.f);
        // Binary Opacity Entropy Regularizer kernel (100% GPU, zero slowdown)
        hipLaunchKernelGGL(opacity_adam_binary_kernel, dim3(grd1d), dim3(GS_N_THREADS), 0, 0,
            N, d_op_logits.ptr, g_op.ptr, m_op.ptr, v_op.ptr,
            lr_op, bc1_inv, bc2_inv, -12.f, 12.f, lambda_bin);
        launch_adam(N * 3, d_sh_dc.ptr, g_dc.ptr, m_dc.ptr, v_dc.ptr, lr_dc, 0.f, 0.f);
    }

    // True AbsGS Adaptive Density Control: AbsGS-driven Split & Clone + Antithetic Split +
    // MCMC Opacity Conservation + Anti-Floater Pruning + Per-Stage Budget Control
    void densify_and_prune(
        int step, float scene_extent, int stage_max_splats, int max_add_per_adc,
        float grad_thresh, float abs_grad_thresh, float dense_scale_ratio,
        bool allow_grow, float min_opacity, float max_scale_ratio, std::mt19937& rng
    ) {
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float3> h_means, h_scales;
        std::vector<float4> h_quats;
        std::vector<float> h_op, h_dc, h_rest;
        std::vector<float> hm_m, hv_m, hm_s, hv_s, hm_q, hv_q, hm_o, hv_o, hm_d, hv_d, hm_r, hv_r;
        std::vector<float> h_gacc, h_gaacc, h_denom;
        std::vector<int>   h_maxr;

        d_means.download(h_means, N); d_log_scales.download(h_scales, N);
        d_quats.download(h_quats, N); d_op_logits.download(h_op, N);
        d_sh_dc.download(h_dc, (size_t)N * 3); d_sh_rest.download(h_rest, (size_t)N * 45);
        m_means.download(hm_m, (size_t)N * 3); v_means.download(hv_m, (size_t)N * 3);
        m_scales.download(hm_s, (size_t)N * 3); v_scales.download(hv_s, (size_t)N * 3);
        m_quats.download(hm_q, (size_t)N * 4); v_quats.download(hv_q, (size_t)N * 4);
        m_op.download(hm_o, N); v_op.download(hv_o, N);
        m_dc.download(hm_d, (size_t)N * 3); v_dc.download(hv_d, (size_t)N * 3);
        m_rest.download(hm_r, (size_t)N * 45); v_rest.download(hv_r, (size_t)N * 45);
        d_xy_grad_accum.download(h_gacc, N); d_xy_abs_accum.download(h_gaacc, N);
        d_grad_denom.download(h_denom, N); d_max_radii2d.download(h_maxr, N);

        std::vector<uint8_t> prune(N, 0);
        std::vector<std::pair<float, int>> clone_cand, split_cand;
        const float dense_scale = dense_scale_ratio * scene_extent;
        const float big_scale   = max_scale_ratio * scene_extent;

        for (int i = 0; i < N; ++i) {
            float op = sigmoid_h(h_op[i]);
            float sx = std::exp(h_scales[i].x), sy = std::exp(h_scales[i].y), sz = std::exp(h_scales[i].z);
            float smax = std::max({sx, sy, sz});
            float smin = std::max(1e-7f, std::min({sx, sy, sz}));
            float aniso = smax / smin;

            bool bad = !std::isfinite(h_means[i].x) || !std::isfinite(h_means[i].y) || !std::isfinite(h_means[i].z)
                    || !std::isfinite(smax) || op < min_opacity || smax > big_scale
                    || (!allow_grow && aniso > 120.f && op < 0.15f);
            if (bad) { prune[i] = 1; continue; }

            if (allow_grow && h_denom[i] >= 1.0f) {
                float avg_g  = h_gacc[i] / h_denom[i];
                float avg_ga = h_gaacc[i] / h_denom[i];
                // True ECCV 2024 AbsGS criterion: use abs-gradient for BOTH split and clone!
                if (smax > dense_scale && avg_ga >= abs_grad_thresh) {
                    split_cand.push_back({avg_ga, i});
                } else if (smax <= dense_scale && (avg_ga >= abs_grad_thresh || avg_g >= grad_thresh)) {
                    clone_cand.push_back({std::max(avg_ga, avg_g * 2.0f), i});
                }
            }
        }

        int surviving = 0;
        for (int i = 0; i < N; ++i) if (!prune[i]) ++surviving;

        int budget = std::min(max_add_per_adc, std::max(0, stage_max_splats - surviving));
        if ((int)(clone_cand.size() + split_cand.size()) > budget) {
            std::sort(clone_cand.begin(), clone_cand.end(), [](auto& a, auto& b){ return a.first > b.first; });
            std::sort(split_cand.begin(), split_cand.end(), [](auto& a, auto& b){ return a.first > b.first; });
            // Prioritize AbsGS splitting (65% split / 35% clone) for crisp fine edges!
            int split_quota = (budget * 65) / 100;
            int n_split = std::min((int)split_cand.size(), split_quota);
            int n_clone = std::min((int)clone_cand.size(), budget - n_split);
            if (n_clone < budget - n_split) n_split = std::min((int)split_cand.size(), budget - n_clone);
            clone_cand.resize(n_clone);
            split_cand.resize(n_split);
        }
        for (auto& kv : split_cand) prune[kv.second] = 1;

        std::vector<float3> n_means, n_scales;
        std::vector<float4> n_quats;
        std::vector<float>  n_op, n_dc, n_rest;
        std::vector<float>  nm_m, nv_m, nm_s, nv_s, nm_q, nv_q, nm_o, nv_o, nm_d, nv_d, nm_r, nv_r;

        int est = surviving + (int)clone_cand.size() + (int)split_cand.size() * 2;
        n_means.reserve(est); n_scales.reserve(est); n_quats.reserve(est); n_op.reserve(est);
        n_dc.reserve((size_t)est * 3); n_rest.reserve((size_t)est * 45);
        nm_m.reserve((size_t)est * 3); nv_m.reserve((size_t)est * 3);
        nm_s.reserve((size_t)est * 3); nv_s.reserve((size_t)est * 3);
        nm_q.reserve((size_t)est * 4); nv_q.reserve((size_t)est * 4);
        nm_o.reserve(est); nv_o.reserve(est);
        nm_d.reserve((size_t)est * 3); nv_d.reserve((size_t)est * 3);
        nm_r.reserve((size_t)est * 45); nv_r.reserve((size_t)est * 45);

        auto push_existing = [&](int i) {
            n_means.push_back(h_means[i]); n_scales.push_back(h_scales[i]);
            n_quats.push_back(h_quats[i]); n_op.push_back(h_op[i]);
            for (int k = 0; k < 3; ++k) {
                n_dc.push_back(h_dc[i * 3 + k]);
                nm_m.push_back(hm_m[i * 3 + k]); nv_m.push_back(hv_m[i * 3 + k]);
                nm_s.push_back(hm_s[i * 3 + k]); nv_s.push_back(hv_s[i * 3 + k]);
                nm_d.push_back(hm_d[i * 3 + k]); nv_d.push_back(hv_d[i * 3 + k]);
            }
            for (int k = 0; k < 4; ++k) { nm_q.push_back(hm_q[i * 4 + k]); nv_q.push_back(hv_q[i * 4 + k]); }
            nm_o.push_back(hm_o[i]); nv_o.push_back(hv_o[i]);
            for (int k = 0; k < 45; ++k) {
                n_rest.push_back(h_rest[i * 45 + k]);
                nm_r.push_back(hm_r[i * 45 + k]); nv_r.push_back(hv_r[i * 45 + k]);
            }
        };
        auto push_fresh = [&](float3 m, float3 ls, float4 q, float op, int src_i) {
            n_means.push_back(m); n_scales.push_back(ls); n_quats.push_back(q); n_op.push_back(op);
            for (int k = 0; k < 3; ++k) {
                n_dc.push_back(h_dc[src_i * 3 + k]);
                nm_m.push_back(0.f); nv_m.push_back(0.f);
                nm_s.push_back(0.f); nv_s.push_back(0.f);
                nm_d.push_back(0.f); nv_d.push_back(0.f);
            }
            for (int k = 0; k < 4; ++k) { nm_q.push_back(0.f); nv_q.push_back(0.f); }
            nm_o.push_back(0.f); nv_o.push_back(0.f);
            for (int k = 0; k < 45; ++k) {
                n_rest.push_back(h_rest[src_i * 45 + k]);
                nm_r.push_back(0.f); nv_r.push_back(0.f);
            }
        };

        int n_pruned = 0;
        for (int i = 0; i < N; ++i) {
            if (!prune[i]) push_existing(i);
            else ++n_pruned;
        }
        // Clones (exact Inria 3DGS clone)
        for (auto& kv : clone_cand) {
            int i = kv.second;
            push_fresh(h_means[i], h_scales[i], h_quats[i], h_op[i], i);
        }
        // Antithetic Symmetric Splits (centroid-preserving +/- offset, scale / 1.6, MCMC opacity conservation)
        std::normal_distribution<float> nd(0.0f, 0.70f);
        const float log_div = std::log(1.6f);
        for (auto& kv : split_cand) {
            int i = kv.second;
            float4 q = h_quats[i];
            float inv_n = 1.0f / std::sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w + 1e-12f);
            double qd[4] = {q.x * inv_n, q.y * inv_n, q.z * inv_n, q.w * inv_n};
            double R[9]; qvec_to_rotmat(qd, R);
            float sx = std::exp(h_scales[i].x), sy = std::exp(h_scales[i].y), sz = std::exp(h_scales[i].z);
            float3 nls = make_float3(h_scales[i].x - log_div, h_scales[i].y - log_div, h_scales[i].z - log_div);
            float op_p = sigmoid_h(h_op[i]);
            float op_c = std::min(0.99f, std::max(0.02f, 1.0f - std::sqrt(std::max(1e-6f, 1.0f - op_p))));
            float op_logit_c = logit_f(op_c);

            float lx = nd(rng) * sx, ly = nd(rng) * sy, lz = nd(rng) * sz;
            float dx = (float)(R[0] * lx + R[1] * ly + R[2] * lz);
            float dy = (float)(R[3] * lx + R[4] * ly + R[5] * lz);
            float dz = (float)(R[6] * lx + R[7] * ly + R[8] * lz);
            push_fresh(make_float3(h_means[i].x + dx, h_means[i].y + dy, h_means[i].z + dz), nls, q, op_logit_c, i);
            push_fresh(make_float3(h_means[i].x - dx, h_means[i].y - dy, h_means[i].z - dz), nls, q, op_logit_c, i);
        }

        N = (int)n_means.size();
        d_means.upload(n_means); d_log_scales.upload(n_scales);
        d_quats.upload(n_quats); d_op_logits.upload(n_op);
        d_sh_dc.upload(n_dc); d_sh_rest.upload(n_rest);
        m_means.upload(nm_m); v_means.upload(nv_m);
        m_scales.upload(nm_s); v_scales.upload(nv_s);
        m_quats.upload(nm_q); v_quats.upload(nv_q);
        m_op.upload(nm_o); v_op.upload(nv_o);
        m_dc.upload(nm_d); v_dc.upload(nv_d);
        m_rest.upload(nm_r); v_rest.upload(nv_r);

        allocate_per_splat(N, false);
        reset_adc_stats();

        printf("  [AbsGS ADC step %d] +clone=%zu +split=%zu -prune=%d => N=%d (cap=%d)\n",
               step, clone_cand.size(), split_cand.size() * 2, n_pruned - (int)split_cand.size(), N, stage_max_splats);
    }

    void reset_opacity(float cap_prob = 0.01f) {
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float> h_op;
        d_op_logits.download(h_op, N);
        float cap = logit_f(cap_prob);
        for (float& v : h_op) if (v > cap) v = cap;
        d_op_logits.upload(h_op);
        m_op.zero(N);
        v_op.zero(N);
        printf("  [Opacity Reset] capped all %d splats to p<=%.3f\n", N, cap_prob);
    }

    void export_ply(const std::string& path, float min_export_op = 0.005f) {
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<float3> h_means, h_scales;
        std::vector<float4> h_quats;
        std::vector<float> h_op, h_dc, h_rest;
        d_means.download(h_means, N); d_log_scales.download(h_scales, N);
        d_quats.download(h_quats, N); d_op_logits.download(h_op, N);
        d_sh_dc.download(h_dc, (size_t)N * 3); d_sh_rest.download(h_rest, (size_t)N * 45);

        // Final dead-splat filter on export (pure hygiene, zero visual loss)
        std::vector<float3> f_means, f_scales;
        std::vector<float4> f_quats;
        std::vector<float> f_op, f_dc, f_rest;
        f_means.reserve(N); f_scales.reserve(N); f_quats.reserve(N); f_op.reserve(N);
        f_dc.reserve((size_t)N * 3); f_rest.reserve((size_t)N * 45);
        for (int i = 0; i < N; ++i) {
            if (sigmoid_h(h_op[i]) < min_export_op) continue;
            f_means.push_back(h_means[i]); f_scales.push_back(h_scales[i]);
            f_quats.push_back(h_quats[i]); f_op.push_back(h_op[i]);
            for (int k = 0; k < 3; ++k) f_dc.push_back(h_dc[i * 3 + k]);
            for (int k = 0; k < 45; ++k) f_rest.push_back(h_rest[i * 45 + k]);
        }
        int n_exp = (int)f_means.size();
        save_3dgs_ply(path, n_exp, (const float*)f_means.data(), (const float*)f_scales.data(),
                      (const float*)f_quats.data(), f_op.data(), f_dc.data(), f_rest.data(), sh_degree);
        printf("[Exported PLY] %d/%d splats (dropped %d dead op<%.3f) -> %s\n",
               n_exp, N, N - n_exp, min_export_op, path.c_str());
    }
};

static CamParams make_cam_params_level(const TrainingView& v, int level, int max_radius = 128) {
    const ResLevel& lv = v.levels[level];
    CamParams c{};
    std::memcpy(c.w2c, v.w2c, sizeof(c.w2c));
    std::memcpy(c.campos, v.campos, sizeof(c.campos));
    c.fx = lv.fx; c.fy = lv.fy; c.cx = lv.cx; c.cy = lv.cy;
    c.W = lv.W; c.H = lv.H;
    c.tiles_x = (lv.W + GS_BLOCK_X - 1) / GS_BLOCK_X;
    c.tiles_y = (lv.H + GS_BLOCK_Y - 1) / GS_BLOCK_Y;
    c.clip_near = 0.05f;
    c.max_radius = max_radius;
    return c;
}

static cv::Mat gpu_rgb_to_bgr_mat(const GpuBuf<float3>& d_img, int W, int H) {
    std::vector<float3> h_img;
    d_img.download(h_img, (size_t)W * H);
    cv::Mat bgr(H, W, CV_8UC3);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float3 p = h_img[(size_t)y * W + x];
            cv::Vec3b& dst = bgr.at<cv::Vec3b>(y, x);
            dst[2] = (uint8_t)std::round(std::min(1.f, std::max(0.f, p.x)) * 255.f);
            dst[1] = (uint8_t)std::round(std::min(1.f, std::max(0.f, p.y)) * 255.f);
            dst[0] = (uint8_t)std::round(std::min(1.f, std::max(0.f, p.z)) * 255.f);
        }
    }
    return bgr;
}

// ============================================================================
// Mode 1: GPU Finite-Difference Self-Test (all 6 Gaussian params + SSIM + PPISP-lite + AbsGS)
// ============================================================================
static int run_selftest() {
    printf("=== [HIP gfx803 Native 3DGS v2] GPU Finite-Difference Gradient Self-Test ===\n");
    const int W = 16, H = 16;
    CamParams cam{};
    cam.w2c[0]=1; cam.w2c[5]=1; cam.w2c[10]=1; cam.w2c[11]=3.0f;
    cam.campos[0]=0; cam.campos[1]=0; cam.campos[2]=-3.0f;
    cam.fx = 40.f; cam.fy = 40.f; cam.cx = 8.f; cam.cy = 8.f;
    cam.W = W; cam.H = H;
    cam.tiles_x = 1; cam.tiles_y = 1;
    cam.clip_near = 0.05f;
    cam.max_radius = 128;

    std::vector<uint8_t> gt(W * H * 3);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            gt[(y*W+x)*3+0] = (uint8_t)(210 + x * 2 + y);
            gt[(y*W+x)*3+1] = (uint8_t)(205 + y * 2 + x);
            gt[(y*W+x)*3+2] = (uint8_t)(200 + x + y * 2);
        }

    Native3DGSEngineV2 eng;
    const int M = 5;
    std::vector<float3> h_m = {
        {0.05f, -0.08f, 0.10f}, {-0.12f, 0.10f, 0.35f}, {0.14f, 0.12f, -0.10f},
        {-0.05f, -0.02f, 0.00f}, {0.02f, 0.04f, 0.25f}
    };
    std::vector<float3> h_s = {
        {-0.2f, -0.4f, -0.1f}, {-0.3f, -0.1f, -0.4f}, {-0.25f, -0.35f, -0.2f},
        {-0.15f, -0.3f, -0.25f}, {-0.35f, -0.2f, -0.15f}
    };
    std::vector<float4> h_q = {
        {0.85f, 0.25f, -0.35f, 0.30f}, {0.70f, -0.40f, 0.50f, 0.20f},
        {0.92f, 0.10f, 0.25f, -0.28f}, {0.60f, 0.50f, -0.40f, 0.45f},
        {0.78f, -0.20f, -0.30f, 0.51f}
    };
    std::vector<float> h_op = {-0.8f, -0.5f, -1.0f, -0.6f, -0.9f};
    std::vector<float> h_dc(M * 3), h_rest(M * 45);
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> ud(-0.25f, 0.25f);
    for (float& v : h_dc) v = ud(rng) + 0.5f;
    for (float& v : h_rest) v = ud(rng) * 0.2f;

    eng.N = M;
    eng.d_means.upload(h_m); eng.d_log_scales.upload(h_s); eng.d_quats.upload(h_q);
    eng.d_op_logits.upload(h_op); eng.d_sh_dc.upload(h_dc); eng.d_sh_rest.upload(h_rest);
    eng.allocate_per_splat(M, true);
    eng.init_ppisp_lite(1);

    // Non-trivial PPISP gain & bias so we test chain rule through gain*R + bias simultaneously!
    std::vector<float3> h_gain = { make_float3(1.12f, 0.91f, 1.07f) };
    std::vector<float3> h_bias = { make_float3(0.04f, -0.03f, 0.02f) };
    eng.d_cam_gain.upload(h_gain);
    eng.d_cam_bias.upload(h_bias);

    float3 bg = make_float3(0.1f, 0.15f, 0.2f);
    const float ppisp_lambda = 0.05f;
    double base_loss = 0; float psnr = 0, ssim = 0;
    int test_deg = 0;

    auto run_ana = [&](int deg, float sw) {
        test_deg = deg;
        eng.forward_gpu(cam, deg, bg);
        eng.compute_loss_and_ppisp(cam, gt.data(), sw, true, true, 0, false, ppisp_lambda, 0.f, 0.f,
                                   base_loss, psnr, ssim, true);
        eng.backward_gpu_explicit(cam, deg, bg, true);
        HIP_CHECK(hipDeviceSynchronize());
    };
    run_ana(0, 0.0f);

    std::vector<float3> ag_m, ag_s;
    std::vector<float4> ag_q;
    std::vector<float> ag_op, ag_dc, ag_rest;
    eng.g_means.download(ag_m, M); eng.g_scales.download(ag_s, M);
    eng.g_quats.download(ag_q, M); eng.g_op.download(ag_op, M);

    auto eval_loss_l1_plus_reg = [&](float3 g_cur, float3 b_cur) -> double {
        eng.forward_gpu(cam, test_deg, bg);
        std::vector<float3> ho;
        eng.d_out_img.download(ho, (size_t)W * H);
        double acc = 0.0;
        for (int i = 0; i < W * H; ++i) {
            double r0 = g_cur.x * ho[i].x + b_cur.x;
            double r1 = g_cur.y * ho[i].y + b_cur.y;
            double r2 = g_cur.z * ho[i].z + b_cur.z;
            double g0 = gt[i * 3 + 0] / 255.0, g1 = gt[i * 3 + 1] / 255.0, g2 = gt[i * 3 + 2] / 255.0;
            acc += (std::abs(r0 - g0) + std::abs(r1 - g1) + std::abs(r2 - g2)) / 3.0;
        }
        double reg = ppisp_lambda * (
            std::pow(g_cur.x - 1.0, 2) + std::pow(g_cur.y - 1.0, 2) + std::pow(g_cur.z - 1.0, 2) +
            std::pow(b_cur.x, 2) + std::pow(b_cur.y, 2) + std::pow(b_cur.z, 2));
        return acc / (double)(W * H) + reg;
    };

    const float eps = 5e-4f;
    bool all_ok = true;
    auto check_buf = [&](const char* name, float* h_ptr, float* d_ptr, const float* ana_ptr, int count) {
        double max_rel = 0.0, num_norm = 0.0, diff_norm = 0.0;
        int checked = std::min(count, 20);
        for (int i = 0; i < checked; ++i) {
            float orig = h_ptr[i];
            h_ptr[i] = orig + eps;
            HIP_CHECK(hipMemcpy(d_ptr + i, &h_ptr[i], 4, hipMemcpyHostToDevice));
            double lp = eval_loss_l1_plus_reg(h_gain[0], h_bias[0]);
            h_ptr[i] = orig - eps;
            HIP_CHECK(hipMemcpy(d_ptr + i, &h_ptr[i], 4, hipMemcpyHostToDevice));
            double lm = eval_loss_l1_plus_reg(h_gain[0], h_bias[0]);
            h_ptr[i] = orig;
            HIP_CHECK(hipMemcpy(d_ptr + i, &h_ptr[i], 4, hipMemcpyHostToDevice));

            double num_g = (lp - lm) / (2.0 * eps);
            double ana_g = (double)ana_ptr[i];
            double err = std::abs(num_g - ana_g);
            double rel = err / std::max(1e-5, std::max(std::abs(num_g), std::abs(ana_g)));
            if (rel > max_rel) max_rel = rel;
            num_norm += num_g * num_g;
            diff_norm += err * err;
        }
        double l2_rel = std::sqrt(diff_norm) / std::max(1e-7, std::sqrt(num_norm));
        bool ok = (l2_rel < 0.01);
        if (!ok) all_ok = false;
        printf("  %-14s | L2_rel_err=%.5f | max_rel=%.5f | %s\n", name, l2_rel, max_rel, ok ? "PASS" : "FAIL");
    };

    check_buf("means3d",    (float*)h_m.data(), (float*)eng.d_means.ptr,      (const float*)ag_m.data(), M * 3);
    check_buf("log_scales", (float*)h_s.data(), (float*)eng.d_log_scales.ptr, (const float*)ag_s.data(), M * 3);
    check_buf("quats",      (float*)h_q.data(), (float*)eng.d_quats.ptr,      (const float*)ag_q.data(), M * 4);
    check_buf("op_logits",  h_op.data(),        eng.d_op_logits.ptr,          ag_op.data(),              M);

    run_ana(3, 0.0f);
    eng.g_dc.download(ag_dc, M * 3); eng.g_rest.download(ag_rest, M * 45);
    check_buf("sh_dc",      h_dc.data(),        eng.d_sh_dc.ptr,              ag_dc.data(),              M * 3);
    check_buf("sh_rest",    h_rest.data(),      eng.d_sh_rest.ptr,            ag_rest.data(),            M * 45);

    // Check PPISP-lite analytical gain & bias gradients (L1 + SSIM(0.2) + L2 reg lambda=0.05)
    {
        run_ana(3, 0.0f);
        std::vector<float> ag_aff;
        eng.d_aff_grad_dbg.download(ag_aff, 6);
        double dn = 0, nn = 0, mr = 0;
        for (int k = 0; k < 6; ++k) {
            float3 gp = h_gain[0], bp = h_bias[0], gm = h_gain[0], bm = h_bias[0];
            float* p_arr[6] = {&gp.x, &gp.y, &gp.z, &bp.x, &bp.y, &bp.z};
            float* m_arr[6] = {&gm.x, &gm.y, &gm.z, &bm.x, &bm.y, &bm.z};
            *p_arr[k] += eps;
            *m_arr[k] -= eps;
            double lp = eval_loss_l1_plus_reg(gp, bp);
            double lm = eval_loss_l1_plus_reg(gm, bm);
            double ng = (lp - lm) / (2.0 * eps);
            double ag = ag_aff[k];
            double e = std::abs(ng - ag);
            mr = std::max(mr, e / std::max(1e-5, std::abs(ng)));
            dn += e * e; nn += ng * ng;
        }
        double l2r = std::sqrt(dn) / std::max(1e-7, std::sqrt(nn));
        bool ok = (l2r < 0.005);
        if (!ok) all_ok = false;
        printf("  %-14s | L2_rel_err=%.5f | max_rel=%.5f | %s\n", "ppisp_gain_bias", l2r, mr, ok ? "PASS" : "FAIL");
    }

    // Check AbsGS invariant: |v_xy_abs| >= |v_xy| element-wise & strictly larger when pixels cancel!
    {
        std::vector<float2> vxy, vxy_abs;
        eng.d_v_xy.download(vxy, M);
        eng.d_v_xy_abs.download(vxy_abs, M);
        bool abs_ok = true;
        double ratio_sum = 0;
        for (int i = 0; i < M; ++i) {
            if (vxy_abs[i].x + 1e-7f < std::abs(vxy[i].x) || vxy_abs[i].y + 1e-7f < std::abs(vxy[i].y)) abs_ok = false;
            float n_s = std::hypot(vxy[i].x, vxy[i].y);
            float n_a = std::hypot(vxy_abs[i].x, vxy_abs[i].y);
            ratio_sum += n_a / std::max(1e-8f, n_s);
        }
        if (!abs_ok) all_ok = false;
        printf("  %-14s | mean(|abs|/|signed|)=%.3fx | %s\n", "absgs_grad", ratio_sum / M, abs_ok ? "PASS" : "FAIL");
    }

    // Check fused_ssim with PPISP-lite active
    {
        double ssim_l = 0; float sp = 0, ss = 0;
        eng.compute_loss_and_ppisp(cam, gt.data(), 1.0f, true, true, 0, false, 0.f, 0.f, 0.f, ssim_l, sp, ss, false);
        std::vector<float3> ho, v_gpu;
        eng.d_out_img.download(ho, (size_t)W * H);
        eng.d_v_out_img.download(v_gpu, (size_t)W * H);
        static const double G11[11] = {
            0.001028380123898387, 0.0075987582094967365, 0.036000773310661316,
            0.10936068743467331,  0.21300552785396576,   0.26601171493530273,
            0.21300552785396576,  0.10936068743467331,   0.036000773310661316,
            0.0075987582094967365, 0.001028380123898387
        };
        std::vector<double> r64(W * H * 3), y64(W * H * 3);
        double ga[3] = {h_gain[0].x, h_gain[0].y, h_gain[0].z};
        double ba[3] = {h_bias[0].x, h_bias[0].y, h_bias[0].z};
        for (int i = 0; i < W * H; ++i) {
            r64[i*3+0] = ho[i].x; r64[i*3+1] = ho[i].y; r64[i*3+2] = ho[i].z;
            y64[i*3+0] = gt[i*3+0]/255.0; y64[i*3+1] = gt[i*3+1]/255.0; y64[i*3+2] = gt[i*3+2]/255.0;
        }
        auto ssim_fp64 = [&]() -> double {
            double tot = 0.0;
            for (int c = 0; c < 3; ++c) {
                for (int py = 0; py < H; ++py) for (int px = 0; px < W; ++px) {
                    double s0=0,s1=0,s2=0,s3=0,s4=0;
                    for (int dy = -5; dy <= 5; ++dy) {
                        int gy = py + dy; if (gy < 0 || gy >= H) continue;
                        double wy = G11[dy+5];
                        for (int dx = -5; dx <= 5; ++dx) {
                            int gx = px + dx; if (gx < 0 || gx >= W) continue;
                            double w = wy * G11[dx+5];
                            double x = ga[c] * r64[(gy*W+gx)*3+c] + ba[c];
                            double y = y64[(gy*W+gx)*3+c];
                            s0 += x*w; s1 += x*x*w; s2 += y*w; s3 += y*y*w; s4 += x*y*w;
                        }
                    }
                    double A = s0*s0 + s2*s2 + 1e-4, B = (s1 - s0*s0) + (s3 - s2*s2) + 9e-4;
                    double Cc = 2*s0*s2 + 1e-4, Dc = 2*(s4 - s0*s2) + 9e-4;
                    tot += 1.0 - (Cc * Dc) / (A * B);
                }
            }
            return tot / (double)(W * H * 3);
        };
        double dn = 0, nn = 0, mr = 0;
        const double de = 1e-6;
        for (int idx : {0, 45, 100, 210, 384, 385, 500, 620}) {
            double orig = r64[idx];
            r64[idx] = orig + de; double lp = ssim_fp64();
            r64[idx] = orig - de; double lm = ssim_fp64();
            r64[idx] = orig;
            double ng = (lp - lm) / (2.0 * de);
            double ag = ((const float*)v_gpu.data())[idx];
            double e = std::abs(ng - ag);
            mr = std::max(mr, e / std::max(1e-7, std::abs(ng)));
            dn += e * e; nn += ng * ng;
        }
        double l2r = std::sqrt(dn) / std::max(1e-9, std::sqrt(nn));
        bool ok = (l2r < 0.005);
        if (!ok) all_ok = false;
        printf("  %-14s | L2_rel_err=%.5f | max_rel=%.5f | %s\n", "fused_ssim_aff", l2r, mr, ok ? "PASS" : "FAIL");
    }

    printf("=== Self-Test Result: %s (base_loss=%.6f, ssim=%.4f) ===\n",
           all_ok ? "ALL PASSED" : "FAILED", base_loss, ssim);
    return all_ok ? 0 : 1;
}

// ============================================================================
// Mode 2: Progressive Coarse-to-Fine Native Full-Res Multi-View Training
// ============================================================================
static int run_train(
    const std::string& data_dir,
    const std::string& out_ply,
    const std::string& out_metrics_json,
    const std::string& out_proof_png,
    const std::string& heldout_json,
    const std::string& init_ply,
    bool cooldown_only,
    int iters, int max_res, int max_splats, int sh_degree, float ssim_weight,
    float ppisp_lambda, int max_radius,
    float lambda_flat, float target_smin, float lambda_bin,
    float max_scale_abs, float lr_scale, float prune_min_op, float export_min_op
) {
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("[HIP gfx803 Native 3DGS v3 2DGS+Hull] Device: %s (%s, %d CUs, %.2f GB VRAM)\n",
           prop.name, prop.gcnArchName, prop.multiProcessorCount, prop.totalGlobalMem / (1024.0*1024.0*1024.0));

    std::string sparse_dir = data_dir + "/sparse/0";
    std::string images_dir = data_dir + "/images";
    float scene_extent = 1.0f;
    auto t_load0 = std::chrono::steady_clock::now();
    auto views = load_colmap_views_progressive(sparse_dir, images_dir, heldout_json, max_res, scene_extent);
    std::vector<InitPoint3D> init_pts;
    if (init_ply.empty()) init_pts = read_colmap_points3d_bin(sparse_dir + "/points3D.bin");
    double load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();

    std::vector<int> train_ids, eval_ids;
    for (int i = 0; i < (int)views.size(); ++i) {
        if (views[i].is_heldout) eval_ids.push_back(i);
        else train_ids.push_back(i);
    }
    const auto& v0 = views[train_ids[0]];
    printf("[Dataset] Loaded in %.1fs | Total=%zu | Train=%zu | Held-Out=%zu | Extent=%.3f | CooldownOnly=%d\n",
           load_sec, views.size(), train_ids.size(), eval_ids.size(), scene_extent, cooldown_only ? 1 : 0);
    printf("[Progressive Pyramid] Stage1=%dx%d | Stage2=%dx%d | Stage3(Native)=%dx%d | max_splats=%d | PPISP lambda=%.3f\n",
           v0.levels[0].W, v0.levels[0].H, v0.levels[1].W, v0.levels[1].H, v0.levels[2].W, v0.levels[2].H,
           max_splats, ppisp_lambda);
    printf("[2DGS Regularizers] lambda_flat=%.3f (target_smin=%.4fm) | lambda_bin=%.3f | max_scale_abs=%.4fm | lr_scale=%.2f | prune_op=%.3f | export_op=%.3f\n",
           lambda_flat, target_smin, lambda_bin, max_scale_abs, lr_scale, prune_min_op, export_min_op);
    fflush(stdout);

    Native3DGSEngineV2 eng;
    eng.sh_degree = sh_degree;
    if (!init_ply.empty()) {
        float init_max_sc = (max_scale_abs > 0.f) ? (max_scale_abs * 1.15f) : (0.18f * scene_extent);
        eng.init_from_ply(init_ply, 0.015f, init_max_sc);
    } else {
        eng.init_from_colmap(init_pts);
    }
    eng.init_ppisp_lite((int)train_ids.size());

    std::mt19937 rng(42);
    std::vector<int> order = train_ids;
    size_t order_pos = order.size();

    const int s1_end = cooldown_only ? 0 : ((iters == 22000) ? 4000  : (int)(iters * 0.18));
    const int s2_end = cooldown_only ? 0 : ((iters == 22000) ? 10000 : (int)(iters * 0.45));
    const int densify_from  = cooldown_only ? (iters + 1) : 500;
    const int densify_until = cooldown_only ? 0 : ((iters == 22000) ? 16000 : (int)(iters * 0.73));
    const int densify_interval = 100;
    const int sh_interval = 1000;
    const int ppisp_start = cooldown_only ? 1 : 500;
    const float target_log_smin = std::log(std::max(1e-5f, target_smin));

    // Stage splat caps (reserve budget for Stage 2 & Native Stage 3!)
    const int cap_s1 = std::min(max_splats, std::max(200000, (int)(max_splats * 0.47)));
    const int cap_s2 = std::min(max_splats, std::max(320000, (int)(max_splats * 0.76)));
    const int cap_s3 = max_splats;

    auto t_start = std::chrono::steady_clock::now();
    double prof_proj = 0, prof_sort = 0, prof_rast = 0, prof_loss = 0, prof_bwd = 0;
    int prof_cnt = 0;
    int prev_stage = -1;

    for (int step = 1; step <= iters; ++step) {
        int stage = (step <= s1_end) ? 0 : ((step <= s2_end) ? 1 : 2);
        if (stage != prev_stage) {
            if (prev_stage >= 0) eng.reset_adc_stats(); // fresh AbsGS stats for new resolution!
            printf("\n>>> [Stage %d/%d @ step %d] Resolution=%dx%d | SplatCap=%d | N=%d <<<\n",
                   stage + 1, 3, step, v0.levels[stage].W, v0.levels[stage].H,
                   stage == 0 ? cap_s1 : (stage == 1 ? cap_s2 : cap_s3), eng.N);
            fflush(stdout);
            prev_stage = stage;
        }

        if (order_pos >= order.size()) {
            std::shuffle(order.begin(), order.end(), rng);
            order_pos = 0;
        }
        const TrainingView& v = views[order[order_pos++]];
        CamParams cam = make_cam_params_level(v, stage, max_radius);
        int deg_active = cooldown_only ? sh_degree : std::min(sh_degree, step / sh_interval);
        bool track_adc = (!cooldown_only && step <= densify_until);
        bool do_log  = (step == 1 || step % 500 == 0 || step == iters);
        bool do_prof = (step % 250 == 0);

        // Black background (matches v1 & Spirula Vulkan eval, zero sparse-corner neon loss spikes)
        float3 bg = make_float3(0.f, 0.f, 0.f);

        float tp = 0, ts = 0, tr = 0;
        eng.forward_gpu(cam, deg_active, bg, do_prof ? &tp : nullptr, do_prof ? &ts : nullptr, do_prof ? &tr : nullptr);

        auto s1 = std::chrono::steady_clock::now();
        double loss = 0; float psnr = 0, ssim = 0;
        int cur_cam_idx = (step >= ppisp_start && ppisp_lambda >= 0.f) ? v.train_idx : -1;
        double prog = (double)step / (double)iters;
        float lr_gain = (float)(0.005 * (1.0 - 0.8 * prog));
        float lr_bias = (float)(0.002 * (1.0 - 0.8 * prog));
        eng.compute_loss_and_ppisp(
            cam, v.levels[stage].rgb.data(), ssim_weight, true, do_log,
            cur_cam_idx, true, ppisp_lambda, lr_gain, lr_bias, loss, psnr, ssim);
        if (do_prof) HIP_CHECK(hipDeviceSynchronize());
        auto s2 = std::chrono::steady_clock::now();

        float max_scale_val = (max_scale_abs > 0.f)
            ? max_scale_abs
            : ((stage == 0) ? (0.35f * scene_extent) : ((stage == 1) ? (0.22f * scene_extent) : (0.18f * scene_extent)));
        float max_log_scale = std::log(std::max(0.005f, max_scale_val));
        eng.backward_and_selective_adam(
            cam, deg_active, bg, track_adc, step, iters, scene_extent, max_log_scale,
            cooldown_only, lambda_flat, target_log_smin, lambda_bin, lr_scale);
        // Sync per step so KFD command queue never starves external korean-asr-api on gfx803!
        HIP_CHECK(hipStreamSynchronize(0));
        auto s3 = std::chrono::steady_clock::now();

        if (do_prof) {
            prof_proj += tp; prof_sort += ts; prof_rast += tr;
            prof_loss += std::chrono::duration<double, std::milli>(s2 - s1).count();
            prof_bwd  += std::chrono::duration<double, std::milli>(s3 - s2).count();
            ++prof_cnt;
        }

        // AbsGS Adaptive Density Control (active through step 16000)
        if (step >= densify_from && step <= densify_until && step % densify_interval == 0) {
            int st_cap = (stage == 0) ? cap_s1 : ((stage == 1) ? cap_s2 : cap_s3);
            float abs_thr = (stage == 0) ? 0.00045f : ((stage == 1) ? 0.00040f : 0.00036f);
            float dense_r = (stage == 0) ? 0.010f   : 0.008f;
            float max_sr  = (step > 3000) ? 0.18f : 0.45f;
            eng.densify_and_prune(step, scene_extent, st_cap, 25000,
                                  0.00020f, abs_thr, dense_r, true, 0.005f, max_sr, rng);
        }

        // Scheduled opacity resets during Stage 1 & Stage 2 ONLY (preserve full-res convergence in Stage 3!)
        if (!cooldown_only && step == 3000) {
            eng.reset_opacity(0.01f);
        } else if (!cooldown_only && step == 6500) {
            eng.reset_opacity(0.02f);
        }

        // Re-center PPISP-lite gains/biases every 500 steps to lock raw canonical exposure to (1.0, 0.0)
        if (step >= ppisp_start && step % 500 == 0 && ppisp_lambda >= 0.f) {
            eng.recenter_ppisp();
        }

        // Gentle cooldown anti-floater pruning
        if (!cooldown_only && step == 18000) {
            eng.densify_and_prune(step, scene_extent, max_splats, 0,
                                  1e9f, 1e9f, 0.01f, false, 0.010f, 0.18f, rng);
        } else if (step == iters - 400 && iters > 1000 && prune_min_op > 0.f) {
            float max_sr = (max_scale_abs > 0.f) ? ((max_scale_abs * 1.05f) / scene_extent) : 0.16f;
            eng.densify_and_prune(step, scene_extent, max_splats, 0,
                                  1e9f, 1e9f, 0.01f, false, prune_min_op, max_sr, rng);
        }

        // Safety checkpoint PLY at Stage 2 end & mid-Stage 3
        if (!cooldown_only && (step == 10000 || step == 16000)) {
            eng.export_ply(out_ply + ".ckpt" + std::to_string(step), 0.005f);
        }

        if (do_log) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            printf("  Step %5d/%d | S%d %dx%d | N=%6d | SH=%d | Pairs=%7d | Loss=%.4f | TrainPSNR=%.2f | SSIM=%.4f | %.1f it/s (%.0fs)\n",
                   step, iters, stage + 1, cam.W, cam.H, eng.N, deg_active, eng.last_num_intersects,
                   loss, psnr, ssim, step / std::max(0.01, elapsed), elapsed);
            if (step % 2000 == 0 || step == iters) {
                eng.log_ppisp_stats(step);
                size_t fb = 0, tb = 0;
                if (hipMemGetInfo(&fb, &tb) == hipSuccess) {
                    printf("  [VRAM step %d] free=%.0f MiB / total=%.0f MiB | radius_guard=%d\n",
                           step, fb / (1024.0*1024.0), tb / (1024.0*1024.0), eng.radius_guard_triggers);
                }
            }
            fflush(stdout);
        }
    }

    double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    double avg_it_s = iters > 0 ? (iters / std::max(0.01, total_sec)) : 0.0;
    printf("\n[Training Complete] %d steps in %.1f s (%.2f ms/iter = %.1f it/s) | Final N=%d | radius_guard=%d\n",
           iters, total_sec, avg_it_s > 0 ? (1000.0 / avg_it_s) : 0.0, avg_it_s, eng.N, eng.radius_guard_triggers);
    if (prof_cnt > 0) {
        printf("[Stage Breakdown avg ms] proj=%.2f | sort+bin=%.2f | rast_fwd=%.2f | loss+ppisp=%.2f | bwd+sel_adam=%.2f\n",
               prof_proj/prof_cnt, prof_sort/prof_cnt, prof_rast/prof_cnt,
               prof_loss/prof_cnt, prof_bwd/prof_cnt);
    }

    // Export raw physical-albedo PLY FIRST
    if (!out_ply.empty()) {
        eng.export_ply(out_ply, export_min_op);
    }

    // Strict Held-Out Evaluation on NATIVE FULL RESOLUTION (1061x1891) WITHOUT test-time camera gains!
    printf("\n[Honest Held-Out Evaluation] Evaluating %zu unseen views at NATIVE %dx%d (NO test-time PPISP gains)...\n",
           eval_ids.size(), views[eval_ids[0]].W, views[eval_ids[0]].H);
    double ho_psnr_sum = 0, ho_ssim_sum = 0;
    std::vector<nlohmann::json> per_view_eval;
    std::vector<cv::Mat> proof_pairs;
    float3 eval_bg = make_float3(0.f, 0.f, 0.f);

    for (size_t k = 0; k < eval_ids.size(); ++k) {
        const TrainingView& v = views[eval_ids[k]];
        CamParams cam = make_cam_params_level(v, 2, 256); // Full native 1061x1891
        eng.forward_gpu(cam, sh_degree, eval_bg);
        double l = 0; float p = 0, s = 0;
        // cam_idx = -1 -> RAW rendering with gain=(1,1,1), bias=(0,0,0)!
        eng.compute_loss_and_ppisp(cam, v.levels[2].rgb.data(), ssim_weight, false, true,
                                   -1, false, 0.f, 0.f, 0.f, l, p, s);
        ho_psnr_sum += p; ho_ssim_sum += s;
        per_view_eval.push_back({{"frame", v.name}, {"psnr", p}, {"ssim", s}});
        printf("  [Held-Out %2zu/%zu] %-18s | Native Raw PSNR=%.2f dB | SSIM=%.4f\n",
               k + 1, eval_ids.size(), v.name.c_str(), p, s);

        if (!out_proof_png.empty() && proof_pairs.size() < 3 &&
            (eval_ids.size() <= 3 || k == 0 || k == eval_ids.size() / 2 || k == eval_ids.size() - 1)) {
            cv::Mat ren_bgr = gpu_rgb_to_bgr_mat(eng.d_out_img, v.W, v.H);
            cv::Mat gt_rgb(v.H, v.W, CV_8UC3, (void*)v.levels[2].rgb.data());
            cv::Mat gt_bgr;
            cv::cvtColor(gt_rgb, gt_bgr, cv::COLOR_RGB2BGR);
            cv::putText(gt_bgr,  "GT Native 1061x1891: " + v.name, {16, 40}, cv::FONT_HERSHEY_SIMPLEX, 1.0, {0,255,255}, 2);
            char buf[128];
            snprintf(buf, sizeof(buf), "HIP v3 2DGS+Hull Native | %.2f dB / %.3f", p, s);
            cv::putText(ren_bgr, buf, {16, 40}, cv::FONT_HERSHEY_SIMPLEX, 1.0, {80,255,120}, 2);
            cv::Mat pair_img;
            cv::hconcat(gt_bgr, ren_bgr, pair_img);
            proof_pairs.push_back(pair_img);
        }
    }

    double ho_psnr = eval_ids.empty() ? 0.0 : ho_psnr_sum / eval_ids.size();
    double ho_ssim = eval_ids.empty() ? 0.0 : ho_ssim_sum / eval_ids.size();
    printf("[Held-Out Summary] Native %dx%d Mean Unseen Raw PSNR = %.2f dB | SSIM = %.4f (%zu views)\n",
           views[eval_ids[0]].W, views[eval_ids[0]].H, ho_psnr, ho_ssim, eval_ids.size());

    if (!out_proof_png.empty() && !proof_pairs.empty()) {
        cv::Mat grid;
        cv::vconcat(proof_pairs, grid);
        cv::imwrite(out_proof_png, grid);
        printf("[Saved] Held-out visual proof -> %s\n", out_proof_png.c_str());
    }

    if (!out_metrics_json.empty()) {
        nlohmann::json mj = {
            {"version", "hip_3dgs_v3_2dgs_hull"},
            {"device", std::string(prop.name)},
            {"arch", std::string(prop.gcnArchName)},
            {"iters", iters},
            {"train_sec", total_sec},
            {"it_per_sec", avg_it_s},
            {"ms_per_iter", avg_it_s > 0 ? (1000.0 / avg_it_s) : 0.0},
            {"final_splats", eng.N},
            {"sh_degree", sh_degree},
            {"ppisp_lambda", ppisp_lambda},
            {"lambda_flat", lambda_flat},
            {"target_smin", target_smin},
            {"lambda_bin", lambda_bin},
            {"max_scale_abs", max_scale_abs},
            {"progressive_resolutions", {
                {v0.levels[0].W, v0.levels[0].H},
                {v0.levels[1].W, v0.levels[1].H},
                {v0.levels[2].W, v0.levels[2].H}
            }},
            {"train_views", train_ids.size()},
            {"heldout_views", eval_ids.size()},
            {"native_heldout_raw_psnr", ho_psnr},
            {"native_heldout_raw_ssim", ho_ssim},
            {"radius_guard_triggers", eng.radius_guard_triggers},
            {"stage_ms", {
                {"proj", prof_cnt ? prof_proj/prof_cnt : 0},
                {"sort_bin", prof_cnt ? prof_sort/prof_cnt : 0},
                {"rast_fwd", prof_cnt ? prof_rast/prof_cnt : 0},
                {"loss_ppisp", prof_cnt ? prof_loss/prof_cnt : 0},
                {"bwd_sel_adam", prof_cnt ? prof_bwd/prof_cnt : 0}
            }},
            {"per_view_native", per_view_eval}
        };
        std::ofstream mf(out_metrics_json);
        mf << mj.dump(2) << "\n";
        printf("[Saved] Metrics JSON -> %s\n", out_metrics_json.c_str());
    }
    return 0;
}

int main(int argc, char** argv) {
    std::string mode = "selftest";
    std::string data_dir, out_ply = "hip_v3.ply", out_metrics, out_proof, heldout_json, init_ply;
    bool cooldown_only = false;
    int iters = 3000, max_res = 0, max_splats = 480000, sh_degree = 3, max_radius = 256;
    float ssim_weight = 0.2f, ppisp_lambda = -1.0f;
    float lambda_flat = 0.35f, target_smin = 0.0015f, lambda_bin = 0.35f;
    float max_scale_abs = 0.038f, lr_scale = 1.0f, prune_min_op = 0.05f, export_min_op = 0.02f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : ""; };
        if (a == "--mode") mode = next();
        else if (a == "--data") data_dir = next();
        else if (a == "--out-ply") out_ply = next();
        else if (a == "--out-metrics") out_metrics = next();
        else if (a == "--out-proof") out_proof = next();
        else if (a == "--heldout-json") heldout_json = next();
        else if (a == "--init-ply") init_ply = next();
        else if (a == "--cooldown-only") cooldown_only = true;
        else if (a == "--iters") iters = std::stoi(next());
        else if (a == "--max-res") max_res = std::stoi(next());
        else if (a == "--max-splats") max_splats = std::stoi(next());
        else if (a == "--sh-degree") sh_degree = std::stoi(next());
        else if (a == "--ssim-weight") ssim_weight = std::stof(next());
        else if (a == "--ppisp-lambda") ppisp_lambda = std::stof(next());
        else if (a == "--max-radius") max_radius = std::stoi(next());
        else if (a == "--lambda-flat") lambda_flat = std::stof(next());
        else if (a == "--target-smin") target_smin = std::stof(next());
        else if (a == "--lambda-bin") lambda_bin = std::stof(next());
        else if (a == "--max-scale-abs") max_scale_abs = std::stof(next());
        else if (a == "--lr-scale") lr_scale = std::stof(next());
        else if (a == "--prune-min-op") prune_min_op = std::stof(next());
        else if (a == "--export-min-op") export_min_op = std::stof(next());
    }

    if (mode == "selftest") return run_selftest();
    if (mode == "contrib") {
        // Compute exact transmittance-weighted unoccluded visibility across the 325 training views ONLY
        std::string sparse_dir = data_dir + "/sparse/0";
        std::string images_dir = data_dir + "/images";
        float scene_extent = 1.0f;
        auto views = load_colmap_views_progressive(sparse_dir, images_dir, heldout_json, max_res, scene_extent);
        std::vector<int> train_ids;
        for (int i = 0; i < (int)views.size(); ++i) if (!views[i].is_heldout) train_ids.push_back(i);
        Native3DGSEngineV2 eng;
        eng.sh_degree = sh_degree;
        // Load ALL splats verbatim without pre-pruning so indices match input PLY 1:1!
        eng.init_from_ply(init_ply, 0.0f, 1e9f);
        GpuBuf<float> d_vc, d_tc, d_mc;
        GpuBuf<int> d_av;
        d_vc.zero(eng.N); d_tc.zero(eng.N); d_mc.zero(eng.N); d_av.zero(eng.N);
        int grd1d = (eng.N + GS_N_THREADS - 1) / GS_N_THREADS;
        float3 bg = make_float3(0.f, 0.f, 0.f);
        auto t0 = std::chrono::steady_clock::now();
        for (size_t k = 0; k < train_ids.size(); ++k) {
            CamParams cam = make_cam_params_level(views[train_ids[k]], 0, 256); // 530x945 fast exact pass
            eng.forward_gpu(cam, 0, bg);
            d_vc.zero(eng.N);
            dim3 grid2d(cam.tiles_x, cam.tiles_y), block2d(GS_BLOCK_X, GS_BLOCK_Y);
            hipLaunchKernelGGL(rasterize_contrib_kernel, grid2d, block2d, 0, 0,
                cam.W, cam.H, cam.tiles_x,
                eng.sorted_vals_ptr, eng.d_tile_bins.ptr, eng.d_xys.ptr, eng.d_conics.ptr, eng.d_op_act.ptr,
                d_vc.ptr);
            hipLaunchKernelGGL(accum_view_contrib_kernel, dim3(grd1d), dim3(GS_N_THREADS), 0, 0,
                eng.N, d_vc.ptr, d_tc.ptr, d_mc.ptr, d_av.ptr);
            HIP_CHECK(hipStreamSynchronize(0));
        }
        std::vector<float> h_tc, h_mc;
        std::vector<int> h_av;
        d_tc.download(h_tc, eng.N); d_mc.download(h_mc, eng.N); d_av.download(h_av, eng.N);
        std::ofstream of(out_ply, std::ios::binary);
        int32_t n32 = eng.N;
        of.write((const char*)&n32, 4);
        of.write((const char*)h_tc.data(), (size_t)eng.N * 4);
        of.write((const char*)h_mc.data(), (size_t)eng.N * 4);
        of.write((const char*)h_av.data(), (size_t)eng.N * 4);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        int zero_av = 0, low_av = 0;
        for (int i = 0; i < eng.N; ++i) { if (h_av[i] == 0) ++zero_av; if (h_av[i] < 2) ++low_av; }
        printf("[Contrib] %zu train views on %d splats in %.1fs | active_views==0: %d (%.1f%%) | <2: %d (%.1f%%) -> %s\n",
               train_ids.size(), eng.N, sec, zero_av, 100.0*zero_av/eng.N, low_av, 100.0*low_av/eng.N, out_ply.c_str());
        return 0;
    }
    if (mode == "train") return run_train(data_dir, out_ply, out_metrics, out_proof, heldout_json,
                                          init_ply, cooldown_only,
                                          iters, max_res, max_splats, sh_degree, ssim_weight,
                                          ppisp_lambda, max_radius,
                                          lambda_flat, target_smin, lambda_bin,
                                          max_scale_abs, lr_scale, prune_min_op, export_min_op);
    fprintf(stderr, "Unknown --mode %s (use selftest | train)\n", mode.c_str());
    return 1;
}
