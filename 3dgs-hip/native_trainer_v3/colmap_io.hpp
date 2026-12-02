#pragma once
// COLMAP binary I/O + Multi-Resolution Progressive Pyramid Loader (OpenCV) +
// Nanoflann k-NN Scale Init + Standard 3DGS PLY I/O. Zero PyTorch dependency.

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <nanoflann.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

struct ColmapCamera {
    uint32_t id = 0;
    int model_id = 0;
    int width = 0, height = 0;
    double fx = 0, fy = 0, cx = 0, cy = 0;
};

struct ResLevel {
    int W = 0, H = 0;
    float fx = 0, fy = 0, cx = 0, cy = 0;
    std::vector<uint8_t> rgb; // H * W * 3, RGB uint8
};

struct TrainingView {
    std::string name;
    int cam_id = 0;
    int train_idx = -1; // 0..n_train-1 for training views, -1 for heldout
    // Native (highest loaded) resolution fields for backward compatibility
    int W = 0, H = 0;
    float fx = 0, fy = 0, cx = 0, cy = 0;
    float w2c[12] = {};
    float campos[3] = {};
    // Progressive pyramid: levels[0]=0.5x (530x945), levels[1]=0.75x (796x1418), levels[2]=1.0x (1061x1891)
    ResLevel levels[3];
    bool is_heldout = false;
};

struct InitPoint3D {
    float x, y, z;
    float r, g, b; // [0, 1]
};

static inline void qvec_to_rotmat(const double q[4], double R[9]) {
    double w = q[0], x = q[1], y = q[2], z = q[3];
    double n = 1.0 / std::sqrt(w * w + x * x + y * y + z * z + 1e-18);
    w *= n; x *= n; y *= n; z *= n;
    R[0] = 1.0 - 2.0 * (y * y + z * z); R[1] = 2.0 * (x * y - w * z);       R[2] = 2.0 * (x * z + w * y);
    R[3] = 2.0 * (x * y + w * z);       R[4] = 1.0 - 2.0 * (x * x + z * z); R[5] = 2.0 * (y * z - w * x);
    R[6] = 2.0 * (x * z - w * y);       R[7] = 2.0 * (y * z + w * x);       R[8] = 1.0 - 2.0 * (x * x + y * y);
}

static inline std::set<std::string> load_heldout_set(const std::string& json_path) {
    std::set<std::string> out;
    if (json_path.empty() || !fs::exists(json_path)) return out;
    std::ifstream f(json_path);
    nlohmann::json j;
    f >> j;
    auto push_arr = [&](const nlohmann::json& arr) {
        if (!arr.is_array()) return;
        for (const auto& el : arr) {
            if (el.is_string()) {
                std::string s = el.get<std::string>();
                out.insert(s);
                out.insert(fs::path(s).filename().string());
            }
        }
    };
    if (j.is_array()) {
        push_arr(j);
    } else if (j.is_object()) {
        for (const char* key : {"heldout_frames", "heldout", "eval_frames", "test_frames", "frames", "val_frames"}) {
            if (j.contains(key)) push_arr(j[key]);
        }
    }
    return out;
}

static inline std::unordered_map<uint32_t, ColmapCamera> read_colmap_cameras_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + path);
    uint64_t ncam = 0;
    f.read((char*)&ncam, 8);
    std::unordered_map<uint32_t, ColmapCamera> cams;
    static const int kNumParams[] = {3, 4, 4, 5, 8, 8, 12, 5, 4, 5, 12};
    for (uint64_t i = 0; i < ncam; ++i) {
        uint32_t cid = 0; int32_t mid = 0; uint64_t w = 0, h = 0;
        f.read((char*)&cid, 4);
        f.read((char*)&mid, 4);
        f.read((char*)&w, 8);
        f.read((char*)&h, 8);
        int np = (mid >= 0 && mid < 11) ? kNumParams[mid] : 4;
        std::vector<double> p(np);
        f.read((char*)p.data(), np * sizeof(double));
        ColmapCamera c;
        c.id = cid; c.model_id = mid; c.width = (int)w; c.height = (int)h;
        if (mid == 0 || mid == 2 || mid == 3) {
            c.fx = p[0]; c.fy = p[0]; c.cx = p[1]; c.cy = p[2];
        } else {
            c.fx = p[0]; c.fy = p[1]; c.cx = p[2]; c.cy = p[3];
        }
        cams[cid] = c;
    }
    return cams;
}

static inline ResLevel make_res_level(const cv::Mat& rgb_full, const ColmapCamera& cam, int target_W, int target_H) {
    ResLevel lv;
    lv.W = target_W;
    lv.H = target_H;
    double sx = (double)target_W / (double)cam.width;
    double sy = (double)target_H / (double)cam.height;
    lv.fx = (float)(cam.fx * sx);
    lv.fy = (float)(cam.fy * sy);
    lv.cx = (float)(cam.cx * sx);
    lv.cy = (float)(cam.cy * sy);
    lv.rgb.resize((size_t)target_W * target_H * 3);
    if (rgb_full.cols == target_W && rgb_full.rows == target_H) {
        std::memcpy(lv.rgb.data(), rgb_full.data, lv.rgb.size());
    } else {
        cv::Mat resized;
        cv::resize(rgb_full, resized, cv::Size(target_W, target_H), 0, 0, cv::INTER_AREA);
        std::memcpy(lv.rgb.data(), resized.data, lv.rgb.size());
    }
    return lv;
}

static inline std::vector<TrainingView> load_colmap_views_progressive(
    const std::string& sparse_dir,
    const std::string& images_dir,
    const std::string& heldout_json,
    int max_res,
    float& out_scene_extent
) {
    auto cams = read_colmap_cameras_bin(sparse_dir + "/cameras.bin");
    auto heldout = load_heldout_set(heldout_json);

    std::ifstream f(sparse_dir + "/images.bin", std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + sparse_dir + "/images.bin");
    uint64_t nimg = 0;
    f.read((char*)&nimg, 8);

    std::vector<TrainingView> views;
    views.reserve((size_t)nimg);

    for (uint64_t i = 0; i < nimg; ++i) {
        uint32_t img_id = 0, cam_id = 0;
        double q[4], t[3];
        f.read((char*)&img_id, 4);
        f.read((char*)q, 32);
        f.read((char*)t, 24);
        f.read((char*)&cam_id, 4);
        std::string name;
        char ch = 0;
        while (f.read(&ch, 1) && ch != '\0') name.push_back(ch);
        uint64_t npts2d = 0;
        f.read((char*)&npts2d, 8);
        f.seekg((std::streamoff)(npts2d * 24), std::ios::cur);

        std::string img_path = images_dir + "/" + name;
        if (!fs::exists(img_path)) {
            std::string bn = fs::path(name).filename().string();
            if (fs::exists(images_dir + "/" + bn)) img_path = images_dir + "/" + bn;
            else continue;
        }
        cv::Mat bgr = cv::imread(img_path, cv::IMREAD_COLOR);
        if (bgr.empty()) continue;

        const ColmapCamera& cam = cams.at(cam_id);
        int W = bgr.cols, H = bgr.rows;
        if (max_res > 0 && std::max(W, H) > max_res) {
            double r = (double)max_res / (double)std::max(W, H);
            int nW = std::max(16, (int)std::round(W * r));
            int nH = std::max(16, (int)std::round(H * r));
            cv::Mat resized;
            cv::resize(bgr, resized, cv::Size(nW, nH), 0, 0, cv::INTER_AREA);
            bgr = resized;
            W = nW; H = nH;
        }

        cv::Mat rgb_mat;
        cv::cvtColor(bgr, rgb_mat, cv::COLOR_BGR2RGB);

        TrainingView v;
        v.name = fs::path(name).filename().string();
        v.cam_id = (int)cam_id;
        v.is_heldout = (heldout.count(name) > 0 || heldout.count(v.name) > 0);

        // 3 progressive pyramid levels: 0.5x (530x945), 0.75x (796x1418), 1.0x (1061x1891)
        int w0 = std::max(16, (int)std::floor(W * 0.50));
        int h0 = std::max(16, (int)std::floor(H * 0.50));
        int w1 = std::max(16, (int)std::round(W * 0.75));
        int h1 = std::max(16, (int)std::round(H * 0.75));

        if (!v.is_heldout) {
            v.levels[0] = make_res_level(rgb_mat, cam, w0, h0);
            v.levels[1] = make_res_level(rgb_mat, cam, w1, h1);
            v.levels[2] = make_res_level(rgb_mat, cam, W, H);
        } else {
            // Heldout views only need native full-res level[2]
            v.levels[2] = make_res_level(rgb_mat, cam, W, H);
        }

        v.W  = v.levels[2].W;  v.H  = v.levels[2].H;
        v.fx = v.levels[2].fx; v.fy = v.levels[2].fy;
        v.cx = v.levels[2].cx; v.cy = v.levels[2].cy;

        double R[9];
        qvec_to_rotmat(q, R);
        v.w2c[0] = (float)R[0]; v.w2c[1] = (float)R[1]; v.w2c[2]  = (float)R[2]; v.w2c[3]  = (float)t[0];
        v.w2c[4] = (float)R[3]; v.w2c[5] = (float)R[4]; v.w2c[6]  = (float)R[5]; v.w2c[7]  = (float)t[1];
        v.w2c[8] = (float)R[6]; v.w2c[9] = (float)R[7]; v.w2c[10] = (float)R[8]; v.w2c[11] = (float)t[2];

        v.campos[0] = (float)(-(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]));
        v.campos[1] = (float)(-(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]));
        v.campos[2] = (float)(-(R[2] * t[0] + R[5] * t[1] + R[8] * t[2]));

        views.push_back(std::move(v));
    }

    std::sort(views.begin(), views.end(), [](const TrainingView& a, const TrainingView& b) {
        return a.name < b.name;
    });

    if (heldout.empty() && views.size() >= 20) {
        for (size_t i = 0; i < views.size(); ++i) {
            if (i % 20 == 0) views[i].is_heldout = true;
        }
    }

    int tidx = 0;
    for (auto& v : views) {
        if (!v.is_heldout) v.train_idx = tidx++;
        else v.train_idx = -1;
    }

    double cx = 0, cy = 0, cz = 0;
    for (const auto& v : views) { cx += v.campos[0]; cy += v.campos[1]; cz += v.campos[2]; }
    if (!views.empty()) { cx /= views.size(); cy /= views.size(); cz /= views.size(); }
    double max_d = 0.0;
    for (const auto& v : views) {
        double dx = v.campos[0] - cx, dy = v.campos[1] - cy, dz = v.campos[2] - cz;
        max_d = std::max(max_d, std::sqrt(dx * dx + dy * dy + dz * dz));
    }
    out_scene_extent = std::max(1.0f, (float)(max_d * 1.1));
    return views;
}

static inline std::vector<InitPoint3D> read_colmap_points3d_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open " + path);
    uint64_t npts = 0;
    f.read((char*)&npts, 8);
    std::vector<InitPoint3D> pts;
    pts.reserve((size_t)npts);
    for (uint64_t i = 0; i < npts; ++i) {
        uint64_t pid = 0;
        double xyz[3], err = 0;
        uint8_t rgb[3];
        uint64_t track_len = 0;
        f.read((char*)&pid, 8);
        f.read((char*)xyz, 24);
        f.read((char*)rgb, 3);
        f.read((char*)&err, 8);
        f.read((char*)&track_len, 8);
        f.seekg((std::streamoff)(track_len * 8), std::ios::cur);
        pts.push_back({(float)xyz[0], (float)xyz[1], (float)xyz[2],
                       rgb[0] / 255.f, rgb[1] / 255.f, rgb[2] / 255.f});
    }
    return pts;
}

struct PtCloudAdaptor {
    const std::vector<InitPoint3D>& pts;
    inline size_t kdtree_get_point_count() const { return pts.size(); }
    inline float kdtree_get_pt(const size_t idx, const size_t dim) const {
        return dim == 0 ? pts[idx].x : (dim == 1 ? pts[idx].y : pts[idx].z);
    }
    template <class BBOX> bool kdtree_get_bbox(BBOX&) const { return false; }
};

static inline std::vector<float> compute_knn_init_log_scales(const std::vector<InitPoint3D>& pts) {
    const size_t N = pts.size();
    std::vector<float> log_scales(N, -4.0f);
    if (N < 4) return log_scales;

    PtCloudAdaptor adaptor{pts};
    using KDTree = nanoflann::KDTreeSingleIndexAdaptor<
        nanoflann::L2_Simple_Adaptor<float, PtCloudAdaptor>, PtCloudAdaptor, 3>;
    KDTree tree(3, adaptor, {10});
    tree.buildIndex();

    for (size_t i = 0; i < N; ++i) {
        float q[3] = {pts[i].x, pts[i].y, pts[i].z};
        uint32_t ret_idx[4];
        float out_dist_sq[4];
        size_t found = tree.knnSearch(q, 4, ret_idx, out_dist_sq);
        float sum_d2 = 0.f; int cnt = 0;
        for (size_t k = 1; k < found; ++k) { sum_d2 += out_dist_sq[k]; ++cnt; }
        float mean_d2 = (cnt > 0) ? std::max(1e-7f, sum_d2 / cnt) : 1e-4f;
        log_scales[i] = std::min(std::max(0.5f * std::log(mean_d2), -9.0f), 0.2f);
    }
    return log_scales;
}

static inline void save_3dgs_ply(
    const std::string& path,
    int N,
    const float* means3d,
    const float* log_scales,
    const float* quats,
    const float* op_logits,
    const float* sh_dc,
    const float* sh_rest,
    int sh_degree = 3
) {
    const int n_rest_bases = (sh_degree == 0) ? 0 : (sh_degree == 1 ? 3 : (sh_degree == 2 ? 8 : 15));
    const int n_rest_floats = n_rest_bases * 3;
    std::ofstream o(path, std::ios::binary);
    o << "ply\nformat binary_little_endian 1.0\n";
    o << "comment Generated by hip_3dgs_v2 (gfx803 Zero-PyTorch AbsGS+PPISP-lite Full-Res)\n";
    o << "element vertex " << N << "\n";
    o << "property float x\nproperty float y\nproperty float z\n";
    o << "property float nx\nproperty float ny\nproperty float nz\n";
    for (int i = 0; i < 3; ++i) o << "property float f_dc_" << i << "\n";
    for (int i = 0; i < n_rest_floats; ++i) o << "property float f_rest_" << i << "\n";
    o << "property float opacity\n";
    o << "property float scale_0\nproperty float scale_1\nproperty float scale_2\n";
    o << "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n";
    o << "end_header\n";

    float zeros[3] = {0.f, 0.f, 0.f};
    std::vector<float> rest_inria(n_rest_floats);
    for (int i = 0; i < N; ++i) {
        o.write((const char*)&means3d[i * 3], 12);
        o.write((const char*)zeros, 12);
        o.write((const char*)&sh_dc[i * 3], 12);
        for (int c = 0; c < 3; ++c) {
            for (int b = 0; b < n_rest_bases; ++b) {
                rest_inria[c * n_rest_bases + b] = sh_rest[i * 45 + b * 3 + c];
            }
        }
        if (n_rest_floats > 0) o.write((const char*)rest_inria.data(), n_rest_floats * sizeof(float));
        o.write((const char*)&op_logits[i], 4);
        o.write((const char*)&log_scales[i * 3], 12);
        float qw = quats[i * 4 + 0], qx = quats[i * 4 + 1], qy = quats[i * 4 + 2], qz = quats[i * 4 + 3];
        float inv_n = 1.0f / std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz + 1e-12f);
        float qn[4] = {qw * inv_n, qx * inv_n, qy * inv_n, qz * inv_n};
        o.write((const char*)qn, 16);
    }
    o.close();
}

static inline int load_3dgs_ply(
    const std::string& path,
    std::vector<float>& means3d,
    std::vector<float>& log_scales,
    std::vector<float>& quats,
    std::vector<float>& op_logits,
    std::vector<float>& sh_dc,
    std::vector<float>& sh_rest
) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open PLY " + path);
    std::string line;
    int N = 0, n_rest_floats = 0;
    while (std::getline(f, line)) {
        if (line.rfind("element vertex ", 0) == 0) N = std::stoi(line.substr(15));
        else if (line.rfind("property float f_rest_", 0) == 0) ++n_rest_floats;
        else if (line == "end_header" || line == "end_header\r") break;
    }
    if (N <= 0) throw std::runtime_error("Empty/invalid PLY: " + path);
    const int n_rest_bases = n_rest_floats / 3;
    means3d.resize((size_t)N * 3);
    log_scales.resize((size_t)N * 3);
    quats.resize((size_t)N * 4);
    op_logits.resize(N);
    sh_dc.resize((size_t)N * 3);
    sh_rest.assign((size_t)N * 45, 0.f);

    float dummy[3];
    std::vector<float> rest_inria(n_rest_floats);
    for (int i = 0; i < N; ++i) {
        f.read((char*)&means3d[i * 3], 12);
        f.read((char*)dummy, 12);
        f.read((char*)&sh_dc[i * 3], 12);
        if (n_rest_floats > 0) {
            f.read((char*)rest_inria.data(), n_rest_floats * sizeof(float));
            // Transpose Inria [3, n_rest_bases] -> [15, 3]
            for (int c = 0; c < 3; ++c) {
                for (int b = 0; b < std::min(15, n_rest_bases); ++b) {
                    sh_rest[i * 45 + b * 3 + c] = rest_inria[c * n_rest_bases + b];
                }
            }
        }
        f.read((char*)&op_logits[i], 4);
        f.read((char*)&log_scales[i * 3], 12);
        f.read((char*)&quats[i * 4], 16);
    }
    return N;
}
