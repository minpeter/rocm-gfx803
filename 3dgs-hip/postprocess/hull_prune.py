#!/usr/bin/env python3
"""Phase 1 & Mid-Cooldown Multi-Criteria Geometric Hull + Unoccluded Visibility + Scale
Floater Surgery + Tangent-Plane Subdivision for HIP v3 (2DGS+Hull Native ROCm gfx803).

Combines:
  1. Dense room surface hull KD-tree from a COLMAP-aligned photogrammetry mesh
     (e.g., `work/mesh_photobake/repaired_welded_colmap.ply`, verified ~4.7 mm median alignment).
  2. Exact training-view unoccluded transmittance-weighted visibility (`--contrib-bin` from
     `hip_3dgs_v3 --mode contrib`, strictly excluding held-out views).
  3. Multi-criteria OOD floater surgery eliminating cotton-candy outer clouds, spikes,
     foreground fog, and dead haze while protecting genuine unoccluded distant
     surfaces where TSDF/mesh had gaps.
  4. Tangent-plane subdivision of surviving opaque wall splats (`s_max > 0.036 m`) into crisp
     flat discs so `s_max <= 0.038 m` holds strictly with zero wall holes.
"""
import argparse
import json
import os
import struct
import time
from pathlib import Path

import numpy as np
import trimesh
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

# Override via CLI flags (--mesh, --sparse-dir, --heldout-json) or GS_WORK_ROOT env var.
ROOT = Path(os.environ.get("GS_WORK_ROOT", "."))
DEFAULT_MESH = ROOT / "work/mesh_photobake/repaired_welded_colmap.ply"
DEFAULT_SPARSE = ROOT / "work/dataset_fullroom_undist/sparse/0"
DEFAULT_HELDOUT = ROOT / "work/dataset_fullroom_undist/heldout_frames.json"


def qvec_to_rotmat(q):
    w, x, y, z = q
    n = np.sqrt(w * w + x * x + y * y + z * z) + 1e-18
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def read_colmap_cameras_bin(path):
    k_num_params = [3, 4, 4, 5, 8, 8, 12, 5, 4, 5, 12]
    cams = {}
    with open(path, "rb") as f:
        ncam = struct.unpack("<Q", f.read(8))[0]
        for _ in range(ncam):
            cid, mid, w, h = struct.unpack("<IiQQ", f.read(24))
            np_cnt = k_num_params[mid] if 0 <= mid < len(k_num_params) else 4
            p = struct.unpack(f"<{np_cnt}d", f.read(8 * np_cnt))
            if mid in (0, 2, 3):
                fx = fy = p[0]
                cx, cy = p[1], p[2]
            else:
                fx, fy, cx, cy = p[0], p[1], p[2], p[3]
            cams[cid] = (w, h, fx, fy, cx, cy)
    return cams


def read_train_cameras(sparse_dir, heldout_json):
    cams = read_colmap_cameras_bin(sparse_dir / "cameras.bin")
    heldout = set()
    if heldout_json and str(heldout_json):
        with open(heldout_json, "r") as f:
            ho_data = json.load(f)
        if isinstance(ho_data, list):
            heldout = set(ho_data)
        else:
            heldout = set(ho_data.get("heldout_frames", []))

    train_cams = []
    cam_centers = []
    skipped_ho = 0
    with open(sparse_dir / "images.bin", "rb") as f:
        nimg = struct.unpack("<Q", f.read(8))[0]
        for _ in range(nimg):
            _img_id = struct.unpack("<I", f.read(4))[0]
            qvec = struct.unpack("<4d", f.read(32))
            tvec = struct.unpack("<3d", f.read(24))
            cam_id = struct.unpack("<I", f.read(4))[0]
            name_bytes = bytearray()
            while True:
                c = f.read(1)
                if c == b"\x00" or not c:
                    break
                name_bytes.extend(c)
            name = name_bytes.decode("utf-8")
            npts2d = struct.unpack("<Q", f.read(8))[0]
            f.seek(npts2d * 24, 1)

            if name in heldout or os.path.basename(name) in heldout:
                skipped_ho += 1
                continue
            R = qvec_to_rotmat(qvec)
            t = np.array(tvec, dtype=np.float64)
            w, h, fx, fy, cx, cy = cams[cam_id]
            train_cams.append((R, t, w, h, fx, fy, cx, cy))
            cam_centers.append(-R.T @ t)

    return train_cams, np.array(cam_centers, dtype=np.float64), skipped_ho


def read_colmap_points3d_bin(path):
    pts, errs, tlens = [], [], []
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            f.read(8)
            xyz = struct.unpack("<3d", f.read(24))
            f.read(3)
            err = struct.unpack("<d", f.read(8))[0]
            tlen = struct.unpack("<Q", f.read(8))[0]
            f.seek(tlen * 8, 1)
            pts.append(xyz)
            errs.append(err)
            tlens.append(tlen)
    return np.array(pts, dtype=np.float64), np.array(errs, dtype=np.float64), np.array(tlens, dtype=np.int32)


def compute_n_vis(xyz, train_cams, z_min=0.15, z_max=6.5):
    N = len(xyz)
    n_vis = np.zeros(N, dtype=np.int32)
    xyz32 = xyz.astype(np.float32)
    for R, t, w, h, fx, fy, cx, cy in train_cams:
        R32 = R.astype(np.float32)
        t32 = t.astype(np.float32)
        cam_p = xyz32 @ R32.T + t32
        z = cam_p[:, 2]
        m = (z > z_min) & (z < z_max)
        if not np.any(m):
            continue
        idx = np.nonzero(m)[0]
        inv_z = 1.0 / z[idx]
        u = cam_p[idx, 0] * inv_z * fx + cx
        v = cam_p[idx, 1] * inv_z * fy + cy
        in_b = (u >= 0.0) & (u < w) & (v >= 0.0) & (v < h)
        n_vis[idx[in_b]] += 1
    return n_vis


def build_surface_hull(mesh_path, sparse_dir, n_samples=1500000, include_colmap=True):
    t0 = time.time()
    np.random.seed(42)
    mesh = trimesh.load(str(mesh_path), force="mesh")
    mv = np.asarray(mesh.vertices, dtype=np.float64)
    assert len(mv) > 10000 and np.ptp(mv) > 1.0, f"Invalid mesh vertices from {mesh_path}"
    surf_pts, _ = trimesh.sample.sample_surface(mesh, n_samples)
    hull_pts = np.vstack([mv, surf_pts])
    tree_mesh = cKDTree(hull_pts)

    pts_c, errs_c, tlens_c = read_colmap_points3d_bin(sparse_dir / "points3D.bin")
    d_c, _ = tree_mesh.query(pts_c, workers=-1)
    med_c = float(np.median(d_c))
    p90_c = float(np.quantile(d_c, 0.90))
    print(f"[Hull] Mesh {mesh_path.name}: {len(mv):,} verts + {n_samples:,} samples | "
          f"COLMAP alignment median={med_c*1000:.2f} mm, p90={p90_c*1000:.2f} mm ({time.time()-t0:.1f}s)")
    assert med_c < 0.02, f"Mesh-COLMAP alignment mismatch! median={med_c:.4f} m"

    if include_colmap:
        good_c = pts_c[(d_c <= 0.12) & (tlens_c >= 4) & (errs_c < 1.2)]
        hull_all = np.vstack([hull_pts, good_c])
        tree = cKDTree(hull_all)
        print(f"[Hull] Added {len(good_c):,} verified COLMAP points -> total {len(hull_all):,} hull pts")
    else:
        tree = tree_mesh

    return tree, {"mesh_verts": int(len(mv)), "mesh_samples": int(n_samples), "colmap_median_mm": round(med_c * 1000, 3)}


def subdivide_large_solid(kept_v, s_max_limit=0.036, child_cap=0.034):
    """Subdivide surviving opaque surface splats larger than s_max_limit along their
    tangent plane principal axes into crisp flat discs so s_max <= child_cap with 0 holes."""
    ls_k = np.column_stack([kept_v["scale_0"], kept_v["scale_1"], kept_v["scale_2"]]).astype(np.float64)
    s_k = np.exp(np.clip(ls_k, -20.0, 5.0))
    sm = s_k.max(axis=1)
    big_idx = np.nonzero(sm > s_max_limit)[0]
    if len(big_idx) == 0:
        return kept_v, 0, 0

    small_v = kept_v[sm <= s_max_limit]
    children = []
    for idx in big_idx:
        row = kept_v[idx]
        q = [float(row["rot_0"]), float(row["rot_1"]), float(row["rot_2"]), float(row["rot_3"])]
        R = qvec_to_rotmat(q)
        sc = np.exp([float(row["scale_0"]), float(row["scale_1"]), float(row["scale_2"])])
        order = np.argsort(sc)  # [min, mid, max]
        a1, a2 = order[2], order[1]
        n1 = min(4, max(2, int(np.ceil(sc[a1] / 0.030))))
        n2 = min(4, max(1, int(np.ceil(sc[a2] / 0.030)))) if sc[a2] > 0.032 else 1
        new_sc = sc.copy()
        new_sc[a1] = min(child_cap, sc[a1] / (0.65 * n1 + 0.35))
        if n2 > 1:
            new_sc[a2] = min(child_cap, sc[a2] / (0.65 * n2 + 0.35))
        new_sc = np.minimum(new_sc, child_cap)
        new_ls = np.log(np.maximum(new_sc, 1e-5))
        offs1 = np.linspace(-0.70 * sc[a1], 0.70 * sc[a1], n1) if n1 > 1 else [0.0]
        offs2 = np.linspace(-0.70 * sc[a2], 0.70 * sc[a2], n2) if n2 > 1 else [0.0]
        p0 = np.array([float(row["x"]), float(row["y"]), float(row["z"])], dtype=np.float64)
        for o1 in offs1:
            for o2 in offs2:
                nr = row.copy()
                p = p0 + R[:, a1] * o1 + R[:, a2] * o2
                nr["x"], nr["y"], nr["z"] = p[0], p[1], p[2]
                nr["scale_0"], nr["scale_1"], nr["scale_2"] = new_ls[0], new_ls[1], new_ls[2]
                children.append(nr)

    out = np.concatenate([small_v, np.array(children, dtype=kept_v.dtype)])
    return out, int(len(big_idx)), int(len(children))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-ply", required=True)
    ap.add_argument("--out-ply", required=True)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--contrib-bin", default="", help="Optional binary from hip_3dgs_v3 --mode contrib")
    ap.add_argument("--mesh", default=str(DEFAULT_MESH))
    ap.add_argument("--sparse-dir", default=str(DEFAULT_SPARSE))
    ap.add_argument("--heldout-json", default=str(DEFAULT_HELDOUT))
    ap.add_argument("--expected-train", type=int, default=0, help="Optional sanity check on train camera count (0 disables)")
    ap.add_argument("--expected-heldout", type=int, default=-1, help="Optional sanity check on excluded held-out view count (<0 disables)")
    ap.add_argument("--d-hull", type=float, default=0.075)
    ap.add_argument("--d-hull-far", type=float, default=0.65, help="Max d_hull for strongly unoccluded distant walls where TSDF had gaps")
    ap.add_argument("--d-cam-air", type=float, default=0.45, help="Never exempt d_hull>d_hull within d_cam < d_cam_air (kills foreground fog)")
    ap.add_argument("--far-min-tc", type=float, default=18.0)
    ap.add_argument("--far-min-av", type=int, default=3)
    ap.add_argument("--far-min-op", type=float, default=0.35)
    ap.add_argument("--s-max-kill", type=float, default=0.14, help="Hard kill threshold; surviving splats > subdivide-thresh are subdivided")
    ap.add_argument("--subdivide-thresh", type=float, default=0.036, help="Subdivide surviving solid splats > this (<=0 disables)")
    ap.add_argument("--s-mid-scale", type=float, default=0.025)
    ap.add_argument("--s-mid-op", type=float, default=0.45)
    ap.add_argument("--aspect", type=float, default=12.0)
    ap.add_argument("--min-op", type=float, default=0.08)
    ap.add_argument("--min-vis", type=int, default=2)
    ap.add_argument("--min-av", type=int, default=2)
    ap.add_argument("--min-tc", type=float, default=1.5)
    ap.add_argument("--clamp-smax", type=float, default=0.038)
    ap.add_argument("--n-samples", type=int, default=1500000)
    args = ap.parse_args()

    t_start = time.time()
    tree, hull_info = build_surface_hull(Path(args.mesh), Path(args.sparse_dir), n_samples=args.n_samples)
    heldout_path = Path(args.heldout_json) if args.heldout_json else None
    train_cams, cam_centers, skipped_ho = read_train_cameras(Path(args.sparse_dir), heldout_path)
    print(f"[Cameras] Loaded {len(train_cams)} train cameras (strictly excluded {skipped_ho} held-out views)")
    assert len(train_cams) > 0, "No training cameras loaded from COLMAP sparse dir"
    if args.expected_train > 0:
        assert len(train_cams) == args.expected_train, f"Expected {args.expected_train} train cams, got {len(train_cams)}"
    if args.expected_heldout >= 0:
        assert skipped_ho == args.expected_heldout, f"Expected {args.expected_heldout} held-out cams, got {skipped_ho}"

    pd = PlyData.read(args.in_ply)
    v = pd["vertex"].data
    N = len(v)
    xyz = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float64)
    ls = np.column_stack([v["scale_0"], v["scale_1"], v["scale_2"]]).astype(np.float64)
    s = np.exp(np.clip(ls, -20.0, 5.0))
    s_sorted = np.sort(s, axis=1)
    s_min, s_mid, s_max = s_sorted[:, 0], s_sorted[:, 1], s_sorted[:, 2]
    aspect = s_max / np.maximum(s_mid, 1e-5)
    op = 1.0 / (1.0 + np.exp(-np.clip(v["opacity"].astype(np.float64), -20.0, 20.0)))

    d_hull, _ = tree.query(xyz, workers=-1)
    d_cam, _ = cKDTree(cam_centers).query(xyz, workers=-1)
    n_vis = compute_n_vis(xyz, train_cams, z_min=0.15, z_max=6.5)

    has_contrib = bool(args.contrib_bin and os.path.exists(args.contrib_bin))
    if has_contrib:
        with open(args.contrib_bin, "rb") as f:
            nc = struct.unpack("<i", f.read(4))[0]
            assert nc == N, f"contrib-bin N={nc} != PLY N={N}"
            tc = np.frombuffer(f.read(N * 4), dtype=np.float32)
            mc = np.frombuffer(f.read(N * 4), dtype=np.float32)
            av = np.frombuffer(f.read(N * 4), dtype=np.int32)
    else:
        tc = np.full(N, 1e6, dtype=np.float32)
        av = np.full(N, 999, dtype=np.int32)

    c_nonfinite = ~np.all(np.isfinite(xyz), axis=1) | ~np.all(np.isfinite(ls), axis=1)
    c_op = op < args.min_op
    c_vis = (n_vis < args.min_vis) | (av < args.min_av) | (tc < args.min_tc)
    c_aspect = aspect > args.aspect
    c_fog_blob = (s_max > args.s_mid_scale) & (op < args.s_mid_op)
    c_smax = s_max > args.s_max_kill
    c_air_fg = (d_hull > 0.055) & (d_cam < args.d_cam_air)

    if has_contrib and args.d_hull_far > args.d_hull:
        far_exempt = (
            (d_hull <= args.d_hull_far)
            & (d_cam >= args.d_cam_air)
            & (av >= args.far_min_av)
            & (tc >= args.far_min_tc)
            & (op >= args.far_min_op)
            & (aspect <= 10.0)
        )
        c_hull = (d_hull > args.d_hull) & (~far_exempt)
        n_far_exempt = int(((d_hull > args.d_hull) & far_exempt).sum())
    else:
        c_hull = d_hull > args.d_hull
        n_far_exempt = 0

    kill = c_nonfinite | c_op | c_vis | c_aspect | c_fog_blob | c_smax | c_air_fg | c_hull
    keep = ~kill
    n_keep_pre = int(keep.sum())
    n_kill = int(kill.sum())

    print(f"\n[Floater Surgery] Input: {args.in_ply} (N={N:,}, contrib={has_contrib})")
    print(f"  d_hull > {args.d_hull:.3f} m (pruned)    : {int(c_hull.sum()):7,d} ({100*c_hull.mean():5.2f}%)  [exempted real distant walls: {n_far_exempt:,}]")
    print(f"  fg air (d>0.055 & dcam<{args.d_cam_air:.2f}): {int(c_air_fg.sum()):7,d} ({100*c_air_fg.mean():5.2f}%)")
    print(f"  s_max  > {args.s_max_kill:.3f} m             : {int(c_smax.sum()):7,d} ({100*c_smax.mean():5.2f}%)")
    print(f"  s_max>{args.s_mid_scale:.3f} & op<{args.s_mid_op:.2f}      : {int(c_fog_blob.sum()):7,d} ({100*c_fog_blob.mean():5.2f}%)")
    print(f"  aspect > {args.aspect:5.1f}               : {int(c_aspect.sum()):7,d} ({100*c_aspect.mean():5.2f}%)")
    print(f"  op     < {args.min_op:.3f}               : {int(c_op.sum()):7,d} ({100*c_op.mean():5.2f}%)")
    print(f"  vis/occluded (n_vis/av/tc)   : {int(c_vis.sum()):7,d} ({100*c_vis.mean():5.2f}%)")
    print(f"  ----------------------------------------------------")
    print(f"  TOTAL PRUNED                 : {n_kill:7,d} ({100*n_kill/N:5.2f}%)")
    print(f"  SURVIVING (pre-subdivide)    : {n_keep_pre:7,d} ({100*n_keep_pre/N:5.2f}%)")

    kept_v = v[keep].copy()
    n_sub_parents, n_sub_children = 0, 0
    if args.subdivide_thresh > 0:
        kept_v, n_sub_parents, n_sub_children = subdivide_large_solid(
            kept_v, s_max_limit=args.subdivide_thresh, child_cap=min(0.034, args.clamp_smax)
        )
        print(f"  TANGENT SUBDIVIDE (> {args.subdivide_thresh:.3f}m): {n_sub_parents:,} solid wall splats -> {n_sub_children:,} flat discs => Final N={len(kept_v):,}")

    if args.clamp_smax > 0:
        max_ls = np.float32(np.log(args.clamp_smax))
        for k in ("scale_0", "scale_1", "scale_2"):
            kept_v[k] = np.minimum(kept_v[k], max_ls)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_ply)), exist_ok=True)
    PlyData([PlyElement.describe(kept_v, "vertex")], text=False).write(args.out_ply)

    s_kept = np.exp(np.column_stack([kept_v["scale_0"], kept_v["scale_1"], kept_v["scale_2"]]).astype(np.float64))
    op_kept = 1.0 / (1.0 + np.exp(-np.clip(kept_v["opacity"].astype(np.float64), -20.0, 20.0)))
    stats = {
        "in_ply": args.in_ply,
        "out_ply": args.out_ply,
        "elapsed_sec": round(time.time() - t_start, 2),
        "hull_info": hull_info,
        "n_in": int(N),
        "n_pruned": n_kill,
        "n_kept_pre_subdivide": n_keep_pre,
        "n_subdivided_parents": n_sub_parents,
        "n_subdivided_children": n_sub_children,
        "n_out": int(len(kept_v)),
        "far_wall_exempted": n_far_exempt,
        "criteria_counts": {
            "d_hull_pruned": int(c_hull.sum()),
            "fg_air": int(c_air_fg.sum()),
            "s_max_kill": int(c_smax.sum()),
            "fog_blob": int(c_fog_blob.sum()),
            "aspect": int(c_aspect.sum()),
            "min_op": int(c_op.sum()),
            "vis_occluded": int(c_vis.sum()),
        },
        "out_stats": {
            "s_max_max": round(float(s_kept.max()), 5),
            "s_max_p99": round(float(np.quantile(s_kept.max(axis=1), 0.99)), 5),
            "s_min_median": round(float(np.median(s_kept.min(axis=1))), 5),
            "op_min": round(float(op_kept.min()), 4),
            "op_median": round(float(np.median(op_kept)), 4),
            "op_lt_005_pct": round(100.0 * float((op_kept < 0.05).mean()), 2),
        },
    }
    print(f"[Saved] {args.out_ply} (N={len(kept_v):,}, s_max<={stats['out_stats']['s_max_max']:.4f}m, "
          f"s_min_med={stats['out_stats']['s_min_median']:.4f}m, op_med={stats['out_stats']['op_median']:.3f}) in {stats['elapsed_sec']}s")
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
