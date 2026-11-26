"""Gaussian splat (.ply, 3DGS layout with DC colour only, as Idol writes it) -> meshes.

  python scripts/splat2mesh.py <splat.ply> <out_dir> [--views 48] [--size 512] [--voxels 256]

tsdf.glb:    render colour + depth of the splat from --views cameras on a sphere (own PyTorch rasterizer, no CUDA
             extension), fuse them into a --voxels^3 TSDF in PyTorch (background pixels carve free space),
             marching cubes (PyMCubes), vertex colours. Open3D 0.20's ScalableTSDFVolume integrated nothing here.
poisson.glb: screened Poisson on the Gaussian centres (normal = shortest Gaussian axis, oriented outwards),
             low-density vertices trimmed, colours from the nearest Gaussians.
"""
import argparse
import json
import math
import os
import time

import mcubes
import numpy as np
import open3d as o3d
import torch
import trimesh
from plyfile import PlyData

SH_C0 = 0.28209479177387814


def load_splat(path, device):
    v = PlyData.read(path)['vertex']
    get = lambda *names: torch.tensor(np.stack([v[n] for n in names], axis=1), dtype=torch.float32, device=device)
    xyz = get('x', 'y', 'z')
    color = (0.5 + SH_C0 * get('f_dc_0', 'f_dc_1', 'f_dc_2')).clamp(0, 1)
    opacity = torch.sigmoid(get('opacity'))[:, 0]
    scale = torch.exp(get('scale_0', 'scale_1', 'scale_2'))
    quat = torch.nn.functional.normalize(get('rot_0', 'rot_1', 'rot_2', 'rot_3'), dim=1)
    return xyz, color, opacity, scale, quat


def quat_to_rot(q):
    w, x, y, z = q.unbind(1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=1).view(-1, 3, 3)


def look_at(eye, target, up):
    """World -> camera (OpenCV: x right, y down, z forward) as a 4x4 matrix."""
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(forward, np.array([1.0, 0.0, 0.0]))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.stack([right, down, forward])
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = rotation
    extrinsic[:3, 3] = -rotation @ eye
    return extrinsic


@torch.no_grad()
def rasterize(splat, extrinsic, focal, size, max_radius=48):
    """EWA splatting, front-to-back alpha compositing, fully vectorised.

    Every Gaussian covers the pixels of its 3-sigma box (capped at max_radius). The (pixel, Gaussian) pairs are sorted
    by pixel, then camera depth; the transmittance before each pair is exp of the segmented exclusive cumulative sum
    of log(1 - alpha) within its pixel. Returns colour [H, W, 3], expected depth [H, W] and accumulated alpha [H, W]."""
    xyz, color, opacity, scale, quat = splat
    device = xyz.device
    view = torch.tensor(extrinsic, dtype=torch.float32, device=device)
    cam = xyz @ view[:3, :3].T + view[:3, 3]
    z = cam[:, 2]
    keep = z > 0.05
    cam, z, color, opacity = cam[keep], z[keep], color[keep], opacity[keep]
    rot = view[:3, :3] @ quat_to_rot(quat[keep])
    cov_cam = rot @ torch.diag_embed(scale[keep] ** 2) @ rot.transpose(1, 2)
    jacobian = torch.zeros(len(z), 2, 3, device=device)
    jacobian[:, 0, 0] = focal / z
    jacobian[:, 1, 1] = focal / z
    jacobian[:, 0, 2] = -focal * cam[:, 0] / z ** 2
    jacobian[:, 1, 2] = -focal * cam[:, 1] / z ** 2
    cov2d = jacobian @ cov_cam @ jacobian.transpose(1, 2) + 0.3 * torch.eye(2, device=device)
    a, b, c = cov2d[:, 0, 0], cov2d[:, 0, 1], cov2d[:, 1, 1]
    det = (a * c - b * b).clamp_min(1e-12)
    inv_a, inv_b, inv_c = c / det, -b / det, a / det
    u = focal * cam[:, 0] / z + size / 2 - 0.5
    v = focal * cam[:, 1] / z + size / 2 - 0.5
    radius = torch.ceil(3 * torch.sqrt(torch.maximum(a, c))).clamp(1, max_radius).long()
    visible = (u + radius >= 0) & (u - radius < size) & (v + radius >= 0) & (v - radius < size) & (opacity > 1 / 255)
    idx = torch.nonzero(visible)[:, 0]
    order = torch.argsort(z[idx])
    idx = idx[order]

    color_sum = torch.zeros(size * size, 3, device=device)
    depth_sum = torch.zeros(size * size, device=device)
    alpha_sum = torch.zeros(size * size, device=device)
    pairs = []
    for r in torch.unique(radius[idx]).tolist():
        group = idx[radius[idx] == r]
        offsets = torch.arange(-r, r + 1, device=device)
        dy, dx = torch.meshgrid(offsets, offsets, indexing='ij')
        px = (torch.round(u[group]).long()[:, None] + dx.reshape(1, -1))
        py = (torch.round(v[group]).long()[:, None] + dy.reshape(1, -1))
        gid = group[:, None].expand_as(px)
        inside = (px >= 0) & (px < size) & (py >= 0) & (py < size)
        pairs.append((gid[inside], px[inside], py[inside]))
    gid = torch.cat([p[0] for p in pairs])
    px = torch.cat([p[1] for p in pairs])
    py = torch.cat([p[2] for p in pairs])
    du, dv = px.float() - u[gid], py.float() - v[gid]
    power = -0.5 * (inv_a[gid] * du * du + 2 * inv_b[gid] * du * dv + inv_c[gid] * dv * dv)
    alpha = (opacity[gid] * torch.exp(power)).clamp(max=0.99)
    significant = alpha > 1 / 255
    gid, alpha = gid[significant], alpha[significant]
    pixel = (py * size + px)[significant]
    rank = torch.empty_like(z, dtype=torch.long)
    rank[idx] = torch.arange(len(idx), device=device)
    key = pixel * (len(z) + 1) + rank[gid]
    key, perm = torch.sort(key)
    gid, alpha, pixel = gid[perm], alpha[perm], pixel[perm]

    log_t = torch.log1p(-alpha).double()
    inclusive = torch.cumsum(log_t, 0)
    starts = torch.ones_like(pixel, dtype=torch.bool)
    starts[1:] = pixel[1:] != pixel[:-1]
    segment = torch.cumsum(starts.long(), 0) - 1
    before_segment = (inclusive - log_t)[starts]
    transmittance = torch.exp(inclusive - log_t - before_segment[segment]).float()
    weight = transmittance * alpha
    color_sum.index_add_(0, pixel, weight[:, None] * color[gid])
    depth_sum.index_add_(0, pixel, weight * z[gid])
    alpha_sum.index_add_(0, pixel, weight)
    acc = alpha_sum.view(size, size)
    depth = (depth_sum / alpha_sum.clamp_min(1e-6)).view(size, size)
    return color_sum.view(size, size, 3), depth, acc


def fibonacci_sphere(count):
    i = np.arange(count) + 0.5
    polar = np.arccos(1 - 2 * i / count)
    azimuth = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar), np.cos(polar)], axis=1)


def tsdf_mesh(splat, views, size, voxels, out_dir):
    xyz = splat[0]
    center = ((xyz.max(0).values + xyz.min(0).values) / 2).cpu().numpy()
    extent = float((xyz.max(0).values - xyz.min(0).values).max())
    fov = math.radians(40)
    focal = size / 2 / math.tan(fov / 2)
    distance = extent * 0.75 / math.tan(fov / 2)
    device = xyz.device
    voxel = extent * 1.1 / voxels
    trunc = 4 * voxel
    axis = torch.arange(voxels, device=device, dtype=torch.float32) * voxel - extent * 0.55 + voxel / 2
    grid = torch.stack(torch.meshgrid(axis, axis, axis, indexing='ij'), -1).reshape(-1, 3)
    grid = grid + torch.tensor(center, dtype=torch.float32, device=device)
    tsdf_sum = torch.zeros(len(grid), device=device)
    weight = torch.zeros(len(grid), device=device)
    color_sum = torch.zeros(len(grid), 3, device=device)
    color_weight = torch.zeros(len(grid), device=device)
    previews = []
    for i, direction in enumerate(fibonacci_sphere(views)):
        eye = center + direction * distance
        extrinsic = look_at(eye, center, np.array([0.0, 1.0, 0.0]))
        color, depth, acc = rasterize(splat, extrinsic, focal, size)
        rgb = (color / acc.clamp_min(1e-6)[..., None]).clamp(0, 1)
        if i < 4:
            previews.append((rgb.cpu().numpy() * 255).astype(np.uint8))
        view = torch.tensor(extrinsic, dtype=torch.float32, device=device)
        cam = grid @ view[:3, :3].T + view[:3, 3]
        u = torch.round(focal * cam[:, 0] / cam[:, 2] + size / 2 - 0.5).long()
        v = torch.round(focal * cam[:, 1] / cam[:, 2] + size / 2 - 0.5).long()
        inside = (cam[:, 2] > 0) & (u >= 0) & (u < size) & (v >= 0) & (v < size)
        pixel = (v.clamp(0, size - 1) * size + u.clamp(0, size - 1))
        surface = (acc.reshape(-1) > 0.5)[pixel] & inside
        sdf = depth.reshape(-1)[pixel] - cam[:, 2]
        # Observed surface: truncated signed distance. Background pixels: free space (carving), so the volume closes.
        update = (surface & (sdf > -trunc)) | (inside & ~surface)
        value = torch.where(surface, (sdf / trunc).clamp(-1, 1), torch.ones_like(sdf))
        tsdf_sum += torch.where(update, value, torch.zeros_like(value))
        weight += update.float()
        near = surface & (sdf.abs() < trunc)
        color_sum += torch.where(near[:, None], rgb.reshape(-1, 3)[pixel], torch.zeros_like(color_sum))
        color_weight += near.float()
    tsdf = torch.where(weight > 0, tsdf_sum / weight.clamp_min(1), torch.ones_like(tsdf_sum))
    vertices, faces = mcubes.marching_cubes(np.ascontiguousarray(tsdf.cpu().numpy().reshape(voxels, voxels, voxels)),
                                            0.0)
    index = np.clip(np.round(vertices).astype(np.int64), 0, voxels - 1)
    flat = (index[:, 0] * voxels + index[:, 1]) * voxels + index[:, 2]
    colors = (color_sum / color_weight.clamp_min(1)[:, None]).cpu().numpy()
    seen = (color_weight > 0).cpu().numpy()
    vertex_colors = np.where(seen[flat][:, None], colors[flat], 0.5)
    vertices = vertices * voxel + (center - extent * 0.55 + voxel / 2)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),
                                     o3d.utility.Vector3iVector(faces.astype(np.int32)))
    mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors)
    triangle_cluster, cluster_sizes, _ = (np.asarray(x) for x in mesh.cluster_connected_triangles())
    if len(cluster_sizes):
        mesh.remove_triangles_by_mask(triangle_cluster != int(np.argmax(cluster_sizes)))
        mesh.remove_unreferenced_vertices()
    np.save(os.path.join(out_dir, 'tsdf_previews.npy'), np.stack(previews))
    return mesh


def poisson_mesh(splat):
    xyz, color, opacity, scale, quat = (t.cpu() for t in splat)
    solid = opacity > 0.2
    xyz, color, scale, quat = xyz[solid], color[solid], scale[solid], quat[solid]
    rot = quat_to_rot(quat)
    normals = rot[torch.arange(len(rot)), :, scale.argmin(1)]
    outward = xyz - xyz.mean(0)
    normals = torch.where(((normals * outward).sum(1) < 0)[:, None], -normals, normals)
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz.numpy().astype(np.float64)))
    cloud.normals = o3d.utility.Vector3dVector(normals.numpy().astype(np.float64))
    cloud.colors = o3d.utility.Vector3dVector(color.numpy().astype(np.float64))
    cloud.orient_normals_consistent_tangent_plane(16)
    reference = np.asarray(cloud.normals)
    if (reference * (xyz.numpy() - xyz.numpy().mean(0))).sum() < 0:
        cloud.normals = o3d.utility.Vector3dVector(-reference)
    mesh, density = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=9)
    density = np.asarray(density)
    mesh.remove_vertices_by_mask(density < np.quantile(density, 0.05))
    tree = o3d.geometry.KDTreeFlann(cloud)
    colors = np.asarray(cloud.colors)
    mesh.vertex_colors = o3d.utility.Vector3dVector(
        np.stack([colors[tree.search_knn_vector_3d(p, 1)[1][0]] for p in np.asarray(mesh.vertices)]))
    return mesh


def export(mesh, path):
    """Idol's PLY frame is (x, -z, y) of its z-up object frame; diag(1, -1, -1) turns that into glTF y-up, so a
    glTF importer (Blender) sees Idol's own z-up frame, in which camera.json's yaw and pitch are defined."""
    vertices = np.asarray(mesh.vertices) * np.array([1.0, -1.0, -1.0])
    colors = (np.asarray(mesh.vertex_colors) * 255).clip(0, 255).astype(np.uint8)
    tm = trimesh.Trimesh(vertices, np.asarray(mesh.triangles), vertex_colors=colors, process=False)
    tm.export(path)
    return tm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('splat')
    parser.add_argument('out_dir')
    parser.add_argument('--views', type=int, default=48)
    parser.add_argument('--size', type=int, default=512)
    parser.add_argument('--voxels', type=int, default=256)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    splat = load_splat(args.splat, args.device)
    timing = {}
    started = time.time()
    tsdf = export(tsdf_mesh(splat, args.views, args.size, args.voxels, args.out_dir),
                  os.path.join(args.out_dir, 'idol_tsdf.glb'))
    timing['tsdf_seconds'] = time.time() - started
    started = time.time()
    poisson = export(poisson_mesh(splat), os.path.join(args.out_dir, 'idol_poisson.glb'))
    timing['poisson_seconds'] = time.time() - started
    timing['tsdf_faces'], timing['poisson_faces'] = len(tsdf.faces), len(poisson.faces)
    timing['device'] = args.device
    with open(os.path.join(args.out_dir, 'splat2mesh_timing.json'), 'w') as f:
        json.dump(timing, f, indent=2)
    print(timing)


if __name__ == '__main__':
    main()
