
import math, numpy as np, torch, importlib.util, open3d as o3d
spec = importlib.util.spec_from_file_location("s2m", "scripts/splat2mesh.py"); s2m = importlib.util.module_from_spec(spec); spec.loader.exec_module(s2m)
splat = s2m.load_splat("work/out/microwave/splat.ply", "cpu")
xyz = splat[0]; center = ((xyz.max(0).values + xyz.min(0).values)/2).numpy(); extent = float((xyz.max(0).values - xyz.min(0).values).max())
size=256; fov=math.radians(40); focal=size/2/math.tan(fov/2); dist = extent*0.75/math.tan(fov/2)
eye = center + np.array([0,0,1.0])*dist
ext = s2m.look_at(eye, center, np.array([0.0,1.0,0.0]))
c,d,a = s2m.rasterize(splat, ext, focal, size)
depth = torch.where(a > 0.5, d, torch.zeros_like(d)).numpy().astype(np.float32)
rgb = ((c/a.clamp_min(1e-6)[...,None]).clamp(0,1).numpy()*255).astype(np.uint8)
print("depth dtype", depth.dtype, depth.flags["C_CONTIGUOUS"], "nonzero", (depth>0).sum())
print("o3d", o3d.__version__); rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(np.ascontiguousarray(rgb)), o3d.geometry.Image((depth*10000).astype(np.uint16)), depth_scale=10000.0, depth_trunc=dist*3, convert_rgb_to_intensity=False)
print("rgbd depth max", np.asarray(rgbd.depth).max(), "nonzero", (np.asarray(rgbd.depth)>0).sum())
intr = o3d.camera.PinholeCameraIntrinsic(size, size, focal, focal, size/2-0.5, size/2-0.5)
pc = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intr, ext)
print("backprojected points", len(pc.points), np.asarray(pc.points).min(0) if len(pc.points) else None)
vox = extent/256
vol = o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=vox, sdf_trunc=4*vox, color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
vol.integrate(rgbd, intr, ext)
print("tsdf points", len(vol.extract_point_cloud().points), "mesh tris", len(vol.extract_triangle_mesh().triangles))
