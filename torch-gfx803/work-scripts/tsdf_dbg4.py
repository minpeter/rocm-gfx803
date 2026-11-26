
import numpy as np, torch, importlib.util, mcubes, open3d as o3d
spec = importlib.util.spec_from_file_location("s2m", "scripts/splat2mesh.py"); s2m = importlib.util.module_from_spec(spec); spec.loader.exec_module(s2m)
splat = s2m.load_splat("work/out/microwave/splat.ply", "cpu")
orig = mcubes.marching_cubes
def spy(vol, iso):
    print("tsdf min", vol.min(), "max", vol.max(), "neg voxels", (vol < 0).sum(), "of", vol.size, flush=True)
    v, f = orig(vol, iso); print("mc verts", len(v), "faces", len(f), flush=True); return v, f
s2m.mcubes.marching_cubes = spy
otm = o3d.geometry.TriangleMesh.cluster_connected_triangles
mesh = s2m.tsdf_mesh(splat, 8, 128, 64, "/tmp")
print("final tris", len(mesh.triangles)); s2m.export(mesh, "work/out/microwave/tsdf_small.glb")
