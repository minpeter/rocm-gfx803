
import math, numpy as np, torch, importlib.util
from PIL import Image
spec = importlib.util.spec_from_file_location("s2m", "scripts/splat2mesh.py"); s2m = importlib.util.module_from_spec(spec); spec.loader.exec_module(s2m)
splat = s2m.load_splat("work/out/microwave/splat.ply", "cpu")
xyz, color, op, sc, q = splat
print("n", len(xyz), "min", xyz.min(0).values.tolist(), "max", xyz.max(0).values.tolist())
print("opacity mean", op.mean().item(), "scale median", sc.median().item(), "scale max", sc.max().item())
pv = np.load("work/out/microwave/tsdf_previews.npy"); print("previews", pv.shape, pv.mean())
Image.fromarray(np.concatenate(list(pv), 1)).save("work/out/microwave/tsdf_previews.png")
center = ((xyz.max(0).values + xyz.min(0).values)/2).numpy(); extent = float((xyz.max(0).values - xyz.min(0).values).max())
size=256; fov=math.radians(40); focal=size/2/math.tan(fov/2); dist = extent*0.75/math.tan(fov/2)
eye = center + np.array([0,0,1.0])*dist
ext = s2m.look_at(eye, center, np.array([0.0,1.0,0.0]))
c,d,a = s2m.rasterize(splat, ext, focal, size)
print("acc max", a.max().item(), "acc>0.5 frac", (a>0.5).float().mean().item(), "depth range", d[a>0.5].min().item() if (a>0.5).any() else None, d.max().item(), "dist", dist)
