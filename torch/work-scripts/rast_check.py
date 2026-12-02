
import os, sys, math, numpy as np, torch
sys.path.insert(0, os.path.expanduser("~/torch-gfx803/scripts"))
import importlib.util
spec = importlib.util.spec_from_file_location("s2m", os.path.expanduser("~/torch-gfx803/scripts/splat2mesh.py")); s2m = importlib.util.module_from_spec(spec); spec.loader.exec_module(s2m)
torch.manual_seed(0)
n = 60000
p = torch.nn.functional.normalize(torch.randn(n,3), dim=1) * 0.5
color = (p + 0.5).clamp(0,1)
opacity = torch.full((n,), 0.9)
scale = torch.full((n,3), 0.008)
quat = torch.tensor([[1.0,0,0,0]]).repeat(n,1)
splat = (p, color, opacity, scale, quat)
size = 128; fov = math.radians(40); focal = size/2/math.tan(fov/2)
eye = np.array([0, 0, 2.0]); ext = s2m.look_at(eye, np.zeros(3), np.array([0.0,1.0,0.0]))
c, d, a = s2m.rasterize(splat, ext, focal, size)
# analytic: ray through pixel centre hits sphere r=0.5 at distance t; camera z = t * dir_z
ys, xs = np.mgrid[0:size, 0:size]
dirs = np.stack([(xs - size/2 + 0.5)/focal, (ys - size/2 + 0.5)/focal, np.ones_like(xs, dtype=float)], -1)
dn = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)
b = -2.0 * dn[...,2] * (-1)  # origin at (0,0,-2) in camera frame towards centre at z=2
oc = np.array([0,0,-2.0])
bb = 2*(dn @ oc); cc = oc @ oc - 0.25; disc = bb*bb - 4*cc
hit = disc > 0
t = (-bb - np.sqrt(np.maximum(disc,0)))/2
zt = t * dn[...,2]
inner = hit & (np.sqrt(((xs-size/2+0.5)**2 + (ys-size/2+0.5)**2)) < 0.8*focal*0.5/1.94)
acc = a.numpy(); dz = d.numpy()
print("coverage acc>0.5 inside", (acc[inner] > 0.5).mean(), "outside", (acc[~hit] > 0.5).mean())
print("depth abs err median", np.median(np.abs(dz[inner]-zt[inner])), "max", np.abs(dz[inner]-zt[inner]).max())
