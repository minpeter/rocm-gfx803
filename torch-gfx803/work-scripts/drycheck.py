
import os, sys, time, types
os.environ['HY3DGEN_MODELS'] = os.path.expanduser('~/torch-gfx803/weights')
here = os.path.expanduser('~/torch-gfx803'); hy = os.path.join(here, 'third_party/Hunyuan3D-2.1')
sys.path[:0] = [os.path.join(hy, 'hy3dshape'), os.path.join(hy, 'hy3dpaint'), here, os.path.join(here, 'scripts')]
import torch
print('torch', torch.__version__, 'hip', torch.version.hip, 'cuda_available', torch.cuda.is_available(), flush=True)
import custom_rasterizer_kernel, custom_rasterizer as cr
print('custom_rasterizer_kernel', custom_rasterizer_kernel.__file__, flush=True)
import run_hunyuan  # module import only (sets empty_cache stub, imports gfx803_ops)
sys.modules.setdefault('bpy', types.ModuleType('bpy'))
os.chdir(hy)
from utils.torchvision_fix import apply_fix; apply_fix()
import textureGenPipeline
from utils import simplify_mesh_utils
from utils.uvwrap_utils import mesh_uv_wrap
from DifferentiableRenderer.mesh_inpaint_processor import meshVerticeInpaint
import realesrgan, basicsr
print('imports OK', flush=True)
out = os.path.join(here, 'work/out-rx570am/drycheck'); os.makedirs(out, exist_ok=True)
t = time.time()
run_hunyuan.mesh_simplify_trimesh(os.path.join(here, 'work/out/toilet/hunyuan_shape.glb'), os.path.join(out, 'white_mesh_remesh.obj'))
import trimesh
m = trimesh.load(os.path.join(out, 'white_mesh_remesh.obj'), force='mesh')
print('remesh', len(m.faces), 'faces', round(time.time() - t, 1), 's', flush=True)
t = time.time(); m = mesh_uv_wrap(m); print('uv wrap', m.visual.uv.shape, round(time.time() - t, 1), 's', flush=True)
v = torch.from_numpy(m.vertices).float(); f = torch.from_numpy(m.faces).int()
pos = torch.cat([v * 0.8, torch.ones(len(v), 1)], 1)[None]
fi, bary = cr.rasterize(pos, f, (512, 512))
print('cpu raster: covered px', int((fi > 0).sum()), 'faces hit', int(fi.unique().numel()), flush=True)
