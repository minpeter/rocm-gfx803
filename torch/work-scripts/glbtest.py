
import os, sys, types
here = os.path.expanduser('~/torch-gfx803'); hy = os.path.join(here, 'third_party/Hunyuan3D-2.1')
sys.path[:0] = [os.path.join(hy, 'hy3dpaint'), os.path.join(here, 'scripts'), here]
sys.modules.setdefault('bpy', types.ModuleType('bpy'))
import numpy as np, trimesh
from DifferentiableRenderer.mesh_utils import save_obj_mesh
import run_hunyuan
out = os.path.join(here, 'work/out-rx570am/glbtest'); os.makedirs(out, exist_ok=True)
box = trimesh.creation.box().subdivide()
import xatlas
vmap, idx, uv = xatlas.parametrize(box.vertices, box.faces)
pos = box.vertices[vmap].astype(np.float32)
tex = np.zeros((256, 256, 3), np.float32); tex[..., 0] = np.linspace(0, 1, 256)[None]; tex[..., 1] = 0.5; tex[..., 2] = np.linspace(1, 0, 256)[:, None]
metal = np.full((256, 256, 3), 0.2, np.float32); rough = np.full((256, 256, 3), 0.7, np.float32)
obj = os.path.join(out, 'cube.obj')
save_obj_mesh(obj, pos, idx, uv, idx, tex, metallic=metal, roughness=rough)
print(open(os.path.join(out, 'cube.mtl')).read())
run_hunyuan.obj_to_glb(obj, os.path.join(out, 'cube.glb'))
g = trimesh.load(os.path.join(out, 'cube.glb'), force='mesh')
m = g.visual.material
print('faces', len(g.faces), 'vs', len(idx), 'verts', len(g.vertices), 'uv', None if g.visual.uv is None else g.visual.uv.shape)
print('material', type(m).__name__, 'base', None if m.baseColorTexture is None else m.baseColorTexture.size, 'mr', None if m.metallicRoughnessTexture is None else m.metallicRoughnessTexture.size, 'mf', m.metallicFactor, 'rf', m.roughnessFactor)
mr = np.asarray(m.metallicRoughnessTexture); print('mr channels mean R G B', mr[..., 0].mean(), mr[..., 1].mean(), mr[..., 2].mean())
print('normals unit', np.allclose(np.linalg.norm(g.vertex_normals, axis=1), 1, atol=1e-3), 'watertight-welded', trimesh.Trimesh(g.vertices, g.faces).is_watertight)
print('GLBTEST_OK')
