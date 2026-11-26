"""blender -b [file.blend] --python tests/render_gpu.py -- [--device HIP|CPU] [--samples N] [--res WxH] [--out path]

Render the current scene (factory startup: default cube) with Cycles on the chosen device and print the wall time.
"""
import argparse
import sys
import time

import bpy

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument('--device', default='HIP')
ap.add_argument('--samples', type=int, default=64)
ap.add_argument('--res', default='640x480')
ap.add_argument('--out', default='/tmp/render_gpu.png')
ap.add_argument('--mat', default='', help='replace every material: emission | diffuse | principled (default: keep)')
ap.add_argument('--bounces', type=int, default=-1, help='max bounces (default: keep)')
a = ap.parse_args(argv)

sc = bpy.context.scene
sc.render.engine = 'CYCLES'
prefs = bpy.context.preferences.addons['cycles'].preferences
if a.mat:
    m = bpy.data.materials.new('test_' + a.mat)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    kind = {'emission': 'ShaderNodeEmission', 'diffuse': 'ShaderNodeBsdfDiffuse',
            'principled': 'ShaderNodeBsdfPrincipled'}[a.mat]
    sh = nt.nodes.new(kind)
    nt.links.new(sh.outputs[0], out.inputs['Surface'])
    for ob in sc.objects:
        if ob.type == 'MESH':
            ob.data.materials.clear()
            ob.data.materials.append(m)
if a.bounces >= 0:
    sc.cycles.max_bounces = a.bounces
if a.device == 'CPU':
    sc.cycles.device = 'CPU'
else:
    prefs.compute_device_type = a.device
    prefs.refresh_devices()
    for d in prefs.devices:
        d.use = d.type == a.device
    sc.cycles.device = 'GPU'
    print('[render] devices:', [(d.name, d.use) for d in prefs.devices])
sc.cycles.samples = a.samples
sc.cycles.use_denoising = False
w, h = map(int, a.res.split('x'))
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = w, h, 100
sc.render.filepath = a.out
t = time.time()
bpy.ops.render.render(write_still=True)
print(f'[render] {a.device} {w}x{h} {a.samples} spp: {time.time() - t:.1f}s -> {a.out}')
