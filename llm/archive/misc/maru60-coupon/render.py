"""Render the exact coupon meshes with llm-labs Cycles HIP, CPU device disabled."""
import hashlib
import json
from pathlib import Path
import time

import bpy
from mathutils import Vector

OUT = Path(__file__).resolve().parent
data = json.loads((OUT / 'geometry.json').read_text())
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
preferences = bpy.context.preferences.addons['cycles'].preferences
preferences.compute_device_type = 'HIP'
preferences.refresh_devices()
for device in preferences.devices:
    device.use = device.type == 'HIP'
devices = [{'name': d.name, 'type': d.type, 'use': d.use} for d in preferences.devices]
assert any(d['use'] and d['type'] == 'HIP' for d in devices), devices
scene.cycles.device = 'GPU'
scene.cycles.samples = 96
scene.cycles.use_denoising = True
scene.cycles.denoiser = 'OPENIMAGEDENOISE'
scene.cycles.adaptive_threshold = .018
scene.render.resolution_x = 1800
scene.render.resolution_y = 1050
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.view_settings.view_transform = 'AgX'
scene.view_settings.look = 'AgX - Medium High Contrast'
scene.world.use_nodes = True
scene.world.node_tree.nodes['Background'].inputs['Color'].default_value = (.75, .82, 1, 1)
scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value = .35


def material(name, color, metallic=0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    node = mat.node_tree.nodes['Principled BSDF']
    node.inputs['Base Color'].default_value = (*color, 1)
    node.inputs['Roughness'].default_value = .4
    node.inputs['Metallic'].default_value = metallic
    return mat


materials = {'upper': material('Upper coupon blue', (.025, .23, .56)),
             'lower': material('Lower coupon orange', (.92, .23, .035)),
             'metal': material('Hardware envelope reference only', (.30, .34, .39), .65),
             'floor': material('Backdrop', (.64, .68, .72))}
objects = []


def mesh(part, coordinates, mat):
    shape = bpy.data.meshes.new(part['name'])
    shape.from_pydata([[v * .001 for v in point] for point in coordinates], [], part['faces'])
    shape.update()
    obj = bpy.data.objects.new(part['name'], shape)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    objects.append(obj)
    return obj


bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -.0002))
bpy.context.object.data.materials.append(materials['floor'])
bpy.ops.object.camera_add()
camera = bpy.context.object
camera.data.type = 'ORTHO'
camera.data.clip_start = .001
scene.camera = camera
for name, xyz, energy, size in [('Key', (-.08, .06, .18), .5, .15),
                                ('Fill', (.12, -.04, .13), .3, .12),
                                ('Rim', (0, -.14, .16), .4, .10)]:
    bpy.ops.object.light_add(type='AREA', location=xyz)
    lamp = bpy.context.object
    lamp.name = name
    lamp.data.energy = energy
    lamp.data.shape = 'DISK'
    lamp.data.size = size
    lamp.rotation_euler = (Vector((0, 0, .015)) - lamp.location).to_track_quat('-Z', 'Y').to_euler()

receipt = {'devices': devices, 'samples': 96, 'views': [],
           'geometry_sha256': hashlib.sha256((OUT / 'geometry.json').read_bytes()).hexdigest()}
for mode in ('pair', 'assembly'):
    for obj in objects:
        bpy.data.objects.remove(obj, do_unlink=True)
    objects.clear()
    for part in data['parts']:
        if mode == 'pair':
            if part['name'] not in ('upper', 'lower'):
                continue
            vertices = part['print_vertices']
            cx = (min(v[0] for v in vertices) + max(v[0] for v in vertices)) / 2
            cy = (min(v[1] for v in vertices) + max(v[1] for v in vertices)) / 2
            left = part['name'] == 'upper'
            # Rotate the lower about bed Z for inspection; preserve every shape dimension.
            coords = [[(v[0] - cx) * (1 if left else -1) + (-29 if left else 29),
                       (v[1] - cy) * (1 if left else -1), v[2]] for v in vertices]
        else:
            upper = part['name'] in ('upper', 'strike-envelope')
            coords = [[v[0] - data['center'][0], -(v[1] - data['center'][1]),
                       23 - v[2] + (17 if upper else 0)] for v in part['vertices']]
        mesh(part, coords, materials.get(part['name'], materials['metal']))
    focus = Vector((0, 0, .010 if mode == 'pair' else .020))
    camera.location = focus + Vector((.055, .10, .09) if mode == 'pair' else (.075, -.09, .065))
    camera.rotation_euler = (focus - camera.location).to_track_quat('-Z', 'Y').to_euler()
    camera.data.ortho_scale = .130 if mode == 'pair' else .122
    scene.render.filepath = str(OUT / f'coupon-{mode}.png')
    start = time.time()
    bpy.ops.render.render(write_still=True)
    receipt['views'].append({'file': f'coupon-{mode}.png', 'seconds': round(time.time() - start, 2)})
(OUT / 'render-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print('COUPON_RENDER_COMPLETE', flush=True)
