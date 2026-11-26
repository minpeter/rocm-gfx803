"""Blender: orthographic silhouettes of one GLB from a ring of views, to find each model's input-view direction.

  blender -b --factory-startup --python bakeoff/search_view.py -- <mesh.glb> <out_dir>

Every model writes its mesh in its own canonical frame (TripoSG, Hunyuan3D and TRELLIS.2 do not report a camera), so
metrics.py compares the input mask against each of these silhouettes after mapping both bounding boxes onto the
same square, and takes the best view. Azimuth/elevation use render_turntable.py's convention (camera at
cos(el)cos(az), cos(el)sin(az), sin(el) around the mesh centre, Blender z-up). Writes <out_dir>/a<az>_e<el>.png.
"""
import math
import os
import sys

import bpy
from mathutils import Vector

glb, out_dir = sys.argv[sys.argv.index('--') + 1:]
os.makedirs(out_dir, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'BLENDER_WORKBENCH'
scene.render.film_transparent = True
scene.render.resolution_x = scene.render.resolution_y = 192
bpy.ops.import_scene.gltf(filepath=glb)
meshes = [o for o in scene.objects if o.type == 'MESH']
corners = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
low = Vector(min(c[i] for c in corners) for i in range(3))
high = Vector(max(c[i] for c in corners) for i in range(3))
centre, diagonal = (low + high) / 2, (high - low).length
camera = bpy.data.objects.new('camera', bpy.data.cameras.new('camera'))
camera.data.type = 'ORTHO'
camera.data.ortho_scale = diagonal * 1.05
camera.data.clip_end = diagonal * 10
scene.collection.objects.link(camera)
scene.camera = camera
for el in (0, 15, 30):
    for az in range(0, 360, 15):
        a, e = math.radians(az), math.radians(el)
        camera.location = centre + 3 * diagonal * Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a),
                                                          math.sin(e)))
        camera.rotation_euler = (centre - camera.location).to_track_quat('-Z', 'Y').to_euler()
        scene.render.filepath = os.path.join(out_dir, f'a{az:03d}_e{el:02d}.png')
        bpy.ops.render.render(write_still=True)
