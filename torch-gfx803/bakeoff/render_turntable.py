"""Blender: identical turntable renders of one GLB plus its input-view silhouette.

  blender -b --factory-startup --python bakeoff/render_turntable.py -- <mesh.glb> <out_prefix> <view.json>

view.json: {"azimuth_deg", "elevation_deg", "distance", "fov_deg"} of the model's own input camera in the object's
Blender (z-up) frame, looking at the origin. Writes <out_prefix>_000.png .. _270.png (object turned so the input view
faces the camera at 0) and <out_prefix>_sil.png (alpha at the input camera, raw model coordinates).
"""
import json
import math
import sys

import bpy
from mathutils import Matrix, Vector

glb, prefix, view_path = sys.argv[sys.argv.index('--') + 1:]
view = json.load(open(view_path))

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 48
scene.cycles.use_denoising = True
scene.render.film_transparent = True
scene.render.resolution_x = scene.render.resolution_y = 640
scene.view_settings.view_transform = 'Standard'

bpy.ops.import_scene.gltf(filepath=glb)
meshes = [o for o in scene.objects if o.type == 'MESH']
bpy.ops.object.select_all(action='DESELECT')
for o in meshes:
    o.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
if len(meshes) > 1:
    bpy.ops.object.join()
obj = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

# UV-textured GLBs (TRELLIS.2, Hunyuan3D paint) keep their own glTF material; vertex-colour meshes get a plain one.
textured = any(n.type == 'TEX_IMAGE' for m in obj.data.materials if m and m.node_tree for n in m.node_tree.nodes)
if not textured:
    material = bpy.data.materials.new('vertex_color')
    material.use_nodes = True
    nodes = material.node_tree.nodes
    bsdf = nodes['Principled BSDF']
    bsdf.inputs['Roughness'].default_value = 0.6
    if obj.data.color_attributes:
        attribute = nodes.new('ShaderNodeVertexColor')
        attribute.layer_name = obj.data.color_attributes[0].name
        material.node_tree.links.new(attribute.outputs['Color'], bsdf.inputs['Base Color'])
    obj.data.materials.clear()
    obj.data.materials.append(material)

camera = bpy.data.objects.new('camera', bpy.data.cameras.new('camera'))
scene.collection.objects.link(camera)
scene.camera = camera


def place_camera(azimuth_deg, elevation_deg, distance, fov_deg, target=Vector((0, 0, 0))):
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    camera.location = target + distance * Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az),
                                                  math.sin(el)))
    camera.rotation_euler = (target - camera.location).to_track_quat('-Z', 'Y').to_euler()
    camera.data.sensor_fit = 'VERTICAL'
    camera.data.angle = math.radians(fov_deg)


world = bpy.data.worlds.new('world')
scene.world = world
world.use_nodes = True
world.node_tree.nodes['Background'].inputs['Color'].default_value = (0.3, 0.3, 0.3, 1)
world.node_tree.nodes['Background'].inputs['Strength'].default_value = 1.0

# Silhouette (alpha channel) at the model's own input camera, before any normalisation.
place_camera(view['azimuth_deg'], view['elevation_deg'], view['distance'], view['fov_deg'])
scene.cycles.samples = 4
scene.cycles.use_denoising = False
scene.render.resolution_x = scene.render.resolution_y = 512
scene.render.filepath = f'{prefix}_sil.png'
bpy.ops.render.render(write_still=True)

# Turntable: centre, scale to unit size, turn the input view to face the camera at -Y.
corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
low = Vector(min(c[i] for c in corners) for i in range(3))
high = Vector(max(c[i] for c in corners) for i in range(3))
size = max(high - low)
obj.matrix_world = Matrix.Scale(1 / size, 4) @ Matrix.Translation(-(low + high) / 2) @ obj.matrix_world
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
face_camera = math.radians(-90 - view['azimuth_deg'])
obj.rotation_mode = 'XYZ'

key = bpy.data.objects.new('key', bpy.data.lights.new('key', 'AREA'))
key.data.energy, key.data.size = 90, 2.0
key.location = (-2.0, -2.5, 3.0)
key.rotation_euler = (Vector((0, 0, 0)) - key.location).to_track_quat('-Z', 'Y').to_euler()
sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN'))
sun.data.energy = 1.2
sun.rotation_euler = (math.radians(40), 0, math.radians(30))
scene.collection.objects.link(key)
scene.collection.objects.link(sun)

scene.cycles.samples = 32
scene.cycles.use_denoising = True
scene.render.resolution_x = scene.render.resolution_y = 512
place_camera(-90, 20, 2.6, 35)
for turn in (0, 90, 180, 270):
    obj.rotation_euler = (0, 0, face_camera + math.radians(turn))
    scene.render.filepath = f'{prefix}_{turn:03d}.png'
    bpy.ops.render.render(write_still=True)
