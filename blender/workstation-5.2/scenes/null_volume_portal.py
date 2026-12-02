#!/usr/bin/env python3
"""Reproducible Blender 5.2 Cycles HIP showcase scene: Unbiased Null-Scattering Volume & Ray Portal.

Demonstrates Blender 4.2-5.2 Cycles features on AMD Polaris (gfx803):
- Blender 5.0+ Unbiased Null-Scattering heterogeneous 3D procedural volume (volume_biased = False)
- Blender 4.2+ Ray Portal BSDF opening into a secondary twilight architectural courtyard
- Thin-film coated crystal sphere casting MNEE caustics onto travertine flooring
- Multiple Scattering Physical Sky (Blender 5.0+) + AgX color management

Usage:
  blender --background --python blender/workstation-5.2/scenes/null_volume_portal.py
  blender --background --python blender/workstation-5.2/scenes/null_volume_portal.py -- --out null_volume_portal.png
  OUT_PNG=/tmp/portal.png RENDER_MODE=preview blender --background --python blender/workstation-5.2/scenes/null_volume_portal.py
"""

import argparse
import math
import os
import sys
import time
import bpy
import bmesh
from mathutils import Vector, Euler

PORTAL_OFFSET = Vector((0.0, 60.0, 0.0))


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(
        description="Render the Blender 5.2 Cycles HIP unbiased null-scattering volume & ray portal showcase scene."
    )
    parser.add_argument(
        "--out",
        default=os.environ.get("OUT_PNG", "./null_volume_portal.png"),
        help="Output PNG path (default: $OUT_PNG or ./null_volume_portal.png)",
    )
    parser.add_argument(
        "--mode",
        choices=("final", "preview"),
        default=os.environ.get("RENDER_MODE", "final"),
        help="Render preset: final (1600x900, 160 spp) or preview (800x450, 48 spp)",
    )
    return parser.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_cycles_hip(samples=48, res_x=800, res_y=450):
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'

    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'HIP'
    prefs.get_devices()
    hip_active = []
    for d in prefs.devices:
        if d.type == 'HIP':
            d.use = True
            hip_active.append(d.name)
        else:
            d.use = False
    print(f"[CYCLES] compute_device_type={prefs.compute_device_type} | active_hip={hip_active}", flush=True)
    assert len(hip_active) > 0, "No HIP GPU device found!"

    scene.cycles.device = 'GPU'
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.014 if samples >= 128 else 0.032
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = 'OPENIMAGEDENOISE'
    scene.cycles.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    scene.cycles.denoising_prefilter = 'ACCURATE'
    scene.cycles.denoising_quality = 'HIGH'
    scene.cycles.denoising_use_gpu = False

    # Blender 5.0+ Unbiased Null-Scattering Heterogeneous Volume
    scene.cycles.volume_biased = False
    scene.cycles.use_volume_guiding = True
    scene.cycles.volume_bounces = 3
    scene.cycles.volume_step_rate = 1.0
    scene.cycles.volume_max_steps = 1024

    scene.cycles.max_bounces = 16
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 6
    scene.cycles.transmission_bounces = 12
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.caustics_reflective = True
    scene.cycles.caustics_refractive = True
    scene.cycles.sample_clamp_direct = 0.0
    scene.cycles.sample_clamp_indirect = 12.0

    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.color_depth = '8'

    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    scene.view_settings.exposure = 0.12
    scene.view_settings.gamma = 1.0


def set_smooth(obj):
    for p in obj.data.polygons:
        p.use_smooth = True


def add_box(name, size_xyz, loc, mat, bevel=0.008, rot=(0, 0, 0), smooth=True):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size_xyz), verts=bm.verts)
    if bevel > 0.0:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=2, affect='EDGES', clamp_overlap=True)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = loc
    obj.rotation_euler = rot
    obj.data.materials.append(mat)
    if bevel > 0.0 and smooth:
        set_smooth(obj)
    return obj


def make_architectural_plaster(name, base_rgb=(0.64, 0.61, 0.57), roughness=0.84, scale=3.5):
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['Diffuse Roughness'].default_value = 0.60
    bsdf.inputs['Specular IOR Level'].default_value = 0.22

    tc = nt.nodes.new('ShaderNodeTexCoord')
    n1 = nt.nodes.new('ShaderNodeTexNoise')
    n1.inputs['Scale'].default_value = scale
    n1.inputs['Detail'].default_value = 8.0
    n1.inputs['Roughness'].default_value = 0.65
    nt.links.new(tc.outputs['Object'], n1.inputs['Vector'])

    n2 = nt.nodes.new('ShaderNodeTexNoise')
    n2.inputs['Scale'].default_value = scale * 9.0
    n2.inputs['Detail'].default_value = 6.0
    nt.links.new(tc.outputs['Object'], n2.inputs['Vector'])

    ramp = nt.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (base_rgb[0]*0.86, base_rgb[1]*0.85, base_rgb[2]*0.83, 1.0)
    ramp.color_ramp.elements[1].position = 0.80
    ramp.color_ramp.elements[1].color = (min(1.0, base_rgb[0]*1.05), min(1.0, base_rgb[1]*1.04), min(1.0, base_rgb[2]*1.02), 1.0)
    nt.links.new(n1.outputs['Fac'], ramp.inputs['Fac'])
    nt.links.new(ramp.outputs['Color'], bsdf.inputs['Base Color'])

    mr = nt.nodes.new('ShaderNodeMapRange')
    mr.inputs['To Min'].default_value = roughness - 0.08
    mr.inputs['To Max'].default_value = roughness + 0.08
    nt.links.new(n1.outputs['Fac'], mr.inputs['Value'])
    nt.links.new(mr.outputs['Result'], bsdf.inputs['Roughness'])

    bump = nt.nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value = 0.14
    bump.inputs['Distance'].default_value = 0.004
    nt.links.new(n2.outputs['Fac'], bump.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])

    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    return mat


def make_blackened_steel():
    mat = bpy.data.materials.new("BlackenedArchSteel")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Base Color'].default_value = (0.028, 0.030, 0.035, 1.0)
    bsdf.inputs['Metallic'].default_value = 0.90
    bsdf.inputs['Roughness'].default_value = 0.30
    bsdf.inputs['Specular Tint'].default_value = (0.78, 0.83, 0.90, 1.0)

    tc = nt.nodes.new('ShaderNodeTexCoord')
    n = nt.nodes.new('ShaderNodeTexNoise')
    n.inputs['Scale'].default_value = 28.0
    n.inputs['Detail'].default_value = 6.0
    nt.links.new(tc.outputs['Object'], n.inputs['Vector'])

    bump = nt.nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value = 0.05
    bump.inputs['Distance'].default_value = 0.001
    nt.links.new(n.outputs['Fac'], bump.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])

    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    return mat


def make_thinfilm_crystal_sphere_mat():
    mat = bpy.data.materials.new("ThinFilmCrystalSphere")
    nt = mat.node_tree
    bsdf = nt.nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = (0.985, 0.995, 1.0, 1.0)
    bsdf.inputs['Roughness'].default_value = 0.002
    bsdf.inputs['IOR'].default_value = 1.52
    bsdf.inputs['Transmission Weight'].default_value = 1.0
    bsdf.inputs['Thin Film Thickness'].default_value = 490.0
    bsdf.inputs['Thin Film IOR'].default_value = 1.72
    return mat


def make_ray_portal_material():
    """Blender 4.2+ Ray Portal BSDF teleporting rays by PORTAL_OFFSET while preserving exact direction."""
    mat = bpy.data.materials.new("RayPortalBSDF")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    geom = nt.nodes.new('ShaderNodeNewGeometry')

    vec_add = nt.nodes.new('ShaderNodeVectorMath')
    vec_add.operation = 'ADD'
    vec_add.inputs[1].default_value = (PORTAL_OFFSET.x, PORTAL_OFFSET.y, PORTAL_OFFSET.z)
    nt.links.new(geom.outputs['Position'], vec_add.inputs[0])

    vec_neg = nt.nodes.new('ShaderNodeVectorMath')
    vec_neg.operation = 'SCALE'
    vec_neg.inputs['Scale'].default_value = -1.0
    nt.links.new(geom.outputs['Incoming'], vec_neg.inputs[0])

    portal = nt.nodes.new('ShaderNodeBsdfRayPortal')
    portal.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(vec_add.outputs['Vector'], portal.inputs['Position'])
    nt.links.new(vec_neg.outputs['Vector'], portal.inputs['Direction'])
    nt.links.new(portal.outputs['BSDF'], out.inputs['Surface'])
    return mat


def make_null_scattering_volume_material():
    """Blender 5.0+ Unbiased Null-Scattering heterogeneous 3D procedural volume sculpture catching the golden sunbeam."""
    mat = bpy.data.materials.new("UnbiasedNullScatteringCloud")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    vol = nt.nodes.new('ShaderNodeVolumePrincipled')
    vol.inputs['Color'].default_value = (0.995, 0.965, 0.915, 1.0)
    vol.inputs['Anisotropy'].default_value = 0.55
    vol.inputs['Absorption Color'].default_value = (0.96, 0.93, 0.88, 1.0)
    vol.inputs['Emission Strength'].default_value = 0.0

    tc = nt.nodes.new('ShaderNodeTexCoord')

    vec_len = nt.nodes.new('ShaderNodeVectorMath')
    vec_len.operation = 'LENGTH'
    nt.links.new(tc.outputs['Object'], vec_len.inputs[0])

    falloff = nt.nodes.new('ShaderNodeMapRange')
    falloff.interpolation_type = 'SMOOTHSTEP'
    falloff.clamp = True
    falloff.inputs['From Min'].default_value = 0.20
    falloff.inputs['From Max'].default_value = 0.92
    falloff.inputs['To Min'].default_value = 1.0
    falloff.inputs['To Max'].default_value = 0.0
    nt.links.new(vec_len.outputs['Value'], falloff.inputs['Value'])

    warp_noise = nt.nodes.new('ShaderNodeTexNoise')
    warp_noise.inputs['Scale'].default_value = 2.0
    warp_noise.inputs['Detail'].default_value = 5.0
    warp_noise.inputs['Roughness'].default_value = 0.58
    nt.links.new(tc.outputs['Object'], warp_noise.inputs['Vector'])

    warp_mix = nt.nodes.new('ShaderNodeMix')
    warp_mix.data_type = 'VECTOR'
    warp_mix.inputs['Factor'].default_value = 0.38
    nt.links.new(tc.outputs['Object'], warp_mix.inputs[4])
    nt.links.new(warp_noise.outputs['Color'], warp_mix.inputs[5])

    cloud_noise = nt.nodes.new('ShaderNodeTexNoise')
    cloud_noise.inputs['Scale'].default_value = 3.1
    cloud_noise.inputs['Detail'].default_value = 10.0
    cloud_noise.inputs['Roughness'].default_value = 0.64
    cloud_noise.inputs['Distortion'].default_value = 0.42
    nt.links.new(warp_mix.outputs[1], cloud_noise.inputs['Vector'])

    ramp = nt.nodes.new('ShaderNodeMapRange')
    ramp.interpolation_type = 'SMOOTHSTEP'
    ramp.clamp = True
    ramp.inputs['From Min'].default_value = 0.43
    ramp.inputs['From Max'].default_value = 0.70
    ramp.inputs['To Min'].default_value = 0.0
    ramp.inputs['To Max'].default_value = 1.0
    nt.links.new(cloud_noise.outputs['Fac'], ramp.inputs['Value'])

    mul1 = nt.nodes.new('ShaderNodeMath')
    mul1.operation = 'MULTIPLY'
    nt.links.new(ramp.outputs['Result'], mul1.inputs[0])
    nt.links.new(falloff.outputs['Result'], mul1.inputs[1])

    mul2 = nt.nodes.new('ShaderNodeMath')
    mul2.operation = 'MULTIPLY'
    mul2.inputs[1].default_value = 6.8
    nt.links.new(mul1.outputs['Value'], mul2.inputs[0])

    nt.links.new(mul2.outputs['Value'], vol.inputs['Density'])
    nt.links.new(vol.outputs['Volume'], out.inputs['Volume'])
    return mat


def build_gallery_interior():
    mat_floor = make_architectural_plaster("TravertineFloor", (0.58, 0.55, 0.50), roughness=0.56, scale=2.5)
    mat_wall = make_architectural_plaster("GalleryPlaster", (0.62, 0.59, 0.55), roughness=0.84, scale=3.2)
    mat_ceil = make_architectural_plaster("GalleryCeiling", (0.58, 0.56, 0.53), roughness=0.86, scale=3.0)

    floor = add_box("GalleryFloor", (10.0, 10.0, 0.2), (0.0, 0.8, -0.1), mat_floor, bevel=0.004)
    floor.cycles.is_caustics_receiver = True
    add_box("GalleryBackWall", (10.0, 0.25, 4.8), (0.0, 3.4, 2.3), mat_wall, bevel=0.006)
    add_box("GalleryPilasterLeft", (0.50, 0.16, 4.6), (-2.55, 3.22, 2.3), mat_wall, bevel=0.008)
    add_box("GalleryLeftWall", (0.25, 10.0, 4.8), (-3.4, 0.8, 2.3), mat_wall, bevel=0.006)
    add_box("GalleryCeiling", (10.0, 10.0, 0.25), (0.0, 0.8, 3.85), mat_ceil, bevel=0.006)
    add_box("GalleryFrontWall", (10.0, 0.25, 4.8), (0.0, -4.2, 2.3), mat_ceil, bevel=0.006)

    # Right architectural wall (X=2.55) with a tall recessed light-slit window (exact non-overlapping bounds)
    # Front wall covers Y=[-4.35, -0.15], rear wall covers Y=[0.95, 3.75], sill & lintel span Y=[-0.15, 0.95] (size_y=1.10)
    add_box("RightWallFront", (0.42, 4.20, 4.8), (2.55, -2.25, 2.3), mat_wall, bevel=0.004, smooth=False)
    add_box("RightWallRear", (0.42, 2.80, 4.8), (2.55, 2.35, 2.3), mat_wall, bevel=0.004, smooth=False)
    add_box("RightWallSill", (0.416, 1.102, 0.45), (2.55, 0.40, 0.225), mat_wall, bevel=0.003, smooth=False)
    add_box("RightWallLintel", (0.416, 1.102, 0.80), (2.55, 0.40, 3.82), mat_wall, bevel=0.003, smooth=False)


def build_portal_monolith():
    mat_steel = make_blackened_steel()
    mat_portal = make_ray_portal_material()
    mat_plinth = make_architectural_plaster("PortalStonePlinth", (0.50, 0.48, 0.44), roughness=0.62, scale=4.0)
    mat_sphere = make_thinfilm_crystal_sphere_mat()

    root = bpy.data.objects.new("PortalMonolith", None)
    bpy.context.collection.objects.link(root)
    root.location = Vector((0.76, 1.55, 0.0))
    root.rotation_euler = Euler((0.0, 0.0, math.radians(-14.0)), 'XYZ')

    plinth = add_box("PortalBasePlinth", (1.36, 0.42, 0.06), (0.0, 0.0, 0.03), mat_plinth, bevel=0.005)
    plinth.parent = root

    w_out = 1.16
    h_out = 2.18
    t = 0.055
    d = 0.15
    z0 = 0.06

    left_post = add_box("PortalLeftPost", (t, d, h_out), (-(w_out - t)/2, 0.0, z0 + h_out/2), mat_steel, bevel=0.003)
    right_post = add_box("PortalRightPost", (t, d, h_out), ((w_out - t)/2, 0.0, z0 + h_out/2), mat_steel, bevel=0.003)
    top_beam = add_box("PortalTopBeam", (w_out, d, t), (0.0, 0.0, z0 + h_out - t/2), mat_steel, bevel=0.003)
    bot_beam = add_box("PortalBotBeam", (w_out, d, t), (0.0, 0.0, z0 + t/2), mat_steel, bevel=0.003)
    for p in (left_post, right_post, top_beam, bot_beam):
        p.parent = root

    bm = bmesh.new()
    pw = (w_out - 2 * t) / 2.0 + 0.002
    ph_lo = z0 + t - 0.002
    ph_hi = z0 + h_out - t + 0.002
    v1 = bm.verts.new((-pw, 0.0, ph_lo))
    v2 = bm.verts.new((pw, 0.0, ph_lo))
    v3 = bm.verts.new((pw, 0.0, ph_hi))
    v4 = bm.verts.new((-pw, 0.0, ph_hi))
    bm.faces.new((v1, v2, v3, v4))
    mesh = bpy.data.meshes.new("RayPortalSurface")
    bm.to_mesh(mesh)
    bm.free()
    portal_obj = bpy.data.objects.new("RayPortalSurface", mesh)
    bpy.context.collection.objects.link(portal_obj)
    portal_obj.data.materials.append(mat_portal)
    portal_obj.parent = root

    # Thin-film coated crystal sphere resting inside the sunlit patch on the travertine floor (MNEE caustic caster)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=128, ring_count=64, radius=0.185, location=(-0.16, 1.08, 0.1865))
    sphere = bpy.context.active_object
    sphere.name = "ThinFilmCrystalSphere"
    sphere.data.materials.append(mat_sphere)
    set_smooth(sphere)
    sphere.cycles.is_caustics_caster = True
    return root


def build_volume_cloud():
    """Sculptural heterogeneous volume mist hovering to the left of the portal inside the diagonal sunbeam."""
    mat_vol = make_null_scattering_volume_material()
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(-0.92, 0.92, 1.40))
    vol_obj = bpy.context.active_object
    vol_obj.name = "NullScatteringVolumeCloud"
    vol_obj.scale = (1.05, 0.68, 0.86)
    vol_obj.rotation_euler = Euler((math.radians(6.0), math.radians(-18.0), math.radians(10.0)), 'XYZ')
    vol_obj.data.materials.append(mat_vol)
    return vol_obj


def build_arch_segment(name, span_x, height_z, depth_y, arch_r, loc, mat, rot=(0, 0, 0)):
    n_arc = 40
    half_w = span_x / 2.0
    arch_center_z = height_z - arch_r - 0.55
    half_d = depth_y / 2.0

    outer_pts = []
    inner_pts = []
    for i in range(n_arc + 1):
        th = math.pi * (1.0 - i / n_arc)
        ix = arch_r * math.cos(th)
        iz = arch_center_z + arch_r * math.sin(th)
        inner_pts.append((ix, iz))

        dx = math.cos(th)
        dz = math.sin(th)
        t_candidates = []
        if abs(dx) > 1e-5:
            t_candidates.append(half_w / abs(dx))
        if dz > 1e-5:
            t_candidates.append((height_z - arch_center_z) / dz)
        t_hit = min(t_candidates)
        outer_pts.append((dx * t_hit, arch_center_z + dz * t_hit))

    bm = bmesh.new()
    in_f = [bm.verts.new((x, -half_d, z)) for (x, z) in inner_pts]
    in_b = [bm.verts.new((x, half_d, z)) for (x, z) in inner_pts]
    out_f = [bm.verts.new((x, -half_d, z)) for (x, z) in outer_pts]
    out_b = [bm.verts.new((x, half_d, z)) for (x, z) in outer_pts]
    for i in range(n_arc):
        bm.faces.new((in_f[i], out_f[i], out_f[i+1], in_f[i+1]))
        bm.faces.new((in_b[i+1], out_b[i+1], out_b[i], in_b[i]))
        bm.faces.new((in_f[i], in_f[i+1], in_b[i+1], in_b[i]))
        bm.faces.new((out_f[i+1], out_f[i], out_b[i], out_b[i+1]))
    bm.faces.new((out_f[0], in_f[0], in_b[0], out_b[0]))
    bm.faces.new((in_f[-1], out_f[-1], out_b[-1], in_b[-1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = loc
    obj.rotation_euler = rot
    obj.data.materials.append(mat)
    pier_w = half_w - arch_r
    for idx, side in enumerate((-1, 1)):
        px = side * (arch_r + pier_w / 2.0)
        p_loc = Vector(loc) + Euler(rot).to_matrix() @ Vector((px, 0.0, arch_center_z / 2.0))
        add_box(f"{name}_Pier{idx}", (pier_w, depth_y, arch_center_z), p_loc, mat, bevel=0.01, rot=rot, smooth=False)
    return obj


def build_portal_alternate_world():
    """Contrasting exterior architectural world built at Y = +60m:
    deep cobalt twilight sky dome, sunlit terracotta/sandstone colonnade,
    stepped reflecting pool, and architectural monolith.
    """
    O = PORTAL_OFFSET

    # 1. Enclosing Cobalt Twilight Sky Dome
    mat_sky = bpy.data.materials.new("CobaltTwilightSkyDome")
    nt = mat_sky.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    em = nt.nodes.new('ShaderNodeEmission')
    em.inputs['Strength'].default_value = 2.6

    tc = nt.nodes.new('ShaderNodeTexCoord')
    sep = nt.nodes.new('ShaderNodeSeparateXYZ')
    nt.links.new(tc.outputs['Object'], sep.inputs['Vector'])

    mr = nt.nodes.new('ShaderNodeMapRange')
    mr.clamp = True
    mr.inputs['From Min'].default_value = -0.01
    mr.inputs['From Max'].default_value = 0.45
    nt.links.new(sep.outputs['Z'], mr.inputs['Value'])

    ramp = nt.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.86, 0.38, 0.14, 1.0)    # Warm golden-apricot twilight horizon
    e_mid = ramp.color_ramp.elements.new(0.24)
    e_mid.color = (0.08, 0.23, 0.56, 1.0)                          # Luminous cerulean twilight band
    ramp.color_ramp.elements[2].position = 0.70
    ramp.color_ramp.elements[2].color = (0.010, 0.038, 0.19, 1.0)  # Deep cobalt zenith
    nt.links.new(mr.outputs['Result'], ramp.inputs['Fac'])
    nt.links.new(ramp.outputs['Color'], em.inputs['Color'])
    nt.links.new(em.outputs['Emission'], out.inputs['Surface'])

    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=24.0, location=O + Vector((1.0, 6.0, 0.0)))
    dome = bpy.context.active_object
    dome.name = "PortalSkyDome"
    dome.data.materials.append(mat_sky)
    set_smooth(dome)

    mat_terracotta = make_architectural_plaster("PortalTerracottaStucco", (0.72, 0.35, 0.19), roughness=0.78, scale=2.2)
    mat_sandstone = make_architectural_plaster("PortalWarmSandstone", (0.76, 0.57, 0.39), roughness=0.70, scale=2.5)

    # Glass-calm dark architectural reflecting pool using world Position coordinates
    mat_water = bpy.data.materials.new("PortalReflectingPool")
    wnt = mat_water.node_tree
    wb = wnt.nodes.get('Principled BSDF')
    wb.inputs['Base Color'].default_value = (0.012, 0.038, 0.085, 1.0)
    wb.inputs['Roughness'].default_value = 0.012
    wb.inputs['IOR'].default_value = 1.333
    wb.inputs['Coat Weight'].default_value = 0.75
    wgeom = wnt.nodes.new('ShaderNodeNewGeometry')
    wn = wnt.nodes.new('ShaderNodeTexNoise')
    wn.inputs['Scale'].default_value = 4.5
    wn.inputs['Detail'].default_value = 5.0
    wnt.links.new(wgeom.outputs['Position'], wn.inputs['Vector'])
    wbump = wnt.nodes.new('ShaderNodeBump')
    wbump.inputs['Strength'].default_value = 0.008
    wbump.inputs['Distance'].default_value = 0.002
    wnt.links.new(wn.outputs['Fac'], wbump.inputs['Height'])
    wnt.links.new(wbump.outputs['Normal'], wb.inputs['Normal'])

    arch_rot = (0.0, 0.0, math.radians(-14.0))
    add_box("PortalTerraceFloor", (26.0, 28.0, 0.3), O + Vector((1.5, 10.0, -0.15)), mat_sandstone, bevel=0.01, smooth=False)
    add_box("PortalWaterPool", (2.2, 16.0, 0.02), O + Vector((2.35, 8.5, 0.012)), mat_water, bevel=0.0, rot=arch_rot, smooth=False)
    add_box("PortalCurbLeft", (0.28, 16.0, 0.08), O + Vector((1.15, 8.2, 0.04)), mat_sandstone, bevel=0.006, rot=arch_rot, smooth=False)
    add_box("PortalCurbRight", (0.28, 16.0, 0.08), O + Vector((3.55, 8.8, 0.04)), mat_sandstone, bevel=0.006, rot=arch_rot, smooth=False)

    # Receding monumental sunlit arches
    build_arch_segment("PortalArch1", span_x=3.8, height_z=4.2, depth_y=0.55, arch_r=1.08,
                       loc=O + Vector((1.62, 4.6, 0.0)), mat=mat_terracotta, rot=arch_rot)
    build_arch_segment("PortalArch2", span_x=4.4, height_z=4.6, depth_y=0.55, arch_r=1.22,
                       loc=O + Vector((2.58, 8.5, 0.0)), mat=mat_sandstone, rot=arch_rot)
    build_arch_segment("PortalArch3", span_x=5.0, height_z=5.0, depth_y=0.55, arch_r=1.35,
                       loc=O + Vector((3.62, 12.6, 0.0)), mat=mat_terracotta, rot=arch_rot)

    # Flat-planed architectural stepped monument & low horizon courtyard wall
    add_box("PortalCourtyardStep1", (4.8, 1.4, 0.45), O + Vector((4.65, 16.8, 0.225)), mat_sandstone, bevel=0.015, rot=arch_rot, smooth=False)
    add_box("PortalHorizonSlabLeft", (1.35, 0.42, 3.65), O + Vector((3.95, 17.0, 1.825)), mat_terracotta, bevel=0.012, rot=arch_rot, smooth=False)
    add_box("PortalHorizonSlabRight", (0.85, 0.42, 2.55), O + Vector((5.15, 16.7, 1.275)), mat_sandstone, bevel=0.012, rot=arch_rot, smooth=False)

    # Golden-hour side key lights inside portal world
    key_data = bpy.data.lights.new("PortalGoldenKey", type='AREA')
    key_data.shape = 'DISK'
    key_data.size = 1.4
    key_data.energy = 3600.0
    key_data.color = (1.0, 0.72, 0.42)
    key_data.spread = math.radians(72.0)
    key_obj = bpy.data.objects.new("PortalGoldenKey", key_data)
    bpy.context.collection.objects.link(key_obj)
    key_obj.location = O + Vector((-5.5, 5.0, 5.2))
    d_key = (O + Vector((2.4, 8.5, 1.8))) - key_obj.location
    key_obj.rotation_euler = d_key.to_track_quat('-Z', 'Y').to_euler()

    key2_data = bpy.data.lights.new("PortalGoldenRear", type='AREA')
    key2_data.shape = 'DISK'
    key2_data.size = 1.8
    key2_data.energy = 3400.0
    key2_data.color = (1.0, 0.68, 0.36)
    key2_obj = bpy.data.objects.new("PortalGoldenRear", key2_data)
    bpy.context.collection.objects.link(key2_obj)
    key2_obj.location = O + Vector((-3.8, 12.0, 4.8))
    d_key2 = (O + Vector((3.8, 14.5, 2.0))) - key2_obj.location
    key2_obj.rotation_euler = d_key2.to_track_quat('-Z', 'Y').to_euler()


def setup_gallery_lighting_and_world():
    scene = bpy.context.scene

    world = bpy.data.worlds.new("GalleryPhysicalSky")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputWorld')
    bg = nt.nodes.new('ShaderNodeBackground')
    bg.inputs['Strength'].default_value = 0.28

    sky = nt.nodes.new('ShaderNodeTexSky')
    sky.sky_type = 'MULTIPLE_SCATTERING'
    sky.sun_disc = False
    sky.sun_elevation = math.radians(30.0)
    sky.sun_rotation = math.radians(-85.0)
    sky.air_density = 1.2
    sky.aerosol_density = 1.0
    sky.ozone_density = 1.8
    nt.links.new(sky.outputs['Color'], bg.inputs['Color'])
    nt.links.new(bg.outputs['Background'], out.inputs['Surface'])

    # Primary Gallery Sun shooting through the tall right-wall light-slit window (also MNEE caustics light)
    sun_data = bpy.data.lights.new("GallerySlitSun", type='SUN')
    sun_data.energy = 34.0
    sun_data.color = (1.0, 0.92, 0.78)
    sun_data.angle = math.radians(0.50)
    sun_data.cycles.is_caustics_light = True
    sun_obj = bpy.data.objects.new("GallerySlitSun", sun_data)
    bpy.context.collection.objects.link(sun_obj)
    beam_dir = Vector((-0.82, 0.92, 1.32)) - Vector((2.55, 0.40, 2.58))
    sun_obj.rotation_euler = beam_dir.to_track_quat('-Z', 'Y').to_euler()

    # Subtle cool architectural shadow fill behind camera
    fill_data = bpy.data.lights.new("GalleryClerestoryFill", type='AREA')
    fill_data.shape = 'RECTANGLE'
    fill_data.size = 3.6
    fill_data.size_y = 2.0
    fill_data.energy = 38.0
    fill_data.color = (0.78, 0.88, 1.0)
    fill_obj = bpy.data.objects.new("GalleryClerestoryFill", fill_data)
    bpy.context.collection.objects.link(fill_obj)
    fill_obj.location = (-1.1, -2.5, 3.2)
    d_fill = Vector((0.0, 1.5, 1.0)) - fill_obj.location
    fill_obj.rotation_euler = d_fill.to_track_quat('-Z', 'Y').to_euler()


def setup_camera():
    scene = bpy.context.scene
    cam_data = bpy.data.cameras.new("GalleryArch30mm")
    cam_data.lens = 30.0
    cam_data.sensor_width = 36.0
    cam_data.dof.use_dof = True
    cam_data.dof.aperture_fstop = 6.3

    cam_obj = bpy.data.objects.new("GalleryArch30mm", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    cam_obj.location = Vector((-0.38, -2.95, 1.24))
    target = Vector((0.06, 1.40, 1.15))
    d = target - cam_obj.location
    cam_obj.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    cam_data.dof.focus_distance = (Vector((0.35, 1.35, 1.0)) - cam_obj.location).length
    return cam_obj


def build_scene():
    args = parse_args()
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    clear_scene()
    if args.mode == "final":
        setup_cycles_hip(samples=160, res_x=1600, res_y=900)
    else:
        setup_cycles_hip(samples=48, res_x=800, res_y=450)

    build_gallery_interior()
    build_portal_monolith()
    build_volume_cloud()
    build_portal_alternate_world()
    setup_gallery_lighting_and_world()
    setup_camera()

    bpy.context.scene.render.filepath = out_path
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    dt = time.time() - t0
    print(f"[DONE] Rendered {out_path} ({args.mode}) in {dt:.2f}s", flush=True)


if __name__ == "__main__":
    build_scene()
