#!/usr/bin/env python3
"""Reproducible Blender 5.2 Cycles HIP showcase scene: Optical Caustics & Thin-Film Lens.

Demonstrates Blender 4.2-5.2 Cycles features on AMD Polaris (gfx803):
- Manifold Next Event Estimation (MNEE) refractive shadow caustics
- Physical Thin-Film Interference optical AR coatings & dichroic filter
- Metallic F82 edge-tint brushed titanium
- Multiple Scattering Physical Sky (Blender 5.0+) + AgX color management

Usage:
  blender --background --python blender/workstation-5.2/scenes/optical_caustics.py
  blender --background --python blender/workstation-5.2/scenes/optical_caustics.py -- --out optical_caustics.png
  OUT_PNG=/tmp/caustics.png RENDER_MODE=preview blender --background --python blender/workstation-5.2/scenes/optical_caustics.py
"""

import argparse
import math
import os
import sys
import time
import bpy
import bmesh
from mathutils import Vector, Euler


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(
        description="Render the Blender 5.2 Cycles HIP optical caustics showcase scene."
    )
    parser.add_argument(
        "--out",
        default=os.environ.get("OUT_PNG", "./optical_caustics.png"),
        help="Output PNG path (default: $OUT_PNG or ./optical_caustics.png)",
    )
    parser.add_argument(
        "--mode",
        choices=("final", "preview"),
        default=os.environ.get("RENDER_MODE", "final"),
        help="Render preset: final (1600x900, 176 spp) or preview (800x450, 48 spp)",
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
    scene.cycles.adaptive_threshold = 0.010 if samples >= 128 else 0.025
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = 'OPENIMAGEDENOISE'
    scene.cycles.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    scene.cycles.denoising_prefilter = 'ACCURATE'
    scene.cycles.denoising_quality = 'HIGH'
    scene.cycles.denoising_use_gpu = False

    scene.cycles.max_bounces = 16
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 6
    scene.cycles.transmission_bounces = 16
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.caustics_reflective = True
    scene.cycles.caustics_refractive = True
    scene.cycles.sample_clamp_direct = 0.0
    scene.cycles.sample_clamp_indirect = 20.0

    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.color_depth = '8'

    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'AgX - Medium High Contrast'
    scene.view_settings.exposure = -0.18
    scene.view_settings.gamma = 1.0


def make_limestone_material(name="LimestoneSlab", base_hex=(0.56, 0.52, 0.47), roughness=0.76):
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['IOR'].default_value = 1.50
    bsdf.inputs['Specular IOR Level'].default_value = 0.24
    bsdf.inputs['Diffuse Roughness'].default_value = 0.62

    texcoord = nt.nodes.new('ShaderNodeTexCoord')
    mapping = nt.nodes.new('ShaderNodeMapping')
    mapping.inputs['Scale'].default_value = (2.4, 2.4, 2.4)
    nt.links.new(texcoord.outputs['Object'], mapping.inputs['Vector'])

    noise_macro = nt.nodes.new('ShaderNodeTexNoise')
    noise_macro.inputs['Scale'].default_value = 3.2
    noise_macro.inputs['Detail'].default_value = 8.0
    noise_macro.inputs['Roughness'].default_value = 0.65
    nt.links.new(mapping.outputs['Vector'], noise_macro.inputs['Vector'])

    noise_fine = nt.nodes.new('ShaderNodeTexNoise')
    noise_fine.inputs['Scale'].default_value = 68.0
    noise_fine.inputs['Detail'].default_value = 10.0
    noise_fine.inputs['Roughness'].default_value = 0.72
    nt.links.new(mapping.outputs['Vector'], noise_fine.inputs['Vector'])

    ramp = nt.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].position = 0.22
    ramp.color_ramp.elements[0].color = (base_hex[0]*0.82, base_hex[1]*0.81, base_hex[2]*0.79, 1.0)
    ramp.color_ramp.elements[1].position = 0.80
    ramp.color_ramp.elements[1].color = (min(1.0, base_hex[0]*1.05), min(1.0, base_hex[1]*1.04), min(1.0, base_hex[2]*1.02), 1.0)
    nt.links.new(noise_macro.outputs['Fac'], ramp.inputs['Fac'])

    mix_grain = nt.nodes.new('ShaderNodeMix')
    mix_grain.data_type = 'RGBA'
    mix_grain.blend_type = 'MULTIPLY'
    mix_grain.inputs['Factor'].default_value = 0.16
    nt.links.new(ramp.outputs['Color'], mix_grain.inputs[6])
    nt.links.new(noise_fine.outputs['Color'], mix_grain.inputs[7])
    nt.links.new(mix_grain.outputs[2], bsdf.inputs['Base Color'])

    map_r = nt.nodes.new('ShaderNodeMapRange')
    map_r.inputs['From Min'].default_value = 0.2
    map_r.inputs['From Max'].default_value = 0.8
    map_r.inputs['To Min'].default_value = roughness - 0.10
    map_r.inputs['To Max'].default_value = roughness + 0.12
    nt.links.new(noise_macro.outputs['Fac'], map_r.inputs['Value'])
    nt.links.new(map_r.outputs['Result'], bsdf.inputs['Roughness'])

    math_bump = nt.nodes.new('ShaderNodeMath')
    math_bump.operation = 'MULTIPLY_ADD'
    math_bump.inputs[1].default_value = 0.48
    nt.links.new(noise_fine.outputs['Fac'], math_bump.inputs[0])
    nt.links.new(noise_macro.outputs['Fac'], math_bump.inputs[2])

    bump = nt.nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value = 0.25
    bump.inputs['Distance'].default_value = 0.003
    nt.links.new(math_bump.outputs['Value'], bump.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])

    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    return mat


def make_plaster_wall_material():
    mat = bpy.data.materials.new("StudioPlaster")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Base Color'].default_value = (0.68, 0.66, 0.62, 1.0)
    bsdf.inputs['Roughness'].default_value = 0.88
    bsdf.inputs['Diffuse Roughness'].default_value = 0.65
    bsdf.inputs['Specular IOR Level'].default_value = 0.20

    tc = nt.nodes.new('ShaderNodeTexCoord')
    noise = nt.nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = 14.0
    noise.inputs['Detail'].default_value = 6.0
    nt.links.new(tc.outputs['Object'], noise.inputs['Vector'])

    bump = nt.nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value = 0.10
    bump.inputs['Distance'].default_value = 0.0025
    nt.links.new(noise.outputs['Fac'], bump.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])

    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    return mat


def make_anodized_black_material():
    mat = bpy.data.materials.new("AnodizedBlackAluminum")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Base Color'].default_value = (0.026, 0.028, 0.032, 1.0)
    bsdf.inputs['Metallic'].default_value = 0.88
    bsdf.inputs['Roughness'].default_value = 0.27
    bsdf.inputs['Specular Tint'].default_value = (0.76, 0.81, 0.88, 1.0)

    tc = nt.nodes.new('ShaderNodeTexCoord')
    noise = nt.nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = 420.0
    noise.inputs['Detail'].default_value = 4.0
    nt.links.new(tc.outputs['Object'], noise.inputs['Vector'])

    bump = nt.nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value = 0.045
    bump.inputs['Distance'].default_value = 0.0004
    nt.links.new(noise.outputs['Fac'], bump.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])

    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    return mat


def make_titanium_f82_material():
    """Brushed titanium/champagne-silver showcasing Blender 4.3+ Metallic F82 edge tint."""
    mat = bpy.data.materials.new("BrushedTitaniumF82")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.inputs['Base Color'].default_value = (0.72, 0.70, 0.66, 1.0)
    bsdf.inputs['Metallic'].default_value = 1.0
    bsdf.inputs['Roughness'].default_value = 0.18
    bsdf.inputs['Specular Tint'].default_value = (0.99, 0.82, 0.56, 1.0)

    tc = nt.nodes.new('ShaderNodeTexCoord')
    mapping = nt.nodes.new('ShaderNodeMapping')
    mapping.inputs['Scale'].default_value = (2.0, 2.0, 260.0)
    nt.links.new(tc.outputs['Object'], mapping.inputs['Vector'])

    noise = nt.nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = 8.0
    noise.inputs['Detail'].default_value = 4.0
    nt.links.new(mapping.outputs['Vector'], noise.inputs['Vector'])

    bump = nt.nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value = 0.055
    bump.inputs['Distance'].default_value = 0.0003
    nt.links.new(noise.outputs['Fac'], bump.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])

    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    return mat


def make_red_dot_material():
    mat = bpy.data.materials.new("RedAnodizedIndex")
    nt = mat.node_tree
    bsdf = nt.nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = (0.68, 0.030, 0.020, 1.0)
    bsdf.inputs['Metallic'].default_value = 0.30
    bsdf.inputs['Roughness'].default_value = 0.22
    bsdf.inputs['Coat Weight'].default_value = 0.45
    return mat


def make_thinfilm_optical_glass(name="CoatedLensGlass", thickness_nm=485.0, tf_ior=1.74, ior=1.55, roughness=0.003):
    """Blender 4.2+ Physical Thin-Film Interference optical AR multicoated glass."""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    bsdf = nt.nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = (0.97, 0.99, 0.99, 1.0)
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['Roughness'].default_value = roughness
    bsdf.inputs['IOR'].default_value = ior
    bsdf.inputs['Transmission Weight'].default_value = 1.0
    bsdf.inputs['Thin Film Thickness'].default_value = thickness_nm
    bsdf.inputs['Thin Film IOR'].default_value = tf_ior
    return mat


def make_dichroic_filter_glass(name="DichroicFilterGlass", thickness_nm=520.0, tf_ior=1.88, ior=1.52):
    """High-index physical thin-film interference optical filter."""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    bsdf = nt.nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = (0.96, 0.985, 1.0, 1.0)
    bsdf.inputs['Metallic'].default_value = 0.0
    bsdf.inputs['Roughness'].default_value = 0.004
    bsdf.inputs['IOR'].default_value = ior
    bsdf.inputs['Transmission Weight'].default_value = 0.96
    bsdf.inputs['Thin Film Thickness'].default_value = thickness_nm
    bsdf.inputs['Thin Film IOR'].default_value = tf_ior
    return mat


def make_caustic_crystal_glass(name="BorosilicateCrystal", ior=1.52, roughness=0.0):
    """Pure optical borosilicate crown glass optimized for blazing MNEE shadow caustics."""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    glass = nt.nodes.new('ShaderNodeBsdfGlass')
    glass.inputs['Color'].default_value = (0.995, 0.998, 1.0, 1.0)
    glass.inputs['Roughness'].default_value = roughness
    glass.inputs['IOR'].default_value = ior
    nt.links.new(glass.outputs['BSDF'], out.inputs['Surface'])
    return mat


def set_smooth(obj):
    for p in obj.data.polygons:
        p.use_smooth = True


def add_bevel_box(name, size_xyz, loc, mat, bevel_width=0.004, segments=3):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size_xyz), verts=bm.verts)
    bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel_width, segments=segments, affect='EDGES', clamp_overlap=True)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = loc
    obj.data.materials.append(mat)
    set_smooth(obj)
    return obj


def create_studio_architecture():
    mat_stone = make_limestone_material("LimestoneTable", (0.56, 0.52, 0.47), roughness=0.76)
    mat_plinth = make_limestone_material("TravertinePlinth", (0.62, 0.58, 0.53), roughness=0.70)
    mat_wall = make_plaster_wall_material()

    # Main limestone studio table top at Z=0
    table = add_bevel_box("LimestoneTable", (4.5, 3.0, 0.08), (0.0, 0.35, -0.04), mat_stone, bevel_width=0.004)
    table.cycles.is_caustics_receiver = True

    # Low minimalist travertine plinth on right-rear
    plinth = add_bevel_box("TravertinePlinth", (0.50, 0.38, 0.018), (0.27, 0.23, 0.009), mat_plinth, bevel_width=0.0025)
    plinth.cycles.is_caustics_receiver = True

    # Clean matte plaster studio back wall
    wall = add_bevel_box("StudioWall", (6.0, 0.12, 3.2), (0.0, 1.65, 1.2), mat_wall, bevel_width=0.005)
    wall.cycles.is_caustics_receiver = True
    return table, plinth


def build_fluted_crystal_cylinder(loc, mat_glass):
    """Smooth sinusoidal fluted borosilicate crystal cylinder (MNEE caustics caster)."""
    n_theta = 192
    n_z = 24
    radius = 0.056
    height = 0.178
    flutes = 6
    amp = 0.105

    bm = bmesh.new()
    rings = []
    z_profile = []
    bevel_h = 0.004
    for i in range(5):
        t = i / 4.0
        ang = (1.0 - t) * (math.pi / 2.0)
        z_profile.append((bevel_h * (1.0 - math.sin(ang)), 1.0 - 0.03 * (1.0 - math.cos(ang))))
    for k in range(1, n_z):
        z_profile.append((bevel_h + (height - 2 * bevel_h) * (k / n_z), 1.0))
    for i in range(5):
        t = i / 4.0
        ang = t * (math.pi / 2.0)
        z_profile.append((height - bevel_h * (1.0 - math.cos(ang)), 1.0 - 0.03 * (1.0 - math.cos(ang))))

    for z_val, r_scale in z_profile:
        ring = []
        for j in range(n_theta):
            th = 2.0 * math.pi * j / n_theta
            r = radius * r_scale * (1.0 + amp * math.cos(flutes * th))
            ring.append(bm.verts.new((r * math.cos(th), r * math.sin(th), z_val)))
        rings.append(ring)

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))

    for is_top in (False, True):
        outer = rings[-1] if is_top else rings[0]
        zc = height if is_top else 0.0
        inner = []
        for j in range(n_theta):
            th = 2.0 * math.pi * j / n_theta
            r = radius * 0.45
            inner.append(bm.verts.new((r * math.cos(th), r * math.sin(th), zc)))
        center = bm.verts.new((0.0, 0.0, zc))
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            if is_top:
                bm.faces.new((outer[j], outer[jn], inner[jn], inner[j]))
                bm.faces.new((inner[j], inner[jn], center))
            else:
                bm.faces.new((outer[jn], outer[j], inner[j], inner[jn]))
                bm.faces.new((inner[jn], inner[j], center))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    mesh = bpy.data.meshes.new("FlutedCrystalCylinder")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("FlutedCrystalCylinder", mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = (loc[0], loc[1], loc[2] + 0.0006)
    obj.data.materials.append(mat_glass)
    set_smooth(obj)
    obj.cycles.is_caustics_caster = True
    return obj


def build_crystal_sphere_lens(name, loc, radius, mat_glass):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=128,
        ring_count=64,
        radius=radius,
        location=(loc[0], loc[1], loc[2] + radius + 0.0006),
    )
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(mat_glass)
    set_smooth(obj)
    obj.cycles.is_caustics_caster = True
    return obj


def build_optical_cylinder_bar(name, loc, radius, length, rot_euler, mat_glass):
    """Smooth solid borosilicate cylindrical condenser rod (casts a razor-sharp linear MNEE caustic ribbon)."""
    bpy.ops.mesh.primitive_cylinder_add(vertices=128, radius=radius, depth=length, location=loc, rotation=rot_euler)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(mat_glass)
    set_smooth(obj)
    obj.cycles.is_caustics_caster = True
    return obj


def create_lathe_mesh(name, profile_rz, n_theta=128, mat=None, smooth=True):
    bm = bmesh.new()
    rings = []
    for r, z in profile_rz:
        ring = []
        for j in range(n_theta):
            th = 2.0 * math.pi * j / n_theta
            ring.append(bm.verts.new((r * math.cos(th), r * math.sin(th), z)))
        rings.append(ring)

    n_p = len(rings)
    for i in range(n_p):
        r0 = rings[i]
        r1 = rings[(i + 1) % n_p]
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if mat:
        obj.data.materials.append(mat)
    if smooth:
        set_smooth(obj)
    return obj


def build_knurled_ring(name, r_inner, r_outer, z0, z1, n_ribs=72, rib_depth=0.0017, mat=None):
    n_theta = n_ribs * 4
    bm = bmesh.new()
    z_levels = [z0, z0 + 0.0012, z1 - 0.0012, z1]
    outer_rings = []
    inner_rings = []
    for idx, z in enumerate(z_levels):
        is_edge = idx in (0, 3)
        o_ring = []
        i_ring = []
        for j in range(n_theta):
            th = 2.0 * math.pi * j / n_theta
            rib = 0.0 if is_edge else (0.5 + 0.5 * math.cos(n_ribs * th)) * rib_depth
            ro = (r_outer - 0.0008 if is_edge else r_outer) + rib
            o_ring.append(bm.verts.new((ro * math.cos(th), ro * math.sin(th), z)))
            i_ring.append(bm.verts.new((r_inner * math.cos(th), r_inner * math.sin(th), z)))
        outer_rings.append(o_ring)
        inner_rings.append(i_ring)

    for k in range(len(z_levels) - 1):
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            bm.faces.new((outer_rings[k][j], outer_rings[k][jn], outer_rings[k+1][jn], outer_rings[k+1][j]))
            bm.faces.new((inner_rings[k][jn], inner_rings[k][j], inner_rings[k+1][j], inner_rings[k+1][jn]))

    for j in range(n_theta):
        jn = (j + 1) % n_theta
        bm.faces.new((inner_rings[0][j], inner_rings[0][jn], outer_rings[0][jn], outer_rings[0][j]))
        bm.faces.new((outer_rings[-1][j], outer_rings[-1][jn], inner_rings[-1][jn], inner_rings[-1][j]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if mat:
        obj.data.materials.append(mat)
    set_smooth(obj)
    return obj


def build_meniscus_lens_element(name, radius, z_base, curvature_h, thickness, mat):
    n_theta = 128
    n_rad = 28
    bm = bmesh.new()

    top_rings = []
    bot_rings = []
    for i in range(1, n_rad + 1):
        u = i / n_rad
        r = radius * u
        z_top = z_base + thickness + curvature_h * (1.0 - u*u)
        z_bot = z_base + (curvature_h * 0.35) * (1.0 - u*u)
        tr = [bm.verts.new((r * math.cos(2*math.pi*j/n_theta), r * math.sin(2*math.pi*j/n_theta), z_top)) for j in range(n_theta)]
        br = [bm.verts.new((r * math.cos(2*math.pi*j/n_theta), r * math.sin(2*math.pi*j/n_theta), z_bot)) for j in range(n_theta)]
        top_rings.append(tr)
        bot_rings.append(br)

    top_c = bm.verts.new((0.0, 0.0, z_base + thickness + curvature_h))
    bot_c = bm.verts.new((0.0, 0.0, z_base + curvature_h * 0.35))

    for j in range(n_theta):
        jn = (j + 1) % n_theta
        bm.faces.new((top_c, top_rings[0][j], top_rings[0][jn]))
        bm.faces.new((bot_c, bot_rings[0][jn], bot_rings[0][j]))

    for i in range(n_rad - 1):
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            bm.faces.new((top_rings[i][j], top_rings[i+1][j], top_rings[i+1][jn], top_rings[i][jn]))
            bm.faces.new((bot_rings[i][jn], bot_rings[i+1][jn], bot_rings[i+1][j], bot_rings[i][j]))

    for j in range(n_theta):
        jn = (j + 1) % n_theta
        bm.faces.new((bot_rings[-1][j], bot_rings[-1][jn], top_rings[-1][jn], top_rings[-1][j]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    set_smooth(obj)
    return obj


def build_precision_camera_lens(loc, target_point):
    root = bpy.data.objects.new("PrecisionLensAssembly", None)
    bpy.context.collection.objects.link(root)
    root.location = Vector(loc)
    direction = (Vector(target_point) - Vector(loc)).normalized()
    root.rotation_euler = direction.to_track_quat('Z', 'Y').to_euler()

    mat_black = make_anodized_black_material()
    mat_ti = make_titanium_f82_material()
    mat_red = make_red_dot_material()
    mat_front_glass = make_thinfilm_optical_glass("FrontCoatedElement", thickness_nm=485.0, tf_ior=1.74, ior=1.55, roughness=0.003)
    mat_inner_glass = make_thinfilm_optical_glass("InnerCoatedElement", thickness_nm=585.0, tf_ior=1.78, ior=1.58, roughness=0.004)
    mat_baffle = bpy.data.materials.new("OpticalBaffleBlack")
    mat_baffle.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.006, 0.006, 0.007, 1.0)
    mat_baffle.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = 0.90

    parts = []

    p_mount = [
        (0.036, 0.0), (0.047, 0.0), (0.0485, 0.0015), (0.0485, 0.016),
        (0.047, 0.0175), (0.036, 0.0175)
    ]
    parts.append(create_lathe_mesh("LensTiMount", p_mount, mat=mat_ti))

    p_body = [
        (0.038, 0.0175), (0.050, 0.0175), (0.0515, 0.019), (0.0515, 0.034),
        (0.0535, 0.036), (0.0535, 0.088), (0.0565, 0.092), (0.0565, 0.122),
        (0.0548, 0.124), (0.0515, 0.124), (0.050, 0.120), (0.047, 0.114),
        (0.045, 0.106), (0.038, 0.085), (0.038, 0.0175)
    ]
    parts.append(create_lathe_mesh("LensAnodizedBarrel", p_body, mat=mat_black))

    p_trim = [
        (0.0532, 0.086), (0.0578, 0.086), (0.0584, 0.087), (0.0584, 0.097),
        (0.0578, 0.098), (0.0532, 0.098)
    ]
    parts.append(create_lathe_mesh("LensTiTrimRing", p_trim, mat=mat_ti))

    p_front_trim = [
        (0.0498, 0.1215), (0.0566, 0.1215), (0.0566, 0.1245), (0.0546, 0.1258),
        (0.0498, 0.1258)
    ]
    parts.append(create_lathe_mesh("LensFrontTiLip", p_front_trim, mat=mat_ti))

    parts.append(build_knurled_ring("LensFocusRing", 0.0528, 0.0558, 0.042, 0.076, n_ribs=76, rib_depth=0.0017, mat=mat_black))
    parts.append(build_knurled_ring("LensApertureRing", 0.0510, 0.0532, 0.021, 0.032, n_ribs=64, rib_depth=0.0012, mat=mat_black))

    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=0.0028, location=(0.036, 0.043, 0.083))
    dot = bpy.context.active_object
    dot.name = "LensRedDot"
    dot.data.materials.append(mat_red)
    set_smooth(dot)
    parts.append(dot)

    p_iris = [(0.020, 0.055), (0.039, 0.055), (0.039, 0.062), (0.020, 0.062)]
    parts.append(create_lathe_mesh("LensIris", p_iris, mat=mat_baffle))

    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.037, depth=0.01, location=(0.0, 0.0, 0.025))
    backing = bpy.context.active_object
    backing.name = "LensInnerBacking"
    backing.data.materials.append(mat_baffle)
    parts.append(backing)

    parts.append(build_meniscus_lens_element("LensInnerElement", 0.039, 0.074, 0.009, 0.008, mat_inner_glass))
    parts.append(build_meniscus_lens_element("LensFrontElement", 0.049, 0.100, 0.018, 0.009, mat_front_glass))

    for p in parts:
        p.parent = root
    return root


def build_dichroic_optical_filter(loc, rot_euler):
    root = bpy.data.objects.new("DichroicFilterAssembly", None)
    bpy.context.collection.objects.link(root)
    root.location = loc
    root.rotation_euler = rot_euler

    mat_black = make_anodized_black_material()
    mat_dichroic = make_dichroic_filter_glass("DichroicThinFilmFilter", thickness_nm=520.0, tf_ior=1.88, ior=1.52)

    p_ring = [
        (0.034, -0.0038), (0.039, -0.0038), (0.0398, -0.0030),
        (0.0398, 0.0030), (0.039, 0.0038), (0.034, 0.0038)
    ]
    ring = create_lathe_mesh("FilterFrameRing", p_ring, mat=mat_black)
    ring.parent = root

    bpy.ops.mesh.primitive_cylinder_add(vertices=128, radius=0.0348, depth=0.0030, location=(0.0, 0.0, 0.0))
    disc = bpy.context.active_object
    disc.name = "FilterDichroicGlass"
    disc.data.materials.append(mat_dichroic)
    set_smooth(disc)
    disc.parent = root
    return root


def setup_lighting_and_world():
    scene = bpy.context.scene

    # World: Blender 5.0+ Multiple Scattering Physical Sky (subtle cool ambient so warm sun & MNEE caustics stand out)
    world = bpy.data.worlds.new("StudioSkyWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputWorld')
    bg = nt.nodes.new('ShaderNodeBackground')
    bg.inputs['Strength'].default_value = 0.018

    sky = nt.nodes.new('ShaderNodeTexSky')
    sky.sky_type = 'MULTIPLE_SCATTERING'
    sky.sun_disc = False
    sky.sun_elevation = math.radians(28.0)
    sky.sun_rotation = math.radians(-110.0)
    sky.air_density = 1.2
    sky.aerosol_density = 1.0
    sky.ozone_density = 2.4
    nt.links.new(sky.outputs['Color'], bg.inputs['Color'])
    nt.links.new(bg.outputs['Background'], out.inputs['Surface'])

    # Primary Raking Sun Lamp (MNEE Shadow Caustics Light)
    sun_data = bpy.data.lights.new("RakingStudioSun", type='SUN')
    sun_data.energy = 11.5
    sun_data.color = (1.0, 0.95, 0.85)
    sun_data.angle = math.radians(0.42)
    sun_data.cycles.is_caustics_light = True
    sun_obj = bpy.data.objects.new("RakingStudioSun", sun_data)
    bpy.context.collection.objects.link(sun_obj)
    sun_dir = Vector((0.0, 0.0, 0.0)) - Vector((1.0, -0.22, 0.72))
    sun_obj.rotation_euler = sun_dir.to_track_quat('-Z', 'Y').to_euler()

    # Restrained cool skylight fill (high sun-to-shadow ratio = crisp shadows & clear MNEE caustics)
    fill_data = bpy.data.lights.new("SoftSkylightFill", type='AREA')
    fill_data.shape = 'RECTANGLE'
    fill_data.size = 1.6
    fill_data.size_y = 0.85
    fill_data.energy = 1.4
    fill_data.color = (0.70, 0.84, 1.0)
    fill_data.spread = math.radians(110.0)
    fill_obj = bpy.data.objects.new("SoftSkylightFill", fill_data)
    bpy.context.collection.objects.link(fill_obj)
    fill_obj.location = (-1.10, -0.85, 0.68)
    d1 = Vector((0.10, 0.05, 0.07)) - fill_obj.location
    fill_obj.rotation_euler = d1.to_track_quat('-Z', 'Y').to_euler()

    # Specular-only studio reflection softbox (visible_diffuse = False)
    # Paints vivid emerald-magenta thin-film AR reflection across the convex lens & champagne F82 titanium
    strip_data = bpy.data.lights.new("LensReflectionSoftbox", type='AREA')
    strip_data.shape = 'RECTANGLE'
    strip_data.size = 0.75
    strip_data.size_y = 0.34
    strip_data.energy = 12.0
    strip_data.color = (1.0, 0.99, 0.98)
    strip_obj = bpy.data.objects.new("LensReflectionSoftbox", strip_data)
    bpy.context.collection.objects.link(strip_obj)
    strip_obj.visible_diffuse = False
    strip_obj.location = (-0.22, -0.78, 0.68)
    d2 = Vector((0.14, 0.02, 0.06)) - strip_obj.location
    strip_obj.rotation_euler = d2.to_track_quat('-Z', 'Y').to_euler()


def setup_camera():
    scene = bpy.context.scene
    cam_data = bpy.data.cameras.new("Editorial70mm")
    cam_data.lens = 68.0
    cam_data.sensor_width = 36.0
    cam_data.dof.use_dof = True
    cam_data.dof.aperture_fstop = 5.6

    cam_obj = bpy.data.objects.new("Editorial70mm", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    cam_obj.location = Vector((-0.15, -1.00, 0.31))
    target = Vector((0.04, 0.08, 0.080))
    direction = target - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    cam_data.dof.focus_distance = (Vector((0.06, 0.02, 0.06)) - cam_obj.location).length
    return cam_obj


def build_scene():
    args = parse_args()
    out_path = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    clear_scene()
    if args.mode == "final":
        setup_cycles_hip(samples=176, res_x=1600, res_y=900)
    else:
        setup_cycles_hip(samples=48, res_x=800, res_y=450)

    create_studio_architecture()
    mat_crystal = make_caustic_crystal_glass("BorosilicateCrystal", ior=1.52, roughness=0.0)

    # 1. Tall 6-flute borosilicate crystal cylinder on travertine plinth (right-rear)
    build_fluted_crystal_cylinder((0.265, 0.215, 0.018), mat_crystal)

    # 2. Precision camera lens resting at center-right, front coated convex lens facing camera-left
    build_precision_camera_lens(
        loc=(0.205, 0.075, 0.057),
        target_point=(-0.05, -0.15, 0.064),
    )

    # 3. Solid optical borosilicate crystal sphere in foreground-center-left (focal MNEE caustic)
    build_crystal_sphere_lens("OpticalCrystalSphere", (-0.015, -0.050, 0.0), radius=0.044, mat_glass=mat_crystal)

    # 4. Solid optical glass cylindrical condenser lens resting on the left-rear stone
    build_optical_cylinder_bar(
        "OpticalCondenserRod",
        loc=(-0.125, 0.20, 0.0245),
        radius=0.024,
        length=0.145,
        rot_euler=Euler((math.radians(90.0), 0.0, math.radians(24.0)), 'XYZ'),
        mat_glass=mat_crystal,
    )

    # 5. Leaning 52mm dichroic thin-film optical filter resting near right-front of lens barrel
    build_dichroic_optical_filter(
        loc=(0.245, -0.048, 0.0385),
        rot_euler=Euler((math.radians(72.0), math.radians(0.0), math.radians(-30.0)), 'XYZ'),
    )

    setup_lighting_and_world()
    setup_camera()

    bpy.context.scene.render.filepath = out_path
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    dt = time.time() - t0
    print(f"[DONE] Rendered {out_path} ({args.mode}) in {dt:.2f}s", flush=True)


if __name__ == "__main__":
    build_scene()
