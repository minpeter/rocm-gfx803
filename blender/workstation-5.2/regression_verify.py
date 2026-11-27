#!/usr/bin/env python3
"""Regression verification suite for Blender 5.2.2 LTS Cycles HIP on gfx803.

Run with:
    blender --background --python regression_verify.py
"""
import ctypes
import math
import os
import tempfile
import time
import bpy
import numpy as np


def setup_hip(scene, samples=16, w=256, h=256, exr=False):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    if exr:
        scene.render.image_settings.file_format = "OPEN_EXR"
        scene.render.image_settings.color_depth = "32"
    else:
        scene.render.image_settings.file_format = "PNG"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "HIP"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "HIP")
    scene.cycles.device = "GPU"


def check_exr_finite(path):
    img = bpy.data.images.load(path)
    arr = np.empty(len(img.pixels), dtype=np.float32)
    img.pixels.foreach_get(arr)
    bpy.data.images.remove(img)
    return bool(np.isfinite(arr).all()), float(arr.mean()), float(arr.min()), float(arr.max())


def test_oidn_before_cycles():
    blender_dir = os.path.dirname(bpy.app.binary_path)
    oidn_lib = os.path.join(blender_dir, "lib", "libOpenImageDenoise.so.2")
    oidn = ctypes.CDLL(oidn_lib)
    oidn.oidnGetNumPhysicalDevices.restype = ctypes.c_int
    oidn_devs = oidn.oidnGetNumPhysicalDevices()
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "HIP"
    prefs.get_devices()
    hip_devs = [(d.name, d.type, d.use) for d in prefs.devices if d.type == "HIP"]
    assert len(hip_devs) >= 1, f"OIDN poisoned HIP device list: {prefs.devices}"
    print(f"CHECK OIDN_BEFORE_CYCLES: PASS (oidn_devs={oidn_devs}, hip={hip_devs})", flush=True)


def t_texcoord_bump(scene, tmpdir):
    setup_hip(scene, 16, 256, 256, exr=True)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, location=(0, 0, 1))
    sp = bpy.context.active_object
    m = bpy.data.materials.new("TC")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    ns = nt.nodes.new("ShaderNodeTexNoise")
    bmp = nt.nodes.new("ShaderNodeBump")
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])
    nt.links.new(ns.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(tc.outputs["Normal"], bsdf.inputs["Base Color"])
    sp.data.materials.append(m)
    bpy.ops.object.light_add(type="AREA", location=(-2, -3, 4))
    bpy.context.active_object.data.energy = 400
    bpy.ops.object.camera_add(location=(0, -4, 1.5), rotation=(math.radians(80), 0, 0))
    scene.camera = bpy.context.active_object
    out = os.path.join(tmpdir, "tc.exr")
    scene.render.filepath = out
    bpy.ops.render.render(write_still=True)
    ok, mn, lo, hi = check_exr_finite(out)
    assert ok and hi > 0.0, f"Non-finite or empty EXR: {ok} {mn} {lo} {hi}"
    return f"finite=True mean={mn:.3f} range=[{lo:.3f},{hi:.3f}]"


def t_vol_unbiased(scene, tmpdir):
    setup_hip(scene, 16, 256, 256, exr=True)
    scene.cycles.volume_biased = False
    bpy.ops.mesh.primitive_cube_add(size=2.2, location=(0, 0, 1.1))
    cb = bpy.context.active_object
    m = bpy.data.materials.new("HVU")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    pv = nt.nodes.new("ShaderNodeVolumePrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    ns = nt.nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 3.5
    nt.links.new(tc.outputs["Generated"], ns.inputs["Vector"])
    nt.links.new(ns.outputs["Fac"], pv.inputs["Density"])
    nt.links.new(pv.outputs["Volume"], out_node.inputs["Volume"])
    cb.data.materials.append(m)
    bpy.ops.object.light_add(type="POINT", location=(-2, -2, 3))
    bpy.context.active_object.data.energy = 900
    bpy.ops.object.camera_add(location=(0, -4.5, 1.8), rotation=(math.radians(72), 0, 0))
    scene.camera = bpy.context.active_object
    out = os.path.join(tmpdir, "vu.exr")
    scene.render.filepath = out
    bpy.ops.render.render(write_still=True)
    ok, mn, _, hi = check_exr_finite(out)
    assert ok and hi > 0.0
    return f"finite=True mean={mn:.3f}"


def t_vol_biased(scene, tmpdir):
    setup_hip(scene, 16, 256, 256, exr=True)
    scene.cycles.volume_biased = True
    bpy.ops.mesh.primitive_cube_add(size=2.2, location=(0, 0, 1.1))
    cb = bpy.context.active_object
    m = bpy.data.materials.new("HVB")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    vs = nt.nodes.new("ShaderNodeVolumeScatter")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    ns = nt.nodes.new("ShaderNodeTexNoise")
    nt.links.new(tc.outputs["Generated"], ns.inputs["Vector"])
    nt.links.new(ns.outputs["Fac"], vs.inputs["Density"])
    nt.links.new(vs.outputs["Volume"], out_node.inputs["Volume"])
    cb.data.materials.append(m)
    bpy.ops.object.light_add(type="POINT", location=(-2, -2, 3))
    bpy.context.active_object.data.energy = 900
    bpy.ops.object.camera_add(location=(0, -4.5, 1.8), rotation=(math.radians(72), 0, 0))
    scene.camera = bpy.context.active_object
    out = os.path.join(tmpdir, "vb.exr")
    scene.render.filepath = out
    bpy.ops.render.render(write_still=True)
    ok, mn, _, hi = check_exr_finite(out)
    assert ok and hi > 0.0
    return f"finite=True mean={mn:.3f}"


def t_ao_bevel_sss(scene, tmpdir):
    setup_hip(scene, 16, 256, 256, exr=True)
    bpy.ops.mesh.primitive_cube_add(size=1.5, location=(0, 0, 0.8))
    cb = bpy.context.active_object
    m = bpy.data.materials.new("ABS")
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Subsurface Weight"].default_value = 0.5
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    bev = nt.nodes.new("ShaderNodeBevel")
    nt.links.new(ao.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bev.outputs["Normal"], bsdf.inputs["Normal"])
    cb.data.materials.append(m)
    bpy.ops.object.light_add(type="AREA", location=(-2, -3, 4))
    bpy.context.active_object.data.energy = 400
    bpy.ops.object.camera_add(location=(0, -4, 1.8), rotation=(math.radians(74), 0, 0))
    scene.camera = bpy.context.active_object
    out = os.path.join(tmpdir, "abs.exr")
    scene.render.filepath = out
    bpy.ops.render.render(write_still=True)
    ok, mn, _, hi = check_exr_finite(out)
    assert ok and hi > 0.0
    return f"finite=True mean={mn:.3f}"


def t_mnee_disp_hair(scene, tmpdir):
    setup_hip(scene, 16, 256, 256, exr=True)
    scene.render.use_motion_blur = True
    bpy.ops.mesh.primitive_plane_add(size=8, location=(0, 0, 0))
    fl = bpy.context.active_object
    fl.cycles.is_caustics_receiver = True
    sub = fl.modifiers.new("Sub", "SUBSURF")
    sub.subdivision_type = "SIMPLE"
    sub.render_levels = 4
    mf = bpy.data.materials.new("Disp")
    mf.use_nodes = True
    mf.displacement_method = "DISPLACEMENT"
    ntf = mf.node_tree
    nf = ntf.nodes.new("ShaderNodeTexNoise")
    df = ntf.nodes.new("ShaderNodeDisplacement")
    df.inputs["Scale"].default_value = 0.2
    ntf.links.new(nf.outputs["Fac"], df.inputs["Height"])
    ntf.links.new(df.outputs["Displacement"], ntf.nodes["Material Output"].inputs["Displacement"])
    fl.data.materials.append(mf)

    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.7, location=(-0.9, 0, 0.8))
    sp = bpy.context.active_object
    bpy.ops.object.shade_smooth()
    sp.cycles.is_caustics_caster = True
    mg = bpy.data.materials.new("G")
    mg.use_nodes = True
    mg.node_tree.nodes["Principled BSDF"].inputs["Transmission Weight"].default_value = 1.0
    mg.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.03
    sp.data.materials.append(mg)

    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, location=(1.0, 0, 0.8))
    hp = bpy.context.active_object
    bpy.ops.object.particle_system_add()
    ps = hp.particle_systems[0].settings
    ps.type = "HAIR"
    ps.count = 150
    ps.hair_length = 0.5
    hp.location = (0.9, 0, 0.8)
    hp.keyframe_insert("location", frame=1)
    hp.location = (1.1, 0, 0.8)
    hp.keyframe_insert("location", frame=2)
    scene.frame_set(1)

    bpy.ops.object.light_add(type="POINT", location=(1.5, -1.5, 3.5))
    lt = bpy.context.active_object
    lt.data.energy = 600
    lt.data.cycles.is_caustics_light = True
    bpy.ops.object.camera_add(location=(0, -4.5, 2.2), rotation=(math.radians(65), 0, 0))
    scene.camera = bpy.context.active_object
    out = os.path.join(tmpdir, "mdh.exr")
    scene.render.filepath = out
    bpy.ops.render.render(write_still=True)
    ok, mn, _, hi = check_exr_finite(out)
    assert ok and hi > 0.0
    return f"finite=True mean={mn:.3f}"


def t_bake(scene, _tmpdir):
    setup_hip(scene, 8, 256, 256)
    bpy.ops.mesh.primitive_cube_add(size=1.5, location=(0, 0, 0.75))
    cb = bpy.context.active_object
    m = bpy.data.materials.new("BakeMat")
    m.use_nodes = True
    img = bpy.data.images.new("BakeImg", 256, 256)
    tex = m.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = img
    m.node_tree.nodes.active = tex
    cb.data.materials.append(m)
    bpy.ops.object.light_add(type="AREA", location=(-2, -2, 3))
    bpy.context.active_object.data.energy = 400
    bpy.ops.object.select_all(action="DESELECT")
    cb.select_set(True)
    bpy.context.view_layer.objects.active = cb
    bpy.ops.object.bake(type="COMBINED")
    arr = np.empty(len(img.pixels), dtype=np.float32)
    img.pixels.foreach_get(arr)
    assert bool(np.isfinite(arr).all()) and float(arr.max()) > 0.0
    return f"finite=True mean={float(arr.mean()):.3f}"


def main():
    test_oidn_before_cycles()
    with tempfile.TemporaryDirectory(prefix="gfx803-reg-") as tmpdir:
        for name, fn in [
            ("TEXCOORD_BUMP_DERIV", t_texcoord_bump),
            ("HETERO_VOL_UNBIASED", t_vol_unbiased),
            ("HETERO_VOL_BIASED", t_vol_biased),
            ("AO_BEVEL_SSS", t_ao_bevel_sss),
            ("MNEE_DISP_HAIR_MOTION", t_mnee_disp_hair),
            ("CYCLES_BAKE", t_bake),
        ]:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            t0 = time.perf_counter()
            detail = fn(bpy.context.scene, tmpdir)
            print(f"CHECK {name}: PASS ({time.perf_counter() - t0:.2f}s) {detail}", flush=True)


if __name__ == "__main__":
    main()
