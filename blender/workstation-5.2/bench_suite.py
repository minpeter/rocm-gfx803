#!/usr/bin/env python3
import bpy, math, sys, time, numpy as np

def scene_pbr_showcase():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    w = bpy.data.worlds.new("W"); s.world = w; w.use_nodes = True
    nt = w.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground"); bg.inputs["Strength"].default_value = 0.4
    sky = nt.nodes.new("ShaderNodeTexSky"); sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_elevation = math.radians(25); sky.sun_rotation = math.radians(40)
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Floor with TexCoord(Object) -> Checker + Noise Bump (tests COV4 TexCoord + derivative path!)
    bpy.ops.mesh.primitive_plane_add(size=14, location=(0,0,0)); fl = bpy.context.active_object
    mf = bpy.data.materials.new("Floor"); mf.use_nodes = True; fnt = mf.node_tree
    bsdf = fnt.nodes["Principled BSDF"]; bsdf.inputs["Roughness"].default_value = 0.25
    tc = fnt.nodes.new("ShaderNodeTexCoord")
    chk = fnt.nodes.new("ShaderNodeTexChecker"); chk.inputs["Scale"].default_value = 10.0
    chk.inputs["Color1"].default_value = (0.12,0.13,0.15,1.0); chk.inputs["Color2"].default_value = (0.75,0.75,0.72,1.0)
    ns = fnt.nodes.new("ShaderNodeTexNoise"); ns.inputs["Scale"].default_value = 18.0
    bmp = fnt.nodes.new("ShaderNodeBump"); bmp.inputs["Strength"].default_value = 0.15
    fnt.links.new(tc.outputs["Object"], chk.inputs["Vector"])
    fnt.links.new(tc.outputs["Object"], ns.inputs["Vector"])
    fnt.links.new(chk.outputs["Color"], bsdf.inputs["Base Color"])
    fnt.links.new(ns.outputs["Fac"], bmp.inputs["Height"])
    fnt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    fl.data.materials.append(mf)

    # Metallic Suzanne
    bpy.ops.mesh.primitive_monkey_add(size=1.5, location=(-1.6,0.2,0.95), rotation=(0,0,math.radians(25)))
    sz = bpy.context.active_object
    sub = sz.modifiers.new("Sub","SUBSURF"); sub.levels=2; sub.render_levels=3
    bpy.ops.object.shade_smooth()
    mm = bpy.data.materials.new("Metal"); mm.use_nodes = True
    mb = mm.node_tree.nodes["Principled BSDF"]
    mb.inputs["Base Color"].default_value = (0.95,0.68,0.25,1.0)
    mb.inputs["Metallic"].default_value = 1.0; mb.inputs["Roughness"].default_value = 0.18
    sz.data.materials.append(mm)

    # Glass sphere
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=0.85, location=(0.2,-0.6,0.85))
    gl = bpy.context.active_object; bpy.ops.object.shade_smooth()
    mg = bpy.data.materials.new("Glass"); mg.use_nodes = True
    gb = mg.node_tree.nodes["Principled BSDF"]
    gb.inputs["Base Color"].default_value = (0.85,0.96,1.0,1.0)
    gb.inputs["Roughness"].default_value = 0.04; gb.inputs["IOR"].default_value = 1.5
    gb.inputs["Transmission Weight"].default_value = 1.0
    gl.data.materials.append(mg)

    # SSS torus
    bpy.ops.mesh.primitive_torus_add(major_segments=64, minor_segments=32, major_radius=0.75, minor_radius=0.28,
                                     location=(1.8,0.4,0.75), rotation=(math.radians(55),0,math.radians(-20)))
    tr = bpy.context.active_object; bpy.ops.object.shade_smooth()
    ms = bpy.data.materials.new("SSS"); ms.use_nodes = True
    sb = ms.node_tree.nodes["Principled BSDF"]
    sb.inputs["Base Color"].default_value = (0.85,0.22,0.18,1.0)
    sb.inputs["Roughness"].default_value = 0.35
    sb.inputs["Subsurface Weight"].default_value = 0.6; sb.inputs["Subsurface Scale"].default_value = 0.12
    tr.data.materials.append(ms)

    bpy.ops.object.light_add(type="AREA", location=(-3.5,-3.5,4.5), rotation=(math.radians(50),0,math.radians(-42)))
    k = bpy.context.active_object; k.data.energy = 450; k.data.size = 2.0; k.data.color = (1.0,0.95,0.88)
    bpy.ops.object.light_add(type="AREA", location=(3.5,2.5,3.0), rotation=(math.radians(60),0,math.radians(130)))
    r = bpy.context.active_object; r.data.energy = 260; r.data.size = 1.5; r.data.color = (0.55,0.78,1.0)
    bpy.ops.object.camera_add(location=(0.0,-5.8,2.5), rotation=(math.radians(72),0,0))
    s.camera = bpy.context.active_object
    return s

def scene_vol_ao_bevel():
    s = scene_pbr_showcase()
    # Add heterogeneous procedural volume cloud + AO/Bevel pedestal
    bpy.ops.mesh.primitive_cube_add(size=2.4, location=(-2.0,-1.4,1.2))
    vc = bpy.context.active_object
    mv = bpy.data.materials.new("VolCloud"); mv.use_nodes = True; nt = mv.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    pv = nt.nodes.new("ShaderNodeVolumePrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    ns = nt.nodes.new("ShaderNodeTexNoise"); ns.inputs["Scale"].default_value = 3.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.45; ramp.color_ramp.elements[0].color = (0,0,0,1)
    ramp.color_ramp.elements[1].position = 0.75; ramp.color_ramp.elements[1].color = (0.6,0.6,0.6,1)
    nt.links.new(tc.outputs["Generated"], ns.inputs["Vector"])
    nt.links.new(ns.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], pv.inputs["Density"])
    pv.inputs["Color"].default_value = (0.9, 0.7, 0.45, 1.0)
    nt.links.new(pv.outputs["Volume"], out.inputs["Volume"])
    vc.data.materials.append(mv)

    # Add AO + Bevel cube
    bpy.ops.mesh.primitive_cube_add(size=0.9, location=(0.2,1.6,0.45), rotation=(0,0,math.radians(22)))
    ac = bpy.context.active_object
    ma = bpy.data.materials.new("AOBevel"); ma.use_nodes = True; ant = ma.node_tree
    ab = ant.nodes["Principled BSDF"]
    ao = ant.nodes.new("ShaderNodeAmbientOcclusion"); ao.samples = 4
    bev = ant.nodes.new("ShaderNodeBevel"); bev.samples = 4
    ant.links.new(ao.outputs["Color"], ab.inputs["Base Color"])
    ant.links.new(bev.outputs["Normal"], ab.inputs["Normal"])
    ac.data.materials.append(ma)
    return s

def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    scene_name, mode, out_path = argv[0], argv[1], argv[2]
    samples, rx, ry = int(argv[3]), int(argv[4]), int(argv[5])
    denoise = argv[6].lower() == "true"

    s = scene_pbr_showcase() if scene_name == "pbr" else scene_vol_ao_bevel()
    s.render.resolution_x = rx; s.render.resolution_y = ry
    s.render.resolution_percentage = 100
    s.render.image_settings.file_format = "PNG"
    s.render.filepath = out_path

    if mode in ("EEVEE_GL", "EEVEE_VK"):
        s.render.engine = "BLENDER_EEVEE"
        s.eevee.taa_render_samples = samples
    else:
        s.render.engine = "CYCLES"
        s.cycles.samples = samples
        s.cycles.use_adaptive_sampling = True
        s.cycles.adaptive_threshold = 0.02
        s.cycles.use_denoising = denoise
        s.cycles.denoiser = "OPENIMAGEDENOISE"
        s.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        if mode == "CPU":
            prefs.compute_device_type = "NONE"
            s.cycles.device = "CPU"
        else:
            prefs.compute_device_type = "HIP"
            prefs.get_devices()
            for d in prefs.devices: d.use = (d.type == "HIP")
            s.cycles.device = "GPU"

    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    dt = time.perf_counter() - t0
    print(f"BENCH scene={scene_name} mode={mode} res={rx}x{ry} spp={samples} denoise={denoise} elapsed={dt:.3f}s")

if __name__ == "__main__":
    main()
