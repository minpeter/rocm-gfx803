"""Hunyuan3D-2.1 on gfx803 under the ROCm 10.1 rootfs: shape (3.3B DiT + ShapeVAE), then optionally PBR paint.

  scripts/rocm-chroot 10 .venv7/bin/python scripts/run_hunyuan.py shape <out_dir> <name>...   -> hunyuan_shape.glb
  python scripts/run_hunyuan.py clean <out_dir> <name>...   drop floaters from an existing hunyuan_shape.glb, in place
  python scripts/run_hunyuan.py paint <out_dir> <name>...   textures <name>/hunyuan_shape.glb -> hunyuan_paint.obj
                                                            (+ .mtl, albedo/metallic/roughness JPEGs), hunyuan_paint.glb,
                                                            hunyuan_paint_timing.json
  Env: HUNYUAN_STEPS (shape, default 50), HUNYUAN_OCTREE (shape, default 384), HUNYUAN_VOLUME=dense|hierarchical (shape
  volume decoder, default hierarchical on GPU and dense on CPU; the GPU default was switched after the A/B v2 run showed a
  byte-identical mesh at 2.63x end-to-end), DEVICE=cpu (shape only: the fp32 CPU
  reference, no offload, same CPU-seeded noise as the GPU run), HUNYUAN_VIEWS / HUNYUAN_RES / HUNYUAN_RENDER /
  HUNYUAN_TEXTURE (paint, defaults 6 / 512 / 2048 / 4096 as upstream).

Not the ROCm 7.14 rootfs: its torch (2.13 git build) gets layer and RMS norm wrong on gfx803 for every width from 256
up, fp16 and fp32 alike, and the DINOv2 conditioner, the DiT and the ShapeVAE all normalise at 1024 or 2048, so every
mesh came out as hundreds of fragments. check_layer_norm() refuses such a build. .venv7's packages import unchanged
under ROCm 10.1 (torch itself comes from the rootfs through the venv's .pth link); its two HIP extensions are rebuilt
for 10.1 (see Port (paint) below). Under 10.1, torch.topk on the GPU hangs or faults, so
the DiT's MoE gate picks its experts with max + scatter instead (patch_moe_gate).

Port (shape): fp16 instead of bf16 (gfx803 has none), no torch.compile, eager SDPA via gfx803_ops.chunked_sdpa,
model CPU offload (conditioner -> DiT -> VAE one at a time: the 3.3B DiT alone is 6.6 GB in fp16), marching cubes
with scikit-image (HUNYUAN_MC=mc) or HIP diso (dmc). torch.cuda.empty_cache disabled (ROCm fork hipFree spin).

Port (paint): attention through gfx803_ops.chunked_sdpa, installed before the models are built (the multiview UNet's
processors and transformers' DINOv2 look F.scaled_dot_product_attention up at call time; on the math path the
6-view attention would materialise 24,576-token score matrices). custom_rasterizer and diso (HUNYUAN_MC=dmc) are
rebuilt in .venv7 for torch 2.14 under ROCm 10.1 (scripts/build-hunyuan-ext10.sh). diffusers 0.42 loads the bundled
custom pipeline only with trust_remote_code. The diffusion pipeline and DINOv2-giant move to the GPU only for the
multiview diffusion (the 4096 px UV rasterisation and the bake need the room), the VAE runs one image at a time and
the SDPA score budget defaults to 64 MB (GFX803_SDPA_BUDGET_MB overrides). hy3dpaint imports bpy only for its OBJ->GLB step and bpy has no wheel for
this Python, so a placeholder module lets the import through and obj_to_glb writes the GLB with trimesh. The remesh
step's decimation runs through Open3D as the pinned trimesh 4.4.7 did (trimesh 5 changed that call).
"""
import json
import os
import sys
import time
import types

import torch

torch.cuda.empty_cache = lambda: None
from PIL import Image  # noqa: E402

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
hy = os.path.join(here, 'third_party/Hunyuan3D-2.1')
sys.path[:0] = [os.path.join(hy, 'hy3dshape'), os.path.join(hy, 'hy3dpaint'), here]
os.environ.setdefault('HY3DGEN_MODELS', os.path.join(here, 'weights'))
import gfx803_ops  # noqa: E402


def timed_json(path, data):
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
    print(os.path.basename(os.path.dirname(path)), data, flush=True)


# The checkpoint's DINOv2 conditioner uses transformers 4 attention names; transformers 5 renamed exactly these four.
DINO_RENAMES = [('.attention.attention.query.', '.attention.q_proj.'), ('.attention.attention.key.', '.attention.k_proj.'),
                ('.attention.attention.value.', '.attention.v_proj.'), ('.attention.output.dense.', '.attention.o_proj.')]


def patch_conditioner_keys():
    from hy3dshape.models.conditioner import SingleImageEncoder
    load = SingleImageEncoder.load_state_dict

    def load_renamed(self, state_dict, *args, **kwargs):
        renamed = {}
        for key, value in state_dict.items():
            for old, new in DINO_RENAMES:
                key = key.replace(old, new)
            renamed[key] = value
        return load(self, renamed, *args, **kwargs)
    SingleImageEncoder.load_state_dict = load_renamed


def check_layer_norm():
    """Compare one GPU layer norm at the DiT's width with the CPU and stop on a build that gets it wrong."""
    x = torch.randn(64, 2048)
    error = (torch.nn.functional.layer_norm(x.cuda(), (2048,)).cpu() - torch.nn.functional.layer_norm(x, (2048,)))
    error = error.abs().max().item()
    if error > 1e-3:
        raise RuntimeError(f'torch {torch.__version__} computes layer norm wrong on this GPU (max error {error:.3g}); '
                           'run under the ROCm 10.1 rootfs: scripts/rocm-chroot 10 ...')


def patch_moe_gate():
    """The DiT's MoE gate (blocks 15-20) without torch.topk, which hangs or raises an illegal memory access on the
    ROCm 10.1 build for its [tokens, 8] scores in fp16 and fp32 alike: the top experts are taken one at a time with
    max, masking each pick with -inf. Same experts and weights as the original (softmax scores, not renormalised).
    The pipeline never calls eval(), so MoEBlock runs its training branch, which only threads the auxiliary loss
    into backward; a zero scalar stands in for it."""
    from hy3dshape.models.denoisers.moe_layers import MoEGate

    def forward(self, hidden_states):
        scores = torch.nn.functional.linear(hidden_states.reshape(-1, hidden_states.shape[-1]), self.weight).softmax(-1)
        remaining, weights, indices = scores, [], []
        for _ in range(self.top_k):
            weight, index = remaining.max(dim=-1, keepdim=True)
            weights.append(weight)
            indices.append(index)
            remaining = remaining.scatter(-1, index, float('-inf'))
        return torch.cat(indices, -1), torch.cat(weights, -1), scores.new_zeros(()) if self.training else None
    MoEGate.forward = forward


def drop_floaters(mesh, min_face_ratio=0.005):
    """Remove connected components with fewer than min_face_ratio of the faces: marching cubes leaves a few isolated
    triangles where the occupancy only grazes the level. Same rule as hy3dshape's FloaterRemover (pymeshlab,
    nbfaceratio 0.005), done with trimesh."""
    import trimesh
    parts = mesh.split(only_watertight=False)
    keep = [part for part in parts if len(part.faces) >= min_face_ratio * len(mesh.faces)]
    return trimesh.util.concatenate(keep) if len(keep) < len(parts) else mesh


def clean(out_dir, names):
    import trimesh
    for name in names:
        path = os.path.join(out_dir, name, 'hunyuan_shape.glb')
        loaded = trimesh.load(path, force='mesh')
        mesh = trimesh.Trimesh(loaded.vertices, loaded.faces)
        cleaned = drop_floaters(mesh)
        cleaned.export(path)
        print(name, {'faces': [len(mesh.faces), len(cleaned.faces)], 'watertight': cleaned.is_watertight,
                     'components': [len(mesh.split(only_watertight=False)), len(cleaned.split(only_watertight=False))]},
              flush=True)


HIERARCHICAL_PATCHES = (
    'hierarchical-float-queries.patch',
    'hierarchical-max-dilate.patch',
)


def _apply_patch_idempotent(repo_dir, patch_path):
    """Apply a unified diff to repo_dir idempotently via patch(1) or git apply. Returns True if newly applied."""
    import shutil
    import subprocess
    if shutil.which('patch'):
        if subprocess.run(['patch', '-p1', '--batch', '--forward', '--dry-run', '-i', patch_path],
                          cwd=repo_dir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
            subprocess.run(['patch', '-p1', '--batch', '--forward', '-i', patch_path],
                           cwd=repo_dir, check=True)
            return True
        if subprocess.run(['patch', '-p1', '--batch', '--reverse', '--dry-run', '-i', patch_path],
                          cwd=repo_dir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
            return False
    elif shutil.which('git'):
        if subprocess.run(['git', '-C', repo_dir, 'apply', '--check', patch_path],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
            subprocess.run(['git', '-C', repo_dir, 'apply', patch_path], check=True)
            return True
        if subprocess.run(['git', '-C', repo_dir, 'apply', '--reverse', '--check', patch_path],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
            return False
    else:
        sys.exit(f'Neither patch nor git found in PATH to apply {patch_path}; run scripts/fetch-hard.sh on the host first')
    sys.exit(f'{patch_path} neither applies nor reverses cleanly against {repo_dir}')


def hierarchical_float_queries():
    """Return upstream HierarchicalVolumeDecoding after ensuring the two gfx803 patches are applied.

    - hierarchical-float-queries.patch: builds refinement query coordinates in float32 instead of int64 (upstream
      truncates the grid step 2.02/192 to 0 and the box corner to -1 so every refined query lands on (-1, -1, -1)).
    - hierarchical-max-dilate.patch: replaces the 3x3x3 ones-Conv3d dilation (which allocates a 2.87 GiB im2col buffer
      at 385^3) with three 1-D shifted-max passes.
    """
    import importlib
    from hy3dshape.models.autoencoders import volume_decoders
    patch_dir = os.path.join(here, 'patches', 'Hunyuan3D-2.1')
    changed = False
    for filename in HIERARCHICAL_PATCHES:
        if _apply_patch_idempotent(hy, os.path.join(patch_dir, filename)):
            changed = True
    if changed:
        importlib.reload(volume_decoders)
    return volume_decoders.HierarchicalVolumeDecoding()


def shape(out_dir, names):
    from hy3dshape.models.autoencoders import attention_blocks, attention_processors
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
    on_gpu = os.environ.get('DEVICE', 'cuda') == 'cuda'
    if on_gpu:
        check_layer_norm()
    else:
        torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '6')))
    patch_conditioner_keys()
    patch_moe_gate()
    gfx803_ops.install_sdpa(half=True)
    # The ShapeVAE binds F.scaled_dot_product_attention when it is imported, so install_sdpa alone leaves its 16
    # self-attention layers and the occupancy decoder's cross-attention on torch's math path, which upcasts to fp32 and
    # materialises 2 GB of scores per 8000-query chunk; through chunked_sdpa the volume decode runs about 2x faster.
    attention_blocks.scaled_dot_product_attention = torch.nn.functional.scaled_dot_product_attention
    attention_processors.scaled_dot_product_attention = torch.nn.functional.scaled_dot_product_attention
    started = time.time()
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained('Hunyuan3D-2.1', subfolder='hunyuan3d-dit-v2-1',
                                                            device='cpu',
                                                            dtype=torch.float16 if on_gpu else torch.float32,
                                                            use_safetensors=False)
    if on_gpu:
        # The pipeline ships diffusers' offload code but not the `components` it walks; accelerate hooks then move one
        # fp16 model at a time to the GPU (a same-dtype copy, so the fused-cast fault in run_triposg.py does not apply).
        type(pipe).components = property(lambda p: {'conditioner': p.conditioner, 'model': p.model, 'vae': p.vae})
        pipe.enable_model_cpu_offload(device='cuda')
    if os.environ.get('HUNYUAN_VOLUME', 'hierarchical' if on_gpu else 'dense') == 'hierarchical':
        # hy3dshape's coarse-to-fine volume decoder at the same octree resolution: occupancy only near the surface instead
        # of all 384^3 points, which took 2,794 s of the 4,366 s character run. Its FlashVDM key selection stays off
        # (adaptive_kv_selection) because that path calls torch.topk, which hangs on this ROCm 10.1 build.
        pipe.vae.enable_flashvdm_decoder(enabled=True, adaptive_kv_selection=False,
                                         mc_algo=os.environ.get('HUNYUAN_MC', 'mc'))
        pipe.vae.volume_decoder = hierarchical_float_queries()
    load_seconds = time.time() - started
    steps = int(os.environ.get('HUNYUAN_STEPS', '50'))
    octree = int(os.environ.get('HUNYUAN_OCTREE', '384'))
    for name in names:
        folder = os.path.join(out_dir, name)
        image = Image.open(os.path.join(folder, 'input.png')).convert('RGBA')
        if on_gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            pipe.device = torch.device('cuda')  # inputs go to the GPU; maybe_free_model_hooks resets this to cpu
        started = time.time()
        mesh = pipe(image=image, num_inference_steps=steps,
                    generator=torch.Generator('cpu').manual_seed(42), octree_resolution=octree,
                    num_chunks=int(os.environ.get('HUNYUAN_CHUNKS', '8000')),
                    mc_algo=os.environ.get('HUNYUAN_MC', 'mc'))[0]
        if on_gpu:
            torch.cuda.synchronize()
        seconds = time.time() - started
        mesh = drop_floaters(mesh)
        mesh.export(os.path.join(folder, 'hunyuan_shape.glb'))
        timed_json(os.path.join(folder, 'hunyuan_timing.json'),
                   {'seconds': seconds, 'load_seconds': load_seconds, 'faces': int(len(mesh.faces)),
                    'peak_vram_gb': torch.cuda.max_memory_allocated() / 2**30 if on_gpu else None,
                    'device': 'cuda' if on_gpu else 'cpu', 'steps': steps, 'octree_resolution': octree,
                    'volume_decoder': type(pipe.vae.volume_decoder).__name__})


def mesh_simplify_trimesh(inputpath, outputpath, target_count=40000):
    """hy3dpaint's utils/simplify_mesh_utils.mesh_simplify_trimesh as its pinned trimesh 4.4.7 ran it: quadric
    decimation down to target_count faces through Open3D (trimesh 5 in .venv7 takes a ratio first and needs
    fast_simplification, so upstream's call raises). The mesh is read with trimesh instead of pymeshlab, whose IO
    plugins need libOpenGL.so.0, which the ROCm 10.1 rootfs lacks; for the single untextured mesh shape() writes, both
    read the same triangles, and upstream reloaded pymeshlab's OBJ through trimesh anyway."""
    import numpy as np
    import open3d as o3d
    import trimesh
    current = trimesh.load(inputpath, force='mesh')
    if len(current.faces) > target_count:
        simple = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(current.vertices.copy()),
                                           o3d.utility.Vector3iVector(current.faces.copy()))
        simple = simple.simplify_quadric_decimation(int(target_count))
        current = trimesh.Trimesh(vertices=np.asarray(simple.vertices), faces=np.asarray(simple.triangles))
    current.export(outputpath)


def obj_to_glb(obj_path, glb_path, *args, **kwargs):
    """hy3dpaint's convert_obj_to_glb without Blender. The OBJ that MeshRender.save_mesh writes (positions, UVs,
    map_Kd albedo, map_Pm metallic and map_Pr roughness as grey images in its .mtl) becomes a glTF PBR material:
    baseColorTexture, and a metallicRoughnessTexture with roughness in G and metallic in B, the packing the glTF spec
    and Blender's exporter use. Normals are smooth over the welded surface, so the UV seams the vertices are split
    along do not show. Raises on failure instead of returning False."""
    import numpy as np
    import trimesh
    folder = os.path.dirname(obj_path)
    maps = {}
    with open(os.path.splitext(obj_path)[0] + '.mtl') as mtl:
        for line in mtl:
            key, _, value = line.strip().partition(' ')
            if key in ('map_Kd', 'map_Pm', 'map_Pr'):
                maps[key] = os.path.join(folder, value.split()[-1])
    positions, uvs, corners = [], [], []
    with open(obj_path) as obj:
        for line in obj:
            if line.startswith('v '):
                positions.append(line.split()[1:4])
            elif line.startswith('vt '):
                uvs.append(line.split()[1:3])
            elif line.startswith('f '):
                corners.extend(corner.split('/')[:2] for corner in line.split()[1:4])
    positions, uvs = np.asarray(positions, np.float64), np.asarray(uvs, np.float64)
    corners = np.asarray(corners, np.int64) - 1  # [faces * 3, (position, uv)]
    pairs, vertex_of_corner = np.unique(corners, axis=0, return_inverse=True)
    welded_positions, welded_of_position = np.unique(positions, axis=0, return_inverse=True)
    welded_of_position = welded_of_position.reshape(-1)
    welded = trimesh.Trimesh(welded_positions, welded_of_position[corners[:, 0]].reshape(-1, 3), process=False)
    albedo = Image.open(maps['map_Kd']).convert('RGB')
    if 'map_Pm' in maps and 'map_Pr' in maps:
        metallic = Image.open(maps['map_Pm']).convert('L')
        roughness = Image.open(maps['map_Pr']).convert('L').resize(metallic.size)
        packed = Image.merge('RGB', (Image.new('L', metallic.size, 255), roughness, metallic))
        material = trimesh.visual.material.PBRMaterial(baseColorTexture=albedo, metallicRoughnessTexture=packed,
                                                       metallicFactor=1.0, roughnessFactor=1.0)
    else:
        material = trimesh.visual.material.PBRMaterial(baseColorTexture=albedo, metallicFactor=0.0,
                                                       roughnessFactor=0.5)
    mesh = trimesh.Trimesh(positions[pairs[:, 0]], vertex_of_corner.reshape(-1, 3),
                           vertex_normals=welded.vertex_normals[welded_of_position[pairs[:, 0]]],
                           visual=trimesh.visual.TextureVisuals(uv=uvs[pairs[:, 1]], material=material),
                           process=False)
    mesh.export(glb_path, include_normals=True)
    return True


def paint(out_dir, names):
    check_layer_norm()
    gfx803_ops.install_sdpa(half=True)
    if 'GFX803_SDPA_BUDGET_MB' not in os.environ:  # ~6 GB of paint weights stay on the card, as with the shape DiT
        gfx803_ops.SCORE_BUDGET_BYTES = 64 * 2**20
    # bpy (Blender as a module) has no wheel for this Python; hy3dpaint imports it at module level for its OBJ->GLB
    # step only, which obj_to_glb replaces below.
    sys.modules.setdefault('bpy', types.ModuleType('bpy'))
    import huggingface_hub
    download = huggingface_hub.snapshot_download
    # The paint loader snapshot_downloads the HF repo id; serve it from the token-free local copy instead.
    huggingface_hub.snapshot_download = lambda repo_id, **kw: (os.path.join(here, 'weights/Hunyuan3D-2.1')
                                                               if repo_id == 'tencent/Hunyuan3D-2.1'
                                                               else download(repo_id, **kw))
    out_dir = os.path.abspath(out_dir)
    os.chdir(hy)  # multiview_cfg_path is relative to the repo root
    try:
        from utils.torchvision_fix import apply_fix
        apply_fix()
    except ImportError:
        pass
    import diffusers
    paint_pipeline = os.path.realpath(os.path.join(hy, 'hy3dpaint', 'hunyuanpaintpbr'))
    load_pipeline = diffusers.DiffusionPipeline.from_pretrained.__func__

    def load_bundled(cls, *args, **kwargs):
        # diffusers 0.42 runs a local custom_pipeline (and its custom UNet module) only with trust_remote_code; upstream
        # pins 0.30, which did not ask. Only hy3dpaint's own bundled hunyuanpaintpbr code gets the flag.
        if os.path.realpath(str(kwargs.get('custom_pipeline', ''))) == paint_pipeline:
            kwargs.setdefault('trust_remote_code', True)
        return load_pipeline(cls, *args, **kwargs)
    diffusers.DiffusionPipeline.from_pretrained = classmethod(load_bundled)
    import textureGenPipeline
    from textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline
    from utils import simplify_mesh_utils
    textureGenPipeline.convert_obj_to_glb = obj_to_glb
    simplify_mesh_utils.mesh_simplify_trimesh = mesh_simplify_trimesh
    config = Hunyuan3DPaintConfig(int(os.environ.get('HUNYUAN_VIEWS', '6')), int(os.environ.get('HUNYUAN_RES', '512')))
    config.dino_ckpt_path = os.path.join(here, 'weights/dinov2-giant')
    config.realesrgan_ckpt_path = os.path.join(here, 'weights/RealESRGAN_x4plus.pth')
    config.render_size = int(os.environ.get('HUNYUAN_RENDER', str(config.render_size)))
    config.texture_size = int(os.environ.get('HUNYUAN_TEXTURE', str(config.texture_size)))
    config.device = 'cuda'
    started = time.time()
    pipe = Hunyuan3DPaintPipeline(config)
    # The 6 views x 2 PBR maps go through the VAE as one batch; MIOpen's fp16 3x3 conv asks for an im2col workspace of
    # about 0.6 GB per 512 px image (InstantMesh's 960x640 decode asked 2.64 GiB on this card), so one image at a time.
    multiview = pipe.models['multiview_model']
    multiview.pipeline.vae.enable_slicing()
    # Only the stage that runs holds the card. Upstream keeps the diffusion pipeline (about 3.6 GB in fp16) and
    # DINOv2-giant (2.3 GB) resident, and on 8 GB the UV rasterisation at texture size 4096 then ran out of memory in
    # load_mesh (a 384 MiB gather with 7.06 GB allocated). Both wait on the CPU (same-dtype fp16 copies) and come over
    # only for the multiview diffusion; DINOv2 goes back before the UNet runs.
    multiview.pipeline.to('cpu')
    dino = multiview.dino_v2.to('cpu')

    def dino_on_gpu(images):
        dino.to('cuda')
        try:
            return dino(images)
        finally:
            dino.to('cpu')
    multiview.dino_v2 = dino_on_gpu
    diffuse_views = multiview.forward_one

    def forward_on_gpu(*args, **kwargs):
        multiview.pipeline.to('cuda')
        try:
            return diffuse_views(*args, **kwargs)
        finally:
            multiview.pipeline.to('cpu')
    multiview.forward_one = forward_on_gpu
    load_seconds = time.time() - started
    for name in names:
        folder = os.path.join(out_dir, name)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.time()
        result = pipe(mesh_path=os.path.join(folder, 'hunyuan_shape.glb'),
                      image_path=os.path.join(folder, 'input.png'),
                      output_mesh_path=os.path.join(folder, 'hunyuan_paint.obj'), save_glb=True)
        torch.cuda.synchronize()
        timed_json(os.path.join(folder, 'hunyuan_paint_timing.json'),
                   {'seconds': time.time() - started, 'load_seconds': load_seconds, 'output': result,
                    'peak_vram_gb': torch.cuda.max_memory_allocated() / 2**30})


if __name__ == '__main__':
    command, out, *objects = sys.argv[1:]
    {'shape': shape, 'paint': paint, 'clean': clean}[command](out, objects)
