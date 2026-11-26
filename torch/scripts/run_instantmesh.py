"""InstantMesh (TencentARC, instant-mesh-large: Zero123++ v1.2 multiview diffusion + FlexiCubes LRM) on gfx803 under
the ROCm 10.1 rootfs.

  python scripts/run_instantmesh.py <out_dir> <name>...   reads <out_dir>/<name>/input.png (RGBA), writes
                                                          instantmesh.glb, instantmesh_mv.png, instantmesh_input.png,
                                                          instantmesh_timing.json
  env DEVICE=cpu|cuda (default cuda; cpu runs fp32 everywhere for the reference)
      INSTANTMESH_MV=<png>  skip the diffusion and reconstruct from this 960x640 multiview image ("{name}" is replaced
                            by the object name), to compare the deterministic reconstruction stage across devices
      INSTANTMESH_STEPS     Zero123++ steps (default 75, as upstream run.py)
      INSTANTMESH_FC_DEVICE device for the FlexiCubes grid and the triplane MLPs (default DEVICE; cpu is the
                            fallback if torch.unique/sort misbehave on the GPU)
      INSTANTMESH_STAGE     all (default) | diffusion: stop after the multiview images (+ instantmesh_diffusion.json).
                            On the 8 GB card the diffusion pipeline's memory stays reserved in torch's cache
                            (empty_cache is disabled), so the gfx803 run does diffusion and reconstruction in two
                            processes; INSTANTMESH_MV pointing at a folder's own multiview merges its diffusion stats

Port (patches/InstantMesh.patch, InstantMesh 08822c5): nvdiffrast/xatlas are imported only for rendering and texture
maps, so the mesh is exported with vertex colours as upstream does without --export_texmap. The DINO encoder and the
triplane transformer's nn.MultiheadAttention go through F.scaled_dot_product_attention (gfx803_ops.chunked_sdpa, fp16)
instead of explicit fp32 batched matmuls, and triplane plane projection replaces torch.bmm with an exact broadcast
multiply-sum (strided-batched fp32 GEMM is wrong on gfx803). The FlexiCubes geometry query is chunked (upstream needs
~20 GB at grid 128). The DINO weights come from the InstantMesh checkpoint (config-only init). Zero123++ runs in fp16
on the GPU (upstream default) and the LRM in fp32; the stages run one after the other with the finished one moved to
the CPU. torch.cuda.empty_cache is disabled (ROCm fork hipFree spin), weights are cast on the CPU before the device copy.

Axis convention: as upstream app.py writes its glb. FlexiCubes returns the mesh in the cameras' z-up world (input view
from +x), so app.py first reorders the axes to (y, z, x), making z the glTF up axis, then applies save_glb's
x -> -x, z -> -z. Both are rotations, so the winding is unchanged.
"""
import importlib.util
import json
import os
import random
import sys
import time

import numpy as np
import torch

torch.cuda.empty_cache = lambda: None

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
repo = os.path.join(here, 'third_party/InstantMesh')
sys.path[:0] = [repo, here]
import gfx803_ops  # noqa: E402

gfx803_ops.install_sdpa(half=True)  # before diffusers/transformers bind anything; a no-op for CPU tensors
torch.backends.mha.set_fastpath_enabled(False)  # the fast path calls the native attention op, not F.sdpa

import trimesh  # noqa: E402
from diffusers import EulerAncestralDiscreteScheduler, UNet2DConditionModel  # noqa: E402
from einops import rearrange  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision.transforms import v2  # noqa: E402

from src.utils.camera_util import get_zero123plus_input_cameras  # noqa: E402
from src.utils.infer_util import resize_foreground  # noqa: E402
from src.utils.train_util import instantiate_from_config  # noqa: E402

DEVICE = os.environ.get('DEVICE', 'cuda')
FC_DEVICE = os.environ.get('INSTANTMESH_FC_DEVICE', DEVICE)
STEPS = int(os.environ.get('INSTANTMESH_STEPS', '75'))
MV = os.environ.get('INSTANTMESH_MV')
STAGE = os.environ.get('INSTANTMESH_STAGE', 'all')
SEED = 42
FOREGROUND_RATIO = 0.85
CONFIG = os.path.join(repo, 'configs/instant-mesh-large.yaml')
WEIGHTS = os.path.join(here, 'weights/InstantMesh')
ZERO123PLUS = os.path.join(here, 'weights/zero123plus-v1.2')
GPU = DEVICE == 'cuda'
DIFFUSION_DTYPE = torch.float16 if GPU else torch.float32


def sync():
    if GPU:
        torch.cuda.synchronize()


def reset_peak():
    if GPU:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def peak_gb():
    return torch.cuda.max_memory_allocated() / 2**30 if GPU else None


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def load_diffusion():
    # InstantMesh's own copy of the custom pipeline: it pastes the RGBA input on white, as its UNet was finetuned for.
    spec = importlib.util.spec_from_file_location('zero123plus_pipeline', os.path.join(repo, 'zero123plus/pipeline.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The base UNet weights are fully replaced (strict=True), so only its config is fetched.
    unet = UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(os.path.join(ZERO123PLUS, 'unet')))
    unet.load_state_dict(torch.load(os.path.join(WEIGHTS, 'diffusion_pytorch_model.bin'), map_location='cpu'),
                         strict=True)
    pipeline = module.Zero123PlusPipeline.from_pretrained(ZERO123PLUS, unet=unet, torch_dtype=DIFFUSION_DTYPE)
    pipeline.scheduler = EulerAncestralDiscreteScheduler.from_config(pipeline.scheduler.config,
                                                                     timestep_spacing='trailing')
    if GPU:
        # The 960x640 VAE decode asked MIOpen for a 2.64 GiB im2col workspace (fp16 3x3 conv, 256 channels) with the
        # UNet and both CLIP encoders resident; diffusers' tiled decode (256 px tiles, 25% blended overlap) needs ~0.3.
        pipeline.vae.enable_tiling()
    return pipeline.to(DIFFUSION_DTYPE)


def load_reconstruction():
    config = OmegaConf.load(CONFIG)
    config.model_config.params.encoder_model_name = os.path.join(WEIGHTS, 'dino-vitb16')
    model = instantiate_from_config(config.model_config)
    # A Lightning checkpoint (hyper-parameters next to the state dict), pinned by sha256 in fetch-instantmesh.sh.
    state_dict = torch.load(os.path.join(WEIGHTS, 'instant_mesh_large.ckpt'), map_location='cpu',
                            weights_only=False)['state_dict']
    state_dict = {k[len('lrm_generator.'):]: v for k, v in state_dict.items() if k.startswith('lrm_generator.')}
    model.load_state_dict(state_dict, strict=True)
    model = model.eval().to(DEVICE)
    model.synthesizer.to(FC_DEVICE)
    model.init_flexicubes_geometry(FC_DEVICE, fovy=30.0, with_renderer=False)
    return model, config.infer_config


def diffuse(pipeline, names, out_dir):
    pipeline.to(DEVICE)
    stats = {}
    for name in names:
        folder = os.path.join(out_dir, name)
        image = resize_foreground(Image.open(os.path.join(folder, 'input.png')).convert('RGBA'), FOREGROUND_RATIO)
        image.save(os.path.join(folder, 'instantmesh_input.png'))
        seed_all()
        reset_peak()
        started = time.time()
        multiview = pipeline(image, num_inference_steps=STEPS).images[0]
        sync()
        stats[name] = {'diffusion_seconds': time.time() - started, 'diffusion_peak_vram_gb': peak_gb()}
        multiview.save(os.path.join(folder, 'instantmesh_mv.png'))
        print(name, 'multiview', stats[name], flush=True)
    pipeline.to('cpu')
    return stats


def reconstruct(model, infer_config, name, folder):
    source = MV.replace('{name}', name) if MV else os.path.join(folder, 'instantmesh_mv.png')
    multiview = Image.open(source).convert('RGB')
    if MV:
        multiview.save(os.path.join(folder, 'instantmesh_mv.png'))
    images = torch.from_numpy(np.asarray(multiview, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()
    images = rearrange(images, 'c (n h) (m w) -> (n m) c h w', n=3, m=2).unsqueeze(0)
    images = v2.functional.resize(images, 320, interpolation=3, antialias=True).clamp(0, 1).to(DEVICE)
    cameras = get_zero123plus_input_cameras(batch_size=1, radius=4.0).to(DEVICE)
    reset_peak()
    started = time.time()
    with torch.no_grad():
        planes = model.forward_planes(images, cameras)
        if not torch.isfinite(planes).all():
            raise FloatingPointError(f'{name}: non-finite triplanes (fp16 attention overflow?)')
        vertices, faces, colors = model.extract_mesh(planes.to(FC_DEVICE), use_texture_map=False, **infer_config)
    sync()
    seconds = time.time() - started
    vertices = vertices[:, [1, 2, 0]] @ np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=vertices.dtype)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=colors, process=False)
    mesh.export(os.path.join(folder, 'instantmesh.glb'))
    return mesh, {'recon_seconds': seconds, 'recon_peak_vram_gb': peak_gb()}


def main(out_dir, names):
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '6')))
    load_seconds = 0.0
    stats = {name: {} for name in names}
    if not MV:
        started = time.time()
        pipeline = load_diffusion()
        load_seconds += time.time() - started
        for name, values in diffuse(pipeline, names, out_dir).items():
            stats[name].update(values)
            with open(os.path.join(out_dir, name, 'instantmesh_diffusion.json'), 'w') as f:
                json.dump({**values, 'diffusion_load_seconds': load_seconds, 'steps': STEPS, 'seed': SEED,
                           'vae_tiling': GPU}, f, indent=2)
        del pipeline
        if STAGE == 'diffusion':
            return
    else:
        for name in names:
            folder = os.path.join(out_dir, name)
            resize_foreground(Image.open(os.path.join(folder, 'input.png')).convert('RGBA'),
                              FOREGROUND_RATIO).save(os.path.join(folder, 'instantmesh_input.png'))
    started = time.time()
    model, infer_config = load_reconstruction()
    load_seconds += time.time() - started
    for name in names:
        folder = os.path.join(out_dir, name)
        own_stats = os.path.join(folder, 'instantmesh_diffusion.json')
        if MV and os.path.exists(own_stats) and os.path.samefile(MV.replace('{name}', name),
                                                                 os.path.join(folder, 'instantmesh_mv.png')):
            stats[name].update(json.load(open(own_stats)))
        mesh, values = reconstruct(model, infer_config, name, folder)
        stats[name].update(values)
        peaks = [stats[name].get(k) for k in ('diffusion_peak_vram_gb', 'recon_peak_vram_gb')]
        timing = {'seconds': stats[name].get('diffusion_seconds', 0.0) + stats[name]['recon_seconds'],
                  **stats[name], 'load_seconds': load_seconds + stats[name].get('diffusion_load_seconds', 0.0),
                  'peak_vram_gb': max(p for p in peaks if p is not None) if GPU else None,
                  'device': DEVICE, 'flexicubes_device': FC_DEVICE,
                  'dtype': {'diffusion': str(DIFFUSION_DTYPE), 'reconstruction': 'torch.float32',
                            'attention': 'fp16 chunked_sdpa' if GPU else 'fp32 sdpa'},
                  'steps': stats[name].get('steps', None if MV else STEPS), 'seed': SEED, 'multiview_from': MV,
                  'settings': {'config': 'instant-mesh-large', 'foreground_ratio': FOREGROUND_RATIO, 'views': 6,
                               'grid_res': 128, 'scheduler': 'EulerAncestral trailing', 'guidance_scale': 4.0,
                               'texture': 'vertex colours'},
                  'torch': torch.__version__, 'hip': torch.version.hip,
                  'vertices': len(mesh.vertices), 'faces': len(mesh.faces)}
        with open(os.path.join(folder, 'instantmesh_timing.json'), 'w') as f:
            json.dump(timing, f, indent=2)
        print(name, timing, flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
