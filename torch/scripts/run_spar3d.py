"""SPAR3D (Stability AI, Stable Point-Aware 3D: point diffusion + triplane reconstruction) on gfx803 under ROCm 10.1.

  python scripts/run_spar3d.py <out_dir> <name>...   reads <out_dir>/<name>/input.png (RGBA), writes spar3d.glb,
                                                     spar3d_points.ply, spar3d_input.png, spar3d_timing.json
  env DEVICE=cpu|cuda (default cuda)   cpu: fp32 everywhere (the CPU reference)
  env SPAR3D_POINTS=<ply>              skip the point diffusion and reconstruct from that point cloud (a
                                       spar3d_points.ply of an earlier run), to compare the deterministic stage
  env SPAR3D_ISO=cpu|cuda (default cpu) where the marching tetrahedra (torch.unique over edges) run

Pipeline as upstream run.py (commit fdc311b): foreground_crop(ratio 1.3) of the RGBA input (no rembg), 512 px
conditioning, 32 DDIM steps (eta 0) with guidance 3.0, triplane at 384 px, marching tetrahedra on the 160 grid,
remesh none. The glb carries vertex colours from the decoder's albedo head instead of upstream's baked texture
atlas: the geometry is identical, and texture_baker / uv_unwrapper (UV seams split vertices) stay off the path.
The DDIM start noise is drawn on the CPU from seed 42, so CPU and GPU denoise from the same noise.

Port (patches/stable-point-aware-3d.patch: DINOv2 and AlphaCLIP built from their architectures, since their weights
are in model.safetensors, so nothing is downloaded at run time; transparent_background imported only by rembg use;
texture_baker's setup.py probes the GPU only when USE_CUDA is unset):
- upstream wraps inference in bf16 autocast; gfx803 has no bf16, so the GPU path casts the nn.Linear / nn.Conv
  weights of the stages it runs to fp16 on the CPU (then copies them) and runs them under fp16 autocast, which keeps
  norms and softmax in fp32 as bf16 autocast did. The triplane decoder and isosurface stay fp32, as upstream.
- every attention call is F.scaled_dot_product_attention looked up at call time: gfx803_ops.install_sdpa(half=True).
- torch.cuda.empty_cache disabled (ROCm fork hipFree spin). The AlphaCLIP material estimator (431 M params) and the
  RENI illumination estimator only feed roughness/metallic/lighting, which a vertex-coloured mesh does not carry:
  they stay on the CPU, unused.
- the triplane query + decoder over the 160-grid vertices runs in chunks (upstream does it in one call, ~3 GB).
"""
import json
import os
import sys
import time

import numpy as np
import torch

torch.cuda.empty_cache = lambda: None
import trimesh  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import load_model  # noqa: E402

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(here, 'third_party/stable-point-aware-3d'), here]
WEIGHTS = os.path.join(here, 'weights/stable-point-aware-3d')
DEVICE = os.environ.get('DEVICE', 'cuda')
if DEVICE == 'cpu':
    os.environ['SPAR3D_USE_CPU'] = '1'  # spar3d.utils.get_device() decides its autocast decorators from this
import gfx803_ops  # noqa: E402
from spar3d.models.utils import scale_tensor  # noqa: E402
from spar3d.system import SPAR3D  # noqa: E402
from spar3d.utils import (create_intrinsic_from_fov_rad, default_cond_c2w, foreground_crop,  # noqa: E402
                          normalize_pc_bbox)

FOREGROUND_RATIO = 1.3
SEED = 42
DECODE_CHUNK = 2**19
GPU_STAGES = ('pdiff_image_tokenizer', 'pdiff_camera_embedder', 'pdiff_backbone', 'image_tokenizer',
              'point_embedder', 'tokenizer', 'camera_embedder', 'backbone', 'post_processor')


def load():
    cfg = OmegaConf.load(os.path.join(WEIGHTS, 'config.yaml'))
    OmegaConf.resolve(cfg)
    cfg.low_vram_mode = False
    for key in ('image_tokenizer', 'pdiff_image_tokenizer'):
        cfg[key].pretrained_model_name_or_path = os.path.join(WEIGHTS, 'dinov2-large')  # config.json only
    model = SPAR3D(cfg)
    missing, unexpected = load_model(model, os.path.join(WEIGHTS, 'model.safetensors'), strict=False)
    print('checkpoint: missing', sorted(missing), 'unexpected', sorted(unexpected))
    model.eval()
    if DEVICE == 'cuda':
        for stage in GPU_STAGES:
            module = getattr(model, stage)
            for layer in module.modules():
                if isinstance(layer, (torch.nn.Linear, torch.nn.Conv2d)):
                    layer.half()
            module.to('cuda')
        model.decoder.to('cuda')
        model.dummy_param.data = model.dummy_param.data.to('cuda')  # SPAR3D.device is its first parameter
        model.bbox = model.bbox.to('cuda')
    return model


def read_points(path):
    cloud = trimesh.load(path)
    raw = cloud.metadata.get('_ply_raw', {}).get('vertex', {}).get('data')
    if raw is not None and 'f_red' in raw.dtype.names:
        rgb = np.stack([raw['f_red'], raw['f_green'], raw['f_blue']], -1).reshape(-1, 3)
    else:
        rgb = np.asarray(cloud.colors)[:, :3] / 255.0
    return torch.from_numpy(np.concatenate([np.asarray(cloud.vertices), rgb], -1).astype(np.float32))[None]


def write_points(path, points):
    # Float colours next to the uchar ones, so SPAR3D_POINTS reads back exactly what the reconstruction saw.
    xyz, rgb = points[:, :3], points[:, 3:6]
    record = np.empty(len(points), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('red', 'u1'), ('green', 'u1'),
                                          ('blue', 'u1'), ('f_red', '<f4'), ('f_green', '<f4'), ('f_blue', '<f4')])
    for axis, value in zip(('x', 'y', 'z', 'f_red', 'f_green', 'f_blue'), (*xyz.T, *rgb.T)):
        record[axis] = value
    for axis, value in zip(('red', 'green', 'blue'), (rgb.clip(0, 1) * 255).astype(np.uint8).T):
        record[axis] = value
    properties = ''.join('property %s %s\n' % ('uchar' if record.dtype[n] == np.uint8 else 'float', n)
                         for n in record.dtype.names)
    header = 'ply\nformat binary_little_endian 1.0\nelement vertex %d\n%send_header\n' % (len(points), properties)
    with open(path, 'wb') as f:
        f.write(header.encode())
        f.write(record.tobytes())


def conditioning(model, image):
    mask, rgb = model.prepare_image(image)
    size = model.cfg.cond_image_size
    intrinsic, intrinsic_normed = create_intrinsic_from_fov_rad(model.cfg.default_fovy_rad, size, size)
    # Unbatched [H, W, C] as in SPAR3D.run_image: ImageProcessor batches it the same way on every device.
    batch = {'rgb_cond': rgb, 'mask_cond': mask,
             'c2w_cond': default_cond_c2w(model.cfg.default_distance).to(model.device).view(1, 1, 4, 4),
             'intrinsic_cond': intrinsic.to(model.device).view(1, 1, 3, 3),
             'intrinsic_normed_cond': intrinsic_normed.to(model.device).view(1, 1, 3, 3)}
    batch['rgb_cond'] = model.image_processor(batch['rgb_cond'], size)
    batch['mask_cond'] = model.image_processor(batch['mask_cond'], size)
    return batch


def diffuse_points(model, batch):
    noise = torch.randn((1, 6, 512), generator=torch.Generator().manual_seed(SEED)).to(model.device)
    for step in model.sampler.sample_batch_progressive(1, model.forward_pdiff_cond(batch), noise=noise,
                                                       device=model.device):
        samples = step['xstart']
    return normalize_pc_bbox(samples.permute(0, 2, 1).float())


def decode_grid(model, scene_code):
    """SPAR3D.triplane_to_meshes for one triplane, with the per-vertex decoder in chunks (it is pointwise)."""
    helper = model.isosurface_helper
    grid = scale_tensor(helper.grid_vertices, helper.points_range, model.bbox.cpu())
    density, offset = [], []
    for start in range(0, len(grid), DECODE_CHUNK):
        chunk = grid[start:start + DECODE_CHUNK].to(scene_code.device)
        decoded = model.decoder(model.query_triplane(chunk, scene_code), include=['vertex_offset', 'density'])
        density.append(decoded['density'].float().cpu())
        offset.append(decoded['vertex_offset'].float().cpu())
    sdf = torch.cat(density, -2) - model.cfg.isosurface_threshold
    deform = torch.cat(offset, -2).squeeze(0)
    iso_device = os.environ.get('SPAR3D_ISO', 'cpu') if DEVICE == 'cuda' else 'cpu'
    mesh = helper.to(iso_device)(sdf.view(-1, 1).to(iso_device), deform.view(-1, 3).to(iso_device))
    return scale_tensor(mesh.v_pos, helper.points_range, model.bbox.to(iso_device)).cpu(), mesh.t_pos_idx.cpu()


def to_trimesh(model, scene_code, vertices, faces):
    albedo = model.decoder(model.query_triplane(vertices.to(scene_code.device), scene_code)[0],
                           exclude=['density', 'vertex_offset'])['features']
    colours = (albedo.float().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    mesh = trimesh.Trimesh(vertices.numpy(), faces.numpy(), vertex_colors=colours)
    rotation = trimesh.transformations.rotation_matrix(np.radians(-90), [1, 0, 0])
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(90), [0, 1, 0]) @ rotation)
    mesh.invert()
    return mesh


def synchronize():
    if DEVICE == 'cuda':
        torch.cuda.synchronize()


def main(out_dir, names):
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '6')))
    if DEVICE == 'cuda':
        gfx803_ops.install_sdpa(half=True)
    started = time.time()
    model = load()
    load_seconds = time.time() - started
    given_points = os.environ.get('SPAR3D_POINTS')
    for name in names:
        folder = os.path.join(out_dir, name)
        image = foreground_crop(Image.open(os.path.join(folder, 'input.png')).convert('RGBA'), FOREGROUND_RATIO)
        image.save(os.path.join(folder, 'spar3d_input.png'))
        if DEVICE == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        synchronize()
        started = time.time()
        autocast = torch.autocast('cuda', dtype=torch.float16, enabled=DEVICE == 'cuda')
        with torch.no_grad():
            with autocast:
                batch = conditioning(model, image)
                batch['pc_cond'] = (read_points(given_points).to(model.device) if given_points
                                    else diffuse_points(model, batch))
                synchronize()
                diffusion_seconds = time.time() - started
                scene_codes, _ = model.get_scene_codes(batch)
            synchronize()
            reconstruct_seconds = time.time() - started - diffusion_seconds
            scene_code = scene_codes[0].float()
            vertices, faces = decode_grid(model, scene_code)
            mesh = to_trimesh(model, scene_code, vertices, faces)
        synchronize()
        seconds = time.time() - started
        write_points(os.path.join(folder, 'spar3d_points.ply'), batch['pc_cond'][0].float().cpu().numpy())
        mesh.export(os.path.join(folder, 'spar3d.glb'))
        timing = {'seconds': seconds, 'diffusion_seconds': diffusion_seconds,
                  'reconstruct_seconds': reconstruct_seconds,
                  'mesh_seconds': seconds - diffusion_seconds - reconstruct_seconds, 'load_seconds': load_seconds,
                  'peak_vram_gb': torch.cuda.max_memory_allocated() / 2**30 if DEVICE == 'cuda' else None,
                  'finite': {'points': bool(torch.isfinite(batch['pc_cond']).all()),
                             'scene_codes': bool(torch.isfinite(scene_codes).all())},
                  'device': DEVICE, 'dtype': 'fp16 linear/conv + fp16 autocast' if DEVICE == 'cuda' else 'fp32',
                  'settings': {'seed': SEED, 'ddim_steps': model.cfg.inference_time_steps,
                               'guidance_scale': model.cfg.guidance_scale, 'foreground_ratio': FOREGROUND_RATIO,
                               'cond_image_size': model.cfg.cond_image_size,
                               'isosurface_resolution': model.cfg.isosurface_resolution,
                               'isosurface_threshold': model.cfg.isosurface_threshold, 'remesh': 'none',
                               'points_from': given_points or 'diffusion',
                               'iso_device': os.environ.get('SPAR3D_ISO', 'cpu') if DEVICE == 'cuda' else 'cpu'},
                  'torch': torch.__version__, 'hip': torch.version.hip}
        with open(os.path.join(folder, 'spar3d_timing.json'), 'w') as f:
            json.dump(timing, f, indent=2)
        print(name, timing, len(mesh.faces), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
