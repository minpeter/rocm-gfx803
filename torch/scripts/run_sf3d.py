"""Stable Fast 3D (Stability AI, SF3D: DINOv2-L encoder + triplane transformer + marching tetrahedra) on gfx803 under
the ROCm 10.1 rootfs.

  python scripts/run_sf3d.py <out_dir> <name>...   reads <out_dir>/<name>/input.png (RGBA), writes sf3d.glb,
                                                   sf3d_input.png, sf3d_timing.json
  DEVICE=cpu|cuda (default cuda). cpu is fp32 everywhere (the CPU reference).

Upstream preprocessing for an RGBA input: no rembg (remove_background skips images that already have alpha),
resize_foreground(0.85), then the model's own 512 px resize over a 0.5 grey background. Upstream defaults otherwise:
remesh none, texture 1024 px, no illumination estimate.

Port (patches/stable-fast-3d.patch):
  - Upstream autocasts to bf16 on CUDA; gfx803 has no bf16, so the GPU run autocasts to fp16 (fp32 weights, fp16
    matmuls/convs; LayerNorm and softmax stay fp32). All attention (DINOv2, the triplane backbone, open_clip's
    nn.MultiheadAttention) goes through F.scaled_dot_product_attention looked up at call time, so
    gfx803_ops.install_sdpa(half=True) covers it (fp16 chunked; a block whose fp16 scores overflow is redone in fp32).
  - The mesh stage (decoder MLP, marching tetrahedra with torch.unique, UV unwrap, texture bake) runs on the CPU:
    the decoder, the tetrahedra helper and the bbox stay on the CPU and the patched generate_mesh moves the triplanes
    there. So texture_baker / uv_unwrapper are CPU-only builds, and no unique/sort/fp32 GEMM of the mesh stage runs
    on gfx803. The tangent-space torch.bmm of the bake is 3x3, on the CPU.
  - DINOv2 and CLIP are built from their configs (no Hugging Face download): their weights are in model.safetensors.
  - torch.cuda.empty_cache disabled (ROCm fork hipFree spin). Weights stay fp32 (no host-side cast needed).
Forward hooks record whether the encoder, backbone and post-processor outputs are finite (fp16 overflow check).
"""
import json
import os
import sys
import time

import torch

torch.cuda.empty_cache = lambda: None
DEVICE = os.environ.get('DEVICE', 'cuda')
if DEVICE == 'cpu':
    os.environ['SF3D_USE_CPU'] = '1'  # sf3d.utils.get_device(), also read at import by sf3d.models.network

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(here, 'third_party/stable-fast-3d'), here]
import gfx803_ops  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import load_model  # noqa: E402
from sf3d.system import SF3D  # noqa: E402
from sf3d.utils import resize_foreground  # noqa: E402

WEIGHTS = os.path.join(here, 'weights/stable-fast-3d')
FOREGROUND_RATIO = 0.85
TEXTURE_RESOLUTION = 1024
REMESH = 'none'
SEED = 42


def load():
    cfg = OmegaConf.load(os.path.join(WEIGHTS, 'config.yaml'))
    OmegaConf.resolve(cfg)
    cfg.image_tokenizer.pretrained_model_name_or_path = os.path.join(WEIGHTS, 'dinov2-large')
    cfg.image_estimator.pretrain = ''
    model = SF3D(cfg)
    load_model(model, os.path.join(WEIGHTS, 'model.safetensors'))
    model.eval().requires_grad_(False)  # no autocast weight cache: fp16 copies are made per op, not kept
    if DEVICE == 'cuda':
        model.to('cuda')
        model.decoder.to('cpu')
        model.isosurface_helper.to('cpu')
        model.bbox = model.bbox.cpu()
    return model


def finite_hooks(model):
    finite = {}
    for name in ('image_tokenizer', 'backbone', 'post_processor'):
        def hook(module, inputs, output, name=name):
            finite[name] = bool(torch.isfinite(output).all())
        getattr(model, name).register_forward_hook(hook)
    return finite


def main(out_dir, names):
    torch.manual_seed(SEED)
    if DEVICE == 'cpu':
        torch.set_num_threads(6)
    else:
        gfx803_ops.install_sdpa(half=True)
    started = time.time()
    model = load()
    load_seconds = time.time() - started
    finite = finite_hooks(model)
    autocast = torch.autocast('cuda', dtype=torch.float16, enabled=DEVICE == 'cuda')
    for name in names:
        folder = os.path.join(out_dir, name)
        image = resize_foreground(Image.open(os.path.join(folder, 'input.png')).convert('RGBA'), FOREGROUND_RATIO)
        image.save(os.path.join(folder, 'sf3d_input.png'))
        if DEVICE == 'cuda':
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.time()
        with torch.no_grad(), autocast:
            mesh, _ = model.run_image(image, bake_resolution=TEXTURE_RESOLUTION, remesh=REMESH)
        if DEVICE == 'cuda':
            torch.cuda.synchronize()
        seconds = time.time() - started
        mesh.export(os.path.join(folder, 'sf3d.glb'), include_normals=True)
        timing = {'seconds': seconds, 'load_seconds': load_seconds,
                  'peak_vram_gb': torch.cuda.max_memory_allocated() / 2**30 if DEVICE == 'cuda' else None,
                  'device': DEVICE, 'dtype': 'fp16 autocast (fp32 weights), mesh stage fp32 CPU'
                  if DEVICE == 'cuda' else 'fp32',
                  'settings': {'seed': SEED, 'foreground_ratio': FOREGROUND_RATIO, 'remesh': REMESH,
                               'texture_resolution': TEXTURE_RESOLUTION, 'estimate_illumination': False},
                  'finite': dict(finite), 'torch': torch.__version__, 'hip': torch.version.hip}
        with open(os.path.join(folder, 'sf3d_timing.json'), 'w') as f:
            json.dump(timing, f, indent=2)
        print(name, timing, len(mesh.faces), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
