"""Idol on gfx803: segment photos with Idol's BiRefNet, then generate Gaussian splats.

  python scripts/run_idol.py segment <out_dir> <photo>...    -> <out_dir>/<name>/input.png (RGBA)
  python scripts/run_idol.py splat <dinov3_dir> <out_dir> <name>...  -> splat.ply, idol_input.png, camera.json,
                                                                      idol_timing.json
"""
import json
import math
import os
import sys
import time

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors.torch import load_file

import gfx803_ops
from idol import IdolPipeline
from idol.models import BiRefNet
from idol.pipeline import WEIGHT_FILES


def weights_dir():
    return snapshot_download('speridlabs/idol', allow_patterns=WEIGHT_FILES)


def segment(out_dir, photos):
    model = BiRefNet()
    model.load_state_dict(load_file(os.path.join(weights_dir(), 'birefnet.safetensors')), strict=True)
    model = model.eval().requires_grad_(False).cuda().half()
    for photo in photos:
        name = os.path.splitext(os.path.basename(photo))[0]
        os.makedirs(os.path.join(out_dir, name), exist_ok=True)
        with torch.no_grad():
            rgba = model.remove_background(Image.open(photo).convert('RGB'))
        rgba.save(os.path.join(out_dir, name, 'input.png'))
        print(name, rgba.size)


def splat(dinov3_repo, out_dir, names, steps):
    gfx803_ops.install_sdpa(half=os.environ.get('GFX803_SDPA', 'fp16') == 'fp16')
    flux2_vae_repo = os.environ.get('FLUX2_VAE_REPO', 'black-forest-labs/FLUX.2-dev')
    flux2_vae_subfolder = os.environ.get('FLUX2_VAE_SUBFOLDER', 'vae') or None
    started = time.time()
    pipeline = IdolPipeline(weights_dir(), device='cuda', encoder_offload=True, dinov3_dtype='fp32',
                            encoder_dtype='fp32', dinov3_repo=dinov3_repo, flux2_vae_repo=flux2_vae_repo,
                            flux2_vae_subfolder=flux2_vae_subfolder)
    load_seconds = time.time() - started
    for name in names:
        folder = os.path.join(out_dir, name)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.time()
        output = pipeline(os.path.join(folder, 'input.png'), mode='real', seed=42, steps=steps, verbose=True)
        torch.cuda.synchronize()
        seconds = time.time() - started
        if not all(map(math.isfinite, output.camera.values())) or not torch.isfinite(output.gaussian.xyz).all():
            sys.exit(f'{name}: non-finite output (camera {output.camera})')
        output.gaussian.save_ply(os.path.join(folder, 'splat.ply'))
        output.preprocessed_image.save(os.path.join(folder, 'idol_input.png'))
        with open(os.path.join(folder, 'camera.json'), 'w') as f:
            json.dump(output.camera, f, indent=2, default=float)
        timing = {'seconds': seconds, 'steps': steps, 'load_seconds': load_seconds,
                  'peak_vram_gb': torch.cuda.max_memory_allocated() / 2**30}
        with open(os.path.join(folder, 'idol_timing.json'), 'w') as f:
            json.dump(timing, f, indent=2)
        print(name, timing, output.camera)


if __name__ == '__main__':
    command, *args = sys.argv[1:]
    if command == 'segment':
        segment(args[0], args[1:])
    else:
        splat(args[0], args[1], args[2:], steps=int(os.environ.get('IDOL_STEPS', '50')))
