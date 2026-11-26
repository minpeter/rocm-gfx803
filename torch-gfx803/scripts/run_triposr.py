"""TripoSR on gfx803 (marching cubes via PyMCubes on CPU, see third_party patch).

  python scripts/run_triposr.py <out_dir> <name>...   reads <out_dir>/<name>/input.png (RGBA) and writes
                                                      triposr.glb, triposr_input.png, triposr_timing.json
  env DEVICE=cpu|cuda (default cuda; cpu is the fp32 CPU reference)
"""
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

from tsr.system import TSR
from tsr.utils import resize_foreground, to_gradio_3d_orientation

FOREGROUND_RATIO = 0.85
MC_RESOLUTION = 256
DEVICE = os.environ.get('DEVICE', 'cuda')
ON_GPU = DEVICE == 'cuda'


def main(out_dir, names):
    started = time.time()
    model = TSR.from_pretrained('stabilityai/TripoSR', config_name='config.yaml', weight_name='model.ckpt')
    model.renderer.set_chunk_size(8192)
    model.to(DEVICE)
    load_seconds = time.time() - started
    for name in names:
        folder = os.path.join(out_dir, name)
        image = resize_foreground(Image.open(os.path.join(folder, 'input.png')), FOREGROUND_RATIO)
        pixels = np.array(image).astype(np.float32) / 255.0
        pixels = pixels[:, :, :3] * pixels[:, :, 3:4] + (1 - pixels[:, :, 3:4]) * 0.5
        image = Image.fromarray((pixels * 255.0).astype(np.uint8))
        image.save(os.path.join(folder, 'triposr_input.png'))
        if ON_GPU:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.time()
        with torch.no_grad():
            scene_codes = model([image], device=DEVICE)
        if ON_GPU:
            torch.cuda.synchronize()
        model_seconds = time.time() - started
        started = time.time()
        mesh = model.extract_mesh(scene_codes, True, resolution=MC_RESOLUTION)[0]
        mesh_seconds = time.time() - started
        to_gradio_3d_orientation(mesh).export(os.path.join(folder, 'triposr.glb'))
        timing = {'seconds': model_seconds + mesh_seconds, 'model_seconds': model_seconds,
                  'mesh_seconds': mesh_seconds, 'load_seconds': load_seconds,
                  'peak_vram_gb': torch.cuda.max_memory_allocated() / 2**30 if ON_GPU else None, 'device': DEVICE,
                  'torch': torch.__version__, 'hip': torch.version.hip,
                  'ld_preload': os.environ.get('LD_PRELOAD', '')}
        with open(os.path.join(folder, 'triposr_timing.json'), 'w') as f:
            json.dump(timing, f, indent=2)
        print(name, timing, len(mesh.faces))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
