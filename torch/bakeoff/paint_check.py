"""Hunyuan3D-2.1 paint's gfx803 stages against the CPU, on each object's own inputs (lane rx570-all-models):

  scripts/rocm-chroot 10 .venv7/bin/python bakeoff/paint_check.py <out_dir> <name>...   -> <out_dir>/paint_check.json

- custom_rasterizer, the HIP build (scripts/build-paint-ext10.sh) against the CPU kernel of the same extension:
  <name>/hunyuan_shape.glb decimated to paint's 40,000 faces, rasterized at 1024 px from 4 orthographic views. Face ids
  must agree; barycentrics are compared where they do.
- DINOv2-giant (paint's reference-image encoder) through paint's Dino_v2 wrapper: fp16 on the GPU, as the pipeline
  runs it, against fp32 on the CPU, on the 512 px reference image paint builds from input.png. Cosine of the features.
- RealESRGAN x4plus (paint's super-resolution) through realesrgan.RealESRGANer: fp16 on the GPU, as paint runs it,
  against fp32 on the CPU, on a 128 px crop of that image (the rootfs CPU path is slow). PSNR of the 512 px outputs.
Every GPU call runs twice in the process, since the documented gfx803 GEMM fault appears only after the first call.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

torch.cuda.empty_cache = lambda: None
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
hy = os.path.join(here, 'third_party/Hunyuan3D-2.1')
sys.path[:0] = [os.path.join(hy, 'hy3dpaint'), os.path.join(here, 'scripts'), here]
import run_hunyuan  # noqa: E402  (bpy placeholder, decimation and SDPA install as paint uses them)
from PIL import Image  # noqa: E402


def second_call(call):
    call()
    return call()


def reference_image(folder):
    """input.png as textureGenPipeline turns it into the style image: 512 px, RGBA pasted on white."""
    image = Image.open(os.path.join(folder, 'input.png')).resize((512, 512))
    white = Image.new('RGB', image.size, (255, 255, 255))
    white.paste(image, mask=image.getchannel('A'))
    return white


def check_rasterizer(folder):
    import custom_rasterizer as cr
    import trimesh
    remeshed = os.path.join(folder, 'paint_check_remesh.obj')
    run_hunyuan.mesh_simplify_trimesh(os.path.join(folder, 'hunyuan_shape.glb'), remeshed)
    mesh = trimesh.load(remeshed, force='mesh')
    vertices = torch.from_numpy(mesh.vertices - mesh.bounds.mean(0)).float()
    vertices *= 1.8 / float(np.ptp(mesh.vertices, axis=0).max())
    faces = torch.from_numpy(mesh.faces).int()
    views = []
    for azimuth in (0, 90, 180, 270):
        angle = math.radians(azimuth)
        rotation = torch.tensor([[math.cos(angle), 0, math.sin(angle)], [0, 1, 0], [-math.sin(angle), 0, math.cos(angle)]])
        clip = torch.cat([vertices @ rotation.T, torch.ones(len(vertices), 1)], 1)[None]
        cpu_ids, cpu_bary = cr.rasterize(clip, faces, (1024, 1024))
        gpu_ids, gpu_bary = second_call(lambda: cr.rasterize(clip.cuda(), faces.cuda(), (1024, 1024)))
        gpu_ids, gpu_bary = gpu_ids.cpu(), gpu_bary.cpu()
        same = (gpu_ids == cpu_ids) & (cpu_ids > 0)
        covered = int((cpu_ids > 0).sum())
        views.append({'azimuth': azimuth, 'covered_px': covered, 'gpu_covered_px': int((gpu_ids > 0).sum()),
                      'id_agreement': float(((gpu_ids == cpu_ids) | ((gpu_ids == 0) & (cpu_ids == 0))).float().mean()),
                      'same_face_px': int(same.sum()),
                      'bary_max_abs_diff': float((gpu_bary - cpu_bary).abs()[same].max()) if same.any() else None})
    return {'faces': len(mesh.faces), 'views': views,
            'min_id_agreement': min(v['id_agreement'] for v in views),
            'max_bary_diff': max(v['bary_max_abs_diff'] or 0.0 for v in views)}


def check_dino(image):
    from hunyuanpaintpbr.unet.modules import Dino_v2
    path = os.path.join(here, 'weights/dinov2-giant')
    cpu = Dino_v2(path).eval()
    started = time.time()
    with torch.no_grad():
        reference = cpu(image).float()
    cpu_seconds = time.time() - started
    del cpu
    gpu = Dino_v2(path).to(torch.float16).to('cuda').eval()
    with torch.no_grad():
        features = second_call(lambda: gpu(image)).float().cpu()
    cosine = torch.nn.functional.cosine_similarity(features.flatten(1), reference.flatten(1)).item()
    per_token = torch.nn.functional.cosine_similarity(features[0], reference[0], dim=-1)
    return {'shape': list(features.shape), 'finite': bool(torch.isfinite(features).all()), 'cosine': cosine,
            'min_token_cosine': float(per_token.min()), 'rel_l2': float((features - reference).norm() / reference.norm()),
            'cpu_seconds': cpu_seconds}


def check_esrgan(image):
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer
    weights = os.path.join(here, 'weights/RealESRGAN_x4plus.pth')
    crop = np.array(image.resize((128, 128)))

    def upsampler(device, half):
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
        return RealESRGANer(scale=4, model_path=weights, model=model, tile=0, tile_pad=10, pre_pad=0, half=half,
                            device=torch.device(device))
    reference, _ = upsampler('cpu', False).enhance(crop)
    gpu = upsampler('cuda', True)
    output, _ = second_call(lambda: gpu.enhance(crop))
    mse = float(((output.astype(np.float64) - reference.astype(np.float64)) ** 2).mean())
    return {'shape': list(output.shape), 'psnr_db': 10 * math.log10(255 ** 2 / mse) if mse else float('inf'),
            'max_abs_diff': int(np.abs(output.astype(int) - reference.astype(int)).max())}


def main(out_dir, names):
    run_hunyuan.check_layer_norm()
    run_hunyuan.gfx803_ops.install_sdpa(half=True)
    from utils.torchvision_fix import apply_fix  # hy3dpaint's shim: basicsr imports a module torchvision 0.28 dropped
    apply_fix()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '8')))
    results = {}
    for name in names:
        folder = os.path.join(out_dir, name)
        image = reference_image(folder)
        results[name] = {'rasterizer': check_rasterizer(folder), 'dino_v2_giant': check_dino(image),
                         'realesrgan': check_esrgan(image)}
        print(name, json.dumps(results[name]), flush=True)
    results['torch'], results['hip'] = torch.__version__, torch.version.hip
    results['ld_preload'] = os.environ.get('LD_PRELOAD', '')
    with open(os.path.join(out_dir, 'paint_check.json'), 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
