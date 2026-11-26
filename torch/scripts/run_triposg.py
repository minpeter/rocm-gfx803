"""TripoSG (VAST-AI, 1.5B rectified-flow DiT + SDF VAE) on gfx803 under the ROCm 10.1 rootfs (torch 2.14).

  cd ~/torch-gfx803 && scripts/rocm-chroot 10 .venv10/bin/python scripts/run_triposg.py work/out10 microwave toilet fridge
  DEVICE=cpu python scripts/run_triposg.py <out_dir> <name>...    fp32 CPU reference (hierarchical decoder)

Reads <out_dir>/<name>/input.png (RGBA), writes triposg.glb, triposg_input.png, triposg_timing.json.
Env: DEVICE=cuda|cpu (default cuda), TRIPOSG_STEPS (default 50), TRIPOSG_DECODERS (default on the GPU
"flash:9,hierarchical:9,flash:8", on the CPU "hierarchical:9"), OMP_NUM_THREADS (CPU threads, default 6).

Port (patches/TripoSG.patch): the only CUDA extension is diso (DiffDMC, the "flash" decoder's marching cubes), built
for HIP into .venv10 by scripts/build-hip-ext10.sh; it has no CPU kernels, so the CPU uses the pipeline's
hierarchical decoder (scikit-image marching cubes). fp16 weights on the GPU (no bf16 on gfx803), fp32 on the CPU;
attention through gfx803_ops.chunked_sdpa (TripoSG's processors and transformers' DINOv2 look
F.scaled_dot_product_attention up at call time); torch.cuda.empty_cache disabled (ROCm fork hipFree spin); weights
cast to fp16 on the CPU before the device copy. The initial noise comes from a CPU generator (seed 42), so the CPU
reference and the GPU run start from the same latents.

Decode memory: the pipeline returns latents (output_type="latent"), the DiT and DINOv2 go back to the CPU, then the
decoders in TRIPOSG_DECODERS are tried in order; a torch.OutOfMemoryError (or an empty mesh) moves on to the next one.
DiffDMC allocates its buffers with hipMalloc, outside torch's caching allocator, and only prints a failed hipMalloc
and carries on, so one shared DiffDMC is prewarmed on a 505^3 grid right after loading, before torch's cache holds
the VRAM. The decoder that produced the mesh and every failed attempt are recorded in triposg_timing.json.
"""
import gc
import json
import os
import sys
import time

import numpy as np
import torch

DEVICE = os.environ.get('DEVICE', 'cuda')
ON_GPU = DEVICE == 'cuda'
DTYPE = torch.float16 if ON_GPU else torch.float32
if ON_GPU:
    torch.cuda.empty_cache = lambda: None
else:
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '6')))
import trimesh  # noqa: E402

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(here, 'third_party/TripoSG'), os.path.join(here, 'third_party/TripoSG/scripts'), here]
import gfx803_ops  # noqa: E402
from image_process import prepare_image  # noqa: E402
from triposg.inference_utils import flash_extract_geometry, hierarchical_extract_geometry  # noqa: E402
from triposg.models.attention_processor import TripoSGAttnProcessor2_0  # noqa: E402
from triposg.pipelines.pipeline_triposg import TripoSGPipeline  # noqa: E402
# Newer diffusers only loads repository-named components whose modules are already imported.
import triposg.models.autoencoders.autoencoder_kl_triposg  # noqa: E402,F401
import triposg.models.transformers.triposg_transformer  # noqa: E402,F401
import triposg.schedulers.scheduling_rectified_flow  # noqa: E402,F401

STEPS = int(os.environ.get('TRIPOSG_STEPS', '50'))
SEED = 42
GUIDANCE = 7.0
BOUNDS = (-1.005, -1.005, -1.005, 1.005, 1.005, 1.005)
DEFAULT_DECODERS = 'flash:9,hierarchical:9,flash:8' if ON_GPU else 'hierarchical:9'


def parse_decoders():
    attempts = []
    for item in os.environ.get('TRIPOSG_DECODERS', DEFAULT_DECODERS).split(','):
        kind, depth = item.split(':')
        if kind not in ('flash', 'hierarchical'):
            raise ValueError(f'unknown decoder {kind!r} in TRIPOSG_DECODERS')
        attempts.append((kind, int(depth)))
    return attempts


def prewarmed_dmc():
    """One DiffDMC whose hipMalloc buffers are sized for the depth-9 grid (505^3 cells: ~0.63 GB of cell flags) and
    ~3.3M surface cells (12 concentric shells), reserved while VRAM is still free. Its buffers only grow, so smaller
    grids (depth 8) reuse them; a larger surface reallocates them (hipFree + hipMalloc inside diso)."""
    from diso import DiffDMC
    dmc = DiffDMC(dtype=torch.float32).to('cuda')
    axis = torch.arange(505, device='cuda', dtype=torch.float32) - 252
    radius = (axis.view(-1, 1, 1) ** 2 + axis.view(1, -1, 1) ** 2 + axis.view(1, 1, -1) ** 2).sqrt_()
    shells = radius.mul_(np.pi / 20).sin_()
    del radius
    vertices, faces = dmc(shells, deform=None, return_quads=False, normalize=False)
    print('DiffDMC prewarmed:', len(vertices), 'vertices', len(faces), 'faces', flush=True)
    del shells, vertices, faces
    return dmc


def decode(pipe, latents, kind, depth, dmc):
    if kind == 'flash':
        pipe.vae.set_flash_decoder()
        return flash_extract_geometry(latents, pipe.vae, bounds=BOUNDS, octree_depth=depth, dmc=dmc)[0]
    pipe.vae.decoder.blocks[-1].attn2.set_processor(TripoSGAttnProcessor2_0())
    return hierarchical_extract_geometry(lambda x: pipe.vae.decode(latents, sampled_points=x).sample, latents.device,
                                         bounds=BOUNDS, dense_octree_depth=depth - 1,
                                         hierarchical_octree_depth=depth)[0]


def decode_adaptive(pipe, latents, attempts, dmc):
    failures = []
    for kind, depth in attempts:
        if kind == 'flash' and dmc is None:
            failures.append({'decoder': f'{kind}:{depth}', 'error': 'diso unavailable'})
            continue
        error, vertices, faces = None, None, None
        try:
            vertices, faces = decode(pipe, latents, kind, depth, dmc)
        except torch.OutOfMemoryError as oom:
            error = f'OutOfMemoryError: {str(oom).splitlines()[0]}'
        if error is None and (vertices is None or len(faces) == 0):
            error = 'empty mesh'
        if error is None:
            return vertices, faces, f'{kind}:{depth}', failures
        print(f'decoder {kind}:{depth} failed: {error}', flush=True)
        failures.append({'decoder': f'{kind}:{depth}', 'error': error})
        gc.collect()
    raise RuntimeError(f'every decoder failed: {failures}')


def main(out_dir, names):
    attempts = parse_decoders()
    if ON_GPU:
        gfx803_ops.install_sdpa(half=True)
    started = time.time()
    # Cast on the CPU, then copy: a fused host->device fp32->fp16 copy faults the GPU (VM fault, TC read) for some
    # host buffers on gfx803 (reproduced with an 8-byte-aligned safetensors tensor, ROCm 7.14 and 10.1 alike).
    pipe = TripoSGPipeline.from_pretrained(os.path.join(here, 'weights/TripoSG')).to(DTYPE)
    dmc = None
    if ON_GPU and any(kind == 'flash' for kind, _ in attempts):
        # Before the 3.7 GB of fp16 weights go to the GPU: with them resident, the prewarm's quad triangulation ran out
        # of VRAM (368 MiB request, 5.9 GB allocated, 32 MiB free).
        try:
            dmc = prewarmed_dmc()
        except ImportError as error:
            print('diso unavailable, flash decoder skipped:', error, flush=True)
    pipe = pipe.to(DEVICE)
    load_seconds = time.time() - started
    for name in names:
        folder = os.path.join(out_dir, name)
        image = prepare_image(os.path.join(folder, 'input.png'), bg_color=np.array([1.0, 1.0, 1.0]), rmbg_net=None,
                              device=DEVICE)
        image.save(os.path.join(folder, 'triposg_input.png'))
        if ON_GPU:
            pipe.transformer.to(DEVICE)
            pipe.image_encoder_dinov2.to(DEVICE)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.time()
        with torch.no_grad():
            latents = pipe(image=image, generator=torch.Generator(device='cpu').manual_seed(SEED),
                           num_inference_steps=STEPS, guidance_scale=GUIDANCE, bounds=BOUNDS, output_type='latent')
            denoise_seconds = time.time() - started
            free_before_decode_gb = None
            if ON_GPU:
                # The decode needs the VRAM the DiT (2.7 GB fp16) and DINOv2 (0.6 GB) hold.
                pipe.transformer.to('cpu')
                pipe.image_encoder_dinov2.to('cpu')
                torch.cuda.synchronize()
                free_before_decode_gb = torch.cuda.mem_get_info()[0] / 2**30
            vertices, faces, decoder, failures = decode_adaptive(pipe, latents, attempts, dmc)
        if ON_GPU:
            torch.cuda.synchronize()
        seconds = time.time() - started
        mesh = trimesh.Trimesh(vertices.astype(np.float32), np.ascontiguousarray(faces))
        mesh.export(os.path.join(folder, 'triposg.glb'))
        timing = {
            'seconds': seconds, 'denoise_seconds': denoise_seconds, 'decode_seconds': seconds - denoise_seconds,
            'load_seconds': load_seconds,
            'peak_vram_gb': torch.cuda.max_memory_allocated() / 2**30 if ON_GPU else None,
            'peak_reserved_gb': torch.cuda.max_memory_reserved() / 2**30 if ON_GPU else None,
            'free_vram_gb_before_decode': free_before_decode_gb,
            'device': DEVICE, 'dtype': str(DTYPE).removeprefix('torch.'), 'steps': STEPS, 'seed': SEED,
            'settings': {'guidance_scale': GUIDANCE, 'bounds': BOUNDS, 'decoder': decoder,
                         'decoder_attempts': [f'{kind}:{depth}' for kind, depth in attempts],
                         'failed_decoders': failures, 'generator': 'cpu'},
            'faces': len(mesh.faces), 'vertices': len(mesh.vertices),
            'torch': torch.__version__, 'hip': torch.version.hip,
        }
        with open(os.path.join(folder, 'triposg_timing.json'), 'w') as f:
            json.dump(timing, f, indent=2)
        print(name, timing, flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
