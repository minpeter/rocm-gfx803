#!/usr/bin/env python3
"""TripoSG flash decode with a per-mesh latent cache: ONE opt-in A/B (lead-approved 2026-11-06), task-owned file.

Run only through work/out-rx570am/triposg_kvcache_ab.sh (queue lock, idle and health gates), in the q7 triposg job's
environment:  scripts/rocm-chroot 10 env .venv10/bin/python work/out-rx570am/triposg_kvcache_ab.py <out_dir> character

It imports scripts/run_triposg.py unchanged (main() is not called) and uses that module's own loading, DiffDMC prewarm,
image preparation, seed 42, 50 steps, guidance and bounds. One process, denoise once, then:
  1. fixed-query logits: 50,000 seeded points, real vae.decode vs the cache (chunks of 10,000 as the flash decoder
     uses), plus negative controls: different latents through the cache object (must pass through), a forced stale
     cache (must differ), an in-place change of the latents (must raise);
  2. baseline: the runner's decode(pipe, latents, 'flash', 9, dmc), i.e. upstream flash_extract_geometry;
  3. cached: the same upstream flash_extract_geometry given LatentCacheVAE, whose decode() reuses the decoder's own
     kv_cache for calls with the SAME latents tensor at batch 1. Every other call (the batch-2 coarse level, any other
     tensor) goes to the real vae.decode. num_chunks and all settings unchanged; one cache object per mesh.
Writes <out_dir>/<name>/{triposg_baseline.glb, triposg_cached.glb, kvcache_ab.json}."""
import hashlib
import importlib.util
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

# <repo>/work/out-rx570am/triposg_kvcache_ab.py -> <repo> (no HOME lookup inside the chroot); TRIPOSG_REPO overrides it
# for the CPU unit test on the workstation
REPO = os.environ.get('TRIPOSG_REPO') or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_runner():
    """scripts/run_triposg.py as a module: its module-level setup runs, its main() does not."""
    spec = importlib.util.spec_from_file_location('run_triposg', os.path.join(REPO, 'scripts/run_triposg.py'))
    if spec is None or spec.loader is None:
        raise ImportError('cannot load scripts/run_triposg.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    return runner


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


class LatentCacheVAE:
    """vae.decode for ONE latents tensor (one mesh). The first batch-1 call runs the decoder's own code with no cache
    (post_quant, the 16 self-attention blocks, then the query cross-attention) and keeps the kv_cache it returns; later
    calls pass that cache, so only the query embedder and the cross-attention block run, as in _decode's own inner loop."""

    def __init__(self, vae, latents):
        if getattr(vae, '_hf_hook', None) is not None:
            raise RuntimeError('vae has an accelerate offload hook; the cache path does not run it')
        if vae.training:
            raise RuntimeError('vae is in training mode')
        self._vae, self._latents, self._version = vae, latents, latents._version
        self._zq = self._kv = None
        self.cached_calls = self.passthrough_calls = 0
        self.first_call_seconds = None

    def __getattr__(self, name):  # decoder, embedder, post_quant, ... from the real VAE
        return getattr(self._vae, name)

    def decode(self, z, sampled_points, return_dict=True, **kwargs):
        if z is not self._latents or z.shape[0] != 1 or kwargs or not return_dict:
            self.passthrough_calls += 1
            return self._vae.decode(z, sampled_points, return_dict=return_dict, **kwargs)
        if z._version != self._version:
            raise RuntimeError('latents changed in place: cache invalid')
        vae = self._vae
        started = sync() if self._zq is None else None
        if self._zq is None:
            self._zq = vae.post_quant(z)
        zq = self._zq
        out = []
        for i in range(0, sampled_points.shape[1], 50000):  # _decode's num_chunks default
            queries = vae.embedder(sampled_points[:, i:i + 50000, :].to(zq.device, dtype=zq.dtype))
            logits, kv = vae.decoder(zq, queries, self._kv)
            if self._kv is None:
                self._kv = kv
            out.append(logits)
        if started is not None:
            self.first_call_seconds = sync() - started
        self.cached_calls += 1
        return SimpleNamespace(sample=torch.cat(out, dim=1))


def chunked(decode, z, points):
    return torch.cat([decode(z, points[:, i:i + 10000]).sample for i in range(0, points.shape[1], 10000)], dim=1)


def diff(a, b):
    return {'identical': bool(torch.equal(a, b)), 'max_abs': float((a.float() - b.float()).abs().max()),
            'n_differing': int((a != b).sum())}


def logits_test(pipe, latents):
    pipe.vae.set_flash_decoder()
    pipe.vae.decoder.set_topk(False)
    points = (torch.rand(1, 50000, 3, generator=torch.Generator(device='cpu').manual_seed(0)) * 2.01 - 1.005)
    points = points.to(latents.device, dtype=latents.dtype)
    t0 = sync()
    ref = chunked(pipe.vae.decode, latents, points)
    t1 = sync()
    cache = LatentCacheVAE(pipe.vae, latents)
    got = chunked(cache.decode, latents, points)
    t2 = sync()
    other = latents + 0.05 * torch.randn(latents.shape, generator=torch.Generator(device='cpu').manual_seed(1)).to(latents)
    ref_other = chunked(pipe.vae.decode, other, points)
    via_cache_other = chunked(cache.decode, other, points)
    zq, kv = cache._zq, cache._kv
    if zq is None or kv is None:
        raise RuntimeError('cache was not filled by the cached pass')
    stale = chunked(lambda z, p: SimpleNamespace(sample=pipe.vae.decoder(
        zq, pipe.vae.embedder(p.to(zq.device, dtype=zq.dtype)), kv)[0]), other, points)
    clone = latents.clone()
    guarded = LatentCacheVAE(pipe.vae, clone)
    chunked(guarded.decode, clone, points[:, :10000])
    clone.add_(0)
    try:
        chunked(guarded.decode, clone, points[:, :10000])
        raised = False
    except RuntimeError:
        raised = True
    passthrough, stale_vs_true = diff(ref_other, via_cache_other), diff(stale, ref_other)
    other_differs = not torch.equal(ref_other, got)
    return {'points': 50000, 'chunk': 10000, 'seed_points': 0,
            'cached_vs_uncached': diff(ref, got), 'uncached_seconds': t1 - t0, 'cached_seconds': t2 - t1,
            'cache_calls': {'cached': cache.cached_calls, 'passthrough': cache.passthrough_calls},
            'neg_other_latents_passthrough_equals_uncached': passthrough,
            'neg_other_latents_differs_from_cached': other_differs,
            'neg_forced_stale_cache_vs_true': stale_vs_true, 'neg_inplace_change_raised': raised,
            'controls_valid': passthrough['identical'] and other_differs and not stale_vs_true['identical'] and raised}


def export(vertices, faces, path):
    import trimesh
    mesh = trimesh.Trimesh(vertices.astype(np.float32), np.ascontiguousarray(faces))
    mesh.export(path)
    return {'path': path, 'sha256': sha256(path), 'faces': len(mesh.faces), 'vertices': len(mesh.vertices)}


def variant(label, run):
    torch.cuda.reset_peak_memory_stats()
    free_before = torch.cuda.mem_get_info()[0] / 2**30
    started = sync()
    vertices, faces = run()
    seconds = sync() - started
    return vertices, faces, {'variant': label, 'decode_seconds': seconds, 'free_vram_gb_before': free_before,
                             'peak_allocated_gb': torch.cuda.max_memory_allocated() / 2**30,
                             'peak_reserved_gb': torch.cuda.max_memory_reserved() / 2**30}


def main(out_dir, name):
    R = load_runner()
    folder = os.path.join(out_dir, name)
    files = ['scripts/run_triposg.py', 'third_party/TripoSG/triposg/inference_utils.py',
             'third_party/TripoSG/triposg/models/autoencoders/autoencoder_kl_triposg.py',
             'third_party/TripoSG/triposg/models/attention_processor.py', 'gfx803_ops.py']
    provenance = {'wrapper': {'path': os.path.abspath(__file__), 'sha256': sha256(__file__)},
                  'sources': {f: sha256(os.path.join(REPO, f)) for f in files if os.path.exists(os.path.join(REPO, f))},
                  'input_png_sha256': sha256(os.path.join(folder, 'input.png')),
                  'env': {k: os.environ.get(k) for k in ('LD_PRELOAD', 'DEVICE', 'TRIPOSG_STEPS', 'HIP_VISIBLE_DEVICES')},
                  'shim_mapped': any('sgemm_shim' in line for line in open('/proc/self/maps')),
                  'torch': torch.__version__, 'hip': torch.version.hip}
    vae_dir = os.path.join(REPO, 'weights/TripoSG/vae')
    provenance['vae_files'] = {f: {'bytes': os.path.getsize(os.path.join(vae_dir, f)),
                                   'sha256': sha256(os.path.join(vae_dir, f))} for f in sorted(os.listdir(vae_dir))}
    R.gfx803_ops.install_sdpa(half=True)
    t_load = time.time()
    pipe = R.TripoSGPipeline.from_pretrained(os.path.join(REPO, 'weights/TripoSG')).to(R.DTYPE)
    dmc = R.prewarmed_dmc()
    pipe = pipe.to(R.DEVICE)
    load_seconds = time.time() - t_load
    image = R.prepare_image(os.path.join(folder, 'input.png'), bg_color=np.array([1.0, 1.0, 1.0]), rmbg_net=None,
                            device=R.DEVICE)
    pipe.transformer.to(R.DEVICE)
    pipe.image_encoder_dinov2.to(R.DEVICE)
    record = {'provenance': provenance, 'settings': {'seed': R.SEED, 'steps': R.STEPS, 'guidance': R.GUIDANCE,
                                                     'bounds': R.BOUNDS, 'decoder': 'flash:9', 'num_chunks': 10000},
              'vae_training': pipe.vae.training, 'load_seconds': load_seconds}
    with torch.no_grad():
        torch.cuda.reset_peak_memory_stats()
        started = sync()
        latents = pipe(image=image, generator=torch.Generator(device='cpu').manual_seed(R.SEED),
                       num_inference_steps=R.STEPS, guidance_scale=R.GUIDANCE, bounds=R.BOUNDS, output_type='latent')
        record['denoise_seconds'] = sync() - started
        record['denoise_peak_allocated_gb'] = torch.cuda.max_memory_allocated() / 2**30
        pipe.transformer.to('cpu')
        pipe.image_encoder_dinov2.to('cpu')
        record['latents'] = {'shape': list(latents.shape), 'dtype': str(latents.dtype), 'device': str(latents.device)}
        record['logits_test'] = logits_test(pipe, latents)
        vb, fb, base = variant('baseline (upstream flash_extract_geometry)',
                               lambda: R.decode(pipe, latents, 'flash', 9, dmc))
        base['mesh'] = export(vb, fb, os.path.join(folder, 'triposg_baseline.glb'))
        pipe.vae.set_flash_decoder()
        cache = LatentCacheVAE(pipe.vae, latents)
        vc, fc, cached = variant('cached (per-mesh latent cache)',
                                 lambda: R.flash_extract_geometry(latents, cache, bounds=R.BOUNDS, octree_depth=9,
                                                                  dmc=dmc)[0])
        cached.update(cached_calls=cache.cached_calls, passthrough_calls=cache.passthrough_calls,
                      first_call_seconds=cache.first_call_seconds)
        cached['mesh'] = export(vc, fc, os.path.join(folder, 'triposg_cached.glb'))
    record['variants'] = [base, cached]
    record['arrays_equal'] = {'vertices': bool(np.array_equal(vb, vc)), 'faces': bool(np.array_equal(fb, fc))}
    record['order_note'] = ('one process, one denoise; the logits test warmed both paths, then baseline ran before '
                            'cached; DiffDMC buffers (hipMalloc) are outside the torch peaks; reserved memory cannot '
                            'shrink between variants (empty_cache is a no-op in run_triposg.py); single sample, no '
                            'repeat, so no variance estimate')
    with open(os.path.join(folder, 'kvcache_ab.json'), 'w') as f:
        json.dump(record, f, indent=1)
    print(json.dumps({'logits': record['logits_test']['cached_vs_uncached'],
                      'controls_valid': record['logits_test']['controls_valid'],
                      'arrays_equal': record['arrays_equal'],
                      'decode_seconds': [base['decode_seconds'], cached['decode_seconds']],
                      'sha256': [base['mesh']['sha256'], cached['mesh']['sha256']]}), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
