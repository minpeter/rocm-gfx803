"""Idol CPU-anchor driver (lane rx570-all-models; evidence/idol_cpu_anchor_proposal and the lead's decisions of 2026-11-11).

Generates Idol Gaussian splats for one input with every random draw of the pipeline call taken from the CPU generator, so
a GPU run and a CPU run at the same seed start from identical noise and decoder offsets:

  scripts/rocm-chroot 10 env LD_PRELOAD= PYTHONPATH=$PWD:$PWD/third_party/idol-sdk DEVICE=<cuda|cpu> IDOL_STEPS=4 \
      .venv/bin/python work/out-rx570am/idol_anchor_driver.py <dinov3_dir> <out_root> <name> <VARIANT[,VARIANT]>

VARIANT: G4 (cuda, sign +1), F4 (cuda, latent noise sign -1, a diagnostic) or C4 (cpu, sign +1). For each variant, in
order and with one pipeline load per process, it reads <out_root>/<VARIANT>/<name>/input.png and writes splat.ply,
idol_input.png, camera.json, draws.json and anchor_timing.json beside it. The pipeline is built with the arguments of
scripts/run_idol.py splat (the gfx803 SDPA install on cuda only) and called as run_idol calls it (mode 'real', seed 42).
Inside each call, torch.randn, torch.rand, torch.randn_like and torch.rand_like draw on the CPU default generator, which
the pipeline's own torch.manual_seed(seed) seeds, and the result moves to the requested device. Each draw's caller site
(file:line), function, shape and dtype is recorded in order; the latent noise draw (pipeline.py:143) is multiplied by the
variant's sign. torch.randint, torch.randperm, torch.normal, torch.multinomial and torch.bernoulli are recorded as
unrouted. Exit: 0 ok; 3 a non-finite output; 4 the draw record is unusable (an unrouted draw, or a pipeline noise site not
drawn exactly once); 64 usage (unknown variant, a device that differs from the variant's, cuda unavailable on cuda, or a
visible GPU on cpu).
"""
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.getcwd(), 'scripts'))
import idol.pipeline as idol_pipeline  # noqa: E402
import run_idol  # noqa: E402
from idol import IdolPipeline  # noqa: E402

VARIANTS = {'G4': ('cuda', 1.0), 'F4': ('cuda', -1.0), 'C4': ('cpu', 1.0)}
LATENT_SITE = 'pipeline.py:143'
NOISE_SITES = (LATENT_SITE, 'pipeline.py:144')
ROUTED = ('randn', 'rand', 'randn_like', 'rand_like')
UNROUTED = ('randint', 'randperm', 'normal', 'multinomial', 'bernoulli')


class Draws:
    """Routes the shape draws of one pipeline call to the CPU generator and records every draw in order."""

    def __init__(self, sign):
        self.sign = sign
        self.log = []
        self.saved = {}

    def _record(self, site, name, tensor):
        self.log.append({'site': site, 'fn': name, 'shape': list(tensor.shape), 'dtype': str(tensor.dtype)})

    def _shaped(self, name):
        real = self.saved[name]

        def draw(*size, **kw):
            caller = sys._getframe(1)
            site = f'{os.path.basename(caller.f_code.co_filename)}:{caller.f_lineno}'
            target = kw.pop('device', None)
            out = real(*size, **kw, device='cpu')
            if site == LATENT_SITE and name == 'randn':
                out = out * self.sign
            self._record(site, name, out)
            return out if target is None else out.to(target)
        return draw

    def _like(self, name):
        base = self.saved['randn' if name == 'randn_like' else 'rand']

        def draw(inp, **kw):
            caller = sys._getframe(1)
            site = f'{os.path.basename(caller.f_code.co_filename)}:{caller.f_lineno}'
            target = kw.pop('device', None) or inp.device
            dtype = kw.pop('dtype', None) or inp.dtype
            out = base(tuple(inp.shape), dtype=dtype, device='cpu')
            self._record(site, name, out)
            return out.to(target)
        return draw

    def _unrouted(self, name):
        real = self.saved[name]

        def draw(*a, **kw):
            caller = sys._getframe(1)
            self.log.append({'site': f'{os.path.basename(caller.f_code.co_filename)}:{caller.f_lineno}', 'fn': name,
                             'unrouted': True})
            return real(*a, **kw)
        return draw

    def __enter__(self):
        for name in ROUTED + UNROUTED:
            self.saved[name] = getattr(torch, name)
        for name in ('randn', 'rand'):
            setattr(torch, name, self._shaped(name))
        for name in ('randn_like', 'rand_like'):
            setattr(torch, name, self._like(name))
        for name in UNROUTED:
            setattr(torch, name, self._unrouted(name))
        return self

    def __exit__(self, *exc):
        for name, fn in self.saved.items():
            setattr(torch, name, fn)
        return False

    def problems(self):
        sites = [d['site'] for d in self.log]
        bad = [f'unrouted {d["fn"]} at {d["site"]}' for d in self.log if d.get('unrouted')]
        bad += [f'{s} drawn {sites.count(s)} times' for s in NOISE_SITES if sites.count(s) != 1]
        return bad


def vmhwm_kib():
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmHWM:'):
                return int(line.split()[1])
    return None


def main(argv):
    device, steps = os.environ.get('DEVICE', ''), os.environ.get('IDOL_STEPS', '')
    if len(argv) != 4 or not steps.isdigit() or int(steps) < 1:
        print('usage: DEVICE=<cuda|cpu> IDOL_STEPS=<n> idol_anchor_driver.py <dinov3_dir> <out_root> <name> <VARIANTS>')
        return 64
    dinov3_dir, out_root, name, variants = argv[0], argv[1], argv[2], argv[3].split(',')
    if any(v not in VARIANTS or VARIANTS[v][0] != device for v in variants) or len(set(variants)) != len(variants):
        print(f'variants {variants} do not all belong to device {device!r}')
        return 64
    if (device == 'cuda') != torch.cuda.is_available():
        print(f'device {device} but torch.cuda.is_available() is {torch.cuda.is_available()}')
        return 64
    sync = torch.cuda.synchronize if device == 'cuda' else (lambda: None)
    if device == 'cuda':
        run_idol.gfx803_ops.install_sdpa(half=os.environ.get('GFX803_SDPA', 'fp16') == 'fp16')
    started = time.time()
    pipeline = IdolPipeline(run_idol.weights_dir(), device=device, encoder_offload=True, dinov3_dtype='fp32',
                            encoder_dtype='fp32', dinov3_repo=dinov3_dir, flux2_vae_repo='kaiyuyue/FLUX.2-dev-vae',
                            flux2_vae_subfolder=None)
    load_seconds = time.time() - started
    spans = []
    real_sample = idol_pipeline.sample_flow

    def timed_sample(*a, **kw):
        t0 = time.time()
        out = real_sample(*a, **kw)
        sync()
        spans.append(time.time() - t0)
        return out
    idol_pipeline.sample_flow = timed_sample
    for variant in variants:
        folder = os.path.join(out_root, variant, name)
        spans.clear()
        if device == 'cuda':
            sync()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with Draws(VARIANTS[variant][1]) as draws:
            output = pipeline(os.path.join(folder, 'input.png'), mode='real', seed=42, steps=int(steps), verbose=True)
        sync()
        seconds = time.time() - t0
        with open(os.path.join(folder, 'draws.json'), 'w') as f:
            json.dump({'variant': variant, 'sign': VARIANTS[variant][1], 'draws': draws.log, 'problems': draws.problems()},
                      f, indent=1)
        if draws.problems():
            print(f'{variant}: draw record unusable: {draws.problems()}')
            return 4
        if not all(map(math.isfinite, output.camera.values())) or not torch.isfinite(output.gaussian.xyz).all():
            print(f'{variant}: non-finite output (camera {output.camera})')
            return 3
        output.gaussian.save_ply(os.path.join(folder, 'splat.ply'))
        output.preprocessed_image.save(os.path.join(folder, 'idol_input.png'))
        with open(os.path.join(folder, 'camera.json'), 'w') as f:
            json.dump(output.camera, f, indent=2, default=float)
        timing = {'variant': variant, 'device': device, 'sign': VARIANTS[variant][1], 'steps': int(steps),
                  'seconds': seconds, 'sampling_seconds': sum(spans), 'load_seconds': load_seconds,
                  'peak_device_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else None,
                  'host_vmhwm_kib': vmhwm_kib(), 'threads': torch.get_num_threads(), 'torch': torch.__version__,
                  'hip': torch.version.hip}
        with open(os.path.join(folder, 'anchor_timing.json'), 'w') as f:
            json.dump(timing, f, indent=2)
        print(variant, timing, output.camera, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
