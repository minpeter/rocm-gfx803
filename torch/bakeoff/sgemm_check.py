"""Repeated-call GPU-vs-CPU check of the fp32 ops the earlier ROCm 10.1 runs leaned on, with or without the rocBLAS
sgemm shim (the image's KERNEL_BUGS.md: gfx803 fp32 GEMM right on the first call in a process, wrong later).
The earlier bake-off's Idol and TripoSR runs entered ROCm 10.1 through blender-gfx803's rocm10-chroot, which does not
preload the shim, so this decides whether their meshes can be reused.

  scripts/rocm-chroot 10 .venv/bin/python bakeoff/sgemm_check.py                  (shim preloaded)
  scripts/rocm-chroot 10 env LD_PRELOAD= .venv/bin/python bakeoff/sgemm_check.py  (no shim)

One JSON line per case: relative L2 error of each of the repeated GPU calls against one CPU result.
"""
import json
import os

import torch
import torch.nn.functional as F

torch.cuda.empty_cache = lambda: None
generator = torch.Generator().manual_seed(0)


def rnd(*shape):
    return torch.randn(*shape, generator=generator)


def rel(got, ref):
    got = got.cpu().double()
    if not torch.isfinite(got).all():
        return float('inf')
    return float((got - ref.double()).norm() / ref.double().norm())


def case(name, inputs, op, reps=4, tol=1e-4):
    ref = op(*inputs)
    gpu_inputs = [x.cuda() for x in inputs]
    errors = []
    for _ in range(reps):
        got = op(*gpu_inputs)
        torch.cuda.synchronize()
        errors.append(rel(got, ref))
    print(json.dumps({'case': name, 'per_call': [float(f'{e:.3g}') for e in errors], 'ok': max(errors) < tol,
                      'ld_preload': os.environ.get('LD_PRELOAD', '')}), flush=True)


case('mm fp32 [4096,1024]x[1024,1024]', [rnd(4096, 1024), rnd(1024, 1024)], torch.mm)
case('linear fp32 [8192,768]x[3072,768]^T+b', [rnd(8192, 768), rnd(3072, 768), rnd(3072)], F.linear)
case('bmm fp32 [16,1024,64]x[16,64,1024]', [rnd(16, 1024, 64), rnd(16, 64, 1024)], torch.bmm)
case('bmm fp32 [12,577,64]x[12,64,577] (ViT attention scores)', [rnd(12, 577, 64), rnd(12, 64, 577)], torch.bmm)
case('conv2d fp32 [2,64,128,128] 3x3', [rnd(2, 64, 128, 128), rnd(64, 64, 3, 3)], lambda x, w: F.conv2d(x, w, padding=1))
case('layer_norm fp32 width 1024', [rnd(8192, 1024)], lambda x: F.layer_norm(x, (1024,)), tol=1e-5)
case('sdpa math fp32 [1,16,1024,64]', [rnd(1, 16, 1024, 64), rnd(1, 16, 1024, 64), rnd(1, 16, 1024, 64)],
     F.scaled_dot_product_attention)
print(json.dumps({'done': True, 'torch': torch.__version__, 'hip': torch.version.hip,
                  'ld_preload': os.environ.get('LD_PRELOAD', '')}), flush=True)
