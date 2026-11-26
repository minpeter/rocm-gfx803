"""Repeated-call fp32 GEMM check against a CPU float64 oracle, for the shim's documented bug classes (lane rx570-all-models).

  scripts/rocm-chroot 10 .venv/bin/python bakeoff/kernel_bugs_check.py > shim.json                 (shim preloaded)
  scripts/rocm-chroot 10 env LD_PRELOAD= .venv/bin/python bakeoff/kernel_bugs_check.py > noshim.json

The image's KERNEL_BUGS.md (Schaka/rocm-gfx803, rocm6.4.4/KERNEL_BUGS.md) and the shim's header record two fp32 GEMM
faults on gfx803: every Tensile fp32 solution right on the first call in a process and intermittently wrong after it
(1-100 % of elements, errors up to 1e5), still seen through the default dispatch at 768x768x3072; and small-shape
assembly kernels wrong when every dimension is below ~48. This times nothing: each case runs CALLS times in one
process, every call is compared with the float64 CPU product, and the record names the shim library actually mapped
into this process (from /proc/self/maps), not just the LD_PRELOAD value.
"""
import json
import os

import torch

CALLS = int(os.environ.get('KB_CALLS', '50'))
# (m, n, k): the documented regression shapes, then Idol's denoiser linears (rows = 2 x 16,392 tokens).
CASES = [(768, 768, 3072), (32, 32, 32), (24, 40, 16), (48, 48, 48), (4096, 64, 27),
         (32784, 3072, 1024), (32784, 1024, 1024), (32784, 4096, 1024), (32784, 1024, 4096)]


def mapped_shim():
    with open('/proc/self/maps') as f:
        return sorted({line.split()[-1] for line in f if 'sgemm_shim' in line})


def main():
    torch.manual_seed(0)
    shim = mapped_shim()
    print(json.dumps({'ld_preload': os.environ.get('LD_PRELOAD', ''), 'mapped_shim': shim,
                      'shim_disable_env': os.environ.get('GFX803_SGEMM_SHIM_DISABLE', ''), 'torch': torch.__version__,
                      'hip': torch.version.hip, 'calls_per_case': CALLS}), flush=True)
    for m, n, k in CASES:
        for transposed in (False, True):
            a = torch.randn(m, k)
            b = torch.randn(n, k) if transposed else torch.randn(k, n)
            reference = (a.double() @ (b.double().T if transposed else b.double()))
            scale = reference.abs().max().item()
            ga, gb = a.cuda(), b.cuda()
            worst, wrong_calls, wrong_fraction = 0.0, 0, 0.0
            for _ in range(CALLS):
                got = (ga @ (gb.T if transposed else gb)).double().cpu()
                error = (got - reference).abs()
                relative = error.max().item() / scale
                worst = max(worst, relative if relative == relative else float('inf'))
                if not relative < 1e-4:
                    wrong_calls += 1
                    wrong_fraction = max(wrong_fraction, float((error > 1e-3 * scale).double().mean()))
            print(json.dumps({'m': m, 'n': n, 'k': k, 'b_transposed': transposed, 'calls': CALLS,
                              'worst_rel_err': worst, 'wrong_calls': wrong_calls,
                              'max_wrong_element_fraction': wrong_fraction, 'ok': wrong_calls == 0}), flush=True)


if __name__ == '__main__':
    main()
