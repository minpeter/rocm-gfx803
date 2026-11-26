"""Idol denoiser cost model on the RX 570 (lane rx570-all-models): its fp32 linear shapes and its fp16 joint attention.

  scripts/rocm-chroot 10 env PYTHONPATH=$PWD .venv/bin/python work/out-rx570am/gemm_attn_bench.py <tag> > <tag>.json
  (run once as is, once with LD_PRELOAD= to bypass the sgemm shim)

Denoiser (speridlabs/idol config.json): 1024 channels, 24 + 2 blocks, MLP ratio 4, 16 heads, 8192 latent + ~8200 cond
tokens, batch 2 (guidance). Each GEMM is timed after a warm-up and checked against the CPU on its 2nd..4th call, since
gfx803's rocBLAS fp32 GEMM is documented to go wrong after the first call in a process.
"""
import json
import sys
import time

import torch

import gfx803_ops

ROWS = 2 * 16392  # batch 2 x (8192 latent + ~8200 condition tokens)
SHAPES = {'qkv': (1024, 3072), 'proj': (1024, 1024), 'mlp_up': (1024, 4096), 'mlp_down': (4096, 1024)}


def timed(fn, repeat=4):
    out = fn()
    torch.cuda.synchronize()
    started = time.time()
    for _ in range(repeat):
        out = fn()
    torch.cuda.synchronize()
    return (time.time() - started) / repeat, out


def main(tag):
    torch.manual_seed(0)
    report = {'tag': tag, 'torch': torch.__version__, 'gemm': {}, 'attention': {}}
    for name, (k, n) in SHAPES.items():
        a, w = torch.randn(4096, k), torch.randn(n, k) / k ** 0.5
        reference = a @ w.T
        rows = {}
        for dtype in (torch.float32, torch.float16):
            x, y = torch.randn(ROWS, k, device='cuda', dtype=dtype), torch.randn(n, k, device='cuda', dtype=dtype)
            seconds, _ = timed(lambda: torch.nn.functional.linear(x, y))
            errors = []
            for _ in range(3):
                got = torch.nn.functional.linear(a.cuda().to(dtype), w.cuda().to(dtype)).float().cpu()
                errors.append(float((got - reference).abs().max() / reference.abs().max()))
            rows[str(dtype).split('.')[-1]] = {'seconds': seconds, 'tflops': 2 * ROWS * k * n / seconds / 1e12,
                                               'max_rel_err_calls_2_4': max(errors)}
        report['gemm'][name] = rows
    q = torch.randn(2, 16, 16392, 64, device='cuda', dtype=torch.float32)
    for budget in (256, 1024):
        gfx803_ops.SCORE_BUDGET_BYTES = budget * 2**20
        seconds, _ = timed(lambda: gfx803_ops.chunked_sdpa(q, q, q, half=True), repeat=2)
        report['attention'][f'fp16_budget_{budget}MB'] = {'seconds': seconds,
                                                          'tflops': 4 * 2 * 16 * 16392 ** 2 * 64 / seconds / 1e12}
    per_block = sum(min(r['float32']['seconds'], 1e9) for r in report['gemm'].values())
    report['per_step_estimate_fp32_linear_s'] = per_block * 26
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
