"""PyTorch on gfx803: device, arch list, matmul (repeated: rocBLAS fp32 GEMM on gfx803 can go wrong after the first
call), strided-batched matmul, conv2d and layer norm (fp32 and fp16) against the CPU, and GEMM throughput.

  python tests/verify_torch.py        (inside scripts/rocm-chroot <6|7|10>)
Exits non-zero when a GPU result differs from the CPU beyond tolerance.
"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm())


def tflops(n, dtype):
    a = torch.randn(n, n, device='cuda', dtype=dtype)
    b = torch.randn(n, n, device='cuda', dtype=dtype)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    started = time.time()
    for _ in range(10):
        a @ b
    torch.cuda.synchronize()
    return round(2 * n ** 3 * 10 / (time.time() - started) / 1e12, 2)


def main():
    torch.manual_seed(0)
    report = {'torch': torch.__version__, 'hip': torch.version.hip, 'arch_list': torch.cuda.get_arch_list(),
              'device': torch.cuda.get_device_name(0), 'gcn_arch': torch.cuda.get_device_properties(0).gcnArchName}
    a, b = torch.randn(1024, 768), torch.randn(768, 512)
    x, w = torch.randn(4, 32, 64, 64), torch.randn(64, 32, 3, 3)
    reference = {'matmul': a @ b, 'conv': F.conv2d(x, w, padding=1)}
    ba, bb = torch.randn(8, 256, 96), torch.randn(8, 96, 128)
    h = torch.randn(4096, 1024)
    reference['bmm'] = ba @ bb
    reference['layer_norm'] = F.layer_norm(h, (1024,))
    checks = {}
    for dtype, tolerance in ((torch.float32, 1e-5), (torch.float16, 2e-3)):
        name = str(dtype).split('.')[-1]
        # worst of three back-to-back calls
        checks[f'matmul_{name}'] = max(rel((a.cuda().to(dtype) @ b.cuda().to(dtype)).float().cpu(), reference['matmul'])
                                       for _ in range(3))
        checks[f'bmm_{name}'] = max(rel((ba.cuda().to(dtype) @ bb.cuda().to(dtype)).float().cpu(), reference['bmm'])
                                    for _ in range(3))
        checks[f'conv_{name}'] = rel(F.conv2d(x.cuda().to(dtype), w.cuda().to(dtype), padding=1).float().cpu(),
                                     reference['conv'])
        checks[f'layer_norm_{name}'] = rel(F.layer_norm(h.cuda().to(dtype), (1024,)).float().cpu(),
                                           reference['layer_norm'])
        for key in ('matmul', 'bmm', 'conv', 'layer_norm'):
            checks[f'{key}_{name}_ok'] = checks[f'{key}_{name}'] < tolerance
    report['relative_error'] = checks
    report['ld_preload'] = os.environ.get('LD_PRELOAD', '')
    report['tflops_4096'] = {'fp32': tflops(4096, torch.float32), 'fp16': tflops(4096, torch.float16)}
    print(json.dumps(report, indent=1))
    sys.exit(0 if all(v for k, v in checks.items() if k.endswith('_ok')) else 1)


if __name__ == '__main__':
    main()
