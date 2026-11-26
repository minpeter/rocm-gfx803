"""Model-free repro of the advanced-index assignment at third_party/TripoSG/triposg/inference_utils.py:186 (md5 3623fb0c), the
line where the TripoSG hierarchical:9 fridge run surfaced an illegal memory access. PREPARED FOR REVIEW: the GPU run needs
lead approval (evidence/next_causal_proposals.md section 1). No model or weights are involved.

The source writes
    high_res_occupancy[indices[:, 0], indices[:, 1], indices[:, 2]] = values
where high_res_occupancy is the 512^3 fp16 grid that parallel_zoom puts on the device, indices are CPU int32 (line 183's
.type(torch.IntTensor)), and values are fp16 on the device. The failing run had 28,288,040 entries at depth 9. This
script builds the same shapes, dtypes and devices and does exactly that assignment, then synchronizes. If it raises, the
fault is in the index_put path, and the preceding decode is cleared. If it does not, the decode or the surrounding state
stays open.

Index layout: unique linear indices (a*k + b) mod 512^3 with an odd a. Duplicates would leave the winning value
undefined and the CPU comparison inexact. This is uniform rather than the run's near-surface clustering; that limit
belongs in any interpretation.

    python tools/triposg_indexput_repro.py <device cuda|cpu> <out.json> [N=28288040] [grid=512]
"""
import json
import sys
import time

import torch


def build(n, grid, device):
    total = grid ** 3
    k = torch.arange(n, dtype=torch.int64)
    lin = (k * 2654435761 + 12345) % total          # 2654435761 is odd, so the map is a bijection mod 2^27
    idx = torch.stack([lin // (grid * grid), (lin // grid) % grid, lin % grid], dim=1).to(torch.int32)  # CPU int32, as line 183
    g = torch.Generator().manual_seed(42)
    vals = (torch.rand(n, generator=g) * 2 - 1).to(torch.float16)
    base = torch.zeros(grid, grid, grid, dtype=torch.float16)
    return idx, vals, base, lin


def assign(base, idx, vals, device):
    occ = base.to(device)
    v = vals.to(device)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = v      # the exact form of inference_utils.py:186
    if device.startswith('cuda'):
        torch.cuda.synchronize()
    return occ


def main(device, out, n='28288040', grid='512'):
    n, grid = int(n), int(grid)
    rec = {'device': device, 'n': n, 'grid': grid, 'index_dtype': 'int32 (CPU)', 'value_dtype': 'float16',
           'torch': torch.__version__}
    idx, vals, base, lin = build(n, grid, device)
    t = time.time()
    try:
        occ = assign(base, idx, vals, device).cpu()
        rec['seconds'] = time.time() - t
        ref = base.clone().view(-1)
        ref[lin] = vals
        got = occ.view(-1)
        rec['finite'] = bool(torch.isfinite(got).all())
        rec['equal_to_cpu_reference'] = bool(torch.equal(got, ref))
        rec['n_differing'] = int((got != ref).sum())
        rec['ok'] = rec['equal_to_cpu_reference']
    except Exception as e:  # recorded, not retried: the observation is whether this raises
        rec['seconds'] = time.time() - t
        rec['ok'] = False
        rec['error'] = f'{type(e).__name__}: {e}'[:2000]
    with open(out, 'w') as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec))
    return 0 if rec['ok'] else 1


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
