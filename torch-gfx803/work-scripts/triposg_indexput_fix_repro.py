#!/usr/bin/env python3
"""Model-free GPU check of the TripoSG index_put fix candidates (PREPARED FOR REVIEW; a GPU run needs lead approval).

Unlike tools/triposg_indexput_repro.py (the failing baseline, md5 3bb33df8), every input is built on the device, as in the
patched pipeline: the 512^3 fp16 grid, the fp16 [N,3] coordinates (the same bijective map as the baseline) and the fp16
values. No host-to-device copy happens before the assignment. After the assignment it copies the grid to the host twice,
as fp16 for the bitwise comparison and as fp32 like inference_utils.py line 192. A JSON record is rewritten after every
stage, so a fault leaves the last completed stage on disk.

    python triposg_indexput_fix_repro.py <A|B> <cuda|cpu> <out.json> <patched_B_inference_utils.py> [N=28288040] [grid=512]
"""
import importlib.util
import json
import os
import sys
import time
import types
import typing

import torch


def load_b(path):
    pkg, utils, typ = (types.ModuleType(n) for n in ('triposg', 'triposg.utils', 'triposg.utils.typing'))
    pkg.__path__, utils.__path__ = [], []
    for k in ('Callable', 'List', 'Tuple', 'Union', 'Optional', 'Any', 'Dict'):
        setattr(typ, k, getattr(typing, k))
    setattr(typ, 'Tensor', torch.Tensor)
    sys.modules.update({'triposg': pkg, 'triposg.utils': utils, 'triposg.utils.typing': typ})
    spec = importlib.util.spec_from_file_location('iu_b', path)
    assert spec is not None and spec.loader is not None, path
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(n, grid, device):
    k = torch.arange(n, dtype=torch.int64, device=device)
    lin = (k * 2654435761 + 12345) % grid ** 3
    coords = torch.stack([lin // (grid * grid), (lin // grid) % grid, lin % grid], dim=1).to(torch.float16)
    values = (((lin % 2047) - 1023).to(torch.float32) / 1024).to(torch.float16)
    occ = torch.zeros(grid, grid, grid, dtype=torch.float16, device=device)
    return lin, coords, values, occ


def assign_a(occ, coords, values):
    indices = coords.to(device=occ.device, dtype=torch.long)
    occ[indices[:, 0], indices[:, 1], indices[:, 2]] = values
    del indices


def main(variant, device, out, b_path, n='28288040', grid='512'):
    n, grid = int(n), int(grid)
    cuda = device.startswith('cuda')
    rec: dict[str, typing.Any] = {'variant': variant, 'device': device, 'n': n, 'grid': grid, 'torch': torch.__version__, 'stages': []}

    def stage(name, **info):
        if cuda:
            torch.cuda.synchronize()
        rec['stages'].append({'stage': name, 't': round(time.time() - t0, 3), **info})
        with open(out, 'w') as f:
            json.dump(rec, f, indent=1)

    t0 = time.time()
    try:
        assign = assign_a
        if variant == 'B':
            mod = load_b(b_path)
            assign, rec['b_chunk'] = mod.index_put_chunked, mod.INDEX_PUT_CHUNK
        lin, coords, values, occ = build(n, grid, device)
        mem = {}
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            mem['allocated_before'] = torch.cuda.memory_allocated()
        stage('built')
        assign(occ, coords, values)
        if cuda:
            mem['max_allocated_during'] = torch.cuda.max_memory_allocated()
            mem['added_peak_bytes'] = mem['max_allocated_during'] - mem['allocated_before']
        stage('assigned', **mem)
        got = occ.cpu()
        stage('d2h_fp16')
        got32 = occ.float().cpu()
        stage('d2h_fp32_like_line_192')
        ref = torch.zeros(grid ** 3, dtype=torch.float16)
        ref[lin.cpu()] = values.cpu()
        ref = ref.view(grid, grid, grid)
        rec['equal_to_cpu_reference'] = bool(torch.equal(got.view(torch.int16), ref.view(torch.int16)))
        rec['fp32_matches_fp16'] = bool(torch.equal(got32, got.float()))
        rec['ok'] = rec['equal_to_cpu_reference'] and rec['fp32_matches_fp16']
        stage('compared')
    except Exception as e:
        rec['ok'] = False
        rec['error'] = f'{type(e).__name__}: {e}'[:2000]
        with open(out, 'w') as f:
            json.dump(rec, f, indent=1)
        print(json.dumps(rec), flush=True)
        os._exit(3)
    print(json.dumps(rec), flush=True)
    return 0 if rec['ok'] else 1


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
