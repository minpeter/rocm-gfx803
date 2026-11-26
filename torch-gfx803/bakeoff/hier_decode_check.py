"""Where Hunyuan3D-2.1's hierarchical volume decoding loses the surface on the RX 570 (lane rx570-all-models).

  scripts/rocm-chroot 10 env HUNYUAN_STEPS=5 GFX803_SDPA_BUDGET_MB=64 .venv7/bin/python bakeoff/hier_decode_check.py \
      <out_dir> <name>      -> <out_dir>/<name>/hier_decode_check.json

The opt-hier run (50 steps, octree 384, HUNYUAN_VOLUME=hierarchical) failed at its last level with an empty point set
(torch.cat of nothing at r385). This runs scripts/run_hunyuan.py shape the same way with few steps (the decoder is under
test, not the sample) and records, at every level, the logits handed to extract_near_surface_volume_fn (finite, NaN,
-10000 "not evaluated", above/below the level) with the near-surface cell count it returns, and every Conv3d call (the
decoder's dilation) next to the CPU fp32 result for the same input.
"""
import json
import os
import sys

import torch

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(here, 'scripts'))
sys.path.insert(0, os.path.join(here, 'third_party', 'Hunyuan3D-2.1', 'hy3dshape'))
import run_hunyuan  # noqa: E402
import hy3dshape.models.autoencoders.volume_decoders as volume_decoders  # noqa: E402


def main(out_dir, name):
    os.environ['HUNYUAN_VOLUME'] = 'hierarchical'
    path = os.path.join(os.path.abspath(out_dir), name, 'hier_decode_check.json')
    log = []

    def save(extra=None):
        with open(path, 'w') as f:
            json.dump({'steps': os.environ.get('HUNYUAN_STEPS'), 'records': log, **(extra or {})}, f, indent=2)

    conv_forward = torch.nn.Conv3d.forward

    def checked_conv(self, x):
        y = conv_forward(self, x)
        torch.cuda.synchronize()
        reference = torch.nn.functional.conv3d(x.float().cpu(), self.weight.float().cpu(), None, self.stride,
                                               self.padding)
        got = y.float().cpu()
        record = {'op': 'conv3d', 'shape': list(x.shape), 'dtype': str(x.dtype), 'input_positive': int((x > 0).sum()),
                  'gpu_positive': int((got > 0).sum()), 'cpu_positive': int((reference > 0).sum()),
                  'gpu_finite': bool(torch.isfinite(got).all()),
                  'positive_set_agreement': float(((got > 0) == (reference > 0)).float().mean()),
                  'max_abs_diff': float((got - reference).abs().max())}
        log.append(record)
        print(record, flush=True)
        save()
        return y

    near_surface = volume_decoders.extract_near_surface_volume_fn

    def checked_near_surface(logits, level):
        cells = near_surface(logits, level)
        valid = logits > -9000
        record = {'op': 'near_surface', 'shape': list(logits.shape), 'dtype': str(logits.dtype),
                  'finite': int(torch.isfinite(logits).sum()), 'nan': int(torch.isnan(logits).sum()),
                  'not_evaluated': int((~valid).sum()), 'above_level': int((valid & (logits > level)).sum()),
                  'below_level': int((valid & (logits < level)).sum()), 'near_cells': int((cells > 0).sum())}
        log.append(record)
        print(record, flush=True)
        save()
        return cells

    torch.nn.Conv3d.forward = checked_conv
    volume_decoders.extract_near_surface_volume_fn = checked_near_surface
    try:
        run_hunyuan.shape(out_dir, [name])
        save({'ok': True})
    except Exception as error:
        save({'ok': False, 'error': f'{type(error).__name__}: {error}'[:600]})
        print('FAILED', type(error).__name__, error, flush=True)
    os._exit(0)


if __name__ == '__main__':
    main(*sys.argv[1:])
