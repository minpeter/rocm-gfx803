"""Bake-off metrics per object: time, peak VRAM, triangles, watertightness, silhouette IoU.

  python bakeoff/metrics.py <out_dir> <name>...      (after render_turntable.py / search_view.py)

"iou_best" (all meshes): best bbox-aligned IoU between the input mask and the orthographic silhouettes from
search_view.py (72 views). It is the only IoU that compares every model, since TripoSG, Hunyuan3D and TRELLIS.2 do
not report their camera. It measures outline agreement only: a box seen from the back scores like the front.

IoU compares the rendered silhouette with the mask the model actually saw: Idol's crop (short side 1024, square of
1.7 x the object box) or TripoSR's (object box padded to a square at 0.85 fill). "iou" uses the model's camera as is;
"iou_aligned" first maps both silhouettes' bounding boxes onto the same square, so it measures shape only.
"""
import json
import os
import sys

import numpy as np
import trimesh
from PIL import Image

# mesh -> (timing file stem, extra seconds key in splat2mesh_timing.json or extra timing stem)
MESHES = {'idol_tsdf': ('idol', 'tsdf_seconds'), 'idol_poisson': ('idol', 'poisson_seconds'),
          'triposr': ('triposr', None), 'trellis_vulkan': ('trellis_vulkan', None), 'trellis_hip': ('trellis_hip', None),
          'triposg': ('triposg', None), 'hunyuan_shape': ('hunyuan', None), 'hunyuan': ('hunyuan', 'hunyuan_paint')}
CAMERA_IOU = {'idol_tsdf': 'idol', 'idol_poisson': 'idol', 'triposr': 'triposr'}


def idol_mask(alpha):
    height, width = alpha.shape
    scale = 1024 / min(width, height)
    image = Image.fromarray(alpha).resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
    a = np.array(image) > 127
    ys, xs = np.nonzero(a)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    half = max(xs.max() - xs.min(), ys.max() - ys.min()) / 2 * 1.7
    box = (int(cx - half), int(cy - half), int(cx + half), int(cy + half))
    return np.array(Image.fromarray(a.astype(np.uint8) * 255).crop(box).resize((512, 512))) > 127


def triposr_mask(alpha):
    ys, xs = np.nonzero(alpha > 0)
    fg = alpha[ys.min():ys.max(), xs.min():xs.max()]
    size = max(fg.shape)
    padded = np.zeros((size, size), np.uint8)
    y0, x0 = (size - fg.shape[0]) // 2, (size - fg.shape[1]) // 2
    padded[y0:y0 + fg.shape[0], x0:x0 + fg.shape[1]] = fg
    new_size = int(size / 0.85)
    out = np.zeros((new_size, new_size), np.uint8)
    o = (new_size - size) // 2
    out[o:o + size, o:o + size] = padded
    return np.array(Image.fromarray(out).resize((512, 512))) > 127


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def box_normalised(mask, size=256):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((size, size), bool)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return np.array(Image.fromarray(crop.astype(np.uint8) * 255).resize((size, size))) > 127


def best_view(search_dir, expected):
    best = (0.0, None)
    for file in sorted(os.listdir(search_dir)):
        mask = np.array(Image.open(os.path.join(search_dir, file)).getchannel(3)) > 127
        if mask.any():
            best = max(best, (iou(box_normalised(mask), expected), file[:-4]))
    return best


def main(out_dir, names):
    results = {}
    for name in names:
        folder = os.path.join(out_dir, name)
        alpha = np.array(Image.open(os.path.join(folder, 'input.png')).getchannel(3))
        expected = {'idol': idol_mask(alpha), 'triposr': triposr_mask(alpha)}
        input_box = box_normalised(alpha > 127)
        results[name] = {}
        for mesh_name, (stem, extra) in MESHES.items():
            glb = os.path.join(folder, f'{mesh_name}.glb')
            if not os.path.exists(glb):
                continue
            timing = json.load(open(os.path.join(folder, f'{stem}_timing.json')))
            seconds, peak = timing['seconds'], timing['peak_vram_gb']
            if extra and extra.endswith('_seconds'):
                seconds += json.load(open(os.path.join(folder, 'splat2mesh_timing.json')))[extra]
            elif extra:
                second_stage = json.load(open(os.path.join(folder, f'{extra}_timing.json')))
                seconds, peak = seconds + second_stage['seconds'], max(peak, second_stage['peak_vram_gb'])
            mesh = trimesh.load(glb, force='mesh')
            score, view = best_view(os.path.join(folder, 'renders', f'{mesh_name}_search'), input_box)
            entry = {'seconds_total': round(seconds, 1), 'seconds_model': round(timing['seconds'], 1),
                     'peak_vram_gb': round(peak, 2), 'triangles': int(len(mesh.faces)),
                     'watertight': bool(mesh.is_watertight), 'iou_best': round(score, 3), 'best_view': view}
            if mesh_name in CAMERA_IOU:
                model = CAMERA_IOU[mesh_name]
                silhouette = np.array(Image.open(os.path.join(folder, 'renders', f'{mesh_name}_sil.png'))
                                      .getchannel(3)) > 127
                entry['iou'] = round(iou(silhouette, expected[model]), 3)
                entry['iou_aligned'] = round(iou(box_normalised(silhouette), box_normalised(expected[model])), 3)
            results[name][mesh_name] = entry
        print(name, json.dumps(results[name], indent=1))
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
