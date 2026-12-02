"""ROCm 10.1 bake-off: uniform floater cleanup, metrics, CPU-vs-GPU check, and report generation.

  python bakeoff/rocm10.py clean   <out_dir> <name>...   <mesh>.glb -> <mesh>_clean.glb, counts in clean.json
  python bakeoff/rocm10.py metrics <out_dir> <name>...   -> metrics.json (after the clay renders)
  python bakeoff/rocm10.py cpugpu  <out_dir> <mesh> <name> [main|check|cpu_check]   CPU fp32 reference
                                         (cpu_ref/) vs the gfx803 bake-off output (main), or vs a gfx803 run fed the
                                         CPU run's intermediate or settings (check, gpu_check/); or a CPU fp32 run fed
                                         the gfx803 run's intermediate (cpu_check/) vs that gfx803 output
                                         -> cpu_vs_gpu.json
  python bakeoff/rocm10.py cpugpu_all <out_dir>   cpugpu for every reference in cpu_ref/ that has a GPU counterpart
                                         (main only when both runs used the same number of steps)
  python bakeoff/rocm10.py check   <out_dir> <name>...   exit 1 unless every cell has every field or a failure entry
  python bakeoff/rocm10.py report  <out_dir> <name>...   -> COMPARISON.md (summary.md on top, then the tables)

  run with: uv run -q --with trimesh --with numpy --with pillow --with scipy python bakeoff/rocm10.py ...

Cleanup is run_hunyuan.py's drop_floaters, applied the same way to every model: duplicate vertices are merged first
(so a UV seam does not cut one surface into islands), then connected components with fewer than 0.5% of the faces
are dropped. Components are split without trimesh's default hole repair (repair=False), so nothing is filled in. The geometry-only result, <mesh>_clean.glb, is what the clay renders, the silhouette IoU and the "after"
counts use. Hunyuan3D's run already drops floaters before export, without merging vertices first, so its "before"
count is low but not always 1.

Hand-written inputs in <out_dir>: quality.json {name: {mesh: "grade - note"}} (visual verdict from the renders) and
failures.json {name: {mesh: {"reason", "log"}}} for cells that have no output.
"""
import json
import os
import sys
from collections import namedtuple

import numpy as np
import trimesh
from PIL import Image

Model = namedtuple('Model', 'timing_stem label source')
ROCM10_SOURCE = 'ROCm 10.1 bake-off (work/out10)'
MODELS = {
    'hunyuan_shape': Model('hunyuan', 'Hunyuan3D-2.1', 'Hunyuan3D-2.1 ROCm 10.1 regen (work/hyfix/regen)'),
    'triposg': Model('triposg', 'TripoSG', ROCM10_SOURCE),
    'spar3d': Model('spar3d', 'SPAR3D', ROCM10_SOURCE),
    'sf3d': Model('sf3d', 'Stable Fast 3D', ROCM10_SOURCE),
    'instantmesh': Model('instantmesh', 'InstantMesh', ROCM10_SOURCE),
    'triposr': Model('triposr', 'TripoSR', ROCM10_SOURCE),
    'idol_tsdf': Model('idol', 'Idol -> TSDF', 'earlier bake-off, ROCm 10.1 (work/out)'),
    'trellis_vulkan': Model('trellis_vulkan', 'TRELLIS.2 q4 (Vulkan, ref)',
                            'earlier bake-off, trellis.cpp Vulkan, not ROCm (work/out)'),
}
REQUIRED = [m for m in MODELS if m != 'trellis_vulkan']
MIN_FACE_RATIO = 0.005
FIELDS = ['seconds', 'peak_vram_gb', 'faces_raw', 'faces_clean', 'components_raw', 'components_clean',
          'watertight_raw', 'watertight_clean', 'iou_best', 'quality', 'renders']


def geometry(path):
    loaded = trimesh.load(path, force='mesh')
    return trimesh.Trimesh(np.asarray(loaded.vertices, np.float64), np.asarray(loaded.faces), process=True)


def drop_floaters(mesh, parts):
    keep = [part for part in parts if len(part.faces) >= MIN_FACE_RATIO * len(mesh.faces)]
    return trimesh.util.concatenate(keep) if len(keep) < len(parts) else mesh


def counts(mesh, parts=None):
    parts = mesh.split(only_watertight=False, repair=False) if parts is None else parts
    return {'faces': int(len(mesh.faces)), 'components': len(parts), 'watertight': bool(mesh.is_watertight)}


def clean(out_dir, *names):
    for name in names:
        folder = os.path.join(out_dir, name)
        record_path = os.path.join(folder, 'clean.json')
        record = json.load(open(record_path)) if os.path.exists(record_path) else {}
        for key in MODELS:
            raw, out = os.path.join(folder, f'{key}.glb'), os.path.join(folder, f'{key}_clean.glb')
            if not os.path.exists(raw):
                continue
            if key in record and os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(raw):
                continue
            mesh = geometry(raw)
            parts = mesh.split(only_watertight=False, repair=False)
            cleaned = drop_floaters(mesh, parts)
            cleaned.export(out)
            record[key] = {'raw': counts(mesh, parts), 'clean': counts(cleaned)}
            print(name, key, record[key], flush=True)
            with open(record_path, 'w') as f:
                json.dump(record, f, indent=2)


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def box_normalised(mask, size=256):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((size, size), bool)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return np.array(Image.fromarray(crop.astype(np.uint8) * 255).resize((size, size))) > 127


def silhouettes(mesh, size=192, samples=600000):
    """Orthographic silhouettes from the 72 views of search_view.py (azimuth every 15 degrees at elevation 0, 15 and
    30, camera up = world up, Blender's z-up frame after glTF import), drawn from dense surface samples instead of
    Blender Workbench, which needs 12-15 minutes per million-face mesh on a CPU-only host."""
    from scipy.ndimage import binary_closing
    points = trimesh.sample.sample_surface(mesh, samples, seed=0)[0]
    points = np.stack([points[:, 0], -points[:, 2], points[:, 1]], 1)
    points -= (points.min(0) + points.max(0)) / 2
    for elevation in (0, 15, 30):
        for azimuth in range(0, 360, 15):
            a, e = np.radians(azimuth), np.radians(elevation)
            forward = -np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
            right = np.cross(forward, [0.0, 0.0, 1.0])
            right /= np.linalg.norm(right)
            up = np.cross(right, forward)
            u, v = points @ right, points @ up
            scale = max(np.ptp(u), np.ptp(v)) / (size - 9)
            cols = ((u - u.min()) / scale).astype(int) + 4
            rows = ((v.max() - v) / scale).astype(int) + 4
            mask = np.zeros((size, size), bool)
            mask[rows, cols] = True
            yield f'a{azimuth:03d}_e{elevation:02d}', binary_closing(mask, np.ones((3, 3)), iterations=2)


def best_view(mesh, expected):
    """Best bbox-aligned IoU between the input mask and the mesh's 72 orthographic silhouettes."""
    return max((iou(box_normalised(mask), expected), view) for view, mask in silhouettes(mesh))


def timing_of(folder, key):
    timing = json.load(open(os.path.join(folder, f'{MODELS[key].timing_stem}_timing.json')))
    seconds = timing['seconds']
    if key == 'idol_tsdf':  # Idol's sampling plus the TSDF fusion that turns its splats into this mesh
        seconds += json.load(open(os.path.join(folder, 'splat2mesh_timing.json')))['tsdf_seconds']
    return timing, seconds


def metrics(out_dir, *names):
    quality = load(out_dir, 'quality.json')
    failures = load(out_dir, 'failures.json')
    results = {}
    for name in names:
        folder = os.path.join(out_dir, name)
        record = load(folder, 'clean.json')
        input_box = box_normalised(np.array(Image.open(os.path.join(folder, 'input.png')).getchannel(3)) > 127)
        results[name] = {}
        for key, model in MODELS.items():
            entry = {'label': model.label, 'source': model.source}
            if key in failures.get(name, {}):
                entry['failure'] = failures[name][key]
            if key not in record:
                results[name][key] = entry
                continue
            timing, seconds = timing_of(folder, key)
            renders = [os.path.join(folder, 'renders', f'{key}_{a:03d}.png') for a in (0, 90, 180, 270)]
            score, view = best_view(geometry(os.path.join(folder, f'{key}_clean.glb')), input_box)
            entry.update({
                'glb': os.path.join(folder, f'{key}.glb'), 'glb_clean': os.path.join(folder, f'{key}_clean.glb'),
                'seconds': round(seconds, 1), 'load_seconds': timing.get('load_seconds'),
                'peak_vram_gb': None if timing.get('peak_vram_gb') is None else round(timing['peak_vram_gb'], 2),
                'device': timing.get('device', 'cuda'),
                'faces_raw': record[key]['raw']['faces'], 'faces_clean': record[key]['clean']['faces'],
                'components_raw': record[key]['raw']['components'],
                'components_clean': record[key]['clean']['components'],
                'watertight_raw': record[key]['raw']['watertight'],
                'watertight_clean': record[key]['clean']['watertight'],
                'iou_best': round(score, 3), 'best_view': view,
                'quality': quality.get(name, {}).get(key),
                'renders': renders if all(os.path.exists(r) for r in renders) else None,
                'timing': timing})
            results[name][key] = entry
        print(name, {k: {f: v.get(f) for f in ('faces_clean', 'components_raw', 'components_clean', 'iou_best')}
                     for k, v in results[name].items()}, flush=True)
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def load(folder, file):
    path = os.path.join(folder, file)
    return json.load(open(path)) if os.path.exists(path) else {}


def sample_normalised(mesh, count=20000, seed=0):
    """Surface samples in the mesh's bounding box mapped to a unit cube (centre at 0, longest side 1)."""
    low, high = mesh.bounds
    points, _ = trimesh.sample.sample_surface(mesh, count, seed=seed)
    return (points - (low + high) / 2) / (high - low).max()


def cpugpu(out_dir, key, name, source='main'):
    """Chamfer distance (mean of both directions, unit-cube units) between the CPU fp32 reference and the gfx803
    output of one model, both after the same cleanup. Same frame: both come from the same script."""
    from scipy.spatial import cKDTree
    cpu_folder = os.path.join(out_dir, 'cpu_check' if source == 'cpu_check' else 'cpu_ref', name)
    gpu_folder = os.path.join(out_dir, 'gpu_check' if source == 'check' else '', name)
    paths = {'cpu': os.path.join(cpu_folder, f'{key}.glb'), 'gpu': os.path.join(gpu_folder, f'{key}.glb')}
    meshes = {}
    for side, path in paths.items():
        mesh = geometry(path)
        parts = mesh.split(only_watertight=False, repair=False)
        meshes[side] = (drop_floaters(mesh, parts), counts(mesh, parts))
    a, b = (sample_normalised(meshes[s][0]) for s in ('cpu', 'gpu'))
    ab, ba = cKDTree(b).query(a)[0], cKDTree(a).query(b)[0]
    # The same Chamfer between two independent samplings of the GPU mesh: the metric's own noise floor.
    resampled = sample_normalised(meshes['gpu'][0], seed=1)
    floor = (cKDTree(resampled).query(b)[0].mean() + cKDTree(b).query(resampled)[0].mean()) / 2
    result = {'mesh': key, 'name': name, 'source': source, 'cpu_glb': paths['cpu'], 'gpu_glb': paths['gpu'],
              'chamfer_mean': float((ab.mean() + ba.mean()) / 2), 'chamfer_floor': float(floor),
              'chamfer_p95': float(max(np.percentile(ab, 95), np.percentile(ba, 95))),
              'cpu_raw': meshes['cpu'][1], 'gpu_raw': meshes['gpu'][1],
              'cpu_extent': [float(x) for x in meshes['cpu'][0].extents],
              'gpu_extent': [float(x) for x in meshes['gpu'][0].extents]}
    path = os.path.join(out_dir, 'cpu_vs_gpu.json')
    record = load(out_dir, 'cpu_vs_gpu.json')
    record[f'{key}/{name}' + ('' if source == 'main' else f'/{source}')] = result
    with open(path, 'w') as f:
        json.dump(record, f, indent=2)
    print(json.dumps(result, indent=1))


def cpugpu_all(out_dir):
    ref_root = os.path.join(out_dir, 'cpu_ref')
    for name in sorted(os.listdir(ref_root)):
        for key, model in MODELS.items():
            cpu_timing = os.path.join(ref_root, name, f'{model.timing_stem}_timing.json')
            if not os.path.exists(os.path.join(ref_root, name, f'{key}.glb')):
                continue
            for source, folder in (('main', os.path.join(out_dir, name)),
                                   ('check', os.path.join(out_dir, 'gpu_check', name))):
                gpu_timing = os.path.join(folder, f'{model.timing_stem}_timing.json')
                if not os.path.exists(os.path.join(folder, f'{key}.glb')):
                    continue
                steps = [json.load(open(path)).get('steps') for path in (cpu_timing, gpu_timing)]
                if source == 'main' and steps[0] != steps[1]:
                    print(f'{key}/{name}: main skipped, CPU ran {steps[0]} steps and GPU {steps[1]}', flush=True)
                    continue
                cpugpu(out_dir, key, name, source)
    check_root = os.path.join(out_dir, 'cpu_check')
    for name in sorted(os.listdir(check_root)) if os.path.isdir(check_root) else []:
        for key in MODELS:
            if all(os.path.exists(os.path.join(folder, f'{key}.glb'))
                   for folder in (os.path.join(check_root, name), os.path.join(out_dir, name))):
                cpugpu(out_dir, key, name, 'cpu_check')


def check(out_dir, *names):
    results = json.load(open(os.path.join(out_dir, 'metrics.json')))
    missing = []
    for name in names:
        for key in REQUIRED:
            entry = results.get(name, {}).get(key)
            if entry is None:
                missing.append(f'{name}/{key}: no entry')
            elif 'failure' in entry and entry['failure'].get('log') and entry['failure'].get('reason'):
                continue
            else:
                missing += [f'{name}/{key}: {field}' for field in FIELDS if entry.get(field) is None]
    print('\n'.join(missing) if missing else f'OK: {len(names) * len(REQUIRED)} cells complete')
    sys.exit(1 if missing else 0)


OBJECT_LABELS = {
    'microwave': 'Microwave',
    'toilet': 'Toilet',
    'fridge': 'Black Cabinet / Mini Fridge',
    'character': 'Character Avatar',
}


def cell_row(name, entry):
    label = OBJECT_LABELS.get(name, name)
    if 'faces_clean' not in entry:
        failure = entry.get('failure', {})
        return f"| {entry['label']} | {label} | Failed: {failure.get('reason', 'no output')} | - | - | - | - | - | - |"
    vram = '-' if entry['peak_vram_gb'] is None else f"{entry['peak_vram_gb']:.2f}"
    return (f"| {entry['label']} | {label} | {entry.get('quality') or '-'} | {entry['seconds']:,.0f} | {vram} | "
            f"{entry['components_raw']} -> {entry['components_clean']} | "
            f"{'Yes' if entry['watertight_clean'] else 'No'} | {entry['faces_clean']:,} | {entry['iou_best']:.2f} |")


def report(out_dir, *names):
    results = json.load(open(os.path.join(out_dir, 'metrics.json')))
    summary_path = os.path.join(out_dir, 'summary.md')
    lines = [open(summary_path).read().rstrip(), ''] if os.path.exists(summary_path) else []
    lines += ['## Table: Models x Objects', '',
              '| Model | Object | Quality (Visual Verdict) | Time (s) | Peak VRAM (GB) | Components (Raw -> Clean) | Watertight | '
              'Faces (Clean) | Silhouette IoU |', '|---|---|---|---:|---:|---:|---|---:|---:|']
    for key in MODELS:
        lines += [cell_row(name, results[name][key]) for name in names if key in results[name]]
    lines += ['', '## Previews and GLB Paths', '',
              '- Per-object comparison sheets: ' + ', '.join(f'`{os.path.join(out_dir, f"compare_{n}.png")}`' for n in names),
              f"- Overview (front view): `{os.path.join(out_dir, 'overview.png')}`"]
    if os.path.exists(os.path.join(out_dir, 'cpu_vs_gpu.png')):
        lines.append(f"- CPU fp32 reference vs gfx803: `{os.path.join(out_dir, 'cpu_vs_gpu.png')}`")
    lines += ['', '| Model | Object | Raw GLB | Cleaned GLB | Front Render | Source |', '|---|---|---|---|---|---|']
    for key in MODELS:
        for name in names:
            entry = results[name].get(key)
            if entry is None:
                continue
            if 'glb' not in entry:
                log = entry.get('failure', {}).get('log', '-')
                lines.append(f"| {entry['label']} | {OBJECT_LABELS.get(name, name)} | - | - | - | log `{log}` |")
                continue
            front = entry['renders'][0] if entry.get('renders') else '-'
            lines.append(f"| {entry['label']} | {OBJECT_LABELS.get(name, name)} | `{entry['glb']}` | `{entry['glb_clean']}` | "
                         f"`{front}` | {entry['source']} |")
    comparisons = load(out_dir, 'cpu_vs_gpu.json')
    if comparisons:
        lines += ['', '## CPU fp32 Reference vs gfx803 (Same Script & Input)', '',
                  'No suffix: independent end-to-end CPU and GPU runs · `/check`: GPU fed CPU intermediate/settings · '
                  '`/cpu_check`: CPU fed GPU intermediate (point cloud / multiview). Distances are unit-cube normalized.', '',
                  '| Model/Object | Chamfer Mean | Same-Mesh Resample (Floor) | Chamfer p95 | Parts CPU / GPU | Faces CPU / GPU |',
                  '|---|---:|---:|---:|---:|---:|']
        for pair, r in comparisons.items():
            lines.append(f"| {pair} | {r['chamfer_mean']:.4f} | {r['chamfer_floor']:.4f} | {r['chamfer_p95']:.4f} | "
                         f"{r['cpu_raw']['components']} / {r['gpu_raw']['components']} | "
                         f"{r['cpu_raw']['faces']:,} / {r['gpu_raw']['faces']:,} |")
    path = os.environ.get('REPORT_PATH', os.path.join(out_dir, 'COMPARISON.md'))  # a preview elsewhere
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(path, len(lines), 'lines')


if __name__ == '__main__':
    command, *arguments = sys.argv[1:]
    {'clean': clean, 'metrics': metrics, 'cpugpu': cpugpu, 'cpugpu_all': cpugpu_all, 'check': check,
     'report': report}[command](*arguments)
