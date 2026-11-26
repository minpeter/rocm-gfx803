"""Model-free repro of Hunyuan3D-2.1 paint's geometry stages with checks at every raster/gather boundary
(lane rx570-all-models).

  cpu: scripts/rocm-chroot 10 env HIP_VISIBLE_DEVICES=-1 .venv7/bin/python bakeoff/paint_render_check.py cpu <out> <name>
  gpu: scripts/rocm-chroot 10 env AMD_SERIALIZE_KERNEL=3 .venv7/bin/python bakeoff/paint_render_check.py gpu <out> <name>
  (two arguments mean gpu)

Both modes run what paint runs before any model, with paint's own config (render size 2048, texture size 4096, face
shader, custom_rasterizer): MeshRender.load_mesh (the UV rasterisation at 4096) and render_normal for the 6 default
views. The cpu mode remeshes <name>/hunyuan_shape.glb and UV-wraps it with xatlas once, saving the mesh both modes use
(<name>/prc/mesh.npz), and stores every rasterizer output as the reference. Around every MeshRender.raster_rasterize
and raster_interpolate call (and the gathers of _get_normals_for_shading) the shapes, dtypes, strides and index ranges
are recorded first and checked against the arrays they index; the record is written to <name>/prc/<mode>.json
*before* the call runs, so a call that faults the GPU is still on disk. A check that fails raises before the unsafe
operation. Face ids follow custom_rasterizer's convention: 0 is background, k is face k-1. The gpu mode compares each
call's face ids with the cpu reference for the same call.
"""
import json
import os
import sys
import time
import types
from typing import Any

import numpy as np
import torch

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(here, 'scripts'))
import run_hunyuan  # noqa: E402

hy = os.path.join(here, 'third_party', 'Hunyuan3D-2.1')


class BoundaryError(RuntimeError):
    pass


def describe(name, tensor):
    return {f'{name}_shape': list(tensor.shape), f'{name}_dtype': str(tensor.dtype).replace('torch.', ''),
            f'{name}_stride': list(tensor.stride()), f'{name}_contiguous': tensor.is_contiguous(),
            f'{name}_device': str(tensor.device)}


def index_range(tensor):
    return int(tensor.min()), int(tensor.max())


def main(mode, out_dir, name):
    folder = os.path.join(os.path.abspath(out_dir), name)
    work = os.path.join(folder, 'prc')
    os.makedirs(work, exist_ok=True)
    device = 'cuda' if mode == 'gpu' else 'cpu'
    sys.modules.setdefault('bpy', types.ModuleType('bpy'))
    sys.path.insert(0, os.path.join(hy, 'hy3dpaint'))
    os.chdir(hy)
    from utils.torchvision_fix import apply_fix
    apply_fix()
    import trimesh
    from textureGenPipeline import Hunyuan3DPaintConfig
    from DifferentiableRenderer import MeshRender as mesh_render
    from utils import simplify_mesh_utils
    from utils.uvwrap_utils import mesh_uv_wrap
    config = Hunyuan3DPaintConfig(6, 512)
    report: dict[str, Any] = {'mode': mode, 'name': name, 'render_size': config.render_size, 'texture_size': config.texture_size,
              'bake_mode': config.bake_mode, 'raster_mode': config.raster_mode, 'torch': torch.__version__,
              'serialize': os.environ.get('AMD_SERIALIZE_KERNEL'), 'calls': [], 'stage': 'start'}
    tag = os.environ.get('PRC_TAG', '')
    path = os.path.join(work, f"{mode}{'-' + tag if tag else ''}.json")
    # PRC_PREFILL_GB=<n>: fill n GB of PyTorch's caching allocator with random bits and free it first, so later
    # buffers reuse non-zero memory, as in paint, where the offloaded models' blocks are reused (fresh pages are zero).
    prefill_gb = float(os.environ.get('PRC_PREFILL_GB', '0'))
    report['prefill_gb'] = prefill_gb
    if device == 'cuda' and prefill_gb:
        blocks = [torch.randint(-2**31, 2**31 - 1, (2**26,), dtype=torch.int32, device='cuda')
                  for _ in range(int(prefill_gb * 4))]
        torch.cuda.synchronize()
        del blocks
        report['cache_reserved_gb'] = round(torch.cuda.memory_reserved() / 2**30, 2)
    # PRC_PRESSURE=1: one bounded pass through the caching allocator's OOM-retry release, as seen in every faulting paint
    # run (one 384 MiB request with ~280 MB free): fill the cache with 256 MiB blocks while the device still has room for
    # another (stopping below 288 MiB free, the paint runs' own level, or at 31 blocks), free them into the cache, then
    # ask for 384 MiB, which no cached block can hold and the device cannot supply without the allocator's release.
    # Whether the retry path ran is read from the allocator's own counters, not assumed.
    def memory():
        free, total = torch.cuda.mem_get_info()
        stats = torch.cuda.memory_stats()
        return {'free': free, 'total': total, 'allocated': torch.cuda.memory_allocated(),
                'reserved': torch.cuda.memory_reserved(), 'num_alloc_retries': stats.get('num_alloc_retries'),
                'num_device_alloc': stats.get('num_device_alloc'), 'num_device_free': stats.get('num_device_free')}

    if device == 'cuda' and os.environ.get('PRC_PRESSURE') == '1':
        pressure: dict[str, Any] = {'alloc_conf': {k: os.environ.get(k) for k in ('PYTORCH_HIP_ALLOC_CONF',
                                                                                    'PYTORCH_CUDA_ALLOC_CONF')},
                                    'start': memory()}
        blocks = []
        while len(blocks) < 31 and torch.cuda.mem_get_info()[0] >= 288 * 2**20:
            blocks.append(torch.randint(-2**31, 2**31 - 1, (2**26,), dtype=torch.int32, device='cuda'))
        torch.cuda.synchronize()
        pressure.update(blocks=len(blocks), filled=memory())
        del blocks
        pressure['freed_into_cache'] = memory()
        try:
            big = torch.empty(402653184 // 4, dtype=torch.int32, device='cuda')
            torch.cuda.synchronize()
            del big
        except torch.OutOfMemoryError as error:  # the release did not make room: recorded, the case is inconclusive
            pressure['oom_after_release'] = str(error)[:300]
        pressure['after_384MiB'] = memory()
        before, after = pressure['freed_into_cache'], pressure['after_384MiB']
        pressure['retry_path_reached'] = bool((after['num_alloc_retries'] or 0) > (before['num_alloc_retries'] or 0))
        report['pressure'] = pressure

    def save():
        with open(path, 'w') as f:
            json.dump(report, f, indent=2)

    def sync():
        if device == 'cuda':
            torch.cuda.synchronize()

    calls: list[dict[str, Any]] = report['calls']
    # PRC_PRESSURE_BEFORE_VIEW=<k>: the same OOM-retry release, placed where the real paint runs had it: after the
    # load_mesh stage and views 0..k-1, right before view k (the real runs faulted in view 2, seconds after one retry).
    # Allocator counters are recorded at every call boundary of this run.
    before_view = os.environ.get('PRC_PRESSURE_BEFORE_VIEW')
    track = device == 'cuda' and before_view is not None

    def begin(record: dict[str, Any]) -> dict[str, Any]:
        record['k'] = len(calls)
        record['state'] = 'running'
        if track:
            record['memory_begin'] = memory()
        calls.append(record)
        save()
        return record

    def ended(record: dict[str, Any]):
        record['state'] = 'ok'
        if track:
            record['memory_end'] = memory()
        save()

    def inactive_blocks():
        return sorted((int(block['size']) for segment in torch.cuda.memory_snapshot() for block in segment['blocks']
                       if block['state'] == 'inactive'), reverse=True)

    def ordered_release():
        """Sized from the memory actually live, cached and free after the earlier views: cached free blocks that could
        hold a 256 MiB fill block are plugged with exactly-sized live tensors (so the fill opens new 256 MiB segments and
        nothing merges back into a block of 384 MiB or more), then just enough 256 MiB blocks are filled to leave less
        than 288 MiB free on the device, each with room to spare, and freed into the cache; the 384 MiB request can then
        be met only by the allocator's OOM-retry release. Verified from the allocator's counters; when the fill itself
        retries or the request does not go through the retry path, the run stops as inconclusive."""
        mib = 2**20
        sync()
        step: dict[str, Any] = {'placement': f'before view {before_view} (after load_mesh and the earlier views)',
                                'alloc_conf': {k: os.environ.get(k) for k in ('PYTORCH_HIP_ALLOC_CONF',
                                                                              'PYTORCH_CUDA_ALLOC_CONF')},
                                'after_earlier_views': memory()}
        inactive = inactive_blocks()
        step.update(inactive_blocks_before=inactive[:12], inactive_count_before=len(inactive))
        plugs = [torch.empty(size, dtype=torch.uint8, device='cuda') for size in inactive if size >= 256 * mib]
        sync()
        step.update(plugs=len(plugs), after_plugs=memory())
        free = torch.cuda.mem_get_info()[0]
        planned = max(0, -(-(free - 288 * mib) // (256 * mib)))
        fill = []
        while len(fill) < planned and torch.cuda.mem_get_info()[0] >= 288 * mib:
            fill.append(torch.randint(-2**31, 2**31 - 1, (2**26,), dtype=torch.int32, device='cuda'))
        sync()
        step.update(planned_blocks=int(planned), blocks=len(fill), filled=memory())
        step['fill_retries'] = step['filled']['num_alloc_retries'] - step['after_earlier_views']['num_alloc_retries']
        del fill
        step.update(freed_into_cache=memory(), inactive_blocks_after_free=inactive_blocks()[:12])
        try:
            big = torch.empty(402653184 // 4, dtype=torch.int32, device='cuda')
            sync()
            del big
        except torch.OutOfMemoryError as error:
            step['oom_after_release'] = str(error)[:300]
        step['after_384MiB'] = memory()
        del plugs
        sync()
        step['after_cleanup'] = memory()
        before, after = step['freed_into_cache'], step['after_384MiB']
        step['retry_path_reached'] = bool(after['num_alloc_retries'] > before['num_alloc_retries']
                                          and after['num_device_free'] > before['num_device_free'])
        step['verified'] = step['retry_path_reached'] and step['fill_retries'] == 0 and 'oom_after_release' not in step
        report['intervention'] = step
        save()
        if not step['verified']:
            report.update(stage='inconclusive: the intended OOM-retry release was not verified', ok=None)
            save()
            print(json.dumps({'stage': report['stage'], 'intervention': step}), flush=True)
            os._exit(4)

    def fail(record, message):
        record.update(state='assertion failed', assertion=message)
        save()
        raise BoundaryError(f"call {record['k']} {record['op']}: {message}")

    MeshRender = mesh_render.MeshRender
    rasterize, interpolate = MeshRender.raster_rasterize, MeshRender.raster_interpolate

    def checked_rasterize(self, pos, tri, resolution, ranges=None, grad_db=True):
        record = begin({'op': 'raster_rasterize', 'stage': report['stage'], 'resolution': list(resolution),
                        **describe('pos', pos), **describe('tri', tri)})
        vertices = pos.shape[-2]
        record['tri_range'] = index_range(tri)
        record['pos_finite'] = bool(torch.isfinite(pos).all())
        if record['tri_range'][0] < 0 or record['tri_range'][1] >= vertices:
            fail(record, f'triangle vertex index outside [0, {vertices})')
        save()
        started = time.time()
        rast_out, db = rasterize(self, pos, tri, resolution, ranges, grad_db)
        sync()
        record['seconds'] = round(time.time() - started, 3)
        ids, bary = rast_out[0, ..., -1], rast_out[0, ..., :-1]
        record.update(**describe('rast_out', rast_out), ids_range=index_range(ids),
                      ids_integral=bool((ids == ids.round()).all()), bary_finite=bool(torch.isfinite(bary).all()),
                      covered_px=int((ids > 0).sum()), faces=int(tri.shape[0]))
        ids_np = ids.to(torch.int64).cpu().numpy().astype(np.int32)
        reference = os.path.join(work, f"cpu_call{record['k']:02d}.npz")
        if mode == 'cpu':
            np.savez_compressed(reference, ids=ids_np, bary=bary.cpu().numpy().astype(np.float16))
        elif os.path.exists(reference):
            cpu = np.load(reference)
            record['ids_agreement_vs_cpu'] = float((cpu['ids'] == ids_np).mean())
            record['bary_max_abs_diff_vs_cpu'] = float(np.abs(cpu['bary'].astype(np.float32)
                                                              - bary.cpu().numpy()).max())
        if not record['ids_integral'] or record['ids_range'][0] < 0 or record['ids_range'][1] > record['faces']:
            fail(record, f"face ids outside [0, {record['faces']}] or not integral")
        ended(record)
        return rast_out, db

    def checked_interpolate(self, uv, rast_out, uv_idx):
        record = begin({'op': 'raster_interpolate', 'stage': report['stage'], **describe('attr', uv),
                        **describe('rast_out', rast_out), **describe('idx', uv_idx)})
        rows = uv.shape[-2]
        ids = rast_out[0, ..., -1]
        record.update(ids_range=index_range(ids), idx_range=index_range(uv_idx), faces=int(uv_idx.shape[0]))
        if record['idx_range'][0] < 0 or record['idx_range'][1] >= rows:
            fail(record, f'attribute index outside [0, {rows})')
        if record['ids_range'][0] < 0 or record['ids_range'][1] > record['faces']:
            fail(record, f"face ids outside [0, {record['faces']}]")
        save()
        out, db = interpolate(self, uv, rast_out, uv_idx)
        sync()
        record.update(out_finite=bool(torch.isfinite(out).all()))
        ended(record)
        return out, db

    normals = MeshRender._get_normals_for_shading

    def checked_normals(self, view_state, use_abs_coor=False):
        record = begin({'op': '_get_normals_for_shading', 'stage': report['stage'], 'shader': self.shader_type,
                        **describe('vtx_pos', self.vtx_pos), **describe('pos_idx', self.pos_idx)})
        record['pos_idx_range'] = index_range(self.pos_idx)
        if record['pos_idx_range'][0] < 0 or record['pos_idx_range'][1] >= self.vtx_pos.shape[0]:
            fail(record, f'pos_idx outside [0, {self.vtx_pos.shape[0]})')
        save()
        out = normals(self, view_state, use_abs_coor)
        sync()
        record.update(normal_finite=bool(torch.isfinite(out[0]).all()))
        ended(record)
        return out

    MeshRender.raster_rasterize = checked_rasterize
    MeshRender.raster_interpolate = checked_interpolate
    MeshRender._get_normals_for_shading = checked_normals
    mesh_path = os.path.join(work, 'mesh.npz')
    try:
        if mode == 'cpu':
            simplify_mesh_utils.mesh_simplify_trimesh = run_hunyuan.mesh_simplify_trimesh
            remeshed = os.path.join(work, 'remesh.obj')
            simplify_mesh_utils.remesh_mesh(os.path.join(folder, 'hunyuan_shape.glb'), remeshed)
            wrapped = mesh_uv_wrap(trimesh.load(remeshed))
            np.savez(mesh_path, vertices=wrapped.vertices, faces=wrapped.faces, uv=wrapped.visual.uv)
        # The arrays paint hands to load_mesh, stored exactly (an OBJ round trip drops the UVs without a material).
        arrays = np.load(mesh_path)
        mesh = trimesh.Trimesh(arrays['vertices'], arrays['faces'], process=False,
                               visual=trimesh.visual.TextureVisuals(uv=arrays['uv']))
        report.update(mesh=mesh_path, mesh_faces=int(len(mesh.faces)), mesh_vertices=int(len(mesh.vertices)))
        render = MeshRender(default_resolution=config.render_size, texture_size=config.texture_size,
                            bake_mode=config.bake_mode, raster_mode=config.raster_mode, device=device)
        report['stage'] = 'load_mesh'
        render.load_mesh(mesh=mesh)
        maps = []
        for view, (elev, azim) in enumerate(list(zip(config.candidate_camera_elevs, config.candidate_camera_azims))[:6]):
            if track and view == int(before_view):
                report['stage'] = f'ordered OOM-retry release before view {view}'
                ordered_release()
            report['stage'] = f'render_normal elev={elev} azim={azim}'
            maps.append(np.asarray(render.render_normal(elev, azim, use_abs_coor=True, return_type='np')))
            sync()
        np.savez_compressed(os.path.join(work, f"{mode}{'-' + tag if tag else ''}_normals.npz"), *maps)
        if mode == 'gpu' and os.path.exists(os.path.join(work, 'cpu_normals.npz')):
            cpu = np.load(os.path.join(work, 'cpu_normals.npz'))
            report['normal_max_abs_diff_vs_cpu'] = [float(np.abs(cpu[f'arr_{i}'] - m).max())
                                                    for i, m in enumerate(maps)]
        report.update(stage='done', ok=True)
    except Exception as error:  # record and leave at once: process teardown after a GPU VM fault can hang
        report.update(ok=False, error=f'{type(error).__name__}: {error}'[:800])
    save()
    print(json.dumps({'stage': report['stage'], 'ok': report['ok'], 'error': report.get('error'),
                      'calls': len(calls)}), flush=True)
    os._exit(0 if report['ok'] else 3)


if __name__ == '__main__':
    args = sys.argv[1:]
    main(*(args if args[0] in ('cpu', 'gpu') else ['gpu', *args]))
