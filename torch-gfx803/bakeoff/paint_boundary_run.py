"""The real Hunyuan3D-2.1 paint run with boundary records around its rasterizer and gathers (lane rx570-all-models).

  scripts/rocm-chroot 10 env .venv7/bin/python bakeoff/paint_boundary_run.py <out_dir> <name>...
  -> <out_dir>/<name>/paint_boundary.json, plus everything scripts/run_hunyuan.py paint writes

bakeoff/paint_render_check.py ran paint's geometry stages alone (6 views at 2048, the 4096 UV pass) without a fault,
with and without kernel serialization and on reused non-zero cache memory, while the full paint run faulted in
render_normal. This runs run_hunyuan.paint itself, unchanged, with the same records: before every
MeshRender.raster_rasterize / raster_interpolate / _get_normals_for_shading call the inputs' shapes, dtypes, strides
and index ranges are checked against the arrays they index and written to disk, so the call that faults is the last
record left 'running'; after each rasterize the face ids are range-checked and compared with the CPU kernel on the same
input, and a bad output raises before anything indexes with it.
"""
import gzip
import inspect
import json
import os
import pickle
import sys
import time
import types
from typing import Any

import torch

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(here, 'scripts'))
sys.path.insert(0, os.path.join(here, 'third_party', 'Hunyuan3D-2.1', 'hy3dpaint'))
sys.modules.setdefault('bpy', types.ModuleType('bpy'))
import run_hunyuan  # noqa: E402
from DifferentiableRenderer import MeshRender as mesh_render  # noqa: E402  (the module paint() imports later)


def describe(name, tensor):
    return {f'{name}_shape': list(tensor.shape), f'{name}_dtype': str(tensor.dtype).replace('torch.', ''),
            f'{name}_stride': list(tensor.stride()), f'{name}_device': str(tensor.device)}


def span(tensor):
    return int(tensor.min()), int(tensor.max())


def clocks():
    """Same-host timing anchors: wall clock (journald) and boot time (kernel ring buffer)."""
    return {'wall': time.time(), 'boottime': time.clock_gettime(time.CLOCK_BOOTTIME), 'monotonic': time.monotonic()}


def allocator():
    stats = torch.cuda.memory_stats()
    free, total = torch.cuda.mem_get_info()
    return {'free': free, 'allocated': torch.cuda.memory_allocated(), 'reserved': torch.cuda.memory_reserved(),
            **{k: stats.get(k) for k in ('num_alloc_retries', 'num_ooms', 'num_device_alloc', 'num_device_free')}}


def layout(tensor):
    """Metadata only: a view's own byte span and its storage's base and size (numel bytes alone is not the span)."""
    size = tensor.element_size()
    extent = (sum((n - 1) * s for n, s in zip(tensor.shape, tensor.stride())) + 1) * size if tensor.numel() else 0
    storage = tensor.untyped_storage()
    return {'dtype': str(tensor.dtype).replace('torch.', ''), 'shape': list(tensor.shape), 'stride': list(tensor.stride()),
            'storage_offset': tensor.storage_offset(), 'element_size': size, 'data_ptr': tensor.data_ptr(),
            'view_span': [tensor.data_ptr(), tensor.data_ptr() + extent], 'storage_base': storage.data_ptr(),
            'storage_nbytes': storage.nbytes(), 'device': str(tensor.device)}


def main(out_dir, names):
    path = os.path.join(os.path.abspath(out_dir), names[0], 'paint_boundary.json')
    report: dict[str, Any] = {'names': names, 'serialize': os.environ.get('AMD_SERIALIZE_KERNEL'), 'calls': []}
    calls: list[dict[str, Any]] = report['calls']

    def save():
        with open(path, 'w') as f:
            json.dump(report, f, indent=2)

    # PBR_MEMORY_HISTORY=<max entries>: the allocator's own event history (no stack frames, bounded ring buffer),
    # allocator counters and clocks at every boundary, and, right before MeshRender.py's face-normal gather/scatter
    # line runs in each view, the metadata of the tensors it touches plus a snapshot written to disk first.
    history = int(os.environ.get('PBR_MEMORY_HISTORY', '0'))
    folder = os.path.dirname(path)
    if history:
        # this process's identity, so kernel fault lines can be scoped to it (the amdgpu fault line names the host pid)
        with open('/proc/self/status') as f:
            nspid = next((line.split()[1:] for line in f if line.startswith('NSpid:')), None)
        report['process'] = {'pid': os.getpid(), 'ppid': os.getppid(), 'nspid': nspid, 'uname': list(os.uname()),
                             'started': clocks()}
        torch.cuda.memory._record_memory_history(enabled='all', context=None, stacks='python', max_entries=history)
        report['memory_history'] = {'max_entries': history, 'context': None, 'stacks': 'python',
                                    'torch': torch.__version__, 'started': clocks(), 'gathers': []}

    def snapshot(tag):
        entry: dict[str, Any] = {'tag': tag, 'clocks': clocks()}
        try:
            snap = torch.cuda.memory._snapshot()
            trace = snap['device_traces'][0] if snap.get('device_traces') else []
            entry.update(segments=len(snap.get('segments', [])), trace_entries=len(trace),
                         trace_truncated=len(trace) >= history, trace_has_time_us=bool(trace) and 'time_us' in trace[0])
            name = os.path.join(folder, f'memsnap_{tag}.pickle.gz')
            with gzip.open(name, 'wb') as f:
                pickle.dump(snap, f)
            entry.update(file=name, file_bytes=os.path.getsize(name))
        except BaseException as error:  # a failing snapshot must not replace the original failure
            entry['snapshot_error'] = f'{type(error).__name__}: {error}'[:400]
        return entry

    def begin(record):
        record.update(k=len(calls), state='running', vram_allocated_gb=round(torch.cuda.memory_allocated() / 2**30, 2),
                      vram_reserved_gb=round(torch.cuda.memory_reserved() / 2**30, 2))
        if history:
            record.update(clocks=clocks(), allocator=allocator())
        calls.append(record)
        save()
        return record

    def fail(record, message):
        record.update(state='assertion failed', assertion=message)
        save()
        raise RuntimeError(f"call {record['k']} {record['op']}: {message}")

    MeshRender = mesh_render.MeshRender
    rasterize, interpolate, normals = (MeshRender.raster_rasterize, MeshRender.raster_interpolate,
                                       MeshRender._get_normals_for_shading)

    def checked_rasterize(self, pos, tri, resolution, ranges=None, grad_db=True):
        record = begin({'op': 'raster_rasterize', 'resolution': list(resolution), **describe('pos', pos),
                        **describe('tri', tri), 'tri_range': span(tri), 'pos_finite': bool(torch.isfinite(pos).all())})
        if record['tri_range'][0] < 0 or record['tri_range'][1] >= pos.shape[-2]:
            fail(record, f'triangle vertex index outside [0, {pos.shape[-2]})')
        save()
        rast_out, db = rasterize(self, pos, tri, resolution, ranges, grad_db)
        torch.cuda.synchronize()
        ids = rast_out[0, ..., -1]
        record.update(ids_range=span(ids), faces=int(tri.shape[0]), covered_px=int((ids > 0).sum()),
                      bary_finite=bool(torch.isfinite(rast_out[0, ..., :-1]).all()))
        started = time.time()
        cpu_out, _ = rasterize(self, pos.cpu(), tri.cpu(), resolution, ranges, grad_db)
        record['ids_agreement_vs_cpu'] = float((cpu_out[0, ..., -1] == ids.cpu()).float().mean())
        record['cpu_seconds'] = round(time.time() - started, 1)
        if record['ids_range'][0] < 0 or record['ids_range'][1] > record['faces']:
            fail(record, f"face ids outside [0, {record['faces']}]")
        record['state'] = 'ok'
        save()
        return rast_out, db

    def checked_interpolate(self, uv, rast_out, uv_idx):
        record = begin({'op': 'raster_interpolate', **describe('attr', uv), **describe('rast_out', rast_out),
                        **describe('idx', uv_idx), 'idx_range': span(uv_idx), 'ids_range': span(rast_out[0, ..., -1])})
        if record['idx_range'][0] < 0 or record['idx_range'][1] >= uv.shape[-2]:
            fail(record, f'attribute index outside [0, {uv.shape[-2]})')
        if record['ids_range'][0] < 0 or record['ids_range'][1] > uv_idx.shape[0]:
            fail(record, f'face ids outside [0, {uv_idx.shape[0]}]')
        save()
        out = interpolate(self, uv, rast_out, uv_idx)
        torch.cuda.synchronize()
        record.update(state='ok', out_finite=bool(torch.isfinite(out[0]).all()))
        save()
        return out

    source, first = inspect.getsourcelines(normals)
    gather_line = first + next(i for i, text in enumerate(source)
                               if 'normal.reshape(-1, 3)[tri_ids_mask.view(-1)] = face_normals' in text)

    def watch(frame, event, arg):
        """Line tracer for the original _get_normals_for_shading frame only: it reads, it never changes a value."""
        if event == 'line' and frame.f_lineno == gather_line:
            names = ('face_normals', 'tri_ids', 'tri_ids_mask', 'normal', 'rast_out', 'mesh_triangles')
            item = {'call': len(calls) - 1, 'line': gather_line, 'clocks': clocks(), 'allocator': allocator(),
                    'tensors': {n: layout(frame.f_locals[n]) for n in names
                                if isinstance(frame.f_locals.get(n), torch.Tensor)},
                    'self_tensors': {n: layout(getattr(frame.f_locals['self'], n)) for n in ('vtx_pos', 'pos_idx')}}
            item['snapshot'] = snapshot(f"call{item['call']:02d}_before_gather")
            report['memory_history']['gathers'].append(item)
            save()
        return watch

    def tracer(frame, event, arg):
        return watch if event == 'call' and frame.f_code is normals.__code__ else None

    def checked_normals(self, view_state, use_abs_coor=False):
        record = begin({'op': '_get_normals_for_shading', **describe('vtx_pos', self.vtx_pos),
                        **describe('pos_idx', self.pos_idx), 'pos_idx_range': span(self.pos_idx)})
        if record['pos_idx_range'][0] < 0 or record['pos_idx_range'][1] >= self.vtx_pos.shape[0]:
            fail(record, f'pos_idx outside [0, {self.vtx_pos.shape[0]})')
        save()
        if history:
            sys.settrace(tracer)
            try:
                out = normals(self, view_state, use_abs_coor)
            finally:
                sys.settrace(None)
        else:
            out = normals(self, view_state, use_abs_coor)
        torch.cuda.synchronize()
        record.update(state='ok', normal_finite=bool(torch.isfinite(out[0]).all()))
        save()
        return out

    MeshRender.raster_rasterize = checked_rasterize
    MeshRender.raster_interpolate = checked_interpolate
    MeshRender._get_normals_for_shading = checked_normals
    try:
        run_hunyuan.paint(out_dir, names)
        report['ok'] = True
    except BaseException as error:  # record and leave at once: process teardown after a GPU VM fault can hang
        import traceback
        report.update(ok=False, error=f'{type(error).__name__}: {error}'[:800],
                      traceback=traceback.format_exc()[-4000:])
        if history:  # the events after the last gather snapshot (the gather's own temporaries), if the host side still works
            import signal

            def overdue(signum, frame):
                raise TimeoutError('after-failure snapshot took over 120 s')
            signal.signal(signal.SIGALRM, overdue)
            signal.alarm(120)
            report['memory_history']['after_failure'] = snapshot('after_failure')
            signal.alarm(0)
    save()
    print(json.dumps({'ok': report['ok'], 'error': report.get('error'), 'calls': len(calls)}), flush=True)
    os._exit(0 if report['ok'] else 3)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
