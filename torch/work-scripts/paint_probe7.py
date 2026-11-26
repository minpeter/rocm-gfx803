#!/usr/bin/env python3
"""paint-probe7 = tools/paint_probe6.py (every 2048x2048 rasterize routed to the CPU kernel, unchanged) plus one
construction-placement hook. Rules: evidence/paint_probe7_acceptance.md.
hy3dpaint's multiviewDiffusionNet.__init__ runs with config.device 'cpu'; afterwards config.device and the instance's device
are put back, so the multiview pipeline and DINOv2 are built on the CPU and reach the card only through
scripts/run_hunyuan.py's per-stage moves. The hook is installed by a one-shot import hook on utils.multiview_utils (or
directly, if that module is already imported) so every import-time setup in run_hunyuan.paint keeps its order.
Writes <out>/<name>/paint_probe7_route.json (as probe6) and <out>/<name>/paint_probe7_construction.json.
"""
import importlib.abc
import importlib.util
import json
import os
import sys
import time

ROUTE = (2048, 2048)
TARGET_MODULE = 'utils.multiview_utils'


def clocks():
    return {'wall': time.time(), 'boottime': time.clock_gettime(time.CLOCK_BOOTTIME), 'monotonic': time.monotonic()}


def should_route(pos, resolution):
    return bool(getattr(pos, 'is_cuda', False)) and tuple(int(x) for x in resolution) == ROUTE


def install(mesh_render_cls, record, save):
    import torch
    original = mesh_render_cls.raster_rasterize

    def routed(self, pos, tri, resolution, ranges=None, grad_db=True):
        if not should_route(pos, resolution):
            record['passed_through'] += 1
            save()
            return original(self, pos, tri, resolution, ranges, grad_db)
        entry = {'n': len(record['routed']), 'resolution': [int(x) for x in resolution], 'start': clocks()}
        rast_out, db = original(self, pos.cpu(), tri.cpu(), resolution, ranges, grad_db)
        rast_out = rast_out.to(pos.device)
        if isinstance(db, torch.Tensor):
            db = db.to(pos.device)
        entry['end'] = clocks()
        record['routed'].append(entry)
        save()
        return rast_out, db

    mesh_render_cls.raster_rasterize = routed
    return original


def allocator_state():
    import torch
    stats = torch.cuda.memory_stats()
    return {'allocated': torch.cuda.memory_allocated(), 'reserved': torch.cuda.memory_reserved(),
            'num_alloc_retries': stats.get('num_alloc_retries'), 'num_ooms': stats.get('num_ooms')}


def place_on_cpu(module, record, save):
    cls = module.multiviewDiffusionNet
    original = cls.__init__

    def init_on_cpu(self, config):
        device = config.device
        config.device = 'cpu'
        try:
            original(self, config)
        finally:
            config.device = device
        self.device = device
        dino = getattr(self, 'dino_v2', None)
        record.update({'placed': True, 'restored_device': str(device), 'pipeline_device': str(self.pipeline.device),
                       'dino_device': None if dino is None else str(next(dino.parameters()).device),
                       'clock': clocks(), 'allocator': allocator_state()})
        save()
    cls.__init__ = init_on_cpu
    record['hooked'] = clocks()
    save()


class PlacementFinder(importlib.abc.MetaPathFinder):
    def __init__(self, record, save):
        self.record, self.save = record, save

    def find_spec(self, fullname, path, target=None):
        if fullname != TARGET_MODULE:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        if spec is None or spec.loader is None:
            return spec
        loader = spec.loader
        exec_module = loader.exec_module
        record, save = self.record, self.save

        def exec_and_place(module):
            exec_module(module)
            place_on_cpu(module, record, save)
        loader.exec_module = exec_and_place
        return spec


def main(out_dir, names):
    sys.path.insert(0, os.path.join(os.getcwd(), 'bakeoff'))
    import paint_boundary_run as pbr
    folder = os.path.join(os.path.abspath(out_dir), names[0])
    path = os.path.join(folder, 'paint_probe7_route.json')
    place_path = os.path.join(folder, 'paint_probe7_construction.json')
    record = {'route_resolution': list(ROUTE), 'harness': pbr.__file__, 'started': clocks(), 'routed': [],
              'passed_through': 0}
    placement = {'rules': 'evidence/paint_probe7_acceptance.md', 'module': TARGET_MODULE, 'placed': False, 'started': clocks()}

    def save():
        with open(path, 'w') as f:
            json.dump(record, f, indent=1)

    def save_placement():
        with open(place_path, 'w') as f:
            json.dump(placement, f, indent=1)

    install(pbr.mesh_render.MeshRender, record, save)
    if TARGET_MODULE in sys.modules:
        place_on_cpu(sys.modules[TARGET_MODULE], placement, save_placement)
    else:
        sys.meta_path.insert(0, PlacementFinder(placement, save_placement))
    save()
    save_placement()
    pbr.main(out_dir, names)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
