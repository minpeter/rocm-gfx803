#!/usr/bin/env python3
import json
import os
import sys
import time

ROUTE = (2048, 2048)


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


def main(out_dir, names):
    sys.path.insert(0, os.path.join(os.getcwd(), 'bakeoff'))
    import paint_boundary_run as pbr
    path = os.path.join(os.path.abspath(out_dir), names[0], 'paint_probe6_route.json')
    record = {'route_resolution': list(ROUTE), 'harness': pbr.__file__, 'started': clocks(), 'routed': [],
              'passed_through': 0}

    def save():
        with open(path, 'w') as f:
            json.dump(record, f, indent=1)

    install(pbr.mesh_render.MeshRender, record, save)
    save()
    pbr.main(out_dir, names)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
