#!/usr/bin/env python3
"""Run scripts/run_triposg.py unchanged, with the approved candidate-B inference_utils injected from an owned path.

    TRIPOSG_B_MODULE=<B inference_utils.py> TRIPOSG_B_MANIFEST=<manifest.json> TRIPOSG_B_RECORD=<record.json>
    [TRIPOSG_B_PREFLIGHT_ONLY=1] python3 run_triposg_b.py <out_dir> <name>...     (cwd: the torch-gfx803 root)

Before anything is imported from triposg, the B file must match the manifest's sha256, every pinned code file its md5,
and every weight file the size and mtime recorded when it was hashed. The B module is then registered as
triposg.inference_utils, and the runner's own imports are executed. The preflight fails with exit 2 unless every
triposg module resolves to a pinned file (inference_utils to the B file), each namespace package spans exactly the
pinned directory, and both the runner's and the pipeline's extract functions are the B module's. The record is written
before the runner starts and again after it returns.
"""
import hashlib
import importlib
import importlib.util
import json
import os
import runpy
import sys
from types import ModuleType
from typing import Any, NoReturn

ROOT = os.path.realpath(os.environ.get('TRIPOSG_B_ROOT', os.getcwd()))
TP = os.path.join(ROOT, 'third_party/TripoSG')
RUNNER = os.path.join(ROOT, 'scripts/run_triposg.py')
RUNNER_IMPORTS = ('gfx803_ops', 'image_process', 'triposg.models.attention_processor', 'triposg.pipelines.pipeline_triposg',
                  'triposg.models.autoencoders.autoencoder_kl_triposg', 'triposg.models.transformers.triposg_transformer',
                  'triposg.schedulers.scheduling_rectified_flow')
TRACKED = ('triposg', 'gfx803_ops', 'image_process')


def fail(message: str) -> NoReturn:
    print(f'PROVENANCE FAIL: {message}', file=sys.stderr, flush=True)
    raise SystemExit(2)


def digest(path, algo):
    h = hashlib.new(algo)
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def tracked(name):
    return any(name == t or name.startswith(t + '.') for t in TRACKED)


def write(path, record):
    with open(path + '.tmp', 'w') as f:
        json.dump(record, f, indent=1)
    os.replace(path + '.tmp', path)


def preflight(b_path: str, manifest: dict[str, Any]) -> tuple[dict[str, Any], ModuleType]:
    if any(tracked(name) for name in sys.modules):
        fail(f'already imported before injection: {sorted(n for n in sys.modules if tracked(n))}')
    if digest(b_path, 'sha256') != manifest['b_module_sha256']:
        fail(f'{b_path} sha256 is not the approved B module {manifest["b_module_sha256"][:16]}')
    code = manifest['code_md5']
    for rel, md5 in code.items():
        if digest(os.path.join(ROOT, rel), 'md5') != md5:
            fail(f'{rel} md5 differs from the manifest')
    if os.path.realpath(os.path.join(ROOT, 'weights/TripoSG')) != manifest['weights_realpath']:
        fail(f'weights/TripoSG resolves to {os.path.realpath(os.path.join(ROOT, "weights/TripoSG"))}')
    for rel, w in manifest['weights'].items():
        st = os.stat(os.path.join(ROOT, rel))
        if (st.st_size, int(st.st_mtime)) != (w['size'], w['mtime']):
            fail(f'{rel} size/mtime differ from the hashed manifest')
    sys.path[:0] = [TP, os.path.join(TP, 'scripts'), ROOT]
    sys.path.insert(0, os.path.dirname(RUNNER))
    import triposg
    spec = importlib.util.spec_from_file_location('triposg.inference_utils', b_path)
    if spec is None or spec.loader is None:
        fail(f'cannot load {b_path}')
    b = importlib.util.module_from_spec(spec)
    sys.modules['triposg.inference_utils'] = b
    spec.loader.exec_module(b)
    setattr(triposg, 'inference_utils', b)
    for name in RUNNER_IMPORTS:
        importlib.import_module(name)
    ns = {}
    exec('from triposg.inference_utils import flash_extract_geometry, hierarchical_extract_geometry', ns)
    pipeline = sys.modules['triposg.pipelines.pipeline_triposg']
    checks = {
        'runner_import_hierarchical_is_b': ns['hierarchical_extract_geometry'] is b.hierarchical_extract_geometry,
        'runner_import_flash_is_b': ns['flash_extract_geometry'] is b.flash_extract_geometry,
        'pipeline_hierarchical_is_b': getattr(pipeline, 'hierarchical_extract_geometry', None) is b.hierarchical_extract_geometry,
        'pipeline_flash_is_b': getattr(pipeline, 'flash_extract_geometry', None) is b.flash_extract_geometry,
    }
    if not all(checks.values()):
        fail(f'B functions are not the ones in use: {checks}')
    modules = {}
    for name in sorted(n for n in sys.modules if tracked(n)):
        module = sys.modules[name]
        path = getattr(module, '__file__', None)
        if path is None:
            dirs = [os.path.realpath(d) for d in getattr(module, '__path__', [])]
            want = os.path.realpath(os.path.join(TP, *name.split('.')))
            if name not in manifest['namespace_packages'] or dirs != [want]:
                fail(f'{name} spans {dirs}, not exactly {want}')
            modules[name] = {'namespace': [os.path.relpath(d, ROOT) for d in dirs]}
            continue
        real = os.path.realpath(path)
        if name == 'triposg.inference_utils':
            if real != os.path.realpath(b_path):
                fail(f'triposg.inference_utils resolved to {real}')
            modules[name] = {'file': real, 'sha256': digest(real, 'sha256')}
            continue
        rel = os.path.relpath(real, ROOT)
        if rel not in code or digest(real, 'md5') != code[rel]:
            fail(f'{name} resolved to {real}, which is not a pinned file')
        modules[name] = {'file': rel, 'md5': code[rel]}
    libs = {n: getattr(sys.modules[n], '__version__', None) for n in ('torch', 'diffusers', 'transformers') if n in sys.modules}
    return {'root': ROOT, 'b_module': os.path.realpath(b_path), 'checks': checks, 'modules': modules,
            'weights_realpath': manifest['weights_realpath'], 'weights_checked': len(manifest['weights']),
            'libraries': libs, 'python': sys.executable}, b


def main(argv):
    b_path, record_path = os.environ['TRIPOSG_B_MODULE'], os.environ['TRIPOSG_B_RECORD']
    with open(os.environ['TRIPOSG_B_MANIFEST']) as f:
        manifest = json.load(f)
    record, b = preflight(b_path, manifest)
    record['preflight'] = 'pass'
    write(record_path, record)
    print(f'PROVENANCE OK: triposg.inference_utils = {record["b_module"]} ({len(record["modules"])} modules checked)',
          flush=True)
    if os.environ.get('TRIPOSG_B_PREFLIGHT_ONLY') == '1':
        return 0
    sys.argv = [RUNNER, *argv]
    try:
        runpy.run_path(RUNNER, run_name='__main__')
    finally:
        record['post_run_b_still_loaded'] = sys.modules.get('triposg.inference_utils') is b
        write(record_path, record)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
