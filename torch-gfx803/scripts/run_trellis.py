"""TRELLIS.2-4B through trellis.cpp (GGML, q4 GGUF) on the RX 570: Vulkan (RADV) or HIP gfx803 build.

  python3 scripts/run_trellis.py <vulkan|hip> <out_dir> <name>... [-- extra trellis-cli flags]
  -> <name>/trellis_<backend>.glb, trellis_<backend>_timing.json, trellis_<backend>.log

The HIP binary is built inside the ROCm 7.14 rootfs (scripts/build-trellis-hip.sh) and so runs through
scripts/rocm-chroot 7. Peak VRAM is sampled from amdgpu sysfs (mem_info_vram_used minus the idle baseline), the
same way for both backends.
"""
import glob
import json
import os
import subprocess
import sys
import threading
import time

here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VRAM = glob.glob('/sys/class/drm/card*/device/mem_info_vram_used')[0]
MODELS = os.path.join(here, 'weights/trellis2-gguf/q4')


def vram():
    return int(open(VRAM).read())


def command(backend, image, glb, extra):
    flags = ['--models', MODELS, '--seed', '42', '-v'] + extra
    if backend == 'vulkan':
        return [os.path.join(here, 'third_party/trellis-vulkan/trellis-cli'), image, glb] + flags
    binary = os.path.join(here, 'third_party/trellis.cpp', os.environ.get('TRELLIS_HIP_BUILD', 'build-hip'), 'trellis-cli')
    return [os.path.join(here, 'scripts/rocm-chroot'), '7', binary, image, glb] + flags


def main(backend, out_dir, names, extra):
    for name in names:
        folder = os.path.join(out_dir, name)
        glb = os.path.join(folder, f'trellis_{backend}.glb')
        baseline, peak, done = vram(), [0], threading.Event()

        def watch():
            while not done.is_set():
                peak[0] = max(peak[0], vram() - baseline)
                time.sleep(0.2)
        threading.Thread(target=watch, daemon=True).start()
        started = time.time()
        with open(os.path.join(folder, f'trellis_{backend}.log'), 'w') as log:
            code = subprocess.call(command(backend, os.path.join(folder, 'input.png'), glb, extra), stdout=log,
                                   stderr=subprocess.STDOUT)
        seconds = time.time() - started
        done.set()
        timing = {'seconds': seconds, 'exit_code': code, 'peak_vram_gb': peak[0] / 2**30, 'flags': extra,
                  'baseline_vram_gb': baseline / 2**30}
        with open(os.path.join(folder, f'trellis_{backend}_timing.json'), 'w') as f:
            json.dump(timing, f, indent=2)
        print(name, timing, flush=True)


if __name__ == '__main__':
    args = sys.argv[1:]
    extra = args[args.index('--') + 1:] if '--' in args else []
    args = args[:args.index('--')] if '--' in args else args
    main(args[0], args[1], args[2:], extra)
