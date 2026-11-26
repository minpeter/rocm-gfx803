"""Source fixes that let Cycles' HIP kernels compile with adaptive compilation (idempotent).

Adaptive compilation (CYCLES_HIP_ADAPTIVE_COMPILE) builds the kernels with only the features a scene uses, so code
that stock Blender only ever compiles with every feature on gets compiled with features off. Some Blender releases
break there. Each fix below matches the exact broken text and rewrites it the way a later Blender release does, and
is skipped when the text is not there (other versions, or already fixed).

- volume_event_enum (Blender 5.0): integrator/shade_volume.h declares enum VolumeIntegrateEvent inside
  #ifdef __VOLUME__, but integrator_next_kernel_after_shade_volume() (outside the guard) uses it, so every scene
  without volumes fails with "unknown type name 'VolumeIntegrateEvent'". Blender 5.2 declares the enum before the
  guard; this does the same. No code changes for scenes with volumes.
- principled_subsurf_unused (Blender 5.0): svm/closure.h, Principled BSDF without __SUBSURFACE__, marks a variable
  data_subsurf as unused that no longer exists (the node data is read into the subsurface_*_offset/_uint variables
  now), so every scene without subsurface fails with "use of undeclared identifier 'data_subsurf'". The fix marks
  those variables instead (they are only used inside the #ifdef). Blender 5.2 rewrote the code.
- volume_state_albedo (Blender 5.0 and 5.2): integrator/shade_volume.h declares VolumeIntegrateState::albedo only
  with __DENOISING_FEATURES__, but homogeneous volume sampling uses it to pick the color channel either way, so
  scenes with volumes and no denoising data fail with "no member named 'albedo' in 'VolumeIntegrateState'". The
  member is declared unconditionally, as it is in every full (non-adaptive) build, where denoising is always on.

Usage: python3 kernel_compat.py <cycles kernel source dir (…/addons_core/cycles/source)> <dst dir>
       (copies the source to <dst> and fixes the copy; tune_kernels.py calls apply() on its own copy)
"""
import shutil
import sys
from pathlib import Path

FIXES = {
    'volume_event_enum': (
        'kernel/integrator/shade_volume.h',
        '#ifdef __VOLUME__\n\n/* Events for probabilistic scattering. */\n\n'
        'enum VolumeIntegrateEvent {\n'
        '  VOLUME_PATH_SCATTERED = 0,\n  VOLUME_PATH_ATTENUATED = 1,\n  VOLUME_PATH_MISSED = 2\n};\n',
        '/* Events for probabilistic scattering. */\n\n'
        'enum VolumeIntegrateEvent {\n'
        '  VOLUME_PATH_SCATTERED = 0,\n  VOLUME_PATH_ATTENUATED = 1,\n  VOLUME_PATH_MISSED = 2\n};\n\n'
        '/* gfx803: enum moved out of #ifdef __VOLUME__ as in Blender 5.2 (scripts/kernel_compat.py) */\n'
        '#ifdef __VOLUME__\n',
    ),
    'principled_subsurf_unused': (
        'kernel/svm/closure.h',
        '#else\n      (void)data_subsurf;\n#endif\n',
        '#else\n      /* gfx803: data_subsurf no longer exists in Blender 5.0 (scripts/kernel_compat.py) */\n'
        '      (void)subsurface_method_uint;\n      (void)subsurface_radius_offset;\n'
        '      (void)subsurface_scale_offset;\n      (void)subsurface_ior_offset;\n'
        '      (void)subsurface_anisotropy_offset;\n#endif\n',
    ),
    'volume_state_albedo': (
        'kernel/integrator/shade_volume.h',
        '  PackedSpectrum emission;\n#  ifdef __DENOISING_FEATURES__\n  PackedSpectrum albedo;\n#  endif\n',
        '  PackedSpectrum emission;\n'
        '  /* gfx803: also needed without denoising (volume channel sampling, scripts/kernel_compat.py) */\n'
        '  PackedSpectrum albedo;\n',
    ),
}


def apply(dst):
    """Fix the kernel source copy in dst in place; returns the names of the fixes applied."""
    applied = []
    for name, (rel, old, new) in FIXES.items():
        f = Path(dst) / rel
        if not f.exists():
            continue
        s = f.read_text()
        if s.count(old) == 1:
            f.write_text(s.replace(old, new))
            applied.append(name)
    return applied


if __name__ == '__main__':
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    print('compat fixes:', ' '.join(apply(dst)) or 'none')
