"""Optional switches inside surface_shader_prepare_closures (kernel/integrator/surface_shader.h) for fault hunting.

-DGFX803_NO_MNEE_READ drops the MNEE path-state read from the glossy-filter condition; -DGFX803_NO_BLUR skips the
bsdf_blur() calls. Without the defines the code is unchanged. Usage: python3 probe_closures.py <cycles source> [--remove]
"""
import sys
from pathlib import Path

f = Path(sys.argv[1]) / 'kernel/integrator/surface_shader.h'
s = f.read_text()
TAG = '/* gfx803-probe */'
s = '\n'.join(l for l in s.split('\n') if TAG not in l)
if '--remove' not in sys.argv:
    mnee = '      && !(INTEGRATOR_STATE(state, path, mnee) & PATH_MNEE_VALID)\n'
    blur = '          bsdf_blur(sc, blur_roughness);\n'
    assert s.count(mnee) == 1 and s.count(blur) == 1
    s = s.replace(mnee, f'#  ifndef GFX803_NO_MNEE_READ {TAG}\n{mnee}#  endif {TAG}\n')
    s = s.replace(blur, f'#ifndef GFX803_NO_BLUR {TAG}\n{blur}#endif {TAG}\n')
f.write_text(s)
print('closure probes', 'removed' if '--remove' in sys.argv else 'inserted', f)
