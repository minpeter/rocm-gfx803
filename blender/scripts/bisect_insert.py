"""Insert early-return probes into Cycles' integrate_surface (kernel/integrator/shade_surface.h).

Compiled only when -DGFX803_STAGE=N is passed (CYCLES_HIP_EXTRA_CFLAGS); without it the source is unchanged in
behaviour. N: 1 after shader setup, 2 after shader eval, 21 after closure prep, 22 after holdout, 23 after emission,
24 after termination, 3 after passes, 4 after direct light, 5 after AO (before the BSDF bounce).
Usage: python3 bisect_insert.py <cycles source dir> [--remove]
"""
import sys
from pathlib import Path

f = Path(sys.argv[1]) / 'kernel/integrator/shade_surface.h'
s = f.read_text()
TAG = '/* gfx803-bisect */'
s = '\n'.join(l for l in s.split('\n') if TAG not in l)
if '--remove' not in sys.argv:
    def probe(n):
        # A global side effect depending on the shader results keeps the compiler from dropping the code before
        # the probe (a plain early return lets it delete the unused shader evaluation).
        return (f'#if defined(GFX803_STAGE) && GFX803_STAGE == {n} {TAG}\n'
                f'  atomic_add_and_fetch_float(render_buffer, 1e-30f * (float)(sd.num_closure + sd.flag + sd.prim) + '
                f'1e-30f * sd.closure_emission_background.x + 1e-30f * sd.closure_transparent_extinction.x); {TAG}\n'
                f'  return LABEL_NONE; {TAG}\n#endif {TAG}')
    after = [
        ('  integrate_surface_shader_setup(kg, state, &sd);\n', 1),
        ('    if (sd.flag & SD_CACHE_MISS) {\n      return LABEL_CACHE_MISS;\n    }\n', 2),
        ('      surface_shader_prepare_closures(kg, state, &sd, path_visibility);\n', 21),
        ('      if (!integrate_surface_holdout(kg, state, &sd, render_buffer)) {\n        return LABEL_NONE;\n'
         '      }\n', 22),
        ('        integrate_surface_emission(kg, state, &sd, render_buffer);\n      }\n', 23),
        ('      if (integrate_surface_terminate(state, path_flag)) {\n        return LABEL_NONE;\n      }\n', 24),
        ('    if (result == SHADER_EVAL_CACHE_MISS) {\n      return LABEL_CACHE_MISS;\n    }\n', 4),
    ]
    before = [
        ('    /* Load random number state. */\n', 3),
        ('    PROFILING_EVENT(PROFILING_SHADE_SURFACE_INDIRECT_LIGHT);\n    continue_path_label = '
         'integrate_surface_bsdf_bssrdf_bounce', 5),
    ]
    for a, n in after + before:
        assert s.count(a) == 1, (n, s.count(a))
    for a, n in after:
        s = s.replace(a, a + probe(n) + '\n')
    for a, n in before:
        s = s.replace(a, probe(n) + '\n' + a)
f.write_text(s)
print('probes', 'removed' if '--remove' in sys.argv else 'inserted', f)
