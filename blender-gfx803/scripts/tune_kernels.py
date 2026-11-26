"""Copy Cycles' kernel source and give every GPU kernel its own launch bounds (idempotent).

Stock Cycles declares every kernel with ccl_gpu_kernel(GPU_KERNEL_BLOCK_NUM_THREADS, GPU_KERNEL_MAX_REGISTERS), i.e.
__launch_bounds__(1024, 1): on GCN that is 16 waves per CU, 4 per SIMD, so every kernel gets at most 64 VGPRs.
The copy declares kernel <name> with __launch_bounds__(GPU_KT_<name>, GPU_KW_<name>), defaulting to the stock values,
so single kernels can be retuned with -D in CYCLES_HIP_EXTRA_CFLAGS. In HIP the second argument is the minimum
number of waves per SIMD (EU), not CUDA's minimum blocks: GPU_KW_x=6 caps kernel x at 40 VGPRs (256 / 6) for more
waves in flight; GPU_KT_x=512 lifts the cap to 128 VGPRs. The host reads each kernel's block size back from the
compiled code object (hipModuleOccupancyMaxPotentialBlockSize, clamped by the shim), so nothing else changes.
Cycles compiles its kernels from $CYCLES_KERNEL_PATH: point it at <dst> (scripts/blender-gfx803 does this).
Usage: python3 tune_kernels.py <cycles kernel source dir (…/addons_core/cycles/source)> <dst dir>
"""
import re
import shutil
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(src, dst)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kernel_compat  # noqa: E402

print('compat fixes:', ' '.join(kernel_compat.apply(dst)) or 'none')

k = dst / 'kernel/device/gpu/kernel.h'
s = k.read_text()
pat = re.compile(r'ccl_gpu_kernel\(GPU_KERNEL_BLOCK_NUM_THREADS, GPU_KERNEL_MAX_REGISTERS\)(\s*\\?\s*)'
                 r'ccl_gpu_kernel_signature\((\w+)')
names = []


def sub(m):
    name = m[2]
    if name.startswith('##') or not name.isidentifier():
        return m[0]
    names.append(name)
    return f'ccl_gpu_kernel_tuned(GPU_KT_{name}, GPU_KW_{name}){m[1]}ccl_gpu_kernel_signature({name}'


s = pat.sub(sub, s)
defaults = ''.join(f'#ifndef GPU_KT_{n}\n#  define GPU_KT_{n} GPU_KERNEL_BLOCK_NUM_THREADS\n#endif\n'
                   f'#ifndef GPU_KW_{n}\n#  define GPU_KW_{n} GPU_KW_STOCK\n#endif\n' for n in names)
defaults = ('#define GPU_KW_STOCK (GPU_MULTIPRESSOR_MAX_REGISTERS / '
            '(GPU_KERNEL_BLOCK_NUM_THREADS * GPU_KERNEL_MAX_REGISTERS))\n'
            '#define ccl_gpu_kernel_tuned(threads, waves) extern "C" __global__ void __launch_bounds__(threads, waves)\n'
            + defaults)
k.write_text(f'/* gfx803: per-kernel launch bounds (blender-gfx803/scripts/tune_kernels.py) */\n{defaults}\n{s}')
print(f'{len(names)} kernels tunable in {k}')

# Inlining: Cycles keeps many device functions out of line (ccl_device_noinline), and a kernel that calls one pays
# for the call (every live register is saved to scratch around it) and is held to the callee's register budget no
# matter what its launch bounds say. Each noinline function becomes CCL_GFX803_NOINLINE_<group> (group = header path,
# e.g. bvh_traversal, svm_image), which -DGPU_INLINE_<group> turns into ccl_device_forceinline.
# Big plain ccl_device / ccl_device_inline functions that the inliner leaves out of line get the same switch by name
# (FORCE: group -> header, declaration start; every matching declaration in that header).
FORCE = {
    'integrator_surface': ('integrator/shade_surface.h', 'ccl_device int integrate_surface(KernelGlobals kg,'),
    'bsdf_sample': ('integrator/surface_shader.h', 'ccl_device int surface_shader_bsdf_sample_closure(KernelGlobals kg,'),
    'bsdf_eval_mis': ('integrator/surface_shader.h',
                      'ccl_device_inline float _surface_shader_bsdf_eval_mis(KernelGlobals kg,'),
    'microfacet_albedo': ('closure/bsdf_microfacet.h',
                          'ccl_device Spectrum bsdf_microfacet_estimate_albedo(KernelGlobals kg,'),
    'light_tree_pdf': ('light/tree.h', 'ccl_device float light_tree_pdf(KernelGlobals kg,'),
}
groups = {}
for h in sorted((dst / 'kernel').rglob('*.h')):
    rel = h.relative_to(dst / 'kernel')
    if rel.parts[:2] == ('device', 'hip'):
        continue
    g = '_'.join(rel.with_suffix('').parts)
    txt = h.read_text()
    new = re.sub(r'^(\s*)ccl_device_noinline\b(?!_)', rf'\1CCL_GFX803_NOINLINE_{g}', txt, flags=re.M)
    for fg, (fpath, orig) in FORCE.items():
        if rel.as_posix() == fpath:
            assert new.count(orig) >= 1, orig
            attr = orig.split()[0]
            new = new.replace(orig, f'CCL_GFX803_INLINE_{fg}' + orig[len(attr):])
    if new != txt:
        groups[g] = new.count(f'CCL_GFX803_NOINLINE_{g}')
        h.write_text(new)
macros = ''.join(f'#ifdef GPU_INLINE_{g}\n#  define CCL_GFX803_NOINLINE_{g} ccl_device_forceinline\n#else\n'
                 f'#  define CCL_GFX803_NOINLINE_{g} ccl_device_noinline\n#endif\n' for g in groups)
for fg, (_, orig) in FORCE.items():
    macros += (f'#ifdef GPU_INLINE_{fg}\n#  define CCL_GFX803_INLINE_{fg} ccl_device_forceinline\n'
               f'#else\n#  define CCL_GFX803_INLINE_{fg} {orig.split()[0]}\n#endif\n')
c = dst / 'kernel/device/hip/compat.h'
anchor = '#define ccl_device_noinline __device__ __noinline__\n'
cs = c.read_text()
assert cs.count(anchor) == 1
c.write_text(cs.replace(anchor, anchor + '/* gfx803: per-group inlining (tune_kernels.py) */\n' + macros))
print('inline groups:', ' '.join(f'{g}({n})' for g, n in groups.items()))
