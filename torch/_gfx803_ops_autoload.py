"""Zero-overhead lazy post-import hook for gfx803_ops.

Standalone top-level module (stdlib only) so a .pth file can install it without
importing gfx803_ops or torch at interpreter startup:
    import _gfx803_ops_autoload; _gfx803_ops_autoload.install_hook()

Non-PyTorch Python processes (pip, plain scripts) incur zero torch import cost.
When top-level `torch` or `torchvision` finishes importing, gfx803_ops registers
its HIP/CUDA dispatch workarounds (sort-backed aten::topk and torchvision::deform_conv2d)
without touching the GPU. Set GFX803_OPS_AUTOLOAD=0 to disable.
Set GFX803_SDPA_AUTOLOAD=1 (default 0) to also call gfx803_ops.install_sdpa(half=True)
automatically so F.scaled_dot_product_attention routes to the native Polaris Wave64
FlashAttention-2 HIP kernel (with chunked/math fallback) with zero model patches.
"""
import importlib
import importlib.abc
import importlib.machinery
import os
import sys

_TARGETS = frozenset({'torch', 'torchvision'})


class _PostImportLoader(importlib.abc.Loader):
    def __init__(self, wrapped, name, finder):
        self._wrapped = wrapped
        self._name = name
        self._finder = finder

    def create_module(self, spec):
        if hasattr(self._wrapped, 'create_module'):
            return self._wrapped.create_module(spec)
        return None

    def exec_module(self, module):
        self._wrapped.exec_module(module)
        self._finder._on_loaded(self._name)


def _maybe_install_sdpa(mod):
    if os.environ.get('GFX803_SDPA_AUTOLOAD', '0') == '1':
        mod.install_sdpa(half=True)


class _Gfx803PostImportFinder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._remaining = set(_TARGETS)
        self._in_find = set()

    def find_spec(self, fullname, path, target=None):
        if fullname not in self._remaining or fullname in self._in_find:
            return None
        self._in_find.add(fullname)
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None and hasattr(spec.loader, 'exec_module'):
                spec.loader = _PostImportLoader(spec.loader, fullname, self)
            return spec
        finally:
            self._in_find.discard(fullname)

    def _on_loaded(self, fullname):
        self._remaining.discard(fullname)
        if not self._remaining and self in sys.meta_path:
            sys.meta_path.remove(self)
        if os.environ.get('GFX803_OPS_AUTOLOAD', '1') == '0':
            return
        if 'torch' in sys.modules:
            mod = importlib.import_module('gfx803_ops')
            _maybe_install_sdpa(mod)
            if fullname == 'torchvision':
                mod._register_torchvision()


def install_hook():
    """Register the lazy post-import hook unless disabled via GFX803_OPS_AUTOLOAD=0."""
    if os.environ.get('GFX803_OPS_AUTOLOAD', '1') == '0':
        return
    if 'torch' in sys.modules:
        mod = importlib.import_module('gfx803_ops')
        _maybe_install_sdpa(mod)
        if 'torchvision' in sys.modules:
            mod._register_torchvision()
            return
    if not any(isinstance(f, _Gfx803PostImportFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Gfx803PostImportFinder())
