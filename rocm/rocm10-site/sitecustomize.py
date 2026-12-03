"""Site hook used by rocm/rocm-run so upstream Schaka rootfs chroots also auto-register gfx803_ops."""
try:
    import _gfx803_ops_autoload
    _gfx803_ops_autoload.install_hook()
except Exception:
    pass
