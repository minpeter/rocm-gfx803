"""blender -b --factory-startup --python tests/list_devices.py : print the Cycles devices Blender sees per backend."""
import bpy

prefs = bpy.context.preferences.addons['cycles'].preferences
for backend in ('HIP', 'NONE'):
    try:
        prefs.compute_device_type = backend
    except TypeError:
        print(f'[devices] backend {backend} unavailable')
        continue
    prefs.refresh_devices()
    for d in prefs.devices:
        print(f'[devices] {backend}: {d.type} {d.name!r} use={d.use}')
