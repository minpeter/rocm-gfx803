"""Input-camera description for render_turntable.py, in the Blender (z-up) frame the GLBs import into.

  python bakeoff/view_json.py idol <camera.json> <out.json>
  python bakeoff/view_json.py triposr <out.json>

Idol: camera.json direction is (sin yaw cos pitch, cos yaw cos pitch, sin pitch) in Idol's z-up frame, which the
exported GLBs keep. TripoSR: its condition camera sits on +x (z-up) at distance 1.9, fov 40, elevation 0; the GLB is
turned to glTF y-up (to_gradio_3d_orientation), which puts that camera on Blender +y.
"""
import json
import math
import sys

kind = sys.argv[1]
if kind == 'idol':
    camera = json.load(open(sys.argv[2]))
    yaw, pitch = camera['yaw'], camera['pitch']
    dx, dy = math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch)
    view = {'azimuth_deg': math.degrees(math.atan2(dy, dx)), 'elevation_deg': math.degrees(pitch),
            'distance': camera['radius'], 'fov_deg': camera['fov']}
    out = sys.argv[3]
else:
    view = {'azimuth_deg': 90.0, 'elevation_deg': 0.0, 'distance': 1.9, 'fov_deg': 40.0}
    out = sys.argv[2]
json.dump(view, open(out, 'w'), indent=2)
print(view)
