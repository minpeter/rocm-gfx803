#!/usr/bin/env bash
# After run_idol.py and run_triposr.py: meshes from the splats on llm-lab's GPU, then (on this workstation) identical
# Blender renders, metrics and the comparison sheet in $OUT.
set -euo pipefail
OUT=${OUT:-$HOME/.dori/out/3d-bakeoff}
NAMES=${NAMES:-"microwave toilet fridge"}
here="$(cd "$(dirname "$0")/.." && pwd)"
R="~/blender-gfx803/scripts/rocm10-chroot env PYTHONPATH=/home/<USER>/torch-gfx803:/home/<USER>/torch-gfx803/third_party/idol-sdk:/home/<USER>/torch-gfx803/third_party/TripoSR"
for n in $NAMES; do
  ssh llm-lab "cd ~/torch-gfx803 && $R .venv/bin/python -u scripts/splat2mesh.py work/out/$n/splat.ply work/out/$n" 2>&1 \
    | grep -E "^\{|Error" || true
done
mkdir -p "$OUT"
rsync -a --exclude 'tsdf_small.glb' llm-lab:torch-gfx803/work/out/ "$OUT/"
for n in $NAMES; do
  mkdir -p "$OUT/$n/renders"
  python3 "$here/bakeoff/view_json.py" idol "$OUT/$n/camera.json" "$OUT/$n/renders/idol_view.json" >/dev/null
  python3 "$here/bakeoff/view_json.py" triposr "$OUT/$n/renders/triposr_view.json" >/dev/null
  for mesh in idol_tsdf idol_poisson triposr; do
    view=idol_view.json; [ $mesh = triposr ] && view=triposr_view.json
    [ -f "$OUT/$n/renders/${mesh}_270.png" ] && [ "$OUT/$n/renders/${mesh}_270.png" -nt "$OUT/$n/$mesh.glb" ] && continue
    blender -b --factory-startup --python "$here/bakeoff/render_turntable.py" -- "$OUT/$n/$mesh.glb" \
      "$OUT/$n/renders/$mesh" "$OUT/$n/renders/$view" > "$OUT/$n/renders/${mesh}_blender.log" 2>&1
  done
done
uv run -q --with trimesh --with numpy --with pillow --with scipy python "$here/bakeoff/metrics.py" "$OUT" $NAMES
uv run -q --with pillow python "$here/bakeoff/compare_sheet.py" "$OUT" microwave:"전자레인지 (9227)" toilet:"변기 (9895)" fridge:"검은 수납장/미니 냉장고 (9314)"
echo FINISH_DONE
