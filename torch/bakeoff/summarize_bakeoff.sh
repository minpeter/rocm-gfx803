#!/usr/bin/env bash
# After the GPU runs (scripts/gpu-queue-*.sh): sync outputs from WORK_DIR (optionally over SSH via REMOTE_HOST),
# then run identical Blender renders (4-angle turntable + input-view silhouette + 72-view silhouette search),
# metrics, and the comparison sheet in OUT_DIR.
#   bash bakeoff/summarize_bakeoff.sh FRONT_<mesh>=<azimuth> overrides a model's front azimuth (Blender z-up frame)
set -euo pipefail
OUT_DIR="${OUT_DIR:-./out}"
WORK_DIR="${WORK_DIR:-$HOME/torch-work}"
REMOTE_HOST="${REMOTE_HOST:-}"
SRC_PREFIX="${REMOTE_HOST:+${REMOTE_HOST}:}${WORK_DIR}"
NAMES="${NAMES:-microwave toilet fridge}"
MESHES="${MESHES:-idol_tsdf idol_poisson triposr trellis_vulkan trellis_hip triposg hunyuan_shape hunyuan}"
here="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$OUT_DIR"
rsync -a --exclude 'tsdf_small.glb' --exclude 'hunyuan_shape.glb' --exclude 'hunyuan_timing.json' --exclude '*.obj' --exclude '*.mtl' --exclude 'white_mesh_remesh*' \
  "${SRC_PREFIX}/out/" "$OUT_DIR/"
# Hunyuan3D-2.1 from the ROCm 10.1 regeneration: the ROCm 7.14 meshes in work/out are fragmented by that rootfs's
# broken layer norm (commit 35be431) and are kept only as hunyuan_shape_rocm7.glb for reference.
HUNYUAN_SRC="${HUNYUAN_SRC:-$OUT_DIR/hunyuan-fix}"   # raw (uncleaned) output, like every other model here
for n in $NAMES; do
  rsync -a "${SRC_PREFIX}/out/$n/hunyuan_shape.glb" "$OUT_DIR/$n/hunyuan_shape_rocm7.glb" 2>/dev/null || true
  rsync -a "${SRC_PREFIX}/out/$n/hunyuan_timing.json" "$OUT_DIR/$n/hunyuan_rocm7_timing.json" 2>/dev/null || true
  if [ -f "$HUNYUAN_SRC/$n/hunyuan_shape_raw.glb" ]; then
    cmp -s "$HUNYUAN_SRC/$n/hunyuan_shape_raw.glb" "$OUT_DIR/$n/hunyuan_shape.glb" || cp "$HUNYUAN_SRC/$n/hunyuan_shape_raw.glb" "$OUT_DIR/$n/hunyuan_shape.glb"
    cp "$HUNYUAN_SRC/$n/hunyuan_timing.json" "$OUT_DIR/$n/hunyuan_timing.json"
  else
    echo "no ROCm 10.1 Hunyuan mesh for $n"
  fi
done
front() {  # front azimuth of a model's canonical frame after glTF import (camera direction from the object)
  local v="FRONT_$1"; [ -n "${!v:-}" ] && { echo "${!v}"; return; }
  case $1 in trellis_*|triposg|hunyuan*) echo "${DEFAULT_FRONT:--90}" ;; esac
}
for n in $NAMES; do
  mkdir -p "$OUT_DIR/$n/renders"
  python3 "$here/bakeoff/view_json.py" idol "$OUT_DIR/$n/camera.json" "$OUT_DIR/$n/renders/idol_view.json" >/dev/null
  python3 "$here/bakeoff/view_json.py" triposr "$OUT_DIR/$n/renders/triposr_view.json" >/dev/null
  for mesh in $MESHES; do
    glb="$OUT_DIR/$n/$mesh.glb"; [ -f "$glb" ] || continue
    case $mesh in
      idol_*) view="$OUT_DIR/$n/renders/idol_view.json" ;;
      triposr) view="$OUT_DIR/$n/renders/triposr_view.json" ;;
      *) view="$OUT_DIR/$n/renders/${mesh}_view.json"
         echo "{\"azimuth_deg\": $(front "$mesh"), \"elevation_deg\": 0, \"distance\": 3.0, \"fov_deg\": 40}" > "$view" ;;
    esac
    if ! { [ -f "$OUT_DIR/$n/renders/${mesh}_270.png" ] && [ "$OUT_DIR/$n/renders/${mesh}_270.png" -nt "$view" ] \
           && [ "$OUT_DIR/$n/renders/${mesh}_270.png" -nt "$glb" ]; }; then
      blender -b --factory-startup --python "$here/bakeoff/render_turntable.py" -- "$glb" \
        "$OUT_DIR/$n/renders/$mesh" "$view" > "$OUT_DIR/$n/renders/${mesh}_blender.log" 2>&1
    fi
    search="$OUT_DIR/$n/renders/${mesh}_search"
    [ -f "$search/a345_e30.png" ] && [ "$search/a345_e30.png" -nt "$glb" ] || \
      blender -b --factory-startup --python "$here/bakeoff/search_view.py" -- "$glb" "$search" > /dev/null 2>&1
  done
done
uv run -q --with trimesh --with numpy --with pillow --with scipy python "$here/bakeoff/metrics.py" "$OUT_DIR" $NAMES
uv run -q --with pillow python "$here/bakeoff/compare_sheet.py" "$OUT_DIR" \
  microwave:"Microwave (9227)" toilet:"Toilet (9895)" fridge:"Black Cabinet / Mini Fridge (9314)"
echo FINISH_DONE
