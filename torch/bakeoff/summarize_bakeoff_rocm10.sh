#!/usr/bin/env bash
# ROCm 10.1 bake-off summary, after the GPU runs (scripts/gpu-queue-7.sh): collect every model's GLB,
# apply uniform floater cleanup, render identical Blender clay turntables (4 angles) of the cleaned meshes,
# compute metrics.json (with bakeoff/rocm10.py's 72-view silhouette IoU), and build comparison sheets in OUT_DIR.
#   bash bakeoff/summarize_bakeoff_rocm10.sh  FRONT_<mesh>=<azimuth> overrides a model's front azimuth (Blender z-up frame)
#   COLLECT=0 skips the copies (re-render/re-measure what is already in OUT_DIR)
set -euo pipefail
OUT_DIR="${OUT_DIR:-./out}"
WORK_DIR="${WORK_DIR:-$HOME/torch-work}"
REMOTE_HOST="${REMOTE_HOST:-}"
SRC_PREFIX="${REMOTE_HOST:+${REMOTE_HOST}:}${WORK_DIR}"
NAMES="${NAMES:-microwave toilet fridge}"
EARLIER_DIR="${EARLIER_DIR:-./out-earlier}"
RUNS_DIR="${RUNS_DIR:-${SRC_PREFIX}/out10}"
HUNYUAN_REGEN="${HUNYUAN_REGEN:-${SRC_PREFIX}/hyfix/regen}"
EARLIER_RUNS="${EARLIER_RUNS:-${SRC_PREFIX}/out}"
here="$(cd "$(dirname "$0")/.." && pwd)"
py() { uv run -q --with trimesh --with numpy --with pillow --with scipy python "$@"; }
front() {  # front azimuth of a model's canonical frame after glTF import (camera direction from the object)
  local v="FRONT_$1"; [ -n "${!v:-}" ] && { echo "${!v}"; return; }
  echo "${DEFAULT_FRONT:--90}"
}
view_json() {  # rewrites the view file only when it changes, so unchanged renders stay newer than it
  local folder=$1 mesh=$2 view="$1/renders/${2}_view.json" new
  new=$(mktemp)
  case $mesh in
    idol_tsdf) python3 "$here/bakeoff/view_json.py" idol "$folder/camera.json" "$new" >/dev/null ;;
    triposr) python3 "$here/bakeoff/view_json.py" triposr "$new" >/dev/null ;;
    *) echo "{\"azimuth_deg\": $(front "$mesh"), \"elevation_deg\": 0, \"distance\": 3.0, \"fov_deg\": 40}" > "$new" ;;
  esac
  if cmp -s "$new" "$view"; then rm -f "$new"; else mv "$new" "$view"; fi
  echo "$view"
}
render() {
  local folder=$1 threads=${BLENDER_THREADS:-12}
  mkdir -p "$folder/renders"
  for clean in "$folder"/*_clean.glb; do
    [ -f "$clean" ] || continue
    local mesh; mesh=$(basename "$clean" _clean.glb)
    local view; view=$(view_json "$folder" "$mesh")
    if ! { [ -f "$folder/renders/${mesh}_270.png" ] && [ "$folder/renders/${mesh}_270.png" -nt "$clean" ] \
           && [ "$folder/renders/${mesh}_270.png" -nt "$view" ]; }; then
      blender -b --factory-startup -t "$threads" --python "$here/bakeoff/render_turntable.py" -- "$clean" \
        "$folder/renders/$mesh" "$view" > "$folder/renders/${mesh}_blender.log" 2>&1
    fi
  done
}
for n in $NAMES; do
  mkdir -p "$OUT_DIR/$n/renders"
  if [ "${COLLECT:-1}" = 1 ]; then
    [ -f "$EARLIER_DIR/$n/input.png" ] && cp -p "$EARLIER_DIR/$n/input.png" "$OUT_DIR/$n/input.png"
    rsync -a --include='*/' --include='*.glb' --include='*_timing.json' --include='*_input.png' --include='*_mv.png' \
      --include='*_points.ply' --exclude='*' "$RUNS_DIR/$n/" "$OUT_DIR/$n/" 2>/dev/null || true
    rsync -a "$HUNYUAN_REGEN/$n/hunyuan_shape.glb" "$HUNYUAN_REGEN/$n/hunyuan_timing.json" "$OUT_DIR/$n/" 2>/dev/null || true
    for f in idol_tsdf.glb idol_timing.json splat2mesh_timing.json camera.json trellis_vulkan.glb \
             trellis_vulkan_timing.json; do
      [ -f "$EARLIER_DIR/$n/$f" ] && cp -p "$EARLIER_DIR/$n/$f" "$OUT_DIR/$n/$f"
    done
    rsync -a "$EARLIER_RUNS/$n/trellis_vulkan.glb" "$EARLIER_RUNS/$n/trellis_vulkan_timing.json" "$OUT_DIR/$n/" \
      2>/dev/null || true
  fi
done
py "$here/bakeoff/rocm10.py" clean "$OUT_DIR" $NAMES
for n in $NAMES; do render "$OUT_DIR/$n"; done
for side in cpu_ref gpu_check cpu_check; do  # CPU fp32 references and the cross-fed stage checks
  [ -d "$OUT_DIR/$side" ] || continue
  refs=$(cd "$OUT_DIR/$side" && ls -d */ 2>/dev/null | tr -d / | tr '\n' ' ')
  # shellcheck disable=SC2086
  py "$here/bakeoff/rocm10.py" clean "$OUT_DIR/$side" $refs
  for n in $refs; do render "$OUT_DIR/$side/$n"; done
done
[ -d "$OUT_DIR/cpu_ref" ] && py "$here/bakeoff/rocm10.py" cpugpu_all "$OUT_DIR"
py "$here/bakeoff/rocm10.py" metrics "$OUT_DIR" $NAMES
py "$here/bakeoff/render_comparison_sheet_rocm10.py" "$OUT_DIR" $NAMES
echo FINISH10_DONE
