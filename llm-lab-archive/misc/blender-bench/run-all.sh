#!/usr/bin/env bash
# Runs the Open Data benchmark configs one after another, each once the GPU is free (no other Blender running and
# under 300 MB of VRAM in use).
cd ~/blender-bench
B=~/blender-gfx803/scripts/opendata-bench.sh
export OPENDATA_LAUNCHER_DIR=~/blender-bench
vram() { echo $(( $(cat /sys/class/drm/card0/device/mem_info_vram_used) / 1048576 )); }
waitfree() { while pgrep -f "^[^ ]*/blender( |$)" > /dev/null || [ "$(vram)" -gt 300 ]; do sleep 60; done; }
log() { echo "$(date -Is) $*" >> run-all.log; }
for cfg in "$@"; do
  name=${cfg%%|*}; envs=${cfg#*|}; tag=${name%% *}
  log "waiting for GPU ($name)"; waitfree
  log "start $name: $envs (vram $(vram) MB)"
  env $envs "$B" -n 2 -o ~/blender-bench/res-$tag > res-$tag.out 2>&1; log "end $name exit $?"
done
log ALLDONE
