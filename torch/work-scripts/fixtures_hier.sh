#!/usr/bin/env bash
# lane rx570-all-models, lead-approved option (2): ONE three-object batch of Hunyuan shape with HUNYUAN_VOLUME=hierarchical
# (task-owned float-query copy of volume_decoders.py), microwave toilet fridge in that order, run_hunyuan.py defaults
# (50 steps, octree 384, CPU generator seed 42 per object), the same input files as the dense baselines in
# 3d-bakeoff-rocm10 (md5 recorded). It runs AFTER this lane's already-queued work (paint-pressure, the chain3/chain4
# knobs and the chain6 CPU control), then the normal post-fault health gate, then the normal queue job. No retries.
# Runs on llm-lab from ~/torch-gfx803: bash work/out-rx570am/fixtures_hier.sh
cd ~/torch-gfx803 || exit 1
O=work/out-rx570am/fixtures-hier; mkdir -p $O/logs
log() { echo "=== $(date -u +%T) $*" >> $O/logs/queue7.log; }
for n in microwave toilet fridge; do mkdir -p $O/$n; cp -p work/out10/$n/input.png $O/$n/input.png; done
md5sum $O/*/input.png > $O/inputs.md5
{ md5sum scripts/run_hunyuan.py scripts/gpu-queue-7.sh patches/Hunyuan3D-2.1/volume_decoders.py
  sha256sum third_party/Hunyuan3D-2.1/hy3dshape/hy3dshape/models/autoencoders/volume_decoders.py; } > $O/source.txt 2>&1
log "fixtures-hier waiting for already-queued work"
until grep -q -E 'pressure done|STOP' work/out-rx570am/paint-pressure/queue7.log 2>/dev/null \
   && ! pgrep -f '^bash work/out-rx570am/chain[1-5]\.sh' > /dev/null \
   && grep -q 'hunyuan-cpu done' work/out-rx570am/hyfridge-cpu/logs/queue7.log 2>/dev/null; do sleep 60; done
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
b=/sys/class/drm/card0/device; calm=0
while [ $calm -lt 3 ]; do
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep 20
done
timeout -k 30 600 scripts/rocm-chroot 10 .venv/bin/python bakeoff/sgemm_check.py > $O/logs/health_gate.log 2>&1
if [ "$(grep -c '"ok": true' $O/logs/health_gate.log)" -lt 7 ] || grep -q '"ok": false' $O/logs/health_gate.log; then
  log "STOP: health gate failed"; exit 1
fi
log "health gate ok ($(grep -c '"ok": true' $O/logs/health_gate.log)/7)"
exec 9>&-
OUT10=$O N="microwave toilet fridge" JOB_ENV="HUNYUAN_VOLUME=hierarchical" bash scripts/gpu-queue-7.sh hunyuan
log "fixtures-hier done"
