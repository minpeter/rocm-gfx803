#!/usr/bin/env bash
# lane rx570-all-models: the real paint run with boundary records (bakeoff/paint_boundary_run.py), same flock + idle gate.
cd ~/torch-gfx803 || exit 1
O=work/out-rx570am/paint-probe3; mkdir -p $O/character $O/logs
cp -p work/out-rx570am/character/hunyuan_shape.glb work/out-rx570am/character/input.png $O/character/
# Lead decision (a): runs only if the serialized probe (paint-probe2) finished WITHOUT reproducing the fault and its health gate passed.
P2=work/out-rx570am/paint-probe2
until grep -q -E "paint-probe2 (done|NOT run)" $P2/logs/queue7.log 2>/dev/null; do sleep 60; done
if ! grep -q "health gate ok" $P2/logs/queue7.log || ! python3 -c "import json,sys; sys.exit(0 if json.load(open('$P2/character/paint_boundary.json')).get('ok') else 1)" 2>/dev/null; then
  echo "=== $(date -u +%T) paint-probe3 NOT run: probe2 reproduced/failed or its health gate did not pass" >> $O/logs/queue7.log; exit 0
fi
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
b=/sys/class/drm/card0/device; calm=0
while [ $calm -lt 3 ]; do
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep 20
done
# Health gate after the 18:23 GPU fault: a fresh process, repeated-call GPU-vs-CPU checks (bakeoff/sgemm_check.py), no model.
timeout -k 30 600 scripts/rocm-chroot 10 .venv/bin/python bakeoff/sgemm_check.py > $O/logs/health_gate.log 2>&1
if [ "$(grep -c '"ok": true' $O/logs/health_gate.log)" -lt 7 ] || grep -q '"ok": false' $O/logs/health_gate.log; then
  echo "=== $(date -u +%T) paint-probe3 NOT run: health gate failed (see logs/health_gate.log)" >> $O/logs/queue7.log; exit 1
fi
echo "=== $(date -u +%T) health gate ok ($(grep -c '"ok": true' $O/logs/health_gate.log)/7)" >> $O/logs/queue7.log
echo "=== $(date -u +%T) paint-probe3 start (character) vram=$(cat $b/mem_info_vram_used)" >> $O/logs/queue7.log
timeout -k 60 5400 scripts/rocm-chroot 10 env PYTORCH_NO_HIP_MEMORY_CACHING=1 .venv7/bin/python bakeoff/paint_boundary_run.py $O character > $O/logs/paint-probe3.log 2>&1
echo "=== $(date -u +%T) paint-probe3 done rc=$? vram=$(cat $b/mem_info_vram_used)" >> $O/logs/queue7.log
