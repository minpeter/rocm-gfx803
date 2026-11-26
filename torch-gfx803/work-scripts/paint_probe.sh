#!/usr/bin/env bash
# lane rx570-all-models: the real paint run with boundary records (bakeoff/paint_boundary_run.py), same flock + idle gate.
cd ~/torch-gfx803 || exit 1
O=work/out-rx570am/paint-probe; mkdir -p $O/character $O/logs
cp -p work/out-rx570am/character/hunyuan_shape.glb work/out-rx570am/character/input.png $O/character/
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
b=/sys/class/drm/card0/device; calm=0
while [ $calm -lt 3 ]; do
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep 20
done
echo "=== $(date -u +%T) paint-probe start (character) vram=$(cat $b/mem_info_vram_used)" >> $O/logs/queue7.log
timeout -k 60 5400 scripts/rocm-chroot 10 env .venv7/bin/python bakeoff/paint_boundary_run.py $O character > $O/logs/paint-probe.log 2>&1
echo "=== $(date -u +%T) paint-probe done rc=$? vram=$(cat $b/mem_info_vram_used)" >> $O/logs/queue7.log
