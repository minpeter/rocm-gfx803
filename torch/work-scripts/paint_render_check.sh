#!/usr/bin/env bash
# lane rx570-all-models: model-free repro of the paint VM fault (bakeoff/paint_render_check.py), same flock + idle gate.
cd ~/torch-gfx803 || exit 1
O=work/out-rx570am; mkdir -p $O/logs
until grep -q 'prc-cpu2 done' $O/logs/prc-cpu.log 2>/dev/null; do sleep 30; done   # the CPU reference (mesh + per-call ids) first
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
b=/sys/class/drm/card0/device; calm=0
while [ $calm -lt 3 ]; do
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep 20
done
echo "=== $(date -u +%T) paint-render-check start (character)" >> $O/logs/queue7.log
timeout -k 30 1500 scripts/rocm-chroot 10 env AMD_SERIALIZE_KERNEL=3 OMP_NUM_THREADS=8 .venv7/bin/python bakeoff/paint_render_check.py $O character > $O/logs/paint-render-check.log 2>&1
echo "=== $(date -u +%T) paint-render-check done rc=$?" >> $O/logs/queue7.log
