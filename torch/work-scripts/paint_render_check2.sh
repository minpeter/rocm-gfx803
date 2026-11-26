#!/usr/bin/env bash
# lane rx570-all-models: paint geometry repro without kernel serialization, then with reused (garbage) cache memory.
cd ~/torch-gfx803 || exit 1
O=work/out-rx570am; mkdir -p $O/logs
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
b=/sys/class/drm/card0/device; calm=0
while [ $calm -lt 3 ]; do
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep 20
done
echo "=== $(date -u +%T) paint-render-check noser start" >> $O/logs/queue7.log
timeout -k 30 900 scripts/rocm-chroot 10 env PRC_TAG=noser .venv7/bin/python bakeoff/paint_render_check.py gpu $O character > $O/logs/paint-render-check-noser.log 2>&1
echo "=== $(date -u +%T) paint-render-check noser done rc=$?" >> $O/logs/queue7.log
sleep 30
echo "=== $(date -u +%T) paint-render-check prefill start" >> $O/logs/queue7.log
timeout -k 30 900 scripts/rocm-chroot 10 env PRC_TAG=prefill PRC_PREFILL_GB=5 .venv7/bin/python bakeoff/paint_render_check.py gpu $O character > $O/logs/paint-render-check-prefill.log 2>&1
echo "=== $(date -u +%T) paint-render-check prefill done rc=$?" >> $O/logs/queue7.log
