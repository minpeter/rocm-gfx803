#!/usr/bin/env bash
# lane rx570-all-models: hierarchical volume decoding boundary check (bakeoff/hier_decode_check.py), same flock + idle gate.
cd ~/torch-gfx803 || exit 1
O=work/out-rx570am/hier-check; mkdir -p $O/character $O/logs
cp -p work/out-rx570am/character/input.png $O/character/input.png
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
b=/sys/class/drm/card0/device; calm=0
while [ $calm -lt 3 ]; do
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep 20
done
echo "=== $(date -u +%T) hier-check start (character)" >> $O/logs/queue7.log
timeout -k 30 2400 scripts/rocm-chroot 10 env HUNYUAN_STEPS=5 GFX803_SDPA_BUDGET_MB=64 .venv7/bin/python bakeoff/hier_decode_check.py $O character > $O/logs/hier-check.log 2>&1
echo "=== $(date -u +%T) hier-check done rc=$?" >> $O/logs/queue7.log
