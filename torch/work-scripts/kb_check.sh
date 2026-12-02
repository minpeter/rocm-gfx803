#!/usr/bin/env bash
# lane rx570-all-models: repeated-call fp32 GEMM oracle check, shim vs no shim (process-local LD_PRELOAD only).
cd ~/torch-gfx803 || exit 1
O=work/out-rx570am/bench; mkdir -p $O/logs
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
b=/sys/class/drm/card0/device; calm=0
while [ $calm -lt 3 ]; do
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep 20
done
echo "=== $(date -u +%T) kb-check start" >> $O/logs/queue7.log
timeout -k 30 1200 scripts/rocm-chroot 10 .venv/bin/python bakeoff/kernel_bugs_check.py > $O/kb_shim.json 2> $O/logs/kb_shim.err
echo "=== $(date -u +%T) kb-check shim done rc=$?" >> $O/logs/queue7.log
timeout -k 30 1200 scripts/rocm-chroot 10 env LD_PRELOAD= .venv/bin/python bakeoff/kernel_bugs_check.py > $O/kb_noshim.json 2> $O/logs/kb_noshim.err
echo "=== $(date -u +%T) kb-check noshim done rc=$?" >> $O/logs/queue7.log
