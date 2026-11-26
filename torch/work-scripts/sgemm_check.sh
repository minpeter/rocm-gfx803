#!/usr/bin/env bash
# lane rx570-all-models: repeated-call fp32 op check on ROCm 10.1 with and without the rocBLAS sgemm shim.
cd ~/torch-gfx803 || exit 1
O=work/out-rx570am; mkdir -p $O/bench/logs
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
b=/sys/class/drm/card0/device; calm=0
while [ $calm -lt 3 ]; do
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep 20
done
echo "=== $(date -u +%T) sgemm-check start" >> $O/bench/logs/queue7.log
timeout -k 30 600 scripts/rocm-chroot 10 .venv/bin/python bakeoff/sgemm_check.py > $O/bench/sgemm_check_shim.log 2>&1
echo "=== $(date -u +%T) sgemm-check shim done rc=$?" >> $O/bench/logs/queue7.log
timeout -k 30 600 scripts/rocm-chroot 10 env LD_PRELOAD= .venv/bin/python bakeoff/sgemm_check.py > $O/bench/sgemm_check_noshim.log 2>&1
echo "=== $(date -u +%T) sgemm-check noshim done rc=$?" >> $O/bench/logs/queue7.log
