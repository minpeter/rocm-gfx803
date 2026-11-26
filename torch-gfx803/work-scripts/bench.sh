#!/usr/bin/env bash
# lane rx570-all-models: Idol GEMM/attention microbenchmark, with and without the sgemm shim (a few minutes of GPU).
cd ~/torch-gfx803 || exit 1
O=work/out-rx570am/bench; mkdir -p $O/logs
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
b=/sys/class/drm/card0/device; calm=0
while [ $calm -lt 3 ]; do
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep 20
done
echo "=== $(date -u +%T) bench start" >> $O/logs/queue7.log
timeout -k 30 1200 scripts/rocm-chroot 10 env PYTHONPATH=$PWD .venv/bin/python work/out-rx570am/gemm_attn_bench.py shim > $O/shim.json 2> $O/logs/shim.err
echo "=== $(date -u +%T) bench shim done rc=$?" >> $O/logs/queue7.log
timeout -k 30 1200 scripts/rocm-chroot 10 env LD_PRELOAD= PYTHONPATH=$PWD .venv/bin/python work/out-rx570am/gemm_attn_bench.py noshim > $O/noshim.json 2> $O/logs/noshim.err
echo "=== $(date -u +%T) bench noshim done rc=$?" >> $O/logs/queue7.log
