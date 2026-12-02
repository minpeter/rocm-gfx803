#!/usr/bin/env bash
# Re-verify torch on gfx803 for the ROCm 6.4.4 / 7.14 / 10.1 rootfs, with and without the rocBLAS sgemm shim.
# Shares the GPU with the other lanes' queue: takes work/out10/logs/gpu-queue-7.lock and waits for an idle GPU.
#   setsid nohup bash scripts/verify-stacks.sh > /dev/null 2>&1 < /dev/null &      -> work/verify/rocm<v>[_noshim].json
TORCH_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)" && cd "$TORCH_DIR" || exit 1
mkdir -p work/verify work/out10/logs
vram() { cat /sys/class/drm/card*/device/mem_info_vram_used | head -1; }
busy() { cat /sys/class/drm/card*/device/gpu_busy_percent | head -1; }
gpu_idle() { ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(busy)" -le 5 ] && [ "$(vram)" -lt 1073741824 ]; }
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
calm=0; while [ $calm -lt 3 ]; do if gpu_idle; then calm=$((calm + 1)); else calm=0; fi; sleep 20; done
echo "=== $(date +%T) start" > work/verify/verify-stacks.log
for v in 6 7 10; do
  timeout -k 30 600 scripts/rocm-chroot $v python tests/verify_torch.py > work/verify/rocm$v.json 2> work/verify/rocm$v.err
  echo "rocm$v shim rc=$?" >> work/verify/verify-stacks.log
  timeout -k 30 600 scripts/rocm-chroot $v env LD_PRELOAD= python tests/verify_torch.py > work/verify/rocm${v}_noshim.json \
    2> work/verify/rocm${v}_noshim.err
  echo "rocm$v noshim rc=$?" >> work/verify/verify-stacks.log
done
echo "=== $(date +%T) VERIFY_DONE" >> work/verify/verify-stacks.log
