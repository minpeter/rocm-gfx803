#!/usr/bin/env bash
# Catch the faulting GPU wave of a Cycles render with umr. Needs amdgpu loaded with vm_fault_stop=2 (the GPU halts
# on the first VM fault instead of letting the queue run on), umr built in ~/umr/build, sudo.
# Usage: scripts/catch_fault.sh <extra CYCLES_HIP_EXTRA_CFLAGS>   -> /tmp/waves-*.txt, /tmp/fault.log
set -euo pipefail
EXTRA_CFLAGS="${1:?usage: catch_fault.sh <extra-cflags>}"
here="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
UMR=(sudo -n "$HOME/umr/build/src/app/umr" -dbp "$HOME/umr/database" -g polaris10@0)
rm -f /tmp/waves-*.txt
CYCLES_HIP_EXTRA_CFLAGS="$EXTRA_CFLAGS" timeout 900 "$here/scripts/blender-gfx803" -b --factory-startup \
  --python "$here/tests/render_gpu.py" -- --device HIP --samples 2 --res 160x120 --mat emission --bounces 0 \
  --out /tmp/catch.png >/tmp/fault.log 2>&1 &
pid=$!
# Wait until the kernels are compiled / loaded (the render starts right after the device sync log line).
for i in $(seq 1 600); do
  kill -0 "$pid" 2>/dev/null || break
  if grep -q "hipshim" /tmp/fault.log; then
    out=$("${UMR[@]}" -O halt_waves,bits -wa 2>&1 || true)
    if ! grep -q "No active waves" <<<"$out"; then
      echo "$out" >"/tmp/waves-$i.txt"
      # Several snapshots of a halted GPU must agree; stop once three snapshots are captured.
      waves=(/tmp/waves-*.txt)
      if [ "${#waves[@]}" -ge 3 ]; then
        break
      fi
    fi
  fi
  sleep 1
done
"${UMR[@]}" -O resume_waves -wa >/dev/null 2>&1 || true
ls -la /tmp/waves-*.txt 2>/dev/null || true
grep -E "fault|render\]|Hang" /tmp/fault.log | cut -c1-160 || true
