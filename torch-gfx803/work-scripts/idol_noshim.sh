#!/usr/bin/env bash
# lane rx570-all-models: Idol character, 50 steps, seed 42, identical to chain2's run except LD_PRELOAD= (no sgemm shim
# in this process only), then splat2mesh. Records which shim (if any) is mapped into the Idol process itself.
cd ~/torch-gfx803 || exit 1
O=work/out-rx570am/idol-noshim; mkdir -p $O/character $O/logs
cp -p work/out-rx570am/character/input.png $O/character/input.png
OUT10=$O N=character JOB_ENV="LD_PRELOAD=" bash scripts/gpu-queue-7.sh idol splat2mesh &
q=$!
until p=$(pgrep -f "run_idol.py splat .* $O" | head -1) && [ -n "$p" ]; do kill -0 $q 2>/dev/null || break; sleep 10; done
if [ -n "$p" ]; then
  sleep 20
  { echo "pid $p $(date -u +%T)"; tr '\0' ' ' < /proc/$p/cmdline | cut -c1-300; echo; grep -c sgemm_shim /proc/$p/maps | sed 's/^/sgemm_shim mappings: /'; grep -m1 'librocblas' /proc/$p/maps | awk '{print "rocblas:", $NF}'; } > $O/logs/shim_identity.txt 2>&1
fi
wait $q
