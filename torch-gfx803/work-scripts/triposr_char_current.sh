#!/usr/bin/env bash
# lane rx570-all-models (lead-approved): the one missing current-source run, TripoSR on the character (run_triposr.py
# changed at 10:22; the character output is from 09:12; chain4's line lacked OUT10 and its character part failed in
# work/out10). Runs only after the existing queue and baseline gates (chain6 CPU control, the fixture batch, the HIP
# logging probe), through the fail-closed guard with OUT10 explicit; records the executed runner/input hashes. The
# 09:12 output is kept. No other model is rerun.
cd ~/torch-gfx803 || exit 1
q7() {  # lane rx570-all-models guard: run a queue job only with OUT10 set inside this lane's output root
  case "${OUT10:-}" in
    work/out-rx570am|work/out-rx570am/*) bash scripts/gpu-queue-7.sh "$@" ;;
    *) echo "refusing gpu-queue-7.sh $*: OUT10='${OUT10:-<unset>}' is outside work/out-rx570am" >&2; return 2 ;;
  esac
}
O=work/out-rx570am; L=$O/triposr-char-current; mkdir -p $L
until grep -q 'hunyuan-cpu done' $O/hyfridge-cpu/logs/queue7.log 2>/dev/null \
   && grep -q -E 'fixtures-hier done|STOP' $O/fixtures-hier/logs/queue7.log 2>/dev/null \
   && grep -q -E 'paint-probe5 (done|NOT run)|STOP' $O/paint-probe5/logs/queue7.log 2>/dev/null \
   && ! pgrep -f '^bash work/out-rx570am/(chain6|fixtures_hier|paint_probe5)\.sh' > /dev/null; do sleep 60; done
cp -p $O/character/triposr.glb $O/character/triposr_runner_0912.glb
cp -p $O/character/triposr_timing.json $O/character/triposr_runner_0912_timing.json 2>/dev/null
{ echo "executed $(date -u +%FT%TZ)"; sha256sum scripts/run_triposr.py scripts/gpu-queue-7.sh $O/character/input.png; } > $L/source.txt
echo "=== $(date -u +%T) triposr-char-current start" >> $L/queue.out
OUT10=$O N=character q7 triposr >> $L/queue.out 2>&1
rc=$?
sha256sum $O/character/triposr.glb $O/character/triposr_timing.json >> $L/source.txt 2>&1
cp -p $O/logs/triposr.log $L/triposr.log 2>/dev/null
echo "=== $(date -u +%T) triposr-char-current done rc=$rc" >> $L/queue.out
