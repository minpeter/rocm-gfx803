#!/usr/bin/env bash
# lane rx570-all-models: ONE model-free GPU check of TripoSG index_put fix candidate B. REVISED DRAFT FOR REVIEW (lead
# delivery 4902e023): not synced, not approved. Usage: bash work/out-rx570am/triposg_indexput_fix_run.sh
# The ledger's last state is the known failed baseline (triposg-indexput START, END rc=1, FAULT ...=12), which guard_prior
# correctly refuses. So before the lock and again under it, this launcher accepts ONLY that exact tail (every non-'#'
# ledger line from the last HEALTH PASS on, timestamps included) and refuses anything else. Then: the idle gate, ONE fresh
# guard_health for its own label (a failure records HEALTH FAIL and stops), guard_prior against that new PASS, guard_job.
# The ledger is only appended to, by gpu_guard.sh. No retries, no tracing tools, a new owned output root. It also refuses
# while a lane launcher (trellis_replay included) runs, and until TRELLIS replay stage A has exited.
cd ~/torch-gfx803 || exit 1
. work/out-rx570am/gpu_guard.sh
L=triposg-indexput-fix-B
R=work/out-rx570am; O=$R/$L; SCRIPT=$R/triposg_indexput_fix_repro.py; BMOD=$R/triposg-fix-B/inference_utils.py
KNOWN_TAIL='2026-11-06T18:33:53Z HEALTH PASS triposg-indexput ok=7 bad=0 rc=0
2026-11-06T18:33:53Z START triposg-indexput
2026-11-06T18:33:57Z END triposg-indexput rc=1
2026-11-06T18:33:57Z FAULT triposg-indexput amdgpu_kernel_fault_lines=12'
known_baseline() {
  [ -f "$GUARD_LEDGER" ] || { echo "no ledger (state unknown)"; return 1; }
  local last
  last=$(grep -n -E '^[^#].* HEALTH PASS ' "$GUARD_LEDGER" | tail -1 | cut -d: -f1)
  [ -n "$last" ] || { echo "no HEALTH PASS in the ledger (state unknown)"; return 1; }
  [ "$(tail -n +"$last" "$GUARD_LEDGER" | grep -v '^#')" = "$KNOWN_TAIL" ] \
    || { echo "ledger since the last HEALTH PASS is not the known triposg-indexput failed baseline"; return 1; }
}
others() {
  pgrep -f '^bash work/out-rx570am/(fixtures_hier[0-9]*|triposr_objects_current|triposg_kvcache_ab_v2|trellis_diag|trellis_replay|triposg_indexput_run)\.sh' > /dev/null \
    && { echo "another lane launcher is running"; return 0; }
  grep -q '^EXIT=' $R/trellis-replay.launch.out 2>/dev/null || { echo "TRELLIS replay stage A has not exited"; return 0; }
  return 1
}
if [ -L "$R" ] || [ ! -d "$R" ] || [ ! -O "$R" ] || [ -e "$O" ] || [ -L "$O" ]; then
  echo "$(date -u +%FT%TZ) $L refused: $O already exists or $R is not an owned directory" >&2; exit 2
fi
mkdir "$O" || { echo "$(date -u +%FT%TZ) $L refused: mkdir $O failed" >&2; exit 2; }
mkdir $O/logs
b=/sys/class/drm/card0/device
log() { echo "=== $(date -u +%T) $* vram=$(cat $b/mem_info_vram_used) busy=$(cat $b/gpu_busy_percent)" >> $O/logs/queue7.log; }
[ "$(md5sum < $SCRIPT | cut -c1-32)" = 779d83532c3f0aa961c0750a572eb53d ] || { log "$L NOT run: $SCRIPT md5 is not 779d8353"; exit 1; }
[ "$(md5sum < $BMOD | cut -c1-32)" = d141618246d210600c59b180836c2bdd ] || { log "$L NOT run: $BMOD md5 is not d1416182"; exit 1; }
why=$(others) && { log "$L NOT run: $why"; exit 1; }
{ echo "executed $(date -u +%FT%TZ)"
  md5sum $SCRIPT $BMOD $R/gpu_guard.sh $R/triposg_indexput_fix_run.sh scripts/rocm-chroot
  echo "stage A: $(grep '^EXIT=' $R/trellis-replay.launch.out)"
  echo "command: timeout -k 60 1800 scripts/rocm-chroot 10 .venv10/bin/python $SCRIPT B cuda $O/result.json $BMOD"; } > $O/source.txt 2>&1
why=$(known_baseline) || { log "$L NOT run: $why"; exit 1; }
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
why=$(known_baseline) || { log "$L NOT run: $why"; exit 1; }
why=$(others) && { log "$L NOT run: $why"; exit 1; }
calm=0
while [ $calm -lt 3 ]; do
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] \
     && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep 20
done
guard_health $O/logs $L || { log "$L NOT run: health gate failed (see logs/health_gate.log and the ledger)"; exit 1; }
why=$(guard_prior) || { log "$L NOT run: $why"; exit 1; }
log "health gate ok ($(grep -c '"ok": true' $O/logs/health_gate.log)/7), guard_prior ok"
cat $b/mem_info_vram_used > $O/logs/peak_vram_bytes
( while [ ! -f $O/logs/.stop ]; do v=$(cat $b/mem_info_vram_used); [ "$v" -gt "$(cat $O/logs/peak_vram_bytes)" ] && echo "$v" > $O/logs/peak_vram_bytes; sleep 1; done ) &
sampler=$!
log "repro start"
guard_job $L timeout -k 60 1800 scripts/rocm-chroot 10 .venv10/bin/python $SCRIPT B cuda $O/result.json $BMOD \
  > $O/logs/repro.out 2> $O/logs/repro.err
rc=$?
touch $O/logs/.stop; wait $sampler
log "repro done rc=$rc peak_vram_bytes=$(cat $O/logs/peak_vram_bytes)"
log "$L done rc=$rc"
exit "$rc"
