#!/usr/bin/env bash
# lane rx570-all-models: ONE model-free TripoSG index_put repro (lead GO for proposal 1, delivery dcc15dbc). It runs
# work/out-rx570am/triposg_indexput_repro.py (md5 3bb33df8...) with its own defaults (512^3 fp16 grid, 28,288,040 unique CPU
# int32 indices), under the accepted fixtures_hier3.sh pattern:
#   - tools/gpu_guard.sh prior check before and under the queue lock
#   - the idle gate, which waits and never runs alongside a foreign GPU job
#   - a fresh health gate
#   - guard_job, which preserves the job's rc
# It uses the TripoSG venv and the rocm-chroot default environment, like the failing run. Peak VRAM comes from a 1 s sysfs
# sampler outside the script, because the script's bytes are fixed. No model, no weights, no retries, no tracing tools.
# The output root must be new and owned; on a refusal or a mismatch the script stops, with no fallback.
cd ~/torch-gfx803 || exit 1
. work/out-rx570am/gpu_guard.sh
R=work/out-rx570am; O=$R/triposg-indexput; SCRIPT=$R/triposg_indexput_repro.py
if [ -L "$R" ] || [ ! -d "$R" ] || [ ! -O "$R" ] || [ -e "$O" ] || [ -L "$O" ]; then
  echo "$(date -u +%FT%TZ) triposg-indexput refused: $O already exists or $R is not an owned directory" >&2; exit 2
fi
mkdir "$O" || { echo "$(date -u +%FT%TZ) triposg-indexput refused: mkdir $O failed" >&2; exit 2; }
mkdir $O/logs
b=/sys/class/drm/card0/device
log() { echo "=== $(date -u +%T) $* vram=$(cat $b/mem_info_vram_used) busy=$(cat $b/gpu_busy_percent)" >> $O/logs/queue7.log; }
[ "$(md5sum < $SCRIPT | cut -c1-32)" = 3bb33df86d0f131a50ece24a70f1e65b ] \
  || { log "triposg-indexput NOT run: $SCRIPT md5 is not 3bb33df8"; exit 1; }
if pgrep -f '^bash work/out-rx570am/(fixtures_hier[0-9]*|triposr_objects_current|triposg_kvcache_ab_v2|trellis_diag)\.sh' > /dev/null; then
  log "triposg-indexput NOT run: another lane launcher is running"; exit 1
fi
{ echo "executed $(date -u +%FT%TZ)"
  md5sum $SCRIPT work/out-rx570am/gpu_guard.sh work/out-rx570am/triposg_indexput_run.sh scripts/rocm-chroot
  echo "command: timeout -k 60 1800 scripts/rocm-chroot 10 .venv10/bin/python $SCRIPT cuda $O/result.json"; } > $O/source.txt 2>&1
why=$(guard_prior) || { log "triposg-indexput NOT run: $why"; exit 1; }
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
why=$(guard_prior) || { log "triposg-indexput NOT run: $why"; exit 1; }
calm=0
while [ $calm -lt 3 ]; do
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] \
     && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep 20
done
guard_health $O/logs triposg-indexput \
  || { log "triposg-indexput NOT run: health gate failed (see logs/health_gate.log and the ledger)"; exit 1; }
log "health gate ok ($(grep -c '"ok": true' $O/logs/health_gate.log)/7)"
cat $b/mem_info_vram_used > $O/logs/peak_vram_bytes
( while [ ! -f $O/logs/.stop ]; do v=$(cat $b/mem_info_vram_used); [ "$v" -gt "$(cat $O/logs/peak_vram_bytes)" ] && echo "$v" > $O/logs/peak_vram_bytes; sleep 1; done ) &
sampler=$!
log "repro start"
guard_job triposg-indexput timeout -k 60 1800 scripts/rocm-chroot 10 .venv10/bin/python $SCRIPT cuda $O/result.json \
  > $O/logs/repro.out 2> $O/logs/repro.err
rc=$?
touch $O/logs/.stop; wait $sampler
log "repro done rc=$rc peak_vram_bytes=$(cat $O/logs/peak_vram_bytes)"
log "triposg-indexput done rc=$rc"
exit "$rc"
