#!/usr/bin/env bash
# lane rx570-all-models: ONE guarded TripoSG fridge run with TRIPOSG_DECODERS=hierarchical:9, using the approved
# candidate-B inference_utils injected by work/out-rx570am/run_triposg_b.py (lead delivery 71934713). PREPARED FOR
# REVIEW: not synced, not approved. scripts/run_triposg.py and third_party bytes are not modified.
# Ordinary guards on the clean ledger: pinned-byte checks, guard_prior, a CPU-only provenance preflight, the queue lock,
# guard_prior, other-launcher and TRELLIS stage-B checks, the idle gate, ONE fresh health gate, guard_prior, then
# guard_job. No exact-fault bypass and no retry. A second invocation is refused because the output root exists.
# Usage: bash work/out-rx570am/triposg_hier9_b_run.sh
cd ~/torch-gfx803 || exit 1
. work/out-rx570am/gpu_guard.sh
L=triposg-hier9-b
R=work/out-rx570am; O=$R/$L; W=$R/run_triposg_b.py; BMOD=$R/triposg-fix-B/inference_utils.py
MAN=$R/triposg_hier9_b_manifest.json; CODE=$R/triposg_hier9_b_code.md5; WSHA=$R/triposg_hier9_b_weights.sha256
IN=work/out/fridge/input.png
others() {
  pgrep -f '^bash work/out-rx570am/(fixtures_hier[0-9]*|triposr_objects_current|triposg_kvcache_ab_v2|trellis_diag|trellis_replay|triposg_indexput_run|triposg_indexput_fix_run)\.sh' > /dev/null \
    && { echo "another lane launcher is running"; return 0; }
  grep -q '^EXIT=' $R/trellis-replay.launchB.out 2>/dev/null || { echo "TRELLIS replay stage B has not exited"; return 0; }
  return 1
}
if [ -L "$R" ] || [ ! -d "$R" ] || [ ! -O "$R" ] || [ -e "$O" ] || [ -L "$O" ]; then
  echo "$(date -u +%FT%TZ) $L refused: $O already exists or $R is not an owned directory" >&2; exit 2
fi
mkdir "$O" || { echo "$(date -u +%FT%TZ) $L refused: mkdir $O failed" >&2; exit 2; }
mkdir $O/logs $O/fridge
b=/sys/class/drm/card0/device
log() { echo "=== $(date -u +%T) $* vram=$(cat $b/mem_info_vram_used) busy=$(cat $b/gpu_busy_percent)" >> $O/logs/queue7.log; }
pin() { [ "$(md5sum < "$1" | cut -c1-32)" = "$2" ] || { log "$L NOT run: $1 md5 is not ${2:0:8}"; exit 1; }; }
pin $W 86223021a3cb1283347f7ac30d6fcce8
pin $BMOD d141618246d210600c59b180836c2bdd
pin $MAN 4d871b765bf0e7241177eea43ff72491
pin $CODE e98da888f8b0f9a32fdc8947ac75ce59
pin $WSHA 2ed72f86d3f545db1509ffebadff32f9
pin $IN f22c23722bb0b4bb06e54faa90139aa6
md5sum -c --quiet $CODE > $O/logs/code_check.log 2>&1 || { log "$L NOT run: pinned code differs (logs/code_check.log)"; exit 1; }
nice -n 19 sha256sum -c --quiet $WSHA > $O/logs/weights_check.log 2>&1 \
  || { log "$L NOT run: pinned weights differ (logs/weights_check.log)"; exit 1; }
cp $IN $O/fridge/input.png
why=$(others) && { log "$L NOT run: $why"; exit 1; }
why=$(guard_prior) || { log "$L NOT run: $why"; exit 1; }
timeout -k 30 600 scripts/rocm-chroot 10 env HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 DEVICE=cpu \
  TRIPOSG_B_MODULE=$BMOD TRIPOSG_B_MANIFEST=$MAN TRIPOSG_B_RECORD=$O/logs/preflight_cpu.json TRIPOSG_B_PREFLIGHT_ONLY=1 \
  .venv10/bin/python3 -u $W $O fridge > $O/logs/preflight_cpu.out 2>&1 \
  || { log "$L NOT run: CPU provenance preflight failed (logs/preflight_cpu.out)"; exit 1; }
CMD=(timeout -k 60 7200 scripts/rocm-chroot 10 env DEVICE=cuda TRIPOSG_DECODERS=hierarchical:9 TRIPOSG_STEPS=50
     "TRIPOSG_B_MODULE=$BMOD" "TRIPOSG_B_MANIFEST=$MAN" "TRIPOSG_B_RECORD=$O/fridge/b_provenance.json"
     .venv10/bin/python -u "$W" "$O" fridge)
{ echo "executed $(date -u +%FT%TZ)"
  md5sum $W $BMOD $MAN $CODE $WSHA $IN $R/gpu_guard.sh $R/triposg_hier9_b_run.sh scripts/run_triposg.py scripts/rocm-chroot
  echo "command: ${CMD[*]}"; } > $O/source.txt 2>&1
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
why=$(guard_prior) || { log "$L NOT run: $why"; exit 1; }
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
log "run start"
guard_job $L "${CMD[@]}" > $O/logs/run.out 2> $O/logs/run.err
rc=$?
touch $O/logs/.stop; wait $sampler
log "run done rc=$rc peak_vram_bytes=$(cat $O/logs/peak_vram_bytes)"
log "$L done rc=$rc"
exit "$rc"
