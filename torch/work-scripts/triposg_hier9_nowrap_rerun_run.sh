#!/usr/bin/env bash
cd ~/torch-gfx803 || exit 1
. work/out-rx570am/gpu_guard.sh
L=triposg-hier9-nowrap-rerun
R=work/out-rx570am; O=$R/$L
CODE=$R/triposg_hier9_nowrap_code.md5; WSHA=$R/triposg_hier9_b_weights.sha256
IU=third_party/TripoSG/triposg/inference_utils.py
IN=work/out/fridge/input.png
others() {
  pgrep -f '^bash work/out-rx570am/(fixtures_hier[0-9]*|triposr_objects_current|triposg_kvcache_ab_v2|trellis_diag|trellis_replay|trellis_upref|trellis_upref_replay|triposg_indexput_run|triposg_indexput_fix_run|triposg_hier9_b_run|hunyuan_ab_run|paint_probe6_run|triposg_b_llmlab_apply)\.sh' > /dev/null \
    && { echo "another lane launcher is running"; return 0; }
  grep -q '^EXIT=' $R/hunyuan-ab.launch.out 2>/dev/null || { echo "the Hunyuan ABBA A/B has not exited"; return 0; }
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
env | grep -q '^TRIPOSG_B_' && { log "$L NOT run: a TRIPOSG_B_ variable is set in the environment"; exit 1; }
pin $CODE f8e568383bae4e7f3177dcdf954a2458
pin $WSHA 2ed72f86d3f545db1509ffebadff32f9
pin $IU d141618246d210600c59b180836c2bdd
pin $IN f22c23722bb0b4bb06e54faa90139aa6
md5sum -c --quiet $CODE > $O/logs/code_check.log 2>&1 || { log "$L NOT run: pinned code differs (logs/code_check.log)"; exit 1; }
nice -n 19 sha256sum -c --quiet $WSHA > $O/logs/weights_check.log 2>&1 \
  || { log "$L NOT run: pinned weights differ (logs/weights_check.log)"; exit 1; }
cp $IN $O/fridge/input.png
why=$(others) && { log "$L NOT run: $why"; exit 1; }
why=$(guard_prior) || { log "$L NOT run: $why"; exit 1; }
timeout -k 30 600 scripts/rocm-chroot 10 env HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 TRIPOSG_NOWRAP_PREFLIGHT=1 \
  .venv10/bin/python -c 'import hashlib, os, sys; sys.path[:0] = [os.path.abspath("third_party/TripoSG")]; import triposg.inference_utils as m; print("PREFLIGHT", os.path.abspath(m.__file__), hashlib.md5(open(m.__file__, "rb").read()).hexdigest(), hasattr(m, "index_put_chunked"))' \
  > $O/logs/preflight_cpu.out 2>&1 || { log "$L NOT run: CPU import preflight failed (logs/preflight_cpu.out)"; exit 1; }
[ "$(grep '^PREFLIGHT ' $O/logs/preflight_cpu.out)" = "PREFLIGHT $PWD/$IU d141618246d210600c59b180836c2bdd True" ] \
  || { log "$L NOT run: the CPU import preflight did not resolve the integrated third_party file"; exit 1; }
CMD=(timeout -k 60 7200 scripts/rocm-chroot 10 env -u TRIPOSG_B_MODULE -u TRIPOSG_B_MANIFEST -u TRIPOSG_B_RECORD
     -u TRIPOSG_B_PREFLIGHT_ONLY DEVICE=cuda TRIPOSG_DECODERS=hierarchical:9 TRIPOSG_STEPS=50
     .venv10/bin/python -u -v scripts/run_triposg.py "$O" fridge)
{ echo "executed $(date -u +%FT%TZ)"
  md5sum $CODE $WSHA $IU $IN $R/gpu_guard.sh $R/triposg_hier9_nowrap_rerun_run.sh scripts/run_triposg.py scripts/rocm-chroot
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
log "run done rc=$rc peak_vram_bytes=$(cat $O/logs/peak_vram_bytes) inference_utils_md5_after=$(md5sum < $IU | cut -c1-32)"
log "$L done rc=$rc"
exit "$rc"
