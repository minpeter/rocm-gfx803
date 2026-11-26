#!/usr/bin/env bash
# lane rx570-all-models: ONE guarded current-source TripoSR batch on the three object fixtures (microwave, toilet,
# fridge), only to establish current-source output coverage (lead delivery e2bfb16c). Not a restoration: the
# canonical work/out10 is only read (its input.png files, md5-checked), and its outputs, timings and history are not
# touched. The owner's pending decision on the 3 old timing JSONs is separate.
# Output root (fixed, task-owned, no fallback): work/out-rx570am/triposr-objects-current. Before anything is written,
# the root must not exist and work/out-rx570am must be a real directory this user owns. Otherwise it refuses on stderr
# and does not try another path.
# Serialized after the accepted TripoSG A/B and fixtures-hier2. Both must end "done rc=0"; any other end stops here.
# Then come tools/gpu_guard.sh's checks: prior ledger state before and under the queue lock, the idle gate, a fresh
# health gate, and guard_job.
# The job is the command scripts/gpu-queue-7.sh (sha256 0fbf01c9) builds for "triposr" (lines 46 and 91), minus the
# empty JOB_ENV `env`. It runs directly under the same lock so the guard sees its rc. No retries.
# source.txt records, at execution time: the runner, chroot, queue script, guard and this launcher; the TripoSR source
# tree digest; the weight blob; the inputs; and afterwards the outputs.
cd ~/torch-gfx803 || exit 1
. work/out-rx570am/gpu_guard.sh
R=work/out-rx570am; O=$R/triposr-objects-current
if [ -L "$R" ] || [ ! -d "$R" ] || [ ! -O "$R" ] || [ -e "$O" ] || [ -L "$O" ]; then
  echo "$(date -u +%FT%TZ) triposr-objects-current refused: $O already exists or $R is not an owned directory" >&2; exit 2
fi
mkdir "$O" || { echo "$(date -u +%FT%TZ) triposr-objects-current refused: mkdir $O failed" >&2; exit 2; }
mkdir $O/logs
b=/sys/class/drm/card0/device
log() { echo "=== $(date -u +%T) $* vram=$(cat $b/mem_info_vram_used) busy=$(cat $b/gpu_busy_percent)" >> $O/logs/queue7.log; }
declare -A WANT=([microwave]=6f66745aa6a3be3498aae8923a43e1dc [toilet]=9c7d900cddda302c50db04a35540b0d5
                 [fridge]=f22c23722bb0b4bb06e54faa90139aa6)
log "triposr-objects-current waiting for the TripoSG A/B and fixtures-hier2"
until grep -q -E 'triposg-kvcache (done|NOT run)' work/out-rx570am/triposg-kvcache/logs/queue7.log 2>/dev/null \
   && grep -q -E 'fixtures-hier2 (done|NOT run)' work/out-rx570am/fixtures-hier2/logs/queue7.log 2>/dev/null \
   && ! pgrep -f '^bash work/out-rx570am/(trellis_diag|triposg_kvcache_ab_v2|fixtures_hier2)\.sh' > /dev/null; do
  sleep 60
done
for p in triposg-kvcache:work/out-rx570am/triposg-kvcache fixtures-hier2:work/out-rx570am/fixtures-hier2; do
  end=$(grep -E "${p%%:*} (done|NOT run)" ${p#*:}/logs/queue7.log | tail -1)
  grep -q -E "${p%%:*} done rc=0( |$)" <<< "$end" || { log "triposr-objects-current NOT run: predecessor ended: $end"; exit 1; }
done
for n in microwave toilet fridge; do
  mkdir $O/$n; cp -p work/out10/$n/input.png $O/$n/input.png
  [ "$(md5sum < $O/$n/input.png | cut -c1-32)" = "${WANT[$n]}" ] \
    || { log "triposr-objects-current NOT run: $n input md5 is not ${WANT[$n]}"; exit 1; }
done
md5sum $O/*/input.png > $O/inputs.md5
W=$HOME/.cache/huggingface/hub/models--stabilityai--TripoSR/snapshots/5b521936b01fbe1890f6f9baed0254ab6351c04a
{ echo "executed $(date -u +%FT%TZ)"
  sha256sum scripts/run_triposr.py scripts/rocm-chroot scripts/gpu-queue-7.sh patches/TripoSR.patch \
    work/out-rx570am/gpu_guard.sh work/out-rx570am/triposr_objects_current.sh $O/*/input.png
  echo "tsr_py_tree_digest $(find third_party/TripoSR/tsr -name '*.py' -print0 | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-64)"
  echo "weights_blob (HF cache metadata, not a content hash computed here): $W/model.ckpt ->" \
       "$(readlink $W/model.ckpt | xargs basename) size=$(stat -L -c %s $W/model.ckpt)"; } > $O/source.txt 2>&1
why=$(guard_prior) || { log "triposr-objects-current NOT run: $why"; exit 1; }
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
why=$(guard_prior) || { log "triposr-objects-current NOT run: $why"; exit 1; }
calm=0
while [ $calm -lt 3 ]; do
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] \
     && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep 20
done
guard_health $O/logs triposr-objects-current \
  || { log "triposr-objects-current NOT run: health gate failed (see logs/health_gate.log and the ledger)"; exit 1; }
log "health gate ok ($(grep -c '"ok": true' $O/logs/health_gate.log)/7)"
log "triposr start (microwave toilet fridge)"
guard_job triposr-objects-current timeout -k 60 14400 scripts/rocm-chroot 10 env PYTHONPATH="$PWD:$PWD/third_party/TripoSR" \
  .venv/bin/python scripts/run_triposr.py $O microwave toilet fridge > $O/logs/triposr.log 2>&1
rc=$?
sync  # as gpu-queue-7.sh does after a job
sha256sum $O/*/triposr.glb $O/*/triposr_input.png $O/*/triposr_timing.json >> $O/source.txt 2>&1
log "triposr done rc=$rc"
log "triposr-objects-current done rc=$rc"
exit "$rc"
