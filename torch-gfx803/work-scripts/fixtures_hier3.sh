#!/usr/bin/env bash
# lane rx570-all-models: ONE hierarchical microwave run on the SAME candidate decoder (patches/Hunyuan3D-2.1/volume_decoders.py
# md5 ebe988c1...), approved by the lead in delivery 3dcbfc9e. Its purpose is to close the mixed-version fixture coverage:
# the earlier hierarchical microwave ran with the pre-candidate bytes f91780fd, while the toilet and fridge ran with the
# candidate.
# Settings are those of the earlier batches: run_hunyuan.py defaults (50 steps, octree 384, CPU generator seed 42),
# HUNYUAN_VOLUME=hierarchical, and the same fixture input (md5 6f66745a..., checked against fixtures-hier/inputs.md5).
# The pattern is fixtures_hier2.sh's: tools/gpu_guard.sh prior-state check before and under the queue lock, the idle gate,
# a fresh health gate, then guard_job around the command scripts/gpu-queue-7.sh builds for "hunyuan" (its lines 38 and 91),
# run directly so the job's own rc survives. gpu-queue-7.sh exits 0 after a failed job.
# The job is bounded at 7200 s, with the queue's -k 60 teardown grace.
# Output goes to a NEW owned root (work/out-rx570am/fixtures-hier3). That root must not exist before the first write; on a
# refusal, a guard denial, a fault, or an unknown or failed predecessor this script stops, with no fallback and no retry.
cd ~/torch-gfx803 || exit 1
. work/out-rx570am/gpu_guard.sh
R=work/out-rx570am; O=$R/fixtures-hier3
if [ -L "$R" ] || [ ! -d "$R" ] || [ ! -O "$R" ] || [ -e "$O" ] || [ -L "$O" ]; then
  echo "$(date -u +%FT%TZ) fixtures-hier3 refused: $O already exists or $R is not an owned directory" >&2; exit 2
fi
mkdir "$O" || { echo "$(date -u +%FT%TZ) fixtures-hier3 refused: mkdir $O failed" >&2; exit 2; }
mkdir $O/logs
b=/sys/class/drm/card0/device
log() { echo "=== $(date -u +%T) $* vram=$(cat $b/mem_info_vram_used) busy=$(cat $b/gpu_busy_percent)" >> $O/logs/queue7.log; }
CAND=ebe988c15e481b7aa044593a37df68d2
log "fixtures-hier3 waiting for the TripoSR object batch"
until grep -q -E 'triposr-objects-current (done|NOT run)' $R/triposr-objects-current/logs/queue7.log 2>/dev/null \
   && ! pgrep -f '^bash work/out-rx570am/(trellis_diag|triposg_kvcache_ab_v2|fixtures_hier2|triposr_objects_current)\.sh' > /dev/null; do
  sleep 60
done
end=$(grep -E 'triposr-objects-current (done|NOT run)' $R/triposr-objects-current/logs/queue7.log | tail -1)
grep -q -E 'triposr-objects-current done rc=0( |$)' <<< "$end" || { log "fixtures-hier3 NOT run: predecessor ended: $end"; exit 1; }
[ "$(md5sum < patches/Hunyuan3D-2.1/volume_decoders.py | cut -c1-32)" = $CAND ] \
  || { log "fixtures-hier3 NOT run: patches/Hunyuan3D-2.1/volume_decoders.py is not the candidate"; exit 1; }
mkdir $O/microwave; cp -p work/out10/microwave/input.png $O/microwave/input.png
want=$(grep " $R/fixtures-hier/microwave/input.png\$" $R/fixtures-hier/inputs.md5 | cut -c1-32)
[ -n "$want" ] && [ "$(md5sum < $O/microwave/input.png | cut -c1-32)" = "$want" ] \
  || { log "fixtures-hier3 NOT run: microwave input differs from the earlier batches'"; exit 1; }
md5sum $O/*/input.png > $O/inputs.md5
{ echo "executed $(date -u +%FT%TZ)"
  md5sum scripts/run_hunyuan.py scripts/gpu-queue-7.sh patches/Hunyuan3D-2.1/volume_decoders.py \
    work/out-rx570am/gpu_guard.sh work/out-rx570am/fixtures_hier3.sh
  sha256sum third_party/Hunyuan3D-2.1/hy3dshape/hy3dshape/models/autoencoders/volume_decoders.py; } > $O/source.txt 2>&1
why=$(guard_prior) || { log "fixtures-hier3 NOT run: $why"; exit 1; }
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
why=$(guard_prior) || { log "fixtures-hier3 NOT run: $why"; exit 1; }
calm=0
while [ $calm -lt 3 ]; do
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] \
     && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep 20
done
guard_health $O/logs fixtures-hier3 \
  || { log "fixtures-hier3 NOT run: health gate failed (see logs/health_gate.log and the ledger)"; exit 1; }
log "health gate ok ($(grep -c '"ok": true' $O/logs/health_gate.log)/7)"
log "hunyuan start (microwave)"
guard_job fixtures-hier3 timeout -k 60 7200 scripts/rocm-chroot 10 env HUNYUAN_VOLUME=hierarchical \
  env GFX803_SDPA_BUDGET_MB=64 .venv7/bin/python scripts/run_hunyuan.py shape $O microwave > $O/logs/hunyuan.log 2>&1
rc=$?
sync  # as gpu-queue-7.sh does after a job
log "hunyuan done rc=$rc"
log "fixtures-hier3 done rc=$rc"
exit "$rc"
