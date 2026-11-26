#!/usr/bin/env bash
# lane rx570-all-models: ONE targeted rerun of the failed objects of the Hunyuan hierarchical fixture batch (toilet, then
# fridge) with the candidate dilation (patches/Hunyuan3D-2.1/hierarchical-max-dilate.patch, owned copy md5 ebe988c1...).
# Lead approvals: deliveries 8411df9a and 119a3a2e, after the CPU regression evidence/hier_dilate_cpu_regression.json.
# Settings are those of the failed batch (work/out-rx570am/fixtures_hier.sh): run_hunyuan.py defaults (50 steps, octree
# 384, CPU generator seed 42 per object), HUNYUAN_VOLUME=hierarchical, the same work/out10 inputs (md5 checked against
# fixtures-hier/inputs.md5). It differs from that batch in three ways:
#   - the decoder copy
#   - N="toilet fridge" (the microwave already passed)
#   - a fresh process (the failed toilet ran second, after the microwave)
# The job is the command scripts/gpu-queue-7.sh (md5 103dd161) builds for "hunyuan" (its lines 38 and 91), run here under
# the same queue lock. That script exits 0 after a failed job (its last command is the QUEUE7_DONE step), so the guard
# would not see the job's rc through it. Serialized after the TripoSG A/B, behind tools/gpu_guard.sh: prior-state check
# before and under the lock, idle gate, fresh health gate, ledger START/END/FAULT. No retries; the old outputs stay in
# fixtures-hier/.
cd ~/torch-gfx803 || exit 1
. work/out-rx570am/gpu_guard.sh
O=work/out-rx570am/fixtures-hier2; mkdir -p $O/logs
b=/sys/class/drm/card0/device
log() { echo "=== $(date -u +%T) $* vram=$(cat $b/mem_info_vram_used) busy=$(cat $b/gpu_busy_percent)" >> $O/logs/queue7.log; }
CAND=ebe988c15e481b7aa044593a37df68d2
log "fixtures-hier2 waiting for the TripoSG A/B"
until grep -q -E 'triposg-kvcache (done|NOT run)' work/out-rx570am/triposg-kvcache/logs/queue7.log 2>/dev/null \
   && ! pgrep -f '^bash work/out-rx570am/(trellis_diag|triposg_kvcache_ab_v2)\.sh' > /dev/null; do sleep 60; done
[ "$(md5sum < patches/Hunyuan3D-2.1/volume_decoders.py | cut -c1-32)" = $CAND ] \
  || { log "fixtures-hier2 NOT run: patches/Hunyuan3D-2.1/volume_decoders.py is not the candidate"; exit 1; }
for n in toilet fridge; do
  mkdir -p $O/$n; cp -p work/out10/$n/input.png $O/$n/input.png
  want=$(grep " work/out-rx570am/fixtures-hier/$n/input.png\$" work/out-rx570am/fixtures-hier/inputs.md5 | cut -c1-32)
  [ -n "$want" ] && [ "$(md5sum < $O/$n/input.png | cut -c1-32)" = "$want" ] \
    || { log "fixtures-hier2 NOT run: $n input differs from the failed batch's"; exit 1; }
done
md5sum $O/*/input.png > $O/inputs.md5
{ md5sum scripts/run_hunyuan.py scripts/gpu-queue-7.sh patches/Hunyuan3D-2.1/volume_decoders.py \
    work/out-rx570am/gpu_guard.sh work/out-rx570am/fixtures_hier2.sh
  sha256sum third_party/Hunyuan3D-2.1/hy3dshape/hy3dshape/models/autoencoders/volume_decoders.py; } > $O/source.txt 2>&1
why=$(guard_prior) || { log "fixtures-hier2 NOT run: $why"; exit 1; }
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
why=$(guard_prior) || { log "fixtures-hier2 NOT run: $why"; exit 1; }
calm=0
while [ $calm -lt 3 ]; do
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] \
     && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep 20
done
guard_health $O/logs fixtures-hier2 \
  || { log "fixtures-hier2 NOT run: health gate failed (see logs/health_gate.log and the ledger)"; exit 1; }
log "health gate ok ($(grep -c '"ok": true' $O/logs/health_gate.log)/7)"
log "hunyuan start (toilet fridge)"
guard_job fixtures-hier2 timeout -k 60 14400 scripts/rocm-chroot 10 env HUNYUAN_VOLUME=hierarchical \
  env GFX803_SDPA_BUDGET_MB=64 .venv7/bin/python scripts/run_hunyuan.py shape $O toilet fridge > $O/logs/hunyuan.log 2>&1
rc=$?
sync  # as gpu-queue-7.sh does after a job
log "hunyuan done rc=$rc"
log "fixtures-hier2 done rc=$rc"
exit "$rc"
