#!/usr/bin/env bash
# lane rx570-all-models: ONE guarded Hunyuan3D-2.1 shape A/B on the character, dense (A) vs hierarchical (B) volume
# decoding, in the fixed order A1 B1 B2 A2 (evidence/hunyuan_ab_proposal.md). PREPARED FOR REVIEW: not synced, not
# approved. Every run uses the same pinned runner, task-owned decoder copy, input and settings; only HUNYUAN_VOLUME
# differs. Each run is its own process under guard_job, after guard_prior, the idle gate and a fresh health gate.
# A nonzero or faulted run stops the sequence; there is no retry, and a second invocation is refused because the
# output root exists.
# Usage: bash work/out-rx570am/hunyuan_ab_run.sh
cd ~/torch-gfx803 || exit 1
. work/out-rx570am/gpu_guard.sh
L=hunyuan-ab
R=work/out-rx570am; O=$R/$L
ORDER="A1 B1 B2 A2"
IN=$R/character/input.png
others() {
  pgrep -f '^bash work/out-rx570am/(fixtures_hier[0-9]*|triposr_objects_current|triposg_kvcache_ab_v2|trellis_diag|trellis_replay|trellis_upref|trellis_upref_replay|triposg_indexput_run|triposg_indexput_fix_run|triposg_hier9_b_run)\.sh' > /dev/null \
    && { echo "another lane launcher is running"; return 0; }
  return 1
}
if [ -L "$R" ] || [ ! -d "$R" ] || [ ! -O "$R" ] || [ -e "$O" ] || [ -L "$O" ]; then
  echo "$(date -u +%FT%TZ) $L refused: $O already exists or $R is not an owned directory" >&2; exit 2
fi
mkdir "$O" || { echo "$(date -u +%FT%TZ) $L refused: mkdir $O failed" >&2; exit 2; }
mkdir $O/logs
b=/sys/class/drm/card0/device
log() { echo "=== $(date -u +%T) $* vram=$(cat $b/mem_info_vram_used) busy=$(cat $b/gpu_busy_percent)" >> $O/logs/queue7.log; }
pin() { [ "$(md5sum < "$1" | cut -c1-32)" = "$2" ] || { log "$L NOT run: $1 md5 is not ${2:0:8}"; exit 1; }; }
pin scripts/run_hunyuan.py 19d4b4890d8cf769da5bc348db0d1d54
pin patches/Hunyuan3D-2.1/volume_decoders.py ebe988c15e481b7aa044593a37df68d2
pin $IN 52a15ae20390173f64ff5462eaaf95b5
for r in $ORDER; do mkdir -p $O/$r/character $O/logs/$r; cp -p $IN $O/$r/character/input.png; done
{ echo "executed $(date -u +%FT%TZ), order $ORDER"
  md5sum scripts/run_hunyuan.py patches/Hunyuan3D-2.1/volume_decoders.py $IN $R/gpu_guard.sh $R/hunyuan_ab_run.sh scripts/rocm-chroot
  sha256sum third_party/Hunyuan3D-2.1/hy3dshape/hy3dshape/models/autoencoders/volume_decoders.py
  stat -c '%n %s %Y' weights/Hunyuan3D-2.1/hunyuan3d-dit-v2-1/model.fp16.ckpt weights/Hunyuan3D-2.1/hunyuan3d-vae-v2-1/model.fp16.ckpt
} > $O/source.txt 2>&1
why=$(others) && { log "$L NOT run: $why"; exit 1; }
why=$(guard_prior) || { log "$L NOT run: $why"; exit 1; }
exec 9> work/out10/logs/gpu-queue-7.lock
flock 9
for r in $ORDER; do
  why=$(guard_prior) || { log "$L NOT run at $r: $why"; exit 1; }
  why=$(others) && { log "$L NOT run at $r: $why"; exit 1; }
  calm=0
  while [ $calm -lt 3 ]; do
    if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] \
       && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
    sleep 20
  done
  guard_health $O/logs/$r $L-$r || { log "$L NOT run at $r: health gate failed (logs/$r/health_gate.log, ledger)"; exit 1; }
  why=$(guard_prior) || { log "$L NOT run at $r: $why"; exit 1; }
  case $r in A*) vol=(-u HUNYUAN_VOLUME) ;; *) vol=(HUNYUAN_VOLUME=hierarchical) ;; esac
  CMD=(timeout -k 60 7200 scripts/rocm-chroot 10 env "${vol[@]}" GFX803_SDPA_BUDGET_MB=64 .venv7/bin/python
       scripts/run_hunyuan.py shape "$O/$r" character)
  echo "$r command: ${CMD[*]}" >> $O/source.txt
  log "$r health gate ok ($(grep -c '"ok": true' $O/logs/$r/health_gate.log)/7), start"
  cat $b/mem_info_vram_used > $O/logs/$r/peak_vram_bytes
  ( while [ ! -f $O/logs/$r/.stop ]; do v=$(cat $b/mem_info_vram_used); [ "$v" -gt "$(cat $O/logs/$r/peak_vram_bytes)" ] \
      && echo "$v" > $O/logs/$r/peak_vram_bytes; sleep 1; done ) &
  sampler=$!
  guard_job $L-$r "${CMD[@]}" > $O/logs/$r/hunyuan.log 2>&1
  rc=$?
  touch $O/logs/$r/.stop; wait $sampler
  sync
  log "$r done rc=$rc peak_vram_bytes=$(cat $O/logs/$r/peak_vram_bytes)"
  [ "$rc" = 0 ] || { log "$L stopped after $r rc=$rc"; exit "$rc"; }
done
log "$L done rc=0"
exit 0
