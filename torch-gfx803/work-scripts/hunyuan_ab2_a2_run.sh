#!/usr/bin/env bash
# lane rx570-all-models: Hunyuan3D-2.1 shape A/B v2 with a CPU-reference anchor (evidence/hunyuan_ab2_acceptance.md).
# Started only by hunyuan_ab2_a2_wrap.sh. Order A1 B1 B2 A2 R:
#   A = dense (HUNYUAN_VOLUME unset), B = hierarchical (HUNYUAN_VOLUME=hierarchical, task-owned decoder copy ebe988c1),
#   both on the character at seed 42 (CPU generator), 50 steps, octree 384, GFX803_SDPA_BUDGET_MB=64;
#   R = B on the fridge at the C4 control's reduced settings (20 steps, octree 192), last.
# Nothing is created before every read-only gate passed: the output root absent, md5 pins (the guard pinned before it is
# sourced), others(), guard_prior, disk, the queue lock (flock -w LOCK_WAIT), guard_prior, others(). Per run: deadline,
# disk, guard_prior, others(), the bounded idle gate, deadline, the copied input checked, a fresh health gate 7/7,
# guard_prior, deadline, then guard_job around one fresh process. The first stop ends the sequence; there is no retry.
# Output: STEP lines, then exactly one
#   HAB2_RESULT outcome=<PASS|FAIL|INCOMPLETE|INVALID> rc=<n> reason=<token> at=<run|->
# as the last line; rc: PASS 0, FAIL = the job's rc (guard_job returns 70 on a kernel fault), INCOMPLETE 75, INVALID 65.
cd ~/torch-gfx803 || { echo "HAB2_RESULT outcome=INVALID rc=65 reason=no_repo at=-"; exit 65; }
L=hunyuan-ab2-a2
R=work/out-rx570am
O=$R/$L
ORDER="A1 B1 B2 A2 R"
LOCK=work/out10/logs/gpu-queue-7.lock
b=/sys/class/drm/card0/device
CLOCK=/proc/uptime
CHAR=$R/character/input.png
FRIDGE=$R/hyfridge-cpu/fridge/input.png
PIN_GUARD=610a96f7aa2635dea9c15cf17f3e6df2
PIN_CHROOT=cba3828de87ac1c3512df7d373135b71
PIN_SGEMM=2a7014b9a3b00e9548136deec1bddb19
PIN_RUNNER=19d4b4890d8cf769da5bc348db0d1d54
PIN_DECODER=ebe988c15e481b7aa044593a37df68d2
PIN_CHAR=52a15ae20390173f64ff5462eaaf95b5
PIN_FRIDGE=f22c23722bb0b4bb06e54faa90139aa6
BUDGET=28800
LOCK_WAIT=1800
SAMPLE=20
IDLE_MAX=90
HEALTH_NEED=630
RESERVE=300
JOB_CAP=7200
ANCHOR_CAP=3600
DISK_NEED=27917287424
CREATED=0
step() { printf 'STEP %s\n' "$1"; }
result() {
  [ "$CREATED" = 1 ] && echo "=== $(date -u +%T) RESULT outcome=$1 rc=$2 reason=$3 at=$4" >> "$O/logs/queue7.log"
  printf 'HAB2_RESULT outcome=%s rc=%s reason=%s at=%s\n' "$1" "$2" "$3" "$4"
  exit "$2"
}
now() { local up _; read -r up _ < "$CLOCK"; printf '%s\n' "${up%.*}"; }
DEADLINE=$(( $(now) + BUDGET ))
left() { printf '%s\n' "$(( DEADLINE - $(now) ))"; }
disk_ok() {
  local a
  a=$(df -B1 --output=avail "$HOME" 2>/dev/null | tail -n 1 | tr -d ' ')
  case $a in ''|*[!0-9]*) return 1 ;; esac
  [ "$a" -ge "$DISK_NEED" ]
}
if [ -L "$R" ] || [ ! -d "$R" ] || [ ! -O "$R" ] || [ -e "$O" ] || [ -L "$O" ]; then
  step "$O already exists or $R is not an owned directory"
  result INVALID 65 root_exists -
fi
while read -r f m; do
  [ "$(md5sum < "$f" 2>/dev/null | cut -c1-32)" = "$m" ] || { step "pin $f md5 is not $m"; result INVALID 65 pin -; }
done <<EOF
$R/gpu_guard.sh $PIN_GUARD
scripts/rocm-chroot $PIN_CHROOT
bakeoff/sgemm_check.py $PIN_SGEMM
scripts/run_hunyuan.py $PIN_RUNNER
patches/Hunyuan3D-2.1/volume_decoders.py $PIN_DECODER
$CHAR $PIN_CHAR
$FRIDGE $PIN_FRIDGE
EOF
step "pins ok"
# shellcheck source=/dev/null
. "$R/gpu_guard.sh"
others() {
  pgrep -f '^bash work/out-rx570am/(chain[0-9]+|fixtures_hier[0-9]*|health_gate_[a-z0-9_]+|hunyuan_ab_run|paint_probe[0-9]+(_v[0-9]+)?_run|paint_v2(_[0-9]+)*_(run|wrap)|resume_spar3d|trellis_[a-z0-9_]+|triposg_[a-z0-9_]+|triposr_[a-z0-9_]+)\.sh' > /dev/null \
    && { echo "another lane launcher is running"; return 0; }
  return 1
}
why=$(others) && { step "before the lock: $why"; result INCOMPLETE 75 not_ready -; }
why=$(guard_prior) || { step "guard_prior before the lock: $why"; result INCOMPLETE 75 ledger -; }
disk_ok || { step "llm-lab free space is below 25 GiB plus 1 GiB"; result INCOMPLETE 75 disk -; }
{ [ -f "$LOCK" ] && [ ! -L "$LOCK" ]; } || { step "the queue lock $LOCK is not an existing regular file"; result INVALID 65 lock_missing -; }
exec 9> "$LOCK"
flock -w "$LOCK_WAIT" 9 || { step "the queue lock was not free within ${LOCK_WAIT}s"; result INCOMPLETE 75 lock_wait -; }
step "lock held"
why=$(guard_prior) || { step "guard_prior under the lock: $why"; result INCOMPLETE 75 ledger -; }
why=$(others) && { step "under the lock: $why"; result INCOMPLETE 75 not_ready -; }
mkdir "$O" || { step "mkdir $O failed"; result INVALID 65 mkdir_root -; }
mkdir "$O/logs"
CREATED=1
log() { echo "=== $(date -u +%T) $* vram=$(cat "$b/mem_info_vram_used") busy=$(cat "$b/gpu_busy_percent")" >> "$O/logs/queue7.log"; }
{ echo "executed $(date -u +%FT%TZ), order $ORDER, budget ${BUDGET}s, deadline $DEADLINE (uptime s)"
  md5sum "$0" "$R/hunyuan_ab2_a2_wrap.sh" scripts/run_hunyuan.py patches/Hunyuan3D-2.1/volume_decoders.py "$R/gpu_guard.sh" \
    scripts/rocm-chroot bakeoff/sgemm_check.py "$CHAR" "$FRIDGE"
  sha256sum third_party/Hunyuan3D-2.1/hy3dshape/hy3dshape/models/autoencoders/volume_decoders.py
  stat -c '%n %s %Y' weights/Hunyuan3D-2.1/hunyuan3d-dit-v2-1/model.fp16.ckpt weights/Hunyuan3D-2.1/hunyuan3d-vae-v2-1/model.fp16.ckpt
} > "$O/source.txt" 2>&1
for r in $ORDER; do
  case $r in
    R) cap=$ANCHOR_CAP; name=fridge; src=$FRIDGE; pin=$PIN_FRIDGE
       arm=(HUNYUAN_VOLUME=hierarchical HUNYUAN_STEPS=20 HUNYUAN_OCTREE=192) ;;
    A*) cap=$JOB_CAP; name=character; src=$CHAR; pin=$PIN_CHAR; arm=(-u HUNYUAN_VOLUME) ;;
    *) cap=$JOB_CAP; name=character; src=$CHAR; pin=$PIN_CHAR; arm=(HUNYUAN_VOLUME=hierarchical) ;;
  esac
  need=$(( cap + HEALTH_NEED + RESERVE ))
  [ "$(left)" -ge "$need" ] || { log "$r NOT run: deadline"; result INCOMPLETE 75 deadline "$r"; }
  disk_ok || { log "$r NOT run: llm-lab free space is below 25 GiB plus 1 GiB"; result INCOMPLETE 75 disk "$r"; }
  why=$(guard_prior) || { log "$r NOT run: $why"; result INCOMPLETE 75 ledger "$r"; }
  why=$(others) && { log "$r NOT run: $why"; result INCOMPLETE 75 not_ready "$r"; }
  calm=0
  n=0
  while [ "$calm" -lt 3 ]; do
    n=$((n + 1))
    [ "$n" -le "$IDLE_MAX" ] || { log "$r NOT run: not idle within $IDLE_MAX samples"; result INCOMPLETE 75 idle_deadline "$r"; }
    if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat "$b/gpu_busy_percent")" -le 5 ] \
       && [ "$(cat "$b/mem_info_vram_used")" -lt 1073741824 ]; then calm=$((calm + 1)); else calm=0; fi
    sleep "$SAMPLE"
  done
  [ "$(left)" -ge "$need" ] || { log "$r NOT run: deadline after the idle gate"; result INCOMPLETE 75 deadline "$r"; }
  mkdir -p "$O/$r/$name" "$O/logs/$r"
  cp -p "$src" "$O/$r/$name/input.png"
  [ "$(md5sum < "$O/$r/$name/input.png" | cut -c1-32)" = "$pin" ] \
    || { log "$r NOT run: the copied input is not $pin"; result INVALID 65 copy_pin "$r"; }
  guard_health "$O/logs/$r" "$L-$r" || { log "$r NOT run: health gate failed (logs/$r/health_gate.log, ledger)"; result INCOMPLETE 75 health_gate "$r"; }
  why=$(guard_prior) || { log "$r NOT run: $why"; result INCOMPLETE 75 ledger "$r"; }
  [ "$(left)" -ge $(( cap + RESERVE )) ] || { log "$r NOT run: deadline after the health gate"; result INCOMPLETE 75 deadline "$r"; }
  CMD=(timeout -k 60 "$cap" scripts/rocm-chroot 10 env "${arm[@]}" GFX803_SDPA_BUDGET_MB=64 .venv7/bin/python
       scripts/run_hunyuan.py shape "$O/$r" "$name")
  echo "$r command: ${CMD[*]}" >> "$O/source.txt"
  log "$r start health=$(grep -c '"ok": true' "$O/logs/$r/health_gate.log")/7 load=$(cut -d ' ' -f 1-3 /proc/loadavg)"
  cat "$b/mem_info_vram_used" > "$O/logs/$r/peak_vram_bytes"
  ( while [ ! -f "$O/logs/$r/.stop" ]; do
      v=$(cat "$b/mem_info_vram_used")
      [ "$v" -gt "$(cat "$O/logs/$r/peak_vram_bytes")" ] && echo "$v" > "$O/logs/$r/peak_vram_bytes"
      sleep 1
    done ) &
  sampler=$!
  guard_job "$L-$r" "${CMD[@]}" > "$O/logs/$r/hunyuan.log" 2>&1
  rc=$?
  touch "$O/logs/$r/.stop"
  wait "$sampler"
  sync
  log "$r done rc=$rc peak_vram_bytes=$(cat "$O/logs/$r/peak_vram_bytes")"
  [ "$rc" = 0 ] || result FAIL "$rc" "job_rc_$rc" "$r"
done
result PASS 0 completed -
