#!/usr/bin/env bash
# lane rx570-all-models: Idol CPU anchor, GPU part (evidence/idol_cpu_anchor_packet_review/README.md; the lead's decisions
# of 2026-11-11). Started only by idol_anchor_wrap.sh gpu. Order GEN MG MF:
#   GEN = one process of idol_anchor_driver.py on cuda: G4 (seed 42, every pipeline draw from the CPU generator) then F4
#         (the latent noise sign-flipped, a diagnostic only), 4 steps, the character input, no sgemm shim in that process
#         (as the queue's idol job); MG / MF = scripts/splat2mesh.py on G4 / F4 exactly as the queue's splat2mesh job.
# Nothing is created before every read-only gate passed: the output root absent, md5 pins (the guard pinned before it is
# sourced), others() (a lane launcher, or a blender process at that moment), guard_prior, disk, the queue lock
# (flock -w LOCK_WAIT), guard_prior, others(). Per job: deadline, disk, guard_prior, others(), the bounded idle gate,
# deadline, the copied inputs (GEN) or the splat (MG/MF) checked, a fresh health gate 7/7, guard_prior, deadline, then
# guard_job around one fresh process. The first stop ends the sequence; there is no retry. Output: STEP lines, then
# exactly one
#   IDOLA_RESULT outcome=<PASS|FAIL|INCOMPLETE|INVALID> rc=<n> reason=<token> at=<GEN|MG|MF|->
# as the last line; rc: PASS 0, FAIL = the job's rc (guard_job returns 70 on a kernel fault), INCOMPLETE 75, INVALID 65.
cd ~/torch-gfx803 || { echo "IDOLA_RESULT outcome=INVALID rc=65 reason=no_repo at=-"; exit 65; }
L=idol-anchor-gpu
R=work/out-rx570am
O=$R/$L
ORDER="GEN MG MF"
LOCK=work/out10/logs/gpu-queue-7.lock
b=/sys/class/drm/card0/device
CLOCK=/proc/uptime
CHAR=$R/character/input.png
PIN_GUARD=610a96f7aa2635dea9c15cf17f3e6df2
PIN_CHROOT=cba3828de87ac1c3512df7d373135b71
PIN_SGEMM=2a7014b9a3b00e9548136deec1bddb19
PIN_DRIVER=551016b196ec30f405419405969da0e7
PIN_RUNIDOL=525b4ce4e671d39e612c9048e63ed971
PIN_S2M=28dc489cec2d9972515d8c5e13f4a142
PIN_PIPE=89eba4652697b98aa9bf546692e3d17e
PIN_DEC=20cf27c62626357c9938682fa6e66978
PIN_SAMPLER=62525a7dbfd564ae785068e75fd10b98
PIN_OPS=536a2df8e5044ee182c074e8081a3edf
PIN_CHAR=52a15ae20390173f64ff5462eaaf95b5
BUDGET=14400
LOCK_WAIT=1800
SAMPLE=20
IDLE_MAX=90
HEALTH_NEED=630
RESERVE=300
GEN_CAP=3600
MESH_CAP=1800
DISK_NEED=27917287424
CREATED=0
step() { printf 'STEP %s\n' "$1"; }
result() {
  [ "$CREATED" = 1 ] && echo "=== $(date -u +%T) RESULT outcome=$1 rc=$2 reason=$3 at=$4" >> "$O/logs/queue7.log"
  printf 'IDOLA_RESULT outcome=%s rc=%s reason=%s at=%s\n' "$1" "$2" "$3" "$4"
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
$R/idol_anchor_driver.py $PIN_DRIVER
scripts/run_idol.py $PIN_RUNIDOL
scripts/splat2mesh.py $PIN_S2M
third_party/idol-sdk/idol/pipeline.py $PIN_PIPE
third_party/idol-sdk/idol/models/decoder.py $PIN_DEC
third_party/idol-sdk/idol/sampler.py $PIN_SAMPLER
gfx803_ops/__init__.py $PIN_OPS
$CHAR $PIN_CHAR
EOF
step "pins ok"
# shellcheck source=/dev/null
. "$R/gpu_guard.sh"
others() {
  pgrep -f '^bash work/out-rx570am/(chain[0-9]+|fixtures_hier[0-9]*|health_gate_[a-z0-9_]+|hunyuan_ab[0-9a-z_]*_(run|wrap)|idol_anchor_cpu_run|paint_probe[0-9]+(_v[0-9]+)?_run|paint_v2(_[0-9]+)*_(run|wrap)|resume_spar3d|trellis_[a-z0-9_]+|triposg_[a-z0-9_]+|triposr_[a-z0-9_]+)\.sh' > /dev/null \
    && { echo "another lane launcher is running"; return 0; }
  pgrep -f '(^|/)blender( |$)' > /dev/null && { echo "a blender process is running"; return 0; }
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
  md5sum "$0" "$R/idol_anchor_wrap.sh" "$R/idol_anchor_driver.py" scripts/run_idol.py scripts/splat2mesh.py \
    third_party/idol-sdk/idol/pipeline.py third_party/idol-sdk/idol/models/decoder.py third_party/idol-sdk/idol/sampler.py \
    gfx803_ops/__init__.py "$R/gpu_guard.sh" scripts/rocm-chroot bakeoff/sgemm_check.py "$CHAR"
  du -sb weights/dinov3-vith16plus
} > "$O/source.txt" 2>&1
for r in $ORDER; do
  case $r in
    GEN) cap=$GEN_CAP
         CMD=(timeout -k 60 "$cap" scripts/rocm-chroot 10 env LD_PRELOAD= PYTHONPATH="$PWD:$PWD/third_party/idol-sdk"
              DEVICE=cuda IDOL_STEPS=4 .venv/bin/python "$R/idol_anchor_driver.py" "$PWD/weights/dinov3-vith16plus" "$O"
              character "G4,F4") ;;
    *) cap=$MESH_CAP; v=G4; [ "$r" = MF ] && v=F4
       CMD=(timeout -k 30 "$cap" scripts/rocm-chroot 10 .venv/bin/python scripts/splat2mesh.py "$O/$v/character/splat.ply"
            "$O/$v/character") ;;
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
  mkdir -p "$O/logs/$r"
  if [ "$r" = GEN ]; then
    for v in G4 F4; do
      mkdir -p "$O/$v/character"
      cp -p "$CHAR" "$O/$v/character/input.png"
      [ "$(md5sum < "$O/$v/character/input.png" | cut -c1-32)" = "$PIN_CHAR" ] \
        || { log "$r NOT run: the copied $v input is not $PIN_CHAR"; result INVALID 65 copy_pin "$r"; }
    done
  else
    [ -s "$O/$v/character/splat.ply" ] || { log "$r NOT run: $v has no splat.ply"; result INVALID 65 no_splat "$r"; }
  fi
  guard_health "$O/logs/$r" "$L-$r" || { log "$r NOT run: health gate failed (logs/$r/health_gate.log, ledger)"; result INCOMPLETE 75 health_gate "$r"; }
  why=$(guard_prior) || { log "$r NOT run: $why"; result INCOMPLETE 75 ledger "$r"; }
  [ "$(left)" -ge $(( cap + RESERVE )) ] || { log "$r NOT run: deadline after the health gate"; result INCOMPLETE 75 deadline "$r"; }
  echo "$r command: ${CMD[*]}" >> "$O/source.txt"
  log "$r start health=$(grep -c '"ok": true' "$O/logs/$r/health_gate.log")/7 load=$(cut -d ' ' -f 1-3 /proc/loadavg)"
  cat "$b/mem_info_vram_used" > "$O/logs/$r/peak_vram_bytes"
  ( while [ ! -f "$O/logs/$r/.stop" ]; do
      vr=$(cat "$b/mem_info_vram_used")
      [ "$vr" -gt "$(cat "$O/logs/$r/peak_vram_bytes")" ] && echo "$vr" > "$O/logs/$r/peak_vram_bytes"
      sleep 1
    done ) &
  sampler=$!
  guard_job "$L-$r" "${CMD[@]}" > "$O/logs/$r/job.log" 2>&1
  rc=$?
  touch "$O/logs/$r/.stop"
  wait "$sampler"
  sync
  log "$r done rc=$rc peak_vram_bytes=$(cat "$O/logs/$r/peak_vram_bytes")"
  [ "$rc" = 0 ] || result FAIL "$rc" "job_rc_$rc" "$r"
done
result PASS 0 completed -
