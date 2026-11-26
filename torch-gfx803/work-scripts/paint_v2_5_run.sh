#!/usr/bin/env bash
# Paint probe 6, execution v2.5 (remote run). Started only by paint_v2_5_wrap.sh, in its own session, as
#   bash work/out-rx570am/paint_v2_5_run.sh <absolute deadline in /proc/uptime seconds>
# Probe, harness, inputs, command and gate order are those of the frozen evidence/paint_probe7_acceptance.md, and, as in
# v2, nothing is created under work/out-rx570am before every read-only gate passed (exclusivity, md5 pins with the guard
# pinned before it is sourced, others(), guard_prior, the queue lock, guard_prior, others(), idle, guard_prior).
# Deadline: the lock wait is flock -w (left - 4590) (4590 = idle 60 + health 630 + job 3600 + evidence 300); the idle
# gate fails once left - 4530 < 20; the health gate needs left >= 4530; the job timeout is min(3600, left - 300) and the
# job is refused rather than run with less than its frozen 3600 s; the kernel-log step gets min(60, left).
# Output: STEP receipts (stdout, and fd 3 when the wrapper streams), then exactly one
# 'RUN_RESULT outcome=<PASS|FAIL|INCOMPLETE|INVALID> rc=<n> reason=<token>' as the last line; rc: PASS 0, FAIL = the
# job's rc, INCOMPLETE 75, INVALID 65.
cd ~/torch-gfx803 || { echo "RUN_RESULT outcome=INVALID rc=65 reason=no_repo"; exit 65; }
L=paint-probe7-v2-5
R=work/out-rx570am; O=$R/$L
SO=.venv7/lib/python3.12/site-packages/custom_rasterizer_kernel.cpython-312-x86_64-linux-gnu.so
LOCK=work/out10/logs/gpu-queue-7.lock
RERUN_OUT=$R/triposg-hier9-nowrap-rerun.launch.out
b=/sys/class/drm/card0/device
CLOCK=/proc/uptime
PIN_GUARD=610a96f7aa2635dea9c15cf17f3e6df2
PIN_CHROOT=cba3828de87ac1c3512df7d373135b71
PIN_PROBE=7ee73bbe64f8fd2278c25ecd046dc9cc
PIN_HARNESS=f63d136f1b33c58a87185d06bcde90fb
PIN_RUNNER=19d4b4890d8cf769da5bc348db0d1d54
PIN_MESHRENDER=76df4eb18757dd7c9f00a65e7b7f67c4
PIN_SO=42fdc36879f68dc4e1f302cd1373ec50
PIN_MESH=87a0edbd4a45106f88c80c622dd395f6
PIN_INPUT=52a15ae20390173f64ff5462eaaf95b5
IDLE_MIN=60
HEALTH_NEED=630
JOB_CAP=3600
EVIDENCE_RESERVE=300
SAMPLE=20
JOURNAL_CAP=60
DEADLINE=${1:-}
step() { printf 'STEP %s\n' "$1"; { printf 'STEP %s\n' "$1" >&3; } 2>/dev/null; return 0; }
result() {
  printf 'RUN_RESULT outcome=%s rc=%s reason=%s\n' "$1" "$2" "$3"
  { printf 'RUN_RESULT outcome=%s rc=%s reason=%s\n' "$1" "$2" "$3" >&3; } 2>/dev/null
  exit "$2"
}
now() { local up _; read -r up _ < "$CLOCK"; printf '%s\n' "${up%.*}"; }
left() { printf '%s\n' "$(( DEADLINE - $(now) ))"; }
case $DEADLINE in ''|*[!0-9]*) result INVALID 65 bad_deadline ;; esac
if [ -L "$R" ] || [ ! -d "$R" ] || [ ! -O "$R" ] || [ -e "$O" ] || [ -L "$O" ]; then
  step "$O already exists or $R is not an owned directory"
  result INVALID 65 root_exists
fi
while read -r f m; do
  [ "$(md5sum < "$f" 2>/dev/null | cut -c1-32)" = "$m" ] || { step "pin $f md5 is not $m"; result INVALID 65 pin; }
done <<EOF
$R/gpu_guard.sh $PIN_GUARD
scripts/rocm-chroot $PIN_CHROOT
$R/paint_probe7.py $PIN_PROBE
bakeoff/paint_boundary_run.py $PIN_HARNESS
scripts/run_hunyuan.py $PIN_RUNNER
third_party/Hunyuan3D-2.1/hy3dpaint/DifferentiableRenderer/MeshRender.py $PIN_MESHRENDER
$SO $PIN_SO
$R/character/hunyuan_shape.glb $PIN_MESH
$R/character/input.png $PIN_INPUT
EOF
step "pins ok"
# shellcheck source=/dev/null
. "$R/gpu_guard.sh"
others() {
  pgrep -f '^bash work/out-rx570am/(fixtures_hier[0-9]*|triposr_objects_current|triposg_kvcache_ab_v2|trellis_diag|trellis_replay|trellis_upref|trellis_upref_replay|triposg_indexput_run|triposg_indexput_fix_run|triposg_hier9_b_run|hunyuan_ab_run|triposg_hier9_nowrap_run|triposg_hier9_nowrap_rerun_run|triposg_b_llmlab_apply|paint_probe6_run|paint_probe6_v2_run|paint_v2_run|paint_v2_4_run|paint_v2_4_wrap)\.sh' > /dev/null \
    && { echo "another lane launcher is running"; return 0; }
  grep -q '^EXIT=' "$R/hunyuan-ab.launch.out" 2>/dev/null || { echo "the Hunyuan ABBA A/B has not exited"; return 0; }
  { [ "$(grep -c '^EXIT=' "$RERUN_OUT" 2>/dev/null)" = 1 ] && grep -qx 'EXIT=0' "$RERUN_OUT"; } \
    || { echo "the corrected TripoSG rerun launch.out has no single EXIT=0"; return 0; }
  return 1
}
why=$(others) && { step "$why"; result INCOMPLETE 75 not_ready; }
why=$(guard_prior) || { step "guard_prior: $why"; result INCOMPLETE 75 ledger; }
{ [ -f "$LOCK" ] && [ ! -L "$LOCK" ]; } || { step "the queue lock $LOCK is not an existing regular file"; result INVALID 65 lock_missing; }
wait_s=$(( $(left) - IDLE_MIN - HEALTH_NEED - JOB_CAP - EVIDENCE_RESERVE ))
[ "$wait_s" -gt 0 ] || result INCOMPLETE 75 deadline_before_lock
exec 9> "$LOCK"
flock -w "$wait_s" 9 || result INCOMPLETE 75 lock_wait_deadline
step "lock held (waited at most ${wait_s}s)"
why=$(guard_prior) || { step "guard_prior: $why"; result INCOMPLETE 75 ledger; }
why=$(others) && { step "$why"; result INCOMPLETE 75 not_ready; }
calm=0
while [ "$calm" -lt 3 ]; do
  [ $(( $(left) - HEALTH_NEED - JOB_CAP - EVIDENCE_RESERVE )) -ge "$SAMPLE" ] || result INCOMPLETE 75 idle_deadline
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat "$b/gpu_busy_percent")" -le 5 ] \
     && [ "$(cat "$b/mem_info_vram_used")" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep "$SAMPLE"
done
step "idle"
why=$(guard_prior) || { step "guard_prior: $why"; result INCOMPLETE 75 ledger; }
mkdir "$O" || result INVALID 65 mkdir_root
mkdir "$O/logs" "$O/character"
log() { echo "=== $(date -u +%T) $* vram=$(cat "$b/mem_info_vram_used") busy=$(cat "$b/gpu_busy_percent")" >> "$O/logs/queue7.log"; }
cp -p "$R/character/hunyuan_shape.glb" "$R/character/input.png" "$O/character/"
{ [ "$(md5sum < "$O/character/hunyuan_shape.glb" | cut -c1-32)" = "$PIN_MESH" ] \
  && [ "$(md5sum < "$O/character/input.png" | cut -c1-32)" = "$PIN_INPUT" ]; } \
  || { log "$L NOT run: a copied character input does not match its pin"; result INVALID 65 copy_pin; }
{ echo "executed $(date -u +%FT%TZ) script $0 deadline $DEADLINE"
  md5sum "$0" "$R/paint_probe7.py" bakeoff/paint_boundary_run.py scripts/run_hunyuan.py \
    third_party/Hunyuan3D-2.1/hy3dpaint/DifferentiableRenderer/MeshRender.py "$SO" "$O/character/hunyuan_shape.glb" \
    "$O/character/input.png" "$R/gpu_guard.sh" scripts/rocm-chroot; } > "$O/source.txt" 2>&1
[ "$(left)" -ge $(( HEALTH_NEED + JOB_CAP + EVIDENCE_RESERVE )) ] || { log "$L NOT run: health deadline"; result INCOMPLETE 75 health_deadline; }
guard_health "$O/logs" "$L" || { log "$L NOT run: health gate failed (see logs/health_gate.log and the ledger)"; result INCOMPLETE 75 health_gate; }
why=$(guard_prior) || { log "$L NOT run: $why"; result INCOMPLETE 75 ledger; }
job_t=$(( $(left) - EVIDENCE_RESERVE ))
[ "$job_t" -gt "$JOB_CAP" ] && job_t=$JOB_CAP
[ "$job_t" -ge "$JOB_CAP" ] || { log "$L NOT run: job deadline (${job_t}s < ${JOB_CAP}s)"; result INCOMPLETE 75 job_deadline; }
CMD=(timeout -k 60 "$job_t" scripts/rocm-chroot 10 env -u PYTORCH_HIP_ALLOC_CONF -u AMD_SERIALIZE_KERNEL PBR_MEMORY_HISTORY=200000
     .venv7/bin/python work/out-rx570am/paint_probe7.py "$O" character)
echo "command: ${CMD[*]}" >> "$O/source.txt"
log "health gate ok ($(grep -c '"ok": true' "$O/logs/health_gate.log")/7), guard_prior ok"
START=$(date '+%Y-%m-%d %H:%M:%S')
log "run start"
step "job start (timeout ${job_t}s)"
guard_job "$L" "${CMD[@]}" > "$O/logs/$L.log" 2>&1 3>&-
rc=$?
journal_t=$(left)
[ "$journal_t" -gt "$JOURNAL_CAP" ] && journal_t=$JOURNAL_CAP
[ "$journal_t" -ge 1 ] || journal_t=1
timeout "$journal_t" journalctl -k -o short-monotonic --since "$START" --no-pager 2>/dev/null | grep -E 'amdgpu' \
  | grep -i -E 'fault|VM_CONTEXT|at page' > "$O/logs/kernel_faults_monotonic.txt"
log "run done rc=$rc"
log "$L done rc=$rc"
[ "$rc" -eq 0 ] && result PASS 0 job_rc_0
result FAIL "$rc" "job_rc_$rc"
