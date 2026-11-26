#!/usr/bin/env bash
# lane rx570-all-models: ONE post-fault fresh-process GPU health gate after the paint-probe6-v2-4 FAULT
# (ledger: 2026-11-11T07:36:46Z END paint-probe6-v2-4 rc=3, FAULT paint-probe6-v2-4 amdgpu_kernel_fault_lines=8).
# gpu_guard.sh's guard_prior denies every launch until a HEALTH PASS follows that FAULT, and the paint run's own
# guard_health only runs after its guard_prior checks, so this gate is the one step that can record it. Lead request
# 2026-11-11. Run once, in the foreground over one ssh:
#   cd ~/torch-gfx803 && bash work/out-rx570am/health_gate_after_paint_probe7_v2_5.sh
# Order (no GPU work and no ledger line before every gate passed; no retry anywhere):
#   1. $R must be an owned directory; $OUT (work/out-rx570am/health-after-paint-probe7-v2-5.launch.out) is created
#      exclusively, so the gate runs once: an existing launch.out refuses and is left untouched. From then on every
#      line goes to $OUT first, then to stdout while ssh still reads it (HUP and PIPE are ignored, so a dropped ssh
#      does not stop the gate).
#   2. $O must not exist; md5 pins of gpu_guard.sh (checked before it is sourced), scripts/rocm-chroot and
#      bakeoff/sgemm_check.py.
#   3. others(): no lane launcher is running (the paint run census plus the paint v2.5 run and wrapper).
#   4. The queue lock (flock -w LOCK_WAIT on work/out10/logs/gpu-queue-7.lock, which must already exist), then
#      others() again.
#   5. The idle gate: 3 consecutive calm samples SAMPLE s apart (no .venv python, busy <= 5 %, VRAM < 1 GiB), at most
#      IDLE_MAX samples.
#   6. mkdir $O and a source record, then guard_health "$O" "$L": one fresh-process bakeoff/sgemm_check.py (7
#      GPU-vs-CPU checks, no model) under timeout -k 30 600. guard_health itself records HEALTH PASS or HEALTH FAIL
#      in the ledger. After a PASS the gate re-reads the ledger with guard_prior, which must now allow a launch.
# The last two lines are EXIT=<rc> and HEALTH_GATE_FINAL verdict=<V> rc=<rc> reason=<token>.
# rc: PASS 0; FAIL 70 (HEALTH FAIL recorded); INCOMPLETE 75 (not ready, lock or idle bound); INVALID 65.
cd ~/torch-gfx803 || { printf 'EXIT=65\nHEALTH_GATE_FINAL verdict=INVALID rc=65 reason=no_repo\n'; exit 65; }
L=health-after-paint-probe7-v2-5
R=work/out-rx570am; O=$R/$L; OUT=$R/$L.launch.out
LOCK=work/out10/logs/gpu-queue-7.lock
b=/sys/class/drm/card0/device
PIN_GUARD=610a96f7aa2635dea9c15cf17f3e6df2
PIN_CHROOT=cba3828de87ac1c3512df7d373135b71
PIN_SGEMM=2a7014b9a3b00e9548136deec1bddb19
LOCK_WAIT=900
SAMPLE=20
IDLE_MAX=45
trap '' HUP PIPE
if [ -L "$R" ] || [ ! -d "$R" ] || [ ! -O "$R" ]; then
  printf 'EXIT=65\nHEALTH_GATE_FINAL verdict=INVALID rc=65 reason=bad_root\n'; exit 65
fi
( set -C; : > "$OUT" ) 2>/dev/null || { printf 'EXIT=65\nHEALTH_GATE_FINAL verdict=INVALID rc=65 reason=launch_out_exists\n'; exit 65; }
emit() { printf '%s\n' "$1" >> "$OUT"; { printf '%s\n' "$1"; } 2>/dev/null; return 0; }
final() { emit "EXIT=$2"; emit "HEALTH_GATE_FINAL verdict=$1 rc=$2 reason=$3"; exit "$2"; }
emit "HEALTH_GATE START $(date -u +%FT%TZ) label=$L"
{ [ -e "$O" ] || [ -L "$O" ]; } && final INVALID 65 root_exists
while read -r f m; do
  [ "$(md5sum < "$f" 2>/dev/null | cut -c1-32)" = "$m" ] || { emit "pin $f md5 is not $m"; final INVALID 65 pin; }
done <<EOF
$R/gpu_guard.sh $PIN_GUARD
scripts/rocm-chroot $PIN_CHROOT
bakeoff/sgemm_check.py $PIN_SGEMM
EOF
emit "pins ok"
# shellcheck source=/dev/null
. "$R/gpu_guard.sh"
others() {
  pgrep -f '^bash work/out-rx570am/(fixtures_hier[0-9]*|triposr_objects_current|triposg_kvcache_ab_v2|trellis_diag|trellis_replay|trellis_upref|trellis_upref_replay|triposg_indexput_run|triposg_indexput_fix_run|triposg_hier9_b_run|hunyuan_ab_run|triposg_hier9_nowrap_run|triposg_hier9_nowrap_rerun_run|triposg_b_llmlab_apply|paint_probe6_run|paint_probe6_v2_run|paint_v2_run|paint_v2_4_run|paint_v2_4_wrap|paint_v2_5_run|paint_v2_5_wrap)\.sh' > /dev/null \
    && { echo "another lane launcher is running"; return 0; }
  return 1
}
why=$(others) && { emit "$why"; final INCOMPLETE 75 not_ready; }
{ [ -f "$LOCK" ] && [ ! -L "$LOCK" ]; } || { emit "the queue lock $LOCK is not an existing regular file"; final INVALID 65 lock_missing; }
exec 9> "$LOCK"
flock -w "$LOCK_WAIT" 9 || final INCOMPLETE 75 lock_wait
emit "lock held"
why=$(others) && { emit "$why"; final INCOMPLETE 75 not_ready; }
calm=0; n=0
while [ "$calm" -lt 3 ]; do
  n=$((n + 1))
  [ "$n" -le "$IDLE_MAX" ] || { emit "not idle within $IDLE_MAX samples"; final INCOMPLETE 75 idle_deadline; }
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat "$b/gpu_busy_percent")" -le 5 ] \
     && [ "$(cat "$b/mem_info_vram_used")" -lt 1073741824 ]; then calm=$((calm + 1)); else calm=0; fi
  sleep "$SAMPLE"
done
emit "idle vram=$(cat "$b/mem_info_vram_used") busy=$(cat "$b/gpu_busy_percent")"
mkdir "$O" || final INVALID 65 mkdir_root
{ echo "executed $(date -u +%FT%TZ) script $0"; md5sum "$0" "$R/gpu_guard.sh" scripts/rocm-chroot bakeoff/sgemm_check.py; } > "$O/source.txt" 2>&1
emit "health gate start $(date -u +%FT%TZ)"
guard_health "$O" "$L"; grc=$?
emit "health gate done rc=$grc ok=$(grep -c '"ok": true' "$O/health_gate.log") bad=$(grep -c '"ok": false' "$O/health_gate.log")"
emit "ledger: $(tail -n 1 "$GUARD_LEDGER")"
[ "$grc" -eq 0 ] || final FAIL 70 health_fail
why=$(guard_prior) || { emit "guard_prior after the pass: $why"; final INVALID 65 prior_after_pass; }
emit "guard_prior ok after the pass"
final PASS 0 health_pass
