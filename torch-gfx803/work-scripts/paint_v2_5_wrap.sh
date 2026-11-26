#!/usr/bin/env bash
# paint-probe7-v2.5 remote wrapper: the one bounded, foreground attempt (replaces v2's nohup continuation).
#   bash work/out-rx570am/paint_v2_5_wrap.sh <budget seconds>        (exec'd by paint_v2_5_go.sh over ssh; no nohup)
# - Creates work/out-rx570am/paint-probe7-v2-5.launch.out exclusively; from then on every line goes there and, while the
#   ssh channel lives, to the ssh stream (SIGPIPE and SIGHUP ignored, so a closed channel never stops the wrapper).
# - Re-checks the run script md5, then starts it in its own session (setsid) with the absolute run deadline
#   now + budget - 60, and records "WRAP SESSION sid=<n>": the attempt's processes are that session's members.
# - A watcher, `timeout <budget - 60> cat` on the ssh stdin, ends on controller loss (stdin EOF: ssh died or was killed,
#   or the go exited) or at the deadline, which leaves the last 60 s of the budget as the cleanup reserve. Watcher, run
#   and a TERM/INT to the wrapper race to create one O_EXCL decision file. Its creator kills a waker child
#   (/usr/bin/sleep), and the wrapper waits for the run or the waker (wait -n, bash 5.1+), so a decision made just
#   before that wait starts still ends it.
# - Termination, after every decision: the exact live members of the owned session (pgrep -s, each re-checked in /proc:
#   the same session id, not a zombie) are recorded as "WRAP TERM sid=<n> pids=<...>" and get SIGTERM; the wrapper then
#   waits up to 30 s for them; only the members still alive then are recorded as "WRAP KILL sid=<n> residual=<...>"
#   and get SIGKILL, followed by up to 10 s of confirmation. Members still alive after that are uncontrolled survivors
#   (INVALID). With no live member it records "WRAP SESSION CLEAR sid=<n>". No path sends SIGKILL without that TERM,
#   grace and residual check first.
# - It is the only writer of the terminal pair: exactly one EXIT=<rc>, then PAINT_V2_5_RUN_FINAL verdict=<V> rc=<rc>
#   reason=<token> as the last line. A completed run must have printed exactly one well-formed RUN_RESULT whose rc equals
#   its exit status; otherwise INVALID. rc: the run's; deadline 124 and controller loss 129 (INCOMPLETE); signal 143
#   (INCOMPLETE); budget below the minimum 75 (INCOMPLETE); INVALID 65.
cd ~/torch-gfx803 || { printf 'EXIT=65\nPAINT_V2_5_RUN_FINAL verdict=INVALID rc=65 reason=no_repo\n'; exit 65; }
R=work/out-rx570am
OUT=$R/paint-probe7-v2-5.launch.out
RUN=$R/paint_v2_5_run.sh
RUN_MD5=87e0e71450f6e3db3ec9e936d53bab48
CLOCK=/proc/uptime
PROC=/proc
TIMEOUT=/usr/bin/timeout
SETSID=/usr/bin/setsid
PGREP=/usr/bin/pgrep
MIN_BUDGET=4650
CLEANUP_RESERVE=60
TERM_GRACE=30
KILL_CONFIRM=10
BUDGET=${1:-}
STREAM=0
trap '' PIPE HUP
exec 3>&1 4<&0
emit() {
  printf '%s\n' "$1"
  if [ "$STREAM" = 1 ]; then { printf '%s\n' "$1" >&3; } 2>/dev/null; fi
  return 0
}
final() { emit "EXIT=$2"; emit "PAINT_V2_5_RUN_FINAL verdict=$1 rc=$2 reason=$3"; exit "$2"; }
now() { local up _; read -r up _ < "$CLOCK"; printf '%s\n' "${up%.*}"; }
case $BUDGET in ''|*[!0-9]*) final INVALID 65 bad_budget ;; esac
[ "$BUDGET" -ge "$MIN_BUDGET" ] || final INCOMPLETE 75 budget_insufficient
( set -C; : > "$OUT" ) 2>/dev/null || final INVALID 65 launch_out_exists
exec >> "$OUT" 2>&1
STREAM=1
[ "$(md5sum < "$RUN" 2>/dev/null | cut -c1-32)" = "$RUN_MD5" ] || final INVALID 65 run_pin
WT=$(mktemp -d /tmp/paint_v2_5_wrap.XXXXXX) || final INVALID 65 no_scratch
mkfifo "$WT/ready" || final INVALID 65 no_fifo
RUN_DEADLINE=$(( $(now) + BUDGET - CLEANUP_RESERVE ))
emit "WRAP START budget=$BUDGET run_deadline=$RUN_DEADLINE"
decide() { ( set -C; printf '%s\n' "$1" > "$WT/decided" ) 2>/dev/null || return 1; kill "$WAKER" 2>/dev/null; return 0; }
/usr/bin/sleep 2147483647 0<&- 3>&- 4<&- > /dev/null 2>&1 &
WAKER=$!
trap 'decide "signal 143"' TERM INT
(
  "$TIMEOUT" $(( BUDGET - CLEANUP_RESERVE )) cat <&4 > /dev/null &
  printf '%s\n' "$!" > "$WT/tpid"
  printf x > "$WT/ready"
  wait "$!"
  wrc=$?
  decide "watcher $wrc"
) &
WPID=$!
read -r -n 1 _ < "$WT/ready"
"$SETSID" bash "$RUN" "$RUN_DEADLINE" 4<&- &
SID=$!
emit "WRAP SESSION sid=$SID"
while [ ! -e "$WT/decided" ]; do
  wait -n "$SID" "$WAKER"
  RUN_RC=$?
  if ! kill -0 "$SID" 2>/dev/null; then decide "run $RUN_RC"; fi
done
kill -TERM "$(cat "$WT/tpid")" 2>/dev/null
wait "$WPID"
read -r WHO WRC < "$WT/decided"
members() {
  local p st state sess out=""
  for p in $("$PGREP" -s "$SID" 2>/dev/null); do
    st=$(cat "$PROC/$p/stat" 2>/dev/null) || continue
    read -r state _ _ sess _ <<< "${st##*) }"
    [ "$state" != Z ] && [ "$sess" = "$SID" ] && out="$out $p"
  done
  printf '%s\n' "${out# }"
}
await_members() {
  local until=$(( $(now) + $1 ))
  S=$(members)
  while [ -n "$S" ] && [ "$(now)" -lt "$until" ]; do
    sleep 1
    S=$(members)
  done
}
S=$(members)
if [ -z "$S" ]; then
  emit "WRAP SESSION CLEAR sid=$SID"
else
  emit "WRAP TERM sid=$SID pids=$S at=$(now) grace=${TERM_GRACE}s"
  for p in $S; do kill -TERM "$p" 2>/dev/null; done
  await_members "$TERM_GRACE"
  if [ -n "$S" ]; then
    emit "WRAP KILL sid=$SID residual=$S at=$(now)"
    for p in $S; do kill -KILL "$p" 2>/dev/null; done
    await_members "$KILL_CONFIRM"
  fi
fi
case $WHO in
  watcher)
    case $WRC in
      124) V=INCOMPLETE; RC=124; WHY=deadline ;;
      0) V=INCOMPLETE; RC=129; WHY=controller_lost ;;
      *) V=INVALID; RC=65; WHY=watcher_rc_$WRC ;;
    esac ;;
  signal) V=INCOMPLETE; RC=143; WHY=wrapper_signalled ;;
  *)
    mapfile -t RR < <(grep -E '^RUN_RESULT ' "$OUT")
    if [ "${#RR[@]}" -ne 1 ]; then
      V=INVALID; RC=65; WHY=run_result_count_${#RR[@]}
    elif [[ ${RR[0]} =~ ^RUN_RESULT\ outcome=(PASS|FAIL|INCOMPLETE|INVALID)\ rc=([0-9]+)\ reason=([a-z0-9_]+)$ ]]; then
      V=${BASH_REMATCH[1]}; RC=${BASH_REMATCH[2]}; WHY=${BASH_REMATCH[3]}
      if [ "$RC" != "$RUN_RC" ]; then V=INVALID; RC=65; WHY=run_result_rc_mismatch
      elif [ "$V" = PASS ] && [ "$RC" != 0 ]; then V=INVALID; RC=65; WHY=run_result_pass_nonzero; fi
    else
      V=INVALID; RC=65; WHY=run_result_garbled
    fi ;;
esac
if [ -n "$S" ]; then emit "WRAP SURVIVORS $S at=$(now)"; V=INVALID; RC=65; WHY=uncontrolled_survivors; fi
rm -rf "$WT"
final "$V" "$RC" "$WHY"
