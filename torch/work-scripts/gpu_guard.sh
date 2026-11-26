#!/usr/bin/env bash
# Launch-safety guard for this lane's GPU launchers (lead 2026-11-06, delivery 967bc284). A launcher sources it after
# `cd ~/torch-gfx803`. It fixes the bypass where a launcher treated "previous job done/NOT run" plus an idle GPU as
# permission to load a model (triposr_char_current.sh ran 08:53:50Z, 98 s after paint-probe5's illegal memory access).
# Ledger: work/out-rx570am/gpu_ledger.log, one event per line ('#' lines are provenance notes, ignored):
#   <utc> HEALTH PASS|FAIL <label> ok=N bad=M rc=R
#   <utc> START <label>   /   <utc> END <label> rc=N   /   <utc> FAULT <label> <reason>
# guard_prior   OK only if the ledger has a HEALTH PASS and, after the LAST one, every event is a START <label> closed by
#               an END with the SAME label and rc=0 before the next START. No FAULT and no HEALTH FAIL may follow it.
#               Anything else denies: no ledger, no PASS, a mismatched or unclosed START, an END without its START, a
#               failed END, or an unrecognised line. Failed, faulted or unknown state is never treated as an idle queue.
# guard_health  one fresh-process bakeoff/sgemm_check.py. The caller holds the queue lock and has passed the idle gate.
#               PASS needs rc=0, 7 '"ok": true', 0 '"ok": false' AND a recorded ledger line; it fails otherwise.
# guard_job     wraps the GPU job: it runs the job only if START was recorded, then records END rc=N, then reads the
#               kernel log for the job's window. A journalctl failure records FAULT kernel_log_unavailable (unknown,
#               STOP). An amdgpu VM fault line records FAULT (the filter paint_probe5.sh used). Return: the job's own
#               nonzero rc; else 70 on a fault or unknown; else 75 if an END or FAULT append failed; else 0.
GUARD_LEDGER=work/out-rx570am/gpu_ledger.log
guard_log() { echo "$(date -u +%FT%TZ) $*" >> "$GUARD_LEDGER"; }
guard_prior() {
  [ -f "$GUARD_LEDGER" ] || { echo "no ledger (state unknown)"; return 1; }
  local last after open="" ts kind label rest
  last=$(grep -n -E '^[^#].* HEALTH PASS ' "$GUARD_LEDGER" | tail -1 | cut -d: -f1)
  [ -n "$last" ] || { echo "no HEALTH PASS in the ledger (state unknown)"; return 1; }
  after=$(tail -n +"$((last + 1))" "$GUARD_LEDGER" | grep -v '^#')
  while read -r ts kind label rest; do
    [ -z "$ts" ] && continue
    case $kind in
      START) [ -z "$open" ] || { echo "START $label while $open has no END (state unknown)"; return 1; }; open=$label ;;
      END) [ -n "$open" ] && [ "$open" = "$label" ] || { echo "END $label does not close an open START (state unknown)"; return 1; }
           [ "$rest" = "rc=0" ] || { echo "failed job after the last health pass: $label $rest"; return 1; }; open="" ;;
      FAULT) echo "fault after the last health pass: $label $rest"; return 1 ;;
      HEALTH) echo "health gate failed after the last pass: $label $rest"; return 1 ;;
      *) echo "unrecognised ledger line (state unknown): $ts $kind $label"; return 1 ;;
    esac
  done <<< "$after"
  [ -z "$open" ] || { echo "job $open has no END (state unknown)"; return 1; }
  return 0
}
guard_health() {  # <outdir> <label>
  timeout -k 30 600 scripts/rocm-chroot 10 .venv/bin/python bakeoff/sgemm_check.py > "$1/health_gate.log" 2>&1
  local rc=$? ok bad
  ok=$(grep -c '"ok": true' "$1/health_gate.log"); bad=$(grep -c '"ok": false' "$1/health_gate.log")
  if [ "$rc" -eq 0 ] && [ "$ok" -ge 7 ] && [ "$bad" -eq 0 ]; then guard_log "HEALTH PASS $2 ok=$ok bad=$bad rc=$rc"; return; fi
  guard_log "HEALTH FAIL $2 ok=$ok bad=$bad rc=$rc"; return 1
}
guard_job() {  # <label> <command...>; see the header for the return codes
  local label=$1; shift
  local since; since=$(date '+%Y-%m-%d %H:%M:%S')
  guard_log "START $label" || { echo "guard_job: ledger append failed, $label NOT launched" >&2; return 75; }
  "$@"; local rc=$? fault=0 logfail=0
  guard_log "END $label rc=$rc" || logfail=1
  local jout jst n
  jout=$(journalctl -k --since "$since" --no-pager 2>&1); jst=$?
  if [ "$jst" -ne 0 ]; then
    fault=1; guard_log "FAULT $label kernel_log_unavailable journalctl_rc=$jst" || logfail=1
  else
    n=$(grep -E 'amdgpu' <<< "$jout" | grep -i -c -E 'fault|VM_CONTEXT|at page')
    if [ "${n:-0}" -gt 0 ]; then fault=1; guard_log "FAULT $label amdgpu_kernel_fault_lines=$n" || logfail=1; fi
  fi
  [ "$rc" -ne 0 ] && return "$rc"
  [ "$fault" -ne 0 ] && return 70
  [ "$logfail" -ne 0 ] && return 75
  return 0
}
