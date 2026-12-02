#!/usr/bin/env bash
# lane rx570-all-models (lead-approved): after the TripoSG hierarchical:9 GPU fault, chain4 (pid given as $1) was paused
# with SIGSTOP before any further model load. This waits for the current queue owner (paint-probe4) to finish, takes
# the queue lock the normal way (flock + idle gate), runs a fresh health gate (bakeoff/sgemm_check.py, 7/7), releases
# the lock and resumes chain4, whose only remaining job is spar3d-points. A failing gate leaves chain4 paused. Records
# /proc/locks for the queue lock before resuming. No reset, no debugfs, no forced unlock, no retry.
# Runs on llm-lab from ~/torch-gfx803: bash work/out-rx570am/resume_spar3d.sh <chain4 pid>
cd ~/torch-gfx803 || exit 1
C4=$1; O=work/out-rx570am/resume-spar3d; mkdir -p $O
log() { echo "=== $(date -u +%T) $*" >> $O/queue.log; }
L=work/out10/logs/gpu-queue-7.lock
log "waiting for paint-probe4; chain4 pid $C4 state $(ps -o stat= -p $C4)"
until grep -q -E 'paint-probe4 (done|NOT run)' work/out-rx570am/paint-probe4/logs/queue7.log 2>/dev/null; do sleep 30; done
exec 9> $L
flock 9
b=/sys/class/drm/card0/device; calm=0
while [ $calm -lt 3 ]; do
  if ! pgrep -f '^[^ ]*\.venv[^ ]*/bin/python ' > /dev/null && [ "$(cat $b/gpu_busy_percent)" -le 5 ] && [ "$(cat $b/mem_info_vram_used)" -lt 1073741824 ]; then calm=$((calm+1)); else calm=0; fi
  sleep 20
done
timeout -k 30 600 scripts/rocm-chroot 10 .venv/bin/python bakeoff/sgemm_check.py > $O/health_gate.log 2>&1
if [ "$(grep -c '"ok": true' $O/health_gate.log)" -lt 7 ] || grep -q '"ok": false' $O/health_gate.log; then
  log "STOP: health gate failed; chain4 stays paused"; exit 1
fi
log "health gate ok ($(grep -c '"ok": true' $O/health_gate.log)/7)"
ino=$(stat -c %i $L)
{ echo "before release: $(date -u +%T)"; grep -E ":$ino " /proc/locks; } > $O/locks.txt
exec 9>&-
{ echo "after release: $(date -u +%T)"; grep -E ":$ino " /proc/locks || echo "(no lock held)"; } >> $O/locks.txt
[ "$(ps -o stat= -p $C4 | cut -c1)" = T ] || { log "STOP: chain4 $C4 is not in the paused state; nothing resumed"; exit 1; }
kill -CONT $C4 && log "chain4 $C4 resumed (next and last job: spar3d-points)"
