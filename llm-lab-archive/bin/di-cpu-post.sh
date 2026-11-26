#!/bin/bash
# After the CPU queue finishes: for every queue label whose results.jsonl has error rows, drop its score file +
# started marker and re-run di-cpu-run.sh with the same line (kit resume = error rows only), then re-score.
# srv_engine labels get --option timeout=7200 (default 1800 s per request is too short for 27B Q8 on 25k-token rows).
# Logs to /tmp/di-cpu-post.log.
H=/home/<USER>/models/hf
Q=$HOME/di-cpu-queue.txt
log() { echo "$(date -u +%FT%TZ) $*" >> /tmp/di-cpu-post.log; }
n_err() { python3 -c "
import json,os; c=0; p=os.path.expanduser('~/decision-index/runs/$1-s500/results.jsonl')
for l in (open(p) if os.path.exists(p) else []):
    try: c+= json.loads(l)['status']!='ok'
    except Exception: pass
print(c)"; }
until grep -q CPU-QUEUE-DONE /tmp/di-cpu-queue.log 2>/dev/null; do sleep 120; done
log "queue done; scanning for error rows"
while IFS="|" read -r label dir eng thr extra; do
  [ -z "$label" ] && continue; case "$label" in \#*) continue;; esac
  e=$(n_err "$label")
  [ "$e" = 0 ] && { log "$label: 0 errors, skip"; continue; }
  case "$dir" in /*) ;; *) dir="$H/$dir";; esac
  case "$eng" in srv_engine:*) extra="$extra --option timeout=7200";; esac
  log "$label: $e error rows -> rerun ($eng thr=$thr)"
  rm -f /tmp/di-score-${label}-s500.json /tmp/di-started-${label}-s500
  ~/bin/di-cpu-run.sh "$label" "$dir" "$eng" "$thr" $extra >> /tmp/di-cpu-post.log 2>&1
  log "$label: after rerun $(n_err "$label") error rows"
done < "$Q"
log "CPU-POST-DONE"
