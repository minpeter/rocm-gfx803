#!/bin/bash
# Decision Index sample runs, one model at a time on :8090, then score and restart prod.
# usage: di-chain.sh  (waits for a running `decision_index run` first). Logs to /tmp/di-chain.log.
set -u
cd ~/decision-index
MODELS=(
  "clef|Clef-Flash-Q4_K_M.gguf|32768|16384"
  "d3-flash|vllm-d3-flash-Q4_K_M.gguf|32768|6144"
)
PY=.venv/bin/python
log() { echo "$(date +%T) $*" >> /tmp/di-chain.log; }
srv_pid() { ps -u "$USER" -o pid,args | grep "[l]lama-server --host 127.0.0.1 --port 8090" | grep -v "sh -c" | awk '{print $1}'; }
while ps -u "$USER" -o args | grep -qE "^\S*python -u -m decision_index run"; do sleep 60; done
log "d3-mini run finished"
$PY ~/bin/di-sample-score.py sample-2000.jsonl.gz runs/d3-mini/results.jsonl runs/d3-mini > /tmp/di-score-d3-mini.json 2>&1
log "d3-mini scored: $(head -c 300 /tmp/di-score-d3-mini.json | tr -d '\n ')"
for spec in "${MODELS[@]}"; do
  IFS='|' read -r label file ctx ub <<< "$spec"
  p=$(srv_pid); [ -n "$p" ] && kill -9 $p; sleep 3
  nohup ~/bin/dm-srv.sh "$file" "$ctx" "$ub" > /tmp/dm-di-$label.log 2>&1 &
  for i in $(seq 1 90); do sleep 3; curl -sf http://127.0.0.1:8090/health >/dev/null && break; done
  log "$label up: $(grep -A2 'memory breakdown' /tmp/dm-di-$label.log | tail -2 | tr -s ' ' | cut -c1-160)"
  $PY -u -m decision_index run --engine http --option base_url=http://127.0.0.1:8090 --option model=$label --edition 0.3 --suite-dir suite-0.3 --no-verify --rows sample-2000.jsonl.gz --out runs/$label > /tmp/di-run-$label.log 2>&1
  log "$label run done: $(tail -1 /tmp/di-run-$label.log | cut -c1-200)"
  $PY ~/bin/di-sample-score.py sample-2000.jsonl.gz runs/$label/results.jsonl runs/$label > /tmp/di-score-$label.json 2>&1
  log "$label scored: $(head -c 300 /tmp/di-score-$label.json | tr -d '\n ')"
done
p=$(srv_pid); [ -n "$p" ] && kill -9 $p; sleep 3
sudo -n systemctl start llama-server
log "chain done, prod restarted: $(sleep 20; curl -s http://127.0.0.1:8080/health)"
