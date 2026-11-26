#!/bin/bash
# Run JevBench public + Typed Decisions for a list of models one at a time on :8090.
# usage: dm-chain.sh  (edit MODELS). Waits for any running td/jev bench first. Restarts prod at the end.
set -u
cd /tmp
MODELS=(
  "d3mini|vllm-d3-mini-Q4_K_M.gguf|16384|16384"
  "clef|Clef-Flash-Q4_K_M.gguf|16384|16384"
  "kev4b|Kev-4B-Q4_K_M.gguf|16384|2048"
  "d1omni|d1-omni-600M-Q8_0.gguf|16384|16384"
)
log() { echo "$(date +%T) $*" >> /tmp/dm-chain.log; }
srv_pid() { ps -u "$USER" -o pid,args | grep "[l]lama-server --host 127.0.0.1 --port 8090" | grep -v "sh -c" | awk '{print $1}'; }
# wait for a running bench to finish
while ps -u "$USER" -o args | grep -qE "^python3 .*(td|jev)-bench.py"; do sleep 20; done
log "previous bench finished"
for spec in "${MODELS[@]}"; do
  IFS='|' read -r label file ctx ub <<< "$spec"
  p=$(srv_pid); [ -n "$p" ] && kill -9 $p; sleep 3
  nohup ~/bin/dm-srv.sh "$file" "$ctx" "$ub" > /tmp/dm-$label-srv.log 2>&1 &
  for i in $(seq 1 60); do sleep 3; curl -sf http://127.0.0.1:8090/health >/dev/null && break; done
  log "$label up: $(grep -A2 'memory breakdown' /tmp/dm-$label-srv.log | tail -2 | tr -s ' ' | cut -c1-160)"
  python3 ~/bin/jev-bench.py "$label" > /tmp/jev-$label.out 2>&1
  log "$label jevbench done: $(python3 -c "import json;s=json.load(open('/tmp/jev-$label-summary.json'));print(s['accuracy'],s['by_split'],s['latency_s']['p50'])")"
  python3 ~/bin/td-bench.py "$label" > /tmp/td-$label.out 2>&1
  log "$label td done: $(python3 -c "import json;s=json.load(open('/tmp/td-$label-summary.json'));print(s['acc'],s['kl'],s['brier'],s['ece'],s['latency_s']['p50'])")"
done
p=$(srv_pid); [ -n "$p" ] && kill -9 $p; sleep 3
sudo -n systemctl start llama-server
log "chain done, prod restarted: $(sleep 20; curl -s http://127.0.0.1:8080/health)"
