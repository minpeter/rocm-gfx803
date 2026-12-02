#!/bin/bash
# Decision Index extra models on the 541-row subset (sample-500.jsonl.gz), one model at a time on :8090.
# Waits for di-chain.sh (pid $WAIT_PID) to finish, stops prod llama-server, runs every model, scores,
# rescored the three 2,000-row runs on the same subset, then restarts prod. Logs to /tmp/di-chain3.log.
set -u
cd ~/decision-index
WAIT_PID=999999
SAMPLE=sample-500.jsonl.gz
PY=.venv/bin/python
# label|file|ctx|ubatch|extra llama-server args   (ubatch is halved up to 3 times if the server does not come up)
MODELS=(
  "clef|Clef-Flash-Q4_K_M.gguf|32768|16384|"
  "d3-flash|vllm-d3-flash-Q4_K_M.gguf|32768|6144|"
  "laya|Laya-Q8_0.gguf|8192|8192|"
  "d3-edge|vllm-d3-edge-Q8_0.gguf|32768|16384|"
  "kev-0.8b|Kev-0.8B-Q8_0.gguf|32768|8192|"
  "d3-lite|vllm-d3-lite-Q8_0.gguf|32768|16384|"
  "d1-3b|d1-3B-Q8_0.gguf|32768|8192|"
  "d3-nano|vllm-d3-nano-Q8_0.gguf|32768|16384|"
  "lev|lev-Q4_K_M.gguf|32768|8192|"
  "kev-9b|Kev-9B-Q4_K_M.gguf|32768|2048|"
  "nimble-9b-v3|Bespoke-Nimble-9B-v3-Q4_K_M.gguf|32768|4096|"
  "lux-9b|Decision-2.0-Lux-9B-Q4_K_M.gguf|32768|4096|--override-kv qwen35.decision.type=str:vllm-decision2"
)
log() { echo "$(date +%T) $*" >> /tmp/di-chain3.log; }
srv_pid() { ps -u "$USER" -o pid,args | grep "[l]lama-server --host 127.0.0.1 --port 8090" | grep -v "sh -c" | awk '{print $1}'; }
kill_srv() { local p; p=$(srv_pid); [ -n "$p" ] && kill -9 $p; sleep 3; }
start_srv() { # file ctx ub extra -> 0 if healthy
  local file=$1 ctx=$2 ub=$3 extra=$4 label=$5
  for try in 1 2 3 4; do
    kill_srv
    nohup ~/bin/dm-srv.sh "$file" "$ctx" "$ub" $extra > /tmp/dm-di-$label.log 2>&1 &
    for i in $(seq 1 90); do sleep 3; curl -sf http://127.0.0.1:8090/health >/dev/null && { log "$label up ctx=$ctx ub=$ub: $(grep -A2 'memory breakdown' /tmp/dm-di-$label.log | tail -2 | tr -s ' ' | cut -c1-160)"; return 0; }; [ -z "$(srv_pid)" ] && break; done
    log "$label failed ub=$ub: $(grep -iE 'error|failed|abort' /tmp/dm-di-$label.log | tail -2 | cut -c1-200)"
    ub=$((ub / 2))
  done
  return 1
}
run_di() { # label base_url
  $PY -u -m decision_index run --engine http --option base_url=$2 --option model=$1 --edition 0.3 --suite-dir suite-0.3 --no-verify --rows $SAMPLE --out runs/$1-s500 > /tmp/di-run-$1.log 2>&1
  log "$1 run done: $(tail -1 /tmp/di-run-$1.log | cut -c1-200)"
  $PY ~/bin/di-sample-score.py $SAMPLE runs/$1-s500/results.jsonl runs/$1-s500 > /tmp/di-score-$1.json 2>&1
  log "$1 scored: $(head -c 300 /tmp/di-score-$1.json | tr -d '\n ')"
}

while kill -0 $WAIT_PID 2>/dev/null; do sleep 60; done
log "chain1 finished; stopping prod"
sudo -n systemctl stop llama-server; sleep 5

for spec in "${MODELS[@]}"; do
  IFS='|' read -r label file ctx ub extra <<< "$spec"
  [ -s ~/models/$file ] || { log "$label: missing $file, skipped"; continue; }
  start_srv "$file" "$ctx" "$ub" "$extra" "$label" || { log "$label: could not start, skipped"; continue; }
  run_di $label http://127.0.0.1:8090
done

# OneJev1.5-9B: plain GGUF behind qev (prompts + readout), qev on :8100 over llama-server :8090
if [ -s ~/models/OneJev1.5-9B.Q4_K_M.gguf ] && [ -x ~/qev-venv/bin/qev ]; then
  label=onejev1.5-9b
  if start_srv OneJev1.5-9B.Q4_K_M.gguf 32768 4096 "" $label; then
    nohup ~/qev-venv/bin/qev serve --gguf ~/models/OneJev1.5-9B.Q4_K_M.gguf --llama-url http://127.0.0.1:8090 --tokenizer OmniJev/OneJev1.5-9B --host 127.0.0.1 --port 8100 > /tmp/qev-$label.log 2>&1 &
    QPID=$!
    for i in $(seq 1 60); do sleep 3; curl -sf http://127.0.0.1:8100/v1/models >/dev/null && break; done
    if curl -sf http://127.0.0.1:8100/v1/models >/dev/null; then
      log "$label qev up"
      run_di $label http://127.0.0.1:8100
    else
      log "$label qev did not come up: $(tail -3 /tmp/qev-$label.log | cut -c1-200)"
    fi
    kill $QPID 2>/dev/null
  fi
fi

kill_srv
# same-subset scores for the 2,000-row runs
for r in d3-mini; do
  [ -s runs/$r/results.jsonl ] || continue
  mkdir -p runs/$r-s500
  $PY ~/bin/di-sample-score.py $SAMPLE runs/$r/results.jsonl runs/$r-s500 > /tmp/di-score-$r-s500.json 2>&1
  log "$r rescored on subset: $(head -c 200 /tmp/di-score-$r-s500.json | tr -d '\n ')"
done
sudo -n systemctl start llama-server
log "chain2 done, prod restarted: $(sleep 20; curl -s http://127.0.0.1:8080/health)"
