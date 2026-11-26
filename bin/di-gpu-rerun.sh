#!/bin/bash
# GPU (RX570 :8090) reruns of DI sample-500 error rows, one model at a time. Kit resume = error rows only.
# Run while the CPU queue is going (GPU server -t 4). Logs to /tmp/di-gpu-rerun.log. Prod llama-server stays stopped.
set -u
cd ~/decision-index
SAMPLE=sample-500.jsonl.gz
PY=.venv/bin/python
log() { echo "$(date -u +%FT%TZ) $*" >> /tmp/di-gpu-rerun.log; }
srv_pid() { ps -u "$USER" -o pid,args | grep "[l]lama-server --host 127.0.0.1 --port 8090" | grep -v "sh -c" | awk '{print $1}'; }
kill_srv() { local p; p=$(srv_pid); [ -n "$p" ] && kill -9 $p; sleep 3; }
start_srv() { # file ctx ub extra label -> 0 if healthy (ub halved up to 3 times)
  local file=$1 ctx=$2 ub=$3 extra=$4 label=$5
  for try in 1 2 3 4; do
    kill_srv
    nohup ~/bin/dm-srv.sh "$file" "$ctx" "$ub" $extra > /tmp/dm-di-$label.rerun.log 2>&1 &
    for i in $(seq 1 90); do sleep 3; curl -sf http://127.0.0.1:8090/health >/dev/null && { log "$label up ctx=$ctx ub=$ub"; return 0; }; [ -z "$(srv_pid)" ] && break; done
    log "$label failed ub=$ub: $(grep -E ' E ' /tmp/dm-di-$label.rerun.log | tail -2 | cut -c1-200)"
    ub=$((ub / 2))
  done
  return 1
}
run_di() { # label base_url   (resume: only status=error rows are redone)
  local label=$1 url=$2
  $PY -u -m decision_index run --engine http --option base_url=$url --option model=$label --option timeout=7200 \
    --edition 0.3 --suite-dir suite-0.3 --no-verify --rows $SAMPLE --out runs/$label-s500 > /tmp/di-run-$label.rerun.log 2>&1
  log "$label run done: $(tail -1 /tmp/di-run-$label.rerun.log | cut -c1-200)"
  $PY ~/bin/di-sample-score.py $SAMPLE runs/$label-s500/results.jsonl runs/$label-s500 > /tmp/di-score-$label.json 2>&1
  log "$label scored: $(head -c 300 /tmp/di-score-$label.json | tr -d '\n ')"
}
n_err() { python3 -c "
import json,os; c=0; p='runs/$1-s500/results.jsonl'
for l in (open(p) if os.path.exists(p) else []):
    try: c+= json.loads(l)['status']!='ok'
    except Exception: pass
print(c)"; }

if systemctl is-active --quiet llama-server.service; then log "prod llama-server is active; refusing to run"; exit 1; fi
log "start: lev err=$(n_err lev) clef err=$(n_err clef) nimble err=$(n_err nimble-9b-v3)"

# 1. lev: 3 rows timed out at the kit's 600 s default
start_srv lev-Q4_K_M.gguf 32768 8192 "" lev && run_di lev http://127.0.0.1:8090

# 2. clef: 4 rows HTTP 500 on 15k-29.5k-token rows at ub 16384 -> retry at ub 8192
start_srv Clef-Flash-Q4_K_M.gguf 32768 8192 "" clef && run_di clef http://127.0.0.1:8090

# 3. OneJev1.5-9B via qev: first run died with 404 because qev's model name != the kit's model option; --name fixes it
if [ -s ~/models/OneJev1.5-9B.Q4_K_M.gguf ] && [ -x ~/qev-venv/bin/qev ]; then
  label=onejev1.5-9b
  if start_srv OneJev1.5-9B.Q4_K_M.gguf 32768 8192 "" $label; then
    nohup ~/qev-venv/bin/qev serve --gguf ~/models/OneJev1.5-9B.Q4_K_M.gguf --llama-url http://127.0.0.1:8090 \
      --tokenizer OmniJev/OneJev1.5-9B --name $label --host 127.0.0.1 --port 8100 > /tmp/qev-$label.rerun.log 2>&1 &
    QPID=$!
    for i in $(seq 1 60); do sleep 3; curl -sf http://127.0.0.1:8100/v1/models >/dev/null && break; done
    if curl -sf http://127.0.0.1:8100/v1/models >/dev/null; then
      log "$label qev up: $(curl -s http://127.0.0.1:8100/v1/models | head -c 200)"
      run_di $label http://127.0.0.1:8100
    else
      log "$label qev did not come up: $(tail -3 /tmp/qev-$label.rerun.log | cut -c1-200)"
    fi
    kill $QPID 2>/dev/null
  fi
fi

# 4. nimble: 67 rows timed out at 600 s (4.7k-29.5k tokens); 7200 s timeout, try ub 8192 first
start_srv Bespoke-Nimble-9B-v3-Q4_K_M.gguf 32768 8192 "" nimble-9b-v3 && run_di nimble-9b-v3 http://127.0.0.1:8090

kill_srv
log "GPU-RERUN-DONE lev err=$(n_err lev) clef err=$(n_err clef) onejev err=$(n_err onejev1.5-9b) nimble err=$(n_err nimble-9b-v3)"
