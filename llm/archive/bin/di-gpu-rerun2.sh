#!/bin/bash
# GPU pass 2 (after di-gpu-rerun.sh logs GPU-RERUN-DONE): rows that failed with "input too large for the physical
# batch" need a ubatch >= the rendered prompt. 9B Q4 on the 8 GB RX570: ub 8192 at ctx 16384 fits; try 16384/12288
# for nimble (its prompt lists every question of the row, so real tokens > proxy_tokens). Kit resume = error rows only.
set -u
cd ~/decision-index
SAMPLE=sample-500.jsonl.gz
PY=.venv/bin/python
log() { echo "$(date -u +%FT%TZ) $*" >> /tmp/di-gpu-rerun.log; }
srv_pid() { ps -u "$USER" -o pid,args | grep "[l]lama-server --host 127.0.0.1 --port 8090" | grep -v "sh -c" | awk '{print $1}'; }
kill_srv() { local p; p=$(srv_pid); [ -n "$p" ] && kill -9 $p; sleep 3; }
try_srv() { # file ctx ub label -> 0 if healthy (single attempt)
  local file=$1 ctx=$2 ub=$3 label=$4
  kill_srv
  nohup ~/bin/dm-srv.sh "$file" "$ctx" "$ub" > /tmp/dm-di-$label.rerun2-$ub.log 2>&1 &
  for i in $(seq 1 90); do sleep 3; curl -sf http://127.0.0.1:8090/health >/dev/null && { log "$label up ctx=$ctx ub=$ub: $(grep -A1 'memory breakdown' /tmp/dm-di-$label.rerun2-$ub.log | tail -1 | tr -s ' ' | cut -c40-160)"; return 0; }; [ -z "$(srv_pid)" ] && break; done
  log "$label failed ctx=$ctx ub=$ub: $(grep -E ' E ' /tmp/dm-di-$label.rerun2-$ub.log | tail -1 | cut -c1-200)"
  return 1
}
run_di() { # label
  local label=$1
  $PY -u -m decision_index run --engine http --option base_url=http://127.0.0.1:8090 --option model=$label --option timeout=7200 \
    --edition 0.3 --suite-dir suite-0.3 --no-verify --rows $SAMPLE --out runs/$label-s500 > /tmp/di-run-$label.rerun2.log 2>&1
  log "$label run done: $(tail -1 /tmp/di-run-$label.rerun2.log | cut -c1-200)"
  $PY ~/bin/di-sample-score.py $SAMPLE runs/$label-s500/results.jsonl runs/$label-s500 > /tmp/di-score-$label.json 2>&1
  log "$label scored: $(head -c 300 /tmp/di-score-$label.json | tr -d '\n ')"
}
n_err() { python3 -c "
import json,os; c=0; p='runs/$1-s500/results.jsonl'
for l in (open(p) if os.path.exists(p) else []):
    try: c+= json.loads(l)['status']!='ok'
    except Exception: pass
print(c)"; }

until grep -q GPU-RERUN-DONE /tmp/di-gpu-rerun.log 2>/dev/null; do sleep 120; done
if systemctl is-active --quiet llama-server.service; then log "pass2: prod llama-server is active; refusing to run"; exit 1; fi
log "pass2 start: d3-flash err=$(n_err d3-flash) nimble err=$(n_err nimble-9b-v3)"

# d3-flash: 21 rows "too large" at ub 6144 (POP909 renders 128 chord options; API-Bank 6.4-6.8k) + 3 timeouts at 600 s
try_srv vllm-d3-flash-Q4_K_M.gguf 16384 8192 d3-flash && run_di d3-flash

# nimble: whatever is still too large after pass 1 (ub 8192); the biggest ubatch that comes up wins
for ub in 16384 12288; do
  [ "$(n_err nimble-9b-v3)" = 0 ] && break
  try_srv Bespoke-Nimble-9B-v3-Q4_K_M.gguf 16384 $ub nimble-9b-v3 && { run_di nimble-9b-v3; break; }
done

kill_srv
log "GPU-RERUN2-DONE d3-flash err=$(n_err d3-flash) nimble err=$(n_err nimble-9b-v3) clef err=$(n_err clef) (rest need ub>16k -> CPU lane after the queue)"
