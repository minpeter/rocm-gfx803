#!/bin/bash
# Verdin-4B Q8_0 GGUF lane on the RX570: the engine spawns its own llama-server on :8090 (verdin-gpu.sh).
# Log: /tmp/di-gpu-verdin.log, ends with GPU-VERDIN-DONE <label> rc=<rc>. VERDIN_UB (default 8192) = server ubatch.
# --label: print the run label and exit.
set -u
LABEL=verdin-4b-q8gguf
if [ "${1:-}" = "--label" ]; then echo $LABEL; exit 0; fi
cd ~/decision-index
SAMPLE=sample-500.jsonl.gz
PY=.venv/bin/python
export VERDIN_UB=${VERDIN_UB:-8192}
ENGINE=verdin_engine:VerdinEngine; SCRIPT=$HOME/di-engines/verdin/verdin-gpu.sh
log() { echo "$(date -u +%FT%TZ) $*" >> /tmp/di-gpu-verdin.log; }
if systemctl is-active --quiet llama-server.service; then log "prod llama-server is active; refusing to run"; exit 1; fi
if curl -sf http://127.0.0.1:8090/health >/dev/null 2>&1; then log "something already on :8090; refusing to run"; exit 1; fi
touch /tmp/di-started-$LABEL-s500
log "start $LABEL ub=$VERDIN_UB"
PYTHONPATH=$HOME/di-engines/verdin:$HOME/di-engines/srv $PY -u -m decision_index run --engine $ENGINE \
  --option script=$SCRIPT --option llama_url=http://127.0.0.1:8090 --option model=$LABEL --option ubatch=$VERDIN_UB \
  --option log=/tmp/di-served-$LABEL.log --option timeout=3600 \
  --edition 0.3 --suite-dir suite-0.3 --no-verify --rows $SAMPLE --out runs/$LABEL-s500 > /tmp/di-run-$LABEL.log 2>&1
rc=$?
# the engine kills its server's process group on close; make sure no llama-server of this lane survives (explicit pids)
for pid in $(ps -u "$(id -un)" -o pid=,args= | grep "[l]lama-server .*--port 8090 .*verdin-4b-Q8_0" | awk '{print $1}'); do
  log "killing leftover llama-server pid $pid"; kill "$pid" 2>/dev/null
done
log "run exit $rc rows=$(wc -l < runs/$LABEL-s500/results.jsonl 2>/dev/null): $(tail -1 /tmp/di-run-$LABEL.log | cut -c1-200)"
$PY ~/bin/di-sample-score.py $SAMPLE runs/$LABEL-s500/results.jsonl runs/$LABEL-s500 > /tmp/di-score-$LABEL-s500.json 2>/tmp/di-score-$LABEL.err
log "scored: $(head -c 300 /tmp/di-score-$LABEL-s500.json | tr -d '\n ')"
log "GPU-VERDIN-DONE $LABEL rc=$rc"
