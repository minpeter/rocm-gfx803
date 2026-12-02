#!/bin/bash
# Sieve GGUF lanes on the RX570, one model at a time: the engine spawns its own llama-server on :8090.
# usage: di-gpu-sieve.sh 4b|2b
set -u
WHICH=${1:?4b or 2b}
cd ~/decision-index
SAMPLE=sample-500.jsonl.gz
PY=.venv/bin/python
if [ "$WHICH" = 4b ]; then
  LABEL=sieve-4b-q8gguf; ENGINE=sieve4b_engine:Sieve4BEngine; SCRIPT=$HOME/di-engines/sieve/sieve4b-gpu.sh
else
  LABEL=sieve-2b-v2-q8gguf; ENGINE=sieve2b_engine:Sieve2BEngine; SCRIPT=$HOME/di-engines/sieve/sieve2b-gpu.sh
fi
log() { echo "$(date -u +%FT%TZ) $*" >> /tmp/di-gpu-sieve.log; }
if systemctl is-active --quiet llama-server.service; then log "prod llama-server is active; refusing to run"; exit 1; fi
if curl -sf http://127.0.0.1:8090/health >/dev/null 2>&1; then log "something already on :8090; refusing to run"; exit 1; fi
touch /tmp/di-started-$LABEL-s500
log "start $LABEL"
PYTHONPATH=$HOME/di-engines/sieve $PY -u -m decision_index run --engine $ENGINE \
  --option script=$SCRIPT --option llama_url=http://127.0.0.1:8090 --option model=$LABEL --option log=/tmp/di-served-$LABEL.log \
  --edition 0.3 --suite-dir suite-0.3 --no-verify --rows $SAMPLE --out runs/$LABEL-s500 > /tmp/di-run-$LABEL.log 2>&1
log "run done: $(tail -1 /tmp/di-run-$LABEL.log | cut -c1-200)"
$PY ~/bin/di-sample-score.py $SAMPLE runs/$LABEL-s500/results.jsonl runs/$LABEL-s500 > /tmp/di-score-$LABEL-s500.json 2>&1
log "scored: $(head -c 300 /tmp/di-score-$LABEL-s500.json | tr -d '\n ')"
log "GPU-SIEVE-DONE $LABEL"
