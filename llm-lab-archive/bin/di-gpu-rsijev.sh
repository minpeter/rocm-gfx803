#!/bin/bash
# RSI-Jev v6.1-VL-4B Q8_0 GGUF lane on the RX570: the engine spawns its own llama-server on :8090.
set -u
cd ~/decision-index
SAMPLE=sample-500.jsonl.gz
PY=.venv/bin/python
LABEL=rsi-jev-v6.1-vl-4b-q8gguf; ENGINE=rsijev4b_engine:RsiJev4BEngine; SCRIPT=$HOME/di-engines/rsijev/rsijev4b-gpu.sh
log() { echo "$(date -u +%FT%TZ) $*" >> /tmp/di-gpu-rsijev.log; }
if systemctl is-active --quiet llama-server.service; then log "prod llama-server is active; refusing to run"; exit 1; fi
if curl -sf http://127.0.0.1:8090/health >/dev/null 2>&1; then log "something already on :8090; refusing to run"; exit 1; fi
touch /tmp/di-started-$LABEL-s500
log "start $LABEL"
PYTHONPATH=$HOME/di-engines/rsijev:$HOME/di-engines/srv $PY -u -m decision_index run --engine $ENGINE \
  --option script=$SCRIPT --option llama_url=http://127.0.0.1:8090 --option model=$LABEL --option log=/tmp/di-served-$LABEL.log \
  --edition 0.3 --suite-dir suite-0.3 --no-verify --rows $SAMPLE --out runs/$LABEL-s500 > /tmp/di-run-$LABEL.log 2>&1
log "run done: $(tail -1 /tmp/di-run-$LABEL.log | cut -c1-200)"
$PY ~/bin/di-sample-score.py $SAMPLE runs/$LABEL-s500/results.jsonl runs/$LABEL-s500 > /tmp/di-score-$LABEL-s500.json 2>&1
log "scored: $(head -c 300 /tmp/di-score-$LABEL-s500.json | tr -d '\n ')"
log "GPU-RSIJEV-DONE $LABEL"
