#!/bin/bash
# Aurelis 2B Q8_0 GGUF lane on the RX570: the engine spawns its own llama-server on :8090 (aurelis-gpu.sh).
# Usage: di-gpu-aurelis.sh [size] (only 2b exists). Log: /tmp/di-gpu-aurelis.log, ends with GPU-AURELIS-DONE.
# AURELIS_UB (default 4096) = server ubatch, AURELIS_CTX (default 16384 = public run window).
set -u
cd ~/decision-index
SIZE=${1:-2b}
SAMPLE=sample-500.jsonl.gz
PY=.venv/bin/python
export AURELIS_UB=${AURELIS_UB:-4096} AURELIS_CTX=${AURELIS_CTX:-16384} AURELIS_DEV=gpu
LABEL=aurelis-$SIZE-q8; ENGINE=aurelis_engine:AurelisEngine; SCRIPT=$HOME/di-engines/aurelis/aurelis-gpu.sh
export AURELIS_MODEL=$HOME/models/aurelis-$SIZE-q8_0.gguf
log() { echo "$(date -u +%FT%TZ) $*" >> /tmp/di-gpu-aurelis.log; }
if [ ! -s "$AURELIS_MODEL" ]; then log "no $AURELIS_MODEL"; log "GPU-AURELIS-DONE $LABEL rc=2"; exit 2; fi
if systemctl is-active --quiet llama-server.service; then log "prod llama-server is active; refusing to run"; exit 1; fi
if curl -sf http://127.0.0.1:8090/health >/dev/null 2>&1; then log "something already on :8090; refusing to run"; exit 1; fi
touch /tmp/di-started-$LABEL-s500
log "start $LABEL ub=$AURELIS_UB ctx=$AURELIS_CTX"
PYTHONPATH=$HOME/di-engines/aurelis:$HOME/di-engines/srv $PY -u -m decision_index run --engine $ENGINE \
  --option script=$SCRIPT --option llama_url=http://127.0.0.1:8090 --option model=$LABEL \
  --option log=/tmp/di-served-$LABEL.log --option timeout=3600 \
  --edition 0.3 --suite-dir suite-0.3 --no-verify --rows $SAMPLE --out runs/$LABEL-s500 > /tmp/di-run-$LABEL.log 2>&1
rc=$?
log "run exit $rc rows=$(wc -l < runs/$LABEL-s500/results.jsonl 2>/dev/null): $(tail -1 /tmp/di-run-$LABEL.log | cut -c1-200)"
$PY ~/bin/di-sample-score.py $SAMPLE runs/$LABEL-s500/results.jsonl runs/$LABEL-s500 > /tmp/di-score-$LABEL-s500.json 2>/tmp/di-score-$LABEL.err
log "scored: $(head -c 300 /tmp/di-score-$LABEL-s500.json | tr -d '\n ')"
log "GPU-AURELIS-DONE $LABEL rc=$rc"
