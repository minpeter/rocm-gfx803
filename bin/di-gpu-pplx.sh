#!/bin/bash
# pplx-decider-flash-v1.2 Q8_0 GGUF lane on the RX570: the engine spawns its own llama-server on :8090.
# Log: /tmp/di-gpu-pplx.log, ends with GPU-PPLX-DONE. PPLX_UB (default 16384) is the server ubatch = max sequence.
set -u
cd ~/decision-index
SAMPLE=sample-500.jsonl.gz
PY=.venv/bin/python
export PPLX_UB=${PPLX_UB:-16384}
LABEL=pplx-decider-flash-v1.2-q8gguf; ENGINE=pplx_engine:PplxFlashEngine; SCRIPT=$HOME/di-engines/pplx/pplx-gpu.sh
# PPLX_SPLIT=1: one question per sequence (the board's one-question mode), label suffix -split
SPLIT=${PPLX_SPLIT:-0}; [ "$SPLIT" = 1 ] && LABEL=$LABEL-split
log() { echo "$(date -u +%FT%TZ) $*" >> /tmp/di-gpu-pplx.log; }
if systemctl is-active --quiet llama-server.service; then log "prod llama-server is active; refusing to run"; exit 1; fi
if curl -sf http://127.0.0.1:8090/health >/dev/null 2>&1; then log "something already on :8090; refusing to run"; exit 1; fi
touch /tmp/di-started-$LABEL-s500
log "start $LABEL ub=$PPLX_UB split=$SPLIT"
PYTHONPATH=$HOME/di-engines/pplx:$HOME/di-engines/srv $PY -u -m decision_index run --engine $ENGINE \
  --option script=$SCRIPT --option llama_url=http://127.0.0.1:8090 --option model=$LABEL --option max_length=$PPLX_UB \
  --option log=/tmp/di-served-$LABEL.log --option timeout=3600 --option split=$SPLIT \
  --edition 0.3 --suite-dir suite-0.3 --no-verify --rows $SAMPLE --out runs/$LABEL-s500 > /tmp/di-run-$LABEL.log 2>&1
rc=$?
log "run exit $rc rows=$(wc -l < runs/$LABEL-s500/results.jsonl 2>/dev/null): $(tail -1 /tmp/di-run-$LABEL.log | cut -c1-200)"
$PY ~/bin/di-sample-score.py $SAMPLE runs/$LABEL-s500/results.jsonl runs/$LABEL-s500 > /tmp/di-score-$LABEL-s500.json 2>/tmp/di-score-$LABEL.err
log "scored: $(head -c 300 /tmp/di-score-$LABEL-s500.json | tr -d '\n ')"
log "GPU-PPLX-DONE $LABEL rc=$rc"
