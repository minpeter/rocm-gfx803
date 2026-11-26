#!/bin/bash
# Cerno GGUF lane on the RX570: usage di-gpu-cerno.sh 9b|4b. The engine (cerno_engine:CernoGGUFEngine = vendor
# engine_llama + shim) spawns llama-server on :8090 via ~/di-engines/cerno/cerno-gpu.sh and kills it at the end.
# Log: /tmp/di-gpu-cerno.log, ends with GPU-CERNO-DONE. CERNO_UB (default 4096) / CERNO_CTX (default 32768) pass through.
set -u
SIZE=$(echo "${1:-9b}" | tr A-Z a-z)
case $SIZE in
  9b) LABEL=cerno-9b-q4km; GGUF=$HOME/models/cerno-9b.Q4_K_M.gguf ;;
  4b) LABEL=cerno-4b-q8;   GGUF=$HOME/models/cerno-4b.Q8_0.gguf ;;
  *) echo "usage: $0 9b|4b" >&2; exit 2 ;;
esac
cd ~/decision-index
SAMPLE=sample-500.jsonl.gz
PY=.venv/bin/python
export CERNO_SIZE=${SIZE^^} CERNO_DEV=gpu CERNO_UB=${CERNO_UB:-4096} CERNO_CTX=${CERNO_CTX:-32768}
ENGINE=cerno_engine:CernoGGUFEngine; SCRIPT=$HOME/di-engines/cerno/cerno-gpu.sh
log() { echo "$(date -u +%FT%TZ) $*" >> /tmp/di-gpu-cerno.log; }
if systemctl is-active --quiet llama-server.service; then log "prod llama-server is active; refusing to run"; exit 1; fi
if curl -sf http://127.0.0.1:8090/health >/dev/null 2>&1; then log "something already on :8090; refusing to run"; exit 1; fi
[ -s "$GGUF" ] || { log "missing $GGUF; refusing to run"; exit 1; }
touch /tmp/di-started-$LABEL-s500
log "start $LABEL ub=$CERNO_UB ctx=$CERNO_CTX"
PYTHONPATH=$HOME/di-engines/cerno:$HOME/di-engines/srv $PY -u -m decision_index run --engine $ENGINE \
  --option script=$SCRIPT --option base_url=http://127.0.0.1:8090 --option model=$HOME/models/hf/cerno-$SIZE \
  --option gguf=$GGUF --option log=/tmp/di-served-$LABEL.log \
  --edition 0.3 --suite-dir suite-0.3 --no-verify --rows $SAMPLE --out runs/$LABEL-s500 > /tmp/di-run-$LABEL.log 2>&1
rc=$?
log "run exit $rc rows=$(wc -l < runs/$LABEL-s500/results.jsonl 2>/dev/null): $(tail -1 /tmp/di-run-$LABEL.log | cut -c1-200)"
log "prefix cache: $(grep CERNO-CACHE /tmp/di-run-$LABEL.log | tail -1 | cut -c1-200)"
$PY ~/bin/di-sample-score.py $SAMPLE runs/$LABEL-s500/results.jsonl runs/$LABEL-s500 > /tmp/di-score-$LABEL-s500.json 2>/tmp/di-score-$LABEL.err
log "scored: $(head -c 300 /tmp/di-score-$LABEL-s500.json | tr -d '\n ')"
log "GPU-CERNO-DONE $LABEL rc=$rc"
