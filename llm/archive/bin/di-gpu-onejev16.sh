#!/bin/bash
# OneJev1.6 GGUF lane on the RX570: usage di-gpu-onejev16.sh [9B|4B|0.8B] (default 9B).
# Stack (spawned by srv_engine:ServedEngine): llama-server :8090 -> qev 0.1.4 serve :8100 (/v1/systemone), see
# ~/di-engines/onejev16/onejev16-gpu.sh. Log /tmp/di-gpu-onejev16.log, ends with GPU-ONEJEV16-DONE <label> rc=<rc>.
# ONEJEV_UB (default 8192) = llama-server batch/ubatch (speed/VRAM only: the model is causal, longer prompts are chunked).
set -u
cd ~/decision-index
SAMPLE=sample-500.jsonl.gz
PY=.venv/bin/python
SIZE=${1:-9B}
case $SIZE in 9B|4B|0.8B) ;; *) echo "usage: $0 [9B|4B|0.8B]"; exit 2 ;; esac
export ONEJEV_SIZE=$SIZE ONEJEV_DEV=gpu ONEJEV_UB=${ONEJEV_UB:-8192}
LABEL=onejev1.6-$(echo "$SIZE" | tr 'A-Z' 'a-z')
export ONEJEV_LABEL=$LABEL   # qev --name must equal the kit's model option (else 404)
ENGINE=srv_engine:ServedEngine; SCRIPT=$HOME/di-engines/onejev16/onejev16-gpu.sh
log() { echo "$(date -u +%FT%TZ) $*" >> /tmp/di-gpu-onejev16.log; }
if systemctl is-active --quiet llama-server.service; then log "prod llama-server is active; refusing to run"; exit 1; fi
if curl -sf http://127.0.0.1:8090/health >/dev/null 2>&1; then log "something already on :8090; refusing to run"; exit 1; fi
if curl -s -o /dev/null http://127.0.0.1:8100/ 2>/dev/null; then log "something already on :8100; refusing to run"; exit 1; fi
touch /tmp/di-started-$LABEL-s500
log "start $LABEL ub=$ONEJEV_UB"
PYTHONPATH=$HOME/di-engines/srv $PY -u -m decision_index run --engine $ENGINE \
  --option script=$SCRIPT --option base_url=http://127.0.0.1:8100 --option model=$LABEL \
  --option log=/tmp/di-served-$LABEL.log --option timeout=3600 \
  --edition 0.3 --suite-dir suite-0.3 --no-verify --rows $SAMPLE --out runs/$LABEL-s500 > /tmp/di-run-$LABEL.log 2>&1
rc=$?
log "run exit $rc rows=$(wc -l < runs/$LABEL-s500/results.jsonl 2>/dev/null): $(tail -1 /tmp/di-run-$LABEL.log | cut -c1-200)"
$PY ~/bin/di-sample-score.py $SAMPLE runs/$LABEL-s500/results.jsonl runs/$LABEL-s500 > /tmp/di-score-$LABEL-s500.json 2>/tmp/di-score-$LABEL.err
log "scored: $(head -c 300 /tmp/di-score-$LABEL-s500.json | tr -d '\n ')"
log "GPU-ONEJEV16-DONE $LABEL rc=$rc"
