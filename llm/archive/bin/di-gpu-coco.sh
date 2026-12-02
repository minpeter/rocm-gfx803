#!/bin/bash
# CoCo-Decision-4B Q8_0 GGUF on the RX570 (server already running on :8090 via dm-srv.sh coco-decision-4b-Q8_0.gguf 16384 8192).
# Same kit invocation as di-gpu-rerun2.sh; label carries the GGUF provenance.
set -u
cd ~/decision-index
SAMPLE=sample-500.jsonl.gz
PY=.venv/bin/python
LABEL=coco-decision-4b-2.3.0-q8gguf
log() { echo "$(date -u +%FT%TZ) $*" >> /tmp/di-gpu-coco.log; }
if systemctl is-active --quiet llama-server.service; then log "prod llama-server is active; refusing to run"; exit 1; fi
curl -sf http://127.0.0.1:8090/health >/dev/null || { log "no server on :8090"; exit 1; }
log "start $LABEL"
$PY -u -m decision_index run --engine http --option base_url=http://127.0.0.1:8090 --option model=$LABEL --option timeout=7200 \
  --edition 0.3 --suite-dir suite-0.3 --no-verify --rows $SAMPLE --out runs/$LABEL-s500 > /tmp/di-run-$LABEL.log 2>&1
log "run done: $(tail -1 /tmp/di-run-$LABEL.log | cut -c1-200)"
$PY ~/bin/di-sample-score.py $SAMPLE runs/$LABEL-s500/results.jsonl runs/$LABEL-s500 > /tmp/di-score-$LABEL-s500.json 2>&1
log "scored: $(head -c 300 /tmp/di-score-$LABEL-s500.json | tr -d '\n ')"
log "GPU-COCO-DONE"
