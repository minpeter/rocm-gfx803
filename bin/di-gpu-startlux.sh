#!/bin/bash
# StartLux-Decision v1.1 Instant GGUF lane on the RX570: ServedEngine spawns startlux-gpu.sh
# (llama-server :8090 -> startlux-decide serve --backend llamacpp :8100, /v1/systemone).
# Usage: di-gpu-startlux.sh [4B|9B|2B|0.8B]   (default 4B)
# Log: /tmp/di-gpu-startlux.log, ends with GPU-STARTLUX-DONE. STARTLUX_UB = ubatch = longest prompt accepted
# (default 16384, 9B: 8192); longer prompts come back as Unsupported rows.
set -u
cd ~/decision-index
SAMPLE=sample-500.jsonl.gz
PY=.venv/bin/python
SIZE=${1:-4B}
case $SIZE in
  9B) Q=q4km; DEF_UB=8192 ;;
  4B|2B|0.8B) Q=q8; DEF_UB=16384 ;;
  *) echo "usage: $0 [4B|9B|2B|0.8B]" >&2; exit 2 ;;
esac
export STARTLUX_SIZE=$SIZE STARTLUX_DEV=gpu STARTLUX_UB=${STARTLUX_UB:-$DEF_UB}
LABEL=startlux-v1.1-$(echo $SIZE | tr A-Z a-z)-instant-$Q
ENGINE=srv_engine:ServedEngine; SCRIPT=$HOME/di-engines/startlux/startlux-gpu.sh
log() { echo "$(date -u +%FT%TZ) $*" >> /tmp/di-gpu-startlux.log; }
if systemctl is-active --quiet llama-server.service; then log "prod llama-server is active; refusing to run"; exit 1; fi
if curl -sf http://127.0.0.1:8090/health >/dev/null 2>&1; then log "something already on :8090; refusing to run"; exit 1; fi
if curl -s -o /dev/null http://127.0.0.1:8100/ 2>/dev/null; then log "something already on :8100; refusing to run"; exit 1; fi
touch /tmp/di-started-$LABEL-s500
log "start $LABEL ub=$STARTLUX_UB"
PYTHONPATH=$HOME/di-engines/srv $PY -u -m decision_index run --engine $ENGINE \
  --option script=$SCRIPT --option base_url=http://127.0.0.1:8100 --option model=$LABEL \
  --option log=/tmp/di-served-$LABEL.log --option timeout=3600 \
  --edition 0.3 --suite-dir suite-0.3 --no-verify --rows $SAMPLE --out runs/$LABEL-s500 > /tmp/di-run-$LABEL.log 2>&1
rc=$?
log "run exit $rc rows=$(wc -l < runs/$LABEL-s500/results.jsonl 2>/dev/null): $(tail -1 /tmp/di-run-$LABEL.log | cut -c1-200)"
$PY ~/bin/di-sample-score.py $SAMPLE runs/$LABEL-s500/results.jsonl runs/$LABEL-s500 > /tmp/di-score-$LABEL-s500.json 2>/tmp/di-score-$LABEL.err
log "scored: $(head -c 300 /tmp/di-score-$LABEL-s500.json | tr -d '\n ')"
log "GPU-STARTLUX-DONE $LABEL rc=$rc"
