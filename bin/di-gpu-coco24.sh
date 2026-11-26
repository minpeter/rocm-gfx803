#!/bin/bash
# CoCo-Decision-2.4-4B Q8_0 GGUF lane on the RX570 (Decision Index 0.3, sample-500).
# Spawns its own llama-server on :8090 (Vulkan via sg render, flags as ~/bin/dm-srv.sh used for 2.3.0), which serves
# the native /v1/systemone endpoint (decision metadata qwen35.decision.* in the GGUF, server-decision.cpp patch),
# runs the kit with the http engine, scores, kills its server.
#   bash ~/bin/di-gpu-coco24.sh --label   -> prints the label, does nothing else
#   bash ~/bin/di-gpu-coco24.sh           -> full lane
# Env: COCO_GGUF (model file), COCO_UB (default 8192 = batch/ubatch, as the 2.3.0 run that answered 541/541 rows;
# the model is non-causal, so do not lower it unless VRAM forces you to).
# Test-only env (the chain sets none of them): COCO_PORT (default 8090), COCO_SRV_ARGS (default "-ngl 99"),
# COCO_ROWS (default sample-500.jsonl.gz), COCO_SUFFIX (appended to the label for out dir/score/marker names).
# Log /tmp/di-gpu-coco24.log, last line GPU-COCO24-DONE <label> rc=<rc>.
set -u
LABEL=coco-decision-2.4-4b-q8gguf
if [ "${1:-}" = "--label" ]; then echo "$LABEL"; exit 0; fi
cd ~/decision-index || exit 1
PY=.venv/bin/python
SAMPLE=sample-500.jsonl.gz
ROWS=${COCO_ROWS:-$SAMPLE}
LABEL=$LABEL${COCO_SUFFIX:-}
M=${COCO_GGUF:-$HOME/models/coco-decision-2.4-4b-Q8_0.gguf}
UB=${COCO_UB:-8192}
PORT=${COCO_PORT:-8090}
SRV_ARGS=${COCO_SRV_ARGS:--ngl 99}
LOG=/tmp/di-gpu-coco24${COCO_SUFFIX:-}.log
SRV_LOG=/tmp/di-served-$LABEL.log
URL=http://127.0.0.1:$PORT
log() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
if systemctl is-active --quiet llama-server.service; then log "prod llama-server is active; refusing to run"; exit 1; fi
if curl -sf $URL/health >/dev/null 2>&1; then log "something already on :$PORT; refusing to run"; exit 1; fi
[ -s "$M" ] || { log "model file $M missing"; log "GPU-COCO24-DONE $LABEL rc=1"; exit 1; }
touch /tmp/di-started-$LABEL-s500
log "start $LABEL model=$M ub=$UB port=$PORT srv_args=$SRV_ARGS rows=$ROWS"

# server in its own process group (setsid execs in place: $! is the group leader); killed by explicit pgid
setsid sg render -c "$HOME/llama.cpp/build/bin/llama-server --host 127.0.0.1 --port $PORT -m $M $SRV_ARGS -t 4 -fa on -c 16384 -b $UB -ub $UB --parallel 1 --no-webui" \
  > $SRV_LOG 2>&1 < /dev/null &
SRV=$!
stop_srv() {
  [ -n "${SRV:-}" ] || return
  kill -TERM -- -$SRV 2>/dev/null
  for i in $(seq 1 20); do kill -0 -- -$SRV 2>/dev/null || break; sleep 1; done
  kill -KILL -- -$SRV 2>/dev/null
  log "server group $SRV stopped"
  SRV=
}
trap 'stop_srv; log "GPU-COCO24-DONE $LABEL rc=130"; exit 130' INT TERM
up=0
for i in $(seq 1 120); do
  sleep 3
  curl -sf $URL/health >/dev/null 2>&1 && { up=1; break; }
  kill -0 $SRV 2>/dev/null || break
done
if [ $up != 1 ]; then
  log "server failed to come up: $(grep -E ' E |error' $SRV_LOG | tail -2 | cut -c1-200)"
  stop_srv; log "GPU-COCO24-DONE $LABEL rc=1"; exit 1
fi
log "server up pgid=$SRV"
$PY -u -m decision_index run --engine http --option base_url=$URL --option model=$LABEL --option timeout=7200 \
  --edition 0.3 --suite-dir suite-0.3 --no-verify --rows $ROWS --out runs/$LABEL-s500 > /tmp/di-run-$LABEL.log 2>&1
rc=$?
stop_srv
log "run exit $rc rows=$(wc -l < runs/$LABEL-s500/results.jsonl 2>/dev/null): $(tail -1 /tmp/di-run-$LABEL.log | cut -c1-200)"
$PY ~/bin/di-sample-score.py $SAMPLE runs/$LABEL-s500/results.jsonl runs/$LABEL-s500 > /tmp/di-score-$LABEL-s500.json 2>/tmp/di-score-$LABEL.err
log "scored: $(head -c 300 /tmp/di-score-$LABEL-s500.json | tr -d '\n ')"
log "GPU-COCO24-DONE $LABEL rc=$rc"
