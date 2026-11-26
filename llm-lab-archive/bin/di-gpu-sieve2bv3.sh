#!/bin/bash
# Sieve-2B-v3 Q8_0 GGUF lane on the RX570: the engine spawns its own llama-server on :8090 (sieve2bv3-gpu.sh).
# usage: di-gpu-sieve2bv3.sh            run the sample-500 lane
#        di-gpu-sieve2bv3.sh --label    print the label and exit
set -u
LABEL=sieve-2b-v3-q8gguf
if [ "${1:-}" = --label ]; then echo $LABEL; exit 0; fi
cd ~/decision-index
SAMPLE=sample-500.jsonl.gz
PY=.venv/bin/python
ENGINE=sieve2bv3_engine:Sieve2BV3Engine; SCRIPT=$HOME/di-engines/sieve/sieve2bv3-gpu.sh
LOG=/tmp/di-gpu-sieve2bv3.log
log() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
if systemctl is-active --quiet llama-server.service; then log "prod llama-server is active; refusing to run"; log "GPU-SIEVE2BV3-DONE $LABEL rc=1"; exit 1; fi
if curl -sf http://127.0.0.1:8090/health >/dev/null 2>&1; then log "something already on :8090; refusing to run"; log "GPU-SIEVE2BV3-DONE $LABEL rc=1"; exit 1; fi
touch /tmp/di-started-$LABEL-s500
log "start $LABEL"
PYTHONPATH=$HOME/di-engines/sieve:$HOME/di-engines/srv $PY -u -m decision_index run --engine $ENGINE \
  --option script=$SCRIPT --option llama_url=http://127.0.0.1:8090 --option model=$LABEL --option log=/tmp/di-served-$LABEL.log \
  --edition 0.3 --suite-dir suite-0.3 --no-verify --rows $SAMPLE --out runs/$LABEL-s500 > /tmp/di-run-$LABEL.log 2>&1
RC=$?
log "run done rc=$RC: $(tail -1 /tmp/di-run-$LABEL.log | cut -c1-200)"
# the engine kills its server on close(); make sure nothing of ours is left on :8090 (explicit pids only)
for pid in $(ps -u "$USER" -o pid=,args= | grep "llama-server --host 127.0.0.1 --port 8090 -m $HOME/models/sieve-2b-v3-Q8_0.gguf" | grep -v grep | awk '{print $1}'); do
  log "killing leftover llama-server pid $pid"; kill "$pid"
done
$PY ~/bin/di-sample-score.py $SAMPLE runs/$LABEL-s500/results.jsonl runs/$LABEL-s500 > /tmp/di-score-$LABEL-s500.json 2>&1
SRC=$?
[ $RC = 0 ] && RC=$SRC
log "scored: $(head -c 300 /tmp/di-score-$LABEL-s500.json | tr -d '\n ')"
log "GPU-SIEVE2BV3-DONE $LABEL rc=$RC"
exit $RC
