#!/bin/bash
# Run the public-benchmark trio (typed-decisions + JevBench, Korean A sample, S1MB english-v1 --limit N)
# on one /v1/systemone stack, one model at a time.
# usage: s1-chain.sh <label> <served_model> <url> <stack-cmd> [steps=td,jev,kjev,s1mb] [s1mb_limit=20]
#   stack-cmd: a bash command line that starts the stack and keeps running (killed as a process group at the end).
# Log: /tmp/s1-chain-<label>.log (ends with S1-CHAIN-DONE). Skips a step whose summary already exists.
set -u
L=$1; SM=$2; URL=$3; STACK=$4; STEPS=${5:-td,jev,kjev,s1mb}; LIM=${6:-20}
LOG=/tmp/s1-chain-$L.log
log() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
export PATH=$HOME/.local/bin:$PATH S1_URL=$URL/v1/systemone
if systemctl is-active --quiet llama-server.service; then log "prod llama-server active; refusing"; log "S1-CHAIN-DONE $L rc=1"; exit 1; fi
for p in 8090 8100; do curl -s -o /dev/null -m 2 http://127.0.0.1:$p/ && { log "something on :$p; refusing"; log "S1-CHAIN-DONE $L rc=1"; exit 1; }; done
setsid bash -c "$STACK" > /tmp/s1-stack-$L.log 2>&1 &
SP=$!
log "stack starting pid $SP: $STACK"
for i in $(seq 1 900); do curl -s -o /dev/null -m 2 $URL/ && break; kill -0 $SP 2>/dev/null || { log "stack died"; log "S1-CHAIN-DONE $L rc=1"; exit 1; }; sleep 2; done
# warm-up + shape probe
curl -s -m 600 -X POST $S1_URL -H 'content-type: application/json' -d '{"state":"The sky is blue.","questions":{"q":{"type":"noul","instructions":"Is the sky blue?"}}}' | head -c 300 >> $LOG; echo >> $LOG
log "stack up"
for s in ${STEPS//,/ }; do
  case $s in
    td)   [ -s /tmp/td-$L-summary.json ] && { log "skip td"; continue; }; log "td start"; python3 ~/bin/td-bench.py $L > /tmp/td-$L.out 2> /tmp/td-$L.err; log "td done rc=$? $(python3 -c "import json;s=json.load(open('/tmp/td-$L-summary.json'));print('acc',s['acc'],'kl',s['kl'],'brier',s['brier'],'ece',s['ece'],'p50',round(s['latency_s']['p50'],2),'wall',round(s['latency_s']['wall']))" 2>&1)" ;;
    jev)  [ -s /tmp/jev-$L-summary.json ] && { log "skip jev"; continue; }; log "jev start"; python3 ~/bin/jev-bench.py $L > /tmp/jev-$L.out 2> /tmp/jev-$L.err; log "jev done rc=$? $(python3 -c "import json;s=json.load(open('/tmp/jev-$L-summary.json'));print('acc',round(s['accuracy'],4),'macro',round(s['macro_family_accuracy'],4),'p50',round(s['latency_s']['p50'],2),'wall',round(s['latency_s']['wall']))" 2>&1)" ;;
    kjev) [ -s /tmp/kjev-$L-summary.json ] && { log "skip kjev"; continue; }; log "kjev start"; python3 ~/bin/kjev-bench.py $L /tmp/kjev-a-sample.jsonl /tmp/kjev-a-counts.json > /tmp/kjev-$L.out 2> /tmp/kjev-$L.err; log "kjev done rc=$? $(python3 -c "import json;s=json.load(open('/tmp/kjev-$L-summary.json'));print('acc_pooled',s['acc_pooled_est'],'flat',s['acc_flat'],'err',s['errors'],'inv',s['invalid'],'p50',round(s['latency_s']['p50'],2),'wall',round(s['latency_s']['wall']))" 2>&1)" ;;
    s1mb) RID=$L-en-lim$LIM; [ -d ~/S1MB/evaluator/data/results/$RID ] && { log "skip s1mb ($RID exists)"; continue; }; log "s1mb start $RID"
          (cd ~/S1MB/evaluator && uv run s1mb run --adapter llama-cpp --model local/$L --revision local-gguf \
            --adapter-kwargs "{\"base_url\":\"$URL\",\"served_model\":\"$SM\",\"timeout\":1800,\"case_batch_size\":1,\"runtime_settings\":{\"backend\":\"$(echo "$STACK" | cut -c1-120 | tr '"' "'")\"}}" \
            --category english-v1 --limit $LIM --offline-dataset --run-id $RID > /tmp/s1mb-$L.out 2>&1); log "s1mb done rc=$? $(tail -1 /tmp/s1mb-$L.out | cut -c1-200)" ;;
    *) log "unknown step $s" ;;
  esac
done
kill -- -$SP 2>/dev/null; sleep 5; kill -9 -- -$SP 2>/dev/null
for pid in $(ps -u "$USER" -o pid=,args= | grep "[l]lama-server" | awk '{print $1}'); do log "killing leftover llama-server $pid"; kill $pid; done
log "S1-CHAIN-DONE $L rc=0"
