#!/bin/bash
# Lux 9B: re-run the 11 POP909-CL rows that failed with "question and its options (4884 tokens) are too large
# ... batch size 4096". Waits for the pplx chain (CHAIN-EXIT in /tmp/pplx-chain.log), then starts the vendor-fork
# server with ub 8192 and resumes the kit run (error rows only). Log: /tmp/lux-rerun.log, ends LUX-RERUN-EXIT <rc>.
set -u
L=/tmp/lux-rerun.log
log() { echo "$(date -u +%FT%TZ) $*" >> $L; }
cd ~/decision-index
PY=.venv/bin/python
SAMPLE=sample-500.jsonl.gz
label=lux-9b
srv_pid() { ps -u "$USER" -o pid,args | grep "[l]lama-server --host 127.0.0.1 --port 8090" | grep -v "sh -c" | awk '{print $1}'; }

while ! grep -q CHAIN-EXIT /tmp/pplx-chain.log 2>/dev/null; do sleep 60; done
log "pplx chain: $(tail -1 /tmp/pplx-chain.log)"
if systemctl is-active --quiet llama-server.service; then log "prod llama-server active; abort"; echo "LUX-RERUN-EXIT 1" >> $L; exit 1; fi
if [ -n "$(srv_pid)" ] || curl -sf http://127.0.0.1:8090/health >/dev/null 2>&1; then log "port 8090 busy ($(srv_pid)); abort"; echo "LUX-RERUN-EXIT 2" >> $L; exit 2; fi

cp runs/$label-s500/results.jsonl /tmp/lux-9b-results.before-rerun.jsonl
up=0
for UB in 8192 6144; do
  (setsid nohup sg render -c "$HOME/llama.cpp-decision2/build/bin/llama-server --host 127.0.0.1 --port 8090 -m $HOME/models/Decision-2.0-Lux-9B-Q4_K_M.gguf -ngl 99 -t 4 -fa on -c 16384 -b $UB -ub $UB --parallel 1 -lv 2" > /tmp/dm-di-lux-9b.rerun-$UB.log 2>&1 < /dev/null &)
  for i in $(seq 1 120); do
    sleep 5
    if curl -sf http://127.0.0.1:8090/health >/dev/null 2>&1; then up=1; break; fi
    [ -z "$(srv_pid)" ] && break
  done
  if [ $up -eq 1 ]; then log "lux server up ub=$UB"; break; fi
  log "lux server failed ub=$UB: $(grep -E ' E ' /tmp/dm-di-lux-9b.rerun-$UB.log | tail -1 | cut -c1-200)"
  for p in $(srv_pid); do kill -9 $p; done; sleep 5
done
if [ $up -ne 1 ]; then echo "LUX-RERUN-EXIT 3" >> $L; exit 3; fi

$PY -u -m decision_index run --engine http --option base_url=http://127.0.0.1:8090 --option model=$label --option timeout=7200 \
  --edition 0.3 --suite-dir suite-0.3 --no-verify --rows $SAMPLE --out runs/$label-s500 > /tmp/di-run-$label.rerun.log 2>&1
rc=$?
log "run exit $rc: $(tail -1 /tmp/di-run-$label.rerun.log | cut -c1-200)"
$PY ~/bin/di-sample-score.py $SAMPLE runs/$label-s500/results.jsonl runs/$label-s500 > /tmp/di-score-$label-s500.json 2>/tmp/di-score-$label.err
log "score: $(head -c 200 /tmp/di-score-$label-s500.json | tr -d '\n ')"
for p in $(srv_pid); do kill $p; done
sleep 3
echo "LUX-RERUN-EXIT $rc" >> $L
