#!/bin/bash
# Public-benchmark queue over the Pareto models (one GPU stack at a time). Log: /tmp/s1-queue.log
set -u
log() { echo "$(date -u +%FT%TZ) $*" >> /tmp/s1-queue.log; }
# wait for the hand-started StartLux 4B td/jev run to finish and free the stack
while ! grep -q "done startlux-4b" /tmp/td-startlux-4b.log 2>/dev/null; do sleep 30; done
sleep 10
SL() { echo "STARTLUX_SIZE=$1 STARTLUX_DEV=gpu STARTLUX_UB=$2 bash $HOME/di-engines/startlux/startlux-gpu.sh"; }
OJ() { echo "ONEJEV_SIZE=$1 ONEJEV_DEV=gpu ONEJEV_UB=8192 ONEJEV_LABEL=$2 bash $HOME/di-engines/onejev16/onejev16-gpu.sh"; }
run() { log "chain start $1"; bash ~/bin/s1-chain.sh "$@"; log "chain end $1: $(tail -1 /tmp/s1-chain-$1.log)"; sleep 5; }
run startlux-4b   StartLux-Decision-v1.1-4B-Instant http://127.0.0.1:8100 "$(SL 4B 16384)"
run startlux-9b   StartLux-Decision-v1.1-9B-Instant http://127.0.0.1:8100 "$(SL 9B 8192)"
run onejev16-4b   onejev16-4b   http://127.0.0.1:8100 "$(OJ 4B onejev16-4b)"
run startlux-2b   StartLux-Decision-v1.1-2B-Instant http://127.0.0.1:8100 "$(SL 2B 16384)"
run onejev16-0.8b onejev16-0.8b http://127.0.0.1:8100 "$(OJ 0.8B onejev16-0.8b)"
log "S1-QUEUE-DONE"
