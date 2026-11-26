#!/bin/bash
# After the 2B GPU lane: 4B mixed validation (GPU part), then the 4B GPU lane once validation is on its CPU reference.
set -u
log() { echo "$(date -u +%FT%TZ) $*" >> /tmp/sieve-chain.log; }
cd ~/decision-index
log "waiting for the 2B lane"
until grep -q "GPU-SIEVE-DONE sieve-2b-v2-q8gguf" /tmp/di-gpu-sieve.log 2>/dev/null; do sleep 30; done
sleep 5
log "2B lane done; 4B mixed validation"
(setsid nohup .venv/bin/python -u ~/di-engines/sieve/validate.py 4b sample-500.jsonl.gz 7 4 mix > /tmp/sieve-validate-4b-mix.log 2>&1 < /dev/null &)
until grep -q "loading HF reference\|Traceback" /tmp/sieve-validate-4b-mix.log 2>/dev/null; do sleep 10; done
if grep -q Traceback /tmp/sieve-validate-4b-mix.log; then log "4B validation crashed before the server part finished; not starting the lane"; exit 1; fi
sleep 10
until ! curl -sf http://127.0.0.1:8090/health >/dev/null 2>&1; do sleep 5; done
log "4B validation on its CPU reference; starting the 4B lane"
~/bin/di-gpu-sieve.sh 4b
log "chain done"
