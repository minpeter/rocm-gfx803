#!/bin/bash
# GPU chain for the new-model survey (2026-10-19). Runs the lanes one after another on the RX570, each lane script
# blocks until its run is scored. Waits for the running StartLux 4B lane first. Log: /tmp/di-chain-new.log.
# Each step is skipped when its score file already exists (so the chain can be restarted).
set -u
log() { echo "$(date -u +%FT%TZ) $*" >> /tmp/di-chain-new.log; }
wait_free() {   # wait until nothing answers on :8090/:8100 and no kit run is alive
  while curl -sf http://127.0.0.1:8090/health >/dev/null 2>&1 || curl -s -o /dev/null http://127.0.0.1:8100/ 2>/dev/null; do sleep 10; done
  sleep 5
}
step() {   # step <label> <command...>
  local label=$1; shift
  if [ -s /tmp/di-score-$label-s500.json ] && grep -q '"index"' /tmp/di-score-$label-s500.json; then log "skip $label (scored)"; return; fi
  wait_free
  log "begin $label: $*"
  "$@"
  log "end $label: $(head -c 160 /tmp/di-score-$label-s500.json 2>/dev/null | tr -d '\n ')"
}
# 0. the StartLux 4B lane started by hand
until grep -q "GPU-STARTLUX-DONE startlux-v1.1-4b" /tmp/di-gpu-startlux.log 2>/dev/null; do sleep 30; done
log "startlux 4B done"
step onejev1.6-9b                      bash ~/bin/di-gpu-onejev16.sh 9B
step startlux-v1.1-9b-instant-q4km     bash ~/bin/di-gpu-startlux.sh 9B
step pplx-decider-flash-v1.2-q8gguf-split env PPLX_SPLIT=1 PPLX_UB=16384 bash ~/bin/di-gpu-pplx.sh
step onejev1.6-4b                      bash ~/bin/di-gpu-onejev16.sh 4B
step cerno-9b-q4km                     env CERNO_CTX=16384 bash ~/bin/di-gpu-cerno.sh 9b
step cerno-4b-q8                       bash ~/bin/di-gpu-cerno.sh 4b
step aurelis-2b-q8                     bash ~/bin/di-gpu-aurelis.sh 2b
step startlux-v1.1-2b-instant-q8       bash ~/bin/di-gpu-startlux.sh 2B
step startlux-v1.1-0.8b-instant-q8     bash ~/bin/di-gpu-startlux.sh 0.8B
step onejev1.6-0.8b                    bash ~/bin/di-gpu-onejev16.sh 0.8B
# lanes that need engine work; their scripts are added by hand when ready (the chain re-checks for them at the end)
for extra in coco24 sieve2bv3 verdin; do
  if [ -x ~/bin/di-gpu-$extra.sh ]; then
    label=$(bash ~/bin/di-gpu-$extra.sh --label 2>/dev/null || echo $extra)
    step "$label" bash ~/bin/di-gpu-$extra.sh
  else
    log "no lane script for $extra yet"
  fi
done
log "CHAIN-NEW-DONE"
