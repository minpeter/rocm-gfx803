#!/bin/bash
# CPU MoE chain (2026-10-19): one CPU MoE lane at a time, after the hand-started KnowLine-26B lane.
# Lane scripts are added by hand when ready; each is skipped when its score file exists. Log: /tmp/di-cpu-moe-chain.log
set -u
log() { echo "$(date -u +%FT%TZ) $*" >> /tmp/di-cpu-moe-chain.log; }
step() {   # step <label> <lane script>
  local label=$1 script=$2
  if [ -s /tmp/di-score-$label-s500.json ] && grep -q '"index"' /tmp/di-score-$label-s500.json; then log "skip $label (scored)"; return; fi
  if [ ! -x "$script" ]; then log "no lane script $script for $label yet"; return; fi
  log "begin $label: $script"
  bash "$script"
  log "end $label rc=$?: $(head -c 160 /tmp/di-score-$label-s500.json 2>/dev/null | tr -d '\n ')"
}
until grep -q "CPU-KNOWLINE26-DONE" /tmp/di-cpu-knowline26.log 2>/dev/null; do sleep 60; done
log "knowline26 done"
sleep 30
step span-02                 ~/bin/di-cpu-span02.sh
step xor-26b-a4b-v1.2        ~/bin/di-cpu-xor.sh
step jev-35b                 ~/bin/di-cpu-jev35b.sh
step knowline-35b-a3b-gen1   ~/bin/di-cpu-knowline35.sh
log "CPU-MOE-CHAIN-DONE"
