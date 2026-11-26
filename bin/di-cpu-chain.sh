#!/bin/bash
# sequential CPU lane; each line: label|dir|module:Class|threads|extra options
H=/home/<USER>/models/hf
while IFS="|" read -r label dir eng thr extra; do
  [ -z "$label" ] && continue; case "$label" in \#*) continue;; esac
  [ -s /tmp/di-score-${label}-s500.json ] && { echo "skip $label (scored)"; continue; }
  ~/bin/di-cpu-run.sh "$label" "$H/$dir" "$eng" "$thr" $extra
done <<"LIST"
crivo-32m|crivo-32m|decision_index_engine:DecisionEngine2|10|
tasksource-decider-nano-v4|tasksource-decider-nano|decision_index_engine:DeciderEngine|10|--option repo=/home/<USER>/models/hf/tasksource-decider-nano
dinah-0|dinah-0|decision_index_engine:DinahEngine|10|--option repo=/home/<USER>/models/hf/dinah-0
sifr-0.8b-v3.1|sifr-0.8b-v3|sifr_engine:SifrEngine|10|--option model=/home/<USER>/models/hf/sifr-0.8b-v3 --option dtype=float32
LIST
echo "$(date -u +%FT%TZ) CPU-CHAIN-DONE"
