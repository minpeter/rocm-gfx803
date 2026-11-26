#!/bin/bash
# queue-file CPU lane: waits for the first CPU chain, then runs ~/di-cpu-queue.txt line by line
# (re-read every iteration so lines can be appended while running).
# line: label|engine-dir(abs or relative to ~/models/hf)|module:Class|threads|extra options
H=/home/<USER>/models/hf
Q=$HOME/di-cpu-queue.txt
until grep -q CPU-CHAIN-DONE /tmp/di-cpu-chain.log 2>/dev/null; do sleep 60; done
while :; do
  next=""
  while IFS="|" read -r label dir eng thr extra; do
    [ -z "$label" ] && continue; case "$label" in \#*) continue;; esac
    [ -s /tmp/di-score-${label}-s500.json ] && continue
    [ -e /tmp/di-started-${label}-s500 ] && continue
    next="$label|$dir|$eng|$thr|$extra"; break
  done < "$Q"
  [ -z "$next" ] && break
  IFS="|" read -r label dir eng thr extra <<<"$next"
  case "$dir" in /*) ;; *) dir="$H/$dir";; esac
  touch /tmp/di-started-${label}-s500
  ~/bin/di-cpu-run.sh "$label" "$dir" "$eng" "$thr" $extra
done
echo "$(date -u +%FT%TZ) CPU-QUEUE-DONE"
