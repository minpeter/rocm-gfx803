#!/bin/bash
# Convert the two pplx-decider-layout 27B decision checkpoints to Q8_0 GGUF once their downloads finish.
# Uses the local llama.cpp converter (conversion/pplx_decider.py patched for the text-only Darwin layout).
# Output written to <out>.tmp then renamed, so server scripts can wait on the final name.
set -u
PY=$HOME/decision-index/.venv/bin/python
cd ~/llama.cpp
conv() { # name src-dir out
  local name=$1 src=$2 out=$3
  [ -s "$out" ] && { echo "skip $out"; return; }
  until grep -q ALL-DONE "$4" 2>/dev/null; do sleep 60; done
  echo "$(date -u +%FT%TZ) convert $name"
  nice -n 10 $PY convert_hf_to_gguf.py "$src" --outtype q8_0 --outfile "$out.tmp" > /tmp/convert-$name.log 2>&1 \
    && mv "$out.tmp" "$out" && echo "$(date -u +%FT%TZ) done $name $(du -h "$out" | cut -f1)" \
    || echo "$(date -u +%FT%TZ) FAILED $name (see /tmp/convert-$name.log)"
}
conv darwin ~/models/hf/darwin-27b-ztc ~/models/darwin-27b-ztc-Q8_0.gguf /tmp/dl-big4.log
conv matilda ~/models/hf/matilda-jev-v1.5 ~/models/matilda-jev-v1.5-Q8_0.gguf /tmp/dl-big5.log
echo CONVERT-DONE
