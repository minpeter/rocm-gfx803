#!/usr/bin/env bash
# hybrid-diag.sh: Qwen3.6-35B-A3B Vulkan hybrid config sweep + per-op Vulkan perf log.
# usage: hybrid-diag.sh [sweep|perflog|all]   (env M= model path)
set -u
B=$HOME/llama.cpp/build/bin
M=${M:-$HOME/models/Qwen3.6-35B-A3B-Q4_K_M.gguf}
OUT=${OUT:-/tmp/hybrid-diag.$(date +%H%M%S).log}
MODE=${1:-all}

run() { # run <label> [ENV=VAL ...] -- <llama-bench args>
  local L=$1; shift
  local envs=()
  while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  echo "### $L :: env[${envs[*]:-}] :: $*" | tee -a "$OUT"
  env "${envs[@]}" sg render -c "$B/llama-bench -m $M -p 128 -n 64 -fa 1 -r 2 -o md $*" 2>/tmp/hd-err.log \
    | grep -E "pp128|tg64" | sed 's/^/    /' | tee -a "$OUT"
  grep -iE "out of memory|failed|error" /tmp/hd-err.log | head -2 | sed 's/^/    ERR: /' | tee -a "$OUT"
}

if [ "$MODE" = sweep ] || [ "$MODE" = all ]; then
  run base-ncmoe40-t12            -- -ngl 99 -ncmoe 40 -t 12
  run gfxqueue-ncmoe40-t12        GGML_VK_ALLOW_GRAPHICS_QUEUE=1 -- -ngl 99 -ncmoe 40 -t 12
  run omp-passive-ncmoe40-t12     OMP_WAIT_POLICY=passive -- -ngl 99 -ncmoe 40 -t 12
  run ncmoe40-t8                  -- -ngl 99 -ncmoe 40 -t 8
  run ncmoe40-t6                  -- -ngl 99 -ncmoe 40 -t 6
  run ncmoe36-t12                 -- -ngl 99 -ncmoe 36 -t 12
  run ncmoe32-t12-nommap          -- -ngl 99 -ncmoe 32 -t 12 -mmp 0
  run ncmoe32-t4-nommap           -- -ngl 99 -ncmoe 32 -t 4 -mmp 0
  run ncmoe40-t12-nommap          -- -ngl 99 -ncmoe 40 -t 12 -mmp 0
  run cpu-only-t12                GGML_VK_VISIBLE_DEVICES=99 -- -ngl 0 -t 12
fi

if [ "$MODE" = perflog ] || [ "$MODE" = all ]; then
  echo "### perflog base-ncmoe40-t12 (per-op Vulkan timings -> /tmp/vk-perf.log)" | tee -a "$OUT"
  GGML_VK_PERF_LOGGER=1 sg render -c "$B/llama-bench -m $M -p 0 -n 32 -fa 1 -r 1 -ngl 99 -ncmoe 40 -t 12" >/tmp/vk-perf.log 2>&1
  # summarise: top ops by total time
  python3 - <<'PY' | tee -a "$OUT"
import re,collections
tot=collections.Counter(); cnt=collections.Counter()
for line in open('/tmp/vk-perf.log',errors='ignore'):
    m=re.search(r'^\s*(\S+)\s.*?(\d+(?:\.\d+)?)\s*us', line)
    # perf logger prints lines like: "MUL_MAT_ID(q4_K) ... 1234 us" after each graph
    if m and 'us' in line:
        tot[m.group(1)]+=float(m.group(2)); cnt[m.group(1)]+=1
if not tot:
    print('    (no parsable perf lines; see /tmp/vk-perf.log)')
else:
    s=sum(tot.values())
    for k,v in tot.most_common(12):
        print('    %-40s %9.1f ms  %5.1f%%  n=%d' % (k, v/1000, 100*v/s, cnt[k]))
PY
fi
echo "log: $OUT"
