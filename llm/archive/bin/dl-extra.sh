#!/bin/bash
# Low-priority sequential downloads of extra decision-model GGUFs into ~/models (skips existing).
set -u
cd ~/models
log=/tmp/dl-extra.log
dl() { # repo file
  local repo=$1 file=$2
  if [ -s "$file" ]; then echo "$(date +%T) skip $file" >> $log; return; fi
  echo "$(date +%T) start $file" >> $log
  nice -n 19 ionice -c 3 curl -sSL --retry 5 --retry-delay 10 -C - -o "$file.part" "https://huggingface.co/$repo/resolve/main/$file" \
    && mv "$file.part" "$file" && echo "$(date +%T) done $file $(du -h "$file" | cut -f1)" >> $log \
    || echo "$(date +%T) FAIL $file" >> $log
}
dl ggml-org/Laya-GGUF Laya-Q8_0.gguf
dl ggml-org/vllm-d3-edge-GGUF vllm-d3-edge-Q8_0.gguf
dl ggml-org/Kev-0.8B-GGUF Kev-0.8B-Q8_0.gguf
dl ggml-org/vllm-d3-lite-GGUF vllm-d3-lite-Q8_0.gguf
dl LiquidAI/d1-3B-GGUF d1-3B-Q8_0.gguf
dl ggml-org/vllm-d3-nano-GGUF vllm-d3-nano-Q8_0.gguf
dl ggml-org/lev-GGUF lev-Q4_K_M.gguf
dl vllm-sr/Decision-2.0-Lux-9B-GGUF Decision-2.0-Lux-9B-Q4_K_M.gguf
dl prithivMLmods/OneJev1.5-9B-GGUF OneJev1.5-9B.Q4_K_M.gguf
dl ggml-org/Bespoke-Nimble-9B-v3-GGUF Bespoke-Nimble-9B-v3-Q4_K_M.gguf
echo "$(date +%T) all done" >> $log
