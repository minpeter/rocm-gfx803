#!/bin/bash
cd ~/models
dl() { url=$1; out=$2; [ -s "$out" ] && { echo "skip $out"; return; }; echo "$(date -u +%FT%TZ) start $out"; aria2c -q -c -x 8 -s 8 -k 8M --file-allocation=none --max-tries=20 --retry-wait=5 -o "$out.part" "$url" && mv "$out.part" "$out" && echo "$(date -u +%FT%TZ) done $out $(du -h $out | cut -f1)"; }
dl https://huggingface.co/unsloth/diffusiongemma-26B-A4B-it-GGUF/resolve/main/diffusiongemma-26B-A4B-it-Q4_K_M.gguf diffusiongemma-26B-A4B-it-Q4_K_M.gguf
dl https://huggingface.co/mradermacher/Wald-26B-A4B-GGUF/resolve/main/Wald-26B-A4B.Q4_K_M.gguf Wald-26B-A4B.Q4_K_M.gguf
dl https://huggingface.co/mradermacher/shisa-de-2-GGUF/resolve/main/shisa-de-2.Q4_K_M.gguf shisa-de-2.Q4_K_M.gguf
dl https://huggingface.co/mradermacher/torchcast-decision-27b-GGUF/resolve/main/torchcast-decision-27b.Q4_K_M.gguf torchcast-decision-27b.Q4_K_M.gguf
dl https://huggingface.co/Livesport/rune-26b-a4b-v3-GGUF/resolve/main/rune-26b-a4b-v3-Q8_0.gguf rune-26b-a4b-v3-Q8_0.gguf
echo ALL-DONE
