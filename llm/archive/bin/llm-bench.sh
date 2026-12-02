#!/usr/bin/env bash
# Post-GPU-attach smoke test. Usage: llm-bench.sh [model.gguf]
set -euo pipefail
B=$HOME/llama.cpp/build/bin
M=${1:-$HOME/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf}
echo "== vulkan devices"; vulkaninfo --summary 2>/dev/null | grep -E "deviceName|deviceType" || true
echo "== ggml devices"; $B/llama-bench --list-devices 2>&1 | tail -5 || true
echo "== bench: $M"
case "$M" in
  *A3B*) $B/llama-bench -m "$M" -ngl 99 --n-cpu-moe 48 -t 8 -p 512 -n 128 -fa 1 ;;
  *)     $B/llama-bench -m "$M" -ngl 99 -t 8 -p 512 -n 128 -fa 1 ;;
esac
