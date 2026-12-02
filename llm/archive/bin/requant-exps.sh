#!/usr/bin/env bash
# requant-exps.sh: make speed-test variants of Qwen3.6-35B-A3B from the Q4_K_M GGUF.
#   expsQ4_0 : experts (ffn_*_exps) -> Q4_0, everything else kept Q4_K_M  (tests Vulkan/CPU mul_mat_id q4_0 path)
#   allQ4_0  : everything Q4_0                                             (tests pure AVX2 q4_0 dot path on CPU)
# Requantizing from Q4_K_M is lossy; these are for throughput measurement only.
set -euo pipefail
B=$HOME/llama.cpp/build/bin
SRC=${SRC:-$HOME/models/Qwen3.6-35B-A3B-Q4_K_M.gguf}
D=$HOME/models
T=${T:-16}
case "${1:-both}" in
  exps|both)
    [ -f $D/Qwen3.6-35B-A3B-expsQ4_0.gguf ] || \
    $B/llama-quantize --allow-requantize --tensor-type exps=q4_0 "$SRC" $D/Qwen3.6-35B-A3B-expsQ4_0.gguf Q4_K_M $T 2>&1 | tail -5
    ;;&
  all|both)
    [ -f $D/Qwen3.6-35B-A3B-allQ4_0.gguf ] || \
    $B/llama-quantize --allow-requantize "$SRC" $D/Qwen3.6-35B-A3B-allQ4_0.gguf Q4_0 $T 2>&1 | tail -5
    ;;
esac
ls -la $D/Qwen3.6-35B-A3B-*Q4_0.gguf
