#!/usr/bin/env bash
# ik-cpu.sh: build ik_llama.cpp CPU-only and bench the same GGUFs against mainline llama.cpp CPU.
# usage: ik-cpu.sh build | bench
set -euo pipefail
IK=$HOME/ik_llama.cpp
MB=$HOME/llama.cpp/build/bin
M1=$HOME/models/Qwen3.6-35B-A3B-Q4_K_M.gguf
M2=$HOME/models/LFM2.5-24B-A2B-QAD-Q4_0.gguf
case "${1:-bench}" in
  build)
    [ -d $IK ] || git clone --depth 1 https://github.com/ikawrakow/ik_llama.cpp $IK
    cd $IK && git log --oneline -1
    cmake -B build -DGGML_VULKAN=OFF -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release >/dev/null
    cmake --build build --config Release -j16 --target llama-bench llama-server 2>&1 | tail -3
    ls -la build/bin/llama-bench build/bin/llama-server
    ;;
  bench)
    for M in $M1 $M2; do
      echo "### mainline CPU  $(basename $M)"
      GGML_VK_VISIBLE_DEVICES=99 $MB/llama-bench -m $M -ngl 0 -t 12 -p 512 -n 128 -fa 1 -r 2 -o md 2>/dev/null | grep -E "pp512|tg128" | sed 's/^/    /'
      echo "### ik CPU        $(basename $M)"
      $IK/build/bin/llama-bench -m $M -t 12 -p 512 -n 128 -fa 1 -r 2 -o md 2>/dev/null | grep -E "pp512|tg128" | sed 's/^/    /' || echo "    (ik failed: see model support)"
      echo "### ik CPU -rtr -fmoe  $(basename $M)"
      $IK/build/bin/llama-bench -m $M -t 12 -p 512 -n 128 -fa 1 -rtr 1 -fmoe 1 -r 2 -o md 2>/dev/null | grep -E "pp512|tg128" | sed 's/^/    /' || echo "    (ik -rtr/-fmoe failed)"
    done
    ;;
esac
