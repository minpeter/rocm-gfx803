#!/bin/bash
set -x
cd ~
[ -d llama.cpp-dg ] || git clone --depth 1 --single-branch -b diffusion-visual-updates https://github.com/danielhanchen/llama.cpp llama.cpp-dg
cd llama.cpp-dg && git log -1 --format="%H %cd %s"
cmake -B build -DGGML_VULKAN=ON -DGGML_OPENMP=ON -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=ON
cmake --build build -j 8 --target llama-server llama-diffusion-cli llama-cli
echo BUILD-DONE rc=$?
