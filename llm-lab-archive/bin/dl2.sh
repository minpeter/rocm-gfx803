#!/usr/bin/env bash
cd ~/models
a() { aria2c -x8 -s8 -k4M -c --file-allocation=none --console-log-level=warn --summary-interval=60 -o "$2" "https://huggingface.co/$1/resolve/main/$2"; }
a unsloth/Qwen3.6-35B-A3B-GGUF Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
a unsloth/Qwen3-8B-GGUF Qwen3-8B-UD-Q4_K_XL.gguf
echo DL_DONE
