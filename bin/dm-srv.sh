#!/bin/bash
# usage: dm-srv.sh <model.gguf> <ctx> <ubatch> [extra args]  -> starts on :8090, waits for health, prints memory breakdown
M=$1; C=$2; U=$3; shift 3
exec sg render -c "$HOME/llama.cpp/build/bin/llama-server --host 127.0.0.1 --port 8090 -m $HOME/models/$M -ngl 99 -t 4 -fa on -c $C -b $U -ub $U --parallel 1 -lv 5 $*"
