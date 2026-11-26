#!/bin/bash
# CPU lane: Xor 26B-A4B v1.2 (Q4_K_M GGUF, mainline llama-server -dev none -t 12 on :8128) on sample-500.
# Mirrors ~/bin/di-cpu-knowline26.sh; log /tmp/di-cpu-xor.log ends with "CPU-XOR-DONE <label> rc=<rc>".
set -u
label=xor-26b-a4b-v1.2; thr=${DI_THREADS:-12}; D=$HOME/di-engines/xor
LOG=/tmp/di-cpu-xor.log
exec >> "$LOG" 2>&1
cd ~/decision-index
export OMP_NUM_THREADS=$thr MKL_NUM_THREADS=$thr PYTHONPATH=$D:$HOME/di-engines/srv HF_HUB_OFFLINE=1
touch /tmp/di-started-${label}-s500
echo "$(date -u +%FT%TZ) start $label (xor_engine:Xor threads=$thr)"
nice -n 10 .venv/bin/python -u -m decision_index run --engine xor_engine:Xor --option device=cpu \
  --option script=$D/xor-cpu.sh --option llama_url=http://127.0.0.1:8128 \
  --option model_dir=$HOME/models/hf/xor-26b-a4b-v1.2 --option model=$label \
  --option log=/tmp/di-served-xor.log --option threads=$thr --option timeout=7200 \
  --edition 0.3 --suite-dir suite-0.3 --no-verify --rows sample-500.jsonl.gz --out runs/${label}-s500 \
  > /tmp/di-run-${label}.log 2>&1
rc=$?
echo "$(date -u +%FT%TZ) run-exit $rc $label"
grep XOR-CACHE /tmp/di-run-${label}.log | tail -1
.venv/bin/python ~/bin/di-sample-score.py sample-500.jsonl.gz runs/${label}-s500/results.jsonl runs/${label}-s500 > /tmp/di-score-${label}-s500.json
echo "$(date -u +%FT%TZ) done $label $(python3 -c "import json;d=json.load(open(\"/tmp/di-score-${label}-s500.json\"));print(d[\"index\"],d[\"completed\"])" 2>/dev/null)"
echo "CPU-XOR-DONE $label rc=$rc"
