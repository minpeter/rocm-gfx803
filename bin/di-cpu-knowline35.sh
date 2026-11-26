#!/bin/bash
# CPU lane: KnowLine-35B-A3B-Gen1 (Q4_K_M GGUF, mainline llama-server -dev none -t 12 on :8133) on sample-500.
# Mirrors ~/bin/di-cpu-knowline26.sh; log /tmp/di-cpu-knowline35.log ends with "CPU-KNOWLINE35-DONE <label> rc=<rc>".
# Smoke/test overrides (defaults = the lane): KNOWLINE35_LABEL, DI_ROWS, KNOWLINE35_LANE_LOG, KNOWLINE35_LLAMA_PORT,
# KNOWLINE35_READOUT (topn), DI_THREADS (12); server knobs see knowline35-cpu.sh.
set -u
label=${KNOWLINE35_LABEL:-knowline-35b-a3b-gen1}; thr=${DI_THREADS:-12}; D=$HOME/di-engines/knowline35
rows=${DI_ROWS:-sample-500.jsonl.gz}; port=${KNOWLINE35_LLAMA_PORT:-8133}; rd=${KNOWLINE35_READOUT:-topn}
LOG=${KNOWLINE35_LANE_LOG:-/tmp/di-cpu-knowline35.log}
exec >> "$LOG" 2>&1
cd ~/decision-index
export OMP_NUM_THREADS=$thr MKL_NUM_THREADS=$thr PYTHONPATH=$D:$HOME/di-engines/knowline26:$HOME/di-engines/srv HF_HUB_OFFLINE=1
export KNOWLINE35_LLAMA_PORT=$port
touch /tmp/di-started-${label}-s500
echo "$(date -u +%FT%TZ) start $label (knowline35_engine:KnowLine35 threads=$thr port=$port readout=$rd rows=$rows)"
nice -n 10 .venv/bin/python -u -m decision_index run --engine knowline35_engine:KnowLine35 --option device=cpu \
  --option script=$D/knowline35-cpu.sh --option llama_url=http://127.0.0.1:$port --option readout=$rd \
  --option model_dir=$HOME/models/hf/knowline-35b-a3b-gen1 --option model=knowline-35b-a3b-gen1 \
  --option log=/tmp/di-served-knowline35.log --option threads=$thr --option timeout=7200 \
  --edition 0.3 --suite-dir suite-0.3 --no-verify --rows $rows --out runs/${label}-s500 \
  > /tmp/di-run-${label}.log 2>&1
rc=$?
echo "$(date -u +%FT%TZ) run-exit $rc $label"
grep KNOWLINE35-CACHE /tmp/di-run-${label}.log | tail -1
.venv/bin/python ~/bin/di-sample-score.py sample-500.jsonl.gz runs/${label}-s500/results.jsonl runs/${label}-s500 > /tmp/di-score-${label}-s500.json
echo "$(date -u +%FT%TZ) done $label $(python3 -c "import json;d=json.load(open(\"/tmp/di-score-${label}-s500.json\"));print(d[\"index\"],d[\"completed\"])" 2>/dev/null)"
echo "CPU-KNOWLINE35-DONE $label rc=$rc"
