#!/bin/bash
# usage: di-cpu-run.sh <label> <engine-dir> <module:Class> [threads] [--option k=v ...]
set -u
label=$1; dir=$2; eng=$3; thr=${4:-10}; shift 4 || shift $#
cd ~/decision-index
export OMP_NUM_THREADS=$thr MKL_NUM_THREADS=$thr PYTHONPATH=$dir HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
echo "$(date -u +%FT%TZ) start $label ($eng $*)"
nice -n 10 .venv/bin/python -u -m decision_index run --engine "$eng" --option device=cpu "$@" --edition 0.3 --suite-dir suite-0.3 --no-verify --rows sample-500.jsonl.gz --out runs/${label}-s500
echo "$(date -u +%FT%TZ) run-exit $? $label"
.venv/bin/python ~/bin/di-sample-score.py sample-500.jsonl.gz runs/${label}-s500/results.jsonl runs/${label}-s500 > /tmp/di-score-${label}-s500.json
echo "$(date -u +%FT%TZ) done $label $(python3 -c "import json;d=json.load(open(\"/tmp/di-score-${label}-s500.json\"));print(d[\"index\"],d[\"completed\"])" 2>/dev/null)"
