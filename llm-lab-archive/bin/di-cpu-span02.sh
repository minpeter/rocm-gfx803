#!/bin/bash
# CPU lane: span-02 (respanai/span-02; Q4_K_M GGUF of the dequantised NVFP4/FP8 checkpoint, mainline llama-server
# -dev none -t 12 on :8125) on sample-500, engine span02_engine:Span02 (think=auto as in the public run).
# Mirrors ~/bin/di-cpu-knowline26.sh; log /tmp/di-cpu-span02.log ends with "CPU-SPAN02-DONE <label> rc=<rc>".
# One CPU MoE lane at a time: refuses to start while the KnowLine-26B lane has started but not scored.
set -u
label=span-02; thr=${DI_THREADS:-12}; D=$HOME/di-engines/span02
THINK=${SPAN02_THINK:-auto}
LOG=/tmp/di-cpu-span02.log
if [ -e /tmp/di-started-knowline-26b-a4b-gen1-s500 ] && [ ! -e /tmp/di-score-knowline-26b-a4b-gen1-s500.json ]; then
  echo "$(date -u +%FT%TZ) refusing to start $label: the KnowLine-26B CPU lane is still running (no score yet)" | tee -a "$LOG"
  exit 3
fi
if curl -s -m 3 -o /dev/null http://127.0.0.1:8125/health; then
  echo "$(date -u +%FT%TZ) refusing to start $label: something already answers on :8125" | tee -a "$LOG"
  exit 3
fi
exec >> "$LOG" 2>&1
cd ~/decision-index
export OMP_NUM_THREADS=$thr MKL_NUM_THREADS=$thr PYTHONPATH=$D:$HOME/di-engines/srv HF_HUB_OFFLINE=1
touch /tmp/di-started-${label}-s500
echo "$(date -u +%FT%TZ) start $label (span02_engine:Span02 think=$THINK threads=$thr)"
nice -n 10 .venv/bin/python -u -m decision_index run --engine span02_engine:Span02 --option device=cpu \
  --option script=$D/span02-cpu.sh --option llama_url=http://127.0.0.1:8125 \
  --option model_dir=$HOME/models/hf/span-02 --option model=span-02 --option think=$THINK \
  --option log=/tmp/di-served-span02.log --option threads=$thr --option timeout=7200 \
  --edition 0.3 --suite-dir suite-0.3 --no-verify --rows sample-500.jsonl.gz --out runs/${label}-s500 \
  > /tmp/di-run-${label}.log 2>&1
rc=$?
echo "$(date -u +%FT%TZ) run-exit $rc $label"
grep SPAN02-CACHE /tmp/di-run-${label}.log | tail -1
.venv/bin/python ~/bin/di-sample-score.py sample-500.jsonl.gz runs/${label}-s500/results.jsonl runs/${label}-s500 > /tmp/di-score-${label}-s500.json
echo "$(date -u +%FT%TZ) done $label $(python3 -c "import json;d=json.load(open(\"/tmp/di-score-${label}-s500.json\"));print(d[\"index\"],d[\"completed\"])" 2>/dev/null)"
echo "CPU-SPAN02-DONE $label rc=$rc"
