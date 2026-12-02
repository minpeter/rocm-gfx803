#!/usr/bin/env bash
# usage: spec-bench.sh <label> <llama-server args...>
set -u; L=$1; shift
S=${SERVER:-$HOME/llama.cpp/build/bin/llama-server}
$S --host 127.0.0.1 --port 8090 -t 12 -c 8192 -fa on --jinja "$@" >/tmp/spec-$L.log 2>&1 &
P=$!
for i in $(seq 1 150); do curl -s -m 2 http://127.0.0.1:8090/health | grep -q ok && break; sleep 2; done
run() {
  python3 - "$1" <<'PY' > /tmp/req.json
import json,sys
print(json.dumps({"messages":[{"role":"user","content":sys.argv[1]}],"max_tokens":350,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}}))
PY
  curl -s -m 900 http://127.0.0.1:8090/v1/chat/completions -H "content-type: application/json" -d @/tmp/req.json | python3 -c "
import sys,json; d=json.load(sys.stdin); t=d.get('timings',{})
print('  $L  tg=%6.2f tok/s  n=%s  pp=%6.1f  draft_acc=%s/%s' % (t.get('predicted_per_second',0), t.get('predicted_n'), t.get('prompt_per_second',0), t.get('draft_n_accepted'), t.get('draft_n')))"
}
run "Write a Python function that parses an INI file into a nested dict, with type hints and a docstring, plus 3 pytest tests."
run "Explain in about 200 words why Zen 2 CPUs have lower memory write bandwidth than read bandwidth."
kill $P; wait $P 2>/dev/null
