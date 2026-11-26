#!/usr/bin/env bash
# agent-bench.sh: agent-realistic turn benchmark.
#   turn1: ~8k-token code prompt -> 500 tok answer (TTFT = prompt_ms, turn = prompt+gen)
#   turn2: same prefix + assistant reply + new question -> prompt-cache reuse (prompt_n should be small)
# usage: agent-bench.sh <label> <llama-server args...>     env: T (threads, default 12), PORT (8090)
set -u; L=$1; shift
S=${SERVER:-$HOME/llama.cpp/build/bin/llama-server}
PORT=${PORT:-8090}
PROMPTF=/tmp/agent-prompt.txt
[ -s $PROMPTF ] || head -c 30000 $HOME/llama.cpp/src/llama-model.cpp > $PROMPTF

$S --host 127.0.0.1 --port $PORT -t ${T:-12} -c 16384 -b 2048 -ub 512 -fa on --jinja "$@" >/tmp/agent-$L.log 2>&1 &
P=$!
for i in $(seq 1 200); do curl -s -m 2 http://127.0.0.1:$PORT/health | grep -q ok && break; sleep 2; done

python3 - "$L" "$PORT" "$PROMPTF" <<'PY'
import json,sys,time,urllib.request
L,port,pf=sys.argv[1],sys.argv[2],sys.argv[3]
code=open(pf,errors='ignore').read()
def chat(msgs,n):
    body=json.dumps({"messages":msgs,"max_tokens":n,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}}).encode()
    req=urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",body,{"content-type":"application/json"})
    t0=time.time(); d=json.load(urllib.request.urlopen(req,timeout=3600)); wall=time.time()-t0
    t=d.get("timings",{}); txt=d["choices"][0]["message"]["content"]
    return t,wall,txt
msgs=[{"role":"system","content":"You are a senior C++ reviewer. Be concise."},
      {"role":"user","content":"Here is a source file:\n```cpp\n"+code+"\n```\nSummarize its main responsibilities in 5 bullets, then list 5 potential bugs or risks with line references."}]
t,w,txt=chat(msgs,500)
print("  %-28s turn1  prompt_n=%5d pp=%6.1f tok/s TTFT=%6.1fs  gen_n=%3d tg=%5.2f tok/s  turn=%6.1fs" %
      (L,t.get("prompt_n",0),t.get("prompt_per_second",0),t.get("prompt_ms",0)/1000,t.get("predicted_n",0),t.get("predicted_per_second",0),w))
msgs+= [{"role":"assistant","content":txt},{"role":"user","content":"Write a focused unit test (GoogleTest) for the second bug you listed."}]
t,w,txt=chat(msgs,300)
print("  %-28s turn2  prompt_n=%5d pp=%6.1f tok/s TTFT=%6.1fs  gen_n=%3d tg=%5.2f tok/s  turn=%6.1fs  (cache reuse)" %
      (L,t.get("prompt_n",0),t.get("prompt_per_second",0),t.get("prompt_ms",0)/1000,t.get("predicted_n",0),t.get("predicted_per_second",0),w))
open(f"/tmp/agent-{L}.out","w").write(txt)
PY
kill $P; wait $P 2>/dev/null
for i in $(seq 1 90); do ss -ltn | grep -q ":$PORT " || break; sleep 1; done
if ss -ltn | grep -q ":$PORT "; then kill -9 $P 2>/dev/null; sleep 3; fi
