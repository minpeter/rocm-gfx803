#!/usr/bin/env bash
# usage: clef-bench.sh <label> <llama-server args...>
# Decision models (Clef) only prefill: metric = decision latency + prompt tok/s.
set -u; L=$1; shift
S=${SERVER:-$HOME/llama.cpp/build/bin/llama-server}
$S --host 127.0.0.1 --port 8090 -t ${T:-12} -c 8192 -fa on "$@" >/tmp/clef-$L.log 2>&1 &
P=$!
for i in $(seq 1 150); do curl -s -m 2 http://127.0.0.1:8090/health | grep -q ok && break; sleep 2; done
python3 - "$L" <<'PY'
import json, sys, time, urllib.request
L = sys.argv[1]
ticket = """Subject: Checkout fails with 502 after Stripe webhook retry
Hi team, since this morning our production checkout returns HTTP 502 whenever a customer confirms payment. We traced it to the
Stripe webhook handler: the first delivery succeeds, but Stripe retries the event 3 times because our handler takes 31 seconds
to respond (it synchronously regenerates the invoice PDF and emails it). The retry hits a row lock in Postgres on the orders
table and the request times out behind the load balancer. About 140 orders are stuck in 'payment_pending' and customers are
emailing support. We already rolled back the PDF change but the stuck orders remain. This is blocking revenue for all EU
customers; US region is fine because it uses the old queue-based handler. Please escalate, we need a fix or a manual
replay of the stuck webhooks today. Account: acme-eu, plan: enterprise, contact: ops@acme.example."""
# pad state with a short log excerpt to reach a realistic ~450-token prompt
log = "\n".join(f"2026-10-14T09:{i:02d}:11Z ERROR orders.webhook stripe evt_{1000+i} status=502 lock_wait=30.2s region=eu-west-1" for i in range(12))
body = {
  "state": {"ticket": ticket, "recent_logs": log, "customer": {"plan": "enterprise", "region": "eu", "mrr_usd": 12400}},
  "questions": {
    "department": {"type": "choice", "instructions": "Which team should own this ticket?",
                   "criteria": {"billing": "Payments, invoices, refunds", "technical": "Bugs, outages, integrations",
                                "sales": "Pricing, upgrades, contracts", "other": "Anything else"}},
    "urgency": {"type": "score", "instructions": "How urgent is this?", "criteria": ["can wait", "this week", "today", "right now"]},
    "outage": {"type": "noul", "instructions": "Is a production service currently broken for customers?"},
    "refund": {"type": "noul", "instructions": "Is the customer explicitly asking for a refund?"},
    "root_cause_known": {"type": "noul", "instructions": "Has the customer already identified the root cause?"},
  },
}
data = json.dumps(body).encode()
def call():
    req = urllib.request.Request("http://127.0.0.1:8090/v1/systemone", data=data, headers={"content-type": "application/json"})
    t0 = time.time(); r = json.load(urllib.request.urlopen(req, timeout=600)); return time.time() - t0, r
lat, r = call()  # warm-up (loads graph)
lats = []
for _ in range(4):
    t, r = call(); lats.append(t)
u = r.get("usage", {})
a = r["answers"]
ans = {k: (v.get("choice") or v.get("score") if isinstance(v, dict) and ("choice" in v or "score" in v) else v) for k, v in a.items()}
pt = u.get("prompt_tokens") or u.get("input_tokens")
med = sorted(lats)[len(lats)//2]
print(f"  {L}  decision_latency={med*1000:7.0f} ms (min {min(lats)*1000:.0f})  prompt_tokens={pt}  pp={pt/med if pt else 0:6.1f} tok/s  answers={json.dumps(ans)}")
PY
kill $P; wait $P 2>/dev/null
