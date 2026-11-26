#!/usr/bin/env python3
"""Decision-model latency at given prompt sizes, fresh vs cached-state repeat.
usage: dm-bench.py <label> <size,size,...> [nquestions=5]
Server on :8090. Prints TSV: size prompt_tokens fresh_ms repeat_ms pp_fresh answers
"""
import json, random, sys, time, urllib.request

BASE = "http://127.0.0.1:8090"
label = sys.argv[1]
sizes = [int(x) for x in sys.argv[2].split(",")]
nq = int(sys.argv[3]) if len(sys.argv) > 3 else 5
random.seed(7)
SERVICES = ["orders.webhook", "billing.invoice", "auth.session", "search.index", "cdn.edge", "payments.stripe", "mail.outbox", "db.replica"]
REGIONS = ["eu-west-1", "us-east-2", "ap-northeast-2", "eu-central-1"]
MSGS = ["status=502 lock_wait={lw:.1f}s", "retry={r} backoff={bo}ms", "queue_depth={qd} consumer_lag={lag}s",
        "pool exhausted active={a} idle={i}", "gc pause {gc}ms heap={h}%", "cache miss ratio {cm:.2f}"]
def line(i):
    m = random.choice(MSGS).format(lw=random.uniform(1, 40), r=random.randint(1, 5), bo=random.choice([100, 250, 500]),
                                   qd=random.randint(0, 9000), lag=random.randint(0, 300), a=random.randint(1, 64), i=random.randint(0, 8),
                                   gc=random.randint(5, 900), h=random.randint(40, 99), cm=random.random())
    return f"2026-10-14T{random.randint(0,23):02d}:{random.randint(0,59):02d}:{random.randint(0,59):02d}Z ERROR {random.choice(SERVICES)} evt_{100000+i} {m} region={random.choice(REGIONS)}"
TICKET = ("Subject: Checkout fails with 502 after Stripe webhook retry\n"
          "Since this morning production checkout returns HTTP 502 whenever a customer confirms payment. The Stripe webhook handler "
          "takes 31 seconds because it synchronously regenerates the invoice PDF; Stripe retries 3 times and the retry hits a row lock "
          "on the orders table. About 140 orders are stuck in payment_pending. EU customers affected, US fine. "
          "Rolled back the PDF change but stuck orders remain. Account acme-eu, enterprise plan.\n")
ALLQ = {
    "department": {"type": "choice", "instructions": "Which team should own this ticket?",
                   "criteria": {"billing": "Payments, invoices, refunds", "technical": "Bugs, outages, integrations",
                                "sales": "Pricing, upgrades, contracts", "other": "Anything else"}},
    "urgency": {"type": "score", "instructions": "How urgent is this?", "criteria": ["can wait", "this week", "today", "right now"]},
    "outage": {"type": "noul", "instructions": "Is a production service currently broken for customers?"},
    "refund": {"type": "noul", "instructions": "Is the customer explicitly asking for a refund?"},
    "root_cause_known": {"type": "noul", "instructions": "Has the customer already identified the root cause?"},
}
Q = dict(list(ALLQ.items())[:nq])

def post(path, body, timeout=3600):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))
def ntok(t): return len(post("/tokenize", {"content": t})["tokens"])
def call(state):
    t0 = time.time(); r = post("/v1/systemone", {"state": state, "questions": Q}); return time.time() - t0, r
def state_text(salt, logs): return f"request-id: req-{salt}\n{TICKET}\nRecent logs:\n{logs}\n"

_, r0 = call(state_text(0, ""))
base = r0["usage"]["input_tokens"]
tpl = ntok("\n".join(line(i) for i in range(200))) / 200.0
print(f"# {label}: fixed overhead={base} tok ({nq} questions), {tpl:.1f} tok/logline", file=sys.stderr)
def make_state(target, salt):
    want = max(0, target - base); n = int(want / tpl) + 2
    logs = "\n".join(line(salt * 100000 + i) for i in range(n))
    toks = post("/tokenize", {"content": logs})["tokens"]
    if len(toks) > want: logs = post("/detokenize", {"tokens": toks[:want]})["content"]
    return state_text(salt, logs)

print("label\tsize\tprompt_tokens\tfresh_ms\trepeat_ms\tpp_fresh\tanswers")
for s in sizes:
    try:
        st = make_state(s, s)
        t1, r = call(st)
        t2, r2 = call(st)
    except Exception as e:
        print(f"{label}\t{s}\tFAIL\t{type(e).__name__}: {str(e)[:100]}", flush=True); break
    pt = r["usage"]["input_tokens"]
    a = r["answers"]
    ans = {k: (round(v["noul"], 2) if "noul" in v else v.get("choice") or round(v.get("score"), 2)) for k, v in a.items()}
    print(f"{label}\t{s}\t{pt}\t{t1*1000:.0f}\t{t2*1000:.0f}\t{pt/t1:.1f}\t{json.dumps(ans)}", flush=True)
