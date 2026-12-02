#!/usr/bin/env python3
"""laya latency at prompt sizes (same state/questions generator as dm-bench.py), CPU torch.
usage: laya-bench.py <label> <size,size,...> [nq=5] [mode=predict|long]
TSV: size state_words fresh_ms repeat_ms answers
"""
import json, os, random, sys, time
os.environ.setdefault("USE_TF", "0")
import torch
import laya

label = sys.argv[1]
sizes = [int(x) for x in sys.argv[2].split(",")]
nq = int(sys.argv[3]) if len(sys.argv) > 3 else 5
mode = sys.argv[4] if len(sys.argv) > 4 else "predict"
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

t0 = time.time()
agent = laya.load("convaiinnovations/laya-typed-decisions", device="cpu")
print(f"# {label}: load {time.time()-t0:.1f}s threads={torch.get_num_threads()} cfg max_len={agent.cfg.get('max_len')} head_max_len={agent.cfg.get('head_max_len')} mode={mode}", file=sys.stderr)
tok = agent.tok

def state_text(salt, logs): return f"request-id: req-{salt}\n{TICKET}\nRecent logs:\n{logs}\n"
def ntok(t): return len(tok(t, add_special_tokens=False)["input_ids"])
base = ntok(state_text(0, ""))
tpl = ntok("\n".join(line(i) for i in range(200))) / 200.0
print(f"# base state tokens={base}, {tpl:.1f} tok/logline (laya tokenizer)", file=sys.stderr)
def make_state(target, salt):
    want = max(0, target - base); n = int(want / tpl) + 1
    return state_text(salt, "\n".join(line(salt * 100000 + i) for i in range(n)))
def call(state):
    t0 = time.time()
    with torch.inference_mode():
        r = agent.predict_long(state, Q) if mode == "long" else agent.predict(state, Q)
    return time.time() - t0, r
def brief(r):
    out = {}
    for k, v in r.items():
        if not isinstance(v, dict): continue
        if "choice" in v: out[k] = v["choice"]
        elif "score" in v: out[k] = round(v["score"], 2)
        elif "noul" in v: out[k] = round(v["noul"], 2)
        else: out[k] = v
    return json.dumps(out)

call(make_state(200, 1))  # warm-up
print("label\tsize\tstate_tokens\tfresh_ms\trepeat_ms\tanswers")
for s in sizes:
    st = make_state(s, s)
    n = ntok(st)
    try:
        d1, r1 = call(st); d2, r2 = call(st)
        print(f"{label}\t{s}\t{n}\t{d1*1000:.0f}\t{d2*1000:.0f}\t{brief(r1)}", flush=True)
    except Exception as e:
        print(f"{label}\t{s}\t{n}\tERR\t\t{str(e)[:160]}", flush=True)
