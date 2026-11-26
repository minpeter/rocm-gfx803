#!/usr/bin/env python3
"""Clef-Flash decision latency vs state size. Server must already be up on PORT.
usage: clef-latency-sweep.py <step> <max_tokens> [runs] [label] [start]
Writes TSV rows: target prompt_tokens median_ms min_ms max_ms pp_tok_s answers
"""
import json, random, sys, time, urllib.request

PORT = 8090
BASE = f"http://127.0.0.1:{PORT}"
step, maxtok = int(sys.argv[1]), int(sys.argv[2])
runs = int(sys.argv[3]) if len(sys.argv) > 3 else 3
label = sys.argv[4] if len(sys.argv) > 4 else "sweep"
start = int(sys.argv[5]) if len(sys.argv) > 5 else step

random.seed(42)
SERVICES = ["orders.webhook", "billing.invoice", "auth.session", "search.index", "cdn.edge", "payments.stripe", "mail.outbox", "db.replica"]
REGIONS = ["eu-west-1", "us-east-2", "ap-northeast-2", "eu-central-1"]
LEVELS = ["ERROR", "WARN", "INFO", "ERROR"]
MSGS = [
    "status=502 lock_wait={lw:.1f}s", "retry={r} backoff={bo}ms", "queue_depth={qd} consumer_lag={lag}s",
    "pool exhausted active={a} idle={i}", "tls handshake failed peer={p}", "gc pause {gc}ms heap={h}%",
    "rate limited by upstream remaining={rem}", "replica lag {lag}s behind primary", "cache miss ratio {cm:.2f}",
]
def line(i):
    m = random.choice(MSGS).format(lw=random.uniform(1, 40), r=random.randint(1, 5), bo=random.choice([100, 250, 500, 1000]),
                                   qd=random.randint(0, 9000), lag=random.randint(0, 300), a=random.randint(1, 64), i=random.randint(0, 8),
                                   p=f"10.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}", gc=random.randint(5, 900),
                                   h=random.randint(40, 99), rem=random.randint(0, 50), cm=random.random())
    return f"2026-10-14T{random.randint(0,23):02d}:{random.randint(0,59):02d}:{random.randint(0,59):02d}Z {random.choice(LEVELS)} {random.choice(SERVICES)} evt_{100000+i} {m} region={random.choice(REGIONS)}"

TICKET = ("Subject: Checkout fails with 502 after Stripe webhook retry\n"
          "Since this morning production checkout returns HTTP 502 whenever a customer confirms payment. The Stripe webhook handler "
          "takes 31 seconds because it synchronously regenerates the invoice PDF; Stripe retries 3 times and the retry hits a row lock "
          "on the orders table. About 140 orders are stuck in payment_pending. EU customers affected, US fine (queue-based handler). "
          "Rolled back the PDF change but stuck orders remain. Account acme-eu, enterprise plan, contact ops@acme.example.\n")

QUESTIONS = {
    "department": {"type": "choice", "instructions": "Which team should own this ticket?",
                   "criteria": {"billing": "Payments, invoices, refunds", "technical": "Bugs, outages, integrations",
                                "sales": "Pricing, upgrades, contracts", "other": "Anything else"}},
    "urgency": {"type": "score", "instructions": "How urgent is this?", "criteria": ["can wait", "this week", "today", "right now"]},
    "outage": {"type": "noul", "instructions": "Is a production service currently broken for customers?"},
    "refund": {"type": "noul", "instructions": "Is the customer explicitly asking for a refund?"},
    "root_cause_known": {"type": "noul", "instructions": "Has the customer already identified the root cause?"},
}

def post(path, body, timeout=1800):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))

def ntok(text):
    return len(post("/tokenize", {"content": text})["tokens"])

def call(state):
    t0 = time.time()
    r = post("/v1/systemone", {"state": state, "questions": QUESTIONS})
    return time.time() - t0, r

def state_text(salt, logs):
    return f"request-id: req-{salt}-{random.randint(0, 1 << 30)}\n{TICKET}\nRecent logs:\n{logs}\n"

# calibrate: fixed overhead (template + questions + ticket) and tokens per log line
_, r0 = call(state_text(0, ""))  # also warm-up
base = r0["usage"]["input_tokens"]
sample = "\n".join(line(i) for i in range(200))
tpl = ntok(sample) / 200.0
print(f"# calib: {tpl:.2f} tok/logline, fixed overhead={base} tok", file=sys.stderr)

def make_state(target, salt):
    want = max(0, target - base)
    n = int(want / tpl) + 2
    logs = "\n".join(line(salt * 100000 + i) for i in range(n))
    toks = post("/tokenize", {"content": logs})["tokens"]
    if len(toks) > want:
        logs = post("/detokenize", {"tokens": toks[:want]})["content"]
    return state_text(salt, logs)

print("target\tprompt_tokens\tmedian_ms\tmin_ms\tmax_ms\tpp_tok_s\tanswers")
target = start
while target <= maxtok:
    lats, last = [], None
    try:
        for k in range(runs):
            t, last = call(make_state(target, target * 10 + k))
            lats.append(t)
    except Exception as e:
        print(f"{target}\tFAIL\t{type(e).__name__}: {str(e)[:120]}", flush=True)
        break
    u = last.get("usage", {})
    pt = u.get("prompt_tokens") or u.get("input_tokens") or 0
    a = last["answers"]
    ans = {k: (round(v.get("noul"), 2) if "noul" in v else v.get("choice") or round(v.get("score"), 2)) for k, v in a.items()}
    med = sorted(lats)[len(lats) // 2]
    print(f"{target}\t{pt}\t{med*1000:.0f}\t{min(lats)*1000:.0f}\t{max(lats)*1000:.0f}\t{pt/med:.1f}\t{json.dumps(ans)}", flush=True)
    target += step
