#!/usr/bin/env python3
"""Typed Decisions (LocalLLaMA/typed-decisions) test split, 400 cases x 5 questions,
against a llama.cpp /v1/systemone server. One request per case with all five questions
(the leaderboard's request shape).
usage: td-bench.py <label> [/tmp/td-test.jsonl]
Metrics (verified against the card's Uniform row: KL 0.444, Brier 0.238):
  accuracy = argmax(model) == gold label; KL = KL(gold || model);
  Brier = sum_k (p_k - g_k)^2 (soft gold); ECE = 10-bin top-label confidence vs correct.
"""
import json, sys, time, math, urllib.request, collections

label = sys.argv[1]
path = sys.argv[2] if len(sys.argv) > 2 else "/tmp/td-test.jsonl"
URL = __import__("os").environ.get("S1_URL", "http://127.0.0.1:8090/v1/systemone")
EPS = 1e-9

def post(body, timeout=900):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))

def model_probs(ans, gp):
    t = ans.get("type")
    if t == "noul":
        p = ans.get("noul")
        if not isinstance(p, (int, float)) or isinstance(p, bool): return None
        return {"true": float(p), "false": 1.0 - float(p)}
    pr = ans.get("probabilities")
    if not isinstance(pr, dict) or set(pr) != set(gp): return None
    s = sum(pr.values())
    return {k: float(v) / s for k, v in pr.items()} if s > 0 else None

def argmax(p):
    best, bp = None, -1.0
    for k in sorted(p):
        if p[k] > bp: best, bp = k, p[k]
    return best

rows = [json.loads(l) for l in open(path)]
out = open(f"/tmp/td-{label}.jsonl", "w")
decs = []; lats = []; errors = 0; toks = []
t_all = time.time()
for i, r in enumerate(rows):
    qs = json.loads(r["questions"]); gold = json.loads(r["gold"])
    body = {"state": r["state"], "questions": qs}
    t0 = time.time()
    try:
        resp = post(body); err = None
    except Exception as e:
        resp = {"answers": {}}; err = f"{type(e).__name__}: {str(e)[:200]}"; errors += 1
    lat = time.time() - t0; lats.append(lat)
    if resp.get("usage"): toks.append(resp["usage"].get("input_tokens", 0))
    for qid, g in gold.items():
        gp = g["probabilities"]; mp = model_probs(resp.get("answers", {}).get(qid, {}), gp)
        if mp is None:
            d = {"case": r["id"], "workflow": r["workflow"], "q": qid, "type": g["type"], "valid": False, "correct": False, "kl": None, "brier": None, "conf": None}
        else:
            pred = argmax(mp)
            d = {"case": r["id"], "workflow": r["workflow"], "q": qid, "type": g["type"], "valid": True,
                 "correct": pred == g["label"], "pred": pred, "gold": g["label"],
                 "kl": sum(v * math.log(v / max(mp[k], EPS)) for k, v in gp.items() if v > 0),
                 "brier": sum((mp[k] - gp[k]) ** 2 for k in gp), "conf": max(mp.values()), "probs": mp}
        decs.append(d)
    out.write(json.dumps({"case": r["id"], "latency_s": lat, "error": err, "decisions": [x for x in decs[-len(gold):]]}) + "\n"); out.flush()
    if (i + 1) % 50 == 0:
        print(f"  {i+1}/{len(rows)} acc={sum(d['correct'] for d in decs)/len(decs):.3f} mean_lat={sum(lats)/len(lats):.2f}s", file=sys.stderr, flush=True)
wall = time.time() - t_all

def agg(ds):
    v = [d for d in ds if d["valid"]]
    return {"n": len(ds), "acc": round(sum(d["correct"] for d in ds) / len(ds), 4),
            "kl": round(sum(d["kl"] for d in v) / len(v), 4) if v else None,
            "brier": round(sum(d["brier"] for d in v) / len(v), 4) if v else None}
def ece(ds, nb=10):
    pairs = [(d["conf"], d["correct"]) for d in ds if d["valid"]]
    e = 0.0
    for b in range(nb):
        lo, hi = b / nb, (b + 1) / nb
        sel = [(c, k) for c, k in pairs if (lo <= c < hi) or (b == nb - 1 and c == 1.0)]
        if sel: e += len(sel) / len(pairs) * abs(sum(k for _, k in sel) / len(sel) - sum(c for c, _ in sel) / len(sel))
    return e
ls = sorted(lats)
summ = {"label": label, "cases": len(rows), "decisions": len(decs), "errors": errors, "invalid": sum(1 for d in decs if not d["valid"]),
        **agg(decs), "ece": round(ece(decs), 4),
        "by_type": {t: agg([d for d in decs if d["type"] == t]) for t in sorted({d["type"] for d in decs})},
        "by_workflow": {w: agg([d for d in decs if d["workflow"] == w]) for w in sorted({d["workflow"] for d in decs})},
        "by_question": {f'{w}/{q}': agg([d for d in decs if d["workflow"] == w and d["q"] == q]) for w, q in sorted({(d["workflow"], d["q"]) for d in decs})},
        "latency_s": {"mean": sum(ls) / len(ls), "p50": ls[len(ls) // 2], "p95": ls[int(len(ls) * 0.95)], "max": ls[-1], "wall": wall},
        "input_tokens": {"mean": sum(toks) / len(toks) if toks else None, "max": max(toks) if toks else None}}
json.dump(summ, open(f"/tmp/td-{label}-summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
