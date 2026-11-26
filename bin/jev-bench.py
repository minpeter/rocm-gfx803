#!/usr/bin/env python3
"""JevBench public split (231 cases) against a llama.cpp /v1/systemone server.
usage: jev-bench.py <label> [jsonl ...]   (default /tmp/jb-{original,easy,hard}.jsonl)
Writes /tmp/jev-<label>.jsonl (per case) and prints a summary.
Scoring mirrors jevbench/scoring.py: exact label keys, sum within 1e-3 (strict) or
renormalised within 2e-2, argmax with lexicographic tie-break; score family compares
argmax index to str(expected). Any HTTP/parse failure counts as wrong (fail closed).
"""
import json, sys, time, math, glob, urllib.request, collections

label = sys.argv[1]
files = sys.argv[2:] or sorted(glob.glob("/tmp/jb-*.jsonl"))
URL = __import__("os").environ.get("S1_URL", "http://127.0.0.1:8090/v1/systemone")
SUM_TOL, RENORM_TOL = 1e-3, 2e-2

def post(body, timeout=600):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))

def argmax(p):
    best, bp = None, -1.0
    for k in sorted(p):
        if p[k] > bp: best, bp = k, p[k]
    return best

def validate(p, labels, tol):
    if not isinstance(p, dict) or set(p) != set(labels): raise ValueError("label keys mismatch")
    out, tot = {}, 0.0
    for k, v in p.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 or v > 1: raise ValueError("bad prob")
        out[str(k)] = float(v); tot += float(v)
    if abs(tot - 1.0) > tol: raise ValueError(f"sum {tot}")
    return out

def score(probs, labels, qtype, expected):
    try:
        clean = validate(probs, labels, SUM_TOL); strict = True
    except ValueError as e:
        try:
            clean = validate(probs, labels, RENORM_TOL)
        except ValueError:
            return {"valid": False, "strict_valid": False, "correct": False, "predicted": None, "error": str(e)}
        t = sum(clean.values()); clean = {k: v / t for k, v in clean.items()}; strict = False
    pred = argmax(clean)
    exp = str(expected)
    return {"valid": True, "strict_valid": strict, "correct": pred == exp, "predicted": pred, "probs": clean,
            "ordinal_ev": sum(float(k) * v for k, v in clean.items()) if qtype == "score" else None}

def run_case(t):
    q = {"type": t["question"]["type"], "instructions": t["question"]["instructions"]}
    if t["question"].get("criteria") is not None: q["criteria"] = t["question"]["criteria"]
    body = {"state": t["state"], "questions": {"decision": q}}
    t0 = time.time()
    try:
        r = post(body)
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}", "latency_s": time.time() - t0, "correct": False, "valid": False}
    lat = time.time() - t0
    ans = r.get("answers", {}).get("decision", {})
    qtype = t["question"]["type"]
    if qtype == "noul":
        p = ans.get("noul")
        probs = {"yes": float(p), "no": 1.0 - float(p)} if isinstance(p, (int, float)) and not isinstance(p, bool) else None
    else:
        probs = ans.get("probabilities")
    if probs is None:
        return {"ok": False, "error": "no probs", "latency_s": lat, "correct": False, "valid": False, "raw": ans}
    s = score(probs, t["labels"], qtype, t["expected"])
    s.update({"ok": True, "latency_s": lat, "input_tokens": r.get("usage", {}).get("input_tokens")})
    return s

tasks = []
for f in files:
    split = f.split("jb-")[-1].replace(".jsonl", "")
    for line in open(f):
        t = json.loads(line); t["_split"] = split; tasks.append(t)

out = open(f"/tmp/jev-{label}.jsonl", "w")
rows = []
t_all = time.time()
for i, t in enumerate(tasks):
    res = run_case(t)
    rec = {"id": t["id"], "split": t["_split"], "family": t["family"], "type": t["question"]["type"], "expected": str(t["expected"]), "labels": t["labels"], **res}
    out.write(json.dumps(rec) + "\n"); out.flush(); rows.append(rec)
    if (i + 1) % 25 == 0: print(f"  {i+1}/{len(tasks)} acc_so_far={sum(r['correct'] for r in rows)/len(rows):.3f}", file=sys.stderr, flush=True)
wall = time.time() - t_all

def acc(rs): return sum(r["correct"] for r in rs) / len(rs) if rs else float("nan")
def brier(r):
    if not r.get("valid"): return 1.0
    return sum((r["probs"].get(k, 0.0) - (1.0 if k == r["expected"] else 0.0)) ** 2 for k in r["labels"])
def ece(rs, nb=10):
    pairs = [(max(r["probs"].values()), r["correct"]) for r in rs if r.get("valid")]
    if not pairs: return float("nan")
    e = 0.0
    for b in range(nb):
        lo, hi = b / nb, (b + 1) / nb
        sel = [(c, k) for c, k in pairs if (lo <= c < hi) or (b == nb - 1 and c == 1.0)]
        if sel: e += len(sel) / len(pairs) * abs(sum(k for _, k in sel) / len(sel) - sum(c for c, _ in sel) / len(sel))
    return e

fam = collections.defaultdict(list)
for r in rows: fam[r["family"]].append(r)
macro = sum(acc(v) for v in fam.values()) / len(fam)
lats = sorted(r["latency_s"] for r in rows)
summ = {
    "label": label, "n": len(rows), "accuracy": acc(rows), "macro_family_accuracy": macro,
    "invalid": sum(1 for r in rows if not r.get("valid")), "non_strict": sum(1 for r in rows if r.get("valid") and not r.get("strict_valid")),
    "brier_mean": sum(brier(r) for r in rows) / len(rows), "ece_top": ece(rows),
    "by_split": {s: {"n": len(v), "acc": round(acc(v), 4)} for s, v in sorted(collections.defaultdict(list, {s: [r for r in rows if r["split"] == s] for s in {r["split"] for r in rows}}).items())},
    "by_type": {s: {"n": len(v), "acc": round(acc(v), 4)} for s, v in sorted({s: [r for r in rows if r["type"] == s] for s in {r["type"] for r in rows}}.items())},
    "by_family": {k: {"n": len(v), "acc": round(acc(v), 4)} for k, v in sorted(fam.items())},
    "latency_s": {"mean": sum(lats) / len(lats), "p50": lats[len(lats) // 2], "p95": lats[int(len(lats) * 0.95)], "max": lats[-1], "wall": wall},
    "input_tokens": {"max": max((r.get("input_tokens") or 0) for r in rows), "mean": sum((r.get("input_tokens") or 0) for r in rows) / len(rows)},
}
json.dump(summ, open(f"/tmp/jev-{label}-summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
