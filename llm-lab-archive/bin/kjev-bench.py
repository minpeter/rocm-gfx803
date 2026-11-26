#!/usr/bin/env python3
"""DaehanKim/korean-jev-benchmark (Korean decision MCQ, 22 subsets) against a /v1/systemone server.

Native-API mode of the card's "JEV 1.13 hosted API reference": item -> state, instruction -> instructions,
choices -> criteria {id: text}; the returned `choice` is compared with `answer_id` (released order kept).
usage: S1_URL=http://127.0.0.1:8100/v1/systemone kjev-bench.py <label> [rows.jsonl] [full-counts.json]
Writes /tmp/kjev-<label>.jsonl (per item) and /tmp/kjev-<label>-summary.json.
Pooled accuracy is estimated as sum_s (N_s / N) * acc_s with N_s = the full-set subset sizes (the sample is
stratified with a 40-item floor, so a flat mean would over-weight the small subsets).
"""
import collections, json, math, os, sys, time, urllib.request

label = sys.argv[1]
path = sys.argv[2] if len(sys.argv) > 2 else "/tmp/kjev-a-sample.jsonl"
counts_path = sys.argv[3] if len(sys.argv) > 3 else "/tmp/kjev-a-counts.json"
URL = os.environ.get("S1_URL", "http://127.0.0.1:8090/v1/systemone")
FULL = json.load(open(counts_path)) if os.path.exists(counts_path) else None


def post(body, timeout=900):
    req = urllib.request.Request(URL, data=json.dumps(body, ensure_ascii=False).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


rows = [json.loads(l) for l in open(path)]
out = open(f"/tmp/kjev-{label}.jsonl", "w")
res = []; lats = []; errors = 0; invalid = 0; toks = []
t_all = time.time()
for i, r in enumerate(rows):
    crit = {c["id"]: c["text"] for c in r["choices"]}
    body = {"state": r["item"], "questions": {"decision": {"type": "choice", "instructions": r["instruction"], "criteria": crit}}}
    t0 = time.time()
    try:
        resp = post(body); err = None
    except Exception as e:
        resp = {"answers": {}}; err = f"{type(e).__name__}: {str(e)[:200]}"; errors += 1
    lat = time.time() - t0; lats.append(lat)
    if resp.get("usage"): toks.append(resp["usage"].get("input_tokens", 0))
    a = resp.get("answers", {}).get("decision", {})
    pr = a.get("probabilities") if isinstance(a.get("probabilities"), dict) else None
    pred = a.get("choice")
    if pred is None and pr:
        pred = max(sorted(pr), key=lambda k: pr[k])
    if pred not in crit:
        invalid += 1; pred = None
    p_pred = float(pr.get(pred, float("nan"))) if (pr and pred) else None
    p_gold = float(pr.get(r["answer_id"], 0.0)) if pr else None
    d = {"id": r["id"], "source": r["source"], "subset": r["subset"], "n_opt": len(crit), "pred": pred, "gold": r["answer_id"],
         "correct": pred == r["answer_id"], "p_pred": p_pred, "p_gold": p_gold, "latency_s": lat, "error": err}
    res.append(d); out.write(json.dumps(d, ensure_ascii=False) + "\n"); out.flush()
    if (i + 1) % 100 == 0:
        print(f"  {i+1}/{len(rows)} acc={sum(x['correct'] for x in res)/len(res):.3f} mean_lat={sum(lats)/len(lats):.2f}s", file=sys.stderr, flush=True)
wall = time.time() - t_all


def acc(xs):
    return round(sum(x["correct"] for x in xs) / len(xs), 4) if xs else None


by_subset = {s: [x for x in res if x["subset"] == s] for s in sorted({x["subset"] for x in res})}
by_source = {s: [x for x in res if x["source"] == s] for s in sorted({x["source"] for x in res})}
if FULL:
    N = sum(FULL.values())
    pooled = sum(FULL[s] / N * acc(xs) for s, xs in by_subset.items() if s in FULL)
    # per-source pooled the same way
    src_pooled = {}
    for src, xs in by_source.items():
        subs = {s for s in by_subset if any(x["source"] == src for x in by_subset[s])}
        n = sum(FULL[s] for s in subs)
        src_pooled[src] = round(sum(FULL[s] / n * acc(by_subset[s]) for s in subs), 4)
else:
    pooled = acc(res); src_pooled = {s: acc(xs) for s, xs in by_source.items()}
nll = [-math.log(max(x["p_gold"], 1e-9)) for x in res if x["p_gold"] is not None]
ls = sorted(lats)
summ = {"label": label, "items": len(rows), "errors": errors, "invalid": invalid,
        "acc_pooled_est": round(pooled, 4), "acc_flat": acc(res),
        "nll_gold": round(sum(nll) / len(nll), 4) if nll else None,
        "by_source": src_pooled, "by_subset": {s: {"n": len(xs), "acc": acc(xs)} for s, xs in by_subset.items()},
        "latency_s": {"mean": sum(ls) / len(ls), "p50": ls[len(ls) // 2], "p95": ls[int(len(ls) * 0.95)], "max": ls[-1], "wall": wall},
        "decisions_per_s": round(len(rows) / wall, 2),
        "input_tokens": {"mean": sum(toks) / len(toks) if toks else None, "max": max(toks) if toks else None}}
json.dump(summ, open(f"/tmp/kjev-{label}-summary.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(summ, indent=1, ensure_ascii=False))
