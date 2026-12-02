#!/usr/bin/env python3
"""Proportional per-family subset of a DI rows file.
usage: di-subsample.py in.jsonl.gz out.jsonl.gz fraction [min_per_family]
Takes the first ceil(n*fraction) rows of every family (deterministic, order preserved)."""
import gzip, json, math, sys
from collections import Counter, defaultdict

src, dst, frac = sys.argv[1], sys.argv[2], float(sys.argv[3])
mn = int(sys.argv[4]) if len(sys.argv) > 4 else 8
rows = [json.loads(l) for l in gzip.open(src, "rt")]
per = Counter(r["family"] for r in rows)
quota = {f: max(mn, math.ceil(n * frac)) for f, n in per.items()}
taken = defaultdict(int)
out = []
for r in rows:
    f = r["family"]
    if taken[f] < quota[f]:
        taken[f] += 1
        out.append(r)
with gzip.open(dst, "wt") as w:
    for r in out:
        w.write(json.dumps(r, ensure_ascii=False) + "\n")
print(f"{len(out)} rows, {len(per)} families; top: {sorted(taken.items(), key=lambda x: -x[1])[:5]}")
