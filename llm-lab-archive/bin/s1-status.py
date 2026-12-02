#!/usr/bin/env python3
import json, os, sys
for L in sys.argv[1:]:
    o = [L]
    try:
        s = json.load(open(f"/tmp/td-{L}-summary.json")); o.append(f"TD acc {s['acc']:.3f} kl {s['kl']:.3f} brier {s['brier']:.3f} ece {s['ece']:.3f} p50 {s['latency_s']['p50']:.1f}s")
    except Exception: o.append("TD -")
    try:
        s = json.load(open(f"/tmp/jev-{L}-summary.json")); o.append(f"JEV acc {s['accuracy']:.3f} hard {s['by_split']['hard']['acc']:.3f}")
    except Exception: o.append("JEV -")
    try:
        s = json.load(open(f"/tmp/kjev-{L}-summary.json")); o.append(f"KO acc {s['acc_pooled_est']:.3f} err {s['errors']} inv {s['invalid']} p50 {s['latency_s']['p50']:.2f}s")
    except Exception: o.append("KO -")
    d = os.path.expanduser(f"~/S1MB/evaluator/data/results/{L}-en-lim20")
    o.append(f"S1MB {len([f for f in os.listdir(d) if f.endswith('.json')])}/137" if os.path.isdir(d) else "S1MB -")
    print(" | ".join(o))
