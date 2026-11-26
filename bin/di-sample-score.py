#!/usr/bin/env python3
"""Score a Decision Index sample run as if the sample were the whole suite.

The kit's scorer divides answered rows by the FULL suite request count, so a
2,000-row sample gets an index deflated by ~1/70. This wrapper restricts
Suite.rows() to the sampled run_ids, so per-benchmark coverage becomes
answered / sampled (unsupported, errors and pending still count against it).

usage: di-sample-score.py <sample.jsonl.gz> <results.jsonl> <out_dir> [label]
"""
import gzip
import json
import sys
from pathlib import Path

from decision_index.pipeline import score_run
from decision_index.suite.io import Suite, read_jsonl

sample, results, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
label = sys.argv[4] if len(sys.argv) > 4 else results.parent.name
keep = {json.loads(l)["_evaluation"]["run_id"] for l in gzip.open(sample, "rt")}


class SampleSuite(Suite):
    def rows(self, apply_exclusions=False):
        for r in super().rows(apply_exclusions):
            if r["_evaluation"]["run_id"] in keep:
                yield r


suite = SampleSuite("suite-0.3", "0.3")
scores = score_run(suite, results, label, out)
idx = json.load(open(out / "index.json"))
print(json.dumps({"label": label, "sample_rows": len(keep), "completed": scores["completed"], "index": idx["index"], "raw_index": idx["raw_index"], "coverage": idx["coverage"],
                  "areas": [{k: a[k] for k in ("id", "skill", "raw", "coverage", "n")} for a in idx["areas"]]}, indent=1))
