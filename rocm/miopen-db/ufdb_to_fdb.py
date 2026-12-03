#!/usr/bin/env python3
"""Convert MIOpen user FindDB (.ufdb.txt) into system FindDB (.fdb.txt) format.

User FindDB entry format:
    KEY=SolverName:time_ms,workspace_bytes,AlgorithmName;...

System FindDB entry format (e.g. /opt/rocm/share/miopen/db/gfx803_32.HIP.fdb.txt):
    KEY=AlgorithmName:SolverName,time_ms,workspace_bytes,AlgorithmName,<unused>;...
"""
import argparse
import sys
from pathlib import Path


def convert_line(line: str) -> tuple[str, str] | None:
    line = line.strip()
    if not line or "=" not in line:
        return None
    key, rhs = line.split("=", 1)
    key = key.strip()
    if not key or not rhs.strip():
        return None

    best_by_algo: dict[str, tuple[float, str, str, str]] = {}
    for item in rhs.split(";"):
        item = item.strip()
        if not item or ":" not in item:
            continue
        solver, rest = item.split(":", 1)
        parts = [p.strip() for p in rest.split(",")]
        if len(parts) < 3:
            continue
        time_str, ws_str, algo = parts[0], parts[1], parts[2]
        try:
            t_val = float(time_str)
        except ValueError:
            continue
        if not algo or not solver:
            continue
        prev = best_by_algo.get(algo)
        if prev is None or t_val < prev[0]:
            best_by_algo[algo] = (t_val, solver, time_str, ws_str)

    if not best_by_algo:
        return None

    ordered = sorted(best_by_algo.items(), key=lambda kv: kv[1][0])
    rendered = ";".join(
        f"{algo}:{solver},{time_str},{ws_str},{algo},<unused>"
        for algo, (_t, solver, time_str, ws_str) in ordered
    )
    return key, rendered


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+", type=Path, help="Input .ufdb.txt file(s)")
    ap.add_argument("-o", "--output", required=True, type=Path, help="Output .fdb.txt path")
    args = ap.parse_args()

    merged: dict[str, str] = {}
    for inp in args.inputs:
        for raw in inp.read_text(encoding="utf-8").splitlines():
            parsed = convert_line(raw)
            if parsed is not None:
                k, v = parsed
                merged[k] = v

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as fh:
        for k in sorted(merged):
            fh.write(f"{k}={merged[k]}\n")

    print(f"Wrote {len(merged)} system FindDB entries -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
