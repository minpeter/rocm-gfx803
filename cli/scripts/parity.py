#!/usr/bin/env python3
"""Read-only parity and runtime benchmark harness comparing Rust and Blood gfx803 binaries.

Safety: Executes ONLY read-only subcommands and --help/error flag paths.
Never invokes GPU-mutating actions (`perf high`, `perf auto`, `tune --quick`, etc.).
"""

import argparse
import difflib
import json
import os
import statistics
import subprocess
import sys
import time


PARITY_CASES = [
    (["version"], "exact"),
    (["--version"], "exact"),
    (["-V"], "exact"),
    (["help"], "help"),
    (["--help"], "help"),
    (["-h"], "help"),
    ([], "help"),
    (["definitely-bogus"], "exact"),
    (["doctor"], "doctor_text"),
    (["doctor", "--json"], "json"),
    (["doctor", "--strict"], "doctor_text"),
    (["top", "--once"], "top_text"),
    (["top", "--once", "--json"], "json_top"),
    (["top", "--help"], "exact"),
    (["top", "--bogus"], "exact"),
    (["guard"], "guard_text"),
    (["guard", "--json"], "json_guard"),
    (["guard", "--min-free-mib", "999999", "--json"], "json_guard"),
    (["guard", "--help"], "exact"),
    (["guard", "--bogus"], "exact"),
    (["perf"], "perf_text"),
    (["perf", "status"], "perf_text"),
    (["perf", "status", "--json"], "json_perf"),
    (["perf", "--help"], "exact"),
    (["perf", "turbo"], "exact"),
    (["tune", "--help"], "exact"),
    (["tune", "--check"], "exact"),
    (["tune", "--bogus"], "exact"),
    (["info", "--help"], "exact"),
    (["info", "--bogus"], "exact"),
    (["bench", "--help"], "exact"),
    (["bench", "--bogus"], "exact"),
    (["report", "--help"], "exact"),
    (["report", "--bogus"], "exact"),
    (["run", "--help"], "exact"),
    (["run", "--image"], "exact"),
    (["verify", "--help"], "exact"),
    (["verify", "--rootfs"], "exact"),
    (["pull", "--help"], "exact"),
    (["pull", "--bogus"], "exact"),
    (["examples", "--list"], "exact"),
]

BENCH_CMDS = [
    ("version", ["version"], 60),
    ("help", ["help"], 60),
    ("perf status --json", ["perf", "status", "--json"], 40),
    ("doctor --json", ["doctor", "--json"], 30),
    ("top --once --json", ["top", "--once", "--json"], 15),
    ("guard --json", ["guard", "--json"], 15),
]


def run_cmd(bin_path: str, args: list[str]) -> tuple[int, str, str]:
    p = subprocess.run([bin_path, *args], capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def json_shape(obj):
    if isinstance(obj, dict):
        return {k: json_shape(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_shape(obj[0])] if obj else []
    return type(obj).__name__


def run_parity(rust_bin: str, blood_bin: str) -> int:
    failures = 0
    for args, mode in PARITY_CASES:
        r_rc, r_out, r_err = run_cmd(rust_bin, args)
        b_rc, b_out, b_err = run_cmd(blood_bin, args)
        ok = r_rc == b_rc
        note = ""
        if mode == "exact":
            if r_out != b_out or r_err != b_err:
                ok = False
                note = "stdout/stderr diff"
        elif mode == "help":
            r_norm = r_out.replace("Zero-dependency Rust CLI", "Zero-dependency Blood CLI")
            if r_norm != b_out or r_err != b_err:
                ok = False
                note = "help diff beyond Rust/Blood subtitle"
        elif mode == "json":
            rj, bj = json.loads(r_out), json.loads(b_out)
            if rj != bj or r_err != b_err:
                ok = False
                note = "json mismatch"
        elif mode == "json_top":
            rj, bj = json.loads(r_out), json.loads(b_out)
            if (
                json_shape(rj) != json_shape(bj)
                or rj["schema"] != bj["schema"]
                or rj["cli_version"] != bj["cli_version"]
                or len(rj["cards"]) != len(bj["cards"])
                or r_err != b_err
            ):
                ok = False
                note = "top json shape mismatch"
        elif mode == "json_guard":
            rj, bj = json.loads(r_out), json.loads(b_out)
            if (
                json_shape(rj) != json_shape(bj)
                or rj["schema"] != bj["schema"]
                or rj["safe"] != bj["safe"]
                or rj["exit_code"] != bj["exit_code"]
                or r_err != b_err
            ):
                ok = False
                note = "guard json mismatch"
        elif mode == "json_perf":
            if r_rc != 0 or b_rc != 0:
                if r_out != b_out or r_err != b_err:
                    ok = False
                    note = "perf error output mismatch"
            else:
                rj, bj = json.loads(r_out), json.loads(b_out)
                if (
                    json_shape(rj) != json_shape(bj)
                    or rj["schema"] != bj["schema"]
                    or len(rj["cards"]) != len(bj["cards"])
                    or r_err != b_err
                ):
                    ok = False
                    note = "perf json shape mismatch"
        elif mode == "guard_text":
            r_lines = r_out.splitlines()
            b_lines = b_out.splitlines()
            if (
                not r_lines
                or not b_lines
                or r_lines[0] != b_lines[0]
                or r_lines[1:2] != b_lines[1:2]
                or r_err != b_err
            ):
                ok = False
                note = "guard text header or stderr mismatch"
        elif mode in ("doctor_text", "top_text", "perf_text"):
            if len(r_out.splitlines()) != len(b_out.splitlines()) or r_err != b_err:
                ok = False
                note = "line count or stderr mismatch"
            elif mode == "doctor_text" and r_out != b_out:
                ok = False
                note = "doctor text diff"

        status = "PASS" if ok else "FAIL"
        print(f"[{status}] args={args} rc=({r_rc},{b_rc}) {note}".rstrip())
        if not ok:
            failures += 1
            if r_out != b_out:
                diff = "".join(
                    difflib.unified_diff(
                        r_out.splitlines(True),
                        b_out.splitlines(True),
                        fromfile="rust.stdout",
                        tofile="blood.stdout",
                    )
                )
                print(diff[:1200])
            if r_err != b_err:
                diff = "".join(
                    difflib.unified_diff(
                        r_err.splitlines(True),
                        b_err.splitlines(True),
                        fromfile="rust.stderr",
                        tofile="blood.stderr",
                    )
                )
                print(diff[:1200])

    total = len(PARITY_CASES)
    print(f"\nParity summary: {total - failures}/{total} passed, {failures} failed")
    return 1 if failures else 0


def run_bench(rust_bin: str, blood_bin: str) -> int:
    def measure(bin_path: str, args: list[str], reps: int) -> dict:
        t0 = time.perf_counter()
        subprocess.run([bin_path, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        cold_ms = (time.perf_counter() - t0) * 1000.0
        for _ in range(3):
            subprocess.run([bin_path, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        samples = []
        t_before = os.times()
        for _ in range(reps):
            s0 = time.perf_counter()
            subprocess.run([bin_path, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            samples.append((time.perf_counter() - s0) * 1000.0)
        t_after = os.times()
        rss = 0
        if os.path.exists("/usr/bin/time"):
            p = subprocess.run(
                ["/usr/bin/time", "-v", bin_path, *args],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
            for line in p.stderr.splitlines():
                if "Maximum resident set size" in line:
                    rss = int(line.split(":")[-1].strip())
        return {
            "cold_ms": round(cold_ms, 2),
            "median_ms": round(statistics.median(samples), 2),
            "min_ms": round(min(samples), 2),
            "cpu_ms": round(
                ((t_after.children_user - t_before.children_user)
                 + (t_after.children_system - t_before.children_system))
                * 1000.0
                / reps,
                2,
            ),
            "peak_rss_kib": rss,
        }

    print(
        f"Binary sizes: Rust={os.path.getsize(rust_bin):,} B | "
        f"Blood={os.path.getsize(blood_bin):,} B"
    )
    print(f"{'Command':<22} {'Rust med(ms)':>12} {'Blood med(ms)':>14} {'Rust RSS(KiB)':>14} {'Blood RSS(KiB)':>15}")
    print("-" * 81)
    for label, args, reps in BENCH_CMDS:
        r = measure(rust_bin, args, reps)
        b = measure(blood_bin, args, reps)
        print(
            f"{label:<22} {r['median_ms']:>12.2f} {b['median_ms']:>14.2f} "
            f"{r['peak_rss_kib']:>14d} {b['peak_rss_kib']:>15d}"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Rust vs Blood gfx803 CLI parity & benchmark harness")
    ap.add_argument("--rust", required=True, help="Path to Rust gfx803 binary")
    ap.add_argument("--blood", required=True, help="Path to Blood gfx803 binary")
    ap.add_argument("--bench", action="store_true", help="Run read-only runtime benchmark instead of parity")
    args = ap.parse_args()
    if args.bench:
        return run_bench(args.rust, args.blood)
    return run_parity(args.rust, args.blood)


if __name__ == "__main__":
    raise SystemExit(main())
