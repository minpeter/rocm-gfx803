#!/usr/bin/env python3
"""Read-only parity and runtime benchmark harness comparing Rust and Blood gfx803 binaries.

Safety: Executes ONLY read-only subcommands, offline error paths, and --help/flag checks.
Never invokes GPU-mutating actions (`perf high`, `perf auto`, `tune --quick`, etc.).
"""

import argparse
import difflib
import json
import os
import re
import select
import statistics
import subprocess
import tempfile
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
    (["doctor", "--json"], "json_doctor"),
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
    (["tune", "--check"], "tune_check_text"),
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
    (["examples", "nonexistent-example-xyz"], "exact"),
]

# Read-only offline error-path checks run with an isolated empty cwd and PATH=/nonexistent
# so neither binary can invoke Docker, local rootfs, or touch the live GPU.
OFFLINE_PARITY_CASES = [
    (["info", "--rootfs", "/nonexistent-rocm-rootfs"], "exact"),
    (["bench", "--rootfs", "/nonexistent-rocm-rootfs"], "exact"),
    (["report", "--rootfs", "/nonexistent-rocm-rootfs"], "report_offline"),
    (["run", "--rootfs", "/nonexistent-rocm-rootfs", "true"], "exact"),
    (["verify", "--rootfs", "/nonexistent-rocm-rootfs", "--check-r800"], "exact"),
    (["tune", "--export-fdb"], "exact"),
]

BENCH_CMDS = [
    ("version", ["version"], 100),
    ("help", ["help"], 100),
    ("perf status --json", ["perf", "status", "--json"], 60),
    ("doctor --json", ["doctor", "--json"], 60),
    ("top --once --json", ["top", "--once", "--json"], 20),
    ("guard --json", ["guard", "--json"], 20),
]


def run_cmd(
    bin_path: str,
    args: list[str],
    *,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    p = subprocess.run([bin_path, *args], capture_output=True, text=True, cwd=cwd, env=env)
    return p.returncode, p.stdout, p.stderr


def json_shape(obj):
    """Recursive structural type signature covering every list element and length."""
    if isinstance(obj, dict):
        return {k: json_shape(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_shape(item) for item in obj]
    return type(obj).__name__


def parse_json_pair(r_out: str, b_out: str):
    try:
        rj = json.loads(r_out)
    except json.JSONDecodeError as exc:
        return None, None, f"rust invalid json: {exc}"
    try:
        bj = json.loads(b_out)
    except json.JSONDecodeError as exc:
        return None, None, f"blood invalid json: {exc}"
    return rj, bj, ""


def normalize_dynamic_telemetry_text(text: str) -> str:
    """Normalize live hardware readings (VRAM MiB/%, clocks, temp/fan/power, fault counts)
    while preserving all labels, units, card headers, and sections."""
    out_lines = []
    for line in text.splitlines():
        s = re.sub(r"\[[#-]+\]", "[<BAR>]", line)
        s = re.sub(r"\b\d+\s*/\s*\d+\s*MiB\b", "<USED> / <TOTAL> MiB", s)
        s = re.sub(r"\(\d+\.\d+% used, \d+ MiB free\)", "(<PCT>% used, <FREE> MiB free)", s)
        s = re.sub(
            r"\b\d+ MiB used / \d+ MiB total \(\d+ MiB free\)",
            "<USED> MiB used / <TOTAL> MiB total (<FREE> MiB free)",
            s,
        )
        s = re.sub(r"\b\d+ MiB free\b", "<FREE> MiB free", s)
        s = re.sub(r"\b\d+ MiB used\b", "<USED> MiB used", s)
        s = re.sub(r"(GPU Busy\s*:\s*)\d+%\s+(DPM Level\s*:)", r"\1<BUSY>%  \2", s)
        s = re.sub(r"\b\d+\s*/\s*\d+\s*MHz\s+(MCLK\s*:)", r"<ACT> / <MAX> MHz  \1", s)
        s = re.sub(r"\b\d+\s*/\s*\d+\s*MHz\s+", "<ACT> / <MAX> MHz  ", s)
        s = re.sub(r"\b\d+\s*/\s*\d+\s*MHz\b", "<ACT> / <MAX> MHz", s)
        s = re.sub(r"\bactive \d+ MHz\b", "active <ACT> MHz", s)
        s = re.sub(
            r"\bactive SCLK=\d+Mhz, MCLK=\d+Mhz\b",
            "active SCLK=<SCLK>Mhz, MCLK=<MCLK>Mhz",
            s,
        )
        s = re.sub(
            r"\b\d+\.\d+\s*C\s*/\s*\d+\s*RPM\s+(Power\s*:)",
            r"<TEMP> C / <FAN> RPM  \1",
            s,
        )
        s = re.sub(r"\b\d+\.\d+\s*C\b", "<TEMP> C", s)
        s = re.sub(r"\b\d+\s*RPM\b", "<FAN> RPM", s)
        s = re.sub(r"\b\d+\.\d+\s*W\b", "<PWR> W", s)
        s = re.sub(r"\(\d+ fault lines\)", "(<N> fault lines)", s)
        out_lines.append(s)
    return "\n".join(out_lines)


def normalize_doctor_json(obj):
    """Normalize only live-fluctuating MCLK/VRAM sensor numbers in doctor JSON."""
    if isinstance(obj, dict):
        return {k: normalize_doctor_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [normalize_doctor_json(v) for v in obj]
    if isinstance(obj, str):
        s = re.sub(r"\bactive \d+ MHz\b", "active <ACT> MHz", obj)
        s = re.sub(
            r"\b\d+ MiB used / \d+ MiB total \(\d+ MiB free\)",
            "<USED> MiB used / <TOTAL> MiB total (<FREE> MiB free)",
            s,
        )
        return s
    return obj


def check_sigpipe_parity(rust_bin: str, blood_bin: str) -> tuple[bool, str]:
    """Verify piping `top --interval-ms 50` and closing stdout after 1 line exits 0 cleanly."""
    results = {}
    for label, bin_path in (("rust", rust_bin), ("blood", blood_bin)):
        proc = subprocess.Popen(
            [bin_path, "top", "--interval-ms", "50"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stdout is not None
        first_line = proc.stdout.readline()
        proc.stdout.close()
        try:
            rc = proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            return False, f"{label} hung after stdout pipe closed"
        stderr = proc.stderr.read() if proc.stderr is not None else ""
        if proc.stderr is not None:
            proc.stderr.close()
        results[label] = (rc, bool(first_line.strip()), stderr)

    r_rc, r_has_line, r_err = results["rust"]
    b_rc, b_has_line, b_err = results["blood"]
    if r_rc != 0 or b_rc != 0 or not r_has_line or not b_has_line or r_err != b_err:
        return (
            False,
            f"sigpipe mismatch: rust=(rc={r_rc}, line={r_has_line}, err={r_err!r}) "
            f"blood=(rc={b_rc}, line={b_has_line}, err={b_err!r})",
        )
    return True, ""


def check_large_interval_sleep(blood_bin: str) -> tuple[bool, str]:
    """Verify huge `--interval-ms` values emit 1 frame, then sleep without trapping (exit 101) or busy-spinning."""
    for interval in ("10000000000000", "18446744073709551615"):
        proc = subprocess.Popen(
            [blood_bin, "top", "--interval-ms", interval],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.stdout is not None
        chunks: list[str] = []
        deadline = time.monotonic() + 5.0
        saw_header = False
        while time.monotonic() < deadline:
            ready, _, _ = select.select([proc.stdout], [], [], 0.1)
            if ready:
                line = proc.stdout.readline()
                if not line:
                    break
                chunks.append(line)
                if "=== gfx803 top " in line:
                    saw_header = True
                    break
            elif proc.poll() is not None:
                break

        if not saw_header:
            proc.terminate()
            out_tail, err = proc.communicate(timeout=2.0)
            return (
                False,
                f"interval={interval} did not emit first frame (rc={proc.returncode}, err={err!r}, out={(''.join(chunks) + out_tail)[:160]!r})",
            )

        # After frame 1 is emitted, wait 0.25s: process must stay alive (no exit 101) and emit no 2nd frame.
        time.sleep(0.25)
        polled = proc.poll()
        if polled is not None:
            out_tail, err = proc.communicate(timeout=2.0)
            return (
                False,
                f"interval={interval} exited early after frame 1 rc={polled} err={err!r} out={out_tail[:120]!r}",
            )
        proc.terminate()
        try:
            out_tail, err = proc.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            out_tail, err = proc.communicate()
        full_out = "".join(chunks) + out_tail
        headers = full_out.count("=== gfx803 top ")
        if headers != 1 or err:
            return (
                False,
                f"interval={interval} expected 1 frame and empty stderr, got frames={headers} err={err!r}",
            )
    return True, ""


def evaluate_case(
    args: list[str],
    mode: str,
    r_rc: int,
    r_out: str,
    r_err: str,
    b_rc: int,
    b_out: str,
    b_err: str,
) -> tuple[bool, str]:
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
    elif mode in ("json", "json_doctor"):
        if r_rc != 0 or b_rc != 0:
            if r_out != b_out or r_err != b_err:
                ok = False
                note = "non-zero json error output mismatch"
        else:
            rj, bj, err = parse_json_pair(r_out, b_out)
            if err:
                ok = False
                note = err
            else:
                if mode == "json_doctor":
                    rj = normalize_doctor_json(rj)
                    bj = normalize_doctor_json(bj)
                if rj != bj or r_err != b_err:
                    ok = False
                    note = "json mismatch"
    elif mode == "json_top":
        if r_rc != 0 or b_rc != 0:
            if r_out != b_out or r_err != b_err:
                ok = False
                note = "top error output mismatch"
        else:
            rj, bj, err = parse_json_pair(r_out, b_out)
            if err:
                ok = False
                note = err
            elif (
                json_shape(rj) != json_shape(bj)
                or rj.get("schema") != bj.get("schema")
                or rj.get("cli_version") != bj.get("cli_version")
                or len(rj.get("cards", [])) != len(bj.get("cards", []))
                or rj.get("kernel_health", {}).get("status") != bj.get("kernel_health", {}).get("status")
                or r_err != b_err
            ):
                ok = False
                note = "top json shape mismatch"
    elif mode == "json_guard":
        rj, bj, err = parse_json_pair(r_out, b_out)
        if err:
            ok = False
            note = err
        elif (
            json_shape(rj) != json_shape(bj)
            or rj.get("schema") != bj.get("schema")
            or rj.get("cli_version") != bj.get("cli_version")
            or rj.get("safe") != bj.get("safe")
            or rj.get("exit_code") != bj.get("exit_code")
            or rj.get("min_free_mib") != bj.get("min_free_mib")
            or len(rj.get("cards", [])) != len(bj.get("cards", []))
            or len(rj.get("findings", [])) != len(bj.get("findings", []))
            or len(rj.get("processes", [])) != len(bj.get("processes", []))
            or len(rj.get("recommendations", [])) != len(bj.get("recommendations", []))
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
            rj, bj, err = parse_json_pair(r_out, b_out)
            if err:
                ok = False
                note = err
            elif (
                json_shape(rj) != json_shape(bj)
                or rj.get("schema") != bj.get("schema")
                or rj.get("cli_version") != bj.get("cli_version")
                or len(rj.get("cards", [])) != len(bj.get("cards", []))
                or [c.get("card") for c in rj.get("cards", [])] != [c.get("card") for c in bj.get("cards", [])]
                or [c.get("power_dpm_force_performance_level") for c in rj.get("cards", [])]
                != [c.get("power_dpm_force_performance_level") for c in bj.get("cards", [])]
                or r_err != b_err
            ):
                ok = False
                note = "perf json shape mismatch"
    elif mode in ("doctor_text", "top_text", "perf_text", "guard_text", "report_offline", "tune_check_text"):
        r_norm = normalize_dynamic_telemetry_text(r_out)
        b_norm = normalize_dynamic_telemetry_text(b_out)
        if r_norm != b_norm or r_err != b_err:
            ok = False
            note = f"{mode} normalized diff or stderr mismatch"
    return ok, note


def print_case_result(
    label: str,
    ok: bool,
    r_rc: int,
    b_rc: int,
    note: str,
    r_out: str = "",
    b_out: str = "",
    r_err: str = "",
    b_err: str = "",
) -> None:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {label} rc=({r_rc},{b_rc}) {note}".rstrip())
    if not ok:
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


def run_parity(rust_bin: str, blood_bin: str) -> int:
    rust_bin = os.path.abspath(rust_bin)
    blood_bin = os.path.abspath(blood_bin)
    failures = 0
    total = 0

    with tempfile.TemporaryDirectory(prefix="gfx803-parity-offline-") as tmpdir:
        # Shadow `docker` with a stub exiting 127 so read-only `--help` checks (such as
        # `verify --help`) exercise the local repo fallback script instead of pulling the
        # multi-GB ROCm Docker image on runners that have Docker installed without a local rootfs.
        no_docker_bin = os.path.join(tmpdir, "no-docker-bin")
        os.makedirs(no_docker_bin, exist_ok=True)
        docker_stub = os.path.join(no_docker_bin, "docker")
        with open(docker_stub, "w", encoding="utf-8") as fh:
            fh.write("#!/bin/sh\nexit 127\n")
        os.chmod(docker_stub, 0o755)
        no_docker_env = dict(os.environ)
        no_docker_env["PATH"] = f"{no_docker_bin}:{os.environ.get('PATH', '')}"
        no_docker_env["ROCM10_ROOT"] = os.path.join(tmpdir, "missing-rootfs")

        for args, mode in PARITY_CASES:
            total += 1
            # Retry live `/proc` guard checks once in case a transient host GPU process
            # spawns or exits in the window between the Rust and Blood invocations.
            attempts = 2 if mode in ("guard_text", "json_guard") else 1
            case_env = no_docker_env if args == ["verify", "--help"] else None
            ok = False
            note = ""
            r_rc = b_rc = 0
            r_out = b_out = r_err = b_err = ""
            for _ in range(attempts):
                r_rc, r_out, r_err = run_cmd(rust_bin, args, env=case_env)
                b_rc, b_out, b_err = run_cmd(blood_bin, args, env=case_env)
                ok, note = evaluate_case(args, mode, r_rc, r_out, r_err, b_rc, b_out, b_err)
                if ok:
                    break
            print_case_result(f"args={args}", ok, r_rc, b_rc, note, r_out, b_out, r_err, b_err)
            if not ok:
                failures += 1

        offline_env = {
            "PATH": "/nonexistent",
            "HOME": tmpdir,
            "MIOPEN_USER_DB_PATH": os.path.join(tmpdir, "miopen-empty"),
            "ROCM10_ROOT": os.path.join(tmpdir, "missing-rootfs"),
        }
        os.makedirs(offline_env["MIOPEN_USER_DB_PATH"], exist_ok=True)
        for args, mode in OFFLINE_PARITY_CASES:
            total += 1
            r_rc, r_out, r_err = run_cmd(rust_bin, args, cwd=tmpdir, env=offline_env)
            b_rc, b_out, b_err = run_cmd(blood_bin, args, cwd=tmpdir, env=offline_env)
            ok, note = evaluate_case(args, mode, r_rc, r_out, r_err, b_rc, b_out, b_err)
            print_case_result(f"offline args={args}", ok, r_rc, b_rc, note, r_out, b_out, r_err, b_err)
            if not ok:
                failures += 1

    # SIGPIPE parity check
    total += 1
    sig_ok, sig_note = check_sigpipe_parity(rust_bin, blood_bin)
    print(f"[{'PASS' if sig_ok else 'FAIL'}] sigpipe top --interval-ms 50 {sig_note}".rstrip())
    if not sig_ok:
        failures += 1

    # Large u64 interval sleep safety check
    total += 1
    sleep_ok, sleep_note = check_large_interval_sleep(blood_bin)
    print(f"[{'PASS' if sleep_ok else 'FAIL'}] large-interval top sleep safety {sleep_note}".rstrip())
    if not sleep_ok:
        failures += 1

    print(f"\nParity summary: {total - failures}/{total} passed, {failures} failed")
    return 1 if failures else 0


def run_bench(rust_bin: str, blood_bin: str, quick: bool = False) -> int:
    rust_bin = os.path.abspath(rust_bin)
    blood_bin = os.path.abspath(blood_bin)
    warmups = 3 if quick else 5
    rss_runs = 3 if quick else 5

    def measure(bin_path: str, args: list[str], reps: int) -> dict:
        t0 = time.perf_counter()
        first = subprocess.run([bin_path, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        cold_ms = (time.perf_counter() - t0) * 1000.0
        for _ in range(warmups):
            subprocess.run([bin_path, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        samples = []
        t_before = os.times()
        for _ in range(reps):
            s0 = time.perf_counter()
            p = subprocess.run([bin_path, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            samples.append((time.perf_counter() - s0) * 1000.0)
            if p.returncode != first.returncode:
                raise RuntimeError(
                    f"inconsistent return code for {bin_path} {args}: {p.returncode} vs {first.returncode}"
                )
        t_after = os.times()
        rss_samples = []
        if os.path.exists("/usr/bin/time"):
            for _ in range(rss_runs):
                p = subprocess.run(
                    ["/usr/bin/time", "-v", bin_path, *args],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for line in p.stderr.splitlines():
                    if "Maximum resident set size" in line:
                        rss_samples.append(int(line.split(":")[-1].strip()))
                        break
        return {
            "rc": first.returncode,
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
            "peak_rss_kib": int(statistics.median(rss_samples)) if rss_samples else 0,
        }

    print(
        f"Binary sizes: Rust={os.path.getsize(rust_bin):,} B | "
        f"Blood={os.path.getsize(blood_bin):,} B"
    )
    print(
        f"{'Command':<20} {'N':>4} {'Cold R/B(ms)':>15} {'Med R/B(ms)':>15} "
        f"{'CPU R/B(ms)':>14} {'RSS R/B(KiB)':>17}"
    )
    print("-" * 90)
    for label, args, default_reps in BENCH_CMDS:
        reps = max(10, default_reps // 3) if quick else default_reps
        r = measure(rust_bin, args, reps)
        b = measure(blood_bin, args, reps)
        if r["rc"] != b["rc"]:
            print(f"[FAIL] return code mismatch on {label}: rust={r['rc']} blood={b['rc']}")
            return 1
        print(
            f"{label:<20} {reps:>4d} "
            f"{r['cold_ms']:>6.2f}/{b['cold_ms']:<8.2f} "
            f"{r['median_ms']:>6.2f}/{b['median_ms']:<8.2f} "
            f"{r['cpu_ms']:>6.2f}/{b['cpu_ms']:<7.2f} "
            f"{r['peak_rss_kib']:>7d}/{b['peak_rss_kib']:<9d}"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Rust vs Blood gfx803 CLI parity & benchmark harness")
    ap.add_argument("--rust", required=True, help="Path to Rust gfx803 binary")
    ap.add_argument("--blood", required=True, help="Path to Blood gfx803 binary")
    ap.add_argument("--bench", action="store_true", help="Run read-only runtime benchmark instead of parity")
    ap.add_argument("--quick", action="store_true", help="Use fewer benchmark repetitions for quick checks")
    args = ap.parse_args()
    if args.bench:
        return run_bench(args.rust, args.blood, quick=args.quick)
    return run_parity(args.rust, args.blood)


if __name__ == "__main__":
    raise SystemExit(main())
