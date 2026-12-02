#!/usr/bin/env python3
"""Host-side orchestrator: runs bench_one.py per model in a fresh chroot process, scores CER,
saves transcripts and (re)builds results.json from everything in results/.

Usage:
  run_bench.py run <key> [<key>...]
  run_bench.py runall <key> [<key>...]
  run_bench.py aggregate [missing_reason]

Overridable environment variables:
  BAKEOFF_DIR         Directory with models.json, rate_1.0.wav, rate_1.0.txt (default: script dir)
  APP_DIR / VENV_DIR  ASR server runtime dir / venv (default: ../server/venv)
  ASR_VENV_PYTHON     Python inside ROCm chroot (default: $VENV_DIR/bin/python)
  BAKEOFF_REF_TXT     Reference transcript for CER scoring (default: $BAKEOFF_DIR/rate_1.0.txt)
  BAKEOFF_VRAM_USED   DRM VRAM sysfs path (default: /sys/class/drm/card0/device/mem_info_vram_used)
  HF_HOME             HuggingFace cache path (default: $HOME/.cache/huggingface)
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BASE = Path(os.environ.get("BAKEOFF_DIR", str(SCRIPT_DIR)))
APP_DIR = Path(os.environ.get("APP_DIR", str(SCRIPT_DIR.parent / "server")))
VENV_DIR = Path(os.environ.get("VENV_DIR", str(APP_DIR / "venv")))
VENV_PY = os.environ.get("ASR_VENV_PYTHON", str(VENV_DIR / "bin" / "python"))
HF_HOME = os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
VRAM = os.environ.get("BAKEOFF_VRAM_USED", "/sys/class/drm/card0/device/mem_info_vram_used")
REF_TXT = Path(os.environ.get("BAKEOFF_REF_TXT", str(BASE / "rate_1.0.txt")))
MODELS_JSON = Path(os.environ.get("BAKEOFF_MODELS_JSON", str(BASE / "models.json")))

DROP = set(" \t\r\n.,?!，。！？、~…\"'“”‘’()[]{}·・")
with open(MODELS_JSON, encoding="utf-8") as _mf:
    MODELS = json.load(_mf)

_REF_CACHE: str | None = None


def get_ref() -> str:
    global _REF_CACHE
    if _REF_CACHE is None:
        if REF_TXT.exists():
            _REF_CACHE = REF_TXT.read_text(encoding="utf-8")
        else:
            _REF_CACHE = ""
    return _REF_CACHE


def norm(s: str) -> str:
    return "".join(c for c in s if c not in DROP)


def lev(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(hyp: str | None) -> float:
    r, h = norm(get_ref()), norm(hyp or "")
    return round(lev(r, h) / max(1, len(r)), 4)


def vram_gib() -> float:
    try:
        return int(Path(VRAM).read_text(encoding="utf-8")) / 2**30
    except Exception:
        return 0.0


def wait_vram(limit_gib: float = 0.49, timeout: int = 120) -> bool:
    t = time.time()
    while time.time() - t < timeout:
        if vram_gib() < limit_gib:
            return True
        time.sleep(2)
    return False


def weights_ok(spec: dict) -> bool:
    """True if the HF snapshot has complete weights (no broken symlinks / missing shards)."""
    if spec.get("local") and os.path.isdir(spec["local"]):
        return True
    org_name = spec["repo"].replace("/", "--")
    snaps = glob.glob(f"{HF_HOME}/hub/models--{org_name}/snapshots/*")
    for sn in snaps:
        if spec["kind"] in ("whisper", "nemotron"):
            if not os.path.exists(f"{sn}/model.safetensors"):
                continue
        idx = f"{sn}/model.safetensors.index.json"
        if os.path.exists(idx):
            with open(idx, encoding="utf-8") as f:
                shards = set(json.load(f)["weight_map"].values())
            if not all(os.path.exists(f"{sn}/{x}") for x in shards):
                continue
        elif not (glob.glob(f"{sn}/*.safetensors") or glob.glob(f"{sn}/*.pt")):
            continue
        if all(os.path.exists(f) for f in glob.glob(f"{sn}/*")):
            return True
    return False


def run(key: str) -> None:
    (BASE / "results").mkdir(parents=True, exist_ok=True)
    (BASE / "transcripts").mkdir(parents=True, exist_ok=True)
    spec = next(m for m in MODELS if m["key"] == key)
    out = BASE / "results" / f"{key}.json"
    if not weights_ok(spec):
        res = {
            "key": key, "repo": spec["repo"], "kind": spec["kind"], "status": "skipped", "oom": False,
            "error": "weights not fully downloaded (download failed/incomplete after retries); not benchmarked",
        }
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{key}] skipped: weights incomplete", flush=True)
        aggregate("not yet run")
        return
    if out.exists():
        out.unlink()
    env = [
        f"BAKEOFF_DIR={BASE}",
        f"ASR_APP_DIR={APP_DIR}",
        f"HF_HOME={HF_HOME}",
    ]
    if spec["kind"] == "sensevoice":
        env.append(f"BAKEOFF_EXTRA_PATH={BASE / 'extra_funasr'}")
    elif spec["kind"] == "nemotron":
        env.append(f"BAKEOFF_PRIORITY_PATH={BASE / 'extra_tf5'}")
    if not wait_vram():
        print(f"[{key}] WARNING: VRAM not free before start: {vram_gib():.2f} GiB", flush=True)
    log = BASE / "results" / f"{key}.log"
    print(f"[{key}] start", flush=True)
    t = time.time()
    per_model_s = int(os.environ.get("BAKEOFF_PER_MODEL_S", "600"))
    env.append(f"BAKEOFF_TIMEOUT_S={per_model_s}")
    with open(log, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            [
                str(SCRIPT_DIR / "chroot_run.sh"), *env, "--",
                VENV_PY, "-u", str(SCRIPT_DIR / "bench_one.py"), key, str(out),
            ],
            stdout=lf, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            proc.wait(timeout=per_model_s + 60)
        except subprocess.TimeoutExpired:
            print(f"[{key}] HARD TIMEOUT after {per_model_s + 60}s -> killing", flush=True)
            subprocess.run(["sudo", "-n", "pkill", "-9", "-f", f"bench_one.py {key} "], check=False)
            try:
                os.killpg(proc.pid, 9)
            except Exception:  # noqa: BLE001
                pass
            proc.wait()
            if not out.exists():
                out.write_text(
                    json.dumps(
                        {
                            "key": key, "repo": spec["repo"], "kind": spec["kind"], "status": "error",
                            "oom": False, "error": f"timeout: killed after {per_model_s + 60}s (hung)",
                        },
                        ensure_ascii=False, indent=1,
                    ),
                    encoding="utf-8",
                )
    if out.exists():
        res = json.loads(out.read_text(encoding="utf-8"))
    else:
        tail = log.read_text(encoding="utf-8", errors="replace")[-800:]
        res = {
            "key": key, "repo": spec["repo"], "kind": spec["kind"], "status": "error",
            "oom": False, "error": "process died without result: " + tail,
        }
    score(res, spec)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[{key}] {res['status']} cer={res.get('cer')} wall={res.get('wall_s')} total={time.time() - t:.0f}s", flush=True)
    aggregate("not yet run")


def score(res: dict, spec: dict) -> None:
    if spec.get("note"):
        res["note"] = spec["note"]
    hyp = res.pop("hyp_clean", None)
    raw = res.pop("hyp_raw", None)
    if res["status"] == "ok" and hyp is not None:
        ref = get_ref()
        if ref:
            res["cer"] = cer(hyp)
            res["cer_raw_uncleaned"] = cer(raw)
            res["ref_chars"] = len(norm(ref))
        res["hyp_chars"] = len(norm(hyp))
        (BASE / "transcripts" / f"{res['key']}.txt").write_text(hyp + "\n", encoding="utf-8")
        if raw is not None and raw != hyp:
            (BASE / "transcripts" / f"{res['key']}.raw.txt").write_text(raw + "\n", encoding="utf-8")


def aggregate(missing_reason: str) -> None:
    rows = []
    for m in MODELS:
        p = BASE / "results" / f"{m['key']}.json"
        if p.exists():
            row = json.loads(p.read_text(encoding="utf-8"))
            row.pop("hyp_clean", None)
            row.pop("hyp_raw", None)
            rows.append(row)
        else:
            rows.append({
                "key": m["key"], "repo": m["repo"], "kind": m["kind"],
                "status": "skipped", "oom": False, "error": missing_reason,
            })
    rows.append({
        "key": "whisper-wesol-ko", "repo": "whisper-wesol-ko", "kind": "whisper", "status": "skipped",
        "oom": False,
        "error": "no such public HF repo (searched 'wesol', 'whisper-wesol', 'ko-wesol'; exact id 404/not listed)",
    })
    rows.sort(key=lambda r: (r["status"] != "ok", r.get("cer") if r.get("cer") is not None else 9e9))
    ref = get_ref()
    out = {
        "audio": "rate_1.0.wav (300 s, 16 kHz mono)",
        "reference_chars": len(norm(ref)) if ref else 1635,
        "gpu": "RX 570 8GB gfx803 ROCm/HIP",
        "sorted_by": "status==ok first, then cer ascending",
        "models": rows,
    }
    (BASE / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for r in rows:
        print(r["status"], r["key"], r.get("cer"), r.get("wall_s"), r.get("speed_x"), r.get("peak_vram_gib"))


if __name__ == "__main__":
    if sys.argv[1] == "runall":
        todo = []
        for k in sys.argv[2:]:
            p = BASE / "results" / f"{k}.json"
            if p.exists() and json.loads(p.read_text(encoding="utf-8")).get("status") == "ok":
                continue
            todo.append(k)
        print("TODO:", todo, flush=True)
        for k in todo:
            try:
                run(k)
            except Exception as e:  # noqa: BLE001
                print(f"[{k}] orchestrator error {e!r}", flush=True)
        aggregate("not yet run")
    elif sys.argv[1] == "run":
        for k in sys.argv[2:]:
            try:
                run(k)
            except Exception as e:  # noqa: BLE001
                print(f"[{k}] orchestrator error {e!r}", flush=True)
    else:
        aggregate(sys.argv[2] if len(sys.argv) > 2 else "weights not downloaded")
