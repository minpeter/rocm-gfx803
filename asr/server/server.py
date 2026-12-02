#!/usr/bin/env python3
"""OpenAI-compatible Korean speech-to-text API.

Runs TeamUNIVA/qwen3_asr_1.7b_ko on the gfx803 RX 570 in fp16 via FastQwen3ASREngine.
Polaris has no bf16 units, so weights are cast to float16 at load.
Only one GPU transcription runs at a time.
"""

from __future__ import annotations

import gc
import os
import secrets
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, PlainTextResponse

SCRIPT_DIR = Path(__file__).resolve().parent
APP_DIR = Path(os.environ.get("ASR_APP_DIR") or SCRIPT_DIR)
for _p in (str(SCRIPT_DIR), str(APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import asr_pipeline as ap  # noqa: E402
from fast_qwen3_asr import MIN_ASR_INPUT_SECONDS, FastQwen3ASREngine  # noqa: E402
from qwen_asr.inference.utils import validate_language  # noqa: E402

SR = ap.SAMPLE_RATE
MIN_INPUT_SAMPLES = int(MIN_ASR_INPUT_SECONDS * SR)
# Bounded safe batching; chunks are cut at the quietest point near the target.
CHUNK_TARGET_SEC = float(os.environ.get("ASR_CHUNK_TARGET_SEC", "16.0"))
CHUNK_TOL_SEC = float(os.environ.get("ASR_CHUNK_TOL_SEC", "3.0"))
MIN_SUB_SEC = float(os.environ.get("ASR_MIN_SUB_SEC", "8.0"))
CHUNK_TIMEOUT_S = float(os.environ.get("ASR_CHUNK_TIMEOUT_S", "180"))
BATCH_SIZE = max(1, int(os.environ.get("ASR_BATCH_SIZE", "8")))

TOKEN_PATH = Path(os.environ.get("ASR_TOKEN_FILE", APP_DIR / "token"))
MODEL_PATH = os.environ.get(
    "ASR_MODEL",
    str(APP_DIR / "models" / "qwen3_asr_1.7b_ko"),
)
MODEL_NAME = os.environ.get("ASR_MODEL_NAME", "TeamUNIVA/qwen3_asr_1.7b_ko")
HOST = os.environ.get("ASR_HOST", "127.0.0.1")
PORT = int(os.environ.get("ASR_PORT", "8787"))
MAX_UPLOAD_MB = float(os.environ.get("ASR_MAX_UPLOAD_MB", "100"))
MAX_UPLOAD_BYTES = max(1, int(MAX_UPLOAD_MB * 1024 * 1024))
DEVICE_LABEL = "hip"

KV_BUDGET_GIB = float(os.environ.get("ASR_KV_BUDGET_GIB", "1.2"))
TRIM_SILENCE = os.environ.get("ASR_TRIM_SILENCE", "1").lower() not in ("0", "false", "no")

# OpenAI-style short codes and the canonical names qwen-asr expects.
LANGUAGE_ALIASES = {
    "ko": "Korean",
    "kr": "Korean",
    "korean": "Korean",
    "en": "English",
    "english": "English",
    "zh": "Chinese",
    "cn": "Chinese",
    "chinese": "Chinese",
    "ja": "Japanese",
    "japanese": "Japanese",
    "yue": "Cantonese",
    "cantonese": "Cantonese",
}

app = FastAPI(title="Korean ASR", docs_url=None, redoc_url=None)
infer_lock = threading.Lock()
state: dict = {"model": None, "engine": None, "poisoned": False}


def load_token() -> str:
    try:
        token = TOKEN_PATH.read_text(encoding="utf-8").strip()
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"token file not found: {TOKEN_PATH} "
            "(create it, set ASR_TOKEN_FILE, or launch via asr/server/run.sh)"
        ) from exc
    except OSError as exc:
        raise RuntimeError(f"cannot read token file {TOKEN_PATH}: {exc}") from exc
    if not token:
        raise RuntimeError(f"empty token file: {TOKEN_PATH}")
    return token


def require_bearer(authorization: str | None) -> None:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    presented = authorization.split(" ", 1)[1].strip()
    try:
        expected = load_token()
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        raise HTTPException(status_code=503, detail="server token not configured") from exc
    if not secrets.compare_digest(presented, expected):
        raise HTTPException(status_code=401, detail="invalid bearer token")


def canonical_language(language: str | None) -> str:
    raw = (language or "ko").strip()
    if not raw:
        raw = "ko"
    mapped = LANGUAGE_ALIASES.get(raw.lower())
    if mapped:
        return mapped
    titled = raw[:1].upper() + raw[1:].lower()
    return titled


def is_hip_context_fatal(exc: BaseException) -> bool:
    """Detect unrecoverable HIP/GPU-reset context errors (e.g. hipErrorLaunchFailure)."""
    if isinstance(exc, torch.OutOfMemoryError):
        return False
    msg = str(exc).lower()
    if isinstance(exc, getattr(torch, "AcceleratorError", RuntimeError)):
        return True
    return any(
        needle in msg
        for needle in (
            "hiperrorlaunchfailure",
            "unspecified launch failure",
            "illegal memory access",
            "device-side assert",
            "hip error",
            "cuda error:",
        )
    )


def schedule_process_restart(reason: str) -> None:
    """Exit non-zero after flushing HTTP response so systemd restarts a fresh HIP context."""
    state["poisoned"] = True
    print(f"FATAL HIP context error ({reason}); exiting for systemd restart", flush=True)
    timer = threading.Timer(0.25, lambda: os._exit(1))
    timer.daemon = True
    timer.start()


def load_model() -> tuple[object, FastQwen3ASREngine]:
    from qwen_asr import Qwen3ASRModel

    torch.set_grad_enabled(False)
    t0 = time.perf_counter()
    print(f"loading {MODEL_NAME} from {MODEL_PATH} as float16 on cuda:0", flush=True)
    load_kwargs = dict(
        device_map="cuda:0",
        max_inference_batch_size=1,
        max_new_tokens=384,
    )
    try:
        model = Qwen3ASRModel.from_pretrained(MODEL_PATH, dtype=torch.float16, **load_kwargs)
    except TypeError:
        model = Qwen3ASRModel.from_pretrained(
            MODEL_PATH, torch_dtype=torch.float16, **load_kwargs
        )
    # The checkpoint is stored as bf16. gfx803 has no bf16 ALU, so cast one
    # tensor at a time. A whole-model .to(float16) would briefly need ~9 GiB.
    cast = 0
    with torch.no_grad():
        for param in model.model.parameters():
            if param.is_floating_point() and param.dtype != torch.float16:
                param.data = param.data.to(dtype=torch.float16)
                cast += 1
        for buf in model.model.buffers():
            if buf.is_floating_point() and buf.dtype != torch.float16:
                buf.data = buf.data.to(dtype=torch.float16)
                cast += 1
    print(f"cast {cast} tensors to float16", flush=True)
    bad = [
        name
        for name, param in model.model.named_parameters()
        if param.is_floating_point() and param.dtype != torch.float16
    ]
    if bad:
        raise RuntimeError(f"model parameters are not float16: {', '.join(bad[:6])}")

    engine = FastQwen3ASREngine(
        model,
        chunk_sec=CHUNK_TARGET_SEC,
        max_batch_size=BATCH_SIZE,
        kv_budget_gib=KV_BUDGET_GIB,
        trim_silence=TRIM_SILENCE,
    )
    t_opt = time.perf_counter() - t0
    t_w0 = time.perf_counter()
    engine.warmup()
    t_warm = time.perf_counter() - t_w0
    alloc_gib = torch.cuda.memory_allocated() / (1024 ** 3)
    print(
        f"model ready (load+opt={t_opt:.2f}s warmup={t_warm:.2f}s alloc={alloc_gib:.2f}GiB "
        f"chunk={CHUNK_TARGET_SEC}s tol={CHUNK_TOL_SEC}s batch_size={BATCH_SIZE})",
        flush=True,
    )
    return model, engine


class UnrecoverableGPUError(RuntimeError):
    """GPU state is unusable (hang, repeated OOM at minimum size, HIP fault)."""


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()


def _vram_gib() -> tuple[float, float]:
    try:
        return (
            torch.cuda.memory_allocated() / 1024**3,
            torch.cuda.max_memory_allocated() / 1024**3,
        )
    except Exception:
        return 0.0, 0.0


def _cleanup_gpu(run_gc: bool = True) -> None:
    """Optional gc + empty_cache; an empty_cache failure means the HIP context is dead."""
    if run_gc:
        gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception as exc:
            raise UnrecoverableGPUError(f"empty_cache failed: {exc!r}") from exc


def _watchdog_fire(what: str) -> None:
    print(
        f"FATAL watchdog: {what} exceeded {CHUNK_TIMEOUT_S:.0f}s; GPU presumed hung, "
        "exiting 1 for systemd restart",
        flush=True,
    )
    os._exit(1)


def _run_batch(wavs: list[np.ndarray], lang: str, stats: dict) -> list[str]:
    """Batched inference under inference_mode with a per-batch hang watchdog."""
    timer = threading.Timer(
        CHUNK_TIMEOUT_S,
        _watchdog_fire,
        args=(f"batch inference (B={len(wavs)})",),
    )
    timer.daemon = True
    timer.start()
    try:
        with torch.inference_mode():
            return state["engine"]._run_batch(wavs, language=lang, stats=stats)
    finally:
        timer.cancel()


def _transcribe_piece(wav, lang: str, stats: dict, info: dict, depth: int = 0) -> list[str]:
    """Transcribe one piece; on OOM bisect at a quiet point and retry the halves."""
    try:
        return [_run_batch([wav], lang, stats)[0]]
    except Exception as exc:
        if not _is_oom(exc):
            raise
        info["oom_retries"] += 1
        print(
            f"OOM on {wav.shape[0] / SR:.1f}s piece (depth={depth}); freeing cache and retrying",
            flush=True,
        )
        _cleanup_gpu(run_gc=True)
        cut = ap.bisect_point(wav, MIN_SUB_SEC)
        if cut is None:
            # Already at the minimum size: one more attempt after a clean cache.
            try:
                return [_run_batch([wav], lang, stats)[0]]
            except Exception as exc2:
                if _is_oom(exc2):
                    raise UnrecoverableGPUError(
                        f"OOM persists at minimum piece size: {exc2!r}"
                    ) from exc2
                raise
        left, right = wav[:cut].copy(), wav[cut:].copy()
        del wav
        out = _transcribe_piece(left, lang, stats, info, depth + 1)
        _cleanup_gpu(run_gc=True)
        out += _transcribe_piece(right, lang, stats, info, depth + 1)
        return out


def _transcribe_batch(
    wavs: list[np.ndarray], lang: str, stats: dict, info: dict
) -> list[list[str]]:
    """Transcribe a batch of chunks with hierarchical OOM recovery.

    On OOM with len(wavs) > 1: halve the batch, lower the effective session batch cap,
    and recursively process both halves. For len(wavs) == 1: fall back to quiet-point
    bisection in _transcribe_piece.
    """
    if not wavs:
        return []
    if len(wavs) == 1:
        return [_transcribe_piece(wavs[0], lang, stats, info)]
    try:
        raws = _run_batch(wavs, lang, stats)
        return [[r] for r in raws]
    except Exception as exc:
        if not _is_oom(exc):
            raise
        info["oom_retries"] += 1
        mid = len(wavs) // 2
        new_cap = max(1, mid)
        if new_cap < info["eff_batch_size"]:
            info["eff_batch_size"] = new_cap
        print(
            f"OOM on batch of {len(wavs)} chunks; halving to {mid}+{len(wavs) - mid} "
            f"(session batch_cap={info['eff_batch_size']})",
            flush=True,
        )
        _cleanup_gpu(run_gc=True)
        left = _transcribe_batch(wavs[:mid], lang, stats, info)
        _cleanup_gpu(run_gc=False)
        right = _transcribe_batch(wavs[mid:], lang, stats, info)
        return left + right


def _transcribe_sync(path: str, lang: str) -> tuple[str, dict]:
    from fast_qwen3_asr import parse_asr_output

    stats: dict = {}
    info = {"oom_retries": 0, "eff_batch_size": BATCH_SIZE}
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    tmpdir = tempfile.mkdtemp(prefix="asr-")
    try:
        wav_path = ap.decode_to_wav(path, tmpdir)
        rms, total = ap.wav_energy(wav_path)
        audio_s = total / SR
        plan = ap.plan_chunks(rms, total, CHUNK_TARGET_SEC, CHUNK_TOL_SEC)
        t_prep = time.perf_counter() - t0
        print(
            f"request start: audio={audio_s:.1f}s chunks={len(plan)} "
            f"batch_size={BATCH_SIZE} prep={t_prep:.1f}s",
            flush=True,
        )
        # Sort by duration descending so similar lengths batch together (minimizing padding
        # and decode waste) and the highest-VRAM batch runs up front.
        planned = sorted(
            ((idx, s, e) for idx, (s, e) in enumerate(plan)),
            key=lambda item: item[2] - item[1],
            reverse=True,
        )
        results: list[str] = [""] * len(plan)
        skipped = 0
        done_chunks = 0
        next_progress = 25
        batch_idx = 0
        cursor = 0
        n_plan = len(planned)

        while cursor < n_plan:
            cap = info["eff_batch_size"]
            batch_indices: list[int] = []
            batch_wavs: list[np.ndarray] = []
            while cursor < n_plan and len(batch_wavs) < cap:
                orig_idx, s, e = planned[cursor]
                cursor += 1
                wav = ap.read_chunk(wav_path, s, e)
                if ap.is_silent(wav):
                    skipped += 1
                    done_chunks += 1
                    continue
                if wav.shape[0] < MIN_INPUT_SAMPLES:
                    wav = np.pad(wav, (0, MIN_INPUT_SAMPLES - wav.shape[0]))
                batch_indices.append(orig_idx)
                batch_wavs.append(wav)

            if not batch_wavs:
                break

            batch_raws = _transcribe_batch(batch_wavs, lang, stats, info)
            for orig_idx, piece_raws in zip(batch_indices, batch_raws):
                piece_texts: list[str] = []
                for raw in piece_raws:
                    _, txt = parse_asr_output(raw, user_language=lang)
                    txt = ap.clean_chunk_text(txt)
                    if txt:
                        piece_texts.append(txt)
                results[orig_idx] = " ".join(piece_texts)

            done_chunks += len(batch_wavs)
            del batch_wavs, batch_raws
            batch_idx += 1
            _cleanup_gpu(run_gc=(batch_idx % 4 == 0))

            if done_chunks >= next_progress:
                cur, peak = _vram_gib()
                print(
                    f"progress {done_chunks}/{n_plan} elapsed={time.perf_counter() - t0:.0f}s "
                    f"bs={info['eff_batch_size']} vram={cur:.2f}/{peak:.2f}GiB",
                    flush=True,
                )
                while next_progress <= done_chunks:
                    next_progress += 25

        text = ap.stitch(results)
        stats.update(
            orig_audio_s=audio_s,
            chunks=len(plan),
            batch_size=info["eff_batch_size"],
            skipped_silent=skipped,
            oom_retries=info["oom_retries"],
            wall_s=time.perf_counter() - t0,
        )
        return text, stats
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
        try:
            _cleanup_gpu(run_gc=True)
        except UnrecoverableGPUError as exc:
            schedule_process_restart(str(exc))


@app.get("/health")
def health():
    if state["poisoned"]:
        return JSONResponse(
            {"status": "restarting", "model": MODEL_NAME, "device": DEVICE_LABEL},
            status_code=503,
        )
    if state["engine"] is None:
        return JSONResponse(
            {"status": "loading", "model": MODEL_NAME, "device": DEVICE_LABEL},
            status_code=503,
        )
    return {"status": "ok", "model": MODEL_NAME, "device": DEVICE_LABEL}


@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(...),
    language: str = Form("ko"),
    response_format: str = Form("json"),
    authorization: str | None = Header(default=None),
):
    require_bearer(authorization)
    if response_format not in ("json", "text"):
        raise HTTPException(status_code=400, detail="response_format must be json or text")
    if state["poisoned"] or state["engine"] is None:
        raise HTTPException(
            status_code=503,
            detail="model not ready",
            headers={"Retry-After": "10"},
        )

    lang = canonical_language(language)
    try:
        validate_language(lang)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    suffix = Path(file.filename or "audio.wav").suffix.lower()
    if suffix not in (".mp3", ".wav", ".flac", ".ogg", ".m4a", ".webm"):
        suffix = ".mp3"

    if not infer_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=429,
            detail="another transcription is running",
            headers={"Retry-After": "5"},
        )
    path = None
    hip_fatal = False
    try:
        total_bytes = 0
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            path = tmp.name
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"upload exceeds limit ({MAX_UPLOAD_MB:g} MiB)",
                    )
                tmp.write(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="empty file")

        try:
            text, stats = await run_in_threadpool(_transcribe_sync, path, lang)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            if isinstance(exc, UnrecoverableGPUError) or is_hip_context_fatal(exc):
                hip_fatal = True
                schedule_process_restart(repr(exc))
                raise HTTPException(
                    status_code=503,
                    detail="GPU context lost; server restarting",
                    headers={"Retry-After": "20"},
                ) from exc
            raise

        audio_s = stats.get("orig_audio_s", 0.0)
        wall_s = stats.get("wall_s", 0.0)
        speed_x = (audio_s / wall_s) if wall_s > 0 else 0.0
        cur_gib, peak_gib = _vram_gib()
        print(
            f"transcribe ok: file={file.filename!r} audio={audio_s:.2f}s wall={wall_s:.2f}s "
            f"speed={speed_x:.2f}x chunks={stats.get('chunks', 0)} "
            f"batch_size={stats.get('batch_size', BATCH_SIZE)} batches={stats.get('batches', 0)} "
            f"steps={stats.get('decode_steps', 0)} "
            f"silent_skipped={stats.get('skipped_silent', 0)} oom_retries={stats.get('oom_retries', 0)} "
            f"vram_cur={cur_gib:.2f}GiB vram_peak={peak_gib:.2f}GiB chars={len(text)}",
            flush=True,
        )
    finally:
        infer_lock.release()
        if path and os.path.exists(path):
            try:
                os.unlink(path)
            except OSError:
                pass
        if not hip_fatal:
            try:
                _cleanup_gpu()
            except UnrecoverableGPUError as exc:
                schedule_process_restart(str(exc))

    if response_format == "text":
        return PlainTextResponse(text)
    return {"text": text}


def main() -> None:
    try:
        load_token()
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc
    pid_path = APP_DIR / "server.pid"
    pid_path.write_text(str(os.getpid()), encoding="utf-8")
    model, engine = load_model()
    state["model"] = model
    state["engine"] = engine
    uvicorn.run(app, host=HOST, port=PORT, log_level="info", access_log=True)


if __name__ == "__main__":
    main()
