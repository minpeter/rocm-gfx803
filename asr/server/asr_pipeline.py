"""Pure (numpy/soundfile/ffmpeg only) audio pre/post-processing for the ASR server.

Memory is bounded regardless of upload length: audio is decoded by ffmpeg to a
16 kHz mono s16 WAV on disk, an RMS energy envelope is computed by streaming the
file, and chunks are read one at a time by seeking.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
FRAME = 320  # 20 ms
FPS = SAMPLE_RATE // FRAME  # 50 frames / second


def decode_to_wav(src: str, out_dir: str, timeout_s: float = 3600.0) -> str:
    """ffmpeg-decode any audio/video container to 16 kHz mono s16 WAV."""
    dst = str(Path(out_dir) / "decoded.wav")
    cmd = [
        "ffmpeg", "-v", "error", "-nostdin", "-y",
        "-i", src, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-c:a", "pcm_s16le", "-f", "wav", dst,
    ]
    try:
        proc = subprocess.run(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout_s
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("ffmpeg decode timed out") from exc
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"ffmpeg failed to decode audio: {err[:300]}")
    return dst


def frame_rms(wav: np.ndarray) -> np.ndarray:
    n = wav.shape[0] // FRAME
    if n == 0:
        return np.zeros((0,), dtype=np.float32)
    fr = wav[: n * FRAME].reshape(n, FRAME)
    return np.sqrt(np.mean(fr * fr, axis=1, dtype=np.float64)).astype(np.float32)


def wav_energy(path: str, block_sec: int = 60) -> Tuple[np.ndarray, int]:
    """Stream the WAV and return (per-20ms RMS envelope, total samples)."""
    parts: List[np.ndarray] = []
    total = 0
    with sf.SoundFile(path) as f:
        block = block_sec * SAMPLE_RATE // FRAME * FRAME
        while True:
            data = f.read(block, dtype="float32", always_2d=False)
            if data.shape[0] == 0:
                break
            if data.ndim == 2:
                data = data.mean(axis=1, dtype=np.float32)
            total += data.shape[0]
            parts.append(frame_rms(data))
            # a short read that is not frame aligned only happens at EOF
            if data.shape[0] < block:
                break
    rms = np.concatenate(parts) if parts else np.zeros((0,), dtype=np.float32)
    return rms, total


def _smooth(rms: np.ndarray, k: int = 3) -> np.ndarray:
    if rms.shape[0] < k:
        return rms
    return np.convolve(rms, np.ones(k, dtype=np.float32) / k, mode="same")


def plan_chunks(
    rms: np.ndarray,
    total_samples: int,
    target_sec: float = 20.0,
    tol_sec: float = 3.0,
) -> List[Tuple[int, int]]:
    """Return [(start_sample, end_sample)] chunks, each <= target+tol seconds,
    cut at the quietest ~60 ms window within +-tol of each target boundary."""
    if total_samples <= 0:
        return []
    target = max(1, int(target_sec * FPS))
    tol = max(0, min(int(tol_sec * FPS), target // 2))
    sm = _smooth(rms)
    n_frames = rms.shape[0]
    bounds: List[Tuple[int, int]] = []
    pos = 0  # frame index
    while (total_samples - pos * FRAME) > (target + tol) * FRAME:
        lo = pos + max(1, target - tol)
        hi = min(n_frames, pos + target + tol + 1)
        if hi <= lo:
            cut = pos + target
        else:
            cut = lo + int(np.argmin(sm[lo:hi]))
        bounds.append((pos * FRAME, cut * FRAME))
        pos = cut
    bounds.append((pos * FRAME, total_samples))
    return bounds


def read_chunk(path: str, start: int, end: int) -> np.ndarray:
    with sf.SoundFile(path) as f:
        f.seek(start)
        data = f.read(end - start, dtype="float32", always_2d=False)
    if data.ndim == 2:
        data = data.mean(axis=1, dtype=np.float32)
    return np.ascontiguousarray(data, dtype=np.float32)


def is_silent(wav: np.ndarray, thresh: float = 1e-4) -> bool:
    if wav.shape[0] == 0:
        return True
    return float(np.sqrt(np.mean(wav.astype(np.float64) ** 2))) < thresh


def bisect_point(wav: np.ndarray, min_sub_sec: float = 8.0, tol_sec: float = 3.0) -> Optional[int]:
    """Sample index of the quietest point near the middle, or None if either
    half would be shorter than min_sub_sec."""
    n = wav.shape[0]
    min_len = int(min_sub_sec * SAMPLE_RATE)
    if n < 2 * min_len:
        return None
    rms = _smooth(frame_rms(wav))
    mid = n // 2 // FRAME
    tol = int(tol_sec * FPS)
    lo = max(min_len // FRAME, mid - tol)
    hi = min((n - min_len) // FRAME, mid + tol)
    if hi <= lo:
        return n // 2
    return (lo + int(np.argmin(rms[lo:hi + 1]))) * FRAME


_WS = re.compile(r"\s+")
# 1) Single non-space char repeated >= 20 consecutive times (e.g. "aaa...").
#    Leaves 16-bit binary strings ("0000000000000000") untouched.
_CHAR_LOOP_RE = re.compile(r"(\S)\1{19,}")
# 2) Any 2-25 char phrase repeated >= 15 consecutive times (with optional single space).
#    Leaves short valid lecture repeats like 10x "0" or 10x "ok" untouched.
_PHRASE_LOOP_RE = re.compile(r"(\S.{0,23}?\S)( ?)(?:\1\2){13,}\1")
# 3) Longer phrase (>= 4 chars, >= 4 non-space chars) repeated >= 8 consecutive times
#    and dominating > 60% of a substantial chunk (>= 60 chars).
_DOMINANT_LOOP_RE = re.compile(r"(\S.{2,38}?\S)( ?)(?:\1\2){6,}\1")


def clean_chunk_text(text: str) -> str:
    """Normalise whitespace and conservatively collapse extreme hallucination loops."""
    t = _WS.sub(" ", (text or "").replace("\u200b", "")).strip()
    if not t:
        return ""
    t = _CHAR_LOOP_RE.sub(lambda m: m.group(1) * 3, t)
    t = _PHRASE_LOOP_RE.sub(
        lambda m: f"{m.group(1)}{m.group(2)}{m.group(1)}{m.group(2)}{m.group(1)}",
        t,
    )
    if len(t) >= 60:
        orig_len = len(t)

        def _collapse_dominant(m: re.Match) -> str:
            unit = m.group(1)
            sep = m.group(2)
            non_ws = sum(1 for ch in unit if not ch.isspace())
            if non_ws >= 4 and (m.end() - m.start()) / orig_len > 0.60:
                return f"{unit}{sep}{unit}{sep}{unit}"
            return m.group(0)

        t = _DOMINANT_LOOP_RE.sub(_collapse_dominant, t)
    return _WS.sub(" ", t).strip()


def stitch(texts: List[str]) -> str:
    """Join chunk transcripts: drop empty/noise chunks, clean loops, normalise whitespace."""
    out: List[str] = []
    for t in texts:
        t = clean_chunk_text(t)
        if t and re.search(r"\w", t):
            out.append(t)
    return " ".join(out).strip()
