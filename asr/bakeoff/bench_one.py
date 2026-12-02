#!/usr/bin/env python3
"""Run ONE model on a 16 kHz mono WAV in this (fresh) process and write a result JSON.

Usage:
  bench_one.py <key> <out.json>

Runs inside the ROCm chroot using the ASR Python venv. Extra packages for specific
models come from PYTHONPATH-style dirs appended AFTER the venv (never modify the venv):
  BAKEOFF_EXTRA_PATH      Colon-separated dirs appended to sys.path (e.g. funasr for SenseVoice)
  BAKEOFF_PRIORITY_PATH   Dir prepended to sys.path (e.g. transformers 5.x for nemotron)

Path/config environment overrides:
  BAKEOFF_DIR             Directory holding models.json & default audio (default: script dir)
  ASR_APP_DIR             Directory holding asr_pipeline.py & fast_qwen3_asr.py (default: ../server)
  BAKEOFF_WAV             Path to 16 kHz mono WAV benchmark input (default: $BAKEOFF_DIR/rate_1.0.wav)
  BAKEOFF_MODELS_JSON     Path to models.json (default: $BAKEOFF_DIR/models.json)
  BAKEOFF_LOCAL_MODEL     Optional local model directory override (bypasses HF snapshot lookup)
  BAKEOFF_AUDIO_S         Override audio duration in seconds (default: probed from WAV or 300.0)
  BAKEOFF_VRAM_USED       DRM sysfs VRAM counter (default: /sys/class/drm/card0/device/mem_info_vram_used)
"""
from __future__ import annotations

import faulthandler
import gc
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BASE = Path(os.environ.get("BAKEOFF_DIR", str(SCRIPT_DIR)))
SERVER_DIR = Path(os.environ.get("ASR_APP_DIR", str(SCRIPT_DIR.parent / "server")))
WAV = os.environ.get("BAKEOFF_WAV", str(BASE / "rate_1.0.wav"))
MODELS_JSON = os.environ.get("BAKEOFF_MODELS_JSON", str(BASE / "models.json"))
CHUNK_TARGET = float(os.environ.get("BAKEOFF_CHUNK_TARGET", "20.0"))
CHUNK_TOL = float(os.environ.get("BAKEOFF_CHUNK_TOL", "3.0"))
VRAM_USED = os.environ.get("BAKEOFF_VRAM_USED", "/sys/class/drm/card0/device/mem_info_vram_used")

faulthandler.dump_traceback_later(int(os.environ.get("BAKEOFF_FH_S", "240")), repeat=True)
key, out_path = sys.argv[1], sys.argv[2]
with open(MODELS_JSON, encoding="utf-8") as _mf:
    spec = {m["key"]: m for m in json.load(_mf)}[key]

# Extra deps live outside the venv; append so the venv always wins.
for extra in os.environ.get("BAKEOFF_EXTRA_PATH", "").split(":"):
    if extra:
        sys.path.append(extra)
if os.environ.get("BAKEOFF_PRIORITY_PATH"):  # e.g. newer transformers for nemotron only
    sys.path.insert(0, os.environ["BAKEOFF_PRIORITY_PATH"])
for _p in (str(SCRIPT_DIR), str(SERVER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

import asr_pipeline as ap  # noqa: E402

torch.set_grad_enabled(False)

if os.environ.get("BAKEOFF_AUDIO_S"):
    AUDIO_S = float(os.environ["BAKEOFF_AUDIO_S"])
else:
    try:
        AUDIO_S = float(sf.info(WAV).duration)
    except Exception:
        AUDIO_S = 300.0


def vram_now() -> int:
    try:
        with open(VRAM_USED, encoding="utf-8") as f:
            return int(f.read())
    except Exception:
        return 0


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak = 0
        self.stop = False

    def run(self):
        while not self.stop:
            self.peak = max(self.peak, vram_now())
            time.sleep(0.05)


def is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


res = {
    "key": key, "repo": spec["repo"], "kind": spec["kind"], "status": "error", "oom": False,
    "oom_events": 0, "error": None, "load_s": None, "warmup_s": None, "wall_s": None,
}
sampler = Sampler()
sampler.start()
res["vram_baseline_gib"] = round(vram_now() / 2**30, 3)
hyp_raw = None
hyp_clean = None
TIMEOUT_S = float(os.environ.get("BAKEOFF_TIMEOUT_S", "2700"))


def _watchdog():
    res["status"] = "error"
    res["error"] = f"timeout: exceeded {TIMEOUT_S:.0f}s (GPU presumed hung or far too slow)"
    sampler.stop = True
    res["peak_vram_gib"] = round(max(sampler.peak, vram_now()) / 2**30, 3)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    os._exit(3)


_wd = threading.Timer(TIMEOUT_S, _watchdog)
_wd.daemon = True
_wd.start()


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def chunks():
    rms, total = ap.wav_energy(WAV)
    plan = ap.plan_chunks(rms, total, CHUNK_TARGET, CHUNK_TOL)
    mc = int(os.environ.get("BAKEOFF_MAX_CHUNKS", "0"))  # test hook only
    return plan[:mc] if mc else plan


try:
    from huggingface_hub import snapshot_download

    local_override = os.environ.get("BAKEOFF_LOCAL_MODEL") or spec.get("local")
    if local_override and os.path.isdir(local_override):
        path = local_override
    else:
        path = snapshot_download(
            spec["repo"], local_files_only=True,
            ignore_patterns=[
                "*.png", "*.gguf", "*.nemo", "*.md", "*.jpg", "example/*", "image/*",
                "*.msgpack", "*.h5", "*.onnx", "flax_model*", "tf_model*", "*.ot",
            ],
        )
    kind = spec["kind"]

    # ------------------------------------------------------------------ qwen
    if kind == "qwen":
        from qwen_asr import Qwen3ASRModel
        from fast_qwen3_asr import MIN_ASR_INPUT_SECONDS, FastQwen3ASREngine, parse_asr_output

        t0 = time.perf_counter()
        model = Qwen3ASRModel.from_pretrained(
            path, dtype=torch.float16, device_map="cuda:0", max_inference_batch_size=1, max_new_tokens=384
        )
        for p in model.model.parameters():
            if p.is_floating_point() and p.dtype != torch.float16:
                p.data = p.data.to(torch.float16)
        for b in model.model.buffers():
            if b.is_floating_point() and b.dtype != torch.float16:
                b.data = b.data.to(torch.float16)
        engine = FastQwen3ASREngine(
            model, chunk_sec=CHUNK_TARGET, max_batch_size=1, kv_budget_gib=1.2, trim_silence=True
        )
        if engine.pad_token_id is None:  # e.g. Qwen3-ASR-0.6B config; 151643 = <|endoftext|>
            engine.pad_token_id = 151643
        res["load_s"] = round(time.perf_counter() - t0, 2)
        t0 = time.perf_counter()
        engine.warmup()
        sync()
        res["warmup_s"] = round(time.perf_counter() - t0, 2)
        res["engine"] = "FastQwen3ASREngine(bs=1,fp16)"
        min_n = int(MIN_ASR_INPUT_SECONDS * 16000)
        plan = chunks()
        res["chunks"] = len(plan)
        lang = "Korean"

        def run_piece(wav, depth=0):
            try:
                with torch.inference_mode():
                    return [engine._run_batch([wav], language=lang, stats={})[0]]
            except Exception as e:  # noqa: BLE001
                if not is_oom(e):
                    raise
                res["oom_events"] += 1
                gc.collect()
                torch.cuda.empty_cache()
                cut = ap.bisect_point(wav, 8.0)
                if cut is None or depth > 3:
                    raise
                return run_piece(wav[:cut].copy(), depth + 1) + run_piece(wav[cut:].copy(), depth + 1)

        torch.cuda.reset_peak_memory_stats()
        sync()
        t_inf = time.perf_counter()
        raws = []
        for i, (s, e) in enumerate(plan):
            wav = ap.read_chunk(WAV, s, e)
            if ap.is_silent(wav):
                raws.append("")
                continue
            if wav.shape[0] < min_n:
                wav = np.pad(wav, (0, min_n - wav.shape[0]))
            pieces = run_piece(wav)
            txts = []
            for r in pieces:
                _, txt = parse_asr_output(r, user_language=lang)
                txts.append(txt)
            raws.append(" ".join(t for t in txts if t))
            if i % 4 == 0:
                print(f"chunk {i + 1}/{len(plan)} t={time.perf_counter() - t_inf:.0f}s", flush=True)
        sync()
        res["wall_s"] = time.perf_counter() - t_inf
        hyp_raw = " ".join(t.strip() for t in raws if t and t.strip())
        hyp_clean = ap.stitch(raws)

    # --------------------------------------------------------------- whisper
    elif kind == "whisper":
        # Direct model.generate() per silence-aware chunk (NO HF pipeline chunking: it hung/crawled on gfx803).
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        attn = os.environ.get("BAKEOFF_ATTN", "eager")
        t0 = time.perf_counter()
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            path, dtype=torch.float16, low_cpu_mem_usage=True, attn_implementation=attn
        )
        model = model.to("cuda:0").eval()
        if getattr(model.generation_config, "forced_decoder_ids", None):
            model.generation_config.forced_decoder_ids = None  # language/task passed explicitly below
        processor = AutoProcessor.from_pretrained(path)
        sync()
        res["load_s"] = round(time.perf_counter() - t0, 2)
        plan = chunks()
        res["chunks"] = len(plan)
        res["engine"] = (
            f"transformers {__import__('transformers').__version__} "
            f"model.generate(fp16,attn={attn},greedy,max_new_tokens=224,{CHUNK_TARGET:.0f}s chunks)"
        )

        def gen_chunk(wav):
            feats = processor.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features
            feats = feats.to("cuda:0", dtype=torch.float16)
            ids = model.generate(
                input_features=feats, language="korean", task="transcribe",
                max_new_tokens=224, num_beams=1, do_sample=False,
            )
            return processor.batch_decode(ids, skip_special_tokens=True)[0]

        t0 = time.perf_counter()
        gen_chunk(ap.read_chunk(WAV, 0, 16000 * 10))
        sync()
        res["warmup_s"] = round(time.perf_counter() - t0, 2)
        torch.cuda.reset_peak_memory_stats()
        sync()
        t_inf = time.perf_counter()
        raws = []
        for i, (s, e) in enumerate(plan):
            wav = ap.read_chunk(WAV, s, e)
            tc = time.perf_counter()
            raws.append("" if ap.is_silent(wav) else gen_chunk(wav))
            print(f"chunk {i + 1}/{len(plan)} {(e - s) / 16000:.1f}s audio -> {time.perf_counter() - tc:.2f}s", flush=True)
        sync()
        res["wall_s"] = time.perf_counter() - t_inf
        hyp_raw = " ".join(t.strip() for t in raws if t and t.strip())
        hyp_clean = ap.stitch(raws)

    # ------------------------------------------------------------ sensevoice
    elif kind == "sensevoice":
        import setuptools  # noqa: F401  (activates the distutils shim; py3.12 has no stdlib distutils)
        from funasr import AutoModel
        from funasr.utils.postprocess_utils import rich_transcription_postprocess

        t0 = time.perf_counter()
        m = AutoModel(model=path, device="cuda:0", disable_update=True, disable_pbar=True)
        sync()
        res["load_s"] = round(time.perf_counter() - t0, 2)
        plan = chunks()
        res["chunks"] = len(plan)
        res["engine"] = f"funasr AutoModel(SenseVoiceSmall, language=ko, {CHUNK_TARGET:.0f}s chunks)"

        def gen_chunk(wav):
            r = m.generate(input=wav, cache={}, language="ko", use_itn=True, batch_size_s=60)
            return rich_transcription_postprocess(r[0]["text"]) if r else ""

        t0 = time.perf_counter()
        gen_chunk(ap.read_chunk(WAV, 0, 16000 * 10))
        sync()
        res["warmup_s"] = round(time.perf_counter() - t0, 2)
        torch.cuda.reset_peak_memory_stats()
        sync()
        t_inf = time.perf_counter()
        raws = []
        for i, (s, e) in enumerate(plan):
            wav = ap.read_chunk(WAV, s, e)
            raws.append("" if ap.is_silent(wav) else gen_chunk(wav))
        sync()
        res["wall_s"] = time.perf_counter() - t_inf
        hyp_raw = " ".join(t.strip() for t in raws if t and t.strip())
        hyp_clean = ap.stitch(raws)

    # -------------------------------------------------------------- nemotron
    elif kind == "nemotron":
        import transformers

        res["transformers_version"] = transformers.__version__
        from transformers import AutoModelForRNNT, AutoProcessor

        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(path)
        model = AutoModelForRNNT.from_pretrained(path, torch_dtype=torch.float16, use_kernels=False).to("cuda:0").eval()
        sync()
        res["load_s"] = round(time.perf_counter() - t0, 2)
        plan = chunks()
        res["chunks"] = len(plan)
        res["engine"] = f"transformers {transformers.__version__} AutoModelForRNNT fp16, language=ko-KR, {CHUNK_TARGET:.0f}s chunks"

        def gen_chunk(wav):
            inputs = processor(audio=wav, sampling_rate=16000, language="ko-KR", return_tensors="pt")
            inputs = inputs.to("cuda:0", dtype=torch.float16)
            out = model.generate(**inputs)
            ids = out.sequences if hasattr(out, "sequences") else out  # GenerateOutput (ModelOutput), not a tensor
            return processor.batch_decode(ids, skip_special_tokens=True)[0]

        t0 = time.perf_counter()
        gen_chunk(ap.read_chunk(WAV, 0, 16000 * 10))
        sync()
        res["warmup_s"] = round(time.perf_counter() - t0, 2)
        torch.cuda.reset_peak_memory_stats()
        sync()
        t_inf = time.perf_counter()
        raws = []
        for i, (s, e) in enumerate(plan):
            wav = ap.read_chunk(WAV, s, e)
            raws.append("" if ap.is_silent(wav) else gen_chunk(wav))
        sync()
        res["wall_s"] = time.perf_counter() - t_inf
        hyp_raw = " ".join(t.strip() for t in raws if t and t.strip())
        hyp_clean = ap.stitch(raws)
    else:
        raise RuntimeError(f"unknown kind {kind}")

    res["status"] = "ok"
except BaseException as e:  # noqa: BLE001
    res["error"] = f"{type(e).__name__}: {str(e)[:600]}"
    res["traceback_tail"] = traceback.format_exc()[-1500:]
    if is_oom(e):
        res["status"] = "oom"
        res["oom"] = True
        res["oom_events"] += 1
    print(traceback.format_exc(), flush=True)
finally:
    sampler.stop = True
    time.sleep(0.1)
    sampler.peak = max(sampler.peak, vram_now())
    res["peak_vram_gib"] = round(sampler.peak / 2**30, 3)
    try:
        res["torch_peak_alloc_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    except Exception:
        res["torch_peak_alloc_gib"] = None
    if res["oom_events"]:
        res["oom"] = True
    if res["wall_s"] is not None:
        res["rtf"] = round(res["wall_s"] / AUDIO_S, 4)
        res["speed_x"] = round(AUDIO_S / res["wall_s"], 3)
        res["wall_s"] = round(res["wall_s"], 2)
    res["hyp_raw"] = hyp_raw
    res["hyp_clean"] = hyp_clean
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("RESULT", json.dumps({k: v for k, v in res.items() if not k.startswith("hyp")}, ensure_ascii=False), flush=True)
    os._exit(0)
