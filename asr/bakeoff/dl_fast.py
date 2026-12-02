#!/usr/bin/env python3
"""Pruned HuggingFace snapshot downloader (fetches only weights each runner needs).

Skips redundant fp32 shards, .bin, flax, tf, gguf, and .nemo blobs to speed up
downloads on bandwidth-constrained links.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS_JSON = os.environ.get("BAKEOFF_MODELS_JSON", str(Path(__file__).resolve().parent / "models.json"))
with open(MODELS_JSON, encoding="utf-8") as _mf:
    MODELS = {m["key"]: m for m in json.load(_mf)}

PAT = {
    "whisper": ["*.json", "*.txt", "model.safetensors"],
    "qwen": ["*.json", "*.txt", "*.safetensors"],
    "nemotron": ["*.json", "model.safetensors"],
    "sensevoice": ["*.json", "*.txt", "*.pt", "*.model", "*.yaml"],
}


def download_one(key: str) -> bool:
    t0 = time.time()
    for attempt in range(30):
        try:
            snapshot_download(MODELS[key]["repo"], allow_patterns=PAT[MODELS[key]["kind"]], max_workers=2)
            print("OK", key, round(time.time() - t0), "s", flush=True)
            return True
        except Exception as exc:  # noqa: BLE001
            print("RETRY", key, attempt, repr(exc)[:160], flush=True)
            time.sleep(10)
    print("FAIL", key, flush=True)
    return False


if __name__ == "__main__":
    order = sys.argv[1:]
    with ThreadPoolExecutor(3) as ex:
        results = list(ex.map(download_one, order))
    print("DL DONE", dict(zip(order, results)), flush=True)
