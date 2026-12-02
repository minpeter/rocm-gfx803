# `llm-lab-archive/`

> **Status: Archived (Read-only Reference)**  
> Retirement archive of Proxmox VE **VM 130 (`llm-lab`, Ubuntu 24.04)** captured before migrating the AMD Radeon RX 570 8GB (`gfx803`) GPU passthrough to **`workstation` (VM 1053, Ubuntu 26.04.1 LTS)**.

Scripts, patches, and service files in this directory target the retired `llm-lab` VM layout and are preserved strictly for historical reference and reproducibility.

## Directory Layout

| Directory | Contents | Description |
|---|---|---|
| [`bin/`](bin/) | 66 shell & Python scripts | Historical LLM inference, quantization, model download, and benchmark harnesses from `llm-lab`. |
| [`patches/`](patches/) | 4 `.patch` files, `dg-readout.cpp`, [`REPOS.txt`](patches/REPOS.txt) | Local source patches and pinned upstream commit SHAs for `ik_llama.cpp`, `llama.cpp` forks, and `decision-index`. |
| [`system/`](system/) | 2 systemd units, dotfiles, [`models-inventory.txt`](system/models-inventory.txt) | Retired `llama-server` systemd services, sanitized shell init files, and the 526 GiB GGUF/HF model inventory snapshot. |
| [`misc/`](misc/) | 4 experiment folders | **Archived experiments** — standalone one-off benchmarks and prototyping artifacts preserved as-is. |

## Subdirectory Details

### `bin/`
Benchmark harnesses, queue runners, and helper utilities used during CPU/GPU LLM evaluations on `llm-lab`:
- **LLM serving & benchmarks**: `llama-server-cpu`, `ik-cpu.sh`, `llm-bench.sh`, `agent-bench.sh`, `spec-bench.sh`, `clef-bench.sh`, `clef-latency-sweep*.py`, `dm-bench.py`, `jev-bench.py`, `kjev-bench.py`, `laya-bench.py`, `td-bench.py`, `hybrid-diag.sh`.
- **Decision Index & S1MB runners**: `di-chain*.sh`, `di-cpu-*.sh`, `di-gpu-*.sh`, `di-sample-score.py`, `di-subsample.py`, `s1-chain.sh`, `s1-queue.sh`, `s1-status.py`, `sieve-chain.sh`, `dm-chain.sh`, `dm-srv.sh`.
- **Model management & quantization**: `dl*.sh`, `convert-big.sh`, `requant-exps.sh`, `gguf-meta.py`, `build-dg.sh`, `big-enqueue.sh`.

### `patches/`
Local diffs extracted from `llm-lab` git checkouts (exact upstream remotes and commit SHAs are recorded in [`patches/REPOS.txt`](patches/REPOS.txt)):
- `ik_llama.cpp.patch` — local patch against `ikawrakow/ik_llama.cpp` (`d4fbf59`).
- `llama.cpp-dg.patch` & `dg-readout.cpp` — local patch and readout helper against `danielhanchen/llama.cpp` (`6a7388a`).
- `llama.cpp-decision2-c9f597487.patch` — local patch against `Xunzhuo/llama.cpp` (`c9f597487`).
- `decision-index.patch` — local patch against `apolinario/decision-index` (`f5a6e4f`).
- `REPOS.txt` — also records upstream pins for `ggml-org/llama.cpp`, `hotchpotch/S1MB`, and `umr`.

### `system/`
Retired host configuration and inventory snapshots from `llm-lab` (username paths sanitized to `<USER>`):
- [`llama-server.service`](system/llama-server.service) — retired `ik_llama.cpp` CPU (12-thread, `-rtr`) service for `Qwen3.6-35B-A3B` on port `8080`.
- [`llama-server-8b.service`](system/llama-server-8b.service) — retired `llama.cpp` Vulkan RX 570 full-GPU (`-ngl 99`) service for `Qwen3-8B` on port `8081`.
- [`models-inventory.txt`](system/models-inventory.txt) — `ls -lh` inventory of the 526 GiB GGUF/HF model directory held on `llm-lab`.
- `dot-bashrc`, `dot-profile` — sanitized shell startup files.

### `misc/` (Archived Experiments)
Standalone experiments preserved for reference without cleanup or active maintenance:
- `blender-bench/` — Blender Open Data queue runner (`run-all.sh`) and archived output logs (`res-A.out`–`res-E.out`, `run-all.log`).
- `bw/` — OpenMP STREAM-like host memory bandwidth microbenchmark (`stream.c`).
- `kb360/` — Multi-view keyboard capture, segmentation, matting, and analysis scripts (`analyze.py`, `compose.py`, `heic2png.py`, `pcase.py`, `pmatte.py`, `probe.py`, `pseg.py`).
- `maru60-coupon/` — Cycles HIP coupon mesh render script and receipt (`render.py`, `geometry.json`, `render-receipt.json`).
