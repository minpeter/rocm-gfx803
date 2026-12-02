# Qwen3-ASR (0.6B / 1.7B) Triton Wave64 FP16 Engine & Korean 17-Model 8 GiB STT Bakeoff (`gfx803` / Polaris)

A custom **Triton wave64 FP16 inference engine (`FastQwen3ASREngine`)** for AMD Polaris GPUs (`gfx803`: RX 470/480/570/580/590 8GB) delivering **~32× faster decode attention** and **~199 GB/s effective bandwidth (~90% of theoretical peak)** across both stock multilingual `Qwen3-ASR-0.6B` / `Qwen3-ASR-1.7B` and fine-tuned checkpoints. Built on top of this engine are a **production OpenAI-compatible ASR API server** (defaulting to `TeamUNIVA/qwen3_asr_1.7b_ko`) with bounded batching and unattended **BACO GPU reset auto-recovery**, plus a **17-model Korean 8 GiB STT bakeoff (`bakeoff/results.json`)** — verified on an AMD Radeon RX 570 8GB via the ROCm 10.1 / PyTorch 2.14 chroot (`~/rocm10/rootfs`).

## Directory Structure

```text
asr/
├── README.md                                  # gfx803 optimizations, stability/recovery architecture, microbenchmarks, 17-model bakeoff, setup guide
├── server/
│   ├── fast_qwen3_asr.py                      # Unified Qwen3-ASR (1.7B & 0.6B) gfx803 FP16/Triton inference engine
│   ├── server.py                              # FastAPI OpenAI-compatible server (/v1/audio/transcriptions, /health), bounded batching, automatic GPU reset recovery
│   ├── asr_pipeline.py                        # Streaming ffmpeg decode, 20 ms RMS silence-point chunking, conservative hallucination-loop suppression
│   ├── test_pipeline.py                       # Unit tests for chunking, bisection, loop suppression, and WAV round-trip
│   └── run.sh                                 # rocm/rocm10-chroot launch wrapper (supports APP_DIR/VENV_DIR/ROCM10_ROOT/ROCM10_CHROOT, backward-compat ROOTFS/CHROOT, and ASR_* env vars)
├── systemd/
│   └── korean-asr-api.service.template        # User systemd service template (%h/... paths, ROCM10_ROOT, Restart=always + BACO GPU reset auto-recovery)
└── bakeoff/
    ├── models.json                            # Registry of 17 evaluated models (Qwen3-ASR / Whisper / SenseVoice / Nemotron)
    ├── results.json                           # Final metrics for the RX 570 8GB 300s Korean speech benchmark (metrics only, no raw transcripts)
    ├── bench_one.py                           # Isolated single-model process benchmark (DRM VRAM polling, 20s chunking, OOM/timeout watchdog)
    ├── run_bench.py                           # Host-side orchestrator (CER scoring, VRAM wait, results.json aggregation)
    ├── dl_fast.py                             # Selective HuggingFace snapshot loader downloading only required safetensors/pt files
    ├── chroot_run.sh                          # Benchmark rocm/rocm10-chroot wrapper (online HF enabled, sgemm shim loaded; supports ROCM10_ROOT/ROCM10_CHROOT and backward-compat ROOTFS/CHROOT)
    └── run_all_detached.sh                    # Detached systemd-run execution + automatic API service restoration on completion/interruption
```

---

## 1. Polaris `gfx803` Inference Engine Optimizations (`server/fast_qwen3_asr.py`)

The RX 570 (`gfx803`, wave64, 224 GB/s theoretical memory bandwidth, 8 GiB VRAM) lacks **bf16 hardware ALUs, FlashAttention kernels, and INT8 TensorCore/MFMA instructions**. `FastQwen3ASREngine` restructures model weights and execution paths in-place to saturate Polaris memory bandwidth without increasing VRAM usage.

1. **Per-Tensor FP16 Casting + `sgemm` Shim**
   - The original checkpoint is stored in `bf16`, so immediately after loading, parameters and buffers are **cast to `float16` one tensor at a time** (calling `.to(float16)` on the whole model momentarily requires ~9 GiB and OOMs on an 8 GiB card).
   - `HSA_OVERRIDE_GFX_VERSION=8.0.3`, `ROC_ENABLE_PRE_VEGA=1`, `TORCH_BLAS_PREFER_HIPBLASLT=0`, and `LD_PRELOAD=/opt/rocm/lib/libgfx803_sgemm_shim.so` correct FP32 GEMM accuracy.
2. **Custom Triton wave64 GQA Flash-Decode Kernel (`_gqa_decode_kernel`)**
   - Uses a pre-allocated per-batch static KV cache to eliminate `torch.cat` copies during decode, and achieves **~32× faster decode attention** over PyTorch math SDPA via an online-softmax GQA kernel tuned for Polaris wave64 (`BLOCK_T=32`, `num_warps=4`).
3. **Hybrid Linear Dispatch & In-Place Weight Fusion**
   - Fuses and transposes `Q/K/V` and `Gate+Up` weights in-place (`[K, N]` contiguous) across text/audio layers and frees the original projections with zero extra VRAM overhead.
   - `fast_linear_kn`: dispatches small-batch decode (`M <= 8`, `K % 8 == 0`) to a weight-stationary Triton GEMM (`_small_m_gemm_kn_kernel`) and larger batches (`M > 8`) to rocBLAS NN (`torch.matmul`), reaching **~199 GB/s effective bandwidth (~90% of the RX 570's 224 GB/s theoretical peak)**.
   - `fast_lm_head`: slices only the last token during prefill, and uses a dedicated Triton GEMV (`_gemv_nk_fp16_kernel`, `BLOCK_N=4, BLOCK_K=256`) for `M <= 3`.
4. **Fixed-Bucket Conv2d Padding & Startup Warmup**
   - Aligns the audio encoder's 3-stage Conv2d inputs to a fixed `(128, 100)` spatial shape and pads batch sizes into `(1, 4, 16, 32)` buckets; pre-warms all buckets and Triton kernels (`M=1,2,4,8`) at server startup to eliminate per-shape MIOpen JIT tuning stalls.
5. **Fused `F.rms_norm`, GPU Log-Mel, and Unified 0.6B/1.7B Support**
   - Uses `F.rms_norm` (~7.5× faster than manual float32 RMSNorm), GPU `torch.stft` Whisper log-mel extraction, and a pre-tokenized prompt cache.
   - Fixed two hardcoded dimension bugs so both `Qwen3-ASR-1.7B` and `Qwen3-ASR-0.6B` are supported cleanly:
     - Audio encoder `LayerNorm` / `QKV` split dimension: hardcoded `1024` → `acfg.d_model` (`1.7B=1024`, `0.6B=896`)
     - Text decoder `o_proj` input dimension: `self.hidden_size` → `self.q_dim` (`0.6B` has `hidden_size=1024`, `q_dim=16×128=2048`)
     - Added fallback to `151643` (`<|endoftext|>`) when `pad_token_id is None` (0.6B config)

---

## 2. Production Stability, Bounded Batching & Automatic GPU Reset Recovery (`server/server.py`, `asr_pipeline.py`)

### Why `B=32` Triggers `HIPCachingAllocator` Fragmentation OOM
- On an 8 GiB RX 570, idle VRAM usage once `qwen3_asr_1.7b_ko` is loaded is **~3.83–3.87 GiB PyTorch weights + ~1.7 GiB ROCm/HIP runtime & DRM overhead ≈ ~5.58 GiB**.
- With only **~2.4 GiB** of headroom remaining, processing long audio at `B=32` accumulates `HIPCachingAllocator` fragmentation across variable-length KV cache allocations and frees, eventually triggering OOM.

### Bounded Safe Batching Verification Results
- Defaults: **`ASR_BATCH_SIZE=8`**, **`ASR_CHUNK_TARGET_SEC=16.0`** (`±3.0s` silence-point search), **`ASR_KV_BUDGET_GIB=1.2`**.
- To keep host RAM bounded regardless of upload length, audio is decoded via `ffmpeg` to a 16 kHz mono `pcm_s16le` WAV on disk, chunk boundaries are planned over a streaming 60-second-block 20 ms RMS envelope, and chunks are **sorted by descending length with disk-seek batch loading** to reduce padding/decode waste while validating the peak-VRAM batch first.
- **Measured Production Metrics**:
  - Throughput: **14.30–15.36× realtime** (stays stably at 11–13× even on dense, continuous long-form speech)
  - Peak DRM VRAM: **6.08–6.47 GiB / 8.0 GiB** (`torch` peak allocation ~4.62 GiB)
  - OOM retries: **0**

### Multi-Layer Defense & Automatic GPU Reset Recovery
1. **Hierarchical OOM Recovery (`_transcribe_batch` → `_transcribe_piece`)**: On a batch OOM, halves the batch and lowers `eff_batch_size` for the remainder of the request. On a single-chunk (`B=1`) OOM, calls `ap.bisect_point()` to locate the quietest point near the midpoint and recursively bisects down to `ASR_MIN_SUB_SEC=8.0s`.
2. **Conservative Hallucination-Loop Suppression (`ap.clean_chunk_text`)**: Preserves legitimate short repetitions (e.g., 16-bit binary strings `"0"*16`, 10-word repetitions), while collapsing single characters repeated ≥20 times, 2–25-character phrases repeated ≥15 consecutive times, or ≥4-character phrases repeated ≥8 times covering >60% of a ≥60-character chunk down to 3 repetitions (using linear-time regexes to prevent catastrophic backtracking).
3. **180-Second Hang Watchdog & External Vulkan BACO GPU Reset Auto-Recovery**:
   - If batch inference exceeds `ASR_CHUNK_TIMEOUT_S=180s`, the process terminates immediately via `os._exit(1)`.
   - When an external Vulkan app sharing the RX 570 (`spirula`, `brush_app`, etc.) triggers an `amdgpu` BACO GPU reset (`VRAM is lost due to GPU reset` / `hipErrorLaunchFailure`), the existing process's HIP context is permanently poisoned.
   - Both `is_hip_context_fatal()` (inference exception inspection) and `_cleanup_gpu()` (escalating `torch.cuda.empty_cache()` failures to `UnrecoverableGPUError`) immediately detect fatal HIP context loss, switch `/health` to `503 restarting`, flush a `503 (Retry-After: 20)` response to the client, and invoke `os._exit(1)` after 0.25 s.
   - Combined with `systemd`'s `Restart=always`, `RestartSec=3`, `StartLimitIntervalSec=0`, `TimeoutStopSec=40`, and `KillMode=mixed`, the server **automatically recovers into a fresh HIP context unattended within ~12–18 seconds**.

---

## 3. Measured `gfx803` Microbenchmarks (W8A16 vs FP16, Decode Scaling, Preprocessing)

### W8A16 INT8 vs FP16 Linear Comparison (`Qwen3-ASR-1.7B` MLP, RX 570 `gfx803`)

| Batch (`M`) | `gu` (2048→12288) FP16 | `gu` W8A16 Triton | `gu` W8 deq+NN | `down` (6144→2048) FP16 | `down` W8A16 Triton | `down` W8 deq+NN | Notes |
|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | 0.876 ms | 0.818 ms | — | **0.776 ms** | 0.850 ms | — | Slight edge on `gu` only; FP16 wins `down` |
| **16** | **1.675 ms** | 1.690 ms | — | **1.353 ms** | 1.644 ms | — | FP16 faster |
| **32** | **1.694 ms** | 4.409 ms | 3.421 ms | **1.304 ms** | 1.870 ms | 2.468 ms | W8A16 **1.4–2.6× slower** |
| **64** | **1.747 ms** | 3.870 ms | — | **1.304 ms** | 2.527 ms | — | W8A16 **1.9–2.2× slower** |

> **Conclusion**: Polaris `gfx803` has no INT8 TensorCore/MFMA instructions, so software INT8→FP16 dequantization consumes vector ALUs and VGPRs. At batch sizes `M=32..64`, W8A16 is **1.4–2.6× slower** than FP16, making fused `[K, N]` FP16 weights optimal on `gfx803`.

### 28-Layer Decode Throughput Scaling (`B=1..64`, `T_kv=160/280`)

| Metric | Measured Value | Notes |
|---|---|---|
| 28-Layer Decoder Throughput (`B=1` → `B=64`, `T_kv=160/280`) | **`15.1 tok/s` → `338.3 tok/s`** | ~22.4× batch scaling (production cap set to `B=8` on 8 GiB cards for KV + fragmentation headroom) |
| Active-Row Tail Compaction | **35–65% faster tail steps** | Measured gain from compacting active rows once shorter chunks in a batch reach EOS early |

### Audio Preprocessing Findings
- **Keeping raw 16 kHz mono WAV** (`ffmpeg -vn -ac 1 -ar 16000 -c:a pcm_s16le`) gives the best speed and accuracy.
- An `ffmpeg` `bandpass` + `dynaudnorm` filter chain caused a **+9.6% slowdown** with no accuracy benefit.
- Fixed-dB-threshold `ffmpeg` `silenceremove` clipped quiet Korean syllable endings and degraded CER; only relative-RMS-energy silence-point splitting (`asr_pipeline.plan_chunks`) is used.

---

## 4. 17-Model 8GB Korean STT Benchmark (`bakeoff/results.json`)

- **Test setup**: RX 570 8GB (`gfx803`, ROCm/HIP), idle DRM VRAM `0.141 GiB`, 300-second 16 kHz mono Korean lecture audio slice (1,635 normalized characters, 15 × ~20s silence-point chunks), fair single-stream comparison (`bs=1`, 0 OOMs).
- Out of 18 candidates, 1 (`whisper-wesol-ko`) was `skipped` due to a missing public HuggingFace repo (404); **all 17 runnable models completed within 8 GiB VRAM with 0 OOMs**.

| Rank | Model (`key` / HF repo) | Family | **CER ↓** | **Speed (×RT) ↑** | Wall (s) | Peak DRM VRAM | PyTorch Alloc | Engine / Notes |
|---:|---|---|---:|---:|---:|---:|---:|---|
| **1** | **`qwen3_asr_1.7b_ko`** (`TeamUNIVA/qwen3_asr_1.7b_ko`) | qwen | **2.08%** | **4.38×** | 68.57s | 5.43 GiB | 4.02 GiB | `FastQwen3ASREngine(bs=1,fp16)` (**14.3–15.4×** at production `bs=8`) |
| 2 | `Qwen3-ASR-1.7B` (`Qwen/Qwen3-ASR-1.7B`) | qwen | 4.34% | 4.32× | 69.43s | 5.43 GiB | 4.02 GiB | `FastQwen3ASREngine(bs=1,fp16)` |
| 3 | `whisper-medium-komixv2` (`seastar105/whisper-medium-komixv2`) | whisper | 4.53% | 1.16× | 259.18s | 2.24 GiB | 1.67 GiB | `transformers 4.57.6` direct `model.generate(fp16,eager)` |
| 4 | `whisper-small-komixv2` (`seastar105/whisper-small-komixv2`) | whisper | 4.95% | 2.92× | 102.85s | 1.17 GiB | 0.66 GiB | Highest accuracy among lightweight Whisper models |
| 5 | `BuzzASR-korean` (`BuzzASR/korean`) | whisper | 5.02% | 0.71× | 421.58s | 3.96 GiB | 3.18 GiB | large-v3 family, slower than realtime (0.71×) |
| 6 | `whisper-medium-korean-500ksteps` (`PThi35/whisper-medium-korean-500ksteps`) | whisper | 5.20% | 1.14× | 264.24s | 2.23 GiB | 1.67 GiB | Empty model card (training data undocumented) |
| 7 | `qwen3_asr_1.7b_ko_beta` (`TeamUNIVA/qwen3_asr_1.7b_ko_beta`) | qwen | 5.32% | 4.29× | 69.98s | 5.43 GiB | 4.02 GiB | `FastQwen3ASREngine(bs=1,fp16)` |
| 8 | `nemotron-3.5-asr-streaming-0.6b` (`nvidia/nemotron-3.5-asr-streaming-0.6b`) | nemotron | 6.79% | **13.63×** | 22.01s | 2.96 GiB | 1.38 GiB | `transformers 5.25.0 AutoModelForRNNT` (`use_kernels=False`) |
| 9 | `Qwen3-ASR-0.6B` (`Qwen/Qwen3-ASR-0.6B`) | qwen | 6.91% | 7.06× | 42.51s | 2.32 GiB | 1.68 GiB | `FastQwen3ASREngine(bs=1,fp16)` (`d_model`/`q_dim` fix verified) |
| 10 | `whisper-large-v3` (`openai/whisper-large-v3`) | whisper | 6.91% | 0.70× | 431.90s | 3.96 GiB | 3.18 GiB | `transformers 4.57.6` direct `model.generate` |
| 11 | `whisper-large-v3-turbo` (`openai/whisper-large-v3-turbo`) | whisper | 8.07% | 3.73× | 80.47s | 2.46 GiB | 1.81 GiB | `transformers 4.57.6` direct `model.generate` |
| 12 | `whisper-large-v3-turbo-korean-lqa-1500` (`ryanhan813/whisper-large-v3-turbo-korean-lqa-1500`) | whisper | 8.20% | 3.64× | 82.51s | 2.46 GiB | 1.81 GiB | Empty model card (training data undocumented) |
| 13 | `SenseVoiceSmall` (`FunAudioLLM/SenseVoiceSmall`) | sensevoice | 10.28% | **60.92×** | **4.92s** | 2.48 GiB | 0.99 GiB | `funasr AutoModel` (fastest; requires `import setuptools` on Python 3.12) |
| 14 | `whisper-medium` (`openai/whisper-medium`) | whisper | 11.13% | 1.17× | 256.65s | 2.23 GiB | 1.67 GiB | Base Whisper medium |
| 15 | `whisper-large-v2` (`openai/whisper-large-v2`) | whisper | 11.93% | 0.71× | 422.12s | 3.96 GiB | 3.18 GiB | Base Whisper large-v2 |
| 16 | `whisper-small` (`openai/whisper-small`) | whisper | 12.05% | 2.93× | 102.50s | 1.17 GiB | 0.66 GiB | Base Whisper small |
| 17 | `whisper-large-v3-turbo-korean-imtak` (`imTak/whisper_large_v3_turbo_Korean2`) | whisper | 17.92% | 3.60× | 83.40s | 2.46 GiB | 1.81 GiB | Fine-tuned on Zeroth + Common Voice 17 |

### Key Benchmark Implementation Notes (`bakeoff/bench_one.py`)
- **Workaround for HuggingFace Whisper `pipeline()` long-audio hangs**: On `gfx803`, HuggingFace `pipeline(..., chunk_length_s=...)` hangs or slows dramatically on long audio. Splitting into 20-second silence-point chunks via `asr_pipeline.plan_chunks()`, resetting `forced_decoder_ids = None`, and calling `model.generate(fp16, attn_implementation="eager", num_beams=1, do_sample=False, max_new_tokens=224)` directly resolves the issue.
- **`nemotron-3.5-asr-streaming-0.6b` decoding fix**: In `transformers 5.25.0`, `AutoModelForRNNT.generate()` returns a `GenerateOutput` (`ModelOutput`) object rather than a raw tensor, so token sequences must be extracted via `out.sequences if hasattr(out, "sequences") else out` (with `use_kernels=False` to disable custom CUDA kernels).
- **`SenseVoiceSmall` Python 3.12 compatibility**: Because `funasr` imports stdlib `distutils` (removed in Python 3.12), `import setuptools` is executed immediately before `from funasr import AutoModel` to activate setuptools' `distutils` shim.

---

## 5. Quick Setup, Usage, and Testing

### 1) Manual Execution (`asr/server/run.sh`)
Prerequisites: `~/rocm10/rootfs` (ROCm 10.1 + PyTorch 2.14 rootfs), a venv inside the chroot (`fastapi`, `uvicorn`, `soundfile`, `qwen-asr`, `transformers`, `triton`), and a local model directory (`TeamUNIVA/qwen3_asr_1.7b_ko`).

Both `asr/server/run.sh` and `asr/bakeoff/chroot_run.sh` support `ROCM10_ROOT` and `ROCM10_CHROOT` as the primary standard environment variables (with `ROOTFS` and `CHROOT` preserved as backward-compatible overrides).

```bash
# Run directly from the repo checkout or point APP_DIR to a dedicated runtime directory
APP_DIR=/path/to/korean-asr-runtime \
ASR_MODEL=/path/to/korean-asr-runtime/models/qwen3_asr_1.7b_ko \
ROCM10_ROOT=$HOME/rocm10/rootfs \
bash asr/server/run.sh
```

On first run, if `$APP_DIR/token` is missing, it is auto-generated via `openssl rand -hex 32` (`chmod 600`). The server binds to `127.0.0.1:8787` by default (override with `ASR_HOST` / `ASR_PORT`) and enforces a `100 MiB` streaming upload limit (`ASR_MAX_UPLOAD_MB`, returning HTTP `413` if exceeded).

```bash
# Health check
curl -s http://127.0.0.1:8787/health

# OpenAI-compatible transcription request
curl -s http://127.0.0.1:8787/v1/audio/transcriptions \
  -H "Authorization: Bearer <TOKEN>" \
  -F "file=@sample.wav" \
  -F "language=ko" \
  -F "response_format=json"
```

### 2) User `systemd` Service Setup
`asr/systemd/korean-asr-api.service.template` uses `%h/...` paths and `ROCM10_ROOT` (and relies on passwordless `sudo` for `rocm/rocm10-chroot` when running unattended):

```bash
install -Dm 0644 asr/systemd/korean-asr-api.service.template \
  ~/.config/systemd/user/korean-asr-api.service
# Adjust WorkingDirectory, ExecStart, StandardOutput/Error, and Environment= (e.g. ROCM10_ROOT) as needed
systemctl --user daemon-reload
systemctl --user enable --now korean-asr-api.service
```

### 3) Unit Tests (`asr/server/test_pipeline.py`)
Verifies chunking, bisection, hallucination-loop suppression, and WAV round-trip in the host Python environment without requiring a GPU or ROCm:

```bash
pytest asr/server/test_pipeline.py
```

### 4) Reproducing the 17-Model Benchmark (`asr/bakeoff/`)
Place the evaluation 16 kHz mono WAV (`rate_1.0.wav`) and reference transcript (`rate_1.0.txt`) in your working directory, then run:

```bash
# Single-model run example
BAKEOFF_DIR=/path/to/bakeoff APP_DIR=/path/to/korean-asr-runtime \
  python3 asr/bakeoff/run_bench.py run qwen3_asr_1.7b_ko

# Detached full-suite run (automatically restores korean-asr-api.service on exit)
systemd-run --user --unit=stt-bakeoff --description="8GB Korean STT Model Bakeoff" \
  --property=ExecStopPost="/usr/bin/systemctl --user start korean-asr-api.service" \
  /bin/bash -lc 'BAKEOFF_DIR=/path/to/bakeoff APP_DIR=/path/to/korean-asr-runtime exec bash /path/to/rocm-gfx803/asr/bakeoff/run_all_detached.sh'
```
