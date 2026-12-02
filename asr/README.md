# Korean ASR Server & 17-Model 8GB STT Bakeoff (`gfx803` / RX 570)

AMD Radeon RX 570 8GB (Polaris 10 / `gfx803`) 위에서 ROCm 10.1 / PyTorch 2.14 chroot(`~/rocm10/rootfs`)로 실행하는 **OpenAI 호환 한국어 음성인식(ASR) API 서버**(`TeamUNIVA/qwen3_asr_1.7b_ko`), 커스텀 **`gfx803` FP16/Triton 추론 엔진(`FastQwen3ASREngine`)**, 그리고 **8GB VRAM 한계 내 17개 한국어 STT 모델 벤치마크(`bakeoff/results.json`)** 구성입니다.

## 디렉토리 구조

```text
asr/
├── README.md                                  # gfx803 최적화, 안정성/복구 아키텍처, 마이크로벤치, 17-모델 벤치마크, 설치 가이드
├── server/
│   ├── fast_qwen3_asr.py                      # 통합 Qwen3-ASR (1.7B & 0.6B) gfx803 FP16/Triton 추론 엔진
│   ├── server.py                              # FastAPI OpenAI 호환 서버 (/v1/audio/transcriptions, /health), bounded batching, GPU 리셋 자동복구
│   ├── asr_pipeline.py                        # 스트리밍 ffmpeg 디코드, 20ms RMS 무음 지점 청킹, 보수적 환각 루프 억제
│   ├── test_pipeline.py                       # 청킹·이분할·루프 억제·WAV 라운드트립 단위 테스트
│   └── run.sh                                 # rocm/rocm10-chroot 실행 래퍼 (APP_DIR/VENV_DIR/CHROOT/ROOTFS/ASR_* 환경변수 지원)
├── systemd/
│   └── korean-asr-api.service.template        # 사용자 systemd 서비스 템플릿 (Restart=always + BACO GPU 리셋 자동복구)
└── bakeoff/
    ├── models.json                            # 17개 평가 대상 모델 레지스트리 (Qwen3-ASR / Whisper / SenseVoice / Nemotron)
    ├── results.json                           # RX 570 8GB 300s 한국어 음성 벤치마크 최종 지표 (메트릭 전용, 원문 전사 제외)
    ├── bench_one.py                           # 단일 모델 격리 프로세스 벤치마크 (DRM VRAM 폴링, 20s 청킹, OOM/타임아웃 워치독)
    ├── run_bench.py                           # 호스트 측 오케스트레이터 (CER 채점, VRAM 대기, results.json 집계)
    ├── dl_fast.py                             # 필요한 safetensors/pt만 선별 다운로드하는 HF 스냅샷 로더
    ├── chroot_run.sh                          # 벤치마크용 rocm/rocm10-chroot 래퍼 (온라인 HF 허용, sgemm 심 로드)
    └── run_all_detached.sh                    # systemd-run 분리 실행 + 완료/중단 시 API 서비스 자동 복원 스크립트
```

---

## 1. Polaris `gfx803` 추론 엔진 최적화 (`server/fast_qwen3_asr.py`)

RX 570(`gfx803`, wave64, 이론 메모리 대역폭 224 GB/s, VRAM 8 GiB)은 **bf16 하드웨어 ALU, FlashAttention 커널, INT8 TensorCore/MFMA**가 모두 없습니다. `FastQwen3ASREngine`은 모델 가중치와 실행 경로를 제자리(in-place)에서 재구성해 메모리 사용량을 늘리지 않고 Polaris 대역폭 한계까지 끌어올립니다.

1. **텐서 단위 FP16 캐스팅 + `sgemm` 심(shim)**
   - 원본 체크포인트는 `bf16`으로 저장되어 있어 로드 직후 파라미터/버퍼를 **텐서 단위로 1개씩 `float16` 캐스팅**합니다(전체 모델 `.to(float16)` 호출 시 순간 ~9 GiB가 필요해 8 GiB 카드에서 OOM 발생).
   - `HSA_OVERRIDE_GFX_VERSION=8.0.3`, `ROC_ENABLE_PRE_VEGA=1`, `TORCH_BLAS_PREFER_HIPBLASLT=0`, 그리고 `LD_PRELOAD=/opt/rocm/lib/libgfx803_sgemm_shim.so`로 FP32 GEMM 정확도를 보정합니다.
2. **커스텀 Triton wave64 GQA Flash-Decode 커널 (`_gqa_decode_kernel`)**
   - 배치 단위 정적(pre-allocated) KV 캐시를 사용하여 디코드 단계 `torch.cat` 복사를 제거하고, Polaris wave64에 맞춘 온라인 소프트맥스 GQA 커널(`BLOCK_T=32`, `num_warps=4`)로 PyTorch math SDPA 대비 **~32× 빠른 디코드 어텐션**을 달성했습니다.
3. **하이브리드 Linear 디스패치 & 제자리 가중치 융합**
   - 텍스트/오디오 레이어의 `Q/K/V` 및 `Gate+Up` 가중치를 제자리에서 융합·전치(`[K, N]` contiguous)한 뒤 원본 projection을 해제해 추가 VRAM 오버헤드가 없습니다.
   - `fast_linear_kn`: 소배치 디코드(`M <= 8`, `K % 8 == 0`)는 weight-stationary Triton GEMM(`_small_m_gemm_kn_kernel`)으로, 대배치(`M > 8`)는 rocBLAS NN(`torch.matmul`)으로 분기하여 **~199 GB/s 실효 대역폭(RX 570 이론 224 GB/s의 ~90%)**에 도달합니다.
   - `fast_lm_head`: 프리필 시 마지막 토큰만 슬라이싱하고, `M <= 3`에서는 전용 Triton GEMV(`_gemv_nk_fp16_kernel`, `BLOCK_N=4, BLOCK_K=256`)를 사용합니다.
4. **고정 버킷 Conv2d 패딩 & 스타트업 워밍업**
   - 오디오 인코더의 3단 Conv2d 입력을 `(128, 100)` 고정 공간 크기로 맞추고 배치 크기를 `(1, 4, 16, 32)` 버킷으로 패딩하며, 서버 기동 시 모든 버킷과 Triton 커널(`M=1,2,4,8`)을 사전 워밍업해 MIOpen shape별 JIT 탐색 멈춤(stall)을 원천 차단합니다.
5. **융합 `F.rms_norm`, GPU Log-Mel 및 0.6B/1.7B 통합 지원**
   - 수동 float32 RMSNorm 대신 `F.rms_norm`(~7.5× 가속)과 GPU `torch.stft` Whisper log-mel + 사전 토크나이즈 프롬프트 캐시를 사용합니다.
   - `Qwen3-ASR-1.7B`와 `Qwen3-ASR-0.6B`를 모두 지원하도록 하드코딩된 차원 버그 2건을 수정했습니다:
     - 오디오 인코더 `LayerNorm` / `QKV` 분할 차원: 하드코딩 `1024` → `acfg.d_model` (`1.7B=1024`, `0.6B=896`)
     - 텍스트 디코더 `o_proj` 입력 차원: `self.hidden_size` → `self.q_dim` (`0.6B`는 `hidden_size=1024`, `q_dim=16×128=2048`)
     - `pad_token_id is None`(0.6B 설정) 시 `151643`(`<|endoftext|>`) 폴백 추가

---

## 2. 프로덕션 안정성, Bounded Batching & GPU 리셋 자동복구 (`server/server.py`, `asr_pipeline.py`)

### 왜 `B=32`에서 `HIPCachingAllocator` 단편화 OOM이 발생하는가?
- 8 GiB RX 570에서 `qwen3_asr_1.7b_ko` 로드 완료 시 유휴(idle) VRAM 점유는 **PyTorch 가중치 ~3.83–3.87 GiB + ROCm/HIP 런타임·DRM 오버헤드 ~1.7 GiB ≈ ~5.58 GiB**입니다.
- 실제 가용 여유는 **~2.4 GiB**에 불과하므로 `B=32`로 장시간 음성을 처리하면 가변 길이 KV 캐시 할당/해제 과정에서 `HIPCachingAllocator` 단편화가 누적되어 OOM이 발생합니다.

### Bounded Safe Batching 검증 결과
- 기본 설정: **`ASR_BATCH_SIZE=8`**, **`ASR_CHUNK_TARGET_SEC=16.0`** (`±3.0s` 무음 지점 탐색), **`ASR_KV_BUDGET_GIB=1.2`**.
- 업로드 길이와 무관하게 RAM 점유를 제한하기 위해 ffmpeg로 디스크에 16 kHz mono `pcm_s16le` WAV를 디코딩하고, 60초 블록 스트리밍 20 ms RMS 엔벨로프로 청크 경계를 계획한 뒤, **길이 내림차순 정렬 + 디스크 seek 배치 로딩**으로 패딩/디코드 낭비를 줄이고 최대 VRAM 배치를 선두에서 검증합니다.
- **실측 프로덕션 지표**:
  - 처리 속도: **14.30–15.36× 실시간** (고밀도 장시간 연속 발화 구간에서도 11–13× 안정 유지)
  - 최대 DRM VRAM: **6.08–6.47 GiB / 8.0 GiB** (`torch` 피크 할당 ~4.62 GiB)
  - OOM 재시도: **0회**

### 다단계 방어 및 GPU 리셋 자동복구
1. **계층적 OOM 복구 (`_transcribe_batch` → `_transcribe_piece`)**: 배치 OOM 시 배치를 반으로 분할하고 해당 요청의 `eff_batch_size` 상한을 하향합니다. 단일 청크(`B=1`) OOM 시에는 `ap.bisect_point()`로 중앙 부근 가장 조용한 지점을 찾아 `ASR_MIN_SUB_SEC=8.0s`까지 재귀 이분할합니다.
2. **보수적 환각 루프 억제 (`ap.clean_chunk_text`)**: 정상적인 짧은 반복(예: 16비트 이진수 `"0"*16`, 10회 단어 반복)은 보존하되, 단일 문자 ≥20회 반복, 2–25자 구절 ≥15회 연속 반복, 또는 60자 이상 청크의 60% 초과를 점유하는 4자 이상 구절 ≥8회 반복을 3회로 축소합니다(선형 시간 정규식으로 catastrophic backtracking 방지).
3. **180초 Hang 워치독 & 외부 Vulkan BACO GPU 리셋 자동복구**:
   - 배치 추론이 `ASR_CHUNK_TIMEOUT_S=180s`를 초과하면 즉시 `os._exit(1)`로 종료합니다.
   - RX 570을 공유하는 외부 Vulkan 앱(`spirula`, `brush_app` 등)이 `amdgpu` BACO GPU 리셋을 유발하면(`VRAM is lost due to GPU reset` / `hipErrorLaunchFailure`), 기존 프로세스의 HIP 컨텍스트는 영구 오염됩니다.
   - `is_hip_context_fatal()`(추론 예외 감지)과 `_cleanup_gpu()`(`torch.cuda.empty_cache()` 실패 시 `UnrecoverableGPUError` 승격) 양쪽에서 치명적 HIP 컨텍스트 손실을 즉시 감지해 `/health`를 `503 restarting`으로 전환하고, 클라이언트에 `503 (Retry-After: 20)` 응답을 플러시한 뒤 0.25초 후 `os._exit(1)`을 호출합니다.
   - `systemd`의 `Restart=always`, `RestartSec=3`, `StartLimitIntervalSec=0`, `TimeoutStopSec=40`, `KillMode=mixed` 설정과 결합되어 **~12–18초 내 새 HIP 컨텍스트로 무인 자동복구**됩니다.

---

## 3. 실측 `gfx803` 마이크로벤치마크 (W8A16 vs FP16, Decode 스케일링, 전처리)

### W8A16 INT8 vs FP16 Linear 비교 (`Qwen3-ASR-1.7B` MLP, RX 570 `gfx803`)

| Batch (`M`) | `gu` (2048→12288) FP16 | `gu` W8A16 Triton | `gu` W8 deq+NN | `down` (6144→2048) FP16 | `down` W8A16 Triton | `down` W8 deq+NN | 비고 |
|---:|---:|---:|---:|---:|---:|---:|---|
| **1** | 0.876 ms | 0.818 ms | — | **0.776 ms** | 0.850 ms | — | `gu`만 소폭 우세, `down`은 FP16 승 |
| **16** | **1.675 ms** | 1.690 ms | — | **1.353 ms** | 1.644 ms | — | FP16 우세 |
| **32** | **1.694 ms** | 4.409 ms | 3.421 ms | **1.304 ms** | 1.870 ms | 2.468 ms | W8A16 **1.4–2.6× 느림** |
| **64** | **1.747 ms** | 3.870 ms | — | **1.304 ms** | 2.527 ms | — | W8A16 **1.9–2.2× 느림** |

> **결론**: Polaris `gfx803`에는 INT8 TensorCore/MFMA 명령이 없어 소프트웨어 INT8→FP16 역양자화가 벡터 ALU와 VGPR을 소모합니다. 배치 추론(`M=32..64`)에서 W8A16이 FP16보다 **1.4–2.6× 느리므로**, `gfx803`에서는 융합 `[K, N]` FP16 가중치가 최적입니다.

### 28-Layer 디코드 처리량 스케일링 (`B=1..64`, `T_kv=160/280`)

| 항목 | 측정값 | 설명 |
|---|---|---|
| 28-Layer Decoder Throughput (`B=1` → `B=64`, `T_kv=160/280`) | **`15.1 tok/s` → `338.3 tok/s`** | ~22.4× 배치 스케일링 (단, 8 GiB 카드에서는 KV+단편화 여유 때문에 프로덕션 상한을 `B=8`로 제한) |
| Active-Row Tail Compaction | **tail 스텝 35–65% 가속** | 배치 내 짧은 청크가 먼저 EOS에 도달한 뒤 잔여 활성 행만 압축 처리할 때의 측정 이득 |

### 오디오 전처리 검증 결론
- **16 kHz mono WAV 원본 유지**(`ffmpeg -vn -ac 1 -ar 16000 -c:a pcm_s16le`)가 속도·정확도 모두 최선입니다.
- ffmpeg `bandpass` + `dynaudnorm` 필터 체인은 **+9.6% 속도 저하**를 유발하며 정확도 이득이 없었습니다.
- 고정 dB 임계값의 ffmpeg `silenceremove`는 작은 한국어 음절 끝부분을 잘라내 CER을 악화시키므로, 상대 RMS 에너지 기반 무음 지점 분할(`asr_pipeline.plan_chunks`)만 적용합니다.

---

## 4. 17-모델 8GB 한국어 STT 벤치마크 (`bakeoff/results.json`)

- **평가 조건**: RX 570 8GB (`gfx803`, ROCm/HIP), 유휴 DRM VRAM `0.141 GiB`, 300초 16 kHz mono 한국어 강의 음성 슬라이스(정규화 기준 1,635자, 15 × ~20s 무음 지점 청크), 단일 스트림 공정 비교(`bs=1`, OOM 0건).
- 후보 18개 중 1개(`whisper-wesol-ko`)는 공개 HF 레포 부재(404)로 `skipped`, **실제 평가 가능한 17개 모델 전원이 8 GiB 내 0 OOM으로 완주**했습니다.

| 순위 | 모델 (`key` / HF repo) | 종류 | **CER ↓** | **속도 (×RT) ↑** | Wall (s) | Peak DRM VRAM | PyTorch Alloc | 엔진 / 비고 |
|---:|---|---|---:|---:|---:|---:|---:|---|
| **1** | **`qwen3_asr_1.7b_ko`** (`TeamUNIVA/qwen3_asr_1.7b_ko`) | qwen | **2.08%** | **4.38×** | 68.57s | 5.43 GiB | 4.02 GiB | `FastQwen3ASREngine(bs=1,fp16)` (프로덕션 `bs=8` 시 **14.3–15.4×**) |
| 2 | `Qwen3-ASR-1.7B` (`Qwen/Qwen3-ASR-1.7B`) | qwen | 4.34% | 4.32× | 69.43s | 5.43 GiB | 4.02 GiB | `FastQwen3ASREngine(bs=1,fp16)` |
| 3 | `whisper-medium-komixv2` (`seastar105/whisper-medium-komixv2`) | whisper | 4.53% | 1.16× | 259.18s | 2.24 GiB | 1.67 GiB | `transformers 4.57.6` direct `model.generate(fp16,eager)` |
| 4 | `whisper-small-komixv2` (`seastar105/whisper-small-komixv2`) | whisper | 4.95% | 2.92× | 102.85s | 1.17 GiB | 0.66 GiB | 경량 Whisper 중 최고 정확도 |
| 5 | `BuzzASR-korean` (`BuzzASR/korean`) | whisper | 5.02% | 0.71× | 421.58s | 3.96 GiB | 3.18 GiB | large-v3 계열, 실시간 미만(0.71×) |
| 6 | `whisper-medium-korean-500ksteps` (`PThi35/whisper-medium-korean-500ksteps`) | whisper | 5.20% | 1.14× | 264.24s | 2.23 GiB | 1.67 GiB | 모델 카드 비어 있음(학습 데이터 미문서화) |
| 7 | `qwen3_asr_1.7b_ko_beta` (`TeamUNIVA/qwen3_asr_1.7b_ko_beta`) | qwen | 5.32% | 4.29× | 69.98s | 5.43 GiB | 4.02 GiB | `FastQwen3ASREngine(bs=1,fp16)` |
| 8 | `nemotron-3.5-asr-streaming-0.6b` (`nvidia/nemotron-3.5-asr-streaming-0.6b`) | nemotron | 6.79% | **13.63×** | 22.01s | 2.96 GiB | 1.38 GiB | `transformers 5.25.0 AutoModelForRNNT` (`use_kernels=False`) |
| 9 | `Qwen3-ASR-0.6B` (`Qwen/Qwen3-ASR-0.6B`) | qwen | 6.91% | 7.06× | 42.51s | 2.32 GiB | 1.68 GiB | `FastQwen3ASREngine(bs=1,fp16)` (`d_model`/`q_dim` 수정 검증) |
| 10 | `whisper-large-v3` (`openai/whisper-large-v3`) | whisper | 6.91% | 0.70× | 431.90s | 3.96 GiB | 3.18 GiB | `transformers 4.57.6` direct `model.generate` |
| 11 | `whisper-large-v3-turbo` (`openai/whisper-large-v3-turbo`) | whisper | 8.07% | 3.73× | 80.47s | 2.46 GiB | 1.81 GiB | `transformers 4.57.6` direct `model.generate` |
| 12 | `whisper-large-v3-turbo-korean-lqa-1500` (`ryanhan813/whisper-large-v3-turbo-korean-lqa-1500`) | whisper | 8.20% | 3.64× | 82.51s | 2.46 GiB | 1.81 GiB | 모델 카드 비어 있음(학습 데이터 미문서화) |
| 13 | `SenseVoiceSmall` (`FunAudioLLM/SenseVoiceSmall`) | sensevoice | 10.28% | **60.92×** | **4.92s** | 2.48 GiB | 0.99 GiB | `funasr AutoModel` (최고 속도, Python 3.12 `import setuptools` 필요) |
| 14 | `whisper-medium` (`openai/whisper-medium`) | whisper | 11.13% | 1.17× | 256.65s | 2.23 GiB | 1.67 GiB | 베이스 Whisper medium |
| 15 | `whisper-large-v2` (`openai/whisper-large-v2`) | whisper | 11.93% | 0.71× | 422.12s | 3.96 GiB | 3.18 GiB | 베이스 Whisper large-v2 |
| 16 | `whisper-small` (`openai/whisper-small`) | whisper | 12.05% | 2.93× | 102.50s | 1.17 GiB | 0.66 GiB | 베이스 Whisper small |
| 17 | `whisper-large-v3-turbo-korean-imtak` (`imTak/whisper_large_v3_turbo_Korean2`) | whisper | 17.92% | 3.60× | 83.40s | 2.46 GiB | 1.81 GiB | Zeroth + Common Voice 17 파인튜닝 |

### 벤치마크 핵심 구현 노하우 (`bakeoff/bench_one.py`)
- **Whisper HF `pipeline()` 장문 행(hang) 우회**: `gfx803`에서 HuggingFace `pipeline(..., chunk_length_s=...)`가 장시간 오디오에서 멈추거나 극도로 느려지는 문제가 있어, `asr_pipeline.plan_chunks()`로 20초 무음 지점 청크를 만든 뒤 `model.generate(fp16, attn_implementation="eager", num_beams=1, do_sample=False, max_new_tokens=224)`를 직접 호출하고 `forced_decoder_ids = None`으로 초기화해 해결했습니다.
- **`nemotron-3.5-asr-streaming-0.6b` 디코딩 수정**: `transformers 5.25.0`의 `AutoModelForRNNT.generate()`는 원시 텐서가 아니라 `GenerateOutput`(`ModelOutput`) 객체를 반환하므로 `out.sequences if hasattr(out, "sequences") else out`으로 토큰 시퀀스를 추출해야 합니다(`use_kernels=False`로 커스텀 CUDA 커널 비활성화).
- **`SenseVoiceSmall` Python 3.12 호환**: `funasr`이 Python 3.12에서 제거된 표준 라이브러리 `distutils`를 import하므로 `from funasr import AutoModel` 직전에 `import setuptools`를 넣어 setuptools의 `distutils` 심을 활성화했습니다.

---

## 5. 빠른 설치, 실행 및 테스트

### 1) 수동 실행 (`asr/server/run.sh`)
사전 준비: `~/rocm10/rootfs` (ROCm 10.1 + PyTorch 2.14 rootfs), chroot 내부 venv(`fastapi`, `uvicorn`, `soundfile`, `qwen-asr`, `transformers`, `triton`), 로컬 모델 디렉토리(`TeamUNIVA/qwen3_asr_1.7b_ko`).

```bash
# 레포 체크아웃에서 직접 실행하거나 APP_DIR을 별도 런타임 디렉토리로 지정
APP_DIR=/path/to/korean-asr-runtime \
ASR_MODEL=/path/to/korean-asr-runtime/models/qwen3_asr_1.7b_ko \
ROOTFS=$HOME/rocm10/rootfs \
bash asr/server/run.sh
```

최초 실행 시 `$APP_DIR/token`이 없으면 `openssl rand -hex 32` (`chmod 600`)로 자동 생성됩니다.

```bash
# 헬스 체크
curl -s http://127.0.0.1:8787/health

# OpenAI 호환 전사 요청
curl -s http://127.0.0.1:8787/v1/audio/transcriptions \
  -H "Authorization: Bearer <TOKEN>" \
  -F "file=@sample.wav" \
  -F "language=ko" \
  -F "response_format=json"
```

### 2) User `systemd` 서비스 등록
```bash
install -Dm 0644 asr/systemd/korean-asr-api.service.template \
  ~/.config/systemd/user/korean-asr-api.service
# WorkingDirectory, ExecStart, StandardOutput/Error 및 필요 시 Environment= 경로 수정
systemctl --user daemon-reload
systemctl --user enable --now korean-asr-api.service
```

### 3) 단위 테스트 (`asr/server/test_pipeline.py`)
GPU/ROCm 없이 호스트 Python 환경에서 청킹·이분할·환각 루프 억제·WAV 라운드트립을 검증합니다:

```bash
pytest asr/server/test_pipeline.py
```

### 4) 17-모델 벤치마크 재현 (`asr/bakeoff/`)
평가용 16 kHz mono WAV(`rate_1.0.wav`)와 기준 전사문(`rate_1.0.txt`)을 작업 디렉토리에 둔 뒤 실행합니다:

```bash
# 단일 모델 실행 예시
BAKEOFF_DIR=/path/to/bakeoff APP_DIR=/path/to/korean-asr-runtime \
  python3 asr/bakeoff/run_bench.py run qwen3_asr_1.7b_ko

# 전체 모델 분리 실행 (종료 시 korean-asr-api.service 자동 복원)
systemd-run --user --unit=stt-bakeoff --description="8GB Korean STT Model Bakeoff" \
  --property=ExecStopPost="/usr/bin/systemctl --user start korean-asr-api.service" \
  /bin/bash -lc 'BAKEOFF_DIR=/path/to/bakeoff APP_DIR=/path/to/korean-asr-runtime exec bash /path/to/rocm-gfx803/asr/bakeoff/run_all_detached.sh'
```
