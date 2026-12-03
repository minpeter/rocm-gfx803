# Live Runnable `gfx803` GPU Examples

Ten self-contained end-to-end workloads covering **FP16 AMP training**, **Transformer KV-cache + `torch.topk` decoding**, **W8A8 INT8 quantized linear (`torch._int_mm`)**, **custom Triton Wave64 fused kernels**, **ONNX Runtime `MIGraphXExecutionProvider` inference**, **host/GPU stress stability**, **`diffusers` Stable Diffusion E2E**, **Wave64 W4A16 INT4 packed GEMV**, **Split-KV FlashDecoding (`Sq=1, Skv=8192`)**, and **1-line HuggingFace `optimize_model()` auto-patching** — verified on a single **AMD Radeon RX 570 8 GiB** with **zero AMDGPU VM faults**.

## Run All 10 Examples

```bash
# Using the Rust CLI (Docker-free rootfs)
./cli/target/release/gfx803 examples --all

# Or inside Docker (with Native HIP FlashAttention-2 autoload)
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add=video --group-add=render \
  -e GFX803_SDPA_AUTOLOAD=1 \
  -v "$PWD/examples:/examples:ro" ghcr.io/minpeter/rocm-gfx803:latest \
  bash -c 'for f in /examples/*.py; do python "$f" || exit 1; done'
```

## Live Measured Results (Radeon RX 570 8 GiB, Linux `7.0.0-44-generic`, `0` AMDGPU VM faults)

| Example | Workload Exercised | Turnkey ROCm 10.1 (`PyTorch 2.14`) | `PyTorch 2.15.0+gfx803` (`GFX803_OPS_AUTOLOAD=0`) |
|---|---|---|---|
| [`01_cnn_amp_training.py`](01_cnn_amp_training.py) | 40-step Conv2d/ConvTranspose2d + GroupNorm + Wave64 LayerNorm + FP16 AMP + AdamW training | Loss `0.4177 → 0.0069` (**60.5×**), **`474.2 img/s`**, peak `15.8 MiB` VRAM | Loss `0.4177 → 0.0069` (**60.5×**), **`459.3 img/s`**, peak `15.8 MiB` VRAM |
| [`02_transformer_topk_decode.py`](02_transformer_topk_decode.py) | 4-layer `d=512` FP16 Transformer (RMSNorm, KV-cache, `chunked_sdpa`, `[2,4] k=2` & `k=40` `torch.topk` sampling) | **`92.6 tok/s`** (via `gfx803_ops` autoload `topk`), 0 VM faults | **`96.9 tok/s`** (**native C++ `torch.topk`**, no `gfx803_ops` needed), bit-identical IDs |
| [`03_int8_quantized_linear.py`](03_int8_quantized_linear.py) | W8A8 INT8 `(128×1024)@(1024×1024)` via rocBLAS `torch._int_mm` | Exact `int32` match vs CPU, cosine `0.999938`, **`1.51 TOPS`** (`0.18 ms`) | Exact `int32` match vs CPU, cosine `0.999938`, **`1.48 TOPS`** (`0.18 ms`) |
| [`04_triton_wave64_rmsnorm.py`](04_triton_wave64_rmsnorm.py) | Custom Triton `3.8.0` Wave64 fused Residual-Add + RMSNorm (`4096×1536` FP16) | **`177.8 GB/s`** (~79% peak DRAM BW, `0.212 ms`, `max_err=3.91e-03`) | *(Triton lives in `/opt/venv` with ROCm 10.1)* |
| [`05_onnx_migraphx_pipeline.py`](05_onnx_migraphx_pipeline.py) | Zero-extra-deps ONNX 2-layer MLP → `MIGraphXExecutionProvider` + ORT profile audit | **`0.370 ms/batch`**, `51` MIGraphX GPU nodes (0 CPU fallback), `max_err=1.22e-06` | *(ORT `1.29.0` + MIGraphX `2.18.0` in `/opt/venv`)* |
| [`06_stress_stability_suite.py`](06_stress_stability_suite.py) | 200× H2D/D2H (`4 KiB..16 MiB`, `GPU_PINNED_MIN_XFER_SIZE=0`) + 60× mixed FP32/FP16/INT8 GEMM switch + `seq_len=8192` FP16 SDPA + 50× random `torch.topk` fuzzing | **ALL PASS**, `seq=8192` in `555.8 ms` (`610 MiB` peak), **0 VM faults** | **ALL PASS**, `seq=8192` in **`525.0 ms`** (`642 MiB` peak), **0 VM faults** |
| [`07_diffusers_sd_e2e.py`](07_diffusers_sd_e2e.py) | Real-world `diffusers` `StableDiffusionPipeline` (`segmind/tiny-sd`, 512×512, 15 steps FP16 UNet + FP32 VAE) | Compatible (`--model segmind/tiny-sd`) | **`13s` UNet (`1.08 it/s`)**, `26.16s` cold E2E, **`2.41 GiB` peak VRAM**, **0 VM faults** *(with clean-room SGEMM shim)* |
| [`08_w4a16_int4_llm_bench.py`](08_w4a16_int4_llm_bench.py) | Wave64 **W4A16 INT4** packed GEMV (`M=1` LLM decode) & **7B-class VRAM compression** benchmark (FP16 → INT4 weight packing + accuracy check) | Compatible (ROCm 10.1 + clean-room Wave64 GEMV / W4A16 kernel) | Compatible (`~3.8×` weight VRAM reduction vs FP16; fits 7B–8B weights in ~4.6 GiB on 8 GiB Polaris) |
| [`09_flash_decoding_bench.py`](09_flash_decoding_bench.py) | **Split-KV FlashDecoding** (`Sq=1, Skv=8192`) & **`D=128` FP16 SDPA** benchmark (`GFX803_SDPA_AUTOLOAD=1` vs Math SDPA VRAM & latency) | Compatible (`GFX803_SDPA_AUTOLOAD=1` native HIP Wave64 FlashAttn-2 / Split-KV) | Compatible (O(N) attention scratch vs `4.9 GiB` Math SDPA; `D=64` & `D=128` GQA decode + prefill) |
| [`10_hf_model_autopatch_demo.py`](10_hf_model_autopatch_demo.py) | **1-line `gfx803_ops.optimize_model()`** auto-accelerator (W4A16 Linear + zero-JIT native HIP `fused_rms_norm` + FlashAttn-2 on Llama/Qwen-style GQA+SwiGLU Transformer) | CPU selftest PASS (`cos_sim=0.999857`, `28` linear layers quantized, `lm_head` preserved, `9` RMSNorms fused) | Compatible (`--cpu-selftest` or GPU VRAM & decode benchmark) |

### Live Proof — `07_diffusers_sd_e2e.py` on Radeon RX 570 (`PyTorch 2.15.0+gfx803`)

![512x512 Stable Diffusion output generated live on RX 570 using PyTorch 2.15.0+gfx803 and clean-room SGEMM shim](../assets/sd215-rx570-proof.png)
