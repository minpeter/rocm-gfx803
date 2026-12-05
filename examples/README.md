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
| [`08_w4a16_int4_llm_bench.py`](08_w4a16_int4_llm_bench.py) | Wave64 **W4A16 INT4** packed GEMV (`M=1` LLM decode) & **7B-class VRAM compression** (`libgfx803_w4a16.so`, 10 zero-spill kernels, `group_size=128`) | **`2.28×`** FFN Down (`0.485→0.213 ms`, **`109.5 GB/s`**), **`1.83×`** FFN Up (`90.1 GB/s`), **`1.49×`** Attn (`68.8 GB/s`), **`3.88×`** weight VRAM (`213.9→55.2 MB`), `cos > 0.9999` | ABI-independent `ctypes` (`libgfx803_w4a16.so`, identical native HIP kernel path) |
| [`09_flash_decoding_bench.py`](09_flash_decoding_bench.py) | **Split-KV FlashDecoding** (`Sq=1, Skv=512..8192`) & **`D=64`/`D=128` FP16 SDPA prefill** (`libgfx803_flash_attn.so`, 34 zero-spill kernels) | **GQA `32/8×128 Skv=8192`:** **`0.357 ms`** (**`19.64×`** vs Math `7.007 ms`, **`16.84×`** vs FA2, `94.0 GB/s`, `64 MiB`, `err 2.16e-05`); **MHA `8/8×64 Skv=8192`:** **`0.237 ms`** (**`26.76×`** vs FA2); **Prefill `L=8192`:** `D=64` causal **`35.05 ms`** (`1.96 TF`, **`8.70×`** vs Math), full **`63.58 ms`** (`2.16 TF`); `D=128` causal **`83.91 ms`** (`1.64 TF`, `120 MiB`) | ABI-independent `ctypes` (`libgfx803_flash_attn.so`, identical native HIP kernel path) |
| [`10_hf_model_autopatch_demo.py`](10_hf_model_autopatch_demo.py) | **1-line `gfx803_ops.optimize_model()`** auto-accelerator (W4A16 Linear + zero-JIT native HIP `fused_rms_norm` + FlashAttn-2 on 4-layer `H=2048` Llama/Qwen GQA+SwiGLU Transformer) | **`1.93×` decode** (`5.970→3.096 ms/tok`, **`167.5→323.0 tok/s`**), **`2.44×` VRAM** (`376.1→154.3 MB`, weights `3.11×`), **`cos_sim=0.994544`**, 28 linears quantized + 9 RMSNorms fused, 0 VM faults | ABI-independent `ctypes` (`libgfx803_w4a16.so` + `libgfx803_fused_ops.so` + `libgfx803_flash_attn.so`) |

### Live Proof — `07_diffusers_sd_e2e.py` on Radeon RX 570 (`PyTorch 2.15.0+gfx803`)

![512x512 Stable Diffusion output generated live on RX 570 using PyTorch 2.15.0+gfx803 and clean-room SGEMM shim](../assets/sd215-rx570-proof.png)
