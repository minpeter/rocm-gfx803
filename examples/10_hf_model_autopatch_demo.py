#!/usr/bin/env python3
"""Example 10: 1-line HuggingFace / PyTorch Polaris (gfx803) Auto-Patch Demo.

Demonstrates ``gfx803_ops.auto_patch.optimize_model`` on a self-contained, realistic
Llama/Qwen-style Transformer (GQA + RoPE + SwiGLU + HuggingFace-style ``LlamaRMSNorm``
+ ``F.scaled_dot_product_attention`` + ``lm_head``) with zero external downloads.

Modes:
  --cpu-selftest   100% CPU-only end-to-end verification (quantization, RMSNorm fusion,
                   SDPA hook installation, state_dict parity, and forward cosine
                   similarity > 0.98). Safe when host GPU is unavailable/paused.
  (default)        Full Polaris (gfx803) GPU benchmark comparing FP16 baseline vs
                   1-line W4A16 + Wave64 FlashAttention-2 + Fused RMSNorm in VRAM,
                   logits cosine similarity, and autoregressive decode latency.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
from typing import Optional

# Allow running directly from repo root or examples/ with PYTHONPATH=torch or installed package.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TORCH_PKG_DIR = os.path.join(_REPO_ROOT, "torch")
if os.path.isdir(os.path.join(_TORCH_PKG_DIR, "gfx803_ops")) and _TORCH_PKG_DIR not in sys.path:
    sys.path.insert(0, _TORCH_PKG_DIR)

import torch
import torch.nn as nn
import torch.nn.functional as F

import gfx803_ops
from gfx803_ops._w4a16 import W4A16Linear
from gfx803_ops.auto_patch import FusedRMSNormWrapper, optimize_model


class LlamaRMSNorm(nn.Module):
    """HuggingFace-compatible Llama/Qwen RMSNorm (uses ``variance_epsilon``, no bias)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight.to(torch.float32) * hidden_states).to(input_dtype)


def _build_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: Optional[torch.device] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(positions, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return gfx803_ops.fused_rope(x, cos.to(x.dtype), sin.to(x.dtype))


class LlamaAttention(nn.Module):
    """Grouped-Query Attention (GQA) using ``F.scaled_dot_product_attention``."""

    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int) -> None:
        super().__init__()
        assert hidden_size % num_heads == 0
        assert num_heads % num_kv_heads == 0
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads

        self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=-2)
            v = torch.cat([past_kv[1], v], dim=-2)
        present_kv = (k, v)

        is_causal = (past_kv is None) and (seq_len > 1)
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=is_causal,
            enable_gqa=(self.num_kv_heads != self.num_heads),
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        return self.o_proj(attn_out), present_kv


class LlamaMLP(nn.Module):
    """SwiGLU Feed-Forward Network."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LlamaDecoderLayer(nn.Module):
    """Single pre-norm Llama/Qwen decoder block."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        num_kv_heads: int,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.input_layernorm = LlamaRMSNorm(hidden_size, eps=rms_norm_eps)
        self.self_attn = LlamaAttention(hidden_size, num_heads, num_kv_heads)
        self.post_attention_layernorm = LlamaRMSNorm(hidden_size, eps=rms_norm_eps)
        self.mlp = LlamaMLP(hidden_size, intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        residual = x
        attn_out, present_kv = self.self_attn(self.input_layernorm(x), cos, sin, past_kv=past_kv)
        x = residual + attn_out
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, present_kv


class MiniLlamaModel(nn.Module):
    """Inner transformer stack matching HuggingFace ``LlamaModel`` attribute layout."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        intermediate_size: int,
        num_layers: int,
        num_heads: int,
        num_kv_heads: int,
        max_seq_len: int = 2048,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [
                LlamaDecoderLayer(
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    rms_norm_eps=rms_norm_eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = LlamaRMSNorm(hidden_size, eps=rms_norm_eps)

        head_dim = hidden_size // num_heads
        cos, sin = _build_rope_cache(max_seq_len, head_dim)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        x = self.embed_tokens(input_ids)
        seq_len = input_ids.shape[1]
        past_len = past_key_values[0][0].shape[-2] if past_key_values is not None else 0
        cos = self.rope_cos[past_len : past_len + seq_len].unsqueeze(0).unsqueeze(0)
        sin = self.rope_sin[past_len : past_len + seq_len].unsqueeze(0).unsqueeze(0)

        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            layer_past = past_key_values[idx] if past_key_values is not None else None
            x, present_kv = layer(x, cos, sin, past_kv=layer_past)
            new_kvs.append(present_kv)
        return self.norm(x), new_kvs


class MiniLlamaForCausalLM(nn.Module):
    """Minimal HuggingFace-style ``LlamaForCausalLM`` (no external downloads required)."""

    def __init__(
        self,
        vocab_size: int = 2048,
        hidden_size: int = 512,
        intermediate_size: int = 1536,
        num_layers: int = 4,
        num_heads: int = 8,
        num_kv_heads: int = 2,
        max_seq_len: int = 2048,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.model = MiniLlamaModel(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_layers=num_layers,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            max_seq_len=max_seq_len,
            rms_norm_eps=rms_norm_eps,
        )
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self._init_weights(num_layers)

    def _init_weights(self, num_layers: int) -> None:
        """Realistic Transformer init: unit-RMS residual stream + scaled output projections."""
        residual_scale = 0.02 / math.sqrt(2.0 * num_layers)
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                std = residual_scale if name.endswith(("o_proj", "down_proj")) else 0.02
                nn.init.normal_(mod.weight, mean=0.0, std=std)
            elif isinstance(mod, nn.Embedding):
                # Keep unit-RMS residual stream (matching pretrained LLM hidden state scale ~1.0).
                nn.init.normal_(mod.weight, mean=0.0, std=1.0)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        hidden, new_kvs = self.model(input_ids, past_key_values=past_key_values)
        return self.lm_head(hidden), new_kvs


def _cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item()


def run_cpu_selftest(quantize: str = "w4a16", group_size: int = 128) -> None:
    """100% CPU-only end-to-end verification of 1-line ``optimize_model``."""
    torch.manual_seed(42)
    orig_sdpa = F.scaled_dot_product_attention

    print(f"=== HF Auto-Patch CPU Selftest (torch {torch.__version__}, CPU-only) ===")
    vocab_size = 2048
    base_model = MiniLlamaForCausalLM(
        vocab_size=vocab_size,
        hidden_size=512,
        intermediate_size=1536,
        num_layers=4,
        num_heads=8,
        num_kv_heads=2,
    ).eval()

    input_ids = torch.randint(0, vocab_size, (2, 16))
    with torch.no_grad():
        ref_logits, _ = base_model(input_ids)

    opt_model = copy.deepcopy(base_model).eval()

    try:
        # 1-line Polaris Auto-Patch!
        opt_model, report = optimize_model(opt_model, quantize=quantize, group_size=group_size)
        print(report.summary())

        with torch.no_grad():
            opt_logits, _ = opt_model(input_ids)

        assert torch.isfinite(opt_logits).all(), "Optimized model produced NaN/Inf logits!"
        cos_sim = _cosine_similarity(ref_logits, opt_logits)
        max_abs_diff = (ref_logits - opt_logits).abs().max().item()
        print(f"\n  Forward parity : cos_sim={cos_sim:.6f}, max_abs_diff={max_abs_diff:.5f}")

        # Verify expected structural mutations
        assert report.linear_layers_quantized == 28, f"Expected 28 quantized linears, got {report.linear_layers_quantized}"
        assert report.linear_layers_skipped == 1, f"Expected 1 skipped linear (lm_head), got {report.linear_layers_skipped}"
        assert report.skipped_names == ["lm_head"], f"Unexpected skipped names: {report.skipped_names}"
        assert report.norm_layers_fused == 9, f"Expected 9 fused RMSNorms, got {report.norm_layers_fused}"
        assert report.sdpa_installed is True
        assert isinstance(opt_model.lm_head, nn.Linear), "lm_head must remain nn.Linear"
        assert isinstance(opt_model.model.layers[0].self_attn.q_proj, W4A16Linear)
        assert isinstance(opt_model.model.layers[0].input_layernorm, FusedRMSNormWrapper)
        assert isinstance(opt_model.model.norm, FusedRMSNormWrapper)
        assert report.compression_ratio > 2.5, f"Unexpected compression ratio: {report.compression_ratio:.2f}x"
        assert cos_sim > 0.98, f"Logits cosine similarity {cos_sim:.6f} fell below 0.98 threshold!"

        # Also verify autoregressive KV-cache decode step works cleanly after optimization
        next_token = opt_logits[:, -1:, :].argmax(dim=-1)
        with torch.no_grad():
            _, kvs = opt_model(input_ids)
            decode_logits, _ = opt_model(next_token, past_key_values=kvs)
        assert decode_logits.shape == (2, 1, vocab_size)
        assert torch.isfinite(decode_logits).all()

        print("[PASS] 10_hf_model_autopatch_demo (--cpu-selftest)")
    finally:
        F.scaled_dot_product_attention = orig_sdpa


def run_gpu_benchmark(
    quantize: str = "w4a16",
    group_size: int = 128,
    num_layers: int = 4,
    hidden_size: int = 2048,
    intermediate_size: int = 5632,
    prompt_len: int = 256,
    decode_steps: int = 32,
    warmup: int = 5,
) -> None:
    """Polaris (gfx803) GPU benchmark: FP16 baseline vs 1-line Auto-Patched W4A16 + FlashAttn-2."""
    if not torch.cuda.is_available():
        print("CUDA/ROCm GPU not available. Re-run with --cpu-selftest for CPU verification.")
        sys.exit(1)

    torch.manual_seed(42)
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== HF Auto-Patch GPU Benchmark ({gpu_name}, torch {torch.__version__}) ===")

    vocab_size = 4096
    num_heads = hidden_size // 128
    num_kv_heads = max(1, num_heads // 4)

    # 1. Build FP16 baseline model on GPU
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    base_model = (
        MiniLlamaForCausalLM(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_layers=num_layers,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            max_seq_len=prompt_len + decode_steps + 16,
        )
        .half()
        .to(device)
        .eval()
    )
    torch.cuda.synchronize()
    fp16_vram_mb = torch.cuda.memory_allocated(device) / (1024.0**2)

    prompt_ids = torch.randint(0, vocab_size, (1, prompt_len), device=device)
    decode_token = torch.randint(0, vocab_size, (1, 1), device=device)

    with torch.no_grad():
        ref_logits, ref_kvs = base_model(prompt_ids)
        for _ in range(warmup):
            base_model(decode_token, past_key_values=ref_kvs)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(decode_steps):
            base_model(decode_token, past_key_values=ref_kvs)
        torch.cuda.synchronize()
        fp16_decode_ms = (time.perf_counter() - t0) * 1000.0 / decode_steps

    # Keep CPU copy of reference logits, free FP16 GPU model before measuring W4A16 VRAM
    ref_logits_cpu = ref_logits.float().cpu()
    del ref_logits, ref_kvs

    # 2. Apply 1-line optimize_model (W4A16 + Fused RMSNorm + Wave64 FlashAttention-2)
    opt_model, report = optimize_model(base_model, quantize=quantize, group_size=group_size)
    del base_model
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    opt_vram_mb = torch.cuda.memory_allocated(device) / (1024.0**2)

    print("\n" + report.summary())

    with torch.no_grad():
        opt_logits, opt_kvs = opt_model(prompt_ids)
        for _ in range(warmup):
            opt_model(decode_token, past_key_values=opt_kvs)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(decode_steps):
            opt_model(decode_token, past_key_values=opt_kvs)
        torch.cuda.synchronize()
        opt_decode_ms = (time.perf_counter() - t0) * 1000.0 / decode_steps

    cos_sim = _cosine_similarity(ref_logits_cpu, opt_logits.float().cpu())
    assert torch.isfinite(opt_logits).all(), "Optimized GPU model produced NaN/Inf logits!"
    assert cos_sim > 0.98, f"GPU logits cosine similarity {cos_sim:.6f} < 0.98!"

    speedup = fp16_decode_ms / max(opt_decode_ms, 1e-6)
    vram_ratio = fp16_vram_mb / max(opt_vram_mb, 1e-6)

    print("\n--- GPU Benchmark Results ---")
    print(f"  Model VRAM (allocated): {fp16_vram_mb:7.2f} MB -> {opt_vram_mb:7.2f} MB ({vram_ratio:.2f}x smaller)")
    print(f"  Decode latency (1 tok): {fp16_decode_ms:7.3f} ms -> {opt_decode_ms:7.3f} ms ({speedup:.2f}x)")
    print(f"  Decode throughput     : {1000.0/fp16_decode_ms:7.1f} tok/s -> {1000.0/opt_decode_ms:7.1f} tok/s")
    print(f"  Logits cosine sim     : {cos_sim:.6f}")
    print("\n[PASS] 10_hf_model_autopatch_demo (GPU)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="1-line HuggingFace / PyTorch Polaris (gfx803) Auto-Patch Demo."
    )
    parser.add_argument(
        "--cpu-selftest",
        action="store_true",
        help="Run 100% CPU-only end-to-end verification (no GPU required).",
    )
    parser.add_argument(
        "--quantize",
        type=str,
        default="w4a16",
        choices=("w4a16", "w4a16_asym", "none"),
        help="Quantization mode (default: w4a16).",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=128,
        choices=(32, 64, 128),
        help="W4A16 quantization group size (default: 128).",
    )
    parser.add_argument("--layers", type=int, default=4, help="Decoder layers for GPU benchmark (default: 4).")
    parser.add_argument(
        "--hidden-size", type=int, default=2048, help="Hidden dimension for GPU benchmark (default: 2048)."
    )
    parser.add_argument(
        "--intermediate-size", type=int, default=5632, help="FFN intermediate dim for GPU benchmark (default: 5632)."
    )
    args = parser.parse_args()

    if args.cpu_selftest:
        run_cpu_selftest(quantize=args.quantize, group_size=args.group_size)
    else:
        run_gpu_benchmark(
            quantize=args.quantize,
            group_size=args.group_size,
            num_layers=args.layers,
            hidden_size=args.hidden_size,
            intermediate_size=args.intermediate_size,
        )


if __name__ == "__main__":
    main()
