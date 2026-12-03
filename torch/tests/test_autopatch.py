"""CPU-only unit tests for gfx803_ops.auto_patch (1-line HF / PyTorch Auto-Patcher)."""

from __future__ import annotations

import copy
import functools
import math
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

import gfx803_ops
from gfx803_ops._w4a16 import W4A16Linear
from gfx803_ops.auto_patch import FusedRMSNormWrapper, OptimizationReport, optimize_model


class LlamaRMSNorm(nn.Module):
    """Minimal HuggingFace-style LlamaRMSNorm (uses ``variance_epsilon``, no bias)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_f32 = x.to(torch.float32)
        var = x_f32.pow(2).mean(-1, keepdim=True)
        return (self.weight.to(torch.float32) * (x_f32 * torch.rsqrt(var + self.variance_epsilon))).to(dtype)


class BiasedRMSNorm(nn.Module):
    """Custom RMSNorm with a bias term that must NOT be replaced by bias-free fused_rms_norm."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        out = x_f32 * torch.rsqrt(x_f32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * self.weight.float() + self.bias.float()).to(x.dtype)


class MiniGQAAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads

        self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=(self.num_kv_heads != self.num_heads)
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        return self.o_proj(out)


class MiniSwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MiniDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int, num_kv_heads: int) -> None:
        super().__init__()
        self.input_layernorm = LlamaRMSNorm(hidden_size, eps=1e-6)
        self.self_attn = MiniGQAAttention(hidden_size, num_heads, num_kv_heads)
        self.post_attention_layernorm = LlamaRMSNorm(hidden_size, eps=1e-6)
        self.mlp = MiniSwiGLUMLP(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class MiniTransformerLM(nn.Module):
    """2-layer Llama-style Transformer with GQA, SwiGLU, LlamaRMSNorm, and lm_head."""

    def __init__(
        self,
        vocab_size: int = 512,
        hidden_size: int = 256,
        intermediate_size: int = 768,
        num_layers: int = 2,
        num_heads: int = 8,
        num_kv_heads: int = 2,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [
                MiniDecoderLayer(hidden_size, intermediate_size, num_heads, num_kv_heads)
                for _ in range(num_layers)
            ]
        )
        self.norm = LlamaRMSNorm(hidden_size, eps=1e-6)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        residual_scale = 0.02 / math.sqrt(2.0 * num_layers)
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                std = residual_scale if name.endswith(("o_proj", "down_proj")) else 0.02
                nn.init.normal_(mod.weight, mean=0.0, std=std)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=1.0)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.norm(x))


class TestAutoPatch(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_sdpa = F.scaled_dot_product_attention
        torch.manual_seed(0)

    def tearDown(self) -> None:
        F.scaled_dot_product_attention = self._saved_sdpa

    def test_quantize_modes_w4a16_asym_and_none(self) -> None:
        """Verify quantize='w4a16', 'w4a16_asym', and 'none' behaviors and report metrics."""
        base = nn.Sequential(
            nn.Linear(256, 512, bias=True),
            nn.ReLU(),
            nn.Linear(512, 256, bias=False),
        )

        # 1. Symmetric W4A16
        m_sym, r_sym = optimize_model(
            copy.deepcopy(base),
            quantize="w4a16",
            group_size=128,
            install_sdpa=False,
        )
        self.assertIsInstance(r_sym, OptimizationReport)
        self.assertEqual(r_sym.quantize_mode, "w4a16")
        self.assertEqual(r_sym.group_size, 128)
        self.assertEqual(r_sym.linear_layers_quantized, 2)
        self.assertEqual(r_sym.linear_layers_skipped, 0)
        self.assertIsInstance(m_sym[0], W4A16Linear)
        self.assertIsInstance(m_sym[2], W4A16Linear)
        self.assertTrue(m_sym[0].symmetric)
        self.assertIsNone(m_sym[0].zeros)
        self.assertIsNotNone(m_sym[0].bias)
        self.assertIsNone(m_sym[2].bias)
        self.assertGreater(r_sym.compression_ratio, 3.8)
        self.assertIn("2 quantized / 0 skipped", r_sym.summary())

        # 2. Asymmetric W4A16
        m_asym, r_asym = optimize_model(
            copy.deepcopy(base),
            quantize="w4a16_asym",
            group_size=64,
            install_sdpa=False,
        )
        self.assertEqual(r_asym.quantize_mode, "w4a16_asym")
        self.assertEqual(r_asym.group_size, 64)
        self.assertEqual(r_asym.linear_layers_quantized, 2)
        self.assertIsInstance(m_asym[0], W4A16Linear)
        self.assertFalse(m_asym[0].symmetric)
        self.assertIsNotNone(m_asym[0].zeros)
        self.assertEqual(m_asym[0].zeros.shape, (512, 256 // 64))
        self.assertGreater(r_asym.compression_ratio, 3.4)
        self.assertLess(r_asym.compression_ratio, r_sym.compression_ratio)

        # 3. quantize='none'
        m_none, r_none = optimize_model(
            copy.deepcopy(base),
            quantize="none",
            install_sdpa=False,
        )
        self.assertEqual(r_none.quantize_mode, "none")
        self.assertEqual(r_none.linear_layers_quantized, 0)
        self.assertEqual(r_none.linear_layers_skipped, 0)
        self.assertEqual(r_none.skipped_names, [])
        self.assertIsInstance(m_none[0], nn.Linear)
        self.assertIsInstance(m_none[2], nn.Linear)
        self.assertAlmostEqual(r_none.fp16_weight_mb, r_none.optimized_weight_mb, places=6)
        self.assertAlmostEqual(r_none.compression_ratio, 1.0, places=6)

    def test_skip_modules_and_incompatible_dimensions(self) -> None:
        """Verify skip_modules (leaf + dotted path) and incompatible K dimensions are safely skipped."""

        class MixedModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.ok_proj = nn.Linear(256, 256)
                self.small_proj = nn.Linear(128, 256)        # K < min_quant_features (256)
                self.odd_k_proj = nn.Linear(300, 256)        # 300 % 128 != 0
                self.sub = nn.Module()
                self.sub.keep_me = nn.Linear(256, 256)       # skipped via dotted path
                self.lm_head = nn.Linear(256, 1000)          # skipped via default leaf name

        model = MixedModel()
        opt, report = optimize_model(
            model,
            quantize="w4a16",
            group_size=128,
            min_quant_features=256,
            skip_modules=("lm_head", "sub.keep_me"),
            install_sdpa=False,
        )

        self.assertIsInstance(opt.ok_proj, W4A16Linear)
        self.assertIsInstance(opt.small_proj, nn.Linear)
        self.assertIsInstance(opt.odd_k_proj, nn.Linear)
        self.assertIsInstance(opt.sub.keep_me, nn.Linear)
        self.assertIsInstance(opt.lm_head, nn.Linear)

        self.assertEqual(report.linear_layers_quantized, 1)
        self.assertEqual(report.linear_layers_skipped, 4)
        self.assertEqual(
            set(report.skipped_names),
            {"small_proj", "odd_k_proj", "sub.keep_me", "lm_head"},
        )

    def test_rmsnorm_fusion_parity_and_state_dict(self) -> None:
        """Verify LlamaRMSNorm (variance_epsilon) and nn.RMSNorm (eps) fusion, parity, and state_dict keys."""

        class NormContainer(nn.Module):
            def __init__(self, dim: int = 128) -> None:
                super().__init__()
                self.hf_norm = LlamaRMSNorm(dim, eps=1e-5)
                self.pt_norm = nn.RMSNorm(dim, eps=1e-6)
                self.pt_norm_default_eps = nn.RMSNorm(dim, eps=None)
                self.pt_norm_no_affine = nn.RMSNorm(dim, eps=1e-6, elementwise_affine=False)
                self.biased_norm = BiasedRMSNorm(dim, eps=1e-6)
                self.layer_norm = nn.LayerNorm(dim)

                with torch.no_grad():
                    self.hf_norm.weight.copy_(torch.randn(dim))
                    self.pt_norm.weight.copy_(torch.randn(dim))
                    self.pt_norm_default_eps.weight.copy_(torch.randn(dim))

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
                return (
                    self.hf_norm(x),
                    self.pt_norm(x),
                    self.pt_norm_default_eps(x),
                    self.pt_norm_no_affine(x),
                    self.biased_norm(x),
                    self.layer_norm(x),
                )

        ref = NormContainer(dim=128).eval()
        orig_state_keys = list(ref.state_dict().keys())
        orig_state_copy = {k: v.clone() for k, v in ref.state_dict().items()}

        x = torch.randn(3, 12, 128, dtype=torch.float32)
        with torch.no_grad():
            ref_outs = ref(x)

        opt = copy.deepcopy(ref).eval()
        opt, report = optimize_model(opt, quantize="none", fuse_norms=True, install_sdpa=False)

        self.assertEqual(report.norm_layers_fused, 4)
        self.assertIsInstance(opt.hf_norm, FusedRMSNormWrapper)
        self.assertIsInstance(opt.pt_norm, FusedRMSNormWrapper)
        self.assertIsInstance(opt.pt_norm_default_eps, FusedRMSNormWrapper)
        self.assertIsInstance(opt.pt_norm_no_affine, FusedRMSNormWrapper)
        self.assertIsInstance(opt.biased_norm, BiasedRMSNorm)
        self.assertIsInstance(opt.layer_norm, nn.LayerNorm)

        # state_dict keys and load_state_dict compatibility must be preserved exactly
        self.assertEqual(list(opt.state_dict().keys()), orig_state_keys)
        opt.load_state_dict(orig_state_copy, strict=True)

        with torch.no_grad():
            opt_outs = opt(x)

        for idx, (r_out, o_out) in enumerate(zip(ref_outs, opt_outs)):
            max_err = (r_out - o_out).abs().max().item()
            self.assertLess(max_err, 1e-5, f"Norm output {idx} max_err={max_err} >= 1e-5")

    def test_fuse_norms_disabled(self) -> None:
        model = nn.Sequential(LlamaRMSNorm(64), nn.RMSNorm(64))
        opt, report = optimize_model(model, quantize="none", fuse_norms=False, install_sdpa=False)
        self.assertEqual(report.norm_layers_fused, 0)
        self.assertIsInstance(opt[0], LlamaRMSNorm)
        self.assertIsInstance(opt[1], nn.RMSNorm)

    def test_end_to_end_transformer_cosine_similarity(self) -> None:
        """Verify > 0.98 output cosine similarity on a 2-layer GQA + SwiGLU Transformer."""
        for mode in ("w4a16", "w4a16_asym"):
            with self.subTest(quantize=mode):
                torch.manual_seed(123)
                base = MiniTransformerLM(
                    vocab_size=512,
                    hidden_size=256,
                    intermediate_size=768,
                    num_layers=2,
                    num_heads=8,
                    num_kv_heads=2,
                ).eval()
                input_ids = torch.randint(0, 512, (2, 16))
                with torch.no_grad():
                    ref_logits = base(input_ids)

                opt = copy.deepcopy(base).eval()
                opt, report = optimize_model(
                    opt,
                    quantize=mode,
                    group_size=128,
                    fuse_norms=True,
                    install_sdpa=True,
                )

                # 2 layers * 7 linears = 14 quantized; lm_head skipped = 1; 2*2 + 1 = 5 norms fused
                self.assertEqual(report.linear_layers_quantized, 14)
                self.assertEqual(report.linear_layers_skipped, 1)
                self.assertEqual(report.skipped_names, ["lm_head"])
                self.assertEqual(report.norm_layers_fused, 5)
                self.assertTrue(report.sdpa_installed)
                self.assertIsInstance(opt.lm_head, nn.Linear)
                self.assertIsInstance(opt.layers[0].self_attn.q_proj, W4A16Linear)
                self.assertIsInstance(opt.layers[0].input_layernorm, FusedRMSNormWrapper)
                self.assertIsInstance(opt.norm, FusedRMSNormWrapper)

                with torch.no_grad():
                    opt_logits = opt(input_ids)

                self.assertTrue(torch.isfinite(opt_logits).all())
                cos_sim = F.cosine_similarity(
                    ref_logits.float().reshape(1, -1),
                    opt_logits.float().reshape(1, -1),
                ).item()
                self.assertGreater(cos_sim, 0.98, f"mode={mode}: cos_sim={cos_sim:.6f} <= 0.98")

    def test_install_sdpa_flag_and_half_option(self) -> None:
        """Verify install_sdpa=False leaves F.scaled_dot_product_attention intact and True patches it."""
        sentinel = F.scaled_dot_product_attention
        tiny = nn.Linear(64, 64)

        _, r_off = optimize_model(copy.deepcopy(tiny), quantize="none", install_sdpa=False)
        self.assertFalse(r_off.sdpa_installed)
        self.assertIs(F.scaled_dot_product_attention, sentinel)
        self.assertIn("Unchanged", r_off.summary())

        _, r_on_half = optimize_model(copy.deepcopy(tiny), quantize="none", install_sdpa=True, sdpa_half=True)
        self.assertTrue(r_on_half.sdpa_installed)
        self.assertIsInstance(F.scaled_dot_product_attention, functools.partial)
        self.assertIs(F.scaled_dot_product_attention.func, gfx803_ops.chunked_sdpa)
        self.assertEqual(F.scaled_dot_product_attention.keywords, {"half": True})
        self.assertIn("FlashAttention-2", r_on_half.summary())

        _, r_on_fp32 = optimize_model(copy.deepcopy(tiny), quantize="none", install_sdpa=True, sdpa_half=False)
        self.assertTrue(r_on_fp32.sdpa_installed)
        self.assertEqual(F.scaled_dot_product_attention.keywords, {"half": False})

    def test_idempotency_and_edge_cases(self) -> None:
        """Verify second call is a clean no-op, root-module works, and invalid args raise."""
        # Idempotency
        model = MiniTransformerLM(num_layers=1, hidden_size=256, intermediate_size=512, vocab_size=256)
        opt, r1 = optimize_model(model, quantize="w4a16", group_size=128, install_sdpa=False)
        self.assertEqual(r1.linear_layers_quantized, 7)
        self.assertEqual(r1.norm_layers_fused, 3)

        opt2, r2 = optimize_model(opt, quantize="w4a16", group_size=128, install_sdpa=False)
        self.assertIs(opt2, opt)
        self.assertEqual(r2.linear_layers_quantized, 0)
        self.assertEqual(r2.norm_layers_fused, 0)
        self.assertAlmostEqual(r2.compression_ratio, 1.0, places=6)

        # Root nn.Linear directly
        root_lin = nn.Linear(256, 128)
        q_root, r_root = optimize_model(root_lin, quantize="w4a16", group_size=128, install_sdpa=False)
        self.assertIsInstance(q_root, W4A16Linear)
        self.assertEqual(r_root.linear_layers_quantized, 1)

        # Validation errors
        with self.assertRaises(ValueError):
            optimize_model(nn.Linear(256, 256), quantize="int8", install_sdpa=False)
        with self.assertRaises(ValueError):
            optimize_model(nn.Linear(256, 256), quantize="w4a16", group_size=96, install_sdpa=False)
        with self.assertRaises(ValueError):
            optimize_model(nn.Linear(256, 256), min_quant_features=-1, install_sdpa=False)
        with self.assertRaises(TypeError):
            optimize_model("not_a_module", install_sdpa=False)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
