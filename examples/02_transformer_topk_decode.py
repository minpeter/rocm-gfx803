#!/usr/bin/env python3
"""Example 02: Autoregressive Transformer decoder with RMSNorm, KV-cache, chunked SDPA, and torch.topk sampling.

Exercises the exact LLM decode pipeline — including small-tensor torch.topk sampling which
triggers a page-0 GPU VM fault on unpatched ROCm 10.1 / PyTorch 2.14 (Schaka PR #8), fixed
automatically here via gfx803_ops (PyTorch 2.14) or natively in C++ (PyTorch 2.15.0+gfx803).
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import gfx803_ops

    HAS_GFX803_OPS = True
except ImportError:
    HAS_GFX803_OPS = False


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int = 512, n_heads: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.w_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)
        self.w_up = nn.Linear(d_model, d_model * 2, bias=False)
        self.w_down = nn.Linear(d_model * 2, d_model, bias=False)
        self.norm1_w = nn.Parameter(torch.ones(d_model))
        self.norm2_w = nn.Parameter(torch.ones(d_model))

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq, _ = x.shape
        h = F.rms_norm(x, (self.d_model,), self.norm1_w)
        qkv = self.w_qkv(h).view(bsz, seq, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        if HAS_GFX803_OPS:
            attn = gfx803_ops.chunked_sdpa(q, k, v)
        else:
            attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq, self.d_model)
        x = x + self.w_o(attn)
        h2 = F.rms_norm(x, (self.d_model,), self.norm2_w)
        x = x + self.w_down(F.silu(self.w_up(h2)))
        return x, (k, v)


@torch.no_grad()
def main() -> None:
    assert torch.cuda.is_available(), "No ROCm/HIP GPU available"
    torch.manual_seed(7)
    device = torch.device("cuda")
    dtype = torch.float16

    vocab_size = 4096
    d_model = 512
    n_layers = 4
    embed = nn.Embedding(vocab_size, d_model).to(device=device, dtype=dtype)
    layers = nn.ModuleList([TransformerBlock(d_model=d_model, n_heads=8) for _ in range(n_layers)]).to(
        device=device, dtype=dtype
    )
    lm_head = nn.Linear(d_model, vocab_size, bias=False).to(device=device, dtype=dtype)

    # First verify the exact small-tensor top-k crash case (Schaka #8: [2, 4], k=2)
    probe = torch.randn(2, 4, device=device)
    vals, idxs = torch.topk(probe, 2, dim=-1)
    assert torch.equal(vals.cpu(), torch.topk(probe.cpu(), 2, dim=-1).values)

    # Prefill 128 prompt tokens
    prompt = torch.randint(0, vocab_size, (1, 128), device=device)
    x = embed(prompt)
    caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_layers
    for i, layer in enumerate(layers):
        x, caches[i] = layer(x, None)

    # Autoregressive decode 64 tokens with top-k=40 sampling
    next_tok = torch.argmax(lm_head(x[:, -1:, :]), dim=-1)
    generated = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _ in range(64):
        h = embed(next_tok)
        for i, layer in enumerate(layers):
            h, caches[i] = layer(h, caches[i])
        logits = lm_head(h[:, -1, :]).float()
        top_vals, top_idx = torch.topk(logits, k=40, dim=-1)
        probs = F.softmax(top_vals, dim=-1)
        choice = torch.multinomial(probs, num_samples=1)
        next_tok = top_idx.gather(-1, choice)
        generated.append(int(next_tok.item()))

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    assert len(generated) == 64 and all(0 <= t < vocab_size for t in generated)

    print(f"Device:       {torch.cuda.get_device_name(0)} (torch {torch.__version__})")
    print(f"Attention:    {'gfx803_ops.chunked_sdpa' if HAS_GFX803_OPS else 'F.scaled_dot_product_attention'}")
    print(f"Decode:       4-layer d=512 FP16, 128 prefill + 64 top-k(40) tokens in {dt*1000:.1f} ms ({64/dt:.1f} tok/s)")
    print(f"Sample IDs:   {generated[:8]} ...")
    print("[PASS] 02_transformer_topk_decode")


if __name__ == "__main__":
    main()
