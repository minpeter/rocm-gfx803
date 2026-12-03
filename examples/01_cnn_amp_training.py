#!/usr/bin/env python3
"""Example 01: End-to-end CNN training with FP16 AMP, LayerNorm, Conv2d, and AdamW on gfx803.

Proves full forward + backward + optimizer convergence (not just inference) with zero NaN/Inf
and clean interleaved Conv2d/ConvTranspose2d + Wave64 LayerNorm execution.
"""

import time
import torch
import torch.nn as nn


class TinyResAutoencoder(nn.Module):
    def __init__(self, channels: int = 32) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, channels, 3, stride=2, padding=1),
            nn.GroupNorm(4, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels * 2, 3, stride=2, padding=1),
            nn.GroupNorm(8, channels * 2),
            nn.SiLU(),
        )
        self.head_norm = nn.LayerNorm(channels * 2)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(channels * 2, channels, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(channels, 3, 4, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc(x)
        # Exercise Wave64 LayerNorm on channel-last activation
        h = self.head_norm(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()
        return self.dec(h)


def main() -> None:
    assert torch.cuda.is_available(), "No ROCm/HIP GPU available"
    torch.manual_seed(42)
    device = torch.device("cuda")

    model = TinyResAutoencoder(channels=32).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = nn.MSELoss()

    # Deterministic structured synthetic images (batch=16, 3x64x64)
    grid = torch.linspace(-1.0, 1.0, 64, device=device)
    yy, xx = torch.meshgrid(grid, grid, indexing="ij")
    patterns = torch.stack(
        [
            torch.stack([torch.sin(3 * xx + i * 0.2), torch.cos(3 * yy - i * 0.2), xx * yy])
            for i in range(16)
        ]
    )

    losses = []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    for step in range(40):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            recon = model(patterns)
            loss = loss_fn(recon, patterns)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        val = loss.item()
        assert torch.isfinite(loss), f"Non-finite loss at step {step}: {val}"
        losses.append(val)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)

    print(f"Device:       {torch.cuda.get_device_name(0)} (torch {torch.__version__})")
    print(f"Steps:        40 (batch=16, 3x64x64, FP16 AMP + AdamW)")
    print(f"Loss:         {losses[0]:.4f} -> {losses[-1]:.4f} ({losses[0] / max(losses[-1], 1e-9):.1f}x reduction)")
    print(f"Throughput:   {40 * 16 / elapsed:.1f} img/s ({elapsed:.2f}s total, peak VRAM {peak_mib:.1f} MiB)")
    assert losses[-1] < losses[0] * 0.35, f"Training failed to converge: {losses[0]:.4f} -> {losses[-1]:.4f}"
    print("[PASS] 01_cnn_amp_training")


if __name__ == "__main__":
    main()
