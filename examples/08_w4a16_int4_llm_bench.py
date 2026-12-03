#!/usr/bin/env python3
"""Example 08: Polaris (gfx803) Wave64 W4A16 (INT4 packed weight, FP16 activation) Linear benchmark.

Demonstrates on-the-fly INT4 dequantization + v_mac_f32 GEMV/Linear on AMD Polaris (gfx803)
via `gfx803_ops._w4a16` (`W4A16Linear`, `quantize_w4a16`, `dequantize_w4a16`, `w4a16_linear`).

Modes:
  --cpu-selftest   100% CPU-only exact parity, edge-case, autograd fallback, and VRAM
                   compression verification (safe when host GPU is unavailable/paused).
  (default)        Full GPU parity check + 7B-class LLM decode benchmark comparing
                   FP16 nn.Linear vs native gfx803 W4A16Linear (4096->4096, 4096->11008, 11008->4096).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

# Allow running directly from repo root or examples/ with PYTHONPATH=torch or installed package.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TORCH_PKG_DIR = os.path.join(_REPO_ROOT, "torch")
if os.path.isdir(os.path.join(_TORCH_PKG_DIR, "gfx803_ops")) and _TORCH_PKG_DIR not in sys.path:
    sys.path.insert(0, _TORCH_PKG_DIR)

import torch
import torch.nn as nn
import torch.nn.functional as F

from gfx803_ops._w4a16 import (
    W4A16Linear,
    dequantize_w4a16,
    is_available as w4a16_native_available,
    library_path as w4a16_library_path,
    quantize_w4a16,
    w4a16_linear,
)


def _manual_dequant_ref(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor | None,
    group_size: int,
) -> torch.Tensor:
    """Independent scalar-nibble reference dequantizer to cross-check bit-packing."""
    n, k_words = qweight.shape
    k = k_words * 8
    raw = qweight.to(torch.int64) & 0xFFFFFFFF
    nibbles = [(raw >> (4 * i)) & 0xF for i in range(8)]
    q = torch.stack(nibbles, dim=-1).reshape(n, k // group_size, group_size).to(torch.float32)
    s = scales.to(torch.float32).unsqueeze(-1)
    z = 8.0 if zeros is None else zeros.to(torch.float32).unsqueeze(-1)
    return ((q - z) * s).reshape(n, k)


def _format_vram_table() -> tuple[float, float]:
    """Compute exact FP16 vs W4A16 weight storage and compression ratios for 7B-class layers."""
    layers = [
        ("Attn Q/K/V/O (4096 -> 4096)", 4096, 4096),
        ("FFN Gate/Up  (4096 -> 11008)", 4096, 11008),
        ("FFN Down     (11008 -> 4096)", 11008, 4096),
    ]
    group_size = 128
    tot_fp16 = 0
    tot_sym = 0
    tot_asym = 0

    print("\n--- 7B-Class Linear Layer VRAM Compression (group_size=128) ---")
    print(f"{'Layer':<30} {'FP16 (MB)':>10} {'W4 Sym (MB)':>12} {'Ratio':>8} {'W4 Asym (MB)':>13} {'Ratio':>8}")
    for name, k, n in layers:
        fp16_b = n * k * 2
        qw_b = n * (k // 8) * 4
        sc_b = n * (k // group_size) * 2
        sym_b = qw_b + sc_b
        asym_b = qw_b + 2 * sc_b
        tot_fp16 += fp16_b
        tot_sym += sym_b
        tot_asym += asym_b
        print(
            f"{name:<30} {fp16_b/1e6:>10.2f} {sym_b/1e6:>12.2f} {fp16_b/sym_b:>7.2f}x"
            f" {asym_b/1e6:>13.2f} {fp16_b/asym_b:>7.2f}x"
        )

    sym_ratio = tot_fp16 / tot_sym
    asym_ratio = tot_fp16 / tot_asym
    print(
        f"{'Combined 7B Projections':<30} {tot_fp16/1e6:>10.2f} {tot_sym/1e6:>12.2f} {sym_ratio:>7.2f}x"
        f" {tot_asym/1e6:>13.2f} {asym_ratio:>7.2f}x"
    )
    return sym_ratio, asym_ratio


def run_cpu_selftest() -> None:
    """100% CPU-only parity, edge-case, module conversion, and compression selftest."""
    torch.manual_seed(42)
    print(f"=== W4A16 CPU Selftest (torch {torch.__version__}, CPU-only) ===")

    # 1. Exhaustive group_size x symmetric x M x bias parity sweep
    n_out, k_in = 96, 256
    test_cases = 0
    max_linear_err_all = 0.0
    min_quant_cos_all = 1.0

    for group_size in (32, 64, 128):
        for symmetric in (True, False):
            w_fp32 = torch.randn(n_out, k_in, dtype=torch.float32) * (1.0 / (k_in**0.5))
            if not symmetric:
                # Add non-zero offset to exercise asymmetric zero-point handling
                w_fp32 = w_fp32 + 0.15

            qw, scales, zeros = quantize_w4a16(w_fp32, group_size=group_size, symmetric=symmetric)
            assert qw.shape == (n_out, k_in // 8) and qw.dtype == torch.int32 and qw.is_contiguous()
            assert scales.shape == (n_out, k_in // group_size) and scales.dtype == torch.float16
            if symmetric:
                assert zeros is None
            else:
                assert zeros is not None
                assert zeros.shape == (n_out, k_in // group_size) and zeros.dtype == torch.float16

            # Exact bit-level dequantization parity vs independent nibble reference
            w_deq_f32 = dequantize_w4a16(qw, scales, zeros, group_size=group_size, dtype=torch.float32)
            w_ref_f32 = _manual_dequant_ref(qw, scales, zeros, group_size=group_size)
            assert torch.equal(w_deq_f32, w_ref_f32), "dequantize_w4a16 mismatch vs manual nibble ref"

            # Quantization fidelity vs original FP32 weight
            w_cos = F.cosine_similarity(w_deq_f32.flatten(), w_fp32.flatten(), dim=0).item()
            min_quant_cos_all = min(min_quant_cos_all, w_cos)
            assert w_cos > 0.992, f"Unexpectedly low W4 weight cosine ({w_cos:.5f}) for gs={group_size}, sym={symmetric}"

            for m in (1, 2, 4, 8, 17):
                x_f16 = torch.randn(m, k_in, dtype=torch.float16)
                for use_bias in (False, True):
                    bias_f16 = torch.randn(n_out, dtype=torch.float16) * 0.1 if use_bias else None

                    y_w4 = w4a16_linear(x_f16, qw, scales, zeros=zeros, bias=bias_f16, group_size=group_size)
                    y_ref = F.linear(
                        x_f16.float(),
                        w_ref_f32,
                        bias_f16.float() if bias_f16 is not None else None,
                    ).to(torch.float16)

                    assert y_w4.shape == (m, n_out) and y_w4.dtype == torch.float16
                    err = (y_w4.float() - y_ref.float()).abs().max().item()
                    max_linear_err_all = max(max_linear_err_all, err)
                    assert err <= 1e-2, (
                        f"Linear parity failed: gs={group_size} sym={symmetric} M={m} "
                        f"bias={use_bias} max_err={err:.5f}"
                    )
                    test_cases += 1

    print(
        f"[OK] Parity sweep: {test_cases} configs (gs in {{32,64,128}}, sym/asym, M in {{1,2,4,8,17}}, bias/nobias)"
        f" | min_weight_cos={min_quant_cos_all:.5f}, max_f16_err={max_linear_err_all:.5f}"
    )

    # 2. W4A16Linear.from_linear conversion + 3D input + exact module output parity
    for group_size in (32, 64, 128):
        for symmetric in (True, False):
            lin = nn.Linear(256, 128, bias=True, dtype=torch.float32)
            w4_mod = W4A16Linear.from_linear(lin, group_size=group_size, symmetric=symmetric)
            x_3d = torch.randn(2, 3, 256, dtype=torch.float16)
            y_mod = w4_mod(x_3d)
            y_fn = w4a16_linear(
                x_3d, w4_mod.qweight, w4_mod.scales, w4_mod.zeros, w4_mod.bias, group_size=group_size
            )
            assert y_mod.shape == (2, 3, 128) and y_mod.dtype == torch.float16
            assert torch.equal(y_mod, y_fn), "W4A16Linear forward diverged from w4a16_linear"
            y_fp32_ref = lin(x_3d.float())
            cos = F.cosine_similarity(y_mod.float().flatten(), y_fp32_ref.flatten(), dim=0).item()
            assert cos > 0.99, f"W4A16Linear.from_linear output cosine too low: {cos:.5f}"

    print("[OK] W4A16Linear.from_linear (2D/3D inputs, sym/asym, gs in {32,64,128})")

    # 3. Constant-group edge cases (zeros & non-zero constants -> zero NaN/Inf)
    w_edge = torch.zeros(16, 128, dtype=torch.float32)
    w_edge[0:4, :] = 0.0
    w_edge[4:8, :] = 1.25
    w_edge[8:12, :] = -3.5
    w_edge[12:16, :] = 1e-4
    for symmetric in (True, False):
        qw, sc, zr = quantize_w4a16(w_edge, group_size=32, symmetric=symmetric)
        w_deq = dequantize_w4a16(qw, sc, zr, group_size=32, dtype=torch.float32)
        assert torch.isfinite(w_deq).all(), "Non-finite value in constant-group dequant!"
        if not symmetric:
            assert (w_deq - w_edge).abs().max().item() < 1e-3, "Asymmetric constant-group error too high!"
    print("[OK] Edge cases (all-zero & constant groups: finite, exact)")

    # 4. Autograd fallback check (x.requires_grad=True)
    x_grad = torch.randn(4, 128, dtype=torch.float32, requires_grad=True)
    lin_ag = nn.Linear(128, 64, bias=True, dtype=torch.float32)
    w4_ag = W4A16Linear.from_linear(lin_ag, group_size=64, symmetric=True)
    y_ag = w4_ag(x_grad)
    y_ag.sum().backward()
    assert x_grad.grad is not None and torch.isfinite(x_grad.grad).all()
    print("[OK] Autograd fallback (valid finite input gradients)")

    # 5. Native shared library visibility check (no GPU calls)
    lib_p = w4a16_library_path()
    lib_ok = w4a16_native_available()
    print(f"[INFO] Native library loaded via ctypes: {lib_ok} ({lib_p})")

    # 6. VRAM compression verification (~3.85x at group_size=128)
    sym_ratio, asym_ratio = _format_vram_table()
    assert sym_ratio > 3.80, f"Expected symmetric compression > 3.80x, got {sym_ratio:.3f}x"
    assert asym_ratio > 3.70, f"Expected asymmetric compression > 3.70x, got {asym_ratio:.3f}x"

    print("\n[PASS] 08_w4a16_int4_llm_bench --cpu-selftest")


@torch.no_grad()
def run_gpu_benchmark(group_size: int, symmetric: bool, warmup: int, iters: int) -> None:
    """Full GPU parity verification and 7B-class LLM decode benchmark on Polaris (gfx803)."""
    assert torch.cuda.is_available(), "No ROCm/HIP GPU available (use --cpu-selftest for CPU-only check)"
    device = torch.device("cuda")
    torch.manual_seed(0)

    print(f"Device:         {torch.cuda.get_device_name(0)} (torch {torch.__version__})")
    print(f"Native W4A16:   available={w4a16_native_available()} ({w4a16_library_path()})")

    # 1. GPU kernel parity vs dequantized PyTorch F.linear across all kernel tiers & shapes
    print("\n--- GPU Native Kernel Parity Check (VEC32 / VEC16 / Tail / Multi-M) ---")
    shapes = [
        (1, 128, 128),     # VEC16 tail-only, M=1
        (2, 1024, 512),    # VEC16 full step, M=2
        (4, 4096, 1024),   # VEC32 full steps, M=4
        (8, 5504, 1024),   # VEC32 + tail (5504 % 2048 != 0), M=8
        (17, 11008, 512),  # VEC32 + tail + multi-grid.y (M=17)
    ]
    for gs in (32, 64, 128):
        for sym in (True, False):
            for m, k, n in shapes:
                x = torch.randn(m, k, device=device, dtype=torch.float16)
                w = torch.randn(n, k, device=device, dtype=torch.float32) * (1.0 / (k**0.5))
                if not sym:
                    w = w + 0.1
                bias = torch.randn(n, device=device, dtype=torch.float16) * 0.05
                qw, sc, zr = quantize_w4a16(w, group_size=gs, symmetric=sym)

                y_nat = w4a16_linear(x, qw, sc, zeros=zr, bias=bias, group_size=gs)
                w_deq = dequantize_w4a16(qw, sc, zr, group_size=gs, dtype=torch.float32)
                y_ref = F.linear(x.float(), w_deq, bias.float()).to(torch.float16)

                cos = F.cosine_similarity(y_nat.float().flatten(), y_ref.float().flatten(), dim=0).item()
                max_err = (y_nat.float() - y_ref.float()).abs().max().item()
                assert cos > 0.9999 and max_err < 0.05, (
                    f"GPU parity failed: gs={gs} sym={sym} ({m},{k},{n}) cos={cos:.6f} max_err={max_err:.5f}"
                )
    print("[OK] All GPU parity cases matched FP32 reference (cos > 0.9999)")

    # 2. 7B-class decode benchmark: FP16 nn.Linear vs W4A16Linear
    bench_layers = [
        ("4096 -> 4096  (Attn Proj)", 4096, 4096),
        ("4096 -> 11008 (FFN Up)   ", 4096, 11008),
        ("11008 -> 4096 (FFN Down) ", 11008, 4096),
    ]
    print(f"\n--- 7B-Class Decode Benchmark (group_size={group_size}, symmetric={symmetric}) ---")
    print(
        f"{'Layer':<26} {'M':>3} {'FP16 ms':>9} {'W4A16 ms':>10} {'Speedup':>9}"
        f" {'W4 BW GB/s':>11} {'VRAM Ratio':>11}"
    )

    for label, k, n in bench_layers:
        lin_fp16 = nn.Linear(k, n, bias=False, device=device, dtype=torch.float16)
        nn.init.normal_(lin_fp16.weight, std=1.0 / (k**0.5))
        lin_w4 = W4A16Linear.from_linear(lin_fp16, group_size=group_size, symmetric=symmetric).to(device)

        fp16_bytes = lin_fp16.weight.numel() * 2
        w4_bytes = lin_w4.weight_nbytes()
        vram_ratio = fp16_bytes / w4_bytes

        for m in (1, 4, 8):
            x = torch.randn(m, k, device=device, dtype=torch.float16)

            for _ in range(warmup):
                _ = lin_fp16(x)
                _ = lin_w4(x)
            torch.cuda.synchronize()

            t0 = time.perf_counter()
            for _ in range(iters):
                _ = lin_fp16(x)
            torch.cuda.synchronize()
            dt_fp16 = (time.perf_counter() - t0) / iters

            t0 = time.perf_counter()
            for _ in range(iters):
                _ = lin_w4(x)
            torch.cuda.synchronize()
            dt_w4 = (time.perf_counter() - t0) / iters

            bytes_moved = w4_bytes + m * (k + n) * 2
            bw_gbs = (bytes_moved / dt_w4) / 1e9
            speedup = dt_fp16 / dt_w4
            print(
                f"{label:<26} {m:>3} {dt_fp16*1000:>9.3f} {dt_w4*1000:>10.3f} {speedup:>8.2f}x"
                f" {bw_gbs:>11.1f} {vram_ratio:>10.2f}x"
            )

    _format_vram_table()
    print("\n[PASS] 08_w4a16_int4_llm_bench")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Polaris (gfx803) Wave64 W4A16 INT4 Linear selftest and 7B-class benchmark."
    )
    parser.add_argument(
        "--cpu-selftest",
        action="store_true",
        help="Run 100% CPU-only exact parity, edge-case, and compression selftest (no GPU required).",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=128,
        choices=(32, 64, 128),
        help="Quantization group size for GPU benchmark (default: 128).",
    )
    parser.add_argument(
        "--asymmetric",
        action="store_true",
        help="Use asymmetric per-group zero-points in GPU benchmark (default: symmetric).",
    )
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations (default: 10).")
    parser.add_argument("--iters", type=int, default=50, help="Timed iterations (default: 50).")
    args = parser.parse_args()

    if args.cpu_selftest:
        run_cpu_selftest()
    else:
        run_gpu_benchmark(
            group_size=args.group_size,
            symmetric=not args.asymmetric,
            warmup=args.warmup,
            iters=args.iters,
        )


if __name__ == "__main__":
    main()
