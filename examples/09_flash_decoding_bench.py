#!/usr/bin/env python3
"""Example 09: Polaris (gfx803) Wave64 Split-KV FlashDecoding & D=128 Prefill Benchmark.

Benchmarks:
  1. LLM Decode FlashDecoding (Sq=1, Skv in {512, 2048, 4096, 8192}):
       - Llama-3 style GQA: Hq=32, Hkv=8, D=128
       - Standard MHA:      Hq=8,  Hkv=8, D=64
     Comparing Stock Math SDPA vs FlashAttention-2 (GFX803_DISABLE_FLASH_DECODE=1)
     vs Wave64 Split-KV FlashDecoding (reporting ms, effective KV GB/s, peak MiB, max_err).
  2. Long-context D=64 & D=128 causal and non-causal prefill (L=4096, L=8192).

Usage:
  PYTHONPATH=torch python3 examples/09_flash_decoding_bench.py
  HIP_VISIBLE_DEVICES="" PYTHONPATH=torch python3 examples/09_flash_decoding_bench.py --cpu-selftest
"""

import argparse
import contextlib
import math
import os
import time

import torch
import torch.nn.functional as F

import gfx803_ops
from gfx803_ops import _flash_attn


@contextlib.contextmanager
def _env_override(key: str, value: str | None):
    prev = os.environ.get(key)
    try:
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
        yield
    finally:
        if prev is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = prev


def _ref_sdpa_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_causal: bool = False,
    enable_gqa: bool = False,
) -> torch.Tensor:
    return gfx803_ops._original_sdpa(
        q.float(),
        k.float(),
        v.float(),
        is_causal=is_causal,
        enable_gqa=enable_gqa,
    )


def _bench_cuda_fn(fn, warmup: int, iters: int) -> tuple[torch.Tensor, float, float]:
    """Return (output, median_ms, peak_mib)."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    out = None
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    median_ms = times_ms[len(times_ms) // 2]
    assert out is not None
    return out, median_ms, peak_mib


def run_cpu_selftest() -> None:
    """100% CPU-only verification of module imports, ABI exports, dispatch rules, and CPU fallback."""
    print("=== FlashDecoding & D=128 CPU Self-Test ===")
    assert hasattr(_flash_attn, "is_available")
    assert hasattr(_flash_attn, "library_path")
    assert hasattr(_flash_attn, "is_flash_decode_enabled")
    assert hasattr(_flash_attn, "will_use_flash_decode")
    assert hasattr(_flash_attn, "try_native_flash_attn")

    lib = _flash_attn._load_library()
    lib_path = _flash_attn.library_path()
    print(f"Native library: {lib_path or '(not built / not found)'}")
    if lib is not None:
        for sym in (
            "gfx803_flash_attn_fwd_f16",
            "gfx803_flash_attn_fwd_f32",
            "gfx803_flash_attn_fwd_strided_f16",
            "gfx803_flash_attn_fwd_strided_f32",
        ):
            assert hasattr(lib, sym), f"Missing C ABI symbol: {sym}"
        print("C ABI symbols:  all 4 exported symbols verified")

    # Verify env toggle & dispatch regime logic on CPU tensors (no GPU touched).
    q_dec_gqa = torch.randn(1, 32, 1, 128, dtype=torch.float32)
    k_dec_gqa = torch.randn(1, 8, 512, 128, dtype=torch.float32)
    v_dec_gqa = torch.randn(1, 8, 512, 128, dtype=torch.float32)

    q_dec_mha = torch.randn(1, 8, 4, 64, dtype=torch.float32)
    k_dec_mha = torch.randn(1, 8, 256, 64, dtype=torch.float32)

    q_prefill = torch.randn(1, 8, 64, 128, dtype=torch.float32)
    k_prefill = torch.randn(1, 8, 64, 128, dtype=torch.float32)
    v_prefill = torch.randn(1, 8, 64, 128, dtype=torch.float32)

    with _env_override("GFX803_DISABLE_NATIVE_FLASH_ATTN", None):
        with _env_override("GFX803_DISABLE_FLASH_DECODE", None):
            assert _flash_attn.is_flash_decode_enabled() is True
            assert _flash_attn.will_use_flash_decode(q_dec_gqa, k_dec_gqa, is_causal=False) is True
            assert _flash_attn.will_use_flash_decode(q_dec_mha, k_dec_mha, is_causal=False) is True
            assert _flash_attn.will_use_flash_decode(q_prefill, k_prefill, is_causal=False) is False
            assert _flash_attn.will_use_flash_decode(q_dec_gqa, k_dec_gqa, is_causal=True) is False
            assert _flash_attn.will_use_flash_decode(
                q_dec_gqa, torch.randn(1, 8, 64, 128), is_causal=False
            ) is False

        with _env_override("GFX803_DISABLE_FLASH_DECODE", "1"):
            assert _flash_attn.is_flash_decode_enabled() is False
            assert _flash_attn.will_use_flash_decode(q_dec_gqa, k_dec_gqa, is_causal=False) is False

    # Verify CPU tensors cleanly bypass native HIP dispatch and route through fallback SDPA.
    assert _flash_attn.try_native_flash_attn(q_dec_gqa, k_dec_gqa, v_dec_gqa, enable_gqa=True) is None
    out_dec = gfx803_ops.chunked_sdpa(q_dec_gqa, k_dec_gqa, v_dec_gqa, enable_gqa=True)
    ref_dec = _ref_sdpa_fp32(q_dec_gqa, k_dec_gqa, v_dec_gqa, enable_gqa=True)
    err_dec = (out_dec - ref_dec).abs().max().item()
    assert err_dec < 1e-5, f"CPU GQA decode mismatch: {err_dec}"

    out_pre = gfx803_ops.chunked_sdpa(q_prefill, k_prefill, v_prefill, is_causal=True)
    ref_pre = _ref_sdpa_fp32(q_prefill, k_prefill, v_prefill, is_causal=True)
    err_pre = (out_pre - ref_pre).abs().max().item()
    assert err_pre < 1e-5, f"CPU causal prefill mismatch: {err_pre}"

    print(f"CPU fallback:   GQA decode max_err={err_dec:.2e}, causal prefill max_err={err_pre:.2e}")
    print("[PASS] 09_flash_decoding_bench --cpu-selftest")


@torch.no_grad()
def run_gpu_benchmarks(dtype: torch.dtype, warmup: int, iters: int) -> None:
    assert torch.cuda.is_available(), "No ROCm/HIP GPU available (use --cpu-selftest on CPU)"
    assert _flash_attn.is_available(), "Native libgfx803_flash_attn.so is not loaded or is disabled"

    device = torch.device("cuda")
    torch.manual_seed(42)
    elem_bytes = 2 if dtype == torch.float16 else 4
    dtype_name = "FP16" if dtype == torch.float16 else "FP32"

    print(f"Device:   {torch.cuda.get_device_name(0)} (torch {torch.__version__})")
    print(f"Library:  {_flash_attn.library_path()}")
    print(f"Dtype:    {dtype_name} (warmup={warmup}, iters={iters})")

    # ------------------------------------------------------------------
    # Part 1: LLM Decode Split-KV FlashDecoding Benchmark
    # ------------------------------------------------------------------
    print("\n=== Part 1: LLM Decode FlashDecoding (Sq=1) ===")
    header = (
        f"{'Shape (Hq/Hkv,D,Skv)':<24} | {'Stock ms':>8} {'MiB':>6} | "
        f"{'FA2 ms':>8} {'GB/s':>6} {'err':>8} | "
        f"{'Decode ms':>9} {'GB/s':>6} {'MiB':>6} {'err':>8} | {'vsFA2':>6} {'vsStk':>6}"
    )
    print(header)
    print("-" * len(header))

    decode_suites = [
        # (B, Hq, Hkv, Sq, D, Skv_list)
        (1, 32, 8, 1, 128, [512, 2048, 4096, 8192]),
        (1, 8, 8, 1, 64, [512, 2048, 4096, 8192]),
    ]

    for B, Hq, Hkv, Sq, D, skv_list in decode_suites:
        enable_gqa = Hq != Hkv
        for Skv in skv_list:
            q = torch.randn(B, Hq, Sq, D, device=device, dtype=dtype)
            k = torch.randn(B, Hkv, Skv, D, device=device, dtype=dtype)
            v = torch.randn(B, Hkv, Skv, D, device=device, dtype=dtype)
            ref = _ref_sdpa_fp32(q, k, v, is_causal=False, enable_gqa=enable_gqa)

            # Effective KV bytes read (K + V).
            kv_bytes = 2 * B * Hkv * Skv * D * elem_bytes

            # 1. Stock PyTorch Math SDPA
            _, stk_ms, stk_mib = _bench_cuda_fn(
                lambda: gfx803_ops._original_sdpa(q, k, v, enable_gqa=enable_gqa),
                warmup=warmup,
                iters=iters,
            )

            # 2. FlashAttention-2 (Split-KV disabled)
            with _env_override("GFX803_DISABLE_FLASH_DECODE", "1"):
                fa2_out, fa2_ms, _ = _bench_cuda_fn(
                    lambda: gfx803_ops.chunked_sdpa(q, k, v, enable_gqa=enable_gqa),
                    warmup=warmup,
                    iters=iters,
                )
            fa2_err = (fa2_out.float() - ref).abs().max().item()
            fa2_gbs = (kv_bytes / (fa2_ms * 1e-3)) / 1e9

            # 3. Wave64 Split-KV FlashDecoding
            with _env_override("GFX803_DISABLE_FLASH_DECODE", None):
                assert _flash_attn.will_use_flash_decode(q, k, is_causal=False)
                dec_out, dec_ms, dec_mib = _bench_cuda_fn(
                    lambda: gfx803_ops.chunked_sdpa(q, k, v, enable_gqa=enable_gqa),
                    warmup=warmup,
                    iters=iters,
                )
            dec_err = (dec_out.float() - ref).abs().max().item()
            dec_gbs = (kv_bytes / (dec_ms * 1e-3)) / 1e9

            sp_fa2 = fa2_ms / dec_ms if dec_ms > 0 else math.nan
            sp_stk = stk_ms / dec_ms if dec_ms > 0 else math.nan
            label = f"{Hq}/{Hkv}x{D} Skv={Skv}"
            print(
                f"{label:<24} | {stk_ms:8.3f} {stk_mib:6.1f} | "
                f"{fa2_ms:8.3f} {fa2_gbs:6.1f} {fa2_err:8.2e} | "
                f"{dec_ms:9.3f} {dec_gbs:6.1f} {dec_mib:6.1f} {dec_err:8.2e} | "
                f"{sp_fa2:5.2f}x {sp_stk:5.2f}x"
            )

            tol = 3e-3 if dtype == torch.float16 else 1e-4
            assert dec_err < tol, f"FlashDecoding accuracy exceeded tol ({dec_err} >= {tol}) on {label}"
            del q, k, v, ref, fa2_out, dec_out

    # ------------------------------------------------------------------
    # Part 2: Long-Context Prefill (D=64 & D=128, L=4096 & L=8192)
    # ------------------------------------------------------------------
    print("\n=== Part 2: Long-Context Prefill (D=64 & D=128, Causal & Non-Causal) ===")
    pre_header = (
        f"{'Shape (B,H,L,D,causal)':<28} | {'Time ms':>9} | {'TFLOPS':>7} | {'Peak MiB':>8} | {'L512 err':>9}"
    )
    print(pre_header)
    print("-" * len(pre_header))

    B_pre, H_pre = 1, 8
    for D in (64, 128):
        for is_causal in (False, True):
            # Accuracy probe at L=512 against FP32 reference
            qp = torch.randn(B_pre, H_pre, 512, D, device=device, dtype=dtype)
            kp = torch.randn(B_pre, H_pre, 512, D, device=device, dtype=dtype)
            vp = torch.randn(B_pre, H_pre, 512, D, device=device, dtype=dtype)
            out_p = gfx803_ops.chunked_sdpa(qp, kp, vp, is_causal=is_causal)
            ref_p = _ref_sdpa_fp32(qp, kp, vp, is_causal=is_causal)
            probe_err = (out_p.float() - ref_p).abs().max().item()
            del qp, kp, vp, out_p, ref_p

            tol = 3e-3 if dtype == torch.float16 else 1e-4
            assert probe_err < tol, f"Prefill accuracy exceeded tol ({probe_err} >= {tol}) for D={D} causal={is_causal}"

            for L in (4096, 8192):
                q = torch.randn(B_pre, H_pre, L, D, device=device, dtype=dtype)
                k = torch.randn(B_pre, H_pre, L, D, device=device, dtype=dtype)
                v = torch.randn(B_pre, H_pre, L, D, device=device, dtype=dtype)

                _, ms, peak_mib = _bench_cuda_fn(
                    lambda: gfx803_ops.chunked_sdpa(q, k, v, is_causal=is_causal),
                    warmup=max(2, warmup // 2),
                    iters=max(5, iters // 2),
                )
                flop_factor = 2.0 if is_causal else 4.0
                flops = flop_factor * B_pre * H_pre * L * L * D
                tflops = (flops / (ms * 1e-3)) / 1e12
                tag = f"({B_pre},{H_pre},{L},{D},{'causal' if is_causal else 'full'})"
                print(f"{tag:<28} | {ms:9.2f} | {tflops:7.3f} | {peak_mib:8.1f} | {probe_err:9.2e}")
                del q, k, v

    print("\n[PASS] 09_flash_decoding_bench")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Polaris (gfx803) Wave64 Split-KV FlashDecoding & D=128 Prefill Benchmark"
    )
    parser.add_argument(
        "--cpu-selftest",
        action="store_true",
        help="Run CPU-only import, C ABI, dispatch rule, and fallback accuracy self-test (no GPU).",
    )
    parser.add_argument("--dtype", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    if args.cpu_selftest:
        run_cpu_selftest()
        return

    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    run_gpu_benchmarks(dtype=dtype, warmup=args.warmup, iters=args.iters)


if __name__ == "__main__":
    main()
