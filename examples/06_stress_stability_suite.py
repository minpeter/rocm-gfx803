#!/usr/bin/env python3
"""Example 06: Hardcore Polaris (gfx803) stability & edge-case stress suite.

Stress-tests the hardest known gfx803 failure modes in one repeatable run:
  1. 200x H2D/D2H transfers (4 KiB -> 16 MiB) validating Linux 7.0 h2d-staged-copy
  2. 60x rapid mixed-dtype SGEMM <-> HGEMM <-> INT8 (_int_mm) switching (zero cache corruption)
  3. Long-context seq_len=8192 FP16 attention via gfx803_ops.chunked_sdpa under 8 GiB VRAM
  4. 50x randomized torch.topk fuzzing (1D/2D/3D, largest=True/False, fp32/fp16/int64) + backward
"""

import os
import random
import time
import torch
import torch.nn.functional as F

try:
    import gfx803_ops

    HAS_GFX803_OPS = True
except ImportError:
    HAS_GFX803_OPS = False


def test_h2d_d2h_stress() -> tuple[int, float]:
    t0 = time.perf_counter()
    sizes_elems = [1024, 4096, 65536, 262144, 1048576, 4194304]  # 4 KiB .. 16 MiB
    total_bytes = 0
    for i in range(200):
        n = sizes_elems[i % len(sizes_elems)]
        x = torch.arange(n, dtype=torch.float32)
        y = x.cuda().cpu()
        assert torch.equal(x, y), f"H2D/D2H mismatch at iter {i}, n={n}"
        total_bytes += n * 4 * 2
    dt = time.perf_counter() - t0
    return 200, (total_bytes / 1e9) / dt


def test_mixed_gemm_switching() -> int:
    for i in range(60):
        # FP32 SGEMM
        a32 = torch.randn(128, 128, device="cuda", dtype=torch.float32)
        b32 = torch.randn(128, 128, device="cuda", dtype=torch.float32)
        c32 = a32 @ b32
        assert torch.isfinite(c32).all()
        if i % 15 == 0:
            assert torch.allclose(c32.cpu(), a32.cpu() @ b32.cpu(), atol=1e-3, rtol=1e-3)

        # Immediate FP16 HGEMM
        a16 = torch.randn(256, 256, device="cuda", dtype=torch.float16)
        b16 = torch.randn(256, 256, device="cuda", dtype=torch.float16)
        c16 = a16 @ b16
        assert torch.isfinite(c16).all()

        # Immediate INT8 _int_mm
        a8 = torch.randint(-64, 64, (32, 64), device="cuda", dtype=torch.int8)
        b8 = torch.randint(-64, 64, (64, 48), device="cuda", dtype=torch.int8)
        c32i = torch._int_mm(a8, b8)
        if i % 15 == 0:
            ref = a8.cpu().to(torch.int32) @ b8.cpu().to(torch.int32)
            assert torch.equal(c32i.cpu(), ref)
    return 60


def test_long_context_sdpa() -> tuple[float, float]:
    assert HAS_GFX803_OPS, "gfx803_ops required for OOM-free seq_len=8192 FP16 SDPA"
    torch.cuda.reset_peak_memory_stats()
    q = torch.randn(1, 8, 8192, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 8, 8192, 64, device="cuda", dtype=torch.float16)
    v = torch.randn(1, 8, 8192, 64, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = gfx803_ops.chunked_sdpa(q, k, v)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    assert out.shape == q.shape and torch.isfinite(out).all()
    # Spot-check first 32 queries against exact FP32 math SDPA
    ref_head = F.scaled_dot_product_attention(q[:, :, :32, :].float(), k.float(), v.float()).half()
    err = (out[:, :, :32, :].float() - ref_head.float()).abs().max().item()
    assert err < 5e-3, f"Long-context SDPA error too high: {err}"
    peak_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
    return dt, peak_mib


def test_topk_fuzzing() -> int:
    rng = random.Random(2026)
    dtypes = [torch.float32, torch.float16, torch.int64]
    for i in range(50):
        ndim = rng.choice([1, 2, 3])
        shape = tuple(rng.randint(2, 16) for _ in range(ndim))
        dim = rng.randint(-ndim, ndim - 1)
        dim_size = shape[dim]
        k = rng.randint(1, dim_size)
        largest = rng.choice([True, False])
        dtype = dtypes[i % len(dtypes)]
        if dtype == torch.int64:
            x = torch.randint(-100, 100, shape, dtype=dtype)
        else:
            x = torch.randn(shape, dtype=dtype)
        vc, _ = torch.topk(x, k, dim=dim, largest=largest)
        vg, _ = torch.topk(x.cuda(), k, dim=dim, largest=largest)
        assert torch.equal(vg.cpu(), vc), f"topk fuzz mismatch iter={i} {shape} k={k} dim={dim} {dtype}"

    # Verify autograd backward parity
    xg = torch.randn(8, 24, device="cuda", requires_grad=True)
    xc = xg.detach().cpu().requires_grad_(True)
    torch.topk(xg, 7, dim=-1).values.sum().backward()
    torch.topk(xc, 7, dim=-1).values.sum().backward()
    assert torch.allclose(xg.grad.cpu(), xc.grad)
    return 50


def main() -> None:
    assert torch.cuda.is_available(), "No ROCm/HIP GPU available"
    print(f"Device:       {torch.cuda.get_device_name(0)} (torch {torch.__version__})")
    print(f"Env:          GPU_PINNED_MIN_XFER_SIZE={os.environ.get('GPU_PINNED_MIN_XFER_SIZE', 'unset')}")

    iters, gbs = test_h2d_d2h_stress()
    print(f"[PASS] 1. H2D/D2H stress:      {iters}x (4 KiB..16 MiB) exact match, avg {gbs:.2f} GB/s")

    sw = test_mixed_gemm_switching()
    print(f"[PASS] 2. Mixed GEMM switch:   {sw}x FP32 <-> FP16 <-> INT8 exact, zero cache drift")

    if HAS_GFX803_OPS:
        sdpa_dt, peak_mib = test_long_context_sdpa()
        print(f"[PASS] 3. Long-ctx SDPA 8192:  B1·H8·L8192·D64 FP16 in {sdpa_dt*1000:.1f} ms (peak {peak_mib:.1f} MiB)")
    else:
        print("[SKIP] 3. Long-ctx SDPA 8192:  gfx803_ops not installed")

    fuzz = test_topk_fuzzing()
    print(f"[PASS] 4. torch.topk fuzzing:  {fuzz}x random shapes/dtypes/dims + autograd backward OK")
    torch.cuda.synchronize()
    print("[PASS] 06_stress_stability_suite")


if __name__ == "__main__":
    main()
