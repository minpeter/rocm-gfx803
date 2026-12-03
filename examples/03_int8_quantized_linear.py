#!/usr/bin/env python3
"""Example 03: W8A8 INT8 quantized Linear layer via native rocBLAS torch._int_mm on gfx803.

Demonstrates per-channel weight + per-token activation INT8 symmetric quantization using
torch._int_mm (int8 x int8 -> int32 exact accumulation) and compares accuracy against FP32.
"""

import time
import torch


def quantize_per_row_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0
    q = torch.clamp(torch.round(x / scale), -127, 127).to(torch.int8)
    return q, scale


@torch.no_grad()
def main() -> None:
    assert torch.cuda.is_available(), "No ROCm/HIP GPU available"
    torch.manual_seed(0)
    device = torch.device("cuda")

    m, k, n = 128, 1024, 1024
    x = torch.randn(m, k, device=device, dtype=torch.float32)
    w = torch.randn(n, k, device=device, dtype=torch.float32) * (1.0 / (k**0.5))

    # Reference FP32 linear
    ref = x @ w.t()

    # Exact int8 x int8 -> int32 parity check vs CPU
    xq, x_scale = quantize_per_row_int8(x)
    wq, w_scale = quantize_per_row_int8(w)
    wt_q = wq.t().contiguous()

    acc_gpu = torch._int_mm(xq, wt_q)
    acc_cpu = xq.cpu().to(torch.int32) @ wt_q.cpu().to(torch.int32)
    assert torch.equal(acc_gpu.cpu(), acc_cpu), "torch._int_mm GPU != CPU int32 exact reference!"

    # Dequantized W8A8 output accuracy vs FP32
    y_int8 = acc_gpu.float() * (x_scale * w_scale.t())
    cos = torch.nn.functional.cosine_similarity(y_int8.flatten(), ref.flatten(), dim=0).item()
    max_err = (y_int8 - ref).abs().max().item()
    assert cos > 0.999, f"Quantized cosine similarity too low: {cos}"

    # Benchmark
    for _ in range(5):
        _ = torch._int_mm(xq, wt_q)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 50
    for _ in range(iters):
        _ = torch._int_mm(xq, wt_q)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    tops = (2.0 * m * k * n) / (dt * 1e12)

    print(f"Device:       {torch.cuda.get_device_name(0)} (torch {torch.__version__})")
    print(f"Shape:        ({m}x{k}) @ ({k}x{n}) W8A8 INT8 via torch._int_mm")
    print(f"Parity:       exact int32 bit-match vs CPU; dequant cosine={cos:.6f}, max_abs_err={max_err:.4f}")
    print(f"Throughput:   {tops:.2f} TOPS ({dt*1000:.2f} ms/op)")
    print("[PASS] 03_int8_quantized_linear")


if __name__ == "__main__":
    main()
