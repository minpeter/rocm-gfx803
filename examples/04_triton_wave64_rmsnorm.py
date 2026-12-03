#!/usr/bin/env python3
"""Example 04: Custom Triton Wave64 fused Residual-Add + RMSNorm GPU kernel on Polaris (gfx803).

Compiles and runs a custom Triton kernel targeting gfx803 wave64, checks numerical accuracy
against PyTorch FP32 reference, and reports achieved effective DRAM bandwidth (GB/s).
"""

import time
import torch
import triton
import triton.language as tl


@triton.jit
def fused_add_rmsnorm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    y_ptr,
    stride_row,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    offs = row * stride_row + cols

    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(res_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    h = x + r
    var = tl.sum(h * h, axis=0) / n_cols
    inv_rms = tl.rsqrt(var + eps)
    y = (h * inv_rms * w).to(tl.float16)
    tl.store(y_ptr + offs, y, mask=mask)


def fused_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    n_rows, n_cols = x.shape
    block = triton.next_power_of_2(n_cols)
    y = torch.empty_like(x)
    fused_add_rmsnorm_kernel[(n_rows,)](
        x, residual, weight, y, x.stride(0), n_cols, eps, BLOCK_SIZE=block, num_warps=4
    )
    return y


@torch.no_grad()
def main() -> None:
    assert torch.cuda.is_available(), "No ROCm/HIP GPU available"
    torch.manual_seed(0)
    device = torch.device("cuda")

    n_rows, n_cols = 4096, 1536
    x = torch.randn(n_rows, n_cols, device=device, dtype=torch.float16)
    res = torch.randn(n_rows, n_cols, device=device, dtype=torch.float16)
    w = torch.randn(n_cols, device=device, dtype=torch.float16)

    # Compile & check accuracy vs FP32 reference (FP16 ULP near magnitude 4 is 2^-8 = 3.91e-3)
    y_triton = fused_add_rmsnorm(x, res, w)
    h_ref = x.float() + res.float()
    y_ref = (h_ref * torch.rsqrt(h_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float()).half()
    diff = (y_triton.float() - y_ref.float()).abs()
    max_err = diff.max().item()
    mean_err = diff.mean().item()
    assert max_err <= 8e-3 and mean_err < 1e-4, f"Triton kernel error too high: max={max_err}, mean={mean_err}"

    # Benchmark effective bandwidth (read x + res + write y = 3 * 2 bytes/elem)
    for _ in range(10):
        _ = fused_add_rmsnorm(x, res, w)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 100
    for _ in range(iters):
        _ = fused_add_rmsnorm(x, res, w)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    gb_moved = (3 * n_rows * n_cols * 2 + n_cols * 2) / 1e9
    bw_gbs = gb_moved / dt

    print(f"Device:       {torch.cuda.get_device_name(0)} (triton {triton.__version__}, torch {torch.__version__})")
    print(f"Kernel:       fused_add_rmsnorm ({n_rows}x{n_cols} FP16, BLOCK=2048, num_warps=4)")
    print(f"Accuracy:     max_err vs FP32 ref = {max_err:.2e}")
    print(f"Bandwidth:    {bw_gbs:.1f} GB/s ({dt*1000:.3f} ms/call)")
    print("[PASS] 04_triton_wave64_rmsnorm")


if __name__ == "__main__":
    main()
