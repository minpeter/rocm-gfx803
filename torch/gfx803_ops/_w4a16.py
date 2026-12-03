"""Polaris (gfx803) Wave64 W4A16 (INT4 packed weight, FP16 activation) Linear op.

Packs Linear weights ``W[N, K]`` into 4-bit unsigned nibbles (8 weights per ``int32`` word)
with per-group FP16 scales and optional FP16 zero-points (symmetric ``z=8.0`` when
``zeros=None``), achieving ~3.85x VRAM compression over FP16 (at ``group_size=128``).

On CUDA/HIP FP16 inference tensors, dispatches via ``ctypes.CDLL`` to the ABI-independent
native Polaris kernel in ``libgfx803_w4a16.so`` (zero ``libtorch`` C++ ABI dependency).
Falls back transparently to pure-PyTorch ``F.linear(x, dequantize_w4a16(...), bias)`` on
CPU, active autograd, non-FP16 dtypes, or when ``GFX803_DISABLE_W4A16_NATIVE=1`` is set.

Environment variables:
  GFX803_DISABLE_W4A16_NATIVE=1   Disable native HIP kernel dispatch (use PyTorch fallback).
  GFX803_W4A16_LIB=/path/to/.so   Override shared library lookup path.
"""

from __future__ import annotations

import ctypes
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

_SUPPORTED_GROUP_SIZES = (32, 64, 128)
_FP16_MIN_SCALE = 1e-5
_FP16_SAFE_ZERO_MAX = 32768.0

_LIB = None
_LOAD_ATTEMPTED = False
_LOADED_PATH: Optional[str] = None


def _candidate_paths() -> list[str]:
    paths: list[str] = []
    env_path = os.environ.get("GFX803_W4A16_LIB")
    if env_path:
        paths.append(env_path)
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    paths.append(os.path.join(pkg_dir, "libgfx803_w4a16.so"))
    paths.append("/opt/rocr-r800/lib/libgfx803_w4a16.so")
    paths.append("/opt/rocm/lib/libgfx803_w4a16.so")
    return paths


def _configure_signatures(lib: ctypes.CDLL) -> None:
    fn = lib.gfx803_w4a16_linear_f16
    fn.argtypes = [
        ctypes.c_void_p,  # X        [M, K] fp16
        ctypes.c_void_p,  # qweight  [N, K/8] uint32
        ctypes.c_void_p,  # scales   [N, K/group_size] fp16
        ctypes.c_void_p,  # zeros    NULL or [N, K/group_size] fp16
        ctypes.c_void_p,  # bias     NULL or [N] fp16
        ctypes.c_void_p,  # Y        [M, N] fp16
        ctypes.c_int,     # M
        ctypes.c_int,     # N
        ctypes.c_int,     # K
        ctypes.c_int,     # group_size
        ctypes.c_void_p,  # hip_stream
    ]
    fn.restype = ctypes.c_int


def _load_library() -> Optional[ctypes.CDLL]:
    global _LIB, _LOAD_ATTEMPTED, _LOADED_PATH
    if _LOAD_ATTEMPTED:
        return _LIB
    _LOAD_ATTEMPTED = True
    for path in _candidate_paths():
        if not path or not os.path.isfile(path):
            continue
        try:
            lib = ctypes.CDLL(path)
            _configure_signatures(lib)
            _LIB = lib
            _LOADED_PATH = path
            return _LIB
        except OSError:
            continue
    return None


def is_available() -> bool:
    """Return True if the native W4A16 HIP shared library is loaded and enabled."""
    if os.environ.get("GFX803_DISABLE_W4A16_NATIVE", "0") == "1":
        return False
    return _load_library() is not None


def library_path() -> Optional[str]:
    """Return the loaded shared library path, or None if unavailable."""
    _load_library()
    return _LOADED_PATH


def _validate_group_size(k: int, group_size: int) -> None:
    if group_size not in _SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f"Unsupported W4A16 group_size={group_size}; expected one of {_SUPPORTED_GROUP_SIZES}."
        )
    if k <= 0 or (k % 8) != 0 or (k % group_size) != 0:
        raise ValueError(
            f"Input dimension K={k} must be > 0 and divisible by both 8 and group_size={group_size}."
        )


def quantize_w4a16(
    weight: torch.Tensor,
    group_size: int = 128,
    symmetric: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Quantize a 2D weight matrix ``[N, K]`` into packed W4A16 format.

    Args:
        weight: Float tensor of shape ``[N, K]`` (CPU or CUDA).
        group_size: Quantization group size along ``K`` (one of ``32, 64, 128``).
        symmetric: If True, uses fixed zero-point ``8.0`` and returns ``zeros=None``.
            If False, computes per-group FP16 zero-points.

    Returns:
        ``(qweight, scales, zeros)`` where:
          - ``qweight``: ``int32[N, K // 8]`` contiguous, packing 8 unsigned 4-bit nibbles
            ``q0..q7`` (`0..15`) in little-endian nibble order ``q_i = (word >> (4 * i)) & 0xF``.
          - ``scales``: ``float16[N, K // group_size]`` contiguous.
          - ``zeros``: ``None`` (symmetric) or ``float16[N, K // group_size]`` contiguous.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor [N, K], got shape {tuple(weight.shape)}.")

    n, k = weight.shape
    _validate_group_size(k, group_size)
    num_groups = k // group_size

    w = weight.detach().to(torch.float32).reshape(n, num_groups, group_size)

    if symmetric:
        max_abs = w.abs().amax(dim=-1)
        scale = (max_abs / 7.0).clamp_min(_FP16_MIN_SCALE)
        scales_f16 = scale.to(torch.float16).contiguous()
        s_eff = scales_f16.to(torch.float32).clamp_min(_FP16_MIN_SCALE).unsqueeze(-1)
        q = torch.round(w / s_eff + 8.0).clamp(0.0, 15.0).to(torch.int64)
        zeros_f16: Optional[torch.Tensor] = None
    else:
        w_min = w.amin(dim=-1)
        w_max = w.amax(dim=-1)
        span = w_max - w_min
        # Ensure scale stays representable in FP16 and zero-point (-w_min / scale) never overflows FP16.
        min_safe_scale = torch.maximum(
            torch.full_like(span, _FP16_MIN_SCALE),
            w_min.abs() / _FP16_SAFE_ZERO_MAX,
        )
        scale = torch.maximum(span / 15.0, min_safe_scale)
        # For constant groups (span == 0), pick scale >= |w_min| so zero-point is in [-1, 1] and exact.
        const_mask = span == 0
        if const_mask.any():
            scale = torch.where(const_mask, w_min.abs().clamp_min(1.0), scale)

        scales_f16 = scale.to(torch.float16).contiguous()
        s_eff = scales_f16.to(torch.float32).clamp_min(_FP16_MIN_SCALE)
        zeros_f16 = (-w_min / s_eff).to(torch.float16).contiguous()
        z_eff = zeros_f16.to(torch.float32)

        q = torch.round(w / s_eff.unsqueeze(-1) + z_eff.unsqueeze(-1)).clamp(0.0, 15.0).to(torch.int64)

    # Pack 8 unsigned nibbles (0..15) into each 32-bit word via int64 bit-shifts to avoid int32 shift UB.
    q_words = q.reshape(n, k // 8, 8)
    shifts = torch.arange(0, 32, 4, device=weight.device, dtype=torch.int64)
    packed_i64 = (q_words << shifts).sum(dim=-1)
    qweight = packed_i64.to(torch.int32).contiguous()

    return qweight, scales_f16, zeros_f16


def dequantize_w4a16(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor] = None,
    group_size: int = 128,
    dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Reference pure-PyTorch W4A16 dequantizer returning ``W[N, K]`` of ``dtype``.

    Computes ``w = (float(q) - z) * scale`` in FP32 and casts to ``dtype``, where ``z = 8.0``
    when ``zeros is None``.
    """
    if qweight.ndim != 2 or qweight.dtype != torch.int32:
        raise ValueError(
            f"qweight must be 2D int32 [N, K//8], got {tuple(qweight.shape)} ({qweight.dtype})."
        )
    n, k_words = qweight.shape
    k = k_words * 8
    _validate_group_size(k, group_size)
    num_groups = k // group_size

    if scales.shape != (n, num_groups):
        raise ValueError(
            f"scales shape {tuple(scales.shape)} does not match expected {(n, num_groups)}."
        )
    if zeros is not None and zeros.shape != (n, num_groups):
        raise ValueError(
            f"zeros shape {tuple(zeros.shape)} does not match expected {(n, num_groups)}."
        )

    shifts = torch.arange(0, 32, 4, device=qweight.device, dtype=torch.int32)
    q = ((qweight.unsqueeze(-1) >> shifts) & 0xF).reshape(n, num_groups, group_size).to(torch.float32)
    s = scales.to(torch.float32).unsqueeze(-1)
    if zeros is None:
        w = (q - 8.0) * s
    else:
        z = zeros.to(torch.float32).unsqueeze(-1)
        w = (q - z) * s

    return w.reshape(n, k).to(dtype)


def _needs_autograd(*tensors: Optional[torch.Tensor]) -> bool:
    return torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors)


def _try_native_w4a16_linear(
    x_2d: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    group_size: int,
) -> Optional[torch.Tensor]:
    if os.environ.get("GFX803_DISABLE_W4A16_NATIVE", "0") == "1":
        return None
    if not (x_2d.is_cuda and qweight.is_cuda and scales.is_cuda):
        return None
    device = x_2d.device
    if qweight.device != device or scales.device != device:
        return None
    if zeros is not None and (not zeros.is_cuda or zeros.device != device or zeros.dtype != torch.float16):
        return None
    if bias is not None and (not bias.is_cuda or bias.device != device or bias.dtype != torch.float16):
        return None
    if x_2d.dtype != torch.float16 or scales.dtype != torch.float16 or qweight.dtype != torch.int32:
        return None
    if _needs_autograd(x_2d, scales, zeros, bias):
        return None

    lib = _load_library()
    if lib is None:
        return None

    m, k = x_2d.shape
    n, k_words = qweight.shape
    if k != k_words * 8:
        return None

    x_c = x_2d.contiguous()
    qw_c = qweight.contiguous()
    s_c = scales.contiguous()
    z_c = zeros.contiguous() if zeros is not None else None
    b_c = bias.contiguous() if bias is not None else None

    out = torch.empty((m, n), dtype=torch.float16, device=device)
    if m == 0 or n == 0:
        return out

    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
    rc = lib.gfx803_w4a16_linear_f16(
        ctypes.c_void_p(x_c.data_ptr()),
        ctypes.c_void_p(qw_c.data_ptr()),
        ctypes.c_void_p(s_c.data_ptr()),
        ctypes.c_void_p(z_c.data_ptr()) if z_c is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(b_c.data_ptr()) if b_c is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(out.data_ptr()),
        int(m),
        int(n),
        int(k),
        int(group_size),
        stream_ptr,
    )
    if rc != 0:
        return None
    return out


def w4a16_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    group_size: int = 128,
) -> torch.Tensor:
    """Compute ``Y = X @ W^T + bias`` with on-the-fly W4A16 dequantization.

    Supports arbitrary leading batch dimensions ``x.shape == (..., K)`` -> ``(..., N)``.
    Dispatches to the native Polaris gfx803 Wave64 HIP kernel on CUDA FP16 inference
    tensors and falls back to exact PyTorch ``F.linear(x, dequantize_w4a16(...), bias)``
    on CPU, active autograd, non-FP16 dtypes, or when ``GFX803_DISABLE_W4A16_NATIVE=1``.
    """
    if x.ndim < 1:
        raise ValueError(f"Expected input x with ndim >= 1, got shape {tuple(x.shape)}.")
    if qweight.ndim != 2 or qweight.dtype != torch.int32:
        raise ValueError(
            f"qweight must be 2D int32 [N, K//8], got {tuple(qweight.shape)} ({qweight.dtype})."
        )

    n, k_words = qweight.shape
    k = k_words * 8
    _validate_group_size(k, group_size)
    if x.shape[-1] != k:
        raise ValueError(f"Input last dim {x.shape[-1]} does not match weight K={k}.")
    num_groups = k // group_size
    if scales.shape != (n, num_groups):
        raise ValueError(
            f"scales shape {tuple(scales.shape)} does not match expected {(n, num_groups)}."
        )
    if zeros is not None and zeros.shape != (n, num_groups):
        raise ValueError(
            f"zeros shape {tuple(zeros.shape)} does not match expected {(n, num_groups)}."
        )
    if bias is not None and bias.shape != (n,):
        raise ValueError(f"bias shape {tuple(bias.shape)} does not match expected {(n,)}.")

    orig_leading = x.shape[:-1]
    x_2d = x.reshape(-1, k)

    native_out = _try_native_w4a16_linear(x_2d, qweight, scales, zeros, bias, group_size)
    if native_out is not None:
        return native_out.reshape(*orig_leading, n)

    w = dequantize_w4a16(qweight, scales, zeros, group_size=group_size, dtype=x.dtype)
    b = bias.to(x.dtype) if (bias is not None and bias.dtype != x.dtype) else bias
    return F.linear(x, w, b)


class W4A16Linear(nn.Module):
    """Drop-in 4-bit weight, FP16 activation quantized Linear module for Polaris (gfx803).

    Convert any ``nn.Linear`` layer in one line via ``W4A16Linear.from_linear(linear)``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        group_size: int = 128,
        symmetric: bool = True,
        device=None,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        if dtype != torch.float16:
            raise ValueError(f"W4A16Linear stores scales/zeros/bias in float16, got dtype={dtype}.")
        _validate_group_size(in_features, group_size)
        if out_features <= 0:
            raise ValueError(f"out_features must be > 0, got {out_features}.")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.symmetric = bool(symmetric)

        num_groups = self.in_features // self.group_size
        self.register_buffer(
            "qweight",
            torch.zeros((self.out_features, self.in_features // 8), dtype=torch.int32, device=device),
        )
        self.register_buffer(
            "scales",
            torch.ones((self.out_features, num_groups), dtype=torch.float16, device=device),
        )
        if not self.symmetric:
            self.register_buffer(
                "zeros",
                torch.full((self.out_features, num_groups), 8.0, dtype=torch.float16, device=device),
            )
        else:
            self.register_buffer("zeros", None)

        if bias:
            self.register_buffer(
                "bias",
                torch.zeros((self.out_features,), dtype=torch.float16, device=device),
            )
        else:
            self.register_buffer("bias", None)

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        linear: nn.Linear,
        group_size: int = 128,
        symmetric: bool = True,
    ) -> "W4A16Linear":
        """Quantize an existing ``nn.Linear`` into a ``W4A16Linear`` module."""
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(linear).__name__}.")
        qweight, scales, zeros = quantize_w4a16(
            linear.weight.detach(), group_size=group_size, symmetric=symmetric
        )
        mod = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            group_size=group_size,
            symmetric=symmetric,
            device=linear.weight.device,
            dtype=torch.float16,
        )
        mod.qweight.copy_(qweight)
        mod.scales.copy_(scales)
        if zeros is not None and mod.zeros is not None:
            mod.zeros.copy_(zeros)
        if linear.bias is not None and mod.bias is not None:
            mod.bias.copy_(linear.bias.detach().to(torch.float16))
        return mod

    def weight_nbytes(self) -> int:
        """Total storage in bytes of quantized weight buffers (qweight + scales + zeros)."""
        total = self.qweight.numel() * self.qweight.element_size()
        total += self.scales.numel() * self.scales.element_size()
        if self.zeros is not None:
            total += self.zeros.numel() * self.zeros.element_size()
        return total

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return w4a16_linear(
            x,
            self.qweight,
            self.scales,
            zeros=self.zeros,
            bias=self.bias,
            group_size=self.group_size,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"group_size={self.group_size}, symmetric={self.symmetric}, "
            f"bias={self.bias is not None}"
        )


__all__ = [
    "W4A16Linear",
    "dequantize_w4a16",
    "is_available",
    "library_path",
    "quantize_w4a16",
    "w4a16_linear",
]
