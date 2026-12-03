"""Polaris (gfx803) Wave64 Triton fused inference ops with exact PyTorch FP32 fallbacks.

Public ops exported via ``gfx803_ops``:
  - ``fused_rms_norm(x, weight, eps=1e-6)``
  - ``fused_swiglu(gate, up)``
  - ``fused_rope(x, cos, sin)``

Each helper dispatches to a custom Triton Wave64 kernel (``num_warps=4``, FP32 accumulation)
on CUDA/HIP inference tensors when Triton is available and the tensor shape/dtype is eligible,
and falls back transparently to an exact FP32-accumulated PyTorch implementation on CPU,
active autograd (``requires_grad`` under ``torch.is_grad_enabled()``), unsupported shapes or
dtypes, or when ``GFX803_DISABLE_TRITON_OPS=1`` is set.
"""

import os

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

_SUPPORTED_CUDA_DTYPES = (torch.float16, torch.float32)
_MAX_RMS_NORM_COLS = 8192
_MAX_ROPE_HALF_DIM = 4096
_SWIGLU_BLOCK_SIZE = 1024


def _triton_enabled() -> bool:
    return _TRITON_AVAILABLE and os.environ.get('GFX803_DISABLE_TRITON_OPS', '0') != '1'


def _needs_autograd(*tensors) -> bool:
    return torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors)


if _TRITON_AVAILABLE:

    @triton.jit
    def _rms_norm_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        stride_row,
        n_cols,
        eps,
        HAS_WEIGHT: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        offs = row * stride_row + cols

        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / n_cols
        inv_rms = tl.rsqrt(var + eps)
        y = x * inv_rms
        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = y * w
        tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _swiglu_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements

        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = g * tl.sigmoid(g) * u
        tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rope_kernel(
        x_ptr,
        cos_ptr,
        sin_ptr,
        out_ptr,
        H,
        half_dim,
        x_sb,
        x_sh,
        x_ss,
        c_sb,
        c_sh,
        c_ss,
        s_sb,
        s_sh,
        s_ss,
        o_sb,
        o_sh,
        o_ss,
        FULL_COS_SIN: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh - b * H

        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < half_dim

        x_base = b * x_sb + h * x_sh + pid_s * x_ss
        c_base = b * c_sb + h * c_sh + pid_s * c_ss
        s_base = b * s_sb + h * s_sh + pid_s * s_ss
        o_base = b * o_sb + h * o_sh + pid_s * o_ss

        x1 = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + x_base + half_dim + offs, mask=mask, other=0.0).to(tl.float32)
        c1 = tl.load(cos_ptr + c_base + offs, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(sin_ptr + s_base + offs, mask=mask, other=0.0).to(tl.float32)
        if FULL_COS_SIN:
            c2 = tl.load(cos_ptr + c_base + half_dim + offs, mask=mask, other=0.0).to(tl.float32)
            s2 = tl.load(sin_ptr + s_base + half_dim + offs, mask=mask, other=0.0).to(tl.float32)
        else:
            c2 = c1
            s2 = s1

        o1 = x1 * c1 - x2 * s1
        o2 = x2 * c2 + x1 * s2

        tl.store(out_ptr + o_base + offs, o1.to(out_ptr.dtype.element_ty), mask=mask)
        tl.store(out_ptr + o_base + half_dim + offs, o2.to(out_ptr.dtype.element_ty), mask=mask)


def _rms_norm_ref(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    x_f32 = x.float()
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = x_f32 * inv_rms
    if weight is not None:
        out = out * weight.float()
    return out.to(x.dtype)


def fused_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm over the last dimension with FP32 variance accumulation.

    Uses a Polaris Wave64 Triton kernel (``num_warps=4``, ``BLOCK_SIZE = next_pow2(N)``) on
    CUDA/HIP inference tensors with ``x.shape[-1] <= 8192``, and falls back to exact
    FP32-accumulated PyTorch on CPU, active autograd, or unsupported shapes/dtypes.
    """
    if x.ndim < 1:
        raise ValueError(f'fused_rms_norm expects at least a 1D tensor, got {x.ndim}D')
    n_cols = x.shape[-1]
    if weight is not None:
        if weight.ndim != 1 or weight.shape[0] != n_cols:
            raise ValueError(
                f'fused_rms_norm weight must have shape ({n_cols},), got {tuple(weight.shape)}'
            )
    if x.numel() == 0:
        return x.clone()

    can_triton = (
        _triton_enabled()
        and x.is_cuda
        and x.dtype in _SUPPORTED_CUDA_DTYPES
        and 0 < n_cols <= _MAX_RMS_NORM_COLS
        and not _needs_autograd(x, weight)
        and (
            weight is None
            or (weight.is_cuda and weight.device == x.device and weight.dtype in _SUPPORTED_CUDA_DTYPES)
        )
    )
    if not can_triton:
        return _rms_norm_ref(x, weight, eps)

    x_2d = x.contiguous().view(-1, n_cols)
    n_rows = x_2d.shape[0]
    w_1d = weight.contiguous() if weight is not None else x_2d
    y_2d = torch.empty_like(x_2d)
    block_size = triton.next_power_of_2(n_cols)
    _rms_norm_kernel[(n_rows,)](
        x_2d,
        w_1d,
        y_2d,
        x_2d.stride(0),
        n_cols,
        float(eps),
        HAS_WEIGHT=(weight is not None),
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return y_2d.view(x.shape)


def _swiglu_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    out_dtype = torch.result_type(gate, up)
    return (F.silu(gate.float()) * up.float()).to(out_dtype)


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused SwiGLU activation: ``silu(gate) * up`` with FP32 accumulation.

    Uses a single-pass Polaris Wave64 Triton kernel (``num_warps=4``) on matching-shape CUDA/HIP
    inference tensors (saving 2 GDDR5 round-trips vs unfused ``silu(gate) * up``), and falls back
    to exact FP32-accumulated PyTorch on CPU, active autograd, broadcasting, or unsupported dtypes.
    """
    if gate.numel() == 0 or up.numel() == 0:
        return _swiglu_ref(gate, up)

    can_triton = (
        _triton_enabled()
        and gate.is_cuda
        and up.is_cuda
        and gate.device == up.device
        and gate.shape == up.shape
        and gate.dtype == up.dtype
        and gate.dtype in _SUPPORTED_CUDA_DTYPES
        and not _needs_autograd(gate, up)
    )
    if not can_triton:
        return _swiglu_ref(gate, up)

    g_flat = gate.contiguous().view(-1)
    u_flat = up.contiguous().view(-1)
    n_elements = g_flat.numel()
    out = torch.empty_like(g_flat)
    grid = (triton.cdiv(n_elements, _SWIGLU_BLOCK_SIZE),)
    _swiglu_kernel[grid](
        g_flat,
        u_flat,
        out,
        n_elements,
        BLOCK_SIZE=_SWIGLU_BLOCK_SIZE,
        num_warps=4,
    )
    return out.view(gate.shape)


def _rope_ref(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    head_dim = x.shape[-1]
    half = head_dim // 2
    x_f32 = x.float()
    x1 = x_f32[..., :half]
    x2 = x_f32[..., half:]
    c_f32 = cos.float()
    s_f32 = sin.float()
    if c_f32.shape[-1] == head_dim:
        c1, c2 = c_f32[..., :half], c_f32[..., half:]
        s1, s2 = s_f32[..., :half], s_f32[..., half:]
    else:
        c1 = c2 = c_f32
        s1 = s2 = s_f32
    out1 = x1 * c1 - x2 * s1
    out2 = x2 * c2 + x1 * s2
    return torch.cat((out1, out2), dim=-1).to(x.dtype)


def _extract_rope_4d_strides(tensor: torch.Tensor, target_bhs: tuple[int, int, int], last_dim: int):
    """Validate right-aligned broadcast of cos/sin against (B, H, S, last_dim) and return (sb, sh, ss)."""
    if tensor.ndim < 1 or tensor.ndim > 4 or tensor.shape[-1] != last_dim:
        return None
    pad = 4 - tensor.ndim
    shape = (1,) * pad + tuple(tensor.shape)
    strides = (0,) * pad + tuple(tensor.stride())
    for i in range(3):
        if shape[i] not in (1, target_bhs[i]):
            return None
    if strides[3] != 1 or any(strides[i] < 0 for i in range(3) if shape[i] > 1):
        tensor = tensor.contiguous()
        strides = (0,) * pad + tuple(tensor.stride())
    sb = 0 if shape[0] == 1 else strides[0]
    sh = 0 if shape[1] == 1 else strides[1]
    ss = 0 if shape[2] == 1 else strides[2]
    return tensor, sb, sh, ss


def fused_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Fused NeoX half-split Rotary Positional Embedding (RoPE) with FP32 accumulation.

    Computes ``[x1 * cos - x2 * sin, x2 * cos + x1 * sin]`` where ``x1 = x[..., :D//2]`` and
    ``x2 = x[..., D//2:]``. Accepts ``cos``/``sin`` with last dimension ``D//2`` or ``D``
    (full duplicated NeoX width) and arbitrary PyTorch-broadcastable leading dimensions.

    Uses a Polaris Wave64 Triton kernel (``num_warps=4``) on 2D/3D/4D CUDA/HIP inference tensors
    with ``D//2 <= 4096``, and falls back to exact FP32-accumulated PyTorch on CPU, active
    autograd, or unsupported shapes/dtypes.
    """
    if x.ndim < 1:
        raise ValueError(f'fused_rope expects at least a 1D tensor, got {x.ndim}D')
    head_dim = x.shape[-1]
    if head_dim % 2 != 0:
        raise ValueError(f'fused_rope requires an even last dimension, got {head_dim}')
    half = head_dim // 2
    if cos.shape != sin.shape:
        raise ValueError(f'cos and sin must have the same shape, got {tuple(cos.shape)} and {tuple(sin.shape)}')
    if cos.ndim < 1 or cos.shape[-1] not in (half, head_dim):
        raise ValueError(
            f'cos/sin last dimension must be D//2 ({half}) or D ({head_dim}), got {cos.shape[-1] if cos.ndim else ()}'
        )
    if x.numel() == 0 or head_dim == 0:
        return x.clone()

    can_triton = (
        _triton_enabled()
        and x.is_cuda
        and cos.is_cuda
        and sin.is_cuda
        and x.device == cos.device
        and x.device == sin.device
        and x.dtype in _SUPPORTED_CUDA_DTYPES
        and cos.dtype in _SUPPORTED_CUDA_DTYPES
        and sin.dtype in _SUPPORTED_CUDA_DTYPES
        and 1 <= x.ndim <= 4
        and 0 < half <= _MAX_ROPE_HALF_DIM
        and not _needs_autograd(x, cos, sin)
    )
    if not can_triton:
        return _rope_ref(x, cos, sin)

    pad = 4 - x.ndim
    x_4d = x.view((1,) * pad + tuple(x.shape)) if pad > 0 else x
    if x_4d.stride(-1) != 1 or any(s < 0 for s in x_4d.stride()):
        x_4d = x_4d.contiguous()
    B, H, S, _ = x_4d.shape
    last_cs = cos.shape[-1]

    c_prep = _extract_rope_4d_strides(cos, (B, H, S), last_cs)
    s_prep = _extract_rope_4d_strides(sin, (B, H, S), last_cs)
    if c_prep is None or s_prep is None:
        return _rope_ref(x, cos, sin)

    c_t, c_sb, c_sh, c_ss = c_prep
    s_t, s_sb, s_sh, s_ss = s_prep
    out_4d = torch.empty((B, H, S, head_dim), dtype=x.dtype, device=x.device)

    xs = x_4d.stride()
    os_ = out_4d.stride()
    block_half = triton.next_power_of_2(half)
    _rope_kernel[(S, B * H)](
        x_4d,
        c_t,
        s_t,
        out_4d,
        H,
        half,
        xs[0],
        xs[1],
        xs[2],
        c_sb,
        c_sh,
        c_ss,
        s_sb,
        s_sh,
        s_ss,
        os_[0],
        os_[1],
        os_[2],
        FULL_COS_SIN=(last_cs == head_dim),
        BLOCK_HALF=block_half,
        num_warps=4,
    )
    return out_4d.view(x.shape)
