"""Polaris (gfx803) Wave64 fused transformer ops with 3-tier dispatch.

Public ops exported via ``gfx803_ops``:
  - ``fused_rms_norm(x, weight, eps=1e-6)``
  - ``fused_layer_norm(x, weight=None, bias=None, eps=1e-5)``
  - ``fused_swiglu(gate, up)``
  - ``fused_rope(x, cos, sin)``

Dispatch order (per call):
  1. **Native HIP Wave64** (``libgfx803_fused_ops.so`` via ``ctypes.CDLL``, 0 ms JIT,
     zero ``libtorch`` ABI dependency) for eligible CUDA/HIP FP16/FP32 inference tensors.
  2. **Triton Wave64** (``num_warps=4``, FP32 accumulation) when native is disabled or
     unavailable and Triton is installed.
  3. **Exact FP32-accumulated PyTorch fallback** on CPU, active autograd
     (``requires_grad`` under ``torch.is_grad_enabled()``), unsupported dtypes/broadcasts,
     or when both native and Triton backends are disabled.

Environment variables:
  GFX803_DISABLE_NATIVE_FUSED_OPS=1   Disable native HIP kernel dispatch.
  GFX803_FUSED_OPS_LIB=/path/to/.so   Override ``libgfx803_fused_ops.so`` lookup path.
  GFX803_DISABLE_TRITON_OPS=1         Disable Triton Wave64 fallback kernels.
"""

import ctypes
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
_INT32_MAX = 0x7FFFFFFF

_LIB = None
_LOAD_ATTEMPTED = False
_LOADED_PATH = None


def _candidate_paths() -> list[str]:
    paths: list[str] = []
    env_path = os.environ.get('GFX803_FUSED_OPS_LIB')
    if env_path:
        paths.append(env_path)
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    paths.append(os.path.join(pkg_dir, 'libgfx803_fused_ops.so'))
    paths.append('/opt/rocr-r800/lib/libgfx803_fused_ops.so')
    paths.append('/opt/rocm/lib/libgfx803_fused_ops.so')
    return paths


def _configure_signatures(lib: ctypes.CDLL) -> None:
    rms_argtypes = [
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # weight (nullable)
        ctypes.c_void_p,  # out
        ctypes.c_int,     # rows
        ctypes.c_int,     # cols
        ctypes.c_float,   # eps
        ctypes.c_void_p,  # hip_stream
    ]
    ln_argtypes = [
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # weight (nullable)
        ctypes.c_void_p,  # bias (nullable)
        ctypes.c_void_p,  # out
        ctypes.c_int,     # rows
        ctypes.c_int,     # cols
        ctypes.c_float,   # eps
        ctypes.c_void_p,  # hip_stream
    ]
    swiglu_argtypes = [
        ctypes.c_void_p,  # gate
        ctypes.c_void_p,  # up
        ctypes.c_void_p,  # out
        ctypes.c_int64,   # numel
        ctypes.c_void_p,  # hip_stream
    ]
    rope_argtypes = [
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # cos
        ctypes.c_void_p,  # sin
        ctypes.c_void_p,  # out
        ctypes.c_int,     # total_rows
        ctypes.c_int,     # seq_len
        ctypes.c_int,     # head_dim
        ctypes.c_int,     # cos_stride_row
        ctypes.c_int,     # cos_has_full_dim
        ctypes.c_void_p,  # hip_stream
    ]

    for name in ('gfx803_rms_norm_f16', 'gfx803_rms_norm_f32'):
        fn = getattr(lib, name)
        fn.argtypes = rms_argtypes
        fn.restype = ctypes.c_int

    for name in ('gfx803_layer_norm_f16', 'gfx803_layer_norm_f32'):
        fn = getattr(lib, name)
        fn.argtypes = ln_argtypes
        fn.restype = ctypes.c_int

    for name in ('gfx803_swiglu_f16', 'gfx803_swiglu_f32'):
        fn = getattr(lib, name)
        fn.argtypes = swiglu_argtypes
        fn.restype = ctypes.c_int

    for name in ('gfx803_rope_f16', 'gfx803_rope_f32'):
        fn = getattr(lib, name)
        fn.argtypes = rope_argtypes
        fn.restype = ctypes.c_int


def _load_library() -> ctypes.CDLL | None:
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


def _native_enabled() -> bool:
    return os.environ.get('GFX803_DISABLE_NATIVE_FUSED_OPS', '0') != '1'


def is_available() -> bool:
    """Return True if the native fused ops HIP shared library is loaded and enabled."""
    if not _native_enabled():
        return False
    return _load_library() is not None


def library_path() -> str | None:
    """Return the loaded native shared library path, or None if unavailable."""
    _load_library()
    return _LOADED_PATH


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
    def _layer_norm_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        y_ptr,
        stride_row,
        n_cols,
        eps,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        offs = row * stride_row + cols

        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / n_cols
        diff = tl.where(mask, x - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / n_cols
        inv_std = tl.rsqrt(var + eps)
        y = diff * inv_std
        if HAS_WEIGHT:
            w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = y * w
        if HAS_BIAS:
            b = tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = y + b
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


# ---------------------------------------------------------------------------
# 1. RMSNorm
# ---------------------------------------------------------------------------


def _rms_norm_ref(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    x_f32 = x.float()
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = x_f32 * inv_rms
    if weight is not None:
        out = out * weight.float()
    return out.to(x.dtype)


def _try_native_rms_norm(
    x: torch.Tensor, weight: torch.Tensor | None, eps: float
) -> torch.Tensor | None:
    if not _native_enabled() or not x.is_cuda or x.dtype not in _SUPPORTED_CUDA_DTYPES:
        return None
    if _needs_autograd(x, weight):
        return None
    if weight is not None and (
        not weight.is_cuda or weight.device != x.device or weight.dtype != x.dtype
    ):
        return None
    n_cols = x.shape[-1]
    n_rows = x.numel() // n_cols
    if n_cols <= 0 or n_cols > _INT32_MAX or n_rows <= 0 or n_rows > _INT32_MAX:
        return None
    lib = _load_library()
    if lib is None:
        return None

    x_2d = x.contiguous().view(n_rows, n_cols)
    w_1d = weight.contiguous() if weight is not None else None
    y_2d = torch.empty_like(x_2d)
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
    fn = lib.gfx803_rms_norm_f16 if x.dtype == torch.float16 else lib.gfx803_rms_norm_f32
    rc = fn(
        ctypes.c_void_p(x_2d.data_ptr()),
        ctypes.c_void_p(w_1d.data_ptr()) if w_1d is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(y_2d.data_ptr()),
        n_rows,
        n_cols,
        float(eps),
        stream_ptr,
    )
    if rc != 0:
        return None
    return y_2d.view(x.shape)


def fused_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm over the last dimension with FP32 variance accumulation.

    Dispatches to the zero-JIT native Polaris Wave64 HIP kernel (``libgfx803_fused_ops.so``)
    on CUDA/HIP FP16/FP32 inference tensors, falls back to Triton Wave64 if native is disabled
    or unavailable, and finally falls back to exact FP32-accumulated PyTorch on CPU, active
    autograd, or unsupported dtypes/shapes.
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

    native = _try_native_rms_norm(x, weight, eps)
    if native is not None:
        return native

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


# ---------------------------------------------------------------------------
# 2. LayerNorm
# ---------------------------------------------------------------------------


def _layer_norm_ref(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    x_f32 = x.float()
    w_f32 = weight.float() if weight is not None else None
    b_f32 = bias.float() if bias is not None else None
    return F.layer_norm(x_f32, (x.shape[-1],), w_f32, b_f32, eps).to(x.dtype)


def _try_native_layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
) -> torch.Tensor | None:
    if not _native_enabled() or not x.is_cuda or x.dtype not in _SUPPORTED_CUDA_DTYPES:
        return None
    if _needs_autograd(x, weight, bias):
        return None
    if weight is not None and (
        not weight.is_cuda or weight.device != x.device or weight.dtype != x.dtype
    ):
        return None
    if bias is not None and (
        not bias.is_cuda or bias.device != x.device or bias.dtype != x.dtype
    ):
        return None
    n_cols = x.shape[-1]
    n_rows = x.numel() // n_cols
    if n_cols <= 0 or n_cols > _INT32_MAX or n_rows <= 0 or n_rows > _INT32_MAX:
        return None
    lib = _load_library()
    if lib is None:
        return None

    x_2d = x.contiguous().view(n_rows, n_cols)
    w_1d = weight.contiguous() if weight is not None else None
    b_1d = bias.contiguous() if bias is not None else None
    y_2d = torch.empty_like(x_2d)
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
    fn = lib.gfx803_layer_norm_f16 if x.dtype == torch.float16 else lib.gfx803_layer_norm_f32
    rc = fn(
        ctypes.c_void_p(x_2d.data_ptr()),
        ctypes.c_void_p(w_1d.data_ptr()) if w_1d is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(b_1d.data_ptr()) if b_1d is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(y_2d.data_ptr()),
        n_rows,
        n_cols,
        float(eps),
        stream_ptr,
    )
    if rc != 0:
        return None
    return y_2d.view(x.shape)


def fused_layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """LayerNorm over the last dimension with FP32 mean/variance accumulation.

    Dispatches to the zero-JIT native Polaris Wave64 HIP kernel (``libgfx803_fused_ops.so``)
    on CUDA/HIP FP16/FP32 inference tensors, falls back to Triton Wave64 if native is disabled
    or unavailable, and finally falls back to exact FP32-accumulated PyTorch on CPU, active
    autograd, or unsupported dtypes/shapes.
    """
    if x.ndim < 1:
        raise ValueError(f'fused_layer_norm expects at least a 1D tensor, got {x.ndim}D')
    n_cols = x.shape[-1]
    if weight is not None:
        if weight.ndim != 1 or weight.shape[0] != n_cols:
            raise ValueError(
                f'fused_layer_norm weight must have shape ({n_cols},), got {tuple(weight.shape)}'
            )
    if bias is not None:
        if bias.ndim != 1 or bias.shape[0] != n_cols:
            raise ValueError(
                f'fused_layer_norm bias must have shape ({n_cols},), got {tuple(bias.shape)}'
            )
    if x.numel() == 0:
        return x.clone()

    native = _try_native_layer_norm(x, weight, bias, eps)
    if native is not None:
        return native

    can_triton = (
        _triton_enabled()
        and x.is_cuda
        and x.dtype in _SUPPORTED_CUDA_DTYPES
        and 0 < n_cols <= _MAX_RMS_NORM_COLS
        and not _needs_autograd(x, weight, bias)
        and (
            weight is None
            or (weight.is_cuda and weight.device == x.device and weight.dtype in _SUPPORTED_CUDA_DTYPES)
        )
        and (
            bias is None
            or (bias.is_cuda and bias.device == x.device and bias.dtype in _SUPPORTED_CUDA_DTYPES)
        )
    )
    if not can_triton:
        return _layer_norm_ref(x, weight, bias, eps)

    x_2d = x.contiguous().view(-1, n_cols)
    n_rows = x_2d.shape[0]
    w_1d = weight.contiguous() if weight is not None else x_2d
    b_1d = bias.contiguous() if bias is not None else x_2d
    y_2d = torch.empty_like(x_2d)
    block_size = triton.next_power_of_2(n_cols)
    _layer_norm_kernel[(n_rows,)](
        x_2d,
        w_1d,
        b_1d,
        y_2d,
        x_2d.stride(0),
        n_cols,
        float(eps),
        HAS_WEIGHT=(weight is not None),
        HAS_BIAS=(bias is not None),
        BLOCK_SIZE=block_size,
        num_warps=4,
    )
    return y_2d.view(x.shape)


# ---------------------------------------------------------------------------
# 3. SwiGLU
# ---------------------------------------------------------------------------


def _swiglu_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    out_dtype = torch.result_type(gate, up)
    return (F.silu(gate.float()) * up.float()).to(out_dtype)


def _try_native_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor | None:
    if (
        not _native_enabled()
        or not gate.is_cuda
        or not up.is_cuda
        or gate.device != up.device
        or gate.shape != up.shape
        or gate.dtype != up.dtype
        or gate.dtype not in _SUPPORTED_CUDA_DTYPES
        or _needs_autograd(gate, up)
    ):
        return None
    lib = _load_library()
    if lib is None:
        return None

    g_flat = gate.contiguous().view(-1)
    u_flat = up.contiguous().view(-1)
    n_elements = g_flat.numel()
    out = torch.empty_like(g_flat)
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(gate.device).cuda_stream)
    fn = lib.gfx803_swiglu_f16 if gate.dtype == torch.float16 else lib.gfx803_swiglu_f32
    rc = fn(
        ctypes.c_void_p(g_flat.data_ptr()),
        ctypes.c_void_p(u_flat.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        int(n_elements),
        stream_ptr,
    )
    if rc != 0:
        return None
    return out.view(gate.shape)


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused SwiGLU activation: ``silu(gate) * up`` with FP32 accumulation.

    Dispatches to the zero-JIT native Polaris Wave64 HIP kernel (``libgfx803_fused_ops.so``)
    on matching-shape CUDA/HIP FP16/FP32 inference tensors, falls back to Triton Wave64 if
    native is disabled or unavailable, and finally falls back to exact FP32-accumulated PyTorch
    on CPU, active autograd, broadcasting, or unsupported dtypes.
    """
    if gate.numel() == 0 or up.numel() == 0:
        return _swiglu_ref(gate, up)

    native = _try_native_swiglu(gate, up)
    if native is not None:
        return native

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


# ---------------------------------------------------------------------------
# 4. NeoX half-split RoPE
# ---------------------------------------------------------------------------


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


def _try_native_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor | None:
    if (
        not _native_enabled()
        or not x.is_cuda
        or not cos.is_cuda
        or not sin.is_cuda
        or x.device != cos.device
        or x.device != sin.device
        or x.dtype not in _SUPPORTED_CUDA_DTYPES
        or cos.dtype != x.dtype
        or sin.dtype != x.dtype
        or _needs_autograd(x, cos, sin)
    ):
        return None

    head_dim = x.shape[-1]
    last_cs = cos.shape[-1]
    cos_has_full_dim = 1 if last_cs == head_dim else 0

    x_lead = tuple(x.shape[:-1])
    cs_lead = tuple(cos.shape[:-1])
    if len(cs_lead) > len(x_lead):
        extra = len(cs_lead) - len(x_lead)
        if any(d != 1 for d in cs_lead[:extra]):
            return None
        cs_lead = cs_lead[extra:]

    cs_pad = (1,) * (len(x_lead) - len(cs_lead)) + cs_lead
    for i, d_x in enumerate(x_lead):
        if cs_pad[i] not in (1, d_x):
            return None

    total_rows = 1
    for d in x_lead:
        total_rows *= d
    if total_rows <= 0 or total_rows > _INT32_MAX or head_dim <= 0 or head_dim > _INT32_MAX:
        return None

    # Check if cs_pad matches (1, ..., 1, x_lead[k], ..., x_lead[-1]) -> single launch via row % seq_len.
    first_non_one = next((i for i, d in enumerate(cs_pad) if d != 1), len(cs_pad))
    suffix_match = all(cs_pad[i] == x_lead[i] for i in range(first_non_one, len(x_lead)))

    # Also support common HF transformers 4D batch-varying RoPE: x=(B, H, S, D), cos=(B, 1, S, D_cs).
    batch_head_broadcast = (
        not suffix_match
        and len(x_lead) == 3
        and cs_pad[0] == x_lead[0]
        and cs_pad[1] == 1
        and cs_pad[2] == x_lead[2]
        and x_lead[0] <= 16
    )
    if not suffix_match and not batch_head_broadcast:
        return None

    lib = _load_library()
    if lib is None:
        return None

    x_c = x.contiguous()
    c_c = cos.contiguous()
    s_c = sin.contiguous()
    out = torch.empty_like(x_c)
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
    fn = lib.gfx803_rope_f16 if x.dtype == torch.float16 else lib.gfx803_rope_f32

    if suffix_match:
        seq_len = 1
        for d in x_lead[first_non_one:]:
            seq_len *= d
        cos_stride_row = 0 if seq_len == 1 else last_cs
        rc = fn(
            ctypes.c_void_p(x_c.data_ptr()),
            ctypes.c_void_p(c_c.data_ptr()),
            ctypes.c_void_p(s_c.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            total_rows,
            seq_len,
            head_dim,
            cos_stride_row,
            cos_has_full_dim,
            stream_ptr,
        )
        if rc != 0:
            return None
        return out.view(x.shape)

    B, H, S = x_lead
    rows_b = H * S
    c_3d = c_c.view(B, S, last_cs)
    s_3d = s_c.view(B, S, last_cs)
    cos_stride_row = 0 if S == 1 else last_cs
    for b in range(B):
        rc = fn(
            ctypes.c_void_p(x_c[b].data_ptr()),
            ctypes.c_void_p(c_3d[b].data_ptr()),
            ctypes.c_void_p(s_3d[b].data_ptr()),
            ctypes.c_void_p(out[b].data_ptr()),
            rows_b,
            S,
            head_dim,
            cos_stride_row,
            cos_has_full_dim,
            stream_ptr,
        )
        if rc != 0:
            return None
    return out.view(x.shape)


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

    Dispatches to the zero-JIT native Polaris Wave64 HIP kernel (``libgfx803_fused_ops.so``)
    on CUDA/HIP FP16/FP32 inference tensors, falls back to Triton Wave64 if native is disabled
    or unavailable, and finally falls back to exact FP32-accumulated PyTorch on CPU, active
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

    native = _try_native_rope(x, cos, sin)
    if native is not None:
        return native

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
