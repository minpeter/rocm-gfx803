"""ABI-independent ctypes wrapper for the native Polaris (gfx803) FlashAttention-2 + FlashDecoding HIP kernels.

Loads ``libgfx803_flash_attn.so`` via ``ctypes.CDLL`` and passes raw device pointers plus the
current HIP stream handle (``torch.cuda.current_stream().cuda_stream``), avoiding any ``libtorch``
C++ ABI dependency so the same compiled ``.so`` works across PyTorch 2.14, 2.15, and future builds.

Decode-regime calls (``Sq <= 8`` and effective ``Skv >= 128``) automatically dispatch inside the
native library to the Wave64 Split-KV FlashDecoding path (Pass 1 split-KV + Pass 2 LSE combine)
through the exact same C ABI.

Environment variables:
  GFX803_DISABLE_NATIVE_FLASH_ATTN=1   Disable native kernel dispatch (fall back to chunked/math SDPA).
  GFX803_DISABLE_FLASH_DECODE=1        Disable Split-KV FlashDecoding (force standard FA2 kernel).
  GFX803_FLASH_ATTN_LIB=/path/to/.so   Override shared library lookup path.
"""

import ctypes
import os

import torch

_LIB = None
_LOAD_ATTEMPTED = False
_LOADED_PATH = None

_INT32_MAX = 0x7FFFFFFF


def _candidate_paths():
    paths = []
    env_path = os.environ.get('GFX803_FLASH_ATTN_LIB')
    if env_path:
        paths.append(env_path)
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    paths.append(os.path.join(pkg_dir, 'libgfx803_flash_attn.so'))
    paths.append('/opt/rocr-r800/lib/libgfx803_flash_attn.so')
    paths.append('/opt/rocm/lib/libgfx803_flash_attn.so')
    return paths


def _configure_signatures(lib):
    contig_argtypes = [
        ctypes.c_void_p,  # Q
        ctypes.c_void_p,  # K
        ctypes.c_void_p,  # V
        ctypes.c_void_p,  # O
        ctypes.c_void_p,  # attn_mask
        ctypes.c_int,     # mask_is_f32 (0=f16, 1=f32, 2=bool/u8)
        ctypes.c_int,     # mask_b_stride
        ctypes.c_int,     # mask_h_stride
        ctypes.c_int,     # mask_sq_stride
        ctypes.c_int,     # B
        ctypes.c_int,     # Hq
        ctypes.c_int,     # Hkv
        ctypes.c_int,     # Sq
        ctypes.c_int,     # Skv
        ctypes.c_int,     # D
        ctypes.c_float,   # scale
        ctypes.c_int,     # is_causal
        ctypes.c_void_p,  # hip_stream
    ]
    strided_argtypes = [
        ctypes.c_void_p,  # Q
        ctypes.c_void_p,  # K
        ctypes.c_void_p,  # V
        ctypes.c_void_p,  # O
        ctypes.c_void_p,  # attn_mask
        ctypes.c_int,     # mask_dtype (0=f16, 1=f32, 2=bool/u8)
        ctypes.c_int,     # mask_b_stride
        ctypes.c_int,     # mask_h_stride
        ctypes.c_int,     # mask_sq_stride
        ctypes.c_int64,   # q_sb
        ctypes.c_int64,   # q_sh
        ctypes.c_int64,   # q_ss
        ctypes.c_int64,   # k_sb
        ctypes.c_int64,   # k_sh
        ctypes.c_int64,   # k_ss
        ctypes.c_int64,   # v_sb
        ctypes.c_int64,   # v_sh
        ctypes.c_int64,   # v_ss
        ctypes.c_int64,   # o_sb
        ctypes.c_int64,   # o_sh
        ctypes.c_int64,   # o_ss
        ctypes.c_int,     # B
        ctypes.c_int,     # Hq
        ctypes.c_int,     # Hkv
        ctypes.c_int,     # Sq
        ctypes.c_int,     # Skv
        ctypes.c_int,     # D
        ctypes.c_float,   # scale
        ctypes.c_int,     # is_causal
        ctypes.c_void_p,  # hip_stream
    ]

    for name in ('gfx803_flash_attn_fwd_f16', 'gfx803_flash_attn_fwd_f32'):
        fn = getattr(lib, name)
        fn.argtypes = contig_argtypes
        fn.restype = ctypes.c_int

    for name in ('gfx803_flash_attn_fwd_strided_f16', 'gfx803_flash_attn_fwd_strided_f32'):
        fn = getattr(lib, name)
        fn.argtypes = strided_argtypes
        fn.restype = ctypes.c_int


def _load_library():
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


def is_available():
    """Return True if the native FlashAttention-2 HIP shared library is loaded and enabled."""
    if os.environ.get('GFX803_DISABLE_NATIVE_FLASH_ATTN', '0') == '1':
        return False
    return _load_library() is not None


def library_path():
    """Return the loaded shared library path, or None if unavailable."""
    _load_library()
    return _LOADED_PATH


def is_flash_decode_enabled():
    """Return True if the Split-KV FlashDecoding decode path is enabled via environment."""
    return (
        os.environ.get('GFX803_DISABLE_NATIVE_FLASH_ATTN', '0') != '1'
        and os.environ.get('GFX803_DISABLE_FLASH_DECODE', '0') != '1'
    )


def will_use_flash_decode(query, key, is_causal=False):
    """Return True if ``(query, key)`` matches the native Split-KV FlashDecoding dispatch regime."""
    if not is_flash_decode_enabled():
        return False
    if query.dim() != 4 or key.dim() != 4:
        return False
    sq = int(query.shape[2])
    skv = int(key.shape[2])
    d = int(query.shape[3])
    if d <= 0 or d > 128 or sq <= 0 or sq > 8:
        return False
    eff_kv = min(sq, skv) if is_causal else skv
    return eff_kv >= 128


def _prepare_qkv(tensor):
    """Preserve zero-copy layout when last dim is unit-strided with non-negative strides."""
    strides = tensor.stride()
    if strides[-1] == 1 and strides[0] >= 0 and strides[1] >= 0 and strides[2] >= 0:
        return tensor
    return tensor.contiguous()


def _prepare_mask(attn_mask, device, B, Hq, Sq, Skv):
    """Validate and extract broadcast strides for attn_mask.

    Returns (mask_tensor, mask_dtype_code, b_stride, h_stride, sq_stride) or None if unsupported.
    """
    if not attn_mask.is_cuda or attn_mask.device != device:
        return None
    if attn_mask.dtype == torch.float16:
        mask_dtype = 0
    elif attn_mask.dtype == torch.float32:
        mask_dtype = 1
    elif attn_mask.dtype == torch.bool:
        mask_dtype = 2
    else:
        return None

    ndim = attn_mask.dim()
    if ndim < 2 or ndim > 4:
        return None

    pad = 4 - ndim
    shape = (1,) * pad + tuple(attn_mask.shape)
    target = (B, Hq, Sq, Skv)
    for dim_i in range(4):
        if shape[dim_i] not in (1, target[dim_i]):
            return None
    if shape[3] != Skv:
        return None

    strides = (0,) * pad + tuple(attn_mask.stride())
    if strides[3] != 1 or any(strides[i] < 0 for i in range(3) if shape[i] > 1):
        attn_mask = attn_mask.contiguous()
        strides = (0,) * pad + tuple(attn_mask.stride())

    b_stride = 0 if shape[0] == 1 else strides[0]
    h_stride = 0 if shape[1] == 1 else strides[1]
    sq_stride = 0 if shape[2] == 1 else strides[2]

    if b_stride > _INT32_MAX or h_stride > _INT32_MAX or sq_stride > _INT32_MAX:
        return None

    return attn_mask, mask_dtype, int(b_stride), int(h_stride), int(sq_stride)


def try_native_flash_attn(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
):
    """Run native Polaris gfx803 FlashAttention-2 forward if eligible, else return None.

    Returning None signals the caller (``chunked_sdpa``) to fall back cleanly to the Python
    chunked or upstream PyTorch SDPA path.
    """
    if os.environ.get('GFX803_DISABLE_NATIVE_FLASH_ATTN', '0') == '1':
        return None
    if dropout_p:
        return None
    if attn_mask is not None and is_causal:
        return None
    if not (query.is_cuda and key.is_cuda and value.is_cuda):
        return None
    if query.device != key.device or query.device != value.device:
        return None
    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
        return None
    if query.dtype not in (torch.float16, torch.float32):
        return None
    if key.dtype != query.dtype or value.dtype != query.dtype:
        return None
    if torch.is_grad_enabled() and (
        query.requires_grad
        or key.requires_grad
        or value.requires_grad
        or (attn_mask is not None and attn_mask.requires_grad)
    ):
        return None

    B, Hq, Sq, D = query.shape
    Bk, Hkv, Skv, Dk = key.shape
    Bv, Hv, Sv, Dv = value.shape
    if B != Bk or B != Bv or Hkv != Hv or Skv != Sv or D != Dk or D != Dv:
        return None
    if D <= 0 or D > 128 or B <= 0 or Hq <= 0 or Hkv <= 0 or Sq <= 0 or Skv <= 0:
        return None
    if Hq != Hkv:
        if not enable_gqa or (Hq % Hkv) != 0:
            return None

    lib = _load_library()
    if lib is None:
        return None

    mask_ptr = ctypes.c_void_p(0)
    mask_dtype = 0
    mask_b_stride = 0
    mask_h_stride = 0
    mask_sq_stride = 0
    mask_ref = None
    if attn_mask is not None:
        prepared_mask = _prepare_mask(attn_mask, query.device, B, Hq, Sq, Skv)
        if prepared_mask is None:
            return None
        mask_ref, mask_dtype, mask_b_stride, mask_h_stride, mask_sq_stride = prepared_mask
        mask_ptr = ctypes.c_void_p(mask_ref.data_ptr())

    q = _prepare_qkv(query)
    k = _prepare_qkv(key)
    v = _prepare_qkv(value)
    out = torch.empty((B, Hq, Sq, D), dtype=query.dtype, device=query.device)

    scale_f = float(D ** -0.5) if scale is None else float(scale)
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(query.device).cuda_stream)
    causal_flag = 1 if is_causal else 0

    if q.is_contiguous() and k.is_contiguous() and v.is_contiguous():
        fn = (
            lib.gfx803_flash_attn_fwd_f16
            if query.dtype == torch.float16
            else lib.gfx803_flash_attn_fwd_f32
        )
        rc = fn(
            ctypes.c_void_p(q.data_ptr()),
            ctypes.c_void_p(k.data_ptr()),
            ctypes.c_void_p(v.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            mask_ptr,
            mask_dtype,
            mask_b_stride,
            mask_h_stride,
            mask_sq_stride,
            B,
            Hq,
            Hkv,
            Sq,
            Skv,
            D,
            scale_f,
            causal_flag,
            stream_ptr,
        )
    else:
        fn = (
            lib.gfx803_flash_attn_fwd_strided_f16
            if query.dtype == torch.float16
            else lib.gfx803_flash_attn_fwd_strided_f32
        )
        qs = q.stride()
        ks = k.stride()
        vs = v.stride()
        os_ = out.stride()
        rc = fn(
            ctypes.c_void_p(q.data_ptr()),
            ctypes.c_void_p(k.data_ptr()),
            ctypes.c_void_p(v.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            mask_ptr,
            mask_dtype,
            mask_b_stride,
            mask_h_stride,
            mask_sq_stride,
            qs[0],
            qs[1],
            qs[2],
            ks[0],
            ks[1],
            ks[2],
            vs[0],
            vs[1],
            vs[2],
            os_[0],
            os_[1],
            os_[2],
            B,
            Hq,
            Hkv,
            Sq,
            Skv,
            D,
            scale_f,
            causal_flag,
            stream_ptr,
        )

    if rc != 0:
        return None
    return out
