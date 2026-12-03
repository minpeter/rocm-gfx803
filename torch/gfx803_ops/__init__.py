"""GPU kernels and workarounds for the gfx803 torch/torchvision build, written in plain PyTorch and registered for the
CUDA (HIP) dispatch key. Import this module once before running a model."""
import functools
import os

import torch
import torch.nn.functional as F

from . import _flash_attn, _fused_ops, _w4a16
from ._fused_ops import fused_layer_norm, fused_rms_norm, fused_rope, fused_swiglu
from ._w4a16 import W4A16Linear, dequantize_w4a16, quantize_w4a16, w4a16_linear
from .auto_patch import FusedRMSNormWrapper, OptimizationReport, optimize_model

_tv_lib = None
_deform_registered = False


def deform_conv2d(input, weight, offset, mask, bias, stride_h, stride_w, pad_h, pad_w, dil_h, dil_w,
                  n_weight_grps, n_offset_grps, use_mask):
    """torchvision::deform_conv2d forward (DCNv1 / DCNv2 with mask), same semantics as the CPU kernel.

    Each kernel tap k = (i, j) of output pixel (y, x) samples the input bilinearly at
    (y * stride_h - pad_h + i * dil_h + dy, x * stride_w - pad_w + j * dil_w + dx), zero outside the image, where
    (dy, dx) = offset[:, 2 k : 2 k + 2] of its offset group. All taps go through one grid_sample (align_corners=True
    maps integer coordinates to pixel centres), then the samples are contracted with the weight as an im2col matmul."""
    batch, channels, height, width = input.shape
    out_channels, _, kernel_h, kernel_w = weight.shape
    out_h, out_w = offset.shape[-2:]
    taps = kernel_h * kernel_w
    groups = n_offset_grps
    offset = offset.view(batch, groups, taps, 2, out_h, out_w).to(torch.float32)

    tap_i = torch.arange(kernel_h, device=input.device).repeat_interleave(kernel_w) * dil_h
    tap_j = torch.arange(kernel_w, device=input.device).repeat(kernel_h) * dil_w
    base_y = torch.arange(out_h, device=input.device) * stride_h - pad_h
    base_x = torch.arange(out_w, device=input.device) * stride_w - pad_w
    sample_y = base_y.view(1, 1, 1, out_h, 1) + tap_i.view(1, 1, taps, 1, 1) + offset[:, :, :, 0]
    sample_x = base_x.view(1, 1, 1, 1, out_w) + tap_j.view(1, 1, taps, 1, 1) + offset[:, :, :, 1]
    grid = torch.stack([sample_x * (2 / max(width - 1, 1)) - 1, sample_y * (2 / max(height - 1, 1)) - 1], dim=-1)
    grid = grid.permute(0, 1, 3, 2, 4, 5).reshape(batch * groups, out_h, taps * out_w, 2)

    group_input = input.reshape(batch * groups, channels // groups, height, width)
    samples = F.grid_sample(group_input, grid.to(input.dtype), mode='bilinear', padding_mode='zeros',
                            align_corners=True)
    samples = samples.view(batch, groups, channels // groups, out_h, taps, out_w)
    if use_mask:
        tap_mask = mask.view(batch, groups, taps, out_h, out_w).permute(0, 1, 3, 2, 4).unsqueeze(2)
        samples = samples * tap_mask.to(samples.dtype)
    columns = samples.permute(0, 1, 2, 4, 3, 5).reshape(batch, n_weight_grps, channels // n_weight_grps * taps,
                                                         out_h * out_w)
    weight = weight.reshape(n_weight_grps, out_channels // n_weight_grps, -1)
    out = torch.einsum('gok,bgkl->bgol', weight, columns).reshape(batch, out_channels, out_h, out_w)
    return out + bias.view(1, -1, 1, 1)


def _register_torchvision():
    """Register torchvision::deform_conv2d on the CUDA (HIP) dispatch key once torchvision is available."""
    global _tv_lib, _deform_registered
    if _deform_registered:
        return
    try:
        import torchvision  # noqa: F401  (defines the torchvision::deform_conv2d schema)
    except ImportError:
        return
    _tv_lib = torch.library.Library('torchvision', 'IMPL')
    _tv_lib.impl('deform_conv2d', deform_conv2d, 'CUDA')
    _deform_registered = True


_register_torchvision()


def sort_topk(self, k, dim=-1, largest=True, sorted=True):
    """Sort-backed aten::topk for gfx803.

    On unpatched ROCm 10.1 / PyTorch 2.14 (Schaka/rocm-gfx803 PR #8), both WarpMergeSortTopK and
    sbtopk::gatherTopK trigger a page-0 GPU VM fault (hipErrorIllegalAddress) on small inputs such as
    float32 [2, 4], k=2. Delegating to GPU torch.sort avoids the fault while preserving values, indices,
    and AutogradCUDA backward parity. Boolean tensors sort via uint8 because ROCm sort rejects bool."""
    if self.ndim == 0:
        if dim not in (0, -1):
            raise IndexError(f'Dimension out of range (expected to be in range of [-1, 0], but got {dim})')
        if k < 0 or k > 1:
            raise RuntimeError('selected index k out of range')
        return self.clone(), torch.zeros((), dtype=torch.int64, device=self.device)
    d = dim + self.ndim if dim < 0 else dim
    if d < 0 or d >= self.ndim:
        raise IndexError(
            f'Dimension out of range (expected to be in range of [{-self.ndim}, {self.ndim - 1}], but got {dim})'
        )
    if k < 0 or k > self.shape[d]:
        raise RuntimeError('selected index k out of range')
    if k == 0 or self.numel() == 0:
        out_shape = list(self.shape)
        out_shape[d] = k
        return self.new_empty(out_shape), torch.empty(out_shape, dtype=torch.int64, device=self.device)
    if self.dtype == torch.bool:
        values, indices = torch.sort(self.to(torch.uint8), dim=d, descending=largest, stable=True)
        values = values.to(torch.bool)
    else:
        values, indices = torch.sort(self, dim=d, descending=largest, stable=True)
    return values.narrow(d, 0, k).contiguous(), indices.narrow(d, 0, k).contiguous()


def sort_topk_out(self, k, dim=-1, largest=True, sorted=True, *, values, indices):
    v, i = sort_topk(self, k, dim=dim, largest=largest, sorted=sorted)
    values.resize_(v.shape).copy_(v)
    indices.resize_(i.shape).copy_(i)
    return values, indices


if torch.version.hip is not None:
    _aten_lib = torch.library.Library('aten', 'IMPL')
    _aten_lib.impl('topk', sort_topk, 'CUDA')
    _aten_lib.impl('topk.values', sort_topk_out, 'CUDA')

_original_sdpa = F.scaled_dot_product_attention
# GFX803_SDPA_BUDGET_MB lowers it when the weights leave little VRAM (Hunyuan3D-2.1's 3.3B DiT: 6.4 GB of 8).
SCORE_BUDGET_BYTES = int(os.environ.get('GFX803_SDPA_BUDGET_MB', '256')) * 2**20


def chunked_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False,
                 half=False):
    """Scaled dot-product attention for gfx803.

    First tries the native Polaris Wave64 FlashAttention-2 HIP kernel (``_flash_attn``) whenever
    eligible (CUDA fp16/fp32, ``D <= 128``, ``dropout_p == 0``, inference / no active autograd;
    supports GQA, causal masking, and broadcastable additive/bool ``attn_mask`` with O(N) VRAM).
    Otherwise falls back to the block-chunked PyTorch matmul path (capped to ``SCORE_BUDGET_BYTES``)
    or upstream ``_original_sdpa``."""
    native = _flash_attn.try_native_flash_attn(
        query, key, value,
        attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal,
        scale=scale, enable_gqa=enable_gqa,
    )
    if native is not None:
        return native
    if not query.is_cuda or dropout_p or is_causal or enable_gqa or query.dim() != 4:
        return _original_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal,
                              scale=scale, enable_gqa=enable_gqa)
    batch, heads, length, _ = query.shape
    compute = torch.float16 if half else torch.float32
    per_query = batch * heads * key.shape[-2] * (2 if half else 4)
    block = max(1, SCORE_BUDGET_BYTES // per_query)
    if block >= length and not half:
        return _original_sdpa(query, key, value, attn_mask=attn_mask, scale=scale)
    scale = query.shape[-1] ** -0.5 if scale is None else scale
    out = torch.empty(*query.shape[:-1], value.shape[-1], dtype=query.dtype, device=query.device)
    key_t = key.transpose(-1, -2).to(compute)
    value = value.to(compute)
    for start in range(0, length, block):
        q_block = query[..., start:start + block, :]
        scores = torch.matmul((q_block * scale).to(compute), key_t)
        if half and not torch.isfinite(scores).all():
            scores = torch.matmul(q_block.float() * scale, key_t.float())
        if attn_mask is not None:
            mask = attn_mask[..., start:start + block, :] if attn_mask.shape[-2] == length else attn_mask
            scores = scores.masked_fill(~mask, float('-inf')) if mask.dtype == torch.bool else scores + mask
        out[..., start:start + block, :] = torch.matmul(scores.softmax(-1).to(compute), value).to(query.dtype)
    return out


def install_sdpa(half=True):
    """Route torch.nn.functional.scaled_dot_product_attention (looked up at call time by transformers and Idol)
    through chunked_sdpa, in fp16 (half=True) or fp32."""
    F.scaled_dot_product_attention = functools.partial(chunked_sdpa, half=half)
