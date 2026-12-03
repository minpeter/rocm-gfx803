import functools
import os
import sys
import unittest

import torch
import torch.nn.functional as F

try:
    from torchvision.ops import deform_conv2d
except ImportError:
    deform_conv2d = None

import gfx803_ops  # noqa: F401


def check(batch, channels, out_channels, size, kernel, stride, pad, dil, weight_groups, offset_groups, use_mask):
    torch.manual_seed(0)
    x = torch.randn(batch, channels, size, size)
    w = torch.randn(out_channels, channels // weight_groups, kernel, kernel)
    out_size = (size + 2 * pad - dil * (kernel - 1) - 1) // stride + 1
    offset = torch.randn(batch, 2 * offset_groups * kernel * kernel, out_size, out_size) * 2
    mask = torch.rand(batch, offset_groups * kernel * kernel, out_size, out_size) if use_mask else None
    b = torch.randn(out_channels)
    expected = deform_conv2d(x, offset, w, b, (stride, stride), (pad, pad), (dil, dil), mask)
    gpu = lambda t: None if t is None else t.cuda()
    actual = deform_conv2d(gpu(x), gpu(offset), gpu(w), gpu(b), (stride, stride), (pad, pad), (dil, dil),
                           gpu(mask)).cpu()
    error = ((actual - expected).abs().max() / expected.abs().max()).item()
    assert error < 1e-5, error
    return error


def test_deform_conv2d_matches_cpu():
    cases = [
        (2, 8, 16, 13, 3, 1, 1, 1, 1, 1, True),
        (1, 12, 6, 17, 3, 2, 2, 2, 3, 2, True),
        (2, 8, 8, 9, 1, 1, 0, 1, 1, 1, False),
        (1, 16, 16, 20, 7, 1, 3, 1, 1, 4, False),
    ]
    for case in cases:
        print(case, check(*case))


def test_chunked_sdpa_matches_full_attention():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 4, 3000, 64, device='cuda') for _ in range(3))
    mask = torch.rand(2, 1, 3000, 3000, device='cuda') > 0.1
    budget = gfx803_ops.SCORE_BUDGET_BYTES
    gfx803_ops.SCORE_BUDGET_BYTES = 16 * 2**20
    try:
        for attn_mask in (None, mask):
            expected = gfx803_ops._original_sdpa(q, k, v, attn_mask=attn_mask)
            for half, tolerance in ((False, 1e-5), (True, 2e-3)):
                actual = gfx803_ops.chunked_sdpa(q, k, v, attn_mask=attn_mask, half=half)
                error = ((actual - expected).abs().max() / expected.abs().max()).item()
                print('sdpa mask', attn_mask is not None, 'half', half, error)
                assert error < tolerance, error
    finally:
        gfx803_ops.SCORE_BUDGET_BYTES = budget


def test_chunked_sdpa_routing_and_guards():
    """Verify Python chunked_sdpa fallback routing boundaries, additive masks, and fp16 overflow fp32 fallback."""
    torch.manual_seed(0)
    calls = []
    real_orig = gfx803_ops._original_sdpa

    def spy_sdpa(*args, **kwargs):
        calls.append(len(calls))
        return real_orig(*args, **kwargs)

    budget = gfx803_ops.SCORE_BUDGET_BYTES
    prev_disable = os.environ.get('GFX803_DISABLE_NATIVE_FLASH_ATTN')
    os.environ['GFX803_DISABLE_NATIVE_FLASH_ATTN'] = '1'
    gfx803_ops._original_sdpa = spy_sdpa
    try:
        # 1. Guard cases that must delegate to _original_sdpa when native FA2 is disabled.
        q_cpu, k_cpu, v_cpu = (torch.randn(1, 2, 16, 32) for _ in range(3))
        gfx803_ops.chunked_sdpa(q_cpu, k_cpu, v_cpu, half=True)
        assert len(calls) == 1, 'CPU input should delegate to _original_sdpa'

        q3, k3, v3 = (torch.randn(2, 16, 32, device='cuda') for _ in range(3))
        gfx803_ops.chunked_sdpa(q3, k3, v3, half=True)
        assert len(calls) == 2, '3D input should delegate to _original_sdpa'

        q, k, v = (torch.randn(1, 2, 32, 32, device='cuda') for _ in range(3))
        gfx803_ops.chunked_sdpa(q, k, v, is_causal=True, half=True)
        assert len(calls) == 3, 'is_causal=True should delegate to _original_sdpa'

        gfx803_ops.chunked_sdpa(q, k, v, dropout_p=0.1, half=True)
        assert len(calls) == 4, 'dropout_p>0 should delegate to _original_sdpa'

        gfx803_ops.chunked_sdpa(q, k, v, enable_gqa=True, half=True)
        assert len(calls) == 5, 'enable_gqa=True should delegate to _original_sdpa'

        # Small fp32 sequence fits in budget -> delegates to _original_sdpa.
        gfx803_ops.SCORE_BUDGET_BYTES = 16 * 2**20
        gfx803_ops.chunked_sdpa(q, k, v, half=False)
        assert len(calls) == 6, 'small fp32 sequence within budget should delegate to _original_sdpa'

        # 2. Tiled/half paths must NOT delegate to _original_sdpa.
        out_half = gfx803_ops.chunked_sdpa(q, k, v, half=True)
        assert len(calls) == 6, 'half=True should stay on chunked path'
        ref = real_orig(q, k, v)
        assert ((out_half - ref).abs().max() / ref.abs().max()).item() < 2e-3

        # Float additive mask on tiled fp32 path (force block < length via tiny budget).
        gfx803_ops.SCORE_BUDGET_BYTES = 1024
        fmask = torch.zeros(1, 1, 32, 32, device='cuda')
        fmask[..., 16:] = -1e4
        out_fmask = gfx803_ops.chunked_sdpa(q, k, v, attn_mask=fmask, half=False)
        assert len(calls) == 6, 'large/budget-constrained fp32 should stay on chunked path'
        ref_fmask = real_orig(q, k, v, attn_mask=fmask)
        assert ((out_fmask - ref_fmask).abs().max() / ref_fmask.abs().max()).item() < 1e-5

        # 3. Unnormalized q/k causing fp16 score overflow (>65504) must auto-recompute in fp32 without NaN/Inf.
        qh, kh = q * 300.0, k * 300.0
        out_ovf = gfx803_ops.chunked_sdpa(qh, kh, v, half=True)
        assert torch.isfinite(out_ovf).all(), 'fp16 overflow fallback produced non-finite output'
        ref_ovf = real_orig(qh, kh, v)
        assert ((out_ovf - ref_ovf).abs().max() / ref_ovf.abs().max()).item() < 2e-3
    finally:
        gfx803_ops._original_sdpa = real_orig
        gfx803_ops.SCORE_BUDGET_BYTES = budget
        if prev_disable is None:
            os.environ.pop('GFX803_DISABLE_NATIVE_FLASH_ATTN', None)
        else:
            os.environ['GFX803_DISABLE_NATIVE_FLASH_ATTN'] = prev_disable


def test_native_flash_attn_matches_reference():
    """Verify native Polaris gfx803 FlashAttention-2 HIP kernel across head dims (1..128),
    fp16/fp32, causal, GQA, arbitrary Sq/Skv, additive/bool masks, strided views, and overflow safety."""
    assert gfx803_ops._flash_attn.is_available(), 'libgfx803_flash_attn.so must be built and loadable'
    torch.manual_seed(0)

    def assert_close(actual, expected, tol, label):
        assert actual is not None, f'native flash attn returned None for {label}'
        assert actual.dtype == expected.dtype and actual.shape == expected.shape, label
        assert torch.isfinite(actual).all(), f'non-finite output for {label}'
        denom = max(expected.float().abs().max().item(), 1e-6)
        err = ((actual.float() - expected.float()).abs().max().item()) / denom
        print('flash_attn', label, err)
        assert err < tol, (label, err, tol)

    # 1. Head-dim sweep covering all 4 template buckets (32, 64, 96, 128) + SD UNet (40, 80) + odd (37).
    for D in (32, 37, 40, 64, 80, 96, 128):
        for dtype, tol in ((torch.float32, 1e-5), (torch.float16, 2e-3)):
            for is_causal in (False, True):
                q = torch.randn(2, 4, 131, D, device='cuda', dtype=dtype)
                k = torch.randn(2, 4, 131, D, device='cuda', dtype=dtype)
                v = torch.randn(2, 4, 131, D, device='cuda', dtype=dtype)
                expected = gfx803_ops._original_sdpa(q, k, v, is_causal=is_causal)
                actual = gfx803_ops._flash_attn.try_native_flash_attn(q, k, v, is_causal=is_causal)
                assert_close(actual, expected, tol, f'D={D} {dtype} causal={is_causal}')

    # 2. Asymmetric Sq != Skv (including single-token KV-cache decode Sq=1 and Sq > Skv).
    for (Sq, Skv, is_causal) in ((1, 137, False), (73, 195, False), (73, 195, True), (140, 77, True)):
        for dtype, tol in ((torch.float32, 1e-5), (torch.float16, 2e-3)):
            q = torch.randn(2, 4, Sq, 64, device='cuda', dtype=dtype)
            k = torch.randn(2, 4, Skv, 64, device='cuda', dtype=dtype)
            v = torch.randn(2, 4, Skv, 64, device='cuda', dtype=dtype)
            expected = gfx803_ops._original_sdpa(q, k, v, is_causal=is_causal)
            actual = gfx803_ops._flash_attn.try_native_flash_attn(q, k, v, is_causal=is_causal)
            assert_close(actual, expected, tol, f'Sq={Sq} Skv={Skv} {dtype} causal={is_causal}')

    # 3. GQA (Hq > Hkv, Hq % Hkv == 0) in fp16 and fp32, causal & non-causal.
    for (Hq, Hkv, D) in ((8, 2, 64), (12, 4, 128)):
        for dtype, tol in ((torch.float32, 1e-5), (torch.float16, 2e-3)):
            for is_causal in (False, True):
                q = torch.randn(2, Hq, 97, D, device='cuda', dtype=dtype)
                k = torch.randn(2, Hkv, 113, D, device='cuda', dtype=dtype)
                v = torch.randn(2, Hkv, 113, D, device='cuda', dtype=dtype)
                expected = gfx803_ops._original_sdpa(q, k, v, is_causal=is_causal, enable_gqa=True)
                actual = gfx803_ops._flash_attn.try_native_flash_attn(
                    q, k, v, is_causal=is_causal, enable_gqa=True
                )
                assert_close(actual, expected, tol, f'GQA {Hq}/{Hkv} D={D} {dtype} causal={is_causal}')

    # 4. Additive fp32/fp16 masks & boolean masks (2D, 3D, 4D broadcast).
    q = torch.randn(2, 4, 83, 64, device='cuda', dtype=torch.float16)
    k = torch.randn(2, 4, 99, 64, device='cuda', dtype=torch.float16)
    v = torch.randn(2, 4, 99, 64, device='cuda', dtype=torch.float16)
    bmask_4d = torch.rand(2, 1, 83, 99, device='cuda') > 0.2
    bmask_4d[..., 0] = True  # ensure at least one unmasked key per row for ref comparison
    bmask_1d = torch.rand(2, 1, 1, 99, device='cuda') > 0.2
    bmask_1d[..., 0] = True
    fmask_f16 = torch.randn(83, 99, device='cuda', dtype=torch.float16) * 0.5
    fmask_f32 = torch.zeros(2, 4, 83, 99, device='cuda', dtype=torch.float32)
    fmask_f32[..., 50:] = -1e4
    for label, mask in (
        ('bool_4d', bmask_4d),
        ('bool_broadcast_sq', bmask_1d),
        ('f16_2d', fmask_f16),
        ('f32_4d_neg', fmask_f32),
    ):
        ref_mask = mask.to(q.dtype) if mask.dtype == torch.float32 else mask
        expected = gfx803_ops._original_sdpa(q, k, v, attn_mask=ref_mask)
        actual = gfx803_ops._flash_attn.try_native_flash_attn(q, k, v, attn_mask=mask)
        assert_close(actual, expected, 2e-3, f'mask={label}')

    # 5. Fully masked row (-inf / all-False) must safely produce finite 0.0 instead of NaN.
    all_false = torch.zeros(1, 2, 16, 32, device='cuda', dtype=torch.bool)
    qf, kf, vf = (torch.randn(1, 2, 16, 64, device='cuda', dtype=torch.float16),
                  torch.randn(1, 2, 32, 64, device='cuda', dtype=torch.float16),
                  torch.randn(1, 2, 32, 64, device='cuda', dtype=torch.float16))
    out_masked = gfx803_ops._flash_attn.try_native_flash_attn(qf, kf, vf, attn_mask=all_false)
    assert out_masked is not None and torch.isfinite(out_masked).all() and (out_masked == 0).all()

    # 6. Non-contiguous transposed layout (B, S, H, D).transpose(1, 2) and unaligned slice + custom scale.
    qt = torch.randn(2, 95, 4, 64, device='cuda', dtype=torch.float16).transpose(1, 2)
    kt = torch.randn(2, 111, 4, 64, device='cuda', dtype=torch.float16).transpose(1, 2)
    vt = torch.randn(2, 111, 4, 64, device='cuda', dtype=torch.float16).transpose(1, 2)
    assert not qt.is_contiguous()
    expected_t = gfx803_ops._original_sdpa(qt, kt, vt, scale=0.25, is_causal=True)
    actual_t = gfx803_ops._flash_attn.try_native_flash_attn(qt, kt, vt, scale=0.25, is_causal=True)
    assert_close(actual_t, expected_t, 2e-3, 'transposed_strided_custom_scale')

    wide = torch.randn(1, 2, 48, 67, device='cuda', dtype=torch.float32)
    qu, ku, vu = wide[..., 1:65], wide[..., 2:66], wide[..., 3:67]
    expected_u = gfx803_ops._original_sdpa(qu, ku, vu)
    actual_u = gfx803_ops._flash_attn.try_native_flash_attn(qu, ku, vu)
    assert_close(actual_u, expected_u, 1e-5, 'unaligned_slice_f32')

    # 7. High-magnitude inputs (fp16 score > 65504 if computed in fp16) must stay finite in fp32 softmax.
    qs, ks, vs = (torch.randn(1, 2, 64, 64, device='cuda', dtype=torch.float16) * 100.0,
                  torch.randn(1, 2, 64, 64, device='cuda', dtype=torch.float16) * 100.0,
                  torch.randn(1, 2, 64, 64, device='cuda', dtype=torch.float16))
    expected_s = gfx803_ops._original_sdpa(qs.float(), ks.float(), vs.float()).half()
    actual_s = gfx803_ops._flash_attn.try_native_flash_attn(qs, ks, vs)
    assert_close(actual_s, expected_s, 2e-3, 'fp16_large_magnitude_no_overflow')


def test_native_flash_attn_fallbacks():
    """Verify unsupported cases cleanly return None from try_native_flash_attn and preserve PyTorch semantics."""
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 2, 32, 64, device='cuda', dtype=torch.float16) for _ in range(3))

    # D > 128 falls back
    q160, k160, v160 = (torch.randn(1, 2, 32, 160, device='cuda', dtype=torch.float16) for _ in range(3))
    assert gfx803_ops._flash_attn.try_native_flash_attn(q160, k160, v160) is None

    # dropout_p > 0 falls back
    assert gfx803_ops._flash_attn.try_native_flash_attn(q, k, v, dropout_p=0.1) is None

    # CPU & 3D fall back
    assert gfx803_ops._flash_attn.try_native_flash_attn(q.cpu(), k.cpu(), v.cpu()) is None
    assert gfx803_ops._flash_attn.try_native_flash_attn(q[0], k[0], v[0]) is None

    # Active autograd falls back and preserves backward parity
    qg = torch.randn(1, 2, 32, 64, device='cuda', requires_grad=True)
    kg = torch.randn(1, 2, 32, 64, device='cuda', requires_grad=True)
    vg = torch.randn(1, 2, 32, 64, device='cuda', requires_grad=True)
    with torch.enable_grad():
        assert gfx803_ops._flash_attn.try_native_flash_attn(qg, kg, vg) is None
        out = gfx803_ops.chunked_sdpa(qg, kg, vg, half=False)
        out.sum().backward()
        assert qg.grad is not None and torch.isfinite(qg.grad).all()

    # Env var toggle disables native dispatch cleanly
    prev = os.environ.get('GFX803_DISABLE_NATIVE_FLASH_ATTN')
    os.environ['GFX803_DISABLE_NATIVE_FLASH_ATTN'] = '1'
    try:
        assert not gfx803_ops._flash_attn.is_available()
        assert gfx803_ops._flash_attn.try_native_flash_attn(q, k, v) is None
    finally:
        if prev is None:
            os.environ.pop('GFX803_DISABLE_NATIVE_FLASH_ATTN', None)
        else:
            os.environ['GFX803_DISABLE_NATIVE_FLASH_ATTN'] = prev

    # Invalid PyTorch combinations (attn_mask + is_causal, GQA without enable_gqa) still fall through and raise.
    bmask = torch.ones(1, 1, 32, 32, device='cuda', dtype=torch.bool)
    assert gfx803_ops._flash_attn.try_native_flash_attn(q, k, v, attn_mask=bmask, is_causal=True) is None
    q_gqa = torch.randn(1, 4, 32, 64, device='cuda', dtype=torch.float16)
    assert gfx803_ops._flash_attn.try_native_flash_attn(q_gqa, k, v, enable_gqa=False) is None


def test_topk_matches_cpu():
    """Verify gfx803_ops sort-backed aten::topk override avoids the Schaka #8 page-0 GPU VM fault and matches CPU
    on values, indices, bool/int/fp16/fp32, non-contiguous views, out=, empty/k=0, and autograd backward."""
    torch.manual_seed(0)
    cases = [
        ((2, 4), 2, -1, torch.float32, True),   # exact Schaka #8 / chboishabba fault reproducer
        ((2, 4), 2, -1, torch.float32, False),
        ((2, 4), 2, -1, torch.float16, True),
        ((8, 64), 5, 1, torch.float32, True),
        ((4, 1024), 16, -1, torch.float32, True),
        ((32000,), 50, 0, torch.float32, True),
        ((3, 5, 7), 3, 1, torch.int64, True),
        ((2, 4), 0, -1, torch.float32, True),
        ((0, 4), 2, -1, torch.float32, True),
    ]
    for shape, k, dim, dtype, largest in cases:
        x = torch.randn(shape, dtype=dtype) if dtype.is_floating_point else torch.randint(-100, 100, shape, dtype=dtype)
        rv, ri = torch.topk(x, k, dim=dim, largest=largest, sorted=True)
        gv, gi = torch.topk(x.cuda(), k, dim=dim, largest=largest, sorted=True)
        assert torch.equal(gv.cpu(), rv), (shape, k, dim, dtype, largest)
        if k > 0 and x.numel() > 0:
            d = dim % x.ndim
            assert torch.equal(torch.gather(x, d, gi.cpu()), rv), (shape, k, dim, dtype, largest)

    # Non-contiguous transposed view
    xt = torch.randn(6, 8).cuda().t()
    rv, _ = torch.topk(xt.cpu(), 3, dim=-1)
    gv, gi = xt.topk(3, dim=-1)
    assert torch.equal(gv.cpu(), rv) and torch.equal(torch.gather(xt.cpu(), 1, gi.cpu()), rv)

    # 0-d scalar (k=0 and k=1 both match CPU's 0-d shape) & bool tensor
    s = torch.tensor(3.5, device='cuda')
    for k0 in (0, 1):
        rv0, ri0 = torch.topk(s.cpu(), k0)
        sv, si = torch.topk(s, k0)
        assert torch.equal(sv.cpu(), rv0) and torch.equal(si.cpu(), ri0) and sv.shape == rv0.shape
    xb = torch.tensor([[False, True, False, True]], device='cuda')
    vb, ib = xb.topk(2, dim=-1)
    assert vb.cpu().tolist() == [[True, True]] and torch.gather(xb.cpu(), 1, ib.cpu()).tolist() == [[True, True]]

    # out=(values, indices) overload (aten::topk.values)
    x = torch.randn(2, 4)
    rv, ri = torch.topk(x, 2, dim=-1)
    vo, io = torch.empty(0, device='cuda'), torch.empty(0, dtype=torch.int64, device='cuda')
    torch.topk(x.cuda(), 2, dim=-1, out=(vo, io))
    assert torch.equal(vo.cpu(), rv) and torch.equal(io.cpu(), ri)

    # Autograd backward parity
    xg = x.cuda().requires_grad_(True)
    xc = x.clone().requires_grad_(True)
    w = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    (torch.topk(xg, 2, dim=-1).values * w.cuda()).sum().backward()
    (torch.topk(xc, 2, dim=-1).values * w).sum().backward()
    assert torch.allclose(xg.grad.cpu(), xc.grad, atol=1e-6)


def test_norms_match_cpu():
    """Layer and RMS norm at the widths the model ports and diffusion UNets normalise over (64/128 q/k norms,
    320/640/768/1280 SD/CLIP blocks, 1024 DINOv2/ShapeVAE, 2048 DiT), contiguous and as an unaligned strided view.
    Unpatched ROCm 6.3/7.14 builds get every vectorised width from 256 up wrong by 28-48%, fp16 and fp32 alike."""
    torch.manual_seed(0)
    for width in (64, 128, 320, 640, 768, 1023, 1024, 1280, 2048):
        wide = torch.randn(1370, width + 3) * 4
        weight, bias = torch.randn(width), torch.randn(width)
        for dtype, tolerance in ((torch.float32, 1e-5), (torch.float16, 2e-3)):
            wd, bd, wide_gpu = weight.to(dtype), bias.to(dtype), wide.to(dtype).cuda()
            for offset in (0, 3):  # 3: a strided view whose rows start off the vector alignment
                xd, xg = wide.to(dtype)[:, offset:offset + width], wide_gpu[:, offset:offset + width]
                for name, expected, actual in (
                        ('layer_norm', torch.nn.functional.layer_norm(xd.float(), (width,), wd.float(), bd.float()),
                         torch.nn.functional.layer_norm(xg, (width,), wd.cuda(), bd.cuda())),
                        ('rms_norm', torch.nn.functional.rms_norm(xd.float(), (width,), wd.float(), 1e-6),
                         torch.nn.functional.rms_norm(xg, (width,), wd.cuda(), 1e-6))):
                    error = ((actual.float().cpu() - expected).abs().max() / expected.abs().max()).item()
                    print(name, width, dtype, offset, error)
                    assert error < tolerance, (name, width, dtype, offset, error)


def test_matmul_and_conv_match_cpu():
    torch.manual_seed(0)
    a, b = torch.randn(1024, 1024), torch.randn(1024, 1024)
    assert ((a.cuda() @ b.cuda()).cpu() - a @ b).abs().max() / (a @ b).abs().max() < 1e-5
    x, w = torch.randn(2, 32, 64, 64), torch.randn(64, 32, 3, 3)
    expected = torch.nn.functional.conv2d(x, w, padding=1)
    actual = torch.nn.functional.conv2d(x.cuda(), w.cuda(), padding=1).cpu()
    assert (actual - expected).abs().max() / expected.abs().max() < 1e-5


def test_fused_rms_norm_cpu():
    """Verify fused_rms_norm numerical accuracy, edge cases, and autograd backward on CPU."""
    torch.manual_seed(0)
    for shape in ((16, 64), (2, 13, 1536), (4, 3, 7, 1023), (8192,), (1, 9000)):
        width = shape[-1]
        for dtype, tol in ((torch.float32, 1e-6), (torch.float16, 2e-3), (torch.bfloat16, 2e-2)):
            x = (torch.randn(shape) * 3.0).to(dtype)
            w = torch.randn(width).to(dtype)
            ref = (x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float()).to(dtype)
            actual = gfx803_ops.fused_rms_norm(x, w, eps=1e-6)
            assert actual.shape == x.shape and actual.dtype == x.dtype
            err = (actual.float() - ref.float()).abs().max().item()
            assert err <= tol, (shape, dtype, err, tol)

            # weight=None path
            ref_nw = (x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-5)).to(dtype)
            actual_nw = gfx803_ops.fused_rms_norm(x, None, eps=1e-5)
            assert (actual_nw.float() - ref_nw.float()).abs().max().item() <= tol

    # Non-contiguous strided view & empty tensor
    wide = torch.randn(5, 130)
    xv = wide[:, 1:129:2]
    assert not xv.is_contiguous()
    wv = torch.randn(64)
    ref_v = xv * torch.rsqrt(xv.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * wv
    assert torch.allclose(gfx803_ops.fused_rms_norm(xv, wv), ref_v, atol=1e-6)
    empty = torch.empty(0, 64)
    assert gfx803_ops.fused_rms_norm(empty, wv).shape == (0, 64)

    # Autograd backward parity
    x1 = torch.randn(3, 17, 128, requires_grad=True)
    w1 = torch.randn(128, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    go = torch.randn_like(x1)
    (gfx803_ops.fused_rms_norm(x1, w1, eps=1e-6) * go).sum().backward()
    ref_g = x2 * torch.rsqrt(x2.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w2
    (ref_g * go).sum().backward()
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5)
    assert torch.allclose(w1.grad, w2.grad, atol=1e-5)

    # Validation errors
    try:
        gfx803_ops.fused_rms_norm(torch.randn(4, 32), torch.randn(16))
        raise AssertionError('Expected ValueError on mismatched weight shape')
    except ValueError:
        pass
    try:
        gfx803_ops.fused_rms_norm(torch.tensor(1.0), None)
        raise AssertionError('Expected ValueError on 0D input')
    except ValueError:
        pass


def test_fused_swiglu_cpu():
    """Verify fused_swiglu numerical accuracy, broadcasting, dtypes, and autograd backward on CPU."""
    torch.manual_seed(0)
    for shape in ((128,), (8, 512), (2, 13, 1024), (2, 4, 7, 64)):
        for dtype, tol in ((torch.float32, 1e-6), (torch.float16, 2e-3), (torch.bfloat16, 2e-2)):
            gate = torch.randn(shape).to(dtype)
            up = torch.randn(shape).to(dtype)
            ref = (F.silu(gate.float()) * up.float()).to(dtype)
            actual = gfx803_ops.fused_swiglu(gate, up)
            assert actual.shape == shape and actual.dtype == dtype
            assert (actual.float() - ref.float()).abs().max().item() <= tol

    # Broadcasting, non-contiguous, and empty tensor
    g_b = torch.randn(2, 4, 32)
    u_b = torch.randn(1, 4, 32)
    assert torch.allclose(gfx803_ops.fused_swiglu(g_b, u_b), F.silu(g_b) * u_b, atol=1e-6)
    g_nc = torch.randn(16, 32).t()
    u_nc = torch.randn(16, 32).t()
    assert torch.allclose(gfx803_ops.fused_swiglu(g_nc, u_nc), F.silu(g_nc) * u_nc, atol=1e-6)
    assert gfx803_ops.fused_swiglu(torch.empty(0, 16), torch.empty(0, 16)).shape == (0, 16)

    # Autograd backward parity
    g1 = torch.randn(4, 64, requires_grad=True)
    u1 = torch.randn(4, 64, requires_grad=True)
    g2 = g1.detach().clone().requires_grad_(True)
    u2 = u1.detach().clone().requires_grad_(True)
    go = torch.randn_like(g1)
    (gfx803_ops.fused_swiglu(g1, u1) * go).sum().backward()
    (F.silu(g2) * u2 * go).sum().backward()
    assert torch.allclose(g1.grad, g2.grad, atol=1e-5)
    assert torch.allclose(u1.grad, u2.grad, atol=1e-5)


def test_fused_rope_cpu():
    """Verify fused_rope NeoX half-split convention across shapes, half/full cos/sin, dtypes, and autograd."""
    torch.manual_seed(0)

    def ref_rope(x, cos, sin):
        d = x.shape[-1]
        h = d // 2
        xf = x.float()
        cf, sf = cos.float(), sin.float()
        x1, x2 = xf[..., :h], xf[..., h:]
        if cf.shape[-1] == d:
            c1, c2 = cf[..., :h], cf[..., h:]
            s1, s2 = sf[..., :h], sf[..., h:]
        else:
            c1 = c2 = cf
            s1 = s2 = sf
        return torch.cat((x1 * c1 - x2 * s1, x2 * c2 + x1 * s2), dim=-1).to(x.dtype)

    cases = [
        ((32, 64), (32, 32)),            # 2D (S, D) with half cos/sin
        ((32, 64), (32, 64)),            # 2D (S, D) with full NeoX cos/sin
        ((2, 19, 128), (19, 64)),        # 3D (B, S, D) with broadcast (S, D//2)
        ((2, 4, 37, 64), (37, 32)),      # 4D (B, H, S, D) with (S, D//2)
        ((2, 4, 37, 64), (1, 1, 37, 32)),
        ((2, 4, 37, 80), (2, 1, 37, 80)),
        ((2, 37, 4, 64), (2, 37, 1, 32)),  # 4D (B, S, H, D) layout
    ]
    for x_shape, cs_shape in cases:
        for dtype, tol in ((torch.float32, 1e-6), (torch.float16, 2e-3)):
            x = torch.randn(x_shape).to(dtype)
            angles = torch.randn(cs_shape)
            cos, sin = torch.cos(angles).to(dtype), torch.sin(angles).to(dtype)
            expected = ref_rope(x, cos, sin)
            actual = gfx803_ops.fused_rope(x, cos, sin)
            assert actual.shape == x_shape and actual.dtype == dtype
            assert (actual.float() - expected.float()).abs().max().item() <= tol, (x_shape, cs_shape, dtype)

    # Non-contiguous transposed view & empty tensor
    xt = torch.randn(2, 29, 4, 64).transpose(1, 2)
    assert not xt.is_contiguous()
    ang = torch.randn(29, 32)
    c, s = torch.cos(ang), torch.sin(ang)
    assert torch.allclose(gfx803_ops.fused_rope(xt, c, s), ref_rope(xt, c, s), atol=1e-6)
    assert gfx803_ops.fused_rope(torch.empty(2, 4, 0, 64), torch.empty(0, 32), torch.empty(0, 32)).shape == (2, 4, 0, 64)

    # Autograd backward parity
    x1 = torch.randn(2, 4, 15, 64, requires_grad=True)
    c1 = torch.randn(1, 1, 15, 32, requires_grad=True)
    s1 = torch.randn(1, 1, 15, 32, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    c2 = c1.detach().clone().requires_grad_(True)
    s2 = s1.detach().clone().requires_grad_(True)
    go = torch.randn_like(x1)
    (gfx803_ops.fused_rope(x1, c1, s1) * go).sum().backward()
    (ref_rope(x2, c2, s2) * go).sum().backward()
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5)
    assert torch.allclose(c1.grad, c2.grad, atol=1e-5)
    assert torch.allclose(s1.grad, s2.grad, atol=1e-5)

    # Validation errors
    for bad_args in (
        (torch.randn(2, 15), torch.randn(2, 7), torch.randn(2, 7)),
        (torch.randn(2, 16), torch.randn(2, 8), torch.randn(1, 8)),
        (torch.randn(2, 16), torch.randn(2, 10), torch.randn(2, 10)),
    ):
        try:
            gfx803_ops.fused_rope(*bad_args)
            raise AssertionError(f'Expected ValueError for {tuple(t.shape for t in bad_args)}')
        except ValueError:
            pass


def test_sdpa_autoload_hook_cpu():
    """Verify GFX803_SDPA_AUTOLOAD=1 opt-in hook without touching CUDA."""
    import _gfx803_ops_autoload

    orig_sdpa = F.scaled_dot_product_attention
    orig_meta_path = list(sys.meta_path)
    prev_ops = os.environ.get('GFX803_OPS_AUTOLOAD')
    prev_sdpa = os.environ.get('GFX803_SDPA_AUTOLOAD')
    try:
        # 1. Default (GFX803_SDPA_AUTOLOAD unset / 0): SDPA stays untouched.
        F.scaled_dot_product_attention = gfx803_ops._original_sdpa
        os.environ['GFX803_OPS_AUTOLOAD'] = '1'
        os.environ.pop('GFX803_SDPA_AUTOLOAD', None)
        _gfx803_ops_autoload.install_hook()
        assert F.scaled_dot_product_attention is gfx803_ops._original_sdpa

        # 2. Opt-in GFX803_SDPA_AUTOLOAD=1 via install_hook(): installs chunked_sdpa(half=True).
        os.environ['GFX803_SDPA_AUTOLOAD'] = '1'
        _gfx803_ops_autoload.install_hook()
        assert isinstance(F.scaled_dot_product_attention, functools.partial)
        assert F.scaled_dot_product_attention.func is gfx803_ops.chunked_sdpa
        assert F.scaled_dot_product_attention.keywords == {'half': True}

        # 3. Opt-in via _Gfx803PostImportFinder._on_loaded('torch').
        F.scaled_dot_product_attention = gfx803_ops._original_sdpa
        finder = _gfx803_ops_autoload._Gfx803PostImportFinder()
        finder._on_loaded('torch')
        assert isinstance(F.scaled_dot_product_attention, functools.partial)
        assert F.scaled_dot_product_attention.func is gfx803_ops.chunked_sdpa

        # 4. GFX803_OPS_AUTOLOAD=0 suppresses SDPA autoload even if GFX803_SDPA_AUTOLOAD=1.
        F.scaled_dot_product_attention = gfx803_ops._original_sdpa
        os.environ['GFX803_OPS_AUTOLOAD'] = '0'
        _gfx803_ops_autoload.install_hook()
        assert F.scaled_dot_product_attention is gfx803_ops._original_sdpa
        finder2 = _gfx803_ops_autoload._Gfx803PostImportFinder()
        finder2._on_loaded('torch')
        assert F.scaled_dot_product_attention is gfx803_ops._original_sdpa
    finally:
        F.scaled_dot_product_attention = orig_sdpa
        sys.meta_path[:] = orig_meta_path
        if prev_ops is None:
            os.environ.pop('GFX803_OPS_AUTOLOAD', None)
        else:
            os.environ['GFX803_OPS_AUTOLOAD'] = prev_ops
        if prev_sdpa is None:
            os.environ.pop('GFX803_SDPA_AUTOLOAD', None)
        else:
            os.environ['GFX803_SDPA_AUTOLOAD'] = prev_sdpa


def test_flash_attn_cpu_fallback_guards():
    """Verify _flash_attn and chunked_sdpa CPU fallback guards without touching CUDA."""
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 2, 16, 64) for _ in range(3))
    assert gfx803_ops._flash_attn.try_native_flash_attn(q, k, v) is None
    assert gfx803_ops._flash_attn.try_native_flash_attn(q, k, v, dropout_p=0.1) is None
    assert gfx803_ops._flash_attn.try_native_flash_attn(q[0], k[0], v[0]) is None
    q160, k160, v160 = (torch.randn(1, 2, 8, 160) for _ in range(3))
    assert gfx803_ops._flash_attn.try_native_flash_attn(q160, k160, v160) is None
    mask = torch.ones(1, 1, 16, 16, dtype=torch.bool)
    assert gfx803_ops._flash_attn.try_native_flash_attn(q, k, v, attn_mask=mask, is_causal=True) is None

    # chunked_sdpa delegates CPU tensors cleanly to _original_sdpa
    ref = gfx803_ops._original_sdpa(q, k, v, is_causal=True)
    out = gfx803_ops.chunked_sdpa(q, k, v, is_causal=True, half=True)
    assert torch.allclose(out, ref, atol=1e-6)

    # Env toggle disables native availability cleanly
    prev = os.environ.get('GFX803_DISABLE_NATIVE_FLASH_ATTN')
    os.environ['GFX803_DISABLE_NATIVE_FLASH_ATTN'] = '1'
    try:
        assert not gfx803_ops._flash_attn.is_available()
    finally:
        if prev is None:
            os.environ.pop('GFX803_DISABLE_NATIVE_FLASH_ATTN', None)
        else:
            os.environ['GFX803_DISABLE_NATIVE_FLASH_ATTN'] = prev


class TestGfx803OpsCpu(unittest.TestCase):
    """CPU-only unittest suite (runnable via `python3 -m unittest` without a GPU)."""

    def test_fused_rms_norm(self):
        test_fused_rms_norm_cpu()

    def test_fused_swiglu(self):
        test_fused_swiglu_cpu()

    def test_fused_rope(self):
        test_fused_rope_cpu()

    def test_sdpa_autoload_hook(self):
        test_sdpa_autoload_hook_cpu()

    def test_flash_attn_fallback_guards(self):
        test_flash_attn_cpu_fallback_guards()


if __name__ == '__main__':
    test_fused_rms_norm_cpu()
    test_fused_swiglu_cpu()
    test_fused_rope_cpu()
    test_sdpa_autoload_hook_cpu()
    test_flash_attn_cpu_fallback_guards()
    if '--cpu-only' not in sys.argv:
        test_matmul_and_conv_match_cpu()
        test_norms_match_cpu()
        test_topk_matches_cpu()
        test_deform_conv2d_matches_cpu()
        test_chunked_sdpa_matches_full_attention()
        test_chunked_sdpa_routing_and_guards()
        test_native_flash_attn_matches_reference()
        test_native_flash_attn_fallbacks()
    print('ok')
