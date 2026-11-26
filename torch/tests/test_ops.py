import torch
from torchvision.ops import deform_conv2d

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


def test_norms_match_cpu():
    """Layer and RMS norm at the widths the model ports normalise over (Hunyuan3D-2.1: 64 and 128 in its q/k norms,
    1024 in DINOv2 and the ShapeVAE, 2048 in the DiT), contiguous and as an unaligned strided view. The ROCm 7.14
    rootfs's torch gets every vectorised width from 256 up wrong by 30-40%, fp16 and fp32 alike."""
    torch.manual_seed(0)
    for width in (64, 128, 1023, 1024, 2048):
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


if __name__ == '__main__':
    test_matmul_and_conv_match_cpu()
    test_norms_match_cpu()
    test_deform_conv2d_matches_cpu()
    test_chunked_sdpa_matches_full_attention()
    print('ok')
