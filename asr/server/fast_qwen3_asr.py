"""High-throughput gfx803 (RX 570, ROCm/HIP) inference engine for Qwen3-ASR (1.7B & 0.6B).

Key hardware-measured optimizations on AMD Polaris (gfx803, 8 GiB VRAM):
1. Fast native soundfile read for 16 kHz WAV + ffmpeg direct f32le decode for MP3/M4A/etc.
2. GPU torch.stft Whisper log-mel + pre-tokenized prompt templates (eliminates CPU STFT/regex).
3. Adaptive silence-aware chunking (15s default avoids OOM/conv hangs & repetition loops,
   trims long dead air while preserving quiet speech).
4. Batched, cu_seqlens-windowed audio encoder with fixed-bucket conv2d padding (1/4/16/32)
   and startup warmup (eliminates MIOpen per-shape JIT search stalls).
5. In-place fused QKV & Gate+Up weights pre-transposed to [K, N] (zero extra VRAM),
   dispatching M<=8 to a weight-stationary Triton GEMM kernel and M>8 to rocBLAS NN.
6. Tied lm_head last-token slicing on prefill + Triton GEMV for small M (<=3).
7. Fused F.rms_norm replacing manual float32 RMSNorm (7.5x faster).
8. Pre-allocated static KV cache + Triton GQA Flash-Decode kernel (32x faster than
   PyTorch math SDPA on gfx803, zero torch.cat KV copies).
9. Sort-by-duration chunk batching with dynamic VRAM-safe batch sizing.
10. Unified 1.7B / 0.6B architecture support (reads audio_config.d_model, uses q_dim for
    o_proj projections, and handles missing pad_token_id in 0.6B configs).
"""

from __future__ import annotations

import math
import subprocess
import time
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from qwen_asr.inference.utils import (
    MIN_ASR_INPUT_SECONDS,
    SAMPLE_RATE,
    float_range_normalize,
    parse_asr_output,
)


# ---------------------------------------------------------------------------
# Triton kernels tuned for gfx803 (RX 570, wave64, ~168-199 GB/s effective BW across 0.6B/1.7B, reaching ~199 GB/s on 1.7B)
# ---------------------------------------------------------------------------


@triton.jit
def _gqa_decode_kernel(
    Q, K, V, MASK, Out,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_mb, stride_mt,
    stride_ob, stride_oh, stride_od,
    scale,
    seq_len,
    HAS_MASK: tl.constexpr,
    GQA_GROUPS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_hq = tl.program_id(1)
    pid_hkv = pid_hq // GQA_GROUPS

    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q + pid_b * stride_qb + pid_hq * stride_qh + offs_d * stride_qd).to(tl.float32) * scale

    m_i = -1e30
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    k_base = K + pid_b * stride_kb + pid_hkv * stride_kh
    v_base = V + pid_b * stride_vb + pid_hkv * stride_vh
    m_base = MASK + pid_b * stride_mb

    offs_t = tl.arange(0, BLOCK_T)
    for start_t in range(0, seq_len, BLOCK_T):
        t = start_t + offs_t
        t_valid = t < seq_len
        if HAS_MASK:
            m_val = tl.load(m_base + t * stride_mt, mask=t_valid, other=0)
            t_valid = t_valid & (m_val != 0)
        k = tl.load(
            k_base + t[:, None] * stride_kt + offs_d[None, :] * stride_kd,
            mask=t_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        qk = tl.sum(k * q[None, :], axis=1)
        qk = tl.where(t_valid, qk, -1e30)
        m_ij = tl.maximum(m_i, tl.max(qk, axis=0))
        p = tl.exp(qk - m_ij)
        p = tl.where(t_valid, p, 0.0)
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        v = tl.load(
            v_base + t[:, None] * stride_vt + offs_d[None, :] * stride_vd,
            mask=t_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_ij

    out = (acc / tl.maximum(l_i, 1e-30)).to(tl.float16)
    tl.store(Out + pid_b * stride_ob + pid_hq * stride_oh + offs_d * stride_od, out)


def triton_gqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    seq_len: int,
    mask2d: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    B, Hq, _, D = q.shape
    Hkv = k_cache.shape[1]
    q3 = q.squeeze(2).contiguous()
    out = torch.empty((B, Hq, D), device=q.device, dtype=q.dtype)
    has_mask = mask2d is not None
    if has_mask:
        sm_b, sm_t = mask2d.stride(0), mask2d.stride(1)
        m_ptr = mask2d
    else:
        sm_b, sm_t = 0, 0
        m_ptr = q3
    _gqa_decode_kernel[(B, Hq)](
        q3, k_cache, v_cache, m_ptr, out,
        q3.stride(0), q3.stride(1), q3.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        sm_b, sm_t,
        out.stride(0), out.stride(1), out.stride(2),
        D ** -0.5,
        seq_len,
        HAS_MASK=has_mask,
        GQA_GROUPS=Hq // Hkv,
        HEAD_DIM=D,
        BLOCK_T=32,
        num_warps=4,
    )
    return out.unsqueeze(2)


@triton.jit
def _small_m_gemm_kn_kernel(
    X, W, Y,  # X: [M, K], W: [K, N] contiguous, Y: [M, N]
    M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        for dk in tl.static_range(0, BLOCK_K):
            k = k0 + dk
            x = tl.load(X + offs_m * K + k, mask=mask_m, other=0.0).to(tl.float32)
            w = tl.load(W + k * N + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc += x[:, None] * w[None, :]

    tl.store(
        Y + offs_m[:, None] * N + offs_n[None, :],
        acc.to(tl.float16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _gemv_nk_fp16_kernel(
    X, W, Y,  # X: [K], W: [N, K] contiguous, Y: [N]
    N, K,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(X + offs_k).to(tl.float32)
        w = tl.load(
            W + offs_n[:, None] * K + offs_k[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)
    tl.store(Y + offs_n, acc.to(tl.float16), mask=mask_n)


def fast_linear_kn(x2d: torch.Tensor, w_kn: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    M, K = x2d.shape
    N = w_kn.shape[1]
    if use_triton and M <= 8 and (K % 8 == 0) and x2d.is_cuda and x2d.dtype == torch.float16:
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        bm = 1 if M == 1 else (2 if M <= 2 else (4 if M <= 4 else 8))
        bn = 128 if (N >= 4096 and K <= 2048) else 64
        y = torch.empty((M, N), device=x2d.device, dtype=x2d.dtype)
        _small_m_gemm_kn_kernel[(triton.cdiv(N, bn),)](
            x2d, w_kn, y, M, N, K,
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=8, num_warps=4,
        )
        return y
    return torch.matmul(x2d, w_kn)


def fast_lm_head(x2d: torch.Tensor, w_nk: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
    M, K = x2d.shape
    N = w_nk.shape[0]
    if use_triton and M <= 3 and (K % 256 == 0) and x2d.is_cuda and x2d.dtype == torch.float16:
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        y = torch.empty((M, N), device=x2d.device, dtype=x2d.dtype)
        grid = (triton.cdiv(N, 4),)
        for i in range(M):
            _gemv_nk_fp16_kernel[grid](
                x2d[i], w_nk, y[i], N, K,
                BLOCK_N=4, BLOCK_K=256, num_warps=4,
            )
        return y
    return F.linear(x2d, w_nk)


# ---------------------------------------------------------------------------
# Fast audio loading (soundfile fast-path + ffmpeg) & silence-aware chunking
# ---------------------------------------------------------------------------


def decode_audio_fast(path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode audio to mono 16 kHz float32 PCM.

    Uses libsndfile directly for native 16 kHz WAV/FLAC (~1 ms) and falls back
    to ffmpeg for MP3/M4A/OGG/WEBM or other sample rates (~200 ms for 5 min).
    """
    if path.lower().endswith((".wav", ".flac")):
        try:
            info = sf.info(path)
            if info.samplerate == sr:
                wav, _ = sf.read(path, dtype="float32", always_2d=False)
                if wav.ndim == 2:
                    wav = wav.mean(axis=1, dtype=np.float32)
                return float_range_normalize(np.asarray(wav, dtype=np.float32))
        except Exception:
            pass

    cmd = [
        "ffmpeg", "-v", "error", "-nostdin",
        "-i", path,
        "-vn", "-ac", "1", "-ar", str(sr),
        "-f", "f32le", "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"ffmpeg failed to decode audio: {err[:300]}")
    if not proc.stdout:
        return np.zeros((0,), dtype=np.float32)
    wav = np.frombuffer(proc.stdout, dtype="<f4").copy()
    return float_range_normalize(wav)


def split_audio_fast(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE,
    max_chunk_sec: float = 15.0,
    trim_silence: bool = True,
    min_silence_sec: float = 0.8,
    keep_pad_sec: float = 0.20,
) -> List[np.ndarray]:
    """Split waveform into speech chunks <= max_chunk_sec."""
    n = wav.shape[0]
    if n == 0:
        return []
    min_len = int(MIN_ASR_INPUT_SECONDS * sr)
    max_len = int(max_chunk_sec * sr)

    if n <= max_len:
        if trim_silence and float(np.sqrt(np.mean(wav * wav))) < 1e-4:
            return []
        if n < min_len:
            wav = np.pad(wav, (0, min_len - n))
        return [wav]

    if trim_silence:
        frame_len = int(0.020 * sr)
        n_frames = n // frame_len
        if n_frames > 0:
            frames = wav[: n_frames * frame_len].reshape(n_frames, frame_len)
            rms = np.sqrt(np.mean(frames * frames, axis=1))
            p95 = float(np.percentile(rms, 95))
            if p95 < 1e-4:
                return []
            thresh = max(3e-4, 0.05 * p95)
            speech_mask = rms >= thresh

            pad_frames = max(1, int(round(keep_pad_sec / 0.020)))
            kernel = np.ones(2 * pad_frames + 1, dtype=np.int32)
            speech_mask = np.convolve(speech_mask.astype(np.int32), kernel, mode="same") > 0

            min_sil_frames = max(1, int(round(min_silence_sec / 0.020)))
            diff = np.diff(np.concatenate(([0], speech_mask.astype(np.int8), [0])))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            if len(starts) == 0:
                return []

            merged: List[Tuple[int, int]] = []
            cur_s, cur_e = int(starts[0]), int(ends[0])
            for s, e in zip(starts[1:], ends[1:]):
                s, e = int(s), int(e)
                if s - cur_e < min_sil_frames:
                    cur_e = e
                else:
                    merged.append((cur_s * frame_len, min(n, cur_e * frame_len)))
                    cur_s, cur_e = s, e
            merged.append((cur_s * frame_len, min(n, cur_e * frame_len)))

            raw_pieces: List[np.ndarray] = []
            for s_idx, e_idx in merged:
                seg = wav[s_idx:e_idx]
                if seg.shape[0] <= max_len:
                    raw_pieces.append(seg)
                else:
                    raw_pieces.extend(_low_energy_split(seg, sr, max_len))

            chunks: List[np.ndarray] = []
            buf: List[np.ndarray] = []
            buf_len = 0
            for piece in raw_pieces:
                plen = piece.shape[0]
                if buf and buf_len + plen > max_len:
                    chunks.append(np.concatenate(buf) if len(buf) > 1 else buf[0])
                    buf = [piece]
                    buf_len = plen
                else:
                    buf.append(piece)
                    buf_len += plen
            if buf:
                chunks.append(np.concatenate(buf) if len(buf) > 1 else buf[0])

            out_chunks: List[np.ndarray] = []
            for c in chunks:
                if c.shape[0] < min_len:
                    c = np.pad(c, (0, min_len - c.shape[0]))
                out_chunks.append(c)
            return out_chunks

    pieces = _low_energy_split(wav, sr, max_len)
    out_chunks = []
    for c in pieces:
        if c.shape[0] < min_len:
            c = np.pad(c, (0, min_len - c.shape[0]))
        out_chunks.append(c)
    return out_chunks


def _low_energy_split(wav: np.ndarray, sr: int, max_len: int) -> List[np.ndarray]:
    total = wav.shape[0]
    if total <= max_len:
        return [wav]
    expand = min(int(2.0 * sr), max_len // 4)
    win = max(16, int(0.050 * sr))
    out: List[np.ndarray] = []
    start = 0
    while total - start > max_len:
        cut = start + max_len
        left = max(start + max_len // 2, cut - expand)
        right = min(total, cut + expand)
        if right - left <= win:
            boundary = cut
        else:
            seg = np.abs(wav[left:right])
            csum = np.empty(seg.shape[0] + 1, dtype=np.float64)
            csum[0] = 0.0
            np.cumsum(seg, out=csum[1:])
            wsum = csum[win:] - csum[:-win]
            min_pos = int(np.argmin(wsum))
            boundary = left + min_pos + win // 2
        boundary = max(start + 1, min(boundary, total))
        out.append(wav[start:boundary])
        start = boundary
    if start < total:
        out.append(wav[start:total])
    return out


# ---------------------------------------------------------------------------
# Fast Qwen3-ASR Engine
# ---------------------------------------------------------------------------


@dataclass
class _FastTextLayer:
    in_norm_w: torch.Tensor
    post_norm_w: torch.Tensor
    q_norm_w: torch.Tensor
    k_norm_w: torch.Tensor
    qkv_w_t: torch.Tensor
    o_w_t: torch.Tensor
    gate_up_w_t: torch.Tensor
    down_w_t: torch.Tensor
    eps: float


@dataclass
class _FastAudioLayer:
    attn_ln_w: torch.Tensor
    attn_ln_b: torch.Tensor
    final_ln_w: torch.Tensor
    final_ln_b: torch.Tensor
    qkv_w_t: torch.Tensor
    qkv_b: torch.Tensor
    out_w_t: torch.Tensor
    out_b: torch.Tensor
    fc1_w_t: torch.Tensor
    fc1_b: torch.Tensor
    fc2_w_t: torch.Tensor
    fc2_b: torch.Tensor


class FastQwen3ASREngine:
    """In-place optimized gfx803 execution engine for Qwen3ASRModel."""

    CONV_BUCKETS = (1, 4, 16, 32)

    def __init__(
        self,
        qwen_model: Any,
        *,
        chunk_sec: float = 15.0,
        max_batch_size: int = 32,
        kv_budget_gib: float = 2.2,
        trim_silence: bool = True,
        use_triton_linear: bool = True,
        use_triton_decode_attn: bool = True,
        conv_chunksize: int = 32,
    ) -> None:
        self.qwen_model = qwen_model
        self.processor = qwen_model.processor
        self.thinker = qwen_model.model.thinker
        self.device = torch.device("cuda:0")
        self.dtype = torch.float16

        self.chunk_sec = chunk_sec
        self.max_batch_size = max_batch_size
        self.kv_budget_bytes = int(kv_budget_gib * (1024 ** 3))
        self.trim_silence = trim_silence
        self.use_triton_linear = use_triton_linear
        self.use_triton_decode_attn = use_triton_decode_attn
        self.conv_chunksize = conv_chunksize

        tcfg = self.thinker.config.text_config
        acfg = self.thinker.config.audio_config

        self.num_layers = tcfg.num_hidden_layers
        self.hidden_size = tcfg.hidden_size
        self.num_q_heads = tcfg.num_attention_heads
        self.num_kv_heads = tcfg.num_key_value_heads
        self.head_dim = getattr(tcfg, "head_dim", self.hidden_size // self.num_q_heads)
        self.gqa_groups = self.num_q_heads // self.num_kv_heads
        self.q_dim = self.num_q_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.rms_eps = tcfg.rms_norm_eps

        self.audio_token_id = self.thinker.config.audio_token_id
        # Qwen3-ASR-0.6B config leaves pad_token_id unset; fall back to <|endoftext|> (151643).
        self.pad_token_id = tcfg.pad_token_id if tcfg.pad_token_id is not None else 151643
        self.eos_token_ids = (151645, 151643)

        # Supports both 1.7B (d_model=1024) and 0.6B (d_model=896).
        self.audio_d = acfg.d_model
        self.audio_num_heads = acfg.encoder_attention_heads
        self.audio_head_dim = acfg.d_model // acfg.encoder_attention_heads
        self.audio_scale = self.audio_head_dim ** -0.5
        self.n_window = acfg.n_window
        self.n_window_infer = acfg.n_window_infer

        # GPU Whisper log-mel buffers (exact match to WhisperFeatureExtractor)
        fe = self.processor.feature_extractor
        self.n_fft = int(fe.n_fft)
        self.hop_length = int(fe.hop_length)
        self.mel_filters_t = torch.from_numpy(fe.mel_filters).to(self.device, dtype=torch.float32).t().contiguous()
        self.hann_window = torch.hann_window(self.n_fft, device=self.device, dtype=torch.float32)

        # Precompute 1D RoPE cos/sin table up to 4096 positions in fp16
        inv_freq = self.thinker.model.rotary_emb.inv_freq.float().to(self.device)
        attn_scale = float(self.thinker.model.rotary_emb.attention_scaling)
        pos = torch.arange(4096, device=self.device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.rope_cos = (emb.cos() * attn_scale).to(self.dtype).contiguous()
        self.rope_sin = (emb.sin() * attn_scale).to(self.dtype).contiguous()

        self.embed_tokens = self.thinker.model.embed_tokens
        self.final_norm_w = self.thinker.model.norm.weight.detach()
        self.lm_head_w = self.thinker.lm_head.weight.detach()

        self.text_layers: List[_FastTextLayer] = []
        self._optimize_text_layers()

        self.audio_layers: List[_FastAudioLayer] = []
        self._optimize_audio_tower()

        # Pre-tokenized (prefix_ids, suffix_ids) cache per language
        self._prompt_token_cache: dict[str, Tuple[List[int], List[int]]] = {}
        torch.cuda.empty_cache()

    @torch.no_grad()
    def _optimize_text_layers(self) -> None:
        layers = self.thinker.model.layers
        for i in range(len(layers)):
            layer = layers[i]
            attn = layer.self_attn
            mlp = layer.mlp

            qkv_w = torch.cat([attn.q_proj.weight.data, attn.k_proj.weight.data, attn.v_proj.weight.data], dim=0)
            qkv_w_t = qkv_w.t().contiguous()
            del qkv_w
            attn.q_proj = None
            attn.k_proj = None
            attn.v_proj = None

            o_w_t = attn.o_proj.weight.data.t().contiguous()
            attn.o_proj = None

            gu_w = torch.cat([mlp.gate_proj.weight.data, mlp.up_proj.weight.data], dim=0)
            gu_w_t = gu_w.t().contiguous()
            del gu_w
            mlp.gate_proj = None
            mlp.up_proj = None

            down_w_t = mlp.down_proj.weight.data.t().contiguous()
            mlp.down_proj = None

            self.text_layers.append(
                _FastTextLayer(
                    in_norm_w=layer.input_layernorm.weight.detach(),
                    post_norm_w=layer.post_attention_layernorm.weight.detach(),
                    q_norm_w=attn.q_norm.weight.detach(),
                    k_norm_w=attn.k_norm.weight.detach(),
                    qkv_w_t=qkv_w_t,
                    o_w_t=o_w_t,
                    gate_up_w_t=gu_w_t,
                    down_w_t=down_w_t,
                    eps=self.rms_eps,
                )
            )

    @torch.no_grad()
    def _optimize_audio_tower(self) -> None:
        at = self.thinker.audio_tower
        at.conv_chunksize = self.conv_chunksize
        self.conv2d1 = at.conv2d1
        self.conv2d2 = at.conv2d2
        self.conv2d3 = at.conv2d3
        self.conv_out_w_t = at.conv_out.weight.data.t().contiguous()
        at.conv_out = None
        self.pos_emb = at.positional_embedding.positional_embedding.to(device=self.device, dtype=self.dtype).contiguous()
        self.audio_ln_post_w = at.ln_post.weight.detach()
        self.audio_ln_post_b = at.ln_post.bias.detach()
        self.audio_proj1_w_t = at.proj1.weight.data.t().contiguous()
        self.audio_proj1_b = at.proj1.bias.detach()
        at.proj1 = None
        self.audio_proj2_w_t = at.proj2.weight.data.t().contiguous()
        self.audio_proj2_b = at.proj2.bias.detach()
        at.proj2 = None

        for i in range(len(at.layers)):
            ly = at.layers[i]
            sa = ly.self_attn
            qkv_w = torch.cat([sa.q_proj.weight.data, sa.k_proj.weight.data, sa.v_proj.weight.data], dim=0)
            qkv_w_t = qkv_w.t().contiguous()
            del qkv_w
            qkv_b = torch.cat([sa.q_proj.bias.data, sa.k_proj.bias.data, sa.v_proj.bias.data], dim=0).contiguous()
            sa.q_proj = None
            sa.k_proj = None
            sa.v_proj = None

            out_w_t = sa.out_proj.weight.data.t().contiguous()
            out_b = sa.out_proj.bias.detach()
            sa.out_proj = None

            fc1_w_t = ly.fc1.weight.data.t().contiguous()
            fc1_b = ly.fc1.bias.detach()
            ly.fc1 = None

            fc2_w_t = ly.fc2.weight.data.t().contiguous()
            fc2_b = ly.fc2.bias.detach()
            ly.fc2 = None

            self.audio_layers.append(
                _FastAudioLayer(
                    attn_ln_w=ly.self_attn_layer_norm.weight.detach(),
                    attn_ln_b=ly.self_attn_layer_norm.bias.detach(),
                    final_ln_w=ly.final_layer_norm.weight.detach(),
                    final_ln_b=ly.final_layer_norm.bias.detach(),
                    qkv_w_t=qkv_w_t,
                    qkv_b=qkv_b,
                    out_w_t=out_w_t,
                    out_b=out_b,
                    fc1_w_t=fc1_w_t,
                    fc1_b=fc1_b,
                    fc2_w_t=fc2_w_t,
                    fc2_b=fc2_b,
                )
            )

    @torch.inference_mode()
    def warmup(self) -> None:
        """Pre-warm fixed MIOpen conv2d buckets and Triton JIT kernels at startup."""
        for bk in self.CONV_BUCKETS:
            dummy = torch.zeros((bk, 1, 128, 100), device=self.device, dtype=self.dtype)
            h = F.gelu(self.conv2d1(dummy))
            h = F.gelu(self.conv2d2(h))
            _ = F.gelu(self.conv2d3(h))
        # Warm Triton kernels (small-M GEMM for M=1,2,4,8, GEMV lm_head, GQA decode)
        dummy_wav = np.zeros((SAMPLE_RATE,), dtype=np.float32)
        dummy_wav[1000:2000] = 0.05
        self._run_batch([dummy_wav], "Korean", max_new_override=4)
        self._run_batch([dummy_wav] * 2, "Korean", max_new_override=4)
        self._run_batch([dummy_wav] * 4, "Korean", max_new_override=4)
        self._run_batch([dummy_wav] * 8, "Korean", max_new_override=4)
        torch.cuda.synchronize()

    def _get_prompt_tokens(self, language: str) -> Tuple[List[int], List[int]]:
        if language not in self._prompt_token_cache:
            prompt = self.qwen_model._build_text_prompt("", language)
            tok = self.processor.tokenizer
            ids = tok(prompt, add_special_tokens=False)["input_ids"]
            pos = ids.index(self.audio_token_id)
            self._prompt_token_cache[language] = (ids[:pos], ids[pos + 1 :])
        return self._prompt_token_cache[language]

    @staticmethod
    def _feat_extract_out_lens_int(length: int) -> int:
        leave = length % 100
        feat = (leave - 1) // 2 + 1
        return ((feat - 1) // 2 + 1 - 1) // 2 + 1 + (length // 100) * 13

    @staticmethod
    def _feat_extract_out_lens(input_lengths: torch.Tensor) -> torch.Tensor:
        leave = input_lengths % 100
        feat = (leave - 1) // 2 + 1
        return ((feat - 1) // 2 + 1 - 1) // 2 + 1 + (input_lengths // 100) * 13

    def _prepare_batch_gpu(
        self,
        chunk_wavs: List[np.ndarray],
        language: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
        """GPU Whisper log-mel + left-padded prompt input_ids/attention_mask."""
        B = len(chunk_wavs)
        lens = [w.shape[0] for w in chunk_wavs]
        max_len = max(lens)
        batch_np = np.zeros((B, max_len), dtype=np.float32)
        for i, w in enumerate(chunk_wavs):
            batch_np[i, : w.shape[0]] = w

        wt = torch.from_numpy(batch_np).to(self.device, dtype=torch.float32)
        stft = torch.stft(wt, self.n_fft, self.hop_length, window=self.hann_window, return_complex=True)
        magnitudes = stft[..., :-1].abs() ** 2  # [B, 201, T]
        mel_spec = torch.matmul(self.mel_filters_t, magnitudes)  # [B, 128, T]
        log_spec = torch.clamp(mel_spec, min=1e-10).log10()

        feat_lens = [l // self.hop_length for l in lens]
        # Normalize each sample over its valid mel frames and concatenate valid frames
        mel_parts = []
        audio_tok_lens = []
        for i, fl in enumerate(feat_lens):
            sub = log_spec[i, :, :fl]
            mx = sub.max()
            sub = torch.maximum(sub, mx - 8.0)
            sub = (sub + 4.0) * 0.25
            mel_parts.append(sub.to(self.dtype))
            audio_tok_lens.append(self._feat_extract_out_lens_int(fl))
        concat_mel = torch.cat(mel_parts, dim=1)  # [128, total_mel] fp16

        prefix_ids, suffix_ids = self._get_prompt_tokens(language)
        seqs = [prefix_ids + [self.audio_token_id] * alen + suffix_ids for alen in audio_tok_lens]
        max_seq = max(len(s) for s in seqs)

        input_ids_np = np.full((B, max_seq), self.pad_token_id, dtype=np.int64)
        attn_mask_np = np.zeros((B, max_seq), dtype=np.int64)
        for i, s in enumerate(seqs):
            pad = max_seq - len(s)
            input_ids_np[i, pad:] = s
            attn_mask_np[i, pad:] = 1

        input_ids = torch.from_numpy(input_ids_np).to(self.device)
        attention_mask = torch.from_numpy(attn_mask_np).to(self.device)
        return input_ids, attention_mask, concat_mel, feat_lens

    def _run_conv_bucketed(self, padded_feature: torch.Tensor) -> torch.Tensor:
        """Run conv2d1/2/3 using fixed batch-size buckets (1, 4, 16, 32) to prevent MIOpen stalls."""
        N = padded_feature.shape[0]
        outs = []
        pos = 0
        max_bk = self.CONV_BUCKETS[-1]
        while pos < N:
            rem = N - pos
            take = min(rem, max_bk)
            chunk = padded_feature[pos : pos + take]
            # Pick smallest bucket >= take
            bk = max_bk
            for candidate in self.CONV_BUCKETS:
                if take <= candidate:
                    bk = candidate
                    break
            if take < bk:
                pad_shape = (bk - take, chunk.shape[1], chunk.shape[2], chunk.shape[3])
                chunk_in = torch.cat([chunk, torch.zeros(pad_shape, device=chunk.device, dtype=chunk.dtype)], dim=0)
                h = F.gelu(self.conv2d1(chunk_in))
                h = F.gelu(self.conv2d2(h))
                h = F.gelu(self.conv2d3(h))
                outs.append(h[:take])
            else:
                h = F.gelu(self.conv2d1(chunk))
                h = F.gelu(self.conv2d2(h))
                h = F.gelu(self.conv2d3(h))
                outs.append(h)
            pos += take
        return torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]

    def _encode_audio_batch(
        self,
        concat_mel: torch.Tensor,  # [128, total_mel] fp16
        feat_lens_list: List[int],
    ) -> torch.Tensor:
        feature_lens = torch.tensor(feat_lens_list, dtype=torch.long, device=self.device)
        aftercnn_lens = self._feat_extract_out_lens(feature_lens)
        win2 = self.n_window * 2  # 100
        chunk_num = torch.ceil(feature_lens / win2).long()

        chunk_lengths = torch.full((int(chunk_num.sum().item()),), win2, dtype=torch.long, device=self.device)
        tail_idx = F.pad(chunk_num, (1, 0), value=-1).cumsum(0)[1:]
        rem = feature_lens % win2
        chunk_lengths[tail_idx] = torch.where(rem == 0, torch.full_like(rem, win2), rem)

        chunk_list = concat_mel.t().split(chunk_lengths.tolist(), dim=0)
        padded_feature = torch.nn.utils.rnn.pad_sequence(chunk_list, batch_first=True).transpose(1, 2)
        # Ensure width is exact win2 (100) so MIOpen sees fixed spatial shape (128, 100)
        if padded_feature.shape[-1] < win2:
            padded_feature = F.pad(padded_feature, (0, win2 - padded_feature.shape[-1]))
        feat_lens_after_cnn = self._feat_extract_out_lens(chunk_lengths)
        max_cnn_w = self._feat_extract_out_lens_int(win2)
        padded_mask_after_cnn = torch.zeros((len(feat_lens_after_cnn), max_cnn_w), dtype=torch.bool, device=self.device)
        for idx, l_val in enumerate(feat_lens_after_cnn.tolist()):
            padded_mask_after_cnn[idx, :l_val] = True

        padded_feature = padded_feature.unsqueeze(1)  # [N_conv, 1, 128, 100]
        padded_embed = self._run_conv_bucketed(padded_feature)

        b, c, f, t = padded_embed.size()
        padded_embed = torch.matmul(
            padded_embed.permute(0, 3, 1, 2).contiguous().view(b * t, c * f),
            self.conv_out_w_t,
        ).view(b, t, -1)
        padded_embed = padded_embed + self.pos_emb[:t, :].unsqueeze(0)
        hidden = padded_embed[padded_mask_after_cnn]

        window_aftercnn = max_cnn_w * (self.n_window_infer // win2)  # 104
        spans: List[Tuple[int, int]] = []
        offset = 0
        for cnn_len_t in aftercnn_lens.tolist():
            n_full = cnn_len_t // window_aftercnn
            for _ in range(n_full):
                spans.append((offset, offset + window_aftercnn))
                offset += window_aftercnn
            r = cnn_len_t % window_aftercnn
            if r:
                spans.append((offset, offset + r))
                offset += r

        full_starts = [s for s, e in spans if e - s == window_aftercnn]
        rem_spans = [(s, e) for s, e in spans if e - s != window_aftercnn]
        all_full_contiguous = len(rem_spans) == 0
        if full_starts and not all_full_contiguous:
            full_idx = torch.cat([torch.arange(s, s + window_aftercnn, device=self.device) for s in full_starts])
        else:
            full_idx = None

        H = self.audio_num_heads
        D = self.audio_head_dim
        scale = self.audio_scale
        clamp_val = torch.finfo(self.dtype).max - 1000.0
        L_tot = hidden.shape[0]

        for ly in self.audio_layers:
            residual = hidden
            h = F.layer_norm(hidden, (self.audio_d,), ly.attn_ln_w, ly.attn_ln_b)
            qkv = torch.matmul(h, ly.qkv_w_t) + ly.qkv_b
            q, k, v = qkv.split(self.audio_d, dim=-1)

            if all_full_contiguous:
                nw = len(full_starts)
                qf = q.view(nw, window_aftercnn, H, D).transpose(1, 2).float() * scale
                kf = k.view(nw, window_aftercnn, H, D).transpose(1, 2).float()
                vf = v.view(nw, window_aftercnn, H, D).transpose(1, 2).float()
                scores = torch.matmul(qf, kf.transpose(-1, -2))
                attn_out = torch.matmul(scores.softmax(-1), vf).to(self.dtype)
                attn_out = attn_out.transpose(1, 2).contiguous().view(L_tot, self.audio_d)
            else:
                attn_out = torch.empty((L_tot, self.audio_d), device=self.device, dtype=self.dtype)
                if full_starts:
                    nw = len(full_starts)
                    qf = q[full_idx].view(nw, window_aftercnn, H, D).transpose(1, 2).float() * scale
                    kf = k[full_idx].view(nw, window_aftercnn, H, D).transpose(1, 2).float()
                    vf = v[full_idx].view(nw, window_aftercnn, H, D).transpose(1, 2).float()
                    scores = torch.matmul(qf, kf.transpose(-1, -2))
                    of = torch.matmul(scores.softmax(-1), vf).to(self.dtype)
                    attn_out[full_idx] = of.transpose(1, 2).contiguous().view(-1, self.audio_d)
                for s, e in rem_spans:
                    sl = e - s
                    qr = q[s:e].view(1, sl, H, D).transpose(1, 2).float() * scale
                    kr = k[s:e].view(1, sl, H, D).transpose(1, 2).float()
                    vr = v[s:e].view(1, sl, H, D).transpose(1, 2).float()
                    sr = torch.matmul(qr, kr.transpose(-1, -2))
                    or_ = torch.matmul(sr.softmax(-1), vr).to(self.dtype)
                    attn_out[s:e] = or_.transpose(1, 2).contiguous().view(sl, self.audio_d)

            hidden = residual + (torch.matmul(attn_out, ly.out_w_t) + ly.out_b)
            residual = hidden
            h = F.layer_norm(hidden, (self.audio_d,), ly.final_ln_w, ly.final_ln_b)
            h = F.gelu(torch.matmul(h, ly.fc1_w_t) + ly.fc1_b)
            hidden = residual + (torch.matmul(h, ly.fc2_w_t) + ly.fc2_b)
            hidden = torch.clamp(hidden, min=-clamp_val, max=clamp_val)

        hidden = F.layer_norm(hidden, (self.audio_d,), self.audio_ln_post_w, self.audio_ln_post_b)
        hidden = F.gelu(torch.matmul(hidden, self.audio_proj1_w_t) + self.audio_proj1_b)
        hidden = torch.matmul(hidden, self.audio_proj2_w_t) + self.audio_proj2_b
        return hidden

    @staticmethod
    def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        rot = torch.cat((-x2, x1), dim=-1)
        return (x * cos) + (rot * sin)

    def _prefill_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        causal_bias: torch.Tensor,
    ) -> torch.Tensor:
        mb, Hq, L, D = q.shape
        Hkv = k.shape[1]
        kr = k[:, :, None, :, :].expand(mb, Hkv, self.gqa_groups, L, D).reshape(mb, Hq, L, D).float()
        vr = v[:, :, None, :, :].expand(mb, Hkv, self.gqa_groups, L, D).reshape(mb, Hq, L, D).float()
        scores = torch.matmul(q.float() * (D ** -0.5), kr.transpose(-1, -2))
        scores = scores + causal_bias
        probs = scores.softmax(dim=-1)
        out = torch.matmul(probs, vr).to(self.dtype)
        return out.transpose(1, 2).contiguous().view(mb, L, Hq * D)

    def _decode_attention_bmm(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        seq_len: int,
        mask2d: Optional[torch.Tensor],
    ) -> torch.Tensor:
        B, Hq, _, D = q.shape
        Hkv = self.num_kv_heads
        qg = (q.float() * (D ** -0.5)).view(B * Hkv, self.gqa_groups, D)
        k_sub = k_cache[:, :, :seq_len, :].float().view(B * Hkv, seq_len, D)
        v_sub = v_cache[:, :, :seq_len, :].float().view(B * Hkv, seq_len, D)
        scores = torch.bmm(qg, k_sub.transpose(1, 2))
        if mask2d is not None:
            m = mask2d[:, :seq_len]
            m = m[:, None, None, :].expand(B, Hkv, self.gqa_groups, seq_len).reshape(B * Hkv, self.gqa_groups, seq_len)
            scores = scores.masked_fill(m == 0, -1e30)
        probs = scores.softmax(dim=-1)
        out = torch.bmm(probs, v_sub).to(self.dtype)
        return out.view(B, Hq, 1, D)

    @torch.inference_mode()
    def _run_batch(
        self,
        chunk_wavs: List[np.ndarray],
        language: str,
        stats: Optional[dict] = None,
        max_new_override: Optional[int] = None,
    ) -> List[str]:
        B = len(chunk_wavs)

        t0 = time.perf_counter()
        input_ids, attention_mask, concat_mel, feat_lens = self._prepare_batch_gpu(chunk_wavs, language)
        t_proc = time.perf_counter() - t0

        L_prompt = input_ids.shape[1]
        max_wav_sec = max(w.shape[0] for w in chunk_wavs) / float(SAMPLE_RATE)
        if max_new_override is not None:
            max_new_tokens = max_new_override
        else:
            # Generous cap for Korean speech (~16 tok/s + buffer), bounded [96, 384]
            max_new_tokens = max(96, min(384, int(math.ceil(max_wav_sec * 16.0)) + 32))
        max_total_len = L_prompt + max_new_tokens

        # 1. Batched windowed audio encoder
        t1 = time.perf_counter()
        audio_features = self._encode_audio_batch(concat_mel, feat_lens)
        inputs_embeds = self.embed_tokens(input_ids)
        audio_mask = (input_ids == self.audio_token_id).unsqueeze(-1).expand_as(inputs_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(audio_mask, audio_features)
        del concat_mel, audio_features, audio_mask
        t_audio = time.perf_counter() - t1

        # 2. Pre-allocate static KV cache
        t2 = time.perf_counter()
        k_caches = [
            torch.empty((B, self.num_kv_heads, max_total_len, self.head_dim), device=self.device, dtype=self.dtype)
            for _ in range(self.num_layers)
        ]
        v_caches = [
            torch.empty((B, self.num_kv_heads, max_total_len, self.head_dim), device=self.device, dtype=self.dtype)
            for _ in range(self.num_layers)
        ]

        has_pad = bool((attention_mask == 0).any().item())
        if has_pad:
            mask2d = torch.zeros((B, max_total_len), device=self.device, dtype=torch.int8)
            mask2d[:, :L_prompt] = attention_mask.to(torch.int8)
        else:
            mask2d = None

        pos_1d = attention_mask.long().cumsum(dim=-1) - 1
        pos_1d.masked_fill_(attention_mask == 0, 1)
        decode_base_pos = attention_mask.long().sum(dim=-1)

        # 3. Microbatched prefill
        mb_size = min(B, 8)
        last_hidden = torch.empty((B, self.hidden_size), device=self.device, dtype=self.dtype)
        triu_mask = torch.triu(
            torch.full((L_prompt, L_prompt), -1e9, device=self.device, dtype=torch.float32),
            diagonal=1,
        )

        for b0 in range(0, B, mb_size):
            b1 = min(B, b0 + mb_size)
            mb = b1 - b0
            h = inputs_embeds[b0:b1]
            p_sub = pos_1d[b0:b1]
            cos = self.rope_cos[p_sub].unsqueeze(1)
            sin = self.rope_sin[p_sub].unsqueeze(1)

            if has_pad:
                k_pad = (attention_mask[b0:b1] == 0).float() * (-1e9)
                causal_bias = triu_mask[None, None, :, :] + k_pad[:, None, None, :]
            else:
                causal_bias = triu_mask[None, None, :, :]

            for l_idx, ly in enumerate(self.text_layers):
                residual = h
                hn = F.rms_norm(h, (self.hidden_size,), ly.in_norm_w, ly.eps)
                qkv = torch.matmul(hn.view(mb * L_prompt, self.hidden_size), ly.qkv_w_t)
                q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
                q = F.rms_norm(
                    q.view(mb, L_prompt, self.num_q_heads, self.head_dim),
                    (self.head_dim,), ly.q_norm_w, ly.eps,
                ).transpose(1, 2)
                k = F.rms_norm(
                    k.view(mb, L_prompt, self.num_kv_heads, self.head_dim),
                    (self.head_dim,), ly.k_norm_w, ly.eps,
                ).transpose(1, 2)
                v = v.view(mb, L_prompt, self.num_kv_heads, self.head_dim).transpose(1, 2)

                q = self._apply_rope(q, cos, sin)
                k = self._apply_rope(k, cos, sin)

                k_caches[l_idx][b0:b1, :, :L_prompt, :] = k
                v_caches[l_idx][b0:b1, :, :L_prompt, :] = v

                attn_out = self._prefill_attention(q, k, v, causal_bias)
                h = residual + torch.matmul(attn_out.view(mb * L_prompt, self.q_dim), ly.o_w_t).view(mb, L_prompt, self.hidden_size)

                residual = h
                hn = F.rms_norm(h, (self.hidden_size,), ly.post_norm_w, ly.eps)
                gu = torch.matmul(hn.view(mb * L_prompt, self.hidden_size), ly.gate_up_w_t)
                gate, up = gu.chunk(2, dim=-1)
                mlp_out = torch.matmul(F.silu(gate) * up, ly.down_w_t)
                h = residual + mlp_out.view(mb, L_prompt, self.hidden_size)

            last_hidden[b0:b1] = F.rms_norm(h[:, -1, :], (self.hidden_size,), self.final_norm_w, self.rms_eps)

        del inputs_embeds, triu_mask
        logits = fast_lm_head(last_hidden, self.lm_head_w, use_triton=self.use_triton_linear)
        next_tokens = logits.argmax(dim=-1)
        t_prefill = time.perf_counter() - t2

        # 4. Fast greedy decode loop
        t3 = time.perf_counter()
        generated = torch.empty((B, max_new_tokens), device=self.device, dtype=torch.long)
        generated[:, 0] = next_tokens
        eos0, eos1 = self.eos_token_ids
        finished = (next_tokens == eos0) | (next_tokens == eos1)

        actual_steps = 1
        if max_new_tokens > 1 and not bool(finished.all().item()):
            for step in range(1, max_new_tokens):
                cur_pos = L_prompt + step - 1
                seq_len = cur_pos + 1
                if mask2d is not None:
                    mask2d[:, cur_pos] = 1

                cur_in = torch.where(finished, torch.full_like(next_tokens, self.pad_token_id), next_tokens)
                h = self.embed_tokens(cur_in)
                p_step = decode_base_pos + (step - 1)
                cos = self.rope_cos[p_step][:, None, None, :]
                sin = self.rope_sin[p_step][:, None, None, :]

                for l_idx, ly in enumerate(self.text_layers):
                    residual = h
                    hn = F.rms_norm(h, (self.hidden_size,), ly.in_norm_w, ly.eps)
                    qkv = fast_linear_kn(hn, ly.qkv_w_t, use_triton=self.use_triton_linear)
                    q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)

                    q = F.rms_norm(
                        q.view(B, self.num_q_heads, 1, self.head_dim),
                        (self.head_dim,), ly.q_norm_w, ly.eps,
                    )
                    k = F.rms_norm(
                        k.view(B, self.num_kv_heads, 1, self.head_dim),
                        (self.head_dim,), ly.k_norm_w, ly.eps,
                    )
                    v = v.view(B, self.num_kv_heads, 1, self.head_dim)

                    q = self._apply_rope(q, cos, sin)
                    k = self._apply_rope(k, cos, sin)

                    kc = k_caches[l_idx]
                    vc = v_caches[l_idx]
                    kc[:, :, cur_pos : cur_pos + 1, :] = k
                    vc[:, :, cur_pos : cur_pos + 1, :] = v

                    if self.use_triton_decode_attn:
                        attn_out = triton_gqa_decode(q, kc, vc, seq_len=seq_len, mask2d=mask2d)
                    else:
                        attn_out = self._decode_attention_bmm(q, kc, vc, seq_len=seq_len, mask2d=mask2d)

                    h = residual + fast_linear_kn(
                        attn_out.view(B, self.q_dim), ly.o_w_t, use_triton=self.use_triton_linear
                    )

                    residual = h
                    hn = F.rms_norm(h, (self.hidden_size,), ly.post_norm_w, ly.eps)
                    gu = fast_linear_kn(hn, ly.gate_up_w_t, use_triton=self.use_triton_linear)
                    gate, up = gu.chunk(2, dim=-1)
                    mlp_out = fast_linear_kn(F.silu(gate) * up, ly.down_w_t, use_triton=self.use_triton_linear)
                    h = residual + mlp_out

                hn = F.rms_norm(h, (self.hidden_size,), self.final_norm_w, self.rms_eps)
                logits = fast_lm_head(hn, self.lm_head_w, use_triton=self.use_triton_linear)
                next_tokens = logits.argmax(dim=-1)
                generated[:, step] = torch.where(finished, torch.full_like(next_tokens, eos0), next_tokens)
                finished = finished | (next_tokens == eos0) | (next_tokens == eos1)
                actual_steps = step + 1
                if (step & 3) == 3 and bool(finished.all().item()):
                    break

        t_decode = time.perf_counter() - t3
        del k_caches, v_caches

        gen_cpu = generated[:, :actual_steps].tolist()
        trimmed: List[List[int]] = []
        for seq in gen_cpu:
            cut = len(seq)
            for idx, tok in enumerate(seq):
                if tok == eos0 or tok == eos1:
                    cut = idx
                    break
            trimmed.append(seq[:cut])

        decoded = self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

        if stats is not None:
            stats["proc_s"] = stats.get("proc_s", 0.0) + t_proc
            stats["audio_s"] = stats.get("audio_s", 0.0) + t_audio
            stats["prefill_s"] = stats.get("prefill_s", 0.0) + t_prefill
            stats["decode_s"] = stats.get("decode_s", 0.0) + t_decode
            stats["decode_steps"] = stats.get("decode_steps", 0) + actual_steps
            stats["batches"] = stats.get("batches", 0) + 1
            stats["chunks"] = stats.get("chunks", 0) + B

        return list(decoded)

    def _dynamic_batch_size(self, chunk_sec: float) -> int:
        est_prompt = int(math.ceil(chunk_sec * 13.0)) + 32
        est_new = max(96, min(384, int(math.ceil(chunk_sec * 16.0)) + 32))
        est_total = est_prompt + est_new
        bytes_per_row = self.num_layers * 2 * self.num_kv_heads * est_total * self.head_dim * 2
        # Account for live free VRAM (another process like spirula may share the RX 570)
        try:
            free_dev, _ = torch.cuda.mem_get_info(self.device)
            cached_free = max(0, torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device))
            avail = free_dev + cached_free
            live_budget = min(self.kv_budget_bytes, max(256 * 1024 * 1024, int(avail * 0.60)))
        except Exception:
            live_budget = self.kv_budget_bytes
        vram_cap = max(1, live_budget // max(1, bytes_per_row))
        return max(1, min(self.max_batch_size, vram_cap))

    def _run_batch_oom_safe(
        self,
        batch_wavs: List[np.ndarray],
        language: str,
        stats: Optional[dict] = None,
    ) -> List[str]:
        """Run a batch, automatically halving and retrying on transient VRAM OOM."""
        try:
            return self._run_batch(batch_wavs, language=language, stats=stats)
        except torch.OutOfMemoryError:
            if len(batch_wavs) <= 1:
                raise
            torch.cuda.empty_cache()
            mid = len(batch_wavs) // 2
            left = self._run_batch_oom_safe(batch_wavs[:mid], language=language, stats=stats)
            right = self._run_batch_oom_safe(batch_wavs[mid:], language=language, stats=stats)
            return left + right

    def transcribe_file(
        self,
        path: str,
        language: str = "Korean",
        stats: Optional[dict] = None,
    ) -> str:
        t0 = time.perf_counter()
        wav = decode_audio_fast(path, sr=SAMPLE_RATE)
        t_dec = time.perf_counter() - t0
        if stats is not None:
            stats["decode_io_s"] = t_dec
            stats["orig_audio_s"] = wav.shape[0] / float(SAMPLE_RATE)
        if wav.shape[0] == 0:
            return ""
        return self.transcribe_waveform(wav, language=language, stats=stats)

    def transcribe_waveform(
        self,
        wav: np.ndarray,
        language: str = "Korean",
        stats: Optional[dict] = None,
    ) -> str:
        t0 = time.perf_counter()
        chunks = split_audio_fast(
            wav,
            sr=SAMPLE_RATE,
            max_chunk_sec=self.chunk_sec,
            trim_silence=self.trim_silence,
        )
        t_split = time.perf_counter() - t0
        if stats is not None:
            stats["split_s"] = t_split
            stats["kept_audio_s"] = sum(c.shape[0] for c in chunks) / float(SAMPLE_RATE)
        if not chunks:
            return ""

        indexed = sorted(enumerate(chunks), key=lambda x: x[1].shape[0])
        raw_outputs: List[str] = [""] * len(chunks)

        i = 0
        n = len(indexed)
        while i < n:
            cur_max_sec = indexed[min(n - 1, i + self.max_batch_size - 1)][1].shape[0] / float(SAMPLE_RATE)
            bsz = self._dynamic_batch_size(cur_max_sec)
            batch_items = indexed[i : i + bsz]
            batch_wavs = [c for _, c in batch_items]
            outs = self._run_batch_oom_safe(batch_wavs, language=language, stats=stats)
            for (orig_idx, _), out in zip(batch_items, outs):
                raw_outputs[orig_idx] = out
            i += len(batch_items)

        texts: List[str] = []
        for out in raw_outputs:
            _, txt = parse_asr_output(out, user_language=language)
            if txt:
                texts.append(txt)
        return " ".join(texts).strip()
