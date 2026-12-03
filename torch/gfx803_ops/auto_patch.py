"""1-line HuggingFace / PyTorch Polaris (gfx803) Auto-Accelerator.

Provides :func:`optimize_model` to automatically accelerate any PyTorch,
``transformers``, or ``diffusers`` model (Llama, Qwen2/3, Mistral, Gemma,
Whisper, TinyLlama, Stable Diffusion UNet, etc.) on AMD Polaris (gfx803):

  1. Installs Polaris Wave64 FlashAttention-2 / chunked SDPA globally on
     ``torch.nn.functional.scaled_dot_product_attention``.
  2. Replaces eligible ``nn.Linear`` layers in-place with packed 4-bit
     :class:`~gfx803_ops._w4a16.W4A16Linear` modules (~3.88x weight VRAM
     compression at ``group_size=128``), safely skipping sensitive output/embedding
     heads and incompatible input dimensions.
  3. Fuses ``torch.nn.RMSNorm`` and HuggingFace ``*RMSNorm`` modules (e.g.
     ``LlamaRMSNorm``, ``Qwen2RMSNorm``, ``MistralRMSNorm``) with
     :func:`~gfx803_ops._fused_ops.fused_rms_norm` while preserving exact
     ``state_dict()`` key compatibility.

Zero external dependencies beyond PyTorch and ``gfx803_ops``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn

from ._fused_ops import fused_rms_norm
from ._w4a16 import W4A16Linear, _SUPPORTED_GROUP_SIZES

_VALID_QUANTIZE_MODES = ("w4a16", "w4a16_asym", "none")
_UNIT_OFFSET_HF_RMSNORMS = frozenset({"GemmaRMSNorm", "Gemma2RMSNorm", "Gemma3RMSNorm"})


@dataclass
class OptimizationReport:
    """Summary metrics returned by :func:`optimize_model`."""

    sdpa_installed: bool
    linear_layers_quantized: int
    linear_layers_skipped: int
    norm_layers_fused: int
    fp16_weight_mb: float
    optimized_weight_mb: float
    compression_ratio: float
    quantize_mode: str
    group_size: int
    skipped_names: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """Return a crisp, human-readable summary of applied optimizations."""
        if self.quantize_mode == "none":
            linear_str = "0 quantized (quantize='none')"
        else:
            skipped_preview = ""
            if self.skipped_names:
                shown = self.skipped_names[:4]
                extra = len(self.skipped_names) - len(shown)
                suffix = f", +{extra} more" if extra > 0 else ""
                skipped_preview = f" ({', '.join(shown)}{suffix})"
            linear_str = (
                f"{self.linear_layers_quantized} quantized / "
                f"{self.linear_layers_skipped} skipped{skipped_preview}"
            )

        if self.quantize_mode == "none":
            quant_desc = "none (FP16/FP32 weights preserved)"
        else:
            quant_desc = f"{self.quantize_mode} (group_size={self.group_size})"

        sdpa_str = (
            "Native HIP Wave64 FlashAttention-2"
            if self.sdpa_installed
            else "Unchanged (PyTorch default)"
        )
        weight_str = (
            f"{self.fp16_weight_mb:.2f} MB \u2192 {self.optimized_weight_mb:.2f} MB "
            f"({self.compression_ratio:.2f}\u00d7)"
        )

        lines = [
            "=== gfx803_ops Auto-Patch Summary ===",
            f"  Quantization  : {quant_desc}",
            f"  Linear layers : {linear_str}",
            f"  Weights (FP16): {weight_str}",
            f"  RMSNorms fused: {self.norm_layers_fused}",
            f"  SDPA          : {sdpa_str}",
        ]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


class FusedRMSNormWrapper(nn.Module):
    """Drop-in RMSNorm wrapper delegating to :func:`gfx803_ops.fused_rms_norm`.

    Registers ``weight`` directly as ``self.weight`` (or ``None`` when affine is
    disabled) so ``state_dict()`` keys remain 100% identical to ``nn.RMSNorm``
    and HuggingFace ``*RMSNorm`` modules.
    """

    def __init__(
        self,
        weight: Optional[nn.Parameter],
        eps: Optional[float] = 1e-6,
        *,
        source_type: str = "RMSNorm",
    ) -> None:
        super().__init__()
        if weight is not None:
            if not isinstance(weight, nn.Parameter):
                weight = nn.Parameter(weight)
            self.weight = weight
        else:
            self.register_parameter("weight", None)
        self.eps: Optional[float] = None if eps is None else float(eps)
        self.variance_epsilon: Optional[float] = self.eps
        self._source_type = source_type

    @classmethod
    def from_module(cls, module: nn.Module) -> "FusedRMSNormWrapper":
        """Construct a :class:`FusedRMSNormWrapper` from a compatible RMSNorm module."""
        if hasattr(module, "variance_epsilon"):
            eps = module.variance_epsilon
        elif hasattr(module, "eps"):
            eps = module.eps
        else:
            eps = 1e-6
        weight = getattr(module, "weight", None)
        return cls(weight=weight, eps=eps, source_type=type(module).__name__)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eps = torch.finfo(x.dtype).eps if self.eps is None else self.eps
        return fused_rms_norm(x, self.weight, eps=eps)

    def extra_repr(self) -> str:
        dim = tuple(self.weight.shape) if self.weight is not None else None
        return f"weight_shape={dim}, eps={self.eps}, source={self._source_type}"


def _is_valid_eps(value: object, *, allow_none: bool = False) -> bool:
    if value is None:
        return allow_none
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_rmsnorm_like(module: nn.Module) -> bool:
    """Return True if ``module`` is an ``nn.RMSNorm`` or HF-style ``*RMSNorm`` safe to fuse."""
    if isinstance(module, FusedRMSNormWrapper):
        return False
    if getattr(module, "bias", None) is not None:
        return False

    nn_rms_norm = getattr(nn, "RMSNorm", None)
    if nn_rms_norm is not None and isinstance(module, nn_rms_norm):
        norm_shape = getattr(module, "normalized_shape", ())
        if len(norm_shape) != 1:
            return False
        weight = getattr(module, "weight", None)
        if weight is not None and (not isinstance(weight, nn.Parameter) or weight.ndim != 1):
            return False
        return _is_valid_eps(getattr(module, "eps", None), allow_none=True)

    cls_name = type(module).__name__
    if not cls_name.endswith("RMSNorm"):
        return False

    # HuggingFace Gemma*RMSNorm applies (1.0 + weight) instead of weight; do not alter semantics.
    if cls_name in _UNIT_OFFSET_HF_RMSNORMS and "transformers" in type(module).__module__:
        return False

    weight = getattr(module, "weight", None)
    if not isinstance(weight, nn.Parameter) or weight.ndim != 1:
        return False

    if hasattr(module, "variance_epsilon"):
        return _is_valid_eps(module.variance_epsilon, allow_none=False)
    if hasattr(module, "eps"):
        return _is_valid_eps(module.eps, allow_none=False)
    return False


def _matches_skip(full_name: str, leaf_name: str, skip_set: frozenset[str]) -> bool:
    if not skip_set:
        return False
    if full_name and full_name in skip_set:
        return True
    if leaf_name and leaf_name in skip_set:
        return True
    if full_name:
        for segment in full_name.split("."):
            if segment in skip_set:
                return True
    return False


def _can_quantize_linear(
    module: nn.Linear,
    full_name: str,
    leaf_name: str,
    skip_set: frozenset[str],
    min_quant_features: int,
    group_size: int,
) -> bool:
    if _matches_skip(full_name, leaf_name, skip_set):
        return False
    if module.weight.is_meta:
        return False
    k = module.in_features
    if module.out_features <= 0:
        return False
    if k < max(min_quant_features, group_size):
        return False
    if (k % group_size) != 0 or (k % 8) != 0:
        return False
    return True


def _model_weight_bytes_fp16_equiv(model: nn.Module) -> int:
    """Measure deduplicated weight memory in bytes (FP16-equivalent for floating params)."""
    seen_ids: set[int] = set()
    total = 0

    for param in model.parameters():
        pid = id(param)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        if param.is_floating_point():
            total += param.numel() * 2
        else:
            total += param.numel() * param.element_size()

    for mod in model.modules():
        if isinstance(mod, W4A16Linear):
            for buf in (mod.qweight, mod.scales, mod.zeros, mod.bias):
                if buf is None:
                    continue
                bid = id(buf)
                if bid in seen_ids:
                    continue
                seen_ids.add(bid)
                total += buf.numel() * buf.element_size()

    return total


def optimize_model(
    model: nn.Module,
    *,
    quantize: str = "w4a16",
    group_size: int = 128,
    min_quant_features: int = 256,
    skip_modules: tuple[str, ...] = ("lm_head", "embed_tokens", "wte", "wpe", "head"),
    fuse_norms: bool = True,
    install_sdpa: bool = True,
    sdpa_half: bool = True,
) -> tuple[nn.Module, OptimizationReport]:
    """Auto-accelerate a PyTorch / HuggingFace model in-place for AMD Polaris (gfx803).

    Args:
        model: Any ``nn.Module`` (e.g. Llama, Qwen2/3, Mistral, Gemma, Whisper, SD UNet).
        quantize: Linear weight quantization mode:
            - ``"w4a16"``: Symmetric 4-bit weights (``z=8.0``), FP16 scales/activations.
            - ``"w4a16_asym"``: Asymmetric 4-bit weights with per-group FP16 zero-points.
            - ``"none"``: Leave ``nn.Linear`` layers untouched.
        group_size: W4A16 quantization group size along ``in_features`` (``32``, ``64``, or ``128``).
        min_quant_features: Minimum ``in_features`` required to quantize an ``nn.Linear``.
            Layers with ``in_features < max(min_quant_features, group_size)`` or not divisible
            by ``group_size`` and ``8`` are safely skipped.
        skip_modules: Module leaf names, path segments, or full dotted paths to exclude from
            W4A16 quantization (defaults protect output heads and embeddings).
        fuse_norms: If True, replace ``nn.RMSNorm`` and HuggingFace ``*RMSNorm`` modules with
            :class:`FusedRMSNormWrapper` calling :func:`gfx803_ops.fused_rms_norm`.
        install_sdpa: If True, calls ``gfx803_ops.install_sdpa(half=sdpa_half)`` so all
            ``F.scaled_dot_product_attention`` calls dispatch to Polaris Wave64 FlashAttention-2.
        sdpa_half: Passed to ``gfx803_ops.install_sdpa(half=sdpa_half)``.

    Returns:
        ``(model, report)`` where ``model`` is the optimized module and ``report`` is an
        :class:`OptimizationReport`.
    """
    if not isinstance(model, nn.Module):
        raise TypeError(f"Expected torch.nn.Module, got {type(model).__name__}.")
    if quantize not in _VALID_QUANTIZE_MODES:
        raise ValueError(
            f"Unsupported quantize={quantize!r}; expected one of {_VALID_QUANTIZE_MODES}."
        )
    if quantize != "none" and group_size not in _SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f"Unsupported group_size={group_size}; expected one of {_SUPPORTED_GROUP_SIZES}."
        )
    if min_quant_features < 0:
        raise ValueError(f"min_quant_features must be >= 0, got {min_quant_features}.")

    if install_sdpa:
        import gfx803_ops

        gfx803_ops.install_sdpa(half=sdpa_half)

    fp16_bytes = _model_weight_bytes_fp16_equiv(model)

    skip_set = frozenset(skip_modules)
    symmetric = quantize == "w4a16"
    do_quantize = quantize != "none"

    linear_quantized = 0
    linear_skipped = 0
    norm_fused = 0
    skipped_names: list[str] = []
    replaced_cache: dict[int, nn.Module] = {}

    def _transform_leaf(mod: nn.Module, full_name: str, leaf_name: str) -> Optional[nn.Module]:
        nonlocal linear_quantized, linear_skipped, norm_fused

        mid = id(mod)
        if mid in replaced_cache:
            return replaced_cache[mid]

        # Exact type check skips nn.LazyLinear, NonDynamicallyQuantizableLinear, LoRA wrappers, etc.
        if do_quantize and type(mod) is nn.Linear:
            if _can_quantize_linear(mod, full_name, leaf_name, skip_set, min_quant_features, group_size):
                q_mod = W4A16Linear.from_linear(mod, group_size=group_size, symmetric=symmetric)
                replaced_cache[mid] = q_mod
                linear_quantized += 1
                return q_mod
            linear_skipped += 1
            skipped_names.append(full_name or leaf_name or "<root>")
            return None

        if fuse_norms and _is_rmsnorm_like(mod):
            wrapped = FusedRMSNormWrapper.from_module(mod)
            replaced_cache[mid] = wrapped
            norm_fused += 1
            return wrapped

        return None

    # Handle the edge case where the root module itself is an nn.Linear or RMSNorm.
    root_replacement = _transform_leaf(model, "", "")
    if root_replacement is not None:
        model = root_replacement
    else:
        visited_containers: set[int] = set()

        def _walk(parent: nn.Module, prefix: str) -> None:
            pid = id(parent)
            if pid in visited_containers:
                return
            visited_containers.add(pid)

            for child_name, child in list(parent._modules.items()):
                if child is None:
                    continue
                full_name = f"{prefix}.{child_name}" if prefix else child_name
                replacement = _transform_leaf(child, full_name, child_name)
                if replacement is not None:
                    parent._modules[child_name] = replacement
                else:
                    _walk(child, full_name)

        _walk(model, "")

    opt_bytes = _model_weight_bytes_fp16_equiv(model)
    mb = 1024.0 * 1024.0
    fp16_weight_mb = fp16_bytes / mb
    optimized_weight_mb = opt_bytes / mb
    compression_ratio = (fp16_bytes / opt_bytes) if opt_bytes > 0 else 1.0

    report = OptimizationReport(
        sdpa_installed=bool(install_sdpa),
        linear_layers_quantized=linear_quantized,
        linear_layers_skipped=linear_skipped,
        norm_layers_fused=norm_fused,
        fp16_weight_mb=fp16_weight_mb,
        optimized_weight_mb=optimized_weight_mb,
        compression_ratio=compression_ratio,
        quantize_mode=quantize,
        group_size=group_size,
        skipped_names=skipped_names,
    )
    return model, report


__all__ = [
    "FusedRMSNormWrapper",
    "OptimizationReport",
    "optimize_model",
]
