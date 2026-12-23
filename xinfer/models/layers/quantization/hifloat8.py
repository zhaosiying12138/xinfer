"""HiFloat8 quantization for Linear layers (Ascend 950DT exclusive): per-tensor first, with selective fallback."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from xinfer.models.layers.quantization.base import METHODS, QuantConfig, QuantMethod, quant_config
from xinfer.ops import active_ops
from xinfer.ops.layout.mxfp8 import gate_up_interleave, rope_pair_permutation
from xinfer.ops.reference import hifloat8 as hifloat8_ref

QUANT_CONFIG_FILE = "quantization_config.json"

ALLOWED_HIFLOAT8_OPTIONS = frozenset({
    "granularity",
    "weight_scale_mode",
    "act_quant",
    "quantize_attention",
    "quantize_gdn",
    "quantize_alpha_beta",
    "quantize_action_head",
    "quantization_config",
    "layer_granularities",
    "act_scales",
    "allow_cpu",
})


def normalize_act_quant(value: str | None) -> str:
    val = str(value or "dynamic")
    if val in ("dynamic", "dynamic_per_token"):
        return "dynamic"
    if val in ("static", "static_per_tensor"):
        return "static"
    raise ValueError(f"unknown hifloat8 act_quant {value!r}")


def normalize_granularity(value: str | None, weight_scale_mode: str | None = None) -> tuple[str, str]:
    """Return ``(granularity, scale_compute_mode)`` normalized from config/options."""
    wsm = str(weight_scale_mode or "amax")
    gran = str(value or ("per_channel" if wsm == "per_channel" else "per_tensor"))
    if gran not in ("per_tensor", "per_channel"):
        raise ValueError(f"unknown hifloat8 granularity {gran!r}; expected 'per_tensor' or 'per_channel'")
    if wsm in ("per_tensor", "per_channel"):
        gran = wsm
        wsm = "amax"
    elif wsm not in ("amax", "mse"):
        raise ValueError(f"unknown hifloat8 weight_scale_mode {weight_scale_mode!r}")
    return gran, wsm


def load_quantization_config(path: str | Path | None, explicit: str | Path | Mapping | None = None) -> dict | None:
    """Load ``quantization_config.json`` from an explicit path/mapping or auto-discover inside ``path``."""
    if explicit is not None:
        if isinstance(explicit, Mapping):
            return dict(explicit)
        cfg_path = Path(explicit)
        if cfg_path.is_dir():
            cfg_path = cfg_path / QUANT_CONFIG_FILE
        if not cfg_path.exists():
            raise FileNotFoundError(f"quantization_config file does not exist: {cfg_path}")
        return json.loads(cfg_path.read_text(encoding="utf-8"))
    if path is None:
        return None
    root = Path(path)
    if not root.is_dir():
        return None
    cfg_path = root / QUANT_CONFIG_FILE
    if not cfg_path.exists():
        return None
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def resolve_prequantized_config(
    path,
    prequant_cfg: dict,
    quantization,
    presets,
    default_groups,
) -> QuantConfig:
    """Resolve user ``quantization`` against a ``quantization_config.json`` v1 schema."""
    if prequant_cfg.get("quant_method") != "hifloat8":
        raise ValueError(f"unsupported checkpoint quantization_config {prequant_cfg!r}")
    schema = prequant_cfg.get("schema_version", 1)
    if schema != 1:
        raise ValueError(f"unsupported quantization_config schema_version {schema!r}")
    raw_groups = prequant_cfg.get("groups", default_groups)
    if isinstance(raw_groups, Mapping):
        exported_groups = {str(k): str(v) for k, v in raw_groups.items()}
    else:
        exported_groups = {str(g): "hifloat8" for g in raw_groups}
    gran, wsm = normalize_granularity(prequant_cfg.get("granularity"), prequant_cfg.get("weight_scale_mode"))
    act_q = normalize_act_quant(prequant_cfg.get("act_quant", "dynamic_per_token"))
    exported_opts: dict[str, Any] = {
        "granularity": gran,
        "weight_scale_mode": wsm,
        "act_quant": act_q,
    }
    for opt_key in ("quantize_attention", "quantize_gdn", "quantize_alpha_beta", "quantize_action_head",
                    "layer_granularities"):
        if opt_key in prequant_cfg:
            exported_opts[opt_key] = prequant_cfg[opt_key]

    if quantization is None or quantization == "hifloat8":
        return QuantConfig(groups=exported_groups, options={"hifloat8": exported_opts})
    user_quant = quant_config(quantization, presets)
    if "hifloat8" not in user_quant.groups.values():
        raise ValueError(f"checkpoint {path} is pre-quantized HiFloat8; incompatible with {quantization!r}")
    merged_groups = dict(user_quant.groups)
    for group, method in exported_groups.items():
        if group in merged_groups and merged_groups[group] != method:
            raise ValueError(
                f"checkpoint {path} has pre-quantized HiFloat8 group {group!r}; incompatible with "
                f"{merged_groups[group]!r}"
            )
        merged_groups[group] = method
    user_hf8 = user_quant.options.get("hifloat8", {}) or {}
    if not isinstance(user_hf8, Mapping):
        raise ValueError(f"unsupported hifloat8 quantization options {user_hf8!r}")
    merged_opts = {**user_quant.options, "hifloat8": {**exported_opts, **dict(user_hf8)}}
    return QuantConfig(default=user_quant.default, groups=merged_groups, options=merged_opts)


class HiFloat8(QuantMethod):
    """Per-tensor-first HiFloat8 weights and activations (with selective per-channel / per-token fallback).

    Options under ``QuantConfig.options["hifloat8"]``:
    - ``granularity``: ``"per_tensor"`` (default) or ``"per_channel"``
    - ``weight_scale_mode``: ``"amax"`` (default), ``"mse"``, or ``"per_tensor"`` / ``"per_channel"``
    - ``act_quant``: ``"dynamic"`` / ``"dynamic_per_token"`` (default) or ``"static"`` / ``"static_per_tensor"``
    """

    name = "hifloat8"

    def __init__(
        self,
        *,
        granularity: str | None = None,
        weight_scale_mode: str = "amax",
        act_quant: str = "dynamic",
        quantize_attention: bool = False,
        quantize_gdn: bool = False,
        quantize_alpha_beta: bool = False,
        quantize_action_head: bool = False,
        quantization_config: Any = None,
        layer_granularities: Mapping[str, Mapping[str, str]] | None = None,
        act_scales: Mapping[str, Any] | None = None,
        allow_cpu: bool = False,
    ):
        super().__init__()
        self.granularity, self.weight_scale_mode = normalize_granularity(granularity, weight_scale_mode)
        self.act_quant = normalize_act_quant(act_quant)
        self.quantize_attention = bool(quantize_attention)
        self.quantize_gdn = bool(quantize_gdn)
        self.quantize_alpha_beta = bool(quantize_alpha_beta)
        self.quantize_action_head = bool(quantize_action_head)
        self.quantization_config = quantization_config
        self.layer_granularities = dict(layer_granularities or {})
        self.act_scales = dict(act_scales or {})
        self.allow_cpu = bool(allow_cpu)

        ops = active_ops()
        self._quantize = ops.hifloat8_quantize
        self._rmsnorm_quantize = ops.hifloat8_rms_norm_quantize
        self._layernorm_quantize = ops.hifloat8_layer_norm_quantize
        self._silu_mul_quantize = ops.hifloat8_silu_mul_quantize
        self._gemm = ops.hifloat8_gemm
        self._gemm_epilogue = ops.hifloat8_gemm_epilogue
        self._gemm_glu_quantize = ops.hifloat8_gemm_glu_quantize
        self._qkv_rope_epilogue = ops.hifloat8_qkv_rope_epilogue
        self._gemm_rope = ops.hifloat8_gemm_rope
        self._gemm_silu_mul = ops.hifloat8_gemm_silu_mul
        self._gemm_residual = ops.hifloat8_gemm_residual

    def supports(self, in_features: int, out_features: int) -> bool:
        return in_features > 0 and out_features > 0

    def _per_tensor_for(self, prefix: str | None, kind: str) -> bool:
        if prefix and prefix in self.layer_granularities:
            ov = self.layer_granularities[prefix].get(kind)
            if ov in ("per_tensor", "per_channel", "per_token"):
                return ov == "per_tensor"
        return self.granularity == "per_tensor"

    def _per_tensor_act(self, prefix: str | None = None) -> bool:
        return self._per_tensor_for(prefix, "activation")

    def _static_scale_for(self, prefix: str | None, scale=None):
        if scale is not None:
            return scale
        if self.act_quant != "static":
            return None
        if prefix and prefix in self.act_scales:
            return self.act_scales[prefix]
        raise ValueError(
            f"hifloat8 act_quant='static' requires calibrated 'act_scale' buffers for {prefix!r}"
        )

    def quantize_weight(self, weight: torch.Tensor, *, prefix: str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if weight.device.type != "npu" and not (weight.device.type == "cpu" and self.allow_cpu):
            raise RuntimeError(
                f"HiFloat8 quantization is Ascend-exclusive and requires an NPU device, got {weight.device}"
            )
        gran = "per_tensor" if self._per_tensor_for(prefix, "weight") else "per_channel"
        if self.weight_scale_mode == "mse":
            return hifloat8_ref.quantize_weight(weight, mode="mse", granularity=gran)
        return self._quantize(weight, per_tensor=(gran == "per_tensor"))

    def quantize_activation(
        self, x: torch.Tensor, *, prefix: str | None = None, scale=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        per_tensor = self._per_tensor_act(prefix)
        act_s = self._static_scale_for(prefix, scale)
        return self._quantize(x, scale=act_s, per_tensor=per_tensor)

    def rmsnorm_quantize(
        self, x: torch.Tensor, weight: torch.Tensor, eps: float, *, prefix: str | None = None, scale=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        per_tensor = self._per_tensor_act(prefix)
        act_s = self._static_scale_for(prefix, scale)
        return self._rmsnorm_quantize(x, weight, eps, scale=act_s, per_tensor=per_tensor)

    def layernorm_quantize(
        self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float,
        *, prefix: str | None = None, scale=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        per_tensor = self._per_tensor_act(prefix)
        act_s = self._static_scale_for(prefix, scale)
        return self._layernorm_quantize(x, weight, bias, eps, scale=act_s, per_tensor=per_tensor)

    def gemm_epilogue(
        self, x, weight, bias=None, *, activation=None, residual=None, out_quant: bool = False,
        prefix: str | None = None, out_scale=None,
    ):
        out_pt = self._per_tensor_act(prefix)
        resolved_out_s = out_scale if out_scale is not None else (
            self._static_scale_for(prefix) if out_quant else None
        )
        return self._gemm_epilogue(
            x, weight, bias, activation=activation, residual=residual,
            out_quant=out_quant, out_scale=resolved_out_s, out_per_tensor=out_pt,
        )

    def gemm_glu_quantize(
        self, x, weight, *, prefix: str | None = None, scale=None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        per_tensor = self._per_tensor_act(prefix)
        act_s = self._static_scale_for(prefix, scale)
        return self._gemm_glu_quantize(x, weight, scale=act_s, per_tensor=per_tensor)

    def qkv_rope_epilogue(
        self, x, weight, bias, cos, sin, num_heads: int, head_dim: int, *, prefix: str | None = None
    ) -> torch.Tensor:
        return self._qkv_rope_epilogue(x, weight, bias, cos, sin, num_heads, head_dim)

    def process_weights_after_loading(self, layer) -> None:
        layout = layer.layout
        if hasattr(layer, "weight_q") and hasattr(layer, "weight_scales"):
            if hasattr(layer, "weight") and getattr(layer, "weight") is not None:
                del layer.weight
            if layout is not None:
                if hasattr(layout, "q_dim"):
                    perm = rope_pair_permutation(layout.q_dim, layout.k_dim, layout.head_dim, layer.weight_q.shape[0])
                else:
                    perm = gate_up_interleave(layout.intermediate)
                perm = perm.to(layer.weight_q.device)
                layer.weight_q.data = layer.weight_q.data[perm].contiguous()
                if layer.weight_scales.numel() > 1:
                    layer.weight_scales.data = layer.weight_scales.data[perm].contiguous()
                if layer.bias is not None:
                    layer.bias.data = layer.bias.data[perm].contiguous()
            return
        weight = layer.weight
        if weight.device.type != "npu" and not (weight.device.type == "cpu" and self.allow_cpu):
            raise RuntimeError(
                f"HiFloat8 quantization is Ascend-exclusive and requires an NPU device, got {weight.device}"
            )
        if layout is not None:
            if hasattr(layout, "q_dim"):
                perm = rope_pair_permutation(layout.q_dim, layout.k_dim, layout.head_dim, weight.shape[0])
            else:
                perm = gate_up_interleave(layout.intermediate)
            perm = perm.to(weight.device)
            weight = weight[perm].contiguous()
            if layer.bias is not None:
                layer.bias.data = layer.bias.data[perm].contiguous()
        if self.weight_scale_mode == "mse":
            q, scales = hifloat8_ref.quantize_weight(weight, mode="mse", granularity=self.granularity)
        elif self.granularity == "per_tensor":
            q, scales = self._quantize(weight, per_tensor=True)
        else:
            q, scales = self._quantize(weight, per_tensor=False)
        del layer.weight
        layer.register_buffer("weight_q", q, persistent=False)
        layer.register_buffer("weight_scales", scales, persistent=False)

    def _act_scale(self, layer):
        if self.act_quant != "static":
            return None
        scale = getattr(layer, "act_scale", None)
        if scale is None:
            raise ValueError(
                "hifloat8 act_quant='static' requires calibrated 'act_scale' buffers; "
                "export a static HiFloat8 checkpoint with tools/quantize_hifloat8.py --act-quant static"
            )
        return scale

    def _input(self, x: torch.Tensor, *, norm=None, input_act: str | None = None, scale=None):
        shape = x.shape[:-1]
        flat = x.reshape(-1, x.shape[-1])
        per_tensor = self._per_tensor_act()
        if norm is not None:
            q, scales = self._rmsnorm_quantize(flat, norm.weight, norm.eps, scale=scale, per_tensor=per_tensor)
        elif input_act == "silu_and_mul":
            q, scales = self._silu_mul_quantize(flat, scale=scale, per_tensor=per_tensor)
            return q, scales, shape
        else:
            if input_act is not None:
                raise ValueError(f"unknown input activation {input_act!r}")
            q, scales = self._quantize(flat, scale=scale, per_tensor=per_tensor)
        return q, scales, shape

    def _plain_gemm(self, a_q, a_scales, layer, shape, out_features: int | None = None) -> torch.Tensor:
        y = self._gemm(a_q, a_scales, layer.weight_q, layer.weight_scales, layer.bias)
        return y.reshape(*shape, layer.out_features if out_features is None else out_features)

    def apply(self, layer, x: torch.Tensor) -> torch.Tensor:
        a_q, a_scales, shape = self._input(x, scale=self._act_scale(layer))
        return self._plain_gemm(a_q, a_scales, layer, shape)

    def apply_fused(self, layer, x, *, norm=None, input_act: str | None = None, residual=None) -> torch.Tensor:
        a_q, a_scales, shape = self._input(x, norm=norm, input_act=input_act, scale=self._act_scale(layer))
        if residual is None:
            return self._plain_gemm(a_q, a_scales, layer, shape)
        res = residual.reshape(-1, layer.out_features)
        return self._gemm_residual(a_q, a_scales, layer.weight_q, layer.weight_scales, res, layer.bias).reshape_as(
            residual
        )

    def apply_qkv(self, layer, x, rope, *, norm=None):
        layout = layer.layout
        a_q, a_scales, shape = self._input(x, norm=norm, scale=self._act_scale(layer))
        qkv = self._gemm_rope(
            a_q, a_scales, layer.weight_q, layer.weight_scales, layer.bias,
            rope.packed(), layout.q_dim, layout.k_dim, layout.head_dim,
        )
        q, k, v = qkv.split([layout.q_dim, layout.k_dim, layout.k_dim], dim=-1)
        return (
            q.reshape(*shape, layout.num_heads, layout.head_dim),
            k.reshape(*shape, layout.num_kv_heads, layout.head_dim),
            v.reshape(*shape, layout.num_kv_heads, layout.head_dim),
        )

    def apply_gated(self, layer, x, *, norm=None) -> torch.Tensor:
        a_q, a_scales, shape = self._input(x, norm=norm, scale=self._act_scale(layer))
        y = self._gemm_silu_mul(a_q, a_scales, layer.weight_q, layer.weight_scales, layer.bias)
        return y.reshape(*shape, layer.layout.intermediate)


METHODS["hifloat8"] = HiFloat8
