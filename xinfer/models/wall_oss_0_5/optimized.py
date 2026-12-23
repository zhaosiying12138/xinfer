"""WALL-OSS-0.5 on the CUDA backend's kernels (``numerics="optimized"``, the default), BF16.

Each stage runs the steps of the reference composition (``numerics="reference"``, the Wall-X eager model) on
operators of ``xinfer/ops/reference/`` (each a kernel call where the CUDA backend lists a kernel, else its torch
reference). GEMM weights are ``[N, K]``; the action stage's output and down projections are stored ``[K, N]``,
which selects the small-M kernel. Differences to the reference:

- every residual add and the RMSNorm after it are one call (``add_rms_norm``), the sum rounded to BF16 as before;
  in the ViT the projection before it joins them (``gemm_add_rms_norm``), which on integrated GPUs adds the residual
  to the FP32 product (one rounding);
- the QKV projections add their bias and rotate q and k on the FP32 accumulator (one rounding); in the prefill and
  action stages the same call writes K and V to the head-major cache;
- the gated MLPs apply SiLU-mul to the FP32 accumulator (one rounding); the merger's GELU is the fc1 epilogue;
- the action stage attends to the prompt K/V and its own keys from one head-major cache, with prompt padding and
  the RTC visibility as per-column row ranges, and reads out, blends the uncommanded dimensions and steps the
  actions in one call; one request per dispatch.
"""

from __future__ import annotations

from collections.abc import Mapping
import torch
from torch import nn

from xinfer.models.layers.basic import ParamGroup
from xinfer.models.layers.quantization import QuantConfig, make_method, quant_config
from xinfer.models.layers.quantization.hifloat8 import (
    ALLOWED_HIFLOAT8_OPTIONS,
    act_granularity_str,
    load_quantization_config,
    normalize_act_quant,
    normalize_granularity,
    resolve_prequantized_config,
)
from xinfer.models.layers.rotary import inverse_frequencies, mrope_cos_sin, vision_rotary_angles
from xinfer.loader import Source
from xinfer.ops import active_ops

DTYPE = torch.bfloat16
FLOW_TIME_SCALE = 0.999

QUANT_GROUPS_ALL = (
    "vision", "vision.blocks", "vision.merger", "vision.patch_embed", "prefill", "action", "action_head",
)
PREQUANT_DEFAULT_GROUPS = ("vision.blocks", "vision.merger", "prefill", "action")

QUANT_PRESETS = {
    "bf16": QuantConfig(),
    "mxfp8": QuantConfig(
        groups={
            "vision.blocks": "mxfp8",
            "vision.merger": "mxfp8",
            "prefill": "mxfp8",
        }
    ),
    "hifloat8": QuantConfig(
        groups={
            "vision.blocks": "hifloat8",
            "vision.merger": "hifloat8",
            "prefill": "hifloat8",
            "action": "hifloat8",
        }
    ),
}

OPTIMIZED_STAGE_OPS = {
    "vision": ("gemm_epilogue", "gemm_glu_epilogue", "gemm_add_rms_norm", "qkv_rope_split", "rms_norm",
               "varlen_attention"),
    "prefill": ("gemm_epilogue", "qkv_rope_kvcache", "mlp_add_rms_norm", "rms_norm", "add_rms_norm",
                "causal_attention"),
    "action": ("gemm_epilogue", "gemm_glu_epilogue", "qkv_rope_kvcache", "prefix_kvcache_attention",
               "rms_norm", "add_rms_norm", "flow_velocity_euler", "linear", "silu", "prefetch_weights",
               "join_prefetch"),
}


def resolve_quant_config(quantization, *, device, numerics: str = "optimized",
                         prequant_cfg: Mapping | None = None, path=None) -> QuantConfig:
    """Resolve and validate ``quantization`` for ``WallOSS05``.

    Non-BF16 execution (``mxfp8``, ``hifloat8``, or custom ``QuantConfig``) is strictly
    gated to Ascend NPU (``device_type == "npu"``), except explicit host ``QuantConfig``
    tests (or ``hifloat8`` with ``allow_cpu=True``). ``"cuda"`` and ``"rpu"`` are always
    rejected for non-BF16 quantization so NVIDIA paths stay 100% untouched. MXFP8 stages
    only run the default 1x128 shared-scale recipe; non-default options are rejected.
    """
    if prequant_cfg is not None:
        quant = resolve_prequantized_config(path, prequant_cfg, quantization, QUANT_PRESETS, PREQUANT_DEFAULT_GROUPS)
    else:
        quant = quant_config(quantization, QUANT_PRESETS)

    raw_hf8 = quant.options.get("hifloat8") if quant.options else None
    if prequant_cfg is None and isinstance(raw_hf8, Mapping) and raw_hf8.get("quantization_config") is not None:
        if path is not None:
            loaded_cfg = load_quantization_config(path, raw_hf8["quantization_config"])
            if loaded_cfg is not None:
                quant = resolve_prequantized_config(path, loaded_cfg, quant, QUANT_PRESETS, PREQUANT_DEFAULT_GROUPS)

    methods = {quant.default, *quant.groups.values()}
    uses_hf8 = "hifloat8" in methods
    has_quant = methods != {"bf16"} or bool(quant.options)
    if not has_quant:
        return quant
    if numerics != "optimized":
        raise ValueError("WALL-OSS-0.5 quantization requires numerics='optimized'")
    device_type = str(device).split(":", 1)[0].lower()
    if uses_hf8:
        if (quant.default != "bf16"
                or not set(quant.groups).issubset(QUANT_GROUPS_ALL)
                or not set(quant.groups.values()).issubset({"bf16", "hifloat8"})
                or not set(quant.options).issubset({"hifloat8"})):
            raise ValueError(f"WALL-OSS-0.5 quantization {quantization!r} is not supported")
        raw_opts = quant.options.get("hifloat8", {}) or {}
        if not isinstance(raw_opts, Mapping) or not set(raw_opts).issubset(ALLOWED_HIFLOAT8_OPTIONS):
            raise ValueError(f"unsupported hifloat8 quantization options {raw_opts!r}")
        hf8_opts = dict(raw_opts)
        gran, wsm = normalize_granularity(hf8_opts.get("granularity"), hf8_opts.get("weight_scale_mode"))
        hf8_opts["granularity"] = gran
        hf8_opts["weight_scale_mode"] = wsm
        raw_act_q = hf8_opts.get("act_quant")
        hf8_opts["act_quant"] = normalize_act_quant(raw_act_q)
        ag_opt = hf8_opts.get("act_granularity") or act_granularity_str(raw_act_q)
        if ag_opt is not None:
            hf8_opts["act_granularity"] = ag_opt
        if device_type not in ("npu", "cpu"):
            raise ValueError(
                f"HiFloat8 quantization is Ascend NPU-exclusive and not supported on {device!r}"
            )
        if device_type == "cpu" and not bool(hf8_opts.get("allow_cpu", False)):
            raise ValueError(
                f"HiFloat8 quantization is Ascend NPU-exclusive and requires an 'npu' device, got {device!r}"
            )
        groups = dict(quant.groups)
        action_is_hf8 = quant.method_for("action") == "hifloat8"
        if "action_head" not in groups and hf8_opts.get("quantize_action_head", False) and action_is_hf8:
            groups["action_head"] = "hifloat8"
        qah_eff = action_is_hf8 and groups.get("action_head", "bf16") == "hifloat8"
        hf8_opts["quantize_action_head"] = qah_eff
        quant = QuantConfig(default=quant.default, groups=groups, options={**quant.options, "hifloat8": hf8_opts})
    else:
        mx_opts = quant.options.get("mxfp8", {})
        unsupported_opts = set(quant.options) - {"mxfp8"}
        if not isinstance(mx_opts, Mapping):
            unsupported_opts.add("mxfp8")
        else:
            unsupported_opts.update(f"mxfp8.{key}" for key in mx_opts if key not in ("share_scale_128", "fast_accum"))
            if mx_opts.get("share_scale_128", True) is not True:
                unsupported_opts.add("mxfp8.share_scale_128")
            if mx_opts.get("fast_accum", "auto") != "auto":
                unsupported_opts.add("mxfp8.fast_accum")
        if unsupported_opts:
            raise ValueError(
                f"WALL-OSS-0.5 mxfp8 quantization options {sorted(unsupported_opts)!r} are not supported "
                "(only 1x128 shared scales and default accumulation)"
            )
        if device_type != "npu" and not (device_type == "cpu" and isinstance(quantization, QuantConfig)):
            raise ValueError(
                f"WALL-OSS-0.5 quantization {quantization!r} is only supported on Ascend NPU (got device={device!r})"
            )
    for name in sorted(methods - {"bf16"}):
        try:
            make_method(name, quant)
        except KeyError as error:
            raise ValueError(f"unsupported WALL-OSS-0.5 quantization method {name!r}") from error
    return quant


class _StageQuant:
    """Generic dispatch adapter bridging ``ParamGroup`` stages to ``QuantMethod`` or ``{fmt}_*`` ops."""

    def __init__(self, ops, method):
        self.ops = ops
        self.method = method
        self.fmt = method.name
        self.act_quant = getattr(method, "act_quant", "dynamic")
        self.quantize_attention = bool(getattr(method, "quantize_attention", False))
        self.quantize_action_head = bool(getattr(method, "quantize_action_head", False))
        self.granularity = getattr(method, "granularity", "per_tensor")

    def _act_scale(self, group: ParamGroup | None, scale_attr: str | None, prefix: str | None):
        if self.fmt != "hifloat8" or self.act_quant != "static" or group is None or scale_attr is None:
            return None
        candidates = [f"{scale_attr}_act_scale"]
        if scale_attr.endswith("_weight"):
            candidates.append(f"{scale_attr[:-7]}_act_scale")
        if scale_attr in ("o", "down"):
            candidates.append(f"{scale_attr}_t_act_scale")
        for attr in candidates:
            buf = getattr(group, attr, None)
            if buf is not None:
                return buf
        if prefix and prefix in getattr(self.method, "act_scales", {}):
            return self.method.act_scales[prefix]
        raise ValueError(
            f"hifloat8 act_quant='static' requires calibrated '{scale_attr}_act_scale' buffers"
        )

    def quantize_weight(self, group: ParamGroup, name: str, *, target_name: str | None = None,
                        transpose: bool = False, prefix: str | None = None) -> None:
        out_name = target_name or name
        if getattr(group, name, None) is None and (
            hasattr(group, f"{out_name}_q") or hasattr(group, f"{name}_q")
        ):
            if out_name != name and hasattr(group, f"{name}_q") and not hasattr(group, f"{out_name}_q"):
                for suffix in ("_q", "_scales", "_extra", "_act_scale"):
                    if hasattr(group, f"{name}{suffix}"):
                        buf = getattr(group, f"{name}{suffix}")
                        delattr(group, f"{name}{suffix}")
                        group.register_buffer(f"{out_name}{suffix}", buf, persistent=False)
            return
        weight = getattr(group, name)
        delattr(group, name)
        weight = weight.t().contiguous() if transpose else weight.contiguous()
        if hasattr(self.method, "quantize_weight"):
            packed = self.method.quantize_weight(weight, prefix=prefix)
        else:
            packed = getattr(self.ops, f"{self.fmt}_quantize")(weight)
        if not isinstance(packed, tuple):
            packed = (packed,)
        group.register_buffer(f"{out_name}_q", packed[0], persistent=False)
        if len(packed) > 1:
            group.register_buffer(f"{out_name}_scales", packed[1], persistent=False)
        if len(packed) > 2:
            group.register_buffer(f"{out_name}_extra", packed[2], persistent=False)

    @staticmethod
    def weight(group: ParamGroup, name: str):
        if hasattr(group, f"{name}_q"):
            items = [getattr(group, f"{name}_q")]
            if hasattr(group, f"{name}_scales"):
                items.append(getattr(group, f"{name}_scales"))
            if hasattr(group, f"{name}_extra"):
                items.append(getattr(group, f"{name}_extra"))
            return tuple(items)
        return getattr(group, name)

    def _target_weight(self, group: ParamGroup | None, scale_attr: str | None):
        if group is None or scale_attr is None or self.act_quant == "static" or self.fmt != "hifloat8":
            return None
        if scale_attr != "qkv" and (
            hasattr(group, f"{scale_attr}_bias") or hasattr(group, f"{scale_attr.removesuffix('_weight')}_bias")
        ):
            return None
        return self.weight(group, scale_attr) if hasattr(group, f"{scale_attr}_q") else None

    def quantize(self, x: torch.Tensor, *, prefix: str | None = None,
                 group: ParamGroup | None = None, scale_attr: str | None = None):
        act_s = self._act_scale(group, scale_attr, prefix)
        if self.fmt == "hifloat8" and act_s is None and x.device.type == "npu":
            next_w = self._target_weight(group, scale_attr)
            quant_for_gemm = getattr(self.ops.hifloat8_quantize, "for_gemm", None)
            if next_w is not None and quant_for_gemm is not None:
                return quant_for_gemm(
                    self.ops, x, next_w, per_tensor=self._per_tensor(prefix)
                )
        if hasattr(self.method, "quantize_activation"):
            if act_s is not None:
                return self.method.quantize_activation(x, prefix=prefix, scale=act_s)
            return self.method.quantize_activation(x, prefix=prefix)
        return getattr(self.ops, f"{self.fmt}_quantize")(x)

    def rmsnorm_quantize(self, x: torch.Tensor, weight: torch.Tensor, eps: float, *, prefix: str | None = None,
                         group: ParamGroup | None = None, scale_attr: str | None = None):
        act_s = self._act_scale(group, scale_attr, prefix)
        if self.fmt == "hifloat8" and act_s is None and x.device.type == "npu":
            next_w = self._target_weight(group, scale_attr)
            rms_for_gemm = getattr(self.ops.hifloat8_rms_norm_quantize, "for_gemm", None)
            if next_w is not None and rms_for_gemm is not None:
                return rms_for_gemm(
                    self.ops, x, weight, eps, next_w, per_tensor=self._per_tensor(prefix)
                )
        if hasattr(self.method, "rmsnorm_quantize"):
            if act_s is not None:
                return self.method.rmsnorm_quantize(x, weight, eps, prefix=prefix, scale=act_s)
            return self.method.rmsnorm_quantize(x, weight, eps, prefix=prefix)
        op_name = "hifloat8_rms_norm_quantize" if self.fmt == "hifloat8" else f"{self.fmt}_rmsnorm_quantize"
        return getattr(self.ops, op_name)(x, weight, eps)

    def gemm_epilogue(self, x, weight, bias=None, *, activation=None, residual=None, out_quant: bool = False,
                      prefix: str | None = None, out_group: ParamGroup | None = None,
                      out_scale_attr: str | None = None):
        out_s = self._act_scale(out_group, out_scale_attr, prefix) if out_quant else None
        if hasattr(self.method, "gemm_epilogue"):
            if out_s is not None:
                return self.method.gemm_epilogue(
                    x, weight, bias, activation=activation, residual=residual, out_quant=out_quant,
                    prefix=prefix, out_scale=out_s,
                )
            return self.method.gemm_epilogue(
                x, weight, bias, activation=activation, residual=residual, out_quant=out_quant, prefix=prefix
            )
        return getattr(self.ops, f"{self.fmt}_gemm_epilogue")(
            x, weight, bias, activation=activation, residual=residual, out_quant=out_quant
        )

    def gemm_glu_quantize(self, x, weight, *, prefix: str | None = None,
                          group: ParamGroup | None = None, scale_attr: str | None = None):
        act_s = self._act_scale(group, scale_attr, prefix)
        if self.fmt == "hifloat8" and act_s is None and x[0].device.type == "npu":
            next_w = self._target_weight(group, scale_attr)
            glu_for_gemm = getattr(self.ops.hifloat8_gemm_glu_quantize, "for_gemm", None)
            if next_w is not None and glu_for_gemm is not None:
                return glu_for_gemm(
                    self.ops, x, weight, next_w, per_tensor=self._per_tensor(prefix)
                )
        if hasattr(self.method, "gemm_glu_quantize"):
            if act_s is not None:
                return self.method.gemm_glu_quantize(x, weight, prefix=prefix, scale=act_s)
            return self.method.gemm_glu_quantize(x, weight, prefix=prefix)
        return getattr(self.ops, f"{self.fmt}_gemm_glu_quantize")(x, weight)

    def qkv_rope_epilogue(self, x, weight, bias, cos, sin, num_heads: int, head_dim: int,
                          *, prefix: str | None = None):
        if hasattr(self.method, "qkv_rope_epilogue"):
            return self.method.qkv_rope_epilogue(x, weight, bias, cos, sin, num_heads, head_dim, prefix=prefix)
        return getattr(self.ops, f"{self.fmt}_qkv_rope_epilogue")(x, weight, bias, cos, sin, num_heads, head_dim)

    def _per_tensor(self, prefix: str | None) -> bool:
        return (
            self.method._per_tensor_act(prefix)
            if hasattr(self.method, "_per_tensor_act")
            else (self.granularity == "per_tensor")
        )

    def add_rms_norm_quantize(self, x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float,
                              *, prefix: str | None = None, group: ParamGroup | None = None,
                              scale_attr: str | None = None):
        if self.fmt == "mxfp8":
            add_quant = getattr(self.ops.mxfp8_rmsnorm_quantize, "add_quant", None)
            if add_quant is not None:
                return add_quant(x, residual, weight, eps)
        if self.fmt == "hifloat8":
            act_s = self._act_scale(group, scale_attr, prefix)
            if act_s is None and x.device.type == "npu":
                next_w = self._target_weight(group, scale_attr)
                add_rms_for_gemm = getattr(self.ops.hifloat8_add_rms_norm_quantize, "for_gemm", None)
                if next_w is not None and add_rms_for_gemm is not None:
                    return add_rms_for_gemm(
                        self.ops, x, residual, weight, eps, next_w, per_tensor=self._per_tensor(prefix)
                    )
            return self.ops.hifloat8_add_rms_norm_quantize(
                x, residual, weight, eps, scale=act_s, per_tensor=self._per_tensor(prefix)
            )
        x_sum, normed = self.ops.add_rms_norm(x, residual, weight, eps)
        return x_sum, self.quantize(
            normed.reshape(-1, normed.shape[-1]), prefix=prefix, group=group, scale_attr=scale_attr
        )

    def silu_mul_quantize(self, gu: torch.Tensor, *, prefix: str | None = None,
                          group: ParamGroup | None = None, scale_attr: str | None = None):
        if self.fmt == "hifloat8":
            act_s = self._act_scale(group, scale_attr, prefix)
            return self.ops.hifloat8_silu_mul_quantize(gu, scale=act_s, per_tensor=self._per_tensor(prefix))
        if self.fmt == "mxfp8":
            return self.ops.mxfp8_silu_mul_quantize(gu)
        half_gu = gu.shape[-1] // 2
        hidden = self.ops.silu_and_mul(gu[:, :half_gu], gu[:, half_gu:])
        return self.quantize(hidden, prefix=prefix, group=group, scale_attr=scale_attr)


def _stage_quant(ops, config: QuantConfig | None, group: str, in_features: int | None = None,
                 out_features: int | None = None) -> _StageQuant | None:
    if config is None:
        return None
    name = config.method_for(group)
    if name == "bf16":
        return None
    method = make_method(name, config)
    if in_features is not None and out_features is not None and not method.supports(in_features, out_features):
        return None
    return _StageQuant(ops, method)


def pad_vit_gate_up(tensors: list[torch.Tensor], target_width: int) -> torch.Tensor:
    """Zero-pad both halves of ``mlp.gate_up_proj`` from ``stored`` to ``target_width`` when needed."""
    w = tensors[0]
    stored = w.shape[0] // 2
    if stored == target_width:
        return w
    if stored > target_width:
        raise ValueError(f"ViT gate_up_proj half width {stored} exceeds aligned target {target_width}")
    out = w.new_zeros((2 * target_width, *w.shape[1:]))
    out[:stored] = w[:stored]
    out[target_width:target_width + stored] = w[stored:]
    return out


def pad_vit_down(tensors: list[torch.Tensor], target_width: int) -> torch.Tensor:
    """Zero-pad ``mlp.down_proj`` input columns from ``stored`` to ``target_width`` when needed."""
    w = tensors[0]
    stored = w.shape[1]
    if stored == target_width:
        return w
    if stored > target_width:
        raise ValueError(f"ViT down_proj input width {stored} exceeds aligned target {target_width}")
    out = w.new_zeros((w.shape[0], target_width))
    out[:, :stored] = w
    return out


def compact_rope(inv_freq: torch.Tensor, positions: torch.Tensor, section) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 ``(cos, sin)`` ``[L, D/2]`` of M-RoPE positions ``[3, 1, L]``, rounded through BF16 and band-selected as
    the reference's ``RopeTables.rotate`` uses them."""
    cos, sin = mrope_cos_sin(inv_freq, positions, torch.float32)
    tables = []
    for table in (cos, sin):
        half = table.to(DTYPE).float()[:, 0, :, :table.shape[-1] // 2]  # [3, L, D/2]
        parts = half.split(list(section), dim=-1)
        tables.append(torch.cat([part[i % 3] for i, part in enumerate(parts)], dim=-1).contiguous())
    return tables[0], tables[1]


class OptimizedVision(nn.Module):
    """The Qwen2.5-VL ViT and patch merger (BF16 or quantized via ``QuantConfig``, ``[out, in]``).

    Args:
        config: ``VisionTowerConfig`` of the checkpoint.
        quant: Optional ``QuantConfig`` selecting per-group quantization methods.
    """

    def __init__(self, config, quant: QuantConfig | None = None):
        super().__init__()
        self.config = c = config
        h, i = c.hidden_size, c.mlp_size
        self.patch = ParamGroup(weight=(h, c.in_features))
        self.blocks = nn.ModuleList(ParamGroup(norm1=(h,), qkv_weight=(3 * h, h), qkv_bias=(3 * h,),
                                               proj_weight=(h, h), proj_bias=(h,), norm2=(h,),
                                               gate_up_weight=(2 * i, h), gate_up_bias=(2 * i,),
                                               down_weight=(h, i), down_bias=(h,))
                                    for _ in range(c.depth))
        width = h * c.spatial_merge_size ** 2
        self.merge_width = width
        self.merger = ParamGroup(norm=(h,), fc1_weight=(width, width), fc1_bias=(width,),
                                 fc2_weight=(c.out_hidden_size, width), fc2_bias=(c.out_hidden_size,))
        half = c.head_dim // 2
        self.register_buffer("inv_freq", 1.0 / (c.rope_theta ** (torch.arange(0, half, 2, dtype=torch.float) / half)),
                             persistent=False)
        self.ops = active_ops()
        self._patch_quant = (
            _stage_quant(self.ops, quant, "vision.patch_embed", c.in_features, h)
            if quant is not None and (
                "vision.patch_embed" in quant.groups or quant.method_for("vision.patch_embed") != "hifloat8"
            )
            else None
        )
        self._blocks_quant = _stage_quant(self.ops, quant, "vision.blocks", h, i)
        self._merger_quant = _stage_quant(self.ops, quant, "vision.merger", width, c.out_hidden_size)
        if self._patch_quant is None and self._blocks_quant is None and self._merger_quant is None:
            self.stage_ops = OPTIMIZED_STAGE_OPS["vision"]
        else:
            use_hf8_attn = (
                self._blocks_quant is not None
                and self._blocks_quant.fmt == "hifloat8"
                and self._blocks_quant.quantize_attention
            )
            stage = ["hifloat8_varlen_attention" if use_hf8_attn else "varlen_attention", "rms_norm"]
            if self._patch_quant is None or self._merger_quant is None:
                stage.append("gemm_epilogue")
            if self._blocks_quant is None:
                stage.extend(("gemm_glu_epilogue", "gemm_add_rms_norm", "qkv_rope_split"))
            else:
                fmt = self._blocks_quant.fmt
                if fmt == "hifloat8":
                    stage.extend((
                        "add_rms_norm", f"{fmt}_quantize", "hifloat8_rms_norm_quantize",
                        "hifloat8_add_rms_norm_quantize", "hifloat8_silu_mul_quantize",
                        f"{fmt}_gemm_epilogue", f"{fmt}_qkv_rope_epilogue",
                    ))
                else:
                    stage.extend((f"{fmt}_silu_mul_quantize", f"{fmt}_quantize", f"{fmt}_rmsnorm_quantize",
                                  f"{fmt}_gemm_epilogue", f"{fmt}_qkv_rope_epilogue"))
            for qm in (self._patch_quant, self._merger_quant):
                if qm is not None:
                    stage.extend((f"{qm.fmt}_quantize", f"{qm.fmt}_gemm_epilogue"))
            self.stage_ops = tuple(dict.fromkeys(stage))

    def quantize_weights(self, mode: str | None = None) -> None:
        for qm in (self._patch_quant, self._blocks_quant, self._merger_quant):
            if qm is not None and mode is not None and hasattr(qm.method, "weight_scale_mode"):
                qm.method.weight_scale_mode = mode
        if self._patch_quant is not None:
            self._patch_quant.quantize_weight(self.patch, "weight", prefix="vision.patch_embed")
        if self._blocks_quant is not None:
            target_w = self.config.mlp_size
            for i, block in enumerate(self.blocks):
                prefix = f"vision.blocks.{i}"
                if hasattr(block, "gate_up_weight_q") and block.gate_up_weight_q.shape[0] < 2 * target_w:
                    block.register_buffer(
                        "gate_up_weight_q",
                        pad_vit_gate_up([block.gate_up_weight_q], target_w),
                        persistent=False,
                    )
                    if hasattr(block, "gate_up_weight_scales") and block.gate_up_weight_scales.shape[0] > 1:
                        block.register_buffer(
                            "gate_up_weight_scales",
                            pad_vit_gate_up([block.gate_up_weight_scales], target_w),
                            persistent=False,
                        )
                if hasattr(block, "down_weight_q") and block.down_weight_q.shape[1] < target_w:
                    block.register_buffer(
                        "down_weight_q",
                        pad_vit_down([block.down_weight_q], target_w),
                        persistent=False,
                    )
                self._blocks_quant.quantize_weight(block, "qkv_weight", prefix=f"{prefix}.attn.qkv")
                self._blocks_quant.quantize_weight(block, "proj_weight", prefix=f"{prefix}.attn.proj")
                self._blocks_quant.quantize_weight(block, "gate_up_weight", prefix=f"{prefix}.mlp.gate_up")
                self._blocks_quant.quantize_weight(block, "down_weight", prefix=f"{prefix}.mlp.down")
        if self._merger_quant is not None:
            self._merger_quant.quantize_weight(self.merger, "fc1_weight", prefix="vision.merger.fc1")
            self._merger_quant.quantize_weight(self.merger, "fc2_weight", prefix="vision.merger.fc2")

    def forward(self, pixel_values, layout):
        """Image token embeddings (see ``VisionTower.forward``; the same layout and output order).

        Args:
            pixel_values: ``[N, in_features]`` FP32 patch rows.
            layout: ``vision_layout`` of the images.

        Returns:
            ``[N / merge², out_hidden_size]`` BF16.
        """
        c, ops = self.config, self.ops
        unit, eps, heads, d = c.spatial_merge_size ** 2, c.eps, c.num_heads, c.head_dim
        if self._patch_quant is not None:
            pq = self._patch_quant
            x = pq.gemm_epilogue(
                pq.quantize(pixel_values.to(DTYPE), prefix="vision.patch_embed", group=self.patch, scale_attr="weight"),
                pq.weight(self.patch, "weight"),
                prefix="vision.patch_embed",
            )
        else:
            x = ops.gemm_epilogue(pixel_values.to(DTYPE), self.patch.weight)
        n = x.shape[0]
        window_index = layout["window_index"]
        angles = vision_rotary_angles(self.inv_freq, layout["positions"])
        x = x.reshape(n // unit, unit, -1)[window_index].reshape(n, -1)
        angles = angles.reshape(n // unit, unit, -1)[window_index].reshape(n, -1)
        cos, sin = angles.cos(), angles.sin()
        bq = self._blocks_quant
        if bq is not None:
            attn_op = (
                ops.hifloat8_varlen_attention
                if (bq.fmt == "hifloat8" and bq.quantize_attention)
                else ops.varlen_attention
            )
            normed = bq.rmsnorm_quantize(
                x, self.blocks[0].norm1, eps, prefix="vision.blocks.0.attn.qkv",
                group=self.blocks[0], scale_attr="qkv_weight",
            )
            for i, block in enumerate(self.blocks):
                cu_seqlens = layout["cu_full"] if i in c.fullatt_block_indexes else layout["cu_window"]
                prefix = f"vision.blocks.{i}"
                if bq.fmt == "mxfp8" and hasattr(ops.mxfp8_qkv_rope_epilogue, "split"):
                    q, k, v = ops.mxfp8_qkv_rope_epilogue.split(
                        normed, bq.weight(block, "qkv_weight"), block.qkv_bias, cos, sin, heads, d
                    )
                elif bq.fmt == "hifloat8" and hasattr(ops.hifloat8_qkv_rope_epilogue, "split"):
                    q, k, v = ops.hifloat8_qkv_rope_epilogue.split(
                        normed, bq.weight(block, "qkv_weight"), block.qkv_bias, cos, sin, heads, d
                    )
                else:
                    qkv = bq.qkv_rope_epilogue(normed, bq.weight(block, "qkv_weight"), block.qkv_bias, cos, sin,
                                               heads, d, prefix=f"{prefix}.attn.qkv")
                    q, k, v = qkv.view(n, 3, heads, d).unbind(1)
                o = attn_op(q, k, v, cu_seqlens).reshape(n, -1)
                o_q = bq.quantize(o, prefix=f"{prefix}.attn.proj", group=block, scale_attr="proj_weight")
                if bq.fmt in ("hifloat8", "mxfp8"):
                    o_out = bq.gemm_epilogue(o_q, bq.weight(block, "proj_weight"), bias=block.proj_bias,
                                             prefix=f"{prefix}.attn.proj")
                    x, normed = bq.add_rms_norm_quantize(
                        o_out, x, block.norm2, eps, prefix=f"{prefix}.mlp.gate_up",
                        group=block, scale_attr="gate_up_weight",
                    )
                    gu = bq.gemm_epilogue(normed, bq.weight(block, "gate_up_weight"), bias=block.gate_up_bias,
                                          prefix=f"{prefix}.mlp.gate_up")
                    hidden_q = bq.silu_mul_quantize(
                        gu, prefix=f"{prefix}.mlp.down", group=block, scale_attr="down_weight"
                    )
                    down_out = bq.gemm_epilogue(hidden_q, bq.weight(block, "down_weight"), bias=block.down_bias,
                                                prefix=f"{prefix}.mlp.down")
                    if i + 1 < len(self.blocks):
                        x, normed = bq.add_rms_norm_quantize(
                            down_out, x, self.blocks[i + 1].norm1, eps, prefix=f"vision.blocks.{i + 1}.attn.qkv",
                            group=self.blocks[i + 1], scale_attr="qkv_weight",
                        )
                    else:
                        x, normed = ops.add_rms_norm(down_out, x, self.merger.norm, eps)
                else:
                    x = bq.gemm_epilogue(o_q, bq.weight(block, "proj_weight"), bias=block.proj_bias, residual=x,
                                         prefix=f"{prefix}.attn.proj")
                    normed = bq.rmsnorm_quantize(
                        x, block.norm2, eps, prefix=f"{prefix}.mlp.gate_up",
                        group=block, scale_attr="gate_up_weight",
                    )
                    gu = bq.gemm_epilogue(normed, bq.weight(block, "gate_up_weight"), bias=block.gate_up_bias,
                                          prefix=f"{prefix}.mlp.gate_up")
                    hidden_q = bq.silu_mul_quantize(gu, prefix=f"{prefix}.mlp.down", group=block,
                                                    scale_attr="down_weight")
                    x = bq.gemm_epilogue(hidden_q, bq.weight(block, "down_weight"), bias=block.down_bias, residual=x,
                                         prefix=f"{prefix}.mlp.down")
                    if i + 1 < len(self.blocks):
                        normed = bq.rmsnorm_quantize(
                            x, self.blocks[i + 1].norm1, eps, prefix=f"vision.blocks.{i + 1}.attn.qkv",
                            group=self.blocks[i + 1], scale_attr="qkv_weight",
                        )
                    else:
                        normed = ops.rms_norm(x, self.merger.norm, eps)
        else:
            normed = ops.rms_norm(x, self.blocks[0].norm1, eps)
            for i, block in enumerate(self.blocks):
                cu_seqlens = layout["cu_full"] if i in c.fullatt_block_indexes else layout["cu_window"]
                q, k, v = ops.qkv_rope_split(normed, block.qkv_weight, block.qkv_bias, cos, sin, heads, d,
                                             qk_order="any")
                o = ops.varlen_attention(q, k, v, cu_seqlens).reshape(n, -1)
                x, normed = ops.gemm_add_rms_norm(o, block.proj_weight, x, block.norm2, eps, bias=block.proj_bias)
                hidden = ops.gemm_glu_epilogue(normed, block.gate_up_weight, bias=block.gate_up_bias)
                following = self.blocks[i + 1].norm1 if i + 1 < len(self.blocks) else self.merger.norm
                x, normed = ops.gemm_add_rms_norm(hidden, block.down_weight, x, following, eps, bias=block.down_bias)
        merged_in = normed.reshape(-1, self.merge_width)
        if self._merger_quant is not None:
            mq = self._merger_quant
            merged = mq.gemm_epilogue(
                mq.quantize(merged_in, prefix="vision.merger.fc1", group=self.merger, scale_attr="fc1_weight"),
                mq.weight(self.merger, "fc1_weight"), self.merger.fc1_bias,
                activation="gelu", out_quant=True, prefix="vision.merger.fc2",
                out_group=self.merger, out_scale_attr="fc2_weight",
            )
            return mq.gemm_epilogue(merged, mq.weight(self.merger, "fc2_weight"), self.merger.fc2_bias,
                                    prefix="vision.merger.fc2")[layout["reverse_index"]]
        merged = ops.gemm_epilogue(merged_in, self.merger.fc1_weight, self.merger.fc1_bias, activation="gelu")
        return ops.gemm_epilogue(merged, self.merger.fc2_weight, self.merger.fc2_bias)[layout["reverse_index"]]


def _layer_params(hidden, intermediate, qkv_rows, q_width, down_t=False):
    """Parameters of one decoder layer; action output/down weights are physically ``[K, N]``."""
    shapes = dict(input_norm=(hidden,), qkv=(qkv_rows, hidden), qkv_bias=(qkv_rows,), post_norm=(hidden,),
                  gate_up=(2 * intermediate, hidden))
    if down_t:
        shapes.update(o_t=(q_width, hidden), down_t=(intermediate, hidden))
    else:
        shapes.update(o=(hidden, q_width), down=(hidden, intermediate))
    return ParamGroup(**shapes)


class OptimizedPrefill(nn.Module):
    """Expert 0 over the prompt: every layer's post-RoPE K and V.

    Args:
        config: ``WallOSS05Config`` of the checkpoint.
        quant: Optional ``QuantConfig`` selecting quantization for ``"prefill"``.
    """

    def __init__(self, config, quant: QuantConfig | None = None):
        super().__init__()
        self.config = c = config
        expert = c.experts[0]
        q_width = c.num_attention_heads * c.head_dim
        rows = q_width + 2 * c.num_key_value_heads * c.head_dim
        self.layers = nn.ModuleList(_layer_params(expert.hidden_size, expert.intermediate_size, rows, q_width)
                                    for _ in range(c.num_hidden_layers))
        self.ops = active_ops()
        self._quant = _stage_quant(self.ops, quant, "prefill", expert.hidden_size, expert.intermediate_size)
        if self._quant is None:
            self.stage_ops = OPTIMIZED_STAGE_OPS["prefill"]
        else:
            fmt = self._quant.fmt
            attn_op_name = (
                "hifloat8_causal_attention"
                if (fmt == "hifloat8" and self._quant.quantize_attention)
                else "causal_attention"
            )
            if fmt == "hifloat8":
                self.stage_ops = (
                    "rope_full", attn_op_name, "hifloat8_add_rms_norm_quantize", f"{fmt}_quantize",
                    "hifloat8_rms_norm_quantize", f"{fmt}_gemm_epilogue", f"{fmt}_gemm_glu_quantize",
                    f"{fmt}_qkv_rope_epilogue",
                )
            else:
                self.stage_ops = (
                    "rope_full", attn_op_name, "add_rms_norm", f"{fmt}_quantize",
                    f"{fmt}_rmsnorm_quantize", f"{fmt}_gemm_epilogue", f"{fmt}_gemm_glu_quantize",
                )

    def quantize_weights(self, mode: str | None = None) -> None:
        if self._quant is None:
            return
        if mode is not None and hasattr(self._quant.method, "weight_scale_mode"):
            self._quant.method.weight_scale_mode = mode
        for i, layer in enumerate(self.layers):
            prefix = f"prefill.layers.{i}"
            self._quant.quantize_weight(layer, "qkv", prefix=f"{prefix}.qkv")
            self._quant.quantize_weight(layer, "o", prefix=f"{prefix}.o")
            self._quant.quantize_weight(layer, "gate_up", prefix=f"{prefix}.mlp.gate_up")
            self._quant.quantize_weight(layer, "down", prefix=f"{prefix}.mlp.down")

    def forward(self, h, cos, sin, prompt_kv):
        """Run expert 0 and write ``prompt_kv`` ``[layers, 2, 1, kv_heads, P, head_dim]``.

        Args:
            h: ``[1, P, hidden]`` BF16 prompt embeddings.
            cos: FP32 ``[P, head_dim / 2]`` compact cosines (``compact_rope``).
            sin: FP32 ``[P, head_dim / 2]``.
            prompt_kv: The output.
        """
        c, ops = self.config, self.ops
        heads, kv_heads, d, eps = c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rms_norm_eps
        p = h.shape[1]
        last = len(self.layers) - 1
        pq = self._quant
        if pq is not None:
            attn_op = (
                ops.hifloat8_causal_attention
                if (pq.fmt == "hifloat8" and pq.quantize_attention)
                else ops.causal_attention
            )
            q_dim, kv_dim = heads * d, kv_heads * d
            cos_4d, sin_4d = cos[None], sin[None]
            normed = pq.rmsnorm_quantize(
                h.view(p, -1), self.layers[0].input_norm, eps,
                prefix="prefill.layers.0.qkv", group=self.layers[0], scale_attr="qkv",
            )
            for i, layer in enumerate(self.layers):
                prefix = f"prefill.layers.{i}"
                keys, values = prompt_kv[i, 0, 0], prompt_kv[i, 1, 0]  # [KV, P, D]
                if pq.fmt == "hifloat8" and hasattr(ops.hifloat8_qkv_rope_epilogue, "kvcache_bias_rope"):
                    q_rot, k_arg, v_arg = ops.hifloat8_qkv_rope_epilogue.kvcache_bias_rope(
                        normed, pq.weight(layer, "qkv"), layer.qkv_bias, cos, sin, keys, values,
                        heads, kv_heads, d, start=0, q_bnsd=True,
                    )
                    if i == last:
                        return
                    o = attn_op(q_rot, k_arg, v_arg)
                else:
                    qkv = pq.gemm_epilogue(normed, pq.weight(layer, "qkv"), bias=layer.qkv_bias,
                                           prefix=f"{prefix}.qkv")
                    q_raw, k_raw, v_raw = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
                    q_rot, k_rot = ops.rope_full(q_raw.view(1, p, heads, d), k_raw.view(1, p, kv_heads, d),
                                                 cos_4d, sin_4d, d)
                    keys.copy_(k_rot[0].transpose(0, 1))
                    values.copy_(v_raw.view(1, p, kv_heads, d)[0].transpose(0, 1))
                    if i == last:
                        return
                    o = attn_op(q_rot, keys.transpose(0, 1)[None], values.transpose(0, 1)[None])
                o_q = pq.quantize(o.reshape(p, -1), prefix=f"{prefix}.o", group=layer, scale_attr="o")
                o_out = pq.gemm_epilogue(o_q, pq.weight(layer, "o"), prefix=f"{prefix}.o").view(1, p, -1)
                h, normed = pq.add_rms_norm_quantize(
                    o_out, h, layer.post_norm, eps,
                    prefix=f"{prefix}.mlp.gate_up", group=layer, scale_attr="gate_up",
                )
                hidden_q = pq.gemm_glu_quantize(normed, pq.weight(layer, "gate_up"),
                                                prefix=f"{prefix}.mlp.down", group=layer, scale_attr="down")
                down_out = pq.gemm_epilogue(hidden_q, pq.weight(layer, "down"),
                                            prefix=f"{prefix}.mlp.down").view(1, p, -1)
                h, normed = pq.add_rms_norm_quantize(
                    down_out, h, self.layers[i + 1].input_norm, eps,
                    prefix=f"prefill.layers.{i + 1}.qkv", group=self.layers[i + 1], scale_attr="qkv",
                )
            return
        normed = ops.rms_norm(h, self.layers[0].input_norm, eps)
        for i, layer in enumerate(self.layers):
            keys, values = prompt_kv[i, 0, 0], prompt_kv[i, 1, 0]  # [KV, P, D]
            q = ops.qkv_rope_kvcache(normed.view(p, -1), layer.qkv, layer.qkv_bias, cos, sin, keys, values, 0, heads,
                                     kv_heads, d)
            if i == last:
                return
            o = ops.causal_attention(q.view(1, p, heads, d), keys.transpose(0, 1)[None], values.transpose(0, 1)[None])
            h, normed = ops.add_rms_norm(ops.gemm_epilogue(o.reshape(p, -1), layer.o).view(1, p, -1), h,
                                         layer.post_norm, eps)
            h, normed = ops.mlp_add_rms_norm(normed.view(p, -1), layer.gate_up, layer.down, h,
                                             self.layers[i + 1].input_norm, eps)


class OptimizedAction(nn.Module):
    """Expert 1 over the ``H`` action tokens and the model's FP32 ``ActionHead``; one request per dispatch.

    Args:
        config: ``WallOSS05Config`` of the checkpoint.
        action_head: The model's ``ActionHead``.
        quant: Optional ``QuantConfig`` selecting quantization for ``"action"``.
    """

    def __init__(self, config, action_head, quant: QuantConfig | None = None):
        super().__init__()
        self.config = c = config
        expert = c.experts[1]
        q_width = c.num_attention_heads * c.head_dim
        rows = q_width + 2 * c.num_key_value_heads * c.head_dim
        self.layers = nn.ModuleList(_layer_params(expert.hidden_size, expert.intermediate_size, rows, q_width, True)
                                    for _ in range(c.num_hidden_layers))
        self.final_norm = nn.Parameter(torch.empty(expert.hidden_size, device="meta"), requires_grad=False)
        self.action_head = action_head
        self.register_buffer("inv_freq", inverse_frequencies(c.head_dim, c.rope_theta), persistent=False)
        self.ops = active_ops()
        self._steps: dict[int, list[float]] = {}
        self._quant = _stage_quant(self.ops, quant, "action", expert.hidden_size, expert.intermediate_size)
        self._head_quant = (
            _stage_quant(self.ops, quant, "action_head")
            if (self._quant is not None and self._quant.fmt == "hifloat8" and self._quant.quantize_action_head)
            else None
        )
        if self._quant is None:
            self.stage_ops = OPTIMIZED_STAGE_OPS["action"]
        else:
            fmt = self._quant.fmt
            attn_op_name = (
                "hifloat8_prefix_kvcache_attention"
                if (fmt == "hifloat8" and self._quant.quantize_attention)
                else "prefix_kvcache_attention"
            )
            if fmt == "hifloat8":
                head_ops = ("silu", f"{fmt}_quantize", "hifloat8_rms_norm_quantize",
                            "hifloat8_add_rms_norm_quantize", f"{fmt}_gemm_epilogue", f"{fmt}_gemm_glu_quantize",
                            f"{fmt}_qkv_rope_epilogue")
            else:
                head_ops = ("silu", f"{fmt}_quantize", f"{fmt}_rmsnorm_quantize", f"{fmt}_gemm_epilogue",
                            f"{fmt}_gemm_glu_quantize")
            if self._head_quant is None:
                head_ops = ("flow_velocity_euler", "linear", *head_ops)
            self.stage_ops = ("rope_full", attn_op_name, "add_rms_norm", *head_ops)

    def quantize_weights(self, mode: str | None = None) -> None:
        if self._quant is None:
            return
        if mode is not None and hasattr(self._quant.method, "weight_scale_mode"):
            self._quant.method.weight_scale_mode = mode
        for i, layer in enumerate(self.layers):
            prefix = f"action.layers.{i}"
            self._quant.quantize_weight(layer, "qkv", prefix=f"{prefix}.qkv")
            self._quant.quantize_weight(layer, "o_t", target_name="o", transpose=True, prefix=f"{prefix}.o")
            self._quant.quantize_weight(layer, "gate_up", prefix=f"{prefix}.mlp.gate_up")
            self._quant.quantize_weight(layer, "down_t", target_name="down", transpose=True,
                                        prefix=f"{prefix}.mlp.down")
        if self._head_quant is not None:
            if mode is not None and hasattr(self._head_quant.method, "weight_scale_mode"):
                self._head_quant.method.weight_scale_mode = mode
            for attr, mod in (
                ("w1", self.action_head.w1),
                ("w2", self.action_head.w2),
                ("w3", self.action_head.w3),
                ("proj_back", self.action_head.proj_back),
            ):
                if hasattr(mod, "weight_q"):
                    self.register_buffer(f"{attr}_q", mod.weight_q, persistent=False)
                    self.register_buffer(f"{attr}_scales", mod.weight_scales, persistent=False)
                    if hasattr(mod, "act_scale"):
                        self.register_buffer(f"{attr}_act_scale", mod.act_scale, persistent=False)
                else:
                    packed = self._head_quant.method.quantize_weight(
                        mod.weight.to(DTYPE).contiguous(), prefix=f"action_head.{attr}"
                    )
                    self.register_buffer(f"{attr}_q", packed[0], persistent=False)
                    self.register_buffer(f"{attr}_scales", packed[1], persistent=False)

    def step_sizes(self, steps: int, device) -> list[float]:
        """``t[k + 1] − t[k]`` of the FP32 flow times ``linspace(0, 1, steps + 1) · 0.999`` on ``device``."""
        if steps not in self._steps:
            times = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=torch.float32) * FLOW_TIME_SCALE
            self._steps[steps] = (times[1:] - times[:-1]).tolist()
        return self._steps[steps]

    def forward(self, x_in, prompt_kv, out):
        """Euler flow over the action tokens (inputs and semantics as ``WallOSS05.denoise``, one request).

        Args:
            x_in: The stage inputs.
            prompt_kv: ``[layers, 2, 1, kv_heads, P, head_dim]`` BF16.
            out: ``[1, H, D]`` FP32 normalized actions.
        """
        c, ops = self.config, self.ops
        heads, kv_heads, d, eps = c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rms_norm_eps
        horizon, device = c.action_horizon, prompt_kv.device
        p = prompt_kv.shape[-2]
        steps = int(x_in["num_steps"])
        dts = self.step_sizes(steps, device)
        times = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=torch.float32) * FLOW_TIME_SCALE
        rows = torch.arange(horizon, device=device)
        rtc = "rtc_actions" in x_in
        delay = x_in["inference_delay"].reshape(1) if rtc else torch.zeros(1, dtype=torch.int64, device=device)
        pinned = (rows < delay)[None]  # [1, H]
        positions = x_in["action_position_base"].reshape(1, 1) + rows[None]
        if rtc:
            shifted = (rows >= delay) & (delay > 0) & (delay < horizon)
            positions = positions + shifted.to(positions.dtype)[None] * c.rtc_rope_gap
        cos, sin = compact_rope(self.inv_freq, positions[None].expand(3, 1, horizon), c.mrope_section)
        valid = x_in["prompt_valid"].reshape(1) if "prompt_valid" in x_in else torch.full((1,), p, device=device)
        columns = torch.arange(p + horizon, device=device)
        lts = torch.where((columns < valid) | (columns >= p), horizon, 0)
        ute = torch.where(columns >= p + delay, delay, 0)
        flash_mask = torch.stack((lts, ute), dim=-1).to(torch.int32)[None, None].contiguous()
        cache = torch.empty((*prompt_kv.shape[:-2], p + horizon, d), dtype=prompt_kv.dtype, device=device)
        cache[..., :p, :].copy_(prompt_kv)
        # Writes and attention reads share the same per-layer cache across all Euler steps.
        cache_views = []
        for i in range(len(self.layers)):
            keys, values = cache[i, 0], cache[i, 1]
            cache_views.append((keys[0], values[0], keys.transpose(1, 2), values.transpose(1, 2)))
        start = torch.full((1,), p, dtype=torch.int32, device=device)
        dof = x_in["dof_mask"].to(torch.float32)
        x = x_in["noise"].to(torch.float32)
        prefix = None
        if rtc:
            prefix = x_in["rtc_actions"].to(torch.float32)[:, :horizon]
            if prefix.shape[1] < horizon:  # repeat the last pinned row
                prefix = torch.cat([prefix, prefix[:, -1:].expand(-1, horizon - prefix.shape[1], -1)], dim=1)
            x = torch.where(pinned[..., None], prefix, x)
        dof_mask = padding = None
        if not x_in["dof_mask_all"]:
            dof_mask, padding = dof, x_in["padding_action"].to(torch.float32) - x
        pinned_rows = delay.to(torch.int32) if rtc else None
        last = len(self.layers) - 1
        aq = self._quant
        if aq is not None:
            attn_op = (
                ops.hifloat8_prefix_kvcache_attention
                if (aq.fmt == "hifloat8" and aq.quantize_attention)
                else ops.prefix_kvcache_attention
            )
            hq = self._head_quant
            q_dim, kv_dim = heads * d, kv_heads * d
            cos_4d, sin_4d = cos[None], sin[None]
            for step in range(steps):
                tau = torch.where(pinned, torch.ones_like(times[step]), times[step])
                if hq is not None:
                    x_cat = torch.cat([x, dof], dim=-1).to(DTYPE)
                    h1 = hq.gemm_epilogue(
                        hq.quantize(x_cat[0], prefix="action_head.w1", group=self, scale_attr="w1"),
                        (self.w1_q, self.w1_scales),
                        prefix="action_head.w1",
                    )
                    joint = torch.cat([h1.float(), self.action_head.time_embedding(tau)[0]], dim=-1).to(DTYPE)
                    h2 = hq.gemm_epilogue(
                        hq.quantize(joint, prefix="action_head.w2", group=self, scale_attr="w2"),
                        (self.w2_q, self.w2_scales),
                        prefix="action_head.w2",
                    )
                    h3 = hq.gemm_epilogue(
                        hq.quantize(
                            ops.silu(h2.float()).to(DTYPE),
                            prefix="action_head.w3", group=self, scale_attr="w3",
                        ),
                        (self.w3_q, self.w3_scales),
                        prefix="action_head.w3",
                    )
                    h = h3.view(1, horizon, -1)
                else:
                    h = self.action_head.embed(x, tau, dof).to(DTYPE)
                normed = aq.rmsnorm_quantize(
                    h[0], self.layers[0].input_norm, eps,
                    prefix="action.layers.0.qkv", group=self.layers[0], scale_attr="qkv",
                )
                for i, layer in enumerate(self.layers):
                    layer_prefix = f"action.layers.{i}"
                    keys, values, k_arg, v_arg = cache_views[i]
                    if aq.fmt == "hifloat8" and hasattr(ops.hifloat8_qkv_rope_epilogue, "kvcache_bias_rope"):
                        q_rot = ops.hifloat8_qkv_rope_epilogue.kvcache_bias_rope(
                            normed, aq.weight(layer, "qkv"), layer.qkv_bias, cos, sin, keys, values,
                            heads, kv_heads, d, start=p, q_bnsd=False,
                        )
                    else:
                        qkv = aq.gemm_epilogue(normed, aq.weight(layer, "qkv"), bias=layer.qkv_bias,
                                               prefix=f"{layer_prefix}.qkv")
                        q_raw, k_raw, v_raw = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
                        q_rot, k_rot = ops.rope_full(q_raw.view(1, horizon, heads, d),
                                                     k_raw.view(1, horizon, kv_heads, d), cos_4d, sin_4d, d)
                        keys[:, p:p + horizon].copy_(k_rot[0].transpose(0, 1))
                        values[:, p:p + horizon].copy_(v_raw.view(1, horizon, kv_heads, d)[0].transpose(0, 1))
                    o = attn_op(q_rot, k_arg, v_arg, start, p, flash_mask=flash_mask)
                    o_q = aq.quantize(o[0], prefix=f"{layer_prefix}.o", group=layer, scale_attr="o")
                    o_out = aq.gemm_epilogue(o_q, aq.weight(layer, "o"), prefix=f"{layer_prefix}.o")[None]
                    h, normed = aq.add_rms_norm_quantize(
                        o_out, h, layer.post_norm, eps,
                        prefix=f"{layer_prefix}.mlp.gate_up", group=layer, scale_attr="gate_up",
                    )
                    hidden_q = aq.gemm_glu_quantize(normed, aq.weight(layer, "gate_up"),
                                                    prefix=f"{layer_prefix}.mlp.down", group=layer, scale_attr="down")
                    down_out = aq.gemm_epilogue(hidden_q, aq.weight(layer, "down"),
                                                prefix=f"{layer_prefix}.mlp.down")[None]
                    if i == last:
                        if hq is not None:
                            h, normed = hq.add_rms_norm_quantize(
                                down_out, h, self.final_norm, eps,
                                prefix="action_head.proj_back", group=self, scale_attr="proj_back",
                            )
                        else:
                            h, normed = ops.add_rms_norm(down_out, h, self.final_norm, eps)
                    else:
                        h, normed = aq.add_rms_norm_quantize(
                            down_out, h, self.layers[i + 1].input_norm, eps,
                            prefix=f"action.layers.{i + 1}.qkv", group=self.layers[i + 1], scale_attr="qkv",
                        )
                if hq is not None:
                    vel = hq.gemm_epilogue(normed, (self.proj_back_q, self.proj_back_scales),
                                           prefix="action_head.proj_back").to(torch.float32).view(x.shape)
                    if dof_mask is not None:
                        vel = padding * (1.0 - dof_mask) + vel * dof_mask
                    if pinned_rows is not None:
                        pin_mask = (rows < pinned_rows)[None, :, None]
                        vel = torch.where(pin_mask, torch.zeros_like(vel), vel)
                    x = x + dts[step] * vel
                    if rtc:
                        x = torch.where(pinned[..., None], prefix, x)
                else:
                    x = ops.flow_velocity_euler(x, normed, self.action_head.proj_back.weight, dts[step],
                                                dof_mask, padding, pinned_rows, prefix)
            out.copy_(x)
            return
        prefetch_weights, qkv_rope_kvcache = ops.prefetch_weights, ops.qkv_rope_kvcache
        gemm_epilogue, gemm_glu_epilogue = ops.gemm_epilogue, ops.gemm_glu_epilogue
        add_rms_norm = ops.add_rms_norm
        for step in range(steps):
            tau = torch.where(pinned, torch.ones_like(times[step]), times[step])
            h = self.action_head.embed(x, tau, dof).to(DTYPE)
            normed = ops.rms_norm(h, self.layers[0].input_norm, eps)
            for i, layer in enumerate(self.layers):
                # this layer's later weights and the next layer's QKV, read while the QKV and attention run
                following_qkv = self.layers[(i + 1) % len(self.layers)].qkv
                prefetch_weights((layer.o_t, layer.gate_up, layer.down_t, following_qkv))
                keys, values, k_arg, v_arg = cache_views[i]
                q = qkv_rope_kvcache(normed[0], layer.qkv, layer.qkv_bias, cos, sin,
                                     keys, values, p, heads, kv_heads, d)
                o = ops.prefix_kvcache_attention(q.view(1, horizon, heads, d), k_arg, v_arg, start, p,
                                                 flash_mask=flash_mask)
                h, normed = add_rms_norm(gemm_epilogue(o[0], layer.o_t.t())[None], h, layer.post_norm, eps)
                hidden = gemm_glu_epilogue(normed[0], layer.gate_up)
                following = self.final_norm if i == last else self.layers[i + 1].input_norm
                h, normed = add_rms_norm(gemm_epilogue(hidden, layer.down_t.t())[None], h, following, eps)
            x = ops.flow_velocity_euler(x, normed, self.action_head.proj_back.weight, dts[step], dof_mask, padding,
                                        pinned_rows, prefix)
        ops.join_prefetch()
        out.copy_(x)


def optimized_weight_mapping(model) -> dict[str, Source]:
    """Checkpoint key → tensor of the optimized composition, in its dtypes and orientations.

    The ViT, the token embedding and the action head load as for the reference composition (BF16; the action head
    FP32), the language-model RMSNorm weights FP32. The action output/down weights are physically ``[K, N]``;
    a backend that needs row-major ``[N, K]`` derives its representation once during eager warmup.

    Args:
        model: The ``WallOSS05`` shell built with ``numerics="optimized"``.

    Returns:
        ``{model parameter name: Source}``.
    """
    bf16, fp32 = torch.bfloat16, torch.float32
    one = lambda key: Source.one(key, bf16)  # noqa: E731
    t = lambda key: Source((key,), bf16, combine=lambda w: w[0].t().contiguous())  # noqa: E731
    vision = model.vision.config
    mlp_w = vision.mlp_size
    mapping = {
        "vision.patch.weight": Source(("visual.patch_embed.proj.weight",), bf16,
                                      combine=lambda w: w[0].reshape(vision.hidden_size, -1)),
        "vision.merger.norm": one("visual.merger.ln_q.weight"),
        "vision.merger.fc1_weight": one("visual.merger.mlp.0.weight"),
        "vision.merger.fc1_bias": one("visual.merger.mlp.0.bias"),
        "vision.merger.fc2_weight": one("visual.merger.mlp.2.weight"),
        "vision.merger.fc2_bias": one("visual.merger.mlp.2.bias"),
        "embed_tokens": one("model.embed_tokens.weight"),
        "action.final_norm": Source.one("model.norms.1.weight", fp32),
    }
    for name in ("w1", "w2", "w3"):
        mapping[f"action_head.{name}.weight"] = Source.one(f"action_preprocessor.{name}.weight", fp32)
    mapping["action_head.proj_back.weight"] = Source.one("action_preprocessor.action_proj_back.weight", fp32)
    for i in range(vision.depth):
        source, target = f"visual.blocks.{i}", f"vision.blocks.{i}"
        mapping[f"{target}.norm1"] = one(f"{source}.norm1.weight")
        mapping[f"{target}.norm2"] = one(f"{source}.norm2.weight")
        for name, key in (("qkv", "attn.qkv"), ("proj", "attn.proj")):
            mapping[f"{target}.{name}_weight"] = one(f"{source}.{key}.weight")
            mapping[f"{target}.{name}_bias"] = one(f"{source}.{key}.bias")
        for part in ("weight", "bias"):
            mapping[f"{target}.gate_up_{part}"] = Source(
                (f"{source}.mlp.gate_up_proj.{part}",), bf16,
                combine=lambda w, width=mlp_w: pad_vit_gate_up(w, width),
            )
        mapping[f"{target}.down_weight"] = Source(
            (f"{source}.mlp.down_proj.weight",), bf16,
            combine=lambda w, width=mlp_w: pad_vit_down(w, width),
        )
        mapping[f"{target}.down_bias"] = one(f"{source}.mlp.down_proj.bias")
    for i in range(model.config.num_hidden_layers):
        source = f"model.layers.{i}"
        for expert, stack in ((0, "prefill_stack"), (1, "action")):
            target = f"{stack}.layers.{i}"
            mapping[f"{target}.input_norm"] = Source.one(f"{source}.input_layernorms.{expert}.weight", fp32)
            mapping[f"{target}.post_norm"] = Source.one(f"{source}.post_attention_layernorms.{expert}.weight", fp32)
            mapping[f"{target}.qkv"] = one(f"{source}.self_attn.qkv_proj_experts.{expert}.weight")
            mapping[f"{target}.qkv_bias"] = one(f"{source}.self_attn.qkv_proj_experts.{expert}.bias")
            mapping[f"{target}.gate_up"] = one(f"{source}.moe.experts.{expert}.gate_up_proj.weight")
            o = f"{source}.self_attn.o_proj_experts.{expert}.weight"
            down = f"{source}.moe.experts.{expert}.down_proj.weight"
            if expert == 0:
                mapping[f"{target}.o"], mapping[f"{target}.down"] = one(o), one(down)
            else:
                mapping[f"{target}.o_t"], mapping[f"{target}.down_t"] = t(o), t(down)
    return mapping
