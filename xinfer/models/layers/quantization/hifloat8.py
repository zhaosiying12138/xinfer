"""HiFloat8 quantization for Linear layers (Ascend 950DT exclusive): per-tensor first, with selective fallback."""

from __future__ import annotations

import json
import re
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
    "quantize_vision_attention",
    "quantize_action_attention",
    "quantization_config",
    "layer_granularities",
    "act_granularity",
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


def act_granularity_str(act_quant: str | None) -> str | None:
    """Activation default granularity implied by raw ``act_quant`` (``None`` for plain ``'dynamic'``)."""
    val = str(act_quant or "dynamic")
    if val in ("static", "static_per_tensor"):
        return "per_tensor"
    if val == "dynamic_per_token":
        return "per_token"
    return None


def validate_layer_granularities(lg) -> dict:
    """Validate ``layer_granularities`` entry kinds/values and return a plain-dict copy.

    ``weight`` accepts ``per_tensor``/``per_channel`` and ``activation`` accepts ``per_tensor``/``per_token``.
    """
    if lg is None:
        return {}
    if not isinstance(lg, Mapping):
        raise ValueError(f"layer_granularities must be a mapping, got {type(lg).__name__}")
    out: dict[str, dict[str, str]] = {}
    for key, entry in lg.items():
        if not isinstance(key, str) or not isinstance(entry, Mapping):
            raise ValueError(f"invalid layer_granularities entry {key!r}: {entry!r}")
        clean: dict[str, str] = {}
        for kind, value in entry.items():
            if kind == "weight":
                if value not in ("per_tensor", "per_channel"):
                    raise ValueError(
                        f"layer_granularities[{key!r}] weight must be 'per_tensor' or 'per_channel', got {value!r}"
                    )
            elif kind == "activation":
                if value not in ("per_tensor", "per_token"):
                    raise ValueError(
                        f"layer_granularities[{key!r}] activation must be 'per_tensor' or 'per_token', got {value!r}"
                    )
            else:
                raise ValueError(
                    f"layer_granularities[{key!r}] unknown key {kind!r} (expected 'weight' or 'activation')"
                )
            clean[kind] = value
        out[key] = clean
    return out


def _dedup_str(items) -> list[str]:
    seen = set()
    out = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _vision_candidates(match: re.Match) -> list[str]:
    idx, leaf = match.group(1), match.group(2)
    stem = f"vision.blocks.{idx}"
    roles = {
        "qkv": (
            [f"{stem}.qkv_weight", f"{stem}.qkv", f"{stem}.attn.qkv"],
            [f"model.visual.blocks.{idx}.attn.qkv.weight", f"visual.blocks.{idx}.attn.qkv.weight"],
        ),
        "proj": (
            [f"{stem}.proj_weight", f"{stem}.proj", f"{stem}.attn.proj"],
            [f"model.visual.blocks.{idx}.attn.proj.weight", f"visual.blocks.{idx}.attn.proj.weight"],
        ),
        "fc1": (
            [f"{stem}.fc1_weight", f"{stem}.fc1", f"{stem}.mlp.gate_up", f"{stem}.gate_up"],
            [f"model.visual.blocks.{idx}.mlp.linear_fc1.weight", f"visual.blocks.{idx}.mlp.gate_up_proj.weight"],
        ),
        "fc2": (
            [f"{stem}.fc2_weight", f"{stem}.fc2", f"{stem}.mlp.down", f"{stem}.down"],
            [f"model.visual.blocks.{idx}.mlp.linear_fc2.weight", f"visual.blocks.{idx}.mlp.down_proj.weight"],
        ),
    }
    leaf_roles = {
        "qkv": "qkv", "qkv_weight": "qkv", "attn.qkv": "qkv",
        "proj": "proj", "proj_weight": "proj", "attn.proj": "proj",
        "fc1": "fc1", "fc1_weight": "fc1", "mlp.gate_up": "fc1", "gate_up": "fc1",
        "fc2": "fc2", "fc2_weight": "fc2", "mlp.down": "fc2", "down": "fc2",
    }
    role = leaf_roles.get(leaf)
    if role is None:
        return []
    syns, cks = roles[role]
    return [*syns, syns[1], *cks]


def _prefill_candidates(match: re.Match) -> list[str]:
    idx, leaf = match.group(1), match.group(2)
    lm = f"model.language_model.layers.{idx}"
    v05 = f"model.layers.{idx}"
    internal = f"prefill_stack.layers.{idx}"
    ref = f"prefill_layers.{idx}"
    if leaf in ("qkv", "mixer.q_proj", "mixer.k_proj", "mixer.v_proj", "q_proj", "k_proj", "v_proj"):
        return [
            f"{internal}.qkv", f"prefill.layers.{idx}.qkv",
            f"{ref}.mixer.q_proj", f"{ref}.mixer.k_proj", f"{ref}.mixer.v_proj", f"{ref}.qkv",
            f"{lm}.self_attn.q_proj.weight", f"{lm}.self_attn.k_proj.weight", f"{lm}.self_attn.v_proj.weight",
            f"{v05}.self_attn.qkv_proj_experts.0.weight",
        ]
    if leaf in ("o", "o_proj", "mixer.o_proj"):
        return [
            f"{internal}.o", f"prefill.layers.{idx}.o", f"{ref}.mixer.o_proj", f"{ref}.o_proj",
            f"{lm}.self_attn.o_proj.weight", f"{v05}.self_attn.o_proj_experts.0.weight",
        ]
    if leaf in ("out", "out_proj", "mixer.out_proj"):
        return [
            f"{internal}.out", f"{ref}.mixer.out_proj", f"{ref}.out_proj", f"{lm}.linear_attn.out_proj.weight",
        ]
    if leaf in ("gate_up", "mlp.gate_up"):
        return [
            f"{internal}.gate_up", f"prefill.layers.{idx}.mlp.gate_up", f"{ref}.mlp.gate_up",
            f"{lm}.mlp.gate_up_proj.weight", f"{v05}.moe.experts.0.gate_up_proj.weight",
        ]
    if leaf in ("down", "down_t", "mlp.down"):
        return [
            f"{internal}.down", f"{internal}.down_t", f"prefill.layers.{idx}.mlp.down", f"{ref}.mlp.down",
            f"{lm}.mlp.down_proj.weight", f"{v05}.moe.experts.0.down_proj.weight",
        ]
    if leaf in ("qkv_z", "qkv_zba", "mixer.in_qkv", "mixer.in_z", "in_qkv", "in_z"):
        return [
            f"{internal}.qkv_z", f"{internal}.qkv_zba", f"{ref}.mixer.in_qkv", f"{ref}.mixer.in_z",
            f"{lm}.linear_attn.in_proj_qkv.weight", f"{lm}.linear_attn.in_proj_z.weight",
        ]
    return []


def _action_candidates(match: re.Match) -> list[str]:
    idx, leaf = match.group(1), match.group(2)
    lm = f"model.language_model.layers.{idx}"
    v05 = f"model.layers.{idx}"
    internal = f"action.layers.{idx}"
    ref = f"action_layers.{idx}"
    short = leaf.removeprefix("attn.").removeprefix("mlp.")
    if short in ("qkv", "q_proj", "k_proj", "v_proj"):
        return [
            f"{internal}.qkv", f"{ref}.attn.q_proj", f"{ref}.attn.k_proj", f"{ref}.attn.v_proj", f"{ref}.qkv",
            f"{lm}.self_attn.q_proj_action.weight", f"{lm}.self_attn.k_proj_action.weight",
            f"{lm}.self_attn.v_proj_action.weight", f"{v05}.self_attn.qkv_proj_experts.1.weight",
        ]
    if short in ("o", "o_t", "o_proj"):
        return [
            f"{internal}.o_t", f"{internal}.o", f"{ref}.attn.o_proj", f"{ref}.o_proj",
            f"{lm}.self_attn.o_proj_action.weight", f"{v05}.self_attn.o_proj_experts.1.weight",
        ]
    if short == "gate_up":
        return [
            f"{internal}.gate_up", f"{ref}.mlp.gate_up",
            f"{lm}.mlp_action_expert.gate_up_proj.weight", f"{v05}.moe.experts.1.gate_up_proj.weight",
        ]
    if short in ("down", "down_t"):
        return [
            f"{internal}.down_t", f"{internal}.down", f"{ref}.mlp.down",
            f"{lm}.mlp_action_expert.down_proj.weight", f"{v05}.moe.experts.1.down_proj.weight",
        ]
    return []


def granularity_candidates(prefix: str) -> list[str]:
    """Candidate ``layer_granularities`` keys for a prefix (internal keys first, then mod_name and ckpt_key)."""
    if not prefix:
        return []
    out = [prefix]
    if prefix.endswith("_weight"):
        out.append(prefix[:-7])
    else:
        out.append(f"{prefix}_weight")

    m = re.match(r"^vision\.blocks\.(\d+)\.(.+)$", prefix)
    if m:
        out.extend(_vision_candidates(m))
    m = re.match(r"^vision\.merger\.(fc1|fc2|fc1_weight|fc2_weight)$", prefix)
    if m:
        kind_s = m.group(1)[:3]
        ck0 = "0" if kind_s == "fc1" else "2"
        out.extend([
            f"vision.merger.{kind_s}_weight", f"vision.merger.{kind_s}",
            f"model.visual.merger.linear_{kind_s}.weight", f"visual.merger.mlp.{ck0}.weight",
        ])
    if prefix in ("vision.patch", "vision.patch.weight", "vision.patch_embed"):
        out.extend(["vision.patch_embed", "vision.patch.weight", "model.visual.patch_embed.proj.weight",
                    "visual.patch_embed.proj.weight"])

    m = re.match(r"^(?:prefill_stack\.layers|prefill\.layers|prefill_layers)\.(\d+)\.(.+)$", prefix)
    if m:
        out.extend(_prefill_candidates(m))
    m = re.match(r"^(?:action\.layers|action_layers)\.(\d+)\.(.+)$", prefix)
    if m:
        out.extend(_action_candidates(m))

    m = re.match(r"^(?:action\.flow_head|flow_head|action_head)\.(.+)$", prefix)
    if m:
        leaf = m.group(1).removesuffix(".weight")
        if leaf in ("proj_back", "action_proj_back"):
            out.extend([
                "action.flow_head.proj_back", "action.flow_head.action_proj_back",
                "flow_head.action_proj_back", "flow_head.proj_back", "action_head.proj_back",
                "model.action_processor.action_proj_back.weight", "action_preprocessor.action_proj_back.weight",
            ])
        elif leaf in ("w1", "w2", "w3"):
            out.extend([
                f"action.flow_head.{leaf}", f"flow_head.{leaf}", f"action_head.{leaf}",
                f"model.action_processor.{leaf}.weight", f"action_preprocessor.{leaf}.weight",
            ])
    return _dedup_str(out)


def lookup_layer_override(
    layer_granularities: Mapping,
    prefix: str | None,
    kind: str,
    *,
    aliases=(),
    default_per_tensor: bool,
) -> bool:
    """Resolve ``per_tensor`` override for ``kind`` (``weight`` or ``activation``) across candidate keys.

    An explicit ``activation='per_token'`` override returns ``False`` (honored even when ``act_quant`` is
    static, matching existing ``layer_granularities`` semantics).
    """
    if prefix and isinstance(layer_granularities, Mapping):
        candidates = _dedup_str([prefix, *aliases, *granularity_candidates(prefix)])
        for cand in candidates:
            entry = layer_granularities.get(cand)
            if isinstance(entry, Mapping) and kind in entry:
                ov = entry[kind]
                if kind == "weight" and ov in ("per_tensor", "per_channel"):
                    return ov == "per_tensor"
                if kind == "activation" and ov in ("per_tensor", "per_token"):
                    return ov == "per_tensor"
    return default_per_tensor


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
    raw_act_q = prequant_cfg.get("act_quant", "dynamic_per_token")
    gran, wsm = normalize_granularity(prequant_cfg.get("granularity"), prequant_cfg.get("weight_scale_mode"))
    act_q = normalize_act_quant(raw_act_q)
    exported_opts: dict[str, Any] = {
        "granularity": gran,
        "weight_scale_mode": wsm,
        "act_quant": act_q,
    }
    exp_ag = act_granularity_str(raw_act_q)
    if exp_ag is not None:
        exported_opts["act_granularity"] = exp_ag
    for opt_key in ("quantize_attention", "quantize_gdn", "quantize_alpha_beta", "quantize_action_head",
                    "quantize_vision_attention", "quantize_action_attention", "layer_granularities"):
        if opt_key in prequant_cfg:
            exported_opts[opt_key] = prequant_cfg[opt_key]

    if quantization is None or quantization == "hifloat8":
        return QuantConfig(groups=exported_groups, options={"hifloat8": exported_opts})
    if isinstance(quantization, str):
        raise ValueError(f"checkpoint {path} is pre-quantized HiFloat8; incompatible with {quantization!r}")

    user_quant = quant_config(quantization, presets)
    user_groups = dict(user_quant.groups or {})
    user_default = user_quant.default
    user_hf8 = user_quant.options.get("hifloat8", {}) or {}
    if not isinstance(user_hf8, Mapping):
        raise ValueError(f"unsupported hifloat8 quantization options {user_hf8!r}")
    user_hf8 = dict(user_hf8)
    if user_default != "bf16":
        raise ValueError(
            f"checkpoint {path} is pre-quantized HiFloat8; incompatible with quantization default={user_default!r}"
        )

    for ug, um in user_groups.items():
        if um not in ("bf16", "hifloat8"):
            raise ValueError(
                f"checkpoint {path} is pre-quantized HiFloat8; incompatible group method {um!r} for group {ug!r}"
            )
        for eg, em in exported_groups.items():
            related = ug == eg or ug.startswith(eg + ".") or eg.startswith(ug + ".")
            if em == "hifloat8" and um != "hifloat8" and related:
                raise ValueError(
                    f"checkpoint {path} has pre-quantized HiFloat8 group {eg!r}; incompatible with {um!r} "
                    f"(user group {ug!r}; offline HiFloat8 weights have no BF16 weight to load)"
                )

    merged_groups = dict(exported_groups)
    for ug, um in user_groups.items():
        merged_groups[ug] = um

    merged_opts = {**user_quant.options, "hifloat8": {**exported_opts, **user_hf8}}
    m_hf8 = merged_opts["hifloat8"]
    raw_act_eff = user_hf8.get("act_quant", raw_act_q)
    act_q_eff = normalize_act_quant(raw_act_eff)
    m_hf8["act_quant"] = act_q_eff
    ag_eff = user_hf8.get("act_granularity") if "act_granularity" in user_hf8 else act_granularity_str(raw_act_eff)
    if ag_eff in ("per_tensor", "per_token"):
        m_hf8["act_granularity"] = ag_eff
    else:
        m_hf8.pop("act_granularity", None)
    if "layer_granularities" in m_hf8:
        m_hf8["layer_granularities"] = validate_layer_granularities(m_hf8["layer_granularities"])

    exported_head_hf8 = (
        exported_groups.get("action_head") == "hifloat8"
        if "action_head" in exported_groups
        else bool(prequant_cfg.get("quantize_action_head", False))
    )
    if "action_head" in user_groups:
        head_g = merged_groups["action_head"]
        if head_g == "hifloat8":
            m_hf8["quantize_action_head"] = True
            if act_q_eff == "static" and not exported_head_hf8:
                raise ValueError(
                    f"checkpoint {path} exported action_head='bf16' under static act_quant has no calibrated "
                    "action_head act_scale; incompatible with action_head='hifloat8' "
                    "(use act_quant='dynamic_per_token')"
                )
        else:
            m_hf8["quantize_action_head"] = False
    elif "quantize_action_head" in user_hf8 and (
        isinstance(quantization, Mapping) or bool(user_hf8["quantize_action_head"]) != exported_head_hf8
    ):
        req_qah = bool(user_hf8["quantize_action_head"])
        if not req_qah and exported_head_hf8:
            raise ValueError(
                f"checkpoint {path} has pre-quantized HiFloat8 group 'action_head'; incompatible with "
                "quantize_action_head=False (offline HiFloat8 action_head has no BF16 weight to fall back to)"
            )
        if req_qah and not exported_head_hf8:
            if act_q_eff == "static":
                raise ValueError(
                    f"checkpoint {path} has no calibrated action_head act_scale under static act_quant; incompatible "
                    "with quantize_action_head=True (use act_quant='dynamic_per_token' or re-calibrate)"
                )
            merged_groups["action_head"] = "hifloat8"
        m_hf8["quantize_action_head"] = req_qah

    return QuantConfig(default=user_default, groups=merged_groups, options=merged_opts)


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
        quantize_vision_attention: bool = False,
        quantize_action_attention: bool | None = None,
        quantization_config: Any = None,
        layer_granularities: Mapping[str, Mapping[str, str]] | None = None,
        act_granularity: str | None = None,
        act_scales: Mapping[str, Any] | None = None,
        allow_cpu: bool = False,
    ):
        super().__init__()
        self.granularity, self.weight_scale_mode = normalize_granularity(granularity, weight_scale_mode)
        raw_act_q = act_quant
        self.act_quant = normalize_act_quant(raw_act_q)
        ag = act_granularity if act_granularity is not None else act_granularity_str(raw_act_q)
        if ag not in ("per_tensor", "per_token", None):
            raise ValueError(f"unknown hifloat8 act_granularity {act_granularity!r}")
        self.act_granularity = ag
        self.act_per_tensor_default = (ag == "per_tensor") if ag is not None else (self.granularity == "per_tensor")
        self.quantize_attention = bool(quantize_attention)
        self.quantize_gdn = bool(quantize_gdn)
        self.quantize_alpha_beta = bool(quantize_alpha_beta)
        self.quantize_action_head = bool(quantize_action_head)
        self.quantize_vision_attention = bool(quantize_vision_attention)
        self.quantize_action_attention = None if quantize_action_attention is None else bool(quantize_action_attention)
        self.quantization_config = quantization_config
        self.layer_granularities = validate_layer_granularities(layer_granularities)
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
        default_pt = self.act_per_tensor_default if kind == "activation" else (self.granularity == "per_tensor")
        return lookup_layer_override(
            self.layer_granularities, prefix, kind, default_per_tensor=default_pt
        )

    def _per_tensor_act(self, prefix: str | None = None) -> bool:
        return self._per_tensor_for(prefix, "activation")

    def _static_scale_for(self, prefix: str | None, scale=None):
        if self.act_quant != "static":
            return None
        if scale is not None:
            return scale
        if self.act_scales and prefix:
            for cand in granularity_candidates(prefix):
                if cand in self.act_scales:
                    return self.act_scales[cand]
            matches = [
                (len(key), val) for key, val in self.act_scales.items()
                if key and prefix.startswith(key + ".")
            ]
            if matches:
                return max(matches, key=lambda item: item[0])[1]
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
        prefix = getattr(layer, "_quant_prefix", None)
        gran = "per_tensor" if self._per_tensor_for(prefix, "weight") else "per_channel"
        if self.weight_scale_mode == "mse":
            q, scales = hifloat8_ref.quantize_weight(weight, mode="mse", granularity=gran)
        else:
            q, scales = self._quantize(weight, per_tensor=(gran == "per_tensor"))
        del layer.weight
        layer.register_buffer("weight_q", q, persistent=False)
        layer.register_buffer("weight_scales", scales, persistent=False)

    def _act_scale(self, layer):
        return self._static_scale_for(getattr(layer, "_quant_prefix", None), getattr(layer, "act_scale", None))

    def _input(
        self, x: torch.Tensor, *, prefix: str | None = None, norm=None, input_act: str | None = None, scale=None
    ):
        shape = x.shape[:-1]
        flat = x.reshape(-1, x.shape[-1])
        per_tensor = self._per_tensor_act(prefix)
        scale = self._static_scale_for(prefix, scale)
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
        a_q, a_scales, shape = self._input(
            x, prefix=getattr(layer, "_quant_prefix", None), scale=getattr(layer, "act_scale", None)
        )
        return self._plain_gemm(a_q, a_scales, layer, shape)

    def apply_fused(self, layer, x, *, norm=None, input_act: str | None = None, residual=None) -> torch.Tensor:
        a_q, a_scales, shape = self._input(
            x, prefix=getattr(layer, "_quant_prefix", None), norm=norm, input_act=input_act,
            scale=getattr(layer, "act_scale", None),
        )
        if residual is None:
            return self._plain_gemm(a_q, a_scales, layer, shape)
        res = residual.reshape(-1, layer.out_features)
        return self._gemm_residual(a_q, a_scales, layer.weight_q, layer.weight_scales, res, layer.bias).reshape_as(
            residual
        )

    def apply_qkv(self, layer, x, rope, *, norm=None):
        layout = layer.layout
        a_q, a_scales, shape = self._input(
            x, prefix=getattr(layer, "_quant_prefix", None), norm=norm, scale=getattr(layer, "act_scale", None)
        )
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
        a_q, a_scales, shape = self._input(
            x, prefix=getattr(layer, "_quant_prefix", None), norm=norm, scale=getattr(layer, "act_scale", None)
        )
        y = self._gemm_silu_mul(a_q, a_scales, layer.weight_q, layer.weight_scales, layer.bias)
        return y.reshape(*shape, layer.layout.intermediate)


METHODS["hifloat8"] = HiFloat8
