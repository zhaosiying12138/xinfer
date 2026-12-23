"""Calibrate and export per-tensor (with optional SwiGLU algebraic balancing) HiFloat8 VLA checkpoints.

Supports direct per-tensor ``amax`` or built-in 1D ``mse`` weight scaling with static ``amax/16``
activation scaling and surgical SwiGLU ``(up_proj / s, down_proj * s)`` outlier balancing on
``wall-oss-0.5`` and ``wall-oss-1.0-nano``, emitting ``quantization_config.json`` (schema v1)
and a calibrated safetensors checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xinfer import ops  # noqa: E402
from xinfer.frontend.protocol import read_requests  # noqa: E402
from xinfer.loader import SafetensorsCheckpoint  # noqa: E402
from xinfer.models.layers.basic import Linear  # noqa: E402
from xinfer.models.layers.quantization.hifloat8 import (  # noqa: E402
    QUANT_CONFIG_FILE,
    validate_layer_granularities,
)
from xinfer.models.registry import get_model_class  # noqa: E402
from xinfer.models.wall_oss_0_5.model import weight_mapping as wall05_weight_mapping  # noqa: E402
from xinfer.models.wall_oss_1_0_nano.model import weight_mapping as nano_weight_mapping  # noqa: E402
from xinfer.ops.reference import hifloat8 as hf8_ref  # noqa: E402
from xinfer.platforms import resolve_platform  # noqa: E402

MIN_SCALE = 1e-12


def compute_sqnr_db(ref: torch.Tensor, approx: torch.Tensor, *, eps: float = 1e-30) -> float:
    """Compute Signal-to-Quantization-Noise Ratio in dB: ``10 * log10(||x||^2 / ||x - x_q||^2)``."""
    r = ref.detach().to(torch.float64)
    a = approx.detach().to(torch.float64)
    sig = float((r * r).sum().item())
    err = float(((r - a) * (r - a)).sum().item())
    if err <= eps:
        return 100.0
    return 10.0 * math.log10(max(sig, eps) / max(err, eps))


def direct_convert_scale(
    tensor: torch.Tensor,
    *,
    granularity: str = "per_tensor",
    dim: int | None = None,
) -> torch.Tensor:
    """Compute direct HiFloat8 scale ``amax / 16.0`` (FP32)."""
    t32 = tensor.detach().to(torch.float32)
    if granularity == "per_tensor":
        amax = float(t32.abs().amax().item())
        val = max(amax / hf8_ref.HIFLOAT8_DYN_MAX, MIN_SCALE) if amax > 0.0 else 1.0
        return torch.tensor([val], dtype=torch.float32, device=tensor.device)
    if granularity == "per_channel":
        reduce_dims = (
            (tuple(range(1, t32.ndim)) if t32.ndim >= 2 else ())
            if dim is None
            else tuple(i for i in range(t32.ndim) if i != dim)
        )
        amax_vec = t32.abs().amax(dim=reduce_dims) if reduce_dims else t32.abs()
        scales = torch.where(
            amax_vec > 0.0,
            (amax_vec / hf8_ref.HIFLOAT8_DYN_MAX).clamp_min(MIN_SCALE),
            torch.ones_like(amax_vec),
        )
        return scales.to(torch.float32).contiguous()
    raise ValueError(f"unsupported granularity {granularity!r}; expected 'per_tensor' or 'per_channel'")


@dataclass
class LayerCalibStats:
    """Streaming activation statistics & bounded sample reservoir for one Linear layer."""

    name: str
    in_features: int
    out_features: int
    max_tokens: int = 2048
    act_amax: float = 0.0
    total_tokens: int = 0
    act_chan_amax: torch.Tensor | None = None
    samples: list[torch.Tensor] = field(default_factory=list)
    sampled_tokens: int = 0

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.detach().reshape(-1, x.shape[-1])
        if flat.numel() == 0:
            return
        flat32 = flat.to(torch.float32)
        cur_ch = flat32.abs().amax(dim=0).cpu()
        self.act_chan_amax = cur_ch if self.act_chan_amax is None else torch.maximum(self.act_chan_amax, cur_ch)
        cur_amax = float(cur_ch.amax().item())
        if cur_amax > self.act_amax:
            self.act_amax = cur_amax
        m = int(flat32.shape[0])
        self.total_tokens += m
        per_call = max(16, self.max_tokens // 16)
        if m <= per_call:
            chosen = flat
        else:
            idx = torch.linspace(0, m - 1, per_call, dtype=torch.long, device=flat.device)
            peak_idx = int(flat32.abs().amax(dim=-1).argmax().item())
            if not bool((idx == peak_idx).any()):
                idx[-1] = peak_idx
            chosen = flat[idx]
        self.samples.append(chosen.detach().to(torch.bfloat16).cpu())
        self.sampled_tokens += int(chosen.shape[0])
        if self.sampled_tokens > self.max_tokens * 2:
            stacked = torch.cat(self.samples, dim=0)
            row_max = stacked.to(torch.float32).abs().amax(dim=-1)
            top_k = min(16, stacked.shape[0])
            top_idx = torch.topk(row_max, top_k).indices
            keep = torch.linspace(0, stacked.shape[0] - 1, self.max_tokens - top_k, dtype=torch.long)
            merged = torch.unique(torch.cat((keep, top_idx), dim=0))
            self.samples = [stacked[merged]]
            self.sampled_tokens = int(merged.numel())

    def stacked_samples(self) -> torch.Tensor | None:
        return torch.cat(self.samples, dim=0) if self.samples else None


class VlaDirectCalibrator:
    """Multi-stage VLA calibrator capturing static activation scales and SwiGLU channel statistics."""

    def __init__(self, *, max_tokens: int = 2048):
        self.max_tokens = max_tokens
        self.stats: dict[str, LayerCalibStats] = {}
        self._handles: list[Any] = []
        self._patched_quant: list[tuple[Any, Any]] = []

    def attach(self, modules: dict[str, torch.nn.Module]) -> None:
        """Register activation capture hooks at the exact MatMul input boundary."""
        self.detach()
        for name, mod in modules.items():
            in_f = getattr(mod, "in_features", mod.weight.shape[1])
            out_f = getattr(mod, "out_features", mod.weight.shape[0])
            st = LayerCalibStats(name=name, in_features=in_f, out_features=out_f, max_tokens=self.max_tokens)
            self.stats[name] = st
            quant_obj = getattr(mod, "quant", None)
            if quant_obj is not None and hasattr(quant_obj, "apply"):
                orig_apply = quant_obj.apply

                def _wrapped_apply(layer, x, _orig=orig_apply, _st=st):
                    _st.update(x)
                    return _orig(layer, x)

                quant_obj.apply = _wrapped_apply
                self._patched_quant.append((quant_obj, orig_apply))
            else:
                def _hook(_mod, args, _st=st):
                    if args and torch.is_tensor(args[0]):
                        _st.update(args[0])

                self._handles.append(mod.register_forward_pre_hook(_hook))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        for q_obj, orig_apply in self._patched_quant:
            q_obj.apply = orig_apply
        self._patched_quant.clear()

    @torch.no_grad()
    def solve_layer(
        self,
        name: str,
        weight: torch.Tensor,
        *,
        weight_granularity: str = "per_tensor",
        act_granularity: str = "per_tensor",
        weight_scale_mode: str = "mse",
    ) -> dict[str, Any]:
        """Compute calibrated ``(weight_q, weight_scale, act_scale, diagnostics)`` for one layer."""
        st = self.stats.get(name)
        act_amax = st.act_amax if st is not None else 0.0
        w32 = weight.detach().to(torch.float32)
        raw_s = st.stacked_samples() if st is not None else None
        samples = raw_s.to(device=weight.device, dtype=torch.float32) if raw_s is not None else None
        solved = solve_layer_quantization(
            w32,
            samples,
            act_amax,
            weight_granularity=weight_granularity,
            act_granularity=act_granularity,
            weight_scale_mode=weight_scale_mode,
        )
        if st is not None:
            st.samples.clear()
        return {
            "weight_q": solved["weight_q"],
            "weight_scale": solved["weight_scale"],
            "act_scale": solved["act_scale"],
            "weight_sqnr_db": solved["weight_sqnr_db"],
            "act_sqnr_db": solved["act_sqnr_db"],
            "act_amax": act_amax,
            "total_tokens": st.total_tokens if st else 0,
        }


def _dir_interleaved_msgpacks(p: Path) -> list[Path]:
    flow_dir = p / "flow"
    rtc_dir = p / "rtc"
    flow_files = sorted(flow_dir.glob("*.msgpack")) if flow_dir.is_dir() else []
    rtc_files = sorted(rtc_dir.glob("*.msgpack")) if rtc_dir.is_dir() else []
    if flow_files and rtc_files:
        return [mp for pair in zip_longest(flow_files, rtc_files) for mp in pair if mp is not None]
    if flow_files or rtc_files:
        return [*flow_files, *rtc_files]
    return sorted(p.rglob("*.msgpack"))


def load_calib_requests(paths: list[str | Path], max_requests: int = 32) -> list[dict[str, Any]]:
    """Load calibration requests from `.msgpack` files or directories (interleaving flow/rtc if present)."""
    per_path_files: list[list[Path]] = []
    all_files = True
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            all_files = False
            per_path_files.append(_dir_interleaved_msgpacks(p))
        elif p.is_file():
            per_path_files.append([p])
        else:
            raise FileNotFoundError(f"calibration request path not found: {p}")

    if not per_path_files:
        msgpacks: list[Path] = []
    elif all_files or len(per_path_files) == 1:
        msgpacks = [mp for files in per_path_files for mp in files]
    else:
        msgpacks = [
            mp for row in zip_longest(*per_path_files) for mp in row if mp is not None
        ]

    requests: list[dict[str, Any]] = []
    for mp in msgpacks:
        for req in read_requests(mp):
            requests.append(req)
            if len(requests) >= max_requests:
                return requests
    if not requests:
        raise ValueError(f"no calibration requests found in {paths!r}")
    return requests


def run_reference_stages(model, input_proc, request: dict[str, Any], *, device: torch.device) -> None:
    """Run vision -> prefill -> action stages of a reference-composition VLA model on one request."""
    from xinfer.models.interface import StageBatch

    prepared = input_proc(request)
    dev_inputs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in prepared.tensors.items()}

    with torch.no_grad():
        vis_spec = model.stage_outputs("vision", StageBatch("vision", 1, dev_inputs, {}))
        vis_out = {k: torch.empty(s.shape, dtype=s.dtype, device=device) for k, s in vis_spec.items()}
        model.encode_images(StageBatch("vision", 1, dev_inputs, vis_out))

        pre_in = {**dev_inputs, **vis_out}
        pre_spec = model.stage_outputs("prefill", StageBatch("prefill", 1, pre_in, {}))
        pre_out = {k: torch.empty(s.shape, dtype=s.dtype, device=device) for k, s in pre_spec.items()}
        model.prefill(StageBatch("prefill", 1, pre_in, pre_out))

        act_in = {**dev_inputs, **pre_out}
        act_spec = model.stage_outputs("action", StageBatch("action", 1, act_in, {}))
        act_out = {k: torch.empty(s.shape, dtype=s.dtype, device=device) for k, s in act_spec.items()}
        model.denoise(StageBatch("action", 1, act_in, act_out))


def classify_stage(module_name: str) -> str:
    """Classify a reference module name into ``vision``, ``prefill``, ``action``, or ``action_head``."""
    if module_name.startswith("vision."):
        return "vision"
    if module_name.startswith("prefill_layers."):
        return "prefill"
    if module_name.startswith(("action_head.", "flow_head.")):
        return "action_head"
    if module_name.startswith("action_layers."):
        return "action"
    return "other"


def is_adarms_dense(module_name: str) -> bool:
    """Precomputed FP32 modulation layers (``AdaRMS.dense`` and ``FlowHead.time_mlp_*``) are never quantized."""
    if module_name.endswith(".dense") and ("action_layers." in module_name or "action_norm." in module_name):
        return True
    if module_name in ("flow_head.time_mlp_in", "flow_head.time_mlp_out"):
        return True
    return False


def collect_linear_targets(
    model,
    model_name: str,
    *,
    quantize_alpha_beta: bool = True,
    quantize_action_head: bool = True,
    quantize_patch_embed: bool = False,
) -> tuple[dict[str, Linear], dict[str, str]]:
    """Return ``(modules_by_name, ckpt_key_by_name)`` for all eligible Linear layers."""
    if model_name in ("wall-oss-0.5", "wall_oss"):
        raw_map = wall05_weight_mapping(model)
    else:
        raw_map = nano_weight_mapping(model)

    modules: dict[str, Linear] = {}
    ckpt_keys: dict[str, str] = {}
    for mod_name, mod in model.named_modules():
        if not isinstance(mod, Linear):
            continue
        if is_adarms_dense(mod_name):
            continue
        if not quantize_patch_embed and mod_name == "vision.patch_embed":
            continue
        if not quantize_action_head and classify_stage(mod_name) == "action_head":
            continue
        if not quantize_alpha_beta and (mod_name.endswith(".in_a") or mod_name.endswith(".in_b")):
            continue
        param_name = f"{mod_name}.weight"
        src = raw_map.get(param_name)
        if src is None or len(src.keys) != 1:
            continue
        modules[mod_name] = mod
        ckpt_keys[mod_name] = src.keys[0]
    return modules, ckpt_keys


def _ckpt_base_to_mod_name(base: str) -> str | None:
    if base.startswith(("visual.", "model.visual.", "model.layers.", "model.language_model.layers.")):
        is_ckpt = True
    elif base.startswith(("model.action_processor.", "action_preprocessor.")):
        is_ckpt = True
    else:
        is_ckpt = False
    if not is_ckpt:
        return base

    m = re.match(r"^(?:model\.)?visual\.blocks\.(\d+)\.attn\.(qkv|proj)$", base)
    if m:
        return f"vision.blocks.{m.group(1)}.{m.group(2)}"
    m = re.match(r"^visual\.blocks\.(\d+)\.mlp\.(gate_up_proj|down_proj)$", base)
    if m:
        suffix = "mlp.gate_up" if m.group(2) == "gate_up_proj" else "mlp.down"
        return f"vision.blocks.{m.group(1)}.{suffix}"
    m = re.match(r"^model\.visual\.blocks\.(\d+)\.mlp\.(linear_fc1|linear_fc2)$", base)
    if m:
        suffix = "mlp.gate_up" if m.group(2) == "linear_fc1" else "mlp.down"
        return f"vision.blocks.{m.group(1)}.{suffix}"
    if base in ("visual.merger.mlp.0", "model.visual.merger.linear_fc1"):
        return "vision.merger.fc1"
    if base in ("visual.merger.mlp.2", "model.visual.merger.linear_fc2"):
        return "vision.merger.fc2"

    m = re.match(r"^model\.layers\.(\d+)\.self_attn\.(qkv_proj_experts|o_proj_experts)\.(\d+)$", base)
    if m and m.group(3) in ("0", "1"):
        stack = "prefill_layers" if m.group(3) == "0" else "action_layers"
        leaf = "qkv" if m.group(2) == "qkv_proj_experts" else "o_proj"
        return f"{stack}.{m.group(1)}.{leaf}"
    m = re.match(r"^model\.layers\.(\d+)\.moe\.experts\.(\d+)\.(gate_up_proj|down_proj)$", base)
    if m and m.group(2) in ("0", "1"):
        stack = "prefill_layers" if m.group(2) == "0" else "action_layers"
        leaf = "mlp.gate_up" if m.group(3) == "gate_up_proj" else "mlp.down"
        return f"{stack}.{m.group(1)}.{leaf}"

    m = re.match(r"^model\.language_model\.layers\.(\d+)\.(.+)$", base)
    if m:
        i, rest = m.group(1), m.group(2)
        mapping = {
            "self_attn.q_proj": f"prefill_layers.{i}.qkv",
            "self_attn.k_proj": f"prefill_layers.{i}.qkv",
            "self_attn.v_proj": f"prefill_layers.{i}.qkv",
            "self_attn.o_proj": f"prefill_layers.{i}.o_proj",
            "self_attn.q_proj_action": f"action_layers.{i}.qkv",
            "self_attn.k_proj_action": f"action_layers.{i}.qkv",
            "self_attn.v_proj_action": f"action_layers.{i}.qkv",
            "self_attn.o_proj_action": f"action_layers.{i}.o_proj",
            "mlp.gate_up_proj": f"prefill_layers.{i}.mlp.gate_up",
            "mlp.down_proj": f"prefill_layers.{i}.mlp.down",
            "mlp_action_expert.gate_up_proj": f"action_layers.{i}.mlp.gate_up",
            "mlp_action_expert.down_proj": f"action_layers.{i}.mlp.down",
            "linear_attn.in_proj_qkv": f"prefill_layers.{i}.mixer.in_qkv",
            "linear_attn.in_proj_z": f"prefill_layers.{i}.mixer.in_z",
            "linear_attn.out_proj": f"prefill_layers.{i}.out_proj",
        }
        return mapping.get(rest)

    m = re.match(r"^action_preprocessor\.(w1|w2|w3|action_proj_back)$", base)
    if m:
        return f"action_head.{m.group(1)}"
    m = re.match(r"^model\.action_processor\.(w1|action_proj_back)$", base)
    if m:
        return f"flow_head.{m.group(1)}"
    return None


def _vision_canon_leaf(leaf: str) -> str | None:
    short = leaf
    for pre in ("attn.", "mlp."):
        if short.startswith(pre):
            short = short[len(pre):]
            break
    roles = {
        "qkv": "qkv", "qkv_weight": "qkv", "qkv_proj": "qkv",
        "proj": "proj", "proj_weight": "proj",
        "fc1": "fc1", "fc1_weight": "fc1", "gate_up": "fc1", "gate_up_proj": "fc1", "linear_fc1": "fc1",
        "fc2": "fc2", "fc2_weight": "fc2", "down": "fc2", "down_proj": "fc2", "linear_fc2": "fc2",
    }
    return roles.get(short)


def canonical_layer_prefix(name: str, model_name: str) -> str | None:
    """Map ``mod_name``, checkpoint weight key, alias or canonical prefix to the model's runtime prefix."""
    base = name[:-len(".weight")] if name.endswith(".weight") else name
    target = _ckpt_base_to_mod_name(base)
    if target is None:
        return None
    is_w05 = model_name in ("wall-oss-0.5", "wall_oss")

    m = re.match(r"^vision\.blocks\.(\d+)\.(.+)$", target)
    if m:
        role = _vision_canon_leaf(m.group(2))
        if role is None:
            return None
        suffix_map = (
            {"qkv": "attn.qkv", "proj": "attn.proj", "fc1": "mlp.gate_up", "fc2": "mlp.down"}
            if is_w05
            else {"qkv": "qkv_weight", "proj": "proj_weight", "fc1": "fc1_weight", "fc2": "fc2_weight"}
        )
        return f"vision.blocks.{m.group(1)}.{suffix_map[role]}"

    m = re.match(r"^vision\.merger\.(fc1|fc2|fc1_weight|fc2_weight)$", target)
    if m:
        fc = m.group(1)[:3]
        return f"vision.merger.{fc}" if is_w05 else f"vision.merger.{fc}_weight"

    m = re.match(r"^(?:prefill_layers|prefill\.layers|prefill_stack\.layers)\.(\d+)\.(.+)$", target)
    is_pre = m is not None
    if m is None:
        m = re.match(r"^(?:action_layers|action\.layers)\.(\d+)\.(.+)$", target)
    if m is None:
        m_head = re.match(r"^(?:action_head|flow_head|action\.flow_head)\.(.+)$", target)
        if not m_head:
            return None
        hleaf = m_head.group(1)
        if hleaf in ("proj_back", "action_proj_back"):
            return "action_head.proj_back" if is_w05 else "action.flow_head.proj_back"
        if hleaf == "w1":
            return "action_head.w1" if is_w05 else "action.flow_head.w1"
        if hleaf in ("w2", "w3") and is_w05:
            return f"action_head.{hleaf}"
        return None

    idx, leaf = m.group(1), m.group(2)
    short = leaf
    for pre_s in ("mixer.", "attn.", "mlp."):
        if short.startswith(pre_s):
            short = short[len(pre_s):]
            break
    if short in ("qkv", "q_proj", "k_proj", "v_proj", "qkv_proj"):
        role = "qkv"
    elif short in ("o", "o_t", "o_proj"):
        role = "o"
    elif short in ("out", "out_proj"):
        role = "out"
    elif short in ("in_qkv", "in_z", "qkv_z", "qkv_zba"):
        role = "qkv_z"
    elif short in ("gate_up", "gate_up_proj"):
        role = "gate_up"
    elif short in ("down", "down_t", "down_proj"):
        role = "down"
    else:
        return None

    if is_w05:
        table = {
            "qkv": "qkv", "o": "o", "gate_up": "mlp.gate_up", "down": "mlp.down",
        }
        suffix = table.get(role)
        if suffix is None:
            return None
        return f"{'prefill' if is_pre else 'action'}.layers.{idx}.{suffix}"

    if is_pre:
        table = {
            "qkv": "qkv", "o": "o", "out": "out", "qkv_z": "qkv_z",
            "gate_up": "gate_up", "down": "down",
        }
    else:
        table = {"qkv": "qkv", "o": "o_t", "gate_up": "gate_up", "down": "down_t"}
    suffix = table.get(role)
    if suffix is None:
        return None
    stem = f"prefill_stack.layers.{idx}" if is_pre else f"action.layers.{idx}"
    return f"{stem}.{suffix}"


def normalize_layer_granularities(
    layer_granularities: dict[str, dict[str, str]] | None,
    model_name: str,
    *,
    model=None,
    raw_map: dict | None = None,
) -> dict[str, dict[str, str]]:
    """Normalize ``layer_granularities`` keys to canonical runtime prefixes (raising on unmappable keys).

    Accepts reference ``mod_name`` keys, checkpoint weight ``ckpt_key`` keys, or canonical runtime
    prefixes. Multiple input keys mapping to the same canonical prefix merge when non-conflicting
    and raise ``ValueError`` on conflicting ``weight``/``activation`` values.
    """
    clean = validate_layer_granularities(layer_granularities or {})
    if not clean:
        return {}

    extra_map: dict[str, str] = {}
    rmap = raw_map
    if rmap is None and model is not None:
        rmap = (
            wall05_weight_mapping(model)
            if model_name in ("wall-oss-0.5", "wall_oss")
            else nano_weight_mapping(model)
        )
    if rmap:
        for param_key, src in rmap.items():
            if not param_key.endswith(".weight") or src is None or not getattr(src, "keys", None):
                continue
            canon = canonical_layer_prefix(param_key[:-len(".weight")], model_name)
            if canon is None:
                continue
            extra_map[param_key] = canon
            for ck in src.keys:
                extra_map.setdefault(ck, canon)

    out: dict[str, dict[str, str]] = {}
    for key, entry in clean.items():
        canon = extra_map.get(key) or canonical_layer_prefix(key, model_name)
        if canon is None:
            raise ValueError(
                f"layer_granularities key {key!r} cannot be mapped to a canonical HiFloat8 runtime prefix "
                f"for model {model_name!r}; expected a quantized Linear module name, its checkpoint weight "
                "key, or a canonical runtime prefix"
            )
        dst = out.setdefault(canon, {})
        for field_name, value in entry.items():
            if field_name in dst and dst[field_name] != value:
                raise ValueError(
                    f"conflicting layer_granularities overrides for canonical prefix {canon!r}: "
                    f"{field_name}={dst[field_name]!r} vs {value!r} (from key {key!r})"
                )
            dst[field_name] = value
    return out


@torch.no_grad()
def _output_rel_loss(y_ref: torch.Tensor, y_hat: torch.Tensor) -> float:
    """Balanced global + per-token relative output MSE (prevents 1 sink token from starving bulk tokens)."""
    dy2 = (y_ref - y_hat).square().sum(dim=-1)
    row_e = y_ref.square().sum(dim=-1).clamp_min(1e-12)
    tot_e = max(float(row_e.sum().item()), 1e-12)
    return 0.5 * (float(dy2.sum().item()) / tot_e) + 0.5 * float((dy2 / row_e).mean().item())


@torch.no_grad()
def _solve_output_mse_act_scale(
    samples: torch.Tensor,
    w32: torch.Tensor,
    w_deq: torch.Tensor,
    act_amax: float,
    *,
    num_steps: int = 24,
) -> torch.Tensor:
    """Select static per-tensor ``act_scale`` minimizing balanced output MSE using HiFloat8's tapered headroom.

    Constrains ``s >= act_amax / HIFLOAT8_MAX`` (zero clipping across all observed calibration tokens)
    while allowing the 3-bit ``[0.125, 8)`` core to align with the bulk token distribution rather than
    underflowing on rare single-token spikes.
    """
    dev = samples.device
    s_min = max(act_amax / 128.0, MIN_SCALE)
    s_amax16 = max(act_amax / hf8_ref.HIFLOAT8_DYN_MAX, MIN_SCALE)
    s_max = max(act_amax / 8.0, s_amax16)
    flat_abs = samples.abs().reshape(-1)
    if flat_abs.numel() > 1_000_000:
        step = max(1, flat_abs.numel() // 1_000_000)
        flat_abs = flat_abs[::step]
    q99 = float(torch.quantile(flat_abs, 0.99).item()) if flat_abs.numel() > 0 else 0.0
    s_lo = max(s_min, min(s_amax16, (q99 / hf8_ref.HIFLOAT8_DYN_MAX) * 0.25 if q99 > 0.0 else s_min))
    if s_max <= s_lo * 1.01:
        cands = [s_amax16]
    else:
        log_lo = float(torch.log(torch.tensor(s_lo)).item())
        log_hi = float(torch.log(torch.tensor(s_max)).item())
        grid = torch.exp(torch.linspace(log_lo, log_hi, num_steps, dtype=torch.float32)).tolist()
        cands = sorted(set(grid + [s_amax16]))

    y_ref = samples @ w32.t()
    w_deq_t = w_deq.t()
    best_err: float | None = None
    best_s = s_amax16
    for sv in cands:
        st = torch.tensor([sv], dtype=torch.float32, device=dev)
        aq, _ = hf8_ref.quantize_values(samples, scale=st, per_tensor=True)
        a_deq = hf8_ref.dequantize(aq, st)
        err = _output_rel_loss(y_ref, a_deq @ w_deq_t)
        if best_err is None or err < best_err:
            best_err = err
            best_s = sv
    return torch.tensor([best_s], dtype=torch.float32, device=dev)


@torch.no_grad()
def solve_layer_quantization(
    w_fp32: torch.Tensor,
    samples_fp32: torch.Tensor | None,
    act_amax: float,
    *,
    weight_granularity: str = "per_tensor",
    act_granularity: str = "per_tensor",
    weight_scale_mode: str = "mse",
) -> dict[str, Any]:
    """Shared pure HiFloat8 quantization solve used by ``solve_layer`` and SwiGLU candidate gating.

    Returns ``weight_q``, ``weight_scale``, ``act_scale`` (``None`` for ``per_token`` activation),
    ``w_deq``, ``a_deq`` (``None`` without samples), ``weight_sqnr_db`` and ``act_sqnr_db``.
    """
    w32 = w_fp32.detach().to(torch.float32)
    if weight_scale_mode == "mse":
        w_q, w_scale = hf8_ref.quantize_weight(w32, mode="mse", granularity=weight_granularity)
        w_scale = w_scale.to(device=w32.device, dtype=torch.float32)
        w_q = w_q.to(device=w32.device)
    elif weight_scale_mode == "amax":
        w_scale = direct_convert_scale(w32, granularity=weight_granularity, dim=0)
        w_q, _ = hf8_ref.quantize_values(w32, scale=w_scale, per_tensor=(weight_granularity == "per_tensor"))
    else:
        raise ValueError(f"unknown weight_scale_mode {weight_scale_mode!r}; expected 'amax' or 'mse'")
    w_deq = hf8_ref.dequantize(w_q, w_scale)
    w_sqnr = compute_sqnr_db(w32, w_deq)

    a_scale: torch.Tensor | None = None
    a_deq: torch.Tensor | None = None
    a_sqnr: float | None = None
    if act_granularity == "per_tensor":
        act_val = max(act_amax / hf8_ref.HIFLOAT8_DYN_MAX, MIN_SCALE) if act_amax > 0 else 1.0
        a_scale = torch.tensor([act_val], dtype=torch.float32, device=w32.device)
        if samples_fp32 is not None and samples_fp32.numel() > 0:
            if weight_scale_mode == "mse" and act_amax > 0.0:
                a_scale = _solve_output_mse_act_scale(samples_fp32, w32, w_deq, act_amax)
            aq, _ = hf8_ref.quantize_values(samples_fp32, scale=a_scale, per_tensor=True)
            a_deq = hf8_ref.dequantize(aq, a_scale)
            a_sqnr = compute_sqnr_db(samples_fp32, a_deq)
    elif act_granularity == "per_token":
        if samples_fp32 is not None and samples_fp32.numel() > 0:
            aq, as_tok = hf8_ref.quantize_values(samples_fp32, scale=None, per_tensor=False)
            a_deq = hf8_ref.dequantize(aq, as_tok)
            a_sqnr = compute_sqnr_db(samples_fp32, a_deq)
    else:
        raise ValueError(f"unknown act_granularity {act_granularity!r}; expected 'per_tensor' or 'per_token'")

    return {
        "weight_q": w_q,
        "weight_scale": w_scale,
        "act_scale": a_scale,
        "w_deq": w_deq,
        "a_deq": a_deq,
        "weight_sqnr_db": w_sqnr,
        "act_sqnr_db": a_sqnr,
    }


@torch.no_grad()
def compute_swiglu_balance_scales(
    down_weight: torch.Tensor,
    act_chan_amax: torch.Tensor,
    *,
    crest_threshold: float = 16.0,
    min_act_amax: float = 0.0,
    alpha: float = 0.75,
    max_w_growth: float = 1.25,
    max_scale: float = 32.0,
) -> torch.Tensor | None:
    """Compute bounded per-channel scales ``s >= 1`` for algebraic ``(up_proj / s, down_proj * s)`` balance."""
    ch = act_chan_amax.detach().to(device=down_weight.device, dtype=torch.float32)
    nz = ch[ch > 0.0]
    if nz.numel() < 16:
        return None
    a_max, a_med = float(ch.amax().item()), float(nz.median().item())
    if a_max <= min_act_amax or a_max / max(a_med, 1e-12) <= crest_threshold:
        return None
    a_target = max(float(torch.quantile(nz, 0.95).item()) * 1.5, a_med * 4.0, 1e-12)
    w_col = down_weight.detach().to(torch.float32).abs().amax(dim=0).clamp_min(1e-12)
    w_amax = max(float(down_weight.detach().to(torch.float32).abs().amax().item()), 1e-12)
    s_cap = ((max_w_growth * w_amax) / w_col).clamp(min=1.0, max=max_scale)
    s = torch.where(ch > 0.0, torch.minimum((ch / a_target).clamp_min(1.0).pow(alpha), s_cap), torch.ones_like(ch))
    return s if float(s.max().item()) > 1.05 else None


@torch.no_grad()
def apply_swiglu_balancing(
    modules: dict[str, torch.nn.Module],
    stats: dict[str, Any],
    *,
    crest_threshold: float = 16.0,
    min_act_amax: float = 0.0,
    min_weight_sqnr_db: float = 30.8,
    weight_scale_mode: str = "mse",
    granularity: str = "per_tensor",
    act_quant: str = "static_per_tensor",
    layer_granularities: dict[str, dict[str, str]] | None = None,
    ckpt_keys: dict[str, str] | None = None,
    model_name: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Apply exact algebraic ``(up_proj / s, down_proj * s)`` balancing on verified high-crest SwiGLU hotspots.

    Candidate weight and activation quantization mirrors ``solve_layer`` (same ``weight_scale_mode``,
    per-layer ``w_gran``/``a_gran``, BF16-rounded candidate weights, and BF16-rounded scaled samples).
    """
    overrides: dict[str, dict[str, Any]] = {}
    act_gran_default = "per_tensor" if act_quant in ("static", "static_per_tensor") else "per_token"
    ov_src: dict[str, dict[str, str]] = dict(layer_granularities or {})
    if ov_src and model_name:
        ov_src = normalize_layer_granularities(ov_src, model_name)

    for down_name, down_mod in modules.items():
        if not down_name.endswith(".mlp.down"):
            continue
        gu_name = f"{down_name[:-5]}.gate_up"
        gu_mod, st_dn = modules.get(gu_name), stats.get(down_name)
        if gu_mod is None or st_dn is None or st_dn.act_chan_amax is None:
            continue
        inter = down_mod.weight.shape[1]
        if gu_mod.weight.shape[0] != 2 * inter:
            continue

        ov: dict[str, str] = ov_src.get(down_name) or {}
        if not ov and ckpt_keys and down_name in ckpt_keys:
            ov = ov_src.get(ckpt_keys[down_name]) or {}
        if not ov and model_name:
            canon = canonical_layer_prefix(down_name, model_name)
            if canon:
                ov = ov_src.get(canon) or {}
        w_gran = ov.get("weight", granularity)
        a_gran = ov.get("activation", act_gran_default)

        w_orig = down_mod.weight.data.detach().to(torch.float32)
        raw_s = st_dn.stacked_samples()
        s_dev: torch.Tensor | None = None
        if raw_s is not None and raw_s.numel() > 0:
            x_orig = raw_s.to(device=w_orig.device, dtype=torch.float32)
            base_q = solve_layer_quantization(
                w_orig,
                x_orig,
                st_dn.act_amax,
                weight_granularity=w_gran,
                act_granularity=a_gran,
                weight_scale_mode=weight_scale_mode,
            )
            y_ref = x_orig @ w_orig.t()
            loss_before = _output_rel_loss(y_ref, base_q["a_deq"] @ base_q["w_deq"].t())

            best_loss = loss_before * 0.99
            for mwg in (1.10, 1.50, 2.20):
                s_cand = compute_swiglu_balance_scales(
                    down_mod.weight.data,
                    st_dn.act_chan_amax,
                    crest_threshold=crest_threshold,
                    min_act_amax=min_act_amax,
                    max_w_growth=mwg,
                )
                if s_cand is None:
                    continue
                s_cpu = s_cand.detach().cpu()
                w_cand_bf16 = (w_orig * s_cand.to(w_orig.device)[None, :]).to(dtype=down_mod.weight.dtype)
                w32_cand = w_cand_bf16.to(torch.float32)
                # Match the BF16-rounded scaled samples written back to st.samples below.
                x_cand_cpu = (raw_s.to(torch.float32) / s_cpu[None, :]).to(raw_s.dtype)
                x_cand = x_cand_cpu.to(device=w_orig.device, dtype=torch.float32)
                bal_amax = float((st_dn.act_chan_amax / s_cpu).amax().item())
                cand_q = solve_layer_quantization(
                    w32_cand,
                    x_cand,
                    bal_amax,
                    weight_granularity=w_gran,
                    act_granularity=a_gran,
                    weight_scale_mode=weight_scale_mode,
                )
                if float(cand_q["weight_sqnr_db"]) < min_weight_sqnr_db:
                    continue
                loss_after = _output_rel_loss(y_ref, cand_q["a_deq"] @ cand_q["w_deq"].t())
                if loss_after < best_loss:
                    best_loss = loss_after
                    s_dev = s_cand
            if s_dev is None:
                continue
        else:
            s_dev = compute_swiglu_balance_scales(
                down_mod.weight.data,
                st_dn.act_chan_amax,
                crest_threshold=crest_threshold,
                min_act_amax=min_act_amax,
            )
            if s_dev is None:
                continue
        w_bal = w_orig * s_dev[None, :]

        s_cpu = s_dev.detach().cpu()
        med_b = max(float(st_dn.act_chan_amax[st_dn.act_chan_amax > 0].median().item()), 1e-12)
        crest_before = float(st_dn.act_chan_amax.amax().item() / med_b)
        st_dn.act_chan_amax = st_dn.act_chan_amax / s_cpu
        st_dn.act_amax = float(st_dn.act_chan_amax.amax().item())
        if st_dn.samples:
            st_dn.samples = [(smp.to(torch.float32) / s_cpu[None, :]).to(smp.dtype) for smp in st_dn.samples]
        med_a = max(float(st_dn.act_chan_amax[st_dn.act_chan_amax > 0].median().item()), 1e-12)
        crest_after = float(st_dn.act_chan_amax.amax().item() / med_a)

        gu_w = gu_mod.weight.data.detach().to(torch.float32).clone()
        gu_w[inter:] = gu_w[inter:] / s_dev[:, None]
        dn_w = w_bal.to(dtype=down_mod.weight.dtype)
        overrides[gu_name] = {
            "weight": gu_w.to(dtype=gu_mod.weight.dtype),
            "swiglu_role": "gate_up",
            "swiglu_scale": s_dev,
            "crest_before": crest_before,
            "crest_after": crest_after,
        }
        overrides[down_name] = {
            "weight": dn_w,
            "swiglu_role": "down",
            "swiglu_scale": s_dev,
            "crest_before": crest_before,
            "crest_after": crest_after,
        }
    return overrides


def build_quantization_config_v1(
    *,
    calibration_method: str,
    granularity: str,
    act_quant: str,
    quantize_attention: bool,
    quantize_gdn: bool,
    quantize_alpha_beta: bool,
    quantize_action_head: bool,
    quantized_keys: list[str],
    layer_granularities: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Build schema_version=1 ``quantization_config.json`` payload."""
    groups = {
        "vision": "hifloat8",
        "prefill": "hifloat8",
        "action": "hifloat8",
        "action_head": "hifloat8" if quantize_action_head else "bf16",
    }
    return {
        "schema_version": 1,
        "quant_method": "hifloat8",
        "calibration_method": calibration_method,
        "granularity": granularity,
        "act_quant": act_quant,
        "weight_scale_mode": "per_channel" if granularity == "per_channel" else "per_tensor",
        "quantize_attention": bool(quantize_attention),
        "quantize_gdn": bool(quantize_gdn),
        "quantize_alpha_beta": bool(quantize_alpha_beta),
        "quantize_action_head": bool(quantize_action_head),
        "groups": groups,
        "layer_granularities": dict(layer_granularities or {}),
        "quantized_keys": list(quantized_keys),
    }


def _copy_checkpoint_metadata(src_dir: Path, dst_dir: Path) -> None:
    """Copy non-safetensors metadata (configs, tokenizers, normalizers) to ``dst_dir``."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.name.endswith(".safetensors") or item.name == "model.safetensors.index.json":
            continue
        if item.name in (QUANT_CONFIG_FILE, "swiglu_rescales.json"):
            continue
        target = dst_dir / item.name
        if item.is_file():
            shutil.copy2(item, target)
        elif item.is_dir() and item.name in ("assets", "training_contract"):
            shutil.copytree(item, target, dirs_exist_ok=True)


def calibrate_and_export(
    *,
    model_name: str,
    checkpoint: Path,
    output_dir: Path | None,
    requests: list[dict[str, Any]],
    device_str: str,
    method: str = "direct_convert",
    granularity: str = "per_tensor",
    act_quant: str = "static_per_tensor",
    quantize_attention: bool = True,
    quantize_gdn: bool = False,
    quantize_alpha_beta: bool = False,
    quantize_action_head: bool = False,
    layer_granularities: dict[str, dict[str, str]] | None = None,
    max_tokens: int = 2048,
    weight_scale_mode: str = "mse",
    swiglu_rescale: bool = True,
    swiglu_crest_threshold: float = 16.0,
    export_weights: bool = True,
    summary_json: Path | None = None,
) -> dict[str, Any]:
    """Run direct calibration + optional SwiGLU balancing and export schema v1 checkpoint."""
    if quantize_gdn:
        raise ValueError(
            "quantize_gdn=True is not supported: NPU HiFloat8 serving requires quantize_gdn=False "
            "(BF16 GDN recurrence) and calibration does not simulate GDN recurrence quantization"
        )

    act_gran = "per_tensor" if act_quant in ("static", "static_per_tensor") else "per_token"
    ov_map = normalize_layer_granularities(layer_granularities or {}, model_name)
    for layer_key, ov in ov_map.items():
        a_ov = ov.get("activation")
        if a_ov is None:
            continue
        if act_gran == "per_tensor" and a_ov != "per_tensor":
            raise ValueError(
                f"layer_granularities[{layer_key!r}] activation={a_ov!r} is incompatible with global static "
                f"act_quant={act_quant!r}; static act_quant requires activation='per_tensor' (set "
                "act_quant='dynamic_per_token' to use per_token activation overrides)"
            )
        if act_gran == "per_token" and a_ov != "per_token":
            raise ValueError(
                f"layer_granularities[{layer_key!r}] activation={a_ov!r} is incompatible with global dynamic "
                f"act_quant={act_quant!r}; dynamic act_quant requires activation='per_token' (use static "
                "act_quant for per_tensor activation overrides)"
            )

    plat = resolve_platform(device_str)
    device = torch.device(plat.device)
    table = ops.registry.build_table(plat, reference_only=True)
    model_cls = get_model_class(model_name)

    with ops.use_ops(table):
        model = model_cls.from_checkpoint(
            checkpoint,
            device=plat.device,
            ops=table,
            numerics="reference",
            processing={"noise_seed": 20261116},
        )
    input_proc = model.input_processor()
    try:
        modules, ckpt_keys = collect_linear_targets(
            model,
            model_name,
            quantize_alpha_beta=quantize_alpha_beta,
            quantize_action_head=quantize_action_head,
        )
        calibrator = VlaDirectCalibrator(max_tokens=max_tokens)
        calibrator.attach(modules)
        for req in requests:
            run_reference_stages(model, input_proc, req, device=device)
        calibrator.detach()
        swiglu_overrides = (
            apply_swiglu_balancing(
                modules,
                calibrator.stats,
                crest_threshold=swiglu_crest_threshold,
                weight_scale_mode=weight_scale_mode,
                granularity=granularity,
                act_quant=act_quant,
                layer_granularities=ov_map,
                ckpt_keys=ckpt_keys,
                model_name=model_name,
            )
            if swiglu_rescale
            else {}
        )
    finally:
        close = getattr(input_proc, "close", None)
        if close is not None:
            close()

    solved: dict[str, dict[str, Any]] = {}
    swiglu_rescales: dict[str, dict[str, Any]] = {}
    bias_rescales: dict[str, torch.Tensor] = {}
    report_layers: list[dict[str, Any]] = []
    for mod_name, mod in modules.items():
        ckpt_key = ckpt_keys[mod_name]
        ov_sw = swiglu_overrides.get(mod_name)
        w_target = ov_sw["weight"] if ov_sw is not None else mod.weight.data
        mod_canon = canonical_layer_prefix(mod_name, model_name)
        ov = (ov_map.get(mod_canon) if mod_canon is not None else None) or {}
        w_gran = ov.get("weight", granularity)
        a_gran = ov.get("activation", act_gran)
        res = calibrator.solve_layer(
            mod_name,
            w_target,
            weight_granularity=w_gran,
            act_granularity=a_gran,
            weight_scale_mode=weight_scale_mode,
        )
        if ov_sw is not None:
            s_cpu = ov_sw["swiglu_scale"].detach().cpu()
            swiglu_rescales[ckpt_key] = {
                "role": ov_sw["swiglu_role"],
                "scale": [float(v) for v in s_cpu.tolist()],
            }
            if ov_sw["swiglu_role"] == "gate_up" and ckpt_key.endswith(".weight"):
                bias_rescales[f"{ckpt_key[:-7]}.bias"] = s_cpu
        solved[ckpt_key] = {
            "module_name": mod_name,
            "stage": classify_stage(mod_name),
            **res,
        }
        report_layers.append({
            "module_name": mod_name,
            "ckpt_key": ckpt_key,
            "stage": classify_stage(mod_name),
            "shape": list(mod.weight.shape),
            "weight_granularity": w_gran,
            "act_granularity": a_gran,
            "weight_scale_mean": float(res["weight_scale"].mean().item()),
            "act_scale": (float(res["act_scale"].mean().item()) if res.get("act_scale") is not None else None),
            "weight_sqnr_db": res["weight_sqnr_db"],
            "act_sqnr_db": res["act_sqnr_db"],
            "act_amax": res["act_amax"],
            "total_tokens": res["total_tokens"],
            "swiglu_rescaled": ov_sw is not None,
            "crest_before": ov_sw.get("crest_before") if ov_sw else None,
            "crest_after": ov_sw.get("crest_after") if ov_sw else None,
        })

    q_cfg = build_quantization_config_v1(
        calibration_method=method,
        granularity=granularity,
        act_quant="static_per_tensor" if act_gran == "per_tensor" else "dynamic_per_token",
        quantize_attention=quantize_attention,
        quantize_gdn=quantize_gdn,
        quantize_alpha_beta=quantize_alpha_beta,
        quantize_action_head=quantize_action_head,
        quantized_keys=sorted(solved.keys()),
        layer_granularities=ov_map,
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        _copy_checkpoint_metadata(checkpoint, output_dir)
        (output_dir / QUANT_CONFIG_FILE).write_text(json.dumps(q_cfg, indent=2), encoding="utf-8")
        rescale_path = output_dir / "swiglu_rescales.json"
        if swiglu_rescales:
            rescale_path.write_text(json.dumps(swiglu_rescales), encoding="utf-8")
        elif rescale_path.exists():
            rescale_path.unlink()
        if export_weights:
            src_ckpt = SafetensorsCheckpoint(checkpoint)
            tensors_out: dict[str, torch.Tensor] = {}
            for key in src_ckpt.keys():
                if key in solved:
                    entry = solved[key]
                    tensors_out[f"{key}.weight_q"] = entry["weight_q"].detach().cpu().contiguous()
                    tensors_out[f"{key}.weight_scale"] = entry["weight_scale"].detach().cpu().contiguous()
                    if act_gran == "per_tensor" and entry.get("act_scale") is not None:
                        tensors_out[f"{key}.act_scale"] = entry["act_scale"].detach().cpu().contiguous()
                elif key in bias_rescales:
                    raw_b = src_ckpt.get(key)
                    s_cpu = bias_rescales[key]
                    unpad = raw_b.shape[0] // 2
                    b32 = raw_b.to(torch.float32).clone()
                    b32[unpad:] = b32[unpad:] / s_cpu[:unpad].to(dtype=torch.float32)
                    tensors_out[key] = b32.to(raw_b.dtype).contiguous()
                else:
                    tensors_out[key] = src_ckpt.get(key)
            save_file(tensors_out, str(output_dir / "model.safetensors"))

    summary = {
        "model": model_name,
        "checkpoint": str(checkpoint),
        "calibration_method": method,
        "granularity": granularity,
        "act_quant": q_cfg["act_quant"],
        "num_calib_requests": len(requests),
        "num_quantized_layers": len(report_layers),
        "num_swiglu_rescaled_layers": len(swiglu_rescales),
        "quantization_config": q_cfg,
        "layers": report_layers,
    }
    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["wall-oss-0.5", "wall-oss-1.0-nano"])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--method", default="direct_convert", choices=["direct_convert"])
    parser.add_argument("--requests", nargs="+", required=True, help=".msgpack file(s) or directory")
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--device", default="npu")
    parser.add_argument("--granularity", default="per_tensor", choices=["per_tensor", "per_channel"])
    parser.add_argument("--act-quant", default="static_per_tensor",
                        choices=["static", "static_per_tensor", "dynamic", "dynamic_per_token"])
    parser.add_argument("--quantize-attention", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--quantize-gdn", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--quantize-alpha-beta", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--quantize-action-head", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--layer-granularities",
        default=None,
        help=(
            "JSON dict (or path to JSON) of per-layer weight/activation overrides; keys may be mod_name, "
            "checkpoint weight key or canonical runtime prefix. activation overrides must match the "
            "static/dynamic mode of --act-quant"
        ),
    )
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--weight-scale-mode", default="mse", choices=["amax", "mse"])
    parser.add_argument("--swiglu-rescale", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--swiglu-crest-threshold", type=float, default=16.0)
    parser.add_argument("--no-export-weights", action="store_true", help="Write quantization_config.json & report only")
    parser.add_argument("--summary-json", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.quantize_gdn:
        parser.error("--quantize-gdn is not supported on NPU HiFloat8; keep --no-quantize-gdn (default)")

    layer_ov = None
    if args.layer_granularities:
        p = Path(args.layer_granularities)
        layer_ov = json.loads(p.read_text(encoding="utf-8") if p.is_file() else args.layer_granularities)

    reqs = load_calib_requests(args.requests, max_requests=args.num_samples)
    summary = calibrate_and_export(
        model_name=args.model,
        checkpoint=args.checkpoint,
        output_dir=args.output,
        requests=reqs,
        device_str=args.device,
        method=args.method,
        granularity=args.granularity,
        act_quant=args.act_quant,
        quantize_attention=args.quantize_attention,
        quantize_gdn=args.quantize_gdn,
        quantize_alpha_beta=args.quantize_alpha_beta,
        quantize_action_head=args.quantize_action_head,
        layer_granularities=layer_ov,
        max_tokens=args.max_tokens,
        weight_scale_mode=args.weight_scale_mode,
        swiglu_rescale=args.swiglu_rescale,
        swiglu_crest_threshold=args.swiglu_crest_threshold,
        export_weights=not args.no_export_weights,
        summary_json=args.summary_json,
    )
    w_sqnrs = [row["weight_sqnr_db"] for row in summary["layers"] if row["weight_sqnr_db"] is not None]
    a_sqnrs = [row["act_sqnr_db"] for row in summary["layers"] if row["act_sqnr_db"] is not None]
    print(
        f"[{args.model} | {args.method}] layers={summary['num_quantized_layers']} "
        f"mean_W_SQNR={sum(w_sqnrs) / max(1, len(w_sqnrs)):.2f} dB "
        f"mean_A_SQNR={sum(a_sqnrs) / max(1, len(a_sqnrs)):.2f} dB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
