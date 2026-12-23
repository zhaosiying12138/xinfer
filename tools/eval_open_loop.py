"""Evaluate open-loop action prediction error on LIBERO / request datasets.

Computes overall and per-action-dimension MAE, RMSE, relative L2, cosine similarity,
and max absolute diff against BF16 reference predictions (and optional ground-truth
trajectories from ``manifest.jsonl``) across Direct HiFloat8, Final HiFloat8 (MSE + SwiGLU Balance),
and MXFP8 on ``wall-oss-0.5`` and ``wall-oss-1.0-nano``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from xinfer import Policy, ops  # noqa: E402
from xinfer.frontend.protocol import read_requests  # noqa: E402
from xinfer.loader import SafetensorsCheckpoint  # noqa: E402
from xinfer.models.layers.basic import Linear  # noqa: E402
from xinfer.models.layers.quantization.hifloat8 import (  # noqa: E402
    ALLOWED_HIFLOAT8_OPTIONS,
    act_granularity_str,
    granularity_candidates,
    load_quantization_config,
    lookup_layer_override,
    normalize_act_quant,
)
from xinfer.models.registry import get_model_class  # noqa: E402
from xinfer.models.wall_oss_0_5.model import weight_mapping as wall05_weight_mapping  # noqa: E402
from xinfer.models.wall_oss_1_0_nano.model import weight_mapping as nano_weight_mapping  # noqa: E402
from xinfer.ops.reference import hifloat8 as hf8_ref  # noqa: E402
from xinfer.platforms import resolve_platform  # noqa: E402


DOF_14_NAMES: tuple[str, ...] = (
    "left_x", "left_y", "left_z", "left_roll", "left_pitch", "left_yaw", "left_gripper",
    "right_x", "right_y", "right_z", "right_roll", "right_pitch", "right_yaw", "right_gripper",
)
DOF_14_GROUPS: tuple[str, ...] = (
    "left_pos", "left_pos", "left_pos", "left_rot", "left_rot", "left_rot", "left_grip",
    "right_pos", "right_pos", "right_pos", "right_rot", "right_rot", "right_rot", "right_grip",
)

DEFAULT_NOISE_SEED = 20261116
FIXED_NOISE_SCHEME = "fixed_per_request_v1"
BF16_CACHE_FORMAT_VERSION = 2

# Quantization-specific model options that must never leak into the BF16 reference baseline.
_QUANT_ONLY_MODEL_KEYS = frozenset(ALLOWED_HIFLOAT8_OPTIONS) | frozenset({
    "quantization",
    "quantization_config",
    "quantized_keys",
    "groups",
})


def _is_quant_option_key(key: str) -> bool:
    if key in _QUANT_ONLY_MODEL_KEYS:
        return True
    low = str(key).lower()
    return any(tok in low for tok in ("quant", "mxfp8", "hifloat8", "hf8", "swiglu"))


def _json_native(value: Any) -> Any:
    """Normalize ``value`` to plain JSON-native containers/scalars for exact metadata comparison."""
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def _baseline_model_options(extra_opts: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep only common non-quantization baseline options and merge default ``noise_seed`` in ``processing``."""
    src = dict(extra_opts or {})
    base: dict[str, Any] = {}
    for key, val in src.items():
        if key in ("processing", "numerics") or _is_quant_option_key(str(key)):
            continue
        base[key] = val
    raw_proc = src.get("processing")
    proc = dict(raw_proc) if isinstance(raw_proc, Mapping) else {}
    proc.setdefault("noise_seed", DEFAULT_NOISE_SEED)
    base["processing"] = proc
    return _json_native(base)


def _fixed_initial_noise(
    reference: torch.Tensor | tuple[int, ...],
    index: int,
    seed: int = DEFAULT_NOISE_SEED,
) -> torch.Tensor:
    """Fixed per-request initial noise independent of processor generator consumption during warmup."""
    shape = tuple(reference.shape) if torch.is_tensor(reference) else tuple(reference)
    dtype = reference.dtype if (torch.is_tensor(reference) and torch.is_floating_point(reference)) else torch.float32
    gen = torch.Generator().manual_seed(int(seed) + int(index))
    return torch.randn(shape, generator=gen, dtype=dtype)


def compute_open_loop_metrics(
    preds: list[np.ndarray] | np.ndarray,
    refs: list[np.ndarray] | np.ndarray,
    *,
    eps: float = 1e-12,
    wrap_euler_14: bool = False,
) -> dict[str, Any]:
    """Compute overall & per-action-dimension error metrics of ``preds`` vs ``refs``.

    Inputs can be a list of ``[H, D]`` (or ``[B, H, D]``) arrays or a stacked ``[N, H, D]`` array.
    """
    p_arr = np.stack([np.asarray(x, dtype=np.float64).reshape(-1, np.asarray(x).shape[-1]) for x in preds], axis=0)
    r_arr = np.stack([np.asarray(x, dtype=np.float64).reshape(-1, np.asarray(x).shape[-1]) for x in refs], axis=0)
    if p_arr.shape != r_arr.shape:
        raise ValueError(f"shape mismatch between preds {p_arr.shape} and refs {r_arr.shape}")

    diff = p_arr - r_arr
    if wrap_euler_14 and p_arr.shape[-1] == 14:
        euler_dims = (3, 4, 5, 10, 11, 12)
        diff[..., euler_dims] = (diff[..., euler_dims] + np.pi) % (2.0 * np.pi) - np.pi
        p_arr = r_arr + diff
    abs_diff = np.abs(diff)
    sq_diff = diff * diff

    mae = float(abs_diff.mean())
    rmse = float(np.sqrt(sq_diff.mean()))
    max_abs = float(abs_diff.max())
    r_norm = float(np.linalg.norm(r_arr.ravel()))
    p_norm = float(np.linalg.norm(p_arr.ravel()))
    rel_l2 = float(np.linalg.norm(diff.ravel()) / max(r_norm, eps))
    denom = max(p_norm * r_norm, eps)
    cosine_sim = float(np.dot(p_arr.ravel(), r_arr.ravel()) / denom) if (p_norm > 0 and r_norm > 0) else 1.0

    # Per-action-dimension metrics over all requests & horizon steps
    d = p_arr.shape[-1]
    per_dim: list[dict[str, float | int]] = []
    for j in range(d):
        dj = diff[..., j]
        rj = r_arr[..., j]
        pj = p_arr[..., j]
        r_j_norm = float(np.linalg.norm(rj.ravel()))
        p_j_norm = float(np.linalg.norm(pj.ravel()))
        cos_j = (
            float(np.dot(pj.ravel(), rj.ravel()) / max(p_j_norm * r_j_norm, eps))
            if (p_j_norm > 1e-12 and r_j_norm > 1e-12)
            else 1.0
        )
        per_dim.append({
            "dim": j,
            "dof_name": DOF_14_NAMES[j] if d == 14 else f"dim_{j}",
            "dof_group": DOF_14_GROUPS[j] if d == 14 else "other",
            "mae": float(np.abs(dj).mean()),
            "rmse": float(np.sqrt((dj * dj).mean())),
            "rel_l2": float(np.linalg.norm(dj.ravel()) / max(r_j_norm, eps)) if r_j_norm > 1e-12 else 0.0,
            "max_abs_diff": float(np.abs(dj).max()),
            "cosine_sim": cos_j,
            "ref_rms": float(np.sqrt((rj * rj).mean())),
        })

    # Per-horizon-step metrics across requests & action dims
    h = p_arr.shape[1]
    per_horizon: list[dict[str, float | int]] = []
    for t in range(h):
        dt = diff[:, t, :]
        rt = r_arr[:, t, :]
        rt_norm = float(np.linalg.norm(rt.ravel()))
        per_horizon.append({
            "step": t,
            "mae": float(np.abs(dt).mean()),
            "rmse": float(np.sqrt((dt * dt).mean())),
            "rel_l2": float(np.linalg.norm(dt.ravel()) / max(rt_norm, eps)) if rt_norm > 1e-12 else 0.0,
            "max_abs_diff": float(np.abs(dt).max()),
        })

    return {
        "num_requests": int(p_arr.shape[0]),
        "horizon": int(h),
        "action_dim": int(d),
        "mae": mae,
        "rmse": rmse,
        "rel_l2": rel_l2,
        "cosine_sim": cosine_sim,
        "max_abs_diff": max_abs,
        "per_dim": per_dim,
        "per_horizon": per_horizon,
    }


def load_eval_dataset(
    path: Path,
    *,
    kind: str = "flow",
    max_requests: int = 40,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load requests & optional manifest entries from a LIBERO subset directory or msgpack file."""
    if path.is_file():
        reqs = list(read_requests(path))[:max_requests]
        metas = [{"id": f"req_{i:03d}", "file": path.name} for i in range(len(reqs))]
        return reqs, metas

    manifest = path / "manifest.jsonl"
    if manifest.is_file():
        reqs: list[dict[str, Any]] = []
        metas: list[dict[str, Any]] = []
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            if kind != "all" and entry.get("kind") != kind:
                continue
            req_path = path / entry["file"]
            loaded = list(read_requests(req_path))
            if loaded:
                reqs.append(loaded[0])
                metas.append(entry)
            if len(reqs) >= max_requests:
                break
        if reqs:
            return reqs, metas

    sub = path / kind if (kind != "all" and (path / kind).is_dir()) else path
    reqs = []
    metas = []
    for mp in sorted(sub.rglob("*.msgpack")):
        for r in read_requests(mp):
            reqs.append(r)
            metas.append({"id": mp.stem, "file": str(mp.relative_to(path))})
            if len(reqs) >= max_requests:
                return reqs, metas
    if not reqs:
        raise ValueError(f"no evaluation requests found under {path}")
    return reqs, metas


def _extract_action_array(response: dict[str, Any]) -> np.ndarray:
    for key in ("action_pred", "predict_action", "predict_action_norm", "action"):
        if key in response:
            arr = np.asarray(response[key], dtype=np.float32)
            # WallOSS05 prepends the current state row at index 0 -> [H + 1, 14]
            if key == "action_pred" and arr.ndim == 2 and arr.shape[0] in (17, 33):
                return arr[1:]
            return arr
    for k, v in response.items():
        arr = np.asarray(v)
        if arr.dtype.kind == "f" and arr.ndim >= 2:
            return arr.astype(np.float32)
    raise KeyError(f"no float action array in response keys {sorted(response.keys())}")


def _extract_continuous_array(response: dict[str, Any]) -> np.ndarray | None:
    if "predict_action_norm" in response:
        arr = np.asarray(response["predict_action_norm"], dtype=np.float32)
        return arr[0] if arr.ndim == 3 else arr
    if "predict_relative_chunk" in response:
        arr = np.asarray(response["predict_relative_chunk"], dtype=np.float32)
        return arr[1:] if arr.ndim == 2 and arr.shape[0] > 1 else arr
    return None


def _run_policy_eval(
    model_name: str,
    checkpoint: Path,
    requests: list[dict[str, Any]],
    *,
    device: str,
    quantization: str | None,
    model_options: dict[str, Any] | None = None,
    numerics: str | None = None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"device": device}
    if model_options:
        kwargs.update(model_options)
    if quantization is not None:
        kwargs["quantization"] = quantization
    if numerics is not None:
        kwargs["numerics"] = numerics
    proc = dict(kwargs.get("processing") or {})
    proc.setdefault("noise_seed", DEFAULT_NOISE_SEED)
    kwargs["processing"] = proc
    raw_seed = proc.get("noise_seed")
    eff_noise_seed = int(raw_seed) if raw_seed is not None else DEFAULT_NOISE_SEED

    policy = Policy(model_name, str(checkpoint), **kwargs)
    try:
        slow_fallbacks = ops.warn_slow_fallbacks(
            model_name, policy.op_table, policy.capabilities.stage_ops, policy.platform.device
        )
        policy.warmup(requests[: min(2, len(requests))])
        warm_stats = policy.engine.cudagraph_stats() if hasattr(policy.engine, "cudagraph_stats") else {}
        warm_caps = {s: int(c.get("captures", 0)) for s, c in (warm_stats or {}).items()}
        outputs: list[np.ndarray] = []
        cont_outputs: list[np.ndarray] = []
        for i, req in enumerate(requests):
            prepared = policy.prepare(req)
            ref_noise = prepared.tensors.get("noise")
            if torch.is_tensor(ref_noise):
                prepared.tensors["noise"] = _fixed_initial_noise(ref_noise, i, eff_noise_seed)
            raw = policy.run_prepared(prepared)
            resp = policy.finish(raw, prepared)
            outputs.append(_extract_action_array(resp))
            cont = _extract_continuous_array(resp)
            if cont is not None:
                cont_outputs.append(cont)
        after_stats = policy.engine.cudagraph_stats() if hasattr(policy.engine, "cudagraph_stats") else {}
        after_caps = {s: int(c.get("captures", 0)) for s, c in (after_stats or {}).items()}
        captures_after_warmup = sum(after_caps.get(s, 0) - warm_caps.get(s, 0) for s in after_caps)
        return {
            "actions": outputs,
            "continuous_actions": cont_outputs if len(cont_outputs) == len(outputs) else None,
            "slow_fallbacks": list(slow_fallbacks),
            "captures_after_warmup": int(captures_after_warmup),
        }
    finally:
        policy.close()


class _SimHandles(list):
    """List-compatible ``(quant_obj, orig_apply)`` handles with full attribute restoration."""

    def __init__(self) -> None:
        super().__init__()
        self._apply_restore: list[tuple[Any, bool, Any]] = []
        self._attr_restore: list[tuple[Any, str, Any]] = []
        self._restored = False

    def track_apply(self, q_obj: Any, orig_apply: Any) -> None:
        q_dict = getattr(q_obj, "__dict__", {})
        self._apply_restore.append((q_obj, "apply" in q_dict, q_dict.get("apply")))
        self.append((q_obj, orig_apply))

    def track_attr(self, obj: Any, name: str, orig_val: Any) -> None:
        self._attr_restore.append((obj, name, orig_val))

    def restore_all(self) -> None:
        if self._restored:
            return
        self._restored = True
        for obj, name, orig_val in reversed(self._attr_restore):
            setattr(obj, name, orig_val)
        for q_obj, had_own, own_val in reversed(self._apply_restore):
            if had_own:
                q_obj.__dict__["apply"] = own_val
            elif isinstance(getattr(q_obj, "__dict__", None), dict):
                q_obj.__dict__.pop("apply", None)


def _resolve_calibrated_sim_settings(
    quant_cfg: Mapping[str, Any] | None,
    *,
    quantize_attention: bool | None = None,
    quantize_gdn: bool | None = None,
    quantize_alpha_beta: bool | None = None,
    quantize_action_head: bool | None = None,
    granularity: str | None = None,
    act_quant: str | None = None,
    act_granularity: str | None = None,
) -> dict[str, Any]:
    qc = dict(quant_cfg or {})
    eff_gran = granularity if granularity is not None else qc.get("granularity", "per_tensor")
    if eff_gran not in ("per_tensor", "per_channel"):
        raise ValueError(f"unknown hifloat8 granularity {eff_gran!r}; expected 'per_tensor' or 'per_channel'")
    raw_act = act_quant if act_quant is not None else qc.get("act_quant", "static_per_tensor")
    norm_act = normalize_act_quant(raw_act)
    ag = act_granularity if act_granularity is not None else qc.get("act_granularity")
    if ag is None:
        ag = act_granularity_str(raw_act)
    if ag not in ("per_tensor", "per_token", None):
        raise ValueError(f"unknown hifloat8 act_granularity {ag!r}")
    act_pt_default = (ag == "per_tensor") if ag is not None else (eff_gran == "per_tensor")
    return {
        "quantize_attention": bool(
            qc.get("quantize_attention", True) if quantize_attention is None else quantize_attention
        ),
        "quantize_gdn": bool(qc.get("quantize_gdn", False) if quantize_gdn is None else quantize_gdn),
        "quantize_alpha_beta": bool(
            qc.get("quantize_alpha_beta", False) if quantize_alpha_beta is None else quantize_alpha_beta
        ),
        "quantize_action_head": bool(
            qc.get("quantize_action_head", False) if quantize_action_head is None else quantize_action_head
        ),
        "granularity": eff_gran,
        "act_quant": raw_act,
        "static_act": norm_act == "static",
        "act_per_tensor_default": act_pt_default,
    }


def _install_calibrated_hf8_sim(
    model,
    model_name: str,
    checkpoint: Path,
    quant_cfg: dict[str, Any],
    *,
    quantize_attention: bool | None = None,
    quantize_gdn: bool | None = None,
    quantize_alpha_beta: bool | None = None,
    quantize_action_head: bool | None = None,
    granularity: str | None = None,
    act_quant: str | None = None,
    layer_granularities: dict[str, dict[str, str]] | None = None,
    act_granularity: str | None = None,
) -> list[Any]:
    """Attach calibrated HiFloat8 simulation hooks matching the exported checkpoint and quantization_config.

    Only ``Linear`` modules that actually exported ``{ck}.weight_q`` and ``{ck}.weight_scale`` are simulated;
    all other layers keep their BF16 weights and unquantized activations. Exported dequantized weights and
    (SwiGLU-rescaled) biases are loaded directly, matching offline export algebra without online requantization.
    """
    qc = dict(quant_cfg or {})
    settings = _resolve_calibrated_sim_settings(
        qc,
        quantize_attention=quantize_attention,
        quantize_gdn=quantize_gdn,
        quantize_alpha_beta=quantize_alpha_beta,
        quantize_action_head=quantize_action_head,
        granularity=granularity,
        act_quant=act_quant,
        act_granularity=act_granularity,
    )
    static_act = settings["static_act"]
    act_pt_default = settings["act_per_tensor_default"]

    ckpt = SafetensorsCheckpoint(checkpoint)
    avail = set(ckpt.keys())
    raw_map = wall05_weight_mapping(model) if model_name in ("wall-oss-0.5", "wall_oss") else nano_weight_mapping(model)
    from quantize_hifloat8 import canonical_layer_prefix, is_adarms_dense, normalize_layer_granularities

    raw_lg = layer_granularities if layer_granularities is not None else (qc.get("layer_granularities") or {})
    norm_lg = normalize_layer_granularities(raw_lg or {}, model_name, model=model, raw_map=raw_map)
    act_scales_cfg = qc.get("act_scales") if isinstance(qc.get("act_scales"), Mapping) else {}

    handles = _SimHandles()
    try:
        seen_quant: set[int] = set()
        for mod_name, mod in model.named_modules():
            if not isinstance(mod, Linear):
                continue
            if mod_name == "vision.patch_embed" or is_adarms_dense(mod_name):
                continue
            if mod_name in ("action_head.time_mlp_in", "action_head.time_mlp_out"):
                continue
            if not settings["quantize_action_head"] and mod_name.startswith(("action_head.", "flow_head.")):
                continue
            if not settings["quantize_alpha_beta"] and (mod_name.endswith(".in_a") or mod_name.endswith(".in_b")):
                continue

            src = raw_map.get(f"{mod_name}.weight")
            if src is None or len(src.keys) != 1:
                continue
            ck = src.keys[0]
            wq_key = f"{ck}.weight_q"
            ws_key = f"{ck}.weight_scale"
            if wq_key not in avail or ws_key not in avail:
                continue
            if id(mod.quant) in seen_quant:
                continue
            seen_quant.add(id(mod.quant))

            cur_dev = mod.weight.device if mod.weight is not None else torch.device("cpu")
            ws = ckpt.get(ws_key).to(device=cur_dev, dtype=torch.float32)
            w_deq = hf8_ref.dequantize(ckpt.get(wq_key), ws)
            if src.combine is not None:
                w_deq = src.combine([w_deq])
            if mod.weight is not None:
                if tuple(w_deq.shape) != tuple(mod.weight.shape):
                    raise ValueError(
                        f"exported weight shape {tuple(w_deq.shape)} for {mod_name} does not match "
                        f"module weight shape {tuple(mod.weight.shape)}"
                    )
                mod.weight.data = w_deq.to(device=cur_dev, dtype=mod.weight.dtype)

            if mod.bias is not None:
                b_src = raw_map.get(f"{mod_name}.bias")
                b_keys = tuple(b_src.keys) if (b_src is not None and b_src.keys) else (f"{ck[:-7]}.bias",)
                if all(bk in avail for bk in b_keys):
                    raw_b = [ckpt.get(bk) for bk in b_keys]
                    b_val = b_src.combine(raw_b) if (b_src is not None and b_src.combine is not None) else raw_b[0]
                    if tuple(b_val.shape) != tuple(mod.bias.shape):
                        raise ValueError(
                            f"exported bias shape {tuple(b_val.shape)} for {mod_name} does not match "
                            f"module bias shape {tuple(mod.bias.shape)}"
                        )
                    mod.bias.data = b_val.to(device=cur_dev, dtype=mod.bias.dtype)

            act_scale = None
            if f"{ck}.act_scale" in avail:
                act_scale = ckpt.get(f"{ck}.act_scale").to(device=cur_dev, dtype=torch.float32)
            elif act_scales_cfg:
                mod_canon_s = canonical_layer_prefix(mod_name, model_name)
                cands: list[str] = []
                for pfx in (ck, mod_canon_s, mod_name):
                    if pfx:
                        cands.extend(granularity_candidates(pfx))
                for cand in cands:
                    if cand in act_scales_cfg:
                        act_scale = torch.as_tensor(act_scales_cfg[cand], dtype=torch.float32)
                        break

            mod_canon = canonical_layer_prefix(mod_name, model_name)
            aliases = tuple(c for c in (mod_name, ck, f"{ck[:-7]}" if ck.endswith(".weight") else ck) if c)
            a_pt = lookup_layer_override(
                norm_lg,
                mod_canon or mod_name,
                "activation",
                aliases=aliases,
                default_per_tensor=act_pt_default,
            )

            orig_apply = mod.quant.apply

            def _wrapped_apply(
                layer,
                x,
                _orig=orig_apply,
                _as=act_scale,
                _a_pt=a_pt,
                _static=static_act,
                _label=f"{mod_name} ({ck})",
            ):
                sc = None
                if _static:
                    if _as is None:
                        raise ValueError(
                            f"hifloat8 act_quant='static' requires calibrated 'act_scale' for layer {_label}"
                        )
                    sc = _as.to(device=x.device, dtype=torch.float32)
                if x.ndim >= 2 and x.numel() > 0:
                    xq, xs = hf8_ref.quantize_values(x.to(torch.float32), scale=sc, per_tensor=_a_pt)
                    x = hf8_ref.dequantize(xq, xs).to(x.dtype)
                return _orig(layer, x)

            handles.track_apply(mod.quant, orig_apply)
            mod.quant.apply = _wrapped_apply

        if settings["quantize_attention"]:
            vision_blocks = getattr(getattr(model, "vision", None), "blocks", None)
            if vision_blocks is not None:
                n_vis = len(vision_blocks)
                n_hooked = 0
                for blk in vision_blocks:
                    if hasattr(blk, "_attention"):
                        handles.track_attr(blk, "_attention", blk._attention)
                        blk._attention = hf8_ref.varlen_attention
                        n_hooked += 1
                if n_vis > 0 and n_hooked != n_vis:
                    raise RuntimeError(
                        f"vision attention hook covered {n_hooked} of {n_vis} vision blocks; refusing partial hook"
                    )
            for stack_name in ("prefill_layers", "action_layers"):
                stack = getattr(model, stack_name, None)
                if stack is None:
                    continue
                for layer in stack:
                    for attr, fn in (
                        ("_causal_attention", hf8_ref.causal_attention),
                        ("_action_attention", hf8_ref.action_attention),
                        ("_joint_attention", hf8_ref.masked_joint_attention),
                    ):
                        if hasattr(layer, attr):
                            handles.track_attr(layer, attr, getattr(layer, attr))
                            setattr(layer, attr, fn)

        if settings["quantize_gdn"]:
            for stack_name in ("prefill_layers", "action_layers"):
                stack = getattr(model, stack_name, None)
                if stack is None:
                    continue
                for layer in stack:
                    mixer = getattr(layer, "mixer", None)
                    if mixer is not None and hasattr(mixer, "_delta_rule"):
                        def _gdn_fn(q, k, v, g, beta, _qab=settings["quantize_alpha_beta"]):
                            return hf8_ref.chunk_gated_delta_rule(
                                q, k, v, g, beta, quantize_alpha_beta=_qab
                            )
                        handles.track_attr(mixer, "_delta_rule", mixer._delta_rule)
                        mixer._delta_rule = _gdn_fn
    except BaseException:
        handles.restore_all()
        raise

    return handles


def _run_calibrated_ref_eval(
    model_name: str,
    bf16_checkpoint: Path,
    scales_checkpoint: Path,
    requests: list[dict[str, Any]],
    *,
    device: str,
    quantize_attention: bool | None = None,
    quantize_gdn: bool | None = None,
    quantize_alpha_beta: bool | None = None,
    quantize_action_head: bool | None = None,
    granularity: str | None = None,
    act_quant: str | None = None,
    layer_granularities: dict[str, dict[str, str]] | None = None,
    processing: dict[str, Any] | None = None,
    noise_seed: int | None = None,
) -> dict[str, Any]:
    plat = resolve_platform(device)
    dev = torch.device(plat.device)
    table = ops.registry.build_table(plat, reference_only=True)
    model_cls = get_model_class(model_name)
    proc_opts = dict(processing) if processing else {}
    proc_opts.setdefault("noise_seed", DEFAULT_NOISE_SEED)
    raw_seed = noise_seed if noise_seed is not None else proc_opts.get("noise_seed")
    eff_seed = int(raw_seed) if raw_seed is not None else DEFAULT_NOISE_SEED
    proc_opts["noise_seed"] = eff_seed
    with ops.use_ops(table):
        model = model_cls.from_checkpoint(
            bf16_checkpoint, device=plat.device, ops=table, numerics="reference", processing=proc_opts
        )
    q_cfg = load_quantization_config(scales_checkpoint) or {}
    lg = layer_granularities if layer_granularities is not None else (q_cfg.get("layer_granularities") or {})
    eff = _resolve_calibrated_sim_settings(
        q_cfg,
        quantize_attention=quantize_attention,
        quantize_gdn=quantize_gdn,
        quantize_alpha_beta=quantize_alpha_beta,
        quantize_action_head=quantize_action_head,
        granularity=granularity,
        act_quant=act_quant,
    )

    input_proc = None
    output_proc = None
    handles = None
    actions: list[np.ndarray] = []
    cont_outputs: list[np.ndarray] = []
    try:
        handles = _install_calibrated_hf8_sim(
            model,
            model_name,
            scales_checkpoint,
            q_cfg,
            quantize_attention=eff["quantize_attention"],
            quantize_gdn=eff["quantize_gdn"],
            quantize_alpha_beta=eff["quantize_alpha_beta"],
            quantize_action_head=eff["quantize_action_head"],
            granularity=eff["granularity"],
            act_quant=eff["act_quant"],
            layer_granularities=dict(lg or {}),
        )
        input_proc = model.input_processor()
        output_proc = model.output_processor()
        from xinfer.models.interface import StageBatch

        with torch.no_grad():
            for i, req in enumerate(requests):
                prepared = input_proc(req)
                ref_noise = prepared.tensors.get("noise")
                if torch.is_tensor(ref_noise):
                    prepared.tensors["noise"] = _fixed_initial_noise(ref_noise, i, eff_seed)
                dev_inputs = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in prepared.tensors.items()}

                vis_spec = model.stage_outputs("vision", StageBatch("vision", 1, dev_inputs, {}))
                vis_out = {k: torch.empty(s.shape, dtype=s.dtype, device=dev) for k, s in vis_spec.items()}
                model.encode_images(StageBatch("vision", 1, dev_inputs, vis_out))

                pre_in = {**dev_inputs, **vis_out}
                pre_spec = model.stage_outputs("prefill", StageBatch("prefill", 1, pre_in, {}))
                pre_out = {k: torch.empty(s.shape, dtype=s.dtype, device=dev) for k, s in pre_spec.items()}
                model.prefill(StageBatch("prefill", 1, pre_in, pre_out))

                act_in = {**dev_inputs, **pre_out}
                act_spec = model.stage_outputs("action", StageBatch("action", 1, act_in, {}))
                act_out = {k: torch.empty(s.shape, dtype=s.dtype, device=dev) for k, s in act_spec.items()}
                model.denoise(StageBatch("action", 1, act_in, act_out))

                cpu_out = {k: v.cpu() for k, v in act_out.items()}
                resp = output_proc(cpu_out, prepared)
                actions.append(_extract_action_array(resp))
                cont = _extract_continuous_array(resp)
                if cont is not None:
                    cont_outputs.append(cont)
    finally:
        if handles is not None:
            if hasattr(handles, "restore_all"):
                handles.restore_all()
            else:
                for q_obj, orig_apply in handles:
                    q_obj.apply = orig_apply
        for obj in (input_proc, output_proc):
            close = getattr(obj, "close", None) if obj is not None else None
            if close is not None:
                close()
    return {
        "actions": actions,
        "continuous_actions": cont_outputs if len(cont_outputs) == len(actions) else None,
        "slow_fallbacks": [],
        "captures_after_warmup": 0,
    }


def _path_signature(path: Path) -> dict[str, Any]:
    p = Path(path).resolve()
    if p.is_file():
        st = p.stat()
        return {"path": str(p), "kind": "file", "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
    if p.is_dir():
        files: dict[str, list[int]] = {}
        for child in sorted(p.iterdir(), key=lambda c: c.name):
            if child.is_file():
                st = child.stat()
                files[child.name] = [int(st.st_size), int(st.st_mtime_ns)]
        return {"path": str(p), "kind": "dir", "files": files}
    return {"path": str(p), "kind": "missing"}


def _dataset_fingerprint(
    requests_path: Path,
    kind: str,
    metas: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """Ordered sample identity + content hashes fingerprint for cache and out_json consistency."""
    base = Path(requests_path)
    samples: list[dict[str, Any]] = []
    sha_cache: dict[str, str | None] = {}
    for idx, m in enumerate(metas):
        md = m if isinstance(m, Mapping) else {}
        rel = md.get("file")
        sha = None
        if rel:
            cand = base if base.is_file() else (base / str(rel))
            key = str(cand.resolve())
            if key not in sha_cache:
                digest: str | None = None
                if cand.is_file():
                    h = hashlib.sha256()
                    with open(cand, "rb") as fh:
                        for chunk in iter(lambda: fh.read(1 << 20), b""):
                            h.update(chunk)
                    digest = h.hexdigest()
                sha_cache[key] = digest
            sha = sha_cache[key]
        samples.append({
            "index": idx,
            "id": md.get("id", rel if rel is not None else f"idx_{idx}"),
            "file": rel,
            "kind": md.get("kind"),
            "sha256": sha,
        })
    payload = json.dumps({"kind": kind, "count": len(samples), "samples": samples}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest(), samples


def _bf16_cache_base_meta(
    *,
    model: str,
    bf16_checkpoint: Path,
    requests_path: Path,
    kind: str,
    metas: list[dict[str, Any]],
    num_samples: int,
    noise_seed: int,
    baseline_opts: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    fingerprint, samples = _dataset_fingerprint(requests_path, kind, metas)
    base_opts = _json_native(dict(baseline_opts or {}))
    base_proc = dict(base_opts.get("processing") or {})
    base_proc.setdefault("noise_seed", int(noise_seed))
    base_opts["processing"] = base_proc
    return {
        "format_version": BF16_CACHE_FORMAT_VERSION,
        "noise_scheme": FIXED_NOISE_SCHEME,
        "noise_seed": int(noise_seed),
        "baseline_quantization": "bf16",
        "baseline_numerics": "reference",
        "model": str(model),
        "bf16_checkpoint": _path_signature(bf16_checkpoint),
        "requests": str(Path(requests_path).resolve()),
        "kind": str(kind),
        "num_samples": int(num_samples),
        "num_requests": int(num_samples),
        "dataset_fingerprint": fingerprint,
        "samples": samples,
        "processing": base_proc,
        "model_options": base_opts,
    }


def _load_npz_payload(
    path: Path,
) -> tuple[dict[str, Any] | None, dict[str, np.ndarray], bool, str | None]:
    if not path.is_file():
        return None, {}, False, "cache file does not exist"
    try:
        with np.load(path, allow_pickle=False) as z:
            names = set(z.files)
            meta = None
            if "meta" in names:
                raw_meta = z["meta"]
                val = raw_meta.item() if raw_meta.ndim == 0 else raw_meta.reshape(-1)[0]
                meta_str = val.decode("utf-8") if isinstance(val, (bytes, np.bytes_)) else str(val)
                parsed = json.loads(meta_str)
                if isinstance(parsed, dict):
                    meta = parsed
            has_cont = bool(int(z["has_continuous"].item())) if "has_continuous" in names else False
            arrays: dict[str, np.ndarray] = {}
            for name in names:
                if name.startswith("arr_") and name[4:].isdigit():
                    arrays[name] = np.asarray(z[name])
    except Exception as exc:
        return None, {}, False, f"failed to read npz: {exc}"
    if meta is None:
        return None, arrays, has_cont, "missing metadata (legacy cache format)"
    return meta, arrays, has_cont, None


def _validated_arrays(
    meta: dict[str, Any] | None,
    arrays: dict[str, np.ndarray],
    expected_meta: Mapping[str, Any],
    num_reqs: int,
) -> tuple[list[np.ndarray] | None, str | None]:
    if meta is None:
        return None, "missing metadata"
    if meta != dict(expected_meta):
        diff_keys = sorted(k for k in (set(meta) | set(expected_meta)) if meta.get(k) != expected_meta.get(k))
        return None, f"metadata mismatch on keys {diff_keys}"
    expected_keys = {f"arr_{i}" for i in range(num_reqs)}
    if len(arrays) != num_reqs or set(arrays) != expected_keys:
        return None, f"cached array entries ({len(arrays)}) do not match expected sample count ({num_reqs})"
    out: list[np.ndarray] = []
    for i in range(num_reqs):
        arr = arrays[f"arr_{i}"]
        if not np.issubdtype(arr.dtype, np.number) or arr.size == 0:
            return None, f"invalid array content at arr_{i}"
        out.append(arr)
    return out, None


def _resolve_bf16_baseline(
    args: argparse.Namespace,
    reqs: list[dict[str, Any]],
    metas: list[dict[str, Any]],
    expected_meta: dict[str, Any],
    baseline_opts: dict[str, Any],
) -> tuple[list[np.ndarray], list[np.ndarray] | None, bool]:
    """Load BF16 baseline from a fully validated cache or recompute and (re)write both cache files."""
    bf16_actions: list[np.ndarray] | None = None
    bf16_cont: list[np.ndarray] | None = None
    used_cache = False

    if args.bf16_cache is not None:
        meta, arrays, has_cont_flag, err = _load_npz_payload(args.bf16_cache)
        if err is None:
            bf16_actions, err = _validated_arrays(meta, arrays, expected_meta, len(reqs))
        if err is None and bf16_actions is not None:
            used_cache = True
            print(f"[bf16-cache] using validated BF16 cache: {args.bf16_cache}", flush=True)
            if has_cont_flag:
                cont_path = args.bf16_cache.with_suffix(".cont.npz")
                c_meta, c_arrays, _, c_err = _load_npz_payload(cont_path)
                if c_err is None:
                    bf16_cont, c_err = _validated_arrays(c_meta, c_arrays, expected_meta, len(reqs))
                if c_err is not None:
                    print(
                        f"[bf16-cache] warning: continuous cache not reusable ({c_err}); "
                        "continuous baseline comparison will be skipped",
                        flush=True,
                    )
                    bf16_cont = None
            else:
                bf16_cont = None
        else:
            print(
                f"[bf16-cache] cache not reusable ({err}); recomputing BF16 baseline: {args.bf16_cache}",
                flush=True,
            )

    if not used_cache:
        bf16_res = _run_policy_eval(
            args.model,
            args.bf16_checkpoint,
            reqs,
            device=args.device,
            quantization="bf16",
            model_options=baseline_opts,
            numerics="reference",
        )
        bf16_actions = bf16_res["actions"]
        bf16_cont = bf16_res.get("continuous_actions")
        if args.bf16_cache is not None:
            args.bf16_cache.parent.mkdir(parents=True, exist_ok=True)
            main_arrays = {f"arr_{i}": np.asarray(a) for i, a in enumerate(bf16_actions)}
            np.savez(
                args.bf16_cache,
                meta=np.array(json.dumps(expected_meta)),
                has_continuous=np.array(1 if bf16_cont is not None else 0, dtype=np.int64),
                **main_arrays,
            )
            cont_path = args.bf16_cache.with_suffix(".cont.npz")
            if bf16_cont is not None:
                cont_arrays = {f"arr_{i}": np.asarray(a) for i, a in enumerate(bf16_cont)}
                np.savez(cont_path, meta=np.array(json.dumps(expected_meta)), **cont_arrays)
            elif cont_path.exists():
                cont_path.unlink()

    assert bf16_actions is not None
    return bf16_actions, bf16_cont, used_cache


def _merge_out_json_payload(
    existing: dict[str, Any] | None,
    *,
    model: str,
    num_requests: int,
    top_meta: Mapping[str, Any],
    mode: str,
    mode_data: dict[str, Any],
) -> dict[str, Any]:
    """Merge one mode result into ``out_json`` payload with strict consistency checks before any write.

    Mismatched values on keys already recorded in ``existing`` raise ``ValueError``. Legacy files whose
    older modes lack newer metadata keys are merged without false rejection and without dropping old modes;
    a warning entry records that those pre-existing modes were not fingerprinted.
    """
    payload: dict[str, Any] = dict(existing) if isinstance(existing, dict) else {}
    raw_modes = payload.get("modes")
    if raw_modes is not None and not isinstance(raw_modes, dict):
        raise ValueError(f"out_json 'modes' field has invalid type {type(raw_modes).__name__}")
    modes: dict[str, Any] = dict(raw_modes) if isinstance(raw_modes, dict) else {}

    for key, cur in (("model", model), ("num_requests", int(num_requests))):
        if key in payload and payload[key] is not None and payload[key] != cur:
            raise ValueError(
                f"out_json metadata mismatch for {key!r}: existing {payload[key]!r} != current {cur!r}; "
                "refusing to mix different models/sample counts in one JSON"
            )
    for key, cur in top_meta.items():
        if key in payload and payload[key] is not None and payload[key] != cur:
            raise ValueError(
                f"out_json metadata mismatch for {key!r}: existing value differs from current run; "
                "refusing to mix different datasets/settings in one JSON"
            )

    missing_keys = [k for k in top_meta if k not in payload or payload[k] is None]
    warnings = list(payload.get("warnings")) if isinstance(payload.get("warnings"), list) else []
    if modes and missing_keys:
        note = (
            f"merged mode {mode!r} into legacy out_json missing metadata keys {sorted(missing_keys)}; "
            f"pre-existing modes {sorted(k for k in modes if k != mode)} were not fingerprinted"
        )
        if note not in warnings:
            warnings.append(note)

    out = dict(payload)
    out["model"] = model
    out["num_requests"] = int(num_requests)
    for key, val in top_meta.items():
        out[key] = _json_native(val)
    modes[mode] = mode_data
    out["modes"] = modes
    if warnings:
        out["warnings"] = warnings
    return out


def write_open_loop_outputs(result: dict[str, Any], out_json: Path, out_csv: Path | None = None) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for mode_name, mode_data in result.get("modes", {}).items():
            for d_row in mode_data.get("vs_bf16", {}).get("per_dim", []):
                rows.append({"mode": mode_name, **d_row})
        if rows:
            with out_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["wall-oss-0.5", "wall-oss-1.0-nano"])
    parser.add_argument("--bf16-checkpoint", type=Path, required=True)
    parser.add_argument("--requests", type=Path, required=True, help="LIBERO subset dir or .msgpack file")
    parser.add_argument("--kind", default="flow", choices=["flow", "rtc", "all"])
    parser.add_argument("--num-samples", type=int, default=40)
    parser.add_argument("--device", default="npu")
    parser.add_argument("--mode", required=True, help="Label for evaluated mode (e.g. mxfp8, hf8_direct, hf8_final)")
    parser.add_argument(
        "--checkpoint", type=Path, default=None, help="Target checkpoint (defaults to --bf16-checkpoint)"
    )
    parser.add_argument("--quantization", default=None, help="bf16, mxfp8, hifloat8")
    parser.add_argument("--quantization-config", type=Path, default=None)
    parser.add_argument("--model-options", default=None, help="JSON dict of model_options")
    parser.add_argument("--runner", default="policy", choices=["policy", "calibrated_ref"])
    parser.add_argument("--quantize-attention", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--quantize-gdn", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--quantize-alpha-beta", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--quantize-action-head", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--granularity", default=None, choices=["per_tensor", "per_channel"])
    parser.add_argument("--act-quant", default=None)
    parser.add_argument("--bf16-cache", type=Path, default=None, help="Save/load BF16 reference actions (.npz)")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args(argv)

    reqs, metas = load_eval_dataset(args.requests, kind=args.kind, max_requests=args.num_samples)

    extra_opts = json.loads(args.model_options) if args.model_options else {}
    if not isinstance(extra_opts, dict):
        raise ValueError(f"--model-options must decode to a JSON dict, got {type(extra_opts).__name__}")
    if args.quantization_config is not None:
        extra_opts["quantization_config"] = str(args.quantization_config)

    # BF16 baseline shares only common input/step/preprocessing options (never quantization or HF8 options).
    baseline_opts = _baseline_model_options(extra_opts)
    base_proc = dict(baseline_opts["processing"])
    raw_base_seed = base_proc.get("noise_seed")
    target_noise_seed = int(raw_base_seed) if raw_base_seed is not None else DEFAULT_NOISE_SEED

    expected_cache_meta = _bf16_cache_base_meta(
        model=args.model,
        bf16_checkpoint=args.bf16_checkpoint,
        requests_path=args.requests,
        kind=args.kind,
        metas=metas,
        num_samples=len(reqs),
        noise_seed=target_noise_seed,
        baseline_opts=baseline_opts,
    )
    bf16_actions, bf16_cont, _ = _resolve_bf16_baseline(args, reqs, metas, expected_cache_meta, baseline_opts)

    target_ckpt = args.checkpoint or args.bf16_checkpoint
    if args.runner == "policy":
        eval_res = _run_policy_eval(
            args.model,
            target_ckpt,
            reqs,
            device=args.device,
            quantization=args.quantization,
            model_options=extra_opts,
        )
    else:
        eval_res = _run_calibrated_ref_eval(
            args.model,
            args.bf16_checkpoint,
            target_ckpt,
            reqs,
            device=args.device,
            quantize_attention=args.quantize_attention,
            quantize_gdn=args.quantize_gdn,
            quantize_alpha_beta=args.quantize_alpha_beta,
            quantize_action_head=args.quantize_action_head,
            granularity=args.granularity,
            act_quant=args.act_quant,
            processing=base_proc,
            noise_seed=target_noise_seed,
        )

    metrics_vs_bf16 = compute_open_loop_metrics(eval_res["actions"], bf16_actions)
    metrics_vs_bf16_unwrapped = compute_open_loop_metrics(
        eval_res["actions"], bf16_actions, wrap_euler_14=True
    )
    metrics_vs_bf16_cont = (
        compute_open_loop_metrics(eval_res["continuous_actions"], bf16_cont)
        if eval_res.get("continuous_actions") is not None and bf16_cont is not None
        else None
    )
    if eval_res.get("continuous_actions") is not None and bf16_cont is None:
        print(
            "[bf16-cache] warning: BF16 continuous reference unavailable for these cached baseline actions; "
            "vs_bf16_continuous is set to null",
            flush=True,
        )

    # Compare against LIBERO ground-truth chunk where manifest provides gt_future_chunk_32
    gt_metrics = None
    gt_pairs_p = []
    gt_pairs_r = []
    for pred, meta in zip(eval_res["actions"], metas):
        gt_raw = meta.get("gt_future_chunk_32")
        if not gt_raw:
            continue
        gt_arr = np.asarray(gt_raw, dtype=np.float64)
        p_arr = np.asarray(pred, dtype=np.float64).reshape(-1, pred.shape[-1])
        h = min(p_arr.shape[0], gt_arr.shape[0])
        d = min(p_arr.shape[1], gt_arr.shape[1])
        gt_pairs_p.append(p_arr[:h, :d])
        gt_pairs_r.append(gt_arr[:h, :d])
    if gt_pairs_p:
        gt_metrics = compute_open_loop_metrics(gt_pairs_p, gt_pairs_r)

    existing_payload: dict[str, Any] | None = None
    if args.out_json.is_file():
        loaded_payload = json.loads(args.out_json.read_text(encoding="utf-8"))
        if not isinstance(loaded_payload, dict):
            raise ValueError(f"existing --out-json {args.out_json} is not a JSON object")
        existing_payload = loaded_payload

    top_meta = {
        "requests": str(args.requests.resolve()),
        "kind": args.kind,
        "noise_seed": int(target_noise_seed),
        "dataset_fingerprint": expected_cache_meta["dataset_fingerprint"],
        "bf16_checkpoint": str(args.bf16_checkpoint.resolve()),
    }
    mode_data = {
        "runner": args.runner,
        "checkpoint": str(target_ckpt),
        "quantization": args.quantization,
        "slow_fallbacks": eval_res["slow_fallbacks"],
        "captures_after_warmup": eval_res["captures_after_warmup"],
        "vs_bf16": metrics_vs_bf16,
        "vs_bf16_unwrapped": metrics_vs_bf16_unwrapped,
        "vs_bf16_continuous": metrics_vs_bf16_cont,
        "vs_gt": gt_metrics,
    }
    payload = _merge_out_json_payload(
        existing_payload,
        model=args.model,
        num_requests=len(reqs),
        top_meta=top_meta,
        mode=args.mode,
        mode_data=mode_data,
    )
    write_open_loop_outputs(payload, args.out_json, args.out_csv)
    cont_str = (
        f" cont_MAE={metrics_vs_bf16_cont['mae']:.6f} cont_rel_L2={metrics_vs_bf16_cont['rel_l2']:.6f}"
        if metrics_vs_bf16_cont is not None
        else ""
    )
    print(
        f"[{args.model} | {args.mode}] MAE={metrics_vs_bf16['mae']:.6f} "
        f"unwrap_MAE={metrics_vs_bf16_unwrapped['mae']:.6f} "
        f"unwrap_max={metrics_vs_bf16_unwrapped['max_abs_diff']:.6f} "
        f"cos={metrics_vs_bf16_unwrapped['cosine_sim']:.6f}{cont_str} "
        f"slow={eval_res['slow_fallbacks']} caps={eval_res['captures_after_warmup']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
