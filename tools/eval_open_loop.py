"""Evaluate open-loop action prediction error on LIBERO / request datasets.

Computes overall and per-action-dimension MAE, RMSE, relative L2, cosine similarity,
and max absolute diff against BF16 reference predictions (and optional ground-truth
trajectories from ``manifest.jsonl``) across Direct HiFloat8, Final HiFloat8 (MSE + SwiGLU Balance),
and MXFP8 on ``wall-oss-0.5`` and ``wall-oss-1.0-nano``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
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
    load_quantization_config,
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
    if quantization is not None and "quantization" not in kwargs:
        kwargs["quantization"] = quantization
    if numerics is not None:
        kwargs["numerics"] = numerics
    if model_name in ("wall-oss-0.5", "wall_oss") and "processing" not in kwargs:
        kwargs["processing"] = {"noise_seed": 20261116}
    elif model_name == "wall-oss-1.0-nano" and "processing" not in kwargs:
        kwargs["processing"] = {"noise_seed": 20261116}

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
        for req in requests:
            resp = policy.infer(req)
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


def _install_calibrated_hf8_sim(
    model,
    model_name: str,
    checkpoint: Path,
    quant_cfg: dict[str, Any],
    *,
    quantize_attention: bool,
    quantize_gdn: bool,
    quantize_alpha_beta: bool,
    quantize_action_head: bool,
    granularity: str,
    act_quant: str,
    layer_granularities: dict[str, dict[str, str]],
) -> list[Any]:
    """Attach exact calibrated HiFloat8 weight/activation/attention/GDN hooks on a reference model."""
    ckpt = SafetensorsCheckpoint(checkpoint)
    avail = set(ckpt.keys())
    raw_map = wall05_weight_mapping(model) if model_name in ("wall-oss-0.5", "wall_oss") else nano_weight_mapping(model)
    static_act = act_quant in ("static", "static_per_tensor")

    handles: list[Any] = []
    for mod_name, mod in model.named_modules():
        if not isinstance(mod, Linear):
            continue
        if mod_name == "vision.patch_embed":
            continue
        if mod_name.endswith(".dense") and ("action_layers." in mod_name or "action_norm." in mod_name):
            continue
        if not quantize_action_head and mod_name.startswith(("action_head.", "flow_head.")):
            continue
        if not quantize_alpha_beta and (mod_name.endswith(".in_a") or mod_name.endswith(".in_b")):
            continue

        src = raw_map.get(f"{mod_name}.weight")
        if src is None or len(src.keys) != 1:
            continue
        ck = src.keys[0]
        ov = layer_granularities.get(mod_name) or layer_granularities.get(ck) or {}
        w_pt = ov.get("weight", granularity) == "per_tensor"
        a_pt = ov.get("activation", "per_tensor" if static_act else "per_token") == "per_tensor"

        ws_key = f"{ck}.weight_scale"
        cur_dev = mod.weight.device if hasattr(mod, "weight") and mod.weight is not None else mod.weight_q.device
        if hasattr(mod, "weight") and mod.weight is not None:
            if ws_key in avail:
                ws = ckpt.get(ws_key).to(device=cur_dev, dtype=torch.float32)
                wq, _ = hf8_ref.quantize_values(
                    mod.weight.data.to(torch.float32), scale=ws, per_tensor=(ws.numel() == 1)
                )
                mod.weight.data = hf8_ref.dequantize(wq, ws).to(mod.weight.dtype)
            else:
                wq, ws = hf8_ref.quantize_weight(mod.weight.data, mode="amax",
                                                 granularity=("per_tensor" if w_pt else "per_channel"))
                mod.weight.data = hf8_ref.dequantize(wq, ws).to(mod.weight.dtype)

        act_scale = None
        if static_act and f"{ck}.act_scale" in avail:
            act_scale = ckpt.get(f"{ck}.act_scale").to(device=cur_dev, dtype=torch.float32)

        orig_apply = mod.quant.apply

        def _wrapped_apply(layer, x, _orig=orig_apply, _as=act_scale, _a_pt=a_pt, _static=static_act):
            if x.ndim >= 2 and x.numel() > 0:
                sc = _as.to(device=x.device) if (_static and _as is not None) else None
                xq, xs = hf8_ref.quantize_values(x.to(torch.float32), scale=sc, per_tensor=_a_pt)
                x = hf8_ref.dequantize(xq, xs).to(x.dtype)
            return _orig(layer, x)

        mod.quant.apply = _wrapped_apply
        handles.append((mod.quant, orig_apply))

    if quantize_attention:
        if hasattr(model, "vision") and hasattr(model.vision, "blocks"):
            for blk in model.vision.blocks:
                if hasattr(blk, "_varlen_attention"):
                    blk._varlen_attention = hf8_ref.varlen_attention
        for stack_name in ("prefill_layers", "action_layers"):
            stack = getattr(model, stack_name, None)
            if stack is None:
                continue
            for layer in stack:
                if hasattr(layer, "_causal_attention"):
                    layer._causal_attention = hf8_ref.causal_attention
                if hasattr(layer, "_action_attention"):
                    layer._action_attention = hf8_ref.action_attention
                if hasattr(layer, "_joint_attention"):
                    layer._joint_attention = hf8_ref.masked_joint_attention

    if quantize_gdn and hasattr(model, "prefill_layers"):
        for layer in model.prefill_layers:
            mixer = getattr(layer, "mixer", None)
            if mixer is not None and hasattr(mixer, "_delta_rule"):
                def _gdn_fn(q, k, v, g, beta, _qab=quantize_alpha_beta):
                    return hf8_ref.chunk_gated_delta_rule(q, k, v, g, beta, quantize_alpha_beta=_qab)
                mixer._delta_rule = _gdn_fn

    return handles


def _run_calibrated_ref_eval(
    model_name: str,
    bf16_checkpoint: Path,
    scales_checkpoint: Path,
    requests: list[dict[str, Any]],
    *,
    device: str,
    quantize_attention: bool = True,
    quantize_gdn: bool = True,
    quantize_alpha_beta: bool = True,
    quantize_action_head: bool = True,
    granularity: str = "per_tensor",
    act_quant: str = "static_per_tensor",
    layer_granularities: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    plat = resolve_platform(device)
    dev = torch.device(plat.device)
    table = ops.registry.build_table(plat, reference_only=True)
    model_cls = get_model_class(model_name)
    proc_opts = {"noise_seed": 20261116}
    with ops.use_ops(table):
        model = model_cls.from_checkpoint(
            bf16_checkpoint, device=plat.device, ops=table, numerics="reference", processing=proc_opts
        )
    q_cfg = load_quantization_config(scales_checkpoint) or {}
    handles = _install_calibrated_hf8_sim(
        model,
        model_name,
        scales_checkpoint,
        q_cfg,
        quantize_attention=quantize_attention,
        quantize_gdn=quantize_gdn,
        quantize_alpha_beta=quantize_alpha_beta,
        quantize_action_head=quantize_action_head,
        granularity=granularity,
        act_quant=act_quant,
        layer_granularities=dict(layer_granularities or q_cfg.get("layer_granularities") or {}),
    )
    input_proc = model.input_processor()
    output_proc = model.output_processor()
    from xinfer.models.interface import StageBatch

    actions: list[np.ndarray] = []
    try:
        with torch.no_grad():
            for req in requests:
                prepared = input_proc(req)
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
    finally:
        for q_obj, orig_apply in handles:
            q_obj.apply = orig_apply
        for obj in (input_proc, output_proc):
            close = getattr(obj, "close", None)
            if close is not None:
                close()
    return {"actions": actions, "slow_fallbacks": [], "captures_after_warmup": 0}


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
    parser.add_argument("--device", default="npu:2")
    parser.add_argument("--mode", required=True, help="Label for evaluated mode (e.g. mxfp8, hf8_direct, hf8_final)")
    parser.add_argument(
        "--checkpoint", type=Path, default=None, help="Target checkpoint (defaults to --bf16-checkpoint)"
    )
    parser.add_argument("--quantization", default=None, help="bf16, mxfp8, hifloat8")
    parser.add_argument("--quantization-config", type=Path, default=None)
    parser.add_argument("--model-options", default=None, help="JSON dict of model_options")
    parser.add_argument("--runner", default="policy", choices=["policy", "calibrated_ref"])
    parser.add_argument("--quantize-attention", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--quantize-gdn", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--quantize-alpha-beta", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--quantize-action-head", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--granularity", default="per_tensor", choices=["per_tensor", "per_channel"])
    parser.add_argument("--act-quant", default="static_per_tensor")
    parser.add_argument("--bf16-cache", type=Path, default=None, help="Save/load BF16 reference actions (.npz)")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args(argv)

    reqs, metas = load_eval_dataset(args.requests, kind=args.kind, max_requests=args.num_samples)

    if args.bf16_cache and args.bf16_cache.is_file():
        npz = np.load(args.bf16_cache)
        bf16_actions = [npz[f"arr_{i}"] for i in range(len(reqs))]
        cont_cache = args.bf16_cache.with_suffix(".cont.npz")
        bf16_cont = [np.load(cont_cache)[f"arr_{i}"] for i in range(len(reqs))] if cont_cache.is_file() else None
    else:
        bf16_res = _run_policy_eval(
            args.model, args.bf16_checkpoint, reqs, device=args.device, quantization="bf16", numerics="reference"
        )
        bf16_actions = bf16_res["actions"]
        bf16_cont = bf16_res.get("continuous_actions")
        if args.bf16_cache:
            args.bf16_cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.bf16_cache, *bf16_actions)
            if bf16_cont is not None:
                np.savez(args.bf16_cache.with_suffix(".cont.npz"), *bf16_cont)

    target_ckpt = args.checkpoint or args.bf16_checkpoint
    extra_opts = json.loads(args.model_options) if args.model_options else {}
    if args.quantization_config is not None:
        extra_opts["quantization_config"] = str(args.quantization_config)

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

    payload: dict[str, Any] = {}
    if args.out_json.is_file():
        payload = json.loads(args.out_json.read_text(encoding="utf-8"))
    payload.setdefault("model", args.model)
    payload.setdefault("num_requests", len(reqs))
    payload.setdefault("modes", {})[args.mode] = {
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
