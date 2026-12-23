"""Measure per-layer weight & activation SQNR across Linear, Attention, and GDN layers.

Compares Direct HiFloat8 (per-tensor), Final HiFloat8 (Direct MSE + SwiGLU Balance),
and MXFP8 on ``wall-oss-0.5`` and ``wall-oss-1.0-nano``, outputting reproducible JSON
and CSV tables.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from quantize_hifloat8 import (  # noqa: E402
    classify_stage,
    collect_linear_targets,
    compute_sqnr_db,
    direct_convert_scale,
    load_calib_requests,
    run_reference_stages,
)
from xinfer import ops  # noqa: E402
from xinfer.loader import SafetensorsCheckpoint  # noqa: E402
from xinfer.models.registry import get_model_class  # noqa: E402
from xinfer.ops.reference import hifloat8 as hf8_ref, mxfp8 as mxfp8_ref  # noqa: E402
from xinfer.platforms import resolve_platform  # noqa: E402


def classify_layer_metadata(
    module_name: str,
    layer_type: str,
    *,
    layer_types: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Return structured metadata ``{stage, block_idx, block_type, role}`` for publication-grade plots."""
    stage = classify_stage(module_name)
    parts = module_name.split(".")
    block_idx: int | None = None
    for idx, p in enumerate(parts):
        if p in ("blocks", "prefill_layers", "action_layers") and idx + 1 < len(parts) and parts[idx + 1].isdigit():
            block_idx = int(parts[idx + 1])
            break

    if stage == "vision":
        block_type = "merger" if "merger" in module_name else "vit"
    elif stage == "action_head":
        block_type = "action_head"
    elif stage == "prefill":
        if block_idx is not None and layer_types is not None and block_idx < len(layer_types):
            block_type = "gdn" if layer_types[block_idx] == "linear_attention" else "full_attn"
        elif ".in_" in module_name or ".out_proj" in module_name or ".gdn" in module_name:
            block_type = "gdn"
        else:
            block_type = "full_attn"
    elif stage == "action":
        if block_idx is not None and layer_types is not None and block_idx < len(layer_types):
            block_type = "gdn_action" if layer_types[block_idx] == "linear_attention" else "full_attn_action"
        else:
            block_type = "action"
    else:
        block_type = "other"

    if layer_type == "attention":
        role = "attn"
    elif layer_type == "gdn":
        role = "gdn"
    elif stage == "action_head":
        role = "action_head"
    elif "merger" in module_name:
        role = "merger"
    elif module_name.endswith((".in_a", ".in_b")):
        role = "alpha_beta"
    elif module_name.endswith((".qkv", ".q_proj", ".k_proj", ".v_proj", ".in_qkv", ".in_z")):
        role = "qkv"
    elif module_name.endswith((".proj", ".o_proj", ".out_proj")):
        role = "o_proj"
    elif module_name.endswith((".gate_up", ".fc1")):
        role = "gate_up"
    elif module_name.endswith((".down", ".fc2")):
        role = "down"
    else:
        role = "other"

    return {
        "stage": stage,
        "block_idx": block_idx,
        "block_type": block_type,
        "role": role,
    }


def _quant_dequant_mxfp8(x: torch.Tensor, *, share_scale_128: bool = True) -> torch.Tensor | None:
    if x.ndim < 2:
        return None
    flat = x.detach().reshape(-1, x.shape[-1]).to(torch.float32)
    if flat.shape[0] == 0 or flat.shape[1] % 32 != 0:
        return None
    q, s = mxfp8_ref.quantize_values(flat, share_scale_128=share_scale_128)
    return mxfp8_ref.dequantize(q, s).reshape_as(x)


def _quant_dequant_hf8(x: torch.Tensor, scale: torch.Tensor | float | None, *, per_tensor: bool) -> torch.Tensor:
    q, s = hf8_ref.quantize_values(x.detach().to(torch.float32), scale=scale, per_tensor=per_tensor)
    return hf8_ref.dequantize(q, s)


def _load_final_scales(final_checkpoint: Path | None, final_summary: Path | None) -> dict[str, dict[str, Any]]:
    scales: dict[str, dict[str, Any]] = {}
    if final_checkpoint is not None:
        ckpt = SafetensorsCheckpoint(final_checkpoint)
        avail = set(ckpt.keys())
        for k in avail:
            if k.endswith(".weight_scale"):
                base = k[: -len(".weight_scale")]
                entry = scales.setdefault(base, {})
                entry["weight_scale"] = ckpt.get(k).to(torch.float32)
                ak = f"{base}.act_scale"
                if ak in avail:
                    entry["act_scale"] = ckpt.get(ak).to(torch.float32)
        rescale_path = Path(final_checkpoint) / "swiglu_rescales.json"
        if rescale_path.is_file():
            rescales = json.loads(rescale_path.read_text(encoding="utf-8"))
            for base, info in rescales.items():
                entry = scales.setdefault(base, {})
                entry["swiglu_role"] = info["role"]
                entry["swiglu_scale"] = torch.tensor(info["scale"], dtype=torch.float32)
    if final_summary is not None and not scales:
        data = json.loads(final_summary.read_text(encoding="utf-8"))
        for row in data.get("layers", []):
            entry: dict[str, torch.Tensor] = {
                "weight_scale": torch.tensor([float(row["weight_scale_mean"])], dtype=torch.float32)
            }
            if row.get("act_scale") is not None:
                entry["act_scale"] = torch.tensor([float(row["act_scale"])], dtype=torch.float32)
            scales[row["ckpt_key"]] = entry
    return scales


def _load_direct_act_scales(
    direct_checkpoint: Path | None,
    direct_summary: Path | None,
) -> dict[str, torch.Tensor]:
    """Load calibrated static Direct ``act_scale`` keyed by ``ckpt_key`` (``<ckpt_key>.act_scale``)."""
    scales: dict[str, torch.Tensor] = {}
    if direct_checkpoint is not None:
        ckpt = SafetensorsCheckpoint(direct_checkpoint)
        for k in ckpt.keys():
            if k.endswith(".act_scale"):
                base = k[: -len(".act_scale")]
                scales[base] = ckpt.get(k).to(torch.float32)
    if direct_summary is not None and not scales:
        data = json.loads(Path(direct_summary).read_text(encoding="utf-8"))
        for row in data.get("layers", []):
            if row.get("act_scale") is not None:
                scales[row["ckpt_key"]] = torch.tensor(row["act_scale"], dtype=torch.float32).reshape(-1)
    return scales


def _apply_swiglu_weight_transform(
    w32: torch.Tensor,
    role: str | None,
    s_vec: torch.Tensor | None,
) -> torch.Tensor:
    if role is None or s_vec is None:
        return w32
    s = s_vec.to(device=w32.device, dtype=torch.float32)
    if role == "down":
        return w32 * s[None, :]
    if role == "gate_up":
        inter = s.numel()
        out = w32.clone()
        out[inter:] = out[inter:] / s[:, None]
        return out
    return w32


class _SqnrCollector:
    """Running squared-signal / squared-error accumulator across batches."""

    def __init__(self) -> None:
        self.sig: float = 0.0
        self.err: float = 0.0
        self.count: int = 0

    def update(self, ref: torch.Tensor, approx: torch.Tensor) -> None:
        r = ref.detach().to(torch.float64)
        a = approx.detach().to(torch.float64)
        self.sig += float((r * r).sum().item())
        self.err += float(((r - a) * (r - a)).sum().item())
        self.count += 1

    def sqnr_db(self) -> float | None:
        if self.count == 0:
            return None
        if self.err <= 1e-30:
            return 100.0
        return 10.0 * float(torch.tensor(max(self.sig, 1e-30) / max(self.err, 1e-30)).log10().item())


def evaluate_sqnr(
    *,
    model_name: str,
    checkpoint: Path,
    requests: list[dict[str, Any]],
    device_str: str,
    final_checkpoint: Path | None = None,
    final_summary: Path | None = None,
    direct_checkpoint: Path | None = None,
    direct_summary: Path | None = None,
    max_eval_tokens: int = 1024,
) -> dict[str, Any]:
    """Compute per-layer weight & activation SQNR for Linear, Attention, and GDN layers.

    When ``direct_checkpoint`` (or ``direct_summary``) provides calibrated static ``act_scale`` values,
    ``a_sqnr_hf8_direct_db`` / ``out_sqnr_hf8_direct_db`` are computed with those static scales over all
    tokens (processed in bounded-memory chunks of ``max_eval_tokens`` rows); layers absent from
    ``direct_scales`` keep ``None`` for Direct activation/output (matching Final's BF16-retained skip).
    When no Direct static scales are provided, static ``a_sqnr_hf8_direct_db`` / ``out_sqnr_hf8_direct_db``
    are ``None`` and the per-batch dynamic scale numbers are only reported under explicit
    ``a_sqnr_hf8_direct_dynamic_db`` / ``out_sqnr_hf8_direct_dynamic_db`` keys.
    """
    plat = resolve_platform(device_str)
    device = torch.device(plat.device)
    table = ops.registry.build_table(plat, reference_only=True)
    model_cls = get_model_class(model_name)

    final_scales = _load_final_scales(final_checkpoint, final_summary)
    direct_scales = _load_direct_act_scales(direct_checkpoint, direct_summary)
    direct_static_mode = bool(direct_scales)

    with ops.use_ops(table):
        model = model_cls.from_checkpoint(
            checkpoint,
            device=plat.device,
            ops=table,
            numerics="reference",
            processing={"noise_seed": 20261116},
        )

    modules, ckpt_keys = collect_linear_targets(
        model,
        model_name,
        quantize_alpha_beta=True,
        quantize_action_head=True,
    )
    cfg_inner = getattr(model.config, "model", model.config)
    layer_types = getattr(cfg_inner, "layer_types", None)

    # 1. Weight SQNR for every Linear layer
    linear_rows: dict[str, dict[str, Any]] = {}
    w_final_cache: dict[str, torch.Tensor] = {}
    w_final_ref_cache: dict[str, torch.Tensor] = {}
    for mod_name, mod in modules.items():
        ckpt_key = ckpt_keys[mod_name]
        w32 = mod.weight.data.detach().to(torch.float32)

        # Direct convert per-tensor
        ws_dc = direct_convert_scale(w32, granularity="per_tensor")
        wq_dc = _quant_dequant_hf8(w32, ws_dc, per_tensor=True)
        w_sqnr_dc = compute_sqnr_db(w32, wq_dc)

        # Per-channel HiFloat8 (diagnostic comparison)
        ws_pc = direct_convert_scale(w32, granularity="per_channel", dim=0)
        wq_pc = _quant_dequant_hf8(w32, ws_pc, per_tensor=False)
        w_sqnr_pc = compute_sqnr_db(w32, wq_pc)

        # Final per-tensor (MSE + optional SwiGLU algebraic balancing)
        final_entry = final_scales.get(ckpt_key, {})
        ws_final = final_entry.get("weight_scale")
        sw_role = final_entry.get("swiglu_role")
        sw_scale = final_entry.get("swiglu_scale")
        w32_final = _apply_swiglu_weight_transform(w32, sw_role, sw_scale)
        w_final_ref_cache[mod_name] = w32_final
        if ws_final is not None:
            ws_final = ws_final.to(device=w32.device)
            wq_final = _quant_dequant_hf8(w32_final, ws_final, per_tensor=(ws_final.numel() == 1))
            w_sqnr_final = compute_sqnr_db(w32_final, wq_final)
        else:
            wq_final = wq_dc
            w_sqnr_final = None
        w_final_cache[mod_name] = wq_final

        # MXFP8 (1x128 shared E8M0 scale matching Ascend 950DT hardware MXFP8)
        wq_mx32 = _quant_dequant_mxfp8(w32, share_scale_128=True)
        w_sqnr_mx32 = compute_sqnr_db(w32, wq_mx32) if wq_mx32 is not None else None

        linear_rows[mod_name] = {
            "module_name": mod_name,
            "ckpt_key": ckpt_key,
            "layer_type": "linear",
            **classify_layer_metadata(mod_name, "linear", layer_types=layer_types),
            "shape": list(mod.weight.shape),
            "w_sqnr_hf8_direct_db": w_sqnr_dc,
            "w_sqnr_hf8_final_db": w_sqnr_final,
            "w_sqnr_hf8_per_channel_db": w_sqnr_pc,
            "w_sqnr_mxfp8_db": w_sqnr_mx32,
            "a_dc": _SqnrCollector(),
            "a_dc_dyn": _SqnrCollector(),
            "a_final": _SqnrCollector(),
            "a_tok": _SqnrCollector(),
            "a_mx32": _SqnrCollector(),
            "out_dc": _SqnrCollector(),
            "out_dc_dyn": _SqnrCollector(),
            "out_final": _SqnrCollector(),
            "out_mx32": _SqnrCollector(),
            "amax_sum": 0.0,
            "amax_max": 0.0,
            "batches": 0,
        }

    # 2. Activation + Output SQNR hooks on Linear layers at exact MatMul input boundary
    patched_quant: list[tuple[Any, Any]] = []
    for mod_name, mod in modules.items():
        row = linear_rows[mod_name]
        ckpt_key = ckpt_keys[mod_name]
        final_entry = final_scales.get(ckpt_key, {})
        as_final = final_entry.get("act_scale")
        sw_role = final_entry.get("swiglu_role")
        sw_scale = final_entry.get("swiglu_scale")
        w32_ref = mod.weight.data.detach().to(torch.float32)
        ws_dc = direct_convert_scale(w32_ref, granularity="per_tensor")
        wq_dc = _quant_dequant_hf8(w32_ref, ws_dc, per_tensor=True)
        wq_final = w_final_cache[mod_name]
        w32_final_ref = w_final_ref_cache[mod_name]
        wq_mx32 = _quant_dequant_mxfp8(w32_ref, share_scale_128=True)

        orig_apply = mod.quant.apply
        as_dc = direct_scales.get(ckpt_key) if direct_static_mode else None

        def _wrapped_apply(layer, x, _orig=orig_apply, _row=row, _as_final=as_final, _as_dc=as_dc,
                           _w_ref=w32_ref, _w_dc=wq_dc, _w_final=wq_final, _w_final_ref=w32_final_ref,
                           _w_mx=wq_mx32, _sw_role=sw_role, _sw_scale=sw_scale):
            with torch.no_grad():
                flat32 = x.detach().reshape(-1, x.shape[-1]).to(torch.float32)
                if flat32.shape[0] > 0:
                    cur_amax = float(flat32.abs().amax().item())
                    _row["amax_sum"] += cur_amax
                    _row["amax_max"] = max(_row["amax_max"], cur_amax)
                    _row["batches"] += 1

                    xs_dyn = direct_convert_scale(flat32, granularity="per_tensor")
                    chunk_rows = max(1, int(max_eval_tokens))
                    for s in range(0, flat32.shape[0], chunk_rows):
                        xc = flat32[s:s + chunk_rows]
                        xq_dyn = _quant_dequant_hf8(xc, xs_dyn, per_tensor=True)
                        _row["a_dc_dyn"].update(xc, xq_dyn)

                        if _as_dc is not None:
                            xq_dc = _quant_dequant_hf8(
                                xc, _as_dc.to(device=xc.device, dtype=torch.float32), per_tensor=True
                            )
                            _row["a_dc"].update(xc, xq_dc)

                        xq_tok = _quant_dequant_hf8(xc, None, per_tensor=False)
                        _row["a_tok"].update(xc, xq_tok)

                        if _as_final is not None:
                            if _sw_role == "down" and _sw_scale is not None:
                                x_final_in = xc / _sw_scale.to(device=xc.device, dtype=torch.float32)[None, :]
                            else:
                                x_final_in = xc
                            xq_final = _quant_dequant_hf8(
                                x_final_in, _as_final.to(device=xc.device), per_tensor=True
                            )
                            _row["a_final"].update(x_final_in, xq_final)
                        else:
                            x_final_in = xc
                            xq_final = None

                        xq_mx = _quant_dequant_mxfp8(xc, share_scale_128=True)
                        if xq_mx is not None:
                            _row["a_mx32"].update(xc, xq_mx)

                        y_ref = xc @ _w_ref.t()
                        _row["out_dc_dyn"].update(y_ref, xq_dyn @ _w_dc.t())
                        if _as_dc is not None:
                            _row["out_dc"].update(y_ref, xq_dc @ _w_dc.t())
                        if xq_final is not None:
                            y_final_ref = y_ref if _sw_role != "gate_up" else (x_final_in @ _w_final_ref.t())
                            _row["out_final"].update(y_final_ref, xq_final @ _w_final.t())
                        if xq_mx is not None and _w_mx is not None:
                            _row["out_mx32"].update(y_ref, xq_mx @ _w_mx.t())
            return _orig(layer, x)

        mod.quant.apply = _wrapped_apply
        patched_quant.append((mod.quant, orig_apply))

    # 3. Attention & GDN SQNR instrumentation (wrapping stage modules / ops cleanly)
    attn_stats: dict[str, dict[str, _SqnrCollector]] = {}
    gdn_stats: dict[str, dict[str, _SqnrCollector]] = {}
    gdn_pre_hooks: list[Any] = []

    def _get_acc(store, name, keys):
        if name not in store:
            store[name] = {k: _SqnrCollector() for k in keys}
        return store[name]

    # Hook VisionTower attention
    if hasattr(model, "vision") and hasattr(model.vision, "blocks"):
        for idx, blk in enumerate(model.vision.blocks):
            if hasattr(blk, "_varlen_attention"):
                orig_fn = blk._varlen_attention
                name = f"vision.blocks.{idx}.attn"
                acc = _get_acc(attn_stats, name, ("q_hf8", "k_hf8", "v_hf8", "out_hf8", "q_mx", "k_mx", "v_mx"))

                def _wrap_varlen(q, k, v, cu, _orig=orig_fn, _acc=acc):
                    out_ref = _orig(q, k, v, cu)
                    with torch.no_grad():
                        out_hf8 = hf8_ref.varlen_attention(q, k, v, cu)
                        _acc["q_hf8"].update(q, _quant_dequant_hf8(q, None, per_tensor=True))
                        _acc["k_hf8"].update(k, _quant_dequant_hf8(k, None, per_tensor=True))
                        _acc["v_hf8"].update(v, _quant_dequant_hf8(v, None, per_tensor=True))
                        _acc["out_hf8"].update(out_ref, out_hf8)
                        qm = _quant_dequant_mxfp8(q, share_scale_128=True)
                        if qm is not None:
                            _acc["q_mx"].update(q, qm)
                            _acc["k_mx"].update(k, _quant_dequant_mxfp8(k, share_scale_128=True))
                            _acc["v_mx"].update(v, _quant_dequant_mxfp8(v, share_scale_128=True))
                    return out_ref

                blk._varlen_attention = _wrap_varlen

    # Hook Prefill & Action attention and GDN
    for stack_name in ("prefill_layers", "action_layers"):
        stack = getattr(model, stack_name, None)
        if stack is None:
            continue
        for idx, layer in enumerate(stack):
            # WallOSS05 DecoderLayer
            if hasattr(layer, "_causal_attention"):
                orig_c = layer._causal_attention
                name = f"{stack_name}.{idx}.attn"
                acc = _get_acc(attn_stats, name, ("q_hf8", "k_hf8", "v_hf8", "out_hf8", "q_mx", "k_mx", "v_mx"))

                def _wrap_causal(q, k, v, _orig=orig_c, _acc=acc):
                    out_ref = _orig(q, k, v)
                    with torch.no_grad():
                        if q.ndim == 4 and k.ndim == 4:
                            out_hf8 = hf8_ref.causal_attention(q, k, v)
                            _acc["q_hf8"].update(q, _quant_dequant_hf8(q, None, per_tensor=True))
                            _acc["k_hf8"].update(k, _quant_dequant_hf8(k, None, per_tensor=True))
                            _acc["v_hf8"].update(v, _quant_dequant_hf8(v, None, per_tensor=True))
                            _acc["out_hf8"].update(out_ref, out_hf8)
                            qm = _quant_dequant_mxfp8(q, share_scale_128=True)
                            if qm is not None:
                                _acc["q_mx"].update(q, qm)
                                _acc["k_mx"].update(k, _quant_dequant_mxfp8(k, share_scale_128=True))
                                _acc["v_mx"].update(v, _quant_dequant_mxfp8(v, share_scale_128=True))
                    return out_ref

                layer._causal_attention = _wrap_causal

            if hasattr(layer, "_action_attention"):
                orig_a = layer._action_attention
                name = f"{stack_name}.{idx}.attn"
                acc = _get_acc(attn_stats, name, ("q_hf8", "k_hf8", "v_hf8", "out_hf8", "q_mx", "k_mx", "v_mx"))

                def _wrap_action_attn(q, k, v, kp, vp, num_pinned, prompt_lengths=None, _orig=orig_a, _acc=acc):
                    out_ref = _orig(q, k, v, kp, vp, num_pinned, prompt_lengths)
                    with torch.no_grad():
                        out_hf8 = hf8_ref.action_attention(q, k, v, kp, vp, num_pinned, prompt_lengths)
                        _acc["q_hf8"].update(q, _quant_dequant_hf8(q, None, per_tensor=True))
                        _acc["k_hf8"].update(k, _quant_dequant_hf8(k, None, per_tensor=True))
                        _acc["v_hf8"].update(v, _quant_dequant_hf8(v, None, per_tensor=True))
                        _acc["out_hf8"].update(out_ref, out_hf8)
                        qm = _quant_dequant_mxfp8(q, share_scale_128=True)
                        if qm is not None:
                            _acc["q_mx"].update(q, qm)
                            _acc["k_mx"].update(k, _quant_dequant_mxfp8(k, share_scale_128=True))
                            _acc["v_mx"].update(v, _quant_dequant_mxfp8(v, share_scale_128=True))
                    return out_ref

                layer._action_attention = _wrap_action_attn

            if hasattr(layer, "_joint_attention"):
                orig_j = layer._joint_attention
                name = f"{stack_name}.{idx}.attn"
                acc = _get_acc(attn_stats, name, ("q_hf8", "k_hf8", "v_hf8", "out_hf8", "q_mx", "k_mx", "v_mx"))

                def _wrap_joint(q, k, v, kp, vp, mask, _orig=orig_j, _acc=acc):
                    out_ref = _orig(q, k, v, kp, vp, mask)
                    with torch.no_grad():
                        out_hf8 = hf8_ref.masked_joint_attention(q, k, v, kp, vp, mask)
                        _acc["q_hf8"].update(q, _quant_dequant_hf8(q, None, per_tensor=True))
                        _acc["k_hf8"].update(k, _quant_dequant_hf8(k, None, per_tensor=True))
                        _acc["v_hf8"].update(v, _quant_dequant_hf8(v, None, per_tensor=True))
                        _acc["out_hf8"].update(out_ref, out_hf8)
                        qm = _quant_dequant_mxfp8(q, share_scale_128=True)
                        if qm is not None:
                            _acc["q_mx"].update(q, qm)
                            _acc["k_mx"].update(k, _quant_dequant_mxfp8(k, share_scale_128=True))
                            _acc["v_mx"].update(v, _quant_dequant_mxfp8(v, share_scale_128=True))
                    return out_ref

                layer._joint_attention = _wrap_joint

            # WallOSS10Nano GatedDeltaNet: production quantize_alpha_beta=False switch ablation at in_a/in_b
            # Linear projection boundary with shared q,k,v and identical BF16 recurrence on both arms.
            mixer = getattr(layer, "mixer", None)
            if mixer is not None and hasattr(mixer, "_delta_rule"):
                orig_gdn = mixer._delta_rule
                name = f"{stack_name}.{idx}.gdn"
                acc = _get_acc(
                    gdn_stats,
                    name,
                    (
                        "q_hf8", "k_hf8", "v_hf8", "g_hf8", "beta_hf8",
                        "out_inab_hf8", "out_hf8rec_gbeta_unquant", "out_hf8rec_gbeta_qdq",
                    ),
                )
                cap: dict[str, Any] = {"x": None}
                in_a = getattr(mixer, "in_a", None)
                in_b = getattr(mixer, "in_b", None)
                pre_target = in_a if in_a is not None else in_b
                if pre_target is not None and hasattr(pre_target, "register_forward_pre_hook"):
                    def _capture_inab_x(_mod, args, _cap=cap):
                        if args and torch.is_tensor(args[0]):
                            _cap["x"] = args[0].detach()
                    gdn_pre_hooks.append(pre_target.register_forward_pre_hook(_capture_inab_x))

                def _wrap_gdn(q, k, v, g, beta, _orig=orig_gdn, _acc=acc, _mixer=mixer, _cap=cap):
                    out_ref = _orig(q, k, v, g, beta)
                    with torch.no_grad():
                        _acc["q_hf8"].update(q, _quant_dequant_hf8(q, None, per_tensor=True))
                        _acc["k_hf8"].update(k, _quant_dequant_hf8(k, None, per_tensor=True))
                        _acc["v_hf8"].update(v, _quant_dequant_hf8(v, None, per_tensor=True))
                        _acc["g_hf8"].update(g, _quant_dequant_hf8(g, None, per_tensor=True))
                        _acc["beta_hf8"].update(beta, _quant_dequant_hf8(beta, None, per_tensor=True))

                        x_cap = _cap.get("x")
                        w_a = getattr(getattr(_mixer, "in_a", None), "weight", None)
                        w_b = getattr(getattr(_mixer, "in_b", None), "weight", None)
                        if x_cap is not None and w_a is not None and w_b is not None:
                            xq_in = _quant_dequant_hf8(x_cap, None, per_tensor=True).to(w_a.dtype)
                            wq_a = _quant_dequant_hf8(w_a, None, per_tensor=True).to(w_a.dtype)
                            wq_b = _quant_dequant_hf8(w_b, None, per_tensor=True).to(w_a.dtype)
                            a_q = xq_in @ wq_a.t()
                            b_q = xq_in @ wq_b.t()
                            b_a = getattr(_mixer.in_a, "bias", None)
                            b_b = getattr(_mixer.in_b, "bias", None)
                            if b_a is not None:
                                a_q = a_q + b_a
                            if b_b is not None:
                                b_q = b_q + b_b
                            beta_q = torch.sigmoid(b_q)
                            g_q = -_mixer.A_log.float().exp() * F.softplus(a_q.float() + _mixer.dt_bias)
                            out_inab_q = _orig(q, k, v, g_q, beta_q)
                            _acc["out_inab_hf8"].update(out_ref, out_inab_q)

                        # Explicitly named simulated HF8 recurrence sensitivity (internal _hf8_bmm is quantized)
                        out_g_unq = hf8_ref.chunk_gated_delta_rule(q, k, v, g, beta, quantize_alpha_beta=False)
                        out_g_q = hf8_ref.chunk_gated_delta_rule(q, k, v, g, beta, quantize_alpha_beta=True)
                        _acc["out_hf8rec_gbeta_unquant"].update(out_ref, out_g_unq)
                        _acc["out_hf8rec_gbeta_qdq"].update(out_ref, out_g_q)
                    return out_ref

                mixer._delta_rule = _wrap_gdn

    input_proc = model.input_processor()
    try:
        with torch.no_grad():
            for req in requests:
                run_reference_stages(model, input_proc, req, device=device)
    finally:
        for q_obj, orig_apply in patched_quant:
            q_obj.apply = orig_apply
        for h in gdn_pre_hooks:
            h.remove()
        close = getattr(input_proc, "close", None)
        if close is not None:
            close()

    # Finalize serializable rows
    linear_list: list[dict[str, Any]] = []
    for mod_name, row in linear_rows.items():
        linear_list.append({
            "module_name": row["module_name"],
            "ckpt_key": row["ckpt_key"],
            "layer_type": "linear",
            "stage": row["stage"],
            "block_idx": row["block_idx"],
            "block_type": row["block_type"],
            "role": row["role"],
            "shape": row["shape"],
            "w_sqnr_hf8_direct_db": row["w_sqnr_hf8_direct_db"],
            "w_sqnr_hf8_final_db": row["w_sqnr_hf8_final_db"],
            "w_sqnr_hf8_per_channel_db": row["w_sqnr_hf8_per_channel_db"],
            "w_sqnr_mxfp8_db": row["w_sqnr_mxfp8_db"],
            "a_sqnr_hf8_direct_db": row["a_dc"].sqnr_db(),
            "a_sqnr_hf8_direct_dynamic_db": row["a_dc_dyn"].sqnr_db(),
            "a_sqnr_hf8_final_db": row["a_final"].sqnr_db(),
            "a_sqnr_hf8_per_token_db": row["a_tok"].sqnr_db(),
            "a_sqnr_mxfp8_db": row["a_mx32"].sqnr_db(),
            "out_sqnr_hf8_direct_db": row["out_dc"].sqnr_db(),
            "out_sqnr_hf8_direct_dynamic_db": row["out_dc_dyn"].sqnr_db(),
            "out_sqnr_hf8_final_db": row["out_final"].sqnr_db(),
            "out_sqnr_mxfp8_db": row["out_mx32"].sqnr_db(),
            "act_amax_max": row["amax_max"],
            "batches": row["batches"],
        })

    attn_list: list[dict[str, Any]] = []
    for name, acc in attn_stats.items():
        if acc["out_hf8"].count == 0:
            continue
        attn_list.append({
            "module_name": name,
            "layer_type": "attention",
            **classify_layer_metadata(name, "attention", layer_types=layer_types),
            "q_sqnr_hf8_db": acc["q_hf8"].sqnr_db(),
            "k_sqnr_hf8_db": acc["k_hf8"].sqnr_db(),
            "v_sqnr_hf8_db": acc["v_hf8"].sqnr_db(),
            "out_sqnr_hf8_db": acc["out_hf8"].sqnr_db(),
            "q_sqnr_mxfp8_db": acc["q_mx"].sqnr_db(),
            "k_sqnr_mxfp8_db": acc["k_mx"].sqnr_db(),
            "v_sqnr_mxfp8_db": acc["v_mx"].sqnr_db(),
        })

    gdn_list: list[dict[str, Any]] = []
    for name, acc in gdn_stats.items():
        if acc["out_hf8rec_gbeta_unquant"].count == 0:
            continue
        gdn_list.append({
            "module_name": name,
            "layer_type": "gdn",
            **classify_layer_metadata(name, "gdn", layer_types=layer_types),
            "q_sqnr_hf8_db": acc["q_hf8"].sqnr_db(),
            "k_sqnr_hf8_db": acc["k_hf8"].sqnr_db(),
            "v_sqnr_hf8_db": acc["v_hf8"].sqnr_db(),
            "g_sqnr_hf8_db": acc["g_hf8"].sqnr_db(),
            "beta_sqnr_hf8_db": acc["beta_hf8"].sqnr_db(),
            "out_sqnr_bf16rec_inab_hf8_db": acc["out_inab_hf8"].sqnr_db(),
            "out_sqnr_hf8rec_gbeta_unquant_db": acc["out_hf8rec_gbeta_unquant"].sqnr_db(),
            "out_sqnr_hf8rec_gbeta_qdq_db": acc["out_hf8rec_gbeta_qdq"].sqnr_db(),
            "recurrence_note": (
                "out_sqnr_bf16rec_inab_hf8_db uses unmodified BF16 recurrence on shared q,k,v comparing BF16 vs "
                "HF8 in_a/in_b projections; hf8rec_* rows use simulated HF8 recurrence (_hf8_bmm quantized)"
            ),
        })

    # Stage aggregates: cross-method triplets use identical common non-None row subsets per metric group
    def _mean(vals: list[float | None]) -> float | None:
        clean = [v for v in vals if v is not None]
        return sum(clean) / len(clean) if clean else None

    triplet_groups = (
        (
            "weight",
            ("w_sqnr_mxfp8_db", "w_sqnr_hf8_direct_db", "w_sqnr_hf8_final_db"),
            (("w_mxfp8_db", "w_sqnr_mxfp8_db"),
             ("w_hf8_direct_db", "w_sqnr_hf8_direct_db"),
             ("w_hf8_final_db", "w_sqnr_hf8_final_db")),
        ),
        (
            "act",
            ("a_sqnr_mxfp8_db", "a_sqnr_hf8_direct_db", "a_sqnr_hf8_final_db"),
            (("a_mxfp8_db", "a_sqnr_mxfp8_db"),
             ("a_hf8_direct_db", "a_sqnr_hf8_direct_db"),
             ("a_hf8_final_db", "a_sqnr_hf8_final_db")),
        ),
        (
            "out",
            ("out_sqnr_mxfp8_db", "out_sqnr_hf8_direct_db", "out_sqnr_hf8_final_db"),
            (("out_mxfp8_db", "out_sqnr_mxfp8_db"),
             ("out_hf8_direct_db", "out_sqnr_hf8_direct_db"),
             ("out_hf8_final_db", "out_sqnr_hf8_final_db")),
        ),
    )
    single_metrics = (
        ("w_hf8_per_channel_db", "w_sqnr_hf8_per_channel_db"),
        ("a_hf8_per_token_db", "a_sqnr_hf8_per_token_db"),
        ("a_hf8_direct_dynamic_db", "a_sqnr_hf8_direct_dynamic_db"),
        ("out_hf8_direct_dynamic_db", "out_sqnr_hf8_direct_dynamic_db"),
    )

    stage_summary: dict[str, dict[str, Any]] = {}
    for st in ("vision", "prefill", "action", "action_head", "all"):
        sub = linear_list if st == "all" else [r for r in linear_list if r["stage"] == st]
        if not sub:
            continue
        entry: dict[str, Any] = {"count": len(sub), "total_candidates": len(sub)}
        for gname, group_row_keys, summary_pairs in triplet_groups:
            common_rows = [r for r in sub if all(r.get(k) is not None for k in group_row_keys)]
            n_common = len(common_rows)
            entry[f"n_common_{gname}"] = n_common
            for summary_key, _rk in summary_pairs:
                entry[summary_key] = _mean([r[_rk] for r in common_rows])
                # Sample size behind each reported triplet mean (equals n_common_{gname}; all None iff n_common == 0)
                entry[f"{summary_key}_n_valid"] = n_common
        for summary_key, row_key in single_metrics:
            vals = [r[row_key] for r in sub if r.get(row_key) is not None]
            entry[summary_key] = _mean(vals)
            entry[f"{summary_key}_n_valid"] = len(vals)
        stage_summary[st] = entry

    return {
        "model": model_name,
        "checkpoint": str(checkpoint),
        "num_requests": len(requests),
        "direct_act_mode": "static_calibrated" if direct_static_mode else "dynamic_per_batch",
        "direct_checkpoint": str(direct_checkpoint) if direct_checkpoint is not None else None,
        "stage_summary": stage_summary,
        "linear_layers": linear_list,
        "attention_layers": attn_list,
        "gdn_layers": gdn_list,
        "gdn_sqnr_note": (
            "out_sqnr_bf16rec_inab_hf8_db measures the quantize_alpha_beta production switch (HF8 in_a/in_b "
            "projection + BF16 recurrence on shared q,k,v vs BF16 projection arm); "
            "out_sqnr_hf8rec_gbeta_unquant_db and out_sqnr_hf8rec_gbeta_qdq_db use simulated HF8 recurrence "
            "where internal _hf8_bmm matmuls are also HF8-quantized (not the production quantize_alpha_beta switch)."
        ),
    }


def write_sqnr_outputs(result: dict[str, Any], out_json: Path, out_csv: Path | None = None) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        rows = result["linear_layers"]
        if rows:
            fieldnames = list(rows[0].keys())
            with out_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["wall-oss-0.5", "wall-oss-1.0-nano"])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--final-checkpoint", type=Path, default=None)
    parser.add_argument("--final-summary", type=Path, default=None)
    parser.add_argument("--direct-checkpoint", type=Path, default=None)
    parser.add_argument("--direct-summary", type=Path, default=None)
    parser.add_argument("--requests", nargs="+", required=True)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--device", default="npu")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args(argv)

    reqs = load_calib_requests(args.requests, max_requests=args.num_samples)
    res = evaluate_sqnr(
        model_name=args.model,
        checkpoint=args.checkpoint,
        requests=reqs,
        device_str=args.device,
        final_checkpoint=args.final_checkpoint,
        final_summary=args.final_summary,
        direct_checkpoint=args.direct_checkpoint,
        direct_summary=args.direct_summary,
    )
    write_sqnr_outputs(res, args.out_json, args.out_csv)
    print(f"[{args.model} SQNR] summary={json.dumps(res['stage_summary'].get('all', {}), indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
