"""Hierarchical Trajectory-Aware Error Compensation (HTEC) for Per-Tensor Static HiFP8 (Ascend 950DT exclusive).

References CANN's official quantization toolkit msModelSlim (https://gitcode.com/Ascend/msmodelslim:
AntiOutlier/FlexSmoothQuant, GPTQ/AutoRound, and fa3_quant) and cann/ops-nn (https://gitcode.com/cann/ops-nn),
extending them to XInfer's three-stage VLA architecture (Vision ViT + VLM/GDN Prefill + multi-step
flow-matching Action Expert, plus HiFP8 Cube Attention on WALL-OSS-1.0-Nano) while preserving the
exact same schema-v1 per-tensor static checkpoint layout and zero additional runtime inference cost:

- Tier 0 (Pre-pass): full tapered log-grid weight scale initialization, runtime-tied scale grouping
  for merged projections (QKV and GDN in_qkv+in_z), exact algebraic post-Norm SmoothQuant channel
  migration, and jointly-gated SwiGLU (up_proj / s, down_proj * s) outlier balancing.
- Tier 1 (Stage 1): closed-form Ridge-Hessian activation-residual pre-compensation and AutoRound
  layer-group output reconstruction with QDrop stochastic activation fake-quantization and an
  explicit per-layer Weight-SQNR trust-region projection.
- Tier 2 (Stage 2): staged end-to-end STE trajectory distillation (2a: Vision+Prefill -> prompt KV;
  2b: unrolled multi-step flow-matching Action Expert in normalized active-DOF coordinates with
  outlier-robust L1 + SmoothL1 trajectory/velocity losses; 2c: post-rounding closed-form Picard
  Huber-IRLS readout calibration) against the frozen BF16 teacher over disjoint trajectories.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xinfer import ops  # noqa: E402
from xinfer.loader import SafetensorsCheckpoint  # noqa: E402
from xinfer.models.interface import StageBatch  # noqa: E402
from xinfer.models.layers.basic import Linear  # noqa: E402
from xinfer.models.layers.quantization.hifp8 import QUANT_CONFIG_FILE  # noqa: E402
from xinfer.models.layers.rotary import mrope_cos_sin  # noqa: E402
from xinfer.models.processing import view_inputs  # noqa: E402
from xinfer.models.registry import get_model_class  # noqa: E402
from xinfer.models.wall_oss_0_5.model import FLOW_TIME_SCALE as W05_FLOW_SCALE  # noqa: E402
from xinfer.models.wall_oss_0_5.model import left_align_prompts  # noqa: E402
from xinfer.models.wall_oss_0_5.model import weight_mapping as wall05_weight_mapping  # noqa: E402
from xinfer.models.wall_oss_1_0_nano.model import weight_mapping as nano_weight_mapping  # noqa: E402
from xinfer.models.wallx.qwen35 import prompt_keep_mask, text_rope_tables  # noqa: E402
from xinfer.ops.reference import hifloat8 as hf8_ref  # noqa: E402
from xinfer.platforms import resolve_platform  # noqa: E402

try:
    import torch_npu
except ImportError:
    torch_npu = None

MIN_SCALE = 1e-12


def _fast_hf8_quant(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Fast silicon-exact HiFloat8 encoding: hardware ``torch_npu.npu_quantize`` on NPU, LUT on CUDA/CPU."""
    s32 = scale.detach().to(device=x.device, dtype=torch.float32).clamp_min(MIN_SCALE).reshape(1)
    if x.device.type == "npu" and torch_npu is not None and callable(getattr(torch_npu, "npu_quantize", None)):
        return torch_npu.npu_quantize(
            x.detach().to(torch.bfloat16), s32, None, torch_npu.hifloat8, -1, True
        ).view(torch.uint8)
    return hf8_ref.quantize_values(x.detach().to(torch.float32), scale=s32, per_tensor=True)[0]


def _fast_hf8_qd(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Quantize-dequantize ``x`` in FP32 using ``_fast_hf8_quant`` + LUT decode."""
    s32 = scale.detach().to(device=x.device, dtype=torch.float32).clamp_min(MIN_SCALE).reshape(1)
    return hf8_ref.dequantize(_fast_hf8_quant(x, s32), s32)


@torch.no_grad()
def _fast_quantize_weight_mse(w: torch.Tensor, *, steps: int = 41) -> tuple[torch.Tensor, torch.Tensor]:
    """Full tapered log+core MSE per-tensor weight scale search accelerated by ``_fast_hf8_quant``."""
    w32 = w.detach().to(torch.float32)
    t_amax = float(w32.abs().amax().item())
    if t_amax <= 0.0:
        z = torch.zeros((1,), device=w32.device, dtype=torch.float32)
        return _fast_hf8_quant(w32, torch.ones_like(z)), z

    s_amax16 = t_amax / hf8_ref.HIFLOAT8_DYN_MAX
    if steps <= 1:
        cands = [s_amax16]
    else:
        flat_abs = w32.abs().reshape(-1)
        if flat_abs.numel() > 1_000_000:
            flat_abs = flat_abs[:: max(1, flat_abs.numel() // 1_000_000)]
        q999 = float(torch.quantile(flat_abs, 0.999).item())
        s_core_lo = s_amax16 * 0.40
        s_lo = max(
            t_amax / 2048.0,
            min(s_core_lo, (q999 / hf8_ref.HIFLOAT8_DYN_MAX) * 0.35 if q999 > 0.0 else t_amax / 2048.0),
        )
        if s_lo < s_core_lo * 0.98 and steps >= 6:
            n_tail = max(2, steps // 3)
            n_core = steps - n_tail
            tail = torch.exp(torch.linspace(math.log(s_lo), math.log(s_core_lo), n_tail)).tolist()
            core = torch.linspace(s_core_lo, s_amax16 * 1.05, n_core).tolist()
            cands = sorted(set(tail + core + [s_amax16]))
        else:
            cands = sorted(set(torch.linspace(s_core_lo, s_amax16 * 1.05, steps).tolist() + [s_amax16]))

    best_err, best_s, best_q = None, None, None
    for sv in cands:
        st = torch.tensor([sv], device=w32.device, dtype=torch.float32)
        q = _fast_hf8_quant(w32, st)
        err = float((hf8_ref.dequantize(q, st) - w32).square().sum().item())
        if best_err is None or err < best_err:
            best_err, best_s, best_q = err, st, q
    return best_q, best_s


def _sqnr_db(ref: torch.Tensor, approx: torch.Tensor) -> float:
    r, a = ref.detach().to(torch.float64), approx.detach().to(torch.float64)
    sig = float((r * r).sum().item())
    err = float(((r - a) * (r - a)).sum().item())
    return 100.0 if err <= 1e-30 else 10.0 * math.log10(max(sig, 1e-30) / err)


def _balanced_rel_mse(y_ref: torch.Tensor, y_hat: torch.Tensor) -> torch.Tensor:
    """Differentiable balanced global + per-token relative output MSE."""
    dy2 = (y_ref - y_hat).square().sum(dim=-1)
    row_e = y_ref.square().sum(dim=-1).clamp_min(1e-12)
    glob = dy2.sum() / row_e.sum().clamp_min(1e-12)
    return 0.5 * glob + 0.5 * (dy2 / row_e).mean()


class _HF8STEQuantFn(torch.autograd.Function):
    """Memory-minimal silicon-exact HiFloat8 STE (saves only BF16 ``x`` and ``x_q`` for LSQ scale grad)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        s32 = scale.detach().to(device=x.device, dtype=torch.float32).clamp_min(MIN_SCALE).reshape(1)
        x_q = _fast_hf8_qd(x, s32).to(x.dtype)
        ctx.save_for_backward(x.detach().to(torch.bfloat16), x_q.detach().to(torch.bfloat16), s32)
        ctx.orig_dtype = x.dtype
        ctx.scale_dtype = scale.dtype
        ctx.scale_shape = scale.shape
        return x_q

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_bf16, xq_bf16, s32 = ctx.saved_tensors
        go32 = grad_out.to(torch.float32)
        x32 = x_bf16.to(torch.float32)
        in_range = x32.abs() <= (hf8_ref.HIFLOAT8_MAX * s32)
        grad_x = torch.where(in_range, go32, torch.zeros_like(go32)).to(ctx.orig_dtype)
        # Exact LSQ scale gradient: d(s * round(x/s))/ds = (x_q - x) / s inside dynamic range.
        diff = (xq_bf16.to(torch.float32) - torch.where(in_range, x32, xq_bf16.to(torch.float32)))
        grad_s = ((go32 * diff).sum() / s32).reshape(ctx.scale_shape).to(ctx.scale_dtype)
        return grad_x, grad_s


def hf8_ste_fake_quant(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Silicon-exact HiFloat8 fake quantization with STE on ``x`` and LSQ gradient on ``scale``."""
    return _HF8STEQuantFn.apply(x, scale)


def _hf8_ste_dynamic_quant(x: torch.Tensor) -> torch.Tensor:
    """Dynamic per-tensor ``amax / 16`` HiFloat8 STE fake-quantization (for Q/K/V Cube Attention)."""
    with torch.no_grad():
        amax = x.detach().to(torch.float32).abs().amax()
        s = (amax / hf8_ref.HIFLOAT8_DYN_MAX).clamp_min(MIN_SCALE).reshape(1)
    return hf8_ste_fake_quant(x, s)


def _hf8_ste_cube_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, mask: torch.Tensor | None = None, causal: bool = False
) -> torch.Tensor:
    """Differentiable STE simulation of Ascend 950DT HiFP8 Cube Attention (``[B, H, Q, D]``)."""
    if k.shape[1] != q.shape[1]:
        groups = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    qf = _hf8_ste_dynamic_quant(q).to(torch.float32)
    kf = _hf8_ste_dynamic_quant(k).to(torch.float32)
    vf = _hf8_ste_dynamic_quant(v).to(torch.float32)
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    if causal:
        l_q = q.shape[2]
        cmask = torch.ones((1, 1, l_q, l_q), dtype=torch.bool, device=q.device).tril()
        scores = scores.masked_fill(~cmask, float("-inf"))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf")) if mask.dtype == torch.bool else scores + mask.float()
    empty = (scores == float("-inf")).all(dim=-1, keepdim=True) if (mask is not None or causal) else None
    probs = scores.masked_fill(empty, 0.0).softmax(dim=-1) if empty is not None else scores.softmax(dim=-1)
    p_scale = torch.tensor([1.0 / hf8_ref.HIFLOAT8_DYN_MAX], device=q.device, dtype=torch.float32)
    pf = hf8_ste_fake_quant(probs.to(q.dtype), p_scale).to(torch.float32)
    out = torch.matmul(pf, vf).to(q.dtype)
    return out if empty is None else out.masked_fill(empty, 0.0)


@torch.no_grad()
def project_weight_trust_region(
    w_cand: torch.Tensor, w_ref: torch.Tensor, w_scale: torch.Tensor, *, min_w_sqnr_db: float = 31.54
) -> torch.Tensor:
    """Project ``w_cand`` toward ``w_ref`` so quantized ``SQNR(w_ref, dequant(Q(w_cand))) >= target``."""
    w32 = w_cand.detach().to(torch.float32)
    r32 = w_ref.detach().to(torch.float32)
    s32 = w_scale.detach().to(device=w32.device, dtype=torch.float32).clamp_min(MIN_SCALE).reshape(1)

    def _q_sqnr(mat: torch.Tensor) -> float:
        return _sqnr_db(r32, _fast_hf8_qd(mat, s32))

    base_sqnr = _q_sqnr(r32)
    target = min(min_w_sqnr_db, base_sqnr - 0.01)
    if _q_sqnr(w32) >= target:
        return w32
    lo, hi = 0.0, 1.0
    delta = w32 - r32
    best = r32
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        trial = r32 + mid * delta
        if _q_sqnr(trial) >= target:
            best = trial
            lo = mid
        else:
            hi = mid
    return best


def runtime_weight_groups(modules: dict[str, Linear], model_name: str) -> list[tuple[str, ...]]:
    """Group quantized modules whose checkpoint keys are merged into one runtime tensor by ``loader/hifp8.py``."""
    used: set[str] = set()
    groups: list[tuple[str, ...]] = []
    if model_name == "wall-oss-1.0-nano":
        for name in sorted(modules):
            if name in used:
                continue
            if name.endswith(".mixer.in_qkv"):
                sib = f"{name[:-6]}in_z"
                if sib in modules:
                    groups.append((name, sib))
                    used.update((name, sib))
                    continue
            if name.endswith(".q_proj"):
                stem = name[:-6]
                k_name, v_name = f"{stem}k_proj", f"{stem}v_proj"
                if k_name in modules and v_name in modules:
                    groups.append((name, k_name, v_name))
                    used.update((name, k_name, v_name))
                    continue
    for name in sorted(modules):
        if name not in used:
            groups.append((name,))
            used.add(name)
    return groups


@dataclass
class _NormGroup:
    norm_name: str
    norm_mod: torch.nn.Module
    kind: str  # "rms" | "zc_rms" | "layernorm"
    tile_repeat: int
    consumers: tuple[str, ...]
    aux_bf16: tuple[str, ...] = ()


def _collect_norm_groups(model: torch.nn.Module, modules: dict[str, Linear], model_name: str) -> list[_NormGroup]:
    named = dict(model.named_modules())
    groups: list[_NormGroup] = []

    def _add(norm_name: str, kind: str, tile_repeat: int, consumers: list[str], aux: list[str] | None = None):
        if norm_name not in named:
            return
        valid_c = tuple(c for c in consumers if c in modules)
        valid_a = tuple(a for a in (aux or []) if a in named and isinstance(named[a], Linear))
        if valid_c:
            groups.append(_NormGroup(norm_name, named[norm_name], kind, tile_repeat, valid_c, valid_a))

    if model_name == "wall-oss-0.5":
        for i in range(len(model.vision.blocks)):
            _add(f"vision.blocks.{i}.norm1", "rms", 1, [f"vision.blocks.{i}.qkv"])
            _add(f"vision.blocks.{i}.norm2", "rms", 1, [f"vision.blocks.{i}.mlp.gate_up"])
        _add("vision.merger.norm", "rms", model.vision.config.spatial_merge_size ** 2, ["vision.merger.fc1"])
        for stack in ("prefill_layers", "action_layers"):
            for i in range(len(getattr(model, stack))):
                _add(f"{stack}.{i}.input_norm", "rms", 1, [f"{stack}.{i}.qkv"])
                _add(f"{stack}.{i}.post_norm", "rms", 1, [f"{stack}.{i}.mlp.gate_up"])
    else:
        for i in range(len(model.vision.blocks)):
            _add(f"vision.blocks.{i}.norm1", "layernorm", 1, [f"vision.blocks.{i}.qkv"])
            _add(f"vision.blocks.{i}.norm2", "layernorm", 1, [f"vision.blocks.{i}.fc1"])
        _add("vision.merger.norm", "layernorm", model.vision.config.spatial_merge_size ** 2, ["vision.merger.fc1"])
        for i, layer in enumerate(model.prefill_layers):
            if layer.linear:
                _add(
                    f"prefill_layers.{i}.input_norm", "zc_rms", 1,
                    [f"prefill_layers.{i}.mixer.in_qkv", f"prefill_layers.{i}.mixer.in_z"],
                    aux=[f"prefill_layers.{i}.mixer.in_a", f"prefill_layers.{i}.mixer.in_b"],
                )
            else:
                _add(
                    f"prefill_layers.{i}.input_norm", "zc_rms", 1,
                    [f"prefill_layers.{i}.mixer.q_proj", f"prefill_layers.{i}.mixer.k_proj",
                     f"prefill_layers.{i}.mixer.v_proj"],
                )
            _add(f"prefill_layers.{i}.post_norm", "zc_rms", 1, [f"prefill_layers.{i}.mlp.gate_up"])
    return groups


@torch.no_grad()
def _solve_compensated_act_scale(
    samples: torch.Tensor, w32: torch.Tensor, w_deq: torch.Tensor, act_amax: float, *, steps: int = 32
) -> torch.Tensor:
    """Select static per-tensor ``act_scale`` minimizing balanced output MSE with an Activation-SQNR floor."""
    s_min = max(act_amax / 128.0, MIN_SCALE)
    s_amax16 = max(act_amax / hf8_ref.HIFLOAT8_DYN_MAX, MIN_SCALE)
    s_max = max(act_amax / 8.0, s_amax16)
    flat_abs = samples.abs().reshape(-1)
    if flat_abs.numel() > 1_000_000:
        flat_abs = flat_abs[:: max(1, flat_abs.numel() // 1_000_000)]
    q99 = float(torch.quantile(flat_abs, 0.99).item()) if flat_abs.numel() > 0 else 0.0
    s_lo = max(s_min, min(s_amax16, (q99 / hf8_ref.HIFLOAT8_DYN_MAX) * 0.25 if q99 > 0.0 else s_min))
    cands = (
        [s_amax16, s_amax16 * 1.03]
        if s_max <= s_lo * 1.01
        else sorted(set(
            torch.exp(torch.linspace(math.log(s_lo), math.log(s_max), steps)).tolist()
            + [s_amax16, s_amax16 * 1.03]
        ))
    )
    y_ref, w_deq_t = samples @ w32.t(), w_deq.t()
    scored: list[tuple[float, float, float]] = []
    max_a_sqnr = -1e9
    for sv in cands:
        st = torch.tensor([sv], dtype=torch.float32, device=samples.device)
        a_deq = _fast_hf8_qd(samples, st)
        a_sqnr = _sqnr_db(samples, a_deq)
        if a_sqnr > max_a_sqnr:
            max_a_sqnr = a_sqnr
        out_err = float(_balanced_rel_mse(y_ref, a_deq @ w_deq_t).item())
        scored.append((sv, a_sqnr, out_err))
    floor = max(max_a_sqnr - 0.12, min(max_a_sqnr - 0.02, 31.70))
    feasible = [item for item in scored if item[1] >= floor] or scored
    best_sv = min(feasible, key=lambda item: item[2])[0]
    return torch.tensor([best_sv], dtype=torch.float32, device=samples.device)


@torch.no_grad()
def _solve_tied_group_scales(
    weights: list[torch.Tensor],
    samples: torch.Tensor | None,
    act_amax: float,
    *,
    solve_act_fn: Callable | None = None,
    w_steps: int = 41,
) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
    """Solve shared per-tensor ``(weight_scale, act_scale)`` across a merged runtime weight group."""
    w_cat = torch.cat([w.detach().to(torch.float32) for w in weights], dim=0)
    _, w_scale = _fast_quantize_weight_mse(w_cat, steps=w_steps)
    w_deqs = []
    w_sqnrs = []
    for w in weights:
        w32 = w.detach().to(torch.float32)
        wd = _fast_hf8_qd(w32, w_scale)
        w_deqs.append(wd)
        w_sqnrs.append(_sqnr_db(w32, wd))
    a_val = max(act_amax / hf8_ref.HIFLOAT8_DYN_MAX, MIN_SCALE) if act_amax > 0 else 1.0
    a_scale = torch.tensor([a_val], dtype=torch.float32, device=w_cat.device)
    if samples is not None and samples.numel() > 0 and act_amax > 0.0:
        x32 = samples.to(device=w_cat.device, dtype=torch.float32)
        fn = _solve_compensated_act_scale if solve_act_fn is None else solve_act_fn
        a_scale = fn(x32, w_cat, torch.cat(w_deqs, dim=0), act_amax)
    return w_scale, a_scale, w_sqnrs


@torch.no_grad()
def apply_smooth_norm_migration(
    model: torch.nn.Module,
    modules: dict[str, Linear],
    stats: dict[str, Any],
    model_name: str,
    *,
    solve_act_fn: Callable | None = None,
    min_w_sqnr_db: float = 31.53,
    crest_threshold: float = 1.6,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
    """Apply exact algebraic post-Norm SmoothQuant migration ``(norm / s, W * s)`` when strictly beneficial."""
    named = dict(model.named_modules())
    norm_groups = _collect_norm_groups(model, modules, model_name)
    updated_norms: dict[str, torch.Tensor] = {}
    channel_scales: dict[str, torch.Tensor] = {}
    applied = 0

    for ng in norm_groups:
        primary = ng.consumers[0]
        st0 = stats.get(primary)
        if st0 is None or st0.act_chan_amax is None:
            continue
        nz = st0.act_chan_amax[st0.act_chan_amax > 0.0]
        if nz.numel() < 16 or float(nz.amax().item()) / max(float(nz.median().item()), MIN_SCALE) < crest_threshold:
            continue
        raw_s = st0.stacked()
        if raw_s is None or raw_s.numel() == 0:
            continue
        device = modules[primary].weight.device
        x32 = raw_s.to(device=device, dtype=torch.float32)
        w_list = [modules[c].weight.data.detach().to(torch.float32) for c in ng.consumers]
        w_cat = torch.cat(w_list, dim=0)
        y_ref = x32 @ w_cat.t()

        ws0, as0, _ = _solve_tied_group_scales(w_list, x32, st0.act_amax, solve_act_fn=solve_act_fn, w_steps=21)
        xq0 = _fast_hf8_qd(x32, as0)
        wq0 = _fast_hf8_qd(w_cat, ws0)
        base_loss = float(_balanced_rel_mse(y_ref, xq0 @ wq0.t()).item())
        base_a_sqnr = _sqnr_db(x32, xq0)

        act_ch = st0.act_chan_amax.to(device=device, dtype=torch.float32).clamp_min(MIN_SCALE)
        w_ch = w_cat.abs().amax(dim=0).clamp_min(MIN_SCALE)
        if ng.tile_repeat > 1:
            dim = act_ch.numel() // ng.tile_repeat
            act_base = act_ch.view(ng.tile_repeat, dim).amax(dim=0)
            w_base = w_ch.view(ng.tile_repeat, dim).amax(dim=0)
        else:
            act_base, w_base = act_ch, w_ch

        best_loss = base_loss * 0.992
        best_s: torch.Tensor | None = None
        for alpha in (0.15, 0.30, 0.45, 0.60):
            s_raw = (act_base.pow(alpha) / w_base.pow(1.0 - alpha)).clamp(0.25, 8.0)
            s_raw = (s_raw / torch.exp(s_raw.log().mean())).clamp(0.25, 8.0)
            s_full = s_raw.repeat(ng.tile_repeat) if ng.tile_repeat > 1 else s_raw
            w_scaled = [w * s_full[None, :] for w in w_list]
            x_scaled = x32 / s_full[None, :]
            amax_scaled = float((act_ch / s_full).amax().item())
            ws, as_, w_sqnrs = _solve_tied_group_scales(
                w_scaled, x_scaled, amax_scaled, solve_act_fn=solve_act_fn, w_steps=21
            )
            if min(w_sqnrs) < min_w_sqnr_db:
                continue
            xq = _fast_hf8_qd(x_scaled, as_)
            if _sqnr_db(x_scaled, xq) < max(base_a_sqnr - 0.03, min(base_a_sqnr, 31.62)):
                continue
            wq = _fast_hf8_qd(torch.cat(w_scaled, dim=0), ws)
            loss = float(_balanced_rel_mse(y_ref, xq @ wq.t()).item())
            if loss < best_loss:
                best_loss, best_s = loss, s_raw

        if best_s is None:
            continue

        s_full = best_s.repeat(ng.tile_repeat) if ng.tile_repeat > 1 else best_s
        s_cpu = s_full.cpu()
        ng.norm_mod.weight.data.copy_((ng.norm_mod.weight.data.to(torch.float32) / best_s).to(ng.norm_mod.weight.dtype))
        updated_norms[f"{ng.norm_name}.weight"] = ng.norm_mod.weight.data.detach().clone()
        if ng.kind == "layernorm" and getattr(ng.norm_mod, "bias", None) is not None:
            ng.norm_mod.bias.data.copy_((ng.norm_mod.bias.data.to(torch.float32) / best_s).to(ng.norm_mod.bias.dtype))
            updated_norms[f"{ng.norm_name}.bias"] = ng.norm_mod.bias.data.detach().clone()
        for c in ng.consumers:
            mod = modules[c]
            mod.weight.data.copy_((mod.weight.data.to(torch.float32) * s_full[None, :]).to(mod.weight.dtype))
            channel_scales[c] = s_cpu.clone()
            stc = stats[c]
            if stc.act_chan_amax is not None:
                stc.act_chan_amax = stc.act_chan_amax / s_cpu
                stc.act_amax = float(stc.act_chan_amax.amax().item())
            stc.samples = [(smp.to(torch.float32) / s_cpu[None, :]).to(smp.dtype) for smp in stc.samples]
        for a in ng.aux_bf16:
            amod = named[a]
            amod.weight.data.copy_((amod.weight.data.to(torch.float32) * s_full[None, :]).to(amod.weight.dtype))
            updated_norms[f"{a}.weight"] = amod.weight.data.detach().clone()
        applied += 1

    return updated_norms, channel_scales, applied


@torch.no_grad()
def apply_joint_swiglu_balancing(
    modules: dict[str, Linear],
    stats: dict[str, Any],
    *,
    compute_scales_fn: Callable,
    solve_act_fn: Callable,
    crest_threshold: float = 16.0,
    min_w_sqnr_db: float = 31.48,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
    """Jointly-gated SwiGLU ``(up_proj / s, down_proj * s)`` balancing guarding BOTH ``gate_up`` and ``down``."""
    bias_rescales: dict[str, torch.Tensor] = {}
    channel_scales: dict[str, torch.Tensor] = {}
    applied = 0

    for dn_name, dn_mod in modules.items():
        if not dn_name.endswith(".mlp.down"):
            continue
        gu_name = f"{dn_name[:-5]}.gate_up"
        gu_mod, st_dn = modules.get(gu_name), stats.get(dn_name)
        if gu_mod is None or st_dn is None or st_dn.act_chan_amax is None:
            continue
        inter = dn_mod.weight.shape[1]
        if gu_mod.weight.shape[0] != 2 * inter:
            continue
        raw_s = st_dn.stacked()
        if raw_s is None or raw_s.numel() == 0:
            continue
        device = dn_mod.weight.device
        w_dn = dn_mod.weight.data.detach().to(torch.float32)
        w_gu = gu_mod.weight.data.detach().to(torch.float32)
        x_dn = raw_s.to(device=device, dtype=torch.float32)
        y_ref = x_dn @ w_dn.t()

        ws0, as0, _ = _solve_tied_group_scales([w_dn], x_dn, st_dn.act_amax, solve_act_fn=solve_act_fn, w_steps=21)
        xq0 = _fast_hf8_qd(x_dn, as0)
        wq0 = _fast_hf8_qd(w_dn, ws0)
        best_loss = float(_balanced_rel_mse(y_ref, xq0 @ wq0.t()).item()) * 0.99
        best_s: torch.Tensor | None = None

        for mwg in (1.10, 1.35, 1.75):
            s_cand = compute_scales_fn(dn_mod.weight.data, st_dn.act_chan_amax,
                                       crest_threshold=crest_threshold, max_w_growth=mwg)
            if s_cand is None:
                continue
            for power in (1.0, 0.65, 0.40):
                s_try = s_cand.pow(power).clamp(1.0, 8.0)
                if float(s_try.max().item()) <= 1.05:
                    continue
                gu_try = w_gu.clone()
                gu_try[inter:] = gu_try[inter:] / s_try[:, None]
                _, _, gu_sqnrs = _solve_tied_group_scales([gu_try], None, 0.0, solve_act_fn=solve_act_fn, w_steps=21)
                if gu_sqnrs[0] < min_w_sqnr_db:
                    continue
                dn_try = w_dn * s_try[None, :]
                x_try = x_dn / s_try[None, :]
                amax_try = float((st_dn.act_chan_amax.to(device) / s_try).amax().item())
                ws, as_, dn_sqnrs = _solve_tied_group_scales(
                    [dn_try], x_try, amax_try, solve_act_fn=solve_act_fn, w_steps=21
                )
                if dn_sqnrs[0] < min_w_sqnr_db:
                    continue
                xq = _fast_hf8_qd(x_try, as_)
                wq = _fast_hf8_qd(dn_try, ws)
                loss = float(_balanced_rel_mse(y_ref, xq @ wq.t()).item())
                if loss < best_loss:
                    best_loss, best_s = loss, s_try

        if best_s is None:
            continue
        s_cpu = best_s.cpu()
        gu_new = w_gu.clone()
        gu_new[inter:] = gu_new[inter:] / best_s[:, None]
        gu_mod.weight.data.copy_(gu_new.to(gu_mod.weight.dtype))
        if getattr(gu_mod, "bias", None) is not None:
            gb = gu_mod.bias.data.to(torch.float32).clone()
            gb[inter:] = gb[inter:] / best_s
            gu_mod.bias.data.copy_(gb.to(gu_mod.bias.dtype))
        dn_mod.weight.data.copy_((w_dn * best_s[None, :]).to(dn_mod.weight.dtype))
        st_dn.act_chan_amax = st_dn.act_chan_amax / s_cpu
        st_dn.act_amax = float(st_dn.act_chan_amax.amax().item())
        st_dn.samples = [(smp.to(torch.float32) / s_cpu[None, :]).to(smp.dtype) for smp in st_dn.samples]
        bias_rescales[gu_name] = s_cpu
        channel_scales[dn_name] = s_cpu
        channel_scales[gu_name] = s_cpu
        applied += 1

    return bias_rescales, channel_scales, applied


@torch.no_grad()
def _ridge_hessian_precomp(
    w_refs: list[torch.Tensor],
    x32: torch.Tensor,
    xq: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    min_w_sqnr_db: float,
    max_rows: int = 1024,
) -> tuple[list[torch.Tensor], float]:
    """Closed-form ridge-Hessian compensation cancelling activation quantization residual ``(X - X_q) W^T``."""
    w_cat = torch.cat(w_refs, dim=0)
    y_ref = x32 @ w_cat.t()
    wq0 = torch.cat([_fast_hf8_qd(w, w_scale) for w in w_refs], dim=0)
    best_loss = float(_balanced_rel_mse(y_ref, xq @ wq0.t()).item())
    best_ws = [w.clone() for w in w_refs]

    n_rows, in_dim = int(x32.shape[0]), int(x32.shape[1])
    if n_rows > max_rows:
        idx = torch.linspace(0, n_rows - 1, max_rows, device=x32.device).long()
        xh, xqh = x32.index_select(0, idx), xq.index_select(0, idx)
    else:
        xh, xqh = x32, xq
    res = (xh - xqh) @ w_cat.t()  # [M, Out]
    splits = [int(w.shape[0]) for w in w_refs]
    use_dual = int(xqh.shape[0]) <= in_dim
    gram = (xqh @ xqh.t() if use_dual else xqh.t() @ xqh).detach().cpu()
    diag_mean = float(gram.diagonal().mean().clamp_min(1e-6).item())
    eye = torch.eye(gram.shape[0], dtype=torch.float32)
    rhs = (res if use_dual else (xqh.t() @ res)).detach().cpu()

    for lam in (0.02, 0.10, 0.50):
        try:
            sol = torch.linalg.solve(gram + (lam * diag_mean) * eye, rhs)
        except RuntimeError:
            continue
        sol_dev = sol.to(device=x32.device, dtype=torch.float32)
        dw_t = (xqh.t() @ sol_dev) if use_dual else sol_dev  # [In, Out]
        dw_chunks = dw_t.t().split(splits, dim=0)
        proj_ws = [
            project_weight_trust_region(wr + dw, wr, w_scale, min_w_sqnr_db=min_w_sqnr_db)
            for wr, dw in zip(w_refs, dw_chunks)
        ]
        wq_c = torch.cat([_fast_hf8_qd(wp, w_scale) for wp in proj_ws], dim=0)
        loss = float(_balanced_rel_mse(y_ref, xq @ wq_c.t()).item())
        if loss < best_loss:
            best_loss = loss
            best_ws = [wp.clone() for wp in proj_ws]
    return best_ws, best_loss


def reconstruct_layer_group_autoround(
    weights_ref: list[torch.Tensor],
    samples: torch.Tensor | None,
    init_w_scale: torch.Tensor,
    init_a_scale: torch.Tensor,
    *,
    steps: int = 120,
    lr_w: float = 2.5e-3,
    lr_s: float = 5e-3,
    min_w_sqnr_db: float = 31.54,
    qdrop_prob: float = 0.3,
) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Stage-1 closed-form Ridge-Hessian + AutoRound output reconstruction keeping ``act_scale`` A-SQNR optimal."""
    w_refs = [w.detach().to(torch.float32) for w in weights_ref]
    as_fixed = init_a_scale.detach().clone()
    if samples is None or samples.numel() == 0 or steps <= 0:
        return w_refs, init_w_scale.detach().clone(), as_fixed

    device = w_refs[0].device
    x32 = samples.detach().to(device=device, dtype=torch.float32)
    as_dev = as_fixed.to(device=device, dtype=torch.float32).clamp_min(MIN_SCALE)
    ws_init_dev = init_w_scale.detach().to(device=device, dtype=torch.float32).clamp_min(MIN_SCALE)
    w_cat_ref = torch.cat(w_refs, dim=0)
    with torch.no_grad():
        y_ref = x32 @ w_cat_ref.t()
        row_e = y_ref.square().sum(dim=-1).clamp_min(1e-12)
        xq_fixed = _fast_hf8_qd(x32, as_dev)
        w_rms = [float(w.square().mean().sqrt().clamp_min(1e-6).item()) for w in w_refs]
        w_ridge, best_loss = _ridge_hessian_precomp(w_refs, x32, xq_fixed, ws_init_dev, min_w_sqnr_db=min_w_sqnr_db)
        best_state: tuple[list[torch.Tensor], torch.Tensor, torch.Tensor] = (
            [wp.clone() for wp in w_ridge], ws_init_dev.clone(), as_dev.clone()
        )

    deltas = [torch.nn.Parameter((wp - wr).clone()) for wp, wr in zip(w_ridge, w_refs)]
    log_ws = torch.nn.Parameter(ws_init_dev.log().clone())
    opt = torch.optim.Adam([
        {"params": deltas, "lr": lr_w},
        {"params": [log_ws], "lr": lr_s},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr_w * 0.05)
    gen = torch.Generator(device=device).manual_seed(0)

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        ws = log_ws.exp().clamp_min(MIN_SCALE)
        if qdrop_prob > 0.0 and step < int(steps * 0.75):
            drop_mask = (torch.rand((x32.shape[0], 1), generator=gen, device=device) < qdrop_prob).to(x32.dtype)
            x_eff = drop_mask * xq_fixed + (1.0 - drop_mask) * x32
        else:
            x_eff = xq_fixed
        w_q_list = [hf8_ste_fake_quant(wr + d, ws) for wr, d in zip(w_refs, deltas)]
        y_hat = x_eff @ torch.cat(w_q_list, dim=0).t()
        dy2 = (y_ref - y_hat).square().sum(dim=-1)
        out_loss = 0.5 * (dy2.sum() / row_e.sum().clamp_min(1e-12)) + 0.5 * (dy2 / row_e).mean()
        w_reg = sum(d.square().mean() / (rms * rms) for d, rms in zip(deltas, w_rms)) * 0.03
        loss = out_loss + w_reg
        loss.backward()
        opt.step()
        sched.step()

        with torch.no_grad():
            for d, rms in zip(deltas, w_rms):
                d.clamp_(-0.08 * rms, 0.08 * rms)
            if (step + 1) % 25 == 0 or step == steps - 1:
                ws_c = log_ws.exp().clamp_min(MIN_SCALE).detach()
                proj_ws = [
                    project_weight_trust_region(wr + d.detach(), wr, ws_c, min_w_sqnr_db=min_w_sqnr_db)
                    for wr, d in zip(w_refs, deltas)
                ]
                wq_c = torch.cat([_fast_hf8_qd(wp, ws_c) for wp in proj_ws], dim=0)
                eval_loss = float(_balanced_rel_mse(y_ref, xq_fixed @ wq_c.t()).item())
                if eval_loss < best_loss:
                    best_loss = eval_loss
                    best_state = ([wp.clone() for wp in proj_ws], ws_c.clone(), as_dev.clone())

    return best_state


def _forward_wall05_vp(model, dev_in: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Vision + Prefill reference forward for WALL-OSS-0.5 -> ``(vis_out, prompt_kv)``."""
    layout = dict(
        positions=dev_in["vision_positions"],
        window_index=dev_in["vision_window_index"],
        reverse_index=dev_in["vision_reverse_index"],
        cu_window=dev_in["vision_cu_window"],
        cu_full=dev_in["vision_cu_full"],
    )
    vis_out = model.vision(model.image_pack(view_inputs(dev_in)), layout, torch.bfloat16)
    p = int(dev_in["prompt_len"])
    h = model.embed_tokens[dev_in["input_ids"][:, :p]].clone()
    h[0, dev_in["image_token_index"]] = vis_out.to(h.dtype)
    cos, sin = mrope_cos_sin(model.inv_freq, dev_in["position_ids"][:, :, :p], torch.float32)
    rope = model.rope.tables(cos, sin, h.dtype)
    ks, vs = [], []
    n_layers = len(model.prefill_layers)
    for i, layer in enumerate(model.prefill_layers):
        if i == n_layers - 1:
            _, k, v = layer.qkv_states(h, rope)
        elif torch.is_grad_enabled():
            h, k, v = grad_checkpoint(lambda h_in, _l=layer: _l(h_in, rope), h, use_reentrant=False)
        else:
            h, k, v = layer(h, rope)
        ks.append(k.transpose(1, 2))
        vs.append(v.transpose(1, 2))
    kv = torch.stack([torch.stack(ks, dim=0), torch.stack(vs, dim=0)], dim=1)
    return vis_out, kv


def _compute_trajectory_step_jumps(
    teacher_train: list[tuple[Any, Any, list[torch.Tensor], torch.Tensor]],
) -> torch.Tensor | None:
    """Compute per-column 90th-percentile within-chunk step jump ``J_j`` from BF16 teacher trajectories."""
    jumps: list[torch.Tensor] = []
    for _, _, _, z_ref in teacher_train:
        z2d = z_ref.detach().cpu().to(torch.float32).reshape(-1, z_ref.shape[-1])
        if z2d.shape[0] > 1:
            jumps.append((z2d[1:] - z2d[:-1]).abs().max(dim=0).values)
    if not jumps:
        return None
    return torch.stack(jumps, dim=0).quantile(0.90, dim=0)


def _action_dof_weights(
    model: torch.nn.Module,
    model_name: str,
    dof_mask: torch.Tensor,
    step_jumps: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bimodal-aware sublinear physical-scale sensitivity weights across active flow DOFs.

    When any active DOF exhibits full-swing bimodal binary step transitions (``J_j > 0.35``,
    such as binary grasp switches spanning ``[-1, +1]``), returns isotropic active weights
    ``dof_mask`` so normalized flow coordinates are optimized without bimodal gain distortion.
    When all active DOFs follow smooth continuous trajectories (``max_j J_j <= 0.35``), weights
    active columns by sublinear physical range ``clip((delta / median(delta))^0.70, 0.60, 3.20)``.
    """
    m = dof_mask.to(torch.float32)
    if step_jumps is not None and bool((step_jumps > 0.35).any().item()):
        return m
    if model_name == "wall-oss-0.5":
        raw_d = model.action_delta.detach().to(device=m.device, dtype=torch.float32)
    else:
        raw_d = torch.as_tensor(model.config.action_norm.delta, device=m.device, dtype=torch.float32)
    delta = raw_d.reshape_as(m) if raw_d.numel() == m.numel() else raw_d.expand_as(m)
    active = delta[m > 0.5]
    med = float(active.median().item()) if active.numel() > 0 else 1.0
    gamma = (delta / max(med, MIN_SCALE)).clamp_min(MIN_SCALE).pow(0.70).clamp(0.60, 3.20)
    return gamma * m


def _forward_wall05_action(
    model, dev_in: dict[str, Any], kv: torch.Tensor, *, return_features: bool = False
) -> Any:
    """Differentiable multi-step Action Expert forward for WALL-OSS-0.5 in normalized ``[-1, 1]`` flow coordinates."""
    prompt_lengths = dev_in.get("prompt_kv_lengths")
    kv_act = kv
    if "prompt_valid" in dev_in:
        kv_act, prompt_lengths = left_align_prompts(kv_act, prompt_lengths, dev_in["prompt_valid"])
    device = kv_act.device
    b, h_len, d_act = 1, model.horizon, model.action_dim
    steps = int(dev_in["num_steps"])
    k_idx = torch.arange(h_len, device=device)[None]
    delay = torch.zeros((b, 1), dtype=torch.int64, device=device)
    positions = dev_in["action_position_base"].reshape(b, 1) + k_idx
    a_cos, a_sin = mrope_cos_sin(model.inv_freq, positions[None].expand(3, b, h_len), torch.float32)
    a_rope = model.action_rope.tables(a_cos, a_sin, torch.bfloat16)
    times = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=torch.float32) * W05_FLOW_SCALE
    dof_mask = dev_in["dof_mask"].to(torch.float32)
    dof_flat = dof_mask.reshape(-1, d_act)
    blend = not dev_in["dof_mask_all"]
    x = dev_in["noise"].to(torch.float32)
    v_pad = (dev_in["padding_action"].to(torch.float32) - x).reshape(-1, d_act)
    pinned_rows = delay.reshape(b)
    vels: list[torch.Tensor] = []
    h_steps: list[torch.Tensor] = []
    hbar = (
        torch.zeros((h_len, model.action_head.proj_back.weight.shape[1]), device=device, dtype=torch.float32)
        if return_features
        else None
    )
    for i in range(steps):
        tau = times[i].expand(b, h_len)
        dt = times[i + 1] - times[i]
        if return_features:
            ah = model.action_head.embed(x, tau, dof_mask).to(torch.bfloat16)
            for li, layer in enumerate(model.action_layers):
                ah, _, _ = layer(ah, a_rope, prompt_kv=(kv_act[li, 0], kv_act[li, 1]), num_pinned=pinned_rows,
                                 prompt_lengths=prompt_lengths)
            hn = model.action_norm(ah).to(torch.float32).reshape(h_len, -1)
            assert hbar is not None
            hbar = hbar + float(dt.item()) * hn
            h_steps.append(hn)
            v_out = model.action_head.proj_back(hn).reshape(-1, d_act)
            if blend:
                v_out = v_pad * (1.0 - dof_flat) + v_out * dof_flat
            v = v_out.reshape(b, h_len, d_act)
        else:
            def _step_fn(x_cur, _tau=tau):
                ah = model.action_head.embed(x_cur, _tau, dof_mask).to(torch.bfloat16)
                for li, layer in enumerate(model.action_layers):
                    ah, _, _ = layer(ah, a_rope, prompt_kv=(kv_act[li, 0], kv_act[li, 1]), num_pinned=pinned_rows,
                                     prompt_lengths=prompt_lengths)
                v_out = model.action_head.proj_back(model.action_norm(ah).to(torch.float32)).reshape(-1, d_act)
                if blend:
                    v_out = v_pad * (1.0 - dof_flat) + v_out * dof_flat
                return v_out.reshape(b, h_len, d_act)

            v = grad_checkpoint(_step_fn, x, use_reentrant=False) if torch.is_grad_enabled() else _step_fn(x)
        vels.append(v * dof_mask)
        x = x + dt * v
    z_norm = x * dof_mask
    if return_features:
        return vels, z_norm, hbar, h_steps
    return vels, z_norm


def _forward_nano_vp(model, dev_in: dict[str, Any], *, quantize_attention: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Vision + Prefill forward for WALL-OSS-1.0-Nano -> ``(vis_out, prompt_kv)``."""
    g = model.geometry
    layout = dict(
        positions=dev_in["vision_positions"],
        pos_index=dev_in["vision_pos_index"],
        pos_weight=dev_in["vision_pos_weight"],
        cu_seqlens=dev_in["vision_cu_seqlens"],
    )
    vis_out = model.vision(model.image_pack(view_inputs(dev_in)), layout, torch.bfloat16)
    p = int(dev_in["prompt_len"])
    h = model.embed_tokens[dev_in["input_ids"][:, :p]].clone()
    h[0, dev_in["image_token_index"]] = vis_out.to(h.dtype)
    cos, sin = text_rope_tables(model.inv_freq, dev_in["position_ids"][:, :, :p], g.mrope_section)
    keep = prompt_keep_mask(dev_in["prompt_valid"], p, dtype=h.dtype)
    full = g.full_attention_layers
    ks, vs = [], []
    for i, layer in enumerate(model.prefill_layers[: full[-1] + 1]):
        def _p_layer(h_in, _l=layer, _i=i):
            x_in = _l.input_norm(h_in)
            if _l.linear:
                h_mid = h_in + _l.mixer(x_in, keep)
                k_out = v_out = None
            else:
                q, k_out, v_out, gate = _l.mixer.qkv(x_in, cos, sin)
                if _i == full[-1]:
                    return h_in, k_out, v_out
                if quantize_attention:
                    o = _hf8_ste_cube_attention(
                        q.transpose(1, 2), k_out.transpose(1, 2), v_out.transpose(1, 2), causal=True
                    ).transpose(1, 2)
                else:
                    o = _l._causal_attention(q, k_out, v_out)
                h_mid = h_in + _l.mixer.output(o, gate)
            return h_mid + _l.mlp(_l.post_norm(h_mid)), k_out, v_out

        if torch.is_grad_enabled() and i < full[-1]:
            if layer.linear:
                h = grad_checkpoint(lambda h_in, _fn=_p_layer: _fn(h_in)[0], h, use_reentrant=False)
                k = v = None
            else:
                h, k, v = grad_checkpoint(_p_layer, h, use_reentrant=False)
        else:
            h, k, v = _p_layer(h)
        if k is not None:
            ks.append(k.transpose(1, 2))
            vs.append(v.transpose(1, 2))
    kv = torch.stack([torch.stack(ks, dim=0), torch.stack(vs, dim=0)], dim=1)
    return vis_out, kv


def _forward_nano_action(
    model, dev_in: dict[str, Any], kv: torch.Tensor, *, quantize_attention: bool, return_features: bool = False
) -> Any:
    """Differentiable 10-step Action Expert forward for WALL-OSS-1.0-Nano in normalized ``[-1, 1]`` flow coordinates."""
    g, c = model.geometry, model.config
    full = g.full_attention_layers
    noise, dof = dev_in["noise"].to(torch.float32), dev_in["dof_mask"].to(torch.float32)
    h_len = int(noise.shape[1])
    times = torch.linspace(0.0, 1.0, c.num_steps + 1, device=noise.device, dtype=torch.float32)
    if g.time_shift != 1.0:
        times = (g.time_shift * times) / (1.0 + (g.time_shift - 1) * times)
    times = times * g.flow_time_scale
    a_cos, a_sin = text_rope_tables(model.inv_freq, dev_in["action_positions"], g.mrope_section)
    mask = dev_in["action_mask"]
    v_padding = None if dev_in["dof_mask_all"] else dev_in["padding_action"].to(torch.float32) - noise
    z = noise
    vels: list[torch.Tensor] = []
    h_steps: list[torch.Tensor] = []
    hbar = (
        torch.zeros((h_len, model.flow_head.action_proj_back.weight.shape[1]), device=noise.device, dtype=torch.float32)
        if return_features
        else None
    )
    for step_k in range(c.num_steps):
        t = times[step_k]
        dt = times[step_k + 1] - t
        if return_features:
            cond = model.flow_head.condition(t.reshape(1))[:, None].to(torch.bfloat16)
            a = model.flow_head.embed(z, dof)
            for i, layer in enumerate(model.action_layers):
                if layer.linear:
                    a = layer(a, cond, a_cos, a_sin, None, mask)
                else:
                    slot = full.index(i)
                    pk, pv = kv[slot, 0], kv[slot, 1]
                    if not quantize_attention:
                        a = layer(a, cond, a_cos, a_sin, (pk, pv), mask)
                    else:
                        normed, gate_r = layer.input_norm(a, cond)
                        q, ak, av, gate_a = layer.attn.qkv(normed, a_cos, a_sin)
                        k_all = torch.cat([pk, ak.transpose(1, 2)], dim=2)
                        v_all = torch.cat([pv, av.transpose(1, 2)], dim=2)
                        o = _hf8_ste_cube_attention(q.transpose(1, 2), k_all, v_all, mask=mask, causal=False)
                        a = a + layer.attn.output(o.transpose(1, 2), gate_a) * gate_r
                        normed2, gate_m = layer.post_norm(a, cond)
                        a = a + layer.mlp(normed2) * gate_m
            a, _ = model.action_norm(a, cond)
            hn = a.to(torch.float32).reshape(h_len, -1)
            assert hbar is not None
            hbar = hbar + float(dt.item()) * hn
            h_steps.append(hn)
            velocity = model.flow_head.action_proj_back(a).to(torch.float32)
            if v_padding is not None:
                velocity = v_padding * (1.0 - dof) + velocity * dof
        else:
            def _step_fn(z_cur, _t=t):
                cond = model.flow_head.condition(_t.reshape(1))[:, None].to(torch.bfloat16)
                a = model.flow_head.embed(z_cur, dof)
                for i, layer in enumerate(model.action_layers):
                    if layer.linear:
                        a = layer(a, cond, a_cos, a_sin, None, mask)
                    else:
                        slot = full.index(i)
                        pk, pv = kv[slot, 0], kv[slot, 1]
                        if not quantize_attention:
                            a = layer(a, cond, a_cos, a_sin, (pk, pv), mask)
                        else:
                            normed, gate_r = layer.input_norm(a, cond)
                            q, ak, av, gate_a = layer.attn.qkv(normed, a_cos, a_sin)
                            k_all = torch.cat([pk, ak.transpose(1, 2)], dim=2)
                            v_all = torch.cat([pv, av.transpose(1, 2)], dim=2)
                            o = _hf8_ste_cube_attention(q.transpose(1, 2), k_all, v_all, mask=mask, causal=False)
                            a = a + layer.attn.output(o.transpose(1, 2), gate_a) * gate_r
                            normed2, gate_m = layer.post_norm(a, cond)
                            a = a + layer.mlp(normed2) * gate_m
                a, _ = model.action_norm(a, cond)
                vel = model.flow_head.action_proj_back(a).to(torch.float32)
                if v_padding is not None:
                    vel = v_padding * (1.0 - dof) + vel * dof
                return vel

            velocity = grad_checkpoint(_step_fn, z, use_reentrant=False) if torch.is_grad_enabled() else _step_fn(z)
        vels.append(velocity * dof)
        z = z + dt * velocity
    z_norm = z * dof
    if return_features:
        return vels, z_norm, hbar, h_steps
    return vels, z_norm


def distill_flow_trajectories(
    model: torch.nn.Module,
    model_name: str,
    modules: dict[str, Linear],
    groups: list[tuple[str, ...]],
    w_refs: dict[str, torch.Tensor],
    w_init: dict[str, torch.Tensor],
    w_scales: dict[tuple[str, ...], torch.Tensor],
    a_scales: dict[tuple[str, ...], torch.Tensor],
    train_inputs: list[dict[str, Any]],
    val_inputs: list[dict[str, Any]],
    teacher_train: list[tuple[torch.Tensor | None, torch.Tensor | None, list[torch.Tensor], torch.Tensor]],
    teacher_val: list[tuple[torch.Tensor | None, torch.Tensor | None, list[torch.Tensor], torch.Tensor]],
    *,
    quantize_attention: bool,
    epochs_vp: int = 2,
    epochs_act: int = 5,
    grad_accum: int = 4,
    lr_w_vp: float = 1e-5,
    lr_aux_vp: float = 3e-5,
    lr_w_act: float = 1.35e-5,
    lr_aux_act: float = 3e-5,
    lr_scale: float = 1e-4,
    min_w_sqnr_db: float = 31.54,
    precomputed_student_kv: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None,
    step_jumps: torch.Tensor | None = None,
) -> tuple[
    dict[str, torch.Tensor],
    dict[tuple[str, ...], torch.Tensor],
    dict[tuple[str, ...], torch.Tensor],
    dict[str, torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
]:
    """Staged end-to-end STE trajectory distillation (2a: Vision+Prefill -> KV; 2b: Action(kv_hat) -> trajectory)."""
    device = next(iter(modules.values())).weight.device
    if (epochs_vp <= 0 and epochs_act <= 0) or not train_inputs:
        kv_tr = precomputed_student_kv[0] if precomputed_student_kv is not None else []
        kv_va = precomputed_student_kv[1] if precomputed_student_kv is not None else []
        return {k: v.clone() for k, v in w_init.items()}, w_scales, a_scales, {}, kv_tr, kv_va

    fwd_vp = (
        (lambda inp: _forward_wall05_vp(model, inp))
        if model_name == "wall-oss-0.5"
        else (lambda inp: _forward_nano_vp(model, inp, quantize_attention=quantize_attention))
    )
    fwd_act = (
        (lambda inp, kv: _forward_wall05_action(model, inp, kv))
        if model_name == "wall-oss-0.5"
        else (lambda inp, kv: _forward_nano_action(model, inp, kv, quantize_attention=quantize_attention))
    )

    for p in model.parameters():
        p.requires_grad_(False)

    mod_to_grp = {name: grp for grp in groups for name in grp}
    w_refs_dev: dict[str, torch.Tensor] = {}
    delta_params: dict[str, torch.nn.Parameter] = {}
    w_rms: dict[str, float] = {}
    for name in modules:
        r32 = w_refs[name].to(device=device, dtype=torch.float32)
        w_refs_dev[name] = r32
        d0 = w_init[name].to(device=device, dtype=torch.float32) - r32
        delta_params[name] = torch.nn.Parameter(d0.clone())
        w_rms[name] = float(r32.square().mean().sqrt().clamp_min(1e-6).item())

    log_ws: dict[tuple[str, ...], torch.nn.Parameter] = {
        grp: torch.nn.Parameter(w_scales[grp].to(device=device, dtype=torch.float32).clamp_min(MIN_SCALE).log().clone())
        for grp in groups
    }
    # Keep Stage-1 A-SQNR-optimal static activation scales strictly frozen through Stage 2.
    fixed_as: dict[tuple[str, ...], torch.Tensor] = {
        grp: a_scales[grp].to(device=device, dtype=torch.float32).clamp_min(MIN_SCALE).detach().clone()
        for grp in groups
    }
    log_ws_init = {g: p.detach().clone() for g, p in log_ws.items()}

    vp_mods = [n for n in modules if not n.startswith("action_layers.")]
    act_mods = [n for n in modules if n.startswith("action_layers.")]
    vp_grps = sorted({mod_to_grp[n] for n in vp_mods})
    act_grps = sorted({mod_to_grp[n] for n in act_mods})

    vp_aux: dict[str, torch.nn.Parameter] = {}
    act_aux: dict[str, torch.nn.Parameter] = {}
    for pname, param in model.named_parameters():
        if (
            pname.startswith(("action_head.", "flow_head.", "action_norm."))
            or (".dense." in pname and ("action_layers." in pname or "action_norm." in pname))
            or (
                pname.startswith("action_layers.")
                and (
                    pname.endswith((".q_norm.weight", ".k_norm.weight"))
                    or (pname.endswith(".bias") and pname[:-5] in modules)
                )
            )
        ):
            act_aux[pname] = param
        elif vp_mods and (
            (pname.endswith(".bias") and pname[:-5] in modules)
            or (pname.startswith("prefill_layers.") and pname.endswith((".q_norm.weight", ".k_norm.weight")))
        ):
            vp_aux[pname] = param

    sample_wq_cache: dict[str, torch.Tensor] = {}
    patched: list[tuple[Any, Any]] = []
    for name, mod in modules.items():
        grp = mod_to_grp[name]
        orig_apply = mod.quant.apply

        def _ste_apply(layer, x, _name=name, _grp=grp):
            as_ = fixed_as[_grp]
            xq = hf8_ste_fake_quant(x, as_)
            wq = sample_wq_cache.get(_name)
            if wq is None:
                ws_ = log_ws[_grp].exp().clamp_min(MIN_SCALE)
                w_eff = w_refs_dev[_name] + delta_params[_name]
                wq = hf8_ste_fake_quant(w_eff, ws_).to(x.dtype)
            elif wq.dtype != x.dtype:
                wq = wq.to(x.dtype)
            bias = layer.bias.to(x.dtype) if layer.bias is not None else None
            return F.linear(xq, wq, bias)

        mod.quant.apply = _ste_apply
        patched.append((mod.quant, orig_apply))

    def _populate_act_wq_cache() -> None:
        sample_wq_cache.clear()
        for n in act_mods:
            ws_ = log_ws[mod_to_grp[n]].exp().clamp_min(MIN_SCALE)
            sample_wq_cache[n] = hf8_ste_fake_quant(w_refs_dev[n] + delta_params[n], ws_).to(torch.bfloat16)

    @torch.no_grad()
    def _project_names(names: list[str]) -> None:
        for name in names:
            grp = mod_to_grp[name]
            ws_c = log_ws[grp].exp().clamp_min(MIN_SCALE).detach()
            r32 = w_refs_dev[name]
            proj = project_weight_trust_region(
                r32 + delta_params[name].detach(), r32, ws_c, min_w_sqnr_db=min_w_sqnr_db
            )
            delta_params[name].copy_(proj - r32)

    def _warmup_cosine(step_idx: int, total_steps: int) -> float:
        warm = max(1, total_steps // 10)
        if step_idx < warm:
            return 0.1 + 0.9 * (step_idx + 1) / warm
        prog = min(1.0, (step_idx - warm) / max(1, total_steps - warm))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    def _to_dev(inp: dict[str, Any]) -> dict[str, Any]:
        return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inp.items()}

    all_aux = {**vp_aux, **act_aux}
    best_deltas: dict[str, torch.Tensor] = {k: v.detach().cpu().clone() for k, v in delta_params.items()}
    best_ws = {g: p.exp().clamp_min(MIN_SCALE).detach().clone() for g, p in log_ws.items()}
    best_as = {g: t.detach().clone() for g, t in fixed_as.items()}
    best_aux = {k: v.detach().cpu().clone() for k, v in all_aux.items()}
    student_kv_train: list[torch.Tensor] = []
    student_kv_val: list[torch.Tensor] = []

    try:
        # Sub-phase 2a: Vision + Prefill STE distillation against (vis_ref, kv_ref).
        if epochs_vp > 0 and vp_mods and precomputed_student_kv is None:
            t0 = time.perf_counter()
            for p in vp_aux.values():
                p.requires_grad_(True)
            vp_params = [delta_params[n] for n in vp_mods]
            vp_s_params = [log_ws[g] for g in vp_grps]
            opt_vp = torch.optim.AdamW([
                {"params": vp_params, "lr": lr_w_vp, "weight_decay": 0.0},
                {"params": list(vp_aux.values()), "lr": lr_aux_vp, "weight_decay": 0.0},
                {"params": vp_s_params, "lr": lr_scale, "weight_decay": 0.0},
            ])
            tot_vp = max(1, (len(train_inputs) * epochs_vp + grad_accum - 1) // grad_accum)
            sched_vp = torch.optim.lr_scheduler.LambdaLR(
                opt_vp, lr_lambda=lambda s, t=tot_vp: _warmup_cosine(s, t)
            )

            @torch.no_grad()
            def _eval_vp() -> float:
                if not val_inputs:
                    return 0.0
                err = 0.0
                for inp, (_, kv_ref, _, _) in zip(val_inputs, teacher_val):
                    assert kv_ref is not None
                    _, kv_hat = fwd_vp(_to_dev(inp))
                    kvt = kv_ref.to(device=device, dtype=torch.float32)
                    err += float(((kv_hat.to(torch.float32) - kvt).square().mean()
                                  / kvt.square().mean().clamp_min(1e-6)).item())
                return err / len(val_inputs)

            best_vp_val = _eval_vp()
            print(f"[stage2a:{model_name}] init val_kv_rel_mse={best_vp_val:.6f}", flush=True)
            opt_vp.zero_grad(set_to_none=True)
            micro = 0
            for ep in range(epochs_vp):
                order = torch.randperm(len(train_inputs), generator=torch.Generator().manual_seed(10 + ep)).tolist()
                ep_loss = 0.0
                for idx in order:
                    vis_ref, kv_ref, _, _ = teacher_train[idx]
                    assert vis_ref is not None and kv_ref is not None
                    vis_hat, kv_hat = fwd_vp(_to_dev(train_inputs[idx]))
                    kvt = kv_ref.to(device=device, dtype=torch.float32)
                    vist = vis_ref.to(device=device, dtype=torch.float32)
                    l_kv = (kv_hat.to(torch.float32) - kvt).square().mean() / kvt.square().mean().clamp_min(1e-6)
                    l_vis = (vis_hat.to(torch.float32) - vist).square().mean() / vist.square().mean().clamp_min(1e-6)
                    loss = (l_kv + 0.3 * l_vis) / grad_accum
                    loss.backward()
                    ep_loss += float(loss.item()) * grad_accum
                    micro += 1
                    if micro % grad_accum == 0 or idx == order[-1]:
                        torch.nn.utils.clip_grad_norm_(vp_params + list(vp_aux.values()) + vp_s_params, 1.0)
                        opt_vp.step()
                        sched_vp.step()
                        opt_vp.zero_grad(set_to_none=True)
                        with torch.no_grad():
                            for n in vp_mods:
                                delta_params[n].clamp_(-0.08 * w_rms[n], 0.08 * w_rms[n])
                            for g in vp_grps:
                                log_ws[g].clamp_(log_ws_init[g] - 0.05, log_ws_init[g] + 0.05)
                        if (micro // grad_accum) % 8 == 0:
                            _project_names(vp_mods)
                _project_names(vp_mods)
                v_err = _eval_vp()
                print(
                    f"[stage2a:{model_name}] ep {ep + 1}/{epochs_vp} loss={ep_loss / len(train_inputs):.6f} "
                    f"val_kv_rel_mse={v_err:.6f} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
                if v_err <= best_vp_val:
                    best_vp_val = v_err
                    for n in vp_mods:
                        best_deltas[n] = delta_params[n].detach().cpu().clone()
                    for g in vp_grps:
                        best_ws[g] = log_ws[g].exp().clamp_min(MIN_SCALE).detach().clone()
                    for k, v in vp_aux.items():
                        best_aux[k] = v.detach().cpu().clone()
            with torch.no_grad():
                for n in vp_mods:
                    delta_params[n].copy_(best_deltas[n].to(device))
                    delta_params[n].requires_grad_(False)
                for g in vp_grps:
                    log_ws[g].copy_(best_ws[g].log())
                    log_ws[g].requires_grad_(False)
                for k, p in vp_aux.items():
                    p.requires_grad_(False)
                    p.copy_(best_aux[k].to(device))
            del opt_vp, sched_vp
            if device.type == "npu" and hasattr(torch, "npu"):
                torch.npu.empty_cache()
            elif device.type == "cuda":
                torch.cuda.empty_cache()

        # Cache quantized student prompt_kv across train & val so Stage 2b directly compensates upstream KV drift!
        t_kv = time.perf_counter()
        if precomputed_student_kv is not None:
            student_kv_train, student_kv_val = precomputed_student_kv
        else:
            with torch.no_grad():
                student_kv_train = [fwd_vp(_to_dev(inp))[1].detach().cpu() for inp in train_inputs]
                student_kv_val = [fwd_vp(_to_dev(inp))[1].detach().cpu() for inp in val_inputs]
        # Offload inactive VP deltas from device before allocating Stage-2b optimizer states.
        for n in vp_mods:
            delta_params[n] = torch.nn.Parameter(best_deltas[n], requires_grad=False)
            w_refs_dev.pop(n, None)
        if device.type == "npu" and hasattr(torch, "npu"):
            torch.npu.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"[stage2b:{model_name}] ready quantized student KV in {time.perf_counter() - t_kv:.1f}s", flush=True)

        # Sub-phase 2b: Multi-step Action Expert STE distillation in normalized active-DOF flow coordinates.
        if epochs_act > 0 and act_mods:
            t1 = time.perf_counter()
            if step_jumps is None:
                step_jumps = _compute_trajectory_step_jumps(teacher_train)
            for p in act_aux.values():
                p.requires_grad_(True)
            act_params = [delta_params[n] for n in act_mods]
            act_s_params = [log_ws[g] for g in act_grps]
            for p in act_params + act_s_params:
                p.requires_grad_(True)
            opt_act = torch.optim.AdamW([
                {"params": act_params, "lr": lr_w_act, "weight_decay": 0.0},
                {"params": list(act_aux.values()), "lr": lr_aux_act, "weight_decay": 0.0},
                {"params": act_s_params, "lr": lr_scale, "weight_decay": 0.0},
            ])
            tot_act = max(1, (len(train_inputs) * epochs_act + grad_accum - 1) // grad_accum)
            sched_act = torch.optim.lr_scheduler.LambdaLR(
                opt_act, lr_lambda=lambda s, t=tot_act: _warmup_cosine(s, t)
            )

            @torch.no_grad()
            def _eval_act() -> float:
                if not val_inputs:
                    return 0.0
                _populate_act_wq_cache()
                try:
                    tot = 0.0
                    for inp, kv_c, (_, _, _, z_ref) in zip(val_inputs, student_kv_val, teacher_val):
                        di = _to_dev(inp)
                        gamma = _action_dof_weights(model, model_name, di["dof_mask"], step_jumps)
                        denom = float(gamma.sum().clamp_min(1.0).item())
                        _, z_hat = fwd_act(di, kv_c.to(device))
                        diff = (z_hat.to(torch.float32) - z_ref.to(device=device, dtype=torch.float32)) * gamma
                        tot += float(diff.abs().sum().item()) / denom
                    return tot / len(val_inputs)
                finally:
                    sample_wq_cache.clear()

            best_act_val = _eval_act()
            print(f"[stage2b:{model_name}] init val_w_l1={best_act_val:.6f}", flush=True)
            opt_act.zero_grad(set_to_none=True)
            micro = 0
            for ep in range(epochs_act):
                order = torch.randperm(len(train_inputs), generator=torch.Generator().manual_seed(100 + ep)).tolist()
                ep_loss = 0.0
                for idx in order:
                    _, _, vels_ref, z_ref = teacher_train[idx]
                    kv_dev = student_kv_train[idx].to(device)
                    di = _to_dev(train_inputs[idx])
                    gamma = _action_dof_weights(model, model_name, di["dof_mask"], step_jumps)
                    scale_norm = float(gamma.numel()) / gamma.sum().clamp_min(1.0)
                    _populate_act_wq_cache()
                    try:
                        vels_hat, z_hat = fwd_act(di, kv_dev)
                        zt = z_ref.to(device=device, dtype=torch.float32) * gamma
                        zh = z_hat.to(torch.float32) * gamma
                        l_act = scale_norm * (F.l1_loss(zh, zt) + 0.25 * F.smooth_l1_loss(zh, zt, beta=0.05))
                        l_vel = sum(
                            scale_norm * (
                                F.l1_loss(
                                    vh.to(torch.float32) * gamma, vt.to(device=device, dtype=torch.float32) * gamma
                                )
                                + 0.25 * F.smooth_l1_loss(
                                    vh.to(torch.float32) * gamma,
                                    vt.to(device=device, dtype=torch.float32) * gamma,
                                    beta=0.05,
                                )
                            )
                            for vh, vt in zip(vels_hat, vels_ref)
                        ) / max(len(vels_hat), 1)
                        loss = (l_act + 0.35 * l_vel) / grad_accum
                        loss.backward()
                    finally:
                        sample_wq_cache.clear()
                    ep_loss += float(loss.item()) * grad_accum
                    micro += 1
                    if micro % grad_accum == 0 or idx == order[-1]:
                        aux_list = list(act_aux.values())
                        torch.nn.utils.clip_grad_norm_(act_params + aux_list + act_s_params, 1.0)
                        opt_act.step()
                        sched_act.step()
                        opt_act.zero_grad(set_to_none=True)
                        with torch.no_grad():
                            for n in act_mods:
                                delta_params[n].clamp_(-0.08 * w_rms[n], 0.08 * w_rms[n])
                            for g in act_grps:
                                log_ws[g].clamp_(log_ws_init[g] - 0.05, log_ws_init[g] + 0.05)
                        if (micro // grad_accum) % 8 == 0:
                            _project_names(act_mods)
                _project_names(act_mods)
                v_mae = _eval_act()
                print(
                    f"[stage2b:{model_name}] ep {ep + 1}/{epochs_act} loss={ep_loss / len(train_inputs):.6f} "
                    f"val_w_l1={v_mae:.6f} (best={best_act_val:.6f}, {time.perf_counter() - t1:.1f}s)",
                    flush=True,
                )
                if v_mae <= best_act_val:
                    best_act_val = v_mae
                    for n in act_mods:
                        best_deltas[n] = delta_params[n].detach().cpu().clone()
                    for g in act_grps:
                        best_ws[g] = log_ws[g].exp().clamp_min(MIN_SCALE).detach().clone()
                    for k, v in act_aux.items():
                        best_aux[k] = v.detach().cpu().clone()
    finally:
        sample_wq_cache.clear()
        for qm, orig in patched:
            qm.apply = orig
        for pname, param in all_aux.items():
            param.requires_grad_(False)
            param.data.copy_(best_aux[pname].to(device))

    final_w = {
        name: (w_refs[name].detach().cpu().to(torch.float32) + best_deltas[name].cpu())
        for name in modules
    }
    return final_w, best_ws, best_as, {k: v.to(device) for k, v in best_aux.items()}, student_kv_train, student_kv_val


@torch.no_grad()
def calibrate_action_readout_irls(
    model: torch.nn.Module,
    model_name: str,
    act_modules: dict[str, Linear],
    deq_weights: dict[str, torch.Tensor],
    act_scales: dict[str, torch.Tensor],
    train_inputs: list[dict[str, Any]],
    val_inputs: list[dict[str, Any]],
    student_kv_train: list[torch.Tensor],
    student_kv_val: list[torch.Tensor],
    teacher_train: list[tuple[Any, Any, list[torch.Tensor], torch.Tensor]],
    teacher_val: list[tuple[Any, Any, list[torch.Tensor], torch.Tensor]],
    *,
    quantize_attention: bool,
    picard_steps: int = 2,
    step_jumps: torch.Tensor | None = None,
) -> tuple[str, torch.Tensor, int]:
    """Stage-2c post-rounding Picard Huber-IRLS Ridge readout calibration on ``proj_back.weight``."""
    readout_mod = model.action_head.proj_back if model_name == "wall-oss-0.5" else model.flow_head.action_proj_back
    param_name = (
        "action_head.proj_back.weight" if model_name == "wall-oss-0.5" else "flow_head.action_proj_back.weight"
    )
    export_dtype = torch.float32 if model_name == "wall-oss-0.5" else torch.bfloat16
    device = readout_mod.weight.device
    if (
        not act_modules
        or not train_inputs
        or not val_inputs
        or not student_kv_train
        or not student_kv_val
        or picard_steps <= 0
    ):
        return param_name, readout_mod.weight.data.detach().clone(), 0
    if step_jumps is None:
        step_jumps = _compute_trajectory_step_jumps(teacher_train)

    fwd_feat = (
        (lambda inp, kv: _forward_wall05_action(model, inp, kv, return_features=True))
        if model_name == "wall-oss-0.5"
        else (
            lambda inp, kv: _forward_nano_action(
                model, inp, kv, quantize_attention=quantize_attention, return_features=True
            )
        )
    )

    def _to_dev(inp: dict[str, Any]) -> dict[str, Any]:
        return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inp.items()}

    saved_w: dict[str, torch.Tensor] = {}
    patched: list[tuple[Any, Any]] = []
    for name, mod in act_modules.items():
        saved_w[name] = mod.weight.data.detach().clone()
        mod.weight.data.copy_(deq_weights[name].to(device=device, dtype=mod.weight.dtype))
        as_ = act_scales[name].to(device=device, dtype=torch.float32)
        orig_apply = mod.quant.apply

        def _q_apply(layer, x, _as=as_):
            xq = _fast_hf8_qd(x, _as).to(x.dtype)
            bias = layer.bias.to(x.dtype) if layer.bias is not None else None
            return F.linear(xq, layer.weight, bias)

        mod.quant.apply = _q_apply
        patched.append((mod.quant, orig_apply))

    def _eval_unrolled_val() -> float:
        tot = 0.0
        for inp, kv_c, (_, _, _, z_ref) in zip(val_inputs, student_kv_val, teacher_val):
            di = _to_dev(inp)
            gamma = _action_dof_weights(model, model_name, di["dof_mask"], step_jumps)
            denom = float(gamma.sum().clamp_min(1.0).item())
            _, z_hat, _, _ = fwd_feat(di, kv_c.to(device))
            diff = (z_hat.to(torch.float32) - z_ref.to(device=device, dtype=torch.float32)) * gamma
            tot += float(diff.abs().sum().item()) / denom
        return tot / len(val_inputs)

    t0 = time.perf_counter()
    best_w = readout_mod.weight.data.detach().to(export_dtype).to(readout_mod.weight.dtype).clone()
    readout_mod.weight.data.copy_(best_w)
    total_updated = 0
    try:
        best_val = _eval_unrolled_val()
        for pic in range(picard_steps):
            h_list, r_list, m_list = [], [], []
            hv_list, rv_list = [], []
            for inp, kv_c, (_, _, vels_ref, z_ref) in zip(train_inputs, student_kv_train, teacher_train):
                di = _to_dev(inp)
                m_cur = di["dof_mask"].to(torch.float32).reshape(-1, readout_mod.weight.shape[0]).cpu()
                vels_hat, z_hat, hbar, h_steps = fwd_feat(di, kv_c.to(device))
                h_list.append(hbar.cpu())
                r_list.append((z_ref.reshape_as(hbar[:, : z_ref.shape[-1]]) - z_hat.cpu().reshape(-1, z_ref.shape[-1])))
                m_list.append(m_cur)
                for hs, vh, vr in zip(h_steps, vels_hat, vels_ref):
                    hv_list.append(hs.cpu())
                    rv_list.append((vr.reshape(-1, vr.shape[-1]) - vh.cpu().reshape(-1, vh.shape[-1])))

            hva_list, rva_list, mva_list = [], [], []
            for inp, kv_c, (_, _, _, z_ref) in zip(val_inputs, student_kv_val, teacher_val):
                di = _to_dev(inp)
                m_cur = di["dof_mask"].to(torch.float32).reshape(-1, readout_mod.weight.shape[0]).cpu()
                _, z_hat, hbar, _ = fwd_feat(di, kv_c.to(device))
                hva_list.append(hbar.cpu())
                rva_list.append((z_ref.reshape(-1, z_ref.shape[-1]) - z_hat.cpu().reshape(-1, z_ref.shape[-1])))
                mva_list.append(m_cur)

            h_mat = torch.cat(h_list, dim=0)
            r_mat = torch.cat(r_list, dim=0)
            m_mat = torch.cat(m_list, dim=0)
            hv_mat = torch.cat(hv_list, dim=0)
            rv_mat = torch.cat(rv_list, dim=0)
            hva_mat = torch.cat(hva_list, dim=0)
            rva_mat = torch.cat(rva_list, dim=0)
            mva_mat = torch.cat(mva_list, dim=0)

            gram_v = hv_mat.t() @ hv_mat
            diag_mean = float((h_mat.t() @ h_mat).diagonal().mean().clamp_min(1e-6).item())
            eye = torch.eye(h_mat.shape[1], dtype=torch.float32)
            w_cur = readout_mod.weight.data.detach().cpu().to(torch.float32).clone()
            pic_updated = 0

            for j in range(w_cur.shape[0]):
                if step_jumps is not None and j < step_jumps.numel() and float(step_jumps[j].item()) > 0.25:
                    continue
                m_j = m_mat[:, j]
                mva_j = mva_mat[:, j]
                if float(m_j.sum().item()) < 8.0 or float(mva_j.sum().item()) < 4.0:
                    continue
                rj, rvj, rva_j = r_mat[:, j], rv_mat[:, j], rva_mat[:, j]
                base_l1 = float(((rva_j.abs() * mva_j).sum() / mva_j.sum()).item())
                base_rmse = math.sqrt(float(((rva_j.square() * mva_j).sum() / mva_j.sum()).item()))
                best_col_score = (base_l1 + 0.25 * base_rmse) * 0.995
                best_row: torch.Tensor | None = None
                act_res = rj[m_j > 0.5].abs()
                beta = max(float(act_res.quantile(0.75).item()), 1e-3)
                for lam_mul in (0.04, 0.15, 0.50, 2.0):
                    dw = torch.zeros((h_mat.shape[1],), dtype=torch.float32)
                    for _ in range(4):
                        err = rj - h_mat @ dw
                        u = m_j / (err.abs() / beta).clamp_min(1.0)
                        hu = h_mat * u[:, None]
                        lhs = (hu.t() @ h_mat) + 0.10 * gram_v + (lam_mul * diag_mean) * eye
                        rhs = (hu.t() @ rj) + 0.10 * (hv_mat.t() @ rvj)
                        try:
                            dw = torch.linalg.solve(lhs, rhs)
                        except RuntimeError:
                            dw = None
                            break
                    if dw is None:
                        continue
                    cand_row = (w_cur[j] + dw).to(export_dtype).to(torch.float32)
                    eff_dw = cand_row - w_cur[j]
                    val_err = rva_j - hva_mat @ eff_dw
                    cand_l1 = float(((val_err.abs() * mva_j).sum() / mva_j.sum()).item())
                    cand_rmse = math.sqrt(float(((val_err.square() * mva_j).sum() / mva_j.sum()).item()))
                    cand_score = cand_l1 + 0.25 * cand_rmse
                    if cand_l1 < base_l1 * 0.995 and cand_rmse <= base_rmse * 0.998 and cand_score < best_col_score:
                        best_col_score = cand_score
                        best_row = cand_row
                if best_row is not None:
                    w_cur[j] = best_row
                    pic_updated += 1

            if pic_updated == 0:
                break
            readout_mod.weight.data.copy_(w_cur.to(device=device, dtype=readout_mod.weight.dtype))
            cur_val = _eval_unrolled_val()
            if cur_val <= best_val:
                best_val = cur_val
                best_w = readout_mod.weight.data.detach().clone()
                total_updated = max(total_updated, pic_updated)
            else:
                readout_mod.weight.data.copy_(best_w)
                break
        print(
            f"[stage2c:{model_name}] readout IRLS updated_cols={total_updated} "
            f"val_w_l1={best_val:.6f} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    finally:
        for qm, orig in patched:
            qm.apply = orig
        for name, mod in act_modules.items():
            mod.weight.data.copy_(saved_w[name])
        readout_mod.weight.data.copy_(best_w)

    return param_name, best_w.detach().clone(), total_updated


def compensate_and_export(
    *,
    model_name: str,
    checkpoint: Path,
    output_dir: Path,
    requests: list[dict[str, Any]],
    device_str: str,
    quantize_attention: bool,
    quantize_tensor_fn: Callable,
    collect_targets_fn: Callable,
    layer_stats_cls: type,
    compute_swiglu_scales_fn: Callable,
    calib_samples: int = 64,
    val_samples: int = 16,
    stage1_steps: int = 120,
    stage2_epochs: int = 5,
    min_w_sqnr_db: float = 31.54,
    max_tokens: int = 4096,
    meta_out: Path | None = None,
    reuse_vp_from: Path | None = None,
    reuse_vp_meta: Path | None = None,
) -> dict[str, Any]:
    """Run HTEC (Tier-0 Pre-Pass + Tier-1 Ridge/AutoRound + Tier-2 Flow-Trajectory & Readout) and export schema-v1."""
    t_start = time.perf_counter()
    plat = resolve_platform(device_str)
    device = torch.device(plat.device)
    table = ops.registry.build_table(plat, reference_only=True)
    with ops.use_ops(table):
        model = get_model_class(model_name).from_checkpoint(
            checkpoint, device=plat.device, ops=table, numerics="reference",
            processing={"noise_seed": 20261116},
        )

    input_proc = model.input_processor()
    raw_map = wall05_weight_mapping(model) if model_name == "wall-oss-0.5" else nano_weight_mapping(model)
    all_modules, ckpt_keys = collect_targets_fn(model, model_name)
    if reuse_vp_from is not None:
        modules = {k: v for k, v in all_modules.items() if k.startswith("action_layers.")}
    else:
        modules = all_modules
    groups = runtime_weight_groups(modules, model_name)

    flow_reqs = [r for r in requests if not r.get("use_rtc")]
    rtc_reqs = [r for r in requests if r.get("use_rtc")]
    if not flow_reqs:
        flow_reqs = list(requests)
    n_val = min(val_samples, max(0, len(flow_reqs) // 6))
    val_reqs = flow_reqs[-n_val:] if n_val > 0 else []
    train_reqs = flow_reqs[:-n_val] if n_val > 0 else list(flow_reqs)
    if rtc_reqs:
        half_c = max(1, calib_samples // 2)
        calib_reqs: list[dict[str, Any]] = []
        for f_r, r_r in zip(train_reqs[:half_c], rtc_reqs[:half_c]):
            calib_reqs.append(f_r)
            calib_reqs.append(r_r)
        if len(calib_reqs) < calib_samples:
            calib_reqs.extend(train_reqs[half_c : half_c + (calib_samples - len(calib_reqs))])
    else:
        calib_reqs = train_reqs[: min(calib_samples, len(train_reqs))]

    def _prep_cpu(req_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in input_proc(req).tensors.items()}
            for req in req_list
        ]

    try:
        calib_inputs = _prep_cpu(calib_reqs)
        train_inputs = _prep_cpu(train_reqs)
        val_inputs = _prep_cpu(val_reqs)
    finally:
        if hasattr(input_proc, "close"):
            input_proc.close()

    fwd_vp_bf16 = (
        (lambda inp: _forward_wall05_vp(model, inp))
        if model_name == "wall-oss-0.5"
        else (lambda inp: _forward_nano_vp(model, inp, quantize_attention=False))
    )
    fwd_act_bf16 = (
        (lambda inp, kv: _forward_wall05_action(model, inp, kv))
        if model_name == "wall-oss-0.5"
        else (lambda inp, kv: _forward_nano_action(model, inp, kv, quantize_attention=False))
    )

    stats = {name: layer_stats_cls(max_tokens=max_tokens) for name in modules}
    patched_c: list[tuple[Any, Any]] = []
    for name, mod in modules.items():
        orig_apply = mod.quant.apply

        def _wrap_c(layer, x, _orig=orig_apply, _st=stats[name]):
            _st.update(x)
            return _orig(layer, x)

        mod.quant.apply = _wrap_c
        patched_c.append((mod.quant, orig_apply))

    # Collect Pre-Pass activation stats across both flow and RTC requests via full model stage methods.
    try:
        with torch.no_grad():
            for inp_cpu in calib_inputs:
                dev_in = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inp_cpu.items()}
                v_spec = model.stage_outputs("vision", StageBatch("vision", 1, dev_in, {}))
                v_out = {k: torch.empty(s.shape, dtype=s.dtype, device=device) for k, s in v_spec.items()}
                model.encode_images(StageBatch("vision", 1, dev_in, v_out))
                p_in = {**dev_in, **v_out}
                p_spec = model.stage_outputs("prefill", StageBatch("prefill", 1, p_in, {}))
                p_out = {k: torch.empty(s.shape, dtype=s.dtype, device=device) for k, s in p_spec.items()}
                model.prefill(StageBatch("prefill", 1, p_in, p_out))
                a_in = {**dev_in, **p_out}
                a_spec = model.stage_outputs("action", StageBatch("action", 1, a_in, {}))
                a_out = {k: torch.empty(s.shape, dtype=s.dtype, device=device) for k, s in a_spec.items()}
                model.denoise(StageBatch("action", 1, a_in, a_out))
    finally:
        for qm, orig in patched_c:
            qm.apply = orig
    calib_inputs.clear()

    precomputed_student_kv: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None
    if reuse_vp_from is not None:
        t_rvp = time.perf_counter()
        vp_table = ops.registry.build_table(plat) if device.type == "npu" else table
        q_opt: Any = "hifp8" if device.type == "npu" else {"groups": {}, "options": {"hifp8": {"allow_cpu": True}}}
        with ops.use_ops(vp_table):
            vp_model = (
                get_model_class(model_name).from_checkpoint(
                    reuse_vp_from, device=plat.device, ops=vp_table, quantization=q_opt,
                    processing={"noise_seed": 20261116},
                )
                if device.type == "npu"
                else get_model_class(model_name).from_checkpoint(
                    reuse_vp_from, device=plat.device, ops=vp_table, numerics="reference", quantization=q_opt,
                    processing={"noise_seed": 20261116},
                )
            )

            def _extract_vp_kv(inp_list: list[dict[str, Any]]) -> list[torch.Tensor]:
                out_kvs: list[torch.Tensor] = []
                with torch.no_grad():
                    for inp_cpu in inp_list:
                        dev_in = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inp_cpu.items()}
                        v_spec = vp_model.stage_outputs("vision", StageBatch("vision", 1, dev_in, {}))
                        v_out = {k: torch.empty(s.shape, dtype=s.dtype, device=device) for k, s in v_spec.items()}
                        vp_model.encode_images(StageBatch("vision", 1, dev_in, v_out))
                        p_in = {**dev_in, **v_out}
                        p_spec = vp_model.stage_outputs("prefill", StageBatch("prefill", 1, p_in, {}))
                        p_out = {k: torch.empty(s.shape, dtype=s.dtype, device=device) for k, s in p_spec.items()}
                        vp_model.prefill(StageBatch("prefill", 1, p_in, p_out))
                        out_kvs.append(p_out["prompt_kv"].detach().cpu())
                return out_kvs

            precomputed_student_kv = (_extract_vp_kv(train_inputs), _extract_vp_kv(val_inputs))
        del vp_model
        if device.type == "npu" and hasattr(torch, "npu"):
            torch.npu.empty_cache()
        print(
            f"[reuse-vp:{model_name}] extracted hardware student KV in {time.perf_counter() - t_rvp:.1f}s",
            flush=True,
        )

    teacher_train: list[tuple[torch.Tensor | None, torch.Tensor | None, list[torch.Tensor], torch.Tensor]] = []
    teacher_val: list[tuple[torch.Tensor | None, torch.Tensor | None, list[torch.Tensor], torch.Tensor]] = []
    if stage2_epochs > 0:
        keep_vp_teacher = reuse_vp_from is None
        with torch.no_grad():
            for inp_cpu in train_inputs:
                dev_in = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inp_cpu.items()}
                vis_r, kv_r = fwd_vp_bf16(dev_in)
                vels_r, z_r = fwd_act_bf16(dev_in, kv_r)
                teacher_train.append((
                    vis_r.cpu() if keep_vp_teacher else None,
                    kv_r.cpu() if keep_vp_teacher else None,
                    [v.cpu() for v in vels_r],
                    z_r.cpu(),
                ))
            for inp_cpu in val_inputs:
                dev_in = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in inp_cpu.items()}
                vis_r, kv_r = fwd_vp_bf16(dev_in)
                vels_r, z_r = fwd_act_bf16(dev_in, kv_r)
                teacher_val.append((
                    vis_r.cpu() if keep_vp_teacher else None,
                    kv_r.cpu() if keep_vp_teacher else None,
                    [v.cpu() for v in vels_r],
                    z_r.cpu(),
                ))
        print(
            f"[teacher:{model_name}] calib={len(calib_reqs)} (rtc={len(rtc_reqs)}) "
            f"cached train={len(teacher_train)} val={len(teacher_val)} ({time.perf_counter() - t_start:.1f}s)",
            flush=True,
        )

    t_pp = time.perf_counter()
    updated_norms, smooth_scales, n_smooth = apply_smooth_norm_migration(
        model, modules, stats, model_name, solve_act_fn=_solve_compensated_act_scale, min_w_sqnr_db=min_w_sqnr_db
    )
    swiglu_bias_scales, _, n_swiglu = apply_joint_swiglu_balancing(
        modules, stats, compute_scales_fn=compute_swiglu_scales_fn, solve_act_fn=_solve_compensated_act_scale,
        min_w_sqnr_db=max(31.48, min_w_sqnr_db - 0.06),
    )
    if reuse_vp_meta is not None and reuse_vp_meta.is_file():
        prev_meta = torch.load(str(reuse_vp_meta), map_location="cpu", weights_only=False)
        merged_sm = {
            k: v for k, v in prev_meta.get("smooth_scales", {}).items() if not str(k).startswith("action_layers.")
        }
        merged_sm.update(smooth_scales)
        smooth_scales = merged_sm
        merged_sw = {
            k: v for k, v in prev_meta.get("swiglu_bias_scales", {}).items() if not str(k).startswith("action_layers.")
        }
        merged_sw.update(swiglu_bias_scales)
        swiglu_bias_scales = merged_sw
        n_smooth = len(smooth_scales)
        n_swiglu = len(swiglu_bias_scales)
    print(
        f"[prepass:{model_name}] smooth_norm_groups={n_smooth} swiglu_pairs={n_swiglu} "
        f"({time.perf_counter() - t_pp:.1f}s)",
        flush=True,
    )

    w_refs: dict[str, torch.Tensor] = {
        name: mod.weight.data.detach().to(torch.bfloat16).clone() for name, mod in modules.items()
    }

    t_s1 = time.perf_counter()
    w_stage1: dict[str, torch.Tensor] = {}
    w_scales: dict[tuple[str, ...], torch.Tensor] = {}
    a_scales: dict[tuple[str, ...], torch.Tensor] = {}
    for grp in groups:
        st0 = stats[grp[0]]
        w_list = [w_refs[n] for n in grp]
        ws0, as0, _ = _solve_tied_group_scales(
            w_list, st0.stacked(), st0.act_amax, solve_act_fn=_solve_compensated_act_scale
        )
        w_opt, ws_opt, as_opt = reconstruct_layer_group_autoround(
            w_list, st0.stacked(), ws0, as0, steps=stage1_steps, min_w_sqnr_db=min_w_sqnr_db
        )
        for n, w_new in zip(grp, w_opt):
            w_stage1[n] = w_new.detach().cpu()
        w_scales[grp] = ws_opt
        a_scales[grp] = as_opt
    stats.clear()
    if device.type == "npu" and hasattr(torch, "npu"):
        torch.npu.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[stage1:{model_name}] reconstructed {len(groups)} groups ({time.perf_counter() - t_s1:.1f}s)", flush=True)

    step_jumps = _compute_trajectory_step_jumps(teacher_train)
    epochs_vp = (
        (max(1, stage2_epochs // 2) if (stage2_epochs > 0 and not quantize_attention) else 0)
        if reuse_vp_from is None
        else 0
    )
    final_w, final_ws, final_as, updated_aux, student_kv_tr, student_kv_va = distill_flow_trajectories(
        model, model_name, modules, groups, w_refs, w_stage1, w_scales, a_scales,
        train_inputs, val_inputs, teacher_train, teacher_val,
        quantize_attention=quantize_attention, epochs_vp=epochs_vp, epochs_act=stage2_epochs,
        min_w_sqnr_db=min_w_sqnr_db, precomputed_student_kv=precomputed_student_kv,
        step_jumps=step_jumps,
    )

    solved: dict[str, dict[str, Any]] = {}
    w_sqnr_list: list[float] = []
    act_deq_w: dict[str, torch.Tensor] = {}
    act_s_map: dict[str, torch.Tensor] = {}
    for grp in groups:
        ws = final_ws[grp].to(device=device, dtype=torch.float32).clamp_min(MIN_SCALE).reshape(1)
        as_ = final_as[grp].to(device=device, dtype=torch.float32).clamp_min(MIN_SCALE).reshape(1)
        for name in grp:
            w_proj = project_weight_trust_region(
                final_w[name].to(device), w_refs[name].to(device), ws, min_w_sqnr_db=min_w_sqnr_db
            )
            wq = quantize_tensor_fn(w_proj, ws)
            w_deq = hf8_ref.dequantize(wq.to(device), ws)
            w_sqnr_list.append(_sqnr_db(w_refs[name].to(device), w_deq))
            solved[ckpt_keys[name]] = {"weight_q": wq.cpu(), "weight_scale": ws.cpu(), "act_scale": as_.cpu()}
            final_w[name] = w_proj.detach().cpu()
            if name.startswith("action_layers."):
                act_deq_w[name] = w_deq.detach().cpu()
                act_s_map[name] = as_.detach().cpu()

    act_modules = {k: v for k, v in modules.items() if k.startswith("action_layers.")}
    readout_pname, readout_w, n_readout_cols = calibrate_action_readout_irls(
        model, model_name, act_modules, act_deq_w, act_s_map,
        train_inputs, val_inputs, student_kv_tr, student_kv_va, teacher_train, teacher_val,
        quantize_attention=quantize_attention, step_jumps=step_jumps,
    )
    if n_readout_cols > 0:
        updated_aux[readout_pname] = readout_w

    vp_ckpt = SafetensorsCheckpoint(reuse_vp_from) if reuse_vp_from is not None else None
    if vp_ckpt is not None:
        vp_avail = set(vp_ckpt.keys())
        for name in all_modules:
            if name in modules:
                continue
            key = ckpt_keys[name]
            if f"{key}.weight_q" in vp_avail:
                solved[key] = {
                    "weight_q": vp_ckpt.get(f"{key}.weight_q").detach().cpu(),
                    "weight_scale": vp_ckpt.get(f"{key}.weight_scale").detach().cpu(),
                    "act_scale": vp_ckpt.get(f"{key}.act_scale").detach().cpu(),
                }

    extra_ckpt_updates: dict[str, tuple[torch.Tensor, bool]] = {}
    zc_names = set()
    if model_name == "wall-oss-1.0-nano":
        for i in range(len(model.prefill_layers)):
            zc_names.add(f"prefill_layers.{i}.input_norm.weight")
            zc_names.add(f"prefill_layers.{i}.post_norm.weight")
            zc_names.add(f"prefill_layers.{i}.mixer.q_norm.weight")
            zc_names.add(f"prefill_layers.{i}.mixer.k_norm.weight")
            zc_names.add(f"action_layers.{i}.attn.q_norm.weight")
            zc_names.add(f"action_layers.{i}.attn.k_norm.weight")

    all_nonquant_updates: dict[str, torch.Tensor] = {}
    all_nonquant_updates.update(updated_norms)
    all_nonquant_updates.update(updated_aux)
    for gu_name in swiglu_bias_scales:
        if gu_name not in modules:
            continue
        b_attr = f"{gu_name}.bias"
        if b_attr not in all_nonquant_updates and getattr(modules[gu_name], "bias", None) is not None:
            all_nonquant_updates[b_attr] = modules[gu_name].bias.data.detach().clone()

    for mod_param, tensor_val in all_nonquant_updates.items():
        src = raw_map.get(mod_param)
        if src is not None and len(src.keys) == 1:
            extra_ckpt_updates[src.keys[0]] = (tensor_val.detach().cpu(), mod_param in zc_names)

    src_ckpt = SafetensorsCheckpoint(checkpoint)
    base_non_act_ckpt = vp_ckpt if vp_ckpt is not None else src_ckpt
    base_non_act_keys = set(base_non_act_ckpt.keys())
    tensors_out: dict[str, torch.Tensor] = {}
    for key in src_ckpt.keys():
        if key in solved:
            e = solved[key]
            tensors_out[f"{key}.weight_q"] = e["weight_q"].detach().cpu().contiguous()
            tensors_out[f"{key}.weight_scale"] = e["weight_scale"].detach().cpu().contiguous()
            tensors_out[f"{key}.act_scale"] = e["act_scale"].detach().cpu().contiguous()
        elif key in extra_ckpt_updates:
            raw_t = src_ckpt.get(key)
            new_t, sub_one = extra_ckpt_updates[key]
            t32 = new_t.to(torch.float32) - (1.0 if sub_one else 0.0)
            if t32.shape != raw_t.shape and raw_t.ndim == 1 and t32.ndim == 1 and key.endswith("gate_up_proj.bias"):
                orig_half, pad_half = raw_t.shape[0] // 2, t32.shape[0] // 2
                t32 = torch.cat((t32[:orig_half], t32[pad_half : pad_half + orig_half]), dim=0)
            tensors_out[key] = t32.to(raw_t.dtype).contiguous()
        elif vp_ckpt is not None and key in base_non_act_keys:
            tensors_out[key] = base_non_act_ckpt.get(key).detach().cpu().contiguous()
        else:
            tensors_out[key] = src_ckpt.get(key)

    output_dir.mkdir(parents=True, exist_ok=True)
    for item in checkpoint.iterdir():
        if item.name.endswith(".safetensors") or item.name in ("model.safetensors.index.json", QUANT_CONFIG_FILE):
            continue
        dst = output_dir / item.name
        if item.is_file():
            shutil.copy2(item, dst)
        elif item.is_dir() and item.name in ("assets", "training_contract"):
            shutil.copytree(item, dst, dirs_exist_ok=True)

    stage_groups = (
        {"vision.blocks": "hifp8", "vision.merger": "hifp8", "prefill": "hifp8", "action": "hifp8"}
        if model_name == "wall-oss-0.5"
        else {"vision": "hifp8", "prefill": "hifp8", "action": "hifp8"}
    )
    q_cfg = {
        "schema_version": 1,
        "quant_method": "hifp8",
        "strategy": "error_compensated_per_tensor_static",
        "quantize_attention": bool(quantize_attention),
        "groups": stage_groups,
        "quantized_keys": sorted(solved),
    }
    (output_dir / QUANT_CONFIG_FILE).write_text(json.dumps(q_cfg, indent=2) + "\n", encoding="utf-8")
    save_file(tensors_out, str(output_dir / "model.safetensors"))

    if meta_out is not None:
        meta_out.parent.mkdir(parents=True, exist_ok=True)
        w_shapes = {k: list(v.weight.shape) for k, v in all_modules.items()}
        torch.save({
            "model": model_name,
            "smooth_scales": {k: v.cpu() for k, v in smooth_scales.items()},
            "swiglu_bias_scales": {k: v.cpu() for k, v in swiglu_bias_scales.items()},
            "w_refs_shape": w_shapes,
        }, str(meta_out))

    mean_w_sqnr = sum(w_sqnr_list) / max(len(w_sqnr_list), 1)
    return {
        "model": model_name,
        "strategy": "error_compensated_per_tensor_static",
        "num_quantized_layers": len(solved),
        "num_smooth_norm_groups": n_smooth,
        "num_swiglu_rescaled": n_swiglu,
        "num_readout_cols_calibrated": n_readout_cols,
        "mean_weight_sqnr_db": round(mean_w_sqnr, 3),
        "min_weight_sqnr_db": round(min(w_sqnr_list), 3) if w_sqnr_list else None,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "quantization_config": q_cfg,
    }
