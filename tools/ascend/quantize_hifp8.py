"""Calibrate, error-compensate, and export Per-Tensor Static HiFP8 VLA checkpoints for Ascend 950DT.

Delegates hardware HiFloat8 encoding to CANN ``torch_npu.npu_quantize`` (with silicon-exact
``xinfer.ops.reference.hifloat8`` fallback on CUDA/CPU) and reuses XInfer's model weight mappings.
See Ascend CANN's official quantization toolkit (msModelSlim: https://gitcode.com/Ascend/msmodelslim;
cann/ops-nn: https://gitcode.com/cann/ops-nn) for general LLM quantization pipelines; this Ascend-only
CLI supports two zero-runtime-overhead schema-v1 static HiFP8 strategies:

- ``--mode calibrated`` (``calibrated_per_tensor_static``): fast 16-sample PTQ calibration with 1D
  tapered MSE weight scaling, output-MSE static activation scaling, and gated SwiGLU balancing.
- ``--mode compensated`` (``error_compensated_per_tensor_static``): Hierarchical Trajectory-Aware
  Error Compensation (``HTEC``: exact post-Norm SmoothQuant + jointly-gated SwiGLU balancing +
  Ridge-Hessian/AutoRound layer-group output reconstruction + end-to-end multi-step flow-matching
  trajectory STE distillation & Picard Huber-IRLS readout calibration).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xinfer import ops  # noqa: E402
from xinfer.frontend.protocol import read_requests  # noqa: E402
from xinfer.loader import SafetensorsCheckpoint  # noqa: E402
from xinfer.models.layers.basic import Linear  # noqa: E402
from xinfer.models.layers.quantization.hifp8 import QUANT_CONFIG_FILE  # noqa: E402
from xinfer.models.registry import get_model_class  # noqa: E402
from xinfer.models.wall_oss_0_5.model import weight_mapping as wall05_weight_mapping  # noqa: E402
from xinfer.models.wall_oss_1_0_nano.model import weight_mapping as nano_weight_mapping  # noqa: E402
from xinfer.ops.reference import hifloat8 as hf8_ref  # noqa: E402
from xinfer.platforms import resolve_platform  # noqa: E402

try:
    import torch_npu
except ImportError:
    torch_npu = None

MIN_SCALE = 1e-12


def _quantize_tensor(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Encode ``x`` into HiFloat8 ``uint8`` via CANN ``torch_npu.npu_quantize`` on NPU or CPU LUT."""
    if x.device.type == "npu" and torch_npu is not None and callable(getattr(torch_npu, "npu_quantize", None)):
        safe_s = torch.where(scale > 0, scale, torch.ones_like(scale)).to(device=x.device, dtype=torch.float32)
        return torch_npu.npu_quantize(
            x.to(torch.bfloat16), safe_s, None, torch_npu.hifloat8, -1, True
        ).view(torch.uint8)
    return hf8_ref.quantize_values(x, scale=scale, per_tensor=True)[0]


def _sqnr_db(ref: torch.Tensor, approx: torch.Tensor) -> float:
    r, a = ref.detach().to(torch.float64), approx.detach().to(torch.float64)
    sig, err = float((r * r).sum().item()), float(((r - a) * (r - a)).sum().item())
    return 100.0 if err <= 1e-30 else 10.0 * math.log10(max(sig, 1e-30) / err)


def _output_rel_loss(y_ref: torch.Tensor, y_hat: torch.Tensor) -> float:
    """Balanced global + per-token relative output MSE (prevents 1 sink token from starving bulk tokens)."""
    dy2 = (y_ref - y_hat).square().sum(dim=-1)
    row_e = y_ref.square().sum(dim=-1).clamp_min(1e-12)
    glob = float(dy2.sum().item()) / max(float(row_e.sum().item()), 1e-12)
    return 0.5 * glob + 0.5 * float((dy2 / row_e).mean().item())


@dataclass
class LayerStats:
    """Streaming activation amax, per-channel amax, and bounded peak+stratified sample reservoir."""

    max_tokens: int = 2048
    act_amax: float = 0.0
    act_chan_amax: torch.Tensor | None = None
    samples: list[torch.Tensor] = field(default_factory=list)
    sampled_tokens: int = 0

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.detach().reshape(-1, x.shape[-1])
        if flat.numel() == 0:
            return
        flat32 = flat.to(torch.float32)
        ch = flat32.abs().amax(dim=0).cpu()
        self.act_chan_amax = ch if self.act_chan_amax is None else torch.maximum(self.act_chan_amax, ch)
        self.act_amax = max(self.act_amax, float(ch.amax().item()))
        rem = self.max_tokens - self.sampled_tokens
        if rem <= 0:
            return
        m = int(flat32.shape[0])
        take = min(m, min(rem, 128))
        if m <= take:
            picked = flat.cpu()
        else:
            n_top = min(max(1, take // 8), m)
            top_idx = torch.topk(flat32.abs().amax(dim=-1), n_top).indices
            lin_idx = torch.linspace(0, m - 1, take - n_top, device=flat.device).long()
            picked = flat.index_select(0, torch.unique(torch.cat((top_idx, lin_idx)))[:take]).cpu()
        self.samples.append(picked)
        self.sampled_tokens += int(picked.shape[0])

    def stacked(self) -> torch.Tensor | None:
        return torch.cat(self.samples, dim=0) if self.samples else None


@torch.no_grad()
def _solve_output_mse_act_scale(
    samples: torch.Tensor, w32: torch.Tensor, w_deq: torch.Tensor, act_amax: float, *, steps: int = 24
) -> torch.Tensor:
    """Select static per-tensor ``act_scale`` minimizing balanced output MSE inside HiFloat8's tapered headroom."""
    s_min = max(act_amax / 128.0, MIN_SCALE)
    s_amax16 = max(act_amax / hf8_ref.HIFLOAT8_DYN_MAX, MIN_SCALE)
    s_max = max(act_amax / 8.0, s_amax16)
    flat_abs = samples.abs().reshape(-1)
    if flat_abs.numel() > 1_000_000:
        flat_abs = flat_abs[:: max(1, flat_abs.numel() // 1_000_000)]
    q99 = float(torch.quantile(flat_abs, 0.99).item()) if flat_abs.numel() > 0 else 0.0
    s_lo = max(s_min, min(s_amax16, (q99 / hf8_ref.HIFLOAT8_DYN_MAX) * 0.25 if q99 > 0.0 else s_min))
    cands = (
        [s_amax16]
        if s_max <= s_lo * 1.01
        else sorted(set(torch.exp(torch.linspace(math.log(s_lo), math.log(s_max), steps)).tolist() + [s_amax16]))
    )
    y_ref, w_deq_t = samples @ w32.t(), w_deq.t()
    best_err, best_s = None, s_amax16
    for sv in cands:
        st = torch.tensor([sv], dtype=torch.float32, device=samples.device)
        a_deq = hf8_ref.dequantize(_quantize_tensor(samples, st), st)
        err = _output_rel_loss(y_ref, a_deq @ w_deq_t)
        if best_err is None or err < best_err:
            best_err, best_s = err, sv
    return torch.tensor([best_s], dtype=torch.float32, device=samples.device)


@torch.no_grad()
def solve_layer(w: torch.Tensor, samples: torch.Tensor | None, act_amax: float) -> dict[str, Any]:
    """Solve calibrated per-tensor static HiFP8 ``(weight_q, weight_scale, act_scale)`` for one linear layer."""
    w32 = w.detach().to(torch.float32)
    w_q, w_scale = hf8_ref.quantize_weight(w32, mode="mse")
    w_deq = hf8_ref.dequantize(w_q, w_scale)
    a_val = max(act_amax / hf8_ref.HIFLOAT8_DYN_MAX, MIN_SCALE) if act_amax > 0 else 1.0
    a_scale = torch.tensor([a_val], dtype=torch.float32, device=w32.device)
    a_deq = None
    if samples is not None and samples.numel() > 0 and act_amax > 0.0:
        x32 = samples.to(device=w32.device, dtype=torch.float32)
        a_scale = _solve_output_mse_act_scale(x32, w32, w_deq, act_amax)
        a_deq = hf8_ref.dequantize(_quantize_tensor(x32, a_scale), a_scale)
    return {"weight_q": w_q, "weight_scale": w_scale, "act_scale": a_scale, "w_deq": w_deq,
            "a_deq": a_deq, "weight_sqnr_db": _sqnr_db(w32, w_deq)}


@torch.no_grad()
def compute_swiglu_balance_scales(
    down_w: torch.Tensor, act_chan_amax: torch.Tensor, *, crest_threshold: float = 16.0, max_w_growth: float = 1.25
) -> torch.Tensor | None:
    """Compute bounded channel scales ``s >= 1`` for exact algebraic ``(up / s, down * s)`` SwiGLU balancing."""
    ch = act_chan_amax.detach().to(device=down_w.device, dtype=torch.float32)
    nz = ch[ch > 0.0]
    if nz.numel() < 16:
        return None
    a_max, a_med = float(ch.amax().item()), float(nz.median().item())
    if a_max / max(a_med, MIN_SCALE) <= crest_threshold:
        return None
    a_target = max(float(torch.quantile(nz, 0.95).item()) * 1.5, a_med * 4.0, MIN_SCALE)
    w_abs = down_w.detach().to(torch.float32).abs()
    w_peak = max(float(w_abs.amax().item()), MIN_SCALE)
    s_cap = ((max_w_growth * w_peak) / w_abs.amax(dim=0).clamp_min(MIN_SCALE)).clamp(1.0, 32.0)
    s = torch.where(ch > 0.0, torch.minimum((ch / a_target).clamp_min(1.0).pow(0.75), s_cap), torch.ones_like(ch))
    return s if float(s.max().item()) > 1.05 else None


@torch.no_grad()
def apply_swiglu_balancing(
    modules: dict[str, torch.nn.Module], stats: dict[str, LayerStats], *, crest_threshold: float = 16.0
) -> dict[str, tuple[torch.Tensor, str, torch.Tensor]]:
    """Gate algebraic ``(up_proj / s, down_proj * s)`` rescaling on strict output-MSE gain and ``w_sqnr >= 30.8 dB``."""
    overrides: dict[str, tuple[torch.Tensor, str, torch.Tensor]] = {}
    for dn_name, dn_mod in modules.items():
        if not dn_name.endswith(".mlp.down"):
            continue
        gu_name = f"{dn_name[:-5]}.gate_up"
        gu_mod, st = modules.get(gu_name), stats.get(dn_name)
        if gu_mod is None or st is None or st.act_chan_amax is None:
            continue
        inter = dn_mod.weight.shape[1]
        if gu_mod.weight.shape[0] != 2 * inter:
            continue
        w_orig, raw_s = dn_mod.weight.data.detach().to(torch.float32), st.stacked()
        if raw_s is None or raw_s.numel() == 0:
            continue
        x_orig = raw_s.to(device=w_orig.device, dtype=torch.float32)
        base_q = solve_layer(w_orig, x_orig, st.act_amax)
        y_ref = x_orig @ w_orig.t()
        best_loss = _output_rel_loss(y_ref, base_q["a_deq"] @ base_q["w_deq"].t()) * 0.99
        best_s: torch.Tensor | None = None
        for mwg in (1.10, 1.50, 2.20):
            s_cand = compute_swiglu_balance_scales(dn_mod.weight.data, st.act_chan_amax,
                                                   crest_threshold=crest_threshold, max_w_growth=mwg)
            if s_cand is None:
                continue
            s_cpu = s_cand.cpu()
            w_cand = (w_orig * s_cand[None, :]).to(dn_mod.weight.dtype)
            x_cand = (raw_s.to(torch.float32) / s_cpu[None, :]).to(raw_s.dtype)
            cand_q = solve_layer(w_cand, x_cand, float((st.act_chan_amax / s_cpu).amax().item()))
            if cand_q["weight_sqnr_db"] < 30.8:
                continue
            loss_after = _output_rel_loss(y_ref, cand_q["a_deq"] @ cand_q["w_deq"].t())
            if loss_after < best_loss:
                best_loss, best_s = loss_after, s_cand
        if best_s is None:
            continue
        s_cpu = best_s.cpu()
        st.act_chan_amax = st.act_chan_amax / s_cpu
        st.act_amax = float(st.act_chan_amax.amax().item())
        st.samples = [(smp.to(torch.float32) / s_cpu[None, :]).to(smp.dtype) for smp in st.samples]
        gu_w = gu_mod.weight.data.detach().to(torch.float32).clone()
        gu_w[inter:] = gu_w[inter:] / best_s[:, None]
        overrides[gu_name] = (gu_w.to(gu_mod.weight.dtype), "gate_up", best_s)
        overrides[dn_name] = ((w_orig * best_s[None, :]).to(dn_mod.weight.dtype), "down", best_s)
    return overrides


def _load_requests(paths: list[Path], max_requests: int) -> list[dict[str, Any]]:
    msgpacks: list[Path] = []
    for p in paths:
        if p.is_file():
            msgpacks.append(p)
        elif p.is_dir():
            flow, rtc = sorted((p / "flow").glob("*.msgpack")), sorted((p / "rtc").glob("*.msgpack"))
            if flow and rtc:
                msgpacks.extend(m for pair in zip_longest(flow, rtc) for m in pair if m is not None)
            else:
                msgpacks.extend(sorted(p.rglob("*.msgpack")))
        else:
            raise FileNotFoundError(f"calibration path not found: {p}")
    reqs: list[dict[str, Any]] = []
    for mp in msgpacks:
        for req in read_requests(mp):
            reqs.append(req)
            if len(reqs) >= max_requests:
                return reqs
    if not reqs:
        raise ValueError(f"no calibration requests found in {paths!r}")
    return reqs


def _collect_targets(model, model_name: str) -> tuple[dict[str, Linear], dict[str, str]]:
    raw_map = wall05_weight_mapping(model) if model_name == "wall-oss-0.5" else nano_weight_mapping(model)
    modules, ckpt_keys = {}, {}
    for name, mod in model.named_modules():
        if not isinstance(mod, Linear):
            continue
        if name == "vision.patch_embed" or name.startswith(("action_head.", "flow_head.")):
            continue
        if name.endswith((".dense", ".in_a", ".in_b")):
            continue
        src = raw_map.get(f"{name}.weight")
        if src is not None and len(src.keys) == 1:
            modules[name], ckpt_keys[name] = mod, src.keys[0]
    return modules, ckpt_keys


def calibrate_and_export(
    *, model_name: str, checkpoint: Path, output_dir: Path, requests: list[dict[str, Any]],
    device_str: str, quantize_attention: bool, max_tokens: int = 2048,
) -> dict[str, Any]:
    """Run reference calibration, gated SwiGLU balancing, and export a schema-v1 ``hifp8`` checkpoint."""
    from xinfer.models.interface import StageBatch

    plat = resolve_platform(device_str)
    device = torch.device(plat.device)
    table = ops.registry.build_table(plat, reference_only=True)
    with ops.use_ops(table):
        model = get_model_class(model_name).from_checkpoint(
            checkpoint, device=plat.device, ops=table, numerics="reference"
        )
    input_proc = model.input_processor()
    modules, ckpt_keys = _collect_targets(model, model_name)
    stats = {name: LayerStats(max_tokens=max_tokens) for name in modules}
    patched: list[tuple[Any, Any]] = []
    for name, mod in modules.items():
        orig_apply = mod.quant.apply

        def _wrapped(layer, x, _orig=orig_apply, _st=stats[name]):
            _st.update(x)
            return _orig(layer, x)

        mod.quant.apply = _wrapped
        patched.append((mod.quant, orig_apply))
    try:
        with torch.no_grad():
            for req in requests:
                dev_in = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in input_proc(req).tensors.items()}
                for stage, fn, cur_in in (("vision", model.encode_images, dev_in),):
                    spec = model.stage_outputs(stage, StageBatch(stage, 1, cur_in, {}))
                    vis_out = {k: torch.empty(s.shape, dtype=s.dtype, device=device) for k, s in spec.items()}
                    fn(StageBatch(stage, 1, cur_in, vis_out))
                pre_in = {**dev_in, **vis_out}
                pre_out = {k: torch.empty(s.shape, dtype=s.dtype, device=device)
                           for k, s in model.stage_outputs("prefill", StageBatch("prefill", 1, pre_in, {})).items()}
                model.prefill(StageBatch("prefill", 1, pre_in, pre_out))
                act_in = {**dev_in, **pre_out}
                act_out = {k: torch.empty(s.shape, dtype=s.dtype, device=device)
                           for k, s in model.stage_outputs("action", StageBatch("action", 1, act_in, {})).items()}
                model.denoise(StageBatch("action", 1, act_in, act_out))
    finally:
        for qm, orig in patched:
            qm.apply = orig
        if hasattr(input_proc, "close"):
            input_proc.close()

    overrides = apply_swiglu_balancing(modules, stats)
    solved, bias_rescales = {}, {}
    for name, mod in modules.items():
        key = ckpt_keys[name]
        w_t = overrides[name][0] if name in overrides else mod.weight.data
        solved[key] = solve_layer(w_t, stats[name].stacked(), stats[name].act_amax)
        if name in overrides and overrides[name][1] == "gate_up" and key.endswith(".weight"):
            bias_rescales[f"{key[:-7]}.bias"] = overrides[name][2].cpu()

    output_dir.mkdir(parents=True, exist_ok=True)
    for item in checkpoint.iterdir():
        if item.name.endswith(".safetensors") or item.name in ("model.safetensors.index.json", QUANT_CONFIG_FILE):
            continue
        dst = output_dir / item.name
        if item.is_file():
            shutil.copy2(item, dst)
        elif item.is_dir() and item.name in ("assets", "training_contract"):
            shutil.copytree(item, dst, dirs_exist_ok=True)

    groups = (
        {"vision.blocks": "hifp8", "vision.merger": "hifp8", "prefill": "hifp8", "action": "hifp8"}
        if model_name == "wall-oss-0.5"
        else {"vision": "hifp8", "prefill": "hifp8", "action": "hifp8"}
    )
    q_cfg = {
        "schema_version": 1,
        "quant_method": "hifp8",
        "strategy": "calibrated_per_tensor_static",
        "quantize_attention": bool(quantize_attention),
        "groups": groups,
        "quantized_keys": sorted(solved),
    }
    (output_dir / QUANT_CONFIG_FILE).write_text(json.dumps(q_cfg, indent=2) + "\n", encoding="utf-8")

    src_ckpt = SafetensorsCheckpoint(checkpoint)
    tensors_out: dict[str, torch.Tensor] = {}
    for key in src_ckpt.keys():
        if key in solved:
            e = solved[key]
            tensors_out[f"{key}.weight_q"] = e["weight_q"].detach().cpu().contiguous()
            tensors_out[f"{key}.weight_scale"] = e["weight_scale"].detach().cpu().contiguous()
            tensors_out[f"{key}.act_scale"] = e["act_scale"].detach().cpu().contiguous()
        elif key in bias_rescales:
            raw_b, s_cpu = src_ckpt.get(key), bias_rescales[key]
            half = raw_b.shape[0] // 2
            b32 = raw_b.to(torch.float32).clone()
            b32[half:] = b32[half:] / s_cpu[:half].to(torch.float32)
            tensors_out[key] = b32.to(raw_b.dtype).contiguous()
        else:
            tensors_out[key] = src_ckpt.get(key)
    save_file(tensors_out, str(output_dir / "model.safetensors"))
    return {"model": model_name, "num_quantized_layers": len(solved), "num_swiglu_rescaled": len(overrides) // 2,
            "quantization_config": q_cfg}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export a Calibrated or HTEC Error-Compensated Per-Tensor Static HiFP8 VLA checkpoint."
    )
    parser.add_argument("--model", required=True, choices=["wall-oss-0.5", "wall-oss-1.0-nano"])
    parser.add_argument("--mode", default="calibrated", choices=["calibrated", "compensated"])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--requests", nargs="+", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--calib-samples", type=int, default=64)
    parser.add_argument("--val-samples", type=int, default=16)
    parser.add_argument("--stage1-steps", type=int, default=120)
    parser.add_argument("--stage2-epochs", type=int, default=5)
    parser.add_argument("--min-w-sqnr-db", type=float, default=31.54)
    parser.add_argument("--meta-out", type=Path, default=None)
    parser.add_argument("--reuse-vp-from", type=Path, default=None)
    parser.add_argument("--reuse-vp-meta", type=Path, default=None)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--quantize-attention", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args(argv)
    q_attn = (args.model == "wall-oss-1.0-nano") if args.quantize_attention is None else bool(args.quantize_attention)
    num_samples = (16 if args.mode == "calibrated" else 304) if args.num_samples is None else args.num_samples
    reqs = _load_requests(args.requests, num_samples)
    if args.mode == "calibrated":
        summary = calibrate_and_export(
            model_name=args.model, checkpoint=args.checkpoint, output_dir=args.output,
            requests=reqs, device_str=args.device, quantize_attention=q_attn,
        )
    else:
        tool_dir = str(Path(__file__).resolve().parent)
        if tool_dir not in sys.path:
            sys.path.insert(0, tool_dir)
        from compensate_hifp8 import compensate_and_export

        summary = compensate_and_export(
            model_name=args.model, checkpoint=args.checkpoint, output_dir=args.output,
            requests=reqs, device_str=args.device, quantize_attention=q_attn,
            quantize_tensor_fn=_quantize_tensor, collect_targets_fn=_collect_targets,
            layer_stats_cls=LayerStats, compute_swiglu_scales_fn=compute_swiglu_balance_scales,
            calib_samples=args.calib_samples, val_samples=args.val_samples,
            stage1_steps=args.stage1_steps, stage2_epochs=args.stage2_epochs,
            min_w_sqnr_db=args.min_w_sqnr_db, meta_out=args.meta_out,
            reuse_vp_from=args.reuse_vp_from, reuse_vp_meta=args.reuse_vp_meta,
        )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
