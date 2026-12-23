"""NPU regressions for AdaRMS UB overlap/guards, TL pinned cap, fmt-f5 table coverage, and gelu_tanh tail."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xinfer import ops
from xinfer.ops.backends.ascend import _native
from xinfer.ops.backends.ascend.hifp8 import ops as hf8_ops
from xinfer.ops.reference import hifloat8 as ref_hf8
from xinfer.platforms import resolve_platform

_DEV = "npu:0"


def _npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available() and _native.enabled()


pytestmark = pytest.mark.skipif(not _npu_available(), reason="requires Ascend 950DT NPU with compiled kernel library")


_KERNEL_BY_OP = {
    "mod": "hf8_modulated_rmsnorm_quant",
    "gated": "hf8_gated_residual_modulated_rmsnorm_quant",
    "identity": "hf8_double_adarmsnorm_gated_residual_quant",
}


def _table():
    return ops.registry.build_table(resolve_platform(_DEV))


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    fa = a.detach().cpu().float().reshape(-1)
    fb = b.detach().cpu().float().reshape(-1)
    assert fa.shape == fb.shape, f"shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}"
    return float((fa - fb).norm().item() / fb.norm().clamp_min(1e-8).item())


def _make_cpu_tensors(
    op_kind: str,
    b: int,
    seq_l: int,
    d: int,
    *,
    gate_bcast: bool,
    pin_kind: str,
    seed: int = 1234,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    t = {
        "residual": (torch.randn((b, seq_l, d), generator=g) * 0.8).to(torch.bfloat16),
        "branch": (torch.randn((b, seq_l, d), generator=g) * 0.5).to(torch.bfloat16),
        "branch_gate": (torch.rand((b, 1 if gate_bcast else seq_l, d), generator=g) * 0.5 + 0.6).to(torch.bfloat16),
        "modulation": torch.randn((b, 3 * d), generator=g, dtype=torch.float32) * 0.2,
        "input_modulation": torch.randn((b, 3 * d), generator=g, dtype=torch.float32) * 0.2,
        "post_modulation": torch.randn((b, 3 * d), generator=g, dtype=torch.float32) * 0.2,
    }
    if pin_kind != "none":
        t["pinned_modulation"] = torch.randn((b, 3 * d), generator=g, dtype=torch.float32) * 0.25
        t["pinned_input_modulation"] = torch.randn((b, 3 * d), generator=g, dtype=torch.float32) * 0.25
        t["pinned_post_modulation"] = torch.randn((b, 3 * d), generator=g, dtype=torch.float32) * 0.25
        if pin_kind == "all0":
            rows = torch.zeros((b,), dtype=torch.int32)
        elif pin_kind == "allL":
            rows = torch.full((b,), seq_l, dtype=torch.int32)
        else:
            rows = torch.tensor([(i * 7 + 3) % (seq_l + 1) for i in range(b)], dtype=torch.int32)
        t["pinned_rows"] = rows
    return t


def _scale_args(t: dict, op_kind: str, scale_mode: str):
    per_tensor = scale_mode != "dyn_per_token"
    if scale_mode != "static":
        return None, per_tensor
    eps = 1e-5
    if op_kind == "mod":
        normed, _ = ops.reference.modulated_rms_norm(
            t["x"], t["modulation"], eps,
            pinned_modulation=t.get("pinned_modulation"), pinned_rows=t.get("pinned_rows"),
        )
    elif op_kind == "gated":
        normed, _, _ = ops.reference.gated_residual_modulated_rms_norm(
            t["residual"], t["branch"], t["branch_gate"], t["modulation"], eps,
            pinned_modulation=t.get("pinned_modulation"), pinned_rows=t.get("pinned_rows"),
        )
    else:
        r_res, r_br = t["residual"].clone(), t["branch"].clone()
        ops.reference.identity_layer_norms_(
            r_res, r_br, t["branch_gate"], t["input_modulation"], t["post_modulation"], eps,
            pinned_input_modulation=t.get("pinned_input_modulation"),
            pinned_post_modulation=t.get("pinned_post_modulation"), pinned_rows=t.get("pinned_rows"),
        )
        normed = r_br
    s_val = max(float(normed.float().abs().amax().item()) / 16.0, 1e-3)
    return torch.tensor([s_val], dtype=torch.float32), per_tensor


def _cpu_ref(op_kind: str, t_cpu: dict, *, scale_cpu, per_tensor: bool):
    eps = 1e-5
    if op_kind == "mod":
        x = t_cpu.get("x")
        (q, s), gate = ref_hf8.modulated_rms_norm_quantize(
            x, t_cpu["modulation"], eps,
            pinned_modulation=t_cpu.get("pinned_modulation"), pinned_rows=t_cpu.get("pinned_rows"),
            scale=scale_cpu, per_tensor=per_tensor,
        )
        return {
            "q_deq": ref_hf8.dequantize(q, s), "s": s, "gate": gate,
        }
    if op_kind == "gated":
        (q, s), gate, s_out = ref_hf8.gated_residual_modulated_rms_norm_quantize(
            t_cpu["residual"].clone(), t_cpu["branch"].clone(), t_cpu["branch_gate"], t_cpu["modulation"], eps,
            pinned_modulation=t_cpu.get("pinned_modulation"), pinned_rows=t_cpu.get("pinned_rows"),
            scale=scale_cpu, per_tensor=per_tensor,
        )
        return {
            "q_deq": ref_hf8.dequantize(q, s), "s": s, "gate": gate, "res_out": s_out,
        }
    r_res, r_br = t_cpu["residual"].clone(), t_cpu["branch"].clone()
    gate, (q, s) = ref_hf8.identity_layer_norms_quantize(
        r_res, r_br, t_cpu["branch_gate"], t_cpu["input_modulation"], t_cpu["post_modulation"], eps,
        pinned_input_modulation=t_cpu.get("pinned_input_modulation"),
        pinned_post_modulation=t_cpu.get("pinned_post_modulation"), pinned_rows=t_cpu.get("pinned_rows"),
        scale=scale_cpu, per_tensor=per_tensor,
    )
    return {
        "q_deq": ref_hf8.dequantize(q, s), "s": s, "gate": gate, "in_res": r_res, "in_br": r_br,
    }


def _to_dev_tensors(t_cpu: dict) -> dict[str, torch.Tensor]:
    return {k: v.to(_DEV).clone() for k, v in t_cpu.items()}


def _run_npu_adarms(tbl, op_kind: str, t_cpu: dict, *, per_tensor: bool, scale_dev):
    t_dev = _to_dev_tensors(t_cpu)
    if op_kind == "mod":
        (q, s), gate = tbl.hifloat8_modulated_rms_norm_quantize(
            t_dev["x"], t_dev["modulation"], 1e-5,
            pinned_modulation=t_dev.get("pinned_modulation"), pinned_rows=t_dev.get("pinned_rows"),
            scale=scale_dev, per_tensor=per_tensor,
        )
        return {"q_deq": ref_hf8.dequantize(q.cpu(), s.cpu()), "s": s.cpu(), "gate": gate.cpu()}
    if op_kind == "gated":
        (q, s), gate, s_out = tbl.hifloat8_gated_residual_modulated_rms_norm_quantize(
            t_dev["residual"], t_dev["branch"], t_dev["branch_gate"], t_dev["modulation"], 1e-5,
            pinned_modulation=t_dev.get("pinned_modulation"), pinned_rows=t_dev.get("pinned_rows"),
            scale=scale_dev, per_tensor=per_tensor,
        )
        return {
            "q_deq": ref_hf8.dequantize(q.cpu(), s.cpu()), "s": s.cpu(),
            "gate": gate.cpu(), "res_out": s_out.cpu(), "res_out_contig": bool(s_out.is_contiguous()),
        }
    gate, (q, s) = tbl.hifloat8_identity_layer_norms_quantize(
        t_dev["residual"], t_dev["branch"], t_dev["branch_gate"],
        t_dev["input_modulation"], t_dev["post_modulation"], 1e-5,
        pinned_input_modulation=t_dev.get("pinned_input_modulation"),
        pinned_post_modulation=t_dev.get("pinned_post_modulation"), pinned_rows=t_dev.get("pinned_rows"),
        scale=scale_dev, per_tensor=per_tensor,
    )
    return {
        "q_deq": ref_hf8.dequantize(q.cpu(), s.cpu()), "s": s.cpu(), "gate": gate.cpu(),
        "in_res": t_dev["residual"].cpu(), "in_br": t_dev["branch"].cpu(),
    }


def _assert_adarms_matches(got: dict, ref: dict, *, label: str, q_tol: float = 0.06, bf16_tol: float = 0.03):
    assert _rel_l2(got["q_deq"], ref["q_deq"]) < q_tol, f"{label}: q_deq rel_l2 too large"
    assert _rel_l2(got["s"], ref["s"]) < 0.03, f"{label}: scale rel_l2 too large"
    assert _rel_l2(got["gate"], ref["gate"]) < bf16_tol, f"{label}: gate rel_l2 too large"
    if "res_out" in got and "res_out" in ref:
        assert _rel_l2(got["res_out"], ref["res_out"]) < bf16_tol, f"{label}: res_out rel_l2 too large"
        assert got.get("res_out_contig", True), f"{label}: res_out should be contiguous"
    if "in_res" in got and "in_res" in ref:
        assert _rel_l2(got["in_res"], ref["in_res"]) < bf16_tol, f"{label}: in-place residual mismatch"
        assert _rel_l2(got["in_br"], ref["in_br"]) < bf16_tol, f"{label}: in-place branch mismatch"


@pytest.mark.parametrize("op_kind", ["mod", "gated", "identity"])
@pytest.mark.parametrize(
    "scale_mode,pin_kind,gate_bcast",
    [
        ("static", "none", True),
        ("static", "mixed", False),
        ("dyn_per_token", "mixed", False),
        ("dyn_per_token", "none", True),
        ("dyn_per_tensor", "mixed", True),
        ("dyn_per_tensor", "none", False),
    ],
)
def test_fmt_f5_npu_adarms_table_selection_and_reference(op_kind, scale_mode, pin_kind, gate_bcast):
    """NPU table selects ascend for the 3 ops and matches CPU ref_hf8 across scale/pin/broadcast configs."""
    op_names = {
        "mod": "hifloat8_modulated_rms_norm_quantize",
        "gated": "hifloat8_gated_residual_modulated_rms_norm_quantize",
        "identity": "hifloat8_identity_layer_norms_quantize",
    }
    op_name = op_names[op_kind]
    tbl = _table()
    assert tbl.selection(op_name).backend == "ascend"

    t_cpu = _make_cpu_tensors(op_kind, 3, 5, 128, gate_bcast=gate_bcast, pin_kind=pin_kind)
    if op_kind == "mod":
        t_cpu["x"] = t_cpu.pop("residual")
    scale_cpu, per_tensor = _scale_args(t_cpu, op_kind, scale_mode)
    scale_dev = scale_cpu.to(_DEV) if scale_cpu is not None else None
    ref = _cpu_ref(op_kind, t_cpu, scale_cpu=scale_cpu, per_tensor=per_tensor)

    calls: list[tuple[str, bool]] = []
    real_launch = hf8_ops._aot.launch
    target_k = _KERNEL_BY_OP[op_kind]

    def spy_launch(name, tensors, scalars):
        ok = real_launch(name, tensors, scalars)
        if name == target_k:
            calls.append((name, ok))
        return ok

    orig_launch = hf8_ops._aot.launch
    hf8_ops._aot.launch = spy_launch
    try:
        got = _run_npu_adarms(tbl, op_kind, t_cpu, per_tensor=per_tensor, scale_dev=scale_dev)
    finally:
        hf8_ops._aot.launch = orig_launch

    if scale_mode in ("static", "dyn_per_token"):
        assert calls and all(ok for _, ok in calls), f"expected fused {target_k} launch, got {calls}"
    else:
        assert not calls, f"dyn_per_tensor should use fallback branch, got {calls}"
    _assert_adarms_matches(got, ref, label=f"fmt-f5 {op_kind} {scale_mode}")


@pytest.mark.parametrize(
    "b,d,scale_mode,pin_kind",
    [
        (64, 256, "static", "mixed"),
        (65, 256, "static", "mixed"),
        (65, 1024, "dyn_per_token", "mixed"),
        (128, 256, "static", "mixed"),
        (128, 1024, "dyn_per_token", "mixed"),
        (65, 256, "dyn_per_token", "all0"),
        (65, 256, "dyn_per_token", "allL"),
        (128, 256, "static", "none"),
        (65, 512, "dyn_per_token", "none"),
    ],
)
def test_gated_adarms_ub_overlap_pinned_large_b(b, d, scale_mode, pin_kind):
    """gated_residual_modulated_rmsnorm .asc UB offset fix keeps pr_ub separate for batch_b > 64."""
    tbl = _table()
    seq_l = 4
    t_cpu = _make_cpu_tensors("gated", b, seq_l, d, gate_bcast=True, pin_kind=pin_kind)
    has_pinned = pin_kind != "none"
    if has_pinned and b > 64 and pin_kind == "mixed":
        tail = t_cpu["pinned_rows"][64:]
        assert bool(((tail > 0) & (tail < seq_l)).any()), "mixed pinned_rows must vary in rows >= 64"
    scale_cpu, per_tensor = _scale_args(t_cpu, "gated", scale_mode)
    ref = _cpu_ref("gated", t_cpu, scale_cpu=scale_cpu, per_tensor=per_tensor)

    launched: list[bool] = []
    real_launch = hf8_ops._aot.launch

    def spy_launch(name, tensors, scalars):
        ok = real_launch(name, tensors, scalars)
        if name == "hf8_gated_residual_modulated_rmsnorm_quant":
            launched.append(ok)
        return ok

    orig_launch = hf8_ops._aot.launch
    hf8_ops._aot.launch = spy_launch
    try:
        got = _run_npu_adarms(
            tbl, "gated", t_cpu,
            per_tensor=per_tensor,
            scale_dev=scale_cpu.to(_DEV) if scale_cpu is not None else None,
        )
    finally:
        hf8_ops._aot.launch = orig_launch
    assert launched and all(launched), f"expected fused kernel launch for b={b}, got {launched}"
    _assert_adarms_matches(got, ref, label=f"gated b={b} d={d} {scale_mode} {pin_kind}")


@pytest.mark.parametrize(
    "b,d,scale_mode,pin_kind",
    [
        (64, 256, "static", "mixed"),
        (65, 256, "static", "mixed"),
        (65, 1024, "dyn_per_token", "mixed"),
        (128, 256, "static", "mixed"),
        (128, 1024, "dyn_per_token", "mixed"),
        (65, 256, "dyn_per_token", "all0"),
        (65, 256, "dyn_per_token", "allL"),
        (128, 256, "static", "none"),
        (65, 512, "dyn_per_token", "none"),
    ],
)
def test_double_adarms_ub_overlap_pinned_large_b(b, d, scale_mode, pin_kind):
    """double_adarmsnorm .asc UB offset fix keeps pr_ub separate from m1 modulation for batch_b > 64."""
    tbl = _table()
    seq_l = 4
    t_cpu = _make_cpu_tensors("identity", b, seq_l, d, gate_bcast=False, pin_kind=pin_kind)
    if pin_kind != "none" and b > 64 and pin_kind == "mixed":
        tail = t_cpu["pinned_rows"][64:]
        assert bool(((tail > 0) & (tail < seq_l)).any())
    scale_cpu, per_tensor = _scale_args(t_cpu, "identity", scale_mode)
    ref = _cpu_ref("identity", t_cpu, scale_cpu=scale_cpu, per_tensor=per_tensor)

    launched: list[bool] = []
    real_launch = hf8_ops._aot.launch

    def spy_launch(name, tensors, scalars):
        ok = real_launch(name, tensors, scalars)
        if name == "hf8_double_adarmsnorm_gated_residual_quant":
            launched.append(ok)
        return ok

    orig_launch = hf8_ops._aot.launch
    hf8_ops._aot.launch = spy_launch
    try:
        got = _run_npu_adarms(
            tbl, "identity", t_cpu,
            per_tensor=per_tensor,
            scale_dev=scale_cpu.to(_DEV) if scale_cpu is not None else None,
        )
    finally:
        hf8_ops._aot.launch = orig_launch
    assert launched and all(launched), f"expected fused identity kernel launch for b={b}, got {launched}"
    _assert_adarms_matches(got, ref, label=f"identity b={b} d={d} {scale_mode} {pin_kind}")


def test_asc_adarms_pinned_512_cap_and_large_b_fallback(monkeypatch):
    """For .asc wrappers, pinned b <= 512 fuses while b > 512 falls back cleanly to reference."""
    tbl = _table()
    orig_launch = hf8_ops._aot.launch
    calls: list[tuple[str, bool]] = []

    def spy_launch(name, tensors, scalars):
        ok = orig_launch(name, tensors, scalars)
        calls.append((name, ok))
        return ok

    monkeypatch.setattr(hf8_ops._aot, "launch", spy_launch)
    for op_kind in ("gated", "identity"):
        for b, expect_fused in ((512, True), (513, False)):
            t_cpu = _make_cpu_tensors(op_kind, b, 2, 64, gate_bcast=True, pin_kind="mixed")
            scale_cpu, per_tensor = torch.tensor([0.08], dtype=torch.float32), True
            ref = _cpu_ref(op_kind, t_cpu, scale_cpu=scale_cpu, per_tensor=per_tensor)
            target_k = _KERNEL_BY_OP[op_kind]
            calls.clear()
            got = _run_npu_adarms(
                tbl, op_kind, t_cpu, per_tensor=per_tensor,
                scale_dev=scale_cpu.to(_DEV),
            )
            kernel_calls = [ok for name, ok in calls if name == target_k]
            if expect_fused:
                assert kernel_calls and all(kernel_calls), f"{op_kind} b={b} expected fused, got {kernel_calls}"
            else:
                assert not kernel_calls, f"{op_kind} b={b} must not launch fused kernel"
            _assert_adarms_matches(got, ref, label=f"{op_kind} b={b} cap")


def test_tl_modulated_pinned_b64_guard():
    """TileLang modulated_rms_norm keeps b=64 pinned fused and falls back for b=80/128 pinned."""
    tbl = _table()
    for b, expect_fused in ((64, True), (80, False), (128, False)):
        t_cpu = _make_cpu_tensors("mod", b, 4, 128, gate_bcast=True, pin_kind="mixed")
        t_cpu["x"] = t_cpu.pop("residual")
        scale_cpu, per_tensor = torch.tensor([0.1], dtype=torch.float32), True
        ref = _cpu_ref("mod", t_cpu, scale_cpu=scale_cpu, per_tensor=per_tensor)

        calls: list[bool] = []
        real_launch = hf8_ops._aot.launch

        def spy_launch(name, tensors, scalars):
            ok = real_launch(name, tensors, scalars)
            if name == "hf8_modulated_rmsnorm_quant":
                calls.append(ok)
            return ok

        orig_launch = hf8_ops._aot.launch
        hf8_ops._aot.launch = spy_launch
        try:
            t_dev = _to_dev_tensors(t_cpu)
            (q, s), gate = tbl.hifloat8_modulated_rms_norm_quantize(
                t_dev["x"], t_dev["modulation"], 1e-5,
                pinned_modulation=t_dev["pinned_modulation"], pinned_rows=t_dev["pinned_rows"],
                scale=scale_cpu.to(_DEV), per_tensor=per_tensor,
            )
        finally:
            hf8_ops._aot.launch = orig_launch
        if expect_fused:
            assert calls and all(calls), f"b={b} expected TL fused launch, got {calls}"
        else:
            assert not calls, f"b={b} > 64 pinned must not launch TL kernel"
        got = {"q_deq": ref_hf8.dequantize(q.cpu(), s.cpu()), "s": s.cpu(), "gate": gate.cpu()}
        _assert_adarms_matches(got, ref, label=f"tl mod b={b}")


@pytest.mark.parametrize("op_kind", ["gated", "identity"])
@pytest.mark.parametrize("bg_case", ["fp32_gate", "2d_gate", "1d_gate", "nonbroadcast_2d"])
def test_adarms_guards_invalid_branch_gate_skips_kernel(monkeypatch, op_kind, bg_case):
    """Invalid branch_gate dtype/shape rejects AOT launch; reference computes or raises RuntimeError."""
    tbl = _table()
    b, seq_l, d = 3, 4, 64
    t_cpu = _make_cpu_tensors(op_kind, b, seq_l, d, gate_bcast=True, pin_kind="none")
    bg = t_cpu["branch_gate"]
    if bg_case == "fp32_gate":
        bg_arg_cpu = bg.float()
    elif bg_case == "2d_gate":
        bg_arg_cpu = torch.ones((1, d), dtype=torch.bfloat16)
    elif bg_case == "1d_gate":
        bg_arg_cpu = torch.ones((d,), dtype=torch.bfloat16)
    else:
        bg_arg_cpu = torch.ones((b, 2, d), dtype=torch.bfloat16)  # non-broadcastable for b=3, L=4

    target_k = _KERNEL_BY_OP[op_kind]
    launch_calls: list[str] = []
    real_launch = hf8_ops._aot.launch

    def spy_launch(name, tensors, scalars):
        if name == target_k:
            launch_calls.append(name)
        return real_launch(name, tensors, scalars)

    monkeypatch.setattr(hf8_ops._aot, "launch", spy_launch)
    t_dev = {k: v.to(_DEV).clone() for k, v in t_cpu.items()}
    bg_dev = bg_arg_cpu.to(_DEV)

    if bg_case == "nonbroadcast_2d":
        with pytest.raises(RuntimeError):
            if op_kind == "gated":
                tbl.hifloat8_gated_residual_modulated_rms_norm_quantize(
                    t_dev["residual"], t_dev["branch"], bg_dev, t_dev["modulation"], 1e-5,
                    scale=torch.tensor([0.1], device=_DEV), per_tensor=True,
                )
            else:
                tbl.hifloat8_identity_layer_norms_quantize(
                    t_dev["residual"], t_dev["branch"], bg_dev, t_dev["input_modulation"],
                    t_dev["post_modulation"], 1e-5,
                    scale=torch.tensor([0.1], device=_DEV), per_tensor=True,
                )
        assert launch_calls == []
        assert bool(torch.isfinite(torch.ones((8,), device=_DEV)).all())
        return

    if op_kind == "gated":
        (q, s), gate, s_out = tbl.hifloat8_gated_residual_modulated_rms_norm_quantize(
            t_dev["residual"], t_dev["branch"], bg_dev, t_dev["modulation"], 1e-5,
            scale=torch.tensor([0.1], device=_DEV), per_tensor=True,
        )
        got = {"q_deq": ref_hf8.dequantize(q.cpu(), s.cpu()), "s": s.cpu(), "gate": gate.cpu(), "res_out": s_out.cpu()}
        t_cpu_ref = dict(t_cpu)
        t_cpu_ref["branch_gate"] = bg_arg_cpu
        ref = _cpu_ref("gated", t_cpu_ref, scale_cpu=torch.tensor([0.1]), per_tensor=True)
    else:
        gate, (q, s) = tbl.hifloat8_identity_layer_norms_quantize(
            t_dev["residual"], t_dev["branch"], bg_dev, t_dev["input_modulation"],
            t_dev["post_modulation"], 1e-5, scale=torch.tensor([0.1], device=_DEV), per_tensor=True,
        )
        got = {
            "q_deq": ref_hf8.dequantize(q.cpu(), s.cpu()), "s": s.cpu(), "gate": gate.cpu(),
            "in_res": t_dev["residual"].cpu(), "in_br": t_dev["branch"].cpu(),
        }
        t_cpu_ref = dict(t_cpu)
        t_cpu_ref["branch_gate"] = bg_arg_cpu
        ref = _cpu_ref("identity", t_cpu_ref, scale_cpu=torch.tensor([0.1]), per_tensor=True)
    assert launch_calls == [], f"custom kernel must not launch for {bg_case}, got {launch_calls}"
    _assert_adarms_matches(got, ref, label=f"{op_kind} {bg_case}")


def test_adarms_guards_noncontiguous_valid_inputs_and_static_scale(monkeypatch):
    """Legal non-contiguous residual/gate on gated keeps fast path with contiguous res_out; identity falls back."""
    tbl = _table()
    b, seq_l, d = 4, 6, 128
    t_cpu = _make_cpu_tensors("gated", b, seq_l, d, gate_bcast=False, pin_kind="mixed")
    scale_cpu = torch.tensor([0.12], dtype=torch.float32)
    ref = _cpu_ref("gated", t_cpu, scale_cpu=scale_cpu, per_tensor=True)

    calls: list[bool] = []
    real_launch = hf8_ops._aot.launch

    def spy_launch(name, tensors, scalars):
        ok = real_launch(name, tensors, scalars)
        if name == "hf8_gated_residual_modulated_rmsnorm_quant":
            calls.append(ok)
        return ok

    monkeypatch.setattr(hf8_ops._aot, "launch", spy_launch)
    res_base = torch.randn((b, seq_l, 2 * d), device=_DEV, dtype=torch.bfloat16)
    res_nc = res_base[:, :, ::2]
    res_nc.copy_(t_cpu["residual"].to(_DEV))
    bg_base = torch.randn((b, 2 * seq_l, d), device=_DEV, dtype=torch.bfloat16)
    bg_nc = bg_base[:, ::2, :]
    bg_nc.copy_(t_cpu["branch_gate"].to(_DEV))
    assert not res_nc.is_contiguous() and not bg_nc.is_contiguous()

    (q, s), gate, s_out = tbl.hifloat8_gated_residual_modulated_rms_norm_quantize(
        res_nc, t_cpu["branch"].to(_DEV), bg_nc, t_cpu["modulation"].to(_DEV), 1e-5,
        pinned_modulation=t_cpu["pinned_modulation"].to(_DEV), pinned_rows=t_cpu["pinned_rows"].to(_DEV),
        scale=scale_cpu.to(_DEV), per_tensor=True,
    )
    assert calls and all(calls), f"legal non-contiguous gated inputs should keep fused fast path, got {calls}"
    got = {
        "q_deq": ref_hf8.dequantize(q.cpu(), s.cpu()), "s": s.cpu(), "gate": gate.cpu(),
        "res_out": s_out.cpu(), "res_out_contig": bool(s_out.is_contiguous()),
    }
    _assert_adarms_matches(got, ref, label="noncontiguous gated fast path")

    # Non-contiguous identity residual routes through reference and updates in place correctly.
    t_id_cpu = _make_cpu_tensors("identity", b, seq_l, d, gate_bcast=True, pin_kind="none")
    ref_id = _cpu_ref("identity", t_id_cpu, scale_cpu=scale_cpu, per_tensor=True)
    id_base = torch.empty((b, seq_l, 2 * d), device=_DEV, dtype=torch.bfloat16)
    res_id_nc = id_base[:, :, ::2]
    res_id_nc.copy_(t_id_cpu["residual"].to(_DEV))
    br_id = t_id_cpu["branch"].to(_DEV).clone()
    gate_id, (q_id, s_id) = tbl.hifloat8_identity_layer_norms_quantize(
        res_id_nc, br_id, t_id_cpu["branch_gate"].to(_DEV), t_id_cpu["input_modulation"].to(_DEV),
        t_id_cpu["post_modulation"].to(_DEV), 1e-5, scale=scale_cpu.to(_DEV), per_tensor=True,
    )
    _assert_adarms_matches(
        {
            "gate": gate_id.cpu(), "q_deq": ref_hf8.dequantize(q_id.cpu(), s_id.cpu()), "s": s_id,
            "in_res": res_id_nc.cpu(), "in_br": br_id.cpu(),
        },
        ref_id,
        label="noncontiguous identity reference fallback",
    )


@pytest.mark.parametrize(
    "rows,cols",
    [(1, 7), (1, 63), (1, 65), (3, 100), (5, 130), (37, 12289), (1024, 369), (200, 257)],
)
def test_gelu_tanh_static_tail_sentinel_and_non_aligned(rows, cols):
    """Direct hf8_gelu_tanh_static_quant launch writes every tail element (unwritten count == 0)."""
    torch.manual_seed(2026 + rows + cols)
    x_cpu = (torch.randn((rows, cols)) * 1.5).to(torch.bfloat16)
    g_ref = F.gelu(x_cpu.float(), approximate="tanh")
    s_val = max(float(g_ref.abs().amax().item()) / 16.0, 1e-4)
    s_cpu = torch.tensor([s_val], dtype=torch.float32)

    x = x_cpu.to(_DEV).contiguous()
    s = s_cpu.to(_DEV)
    n_elems = rows * cols
    q_a = torch.full((n_elems,), 0xAA, dtype=torch.uint8, device=_DEV)
    q_b = torch.full((n_elems,), 0x00, dtype=torch.uint8, device=_DEV)
    ok_a = hf8_ops._aot.launch("hf8_gelu_tanh_static_quant", (q_a, x, s), (rows, cols))
    ok_b = hf8_ops._aot.launch("hf8_gelu_tanh_static_quant", (q_b, x, s), (rows, cols))
    assert ok_a and ok_b, f"gelu_tanh static kernel launch failed for {(rows, cols)}"

    # Distinct deterministic pre-fills: written bytes agree between the two runs, unwritten bytes keep pre-fills.
    unwritten = int((q_a.cpu() != q_b.cpu()).sum().item())
    assert unwritten == 0, f"shape {(rows, cols)} left {unwritten} tail elements unwritten"

    q_ref, _ = ref_hf8.quantize(g_ref, scale=s_cpu, per_tensor=True)
    deq_a = ref_hf8.dequantize(q_a.cpu(), s_cpu)
    deq_ref = ref_hf8.dequantize(q_ref, s_cpu)
    assert _rel_l2(deq_a, deq_ref) < 0.04


def test_gelu_tanh_public_epilogue_regression_no_deadlock(monkeypatch):
    """Public gelu_tanh out_quant static epilogue regression (aligned N) remains event-deadlock free."""
    tbl = _table()
    torch.manual_seed(4242)
    a = torch.randn((17, 256), device=_DEV, dtype=torch.bfloat16)
    w = torch.randn((256, 256), device=_DEV, dtype=torch.bfloat16) * 0.1
    aq, as_ = tbl.hifloat8_quantize(a, per_tensor=True)
    wq, ws = tbl.hifloat8_quantize(w, per_tensor=True)
    s_out = torch.tensor([0.2], device=_DEV, dtype=torch.float32)

    launched: list[bool] = []
    orig_launch = hf8_ops._aot.launch

    def spy_launch(name, tensors, scalars):
        ok = orig_launch(name, tensors, scalars)
        if name == "hf8_gelu_tanh_static_quant":
            launched.append(ok)
        return ok

    monkeypatch.setattr(hf8_ops._aot, "launch", spy_launch)
    q_out, sc = tbl.hifloat8_gemm_epilogue(
        (aq, as_), (wq, ws), activation="gelu_tanh", out_quant=True, out_scale=s_out
    )
    assert q_out.shape == (17, 256) and q_out.dtype == torch.uint8
    assert launched and all(launched), f"public epilogue should run native gelu_tanh static kernel, got {launched}"
    assert torch.isfinite(ref_hf8.dequantize(q_out.cpu(), sc.cpu())).all()
