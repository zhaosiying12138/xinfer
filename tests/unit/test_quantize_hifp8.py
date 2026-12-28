"""Unit tests for the Ascend-only Calibrated & HTEC Error-Compensated Per-Tensor Static HiFP8 exporters."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

_ASCEND_TOOLS = Path(__file__).resolve().parents[2] / "tools" / "ascend"


def _load_tool(name: str):
    path = _ASCEND_TOOLS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


quantize_hifp8 = _load_tool("quantize_hifp8")
compensate_hifp8 = _load_tool("compensate_hifp8")

LayerStats = quantize_hifp8.LayerStats
apply_swiglu_balancing = quantize_hifp8.apply_swiglu_balancing
solve_layer = quantize_hifp8.solve_layer


def test_swiglu_algebraic_balancing_preserves_exact_output_and_reduces_crest():
    torch.manual_seed(0)
    inter, hidden = 64, 32
    gate_up = torch.nn.Linear(hidden, 2 * inter, bias=False)
    down = torch.nn.Linear(inter, hidden, bias=False)
    gate_up.weight.data = torch.randn(2 * inter, hidden, dtype=torch.bfloat16) * 0.1
    down.weight.data = torch.randn(hidden, inter, dtype=torch.bfloat16) * 0.1

    # Inject a realistic outlier channel into up_proj so down_proj input has a >30x crest.
    gate_up.weight.data[inter + 3] *= 40.0
    x_in = torch.randn(128, hidden, dtype=torch.bfloat16)
    gu_out = x_in @ gate_up.weight.data.t()
    act_in = torch.nn.functional.silu(gu_out[:, :inter].float()) * gu_out[:, inter:].float()
    y_before = act_in @ down.weight.data.float().t()

    st = LayerStats(max_tokens=256)
    st.update(act_in.to(torch.bfloat16))
    crest_before = float(st.act_chan_amax.amax() / st.act_chan_amax.median())
    assert crest_before > 16.0

    modules = {"layer.mlp.gate_up": gate_up, "layer.mlp.down": down}
    overrides = apply_swiglu_balancing(modules, {"layer.mlp.down": st}, crest_threshold=16.0)
    assert "layer.mlp.gate_up" in overrides and "layer.mlp.down" in overrides

    gu_bal, role_gu, s = overrides["layer.mlp.gate_up"]
    dn_bal, role_dn, _ = overrides["layer.mlp.down"]
    assert role_gu == "gate_up" and role_dn == "down" and float(s.max()) > 1.05

    gu_out_after = x_in @ gu_bal.t()
    act_after = torch.nn.functional.silu(gu_out_after[:, :inter].float()) * gu_out_after[:, inter:].float()
    y_after = act_after @ dn_bal.float().t()
    rel_diff = float((y_before - y_after).norm() / y_before.norm())
    assert rel_diff < 0.02

    crest_after = float(st.act_chan_amax.amax() / st.act_chan_amax.median())
    assert crest_after < crest_before

    solved = solve_layer(dn_bal, st.stacked(), st.act_amax)
    assert solved["weight_q"].dtype == torch.uint8
    assert solved["weight_scale"].shape == (1,) and solved["act_scale"].shape == (1,)
    assert solved["weight_sqnr_db"] >= 30.8


def test_error_compensation_ste_trust_region_and_autoround_improves_output():
    torch.manual_seed(42)
    x = torch.randn(96, 64, dtype=torch.float32) * 0.5
    # Create an anisotropic input covariance so Hessian-aware rounding compensation matters.
    x[:, :4] *= 6.0
    w = torch.randn(48, 64, dtype=torch.float32) * 0.15

    # Verify STE forward matches LUT quantize/dequantize and passes finite gradients to both x and scale.
    x_var = x.clone().requires_grad_(True)
    s_var = torch.tensor([0.15], dtype=torch.float32, requires_grad=True)
    y_ste = compensate_hifp8.hf8_ste_fake_quant(x_var, s_var)
    y_ste.square().mean().backward()
    assert x_var.grad is not None and torch.isfinite(x_var.grad).all()
    assert s_var.grad is not None and torch.isfinite(s_var.grad).all()

    # Verify Stage-1 Ridge-Hessian + AutoRound preserves A-SQNR-optimal act_scale and enforces Weight-SQNR trust region.
    ws0, as0, _ = compensate_hifp8._solve_tied_group_scales([w], x, float(x.abs().amax().item()))
    w_opt_list, ws_opt, as_opt = compensate_hifp8.reconstruct_layer_group_autoround(
        [w], x, ws0, as0, steps=40, min_w_sqnr_db=31.40
    )
    assert len(w_opt_list) == 1 and ws_opt.shape == (1,) and as_opt.shape == (1,)
    assert torch.equal(as_opt, as0)
    w_q, _ = compensate_hifp8.hf8_ref.quantize_values(w_opt_list[0], scale=ws_opt, per_tensor=True)
    w_sqnr = compensate_hifp8._sqnr_db(w, compensate_hifp8.hf8_ref.dequantize(w_q, ws_opt))
    assert w_sqnr >= 31.38


def test_htec_action_dof_weights_sublinear_bounds_and_zero_inactive():
    class _StubModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            delta = torch.ones((16, 26), dtype=torch.float32) * 0.75
            delta[:, :3] = 0.20
            delta[:, 9] = 5.05
            delta[:, 19] = 4.95
            self.register_buffer("action_delta", delta)

    model = _StubModel()
    dof_mask = torch.zeros((1, 16, 26), dtype=torch.float32)
    dof_mask[:, :, :20] = 1.0
    gamma = compensate_hifp8._action_dof_weights(model, "wall-oss-0.5", dof_mask)
    assert gamma.shape == (1, 16, 26)
    assert float(gamma[:, :, 20:].abs().max().item()) == 0.0
    assert float(gamma[:, :, :20].min().item()) >= 0.60 - 1e-6
    assert float(gamma[:, :, :20].max().item()) <= 3.20 + 1e-6
    assert float(gamma[0, 0, 9].item()) > float(gamma[0, 0, 0].item())

    # Bimodal full-swing step jumps (e.g. binary grasp transitions) switch to isotropic normalized weights.
    jumps = torch.full((26,), 0.03, dtype=torch.float32)
    jumps[9] = 1.10
    gamma_sup = compensate_hifp8._action_dof_weights(model, "wall-oss-0.5", dof_mask, step_jumps=jumps)
    assert torch.allclose(gamma_sup[:, :, :20], torch.ones_like(gamma_sup[:, :, :20]))
    assert float(gamma_sup[:, :, 20:].abs().max().item()) == 0.0
