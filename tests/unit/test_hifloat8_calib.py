"""Unit tests for M3 HiFloat8 calibration config v1, Direct Convert, SwiGLU balancing, SQNR, and open-loop metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from eval_open_loop import compute_open_loop_metrics  # noqa: E402
from eval_sqnr import classify_layer_metadata  # noqa: E402
from quantize_hifloat8 import (  # noqa: E402
    VlaDirectCalibrator,
    apply_swiglu_balancing,
    build_quantization_config_v1,
    compute_sqnr_db,
    compute_swiglu_balance_scales,
    direct_convert_scale,
)
from xinfer.models.layers.quantization.base import QuantConfig  # noqa: E402
from xinfer.models.layers.quantization.hifloat8 import (  # noqa: E402
    load_quantization_config,
    resolve_prequantized_config,
)
from xinfer.ops.reference import hifloat8 as hf8_ref  # noqa: E402


def test_quantization_config_v1_schema_and_resolution(tmp_path):
    cfg = build_quantization_config_v1(
        calibration_method="direct_convert",
        granularity="per_tensor",
        act_quant="static_per_tensor",
        quantize_attention=True,
        quantize_gdn=False,
        quantize_alpha_beta=False,
        quantize_action_head=True,
        quantized_keys=["model.layers.0.mlp.down_proj.weight"],
        layer_granularities={"prefill_stack.layers.0.down": {"weight": "per_channel", "activation": "per_token"}},
    )
    assert cfg["schema_version"] == 1
    assert cfg["quant_method"] == "hifloat8"
    assert cfg["calibration_method"] == "direct_convert"
    assert cfg["granularity"] == "per_tensor"
    assert cfg["act_quant"] == "static_per_tensor"
    assert cfg["groups"]["action_head"] == "hifloat8"

    (tmp_path / "quantization_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    loaded = load_quantization_config(tmp_path)
    assert loaded == cfg

    resolved = resolve_prequantized_config(
        tmp_path, loaded, "hifloat8", {"hifloat8": QuantConfig()}, ("vision", "prefill", "action")
    )
    assert resolved.groups["action"] == "hifloat8"
    assert resolved.options["hifloat8"]["act_quant"] == "static"
    assert resolved.options["hifloat8"]["quantize_attention"] is True
    assert resolved.options["hifloat8"]["quantize_alpha_beta"] is False


def test_direct_convert_scale_per_tensor_and_per_channel():
    w = torch.tensor([[16.0, -4.0, 0.0], [32.0, 8.0, -1.0]], dtype=torch.float32)
    s_pt = direct_convert_scale(w, granularity="per_tensor")
    assert s_pt.shape == (1,) and torch.isclose(s_pt[0], torch.tensor(2.0))

    s_pc = direct_convert_scale(w, granularity="per_channel", dim=0)
    assert s_pc.shape == (2,)
    torch.testing.assert_close(s_pc, torch.tensor([1.0, 2.0]))

    zeros = torch.zeros(4, 8, dtype=torch.float32)
    s_zero = direct_convert_scale(zeros, granularity="per_tensor")
    assert float(s_zero[0]) == 1.0


def test_vla_direct_calibrator_hook_flow():
    torch.manual_seed(0)
    layer = torch.nn.Linear(32, 16, bias=False)
    for w_mode in ("amax", "mse"):
        cal = VlaDirectCalibrator(max_tokens=64)
        cal.attach({"block.0.proj": layer})
        for _ in range(4):
            _ = layer(torch.randn(8, 32))
        cal.detach()

        res = cal.solve_layer(
            "block.0.proj", layer.weight, weight_granularity="per_tensor", act_granularity="per_tensor",
            weight_scale_mode=w_mode,
        )
        assert res["weight_q"].dtype == torch.uint8 and res["weight_q"].shape == (16, 32)
        assert res["weight_scale"].shape == (1,) and res["act_scale"].shape == (1,)
        assert res["total_tokens"] == 32
        assert res["weight_sqnr_db"] > 20.0
        assert res["act_sqnr_db"] > 20.0


def test_sqnr_and_open_loop_metrics_computation():
    x = torch.tensor([1.0, 2.0, -3.0, 4.0])
    # Exact match gives capped 100 dB
    assert compute_sqnr_db(x, x) == 100.0
    # 10x smaller error -> 20 dB
    approx = x + 0.1 * x
    assert pytest.approx(compute_sqnr_db(x, approx), abs=1e-4) == 20.0

    refs = [np.array([[1.0, 0.0, 2.0], [0.0, 4.0, 0.0]], dtype=np.float32)]
    preds = [np.array([[1.1, 0.0, 1.8], [0.0, 4.2, 0.0]], dtype=np.float32)]
    m = compute_open_loop_metrics(preds, refs)
    assert m["num_requests"] == 1 and m["horizon"] == 2 and m["action_dim"] == 3
    assert pytest.approx(m["mae"], abs=1e-6) == (0.1 + 0.2 + 0.2) / 6.0
    assert pytest.approx(m["max_abs_diff"], abs=1e-6) == 0.2
    assert m["cosine_sim"] > 0.99
    assert len(m["per_dim"]) == 3
    assert m["per_dim"][1]["ref_rms"] == pytest.approx(np.sqrt(8.0), abs=1e-5)
    assert len(m["per_horizon"]) == 2
    assert m["per_horizon"][0]["step"] == 0

    meta_gdn = classify_layer_metadata("prefill_layers.2.mixer.in_a", "linear", layer_types=["linear_attention"] * 4)
    assert meta_gdn == {"stage": "prefill", "block_idx": 2, "block_type": "gdn", "role": "alpha_beta"}
    meta_attn = classify_layer_metadata("action_layers.3.attn.q_proj", "linear",
                                        layer_types=["linear_attention"] * 3 + ["full_attention"])
    assert meta_attn == {"stage": "action", "block_idx": 3, "block_type": "full_attn_action", "role": "qkv"}


def test_swiglu_outlier_rescaling_invariance_and_sqnr():
    torch.manual_seed(7)
    hidden, inter, tokens = 32, 1024, 512
    x_in = torch.randn(tokens, hidden, dtype=torch.float32) * 1.0
    x_in[0, 0] = 25.0  # Rare sink-token activation triggering one-channel SwiGLU spike
    gate_up_w = torch.randn(2 * inter, hidden, dtype=torch.float32) * 0.3
    gate_up_w[3, 0] = 1.0
    gate_up_w[inter + 3, 0] = 1.5
    gate_up_b = torch.randn(2 * inter, dtype=torch.float32) * 0.05
    down_w = torch.randn(hidden, inter, dtype=torch.float32) * 0.12

    gu_out = x_in @ gate_up_w.t() + gate_up_b
    g, u = gu_out[:, :inter], gu_out[:, inter:]
    x_down = torch.nn.functional.silu(g) * u
    y_ref = x_down @ down_w.t()

    ch_amax = x_down.abs().amax(dim=0)
    s = compute_swiglu_balance_scales(down_w, ch_amax, crest_threshold=8.0)
    assert s is not None
    med = ch_amax[ch_amax > 0].median()
    assert float((ch_amax / s).amax() / med) < float(ch_amax.amax() / med)

    # Exact algebraic invariance with bias
    gu_w_new = gate_up_w.clone()
    gu_w_new[inter:] /= s[:, None]
    gu_b_new = gate_up_b.clone()
    gu_b_new[inter:] /= s
    dn_w_new = down_w * s[None, :]
    gu_out_new = x_in @ gu_w_new.t() + gu_b_new
    x_down_new = torch.nn.functional.silu(gu_out_new[:, :inter]) * gu_out_new[:, inter:]
    y_new = x_down_new @ dn_w_new.t()
    torch.testing.assert_close(y_new, y_ref, atol=1e-3, rtol=1e-4)

    # Activation SQNR improves cleanly after algebraic balancing
    as_old = direct_convert_scale(x_down, granularity="per_tensor")
    as_new = direct_convert_scale(x_down_new, granularity="per_tensor")
    sqnr_old = compute_sqnr_db(
        x_down, hf8_ref.dequantize(*hf8_ref.quantize_values(x_down, scale=as_old, per_tensor=True)),
    )
    sqnr_new = compute_sqnr_db(
        x_down_new, hf8_ref.dequantize(*hf8_ref.quantize_values(x_down_new, scale=as_new, per_tensor=True))
    )
    assert sqnr_new > sqnr_old + 1.2

    # Normal layer without outliers stays untouched
    assert compute_swiglu_balance_scales(down_w, torch.ones(inter) * 2.0, crest_threshold=8.0) is None

    # End-to-end hook + apply_swiglu_balancing test (compare MSE-solved activation SQNR before vs after rescale)
    gu_mod = torch.nn.Linear(hidden, 2 * inter, bias=True)
    dn_mod = torch.nn.Linear(inter, hidden, bias=False)
    with torch.no_grad():
        gu_mod.weight.copy_(gate_up_w)
        gu_mod.bias.copy_(gate_up_b)
        dn_mod.weight.copy_(down_w)
    cal_base = VlaDirectCalibrator(max_tokens=tokens)
    cal_base.attach({"block.0.mlp.gate_up": gu_mod, "block.0.mlp.down": dn_mod})
    _ = dn_mod(x_down)
    cal_base.detach()
    base_mse = cal_base.solve_layer("block.0.mlp.down", dn_mod.weight.data, weight_scale_mode="mse")
    base_mse_act_sqnr = base_mse["act_sqnr_db"]
    assert base_mse_act_sqnr is not None

    cal = VlaDirectCalibrator(max_tokens=tokens)
    cal.attach({"block.0.mlp.gate_up": gu_mod, "block.0.mlp.down": dn_mod})
    _ = dn_mod(x_down)
    cal.detach()
    ov = apply_swiglu_balancing({"block.0.mlp.gate_up": gu_mod, "block.0.mlp.down": dn_mod}, cal.stats)
    assert "block.0.mlp.down" in ov and "block.0.mlp.gate_up" in ov
    sol = cal.solve_layer("block.0.mlp.down", ov["block.0.mlp.down"]["weight"], weight_scale_mode="mse")
    assert sol["act_sqnr_db"] is not None and sol["act_sqnr_db"] > base_mse_act_sqnr
