"""Unit tests for silicon-exact HiFloat8 reference, OpSpecs, QuantConfig v1, and LF invariants."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from xinfer import ops
from xinfer.models.layers.basic import Linear
from xinfer.models.layers.quantization import METHODS, QuantConfig, process_weights, use_quant
from xinfer.models.layers.quantization.hifloat8 import (
    load_quantization_config,
    resolve_prequantized_config,
)
from xinfer.ops.reference import hifloat8 as ref_hf8
from xinfer.platforms import resolve_platform
from xinfer.platforms.interface import Platform, PlatformCapabilities

REPO_ROOT = Path(__file__).resolve().parents[2]

ALL_HIFLOAT8_OPS = (
    "hifloat8_quantize",
    "hifloat8_gemm",
    "hifloat8_gemm_rope",
    "hifloat8_gemm_silu_mul",
    "hifloat8_gemm_residual",
    "hifloat8_layer_norm_quantize",
    "hifloat8_rms_norm_quantize",
    "hifloat8_add_rms_norm_quantize",
    "hifloat8_zero_centered_rms_norm_quantize",
    "hifloat8_add_zero_centered_rms_norm_quantize",
    "hifloat8_silu_mul_quantize",
    "hifloat8_gemm_epilogue",
    "hifloat8_gemm_glu_quantize",
    "hifloat8_qkv_rope_epilogue",
    "hifloat8_attention",
    "hifloat8_varlen_attention",
    "hifloat8_segment_attention",
    "hifloat8_causal_attention",
    "hifloat8_gated_causal_attention",
    "hifloat8_prefix_kvcache_attention",
    "hifloat8_gated_kvcache_attention",
    "hifloat8_action_attention",
    "hifloat8_masked_joint_attention",
    "hifloat8_chunk_gated_delta_rule",
    "hifloat8_gated_delta_net",
    "hifloat8_modulated_rms_norm_quantize",
    "hifloat8_gated_residual_modulated_rms_norm_quantize",
    "hifloat8_identity_layer_norms_quantize",
)


def test_hifloat8_lut_exact_boundaries_and_rounding():
    assert len(ref_hf8.EXACT_POS_LUT) == 128
    assert ref_hf8.EXACT_POS_LUT[0] == 0.0
    assert ref_hf8.EXACT_POS_LUT[0x6E] == 32768.0
    assert ref_hf8.EXACT_POS_LUT[0x6F] == float("inf")

    # Round-half-away-from-zero: midpoint between 1.0 (0x08) and 1.125 (0x09) is 1.0625 -> rounds to 1.125.
    x = torch.tensor([[1.0, 1.0625, -1.0625, 0.0, 100000.0]], dtype=torch.float32)
    q, s = ref_hf8.quantize(x, scale=1.0, per_tensor=True)
    assert s.shape == (1,) and float(s.item()) == 1.0
    assert q[0, 0].item() == 0x08
    assert q[0, 1].item() == 0x09
    assert q[0, 2].item() == (0x09 | 0x80)
    assert q[0, 3].item() == 0x00
    assert q[0, 4].item() == 0x6E  # clamped to max finite 32768.0
    deq = ref_hf8.dequantize(q, s)
    torch.testing.assert_close(deq, torch.tensor([[1.0, 1.125, -1.125, 0.0, 32768.0]]))


def test_hifloat8_per_tensor_and_per_channel_quantize_and_gemm():
    torch.manual_seed(7)
    x = torch.randn(4, 128, dtype=torch.bfloat16) * 2.0
    w = torch.randn(64, 128, dtype=torch.bfloat16) * 0.5
    bias = torch.randn(64, dtype=torch.bfloat16)

    xq_pt, xs_pt = ref_hf8.quantize(x, per_tensor=True)
    assert xq_pt.shape == (4, 128) and xq_pt.dtype == torch.uint8 and xs_pt.shape == (1,)
    wq_pt, ws_pt = ref_hf8.quantize_weight(w, mode="amax", granularity="per_tensor")
    assert wq_pt.shape == (64, 128) and ws_pt.shape == (1,)

    y_pt = ref_hf8.gemm(xq_pt, xs_pt, wq_pt, ws_pt, bias)
    y_ref = (x.float() @ w.float().T + bias.float()).to(torch.bfloat16)
    rel_pt = float((y_pt.float() - y_ref.float()).norm() / y_ref.float().norm())
    assert rel_pt < 0.05

    xq_tok, xs_tok = ref_hf8.quantize(x, per_tensor=False)
    assert xs_tok.shape == (4,)
    wq_pc, ws_pc = ref_hf8.quantize_weight(w, mode="mse", granularity="per_channel")
    assert ws_pc.shape == (64,)
    y_pc = ref_hf8.gemm(xq_tok, xs_tok, wq_pc, ws_pc, bias)
    rel_pc = float((y_pc.float() - y_ref.float()).norm() / y_ref.float().norm())
    assert rel_pc < 0.04


def test_hifloat8_norm_act_and_epilogue_reference_ops():
    torch.manual_seed(13)
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    res = torch.randn(4, 128, dtype=torch.bfloat16)
    nw = torch.randn(128, dtype=torch.bfloat16)
    nb = torch.randn(128, dtype=torch.bfloat16)

    q_ln, s_ln = ref_hf8.layer_norm_quantize(x, nw, nb, 1e-6, per_tensor=True)
    assert q_ln.shape == (4, 128) and s_ln.shape == (1,)
    q_rms, s_rms = ref_hf8.rms_norm_quantize(x, nw, 1e-6, scale=0.25, per_tensor=True)
    assert q_rms.shape == (4, 128) and float(s_rms.item()) == 0.25
    s_out, (q_add, s_add) = ref_hf8.add_zero_centered_rms_norm_quantize(x, res, nw, 1e-6, per_tensor=True)
    assert s_out.shape == (4, 128) and q_add.shape == (4, 128) and s_add.shape == (1,)

    gu = torch.randn(4, 256, dtype=torch.bfloat16)
    q_glu, s_glu = ref_hf8.silu_mul_quantize(gu, per_tensor=True)
    assert q_glu.shape == (4, 128) and s_glu.shape == (1,)

    w = torch.randn(256, 128, dtype=torch.bfloat16)
    wq, ws = ref_hf8.quantize_weight(w, granularity="per_tensor")
    xq, xs = ref_hf8.quantize(x, per_tensor=True)
    q_g, s_g = ref_hf8.gemm_glu_quantize((xq, xs), (wq, ws), per_tensor=True)
    assert q_g.shape == (4, 128) and s_g.shape == (1,)


def test_hifloat8_attention_and_gdn_reference_ops():
    torch.manual_seed(21)
    q = torch.randn(1, 4, 8, 32, dtype=torch.bfloat16)
    k = torch.randn(1, 2, 8, 32, dtype=torch.bfloat16)
    v = torch.randn(1, 2, 8, 32, dtype=torch.bfloat16)
    out = ref_hf8.attention(q, k, v, causal=True)
    ref = ops.reference.attention(q, k, v, causal=True)
    assert out.shape == ref.shape and out.dtype == torch.bfloat16
    assert float((out.float() - ref.float()).norm() / ref.float().norm()) < 0.08

    q3 = torch.randn(6, 4, 32, dtype=torch.bfloat16)
    k3 = torch.randn(6, 4, 32, dtype=torch.bfloat16)
    v3 = torch.randn(6, 4, 32, dtype=torch.bfloat16)
    v_out = ref_hf8.varlen_attention(q3, k3, v3, (0, 2, 6))
    v_ref = ops.reference.varlen_attention(q3, k3, v3, (0, 2, 6))
    assert float((v_out.float() - v_ref.float()).norm() / v_ref.float().norm()) < 0.08

    gate = torch.randn(6, 128, dtype=torch.bfloat16)
    g_out = ref_hf8.gated_causal_attention(q3, torch.randn(6, 2, 32, dtype=torch.bfloat16),
                                           torch.randn(6, 2, 32, dtype=torch.bfloat16), gate)
    assert g_out.shape == (6, 128)

    # GDN reference with quantize_alpha_beta toggle
    b, seq_len, hk, hv, dk, dv = 1, 8, 2, 4, 16, 16
    qkv = torch.randn(b, seq_len, 2 * hk * dk + hv * dv, dtype=torch.bfloat16) * 0.2
    zba = torch.randn(b, seq_len, hv * dv + 2 * hv, dtype=torch.bfloat16) * 0.2
    cw = torch.randn(2 * hk * dk + hv * dv, 4, dtype=torch.bfloat16) * 0.2
    a_log = torch.zeros(hv, dtype=torch.float32)
    dt_bias = torch.zeros(hv, dtype=torch.float32)
    nw = torch.ones(dv, dtype=torch.bfloat16)
    gdn_bf16 = ops.reference.gated_delta_net(qkv, zba, cw, a_log, dt_bias, nw, hk, hv, dk, dv, 1e-6)
    gdn_hf8 = ref_hf8.gated_delta_net(qkv, zba, cw, a_log, dt_bias, nw, hk, hv, dk, dv, 1e-6,
                                      quantize_alpha_beta=False)
    gdn_hf8_ab = ref_hf8.gated_delta_net(qkv, zba, cw, a_log, dt_bias, nw, hk, hv, dk, dv, 1e-6,
                                         quantize_alpha_beta=True)
    assert gdn_hf8.shape == gdn_bf16.shape == gdn_hf8_ab.shape
    assert float((gdn_hf8.float() - gdn_bf16.float()).norm() / gdn_bf16.float().norm()) < 0.08


def test_hifloat8_opspecs_and_fused_ops_registered(monkeypatch):
    monkeypatch.delenv("XINFER_OPS_STRICT", raising=False)
    names = set(ops.registry.names())
    assert set(ALL_HIFLOAT8_OPS).issubset(names)
    assert {n for n in names if n.startswith("hifloat8_")} == set(ALL_HIFLOAT8_OPS)
    for op_name in (
        "hifloat8_gemm_epilogue",
        "hifloat8_gemm_glu_quantize",
        "hifloat8_qkv_rope_epilogue",
        "hifloat8_varlen_attention",
        "hifloat8_gated_kvcache_attention",
        "hifloat8_gated_delta_net",
        "hifloat8_modulated_rms_norm_quantize",
        "hifloat8_gated_residual_modulated_rms_norm_quantize",
        "hifloat8_identity_layer_norms_quantize",
    ):
        assert op_name in ops.FUSED_OPS

    table = ops.registry.build_table(resolve_platform("cpu"))
    for op_name in ALL_HIFLOAT8_OPS:
        assert table.selection(op_name).backend == "reference"

    # Slow fallback checks on NPU when reference is selected
    npu_plat = Platform("ascend-ascend950dt9582", "cpu",
                        PlatformCapabilities("ascend", "ascend950dt9582", False, False, False, None, None, None))
    ref_tbl = ops.registry.build_table(npu_plat, reference_only=True)
    assert ops.warn_slow_fallbacks("test-model", ref_tbl, {"vision": ("hifloat8_gemm_epilogue",)}, "npu:0") == [
        "hifloat8_gemm_epilogue"
    ]


def test_hifloat8_quant_method_and_config_v1_schema(tmp_path):
    table = ops.registry.build_table(resolve_platform("cpu"))
    cfg = QuantConfig(groups={"vision": "hifloat8"}, options={"hifloat8": {"granularity": "per_tensor",
                                                                          "allow_cpu": True}})
    with ops.use_ops(table), use_quant(cfg):
        layer = Linear(64, 32, bias=True, group="vision").to_empty(device="cpu")
        with torch.no_grad():
            layer.weight.normal_(0, 0.1)
            layer.bias.zero_()
            layer.weight.data = layer.weight.data.to(torch.bfloat16)
            layer.bias.data = layer.bias.data.to(torch.bfloat16)
        assert "hifloat8" in METHODS
        counts = process_weights(layer)
        assert counts == {"hifloat8": 1}
        assert layer.weight_q.shape == (32, 64) and layer.weight_scales.shape == (1,)
        x = torch.randn(2, 64, dtype=torch.bfloat16)
        y = layer(x)
        assert y.shape == (2, 32) and y.dtype == torch.bfloat16

    # CPU without allow_cpu fails
    cfg_strict = QuantConfig(groups={"vision": "hifloat8"})
    with ops.use_ops(table), use_quant(cfg_strict):
        layer2 = Linear(64, 32, bias=False, group="vision").to_empty(device="cpu")
        with torch.no_grad():
            layer2.weight.data = torch.randn(32, 64, dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="Ascend-exclusive"):
            process_weights(layer2)

    # Schema v1 resolution
    cfg_json = {
        "schema_version": 1,
        "quant_method": "hifloat8",
        "calibration_method": "direct_convert",
        "granularity": "per_tensor",
        "act_quant": "static_per_tensor",
        "weight_scale_mode": "per_tensor",
        "groups": {"vision": "hifloat8", "prefill": "hifloat8", "action": "hifloat8"},
        "layer_granularities": {"prefill_stack.layers.0.down": {"weight": "per_channel", "activation": "per_token"}},
        "quantized_keys": [],
    }
    (tmp_path / "quantization_config.json").write_text(json.dumps(cfg_json), encoding="utf-8")
    loaded = load_quantization_config(tmp_path)
    assert loaded is not None and loaded["schema_version"] == 1
    resolved = resolve_prequantized_config(tmp_path, loaded, "hifloat8", {"hifloat8": QuantConfig()}, ("vision",))
    assert resolved.groups["action"] == "hifloat8"
    assert resolved.options["hifloat8"]["granularity"] == "per_tensor"
    assert resolved.options["hifloat8"]["act_quant"] == "static"


def test_src_directory_uses_strict_lf_line_endings():
    src_dir = REPO_ROOT / "xinfer" / "ops" / "backends" / "ascend" / "src"
    targets = [
        src_dir / "CMakeLists.txt",
        src_dir / "elem" / "hifloat8_fused.asc",
        src_dir / "elem" / "hifloat8_fused_glue.cc",
        *sorted((src_dir / "gemm").glob("hifloat8_gemm*")),
    ]
    bad = [str(p.relative_to(REPO_ROOT)) for p in targets if p.exists() and b"\r\n" in p.read_bytes()]
    assert bad == [], f"CRLF found in Ascend HiFloat8 src/: {bad}"


def test_optable_wrapped_forwards_attached_subops():
    from xinfer.ops.registry import Contract, Implementation, OpTable

    def main_fn(x):
        return x

    sub_names = (
        "split", "kvcache_bias_rope", "kvcache_norm_rope", "kvcache_norm_rope_hf8",
        "prefill_norm_rope_hf8", "cube_prefill_causal", "cube_action_splitkv", "quant_prompt_kv",
        "for_gemm", "add_quant", "fused_keep_quant", "gdn_quant_out",
    )
    for name in sub_names:
        setattr(main_fn, name, lambda x, _n=name: f"{_n}:{x}")

    impl = Implementation(
        op="hifloat8_qkv_rope_epilogue",
        backend="test",
        function=main_fn,
        platforms=(),
        contract=Contract(),
    )
    table = OpTable("cpu", {"hifloat8_qkv_rope_epilogue": impl})
    wrapped = table.wrapped(lambda i: (lambda *a, _fn=i.function, **kw: f"w({_fn(*a, **kw)})"))
    fn = wrapped.hifloat8_qkv_rope_epilogue
    assert fn("ok") == "w(ok)"
    for name in sub_names:
        assert getattr(fn, name)("v") == f"w({name}:v)"


def _prequant_cfg_fixture(*, act_quant: str = "dynamic_per_token", qah: bool = False, qab: bool = False) -> dict:
    return {
        "schema_version": 1,
        "quant_method": "hifloat8",
        "granularity": "per_tensor",
        "weight_scale_mode": "per_tensor",
        "act_quant": act_quant,
        "quantize_alpha_beta": qab,
        "quantize_action_head": qah,
        "groups": {
            "vision": "hifloat8", "prefill": "hifloat8", "action": "hifloat8",
            "action_head": "hifloat8" if qah else "bf16",
        },
    }


def test_hifloat8_resolve_prequantized_options_groups_and_action_head_contracts():
    presets = {"hifloat8": QuantConfig(), "bf16": QuantConfig(), "mxfp8": QuantConfig(groups={"vision": "mxfp8"})}
    dg = ("vision", "prefill", "action", "action_head")
    cfg = _prequant_cfg_fixture()

    r_opt = resolve_prequantized_config(
        "ckpt", cfg, {"options": {"hifloat8": {"granularity": "per_channel"}}}, presets, dg
    )
    assert r_opt.groups["vision"] == "hifloat8" and r_opt.groups["action"] == "hifloat8"
    assert r_opt.options["hifloat8"]["granularity"] == "per_channel"
    assert r_opt.options["hifloat8"]["act_granularity"] == "per_token"

    r_g = resolve_prequantized_config("ckpt", cfg, {"groups": {"action_head": "hifloat8"}}, presets, dg)
    assert r_g.groups["action_head"] == "hifloat8" and r_g.options["hifloat8"]["quantize_action_head"] is True
    r_o = resolve_prequantized_config(
        "ckpt", cfg, {"options": {"hifloat8": {"quantize_action_head": True}}}, presets, dg
    )
    assert r_o.groups["action_head"] == "hifloat8" and r_o.options["hifloat8"]["quantize_action_head"] is True
    r_again = resolve_prequantized_config("ckpt", cfg, r_o, presets, dg)
    assert r_again.groups["action_head"] == "hifloat8"

    cfg_st = _prequant_cfg_fixture(act_quant="static_per_tensor")
    with pytest.raises(ValueError, match="act_scale"):
        resolve_prequantized_config(
            "ckpt", cfg_st, {"options": {"hifloat8": {"quantize_action_head": True}}}, presets, dg
        )

    cfg_h = _prequant_cfg_fixture(qah=True)
    with pytest.raises(ValueError, match="action_head"):
        resolve_prequantized_config(
            "ckpt", cfg_h, {"options": {"hifloat8": {"quantize_action_head": False}}}, presets, dg
        )
    with pytest.raises(ValueError, match="pre-quantized HiFloat8 group"):
        resolve_prequantized_config("ckpt", cfg_h, {"groups": {"action_head": "bf16"}}, presets, dg)
    r_def = resolve_prequantized_config("ckpt", cfg_h, None, presets, dg)
    assert r_def.groups["action_head"] == "hifloat8" and r_def.options["hifloat8"]["quantize_action_head"] is True

    with pytest.raises(ValueError, match="has pre-quantized HiFloat8 group 'vision'"):
        resolve_prequantized_config("ckpt", cfg, {"groups": {"vision": "bf16"}}, presets, dg)
    with pytest.raises(ValueError, match="has pre-quantized HiFloat8 group"):
        resolve_prequantized_config("ckpt", cfg, {"groups": {"vision.merger": "bf16"}}, presets, dg)

    for bad in ("bf16", "mxfp8", {"default": "mxfp8"}, {"groups": {"vision": "mxfp8"}}):
        with pytest.raises(ValueError, match="incompatible"):
            resolve_prequantized_config("ckpt", cfg, bad, presets, dg)
    r_def_bf16 = resolve_prequantized_config(
        "ckpt", cfg, {"default": "bf16", "options": {"hifloat8": {"weight_scale_mode": "amax"}}}, presets, dg
    )
    assert r_def_bf16.default == "bf16"


def test_hifloat8_act_granularity_defaults_and_layer_granularity_validation():
    from xinfer.models.layers.quantization.hifloat8 import HiFloat8
    from xinfer.models.wallx.optimized import _FormatStage

    table = ops.registry.build_table(resolve_platform("cpu"))
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    with ops.use_ops(table):
        for w_gran in ("per_tensor", "per_channel"):
            m_pt = HiFloat8(granularity=w_gran, act_quant="dynamic_per_token", allow_cpu=True)
            _, s = m_pt.quantize_activation(x)
            assert s.shape == (4,), (w_gran, s.shape)
            assert m_pt.act_quant == "dynamic"
        m_d_pt = HiFloat8(granularity="per_tensor", act_quant="dynamic", allow_cpu=True)
        _, s_d_pt = m_d_pt.quantize_activation(x)
        assert s_d_pt.shape == (1,)
        m_d_pc = HiFloat8(granularity="per_channel", act_quant="dynamic", allow_cpu=True)
        _, s_d_pc = m_d_pc.quantize_activation(x)
        assert s_d_pc.shape == (4,)
        m_s = HiFloat8(
            granularity="per_channel", act_quant="static", act_scales={"p": torch.tensor([0.2])}, allow_cpu=True
        )
        assert m_s._per_tensor_act("p") is True

        st = _FormatStage("hifloat8", hf8_opts={"act_quant": "dynamic_per_token", "granularity": "per_tensor"})
        assert st.act_quant == "dynamic"
        assert st._scale_kw(None, "down", layer_prefix="prefill_stack.layers.0.down")["per_tensor"] is False

        for bad_lg in (
            {"p": {"activation": "per_channel"}},
            {"p": {"weight": "per_token"}},
            {"p": {"unknown_kind": "per_tensor"}},
        ):
            with pytest.raises(ValueError):
                HiFloat8(layer_granularities=bad_lg, allow_cpu=True)


def test_hifloat8_per_token_override_honored_in_static_and_dynamic():
    from xinfer.models.layers.quantization.hifloat8 import HiFloat8
    from xinfer.models.wallx.optimized import _FormatStage

    table = ops.registry.build_table(resolve_platform("cpu"))
    with ops.use_ops(table):
        m = HiFloat8(
            act_quant="dynamic_per_token",
            layer_granularities={"prefill_stack.layers.0.o": {"activation": "per_token"}},
            allow_cpu=True,
        )
        assert m._per_tensor_act("prefill_stack.layers.0.o") is False
        m.act_quant = "static"
        assert m._per_tensor_act("prefill_stack.layers.0.o") is False

        st = _FormatStage(
            "hifloat8",
            hf8_opts={"act_quant": "static", "layer_granularities": {"p": {"activation": "per_token"}}},
        )
        assert st._per_tensor_for("p", "activation") is False


def test_hifloat8_canonical_layer_keys_and_linear_weight_overrides():
    from xinfer.models.layers.basic import Linear
    from xinfer.models.layers.quantization import process_weights
    from xinfer.models.layers.quantization.hifloat8 import HiFloat8, granularity_candidates

    table = ops.registry.build_table(resolve_platform("cpu"))
    with ops.use_ops(table):
        m = HiFloat8(granularity="per_tensor", act_quant="dynamic", allow_cpu=True)
        cases = [
            ("prefill_stack.layers.0.down", "prefill_layers.0.mlp.down"),
            ("prefill_stack.layers.0.down", "model.language_model.layers.0.mlp.down_proj.weight"),
            ("prefill_stack.layers.0.gate_up", "model.language_model.layers.0.mlp.gate_up_proj.weight"),
            ("prefill_stack.layers.0.o", "prefill_layers.0.mixer.o_proj"),
            ("prefill_stack.layers.0.qkv", "model.language_model.layers.0.self_attn.q_proj.weight"),
            ("prefill_stack.layers.0.qkv_z", "prefill_layers.0.mixer.in_qkv"),
            ("prefill_stack.layers.0.out", "prefill_layers.0.mixer.out_proj"),
            ("action.layers.0.down_t", "action_layers.0.mlp.down"),
            ("action.layers.0.down_t", "model.language_model.layers.0.mlp_action_expert.down_proj.weight"),
            ("action.layers.0.o_t", "model.language_model.layers.0.self_attn.o_proj_action.weight"),
            ("action.flow_head.proj_back", "flow_head.action_proj_back"),
            ("action.flow_head.proj_back", "model.action_processor.action_proj_back.weight"),
            ("prefill.layers.0.qkv", "model.layers.0.self_attn.qkv_proj_experts.0.weight"),
            ("vision.blocks.0.attn.qkv", "vision.blocks.0.qkv"),
            ("vision.merger.fc1", "model.visual.merger.linear_fc1.weight"),
        ]
        for internal_prefix, user_key in cases:
            m.layer_granularities = {user_key: {"weight": "per_channel", "activation": "per_token"}}
            assert m._per_tensor_for(internal_prefix, "weight") is False, (internal_prefix, user_key)
            assert m._per_tensor_act(internal_prefix) is False, (internal_prefix, user_key)
            assert user_key in granularity_candidates(internal_prefix)

        def _sub():
            mod = torch.nn.Module()
            mod.mlp = torch.nn.Module()
            mod.mlp.down = Linear(64, 32, group="prefill")
            return mod

        root = torch.nn.Module()
        root.prefill_layers = torch.nn.ModuleList([_sub(), _sub()])
        m_w = HiFloat8(
            granularity="per_tensor",
            layer_granularities={"model.language_model.layers.1.mlp.down_proj.weight": {"weight": "per_channel"}},
            allow_cpu=True,
        )
        for lyr in root.prefill_layers:
            lyr.mlp.down.quant = m_w
            lyr.mlp.down.weight = torch.nn.Parameter(torch.randn(32, 64, dtype=torch.bfloat16), requires_grad=False)
        process_weights(root)
        l0 = root.prefill_layers[0].mlp.down
        l1 = root.prefill_layers[1].mlp.down
        assert l0.weight_scales.shape == (1,) and l1.weight_scales.shape == (32,)
        assert l1._quant_prefix == "prefill_layers.1.mlp.down"


def test_hifloat8_linear_act_scales_fallback_and_static_scale_gating(monkeypatch):
    from xinfer.models.layers.quantization.hifloat8 import HiFloat8

    table = ops.registry.build_table(resolve_platform("cpu"))
    s_tok = torch.tensor([0.125], dtype=torch.float32)
    with ops.use_ops(table):
        m = HiFloat8(
            granularity="per_tensor",
            act_quant="static",
            act_scales={"model.language_model.layers.0.mlp.down_proj.weight": s_tok},
            allow_cpu=True,
        )
        seen = []
        orig_q = m._quantize

        def spy_q(x, *, scale=None, per_tensor=False):
            seen.append((scale, per_tensor))
            return orig_q(x, scale=scale, per_tensor=per_tensor)

        monkeypatch.setattr(m, "_quantize", spy_q)
        q, s, shape = m._input(torch.randn(2, 3, 64, dtype=torch.bfloat16), prefix="prefill_layers.0.mlp.down")
        assert shape == (2, 3) and q.shape == (6, 64)
        assert seen and seen[-1][0] is s_tok
        with pytest.raises(ValueError, match="prefill_layers.1.mlp.down"):
            m._input(torch.randn(2, 64, dtype=torch.bfloat16), prefix="prefill_layers.1.mlp.down")

        # Reviewer regression: dynamic act_quant must never reuse an explicit/static scale argument.
        m_dyn = HiFloat8(granularity="per_tensor", act_quant="dynamic", allow_cpu=True)
        assert m_dyn._static_scale_for("prefill_layers.0.mlp.down", s_tok) is None
        layer_like = torch.nn.Module()
        layer_like.register_buffer("act_scale", s_tok)
        layer_like._quant_prefix = "prefill_layers.0.mlp.down"
        assert m_dyn._act_scale(layer_like) is None


def test_hifloat8_validate_prequantized_layout_and_explicit_options():
    from xinfer.loader.hifloat8 import explicit_hf8_options, validate_prequantized_layout

    class _FakeCkpt:
        def __init__(self, keys):
            self._keys = set(keys)

        def keys(self):
            return self._keys

    # Real export key layout: quantized weights are "<key>.weight_q" where key already ends in ".weight".
    lm = "model.language_model.layers.0.linear_attn"
    bases = [f"{lm}.in_proj_qkv", f"{lm}.in_proj_z", f"{lm}.in_proj_b", f"{lm}.in_proj_a"]
    partial_keys = []
    for b in bases[:2]:
        partial_keys += [f"{b}.weight.weight_q", f"{b}.weight.weight_scale"]
    for b in bases[2:]:
        partial_keys += [f"{b}.weight"]
    for b in ("w1", "action_proj_back"):
        partial_keys += [f"model.action_processor.{b}.weight"]

    part_cfg = {
        "quantize_alpha_beta": False,
        "quantize_action_head": False,
        "act_quant": "dynamic_per_token",
        "groups": {"vision": "hifloat8", "action_head": "bf16"},
    }
    ck_pt = _FakeCkpt(partial_keys)
    validate_prequantized_layout(
        ck_pt, part_cfg, {"quantize_alpha_beta": False, "quantize_action_head": False, "act_quant": "dynamic"}
    )
    with pytest.raises(ValueError, match="quantize_alpha_beta=True") as exc_info:
        validate_prequantized_layout(
            ck_pt, part_cfg,
            {"quantize_alpha_beta": True, "quantize_action_head": False, "act_quant": "dynamic"},
            user_hf8_explicit={"quantize_alpha_beta": True},
        )
    assert "quantize_alpha_beta=False" in str(exc_info.value)

    full_keys = []
    for b in bases:
        full_keys += [f"{b}.weight.weight_q", f"{b}.weight.weight_scale"]
    for b in ("w1", "action_proj_back"):
        full_keys += [f"model.action_processor.{b}.weight.weight_q", f"model.action_processor.{b}.weight.weight_scale"]
    full_cfg = {
        "quantize_alpha_beta": True,
        "quantize_action_head": True,
        "act_quant": "dynamic_per_token",
        "groups": {"vision": "hifloat8", "action_head": "hifloat8"},
    }
    ck_full = _FakeCkpt(full_keys)
    validate_prequantized_layout(
        ck_full, full_cfg, {"quantize_alpha_beta": True, "quantize_action_head": True, "act_quant": "dynamic"}
    )
    with pytest.raises(ValueError, match="quantize_alpha_beta=False"):
        validate_prequantized_layout(
            ck_full, full_cfg,
            {"quantize_alpha_beta": False, "quantize_action_head": True, "act_quant": "dynamic"},
            user_hf8_explicit={"quantize_alpha_beta": False},
        )
    with pytest.raises(ValueError, match="quantize_action_head=False"):
        validate_prequantized_layout(
            ck_full, full_cfg,
            {"quantize_alpha_beta": True, "quantize_action_head": False, "act_quant": "dynamic"},
        )
    # Both normalized 'static' and raw 'static_per_tensor' values are recognized without importing models.
    for st_val in ("static", "static_per_tensor"):
        with pytest.raises(ValueError, match="act_scale"):
            validate_prequantized_layout(
                _FakeCkpt(partial_keys), {**part_cfg, "act_quant": st_val},
                {"quantize_alpha_beta": False, "quantize_action_head": True, "act_quant": st_val},
            )

    # Synthetic configs without quantize_alpha_beta key and without explicit user qab override are not rejected.
    synth_keys = [f"{b}.weight.weight_q" for b in bases] + ["model.action_processor.w1.weight"]
    validate_prequantized_layout(
        _FakeCkpt(synth_keys),
        {"act_quant": "dynamic_per_token", "groups": {"vision": "hifloat8"}},
        {"quantize_alpha_beta": False, "act_quant": "dynamic"},
        user_hf8_explicit={"allow_cpu": True},
    )
    assert explicit_hf8_options({"options": {"hifloat8": {"quantize_alpha_beta": True}}}) == {
        "quantize_alpha_beta": True
    }
    assert explicit_hf8_options(QuantConfig(options={"hifloat8": {"allow_cpu": True}})) == {"allow_cpu": True}
