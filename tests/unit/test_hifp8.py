"""Unit tests for Per-Tensor Static HiFP8 reference ops, quantization config, and fusable forms."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import save_file

from xinfer import ops
from xinfer.models.layers.basic import GatedLinear, Linear, QKVLinear, RMSNorm
from xinfer.models.layers.quantization import (
    QuantConfig,
    make_method,
    process_weights,
    quant_config,
    use_quant,
)
from xinfer.models.layers.quantization.hifp8 import (
    HiFP8,
    load_quantization_config,
    normalize_hifp8_config,
    resolve_prequantized_config,
)
from xinfer.models.layers.rotary import MRope
from xinfer.ops.reference import hifloat8 as ref
from xinfer.platforms import resolve_platform


def _cpu_ops():
    return ops.registry.build_table(resolve_platform("cpu"))


def test_hifp8_lut_and_nan_inf_contracts():
    assert len(ref.EXACT_POS_LUT) == 128
    assert ref.EXACT_POS_LUT[0] == 0.0
    assert ref.EXACT_POS_LUT[0x6E] == ref.HIFLOAT8_MAX == 32768.0

    x = torch.tensor([[0.0, 1.0, -1.0, float("nan"), float("inf"), float("-inf")]], dtype=torch.bfloat16)
    q, s = ref.quantize(x, scale=1.0, per_tensor=True)
    assert q.dtype == torch.uint8 and s.shape == (1,)
    assert int(q[0, 3]) == 0x80  # NaN -> 0x80
    assert int(q[0, 4]) == 0x6E  # +Inf saturates to max finite
    assert int(q[0, 5]) == 0xEE  # -Inf saturates to -max finite

    # All-NaN dynamic amax yields scale 0 and 0x80 codes.
    all_nan = torch.full((4, 8), float("nan"), dtype=torch.bfloat16)
    qn, sn = ref.quantize(all_nan, per_tensor=True)
    assert float(sn.item()) == 0.0 and (qn == 0x80).all()


def test_hifp8_weight_mse_and_fused_reference_parity():
    torch.manual_seed(7)
    w = torch.randn(32, 64, dtype=torch.bfloat16) * 0.25
    x = torch.randn(8, 64, dtype=torch.bfloat16) * 0.5
    s_a = torch.tensor([float(x.abs().amax() / ref.HIFLOAT8_DYN_MAX)], dtype=torch.float32)

    wq, ws = ref.quantize_weight(w, mode="mse")
    assert wq.dtype == torch.uint8 and ws.shape == (1,)
    aq, asc = ref.quantize(x, scale=s_a, per_tensor=True)
    y_gemm = ref.gemm(aq, asc, wq, ws)
    y_ref = (x.float() @ w.float().t()).to(torch.bfloat16)
    rel_err = float((y_gemm.float() - y_ref.float()).norm() / y_ref.float().norm())
    assert rel_err < 0.06

    # Fused RMSNorm + quantize matches unfused reference.
    gamma = torch.ones(64, dtype=torch.bfloat16)
    q_fused, _ = ref.rms_norm_quantize(x, gamma, 1e-6, scale=s_a, per_tensor=True)
    q_plain, _ = ref.quantize(ops.reference.rms_norm(x, gamma, 1e-6), scale=s_a, per_tensor=True)
    assert torch.equal(q_fused, q_plain)


def test_hifp8_weight_mse_uses_tapered_headroom_for_outliers():
    torch.manual_seed(13)
    w = torch.randn(128, 128, dtype=torch.float32) * 0.05
    w[0, 0] = 30.0  # >100x outlier simulating heavy-tailed Action Expert mlp.down weights
    wq, ws = ref.quantize_weight(w, mode="mse")
    w_deq = ref.dequantize(wq, ws)
    sig = float(w.double().square().sum().item())
    err = float((w.double() - w_deq.double()).square().sum().item())
    sqnr_db = 10.0 * (torch.log10(torch.tensor(sig / max(err, 1e-30))).item())
    assert sqnr_db > 30.0
    assert float(ws.item()) < float(w.abs().amax().item()) * 0.40 / ref.HIFLOAT8_DYN_MAX


def test_hifp8_config_canonical_and_legacy_alias(tmp_path):
    presets = {
        "bf16": QuantConfig(),
        "hifp8": QuantConfig(groups={"vision": "hifp8", "prefill": "hifp8", "action": "hifp8"},
                             options={"hifp8": {"quantize_attention": True}}),
    }
    assert quant_config("hifp8", presets) == presets["hifp8"]
    assert quant_config("hifloat8", presets) == presets["hifp8"]

    normed = normalize_hifp8_config(
        QuantConfig(groups={"vision": "hifloat8"}, options={"hifloat8": {"allow_cpu": True}})
    )
    assert normed.groups == {"vision": "hifp8"}
    assert normed.options == {"hifp8": {"allow_cpu": True}}

    # Pre-quantized config accepts both canonical "hifp8" and legacy "hifloat8" JSON files.
    for method_name in ("hifp8", "hifloat8"):
        cfg_dir = tmp_path / method_name
        cfg_dir.mkdir()
        (cfg_dir / "quantization_config.json").write_text(json.dumps({
            "schema_version": 1,
            "quant_method": method_name,
            "quantize_attention": True,
            "groups": {"vision": method_name, "prefill": method_name, "action": method_name},
        }), encoding="utf-8")
        loaded = load_quantization_config(cfg_dir)
        assert loaded is not None and loaded["quant_method"] == "hifp8"
        resolved = resolve_prequantized_config(cfg_dir, loaded, "hifp8", presets, ("vision", "prefill", "action"))
        assert resolved.groups == {"vision": "hifp8", "prefill": "hifp8", "action": "hifp8"}
        assert resolved.options["hifp8"]["quantize_attention"] is True

    # Unknown / stripped experimental options are rejected cleanly.
    with pytest.raises(ValueError, match="unsupported hifp8 quantization options"):
        resolve_prequantized_config(
            tmp_path,
            {"schema_version": 1, "quant_method": "hifp8", "groups": {"vision": "hifp8"}},
            {"options": {"hifp8": {"unknown_experimental_opt": True}}},
            presets,
            ("vision",),
        )


def _init_bf16(mod: torch.nn.Module) -> torch.nn.Module:
    mod.to_empty(device="cpu")
    with torch.no_grad():
        for name, p in mod.named_parameters():
            p.copy_(torch.ones_like(p) if name.endswith("weight") and p.ndim == 1 else torch.randn_like(p) * 0.2)
    return mod.to(torch.bfloat16)


def test_hifp8_linear_fusable_forms_cpu():
    torch.manual_seed(11)
    table = _cpu_ops()
    s = torch.tensor([0.1], dtype=torch.float32)
    qcfg = QuantConfig(default="hifp8", options={"hifp8": {"allow_cpu": True, "act_scales": {"": s}}})
    with ops.use_ops(table), use_quant(qcfg):
        method = make_method("hifp8", qcfg)
        assert isinstance(method, HiFP8) and method.name == "hifp8"

        lin = _init_bf16(Linear(64, 32, bias=True))
        lin.register_buffer("act_scale", s)
        norm = _init_bf16(RMSNorm(64, 1e-6))
        gated = _init_bf16(GatedLinear(64, 32, bias=False))
        gated.register_buffer("act_scale", s)
        qkv = _init_bf16(QKVLinear(64, 2, 1, 16, bias=True))
        qkv.register_buffer("act_scale", s)
        m = torch.nn.ModuleDict({"lin": lin, "gated": gated, "qkv": qkv})
        counts = process_weights(m)
        assert counts == {"hifp8": 3}

        x = torch.randn(4, 64, dtype=torch.bfloat16) * 0.5
        res = torch.randn(4, 32, dtype=torch.bfloat16) * 0.5
        y_fused = lin(x, norm=norm, residual=res)
        y_gated = gated(x, norm=norm)
        angles = torch.rand(3, 1, 4, 8) * 30
        emb = torch.cat((angles, angles), -1)
        rope = MRope([2, 3, 3]).tables(emb.cos(), emb.sin(), torch.bfloat16)
        q, k, v = qkv(x[None], rope, norm=norm)
        assert y_fused.shape == (4, 32) and torch.isfinite(y_fused).all()
        assert y_gated.shape == (4, 32) and torch.isfinite(y_gated).all()
        assert q.shape == (1, 4, 2, 16) and k.shape == (1, 4, 1, 16) and v.shape == (1, 4, 1, 16)


def test_hifp8_rejects_missing_act_scale_and_non_npu():
    table = _cpu_ops()
    with ops.use_ops(table), use_quant(QuantConfig(default="hifp8", options={"hifp8": {"allow_cpu": True}})):
        lin = _init_bf16(Linear(32, 16))
        process_weights(lin)
        with pytest.raises(ValueError, match="act_scale"):
            lin(torch.randn(2, 32, dtype=torch.bfloat16))

    with ops.use_ops(table), use_quant(QuantConfig(default="hifp8")):
        lin = _init_bf16(Linear(32, 16))
        with pytest.raises(RuntimeError, match="Ascend-exclusive"):
            process_weights(lin)


def test_hifp8_prequantized_loader_per_tensor(tmp_path):
    from xinfer.loader import SafetensorsCheckpoint, Source, load_mapped
    from xinfer.loader.hifp8 import prepare_prequantized_targets

    w = torch.randn(16, 32, dtype=torch.bfloat16)
    wq, ws = ref.quantize_weight(w, mode="mse")
    save_file({"w.weight.weight_q": wq, "w.weight.weight_scale": ws, "w.weight.act_scale": torch.tensor([0.2])},
              str(tmp_path / "model.safetensors"))

    table = _cpu_ops()
    with ops.use_ops(table), use_quant(QuantConfig(default="hifp8", options={"hifp8": {"allow_cpu": True}})):
        lin = Linear(32, 16, bias=False).to("meta")
        ckpt = SafetensorsCheckpoint(tmp_path)
        mapping = prepare_prequantized_targets(
            lin, {"weight": Source.one("w.weight", torch.bfloat16)}, ckpt, {"quant_method": "hifp8"}
        )
        load_mapped(lin, mapping, ckpt, device="cpu")
        process_weights(lin)
        out = lin(torch.randn(3, 32, dtype=torch.bfloat16))
        assert out.shape == (3, 16) and torch.isfinite(out).all()
