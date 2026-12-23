"""CPU regression tests for HiFloat8 calibration, SwiGLU balancing, granularity export, and CLI contracts."""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import eval_open_loop as eol  # noqa: E402
import eval_sqnr as es  # noqa: E402
import quantize_hifloat8 as qhi  # noqa: E402
from xinfer import ops  # noqa: E402
from xinfer.loader.mapping import Source  # noqa: E402
from xinfer.models.layers.basic import GatedMLP, Linear, RMSNorm  # noqa: E402
from xinfer.models.layers.quantization import QuantConfig, use_quant  # noqa: E402
from xinfer.models.layers.quantization.hifloat8 import (  # noqa: E402
    HiFloat8,
    load_quantization_config,
    lookup_layer_override,
    resolve_prequantized_config,
)
from xinfer.ops.reference import hifloat8 as hf8_ref  # noqa: E402
from xinfer.platforms import resolve_platform  # noqa: E402


def test_load_calib_requests_flow_rtc_interleave_round_robin_and_fallbacks(monkeypatch, tmp_path):
    monkeypatch.setattr(qhi, "read_requests", lambda p: [{"tag": Path(p).stem}])

    def touch_files(d: Path, names: list[str]) -> None:
        d.mkdir(parents=True, exist_ok=True)
        for n in names:
            (d / f"{n}.msgpack").write_bytes(b"req")

    root = tmp_path / "libero"
    touch_files(root / "flow", [f"flow_{i}" for i in range(5)])
    touch_files(root / "rtc", [f"rtc_{i}" for i in range(3)])

    r4 = qhi.load_calib_requests([root], max_requests=4)
    assert [r["tag"] for r in r4] == ["flow_0", "rtc_0", "flow_1", "rtc_1"]
    assert sum(1 for r in r4 if r["tag"].startswith("flow")) == 2

    # Unequal lengths: zip_longest must not truncate flow's remaining items or stop early
    r_all = qhi.load_calib_requests([root], max_requests=20)
    assert [r["tag"] for r in r_all] == [
        "flow_0", "rtc_0", "flow_1", "rtc_1", "flow_2", "rtc_2", "flow_3", "flow_4",
    ]

    # RTC longer than flow -> RTC tail preserved
    root2 = tmp_path / "rtc_longer"
    touch_files(root2 / "flow", ["f0"])
    touch_files(root2 / "rtc", [f"r{i}" for i in range(4)])
    r2 = qhi.load_calib_requests([root2], max_requests=10)
    assert [r["tag"] for r in r2] == ["f0", "r0", "r1", "r2", "r3"]

    # Only rtc/ subdir or only flow/ subdir
    only_rtc = tmp_path / "only_rtc"
    touch_files(only_rtc / "rtc", ["r0", "r1"])
    assert [r["tag"] for r in qhi.load_calib_requests([only_rtc], max_requests=10)] == ["r0", "r1"]
    only_flow = tmp_path / "only_flow"
    touch_files(only_flow / "flow", ["f0", "f1"])
    assert [r["tag"] for r in qhi.load_calib_requests([only_flow], max_requests=1)] == ["f0"]

    # Flat directory (no flow/ or rtc/ subdir) -> deterministic rglob fallback
    flat = tmp_path / "flat"
    touch_files(flat, ["b", "a"])
    touch_files(flat / "sub", ["c"])
    expected_flat = [p.stem for p in sorted(flat.rglob("*.msgpack"))]
    assert [r["tag"] for r in qhi.load_calib_requests([flat], max_requests=10)] == expected_flat

    # Multiple directories round-robin: neither flow-only starvation nor second dir starvation
    d1 = tmp_path / "d1"
    d2 = tmp_path / "d2"
    touch_files(d1, ["m0", "m1", "m2"])
    touch_files(d2, ["n0", "n1"])
    rr = qhi.load_calib_requests([d1, d2], max_requests=5)
    assert [r["tag"] for r in rr] == ["m0", "n0", "m1", "n1", "m2"]
    # Explicitly passing flow/ and rtc/ subdirectories as separate --requests paths also interleaves
    rr_fr = qhi.load_calib_requests([root / "flow", root / "rtc"], max_requests=4)
    assert [r["tag"] for r in rr_fr] == ["flow_0", "rtc_0", "flow_1", "rtc_1"]

    # Explicit list of single files keeps given order
    fa, fb = flat / "a.msgpack", flat / "b.msgpack"
    assert [r["tag"] for r in qhi.load_calib_requests([fb, fa], max_requests=2)] == ["b", "a"]

    with pytest.raises(FileNotFoundError):
        qhi.load_calib_requests([tmp_path / "missing_dir"], max_requests=4)
    empty = tmp_path / "empty_dir"
    empty.mkdir()
    with pytest.raises(ValueError, match="no calibration requests"):
        qhi.load_calib_requests([empty], max_requests=4)


def test_quantize_gdn_and_cross_granularity_and_unmappable_keys_rejected(monkeypatch, tmp_path):
    def _boom(*a, **k):
        raise AssertionError("must fail before resolving platform or loading model")

    monkeypatch.setattr(qhi, "resolve_platform", _boom)

    with pytest.raises(ValueError, match="quantize_gdn=True"):
        qhi.calibrate_and_export(
            model_name="wall-oss-0.5", checkpoint=tmp_path, output_dir=None, requests=[],
            device_str="cpu", quantize_gdn=True,
        )

    # Static global act_quant + per_token override -> ValueError naming canonical layer
    with pytest.raises(ValueError, match=r"prefill\.layers\.0\.mlp\.down.*per_token"):
        qhi.calibrate_and_export(
            model_name="wall-oss-0.5", checkpoint=tmp_path, output_dir=None, requests=[],
            device_str="cpu", act_quant="static_per_tensor",
            layer_granularities={"prefill_layers.0.mlp.down": {"activation": "per_token"}},
        )
    # Same via ckpt_key input key
    with pytest.raises(ValueError, match=r"prefill\.layers\.0\.mlp\.down"):
        qhi.calibrate_and_export(
            model_name="wall-oss-0.5", checkpoint=tmp_path, output_dir=None, requests=[],
            device_str="cpu", act_quant="static",
            layer_granularities={"model.layers.0.moe.experts.0.down_proj.weight": {"activation": "per_token"}},
        )
    # Dynamic global act_quant + per_tensor override on nano
    with pytest.raises(ValueError, match=r"prefill_stack\.layers\.0\.down"):
        qhi.calibrate_and_export(
            model_name="wall-oss-1.0-nano", checkpoint=tmp_path, output_dir=None, requests=[],
            device_str="cpu", act_quant="dynamic_per_token",
            layer_granularities={"prefill_layers.0.mlp.down": {"activation": "per_tensor"}},
        )
    # Unmappable key must raise ValueError instead of being silently dropped
    with pytest.raises(ValueError, match="nonexistent\\.module\\.xyz"):
        qhi.calibrate_and_export(
            model_name="wall-oss-0.5", checkpoint=tmp_path, output_dir=None, requests=[],
            device_str="cpu", layer_granularities={"nonexistent.module.xyz": {"weight": "per_tensor"}},
        )
    # Conflicting keys mapping to the same canonical prefix raise ValueError
    with pytest.raises(ValueError, match="conflicting"):
        qhi.normalize_layer_granularities(
            {
                "prefill_layers.0.mlp.down": {"weight": "per_channel"},
                "model.language_model.layers.0.mlp.down_proj.weight": {"weight": "per_tensor"},
            },
            "wall-oss-1.0-nano",
        )

    # CLI --quantize-gdn exits via parser.error before loading requests
    monkeypatch.setattr(qhi, "load_calib_requests", lambda *a, **k: pytest.fail("should not load requests"))
    with pytest.raises(SystemExit) as ei:
        qhi.main([
            "--model", "wall-oss-0.5", "--checkpoint", str(tmp_path), "--requests", str(tmp_path),
            "--quantize-gdn",
        ])
    assert ei.value.code == 2

    # --no-quantize-gdn remains accepted and normal export writes quantize_gdn: false
    captured = {}

    def _fake_cal(**kwargs):
        captured.update(kwargs)
        return {"layers": [], "num_quantized_layers": 0}

    monkeypatch.setattr(qhi, "load_calib_requests", lambda *a, **k: [{"r": 1}])
    monkeypatch.setattr(qhi, "calibrate_and_export", _fake_cal)
    rc = qhi.main([
        "--model", "wall-oss-0.5", "--checkpoint", str(tmp_path), "--requests", str(tmp_path),
        "--no-quantize-gdn",
    ])
    assert rc == 0 and captured["quantize_gdn"] is False


def test_device_defaults_to_npu_in_all_three_mains(monkeypatch, tmp_path):
    seen_qhi = {}

    def _fake_cal(**kwargs):
        seen_qhi["device_str"] = kwargs["device_str"]
        return {"layers": [], "num_quantized_layers": 0}

    monkeypatch.setattr(qhi, "load_calib_requests", lambda *a, **k: [{"r": 1}])
    monkeypatch.setattr(qhi, "calibrate_and_export", _fake_cal)
    assert qhi.main([
        "--model", "wall-oss-0.5", "--checkpoint", str(tmp_path), "--requests", "reqs",
    ]) == 0
    assert seen_qhi["device_str"] == "npu"

    seen_sq = {}

    def _fake_sq(**kwargs):
        seen_sq["device_str"] = kwargs["device_str"]
        return {"stage_summary": {}, "linear_layers": [], "attention_layers": [], "gdn_layers": []}

    monkeypatch.setattr(es, "load_calib_requests", lambda *a, **k: [{"r": 1}])
    monkeypatch.setattr(es, "evaluate_sqnr", _fake_sq)
    assert es.main([
        "--model", "wall-oss-0.5", "--checkpoint", str(tmp_path), "--requests", "reqs",
        "--out-json", str(tmp_path / "sq.json"),
    ]) == 0
    assert seen_sq["device_str"] == "npu"

    seen_ol: list[str] = []

    def _fake_pol(model_name, checkpoint, reqs, *, device, quantization, **kwargs):
        seen_ol.append(device)
        return {
            "actions": [np.zeros((16, 14), dtype=np.float32) for _ in reqs],
            "continuous_actions": None,
            "slow_fallbacks": [],
            "captures_after_warmup": 0,
        }

    monkeypatch.setattr(eol, "load_eval_dataset", lambda *a, **k: ([{"r": 1}], [{"id": "a"}]))
    monkeypatch.setattr(eol, "_run_policy_eval", _fake_pol)
    assert eol.main([
        "--model", "wall-oss-0.5", "--bf16-checkpoint", str(tmp_path), "--requests", str(tmp_path),
        "--mode", "bf16", "--out-json", str(tmp_path / "ol.json"),
    ]) == 0
    assert seen_ol and all(d == "npu" for d in seen_ol)


def test_calibrator_quant_apply_monkeypatch_branch_and_detach_restore():
    table = ops.registry.build_table(resolve_platform("cpu"))
    torch.manual_seed(11)
    with ops.use_ops(table), use_quant(QuantConfig()):
        hidden, inter = 64, 48
        lin = Linear(hidden, hidden, bias=True, group="g").to_empty(device="cpu")
        mlp_gu = GatedMLP(hidden, inter, bias=True, group="g", act_fused_into="gate_up").to_empty(device="cpu")
        mlp_dn = GatedMLP(hidden, inter, bias=True, group="g", act_fused_into="down").to_empty(device="cpu")
        norm = RMSNorm(hidden, 1e-6).to_empty(device="cpu")

        for sub in (lin, mlp_gu.gate_up, mlp_gu.down, mlp_dn.gate_up, mlp_dn.down):
            sub.weight.data = torch.randn_like(sub.weight.data) * 0.05
            if sub.bias is not None:
                sub.bias.data = torch.randn_like(sub.bias.data) * 0.02
        norm.weight.data = torch.ones_like(norm.weight.data)

        modules = {"plain": lin, "mlp_gu_down": mlp_gu.down, "mlp_dn_down": mlp_dn.down}
        saved_apply = {k: m.quant.apply for k, m in modules.items()}
        cal = qhi.VlaDirectCalibrator(max_tokens=256)
        cal.attach(modules)
        assert len(cal._patched_quant) == len(modules) == 3
        assert len(cal._handles) == 0

        # Re-attach replaces wrappers instead of stacking them
        cal.attach(modules)
        assert len(cal._patched_quant) == len(modules)
        assert len(cal._handles) == 0

        tokens = 8
        x = torch.randn(tokens, hidden)
        residual = torch.randn(tokens, hidden)
        _ = lin(x)
        _ = lin(x, norm=norm, residual=residual)
        _ = mlp_gu(x, norm=norm, residual=residual)
        _ = mlp_dn(x, norm=norm, residual=residual)

        st_dn = cal.stats["mlp_dn_down"]
        assert st_dn.total_tokens == tokens
        assert st_dn.act_chan_amax is not None and st_dn.act_chan_amax.shape == (inter,)
        samp_dn = st_dn.stacked_samples()
        assert samp_dn is not None and tuple(samp_dn.shape) == (tokens, inter)
        torch.testing.assert_close(
            st_dn.act_chan_amax, samp_dn.to(torch.float32).abs().amax(dim=0), rtol=2e-2, atol=1e-3
        )
        st_gu = cal.stats["mlp_gu_down"]
        assert st_gu.total_tokens == tokens and tuple(st_gu.stacked_samples().shape) == (tokens, inter)
        assert cal.stats["plain"].total_tokens == 2 * tokens

        cal.detach()
        assert len(cal._patched_quant) == 0 and len(cal._handles) == 0
        for k, mod in modules.items():
            assert mod.quant.apply == saved_apply[k]

        before_tok = st_dn.total_tokens
        _ = mlp_dn(x)
        assert st_dn.total_tokens == before_tok  # no lingering wrapper after detach


def test_solve_layer_per_token_act_scale_none_and_dynamic_consistency():
    torch.manual_seed(3)
    w = torch.randn(16, 32) * 0.2
    x = torch.randn(12, 32)
    res = qhi.solve_layer_quantization(
        w, x, float(x.abs().max()), weight_granularity="per_tensor",
        act_granularity="per_token", weight_scale_mode="mse",
    )
    assert res["act_scale"] is None and res["act_sqnr_db"] is not None
    assert res["w_deq"].shape == w.shape and res["a_deq"].shape == x.shape


@pytest.mark.parametrize(
    "scenario",
    [
        {"weight_scale_mode": "amax", "act_quant": "static_per_tensor", "granularity": "per_tensor"},
        {"weight_scale_mode": "mse", "act_quant": "dynamic_per_token", "granularity": "per_tensor"},
        {"weight_scale_mode": "mse", "act_quant": "static_per_tensor", "granularity": "per_channel"},
    ],
    ids=["amax_static_pt", "dynamic_per_token", "per_channel_weights"],
)
def test_swiglu_candidate_gating_matches_solve_layer_modes(scenario):
    torch.manual_seed(7)
    hidden, inter, tokens = 32, 1024, 512
    x_in = torch.randn(tokens, hidden, dtype=torch.float32)
    x_in[0, 0] = 25.0
    gate_up_w = torch.randn(2 * inter, hidden, dtype=torch.float32) * 0.3
    gate_up_b = torch.randn(2 * inter, dtype=torch.float32) * 0.05
    down_w = torch.randn(hidden, inter, dtype=torch.float32) * 0.12

    gu_out = x_in @ gate_up_w.t() + gate_up_b
    x_down = torch.nn.functional.silu(gu_out[:, :inter]) * gu_out[:, inter:]

    gu_mod = torch.nn.Linear(hidden, 2 * inter, bias=True)
    dn_mod = torch.nn.Linear(inter, hidden, bias=False)
    with torch.no_grad():
        gu_mod.weight.copy_(gate_up_w)
        gu_mod.bias.copy_(gate_up_b)
        dn_mod.weight.copy_(down_w)

    cal = qhi.VlaDirectCalibrator(max_tokens=tokens)
    cal.attach({"block.0.mlp.gate_up": gu_mod, "block.0.mlp.down": dn_mod})
    _ = dn_mod(x_down)
    cal.detach()

    st = cal.stats["block.0.mlp.down"]
    x_orig_samples = st.stacked_samples()
    x_orig32 = x_orig_samples.to(torch.float32)
    w32_orig = dn_mod.weight.detach().to(torch.float32)
    act_amax0 = st.act_amax

    ov = qhi.apply_swiglu_balancing(
        {"block.0.mlp.gate_up": gu_mod, "block.0.mlp.down": dn_mod},
        cal.stats,
        weight_scale_mode=scenario["weight_scale_mode"],
        granularity=scenario["granularity"],
        act_quant=scenario["act_quant"],
        model_name=None,
    )

    act_gran = "per_tensor" if scenario["act_quant"] in ("static", "static_per_tensor") else "per_token"
    base_q = qhi.solve_layer_quantization(
        w32_orig, x_orig32, act_amax0,
        weight_granularity=scenario["granularity"],
        act_granularity=act_gran,
        weight_scale_mode=scenario["weight_scale_mode"],
    )
    y_ref = x_orig32 @ w32_orig.t()
    loss_before = qhi._output_rel_loss(y_ref, base_q["a_deq"] @ base_q["w_deq"].t())

    assert "block.0.mlp.down" in ov
    samples_after = st.stacked_samples().to(torch.float32)
    sol = cal.solve_layer(
        "block.0.mlp.down", ov["block.0.mlp.down"]["weight"],
        weight_granularity=scenario["granularity"], act_granularity=act_gran,
        weight_scale_mode=scenario["weight_scale_mode"],
    )
    w_deq = hf8_ref.dequantize(sol["weight_q"], sol["weight_scale"])
    if act_gran == "per_tensor":
        assert sol["act_scale"] is not None
        a_deq = hf8_ref.dequantize(
            *hf8_ref.quantize_values(samples_after, scale=sol["act_scale"], per_tensor=True)
        )
    else:
        assert sol["act_scale"] is None
        a_deq = hf8_ref.dequantize(*hf8_ref.quantize_values(samples_after, scale=None, per_tensor=False))
    loss_after = qhi._output_rel_loss(y_ref, a_deq @ w_deq.t())

    assert sol["weight_sqnr_db"] >= 30.8
    assert loss_after < 0.99 * loss_before
    assert sol["act_sqnr_db"] is not None


def test_swiglu_sidecar_cleanup_metadata_skip_and_bias_export(monkeypatch, tmp_path):
    # 1. _copy_checkpoint_metadata excludes quantization_config.json and swiglu_rescales.json
    src = tmp_path / "src_ckpt"
    src.mkdir()
    (src / "config.json").write_text("{}", encoding="utf-8")
    (src / "swiglu_rescales.json").write_text('{"stale": {}}', encoding="utf-8")
    (src / "quantization_config.json").write_text("{}", encoding="utf-8")
    (src / "model.safetensors").write_bytes(b"not-a-real-safetensors")
    dst_meta = tmp_path / "dst_meta"
    qhi._copy_checkpoint_metadata(src, dst_meta)
    assert (dst_meta / "config.json").is_file()
    assert not (dst_meta / "swiglu_rescales.json").exists()
    assert not (dst_meta / "quantization_config.json").exists()
    assert not (dst_meta / "model.safetensors").exists()

    # 2. Real calibrate_and_export twice into same output_dir: sidecar written then deleted
    env = _patch_calibrate_env(monkeypatch, tmp_path, with_swiglu_outlier=True)
    out_dir = tmp_path / "export_dir"
    qhi.calibrate_and_export(
        model_name="wall-oss-0.5", checkpoint=src, output_dir=out_dir, requests=[{"r": 1}],
        device_str="cpu", swiglu_rescale=True, export_weights=True,
    )
    sidecar = out_dir / "swiglu_rescales.json"
    assert sidecar.is_file()
    st_files = load_file(str(out_dir / "model.safetensors"))
    gu_bias_key = f"{env['ck_base_gu']}.bias"
    assert gu_bias_key in st_files
    orig_b = env["raw_ckpt"][gu_bias_key].to(torch.float32)
    exported_b = st_files[gu_bias_key].to(torch.float32)
    unpad = orig_b.shape[0] // 2
    torch.testing.assert_close(exported_b[:unpad], orig_b[:unpad])
    assert not torch.allclose(exported_b[unpad:], orig_b[unpad:])  # up-bias rescaled by 1/s
    # Untouched BF16 key copied verbatim
    torch.testing.assert_close(st_files["untouched.weight"], env["raw_ckpt"]["untouched.weight"])
    # Weight_q dequantizes with weight_scale consistently
    wq = st_files[f"{env['ck_base_gu']}.weight.weight_q"]
    ws = st_files[f"{env['ck_base_gu']}.weight.weight_scale"]
    assert wq.dtype == torch.uint8 and ws.dtype == torch.float32
    q_cfg = json.loads((out_dir / "quantization_config.json").read_text(encoding="utf-8"))
    assert q_cfg["quantize_gdn"] is False

    # Second run with swiglu_rescale=False into the same directory removes stale sidecar
    qhi.calibrate_and_export(
        model_name="wall-oss-0.5", checkpoint=src, output_dir=out_dir, requests=[{"r": 1}],
        device_str="cpu", swiglu_rescale=False, export_weights=False,
    )
    assert not sidecar.exists()
    assert (out_dir / "quantization_config.json").is_file()


def _patch_calibrate_env(monkeypatch, tmp_path, *, with_swiglu_outlier: bool, custom_modules=None, ckpt_map=None):
    if custom_modules is None and with_swiglu_outlier:
        hidden, inter, tokens = 32, 1024, 512
        torch.manual_seed(7)
        x_in = torch.randn(tokens, hidden, dtype=torch.float32)
        x_in[0, 0] = 25.0
        gu_w = torch.randn(2 * inter, hidden, dtype=torch.float32) * 0.3
        gu_w[3, 0] = 1.0
        gu_w[inter + 3, 0] = 1.5
        gu_b = torch.randn(2 * inter, dtype=torch.float32) * 0.05
        dn_w = torch.randn(hidden, inter, dtype=torch.float32) * 0.12
        gu_out = x_in @ gu_w.t() + gu_b
        x_down = torch.nn.functional.silu(gu_out[:, :inter]) * gu_out[:, inter:]
        gu_mod = torch.nn.Linear(hidden, 2 * inter, bias=True)
        dn_mod = torch.nn.Linear(inter, hidden, bias=False)
        with torch.no_grad():
            gu_mod.weight.copy_(gu_w)
            gu_mod.bias.copy_(gu_b)
            dn_mod.weight.copy_(dn_w)
        modules = {"block.0.mlp.gate_up": gu_mod, "block.0.mlp.down": dn_mod}
        ckpt_keys = {"block.0.mlp.gate_up": "ck.mlp.gate_up.weight", "block.0.mlp.down": "ck.mlp.down.weight"}
    else:
        hidden, inter, tokens = 32, 256, 256
        gu_w = torch.randn(2 * inter, hidden, dtype=torch.float32) * 0.3
        gu_b = torch.randn(2 * inter, dtype=torch.float32) * 0.05
        modules = custom_modules if custom_modules is not None else {}
        ckpt_keys = ckpt_map if ckpt_map is not None else {}

    raw_ckpt = {}
    for mn, ck in ckpt_keys.items():
        raw_ckpt[ck] = modules[mn].weight.detach().clone().contiguous()
        if modules[mn].bias is not None:
            raw_ckpt[f"{ck[:-7]}.bias"] = modules[mn].bias.detach().clone().contiguous()
    raw_ckpt["untouched.weight"] = torch.randn(4, 4, dtype=torch.bfloat16)

    class FakeCkpt:
        def __init__(self, path):
            pass

        def keys(self):
            return tuple(raw_ckpt.keys())

        def get(self, key):
            return raw_ckpt[key]

    monkeypatch.setattr(qhi, "SafetensorsCheckpoint", FakeCkpt)
    monkeypatch.setattr(qhi, "resolve_platform", lambda s: SimpleNamespace(device="cpu"))
    monkeypatch.setattr(
        qhi, "ops",
        SimpleNamespace(
            registry=SimpleNamespace(build_table=lambda *a, **k: object()),
            use_ops=lambda *a, **k: contextlib.nullcontext(),
        ),
    )
    fake_model = SimpleNamespace(input_processor=lambda: SimpleNamespace(close=lambda: None))
    fake_cls = SimpleNamespace(from_checkpoint=lambda *a, **k: fake_model)
    monkeypatch.setattr(qhi, "get_model_class", lambda name: fake_cls)
    monkeypatch.setattr(qhi, "collect_linear_targets", lambda *a, **k: (modules, ckpt_keys))

    def _run_stages(model, input_proc, req, device):
        if with_swiglu_outlier and not custom_modules:
            for _ in range(2):
                modules["block.0.mlp.gate_up"](x_in)
                modules["block.0.mlp.down"](x_down)
        else:
            for mod in modules.values():
                mod(torch.randn(tokens, mod.weight.shape[1]))

    monkeypatch.setattr(qhi, "run_reference_stages", _run_stages)
    return {
        "modules": modules,
        "ckpt_keys": ckpt_keys,
        "raw_ckpt": raw_ckpt,
        "ck_base_gu": ckpt_keys.get("block.0.mlp.gate_up", "ck.mlp.gate_up.weight")[:-7],
    }


def test_layer_granularities_canonical_export_and_runtime_and_sim_parity(monkeypatch, tmp_path):
    # 1. Pure canonical mapping for both models (mod_name, ckpt_key, aliases)
    assert qhi.canonical_layer_prefix("prefill_layers.0.mlp.down", "wall-oss-0.5") == "prefill.layers.0.mlp.down"
    assert qhi.canonical_layer_prefix("prefill_layers.0.o_proj", "wall-oss-0.5") == "prefill.layers.0.o"
    assert qhi.canonical_layer_prefix("model.layers.0.moe.experts.0.down_proj.weight", "wall-oss-0.5") == (
        "prefill.layers.0.mlp.down"
    )
    assert qhi.canonical_layer_prefix("vision.blocks.2.qkv", "wall-oss-0.5") == "vision.blocks.2.attn.qkv"
    assert qhi.canonical_layer_prefix("prefill_layers.0.mixer.q_proj", "wall-oss-1.0-nano") == (
        "prefill_stack.layers.0.qkv"
    )
    assert qhi.canonical_layer_prefix("model.language_model.layers.0.self_attn.q_proj.weight", "wall-oss-1.0-nano") == (
        "prefill_stack.layers.0.qkv"
    )
    assert qhi.canonical_layer_prefix("prefill_layers.0.mixer.in_qkv", "wall-oss-1.0-nano") == (
        "prefill_stack.layers.0.qkv_z"
    )
    assert qhi.canonical_layer_prefix("prefill_layers.0.mixer.out_proj", "wall-oss-1.0-nano") == (
        "prefill_stack.layers.0.out"
    )
    assert qhi.canonical_layer_prefix("action_layers.0.attn.o_proj", "wall-oss-1.0-nano") == "action.layers.0.o_t"
    assert qhi.canonical_layer_prefix("flow_head.action_proj_back", "wall-oss-1.0-nano") == "action.flow_head.proj_back"
    assert qhi.canonical_layer_prefix("model.action_processor.action_proj_back.weight", "wall-oss-1.0-nano") == (
        "action.flow_head.proj_back"
    )
    # Idempotency on already-canonical keys
    for canon in ("prefill_stack.layers.0.qkv", "prefill_stack.layers.0.qkv_z", "action.layers.0.down_t"):
        assert qhi.canonical_layer_prefix(canon, "wall-oss-1.0-nano") == canon

    # 2. End-to-end calibrate_and_export -> quantization_config.json -> HiFloat8 lookup (0.5 prefixes)
    dn0 = torch.nn.Linear(32, 32, bias=False)
    dn1 = torch.nn.Linear(32, 32, bias=False)
    qk = torch.nn.Linear(32, 32, bias=False)
    custom_modules = {
        "prefill_layers.0.mlp.down": dn0,
        "prefill_layers.1.mlp.down": dn1,
        "action_layers.0.qkv": qk,
    }
    ckpt_map = {
        "prefill_layers.0.mlp.down": "model.layers.0.moe.experts.0.down_proj.weight",
        "prefill_layers.1.mlp.down": "model.layers.1.moe.experts.0.down_proj.weight",
        "action_layers.0.qkv": "model.layers.0.self_attn.qkv_proj_experts.1.weight",
    }
    _patch_calibrate_env(
        monkeypatch, tmp_path, with_swiglu_outlier=False, custom_modules=custom_modules, ckpt_map=ckpt_map
    )
    user_lg = {
        "prefill_layers.0.mlp.down": {"weight": "per_channel", "activation": "per_tensor"},
        "model.layers.1.moe.experts.0.down_proj.weight": {"weight": "per_tensor"},
        "action.layers.0.qkv": {"weight": "per_channel"},
        "model.layers.0.self_attn.qkv_proj_experts.1.weight": {"activation": "per_tensor"},
    }
    out_dir = tmp_path / "hf8_canon_out"
    bf16_ckpt_dir = tmp_path / "bf16"
    bf16_ckpt_dir.mkdir(parents=True, exist_ok=True)
    (bf16_ckpt_dir / "config.json").write_text("{}", encoding="utf-8")
    qhi.calibrate_and_export(
        model_name="wall-oss-0.5", checkpoint=bf16_ckpt_dir, output_dir=out_dir, requests=[{"r": 1}],
        device_str="cpu", act_quant="static_per_tensor", granularity="per_tensor", layer_granularities=user_lg,
        export_weights=True,
    )
    cfg = load_quantization_config(out_dir)
    lg = cfg["layer_granularities"]
    assert set(lg.keys()) == {"prefill.layers.0.mlp.down", "prefill.layers.1.mlp.down", "action.layers.0.qkv"}
    assert lg["action.layers.0.qkv"] == {"weight": "per_channel", "activation": "per_tensor"}
    assert lg["prefill.layers.0.mlp.down"]["weight"] == "per_channel"

    # solve_layer actually used the normalized override's w_gran: exported weight_scale shapes reflect it
    exported_t = load_file(str(out_dir / "model.safetensors"))
    ck0 = ckpt_map["prefill_layers.0.mlp.down"]
    ck1 = ckpt_map["prefill_layers.1.mlp.down"]
    assert exported_t[f"{ck0}.weight_scale"].shape == (32,)  # per_channel weight override took effect
    assert exported_t[f"{ck1}.weight_scale"].shape == (1,)  # explicit per_tensor override
    assert exported_t[f"{ck0}.act_scale"].shape == (1,)  # static act_scale exported with per_tensor=True
    assert cfg["act_quant"] == "static_per_tensor"

    resolved = resolve_prequantized_config(
        out_dir, cfg, "hifloat8", QuantConfig(), ("vision", "prefill", "action")
    )
    table = ops.registry.build_table(resolve_platform("cpu"))
    with ops.use_ops(table):
        hf8 = HiFloat8(**resolved.options["hifloat8"])
    # Runtime _per_tensor_for / _per_tensor_act with optimized runtime prefixes return expected values
    assert hf8._per_tensor_for("prefill.layers.0.mlp.down", "weight") is False
    assert hf8._per_tensor_act("prefill.layers.0.mlp.down") is True
    assert hf8._per_tensor_for("prefill.layers.1.mlp.down", "weight") is True
    assert hf8._per_tensor_for("action.layers.0.qkv", "weight") is False
    assert hf8._per_tensor_act("action.layers.0.qkv") is True
    # Non-overridden layer falls back to default
    assert hf8._per_tensor_for("prefill.layers.5.mlp.down", "weight") is True

    # Also verify lookup_layer_override with wallx/nano runtime prefixes for nano canonical keys
    nano_lg = qhi.normalize_layer_granularities(
        {
            "prefill_layers.0.mixer.q_proj": {"activation": "per_token", "weight": "per_tensor"},
            "model.language_model.layers.1.mlp_action_expert.down_proj.weight": {"weight": "per_channel"},
            "flow_head.action_proj_back": {"weight": "per_channel"},
        },
        "wall-oss-1.0-nano",
    )
    assert set(nano_lg.keys()) == {
        "prefill_stack.layers.0.qkv", "action.layers.1.down_t", "action.flow_head.proj_back",
    }
    # Cross static/dynamic lookup honors explicit override when called directly (policy dynamic-compatible lookup)
    assert lookup_layer_override(nano_lg, "prefill_stack.layers.0.qkv", "activation", default_per_tensor=True) is False
    assert lookup_layer_override(nano_lg, "prefill_stack.layers.0.qkv", "weight", default_per_tensor=False) is True
    assert lookup_layer_override(nano_lg, "action.layers.1.down_t", "weight", default_per_tensor=True) is False
    assert lookup_layer_override(nano_lg, "action.flow_head.proj_back", "weight", default_per_tensor=True) is False

    # 3. Sim in eval_open_loop loads exported weight_q/weight_scale only for exported layers (lin0) and
    # leaves BF16-retained layers (lin1) untouched; online quantize_weight is never used by the sim.
    cpu_table = ops.registry.build_table(resolve_platform("cpu"))
    with ops.use_ops(cpu_table), use_quant(QuantConfig()):
        lin0 = Linear(32, 32, bias=False).to_empty(device="cpu")
        lin1 = Linear(32, 32, bias=False).to_empty(device="cpu")
    with torch.no_grad():
        lin0.weight.data = torch.randn(32, 32)
        lin1.weight.data = torch.randn(32, 32)
    sim_modules = {"prefill_layers.0.mlp.down": lin0, "prefill_layers.1.mlp.down": lin1}
    sim_root = SimpleNamespace(named_modules=lambda: iter(sim_modules.items()))

    w0_q, w0_s = hf8_ref.quantize_weight(torch.randn(32, 32), mode="amax", granularity="per_channel")
    w0_deq = hf8_ref.dequantize(w0_q, w0_s)
    sim_ckpt_tensors = {
        "ck.a.weight": torch.randn(32, 32),
        "ck.a.weight.weight_q": w0_q,
        "ck.a.weight.weight_scale": w0_s,
        "ck.a.weight.act_scale": torch.tensor([0.05], dtype=torch.float32),
        "ck.b.weight": torch.randn(32, 32),
    }

    class SimCkpt:
        def __init__(self, path):
            pass

        def keys(self):
            return tuple(sim_ckpt_tensors.keys())

        def get(self, key):
            return sim_ckpt_tensors[key]

    monkeypatch.setattr(eol, "SafetensorsCheckpoint", SimCkpt)
    monkeypatch.setattr(
        eol, "wall05_weight_mapping",
        lambda m: {
            f"{mn}.weight": Source((ck,), torch.float32)
            for (mn, _), ck in zip(sim_modules.items(), ("ck.a.weight", "ck.b.weight"))
        },
    )
    gran_seen: list[str] = []
    orig_qw = eol.hf8_ref.quantize_weight

    def spy_qw(w, *, mode="amax", granularity="per_tensor", steps=31):
        gran_seen.append(granularity)
        return orig_qw(w, mode=mode, granularity=granularity, steps=steps)

    monkeypatch.setattr(eol.hf8_ref, "quantize_weight", spy_qw)
    w1_before = lin1.weight.data.clone()
    handles = eol._install_calibrated_hf8_sim(
        sim_root, "wall-oss-0.5", tmp_path, cfg, quantize_attention=False, quantize_gdn=False,
        quantize_alpha_beta=False, quantize_action_head=False, granularity=None,
        act_quant="static_per_tensor", layer_granularities=cfg["layer_granularities"],
    )
    try:
        assert gran_seen == []
        assert len(handles) == 1
        torch.testing.assert_close(lin0.weight.data.float(), w0_deq.float())
        torch.testing.assert_close(lin1.weight.data, w1_before)
        # Per-channel exported weight_scale and static act_scale are honored on the exported layer.
        x_in = torch.randn(4, 32)
        y_sim = lin0(x_in)
        xq, xs = hf8_ref.quantize_values(x_in, scale=torch.tensor([0.05]), per_tensor=True)
        y_ref = (hf8_ref.dequantize(xq, xs) @ w0_deq.t()).to(y_sim.dtype)
        torch.testing.assert_close(y_sim.float(), y_ref.float(), atol=1e-5, rtol=1e-4)
    finally:
        for q_obj, orig_apply in handles:
            q_obj.apply = orig_apply


def test_dynamic_per_token_export_omits_uncalibrated_act_scale(monkeypatch, tmp_path):
    dn0 = torch.nn.Linear(32, 32, bias=False)
    custom_modules = {"prefill_layers.0.mlp.down": dn0}
    ckpt_map = {"prefill_layers.0.mlp.down": "model.layers.0.moe.experts.0.down_proj.weight"}
    _patch_calibrate_env(
        monkeypatch, tmp_path, with_swiglu_outlier=False, custom_modules=custom_modules, ckpt_map=ckpt_map
    )
    out_dir = tmp_path / "hf8_dyn_out"
    summary = qhi.calibrate_and_export(
        model_name="wall-oss-0.5", checkpoint=tmp_path, output_dir=out_dir, requests=[{"r": 1}],
        device_str="cpu", act_quant="dynamic_per_token",
        layer_granularities={"prefill_layers.0.mlp.down": {"activation": "per_token"}},
        export_weights=True,
    )
    cfg = json.loads((out_dir / "quantization_config.json").read_text(encoding="utf-8"))
    assert cfg["act_quant"] == "dynamic_per_token"
    assert cfg["layer_granularities"] == {"prefill.layers.0.mlp.down": {"activation": "per_token"}}
    st = load_file(str(out_dir / "model.safetensors"))
    ck = ckpt_map["prefill_layers.0.mlp.down"]
    assert f"{ck}.weight_q" in st and f"{ck}.weight_scale" in st
    assert f"{ck}.act_scale" not in st  # no static scalar act_scale registered for dynamic per-token layer
    assert summary["layers"][0]["act_scale"] is None  # summary marks uncalibrated act_scale as N/A, not amax/16

