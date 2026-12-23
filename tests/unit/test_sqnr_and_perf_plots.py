"""CPU tests for SQNR common-subset aggregation, static Direct scales, GDN in_a/in_b SQNR, and perf plots."""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import eval_sqnr as es  # noqa: E402
import plot_hifloat8_report as phr  # noqa: E402
from xinfer.ops.reference import hifloat8 as hf8_ref  # noqa: E402


class _FakeQ:
    def __init__(self):
        self.apply_calls = 0

    def apply(self, layer, x):
        self.apply_calls += 1
        return x @ layer.weight.data.t()


class _FakeLin:
    def __init__(self, k: int, n: int):
        self.weight = torch.nn.Parameter(torch.randn(n, k) * 0.2)
        self.quant = _FakeQ()


def _patch_sqnr_shell(monkeypatch, modules, ckpt_keys, run_stages):
    monkeypatch.setattr(es, "resolve_platform", lambda s: SimpleNamespace(device="cpu"))
    monkeypatch.setattr(
        es, "ops",
        SimpleNamespace(
            registry=SimpleNamespace(build_table=lambda *a, **k: object()),
            use_ops=lambda *a, **k: contextlib.nullcontext(),
        ),
    )
    fake_model = SimpleNamespace(config=SimpleNamespace(model=SimpleNamespace(layer_types=None)))
    fake_model.input_processor = lambda: SimpleNamespace(close=lambda: None)
    fake_model_cls = SimpleNamespace(from_checkpoint=lambda *a, **k: fake_model)
    monkeypatch.setattr(es, "get_model_class", lambda name: fake_model_cls)
    monkeypatch.setattr(es, "collect_linear_targets", lambda *a, **k: (modules, ckpt_keys))
    monkeypatch.setattr(es, "run_reference_stages", run_stages)


def test_eval_sqnr_common_subset_stage_summary(monkeypatch, tmp_path):
    torch.manual_seed(0)
    m_all = _FakeLin(64, 32)
    m_no_mx = _FakeLin(52, 32)
    m_no_final = _FakeLin(64, 32)
    m_ah = _FakeLin(64, 32)

    modules = {
        "prefill_layers.0.mlp.down": m_all,
        "prefill_layers.0.mlp.gate_up": m_no_mx,
        "prefill_layers.1.mlp.down": m_no_final,
        "action_head.w1": m_ah,
    }
    ckpt_keys = {k: f"ck.{k}.weight" for k in modules}

    final_json = tmp_path / "final_summary.json"
    final_json.write_text(
        json.dumps({
            "layers": [
                {"ckpt_key": ckpt_keys["prefill_layers.0.mlp.down"], "weight_scale_mean": 0.02, "act_scale": 0.1},
                {"ckpt_key": ckpt_keys["prefill_layers.0.mlp.gate_up"], "weight_scale_mean": 0.02, "act_scale": 0.1},
            ]
        }),
        encoding="utf-8",
    )
    direct_json = tmp_path / "direct_summary.json"
    direct_json.write_text(
        json.dumps({
            "layers": [
                {"ckpt_key": ckpt_keys[k], "act_scale": 0.12}
                for k in modules if not k.startswith("action_head")
            ]
        }),
        encoding="utf-8",
    )

    def _run(model, input_proc, req, device):
        for mn, mod in modules.items():
            x = torch.randn(6, mod.weight.shape[1]) * (3.0 if mn.endswith("mlp.down") else 1.0)
            mod.quant.apply(mod, x)

    _patch_sqnr_shell(monkeypatch, modules, ckpt_keys, _run)
    res = es.evaluate_sqnr(
        model_name="wall-oss-0.5", checkpoint=tmp_path, requests=[{"r": 0}], device_str="cpu",
        final_summary=final_json, direct_summary=direct_json, max_eval_tokens=2,
    )
    ss = res["stage_summary"]
    assert "prefill" in ss and "action_head" in ss and "all" in ss

    pre = ss["prefill"]
    assert pre["count"] == 3 and pre["total_candidates"] == 3
    assert pre["n_common_weight"] == 1 and pre["n_common_act"] == 1 and pre["n_common_out"] == 1
    row_all = next(r for r in res["linear_layers"] if r["module_name"] == "prefill_layers.0.mlp.down")
    assert pre["w_mxfp8_db"] == pytest.approx(row_all["w_sqnr_mxfp8_db"], rel=1e-9)
    assert pre["w_hf8_direct_db"] == pytest.approx(row_all["w_sqnr_hf8_direct_db"], rel=1e-9)
    assert pre["w_hf8_final_db"] == pytest.approx(row_all["w_sqnr_hf8_final_db"], rel=1e-9)
    assert pre["w_mxfp8_db_n_valid"] == 1 and pre["w_hf8_final_db_n_valid"] == 1
    assert pre["a_hf8_direct_db"] == pytest.approx(row_all["a_sqnr_hf8_direct_db"], rel=1e-9)
    assert pre["a_hf8_final_db"] == pytest.approx(row_all["a_sqnr_hf8_final_db"], rel=1e-9)
    assert pre["out_hf8_direct_db"] == pytest.approx(row_all["out_sqnr_hf8_direct_db"], rel=1e-9)

    per_ch_vals = [
        r["w_sqnr_hf8_per_channel_db"]
        for r in res["linear_layers"]
        if r["stage"] == "prefill" and r["w_sqnr_hf8_per_channel_db"] is not None
    ]
    assert len(per_ch_vals) == 3 and pre["w_hf8_per_channel_db_n_valid"] == 3
    assert pre["w_hf8_per_channel_db"] == pytest.approx(sum(per_ch_vals) / 3, rel=1e-9)

    ah = ss["action_head"]
    assert ah["count"] == 1 and ah["n_common_weight"] == 0 and ah["n_common_act"] == 0 and ah["n_common_out"] == 0
    assert ah["w_mxfp8_db"] is None and ah["w_hf8_direct_db"] is None and ah["w_hf8_final_db"] is None
    assert ah["a_mxfp8_db"] is None and ah["a_hf8_direct_db"] is None and ah["a_hf8_final_db"] is None
    assert ah["w_mxfp8_db_n_valid"] == 0 and ah["w_hf8_direct_db_n_valid"] == 0


def test_final_summary_weight_scale_kept_when_act_scale_none(monkeypatch, tmp_path):
    fs_json = tmp_path / "per_token_final_summary.json"
    fs_json.write_text(
        json.dumps({
            "layers": [
                {"ckpt_key": "a.weight", "weight_scale_mean": 0.0123, "act_scale": None},
                {"ckpt_key": "b.weight", "weight_scale_mean": 0.0456, "act_scale": 0.1},
            ]
        }),
        encoding="utf-8",
    )
    sc = es._load_final_scales(None, fs_json)
    assert set(sc.keys()) == {"a.weight", "b.weight"}
    assert "act_scale" not in sc["a.weight"] and sc["a.weight"].get("act_scale") is None
    assert float(sc["a.weight"]["weight_scale"][0]) == pytest.approx(0.0123, rel=1e-6)
    assert float(sc["b.weight"]["weight_scale"][0]) == pytest.approx(0.0456, rel=1e-6)
    assert float(sc["b.weight"]["act_scale"][0]) == pytest.approx(0.1, rel=1e-6)

    # Full evaluate_sqnr with 2 K=64 Linear layers whose summary act_scale is None (per_token summary format)
    m_a = _FakeLin(64, 32)
    m_b = _FakeLin(64, 32)
    modules = {"prefill_layers.0.mlp.down": m_a, "prefill_layers.0.mlp.gate_up": m_b}
    ckpt_keys = {"prefill_layers.0.mlp.down": "a.weight", "prefill_layers.0.mlp.gate_up": "b.weight"}

    fs2 = tmp_path / "final_per_token.json"
    fs2.write_text(
        json.dumps({
            "layers": [
                {"ckpt_key": "a.weight", "weight_scale_mean": 0.02, "act_scale": None},
                {"ckpt_key": "b.weight", "weight_scale_mean": 0.02, "act_scale": 0.1},
            ]
        }),
        encoding="utf-8",
    )
    ds2 = tmp_path / "direct_static.json"
    ds2.write_text(
        json.dumps({
            "layers": [
                {"ckpt_key": "a.weight", "act_scale": 0.08},
                {"ckpt_key": "b.weight", "act_scale": 0.08},
            ]
        }),
        encoding="utf-8",
    )

    def _run(model, input_proc, req, device):
        for mod in modules.values():
            mod.quant.apply(mod, torch.randn(8, 64))

    _patch_sqnr_shell(monkeypatch, modules, ckpt_keys, _run)
    res = es.evaluate_sqnr(
        model_name="wall-oss-0.5", checkpoint=tmp_path, requests=[{"r": 0}], device_str="cpu",
        final_summary=fs2, direct_summary=ds2,
    )
    row_a, row_b = res["linear_layers"][0], res["linear_layers"][1]
    # Weight SQNR survives act_scale=None summary rows
    assert row_a["w_sqnr_hf8_final_db"] is not None and row_b["w_sqnr_hf8_final_db"] is not None
    # Activation/output Final SQNR only where act_scale exists
    assert row_a["a_sqnr_hf8_final_db"] is None and row_a["out_sqnr_hf8_final_db"] is None
    assert row_b["a_sqnr_hf8_final_db"] is not None
    ss = res["stage_summary"]["prefill"]
    assert ss["n_common_weight"] == 2 and ss["w_hf8_final_db"] is not None
    assert ss["w_hf8_final_db"] == pytest.approx(
        0.5 * (row_a["w_sqnr_hf8_final_db"] + row_b["w_sqnr_hf8_final_db"]), rel=1e-9
    )
    assert ss["n_common_act"] == 1 and ss["n_common_out"] == 1
    assert ss["a_hf8_final_db"] == pytest.approx(row_b["a_sqnr_hf8_final_db"], rel=1e-9)


def test_eval_sqnr_static_direct_uses_full_tokens_and_fixed_act_scale(monkeypatch, tmp_path):
    torch.manual_seed(5)
    mod = _FakeLin(64, 32)
    ck = "ck.static.weight"
    modules = {"prefill_layers.0.mlp.down": mod}
    ckpt_keys = {"prefill_layers.0.mlp.down": ck}
    x = torch.randn(50, 64) * 0.5
    x[47, 3] = 1000.0

    dc_ckpt_dir = tmp_path / "direct_ckpt"
    dc_ckpt_dir.mkdir()
    static_scale = torch.tensor([0.05], dtype=torch.float32)
    act_scale_tensor = torch.tensor([0.05], dtype=torch.float32)
    final_scales_dict = {
        ck: {
            "weight_scale": torch.tensor([0.02], dtype=torch.float32),
            "act_scale": torch.tensor([0.09], dtype=torch.float32),
        }
    }

    def fake_safetensors_ckpt(path):
        if str(path) == str(dc_ckpt_dir):
            return SimpleNamespace(
                keys=lambda: (f"{ck}.act_scale",),
                get=lambda k: act_scale_tensor if k == f"{ck}.act_scale" else None,
            )
        raise AssertionError(f"unexpected checkpoint path {path}")

    monkeypatch.setattr(es, "SafetensorsCheckpoint", fake_safetensors_ckpt)
    monkeypatch.setattr(es, "_load_final_scales", lambda fc, fs: final_scales_dict)

    def _run(model, input_proc, req, device):
        mod.quant.apply(mod, x)

    _patch_sqnr_shell(monkeypatch, modules, ckpt_keys, _run)
    res = es.evaluate_sqnr(
        model_name="wall-oss-0.5", checkpoint=tmp_path, requests=[{"r": 0}], device_str="cpu",
        direct_checkpoint=dc_ckpt_dir, max_eval_tokens=4,
    )
    assert res["direct_act_mode"] == "static_calibrated"
    row = res["linear_layers"][0]
    assert row["act_amax_max"] == pytest.approx(1000.0)

    w32 = mod.weight.data.detach().to(torch.float32)
    ws_dc = es.direct_convert_scale(w32, granularity="per_tensor")
    w_deq = hf8_ref.dequantize(*hf8_ref.quantize_values(w32, scale=ws_dc, per_tensor=True))
    xq_exp = hf8_ref.dequantize(
        *hf8_ref.quantize_values(x.to(torch.float32), scale=static_scale, per_tensor=True)
    )
    a_exp_db = es.compute_sqnr_db(x.to(torch.float32), xq_exp)
    out_exp_db = es.compute_sqnr_db(x.to(torch.float32) @ w32.t(), xq_exp @ w_deq.t())
    assert row["a_sqnr_hf8_direct_db"] == pytest.approx(a_exp_db, rel=1e-6)
    assert row["out_sqnr_hf8_direct_db"] == pytest.approx(out_exp_db, rel=1e-6)
    assert row["a_sqnr_hf8_direct_dynamic_db"] is not None
    assert abs(row["a_sqnr_hf8_direct_db"] - row["a_sqnr_hf8_direct_dynamic_db"]) > 0.5

    monkeypatch.setattr(es, "SafetensorsCheckpoint", lambda p: (_ for _ in ()).throw(AssertionError("no ckpt")))
    res2 = es.evaluate_sqnr(
        model_name="wall-oss-0.5", checkpoint=tmp_path, requests=[{"r": 0}], device_str="cpu",
    )
    assert res2["direct_act_mode"] == "dynamic_per_batch"
    row2 = res2["linear_layers"][0]
    assert row2["a_sqnr_hf8_direct_db"] is None and row2["out_sqnr_hf8_direct_db"] is None
    assert row2["a_sqnr_hf8_direct_dynamic_db"] is not None and row2["out_sqnr_hf8_direct_dynamic_db"] is not None
    assert row2["a_sqnr_hf8_direct_dynamic_db"] == pytest.approx(row["a_sqnr_hf8_direct_dynamic_db"], rel=1e-6)


def test_gdn_inab_projection_ablation_uses_shared_qkv_and_bf16_recurrence(monkeypatch, tmp_path):
    torch.manual_seed(9)
    in_a = torch.nn.Linear(16, 4, bias=True)
    in_b = torch.nn.Linear(16, 4, bias=True)
    A_log = torch.zeros(4)
    dt_bias = torch.zeros(4)

    bf16_calls: list[tuple] = []

    def bf16_recurrence(q, k, v, g, beta):
        bf16_calls.append((q.clone(), k.clone(), v.clone(), g.clone(), beta.clone()))
        return v * beta.mean() + q * g.mean()

    mixer = SimpleNamespace(in_a=in_a, in_b=in_b, A_log=A_log, dt_bias=dt_bias, _delta_rule=bf16_recurrence)
    layer = SimpleNamespace(mixer=mixer)
    fake_model = SimpleNamespace(
        config=SimpleNamespace(model=SimpleNamespace(layer_types=None)),
        prefill_layers=[layer],
    )
    fake_model.input_processor = lambda: SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(es, "resolve_platform", lambda s: SimpleNamespace(device="cpu"))
    monkeypatch.setattr(
        es, "ops",
        SimpleNamespace(
            registry=SimpleNamespace(build_table=lambda *a, **k: object()),
            use_ops=lambda *a, **k: contextlib.nullcontext(),
        ),
    )
    monkeypatch.setattr(
        es, "get_model_class", lambda name: SimpleNamespace(from_checkpoint=lambda *a, **k: fake_model)
    )
    monkeypatch.setattr(es, "collect_linear_targets", lambda *a, **k: ({}, {}))
    monkeypatch.setattr(es, "_load_final_scales", lambda fc, fs: {})

    hf8rec_calls = []

    def spy_hf8_gdr(q, k, v, g, beta, *, quantize_alpha_beta=False):
        hf8rec_calls.append((q.clone(), k.clone(), v.clone(), quantize_alpha_beta))
        return q * 0.5 + v

    monkeypatch.setattr(es.hf8_ref, "chunk_gated_delta_rule", spy_hf8_gdr)

    q = torch.randn(1, 3, 4, 8)
    k = torch.randn(1, 3, 4, 8)
    v = torch.randn(1, 3, 4, 8)

    def _run(model, input_proc, req, device):
        x = torch.randn(1, 3, 16)
        beta = mixer.in_b(x).sigmoid()
        g = -A_log.float().exp() * F.softplus(mixer.in_a(x).float() + dt_bias)
        mixer._delta_rule(q, k, v, g, beta)

    monkeypatch.setattr(es, "run_reference_stages", _run)
    res = es.evaluate_sqnr(
        model_name="wall-oss-1.0-nano", checkpoint=tmp_path, requests=[{"r": 0}], device_str="cpu",
    )
    assert len(res["gdn_layers"]) == 1
    row = res["gdn_layers"][0]
    assert row["out_sqnr_bf16rec_inab_hf8_db"] is not None and row["out_sqnr_bf16rec_inab_hf8_db"] > 0
    assert "out_sqnr_hf8rec_gbeta_unquant_db" in row and "out_sqnr_hf8rec_gbeta_qdq_db" in row
    assert "out_sqnr_hf8_bf16ab_db" not in row and "out_sqnr_hf8_quantab_db" not in row
    assert "_hf8_bmm" in row["recurrence_note"] and "_hf8_bmm" in res["gdn_sqnr_note"]

    assert len(bf16_calls) == 2
    q0, k0, v0, g0, b0 = bf16_calls[0]
    q1, k1, v1, g1, b1 = bf16_calls[1]
    torch.testing.assert_close(q0, q1, rtol=0, atol=0)
    torch.testing.assert_close(k0, k1, rtol=0, atol=0)
    torch.testing.assert_close(v0, v1, rtol=0, atol=0)
    assert (not torch.equal(g0, g1)) or (not torch.equal(b0, b1))

    assert len(hf8rec_calls) == 2
    assert len(in_a._forward_pre_hooks) == 0


def test_aggregate_sqnr_by_block_common_subset_and_plot_labels_ylim(monkeypatch, tmp_path):
    pytest.importorskip("matplotlib")
    mk = {"mxfp8": "k_mx", "direct": "k_dc", "final": "k_fn"}
    rows = [
        {"stage": "vision", "block_idx": 0, "block_type": "vit", "k_mx": 10.0, "k_dc": 12.0, "k_fn": 14.0},
        {"stage": "vision", "block_idx": 0, "block_type": "vit", "k_mx": 20.0, "k_dc": None, "k_fn": 22.0},
        {"stage": "vision", "block_idx": 0, "block_type": "vit", "k_mx": 30.0, "k_dc": 32.0, "k_fn": None},
        {"stage": "vision", "block_idx": 1, "block_type": "vit", "k_mx": 11.0, "k_dc": None, "k_fn": 13.0},
        {"stage": "vision", "block_idx": 2, "block_type": "vit", "k_mx": 15.0, "k_dc": 17.0, "k_fn": 19.0},
    ]
    bids, series, _ = phr._aggregate_sqnr_by_block({"linear_layers": rows}, "vision", mk)
    assert bids == [0, 1, 2]
    assert series["mxfp8"]["mean"][0] == pytest.approx(10.0)
    assert series["direct"]["mean"][0] == pytest.approx(12.0)
    assert series["final"]["mean"][0] == pytest.approx(14.0)
    assert series["direct"]["min"][0] == pytest.approx(12.0) and series["direct"]["max"][0] == pytest.approx(12.0)
    assert series["mxfp8"]["n_common"][0] == 1.0 and series["final"]["n_common"][0] == 1.0
    for m in ("mxfp8", "direct", "final"):
        assert np.isnan(series[m]["mean"][1]) and np.isnan(series[m]["min"][1]) and np.isnan(series[m]["max"][1])
    assert series["direct"]["mean"][2] == pytest.approx(17.0) and series["direct"]["n_common"][2] == 1.0

    def _make_row(st, bidx, a_dir_dyn, w_dc, w_mx, w_fn):
        return {
            "stage": st, "block_idx": bidx, "block_type": "vit",
            "w_sqnr_mxfp8_db": w_mx, "w_sqnr_hf8_direct_db": w_dc, "w_sqnr_hf8_final_db": w_fn,
            "a_sqnr_mxfp8_db": a_dir_dyn, "a_sqnr_hf8_direct_dynamic_db": a_dir_dyn,
            "a_sqnr_hf8_direct_db": None, "a_sqnr_hf8_final_db": a_dir_dyn + 2.0,
        }

    lin = [
        _make_row("vision", 0, 15.0, 22.0, 20.0, 48.0),
        _make_row("vision", 1, 55.0, 40.0, 35.0, 52.0),
    ]
    data_dyn = {"direct_act_mode": "dynamic_per_batch", "linear_layers": lin}
    closed = []
    orig_close = phr.plt.close
    monkeypatch.setattr(phr.plt, "close", lambda fig=None: closed.append(fig))
    try:
        phr.plot_sqnr_comparison(data_dyn, data_dyn, tmp_path / "sq_dyn")
        fig = closed[-1]
        ax_act = fig.axes[3]
        labels = [ln.get_label() for ln in ax_act.lines]
        assert "HiFloat8 Direct Dyn" in labels and "HiFloat8 Direct" not in labels
        y0, y1 = ax_act.get_ylim()
        assert y0 < 15.0 and y1 > 55.0
        wy0, wy1 = fig.axes[0].get_ylim()
        assert wy0 < 20.0 and wy1 > 52.0
    finally:
        for f in closed:
            orig_close(f)

    lin_static = [dict(r, a_sqnr_hf8_direct_db=r["a_sqnr_hf8_direct_dynamic_db"]) for r in lin]
    closed.clear()
    monkeypatch.setattr(phr.plt, "close", lambda fig=None: closed.append(fig))
    try:
        data_st = {"direct_act_mode": "static_calibrated", "linear_layers": lin_static}
        phr.plot_sqnr_comparison(data_st, data_st, tmp_path / "sq_st")
        ax_act_s = closed[-1].axes[3]
        labels_s = [ln.get_label() for ln in ax_act_s.lines]
        assert "HiFloat8 Direct" in labels_s
    finally:
        for f in closed:
            orig_close(f)


def test_msprof_reader_and_perf_msprof_plot_from_json(monkeypatch, tmp_path):
    csv_path = tmp_path / "op_summary_0.csv"
    csv_path.write_text(
        "Model Name,OP Type,Duration(us)\n"
        "m1,Cube,1000\n"
        "m2,Cube,2000\n"
        "m3,Vector,3000\n"
        "m4,Cube,4000\n",
        encoding="utf-8",
    )
    s_csv = phr.load_msprof_summary(csv_path)
    assert s_csv["tasks"] == 4 and s_csv["kernel_sum_ms"] == pytest.approx(10.0)
    s_dir = phr.load_msprof_summary(tmp_path)
    assert s_dir["tasks"] == 4 and s_dir["kernel_sum_ms"] == pytest.approx(10.0)

    j_path = tmp_path / "ms_summary.json"
    j_path.write_text(json.dumps({"tasks": 912, "kernel_sum_ms": 19.4, "mac_pct": 70}), encoding="utf-8")
    s_j = phr.load_msprof_summary(j_path)
    assert s_j["tasks"] == 912 and s_j["kernel_sum_ms"] == pytest.approx(19.4)

    with pytest.raises(ValueError):
        phr.load_msprof_summary({"tasks": 2837, "stage_sum": 25.76})

    pdir = tmp_path / "perf_in"
    pdir.mkdir()
    stage_paths = {"bf16": pdir / "s_bf.json", "hf8_final": pdir / "s_fin.json"}
    req_paths = {"bf16": pdir / "r_bf.json", "hf8_final": pdir / "r_fin.json"}
    fleet_paths = {"bf16": pdir / "f_bf.json", "hf8_final": pdir / "f_fin.json"}
    stage_paths["bf16"].write_text(json.dumps({"vision": 10.0, "prefill": 20.0, "action": 30.0, "stage_sum": 60.0}))
    stage_paths["hf8_final"].write_text(json.dumps({"stages": {"vision": 11.0, "prefill": 21.0, "action": 31.0}}))
    req_paths["bf16"].write_text(json.dumps({"total_ms": {"p50": 100.0}, "runs": 50}))
    req_paths["hf8_final"].write_text(json.dumps({"total_ms": {"p50": 50.0}, "runs": 50}))
    fleet_paths["bf16"].write_text(json.dumps({"clean_rps": 33.3, "note": "10r"}))
    fleet_paths["hf8_final"].write_text(json.dumps({"clean_rps": 66.6, "note": "20r"}))

    st_map = {"wall-oss-0.5": {k: str(v) for k, v in stage_paths.items()}}
    rq_map = {"wall-oss-0.5": {k: str(v) for k, v in req_paths.items()}}
    fl_map = {"wall-oss-0.5": {k: str(v) for k, v in fleet_paths.items()}}
    ms_map = {"wall-oss-0.5": {"bf16": str(csv_path), "hf8_final": str(j_path)}}

    captured = []
    orig_close = phr.plt.close
    monkeypatch.setattr(phr.plt, "close", lambda fig=None: captured.append(fig))
    try:
        phr.plot_perf_msprof_comparison(
            tmp_path / "out", stage_perf=st_map, req_latency=rq_map, fleet_perf=fl_map, msprof_data=ms_map
        )
        fig = captured[-1]
        assert len(fig.axes) == 6
        ax0, ax1, ax2 = fig.axes[0], fig.axes[1], fig.axes[2]
        patches0 = ax0.patches
        assert len(patches0) == 10
        assert all(b.get_y() == 0.0 for b in patches0)
        heights0 = sorted(round(float(b.get_height()), 3) for b in patches0)
        assert heights0 == sorted([10.0, 20.0, 30.0, 60.0, 100.0, 11.0, 21.0, 31.0, 63.0, 50.0])
        leg_labels = [t.get_text() for t in ax0.get_legend().get_texts()]
        assert all("Host" not in lbl for lbl in leg_labels)
        txt0 = [t.get_text() for t in ax0.texts]
        assert any("-50.0%" in t for t in txt0)
        assert all("-34.1%" not in t and "-20.1%" not in t for t in txt0)

        assert sorted(round(float(b.get_height()), 2) for b in ax1.patches) == [33.3, 66.6]
        assert sorted(round(float(b.get_height()), 2) for b in ax2.patches) == [10.0, 19.4]
        txt2 = " ".join(t.get_text() for t in ax2.texts)
        assert "4t" in txt2 and "912t" in txt2
        assert "2,837" not in txt2 and "2,278" not in txt2 and "25.76" not in txt2

        for col in range(3):
            assert len(fig.axes[3 + col].patches) == 0
    finally:
        for f in captured:
            orig_close(f)

    out_none = phr.plot_perf_msprof_comparison(tmp_path / "no_data")
    assert all(p.is_file() and p.stat().st_size > 0 for p in out_none)

    rc = phr.main([
        "--perf-only", "--out-dir", str(tmp_path / "cli_perf"),
        "--perf-json", json.dumps(st_map), "--req-lat-json", json.dumps(rq_map),
        "--msprof-json", json.dumps({"wall-oss-0.5": {"bf16": str(csv_path)}}),
    ])
    assert rc == 0 and (tmp_path / "cli_perf" / "perf_msprof_comparison.png").is_file()


def test_e2e_percentage_only_relative_to_bf16_never_other_modes(monkeypatch, tmp_path):
    pytest.importorskip("matplotlib")
    pdir = tmp_path / "rq_only"
    pdir.mkdir()
    p_mx = pdir / "mx.json"
    p_fin = pdir / "fin.json"
    p_mx.write_text(json.dumps({"total_ms": {"p50": 80.0}, "runs": 50}))
    p_fin.write_text(json.dumps({"total_ms": {"p50": 50.0}, "runs": 50}))

    captured = []
    orig_close = phr.plt.close
    monkeypatch.setattr(phr.plt, "close", lambda fig=None: captured.append(fig))
    try:
        phr.plot_perf_msprof_comparison(
            tmp_path / "no_bf", req_latency={"wall-oss-0.5": {"mxfp8": str(p_mx), "hf8_final": str(p_fin)}}
        )
        ax0 = captured[-1].axes[0]
        txts = [t.get_text() for t in ax0.texts]
        assert all("%" not in t for t in txts)
        assert any(t.startswith("80.00") for t in txts) and any(t.startswith("50.00") for t in txts)
        orig_close(captured.pop())

        phr.plot_perf_msprof_comparison(
            tmp_path / "with_bf",
            req_latency={"wall-oss-0.5": {"bf16": str(p_mx), "hf8_final": str(p_fin)}},
        )
        txts2 = [t.get_text() for t in captured[-1].axes[0].texts]
        assert any("(-37.5%)" in t for t in txts2)
        pct_labels = [t for t in txts2 if "%" in t]
        assert len(pct_labels) == 1
    finally:
        for f in captured:
            orig_close(f)


def test_main_sqnr_open_loop_does_not_overwrite_existing_figure3(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    sq = {"linear_layers": [], "stage_summary": {}}
    pdim = [{"mae": 0.03, "dim": i} for i in range(14)]
    ol = {
        "modes": {
            "hf8_final": {
                "vs_bf16_unwrapped": {
                    "mae": 0.03, "per_dim": pdim, "per_horizon": [{"step": 0, "mae": 0.03}],
                },
                "vs_bf16_continuous": {"mae": 0.03},
            }
        }
    }
    p_sq = tmp_path / "sq.json"
    p_ol = tmp_path / "ol.json"
    p_sq.write_text(json.dumps(sq), encoding="utf-8")
    p_ol.write_text(json.dumps(ol), encoding="utf-8")

    out_dir = tmp_path / "assets"
    out_dir.mkdir()
    sentinel_png = b"EXISTING_PUBLISHED_FIGURE3_PNG_SENTINEL"
    sentinel_svg = b"EXISTING_PUBLISHED_FIGURE3_SVG_SENTINEL"
    (out_dir / "perf_msprof_comparison.png").write_bytes(sentinel_png)
    (out_dir / "perf_msprof_comparison.svg").write_bytes(sentinel_svg)

    rc = phr.main([
        "--sqnr-05", str(p_sq), "--sqnr-nano", str(p_sq), "--ol-05", str(p_ol), "--ol-nano", str(p_ol),
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    assert (out_dir / "perf_msprof_comparison.png").read_bytes() == sentinel_png
    assert (out_dir / "perf_msprof_comparison.svg").read_bytes() == sentinel_svg
    assert (out_dir / "sqnr_comparison.png").is_file()
    assert (out_dir / "open_loop_comparison.png").is_file()
    printed = capsys.readouterr().out
    assert "wrote placeholder panels" not in printed
    wrote_lines = [ln for ln in printed.splitlines() if ln.startswith("wrote ")]
    assert wrote_lines and all("perf_msprof_comparison" not in ln for ln in wrote_lines)

    fresh_dir = tmp_path / "fresh_assets"
    rc2 = phr.main([
        "--sqnr-05", str(p_sq), "--sqnr-nano", str(p_sq), "--ol-05", str(p_ol), "--ol-nano", str(p_ol),
        "--out-dir", str(fresh_dir),
    ])
    assert rc2 == 0
    assert (fresh_dir / "sqnr_comparison.png").is_file()
    assert not (fresh_dir / "perf_msprof_comparison.png").exists()
    assert not (fresh_dir / "perf_msprof_comparison.svg").exists()

    ms_j = tmp_path / "ms.json"
    ms_j.write_text(json.dumps({"tasks": 123, "kernel_sum_ms": 9.9}))
    ms_map = json.dumps({"wall-oss-0.5": {"hf8_final": str(ms_j)}})
    out_exp = tmp_path / "explicit_perf"
    rc3 = phr.main([
        "--sqnr-05", str(p_sq), "--sqnr-nano", str(p_sq), "--ol-05", str(p_ol), "--ol-nano", str(p_ol),
        "--out-dir", str(out_exp), "--msprof-json", ms_map,
    ])
    assert rc3 == 0 and (out_exp / "perf_msprof_comparison.png").is_file()
