"""Focused CPU regression tests for open-loop fixed noise, baseline/cache hygiene, and HF8 reference sim."""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import eval_open_loop as eol  # noqa: E402
from xinfer import ops  # noqa: E402
from xinfer.loader.mapping import Source  # noqa: E402
from xinfer.models.layers.basic import Linear  # noqa: E402
from xinfer.models.layers.quantization import QuantConfig, use_quant  # noqa: E402
from xinfer.ops.reference import hifloat8 as hf8_ref  # noqa: E402
from xinfer.platforms import resolve_platform  # noqa: E402


def _independent_noise(index: int, seed: int, shape: tuple[int, ...] = (1, 2, 14)) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed + index)
    return torch.randn(shape, generator=g, dtype=torch.float32)


class _FakePolicyForNoise:
    instances: list["_FakePolicyForNoise"] = []
    ctor_kwargs: list[dict[str, Any]] = []
    run_noises: list[torch.Tensor] = []

    def __init__(self, model_name: str, checkpoint: str, **kwargs):
        self.kwargs = kwargs
        self.ctor_kwargs.append(dict(kwargs))
        self.op_table = None
        self.capabilities = SimpleNamespace(stage_ops=())
        self.platform = SimpleNamespace(device="cpu")
        self.engine = SimpleNamespace(cudagraph_stats=lambda: {})
        proc = dict(kwargs.get("processing") or {})
        self._gen = torch.Generator().manual_seed(int(proc.get("noise_seed") or eol.DEFAULT_NOISE_SEED))
        self.warmup_calls = 0
        self.closed = False
        type(self).instances.append(self)

    def warmup(self, reqs) -> None:
        self.warmup_calls += 1
        for _ in reqs:
            torch.randn((1, 2, 14), generator=self._gen)

    def prepare(self, req):
        noise = torch.randn((1, 2, 14), generator=self._gen)
        return SimpleNamespace(tensors={"noise": noise}, meta={})

    def run_prepared(self, prepared):
        type(self).run_noises.append(prepared.tensors["noise"].clone())
        return {"noise": prepared.tensors["noise"]}

    def finish(self, raw, prepared):
        n = raw["noise"]
        return {"action_pred": n[0].numpy(), "predict_action_norm": n.numpy()}

    def close(self) -> None:
        self.closed = True


def _install_fake_calibrated_model(monkeypatch, q_cfg: dict[str, Any]) -> SimpleNamespace:
    state = SimpleNamespace(denoise_noises=[], from_ckpt_kwargs=[], input_closed=0, output_closed=0)
    gen = torch.Generator().manual_seed(999)

    class _InputProc:
        def __call__(self, req):
            noise = torch.randn((1, 2, 14), generator=gen)
            return SimpleNamespace(tensors={"noise": noise}, meta={})

        def close(self):
            state.input_closed += 1

    def _output_proc(cpu_out, prepared):
        return {"action_pred": prepared.tensors["noise"][0].numpy()}

    def _close_out():
        state.output_closed += 1

    _output_proc.close = _close_out

    class _Model:
        def named_modules(self):
            return iter([])

        def input_processor(self):
            return _InputProc()

        def output_processor(self):
            return _output_proc

        def stage_outputs(self, stage, batch):
            return {}

        def encode_images(self, batch):
            return None

        def prefill(self, batch):
            return None

        def denoise(self, batch):
            state.denoise_noises.append(batch.inputs["noise"].cpu().clone())

    class _ModelCls:
        @classmethod
        def from_checkpoint(cls, path, **kwargs):
            state.from_ckpt_kwargs.append(dict(kwargs))
            return _Model()

    fake_ops = SimpleNamespace(
        registry=SimpleNamespace(build_table=lambda *a, **k: object()),
        use_ops=lambda t: contextlib.nullcontext(),
        warn_slow_fallbacks=lambda *a, **k: [],
    )
    monkeypatch.setattr(eol, "ops", fake_ops)
    monkeypatch.setattr(eol, "get_model_class", lambda name: _ModelCls)
    monkeypatch.setattr(eol, "load_quantization_config", lambda path: q_cfg)
    monkeypatch.setattr(eol, "SafetensorsCheckpoint", _fake_ckpt_cls({}))
    monkeypatch.setattr(eol, "wall05_weight_mapping", lambda m: {})
    monkeypatch.setattr(eol, "nano_weight_mapping", lambda m: {})
    return state


def test_policy_and_calibrated_ref_share_identical_fixed_noise(monkeypatch):
    requests = [{"r": i} for i in range(4)]
    _FakePolicyForNoise.ctor_kwargs.clear()
    _FakePolicyForNoise.run_noises.clear()

    monkeypatch.setattr(eol, "Policy", _FakePolicyForNoise)

    for model_opts in ({"processing": {"num_steps": 7}}, {"processing": None}):
        monkeypatch.setattr(eol, "ops", SimpleNamespace(warn_slow_fallbacks=lambda *a, **k: []))
        _FakePolicyForNoise.run_noises.clear()
        res = eol._run_policy_eval(
            "wall-oss-0.5",
            Path("bf16_ckpt"),
            requests,
            device="cpu",
            quantization="bf16",
            model_options=model_opts,
            numerics="reference",
        )
        pol_kw = _FakePolicyForNoise.ctor_kwargs[-1]
        assert pol_kw["processing"]["noise_seed"] == eol.DEFAULT_NOISE_SEED
        assert pol_kw["processing"].get("num_steps") == (7 if (model_opts or {}).get("processing") else None)
        assert res["continuous_actions"] is not None and len(res["continuous_actions"]) == len(requests)
        assert "captures_after_warmup" in res and "slow_fallbacks" in res
        pol_noises = list(_FakePolicyForNoise.run_noises)

        state = _install_fake_calibrated_model(monkeypatch, {})
        ref_res = eol._run_calibrated_ref_eval(
            "wall-oss-0.5",
            Path("bf16_ckpt"),
            Path("hf8_ckpt"),
            requests,
            device="cpu",
        )
        assert len(ref_res["actions"]) == len(requests)
        ref_noises = state.denoise_noises
        assert len(pol_noises) == len(ref_noises) == len(requests)
        for i in range(len(requests)):
            expected = _independent_noise(i, eol.DEFAULT_NOISE_SEED)
            torch.testing.assert_close(pol_noises[i], expected, rtol=0, atol=0)
            torch.testing.assert_close(ref_noises[i], pol_noises[i], rtol=0, atol=0)
        # Adjacent requests must not share the same initial noise.
        assert not torch.equal(ref_noises[0], ref_noises[1])
        assert state.from_ckpt_kwargs[0]["processing"]["noise_seed"] == eol.DEFAULT_NOISE_SEED
        assert state.input_closed == 1 and state.output_closed == 1

    # Explicit non-default seed propagates to both paths and into processing.
    monkeypatch.setattr(eol, "ops", SimpleNamespace(warn_slow_fallbacks=lambda *a, **k: []))
    _FakePolicyForNoise.run_noises.clear()
    eol._run_policy_eval(
        "wall-oss-1.0-nano",
        Path("bf16"),
        requests,
        device="cpu",
        quantization=None,
        model_options={"processing": {"noise_seed": 4242}},
    )
    pol_noises = list(_FakePolicyForNoise.run_noises)
    state = _install_fake_calibrated_model(monkeypatch, {})
    eol._run_calibrated_ref_eval(
        "wall-oss-1.0-nano",
        Path("bf16"),
        Path("hf8"),
        requests,
        device="cpu",
        processing={"noise_seed": 4242},
        noise_seed=4242,
    )
    for i in range(len(requests)):
        expected = _independent_noise(i, 4242)
        torch.testing.assert_close(pol_noises[i], expected, rtol=0, atol=0)
        torch.testing.assert_close(state.denoise_noises[i], pol_noises[i], rtol=0, atol=0)


def _make_linear(in_f: int, out_f: int, bias: bool = True) -> Linear:
    table = ops.registry.build_table(resolve_platform("cpu"))
    with ops.use_ops(table), use_quant(QuantConfig()):
        lin = Linear(in_f, out_f, bias=bias).to_empty(device="cpu")
    with torch.no_grad():
        lin.weight.data = torch.randn(out_f, in_f) * 0.3
        if bias and lin.bias is not None:
            lin.bias.data = torch.randn(out_f) * 0.1
    return lin


def _fake_ckpt_cls(tensors: dict[str, torch.Tensor]):
    class _Ckpt:
        def __init__(self, path):
            pass

        def keys(self):
            return tuple(tensors.keys())

        def get(self, key):
            return tensors[key]

    return _Ckpt


def test_calibrated_sim_qcfg_gating_weights_bias_and_swiglu(monkeypatch, tmp_path):
    torch.manual_seed(17)
    hidden, inter = 6, 8
    gu = _make_linear(hidden, 2 * inter, bias=True)
    dn = _make_linear(inter, hidden, bias=False)
    in_a = _make_linear(hidden, 4, bias=False)
    head_w1 = _make_linear(hidden, 4, bias=False)
    t_mlp = _make_linear(hidden, 4, bias=False)
    bf16_only = _make_linear(inter, hidden, bias=True)

    gu_orig_w = gu.weight.data.clone()
    gu_orig_b = gu.bias.data.clone()
    dn_orig_w = dn.weight.data.clone()
    bf16_w_before = bf16_only.weight.data.clone()
    bf16_b_before = bf16_only.bias.data.clone()
    in_a_w_before = in_a.weight.data.clone()
    head_w_before = head_w1.weight.data.clone()

    # Export algebra for gate_up (/s on up weight & bias) and down (*s on weight), calibrated on scaled act.
    s = torch.linspace(1.5, 3.0, inter, dtype=torch.float32)
    gu_w_scaled = gu_orig_w.clone()
    gu_w_scaled[inter:] = gu_w_scaled[inter:] / s[:, None]
    gu_b_scaled = gu_orig_b.clone()
    gu_b_scaled[inter:] = gu_b_scaled[inter:] / s
    dn_w_scaled = dn_orig_w * s[None, :]

    gu_wq, gu_ws = hf8_ref.quantize_weight(gu_w_scaled, mode="amax", granularity="per_channel")
    dn_wq, dn_ws = hf8_ref.quantize_weight(dn_w_scaled, mode="amax", granularity="per_tensor")
    gu_act_s = torch.tensor([0.125], dtype=torch.float32)
    dn_act_s = torch.tensor([0.0625], dtype=torch.float32)

    ck_gu = "model.layers.0.mlp.gate_up_proj.weight"
    ck_dn = "model.layers.0.mlp.down_proj.weight"
    ck_ia = "model.layers.0.mixer.in_a.weight"
    ck_hw = "action_preprocessor.w1.weight"
    ck_tm = "action_preprocessor.time_mlp_in.weight"
    gu_bias_key = f"{ck_gu[:-7]}.bias"

    tensors = {
        f"{ck_gu}.weight_q": gu_wq,
        f"{ck_gu}.weight_scale": gu_ws,
        f"{ck_gu}.act_scale": gu_act_s,
        gu_bias_key: gu_b_scaled,  # exported (already SwiGLU-rescaled) bias
        f"{ck_dn}.weight_q": dn_wq,
        f"{ck_dn}.weight_scale": dn_ws,
        f"{ck_dn}.act_scale": dn_act_s,
        # These layers ALSO have exported weight_q, but switches disable them:
        f"{ck_ia}.weight_q": gu_wq[:4].clone(),
        f"{ck_ia}.weight_scale": torch.tensor([0.01]),
        f"{ck_ia}.act_scale": torch.tensor([0.1]),
        f"{ck_hw}.weight_q": gu_wq[:4].clone(),
        f"{ck_hw}.weight_scale": torch.tensor([0.01]),
        f"{ck_hw}.act_scale": torch.tensor([0.1]),
        f"{ck_tm}.weight_q": gu_wq[:4].clone(),
        f"{ck_tm}.weight_scale": torch.tensor([0.01]),
        f"{ck_tm}.act_scale": torch.tensor([0.1]),
        # BF16-retained weight present without weight_q:
        "ck.bf16.weight": torch.randn_like(dn_orig_w),
    }
    ck_keys = {
        "prefill_layers.0.mlp.gate_up": (ck_gu, Source((ck_gu,), torch.bfloat16)),
        "prefill_layers.0.mlp.down": (ck_dn, Source((ck_dn,), torch.bfloat16)),
        "prefill_layers.0.mixer.in_a": (ck_ia, Source((ck_ia,), torch.bfloat16)),
        "flow_head.w1": (ck_hw, Source((ck_hw,), torch.float32)),
        "flow_head.time_mlp_in": (ck_tm, Source((ck_tm,), torch.float32)),
        "prefill_layers.1.mlp.down": ("ck.bf16.weight", Source(("ck.bf16.weight",), torch.bfloat16)),
    }
    mods = {
        "prefill_layers.0.mlp.gate_up": gu,
        "prefill_layers.0.mlp.down": dn,
        "prefill_layers.0.mixer.in_a": in_a,
        "flow_head.w1": head_w1,
        "flow_head.time_mlp_in": t_mlp,
        "prefill_layers.1.mlp.down": bf16_only,
    }
    sim_root = SimpleNamespace(named_modules=lambda: iter(mods.items()))
    monkeypatch.setattr(eol, "SafetensorsCheckpoint", _fake_ckpt_cls(tensors))
    monkeypatch.setattr(eol, "wall05_weight_mapping", lambda m: {
        f"{mn}.weight": src for mn, (_, src) in ck_keys.items()
    })

    q_cfg = {
        "quantize_attention": False,
        "quantize_gdn": False,
        "quantize_alpha_beta": False,
        "quantize_action_head": False,
        "act_quant": "static_per_tensor",
        "granularity": "per_tensor",
    }
    handles = eol._install_calibrated_hf8_sim(
        sim_root,
        "wall-oss-0.5",
        tmp_path,
        q_cfg,
        quantize_attention=None,
        quantize_gdn=None,
        quantize_alpha_beta=None,
        quantize_action_head=None,
        granularity=None,
        act_quant=None,
    )
    try:
        # Exactly gate_up and down are simulated.
        assert len(handles) == 2
        # gate_up weight from exported weight_q (NOT online requantization of unscaled gu_orig_w).
        torch.testing.assert_close(gu.weight.data, hf8_ref.dequantize(gu_wq, gu_ws), rtol=0, atol=0)
        assert not torch.equal(gu.weight.data, gu_orig_w)
        torch.testing.assert_close(gu.bias.data, gu_b_scaled, rtol=0, atol=0)
        torch.testing.assert_close(dn.weight.data, hf8_ref.dequantize(dn_wq, dn_ws), rtol=0, atol=0)

        # Switched-off or BF16-retained layers keep original weights/bias and original quant.apply.
        assert torch.equal(in_a.weight.data, in_a_w_before)
        assert torch.equal(head_w1.weight.data, head_w_before)
        assert torch.equal(bf16_only.weight.data, bf16_w_before)
        assert torch.equal(bf16_only.bias.data, bf16_b_before)
        assert "apply" not in in_a.quant.__dict__
        assert "apply" not in head_w1.quant.__dict__
        assert "apply" not in bf16_only.quant.__dict__

        # Forward activation quantization uses the layer's static act_scale (per_tensor), and
        # rescaled gate_up -> SwiGLU -> down matches manual reference algebra.
        x = torch.randn(5, hidden)
        h_sim = gu(x)
        xq, xs = hf8_ref.quantize_values(x, scale=gu_act_s, per_tensor=True)
        gu_deq = hf8_ref.dequantize(gu_wq, gu_ws)
        h_manual = torch.nn.functional.linear(hf8_ref.dequantize(xq, xs), gu_deq, gu_b_scaled)
        torch.testing.assert_close(h_sim, h_manual, atol=1e-4, rtol=1e-4)

        g_part, u_part = h_sim.chunk(2, dim=-1)
        act_down = torch.nn.functional.silu(g_part) * u_part
        y_sim = dn(act_down)
        dq, ds = hf8_ref.quantize_values(act_down, scale=dn_act_s, per_tensor=True)
        dn_deq = hf8_ref.dequantize(dn_wq, dn_ws)
        y_manual = torch.nn.functional.linear(hf8_ref.dequantize(dq, ds), dn_deq)
        torch.testing.assert_close(y_sim, y_manual, atol=1e-4, rtol=1e-4)
    finally:
        handles.restore_all()
    assert "apply" not in gu.quant.__dict__ and "apply" not in dn.quant.__dict__


def test_calibrated_sim_act_granularity_and_missing_static_scale(monkeypatch, tmp_path):
    hidden = 8
    lin = _make_linear(hidden, hidden, bias=False)
    orig_w = lin.weight.data.clone()
    ck = "model.layers.0.mlp.down_proj.weight"
    wq, ws = hf8_ref.quantize_weight(orig_w, mode="amax", granularity="per_tensor")
    sim_root = SimpleNamespace(named_modules=lambda: iter([("prefill_layers.0.mlp.down", lin)]))
    monkeypatch.setattr(
        eol, "wall05_weight_mapping",
        lambda m: {"prefill_layers.0.mlp.down.weight": Source((ck,), torch.float32)},
    )

    calls: list[tuple[bool, int]] = []
    orig_qv = hf8_ref.quantize_values

    def spy_qv(x32, *, scale=None, per_tensor=False):
        q, s = orig_qv(x32, scale=scale, per_tensor=per_tensor)
        calls.append((per_tensor, int(s.numel())))
        return q, s

    monkeypatch.setattr(eol.hf8_ref, "quantize_values", spy_qv)

    # 1) dynamic + granularity per_tensor defaults to per_tensor activation, matching HiFloat8 semantics.
    tensors_dyn = {f"{ck}.weight_q": wq, f"{ck}.weight_scale": ws}
    monkeypatch.setattr(eol, "SafetensorsCheckpoint", _fake_ckpt_cls(tensors_dyn))
    cfg_dyn = {"act_quant": "dynamic", "granularity": "per_tensor", "quantize_attention": False}
    handles = eol._install_calibrated_hf8_sim(sim_root, "wall-oss-0.5", tmp_path, cfg_dyn)
    try:
        calls.clear()
        _ = lin(torch.randn(4, hidden))
        assert calls == [(True, 1)], f"dynamic+per_tensor must quantize per_tensor, got {calls}"
    finally:
        handles.restore_all()

    # 2) dynamic_per_token stays per_token with row-wise scales.
    handles = eol._install_calibrated_hf8_sim(sim_root, "wall-oss-0.5", tmp_path, {"act_quant": "dynamic_per_token"})
    try:
        calls.clear()
        _ = lin(torch.randn(4, hidden))
        assert calls == [(False, 4)], f"dynamic_per_token must use row scales, got {calls}"
    finally:
        handles.restore_all()

    # 3) static act_quant without exported act_scale raises clearly (no silent fallback to dynamic).
    handles = eol._install_calibrated_hf8_sim(
        sim_root, "wall-oss-0.5", tmp_path, {"act_quant": "static_per_tensor"}
    )
    try:
        calls.clear()
        with pytest.raises(ValueError) as excinfo:
            _ = lin(torch.randn(4, hidden))
        msg = str(excinfo.value)
        assert "act_scale" in msg and "prefill_layers.0.mlp.down" in msg
        assert calls == []  # quantize_values never called without static scale
    finally:
        handles.restore_all()


def test_calibrated_sim_vision_attention_hook_gdn_default_and_restore(monkeypatch, tmp_path):
    monkeypatch.setattr(eol, "SafetensorsCheckpoint", _fake_ckpt_cls({}))
    monkeypatch.setattr(eol, "wall05_weight_mapping", lambda m: {})
    monkeypatch.setattr(eol, "nano_weight_mapping", lambda m: {})

    orig_attn0 = object()
    orig_attn1 = object()
    blk0 = SimpleNamespace(_attention=orig_attn0)
    blk1 = SimpleNamespace(_attention=orig_attn1)
    def orig_gdn(*a, **k):
        return None
    mixer = SimpleNamespace(_delta_rule=orig_gdn)
    layer = SimpleNamespace(mixer=mixer)
    sim_root = SimpleNamespace(
        vision=SimpleNamespace(blocks=[blk0, blk1]),
        prefill_layers=[layer],
        action_layers=[],
        named_modules=lambda: iter([]),
    )

    # quantize_gdn omitted -> default False (follows q_cfg fallback False); quantize_attention default True.
    handles = eol._install_calibrated_hf8_sim(sim_root, "wall-oss-1.0-nano", tmp_path, {})
    try:
        assert blk0._attention is hf8_ref.varlen_attention
        assert blk1._attention is hf8_ref.varlen_attention
        assert mixer._delta_rule is orig_gdn  # GDN stays BF16 by default
    finally:
        handles.restore_all()
    assert blk0._attention is orig_attn0 and blk1._attention is orig_attn1
    assert mixer._delta_rule is orig_gdn

    # Explicit quantize_gdn=True installs GDN recurrence quant hook and restores cleanly.
    handles = eol._install_calibrated_hf8_sim(
        sim_root, "wall-oss-1.0-nano", tmp_path, {"quantize_attention": False, "quantize_gdn": True}
    )
    try:
        assert mixer._delta_rule is not orig_gdn
        assert blk0._attention is orig_attn0
    finally:
        handles.restore_all()
    assert mixer._delta_rule is orig_gdn

    # Vision block missing _attention triggers error and rolls back already-installed hooks.
    bad_blk = SimpleNamespace()
    sim_root.vision.blocks.append(bad_blk)
    with pytest.raises(RuntimeError, match="vision attention"):
        eol._install_calibrated_hf8_sim(sim_root, "wall-oss-1.0-nano", tmp_path, {"quantize_attention": True})
    assert blk0._attention is orig_attn0 and blk1._attention is orig_attn1


def test_run_calibrated_ref_resolves_qcfg_and_cli_none_overrides(monkeypatch, tmp_path):
    q_cfg = {
        "quantize_attention": False,
        "quantize_gdn": True,
        "quantize_alpha_beta": True,
        "quantize_action_head": False,
        "granularity": "per_channel",
        "act_quant": "dynamic_per_token",
    }
    state = _install_fake_calibrated_model(monkeypatch, q_cfg)
    captured: list[dict[str, Any]] = []

    def _spy_install(*args, **kwargs):
        captured.append(kwargs)
        return []

    monkeypatch.setattr(eol, "_install_calibrated_hf8_sim", _spy_install)
    eol._run_calibrated_ref_eval("wall-oss-0.5", tmp_path, tmp_path, [{"r": 0}], device="cpu")
    kw = captured[-1]
    assert kw["quantize_attention"] is False
    assert kw["quantize_gdn"] is True
    assert kw["quantize_alpha_beta"] is True
    assert kw["quantize_action_head"] is False
    assert kw["granularity"] == "per_channel"
    assert kw["act_quant"] == "dynamic_per_token"

    # Explicit args override q_cfg.
    eol._run_calibrated_ref_eval(
        "wall-oss-0.5", tmp_path, tmp_path, [{"r": 0}], device="cpu", quantize_gdn=False, granularity="per_tensor"
    )
    assert captured[-1]["quantize_gdn"] is False
    assert captured[-1]["granularity"] == "per_tensor"
    assert state.input_closed == 2 and state.output_closed == 2

    # CLI flags default to None (resolved from q_cfg downstream), explicit flags pass through.
    cli_kwargs: list[dict[str, Any]] = []
    monkeypatch.setattr(eol, "load_eval_dataset", lambda *a, **k: ([{"r": 0}], [{"id": "a"}]))
    monkeypatch.setattr(
        eol,
        "_run_policy_eval",
        lambda m, c, reqs, **k: {
            "actions": [np.zeros((2, 14), dtype=np.float32) for _ in reqs],
            "continuous_actions": None,
            "slow_fallbacks": [],
            "captures_after_warmup": 0,
        },
    )

    def _fake_ref(m, bf16_c, s_c, reqs, **k):
        cli_kwargs.append(k)
        return {
            "actions": [np.zeros((2, 14), dtype=np.float32) for _ in reqs],
            "continuous_actions": None,
            "slow_fallbacks": [],
            "captures_after_warmup": 0,
        }

    monkeypatch.setattr(eol, "_run_calibrated_ref_eval", _fake_ref)
    base_argv = [
        "--model", "wall-oss-0.5", "--bf16-checkpoint", str(tmp_path), "--requests", str(tmp_path),
        "--mode", "cr", "--runner", "calibrated_ref", "--out-json", str(tmp_path / "ol_cr.json"),
    ]
    assert eol.main(base_argv) == 0
    for key in (
        "quantize_attention", "quantize_gdn", "quantize_alpha_beta",
        "quantize_action_head", "granularity", "act_quant",
    ):
        assert cli_kwargs[-1][key] is None, f"{key} should default to None on CLI"
    assert eol.main(base_argv + ["--no-quantize-attention", "--quantize-gdn", "--granularity", "per_channel"]) == 0
    assert cli_kwargs[-1]["quantize_attention"] is False
    assert cli_kwargs[-1]["quantize_gdn"] is True
    assert cli_kwargs[-1]["granularity"] == "per_channel"


def _write_manifest_dataset(root: Path, kind: str = "flow") -> Path:
    sub = root / kind
    sub.mkdir(parents=True, exist_ok=True)
    lines = []
    for idx in range(2):
        fname = f"{kind}/req_{idx}.msgpack"
        (root / fname).write_bytes(f"{kind}-payload-{idx}-v1".encode("utf-8"))
        lines.append(json.dumps({"id": f"{kind}_{idx}", "kind": kind, "file": fname}))
    (root / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def test_baseline_not_polluted_by_target_quant_options_and_cache_invalidates(monkeypatch, tmp_path, capsys):
    data_dir = _write_manifest_dataset(tmp_path / "data", "flow")
    rtc_lines = []
    rtc_dir = data_dir / "rtc"
    rtc_dir.mkdir(exist_ok=True)
    for idx in range(2):
        fname = f"rtc/req_{idx}.msgpack"
        (data_dir / fname).write_bytes(f"rtc-payload-{idx}".encode("utf-8"))
        rtc_lines.append(json.dumps({"id": f"rtc_{idx}", "kind": "rtc", "file": fname}))
    (data_dir / "manifest.jsonl").write_text(
        (data_dir / "manifest.jsonl").read_text(encoding="utf-8")
        + "\n"
        + "\n".join(rtc_lines)
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(eol, "read_requests", lambda p: [{"payload": Path(p).read_bytes()}])

    policy_calls: list[dict[str, Any]] = []
    baseline_runs: list[int] = []

    class _TrackingPolicy:
        def __init__(self, model_name, ckpt, **kwargs):
            self.kwargs = kwargs
            self.is_base = kwargs.get("quantization") == "bf16"
            policy_calls.append(dict(kwargs))
            if self.is_base:
                baseline_runs.append(1)
            self._offset = 0.0
            proc = kwargs.get("processing") or {}
            self._num_steps = int(proc.get("num_steps", 5))
            self._norm_key = str(kwargs.get("norm_key", "ex_normal"))

        op_table = None
        capabilities = SimpleNamespace(stage_ops=())
        platform = SimpleNamespace(device="cpu")
        engine = SimpleNamespace(cudagraph_stats=lambda: {})

        def warmup(self, reqs):
            return None

        def prepare(self, req):
            return SimpleNamespace(tensors={"noise": torch.zeros((1, 2, 14))}, meta={})

        def run_prepared(self, prepared):
            return {}

        def finish(self, raw, prepared):
            base_val = self._num_steps * 0.1 + (0.5 if self._norm_key == "alt_norm" else 0.0)
            arr = np.full((2, 14), base_val, dtype=np.float32)
            return {"action_pred": arr, "predict_action_norm": arr[None]}

        def close(self):
            pass

    monkeypatch.setattr(eol, "Policy", _TrackingPolicy)

    bf16_ckpt = tmp_path / "bf16_ckpt"
    bf16_ckpt.mkdir()
    (bf16_ckpt / "model.safetensors").write_bytes(b"fake-safetensors")
    (bf16_ckpt / "normalizer_action.pth").write_bytes(b"norm-v1")

    cache_path = tmp_path / "bf16_cache.npz"
    out_json = tmp_path / "ol.json"

    def _run_once(mode: str, model_opts: dict | None, extra_cli: list[str] | None = None, out_p: Path = out_json):
        argv = [
            "--model", "wall-oss-0.5",
            "--bf16-checkpoint", str(bf16_ckpt),
            "--requests", str(data_dir),
            "--num-samples", "2",
            "--mode", mode,
            "--bf16-cache", str(cache_path),
            "--out-json", str(out_p),
        ]
        if model_opts is not None:
            argv += ["--model-options", json.dumps(model_opts)]
        if extra_cli:
            argv += extra_cli
        return eol.main(argv)

    target_opts = {
        "quantization": "mxfp8",
        "quantization_config": str(tmp_path / "target_qc.json"),
        "granularity": "per_channel",
        "act_quant": "dynamic",
        "quantize_gdn": True,
        "layer_granularities": {"prefill.layers.0.mlp.down": {"weight": "per_channel"}},
        "norm_key": "alt_norm",
        "image_preprocess_device": "cpu",
        "processing": {"num_steps": 9},
    }
    qc_file = tmp_path / "cli_qc.json"
    qc_file.write_text("{}", encoding="utf-8")

    # 1) Baseline Policy must be pure BF16 without target quant options; shares processing/num_steps/norm_key.
    assert _run_once("hf8", target_opts, ["--quantization-config", str(qc_file)], out_p=tmp_path / "ol1.json") == 0
    base_kw, tgt_kw = policy_calls[0], policy_calls[1]
    assert base_kw["quantization"] == "bf16"
    assert base_kw["numerics"] == "reference"
    for bad in (
        "quantization_config", "granularity", "act_quant", "quantize_gdn", "layer_granularities",
    ):
        assert bad not in base_kw, f"baseline must not receive {bad}"
    assert base_kw["processing"] == {"num_steps": 9, "noise_seed": eol.DEFAULT_NOISE_SEED}
    assert base_kw["norm_key"] == "alt_norm"
    assert base_kw["image_preprocess_device"] == "cpu"
    assert tgt_kw.get("quantization_config") in (target_opts["quantization_config"], str(qc_file))
    assert tgt_kw["processing"]["num_steps"] == 9
    assert len(baseline_runs) == 1
    assert cache_path.is_file() and cache_path.with_suffix(".cont.npz").is_file()

    # 2) Identical baseline settings -> validated cache hit (no new BF16 baseline run), same output.
    assert _run_once("hf8_2", dict(target_opts), ["--quantization", "mxfp8"], out_p=tmp_path / "ol2.json") == 0
    cap = capsys.readouterr()
    assert "using validated BF16 cache" in cap.out
    assert len(baseline_runs) == 1

    # 3) Changing processing num_steps invalidates cache and recomputes baseline with new num_steps.
    opts_num10 = dict(target_opts, processing={"num_steps": 10})
    assert _run_once("hf8", opts_num10, None, out_p=tmp_path / "ol3.json") == 0
    assert len(baseline_runs) == 2
    d3 = json.loads((tmp_path / "ol3.json").read_text(encoding="utf-8"))
    assert d3["modes"]["hf8"]["vs_bf16"]["mae"] == pytest.approx(0.0, abs=1e-7)
    assert d3["modes"]["hf8"]["vs_bf16_continuous"]["mae"] == pytest.approx(0.0, abs=1e-7)

    # 4) Changing non-processing common option (norm_key) invalidates cache too.
    opts_norm = dict(opts_num10, norm_key="ex_normal")
    assert _run_once("hf8", opts_norm, None, out_p=tmp_path / "ol4.json") == 0
    assert len(baseline_runs) == 3

    # 5) Legacy cache lacking meta is never reused and gets overwritten with metadata.
    before_meta_len = len(baseline_runs)
    np.savez(cache_path, *[np.zeros((2, 14), dtype=np.float32) for _ in range(2)])
    assert _run_once("hf8", opts_norm, None, out_p=tmp_path / "ol5.json") == 0
    assert len(baseline_runs) == before_meta_len + 1
    with np.load(cache_path, allow_pickle=False) as z:
        assert "meta" in z.files
        saved_meta = json.loads(str(z["meta"].item()))
    assert saved_meta["noise_scheme"] == "fixed_per_request_v1"
    assert saved_meta["processing"]["num_steps"] == 10
    assert saved_meta["processing"]["noise_seed"] == eol.DEFAULT_NOISE_SEED
    assert saved_meta["baseline_quantization"] == "bf16"

    # 6) Changing kind (different sample identities) invalidates the cache.
    assert _run_once("rtc_m", opts_norm, ["--kind", "rtc"], out_p=tmp_path / "rtc_out.json") == 0
    assert len(baseline_runs) == before_meta_len + 2

    # 7) Modifying sample file content invalidates cache via sha256 fingerprint.
    (data_dir / "flow" / "req_0.msgpack").write_bytes(b"flow-payload-0-v2-CHANGED")
    assert _run_once("hf8", opts_norm, None, out_p=tmp_path / "ol6.json") == 0
    assert len(baseline_runs) == before_meta_len + 3


def test_cache_missing_continuous_warns_and_never_reads_stale_cont(monkeypatch, tmp_path, capsys):
    data_dir = _write_manifest_dataset(tmp_path / "data", "flow")
    monkeypatch.setattr(eol, "read_requests", lambda p: [{"payload": Path(p).read_bytes()}])
    have_cont = {"flag": True}
    baseline_runs: list[int] = []

    class _ContPolicy:
        def __init__(self, model_name, ckpt, **kwargs):
            self.is_base = kwargs.get("quantization") == "bf16"
            if self.is_base:
                baseline_runs.append(1)

        op_table = None
        capabilities = SimpleNamespace(stage_ops=())
        platform = SimpleNamespace(device="cpu")
        engine = SimpleNamespace(cudagraph_stats=lambda: {})

        def warmup(self, reqs):
            return None

        def prepare(self, req):
            return SimpleNamespace(tensors={"noise": torch.zeros((1, 2, 14))}, meta={})

        def run_prepared(self, prepared):
            return {}

        def finish(self, raw, prepared):
            arr = np.full((2, 14), 0.25, dtype=np.float32)
            out: dict[str, Any] = {"action_pred": arr}
            if have_cont["flag"]:
                out["predict_action_norm"] = arr[None]
            return out

        def close(self):
            pass

    monkeypatch.setattr(eol, "Policy", _ContPolicy)
    bf16_ckpt = tmp_path / "bf16_ckpt"
    bf16_ckpt.mkdir()
    cache_path = tmp_path / "cache.npz"
    cont_path = cache_path.with_suffix(".cont.npz")
    argv = [
        "--model", "wall-oss-0.5", "--bf16-checkpoint", str(bf16_ckpt), "--requests", str(data_dir),
        "--num-samples", "2", "--bf16-cache", str(cache_path),
    ]
    assert eol.main(argv + ["--mode", "m1", "--out-json", str(tmp_path / "a.json")]) == 0
    assert len(baseline_runs) == 1 and cont_path.is_file()

    # Main cache hit + valid .cont.npz -> continuous metrics populated.
    assert eol.main(argv + ["--mode", "m2", "--out-json", str(tmp_path / "b.json")]) == 0
    assert len(baseline_runs) == 1
    d_b = json.loads((tmp_path / "b.json").read_text(encoding="utf-8"))
    assert d_b["modes"]["m2"]["vs_bf16_continuous"]["mae"] == pytest.approx(0.0, abs=1e-7)

    # Main cache hit but missing .cont.npz -> warning and vs_bf16_continuous=None, no baseline rerun.
    cont_path.unlink()
    assert eol.main(argv + ["--mode", "m3", "--out-json", str(tmp_path / "c.json")]) == 0
    assert len(baseline_runs) == 1
    cap = capsys.readouterr()
    assert "vs_bf16_continuous" in cap.out and "warning" in cap.out
    d_c = json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))
    assert d_c["modes"]["m3"]["vs_bf16_continuous"] is None
    assert d_c["modes"]["m3"]["vs_bf16"] is not None

    # Baseline without continuous writes has_continuous=0; stale .cont.npz left behind must be ignored.
    have_cont["flag"] = False
    argv_nocont = argv + ["--model-options", json.dumps({"processing": {"num_steps": 8}})]
    assert eol.main(argv_nocont + ["--mode", "m4", "--out-json", str(tmp_path / "d.json")]) == 0
    assert len(baseline_runs) == 2  # num_steps change invalidated main cache -> fresh baseline written
    assert not cont_path.exists(), "stale .cont.npz must be removed when fresh baseline has no continuous output"
    np.savez(
        cont_path,
        meta=np.array(json.dumps({})),
        **{f"arr_{i}": np.ones((2, 14), dtype=np.float32) for i in range(2)},
    )
    assert eol.main(argv_nocont + ["--mode", "m5", "--out-json", str(tmp_path / "e.json")]) == 0
    assert len(baseline_runs) == 2  # still main cache hit
    d_e = json.loads((tmp_path / "e.json").read_text(encoding="utf-8"))
    assert d_e["modes"]["m5"]["vs_bf16_continuous"] is None


def test_out_json_merge_legacy_no_false_reject_and_mismatch_rejected_before_write(monkeypatch, tmp_path):
    top_meta = {
        "requests": str((tmp_path / "reqs").resolve()),
        "kind": "flow",
        "noise_seed": eol.DEFAULT_NOISE_SEED,
        "dataset_fingerprint": "fp-1",
        "bf16_checkpoint": str((tmp_path / "bf16").resolve()),
    }
    # Exact legacy HEAD format (only model, num_requests, modes): merge must succeed and preserve old mode.
    legacy = {
        "model": "wall-oss-0.5",
        "num_requests": 2,
        "modes": {"legacy_hf8": {"runner": "policy", "vs_bf16": {"mae": 0.05}}},
    }
    merged = eol._merge_out_json_payload(
        legacy, model="wall-oss-0.5", num_requests=2, top_meta=top_meta, mode="mxfp8", mode_data={"runner": "policy"}
    )
    assert set(merged["modes"]) == {"legacy_hf8", "mxfp8"}
    assert merged["modes"]["legacy_hf8"] == legacy["modes"]["legacy_hf8"]
    assert merged["kind"] == "flow" and merged["dataset_fingerprint"] == "fp-1"
    assert merged.get("warnings"), "legacy merge should note missing historical metadata"

    # Merging a second mode into a complete new-format payload succeeds cleanly without warnings.
    clean = {
        "model": "wall-oss-0.5", "num_requests": 2, "modes": {"m1": {}}, **top_meta,
    }
    merged2 = eol._merge_out_json_payload(
        clean, model="wall-oss-0.5", num_requests=2, top_meta=top_meta, mode="m2", mode_data={"runner": "policy"}
    )
    assert set(merged2["modes"]) == {"m1", "m2"}
    assert "warnings" not in merged2

    # Mismatched recorded metadata raises ValueError and leaves on-disk file bytes unchanged through main().
    monkeypatch.setattr(eol, "load_eval_dataset", lambda *a, **k: ([{"r": 0}, {"r": 1}], [{"id": "a"}, {"id": "b"}]))
    monkeypatch.setattr(
        eol,
        "_run_policy_eval",
        lambda m, c, reqs, **k: {
            "actions": [np.zeros((2, 14), dtype=np.float32) for _ in reqs],
            "continuous_actions": None,
            "slow_fallbacks": [],
            "captures_after_warmup": 0,
        },
    )
    for bad_key, bad_val in (
        ("model", "wall-oss-1.0-nano"),
        ("num_requests", 40),
        ("kind", "rtc"),
        ("dataset_fingerprint", "different-fp"),
    ):
        on_disk = tmp_path / f"bad_{bad_key}.json"
        bad_payload = dict(clean)
        bad_payload[bad_key] = bad_val
        on_disk.write_text(json.dumps(bad_payload, indent=2), encoding="utf-8")
        before = on_disk.read_bytes()
        with pytest.raises(ValueError, match="metadata mismatch"):
            eol.main([
                "--model", "wall-oss-0.5", "--bf16-checkpoint", str(tmp_path), "--requests", str(tmp_path),
                "--num-samples", "2", "--mode", "new_mode", "--out-json", str(on_disk),
            ])
        assert on_disk.read_bytes() == before, f"{bad_key} mismatch must not modify existing out_json"
