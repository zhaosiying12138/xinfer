"""NPU integration tests for Nano HiFloat8 stage switches, preset fidelity, and HF8 KV fallback chain."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from xinfer import Policy, ops
from xinfer.frontend.protocol import read_requests
from xinfer.models.interface import StageBatch
from xinfer.models.registry import get_model_class
from xinfer.models.wall_oss_1_0_nano import optimized as nano_opt
from xinfer.ops.backends.ascend import _native
from xinfer.platforms import resolve_platform

_DEV = "npu:0"
_BF16_CKPT = Path(os.environ.get(
    "XINFER_TEST_NANO_BF16_CKPT",
    "/home/michael.zhao/xinfer-pr36-rebase-20261214/assets/wall_oss_1_0_nano/1_76693",
))
_PRE_CKPT = Path(os.environ.get(
    "XINFER_TEST_NANO_HF8_CKPT",
    "/home/michael.zhao/work/hf8_rebased_ckpts/wall_oss_1_0_nano_final",
))
_FLOW_REQ = Path(os.environ.get(
    "XINFER_TEST_NANO_FLOW_REQ",
    "/home/michael.zhao/xinfer-pr36-rebase-20261214/assets/requests/wall_oss/flow.msgpack",
))

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available() and _native.enabled()),
    reason="requires Ascend 950DT NPU with compiled kernel library",
)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a_cpu = a.detach().float().reshape(-1).cpu()
    b_cpu = b.detach().float().reshape(-1).cpu()
    assert a_cpu.shape == b_cpu.shape
    return float((a_cpu - b_cpu).norm().item() / max(float(b_cpu.norm().item()), 1e-12))


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    a_cpu = a.detach().float().reshape(-1).cpu()
    b_cpu = b.detach().float().reshape(-1).cpu()
    return float(torch.nn.functional.cosine_similarity(a_cpu, b_cpu, dim=0))


def _need_assets(*paths: Path) -> bool:
    return all(p.exists() for p in paths)


_SKIP_NO_BF16 = pytest.mark.skipif(
    not _need_assets(_BF16_CKPT, _FLOW_REQ), reason="real nano BF16 checkpoint/request assets not present"
)


def _run_three_stages(model, dev_in: dict, tbl):
    d = {k: (v.to(_DEV) if torch.is_tensor(v) else v) for k, v in dev_in.items()}
    with ops.use_ops(tbl), torch.no_grad():
        vo = {
            k: torch.empty(s.shape, dtype=s.dtype, device=_DEV)
            for k, s in model.stage_outputs("vision", StageBatch("vision", 1, d, {})).items()
        }
        model.encode_images(StageBatch("vision", 1, d, vo))
        pin = {**d, **vo}
        po = {
            k: torch.empty(s.shape, dtype=s.dtype, device=_DEV)
            for k, s in model.stage_outputs("prefill", StageBatch("prefill", 1, pin, {})).items()
        }
        model.prefill(StageBatch("prefill", 1, pin, po))
        ain = {**d, **po}
        ao = {
            k: torch.empty(s.shape, dtype=s.dtype, device=_DEV)
            for k, s in model.stage_outputs("action", StageBatch("action", 1, ain, {})).items()
        }
        model.denoise(StageBatch("action", 1, ain, ao))
    return vo["image_embeds"].clone(), po["prompt_kv"].clone(), ao["predict_action_norm"].clone()


def _isolated_kv_and_action(model, din: dict, img_ref: torch.Tensor, kv_ref: torch.Tensor, tbl):
    d = {k: (v.to(_DEV) if torch.is_tensor(v) else v) for k, v in din.items()}
    with ops.use_ops(tbl), torch.no_grad():
        pin = {**d, "image_embeds": img_ref.to(_DEV)}
        po = {
            k: torch.empty(s.shape, dtype=s.dtype, device=_DEV)
            for k, s in model.stage_outputs("prefill", StageBatch("prefill", 1, pin, {})).items()
        }
        model.prefill(StageBatch("prefill", 1, pin, po))
        ain = {**d, "image_embeds": img_ref.to(_DEV), "prompt_kv": kv_ref.to(_DEV)}
        ao = {
            k: torch.empty(s.shape, dtype=s.dtype, device=_DEV)
            for k, s in model.stage_outputs("action", StageBatch("action", 1, ain, {})).items()
        }
        model.denoise(StageBatch("action", 1, ain, ao))
    return po["prompt_kv"].clone(), ao["predict_action_norm"].clone()


def _run_action_pipeline(model, din: dict, tbl) -> torch.Tensor:
    """Run vision, prefill, and action with shared prepared inputs and return CPU predict_action_norm."""
    img_h, kv_h, act_h = _run_three_stages(model, din, tbl)
    assert img_h is not None and kv_h is not None
    return act_h


def _env_model_options() -> dict:
    env_file = Path(__file__).resolve().parents[2] / "examples" / "ascend" / "wall_oss_1_0_nano_hifloat8.env"
    for line in env_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("ASCEND_MODEL_OPTIONS="):
            return json.loads(line.split("=", 1)[1].strip().strip("'\""))
    raise AssertionError("ASCEND_MODEL_OPTIONS line missing from nano HF8 env file")


@_SKIP_NO_BF16
def test_nano_default_hifloat8_preset_accuracy_with_fixed_noise():
    """Default quantization='hifloat8' (quantize_attention=False) meets calibrated kv/action bounds."""
    torch.npu.set_device(0)
    cls = get_model_class("wall-oss-1.0-nano")
    tbl = ops.registry.build_table(resolve_platform(_DEV))
    req = dict(next(iter(read_requests(_FLOW_REQ))))
    proc = {"noise_seed": 20261116}

    with ops.use_ops(tbl):
        bf = cls.from_checkpoint(_BF16_CKPT, device=_DEV, ops=tbl, numerics="optimized",
                                 quantization="bf16", processing=proc)
    din = dict(bf.input_processor()(req).tensors)
    img_b, kv_b, act_b = _run_three_stages(bf, din, tbl)
    del bf
    torch.npu.empty_cache()

    with ops.use_ops(tbl):
        hf = cls.from_checkpoint(_BF16_CKPT, device=_DEV, ops=tbl, numerics="optimized",
                                 quantization="hifloat8", processing=proc)
    assert hf.prefill_stack.quantize_attention is True  # QUANT_PRESETS['hifloat8'] prefill/action HF8 default
    assert hf.vision.quantize_vision_attention is False  # Vision stays on BF16 FIA
    img_h, kv_h, act_h = _run_three_stages(hf, din, tbl)
    kv_iso, act_iso = _isolated_kv_and_action(hf, din, img_b, kv_b, tbl)
    del hf
    torch.npu.empty_cache()

    assert _rel(img_h, img_b) < 0.15
    assert _rel(kv_h, kv_b) < 0.2 and _rel(kv_iso, kv_b) < 0.2
    assert _rel(act_h, act_b) < 0.2 and _cos(act_h, act_b) > 0.98
    assert _rel(act_iso, act_b) < 0.08


@_SKIP_NO_BF16
def test_nano_env_hifloat8_preset_policy_deterministic_and_fidelity():
    """Bundled .env ASCEND_MODEL_OPTIONS recipe via Policy is deterministic with init_noise and close to BF16."""
    torch.npu.set_device(0)
    env_opts = _env_model_options()
    assert env_opts.get("quantization") == "hifloat8"
    req = dict(next(iter(read_requests(_FLOW_REQ))))

    pol_bf = Policy("wall-oss-1.0-nano", str(_BF16_CKPT), device=_DEV,
                    **{**env_opts, "quantization": "bf16"})
    try:
        pol_hf = Policy("wall-oss-1.0-nano", str(_BF16_CKPT), device=_DEV, **env_opts)
    except Exception:
        pol_bf.close()
        raise
    try:
        prep = pol_bf.prepare(req)
        _, h_dim, d_dim = prep.tensors["noise"].shape
        rels, coss = [], []
        for seed in (101, 202):
            req_n = dict(req)
            req_n["init_noise"] = np.random.default_rng(seed).standard_normal((h_dim, d_dim)).astype(np.float32)
            ab = torch.as_tensor(pol_bf.infer(req_n)["predict_action_norm"])
            ah = torch.as_tensor(pol_hf.infer(req_n)["predict_action_norm"])
            ah_again = torch.as_tensor(pol_hf.infer(req_n)["predict_action_norm"])
            assert torch.isfinite(ab).all() and torch.isfinite(ah).all()
            assert torch.equal(ah, ah_again), "explicit init_noise must give deterministic Policy output"
            rels.append(_rel(ah, ab))
            coss.append(_cos(ah, ab))
        # Measured mean over seeds ~0.15-0.18 (min cos ~0.965); thresholds leave generous margin.
        assert float(np.mean(rels)) < 0.35, f".env mean action rel too high: {rels}"
        assert min(coss) > 0.9, f".env action cosine too low: {coss}"
    finally:
        pol_hf.close()
        pol_bf.close()


@pytest.mark.skipif(
    not _need_assets(_BF16_CKPT, _PRE_CKPT, _FLOW_REQ),
    reason="real nano BF16 and prequantized HF8 checkpoint assets not present",
)
def test_nano_prequantized_ckpt_optimized_matches_bf16_and_vision_decoupled():
    """Prequantized static HF8 ckpt in optimized numerics meets calibrated bounds; Vision FIA default active."""
    torch.npu.set_device(0)
    cls = get_model_class("wall-oss-1.0-nano")
    tbl = ops.registry.build_table(resolve_platform(_DEV))
    req = dict(next(iter(read_requests(_FLOW_REQ))))
    proc = {"noise_seed": 20261116}

    with ops.use_ops(tbl):
        bf = cls.from_checkpoint(_BF16_CKPT, device=_DEV, ops=tbl, numerics="optimized",
                                 quantization="bf16", processing=proc)
    din = dict(bf.input_processor()(req).tensors)
    img_b, kv_b, act_b = _run_three_stages(bf, din, tbl)
    del bf
    torch.npu.empty_cache()

    for qarg in ("hifloat8", None):
        with ops.use_ops(tbl):
            m = cls.from_checkpoint(_PRE_CKPT, device=_DEV, ops=tbl, numerics="optimized",
                                    quantization=qarg, processing=proc)
        assert m.vision.quantize_attention is True
        assert m.vision.quantize_vision_attention is False
        assert "segment_attention" in m.vision.stage_ops
        assert m.prefill_stack.quantize_attention is True and m.action.quantize_attention is True

        img_h, kv_h, act_h = _run_three_stages(m, din, tbl)
        kv_iso, act_iso = _isolated_kv_and_action(m, din, img_b, kv_b, tbl)
        assert _rel(img_h, img_b) < 0.15
        assert _rel(kv_h, kv_b) < 0.2 and _rel(kv_iso, kv_b) < 0.2
        assert _rel(act_h, act_b) < 0.15 and _rel(act_iso, act_b) < 0.08
        assert _cos(act_h, act_b) > 0.99
        del m
        torch.npu.empty_cache()


@_SKIP_NO_BF16
@pytest.mark.parametrize("failure_mode", ["qp_none", "knr_none_mid", "knr_runtime_mid", "native_disabled"])
def test_nano_hf8_kv_chain_falls_back_wholistically_on_npu(monkeypatch, failure_mode):
    """pybe-f14: quant_prompt_kv None / mid-chain None or launch RuntimeError / native disabled all switch wholesale."""
    torch.npu.set_device(0)
    cls = get_model_class("wall-oss-1.0-nano")
    tbl = ops.registry.build_table(resolve_platform(_DEV))
    req = dict(next(iter(read_requests(_FLOW_REQ))))
    quant = {
        "groups": {"vision": "hifloat8", "prefill": "hifloat8", "action": "hifloat8"},
        "options": {"hifloat8": {"quantize_attention": True, "act_quant": "dynamic_per_token"}},
    }
    with ops.use_ops(tbl):
        m = cls.from_checkpoint(_BF16_CKPT, device=_DEV, ops=tbl, numerics="optimized", quantization=quant)
    mcfg = m.config.model
    assert (mcfg.num_attention_heads, mcfg.num_key_value_heads, mcfg.head_dim, mcfg.rotary_dim) == (8, 2, 256, 64)
    assert m.action.quant == "hifloat8" and m.action.quantize_attention is True

    ep = m.action.ops.hifloat8_qkv_rope_epilogue
    assert hasattr(ep, "kvcache_norm_rope_hf8") and hasattr(ep, "quant_prompt_kv")
    assert hasattr(ep, "cube_action_splitkv") and hasattr(ep, "kvcache_norm_rope")

    din = dict(m.input_processor()(req).tensors)
    orig_qp = ep.quant_prompt_kv
    orig_knr_hf8 = ep.kvcache_norm_rope_hf8
    orig_cube = ep.cube_action_splitkv
    orig_knr_bf16 = ep.kvcache_norm_rope
    orig_native_enabled = _native.enabled

    # Pure fallback reference: force quant_prompt_kv to None.
    monkeypatch.setattr(ep, "quant_prompt_kv", lambda *a, **k: None)
    out_pure_fallback = _run_action_pipeline(m, din, tbl)
    monkeypatch.setattr(ep, "quant_prompt_kv", orig_qp)

    counts = {"qp": 0, "knr_hf8": 0, "cube_direct": 0, "knr_bf16": 0}

    def spy_qp(*a, **k):
        counts["qp"] += 1
        if failure_mode == "qp_none":
            return None
        return orig_qp(*a, **k)

    def spy_knr_hf8(*a, **k):
        idx = counts["knr_hf8"]
        counts["knr_hf8"] += 1
        if failure_mode == "knr_none_mid" and idx >= 3:
            return None
        if failure_mode == "knr_runtime_mid" and idx >= 3:
            raise RuntimeError("hf8_qkv_norm_rope_kvcache_hf8 launch failed (injected)")
        return orig_knr_hf8(*a, **k)

    def spy_cube(*a, **k):
        counts["cube_direct"] += 1
        return orig_cube(*a, **k)

    def spy_knr_bf16(*a, **k):
        counts["knr_bf16"] += 1
        return orig_knr_bf16(*a, **k)

    monkeypatch.setattr(ep, "quant_prompt_kv", spy_qp)
    monkeypatch.setattr(ep, "kvcache_norm_rope_hf8", spy_knr_hf8)
    monkeypatch.setattr(ep, "cube_action_splitkv", spy_cube)
    monkeypatch.setattr(ep, "kvcache_norm_rope", spy_knr_bf16)

    if failure_mode == "native_disabled":
        monkeypatch.setattr(_native, "enabled", lambda: False)
        assert not nano_opt._hf8_action_kv_native_ready(ep)

    out = _run_action_pipeline(m, din, tbl)
    assert torch.isfinite(out).all()

    if failure_mode == "qp_none":
        assert counts["qp"] == 1 and counts["knr_hf8"] == 0 and counts["cube_direct"] == 0
        assert counts["knr_bf16"] > 0
        assert _rel(out, out_pure_fallback) < 0.03
    elif failure_mode in ("knr_none_mid", "knr_runtime_mid"):
        # Spy counter includes the 4th (failing/None-returning) attempt at idx==3; no later HF8 wrapper call occurs.
        assert counts["knr_hf8"] == 4, f"HF8 wrapper should not be called after fallback, got {counts}"
        assert counts["cube_direct"] == 3, f"direct cube splitkv must not run after fallback, got {counts}"
        n_full = len(mcfg.full_attention_layers)
        expected_bf16 = n_full * int(m.config.num_steps) - 3
        assert counts["knr_bf16"] == expected_bf16, f"expected {expected_bf16} BF16 layer-steps, got {counts}"
        # First 3 layer-steps already ran on HF8 path before switching; Euler flow amplifies tiny h differences,
        # so compare with generous trajectory bounds (corrupt cache would give rel ~ 1+ / cos << 0.9).
        assert _rel(out, out_pure_fallback) < 0.3 and _cos(out, out_pure_fallback) > 0.9
    else:  # native_disabled
        assert counts["qp"] == 0 and counts["cube_direct"] == 0
        assert counts["knr_bf16"] > 0

    # Sanity: unrelated RuntimeErrors from the HF8 wrapper are NOT silently swallowed (HF8 chain active).
    if failure_mode != "native_disabled":
        monkeypatch.setattr(ep, "quant_prompt_kv", orig_qp)
        monkeypatch.setattr(_native, "enabled", orig_native_enabled)

        def unrelated_err(*a, **k):
            raise RuntimeError("unrelated boom")

        monkeypatch.setattr(ep, "kvcache_norm_rope_hf8", unrelated_err)
        with pytest.raises(RuntimeError, match="unrelated boom"):
            _run_action_pipeline(m, din, tbl)


@_SKIP_NO_BF16
def test_nano_hf8_kv_chain_normal_path_uses_cube_when_healthy(monkeypatch):
    """Healthy native environment with quantize_attention=True runs the HF8 KV chain on Cube action attention."""
    torch.npu.set_device(0)
    cls = get_model_class("wall-oss-1.0-nano")
    tbl = ops.registry.build_table(resolve_platform(_DEV))
    req = dict(next(iter(read_requests(_FLOW_REQ))))
    quant = {
        "groups": {"vision": "hifloat8", "prefill": "hifloat8", "action": "hifloat8"},
        "options": {"hifloat8": {"quantize_attention": True, "act_quant": "dynamic_per_token"}},
    }
    with ops.use_ops(tbl):
        m = cls.from_checkpoint(_BF16_CKPT, device=_DEV, ops=tbl, numerics="optimized", quantization=quant)
    ep = m.action.ops.hifloat8_qkv_rope_epilogue
    counts = {"cube_direct": 0, "knr_hf8": 0}
    orig_cube = ep.cube_action_splitkv
    orig_knr = ep.kvcache_norm_rope_hf8

    def spy_cube(*a, **k):
        counts["cube_direct"] += 1
        return orig_cube(*a, **k)

    def spy_knr(*a, **k):
        counts["knr_hf8"] += 1
        return orig_knr(*a, **k)

    monkeypatch.setattr(ep, "cube_action_splitkv", spy_cube)
    monkeypatch.setattr(ep, "kvcache_norm_rope_hf8", spy_knr)
    din = dict(m.input_processor()(req).tensors)
    out = _run_action_pipeline(m, din, tbl)
    assert torch.isfinite(out).all()
    assert counts["cube_direct"] > 0 and counts["knr_hf8"] > 0, f"healthy chain must use HF8 KV path, got {counts}"


@pytest.mark.skipif(
    not _need_assets(_BF16_CKPT, _PRE_CKPT, _FLOW_REQ),
    reason="real nano BF16 and prequantized HF8 checkpoint assets not present",
)
def test_nano_static_ckpt_action_attention_off_uses_bf16_attn_on_npu(monkeypatch):
    """perf-f6: on static prequant ckpt, quantize_action_attention=False uses BF16 cache attention with o_t scale."""
    torch.npu.set_device(0)
    cls = get_model_class("wall-oss-1.0-nano")
    tbl = ops.registry.build_table(resolve_platform(_DEV))
    req = dict(next(iter(read_requests(_FLOW_REQ))))
    proc = {"noise_seed": 20261116}

    with ops.use_ops(tbl):
        m_def = cls.from_checkpoint(_PRE_CKPT, device=_DEV, ops=tbl, numerics="optimized",
                                    quantization="hifloat8", processing=proc)
    din = dict(m_def.input_processor()(req).tensors)
    out_def = _run_action_pipeline(m_def, din, tbl)
    del m_def
    torch.npu.empty_cache()

    with ops.use_ops(tbl):
        m_off = cls.from_checkpoint(
            _PRE_CKPT, device=_DEV, ops=tbl, numerics="optimized",
            quantization={
                "groups": {"vision": "hifloat8", "prefill": "hifloat8", "action": "hifloat8"},
                "options": {"hifloat8": {"quantize_action_attention": False}},
            },
            processing=proc,
        )
    assert m_off.action.quantize_action_attention is False and m_off.action.quantize_attention is False
    assert m_off.prefill_stack.quantize_attention is True
    assert "gated_kvcache_attention" in m_off.action.stage_ops
    assert "hifloat8_gated_kvcache_attention" not in m_off.action.stage_ops

    m_ops = m_off.action.ops
    assert hasattr(m_ops, "gated_kvcache_attention") and hasattr(m_ops, "hifloat8_gated_kvcache_attention")
    orig_bf16_attn = m_ops.gated_kvcache_attention
    orig_hf8_attn = m_ops.hifloat8_gated_kvcache_attention
    counts = {"bf16": 0, "hf8": 0, "cube_direct": 0}

    def track_bf16(*a, **k):
        counts["bf16"] += 1
        return orig_bf16_attn(*a, **k)

    def track_hf8(*a, **k):
        counts["hf8"] += 1
        return orig_hf8_attn(*a, **k)

    ep = m_off.action.ops.hifloat8_qkv_rope_epilogue
    orig_cube = ep.cube_action_splitkv

    def track_cube(*a, **k):
        counts["cube_direct"] += 1
        return orig_cube(*a, **k)

    monkeypatch.setattr(m_ops, "gated_kvcache_attention", track_bf16)
    monkeypatch.setattr(m_ops, "hifloat8_gated_kvcache_attention", track_hf8)
    monkeypatch.setattr(ep, "cube_action_splitkv", track_cube)
    out_off = _run_action_pipeline(m_off, din, tbl)
    del m_off
    torch.npu.empty_cache()

    assert torch.isfinite(out_off).all()
    assert counts["bf16"] > 0, f"expected BF16 gated_kvcache_attention calls, got {counts}"
    assert counts["hf8"] == 0, f"must not run HF8 KV-requantizing attention when action attn off, got {counts}"
    assert counts["cube_direct"] == 0, f"must not run HF8-KV cube chain when action attn off, got {counts}"
    assert _rel(out_off, out_def) < 0.08
