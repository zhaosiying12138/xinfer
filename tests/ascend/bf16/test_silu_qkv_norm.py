"""Tests for src/bf16/silu_qkv_norm.py and xinfer/ops/backends/ascend/gdn_silu_qkv_norm.py."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xinfer.ops.backends.ascend.bf16 import cann_gated_delta_net as cgdn
from xinfer.ops.backends.ascend.bf16 import gdn_silu_qkv_norm as sqn_mod


@pytest.fixture
def npu950():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("no NPU available")
    if "950" not in str(torch.npu.get_device_name(0)):
        pytest.skip("requires Ascend 950")
    return "npu:0"


def _reference_qkv(x_t, tokens, hk, hv, dk, dv):
    xt_ref = x_t.clone()
    F.silu(xt_ref, inplace=True)
    rows = xt_ref[0] if xt_ref.dim() == 3 else xt_ref
    rows = rows[:, :2 * hk * dk + hv * dv]
    qk = rows[:, :2 * hk * dk].reshape(tokens, 2 * hk, dk).float()
    rs = torch.rsqrt((qk * qk).sum(dim=-1, keepdim=True) + 1e-6)
    q_ref = (rows[:, :hk * dk].reshape(tokens, hk, dk).float() * rs[:, :hk]).to(torch.bfloat16)
    k_ref = (rows[:, hk * dk:2 * hk * dk].reshape(tokens, hk, dk).float() * rs[:, hk:]).to(torch.bfloat16)
    v_ref = rows[:, 2 * hk * dk:].reshape(tokens, hv, dv)
    return q_ref, k_ref, v_ref


def _assert_qkv(got, x_t, tokens, hk, hv, dk, dv):
    assert got is not None
    q, k, v = got
    assert q.shape == (tokens, hk, dk) and k.shape == (tokens, hk, dk) and v.shape == (tokens, hv, dv)
    assert q.dtype == torch.bfloat16 and k.dtype == torch.bfloat16 and v.dtype == torch.bfloat16
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    q_ref, k_ref, v_ref = _reference_qkv(x_t, tokens, hk, hv, dk, dv)
    for a, b in ((q, q_ref), (k, k_ref)):
        assert ((a.float() - b.float()).norm() / b.float().norm()).item() < 5e-3
    torch.testing.assert_close(v, v_ref)


@pytest.mark.parametrize(
    "hk,hv,dk,dv",
    [
        (16, 16, 128, 128),
        (16, 32, 128, 128),
        (8, 8, 64, 64),
        (16, 16, 64, 128),
        (12, 12, 128, 64),
    ],
)
@pytest.mark.parametrize("tokens", (1, 5, 13, 37, 96, 1024, 1500))
def test_silu_qkv_norm_shapes(npu950, hk, hv, dk, dv, tokens):
    gen = torch.Generator().manual_seed(2000 + hk + hv + tokens)
    width = 2 * hk * dk + hv * dv
    x_t = (torch.randn(1, tokens, width, generator=gen) * 1.5).bfloat16().to(npu950)
    got = sqn_mod.silu_qkv_norm(x_t, tokens, hk, hv, dk, dv)
    _assert_qkv(got, x_t, tokens, hk, hv, dk, dv)
    got2 = sqn_mod.silu_qkv_norm(x_t[0], tokens, hk, hv, dk, dv)
    _assert_qkv(got2, x_t[0], tokens, hk, hv, dk, dv)


@pytest.mark.parametrize("tokens", (37, 1500))
def test_silu_qkv_norm_strided_2d(npu950, tokens):
    hk, hv, dk, dv = 16, 16, 128, 128
    row_need = 2 * hk * dk + hv * dv
    ldx = row_need + 128
    gen = torch.Generator().manual_seed(91)
    x2 = (torch.randn(tokens, ldx, generator=gen) * 1.3).bfloat16().to(npu950)
    got = sqn_mod.silu_qkv_norm(x2, tokens, hk, hv, dk, dv)
    _assert_qkv(got, x2, tokens, hk, hv, dk, dv)


@pytest.mark.parametrize("hk,hv", ((16, 16), (16, 32)))
def test_silu_qkv_norm_graph_capture(npu950, hk, hv):
    tokens, dk, dv = 37, 128, 128
    gen = torch.Generator().manual_seed(23)
    width = 2 * hk * dk + hv * dv
    x_t = (torch.randn(1, tokens, width, generator=gen) * 1.2).bfloat16().to(npu950)

    s = torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):
        for _ in range(3):
            assert sqn_mod.silu_qkv_norm(x_t, tokens, hk, hv, dk, dv) is not None
    torch.npu.current_stream().wait_stream(s)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = sqn_mod.silu_qkv_norm(x_t, tokens, hk, hv, dk, dv)
    assert captured is not None

    graph.replay()
    torch.npu.synchronize()
    eager = sqn_mod.silu_qkv_norm(x_t, tokens, hk, hv, dk, dv)
    for c_t, e_t in zip(captured, eager):
        assert torch.equal(c_t, e_t)

    x_t.copy_((torch.randn_like(x_t.float()) * 1.4).bfloat16())
    graph.replay()
    torch.npu.synchronize()
    eager2 = sqn_mod.silu_qkv_norm(x_t, tokens, hk, hv, dk, dv)
    for c_t, e_t in zip(captured, eager2):
        assert torch.equal(c_t, e_t)


@pytest.mark.parametrize("hk,hv", ((16, 16), (16, 32)))
@pytest.mark.parametrize("tokens", (16, 37, 96, 100, 432))
def test_cann_gdn_integration_matches_legacy(npu950, monkeypatch, hk, hv, tokens):
    dk = dv = 128
    channels = 2 * hk * dk + hv * dv
    gen = torch.Generator().manual_seed(500 + tokens + hv)
    qkv = (torch.randn(1, tokens, channels, generator=gen) * 0.3).bfloat16().to(npu950)
    zba = (torch.randn(1, tokens, hv * (dv + 2), generator=gen) * 0.4).bfloat16().to(npu950)
    conv_weight = (torch.randn(channels, 4, generator=gen) * 0.2).bfloat16().to(npu950)
    A_log = (torch.randn(hv, generator=gen) * 0.4).bfloat16().to(npu950)
    dt_bias = (torch.randn(hv, generator=gen) * 0.3).bfloat16().to(npu950)
    norm_weight = (torch.randn(dv, generator=gen) * 0.2).bfloat16().to(npu950)
    eps = 1e-6

    counts = {"sqn": 0, "bd": 0, "grn": 0}
    sqn_fn = sqn_mod.silu_qkv_norm
    bd_fn = cgdn._beta_mod.beta_decay
    grn_fn = cgdn._grn_mod.gated_rms_norm

    def sqn_spy(*args):
        res = sqn_fn(*args)
        if res is not None:
            counts["sqn"] += 1
        return res

    def bd_spy(*args):
        res = bd_fn(*args)
        if res is not None:
            counts["bd"] += 1
        return res

    def grn_spy(*args):
        res = grn_fn(*args)
        if res is not None:
            counts["grn"] += 1
        return res

    inst_fast = cgdn.CannGatedDeltaNet()
    monkeypatch.setattr(cgdn._sqn_mod, "silu_qkv_norm", sqn_spy)
    monkeypatch.setattr(cgdn._beta_mod, "beta_decay", bd_spy)
    monkeypatch.setattr(cgdn._grn_mod, "gated_rms_norm", grn_spy)
    got = inst_fast(
        qkv.clone(), zba.clone(), conv_weight, A_log, dt_bias, norm_weight, hk, hv, dk, dv, eps
    )

    # Force the legacy pure fallback path (helpers return None) on a fresh instance.
    with monkeypatch.context() as m:
        m.setattr(cgdn, "_sqn_mod", None)
        m.setattr(cgdn, "_beta_mod", None)
        m.setattr(cgdn, "_grn_mod", None)
        inst_ref = cgdn.CannGatedDeltaNet()
        ref = inst_ref(
            qkv.clone(), zba.clone(), conv_weight, A_log, dt_bias, norm_weight, hk, hv, dk, dv, eps
        )

    assert got is not None and ref is not None
    assert got.shape == (1, tokens, hv * dv) and got.dtype == torch.bfloat16
    assert torch.isfinite(got.float()).all()
    assert counts["bd"] >= 1 and counts["grn"] >= 1
    if hk == hv:
        # x_t from fused depthwise conv is available for hk==hv==16, so fused QKV norm must run
        # even when tokens % 8 != 0 (tokens=37, 100).
        assert counts["sqn"] >= 1

    got_f = got.float()
    ref_f = ref.float()
    rel_l2 = ((got_f - ref_f).norm() / ref_f.norm().clamp_min(1e-6)).item()
    assert rel_l2 < 1e-2
    torch.testing.assert_close(got_f, ref_f, atol=2e-2, rtol=2e-2)


def test_silu_qkv_norm_cpu_returns_none():
    x_t = torch.zeros(1, 16, 16 * 128, dtype=torch.bfloat16)
    assert sqn_mod.silu_qkv_norm(x_t, 16, 16, 16, 128, 128) is None
    assert sqn_mod.silu_qkv_norm(torch.zeros(2, 3, dtype=torch.bfloat16), 2, 1, 1, 64, 64) is None
