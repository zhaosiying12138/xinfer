"""Tests for src/bf16/gated_rms_norm.py and xinfer/ops/backends/ascend/gdn_gated_rms_norm.py."""

from __future__ import annotations

import pytest
import torch

from xinfer.ops.backends.ascend.bf16 import cann_gated_delta_net as cgdn
from xinfer.ops.backends.ascend.bf16 import gdn_gated_rms_norm as grn_mod


@pytest.fixture
def npu950():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("no NPU available")
    if "950" not in str(torch.npu.get_device_name(0)):
        pytest.skip("requires Ascend 950")
    return "npu:0"


def _reference_gated_rms(raw, z_gate, norm_weight, tokens, hv, dv, eps):
    from xinfer.ops.reference.norm import gated_rms_norm as ref_fn

    x = raw.reshape(tokens, hv, dv)
    g = z_gate.reshape(tokens, hv, dv)
    out = ref_fn(x, g, norm_weight, eps)
    return out.reshape(1, tokens, hv * dv).to(torch.bfloat16)


@pytest.mark.parametrize("hv,dv", ((16, 128), (32, 128), (8, 64), (16, 96)))
@pytest.mark.parametrize("tokens", (1, 5, 13, 37, 96, 1024, 1500))
def test_gated_rms_norm_shapes_strided_z(npu950, hv, dv, tokens):
    gen = torch.Generator().manual_seed(3000 + hv + tokens)
    ldz = hv * (dv + 2)
    zba = (torch.randn(1, tokens, ldz, generator=gen) * 0.5).bfloat16().to(npu950)
    z_view = zba[..., :hv * dv]
    raw = (torch.randn(tokens, hv, dv, generator=gen) * 0.8).bfloat16().to(npu950)
    wn = (torch.randn(dv, generator=gen) * 0.2).bfloat16().to(npu950)
    eps = 1e-6

    got = grn_mod.gated_rms_norm(raw, z_view, wn, tokens, hv, dv, eps)
    assert got is not None
    assert got.shape == (1, tokens, hv * dv) and got.dtype == torch.bfloat16
    assert got.is_contiguous()
    ref = _reference_gated_rms(raw, z_view[0], wn, tokens, hv, dv, eps)
    torch.testing.assert_close(got, ref, atol=1e-2, rtol=1e-2)

    # Wider padded ldz with extra trailing columns (2-D z_view).
    ldp = hv * dv + 64
    z_wide = (torch.randn(tokens, ldp, generator=gen) * 0.5).bfloat16().to(npu950)
    z_view2 = z_wide[:, :hv * dv]
    got2 = grn_mod.gated_rms_norm(raw, z_view2, wn, tokens, hv, dv, eps)
    assert got2 is not None
    ref2 = _reference_gated_rms(raw, z_view2, wn, tokens, hv, dv, eps)
    torch.testing.assert_close(got2, ref2, atol=1e-2, rtol=1e-2)


def test_gated_rms_norm_non_aligned_ldz(npu950):
    tokens, hv, dv = 53, 8, 64
    gen = torch.Generator().manual_seed(61)
    ldz = hv * dv + 4  # ldz*2 % 32 != 0 -> wrapper realigns via .contiguous()
    z_wide = (torch.randn(tokens, ldz + 32, generator=gen) * 0.5).bfloat16().to(npu950)
    z_view = z_wide[:, 4:4 + hv * dv]
    raw = (torch.randn(tokens, hv, dv, generator=gen) * 0.8).bfloat16().to(npu950)
    wn = (torch.randn(dv, generator=gen) * 0.2).bfloat16().to(npu950)
    got = grn_mod.gated_rms_norm(raw, z_view, wn, tokens, hv, dv, 1e-6)
    assert got is not None
    ref = _reference_gated_rms(raw, z_view, wn, tokens, hv, dv, 1e-6)
    torch.testing.assert_close(got, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("hv,dv", ((16, 128), (8, 64)))
def test_gated_rms_norm_graph_capture(npu950, hv, dv):
    tokens = 37
    gen = torch.Generator().manual_seed(43)
    ldz = hv * (dv + 2)
    zba = (torch.randn(1, tokens, ldz, generator=gen) * 0.5).bfloat16().to(npu950)
    z_view = zba[..., :hv * dv]
    raw = (torch.randn(tokens, hv, dv, generator=gen) * 0.8).bfloat16().to(npu950)
    wn = (torch.randn(dv, generator=gen) * 0.2).bfloat16().to(npu950)
    eps = 1e-6

    s = torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):
        for _ in range(3):
            assert grn_mod.gated_rms_norm(raw, z_view, wn, tokens, hv, dv, eps) is not None
    torch.npu.current_stream().wait_stream(s)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = grn_mod.gated_rms_norm(raw, z_view, wn, tokens, hv, dv, eps)
    assert captured is not None

    graph.replay()
    torch.npu.synchronize()
    eager = grn_mod.gated_rms_norm(raw, z_view, wn, tokens, hv, dv, eps)
    assert torch.equal(captured, eager)

    raw.copy_((torch.randn_like(raw.float()) * 0.7).bfloat16())
    graph.replay()
    torch.npu.synchronize()
    eager2 = grn_mod.gated_rms_norm(raw, z_view, wn, tokens, hv, dv, eps)
    assert torch.equal(captured, eager2)


@pytest.mark.parametrize("tokens,hv", ((37, 32), (13, 16)))
def test_cann_gdn_tail_helper_decoupled_from_tokens_mod8_and_hv(npu950, monkeypatch, tokens, hv):
    dk = dv = 128
    hk = 16
    channels = 2 * hk * dk + hv * dv
    gen = torch.Generator().manual_seed(700 + tokens + hv)
    qkv = (torch.randn(1, tokens, channels, generator=gen) * 0.3).bfloat16().to(npu950)
    zba = (torch.randn(1, tokens, hv * (dv + 2), generator=gen) * 0.4).bfloat16().to(npu950)
    conv_weight = (torch.randn(channels, 4, generator=gen) * 0.2).bfloat16().to(npu950)
    A_log = (torch.randn(hv, generator=gen) * 0.4).bfloat16().to(npu950)
    dt_bias = (torch.randn(hv, generator=gen) * 0.3).bfloat16().to(npu950)
    norm_weight = (torch.randn(dv, generator=gen) * 0.2).bfloat16().to(npu950)
    eps = 1e-6

    calls = []
    real_fn = grn_mod.gated_rms_norm

    def spy(raw_out, z_view, w, t, h_v, d_v, e):
        res = real_fn(raw_out, z_view, w, t, h_v, d_v, e)
        calls.append((t, h_v, res is not None))
        return res

    monkeypatch.setattr(grn_mod, "gated_rms_norm", spy)
    inst = cgdn.CannGatedDeltaNet()
    out = inst(qkv, zba, conv_weight, A_log, dt_bias, norm_weight, hk, hv, dk, dv, eps)
    assert out is not None and torch.isfinite(out.float()).all()
    assert len(calls) >= 1
    assert any(t == tokens and h_v == hv and ok for t, h_v, ok in calls)


def test_gated_rms_norm_cpu_returns_none():
    raw = torch.zeros(8, 16, 128, dtype=torch.bfloat16)
    z = torch.zeros(8, 2048, dtype=torch.bfloat16)
    wn = torch.zeros(128, dtype=torch.bfloat16)
    assert grn_mod.gated_rms_norm(raw, z, wn, 8, 16, 128, 1e-6) is None
    assert grn_mod.gated_rms_norm(torch.zeros(8), z, wn, 8, 16, 128, 1e-6) is None
