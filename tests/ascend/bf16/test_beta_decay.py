"""Tests for src/bf16/beta_decay.py and xinfer/ops/backends/ascend/gdn_beta_decay.py."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xinfer.ops.backends.ascend.bf16 import gdn_beta_decay as bd_mod


@pytest.fixture
def npu950():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("no NPU available")
    if "950" not in str(torch.npu.get_device_name(0)):
        pytest.skip("requires Ascend 950")
    return "npu:0"


def _reference(zba, A_log, dt_bias, hv, dv):
    z2 = zba[0] if zba.dim() == 3 else zba
    _, b_logit, d_logit = z2.split((hv * dv, hv, hv), dim=-1)
    beta_ref = torch.sigmoid(b_logit.float()).to(torch.bfloat16)
    g_ref = -A_log.float().exp() * F.softplus(d_logit.float() + dt_bias.float())
    return beta_ref, g_ref


def _assert_beta_g(got, zba, A_log, dt_bias, tokens, hv, dv):
    assert got is not None
    beta, g = got
    assert beta.dtype == torch.bfloat16 and g.dtype == torch.float32
    assert beta.shape == (tokens, hv) and g.shape == (tokens, hv)
    assert beta.is_contiguous() and g.is_contiguous()
    beta_ref, g_ref = _reference(zba, A_log, dt_bias, hv, dv)
    torch.testing.assert_close(beta, beta_ref, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(g, g_ref, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("hv", (8, 16, 20, 32))
@pytest.mark.parametrize("dv", (64, 128))
@pytest.mark.parametrize("tokens", (1, 5, 13, 64, 300, 1500, 2500))
def test_beta_decay_shapes_and_dtypes(npu950, hv, dv, tokens):
    gen = torch.Generator().manual_seed(1000 + hv * 7 + tokens)
    width = hv * (dv + 2)
    zba3 = (torch.randn(1, tokens, width, generator=gen) * 0.8).to(torch.bfloat16).to(npu950)
    for p_dtype in (torch.bfloat16, torch.float32):
        A_log = (torch.randn(hv, generator=gen) * 0.4).to(p_dtype).to(npu950)
        dt_bias = (torch.randn(hv, generator=gen) * 0.3).to(p_dtype).to(npu950)
        got3 = bd_mod.beta_decay(zba3, A_log, dt_bias, tokens, hv, dv)
        _assert_beta_g(got3, zba3, A_log, dt_bias, tokens, hv, dv)
        got2 = bd_mod.beta_decay(zba3[0], A_log, dt_bias, tokens, hv, dv)
        _assert_beta_g(got2, zba3[0], A_log, dt_bias, tokens, hv, dv)


def test_beta_decay_strided_and_nonmultiple_ldz(npu950):
    tokens, hv, dv = 137, 16, 128
    gen = torch.Generator().manual_seed(77)
    wide = (torch.randn(tokens, 8224, generator=gen) * 0.5).bfloat16().to(npu950)
    zba_strided = wide[:, 6144:6144 + hv * (dv + 2)].view(1, tokens, -1)
    A_log = (torch.randn(hv, generator=gen) * 0.4).bfloat16().to(npu950)
    dt_bias = (torch.randn(hv, generator=gen) * 0.3).bfloat16().to(npu950)
    _assert_beta_g(
        bd_mod.beta_decay(zba_strided, A_log, dt_bias, tokens, hv, dv),
        zba_strided, A_log, dt_bias, tokens, hv, dv,
    )

    # Explicit ldz=2100 (2100 % 16 != 0) and unaligned column offset slices.
    raw_ldz = (torch.randn(tokens, 2100, generator=gen) * 0.5).bfloat16().to(npu950)
    zba_2100 = raw_ldz[:, :hv * (dv + 2)]
    got_ldz = bd_mod.beta_decay(zba_2100, A_log, dt_bias, tokens, hv, dv)
    assert got_ldz is not None
    _, bl, dl = raw_ldz[:, :hv * (dv + 2)].split((hv * dv, hv, hv), dim=-1)
    # b_off = hv*dv: recompute reference from exact b/a slices of the 2100-wide row.
    b_sl = zba_2100[:, hv * dv:hv * dv + hv]
    a_sl = zba_2100[:, hv * dv + hv:hv * dv + 2 * hv]
    assert bl.shape == b_sl.shape and dl.shape == a_sl.shape
    beta_ref = torch.sigmoid(b_sl.float()).to(torch.bfloat16)
    g_ref = -A_log.float().exp() * F.softplus(a_sl.float() + dt_bias.float())
    torch.testing.assert_close(got_ldz[0], beta_ref, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(got_ldz[1], g_ref, atol=1e-5, rtol=1e-4)

    # Slice at element offset 4 (byte offset 8) inside a wider row with non-32B row stride.
    wide_odd = (torch.randn(tokens, 2116, generator=gen) * 0.5).bfloat16().to(npu950)
    z_off = wide_odd[:, 4:4 + hv * (dv + 2)]
    assert (z_off.stride(-2) * z_off.element_size()) % 32 != 0 or z_off.data_ptr() % 32 != 0
    _assert_beta_g(
        bd_mod.beta_decay(z_off, A_log, dt_bias, tokens, hv, dv),
        z_off, A_log, dt_bias, tokens, hv, dv,
    )


def test_beta_decay_baseline_shape_byte_parity(npu950):
    tokens, hv, dv = 64, 16, 128
    gen = torch.Generator().manual_seed(3)
    qkv_zba = (torch.randn(tokens, 8224, generator=gen) * 0.5).bfloat16().to(npu950)
    zba = qkv_zba[:, 6144:].view(1, tokens, -1)
    A_log = (torch.randn(hv, generator=gen) * 0.4).bfloat16().to(npu950)
    dt_bias = (torch.randn(hv, generator=gen) * 0.3).bfloat16().to(npu950)
    got = bd_mod.beta_decay(zba, A_log, dt_bias, tokens, hv, dv)
    _assert_beta_g(got, zba, A_log, dt_bias, tokens, hv, dv)
    beta_ref, _ = _reference(zba, A_log, dt_bias, hv, dv)
    byte_match = (got[0].view(torch.uint8) == beta_ref.view(torch.uint8)).float().mean().item()
    assert byte_match >= 0.99


@pytest.mark.parametrize("hv,tokens", ((16, 16), (20, 37)))
def test_beta_decay_graph_capture(npu950, hv, tokens):
    dv = 128
    gen = torch.Generator().manual_seed(19)
    width = hv * (dv + 2)
    zba = (torch.randn(1, tokens, width, generator=gen) * 0.7).bfloat16().to(npu950)
    A_log = (torch.randn(hv, generator=gen) * 0.4).bfloat16().to(npu950)
    dt_bias = (torch.randn(hv, generator=gen) * 0.3).bfloat16().to(npu950)

    s = torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):
        for _ in range(3):
            warm = bd_mod.beta_decay(zba, A_log, dt_bias, tokens, hv, dv)
            assert warm is not None
    torch.npu.current_stream().wait_stream(s)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = bd_mod.beta_decay(zba, A_log, dt_bias, tokens, hv, dv)
    assert captured is not None

    graph.replay()
    torch.npu.synchronize()
    eager_beta, eager_g = bd_mod.beta_decay(zba, A_log, dt_bias, tokens, hv, dv)
    assert torch.equal(captured[0], eager_beta)
    assert torch.equal(captured[1], eager_g)

    zba.copy_((torch.randn_like(zba.float()) * 0.9).bfloat16())
    graph.replay()
    torch.npu.synchronize()
    eager_beta2, eager_g2 = bd_mod.beta_decay(zba, A_log, dt_bias, tokens, hv, dv)
    assert torch.equal(captured[0], eager_beta2)
    assert torch.equal(captured[1], eager_g2)


def test_beta_decay_cpu_tensors_return_none():
    zba = torch.zeros(1, 64, 16 * 130, dtype=torch.bfloat16)
    A_log = torch.zeros(16, dtype=torch.float32)
    dt_bias = torch.zeros(16, dtype=torch.float32)
    assert bd_mod.beta_decay(zba, A_log, dt_bias, 64, 16, 128) is None


def test_beta_decay_invalid_rank_returns_none():
    bad = torch.zeros(64, 16, 16, dtype=torch.bfloat16)
    A_log = torch.zeros(16, dtype=torch.float32)
    dt_bias = torch.zeros(16, dtype=torch.float32)
    assert bd_mod.beta_decay(bad, A_log, dt_bias, 64, 16, 128) is None
