"""Ascend HiFloat8 backend contract tests (CPU predicates, fallback, and guarded live NPU parity)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from xinfer import ops
from xinfer.ops.backends.ascend.hifp8 import attn as ascend_attn, ops as ascend_hf8
from xinfer.ops.reference import hifloat8 as ref_hf8
from xinfer.platforms.interface import Platform, PlatformCapabilities


def _has_live_npu_hf8() -> bool:
    if not ascend_hf8._HAS_HF8:
        return False
    npu_mod = getattr(torch, "npu", None)
    return bool(npu_mod is not None and callable(getattr(npu_mod, "is_available", None)) and npu_mod.is_available())


def _rel_err(got, want) -> float:
    got_f = ref_hf8.dequantize(*got) if isinstance(got, tuple) else got.float()
    want_f = ref_hf8.dequantize(*want) if isinstance(want, tuple) else want.float()
    return float((got_f - want_f).norm() / want_f.norm().clamp_min(1e-12))


def test_ascend_hifloat8_support_predicates_and_exports(monkeypatch):
    """CPU tensors and mismatched layouts are rejected cleanly; split/kvcache_prefill helpers are exposed."""
    x_cpu = torch.randn(8, 128, dtype=torch.bfloat16)
    w_cpu = torch.randn(128, dtype=torch.bfloat16)
    q_cpu, s_cpu = ref_hf8.quantize(x_cpu, per_tensor=True)
    wq_cpu, ws_cpu = ref_hf8.quantize_weight(torch.randn(64, 128, dtype=torch.bfloat16), granularity="per_tensor")

    assert not ascend_hf8._quantize_ok(x_cpu)
    assert not ascend_hf8._pair_ok(q_cpu, s_cpu, wq_cpu, ws_cpu)
    assert not ascend_hf8._norm_ok(x_cpu, w_cpu, 1e-6)
    assert not ascend_hf8._gemm_epilogue_ok((q_cpu, s_cpu), (wq_cpu, ws_cpu))
    assert not ascend_attn._attn_ok(
        torch.randn(1, 2, 4, 8, dtype=torch.bfloat16),
        torch.randn(1, 2, 4, 8, dtype=torch.bfloat16),
        torch.randn(1, 2, 4, 8, dtype=torch.bfloat16),
        ndim=4, head_dim_idx=1,
    )
    assert callable(getattr(ascend_hf8.hifloat8_qkv_rope_epilogue, "split", None))
    assert callable(getattr(ascend_hf8.hifloat8_qkv_rope_epilogue, "kvcache_bias_rope", None))
    assert callable(getattr(ascend_hf8.hifloat8_qkv_rope_epilogue, "kvcache_norm_rope", None))

    fake_npu = SimpleNamespace(type="npu", index=0)

    class _FakeTensor:
        def __init__(self, shape, dtype, device=fake_npu):
            self.shape = shape
            self.dtype = dtype
            self.device = device
            self.ndim = len(shape)

        def numel(self):
            n = 1
            for dim in self.shape:
                n *= dim
            return n

        def reshape(self, *dims):
            if dims[0] == -1:
                rest = 1
                for dim in dims[1:]:
                    rest *= dim
                return _FakeTensor((self.numel() // rest, *dims[1:]), self.dtype, self.device)
            return _FakeTensor(dims, self.dtype, self.device)

    monkeypatch.setattr(ascend_hf8.torch, "is_tensor", lambda obj: isinstance(obj, _FakeTensor) or torch.is_tensor(obj))
    aq = _FakeTensor((8, 128), torch.uint8)
    a_s1 = _FakeTensor((1,), torch.float32)
    a_sm = _FakeTensor((8,), torch.float32)
    wq = _FakeTensor((64, 128), torch.uint8)
    w_s1 = _FakeTensor((1,), torch.float32)
    w_sn = _FakeTensor((64,), torch.float32)
    # Per-tensor and per-channel combinations are both accepted.
    assert ascend_hf8._pair_ok(aq, a_s1, wq, w_s1)
    assert ascend_hf8._pair_ok(aq, a_sm, wq, w_sn)
    assert ascend_hf8._pair_ok(aq, a_s1, wq, w_sn)
    assert not ascend_hf8._pair_ok(aq, _FakeTensor((7,), torch.float32), wq, w_sn)
    assert not ascend_hf8._pair_ok(aq, a_sm, wq, _FakeTensor((63,), torch.float32))
    assert not ascend_hf8._pair_ok(aq, a_sm, wq, w_sn, _FakeTensor((63,), torch.bfloat16))
    assert ascend_hf8._gemm_epilogue_ok((aq, a_s1), (wq, w_s1), residual=_FakeTensor((8, 64), torch.bfloat16))
    assert not ascend_hf8._gemm_epilogue_ok((aq, a_s1), (wq, w_s1), residual=_FakeTensor((8, 64), torch.float32))
    assert not ascend_hf8._gemm_epilogue_ok(
        (aq, a_s1), (wq, w_s1), residual=_FakeTensor((8, 64), torch.bfloat16), out_quant=True
    )


def test_ascend_hifloat8_reference_only_and_kernel_disable_fallback(monkeypatch):
    """reference_only selects reference ops (CPU assertions; live NPU disable check is separate)."""
    plat = Platform(
        "ascend-ascend950dt9582", "cpu",
        PlatformCapabilities("ascend", "ascend950dt9582", False, False, False, None, None, None),
    )
    table = ops.registry.build_table(plat, reference_only=True)
    assert table.selection("hifloat8_quantize").backend == "reference"
    assert table.selection("hifloat8_gemm_epilogue").backend == "reference"
    assert table.selection("hifloat8_varlen_attention").backend == "reference"
    assert table.selection("hifloat8_gated_delta_net").backend == "reference"
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    q, s = table.hifloat8_quantize(x, per_tensor=True)
    assert q.dtype == torch.uint8 and s.shape == (1,)


@pytest.mark.skipif(not _has_live_npu_hf8(), reason="requires Ascend NPU with HiFloat8 support")
def test_live_npu_hifloat8_kernel_disable_fallback_spy(monkeypatch):
    """On real NPU inputs, disabling _native bypasses xinfer AOT launches and uses reference fallback."""
    from xinfer.ops.backends.ascend import _aot, _native
    from xinfer.platforms import resolve_platform

    plat = resolve_platform("npu:0")
    table = ops.registry.build_table(plat)
    assert table.selection("hifloat8_quantize").backend == "ascend"
    x = torch.randn(4, 64, dtype=torch.bfloat16, device="npu:0")

    aot_calls = []
    ref_calls = []
    real_launch = _aot.launch
    real_ref_quantize = ref_hf8.quantize

    def spy_launch(name, tensors, scalars):
        ok = real_launch(name, tensors, scalars)
        aot_calls.append(name)
        return ok

    def spy_ref(*args, **kwargs):
        ref_calls.append(1)
        return real_ref_quantize(*args, **kwargs)

    monkeypatch.setattr(_aot, "launch", spy_launch)
    monkeypatch.setattr(ref_hf8, "quantize", spy_ref)

    q1, s1 = table.hifloat8_quantize(x, per_tensor=False)
    assert aot_calls, "expected native AOT launch before disabling _native"

    aot_calls.clear()
    monkeypatch.setattr(_native, "lib", None)
    assert not _native.enabled()
    q2, s2 = table.hifloat8_quantize(x, per_tensor=False)
    assert not aot_calls and ref_calls, "expected zero xinfer AOT launches and reference fallback"
    qr, sr = real_ref_quantize(x, per_tensor=False)
    torch.testing.assert_close(q2.cpu(), qr.cpu())
    torch.testing.assert_close(s2.cpu(), sr.cpu())

    ref_calls.clear()
    q3, s3 = table.hifloat8_quantize(x, per_tensor=True)
    assert not aot_calls
    assert _rel_err((q3.cpu(), s3.cpu()), ref_hf8.quantize(x.cpu(), per_tensor=True)) < 1e-2


@pytest.mark.skipif(not _has_live_npu_hf8(), reason="requires Ascend NPU with HiFloat8 support")
def test_live_npu_hifloat8_per_tensor_gemm_and_simd_parity():
    from xinfer.platforms import resolve_platform

    device = torch.device("npu:0")
    plat = resolve_platform("npu:0")
    table = ops.registry.build_table(plat)
    assert table.selection("hifloat8_quantize").backend == "ascend"
    assert table.selection("hifloat8_gemm").backend == "ascend"

    torch.manual_seed(42)
    x = (torch.randn(16, 128, dtype=torch.bfloat16) * 1.5).to(device)
    res = (torch.randn(16, 128, dtype=torch.bfloat16) * 0.5).to(device)
    w = (torch.randn(64, 128, dtype=torch.bfloat16) * 0.5).to(device)
    nw = torch.randn(128, dtype=torch.bfloat16, device=device)
    nb = torch.randn(128, dtype=torch.bfloat16, device=device)
    bias = torch.randn(64, dtype=torch.bfloat16, device=device)

    # 1. Per-tensor static & dynamic quantize parity against reference
    s_static = torch.tensor([0.25], dtype=torch.float32, device=device)
    aq_npu, as_npu = table.hifloat8_quantize(x, scale=s_static, per_tensor=True)
    aq_ref, as_ref = ref_hf8.quantize(x.cpu(), scale=0.25, per_tensor=True)
    assert as_npu.shape == (1,)
    assert _rel_err((aq_npu.cpu(), as_npu.cpu()), (aq_ref, as_ref)) < 1e-3

    wq_npu, ws_npu = table.hifloat8_quantize(w, per_tensor=True)
    wq_ref, ws_ref = ref_hf8.quantize(w.cpu(), per_tensor=True)
    assert ws_npu.shape == (1,)

    # 2. Per-tensor MatMul (FRACTAL_NZ + pertoken_scale=None) parity against reference
    y_npu = table.hifloat8_gemm(aq_npu, as_npu, wq_npu, ws_npu, bias)
    y_ref = ref_hf8.gemm(aq_ref, as_ref, wq_ref, ws_ref, bias.cpu())
    assert _rel_err(y_npu.cpu(), y_ref) < 0.02

    # 3. Fused static per-tensor SIMD norm + quantize kernels parity against reference
    q_ln, s_ln = table.hifloat8_layer_norm_quantize(x, nw, nb, 1e-6, scale=s_static, per_tensor=True)
    q_ln_ref, s_ln_ref = ref_hf8.layer_norm_quantize(x.cpu(), nw.cpu(), nb.cpu(), 1e-6, scale=0.25, per_tensor=True)
    assert _rel_err((q_ln.cpu(), s_ln.cpu()), (q_ln_ref, s_ln_ref)) < 0.02

    q_rms, s_rms = table.hifloat8_rms_norm_quantize(x, nw, 1e-6, scale=s_static, per_tensor=True)
    q_rms_ref, s_rms_ref = ref_hf8.rms_norm_quantize(x.cpu(), nw.cpu(), 1e-6, scale=0.25, per_tensor=True)
    assert _rel_err((q_rms.cpu(), s_rms.cpu()), (q_rms_ref, s_rms_ref)) < 0.02

    sum_npu, (q_add, s_add) = table.hifloat8_add_zero_centered_rms_norm_quantize(
        x, res, nw, 1e-6, scale=s_static, per_tensor=True
    )
    sum_ref, (q_add_ref, s_add_ref) = ref_hf8.add_zero_centered_rms_norm_quantize(
        x.cpu(), res.cpu(), nw.cpu(), 1e-6, scale=0.25, per_tensor=True
    )
    assert _rel_err((q_add.cpu(), s_add.cpu()), (q_add_ref, s_add_ref)) < 0.02
    assert _rel_err(sum_npu.cpu(), sum_ref) < 0.01

    gu = (torch.randn(16, 256, dtype=torch.bfloat16) * 0.5).to(device)
    q_glu, s_glu = table.hifloat8_silu_mul_quantize(gu, scale=s_static, per_tensor=True)
    q_glu_ref, s_glu_ref = ref_hf8.silu_mul_quantize(gu.cpu(), scale=0.25, per_tensor=True)
    assert _rel_err((q_glu.cpu(), s_glu.cpu()), (q_glu_ref, s_glu_ref)) < 0.02


@pytest.mark.skipif(not _has_live_npu_hf8(), reason="requires Ascend NPU with HiFloat8 support")
def test_live_npu_hifloat8_attention_gdn_and_graph_capture_replay():
    from xinfer.platforms import resolve_platform

    device = torch.device("npu:0")
    plat = resolve_platform("npu:0")
    table = ops.registry.build_table(plat)

    torch.manual_seed(99)
    q3 = torch.randn(8, 16, 64, dtype=torch.bfloat16, device=device)
    k3 = torch.randn(8, 16, 64, dtype=torch.bfloat16, device=device)
    v3 = torch.randn(8, 16, 64, dtype=torch.bfloat16, device=device)
    cu = (0, 3, 8)
    eager_var = table.hifloat8_varlen_attention(q3, k3, v3, cu)
    ref_var = ref_hf8.varlen_attention(q3.cpu(), k3.cpu(), v3.cpu(), cu)
    assert _rel_err(eager_var.cpu(), ref_var) < 0.03

    # NPU graph capture + replay parity on hifloat8_varlen_attention
    g = torch.npu.NPUGraph()
    out_cap = torch.empty_like(eager_var)
    with torch.npu.graph(g):
        out_cap.copy_(table.hifloat8_varlen_attention(q3, k3, v3, cu))
    g.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(out_cap, eager_var, atol=0, rtol=0)

    # Gated KV-cache attention with flash_mask (zero .item())
    q4 = torch.randn(1, 4, 8, 64, dtype=torch.bfloat16, device=device)
    k_cache = torch.randn(1, 16, 2, 64, dtype=torch.bfloat16, device=device)
    v_cache = torch.randn(1, 16, 2, 64, dtype=torch.bfloat16, device=device)
    prefix_len = torch.tensor([6], dtype=torch.int32, device=device)
    gate = torch.randn(1, 4, 8 * 64, dtype=torch.bfloat16, device=device)
    fmask = torch.zeros(1, 1, 16, 2, dtype=torch.int32, device=device)
    fmask[..., 0] = 4
    o_kv = table.hifloat8_gated_kvcache_attention(q4, k_cache, v_cache, prefix_len, 8, gate, flash_mask=fmask)
    o_kv_ref = ref_hf8.gated_kvcache_attention(
        q4.cpu(), k_cache.cpu(), v_cache.cpu(), prefix_len.cpu(), 8, gate.cpu(), flash_mask=fmask.cpu()
    )
    assert _rel_err(o_kv.cpu(), o_kv_ref) < 0.03

    # GDN HiFloat8 on NPU
    hk, hv, dk, dv = 16, 16, 128, 128
    qkv = (torch.randn(1, 8, 2 * hk * dk + hv * dv, dtype=torch.bfloat16, device=device) * 0.1)
    zba = (torch.randn(1, 8, hv * dv + 2 * hv, dtype=torch.bfloat16, device=device) * 0.1)
    cw = (torch.randn(2 * hk * dk + hv * dv, 4, dtype=torch.bfloat16, device=device) * 0.1)
    a_log = torch.zeros(hv, dtype=torch.float32, device=device)
    dt_bias = torch.zeros(hv, dtype=torch.float32, device=device)
    nw = torch.ones(dv, dtype=torch.bfloat16, device=device)
    o_gdn = table.hifloat8_gated_delta_net(qkv, zba, cw, a_log, dt_bias, nw, hk, hv, dk, dv, 1e-6)
    o_gdn_ref = ref_hf8.gated_delta_net(
        qkv.cpu(), zba.cpu(), cw.cpu(), a_log.cpu(), dt_bias.cpu(), nw.cpu(), hk, hv, dk, dv, 1e-6
    )
    assert o_gdn.shape == (1, 8, hv * dv)
    assert _rel_err(o_gdn.cpu(), o_gdn_ref) < 0.05


@pytest.mark.skipif(not _has_live_npu_hf8(), reason="requires Ascend NPU with HiFloat8 support")
def test_live_npu_hifloat8_static_saturation_clamps_to_max_finite():
    """Regression: static SIMD must clamp >32768.0*scale to 0x6e/0xee (not 0x6f/0xef Inf -> NaN GEMM)."""
    from xinfer.platforms import resolve_platform

    device = torch.device("npu:0")
    table = ops.registry.build_table(resolve_platform("npu:0"))

    x_sat = torch.zeros((2, 64), dtype=torch.bfloat16, device=device)
    x_sat[0, 0] = 100000.0
    x_sat[0, 1] = -100000.0
    q_sat, s_sat = table.hifloat8_quantize(x_sat, scale=1.0, per_tensor=True)
    q_sat_ref, _ = ref_hf8.quantize(x_sat.cpu(), scale=1.0, per_tensor=True)
    assert torch.equal(q_sat.cpu(), q_sat_ref), (
        f"static quantize saturation mismatch: got {(hex(q_sat[0, 0].item()), hex(q_sat[0, 1].item()))}, "
        f"expected {(hex(q_sat_ref[0, 0].item()), hex(q_sat_ref[0, 1].item()))}"
    )
    wq_z, ws_z = table.hifloat8_quantize(torch.zeros((64, 64), dtype=torch.bfloat16, device=device), per_tensor=True)
    y_sat = table.hifloat8_gemm(q_sat, s_sat, wq_z, ws_z)
    assert torch.isfinite(y_sat).all(), "saturated HiFloat8 GEMM produced NaN/Inf"


@pytest.mark.skipif(not _has_live_npu_hf8(), reason="requires Ascend NPU with HiFloat8 support")
def test_live_npu_hifloat8_subnormal_scale_no_inf_nan():
    """Regression: subnormal scale (s < 1 / FLT_MAX) on [0.0, 1e-38] must not overflow 1/s into 0x6f/0x80."""
    from xinfer.platforms import resolve_platform

    device = torch.device("npu:0")
    table = ops.registry.build_table(resolve_platform("npu:0"))

    for rows in (4, 1024):
        x_sub = torch.zeros((rows, 64), dtype=torch.bfloat16, device=device)
        x_sub[:, 0] = 1e-38
        q_sub, s_sub = table.hifloat8_quantize(x_sub, per_tensor=True)
        assert not ((q_sub == 0x6F) | (q_sub == 0xEF) | (q_sub == 0x80)).any(), (
            f"subnormal scale s={s_sub.item():.3e} emitted Inf/NaN HiFloat8 bytes for rows={rows}"
        )


def test_hifloat8_splitkv_nchunks_gt16_falls_back_cleanly(monkeypatch):
    """Blocker #4: seq_len > 1024 (n_chunks > 16) must not launch splitkv reduce kernel UB overflow."""
    from xinfer.ops.backends.ascend.hifp8 import ops as hf8_ops

    calls = []
    consts = (
        torch.ones(1), torch.zeros(1), torch.ones(1),
        torch.empty(1), torch.empty(1, dtype=torch.uint8), torch.zeros(1, dtype=torch.int32),
    )
    monkeypatch.setattr(hf8_ops, "_const_attn_tensors", lambda dev: consts)

    def fake_d256(*a, **kw):
        calls.append(("d256", kw["seq_len"]))
        return torch.zeros((16, 2048), dtype=torch.bfloat16)

    def fake_quant(x, **kw):
        calls.append(("quant", x.shape))
        return torch.zeros(x.shape, dtype=torch.uint8), torch.ones(1)

    monkeypatch.setattr(hf8_ops, "hifloat8_cube_action_d256", fake_d256)
    monkeypatch.setattr(hf8_ops, "hifloat8_quantize", fake_quant)
    monkeypatch.setattr(hf8_ops._native, "launch_kernel", lambda name, *a, **kw: calls.append(("launch", name)) or True)

    q_out, s_out = hf8_ops.hifloat8_cube_action_splitkv(
        torch.zeros((1, 8, 16, 256), dtype=torch.uint8),
        None,
        torch.zeros((1, 2, 1088, 256), dtype=torch.uint8),
        torch.zeros((1, 2, 1088, 256), dtype=torch.uint8),
        torch.ones(1),
        torch.ones(1),
        torch.zeros((16, 2048), dtype=torch.bfloat16),
        seq_len=1088,
        emit_hf8=True,
        out_scale=torch.ones(1),
    )
    assert q_out.shape == (16, 2048)
    assert calls[0] == ("d256", 1088)
    assert calls[1] == ("quant", (16, 2048))
    assert not any(c[0] == "launch" for c in calls)


def test_hifloat8_zero_act_scale_with_bias_no_inf_nan(monkeypatch):
    """Blocker #5: all-zero activation scale (combined_f32 == 0) with bias must preserve bias without Inf/NaN."""
    from xinfer.ops.backends.ascend.hifp8 import matmul as hf8_mm

    monkeypatch.setattr(hf8_mm, "_HAS_TRANS_PARAM", False)
    monkeypatch.setattr(hf8_mm._native, "capturing", lambda dev: True)
    qparam, bias_pre = hf8_mm.cached_static_mm_params(
        torch.zeros((4, 64), dtype=torch.uint8),
        torch.ones(1, dtype=torch.float32),
        torch.zeros(1, dtype=torch.float32),
        torch.ones(4, dtype=torch.bfloat16),
        torch.ones(1, dtype=torch.float32),
    )
    assert float(qparam.item()) == 1.0
    assert torch.isfinite(bias_pre).all()
    torch.testing.assert_close(bias_pre, torch.ones(4, dtype=torch.float32))


@pytest.mark.skipif(not _has_live_npu_hf8(), reason="requires Ascend NPU with HiFloat8 support")
def test_live_npu_hifloat8_zero_act_scale_with_bias_preserves_bias():
    """Live NPU parity: zero activation scale with bias must return exact bias in static and NPUGraph paths."""
    from xinfer.platforms import resolve_platform

    device = torch.device("npu:0")
    table = ops.registry.build_table(resolve_platform("npu:0"))

    a_q = torch.zeros((4, 64), dtype=torch.uint8, device=device)
    a_s = torch.zeros((1,), dtype=torch.float32, device=device)
    w_q = torch.zeros((64, 64), dtype=torch.uint8, device=device)
    w_s = torch.ones((1,), dtype=torch.float32, device=device)
    bias = torch.linspace(-2.5, 2.5, 64, dtype=torch.bfloat16, device=device)

    y_eager = table.hifloat8_gemm(a_q, a_s, w_q, w_s, bias)
    expected = bias.unsqueeze(0).expand(4, 64)
    assert torch.isfinite(y_eager).all()
    assert float((y_eager - expected).abs().max().item()) < 0.05

    # Also exercise NPUGraph capture path (hf8_scale_to_qparam_bias kernel with fresh a_s)
    a_s_dyn = torch.zeros((1,), dtype=torch.float32, device=device)
    _ = table.hifloat8_gemm(a_q, a_s_dyn, w_q, w_s, bias)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        y_cap = table.hifloat8_gemm(a_q, a_s_dyn, w_q, w_s, bias)
    graph.replay()
    torch.npu.synchronize()
    assert torch.isfinite(y_cap).all()
    assert float((y_cap - expected).abs().max().item()) < 0.05
