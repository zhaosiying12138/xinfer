"""Pure-CPU contract tests for qparam guards, static quant fallback, OpTable.wrapped and mse steps."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from xinfer.observability import annotate
from xinfer.ops.backends.ascend import _aot, _native
from xinfer.ops.backends.ascend.hifp8 import matmul as hf8_mm
from xinfer.ops.backends.ascend.hifp8 import ops as hf8_ops
from xinfer.ops.reference import hifloat8 as hf8_ref
from xinfer.ops.registry import Implementation, OpTable
from xinfer.ops.spec import Contract


@pytest.fixture(autouse=True)
def _no_npu_capture(monkeypatch):
    monkeypatch.setattr(_native, "capturing", lambda *args, **kwargs: False)
    monkeypatch.setattr(hf8_mm, "_HAS_TRANS_PARAM", False)


def _make_impl(fn, op="test_op"):
    return Implementation(op=op, backend="test", function=fn, platforms=(), contract=Contract())


def _rel_l2(got: torch.Tensor, want: torch.Tensor) -> float:
    got_f, want_f = got.float(), want.float()
    return float((got_f - want_f).norm() / want_f.norm().clamp_min(1e-12))


def test_reference_rejects_int64_scales():
    q = torch.zeros((4, 64), dtype=torch.uint8)
    s_i64 = torch.tensor([70369753751552], dtype=torch.int64)
    with pytest.raises(ValueError, match="int64"):
        hf8_ref.dequantize(q, s_i64)
    with pytest.raises(ValueError, match="int64"):
        hf8_ref.gemm(q, s_i64, torch.zeros((8, 64), dtype=torch.uint8), torch.ones((1,), dtype=torch.float32))


@pytest.mark.parametrize("granularity", ["per_tensor", "per_channel"])
@pytest.mark.parametrize("steps", [0, -1])
def test_mse_quantize_weight_steps_must_be_positive(granularity, steps):
    w = torch.randn(4, 16)
    with pytest.raises(ValueError, match="steps >= 1"):
        hf8_ref.quantize_weight(w, mode="mse", granularity=granularity, steps=steps)


@pytest.mark.parametrize("granularity", ["per_tensor", "per_channel"])
def test_amax_quantize_weight_ignores_steps(granularity):
    w = torch.randn(4, 16)
    q0, s0 = hf8_ref.quantize_weight(w, mode="amax", granularity=granularity, steps=0)
    q1, s1 = hf8_ref.quantize_weight(w, mode="amax", granularity=granularity, steps=1)
    assert q0 is not None and torch.equal(q0, q1) and torch.equal(s0, s1)


def test_optable_wrapped_callable_without_dict_and_profiled_ops():
    for fn, args in ((len, ([1, 2, 3],)), (torch.relu, (torch.tensor([-1.0, 2.0]),))):
        table = OpTable("cpu", {"test_op": _make_impl(fn)})
        wrapped = table.wrapped(lambda i: i.function)
        prof = annotate.profiled_ops(table)
        if fn is len:
            assert wrapped.test_op(*args) == 3 and prof.test_op(*args) == 3
        else:
            assert torch.equal(wrapped.test_op(*args), torch.tensor([0.0, 2.0]))
            assert torch.equal(prof.test_op(*args), torch.tensor([0.0, 2.0]))

    class _SlotCallable:
        __slots__ = ()

        def __call__(self, x):
            return x + 1

    slot_table = OpTable("cpu", {"test_op": _make_impl(_SlotCallable())})
    assert slot_table.wrapped(lambda i: i.function).test_op(2) == 3
    assert annotate.profiled_ops(slot_table).test_op(2) == 3


def test_optable_wrapped_bind_preserves_subops():
    def main_fn(x):
        return x

    def sub_fn(x):
        return f"sub:{x}"

    def bind_fn(*, layer_index):
        return lambda x: f"L{layer_index}:{x}"

    main_fn.for_gemm = sub_fn
    main_fn.bind = bind_fn
    table = OpTable("cpu", {"test_op": _make_impl(main_fn)})
    wrapped = table.wrapped(lambda i: (lambda *a, _f=i.function, **kw: f"w({_f(*a, **kw)})"))
    fn = wrapped.test_op
    assert fn.for_gemm("a") == "w(sub:a)"
    bound = fn.bind(layer_index=2)
    assert hasattr(bound, "for_gemm") and callable(bound.for_gemm)
    assert bound("x") == "w(L2:x)"
    assert bound.for_gemm("b") == "w(sub:b)"
    assert wrapped.bind("test_op", layer_index=3)("x") == "w(L3:x)"
    assert main_fn.for_gemm is sub_fn


def test_reference_gemm_epilogue_3d_shapes_and_values():
    a = torch.randn(2, 3, 64, dtype=torch.bfloat16)
    w = torch.randn(8, 64, dtype=torch.bfloat16)
    aq, as_ = hf8_ref.quantize(a, per_tensor=True)
    wq, ws = hf8_ref.quantize(w, per_tensor=True)
    rm = torch.linspace(0.5, 1.5, 6, dtype=torch.float32)
    res = torch.randn(2, 3, 8, dtype=torch.bfloat16)

    y2d = hf8_ref.gemm_epilogue((aq.reshape(6, 64), as_), (wq, ws), row_mask=rm, residual=res.reshape(6, 8))
    for rm_in in (rm, rm.reshape(2, 3)):
        for res_in in (res.reshape(6, 8), res):
            y = hf8_ref.gemm_epilogue((aq, as_), (wq, ws), row_mask=rm_in, residual=res_in)
            assert tuple(y.shape) == (2, 3, 8)
            torch.testing.assert_close(y, y2d.reshape(2, 3, 8))

    with pytest.raises(ValueError, match="row_mask"):
        hf8_ref.gemm_epilogue((aq, as_), (wq, ws), row_mask=torch.ones((4,), dtype=torch.float32))
    with pytest.raises(ValueError, match="residual"):
        hf8_ref.gemm_epilogue((aq, as_), (wq, ws), residual=torch.zeros((4, 8), dtype=torch.bfloat16))


def test_gemm_epilogue_ok_3d_and_bad_shapes(monkeypatch):
    a = torch.randn(2, 3, 128, dtype=torch.bfloat16)
    w = torch.randn(32, 128, dtype=torch.bfloat16)
    aq, as_ = hf8_ref.quantize(a, per_tensor=True)
    wq, ws = hf8_ref.quantize(w, per_tensor=True)

    assert not hf8_ops._gemm_epilogue_ok((aq, as_), (wq, ws))
    monkeypatch.setattr(hf8_ops, "_pair_ok", lambda *args, **kwargs: True)
    assert hf8_ops._gemm_epilogue_ok(
        (aq, as_), (wq, ws), row_mask=torch.ones((6,)), residual=torch.zeros((6, 32), dtype=torch.bfloat16)
    )
    assert hf8_ops._gemm_epilogue_ok(
        (aq, as_), (wq, ws), row_mask=torch.ones((2, 3)), residual=torch.zeros((2, 3, 32), dtype=torch.bfloat16)
    )
    assert not hf8_ops._gemm_epilogue_ok((aq, as_), (wq, ws), row_mask=torch.ones((4,)))
    assert not hf8_ops._gemm_epilogue_ok((aq, as_), (wq, ws), residual=torch.zeros((4, 32), dtype=torch.bfloat16))
    assert not hf8_ops._gemm_epilogue_ok((aq, as_), (wq, ws), residual=torch.zeros((6, 32), dtype=torch.float32))


def test_inv_scale_bits_capture_guard_and_small_scales(monkeypatch):
    out_warm = torch.tensor([0.2], dtype=torch.float32)
    warm_bits = hf8_mm.cached_inv_scale_bits(out_warm)
    assert warm_bits == hf8_mm.float_bits(5.0)

    monkeypatch.setattr(_native, "capturing", lambda *args, **kwargs: True)
    # Pre-warmed out_scale still hits cache under capture without .item() readback.
    assert hf8_mm.cached_inv_scale_bits(out_warm) == warm_bits
    # Fresh CPU tensor with monkeypatched capturing=True: raises RuntimeError before .item() readback.
    fresh = torch.tensor([0.05], dtype=torch.float32)
    with pytest.raises(RuntimeError, match="cache miss"):
        hf8_mm.cached_inv_scale_bits(fresh)

    monkeypatch.setattr(_native, "capturing", lambda *args, **kwargs: False)
    for s in (0.0, -0.05, 1e-15):
        assert hf8_mm.cached_inv_scale_bits(torch.tensor([s], dtype=torch.float32)) == 0
    assert hf8_mm.cached_inv_scale_bits(torch.tensor([0.05], dtype=torch.float32)) == hf8_mm.float_bits(20.0)


@pytest.mark.parametrize("s_val,expect_static", [(0.0, False), (-0.05, False), (1e-15, False), (0.05, True)])
def test_cube_action_splitkv_nonpositive_out_scale_returns_dynamic(monkeypatch, s_val, expect_static):
    consts = (
        torch.ones(1), torch.zeros(1), torch.ones(1),
        torch.empty(1), torch.empty(1, dtype=torch.uint8), torch.zeros(1, dtype=torch.int32),
    )
    monkeypatch.setattr(hf8_ops, "_const_attn_tensors", lambda dev: consts)

    row_gain = (torch.arange(1, 17, dtype=torch.float32) * 0.25).unsqueeze(1)
    vals = torch.linspace(-1.0, 1.0, 2048, dtype=torch.float32).unsqueeze(0) * row_gain
    q_dyn, s_dyn = hf8_ref.quantize(vals, per_tensor=False)

    out_s = torch.tensor([s_val], dtype=torch.float32)
    out_s_f32_val = float(out_s.item())
    q_stat, _ = hf8_ref.quantize(vals, scale=out_s_f32_val, per_tensor=True)
    reduce_scalars = []

    def fake_launch(name, tensors, scalars):
        if name == "hf8_action_splitkv_reduce_gate_d256":
            reduce_scalars.append(tuple(scalars))
            inv_bits = int(scalars[3])
            if inv_bits != 0:
                tensors[1].copy_(q_stat)
                tensors[2].fill_(-999.0)  # Poison: static branch must return out_scale, not out_scales.
            else:
                tensors[1].copy_(q_dyn)
                tensors[2].copy_(s_dyn)
        return True

    monkeypatch.setattr(_aot, "launch", fake_launch)
    q, s = hf8_ops.hifloat8_cube_action_splitkv(
        torch.zeros((1, 8, 16, 256), dtype=torch.uint8),
        None,
        torch.zeros((1, 2, 128, 256), dtype=torch.uint8),
        torch.zeros((1, 2, 128, 256), dtype=torch.uint8),
        torch.ones(1),
        torch.ones(1),
        torch.zeros((16, 2048), dtype=torch.bfloat16),
        seq_len=128,
        scales_5=torch.ones(5),
        emit_hf8=True,
        out_scale=out_s,
    )
    assert q.shape == (16, 2048) and len(reduce_scalars) == 1
    inv_bits_passed = int(reduce_scalars[0][3])
    if expect_static:
        assert inv_bits_passed == hf8_mm.float_bits(1.0 / out_s_f32_val)
        assert tuple(s.shape) == (1,) and torch.equal(s, out_s)
        assert torch.equal(q, q_stat)
        assert _rel_l2(hf8_ref.dequantize(q, s), hf8_ref.dequantize(q_stat, out_s)) == 0.0
    else:
        assert inv_bits_passed == 0
        assert tuple(s.shape) == (16,) and torch.equal(s, s_dyn)
        assert torch.equal(q, q_dyn)
        assert _rel_l2(hf8_ref.dequantize(q, s), vals) < 0.08


def _patch_static_quant_mock(monkeypatch):
    """Route _quantize_static_scalar into npu_quantize branch with a deterministic CPU stand-in."""
    monkeypatch.setattr(hf8_ops._native, "enabled", lambda: False)
    seen_scales = []

    def fake_npu_quantize(x, scale, offset, dtype, axis, div_mode):
        assert offset is None and axis == -1 and div_mode is True
        assert scale.dtype == torch.float32
        seen_scales.append(scale.detach().clone())
        codes = torch.round(x.float() / scale.float().reshape(1)).clamp(-127, 127).to(torch.int8)
        return codes.view(torch.uint8)

    monkeypatch.setattr(hf8_ops, "torch_npu", SimpleNamespace(npu_quantize=fake_npu_quantize))
    monkeypatch.setattr(hf8_ops, "_HF8_DTYPE", None)
    return seen_scales


def _expected_static_codes(x: torch.Tensor, scale: float) -> torch.Tensor:
    s = torch.tensor([scale], dtype=torch.float32)
    safe = torch.where(s > 0, s, torch.ones_like(s)).float()
    return torch.round(x.float() / safe.reshape(1)).clamp(-127, 127).to(torch.int8).view(torch.uint8)


def test_static_scalar_fallback_slice_isolation_and_fp32_scale(monkeypatch):
    seen = _patch_static_quant_mock(monkeypatch)
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float16)
    s_all = torch.tensor([0.4, 0.1], dtype=torch.float32)

    q0, s0 = hf8_ops._quantize_static_scalar(x, s_all[0:1])
    q1, s1 = hf8_ops._quantize_static_scalar(x, s_all[1:2])
    assert float(s0.item()) == pytest.approx(0.4) and float(s1.item()) == pytest.approx(0.1)
    assert torch.equal(q0, _expected_static_codes(x, 0.4))
    assert torch.equal(q1, _expected_static_codes(x, 0.1))
    assert not torch.equal(q0, q1)

    # 0-dim views of the same buffer must also be isolated.
    s_all.copy_(torch.tensor([0.5, 0.2]))
    qa, _ = hf8_ops._quantize_static_scalar(x, s_all[0])
    qb, _ = hf8_ops._quantize_static_scalar(x, s_all[1])
    assert torch.equal(qa, _expected_static_codes(x, 0.5)) and torch.equal(qb, _expected_static_codes(x, 0.2))

    # Non-power-of-two scale is passed to npu_quantize as exact FP32 (not rounded to bf16).
    s_np = torch.tensor([0.0123456], dtype=torch.float32)
    x_np = torch.tensor([[0.0123456, 0.0246912, -0.0370368]], dtype=torch.float16)
    q_np, _ = hf8_ops._quantize_static_scalar(x_np, s_np)
    assert seen[-1].dtype == torch.float32
    assert abs(float(seen[-1].item()) - 0.0123456) < 1e-7
    assert torch.equal(q_np, _expected_static_codes(x_np, 0.0123456))

    # Non-positive scale is protected inside safe_s while returned scale stays the input scale.
    q_neg, s_neg = hf8_ops._quantize_static_scalar(x, torch.tensor([-0.25], dtype=torch.float32))
    assert torch.equal(q_neg, _expected_static_codes(x, -0.25)) and float(s_neg.item()) == -0.25


@pytest.mark.parametrize("use_view", [False, True])
def test_static_scalar_fallback_inference_scale_updates(monkeypatch, use_view):
    _patch_static_quant_mock(monkeypatch)
    x = torch.tensor([[8.0, 16.0, 24.0, 32.0]], dtype=torch.float16)
    with torch.inference_mode():
        s_buf = torch.tensor([2.0, 3.0], dtype=torch.float32)
        s_inf = s_buf[0:1] if use_view else s_buf[0:1].clone()
        assert hf8_mm._ver(s_inf) is None

        q1, _ = hf8_ops._quantize_static_scalar(x, s_inf)
        s_inf.copy_(torch.tensor([4.0], dtype=torch.float32))
        q2, s2 = hf8_ops._quantize_static_scalar(x, s_inf)

    assert float(s2.item()) == 4.0
    assert torch.equal(q1, _expected_static_codes(x, 2.0))
    assert torch.equal(q2, _expected_static_codes(x, 4.0))
    assert not torch.equal(q1, q2)


@pytest.mark.parametrize("inference", [False, True])
def test_derived_caches_observe_copy_per_tensor(monkeypatch, inference):
    with torch.inference_mode(inference):
        w_q = torch.randint(0, 100, (32, 64), dtype=torch.uint8)
        w_s = torch.tensor([0.5], dtype=torch.float32)
        a_s = torch.tensor([0.25], dtype=torch.float32)
        bias = torch.ones((32,), dtype=torch.bfloat16)
        gamma = torch.ones((64,), dtype=torch.bfloat16)
        out_s = torch.tensor([0.5], dtype=torch.float32)

        x2_0, s_0 = hf8_mm.prepare_weight(w_q, w_s)
        s_0 = s_0.clone()  # prepare_weight's fp32 s aliases w_s storage; snapshot for comparison.
        w_q.copy_(w_q + 3)
        x2_1, _ = hf8_mm.prepare_weight(w_q, w_s)
        assert torch.equal(x2_1, w_q.t().contiguous()) and not torch.equal(x2_0, x2_1)

        w_s.copy_(torch.tensor([0.25], dtype=torch.float32))
        _, s_1 = hf8_mm.prepare_weight(w_q, w_s)
        assert torch.allclose(s_1, torch.tensor([0.25])) and torch.allclose(s_0, torch.tensor([0.5]))

        _, x2_s = hf8_mm.prepare_weight(w_q, w_s)
        qp0, b0 = hf8_mm.cached_static_mm_params(w_q, w_s, a_s, bias, x2_s)
        a_s.copy_(torch.tensor([0.5], dtype=torch.float32))
        qp1, b1 = hf8_mm.cached_static_mm_params(w_q, w_s, a_s, bias, x2_s)
        assert torch.allclose(b0, torch.full((32,), 16.0)) and torch.allclose(b1, torch.full((32,), 8.0))
        assert torch.allclose(qp0, torch.tensor([0.0625])) and torch.allclose(qp1, torch.tensor([0.125]))
        bias.copy_(torch.full_like(bias, 2.0))
        _, b2 = hf8_mm.cached_static_mm_params(w_q, w_s, a_s, bias, x2_s)
        assert torch.allclose(b2, torch.full((32,), 16.0))

        g0 = hf8_mm.prepare_gamma(gamma)
        gamma.copy_(gamma + 1.0)
        g1 = hf8_mm.prepare_gamma(gamma)
        assert torch.allclose(g0, torch.ones(64)) and torch.allclose(g1, torch.full((64,), 2.0))

        s16 = torch.tensor([0.0123456], dtype=torch.float16)
        p0 = hf8_mm.prepare_scale(s16, s16.device)
        s16.copy_(torch.tensor([0.0246912], dtype=torch.float16))
        p1 = hf8_mm.prepare_scale(s16, s16.device)
        assert abs(float(p0.item()) - float(torch.tensor(0.0123456, dtype=torch.float16).float())) < 1e-7
        assert abs(float(p1.item()) - float(s16.float())) < 1e-7

        bits0 = hf8_mm.cached_inv_scale_bits(out_s)
        out_s.copy_(torch.tensor([0.25], dtype=torch.float32))
        bits1 = hf8_mm.cached_inv_scale_bits(out_s)
        assert bits0 == hf8_mm.float_bits(2.0) and bits1 == hf8_mm.float_bits(4.0)

    # Bias-less non-inference static params still populate and hit _STATIC_MM_CACHE.
    hf8_mm._STATIC_MM_CACHE.clear()
    w_q_n = torch.ones((32, 16), dtype=torch.uint8)
    w_s_n = torch.tensor([0.5], dtype=torch.float32)
    a_s_n = torch.tensor([0.25], dtype=torch.float32)
    _, xs_n = hf8_mm.prepare_weight(w_q_n, w_s_n)
    qp_a, bp_a = hf8_mm.cached_static_mm_params(w_q_n, w_s_n, a_s_n, None, xs_n)
    assert bp_a is None and hf8_mm._static_mm_cache_hit(w_q_n, w_s_n, a_s_n, None)
    qp_b, _ = hf8_mm.cached_static_mm_params(w_q_n, w_s_n, a_s_n, None, xs_n)
    assert qp_b is qp_a
