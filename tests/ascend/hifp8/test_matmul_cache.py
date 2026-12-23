"""Regression tests for version-checked Ascend HiFloat8 derived weight/scale/bias caches."""

from __future__ import annotations

import pytest
import torch

from xinfer.ops.backends.ascend import _native
from xinfer.ops.backends.ascend.hifp8 import matmul as hf8_mm


@pytest.fixture(autouse=True)
def _no_npu_capture(monkeypatch):
    monkeypatch.setattr(_native, "capturing", lambda _dev: False)


def test_prepare_weight_invalidates_on_inplace_copy():
    w_q = torch.randint(0, 128, (32, 64), dtype=torch.uint8)
    w_scales = torch.tensor([0.25], dtype=torch.float32)

    x2_a, s_a = hf8_mm.prepare_weight(w_q, w_scales)
    assert float(s_a.item()) == 0.25
    assert torch.equal(x2_a, w_q.t().contiguous())

    # Mutate w_scales in place via copy_() -> cache must observe updated scale.
    w_scales.copy_(torch.tensor([0.5], dtype=torch.float32))
    x2_b, s_b = hf8_mm.prepare_weight(w_q, w_scales)
    assert float(s_b.item()) == 0.5
    assert x2_b is x2_a

    # Mutate w_q in place via copy_() -> derived transposed weight must refresh.
    new_q = torch.full_like(w_q, 7)
    w_q.copy_(new_q)
    x2_c, s_c = hf8_mm.prepare_weight(w_q, w_scales)
    assert torch.equal(x2_c, new_q.t().contiguous())
    assert float(s_c.item()) == 0.5


def test_cached_static_mm_params_invalidates_on_every_tensor_copy():
    w_q = torch.randint(0, 128, (32, 64), dtype=torch.uint8)
    w_scales = torch.tensor([0.5], dtype=torch.float32)
    a_scales = torch.tensor([0.25], dtype=torch.float32)
    bias = torch.ones((32,), dtype=torch.bfloat16)

    _, x2_s = hf8_mm.prepare_weight(w_q, w_scales)
    qp0, b0 = hf8_mm.cached_static_mm_params(w_q, w_scales, a_scales, bias, x2_s)
    assert torch.allclose(b0, torch.full((32,), 8.0))

    # Cache hit on unchanged tensors
    qp1, b1 = hf8_mm.cached_static_mm_params(w_q, w_scales, a_scales, bias, x2_s)
    assert qp1 is qp0 and b1 is b0

    # Mutate a_scales in place
    a_scales.copy_(torch.tensor([0.5], dtype=torch.float32))
    _, b2 = hf8_mm.cached_static_mm_params(w_q, w_scales, a_scales, bias, x2_s)
    assert torch.allclose(b2, torch.full((32,), 4.0))

    # Mutate bias in place
    bias.copy_(torch.full_like(bias, 2.0))
    _, b3 = hf8_mm.cached_static_mm_params(w_q, w_scales, a_scales, bias, x2_s)
    assert torch.allclose(b3, torch.full((32,), 8.0))

    # Mutate w_scales in place
    w_scales.copy_(torch.tensor([1.0], dtype=torch.float32))
    _, x2_s2 = hf8_mm.prepare_weight(w_q, w_scales)
    _, b4 = hf8_mm.cached_static_mm_params(w_q, w_scales, a_scales, bias, x2_s2)
    assert torch.allclose(b4, torch.full((32,), 4.0))


def test_cached_inv_scale_bits_invalidates_on_inplace_copy():
    s = torch.tensor([0.5], dtype=torch.float32)
    b0 = hf8_mm.cached_inv_scale_bits(s)
    assert b0 == hf8_mm.float_bits(2.0)

    s.copy_(torch.tensor([0.25], dtype=torch.float32))
    b1 = hf8_mm.cached_inv_scale_bits(s)
    assert b1 == hf8_mm.float_bits(4.0)


def test_prepare_gamma_invalidates_on_inplace_copy():
    w = torch.zeros((64,), dtype=torch.bfloat16)
    g0 = hf8_mm.prepare_gamma(w, zero_centered=True)
    assert torch.allclose(g0, torch.ones((64,), dtype=torch.float32))

    w.copy_(torch.ones_like(w))
    g1 = hf8_mm.prepare_gamma(w, zero_centered=True)
    assert torch.allclose(g1, torch.full((64,), 2.0, dtype=torch.float32))
