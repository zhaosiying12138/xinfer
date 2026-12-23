"""Scale cache synchronization regressions for in-place MXFP8 scale updates."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

from xinfer.ops.backends.ascend.mxfp8 import ops as mx
from xinfer.ops.backends.ascend.mxfp8 import scales as _mxfp8
from xinfer.ops.backends.ascend import _native
from xinfer.ops.layout.mxfp8 import BLOCK
from xinfer.ops.reference import mxfp8 as reference


@pytest.fixture
def fake_npu(monkeypatch):
    monkeypatch.setattr(_native, "_derived", {})
    monkeypatch.setattr(_native, "capturing", lambda device: False)

    def quant(x, *, block_size, **kwargs):
        assert block_size == BLOCK
        q, s = reference.quantize(x, share_scale_128=False)
        return q, _mxfp8._unpack_swizzle(s, *x.shape)

    monkeypatch.setattr(mx, "torch_npu", SimpleNamespace(npu_dynamic_mx_quant=quant))


@pytest.fixture
def npu950():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("no NPU available")
    if "950" not in str(torch.npu.get_device_name(0)):
        pytest.skip("requires Ascend 950")
    return "npu:0"


def test_mxfp8_prepare_weight_refreshes_after_raw_copy(monkeypatch):
    monkeypatch.setattr(_native, "_derived", {})
    monkeypatch.setattr(_native, "capturing", lambda device: False)
    rows, k = 8, 256
    w_q = torch.randint(0, 120, (rows, k), dtype=torch.uint8).to(torch.float8_e4m3fn)
    raw = torch.full((rows, k // 64, 2), 127, dtype=torch.uint8)
    scales = _mxfp8._wrap_scale(raw, rows, k)
    _, s_first = _mxfp8._prepare_weight(w_q, scales)
    raw.copy_(torch.full_like(raw, 129))
    _, s_second = _mxfp8._prepare_weight(w_q, scales)
    assert not torch.equal(s_first, s_second)
    assert torch.equal(s_second, raw.transpose(0, 1).contiguous())


def test_fp32_weight_refreshes_on_raw_and_packed_copy_without_leaking(fake_npu, monkeypatch):
    q, scales = mx.quantize(torch.ones(16, 128, dtype=torch.bfloat16))
    first = _mxfp8._fp32_weight(q, scales)
    base_raw = scales._raw.clone()
    assert scales._packed is None and len(_native._derived) == 1

    for delta in (1, 2, 1):
        scales._raw.copy_(base_raw + delta)
        refreshed = _mxfp8._fp32_weight(q, scales)
        assert len(_native._derived) == 1
        assert torch.equal(refreshed, reference.dequantize(q, scales))
        assert torch.equal(refreshed, first * (2.0 ** delta))

    scales.copy_(scales + 1)
    assert len(_native._derived) == 1
    assert torch.equal(_mxfp8._fp32_weight(q, scales), reference.dequantize(q, scales))

    monkeypatch.setattr(_native, "capturing", lambda device: True)
    scales.copy_(scales + 1)
    with pytest.raises(RuntimeError, match="refreshed before NPU graph capture"):
        _mxfp8._fp32_weight(q, scales)
    monkeypatch.setattr(_native, "capturing", lambda device: False)

    q_ref, s_ref = weakref.ref(q), weakref.ref(scales)
    del first, refreshed, q, scales
    gc.collect()
    assert q_ref() is None and s_ref() is None and not _native._derived

    with torch.inference_mode():
        iq, iscales = mx.quantize(torch.ones(16, 128, dtype=torch.bfloat16))
        iw = _mxfp8._fp32_weight(iq, iscales)
        assert _mxfp8._fp32_weight(iq, iscales) is iw
        assert torch.equal(iw, reference.dequantize(iq, iscales))


def test_ascend_mx_scale_materialize_precedence_and_inference_mode():
    rows, k = 16, 128
    blocks = k // BLOCK
    raw = torch.full((rows, (blocks + 1) // 2, 2), 127, dtype=torch.uint8)
    scales = _mxfp8._wrap_scale(raw, rows, k)
    first = scales.materialize().clone()

    raw.copy_(torch.full_like(raw, 128))
    repacked = scales.materialize().clone()
    assert not torch.equal(repacked, first)
    assert torch.equal(repacked, _mxfp8._pack_swizzle(raw, rows, k))

    scales.copy_(repacked + 2)
    preserved = scales.materialize()
    assert torch.equal(preserved, repacked + 2)

    with torch.inference_mode():
        inf_raw = torch.full((rows, (blocks + 1) // 2, 2), 129, dtype=torch.uint8)
        inf_scales = _mxfp8._wrap_scale(inf_raw, rows, k)
        assert torch.equal(inf_scales.materialize(), _mxfp8._pack_swizzle(inf_raw, rows, k))


def test_mxfp8_raw_scale_inplace_update_reaches_gemm(npu950):
    x = torch.ones(128, 128, dtype=torch.bfloat16)
    x[:, 32:] = 1024
    q, scales = mx.quantize(x.to(npu950), share_scale_128=True)
    weight_raw = mx.quantize(torch.ones_like(x, device=npu950), share_scale_128=True)
    raw_before = mx.gemm_epilogue((q, scales), weight_raw).cpu()
    weight_raw[1]._raw.copy_(weight_raw[1]._raw + 1)
    raw_after = mx.gemm_epilogue((q, scales), weight_raw).cpu()
    assert torch.equal(raw_after, 2 * raw_before)
