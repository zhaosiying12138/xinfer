"""Unit tests for Ascend MXFP8 zero-copy scale wrapping and operator parity."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from xinfer.observability.op_cost import _bytes
from xinfer.ops.backends.ascend.mxfp8 import ops as mx
from xinfer.ops.backends.ascend.mxfp8 import scales as _mxfp8
from xinfer.ops.backends.ascend import _native, mxfp8 as mx_reg
from xinfer.ops.backends.ascend.bf16 import _rotary
from xinfer.ops.layout.mxfp8 import BLOCK, scale_elements, scale_offsets
from xinfer.ops.reference import mxfp8 as reference


def test_ascend_mx_scale_elides_internal_swizzle_and_lazily_materializes(monkeypatch):
    rows, k = 37, 192  # non-multiple of 128 rows and odd block pair count (6 blocks -> 3x2)
    blocks = k // BLOCK
    raw = torch.arange(rows * ((blocks + 1) // 2) * 2, dtype=torch.uint8).view(rows, (blocks + 1) // 2, 2)
    pack_calls = 0
    orig_pack = _mxfp8._pack_swizzle

    def counted_pack(*args):
        nonlocal pack_calls
        pack_calls += 1
        return orig_pack(*args)

    monkeypatch.setattr(_mxfp8, "_pack_swizzle", counted_pack)
    scale = _mxfp8._wrap_scale(raw, rows, k)
    assert tuple(scale.shape) == (scale_elements(rows, k),)
    assert scale.dtype == torch.uint8
    assert _bytes(scale) == scale_elements(rows, k)
    assert _mxfp8._unpack_swizzle(scale, rows, k) is raw
    assert pack_calls == 0

    expected = torch.zeros(scale_elements(rows, k), dtype=torch.uint8)
    raw_2d = raw.view(rows, -1)[:, :blocks]
    offsets = scale_offsets(rows, k, raw.device)[:, :blocks]
    expected[offsets.reshape(-1)] = raw_2d.reshape(-1)
    assert torch.equal(scale, expected)
    assert pack_calls == 1
    assert torch.equal(scale[:16], expected[:16])
    assert pack_calls == 1


def test_ascend_mxfp8_unpack_roundtrips_external_swizzled_scales():
    rows, k = 64, 160  # odd block count (5 blocks -> padded to 3x2)
    blocks = k // BLOCK
    raw_2d = torch.randint(110, 135, (rows, blocks), dtype=torch.uint8)
    swizzled = torch.zeros(scale_elements(rows, k), dtype=torch.uint8)
    swizzled[scale_offsets(rows, k, raw_2d.device)[:, :blocks].reshape(-1)] = raw_2d.reshape(-1)
    unpacked = _mxfp8._unpack_swizzle(swizzled, rows, k)
    assert tuple(unpacked.shape) == (rows, (blocks + 1) // 2, 2)
    assert torch.equal(unpacked.view(rows, -1)[:, :blocks], raw_2d)


@pytest.fixture
def fake_npu(monkeypatch):
    monkeypatch.setattr(_native, "_derived", {})
    monkeypatch.setattr(_native, "capturing", lambda device: False)

    def quant(x, *, block_size, **kwargs):
        assert block_size == BLOCK
        q, s = reference.quantize(x, share_scale_128=False)
        return q, _mxfp8._unpack_swizzle(s, *x.shape)

    def matmul(x, w, scales, *, pertoken_scale, bias, output_dtype, **kwargs):
        a = reference.dequantize(x, _mxfp8._pack_swizzle(pertoken_scale, *x.shape))
        b = reference.dequantize(w.t(), _mxfp8._pack_swizzle(scales.transpose(0, 1).contiguous(), *w.t().shape))
        y = a @ b.t()
        return (y if bias is None else y + bias).to(output_dtype)

    monkeypatch.setattr(mx, "torch_npu", SimpleNamespace(npu_dynamic_mx_quant=quant, npu_quant_matmul=matmul))


def _assert_pair(got, expected):
    assert torch.equal(got[0].view(torch.uint8), expected[0].view(torch.uint8))
    assert torch.equal(got[1], expected[1])


@pytest.mark.parametrize("k", (128, 160))
@pytest.mark.parametrize("share", (True, False))
def test_quantize_obeys_scale_sharing(fake_npu, k, share):
    x = torch.ones(4, k, dtype=torch.bfloat16)
    x[:, 32:128] = 1024
    got = mx.quantize(x, share_scale_128=share)
    _assert_pair(got, reference.quantize(x, share_scale_128=share))


@pytest.mark.parametrize("wrapped", (False, True))
def test_updated_scales_reach_next_gemm(fake_npu, wrapped):
    x = reference.quantize(torch.ones(2, 128, dtype=torch.bfloat16))
    q, scales = mx.quantize(torch.ones(16, 128, dtype=torch.bfloat16), share_scale_128=False)
    if not wrapped:
        scales = scales.clone()
    first = mx.gemm_epilogue(x, (q, scales))
    scales.copy_(scales + 1)
    assert torch.equal(mx.gemm_epilogue(x, (q, scales)), 2 * first)


def test_fp32_weight_cache_follows_private_scales_and_exposed_views(fake_npu):
    q, scales = mx.quantize(torch.ones(16, 128, dtype=torch.bfloat16))
    first = _mxfp8._fp32_weight(q, scales)
    assert _mxfp8._fp32_weight(q, scales) is first and scales._packed is None
    _, other = mx.quantize(torch.full((16, 128), 2., dtype=torch.bfloat16))
    assert torch.equal(_mxfp8._fp32_weight(q, other), 2 * first)
    scales[:4].add_(1)
    assert torch.equal(_mxfp8._fp32_weight(q, scales), reference.dequantize(q, scales))


def test_norms_quantize_the_bf16_result_with_shared_scales(fake_npu):
    generator = torch.Generator().manual_seed(27)
    x = torch.randn(2, 3, 128, generator=generator).bfloat16()
    residual = torch.randn(x.shape, generator=generator).bfloat16()
    weight = torch.linspace(0, 8, 128)
    bias = torch.ones_like(weight)
    _assert_pair(mx_reg.mxfp8_layer_norm_quantize(x, weight, bias, 1e-6),
                 reference.layer_norm_quantize(x, weight, bias, 1e-6))
    _assert_pair(mx_reg.mxfp8_zero_centered_rms_norm_quantize(x, weight, 1e-6),
                 reference.zero_centered_rms_norm_quantize(x, weight, 1e-6))
    summed, pair = mx_reg.mxfp8_add_zero_centered_rms_norm_quantize(x, residual, weight, 1e-6)
    expected_sum, expected = reference.add_zero_centered_rms_norm_quantize(x, residual, weight, 1e-6)
    assert torch.equal(summed, expected_sum)
    _assert_pair(pair, expected)


def test_quantized_epilogues_use_fp32_accumulator_and_shared_scales(fake_npu):
    generator = torch.Generator().manual_seed(17)
    x = mx.quantize(torch.randn(8, 128, generator=generator).bfloat16())
    w = mx.quantize(torch.randn(256, 128, generator=generator).bfloat16())
    bias = torch.randn(256, generator=generator)
    keep = torch.arange(8) < 4
    _assert_pair(mx.gemm_glu_quantize(x, w), reference.gemm_glu_quantize(x, w))
    options = dict(activation="gelu_tanh", out_quant=True, row_mask=keep)
    _assert_pair(mx.gemm_epilogue(x, w, bias, **options), reference.gemm_epilogue(x, w, bias, **options))


@pytest.mark.parametrize("native", (True, False))
def test_mxfp8_rope_rotates_the_unrounded_accumulator(fake_npu, monkeypatch, native):
    def rotate(x, cos, sin, rotary_mode):
        assert rotary_mode == "half" and x.dtype == cos.dtype == sin.dtype == torch.float32
        a, b = x.chunk(2, dim=-1)
        return x * cos + torch.cat((-b, a), dim=-1) * sin

    monkeypatch.setattr(_rotary, "torch_npu", SimpleNamespace(npu_rotary_mul=rotate) if native else None)
    a = torch.zeros(16, 128, dtype=torch.bfloat16)
    a[:, :2] = torch.tensor([16., 1.])
    w = torch.zeros(192, 128, dtype=torch.bfloat16)
    w[0, :2] = a[0, :2]
    w[32, 0] = 16.
    table = torch.full((16, 32), 0.5 ** 0.5)
    args = reference.quantize(a), reference.quantize(w), torch.zeros(192), table, table, 1, 64
    expected = reference.qkv_rope_epilogue(*args)
    # 257 and 256 would coincide if rounded to BF16 before the rotation.
    assert expected[0, 0] > 0.7
    assert torch.equal(mx.qkv_rope_epilogue(*args), expected)
