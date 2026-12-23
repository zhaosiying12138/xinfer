"""NPU parity tests for the MXFP8 QKV+RoPE epilogue (FP32 accumulator, 1x128 scales)."""

from __future__ import annotations

import pytest
import torch

from xinfer.ops.backends.ascend.mxfp8 import ops as mx
from xinfer.ops.reference import mxfp8 as reference


@pytest.fixture
def npu950():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("no NPU available")
    if "950" not in str(torch.npu.get_device_name(0)):
        pytest.skip("requires Ascend 950")
    return "npu:0"


@pytest.mark.parametrize("num_heads,head_dim,rot_half", [(1, 64, 32), (4, 64, 32), (8, 128, 64), (4, 128, 32)])
@pytest.mark.parametrize("rows", [8, 37])
def test_qkv_rope_epilogue_matches_reference(npu950, num_heads, head_dim, rot_half, rows):
    gen = torch.Generator().manual_seed(20261223 + num_heads * 7 + rows)
    k = 256
    out_cols = 3 * num_heads * head_dim
    x = torch.randn(rows, k, generator=gen).bfloat16()
    w = torch.randn(out_cols, k, generator=gen).bfloat16() * (k ** -0.5)
    bias = torch.randn(out_cols, generator=gen)
    cos = torch.randn(rows, rot_half, generator=gen).bfloat16()
    sin = torch.randn(rows, rot_half, generator=gen).bfloat16()

    xq = mx.quantize(x.to(npu950))
    wq = mx.quantize(w.to(npu950))
    got = mx.qkv_rope_epilogue(
        (xq[0], xq[1]), (wq[0], wq[1]), bias.to(npu950),
        cos.to(npu950), sin.to(npu950), num_heads, head_dim,
    )
    ref = reference.qkv_rope_epilogue(
        reference.quantize(x), reference.quantize(w), bias, cos, sin, num_heads, head_dim
    )
    torch.testing.assert_close(got.cpu(), ref, atol=0.1, rtol=0.1)
