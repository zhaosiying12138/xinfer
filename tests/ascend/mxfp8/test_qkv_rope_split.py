# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""1-to-1 tests for src/mxfp8/qkv_rope_split.py and ascend/mxfp8_qkv_rope.py."""

from __future__ import annotations

import pytest
import torch

from xinfer.ops.backends.ascend import _aot
from xinfer.ops.backends.ascend.mxfp8 import ops as _mxfp8, qkv_rope as mxfp8_qkv_rope
from xinfer.ops.reference import mxfp8 as reference_mx
from xinfer.ops.reference.gemm import rope_qk_heads

PARITY_ROWS = (1, 3, 17, 64, 257)


@pytest.fixture
def npu950():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("no NPU available")
    if "950" not in str(torch.npu.get_device_name(0)):
        pytest.skip("requires Ascend 950")
    return "npu:0"


def _expected_bf16_from_y(y, bias, cos, sin, num_heads, head_dim):
    yb = y if bias is None else y + bias.float().reshape(1, -1)
    packed = rope_qk_heads(yb, cos, sin, num_heads, head_dim).to(torch.bfloat16)
    return packed.view(y.shape[0], 3, num_heads, head_dim)


def _rel_l2(got, expected):
    return ((got.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12)).item()


def _ref_mxfp8_split(x_pair, weight_pair, bias, cos, sin, num_heads, head_dim):
    rows = x_pair[0].shape[0]
    a_f = reference_mx.dequantize(x_pair[0], x_pair[1])
    w_f = reference_mx.dequantize(weight_pair[0], weight_pair[1])
    y = a_f @ w_f.t()
    if bias is not None:
        y = y + bias.float().reshape(1, -1)
    return rope_qk_heads(y, cos, sin, num_heads, head_dim).to(torch.bfloat16).view(rows, 3, num_heads, head_dim)


@pytest.mark.parametrize("num_heads", (1, 8, 12, 16, 32))
@pytest.mark.parametrize("head_dim", (64, 128, 80))
def test_kernel_launch_parity_general_shapes(npu950, num_heads, head_dim):
    torch.manual_seed(1234 + num_heads * 7 + head_dim)
    dev = npu950
    halves = (head_dim // 2, max(1, head_dim // 4), 5, 0)
    total_elems = 0
    matched_elems = 0
    for rot_half in halves:
        if 2 * rot_half > head_dim:
            continue
        for rows in PARITY_ROWS:
            for has_bias in (1, 0):
                y = torch.randn((rows, 3 * num_heads * head_dim), dtype=torch.float32, device=dev) * 2.0
                bias = torch.randn((3 * num_heads * head_dim,), dtype=torch.bfloat16, device=dev)
                angles = torch.randn((rows, rot_half), dtype=torch.float32, device=dev)
                cos = angles.cos().contiguous()
                sin = angles.sin().contiguous()
                out = torch.empty((3, rows, num_heads, head_dim), dtype=torch.bfloat16, device=dev)
                dummy_bias = bias if has_bias else torch.full_like(bias, float("nan"))
                launched = _aot.launch(
                    "qkv_rope_split_bf16",
                    (out.view(-1), y.view(-1), dummy_bias.view(-1), cos.view(-1), sin.view(-1)),
                    (rows, num_heads, head_dim, rot_half, has_bias),
                )
                assert launched, "qkv_rope_split_bf16 AOT entry must be present in the built library"
                expected = _expected_bf16_from_y(
                    y, dummy_bias if has_bias else None, cos, sin, num_heads, head_dim
                ).permute(1, 0, 2, 3).contiguous()
                same = out.view(torch.int16) == expected.view(torch.int16)
                matched_elems += int(same.sum().item())
                total_elems += out.numel()
                assert torch.equal(out, expected), (
                    f"kernel mismatch H={num_heads} D={head_dim} rh={rot_half} rows={rows} has_bias={has_bias}: "
                    f"byte_match={same.float().mean().item():.6f}"
                )
                views = out.unbind(0)
                assert all(v.shape == (rows, num_heads, head_dim) and v.is_contiguous() for v in views)
    assert total_elems > 0
    assert matched_elems == total_elems


@pytest.mark.parametrize("head_dim", (48, 50, 128))
@pytest.mark.parametrize("num_heads", (3, 24, 32))
def test_kernel_extra_widths_and_rot_half_zero(npu950, num_heads, head_dim):
    dev = npu950
    torch.manual_seed(num_heads + head_dim)
    for rot_half in (0, max(0, head_dim // 4), head_dim // 2):
        rows = 11
        y = torch.randn((rows, 3 * num_heads * head_dim), dtype=torch.float32, device=dev)
        angles = torch.randn((rows, rot_half), dtype=torch.float32, device=dev)
        cos, sin = angles.cos().contiguous(), angles.sin().contiguous()
        out = torch.empty((3 * rows * num_heads * head_dim,), dtype=torch.bfloat16, device=dev)
        bias_dummy = torch.empty((3 * num_heads * head_dim,), dtype=torch.bfloat16, device=dev)
        assert _aot.launch(
            "qkv_rope_split_bf16",
            (out, y.view(-1), bias_dummy, cos.view(-1), sin.view(-1)),
            (rows, num_heads, head_dim, rot_half, 0),
        )
        expected = _expected_bf16_from_y(y, None, cos, sin, num_heads, head_dim).permute(1, 0, 2, 3).reshape(-1)
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("num_heads,head_dim", ((8, 64), (16, 64), (32, 64), (8, 128), (16, 128), (32, 128)))
@pytest.mark.parametrize("rows", (1, 3, 127, 416))
@pytest.mark.parametrize("use_bias,partial", ((True, False), (False, False), (True, True), (False, True)))
def test_wrapper_qkv_rope_split_mxfp8(npu950, num_heads, head_dim, rows, use_bias, partial):
    dev = npu950
    torch.manual_seed(42 + rows + num_heads + head_dim + int(use_bias))
    k = 256
    x = torch.randn((rows, k), dtype=torch.bfloat16, device=dev)
    w = torch.randn((3 * num_heads * head_dim, k), dtype=torch.bfloat16, device=dev) * 0.05
    x_pair = _mxfp8.quantize(x)
    weight_pair = _mxfp8.quantize(w)
    bias = torch.randn((3 * num_heads * head_dim,), dtype=torch.bfloat16, device=dev) * 0.1 if use_bias else None
    rh = head_dim // 4 if partial else head_dim // 2
    angles = torch.randn((rows, rh), dtype=torch.float32, device=dev)
    cos, sin = angles.cos(), angles.sin()

    trip = mxfp8_qkv_rope.qkv_rope_split(x_pair, weight_pair, bias, cos, sin, num_heads, head_dim)
    assert isinstance(trip, tuple) and len(trip) == 3
    q, k_out, v = trip
    for t in (q, k_out, v):
        assert t.shape == (rows, num_heads, head_dim)
        assert t.dtype == torch.bfloat16
        assert t.is_contiguous()
        assert t.device.type == "npu"

    ref_packed = _ref_mxfp8_split(x_pair, weight_pair, bias, cos, sin, num_heads, head_dim)
    ref_qkv = ref_packed.unbind(1)
    for got, exp in zip(trip, ref_qkv):
        assert _rel_l2(got, exp) < 3e-3
        assert torch.allclose(got.float(), exp.float(), rtol=2e-2, atol=2e-2)


def test_wrapper_uses_fused_kernel_for_general_shapes(npu950, monkeypatch):
    dev = npu950
    calls = []
    orig_launch = _aot.launch

    def spy_launch(name, tensors, scalars):
        calls.append((name, scalars))
        return orig_launch(name, tensors, scalars)

    monkeypatch.setattr(mxfp8_qkv_rope._aot, "launch", spy_launch)
    for num_heads, head_dim, rows, rh in (
        (8, 64, 301, 32),
        (16, 128, 301, 64),
        (16, 64, 3, 5),
        (12, 64, 33, 16),
    ):
        k = 256
        x = torch.randn((rows, k), dtype=torch.bfloat16, device=dev)
        w = torch.randn((3 * num_heads * head_dim, k), dtype=torch.bfloat16, device=dev)
        bias = torch.randn((3 * num_heads * head_dim,), dtype=torch.bfloat16, device=dev)
        angles = torch.randn((rows, rh), dtype=torch.float32, device=dev)
        x_pair = _mxfp8.quantize(x)
        weight_pair = _mxfp8.quantize(w)
        bias = torch.randn((3 * num_heads * head_dim,), dtype=torch.bfloat16, device=dev)
        angles = torch.randn((rows, rh), dtype=torch.float32, device=dev)
        cos, sin = angles.cos(), angles.sin()
        trip = mxfp8_qkv_rope.qkv_rope_split(x_pair, weight_pair, bias, cos, sin, num_heads, head_dim)
        assert isinstance(trip, tuple) and len(trip) == 3
        ref = _ref_mxfp8_split(x_pair, weight_pair, bias, cos, sin, num_heads, head_dim).unbind(1)
        for got, exp in zip(trip, ref):
            assert _rel_l2(got, exp) < 3e-3
    fused_calls = [c for c in calls if c[0] == "qkv_rope_split_bf16"]
    assert len(fused_calls) == 4, f"expected 4 fused launches, got {fused_calls}"


@pytest.mark.parametrize("num_heads,head_dim", ((16, 64), (8, 128)))
def test_wrapper_npugraph_capture_replay(npu950, num_heads, head_dim):
    dev = npu950
    torch.manual_seed(7 + num_heads)
    rows, k = 65, 256
    x = torch.randn((rows, k), dtype=torch.bfloat16, device=dev)
    w = torch.randn((3 * num_heads * head_dim, k), dtype=torch.bfloat16, device=dev) * 0.05
    x_pair = _mxfp8.quantize(x)
    weight_pair = _mxfp8.quantize(w)
    bias = torch.randn((3 * num_heads * head_dim,), dtype=torch.bfloat16, device=dev) * 0.1
    angles = torch.randn((rows, head_dim // 2), dtype=torch.float32, device=dev)
    cos, sin = angles.cos().contiguous(), angles.sin().contiguous()

    for b in (bias, None):
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            for _ in range(5):
                mxfp8_qkv_rope.qkv_rope_split(x_pair, weight_pair, b, cos, sin, num_heads, head_dim)
        torch.npu.current_stream().wait_stream(stream)
        torch.npu.synchronize()

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured = mxfp8_qkv_rope.qkv_rope_split(x_pair, weight_pair, b, cos, sin, num_heads, head_dim)
        graph.replay()
        torch.npu.synchronize()

        eager = mxfp8_qkv_rope.qkv_rope_split(x_pair, weight_pair, b, cos, sin, num_heads, head_dim)
        for c_t, e_t in zip(captured, eager):
            assert torch.equal(c_t, e_t)

        angles_new = torch.randn((rows, head_dim // 2), dtype=torch.float32, device=dev)
        cos.copy_(angles_new.cos())
        sin.copy_(angles_new.sin())
        graph.replay()
        torch.npu.synchronize()
        eager2 = mxfp8_qkv_rope.qkv_rope_split(x_pair, weight_pair, b, cos, sin, num_heads, head_dim)
        for c_t, e_t in zip(captured, eager2):
            assert torch.equal(c_t, e_t)


def test_wrapper_forced_aot_fallback_on_npu(npu950, monkeypatch):
    dev = npu950
    monkeypatch.setattr(mxfp8_qkv_rope._aot, "launch", lambda *args, **kwargs: False)
    torch.manual_seed(99)
    for num_heads, head_dim, rows, bias_flag in ((8, 64, 13, True), (16, 64, 5, False), (16, 128, 33, True)):
        k = 256
        x = torch.randn((rows, k), dtype=torch.bfloat16, device=dev)
        w = torch.randn((3 * num_heads * head_dim, k), dtype=torch.bfloat16, device=dev) * 0.05
        x_pair = _mxfp8.quantize(x)
        weight_pair = _mxfp8.quantize(w)
        bias = torch.randn((3 * num_heads * head_dim,), dtype=torch.bfloat16, device=dev) if bias_flag else None
        angles = torch.randn((rows, head_dim // 2), dtype=torch.float32, device=dev)
        cos, sin = angles.cos(), angles.sin()
        trip = mxfp8_qkv_rope.qkv_rope_split(x_pair, weight_pair, bias, cos, sin, num_heads, head_dim)
        assert isinstance(trip, tuple) and len(trip) == 3
        assert all(t.is_contiguous() and t.shape == (rows, num_heads, head_dim) for t in trip)
        ref = _ref_mxfp8_split(x_pair, weight_pair, bias, cos, sin, num_heads, head_dim).unbind(1)
        for got, exp in zip(trip, ref):
            assert torch.allclose(got.float(), exp.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("num_heads,head_dim", ((8, 64), (4, 128)))
@pytest.mark.parametrize("bias_flag", (True, False))
@pytest.mark.parametrize("partial", (True, False))
def test_cpu_safe_wrapper_fallback(monkeypatch, num_heads, head_dim, bias_flag, partial):
    rows, k = 19, 128
    torch.manual_seed(num_heads + head_dim + int(bias_flag) + int(partial))
    x = torch.randn((rows, k), dtype=torch.bfloat16)
    w = torch.randn((3 * num_heads * head_dim, k), dtype=torch.bfloat16) * 0.1
    x_pair = reference_mx.quantize(x)
    weight_pair = reference_mx.quantize(w)
    bias = torch.randn((3 * num_heads * head_dim,), dtype=torch.bfloat16) if bias_flag else None
    rh = head_dim // 4 if partial else head_dim // 2
    angles = torch.randn((rows, rh), dtype=torch.float32)
    cos, sin = angles.cos(), angles.sin()

    monkeypatch.setattr(_mxfp8, "_unpack_swizzle", lambda s, r, c: s)

    def fake_mx_matmul(a_q, a_mx, w_q, w_s, b=None, *, output_dtype=torch.bfloat16):
        y = reference_mx.dequantize(a_q, a_mx) @ reference_mx.dequantize(w_q, w_s).t()
        if b is not None:
            y = y + b.float().reshape(1, -1)
        return y.to(output_dtype)

    launches = []

    def fake_launch(name, tensors, scalars):
        launches.append(name)
        return False

    monkeypatch.setattr(_mxfp8, "_mx_matmul", fake_mx_matmul)
    monkeypatch.setattr(mxfp8_qkv_rope._aot, "launch", fake_launch)

    trip = mxfp8_qkv_rope.qkv_rope_split(x_pair, weight_pair, bias, cos, sin, num_heads, head_dim)
    assert isinstance(trip, tuple) and len(trip) == 3
    assert launches == [], "CPU tensors must not attempt the NPU AOT kernel launch"
    for t in trip:
        assert t.shape == (rows, num_heads, head_dim) and t.is_contiguous()

    y_ref = reference_mx.dequantize(*x_pair) @ reference_mx.dequantize(*weight_pair).t()
    if bias is not None:
        y_ref = y_ref + bias.float()
    expected = rope_qk_heads(y_ref, cos, sin, num_heads, head_dim).to(torch.bfloat16).view(rows, 3, num_heads, head_dim)
    for got, exp in zip(trip, expected.unbind(1)):
        assert torch.allclose(got.float(), exp.float(), rtol=1e-3, atol=1e-4)


def test_cpu_safe_zero_rows():
    x_pair = (torch.empty((0, 128), dtype=torch.bfloat16), torch.empty((1,), dtype=torch.uint8))
    trip = mxfp8_qkv_rope.qkv_rope_split(x_pair, None, None, torch.empty((0, 4)), torch.empty((0, 4)), 4, 8)
    assert isinstance(trip, tuple) and len(trip) == 3
    assert all(t.shape == (0, 4, 8) and t.dtype == torch.bfloat16 and t.is_contiguous() for t in trip)


@pytest.mark.parametrize("num_heads,head_dim,partial", ((8, 64, False), (4, 128, True), (16, 64, True)))
@pytest.mark.parametrize("bias_flag", (True, False))
def test_cpu_fallback_pure_torch_without_matmul_mock(num_heads, head_dim, partial, bias_flag):
    """CPU callers must never touch _mx_matmul / _native.capturing even without mocking them."""
    rows, k = 11, 128
    gen = torch.Generator().manual_seed(num_heads * 100 + head_dim + int(bias_flag))
    x = torch.randn((rows, k), generator=gen).bfloat16()
    w = (torch.randn((3 * num_heads * head_dim, k), generator=gen) * 0.05).bfloat16()
    x_pair = reference_mx.quantize(x)
    weight_pair = reference_mx.quantize(w)
    bias = torch.randn((3 * num_heads * head_dim,), generator=gen).bfloat16() if bias_flag else None
    rh = head_dim // 4 if partial else head_dim // 2
    angles = torch.randn((rows, rh), generator=gen).float()
    cos, sin = angles.cos(), angles.sin()

    trip = mxfp8_qkv_rope.qkv_rope_split(x_pair, weight_pair, bias, cos, sin, num_heads, head_dim)
    assert isinstance(trip, tuple) and len(trip) == 3
    assert all(t.shape == (rows, num_heads, head_dim) and t.is_contiguous() for t in trip)

    y_ref = reference_mx.dequantize(*x_pair) @ reference_mx.dequantize(*weight_pair).t()
    if bias is not None:
        y_ref = y_ref + bias.float()
    expected = rope_qk_heads(y_ref, cos, sin, num_heads, head_dim).to(torch.bfloat16)
    for got, exp in zip(trip, expected.view(rows, 3, num_heads, head_dim).unbind(1)):
        assert torch.allclose(got.float(), exp.reshape(rows, num_heads, head_dim).float(), rtol=1e-3, atol=1e-4)
