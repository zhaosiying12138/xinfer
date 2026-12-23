from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from xinfer.ops.backends.ascend.mxfp8 import ops as mx
from xinfer.ops.backends.ascend.mxfp8 import scales as mx_scales
from xinfer.ops.backends.ascend import _native
from xinfer.ops.layout.mxfp8 import BLOCK, scale_elements, scale_offsets
from xinfer.ops.reference import mxfp8 as reference


@pytest.fixture
def npu950():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("no NPU available")
    if "950" not in str(torch.npu.get_device_name(0)):
        pytest.skip("requires Ascend 950")
    return "npu:0"


@pytest.fixture
def fake_npu(monkeypatch):
    monkeypatch.setattr(_native, "_derived", {})
    monkeypatch.setattr(_native, "capturing", lambda device: False)

    def quant(x, *, block_size, **kwargs):
        assert block_size == BLOCK
        q, s = reference.quantize(x, share_scale_128=False)
        return q, mx_scales._unpack_swizzle(s, *x.shape)

    def matmul(x, w, scales, *, pertoken_scale, bias, output_dtype, **kwargs):
        a = reference.dequantize(x, mx_scales._pack_swizzle(pertoken_scale, *x.shape))
        b = reference.dequantize(w.t(), mx_scales._pack_swizzle(scales.transpose(0, 1).contiguous(), *w.t().shape))
        y = a @ b.t()
        return (y if bias is None else y + bias).to(output_dtype)

    monkeypatch.setattr(mx, "torch_npu", SimpleNamespace(npu_dynamic_mx_quant=quant, npu_quant_matmul=matmul))


def _assert_pair(got, expected):
    assert torch.equal(got[0].view(torch.uint8), expected[0].view(torch.uint8))
    assert torch.equal(got[1], expected[1])


def _raw_scales_to_public(s_words_i32: torch.Tensor, rows: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build public swizzled uint8 scales from dense uint32 words (rows*n_groups) and return (public, tail_words)."""
    ng = (k + 127) // 128
    flat = s_words_i32.cpu().reshape(-1)
    words = flat[: rows * ng]
    tail = flat[rows * ng:]
    raw_bytes = words.view(torch.uint8).view(rows, ng, 4)
    # All four bytes of each scale word must be the same E8M0 byte.
    assert torch.equal(raw_bytes[:, :, 0], raw_bytes[:, :, 3])
    public = torch.zeros(scale_elements(rows, k), dtype=torch.uint8)
    # scale_offsets covers padded_blocks = ng*4 columns per row (4 slots per 128-group).
    all_cols = raw_bytes.view(rows, ng * 4)[:, : (ng * 4)]
    offsets = scale_offsets(rows, k)  # [rows, padded_blocks] with padded_blocks == ng*4
    public[offsets.reshape(-1)] = all_cols.reshape(-1)
    return public, tail


@pytest.mark.parametrize("k", (32, 64, 96, 128, 160, 192, 256, 384, 640, 768, 1152, 2048, 4096, 9216))
def test_quantize_npu_general_shapes_byte_exact(npu950, k):
    gen = torch.Generator().manual_seed(1000 + k)
    for rows in (1, 3, 7, 33, 137, 416):
        col_scale = torch.exp2(torch.rand(k, generator=gen) * 12.0 - 6.0)
        x_cpu = (torch.randn(rows, k, generator=gen).to(torch.bfloat16).float() * col_scale).bfloat16()
        ref_q, ref_s = reference.quantize(x_cpu, share_scale_128=True)
        got_q, got_s = mx.quantize(x_cpu.to(npu950))
        assert torch.equal(got_q.view(torch.uint8).cpu(), ref_q.view(torch.uint8)), f"q mismatch k={k} rows={rows}"
        assert torch.equal(got_s.cpu(), ref_s), f"scales mismatch k={k} rows={rows}"

    # Large row count beyond 2048 plus sentinel-guarded direct kernel launch for OOB scale checks.
    rows = 3000 if k == 128 else 9
    x_cpu = torch.randn(rows, k, generator=gen).bfloat16()
    ref_q, ref_s = reference.quantize(x_cpu)
    got_q, got_s = mx.quantize(x_cpu.to(npu950))
    assert torch.equal(got_q.view(torch.uint8).cpu(), ref_q.view(torch.uint8))
    assert torch.equal(got_s.cpu(), ref_s)

    q_raw = torch.full((rows * k,), 0xA5, dtype=torch.uint8, device=npu950)
    s_words = torch.full((rows * (k // 32),), -559038737, dtype=torch.int32, device=npu950)
    ok = mx._launch("mx_quant", (q_raw, s_words.view(torch.uint32), x_cpu.to(npu950)), (rows, k, k))
    assert ok, "mx_quant kernel did not launch"
    sc_pub, tail = _raw_scales_to_public(s_words, rows, k)
    assert torch.equal(q_raw.view(rows, k).cpu(), ref_q.view(torch.uint8))
    assert torch.equal(sc_pub, ref_s)
    assert bool((tail == -559038737).all()), f"scale words beyond rows*n_groups clobbered for k={k}"


def test_quantize_npu_fp32_shared_and_noncontiguous(npu950):
    gen = torch.Generator().manual_seed(77)
    for k in (32, 96, 160, 384, 1152):
        for rows in (1, 5, 33):
            xf = torch.randn(rows, k, generator=gen) * 3.0
            ref_q, ref_s = reference.quantize_values(xf)
            got_q, got_s = mx._shared_quantize(xf.to(npu950))
            assert torch.equal(got_q.view(torch.uint8).cpu(), ref_q.view(torch.uint8))
            assert torch.equal(got_s.cpu(), ref_s)

            # Non-contiguous BF16 view (column stride 2) through public quantize (.contiguous() inside).
            xb = torch.randn(rows, 2 * k, generator=gen).bfloat16()
            xnc = xb[:, ::2]
            assert not xnc.is_contiguous()
            nq, ns = mx.quantize(xnc.to(npu950))
            rq, rs = reference.quantize(xnc.contiguous())
            assert torch.equal(nq.view(torch.uint8).cpu(), rq.view(torch.uint8))
            assert torch.equal(ns.cpu(), rs)

    # Direct FP32 kernel on padded row stride ldx > k with poisoned stride gap.
    rows, k, ldx = 33, 160, 224
    xflat = torch.full((rows * ldx,), 60000.0, device=npu950, dtype=torch.float32)
    vals = torch.randn(rows, k, generator=gen) * 4.0
    xflat.view(rows, ldx)[:, :k] = vals.to(npu950)
    q_raw = torch.full((rows * k,), 0xA5, dtype=torch.uint8, device=npu950)
    s_words = torch.full((rows * (k // 32),), -559038737, dtype=torch.int32, device=npu950)
    assert mx._launch("mx_quant_fp32", (q_raw, s_words.view(torch.uint32), xflat), (rows, k, ldx))
    ref_q, ref_s = reference.quantize_values(vals)
    sc_pub, tail = _raw_scales_to_public(s_words, rows, k)
    assert torch.equal(q_raw.view(rows, k).cpu(), ref_q.view(torch.uint8))
    assert torch.equal(sc_pub, ref_s)
    assert bool((tail == -559038737).all())


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32))
@pytest.mark.parametrize("k", (160, 384, 1152))
def test_shared_quantize_launches_kernel_on_general_k(npu950, monkeypatch, dtype, k):
    called = []
    orig_launch = mx._launch

    def spy(name, tensors, scalars):
        called.append(name)
        return orig_launch(name, tensors, scalars)

    monkeypatch.setattr(mx, "_launch", spy)
    x = (torch.randn(17, k, device=npu950) * 2.0).to(dtype)
    mx._shared_quantize(x)
    if dtype == torch.bfloat16:
        mx.quantize(x)
    expected = "mx_quant" if dtype == torch.bfloat16 else "mx_quant_fp32"
    assert called and all(name == expected for name in called), f"fallback used for k={k}: {called}"


def test_mxfp8_quantize_preserves_nan_and_shared_tail_inf(npu950):
    # NaN preservation (1x128 group containing the NaN keeps NaN byte and e=255 scale).
    x_nan = torch.randn(4, 256, generator=torch.Generator().manual_seed(20261222)).bfloat16()
    x_nan[1, 130] = float("nan")
    ref_q, ref_s = reference.quantize(x_nan, share_scale_128=True)
    got_q, got_s = mx.quantize(x_nan.to(npu950), share_scale_128=True)
    assert torch.equal(got_q.view(torch.uint8).cpu(), ref_q.view(torch.uint8))
    assert torch.equal(got_s.cpu(), ref_s)

    # C2 shared-tail Inf test: reference computed on CPU (where ldexp keeps 2^-128 subnormal).
    gen = torch.Generator().manual_seed(43)
    x = torch.randn(3, 160, generator=gen).bfloat16()
    x[1, 0] = float("inf")
    x[1, 65] = float("-inf")
    q, scales = mx.quantize(x.to(npu950), share_scale_128=True)
    ref_q, ref_scales = reference.quantize(x, share_scale_128=True)
    assert torch.equal(scales.cpu(), ref_scales)
    assert torch.equal(q.view(torch.uint8).cpu(), ref_q.view(torch.uint8))


@pytest.mark.parametrize("k", (128, 160, 192, 416))
@pytest.mark.parametrize("share", (True, False))
def test_quantize_cpu_fake_npu_byte_exact(fake_npu, k, share):
    x = torch.randn(5, k, generator=torch.Generator().manual_seed(k)) * 3.0
    x = x.bfloat16()
    x[:, 32:64] = 1024.0
    got = mx.quantize(x, share_scale_128=share)
    _assert_pair(got, reference.quantize(x, share_scale_128=share))


@pytest.mark.parametrize("k", (128, 160, 192, 416))
def test_shared_quantize_cpu_fp32_fallback_matches_reference(k):
    xf = torch.randn(7, k, generator=torch.Generator().manual_seed(k + 5)) * 5.0
    got = mx._shared_quantize(xf)
    ref = reference.quantize_values(xf)
    _assert_pair(got, ref)


def test_quantize_cpu_protocol_errors():
    with pytest.raises(ValueError):
        mx.quantize(torch.randn(4, 128))  # FP32 not allowed for public quantize
    with pytest.raises(ValueError):
        mx.quantize(torch.randn(4, 100).bfloat16())  # non-multiple of 32
    with pytest.raises(ValueError):
        mx._shared_quantize(torch.randn(4, 100))  # block-32 contract in _shared_quantize
