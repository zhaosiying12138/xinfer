from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from xinfer.ops.backends.ascend.mxfp8 import ops as mx
from xinfer.ops.backends.ascend.mxfp8 import scales as mx_scales
from xinfer.ops.backends.ascend import _native
from xinfer.ops.layout.mxfp8 import BLOCK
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


@pytest.mark.parametrize("rows", (1, 3, 33, 2048, 3000, 5000))
@pytest.mark.parametrize("k", (32, 96, 160, 384, 512, 1024, 2048))
def test_mask_mx_rows_kernel_exact_bytes(npu950, rows, k):
    gen = torch.Generator().manual_seed(rows * 31 + k)
    x = torch.randint(0, 256, (rows * k,), generator=gen).to(torch.uint8).to(npu950)
    # Inject FP8 NaN bit patterns (0x7F and 0xFF) and negative zero (0x80) on kept rows.
    x[::37] = 0x7F
    x[1::53] = 0xFF
    x[2::41] = 0x80
    m = torch.ones(rows, dtype=torch.float32, device=npu950)
    m[::3] = 0.0
    m[1::11] = 2.5  # any nonzero mask keeps exact bytes

    out = torch.full((rows * k,), 0xEE, dtype=torch.uint8, device=npu950)
    ok = mx._launch("mask_mx_rows", (out, x, m), (rows, k))
    assert ok, "mask_mx_rows kernel did not launch"
    exp = x.view(rows, k).clone()
    exp[m == 0.0] = 0
    assert torch.equal(out.cpu().view(rows, k), exp.cpu()), f"mask mismatch rows={rows} k={k}"


def test_mask_mx_rows_10000_rows_no_row_cap(npu950):
    rows, k = 10000, 96
    x = torch.randint(0, 256, (rows * k,), dtype=torch.uint8, device=npu950)
    m = (torch.arange(rows, device=npu950) % 5 != 0).to(torch.float32)
    out = torch.empty_like(x)
    assert mx._launch("mask_mx_rows", (out, x, m), (rows, k))
    exp = x.view(rows, k).clone()
    exp[m == 0.0] = 0
    assert torch.equal(out.cpu().view(rows, k), exp.cpu())


@pytest.mark.parametrize("mrows,k", ((33, 512), (33, 160), (65, 384), (3000, 96), (2048, 2048)))
@pytest.mark.parametrize("mask_kind", ("float", "bool"))
def test_gemm_epilogue_row_mask_npu_matches_reference(npu950, monkeypatch, mrows, k, mask_kind):
    gen = torch.Generator().manual_seed(mrows + k)
    x_cpu = torch.randn(mrows, k, generator=gen).bfloat16()
    n_out = 128
    w_cpu = torch.randn(n_out, k, generator=gen).bfloat16()
    x_pair = mx.quantize(x_cpu.to(npu950))
    w_pair = mx.quantize(w_cpu.to(npu950))
    x_ref = reference.quantize(x_cpu)
    w_ref = reference.quantize(w_cpu)

    if mask_kind == "bool":
        rm = torch.arange(mrows) % 3 != 0
    else:
        rm = (torch.arange(mrows, dtype=torch.float32) % 4 != 0).float()
    rm_npu = rm.to(npu950)

    called = []
    orig_launch = mx._launch

    def spy(name, tensors, scalars):
        called.append(name)
        return orig_launch(name, tensors, scalars)

    monkeypatch.setattr(mx, "_launch", spy)
    got = mx.gemm_epilogue(x_pair, w_pair, row_mask=rm_npu)
    assert "mask_mx_rows" in called, f"mask_mx_rows not launched for mrows={mrows} k={k}"
    ref = reference.gemm_epilogue(x_ref, w_ref, row_mask=rm)
    torch.testing.assert_close(got.cpu().float(), ref.float(), atol=0.2, rtol=0.02)

    # Rows with zero mask must contribute exactly like zeroed activation rows.
    x_z = x_cpu.clone()
    x_z[rm == 0] = 0
    xz_pair = mx.quantize(x_z.to(npu950))
    xz_out = mx.gemm_epilogue(xz_pair, w_pair)
    assert torch.equal(got.cpu(), xz_out.cpu())


@pytest.mark.parametrize("mask_kind", ("float", "bool"))
def test_gemm_epilogue_row_mask_cpu_fake_npu_exact(fake_npu, mask_kind):
    generator = torch.Generator().manual_seed(23)
    x = mx.quantize(torch.randn(33, 512, generator=generator).bfloat16())
    w = mx.quantize(torch.randn(96, 512, generator=generator).bfloat16())
    if mask_kind == "bool":
        rm = torch.arange(33) < 16
    else:
        rm = (torch.arange(33, dtype=torch.float32) % 2 == 0).float()
    got = mx.gemm_epilogue(x, w, row_mask=rm)
    expected = reference.gemm_epilogue(x, w, row_mask=rm)
    assert torch.equal(got, expected)


def test_mask_cpu_via_out_quant_epilogue_row_mask_float_and_bool(fake_npu):
    # Exercise row_mask with out_quant=True so CPU fallback feeds masked bytes into _shared_quantize.
    gen = torch.Generator().manual_seed(31)
    x = mx.quantize(torch.randn(8, 128, generator=gen).bfloat16())
    w = mx.quantize(torch.randn(192, 128, generator=gen).bfloat16())
    for rm in (torch.arange(8) < 4, (torch.arange(8) % 2 == 0).float()):
        got = mx.gemm_epilogue(x, w, row_mask=rm, out_quant=True)
        ref = reference.gemm_epilogue(x, w, row_mask=rm, out_quant=True)
        assert torch.equal(got[0].view(torch.uint8), ref[0].view(torch.uint8))
        assert torch.equal(got[1], ref[1])
