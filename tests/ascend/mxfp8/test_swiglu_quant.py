from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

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


def _raw_words_to_public(s_words_i32: torch.Tensor, rows: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    ng = (k + 127) // 128
    flat = s_words_i32.cpu().reshape(-1)
    raw_bytes = flat[: rows * ng].view(torch.uint8).view(rows, ng * 4)
    tail = flat[rows * ng:]
    public = torch.zeros(scale_elements(rows, k), dtype=torch.uint8)
    public[scale_offsets(rows, k).reshape(-1)] = raw_bytes.reshape(-1)
    return public, tail


@pytest.mark.parametrize("half_k", (32, 96, 160, 384, 512, 1152, 2048, 4096))
def test_swiglu_kernel_byte_exact_on_exact_fp32_inputs(npu950, half_k):
    gen = torch.Generator().manual_seed(300 + half_k)
    for rows in (1, 3, 17, 128, 416):
        gu = torch.randn(rows, 2 * half_k, generator=gen) * 4.0
        gu_npu = gu.to(npu950)
        g_npu, u_npu = gu_npu[:, :half_k].contiguous(), gu_npu[:, half_k:].contiguous()
        # Kernel computes silu on NPU; reference.quantize_values on NPU quantizes the same FP32 silu values.
        val_npu = F.silu(g_npu) * u_npu
        ref_q, ref_s = reference.quantize_values(val_npu)
        ref_q, ref_s = ref_q.cpu(), ref_s.cpu()
        ref_dq_cpu = reference.dequantize(ref_q, ref_s)
        q = torch.full((rows * half_k,), 0xA5, dtype=torch.uint8, device=npu950)
        s_words = torch.full((rows * (half_k // 32),), -559038737, dtype=torch.int32, device=npu950)
        ok = mx._launch(
            "swiglu_mx_quant",
            (q, s_words.view(torch.uint32), gu_npu),
            (rows, half_k, 2 * half_k),
        )
        assert ok, "swiglu_mx_quant kernel did not launch"
        sc_pub, tail = _raw_words_to_public(s_words, rows, half_k)
        assert torch.equal(sc_pub, ref_s), f"scales mismatch half_k={half_k} rows={rows}"
        q_got = q.view(rows, half_k).cpu()
        q_match = (q_got == ref_q.view(torch.uint8)).float().mean().item()
        assert q_match == 1.0, f"q byte match {q_match} < 1.0 for half_k={half_k} rows={rows}"
        assert bool((tail == -559038737).all()), f"OOB scale write half_k={half_k} rows={rows}"
        torch.testing.assert_close(
            reference.dequantize(q_got.view(torch.float8_e4m3fn), sc_pub), ref_dq_cpu, atol=0.1, rtol=0.1
        )

    # Strided gu with ldg > 2*half_k on a partial-group width.
    rows, half_k, ldg = 7, 96, 2 * 96 + 32
    gu_flat = torch.full((rows * ldg,), 999.0, device=npu950, dtype=torch.float32)
    gu_cpu = torch.randn(rows, 2 * half_k, generator=gen) * 3.0
    gu_flat.view(rows, ldg)[:, : 2 * half_k] = gu_cpu.to(npu950)
    q = torch.zeros(rows * half_k, dtype=torch.uint8, device=npu950)
    s_words = torch.full((rows * (half_k // 32),), -559038737, dtype=torch.int32, device=npu950)
    assert mx._launch("swiglu_mx_quant", (q, s_words.view(torch.uint32), gu_flat), (rows, half_k, ldg))
    ref_q, ref_s = reference.quantize_values(
        (F.silu(gu_cpu[:, :half_k].to(npu950)) * gu_cpu[:, half_k:].to(npu950))
    )
    ref_q, ref_s = ref_q.cpu(), ref_s.cpu()
    sc_pub, tail = _raw_words_to_public(s_words, rows, half_k)
    assert torch.equal(q.view(rows, half_k).cpu(), ref_q.view(torch.uint8))
    assert torch.equal(sc_pub, ref_s)
    assert bool((tail == -559038737).all())


@pytest.mark.parametrize("half_k", (32, 96, 160, 384, 512, 1152, 2048, 4096))
@pytest.mark.parametrize("rows", (1, 17, 128, 416))
def test_gemm_glu_quantize_npu_matches_reference(npu950, half_k, rows):
    gen = torch.Generator().manual_seed(900 + half_k + rows)
    k_in = 384  # non-1024 GEMM input width
    x_cpu = torch.randn(rows, k_in, generator=gen).bfloat16()
    w_cpu = torch.randn(2 * half_k, k_in, generator=gen).bfloat16()
    x_ref = reference.quantize(x_cpu)
    w_ref = reference.quantize(w_cpu)

    # Pass plain swizzled uint8 scales to _mxfp8 (or _AscendMxScale via mx.quantize on NPU).
    x_npu = mx.quantize(x_cpu.to(npu950))
    w_npu = mx.quantize(w_cpu.to(npu950))
    got_q, got_s = mx.gemm_glu_quantize(x_npu, w_npu)
    ref_q, ref_s = reference.gemm_glu_quantize(x_ref, w_ref)
    got_dq = reference.dequantize(got_q.cpu(), got_s.cpu())
    ref_dq = reference.dequantize(ref_q, ref_s)
    # Adjacent E4M3 values differ by up to 12.5% relative; CANN MX matmul FP32 accumulation order can flip
    # a tiny fraction (<0.1%) of borderline roundings relative to a CPU FP32 matmul.
    torch.testing.assert_close(got_dq, ref_dq, atol=0.2, rtol=0.15)

    q_rate_mm = (got_q.cpu().view(torch.uint8) == ref_q.view(torch.uint8)).float().mean().item()
    s_rate_mm = (got_s.cpu() == ref_s).float().mean().item()
    assert q_rate_mm >= 0.999 and s_rate_mm >= 0.999

    # Also check against NPU reference on the same quantized operands.
    x_ref_npu = (x_ref[0].to(npu950), x_ref[1].to(npu950))
    w_ref_npu = (w_ref[0].to(npu950), w_ref[1].to(npu950))
    ref_q2, ref_s2 = reference.gemm_glu_quantize(x_ref_npu, w_ref_npu)
    q_rate = (got_q.cpu().view(torch.uint8) == ref_q2.view(torch.uint8)).float().mean().item()
    s_rate = (got_s.cpu() == ref_s2).float().mean().item()
    assert q_rate >= 0.999 and s_rate >= 0.999
    print(f"gemm_glu half_k={half_k} rows={rows}: q_byte_match={q_rate:.5f} s_byte_match={s_rate:.5f}")


@pytest.mark.parametrize("half_k", (96, 384))
def test_gemm_glu_launches_kernel_on_non_1024_half(npu950, monkeypatch, half_k):
    called = []
    orig_launch = mx._launch

    def spy(name, tensors, scalars):
        called.append(name)
        return orig_launch(name, tensors, scalars)

    monkeypatch.setattr(mx, "_launch", spy)
    x = mx.quantize(torch.randn(9, 128, device=npu950).bfloat16())
    w = mx.quantize(torch.randn(2 * half_k, 128, device=npu950).bfloat16())
    mx.gemm_glu_quantize(x, w)
    assert "swiglu_mx_quant" in called, f"swiglu kernel not launched for half={half_k}: {called}"


def test_gemm_glu_quantize_npu_k128_kevin_tolerance(npu950):
    # Kevin's exact atol=0.1, rtol=0.1 criterion on K=128 GEMM input.
    gen = torch.Generator().manual_seed(123)
    x_ref = reference.quantize(torch.randn(8, 128, generator=gen).bfloat16())
    w_ref = reference.quantize(torch.randn(256, 128, generator=gen).bfloat16())
    got_q, got_s = mx.gemm_glu_quantize(
        (x_ref[0].to(npu950), x_ref[1].to(npu950)), (w_ref[0].to(npu950), w_ref[1].to(npu950))
    )
    ref_q, ref_s = reference.gemm_glu_quantize(x_ref, w_ref)
    torch.testing.assert_close(
        reference.dequantize(got_q.cpu(), got_s.cpu()), reference.dequantize(ref_q, ref_s), atol=0.1, rtol=0.1
    )


@pytest.mark.parametrize("k", (128, 160))
def test_gemm_glu_cpu_fake_npu_byte_exact(fake_npu, k):
    generator = torch.Generator().manual_seed(17)
    x = mx.quantize(torch.randn(8, k, generator=generator).bfloat16())
    w = mx.quantize(torch.randn(256, k, generator=generator).bfloat16())
    _assert_pair(mx.gemm_glu_quantize(x, w), reference.gemm_glu_quantize(x, w))
