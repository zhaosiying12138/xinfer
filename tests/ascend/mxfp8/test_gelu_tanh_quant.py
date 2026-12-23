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


@pytest.mark.parametrize("k", (32, 96, 160, 384, 1152, 2048, 4096))
def test_gelu_tanh_kernel_parity(npu950, k):
    gen = torch.Generator().manual_seed(500 + k)
    q_rates = []
    for rows in (1, 3, 33, 416):
        y_cpu = torch.randn(rows, k, generator=gen) * 3.0
        y_npu = y_cpu.to(npu950)
        act_npu = F.gelu(y_npu, approximate="tanh")
        ref_q, ref_s = reference.quantize_values(act_npu)
        ref_q, ref_s = ref_q.cpu(), ref_s.cpu()
        q = torch.full((rows * k,), 0xA5, dtype=torch.uint8, device=npu950)
        s_words = torch.full((rows * (k // 32),), -559038737, dtype=torch.int32, device=npu950)
        ok = mx._launch("gelu_tanh_mx_quant", (q, s_words.view(torch.uint32), y_npu), (rows, k, k))
        assert ok, "gelu_tanh_mx_quant kernel did not launch"
        sc_pub, tail = _raw_words_to_public(s_words, rows, k)
        assert torch.equal(sc_pub, ref_s), f"gelu scales mismatch k={k} rows={rows}"
        assert bool((tail == -559038737).all()), f"gelu OOB scale write k={k}"
        q_got = q.view(rows, k)
        q_rates.append((q_got.cpu() == ref_q.view(torch.uint8)).float().mean().item())
        got_dq = reference.dequantize(q_got.cpu().view(torch.float8_e4m3fn), sc_pub)
        ref_dq = reference.dequantize(ref_q, ref_s)
        torch.testing.assert_close(got_dq, ref_dq, atol=0.1, rtol=0.1)
    print(f"gelu_tanh kernel k={k}: min_q_byte_match={min(q_rates):.7f}")
    assert min(q_rates) > 0.9999

    # Strided FP32 input ldx > k on a non-1024-multiple width.
    rows, ldx = 5, k + 32
    yflat = torch.full((rows * ldx,), 5000.0, device=npu950, dtype=torch.float32)
    ysmall = torch.randn(rows, k, generator=gen)
    yflat.view(rows, ldx)[:, :k] = ysmall.to(npu950)
    q = torch.zeros(rows * k, dtype=torch.uint8, device=npu950)
    s_words = torch.full((rows * (k // 32),), -559038737, dtype=torch.int32, device=npu950)
    assert mx._launch("gelu_tanh_mx_quant", (q, s_words.view(torch.uint32), yflat), (rows, k, ldx))
    ref_q, ref_s = reference.quantize_values(F.gelu(ysmall.to(npu950), approximate="tanh"))
    ref_q, ref_s = ref_q.cpu(), ref_s.cpu()
    sc_pub, tail = _raw_words_to_public(s_words, rows, k)
    assert torch.equal(sc_pub, ref_s)
    assert bool((tail == -559038737).all())
    torch.testing.assert_close(
        reference.dequantize(q.view(rows, k).cpu().view(torch.float8_e4m3fn), sc_pub),
        reference.dequantize(ref_q, ref_s),
        atol=0.1,
        rtol=0.1,
    )


@pytest.mark.parametrize("n", (160, 384, 1152))
def test_gemm_epilogue_gelu_tanh_npu(npu950, monkeypatch, n):
    gen = torch.Generator().manual_seed(600 + n)
    k_in = 384
    x = mx.quantize(torch.randn(13, k_in, generator=gen).bfloat16().to(npu950))
    w = mx.quantize(torch.randn(n, k_in, generator=gen).bfloat16().to(npu950))
    bias = torch.randn(n, generator=gen).float().to(npu950)

    called = []
    orig_launch = mx._launch

    def spy(name, tensors, scalars):
        called.append(name)
        return orig_launch(name, tensors, scalars)

    monkeypatch.setattr(mx, "_launch", spy)
    got = mx.gemm_epilogue(x, w, bias, activation="gelu_tanh", out_quant=True)
    assert "gelu_tanh_mx_quant" in called, f"gelu_tanh kernel not launched for n={n}: {called}"

    # Reference epilogue computed from dequantized operands on NPU (pure torch).
    from xinfer.ops.reference.gemm import ACTIVATIONS

    a_dq = reference.dequantize(x[0].cpu(), x[1].cpu())
    w_dq = reference.dequantize(w[0].cpu(), w[1].cpu())
    y_ref = ACTIVATIONS["gelu_tanh"](a_dq @ w_dq.t() + bias.cpu().float())
    ref_q, ref_s = reference.quantize_values(y_ref)
    got_dq = reference.dequantize(got[0].cpu(), got[1].cpu())
    ref_dq = reference.dequantize(ref_q, ref_s)
    torch.testing.assert_close(got_dq, ref_dq, atol=0.1, rtol=0.1)


@pytest.mark.parametrize("n", (128, 160))
def test_gemm_epilogue_gelu_tanh_cpu_fake_npu_byte_exact(fake_npu, n):
    generator = torch.Generator().manual_seed(17)
    x = mx.quantize(torch.randn(8, 128, generator=generator).bfloat16())
    w = mx.quantize(torch.randn(n, 128, generator=generator).bfloat16())
    bias = torch.randn(n, generator=generator)
    got = mx.gemm_epilogue(x, w, bias, activation="gelu_tanh", out_quant=True)
    _assert_pair(got, reference.gemm_epilogue(x, w, bias, activation="gelu_tanh", out_quant=True))
