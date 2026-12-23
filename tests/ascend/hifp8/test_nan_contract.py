"""NaN and zero-amax contract tests for HiFloat8 reference, native AOT, and npu_quantize fallbacks."""

from __future__ import annotations

import pytest
import torch

from xinfer import ops
from xinfer.ops.backends.ascend import _aot, _native
from xinfer.ops.reference import hifloat8 as hf8_ref
from xinfer.platforms import resolve_platform


def _npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available() and _native.enabled()


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float((af - bf).norm().item() / bf.norm().clamp_min(1e-8).item())


def test_reference_nan_and_zero_contract_cpu():
    vals = [float("nan"), float("inf"), float("-inf"), -0.0, 32768.0, 1.0, -2.0, 0.5]
    x = torch.tensor(vals + [0.25] * 8, dtype=torch.float32).reshape(1, 16)
    q, s = hf8_ref.quantize(x, scale=1.0, per_tensor=True)
    assert float(s.item()) == 1.0
    assert int(q[0, 0].item()) == 0x80
    assert int(q[0, 1].item()) == 0x6E
    assert int(q[0, 2].item()) == 0xEE
    assert int(q[0, 3].item()) == 0x00
    assert int(q[0, 4].item()) == 0x6E
    dq = hf8_ref.dequantize(q, s)
    assert torch.isnan(dq[0, 0]).all()
    assert float(dq[0, 1].item()) == 32768.0 and float(dq[0, 2].item()) == -32768.0

    zq, zs = hf8_ref.quantize(torch.zeros((3, 16)), per_tensor=True)
    assert torch.all(zs == 0.0)
    assert torch.all(hf8_ref.dequantize(zq, zs) == 0.0)

    dyn = torch.tensor([[float("nan"), 1.0, -3.0, 2.0] * 4, [0.5, -1.0, 2.0, 4.0] * 4])
    qd, sd = hf8_ref.quantize(dyn, per_tensor=True)
    clean = torch.where(torch.isnan(dyn), torch.zeros_like(dyn), dyn)
    s_clean = clean.abs().amax() / hf8_ref.HIFLOAT8_DYN_MAX
    assert torch.isfinite(sd).all() and torch.allclose(sd.reshape(1), s_clean.reshape(1))
    nan_mask = torch.isnan(dyn)
    assert torch.equal(qd == 0x80, nan_mask)
    dqd = hf8_ref.dequantize(qd, sd)
    assert torch.isnan(dqd[nan_mask]).all()
    q_clean, _ = hf8_ref.quantize(clean, scale=s_clean, per_tensor=True)
    dq_clean = hf8_ref.dequantize(q_clean, s_clean)
    assert torch.equal(dqd[~nan_mask], dq_clean[~nan_mask])


@pytest.mark.skipif(not _npu_available(), reason="requires Ascend 950DT NPU with compiled kernels")
def test_static_nan_native_and_npu_quantize_fallbacks():
    tbl = ops.registry.build_table(resolve_platform("npu:0"))
    dev = torch.device("npu:0")
    s_dev = torch.tensor([1.0], dtype=torch.float32, device=dev)

    def make_vals(n, dtype):
        base = [float("nan"), float("inf"), float("-inf"), -0.0, 32768.0, 1.5, -3.25, 0.75]
        rep = (base * ((n // len(base)) + 1))[:n]
        return torch.tensor(rep, dtype=dtype, device=dev).reshape(1, n)

    # bf16 K%64==0 and K%32==0 (AOT static path) vs reference byte-for-byte.
    for k in (64, 32):
        xb = make_vals(k, torch.bfloat16)
        q_aot, _ = tbl.hifloat8_quantize(xb, scale=s_dev, per_tensor=True)
        q_ref, _ = hf8_ref.quantize(xb.cpu(), scale=1.0, per_tensor=True)
        assert q_aot.dtype == torch.uint8
        assert torch.equal(q_aot.cpu(), q_ref)

    # npu_quantize fallback paths: bf16 K%32!=0 (48) and fp16 K=64.
    for x_fb in (make_vals(48, torch.bfloat16), make_vals(64, torch.float16)):
        q_fb, _ = tbl.hifloat8_quantize(x_fb, scale=s_dev, per_tensor=True)
        q_u8 = q_fb.cpu().view(torch.uint8)
        q_ref, _ = hf8_ref.quantize(x_fb.float().cpu(), scale=1.0, per_tensor=True)
        assert int(q_u8[0, 0].item()) == 0x80
        assert int(q_u8[0, 3].item()) == 0x00
        assert int(q_u8[0, 4].item()) == 0x6E
        assert torch.equal(q_u8[:, 5:8], q_ref[:, 5:8])


@pytest.mark.skipif(not _npu_available(), reason="requires Ascend 950DT NPU with compiled kernels")
def test_dynamic_per_tensor_nan_small_coremax_and_fallback(monkeypatch):
    tbl = ops.registry.build_table(resolve_platform("npu:0"))
    dev = torch.device("npu:0")

    calls = []
    real_launch = _aot.launch

    def spy(name, tensors, scalars):
        ok = real_launch(name, tensors, scalars)
        calls.append((name, ok))
        return ok

    monkeypatch.setattr(_aot, "launch", spy)

    def run_and_check(x, expected_kernels):
        calls.clear()
        x_cpu = x.cpu().float()
        nan_mask = torch.isnan(x_cpu)
        x_clean = torch.where(torch.isnan(x_cpu), torch.zeros_like(x_cpu), x_cpu)
        q_got, s_got = tbl.hifloat8_quantize(x, per_tensor=True)
        for kname in expected_kernels:
            matching = [ok for n, ok in calls if n == kname]
            assert matching and all(matching), (kname, calls)
        s_cpu = s_got.cpu().float().reshape(-1)
        assert s_cpu.numel() == 1 and torch.isfinite(s_cpu).all() and float(s_cpu[0]) > 0.0
        q_u8 = q_got.cpu().view(torch.uint8)
        assert torch.equal(q_u8 == 0x80, nan_mask)
        dqd = hf8_ref.dequantize(q_u8, s_cpu)
        assert torch.isnan(dqd[nan_mask]).all()
        q_clean, s_clean = hf8_ref.quantize(x_clean, per_tensor=True)
        dq_clean = hf8_ref.dequantize(q_clean, s_clean)
        assert float(s_cpu[0]) == pytest.approx(float(s_clean.reshape(-1)[0]), rel=1e-3)
        assert _rel_l2(dqd[~nan_mask], dq_clean[~nan_mask]) < 0.05

    # Small per-tensor path: hf8_dyn_quant_small (rows*cols <= 16384, cols % 64 == 0).
    xs = torch.randn((8, 128), device=dev, dtype=torch.bfloat16) * 2.0
    xs.view(-1)[17] = float("nan")
    xs.view(-1)[1000] = float("nan")
    run_and_check(xs, ["hf8_dyn_quant_small"])

    # Large per-tensor coremax path: rows*cols > 16384.
    xl = torch.randn((128, 256), device=dev, dtype=torch.bfloat16) * 3.0
    xl.view(-1)[500] = float("nan")
    xl.view(-1)[30000] = float("nan")
    run_and_check(xl, ["hf8_dyn_coremax", "hf8_dyn_quant_from_coremax"])

    # Fallback per-tensor paths: K=48 (bf16, cols%32!=0) and fp16 (cols=64).
    x48 = torch.randn((4, 48), device=dev, dtype=torch.bfloat16) * 2.0
    x48[1, 7] = float("nan")
    run_and_check(x48, [])

    x16 = torch.randn((4, 64), device=dev, dtype=torch.float16) * 2.0
    x16[2, 11] = float("nan")
    run_and_check(x16, [])


@pytest.mark.skipif(not _npu_available(), reason="requires Ascend 950DT NPU with compiled kernels")
def test_dynamic_per_token_nan_ignores_in_amax(monkeypatch):
    tbl = ops.registry.build_table(resolve_platform("npu:0"))
    dev = torch.device("npu:0")
    x = torch.randn((16, 128), device=dev, dtype=torch.bfloat16) * 3.0
    x[0, 5] = float("nan")
    x[3, 70] = float("nan")
    x[15, 127] = float("nan")
    x_clean = torch.where(torch.isnan(x.cpu().float()), torch.zeros_like(x.cpu().float()), x.cpu().float())

    launches = []
    real_launch = _aot.launch

    def spy(name, tensors, scalars):
        ok = real_launch(name, tensors, scalars)
        if name == "hf8_dynamic_quant":
            launches.append(ok)
        return ok

    monkeypatch.setattr(_aot, "launch", spy)
    q, s = tbl.hifloat8_quantize(x, per_tensor=False)
    assert launches and all(launches)
    s_cpu = s.cpu().float().reshape(-1)
    assert torch.isfinite(s_cpu).all()
    nan_mask = torch.isnan(x.cpu().float())
    q_u8 = q.cpu().view(torch.uint8)
    assert torch.equal(q_u8 == 0x80, nan_mask)
    dqd = hf8_ref.dequantize(q_u8, s_cpu)
    assert torch.isnan(dqd[nan_mask]).all()
    q_clean, s_clean = hf8_ref.quantize(x_clean, per_tensor=False)
    assert torch.allclose(s_cpu, s_clean.reshape(-1), rtol=2e-2, atol=1e-7)
    dq_clean = hf8_ref.dequantize(q_clean, s_clean)
    assert _rel_l2(dqd[~nan_mask], dq_clean[~nan_mask]) < 0.05
