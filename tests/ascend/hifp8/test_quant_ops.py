"""NPU parity tests for Ascend 950DT HiFloat8 TileLang kernels and generalized small-M Cube GEMM."""

from __future__ import annotations

import pytest
import torch

from xinfer import ops
from xinfer.ops.backends.ascend import _native
from xinfer.ops.backends.ascend.hifp8 import matmul as hf8_mm
from xinfer.ops.reference import hifloat8 as hf8_ref
from xinfer.platforms import resolve_platform


def _npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available() and _native.enabled()


pytestmark = pytest.mark.skipif(not _npu_available(), reason="requires Ascend 950DT NPU with compiled kernel library")


def _npu_table():
    return ops.registry.build_table(resolve_platform("npu:0"))


@pytest.mark.parametrize("shape", [(16, 1024), (768, 2048), (19, 320), (2112, 1280)])
def test_static_quant_bit_exact(shape):
    torch.manual_seed(0)
    tbl = _npu_table()
    x = torch.randn(shape, device="npu", dtype=torch.bfloat16) * 4.0
    x[0, :6] = torch.tensor([0.0, -0.0, 1e4, -1e4, 1e-4, -1e-4], device="npu", dtype=torch.bfloat16)
    s = torch.tensor([0.0025], device="npu", dtype=torch.float32)

    q_npu, s_npu = tbl.hifloat8_quantize(x, scale=s, per_tensor=True)
    q_ref, _ = hf8_ref.quantize(x.cpu(), scale=s.cpu(), per_tensor=True)
    assert torch.equal(q_npu.cpu(), q_ref)
    assert torch.equal(s_npu.cpu(), s.cpu())


@pytest.mark.parametrize(
    "m,k,n",
    [(16, 1024, 1024), (16, 1024, 2560), (16, 1024, 4096), (16, 1024, 5120), (16, 1024, 5632)],
)
def test_smallm_cube_generalized_widths(m, k, n):
    torch.manual_seed(1)
    tbl = _npu_table()
    a = torch.randn((m, k), device="npu", dtype=torch.bfloat16)
    w = torch.randn((n, k), device="npu", dtype=torch.bfloat16) * 0.1
    aq, a_s = tbl.hifloat8_quantize(a, per_tensor=True)
    wq, w_s = tbl.hifloat8_quantize(w, per_tensor=True)

    y = hf8_mm.smallm_matmul(aq, a_s, wq, w_s)
    assert y is not None
    y_ref = hf8_ref.gemm(aq.cpu(), a_s.cpu(), wq.cpu(), w_s.cpu())
    rel_err = (y.cpu().float() - y_ref.float()).abs().max() / y_ref.float().abs().max().clamp(min=1e-4)
    assert float(rel_err) < 0.02


def test_qkv_norm_rope_kvcache_emit_q_gate_toggle():
    torch.manual_seed(2)
    tbl = _npu_table()
    rows, nh, nkv, hd, rot = 32, 8, 2, 256, 64
    packed = torch.randn((rows, (2 * nh + 2 * nkv) * hd), device="npu", dtype=torch.bfloat16)
    q_norm = torch.randn((hd,), device="npu", dtype=torch.bfloat16) * 0.1
    k_norm = torch.randn((hd,), device="npu", dtype=torch.bfloat16) * 0.1
    cos = torch.randn((rows, rot // 2), device="npu", dtype=torch.float32)
    sin = torch.randn((rows, rot // 2), device="npu", dtype=torch.float32)
    w_q = torch.eye(packed.shape[1], dtype=torch.bfloat16, device="npu")
    aq, as_ = tbl.hifloat8_quantize(packed, per_tensor=True)
    wq, ws = tbl.hifloat8_quantize(w_q, per_tensor=True)

    k1 = torch.zeros((nkv, rows, hd), device="npu", dtype=torch.bfloat16)
    v1 = torch.zeros((nkv, rows, hd), device="npu", dtype=torch.bfloat16)
    q1, g1 = tbl.hifloat8_qkv_rope_epilogue.kvcache_norm_rope(
        (aq, as_), (wq, ws), q_norm, k_norm, cos, sin, k1, v1, 0, nh, nkv, hd, rot, 1e-6, emit_q_gate=True,
    )
    assert q1.shape == (nh, rows, hd) and g1.shape == (rows, nh * hd)

    k2 = torch.zeros_like(k1)
    v2 = torch.zeros_like(v1)
    q2, g2 = tbl.hifloat8_qkv_rope_epilogue.kvcache_norm_rope(
        (aq, as_), (wq, ws), q_norm, k_norm, cos, sin, k2, v2, 0, nh, nkv, hd, rot, 1e-6, emit_q_gate=False,
    )
    assert q2 is None and g2 is None
    assert torch.equal(k1, k2) and torch.equal(v1, v2)
