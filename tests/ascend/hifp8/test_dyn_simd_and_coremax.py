"""NPU tests for per-token dynamic SIMD kernels, small->coremax per-tensor routing, and coremax tails."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xinfer import ops
from xinfer.ops.backends.ascend import _aot, _native
from xinfer.ops.backends.ascend.hifp8 import matmul as hf8_mm
from xinfer.ops.reference import hifloat8 as hf8_ref
from xinfer.platforms import resolve_platform


def _npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available() and _native.enabled()


pytestmark = pytest.mark.skipif(
    not _npu_available(), reason="requires Ascend 950DT NPU with compiled kernel library"
)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1).cpu()
    bf = b.detach().float().reshape(-1).cpu()
    return float((af - bf).norm().item() / bf.norm().clamp_min(1e-8).item())


def _scale_rel(got: torch.Tensor, ref: torch.Tensor) -> float:
    g = got.detach().float().reshape(-1).cpu()
    r = ref.detach().float().reshape(-1).cpu()
    return float((g - r).abs().max().item() / r.abs().max().clamp_min(1e-8).item())


def _dq(q, s):
    return hf8_ref.dequantize(q.cpu(), s.cpu())


def _check_norm_pair(got, ref, *, deq_tol=0.05, s_tol=0.03):
    assert _rel_l2(_dq(*got), _dq(*ref)) < deq_tol
    assert _scale_rel(got[1], ref[1]) < s_tol


@pytest.mark.parametrize(
    "k,rows",
    [(k, r) for k in (64, 128, 192, 256, 320, 512) for r in (1, 8, 64)] + [(192, 130), (320, 200)],
)
def test_per_token_norm_dynamic_kernels_parity(monkeypatch, k, rows):
    torch.manual_seed(211 + k + rows)
    dev = torch.device("npu:0")
    tbl = ops.registry.build_table(resolve_platform("npu:0"))
    eps = 1e-5
    x = torch.randn((rows, k), device=dev, dtype=torch.bfloat16) * 2.0
    res = torch.randn((rows, k), device=dev, dtype=torch.bfloat16)
    w = torch.randn((k,), device=dev, dtype=torch.bfloat16) * 0.2
    w_ln = torch.randn((k,), device=dev, dtype=torch.bfloat16) * 0.2 + 1.0
    b_ln = torch.randn((k,), device=dev, dtype=torch.bfloat16) * 0.1

    calls = {}
    real_launch = _aot.launch

    def spy(name, tensors, scalars):
        ok = real_launch(name, tensors, scalars)
        if name in ("hf8_rmsnorm_dynamic_quant", "hf8_layernorm_dynamic_quant"):
            calls.setdefault(name, []).append(ok)
        return ok

    monkeypatch.setattr(_aot, "launch", spy)

    def check_rms(fn, ref_fn):
        calls.pop("hf8_rmsnorm_dynamic_quant", None)
        out = fn()
        assert calls.get("hf8_rmsnorm_dynamic_quant") and all(calls["hf8_rmsnorm_dynamic_quant"])
        ref = ref_fn()
        if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], tuple):
            sum_got, (q_got, s_got) = out
            sum_ref, (q_ref, s_ref) = ref
            assert _rel_l2(sum_got.cpu(), sum_ref) < 0.01
            _check_norm_pair((q_got, s_got), (q_ref, s_ref))
        else:
            _check_norm_pair(out, ref)

    check_rms(
        lambda: tbl.hifloat8_rms_norm_quantize(x, w, eps, per_tensor=False),
        lambda: hf8_ref.rms_norm_quantize(x.cpu(), w.cpu(), eps, per_tensor=False),
    )
    check_rms(
        lambda: tbl.hifloat8_add_rms_norm_quantize(x, res, w, eps, per_tensor=False),
        lambda: hf8_ref.add_rms_norm_quantize(x.cpu(), res.cpu(), w.cpu(), eps, per_tensor=False),
    )
    check_rms(
        lambda: tbl.hifloat8_zero_centered_rms_norm_quantize(x, w, eps, per_tensor=False),
        lambda: hf8_ref.zero_centered_rms_norm_quantize(x.cpu(), w.cpu(), eps, per_tensor=False),
    )
    check_rms(
        lambda: tbl.hifloat8_add_zero_centered_rms_norm_quantize(x, res, w, eps, per_tensor=False),
        lambda: hf8_ref.add_zero_centered_rms_norm_quantize(x.cpu(), res.cpu(), w.cpu(), eps, per_tensor=False),
    )

    calls.pop("hf8_layernorm_dynamic_quant", None)
    q_ln, s_ln = tbl.hifloat8_layer_norm_quantize(x, w_ln, b_ln, eps, per_tensor=False)
    assert calls.get("hf8_layernorm_dynamic_quant") and all(calls["hf8_layernorm_dynamic_quant"])
    qr_ln, sr_ln = hf8_ref.layer_norm_quantize(x.cpu(), w_ln.cpu(), b_ln.cpu(), eps, per_tensor=False)
    _check_norm_pair((q_ln, s_ln), (qr_ln, sr_ln))

    # Consecutive different-shape calls do not leave stale UB bytes for a repeated input.
    q_a, s_a = tbl.hifloat8_rms_norm_quantize(x, w, eps, per_tensor=False)
    tbl.hifloat8_layer_norm_quantize(x[:, :64].contiguous(), w_ln[:64].contiguous(), b_ln[:64].contiguous(), eps,
                                     per_tensor=False)
    tbl.hifloat8_rms_norm_quantize(x[:8].contiguous(), w, eps, per_tensor=False)
    q_b, s_b = tbl.hifloat8_rms_norm_quantize(x, w, eps, per_tensor=False)
    assert torch.equal(q_a, q_b) and torch.equal(s_a, s_b)


@pytest.mark.parametrize(
    "n,rows",
    [(n, r) for n in (64, 128, 192, 256, 384, 512, 768, 1024) for r in (1, 8, 64, 128)],
)
def test_per_token_silu_gelu_dynamic_kernels_parity(monkeypatch, n, rows):
    torch.manual_seed(307 + n + rows)
    dev = torch.device("npu:0")
    tbl = ops.registry.build_table(resolve_platform("npu:0"))
    gu = torch.randn((rows, 2 * n), device=dev, dtype=torch.bfloat16) * 1.5
    gu2 = torch.randn((rows, 2 * n), device=dev, dtype=torch.bfloat16) * 3.0

    calls = {}
    real_launch = _aot.launch

    def spy(name, tensors, scalars):
        ok = real_launch(name, tensors, scalars)
        if name in ("hf8_swiglu_dynamic_quant", "hf8_gelu_tanh_dynamic_quant"):
            calls.setdefault(name, []).append(ok)
        return ok

    monkeypatch.setattr(_aot, "launch", spy)

    calls.pop("hf8_swiglu_dynamic_quant", None)
    q1, s1 = tbl.hifloat8_silu_mul_quantize(gu, per_tensor=False)
    assert calls.get("hf8_swiglu_dynamic_quant") and all(calls["hf8_swiglu_dynamic_quant"])
    qr, sr = hf8_ref.silu_mul_quantize(gu.cpu(), per_tensor=False)
    _check_norm_pair((q1, s1), (qr, sr), deq_tol=1e-2, s_tol=1e-4)
    q_def, s_def = tbl.hifloat8_silu_mul_quantize(gu)
    assert torch.equal(q1, q_def) and torch.equal(s1, s_def)

    tbl.hifloat8_silu_mul_quantize(gu2, per_tensor=False)
    q2, s2 = tbl.hifloat8_silu_mul_quantize(gu, per_tensor=False)
    assert torch.equal(q1, q2) and torch.equal(s1, s2)

    # gemm_glu_quantize per_tensor=False routes to the same fixed SwiGLU kernel.
    x_in = torch.randn((rows, 256), device=dev, dtype=torch.bfloat16)
    w_glu = torch.randn((2 * n, 256), device=dev, dtype=torch.bfloat16) * 0.1
    aq, as_ = tbl.hifloat8_quantize(x_in, per_tensor=True)
    wq, ws = tbl.hifloat8_quantize(w_glu, per_tensor=True)
    calls.pop("hf8_swiglu_dynamic_quant", None)
    qg, sg = tbl.hifloat8_gemm_glu_quantize((aq, as_), (wq, ws), per_tensor=False)
    assert calls.get("hf8_swiglu_dynamic_quant") and all(calls["hf8_swiglu_dynamic_quant"])
    gu_mm = hf8_mm.hf8_matmul(aq, as_, wq, ws, None)
    qgr, sgr = hf8_ref.silu_mul_quantize(gu_mm.cpu(), per_tensor=False)
    assert _scale_rel(sg, sgr) < 1e-4 and _rel_l2(_dq(qg, sg), _dq(qgr, sgr)) < 1e-2

    # gemm_epilogue gelu_tanh per-token dynamic path (out_scale=None, out_per_tensor=False).
    w_out = torch.randn((n, 256), device=dev, dtype=torch.bfloat16) * 0.1
    wq2, ws2 = tbl.hifloat8_quantize(w_out, per_tensor=True)
    y_mm = hf8_mm.hf8_matmul(aq, as_, wq2, ws2, None)
    qr_ge, sr_ge = hf8_ref.quantize(F.gelu(y_mm.float(), approximate="tanh").to(torch.bfloat16).cpu(),
                                    per_tensor=False)
    outs = []
    for _ in range(3):
        calls.pop("hf8_gelu_tanh_dynamic_quant", None)
        qe, se = tbl.hifloat8_gemm_epilogue(
            (aq, as_), (wq2, ws2), activation="gelu_tanh", out_quant=True, out_per_tensor=False
        )
        assert calls.get("hf8_gelu_tanh_dynamic_quant") and all(calls["hf8_gelu_tanh_dynamic_quant"])
        outs.append((qe, se))
    for qe, se in outs:
        assert _rel_l2(_dq(qe, se), _dq(qr_ge, sr_ge)) < 0.06
        assert _scale_rel(se, sr_ge) < 0.05
    assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[1][0], outs[2][0])


@pytest.mark.parametrize("rows,cols", [(16, 1024), (8, 2048)])
def test_per_tensor_small_rms_to_coremax_dispatch(monkeypatch, rows, cols):
    torch.manual_seed(401)
    dev = torch.device("npu:0")
    tbl = ops.registry.build_table(resolve_platform("npu:0"))
    x = torch.randn((rows, cols), device=dev, dtype=torch.bfloat16)
    res = torch.randn_like(x)
    w = torch.randn((cols,), device=dev, dtype=torch.bfloat16) * 0.2
    eps = 1e-6

    calls = {}
    real_launch = _aot.launch

    def spy(name, tensors, scalars):
        ok = real_launch(name, tensors, scalars)
        if name in ("hf8_dyn_rmsnorm_small", "hf8_dyn_rmsnorm_coremax", "hf8_dyn_quant_from_coremax"):
            calls.setdefault(name, []).append(ok)
        return ok

    monkeypatch.setattr(_aot, "launch", spy)
    q_r, s_r = tbl.hifloat8_rms_norm_quantize(x, w, eps, per_tensor=True)
    assert not calls.get("hf8_dyn_rmsnorm_small")
    assert calls.get("hf8_dyn_rmsnorm_coremax") and all(calls["hf8_dyn_rmsnorm_coremax"])
    assert calls.get("hf8_dyn_quant_from_coremax") and all(calls["hf8_dyn_quant_from_coremax"])
    assert s_r.numel() == 1
    _check_norm_pair((q_r, s_r), hf8_ref.rms_norm_quantize(x.cpu(), w.cpu(), eps, per_tensor=True),
                     deq_tol=0.05, s_tol=0.02)

    calls.clear()
    sum_g, (q_a, s_a) = tbl.hifloat8_add_rms_norm_quantize(x, res, w, eps, per_tensor=True)
    assert not calls.get("hf8_dyn_rmsnorm_small")
    assert calls.get("hf8_dyn_rmsnorm_coremax") and all(calls["hf8_dyn_rmsnorm_coremax"])
    sum_ref, (qr_a, sr_a) = hf8_ref.add_rms_norm_quantize(x.cpu(), res.cpu(), w.cpu(), eps, per_tensor=True)
    assert _rel_l2(sum_g.cpu(), sum_ref) < 0.02
    _check_norm_pair((q_a, s_a), (qr_a, sr_a), deq_tol=0.05, s_tol=0.02)


@pytest.mark.parametrize("rows,n_half", [(16, 1024), (16, 512), (8, 2048)])
def test_per_tensor_small_swiglu_to_coremax_dispatch(monkeypatch, rows, n_half):
    torch.manual_seed(409)
    dev = torch.device("npu:0")
    tbl = ops.registry.build_table(resolve_platform("npu:0"))
    gu = torch.randn((rows, 2 * n_half), device=dev, dtype=torch.bfloat16)

    calls = {}
    real_launch = _aot.launch

    def spy(name, tensors, scalars):
        ok = real_launch(name, tensors, scalars)
        if name in ("hf8_dyn_swiglu_small", "hf8_dyn_swiglu_coremax", "hf8_dyn_quant_from_coremax"):
            calls.setdefault(name, []).append(ok)
        return ok

    monkeypatch.setattr(_aot, "launch", spy)
    q, s = tbl.hifloat8_silu_mul_quantize(gu, per_tensor=True)
    assert not calls.get("hf8_dyn_swiglu_small")
    assert calls.get("hf8_dyn_swiglu_coremax") and all(calls["hf8_dyn_swiglu_coremax"])
    assert calls.get("hf8_dyn_quant_from_coremax") and all(calls["hf8_dyn_quant_from_coremax"])
    assert s.numel() == 1
    _check_norm_pair((q, s), hf8_ref.silu_mul_quantize(gu.cpu(), per_tensor=True), deq_tol=0.05, s_tol=0.02)


@pytest.mark.parametrize(
    "rows,cols",
    [(200, 65), (130, 70), (129, 129), (1, 1), (100, 100), (37, 33)],
)
def test_hf8_dyn_coremax_tail_dummy_not_counted(rows, cols):
    torch.manual_seed(503)
    dev = torch.device("npu:0")
    total = rows * cols
    rem = total % 64
    backing = torch.zeros((total + 64,), dtype=torch.bfloat16, device=dev)
    backing[:total] = torch.randn((total,), device=dev, dtype=torch.bfloat16)
    # Poison GM bytes immediately after the logical tensor so DMA dummy fills read huge values.
    backing[total:] = 1e30
    # Also put a large value inside valid data to ensure amax still captures real values.
    if total > 2:
        backing[max(0, total - rem - 1)] = 1234.0
    x = backing[:total].view(rows, cols)
    cm = torch.full((64,), -1.0, dtype=torch.float32, device=dev)
    assert _aot.launch("hf8_dyn_coremax", (cm, x), (rows, cols))
    torch.npu.synchronize()
    expected_max = float(backing[:total].float().abs().max().item())
    assert float(cm.max().item()) == pytest.approx(expected_max, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize(
    "r,c",
    [(13, 96), (5, 70), (1, 65), (2, 100), (130, 70), (129, 129), (7, 1), (3, 33), (13, 1024)],
)
def test_from_coremax_three_plane_tail_sync(r, c):
    torch.manual_seed(509)
    dev = torch.device("npu:0")
    x3 = torch.randn((3, r, c), device=dev, dtype=torch.bfloat16) * 4.0
    amax_vals = x3.cpu().float().reshape(3, -1).abs().amax(dim=1).tolist()
    cm = torch.zeros((192,), dtype=torch.float32, device=dev)
    for pl in range(3):
        cm[pl * 64] = amax_vals[pl]
    s_out = torch.zeros((5,), dtype=torch.float32, device=dev)
    w_s = torch.tensor([0.5, 0.25], dtype=torch.float32, device=dev)
    q_out = torch.zeros((3 * r * c,), dtype=torch.uint8, device=dev)

    assert _aot.launch("hf8_dyn_quant_from_coremax", (q_out, s_out, x3, cm, w_s), (r, c, 2))
    torch.npu.synchronize()

    q_planes = q_out.view(3, -1).cpu()
    for pl in range(3):
        q_ref, _ = hf8_ref.quantize(x3[pl].reshape(1, -1).cpu(), scale=amax_vals[pl] / 16.0, per_tensor=True)
        assert torch.equal(q_planes[pl], q_ref[0]), f"plane {pl} byte mismatch for {(r, c)}"
    s_expected = torch.tensor([a / 16.0 for a in amax_vals], dtype=torch.float32)
    assert torch.allclose(s_out[:3].cpu(), s_expected, rtol=1e-6, atol=1e-8)
