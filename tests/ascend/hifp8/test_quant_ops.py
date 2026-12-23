"""NPU parity tests for Ascend 950DT HiFloat8 TileLang kernels and generalized small-M Cube GEMM."""

from __future__ import annotations

import pytest
import torch

from xinfer import ops
from xinfer.ops.backends.ascend import _native
from xinfer.ops.backends.ascend.hifp8 import matmul as hf8_mm
from xinfer.ops.backends.ascend.hifp8 import ops as ascend_hf8_ops
from xinfer.ops.reference import hifloat8 as hf8_ref
from xinfer.ops.reference import norm as norm_ref
from xinfer.ops.reference import rope as rope_ref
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


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    g = got.float().reshape(-1)
    r = ref.float().reshape(-1)
    return float((g - r).norm().item() / r.norm().clamp_min(1e-8).item())


def _qkv_norm_rope_ref(packed, q_norm, k_norm, cos, sin, nh, nkv, hd, rot, eps, inter):
    m = packed.shape[0]
    q_dim, kv_dim = nh * hd, nkv * hd
    if inter:
        qg_raw, k_raw, v_raw = packed.split((2 * q_dim, kv_dim, kv_dim), dim=-1)
        qg = qg_raw.view(m, nh, 2, hd)
        q_raw = qg[:, :, 0, :].reshape(m, q_dim).contiguous()
        gate = qg[:, :, 1, :].reshape(m, q_dim).contiguous()
    else:
        q_raw, k_raw, v_raw, gate = packed.split((q_dim, kv_dim, kv_dim, q_dim), dim=-1)
        q_raw = q_raw.contiguous()
        gate = gate.contiguous()
    qn = norm_ref.zero_centered_rms_norm(q_raw.reshape(-1, hd).contiguous(), q_norm, eps)
    kn = norm_ref.zero_centered_rms_norm(k_raw.reshape(-1, hd).contiguous(), k_norm, eps)
    qr, kr = rope_ref.rope_full(
        qn.view(1, m, nh, hd),
        kn.view(1, m, nkv, hd),
        cos.reshape(1, m, -1).float(),
        sin.reshape(1, m, -1).float(),
        rot,
    )
    return (
        qr[0].transpose(0, 1).contiguous(),
        kr[0].transpose(0, 1).contiguous(),
        v_raw.view(m, nkv, hd).transpose(0, 1).contiguous(),
        gate,
    )


def _assert_untouched(before: torch.Tensor, after: torch.Tensor, start: int, m: int) -> None:
    assert torch.equal(after[:, :start], before[:, :start])
    assert torch.equal(after[:, start + m:], before[:, start + m:])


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

    mm = hf8_mm.hf8_matmul(aq, as_, wq, ws, None)
    qr, kr, vr, gr = _qkv_norm_rope_ref(mm, q_norm, k_norm, cos, sin, nh, nkv, hd, rot, 1e-6, False)
    assert _rel_l2(q1, qr) < 5e-3
    assert _rel_l2(g1, gr) < 5e-3
    assert _rel_l2(k1, kr) < 5e-3 and _rel_l2(k2, kr) < 5e-3
    assert _rel_l2(v1, vr) < 5e-3 and _rel_l2(v2, vr) < 5e-3


@pytest.mark.parametrize(
    "rows,cap,start,nh,nkv,hd,rot",
    [
        (16, 96, 0, 8, 2, 256, 64),
        (33, 96, 16, 8, 2, 128, 64),
        (16, 80, 50, 8, 2, 64, 32),
        (24, 96, 24, 8, 4, 64, 32),
    ],
)
def test_kvcache_norm_rope_default_matches_reference(rows, cap, start, nh, nkv, hd, rot):
    torch.manual_seed(11)
    tbl = _npu_table()
    k_in = 256
    tot_dim = (2 * nh + 2 * nkv) * hd
    src = torch.randn((rows, k_in), device="npu", dtype=torch.bfloat16) * 2.0
    w = torch.randn((tot_dim, k_in), device="npu", dtype=torch.bfloat16) * 0.08
    aq, as_ = tbl.hifloat8_quantize(src, per_tensor=True)
    wq, ws = tbl.hifloat8_quantize(w, per_tensor=True)
    mm = hf8_mm.hf8_matmul(aq, as_, wq, ws, None)
    q_norm = (torch.rand((hd,), device="npu") * 1.5 - 0.5).to(torch.bfloat16)
    k_norm = (torch.rand((hd,), device="npu") * 1.5 - 0.5).to(torch.bfloat16)
    theta = torch.rand((rows, rot // 2), device="npu") * 6.0
    cos, sin = torch.cos(theta).float(), torch.sin(theta).float()
    eps = 1e-6

    for inter in (False, True):
        for emit_q_gate in (True, False):
            qr, kr, vr, gr = _qkv_norm_rope_ref(mm, q_norm, k_norm, cos, sin, nh, nkv, hd, rot, eps, inter)
            k_init = torch.randn((nkv, cap, hd), device="npu", dtype=torch.bfloat16)
            v_init = torch.randn((nkv, cap, hd), device="npu", dtype=torch.bfloat16)
            det_runs = []
            for _ in range(2):
                k_cache = k_init.clone()
                v_cache = v_init.clone()
                q_out, g_out = tbl.hifloat8_qkv_rope_epilogue.kvcache_norm_rope(
                    (aq, as_), (wq, ws), q_norm, k_norm, cos, sin, k_cache, v_cache, start,
                    nh, nkv, hd, rot, eps, emit_q_gate=emit_q_gate, q_gate_interleaved=inter,
                )
                _assert_untouched(k_init, k_cache, start, rows)
                _assert_untouched(v_init, v_cache, start, rows)
                assert _rel_l2(k_cache[:, start:start + rows], kr) < 5e-3
                assert _rel_l2(v_cache[:, start:start + rows], vr) < 5e-3
                if emit_q_gate:
                    assert q_out.shape == (nh, rows, hd) and g_out.shape == (rows, nh * hd)
                    assert _rel_l2(q_out, qr) < 5e-3 and _rel_l2(g_out, gr) < 5e-3
                    det_runs.append((q_out, g_out, k_cache, v_cache))
                else:
                    assert q_out is None and g_out is None
                    det_runs.append((k_cache, v_cache))
            assert all(torch.equal(a, b) for a, b in zip(det_runs[0], det_runs[1]))


@pytest.mark.parametrize(
    "rows,start,cap,nh,nkv,hd,rot",
    [
        (32, 0, 64, 8, 2, 256, 64),
        (130, 16, 160, 8, 2, 256, 64),
        (33, 50, 112, 8, 2, 128, 64),
        (16, 12, 48, 8, 2, 64, 64),
        (1, 7, 32, 8, 2, 128, 128),
        (65, 3, 80, 4, 2, 256, 128),
    ],
)
def test_kvcache_norm_rope_native_kernel_matches_reference(monkeypatch, rows, start, cap, nh, nkv, hd, rot):
    monkeypatch.setenv("XINFER_HF8_KVCACHE_NORM_ROPE_AOT", "1")
    launched = []
    force_wrapper_fallback = {"off": False}
    real_launch = ascend_hf8_ops._aot.launch

    def spy_launch(name, tensors, scalars):
        if name == "hf8_qkv_norm_rope_kvcache":
            if force_wrapper_fallback["off"]:
                launched.append(False)
                return False
            ok = real_launch(name, tensors, scalars)
            launched.append(ok)
            return ok
        return real_launch(name, tensors, scalars)

    monkeypatch.setattr(ascend_hf8_ops._aot, "launch", spy_launch)
    torch.manual_seed(23)
    tbl = _npu_table()
    k_in = 256
    tot_dim = (2 * nh + 2 * nkv) * hd
    src = torch.randn((rows, k_in), device="npu", dtype=torch.bfloat16) * 2.0
    w = torch.randn((tot_dim, k_in), device="npu", dtype=torch.bfloat16) * 0.08
    aq, as_ = tbl.hifloat8_quantize(src, per_tensor=True)
    wq, ws = tbl.hifloat8_quantize(w, per_tensor=True)
    mm = hf8_mm.hf8_matmul(aq, as_, wq, ws, None)
    q_norm = (torch.rand((hd,), device="npu") * 1.5 - 0.5).to(torch.bfloat16)
    k_norm = (torch.rand((hd,), device="npu") * 1.5 - 0.5).to(torch.bfloat16)
    theta = torch.rand((rows, rot // 2), device="npu") * 6.0
    rope_tables = [
        (torch.ones((rows, rot // 2), device="npu"), torch.zeros((rows, rot // 2), device="npu")),
        (torch.cos(theta).float(), torch.sin(theta).float()),
    ]
    k_init = torch.randn((nkv, cap, hd), device="npu", dtype=torch.bfloat16)
    v_init = torch.randn((nkv, cap, hd), device="npu", dtype=torch.bfloat16)
    eps = 1e-6

    for inter in (False, True):
        for emit_q_gate in (True, False):
            for cos, sin in rope_tables:
                qr, kr, vr, gr = _qkv_norm_rope_ref(mm, q_norm, k_norm, cos, sin, nh, nkv, hd, rot, eps, inter)
                runs = []
                for _ in range(3):
                    k_cache = k_init.clone()
                    v_cache = v_init.clone()
                    count_before = len(launched)
                    q_out, g_out = tbl.hifloat8_qkv_rope_epilogue.kvcache_norm_rope(
                        (aq, as_), (wq, ws), q_norm, k_norm, cos, sin, k_cache, v_cache, start,
                        nh, nkv, hd, rot, eps, emit_q_gate=emit_q_gate, q_gate_interleaved=inter,
                    )
                    assert len(launched) == count_before + 1 and launched[-1] is True
                    _assert_untouched(k_init, k_cache, start, rows)
                    _assert_untouched(v_init, v_cache, start, rows)
                    assert _rel_l2(k_cache[:, start:start + rows], kr) < 5e-3
                    assert _rel_l2(v_cache[:, start:start + rows], vr) < 5e-3
                    if emit_q_gate:
                        assert _rel_l2(q_out, qr) < 5e-3 and _rel_l2(g_out, gr) < 5e-3
                        runs.append((q_out, k_cache, v_cache, g_out))
                    else:
                        assert q_out is None and g_out is None
                        runs.append((k_cache, v_cache))
                for other in runs[1:]:
                    assert all(torch.equal(a, b) for a, b in zip(runs[0], other))

    k_fb = k_init.clone()
    v_fb = v_init.clone()
    k_nat = k_init.clone()
    v_nat = v_init.clone()
    cos, sin = rope_tables[-1]
    force_wrapper_fallback["off"] = True
    q_fb, g_fb = tbl.hifloat8_qkv_rope_epilogue.kvcache_norm_rope(
        (aq, as_), (wq, ws), q_norm, k_norm, cos, sin, k_fb, v_fb, start, nh, nkv, hd, rot, eps,
        emit_q_gate=True, q_gate_interleaved=True,
    )
    force_wrapper_fallback["off"] = False
    q_nt, g_nt = tbl.hifloat8_qkv_rope_epilogue.kvcache_norm_rope(
        (aq, as_), (wq, ws), q_norm, k_norm, cos, sin, k_nat, v_nat, start, nh, nkv, hd, rot, eps,
        emit_q_gate=True, q_gate_interleaved=True,
    )
    assert _rel_l2(q_nt, q_fb) < 5e-3 and _rel_l2(g_nt, g_fb) < 5e-3
    assert _rel_l2(k_nat[:, start:start + rows], k_fb[:, start:start + rows]) < 5e-3
    assert torch.equal(v_nat[:, start:start + rows], v_fb[:, start:start + rows])


def test_kvcache_norm_rope_native_guard_falls_back_for_unaligned_rotary(monkeypatch):
    monkeypatch.setenv("XINFER_HF8_KVCACHE_NORM_ROPE_AOT", "1")
    tbl = _npu_table()
    rows, nh, nkv, hd, rot = 12, 8, 2, 64, 32
    src = torch.randn((rows, 128), device="npu", dtype=torch.bfloat16)
    w = torch.randn(((2 * nh + 2 * nkv) * hd, 128), device="npu", dtype=torch.bfloat16) * 0.1
    aq, as_ = tbl.hifloat8_quantize(src, per_tensor=True)
    wq, ws = tbl.hifloat8_quantize(w, per_tensor=True)
    cos = torch.ones((rows, rot // 2), device="npu")
    sin = torch.zeros((rows, rot // 2), device="npu")
    q_norm = torch.zeros((hd,), device="npu", dtype=torch.bfloat16)
    k_norm = torch.zeros((hd,), device="npu", dtype=torch.bfloat16)
    k_cache = torch.zeros((nkv, rows + 8, hd), device="npu", dtype=torch.bfloat16)
    v_cache = torch.zeros_like(k_cache)
    q_out, g_out = tbl.hifloat8_qkv_rope_epilogue.kvcache_norm_rope(
        (aq, as_), (wq, ws), q_norm, k_norm, cos, sin, k_cache, v_cache, 4, nh, nkv, hd, rot, 1e-6,
        emit_q_gate=True, q_gate_interleaved=False,
    )
    mm = hf8_mm.hf8_matmul(aq, as_, wq, ws, None)
    qr, kr, vr, gr = _qkv_norm_rope_ref(mm, q_norm, k_norm, cos, sin, nh, nkv, hd, rot, 1e-6, False)
    assert _rel_l2(q_out, qr) < 5e-3 and _rel_l2(g_out, gr) < 5e-3
    assert _rel_l2(k_cache[:, 4:4 + rows], kr) < 5e-3 and _rel_l2(v_cache[:, 4:4 + rows], vr) < 5e-3


def test_quant_prompt_kv_alignment_guard_and_scale_isolation():
    tbl = _npu_table()
    torch.manual_seed(7)
    unaligned = torch.randn((2, 2, 1, 3, 19, 40), device="npu", dtype=torch.bfloat16)
    assert ascend_hf8_ops.hifloat8_quant_prompt_kv(unaligned, 8) is None
    assert tbl.hifloat8_qkv_rope_epilogue.quant_prompt_kv(unaligned, 8) is None

    n_slots, kv_h, p, d, extra = 2, 3, 35, 64, 6
    prompt_kv = torch.randn((n_slots, 2, 1, kv_h, p, d), device="npu", dtype=torch.bfloat16)
    prompt_kv[:, 1] *= 16.0
    res = tbl.hifloat8_qkv_rope_epilogue.quant_prompt_kv(prompt_kv, extra)
    assert res is not None
    cache_hf8, kv_scales_all, scales_5_all = res
    assert cache_hf8.shape == (n_slots, 2, 1, kv_h, p + extra, d) and cache_hf8.dtype == torch.uint8
    assert kv_scales_all.shape == (n_slots, 2) and scales_5_all.shape == (n_slots, 5)
    for s in range(n_slots):
        for kv in range(2):
            plane = prompt_kv[s, kv, 0]
            scale = kv_scales_all[s, kv]
            expected = plane.float().abs().amax() / hf8_ref.HIFLOAT8_DYN_MAX
            assert torch.allclose(scale.reshape(1), expected.reshape(1), rtol=1e-3, atol=1e-8)
            dq = hf8_ref.dequantize(cache_hf8[s, kv, 0, :, :p, :].cpu(), scale.cpu())
            assert _rel_l2(dq, plane.cpu().float()) < 0.06
        assert torch.allclose(scales_5_all[s, 1], kv_scales_all[s, 0])
        assert torch.allclose(scales_5_all[s, 2], kv_scales_all[s, 1])


@pytest.mark.parametrize(
    "rows,cap,start,nh,nkv,hd,rot",
    [
        (16, 64, 7, 8, 2, 256, 64),
        (32, 96, 16, 8, 2, 256, 64),
        (16, 48, 9, 4, 2, 128, 128),
        (20, 64, 5, 8, 2, 256, 64),
    ],
)
def test_kvcache_norm_rope_hf8_matches_reference_and_deterministic(rows, cap, start, nh, nkv, hd, rot):
    """kvcache_norm_rope_hf8 writes HF8 K/V cache, HF8 Q/row scales and BF16 gate matching reference."""
    torch.manual_seed(31)
    tbl = _npu_table()
    k_in = 256
    q_dim, kv_dim = nh * hd, nkv * hd
    tot_dim = q_dim + 2 * kv_dim + q_dim  # [Q | K | V | Gate]
    src = torch.randn((rows, k_in), device="npu", dtype=torch.bfloat16) * 1.5
    w = torch.randn((tot_dim, k_in), device="npu", dtype=torch.bfloat16) * 0.05
    aq, as_ = tbl.hifloat8_quantize(src, per_tensor=True)
    wq, ws = tbl.hifloat8_quantize(w, per_tensor=True)
    packed = hf8_mm.hf8_matmul(aq, as_, wq, ws, None)
    q_norm = torch.randn((hd,), device="npu", dtype=torch.bfloat16) * 0.1
    k_norm = torch.randn((hd,), device="npu", dtype=torch.bfloat16) * 0.1
    theta = torch.rand((rows, rot // 2), device="npu") * 5.0
    cos, sin = torch.cos(theta).float(), torch.sin(theta).float()
    kv_scales = torch.tensor([0.15, 0.2], device="npu", dtype=torch.float32)
    eps = 1e-6

    # Independent reference on the same packed GEMM output: zero-centered RMSNorm + rope_full.
    q_raw, k_raw, v_raw, gate_ref = packed.cpu().split((q_dim, kv_dim, kv_dim, q_dim), dim=-1)
    qn = norm_ref.zero_centered_rms_norm(q_raw.reshape(-1, hd), q_norm.cpu(), eps)
    kn = norm_ref.zero_centered_rms_norm(k_raw.reshape(-1, hd), k_norm.cpu(), eps)
    qr, kr = rope_ref.rope_full(
        qn.view(1, rows, nh, hd), kn.view(1, rows, nkv, hd),
        cos[:rows].cpu().reshape(1, rows, -1), sin[:rows].cpu().reshape(1, rows, -1), rot,
    )
    row_s_ref = qr[0].float().abs().amax(dim=(1, 2)) / hf8_ref.HIFLOAT8_DYN_MAX

    results = []
    for _ in range(2):
        k_cache = torch.full((nkv, cap, hd), 0xA5, dtype=torch.uint8, device="npu")
        v_cache = torch.full((nkv, cap, hd), 0x5A, dtype=torch.uint8, device="npu")
        k_before, v_before = k_cache.clone(), v_cache.clone()
        q_u8, row_s, gate_out = tbl.hifloat8_qkv_rope_epilogue.kvcache_norm_rope_hf8(
            (aq, as_), (wq, ws), q_norm, k_norm, cos, sin,
            k_cache, v_cache, kv_scales, start, nh, nkv, hd, rot, eps,
        )
        _assert_untouched(k_before, k_cache, start, rows)
        _assert_untouched(v_before, v_cache, start, rows)
        results.append((
            q_u8.cpu(), row_s.cpu(), gate_out.cpu(), k_cache.cpu(), v_cache.cpu(),
        ))

    q1, rs1, g1, k1, v1 = results[0]
    q2, rs2, g2, k2, v2 = results[1]
    for a, b in zip((q1, rs1, g1, k1, v1), (q2, rs2, g2, k2, v2)):
        assert torch.equal(a, b), "kvcache_norm_rope_hf8 must be bitwise deterministic across runs"

    assert q1.shape == (nh, rows, hd) and rs1.shape == (rows,) and g1.shape == (rows, nh * hd)
    assert torch.allclose(rs1, row_s_ref, rtol=0.05, atol=1e-4), f"row scale mismatch: {rs1[:4]} vs {row_s_ref[:4]}"
    q_deq_rows = torch.stack([
        hf8_ref.dequantize(q1[:, r, :], rs1[r : r + 1]) for r in range(rows)
    ], dim=0)
    assert _rel_l2(q_deq_rows, qr[0].reshape(rows, -1).float()) < 0.07
    assert _rel_l2(g1, gate_ref.float()) < 0.01
    k_deq = hf8_ref.dequantize(k1[:, start : start + rows], kv_scales[0:1].cpu())
    v_deq = hf8_ref.dequantize(v1[:, start : start + rows], kv_scales[1:2].cpu())
    assert _rel_l2(k_deq, kr[0].transpose(0, 1).float()) < 0.07
    assert _rel_l2(v_deq, v_raw.view(rows, nkv, hd).transpose(0, 1).float()) < 0.07
