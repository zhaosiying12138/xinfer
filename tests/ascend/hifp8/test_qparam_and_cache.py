"""Live Ascend NPU regression tests for qparam/scale GEMM channels, caches, static quant and graph capture."""

from __future__ import annotations

import pytest
import torch

from xinfer import ops
from xinfer.ops.backends.ascend.hifp8 import matmul as hf8_mm, ops as hf8_ops
from xinfer.ops.reference import hifloat8 as ref_hf8
from xinfer.ops.reference.rope import rope_full as ref_rope_full


def _has_live_npu_hf8() -> bool:
    if not hf8_ops._HAS_HF8:
        return False
    npu_mod = getattr(torch, "npu", None)
    return bool(npu_mod is not None and callable(getattr(npu_mod, "is_available", None)) and npu_mod.is_available())


pytestmark = pytest.mark.skipif(not _has_live_npu_hf8(), reason="requires Ascend NPU with HiFloat8 support")


def _table(device="npu:0"):
    from xinfer.platforms import resolve_platform

    return ops.registry.build_table(resolve_platform(device))


def _rel_err(got: torch.Tensor, want: torch.Tensor) -> float:
    got_f, want_f = got.float().cpu(), want.float().cpu()
    return float((got_f - want_f).norm() / want_f.norm().clamp_min(1e-12))


def _ref_gemm_from_combined(aq_cpu, wq_cpu, ws_cpu, combined: float, bias_cpu=None):
    # qparam low 32 bits already hold combined = a_scale * w_scale: apply combined once to raw code matmul.
    a_codes = ref_hf8.dequantize(aq_cpu, torch.ones(1, dtype=torch.float32))
    w_codes = ref_hf8.dequantize(wq_cpu, torch.ones(1, dtype=torch.float32))
    out = (a_codes @ w_codes.T) * combined
    if bias_cpu is not None:
        out = out + bias_cpu.float()
    return out.to(torch.bfloat16)


def _qparam_for_combined(combined: float, device) -> torch.Tensor:
    import torch_npu

    combined_f32 = torch.tensor([combined], dtype=torch.float32, device=device)
    qp = torch_npu.npu_trans_quant_param(combined_f32)
    out = qp.reshape(1).clone()
    out._hf8_qparam = True
    return out


@pytest.mark.parametrize("m", [16, 128])
def test_fmt_f0_untagged_int64_scale_is_numeric(m):
    device = torch.device("npu:0")
    table = _table()
    torch.manual_seed(11)
    x = torch.randn(m, 256, dtype=torch.bfloat16) * 30.0
    w = torch.randn(96, 256, dtype=torch.bfloat16)
    aq, _ = ref_hf8.quantize(x, scale=2.0, per_tensor=True)
    wq, ws = ref_hf8.quantize_weight(w, granularity="per_tensor")
    bias = torch.randn(96, dtype=torch.bfloat16)
    y_ref = ref_hf8.gemm(aq, torch.tensor([2.0], dtype=torch.float32), wq, ws, bias)

    aq_n, wq_n, ws_n, b_n = (t.to(device) for t in (aq, wq, ws, bias))
    s_int64 = torch.tensor([2], dtype=torch.int64, device=device)
    assert not getattr(s_int64, "_hf8_qparam", False)

    y_direct = hf8_mm.hf8_matmul(aq_n, s_int64, wq_n, ws_n, b_n)
    y_direct_nobias = hf8_mm.hf8_matmul(aq_n, s_int64, wq_n, ws_n, None)
    y_table = table.hifloat8_gemm(aq_n, s_int64, wq_n, ws_n, b_n)
    y_ref_nobias = ref_hf8.gemm(aq, torch.tensor([2.0], dtype=torch.float32), wq, ws, None)
    assert _rel_err(y_direct, y_ref) < 0.02 and _rel_err(y_table, y_ref) < 0.02
    assert _rel_err(y_direct_nobias, y_ref_nobias) < 0.02
    assert float(y_table.float().abs().max().item()) > 1.0

    assert not hf8_ops._pair_ok(aq_n, torch.tensor([1, 2], dtype=torch.int64, device=device), wq_n, ws_n)
    assert not hf8_ops._pair_ok(aq_n, torch.tensor([2], dtype=torch.int64), wq_n, ws_n)


@pytest.mark.parametrize("bias_kind", ["none", "bf16", "fp32"])
def test_internal_qparam_gemm_channels_and_bias(bias_kind):
    device = torch.device("npu:0")
    table = _table()
    torch.manual_seed(12)
    m, k, n = 128, 256, 96
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    w = torch.randn(n, k, dtype=torch.bfloat16)
    wq_cpu, ws_cpu = ref_hf8.quantize_weight(w, granularity="per_tensor")
    wq, ws = wq_cpu.to(device), ws_cpu.to(device)
    next_w = (wq, ws)

    aq, s_qp = hf8_mm.quantize_for_gemm(table, x, next_w, per_tensor=True)
    assert s_qp.dtype == torch.int64 and hf8_mm._is_internal_qparam(s_qp)

    norm_w = torch.ones(k, dtype=torch.bfloat16, device=device)
    aq_r, s_qp_r = hf8_mm.rmsnorm_quant_for_gemm(table, x, norm_w, 1e-6, next_w, per_tensor=True)
    assert s_qp_r.dtype == torch.int64 and hf8_mm._is_internal_qparam(s_qp_r)

    bias = None
    bias_cpu = None
    if bias_kind == "bf16":
        bias_cpu = torch.linspace(-1.5, 1.5, n, dtype=torch.bfloat16)
        bias = bias_cpu.to(device)
    elif bias_kind == "fp32":
        bias_cpu = torch.linspace(-1.5, 1.5, n, dtype=torch.float32)
        bias = bias_cpu.to(device)

    for q_in, s_in in ((aq, s_qp), (aq_r, s_qp_r)):
        combined = float(s_in.cpu().view(torch.float32)[0].item())
        y_ref = _ref_gemm_from_combined(q_in.cpu(), wq_cpu, ws_cpu, combined, bias_cpu)
        y_mm = hf8_mm.hf8_matmul(q_in, s_in, wq, ws, bias)
        y_priv = hf8_mm.hf8_matmul_qparam(q_in, s_in, wq, ws, bias)
        y_gemm = table.hifloat8_gemm(q_in, s_in, wq, ws, bias)
        y_ep = table.hifloat8_gemm_epilogue((q_in, s_in), (wq, ws), bias=bias)
        for y in (y_mm, y_priv, y_gemm, y_ep):
            assert torch.isfinite(y).all()
            assert _rel_err(y, y_ref) < 0.03

        a_scale_val = combined / float(ws_cpu.reshape(-1)[0].item())
        s_num = torch.tensor([a_scale_val], dtype=torch.float32)
        rm = torch.linspace(0.2, 1.2, m, dtype=torch.float32)
        res = torch.randn(m, n, dtype=torch.bfloat16) * 0.05
        y_ep_mr = table.hifloat8_gemm_epilogue(
            (q_in, s_in), (wq, ws), bias=bias,
            row_mask=rm.to(device), residual=res.to(device),
        )
        y_ep_ref = ref_hf8.gemm_epilogue(
            (q_in.cpu(), s_num), (wq_cpu, ws_cpu), bias=bias_cpu, row_mask=rm, residual=res,
        )
        assert _rel_err(y_ep_mr, y_ep_ref) < 0.04


def test_internal_qparam_nonpositive_combined_scale_bias_safe():
    device = torch.device("npu:0")
    torch.manual_seed(13)
    m, k, n = 128, 128, 64
    aq = torch.zeros((m, k), dtype=torch.uint8, device=device)
    w = torch.randn(n, k, dtype=torch.bfloat16)
    wq_cpu, ws_cpu = ref_hf8.quantize_weight(w, granularity="per_tensor")
    wq, ws = wq_cpu.to(device), ws_cpu.to(device)
    bias_cpu = torch.linspace(-2.0, 2.0, n, dtype=torch.bfloat16)
    bias = bias_cpu.to(device)

    for combined in (0.0, -0.5):
        s_qp = _qparam_for_combined(combined, device)
        y = hf8_mm.hf8_matmul(aq, s_qp, wq, ws, bias)
        assert torch.isfinite(y).all()
        assert float((y.cpu().float() - bias_cpu.float()).abs().max().item()) < 0.05

    x_zero = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
    aq_z, s_z = hf8_mm.dyn_pt_quant(x_zero, w_scale=ws)
    assert hf8_mm._is_internal_qparam(s_z)
    y_z = hf8_mm.hf8_matmul(aq_z, s_z, wq, ws, bias)
    assert torch.isfinite(y_z).all()
    assert float((y_z.cpu().float() - bias_cpu.float()).abs().max().item()) < 0.05


def test_internal_qparam_graph_capture_recomputes_from_memory():
    device = torch.device("npu:0")
    torch.manual_seed(14)
    m, k, n = 128, 256, 96
    w = torch.randn(n, k, dtype=torch.bfloat16)
    wq_cpu, ws_cpu = ref_hf8.quantize_weight(w, granularity="per_tensor")
    wq, ws = wq_cpu.to(device), ws_cpu.to(device)
    x = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    aq, s_qp = hf8_mm.dyn_pt_quant(x, w_scale=ws)
    assert hf8_mm._is_internal_qparam(s_qp)
    aq_orig = aq.clone()
    bias_cpu = torch.randn(n, dtype=torch.bfloat16) * 0.5
    bias = bias_cpu.to(device)

    for _ in range(3):
        hf8_mm.hf8_matmul(aq_orig, s_qp, wq, ws, bias)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        y_cap = hf8_mm.hf8_matmul(aq_orig, s_qp, wq, ws, bias)
    graph.replay()
    torch.npu.synchronize()
    combined1 = float(s_qp.cpu().view(torch.float32)[0].item())
    y_ref1 = _ref_gemm_from_combined(aq_orig.cpu(), wq_cpu, ws_cpu, combined1, bias_cpu)
    assert _rel_err(y_cap, y_ref1) < 0.03

    new_qparam = _qparam_for_combined(combined1 * 1.75, device)
    s_qp.copy_(new_qparam)
    assert hf8_mm._is_internal_qparam(s_qp)
    graph.replay()
    torch.npu.synchronize()
    y_ref2 = _ref_gemm_from_combined(aq_orig.cpu(), wq_cpu, ws_cpu, combined1 * 1.75, bias_cpu)
    assert _rel_err(y_cap, y_ref2) < 0.03
    assert _rel_err(y_cap, y_ref1) > 0.1


@pytest.mark.parametrize("use_bias", [False, True])
def test_numeric_fp32_scale_graph_capture_recomputes_qparam_and_bias(use_bias):
    device = torch.device("npu:0")
    torch.manual_seed(15)
    m, k, n = 128, 256, 96
    x = torch.randn(m, k, dtype=torch.bfloat16) * 0.5
    w = torch.randn(n, k, dtype=torch.bfloat16)
    a_s0 = 0.02
    aq, _ = ref_hf8.quantize(x, scale=a_s0, per_tensor=True)
    wq_cpu, ws_cpu = ref_hf8.quantize_weight(w, granularity="per_tensor")
    bias_cpu = torch.linspace(-1.0, 1.0, n, dtype=torch.bfloat16) if use_bias else None

    aq_n, wq_n, ws_n = aq.to(device), wq_cpu.to(device), ws_cpu.to(device)
    bias_n = bias_cpu.to(device) if bias_cpu is not None else None
    a_s = torch.tensor([a_s0], dtype=torch.float32, device=device)

    for _ in range(3):
        hf8_mm.hf8_matmul(aq_n, a_s, wq_n, ws_n, bias_n)
    torch.npu.synchronize()
    assert hf8_mm._static_mm_cache_hit(wq_n, ws_n, a_s, bias_n)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        y_cap = hf8_mm.hf8_matmul(aq_n, a_s, wq_n, ws_n, bias_n)

    graph.replay()
    torch.npu.synchronize()
    y_ref1 = ref_hf8.gemm(aq, torch.tensor([a_s0], dtype=torch.float32), wq_cpu, ws_cpu, bias_cpu)
    assert _rel_err(y_cap, y_ref1) < 0.02

    a_s1 = 0.03125
    a_s.copy_(torch.tensor([a_s1], dtype=torch.float32, device=device))
    graph.replay()
    torch.npu.synchronize()
    y_ref2 = ref_hf8.gemm(aq, torch.tensor([a_s1], dtype=torch.float32), wq_cpu, ws_cpu, bias_cpu)
    assert _rel_err(y_cap, y_ref2) < 0.02
    assert _rel_err(y_cap, y_ref1) > 0.1


def test_inference_mode_hf8_matmul_non_smallm_updates_on_copy():
    device = torch.device("npu:0")
    torch.manual_seed(16)
    m, k, n = 128, 256, 96
    x_cpu = torch.randn(m, k, dtype=torch.bfloat16) * 0.5
    w_cpu = torch.randn(n, k, dtype=torch.bfloat16)
    a_s0 = 0.02
    aq_cpu, _ = ref_hf8.quantize(x_cpu, scale=a_s0, per_tensor=True)
    wq_cpu, ws_cpu = ref_hf8.quantize_weight(w_cpu, granularity="per_tensor")
    bias_cpu = torch.randn(n, dtype=torch.bfloat16) * 0.2

    with torch.inference_mode():
        aq_n = aq_cpu.to(device)
        wq_n = wq_cpu.to(device)
        ws_n = ws_cpu.to(device)
        a_s = torch.tensor([a_s0], dtype=torch.float32, device=device)
        bias_n = bias_cpu.to(device)

        def reset_all():
            wq_n.copy_(wq_cpu.to(device))
            ws_n.copy_(ws_cpu.to(device))
            a_s.copy_(torch.tensor([a_s0], dtype=torch.float32, device=device))
            bias_n.copy_(bias_cpu.to(device))

        for field in ("a_s", "w_s", "bias", "w_q"):
            reset_all()
            torch.npu.synchronize()
            y_pre = hf8_mm.hf8_matmul(aq_n, a_s, wq_n, ws_n, bias_n).cpu().clone()
            y_ref_pre = ref_hf8.gemm(aq_cpu, torch.tensor([a_s0]), wq_cpu, ws_cpu, bias_cpu)
            assert _rel_err(y_pre, y_ref_pre) < 0.03

            if field == "a_s":
                a_s.copy_(torch.tensor([0.035], dtype=torch.float32, device=device))
            elif field == "w_s":
                ws_n.copy_((ws_cpu * 1.5).to(device))
            elif field == "bias":
                bias_n.copy_((bias_cpu * -2.0).to(device))
            else:
                wq_n.copy_((wq_cpu % 100 + 1).to(device))

            y_new = hf8_mm.hf8_matmul(aq_n, a_s, wq_n, ws_n, bias_n)
            y_ref = ref_hf8.gemm(aq_n.cpu(), a_s.cpu(), wq_n.cpu(), ws_n.cpu(), bias_n.cpu())
            assert _rel_err(y_new, y_ref) < 0.03
            assert _rel_err(y_new.cpu(), y_pre) > 0.01

    # Mixed residency: non-inference w_q with inference w_scales must also see w_scales updates.
    wq_norm = wq_cpu.to(device)
    with torch.inference_mode():
        ws_inf = ws_cpu.to(device)
    s_before = hf8_mm.prepare_weight(wq_norm, ws_inf)[1].clone()
    with torch.inference_mode():
        ws_inf.copy_(ws_cpu.to(device) * 2.0)
    s_after = hf8_mm.prepare_weight(wq_norm, ws_inf)[1]
    assert torch.allclose(s_before.cpu(), ws_cpu.reshape(1))
    assert torch.allclose(s_after.cpu(), ws_cpu.reshape(1) * 2.0)


def test_cached_inv_scale_bits_inference_updates():
    device = torch.device("npu:0")
    with torch.inference_mode():
        out_s = torch.tensor([0.05], dtype=torch.float32, device=device)
        assert hf8_mm.cached_inv_scale_bits(out_s) == hf8_mm.float_bits(20.0)
        out_s.copy_(torch.tensor([0.25], dtype=torch.float32, device=device))
        assert hf8_mm.cached_inv_scale_bits(out_s) == hf8_mm.float_bits(4.0)
        for bad in (0.0, -0.05, 1e-15):
            out_s.copy_(torch.tensor([bad], dtype=torch.float32, device=device))
            assert hf8_mm.cached_inv_scale_bits(out_s) == 0


def test_cube_action_splitkv_out_scale_dynamic_and_static_npu():
    device = torch.device("npu:0")
    torch.manual_seed(21)
    q_bf = torch.randn(1, 8, 16, 256, dtype=torch.bfloat16)
    k_bf = torch.randn(1, 2, 128, 256, dtype=torch.bfloat16)
    v_bf = torch.randn(1, 2, 128, 256, dtype=torch.bfloat16)
    q_u8, q_s = ref_hf8.quantize(q_bf, per_tensor=True)
    k_u8, k_s = ref_hf8.quantize(k_bf, per_tensor=True)
    v_u8, v_s = ref_hf8.quantize(v_bf, per_tensor=True)
    q_n, k_n, v_n = q_u8.to(device), k_u8.to(device), v_u8.to(device)
    qs_n, ks_n, vs_n = q_s.to(device), k_s.to(device), v_s.to(device)
    gate_n = (torch.randn(16, 2048, dtype=torch.bfloat16) * 0.5).to(device)

    out_thd = hf8_ops.hifloat8_cube_action_splitkv(
        q_n, None, k_n, v_n, ks_n, vs_n, gate_n,
        seq_len=128, q_scale=qs_n, emit_hf8=False,
    )
    assert out_thd.shape == (16, 2048) and torch.isfinite(out_thd).all()
    assert float(out_thd.float().abs().max().item()) > 1e-3
    out_ref = out_thd.cpu()

    for s_val in (0.0, -0.05, 1e-15):
        out_s = torch.tensor([s_val], dtype=torch.float32, device=device)
        q, s = hf8_ops.hifloat8_cube_action_splitkv(
            q_n, None, k_n, v_n, ks_n, vs_n, gate_n,
            seq_len=128, q_scale=qs_n, emit_hf8=True, out_scale=out_s,
        )
        assert tuple(q.shape) == (16, 2048) and tuple(s.shape) == (16,)
        deq = ref_hf8.dequantize(q.cpu(), s.cpu())
        assert torch.isfinite(deq).all()
        assert _rel_err(deq, out_ref) < 0.08

    out_static = torch.tensor([0.05], dtype=torch.float32, device=device)
    q_s_out, s_out = hf8_ops.hifloat8_cube_action_splitkv(
        q_n, None, k_n, v_n, ks_n, vs_n, gate_n,
        seq_len=128, q_scale=qs_n, emit_hf8=True, out_scale=out_static,
    )
    assert tuple(s_out.shape) == (1,) and torch.equal(s_out, out_static)
    assert torch.isfinite(ref_hf8.dequantize(q_s_out.cpu(), s_out.cpu())).all()

    # Pre-warmed static out_scale hits cache during real NPUGraph capture (no D2H sync).
    warm_out = torch.tensor([0.05], dtype=torch.float32, device=device)
    assert hf8_mm.cached_inv_scale_bits(warm_out) == hf8_mm.float_bits(20.0)
    sink = torch.empty_like(warm_out)
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        captured_bits = hf8_mm.cached_inv_scale_bits(warm_out)
        sink.copy_(warm_out)
    g.replay()
    torch.npu.synchronize()
    assert captured_bits == hf8_mm.float_bits(20.0) and torch.equal(sink, warm_out)


def test_static_scalar_quant_slice_isolation_and_precision_npu():
    device = torch.device("npu:0")
    torch.manual_seed(22)
    x_bf = torch.randn(8, 100, dtype=torch.bfloat16) * 2.0  # cols % 32 != 0 -> npu_quantize branch
    x_bf_n = x_bf.to(device)
    s_all = torch.tensor([0.4, 0.1], dtype=torch.float32, device=device)

    q0, s0 = hf8_ops.hifloat8_quantize(x_bf_n, scale=s_all[0:1], per_tensor=True)
    q1, s1 = hf8_ops.hifloat8_quantize(x_bf_n, scale=s_all[1:2], per_tensor=True)
    ref0 = ref_hf8.dequantize(*ref_hf8.quantize(x_bf, scale=0.4, per_tensor=True))
    ref1 = ref_hf8.dequantize(*ref_hf8.quantize(x_bf, scale=0.1, per_tensor=True))
    assert _rel_err(ref_hf8.dequantize(q0.cpu(), s0.cpu()), ref0) < 0.05
    assert _rel_err(ref_hf8.dequantize(q1.cpu(), s1.cpu()), ref1) < 0.05
    assert not torch.equal(q0.cpu(), q1.cpu())

    # fp16 skips AOT bf16 static kernel and uses FP32 safe_s on non-power-of-two scale.
    x_fp16 = torch.randn(8, 64, dtype=torch.float16)
    x_fp16_n = x_fp16.to(device)
    q_np, s_np = hf8_ops.hifloat8_quantize(
        x_fp16_n, scale=torch.tensor([0.0123456], dtype=torch.float32, device=device), per_tensor=True,
    )
    ref_np = ref_hf8.dequantize(*ref_hf8.quantize(x_fp16, scale=0.0123456, per_tensor=True))
    assert s_np.dtype == torch.float32 and abs(float(s_np.item()) - 0.0123456) < 1e-7
    assert _rel_err(ref_hf8.dequantize(q_np.cpu(), s_np.cpu()), ref_np) < 0.05

    # Inference scale slice updated via copy_() must recompute safe_s through public hifloat8_quantize.
    with torch.inference_mode():
        s_buf_inf = torch.tensor([0.4, 0.3], dtype=torch.float32, device=device)
        q_i1, _ = hf8_ops.hifloat8_quantize(x_fp16_n, scale=s_buf_inf[0], per_tensor=True)
        s_slice = s_buf_inf[0:1]
        s_slice.copy_(torch.tensor([0.2], dtype=torch.float32, device=device))
        q_i2, s_i2 = hf8_ops.hifloat8_quantize(x_fp16_n, scale=s_slice, per_tensor=True)
    assert float(s_i2.item()) == pytest.approx(0.2)
    assert not torch.equal(q_i1.cpu(), q_i2.cpu())
    ref_i2 = ref_hf8.dequantize(*ref_hf8.quantize(x_fp16, scale=0.2, per_tensor=True))
    assert _rel_err(ref_hf8.dequantize(q_i2.cpu(), s_i2.cpu()), ref_i2) < 0.05


def _check_kvcache_bias_rope_fallback(device, tagged_qparam: bool, q_bnsd: bool):
    torch.manual_seed(17)
    m, k, heads, kv_heads, head_dim = 16, 256, 8, 2, 64
    q_dim, kv_dim = heads * head_dim, kv_heads * head_dim
    n = q_dim + 2 * kv_dim
    l_cap, start = 64, 5
    rot_half = head_dim // 2

    x_cpu = torch.randn(m, k, dtype=torch.bfloat16) * 0.5
    w_cpu = torch.randn(n, k, dtype=torch.bfloat16)
    a_s0 = 0.015625
    aq_cpu, _ = ref_hf8.quantize(x_cpu, scale=a_s0, per_tensor=True)
    wq_cpu, ws_cpu = ref_hf8.quantize_weight(w_cpu, granularity="per_tensor")
    bias_cpu = torch.randn(n, dtype=torch.bfloat16) * 0.3
    pos = torch.arange(start, start + m, dtype=torch.float32).unsqueeze(1)
    freqs = torch.exp(-torch.linspace(0, 3, rot_half, dtype=torch.float32)).unsqueeze(0)
    ang = pos * freqs
    cos_cpu, sin_cpu = ang.cos(), ang.sin()

    w_n = (wq_cpu.to(device), ws_cpu.to(device))
    if tagged_qparam:
        combined = a_s0 * float(ws_cpu.reshape(-1)[0].item())
        s_arg = _qparam_for_combined(combined, device)
    else:
        s_arg = torch.tensor([a_s0], dtype=torch.float32, device=device)
    x_n = (aq_cpu.to(device), s_arg)

    keys_full = torch.full((kv_heads, l_cap * 2, head_dim), -9.0, dtype=torch.bfloat16, device=device)
    vals_full = torch.full((kv_heads, l_cap * 2, head_dim), -7.0, dtype=torch.bfloat16, device=device)
    keys, values = keys_full[:, :l_cap], vals_full[:, :l_cap]
    assert not keys.is_contiguous() and not values.is_contiguous()
    keys_before = keys.clone()
    vals_before = values.clone()

    result = hf8_ops.hifloat8_qkv_rope_epilogue.kvcache_bias_rope(
        x_n, w_n, bias_cpu.to(device), cos_cpu.to(device), sin_cpu.to(device),
        keys, values, heads, kv_heads, head_dim, start=start, q_bnsd=q_bnsd,
    )

    if tagged_qparam:
        c_actual = float(s_arg.cpu().view(torch.float32)[0].item())
        y_mm = _ref_gemm_from_combined(aq_cpu, wq_cpu, ws_cpu, c_actual, None).float() + bias_cpu.float()
    else:
        y_mm = ref_hf8.gemm(aq_cpu, torch.tensor([a_s0]), wq_cpu, ws_cpu, None).float() + bias_cpu.float()
    q_raw, k_raw, v_raw = y_mm.split((q_dim, kv_dim, kv_dim), dim=-1)
    q_exp, k_exp = ref_rope_full(
        q_raw.view(1, m, heads, head_dim),
        k_raw.view(1, m, kv_heads, head_dim),
        cos_cpu.reshape(1, m, rot_half),
        sin_cpu.reshape(1, m, rot_half),
        2 * rot_half,
    )

    if q_bnsd:
        assert isinstance(result, tuple) and len(result) == 3
        q_rot, k_arg, v_arg = result
        assert q_rot.shape == (1, m, heads, head_dim)
        assert k_arg.shape == (1, l_cap, kv_heads, head_dim)
        assert v_arg.shape == (1, l_cap, kv_heads, head_dim)
    else:
        q_rot = result
        assert q_rot.shape == (1, m, heads, head_dim)
    assert _rel_err(q_rot, q_exp) < 0.04

    k_slice = keys[:, start : start + m].cpu()
    v_slice = values[:, start : start + m].cpu()
    assert _rel_err(k_slice, k_exp[0].transpose(0, 1)) < 0.04
    assert _rel_err(v_slice, v_raw.view(m, kv_heads, head_dim).transpose(0, 1)) < 0.04
    assert torch.equal(keys[:, :start].cpu(), keys_before[:, :start].cpu())
    assert torch.equal(keys[:, start + m :].cpu(), keys_before[:, start + m :].cpu())
    assert torch.equal(vals_before[:, :start].cpu(), values[:, :start].cpu())


@pytest.mark.parametrize("tagged_qparam", [False, True])
@pytest.mark.parametrize("q_bnsd", [False, True])
def test_kvcache_bias_rope_fallback_gqa_bias_and_qparam(tagged_qparam, q_bnsd):
    _check_kvcache_bias_rope_fallback(torch.device("npu:0"), tagged_qparam, q_bnsd)
