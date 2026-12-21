"""Layer 1 Ascend MXFP8 and batched action QKV contract tests."""

from __future__ import annotations

from contextlib import contextmanager
import inspect
from types import SimpleNamespace

import pytest
import torch

from xinfer.ops.backends.ascend import _native, cann_action, gemm as ascend_gemm, mxfp8 as ascend_mxfp8
from xinfer.ops.layout import mxfp8 as layout
from xinfer.ops.reference import gemm as ref_gemm, mxfp8 as ref_mxfp8


def _has_live_npu_mxfp8() -> bool:
    if not ascend_mxfp8._HAS_MXFP8:
        return False
    npu_mod = getattr(torch, "npu", None)
    return bool(npu_mod is not None and callable(getattr(npu_mod, "is_available", None)) and npu_mod.is_available())


def _fake_swizzle_reference(mx_scale: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """Reference SWIZZLE_32_4_4 packing via xinfer.ops.layout.mxfp8.scale_offsets."""
    blocks = k // layout.BLOCK
    mx_2d = mx_scale.view(rows, mx_scale.shape[1] * 2)[:, :blocks]
    out = torch.zeros(layout.scale_elements(rows, k), dtype=torch.uint8)
    offsets = layout.scale_offsets(rows, k)[:, :blocks]
    out[offsets.reshape(-1)] = mx_2d.reshape(-1)
    return out


@pytest.mark.parametrize(("rows", "k"), [(1, 128), (37, 384), (128, 128), (129, 1024), (256, 2048)])
def test_swizzle_32_4_4_pack_and_unpack_bit_exact_on_cpu(monkeypatch, rows, k):
    """_pack_swizzle and _unpack_swizzle must round-trip bit-exactly against layout.scale_offsets."""
    monkeypatch.setattr(_native, "launch_kernel", lambda *args, **kwargs: False)
    blocks = k // layout.BLOCK
    blocks_half = (blocks + 1) // 2
    g = torch.Generator().manual_seed(rows * 31 + k)
    mx_scale = torch.randint(0, 255, (rows, blocks_half, 2), dtype=torch.uint8, generator=g)
    if blocks % 2:
        mx_scale[:, -1, 1] = 0

    packed = ascend_mxfp8._pack_swizzle(mx_scale, rows, k)
    expected = _fake_swizzle_reference(mx_scale, rows, k)
    assert packed.dtype == torch.uint8
    assert packed.numel() == layout.scale_elements(rows, k)
    assert torch.equal(packed, expected)

    # Strip cached raw pointer metadata to test the pure SWIZZLE_32_4_4 unpack permutation.
    raw_packed = packed.clone()
    unpacked = ascend_mxfp8._unpack_swizzle(raw_packed, rows, k)
    assert tuple(unpacked.shape) == (rows, blocks_half, 2)
    assert torch.equal(unpacked, mx_scale)


def test_mxfp8_quantize_unswizzled_scope_contract(monkeypatch):
    """unswizzled_scope skips SWIZZLE_32_4_4 packing, cleans up on error, and restores swizzling outside."""
    scope = getattr(ascend_mxfp8.mxfp8_quantize, "unswizzled_scope", None)
    assert callable(scope)
    assert not ascend_mxfp8._in_unswizzled_scope()

    pack_calls: list[tuple[int, int]] = []
    orig_pack = ascend_mxfp8._pack_swizzle

    def tracking_pack(mx_scale, rows, k):
        pack_calls.append((rows, k))
        return orig_pack(mx_scale, rows, k)

    monkeypatch.setattr(_native, "launch_kernel", lambda *args, **kwargs: False)
    monkeypatch.setattr(ascend_mxfp8, "_pack_swizzle", tracking_pack)

    rows, k = 19, 256
    mx_raw = torch.randint(1, 200, (rows, (k // layout.BLOCK + 1) // 2, 2), dtype=torch.uint8)

    outside = ascend_mxfp8._finalize_scale(mx_raw, rows, k)
    assert outside.ndim == 1 and outside.numel() == layout.scale_elements(rows, k)
    assert pack_calls == [(rows, k)]

    with scope():
        assert ascend_mxfp8._in_unswizzled_scope()
        with scope():
            inside = ascend_mxfp8._finalize_scale(mx_raw, rows, k)
            assert inside is mx_raw
            assert ascend_mxfp8._is_raw_mx_scale(inside, rows, k)
            assert ascend_mxfp8._unpack_swizzle(inside, rows, k) is mx_raw
        assert ascend_mxfp8._in_unswizzled_scope()
    assert not ascend_mxfp8._in_unswizzled_scope()
    assert pack_calls == [(rows, k)]

    with pytest.raises(RuntimeError, match="boom"):
        with scope():
            assert ascend_mxfp8._in_unswizzled_scope()
            raise RuntimeError("boom")
    assert not ascend_mxfp8._in_unswizzled_scope()


def test_mxfp8_add_rms_norm_quantize_ascend_adapter_contract(monkeypatch):
    """Ascend mxfp8_add_rms_norm_quantize shapes outputs and honors unswizzled_scope."""
    x = torch.randn(2, 5, 128, dtype=torch.bfloat16)
    residual = torch.randn(2, 5, 128, dtype=torch.bfloat16)
    weight = torch.randn(128, dtype=torch.bfloat16)

    # CPU tensors must be rejected by the NPU support predicate.
    assert not ascend_mxfp8._add_rmsnorm_quant_supported(x, residual, weight, 1e-6)

    fake_q = torch.zeros(2, 5, 128, dtype=torch.float8_e4m3fn)
    fake_x_out = (x.float() + residual.float()).bfloat16()
    fake_mx = torch.randint(1, 200, (2, 5, 2, 2), dtype=torch.uint8)
    calls = []

    def fake_add_rms_quant(x_in, res_in, w_in, *, epsilon, scale_alg, round_mode, dst_type):
        calls.append((tuple(x_in.shape), tuple(res_in.shape), tuple(w_in.shape), epsilon, scale_alg, round_mode))
        return fake_q, fake_x_out, fake_mx, None

    fake_torch_npu = SimpleNamespace(npu_add_rms_norm_dynamic_mx_quant=fake_add_rms_quant)
    monkeypatch.setattr(ascend_mxfp8, "torch_npu", fake_torch_npu)
    monkeypatch.setattr(ascend_mxfp8, "_E4M3_DTYPE", torch.float8_e4m3fn)
    monkeypatch.setattr(_native, "launch_kernel", lambda *args, **kwargs: False)

    x_out, (q_swizzled, s_swizzled) = ascend_mxfp8.mxfp8_add_rms_norm_quantize.__wrapped__(x, residual, weight, 1e-6)
    assert x_out is fake_x_out
    assert q_swizzled.shape == (10, 128)
    assert s_swizzled.shape == (layout.scale_elements(10, 128),)
    assert torch.equal(s_swizzled, _fake_swizzle_reference(fake_mx.reshape(10, 2, 2), 10, 128))

    with ascend_mxfp8.mxfp8_quantize.unswizzled_scope():
        x_out2, (q_raw, s_raw) = ascend_mxfp8.mxfp8_add_rms_norm_quantize.__wrapped__(x, residual, weight, 1e-6)
        assert x_out2 is fake_x_out
        assert q_raw.shape == (10, 128)
        assert s_raw.shape == (10, 2, 2)
        assert torch.equal(s_raw, fake_mx.reshape(10, 2, 2))
    assert len(calls) == 2


def test_qkv_norm_rope_kvcache_batch_signature_and_guards(monkeypatch):
    """qkv_norm_rope_kvcache.batch keeps the exact 13-arg signature and declines unsupported shapes."""
    single_params = [
        p for p in inspect.signature(cann_action.CannAction.qkv_norm_rope_kvcache).parameters if p != "self"
    ]
    batch_params = [
        p for p in inspect.signature(cann_action.CannAction.qkv_norm_rope_kvcache_batch).parameters if p != "self"
    ]
    assert len(batch_params) == len(single_params) == 13
    assert batch_params[1:4] == single_params[1:4] == ["weight", "q_weight", "k_weight"]
    assert batch_params[8:] == single_params[8:] == ["start", "num_heads", "num_kv_heads", "head_dim", "eps"]

    def fake_accum(x_in, w_in):
        @contextmanager
        def _ctx():
            yield x_in.float() @ w_in.float().t()

        return _ctx()

    action = cann_action.CannAction(
        fake_accum, precision="bf16-split2", use_ada_rms=False, use_qk_rms=False, use_rope=False
    )
    monkeypatch.setattr(cann_action, "_qkv_2b_cache_finish_pair", lambda: (lambda *a: 0, lambda: b""))

    b, m, k, n, h, kv, d = 2, 16, 1024, 5120, 8, 2, 256
    x = torch.randn((b, m, k), dtype=torch.bfloat16)
    w = torch.randn((n, k), dtype=torch.bfloat16) * 0.02
    qw, kw = torch.randn((d,), dtype=torch.bfloat16), torch.randn((d,), dtype=torch.bfloat16)
    angles = torch.randn((b, m, 32))
    cos, sin = angles.cos(), angles.sin()
    kc = torch.zeros((b, kv, 64, d), dtype=torch.bfloat16)
    vc = torch.zeros((b, kv, 64, d), dtype=torch.bfloat16)

    # Absent native finish symbol -> declines cleanly; present -> enabled by default without env flags.
    monkeypatch.setattr(cann_action, "_qkv_2b_cache_finish_pair", lambda: None)
    assert action.qkv_norm_rope_kvcache_batch(x, w, qw, kw, cos, sin, kc, vc, 12, h, kv, d, 1e-6) is None

    monkeypatch.setattr(cann_action, "_qkv_2b_cache_finish_pair", lambda: (lambda *a: 0, lambda: b""))
    assert action.qkv_norm_rope_kvcache_batch(
        x[:1], w, qw, kw, cos[:1], sin[:1], kc[:1], vc[:1], 12, h, kv, d, 1e-6
    ) is None
    assert action.qkv_norm_rope_kvcache_batch(x[0], w, qw, kw, cos, sin, kc, vc, 12, h, kv, d, 1e-6) is None
    assert action.qkv_norm_rope_kvcache_batch(
        x[:, :8].contiguous(), w, qw, kw, cos[:, :8].contiguous(), sin[:, :8].contiguous(),
        kc, vc, 12, h, kv, d, 1e-6,
    ) is None
    assert action.qkv_norm_rope_kvcache_batch(x, w, qw, kw, cos, sin, kc, vc, 12, h, kv, d, 1e-5) is None
    assert action.qkv_norm_rope_kvcache_batch(x, w, qw, kw, cos.bfloat16(), sin, kc, vc, 12, h, kv, d, 1e-6) is None
    assert action.qkv_norm_rope_kvcache_batch(
        x, w, qw, kw, cos, sin, kc.transpose(1, 2), vc, 12, h, kv, d, 1e-6
    ) is None

    # Positive execution path with mocked kernel launch matching reference semantics.
    launched = []

    def fake_launch_kernel(name, tensors, scalars):
        assert name == "gemm_qkv_2b_norm_gate_cache_bnsdq"
        qb, gb, kb, vb, yb, qf, kf, cb, sb = tensors
        m_val, cache_len, start_i = scalars
        assert (m_val, cache_len, start_i) == (16, 64, 12)
        assert tuple(qb.shape) == (1, 8, 16, 256)
        assert tuple(gb.shape) == (1, 16, 2048)
        assert tuple(kb.shape) == (2, 64, 256)
        assert tuple(yb.shape) == (16, 5120)
        launched.append(scalars)
        packed = ref_gemm._qk_norm_rope_kvcache(
            yb, torch.bfloat16, qf - 1.0, kf - 1.0, cb, sb, kb, vb, start_i, h, kv, d, 1e-6
        )
        qb[0].copy_(packed[:, : h * d].view(m_val, h, d).transpose(0, 1))
        gb[0].copy_(packed[:, h * d :])
        return True

    monkeypatch.setattr(torch, "npu", SimpleNamespace(
        is_current_stream_capturing=lambda: False,
        current_stream=lambda _dev: SimpleNamespace(npu_stream=1),
    ), raising=False)
    monkeypatch.setattr(_native, "launch_kernel", fake_launch_kernel)

    q_bnsd, gate = action.qkv_norm_rope_kvcache_batch(x, w, qw, kw, cos, sin, kc, vc, 12, h, kv, d, 1e-6)
    assert len(launched) == b
    assert tuple(q_bnsd.shape) == (b, h, m, d) and q_bnsd.dtype == torch.bfloat16
    assert tuple(gate.shape) == (b, m, h * d) and gate.dtype == torch.bfloat16

    for bi in range(b):
        kc_ref = torch.zeros_like(kc[bi])
        vc_ref = torch.zeros_like(vc[bi])
        ref_packed = ref_gemm.qkv_norm_rope_kvcache(
            x[bi], w, qw, kw, cos[bi], sin[bi], kc_ref, vc_ref, 12, h, kv, d, 1e-6
        )
        ref_q, ref_gate = ref_packed[:, : h * d], ref_packed[:, h * d :]
        got_q = q_bnsd[bi].transpose(0, 1).reshape(m, h * d)
        torch.testing.assert_close(got_q.float(), ref_q.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(gate[bi].float(), ref_gate.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(kc[bi].float(), kc_ref.float(), atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(vc[bi].float(), vc_ref.float(), atol=2e-2, rtol=2e-2)

    # Verify gemm.py exposes .batch when cann_action exposes qkv_norm_rope_kvcache_batch.
    assert callable(getattr(ascend_gemm.cann_action, "qkv_norm_rope_kvcache_batch", None)) or (
        ascend_gemm.cann_action is None
    )


@pytest.mark.skipif(not _has_live_npu_mxfp8(), reason="requires live Ascend NPU with MXFP8 support")
@pytest.mark.parametrize(("rows", "k"), [(1, 128), (37, 1024), (128, 128), (129, 1024), (256, 2048)])
def test_live_npu_swizzle_32_4_4_and_mxfp8_quantize_bit_exact(rows, k):
    """Live NPU pack_swizzle_32_4_4_u32 and mxfp8_quantize produce bit-exact SWIZZLE_32_4_4 scales."""
    blocks_half = (k // layout.BLOCK + 1) // 2
    g = torch.Generator().manual_seed(rows * 17 + k)
    mx_cpu = torch.randint(0, 255, (rows, blocks_half, 2), dtype=torch.uint8, generator=g)
    swizzled_npu = ascend_mxfp8._pack_swizzle(mx_cpu.to("npu:0"), rows, k)
    assert torch.equal(swizzled_npu.cpu(), _fake_swizzle_reference(mx_cpu, rows, k))

    x_cpu = (torch.randn(rows, k, generator=g) * 0.5).bfloat16()
    q_npu, s_npu = ascend_mxfp8.mxfp8_quantize(x_cpu.to("npu:0"))
    assert s_npu.numel() == layout.scale_elements(rows, k)
    deq_npu = ref_mxfp8.dequantize(q_npu.cpu(), s_npu.cpu())
    q_ref, s_ref = ref_mxfp8.quantize(x_cpu)
    deq_ref = ref_mxfp8.dequantize(q_ref, s_ref)
    assert float((deq_npu - deq_ref).norm() / deq_ref.norm().clamp_min(1e-12)) < 0.05


@pytest.mark.skipif(not _has_live_npu_mxfp8(), reason="requires live Ascend NPU with MXFP8 support")
def test_live_npu_mxfp8_add_rms_norm_quantize_and_unswizzled_scope():
    """Live NPU mxfp8_add_rms_norm_quantize and unswizzled_scope match reference and swizzled GEMM."""
    torch.manual_seed(42)
    x_cpu = torch.randn(1, 32, 1024, dtype=torch.bfloat16) * 0.5
    res_cpu = torch.randn(1, 32, 1024, dtype=torch.bfloat16) * 0.5
    w_cpu = (1.0 + 0.1 * torch.randn(1024)).bfloat16()

    ref_sum, (ref_q, ref_s) = ref_mxfp8.add_rms_norm_quantize(x_cpu, res_cpu, w_cpu, 1e-6)
    npu_sum, (npu_q, npu_s) = ascend_mxfp8.mxfp8_add_rms_norm_quantize(
        x_cpu.to("npu:0"), res_cpu.to("npu:0"), w_cpu.to("npu:0"), 1e-6
    )
    torch.testing.assert_close(npu_sum.cpu().float(), ref_sum.float(), atol=2e-2, rtol=2e-2)
    deq_npu = ref_mxfp8.dequantize(npu_q.cpu(), npu_s.cpu())
    deq_ref = ref_mxfp8.dequantize(ref_q, ref_s)
    assert float((deq_npu - deq_ref).norm() / deq_ref.norm().clamp_min(1e-12)) < 0.05

    w_mat = (torch.randn(128, 1024) * 0.03).bfloat16()
    wq_ref, ws_ref = ref_mxfp8.quantize(w_mat)
    w_pair = (wq_ref.to("npu:0"), ws_ref.to("npu:0"))
    x2 = x_cpu.reshape(32, 1024).to("npu:0")
    sw_pair = ascend_mxfp8.mxfp8_quantize(x2)
    with ascend_mxfp8.mxfp8_quantize.unswizzled_scope():
        raw_pair = ascend_mxfp8.mxfp8_quantize(x2)
        assert raw_pair[1].shape == (32, 16, 2)
        y_raw = ascend_mxfp8.mxfp8_gemm_epilogue(raw_pair, w_pair)
    y_sw = ascend_mxfp8.mxfp8_gemm_epilogue(sw_pair, w_pair)
    assert torch.equal(y_raw.cpu(), y_sw.cpu())
