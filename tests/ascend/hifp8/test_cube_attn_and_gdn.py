"""Live Ascend NPU tests for Cube attention kernels, attention caches, scale packing and GDN envelopes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from xinfer import ops
from xinfer.ops.backends.ascend import _native
from xinfer.ops.backends.ascend.hifp8 import attn as hf8_attn, matmul as hf8_mm, ops as hf8_ops
from xinfer.ops.reference import hifloat8 as ref_hf8
from xinfer.platforms import resolve_platform


def _npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available() and _native.enabled() and hf8_ops._HAS_HF8


pytestmark = pytest.mark.skipif(not _npu_available(), reason="requires Ascend 950DT NPU with HiFloat8 support")


def _table():
    return ops.registry.build_table(resolve_platform("npu:0"))


def _rel_err(got: torch.Tensor, want: torch.Tensor) -> float:
    g, w = got.float().cpu(), want.float().cpu()
    return float((g - w).norm() / w.norm().clamp_min(1e-8))


def _cos_sim(got: torch.Tensor, want: torch.Tensor) -> float:
    g = got.float().cpu().reshape(-1)
    w = want.float().cpu().reshape(-1)
    return float(torch.dot(g, w) / (g.norm() * w.norm()).clamp_min(1e-12))


def _pollute_l1(dev):
    # Leave real residual bytes (including 0x80/0x6f patterns from bf16 encodings) in L1 before Cube calls.
    a = torch.full((512, 512), 1.0, dtype=torch.bfloat16, device=dev)
    b = torch.full((512, 512), 1.0, dtype=torch.bfloat16, device=dev)
    torch.matmul(a, b)


def _action_ref(q_u8, k_u8, v_u8, k_s: float, v_s: float, row_s, gate_thd, l_val: int, vis, p_s_val: float,
                attn_scale: float):
    sq = q_u8.shape[2]
    q_hat = ref_hf8.dequantize(q_u8, torch.ones(1, dtype=torch.float32)) * row_s.view(1, 1, sq, 1)
    ks = torch.tensor([k_s], dtype=torch.float32)
    vs = torch.tensor([v_s], dtype=torch.float32)
    k_hat = ref_hf8.dequantize(k_u8[:, :, :l_val], ks).repeat_interleave(4, dim=1)
    v_hat = ref_hf8.dequantize(v_u8[:, :, :l_val], vs).repeat_interleave(4, dim=1)
    scores = (q_hat @ k_hat.transpose(-1, -2)) * attn_scale
    vis4 = vis.view(1, 1, sq, l_val)
    scores = scores.masked_fill(~vis4, float("-inf"))
    empty = (~vis4).all(dim=-1, keepdim=True)
    probs = scores.masked_fill(empty, 0).softmax(-1)
    probs_hat = ref_hf8.dequantize(*ref_hf8.quantize_values(probs, scale=p_s_val, per_tensor=True))
    o = probs_hat @ v_hat
    sig = torch.sigmoid(gate_thd.view(1, sq, 8, 256).float()).permute(0, 2, 1, 3)
    return (o * sig).permute(0, 2, 1, 3).reshape(sq, 2048).to(torch.bfloat16)


def _prefill_ref(q_u8, k_u8, v_u8, k_s: float, v_s: float, row_s, gate_thd, p_s_val: float, attn_scale: float):
    s = q_u8.shape[1]
    q_hat = ref_hf8.dequantize(q_u8, torch.ones(1, dtype=torch.float32)) * row_s.view(1, s, 1)
    ks = torch.tensor([k_s], dtype=torch.float32)
    vs = torch.tensor([v_s], dtype=torch.float32)
    k_hat = ref_hf8.dequantize(k_u8, ks).repeat_interleave(4, dim=0)
    v_hat = ref_hf8.dequantize(v_u8, vs).repeat_interleave(4, dim=0)
    scores = (q_hat @ k_hat.transpose(-1, -2)) * attn_scale
    causal = torch.ones(s, s, dtype=torch.bool).tril().view(1, s, s)
    probs = scores.masked_fill(~causal, float("-inf")).softmax(-1)
    probs_hat = ref_hf8.dequantize(*ref_hf8.quantize_values(probs, scale=p_s_val, per_tensor=True))
    o = probs_hat @ v_hat
    sig = torch.sigmoid(gate_thd.view(s, 8, 256).float()).permute(1, 0, 2)
    return (o * sig).permute(1, 0, 2).reshape(s, 2048).to(torch.bfloat16)


def _make_lts_ute_for_window(l_val: int, sq: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Banded non-causal window with contiguous visible rows per key column and >=1 key per query row.
    t = torch.arange(sq, dtype=torch.int32).view(sq, 1)
    c = torch.arange(l_val, dtype=torch.int32).view(1, l_val)
    vis = (c >= t - 3) & (c <= t + 7) & (c < l_val)
    lts = torch.zeros(l_val, dtype=torch.int32)
    ute = torch.zeros(l_val, dtype=torch.int32)
    for col in range(l_val):
        rows = torch.nonzero(vis[:, col], as_tuple=False).reshape(-1)
        if rows.numel() > 0:
            lts[col] = int(rows[-1].item()) + 1
            ute[col] = int(rows[0].item())
        else:
            lts[col] = sq + 16  # Unused column with no visible query row; masked below via UTE > Sq.
            ute[col] = sq + 16
    fm = torch.stack((lts, ute), dim=-1)  # [l_val, 2]
    return fm, vis


def test_pybe_f10_varlen_attention_non_cu_total_matches_reference():
    device = torch.device("npu:0")
    table = _table()
    torch.manual_seed(31)
    q = torch.randn(10, 2, 64, dtype=torch.bfloat16, device=device)
    k = torch.randn(10, 2, 64, dtype=torch.bfloat16, device=device)
    v = torch.randn(10, 2, 64, dtype=torch.bfloat16, device=device)
    for cu in ((0, 3, 8), (0, 3, 12)):
        got = table.hifloat8_varlen_attention(q, k, v, cu)
        ref = ref_hf8.varlen_attention(q.cpu(), k.cpu(), v.cpu(), cu)
        assert got.shape == q.shape and torch.isfinite(got).all()
        assert _rel_err(got, ref) < 0.05


def test_pybe_f17_captured_mask_survives_lru_eviction_replay():
    device = torch.device("npu:0")
    table = _table()
    torch.manual_seed(32)
    total = 64
    q = torch.randn(total, 2, 64, dtype=torch.bfloat16, device=device)
    k = torch.randn(total, 2, 64, dtype=torch.bfloat16, device=device)
    v = torch.randn(total, 2, 64, dtype=torch.bfloat16, device=device)
    cu_a = (0, 17, 41, total)

    hf8_attn._HF8_BLOCK_MASKS.clear()
    eager = table.hifloat8_varlen_attention(q, k, v, cu_a)
    m_a = hf8_attn._hf8_block_diag_mask(cu_a, q.device, total)
    baseline = eager.clone()
    torch.npu.synchronize()

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        out_cap = table.hifloat8_varlen_attention(q, k, v, cu_a)
    g.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(out_cap, baseline)

    pairs = [(s1, s2) for s1 in range(1, 21) for s2 in range(25, 41)]
    assert len(pairs) >= 280
    for s1, s2 in pairs[:280]:
        cu_i = (0, s1, s2, total)
        hf8_attn._hf8_block_diag_mask(cu_i, q.device, total)
        junk = torch.full((64, 64), True, dtype=torch.bool, device=device)
        junk.fill_(False)

    assert not any(key[0] == cu_a for key in hf8_attn._HF8_BLOCK_MASKS)
    assert any(t is m_a for t in hf8_attn._RETIRED_HF8_CACHE_TENSORS), "captured mask must be retired, not freed"

    junk_keep = [torch.randn(128, 128, dtype=torch.bfloat16, device=device) for _ in range(16)]
    assert len(junk_keep) == 16
    g.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(out_cap, baseline)


@pytest.mark.parametrize("has_fm", [False, True])
def test_pybe_f16_gated_kvcache_graph_replay_tracks_prefix_len(monkeypatch, has_fm):
    device = torch.device("npu:0")
    torch.manual_seed(33)
    # Canonical full-tile splitkv geometry (Sq=16, full 64-key chunk) on the backend raw function so no
    # @partial ValueError-to-reference fallback can mask fast-path execution.
    sq, new_pos, l_cap = 16, 48, 64
    l_val = new_pos + sq
    q = torch.randn(1, sq, 8, 256, dtype=torch.bfloat16, device=device)
    k_cache = torch.randn(1, l_cap, 2, 256, dtype=torch.bfloat16, device=device)
    v_cache = torch.randn(1, l_cap, 2, 256, dtype=torch.bfloat16, device=device)
    gate = torch.randn(1, sq, 2048, dtype=torch.bfloat16, device=device) * 0.5
    p0 = new_pos - 8  # prefix_len < new_pos: gap [p0, new_pos) must be masked by fm_eff.
    prefix_len = torch.tensor([p0], dtype=torch.int32, device=device)

    fm = None
    fm_cpu = None
    if has_fm:
        # Non-trivial base mask with LTS/UTE that still does NOT mask the [prefix_len, new_pos) gap.
        fm_cpu = torch.zeros(1, 1, l_val, 2, dtype=torch.int32)
        fm_cpu[..., 0] = sq  # LTS = sq > t for all t in [0, sq)
        fm_cpu[..., 1] = 0
        fm = fm_cpu.to(device)

    splitkv_calls = []
    captured_fm = []
    real_splitkv = hf8_ops.hifloat8_cube_action_splitkv

    def spy_splitkv(*a, **kw):
        splitkv_calls.append(1)
        fmask = kw.get("flash_mask")
        if fmask is not None and not _native.capturing(device):
            captured_fm.append(fmask.detach().cpu().clone())
        return real_splitkv(*a, **kw)

    monkeypatch.setattr(hf8_attn._ascend_hf8, "hifloat8_cube_action_splitkv", spy_splitkv)
    raw_fn = hf8_attn.hifloat8_gated_kvcache_attention.__wrapped__
    y0 = raw_fn(q, k_cache, v_cache, prefix_len, new_pos, gate, flash_mask=fm)
    assert len(splitkv_calls) >= 1, "expected Cube splitkv fast path to be used"

    # Directly verify the folded flash_mask tensor on the eager call (gap columns LTS=0, others untouched).
    assert captured_fm and tuple(captured_fm[-1].shape) == (1, 1, l_val, 2)
    fm_eff_eager = captured_fm[-1][0, 0]
    exp_lts = torch.full((l_val,), sq, dtype=torch.int32)
    exp_lts[p0:new_pos] = 0
    assert torch.equal(fm_eff_eager[:, 0], exp_lts)
    assert torch.equal(fm_eff_eager[:, 1], torch.zeros(l_val, dtype=torch.int32))

    ref0 = ref_hf8.gated_kvcache_attention(q.cpu(), k_cache.cpu(), v_cache.cpu(), prefix_len.cpu(), new_pos, gate.cpu(),
                                           flash_mask=fm_cpu)
    assert torch.isfinite(y0).all() and _rel_err(y0, ref0) < 0.05

    for _ in range(2):
        raw_fn(q, k_cache, v_cache, prefix_len, new_pos, gate, flash_mask=fm)
    torch.npu.synchronize()
    calls_before_cap = len(splitkv_calls)
    y_cap = torch.empty_like(y0)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        y_cap.copy_(raw_fn(q, k_cache, v_cache, prefix_len, new_pos, gate, flash_mask=fm))
    assert len(splitkv_calls) == calls_before_cap + 1, "capture must take Cube splitkv fast path once"

    g.replay()
    torch.npu.synchronize()
    y_replay0 = y_cap.cpu().clone()
    assert torch.isfinite(y_replay0).all() and _rel_err(y_replay0, ref0) < 0.05

    p1 = new_pos - 32  # Different prefix length written to device memory only (host new_pos unchanged).
    prefix_len.copy_(torch.tensor([p1], dtype=torch.int32, device=device))
    g.replay()
    torch.npu.synchronize()
    ref1 = ref_hf8.gated_kvcache_attention(
        q.cpu(), k_cache.cpu(), v_cache.cpu(), torch.tensor([p1], dtype=torch.int32), new_pos, gate.cpu(),
        flash_mask=fm_cpu,
    )
    assert torch.isfinite(y_cap).all() and _rel_err(y_cap, ref1) < 0.05
    assert not torch.equal(y_cap.cpu(), y_replay0)


@pytest.mark.parametrize("form", ["float", "npu0d", "npu1d", "cpu1d"])
def test_tlq_f4_and_asccube_f4_float_and_tensor_p_scale_cube_paths(form):
    device = torch.device("npu:0")
    table = _table()
    torch.manual_seed(34)
    t, sq, l_cap = 64, 8, 64
    q = torch.randn(t, 8, 256, dtype=torch.bfloat16, device=device)
    k = torch.randn(t, 2, 256, dtype=torch.bfloat16, device=device)
    v = torch.randn(t, 2, 256, dtype=torch.bfloat16, device=device)
    gate = torch.randn(t, 2048, dtype=torch.bfloat16, device=device) * 0.5

    p_forms = {
        "float": 0.0625,
        "npu0d": torch.tensor(0.0625, dtype=torch.float32, device=device),
        "npu1d": torch.tensor([0.0625], dtype=torch.float32, device=device),
        "cpu1d": torch.tensor([0.0625], dtype=torch.float32),
    }
    p_val = p_forms[form]
    y_pre = table.hifloat8_gated_causal_attention(q, k, v, gate, p_scale=p_val)
    y_pre_base = table.hifloat8_gated_causal_attention(q, k, v, gate, p_scale=torch.tensor([0.0625], device=device))
    assert torch.isfinite(y_pre).all()
    assert torch.allclose(y_pre.cpu().float(), y_pre_base.cpu().float(), atol=1e-4, rtol=1e-4)

    qk = torch.randn(1, sq, 8, 256, dtype=torch.bfloat16, device=device)
    kk = torch.randn(1, l_cap, 2, 256, dtype=torch.bfloat16, device=device)
    vk = torch.randn(1, l_cap, 2, 256, dtype=torch.bfloat16, device=device)
    gk = torch.randn(1, sq, 2048, dtype=torch.bfloat16, device=device) * 0.5
    pl = torch.tensor([56], dtype=torch.int32, device=device)
    y_kv = table.hifloat8_gated_kvcache_attention(qk, kk, vk, pl, 56, gk, p_scale=p_val)
    y_kv_base = table.hifloat8_gated_kvcache_attention(qk, kk, vk, pl, 56, gk, p_scale=0.0625)
    assert torch.isfinite(y_kv).all()
    assert torch.allclose(y_kv.cpu().float(), y_kv_base.cpu().float(), atol=1e-4, rtol=1e-4)

    if form == "float":
        # Direct cube prefill with Python float q/k/v/p scales matches Tensor scales.
        q_t = q.transpose(0, 1).contiguous()
        k_t = k.transpose(0, 1).contiguous()
        v_t = v.transpose(0, 1).contiguous()
        q_q, qs = hf8_ops.hifloat8_quantize(q_t, per_tensor=True)
        k_q, ks = hf8_ops.hifloat8_quantize(k_t, per_tensor=True)
        v_q, vs = hf8_ops.hifloat8_quantize(v_t, per_tensor=True)
        out_float = hf8_ops.hifloat8_cube_prefill_causal(
            q_q, None, k_q, float(ks.item()), v_q, float(vs.item()), gate,
            q_scale=float(qs.item()), p_scale=0.0625,
        )
        out_tens = hf8_ops.hifloat8_cube_prefill_causal(
            q_q, None, k_q, ks, v_q, vs, gate, q_scale=qs, p_scale=torch.tensor([0.0625], device=device),
        )
        assert torch.isfinite(out_float).all() and torch.equal(out_float.cpu(), out_tens.cpu())

    # Non-packed segment_attention fallback accepts Python float p_scale too.
    qs_vis = torch.randn(20, 16, 32, dtype=torch.bfloat16, device=device)
    ks_vis = torch.randn(20, 16, 32, dtype=torch.bfloat16, device=device)
    vs_vis = torch.randn(20, 16, 32, dtype=torch.bfloat16, device=device)
    y_seg = table.hifloat8_segment_attention(qs_vis, ks_vis, vs_vis, [0, 20], p_scale=0.0625)
    ref_seg = ref_hf8.segment_attention(qs_vis.cpu(), ks_vis.cpu(), vs_vis.cpu(), [0, 20], p_scale=0.0625)
    assert torch.isfinite(y_seg).all() and _rel_err(y_seg, ref_seg) < 0.05


@pytest.mark.parametrize("s_len", [16, 32, 64, 65, 80, 96, 97, 128, 193, 224])
def test_asccube_f0_cube_prefill_causal_k65_96_and_widths_l1_pollution(s_len):
    device = torch.device("npu:0")
    table = _table()
    torch.manual_seed(100 + s_len)
    q = torch.randn(s_len, 8, 256, dtype=torch.bfloat16) * 0.5
    k = torch.randn(s_len, 2, 256, dtype=torch.bfloat16) * 0.5
    v = torch.randn(s_len, 2, 256, dtype=torch.bfloat16) * 0.5
    gate = torch.randn(s_len, 2048, dtype=torch.bfloat16) * 0.4

    for p_s in (None, 0.0625):
        _pollute_l1(device)
        got = table.hifloat8_gated_causal_attention(q.to(device), k.to(device), v.to(device), gate.to(device),
                                                    p_scale=p_s)
        ref = ref_hf8.gated_causal_attention(q, k, v, gate, p_scale=p_s)
        assert got.shape == (s_len, 2048) and torch.isfinite(got).all()
        assert _cos_sim(got, ref) > 0.99 and _rel_err(got, ref) < 0.06


@pytest.mark.parametrize("s_len", [16, 80, 193, 200])
@pytest.mark.parametrize("has_qr", [False, True])
def test_asccube_f5_cube_prefill_direct_q_row_scales(monkeypatch, s_len, has_qr):
    device = torch.device("npu:0")
    torch.manual_seed(200 + s_len)
    q = torch.randn(s_len, 8, 256, dtype=torch.bfloat16) * 0.5
    k = torch.randn(s_len, 2, 256, dtype=torch.bfloat16) * 0.5
    v = torch.randn(s_len, 2, 256, dtype=torch.bfloat16) * 0.5
    gate = torch.randn(s_len, 2048, dtype=torch.bfloat16) * 0.4
    q_q, q_s = ref_hf8.quantize(q.transpose(0, 1).contiguous(), per_tensor=True)
    k_q, k_s = ref_hf8.quantize(k.transpose(0, 1).contiguous(), per_tensor=True)
    v_q, v_s = ref_hf8.quantize(v.transpose(0, 1).contiguous(), per_tensor=True)

    q_s_val = float(q_s.item())
    # Block-constant row scales (constant inside each 16-row tile, varying across tiles).
    row_s = torch.tensor([q_s_val * (1.0 + 0.1 * (i // 16)) for i in range(s_len)], dtype=torch.float32)
    qr_n = row_s.to(device) if has_qr else None
    eff_row_s = row_s if has_qr else torch.full((s_len,), q_s_val, dtype=torch.float32)

    names = []
    real_launch = hf8_ops._aot.launch
    with monkeypatch.context() as m:
        m.setattr(hf8_ops._aot, "launch", lambda name, *a, **kw: (names.append(name), real_launch(name, *a, **kw))[1])
        _pollute_l1(device)
        got = hf8_ops.hifloat8_cube_prefill_causal(
            q_q.to(device).contiguous(), qr_n, k_q.to(device), k_s.to(device), v_q.to(device), v_s.to(device),
            gate.to(device), q_scale=q_s.to(device), p_scale=0.0625,
        )
    assert "hf8_cube_causal_prefill_d256" in names
    assert got.shape == (s_len, 2048) and torch.isfinite(got).all()
    ref = _prefill_ref(q_q, k_q, v_q, float(k_s.item()), float(v_s.item()), eff_row_s, gate, 0.0625, 256 ** -0.5)
    assert _cos_sim(got, ref) > 0.99 and _rel_err(got, ref) < 0.06


@pytest.mark.parametrize(
    "l_val,sq", [(33, 1), (64, 7), (65, 16), (80, 24), (96, 32), (97, 16), (193, 24), (200, 32), (224, 48)]
)
@pytest.mark.parametrize("use_mask", [False, True])
def test_asccube_f2_f3_action_d256_mask_qbase_and_k65_96(monkeypatch, l_val, sq, use_mask):
    device = torch.device("npu:0")
    torch.manual_seed(300 + l_val + sq)
    q = torch.randn(1, 8, sq, 256, dtype=torch.bfloat16) * 0.5
    k = torch.randn(1, 2, l_val, 256, dtype=torch.bfloat16) * 0.5
    v = torch.randn(1, 2, l_val, 256, dtype=torch.bfloat16) * 0.5
    gate = torch.randn(sq, 2048, dtype=torch.bfloat16) * 0.4
    q_u8, q_s = ref_hf8.quantize(q, per_tensor=True)
    k_u8, k_s = ref_hf8.quantize(k, per_tensor=True)
    v_u8, v_s = ref_hf8.quantize(v, per_tensor=True)

    if use_mask:
        fm_cpu, vis = _make_lts_ute_for_window(l_val, sq)
        fm_n = fm_cpu.to(device)
    else:
        fm_cpu = None
        fm_n = None
        vis = torch.ones(sq, l_val, dtype=torch.bool)

    row_s = torch.full((sq,), float(q_s.item()), dtype=torch.float32)
    names = []
    real_launch = hf8_ops._aot.launch
    with monkeypatch.context() as m:
        m.setattr(hf8_ops._aot, "launch", lambda name, *a, **kw: (names.append(name), real_launch(name, *a, **kw))[1])
        _pollute_l1(device)
        out = hf8_ops.hifloat8_cube_action_d256(
            q_u8.to(device), None, k_u8.to(device), v_u8.to(device), k_s.to(device), v_s.to(device),
            gate.to(device), seq_len=l_val, flash_mask=fm_n, q_scale=q_s.to(device), p_scale=0.0625,
        )
    assert "hf8_cube_gated_kvcache_action_d256" in names
    assert out.shape == (sq, 2048) and torch.isfinite(out).all()
    ks_v, vs_v = float(k_s.item()), float(v_s.item())
    ref = _action_ref(q_u8, k_u8, v_u8, ks_v, vs_v, row_s, gate, l_val, vis, 0.0625, 256 ** -0.5)
    assert _cos_sim(out, ref) > 0.995 and _rel_err(out, ref) < 0.08


@pytest.mark.parametrize("l_val,sq", [(65, 16), (96, 24), (96, 32), (200, 32), (224, 24), (1088, 16)])
def test_asccube_f2_f5_action_splitkv_sq_gt16_and_l1088_fallback(monkeypatch, l_val, sq):
    device = torch.device("npu:0")
    torch.manual_seed(400 + l_val + sq)
    q = torch.randn(1, 8, sq, 256, dtype=torch.bfloat16) * 0.5
    k = torch.randn(1, 2, l_val, 256, dtype=torch.bfloat16) * 0.5
    v = torch.randn(1, 2, l_val, 256, dtype=torch.bfloat16) * 0.5
    gate = torch.randn(sq, 2048, dtype=torch.bfloat16) * 0.4
    q_u8, q_s = ref_hf8.quantize(q, per_tensor=True)
    k_u8, k_s = ref_hf8.quantize(k, per_tensor=True)
    v_u8, v_s = ref_hf8.quantize(v, per_tensor=True)

    fm_cpu, vis = _make_lts_ute_for_window(l_val, sq)
    # Clamp LTS to small range for has_mask=1 checks (already uses global t, values < 2*Sq safe).
    fm_n = fm_cpu.to(device)
    row_s = torch.full((sq,), float(q_s.item()), dtype=torch.float32)
    ks_v, vs_v = float(k_s.item()), float(v_s.item())
    ref = _action_ref(q_u8, k_u8, v_u8, ks_v, vs_v, row_s, gate, l_val, vis, 0.0625, 256 ** -0.5)

    d256_calls = []
    orig_d256 = hf8_ops.hifloat8_cube_action_d256

    def spy_d256(*a, **kw):
        d256_calls.append(1)
        return orig_d256(*a, **kw)

    monkeypatch.setattr(hf8_ops, "hifloat8_cube_action_d256", spy_d256)
    _pollute_l1(device)
    out = hf8_ops.hifloat8_cube_action_splitkv(
        q_u8.to(device), None, k_u8.to(device), v_u8.to(device), k_s.to(device), v_s.to(device),
        gate.to(device), seq_len=l_val, flash_mask=fm_n, q_scale=q_s.to(device), p_scale=0.0625, emit_hf8=False,
    )
    assert out.shape == (sq, 2048) and torch.isfinite(out).all()
    if (l_val + 63) // 64 > 16:
        assert len(d256_calls) == 1, "n_chunks > 16 must fall back to hifloat8_cube_action_d256"
    else:
        assert len(d256_calls) == 0
    assert _cos_sim(out, ref) > 0.99 and _rel_err(out, ref) < 0.05


@pytest.mark.parametrize("emit_kind", ["static", "dynamic"])
@pytest.mark.parametrize("l_val", [65, 96, 200])
def test_asccube_f5_action_splitkv_emit_hf8_static_and_dynamic(l_val, emit_kind):
    device = torch.device("npu:0")
    torch.manual_seed(500 + l_val)
    sq = 16
    q = torch.randn(1, 8, sq, 256, dtype=torch.bfloat16) * 0.5
    k = torch.randn(1, 2, l_val, 256, dtype=torch.bfloat16) * 0.5
    v = torch.randn(1, 2, l_val, 256, dtype=torch.bfloat16) * 0.5
    gate = torch.randn(sq, 2048, dtype=torch.bfloat16) * 0.4
    q_u8, q_s = ref_hf8.quantize(q, per_tensor=True)
    k_u8, k_s = ref_hf8.quantize(k, per_tensor=True)
    v_u8, v_s = ref_hf8.quantize(v, per_tensor=True)

    out_thd = hf8_ops.hifloat8_cube_action_splitkv(
        q_u8.to(device), None, k_u8.to(device), v_u8.to(device), k_s.to(device), v_s.to(device),
        gate.to(device), seq_len=l_val, q_scale=q_s.to(device), p_scale=0.0625, emit_hf8=False,
    )
    out_s = torch.tensor([0.05], dtype=torch.float32, device=device) if emit_kind == "static" else None
    q_hf8, s_ret = hf8_ops.hifloat8_cube_action_splitkv(
        q_u8.to(device), None, k_u8.to(device), v_u8.to(device), k_s.to(device), v_s.to(device),
        gate.to(device), seq_len=l_val, q_scale=q_s.to(device), p_scale=0.0625, emit_hf8=True, out_scale=out_s,
    )
    assert tuple(q_hf8.shape) == (sq, 2048)
    assert tuple(s_ret.shape) == ((1,) if emit_kind == "static" else (sq,))
    deq = ref_hf8.dequantize(q_hf8.cpu(), s_ret.cpu())
    assert torch.isfinite(deq).all()
    # Same scan+reduce y_f32 quantized then dequantized: scale/q consistency check.
    assert _rel_err(deq, out_thd.cpu()) < 0.08


def test_asccube_f1_f5_segment_attention_cube_and_for_proj(monkeypatch):
    device = torch.device("npu:0")
    table = _table()
    torch.manual_seed(55)

    seg_ok = []
    orig_seg = hf8_attn._run_cube_segment_vision_d64

    def spy_seg(*a, **kw):
        r = orig_seg(*a, **kw)
        seg_ok.append(r is not None)
        return r

    monkeypatch.setattr(hf8_attn, "_run_cube_segment_vision_d64", spy_seg)

    def _one_case(cu):
        t_total = cu[-1]
        q = torch.randn(t_total, 16, 64, dtype=torch.bfloat16) * 0.5
        k = torch.randn(t_total, 16, 64, dtype=torch.bfloat16) * 0.5
        v = torch.randn(t_total, 16, 64, dtype=torch.bfloat16) * 0.5
        _pollute_l1(device)
        seg_ok.clear()
        out = table.hifloat8_segment_attention(q.to(device), k.to(device), v.to(device), cu)
        ref = ref_hf8.segment_attention(q, k, v, cu)
        assert seg_ok and seg_ok[-1] is True, f"Cube segment path not taken for cu={cu}"
        assert out.shape == (t_total, 16, 64) and torch.isfinite(out).all()
        assert _cos_sim(out, ref) > 0.995 and _rel_err(out, ref) < 0.09

    for seg_len in (5, 64, 65, 80, 96, 97, 193, 224):
        _one_case([0, seg_len])
    for cu in ([0, 5, 70], [0, 80, 280], [0, 64, 264], [0, 5, 5, 70, 150, 155, 250], [0, 193, 417]):
        _one_case(cu)

    # for_proj with static out_scale emits HF8 output; fresh q/k/v match this cu[-1] on every row.
    torch.manual_seed(56)
    cu = [0, 80, 280]
    t_total = cu[-1]
    q_fp = torch.randn(t_total, 16, 64, dtype=torch.bfloat16) * 0.5
    k_fp = torch.randn(t_total, 16, 64, dtype=torch.bfloat16) * 0.5
    v_fp = torch.randn(t_total, 16, 64, dtype=torch.bfloat16) * 0.5
    ref = ref_hf8.segment_attention(q_fp, k_fp, v_fp, cu)
    out_scale_val = max(float(ref.float().abs().max().item()) / 16.0, 1e-4)
    out_scale = torch.tensor([out_scale_val], dtype=torch.float32, device=device)
    _pollute_l1(device)
    seg_ok.clear()
    q_hf8, s_ret = hf8_attn.hifloat8_segment_attention.for_proj(
        q_fp.to(device), k_fp.to(device), v_fp.to(device), cu, out_scale=out_scale,
    )
    assert seg_ok and seg_ok[-1] is True
    assert q_fp.shape[0] == t_total and tuple(ref.shape) == (t_total, 16, 64)
    assert tuple(q_hf8.shape) == (t_total, 1024) and tuple(s_ret.shape) == (1,)
    deq = ref_hf8.dequantize(q_hf8.cpu(), s_ret.cpu()).reshape(t_total, 16, 64)
    assert deq.shape == ref.shape and tuple(deq.shape) == (cu[-1], 16, 64)
    assert torch.isfinite(deq).all()
    assert _cos_sim(deq, ref) > 0.99 and _rel_err(deq, ref) < 0.1


@pytest.mark.parametrize(
    "m,k,n",
    [
        (2, 128, 7040), (14, 384, 8192), (32, 768, 8192), (48, 2048, 7040), (64, 4096, 8192),
        (48, 384, 128), (64, 128, 8192), (32, 2048, 7040), (14, 4096, 8192), (2, 768, 7040),
    ],
)
def test_asccube_f5_smallm_extra_m_k_n_coverage(m, k, n):
    device = torch.device("npu:0")
    tbl = _table()
    torch.manual_seed(600 + m + n)
    a = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    w = torch.randn((n, k), device=device, dtype=torch.bfloat16) * 0.1
    aq, a_s = tbl.hifloat8_quantize(a, per_tensor=True)
    wq, w_s = tbl.hifloat8_quantize(w, per_tensor=True)
    y = hf8_mm.smallm_matmul(aq, a_s, wq, w_s)
    assert y is not None and tuple(y.shape) == (m, n) and torch.isfinite(y).all()
    y_ref = ref_hf8.gemm(aq.cpu(), a_s.cpu(), wq.cpu(), w_s.cpu())
    assert _rel_err(y, y_ref) < 0.02


def test_fmt_f6_chunk_gdr_and_gdn_multi_chunk_precision():
    device = torch.device("npu:0")
    table = _table()
    assert table.selection("hifloat8_chunk_gated_delta_rule").backend == "ascend"
    assert table.selection("hifloat8_gated_delta_net").backend == "ascend"
    torch.manual_seed(70)

    for length, chunk_size, qab in ((130, 64, False), (130, 64, True), (96, 32, False), (96, 32, True)):
        hk, dk, dv = 2, 64, 64
        q = torch.randn(1, length, hk, dk, dtype=torch.bfloat16)
        k = torch.randn(1, length, hk, dk, dtype=torch.bfloat16)
        v = torch.randn(1, length, hk, dv, dtype=torch.bfloat16)
        g = -torch.rand(1, length, hk, dtype=torch.bfloat16) * 0.05
        beta = torch.sigmoid(torch.randn(1, length, hk, dtype=torch.bfloat16)).to(torch.bfloat16)
        got = table.hifloat8_chunk_gated_delta_rule(
            q.to(device), k.to(device), v.to(device), g.to(device), beta.to(device),
            chunk_size=chunk_size, quantize_alpha_beta=qab,
        )
        ref = ref_hf8.chunk_gated_delta_rule(
            q, k, v, g, beta, chunk_size=chunk_size, quantize_alpha_beta=qab,
        )
        assert got.shape == ref.shape and torch.isfinite(got).all()
        assert _rel_err(got, ref) < 0.05

    hk, hv, dk, dv = 2, 4, 64, 64
    channels = 2 * hk * dk + hv * dv
    for qab in (False, True):
        length = 130
        qkv = torch.randn(1, length, channels, dtype=torch.bfloat16) * 0.5
        zba = torch.randn(1, length, hv * dv + 2 * hv, dtype=torch.bfloat16) * 0.5
        cw = torch.randn(channels, 4, dtype=torch.bfloat16) * 0.2
        a_log = torch.randn(hv, dtype=torch.bfloat16)
        dt_bias = torch.randn(hv, dtype=torch.bfloat16) * 0.1
        nw = torch.ones(dv, dtype=torch.bfloat16)
        got = table.hifloat8_gated_delta_net(
            qkv.to(device), zba.to(device), cw.to(device), a_log.to(device), dt_bias.to(device), nw.to(device),
            hk, hv, dk, dv, 1e-5, quantize_alpha_beta=qab,
        )
        ref = ref_hf8.gated_delta_net(qkv, zba, cw, a_log, dt_bias, nw, hk, hv, dk, dv, 1e-5,
                                      quantize_alpha_beta=qab)
        assert got.shape == ref.shape and torch.isfinite(got).all()
        assert _rel_err(got, ref) < 0.05


def test_pybe_f13_gdn_quant_out_envelope_predicate_and_fallback(monkeypatch):
    device = torch.device("npu:0")
    from xinfer.ops.backends.ascend.bf16 import attn as _asc_bf16_attn

    def make_inputs(hk=16, hv=16, dk=128, dv=128, tokens=16, tuple_zba=False):
        qkv = torch.randn(1, tokens, 2 * hk * dk + hv * dv, dtype=torch.bfloat16, device=device) * 0.1
        if tuple_zba:
            zba = (
                torch.randn(1, tokens, hv * dv, dtype=torch.bfloat16, device=device) * 0.1,
                torch.randn(1, tokens, 2 * hv, dtype=torch.bfloat16, device=device) * 0.1,
            )
        else:
            zba = torch.randn(1, tokens, hv * (dv + 2), dtype=torch.bfloat16, device=device) * 0.1
        cw = torch.randn(2 * hk * dk + hv * dv, 4, dtype=torch.bfloat16, device=device) * 0.1
        al = torch.randn(hv, dtype=torch.float32, device=device)
        dt = torch.randn(hv, dtype=torch.float32, device=device)
        nw = torch.ones(dv, dtype=torch.bfloat16, device=device)
        return qkv, zba, cw, al, dt, nw

    base = make_inputs()
    qkv, zba, cw, al, dt, nw = base
    assert hf8_mm._cann_gdn_supported(qkv, zba, cw, al, dt, nw, 16, 16, 128, 128, 1e-5)
    t_in = make_inputs(tuple_zba=True)
    assert hf8_mm._cann_gdn_supported(*t_in, 16, 16, 128, 128, 1e-5)

    bad_geoms = [(8, 16, 128, 128), (2, 4, 8, 8), (16, 8, 128, 128), (16, 32, 64, 128)]
    for hk, hv, dk, dv in bad_geoms:
        for tup in (False, True):
            inp = make_inputs(hk=hk, hv=hv, dk=dk, dv=dv, tuple_zba=tup)
            assert not hf8_mm._cann_gdn_supported(*inp, hk, hv, dk, dv, 1e-5)

    # Malformed variants on valid geometry must also be rejected by the predicate.
    t_in = make_inputs(tuple_zba=True)
    qkv_t, zba_t, cw_t, al_t, dt_t, nw_t = t_in
    assert not hf8_mm._cann_gdn_supported(
        qkv_t, (zba_t[0],), cw_t, al_t, dt_t, nw_t, 16, 16, 128, 128, 1e-5
    )
    assert not hf8_mm._cann_gdn_supported(
        qkv_t, (zba_t[0], zba_t[1].cpu()), cw_t, al_t, dt_t, nw_t, 16, 16, 128, 128, 1e-5
    )
    assert not hf8_mm._cann_gdn_supported(qkv, [zba], cw, al, dt, nw, 16, 16, 128, 128, 1e-5)
    assert not hf8_mm._cann_gdn_supported(qkv, zba, cw, al, dt, nw, 16, 16, 128, 128, 0.0)
    assert not hf8_mm._cann_gdn_supported(qkv, zba, cw, al, dt, nw, 16, 16, 128, 128, float("nan"))
    assert not hf8_mm._cann_gdn_supported(qkv, zba, cw.to(torch.float16), al, dt, nw, 16, 16, 128, 128, 1e-5)

    calls = {"core": 0, "fallback": 0}

    def fake_core(*a, **kw):
        raise AssertionError("CANN _run_chunk_core must not run for out-of-envelope GDN inputs")

    def fake_gdn(qkv_arg, zba_arg, cw_arg, al_arg, dt_arg, nw_arg, hk_arg, hv_arg, dk_arg, dv_arg, eps_arg):
        calls["fallback"] += 1
        return torch.full(
            (qkv_arg.shape[0], qkv_arg.shape[1], hv_arg * dv_arg), 0.5,
            dtype=torch.bfloat16, device=qkv_arg.device,
        )

    def fake_quant(x, *, scale=None, per_tensor=False):
        return torch.zeros_like(x, dtype=torch.uint8), torch.ones(1, dtype=torch.float32, device=x.device)

    ops_stub = SimpleNamespace(gated_delta_net=fake_gdn, hifloat8_quantize=fake_quant)
    monkeypatch.setattr(_asc_bf16_attn, "_gated_delta_net", SimpleNamespace(_run_chunk_core=fake_core))
    monkeypatch.setattr(hf8_mm._native, "enabled", lambda: True)

    for hk, hv, dk, dv in ((8, 16, 128, 128), (2, 4, 8, 8)):
        for tup in (False, True):
            inp = make_inputs(hk=hk, hv=hv, dk=dk, dv=dv, tuple_zba=tup)
            q_out, s_out = hf8_mm.gdn_quant_out(ops_stub, *inp, hk, hv, dk, dv, 1e-5, per_tensor=False)
            assert tuple(q_out.shape) == (inp[0].shape[1], hv * dv)
            assert q_out.dtype == torch.uint8 and s_out.dtype == torch.float32 and float(s_out.item()) == 1.0
    assert calls["fallback"] == 4 and calls["core"] == 0

    # Valid CANN geometry reaches _run_chunk_core (counted via spy, without requiring real CANN execution).
    spy_called = []

    def spy_core(*a, **kw):
        spy_called.append(1)
        return (
            torch.zeros((1, 16, 16 * 128), dtype=torch.bfloat16, device=device),
            torch.zeros((1, 16, 16, 128), dtype=torch.bfloat16, device=device),
            16, 16, 128,
        )

    monkeypatch.setattr(_asc_bf16_attn, "_gated_delta_net", SimpleNamespace(_run_chunk_core=spy_core))
    res_ok = hf8_mm.gdn_quant_out(ops_stub, *base, 16, 16, 128, 128, 1e-5, per_tensor=False)
    assert res_ok is not None and len(spy_called) == 1 and calls["fallback"] == 4
