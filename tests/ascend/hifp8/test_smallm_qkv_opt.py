"""NPU tests for smallm_cube BN=80 tiling bucket and row-parallel QKV bias/RoPE/KV epilogue."""

from __future__ import annotations

import pytest
import torch

from xinfer import ops
from xinfer.ops.backends.ascend import _native
from xinfer.ops.backends.ascend.hifp8 import matmul as hf8_mm
from xinfer.ops.backends.ascend.hifp8 import ops as hf8_ops
from xinfer.ops.reference import hifloat8 as hf8_ref
from xinfer.ops.reference import rope as rope_ref
from xinfer.platforms import resolve_platform


def _npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available() and _native.enabled()


pytestmark = pytest.mark.skipif(
    not _npu_available(), reason="requires Ascend 950DT NPU with compiled kernel library"
)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().cpu().float().reshape(-1)
    bf = b.detach().cpu().float().reshape(-1)
    return float((af - bf).norm().item() / bf.norm().clamp_min(1e-8).item())


@pytest.mark.parametrize("k", [256, 512, 1024, 2048])
@pytest.mark.parametrize(
    "m,n",
    [(16, 2240), (16, 2400), (16, 2560), (32, 2560), (48, 2560), (64, 2560), (16, 2080), (16, 2720)],
)
def test_smallm_cube_bn80_bucket_parity(m, n, k):
    torch.manual_seed(3000 + m + n + k)
    dev = torch.device("npu:0")
    tbl = ops.registry.build_table(resolve_platform("npu:0"))
    a = torch.randn((m, k), device=dev, dtype=torch.bfloat16)
    w = torch.randn((n, k), device=dev, dtype=torch.bfloat16) * 0.1
    aq, a_s = tbl.hifloat8_quantize(a, per_tensor=True)
    wq, w_s = tbl.hifloat8_quantize(w, per_tensor=True)
    y = hf8_mm.smallm_matmul(aq, a_s, wq, w_s)
    assert y is not None and y.shape == (m, n)
    y_ref = hf8_ref.gemm(aq.cpu(), a_s.cpu(), wq.cpu(), w_s.cpu())
    rel = (y.cpu().float() - y_ref.float()).abs().max() / y_ref.float().abs().max().clamp(min=1e-4)
    assert float(rel) < 0.02


@pytest.mark.parametrize("q_bnsd", [False, True])
@pytest.mark.parametrize("has_bias", [True, False])
def test_action_qkv_smallm_fused_and_fallback_and_graph(q_bnsd, has_bias):
    torch.manual_seed(4242)
    dev = torch.device("npu:0")
    tbl = ops.registry.build_table(resolve_platform("npu:0"))
    m, k, nh, nkv, hd = 16, 1024, 16, 2, 128
    q_dim, kv_dim = nh * hd, nkv * hd
    tot_dim = q_dim + 2 * kv_dim
    rot_half = hd // 2
    start, cap = 37, 256

    x = torch.randn((m, k), device=dev, dtype=torch.bfloat16)
    w = torch.randn((tot_dim, k), device=dev, dtype=torch.bfloat16) * 0.08
    aq, a_s = tbl.hifloat8_quantize(x, per_tensor=True)
    wq, w_s = tbl.hifloat8_quantize(w, per_tensor=True)
    w_pack = (wq, w_s)
    x_pack = (aq, a_s)
    bias = torch.randn((tot_dim,), device=dev, dtype=torch.bfloat16) * 0.2 if has_bias else None
    pos = torch.arange(start, start + m + 7, dtype=torch.float32).unsqueeze(1)
    freqs = torch.exp(-torch.linspace(0, 3, rot_half, dtype=torch.float32)).unsqueeze(0)
    cos = (pos * freqs).cos().to(dev)
    sin = (pos * freqs).sin().to(dev)

    def make_caches():
        k_full = torch.full((nkv, cap * 2, hd), -9.0, device=dev, dtype=torch.bfloat16)
        v_full = torch.full((nkv, cap * 2, hd), -7.0, device=dev, dtype=torch.bfloat16)
        return k_full, v_full

    k_full, v_full = make_caches()
    k_cont, v_cont = k_full[:, :cap].clone(), v_full[:, :cap].clone()
    assert k_cont.is_contiguous()
    out_c = hf8_ops.hifloat8_qkv_rope_epilogue.kvcache_bias_rope(
        x_pack, w_pack, bias, cos, sin, k_cont, v_cont, nh, nkv, hd, start=start, q_bnsd=q_bnsd
    )
    qb = out_c[0] if isinstance(out_c, tuple) else out_c
    assert qb.shape == (1, m, nh, hd)
    if isinstance(out_c, tuple):
        assert out_c[1].shape == (1, cap, nkv, hd) and out_c[2].shape == (1, cap, nkv, hd)

    # Fallback with strided non-contiguous views must produce identical values in updated slice.
    k_str_full, v_str_full = make_caches()
    k_str = k_str_full[:, : cap * 2 : 2]
    v_str = v_str_full[:, : cap * 2 : 2]
    out_f = hf8_ops.hifloat8_qkv_rope_epilogue.kvcache_bias_rope(
        x_pack, w_pack, bias, cos, sin, k_str, v_str, nh, nkv, hd, start=start, q_bnsd=q_bnsd
    )
    q_out_f = out_f[0] if isinstance(out_f, tuple) else out_f
    assert _rel_l2(qb, q_out_f) < 0.01
    assert _rel_l2(k_cont[:, start : start + m], k_str[:, start : start + m]) < 0.01
    assert _rel_l2(v_cont[:, start : start + m], v_str[:, start : start + m]) < 0.01
    assert torch.all(k_cont[:, :start] == -9.0) and torch.all(k_cont[:, start + m :] == -9.0)
    assert torch.all(v_cont[:, :start] == -7.0) and torch.all(v_cont[:, start + m :] == -7.0)

    # Independent reference (CPU FP32) using library rope_full.
    y_cpu = hf8_ref.gemm(aq.cpu(), a_s.cpu(), wq.cpu(), w_s.cpu()).float()
    if has_bias:
        y_cpu = y_cpu + bias.cpu().float()
    q_raw, k_raw, v_raw = y_cpu.split((q_dim, kv_dim, kv_dim), dim=-1)
    q_exp, k_exp = rope_ref.rope_full(
        q_raw.view(1, m, nh, hd), k_raw.view(1, m, nkv, hd),
        cos[:m].cpu().reshape(1, m, rot_half), sin[:m].cpu().reshape(1, m, rot_half), hd,
    )
    assert _rel_l2(qb, q_exp.to(torch.bfloat16)) < 0.03
    assert _rel_l2(k_cont[:, start : start + m], k_exp[0].transpose(0, 1).to(torch.bfloat16)) < 0.03
    assert _rel_l2(v_cont[:, start : start + m], v_raw.view(m, nkv, hd).transpose(0, 1).to(torch.bfloat16)) < 0.03

    # NPUGraph capture + replay with updated input x.
    k_g = torch.full((nkv, cap, hd), -9.0, device=dev, dtype=torch.bfloat16)
    v_g = torch.full((nkv, cap, hd), -7.0, device=dev, dtype=torch.bfloat16)
    x_dyn = x.clone()
    for _ in range(3):
        hf8_ops.hifloat8_qkv_rope_epilogue.kvcache_bias_rope(
            (aq, a_s), w_pack, bias, cos, sin, k_g, v_g, nh, nkv, hd, start=start, q_bnsd=q_bnsd
        )
    torch.npu.synchronize()
    holder = {}
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        holder["q"] = hf8_ops.hifloat8_qkv_rope_epilogue.kvcache_bias_rope(
            (aq, a_s), w_pack, bias, cos, sin, k_g, v_g, nh, nkv, hd, start=start, q_bnsd=q_bnsd
        )
    x_new = torch.randn_like(x)
    x_dyn.copy_(x_new)
    aq_new, a_s_new = tbl.hifloat8_quantize(x_new, per_tensor=True)
    aq.copy_(aq_new)
    a_s.copy_(a_s_new)
    g.replay()
    torch.npu.synchronize()
    y_new_ref = hf8_ref.gemm(aq.cpu(), a_s.cpu(), wq.cpu(), w_s.cpu()).float()
    if has_bias:
        y_new_ref = y_new_ref + bias.cpu().float()
    q2, k2, v2 = y_new_ref.split((q_dim, kv_dim, kv_dim), dim=-1)
    qe2, ke2 = rope_ref.rope_full(
        q2.view(1, m, nh, hd), k2.view(1, m, nkv, hd),
        cos[:m].cpu().reshape(1, m, rot_half), sin[:m].cpu().reshape(1, m, rot_half), hd,
    )
    q_holder = holder["q"][0] if isinstance(holder["q"], tuple) else holder["q"]
    assert _rel_l2(q_holder, qe2.to(torch.bfloat16)) < 0.03
    assert _rel_l2(k_g[:, start : start + m], ke2[0].transpose(0, 1).to(torch.bfloat16)) < 0.03
    assert _rel_l2(v_g[:, start : start + m], v2.view(m, nkv, hd).transpose(0, 1).to(torch.bfloat16)) < 0.03
    assert torch.all(k_g[:, :start] == -9.0) and torch.all(k_g[:, start + m :] == -9.0)
