"""NPU regressions for HiFloat8 QKV / norm-RoPE / KV-cache epilogue guards and non-fused fallbacks.

References use library reference primitives (``reference.hifloat8``, ``reference.norm``,
``reference.rope``) and independent row slicing, never a copy of the wrapper's rotation formula.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from xinfer import ops
from xinfer.ops.backends.ascend import _native
from xinfer.ops.backends.ascend.hifp8 import matmul as hf8_mm
from xinfer.ops.backends.ascend.hifp8 import ops as hf8_ops
from xinfer.ops.reference import hifloat8 as hf8_ref
from xinfer.ops.reference import norm as norm_ref
from xinfer.ops.reference import rope as rope_ref
from xinfer.platforms import resolve_platform

_DEV = "npu:0"


def _npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available() and _native.enabled()


pytestmark = pytest.mark.skipif(not _npu_available(), reason="requires Ascend 950DT NPU with compiled kernel library")


class _ForbiddenLaunch(AssertionError):
    """Raised by a spy when an AOT kernel launches despite a guard forbidding it."""


def _table():
    return ops.registry.build_table(resolve_platform(_DEV))


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    g = got.detach().cpu().float().reshape(-1)
    r = ref.detach().cpu().float().reshape(-1)
    assert g.shape == r.shape, f"shape mismatch: got {tuple(got.shape)}, ref {tuple(ref.shape)}"
    return float((g - r).norm().item() / r.norm().clamp_min(1e-8).item())


def _pack_inputs(m: int, k: int, out_features: int, *, seed: int = 7) -> SimpleNamespace:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    src = (torch.randn((m, k), generator=gen) * 0.8).to(torch.bfloat16).to(_DEV)
    w = (torch.randn((out_features, k), generator=gen) * 0.08).to(torch.bfloat16).to(_DEV)
    tbl = _table()
    aq, as_ = tbl.hifloat8_quantize(src, per_tensor=True)
    wq, ws = tbl.hifloat8_quantize(w, per_tensor=True)
    return SimpleNamespace(x=(aq, as_), weight=(wq, ws))


def _bias_vec(out_features: int, *, with_bias: bool, offset: float = 0.0) -> torch.Tensor | None:
    if not with_bias:
        return None
    gen = torch.Generator(device="cpu").manual_seed(19)
    b = torch.randn((out_features,), generator=gen) * 0.25 + offset
    return b.to(torch.bfloat16).to(_DEV)


def _tables(rows: int, half: int, *, seed: int = 23) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    base = torch.rand((half,), generator=gen) * 0.2 + 0.05
    row_step = torch.arange(rows, dtype=torch.float32)[:, None] * (torch.linspace(0.37, 1.13, half) + 0.21)
    theta = row_step * (base * 5.0 + 1.0) + torch.rand((rows, half), generator=gen) * 0.05
    return torch.cos(theta).to(torch.float32).to(_DEV), torch.sin(theta).to(torch.float32).to(_DEV)


def _bias_rope_ref(
    x: tuple,
    weight: tuple,
    bias: torch.Tensor | None,
    cos_rows: torch.Tensor,
    sin_rows: torch.Tensor,
    *,
    nh: int,
    nkv: int,
    hd: int,
    rotary_dim: int,
) -> dict[str, torch.Tensor]:
    """Independent FP32 GEMM + FP32 bias + library ``reference.rope.rope_full`` reference (CPU tensors)."""
    mm = hf8_mm.hf8_matmul(x[0], x[1], weight[0], weight[1], None).detach().cpu().float()
    m = mm.shape[0]
    half = int(rotary_dim) // 2
    assert tuple(cos_rows.shape) == (m, half) and tuple(sin_rows.shape) == (m, half)
    y32 = mm
    if bias is not None:
        y32 = y32 + bias.detach().cpu().float()
    q_dim, kv_dim = nh * hd, nkv * hd
    q_raw, k_raw, v_raw = y32.split((q_dim, kv_dim, kv_dim), dim=-1)
    q_rot, k_rot = rope_ref.rope_full(
        q_raw.view(1, m, nh, hd),
        k_raw.view(1, m, nkv, hd),
        cos_rows.detach().cpu().float().reshape(1, m, half),
        sin_rows.detach().cpu().float().reshape(1, m, half),
        int(rotary_dim),
    )
    return {
        "q": q_rot.to(torch.bfloat16).contiguous(),
        "k": k_rot[0].transpose(0, 1).to(torch.bfloat16).contiguous(),
        "v": v_raw.view(m, nkv, hd).to(torch.bfloat16).transpose(0, 1).contiguous(),
    }


def _norm_rope_ref(
    x: tuple,
    weight: tuple,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    cos_rows: torch.Tensor,
    sin_rows: torch.Tensor,
    *,
    nh: int,
    nkv: int,
    hd: int,
    rotary_dim: int,
    eps: float,
    interleaved: bool,
) -> dict[str, torch.Tensor]:
    """Independent CPU FP32 norm + ``reference.rope.rope_full`` reference; returns named tensors on CPU."""
    mm = hf8_mm.hf8_matmul(x[0], x[1], weight[0], weight[1], None).detach().cpu().float()
    m = mm.shape[0]
    half = int(rotary_dim) // 2
    assert tuple(cos_rows.shape) == (m, half) and tuple(sin_rows.shape) == (m, half)
    q_dim, kv_dim = nh * hd, nkv * hd
    if interleaved:
        qg, k_raw, v_raw = mm.split((2 * q_dim, kv_dim, kv_dim), dim=-1)
        qg4 = qg.view(m, nh, 2, hd)
        q_raw = qg4[:, :, 0, :].reshape(m, q_dim)
        gate = qg4[:, :, 1, :].reshape(m, q_dim).contiguous()
    else:
        q_raw, k_raw, v_raw, gate = mm.split((q_dim, kv_dim, kv_dim, q_dim), dim=-1)
        gate = gate.contiguous()
    qn = norm_ref.zero_centered_rms_norm(q_raw.reshape(-1, hd).contiguous(), q_norm.detach().cpu().float(), eps)
    kn = norm_ref.zero_centered_rms_norm(k_raw.reshape(-1, hd).contiguous(), k_norm.detach().cpu().float(), eps)
    qr, kr = rope_ref.rope_full(
        qn.view(1, m, nh, hd),
        kn.view(1, m, nkv, hd),
        cos_rows.detach().cpu().float().reshape(1, m, half),
        sin_rows.detach().cpu().float().reshape(1, m, half),
        int(rotary_dim),
    )
    return {
        "q_bnsd": qr[0].transpose(0, 1).to(torch.bfloat16).contiguous(),
        "q_rows": qr[0].to(torch.bfloat16).reshape(m, -1).contiguous(),
        "k": kr[0].transpose(0, 1).to(torch.bfloat16).contiguous(),
        "v": v_raw.view(m, nkv, hd).to(torch.bfloat16).transpose(0, 1).contiguous(),
        "gate": gate.to(torch.bfloat16).contiguous(),
    }


def _assert_cache_untouched(before: torch.Tensor, after: torch.Tensor, start: int, m: int) -> None:
    b = before.detach().cpu()
    a = after.detach().cpu()
    assert torch.equal(a[:, :start], b[:, :start]), "cache modified before start"
    assert torch.equal(a[:, start + m :], b[:, start + m :]), "cache modified after start + m"


@pytest.mark.parametrize(
    "m,start,cap,nh,nkv,hd,rot_half",
    [
        (16, 0, 32, 8, 2, 128, 64),
        (12, 5, 48, 8, 2, 128, 24),
        (10, 4, 32, 4, 2, 64, 32),
    ],
)
def test_bias_rope_fused_aligned_envelope_matches_reference(m, start, cap, nh, nkv, hd, rot_half):
    """Legal aligned shapes take the fused AOT kernel and match independent reference."""
    torch.manual_seed(1)
    packs = _pack_inputs(m, 128, (nh + 2 * nkv) * hd, seed=101)
    bias = _bias_vec((nh + 2 * nkv) * hd, with_bias=True)
    cos, sin = _tables(m, rot_half)
    k_before = torch.randn((nkv, cap, hd), device=_DEV, dtype=torch.bfloat16)
    v_before = torch.randn((nkv, cap, hd), device=_DEV, dtype=torch.bfloat16)
    k_cache, v_cache = k_before.clone(), v_before.clone()

    launched: list[bool] = []
    real_launch = hf8_ops._aot.launch

    def spy_launch(name, tensors, scalars):
        if name == "hf8_qkv_bias_rope_kvcache":
            ok = real_launch(name, tensors, scalars)
            launched.append(ok)
            return ok
        return real_launch(name, tensors, scalars)

    orig_launch = hf8_ops._aot.launch
    hf8_ops._aot.launch = spy_launch
    try:
        out = hf8_ops.hifloat8_qkv_rope_epilogue.kvcache_bias_rope(
            packs.x, packs.weight, bias, cos, sin, k_cache, v_cache, nh, nkv, hd, start=start, q_bnsd=True
        )
    finally:
        hf8_ops._aot.launch = orig_launch
    assert launched == [True], f"expected one successful fused launch, got {launched}"

    ref = _bias_rope_ref(
        packs.x, packs.weight, bias, cos[:m], sin[:m], nh=nh, nkv=nkv, hd=hd, rotary_dim=2 * rot_half
    )
    q_rot, k_arg, v_arg = out
    assert q_rot.shape == (1, m, nh, hd) and q_rot.dtype == torch.bfloat16
    assert k_arg.shape == (1, cap, nkv, hd) and v_arg.shape == (1, cap, nkv, hd)
    assert _rel_l2(q_rot, ref["q"]) < 0.04
    assert _rel_l2(k_cache[:, start : start + m], ref["k"]) < 0.04
    assert _rel_l2(v_cache[:, start : start + m], ref["v"]) < 0.04
    _assert_cache_untouched(k_before, k_cache, start, m)
    _assert_cache_untouched(v_before, v_cache, start, m)


@pytest.mark.parametrize("force_mode", ["noncontig", "launch_false", "native_disabled"])
@pytest.mark.parametrize("q_bnsd", [True, False])
@pytest.mark.parametrize("with_bias", [True, False])
def test_bias_rope_fallback_forcing_routes_gqa_bias_and_q_bnsd(monkeypatch, force_mode, q_bnsd, with_bias):
    """GQA fallback via non-contiguous KV, launch miss, or native-disabled adds bias once and matches reference."""
    torch.manual_seed(2)
    m, start, cap, nh, nkv, hd, rot_half = 10, 6, 40, 8, 2, 128, 40
    packs = _pack_inputs(m, 96, (nh + 2 * nkv) * hd, seed=202)
    # Distinctive positive bias offset: double-add or missing bias shifts outputs far beyond tolerance.
    bias = _bias_vec((nh + 2 * nkv) * hd, with_bias=with_bias, offset=1.5)
    cos, sin = _tables(m, rot_half)
    k_full = torch.randn((nkv, cap * 2 + 8, hd), device=_DEV, dtype=torch.bfloat16)
    v_full = torch.randn((nkv, cap * 2 + 8, hd), device=_DEV, dtype=torch.bfloat16)

    if force_mode == "noncontig":
        k_view, v_view = k_full[:, ::2], v_full[:, ::2]
        k_view = k_view[:, :cap]
        v_view = v_view[:, :cap]
        assert not k_view.is_contiguous() and not v_view.is_contiguous()
        k_before, v_before = k_view.cpu().clone(), v_view.cpu().clone()
    else:
        k_view, v_view = k_full[:, :cap].clone(), v_full[:, :cap].clone()
        k_before, v_before = k_view.cpu().clone(), v_view.cpu().clone()

    attempted: list[str] = []
    real_launch = hf8_ops._aot.launch

    def spy_launch(name, tensors, scalars):
        if name == "hf8_qkv_bias_rope_kvcache":
            attempted.append(name)
            if force_mode == "launch_false":
                return False
            raise _ForbiddenLaunch("bias rope AOT must not launch on non-contiguous cache")
        return real_launch(name, tensors, scalars)

    monkeypatch.setattr(hf8_ops._aot, "launch", spy_launch)
    if force_mode == "native_disabled":
        monkeypatch.setattr(_native, "enabled", lambda: False)

    out = hf8_ops.hifloat8_qkv_rope_epilogue.kvcache_bias_rope(
        packs.x, packs.weight, bias, cos, sin, k_view, v_view, nh, nkv, hd, start=start, q_bnsd=q_bnsd
    )
    if force_mode == "launch_false":
        assert attempted == ["hf8_qkv_bias_rope_kvcache"], f"expected AOT attempt before fallback, got {attempted}"
    else:
        assert attempted == [], f"guard must reject AOT before launch, got {attempted}"

    ref = _bias_rope_ref(
        packs.x, packs.weight, bias, cos[:m], sin[:m], nh=nh, nkv=nkv, hd=hd, rotary_dim=2 * rot_half
    )
    if q_bnsd:
        q_rot, k_arg, v_arg = out
        assert k_arg.shape == (1, cap, nkv, hd) and v_arg.shape == (1, cap, nkv, hd)
    else:
        q_rot = out
    assert q_rot.shape == (1, m, nh, hd) and q_rot.dtype == torch.bfloat16
    assert _rel_l2(q_rot, ref["q"]) < 0.04, f"q mismatch for {force_mode}, q_bnsd={q_bnsd}, bias={with_bias}"
    assert _rel_l2(k_view[:, start : start + m], ref["k"]) < 0.04
    assert _rel_l2(v_view[:, start : start + m], ref["v"]) < 0.04
    assert torch.equal(k_view.cpu()[:, :start], k_before[:, :start])
    assert torch.equal(k_view.cpu()[:, start + m :], k_before[:, start + m :])
    assert torch.equal(v_view.cpu()[:, :start], v_before[:, :start])
    assert torch.equal(v_view.cpu()[:, start + m :], v_before[:, start + m :])


def test_bias_rope_head_dim_80_falls_back_without_aot():
    """``head_dim % 64 != 0`` blocks fusion and the Python fallback handles head_dim=80 cleanly."""
    m, start, cap, nh, nkv, hd, rot_half = 8, 3, 24, 4, 2, 80, 24
    packs = _pack_inputs(m, 64, (nh + 2 * nkv) * hd, seed=303)
    bias = _bias_vec((nh + 2 * nkv) * hd, with_bias=True)
    cos, sin = _tables(m, rot_half)
    k_cache = torch.zeros((nkv, cap, hd), device=_DEV, dtype=torch.bfloat16)
    v_cache = torch.zeros((nkv, cap, hd), device=_DEV, dtype=torch.bfloat16)

    def forbid_launch(name, tensors, scalars):
        if name == "hf8_qkv_bias_rope_kvcache":
            raise _ForbiddenLaunch("head_dim=80 must not launch bias rope kernel")
        return hf8_ops._aot.launch(name, tensors, scalars)

    orig_launch = hf8_ops._aot.launch
    hf8_ops._aot.launch = forbid_launch
    try:
        out = hf8_ops.hifloat8_qkv_rope_epilogue.kvcache_bias_rope(
            packs.x, packs.weight, bias, cos, sin, k_cache, v_cache, nh, nkv, hd, start=start, q_bnsd=True
        )
    finally:
        hf8_ops._aot.launch = orig_launch

    ref = _bias_rope_ref(
        packs.x, packs.weight, bias, cos[:m], sin[:m], nh=nh, nkv=nkv, hd=hd, rotary_dim=2 * rot_half
    )
    assert _rel_l2(out[0], ref["q"]) < 0.04
    assert _rel_l2(k_cache[:, start : start + m], ref["k"]) < 0.04
    assert _rel_l2(v_cache[:, start : start + m], ref["v"]) < 0.04


@pytest.mark.parametrize("rot_half", [12, 20])
def test_bias_rope_rot_half_not_multiple_8_falls_back_safely(rot_half):
    """Unaligned rot_half (% 8 != 0, the 507035 vector-load trigger) never reaches AOT and falls back correctly."""
    m, start, cap, nh, nkv, hd = 8, 4, 24, 8, 2, 128
    packs = _pack_inputs(m, 64, (nh + 2 * nkv) * hd, seed=404)
    cos, sin = _tables(m, rot_half)
    k_cache = torch.zeros((nkv, cap, hd), device=_DEV, dtype=torch.bfloat16)
    v_cache = torch.zeros((nkv, cap, hd), device=_DEV, dtype=torch.bfloat16)

    def forbid_launch(name, tensors, scalars):
        if name == "hf8_qkv_bias_rope_kvcache":
            raise _ForbiddenLaunch(f"rot_half={rot_half} unaligned must not launch")
        return hf8_ops._aot.launch(name, tensors, scalars)

    orig_launch = hf8_ops._aot.launch
    hf8_ops._aot.launch = forbid_launch
    try:
        out = hf8_ops.hifloat8_qkv_rope_epilogue.kvcache_bias_rope(
            packs.x, packs.weight, None, cos, sin, k_cache, v_cache, nh, nkv, hd, start=start, q_bnsd=True
        )
    finally:
        hf8_ops._aot.launch = orig_launch

    ref = _bias_rope_ref(
        packs.x, packs.weight, None, cos[:m], sin[:m], nh=nh, nkv=nkv, hd=hd, rotary_dim=2 * rot_half
    )
    assert _rel_l2(out[0], ref["q"]) < 0.04
    assert _rel_l2(k_cache[:, start : start + m], ref["k"]) < 0.04
    assert _rel_l2(v_cache[:, start : start + m], ref["v"]) < 0.04


def test_bias_rope_rot_half_zero_matches_no_rotation_in_both_paths(monkeypatch):
    """rot_half=0 applies bias and no rotation without crashing or emitting wrong shapes on either path."""
    m, start, cap, nh, nkv, hd = 6, 2, 16, 4, 2, 128
    packs = _pack_inputs(m, 64, (nh + 2 * nkv) * hd, seed=505)
    bias = _bias_vec((nh + 2 * nkv) * hd, with_bias=True)
    cos = torch.empty((m, 0), device=_DEV, dtype=torch.float32)
    sin = torch.empty((m, 0), device=_DEV, dtype=torch.float32)

    ref = _bias_rope_ref(packs.x, packs.weight, bias, cos[:m], sin[:m], nh=nh, nkv=nkv, hd=hd, rotary_dim=0)
    for force_launch_false in (False, True):
        k_cache = torch.full((nkv, cap, hd), -5.0, device=_DEV, dtype=torch.bfloat16)
        v_cache = torch.full((nkv, cap, hd), -6.0, device=_DEV, dtype=torch.bfloat16)
        if force_launch_false:
            real_launch = hf8_ops._aot.launch

            def miss_launch(name, tensors, scalars, _real=real_launch):
                return False if name == "hf8_qkv_bias_rope_kvcache" else _real(name, tensors, scalars)

            monkeypatch.setattr(hf8_ops._aot, "launch", miss_launch)
        out = hf8_ops.hifloat8_qkv_rope_epilogue.kvcache_bias_rope(
            packs.x, packs.weight, bias, cos, sin, k_cache, v_cache, nh, nkv, hd, start=start, q_bnsd=True
        )
        assert out[0].shape == (1, m, nh, hd) and out[0].dtype == torch.bfloat16
        assert _rel_l2(out[0], ref["q"]) < 0.04
        assert _rel_l2(k_cache[:, start : start + m], ref["k"]) < 0.04
        assert _rel_l2(v_cache[:, start : start + m], ref["v"]) < 0.04


def test_bias_rope_fp16_strided_cache_fallback_preserves_dtype_and_unwritten():
    """FP16 non-contiguous KV caches skip AOT and receive correctly converted values via strided copy."""
    m, start, cap, nh, nkv, hd, rot_half = 8, 3, 20, 8, 2, 128, 32
    packs = _pack_inputs(m, 64, (nh + 2 * nkv) * hd, seed=606)
    bias = _bias_vec((nh + 2 * nkv) * hd, with_bias=True)
    cos, sin = _tables(m, rot_half)
    base_k = torch.full((nkv, cap * 2, hd), -9.0, device=_DEV, dtype=torch.float16)
    base_v = torch.full((nkv, cap * 2, hd), -8.0, device=_DEV, dtype=torch.float16)
    keys, values = base_k[:, 0 : 2 * cap : 2], base_v[:, 0 : 2 * cap : 2]
    assert not keys.is_contiguous() and keys.dtype == torch.float16

    def forbid_launch(name, tensors, scalars):
        if name == "hf8_qkv_bias_rope_kvcache":
            raise _ForbiddenLaunch("fp16 cache must not launch bf16 kernel")
        return hf8_ops._aot.launch(name, tensors, scalars)

    orig_launch = hf8_ops._aot.launch
    hf8_ops._aot.launch = forbid_launch
    try:
        hf8_ops.hifloat8_qkv_rope_epilogue.kvcache_bias_rope(
            packs.x, packs.weight, bias, cos, sin, keys, values, nh, nkv, hd, start=start, q_bnsd=False
        )
    finally:
        hf8_ops._aot.launch = orig_launch

    assert keys.dtype == torch.float16 and values.dtype == torch.float16
    ref = _bias_rope_ref(
        packs.x, packs.weight, bias, cos[:m], sin[:m], nh=nh, nkv=nkv, hd=hd, rotary_dim=2 * rot_half
    )
    assert _rel_l2(keys[:, start : start + m], ref["k"].to(torch.float16)) < 0.01
    assert _rel_l2(values[:, start : start + m], ref["v"].to(torch.float16)) < 0.01
    # Untouched columns of the strided view and odd interleaved columns of the backing buffer stay intact.
    assert torch.all(keys[:, :start] == -9.0)
    assert torch.all(values[:, start + m :] == -8.0)
    assert torch.all(base_k[:, 1::2] == -9.0)
    assert torch.all(base_v[:, 1::2] == -8.0)


@pytest.mark.parametrize("mode", ["fused", "fallback"])
def test_bias_rope_extra_rows_cos_uses_first_m_rows(monkeypatch, mode):
    """With extra leading rows in cos/sin, both fused and fallback use rows 0..m-1 (not stride-2 rows)."""
    m, start, cap, nh, nkv, hd, rot_half = 6, 2, 20, 4, 2, 128, 32
    packs = _pack_inputs(m, 64, (nh + 2 * nkv) * hd, seed=707)
    bias = _bias_vec((nh + 2 * nkv) * hd, with_bias=True)
    cos_full, sin_full = _tables(2 * m, rot_half, seed=77)
    # Ensure row 0..m-1 differ from both later rows and the strided 0,2,4... subsequence.
    assert not torch.allclose(cos_full[:m], cos_full[m : 2 * m])
    assert not torch.allclose(cos_full[:m], cos_full[0 : 2 * m : 2])
    k_cache = torch.zeros((nkv, cap, hd), device=_DEV, dtype=torch.bfloat16)
    v_cache = torch.zeros((nkv, cap, hd), device=_DEV, dtype=torch.bfloat16)

    launched: list[bool] = []
    real_launch = hf8_ops._aot.launch

    def spy_launch(name, tensors, scalars):
        if name == "hf8_qkv_bias_rope_kvcache":
            if mode == "fallback":
                launched.append(False)
                return False
            ok = real_launch(name, tensors, scalars)
            launched.append(ok)
            return ok
        return real_launch(name, tensors, scalars)

    monkeypatch.setattr(hf8_ops._aot, "launch", spy_launch)
    out = hf8_ops.hifloat8_qkv_rope_epilogue.kvcache_bias_rope(
        packs.x, packs.weight, bias, cos_full, sin_full, k_cache, v_cache, nh, nkv, hd, start=start, q_bnsd=True
    )
    assert len(launched) == 1 and launched[0] is (mode == "fused"), f"unexpected launch trace {launched}"

    ref = _bias_rope_ref(
        packs.x, packs.weight, bias, cos_full[:m].contiguous(), sin_full[:m].contiguous(),
        nh=nh, nkv=nkv, hd=hd, rotary_dim=2 * rot_half,
    )
    assert _rel_l2(out[0], ref["q"]) < 0.04
    assert _rel_l2(k_cache[:, start : start + m], ref["k"]) < 0.04
    assert _rel_l2(v_cache[:, start : start + m], ref["v"]) < 0.04


@pytest.mark.parametrize("start", [-3, 12])
def test_bias_rope_capacity_guard_blocks_out_of_bounds_aot_write(start):
    """start < 0 or start + m > cache capacity never reaches AOT kernel; Python raises cleanly."""
    m, cap, nh, nkv, hd, rot_half = 8, 16, 4, 2, 128, 32
    packs = _pack_inputs(m, 64, (nh + 2 * nkv) * hd, seed=808)
    cos, sin = _tables(m, rot_half)
    k_cache = torch.zeros((nkv, cap, hd), device=_DEV, dtype=torch.bfloat16)
    v_cache = torch.zeros((nkv, cap, hd), device=_DEV, dtype=torch.bfloat16)

    def forbid_launch(name, tensors, scalars):
        if name == "hf8_qkv_bias_rope_kvcache":
            raise _ForbiddenLaunch("out-of-bounds KV write must not launch kernel")
        return hf8_ops._aot.launch(name, tensors, scalars)

    orig_launch = hf8_ops._aot.launch
    hf8_ops._aot.launch = forbid_launch
    try:
        with pytest.raises((ValueError, RuntimeError)):
            hf8_ops.hifloat8_qkv_rope_epilogue.kvcache_bias_rope(
                packs.x, packs.weight, None, cos, sin, k_cache, v_cache, nh, nkv, hd, start=start, q_bnsd=True
            )
    finally:
        hf8_ops._aot.launch = orig_launch
    assert torch.isfinite(torch.randn((4,), device=_DEV)).all()


@pytest.mark.parametrize("case", ["fp16_kv", "rot_half_40_unaligned", "rotary_40_partial", "noncontig_kv"])
def test_norm_rope_kvcache_aot_guards_route_to_fallback(monkeypatch, case):
    """Opt-in AOT norm-rope guard rejects unsafe dtypes/shapes and falls back to reference-consistent output."""
    monkeypatch.setenv("XINFER_HF8_KVCACHE_NORM_ROPE_AOT", "1")
    m, start, cap, nh, nkv, hd = 8, 4, 28, 8, 2, 128
    rotary_dim = 80 if case == "rot_half_40_unaligned" else (40 if case == "rotary_40_partial" else 64)
    packs = _pack_inputs(m, 64, (2 * nh + 2 * nkv) * hd, seed=909)
    q_norm = torch.randn((hd,), device=_DEV, dtype=torch.bfloat16) * 0.1
    k_norm = torch.randn((hd,), device=_DEV, dtype=torch.bfloat16) * 0.1
    cos, sin = _tables(m, rotary_dim // 2)
    eps = 1e-6

    cache_dtype = torch.float16 if case == "fp16_kv" else torch.bfloat16
    if case == "noncontig_kv":
        k_base = torch.randn((nkv, cap * 2, hd), device=_DEV, dtype=cache_dtype)
        v_base = torch.randn((nkv, cap * 2, hd), device=_DEV, dtype=cache_dtype)
        k_cache, v_cache = k_base[:, : 2 * cap : 2], v_base[:, : 2 * cap : 2]
        assert not k_cache.is_contiguous()
    else:
        k_cache = torch.randn((nkv, cap, hd), device=_DEV, dtype=cache_dtype)
        v_cache = torch.randn((nkv, cap, hd), device=_DEV, dtype=cache_dtype)
    k_before, v_before = k_cache.clone(), v_cache.clone()

    attempts: list[str] = []
    real_launch = hf8_ops._aot.launch

    def spy_launch(name, tensors, scalars):
        if name == "hf8_qkv_norm_rope_kvcache":
            attempts.append(name)
            return False
        return real_launch(name, tensors, scalars)

    monkeypatch.setattr(hf8_ops._aot, "launch", spy_launch)
    q_out, g_out = hf8_ops.hifloat8_qkv_rope_epilogue.kvcache_norm_rope(
        packs.x, packs.weight, q_norm, k_norm, cos, sin, k_cache, v_cache, start,
        nh, nkv, hd, rotary_dim, eps, emit_q_gate=True, q_gate_interleaved=False,
    )
    assert attempts == [], f"guard failed: AOT attempted for case={case}"

    ref = _norm_rope_ref(
        packs.x, packs.weight, q_norm, k_norm, cos[:m], sin[:m],
        nh=nh, nkv=nkv, hd=hd, rotary_dim=rotary_dim, eps=eps, interleaved=False,
    )
    assert q_out.shape == (nh, m, hd)
    assert _rel_l2(q_out, ref["q_bnsd"]) < 0.02
    assert _rel_l2(g_out, ref["gate"]) < 0.01
    assert _rel_l2(k_cache[:, start : start + m].float(), ref["k"].float()) < 0.02
    assert _rel_l2(v_cache[:, start : start + m].float(), ref["v"].float()) < 0.02
    assert torch.equal(k_before.cpu()[:, :start], k_cache.detach().cpu()[:, :start])
    assert torch.equal(k_before.cpu()[:, start + m :], k_cache.detach().cpu()[:, start + m :])
    assert torch.equal(v_before.cpu()[:, :start], v_cache.detach().cpu()[:, :start])
    assert torch.equal(v_before.cpu()[:, start + m :], v_cache.detach().cpu()[:, start + m :])


def test_norm_rope_kvcache_aot_legal_boundary_with_extra_rows_cos(monkeypatch):
    """rot_half == head_dim // 2 remains legal AOT and uses the first m rows of wider-row tables."""
    monkeypatch.setenv("XINFER_HF8_KVCACHE_NORM_ROPE_AOT", "1")
    m, start, cap, nh, nkv, hd, rotary_dim = 8, 4, 32, 8, 2, 128, 128
    rot_half = rotary_dim // 2
    packs = _pack_inputs(m, 64, (2 * nh + 2 * nkv) * hd, seed=1001)
    q_norm = torch.randn((hd,), device=_DEV, dtype=torch.bfloat16) * 0.1
    k_norm = torch.randn((hd,), device=_DEV, dtype=torch.bfloat16) * 0.1
    cos_full, sin_full = _tables(2 * m, rot_half, seed=1002)
    eps = 1e-6
    k_before = torch.randn((nkv, cap, hd), device=_DEV, dtype=torch.bfloat16)
    v_before = torch.randn((nkv, cap, hd), device=_DEV, dtype=torch.bfloat16)
    k_cache, v_cache = k_before.clone(), v_before.clone()

    launched: list[bool] = []
    real_launch = hf8_ops._aot.launch

    def spy_launch(name, tensors, scalars):
        if name == "hf8_qkv_norm_rope_kvcache":
            ok = real_launch(name, tensors, scalars)
            launched.append(ok)
            return ok
        return real_launch(name, tensors, scalars)

    monkeypatch.setattr(hf8_ops._aot, "launch", spy_launch)
    q_out, g_out = hf8_ops.hifloat8_qkv_rope_epilogue.kvcache_norm_rope(
        packs.x, packs.weight, q_norm, k_norm, cos_full, sin_full, k_cache, v_cache, start,
        nh, nkv, hd, rotary_dim, eps, emit_q_gate=True, q_gate_interleaved=False,
    )
    assert launched == [True], f"legal aligned envelope should use AOT, got {launched}"

    ref = _norm_rope_ref(
        packs.x, packs.weight, q_norm, k_norm, cos_full[:m].contiguous(), sin_full[:m].contiguous(),
        nh=nh, nkv=nkv, hd=hd, rotary_dim=rotary_dim, eps=eps, interleaved=False,
    )
    assert _rel_l2(q_out, ref["q_bnsd"]) < 0.02
    assert _rel_l2(g_out, ref["gate"]) < 0.01
    assert _rel_l2(k_cache[:, start : start + m], ref["k"]) < 0.02
    assert _rel_l2(v_cache[:, start : start + m], ref["v"]) < 0.02
    _assert_cache_untouched(k_before, k_cache, start, m)
    _assert_cache_untouched(v_before, v_cache, start, m)


@pytest.mark.parametrize("bad_kind", ["rot_exceeds_half_hd", "cos_width_short", "start_overflow"])
def test_norm_rope_kvcache_new_guards_never_launch_aot(monkeypatch, bad_kind):
    """Negative cases that specifically target rot_half <= hd//2, cos width, and start capacity guards."""
    monkeypatch.setenv("XINFER_HF8_KVCACHE_NORM_ROPE_AOT", "1")
    m, nh, nkv, hd = 8, 8, 2, 64
    rotary_dim = 128 if bad_kind == "rot_exceeds_half_hd" else 64  # hd=64, rot_half=64 > hd//2=32 only fails new guard
    start, cap = (12, 16) if bad_kind == "start_overflow" else (0, 16)  # start+m=20 > cap=16
    rot_half = rotary_dim // 2
    cos_w = 16 if bad_kind == "cos_width_short" else rot_half
    packs = _pack_inputs(m, 64, (2 * nh + 2 * nkv) * hd, seed=1111)
    q_norm = torch.zeros((hd,), device=_DEV, dtype=torch.bfloat16)
    k_norm = torch.zeros((hd,), device=_DEV, dtype=torch.bfloat16)
    cos = torch.ones((m, cos_w), device=_DEV, dtype=torch.float32)
    sin = torch.zeros((m, cos_w), device=_DEV, dtype=torch.float32)
    k_cache = torch.zeros((nkv, cap, hd), device=_DEV, dtype=torch.bfloat16)
    v_cache = torch.zeros((nkv, cap, hd), device=_DEV, dtype=torch.bfloat16)

    def forbid_launch(name, tensors, scalars):
        if name == "hf8_qkv_norm_rope_kvcache":
            raise _ForbiddenLaunch(f"guard failed for {bad_kind}")
        return hf8_ops._aot.launch(name, tensors, scalars)

    monkeypatch.setattr(hf8_ops._aot, "launch", forbid_launch)
    # _ForbiddenLaunch subclasses AssertionError, so it escapes the expected (ValueError, RuntimeError) match.
    with pytest.raises((ValueError, RuntimeError)):
        hf8_ops.hifloat8_qkv_rope_epilogue.kvcache_norm_rope(
            packs.x, packs.weight, q_norm, k_norm, cos, sin, k_cache, v_cache, start,
            nh, nkv, hd, rotary_dim, 1e-6, emit_q_gate=True, q_gate_interleaved=False,
        )


@pytest.mark.parametrize("rot_half", [16, 48, 96])
def test_prefill_norm_rope_hf8_rejects_non32_non64_rot_half(rot_half):
    """prefill_norm_rope_hf8 returns None (caller fallback contract) without launching for rot_half=16/48/96."""
    m, nh, nkv, hd = 8, 8, 2, 256
    rotary_dim = 2 * rot_half
    packs = _pack_inputs(m, 64, (2 * nh + 2 * nkv) * hd, seed=1212)
    q_norm = torch.zeros((hd,), device=_DEV, dtype=torch.bfloat16)
    k_norm = torch.zeros((hd,), device=_DEV, dtype=torch.bfloat16)
    cos = torch.ones((m, rot_half), device=_DEV, dtype=torch.float32)
    sin = torch.zeros((m, rot_half), device=_DEV, dtype=torch.float32)
    k_bnsd = torch.zeros((nkv, m, hd), device=_DEV, dtype=torch.bfloat16)
    v_bnsd = torch.zeros((nkv, m, hd), device=_DEV, dtype=torch.bfloat16)

    def forbid_launch(name, tensors, scalars):
        if name == "hf8_qkv_norm_rope_prefill_hf8":
            raise _ForbiddenLaunch(f"prefill_hf8 must not launch for rot_half={rot_half}")
        return hf8_ops._aot.launch(name, tensors, scalars)

    orig_launch = hf8_ops._aot.launch
    hf8_ops._aot.launch = forbid_launch
    try:
        res = hf8_ops.hifloat8_qkv_rope_epilogue.prefill_norm_rope_hf8(
            packs.x, packs.weight, q_norm, k_norm, cos, sin, k_bnsd, v_bnsd,
            nh, nkv, hd, rotary_dim, 1e-6,
        )
    finally:
        hf8_ops._aot.launch = orig_launch
    assert res is None


@pytest.mark.parametrize("rot_half", [16, 48, 96])
def test_kvcache_norm_rope_hf8_rejects_non32_non64_rot_half(rot_half):
    """kvcache_norm_rope_hf8 keeps RuntimeError contract without launching on unsupported rot_half."""
    m, cap, start, nh, nkv, hd = 8, 24, 4, 8, 2, 256
    rotary_dim = 2 * rot_half
    packs = _pack_inputs(m, 64, (2 * nh + 2 * nkv) * hd, seed=1313)
    q_norm = torch.zeros((hd,), device=_DEV, dtype=torch.bfloat16)
    k_norm = torch.zeros((hd,), device=_DEV, dtype=torch.bfloat16)
    cos = torch.ones((m, rot_half), device=_DEV, dtype=torch.float32)
    sin = torch.zeros((m, rot_half), device=_DEV, dtype=torch.float32)
    keys_hf8 = torch.zeros((nkv, cap, hd), device=_DEV, dtype=torch.uint8)
    vals_hf8 = torch.zeros((nkv, cap, hd), device=_DEV, dtype=torch.uint8)
    kv_scales = torch.ones((2,), device=_DEV, dtype=torch.float32)

    def forbid_launch(name, tensors, scalars):
        if name == "hf8_qkv_norm_rope_kvcache_hf8":
            raise _ForbiddenLaunch(f"kvcache_hf8 must not launch for rot_half={rot_half}")
        return hf8_ops._aot.launch(name, tensors, scalars)

    orig_launch = hf8_ops._aot.launch
    hf8_ops._aot.launch = forbid_launch
    try:
        with pytest.raises(RuntimeError):
            hf8_ops.hifloat8_qkv_rope_epilogue.kvcache_norm_rope_hf8(
                packs.x, packs.weight, q_norm, k_norm, cos, sin, keys_hf8, vals_hf8, kv_scales,
                start, nh, nkv, hd, rotary_dim, 1e-6,
            )
    finally:
        hf8_ops._aot.launch = orig_launch


def _dequant_q_rows(q_u8: torch.Tensor, row_s: torch.Tensor) -> torch.Tensor:
    """Dequantize each token row of ``q_bnsd_hf8 [nh, m, hd]`` with its per-token scale ``row_s [m]``."""
    m = q_u8.shape[1]
    rows = []
    for r in range(m):
        rows.append(hf8_ref.dequantize(q_u8[:, r, :].cpu(), row_s[r : r + 1].cpu()).reshape(-1))
    return torch.stack(rows, dim=0).to(torch.bfloat16)


def test_prefill_norm_rope_hf8_production_shape_matches_reference():
    """Tightened gates still allow production prefill_hf8 (hd=256, rot_half=32) and match reference."""
    m, nh, nkv, hd, rotary_dim = 8, 8, 2, 256, 64
    rot_half = rotary_dim // 2
    packs = _pack_inputs(m, 64, (2 * nh + 2 * nkv) * hd, seed=1414)
    q_norm = torch.randn((hd,), device=_DEV, dtype=torch.bfloat16) * 0.1
    k_norm = torch.randn((hd,), device=_DEV, dtype=torch.bfloat16) * 0.1
    cos, sin = _tables(m, rot_half, seed=1415)
    k_bnsd = torch.zeros((nkv, m, hd), device=_DEV, dtype=torch.bfloat16)
    v_bnsd = torch.zeros((nkv, m, hd), device=_DEV, dtype=torch.bfloat16)

    res = hf8_ops.hifloat8_qkv_rope_epilogue.prefill_norm_rope_hf8(
        packs.x, packs.weight, q_norm, k_norm, cos, sin, k_bnsd, v_bnsd, nh, nkv, hd, rotary_dim, 1e-6
    )
    assert res is not None
    q_u8, row_s, gate_out = res
    assert q_u8.shape == (nh, m, hd) and row_s.shape == (m,) and gate_out.shape == (m, nh * hd)

    ref = _norm_rope_ref(
        packs.x, packs.weight, q_norm, k_norm, cos[:m], sin[:m],
        nh=nh, nkv=nkv, hd=hd, rotary_dim=rotary_dim, eps=1e-6, interleaved=True,
    )
    assert torch.equal(gate_out.cpu(), ref["gate"])
    assert _rel_l2(k_bnsd, ref["k"]) < 0.03
    assert _rel_l2(v_bnsd, ref["v"]) < 0.02
    assert _rel_l2(_dequant_q_rows(q_u8, row_s), ref["q_rows"]) < 0.08


def test_kvcache_norm_rope_hf8_production_shape_matches_reference():
    """Tightened gates still allow production kvcache_norm_rope_hf8 (hd=256, rot_half=32) and match reference."""
    m, cap, start, nh, nkv, hd, rotary_dim = 8, 24, 5, 8, 2, 256, 64
    rot_half = rotary_dim // 2
    packs = _pack_inputs(m, 64, (2 * nh + 2 * nkv) * hd, seed=1515)
    q_norm = torch.randn((hd,), device=_DEV, dtype=torch.bfloat16) * 0.1
    k_norm = torch.randn((hd,), device=_DEV, dtype=torch.bfloat16) * 0.1
    cos, sin = _tables(m, rot_half, seed=1516)
    eps = 1e-6
    keys_hf8 = torch.zeros((nkv, cap, hd), device=_DEV, dtype=torch.uint8)
    vals_hf8 = torch.zeros((nkv, cap, hd), device=_DEV, dtype=torch.uint8)

    ref = _norm_rope_ref(
        packs.x, packs.weight, q_norm, k_norm, cos[:m], sin[:m],
        nh=nh, nkv=nkv, hd=hd, rotary_dim=rotary_dim, eps=eps, interleaved=False,
    )
    k_s = (ref["k"].float().abs().max() / 16.0).clamp_min(1e-6)
    v_s = (ref["v"].float().abs().max() / 16.0).clamp_min(1e-6)
    kv_scales = torch.stack([k_s, v_s]).to(_DEV).to(torch.float32)

    q_u8, row_s, gate_out = hf8_ops.hifloat8_qkv_rope_epilogue.kvcache_norm_rope_hf8(
        packs.x, packs.weight, q_norm, k_norm, cos, sin, keys_hf8, vals_hf8, kv_scales,
        start, nh, nkv, hd, rotary_dim, eps,
    )
    assert q_u8.shape == (nh, m, hd) and row_s.shape == (m,) and gate_out.shape == (m, nh * hd)
    assert torch.equal(gate_out.cpu(), ref["gate"])
    k_deq = hf8_ref.dequantize(keys_hf8[:, start : start + m].cpu(), kv_scales[0:1].cpu())
    v_deq = hf8_ref.dequantize(vals_hf8[:, start : start + m].cpu(), kv_scales[1:2].cpu())
    assert _rel_l2(k_deq, ref["k"]) < 0.08
    assert _rel_l2(v_deq, ref["v"]) < 0.08
    assert _rel_l2(_dequant_q_rows(q_u8, row_s), ref["q_rows"]) < 0.08
