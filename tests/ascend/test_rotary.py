"""Unit tests for general CANN ``npu_rotary_mul`` helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from xinfer.ops.backends.ascend.bf16 import _rotary
from xinfer.ops.reference.gemm import rope_qk_heads
from xinfer.ops.reference.rope import rope_full as reference_rope_full


def _fake_npu_rotary_mul(x: torch.Tensor, c2: torch.Tensor, s2: torch.Tensor, rotary_mode: str = "half"):
    assert rotary_mode == "half"
    half = x.shape[-1] // 2
    xf, cf, sf = x.float(), c2.float(), s2.float()
    rot_x = torch.cat((-xf[..., half:], xf[..., :half]), dim=-1)
    return (xf * cf + rot_x * sf).to(x.dtype).contiguous()


def test_rotary_preserves_fp32_angles_until_after_cancellation(monkeypatch):
    monkeypatch.setattr(_rotary, "torch_npu", SimpleNamespace(npu_rotary_mul=_fake_npu_rotary_mul))
    q = torch.full((1, 2, 1, 128), 16.0, dtype=torch.bfloat16)
    theta = torch.full((1, 2, 64), torch.pi / 4 - 0.002)
    cos, sin = theta.cos(), theta.sin()
    assert torch.equal(cos.bfloat16(), sin.bfloat16())
    expected, _ = reference_rope_full(q, q, cos, sin, 128)
    assert expected[0, 0, 0, 0] > 0
    rotated, _ = _rotary.npu_rope_full(q, q, cos, sin, 128)
    assert torch.equal(rotated, expected)


@pytest.mark.parametrize(
    ("b", "seq", "hq", "hkv", "dim", "rot", "cos_b", "split_qkv"),
    [
        (1, 32, 16, 2, 128, 128, 1, True),
        (1, 19, 16, 2, 128, 128, 1, False),
        (4, 16, 8, 2, 256, 64, 4, False),
        (4, 16, 8, 2, 256, 64, 1, True),
    ],
)
def test_npu_rope_full_matches_reference(monkeypatch, b, seq, hq, hkv, dim, rot, cos_b, split_qkv):
    torch.manual_seed(7)
    monkeypatch.setattr(_rotary, "torch_npu", SimpleNamespace(npu_rotary_mul=_fake_npu_rotary_mul))
    if split_qkv:
        packed = torch.randn(b * seq, (hq + 2 * hkv) * dim, dtype=torch.bfloat16)
        q0, k0, _ = packed.split((hq * dim, hkv * dim, hkv * dim), dim=-1)
        q, k = q0.view(b, seq, hq, dim), k0.view(b, seq, hkv, dim)
    else:
        q = torch.randn(b, seq, hq, dim, dtype=torch.bfloat16)
        k = torch.randn(b, seq, hkv, dim, dtype=torch.bfloat16)
    theta = torch.randn(cos_b, seq, rot // 2, dtype=torch.float32)
    cos, sin = theta.cos(), theta.sin()

    rq, rk = _rotary.npu_rope_full(q, k, cos, sin, rot)
    rq_ref, rk_ref = reference_rope_full(q, k, cos, sin, rot)
    assert rq.is_contiguous() and rk.is_contiguous()
    torch.testing.assert_close(rq, rq_ref, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(rk, rk_ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(("rows", "heads", "dim", "half"), [(17, 16, 64, 32), (12, 16, 80, 40), (9, 8, 128, 32)])
def test_npu_packed_qkv_rope_matches_reference(monkeypatch, rows, heads, dim, half):
    torch.manual_seed(11)
    monkeypatch.setattr(_rotary, "torch_npu", SimpleNamespace(npu_rotary_mul=_fake_npu_rotary_mul))
    y = torch.randn(rows, 3 * heads * dim, dtype=torch.bfloat16)
    theta = torch.randn(rows, half, dtype=torch.float32)
    cos, sin = theta.cos(), theta.sin()

    got = _rotary.npu_packed_qkv_rope(y, cos, sin, heads, dim)
    want = rope_qk_heads(y.float(), cos, sin, heads, dim).to(torch.bfloat16)
    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)
