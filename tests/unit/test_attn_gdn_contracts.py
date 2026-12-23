"""Pure-CPU unit tests for HiFloat8 attention mask/cu caches, scale-5 packing and GDN CANN envelope."""

from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch

from xinfer.ops.backends.ascend import _native
from xinfer.ops.backends.ascend.hifp8 import attn as hf8_attn, matmul as hf8_mm, ops as hf8_ops


@pytest.fixture(autouse=True)
def _no_npu_capture(monkeypatch):
    monkeypatch.setattr(_native, "capturing", lambda *args, **kwargs: False)


def test_block_diag_mask_uses_total_arg_and_cache_key():
    dev = torch.device("cpu")
    m10_a = hf8_attn._hf8_block_diag_mask((0, 3, 8), dev, 10)
    m10_b = hf8_attn._hf8_block_diag_mask((0, 3, 12), dev, 10)
    m8 = hf8_attn._hf8_block_diag_mask((0, 3, 8), dev, 8)
    assert tuple(m10_a.shape) == (1, 1, 10, 10) and tuple(m10_b.shape) == (1, 1, 10, 10)
    assert tuple(m8.shape) == (1, 1, 8, 8)
    assert m10_a is not m8
    assert bool(m10_a[0, 0, 1, 2]) and not bool(m10_a[0, 0, 2, 4])
    assert not bool(m10_a[0, 0, 8, 9]) and bool(m10_b[0, 0, 8, 9])


def test_note_graph_tensor_and_cache_put_retire_marked(monkeypatch):
    monkeypatch.setattr(_native, "capturing", lambda dev: True)
    fake_npu_dev = SimpleNamespace(type="npu", index=0)
    t = torch.zeros(4, dtype=torch.bool)
    assert hf8_attn._note_graph_tensor(t, fake_npu_dev) is t
    assert getattr(t, "_in_graph", False) is True

    monkeypatch.setattr(_native, "capturing", lambda dev: False)
    t2 = torch.zeros(4, dtype=torch.bool)
    hf8_attn._note_graph_tensor(t2, fake_npu_dev)
    assert not getattr(t2, "_in_graph", False)

    cache = OrderedDict()
    retired_before = len(hf8_attn._RETIRED_HF8_CACHE_TENSORS)
    marked_a = torch.full((2,), True)
    marked_a._in_graph = True
    marked_b = torch.full((2,), True)
    marked_b._xc_in_graph = True
    plain = torch.full((2,), False)
    cache["a"] = marked_a
    cache["b"] = marked_b
    cache["p"] = plain
    hf8_attn._cache_put(cache, "c", torch.ones(2), cap=2)
    # Insertion order: a, b, p -> inserting c evicts a then b (both marked), keeping p and c.
    assert list(cache.keys()) == ["p", "c"]
    retired = hf8_attn._RETIRED_HF8_CACHE_TENSORS
    assert len(retired) == retired_before + 2 and retired[-2] is marked_a and retired[-1] is marked_b


def test_cache_helpers_mark_on_both_miss_and_hit_paths(monkeypatch):
    seen = []

    def _spy_note(t, device):
        seen.append(t)
        t._in_graph = True
        return t

    monkeypatch.setattr(hf8_attn, "_note_graph_tensor", _spy_note)
    dev = torch.device("cpu")
    for fn, args in (
        (hf8_attn._hf8_block_diag_mask, ((0, 4), dev, 4)),
        (hf8_attn._hf8_causal_mask, (6, dev)),
        (hf8_attn._hf8_cu_npu, ((0, 4), dev)),
    ):
        seen.clear()
        r1 = fn(*args)
        t1 = r1[0] if isinstance(r1, tuple) else r1
        r2 = fn(*args)  # cache hit path
        t2 = r2[0] if isinstance(r2, tuple) else r2
        assert t1 is t2 and len(seen) == 2 and seen[0] is t1 and seen[1] is t2
        assert getattr(t2, "_in_graph", False) is True


def test_pack_scales_5_accepts_floats_and_tensors_and_rejects_multielement(monkeypatch):
    consts = (
        torch.tensor([1.0], dtype=torch.float32),
        torch.tensor([0.0], dtype=torch.float32),
        torch.tensor([0.0625], dtype=torch.float32),
        torch.empty(1, dtype=torch.bfloat16),
        torch.empty(1, dtype=torch.uint8),
        torch.zeros(1, dtype=torch.int32),
    )
    monkeypatch.setattr(hf8_ops, "_const_attn_tensors", lambda dev: consts)
    monkeypatch.setattr(_native, "capturing", lambda *a, **k: False)

    base = hf8_ops._pack_scales_5(
        torch.device("cpu"), None, torch.tensor([0.5]), torch.tensor(0.25), p_s=None, inv_o_s=None
    )
    assert tuple(base.shape) == (5,) and base.dtype == torch.float32
    assert torch.allclose(base, torch.tensor([1.0, 0.5, 0.25, 0.0625, 0.0]))

    for p_val in (0.0625, torch.tensor(0.0625), torch.tensor([0.0625])):
        got = hf8_ops._pack_scales_5(torch.device("cpu"), 0.2, 0.5, torch.tensor(0.25), p_s=p_val, inv_o_s=0.0)
        assert torch.equal(got, torch.tensor([0.2, 0.5, 0.25, 0.0625, 0.0]))

    with pytest.raises(ValueError, match="scalar scale"):
        hf8_ops._pack_scales_5(torch.device("cpu"), None, 0.5, 0.25, p_s=torch.tensor([0.1, 0.2]))
    with pytest.raises(ValueError, match="scalar scale"):
        hf8_ops._pack_scales_5(torch.device("cpu"), None, torch.tensor([0.5, 0.6]), 0.25)
    with pytest.raises(ValueError, match="None"):
        hf8_ops._pack_scales_5(torch.device("cpu"), None, None, 0.25)


def test_cann_gdn_supported_rejects_non_npu_and_malformed_cleanly():
    qkv = torch.zeros((1, 8, 3 * 128 + 128), dtype=torch.bfloat16)
    zba_t = (torch.zeros((1, 8, 128), dtype=torch.bfloat16), torch.zeros((1, 8, 32), dtype=torch.bfloat16))
    cw = torch.zeros((3 * 128 + 128, 4), dtype=torch.bfloat16)
    args = (cw, torch.zeros(16), torch.zeros(16), torch.zeros(128), 16, 16, 128, 128, 1e-6)
    assert not hf8_mm._cann_gdn_supported(qkv, zba_t, *args)
    assert not hf8_mm._cann_gdn_supported(None, None, *args)
    assert not hf8_mm._cann_gdn_supported(qkv, [zba_t[0]], *args)
