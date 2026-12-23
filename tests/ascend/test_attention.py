"""Attention adapters preserve layout, zero-copy views, and native error boundaries."""

from inspect import unwrap
from threading import Lock
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from xinfer.ops.backends.ascend import (
    _native,
)
from xinfer.ops.backends.ascend.bf16 import (
    _gated_pack,
    attention_kvcache as akv,
    attn,
    cann_attention,
    cann_gated_delta_net,
    conv_gemm,
    square_cast,
)


@pytest.mark.parametrize(
    ("heads", "d", "batch", "m", "length", "new_pos", "q_layout", "gated"),
    [
        (16, 128, 1, 16, 16, 0, "bsnd", False),
        (16, 128, 1, 16, 48, 32, "bsnd", False),
        (16, 128, 1, 16, 128, 112, "bsnd", False),
        (16, 128, 1, 16, 784, 768, "bsnd", False),
        (16, 128, 2, 9, 1280, None, "bsnd", False),
        (8, 256, 1, 16, 48, 32, "bnsd", True),
        (8, 256, 1, 16, 464, 448, "bnsd", True),
        (8, 256, 2, 16, 480, 464, "bnsd", True),
        (8, 256, 4, 16, 512, 496, "sliced", True),
        (8, 256, 2, 32, 600, 568, "bnsd", True),
    ],
)
def test_attention_kvcache_routes_ungated_and_gated_shapes_zero_copy(
    monkeypatch, heads, d, batch, m, length, new_pos, q_layout, gated
):
    monkeypatch.setattr(akv, "_device_ok", lambda _q: True)
    monkeypatch.setattr(akv, "_WARMED_DEVICES", {None})
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            is_current_stream_capturing=lambda: False,
            current_stream=lambda _device: SimpleNamespace(npu_stream=0),
        ),
        raising=False,
    )
    launches = []

    def launch(name, tensors, scalars):
        launches.append((name, tensors, scalars))
        if "_reduce_" in name:
            tensors[1].copy_(q.reshape(batch, m, heads * d))
        return True

    monkeypatch.setattr(_native, "launch_kernel", launch)
    if q_layout == "bnsd":
        q_raw = torch.arange(batch * heads * m * d, dtype=torch.float32).to(torch.bfloat16).view(batch, heads, m, d)
        q = q_raw.transpose(1, 2)
        gate = torch.ones((batch, m, heads * d), dtype=torch.bfloat16)
    elif q_layout == "sliced":
        packed = torch.arange(batch * m * 2 * heads * d, dtype=torch.float32).to(torch.bfloat16)
        packed = packed.view(batch, m, 2 * heads * d)
        q = packed[:, :, : heads * d].view(batch, m, heads, d)
        gate = packed[:, :, heads * d :]
    else:
        q = torch.arange(batch * m * heads * d, dtype=torch.float32).to(torch.bfloat16).view(batch, m, heads, d)
        gate = torch.ones((batch, m, heads * d), dtype=torch.bfloat16)

    k, v = (torch.ones(batch, 2, length, d, dtype=torch.bfloat16).transpose(1, 2) for _ in range(2))
    prefix = torch.full((batch,), max(1, length - m), dtype=torch.int32)
    mask = torch.ones(batch, 1, length, 2, dtype=torch.int32)

    if gated:
        result = unwrap(attn.gated_kvcache_attention)(q, k, v, prefix, new_pos, gate, flash_mask=mask)
    else:
        result = unwrap(attn.prefix_kvcache_attention)(q, k, v, prefix, new_pos, flash_mask=mask)

    eff_keys = max(length, 128)
    chunks = (eff_keys + 127) // 128
    m_tiles = (m + 15) // 16
    assert [name for name, _, _ in launches] == [
        f"attention_kvcache_scan_h{heads}_kv2_d{d}",
        f"attention_kvcache_reduce_h{heads}_kv2_d{d}",
    ]
    scan_tensors, scan_scalars = launches[0][1], launches[0][2]
    red_tensors, red_scalars = launches[1][1], launches[1][2]
    assert scan_scalars[:6] == (batch, m, m_tiles, eff_keys, chunks, -1 if new_pos is None else new_pos)
    assert red_scalars[:5] == (batch, m, m_tiles, chunks, 1 if gated else 0)
    if m % 16 == 0:
        assert scan_tensors[0].data_ptr() == q.data_ptr()
        assert scan_scalars[10] == (1 if q_layout == "bnsd" else 0)
        if gated:
            assert red_tensors[2].data_ptr() == gate.data_ptr()
    if length >= 128:
        assert scan_tensors[2].data_ptr() == k.data_ptr() and scan_tensors[3].data_ptr() == v.data_ptr()
    else:
        assert tuple(scan_tensors[2].shape) == (batch * 2 * 128, d)
        assert int(scan_tensors[4][:, :, length:, 0].abs().max()) == 0
    torch.testing.assert_close(result, q.reshape(batch, m, heads * d), atol=0, rtol=0)
    assert result.is_contiguous()


@pytest.mark.parametrize("mixed_output", [True, False])
def test_cache_attention_fia_fallback_returns_packed_rows(monkeypatch, mixed_output):
    monkeypatch.setattr(attn, "kvcache_layout_ok", lambda *args, **kwargs: False)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False,
                        current_stream=lambda device: SimpleNamespace(npu_stream=0)), raising=False)
    monkeypatch.setattr(cann_attention, "_check_qkv", lambda *args: None)
    launches = []

    def launch_fia(out, workspace, q, k, v, drop_mask, scale, inner_precise, sparse_mode):
        assert drop_mask is not None
        assert (inner_precise, sparse_mode) == ((0, 0) if mixed_output else (2, 0))
        out.copy_(q.transpose(1, 2) if mixed_output else q)
        launches.append(("fia", (q, k, v, out)))

    native = cann_attention.CannAttention.__new__(cann_attention.CannAttention)
    native._lock, native._buffers = Lock(), {}
    native._bnsd_query = lambda *args: 0
    native._bnsd_launch = launch_fia
    native._bsnd_output = (native._bnsd_query, launch_fia) if mixed_output else None
    native._bsnd_pair = None
    monkeypatch.setattr(attn, "native_cache", native.prefix_kvcache_attention)
    monkeypatch.setattr(attn, "native_cache_bnsd", native.prefix_kvcache_attention)
    q = torch.arange(16 * 16 * 128, dtype=torch.float32).to(torch.bfloat16).view(1, 16, 16, 128)
    k, v = (torch.empty(1, 2, 512, 128, dtype=torch.bfloat16).transpose(1, 2) for _ in range(2))
    prefix = torch.tensor([480], dtype=torch.int32)
    mask = torch.zeros(1, 1, 512, 2, dtype=torch.int32)
    result = unwrap(attn.prefix_kvcache_attention)(q, k, v, prefix, 480, flash_mask=mask)
    assert [name for name, _ in launches] == ["fia"]
    query, keys, values, out = launches[0][1]
    torch.testing.assert_close(query.reshape(1, 16, 16, 128), q.transpose(1, 2), atol=0, rtol=0)
    assert keys.data_ptr() == k.data_ptr() and values.data_ptr() == v.data_ptr()
    torch.testing.assert_close(result, q.flatten(2), atol=0, rtol=0)
    assert result.is_contiguous()
    if mixed_output:
        assert result.data_ptr() == out.data_ptr()


def test_causal_attention_routes_bsnd_and_head_major_kv_cost_aware(monkeypatch):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False,
                        current_stream=lambda _device: SimpleNamespace(npu_stream=0)), raising=False)
    monkeypatch.setattr(cann_attention, "_check_qkv", lambda *args: None)
    native = cann_attention.CannAttention.__new__(cann_attention.CannAttention)
    native._lock, native._buffers = Lock(), {}
    q_2d = torch.arange(12 * 2048, dtype=torch.float32).bfloat16().view(12, 2048)
    q_4d = q_2d.view(1, 12, 16, 128)
    seen = {}

    def launch_bsnd(out, _ws, query, keys, values, _mask, _scale, inner_precise, sparse_mode):
        seen.update(route="bsnd", q_ptr=query.data_ptr(), k_ptr=keys.data_ptr(), out_ptr=out.data_ptr())
        assert (inner_precise, sparse_mode) == (0, 0)
        out.copy_(query)

    def launch_bnsd_bsnd(out, _ws, query, keys, _values, _mask, _scale, _ip, _sm):
        seen.update(route="bnsd_bsnd", k_ptr=keys.data_ptr(), out_ptr=out.data_ptr())
        out.copy_(query.transpose(1, 2))

    native._bsnd_pair = (lambda *args: 0, launch_bsnd)
    native._bsnd_output = (lambda *args: 0, launch_bnsd_bsnd)
    kv_bsnd = torch.arange(2 * 12 * 128, dtype=torch.float32).bfloat16().view(1, 12, 2, 128)
    res1 = native.causal_attention(q_4d, kv_bsnd, kv_bsnd)
    assert seen["route"] == "bsnd" and seen["q_ptr"] == q_2d.data_ptr() and res1.data_ptr() == seen["out_ptr"]
    kv_hm = torch.arange(2 * 12 * 128, dtype=torch.float32).bfloat16().view(2, 12, 128)
    res2 = native.causal_attention(q_4d, kv_hm.transpose(0, 1)[None], kv_hm.transpose(0, 1)[None])
    assert seen["route"] == "bnsd_bsnd" and seen["k_ptr"] == kv_hm.data_ptr() and res2.data_ptr() == seen["out_ptr"]


def test_causal_fia_writes_sequence_major_output(monkeypatch):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False,
                        current_stream=lambda device: SimpleNamespace(npu_stream=0)), raising=False)
    monkeypatch.setattr(cann_attention, "_check_qkv", lambda *args: None)
    native = cann_attention.CannAttention.__new__(cann_attention.CannAttention)
    native._lock, native._buffers = Lock(), {}
    q = torch.arange(7 * 16 * 128, dtype=torch.float32).bfloat16().view(1, 7, 16, 128)
    k = q[:, :, :2].contiguous()
    outputs = []

    def launch(out, workspace, query, keys, values, mask, scale, inner_precise, sparse_mode):
        assert query.is_contiguous() and query.shape == (1, 16, 7, 128)
        assert out.is_contiguous() and out.shape == q.shape
        out.copy_(query.transpose(1, 2))
        outputs.append(out)

    native._bsnd_output = (lambda *args: 0, launch)
    result = native.causal_attention(q, k, k)
    assert result is outputs[0]
    torch.testing.assert_close(result, q, rtol=0, atol=0)


def test_admitted_attention_kvcache_launch_failure_propagates(monkeypatch):
    monkeypatch.setattr(akv, "_device_ok", lambda _q: True)
    monkeypatch.setattr(akv, "_WARMED_DEVICES", {None})
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            is_current_stream_capturing=lambda: False,
            current_stream=lambda _device: SimpleNamespace(npu_stream=0),
        ),
        raising=False,
    )

    def fail(*args):
        raise RuntimeError("native execution failed")

    monkeypatch.setattr(_native, "launch_kernel", fail)
    q = torch.zeros(1, 8, 16, 256, dtype=torch.bfloat16).transpose(1, 2)
    cache = torch.zeros(1, 2, 432, 256, dtype=torch.bfloat16).transpose(1, 2)
    gate = torch.zeros(1, 16, 2048, dtype=torch.bfloat16)
    prefix = torch.tensor([416], dtype=torch.int32)
    mask = torch.zeros(1, 1, 432, 2, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="native execution failed"):
        unwrap(attn.gated_kvcache_attention)(q, cache, cache, prefix, 416, gate, flash_mask=mask, scale=256**-0.5)


def test_attention_kvcache_warmup_can_bind_the_c_abi(monkeypatch):
    # Fail immediately on recursive lock acquisition.
    lock = Lock()

    class CheckedLock:
        def __enter__(self):
            assert lock.acquire(blocking=False)

        def __exit__(self, *args):
            lock.release()

    calls = []
    monkeypatch.setattr(akv, "_LOCK", CheckedLock())
    monkeypatch.setattr(akv, "_ENTRIES", {})
    monkeypatch.setattr(akv, "_WARMED_DEVICES", set())
    monkeypatch.setattr(akv, "torch", MagicMock())
    monkeypatch.setattr(_native, "capturing", lambda device: False)
    monkeypatch.setattr(_native, "launch_kernel", lambda *args: False)
    monkeypatch.setattr(_native, "core_library", lambda: object())
    monkeypatch.setattr(_native, "aot_entry", lambda lib, name, pointers, scalars: name)
    monkeypatch.setattr(_native, "launch", lambda entry, tensors, scalars: calls.append(entry))
    device = SimpleNamespace(type="npu", index=0)
    akv._warmup_device(device)
    warmed = calls.copy()
    assert any("_scan_" in name for name in warmed) and any("_reduce_" in name for name in warmed)
    akv._warmup_device(device)
    assert calls == warmed


def test_cold_attention_kvcache_capture_without_warmup_raises(monkeypatch):
    monkeypatch.setattr(akv, "_device_ok", lambda _q: True)
    monkeypatch.setattr(akv, "_WARMED_DEVICES", set())
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            is_current_stream_capturing=lambda: True,
            current_stream=lambda _device: SimpleNamespace(npu_stream=0),
        ),
        raising=False,
    )
    q = torch.zeros(1, 16, 16, 128, dtype=torch.bfloat16)
    cache = torch.zeros(1, 2, 128, 128, dtype=torch.bfloat16).transpose(1, 2)
    prefix = torch.tensor([112], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="before NPU graph capture"):
        akv.attention_kvcache(q, cache, cache, prefix_len=prefix, new_pos=112)


@pytest.mark.parametrize("batch", [1, 2, 4])
def test_gated_attention_fia_fallback_materializes_only_the_final_packed_output(monkeypatch, batch):
    monkeypatch.setattr(attn, "kvcache_layout_ok", lambda *args, **kwargs: False)
    native_query = torch.arange(batch * 8 * 16 * 256, dtype=torch.float32).to(torch.bfloat16).view(batch, 8, 16, 256)
    native_output = torch.linspace(-2, 2, native_query.numel()).to(torch.bfloat16).reshape_as(native_query)
    gate = torch.linspace(-1, 1, batch * 16 * 2048).to(torch.bfloat16).view(batch, 16, 2048)

    def prefix(q, *args, **kwargs):
        assert q.shape == (batch, 16, 8, 256) and q.data_ptr() == native_query.data_ptr()
        assert q.transpose(1, 2).is_contiguous()
        return native_output

    monkeypatch.setattr(attn, "native_cache_bnsd", prefix)
    output = attn.gated_kvcache_attention.__wrapped__(native_query.transpose(1, 2), None, None, None, 0, gate)
    expected = native_output.transpose(1, 2).reshape(batch, 16, 2048) * torch.sigmoid(gate)
    assert output.shape == expected.shape and output.is_contiguous()
    assert torch.equal(output, expected)


def test_gated_pack_preserves_the_existing_launcher_arguments(monkeypatch):
    monkeypatch.setattr(_gated_pack, "_applies", lambda *args: True)
    calls = []
    monkeypatch.setattr(_gated_pack._native, "launch_kernel",
                        lambda name, tensors, scalars: calls.append((name, tensors, scalars)) or True)
    out = torch.empty(4, 8, 16, 256, dtype=torch.bfloat16)
    gate = torch.empty(4, 16, 4096, dtype=torch.bfloat16)[..., :2048]
    packed = _gated_pack.gated_pack(out, gate)
    assert packed.shape == (4, 16, 2048) and packed.is_contiguous()
    assert calls[0][0] == "gated_attn_bnsd_pack_pow2"
    assert calls[0][1] == (packed, out, gate)
    assert calls[0][2] == (131072, 260096, 2048, 16, 256, 4096, 0)


def test_pack_marshalling_error_cannot_restart_the_attention_operator(monkeypatch):
    monkeypatch.setattr(_gated_pack, "_applies", lambda *args: True)

    def fail(*args):
        raise ValueError("invalid native argument")

    monkeypatch.setattr(_gated_pack._native, "launch_kernel", fail)
    with pytest.raises(RuntimeError, match="invalid native argument"):
        _gated_pack.gated_pack(torch.empty(1, 8, 16, 256, dtype=torch.bfloat16),
                               torch.empty(1, 16, 2048, dtype=torch.bfloat16))


def test_cann_convolution_status_cannot_select_a_fallback(monkeypatch):
    monkeypatch.setattr(conv_gemm, "_envelope", lambda *args: True)
    monkeypatch.setattr(conv_gemm, "_weight_rows", lambda weight: weight)
    monkeypatch.setattr(conv_gemm, "_pad", lambda *args: torch.zeros(1))
    monkeypatch.setattr(conv_gemm, "_library", lambda: (lambda *args: 1, lambda: b"CANN call failed"))
    monkeypatch.setattr(_native, "launch_kernel", lambda *args: False)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(
        current_stream=lambda *args: SimpleNamespace(npu_stream=0)), raising=False)
    with pytest.raises(RuntimeError, match="CANN call failed"):
        conv_gemm.conv_mixed_tokenmajor(torch.zeros(1, 1, 6144), torch.zeros(6144, 4))


def test_nested_gdn_postprocessing_preserves_the_launcher_error(monkeypatch):
    def fail(*args):
        raise RuntimeError("qksq launch failed")

    monkeypatch.setattr(square_cast, "qksq", fail)
    with pytest.raises(RuntimeError, match="qksq launch failed"):
        cann_gated_delta_net._square_cast_qksq(torch.zeros(1), 1, 2, 128)
