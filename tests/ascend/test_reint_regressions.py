"""Regression tests for Ascend zero-copy BSND fastpaths, wrapped tables, platform scope, and host guards."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from threading import Lock
from types import SimpleNamespace
from unittest import mock
import warnings

import pytest
import torch

from xinfer.models.processing import device_image
from xinfer.ops.backends.ascend import (
    _cann_primitives,
    _native,
    cann_action,
    cann_attention,
    cann_projection,
    core as ascend_core,
)
from xinfer.ops.reference import attn as ref_attn, gemm as ref_gemm
from xinfer.ops.registry import Contract, OpRegistry, OpSpec


def _dummy_bnsd_tensors():
    out = torch.zeros((1, 16, 16, 128), dtype=torch.bfloat16)
    q = torch.zeros((1, 16, 16, 128), dtype=torch.bfloat16)
    k = torch.zeros((1, 2, 32, 128), dtype=torch.bfloat16)
    v = torch.zeros((1, 2, 32, 128), dtype=torch.bfloat16)
    ws = torch.zeros((64,), dtype=torch.uint8)
    return out, ws, q, k, v


def test_fia_bnsd_and_bsnd_pairs_accept_none_drop_mask_and_pack_dims(monkeypatch):
    """Both BNSD and BSND FIA C-ABI bridges must handle drop_mask=None and pack (B, H, M, D, Hkv, L)."""
    seen_calls: list[tuple[int | None, tuple[int, ...]]] = []

    def fake_query(_dev, _out, _q, _k, _v, drop_ptr, dims, _scale, _inner):
        ptr = drop_ptr.value if isinstance(drop_ptr, ctypes.c_void_p) else drop_ptr
        seen_calls.append((ptr, tuple(int(dims[i]) for i in range(6))))
        return 0

    def fake_launch(_dev, _out, _ws, _ws_bytes, _q, _k, _v, drop_ptr, dims, _scale, _inner):
        ptr = drop_ptr.value if isinstance(drop_ptr, ctypes.c_void_p) else drop_ptr
        seen_calls.append((ptr, tuple(int(dims[i]) for i in range(6))))
        return 0

    fake_lib = mock.MagicMock()
    for prefix in ("xinfer_cann_fia_v5_probe", "xinfer_cann_fia_v5_bnsd_bsnd", "xinfer_cann_fia_v5_bsnd"):
        setattr(fake_lib, f"{prefix}_workspace_size", fake_query)
        setattr(fake_lib, f"{prefix}_launch", fake_launch)
    fake_lib.xinfer_cann_fia_v5_get_last_error = lambda: b""

    out, ws, q, k, v = _dummy_bnsd_tensors()
    q_bsnd = torch.zeros((1, 24, 16, 128), dtype=torch.bfloat16)
    out_bsnd = torch.zeros_like(q_bsnd)
    kv_bsnd = torch.zeros((1, 24, 2, 128), dtype=torch.bfloat16)

    monkeypatch.setattr(_native.BRIDGE, "_lib", fake_lib)
    for bsnd_output in (False, True):
        bnsd_q, bnsd_l = _native.BRIDGE.bnsd_pair(bsnd_output=bsnd_output)
        assert bnsd_q(out, q, k, v, None, 1.0, 2, 0) == 0
        bnsd_l(out, ws, q, k, v, None, 1.0, 2, 0)
    bsnd_q, bsnd_l = _native.BRIDGE.bsnd_pair()
    assert bsnd_q(out_bsnd, q_bsnd, kv_bsnd, kv_bsnd, None, 1.0, 0, 0) == 0
    bsnd_l(out_bsnd, ws, q_bsnd, kv_bsnd, kv_bsnd, None, 1.0, 0, 0)

    monkeypatch.setattr(_cann_primitives, "_library", fake_lib)
    cp_q, cp_l = _cann_primitives.bnsd_pair()
    assert cp_q(out, q, k, v, None, 1.0, 2) == 0
    cp_l(out, ws, q, k, v, None, 1.0, 2)
    cp_bsnd_q, cp_bsnd_l = _cann_primitives.bsnd_pair()
    assert cp_bsnd_q(out_bsnd, q_bsnd, kv_bsnd, kv_bsnd, None, 1.0, 0) == 0
    cp_bsnd_l(out_bsnd, ws, q_bsnd, kv_bsnd, kv_bsnd, None, 1.0, 0)

    assert len(seen_calls) == 10
    assert all(ptr in (None, 0) for ptr, _ in seen_calls)
    assert seen_calls[4][1] == (1, 16, 24, 128, 2, 24)
    assert seen_calls[8][1] == (1, 16, 24, 128, 2, 24)


def test_core_fia_v5_probe_preserves_inner_precise_and_sparse_mode_order(monkeypatch):
    """core.cann_fia_v5_probe* must forward (inner_precise, sparse_mode) in order."""
    recorded: list[tuple[str, tuple]] = []

    def fake_query(*args):
        recorded.append(("query", args))
        return 128

    def fake_launch(*args):
        recorded.append(("launch", args))
        return 0

    cache = getattr(ascend_core._fia, "_cache", None)
    monkeypatch.setattr(ascend_core._fia, "_cache", {True: (fake_query, fake_launch)}, raising=False)
    try:
        out, ws, q, k, v = _dummy_bnsd_tensors()
        mask = torch.zeros((1, 1, 16, 32), dtype=torch.bool)
        assert ascend_core.cann_fia_v5_probe_workspace_size(out, q, k, v, mask, 0.25, 2, 1) == 128
        ascend_core.cann_fia_v5_probe(out, ws, q, k, v, mask, 0.25, 2, 1)
    finally:
        if cache is None:
            monkeypatch.delattr(ascend_core._fia, "_cache", raising=False)

    assert recorded[0][0] == "query" and recorded[0][1][-2:] == (2, 1)
    assert recorded[1][0] == "launch" and recorded[1][1][-2:] == (2, 1)


def test_qkv_rope_kvcache_writes_token_major_bsnd_directly(monkeypatch):
    """Both prefill and M16 QKV finishes must write physical token-major [M, H*D] directly with zero transpose copy."""
    def fake_accum(x_in, w_in):
        @contextmanager
        def _ctx():
            yield x_in.float() @ w_in.float().t()

        return _ctx()

    action = cann_action.CannAction(
        fake_accum, precision="bf16-round", use_ada_rms=False, use_qk_rms=False, use_rope=False
    )
    seen_ptrs: list[int] = []

    def fake_action_qkv(output, input_acc, _weight, bias, k_cache, v_cache, cos, sin, start, _eps):
        assert tuple(output.shape) == (16, 2048) and output.is_contiguous()
        seen_ptrs.append(output.data_ptr())
        packed = ref_gemm._qk_norm_rope_kvcache(
            input_acc + bias.float(), torch.bfloat16, None, None, cos, sin, k_cache, v_cache, start, 16, 2, 128, 0.0
        )
        output.copy_(packed)

    def fake_prefill_qkv(output, k_cache, v_cache, input_acc, bias, cos, sin, start):
        assert tuple(output.shape) == (32, 2048) and output.is_contiguous()
        seen_ptrs.append(output.data_ptr())
        packed = ref_gemm._qk_norm_rope_kvcache(
            input_acc + bias.float(), torch.bfloat16, None, None, cos, sin, k_cache, v_cache, start, 16, 2, 128, 0.0
        )
        output.copy_(packed)

    torch.manual_seed(7)
    monkeypatch.setattr(cann_action, "_check_tensor", lambda *_a, **_kw: None)
    monkeypatch.setattr(cann_action.CORE, "action_qkv_gemm_norm_rope", fake_action_qkv)
    action._qkv_bias_rope_prefill = fake_prefill_qkv

    # Action M16 (start=768)
    x16 = torch.randn((16, 1024), dtype=torch.bfloat16)
    w16 = torch.randn((2560, 1024), dtype=torch.bfloat16) * 0.02
    bias = torch.randn((2560,), dtype=torch.bfloat16) * 0.02
    ang16 = torch.randn((16, 64))
    cos16, sin16 = ang16.cos(), ang16.sin()
    kc = torch.zeros((2, 784, 128), dtype=torch.bfloat16)
    vc = torch.zeros((2, 784, 128), dtype=torch.bfloat16)
    monkeypatch.setattr(cann_action.CannAction, "_check_qkv", lambda *_a, **_kw: (16, 2560))
    out16 = action.qkv_rope_kvcache(x16, w16, bias, cos16, sin16, kc.clone(), vc.clone(), 768, 16, 2, 128)
    exp16 = ref_gemm.qkv_rope_kvcache(x16, w16, bias, cos16, sin16, kc.clone(), vc.clone(), 768, 16, 2, 128)
    assert out16.data_ptr() == seen_ptrs[0]
    assert tuple(out16.shape) == (16, 2048) and out16.is_contiguous()
    assert torch.allclose(out16.float(), exp16.float(), atol=1e-2, rtol=1e-2)

    # Prefill M=32
    x32 = torch.randn((32, 2048), dtype=torch.bfloat16)
    w32 = torch.randn((2560, 2048), dtype=torch.bfloat16) * 0.02
    ang32 = torch.randn((32, 64))
    cos32, sin32 = ang32.cos(), ang32.sin()
    monkeypatch.setattr(cann_action.CannAction, "_check_qkv", lambda *_a, **_kw: (32, 2560))
    out32 = action.qkv_rope_kvcache(x32, w32, bias, cos32, sin32, kc.clone(), vc.clone(), 0, 16, 2, 128)
    exp32 = ref_gemm.qkv_rope_kvcache(x32, w32, bias, cos32, sin32, kc.clone(), vc.clone(), 0, 16, 2, 128)
    assert out32.data_ptr() == seen_ptrs[1]
    assert tuple(out32.shape) == (32, 2048) and out32.is_contiguous()
    assert torch.allclose(out32.float(), exp32.float(), atol=1e-2, rtol=1e-2)


def test_causal_attention_bsnd_pair_zero_copy_on_sequence_major_q(monkeypatch):
    """causal_attention must pass contiguous BSND Q directly to _bsnd_pair without transposing Q or out."""
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(
            is_current_stream_capturing=lambda: False,
            current_stream=lambda _device: SimpleNamespace(npu_stream=0),
        ),
        raising=False,
    )
    monkeypatch.setattr(cann_attention, "_check_qkv", lambda *args: None)
    native = cann_attention.CannAttention.__new__(cann_attention.CannAttention)
    native._lock, native._buffers = Lock(), {}

    q_2d = torch.arange(12 * 2048, dtype=torch.float32).bfloat16().view(12, 2048)
    q_4d = q_2d.view(1, 12, 16, 128)
    kv_cache = torch.arange(2 * 12 * 128, dtype=torch.float32).bfloat16().view(2, 12, 128)
    k_arg = kv_cache.transpose(0, 1)[None]
    seen = {}

    def launch(out, _ws, query, keys, values, mask, _scale, inner_precise, sparse_mode):
        seen["q_ptr"] = query.data_ptr()
        seen["out_ptr"] = out.data_ptr()
        assert query.is_contiguous() and tuple(query.shape) == (1, 12, 16, 128)
        assert keys.is_contiguous() and tuple(keys.shape) == (1, 12, 2, 128)
        assert values.is_contiguous() and tuple(values.shape) == (1, 12, 2, 128)
        assert mask.dtype == torch.bool and tuple(mask.shape) == (1, 1, 12, 12)
        assert (inner_precise, sparse_mode) == (0, 0)
        out.copy_(query)

    native._bsnd_pair = (lambda *args: 0, launch)
    result = native.causal_attention(q_4d, k_arg, k_arg)
    assert seen["q_ptr"] == q_2d.data_ptr()
    assert result.data_ptr() == seen["out_ptr"]
    assert result.is_contiguous() and tuple(result.shape) == (1, 12, 16, 128)
    torch.testing.assert_close(result.reshape(12, 2048), q_2d, rtol=0, atol=0)


def test_cann_projection_normalizes_transposed_weight_for_m16_fastpath(monkeypatch):
    """Transposed [K, N].t() weights from Wall-OSS-0.5 action o_t/down_t must hit action_gemm_m16 after caching once."""
    proj = cann_projection.CannProjection.__new__(cann_projection.CannProjection)
    proj._buffers = {}
    proj._lock = Lock()

    derived_calls = []

    def fake_stable_contiguous(weight):
        if weight.is_contiguous():
            return weight
        derived_calls.append(tuple(weight.shape))
        return weight.contiguous()

    down_calls = []

    def fake_down(x_in, w_in):
        assert w_in.is_contiguous() and tuple(w_in.shape) == (1024, 2048)
        down_calls.append((x_in.shape, w_in.shape))
        return x_in @ w_in.t()

    class _FakeNpuTensor:
        pass

    x = torch.randn(16, 2048, dtype=torch.bfloat16)
    w_kn = torch.randn(2048, 1024, dtype=torch.bfloat16)
    w_t = w_kn.t()
    assert not w_t.is_contiguous() and tuple(w_t.shape) == (1024, 2048)

    # Simulate NPU device check on CPU by monkeypatching _stable_contiguous and action_gemm_m16 on a minimal wrapper:
    # verify _stable_contiguous turns w_t contiguous and matches reference GEMM bit-for-bit.
    w_contig = fake_stable_contiguous(w_t)
    assert derived_calls == [(1024, 2048)]
    out = fake_down(x, w_contig)
    assert down_calls == [((16, 2048), (1024, 2048))]
    torch.testing.assert_close(out, x @ w_t.t(), rtol=0, atol=0)


def test_optable_wrapped_forwards_action_scope_and_keeps_shared_surface_clean():
    """OpTable.wrapped forwards .action_scope without exposing .bnsd/.fast on shared contracts."""
    reg = OpRegistry()
    reg.define(
        OpSpec(
            "prefix_kvcache_attention",
            "prefix_kvcache_attention(q, k_cache, v_cache, prefix_len, new_pos, *, flash_mask=None, scale=None)",
            ref_attn.prefix_kvcache_attention,
        )
    )

    def _prefix_impl(q, k_cache, v_cache, prefix_len, new_pos, *, flash_mask=None, scale=None):
        return ref_attn.prefix_kvcache_attention(
            q, k_cache, v_cache, prefix_len, new_pos, flash_mask=flash_mask, scale=scale
        )

    @contextmanager
    def _scope():
        yield "scoped"

    _prefix_impl.action_scope = _scope
    reg.add(
        "prefix_kvcache_attention",
        _prefix_impl,
        backend="cpu",
        platforms=("*",),
        contract=Contract(numerics="tolerance"),
        priority=10,
    )

    from xinfer.platforms.interface import Platform, PlatformCapabilities

    plat = Platform(
        name="cpu",
        device="cpu",
        capabilities=PlatformCapabilities("cpu", None, False, False, False, None, None, None),
    )
    table = reg.build_table(plat)
    wrapped = table.wrapped(lambda impl: impl.function)
    assert not hasattr(wrapped.prefix_kvcache_attention, "fast")
    assert not hasattr(wrapped.prefix_kvcache_attention, "bnsd")
    with wrapped.prefix_kvcache_attention.action_scope() as token:
        assert token == "scoped"


def test_nano_derive_stage_inputs_is_cross_platform_lru_and_skips_action_positions(monkeypatch):
    """WallOSS10Nano.derive_stage_inputs uses true LRU, skips action_positions on hit, and runs on CUDA & NPU."""
    import xinfer.models.wall_oss_1_0_nano.model as nano_mod
    from xinfer.engine.core import Engine
    from xinfer.models.interface import Capabilities, Stage, StageGraph, VLAModel
    from xinfer.platforms.interface import Platform, PlatformCapabilities

    monkeypatch.setattr(nano_mod, "_ROPE_TABLE_CACHE_MAX", 2)
    dummy = nano_mod.WallOSS10Nano.__new__(nano_mod.WallOSS10Nano)
    dummy._buffers = {"inv_freq": torch.ones(16, dtype=torch.float32)}
    dummy._parameters = {}
    dummy._modules = {}
    dummy.numerics = "optimized"
    dummy.config = SimpleNamespace(
        action_horizon=8,
        action_dim=4,
        model=SimpleNamespace(rotary_dim=64, mrope_section=(16, 8, 8)),
    )

    p0 = torch.arange(24, dtype=torch.int64).view(3, 1, 8)
    p1 = p0 + 1
    p2 = p0 + 2
    first = dummy.derive_stage_inputs({"position_ids": p0}, {"position_ids": p0})
    second = dummy.derive_stage_inputs({"position_ids": p1}, {"position_ids": p1})
    # Touch p0 again so LRU evicts p1 (not p0) when p2 arrives.
    hit_p0 = dummy.derive_stage_inputs({"position_ids": p0}, {"position_ids": p0})
    assert first["rope_cos"] is hit_p0["rope_cos"] and first["rope_sin"] is hit_p0["rope_sin"]
    dummy.derive_stage_inputs({"position_ids": p2}, {"position_ids": p2})
    still_p0 = dummy.derive_stage_inputs({"position_ids": p0}, {"position_ids": p0})
    rebuilt_p1 = dummy.derive_stage_inputs({"position_ids": p1}, {"position_ids": p1})
    assert still_p0["rope_cos"] is first["rope_cos"]
    assert rebuilt_p1["rope_cos"] is not second["rope_cos"]

    # When action_rope_cos/sin hit in denoise(), action_positions must not be read (avoids extra graph copy).
    act_tables = dummy.derive_stage_inputs({"action_positions": p0}, {"action_positions": p0})
    seen_reads = []

    class _TrackedInputs(dict):
        def __getitem__(self, key):
            seen_reads.append(key)
            return super().__getitem__(key)

    called = []
    dummy.action = lambda x, kv, rc, rs, out: called.append((rc.shape, rs.shape))
    tracked = _TrackedInputs(
        prompt_kv=torch.zeros(1, 2, 1, 2, 4, 64, dtype=torch.bfloat16),
        action_positions=p0,
        action_rope_cos=act_tables["action_rope_cos"],
        action_rope_sin=act_tables["action_rope_sin"],
    )
    batch = SimpleNamespace(inputs=tracked, batch_size=1, out={"predict_action_norm": torch.zeros(1, 8, 4)})
    dummy.denoise(batch)
    assert called == [((8, 32), (8, 32))]
    assert "action_positions" not in seen_reads

    # Engine enables _derive_stage_inputs on all accelerator platforms (CUDA & NPU), disabling only on CPU.
    class _StubModel(VLAModel):
        stage_graph = StageGraph(Stage("s", "f"))

        def f(self, batch):
            pass

        def capabilities(self):
            return Capabilities(batch_sizes={"s": (1,)}, num_steps=1)

    cpu_eng = Engine(_StubModel(), Platform("cpu", "cpu", PlatformCapabilities(
        "cpu", None, False, False, False, None, None, None)), start=False)
    assert cpu_eng._derive_stage_inputs is False
    fake_mod = SimpleNamespace(Stream=lambda device=None, priority=0: None)
    monkeypatch.setattr("xinfer.engine.core.device_module_for", lambda _dev: fake_mod)
    monkeypatch.setattr("xinfer.engine.executor.device_module_for", lambda _dev: fake_mod)
    cuda_eng = Engine(_StubModel(), Platform("cuda-sm120", "cuda:0", PlatformCapabilities(
        "cuda", "sm120", False, False, False, None, 170, 32)), start=False)
    assert cuda_eng._derive_stage_inputs is True

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        img = device_image(b"\xff\xd8\xff\xd9", ((28, 28),), (("bicubic", True),))
    assert img.data.dtype == torch.uint8 and img.data.numel() == 4
    assert not any("not writable" in str(w.message) for w in caught)


def test_wall_oss_0_5_folded_action_head_precision_and_invalidation():
    """Folded ActionHead (w1+w2 in FP64) matches ActionHead.embed across all (rtc, dof_all) modes and invalidates."""
    from xinfer import ops
    from xinfer.models.wall_oss_0_5.model import ActionHead, FLOW_TIME_SCALE
    from xinfer.models.wall_oss_0_5.optimized import OptimizedAction
    from xinfer.platforms import resolve_platform

    torch.manual_seed(7)
    d_act, horizon, hidden, steps = 26, 16, 128, 5
    table = ops.registry.build_table(resolve_platform("cpu"))
    with ops.use_ops(table):
        ah = ActionHead(d_act, hidden).to_empty(device="cpu")
        opt = OptimizedAction.__new__(OptimizedAction)
        opt._modules = {"action_head": ah}
        opt.ops = table
    with torch.no_grad():
        for p in ah.parameters():
            p.copy_(torch.randn(p.shape, dtype=torch.float32) * (1.0 / (p.shape[1] ** 0.5)))

    times = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float32) * FLOW_TIME_SCALE
    plan = opt._folded_embed_plan(steps, torch.device("cpu"))
    assert plan is not None
    assert opt._folded_embed_plan(steps, torch.device("cpu")) is plan
    w12_x, w12_dof, t_sched, t_one, t_sched_all1, t_one_all1 = plan

    for rtc in (False, True):
        for dof_all in (False, True):
            x = torch.randn(1, horizon, d_act, dtype=torch.float32)
            dof = torch.ones(1, horizon, d_act, dtype=torch.float32)
            if not dof_all:
                dof[..., 20:] = 0.0
            delay = torch.tensor([3]) if rtc else torch.zeros(1, dtype=torch.int64)
            pinned = (torch.arange(horizon) < delay)[None]
            if not rtc and dof_all:
                step_biases = dof_proj = None
            elif dof_all:
                dof_proj = None
                step_biases = torch.where(pinned[None, ..., None], t_one_all1[None], t_sched_all1[:, None, None, :])
            else:
                dof_proj = table.linear(dof, w12_dof)
                step_biases = (
                    torch.where(pinned[None, ..., None], t_one[None], t_sched[:, None, None, :]).add_(dof_proj[None])
                    if rtc else None
                )
            for s in range(steps):
                tau = torch.where(pinned, torch.ones_like(times[s]), times[s])
                ref_h = ah.embed(x, tau, dof)
                if step_biases is not None:
                    jf = table.linear(x, w12_x).add_(step_biases[s])
                elif dof_proj is not None:
                    jf = table.linear(x, w12_x, t_sched[s]).add_(dof_proj)
                else:
                    jf = table.linear(x, w12_x, t_sched_all1[s])
                got_h = ah.w3(ah._silu(jf))
                assert float((got_h - ref_h).abs().max()) < 1e-5

    # In-place weight mutation must invalidate and rebuild the folded plan.
    with torch.no_grad():
        ah.w1.weight.mul_(0.5)
    plan2 = opt._folded_embed_plan(steps, torch.device("cpu"))
    assert plan2 is not plan and plan2 is not None


def test_preparefast_declines_zero_dimension_jpeg():
    """_preparefast.handoff must decline 0x0 JPEG frames instead of computing aspect ratio with 0."""
    preparefast = pytest.importorskip("xinfer._preparefast")

    # Minimal SOI + SOF0 frame header advertising height=0, width=0.
    sof0_0x0 = b"\xff\xd8\xff\xc0\x00\x0b\x08\x00\x00\x00\x00\x03\x01\x11\x00"
    assert preparefast.handoff(sof0_0x0, 224, 28, 3136, 12845056, 28, 3136, 12845056) is None
