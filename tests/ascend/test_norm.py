"""Ascend normalization selection and row-private output ownership."""
from types import SimpleNamespace

import pytest
import torch

from xinfer.ops.backends.ascend import _native, core


@pytest.fixture
def stream_api(monkeypatch):
    monkeypatch.setattr(torch, "npu", SimpleNamespace(
        current_stream=lambda device: SimpleNamespace(npu_stream=1)), raising=False)


def test_gated_norm_launches_each_robot_into_its_own_output(monkeypatch, stream_api):
    monkeypatch.setattr(_native, "core_library", lambda: object())
    calls = []
    monkeypatch.setattr(core, "_launch", lambda library, name, tensors, scalars: calls.append((name, tensors)))
    source = torch.ones(4, 16, 1024, dtype=torch.bfloat16)
    output, gate, residual_out = (torch.empty_like(source) for _ in range(3))
    modulation = torch.ones(4, 3072)
    pinned = torch.arange(4, dtype=torch.int32)
    core.gated_residual_adarmsnorm(output, gate, residual_out, source, source, source,
                                  modulation, modulation, pinned)
    assert len(calls) == 4
    for index, (name, tensors) in enumerate(calls):
        assert name == "adarmsnorm_action_gated_bf16_f32_pinned"
        assert tensors[3].data_ptr() == residual_out[index].data_ptr()
        assert tensors[4].data_ptr() == output[index].data_ptr()
        assert tensors[5].data_ptr() == gate[index].data_ptr()
        assert tensors[6].data_ptr() == modulation[index].data_ptr()
        assert tensors[-1].data_ptr() == pinned[index].data_ptr()
        assert tensors[4].shape == (1, 16, 1024)


def test_identity_norm_keeps_inplace_rows_and_shared_scalar_options(monkeypatch, stream_api):
    monkeypatch.setattr(_native, "core_library", lambda: object())
    calls = []
    monkeypatch.setattr(core, "_launch", lambda library, name, tensors, scalars: calls.append((name, tensors)))
    residual, branch = (torch.ones(2, 16, 1024, dtype=torch.bfloat16) for _ in range(2))
    gate, previous = (torch.ones(2, 1, 1024, dtype=torch.bfloat16) for _ in range(2))
    modulation = torch.ones(2, 3072)
    core.double_adarmsnorm_gated_residual_inplace(residual, branch, gate, previous,
                                                modulation, modulation, 1e-6)
    assert len(calls) == 2
    for index, (name, tensors) in enumerate(calls):
        assert name == "adarmsnorm_action_double_bf16_f32"
        assert tensors[0].data_ptr() == tensors[3].data_ptr() == residual[index].data_ptr()
        assert tensors[1].data_ptr() == tensors[4].data_ptr() == branch[index].data_ptr()
        assert tensors[5].data_ptr() == gate[index].data_ptr()


def test_action_norm_checks_gate_layout_and_pinned_operands(monkeypatch):
    from xinfer.ops.backends.ascend.bf16 import norm

    monkeypatch.setattr(norm, "_npu_same_device", lambda first, *rest: all(t.device == first.device for t in rest))
    x = torch.ones(2, 16, 1024, dtype=torch.bfloat16)
    gate = torch.ones(2, 1, 1024, dtype=torch.bfloat16)
    mod = torch.ones(2, 3072)
    counts = torch.tensor([1, 3], dtype=torch.int32)
    accepts = norm._gated_supported
    assert accepts(x, x, gate, mod, 1e-6)
    assert accepts(x, x, x, mod, 1e-6, mod, counts)
    assert not accepts(x, x, x, mod, 1e-6)
    assert not accepts(x, x, gate, mod, 1e-6, mod, counts)
    assert not accepts(x, x, gate.float(), mod, 1e-6)
    assert not accepts(x, x.transpose(1, 2).contiguous().transpose(1, 2), gate, mod, 1e-6)
    assert not accepts(x, x, gate, mod.bfloat16(), 1e-6)
    assert not accepts(x, x, x, mod, 1e-6, mod.bfloat16(), counts)
    assert not accepts(x, x, x, mod, 1e-6, mod, counts.long())
    assert not accepts(x, x, x, mod, 1e-6, mod, counts[:1])
    assert not accepts(x, x, x, mod, 1e-6, None, counts)


def test_ascend_norm_binding_preserves_the_layer_threshold(monkeypatch):
    from xinfer.ops.backends.ascend.bf16 import fused_norm_reduction, norm

    monkeypatch.setattr(fused_norm_reduction, "FROM_LAYER", 8)
    inputs = torch.ones(1, 3, 4), torch.ones(1, 3, 4), torch.zeros(4), 1e-6
    marker = torch.full((1, 3, 4), 7.0)
    monkeypatch.setattr(fused_norm_reduction, "rmsnorm_full", lambda *args: (marker, marker))
    lower = norm.add_zero_centered_rms_norm.bind(layer_index=7)
    upper = norm.add_zero_centered_rms_norm.bind(layer_index=8)
    assert lower is norm.add_zero_centered_rms_norm
    assert upper(*inputs)[0] is marker
    assert torch.equal(lower(*inputs)[0], torch.full((1, 3, 4), 2.0))

    def fail(*args):
        raise RuntimeError("norm launch failed")

    monkeypatch.setattr(fused_norm_reduction, "rmsnorm_full", fail)
    with pytest.raises(RuntimeError, match="norm launch failed"):
        upper(*inputs)
