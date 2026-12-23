"""Split projection layouts over the in-tree Ascend epilogue launchers."""

import weakref

import torch

from xinfer.ops.backends.ascend.bf16 import fp32_accumulator_epilogue, projection_norm_epilogue

_rope_tables = {}


def _expanded_rope(cos, sin):
    """Expand immutable half-width tables once while their owners live."""
    def key(tensor):
        version = None if tensor.is_inference() else tensor._version
        return tensor.device, tensor.data_ptr(), tuple(tensor.shape), tensor.stride(), version

    identity = key(cos), key(sin)
    pair = _rope_tables.get(identity)
    if pair is None:
        pair = torch.cat((cos, cos), dim=-1).contiguous(), torch.cat((sin, sin), dim=-1).contiguous()
        _rope_tables[identity] = pair
        for tensor in (cos, sin):
            owner = tensor if tensor._base is None else tensor._base
            weakref.finalize(owner, _rope_tables.pop, identity, None)
    return pair


def qkv_rope_split(x, weight, bias, cos, sin, num_heads, head_dim, projection):
    """Produce separate Q/K/V planes when a fused vision QKV+RoPE route accepts the call."""
    if head_dim != 64 or cos.dim() != 2:
        return None
    cos2, sin2 = _expanded_rope(cos, sin)
    if x.dim() != 2 or cos2.shape[-1] != head_dim or projection is None:
        return None
    with projection.accumulator(x, weight) as acc:
        packed = projection_norm_epilogue.vision_qkv_rope_packed(acc, bias, cos2, sin2, num_heads, head_dim)
        if packed is not None:
            return packed.unbind(0)
        out = x.new_empty((x.shape[0], 3 * num_heads * head_dim), dtype=torch.bfloat16)
        fused = fp32_accumulator_epilogue.vision_qkv_rope(acc, bias, cos2, sin2, out, num_heads, head_dim)
        if fused is not None:
            return fused.view(x.shape[0], 3, num_heads, head_dim).unbind(1)
    return None


def gemm_split(x, weight, split_size, row_scale, projection):
    """Scale the FP32 GDN projection before rounding and splitting into ``(6144, 2080)``."""
    if (projection is None or x.dim() != 2 or weight.shape != (8224, x.shape[1]) or split_size != 6144
            or row_scale is None or row_scale.device != x.device or row_scale.dtype != torch.float32
            or row_scale.shape != (x.shape[0],) or not row_scale.is_contiguous()):
        return None
    with projection.accumulator(x, weight) as acc:
        return projection_norm_epilogue.zbasplit(acc, row_scale, split_size)
