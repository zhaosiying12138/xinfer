# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""MXFP8 QKV projection with FP32 bias, partial rotate-half RoPE and BF16 Q/K/V split.

The fast path computes the FP32 accumulator without bias (``output_dtype=torch.float32``)
and runs the general runtime-shape AOT kernel ``qkv_rope_split_bf16`` which adds BF16 bias
in FP32, applies RoPE to the first ``2 * rot_half`` channels of Q and K heads and rounds
once to contiguous ``[3, rows, num_heads, head_dim]`` BF16 before returning the three
contiguous views.  Non-NPU inputs, missing kernel entry points or widths beyond the
kernel's UB staging budgets use a PyTorch reference fallback on the same FP32 accumulator.
"""

from __future__ import annotations

import torch

from xinfer.ops.backends.ascend import _aot
from xinfer.ops.backends.ascend.mxfp8 import ops as _mxfp8
from xinfer.ops.reference import mxfp8 as reference_mx
from xinfer.ops.reference.gemm import rope_qk_heads

_MAX_HEAD_DIM = 512  # matches MAX_HEAD_DIM UB row buffer budget in src/mxfp8/qkv_rope_split.py
_MAX_SEC = 4096  # matches MAX_SEC section-width UB budget in src/mxfp8/qkv_rope_split.py


def _can_fuse(x_pair, weight_pair, bias, cos, sin, num_heads, head_dim) -> bool:
    """Fundamental device/layout/UB-capacity contract (no model-shape specialization)."""
    if not (isinstance(x_pair, tuple) and len(x_pair) == 2):
        return False
    if not (isinstance(weight_pair, (tuple, list)) and len(weight_pair) == 2):
        return False
    a_q = x_pair[0]
    if not (isinstance(a_q, torch.Tensor) and a_q.device.type == "npu" and a_q.dim() == 2):
        return False
    if not (isinstance(cos, torch.Tensor) and isinstance(sin, torch.Tensor)):
        return False
    if not (num_heads > 0 and head_dim > 0 and head_dim <= _MAX_HEAD_DIM and num_heads * head_dim <= _MAX_SEC):
        return False
    if not (cos.dim() == 2 and sin.shape == cos.shape and cos.shape[0] == a_q.shape[0]
            and 0 <= 2 * cos.shape[-1] <= head_dim and cos.device == a_q.device and sin.device == a_q.device):
        return False
    if bias is not None and not (isinstance(bias, torch.Tensor) and bias.numel() == 3 * num_heads * head_dim
                                 and bias.device == a_q.device):
        return False
    return True


def _from_accumulator(y, cos, sin, num_heads, head_dim):
    rows = y.shape[0]
    out = rope_qk_heads(y, cos, sin, num_heads, head_dim).to(torch.bfloat16).view(rows, 3, num_heads, head_dim)
    return tuple(t.contiguous() for t in out.unbind(1))


def qkv_rope_split(x_pair, weight_pair, bias, cos, sin, num_heads, head_dim):
    """Compute MXFP8 QKV + bias + partial rotate-half RoPE; return contiguous BF16 ``(q, k, v)``.

    Each returned tensor has shape ``(rows, num_heads, head_dim)`` where ``rows = x_pair[0].shape[0]``.
    Always returns a 3-tuple (never ``None``).  Safe to capture in NPUGraph after warmup.
    """
    num_heads, head_dim = int(num_heads), int(head_dim)
    a_q, a_scales = x_pair
    rows = a_q.shape[0]
    if rows == 0:
        return tuple(torch.empty((0, num_heads, head_dim), dtype=torch.bfloat16, device=a_q.device) for _ in range(3))

    can_fuse = _can_fuse(x_pair, weight_pair, bias, cos, sin, num_heads, head_dim)
    if can_fuse:
        a_qc = a_q.contiguous()
        a_mx = _mxfp8._unpack_swizzle(a_scales, rows, a_q.shape[1])
        y = _mxfp8._mx_matmul(a_qc, a_mx, weight_pair[0], weight_pair[1], None, output_dtype=torch.float32)
        packed = torch.empty((3, rows, num_heads, head_dim), dtype=torch.bfloat16, device=y.device)
        if bias is not None:
            bias_bf = bias.to(torch.bfloat16).contiguous()
            has_bias = 1
        else:
            bias_bf = packed  # dummy BF16 pointer; kernel never reads bh when has_bias == 0
            has_bias = 0
        cos32 = cos.float().contiguous()
        sin32 = sin.float().contiguous()
        rot_half = cos.shape[-1]
        if _aot.launch(
            "qkv_rope_split_bf16",
            (packed.view(-1), y.view(-1), bias_bf.view(-1), cos32.view(-1), sin32.view(-1)),
            (rows, num_heads, head_dim, rot_half, has_bias),
        ):
            return packed.unbind(0)
        # Kernel entry disappeared after warmup-less dispatch: reuse y without recomputing matmul.
        y_bias = y if bias is None else y + bias.float().reshape(1, -1)
        return _from_accumulator(y_bias, cos, sin, num_heads, head_dim)

    # Non-NPU platforms (e.g. CPU reference execution of an MXFP8-quantized model) use pure PyTorch ops
    # only; _mx_matmul is the Ascend CANN path and must never run on non-NPU tensors.
    if a_q.device.type != "npu":
        y = reference_mx.dequantize(a_q, a_scales) @ reference_mx.dequantize(*weight_pair).t()
        if bias is not None:
            y = y + bias.float()
        return _from_accumulator(y, cos, sin, num_heads, head_dim)

    # NPU fallback when the fused kernel is outside its UB budgets or unavailable.
    y = _mxfp8._mx_matmul(
        a_q.contiguous(),
        _mxfp8._unpack_swizzle(a_scales, rows, a_q.shape[1]),
        *weight_pair,
        bias,
        output_dtype=torch.float32,
    )
    return _from_accumulator(y, cos, sin, num_heads, head_dim)
