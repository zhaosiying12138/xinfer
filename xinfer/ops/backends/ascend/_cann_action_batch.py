"""Batched 3-D ``[B, M, K]`` action QKV projection dispatch for Ascend ``CannAction``.

Combines the Cube FP32 QKV projection across all ``B`` requests in a batch before
applying the fused 2B ``gemm_qkv_2b_norm_gate_cache_bnsdq`` vector epilogue per request
(or falling back cleanly to per-item ``CannAction.qkv_norm_rope_kvcache``).
"""

from __future__ import annotations

import ctypes

import torch

from xinfer.ops.backends.ascend import _native


def dispatch_qkv_norm_rope_kvcache_batch(
    owner,
    finish_pair_fn,
    check_tensor_fn,
    x_batch: torch.Tensor,
    weight: torch.Tensor,
    q_weight: torch.Tensor | None,
    k_weight: torch.Tensor | None,
    cos_batch: torch.Tensor,
    sin_batch: torch.Tensor,
    k_caches: torch.Tensor,
    v_caches: torch.Tensor,
    start: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
):
    """Execute 3-D ``[B, M, K]`` batched QKV + norm/RoPE/KV-cache append on Ascend."""
    batched = _try_fused_2b_batch(
        owner,
        finish_pair_fn,
        check_tensor_fn,
        x_batch,
        weight,
        q_weight,
        k_weight,
        cos_batch,
        sin_batch,
        k_caches,
        v_caches,
        start,
        num_heads,
        num_kv_heads,
        head_dim,
        eps,
    )
    if batched is not None:
        return batched
    items = [
        owner.qkv_norm_rope_kvcache(
            x_batch[bi],
            weight,
            q_weight,
            k_weight,
            cos_batch[bi],
            sin_batch[bi],
            k_caches[bi],
            v_caches[bi],
            start,
            num_heads,
            num_kv_heads,
            head_dim,
            eps,
        )
        for bi in range(x_batch.shape[0])
    ]
    if isinstance(items[0], tuple):
        return torch.cat([it[0] for it in items], 0), torch.cat([it[1] for it in items], 0)
    return torch.stack(items, 0)


def _try_fused_2b_batch(
    owner,
    finish_pair_fn,
    check_tensor_fn,
    x_batch: torch.Tensor,
    weight: torch.Tensor,
    q_weight: torch.Tensor | None,
    k_weight: torch.Tensor | None,
    cos_batch: torch.Tensor,
    sin_batch: torch.Tensor,
    k_caches: torch.Tensor,
    v_caches: torch.Tensor,
    start: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
):
    finish = finish_pair_fn()
    if finish is None or x_batch.ndim != 3 or x_batch.dtype != torch.bfloat16 or not x_batch.is_contiguous():
        return None
    b, m, k = x_batch.shape
    n = weight.shape[0]
    if (
        b < 2
        or (m, n, k, num_heads, num_kv_heads, head_dim) != (16, 5120, 1024, 8, 2, 256)
        or float(eps) != 1e-6
        or weight.device != x_batch.device
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or q_weight is None
        or k_weight is None
        or tuple(q_weight.shape) != (head_dim,)
        or tuple(k_weight.shape) != (head_dim,)
        or q_weight.device != x_batch.device
        or k_weight.device != x_batch.device
        or not q_weight.is_contiguous()
        or not k_weight.is_contiguous()
        or cos_batch.shape != (b, m, 32)
        or sin_batch.shape != (b, m, 32)
        or cos_batch.dtype != torch.float32
        or sin_batch.dtype != torch.float32
        or not cos_batch.is_contiguous()
        or not sin_batch.is_contiguous()
        or k_caches.shape[0] != b
        or v_caches.shape != k_caches.shape
        or k_caches.shape[1] != num_kv_heads
        or k_caches.shape[3] != head_dim
        or k_caches.dtype != torch.bfloat16
        or v_caches.dtype != torch.bfloat16
        or not k_caches.is_contiguous()
        or not v_caches.is_contiguous()
    ):
        return None
    if torch.npu.is_current_stream_capturing() and not owner._qkv_2b_cache_warmed:
        raise RuntimeError("warm up the fused 2B QKV tail on this stream before graph capture")
    q_bnsd = x_batch.new_empty((b, num_heads, m, head_dim), dtype=torch.bfloat16)
    gate = x_batch.new_empty((b, m, num_heads * head_dim), dtype=torch.bfloat16)
    q_factor = owner._one_plus(q_weight)
    k_factor = owner._one_plus(k_weight)
    rows_len = k_caches.shape[2]
    start_i = int(start)
    call, get_error = finish
    stream = ctypes.c_void_p(torch.npu.current_stream(x_batch.device).npu_stream)
    with owner._accumulator(x_batch.reshape(b * m, k), weight) as y_all:
        check_tensor_fn(y_all, "accumulator result", x_batch.device, (b * m, n), (torch.float32,))
        for bi in range(b):
            yb = y_all[bi * m : (bi + 1) * m]
            qb, gb = q_bnsd[bi : bi + 1], gate[bi : bi + 1]
            kb, vb = k_caches[bi], v_caches[bi]
            cb, sb = cos_batch[bi], sin_batch[bi]
            if not _native.launch_kernel(
                "gemm_qkv_2b_norm_gate_cache_bnsdq",
                (qb, gb, kb, vb, yb, q_factor, k_factor, cb, sb),
                (m, rows_len, start_i),
            ):
                rc = call(
                    ctypes.c_void_p(qb.data_ptr()),
                    ctypes.c_void_p(gb.data_ptr()),
                    ctypes.c_void_p(kb.data_ptr()),
                    ctypes.c_void_p(vb.data_ptr()),
                    ctypes.c_void_p(yb.data_ptr()),
                    ctypes.c_void_p(q_factor.data_ptr()),
                    ctypes.c_void_p(k_factor.data_ptr()),
                    ctypes.c_void_p(cb.data_ptr()),
                    ctypes.c_void_p(sb.data_ptr()),
                    m,
                    rows_len,
                    start_i,
                    stream,
                )
                if rc != 0:
                    message = get_error()
                    text = message.decode("utf-8", "replace") if message else "unknown failure"
                    raise RuntimeError(f"gemm_qkv_2b_norm_gate_cache_bnsdq: {text}")
        owner._qkv_2b_cache_warmed = True
    return q_bnsd, gate
