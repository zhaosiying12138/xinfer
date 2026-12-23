"""Attention and gated DeltaNet operators on Ascend.

| Operator | Implementation |
|---|---|
| ``varlen_attention``, ``segment_attention`` | Variable-length attention on packed tokens |
| ``causal_attention``, ``prefix_kvcache_attention`` | CANN FIA or ``attention_kvcache`` over causal/cached tokens |
| ``gated_causal_attention``, ``gated_kvcache_attention`` | Causal or ``attention_kvcache`` attention with output gate |
| ``gated_delta_net`` | ``CannGatedDeltaNet`` |

Unsupported layouts use the graph-safe Ascend Torch composition.
"""

import math
from numbers import Integral

import torch

from xinfer.ops.backends.ascend import _native
from xinfer.ops.backends.ascend.bf16 import _torch_attn
from xinfer.ops.backends.ascend.bf16._gated_pack import gated_pack
from xinfer.ops.backends.ascend._support import (
    PLATFORMS,
    PRIORITY,
    VERSION,
    bridge,
    call_key,
    canonical,
    has_functions,
    partial,
    xc,
)
from xinfer.ops.backends.ascend.bf16.attention_kvcache import (
    attention_kvcache,
    attention_kvcache_takes,
    kvcache_layout_ok,
)
from xinfer.ops.reference import attn as reference
from xinfer.ops.registry import register

__all__ = [
    "attention_kvcache",
    "attention_kvcache_takes",
    "causal_attention",
    "gated_causal_attention",
    "gated_delta_net",
    "gated_kvcache_attention",
    "prefix_kvcache_attention",
    "segment_attention",
    "varlen_attention",
]

_CACHE_HEADS = ((8, 1, 256), (8, 2, 256), (16, 2, 128))


def _cache_supported(q, k, v, prefix, new_pos, mask, scale):
    if (q.device.type != "npu" or q.ndim != 4 or k.ndim != 4 or v.shape != k.shape
            or not all(t.dtype == torch.bfloat16 and t.device == q.device and t.stride(-1) == 1
                       for t in (q, k, v))):
        return False
    b, m, h, d = q.shape
    length, kv = k.shape[1:3]
    if (h, kv, d) not in _CACHE_HEADS or k.shape[0] != b or k.shape[-1] != d or not b or not m:
        return False
    if (not isinstance(new_pos, Integral) or isinstance(new_pos, bool)
            or not (0 <= new_pos <= length - m and (scale is None or (math.isfinite(scale) and scale > 0)))):
        return False
    if prefix.dtype != torch.int32 or prefix.shape != (b,) or prefix.device != q.device or not prefix.is_contiguous():
        return False
    return mask is None or (mask.shape == (b, 1, length, 2) and mask.dtype == torch.int32
                            and mask.device == q.device and mask.is_contiguous() and mask.data_ptr() % 8 == 0)


def _attention():
    factory = getattr(bridge("cann_attention"), "CannAttention", None)
    return factory() if callable(factory) else None


def _route(attention, name, launch, query, symbols):
    bound = (getattr(attention, launch, None), getattr(attention, query, None))
    capable = all(callable(fn) for fn in bound) if any(callable(fn) for fn in bound) else has_functions(*symbols)
    function = getattr(attention, name, None)
    return function if capable and callable(function) else None


canonical_varlen = canonical("varlen_attention", reference.varlen_attention)
canonical_causal = canonical("causal_attention", reference.causal_attention)
canonical_cache = canonical("prefix_kvcache_attention", reference.prefix_kvcache_attention)
attention = (_attention() if any(function is None for function in
                                 (canonical_varlen, canonical_causal, canonical_cache)) else None)
native_varlen = canonical_varlen or _route(attention, "varlen_attention", "_tnd_launch", "_tnd_query",
                                           ("cann_fia_vision_probe", "cann_fia_vision_probe_workspace_size"))
_BNSD_SYMBOLS = ("cann_fia_v5_probe", "cann_fia_v5_probe_workspace_size")
native_causal = canonical_causal or _route(attention, "causal_attention", "_bnsd_launch", "_bnsd_query", _BNSD_SYMBOLS)
native_cache_bnsd = _route(attention, "prefix_kvcache_attention", "_bnsd_launch", "_bnsd_query", _BNSD_SYMBOLS)
native_cache = canonical_cache or native_cache_bnsd
has_kvcache = (
    xc is not None
    and _native.lib is not None
    and hasattr(_native.lib, "attention_kvcache_scan_h16_kv2_d128")
)


def _varlen_key(q, k, v, cu_seqlens, *, scale=None):
    # Segment values define this call's layout. A tensor is read back, as in the reference and CUDA backend;
    # callers use a host sequence for graph capture.
    bounds = tuple(cu_seqlens.tolist() if torch.is_tensor(cu_seqlens) else cu_seqlens)
    return call_key((q, k, v, bounds), {"scale": scale})


@register("varlen_attention", backend="ascend", priority=PRIORITY, requires=xc if callable(native_varlen) else None,
          version=VERSION, platforms=PLATFORMS)
@partial(_torch_attn.varlen_attention, key=_varlen_key)
def varlen_attention(q, k, v, cu_seqlens, *, scale=None):
    return native_varlen(q, k, v, cu_seqlens, scale=scale)


@register("causal_attention", backend="ascend", priority=PRIORITY, requires=xc if callable(native_causal) else None,
          version=VERSION, platforms=PLATFORMS)
@partial(_torch_attn.causal_attention)
def causal_attention(q, k, v, *, scale=None):
    return native_causal(q, k, v, scale=scale)


def _prefix_supported(q, k_cache, v_cache, prefix_len, new_pos, *, flash_mask=None, scale=None):
    return (
        kvcache_layout_ok(q, k_cache, v_cache, prefix_len, new_pos, flash_mask=flash_mask, softmax_scale=scale)
        or callable(native_cache)
        or _cache_supported(q, k_cache, v_cache, prefix_len, new_pos, flash_mask, scale)
    )


@register("prefix_kvcache_attention", backend="ascend", priority=PRIORITY,
          requires=xc if (callable(native_cache) or has_kvcache) else None,
          version=VERSION, platforms=PLATFORMS)
@partial(_torch_attn.prefix_kvcache_attention, check=_prefix_supported)
def prefix_kvcache_attention(q, k_cache, v_cache, prefix_len, new_pos, *, flash_mask=None, scale=None):
    # The OpSpec contract is [B, M, HD]: a provider that returns [B, M, H, D] must be flattened here, and for a
    # provider that already returns [B, M, HD] this reshape is the identity. Never trust the provider's shape.
    if canonical_cache is not None:
        out = canonical_cache(q, k_cache, v_cache, prefix_len, new_pos, flash_mask=flash_mask, scale=scale)
        return out.reshape(q.shape[0], q.shape[1], -1)
    if kvcache_layout_ok(q, k_cache, v_cache, prefix_len, new_pos, flash_mask=flash_mask, softmax_scale=scale):
        return attention_kvcache(
            q, k_cache, v_cache, prefix_len=prefix_len, new_pos=new_pos, flash_mask=flash_mask, softmax_scale=scale,
        )
    if callable(native_cache):
        out = native_cache(q, k_cache, v_cache, prefix_len, new_pos, flash_mask=flash_mask, scale=scale)
        return out.reshape(q.shape[0], q.shape[1], -1)
    return attention_kvcache(
        q, k_cache, v_cache, prefix_len=prefix_len, new_pos=new_pos, flash_mask=flash_mask, softmax_scale=scale,
    )


# ---------------------------------------------------------------- WALL-OSS-1.0-Nano attention family
# One packed-segment entry serves both 2B attention operators: ``causal`` picks the mask and ``out_gate`` folds the
# output gate into the same kernel, which is exactly how the reference composes them.
_attention_varlen = getattr(xc, "attention_varlen", None) if xc is not None else None
_varlen_backend = getattr(xc, "attention_varlen_backend", None) if xc is not None else None
_gated_delta = getattr(xc, "CannGatedDeltaNet", None) if xc is not None else None
_gated_delta_net = _gated_delta() if callable(_gated_delta) else None


def _packed_supported(q, k, v) -> bool:
    """``attention_varlen`` reads dense-last-dimension [T, H, D] BF16 rows."""
    return (q.device.type == "npu" and q.ndim == 3 and k.ndim == 3 and v.ndim == 3
            and all(t.dtype == torch.bfloat16 and t.device == q.device and t.stride(-1) == 1 for t in (q, k, v))
            and k.shape == v.shape and q.shape[-1] == k.shape[-1]
            and q.shape[1] % k.shape[1] == 0)


def _varlen_accepts(q, k, v, **options) -> bool:
    """Ask the entry whether it serves this layout before calling it.

    `attention_varlen` raises for a layout outside its white list. Probing first keeps that rejection on the
    partial-support path (a cached "unsupported" and the reference) instead of letting a runtime error escape,
    which is the same shape of check the CUDA backend uses for its kernel lists.
    """
    if not callable(_varlen_backend):
        return False
    try:
        _varlen_backend(q, k, v, **options)
    except (ValueError, RuntimeError):
        return False
    return True


def _segment_bounds(cu_seqlens):
    """The CPU int32 tensor the host-planning entries want; a host sequence is uploaded once per distinct set."""
    if torch.is_tensor(cu_seqlens):
        return cu_seqlens if (cu_seqlens.dtype == torch.int32 and cu_seqlens.device.type == "cpu") \
            else cu_seqlens.to("cpu", torch.int32)
    bounds = tuple(cu_seqlens)
    cached = _SEGMENT_BOUNDS.get(bounds)
    if cached is None:
        cached = torch.tensor(bounds, dtype=torch.int32)  # the ascend_fia entries plan on the host
        _SEGMENT_BOUNDS[bounds] = cached
    return cached


def _segment_longest(cu_seqlens):
    """The longest segment of a bounds sequence, the ``max_seqlen`` the packed entries ask for."""
    bounds = tuple(cu_seqlens.tolist() if torch.is_tensor(cu_seqlens) else cu_seqlens)
    return max(b - a for a, b in zip(bounds[:-1], bounds[1:]))


_SEGMENT_BOUNDS: dict[tuple[int, ...], torch.Tensor] = {}


def _segment_supported(q, k, v, cu_seqlens, *, scale=None):
    """The check receives the operator's own parameter names, so a keyword call resolves here too."""
    return (_packed_supported(q, k, v)
            and _varlen_accepts(q, k, v, cu_seqlens=_segment_bounds(cu_seqlens),
                                max_seqlen=_segment_longest(cu_seqlens), causal=False))


@register("segment_attention", backend="ascend", priority=PRIORITY,
          requires=xc if callable(_attention_varlen) else None,
          version=VERSION, platforms=PLATFORMS)
@partial(_torch_attn.segment_attention, check=_segment_supported)
def segment_attention(q, k, v, cu_seqlens, *, scale=None):
    t, heads, dim = q.shape
    out = _attention_varlen(q, k, v, cu_seqlens=_segment_bounds(cu_seqlens), max_seqlen=_segment_longest(cu_seqlens),
                            causal=False, softmax_scale=scale)
    return out.reshape(t, heads, dim)


_bridge_gated_causal = getattr(attention, "gated_causal_attention", None) if attention is not None else None


def _gqa_causal_bnsd(q, k, v, scale):
    """Dense causal FIA over head-major [H, L, D] GQA q/k/v.

    A byte-for-byte copy of the bridge's ``causal_attention`` with the
    single change that q/k/v are already head-major contiguous -- the three
    materializing ``t.transpose(1, 2).contiguous()`` copies of the token-major
    path disappear. Dense drop mask, workspace warm-cache machinery and the
    FIA launch are identical; the output keeps the released transpose-view
    tail (the caller's flatten + sigmoid*mul bytes are unchanged).
    """
    batch, length, dim = 1, q.shape[1], q.shape[2]
    if scale is None:
        scale = dim ** -0.5
    key = attention._key("causal-bnsdq", q[None], k[None], scale)

    query, keys, values = q[None], k[None], v[None]
    with attention._lock:
        drop_mask = attention._warmed(
            ("mask", *key),
            lambda: torch.ones((batch, 1, length, length), dtype=torch.bool, device=q.device).triu(1),
        )
        out = attention._run(query, keys, values, key, (drop_mask, scale, 0, 0),
                             attention._bnsd_query, attention._bnsd_launch)
    return out.transpose(1, 2)


@register("gated_causal_attention", backend="ascend", priority=PRIORITY,
          requires=xc if (callable(_attention_varlen) or _bridge_gated_causal is not None) else None,
          version=VERSION, platforms=PLATFORMS)
@partial(_torch_attn.gated_causal_attention,
         check=lambda q, k, v, gate, *, scale=None: _packed_supported(q, k, v)
         and gate.dtype == torch.bfloat16 and gate.device == q.device
         and gate.shape == (q.shape[0], q.shape[1] * q.shape[2])
         and (_bridge_gated_causal is not None
              or _varlen_accepts(q, k, v, seg_len=q.shape[0], causal=True, out_gate=gate)))
def gated_causal_attention(q, k, v, gate, *, scale=None):
    # Recover native head-major storage from the canonical token-major views (``@partial`` validated layout).
    bq, bk, bv = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
    if q.shape[1] == 8 and k.shape[1] == 2 and bq.is_contiguous() and bk.is_contiguous() and bv.is_contiguous():
        out = _gqa_causal_bnsd(bq, bk, bv, scale)
        return out[0].flatten(1) * torch.sigmoid(gate)
    groups = q.shape[1] // k.shape[1]
    if groups > 1:
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    if _bridge_gated_causal is not None:
        return _bridge_gated_causal(q, k, v, gate, scale=scale)
    return _attention_varlen(q, k, v, seg_len=q.shape[0], causal=True, softmax_scale=scale, out_gate=gate)


def _gated_supported(q, k_cache, v_cache, prefix_len, new_pos, gate, *, flash_mask=None, scale=None):
    return (
        kvcache_layout_ok(
            q, k_cache, v_cache, prefix_len, new_pos, gate=gate, flash_mask=flash_mask, softmax_scale=scale,
        )
        or (
            _cache_supported(q, k_cache, v_cache, prefix_len, new_pos, flash_mask, scale)
            and gate.dtype == torch.bfloat16
            and gate.device == q.device
            and gate.shape == (q.shape[0], q.shape[1], q.shape[2] * q.shape[3])
            and gate.stride(-1) == 1
        )
    )


@register("gated_kvcache_attention", backend="ascend", priority=PRIORITY,
          requires=xc if (callable(native_cache) or has_kvcache) else None,
          version=VERSION, platforms=PLATFORMS)
@partial(_torch_attn.gated_kvcache_attention, check=_gated_supported)
def gated_kvcache_attention(q, k_cache, v_cache, prefix_len, new_pos, gate, *, flash_mask=None, scale=None):
    if kvcache_layout_ok(
        q, k_cache, v_cache, prefix_len, new_pos, gate=gate, flash_mask=flash_mask, softmax_scale=scale,
    ):
        return attention_kvcache(
            q,
            k_cache,
            v_cache,
            prefix_len=prefix_len,
            new_pos=new_pos,
            flash_mask=flash_mask,
            softmax_scale=scale,
            gate=gate,
        )
    if callable(native_cache_bnsd):
        out = native_cache_bnsd(q, k_cache, v_cache, prefix_len, new_pos, flash_mask=flash_mask, scale=scale,
                                return_bnsd=True)
    else:
        rows = prefix_kvcache_attention(q, k_cache, v_cache, prefix_len, new_pos, flash_mask=flash_mask, scale=scale)
        out = rows.reshape(q.shape).transpose(1, 2)
    packed = gated_pack(out, gate)
    if packed is not None:
        return packed
    batch, heads, rows, dim = out.shape
    packed = torch.empty((batch, rows, heads * dim), dtype=out.dtype, device=out.device)
    # Reuse the original folded tail: preserve the native output layout until the gated store.
    torch.mul(out, torch.sigmoid(gate).view(batch, rows, heads, dim).transpose(1, 2),
              out=packed.view(batch, rows, heads, dim).transpose(1, 2))
    return packed


@register("gated_delta_net", backend="ascend", priority=PRIORITY, requires=xc if _gated_delta_net is not None else None,
          version=VERSION, platforms=PLATFORMS)
@partial(_torch_attn.gated_delta_net,
         check=lambda qkv, zba, conv_weight, A_log, dt_bias, norm_weight, num_k_heads, num_v_heads,
         head_k_dim, head_v_dim, eps:
         qkv.device.type == "npu" and qkv.ndim == 3 and qkv.shape[0] == 1
         and qkv.dtype == torch.bfloat16 and zba.dtype == torch.bfloat16
         and num_k_heads == 16 and num_v_heads in (16, 32) and (head_k_dim, head_v_dim) == (128, 128))
def gated_delta_net(qkv, zba, conv_weight, A_log, dt_bias, norm_weight, num_k_heads, num_v_heads,
                    head_k_dim, head_v_dim, eps):
    return _gated_delta_net(qkv, zba, conv_weight, A_log, dt_bias, norm_weight, num_k_heads, num_v_heads,
                            head_k_dim, head_v_dim, float(eps))
