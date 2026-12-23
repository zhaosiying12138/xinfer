"""Graph-safe HiFloat8 Attention and Gated DeltaNet operators on Ascend 950DT."""

from __future__ import annotations

from collections import OrderedDict
from numbers import Integral

import torch
import torch.nn.functional as F

from xinfer.ops.backends.ascend import _aot, _native
from xinfer.ops.backends.ascend._support import PRIORITY, call_key, partial
from xinfer.ops.backends.ascend.hifp8 import matmul as _mm, ops as _ascend_hf8
from xinfer.ops.reference import attn as reference, hifloat8 as hf8_reference
from xinfer.ops.reference.conv import causal_conv1d as ref_causal_conv1d
from xinfer.ops.reference.norm import gated_rms_norm as ref_gated_rms_norm, l2_normalize as ref_l2_normalize
from xinfer.ops.registry import register

_HF8_ATTN_REQUIRES = _ascend_hf8._HF8_REQUIRES
_HF8_ATTN_PLATFORMS = _ascend_hf8._HF8_PLATFORMS
_HF8_ATTN_VERSION = _ascend_hf8._HF8_VERSION

_HF8_CACHE_CAP = 256
_HF8_BLOCK_MASKS: OrderedDict[tuple[tuple[int, ...], int, torch.device], torch.Tensor] = OrderedDict()
_HF8_CAUSAL_MASKS: OrderedDict[tuple[int, torch.device], torch.Tensor] = OrderedDict()
_HF8_P_SCALES: OrderedDict[torch.device, torch.Tensor] = OrderedDict()
_HF8_SEG_CU_CACHE: OrderedDict[tuple[int, tuple[int, ...]], torch.Tensor] = OrderedDict()
_RETIRED_HF8_CACHE_TENSORS: list[torch.Tensor] = []


def _note_graph_tensor(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type == "npu" and torch.is_tensor(t) and _native.capturing(device):
        t._in_graph = True
    return t


def _cache_put(cache: OrderedDict, key, value, cap: int = _HF8_CACHE_CAP):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > cap:
        _, evicted = cache.popitem(last=False)
        if isinstance(evicted, torch.Tensor) and (
            getattr(evicted, "_in_graph", False) or getattr(evicted, "_xc_in_graph", False)
        ):
            _RETIRED_HF8_CACHE_TENSORS.append(evicted)


def _hf8_prob_scale(device: torch.device) -> torch.Tensor:
    s = _HF8_P_SCALES.get(device)
    if s is None:
        s = torch.tensor([1.0 / hf8_reference.HIFLOAT8_DYN_MAX], device=device, dtype=torch.float32)
        _cache_put(_HF8_P_SCALES, device, s)
    return s


def _hf8_block_diag_mask(cu_seqlens, device: torch.device, total: int) -> torch.Tensor:
    bounds = tuple(int(i) for i in (cu_seqlens.tolist() if torch.is_tensor(cu_seqlens) else cu_seqlens))
    total = int(total)
    key = (bounds, total, device)
    mask = _HF8_BLOCK_MASKS.get(key)
    if mask is None:
        mask = torch.zeros((1, 1, total, total), dtype=torch.bool, device=device)
        for start, end in zip(bounds[:-1], bounds[1:]):
            if end > start:
                mask[0, 0, start:end, start:end] = True
        _cache_put(_HF8_BLOCK_MASKS, key, mask)
    return _note_graph_tensor(mask, device)


def _hf8_causal_mask(length: int, device: torch.device) -> torch.Tensor:
    key = (int(length), device)
    mask = _HF8_CAUSAL_MASKS.get(key)
    if mask is None:
        mask = torch.ones((1, 1, length, length), dtype=torch.bool, device=device).tril()
        _cache_put(_HF8_CAUSAL_MASKS, key, mask)
    return _note_graph_tensor(mask, device)


def _attn_ok(q, k, v, *, ndim: int, head_dim_idx: int) -> bool:
    return (
        q.device.type == "npu"
        and q.ndim == ndim
        and k.ndim == ndim
        and v.shape == k.shape
        and q.dtype in (torch.bfloat16, torch.float16)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and q.shape[-1] == k.shape[-1]
        and q.shape[head_dim_idx] % k.shape[head_dim_idx] == 0
    )


@register("hifloat8_attention", backend="ascend", priority=PRIORITY, requires=_HF8_ATTN_REQUIRES,
          version=_HF8_ATTN_VERSION, platforms=_HF8_ATTN_PLATFORMS, deterministic=False)
@partial(hf8_reference.attention, check=lambda q, k, v, **kw: _attn_ok(q, k, v, ndim=4, head_dim_idx=1))
def hifloat8_attention(
    q, k, v, *, scale=None, mask=None, causal=False,
    q_scale=None, k_scale=None, v_scale=None, p_scale=None, quantize_probs=True,
):
    torch_npu = _ascend_hf8.torch_npu
    hf8_dtype = _ascend_hf8._HF8_DTYPE
    if k.shape[1] != q.shape[1]:
        groups = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    q_q, q_s = _ascend_hf8.hifloat8_quantize(q, scale=q_scale, per_tensor=True)
    k_q, k_s = _ascend_hf8.hifloat8_quantize(k, scale=k_scale, per_tensor=True)
    v_q, v_s = _ascend_hf8.hifloat8_quantize(v, scale=v_scale, per_tensor=True)
    scores = torch_npu.npu_quant_matmul(
        q_q, k_q.transpose(-1, -2), q_s.float().reshape(1) * k_s.float().reshape(1),
        pertoken_scale=None, x1_dtype=hf8_dtype, x2_dtype=hf8_dtype, output_dtype=torch.bfloat16,
    )
    inv_sqrt_d = q.shape[-1] ** -0.5 if scale is None else scale
    scores = scores.float() * inv_sqrt_d
    if causal:
        scores = scores.masked_fill(~_hf8_causal_mask(q.shape[2], q.device), float("-inf"))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf")) if mask.dtype == torch.bool else scores + mask.float()
    if mask is None and not causal:
        probs, empty = scores.softmax(-1), None
    else:
        empty = (scores == float("-inf")).all(dim=-1, keepdim=True)
        probs = scores.masked_fill(empty, 0).softmax(-1)
    if quantize_probs:
        ps = _hf8_prob_scale(q.device) if p_scale is None else p_scale
        p_q, p_s = _ascend_hf8.hifloat8_quantize(probs.to(q.dtype), scale=ps, per_tensor=True)
        out = torch_npu.npu_quant_matmul(
            p_q, v_q, p_s.float().reshape(1) * v_s.float().reshape(1),
            pertoken_scale=None, x1_dtype=hf8_dtype, x2_dtype=hf8_dtype, output_dtype=torch.bfloat16,
        ).to(q.dtype)
    else:
        out = (probs @ hf8_reference.dequantize(v_q, v_s)).to(q.dtype)
    return out if empty is None else out.masked_fill(empty, 0)


def _hf8_varlen_key(q, k, v, cu_seqlens, *, scale=None, **kw):
    bounds = tuple(cu_seqlens.tolist() if torch.is_tensor(cu_seqlens) else cu_seqlens)
    return call_key((q, k, v, bounds), {"scale": scale})


@register("hifloat8_varlen_attention", backend="ascend", priority=PRIORITY, requires=_HF8_ATTN_REQUIRES,
          version=_HF8_ATTN_VERSION, platforms=_HF8_ATTN_PLATFORMS, deterministic=False)
@partial(hf8_reference.varlen_attention, key=_hf8_varlen_key,
         check=lambda q, k, v, cu_seqlens, **kw: _attn_ok(q, k, v, ndim=3, head_dim_idx=1))
def hifloat8_varlen_attention(
    q, k, v, cu_seqlens, *, scale=None, q_scale=None, k_scale=None, v_scale=None, p_scale=None
):
    mask = _hf8_block_diag_mask(cu_seqlens, q.device, q.shape[0])
    out = hifloat8_attention(
        q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0),
        scale=scale, mask=mask, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, p_scale=p_scale,
    )
    return out.squeeze(0).transpose(0, 1).contiguous()


def _hf8_cu_npu(cu_seqlens, device: torch.device) -> tuple[torch.Tensor, int]:
    if torch.is_tensor(cu_seqlens) and cu_seqlens.device.type == "npu":
        cu = cu_seqlens.to(torch.int32).contiguous()
        return _note_graph_tensor(cu, device), int(cu.numel() - 1)
    bounds = tuple(int(x) for x in (cu_seqlens.tolist() if torch.is_tensor(cu_seqlens) else cu_seqlens))
    key = (0 if device.index is None else int(device.index), bounds)
    cu = _HF8_SEG_CU_CACHE.get(key)
    if cu is None:
        cu = torch.tensor(bounds, dtype=torch.int32, device=device)
        _cache_put(_HF8_SEG_CU_CACHE, key, cu)
    return _note_graph_tensor(cu, device), len(bounds) - 1


_HF8_VIS_AUX2_ZERO_CACHE: OrderedDict[int, torch.Tensor] = OrderedDict()


def _vis_aux2_tensor(device: torch.device, p_scale, out_scale: torch.Tensor | None) -> torch.Tensor:
    """Return cached ``float32[2] = [p_scale, inv_out_scale]`` for 3-plane Vision quant + Cube attn."""
    if p_scale is None and out_scale is None:
        idx = 0 if device.index is None else int(device.index)
        t = _HF8_VIS_AUX2_ZERO_CACHE.get(idx)
        if t is None:
            t = torch.tensor([1.0 / hf8_reference.HIFLOAT8_DYN_MAX, 0.0], dtype=torch.float32, device=device)
            _cache_put(_HF8_VIS_AUX2_ZERO_CACHE, idx, t)
        return t
    if p_scale is None and torch.is_tensor(out_scale) and out_scale.numel() == 1:
        def _make_aux2():
            s = out_scale.float().reshape(1)
            inv_s = torch.where(s > 0, 1.0 / s, torch.zeros_like(s))
            p_def = torch.full((1,), 1.0 / hf8_reference.HIFLOAT8_DYN_MAX, dtype=torch.float32, device=device)
            return torch.cat((p_def, inv_s), dim=0).contiguous()

        try:
            return _native.derived("hifloat8_vis_aux2", _mm._owner(out_scale), _make_aux2)
        except RuntimeError:
            return _make_aux2()
    p_t = _hf8_prob_scale(device) if p_scale is None else _mm.prepare_scale(p_scale, device)
    if out_scale is None:
        inv_t = torch.zeros((1,), dtype=torch.float32, device=device)
    else:
        s = _mm.prepare_scale(out_scale, device)
        inv_t = torch.where(s > 0, 1.0 / s, torch.zeros_like(s))
    return torch.cat((p_t.reshape(1), inv_t.reshape(1)), dim=0).contiguous()


def _packed_qkv_2d(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor | None:
    """Return a contiguous ``[3*rows, 1024]`` view when ``q, k, v`` are adjacent slices of one storage."""
    nbytes = q.numel() * q.element_size()
    if k.data_ptr() != q.data_ptr() + nbytes or v.data_ptr() != q.data_ptr() + 2 * nbytes:
        return None
    stor = q.untyped_storage()
    if k.untyped_storage().data_ptr() != stor.data_ptr() or v.untyped_storage().data_ptr() != stor.data_ptr():
        return None
    if stor.nbytes() < q.storage_offset() * q.element_size() + 3 * nbytes:
        return None
    return torch.empty((0,), dtype=q.dtype, device=q.device).set_(stor, q.storage_offset(), (3 * q.shape[0], 1024))


def _quantize_vision_qkv_and_scales5(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_scale=None,
    k_scale=None,
    v_scale=None,
    p_scale=None,
    out_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize Vision Q/K/V and build ``scales_5``; fuses 3 contiguous planes into 2 launches when packed."""
    rows = q.shape[0]
    b2 = _packed_qkv_2d(q, k, v) if (q_scale is None and k_scale is None and v_scale is None) else None
    if b2 is not None:
        aux2 = _vis_aux2_tensor(q.device, p_scale, out_scale)
        cm = torch.empty((192,), dtype=torch.float32, device=q.device)
        qkv_q = torch.empty((3, rows, 16, 64), dtype=torch.uint8, device=q.device)
        scales_5 = torch.empty((5,), dtype=torch.float32, device=q.device)
        if _aot.launch("hf8_dyn_coremax", (cm, b2), (-rows, 1024)) and _aot.launch(
            "hf8_dyn_quant_from_coremax", (qkv_q.view(-1, 1024), scales_5, b2, cm, aux2), (rows, 1024, 2)
        ):
            q_q, k_q, v_q = qkv_q.unbind(0)
            return q_q, k_q, v_q, scales_5
    q_q, q_s = _ascend_hf8.hifloat8_quantize(q, scale=q_scale, per_tensor=True)
    k_q, k_s = _ascend_hf8.hifloat8_quantize(k, scale=k_scale, per_tensor=True)
    v_q, v_s = _ascend_hf8.hifloat8_quantize(v, scale=v_scale, per_tensor=True)
    inv_o_s = None
    if out_scale is not None:
        inv_o_s = torch.where(out_scale > 0, 1.0 / out_scale.float().reshape(1), torch.zeros((1,), device=q.device))
    scales_5 = _ascend_hf8._pack_scales_5(q.device, q_s, k_s, v_s, p_scale, inv_o_s)
    return q_q, k_q, v_q, scales_5


def _run_cube_segment_vision_d64(
    q, k, v, cu_seqlens, *, scale=None, q_scale=None, k_scale=None, v_scale=None, p_scale=None, out_scale=None
):
    if not (
        _native.enabled()
        and q.dtype == torch.bfloat16
        and q.shape[1] == 16
        and q.shape[2] == 64
        and k.shape == q.shape
        and v.shape == q.shape
        and q.shape[0] > 0
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
    ):
        return None
    cu_npu, n_segs = _hf8_cu_npu(cu_seqlens, q.device)
    if n_segs < 1:
        return None
    s_out = _mm.prepare_scale(out_scale, q.device) if out_scale is not None else None
    q_q, k_q, v_q, scales_5 = _quantize_vision_qkv_and_scales5(
        q, k, v, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, p_scale=p_scale, out_scale=s_out
    )
    _, _, _, dummy_bf16, dummy_u8, _ = _ascend_hf8._const_attn_tensors(q.device)
    attn_scale = (64 ** -0.5) if scale is None else float(scale)
    if s_out is not None:
        out_hf8 = torch.empty((q.shape[0], 16, 64), dtype=torch.uint8, device=q.device)
        if _aot.launch(
            "hf8_cube_segment_vision_d64",
            (dummy_bf16, out_hf8, q_q, k_q, v_q, cu_npu, scales_5),
            (q.shape[0], n_segs, 1, _mm.float_bits(attn_scale)),
        ):
            return out_hf8.view(q.shape[0], 1024), s_out
        return None
    out_thd = torch.empty_like(q)
    if _aot.launch(
        "hf8_cube_segment_vision_d64",
        (out_thd, dummy_u8, q_q, k_q, v_q, cu_npu, scales_5),
        (q.shape[0], n_segs, 0, _mm.float_bits(attn_scale)),
    ):
        return out_thd
    return None


@register("hifloat8_segment_attention", backend="ascend", priority=PRIORITY, requires=_HF8_ATTN_REQUIRES,
          version=_HF8_ATTN_VERSION, platforms=_HF8_ATTN_PLATFORMS, deterministic=False)
@partial(hf8_reference.segment_attention, key=_hf8_varlen_key,
         check=lambda q, k, v, cu_seqlens, **kw: _attn_ok(q, k, v, ndim=3, head_dim_idx=1))
def hifloat8_segment_attention(
    q, k, v, cu_seqlens, *, scale=None, q_scale=None, k_scale=None, v_scale=None, p_scale=None
):
    out = _run_cube_segment_vision_d64(
        q, k, v, cu_seqlens, scale=scale, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, p_scale=p_scale
    )
    if out is not None:
        return out
    return hifloat8_varlen_attention(
        q, k, v, cu_seqlens, scale=scale, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, p_scale=p_scale,
    )


def _hifloat8_segment_attention_for_proj(
    q, k, v, cu_seqlens, *, scale=None, out_scale=None, out_per_tensor: bool = True,
    q_scale=None, k_scale=None, v_scale=None, p_scale=None,
):
    """Fused Vision Cube Attention emitting quantized HiFloat8 ``(q_u8, scale)`` when static ``out_scale`` is given."""
    if out_scale is not None and out_per_tensor:
        res = _run_cube_segment_vision_d64(
            q, k, v, cu_seqlens, scale=scale, q_scale=q_scale, k_scale=k_scale,
            v_scale=v_scale, p_scale=p_scale, out_scale=out_scale,
        )
        if res is not None:
            return res
    return hifloat8_segment_attention(
        q, k, v, cu_seqlens, scale=scale, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, p_scale=p_scale,
    ).reshape(q.shape[0], -1)


hifloat8_segment_attention.for_proj = _hifloat8_segment_attention_for_proj


@register("hifloat8_causal_attention", backend="ascend", priority=PRIORITY, requires=_HF8_ATTN_REQUIRES,
          version=_HF8_ATTN_VERSION, platforms=_HF8_ATTN_PLATFORMS, deterministic=False)
@partial(hf8_reference.causal_attention, check=lambda q, k, v, **kw: _attn_ok(q, k, v, ndim=4, head_dim_idx=2))
def hifloat8_causal_attention(q, k, v, *, scale=None, q_scale=None, k_scale=None, v_scale=None, p_scale=None):
    out = hifloat8_attention(
        q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous(),
        scale=scale, causal=True, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, p_scale=p_scale,
    )
    return out.transpose(1, 2)


@register("hifloat8_gated_causal_attention", backend="ascend", priority=PRIORITY, requires=_HF8_ATTN_REQUIRES,
          version=_HF8_ATTN_VERSION, platforms=_HF8_ATTN_PLATFORMS, deterministic=False)
@partial(hf8_reference.gated_causal_attention,
         check=lambda q, k, v, gate, **kw: _attn_ok(q, k, v, ndim=3, head_dim_idx=1) and gate.device == q.device)
def hifloat8_gated_causal_attention(
    q, k, v, gate, *, scale=None, q_scale=None, k_scale=None, v_scale=None, p_scale=None
):
    t = q.shape[0]
    if (
        _native.enabled()
        and q.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and q.shape[1] == 8
        and q.shape[2] == 256
        and k.shape == (t, 2, 256)
        and v.shape == k.shape
        and t > 0
        and gate.numel() == t * 2048
    ):
        q_q, q_s = _ascend_hf8.hifloat8_quantize(q.transpose(0, 1).contiguous(), scale=q_scale, per_tensor=True)
        k_q, k_s = _ascend_hf8.hifloat8_quantize(k.transpose(0, 1).contiguous(), scale=k_scale, per_tensor=True)
        v_q, v_s = _ascend_hf8.hifloat8_quantize(v.transpose(0, 1).contiguous(), scale=v_scale, per_tensor=True)
        return _ascend_hf8.hifloat8_cube_prefill_causal(
            q_q, None, k_q, k_s, v_q, v_s, gate.reshape(t, 2048), scale=scale, q_scale=q_s, p_scale=p_scale,
        ).reshape(gate.shape)
    out = hifloat8_attention(
        q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
        scale=scale, causal=True, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, p_scale=p_scale,
    )
    return out[0].transpose(0, 1).reshape(t, -1).to(gate.dtype) * torch.sigmoid(gate)


@register("hifloat8_prefix_kvcache_attention", backend="ascend", priority=PRIORITY, requires=_HF8_ATTN_REQUIRES,
          version=_HF8_ATTN_VERSION, platforms=_HF8_ATTN_PLATFORMS, deterministic=False)
@partial(
    hf8_reference.prefix_kvcache_attention,
    check=lambda q, k_cache, v_cache, prefix_len, new_pos, **kw:
    _attn_ok(q, k_cache, v_cache, ndim=4, head_dim_idx=2),
)
def hifloat8_prefix_kvcache_attention(q, k_cache, v_cache, prefix_len, new_pos, *, flash_mask=None, scale=None,
                                      q_scale=None, k_scale=None, v_scale=None, p_scale=None):
    b, m = q.shape[:2]
    rows = torch.arange(k_cache.shape[1], device=q.device)
    keep = (rows[None] < prefix_len.reshape(-1, 1)) | ((rows >= new_pos) & (rows < new_pos + m))[None]
    keep = keep[:, None, :].expand(b, m, -1)
    if flash_mask is not None:
        t = torch.arange(m, device=q.device)[None, :, None]
        keep = keep & (t < flash_mask[:, 0, None, :, 0]) & (t >= flash_mask[:, 0, None, :, 1])
    out = hifloat8_attention(
        q.transpose(1, 2), k_cache.transpose(1, 2), v_cache.transpose(1, 2),
        scale=scale, mask=keep[:, None], q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, p_scale=p_scale,
    )
    return out.transpose(1, 2).reshape(b, m, -1)


@register("hifloat8_gated_kvcache_attention", backend="ascend", priority=PRIORITY, requires=_HF8_ATTN_REQUIRES,
          version=_HF8_ATTN_VERSION, platforms=_HF8_ATTN_PLATFORMS, deterministic=False)
@partial(hf8_reference.gated_kvcache_attention,
         check=lambda q, k_cache, v_cache, prefix_len, new_pos, gate, **kw:
         _attn_ok(q, k_cache, v_cache, ndim=4, head_dim_idx=2) and gate.device == q.device)
def hifloat8_gated_kvcache_attention(q, k_cache, v_cache, prefix_len, new_pos, gate, *, flash_mask=None, scale=None,
                                     q_scale=None, k_scale=None, v_scale=None, p_scale=None):
    if (
        _native.enabled()
        and q.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and q.shape[0] == 1
        and q.shape[2] == 8
        and q.shape[3] == 256
        and k_cache.shape[0] == 1
        and k_cache.shape[2] == 2
        and k_cache.shape[3] == 256
        and isinstance(new_pos, Integral)
    ):
        sq = q.shape[1]
        l_val = int(new_pos) + sq
        prefix_scalar = (not torch.is_tensor(prefix_len)) or prefix_len.numel() == 1
        fm_numel_ok = (
            flash_mask is None
            or (flash_mask.shape[-2] == l_val and flash_mask.numel() == q.shape[0] * l_val * 2)
        )
        if (
            prefix_scalar
            and l_val > 0
            and k_cache.shape[1] >= l_val
            and k_cache.device == q.device
            and v_cache.device == q.device
            and fm_numel_ok
        ):
            q_q, q_s = _ascend_hf8.hifloat8_quantize(q.transpose(1, 2).contiguous(), scale=q_scale, per_tensor=True)
            k_q, k_s = _ascend_hf8.hifloat8_quantize(
                k_cache[:, :l_val].transpose(1, 2).contiguous(), scale=k_scale, per_tensor=True
            )
            v_q, v_s = _ascend_hf8.hifloat8_quantize(
                v_cache[:, :l_val].transpose(1, 2).contiguous(), scale=v_scale, per_tensor=True
            )
            b_sz = q.shape[0]
            cols = torch.arange(l_val, device=q.device, dtype=torch.int32)
            pl_dev = (
                prefix_len.to(device=q.device, dtype=torch.int32).reshape(-1, 1)
                if torch.is_tensor(prefix_len)
                else torch.full((1, 1), int(prefix_len), dtype=torch.int32, device=q.device)
            )
            gap = (cols[None] >= pl_dev) & (cols[None] < int(new_pos))
            if flash_mask is not None:
                fm2 = flash_mask.reshape(b_sz, l_val, 2).to(device=q.device, dtype=torch.int32)
                lts0, ute0 = fm2[..., 0], fm2[..., 1]
            else:
                lts0 = torch.full((b_sz, l_val), sq, dtype=torch.int32, device=q.device)
                ute0 = torch.zeros((b_sz, l_val), dtype=torch.int32, device=q.device)
            lts = torch.where(gap, torch.zeros_like(lts0), lts0)
            fm_eff = torch.stack((lts, ute0), dim=-1).to(torch.int32).unsqueeze(1).contiguous()
            return _ascend_hf8.hifloat8_cube_action_splitkv(
                q_q, None, k_q, v_q, k_s, v_s, gate,
                seq_len=l_val, flash_mask=fm_eff, scale=scale, q_scale=q_s, p_scale=p_scale, emit_hf8=False,
            ).reshape(gate.shape)
    out = hifloat8_prefix_kvcache_attention(
        q, k_cache, v_cache, prefix_len, new_pos, flash_mask=flash_mask, scale=scale,
        q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, p_scale=p_scale,
    )
    return out.to(gate.dtype) * torch.sigmoid(gate)


@register("hifloat8_action_attention", backend="ascend", priority=PRIORITY, requires=_HF8_ATTN_REQUIRES,
          version=_HF8_ATTN_VERSION, platforms=_HF8_ATTN_PLATFORMS, deterministic=False)
@partial(hf8_reference.action_attention,
         check=lambda q, k, v, k_prompt, v_prompt, num_pinned, prompt_lengths=None, **kw:
         _attn_ok(q, k, v, ndim=4, head_dim_idx=2) and k_prompt.device == q.device and v_prompt.device == q.device)
def hifloat8_action_attention(q, k, v, k_prompt, v_prompt, num_pinned, prompt_lengths=None, *, scale=None,
                              q_scale=None, k_scale=None, v_scale=None, p_scale=None):
    b, n = q.shape[:2]
    p = k_prompt.shape[2]
    if prompt_lengths is None:
        prompt_cols = torch.ones(b, n, p, dtype=torch.bool, device=q.device)
    else:
        start = p - prompt_lengths.reshape(b, 1).to(torch.int64)
        prompt_cols = (torch.arange(p, device=q.device)[None] >= start)[:, None, :].expand(b, n, p)
    mask = torch.cat([prompt_cols, reference.rtc_pinned_mask(num_pinned, n)], dim=-1)[:, None]
    out = hifloat8_attention(
        q.transpose(1, 2).contiguous(),
        torch.cat([k_prompt, k.transpose(1, 2)], dim=2),
        torch.cat([v_prompt, v.transpose(1, 2)], dim=2),
        scale=scale, mask=mask, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, p_scale=p_scale,
    )
    return out.transpose(1, 2)


@register("hifloat8_masked_joint_attention", backend="ascend", priority=PRIORITY, requires=_HF8_ATTN_REQUIRES,
          version=_HF8_ATTN_VERSION, platforms=_HF8_ATTN_PLATFORMS, deterministic=False)
@partial(hf8_reference.masked_joint_attention,
         check=lambda q, k, v, k_prompt, v_prompt, mask, **kw:
         _attn_ok(q, k, v, ndim=4, head_dim_idx=2) and k_prompt.device == q.device and v_prompt.device == q.device)
def hifloat8_masked_joint_attention(q, k, v, k_prompt, v_prompt, mask, *, scale=None,
                                    q_scale=None, k_scale=None, v_scale=None, p_scale=None):
    out = hifloat8_attention(
        q.transpose(1, 2).contiguous(),
        torch.cat([k_prompt, k.transpose(1, 2)], dim=2),
        torch.cat([v_prompt, v.transpose(1, 2)], dim=2),
        scale=scale, mask=mask, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, p_scale=p_scale,
    )
    return out.transpose(1, 2)


def _solve_unit_lower_tri(attn: torch.Tensor, eye: torch.Tensor, chunk_size: int) -> torch.Tensor:
    """Return ``(I - L)^{-1}`` via doubling Neumann series for strictly lower-triangular ``L``."""
    t_inv, p, step = eye + attn, attn, 2
    while step < chunk_size:
        p = torch.matmul(p, p)
        t_inv = t_inv + torch.matmul(t_inv, p)
        step <<= 1
    return t_inv


def _hf8_npu_bmm(a: torch.Tensor, b_t: torch.Tensor, *, scale_a=None, scale_b=None) -> torch.Tensor:
    torch_npu = _ascend_hf8.torch_npu
    hf8_dtype = _ascend_hf8._HF8_DTYPE
    lead, m, k, n = a.shape[:-2], a.shape[-2], a.shape[-1], b_t.shape[-1]

    def _quantize_fp32(xf: torch.Tensor, scale_arg):
        xf = xf.contiguous()
        if scale_arg is None:
            s = (xf.abs().amax().reshape(1) / hf8_reference.HIFLOAT8_DYN_MAX).float()
        else:
            s = _mm.prepare_scale(scale_arg, xf.device).float().reshape(1)
        safe_s = torch.where(s > 0, s, torch.ones_like(s)).float().contiguous()
        q = torch_npu.npu_quantize(xf, safe_s, None, hf8_dtype, -1, True)
        return q.view(torch.uint8).contiguous(), safe_s

    af = a.to(torch.float32).reshape(-1, m, k)
    bf = b_t.to(torch.float32).transpose(-1, -2).reshape(-1, n, k)
    aq, a_s = _quantize_fp32(af, scale_a)
    bq, b_s = _quantize_fp32(bf, scale_b)
    out = torch_npu.npu_quant_matmul(
        aq, bq.transpose(-1, -2), a_s * b_s,
        pertoken_scale=None, x1_dtype=hf8_dtype, x2_dtype=hf8_dtype, output_dtype=torch.float32,
    )
    return out.reshape(*lead, m, n).float()


def chunk_gated_delta_rule_hifloat8(
    q, k, v, g, beta, *, chunk_size: int = 64, quantize_alpha_beta: bool = False,
    q_scale=None, k_scale=None, v_scale=None,
) -> torch.Tensor:
    dtype = q.dtype
    qn, kn = ref_l2_normalize(q), ref_l2_normalize(k)
    qf, kf, vf, betaf, gf = (t.transpose(1, 2).contiguous().to(torch.float32) for t in (qn, kn, v, beta, g))
    if quantize_alpha_beta:
        betaf = hf8_reference.dequantize(*hf8_reference.quantize_values(betaf, per_tensor=True))
        gf = hf8_reference.dequantize(*hf8_reference.quantize_values(gf, per_tensor=True))
    b, h, length, dk = kf.shape
    dv = vf.shape[-1]
    pad = (chunk_size - length % chunk_size) % chunk_size
    qf, kf, vf = (F.pad(t, (0, 0, 0, pad)) for t in (qf, kf, vf))
    betaf, gf = F.pad(betaf, (0, pad)), F.pad(gf, (0, pad))
    qf = qf * (dk ** -0.5)
    v_beta, k_beta = vf * betaf.unsqueeze(-1), kf * betaf.unsqueeze(-1)
    qf, kf, vf, k_beta, v_beta = (t.reshape(b, h, -1, chunk_size, t.shape[-1]) for t in (qf, kf, vf, k_beta, v_beta))
    gf = gf.reshape(b, h, -1, chunk_size).cumsum(dim=-1)
    upper = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=0)
    decay = ((gf.unsqueeze(-1) - gf.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -(_hf8_npu_bmm(k_beta, kf.transpose(-1, -2), scale_a=k_scale, scale_b=k_scale) * decay).masked_fill(upper, 0)
    attn = _solve_unit_lower_tri(attn, torch.eye(chunk_size, dtype=attn.dtype, device=attn.device), chunk_size)
    vf = _hf8_npu_bmm(attn, v_beta, scale_b=v_scale)
    k_cumdecay = _hf8_npu_bmm(attn, k_beta * gf.exp().unsqueeze(-1), scale_b=k_scale)
    state = torch.zeros(b, h, dk, dv, dtype=torch.float32, device=q.device)
    out = torch.zeros_like(vf)
    strict_upper = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=1)
    for i in range(qf.shape[2]):
        q_i, k_i, v_i = qf[:, :, i], kf[:, :, i], vf[:, :, i]
        qk_attn = (
            _hf8_npu_bmm(q_i, k_i.transpose(-1, -2), scale_a=q_scale, scale_b=k_scale) * decay[:, :, i]
        ).masked_fill_(strict_upper, 0)
        v_new = v_i - _hf8_npu_bmm(k_cumdecay[:, :, i], state)
        out[:, :, i] = (
            _hf8_npu_bmm(q_i * gf[:, :, i, :, None].exp(), state, scale_a=q_scale)
            + _hf8_npu_bmm(qk_attn, v_new, scale_b=v_scale)
        )
        k_scaled = (k_i * (gf[:, :, i, -1, None] - gf[:, :, i]).exp()[..., None]).transpose(-1, -2)
        state = state * gf[:, :, i, -1, None, None].exp() + _hf8_npu_bmm(k_scaled, v_new, scale_b=v_scale)
    return out.reshape(b, h, -1, dv)[:, :, :length].transpose(1, 2).contiguous().to(dtype)


@register("hifloat8_chunk_gated_delta_rule", backend="ascend", priority=PRIORITY, requires=_HF8_ATTN_REQUIRES,
          version=_HF8_ATTN_VERSION, platforms=_HF8_ATTN_PLATFORMS, deterministic=False)
@partial(
    hf8_reference.chunk_gated_delta_rule,
    check=lambda q, k, v, g, beta, **kw: q.device.type == "npu" and q.ndim == 4,
)
def hifloat8_chunk_gated_delta_rule(q, k, v, g, beta, *, chunk_size=64, quantize_alpha_beta=False,
                                    q_scale=None, k_scale=None, v_scale=None):
    return chunk_gated_delta_rule_hifloat8(
        q, k, v, g, beta, chunk_size=chunk_size, quantize_alpha_beta=quantize_alpha_beta,
        q_scale=q_scale, k_scale=k_scale, v_scale=v_scale,
    )


@register("hifloat8_gated_delta_net", backend="ascend", priority=PRIORITY, requires=_HF8_ATTN_REQUIRES,
          version=_HF8_ATTN_VERSION, platforms=_HF8_ATTN_PLATFORMS, deterministic=False)
@partial(hf8_reference.gated_delta_net,
         check=lambda qkv, *a, **kw: qkv.device.type == "npu" and qkv.ndim == 3 and qkv.dtype == torch.bfloat16)
def hifloat8_gated_delta_net(qkv, zba, conv_weight, A_log, dt_bias, norm_weight, num_k_heads, num_v_heads,
                             head_k_dim, head_v_dim, eps, *, quantize_alpha_beta=False,
                             q_scale=None, k_scale=None, v_scale=None):
    b, tokens, _ = qkv.shape
    hk, hv, dk, dv = num_k_heads, num_v_heads, head_k_dim, head_v_dim
    key_dim, value_dim = hk * dk, hv * dv
    mixed = ref_causal_conv1d(qkv.transpose(1, 2), conv_weight[:, None, :]).transpose(1, 2)
    x_t = mixed.contiguous()
    q_raw, k_raw, v_raw = torch.split(x_t, [key_dim, key_dim, value_dim], dim=-1)
    repeat = hv // hk
    q = q_raw.reshape(b, tokens, hk, dk).repeat_interleave(repeat, dim=2)
    k = k_raw.reshape(b, tokens, hk, dk).repeat_interleave(repeat, dim=2)
    v = v_raw.reshape(b, tokens, hv, dv)
    z, beta_logit, a_logit = torch.split(zba, [value_dim, hv, hv], dim=-1)
    if quantize_alpha_beta:
        bl_q, bl_s = _ascend_hf8.hifloat8_quantize(beta_logit, per_tensor=True)
        al_q, al_s = _ascend_hf8.hifloat8_quantize(a_logit, per_tensor=True)
        beta_logit = hf8_reference.dequantize(bl_q, bl_s).to(zba.dtype)
        a_logit = hf8_reference.dequantize(al_q, al_s).to(zba.dtype)
    beta = beta_logit.sigmoid()
    g = -A_log.float().exp() * F.softplus(a_logit.float() + dt_bias)
    o = chunk_gated_delta_rule_hifloat8(q, k, v, g, beta, quantize_alpha_beta=quantize_alpha_beta,
                                        q_scale=q_scale, k_scale=k_scale, v_scale=v_scale)
    o = ref_gated_rms_norm(o.reshape(-1, dv), z.reshape(-1, dv), norm_weight, eps)
    return o.reshape(b, tokens, value_dim)
