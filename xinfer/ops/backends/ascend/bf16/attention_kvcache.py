"""Unified split-KV cache attention on Ascend 950DT (aligned with CUDA ``attention_kvcache``).

Serves both ``prefix_kvcache_attention`` (``gate=None``) and ``gated_kvcache_attention``
(``gate`` provided, fused exact two-rounding RNE ``bf16(bf16(attn) * bf16(sigmoid(gate)))``)
across arbitrary batch sizes ``B >= 1``, query lengths ``M >= 1``, and KV cache lengths
``L >= 1`` over the compiled head configurations ``(16, 2, 128)`` and ``(8, 2, 256)``.
"""

from __future__ import annotations

import math
import struct
from numbers import Integral, Real
from threading import Lock

import torch

from xinfer.ops.backends.ascend import _native

KVCACHE_HEADS: dict[tuple[int, int, int], int] = {
    (16, 2, 128): 65,
    (8, 2, 256): 33,
}
KEY_TILE = 128
M_BLOCK = 16

_ENTRIES: dict[str, tuple] = {}
_WARMED_DEVICES: set[int | None] = set()
_LOCK = Lock()
_WARMUP_LOCK = Lock()  # Warmup may need to acquire the C-ABI entry lock.


def _device_ok(q: torch.Tensor) -> bool:
    return q.device.type == "npu"


def _scale_bits(scale: float) -> int:
    return struct.unpack("<q", struct.pack("<f", float(scale)) + bytes(4))[0]


def attention_kvcache_takes(q: torch.Tensor, k_cache: torch.Tensor) -> bool:
    """Whether ``(q, k_cache)`` matches a compiled head configuration of ``attention_kvcache``."""
    if (
        q.ndim != 4
        or k_cache.ndim != 4
        or q.dtype != torch.bfloat16
        or k_cache.dtype != torch.bfloat16
        or not _device_ok(q)
        or k_cache.device != q.device
    ):
        return False
    b, m, heads, d = q.shape
    cache_rows, kv_heads = k_cache.shape[1], k_cache.shape[2]
    return (
        (heads, kv_heads, d) in KVCACHE_HEADS
        and b >= 1
        and m >= 1
        and cache_rows >= 1
        and k_cache.shape[0] == b
        and k_cache.shape[3] == d
    )


def kvcache_layout_ok(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    prefix_len: torch.Tensor,
    new_pos: int | None = None,
    *,
    gate: torch.Tensor | None = None,
    flash_mask: torch.Tensor | None = None,
    softmax_scale: float | None = None,
) -> bool:
    """Whether all operands satisfy ``attention_kvcache``'s device, dtype, and layout contract."""
    if not attention_kvcache_takes(q, k_cache) or v_cache.shape != k_cache.shape:
        return False
    b, m, heads, d = q.shape
    cache_rows, kv_heads = k_cache.shape[1], k_cache.shape[2]
    if not all(
        t.dtype == torch.bfloat16 and t.device == q.device and t.stride(-1) == 1 for t in (q, k_cache, v_cache)
    ):
        return False
    if (
        prefix_len.dtype != torch.int32
        or prefix_len.device != q.device
        or tuple(prefix_len.shape) != (b,)
        or not prefix_len.is_contiguous()
    ):
        return False
    if new_pos is not None and (
        not isinstance(new_pos, Integral) or isinstance(new_pos, bool) or not 0 <= int(new_pos) <= cache_rows - m
    ):
        return False
    if softmax_scale is not None and (
        not isinstance(softmax_scale, Real)
        or isinstance(softmax_scale, bool)
        or not math.isfinite(float(softmax_scale))
        or float(softmax_scale) <= 0
    ):
        return False
    if gate is not None and (
        gate.dtype != torch.bfloat16
        or gate.device != q.device
        or tuple(gate.shape) != (b, m, heads * d)
        or gate.stride(-1) != 1
    ):
        return False
    return flash_mask is None or (
        flash_mask.dtype == torch.int32
        and flash_mask.device == q.device
        and tuple(flash_mask.shape) in ((b, 1, cache_rows, 2), (b, kv_heads, cache_rows, 2))
        and flash_mask.stride(-1) == 1
    )


def _entry(name: str, n_ptr: int, n_scalars: int):
    with _LOCK:
        pair = _ENTRIES.get(name)
        if pair is None:
            lib = _native.core_library()
            if lib is None:
                return None
            pair = _native.aot_entry(lib, name, n_ptr, n_scalars)
            if pair is None:
                raise ValueError(f"{name} is not included in this native build")
            _ENTRIES[name] = pair
        return pair


def _launch(name: str, tensors: tuple[torch.Tensor, ...], scalars: tuple[int, ...]) -> None:
    if _native.launch_kernel(name, tensors, scalars):
        return
    pair = _entry(name, len(tensors), len(scalars))
    if pair is None:
        raise RuntimeError(f"{name}: Ascend kernel library is not loaded")
    _native.launch(pair, tensors, scalars)


def _warmup_device(device: torch.device) -> None:
    idx = torch.npu.current_device() if (device.index is None and device.type == "npu") else device.index
    if idx in _WARMED_DEVICES:
        return
    if _native.capturing(device):
        raise RuntimeError("attention_kvcache must run once eagerly before NPU graph capture")
    if device.type != "npu":
        return
    with _WARMUP_LOCK:
        if idx in _WARMED_DEVICES:
            return
        with torch.npu.device(device):
            for (heads, kv_heads, d), pair_rows in KVCACHE_HEADS.items():
                scan_name = f"attention_kvcache_scan_h{heads}_kv{kv_heads}_d{d}"
                red_name = f"attention_kvcache_reduce_h{heads}_kv{kv_heads}_d{d}"
                q_w = torch.zeros((M_BLOCK, heads * d), dtype=torch.bfloat16, device=device)
                k_w = torch.zeros((kv_heads * KEY_TILE, d), dtype=torch.bfloat16, device=device)
                pl_w = torch.zeros((1,), dtype=torch.int32, device=device)
                p_w = torch.empty((kv_heads * 2, pair_rows, d), dtype=torch.float32, device=device)
                o_w = torch.empty((M_BLOCK, heads * d), dtype=torch.bfloat16, device=device)
                sb = _scale_bits(d**-0.5)
                scan_scalars = (
                    1, M_BLOCK, 1, KEY_TILE, 1, -1, M_BLOCK, heads * d, M_BLOCK, heads * M_BLOCK, 0, 0, 1, 0, sb,
                )
                red_scalars = (1, M_BLOCK, 1, 1, 0, M_BLOCK, heads * d, M_BLOCK)
                for _ in range(2):
                    _launch(scan_name, (q_w, q_w, k_w, k_w, pl_w, pl_w, p_w), scan_scalars)
                    _launch(red_name, (p_w, o_w, o_w), red_scalars)
            torch.npu.synchronize(device)
        _WARMED_DEVICES.add(idx)


def _partials_buffer(total_pairs: int, pair_rows: int, d: int, device: torch.device) -> torch.Tensor:
    nbytes = total_pairs * pair_rows * d * 4
    stream = torch.npu.current_stream(device).npu_stream
    key = ("attention_kvcache", device.index, stream)
    buf = _native._scratch.get(key)
    if (buf is not None and buf.numel() >= nbytes) or not _native.capturing(device):
        raw = _native.scratch("attention_kvcache", nbytes, device)
        return raw[:nbytes].view(torch.float32).view(total_pairs, pair_rows, d)
    return torch.empty((total_pairs, pair_rows, d), dtype=torch.float32, device=device)


def attention_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    prefix_len: torch.Tensor,
    new_pos: int | None = None,
    flash_mask: torch.Tensor | None = None,
    softmax_scale: float | None = None,
    gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Attention of ``q`` ``[B, M, H, D]`` over ``k_cache`` / ``v_cache`` ``[B, L, H_kv, D]`` -> BF16 ``[B, M, H*D]``.

    Mirrors ``xinfer.ops.backends.cuda.attn.attention_kvcache``:
    - ``prefix_len``: int32 ``[B]`` on ``q.device``.
    - ``new_pos``: integer append offset ``0 <= new_pos <= L - M``, or ``None``.
    - ``flash_mask``: optional int32 ``[B, 1 | H_kv, L, 2]`` holding ``(LTS, UTE)`` per key column.
    - ``softmax_scale``: defaults to ``1 / sqrt(D)``.
    - ``gate``: optional BF16 ``[B, M, H * D]``; applies exact two-rounding RNE
      ``bf16(bf16(attn) * bf16(sigmoid(gate)))``.
    """
    if not kvcache_layout_ok(
        q,
        k_cache,
        v_cache,
        prefix_len,
        new_pos,
        gate=gate,
        flash_mask=flash_mask,
        softmax_scale=softmax_scale,
    ):
        raise ValueError(
            f"attention_kvcache: unsupported layout for q {tuple(q.shape)} over cache {tuple(k_cache.shape)}"
        )

    b, m, heads, d = q.shape
    cache_rows, kv_heads = int(k_cache.shape[1]), int(k_cache.shape[2])
    pair_rows = KVCACHE_HEADS[(heads, kv_heads, d)]
    if out is None:
        out = torch.empty((b, m, heads * d), dtype=torch.bfloat16, device=q.device)
    elif (
        out.dtype != torch.bfloat16
        or out.device != q.device
        or tuple(out.shape) != (b, m, heads * d)
        or not out.is_contiguous()
    ):
        raise ValueError(f"attention_kvcache: out must be contiguous BF16 {(b, m, heads * d)} on {q.device}")

    _warmup_device(q.device)
    is_npu = q.device.type == "npu"

    if cache_rows < KEY_TILE:
        k_pad = torch.zeros((b, kv_heads, KEY_TILE, d), dtype=torch.bfloat16, device=q.device)
        v_pad = torch.zeros((b, kv_heads, KEY_TILE, d), dtype=torch.bfloat16, device=q.device)
        k_pad[:, :, :cache_rows, :].copy_(k_cache.transpose(1, 2))
        v_pad[:, :, :cache_rows, :].copy_(v_cache.transpose(1, 2))
        k_bnsd = k_pad.view(b * kv_heads * KEY_TILE, d)
        v_bnsd = v_pad.view(b * kv_heads * KEY_TILE, d)
        fm_heads = 1 if flash_mask is None else int(flash_mask.shape[1])
        fm_pad = torch.zeros((b, fm_heads, KEY_TILE, 2), dtype=torch.int32, device=q.device)
        if flash_mask is None:
            fm_pad[:, :, :cache_rows, 0] = m
        else:
            fm_pad[:, :, :cache_rows, :].copy_(flash_mask)
        fm_use = fm_pad
        eff_keys = KEY_TILE
    else:
        kt_view, vt_view = k_cache.transpose(1, 2), v_cache.transpose(1, 2)
        kt_ok = kt_view.is_contiguous() and (not is_npu or kt_view.data_ptr() % 32 == 0)
        vt_ok = vt_view.is_contiguous() and (not is_npu or vt_view.data_ptr() % 32 == 0)
        k_c = kt_view if kt_ok else kt_view.contiguous()
        v_c = vt_view if vt_ok else vt_view.contiguous()
        k_bnsd = k_c.view(b * kv_heads * cache_rows, d)
        v_bnsd = v_c.view(b * kv_heads * cache_rows, d)
        fm_use = flash_mask
        eff_keys = cache_rows

    m_tiles = (m + M_BLOCK - 1) // M_BLOCK
    m_pad = m_tiles * M_BLOCK
    q_hm_view = q.transpose(1, 2)
    q_aligned = not is_npu or q.data_ptr() % 32 == 0
    if (
        m == m_pad
        and q_aligned
        and q.stride(3) == 1
        and q.stride(2) == d
        and q.stride(1) >= heads * d
        and q.stride(1) % 16 == 0
        and (b == 1 or q.stride(0) % q.stride(1) == 0)
    ):
        q_buf = q
        q_pitch = int(q.stride(1))
        q_sb = int(q.stride(0) // q_pitch) if b > 1 else m_pad
        q_total_rows = max((b - 1) * q_sb + m_pad, M_BLOCK)
        q_hm_total_rows = heads * m_pad
        q_is_bnsd = 0
    elif m == m_pad and q_aligned and q_hm_view.is_contiguous():
        q_buf = q_hm_view
        q_pitch = heads * d
        q_sb = m_pad
        q_total_rows = M_BLOCK
        q_hm_total_rows = b * heads * m_pad
        q_is_bnsd = 1
    else:
        q_pad = torch.empty((b, m_pad, heads, d), dtype=torch.bfloat16, device=q.device)
        q_pad[:, :m, :, :].copy_(q)
        if m < m_pad:
            q_pad[:, m:, :, :].zero_()
        q_buf = q_pad
        q_pitch = heads * d
        q_sb = m_pad
        q_total_rows = b * m_pad
        q_hm_total_rows = heads * m_pad
        q_is_bnsd = 0

    if fm_use is None:
        has_mask = 0
        fm_tensor = prefix_len
        fm_b_stride = 1
        fm_h_stride = 0
    else:
        has_mask = 1
        fm_tensor = (
            fm_use
            if (fm_use.is_contiguous() and (not is_npu or fm_use.data_ptr() % 32 == 0))
            else fm_use.contiguous()
        )
        fm_h_stride = 0 if fm_tensor.shape[1] == 1 else eff_keys
        fm_b_stride = int(fm_tensor.shape[1]) * eff_keys

    if gate is None:
        has_gate = 0
        g_buf = out
        g_total_rows = M_BLOCK
        g_pitch = heads * d
        g_sb = m_pad
    elif (
        m == m_pad
        and (not is_npu or gate.data_ptr() % 32 == 0)
        and gate.stride(2) == 1
        and gate.stride(1) >= heads * d
        and gate.stride(1) % 16 == 0
        and (b == 1 or gate.stride(0) % gate.stride(1) == 0)
    ):
        has_gate = 1
        g_buf = gate
        g_pitch = int(gate.stride(1))
        g_sb = int(gate.stride(0) // g_pitch) if b > 1 else m_pad
        g_total_rows = max((b - 1) * g_sb + m_pad, M_BLOCK)
    else:
        has_gate = 1
        g_pad = torch.empty((b, m_pad, heads * d), dtype=torch.bfloat16, device=q.device)
        g_pad[:, :m, :].copy_(gate)
        if m < m_pad:
            g_pad[:, m:, :].zero_()
        g_buf = g_pad
        g_pitch = heads * d
        g_sb = m_pad
        g_total_rows = b * m_pad

    chunks = (eff_keys + KEY_TILE - 1) // KEY_TILE
    total_pairs = b * m_tiles * kv_heads * 2 * chunks
    pbuf = _partials_buffer(total_pairs, pair_rows, d, q.device)
    scale = (1.0 / math.sqrt(d)) if softmax_scale is None else float(softmax_scale)
    sb = _scale_bits(scale)
    npos = -1 if new_pos is None else int(new_pos)

    scan_name = f"attention_kvcache_scan_h{heads}_kv{kv_heads}_d{d}"
    red_name = f"attention_kvcache_reduce_h{heads}_kv{kv_heads}_d{d}"
    _launch(
        scan_name,
        (q_buf, q_buf, k_bnsd, v_bnsd, fm_tensor, prefix_len, pbuf),
        (
            b,
            m,
            m_tiles,
            eff_keys,
            chunks,
            npos,
            q_total_rows,
            q_pitch,
            q_sb,
            q_hm_total_rows,
            q_is_bnsd,
            has_mask,
            fm_b_stride,
            fm_h_stride,
            sb,
        ),
    )
    _launch(
        red_name,
        (pbuf, out, g_buf),
        (b, m, m_tiles, chunks, has_gate, g_total_rows, g_pitch, g_sb),
    )
    return out
