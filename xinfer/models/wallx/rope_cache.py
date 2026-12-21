"""Bounded LRU M-RoPE rotary table derivation and lookup for Qwen3.5 VLA backbones.

Cross-platform (CUDA & Ascend): derives compact FP32 ``(cos, sin)`` ``[B, L, rotary_dim // 2]``
tables on the engine's upload stream before stage graph replay, keyed by CPU position IDs
(zero device-to-host synchronization) and invalidated automatically if ``inv_freq`` is
replaced or mutated.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping
from typing import Any

import torch

_ROPE_TABLE_CACHE_MAX = 128


class RopeTableCache:
    """Per-model bounded LRU cache for pre-derived compact M-RoPE ``(cos, sin)`` tables."""

    def __init__(self, max_entries: int = _ROPE_TABLE_CACHE_MAX) -> None:
        self._max_entries = max_entries
        self._cache: OrderedDict[tuple, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._freq_obj: torch.Tensor | None = None
        self._freq_version: int | None = None

    def get_or_build(
        self,
        inv_freq: torch.Tensor,
        geometry: Any,
        positions_cpu: torch.Tensor,
        positions_dev: torch.Tensor,
        builder: Callable[[torch.Tensor, torch.Tensor, Any], tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        version = None if inv_freq.is_inference() else inv_freq._version
        if self._freq_obj is not inv_freq or self._freq_version != version:
            self._cache.clear()
            self._freq_obj = inv_freq
            self._freq_version = version
        half = geometry.rotary_dim // 2
        key = (
            positions_dev.device,
            positions_cpu.dtype,
            tuple(positions_cpu.shape),
            positions_cpu.contiguous().numpy().tobytes(),
            half,
            tuple(geometry.mrope_section),
        )
        pair = self._cache.get(key)
        if pair is not None:
            self._cache.move_to_end(key)
            return pair
        cos, sin = builder(inv_freq, positions_dev, geometry.mrope_section)
        pair = (cos[:, :, 0, :half].contiguous(), sin[:, :, 0, :half].contiguous())
        if len(self._cache) >= self._max_entries:
            self._cache.popitem(last=False)
        self._cache[key] = pair
        return pair

    def derive_inputs(
        self,
        rope_inputs: Mapping[str, tuple[str, str]],
        inv_freq: torch.Tensor,
        geometry: Any,
        cpu_tensors: Mapping[str, Any],
        dev_inputs: Mapping[str, Any],
        builder: Callable[[torch.Tensor, torch.Tensor, Any], tuple[torch.Tensor, torch.Tensor]],
    ) -> dict[str, torch.Tensor] | None:
        out: dict[str, torch.Tensor] = {}
        for pos_key, (cos_key, sin_key) in rope_inputs.items():
            pos_cpu, pos_dev = cpu_tensors.get(pos_key), dev_inputs.get(pos_key)
            if pos_cpu is not None and pos_dev is not None:
                out[cos_key], out[sin_key] = self.get_or_build(inv_freq, geometry, pos_cpu, pos_dev, builder)
        return out or None


def resolve_compact_rope(
    x: Mapping[str, Any],
    rope_inputs: Mapping[str, tuple[str, str]],
    positions_key: str,
    inv_freq: torch.Tensor,
    geometry: Any,
    builder: Callable[[torch.Tensor, torch.Tensor, Any], tuple[torch.Tensor, torch.Tensor]],
    *,
    length: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return compact FP32 ``(cos, sin)`` ``[B, L, rotary_dim // 2]`` from pre-derived inputs or compute them."""
    cos_key, sin_key = rope_inputs[positions_key]
    if cos_key in x and sin_key in x:
        cos, sin = x[cos_key], x[sin_key]
        if length is None or cos.shape[1] == length:
            return cos, sin
        if cos.shape[1] > length:
            return cos[:, :length].contiguous(), sin[:, :length].contiguous()
    positions = x[positions_key]
    if length is not None and positions.shape[-1] != length:
        positions = positions[:, :, :length]
    half = geometry.rotary_dim // 2
    cos, sin = builder(inv_freq, positions, geometry.mrope_section)
    return cos[:, :, 0, :half].contiguous(), sin[:, :, 0, :half].contiguous()
