"""Ascend 950DT HiFloat8 (HiF8) backend operators (CANN 9.3.0 / TorchNPU)."""

from __future__ import annotations

from xinfer.ops.backends.ascend.hifp8 import attn, matmul, ops

__all__ = ["attn", "matmul", "ops"]
