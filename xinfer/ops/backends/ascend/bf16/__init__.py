"""Ascend BF16 operator backend registration."""

from __future__ import annotations

import importlib

_MODULES = (
    "xinfer.ops.backends.ascend.bf16._torch_attn",
    "xinfer.ops.backends.ascend.bf16.norm",
    "xinfer.ops.backends.ascend.bf16.gemm",
    "xinfer.ops.backends.ascend.bf16.attn",
    "xinfer.ops.backends.ascend.bf16.rope",
    "xinfer.ops.backends.ascend.bf16.flow",
)


def register() -> None:
    """Import all BF16 Ascend operator modules to register their implementations."""
    for name in _MODULES:
        importlib.import_module(name)
