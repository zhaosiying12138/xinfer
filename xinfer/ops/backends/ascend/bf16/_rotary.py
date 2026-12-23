"""General CANN ``torch_npu.npu_rotary_mul`` helpers for ``ascend.rope`` and ``ascend._mxfp8``."""

from __future__ import annotations

import torch

try:
    import torch_npu
except ImportError:  # CPU-only installs import this module without NPU runtime
    torch_npu = None


def has_npu_rotary() -> bool:
    return callable(getattr(torch_npu, "npu_rotary_mul", None)) if torch_npu is not None else False


def expand_rotary_tables(
    cos: torch.Tensor, sin: torch.Tensor, half: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the compact angles in FP32 when expanding them to ``[B|1, L, 1, 2*half]``."""
    c = cos[None, :, :half] if cos.ndim == 2 else cos[..., :half]
    s = sin[None, :, :half] if sin.ndim == 2 else sin[..., :half]
    return (
        torch.cat((c, c), dim=-1).unsqueeze(-2).float(),
        torch.cat((s, s), dim=-1).unsqueeze(-2).float(),
    )


def _rotate_prefix(x: torch.Tensor, c2: torch.Tensor, s2: torch.Tensor, rot: int) -> torch.Tensor:
    # Rounding the angles before the subtraction loses small differences between sine and cosine.
    rx = torch_npu.npu_rotary_mul(x[..., :rot].float(), c2, s2, rotary_mode="half").to(x.dtype)
    if rot == x.shape[-1]:
        return rx
    return torch.cat((rx, x[..., rot:]), dim=-1)


def npu_rope_full(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply half-split RoPE to ``q [B, L, H, D]`` and ``k [B, L, KV, D]`` via ``npu_rotary_mul``."""
    rot = int(rotary_dim)
    c2, s2 = expand_rotary_tables(cos, sin, rot // 2)
    return _rotate_prefix(q, c2, s2, rot).contiguous(), _rotate_prefix(k, c2, s2, rot).contiguous()


def npu_packed_qkv_rope(
    y: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, num_heads: int, head_dim: int
) -> torch.Tensor:
    """Apply half-split RoPE to packed ``[Q | K | V]`` ``[M, 3 * num_heads * head_dim]``."""
    m, half = y.shape[0], cos.shape[-1]
    qk_cols = 2 * num_heads * head_dim
    c2, s2 = expand_rotary_tables(cos, sin, half)
    qk = _rotate_prefix(y[:, :qk_cols].view(1, m, 2 * num_heads, head_dim), c2, s2, 2 * half)
    return torch.cat((qk.reshape(m, qk_cols), y[:, qk_cols:]), dim=1)
