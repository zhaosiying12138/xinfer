"""Fused GDN SiLU + Q/K L2 norm epilogue wrapper (``gdn_silu_qkv_norm`` TileLang kernel)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from xinfer.ops.backends.ascend._aot import launch as _launch


def _silu_qkv_torch(x2, tokens, hk, hv, dk, dv):
    qk_in = x2[:, :2 * hk * dk]
    s_qk = F.silu(qk_in).float().view(tokens, 2 * hk, dk)
    rstd = torch.rsqrt((s_qk * s_qk).sum(dim=-1, keepdim=True) + 1e-6)
    q = (s_qk[:, :hk] * rstd[:, :hk]).to(torch.bfloat16).contiguous()
    k = (s_qk[:, hk:] * rstd[:, hk:]).to(torch.bfloat16).contiguous()
    v = F.silu(x2[:, 2 * hk * dk:2 * hk * dk + hv * dv]).to(torch.bfloat16).contiguous().view(tokens, hv, dv)
    return q, k, v


def silu_qkv_norm(x_t, tokens, hk, hv, dk, dv):
    """Return contiguous BF16 ``(q, k, v)`` of shapes ``(tokens, hk, dk)``, ``(tokens, hk, dk)``, ``(tokens, hv, dv)``.

    Accepts ``x_t`` as 2-D ``(tokens, ldx)`` or 3-D ``(1, tokens, ldx)`` rows
    ``[Q (hk*dk) | K (hk*dk) | V (hv*dv)]`` with ``ldx >= 2*hk*dk + hv*dv`` and ``stride(-1) == 1``.
    ``None`` is returned only for fundamental device/dtype/layout mismatches.
    """
    if x_t is None or x_t.device.type != "npu" or x_t.dtype != torch.bfloat16:
        return None
    if tokens <= 0 or hk <= 0 or hv <= 0 or dk <= 0 or dv <= 0:
        return None
    if x_t.dim() == 3:
        if x_t.shape[0] != 1:
            return None
        x2 = x_t[0]
    elif x_t.dim() == 2:
        x2 = x_t
    else:
        return None
    row_need = 2 * hk * dk + hv * dv
    if x2.dim() != 2 or x2.shape[0] != tokens or x2.shape[1] < row_need or x2.stride(-1) != 1:
        return None
    if (x2.stride(-2) * x2.element_size()) % 32 != 0:
        x2 = x2.contiguous()
    ldx = x2.stride(-2)
    if dk % 32 != 0 or dk > 2048 or (hv * dv) % 32 != 0:
        return _silu_qkv_torch(x2, tokens, hk, hv, dk, dv)
    q = torch.empty((tokens, hk, dk), dtype=torch.bfloat16, device=x2.device)
    k = torch.empty((tokens, hk, dk), dtype=torch.bfloat16, device=x2.device)
    v = torch.empty((tokens, hv, dv), dtype=torch.bfloat16, device=x2.device)
    if not _launch(
        "gdn_silu_qkv_norm",
        (q.view(-1), k.view(-1), v.view(-1), x2),
        (tokens, hk, hv, dk, dv, ldx),
    ):
        return None
    return q, k, v
