"""Fused GDN gated RMSNorm epilogue wrapper (``gdn_gated_rmsnorm`` TileLang kernel)."""

from __future__ import annotations

import struct

import torch
import torch.nn.functional as F

from xinfer.ops.backends.ascend._aot import launch as _launch


def _gated_rms_torch(raw_flat, z2, norm_weight, tokens, hv, dv, eps):
    h = raw_flat.view(tokens, hv, dv).float()
    rstd = torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps)
    nb = (h * rstd).to(torch.bfloat16)
    wn = norm_weight * nb
    gate = F.silu(z2[:, : hv * dv].reshape(tokens, hv, dv).float())
    return (wn * gate).to(torch.bfloat16).view(1, tokens, hv * dv).contiguous()


def gated_rms_norm(raw_out, z_view, norm_weight, tokens, hv, dv, eps):
    """Return ``(1, tokens, hv*dv)`` BF16 gated RMSNorm output over strided ``z_view`` rows.

    ``raw_out`` is BF16 with ``tokens*hv*dv`` elements; ``z_view`` is 2-D ``(tokens, ldz)`` or
    3-D ``(1, tokens, ldz)`` with at least ``hv*dv`` contiguous columns per row. ``norm_weight``
    is BF16 of length ``dv``. Returns ``None`` only for fundamental capability/layout mismatches.
    """
    if raw_out is None or z_view is None or norm_weight is None:
        return None
    if tokens <= 0 or hv <= 0 or dv <= 0:
        return None
    if raw_out.device.type != "npu" or z_view.device.type != "npu" or norm_weight.device != raw_out.device:
        return None
    if raw_out.dtype != torch.bfloat16 or z_view.dtype != torch.bfloat16:
        return None
    if raw_out.numel() != tokens * hv * dv or norm_weight.numel() != dv:
        return None
    if z_view.dim() == 3:
        if z_view.shape[0] != 1:
            return None
        z2 = z_view[0]
    elif z_view.dim() == 2:
        z2 = z_view
    else:
        return None
    if z2.dim() != 2 or z2.shape[0] != tokens or z2.shape[1] < hv * dv or z2.stride(-1) != 1:
        return None
    if (z2.stride(-2) * z2.element_size()) % 32 != 0:
        z2 = z2.contiguous()
    ldz = z2.stride(-2)
    nw = norm_weight.to(torch.bfloat16).contiguous().reshape(dv)
    raw_flat = raw_out.contiguous().view(-1)
    if dv % 32 != 0 or dv > 2048:
        return _gated_rms_torch(raw_flat, z2, nw, tokens, hv, dv, float(eps))
    out = torch.empty((1, tokens, hv * dv), dtype=torch.bfloat16, device=raw_out.device)
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    inv_dv_bits = struct.unpack("<I", struct.pack("<f", 1.0 / float(dv)))[0]
    if not _launch(
        "gdn_gated_rmsnorm",
        (out.view(-1), raw_flat, z2, nw),
        (tokens, hv, dv, ldz, eps_bits, inv_dv_bits),
    ):
        return None
    return out
