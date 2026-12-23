"""Fused GDN beta and log-decay epilogue wrapper (``gdn_beta_decay`` TileLang kernel)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from xinfer.ops.backends.ascend import _native
from xinfer.ops.backends.ascend._aot import launch as _launch


def _beta_decay_torch(z2, A_log, dt_bias, tokens, hv, dv):
    b_off = hv * dv
    b = z2[:, b_off:b_off + hv]
    a = z2[:, b_off + hv:b_off + 2 * hv]
    beta = torch.sigmoid(b.float()).to(torch.bfloat16)
    g = (-A_log.float().exp() * F.softplus(a.float() + dt_bias.float())).to(torch.float32)
    return beta.contiguous(), g.contiguous()


def beta_decay(zba, A_log, dt_bias, tokens, hv, dv):
    """Return ``(beta [tokens, hv] BF16, g [tokens, hv] FP32)`` from ``[z | b | a]`` rows.

    Accepts ``zba`` as 2-D ``(tokens, ldz)`` or 3-D ``(1, tokens, ldz)`` with ``b`` at
    column ``hv*dv`` and ``a`` at ``hv*dv + hv``. Returns ``None`` only on fundamental
    device/dtype/layout mismatches; any positive ``hv``/``tokens`` is supported.
    """
    if zba is None or A_log is None or dt_bias is None:
        return None
    if zba.device.type != "npu" or zba.dtype != torch.bfloat16:
        return None
    if tokens <= 0 or hv <= 0 or dv <= 0:
        return None
    if zba.dim() == 3:
        if zba.shape[0] != 1:
            return None
        z2 = zba[0]
    elif zba.dim() == 2:
        z2 = zba
    else:
        return None
    b_off = hv * dv
    if z2.dim() != 2 or z2.shape[0] != tokens or z2.shape[1] < b_off + 2 * hv or z2.stride(-1) != 1:
        return None
    if A_log.numel() != hv or dt_bias.numel() != hv or A_log.device != z2.device or dt_bias.device != z2.device:
        return None
    if (z2.stride(-2) * z2.element_size()) % 32 != 0:
        z2 = z2.contiguous()
    ldz = z2.stride(-2)
    if hv < 8:
        return _beta_decay_torch(z2, A_log.reshape(hv), dt_bias.reshape(hv), tokens, hv, dv)
    dt_f32 = _native.derived("gdn_dt_f32", dt_bias, lambda: dt_bias.float().contiguous())
    premul = _native.derived("gdn_premul_exp", A_log, lambda: (-A_log.float().exp()).contiguous())
    beta = torch.empty((tokens, hv), dtype=torch.bfloat16, device=z2.device)
    g = torch.empty((tokens, hv), dtype=torch.float32, device=z2.device)
    if not _launch("gdn_beta_decay", (beta.view(-1), g.view(-1), z2, dt_f32, premul), (tokens, hv, b_off, ldz)):
        return None
    return beta, g
