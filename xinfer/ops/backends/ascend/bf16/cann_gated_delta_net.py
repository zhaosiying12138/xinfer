"""Wall-style Gated DeltaNet prefill using the Ascend CANN chunk recurrence.

Runs pre-convolution preparation token-major (fused causal depthwise conv or
token-major transpose copy, fused Q/K square statistics and TND packing, and
fused beta + decay preparation), invokes the CANN chunk recurrence, and applies
the fused output RMSNorm + SiLU gate tail.
"""

from __future__ import annotations

import math
from threading import Lock

import torch
import torch.nn.functional as F
from xinfer.ops.backends.ascend.core import CORE
try:
    from xinfer.ops.backends.ascend.bf16 import (
        gdn_beta_decay as _beta_mod,
        gdn_gated_rms_norm as _grn_mod,
        gdn_silu_qkv_norm as _sqn_mod,
    )
except ImportError:
    _beta_mod = None
    _grn_mod = None
    _sqn_mod = None


def _square_cast_qksq(x_t, tokens, two_hk, dk):
    try:
        from xinfer.ops.backends.ascend.bf16 import square_cast
    except (ImportError, OSError):
        return None
    else:
        return square_cast.qksq(x_t, tokens, two_hk, dk)


def _square_cast_rawsq(out, tokens, hv, dv):
    try:
        from xinfer.ops.backends.ascend.bf16 import square_cast
    except (ImportError, OSError):
        return None
    else:
        return square_cast.rawsq(out, tokens, hv, dv)


class CannGatedDeltaNet:
    """B1 BF16 prefill with causal convolution and gated RMSNorm around ACLNN.

    Call once eagerly for each device, stream, and shape before capturing it.
    The instance owns the caller buffers referenced by the graph. Retain it
    until all submitted work has finished and its graphs have been destroyed.
    Unsupported inputs raise. This route never clamps the input gate values;
    the caller must qualify their range on the deployed CANN version.
    """

    def __init__(self):
        self._query = CORE.gdr_cann_chunk_workspace_size
        self._launch = CORE.gdr_cann_chunk
        self._buffers = {}
        self._ones = {}
        self._lock = Lock()

    def _unit(self, device, dtype):
        key = (device, dtype)
        unit = self._ones.get(key)
        if unit is None:
            unit = torch.ones((), device=device, dtype=dtype)
            self._ones[key] = unit
        return unit

    def _run_chunk_core(
        self,
        qkv,
        zba,
        conv_weight,
        A_log,
        dt_bias,
        norm_weight,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        eps,
    ):
        """Run conv1d + QK norm + beta/decay + CANN chunk recurrence; return ``(out, z, tokens, hv, dv)``.

        ``zba`` may be either packed ``[1, T, Hv*(Dv+2)]`` or a ``(z, ba)`` tuple of
        ``([1, T, Hv*Dv], [1, T, 2*Hv])`` to avoid concatenating split GDN projections.
        """
        hk, hv, dk, dv = num_k_heads, num_v_heads, head_k_dim, head_v_dim
        if (
            qkv.ndim != 3
            or qkv.shape[0] != 1
            or qkv.shape[1] < 1
            or qkv.device.type != "npu"
            or qkv.dtype != torch.bfloat16
            or hk != 16
            or hv not in (16, 32)
            or (dk, dv) != (128, 128)
        ):
            raise ValueError("CANN GDN requires B1 BF16 NPU input, Hk16/Hv16 or32 and D128")
        tokens, channels = qkv.shape[1:]
        zba_tuple = isinstance(zba, tuple)
        if zba_tuple:
            if len(zba) != 2 or zba[0].shape != (1, tokens, hv * dv) or zba[1].shape != (1, tokens, 2 * hv):
                raise ValueError("CANN GDN received an unexpected (z, ba) tuple shape")
            z_tensors = zba
        else:
            if zba.shape != (1, tokens, hv * (dv + 2)):
                raise ValueError("CANN GDN received an unexpected packed layout or weight shape")
            z_tensors = (zba,)
        if (
            channels != 2 * hk * dk + hv * dv
            or conv_weight.ndim != 2
            or conv_weight.shape[0] != channels
            or conv_weight.shape[1] < 1
            or A_log.shape != (hv,)
            or dt_bias.shape != (hv,)
            or norm_weight.shape != (dv,)
        ):
            raise ValueError("CANN GDN received an unexpected packed layout or weight shape")
        if any(
            tensor.device != qkv.device
            for tensor in (*z_tensors, conv_weight, A_log, dt_bias, norm_weight)
        ):
            raise ValueError("CANN GDN tensors must be on the same NPU device")
        if (
            any(
                tensor.dtype != torch.bfloat16
                for tensor in (*z_tensors, conv_weight, norm_weight)
            )
            or A_log.dtype not in (torch.bfloat16, torch.float32)
            or dt_bias.dtype not in (torch.bfloat16, torch.float32)
            or not math.isfinite(eps)
            or eps <= 0
        ):
            raise ValueError("CANN GDN received unsupported weight dtypes or epsilon")

        x_t = None
        try:
            from xinfer.ops.backends.ascend.bf16 import conv_gemm

            x_t = conv_gemm.conv_mixed_tokenmajor(qkv, conv_weight)
        except (ImportError, OSError):
            x_t = None

        gdn_layout_apply = hk == hv and tokens % 8 == 0 and tokens >= 8
        _qkv_fused = (
            _sqn_mod.silu_qkv_norm(x_t, tokens, hk, hv, dk, dv)
            if _sqn_mod is not None and x_t is not None else None
        )
        if _qkv_fused is not None:
            q, k, v = _qkv_fused
        if _qkv_fused is None and gdn_layout_apply:
            try:
                from xinfer.ops.backends.ascend.bf16.gdn_layout import gdrapply as _gdrapply
            except (ImportError, OSError):
                gdn_layout_apply = False
                x_t = None
            else:
                if x_t is None:
                    mixed_full = F.conv1d(
                        qkv.transpose(1, 2),
                        conv_weight[:, None, :],
                        padding=conv_weight.shape[1] - 1,
                        groups=channels,
                    )
                    x_full = mixed_full.transpose(1, 2).contiguous()
                    F.silu(x_full, inplace=True)
                    rows = x_full[0, :tokens]
                else:
                    F.silu(x_t, inplace=True)
                    rows = x_t[0]
                _sq = _square_cast_qksq(x_t, tokens, 2 * hk, dk) if x_t is not None else None
                if _sq is not None:
                    rs = torch.rsqrt(_sq.sum(dim=-1, keepdim=True) + 1e-6)
                else:
                    qk = rows[:, : 2 * hk * dk].reshape(1, tokens, 2 * hk, dk)
                    with torch.autocast("npu", dtype=qkv.dtype):
                        rs = torch.rsqrt((qk * qk).sum(dim=-1, keepdim=True) + 1e-6)
                q, k, v = _gdrapply(rows, rs.view(tokens, 2 * hk), tokens, hk, dk)
        if _qkv_fused is None and not gdn_layout_apply:
            if x_t is None:
                mixed = F.conv1d(
                    qkv.transpose(1, 2),
                    conv_weight[:, None, :],
                    padding=conv_weight.shape[1] - 1,
                    groups=channels,
                )[..., :tokens]
                x_t = mixed.transpose(1, 2).contiguous()
            F.silu(x_t, inplace=True)
            qk = x_t[:, :, : 2 * hk * dk].reshape(1, tokens, 2 * hk, dk)
            with torch.autocast("npu", dtype=qkv.dtype):
                n = qk * torch.rsqrt((qk * qk).sum(dim=-1, keepdim=True) + 1e-6)
            q = torch.empty(tokens, hk, dk, dtype=qkv.dtype, device=qkv.device)
            k = torch.empty(tokens, hk, dk, dtype=qkv.dtype, device=qkv.device)
            unit = self._unit(qkv.device, n.dtype)
            torch.mul(n[0, :, :hk], unit, out=q)
            torch.mul(n[0, :, hk:], unit, out=k)
            v = x_t[:, :, 2 * hk * dk:].reshape(tokens, hv, dv).contiguous()

        if zba_tuple:
            z, ba_src = zba
            _bg_fast = (
                _beta_mod.beta_decay(ba_src, A_log, dt_bias, tokens, hv, 0)
                if _beta_mod is not None else None
            )
            if _bg_fast is not None:
                beta, g = _bg_fast
            else:
                beta_logit, decay_logit = ba_src.split((hv, hv), dim=-1)
                beta_buf = torch.empty(1, tokens, hv, dtype=qkv.dtype, device=qkv.device)
                torch.sigmoid(beta_logit, out=beta_buf)
                beta = beta_buf[0]
                g = (-A_log.float().exp() * F.softplus(decay_logit.float() + dt_bias))[0].contiguous()
        else:
            _bg_fast = (
                _beta_mod.beta_decay(zba, A_log, dt_bias, tokens, hv, dv)
                if _beta_mod is not None else None
            )
            gdnv = None
            if (
                _bg_fast is None
                and hv == 16
                and dv == 128
                and tokens >= 2
                and tokens % 2 == 0
                and zba.stride(-1) == 1
                and zba.stride(-2) == hv * (dv + 2)
            ):
                try:
                    from xinfer.ops.backends.ascend.bf16 import gdn_vendor as _gdnv_mod
                except (ImportError, OSError):
                    gdnv = None
                else:
                    gdnv = _gdnv_mod.gdrprep(zba, A_log, dt_bias, tokens, hv, dv, qkv.dtype)
            if _bg_fast is not None:
                z = zba[..., : hv * dv]
                beta, g = _bg_fast
            elif gdnv is not None:
                z = zba[..., : hv * dv]
                beta, g = gdnv
            else:
                z, beta_logit, decay_logit = zba.split((hv * dv, hv, hv), dim=-1)
                beta_buf = torch.empty(1, tokens, hv, dtype=qkv.dtype, device=qkv.device)
                torch.sigmoid(beta_logit, out=beta_buf)
                beta = beta_buf[0]
                g = (-A_log.float().exp() * F.softplus(decay_logit.float() + dt_bias))[0].contiguous()
        out = self._launch_chunk_recurrence(q, k, v, beta, g, tokens, hk, hv, dk, dv)
        return out, z, tokens, hv, dv

    def _launch_chunk_recurrence(self, q, k, v, beta, g, tokens, hk, hv, dk, dv):
        scale = dk ** -0.5
        capture = torch.npu.is_current_stream_capturing()
        stream = torch.npu.current_stream(q.device).npu_stream
        key = (q.device, stream, tokens, hk, hv, dk, dv)
        with self._lock:
            if key not in self._buffers:
                if capture:
                    raise RuntimeError("warm up CANN GDN on this stream and shape before graph capture")
                state = q.new_zeros((1, hv, dv, dk))
                lengths = torch.full((1,), tokens, dtype=torch.int32, device=q.device)
                out = q.new_empty((tokens, hv, dv))
                final_state = torch.empty_like(state)
                size = self._query(out, final_state, q, k, v, beta, state, lengths, g, scale)
                workspace = torch.empty(size, dtype=torch.uint8, device=q.device)
                self._buffers[key] = state, lengths, out, final_state, workspace
            state, lengths, out, final_state, workspace = self._buffers[key]
            self._launch(out, final_state, workspace, q, k, v, beta, state, lengths, g, scale)
        return out

    def __call__(
        self,
        qkv,
        zba,
        conv_weight,
        A_log,
        dt_bias,
        norm_weight,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        eps,
    ):
        """Return BF16 ``[1, T, Hv*Dv]`` from packed QKV and ``[z | b | a]`` rows."""
        out, z, tokens, hv, dv = self._run_chunk_core(
            qkv, zba, conv_weight, A_log, dt_bias, norm_weight,
            num_k_heads, num_v_heads, head_k_dim, head_v_dim, eps,
        )
        _tail_fused = (
            _grn_mod.gated_rms_norm(out, z, norm_weight, tokens, hv, dv, eps)
            if _grn_mod is not None else None
        )
        if _tail_fused is not None:
            return _tail_fused
        if (
            tokens % 8 == 0
            and tokens >= 8
            and hv == 16
            and z.stride(-1) == 1
            and norm_weight.is_contiguous()
        ):
            try:
                from xinfer.ops.backends.ascend.bf16.gdn_layout import gdrtailmix as _gdrtailmix
            except (ImportError, OSError):
                pass
            else:
                gate = z.view(tokens, hv, dv).float()
                F.silu(gate, inplace=True)
                _sq2 = _square_cast_rawsq(out, tokens, hv, dv)
                if _sq2 is not None:
                    rstd = torch.rsqrt(_sq2.mean(dim=-1, keepdim=True) + eps)
                else:
                    raw = out.reshape(-1, dv).float()
                    rstd = torch.rsqrt(raw.pow(2).mean(dim=-1, keepdim=True) + eps)
                result = _gdrtailmix(
                    out.view(tokens, hv * dv), rstd.view(tokens, hv),
                    gate.view(tokens, hv * dv), norm_weight, tokens, hv, dv)
                return result.reshape(1, tokens, hv * dv)
        gate = z.view(tokens, hv, dv).float()
        F.silu(gate, inplace=True)
        raw = out.reshape(-1, dv).float()
        normed = raw * torch.rsqrt(raw.pow(2).mean(dim=-1, keepdim=True) + eps)
        normed = norm_weight * normed.to(qkv.dtype)
        result = (normed * gate.reshape(-1, dv)).to(qkv.dtype)
        return result.reshape(1, tokens, hv * dv)
