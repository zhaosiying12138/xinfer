"""Pure-PyTorch silicon-exact HiFloat8 (HiF8) reference operators.

Ascend 950DT stores HiFloat8 values as ``uint8`` bytes (CANN ``ACL_HIFLOAT8`` / ``torch_npu.hifloat8``).
Magnitude values follow the 256-entry hardware LUT (with ``0x6e = 32768.0`` max finite, ``0x6f = inf``,
``0x80 = NaN``, and ``0x81..0xff = -lut[0x01..0x7f]``), and quantization uses round-half-away-from-zero.

Scaling follows the per-tensor-first contract:
- ``per_tensor=True`` (or a 1-element static ``scale``): single FP32 scalar ``scale[1] = amax / 16.0``,
  keeping quantized magnitudes inside HiFloat8's 3-bit mantissa range ``[0.0625, 16.0]``.
- ``per_tensor=False`` with ``scale=None``: dynamic per-row/per-token ``float32[...] = amax_row / 16.0``.

NaN inputs are ignored when computing dynamic amax (all-zero / all-NaN gives ``scale_out=0.0``) and are
encoded to ``0x80`` (LUT ``NaN``); ``±Inf`` saturates to ``0x6e``/``0xee``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from xinfer.ops.layout.mxfp8 import rope_table_cos_sin
from xinfer.ops.reference.attn import gate_output, rtc_pinned_mask
from xinfer.ops.reference.conv import causal_conv1d
from xinfer.ops.reference.gemm import ACTIVATIONS, qkv_rope_epilogue as bf16_qkv_rope_epilogue
from xinfer.ops.reference.norm import (
    add_rms_norm,
    gated_rms_norm,
    l2_normalize,
    gated_residual_modulated_rms_norm,
    identity_layer_norms_,
    layer_norm_cast,
    modulated_rms_norm,
    rms_norm,
    zero_centered_rms_norm,
)

HIFLOAT8_MAX = 32768.0
HIFLOAT8_DYN_MAX = 16.0

# Exact positive 128-entry hardware LUT decoded from CANN ``npu_quant_matmul`` on Ascend 950DT.
EXACT_POS_LUT: tuple[float, ...] = (
    0.0, 2.384185791015625e-07, 4.76837158203125e-07, 9.5367431640625e-07,
    1.9073486328125e-06, 3.814697265625e-06, 7.62939453125e-06, 1.52587890625e-05,
    1.0, 1.125, 1.25, 1.375, 1.5, 1.625, 1.75, 1.875,
    2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75,
    0.5, 0.5625, 0.625, 0.6875, 0.75, 0.8125, 0.875, 0.9375,
    4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5,
    8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
    0.25, 0.28125, 0.3125, 0.34375, 0.375, 0.40625, 0.4375, 0.46875,
    0.125, 0.140625, 0.15625, 0.171875, 0.1875, 0.203125, 0.21875, 0.234375,
    16.0, 20.0, 24.0, 28.0, 32.0, 40.0, 48.0, 56.0,
    64.0, 80.0, 96.0, 112.0, 128.0, 160.0, 192.0, 224.0,
    0.0625, 0.078125, 0.09375, 0.109375, 0.03125, 0.0390625, 0.046875, 0.0546875,
    0.015625, 0.01953125, 0.0234375, 0.02734375, 0.0078125, 0.009765625, 0.01171875, 0.013671875,
    256.0, 384.0, 512.0, 768.0, 1024.0, 1536.0, 2048.0, 3072.0,
    4096.0, 6144.0, 8192.0, 12288.0, 16384.0, 24576.0, 32768.0, float("inf"),
    0.00390625, 0.005859375, 0.001953125, 0.0029296875, 0.0009765625, 0.00146484375, 0.00048828125, 0.000732421875,
    0.000244140625, 0.0003662109375, 0.0001220703125, 0.00018310546875, 6.103515625e-05, 9.1552734375e-05,
    3.0517578125e-05, 4.57763671875e-05,
)

_FINITE_POS = sorted([(v, b) for b, v in enumerate(EXACT_POS_LUT) if math.isfinite(v)], key=lambda item: item[0])
_CPU_SORTED_VALS = torch.tensor([v for v, _ in _FINITE_POS], dtype=torch.float32)
_CPU_SORTED_BYTES = torch.tensor([b for _, b in _FINITE_POS], dtype=torch.uint8)
_CPU_MIDPOINTS = 0.5 * (_CPU_SORTED_VALS[:-1] + _CPU_SORTED_VALS[1:])
_CPU_FULL_LUT = torch.tensor(
    list(EXACT_POS_LUT) + [float("nan")] + [-v for v in EXACT_POS_LUT[1:]],
    dtype=torch.float32,
)
_DEVICE_TABLES: dict[tuple[str, int | None], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device.type, device.index)
    entry = _DEVICE_TABLES.get(key)
    if entry is None:
        if device.type == "cpu":
            entry = (_CPU_MIDPOINTS, _CPU_SORTED_BYTES, _CPU_FULL_LUT)
        else:
            entry = (_CPU_MIDPOINTS.to(device), _CPU_SORTED_BYTES.to(device), _CPU_FULL_LUT.to(device))
        _DEVICE_TABLES[key] = entry
    return entry


def _resolve_scale(
    x32: torch.Tensor,
    scale: torch.Tensor | float | None,
    *,
    per_tensor: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(broadcast_scale, scale_out)`` in FP32.

    For ``per_tensor=True`` or a 1-element ``scale``, ``scale_out`` has shape ``(1,)``.
    Otherwise ``scale_out`` has shape ``x32.shape[:-1]``.
    """
    lead_shape = x32.shape[:-1]
    if scale is None:
        abs_x = torch.where(torch.isnan(x32), torch.zeros_like(x32), x32.abs())
        if per_tensor:
            scale_out = (abs_x.amax() / HIFLOAT8_DYN_MAX).reshape(1)
            safe = torch.where(scale_out > 0, scale_out, torch.ones_like(scale_out))
            return safe.view(*([1] * x32.ndim)), scale_out
        scale_out = abs_x.amax(dim=-1) / HIFLOAT8_DYN_MAX
        safe = torch.where(scale_out > 0, scale_out, torch.ones_like(scale_out))
        return safe[..., None], scale_out
    if isinstance(scale, torch.Tensor):
        s32 = scale.to(device=x32.device, dtype=torch.float32)
    else:
        s32 = torch.tensor([float(scale)], device=x32.device, dtype=torch.float32)
    if s32.numel() == 1:
        scale_out = s32.reshape(1).contiguous()
        safe = torch.where(scale_out > 0, scale_out, torch.ones_like(scale_out))
        return safe.view(*([1] * x32.ndim)), scale_out
    if per_tensor:
        raise ValueError(f"hifloat8 per_tensor=True expects a scalar scale, got shape {tuple(s32.shape)}")
    if s32.shape == lead_shape:
        scale_out = s32.contiguous()
    elif s32.ndim == 1 and x32.ndim >= 2 and s32.shape[0] == x32.reshape(-1, x32.shape[-1]).shape[0]:
        scale_out = s32.reshape(lead_shape).contiguous()
    else:
        raise ValueError(f"hifloat8 scale shape {tuple(s32.shape)} incompatible with input {tuple(x32.shape)}")
    safe = torch.where(scale_out > 0, scale_out, torch.ones_like(scale_out))
    return safe[..., None], scale_out


def _encode_scaled(scaled: torch.Tensor, midpoints: torch.Tensor, sorted_bytes: torch.Tensor) -> torch.Tensor:
    is_nan = torch.isnan(scaled)
    safe = torch.where(is_nan, torch.zeros_like(scaled), scaled)
    abs_clamped = safe.abs().clamp(max=HIFLOAT8_MAX).contiguous()
    idx = torch.bucketize(abs_clamped, midpoints, right=True)
    pos_b = sorted_bytes[idx]
    q = torch.where((safe < 0) & (pos_b != 0), pos_b | 0x80, pos_b)
    return torch.where(is_nan, torch.full_like(q, 0x80), q)


def quantize_values(
    x32: torch.Tensor,
    *,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize an FP32 ``[..., K]`` tensor to HiFloat8 ``(uint8[..., K], float32[... or 1])``."""
    if x32.ndim < 2:
        raise ValueError("hifloat8 quantize expects at least a 2D tensor")
    midpoints, sorted_bytes, _ = _tables(x32.device)
    bcast_scale, scale_out = _resolve_scale(x32, scale, per_tensor=per_tensor)
    positive = (
        (scale_out.reshape(1) > 0).view(*([1] * x32.ndim))
        if scale_out.numel() == 1
        else (scale_out[..., None] > 0)
    )
    scaled = torch.where(positive, x32 / bcast_scale, torch.zeros_like(x32))
    q = _encode_scaled(scaled, midpoints, sorted_bytes)
    q = torch.where(torch.isnan(x32), torch.full_like(q, 0x80), q)
    return q.contiguous(), scale_out


def quantize(
    x: torch.Tensor,
    *,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HiFloat8 quantization: ``(uint8[..., K], float32[... or 1])``."""
    if x.ndim < 2:
        raise ValueError("hifloat8 quantize expects at least a 2D tensor")
    return quantize_values(x.to(torch.float32), scale=scale, per_tensor=per_tensor)


def quantize_weight(
    weight: torch.Tensor,
    *,
    mode: str = "amax",
    granularity: str = "per_tensor",
    steps: int = 31,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HiFloat8 weight quantization ``[N, K] -> (uint8[N, K], float32[1] or float32[N])``.

    Supports ``granularity="per_tensor"`` (default, scalar ``float32[1]``) and ``"per_channel"``
    (row-wise ``float32[N]``), with ``mode="amax"`` or ``"mse"``.
    """
    if weight.ndim != 2:
        raise ValueError(f"hifloat8 weight quantize expects 2D [N, K], got {tuple(weight.shape)}")
    if granularity not in ("per_tensor", "per_channel"):
        raise ValueError(f"unknown hifloat8 weight granularity {granularity!r}; expected 'per_tensor' or 'per_channel'")
    per_tensor = granularity == "per_tensor"
    if mode == "amax":
        return quantize(weight, per_tensor=per_tensor)
    if mode != "mse":
        raise ValueError(f"unknown hifloat8 weight_scale_mode {mode!r}; expected 'amax' or 'mse'")
    if steps < 1:
        raise ValueError(f"hifloat8 mse weight quantization requires steps >= 1, got {steps}")

    w32 = weight.to(torch.float32)
    rows, k = w32.shape
    midpoints, sorted_bytes, full_lut = _tables(w32.device)
    alphas = torch.linspace(0.40, 1.00, steps, device=w32.device, dtype=torch.float32)

    if per_tensor:
        t_amax = w32.abs().amax()
        s_cands = (t_amax * alphas) / HIFLOAT8_DYN_MAX
        best_err = None
        best_s = s_cands[-1:]
        best_q = None
        for idx in range(steps):
            s_val = s_cands[idx : idx + 1]
            q_cand, _ = quantize_values(w32, scale=s_val, per_tensor=True)
            err = (full_lut[q_cand.to(torch.int64)] * s_val - w32).square().sum()
            if best_err is None or err < best_err:
                best_err = err
                best_s = s_val.clone()
                best_q = q_cand
        return best_q, best_s

    row_amax = w32.abs().amax(dim=-1)
    best_scales = torch.empty(rows, dtype=torch.float32, device=w32.device)
    q_out = torch.empty((rows, k), dtype=torch.uint8, device=w32.device)
    chunk = max(1, min(rows, (32 * 1024 * 1024) // max(1, steps * k * 4)))
    for start in range(0, rows, chunk):
        end = min(rows, start + chunk)
        w_c = w32[start:end]
        amax_c = row_amax[start:end]
        s_cand = (amax_c[:, None] * alphas[None, :]) / HIFLOAT8_DYN_MAX
        safe_s = torch.where(s_cand > 0, s_cand, torch.ones_like(s_cand))
        scaled = torch.where(
            s_cand[..., None] > 0, w_c[:, None, :] / safe_s[..., None], torch.zeros_like(w_c[:, None, :])
        )
        q_cand = _encode_scaled(scaled, midpoints, sorted_bytes)
        deq = full_lut[q_cand.to(torch.int64)] * s_cand[..., None]
        err = (deq - w_c[:, None, :]).square().sum(dim=-1)
        best_idx = err.argmin(dim=1)
        best_scales[start:end] = s_cand[torch.arange(end - start, device=w32.device), best_idx]
        q_out[start:end] = q_cand[torch.arange(end - start, device=w32.device), best_idx]
    return q_out, best_scales


def dequantize(q: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """HiFloat8 ``uint8 [..., K]`` + FP32 scales ``[1]`` or ``[...]`` -> FP32 ``[..., K]``."""
    if torch.is_tensor(scales) and scales.dtype == torch.int64:
        raise ValueError("hifloat8 scales must be numeric FP32 values, not packed CANN int64 qparam")
    _, _, full_lut = _tables(q.device)
    vals = full_lut[q.to(torch.int64)]
    s32 = scales.to(device=q.device, dtype=torch.float32)
    if s32.numel() == 1:
        return vals * s32.reshape(1)
    if s32.shape == q.shape[:-1]:
        return vals * s32[..., None]
    return vals * s32.reshape(q.shape[:-1])[..., None]


def gemm(
    a_q: torch.Tensor,
    a_scales: torch.Tensor,
    w_q: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """``dequant(a) @ dequant(w).T (+ bias)`` in FP32, rounded to BF16: ``[M, N]``."""
    out = dequantize(a_q, a_scales) @ dequantize(w_q, w_scales).T
    if bias is not None:
        out = out + bias.to(torch.float32)
    return out.to(torch.bfloat16)


def layer_norm_quantize(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    *,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HiFloat8 of the BF16 LayerNorm (``layer_norm_cast``): ``(uint8[M, K], float32[...])``."""
    y = layer_norm_cast(x, weight, bias, eps)
    return quantize(y.reshape(-1, x.shape[-1]), scale=scale, per_tensor=per_tensor)


def rms_norm_quantize(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HiFloat8 of the BF16 RMSNorm (``rms_norm``): ``(uint8[M, K], float32[...])``."""
    y = rms_norm(x.reshape(-1, x.shape[-1]), weight, eps)
    return quantize(y, scale=scale, per_tensor=per_tensor)


def add_rms_norm_quantize(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
):
    """``s = residual + x`` in FP32; the RMSNorm of ``s``, quantized: ``(s_out, (q[M, K], scales))``."""
    s, normed = add_rms_norm(x, residual, weight, eps)
    return s, quantize(normed.reshape(-1, x.shape[-1]), scale=scale, per_tensor=per_tensor)


def zero_centered_rms_norm_quantize(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HiFloat8 of the BF16 zero-centered RMSNorm: ``(uint8[M, K], float32[...])``."""
    y = zero_centered_rms_norm(x.reshape(-1, x.shape[-1]), weight, eps)
    return quantize(y, scale=scale, per_tensor=per_tensor)


def add_zero_centered_rms_norm_quantize(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
):
    """``s = residual + x`` in FP32; zero-centered RMSNorm of ``s``, quantized: ``(s_out, (q[M, K], scales))``."""
    s = residual.float() + x.float()
    normed = zero_centered_rms_norm(s.reshape(-1, x.shape[-1]), weight, eps).to(x.dtype)
    return s.to(x.dtype), quantize(normed, scale=scale, per_tensor=per_tensor)


def _silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return (gate / (1.0 + torch.exp(-gate))) * up


def silu_mul_quantize(
    gate_up: torch.Tensor,
    *,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HiFloat8 of ``silu(gate) * up`` computed in FP32 from BF16 ``[M, 2K] = [gate | up]``."""
    if gate_up.ndim != 2 or gate_up.shape[1] % 2:
        raise ValueError("hifloat8 silu_mul_quantize expects a 2D [M, 2K] tensor")
    g, u = gate_up.to(torch.float32).chunk(2, dim=1)
    return quantize_values(_silu_mul(g, u), scale=scale, per_tensor=per_tensor)


def gemm_epilogue(
    x,
    weight,
    bias: torch.Tensor | None = None,
    *,
    activation: str | None = None,
    residual: torch.Tensor | None = None,
    row_mask: torch.Tensor | None = None,
    out_quant: bool = False,
    out_scale: torch.Tensor | float | None = None,
    out_per_tensor: bool = False,
):
    """HiFloat8 ``x @ weight.T`` with optional bias, row mask, activation, residual, or quantized output."""
    a = dequantize(*x)
    lead = tuple(a.shape[:-1])
    m, n = a.numel() // a.shape[-1], weight[0].numel() // weight[0].shape[-1]
    if row_mask is not None:
        if row_mask.numel() != m or tuple(row_mask.shape) not in ((m,), lead):
            raise ValueError(f"row_mask shape {tuple(row_mask.shape)} incompatible with rows {m} (lead {lead})")
        a = a * row_mask.to(device=a.device, dtype=torch.float32).reshape(*lead, 1)
    y = a @ dequantize(*weight).T
    if bias is not None:
        y = y + bias.to(torch.float32)
    if activation is not None:
        y = ACTIVATIONS[activation](y)
    if out_quant:
        return quantize_values(y, scale=out_scale, per_tensor=out_per_tensor)
    if residual is None:
        return y.to(torch.bfloat16)
    if tuple(residual.shape) not in ((m, n), lead + (n,)) or residual.numel() != m * n:
        raise ValueError(f"residual shape {tuple(residual.shape)} incompatible with output lead {lead}, N {n}")
    return (y.to(torch.bfloat16).float() + residual.to(device=y.device, dtype=torch.float32).reshape(*lead, n)).to(
        torch.bfloat16
    )


def gemm_glu_quantize(
    x,
    weight,
    *,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HiFloat8 of ``silu(x @ W_gate.T) * (x @ W_up.T)`` computed in FP32."""
    y = dequantize(*x) @ dequantize(*weight).T
    n = y.shape[1] // 2
    return quantize_values(_silu_mul(y[:, :n], y[:, n:]), scale=scale, per_tensor=per_tensor)


def qkv_rope_epilogue(
    x,
    weight,
    bias: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """HiFloat8 ``[Q | K | V] = x @ W.T + bias`` with rotate-half RoPE on Q and K heads."""
    return bf16_qkv_rope_epilogue(dequantize(*x), dequantize(*weight), bias, cos, sin, num_heads,
                                  head_dim).to(torch.bfloat16)


def gemm_rope(
    a_q: torch.Tensor,
    a_scales: torch.Tensor,
    w_q: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None,
    table: torch.Tensor,
    q_dim: int,
    k_dim: int,
    head_dim: int,
) -> torch.Tensor:
    """HiFloat8 QKV GEMM with bias and RoPE applied to FP32 accumulator (``rope_pair_permutation`` weights)."""
    acc = dequantize(a_q, a_scales) @ dequantize(w_q, w_scales).T
    if bias is not None:
        acc = acc + bias.to(torch.float32)
    m = acc.shape[0]
    rot, half = q_dim + k_dim, head_dim // 2
    cos, sin = rope_table_cos_sin(table)
    c, s = cos[:, None, :], sin[:, None, :]
    pairs = acc[:, :rot].reshape(m, rot // head_dim, half, 2)
    a, b = pairs[..., 0], pairs[..., 1]
    roped = torch.cat((a * c - b * s, b * c + a * s), dim=-1).reshape(m, rot)
    return torch.cat((roped, acc[:, rot:]), dim=1).to(torch.bfloat16)


def gemm_silu_mul(
    a_q: torch.Tensor,
    a_scales: torch.Tensor,
    w_q: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """HiFloat8 Gate/up GEMM (``gate_up_interleave`` weights) -> ``silu(gate) * up`` ``[M, N/2]`` BF16."""
    acc = dequantize(a_q, a_scales) @ dequantize(w_q, w_scales).T
    if bias is not None:
        acc = acc + bias.to(torch.float32)
    return _silu_mul(acc[:, 0::2], acc[:, 1::2]).to(torch.bfloat16)


def gemm_residual(
    a_q: torch.Tensor,
    a_scales: torch.Tensor,
    w_q: torch.Tensor,
    w_scales: torch.Tensor,
    residual: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """``a @ w.T (+ bias) + residual`` in FP32, rounded once to BF16."""
    acc = dequantize(a_q, a_scales) @ dequantize(w_q, w_scales).T
    if bias is not None:
        acc = acc + bias.to(torch.float32)
    return (acc + residual.to(torch.float32)).to(torch.bfloat16)


# ------------------------------------------------------------------ HiFloat8 Attention & GDN


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    mask: torch.Tensor | None = None,
    causal: bool = False,
    q_scale: torch.Tensor | float | None = None,
    k_scale: torch.Tensor | float | None = None,
    v_scale: torch.Tensor | float | None = None,
    p_scale: torch.Tensor | float | None = None,
    quantize_probs: bool = True,
) -> torch.Tensor:
    """HiFloat8 scaled dot-product attention on ``[B, H, L, D]`` tensors."""
    if k.shape[1] != q.shape[1]:
        groups = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    q_hat = dequantize(*quantize(q, scale=q_scale, per_tensor=True))
    k_hat = dequantize(*quantize(k, scale=k_scale, per_tensor=True))
    v_hat = dequantize(*quantize(v, scale=v_scale, per_tensor=True))
    inv_sqrt_d = q.shape[-1] ** -0.5 if scale is None else scale
    scores = (q_hat @ k_hat.transpose(-1, -2)) * inv_sqrt_d
    if mask is not None:
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, float("-inf"))
        else:
            scores = scores + mask.float()
    if causal:
        keep = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device).tril()
        scores = scores.masked_fill(~keep, float("-inf"))
    if mask is None and not causal:
        probs = scores.softmax(-1)
        if quantize_probs:
            ps = 1.0 / HIFLOAT8_DYN_MAX if p_scale is None else p_scale
            probs = dequantize(*quantize_values(probs, scale=ps, per_tensor=True))
        return (probs @ v_hat).to(q.dtype)
    empty = (scores == float("-inf")).all(dim=-1, keepdim=True)
    probs = scores.masked_fill(empty, 0).softmax(-1)
    if quantize_probs:
        ps = 1.0 / HIFLOAT8_DYN_MAX if p_scale is None else p_scale
        probs = dequantize(*quantize_values(probs, scale=ps, per_tensor=True))
    return (probs @ v_hat).masked_fill(empty, 0).to(q.dtype)


def varlen_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens,
    *,
    scale: float | None = None,
    q_scale: torch.Tensor | float | None = None,
    k_scale: torch.Tensor | float | None = None,
    v_scale: torch.Tensor | float | None = None,
    p_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """HiFloat8 bidirectional attention within each segment of packed ``[T, H, D]`` tensors."""
    bounds = cu_seqlens.tolist() if torch.is_tensor(cu_seqlens) else list(cu_seqlens)
    t = q.shape[0]
    mask = torch.zeros((1, 1, t, t), dtype=torch.bool, device=q.device)
    for start, end in zip(bounds[:-1], bounds[1:]):
        if end > start:
            mask[0, 0, start:end, start:end] = True
    out = attention(
        q.transpose(0, 1).unsqueeze(0),
        k.transpose(0, 1).unsqueeze(0),
        v.transpose(0, 1).unsqueeze(0),
        scale=scale,
        mask=mask,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        p_scale=p_scale,
    )
    return out.squeeze(0).transpose(0, 1).contiguous()


def segment_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens,
    *,
    scale: float | None = None,
    q_scale: torch.Tensor | float | None = None,
    k_scale: torch.Tensor | float | None = None,
    v_scale: torch.Tensor | float | None = None,
    p_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """HiFloat8 ``segment_attention``: packed ``[T, H, D]`` bidirectional attention per segment."""
    return varlen_attention(q, k, v, cu_seqlens, scale=scale, q_scale=q_scale, k_scale=k_scale,
                            v_scale=v_scale, p_scale=p_scale)


def causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    q_scale: torch.Tensor | float | None = None,
    k_scale: torch.Tensor | float | None = None,
    v_scale: torch.Tensor | float | None = None,
    p_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """HiFloat8 causal self-attention on sequence-major ``[B, L, H, D]`` tensors."""
    n = q.shape[1]
    mask = torch.ones(n, n, dtype=torch.bool, device=q.device).tril()[None, None]
    out = attention(
        q.transpose(1, 2).contiguous(),
        k.transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(),
        scale=scale,
        mask=mask,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        p_scale=p_scale,
    )
    return out.transpose(1, 2)


def gated_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    *,
    scale: float | None = None,
    q_scale: torch.Tensor | float | None = None,
    k_scale: torch.Tensor | float | None = None,
    v_scale: torch.Tensor | float | None = None,
    p_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """HiFloat8 causal attention on packed ``[T, H, D]`` tensors multiplied by ``sigmoid(gate)``."""
    t = q.shape[0]
    o = attention(
        q.transpose(0, 1)[None],
        k.transpose(0, 1)[None],
        v.transpose(0, 1)[None],
        scale=scale,
        causal=True,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        p_scale=p_scale,
    )
    return gate_output(o[0].transpose(0, 1).reshape(t, -1), gate)


def prefix_kvcache_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    prefix_len: torch.Tensor,
    new_pos: int,
    *,
    flash_mask: torch.Tensor | None = None,
    scale: float | None = None,
    q_scale: torch.Tensor | float | None = None,
    k_scale: torch.Tensor | float | None = None,
    v_scale: torch.Tensor | float | None = None,
    p_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """HiFloat8 attention of ``M`` new tokens over cached prefix + own keys."""
    b, m = q.shape[:2]
    rows = torch.arange(k_cache.shape[1], device=q.device)
    keep = (rows[None] < prefix_len.reshape(-1, 1)) | ((rows >= new_pos) & (rows < new_pos + m))[None]
    keep = keep[:, None, :].expand(b, m, -1)
    if flash_mask is not None:
        t = torch.arange(m, device=q.device)[None, :, None]
        keep = keep & (t < flash_mask[:, 0, None, :, 0]) & (t >= flash_mask[:, 0, None, :, 1])
    o = attention(
        q.transpose(1, 2),
        k_cache.transpose(1, 2),
        v_cache.transpose(1, 2),
        scale=scale,
        mask=keep[:, None],
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        p_scale=p_scale,
    )
    return o.transpose(1, 2).reshape(b, m, -1)


def gated_kvcache_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    prefix_len: torch.Tensor,
    new_pos: int,
    gate: torch.Tensor,
    *,
    flash_mask: torch.Tensor | None = None,
    scale: float | None = None,
    q_scale: torch.Tensor | float | None = None,
    k_scale: torch.Tensor | float | None = None,
    v_scale: torch.Tensor | float | None = None,
    p_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """HiFloat8 ``prefix_kvcache_attention`` multiplied by ``sigmoid(gate)``."""
    o = prefix_kvcache_attention(
        q, k_cache, v_cache, prefix_len, new_pos, flash_mask=flash_mask, scale=scale,
        q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, p_scale=p_scale,
    )
    return gate_output(o, gate)


def action_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_prompt: torch.Tensor,
    v_prompt: torch.Tensor,
    num_pinned: torch.Tensor,
    prompt_lengths: torch.Tensor | None = None,
    *,
    scale: float | None = None,
    q_scale: torch.Tensor | float | None = None,
    k_scale: torch.Tensor | float | None = None,
    v_scale: torch.Tensor | float | None = None,
    p_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """HiFloat8 RTC joint attention for ``wall-oss-0.5`` action expert."""
    b, n = q.shape[:2]
    p = k_prompt.shape[2]
    if prompt_lengths is None:
        prompt_cols = torch.ones(b, n, p, dtype=torch.bool, device=q.device)
    else:
        start = p - prompt_lengths.reshape(b, 1).to(torch.int64)
        prompt_cols = (torch.arange(p, device=q.device)[None] >= start)[:, None, :].expand(b, n, p)
    mask = torch.cat([prompt_cols, rtc_pinned_mask(num_pinned, n)], dim=-1)[:, None]
    k_all = torch.cat([k_prompt, k.transpose(1, 2)], dim=2)
    v_all = torch.cat([v_prompt, v.transpose(1, 2)], dim=2)
    out = attention(
        q.transpose(1, 2).contiguous(), k_all, v_all, scale=scale, mask=mask,
        q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, p_scale=p_scale,
    )
    return out.transpose(1, 2)


def masked_joint_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_prompt: torch.Tensor,
    v_prompt: torch.Tensor,
    mask: torch.Tensor,
    *,
    scale: float | None = None,
    q_scale: torch.Tensor | float | None = None,
    k_scale: torch.Tensor | float | None = None,
    v_scale: torch.Tensor | float | None = None,
    p_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """HiFloat8 masked joint attention for ``wall-oss-1.0-nano`` action expert."""
    k_all = torch.cat([k_prompt, k.transpose(1, 2)], dim=2)
    v_all = torch.cat([v_prompt, v.transpose(1, 2)], dim=2)
    out = attention(
        q.transpose(1, 2).contiguous(), k_all, v_all, scale=scale, mask=mask,
        q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, p_scale=p_scale,
    )
    return out.transpose(1, 2)


def _hf8_bmm(a: torch.Tensor, b_t: torch.Tensor, *, scale_a=None, scale_b=None) -> torch.Tensor:
    """Reference HiFloat8 batched matmul ``a @ b_t`` on ``[..., M, K] x [..., K, N]``."""
    a_hat = dequantize(*quantize_values(a, scale=scale_a, per_tensor=True))
    b_hat = dequantize(*quantize_values(b_t.transpose(-1, -2), scale=scale_b, per_tensor=True)).transpose(-1, -2)
    return a_hat @ b_hat


def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int = 64,
    quantize_alpha_beta: bool = False,
    q_scale: torch.Tensor | float | None = None,
    k_scale: torch.Tensor | float | None = None,
    v_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """HiFloat8 chunked gated delta rule matching ``reference.attn.chunk_gated_delta_rule`` layout."""
    dtype = q.dtype
    q, k = l2_normalize(q), l2_normalize(k)
    q, k, v, beta, g = (t.transpose(1, 2).contiguous().to(torch.float32) for t in (q, k, v, beta, g))
    if quantize_alpha_beta:
        beta = dequantize(*quantize_values(beta, per_tensor=True))
        g = dequantize(*quantize_values(g, per_tensor=True))
    b, h, length, dk = k.shape
    dv = v.shape[-1]
    pad = (chunk_size - length % chunk_size) % chunk_size
    q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
    beta, g = F.pad(beta, (0, pad)), F.pad(g, (0, pad))
    q = q * (1 / (dk ** 0.5))
    v_beta = v * beta.unsqueeze(-1)
    k_beta = k * beta.unsqueeze(-1)
    q, k, v, k_beta, v_beta = (t.reshape(b, h, -1, chunk_size, t.shape[-1]) for t in (q, k, v, k_beta, v_beta))
    g = g.reshape(b, h, -1, chunk_size).cumsum(dim=-1)
    upper = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=0)
    decay = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -(_hf8_bmm(k_beta, k.transpose(-1, -2), scale_a=k_scale, scale_b=k_scale) * decay).masked_fill(upper, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    v = _hf8_bmm(attn, v_beta, scale_b=v_scale)
    k_cumdecay = _hf8_bmm(attn, k_beta * g.exp().unsqueeze(-1), scale_b=k_scale)
    state = torch.zeros(b, h, dk, dv, dtype=v.dtype, device=v.device)
    out = torch.zeros_like(v)
    strict_upper = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=1)
    for i in range(q.shape[2]):
        q_i, k_i, v_i = q[:, :, i], k[:, :, i], v[:, :, i]
        qk_attn = (
            _hf8_bmm(q_i, k_i.transpose(-1, -2), scale_a=q_scale, scale_b=k_scale) * decay[:, :, i]
        ).masked_fill_(strict_upper, 0)
        v_new = v_i - _hf8_bmm(k_cumdecay[:, :, i], state)
        out[:, :, i] = (
            _hf8_bmm(q_i * g[:, :, i, :, None].exp(), state, scale_a=q_scale)
            + _hf8_bmm(qk_attn, v_new, scale_b=v_scale)
        )
        k_scaled = (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2)
        state = state * g[:, :, i, -1, None, None].exp() + _hf8_bmm(k_scaled, v_new, scale_b=v_scale)
    return out.reshape(b, h, -1, dv)[:, :, :length].transpose(1, 2).contiguous().to(dtype)


def gated_delta_net(
    qkv: torch.Tensor,
    zba: torch.Tensor,
    conv_weight: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float,
    *,
    quantize_alpha_beta: bool = False,
    q_scale: torch.Tensor | float | None = None,
    k_scale: torch.Tensor | float | None = None,
    v_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """HiFloat8 Gated DeltaNet mixer (with ``quantize_alpha_beta`` study toggle)."""
    b, n, _ = qkv.shape
    key_dim, value_dim = num_k_heads * head_k_dim, num_v_heads * head_v_dim
    mixed = causal_conv1d(qkv.transpose(1, 2), conv_weight[:, None, :]).transpose(1, 2)
    q, k, v = torch.split(mixed, [key_dim, key_dim, value_dim], dim=-1)
    repeat = num_v_heads // num_k_heads
    q = q.reshape(b, n, num_k_heads, head_k_dim).repeat_interleave(repeat, dim=2)
    k = k.reshape(b, n, num_k_heads, head_k_dim).repeat_interleave(repeat, dim=2)
    v = v.reshape(b, n, num_v_heads, head_v_dim)
    z, beta_logit, a = torch.split(zba, [value_dim, num_v_heads, num_v_heads], dim=-1)
    if quantize_alpha_beta:
        beta_logit = dequantize(*quantize(beta_logit, per_tensor=True)).to(zba.dtype)
        a = dequantize(*quantize(a, per_tensor=True)).to(zba.dtype)
    beta = beta_logit.sigmoid()
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)
    o = chunk_gated_delta_rule(
        q, k, v, g, beta, quantize_alpha_beta=quantize_alpha_beta,
        q_scale=q_scale, k_scale=k_scale, v_scale=v_scale,
    )
    o = gated_rms_norm(o.reshape(-1, head_v_dim), z.reshape(-1, head_v_dim), norm_weight, eps)
    return o.reshape(b, n, value_dim)


def modulated_rms_norm_quantize(
    x: torch.Tensor,
    modulation: torch.Tensor,
    eps: float,
    *,
    pinned_modulation: torch.Tensor | None = None,
    pinned_rows: torch.Tensor | None = None,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Fused ``modulated_rms_norm`` + HiFloat8 quantization -> ``((q[B*L, K], scales), gate)``."""
    normed, gate = modulated_rms_norm(
        x, modulation, eps, pinned_modulation=pinned_modulation, pinned_rows=pinned_rows
    )
    q_pair = quantize(normed.reshape(-1, normed.shape[-1]), scale=scale, per_tensor=per_tensor)
    return q_pair, gate


def gated_residual_modulated_rms_norm_quantize(
    residual: torch.Tensor,
    branch: torch.Tensor,
    branch_gate: torch.Tensor,
    modulation: torch.Tensor,
    eps: float,
    *,
    pinned_modulation: torch.Tensor | None = None,
    pinned_rows: torch.Tensor | None = None,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Fused ``gated_residual_modulated_rms_norm`` + HiFloat8 quantization -> ``((q[B*L, K], scales), gate, s)``."""
    normed, gate, s = gated_residual_modulated_rms_norm(
        residual, branch, branch_gate, modulation, eps,
        pinned_modulation=pinned_modulation, pinned_rows=pinned_rows,
    )
    q_pair = quantize(normed.reshape(-1, normed.shape[-1]), scale=scale, per_tensor=per_tensor)
    return q_pair, gate, s


def identity_layer_norms_quantize(
    residual: torch.Tensor,
    branch: torch.Tensor,
    branch_gate: torch.Tensor,
    input_modulation: torch.Tensor,
    post_modulation: torch.Tensor,
    eps: float,
    *,
    pinned_input_modulation: torch.Tensor | None = None,
    pinned_post_modulation: torch.Tensor | None = None,
    pinned_rows: torch.Tensor | None = None,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Fused ``identity_layer_norms_`` + HiFloat8 quantization -> ``(gate, (q[B*L, K], scales))``."""
    gate = identity_layer_norms_(
        residual, branch, branch_gate, input_modulation, post_modulation, eps,
        pinned_input_modulation=pinned_input_modulation,
        pinned_post_modulation=pinned_post_modulation,
        pinned_rows=pinned_rows,
    )
    q_pair = quantize(branch.reshape(-1, branch.shape[-1]), scale=scale, per_tensor=per_tensor)
    return gate, q_pair
