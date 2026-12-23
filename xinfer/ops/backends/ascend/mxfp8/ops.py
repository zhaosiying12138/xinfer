"""TorchNPU MXFP8 operator implementations for ``ascend.gemm`` and ``ascend.norm``.

CANN MX matmul produces either BF16 or FP32 directly via ``output_dtype``.
Epilogues that consume the FP32 accumulator run ``npu_quant_matmul(..., output_dtype=torch.float32)``
and fuse 1x128 MXFP8 quantization, SwiGLU, GELU-tanh, zero-centered RMSNorm and row masking
through the per-operator TileLang AOT kernels in ``src/mxfp8`` when available, with clean
reference-exact PyTorch fallbacks otherwise.
"""

from __future__ import annotations

import struct

import torch
import torch.nn.functional as F

from xinfer.ops.backends.ascend import _native
from xinfer.ops.backends.ascend._aot import launch as _launch
from xinfer.ops.backends.ascend.mxfp8.scales import (
    _AscendMxScale,
    _pack_swizzle,
    _prepare_bias,
    _prepare_weight,
    _unpack_swizzle,
    _wrap_scale,
)
from xinfer.ops.backends.ascend.bf16._rotary import has_npu_rotary, npu_packed_qkv_rope
from xinfer.ops.backends.ascend._support import PLATFORMS, PRIORITY
from xinfer.ops.layout.mxfp8 import BLOCK, SHARED_BLOCK, scale_elements, scale_offsets
from xinfer.ops.reference import mxfp8 as reference
from xinfer.ops.reference.gemm import ACTIVATIONS, rope_qk_heads
from xinfer.ops.reference.norm import rms_norm as reference_rms_norm, zero_centered_rms_norm

__all__ = ["MXFP8", "_AscendMxScale", "_pack_swizzle", "_unpack_swizzle"]

try:
    import torch_npu
except ImportError:  # CPU-only installs import this module without registering
    torch_npu = None

_E4M3_DTYPE = getattr(torch_npu, "float8_e4m3fn", None) if torch_npu is not None else None
_E8M0_DTYPE = getattr(torch_npu, "float8_e8m0fnu", None) if torch_npu is not None else None
HAS_MXFP8 = (
    torch_npu is not None
    and _E4M3_DTYPE is not None
    and _E8M0_DTYPE is not None
    and hasattr(torch, "float8_e4m3fn")
    and all(
        callable(getattr(torch_npu, name, None))
        for name in ("npu_dynamic_mx_quant", "npu_quant_matmul")
    )
)

MXFP8 = dict(
    priority=PRIORITY,
    platforms=PLATFORMS or ("ascend950dt9582",),
    requires=torch_npu if HAS_MXFP8 else None,
    version=f"torch_npu {torch_npu.__version__}" if HAS_MXFP8 else None,
)

# UB budget of zc_rmsnorm_mx_quant (src/mxfp8/rms_norm_quant.py MAX_K = 8192, stages=2):
# x/r/os bf16 (3 * 16.25 KB) + q uint8 (8.25 KB) + s (0.5 KB) = 57.5 KB per stage * 2 + 32.25 KB gamma
# = ~147 KB < 248 KB usable UB on Ascend 950DT. Keep in sync with kernel module MAX_K.
_ZC_RMSNORM_MAX_K = 8192


def _scales_from_raw(s_raw: torch.Tensor, rows: int, k: int):
    """Convert raw per-group scale words (4 repeated E8M0 bytes per 128 group) to public scales."""
    if k % SHARED_BLOCK == 0:
        return _wrap_scale(s_raw.view(rows, k // 64, 2), rows, k)
    scales = torch.zeros(scale_elements(rows, k), dtype=torch.uint8, device=s_raw.device)
    scales[scale_offsets(rows, k, s_raw.device).reshape(-1)] = s_raw.reshape(-1)
    return scales


def _mx_matmul(
    a_q: torch.Tensor,
    a_mx: torch.Tensor,
    w_q: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    x2, x2_scale = _prepare_weight(w_q, w_scales)
    return torch_npu.npu_quant_matmul(
        a_q.contiguous(),
        x2,
        x2_scale,
        pertoken_scale=a_mx,
        bias=_prepare_bias(bias),
        output_dtype=output_dtype,
        pertoken_scale_dtype=_E8M0_DTYPE,
        scale_dtype=_E8M0_DTYPE,
        group_sizes=[1, 1, BLOCK],
    )


def _shared_quantize_torch(x: torch.Tensor):
    """PyTorch fallback for 1x128 shared-scale quantization."""
    rows, k = x.shape
    blocks = (k // BLOCK + 3) // 4 * 4
    xf = x.float()
    if k % SHARED_BLOCK:
        # The final partial group also defines the padding bytes in the public layout.
        padded = torch.zeros(rows, blocks * BLOCK, dtype=torch.float32, device=x.device)
        padded[:, :k] = xf
    else:
        padded = xf
    groups = padded.reshape(rows, blocks // 4, SHARED_BLOCK)
    e = reference.e8m0_ceil(groups.abs().amax(-1))
    # Bit-exact 2^(127 - min(e, 253)) stays >= 2^-126 (normal FP32 on NPU); split 2^-127 / 2^-128 via post.
    inv = ((254 - e.clamp(max=253)).to(torch.int32) << 23).view(torch.float32)
    post = torch.ones_like(inv).masked_fill(e == 254, 0.5).masked_fill(e == 255, 0.25)
    q = ((groups * inv[..., None]) * post[..., None]).clamp(-reference.E4M3_MAX, reference.E4M3_MAX)
    q = q.reshape(rows, -1)[:, :k].to(torch.float8_e4m3fn).contiguous()
    tile_scales = e.to(torch.uint8).repeat_interleave(SHARED_BLOCK // BLOCK, dim=1)
    if k % SHARED_BLOCK:
        scales = torch.zeros(scale_elements(rows, k), dtype=torch.uint8, device=x.device)
        scales[scale_offsets(rows, k, x.device).reshape(-1)] = tile_scales.reshape(-1)
        return q, scales
    return q, _wrap_scale(tile_scales.view(rows, -1, 2), rows, k)


def _shared_quantize(x: torch.Tensor):
    """Compute one scale per 128 columns and replicate it across the four CANN slots."""
    rows, k = x.shape
    if k % BLOCK != 0:
        raise ValueError(f"K={k} must be divisible by {BLOCK}")
    if (
        x.device.type == "npu"
        and x.dtype in (torch.bfloat16, torch.float32)
        and x.numel() > 0
        and rows > 0
        and k > 0
    ):
        xc = x.contiguous()
        q = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=x.device)
        n_groups = (k + SHARED_BLOCK - 1) // SHARED_BLOCK
        s_raw = torch.empty((rows, n_groups, 4), dtype=torch.uint8, device=x.device)
        name = "mx_quant" if xc.dtype == torch.bfloat16 else "mx_quant_fp32"
        if _launch(name, (q.view(torch.uint8), s_raw.view(torch.uint32), xc), (rows, k, k)):
            return q, _scales_from_raw(s_raw, rows, k)
    return _shared_quantize_torch(x)


def quantize(x: torch.Tensor, *, share_scale_128: bool = True):
    if x.dtype != torch.bfloat16 or x.ndim != 2 or x.shape[1] % BLOCK:
        raise ValueError("mxfp8_quantize: needs 2-D BF16 rows of a multiple of 32 columns")
    if share_scale_128:
        return _shared_quantize(x)
    q, mx_scale = torch_npu.npu_dynamic_mx_quant(
        x.contiguous(),
        axis=-1,
        round_mode="rint",
        dst_type=_E4M3_DTYPE,
        block_size=BLOCK,
        scale_alg=1,
    )
    return q, _wrap_scale(mx_scale, x.shape[0], x.shape[1])


def rmsnorm_quantize(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    residual: torch.Tensor | None = None,
    zero_centered: bool = True,
    share_scale_128: bool = True,
):
    k = x.shape[-1]
    if k % BLOCK:
        raise ValueError(f"rmsnorm quantize: K={k} must be divisible by {BLOCK}")
    if residual is not None and residual.shape != x.shape:
        raise ValueError(f"add_rmsnorm: residual {tuple(residual.shape)} does not match x {tuple(x.shape)}")
    rows = x.numel() // k if k else 0
    w_ok = weight.device == x.device and weight.numel() == k and weight.dtype in (torch.bfloat16, torch.float32)

    def _gamma_f32():
        if zero_centered:
            return _native.derived(
                "mxfp8_zc_gamma_f32", weight, lambda: (1.0 + weight.float()).reshape(k).contiguous()
            )
        if weight.dtype == torch.float32 and weight.is_contiguous():
            return weight.reshape(k)
        return _native.derived("mxfp8_gamma_f32", weight, lambda: weight.float().reshape(k).contiguous())

    # Non-residual: native npu_rms_norm with FP32 gamma (~4 us) + shared/per-32 quantize.
    if (
        residual is None
        and x.dtype == torch.bfloat16
        and x.device.type == "npu"
        and rows > 0
        and k > 0
        and w_ok
        and callable(getattr(torch_npu, "npu_rms_norm", None))
    ):
        x2 = x.reshape(rows, k).contiguous()
        normed = torch_npu.npu_rms_norm(x2, _gamma_f32(), float(eps))[0]
        if normed.dtype != torch.bfloat16:
            normed = normed.to(torch.bfloat16)
        return _shared_quantize(normed) if share_scale_128 else quantize(normed, share_scale_128=False)
    # Residual path (1x128 shared scales): fused zc_rmsnorm_mx_quant takes precomputed FP32 gamma (works for both
    # standard and zero-centered RMSNorm!).
    if (
        share_scale_128
        and x.dtype == torch.bfloat16
        and x.device.type == "npu"
        and residual is not None
        and 0 < rows
        and 0 < k <= _ZC_RMSNORM_MAX_K
        and w_ok
        and residual.device == x.device
        and residual.dtype == torch.bfloat16
    ):
        x2 = x.reshape(rows, k).contiguous()
        res2 = residual.reshape(rows, k).contiguous()
        q = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=x.device)
        n_groups = (k + SHARED_BLOCK - 1) // SHARED_BLOCK
        s_raw = torch.empty((rows, n_groups, 4), dtype=torch.uint8, device=x.device)
        sum_out = torch.empty_like(x2)
        eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
        inv_k_bits = struct.unpack("<I", struct.pack("<f", 1.0 / k))[0]
        if _launch(
            "zc_rmsnorm_mx_quant",
            (q.view(torch.uint8), s_raw.view(torch.uint32), sum_out, x2, res2, _gamma_f32()),
            (eps_bits, inv_k_bits, rows, k, k, 1),
        ):
            return sum_out.view(x.shape), (q, _scales_from_raw(s_raw, rows, k))
    # Reference-exact fallback (CPU, non-BF16 x, share_scale_128=False, or k > MAX_K).
    xf = x.float() if residual is None else (residual.float() + x.float())
    norm_fn = zero_centered_rms_norm if zero_centered else reference_rms_norm
    normed = norm_fn(xf.reshape(-1, k), weight, eps).to(torch.bfloat16)
    pair = quantize(normed, share_scale_128=share_scale_128)
    return pair if residual is None else (xf.to(x.dtype).reshape(x.shape), pair)


def _gelu_tanh_quantize(y: torch.Tensor):
    """Fused gelu_tanh + 1x128 shared-scale MXFP8 quantization on the FP32 accumulator."""
    rows, k = y.shape
    if y.device.type == "npu" and y.dtype == torch.float32 and rows > 0 and k > 0 and k % BLOCK == 0:
        yc = y.contiguous()
        q = torch.empty((rows, k), dtype=torch.float8_e4m3fn, device=y.device)
        n_groups = (k + SHARED_BLOCK - 1) // SHARED_BLOCK
        s_raw = torch.empty((rows, n_groups, 4), dtype=torch.uint8, device=y.device)
        if _launch("gelu_tanh_mx_quant", (q.view(torch.uint8), s_raw.view(torch.uint32), yc), (rows, k, k)):
            return q, _scales_from_raw(s_raw, rows, k)
    return _shared_quantize(F.gelu(y, approximate="tanh"))


def layer_norm_quantize(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float, layernorm_fn):
    k = x.shape[-1]
    if k % BLOCK:
        raise ValueError("layernorm: quantize needs rows of a multiple of 32 columns")
    normed = layernorm_fn(x, weight, bias, float(eps))
    return _shared_quantize(normed.reshape(-1, k))


def gemm_epilogue(x, weight, bias=None, *, activation=None, residual=None, row_mask=None, out_quant=False):
    if residual is not None and out_quant:
        raise ValueError("mxfp8_gemm_epilogue: residual and out_quant are mutually exclusive")
    a_q, a_scales = x
    if row_mask is not None:
        rm = row_mask.float()
        mrows, mk = a_q.shape[0], a_q.shape[1]
        masked = False
        if a_q.device.type == "npu" and rm.shape == (mrows,) and mrows > 0 and mk > 0 and mk % BLOCK == 0:
            aq_u8 = a_q.contiguous().view(torch.uint8)
            q_m = torch.empty_like(aq_u8)
            if _launch("mask_mx_rows", (q_m, aq_u8, rm.contiguous()), (mrows, mk)):
                a_q = q_m.view(torch.float8_e4m3fn)
                masked = True
        if not masked:
            a_q = a_q.view(torch.int8).masked_fill((row_mask == 0)[:, None], 0).view(torch.float8_e4m3fn)
    a_mx = _unpack_swizzle(a_scales, *a_q.shape)
    if activation == "gelu_tanh" and out_quant:
        y = _mx_matmul(a_q, a_mx, *weight, bias, output_dtype=torch.float32)
        return _gelu_tanh_quantize(y)
    if activation is not None or out_quant:
        y = _mx_matmul(a_q, a_mx, *weight, bias, output_dtype=torch.float32)
        if activation is not None:
            y = ACTIVATIONS[activation](y)
        if out_quant:
            return _shared_quantize(y)
        y = y.to(torch.bfloat16)
    else:
        y = _mx_matmul(a_q, a_mx, *weight, bias, output_dtype=torch.bfloat16)
    return y if residual is None else y + residual


def silu_mul_quantize(gate_up: torch.Tensor, *, share_scale_128: bool = True):
    if gate_up.dtype not in (torch.bfloat16, torch.float32) or gate_up.ndim != 2 or gate_up.shape[1] % (2 * BLOCK):
        raise ValueError("mxfp8_silu_mul_quantize: needs 2-D BF16/FP32 [M, 2K] with K a multiple of 32")
    rows, cols = gate_up.shape
    half = cols // 2
    if share_scale_128:
        if gate_up.device.type == "npu" and rows > 0 and half > 0:
            gu_f32 = gate_up.contiguous() if gate_up.dtype == torch.float32 else gate_up.float().contiguous()
            q = torch.empty((rows, half), dtype=torch.float8_e4m3fn, device=gate_up.device)
            n_groups = (half + SHARED_BLOCK - 1) // SHARED_BLOCK
            s_raw = torch.empty((rows, n_groups, 4), dtype=torch.uint8, device=gate_up.device)
            if _launch("swiglu_mx_quant", (q.view(torch.uint8), s_raw.view(torch.uint32), gu_f32), (rows, half, cols)):
                return q, _scales_from_raw(s_raw, rows, half)
        gate, up = gate_up.float().chunk(2, dim=1)
        return _shared_quantize(F.silu(gate) * up)
    if (
        gate_up.device.type == "npu"
        and gate_up.dtype == torch.bfloat16
        and callable(getattr(torch_npu, "npu_swiglu_mx_quant", None))
    ):
        q, mx_scale = torch_npu.npu_swiglu_mx_quant(
            gate_up.contiguous(),
            activate_dim=-1,
            activate_left=True,
            swiglu_mode=0,
            dst_type=_E4M3_DTYPE,
            round_mode="rint",
            scale_alg=1,
        )
        return q, _wrap_scale(mx_scale, rows, half)
    gate, up = gate_up.float().chunk(2, dim=1)
    return quantize((F.silu(gate) * up).to(torch.bfloat16), share_scale_128=False)


def gemm_glu_quantize(x, weight, bias=None):
    a_q, a_scales = x
    gu = _mx_matmul(a_q, _unpack_swizzle(a_scales, *a_q.shape), *weight, bias, output_dtype=torch.float32)
    rows, cols = gu.shape
    half = cols // 2
    if (
        gu.device.type == "npu"
        and gu.dtype == torch.float32
        and rows > 0
        and half > 0
        and half % BLOCK == 0
        and cols == 2 * half
    ):
        gu_c = gu.contiguous()
        q = torch.empty((rows, half), dtype=torch.float8_e4m3fn, device=gu.device)
        n_groups = (half + SHARED_BLOCK - 1) // SHARED_BLOCK
        s_raw = torch.empty((rows, n_groups, 4), dtype=torch.uint8, device=gu.device)
        if _launch(
            "swiglu_mx_quant", (q.view(torch.uint8), s_raw.view(torch.uint32), gu_c), (rows, half, gu_c.shape[1])
        ):
            return q, _scales_from_raw(s_raw, rows, half)
    gate, up = gu.chunk(2, dim=1)
    return _shared_quantize(F.silu(gate) * up)


def qkv_rope_epilogue(x, weight, bias, cos, sin, num_heads, head_dim):
    a_q, a_scales = x
    y = _mx_matmul(a_q, _unpack_swizzle(a_scales, *a_q.shape), *weight, bias, output_dtype=torch.float32)
    if has_npu_rotary():
        return npu_packed_qkv_rope(y, cos, sin, num_heads, head_dim).to(torch.bfloat16)
    return rope_qk_heads(y, cos, sin, num_heads, head_dim).to(torch.bfloat16)
