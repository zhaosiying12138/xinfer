"""Native Ascend 950DT MXFP8 operators via CANN 9.3 / TorchNPU.

``mxfp8_quantize`` preserves the public ``(float8_e4m3fn[M, K], SWIZZLE_32_4_4 uint8 scales)``
contract of ``xinfer.ops.layout.mxfp8``. ``npu_quant_matmul`` MX mode expects ``[K, N]`` weights
with matching ``[ceil(K / 64), N, 2]`` E8M0 scales; ``_prepare_weight`` converts and caches
that representation per weight lifetime via ``_native.derived``.
"""

from __future__ import annotations

from contextlib import contextmanager
import threading

import torch
import torch.nn.functional as F

from xinfer.ops.backends.ascend import _native, fused_norm_reduction
from xinfer.ops.backends.ascend._support import PLATFORMS, PRIORITY, partial
from xinfer.ops.backends.ascend.norm import layer_norm_cast as ascend_layer_norm_cast
from xinfer.ops.layout.mxfp8 import BLOCK, rope_table_cos_sin, scale_elements
from xinfer.ops.reference import mxfp8 as reference
from xinfer.ops.reference.gemm import rope_qk_heads
from xinfer.ops.registry import register

try:
    import torch_npu
except ImportError:  # CPU-only installs import this module without registering
    torch_npu = None

_E4M3_DTYPE = getattr(torch_npu, "float8_e4m3fn", None) if torch_npu is not None else None
_E8M0_DTYPE = getattr(torch_npu, "float8_e8m0fnu", None) if torch_npu is not None else None
_HAS_MXFP8 = (
    torch_npu is not None
    and _E4M3_DTYPE is not None
    and _E8M0_DTYPE is not None
    and hasattr(torch, "float8_e4m3fn")
    and all(
        callable(getattr(torch_npu, name, None))
        for name in (
            "npu_dynamic_mx_quant",
            "npu_rms_norm_dynamic_mx_quant",
            "npu_add_rms_norm_dynamic_mx_quant",
            "npu_swiglu_mx_quant",
            "npu_quant_matmul",
        )
    )
)

_MXFP8_REQUIRES = torch_npu if _HAS_MXFP8 else None
_MXFP8_PLATFORMS = PLATFORMS or ("ascend950dt9582",)
_MXFP8_VERSION = None if not _HAS_MXFP8 else f"torch_npu {torch_npu.__version__}"
_UNSWIZZLED_SCOPE = threading.local()


def _in_unswizzled_scope() -> bool:
    return getattr(_UNSWIZZLED_SCOPE, "depth", 0) > 0


@contextmanager
def _unswizzled_scope():
    """Let internal model stages pass raw Ascend MX scales without SWIZZLE_32_4_4 repacking."""
    depth = getattr(_UNSWIZZLED_SCOPE, "depth", 0)
    _UNSWIZZLED_SCOPE.depth = depth + 1
    try:
        yield
    finally:
        _UNSWIZZLED_SCOPE.depth = depth


def _is_raw_mx_scale(scales: torch.Tensor, rows: int, k: int) -> bool:
    blocks_half = (k // BLOCK + 1) // 2
    return (
        scales.ndim == 3
        and scales.shape == (rows, blocks_half, 2)
        and scales.is_contiguous()
    )


def _finalize_scale(mx_scale: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    if _in_unswizzled_scope() and _is_raw_mx_scale(mx_scale, rows, k):
        mx_scale._ascend_mx_info = (mx_scale, rows, k, mx_scale.data_ptr())
        return mx_scale
    return _pack_swizzle(mx_scale, rows, k)


def _pack_swizzle(mx_scale: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """Pack CANN ``[M, ceil(K / 64), 2]`` uint8 E8M0 scales into ``SWIZZLE_32_4_4``."""
    blocks = k // BLOCK
    if (
        blocks % 4 == 0
        and mx_scale.is_contiguous()
        and mx_scale.ndim == 3
        and mx_scale.shape[0] == rows
        and mx_scale.shape[1] * 2 == blocks
        and mx_scale.shape[2] == 2
    ):
        swizzled = torch.empty(scale_elements(rows, k), dtype=torch.uint8, device=mx_scale.device)
        if _native.launch_kernel(
            "pack_swizzle_32_4_4_u32",
            (swizzled.view(torch.uint32), mx_scale.view(-1).view(torch.uint32)),
            (rows, blocks // 4),
        ):
            swizzled._ascend_mx_info = (mx_scale, rows, k, swizzled.data_ptr())
            return swizzled
    padded_rows = (rows + 127) // 128 * 128
    padded_blocks = (blocks + 3) // 4 * 4
    mx_2d = mx_scale.view(rows, mx_scale.shape[1] * 2)[:, :blocks]
    pad_r, pad_b = padded_rows - rows, padded_blocks - blocks
    if pad_r or pad_b:
        mx_2d = F.pad(mx_2d, (0, pad_b, 0, pad_r))
    swizzled = (
        mx_2d.view(padded_rows // 128, 4, 32, padded_blocks // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(-1)
    )
    swizzled._ascend_mx_info = (mx_scale, rows, k, swizzled.data_ptr())
    return swizzled


def _unpack_swizzle(scales: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """Unpack ``SWIZZLE_32_4_4`` uint8 scales into CANN ``[M, ceil(K / 64), 2]`` uint8."""
    info = getattr(scales, "_ascend_mx_info", None)
    if info is not None and info[1] == rows and info[2] == k and info[3] == scales.data_ptr():
        return info[0]
    if _is_raw_mx_scale(scales, rows, k):
        return scales
    blocks = k // BLOCK
    padded_rows = (rows + 127) // 128 * 128
    padded_blocks = (blocks + 3) // 4 * 4
    need = padded_rows * padded_blocks
    mx_2d = (
        scales[:need]
        .view(padded_rows // 128, padded_blocks // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(padded_rows, padded_blocks)[:rows, :blocks]
    )
    if blocks % 2:
        mx_2d = F.pad(mx_2d, (0, 1))
    return mx_2d.contiguous().view(rows, (blocks + 1) // 2, 2)


def _prepare_weight(w_q: torch.Tensor, w_scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(x2 [K, N], x2_scale [ceil(K / 64), N, 2])`` cached per weight lifetime."""
    n, k = w_q.shape

    def make():
        w_mx = _unpack_swizzle(w_scales, n, k)
        return (w_scales.data_ptr(), w_q.t().contiguous(), w_mx.transpose(0, 1).contiguous())

    entry = _native.derived("mxfp8_kn_weight", w_q, make)
    if entry[0] != w_scales.data_ptr():
        _, x2, x2_scale = make()
        return x2, x2_scale
    return entry[1], entry[2]


def _zc_factor(weight: torch.Tensor) -> torch.Tensor:
    """``1 + weight`` in FP32, cached for persistent weights and reused across captures."""
    try:
        return _native.derived("zc_rms_factor_f32", weight, lambda: weight.float() + 1.0)
    except RuntimeError:
        return weight.float() + 1.0


def _prepare_bias(bias: torch.Tensor | None) -> torch.Tensor | None:
    """``aclnnQuantMatmulV5`` MX mode requires an FP32 bias; cache per persistent bias."""
    if bias is None:
        return None
    if bias.dtype == torch.float32:
        return bias.contiguous()
    try:
        return _native.derived("mxfp8_bias_f32", bias, lambda: bias.float().contiguous())
    except RuntimeError:
        return bias.float().contiguous()


def _mx_matmul(
    a_q: torch.Tensor,
    a_mx: torch.Tensor,
    w_q: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    x2, x2_scale = _prepare_weight(w_q, w_scales)
    return torch_npu.npu_quant_matmul(
        a_q.contiguous(),
        x2,
        x2_scale,
        pertoken_scale=a_mx,
        bias=_prepare_bias(bias),
        output_dtype=torch.bfloat16,
        pertoken_scale_dtype=_E8M0_DTYPE,
        scale_dtype=_E8M0_DTYPE,
        group_sizes=[1, 1, BLOCK],
    )


def _quantize_supported(x, *, share_scale_128=True) -> bool:
    return (
        torch.is_tensor(x)
        and x.device.type == "npu"
        and x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.shape[0] > 0
        and x.shape[1] > 0
        and x.shape[1] % BLOCK == 0
    )


@register("mxfp8_quantize", backend="ascend", priority=PRIORITY, platforms=_MXFP8_PLATFORMS,
          requires=_MXFP8_REQUIRES, version=_MXFP8_VERSION)
@partial(reference.quantize, check=_quantize_supported)
def mxfp8_quantize(x, *, share_scale_128=True):
    q, mx_scale = torch_npu.npu_dynamic_mx_quant(
        x.contiguous(),
        axis=-1,
        round_mode="rint",
        dst_type=_E4M3_DTYPE,
        block_size=BLOCK,
        scale_alg=0,
    )
    return q, _finalize_scale(mx_scale, x.shape[0], x.shape[1])


mxfp8_quantize.unswizzled_scope = _unswizzled_scope


def _pair_supported(a_q, a_scales, w_q, w_scales, bias=None) -> bool:
    if not (
        torch.is_tensor(a_q) and torch.is_tensor(a_scales)
        and torch.is_tensor(w_q) and torch.is_tensor(w_scales)
    ):
        return False
    if (
        a_q.device.type != "npu"
        or a_scales.device != a_q.device
        or w_q.device != a_q.device
        or w_scales.device != a_q.device
    ):
        return False
    if (
        a_q.ndim != 2 or w_q.ndim != 2
        or a_q.dtype != torch.float8_e4m3fn or w_q.dtype != torch.float8_e4m3fn
        or a_scales.dtype != torch.uint8 or w_scales.dtype != torch.uint8
    ):
        return False
    m, k = a_q.shape
    n, wk = w_q.shape
    if m <= 0 or n <= 0 or k <= 0 or wk != k or k % BLOCK:
        return False
    if (
        (a_scales.numel() < scale_elements(m, k) and not _is_raw_mx_scale(a_scales, m, k))
        or w_scales.numel() < scale_elements(n, k)
    ):
        return False
    if bias is not None and (
        not torch.is_tensor(bias)
        or bias.device != a_q.device
        or bias.ndim != 1
        or bias.shape[0] != n
        or bias.dtype not in (torch.bfloat16, torch.float32)
    ):
        return False
    return True


def _gemm_supported(a_q, a_scales, w_q, w_scales, bias=None, *, fast_accum=False) -> bool:
    return _pair_supported(a_q, a_scales, w_q, w_scales, bias)


@register("mxfp8_gemm", backend="ascend", priority=PRIORITY, platforms=_MXFP8_PLATFORMS,
          requires=_MXFP8_REQUIRES, version=_MXFP8_VERSION, deterministic=False)
@partial(reference.gemm, check=_gemm_supported)
def mxfp8_gemm(a_q, a_scales, w_q, w_scales, bias=None, *, fast_accum=False):
    a_mx = _unpack_swizzle(a_scales, a_q.shape[0], a_q.shape[1])
    return _mx_matmul(a_q, a_mx, w_q, w_scales, bias)


def _rmsnorm_quant_supported(x, weight, eps, *, share_scale_128=True) -> bool:
    return (
        _quantize_supported(x)
        and torch.is_tensor(weight)
        and weight.device == x.device
        and weight.shape == (x.shape[1],)
        and weight.dtype in (torch.bfloat16, torch.float32)
        and 0 < eps <= torch.finfo(torch.float32).max
    )


@register("mxfp8_rmsnorm_quantize", backend="ascend", priority=PRIORITY, platforms=_MXFP8_PLATFORMS,
          requires=_MXFP8_REQUIRES, version=_MXFP8_VERSION)
@partial(reference.rmsnorm_quantize, check=_rmsnorm_quant_supported)
def mxfp8_rmsnorm_quantize(x, weight, eps, *, share_scale_128=True):
    q, mx_scale, _ = torch_npu.npu_rms_norm_dynamic_mx_quant(
        x.contiguous(),
        weight.contiguous(),
        epsilon=float(eps),
        scale_alg=0,
        round_mode="rint",
        dst_type=_E4M3_DTYPE,
    )
    return q, _finalize_scale(mx_scale, x.shape[0], x.shape[1])


def _add_rmsnorm_quant_supported(x, residual, weight, eps) -> bool:
    return (
        torch.is_tensor(x) and torch.is_tensor(residual) and torch.is_tensor(weight)
        and x.device.type == "npu"
        and residual.device == x.device
        and weight.device == x.device
        and x.dtype == torch.bfloat16
        and residual.dtype == x.dtype
        and x.shape == residual.shape
        and x.ndim >= 2
        and x.numel() > 0
        and x.shape[-1] % BLOCK == 0
        and weight.shape == (x.shape[-1],)
        and weight.dtype in (torch.bfloat16, torch.float32)
        and 0 < eps <= torch.finfo(torch.float32).max
    )


@register("mxfp8_add_rms_norm_quantize", backend="ascend", priority=PRIORITY, platforms=_MXFP8_PLATFORMS,
          requires=_MXFP8_REQUIRES, version=_MXFP8_VERSION)
@partial(reference.add_rms_norm_quantize, check=_add_rmsnorm_quant_supported)
def mxfp8_add_rms_norm_quantize(x, residual, weight, eps):
    k = x.shape[-1]
    q, x_out, mx_scale, _ = torch_npu.npu_add_rms_norm_dynamic_mx_quant(
        x.contiguous(),
        residual.contiguous(),
        weight.contiguous(),
        epsilon=float(eps),
        scale_alg=0,
        round_mode="rint",
        dst_type=_E4M3_DTYPE,
    )
    q2 = q.reshape(-1, k)
    mx2 = mx_scale.reshape(q2.shape[0], mx_scale.shape[-2], mx_scale.shape[-1])
    return x_out, (q2, _finalize_scale(mx2, q2.shape[0], k))


def _silu_mul_quant_supported(gate_up, *, share_scale_128=True) -> bool:
    return (
        torch.is_tensor(gate_up)
        and gate_up.device.type == "npu"
        and gate_up.ndim == 2
        and gate_up.dtype == torch.bfloat16
        and gate_up.shape[0] > 0
        and gate_up.shape[1] > 0
        and gate_up.shape[1] % (2 * BLOCK) == 0
    )


@register("mxfp8_silu_mul_quantize", backend="ascend", priority=PRIORITY, platforms=_MXFP8_PLATFORMS,
          requires=_MXFP8_REQUIRES, version=_MXFP8_VERSION)
@partial(reference.silu_mul_quantize, check=_silu_mul_quant_supported)
def mxfp8_silu_mul_quantize(gate_up, *, share_scale_128=True):
    q, mx_scale = torch_npu.npu_swiglu_mx_quant(
        gate_up.contiguous(),
        activate_dim=-1,
        activate_left=True,
        swiglu_mode=0,
        dst_type=_E4M3_DTYPE,
        round_mode="rint",
        scale_alg=0,
    )
    return q, _finalize_scale(mx_scale, gate_up.shape[0], gate_up.shape[1] // 2)


def _gemm_rope_supported(a_q, a_scales, w_q, w_scales, bias, table, q_dim, k_dim, head_dim) -> bool:
    return (
        _pair_supported(a_q, a_scales, w_q, w_scales, bias)
        and torch.is_tensor(table)
        and table.device == a_q.device
        and table.dtype == torch.float32
        and tuple(table.shape) == (head_dim // 4, a_q.shape[0], 4)
        and head_dim > 0 and head_dim % 4 == 0
        and q_dim + k_dim <= w_q.shape[0]
    )


@register("mxfp8_gemm_rope", backend="ascend", priority=PRIORITY, platforms=_MXFP8_PLATFORMS,
          requires=_MXFP8_REQUIRES, version=_MXFP8_VERSION, deterministic=False)
@partial(reference.gemm_rope, check=_gemm_rope_supported)
def mxfp8_gemm_rope(a_q, a_scales, w_q, w_scales, bias, table, q_dim, k_dim, head_dim):
    a_mx = _unpack_swizzle(a_scales, a_q.shape[0], a_q.shape[1])
    acc = _mx_matmul(a_q, a_mx, w_q, w_scales, bias).float()
    m = acc.shape[0]
    rot, half = q_dim + k_dim, head_dim // 2
    cos, sin = rope_table_cos_sin(table)
    c, s = cos[:, None, :], sin[:, None, :]
    pairs = acc[:, :rot].reshape(m, rot // head_dim, half, 2)
    a, b = pairs[..., 0], pairs[..., 1]
    roped = torch.cat((a * c - b * s, b * c + a * s), dim=-1).reshape(m, rot)
    return torch.cat((roped, acc[:, rot:]), dim=1).to(torch.bfloat16)


def _gemm_silu_mul_supported(a_q, a_scales, w_q, w_scales, bias=None) -> bool:
    return _pair_supported(a_q, a_scales, w_q, w_scales, bias) and w_q.shape[0] % 2 == 0


@register("mxfp8_gemm_silu_mul", backend="ascend", priority=PRIORITY, platforms=_MXFP8_PLATFORMS,
          requires=_MXFP8_REQUIRES, version=_MXFP8_VERSION, deterministic=False)
@partial(reference.gemm_silu_mul, check=_gemm_silu_mul_supported)
def mxfp8_gemm_silu_mul(a_q, a_scales, w_q, w_scales, bias=None):
    a_mx = _unpack_swizzle(a_scales, a_q.shape[0], a_q.shape[1])
    acc = _mx_matmul(a_q, a_mx, w_q, w_scales, bias)
    return F.silu(acc[:, 0::2]) * acc[:, 1::2]


def _gemm_residual_supported(a_q, a_scales, w_q, w_scales, residual, bias=None) -> bool:
    return (
        _pair_supported(a_q, a_scales, w_q, w_scales, bias)
        and torch.is_tensor(residual)
        and residual.device == a_q.device
        and residual.dtype == torch.bfloat16
        and tuple(residual.shape) == (a_q.shape[0], w_q.shape[0])
    )


@register("mxfp8_gemm_residual", backend="ascend", priority=PRIORITY, platforms=_MXFP8_PLATFORMS,
          requires=_MXFP8_REQUIRES, version=_MXFP8_VERSION, deterministic=False)
@partial(reference.gemm_residual, check=_gemm_residual_supported)
def mxfp8_gemm_residual(a_q, a_scales, w_q, w_scales, residual, bias=None):
    a_mx = _unpack_swizzle(a_scales, a_q.shape[0], a_q.shape[1])
    return _mx_matmul(a_q, a_mx, w_q, w_scales, bias) + residual


def _layer_norm_quant_supported(x, weight, bias, eps) -> bool:
    return (
        torch.is_tensor(x) and torch.is_tensor(weight) and torch.is_tensor(bias)
        and x.device.type == "npu"
        and weight.device == x.device and bias.device == x.device
        and x.dtype == torch.bfloat16
        and x.ndim >= 2 and x.numel() > 0 and x.shape[-1] % BLOCK == 0
        and weight.shape == (x.shape[-1],) and bias.shape == (x.shape[-1],)
        and weight.dtype in (torch.bfloat16, torch.float32)
        and bias.dtype in (torch.bfloat16, torch.float32)
    )


@register("mxfp8_layer_norm_quantize", backend="ascend", priority=PRIORITY, platforms=_MXFP8_PLATFORMS,
          requires=_MXFP8_REQUIRES, version=_MXFP8_VERSION)
@partial(reference.layer_norm_quantize, check=_layer_norm_quant_supported)
def mxfp8_layer_norm_quantize(x, weight, bias, eps):
    k = x.shape[-1]
    x2 = x.reshape(-1, k)
    rows = x2.shape[0]
    y = None
    if (
        k == 1024
        and rows > 0
        and x2.is_contiguous()
        and weight.dtype == torch.bfloat16 and weight.is_contiguous()
        and bias.dtype == torch.bfloat16 and bias.is_contiguous()
        and 0 < float(eps) <= torch.finfo(torch.float32).max
    ):
        out = torch.empty_like(x2)
        if fused_norm_reduction._launch(
            "layernorm_c1024",
            (out, x2, weight, bias),
            (fused_norm_reduction._f32_bits(eps), rows),
        ):
            y = out
    if y is None:
        y = ascend_layer_norm_cast(x, weight, bias, float(eps)).reshape(-1, k)
    return mxfp8_quantize(y)


def _zc_rmsnorm_quant_supported(x, weight, eps) -> bool:
    return (
        torch.is_tensor(x) and torch.is_tensor(weight)
        and x.device.type == "npu" and weight.device == x.device
        and x.dtype == torch.bfloat16
        and x.ndim >= 2 and x.numel() > 0 and x.shape[-1] % BLOCK == 0
        and weight.shape == (x.shape[-1],)
        and weight.dtype in (torch.bfloat16, torch.float32)
        and 0 < eps <= torch.finfo(torch.float32).max
    )


@register("mxfp8_zero_centered_rms_norm_quantize", backend="ascend", priority=PRIORITY, platforms=_MXFP8_PLATFORMS,
          requires=_MXFP8_REQUIRES, version=_MXFP8_VERSION)
@partial(reference.zero_centered_rms_norm_quantize, check=_zc_rmsnorm_quant_supported)
def mxfp8_zero_centered_rms_norm_quantize(x, weight, eps):
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    q, mx_scale, _ = torch_npu.npu_rms_norm_dynamic_mx_quant(
        x2,
        _zc_factor(weight),
        epsilon=float(eps),
        scale_alg=0,
        round_mode="rint",
        dst_type=_E4M3_DTYPE,
    )
    return q, _finalize_scale(mx_scale, x2.shape[0], x2.shape[1])


@register("mxfp8_add_zero_centered_rms_norm_quantize", backend="ascend", priority=PRIORITY, platforms=_MXFP8_PLATFORMS,
          requires=_MXFP8_REQUIRES, version=_MXFP8_VERSION)
@partial(reference.add_zero_centered_rms_norm_quantize, check=_add_rmsnorm_quant_supported)
def mxfp8_add_zero_centered_rms_norm_quantize(x, residual, weight, eps):
    k = x.shape[-1]
    q, x_out, mx_scale, _ = torch_npu.npu_add_rms_norm_dynamic_mx_quant(
        x.contiguous(),
        residual.contiguous(),
        _zc_factor(weight),
        epsilon=float(eps),
        scale_alg=0,
        round_mode="rint",
        dst_type=_E4M3_DTYPE,
    )
    q2 = q.reshape(-1, k)
    mx2 = mx_scale.reshape(q2.shape[0], mx_scale.shape[-2], mx_scale.shape[-1])
    return x_out, (q2, _finalize_scale(mx2, q2.shape[0], k))


_ACTIVATIONS = {
    "silu": F.silu,
    "gelu": F.gelu,
    "gelu_tanh": lambda y: F.gelu(y, approximate="tanh"),
}


def _gemm_epilogue_supported(
    x, weight, bias=None, *, activation=None, residual=None, row_mask=None, out_quant=False
) -> bool:
    if not (isinstance(x, (tuple, list)) and len(x) == 2 and isinstance(weight, (tuple, list)) and len(weight) == 2):
        return False
    a_q, a_scales = x
    w_q, w_scales = weight
    if not _pair_supported(a_q, a_scales, w_q, w_scales, bias):
        return False
    if activation is not None and activation not in _ACTIVATIONS:
        return False
    m, n = a_q.shape[0], w_q.shape[0]
    if residual is not None:
        if out_quant or not torch.is_tensor(residual) or residual.device != a_q.device:
            return False
        if residual.dtype != torch.bfloat16 or tuple(residual.shape) != (m, n):
            return False
    if row_mask is not None:
        if not torch.is_tensor(row_mask) or row_mask.device != a_q.device or tuple(row_mask.shape) != (m,):
            return False
    if out_quant and n % BLOCK:
        return False
    return True


@register("mxfp8_gemm_epilogue", backend="ascend", priority=PRIORITY, platforms=_MXFP8_PLATFORMS,
          requires=_MXFP8_REQUIRES, version=_MXFP8_VERSION, deterministic=False)
@partial(reference.gemm_epilogue, check=_gemm_epilogue_supported)
def mxfp8_gemm_epilogue(x, weight, bias=None, *, activation=None, residual=None, row_mask=None, out_quant=False):
    a_q, a_scales = x
    w_q, w_scales = weight
    if row_mask is not None:
        a_q = a_q.view(torch.int8).masked_fill((row_mask == 0)[:, None], 0).view(torch.float8_e4m3fn)
    a_mx = _unpack_swizzle(a_scales, a_q.shape[0], a_q.shape[1])
    y = _mx_matmul(a_q, a_mx, w_q, w_scales, bias)
    if activation is not None:
        y = _ACTIVATIONS[activation](y)
    if out_quant:
        return mxfp8_quantize(y)
    if residual is None:
        return y
    return y + residual


def _gemm_glu_quant_supported(x, weight) -> bool:
    if not (isinstance(x, (tuple, list)) and len(x) == 2 and isinstance(weight, (tuple, list)) and len(weight) == 2):
        return False
    a_q, a_scales = x
    w_q, w_scales = weight
    return _pair_supported(a_q, a_scales, w_q, w_scales) and w_q.shape[0] % (2 * BLOCK) == 0


@register("mxfp8_gemm_glu_quantize", backend="ascend", priority=PRIORITY, platforms=_MXFP8_PLATFORMS,
          requires=_MXFP8_REQUIRES, version=_MXFP8_VERSION, deterministic=False)
@partial(reference.gemm_glu_quantize, check=_gemm_glu_quant_supported)
def mxfp8_gemm_glu_quantize(x, weight):
    a_q, a_scales = x
    w_q, w_scales = weight
    a_mx = _unpack_swizzle(a_scales, a_q.shape[0], a_q.shape[1])
    gu = _mx_matmul(a_q, a_mx, w_q, w_scales, None)
    return mxfp8_silu_mul_quantize(gu)


def _qkv_rope_epilogue_supported(x, weight, bias, cos, sin, num_heads, head_dim) -> bool:
    if not (isinstance(x, (tuple, list)) and len(x) == 2 and isinstance(weight, (tuple, list)) and len(weight) == 2):
        return False
    a_q, a_scales = x
    w_q, w_scales = weight
    if not _pair_supported(a_q, a_scales, w_q, w_scales, bias):
        return False
    m = a_q.shape[0]
    if w_q.shape[0] != 3 * num_heads * head_dim:
        return False
    if not (torch.is_tensor(cos) and torch.is_tensor(sin)):
        return False
    if (
        cos.device != a_q.device or sin.device != a_q.device
        or cos.dtype != torch.float32 or sin.dtype != torch.float32
        or cos.ndim != 2 or sin.shape != cos.shape or cos.shape[0] != m
        or 2 * cos.shape[1] > head_dim
    ):
        return False
    return True


@register("mxfp8_qkv_rope_epilogue", backend="ascend", priority=PRIORITY, platforms=_MXFP8_PLATFORMS,
          requires=_MXFP8_REQUIRES, version=_MXFP8_VERSION, deterministic=False)
@partial(reference.qkv_rope_epilogue, check=_qkv_rope_epilogue_supported)
def mxfp8_qkv_rope_epilogue(x, weight, bias, cos, sin, num_heads, head_dim):
    a_q, a_scales = x
    w_q, w_scales = weight
    a_mx = _unpack_swizzle(a_scales, a_q.shape[0], a_q.shape[1])
    y = _mx_matmul(a_q, a_mx, w_q, w_scales, bias)
    m = y.shape[0]
    if num_heads == 16 and head_dim == 64 and cos.shape[1] == 32:
        out = torch.empty_like(y)
        if _native.launch_kernel(
            "rope_qk_hd64_bf16",
            (out, y, cos.contiguous(), sin.contiguous()),
            (m,),
        ):
            return out
    if 2 * cos.shape[1] == head_dim and callable(getattr(torch_npu, "npu_rotary_mul", None)):
        cached = getattr(cos, "_xinfer_rope_cs_bf16", None)
        if cached is not None and cached[0] is sin:
            c2, s2 = cached[1], cached[2]
        else:
            c2 = torch.cat((cos, cos), dim=-1).view(1, m, 1, head_dim).to(torch.bfloat16)
            s2 = torch.cat((sin, sin), dim=-1).view(1, m, 1, head_dim).to(torch.bfloat16)
            cos._xinfer_rope_cs_bf16 = (sin, c2, s2)
        rot_cols = 2 * num_heads * head_dim
        rot_qk = torch_npu.npu_rotary_mul(
            y[:, :rot_cols].view(1, m, 2 * num_heads, head_dim),
            c2,
            s2,
            rotary_mode="half",
        ).view(m, rot_cols)
        return torch.cat((rot_qk, y[:, rot_cols:]), dim=1)
    return rope_qk_heads(y.float(), cos, sin, num_heads, head_dim).to(torch.bfloat16)
