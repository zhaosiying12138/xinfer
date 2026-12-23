"""Native Ascend 950DT HiFloat8 (HiF8) operators via CANN 9.3.0 / TorchNPU and TileLang AOT.

Uses per-tensor static quantization (3-stage pipelined TileLang ``ROUND_H`` -> ``asc_float2hif8_rna_sat``
vector kernels and ``npu_quant_matmul`` / pure-Cube ``hf8_smallm_cube``) alongside selective
dynamic per-tensor / per-token activation quantization and version-checked caches.
"""

from __future__ import annotations

from collections import OrderedDict
import os

import torch
import torch.nn.functional as F

from xinfer.ops.backends.ascend import _aot, _native
from xinfer.ops.backends.ascend._support import PLATFORMS, PRIORITY, partial
from xinfer.ops.backends.ascend.bf16 import norm as ascend_norm
from xinfer.ops.backends.ascend.bf16._rotary import has_npu_rotary, npu_packed_qkv_rope
from xinfer.ops.backends.ascend.hifp8 import matmul as _mm
from xinfer.ops.layout.mxfp8 import rope_table_cos_sin
from xinfer.ops.reference import hifloat8 as reference, norm as norm_ref
from xinfer.ops.reference.gemm import rope_qk_heads
from xinfer.ops.registry import register

try:
    import torch_npu
except ImportError:  # CPU-only installs import this module without registering
    torch_npu = None

_HF8_DTYPE = getattr(torch_npu, "hifloat8", None) if torch_npu is not None else None
_HAS_HF8 = (
    torch_npu is not None
    and _HF8_DTYPE is not None
    and callable(getattr(torch_npu, "npu_quant_matmul", None))
    and (
        callable(getattr(torch_npu, "npu_quantize", None))
        or callable(getattr(torch_npu, "npu_dynamic_quant", None))
    )
)
_HF8_REQUIRES = torch_npu if _HAS_HF8 else None
_HF8_PLATFORMS = PLATFORMS or ("ascend950dt9582",)
_HF8_VERSION = None if not _HAS_HF8 else f"torch_npu {torch_npu.__version__}"

_ACTIVATIONS = {
    "silu": F.silu,
    "gelu": lambda y: F.gelu(y, approximate="none"),
    "gelu_tanh": lambda y: F.gelu(y, approximate="tanh"),
}

_CONST_ATTN_CACHE: OrderedDict[int, tuple[torch.Tensor, ...]] = OrderedDict()


def _const_attn_tensors(device: torch.device) -> tuple[torch.Tensor, ...]:
    idx = 0 if device.index is None else int(device.index)
    entry = _CONST_ATTN_CACHE.get(idx)
    if entry is None:
        entry = (
            torch.ones((1,), dtype=torch.float32, device=device),
            torch.zeros((1,), dtype=torch.float32, device=device),
            torch.full((1,), 1.0 / reference.HIFLOAT8_DYN_MAX, dtype=torch.float32, device=device),
            torch.empty((1,), dtype=torch.bfloat16, device=device),
            torch.empty((1,), dtype=torch.uint8, device=device),
            torch.zeros((1,), dtype=torch.int32, device=device),
        )
        _CONST_ATTN_CACHE[idx] = entry
        _CONST_ATTN_CACHE.move_to_end(idx)
        while len(_CONST_ATTN_CACHE) > 64:
            _CONST_ATTN_CACHE.popitem(last=False)
    return entry


def _scalar_scale(scale: torch.Tensor | float | None, device: torch.device) -> torch.Tensor | None:
    return _mm.prepare_scale(scale, device)


def _quantize_static_scalar(xc: torch.Tensor, s_scalar: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    xc2 = xc.reshape(-1, xc.shape[-1])
    if _native.enabled() and xc.dtype == torch.bfloat16 and xc2.shape[1] % 32 == 0:
        q = torch.empty(xc.shape, dtype=torch.uint8, device=xc.device)
        if _aot.launch("hf8_static_quant", (q.reshape(xc2.shape), xc2, s_scalar), (xc2.shape[0], xc2.shape[1])):
            return q, s_scalar
    if callable(getattr(torch_npu, "npu_quantize", None)):
        def _make_safe():
            return torch.where(s_scalar > 0, s_scalar, torch.ones_like(s_scalar)).float()

        if _mm._ver(s_scalar) is None:
            safe_s = _make_safe()
        else:
            try:
                safe_s = _native.derived("hifloat8_safe_scale_f32", s_scalar, _make_safe)
            except RuntimeError:
                safe_s = _make_safe()
        q = torch_npu.npu_quantize(xc, safe_s, None, _HF8_DTYPE, -1, True)
        q_u8 = q.view(torch.uint8)
        q_u8 = torch.where(torch.isnan(xc), torch.full_like(q_u8, 0x80), q_u8)
        return q_u8.contiguous(), s_scalar
    return reference.quantize(xc, scale=s_scalar, per_tensor=True)


def _quantize_ok(x, *, scale=None, per_tensor: bool = False) -> bool:
    return (
        x.device.type == "npu"
        and x.ndim >= 2
        and x.numel() > 0
        and x.dtype in (torch.bfloat16, torch.float16)
        and (not torch.is_tensor(scale) or scale.device == x.device)
    )


@register("hifloat8_quantize", backend="ascend", priority=PRIORITY, platforms=_HF8_PLATFORMS,
          requires=_HF8_REQUIRES, version=_HF8_VERSION)
@partial(reference.quantize, check=_quantize_ok)
def hifloat8_quantize(x: torch.Tensor, *, scale=None, per_tensor: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    xc = x.contiguous()
    if scale is None:
        if per_tensor:
            res = _mm.dyn_pt_quant(xc)
            if res is not None:
                return res
            abs_x = torch.where(torch.isnan(xc), torch.zeros_like(xc), xc).abs()
            s_scalar = (abs_x.amax().reshape(1).float() / reference.HIFLOAT8_DYN_MAX).contiguous()
            return _quantize_static_scalar(xc, s_scalar)
        xc2 = xc.reshape(-1, xc.shape[-1])
        if _native.enabled() and xc.dtype == torch.bfloat16 and xc2.shape[1] % 64 == 0 and xc2.shape[1] <= 12288:
            q = torch.empty(xc.shape, dtype=torch.uint8, device=xc.device)
            s = torch.empty(xc.shape[:-1], dtype=torch.float32, device=xc.device)
            if _aot.launch("hf8_dynamic_quant", (q.reshape(xc2.shape), s.reshape(-1), xc2), xc2.shape):
                return q, s
        return reference.quantize(xc)
    s_scalar = _scalar_scale(scale, xc.device)
    if s_scalar is not None:
        return _quantize_static_scalar(xc, s_scalar)
    return reference.quantize(xc, scale=scale.to(device=xc.device, dtype=torch.float32), per_tensor=per_tensor)


def _pair_ok(a_q, a_scales, w_q, w_scales, bias=None) -> bool:
    if a_q.device.type != "npu" or a_q.dtype != torch.uint8 or w_q.dtype != torch.uint8:
        return False
    if w_q.device != a_q.device or a_scales.device != a_q.device or w_scales.device != a_q.device:
        return False
    if a_q.ndim < 2 or w_q.ndim != 2 or w_q.shape[1] != a_q.shape[-1]:
        return False
    m = a_q.numel() // a_q.shape[-1]
    if a_scales.dtype == torch.int64 and a_scales.numel() != 1:
        return False
    if m <= 0 or w_q.shape[0] <= 0 or a_scales.numel() not in (1, m) or w_scales.numel() not in (1, w_q.shape[0]):
        return False
    return bias is None or (
        bias.ndim == 1 and bias.shape[0] == w_q.shape[0] and bias.dtype in (torch.bfloat16, torch.float32)
    )


@register("hifloat8_gemm", backend="ascend", priority=PRIORITY, platforms=_HF8_PLATFORMS,
          requires=_HF8_REQUIRES, version=_HF8_VERSION, deterministic=False)
@partial(reference.gemm, check=_pair_ok)
def hifloat8_gemm(a_q, a_scales, w_q, w_scales, bias=None):
    return _mm.hf8_matmul(a_q, a_scales, w_q, w_scales, bias)


def _norm_ok(x, weight, eps) -> bool:
    return (
        x.device.type == "npu"
        and x.ndim >= 2
        and x.numel() > 0
        and x.dtype in (torch.bfloat16, torch.float16)
        and weight.shape == (x.shape[-1],)
        and weight.dtype in (torch.bfloat16, torch.float32)
        and eps > 0
    )


def _layer_norm_fn():
    return ascend_norm.layer_norm_cast if ascend_norm.xc is not None else norm_ref.layer_norm_cast


def _rms_norm_fn():
    return ascend_norm.rms_norm if ascend_norm._rms is not None else norm_ref.rms_norm


def _add_rms_norm_fn():
    return ascend_norm.add_rms_norm if ascend_norm.norm_library is not None else norm_ref.add_rms_norm


def _zc_rms_norm_fn():
    return ascend_norm.zero_centered_rms_norm if ascend_norm._rms is not None else norm_ref.zero_centered_rms_norm


def _add_zc_rms_norm_fn():
    return (
        ascend_norm.add_zero_centered_rms_norm
        if getattr(ascend_norm, "canonical_add_zc", None) is not None or ascend_norm._add_rms is not None
        else norm_ref.add_zero_centered_rms_norm
    )


@register("hifloat8_layer_norm_quantize", backend="ascend", priority=PRIORITY, platforms=_HF8_PLATFORMS,
          requires=_HF8_REQUIRES, version=_HF8_VERSION)
@partial(
    reference.layer_norm_quantize,
    check=lambda x, weight, bias, eps, **kw: _norm_ok(x, weight, eps) and bias.shape == weight.shape,
)
def hifloat8_layer_norm_quantize(x, weight, bias, eps, *, scale=None, per_tensor: bool = False):
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    rows, k = x2.shape
    if _native.enabled() and x2.dtype == torch.bfloat16 and k % 64 == 0 and k <= 8192:
        gamma, beta = _mm.prepare_gamma(weight), _mm.prepare_bias(bias)
        eb, ikb = _mm.float_bits(eps), _mm.float_bits(1.0 / k)
        s_scalar = _scalar_scale(scale, x2.device)
        if s_scalar is not None:
            q = torch.empty(x2.shape, dtype=torch.uint8, device=x2.device)
            if _aot.launch("hf8_layernorm_static_quant", (x2, q, x2, x2, gamma, beta, s_scalar), (eb, ikb, rows, k, 0)):
                return q, s_scalar
        if scale is None and not per_tensor:
            q = torch.empty(x2.shape, dtype=torch.uint8, device=x2.device)
            s = torch.empty((rows,), dtype=torch.float32, device=x2.device)
            if _aot.launch("hf8_layernorm_dynamic_quant", (q, s, x2, gamma, beta), (eb, ikb, rows, k)):
                return q, s
        if scale is None and per_tensor:
            res = _mm.dyn_pt_layernorm(x2, weight, bias, eps)
            if res is not None:
                return res
    y = _layer_norm_fn()(x2, weight, bias, eps)
    return hifloat8_quantize(y, scale=scale, per_tensor=per_tensor)


def _launch_rmsnorm_quant(x, weight, eps, *, scale=None, per_tensor: bool = False, zero_centered: bool = False):
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    rows, k = x2.shape
    if _native.enabled() and x2.dtype == torch.bfloat16 and k % 64 == 0 and k <= 8192:
        gamma = _mm.prepare_gamma(weight, zero_centered=zero_centered)
        eb, ikb = _mm.float_bits(eps), _mm.float_bits(1.0 / k)
        s_scalar = _scalar_scale(scale, x2.device)
        if s_scalar is not None:
            q = torch.empty(x2.shape, dtype=torch.uint8, device=x2.device)
            if _aot.launch("hf8_rmsnorm_static_quant", (x2, q, x2, x2, gamma, s_scalar), (eb, ikb, rows, k, 0)):
                return q, s_scalar
        if scale is None and not per_tensor:
            q = torch.empty(x2.shape, dtype=torch.uint8, device=x2.device)
            s = torch.empty((rows,), dtype=torch.float32, device=x2.device)
            if _aot.launch("hf8_rmsnorm_dynamic_quant", (x2, q, s, x2, x2, gamma), (eb, ikb, rows, k, 0)):
                return q, s
        if scale is None and per_tensor:
            res = _mm.dyn_pt_rmsnorm(x2, weight, eps, zero_centered)
            if res is not None:
                return res
    fn = _zc_rms_norm_fn() if zero_centered else _rms_norm_fn()
    return hifloat8_quantize(fn(x2, weight, eps), scale=scale, per_tensor=per_tensor)


def _launch_add_rmsnorm_quant(
    x, residual, weight, eps, *, scale=None, per_tensor: bool = False, zero_centered: bool = False
):
    k = x.shape[-1]
    if _native.enabled() and x.dtype == torch.bfloat16 and k % 64 == 0 and k <= 8192:
        x2 = x.reshape(-1, k).contiguous()
        res2 = residual.reshape(-1, k).contiguous()
        rows = x2.shape[0]
        gamma = _mm.prepare_gamma(weight, zero_centered=zero_centered)
        eb, ikb = _mm.float_bits(eps), _mm.float_bits(1.0 / k)
        s_scalar = _scalar_scale(scale, x2.device)
        if s_scalar is not None:
            sum_out = torch.empty_like(x2)
            q = torch.empty(x2.shape, dtype=torch.uint8, device=x2.device)
            if _aot.launch("hf8_rmsnorm_static_quant", (sum_out, q, x2, res2, gamma, s_scalar), (eb, ikb, rows, k, 1)):
                return sum_out.reshape(x.shape), (q, s_scalar)
        if scale is None and not per_tensor:
            sum_out = torch.empty_like(x2)
            q = torch.empty(x2.shape, dtype=torch.uint8, device=x2.device)
            s = torch.empty((rows,), dtype=torch.float32, device=x2.device)
            if _aot.launch("hf8_rmsnorm_dynamic_quant", (sum_out, q, s, x2, res2, gamma), (eb, ikb, rows, k, 1)):
                return sum_out.reshape(x.shape), (q, s)
        if scale is None and per_tensor:
            res = _mm.dyn_pt_add_rmsnorm(x2, res2, weight, eps, zero_centered, x.shape)
            if res is not None:
                return res
    fn = _add_zc_rms_norm_fn() if zero_centered else _add_rms_norm_fn()
    x_sum, normed = fn(x, residual, weight, eps)
    return x_sum, hifloat8_quantize(normed.reshape(-1, k), scale=scale, per_tensor=per_tensor)


@register("hifloat8_rms_norm_quantize", backend="ascend", priority=PRIORITY, platforms=_HF8_PLATFORMS,
          requires=_HF8_REQUIRES, version=_HF8_VERSION)
@partial(reference.rms_norm_quantize, check=lambda x, weight, eps, **kw: _norm_ok(x, weight, eps))
def hifloat8_rms_norm_quantize(x, weight, eps, *, scale=None, per_tensor: bool = False):
    return _launch_rmsnorm_quant(x, weight, eps, scale=scale, per_tensor=per_tensor, zero_centered=False)


@register("hifloat8_add_rms_norm_quantize", backend="ascend", priority=PRIORITY, platforms=_HF8_PLATFORMS,
          requires=_HF8_REQUIRES, version=_HF8_VERSION)
@partial(
    reference.add_rms_norm_quantize,
    check=lambda x, residual, weight, eps, **kw: (
        _norm_ok(x, weight, eps) and residual.shape == x.shape and residual.dtype == x.dtype
    ),
)
def hifloat8_add_rms_norm_quantize(x, residual, weight, eps, *, scale=None, per_tensor: bool = False):
    return _launch_add_rmsnorm_quant(x, residual, weight, eps, scale=scale, per_tensor=per_tensor, zero_centered=False)


@register("hifloat8_zero_centered_rms_norm_quantize", backend="ascend", priority=PRIORITY, platforms=_HF8_PLATFORMS,
          requires=_HF8_REQUIRES, version=_HF8_VERSION)
@partial(reference.zero_centered_rms_norm_quantize, check=lambda x, weight, eps, **kw: _norm_ok(x, weight, eps))
def hifloat8_zero_centered_rms_norm_quantize(x, weight, eps, *, scale=None, per_tensor: bool = False):
    return _launch_rmsnorm_quant(x, weight, eps, scale=scale, per_tensor=per_tensor, zero_centered=True)


@register("hifloat8_add_zero_centered_rms_norm_quantize", backend="ascend", priority=PRIORITY, platforms=_HF8_PLATFORMS,
          requires=_HF8_REQUIRES, version=_HF8_VERSION)
@partial(
    reference.add_zero_centered_rms_norm_quantize,
    check=lambda x, residual, weight, eps, **kw: (
        _norm_ok(x, weight, eps) and residual.shape == x.shape and residual.dtype == x.dtype
    ),
)
def hifloat8_add_zero_centered_rms_norm_quantize(x, residual, weight, eps, *, scale=None, per_tensor: bool = False):
    return _launch_add_rmsnorm_quant(x, residual, weight, eps, scale=scale, per_tensor=per_tensor, zero_centered=True)


@register("hifloat8_silu_mul_quantize", backend="ascend", priority=PRIORITY, platforms=_HF8_PLATFORMS,
          requires=_HF8_REQUIRES, version=_HF8_VERSION)
@partial(
    reference.silu_mul_quantize,
    check=lambda gate_up, **kw: (
        gate_up.device.type == "npu"
        and gate_up.ndim == 2
        and gate_up.dtype in (torch.bfloat16, torch.float16)
        and gate_up.shape[0] > 0
        and gate_up.shape[1] > 0
        and gate_up.shape[1] % 2 == 0
    ),
)
def hifloat8_silu_mul_quantize(gate_up, *, scale=None, per_tensor: bool = False):
    rows, n = gate_up.shape[0], gate_up.shape[1] // 2
    if _native.enabled() and gate_up.dtype == torch.bfloat16 and n % 64 == 0 and n <= 12288:
        s_scalar = _scalar_scale(scale, gate_up.device)
        if s_scalar is not None:
            q = torch.empty((rows, n), dtype=torch.uint8, device=gate_up.device)
            if _aot.launch("hf8_swiglu_static_quant", (q, gate_up.contiguous(), s_scalar), (rows, n)):
                return q, s_scalar
        if scale is None and not per_tensor:
            q = torch.empty((rows, n), dtype=torch.uint8, device=gate_up.device)
            s = torch.empty((rows,), dtype=torch.float32, device=gate_up.device)
            if _aot.launch("hf8_swiglu_dynamic_quant", (q, s, gate_up.contiguous()), (rows, n)):
                return q, s
        if scale is None and per_tensor:
            res = _mm.dyn_pt_swiglu(gate_up)
            if res is not None:
                return res
    if callable(getattr(torch_npu, "npu_swiglu", None)):
        act = torch_npu.npu_swiglu(gate_up.contiguous(), dim=-1)
    else:
        g, u = gate_up.float().chunk(2, dim=-1)
        act = (F.silu(g) * u).to(gate_up.dtype)
    return hifloat8_quantize(act, scale=scale, per_tensor=per_tensor)


def _gemm_epilogue_ok(
    x, weight, bias=None, *, activation=None, residual=None, row_mask=None, out_quant=False, **kw
) -> bool:
    if not (isinstance(x, (tuple, list)) and len(x) == 2 and isinstance(weight, (tuple, list)) and len(weight) == 2):
        return False
    if not _pair_ok(x[0], x[1], weight[0], weight[1], bias):
        return False
    if activation is not None and activation not in _ACTIVATIONS:
        return False
    m, n = x[0].numel() // x[0].shape[-1], weight[0].shape[0]
    lead = tuple(x[0].shape[:-1])
    if residual is not None and (
        out_quant or residual.dtype != torch.bfloat16 or tuple(residual.shape) not in ((m, n), lead + (n,))
    ):
        return False
    if row_mask is not None and (tuple(row_mask.shape) not in ((m,), lead) or row_mask.numel() != m):
        return False
    return True


@register("hifloat8_gemm_epilogue", backend="ascend", priority=PRIORITY, platforms=_HF8_PLATFORMS,
          requires=_HF8_REQUIRES, version=_HF8_VERSION, deterministic=False)
@partial(reference.gemm_epilogue, check=_gemm_epilogue_ok)
def hifloat8_gemm_epilogue(
    x, weight, bias=None, *, activation=None, residual=None, row_mask=None,
    out_quant=False, out_scale=None, out_per_tensor=False,
):
    a_q, a_scales = x
    w_q, w_scales = weight
    m = a_q.numel() // a_q.shape[-1]
    if row_mask is not None and _mm._is_internal_qparam(a_scales):
        # Packed qparam cannot be multiplied by mask; mask activation effect on GEMM output, then add bias.
        y = _mm.hf8_matmul(a_q, a_scales, w_q, w_scales, None)
        y_f = y.float() * row_mask.to(device=y.device, dtype=torch.float32).reshape(*y.shape[:-1], 1)
        if bias is not None:
            y_f = y_f + bias.to(device=y.device, dtype=torch.float32)
        y = y_f.to(y.dtype)
    else:
        if row_mask is not None:
            mask_f32 = row_mask.to(device=a_q.device, dtype=torch.float32).reshape(m)
            a_sc_f = a_scales.to(device=a_q.device, dtype=torch.float32)
            a_sc_exp = a_sc_f.reshape(1).expand(m) if a_sc_f.numel() == 1 else a_sc_f.reshape(m)
            a_scales = a_sc_exp.contiguous() * mask_f32
        y = _mm.hf8_matmul(a_q, a_scales, w_q, w_scales, bias)
    if out_quant and _native.enabled() and y.dtype == torch.bfloat16 and y.shape[-1] % 64 == 0 and y.shape[-1] <= 12288:
        y2 = y.reshape(-1, y.shape[-1]).contiguous()
        rows, cols = y2.shape
        s_scalar = _scalar_scale(out_scale, y2.device)
        if activation == "gelu_tanh":
            if s_scalar is not None:
                q_out = torch.empty(y2.shape, dtype=torch.uint8, device=y2.device)
                if _aot.launch("hf8_gelu_tanh_static_quant", (q_out, y2, s_scalar), (rows, cols)):
                    return q_out.reshape(y.shape), s_scalar
            if out_scale is None and not out_per_tensor:
                q_out = torch.empty(y2.shape, dtype=torch.uint8, device=y2.device)
                s_out = torch.empty((rows,), dtype=torch.float32, device=y2.device)
                if _aot.launch("hf8_gelu_tanh_dynamic_quant", (q_out, s_out, y2), (rows, cols)):
                    return q_out.reshape(y.shape), s_out.reshape(y.shape[:-1])
            if out_scale is None and out_per_tensor:
                res = _mm.dyn_pt_gelu_tanh(y2, y.shape)
                if res is not None:
                    return res
        elif activation == "gelu" and s_scalar is not None:
            q_out = torch.empty(y2.shape, dtype=torch.uint8, device=y2.device)
            if _aot.launch("hf8_gelu_static_quant", (q_out, y2, s_scalar), (rows, cols)):
                return q_out.reshape(y.shape), s_scalar
    if activation is not None:
        y = _ACTIVATIONS[activation](y.float()).to(y.dtype)
    if out_quant:
        return hifloat8_quantize(y, scale=out_scale, per_tensor=out_per_tensor)
    if residual is None:
        return y
    return (y.to(torch.bfloat16).float() + residual.reshape(y.shape).to(device=y.device, dtype=torch.float32)).to(
        torch.bfloat16
    )


@register("hifloat8_gemm_glu_quantize", backend="ascend", priority=PRIORITY, platforms=_HF8_PLATFORMS,
          requires=_HF8_REQUIRES, version=_HF8_VERSION, deterministic=False)
@partial(reference.gemm_glu_quantize,
         check=lambda x, weight, **kw: isinstance(x, (tuple, list)) and isinstance(weight, (tuple, list))
         and _pair_ok(x[0], x[1], weight[0], weight[1]) and weight[0].shape[0] % 2 == 0)
def hifloat8_gemm_glu_quantize(x, weight, *, scale=None, per_tensor: bool = False):
    gu = _mm.hf8_matmul(x[0], x[1], weight[0], weight[1], None)
    return hifloat8_silu_mul_quantize(gu, scale=scale, per_tensor=per_tensor)


@register("hifloat8_qkv_rope_epilogue", backend="ascend", priority=PRIORITY, platforms=_HF8_PLATFORMS,
          requires=_HF8_REQUIRES, version=_HF8_VERSION, deterministic=False)
@partial(reference.qkv_rope_epilogue,
         check=lambda x, weight, bias, cos, sin, num_heads, head_dim:
         isinstance(x, (tuple, list)) and isinstance(weight, (tuple, list))
         and _pair_ok(x[0], x[1], weight[0], weight[1], bias)
         and cos.ndim == 2 and sin.shape == cos.shape and cos.shape[0] == x[0].numel() // x[0].shape[-1]
         and weight[0].shape[0] == 3 * num_heads * head_dim)
def hifloat8_qkv_rope_epilogue(x, weight, bias, cos, sin, num_heads, head_dim):
    y = _mm.hf8_matmul(x[0], x[1], weight[0], weight[1], bias)
    if 2 * cos.shape[1] == head_dim and has_npu_rotary():
        return npu_packed_qkv_rope(y, cos, sin, num_heads, head_dim)
    return rope_qk_heads(y.float(), cos, sin, num_heads, head_dim).to(torch.bfloat16)


def _hifloat8_qkv_rope_split(x, weight, bias, cos, sin, num_heads, head_dim):
    """Fused Vision QKV HiFloat8 GEMM (BF16 + fused bias) + 2-stage ``hf8_qkv_rope_split``."""
    a_q, a_scales = x
    w_q, w_scales = weight
    num_heads, head_dim = int(num_heads), int(head_dim)
    q_dim = num_heads * head_dim
    y = _mm.hf8_matmul(a_q, a_scales, w_q, w_scales, bias)
    rows = y.shape[0]
    rot_half = int(cos.shape[-1])
    if (
        _native.enabled()
        and y.dtype == torch.bfloat16
        and q_dim % 64 == 0
        and q_dim <= 2048
        and head_dim % 16 == 0
        and head_dim <= 256
        and rot_half % 8 == 0
    ):
        packed = torch.empty((3, rows, num_heads, head_dim), dtype=torch.bfloat16, device=y.device)
        cos32 = cos.float().contiguous()
        sin32 = sin.float().contiguous()
        if _aot.launch(
            "hf8_qkv_rope_split",
            (packed.view(-1), y.contiguous().view(-1), cos32.view(-1), sin32.view(-1)),
            (rows, num_heads, head_dim, rot_half),
        ):
            return packed.unbind(0)
    roped = rope_qk_heads(y.float(), cos, sin, num_heads, head_dim).to(torch.bfloat16)
    return roped.view(rows, 3, num_heads, head_dim).unbind(1)


def _hifloat8_qkv_bias_rope_kvcache(
    x, weight, bias, cos, sin, keys, values, num_heads, kv_heads, head_dim, *, start: int = 0, q_bnsd: bool = True
):
    """General fused QKV GEMM + optional FP32 bias + FP32 RoPE + KV-cache write (prefill & action)."""
    a_q, a_scales = x
    w_q, w_scales = weight
    rot_half = int(cos.shape[-1])
    tot_dim = (num_heads + 2 * kv_heads) * head_dim
    y = _mm.hf8_matmul(a_q, a_scales, w_q, w_scales, None)
    m = y.shape[0]
    start_int = int(start)
    kv_shape_ok = (
        keys.ndim == 3
        and values.ndim == 3
        and keys.shape == values.shape
        and keys.shape[0] == kv_heads
        and keys.shape[2] == head_dim
    )
    can_fuse = (
        _native.enabled()
        and kv_shape_ok
        and keys.dtype == torch.bfloat16
        and values.dtype == torch.bfloat16
        and keys.device == y.device
        and values.device == y.device
        and cos.device == y.device
        and sin.device == y.device
        and (bias is None or (bias.device == y.device and bias.numel() >= tot_dim))
        and m > 0
        and head_dim % 64 == 0
        and 64 <= head_dim <= 256
        and tot_dim <= 8192
        and rot_half % 8 == 0
        and 0 <= rot_half <= head_dim // 2
        and cos.numel() >= m * rot_half
        and sin.numel() >= m * rot_half
        and 0 <= start_int
        and start_int + m <= int(keys.shape[1])
        and keys.is_contiguous()
        and values.is_contiguous()
    )
    if can_fuse:
        q_out = torch.empty(
            (num_heads, m, head_dim) if q_bnsd else (1, m, num_heads, head_dim),
            dtype=torch.bfloat16, device=y.device,
        )
        b_f32 = _mm.prepare_bias(bias) if bias is not None else cos
        c_arg = cos.reshape(-1, rot_half)[:m].float().contiguous() if rot_half > 0 else cos.float().contiguous()
        s_arg = sin.reshape(-1, rot_half)[:m].float().contiguous() if rot_half > 0 else sin.float().contiguous()
        if _aot.launch(
            "hf8_qkv_bias_rope_kvcache",
            (q_out, keys, values, y, b_f32, c_arg, s_arg),
            (
                m, num_heads, kv_heads, head_dim, rot_half, int(keys.shape[1]), start_int,
                int(bias is not None), int(q_bnsd),
            ),
        ):
            if q_bnsd:
                return q_out.transpose(0, 1)[None], keys.transpose(0, 1)[None], values.transpose(0, 1)[None]
            return q_out
    # Non-fused fallback: FP32 bias add + FP32 partial rotate-half RoPE (round once to BF16), GQA-aware.
    y32 = y.float()
    if bias is not None:
        y32 = y32 + bias.to(device=y32.device, dtype=torch.float32)
    q_dim, kv_dim = num_heads * head_dim, kv_heads * head_dim
    q_raw, k_raw, v_raw = y32.split((q_dim, kv_dim, kv_dim), dim=-1)
    q_h = q_raw.view(m, num_heads, head_dim)
    k_h = k_raw.view(m, kv_heads, head_dim)
    if rot_half > 0:
        c_rows = cos.reshape(-1, cos.shape[-1])
        s_rows = sin.reshape(-1, sin.shape[-1])
        if c_rows.shape[0] < m or s_rows.shape[0] < m or c_rows.shape[1] < rot_half or s_rows.shape[1] < rot_half:
            raise ValueError(
                f"cos/sin tables too small for m={m}, rot_half={rot_half}: "
                f"got cos {tuple(cos.shape)} and sin {tuple(sin.shape)}"
            )
        c = c_rows[:m, :rot_half].to(device=y32.device, dtype=torch.float32)[:, None, :]
        s = s_rows[:m, :rot_half].to(device=y32.device, dtype=torch.float32)[:, None, :]

        def _rot(t: torch.Tensor) -> torch.Tensor:
            a, b = t[..., :rot_half], t[..., rot_half : 2 * rot_half]
            return torch.cat((a * c - b * s, b * c + a * s, t[..., 2 * rot_half :]), dim=-1)

        q_h, k_h = _rot(q_h), _rot(k_h)
    q_bf = q_h.to(torch.bfloat16)
    k_bf = k_h.to(torch.bfloat16)
    v_bf = v_raw.view(m, kv_heads, head_dim).to(torch.bfloat16)
    cap_k = int(keys.shape[1]) if keys.ndim >= 2 else -1
    cap_v = int(values.shape[1]) if values.ndim >= 2 else -1
    if start_int < 0 or cap_k < 0 or start_int + m > cap_k or start_int + m > cap_v:
        raise ValueError(
            f"KV cache write range [{start_int}, {start_int + m}) out of bounds for capacities ({cap_k}, {cap_v})"
        )
    keys[:, start_int : start_int + m].copy_(k_bf.transpose(0, 1))
    values[:, start_int : start_int + m].copy_(v_bf.transpose(0, 1))
    q_ret = q_bf.view(1, m, num_heads, head_dim)
    if q_bnsd:
        return q_ret, keys.transpose(0, 1)[None], values.transpose(0, 1)[None]
    return q_ret


def _hifloat8_qkv_norm_rope_kvcache(
    x, weight, q_norm, k_norm, cos, sin, keys, values, start, num_heads, kv_heads, head_dim, rotary_dim, eps,
    *, emit_q_gate: bool = True, q_gate_interleaved: bool = False,
):
    """General fused ``[Q|K|V|Gate]`` or ``[Q·gate|K|V]`` QK-RMSNorm + FP32 partial RoPE + KV-cache write.

    Runs the verified Python composition by default; the TileLang epilogue is an opt-in fast path enabled
    with ``XINFER_HF8_KVCACHE_NORM_ROPE_AOT=1`` on supported aligned shapes (otherwise safely falls back).
    """
    a_q, a_scales = x
    w_q, w_scales = weight
    packed = _mm.hf8_matmul(a_q, a_scales, w_q, w_scales, None)
    m = packed.shape[0]
    rot_half = int(rotary_dim) // 2
    tot_dim = (2 * num_heads + 2 * kv_heads) * head_dim
    start_int = int(start)
    use_aot = os.environ.get("XINFER_HF8_KVCACHE_NORM_ROPE_AOT", "0") == "1"
    kv_shape_ok = (
        keys.ndim == 3
        and values.ndim == 3
        and keys.shape == values.shape
        and keys.shape[0] == kv_heads
        and keys.shape[2] == head_dim
    )
    if (
        use_aot
        and _native.enabled()
        and kv_shape_ok
        and keys.dtype == torch.bfloat16
        and values.dtype == torch.bfloat16
        and keys.device == packed.device
        and values.device == packed.device
        and cos.device == packed.device
        and sin.device == packed.device
        and q_norm.device == packed.device
        and k_norm.device == packed.device
        and 0 < head_dim <= 256
        and head_dim % 64 == 0
        and 0 < rot_half <= 128
        and rot_half % 32 == 0
        and rot_half <= head_dim // 2
        and kv_heads <= num_heads
        and packed.is_contiguous()
        and packed.shape[-1] == tot_dim
        and tot_dim <= 8192
        and m > 0
        and q_norm.numel() >= head_dim
        and k_norm.numel() >= head_dim
        and cos.shape[-1] >= rot_half
        and sin.shape[-1] >= rot_half
        and cos.numel() >= m * rot_half
        and sin.numel() >= m * rot_half
        and 0 <= start_int
        and start_int + m <= int(keys.shape[1])
        and keys.is_contiguous()
        and values.is_contiguous()
    ):
        q_bnsd = torch.empty((num_heads, m, head_dim), dtype=torch.bfloat16, device=packed.device)
        gate_out = torch.empty((m, num_heads * head_dim), dtype=torch.bfloat16, device=packed.device)
        q_gamma = _mm.prepare_gamma(q_norm, zero_centered=True)
        k_gamma = _mm.prepare_gamma(k_norm, zero_centered=True)
        c_f32 = cos.reshape(-1, cos.shape[-1])[:m, :rot_half].float().contiguous()
        s_f32 = sin.reshape(-1, sin.shape[-1])[:m, :rot_half].float().contiguous()
        if _aot.launch(
            "hf8_qkv_norm_rope_kvcache",
            (q_bnsd, keys, values, gate_out, packed, q_gamma, k_gamma, c_f32, s_f32),
            (
                _mm.float_bits(eps), _mm.float_bits(1.0 / head_dim),
                m, num_heads, kv_heads, head_dim, rot_half, int(keys.shape[1]), start_int,
                int(emit_q_gate), int(q_gate_interleaved),
            ),
        ):
            return (q_bnsd, gate_out) if emit_q_gate else (None, None)
    q_dim, kv_dim = num_heads * head_dim, kv_heads * head_dim
    if q_gate_interleaved:
        qg_raw, k_raw, v_raw = packed.split((2 * q_dim, kv_dim, kv_dim), dim=-1)
        qg = qg_raw.view(m, num_heads, 2, head_dim)
        q_raw, gate_rows = qg[:, :, 0, :].reshape(m, q_dim), qg[:, :, 1, :].reshape(m, q_dim).contiguous()
    else:
        q_raw, k_raw, v_raw, gate_rows = packed.split((q_dim, kv_dim, kv_dim, q_dim), dim=-1)
    q_normed = _zc_rms_norm_fn()(q_raw.reshape(-1, head_dim).contiguous(), q_norm, eps)
    k_normed = _zc_rms_norm_fn()(k_raw.reshape(-1, head_dim).contiguous(), k_norm, eps)
    from xinfer.ops.backends.ascend.bf16.rope import rope_full

    if cos.shape[-1] == 0 or sin.shape[-1] == 0:
        raise ValueError(f"cos/sin must have non-empty last dim, got {tuple(cos.shape)} and {tuple(sin.shape)}")
    c_rows = cos.reshape(-1, cos.shape[-1])[:m, :rot_half] if rot_half > 0 else cos.reshape(-1, cos.shape[-1])[:m, :0]
    s_rows = sin.reshape(-1, sin.shape[-1])[:m, :rot_half] if rot_half > 0 else sin.reshape(-1, sin.shape[-1])[:m, :0]
    if c_rows.shape[1] < rot_half or s_rows.shape[1] < rot_half or c_rows.shape[0] < m or s_rows.shape[0] < m:
        raise ValueError(
            f"cos/sin tables too small for m={m}, rotary_dim={rotary_dim}: "
            f"got cos {tuple(cos.shape)} and sin {tuple(sin.shape)}"
        )
    q_rot, k_rot = rope_full(
        q_normed.view(1, m, num_heads, head_dim),
        k_normed.view(1, m, kv_heads, head_dim),
        c_rows.to(device=q_normed.device, dtype=torch.float32).reshape(1, m, -1).contiguous(),
        s_rows.to(device=q_normed.device, dtype=torch.float32).reshape(1, m, -1).contiguous(),
        int(rotary_dim),
    )
    cap_k = int(keys.shape[1]) if keys.ndim >= 2 else -1
    cap_v = int(values.shape[1]) if values.ndim >= 2 else -1
    if start_int < 0 or cap_k < 0 or start_int + m > cap_k or start_int + m > cap_v:
        raise ValueError(
            f"KV cache write range [{start_int}, {start_int + m}) out of bounds for capacities ({cap_k}, {cap_v})"
        )
    keys[:, start_int : start_int + m].copy_(k_rot[0].transpose(0, 1))
    values[:, start_int : start_int + m].copy_(v_raw.view(m, kv_heads, head_dim).transpose(0, 1))
    return (q_rot[0].transpose(0, 1).contiguous(), gate_rows) if emit_q_gate else (None, None)


def _hf8_norm_rope_common_ok(
    head_dim: int, rot_half: int, num_heads: int, kv_heads: int, m: int, cos, sin, dev, packed
) -> bool:
    """Exact kernel-supported domain for ``hf8_qkv_norm_rope_*_hf8`` STATIC_ASCENDC wrappers."""
    if head_dim <= 0 or head_dim % 64 != 0 or head_dim > 256:
        return False
    # Non-32 branch steps by 64 channels per loop trip (rh_chunks = rot_half >> 6); 32 has its own branch.
    if rot_half != 32 and (rot_half <= 0 or rot_half % 64 != 0):
        return False
    if rot_half > head_dim // 2 or m <= 0:
        return False
    if num_heads <= 0 or kv_heads <= 0 or kv_heads > num_heads:
        return False
    if num_heads * head_dim > 4096 or kv_heads * head_dim > 2048:
        return False
    tot_dim = (2 * num_heads + 2 * kv_heads) * head_dim
    if not packed.is_contiguous() or packed.shape[-1] != tot_dim:
        return False
    if cos.ndim < 1 or sin.ndim < 1 or cos.shape[-1] < rot_half or sin.shape[-1] < rot_half:
        return False
    if cos.numel() < m * rot_half or sin.numel() < m * rot_half:
        return False
    return cos.device == dev and sin.device == dev


def _hifloat8_qkv_norm_rope_kvcache_hf8(
    x, weight, q_norm, k_norm, cos, sin, keys_hf8, vals_hf8, kv_scales,
    start, num_heads, kv_heads, head_dim, rotary_dim, eps,
):
    a_q, a_scales = x
    w_q, w_scales = weight
    packed = _mm.hf8_matmul(a_q, a_scales, w_q, w_scales, None)
    m = packed.shape[0]
    rot_half = int(rotary_dim) // 2
    start_int = int(start)
    dev = packed.device
    kv_shape_ok = (
        keys_hf8.ndim == 3
        and vals_hf8.ndim == 3
        and keys_hf8.shape == vals_hf8.shape
        and keys_hf8.shape[0] == kv_heads
        and keys_hf8.shape[2] == head_dim
    )
    env_ok = _hf8_norm_rope_common_ok(head_dim, rot_half, num_heads, kv_heads, m, cos, sin, dev, packed)
    if not (
        env_ok
        and kv_shape_ok
        and keys_hf8.dtype == torch.uint8
        and vals_hf8.dtype == torch.uint8
        and keys_hf8.device == dev
        and vals_hf8.device == dev
        and kv_scales.device == dev
        and kv_scales.numel() >= 2
        and q_norm.device == dev
        and k_norm.device == dev
        and keys_hf8.is_contiguous()
        and vals_hf8.is_contiguous()
        and 0 <= start_int
        and start_int + m <= int(keys_hf8.shape[1])
    ):
        raise RuntimeError(
            f"hf8_qkv_norm_rope_kvcache_hf8 unsupported launch envelope: m={m}, head_dim={head_dim}, "
            f"rot_half={rot_half}, num_heads={num_heads}, kv_heads={kv_heads}"
        )
    q_bnsd_hf8 = torch.empty((num_heads, m, head_dim), dtype=torch.uint8, device=dev)
    q_row_scales = torch.empty((m,), dtype=torch.float32, device=dev)
    gate_out = torch.empty((m, num_heads * head_dim), dtype=torch.bfloat16, device=dev)
    ok = _aot.launch(
        "hf8_qkv_norm_rope_kvcache_hf8",
        (
            q_bnsd_hf8, q_row_scales, keys_hf8, vals_hf8, gate_out, packed,
            _mm.prepare_gamma(q_norm, zero_centered=True),
            _mm.prepare_gamma(k_norm, zero_centered=True),
            cos.reshape(-1, cos.shape[-1])[:m, :rot_half].float().contiguous(),
            sin.reshape(-1, sin.shape[-1])[:m, :rot_half].float().contiguous(),
            kv_scales.float().contiguous(),
        ),
        (
            _mm.float_bits(eps), _mm.float_bits(1.0 / head_dim),
            m, num_heads, kv_heads, head_dim, rot_half, int(keys_hf8.shape[1]), start_int,
        ),
    )
    if not ok:
        raise RuntimeError("hf8_qkv_norm_rope_kvcache_hf8 launch failed")
    return q_bnsd_hf8, q_row_scales, gate_out


def _hifloat8_qkv_norm_rope_prefill_hf8(
    x, weight, q_norm, k_norm, cos, sin, k_bnsd, v_bnsd,
    num_heads, kv_heads, head_dim, rotary_dim, eps,
):
    a_q, a_scales = x
    w_q, w_scales = weight
    packed = _mm.hf8_matmul(a_q, a_scales, w_q, w_scales, None)
    m = packed.shape[0]
    rot_half = int(rotary_dim) // 2
    dev = packed.device
    kv_shape_ok = (
        k_bnsd.ndim == 3
        and v_bnsd.ndim == 3
        and k_bnsd.shape == (kv_heads, m, head_dim)
        and v_bnsd.shape == (kv_heads, m, head_dim)
    )
    if not (
        _hf8_norm_rope_common_ok(head_dim, rot_half, num_heads, kv_heads, m, cos, sin, dev, packed)
        and kv_shape_ok
        and k_bnsd.dtype == torch.bfloat16
        and v_bnsd.dtype == torch.bfloat16
        and k_bnsd.device == dev
        and v_bnsd.device == dev
        and q_norm.device == dev
        and k_norm.device == dev
        and k_bnsd.is_contiguous()
        and v_bnsd.is_contiguous()
    ):
        return None
    q_bnsd_hf8 = torch.empty((num_heads, m, head_dim), dtype=torch.uint8, device=dev)
    q_row_scales = torch.empty((m,), dtype=torch.float32, device=dev)
    gate_out = torch.empty((m, num_heads * head_dim), dtype=torch.bfloat16, device=dev)
    ok = _aot.launch(
        "hf8_qkv_norm_rope_prefill_hf8",
        (
            q_bnsd_hf8, q_row_scales, k_bnsd, v_bnsd, gate_out, packed,
            _mm.prepare_gamma(q_norm, zero_centered=True),
            _mm.prepare_gamma(k_norm, zero_centered=True),
            cos.reshape(-1, cos.shape[-1])[:m, :rot_half].float().contiguous(),
            sin.reshape(-1, sin.shape[-1])[:m, :rot_half].float().contiguous(),
        ),
        (_mm.float_bits(eps), _mm.float_bits(1.0 / head_dim), m, num_heads, kv_heads, head_dim, rot_half),
    )
    return (q_bnsd_hf8, q_row_scales, gate_out) if ok else None


def _pack_scales_5(device, q_s, k_s, v_s, p_s=None, inv_o_s=None) -> torch.Tensor:
    one, zero, def_p, _, _, _ = _const_attn_tensors(device)

    def _scale_1d(s, default):
        if s is None:
            if default is not None:
                return default
            raise ValueError("required scalar scale must not be None")
        prepared = _mm.prepare_scale(s, device)
        if prepared is None:
            raise ValueError(f"expected a scalar scale, got shape {tuple(s.shape) if torch.is_tensor(s) else s!r}")
        return prepared

    return torch.cat(
        (
            _scale_1d(q_s, one),
            _scale_1d(k_s, None),
            _scale_1d(v_s, None),
            _scale_1d(p_s, def_p),
            _scale_1d(inv_o_s, zero),
        ),
        dim=0,
    ).contiguous()


def hifloat8_quant_prompt_kv(prompt_kv: torch.Tensor, extra_rows: int):
    """Quantize prompt KV planes to padded HiFloat8 cache, or return None when the head dim is unaligned."""
    n_slots, two, one, kv_h, p, d = prompt_kv.shape
    cap = p + int(extra_rows)
    dev = prompt_kv.device
    if not (
        _native.enabled()
        and prompt_kv.dtype == torch.bfloat16
        and prompt_kv.is_contiguous()
        and two == 2
        and one == 1
        and d > 0
        and d % 64 == 0
    ):
        return None
    cache_hf8 = torch.empty((n_slots, two, one, kv_h, cap, d), dtype=torch.uint8, device=dev)
    kv_scales_all = torch.empty((n_slots, 2), dtype=torch.float32, device=dev)
    scales_5_all = torch.empty((n_slots, 5), dtype=torch.float32, device=dev)
    if _aot.launch(
        "hf8_quant_prompt_kv", (cache_hf8, kv_scales_all, scales_5_all, prompt_kv), (n_slots, kv_h, p, cap, d)
    ):
        return cache_hf8, kv_scales_all, scales_5_all
    return None


def hifloat8_cube_prefill_causal(
    q_bnsd_hf8, q_row_scales, k_bnsd_hf8, k_scale, v_bnsd_hf8, v_scale, gate_thd,
    *, scale=None, q_scale=None, p_scale=None,
) -> torch.Tensor:
    s = q_bnsd_hf8.shape[1]
    dev = q_bnsd_hf8.device
    one, _, _, _, dummy_u8, _ = _const_attn_tensors(dev)
    attn_scale = (256 ** -0.5) if scale is None else float(scale)
    scales_5 = _pack_scales_5(dev, q_scale, k_scale, v_scale, p_scale, None)
    has_qr = int(q_row_scales is not None)
    q_rs = q_row_scales.float().reshape(-1).contiguous() if has_qr else one
    out_thd = torch.empty((s, 2048), dtype=torch.bfloat16, device=dev)
    if not _aot.launch(
        "hf8_cube_causal_prefill_d256",
        (out_thd, dummy_u8, q_bnsd_hf8.contiguous(), k_bnsd_hf8.contiguous(), v_bnsd_hf8.contiguous(),
         gate_thd.reshape(s, 2048).contiguous(), scales_5, q_rs),
        (s, 0, 0, has_qr, _mm.float_bits(attn_scale)),
    ):
        raise RuntimeError("hf8_cube_causal_prefill_d256 launch failed")
    return out_thd


def hifloat8_cube_action_d256(
    q_bnsd_hf8, q_row_scales, k_cache_hf8, v_cache_hf8, k_scale, v_scale, gate_thd,
    *, seq_len: int, flash_mask=None, scale=None, q_scale=None, p_scale=None, scales_5=None,
) -> torch.Tensor:
    dev = q_bnsd_hf8.device
    one, _, _, _, dummy_u8, dummy_i32 = _const_attn_tensors(dev)
    q4 = q_bnsd_hf8.unsqueeze(0) if q_bnsd_hf8.ndim == 3 else q_bnsd_hf8
    k4 = k_cache_hf8.unsqueeze(0) if k_cache_hf8.ndim == 3 else k_cache_hf8
    v4 = v_cache_hf8.unsqueeze(0) if v_cache_hf8.ndim == 3 else v_cache_hf8
    b, _, sq, _ = q4.shape
    l_cap, l_val = k4.shape[2], int(seq_len)
    s5 = scales_5 if scales_5 is not None else _pack_scales_5(dev, q_scale, k_scale, v_scale, p_scale, None)
    has_qr, has_mask = int(q_row_scales is not None), int(flash_mask is not None)
    q_rs = q_row_scales.float().reshape(-1).contiguous() if has_qr else one
    fm = flash_mask.reshape(b, l_val, 2).to(torch.int32).contiguous() if has_mask else dummy_i32
    attn_scale = (256 ** -0.5) if scale is None else float(scale)
    out_thd = torch.empty((b * sq, 2048), dtype=torch.bfloat16, device=dev)
    if not _aot.launch(
        "hf8_cube_gated_kvcache_action_d256",
        (out_thd, dummy_u8, q4.contiguous(), k4.contiguous(), v4.contiguous(),
         gate_thd.reshape(b * sq, 2048).contiguous(), fm, s5, q_rs),
        (b, sq, l_val, l_cap, has_mask, 0, has_qr, _mm.float_bits(attn_scale)),
    ):
        raise RuntimeError("hf8_cube_gated_kvcache_action_d256 launch failed")
    return out_thd


def hifloat8_cube_action_splitkv(
    q_bnsd_hf8, q_row_scales, k_cache_hf8, v_cache_hf8, k_scale, v_scale, gate_thd,
    *, seq_len: int, flash_mask=None, scale=None, q_scale=None, p_scale=None, scales_5=None,
    emit_hf8: bool = False, out_scale=None,
):
    dev = q_bnsd_hf8.device
    one, zero, _, dummy_bf16, dummy_u8, dummy_i32 = _const_attn_tensors(dev)
    q4 = q_bnsd_hf8.unsqueeze(0) if q_bnsd_hf8.ndim == 3 else q_bnsd_hf8
    k4 = k_cache_hf8.unsqueeze(0) if k_cache_hf8.ndim == 3 else k_cache_hf8
    v4 = v_cache_hf8.unsqueeze(0) if v_cache_hf8.ndim == 3 else v_cache_hf8
    b, _, sq, _ = q4.shape
    l_cap, l_val = k4.shape[2], int(seq_len)
    n_chunks = (l_val + 63) // 64
    if n_chunks > 16:
        out_thd = hifloat8_cube_action_d256(
            q_bnsd_hf8, q_row_scales, k_cache_hf8, v_cache_hf8, k_scale, v_scale, gate_thd,
            seq_len=l_val, flash_mask=flash_mask, scale=scale, q_scale=q_scale, p_scale=p_scale, scales_5=scales_5,
        )
        return hifloat8_quantize(out_thd, scale=out_scale, per_tensor=True) if emit_hf8 else out_thd
    sq_stride = ((sq + 7) // 8) * 8
    o_part = torch.empty((b, 8, n_chunks, sq, 256), dtype=torch.float32, device=dev)
    ml_part = torch.empty((b, 8, n_chunks, 2, sq_stride), dtype=torch.float32, device=dev)
    s5 = scales_5 if scales_5 is not None else _pack_scales_5(dev, q_scale, k_scale, v_scale, p_scale, None)
    has_qr, has_mask = int(q_row_scales is not None), int(flash_mask is not None)
    q_rs = q_row_scales.float().reshape(-1).contiguous() if has_qr else one
    fm = flash_mask.reshape(b, l_val, 2).to(torch.int32).contiguous() if has_mask else dummy_i32
    attn_scale = (256 ** -0.5) if scale is None else float(scale)
    if not _aot.launch(
        "hf8_cube_gated_kvcache_action_scan64_d256",
        (o_part, ml_part, q4.contiguous(), k4.contiguous(), v4.contiguous(), fm, s5, q_rs),
        (b, sq, l_val, l_cap, n_chunks, has_mask, has_qr, _mm.float_bits(attn_scale)),
    ):
        raise RuntimeError("hf8_cube_gated_kvcache_action_scan64_d256 launch failed")
    gate2 = gate_thd.reshape(b * sq, 2048).contiguous()
    if emit_hf8:
        out_hf8 = torch.empty((b * sq, 2048), dtype=torch.uint8, device=dev)
        out_scales = torch.empty((b * sq,), dtype=torch.float32, device=dev)
        inv_bits = _mm.cached_inv_scale_bits(out_scale)
        if not _aot.launch(
            "hf8_action_splitkv_reduce_gate_d256",
            (dummy_bf16, out_hf8, out_scales, o_part, ml_part, gate2),
            (b, sq, n_chunks, inv_bits, 1),
        ):
            raise RuntimeError("hf8_action_splitkv_reduce_gate_d256 launch failed")
        if inv_bits != 0 and out_scale is not None:
            return out_hf8, out_scale.float().reshape(1)
        return out_hf8, out_scales
    out_thd = torch.empty((b * sq, 2048), dtype=torch.bfloat16, device=dev)
    if not _aot.launch(
        "hf8_action_splitkv_reduce_gate_d256",
        (out_thd, dummy_u8, zero, o_part, ml_part, gate2),
        (b, sq, n_chunks, 0, 0),
    ):
        raise RuntimeError("hf8_action_splitkv_reduce_gate_d256 launch failed")
    return out_thd


@register("hifloat8_gemm_rope", backend="ascend", priority=PRIORITY, platforms=_HF8_PLATFORMS,
          requires=_HF8_REQUIRES, version=_HF8_VERSION, deterministic=False)
@partial(reference.gemm_rope,
         check=lambda a_q, a_scales, w_q, w_scales, bias, table, q_dim, k_dim, head_dim:
         _pair_ok(a_q, a_scales, w_q, w_scales, bias) and table.shape == (head_dim // 4, a_q.shape[0], 4)
         and q_dim + k_dim <= w_q.shape[0])
def hifloat8_gemm_rope(a_q, a_scales, w_q, w_scales, bias, table, q_dim, k_dim, head_dim):
    y = _mm.hf8_matmul(a_q, a_scales, w_q, w_scales, bias)
    m, rot, half = y.shape[0], q_dim + k_dim, head_dim // 2
    cos, sin = rope_table_cos_sin(table)
    pairs = y[:, :rot].float().reshape(m, rot // head_dim, half, 2)
    a, b = pairs[..., 0], pairs[..., 1]
    c, s = cos[:, None, :], sin[:, None, :]
    roped = torch.cat((a * c - b * s, b * c + a * s), dim=-1).reshape(m, rot).to(y.dtype)
    return torch.cat((roped, y[:, rot:]), dim=1)


@register("hifloat8_gemm_silu_mul", backend="ascend", priority=PRIORITY, platforms=_HF8_PLATFORMS,
          requires=_HF8_REQUIRES, version=_HF8_VERSION, deterministic=False)
@partial(
    reference.gemm_silu_mul,
    check=lambda a_q, a_scales, w_q, w_scales, bias=None: (
        _pair_ok(a_q, a_scales, w_q, w_scales, bias) and w_q.shape[0] % 2 == 0
    ),
)
def hifloat8_gemm_silu_mul(a_q, a_scales, w_q, w_scales, bias=None):
    y = _mm.hf8_matmul(a_q, a_scales, w_q, w_scales, bias).float()
    return (F.silu(y[:, 0::2]) * y[:, 1::2]).to(torch.bfloat16)


@register("hifloat8_gemm_residual", backend="ascend", priority=PRIORITY, platforms=_HF8_PLATFORMS,
          requires=_HF8_REQUIRES, version=_HF8_VERSION, deterministic=False)
@partial(reference.gemm_residual,
         check=lambda a_q, a_scales, w_q, w_scales, residual, bias=None:
         _pair_ok(a_q, a_scales, w_q, w_scales, bias) and residual.dtype == torch.bfloat16
         and tuple(residual.shape) == (a_q.numel() // a_q.shape[-1], w_q.shape[0]))
def hifloat8_gemm_residual(a_q, a_scales, w_q, w_scales, residual, bias=None):
    return _mm.hf8_matmul(a_q, a_scales, w_q, w_scales, bias) + residual


# TileLang adarms_quant.py uses MAX_B=64 (256B int32 pr_ub); .asc kernels reserve align256(batch_b*4) pr_bytes.
_ADARMS_TL_PINNED_MAX_B = 64
_ADARMS_ASC_PINNED_MAX_B = 512


def _adarms_mod_ok(x, modulation, eps, pinned_modulation=None, pinned_rows=None, **kw) -> bool:
    if not (torch.is_tensor(x) and torch.is_tensor(modulation)):
        return False
    if x.device.type != "npu" or x.ndim != 3 or x.dtype != torch.bfloat16 or x.numel() == 0:
        return False
    b, _, k = x.shape
    if (
        k % 64 != 0 or k > 4096 or modulation.device != x.device
        or modulation.dtype != torch.float32 or tuple(modulation.shape) != (b, 3 * k)
        or not isinstance(eps, (int, float)) or not eps > 0
    ):
        return False
    if (pinned_modulation is None) != (pinned_rows is None):
        return False
    if pinned_modulation is not None:
        if not (torch.is_tensor(pinned_modulation) and torch.is_tensor(pinned_rows)):
            return False
        if (
            pinned_modulation.device != x.device or pinned_rows.device != x.device
            or pinned_modulation.dtype != torch.float32 or pinned_rows.dtype != torch.int32
            or tuple(pinned_modulation.shape) != (b, 3 * k) or tuple(pinned_rows.shape) != (b,)
        ):
            return False
    return True


def _adarms_branch_ok(residual, branch, branch_gate) -> bool:
    if not (torch.is_tensor(residual) and torch.is_tensor(branch) and torch.is_tensor(branch_gate)):
        return False
    if residual.ndim != 3 or residual.dtype != torch.bfloat16:
        return False
    b, seq_l, d = residual.shape
    return (
        branch.device == residual.device and branch.dtype == residual.dtype
        and tuple(branch.shape) == (b, seq_l, d) and branch_gate.device == residual.device
        and branch_gate.dtype == residual.dtype
        and branch_gate.ndim == 3 and tuple(branch_gate.shape) in ((b, 1, d), (b, seq_l, d))
    )


@register("hifloat8_modulated_rms_norm_quantize", backend="ascend", priority=PRIORITY, platforms=_HF8_PLATFORMS,
          requires=_HF8_REQUIRES, version=_HF8_VERSION)
@partial(reference.modulated_rms_norm_quantize, check=_adarms_mod_ok)
def hifloat8_modulated_rms_norm_quantize(
    x, modulation, eps, *, pinned_modulation=None, pinned_rows=None, scale=None, per_tensor: bool = False
):
    b, seq_l, d = x.shape
    has_pinned = pinned_modulation is not None and pinned_rows is not None
    s_scalar = _scalar_scale(scale, x.device)
    is_static, is_dyn_pt = s_scalar is not None, (scale is None and not per_tensor)
    if (
        _native.enabled()
        and _adarms_mod_ok(x, modulation, eps, pinned_modulation, pinned_rows)
        and (is_static or is_dyn_pt)
        and (not has_pinned or b <= _ADARMS_TL_PINNED_MAX_B)
    ):
        one, _, _, _, _, dummy_i32 = _const_attn_tensors(x.device)
        m = b * seq_l
        q = torch.empty((m, d), dtype=torch.uint8, device=x.device)
        s_out = s_scalar if is_static else torch.empty((m,), dtype=torch.float32, device=x.device)
        gate_out = torch.empty((b, seq_l, d) if has_pinned else (b, 1, d), dtype=x.dtype, device=x.device)
        mod_c = modulation.contiguous()
        pmod_c = pinned_modulation.contiguous() if has_pinned else mod_c
        prows_c = pinned_rows.contiguous() if has_pinned else dummy_i32
        s_in_c = s_scalar if is_static else one
        if _aot.launch(
            "hf8_modulated_rmsnorm_quant",
            (q, s_out, gate_out, x.contiguous(), mod_c, pmod_c, prows_c, s_in_c),
            (_mm.float_bits(eps), _mm.float_bits(1.0 / d), b, seq_l, d, int(is_static), int(has_pinned)),
        ):
            return (q, s_out), gate_out
    normed, gate = ascend_norm.modulated_rms_norm(
        x, modulation, eps, pinned_modulation=pinned_modulation, pinned_rows=pinned_rows
    )
    return hifloat8_quantize(normed.reshape(-1, d), scale=scale, per_tensor=per_tensor), gate


@register("hifloat8_gated_residual_modulated_rms_norm_quantize", backend="ascend", priority=PRIORITY,
          platforms=_HF8_PLATFORMS, requires=_HF8_REQUIRES, version=_HF8_VERSION)
@partial(reference.gated_residual_modulated_rms_norm_quantize,
         check=lambda residual, branch, branch_gate, modulation, eps, pinned_modulation=None, pinned_rows=None, **kw:
         _adarms_mod_ok(residual, modulation, eps, pinned_modulation, pinned_rows)
         and _adarms_branch_ok(residual, branch, branch_gate))
def hifloat8_gated_residual_modulated_rms_norm_quantize(
    residual, branch, branch_gate, modulation, eps, *,
    pinned_modulation=None, pinned_rows=None, scale=None, per_tensor: bool = False,
):
    b, seq_l, d = residual.shape
    has_pinned = pinned_modulation is not None and pinned_rows is not None
    s_scalar = _scalar_scale(scale, residual.device)
    is_static, is_dyn_pt = s_scalar is not None, (scale is None and not per_tensor)
    if (
        _native.enabled()
        and _adarms_mod_ok(residual, modulation, eps, pinned_modulation, pinned_rows)
        and _adarms_branch_ok(residual, branch, branch_gate)
        and (is_static or is_dyn_pt)
        and (not has_pinned or b <= _ADARMS_ASC_PINNED_MAX_B)
    ):
        one, _, _, _, _, dummy_i32 = _const_attn_tensors(residual.device)
        m = b * seq_l
        q = torch.empty((m, d), dtype=torch.uint8, device=residual.device)
        s_out = s_scalar if is_static else torch.empty((m,), dtype=torch.float32, device=residual.device)
        gate_out = torch.empty((b, seq_l, d) if has_pinned else (b, 1, d), dtype=residual.dtype, device=residual.device)
        res_out = torch.empty((b, seq_l, d), dtype=residual.dtype, device=residual.device)
        bg_bcast = int(branch_gate.shape[1] == 1)
        mod_c = modulation.contiguous()
        pmod_c = pinned_modulation.contiguous() if has_pinned else mod_c
        prows_c = pinned_rows.contiguous() if has_pinned else dummy_i32
        s_in_c = s_scalar if is_static else one
        if _aot.launch(
            "hf8_gated_residual_modulated_rmsnorm_quant",
            (q, s_out, gate_out, res_out, residual.contiguous(), branch.contiguous(), branch_gate.contiguous(),
             mod_c, pmod_c, prows_c, s_in_c),
            (_mm.float_bits(eps), _mm.float_bits(1.0 / d), b, seq_l, d, bg_bcast, int(is_static), int(has_pinned)),
        ):
            return (q, s_out), gate_out, res_out
    normed, gate, res_out = ascend_norm.gated_residual_modulated_rms_norm(
        residual, branch, branch_gate, modulation, eps, pinned_modulation=pinned_modulation, pinned_rows=pinned_rows
    )
    return hifloat8_quantize(normed.reshape(-1, d), scale=scale, per_tensor=per_tensor), gate, res_out


@register("hifloat8_identity_layer_norms_quantize", backend="ascend", priority=PRIORITY,
          platforms=_HF8_PLATFORMS, requires=_HF8_REQUIRES, version=_HF8_VERSION)
@partial(reference.identity_layer_norms_quantize,
         check=lambda residual, branch, branch_gate, input_modulation, post_modulation, eps,
         pinned_input_modulation=None, pinned_post_modulation=None, pinned_rows=None, **kw:
         _adarms_mod_ok(residual, input_modulation, eps, pinned_input_modulation, pinned_rows)
         and _adarms_mod_ok(residual, post_modulation, eps, pinned_post_modulation, pinned_rows)
         and _adarms_branch_ok(residual, branch, branch_gate)
         and residual.is_contiguous() and branch.is_contiguous())
def hifloat8_identity_layer_norms_quantize(
    residual, branch, branch_gate, input_modulation, post_modulation, eps, *,
    pinned_input_modulation=None, pinned_post_modulation=None, pinned_rows=None,
    scale=None, per_tensor: bool = False,
):
    b, seq_l, d = residual.shape
    has_pinned = pinned_input_modulation is not None and pinned_post_modulation is not None and pinned_rows is not None
    s_scalar = _scalar_scale(scale, residual.device)
    is_static, is_dyn_pt = s_scalar is not None, (scale is None and not per_tensor)
    if (
        _native.enabled()
        and _adarms_mod_ok(residual, input_modulation, eps, pinned_input_modulation, pinned_rows)
        and _adarms_mod_ok(residual, post_modulation, eps, pinned_post_modulation, pinned_rows)
        and _adarms_branch_ok(residual, branch, branch_gate)
        and residual.is_contiguous() and branch.is_contiguous()
        and (is_static or is_dyn_pt)
        and (not has_pinned or b <= _ADARMS_ASC_PINNED_MAX_B)
    ):
        one, _, _, _, _, dummy_i32 = _const_attn_tensors(residual.device)
        m = b * seq_l
        q = torch.empty((m, d), dtype=torch.uint8, device=residual.device)
        s_out = s_scalar if is_static else torch.empty((m,), dtype=torch.float32, device=residual.device)
        gate_out = torch.empty((b, seq_l, d) if has_pinned else (b, 1, d), dtype=residual.dtype, device=residual.device)
        pg_bcast = int(branch_gate.shape[1] == 1)
        m1_c, m2_c = input_modulation.contiguous(), post_modulation.contiguous()
        pm1_c = pinned_input_modulation.contiguous() if has_pinned else m1_c
        pm2_c = pinned_post_modulation.contiguous() if has_pinned else m2_c
        prows_c = pinned_rows.contiguous() if has_pinned else dummy_i32
        s_in_c = s_scalar if is_static else one
        if _aot.launch(
            "hf8_double_adarmsnorm_gated_residual_quant",
            (residual, branch, gate_out, q, s_out, branch_gate.contiguous(),
             m1_c, m2_c, pm1_c, pm2_c, prows_c, s_in_c),
            (_mm.float_bits(eps), _mm.float_bits(1.0 / d), b, seq_l, d, pg_bcast, int(is_static), int(has_pinned)),
        ):
            return gate_out, (q, s_out)
    gate = ascend_norm.identity_layer_norms_(
        residual, branch, branch_gate, input_modulation, post_modulation, eps,
        pinned_input_modulation=pinned_input_modulation,
        pinned_post_modulation=pinned_post_modulation,
        pinned_rows=pinned_rows,
    )
    return gate, hifloat8_quantize(branch.reshape(-1, d), scale=scale, per_tensor=per_tensor)


# Direct method bindings on registered operators (no globals() monkeypatching).
hifloat8_quantize.for_gemm = _mm.quantize_for_gemm
hifloat8_rms_norm_quantize.for_gemm = _mm.rmsnorm_quant_for_gemm
hifloat8_add_rms_norm_quantize.for_gemm = _mm.add_rmsnorm_quant_for_gemm
hifloat8_gemm_glu_quantize.for_gemm = _mm.gemm_glu_quant_for_gemm
hifloat8_layer_norm_quantize.add_quant = _mm.add_layernorm_quant
hifloat8_add_zero_centered_rms_norm_quantize.fused_keep_quant = _mm.gdn_norm_quant
hifloat8_gemm_epilogue.gdn_quant_out = _mm.gdn_quant_out

hifloat8_qkv_rope_epilogue.split = _hifloat8_qkv_rope_split
hifloat8_qkv_rope_epilogue.kvcache_bias_rope = _hifloat8_qkv_bias_rope_kvcache
hifloat8_qkv_rope_epilogue.kvcache_norm_rope = _hifloat8_qkv_norm_rope_kvcache
hifloat8_qkv_rope_epilogue.kvcache_norm_rope_hf8 = _hifloat8_qkv_norm_rope_kvcache_hf8
hifloat8_qkv_rope_epilogue.prefill_norm_rope_hf8 = _hifloat8_qkv_norm_rope_prefill_hf8
hifloat8_qkv_rope_epilogue.quant_prompt_kv = hifloat8_quant_prompt_kv
hifloat8_qkv_rope_epilogue.cube_prefill_causal = hifloat8_cube_prefill_causal
hifloat8_qkv_rope_epilogue.cube_action_splitkv = hifloat8_cube_action_splitkv
hifloat8_qkv_rope_epilogue.cube_action_d256 = hifloat8_cube_action_d256
