"""Native Ascend 950DT HiFloat8 (HiF8) operators via CANN 9.3.0 / TorchNPU and TileLang AOT.

Uses per-tensor static quantization (3-stage pipelined TileLang ``ROUND_H`` -> ``asc_float2hif8_rna_sat``
vector kernels and ``npu_quant_matmul`` / pure-Cube ``hf8_smallm_cube``) alongside selective
dynamic per-tensor / per-token activation quantization and version-checked caches.
"""

from __future__ import annotations

from collections import OrderedDict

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
            return torch.where(s_scalar > 0, s_scalar, torch.ones_like(s_scalar)).to(xc.dtype)

        try:
            safe_s = _native.derived(f"hifloat8_safe_scale_{xc.dtype}", _mm._owner(s_scalar), _make_safe)
        except RuntimeError:
            safe_s = _make_safe()
        q = torch_npu.npu_quantize(xc, safe_s, None, _HF8_DTYPE, -1, True)
        return q, s_scalar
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
            s_scalar = (xc.abs().amax().reshape(1).float() / reference.HIFLOAT8_DYN_MAX).contiguous()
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
    if a_q.ndim < 2 or w_q.ndim != 2 or w_q.shape[1] != a_q.shape[-1]:
        return False
    m = a_q.numel() // a_q.shape[-1]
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
    if residual is not None and (out_quant or residual.dtype != torch.bfloat16 or tuple(residual.shape) != (m, n)):
        return False
    return row_mask is None or tuple(row_mask.shape) == (m,)


@register("hifloat8_gemm_epilogue", backend="ascend", priority=PRIORITY, platforms=_HF8_PLATFORMS,
          requires=_HF8_REQUIRES, version=_HF8_VERSION, deterministic=False)
@partial(reference.gemm_epilogue, check=_gemm_epilogue_ok)
def hifloat8_gemm_epilogue(
    x, weight, bias=None, *, activation=None, residual=None, row_mask=None,
    out_quant=False, out_scale=None, out_per_tensor=False,
):
    a_q, a_scales = x
    w_q, w_scales = weight
    if row_mask is not None:
        mask_f32 = row_mask.to(device=a_scales.device, dtype=torch.float32)
        a_scales = (a_scales.reshape(1).expand(mask_f32.shape[0]) if a_scales.numel() == 1 else a_scales) * mask_f32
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
    return y if residual is None else y + residual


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
    can_fuse = (
        _native.enabled()
        and head_dim % 64 == 0
        and head_dim <= 256
        and tot_dim <= 8192
        and rot_half <= head_dim // 2
        and keys.is_contiguous()
        and values.is_contiguous()
    )
    y = _mm.hf8_matmul(a_q, a_scales, w_q, w_scales, None if can_fuse else bias)
    m = y.shape[0]
    if can_fuse:
        q_out = torch.empty(
            (num_heads, m, head_dim) if q_bnsd else (1, m, num_heads, head_dim),
            dtype=torch.bfloat16, device=y.device,
        )
        b_f32 = _mm.prepare_bias(bias) if bias is not None else cos
        if _aot.launch(
            "hf8_qkv_bias_rope_kvcache",
            (q_out, keys, values, y, b_f32, cos.float().contiguous(), sin.float().contiguous()),
            (m, num_heads, kv_heads, head_dim, rot_half, keys.shape[1], int(start), int(bias is not None), int(q_bnsd)),
        ):
            if q_bnsd:
                return q_out.transpose(0, 1)[None], keys.transpose(0, 1)[None], values.transpose(0, 1)[None]
            return q_out
        if bias is not None:
            y = y + bias.to(y.dtype)
    q_dim, kv_dim = num_heads * head_dim, kv_heads * head_dim
    roped = rope_qk_heads(y.float(), cos, sin, num_heads, head_dim, k_heads=kv_heads).to(torch.bfloat16)
    q, k, v = roped.split((q_dim, kv_dim, kv_dim), dim=-1)
    keys[:, start : start + m].copy_(k.view(m, kv_heads, head_dim).transpose(0, 1))
    values[:, start : start + m].copy_(v.view(m, kv_heads, head_dim).transpose(0, 1))
    if q_bnsd:
        return q.view(1, m, num_heads, head_dim), keys.transpose(0, 1)[None], values.transpose(0, 1)[None]
    return q.view(1, m, num_heads, head_dim)


def _hifloat8_qkv_norm_rope_kvcache(
    x, weight, q_norm, k_norm, cos, sin, keys, values, start, num_heads, kv_heads, head_dim, rotary_dim, eps,
    *, emit_q_gate: bool = True, q_gate_interleaved: bool = False,
):
    """General fused ``[Q|K|V|Gate]`` or ``[Q·gate|K|V]`` QK-RMSNorm + FP32 partial RoPE + KV-cache write."""
    a_q, a_scales = x
    w_q, w_scales = weight
    packed = _mm.hf8_matmul(a_q, a_scales, w_q, w_scales, None)
    m = packed.shape[0]
    rot_half = int(rotary_dim) // 2
    tot_dim = (2 * num_heads + 2 * kv_heads) * head_dim
    if (
        _native.enabled()
        and head_dim % 64 == 0
        and head_dim <= 256
        and tot_dim <= 8192
        and keys.is_contiguous()
        and values.is_contiguous()
    ):
        q_bnsd = (
            torch.empty((num_heads, m, head_dim), dtype=torch.bfloat16, device=packed.device) if emit_q_gate else keys
        )
        gate_out = (
            torch.empty((m, num_heads * head_dim), dtype=torch.bfloat16, device=packed.device) if emit_q_gate else keys
        )
        q_gamma = _mm.prepare_gamma(q_norm, zero_centered=True)
        k_gamma = _mm.prepare_gamma(k_norm, zero_centered=True)
        c_f32 = cos.reshape(m, -1)[:, :rot_half].float().contiguous()
        s_f32 = sin.reshape(m, -1)[:, :rot_half].float().contiguous()
        if _aot.launch(
            "hf8_qkv_norm_rope_kvcache",
            (q_bnsd, keys, values, gate_out, packed, q_gamma, k_gamma, c_f32, s_f32),
            (
                _mm.float_bits(eps), _mm.float_bits(1.0 / head_dim),
                m, num_heads, kv_heads, head_dim, rot_half, keys.shape[1], int(start),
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

    q_rot, k_rot = rope_full(
        q_normed.view(1, m, num_heads, head_dim),
        k_normed.view(1, m, kv_heads, head_dim),
        cos.reshape(1, m, -1),
        sin.reshape(1, m, -1),
        rotary_dim,
    )
    keys[:, start : start + m].copy_(k_rot[0].transpose(0, 1))
    values[:, start : start + m].copy_(v_raw.view(m, kv_heads, head_dim).transpose(0, 1))
    return (q_rot[0].transpose(0, 1).contiguous(), gate_rows) if emit_q_gate else (None, None)


def _hifloat8_qkv_norm_rope_kvcache_hf8(
    x, weight, q_norm, k_norm, cos, sin, keys_hf8, vals_hf8, kv_scales,
    start, num_heads, kv_heads, head_dim, rotary_dim, eps,
):
    a_q, a_scales = x
    w_q, w_scales = weight
    packed = _mm.hf8_matmul(a_q, a_scales, w_q, w_scales, None)
    m = packed.shape[0]
    rot_half = int(rotary_dim) // 2
    q_bnsd_hf8 = torch.empty((num_heads, m, head_dim), dtype=torch.uint8, device=packed.device)
    q_row_scales = torch.empty((m,), dtype=torch.float32, device=packed.device)
    gate_out = torch.empty((m, num_heads * head_dim), dtype=torch.bfloat16, device=packed.device)
    ok = _aot.launch(
        "hf8_qkv_norm_rope_kvcache_hf8",
        (
            q_bnsd_hf8, q_row_scales, keys_hf8, vals_hf8, gate_out, packed,
            _mm.prepare_gamma(q_norm, zero_centered=True),
            _mm.prepare_gamma(k_norm, zero_centered=True),
            cos.reshape(m, -1)[:, :rot_half].float().contiguous(),
            sin.reshape(m, -1)[:, :rot_half].float().contiguous(),
            kv_scales.float().contiguous(),
        ),
        (
            _mm.float_bits(eps), _mm.float_bits(1.0 / head_dim),
            m, num_heads, kv_heads, head_dim, rot_half, keys_hf8.shape[1], int(start),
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
    q_bnsd_hf8 = torch.empty((num_heads, m, head_dim), dtype=torch.uint8, device=packed.device)
    q_row_scales = torch.empty((m,), dtype=torch.float32, device=packed.device)
    gate_out = torch.empty((m, num_heads * head_dim), dtype=torch.bfloat16, device=packed.device)
    ok = _aot.launch(
        "hf8_qkv_norm_rope_prefill_hf8",
        (
            q_bnsd_hf8, q_row_scales, k_bnsd, v_bnsd, gate_out, packed,
            _mm.prepare_gamma(q_norm, zero_centered=True),
            _mm.prepare_gamma(k_norm, zero_centered=True),
            cos.reshape(m, -1)[:, :rot_half].float().contiguous(),
            sin.reshape(m, -1)[:, :rot_half].float().contiguous(),
        ),
        (_mm.float_bits(eps), _mm.float_bits(1.0 / head_dim), m, num_heads, kv_heads, head_dim, rot_half),
    )
    return (q_bnsd_hf8, q_row_scales, gate_out) if ok else None


def _pack_scales_5(device, q_s, k_s, v_s, p_s=None, inv_o_s=None) -> torch.Tensor:
    one, zero, def_p, _, _, _ = _const_attn_tensors(device)
    return torch.cat(
        (
            one if q_s is None else q_s.float().reshape(1),
            k_s.float().reshape(1),
            v_s.float().reshape(1),
            def_p if p_s is None else p_s.float().reshape(1),
            zero if inv_o_s is None else inv_o_s.float().reshape(1),
        ),
        dim=0,
    )


def hifloat8_quant_prompt_kv(prompt_kv: torch.Tensor, extra_rows: int):
    n_slots, two, one, kv_h, p, d = prompt_kv.shape
    cap = p + int(extra_rows)
    dev = prompt_kv.device
    if not (
        _native.enabled()
        and prompt_kv.dtype == torch.bfloat16
        and prompt_kv.is_contiguous()
        and two == 2
        and one == 1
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


def _adarms_mod_ok(x, modulation, eps, pinned_modulation=None, pinned_rows=None, **kw) -> bool:
    if x.device.type != "npu" or x.ndim != 3 or x.dtype not in (torch.bfloat16, torch.float16) or x.numel() == 0:
        return False
    b, _, k = x.shape
    if modulation.shape != (b, 3 * k) or (pinned_modulation is None) != (pinned_rows is None):
        return False
    return eps > 0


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
        and (is_static or is_dyn_pt)
        and x.dtype == torch.bfloat16
        and modulation.dtype == torch.float32
        and d % 64 == 0
        and d <= 4096
        and (not has_pinned or (pinned_modulation.dtype == torch.float32 and pinned_rows.dtype == torch.int32))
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
         and branch.shape == residual.shape and branch_gate.dtype == residual.dtype)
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
        and (is_static or is_dyn_pt)
        and residual.dtype == torch.bfloat16
        and modulation.dtype == torch.float32
        and d % 64 == 0
        and d <= 4096
        and (not has_pinned or (pinned_modulation.dtype == torch.float32 and pinned_rows.dtype == torch.int32))
    ):
        one, _, _, _, _, dummy_i32 = _const_attn_tensors(residual.device)
        m = b * seq_l
        q = torch.empty((m, d), dtype=torch.uint8, device=residual.device)
        s_out = s_scalar if is_static else torch.empty((m,), dtype=torch.float32, device=residual.device)
        gate_out = torch.empty((b, seq_l, d) if has_pinned else (b, 1, d), dtype=residual.dtype, device=residual.device)
        res_out = torch.empty_like(residual)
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
         and branch.shape == residual.shape)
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
        and (is_static or is_dyn_pt)
        and residual.dtype == torch.bfloat16
        and input_modulation.dtype == torch.float32
        and post_modulation.dtype == torch.float32
        and d % 64 == 0
        and d <= 4096
        and residual.is_contiguous()
        and branch.is_contiguous()
        and (not has_pinned or (
            pinned_input_modulation.dtype == torch.float32
            and pinned_post_modulation.dtype == torch.float32
            and pinned_rows.dtype == torch.int32
        ))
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
