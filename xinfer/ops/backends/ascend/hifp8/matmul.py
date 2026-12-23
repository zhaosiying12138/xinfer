"""Version-safe Ascend 950DT HiFloat8 weight/scale caches, matmul dispatch, and fused epilogue helpers."""

from __future__ import annotations

from collections import OrderedDict
import math
import struct
import weakref

import torch
import torch.nn.functional as F

from xinfer.ops.backends.ascend import _aot, _native

try:
    import torch_npu
except ImportError:  # CPU-only installs import this module without NPU runtime
    torch_npu = None

_HF8_DTYPE = getattr(torch_npu, "hifloat8", None) if torch_npu is not None else None
_HAS_TRANS_PARAM = torch_npu is not None and callable(getattr(torch_npu, "npu_trans_quant_param", None))
_NZ_FORMAT = 29

# Version-guarded caches keyed by storage pointers and validated by weakrefs + tensor._version
# on every participating tensor (w_q, w_scales, a_scales, bias, out_scale).
_STATIC_MM_CACHE: dict[tuple[int, int, int, int], tuple] = {}
_INV_SCALE_CACHE: OrderedDict[int, tuple[weakref.ref, int | None, int]] = OrderedDict()
_CACHE_CAP = 256


def float_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _owner(t: torch.Tensor) -> torch.Tensor:
    return t if t._base is None else t._base


def _ver(t: torch.Tensor) -> int | None:
    o = _owner(t)
    return None if o.is_inference() else o._version


def _drop_mm_entry(key) -> None:
    _STATIC_MM_CACHE.pop(key, None)


def _drop_inv_entry(ptr: int) -> None:
    _INV_SCALE_CACHE.pop(ptr, None)


def prepare_weight(w_q: torch.Tensor, w_scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(x2 [K, N] FRACTAL_NZ or ND, x2_scale float32[1 or N])``, invalidated on ``copy_()``."""
    ws_owner = _owner(w_scales)
    ws_ver = _ver(w_scales)
    ws_ptr = w_scales.data_ptr()
    ws_numel = w_scales.numel()

    def make_cell():
        x2 = w_q.t().contiguous()
        if torch_npu is not None and callable(getattr(torch_npu, "npu_format_cast", None)):
            try:
                x2 = torch_npu.npu_format_cast(x2, _NZ_FORMAT)
            except RuntimeError:
                pass
        s = w_scales.float().reshape(1) if ws_numel == 1 else w_scales.float().contiguous()
        return [x2, weakref.ref(ws_owner), ws_ptr, ws_numel, ws_ver, s]

    if _owner(w_q).is_inference():
        cell = make_cell()
        return cell[0], cell[5]

    try:
        cell = _native.derived("hifloat8_kn_weight", w_q, make_cell)
    except RuntimeError:
        cell = make_cell()
        return cell[0], cell[5]

    if (
        not ws_owner.is_inference()
        and cell[1]() is ws_owner
        and cell[2] == ws_ptr
        and cell[3] == ws_numel
        and cell[4] == ws_ver
    ):
        return cell[0], cell[5]

    s = w_scales.float().reshape(1) if ws_numel == 1 else w_scales.float().contiguous()
    if not _native.capturing(w_q.device):
        cell[1:] = [weakref.ref(ws_owner), ws_ptr, ws_numel, ws_ver, s]
    return cell[0], s


def prepare_bias(bias: torch.Tensor | None) -> torch.Tensor | None:
    """Return contiguous FP32 bias cached via ``_native.derived`` (invalidates on ``copy_()``)."""
    if bias is None:
        return None
    if bias.dtype == torch.float32:
        return bias.contiguous()
    if _ver(bias) is None:
        return bias.float().contiguous()
    try:
        return _native.derived("hifloat8_bias_f32", bias, lambda: bias.float().contiguous())
    except RuntimeError:
        return bias.float().contiguous()


def prepare_scale(scale: torch.Tensor | float | None, device: torch.device) -> torch.Tensor | None:
    """Return a version-cached contiguous 1-element FP32 scale tensor so static caches always hit."""
    if scale is None:
        return None
    if torch.is_tensor(scale):
        if scale.numel() != 1:
            return None
        if scale.device == device and scale.dtype == torch.float32:
            if scale.ndim == 1 and scale.is_contiguous():
                return scale
            if scale.ndim == 0:
                return scale.reshape(1)
        if scale.device == device:
            if _ver(scale) is None:
                return scale.float().reshape(1).contiguous()
            try:
                return _native.derived(
                    "hifloat8_scale_f32", scale, lambda: scale.float().reshape(1).contiguous()
                )
            except RuntimeError:
                return scale.float().reshape(1).contiguous()
        return scale.to(device=device, dtype=torch.float32).reshape(1).contiguous()
    return torch.tensor([float(scale)], device=device, dtype=torch.float32)


def prepare_gamma(weight: torch.Tensor, *, zero_centered: bool = False) -> torch.Tensor:
    """Return contiguous FP32 norm gamma (``1 + weight`` when zero-centered), version-cached."""
    tag = "hifloat8_zc_gamma_f32" if zero_centered else "hifloat8_gamma_f32"
    if not zero_centered and weight.dtype == torch.float32 and weight.is_contiguous():
        return weight

    def make():
        w32 = weight.float()
        return (w32 + 1.0).contiguous() if zero_centered else w32.contiguous()

    if _ver(weight) is None:
        return make()
    try:
        return _native.derived(tag, weight, make)
    except RuntimeError:
        return make()


def cached_static_mm_params(
    w_q: torch.Tensor,
    w_scales: torch.Tensor,
    a_scales: torch.Tensor,
    bias: torch.Tensor | None,
    x2_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Cache ``(qparam_u64, pre_scaled_bias_f32)`` with version validation on all four tensors."""
    vers = (_ver(w_q), _ver(w_scales), _ver(a_scales), _ver(bias) if bias is not None else None)
    has_inf = any(v is None for v in vers[:3]) or (bias is not None and vers[3] is None)
    w_o, ws_o, as_o = _owner(w_q), _owner(w_scales), _owner(a_scales)
    b_o = _owner(bias) if bias is not None else None
    key = (w_q.data_ptr(), w_scales.data_ptr(), a_scales.data_ptr(), bias.data_ptr() if bias is not None else 0)

    entry = _STATIC_MM_CACHE.get(key) if not has_inf else None
    if entry is not None:
        w_ref, ws_ref, as_ref, b_ref, e_vers, qparam, bias_pre = entry
        if (
            w_ref() is w_o
            and ws_ref() is ws_o
            and as_ref() is as_o
            and (b_o is None or (b_ref is not None and b_ref() is b_o))
            and e_vers == vers
        ):
            return qparam, bias_pre

    combined_f32 = (x2_scale * a_scales.float().reshape(1)).contiguous()
    if bias is not None:
        b_f32 = prepare_bias(bias)
        combined_eff = torch.where(combined_f32 > 0, combined_f32, torch.ones_like(combined_f32)).contiguous()
        bias_pre = (b_f32 / combined_eff).contiguous()
    else:
        combined_eff = combined_f32
        bias_pre = None
    qparam = (
        torch_npu.npu_trans_quant_param(combined_eff)
        if (_HAS_TRANS_PARAM and combined_eff.device.type == "npu")
        else combined_eff
    )

    if not _native.capturing(w_q.device) and not has_inf:
        def _cb(_r, k=key):
            _drop_mm_entry(k)

        _STATIC_MM_CACHE[key] = (
            weakref.ref(w_o, _cb),
            weakref.ref(ws_o, _cb),
            weakref.ref(as_o, _cb),
            weakref.ref(b_o, _cb) if b_o is not None else None,
            vers,
            qparam,
            bias_pre,
        )
    return qparam, bias_pre


def cached_inv_scale_bits(out_scale: torch.Tensor | None) -> int:
    """Return IEEE-754 float32 bits of ``1 / out_scale``, invalidated on in-place ``copy_()``."""
    if out_scale is None or not torch.is_tensor(out_scale) or out_scale.numel() != 1:
        return 0
    owner = _owner(out_scale)
    ver = _ver(out_scale)
    ptr = int(out_scale.data_ptr())
    entry = _INV_SCALE_CACHE.get(ptr) if ver is not None else None
    if entry is not None and entry[0]() is owner and entry[1] == ver:
        _INV_SCALE_CACHE.move_to_end(ptr)
        return entry[2]
    if _native.capturing(out_scale.device):
        raise RuntimeError(
            "out_scale inverse-scale cache miss during NPU graph capture; warm up each out_scale "
            "tensor before capture and keep it unmodified"
        )
    s_val = float(out_scale.item())
    bits = float_bits(1.0 / s_val) if s_val >= 1e-12 else 0
    if not _native.capturing(out_scale.device) and ver is not None:
        def _cb(_r, p=ptr):
            _drop_inv_entry(p)

        _INV_SCALE_CACHE[ptr] = (weakref.ref(owner, _cb), ver, bits)
        _INV_SCALE_CACHE.move_to_end(ptr)
        while len(_INV_SCALE_CACHE) > _CACHE_CAP:
            _INV_SCALE_CACHE.popitem(last=False)
    return bits


def smallm_matmul(
    a_q: torch.Tensor,
    a_scales: torch.Tensor,
    w_q: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Pure-Cube ``M <= 64`` HiFloat8 GEMM (row-major weights, bypasses ACLNN and NZ conversion)."""
    if not _native.enabled() or bias is not None or a_scales.dtype == torch.int64:
        return None
    if a_scales.numel() != 1 or w_scales.numel() != 1:
        return None
    a2 = a_q.reshape(-1, a_q.shape[-1])
    m, k = a2.shape
    n, wk = w_q.shape
    if m <= 0 or m > 64 or m % 2 != 0 or k % 128 != 0 or n % 32 != 0 or n > 8192 or wk != k:
        return None
    y_out = torch.empty((m, n), dtype=torch.bfloat16, device=a_q.device)
    a_s = a_scales.float().reshape(1).contiguous()
    w_s = w_scales.float().reshape(1).contiguous()
    if _aot.launch("hf8_smallm_cube", (y_out, a2.contiguous(), w_q.contiguous(), a_s, w_s), (m, k, n)):
        return y_out.reshape(*a_q.shape[:-1], n) if a_q.ndim > 2 else y_out
    return None


def _static_mm_cache_hit(
    w_q: torch.Tensor, w_scales: torch.Tensor, a_scales: torch.Tensor, bias: torch.Tensor | None
) -> bool:
    key = (w_q.data_ptr(), w_scales.data_ptr(), a_scales.data_ptr(), bias.data_ptr() if bias is not None else 0)
    entry = _STATIC_MM_CACHE.get(key)
    if entry is None:
        return False
    w_ref, ws_ref, as_ref, b_ref, e_vers, _, _ = entry
    b_o = _owner(bias) if bias is not None else None
    vers = (_ver(w_q), _ver(w_scales), _ver(a_scales), _ver(bias) if bias is not None else None)
    if any(v is None for v in vers[:3]) or (bias is not None and vers[3] is None):
        return False
    return (
        w_ref() is _owner(w_q)
        and ws_ref() is _owner(w_scales)
        and as_ref() is _owner(a_scales)
        and (b_o is None or (b_ref is not None and b_ref() is b_o))
        and e_vers == vers
    )


def _is_internal_qparam(a_scales) -> bool:
    return (
        torch.is_tensor(a_scales)
        and a_scales.dtype == torch.int64
        and a_scales.numel() == 1
        and getattr(a_scales, "_hf8_qparam", False)
    )


def hf8_matmul_qparam(
    a_q: torch.Tensor,
    qparam: torch.Tensor,
    w_q: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Private GEMM entry for packed int64 qparam descriptors (``a_scale * w_scale`` packed by for_gemm).

    The low 32 bits hold the combined FP32 scale; ``bias`` (when given) is pre-divided by that scale on
    device with non-positive scale protection so both eager and NPUGraph capture avoid host readback.
    """
    if qparam.dtype != torch.int64 or qparam.numel() != 1:
        raise ValueError(f"packed qparam must be scalar int64, got dtype={qparam.dtype}, numel={qparam.numel()}")
    x2, _ = prepare_weight(w_q, w_scales)
    a2 = a_q.reshape(-1, a_q.shape[-1]).contiguous()
    n = w_q.shape[0]
    qp = qparam.reshape(1).to(device=a_q.device, dtype=torch.int64)
    if bias is None:
        out = torch_npu.npu_quant_matmul(
            a2, x2, qp, pertoken_scale=None, bias=None,
            x1_dtype=_HF8_DTYPE, x2_dtype=_HF8_DTYPE, output_dtype=output_dtype,
        )
    else:
        combined = qp.view(torch.float32)[0].reshape(1)
        pos = combined > 0
        safe_c = torch.where(pos, combined, torch.ones_like(combined))
        b_f32 = prepare_bias(bias)
        bias_pre = (b_f32 / safe_c).contiguous()
        qp_eff = torch.where(pos, qp, (qp & -4294967296) + 0x3F800000)
        out = torch_npu.npu_quant_matmul(
            a2, x2, qp_eff, pertoken_scale=None, bias=bias_pre,
            x1_dtype=_HF8_DTYPE, x2_dtype=_HF8_DTYPE, output_dtype=output_dtype,
        )
    return out.reshape(*a_q.shape[:-1], n) if a_q.ndim > 2 else out


def hf8_matmul(
    a_q: torch.Tensor,
    a_scales: torch.Tensor,
    w_q: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    output_dtype: torch.dtype = torch.bfloat16,
    _qparam: bool | None = None,
) -> torch.Tensor:
    """Dispatch HiFloat8 GEMM on numeric scales (converted to FP32) or private tagged qparam scale."""
    is_qp = _is_internal_qparam(a_scales) if _qparam is None else _qparam
    if is_qp:
        return hf8_matmul_qparam(a_q, a_scales, w_q, w_scales, bias, output_dtype=output_dtype)
    a_scales = a_scales.to(device=a_q.device, dtype=torch.float32)
    w_scales = w_scales.to(device=a_q.device, dtype=torch.float32)
    if output_dtype == torch.bfloat16:
        sm = smallm_matmul(a_q, a_scales, w_q, w_scales, bias)
        if sm is not None:
            return sm

    x2, x2_scale = prepare_weight(w_q, w_scales)
    a2 = a_q.reshape(-1, a_q.shape[-1]).contiguous()
    m = a2.shape[0]
    n = w_q.shape[0]

    if a_scales.numel() == 1:
        if _native.capturing(w_q.device):
            out = _capture_dynamic_pt_matmul(a2, x2, x2_scale, a_scales, w_scales, bias, output_dtype)
        else:
            qparam, bias_pre = cached_static_mm_params(w_q, w_scales, a_scales, bias, x2_scale)
            out = torch_npu.npu_quant_matmul(
                a2, x2, qparam,
                pertoken_scale=None, bias=bias_pre,
                x1_dtype=_HF8_DTYPE, x2_dtype=_HF8_DTYPE, output_dtype=output_dtype,
            )
    else:
        xs = (
            a_scales
            if (a_scales.dtype == torch.float32 and a_scales.shape == (m,) and a_scales.is_contiguous())
            else a_scales.float().reshape(m).contiguous()
        )
        out = torch_npu.npu_quant_matmul(
            a2, x2, x2_scale,
            pertoken_scale=xs, bias=prepare_bias(bias),
            x1_dtype=_HF8_DTYPE, x2_dtype=_HF8_DTYPE, output_dtype=output_dtype,
        )
    return out.reshape(*a_q.shape[:-1], n) if a_q.ndim > 2 else out


def _capture_dynamic_pt_matmul(
    a2: torch.Tensor,
    x2: torch.Tensor,
    x2_scale: torch.Tensor,
    a_scales: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    if w_scales.numel() == 1 and _native.enabled():
        qparam = torch.empty((1,), dtype=torch.int64, device=a2.device)
        a_s = a_scales.float().reshape(1).contiguous()
        if bias is None:
            if _aot.launch("hf8_scale_to_qparam", (qparam, a_s, x2_scale), ()):
                return torch_npu.npu_quant_matmul(
                    a2, x2, qparam, pertoken_scale=None, bias=None,
                    x1_dtype=_HF8_DTYPE, x2_dtype=_HF8_DTYPE, output_dtype=output_dtype,
                )
        else:
            b_f32 = prepare_bias(bias)
            bias_pre = torch.empty((b_f32.numel(),), dtype=torch.float32, device=a2.device)
            if _aot.launch("hf8_scale_to_qparam_bias", (qparam, bias_pre, a_s, x2_scale, b_f32), (b_f32.numel(),)):
                return torch_npu.npu_quant_matmul(
                    a2, x2, qparam, pertoken_scale=None, bias=bias_pre,
                    x1_dtype=_HF8_DTYPE, x2_dtype=_HF8_DTYPE, output_dtype=output_dtype,
                )
    return torch_npu.npu_quant_matmul(
        a2, x2, x2_scale,
        pertoken_scale=a_scales.float().reshape(1).expand(a2.shape[0]),
        bias=prepare_bias(bias),
        x1_dtype=_HF8_DTYPE, x2_dtype=_HF8_DTYPE, output_dtype=output_dtype,
    )


def _qparam_out_spec(w_scale: torch.Tensor | None, device: torch.device):
    if torch.is_tensor(w_scale) and w_scale.numel() == 1 and w_scale.device == device:
        w_sc = w_scale.reshape(1) if w_scale.dtype == torch.float32 else w_scale.float().reshape(1)
        s = torch.empty((1,), dtype=torch.int64, device=device)
        s._hf8_qparam = True
        return s, w_sc.contiguous(), 1
    s = torch.empty((1,), dtype=torch.float32, device=device)
    return s, s, 0


def _next_w_scale(next_weight, device: torch.device, rows: int = 0) -> torch.Tensor | None:
    if (
        isinstance(next_weight, (tuple, list))
        and len(next_weight) >= 2
        and torch.is_tensor(next_weight[1])
        and next_weight[1].numel() == 1
        and next_weight[1].device == device
    ):
        # Preserve FP32 activation scale for small-M shapes eligible for pure-Cube hf8_smallm_cube.
        w_q = next_weight[0]
        if (
            0 < rows <= 64
            and rows % 2 == 0
            and torch.is_tensor(w_q)
            and w_q.ndim == 2
            and w_q.shape[1] % 128 == 0
            and w_q.shape[0] % 32 == 0
            and w_q.shape[0] <= 8192
        ):
            return None
        return next_weight[1]
    return None


def dyn_pt_quant(xc: torch.Tensor, w_scale: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not _native.enabled() or xc.dtype != torch.bfloat16:
        return None
    xc2 = xc.reshape(-1, xc.shape[-1])
    rows, cols = xc2.shape
    if cols % 64 != 0 or cols > 12288:
        return None
    q = torch.empty(xc.shape, dtype=torch.uint8, device=xc.device)
    s, w_sc, out_qp = _qparam_out_spec(w_scale, xc.device)
    q2 = q.reshape(rows, cols)
    if rows * cols <= 16384:
        if _aot.launch("hf8_dyn_quant_small", (q2, s, xc2, w_sc), (rows, cols, out_qp)):
            return q, s
        return None
    cm = torch.empty((64,), dtype=torch.float32, device=xc.device)
    if _aot.launch("hf8_dyn_coremax", (cm, xc2), (rows, cols)):
        if _aot.launch("hf8_dyn_quant_from_coremax", (q2, s, xc2, cm, w_sc), (rows, cols, out_qp)):
            return q, s
    return None


def dyn_pt_swiglu(gu: torch.Tensor, w_scale: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor] | None:
    rows, n = gu.shape[0], gu.shape[1] // 2
    if not _native.enabled() or gu.dtype != torch.bfloat16 or n % 64 != 0 or n > 12288:
        return None
    gu_c = gu.contiguous()
    q = torch.empty((rows, n), dtype=torch.uint8, device=gu.device)
    s, w_sc, out_qp = _qparam_out_spec(w_scale, gu.device)
    y = torch.empty((rows, n), dtype=torch.bfloat16, device=gu.device)
    cm = torch.empty((64,), dtype=torch.float32, device=gu.device)
    if _aot.launch("hf8_dyn_swiglu_coremax", (y, cm, gu_c), (rows, n)):
        if _aot.launch("hf8_dyn_quant_from_coremax", (q, s, y, cm, w_sc), (rows, n, out_qp)):
            return q, s
    return None


def dyn_pt_gelu_tanh(
    y2: torch.Tensor, orig_shape: tuple, w_scale: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor] | None:
    rows, cols = y2.shape
    if not _native.enabled() or y2.dtype != torch.bfloat16 or cols % 64 != 0 or cols > 12288:
        return None
    q = torch.empty((rows, cols), dtype=torch.uint8, device=y2.device)
    s, w_sc, out_qp = _qparam_out_spec(w_scale, y2.device)
    act = torch.empty((rows, cols), dtype=torch.bfloat16, device=y2.device)
    cm = torch.empty((64,), dtype=torch.float32, device=y2.device)
    if _aot.launch("hf8_dyn_gelu_tanh_coremax", (act, cm, y2), (rows, cols)):
        if _aot.launch("hf8_dyn_quant_from_coremax", (q, s, act, cm, w_sc), (rows, cols, out_qp)):
            return q.reshape(orig_shape), s
    return None


def dyn_pt_rmsnorm(
    x2: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    zero_centered: bool,
    w_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    rows, cols = x2.shape
    if not _native.enabled() or x2.dtype != torch.bfloat16 or cols % 64 != 0 or cols > 8192:
        return None
    gamma = prepare_gamma(weight, zero_centered=zero_centered)
    q = torch.empty(x2.shape, dtype=torch.uint8, device=x2.device)
    s, w_sc, out_qp = _qparam_out_spec(w_scale, x2.device)
    eb, ikb = float_bits(eps), float_bits(1.0 / cols)
    y = torch.empty(x2.shape, dtype=torch.bfloat16, device=x2.device)
    cm = torch.empty((64,), dtype=torch.float32, device=x2.device)
    if _aot.launch("hf8_dyn_rmsnorm_coremax", (x2, y, cm, x2, x2, gamma), (eb, ikb, rows, cols, 0)):
        if _aot.launch("hf8_dyn_quant_from_coremax", (q, s, y, cm, w_sc), (rows, cols, out_qp)):
            return q, s
    return None


def dyn_pt_add_rmsnorm(
    x2: torch.Tensor,
    res2: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    zero_centered: bool,
    orig_shape: tuple,
    w_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]] | None:
    rows, cols = x2.shape
    if not _native.enabled() or x2.dtype != torch.bfloat16 or cols % 64 != 0 or cols > 8192:
        return None
    gamma = prepare_gamma(weight, zero_centered=zero_centered)
    sum_out = torch.empty(x2.shape, dtype=torch.bfloat16, device=x2.device)
    q = torch.empty(x2.shape, dtype=torch.uint8, device=x2.device)
    s, w_sc, out_qp = _qparam_out_spec(w_scale, x2.device)
    eb, ikb = float_bits(eps), float_bits(1.0 / cols)
    y = torch.empty(x2.shape, dtype=torch.bfloat16, device=x2.device)
    cm = torch.empty((64,), dtype=torch.float32, device=x2.device)
    if _aot.launch("hf8_dyn_rmsnorm_coremax", (sum_out, y, cm, x2, res2, gamma), (eb, ikb, rows, cols, 1)):
        if _aot.launch("hf8_dyn_quant_from_coremax", (q, s, y, cm, w_sc), (rows, cols, out_qp)):
            return sum_out.reshape(orig_shape), (q, s)
    return None


def dyn_pt_layernorm(
    x2: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    w_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    rows, cols = x2.shape
    if not _native.enabled() or x2.dtype != torch.bfloat16 or cols % 64 != 0 or cols > 8192:
        return None
    gamma = prepare_gamma(weight, zero_centered=False)
    beta = prepare_bias(bias)
    q = torch.empty(x2.shape, dtype=torch.uint8, device=x2.device)
    s, w_sc, out_qp = _qparam_out_spec(w_scale, x2.device)
    y = torch.empty(x2.shape, dtype=torch.bfloat16, device=x2.device)
    cm = torch.empty((64,), dtype=torch.float32, device=x2.device)
    if _aot.launch(
        "hf8_dyn_layernorm_coremax",
        (y, cm, x2, gamma, beta),
        (float_bits(eps), float_bits(1.0 / cols), rows, cols),
    ):
        if _aot.launch("hf8_dyn_quant_from_coremax", (q, s, y, cm, w_sc), (rows, cols, out_qp)):
            return q, s
    return None


def quantize_for_gemm(ops, x: torch.Tensor, next_weight, *, scale=None, per_tensor: bool = False):
    """Internal quantize helper for GEMM: may return a tagged int64 qparam scale slot for hf8_matmul."""
    if scale is None and per_tensor and x.device.type == "npu":
        rows = x.numel() // x.shape[-1] if x.ndim >= 2 and x.shape[-1] > 0 else 0
        ws = _next_w_scale(next_weight, x.device, rows)
        res = dyn_pt_quant(x.contiguous(), w_scale=ws)
        if res is not None:
            return res
    return ops.hifloat8_quantize(x, scale=scale, per_tensor=per_tensor)


def rmsnorm_quant_for_gemm(
    ops,
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    next_weight,
    *,
    zero_centered: bool = False,
    scale=None,
    per_tensor: bool = False,
):
    if scale is None and per_tensor and x.device.type == "npu":
        rows = x.numel() // x.shape[-1] if x.ndim >= 2 and x.shape[-1] > 0 else 0
        ws = _next_w_scale(next_weight, x.device, rows)
        res = dyn_pt_rmsnorm(x.reshape(-1, x.shape[-1]).contiguous(), norm_weight, eps, zero_centered, w_scale=ws)
        if res is not None:
            return res
    fn = ops.hifloat8_zero_centered_rms_norm_quantize if zero_centered else ops.hifloat8_rms_norm_quantize
    return fn(x, norm_weight, eps, scale=scale, per_tensor=per_tensor)


def add_rmsnorm_quant_for_gemm(
    ops,
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    next_weight,
    *,
    zero_centered: bool = False,
    scale=None,
    per_tensor: bool = False,
):
    if scale is None and per_tensor and x.device.type == "npu" and x.shape == residual.shape:
        rows = x.numel() // x.shape[-1] if x.ndim >= 2 and x.shape[-1] > 0 else 0
        ws = _next_w_scale(next_weight, x.device, rows)
        res = dyn_pt_add_rmsnorm(
            x.reshape(-1, x.shape[-1]).contiguous(),
            residual.reshape(-1, residual.shape[-1]).contiguous(),
            norm_weight, eps, zero_centered, x.shape, w_scale=ws,
        )
        if res is not None:
            return res
    fn = ops.hifloat8_add_zero_centered_rms_norm_quantize if zero_centered else ops.hifloat8_add_rms_norm_quantize
    return fn(x, residual, norm_weight, eps, scale=scale, per_tensor=per_tensor)


def gemm_glu_quant_for_gemm(ops, x, gate_up_weight, down_weight, *, scale=None, per_tensor: bool = False):
    if scale is None and per_tensor and x[0].device.type == "npu":
        rows = x[0].numel() // x[0].shape[-1] if x[0].ndim >= 2 and x[0].shape[-1] > 0 else 0
        ws = _next_w_scale(down_weight, x[0].device, rows)
        gu = ops.hifloat8_gemm_epilogue(x, gate_up_weight)
        res = dyn_pt_swiglu(gu, w_scale=ws)
        if res is not None:
            return res
    return ops.hifloat8_gemm_glu_quantize(x, gate_up_weight, scale=scale, per_tensor=per_tensor)


def add_layernorm_quant(
    ops,
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    *,
    scale=None,
    per_tensor: bool = False,
):
    """Fused ``sum = x + residual; layer_norm_quantize(sum, weight, bias, eps)``."""
    k = x.shape[-1]
    if (
        _native.enabled()
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and x.shape == residual.shape
        and k % 64 == 0
        and k <= 8192
        and torch.is_tensor(scale)
        and scale.numel() == 1
        and scale.device == x.device
    ):
        x2 = x.reshape(-1, k).contiguous()
        res2 = residual.reshape(-1, k).contiguous()
        s_sc = prepare_scale(scale, x2.device)
        sum_out = torch.empty_like(x2)
        q = torch.empty(x2.shape, dtype=torch.uint8, device=x2.device)
        if s_sc is not None and _aot.launch(
            "hf8_layernorm_static_quant",
            (sum_out, q, x2, res2, prepare_gamma(weight), prepare_bias(bias), s_sc),
            (float_bits(eps), float_bits(1.0 / k), x2.shape[0], k, 1),
        ):
            return sum_out.reshape(x.shape), (q, s_sc)
    sum_out = x + residual
    return sum_out, ops.hifloat8_layer_norm_quantize(sum_out, weight, bias, eps, scale=scale, per_tensor=per_tensor)


def gdn_norm_quant(
    ops,
    h: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    rows_keep: torch.Tensor,
    next_weight,
    branch: torch.Tensor | None = None,
    *,
    scale=None,
    per_tensor: bool = False,
):
    """Fused ``Add + ZeroCenteredRMSNorm + KeepMask -> (h_sum, qkv_z_in, ba_bf16)`` for GDN layers."""
    b, p, k = h.shape
    if (
        _native.enabled()
        and h.device.type == "npu"
        and h.dtype == torch.bfloat16
        and b == 1
        and k % 64 == 0
        and k <= 8192
    ):
        has_res = 1 if branch is not None else 0
        x2 = branch.reshape(p, k).contiguous() if has_res else h.reshape(p, k).contiguous()
        res2 = h.reshape(p, k).contiguous()
        sum_out = torch.empty_like(x2) if has_res else res2
        yb_out = torch.empty((p, k), dtype=torch.bfloat16, device=h.device)
        keep_c = rows_keep.reshape(p).float().contiguous()
        gamma = prepare_gamma(weight, zero_centered=True)
        eb, ikb = float_bits(eps), float_bits(1.0 / k)
        s_sc = prepare_scale(scale, h.device) if torch.is_tensor(scale) and scale.device == h.device else None
        if s_sc is not None:
            q_out = torch.empty((p, k), dtype=torch.uint8, device=h.device)
            if _aot.launch(
                "hf8_add_rmsnorm_keep_quant",
                (sum_out, q_out, yb_out, x2, res2, gamma, keep_c, s_sc),
                (eb, ikb, p, k, has_res, 1, 1, 1),
            ):
                return sum_out.view(1, p, k), (q_out, s_sc), yb_out
        if _aot.launch(
            "hf8_add_rmsnorm_keep_quant",
            (sum_out, yb_out, yb_out, x2, res2, gamma, keep_c, keep_c),
            (eb, ikb, p, k, has_res, 1, 0, 1),
        ):
            qkvz_in = quantize_for_gemm(ops, yb_out, next_weight, scale=scale, per_tensor=per_tensor)
            return sum_out.view(1, p, k), qkvz_in, yb_out
    if branch is not None:
        h, normed = ops.add_zero_centered_rms_norm(branch.view(h.shape), h, weight, eps)
    else:
        normed = ops.zero_centered_rms_norm(h, weight, eps)
    yb_out = normed.view(p, k) * rows_keep.to(h.dtype)[:, None]
    qkvz_in = quantize_for_gemm(ops, yb_out, next_weight, scale=scale, per_tensor=per_tensor)
    return h, qkvz_in, yb_out


def _cann_gdn_supported(
    qkv, zba, conv_weight, A_log, dt_bias, norm_weight, hk, hv, dk, dv, eps
) -> bool:
    """Mirror CANN ``_run_chunk_core`` input envelope so unsupported calls fall back cleanly."""
    tensors = (qkv, conv_weight, A_log, dt_bias, norm_weight)
    if any(not torch.is_tensor(t) for t in tensors):
        return False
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
        return False
    tokens, channels = qkv.shape[1:]
    if isinstance(zba, tuple):
        if (
            len(zba) != 2
            or not all(torch.is_tensor(z) for z in zba)
            or zba[0].shape != (1, tokens, hv * dv)
            or zba[1].shape != (1, tokens, 2 * hv)
        ):
            return False
        z_tensors = zba
    else:
        if not torch.is_tensor(zba) or tuple(zba.shape) != (1, tokens, hv * (dv + 2)):
            return False
        z_tensors = (zba,)
    if (
        channels != 2 * hk * dk + hv * dv
        or conv_weight.ndim != 2
        or conv_weight.shape[0] != channels
        or conv_weight.shape[1] < 1
        or tuple(A_log.shape) != (hv,)
        or tuple(dt_bias.shape) != (hv,)
        or tuple(norm_weight.shape) != (dv,)
    ):
        return False
    if any(t.device != qkv.device for t in (*z_tensors, conv_weight, A_log, dt_bias, norm_weight)):
        return False
    if (
        any(t.dtype != torch.bfloat16 for t in (*z_tensors, conv_weight, norm_weight))
        or A_log.dtype not in (torch.bfloat16, torch.float32)
        or dt_bias.dtype not in (torch.bfloat16, torch.float32)
        or not isinstance(eps, (int, float))
        or not math.isfinite(eps)
        or eps <= 0
    ):
        return False
    return True


def gdn_quant_out(
    ops,
    qkv,
    zba,
    conv_weight,
    A_log,
    dt_bias,
    norm_weight,
    hk,
    hv,
    dk,
    dv,
    eps,
    *,
    next_weight=None,
    scale=None,
    per_tensor: bool = False,
):
    """Run zero-copy CANN BF16 chunk GDN and fuse gate * RMSNorm + HiFloat8 quantization."""
    if (
        _native.enabled()
        and _cann_gdn_supported(qkv, zba, conv_weight, A_log, dt_bias, norm_weight, hk, hv, dk, dv, eps)
    ):
        from xinfer.ops.backends.ascend.bf16 import attn as _asc_attn

        runner = getattr(_asc_attn, "_gated_delta_net", None)
        if runner is not None and hasattr(runner, "_run_chunk_core"):
            out, z, tokens, r_hv, r_dv = runner._run_chunk_core(
                qkv, zba, conv_weight, A_log, dt_bias, norm_weight, hk, hv, dk, dv, eps,
            )
            c = r_hv * r_dv
            if r_dv % 64 == 0 and r_dv <= 512 and z.ndim == 3 and z.stride(-1) == 1:
                z2 = z.view(tokens, -1)
                nw = prepare_gamma(norm_weight, zero_centered=False)
                eb, idv = float_bits(eps), float_bits(1.0 / r_dv)
                s_sc = (
                    prepare_scale(scale, qkv.device)
                    if torch.is_tensor(scale) and scale.device == qkv.device
                    else None
                )
                if s_sc is not None:
                    q_out = torch.empty((tokens, c), dtype=torch.uint8, device=qkv.device)
                    if _aot.launch(
                        "hf8_gdr_gate_rmsnorm_quant",
                        (q_out, out.view(tokens, c), out.view(tokens, c), z2, nw, s_sc),
                        (eb, idv, tokens, r_hv, r_dv, z2.stride(0), 1),
                    ):
                        return q_out, s_sc
                bf_out = torch.empty((tokens, c), dtype=torch.bfloat16, device=qkv.device)
                if _aot.launch(
                    "hf8_gdr_gate_rmsnorm_quant",
                    (bf_out, bf_out, out.view(tokens, c), z2, nw, nw),
                    (eb, idv, tokens, r_hv, r_dv, z2.stride(0), 0),
                ):
                    return quantize_for_gemm(ops, bf_out, next_weight, scale=scale, per_tensor=per_tensor)
            gate = F.silu(z.view(tokens, r_hv, r_dv).float())
            raw = out.reshape(-1, r_dv).float()
            normed = raw * torch.rsqrt(raw.pow(2).mean(dim=-1, keepdim=True) + eps)
            result = (norm_weight * normed.to(qkv.dtype) * gate.reshape(-1, r_dv)).to(qkv.dtype)
            return quantize_for_gemm(ops, result, next_weight, scale=scale, per_tensor=per_tensor)
    zba_packed = torch.cat(zba, dim=-1) if isinstance(zba, tuple) else zba
    o = ops.gated_delta_net(qkv, zba_packed, conv_weight, A_log, dt_bias, norm_weight, hk, hv, dk, dv, eps)
    return quantize_for_gemm(ops, o.view(qkv.shape[1], -1), next_weight, scale=scale, per_tensor=per_tensor)
