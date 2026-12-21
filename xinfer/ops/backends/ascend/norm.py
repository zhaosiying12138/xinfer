"""Ascend normalization operators for the two model families.

| Operator | Implementation |
|---|---|
| ``rms_norm``, ``zero_centered_rms_norm`` | RMSNorm with plain or zero-centered weights |
| ``add_rms_norm``, ``add_zero_centered_rms_norm`` | Residual add and RMSNorm |
| ``layer_norm_cast`` | LayerNorm on an owned output buffer |
| ``modulated_rms_norm``, ``gated_residual_modulated_rms_norm`` | AdaRMSNorm with optional gated residual |
| ``identity_layer_norms_`` | Fused pair of AdaRMSNorm operations with a gated residual |
"""

from functools import wraps

import torch

from xinfer.ops.backends.ascend._support import (
    PLATFORMS, PRIORITY, VERSION, canonical, entry, has_functions, partial, xc,
)
from xinfer.ops.backends.ascend import _mxfp8
from xinfer.ops.reference.norm import (
    add_rms_norm as reference_add_rms_norm,
    add_zero_centered_rms_norm as reference_add_zero_centered_rms_norm,
    gated_residual_modulated_rms_norm as reference_gated_residual_modulated_rms_norm,
    identity_layer_norms_ as reference_identity_layer_norms_,
    layer_norm_cast as reference_layer_norm_cast,
    modulated_rms_norm as reference_modulated_rms_norm,
    rms_norm as reference_rms_norm,
    zero_centered_rms_norm as reference_zero_centered_rms_norm,
)
from xinfer.ops.registry import register

canonical_norm = canonical("add_rms_norm", reference_add_rms_norm)
norm_library = xc if canonical_norm is not None else entry("add_rmsnorm") if has_functions("add_rmsnorm") else None


def _supported(x, residual, weight, eps):
    if canonical_norm is not None:
        return True
    return (x.device.type == "npu" and x.shape == residual.shape and residual.device == x.device
            and weight.shape == (x.shape[-1],) and weight.device == x.device
            and weight.dtype in _WEIGHT_DTYPES
            and x.dtype == residual.dtype and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and 0 < eps <= torch.finfo(torch.float32).max)


@register("add_rms_norm", backend="ascend", priority=PRIORITY, platforms=PLATFORMS,
          requires=norm_library,
          version=VERSION)
@partial(reference_add_rms_norm, check=_supported)
def add_rms_norm(x, residual, weight, eps):
    # ``_supported`` already validated NPU residency, matching shapes/dtypes, and finite positive eps.
    contig_bf16 = (
        x.dtype == torch.bfloat16
        and x.is_contiguous()
        and residual.is_contiguous()
        and weight.is_contiguous()
    )
    if contig_bf16:
        try:
            from xinfer.ops.backends.ascend import buffered_add_rmsnorm

            if x.dim() == 2 and x.shape[-1] == 1280:
                return buffered_add_rmsnorm.add_rms_v1280(x, residual, weight, eps)
            if x.dim() == 3 and x.shape[0] == 1 and x.shape[-1] == 2048 and x.shape[1] % 4 == 0:
                return buffered_add_rmsnorm.add_rms_p2048(x, residual, weight, eps)
        except (ImportError, OSError):
            pass
        if x.shape == (1, 16, 1024) and weight.dtype == torch.float32:
            try:
                from xinfer.ops.backends.ascend import fused_rmsnorm

                return fused_rmsnorm.add_rms_m16(x, residual, weight, eps)
            except (ImportError, OSError):
                pass
    if canonical_norm is not None:
        return canonical_norm(x, residual, weight, eps)
    return xc.add_rmsnorm(residual, x, weight.contiguous(), float(eps), inference=True)


# ---------------------------------------------------------------- WALL-OSS-1.0-Nano normalization family
_rmsnorm = getattr(xc, "Rmsnorm", None) if xc is not None else None
_add_rmsnorm = getattr(xc, "AddRmsnorm", None) if xc is not None else None
_adarmsnorm = getattr(xc, "Adarmsnorm", None) if xc is not None else None
_layernorm_inplace = getattr(xc, "layernorm_inplace", None) if xc is not None else None
_double_adarmsnorm = getattr(xc, "double_adarmsnorm_gated_residual_inplace", None) if xc is not None else None

_rms = _rmsnorm() if callable(_rmsnorm) else None
_add_rms = _add_rmsnorm() if callable(_add_rmsnorm) else None
_adarms = _adarmsnorm() if callable(_adarmsnorm) else None


def _plain_supported(x, weight, eps):
    """The entry's own layout: NPU rows with a BF16 / FP32 weight, the dtypes its kernels take."""
    return (x.device.type == "npu" and weight.device == x.device and weight.dtype in _WEIGHT_DTYPES
            and x.dtype in (torch.bfloat16, torch.float16, torch.float32) and weight.shape == (x.shape[-1],))


@register("rms_norm", backend="ascend", priority=PRIORITY, platforms=PLATFORMS,
          requires=xc if _rms is not None else None,
          version=VERSION)
@partial(reference_rms_norm, check=_plain_supported)
def rms_norm(x, weight, eps):
    # The 16-row action norm and the vision and prefill norms have distinct native shapes.
    if (
        x.shape == (1, 16, 1024)
        and x.dtype == torch.bfloat16 and x.is_contiguous()
        and weight.dtype == torch.float32 and weight.is_contiguous()
        and 0 < eps <= torch.finfo(torch.float32).max
    ):
        try:
            from xinfer.ops.backends.ascend import fused_rmsnorm

            return fused_rmsnorm.rms_m16(x, weight, eps)
        except (ImportError, OSError):
            pass
    try:
        from xinfer.ops.backends.ascend import rms_plans

        plan = rms_plans.plain_rms(x, weight, eps)
        if plan is not None:
            return plan
    except (ImportError, OSError):
        pass
    return _rms(x, weight, float(eps), True, False)


def _npu_same_device(*tensors) -> bool:
    """Every tensor sits on one NPU device. The entries take the mixed layout the 2B checkpoint stores: BF16
    activations with FP32 norm weights and modulation tables."""
    first = tensors[0]
    return first.device.type == "npu" and all(t.device == first.device for t in tensors)


# FP32 is what the 2B checkpoint stores for the norm weights; a BF16 weight is promoted by the entry.
_WEIGHT_DTYPES = (torch.bfloat16, torch.float32)


def _layer_norm_supported(x, weight, bias, eps):
    return (_npu_same_device(x, weight, bias)
            and weight.dtype in _WEIGHT_DTYPES and bias.dtype in _WEIGHT_DTYPES)


@register("layer_norm_cast", backend="ascend", priority=PRIORITY, platforms=PLATFORMS,
          requires=xc,
          version=VERSION)
@partial(reference_layer_norm_cast, check=_layer_norm_supported)
def layer_norm_cast(x, weight, bias, eps):
    if not callable(_layernorm_inplace):
        return reference_layer_norm_cast(x, weight, bias, eps)
    # The entry normalizes in place and returns its first tensor, while this operator's contract is functional:
    # the caller keeps using ``x`` as its residual. Clone so the entry overwrites the copy.
    return _layernorm_inplace(x.clone(), weight, bias, float(eps))


def _zero_centered_supported(x, weight, eps):
    return _npu_same_device(x, weight) and weight.dtype in _WEIGHT_DTYPES


@register("zero_centered_rms_norm", backend="ascend", priority=PRIORITY, platforms=PLATFORMS,
          requires=xc if _rms is not None else None,
          version=VERSION)
@partial(reference_zero_centered_rms_norm, check=_zero_centered_supported)
def zero_centered_rms_norm(x, weight, eps):
    # ``zero_centered`` makes the entry scale by ``1 + weight``, the checkpoint's raw VoT weight.
    return _rms(x, weight, float(eps), True, True)


def _add_zero_centered_supported(x, residual, weight, eps):
    return (_npu_same_device(x, residual, weight) and x.dtype == residual.dtype
            and weight.dtype in _WEIGHT_DTYPES)


@register("add_zero_centered_rms_norm", backend="ascend", priority=PRIORITY, platforms=PLATFORMS,
          requires=xc,
          version=VERSION)
@partial(reference_add_zero_centered_rms_norm, check=_add_zero_centered_supported)
def add_zero_centered_rms_norm(x, residual, weight, eps):
    if _add_rms is None:
        return reference_add_zero_centered_rms_norm(x, residual, weight, eps)
    try:
        from xinfer.ops.backends.ascend import projection_norm_epilogue
    except (ImportError, OSError):
        pass
    else:
        fused = projection_norm_epilogue.normprep_norm(x, residual, weight, eps)
        if fused is not None:
            return fused
    return _add_rms(residual, x, weight, float(eps), True, True)


def _bind_add_zero_centered_rms_norm(*, layer_index):
    from xinfer.ops.backends.ascend import fused_norm_reduction

    if layer_index < fused_norm_reduction.FROM_LAYER:
        return add_zero_centered_rms_norm

    @wraps(add_zero_centered_rms_norm)
    def fused(x, residual, weight, eps):
        result = fused_norm_reduction.rmsnorm_full(x, residual, weight, eps)
        return add_zero_centered_rms_norm(x, residual, weight, eps) if result is None else result

    return fused


add_zero_centered_rms_norm.bind = _bind_add_zero_centered_rms_norm


def _modulated_supported(x, modulation, eps, pinned_modulation=None, pinned_rows=None):
    """Each action kernel processes one fixed tile per batch item, with no runtime strides."""
    if (x.ndim != 3 or x.shape[0] == 0 or x.shape[1:] != (16, 1024)
            or x.dtype != torch.bfloat16 or not x.is_contiguous()
            or modulation.shape != (x.shape[0], 3072) or modulation.dtype != torch.float32
            or not modulation.is_contiguous() or not _npu_same_device(x, modulation)):
        return False
    if pinned_rows is None:
        return pinned_modulation is None
    return (pinned_modulation is not None and _npu_same_device(x, pinned_modulation, pinned_rows)
            and pinned_modulation.shape == modulation.shape and pinned_modulation.dtype == torch.float32
            and pinned_modulation.is_contiguous() and pinned_rows.shape == (x.shape[0],)
            and pinned_rows.dtype == torch.int32 and pinned_rows.is_contiguous())


def _gated_supported(residual, branch, branch_gate, modulation, eps, pinned_modulation=None, pinned_rows=None):
    # The unpinned kernel reads one shared gate. The pinned kernel reads a gate per token.
    return (_modulated_supported(residual, modulation, eps, pinned_modulation, pinned_rows)
            and _npu_same_device(residual, branch, branch_gate)
            and branch.shape == residual.shape and branch.dtype == residual.dtype and branch.is_contiguous()
            and branch_gate.shape == (residual.shape[0], 1 if pinned_rows is None else 16, 1024)
            and branch_gate.dtype == residual.dtype and branch_gate.is_contiguous())


_identity_operands = {}  # (device, batch, pinned) -> (zero residual, one branch gate)


def _modulated_identity_operands(x, pinned):
    """Cached zero-residual and unit-gate operands reducing gated AdaRMSNorm to plain AdaRMSNorm."""
    key = (x.device, x.shape[0], bool(pinned))
    pair = _identity_operands.get(key)
    if pair is None:
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("warm up the identity operands on this stream before graph capture")
        gate = (torch.ones(x.shape[0], 16, 1024, dtype=torch.bfloat16, device=x.device) if pinned
                else torch.ones(x.shape[0], 1, 1024, dtype=torch.bfloat16, device=x.device))
        pair = (torch.zeros(x.shape[0], 16, 1024, dtype=torch.bfloat16, device=x.device), gate)
        _identity_operands[key] = pair
    return pair


@register("modulated_rms_norm", backend="ascend", priority=PRIORITY, platforms=PLATFORMS,
          requires=xc if _adarms is not None else None,
          version=VERSION)
@partial(reference_modulated_rms_norm, check=_modulated_supported)
def modulated_rms_norm(x, modulation, eps, pinned_modulation=None, pinned_rows=None):
    if x.dim() == 3 and x.shape[0] in (1, 2, 4):
        zeros, ones = _modulated_identity_operands(
            x, pinned_modulation is not None or pinned_rows is not None)
        out, gate, _ = _adarms(x, modulation, float(eps), True,
                               pinned_modulation=pinned_modulation, pinned_rows=pinned_rows,
                               residual=zeros, branch_gate=ones)
        return out, gate
    return _adarms(x, modulation, float(eps), True,
                   pinned_modulation=pinned_modulation, pinned_rows=pinned_rows)


@register("gated_residual_modulated_rms_norm", backend="ascend", priority=PRIORITY, platforms=PLATFORMS,
          requires=xc if _adarms is not None else None,
          version=VERSION)
@partial(reference_gated_residual_modulated_rms_norm, check=_gated_supported)
def gated_residual_modulated_rms_norm(residual, branch, branch_gate, modulation, eps,
                                      pinned_modulation=None, pinned_rows=None):
    return _adarms(branch, modulation, float(eps), True,
                   pinned_modulation=pinned_modulation, pinned_rows=pinned_rows,
                   residual=residual, branch_gate=branch_gate)


@register("identity_layer_norms_", backend="ascend", priority=PRIORITY, platforms=PLATFORMS,
          requires=xc if callable(_double_adarmsnorm) else None,
          version=VERSION, deterministic=True)
@partial(reference_identity_layer_norms_,
         check=lambda residual, branch, branch_gate, input_modulation, post_modulation, eps,
         pinned_input_modulation=None, pinned_post_modulation=None, pinned_rows=None:
         _gated_supported(residual, branch, branch_gate, input_modulation, eps, pinned_input_modulation, pinned_rows)
         and _modulated_supported(residual, post_modulation, eps, pinned_post_modulation, pinned_rows))
def identity_layer_norms_(residual, branch, branch_gate, input_modulation, post_modulation, eps,
                          pinned_input_modulation=None, pinned_post_modulation=None, pinned_rows=None):
    gate = torch.empty_like(branch_gate)
    _double_adarmsnorm(residual, branch, gate, branch_gate, input_modulation, post_modulation, float(eps),
                       pinned_input_modulation=pinned_input_modulation,
                       pinned_post_modulation=pinned_post_modulation, pinned_rows=pinned_rows)
    return gate


@register("mxfp8_layer_norm_quantize", backend="ascend", **_mxfp8.MXFP8)
def mxfp8_layer_norm_quantize(x, weight, bias, eps):
    return _mxfp8.layer_norm_quantize(x, weight, bias, eps, layer_norm_cast)


@register("mxfp8_zero_centered_rms_norm_quantize", backend="ascend", **_mxfp8.MXFP8)
def mxfp8_zero_centered_rms_norm_quantize(x, weight, eps):
    return _mxfp8.rmsnorm_quantize(x, weight, eps, zero_centered=True)


@register("mxfp8_add_zero_centered_rms_norm_quantize", backend="ascend", **_mxfp8.MXFP8)
def mxfp8_add_zero_centered_rms_norm_quantize(x, residual, weight, eps):
    return _mxfp8.rmsnorm_quantize(x, weight, eps, residual=residual, zero_centered=True)


@register("mxfp8_rmsnorm_quantize", backend="ascend", **_mxfp8.MXFP8)
def mxfp8_rmsnorm_quantize(x, weight, eps, *, share_scale_128=True):
    return _mxfp8.rmsnorm_quantize(x, weight, eps)


@register("mxfp8_add_rms_norm_quantize", backend="ascend", **_mxfp8.MXFP8)
def mxfp8_add_rms_norm_quantize(x, residual, weight, eps):
    return _mxfp8.rmsnorm_quantize(x, weight, eps, residual=residual)
