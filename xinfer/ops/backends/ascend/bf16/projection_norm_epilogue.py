"""Fused projection and normalization epilogues in the in-tree Ascend native library."""

from __future__ import annotations

import ctypes
from threading import Lock

import torch

from xinfer.ops.backends.ascend import _native

_LOCK = Lock()
_ENTRIES: dict = {}


def _entry(name, pointers, scalars):
    key = (name, pointers, scalars)
    with _LOCK:
        pair = _ENTRIES.get(key)
        if pair is None:
            lib = _native.core_library()
            if lib is None:
                return None
            try:
                call = getattr(lib, f"xinfer_aot_{name}_call")
                call.restype = ctypes.c_int32
                call.argtypes = [ctypes.c_void_p] * pointers + [ctypes.c_int64] * scalars + [ctypes.c_void_p]
                error = getattr(lib, f"xinfer_aot_{name}_get_last_error")
                error.restype = ctypes.c_char_p
            except (AttributeError, OSError):
                _ENTRIES[key] = None
                return None
            pair = (call, error)
            _ENTRIES[key] = pair
    return pair


def _launch(name, tensors, scalars):
    if _native.launch_kernel(name, tensors, scalars):
        return True
    pair = _entry(name, len(tensors), len(scalars))
    if pair is None:
        return False
    call, error = pair
    stream = torch.npu.current_stream(tensors[0].device).npu_stream
    status = call(
        *[ctypes.c_void_p(tensor.data_ptr()) for tensor in tensors],
        *[ctypes.c_int64(scalar) for scalar in scalars],
        ctypes.c_void_p(stream),
    )
    if status:
        message = error()
        raise RuntimeError(f"{name} failed: {message.decode('utf-8', 'replace') if message else 'unknown'}")
    return True


def _flat(t) -> bool:
    return t is not None and t.is_contiguous() and t.device.type == "npu"


def _rows(x) -> int:
    rows = 1
    for dim in x.shape[:-1]:
        rows *= dim
    return rows


def normprep_norm(x, residual, weight, eps):
    """Compute ``(sum, normed)`` of ``add_zero_centered_rms_norm`` via fused prep/apply passes."""
    if not (_flat(x) and x.dtype == torch.bfloat16 and x.shape[-1] == 2048
            and _flat(residual) and residual.dtype == torch.bfloat16
            and residual.shape == x.shape and residual.device == x.device
            and _flat(weight) and weight.shape == (2048,)
            and weight.dtype == torch.float32 and weight.device == x.device
            and _rows(x) % 4 == 0 and _rows(x) > 0):
        return None
    rows = _rows(x)
    if _entry("normprep_c2048", 4, 1) is None or _entry("apply_rstd_c2048", 4, 1) is None:
        return None
    s = torch.empty_like(x)
    sq = torch.empty((rows, 2048), dtype=torch.float32, device=x.device)
    if not _launch("normprep_c2048", (s, sq, x, residual), (rows,)):
        return None
    rstd = torch.rsqrt(sq.mean(-1, keepdim=True) + float(eps))
    normed = torch.empty_like(x)
    if not _launch("apply_rstd_c2048", (normed, s, rstd.reshape(-1), weight), (rows,)):
        raise RuntimeError("norm apply launcher disappeared after normprep")
    return s, normed


def zbasplit(acc, keep, conv=6144):
    """Split and row-mask ``[rows, 8224]`` FP32 accumulator into contiguous BF16 ``(conv, zba)``."""
    if not (_flat(acc) and acc.dtype == torch.float32 and acc.dim() == 2
            and acc.shape[1] == 8224 and _flat(keep) and keep.dtype == torch.float32
            and keep.shape == (acc.shape[0],) and acc.shape[0] > 0):
        return None
    rows = acc.shape[0]
    conv_buf = acc.new_empty((rows, conv), dtype=torch.bfloat16)
    zba_buf = acc.new_empty((rows, acc.shape[1] - conv), dtype=torch.bfloat16)
    if not _launch("zbasplit_c8224", (conv_buf, zba_buf, acc, keep), (rows,)):
        return None
    return conv_buf, zba_buf


def vision_qkv_rope_packed(acc, bias, cos2, sin2, heads=16, dim=64):
    """Apply vision RoPE and store packed ``[3, rows, heads, dim]`` BF16."""
    if not (heads == 16 and dim == 64 and _flat(acc) and acc.dtype == torch.float32
            and acc.dim() == 2 and acc.shape[1] == 3 * heads * dim
            and _flat(bias) and bias.dtype == torch.bfloat16
            and bias.numel() == acc.shape[1]
            and _flat(cos2) and cos2.dtype == torch.float32
            and tuple(cos2.shape) == (acc.shape[0], dim)
            and _flat(sin2) and sin2.dtype == torch.float32
            and tuple(sin2.shape) == (acc.shape[0], dim)
            and acc.shape[0] % 2 == 0 and acc.shape[0] > 0):
        return None
    rows = acc.shape[0]
    out = acc.new_empty((3, rows, heads, dim), dtype=torch.bfloat16)
    if not _launch("vision_qkv_rope_packed", (out, acc, bias, cos2, sin2), (rows,)):
        return None
    return out
