"""Fused deterministic tree-reduction ``add_zero_centered_rms_norm`` for H=2048 prefill."""

from __future__ import annotations

import ctypes
import struct
from threading import Lock

import torch

from xinfer.ops.backends.ascend import _native

FROM_LAYER = 0
_LOCK = Lock()
_ENTRIES: dict = {}


def _entry(name, pointers, scalars):
    key = (name, pointers, scalars)
    with _LOCK:
        pair = _ENTRIES.get(key)
        if pair is None:
            lib = _native.core_library()
            call = getattr(lib, f"xinfer_aot_{name}_call")
            call.restype = ctypes.c_int32
            call.argtypes = [ctypes.c_void_p] * pointers + [ctypes.c_int64] * scalars + [ctypes.c_void_p]
            err = getattr(lib, f"xinfer_aot_{name}_get_last_error")
            err.restype = ctypes.c_char_p
            pair = (call, err)
            _ENTRIES[key] = pair
    return pair


def _launch(name, tensors, scalars):
    if _native.launch_kernel(name, tensors, scalars):
        return True
    try:
        call, err = _entry(name, len(tensors), len(scalars))
    except (AttributeError, OSError):
        return False
    stream = torch.npu.current_stream(tensors[0].device).npu_stream
    status = call(
        *[ctypes.c_void_p(t.data_ptr()) for t in tensors],
        *[ctypes.c_int64(s) for s in scalars],
        ctypes.c_void_p(stream),
    )
    if status:
        raise RuntimeError(f"{name} failed: {err().decode('utf-8', 'replace')}")
    return True


def _f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _flat(t) -> bool:
    return t is not None and t.is_contiguous() and t.device.type == "npu"


def _rows(x) -> int:
    rows = 1
    for dim in x.shape[:-1]:
        rows *= dim
    return rows


def rmsnorm_full(x, residual, weight, eps):
    """Compute ``(sum, normed)`` of ``add_zero_centered_rms_norm`` in one fused launch."""
    rows = _rows(x)
    if not (_flat(x) and x.dtype == torch.bfloat16 and x.shape[-1] == 2048
            and _flat(residual) and residual.dtype == torch.bfloat16
            and residual.shape == x.shape and residual.device == x.device
            and _flat(weight) and weight.dtype == torch.float32
            and weight.shape == (2048,) and weight.device == x.device
            and 0 < float(eps) <= torch.finfo(torch.float32).max
            and rows > 0):
        return None
    s = torch.empty_like(x)
    normed = torch.empty_like(x)
    if not _launch("rmsnorm_full_c2048", (s, normed, x, residual, weight), (_f32_bits(eps), rows)):
        return None
    return s, normed
