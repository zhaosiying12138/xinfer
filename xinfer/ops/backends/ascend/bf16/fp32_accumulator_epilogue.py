"""Single-pass BF16 finishes over the FP32 ACLNN accumulator."""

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
        return
    call, err = _entry(name, len(tensors), len(scalars))
    stream = torch.npu.current_stream(tensors[0].device).npu_stream
    status = call(
        *[ctypes.c_void_p(t.data_ptr()) for t in tensors],
        *[ctypes.c_int64(s) for s in scalars],
        ctypes.c_void_p(stream),
    )
    if status:
        raise RuntimeError(f"{name} failed: {err().decode('utf-8', 'replace')}")


def _flat(t) -> bool:
    return t is not None and t.is_contiguous() and t.device.type == "npu"


def finish_bias_res(acc, bias, residual, out):
    """``out = rne(acc + bias + residual)`` for 1024-wide rows; ``None`` when unsupported."""
    if not (_flat(acc) and acc.dtype == torch.float32 and acc.dim() == 2
            and _flat(bias) and bias.dtype == torch.bfloat16 and bias.dim() == 1
            and _flat(residual) and residual.dtype == torch.bfloat16
            and residual.shape == acc.shape and _flat(out) and out.dtype == torch.bfloat16
            and out.shape == acc.shape and acc.shape[1] == 1024 and bias.shape[0] == 1024
            and acc.shape[0] % 4 == 0 and acc.shape[0] > 0):
        return None
    _launch("bias_residual_cast_c1024", (out, acc, bias, residual), (acc.shape[0],))
    return out


def vision_qkv_rope(acc, bias, cos2, sin2, out, heads=16, dim=64):
    """``out = rne(rope_half(acc + bias))`` over token-major vision QKV rows."""
    if not (heads == 16 and dim == 64 and _flat(acc) and acc.dtype == torch.float32
            and acc.dim() == 2 and acc.shape[1] == 3 * heads * dim
            and _flat(bias) and bias.dtype == torch.bfloat16 and bias.numel() == acc.shape[1]
            and _flat(cos2) and cos2.dtype == torch.float32
            and tuple(cos2.shape) == (acc.shape[0], dim)
            and _flat(sin2) and sin2.dtype == torch.float32
            and tuple(sin2.shape) == (acc.shape[0], dim)
            and _flat(out) and out.dtype == torch.bfloat16
            and out.numel() == acc.shape[0] * 3 * heads * dim
            and acc.shape[0] % 2 == 0 and acc.shape[0] > 0):
        return None
    _launch("vision_qkv_rope_token_major", (out, acc, bias, cos2, sin2), (acc.shape[0],))
    return out
