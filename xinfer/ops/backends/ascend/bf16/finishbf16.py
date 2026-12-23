"""Single-pass BF16 finish over ``aclnnMatmul`` BF16 stores for prefill SwiGLU."""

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


def _bf16_store(x, weight):
    w = weight if weight.is_contiguous() else weight.contiguous()
    return torch.matmul(x, w.t())


def glu_split_bf16(x, weight, half=6144):
    """``rne(silu(f32(g16)) * f32(u16))`` over the ``[M, 12288]`` BF16 store."""
    if not (_flat(x) and _flat(weight)
            and x.dtype == weight.dtype == torch.bfloat16 and x.dim() == 2
            and tuple(weight.shape) == (2 * half, 2048) and x.shape[1] == 2048
            and weight.device == x.device and x.shape[0] > 0):
        return None
    rows = x.shape[0]
    acc16 = _bf16_store(x, weight)
    out = x.new_empty((rows, half), dtype=torch.bfloat16)
    _launch("glu_split_bf16_c6144", (out, acc16), (rows,))
    return out
