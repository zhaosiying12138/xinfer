"""Prefill SwiGLU 6144-wide FP32 accumulator finish launcher."""

import ctypes
from threading import Lock

import torch

from xinfer.ops.backends.ascend import _native

_LOCK = Lock()
_ENTRY = None


def _entry_pair():
    global _ENTRY
    with _LOCK:
        if _ENTRY is None:
            lib = _native.core_library()
            call = getattr(lib, "xinfer_aot_gemm_glu_fp32_finish_split_6144_call")
            call.restype = ctypes.c_int32
            call.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
            err = getattr(lib, "xinfer_aot_gemm_glu_fp32_finish_split_6144_get_last_error")
            err.restype = ctypes.c_char_p
            _ENTRY = (call, err)
    return _ENTRY


def split_6144_finish(out, accum, rows):
    """Apply ``silu(gate) * up`` and RNE BF16 round over a ``[rows, 12288]`` FP32 accumulator."""
    if _native.launch_kernel("gemm_glu_fp32_finish_split_6144", (out, accum, accum), (rows, 0)):
        return
    call, err = _entry_pair()
    stream = torch.npu.current_stream(accum.device).npu_stream
    status = call(out.data_ptr(), accum.data_ptr(), 0, rows, 0, stream)
    if status:
        raise RuntimeError("glu_epi split_6144: " + (err() or b"?").decode("utf-8", "replace"))
