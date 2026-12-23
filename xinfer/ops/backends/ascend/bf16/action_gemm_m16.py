"""Small-M (M=16) action projections in the in-tree Ascend native library.

Launches resolve the current stream per call; packed gate/up weights are
derived once per weight tensor before NPU graph capture.
"""

import ctypes
from threading import Lock

import torch

from xinfer.ops.backends.ascend import _native

_ENTRIES = {}
_LOCK = Lock()


def _entry(name):
    with _LOCK:
        pair = _ENTRIES.get(name)
        if pair is None:
            lib = _native.core_library()
            call = getattr(lib, f"xinfer_aot_{name}_call")
            call.restype = ctypes.c_int32
            call.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_void_p]
            err = getattr(lib, f"xinfer_aot_{name}_get_last_error")
            err.restype = ctypes.c_char_p
            pair = (call, err)
            _ENTRIES[name] = pair
    return pair


def _launch(name, tensors):
    if _native.launch_kernel(name, tensors):
        return
    call, err = _entry(name)
    stream = torch.npu.current_stream(tensors[0].device).npu_stream
    status = call(*[ctypes.c_void_p(t.data_ptr()) for t in tensors], ctypes.c_void_p(stream))
    if status:
        raise RuntimeError(f"action-gemm-m16 {name}: " + (err() or b"?").decode("utf-8", "replace"))


def down(x, weight):
    """``[16, 2048] x [1024, 2048] -> BF16 [16, 1024]``."""
    out = x.new_empty((16, 1024), dtype=torch.bfloat16)
    _launch("action_gemm_m16_down", (x, weight, out))
    return out


def o_proj_row(x, weight):
    """``[16, 2048]`` token-major attention output ``x [1024, 2048] -> BF16 [16, 1024]``."""
    return down(x, weight)


def gateup(x, weight):
    """``[16, 1024] x [4096, 1024] -> silu(g) * u`` BF16 ``[16, 2048]`` with one-time prepack."""
    def pack():
        half = weight.shape[0] // 2
        interleaved = weight.new_empty(weight.shape)
        interleaved[0::2] = weight[:half]
        interleaved[1::2] = weight[half:]
        return interleaved.contiguous()

    packed = _native.derived("action-gemm-m16 gateup", weight, pack)
    out = x.new_empty((16, 2048), dtype=torch.bfloat16)
    _launch("action_gemm_m16_gateup_glu", (x, packed, out))
    return out
