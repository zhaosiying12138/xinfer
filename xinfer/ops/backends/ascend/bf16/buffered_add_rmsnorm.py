"""Add-RMSNorm kernels with double-buffered UB stores and direct FP32 weights.

``add_rms_v1280`` serves ``[rows, 1280]`` BF16 vision/merger inputs;
``add_rms_p2048`` serves ``[1, P, 2048]`` BF16 prefill inputs.
"""

import array
import ctypes
from threading import Lock

import torch

from xinfer.ops.backends.ascend import _native

_ENTRIES = {}
_LOCK = Lock()

_KERNELS = {
    "v1280": "add_rmsnorm_h1280_double_buffer_fp32_weight",
    "p2048": "add_rmsnorm_h2048_double_buffer_fp32_weight",
}


def _entry(name):
    with _LOCK:
        pair = _ENTRIES.get(name)
        if pair is None:
            lib = _native.core_library()
            call = getattr(lib, f"xinfer_aot_{name}_call")
            call.restype = ctypes.c_int32
            err = getattr(lib, f"xinfer_aot_{name}_get_last_error")
            err.restype = ctypes.c_char_p
            pair = (call, err)
            _ENTRIES[name] = pair
    return pair


def _eps_bits(epsilon):
    return array.array("i", array.array("f", [float(epsilon)]).tobytes())[0]


def _weight32(weight):
    """Return the contiguous FP32 row of the norm weight."""
    if weight.dtype == torch.float32:
        return weight if weight.is_contiguous() else weight.contiguous()
    return _native.derived("norm FP32 weight", weight, lambda: weight.detach().float().contiguous())


def _launch(name, tensors, scalars):
    if _native.launch_kernel(name, tensors, scalars):
        return
    call, err = _entry(name)
    stream = torch.npu.current_stream(tensors[0].device).npu_stream
    args = [ctypes.c_void_p(t.data_ptr()) for t in tensors]
    args += [ctypes.c_int64(s) for s in scalars]
    status = call(*args, ctypes.c_void_p(stream))
    if status:
        raise RuntimeError(
            "buffered-add-rmsnorm " + name + ": " + (err() or b"?").decode("utf-8", "replace")
        )


def _add_rms(name, x, residual, weight, eps):
    rows, width = x.shape[0], x.shape[1]
    wt = _weight32(weight)
    sum_out = torch.empty((rows, width), dtype=torch.bfloat16, device=x.device)
    norm_out = torch.empty((rows, width), dtype=torch.bfloat16, device=x.device)
    _launch(name, [x, residual, sum_out, wt, norm_out], [rows, 1, _eps_bits(eps)])
    return sum_out, norm_out


def add_rms_v1280(x, residual, weight, eps):
    """``[rows, 1280]`` BF16 vision/merger residual add + RMSNorm -> ``(sum, normed)``."""
    return _add_rms(_KERNELS["v1280"], x, residual, weight, eps)


def add_rms_p2048(x, residual, weight, eps):
    """``[1, P, 2048]`` BF16 prefill residual add + RMSNorm -> ``(sum, normed)``."""
    sum_out, norm_out = _add_rms(_KERNELS["p2048"], x[0], residual[0], weight, eps)
    return sum_out.view(x.shape), norm_out.view(x.shape)
