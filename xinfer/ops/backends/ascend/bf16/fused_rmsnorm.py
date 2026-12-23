"""Fused RMS normalization kernels in the in-tree Ascend native library.

Covers M16/H1024 action normalization, ``[1, P, 2048]`` prefill add-RMSNorm with
direct FP32 weights, and FP32-accumulator add-RMSNorm finishes.
"""

import array
import ctypes
from threading import Lock

import torch

from xinfer.ops.backends.ascend import _native

_ENTRIES = {}
_LOCK = Lock()
_STATS_SCRATCH = {}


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


def _launch(name, tensors, scalars):
    if _native.launch_kernel(name, tensors, scalars):
        return
    call, err = _entry(name)
    stream = torch.npu.current_stream(tensors[0].device).npu_stream
    args = [ctypes.c_void_p(t.data_ptr()) for t in tensors]
    args += [ctypes.c_int64(s) for s in scalars]
    status = call(*args, ctypes.c_void_p(stream))
    if status:
        raise RuntimeError("fused-rmsnorm " + name + ": " + (err() or b"?").decode("utf-8", "replace"))


def _weight32(weight):
    """Return the contiguous FP32 row of the norm weight."""
    if weight.dtype == torch.float32:
        return weight if weight.is_contiguous() else weight.contiguous()
    return _native.derived("norm FP32 weight", weight, lambda: weight.detach().float().contiguous())


def _stats_scratch(device):
    cached = _STATS_SCRATCH.get(device)
    if cached is None:
        cached = torch.empty(16, dtype=torch.float32, device=device)
        _STATS_SCRATCH[device] = cached
    return cached


def add_rms_m16(x, residual, weight, eps):
    """``[1, 16, 1024]`` BF16 x/residual + FP32 weight -> ``(sum, normed)`` BF16."""
    w32 = _weight32(weight)
    rows, width = 16, 1024
    shape = residual.shape
    x2 = x.reshape(rows, width)
    r2 = residual.reshape(rows, width)
    sum_out = torch.empty((rows, width), dtype=torch.bfloat16, device=x.device)
    norm_out = torch.empty((rows, width), dtype=torch.bfloat16, device=x.device)
    _launch(
        "rmsnorm_m16_h1024",
        [x2, r2, sum_out, w32, norm_out, _stats_scratch(x.device)],
        [rows, _eps_bits(eps), 0, 1, 1, 0],
    )
    return sum_out.view(shape), norm_out.view(shape)


def rms_m16(x, weight, eps):
    """``[1, 16, 1024]`` BF16 plain RMSNorm -> normed BF16."""
    w32 = _weight32(weight)
    rows, width = 16, 1024
    shape = x.shape
    x2 = x.reshape(rows, width)
    sum_out = torch.empty((rows, width), dtype=torch.bfloat16, device=x.device)
    norm_out = torch.empty((rows, width), dtype=torch.bfloat16, device=x.device)
    _launch(
        "rmsnorm_m16_h1024",
        [x2, x2, sum_out, w32, norm_out, _stats_scratch(x.device)],
        [rows, _eps_bits(eps), 0, 0, 1, 0],
    )
    return norm_out.view(shape)


def add_rms_m16_f32in(acc32, residual, weight, eps):
    """FP32 ``[16, 1024]`` accumulator + BF16 residual -> ``(sum, normed)`` BF16."""
    w32 = _weight32(weight)
    rows, width = 16, 1024
    shape = residual.shape
    r2 = residual.reshape(rows, width)
    acc2 = acc32.reshape(rows, width)
    sum_out = torch.empty((rows, width), dtype=torch.bfloat16, device=acc32.device)
    norm_out = torch.empty((rows, width), dtype=torch.bfloat16, device=acc32.device)
    _launch(
        "rmsnorm_m16_h1024_fp32_input",
        [acc2, r2, sum_out, w32, norm_out, _stats_scratch(acc32.device)],
        [rows, _eps_bits(eps), 0, 1, 1, 0],
    )
    return sum_out.view(shape), norm_out.view(shape)


def add_rms_h2048w(x, residual, weight, eps):
    """``[1, P, 2048]`` BF16 prefill add-RMSNorm with direct FP32 weight."""
    w32 = _weight32(weight)
    rows, width = x.shape[1], x.shape[2]
    x2 = x.reshape(rows, width)
    r2 = residual.reshape(rows, width)
    sum_out = torch.empty((rows, width), dtype=torch.bfloat16, device=x.device)
    norm_out = torch.empty((rows, width), dtype=torch.bfloat16, device=x.device)
    _launch("rmsnorm_unified_buffer_h2048_fp32_weight", [x2, r2, sum_out, w32, norm_out], [rows, 1, _eps_bits(eps)])
    return sum_out.view(x.shape), norm_out.view(x.shape)


def gemm_add_rmsnorm(x, weight, residual, norm_weight, epsilon, projection):
    """Fused GEMM + add + RMSNorm for action M=16 sites when ``action_gemm_m16`` does not claim the shape."""
    try:
        from xinfer.ops.backends.ascend.bf16 import action_gemm_m16 as _agm  # noqa: F401
    except Exception:
        pass
    else:
        if x.ndim == 3 and tuple(x.shape) == (16, 16, 128):
            return None
        if x.ndim >= 2 and tuple(weight.shape) == (1024, 2048) and tuple(x.shape[-2:]) == (16, 2048):
            return None
    if x.ndim == 3 and x.shape[0] == 1:
        x = x[0]
    bnsd = x.ndim == 3 and tuple(x.shape) == (16, 16, 128)
    if (weight.ndim != 2 or x.device.type != "npu" or weight.device != x.device
            or x.dtype != weight.dtype or weight.dtype != torch.bfloat16):
        return None
    if bnsd:
        if tuple(weight.shape) != (1024, 2048) or not x.is_contiguous():
            return None
    elif (x.ndim != 2 or x.shape[0] != 16 or x.shape[1] != 2048
          or tuple(weight.shape) != (1024, 2048) or not x.is_contiguous()):
        return None
    if (residual.dtype != torch.bfloat16 or residual.device != x.device
            or residual.numel() != 16 * 1024 or not residual.is_contiguous()):
        return None
    with projection.accumulator(x, weight) as acc:
        if tuple(acc.shape) != (16, 1024) or acc.dtype != torch.float32:
            return None
        return add_rms_m16_f32in(acc, residual, norm_weight, epsilon)
