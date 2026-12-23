"""Causal depthwise 4-tap convolution through the in-tree ``dconv4_c6144`` launcher."""

from __future__ import annotations

import ctypes
import threading

import torch

from xinfer.ops.backends.ascend import _native

CHANNELS = 6144

_LOCK = threading.Lock()
_LIB = None
_ENTRY = None
_PAD = {}


def _library():
    global _LIB, _ENTRY
    if _LIB is not None:
        return _ENTRY
    with _LOCK:
        if _LIB is None:
            _LIB = _native.core_library()
            call = _LIB.xinfer_aot_dconv4_c6144_call
            call.restype = ctypes.c_int32
            call.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 2 + [ctypes.c_void_p]
            err = _LIB.xinfer_aot_dconv4_c6144_get_last_error
            err.restype = ctypes.c_char_p
            _ENTRY = (call, err)
    return _ENTRY


def _pad(device, dtype):
    key = (str(device), dtype)
    got = _PAD.get(key)
    if got is None or got.device != device:
        got = torch.zeros((3, CHANNELS), dtype=dtype, device=device)
        _PAD[key] = got
    return got


def _weight_rows(conv_weight):
    """Cache a tap-major copy for each version of the depthwise filters."""
    def pack():
        return conv_weight.detach().t().contiguous()

    # Inference tensors have no version counter to detect in-place updates.
    return pack() if conv_weight.is_inference() else _native.derived("conv_gemm_taps", conv_weight, pack)


def _envelope(qkv, conv_weight):
    return (
        qkv.ndim == 3
        and qkv.shape[0] == 1
        and qkv.dtype == torch.bfloat16
        and qkv.shape[2] == CHANNELS
        and qkv.stride(-1) == 1
        and qkv.stride(1) % 8 == 0
        and qkv.stride(1) >= CHANNELS
        and conv_weight.dtype == torch.bfloat16
        and conv_weight.shape == (CHANNELS, 4)
        and conv_weight.is_contiguous()
        and conv_weight.device == qkv.device
        and qkv.data_ptr() % 16 == 0
        and 1 <= qkv.shape[1] <= (1 << 26)
    )


def conv_mixed_tokenmajor(qkv, conv_weight):
    """Compute token-major ``[1, T, C]`` BF16 causal depthwise convolution (pre-SiLU), or return ``None``."""
    if not _envelope(qkv, conv_weight):
        return None
    tokens = qkv.shape[1]
    w = _weight_rows(conv_weight)
    pad = _pad(qkv.device, qkv.dtype)
    out = qkv.new_empty((1, tokens, CHANNELS))
    try:
        pair = _library()
    except (AttributeError, OSError):
        return None
    if pair is None:
        return None
    call, error = pair
    stream = torch.npu.current_stream(qkv.device).npu_stream
    if _native.launch_kernel("dconv4_c6144", (out, qkv, w, pad), (tokens, qkv.stride(1))):
        return out
    status = call(
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_void_p(qkv.data_ptr()),
        ctypes.c_void_p(w.data_ptr()),
        ctypes.c_void_p(pad.data_ptr()),
        ctypes.c_int64(tokens),
        ctypes.c_int64(qkv.stride(1)),
        ctypes.c_void_p(stream),
    )
    if status:
        message = error()
        detail = message.decode("utf-8", "replace") if message else f"status {status}"
        raise RuntimeError(f"dconv4_c6144 failed: {detail}")
    return out
