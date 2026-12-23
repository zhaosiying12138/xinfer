"""Row-tiled SIMD bias-add + BF16 cast finishes from the in-tree native library."""

import ctypes
from threading import Lock

import torch

from xinfer.ops.backends.ascend import _native

_ENTRIES = {}
_LOCK = Lock()
_ROUTES = {
    1280: ("bias_add_cast_simd_rows8_c1280", 8),
    2048: ("bias_add_cast_simd_rows4_c2048", 4),
}


def supported_cols():
    return frozenset(_ROUTES)


def routes(rows, cols):
    """Return True when ``(rows, cols)`` matches a compiled SIMD bias-finish tile."""
    entry = _ROUTES.get(cols)
    if entry is None:
        return False
    _, rows_per_tile = entry
    return rows % rows_per_tile == 0 and rows * cols < 2**31


def _entry(cols):
    with _LOCK:
        pair = _ENTRIES.get(cols)
        if pair is None:
            name, _ = _ROUTES[cols]
            lib = _native.core_library()
            call = getattr(lib, f"xinfer_aot_{name}_call")
            call.restype = ctypes.c_int32
            call.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64, ctypes.c_void_p]
            err = getattr(lib, f"xinfer_aot_{name}_get_last_error")
            err.restype = ctypes.c_char_p
            pair = (call, err, name)
            _ENTRIES[cols] = pair
    return pair


def finish(out, acc, bias, rows, cols):
    """Compute ``out[r, c] = rne(acc_f32[r, c] + bias_f32[c])``."""
    if not routes(rows, cols):
        raise ValueError(f"tiled-bias-epilogue: no route for {rows}x{cols}")
    name = _ROUTES[cols][0]
    if _native.launch_kernel(name, (out, acc, bias), (rows,)):
        return
    call, err, name = _entry(cols)
    stream = torch.npu.current_stream(out.device).npu_stream
    status = call(
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_void_p(acc.data_ptr()),
        ctypes.c_void_p(bias.data_ptr()),
        ctypes.c_int64(rows),
        ctypes.c_void_p(stream),
    )
    if status:
        message = err()
        detail = message.decode("utf-8", "replace") if message else "unknown failure"
        raise RuntimeError(f"{name}: {detail}")
