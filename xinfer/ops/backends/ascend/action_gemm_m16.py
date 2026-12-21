"""Small-M action projections in the in-tree native library.

``XINFER_ASCEND_ACTION_GEMM_M16`` defaults to ``oproj,gateup,down``. Select
``oproj``, ``gateup``, ``down`` or ``qkv`` with a comma list, enable all with
``1/all/on``, or disable with ``off/0``.
Launches resolve the current stream per call. Packed weights must be
prepared before graph capture.
"""
import os
from xinfer.ops.backends.ascend import _native
import ctypes
from threading import Lock

import torch

_ENABLED = None
_LIB = None
_ENTRIES = {}
_LOCK = Lock()

_FAMILIES = ("oproj", "gateup", "down", "qkv")


def _parse():
    global _ENABLED
    raw = os.environ.get("XINFER_ASCEND_ACTION_GEMM_M16", "oproj,gateup,down").strip().lower()
    if raw in ("off", "", "0"):
        _ENABLED = frozenset()
    elif raw in ("1", "all", "on"):
        _ENABLED = frozenset(_FAMILIES)
    else:
        wanted = {t.strip() for t in raw.split(",")}
        unknown = wanted - set(_FAMILIES)
        if unknown:
            raise RuntimeError(f"XINFER_ASCEND_ACTION_GEMM_M16 unknown families: {sorted(unknown)}")
        _ENABLED = frozenset(wanted)


def enabled(family):
    if _ENABLED is None:
        _parse()
    return family in _ENABLED


def _library():
    return _native.core_library()


def _entry(name):
    with _LOCK:
        pair = _ENTRIES.get(name)
        if pair is None:
            lib = _library()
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
    status = call(
        *[ctypes.c_void_p(t.data_ptr()) for t in tensors], ctypes.c_void_p(stream)
    )
    if status:
        raise RuntimeError(
            f"action-gemm-m16 {name}: " + (err() or b"?").decode("utf-8", "replace")
        )


def o_proj(a_bnsd, weight):
    """[16,16,128] BNSD x [1024,2048] -> BF16 [16,1024] (store-round RNE)."""
    out = a_bnsd.new_empty((16, 1024), dtype=torch.bfloat16)
    _launch("action_gemm_m16_o_proj", (a_bnsd, weight, out))
    return out


def o_proj_row(x, weight):
    """[16,2048] row-major x [1024,2048] -> BF16 [16,1024].

    The o-projection and the down projection are the same GEMM (M=16, K=2048,
    N=1024, W [N,K]); this launches the released action_gemm_m16_down body, so the
    k order (h*128+d ascending) and the RNE store round are the ones the
    bitwise o_proj chain already validated. Only the A load changes: one
    contiguous 64KB DMA instead of 16 strided 4KB head copies.
    """
    out = x.new_empty((16, 1024), dtype=torch.bfloat16)
    _launch("action_gemm_m16_down", (x, weight, out))
    return out


def down(x, weight):
    """[16,2048] x [1024,2048] -> BF16 [16,1024]."""
    out = x.new_empty((16, 1024), dtype=torch.bfloat16)
    _launch("action_gemm_m16_down", (x, weight, out))
    return out


def qkv_fp32(x, weight):
    """[16,1024] x [2560,1024] -> FP32 [16,2560] (accumulator contract)."""
    out = x.new_empty((16, 2560), dtype=torch.float32)
    _launch("action_gemm_m16_qkv", (x, weight, out))
    return out


def gateup(x, weight):
    """[16,1024] x [4096,1024] -> silu(g)*u BF16 [16,2048]; one-time prepack."""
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
