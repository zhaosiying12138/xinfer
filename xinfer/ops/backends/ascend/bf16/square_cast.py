"""Fused BF16-to-FP32 square pre-pass kernels for Gated DeltaNet RMS statistics."""

from __future__ import annotations

import ctypes

import torch

from xinfer.ops.backends.ascend import _native


def _entry(name, pointers, scalars):
    lib = _native.core_library()
    call = getattr(lib, f"xinfer_aot_{name}_call")
    call.restype = ctypes.c_int32
    call.argtypes = [ctypes.c_void_p] * pointers + [ctypes.c_int64] * scalars + [ctypes.c_void_p]
    err = getattr(lib, f"xinfer_aot_{name}_get_last_error")
    err.restype = ctypes.c_char_p
    return call, err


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


def qksq(x_t, tokens, two_hk, dk):
    """Compute ``f32(RNE_bf16(qk * qk))`` over the strided QK window of ``x_t``."""
    width = x_t.shape[-1]
    qcols = two_hk * dk
    if not (
        x_t.dtype == torch.bfloat16 and x_t.is_contiguous() and x_t.dim() == 3
        and x_t.shape[0] == 1 and x_t.shape[1] == tokens and qcols < width
        and tokens * width < 2**31 and tokens * qcols < 2**31
        and qcols % 64 == 0 and x_t.device.type == "npu"
    ):
        return None
    sq = torch.empty(tokens * qcols, dtype=torch.float32, device=x_t.device)
    if not _launch("qksq_c6144", (sq, x_t.view(-1)), (tokens,)):
        return None
    return sq.view(1, tokens, two_hk, dk)


def rawsq(out, tokens, hv, dv):
    """Compute ``RNE_f32(float32(raw) ** 2)`` over ``out.view(-1, dv)``."""
    total = tokens * hv
    if not (
        out.dtype == torch.bfloat16 and out.is_contiguous()
        and total * dv == out.numel() and total * dv < 2**31
        and dv % 64 == 0 and out.device.type == "npu"
        and total % 32 == 0
    ):
        return None
    sq = torch.empty(total * dv, dtype=torch.float32, device=out.device)
    if not _launch("rawsq_r128", (sq, out.view(-1)), (total,)):
        return None
    return sq.view(total, dv)
