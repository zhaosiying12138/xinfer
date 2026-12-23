"""Gated DeltaNet TND Q/K/V packing and output-norm tail kernels."""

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


def gdrapply(x_t, rstd, tokens, hk, dk):
    """Write ``(q, k, v)`` TND packs: ``q/k = RNE(f32(x) * rstd)``, ``v = x`` copy."""
    dev = x_t.device
    q = torch.empty(tokens, hk, dk, dtype=torch.bfloat16, device=dev)
    k = torch.empty(tokens, hk, dk, dtype=torch.bfloat16, device=dev)
    v = torch.empty(tokens, hk, dk, dtype=torch.bfloat16, device=dev)
    _launch("gdrapply_bf16", (x_t, rstd, q, k, v), (tokens,))
    return q, k, v


def gdrtailmix(raw, rstd, gate, w, tokens, hv, dv):
    """Compute ``RNE(RNE_bf16(w * RNE_bf16(raw * rstd)) * gate)`` in one kernel."""
    result = torch.empty(tokens, hv * dv, dtype=torch.bfloat16, device=raw.device)
    _launch("gdrtailmix_bf16", (result, raw, rstd, gate, w), (tokens,))
    return result
