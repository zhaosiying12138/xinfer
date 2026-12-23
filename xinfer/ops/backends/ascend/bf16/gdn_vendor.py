"""Fused Gated DeltaNet beta and decay-gate pre-activation preparation."""

from __future__ import annotations

import ctypes

import torch
import torch.nn.functional as F

from xinfer.ops.backends.ascend import _native


def _launch(name, tensors, scalars):
    if _native.launch_kernel(name, tensors, scalars):
        return True
    try:
        lib = _native.core_library()
        call = getattr(lib, f"xinfer_aot_{name}_call")
        call.restype = ctypes.c_int32
        call.argtypes = [ctypes.c_void_p] * len(tensors) + [ctypes.c_int64] * len(scalars) + [ctypes.c_void_p]
        err = getattr(lib, f"xinfer_aot_{name}_get_last_error")
        err.restype = ctypes.c_char_p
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


def gdrprep(zba, A_log, dt_bias, tokens, hv, dv, dtype):
    """Return ``(beta [T, hv] bf16, g [T, hv] fp32)`` or ``None`` to fall back."""
    if hv != 16 or dv != 128 or dtype != torch.bfloat16:
        return None
    premul = _native.derived("gdrprep_exp", A_log, lambda: -(A_log.float().exp()))
    if dt_bias.dtype == torch.float32:
        dtf = dt_bias.contiguous()
    else:
        dtf = _native.derived("gdrprep_dt", dt_bias, lambda: dt_bias.float().contiguous())
    beta = torch.empty(tokens, hv, dtype=torch.bfloat16, device=zba.device)
    gpre = torch.empty(tokens, hv, dtype=torch.float32, device=zba.device)
    if not _launch("gdrprep_bf16", [zba, dtf, beta, gpre], [tokens]):
        return None
    return beta, premul * F.softplus(gpre)
