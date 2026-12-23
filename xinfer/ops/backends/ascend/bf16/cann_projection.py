"""Internal Ascend ACLNN Mm projection with the FP32 epilogue boundary."""

from __future__ import annotations

from contextlib import contextmanager
from threading import Lock

import torch
import torch.nn.functional as F
from xinfer.ops.backends.ascend import _native
from xinfer.ops.backends.ascend.core import CORE, _has_glu_finish
from xinfer.ops.backends.ascend.bf16.rmsnorm import add_rmsnorm as _add_rmsnorm

try:
    from xinfer.ops.backends.ascend.bf16 import action_gemm_m16
except Exception:  # pragma: no cover - optional mount
    action_gemm_m16 = None
try:
    from xinfer.ops.backends.ascend.bf16 import glu_epi
except Exception:  # pragma: no cover - optional mount
    glu_epi = None
try:
    from xinfer.ops.backends.ascend.bf16 import finishbf16
except Exception:  # pragma: no cover - optional mount
    finishbf16 = None
try:
    from xinfer.ops.backends.ascend.src.gemm.jit_projections import (
        TILELANG_JIT_AVAILABLE,
        accumulator_route,
        silu_mul_route,
    )
except Exception:  # pragma: no cover - optional mount
    TILELANG_JIT_AVAILABLE = False
    accumulator_route = silu_mul_route = None

_ACTIVATIONS = {
    "silu": F.silu,
    "gelu": F.gelu,
    "gelu_tanh": lambda value: F.gelu(value, approximate="tanh"),
}
_FLOAT_DTYPES = (torch.bfloat16, torch.float32)
_MAX_I32 = 2**31 - 1
_PLAIN_GEMM_SHAPES = {(2048, 2048), (2048, 5120), (1024, 1536), (1024, 4096), (2048, 1024)}
_TILED_BIAS_ROUTES = None


def _bias_fp32(bias):
    if bias.dtype == torch.float32:
        return bias
    return _native.derived("projection FP32 bias", bias, bias.float)


def _tiled_bias_routes(m, n):
    """Whether the native bias epilogue supports this row tile and width."""
    global _TILED_BIAS_ROUTES
    if _TILED_BIAS_ROUTES is None:
        try:
            from xinfer.ops.backends.ascend.bf16 import tiled_bias_epilogue

            _TILED_BIAS_ROUTES = tiled_bias_epilogue.routes
        except Exception:  # noqa: BLE001 - fall back to Torch chain when absent
            def _no_tiled_bias(rows, cols):
                return False

            _TILED_BIAS_ROUTES = _no_tiled_bias
    return _TILED_BIAS_ROUTES(m, n)


def _geometry(x, weight):
    if (
        x.ndim != 2
        or weight.ndim != 2
        or x.shape[1] != weight.shape[1]
        or x.device.type != "npu"
        or weight.device != x.device
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
    ):
        raise ValueError("CANN projection requires BF16 [M,K]/[N,K] on the same NPU")
    m, k = x.shape
    n = weight.shape[0]
    if not all(0 < dim <= _MAX_I32 for dim in (m, n, k)):
        raise ValueError("CANN projection dimensions must be positive int32")
    return m, n, k


def _check_tensor(tensor, name, device, shape, dtypes):
    if tensor is None or tensor.device != device or tensor.shape != shape or tensor.dtype not in dtypes:
        raise ValueError(f"{name} must have shape {shape}, dtype in {dtypes}, and device {device}")


def _finish(y, bias, activation, residual, residual_gate, row_class, row_scale):
    # Fuse both FP32 additions for a 1024-wide bias/residual finish and round once to BF16.
    if (
        bias is not None
        and residual is not None
        and activation is None
        and residual_gate is None
        and row_class is None
        and row_scale is None
        and y.dtype == torch.float32
        and y.dim() == 2
        and y.shape[1] == 1024
    ):
        from xinfer.ops.backends.ascend.bf16 import fp32_accumulator_epilogue

        fused = fp32_accumulator_epilogue.finish_bias_res(
            y, bias, residual, y.new_empty(tuple(y.shape), dtype=torch.bfloat16)
        )
        if fused is not None:
            return fused
    if (bias is not None and activation is None
            and residual is None and residual_gate is None and row_scale is None
            and y.is_contiguous()):
        out = torch.empty(y.shape, dtype=torch.bfloat16, device=y.device)
        torch.add(y, _bias_fp32(bias), out=out)
        return out
    if bias is not None:
        y = y + _bias_fp32(bias)
    if row_scale is not None:
        y = y * row_scale[:, None]
    if activation is not None:
        y = _ACTIVATIONS[activation](y)
    if residual is None:
        return y.to(torch.bfloat16)
    if residual_gate is not None:
        # Only the gated branch rounds here. The residual add rounds again.
        y = (y * residual_gate.index_select(0, row_class).float()).to(torch.bfloat16)
        if residual.dtype == torch.bfloat16:
            return residual + y
        y = y.float()
    return (residual.float() + y).to(torch.bfloat16)


class CannProjection:
    """BF16-input, FP32-output ACLNN Mm and the Wall-style BF16 epilogue.

    The provider owns temporary FP32 output and workspace per stream and
    shape. Warm up each on its actual stream before capture, and keep this
    instance alive until its graphs and pending work are retired. Returned
    BF16 tensors do not alias the provider's buffers.
    """

    def __init__(self):
        self._query = getattr(CORE, "cann_mm_fp32_workspace_size", None)
        self._launch = getattr(CORE, "cann_mm_fp32", None)
        if not (callable(self._query) and callable(self._launch)):
            from xinfer.ops.backends.ascend import _cann_primitives

            pair = _cann_primitives.mm_pair()
            if pair is None:
                raise AttributeError(
                    "the unified core library has neither the cann_mm pair "
                    "nor the in-library ACLNN Mm core"
                )
            self._query, self._launch = pair
        self._glu_split_fp32_finish = getattr(CORE, "gemm_epilogue_glu", None)
        self._glu_fp32_deferred = getattr(CORE, "gemm_glu_fp32_npu", None)
        self._vision_rope_finish = getattr(CORE, "gemm_qkv_vision_rope_finish", None)
        self._buffers = {}
        self._lock = Lock()

    def _stable_contiguous(self, weight):
        if weight.is_contiguous():
            return weight
        return _native.derived("cann_contiguous", weight, weight.contiguous)

    @contextmanager
    def _project(self, x, weight, shape):
        m, n, k = shape
        device = x.device
        x = x.contiguous()
        weight = self._stable_contiguous(weight)
        stream = torch.npu.current_stream(device).npu_stream
        key = (device, stream, m, n, k)
        with self._lock:
            if key not in self._buffers:
                if torch.npu.is_current_stream_capturing():
                    raise RuntimeError("warm up CANN projection on this stream and shape before graph capture")
                output = torch.empty((m, n), dtype=torch.float32, device=device)
                size = self._query(output, x, weight, 0)
                workspace = torch.empty(size, dtype=torch.uint8, device=device)
                self._buffers[key] = output, workspace
            output, workspace = self._buffers[key]
            self._launch(output, workspace, x, weight, 0)
            yield output

    def accumulator(self, x, weight):
        """Borrow FP32 ``[M, N]`` inside a context, scheduling every consumer before exit."""
        if (TILELANG_JIT_AVAILABLE and accumulator_route is not None
                and x.ndim == 2 and weight.ndim == 2
                and tuple(x.shape) == (768, 2048)
                and tuple(weight.shape) == (2560, 2048)
                and x.dtype == weight.dtype == torch.bfloat16
                and x.is_contiguous() and weight.is_contiguous()
                and x.device.type == "npu" and weight.device == x.device):
            return accumulator_route(x, weight, "prefqkv")
        return self._project(x, weight, _geometry(x, weight))

    def gemm_add_rms_norm(self, x, weight, residual, norm_weight, epsilon):
        """Bias-free projection followed by add-RMSNorm on the FP32 accumulator."""
        with self._project(x, weight, _geometry(x, weight)) as y:
            if y.shape != residual.shape:
                if y.numel() != residual.numel():
                    raise ValueError(
                        "gemm_add_rms_norm projection ["
                        + "x".join(str(d) for d in y.shape)
                        + "] does not match residual ["
                        + "x".join(str(d) for d in residual.shape) + "]")
                y = y.reshape(residual.shape)
            return _add_rmsnorm(residual, y, norm_weight, epsilon, inference=True)

    def fp32_input_norm_available(self):
        """Whether the core library contains the FP32-input RMSNorm kernel."""
        lib = _native.core_library()
        return (lib is not None
                and _native.has_symbol(lib, "xinfer_aot_rms_consistent_generic_h1024_f32in_call"))

    def _glu_deferred_workspace(self, x, weight, shape):
        """Per-stream uint8 workspace for the ``gemm_glu_fp32_npu`` entry."""
        m, n2, k = shape
        device = x.device
        stream = torch.npu.current_stream(device).npu_stream
        key = (device, stream, m, n2, k, "glu-deferred")
        with self._lock:
            ws = self._buffers.get(key)
            if ws is None:
                if torch.npu.is_current_stream_capturing():
                    raise RuntimeError(
                        "warm up the deferred GLU projection on this stream and shape before graph capture"
                    )
                size = int(
                    CORE.gemm_generic_npu_workspace_size_for_dtype(m, n2, k, False, 2)
                )
                ws = torch.empty(size, dtype=torch.uint8, device=device)
                self._buffers[key] = ws
            return ws

    def gemm_epilogue(
        self,
        x,
        weight,
        bias=None,
        *,
        activation=None,
        residual=None,
        residual_gate=None,
        row_class=None,
        row_scale=None,
    ):
        """Project ``[M, K]`` by ``[N, K]`` weights, apply the FP32 epilogue, and return BF16."""
        shape = _geometry(x, weight)
        m, n, k = shape
        trivial = (
            bias is None and activation is None and residual is None
            and residual_gate is None and row_class is None and row_scale is None
        )
        # Round only the complete product. BF16 split-K partials can lose cancelling terms.
        if trivial and ((m, n, k) == (2112, 1280, 3456) or (n, k) == (2048, 11008)):
            return torch.mm(x, weight.t())
        weight = self._stable_contiguous(weight)
        if trivial and x.is_contiguous():
            if (m, n, k) == (16, 1024, 2048):
                if action_gemm_m16 is not None:
                    return action_gemm_m16.down(x, weight)
                return torch.matmul(x, weight.t())
            if 1 <= m <= 8192 and (k, n) in _PLAIN_GEMM_SHAPES:
                return torch.matmul(x, weight.t())
        if activation is not None and activation not in _ACTIVATIONS:
            raise ValueError("activation must be None, silu, gelu, or gelu_tanh")
        device = x.device
        if bias is not None:
            _check_tensor(bias, "bias", device, (n,), _FLOAT_DTYPES)
        if row_scale is not None:
            _check_tensor(row_scale, "row_scale", device, (m,), (torch.float32,))
        if residual is not None:
            _check_tensor(residual, "residual", device, (m, n), _FLOAT_DTYPES)
        if residual_gate is not None:
            if residual is None or row_class is None or residual_gate.ndim != 2 or not residual_gate.shape[0]:
                raise ValueError("residual_gate needs a nonempty [R,N] table, residual, and row_class")
            _check_tensor(residual_gate, "residual_gate", device, (residual_gate.shape[0], n), _FLOAT_DTYPES)
            _check_tensor(row_class, "row_class", device, (m,), (torch.int32, torch.int64))
        elif row_class is not None:
            raise ValueError("row_class requires residual_gate")

        if (
            bias is not None
            and activation is None
            and residual is None
            and residual_gate is None
            and row_class is None
            and row_scale is None
            and bias.dtype == torch.bfloat16
            and bias.is_contiguous()
            and _tiled_bias_routes(m, n)
        ):
            from xinfer.ops.backends.ascend.bf16 import tiled_bias_epilogue as _ub5

            with self._project(x, weight, shape) as output:
                out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
                _ub5.finish(out, output, bias, m, n)
                return out

        with self._project(x, weight, shape) as output:
            return _finish(output, bias, activation, residual, residual_gate, row_class, row_scale)

    def gemm_glu_epilogue(self, x, weight, *, bias=None, modulation=None, row_class=None, eps=1e-6):
        """Apply SiLU to the FP32 gate, multiply by the FP32 up projection and round once."""
        if modulation is not None or row_class is not None:
            raise ValueError("CANN GLU projection requires unmodulated input")
        shape = _geometry(x, weight)
        _, n2, _ = shape
        if n2 % 2:
            raise ValueError("CANN GLU projection requires [gate | up] weights with even row count")
        if bias is not None:
            _check_tensor(bias, "bias", x.device, (n2,), _FLOAT_DTYPES)
        n = n2 // 2
        if (TILELANG_JIT_AVAILABLE and silu_mul_route is not None
                and bias is not None and n2 == 6912 and shape[0] == 2112
                and bias.dtype == torch.bfloat16 and bias.is_contiguous()
                and x.dtype == weight.dtype == torch.bfloat16
                and x.is_contiguous() and weight.is_contiguous()
                and x.device.type == "npu" and weight.device == x.device):
            return silu_mul_route(torch.addmm(bias, x, weight.t()))
        if (bias is not None and n2 == 6912 and bias.dtype == torch.bfloat16
                and bias.is_contiguous() and callable(self._glu_fp32_deferred)):
            out = x.new_empty((shape[0], n), dtype=torch.bfloat16)
            ws = self._glu_deferred_workspace(x, weight, shape)
            self._glu_fp32_deferred(out, ws, x, weight, bias, False, False)
            return out
        if (action_gemm_m16 is not None
                and bias is None
                and x.ndim == 2 and weight.ndim == 2
                and tuple(x.shape) == (16, 1024)
                and tuple(weight.shape) == (4096, 1024)
                and x.dtype == weight.dtype == torch.bfloat16
                and x.is_contiguous() and weight.is_contiguous()
                and x.device.type == "npu" and weight.device == x.device):
            return action_gemm_m16.gateup(x, weight)
        if (
            finishbf16 is not None
            and bias is None and n2 == 12288
            and x.ndim == 2 and weight.ndim == 2
            and x.dtype == weight.dtype == torch.bfloat16
            and x.device.type == "npu" and weight.device == x.device
            and x.is_contiguous() and weight.is_contiguous()
            and tuple(weight.shape) == (12288, 2048)
        ):
            return finishbf16.glu_split_bf16(x, weight)
        with self._project(x, weight, shape) as output:
            if bias is None and n2 == 4096 and callable(self._glu_split_fp32_finish) and _has_glu_finish(n):
                out = x.new_empty((shape[0], n), dtype=torch.bfloat16)
                self._glu_split_fp32_finish(out, output, 0, n)
                return out
            if (bias is not None and n2 == 6912 and bias.dtype == torch.bfloat16
                    and bias.is_contiguous() and callable(self._glu_split_fp32_finish) and _has_glu_finish(n)):
                output += bias.float()
                out = x.new_empty((shape[0], n), dtype=torch.bfloat16)
                self._glu_split_fp32_finish(out, output, 0, n)
                return out
            if bias is None and n2 == 22016 and callable(self._glu_split_fp32_finish) and _has_glu_finish(n):
                out = x.new_empty((shape[0], n), dtype=torch.bfloat16)
                self._glu_split_fp32_finish(out, output, 0, n)
                return out
            if bias is None and n2 == 12288 and glu_epi is not None:
                out = x.new_empty((shape[0], n), dtype=torch.bfloat16)
                glu_epi.split_6144_finish(out, output, shape[0])
                return out
            y = output if bias is None else output + bias.float()
            return (F.silu(y[:, :n]) * y[:, n:]).to(torch.bfloat16)

    def qkv_rope_epilogue(self, x, weight, bias, cos, sin, num_heads, head_dim):
        """Apply FP32 half-split RoPE to Q/K and return standard-order BF16 QKV."""
        shape = _geometry(x, weight)
        m, n, _ = shape
        if num_heads < 1 or head_dim < 1 or n != 3 * num_heads * head_dim:
            raise ValueError("CANN QKV RoPE weight must have 3 * num_heads * head_dim rows")
        if bias is None:
            raise ValueError("CANN QKV RoPE requires bias")
        _check_tensor(bias, "bias", x.device, (n,), _FLOAT_DTYPES)
        if cos is None or cos.ndim != 2 or not 0 < 2 * cos.shape[1] <= head_dim:
            raise ValueError("CANN QKV RoPE requires a nonempty rotary prefix fitting each head")
        half = cos.shape[1]
        _check_tensor(cos, "cos", x.device, (m, half), (torch.float32,))
        _check_tensor(sin, "sin", x.device, (m, half), (torch.float32,))
        with self._project(x, weight, shape) as output:
            if (m == 2112 and n == 3840 and num_heads == 16 and head_dim == 80
                    and half == 40 and bias.dtype == torch.bfloat16
                    and bias.is_contiguous() and cos.is_contiguous() and sin.is_contiguous()
                    and callable(self._vision_rope_finish)):
                out = x.new_empty((m, n), dtype=torch.bfloat16)
                self._vision_rope_finish(out, output, bias, cos, sin)
                return out
            y = (output + bias.float()).view(m, 3, num_heads, head_dim)
            c, s = cos[:, None, None, :], sin[:, None, None, :]
            qk = y[:, :2]
            a, b = qk[..., :half], qk[..., half:2 * half]
            rotated = torch.cat((a * c - b * s, b * c + a * s, qk[..., 2 * half:]), dim=-1)
            return torch.cat((rotated, y[:, 2:]), dim=1).reshape(m, n).to(torch.bfloat16)
