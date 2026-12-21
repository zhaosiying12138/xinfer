"""Fused GEMM and projection operators on Ascend.

| Operator | Implementation |
|---|---|
| ``gemm_epilogue``, ``gemm_glu_epilogue`` | Projection with fused epilogues, including action modulation |
| ``gemm_split``, ``qkv_rope_split`` | Split output layouts from ``_projection_layout`` |
| ``qkv_rope_epilogue``, ``qkv_rope_kvcache`` | QKV projection with rotary embedding and optional cache write |
| ``qkv_norm_split``, ``qkv_norm_rope_kvcache`` | WALL-OSS-1.0-Nano QK norm and split/cache outputs |
| ``gemm_add_rms_norm`` | ``gemm_epilogue`` followed by ``add_rms_norm`` |
| ``mlp_add_rms_norm`` | ``gemm_glu_epilogue`` followed by ``gemm_add_rms_norm`` |

The in-tree CANN adapters handle supported projections in eager execution and graph capture.
Stream-K reductions may differ at rounding level across runs.
"""

import os

import torch

from xinfer.ops.backends.ascend import _native
from xinfer.ops.backends.ascend._support import PLATFORMS, PRIORITY, VERSION, bridge, canonical, partial, xc
from xinfer.ops.backends.ascend.norm import add_rms_norm, norm_library
from xinfer.ops.reference import gemm as reference
from xinfer.ops.registry import register


def _projection():
    module = bridge("cann_projection")
    factory = getattr(module, "CannProjection", None)
    try:
        return factory() if callable(factory) else None
    except getattr(xc, "MissingBackendError", ()):
        return None  # the constructor binds exports missing from builds without the CANN bridge


def _action(projection):
    if not callable(getattr(projection, "accumulator", None)):
        return None
    factory = getattr(bridge("cann_action"), "CannAction", None)
    if not callable(factory):
        return None
    # The action-precision run knob (the retired backend flag, renamed with
    # the XINFER_ prefix like its siblings): bf16-round is the single-RNE form
    # the 20.62 stack ran; bf16-split2 (the default) splits the normalized
    # activation into high/low BF16 halves for a compensated accumulator.
    precision = os.environ.get("XINFER_ASCEND_ACTION_PRECISION", "bf16-round")
    return factory(projection.accumulator, precision=precision)


canonical_gemm = canonical("gemm_epilogue", reference.gemm_epilogue)
canonical_glu = canonical("gemm_glu_epilogue", reference.gemm_glu_epilogue)
canonical_qkv = canonical("qkv_rope_epilogue", reference.qkv_rope_epilogue)
canonical_cache = canonical("qkv_rope_kvcache", reference.qkv_rope_kvcache)
cann_projection = (_projection() if any(function is None for function in
                                       (canonical_gemm, canonical_glu, canonical_qkv, canonical_cache)) else None)
cann_action = _action(cann_projection) if canonical_glu is None or canonical_cache is None else None
native_gemm = canonical_gemm or getattr(cann_projection, "gemm_epilogue", None)
cann_glu = getattr(cann_projection, "gemm_glu_epilogue", None)
native_qkv = canonical_qkv or getattr(cann_projection, "qkv_rope_epilogue", None)
native_cache = canonical_cache or getattr(cann_action, "qkv_rope_kvcache", None)
# The WALL-OSS-1.0-Nano action QKV takes the CANN action bridge first as well: its 2b-qkv tail-fused kernel (one
# AOT launch for the per-head RMS norm, the (1 + w) factors, the 64-dim partial rotary, the head-major
# K/V append and the packed [Q | gate] return) and its memoized torch chain for other shapes are the
# lineage's fast paths - the raw [N, K] weight the unified projection entry would take runs its generic
# route there. The unified entry stays the fallback for builds without the bridge.
native_2b_cache = getattr(cann_action, "qkv_norm_rope_kvcache", None)


@register("gemm_epilogue", backend="ascend", priority=PRIORITY, platforms=PLATFORMS,
          requires=xc if callable(native_gemm) else None,
          version=VERSION)
@partial(reference.gemm_epilogue)
def gemm_epilogue(x, weight, bias=None, *, activation=None, residual=None, residual_gate=None,
                  row_class=None, row_scale=None):
    return native_gemm(x, weight, bias, activation=activation, residual=residual, residual_gate=residual_gate,
                       row_class=row_class, row_scale=row_scale)


def _glu_supported(x, weight, *, bias=None, modulation=None, row_class=None, eps=1e-6):
    return canonical_glu is not None or modulation is None or callable(getattr(cann_action, "gemm_glu_epilogue", None))


@register("gemm_glu_epilogue", backend="ascend", priority=PRIORITY, platforms=PLATFORMS,
          requires=xc if canonical_glu is not None or callable(cann_glu) else None,
          version=VERSION)
@partial(reference.gemm_glu_epilogue, check=_glu_supported)
def gemm_glu_epilogue(x, weight, *, bias=None, modulation=None, row_class=None, eps=1e-6):
    if canonical_glu is not None:
        return canonical_glu(x, weight, bias=bias, modulation=modulation, row_class=row_class, eps=eps)
    if modulation is None:
        return cann_glu(x, weight, bias=bias, row_class=row_class, eps=eps)
    return cann_action.gemm_glu_epilogue(x, weight, bias=bias, modulation=modulation,
                                        row_class=row_class, eps=eps)


@register("gemm_add_rms_norm", backend="ascend", priority=PRIORITY, platforms=PLATFORMS,
          requires=xc if callable(native_gemm) else None, version=VERSION)
def gemm_add_rms_norm(x, projection, residual, weight, eps, bias=None):
    if cann_projection is not None:
        projection = cann_projection._stable_contiguous(projection)
    normalize = add_rms_norm if norm_library is not None else reference.add_rms_norm
    return normalize(gemm_epilogue(x, projection, bias).view(residual.shape), residual, weight, eps)


@register("mlp_add_rms_norm", backend="ascend", priority=PRIORITY, platforms=PLATFORMS,
          requires=xc if (callable(native_gemm) and norm_library is not None
                          and (canonical_glu is not None or callable(cann_glu))) else None, version=VERSION)
def mlp_add_rms_norm(x, gate_up, down, residual, weight, eps):
    return gemm_add_rms_norm(gemm_glu_epilogue(x, gate_up), down, residual, weight, eps)


@partial(reference.qkv_rope_epilogue)
def _qkv_rope_packed(x, weight, bias, cos, sin, num_heads, head_dim, *, qk_order):
    return native_qkv(x, weight, bias, cos, sin, num_heads, head_dim)  # the standard order serves "any" too


@register("qkv_rope_epilogue", backend="ascend", priority=PRIORITY, platforms=PLATFORMS,
          requires=xc if callable(native_qkv) else None,
          version=VERSION)
def qkv_rope_epilogue(x, weight, bias, cos, sin, num_heads, head_dim, *, qk_order="standard"):
    return _qkv_rope_packed(x, weight, bias, cos, sin, num_heads, head_dim, qk_order=qk_order)


def _qkv_rope_split_fallback(x, weight, bias, cos, sin, num_heads, head_dim, *, qk_order="standard"):
    out = _qkv_rope_packed(x, weight, bias, cos, sin, num_heads, head_dim, qk_order=qk_order)
    from xinfer.ops.backends.ascend.layout_reuse import enabled

    if enabled("contiguous_qkv"):
        return out.view(x.shape[0], 3, num_heads, head_dim).permute(1, 0, 2, 3).contiguous().unbind(0)
    return out.view(x.shape[0], 3, num_heads, head_dim).unbind(1)


@register("qkv_rope_split", backend="ascend", priority=PRIORITY, platforms=PLATFORMS,
          requires=xc if callable(native_qkv) else None, version=VERSION)
@partial(_qkv_rope_split_fallback)
def qkv_rope_split(x, weight, bias, cos, sin, num_heads, head_dim, *, qk_order="standard"):
    from xinfer.ops.backends.ascend import _projection_layout

    split = _projection_layout.qkv_rope_split(x, weight, bias, cos, sin, num_heads, head_dim, cann_projection)
    if split is not None:
        return split
    return _qkv_rope_split_fallback(x, weight, bias, cos, sin, num_heads, head_dim, qk_order=qk_order)


def _gemm_split_fallback(x, weight, split_size, *, row_scale=None):
    out = gemm_epilogue(x, weight, row_scale=row_scale)
    return out[:, :split_size], out[:, split_size:]


@register("gemm_split", backend="ascend", priority=PRIORITY, platforms=PLATFORMS,
          requires=xc if callable(native_gemm) else None, version=VERSION)
@partial(_gemm_split_fallback)
def gemm_split(x, weight, split_size, *, row_scale=None):
    from xinfer.ops.backends.ascend import _projection_layout

    split = _projection_layout.gemm_split(x, weight, split_size, row_scale, cann_projection)
    if split is not None:
        return split
    return _gemm_split_fallback(x, weight, split_size, row_scale=row_scale)


_fused_projection = getattr(xc, "qkv_proj_rope", None) if xc is not None else None
_qk_norm = getattr(xc, "QkNorm", None) if xc is not None else None


@register("qkv_rope_kvcache", backend="ascend", priority=PRIORITY, platforms=PLATFORMS,
          requires=xc if callable(_fused_projection) or callable(native_cache) else None,
          version=VERSION, deterministic=False)
@partial(reference.qkv_rope_kvcache)
def qkv_rope_kvcache(x, weight, bias, cos, sin, k_cache, v_cache, start, num_heads, num_kv_heads, head_dim):
    if callable(native_cache):
        return native_cache(x, weight, bias, cos, sin, k_cache, v_cache, start, num_heads, num_kv_heads, head_dim)
    return _fused_projection(x.contiguous(), weight, bias, cos=cos, sin=sin, rotary_dim=2 * cos.shape[-1],
                             num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
                             kv_cache=(k_cache, v_cache, int(start)), backend="auto")


try:
    from xinfer.ops.backends.ascend.cann_action import _qkv_2b_cache_finish_pair as _qkv_2b_pair
except Exception:  # builds without the package's CANN bridge module
    _qkv_2b_pair = None

_qkv_2b_tail = None      # (call, get_error) of the fused WALL-OSS-1.0-Nano QKV tail, or False
_qkv_2b_tables = {}      # device -> (ones [2048, 32], zeros [2048, 32]) FP32 identity rotation
_qkv_2b_factors = {}     # (weight ptr, shape, dtype) -> (source, 1 + weight FP32)
_qkv_2b_warmed = False


def _qkv_2b_tail_pair():
    global _qkv_2b_tail
    if _qkv_2b_tail is None:
        _qkv_2b_tail = (_qkv_2b_pair() or False) if callable(_qkv_2b_pair) else False
    return _qkv_2b_tail or None


def _qkv_2b_factor(weight):
    entry = _qkv_2b_factors.get((weight.data_ptr(), tuple(weight.shape), weight.dtype))
    if entry is None:
        factor = 1 + weight.float()
        _qkv_2b_factors[(weight.data_ptr(), tuple(weight.shape), weight.dtype)] = (weight, factor)
        return factor
    return entry[1]


def _qkv_2b_identity_tables(device):
    pair = _qkv_2b_tables.get(device)
    if pair is None:
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("warm up the fused 2B QKV split on this stream before graph capture")
        pair = (torch.ones(2048, 32, dtype=torch.float32, device=device),
                torch.zeros(2048, 32, dtype=torch.float32, device=device))
        _qkv_2b_tables[device] = pair
    return pair


def _qkv_2b_split(packed, q_weight, k_weight, tail):
    """Run the Nano prefill split through the fused QKV cache kernel.

    Reorder interleaved Q/gate heads into the kernel's [Q | K | V | gate] accumulator.
    Identity rotation leaves RoPE to the model. The kernel writes head-major Q/K/V
    and a separate token-major gate, so only Q/K/V need a transpose.
    """
    global _qkv_2b_warmed

    rows = int(packed.shape[1])
    if not 0 < rows <= 2048:
        return None
    if torch.npu.is_current_stream_capturing() and not _qkv_2b_warmed:
        raise RuntimeError("warm up the fused 2B QKV split on this stream before graph capture")
    ones, zeros = _qkv_2b_identity_tables(packed.device)
    q_factor = _qkv_2b_factor(q_weight)
    k_factor = _qkv_2b_factor(k_weight)
    accumulator = torch.empty((rows, 5120), dtype=torch.float32, device=packed.device)
    head = accumulator.view(rows, 20, 256)
    source = packed.view(rows, 20, 256)
    head[:, 0:8] = source[:, 0:16:2]
    head[:, 8:10] = source[:, 16:18]
    head[:, 10:12] = source[:, 18:20]
    head[:, 12:20] = source[:, 1:16:2]
    q = packed.new_empty((1, 8, rows, 256))
    gate = packed.new_empty((1, rows, 2048))
    k = packed.new_empty((1, 2, rows, 256))
    v = torch.empty_like(k)
    tensors = (q, gate, k, v, accumulator, q_factor, k_factor, ones, zeros)
    scalars = (rows, rows, 0)
    if not _native.launch_kernel("gemm_qkv_2b_norm_gate_cache_bnsdq", tensors, scalars):
        _native.launch(tail, tensors, scalars)
    _qkv_2b_warmed = True
    # Keep the head-major storage for the following RoPE kernel.
    return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), gate


def _ft_qkv_factor_pair(q_weight, k_weight):
    """Keep each norm factor only while its source weight lives."""
    return (_native.derived("qkv_norm_factor", q_weight, lambda: q_weight.float() + 1),
            _native.derived("qkv_norm_factor", k_weight, lambda: k_weight.float() + 1))


def _gqa_bhsd():
    return "bhsd" in os.environ.get("XINFER_GQA_GLUE", "bhsd")


@register("qkv_norm_split", backend="ascend", priority=PRIORITY, platforms=PLATFORMS,
          requires=xc if callable(_qkv_2b_pair) else None,
          version=VERSION)
@partial(reference.qkv_norm_split)
def qkv_norm_split(packed, q_weight, k_weight, num_heads, num_kv_heads, head_dim, eps):
    tail = _qkv_2b_tail_pair()
    if (tail is not None
            and packed.dim() == 3 and packed.shape[0] == 1
            and num_heads == 8 and num_kv_heads == 2 and head_dim == 256
            and float(eps) == 1e-6 and packed.shape[2] == 5120
            and packed.dtype == torch.bfloat16 and packed.is_contiguous()
            and q_weight is not None and k_weight is not None
            and tuple(q_weight.shape) == (256,) and tuple(k_weight.shape) == (256,)
            and q_weight.dtype == torch.float32 and k_weight.dtype == torch.float32
            and q_weight.is_contiguous() and k_weight.is_contiguous()):
        split = _qkv_2b_split(packed, q_weight, k_weight, tail)
        if split is not None:
            return split
    # 2B-COVERAGE: the vectorized split/apply kernel rides the AOT launcher (ctypes; the internal
    # xinfer_aot_* launcher precedent) with the torch-chain FP32 statistics and the (weight + 1)
    # factors mirrored verbatim from the reference's _zero_centered_heads chain — the library's
    # scalar qkv_split_rstd measured slower than the reference tail at the prefill shapes (149 us
    # per call at 464 rows), and this kernel is bitwise to the composition on identical statistics.
    # The module is absent without the delivered package and the guard falls through below.
    try:
        from xinfer.ops.backends.ascend.qkv_split_vec import qkv_split_vec as _qkv_vec
    except (ImportError, OSError):
        _qkv_vec = None
    try:
        from xinfer.ops.backends.ascend.qkv_split_bhsd import qkv_split_bhsd as _qkv_bhsd
    except (ImportError, OSError):
        _qkv_bhsd = None
    if (_qkv_vec is not None
            and packed.dim() == 3 and packed.shape[0] == 1 and packed.shape[2] == 5120
            and num_heads == 8 and num_kv_heads == 2 and head_dim == 256
            and float(eps) == 1e-6
            and packed.dtype == torch.bfloat16 and packed.is_contiguous()
            and packed.device.type == "npu"
            and torch.is_tensor(q_weight) and tuple(q_weight.shape) == (256,)
            and q_weight.device == packed.device
            and q_weight.dtype in (torch.float32, torch.bfloat16)
            and torch.is_tensor(k_weight) and tuple(k_weight.shape) == (256,)
            and k_weight.device == packed.device
            and k_weight.dtype in (torch.float32, torch.bfloat16)):
        b, n = packed.shape[0], packed.shape[1]
        query = packed[..., :4096].reshape(b, n, 8, 2, 256)
        kview = packed[..., 4096:4608].reshape(b, n, 2, 256)
        q32 = query[..., 0, :].float()
        k32 = kview.float()
        rq = torch.rsqrt(q32.pow(2).mean(-1, keepdim=True) + float(eps)).reshape(-1)
        rk = torch.rsqrt(k32.pow(2).mean(-1, keepdim=True) + float(eps)).reshape(-1)
        qf, kf = _ft_qkv_factor_pair(q_weight, k_weight)
        if (_gqa_bhsd() and _qkv_bhsd is not None and (b * n) % 8 == 0):
            # Direct head-major BHSD q/k/v production (bitwise-equal values; layout permutation).
            q, k, v, gate = _qkv_bhsd(packed, rq, rk, qf, kf)
            return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), gate
        return _qkv_vec(packed, rq, rk, qf, kf)
    raise ValueError("QKV layout is not supported by the native projection")


# ``qkv_norm_rope_kvcache`` is the unified projection entry with the norm, RoPE and cache writes as epilogues.
# The recorded reason for keeping it on the reference (a workspace the caller had to size, so it could not be
# captured) no longer holds: this build sizes its workspace per stream, the lineage binding of this same entry
# runs captured, and the fused path is far ahead of the composition (about 60 us against more than 300 per call
# at the action shape). The raw ``[N, K]`` weight takes the unified entry's generic route; prepacking at load
# time is the model-side follow-up that would take the fast kernels.


@register("qkv_norm_rope_kvcache", backend="ascend", priority=PRIORITY, platforms=PLATFORMS,
          requires=xc if (callable(_fused_projection) and callable(_qk_norm)) or callable(native_2b_cache)
          else None,
          version=VERSION, deterministic=False)
@partial(reference.qkv_norm_rope_kvcache)
def qkv_norm_rope_kvcache(x, weight, q_weight, k_weight, cos, sin, k_cache, v_cache, start, num_heads,
                          num_kv_heads, head_dim, eps):
    if callable(native_2b_cache):
        return native_2b_cache(x, weight, q_weight, k_weight, cos, sin, k_cache, v_cache, start, num_heads,
                               num_kv_heads, head_dim, eps)
    return _fused_projection(
        x.contiguous(), weight, cos=cos, sin=sin, rotary_dim=2 * cos.shape[-1], num_heads=num_heads,
        num_kv_heads=num_kv_heads, head_dim=head_dim,
        extra_cols=weight.shape[0] - (num_heads + 2 * num_kv_heads) * head_dim,
        qk_norm=_qk_norm(q_weight, k_weight, float(eps), zero_centered=True),
        kv_cache=(k_cache, v_cache, int(start)), backend="auto")


if callable(getattr(cann_action, "qkv_norm_rope_kvcache_batch", None)):
    qkv_norm_rope_kvcache.batch = cann_action.qkv_norm_rope_kvcache_batch
