# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""TileLang HiFloat8 quantization and CANN QuantParam kernels for Ascend 950DT.

Kernels:
- ``hf8_static_quant``: 3-stage pipelined static per-tensor BF16 -> HiFloat8 quantization
  over flat ``rows * cols`` elements (``cols % 32 == 0``).
- ``hf8_dynamic_quant``: dynamic per-token BF16 -> HiFloat8 quantization (``cols % 64 == 0``).
- ``hf8_dyn_quant_small``: single-core dynamic per-tensor quantization for small tensors
  (``rows * cols <= 49152``), with optional fused ``uint64`` CANN QuantParam output.
- ``hf8_dyn_coremax`` / ``hf8_dyn_quant_from_coremax``: 2-pass barrier-free 64-core dynamic
  per-tensor quantization (safe under multi-lane ``xinfer-serve``).
- ``hf8_scale_to_qparam`` / ``hf8_scale_to_qparam_bias``: single-core graph-safe FP32 scale
  to ``uint64`` CANN QuantParam (and optional pre-divided FP32 bias) conversion.
"""

from pathlib import Path

import tilelang.ascend.language as T

from hifp8._common import (
    CORES,
    HIF8_INV_DYN_MAX,
    PACK_COLS,
    dyn_inv_scale_vec,
    load_bf16_f32,
    nan_safe_abs,
    pack_hif8_256,
    safe_scale_factors,
    scale_pack_hif8_256,
    vec_amax_f32_broadcast,
    vec_amax_u32_broadcast,
)

_HERE = Path(__file__).resolve().parent

COMPILE_OPTIONS = (f"-I{_HERE}",)

STATIC_ASCENDC = {
    "hf8_static_quant": str(_HERE / "hf8_static_quant.asc"),
    "hf8_dyn_coremax": str(_HERE / "hf8_dyn_coremax.asc"),
    "hf8_dyn_quant_from_coremax": str(_HERE / "hf8_dyn_quant_from_coremax.asc"),
}

STRIP_COLS = 4096
MAX_K = 12288


def hf8_dynamic_quant(k_max=MAX_K, cores=CORES, stages=2):
    """Dynamic per-token BF16 -> HiFloat8 quantization (``cols % 64 == 0``, ``cols <= k_max``)."""
    n_chunks = k_max // PACK_COLS

    @T.prim_func
    def main(qh: T.handle, sh: T.handle, xh: T.handle, rows: T.int64, cols: T.int64):
        q = T.match_buffer(qh, (rows * cols,), "uint8")
        s = T.match_buffer(sh, (rows,), "float32")
        x = T.match_buffer(xh, (rows * cols,), "bfloat16")
        blocks = T.max(T.int64(1), T.min(rows, T.int64(cores)))
        with T.Kernel(blocks) as core:
            x_ub = T.alloc_shared((k_max + 256,), "bfloat16")
            q_ub = T.alloc_shared((k_max + 256,), "uint8")
            s_ub = T.alloc_shared((64,), "float32")
            T.annotate_buffer_versions({x_ub: stages, q_ub: stages, s_ub: stages})

            nc = T.cast((cols + PACK_COLS - 1) // PACK_COLS, "int32")
            for step in T.Pipelined(T.ceildiv(rows, blocks), num_stages=stages):
                row = step * blocks + core
                if row < rows:
                    row_off = row * cols
                    for b in range(n_chunks):
                        if b * PACK_COLS < cols:
                            if b * PACK_COLS + PACK_COLS <= cols:
                                T.copy(x[row_off + b * PACK_COLS : row_off + b * PACK_COLS + PACK_COLS],
                                       x_ub[b * PACK_COLS : b * PACK_COLS + PACK_COLS])
                            else:
                                with T.SimdVF():
                                    z16 = T.simd.pset(16, "PAT_ALL")
                                    zv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
                                    for zb in range(PACK_COLS // 64):
                                        T.simd.vsts(x_ub[b * PACK_COLS + zb * 64], zv, z16, dist="PK_B32")
                                for sub in range(PACK_COLS // 64):
                                    if b * PACK_COLS + sub * 64 < cols:
                                        so = b * PACK_COLS + sub * 64
                                        T.copy(x[row_off + so : row_off + so + 64], x_ub[so : so + 64])
                    with T.SimdVF():
                        m32 = T.simd.pset(32, "PAT_ALL")
                        m16 = T.simd.pset(16, "PAT_ALL")
                        m8 = T.simd.pset(8, "PAT_ALL")
                        m_vl1 = T.simd.pset(32, "PAT_VL1")
                        vzero_u = T.simd.vdup(0, "uint32")
                        amax = T.simd.alloc_local((4,), "float32")
                        amax[0] = T.simd.vdup(0.0, "float32")
                        amax[1] = T.simd.vdup(0.0, "float32")
                        amax[2] = T.simd.vdup(0.0, "float32")
                        amax[3] = T.simd.vdup(0.0, "float32")
                        for c in T.serial(nc):
                            co = c * PACK_COLS
                            amax[0] = T.simd.vmax(amax[0], nan_safe_abs(load_bf16_f32(x_ub, co, m16), m32), m32)
                            amax[1] = T.simd.vmax(amax[1], nan_safe_abs(load_bf16_f32(x_ub, co + 64, m16), m32), m32)
                            amax[2] = T.simd.vmax(amax[2], nan_safe_abs(load_bf16_f32(x_ub, co + 128, m16), m32), m32)
                            amax[3] = T.simd.vmax(amax[3], nan_safe_abs(load_bf16_f32(x_ub, co + 192, m16), m32), m32)
                        mx = T.simd.vmax(T.simd.vmax(amax[0], amax[1], m32), T.simd.vmax(amax[2], amax[3], m32), m32)
                        amax_all = vec_amax_f32_broadcast(mx, m32)
                        v_scale, v_inv = dyn_inv_scale_vec(amax_all, m32)
                        T.simd.vscatter(v_scale, s_ub[0], vzero_u, m_vl1)
                        for c in T.serial(nc):
                            co = c * PACK_COLS
                            r0 = T.simd.vmul(load_bf16_f32(x_ub, co, m16), v_inv, m32)
                            r1 = T.simd.vmul(load_bf16_f32(x_ub, co + 64, m16), v_inv, m32)
                            r2 = T.simd.vmul(load_bf16_f32(x_ub, co + 128, m16), v_inv, m32)
                            r3 = T.simd.vmul(load_bf16_f32(x_ub, co + 192, m16), v_inv, m32)
                            qb = pack_hif8_256(r0, r1, r2, r3, m32, m8)
                            T.simd.vsts(q_ub[co], qb, m8, dist="NORM_B8")
                    T.copy(s_ub[0:1], s[row : row + 1])
                    for b in range(n_chunks):
                        if b * PACK_COLS < cols:
                            if b * PACK_COLS + PACK_COLS <= cols:
                                T.copy(q_ub[b * PACK_COLS : b * PACK_COLS + PACK_COLS],
                                       q[row_off + b * PACK_COLS : row_off + b * PACK_COLS + PACK_COLS])
                            else:
                                for sub in range(PACK_COLS // 64):
                                    if b * PACK_COLS + sub * 64 < cols:
                                        so = b * PACK_COLS + sub * 64
                                        T.copy(q_ub[so : so + 64], q[row_off + so : row_off + so + 64])

    return main


def hf8_dyn_quant_small(strip_cols=STRIP_COLS):
    """Single-core 1-launch dynamic per-tensor quantization for small tensors (``<= 49152`` elems)."""
    packs = strip_cols // PACK_COLS

    @T.prim_func
    def main(qh: T.handle, sh: T.handle, xh: T.handle, wsh: T.handle,
             rows: T.int64, cols: T.int64, out_qparam: T.int64):
        total = rows * cols
        q = T.match_buffer(qh, (total,), "uint8")
        s_out = T.match_buffer(sh, (2,), "uint32")
        x = T.match_buffer(xh, (total,), "bfloat16")
        w_s = T.match_buffer(wsh, (1,), "float32")
        with T.Kernel(1) as _:
            x_ub = T.alloc_shared((strip_cols + 256,), "bfloat16")
            q_ub = T.alloc_shared((strip_cols + 256,), "uint8")
            cm_ub = T.alloc_shared((64,), "uint32")
            ws_ub = T.alloc_shared((64,), "float32")
            out_ub = T.alloc_shared((64,), "uint32")

            if out_qparam != 0:
                T.copy(w_s[0:1], ws_ub[0:1])

            n_strips = total // strip_cols
            rem = total - n_strips * strip_cols
            n_rem_p = T.cast((rem + PACK_COLS - 1) // PACK_COLS, "int32")

            # Pass 1: compute global amax across strips + remainder.
            g_max = T.alloc_local((1,), "float32")
            g_max[0] = T.float32(0.0)
            for sidx in T.serial(n_strips):
                off = sidx * strip_cols
                T.copy(x[off : off + strip_cols], x_ub[0 : strip_cols])
                with T.SimdVF():
                    m32 = T.simd.pset(32, "PAT_ALL")
                    m16 = T.simd.pset(16, "PAT_ALL")
                    m_vl1 = T.simd.pset(32, "PAT_VL1")
                    vz = T.simd.vdup(0, "uint32")
                    am = T.simd.alloc_local((4,), "float32")
                    am[0] = T.simd.vdup(0.0, "float32")
                    am[1] = T.simd.vdup(0.0, "float32")
                    am[2] = T.simd.vdup(0.0, "float32")
                    am[3] = T.simd.vdup(0.0, "float32")
                    for p in range(packs):
                        pb = p * PACK_COLS
                        am[0] = T.simd.vmax(am[0], nan_safe_abs(load_bf16_f32(x_ub, pb, m16), m32), m32)
                        am[1] = T.simd.vmax(am[1], nan_safe_abs(load_bf16_f32(x_ub, pb + 64, m16), m32), m32)
                        am[2] = T.simd.vmax(am[2], nan_safe_abs(load_bf16_f32(x_ub, pb + 128, m16), m32), m32)
                        am[3] = T.simd.vmax(am[3], nan_safe_abs(load_bf16_f32(x_ub, pb + 192, m16), m32), m32)
                    mx = T.simd.vmax(T.simd.vmax(am[0], am[1], m32), T.simd.vmax(am[2], am[3], m32), m32)
                    T.simd.vscatter(vec_amax_u32_broadcast(mx, m32), cm_ub[0], vz, m_vl1)
                cur = T.reinterpret("float32", cm_ub[0])
                if cur > g_max[0]:
                    g_max[0] = cur

            done = n_strips * strip_cols
            for rt in T.serial(n_rem_p):
                rcol = T.cast(rt, "int64") * PACK_COLS
                roff = done + rcol
                rlen = rem - rcol
                if rlen >= PACK_COLS:
                    T.copy(x[roff : roff + PACK_COLS], x_ub[0 : PACK_COLS])
                else:
                    with T.SimdVF():
                        z16 = T.simd.pset(16, "PAT_ALL")
                        zv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
                        for zb in range(PACK_COLS // 64):
                            T.simd.vsts(x_ub[zb * 64], zv, z16, dist="PK_B32")
                    for sub in range(PACK_COLS // 64):
                        if sub * 64 < rlen:
                            T.copy(x[roff + sub * 64 : roff + sub * 64 + 64], x_ub[sub * 64 : sub * 64 + 64])
                with T.SimdVF():
                    m32 = T.simd.pset(32, "PAT_ALL")
                    m16 = T.simd.pset(16, "PAT_ALL")
                    m_vl1 = T.simd.pset(32, "PAT_VL1")
                    vz = T.simd.vdup(0, "uint32")
                    a0 = nan_safe_abs(load_bf16_f32(x_ub, 0, m16), m32)
                    a1 = nan_safe_abs(load_bf16_f32(x_ub, 64, m16), m32)
                    a2 = nan_safe_abs(load_bf16_f32(x_ub, 128, m16), m32)
                    a3 = nan_safe_abs(load_bf16_f32(x_ub, 192, m16), m32)
                    mx = T.simd.vmax(T.simd.vmax(a0, a1, m32), T.simd.vmax(a2, a3, m32), m32)
                    T.simd.vscatter(vec_amax_u32_broadcast(mx, m32), cm_ub[0], vz, m_vl1)
                cur = T.reinterpret("float32", cm_ub[0])
                if cur > g_max[0]:
                    g_max[0] = cur

            amax_val = g_max[0]
            a_scale = amax_val * T.float32(HIF8_INV_DYN_MAX)
            pm_raw, iv_raw = safe_scale_factors(a_scale)
            sf_ub = T.alloc_shared((64,), "float32")
            sf_ub[0] = pm_raw
            sf_ub[1] = iv_raw
            pre_mul = sf_ub[0]
            inv_s = sf_ub[1]
            if out_qparam != 0:
                prod = a_scale * ws_ub[0]
                out_ub[0] = T.reinterpret("uint32", prod) & T.uint32(0xFFFFE000)
                out_ub[1] = T.uint32(0x00004000)
                T.copy(out_ub[0:2], s_out[0:2])
            else:
                out_ub[0] = T.reinterpret("uint32", a_scale)
                T.copy(out_ub[0:1], s_out[0:1])

            # Pass 2: quantize strips + remainder.
            for sidx in T.serial(n_strips):
                off = sidx * strip_cols
                T.copy(x[off : off + strip_cols], x_ub[0 : strip_cols])
                with T.SimdVF():
                    m32 = T.simd.pset(32, "PAT_ALL")
                    m16 = T.simd.pset(16, "PAT_ALL")
                    m8 = T.simd.pset(8, "PAT_ALL")
                    v_pre = T.simd.vdup(pre_mul, "float32")
                    v_inv = T.simd.vdup(inv_s, "float32")
                    for p in range(packs):
                        pb = p * PACK_COLS
                        r0 = load_bf16_f32(x_ub, pb, m16)
                        r1 = load_bf16_f32(x_ub, pb + 64, m16)
                        r2 = load_bf16_f32(x_ub, pb + 128, m16)
                        r3 = load_bf16_f32(x_ub, pb + 192, m16)
                        T.simd.vsts(q_ub[pb], scale_pack_hif8_256(r0, r1, r2, r3, v_pre, v_inv, m32, m8), m8, dist="NORM_B8")
                T.copy(q_ub[0 : strip_cols], q[off : off + strip_cols])

            for rt in T.serial(n_rem_p):
                rcol = T.cast(rt, "int64") * PACK_COLS
                roff = done + rcol
                rlen = rem - rcol
                if rlen >= PACK_COLS:
                    T.copy(x[roff : roff + PACK_COLS], x_ub[0 : PACK_COLS])
                else:
                    with T.SimdVF():
                        z16 = T.simd.pset(16, "PAT_ALL")
                        zv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
                        for zb in range(PACK_COLS // 64):
                            T.simd.vsts(x_ub[zb * 64], zv, z16, dist="PK_B32")
                    for sub in range(PACK_COLS // 64):
                        if sub * 64 < rlen:
                            T.copy(x[roff + sub * 64 : roff + sub * 64 + 64], x_ub[sub * 64 : sub * 64 + 64])
                with T.SimdVF():
                    m32 = T.simd.pset(32, "PAT_ALL")
                    m16 = T.simd.pset(16, "PAT_ALL")
                    m8 = T.simd.pset(8, "PAT_ALL")
                    v_pre = T.simd.vdup(pre_mul, "float32")
                    v_inv = T.simd.vdup(inv_s, "float32")
                    r0 = load_bf16_f32(x_ub, 0, m16)
                    r1 = load_bf16_f32(x_ub, 64, m16)
                    r2 = load_bf16_f32(x_ub, 128, m16)
                    r3 = load_bf16_f32(x_ub, 192, m16)
                    T.simd.vsts(q_ub[0], scale_pack_hif8_256(r0, r1, r2, r3, v_pre, v_inv, m32, m8), m8, dist="NORM_B8")
                if rlen >= PACK_COLS:
                    T.copy(q_ub[0 : PACK_COLS], q[roff : roff + PACK_COLS])
                else:
                    for sub in range(PACK_COLS // 64):
                        if sub * 64 < rlen:
                            T.copy(q_ub[sub * 64 : sub * 64 + 64], q[roff + sub * 64 : roff + sub * 64 + 64])

    return main


def hf8_scale_to_qparam():
    """Single-core FP32 ``a_scale * w_scale`` -> ``uint64`` CANN QuantParam."""

    @T.prim_func
    def main(qh: T.handle, ah: T.handle, wh: T.handle):
        qparam = T.match_buffer(qh, (2,), "uint32")
        a_s = T.match_buffer(ah, (1,), "float32")
        w_s = T.match_buffer(wh, (1,), "float32")
        with T.Kernel(1) as _:
            a_ub = T.alloc_shared((64,), "float32")
            w_ub = T.alloc_shared((64,), "float32")
            q_ub = T.alloc_shared((64,), "uint32")
            T.copy(a_s[0:1], a_ub[0:1])
            T.copy(w_s[0:1], w_ub[0:1])
            prod = a_ub[0] * w_ub[0]
            q_ub[0] = T.reinterpret("uint32", prod) & T.uint32(0xFFFFE000)
            q_ub[1] = T.uint32(0x00004000)
            T.copy(q_ub[0:2], qparam[0:2])

    return main


def hf8_scale_to_qparam_bias(tile_elems=2048):
    """Single-core ``uint64`` CANN QuantParam + pre-divided FP32 bias ``bias / combined_scale``."""

    @T.prim_func
    def main(qh: T.handle, boh: T.handle, ah: T.handle, wh: T.handle, bh: T.handle, n_elems: T.int64):
        qparam = T.match_buffer(qh, (2,), "uint32")
        bias_out = T.match_buffer(boh, (n_elems,), "float32")
        a_s = T.match_buffer(ah, (1,), "float32")
        w_s = T.match_buffer(wh, (1,), "float32")
        bias_in = T.match_buffer(bh, (n_elems,), "float32")
        with T.Kernel(1) as _:
            a_ub = T.alloc_shared((64,), "float32")
            w_ub = T.alloc_shared((64,), "float32")
            q_ub = T.alloc_shared((64,), "uint32")
            f_ub = T.alloc_shared((tile_elems + 64,), "float32")
            o_ub = T.alloc_shared((tile_elems + 64,), "float32")

            T.copy(a_s[0:1], a_ub[0:1])
            T.copy(w_s[0:1], w_ub[0:1])
            prod = a_ub[0] * w_ub[0]
            eff = T.if_then_else(prod > T.float32(0.0), prod, T.float32(1.0))
            pre_mul, inv_prod = safe_scale_factors(eff)
            a_ub[1] = pre_mul
            a_ub[2] = inv_prod
            pm_val = a_ub[1]
            iv_val = a_ub[2]
            q_ub[0] = T.reinterpret("uint32", eff) & T.uint32(0xFFFFE000)
            q_ub[1] = T.uint32(0x00004000)
            T.copy(q_ub[0:2], qparam[0:2])

            n_tiles = T.cast((n_elems + tile_elems - 1) // tile_elems, "int32")
            for ti in T.serial(n_tiles):
                off = T.cast(ti, "int64") * tile_elems
                rem = n_elems - off
                take = T.if_then_else(rem < tile_elems, rem, T.int64(tile_elems))
                n_vec = T.cast((take + 63) // 64, "int32")
                T.copy(bias_in[off : off + take], f_ub[0 : take])
                with T.SimdVF():
                    m32 = T.simd.pset(32, "PAT_ALL")
                    vpre = T.simd.vdup(pm_val, "float32")
                    vinv = T.simd.vdup(iv_val, "float32")
                    for vi in T.serial(n_vec):
                        vo = vi * 64
                        v = T.simd.vmul(T.simd.vmul(T.simd.vld(f_ub[vo]), vpre, m32), vinv, m32)
                        T.simd.vsts(o_ub[vo], v, m32, dist="NORM_B32")
                T.copy(o_ub[0 : take], bias_out[off : off + take])

    return main


def build_programs():
    yield "hf8_dynamic_quant", hf8_dynamic_quant()
    yield "hf8_dyn_quant_small", hf8_dyn_quant_small()
    yield "hf8_scale_to_qparam", hf8_scale_to_qparam()
    yield "hf8_scale_to_qparam_bias", hf8_scale_to_qparam_bias()
