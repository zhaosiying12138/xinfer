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

"""Fused TileLang activation + HiFloat8 quantization kernels for Ascend 950DT.

Kernels:
- ``hf8_swiglu_static_quant`` / ``hf8_swiglu_dynamic_quant``
- ``hf8_dyn_swiglu_small`` / ``hf8_dyn_swiglu_coremax``
- ``hf8_gelu_tanh_static_quant`` / ``hf8_gelu_tanh_dynamic_quant`` / ``hf8_dyn_gelu_tanh_coremax``
- ``hf8_gelu_static_quant``
"""

from pathlib import Path

import tilelang.ascend.language as T

from hifp8._common import (
    CORES,
    HIF8_INV_DYN_MAX,
    PACK_COLS,
    dyn_inv_scale_vec,
    gelu_exact_f32,
    gelu_tanh_f32,
    load_bf16_f32,
    pack_hif8_256,
    safe_scale_factors,
    scale_pack_hif8_256,
    silu_mul_f32,
    store_f32_bf16,
    vec_amax_f32_broadcast,
    vec_amax_u32_broadcast,
)

_HERE = Path(__file__).resolve().parent

COMPILE_OPTIONS = (f"-I{_HERE}",)

STATIC_ASCENDC = {
    "hf8_swiglu_static_quant": str(_HERE / "hf8_swiglu_static_quant.asc"),
    "hf8_gelu_tanh_static_quant": str(_HERE / "hf8_gelu_tanh_static_quant.asc"),
}

SWIGLU_STRIP = 1024
ELEM_STRIP = 8192
MAX_K = 12288


def hf8_swiglu_dynamic_quant(k_max=MAX_K, cores=CORES):
    """Fused SwiGLU + dynamic per-token HiFloat8 quantization (``half_k % 64 == 0``, ``<= k_max``)."""
    n_chunks = k_max // PACK_COLS

    @T.prim_func
    def main(qh: T.handle, sh: T.handle, gh: T.handle, rows: T.int64, half_k: T.int64):
        q = T.match_buffer(qh, (rows * half_k,), "uint8")
        s = T.match_buffer(sh, (rows,), "float32")
        gu = T.match_buffer(gh, (rows * 2 * half_k,), "bfloat16")
        blocks = T.max(T.int64(1), T.min(rows, T.int64(cores)))
        with T.Kernel(blocks) as core:
            g_ub = T.alloc_shared((k_max + 256,), "bfloat16")
            u_ub = T.alloc_shared((k_max + 256,), "bfloat16")
            y_ub = T.alloc_shared((k_max + 256,), "float32")
            q_ub = T.alloc_shared((k_max + 256,), "uint8")
            s_ub = T.alloc_shared((64,), "float32")

            nc = T.cast((half_k + PACK_COLS - 1) // PACK_COLS, "int32")
            for step in T.serial(T.ceildiv(rows, blocks)):
                row = step * blocks + core
                if row < rows:
                    g_row = row * (2 * half_k)
                    u_row = g_row + half_k
                    q_row = row * half_k
                    for b in range(n_chunks):
                        if b * PACK_COLS < half_k:
                            if b * PACK_COLS + PACK_COLS <= half_k:
                                T.copy(gu[g_row + b * PACK_COLS : g_row + b * PACK_COLS + PACK_COLS],
                                       g_ub[b * PACK_COLS : b * PACK_COLS + PACK_COLS])
                                T.copy(gu[u_row + b * PACK_COLS : u_row + b * PACK_COLS + PACK_COLS],
                                       u_ub[b * PACK_COLS : b * PACK_COLS + PACK_COLS])
                            else:
                                with T.SimdVF():
                                    z16 = T.simd.pset(16, "PAT_ALL")
                                    zv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
                                    for zb in range(PACK_COLS // 64):
                                        T.simd.vsts(g_ub[b * PACK_COLS + zb * 64], zv, z16, dist="PK_B32")
                                        T.simd.vsts(u_ub[b * PACK_COLS + zb * 64], zv, z16, dist="PK_B32")
                                for sub in range(PACK_COLS // 64):
                                    if b * PACK_COLS + sub * 64 < half_k:
                                        so = b * PACK_COLS + sub * 64
                                        T.copy(gu[g_row + so : g_row + so + 64], g_ub[so : so + 64])
                                        T.copy(gu[u_row + so : u_row + so + 64], u_ub[so : so + 64])
                    with T.SimdVF():
                        m32 = T.simd.pset(32, "PAT_ALL")
                        m16 = T.simd.pset(16, "PAT_ALL")
                        m8 = T.simd.pset(8, "PAT_ALL")
                        m_vl1 = T.simd.pset(32, "PAT_VL1")
                        vz = T.simd.vdup(0, "uint32")
                        am = T.simd.alloc_local((4,), "float32")
                        am[0] = T.simd.vdup(0.0, "float32")
                        am[1] = T.simd.vdup(0.0, "float32")
                        am[2] = T.simd.vdup(0.0, "float32")
                        am[3] = T.simd.vdup(0.0, "float32")
                        for c in T.serial(nc):
                            co = c * PACK_COLS
                            y0 = silu_mul_f32(load_bf16_f32(g_ub, co, m16), load_bf16_f32(u_ub, co, m16), m32)
                            y1 = silu_mul_f32(load_bf16_f32(g_ub, co + 64, m16), load_bf16_f32(u_ub, co + 64, m16), m32)
                            y2 = silu_mul_f32(load_bf16_f32(g_ub, co + 128, m16), load_bf16_f32(u_ub, co + 128, m16), m32)
                            y3 = silu_mul_f32(load_bf16_f32(g_ub, co + 192, m16), load_bf16_f32(u_ub, co + 192, m16), m32)
                            T.simd.vsts(y_ub[co], y0, m32, dist="NORM_B32")
                            T.simd.vsts(y_ub[co + 64], y1, m32, dist="NORM_B32")
                            T.simd.vsts(y_ub[co + 128], y2, m32, dist="NORM_B32")
                            T.simd.vsts(y_ub[co + 192], y3, m32, dist="NORM_B32")
                            am[0] = T.simd.vmax(am[0], T.simd.vabs(y0, m32), m32)
                            am[1] = T.simd.vmax(am[1], T.simd.vabs(y1, m32), m32)
                            am[2] = T.simd.vmax(am[2], T.simd.vabs(y2, m32), m32)
                            am[3] = T.simd.vmax(am[3], T.simd.vabs(y3, m32), m32)
                        mx = T.simd.vmax(T.simd.vmax(am[0], am[1], m32), T.simd.vmax(am[2], am[3], m32), m32)
                        amax_all = vec_amax_f32_broadcast(mx, m32)
                        v_scale, v_inv = dyn_inv_scale_vec(amax_all, m32)
                        T.simd.vscatter(v_scale, s_ub[0], vz, m_vl1)
                        for c in T.serial(nc):
                            co = c * PACK_COLS
                            r0 = T.simd.vmul(T.simd.vld(y_ub[co]), v_inv, m32)
                            r1 = T.simd.vmul(T.simd.vld(y_ub[co + 64]), v_inv, m32)
                            r2 = T.simd.vmul(T.simd.vld(y_ub[co + 128]), v_inv, m32)
                            r3 = T.simd.vmul(T.simd.vld(y_ub[co + 192]), v_inv, m32)
                            T.simd.vsts(q_ub[co], pack_hif8_256(r0, r1, r2, r3, m32, m8), m8, dist="NORM_B8")
                    T.copy(s_ub[0:1], s[row : row + 1])
                    for b in range(n_chunks):
                        if b * PACK_COLS < half_k:
                            if b * PACK_COLS + PACK_COLS <= half_k:
                                T.copy(q_ub[b * PACK_COLS : b * PACK_COLS + PACK_COLS],
                                       q[q_row + b * PACK_COLS : q_row + b * PACK_COLS + PACK_COLS])
                            else:
                                for sub in range(PACK_COLS // 64):
                                    if b * PACK_COLS + sub * 64 < half_k:
                                        so = b * PACK_COLS + sub * 64
                                        T.copy(q_ub[so : so + 64], q[q_row + so : q_row + so + 64])

    return main


def hf8_dyn_swiglu_small():
    """Single-core 1-launch SwiGLU + dynamic per-tensor HiFloat8 quant for small tensors."""

    @T.prim_func
    def main(qh: T.handle, sh: T.handle, gh: T.handle, wsh: T.handle,
             rows: T.int64, half_k: T.int64, out_qparam: T.int64):
        q = T.match_buffer(qh, (rows * half_k,), "uint8")
        s_out = T.match_buffer(sh, (2,), "uint32")
        gu = T.match_buffer(gh, (rows * 2 * half_k,), "bfloat16")
        w_s = T.match_buffer(wsh, (1,), "float32")
        with T.Kernel(1) as _:
            g_ub = T.alloc_shared((PACK_COLS + 128,), "bfloat16")
            u_ub = T.alloc_shared((PACK_COLS + 128,), "bfloat16")
            q_ub = T.alloc_shared((PACK_COLS + 256,), "uint8")
            cm_ub = T.alloc_shared((64,), "uint32")
            ws_ub = T.alloc_shared((64,), "float32")
            out_ub = T.alloc_shared((64,), "uint32")
            if out_qparam != 0:
                T.copy(w_s[0:1], ws_ub[0:1])

            np32 = T.cast((half_k + PACK_COLS - 1) // PACK_COLS, "int32")
            g_max = T.alloc_local((1,), "float32")
            g_max[0] = T.float32(0.0)

            for r in T.serial(T.cast(rows, "int32")):
                g_row = T.cast(r, "int64") * (2 * half_k)
                u_row = g_row + half_k
                for bp in T.serial(np32):
                    col0 = T.cast(bp, "int64") * PACK_COLS
                    rem = half_k - col0
                    if rem >= PACK_COLS:
                        T.copy(gu[g_row + col0 : g_row + col0 + PACK_COLS], g_ub[0 : PACK_COLS])
                        T.copy(gu[u_row + col0 : u_row + col0 + PACK_COLS], u_ub[0 : PACK_COLS])
                    else:
                        with T.SimdVF():
                            z16 = T.simd.pset(16, "PAT_ALL")
                            zv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
                            for zb in range(PACK_COLS // 64):
                                T.simd.vsts(g_ub[zb * 64], zv, z16, dist="PK_B32")
                                T.simd.vsts(u_ub[zb * 64], zv, z16, dist="PK_B32")
                        for sub in range(PACK_COLS // 64):
                            if sub * 64 < rem:
                                T.copy(gu[g_row + col0 + sub * 64 : g_row + col0 + sub * 64 + 64], g_ub[sub * 64 : sub * 64 + 64])
                                T.copy(gu[u_row + col0 + sub * 64 : u_row + col0 + sub * 64 + 64], u_ub[sub * 64 : sub * 64 + 64])
                    with T.SimdVF():
                        m32 = T.simd.pset(32, "PAT_ALL")
                        m16 = T.simd.pset(16, "PAT_ALL")
                        m_vl1 = T.simd.pset(32, "PAT_VL1")
                        vz = T.simd.vdup(0, "uint32")
                        y0 = T.simd.vabs(silu_mul_f32(load_bf16_f32(g_ub, 0, m16), load_bf16_f32(u_ub, 0, m16), m32), m32)
                        y1 = T.simd.vabs(silu_mul_f32(load_bf16_f32(g_ub, 64, m16), load_bf16_f32(u_ub, 64, m16), m32), m32)
                        y2 = T.simd.vabs(silu_mul_f32(load_bf16_f32(g_ub, 128, m16), load_bf16_f32(u_ub, 128, m16), m32), m32)
                        y3 = T.simd.vabs(silu_mul_f32(load_bf16_f32(g_ub, 192, m16), load_bf16_f32(u_ub, 192, m16), m32), m32)
                        mx = T.simd.vmax(T.simd.vmax(y0, y1, m32), T.simd.vmax(y2, y3, m32), m32)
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

            for r in T.serial(T.cast(rows, "int32")):
                g_row = T.cast(r, "int64") * (2 * half_k)
                u_row = g_row + half_k
                q_row = T.cast(r, "int64") * half_k
                for bp in T.serial(np32):
                    col0 = T.cast(bp, "int64") * PACK_COLS
                    rem = half_k - col0
                    if rem >= PACK_COLS:
                        T.copy(gu[g_row + col0 : g_row + col0 + PACK_COLS], g_ub[0 : PACK_COLS])
                        T.copy(gu[u_row + col0 : u_row + col0 + PACK_COLS], u_ub[0 : PACK_COLS])
                    else:
                        with T.SimdVF():
                            z16 = T.simd.pset(16, "PAT_ALL")
                            zv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
                            for zb in range(PACK_COLS // 64):
                                T.simd.vsts(g_ub[zb * 64], zv, z16, dist="PK_B32")
                                T.simd.vsts(u_ub[zb * 64], zv, z16, dist="PK_B32")
                        for sub in range(PACK_COLS // 64):
                            if sub * 64 < rem:
                                T.copy(gu[g_row + col0 + sub * 64 : g_row + col0 + sub * 64 + 64], g_ub[sub * 64 : sub * 64 + 64])
                                T.copy(gu[u_row + col0 + sub * 64 : u_row + col0 + sub * 64 + 64], u_ub[sub * 64 : sub * 64 + 64])
                    with T.SimdVF():
                        m32 = T.simd.pset(32, "PAT_ALL")
                        m16 = T.simd.pset(16, "PAT_ALL")
                        m8 = T.simd.pset(8, "PAT_ALL")
                        v_pre = T.simd.vdup(pre_mul, "float32")
                        v_inv = T.simd.vdup(inv_s, "float32")
                        r0 = silu_mul_f32(load_bf16_f32(g_ub, 0, m16), load_bf16_f32(u_ub, 0, m16), m32)
                        r1 = silu_mul_f32(load_bf16_f32(g_ub, 64, m16), load_bf16_f32(u_ub, 64, m16), m32)
                        r2 = silu_mul_f32(load_bf16_f32(g_ub, 128, m16), load_bf16_f32(u_ub, 128, m16), m32)
                        r3 = silu_mul_f32(load_bf16_f32(g_ub, 192, m16), load_bf16_f32(u_ub, 192, m16), m32)
                        T.simd.vsts(q_ub[0], scale_pack_hif8_256(r0, r1, r2, r3, v_pre, v_inv, m32, m8), m8, dist="NORM_B8")
                    if rem >= PACK_COLS:
                        T.copy(q_ub[0 : PACK_COLS], q[q_row + col0 : q_row + col0 + PACK_COLS])
                    else:
                        for sub in range(PACK_COLS // 64):
                            if sub * 64 < rem:
                                T.copy(q_ub[sub * 64 : sub * 64 + 64], q[q_row + col0 + sub * 64 : q_row + col0 + sub * 64 + 64])

    return main


def hf8_dyn_swiglu_coremax(strip_cols=SWIGLU_STRIP, cores=CORES, stages=3):
    """Pass-1 SwiGLU BF16 output + 64-core per-core amax reduction (zero in-loop V->S stall)."""
    packs = strip_cols // PACK_COLS

    @T.prim_func
    def main(yh: T.handle, cmh: T.handle, gh: T.handle, rows: T.int64, half_k: T.int64):
        y = T.match_buffer(yh, (rows * half_k,), "bfloat16")
        core_max = T.match_buffer(cmh, (cores,), "float32")
        gu = T.match_buffer(gh, (rows * 2 * half_k,), "bfloat16")
        with T.Kernel(cores) as core:
            g_ub = T.alloc_shared((strip_cols + 128,), "bfloat16")
            u_ub = T.alloc_shared((strip_cols + 128,), "bfloat16")
            y_ub = T.alloc_shared((strip_cols + 128,), "bfloat16")
            vmax_ub = T.alloc_shared((64,), "float32")
            T.annotate_buffer_versions({g_ub: stages, u_ub: stages, y_ub: stages, vmax_ub: 1})

            with T.SimdVF():
                m32_init = T.simd.pset(32, "PAT_ALL")
                T.simd.vsts(vmax_ub[0], T.simd.vdup(0.0, "float32"), m32_init, dist="NORM_B32")

            n_full = half_k // strip_cols
            full_cols = n_full * strip_cols
            if n_full > 0:
                total_full = rows * n_full
                for step in T.Pipelined((total_full + cores - 1) // cores, num_stages=stages):
                    tid = step * cores + core
                    if tid < total_full:
                        row = tid // n_full
                        col0 = (tid % n_full) * strip_cols
                        g_off = row * (2 * half_k) + col0
                        u_off = g_off + half_k
                        y_off = row * half_k + col0
                        T.copy(gu[g_off : g_off + strip_cols], g_ub[0 : strip_cols])
                        T.copy(gu[u_off : u_off + strip_cols], u_ub[0 : strip_cols])
                        with T.SimdVF():
                            m32 = T.simd.pset(32, "PAT_ALL")
                            m16 = T.simd.pset(16, "PAT_ALL")
                            am = T.simd.alloc_local((4,), "float32")
                            am[0] = T.simd.vld(vmax_ub[0])
                            am[1] = T.simd.vdup(0.0, "float32")
                            am[2] = T.simd.vdup(0.0, "float32")
                            am[3] = T.simd.vdup(0.0, "float32")
                            for p in range(packs):
                                pb = p * PACK_COLS
                                r0 = silu_mul_f32(load_bf16_f32(g_ub, pb, m16), load_bf16_f32(u_ub, pb, m16), m32)
                                r1 = silu_mul_f32(load_bf16_f32(g_ub, pb + 64, m16), load_bf16_f32(u_ub, pb + 64, m16), m32)
                                r2 = silu_mul_f32(load_bf16_f32(g_ub, pb + 128, m16), load_bf16_f32(u_ub, pb + 128, m16), m32)
                                r3 = silu_mul_f32(load_bf16_f32(g_ub, pb + 192, m16), load_bf16_f32(u_ub, pb + 192, m16), m32)
                                store_f32_bf16(y_ub, pb, r0, m16)
                                store_f32_bf16(y_ub, pb + 64, r1, m16)
                                store_f32_bf16(y_ub, pb + 128, r2, m16)
                                store_f32_bf16(y_ub, pb + 192, r3, m16)
                                am[0] = T.simd.vmax(am[0], T.simd.vabs(r0, m32), m32)
                                am[1] = T.simd.vmax(am[1], T.simd.vabs(r1, m32), m32)
                                am[2] = T.simd.vmax(am[2], T.simd.vabs(r2, m32), m32)
                                am[3] = T.simd.vmax(am[3], T.simd.vabs(r3, m32), m32)
                            mx = T.simd.vmax(T.simd.vmax(am[0], am[1], m32), T.simd.vmax(am[2], am[3], m32), m32)
                            T.simd.vsts(vmax_ub[0], mx, m32, dist="NORM_B32")
                        T.copy(y_ub[0 : strip_cols], y[y_off : y_off + strip_cols])

            rem_tail = half_k - full_cols
            n_p256 = rem_tail // PACK_COLS
            if n_p256 > 0:
                pg_ub = T.alloc_shared((PACK_COLS + 128,), "bfloat16")
                pu_ub = T.alloc_shared((PACK_COLS + 128,), "bfloat16")
                py_ub = T.alloc_shared((PACK_COLS + 128,), "bfloat16")
                T.annotate_buffer_versions({pg_ub: stages, pu_ub: stages, py_ub: stages})
                total_p = rows * n_p256
                for step in T.Pipelined((total_p + cores - 1) // cores, num_stages=stages):
                    tid = step * cores + core
                    if tid < total_p:
                        row = tid // n_p256
                        col0 = full_cols + (tid % n_p256) * PACK_COLS
                        g_off = row * (2 * half_k) + col0
                        u_off = g_off + half_k
                        y_off = row * half_k + col0
                        T.copy(gu[g_off : g_off + PACK_COLS], pg_ub[0 : PACK_COLS])
                        T.copy(gu[u_off : u_off + PACK_COLS], pu_ub[0 : PACK_COLS])
                        with T.SimdVF():
                            pm32 = T.simd.pset(32, "PAT_ALL")
                            pm16 = T.simd.pset(16, "PAT_ALL")
                            r0 = silu_mul_f32(load_bf16_f32(pg_ub, 0, pm16), load_bf16_f32(pu_ub, 0, pm16), pm32)
                            r1 = silu_mul_f32(load_bf16_f32(pg_ub, 64, pm16), load_bf16_f32(pu_ub, 64, pm16), pm32)
                            r2 = silu_mul_f32(load_bf16_f32(pg_ub, 128, pm16), load_bf16_f32(pu_ub, 128, pm16), pm32)
                            r3 = silu_mul_f32(load_bf16_f32(pg_ub, 192, pm16), load_bf16_f32(pu_ub, 192, pm16), pm32)
                            store_f32_bf16(py_ub, 0, r0, pm16)
                            store_f32_bf16(py_ub, 64, r1, pm16)
                            store_f32_bf16(py_ub, 128, r2, pm16)
                            store_f32_bf16(py_ub, 192, r3, pm16)
                            a0 = T.simd.vmax(T.simd.vld(vmax_ub[0]), T.simd.vabs(r0, pm32), pm32)
                            pmx = T.simd.vmax(
                                T.simd.vmax(a0, T.simd.vabs(r1, pm32), pm32),
                                T.simd.vmax(T.simd.vabs(r2, pm32), T.simd.vabs(r3, pm32), pm32),
                                pm32,
                            )
                            T.simd.vsts(vmax_ub[0], pmx, pm32, dist="NORM_B32")
                        T.copy(py_ub[0 : PACK_COLS], y[y_off : y_off + PACK_COLS])

            sub_col0 = full_cols + n_p256 * PACK_COLS
            rem_sub = half_k - sub_col0
            if rem_sub > 0:
                sg_ub = T.alloc_shared((PACK_COLS + 128,), "bfloat16")
                su_ub = T.alloc_shared((PACK_COLS + 128,), "bfloat16")
                sy_ub = T.alloc_shared((PACK_COLS + 128,), "bfloat16")
                for step in T.serial(T.cast((rows + cores - 1) // cores, "int32")):
                    row = T.cast(step, "int64") * cores + core
                    if row < rows:
                        g_off = row * (2 * half_k) + sub_col0
                        u_off = g_off + half_k
                        y_off = row * half_k + sub_col0
                        with T.SimdVF():
                            z16 = T.simd.pset(16, "PAT_ALL")
                            zv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
                            for zb in range(PACK_COLS // 64):
                                T.simd.vsts(sg_ub[zb * 64], zv, z16, dist="PK_B32")
                                T.simd.vsts(su_ub[zb * 64], zv, z16, dist="PK_B32")
                        for sub in range(PACK_COLS // 64):
                            if sub * 64 < rem_sub:
                                T.copy(gu[g_off + sub * 64 : g_off + sub * 64 + 64], sg_ub[sub * 64 : sub * 64 + 64])
                                T.copy(gu[u_off + sub * 64 : u_off + sub * 64 + 64], su_ub[sub * 64 : sub * 64 + 64])
                        with T.SimdVF():
                            sm32 = T.simd.pset(32, "PAT_ALL")
                            sm16 = T.simd.pset(16, "PAT_ALL")
                            r0 = silu_mul_f32(load_bf16_f32(sg_ub, 0, sm16), load_bf16_f32(su_ub, 0, sm16), sm32)
                            r1 = silu_mul_f32(load_bf16_f32(sg_ub, 64, sm16), load_bf16_f32(su_ub, 64, sm16), sm32)
                            r2 = silu_mul_f32(load_bf16_f32(sg_ub, 128, sm16), load_bf16_f32(su_ub, 128, sm16), sm32)
                            r3 = silu_mul_f32(load_bf16_f32(sg_ub, 192, sm16), load_bf16_f32(su_ub, 192, sm16), sm32)
                            store_f32_bf16(sy_ub, 0, r0, sm16)
                            store_f32_bf16(sy_ub, 64, r1, sm16)
                            store_f32_bf16(sy_ub, 128, r2, sm16)
                            store_f32_bf16(sy_ub, 192, r3, sm16)
                            a0 = T.simd.vmax(T.simd.vld(vmax_ub[0]), T.simd.vabs(r0, sm32), sm32)
                            smx = T.simd.vmax(
                                T.simd.vmax(a0, T.simd.vabs(r1, sm32), sm32),
                                T.simd.vmax(T.simd.vabs(r2, sm32), T.simd.vabs(r3, sm32), sm32),
                                sm32,
                            )
                            T.simd.vsts(vmax_ub[0], smx, sm32, dist="NORM_B32")
                        for sub in range(PACK_COLS // 64):
                            if sub * 64 < rem_sub:
                                T.copy(sy_ub[sub * 64 : sub * 64 + 64], y[y_off + sub * 64 : y_off + sub * 64 + 64])

            cm_out_ub = T.alloc_shared((64,), "float32")
            with T.SimdVF():
                m32 = T.simd.pset(32, "PAT_ALL")
                m_vl1 = T.simd.pset(32, "PAT_VL1")
                T.simd.vscatter(vec_amax_f32_broadcast(T.simd.vld(vmax_ub[0]), m32), cm_out_ub[0], T.simd.vdup(0, "uint32"), m_vl1)
            T.copy(cm_out_ub[0:1], core_max[core : core + 1])

    return main


def _make_unary_static_quant(act_fn, strip_cols=ELEM_STRIP, cores=CORES, stages=2):
    """Factory for 2-stage 32 KB-burst pipelined unary activation + static HiFloat8 quantization."""
    packs = strip_cols // PACK_COLS

    @T.prim_func
    def main(qh: T.handle, xh: T.handle, sh: T.handle, rows: T.int64, cols: T.int64):
        total = rows * cols
        q = T.match_buffer(qh, (total,), "uint8")
        x = T.match_buffer(xh, (total,), "bfloat16")
        s = T.match_buffer(sh, (1,), "float32")
        blocks = T.max(T.int64(1), T.min((total + 2047) // 2048, T.int64(cores)))
        with T.Kernel(blocks) as core:
            x_ub = T.alloc_shared((strip_cols + 128,), "bfloat16")
            q_ub = T.alloc_shared((strip_cols + 256,), "uint8")
            s_ub = T.alloc_shared((64,), "float32")
            T.annotate_buffer_versions({x_ub: stages, q_ub: stages, s_ub: 1})

            T.copy(s[0:1], s_ub[0:1])
            pre_mul, inv_s = safe_scale_factors(s_ub[0])

            n_strips = total // strip_cols
            for step in T.Pipelined((n_strips + blocks - 1) // blocks, num_stages=stages):
                sidx = step * blocks + core
                if sidx < n_strips:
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
                            r0 = act_fn(load_bf16_f32(x_ub, pb, m16), m32)
                            r1 = act_fn(load_bf16_f32(x_ub, pb + 64, m16), m32)
                            r2 = act_fn(load_bf16_f32(x_ub, pb + 128, m16), m32)
                            r3 = act_fn(load_bf16_f32(x_ub, pb + 192, m16), m32)
                            T.simd.vsts(q_ub[pb], scale_pack_hif8_256(r0, r1, r2, r3, v_pre, v_inv, m32, m8),
                                        m8, dist="NORM_B8")
                    T.copy(q_ub[0 : strip_cols], q[off : off + strip_cols])

            done = n_strips * strip_cols
            rem = total - done
            if rem > 0:
                rx_ub = T.alloc_shared((PACK_COLS + 128,), "bfloat16")
                rq_ub = T.alloc_shared((PACK_COLS + 256,), "uint8")
                n_rem = (rem + PACK_COLS - 1) // PACK_COLS
                rsteps = (n_rem + blocks - 1) // blocks
                for rstep in T.serial(rsteps):
                    rt = rstep * blocks + core
                    if rt < n_rem:
                        rcol = rt * PACK_COLS
                        roff = done + rcol
                        rlen = rem - rcol
                        if rlen >= PACK_COLS:
                            T.copy(x[roff : roff + PACK_COLS], rx_ub[0 : PACK_COLS])
                        else:
                            with T.SimdVF():
                                z16 = T.simd.pset(16, "PAT_ALL")
                                zv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
                                for zb in range(PACK_COLS // 64):
                                    T.simd.vsts(rx_ub[zb * 64], zv, z16, dist="PK_B32")
                            for sub in range(PACK_COLS // 64):
                                if sub * 64 < rlen:
                                    T.copy(x[roff + sub * 64 : roff + sub * 64 + 64], rx_ub[sub * 64 : sub * 64 + 64])
                        with T.SimdVF():
                            rm32 = T.simd.pset(32, "PAT_ALL")
                            rm16 = T.simd.pset(16, "PAT_ALL")
                            rm8 = T.simd.pset(8, "PAT_ALL")
                            rv_pre = T.simd.vdup(pre_mul, "float32")
                            rv_inv = T.simd.vdup(inv_s, "float32")
                            r0 = act_fn(load_bf16_f32(rx_ub, 0, rm16), rm32)
                            r1 = act_fn(load_bf16_f32(rx_ub, 64, rm16), rm32)
                            r2 = act_fn(load_bf16_f32(rx_ub, 128, rm16), rm32)
                            r3 = act_fn(load_bf16_f32(rx_ub, 192, rm16), rm32)
                            T.simd.vsts(rq_ub[0], scale_pack_hif8_256(r0, r1, r2, r3, rv_pre, rv_inv, rm32, rm8),
                                        rm8, dist="NORM_B8")
                        if rlen >= PACK_COLS:
                            T.copy(rq_ub[0 : PACK_COLS], q[roff : roff + PACK_COLS])
                        else:
                            for sub in range(PACK_COLS // 64):
                                if sub * 64 < rlen:
                                    T.copy(rq_ub[sub * 64 : sub * 64 + 64], q[roff + sub * 64 : roff + sub * 64 + 64])

    return main


def hf8_gelu_tanh_dynamic_quant(k_max=MAX_K, cores=CORES):
    """Fused GeLU-tanh + dynamic per-token HiFloat8 quantization."""
    n_chunks = k_max // PACK_COLS

    @T.prim_func
    def main(qh: T.handle, sh: T.handle, xh: T.handle, rows: T.int64, cols: T.int64):
        q = T.match_buffer(qh, (rows * cols,), "uint8")
        s = T.match_buffer(sh, (rows,), "float32")
        x = T.match_buffer(xh, (rows * cols,), "bfloat16")
        blocks = T.max(T.int64(1), T.min(rows, T.int64(cores)))
        with T.Kernel(blocks) as core:
            x_ub = T.alloc_shared((k_max + 256,), "bfloat16")
            y_ub = T.alloc_shared((k_max + 256,), "float32")
            q_ub = T.alloc_shared((k_max + 256,), "uint8")
            s_ub = T.alloc_shared((64,), "float32")

            nc = T.cast((cols + PACK_COLS - 1) // PACK_COLS, "int32")
            for step in T.serial(T.ceildiv(rows, blocks)):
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
                        vz = T.simd.vdup(0, "uint32")
                        am = T.simd.alloc_local((4,), "float32")
                        am[0] = T.simd.vdup(0.0, "float32")
                        am[1] = T.simd.vdup(0.0, "float32")
                        am[2] = T.simd.vdup(0.0, "float32")
                        am[3] = T.simd.vdup(0.0, "float32")
                        for c in T.serial(nc):
                            co = c * PACK_COLS
                            y0 = gelu_tanh_f32(load_bf16_f32(x_ub, co, m16), m32)
                            y1 = gelu_tanh_f32(load_bf16_f32(x_ub, co + 64, m16), m32)
                            y2 = gelu_tanh_f32(load_bf16_f32(x_ub, co + 128, m16), m32)
                            y3 = gelu_tanh_f32(load_bf16_f32(x_ub, co + 192, m16), m32)
                            T.simd.vsts(y_ub[co], y0, m32, dist="NORM_B32")
                            T.simd.vsts(y_ub[co + 64], y1, m32, dist="NORM_B32")
                            T.simd.vsts(y_ub[co + 128], y2, m32, dist="NORM_B32")
                            T.simd.vsts(y_ub[co + 192], y3, m32, dist="NORM_B32")
                            am[0] = T.simd.vmax(am[0], T.simd.vabs(y0, m32), m32)
                            am[1] = T.simd.vmax(am[1], T.simd.vabs(y1, m32), m32)
                            am[2] = T.simd.vmax(am[2], T.simd.vabs(y2, m32), m32)
                            am[3] = T.simd.vmax(am[3], T.simd.vabs(y3, m32), m32)
                        mx = T.simd.vmax(T.simd.vmax(am[0], am[1], m32), T.simd.vmax(am[2], am[3], m32), m32)
                        amax_all = vec_amax_f32_broadcast(mx, m32)
                        v_scale, v_inv = dyn_inv_scale_vec(amax_all, m32)
                        T.simd.vscatter(v_scale, s_ub[0], vz, m_vl1)
                        for c in T.serial(nc):
                            co = c * PACK_COLS
                            r0 = T.simd.vmul(T.simd.vld(y_ub[co]), v_inv, m32)
                            r1 = T.simd.vmul(T.simd.vld(y_ub[co + 64]), v_inv, m32)
                            r2 = T.simd.vmul(T.simd.vld(y_ub[co + 128]), v_inv, m32)
                            r3 = T.simd.vmul(T.simd.vld(y_ub[co + 192]), v_inv, m32)
                            T.simd.vsts(q_ub[co], pack_hif8_256(r0, r1, r2, r3, m32, m8), m8, dist="NORM_B8")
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


def hf8_dyn_gelu_tanh_coremax(strip_cols=4096, cores=CORES, stages=2):
    """Pass-1 GeLU-tanh BF16 output + 64-core per-core amax reduction (zero V->S loop stall)."""
    packs = strip_cols // PACK_COLS

    @T.prim_func
    def main(yh: T.handle, cmh: T.handle, xh: T.handle, rows: T.int64, cols: T.int64):
        total = rows * cols
        y = T.match_buffer(yh, (total,), "bfloat16")
        core_max = T.match_buffer(cmh, (cores,), "float32")
        x = T.match_buffer(xh, (total,), "bfloat16")
        with T.Kernel(cores) as core:
            x_ub = T.alloc_shared((strip_cols + 128,), "bfloat16")
            y_ub = T.alloc_shared((strip_cols + 128,), "bfloat16")
            vmax_ub = T.alloc_shared((64,), "float32")
            T.annotate_buffer_versions({x_ub: stages, y_ub: stages, vmax_ub: 1})

            with T.SimdVF():
                m32_init = T.simd.pset(32, "PAT_ALL")
                T.simd.vsts(vmax_ub[0], T.simd.vdup(0.0, "float32"), m32_init, dist="NORM_B32")

            n_strips = total // strip_cols
            for step in T.Pipelined((n_strips + cores - 1) // cores, num_stages=stages):
                sidx = step * cores + core
                if sidx < n_strips:
                    off = sidx * strip_cols
                    T.copy(x[off : off + strip_cols], x_ub[0 : strip_cols])
                    with T.SimdVF():
                        m32 = T.simd.pset(32, "PAT_ALL")
                        m16 = T.simd.pset(16, "PAT_ALL")
                        am = T.simd.alloc_local((4,), "float32")
                        am[0] = T.simd.vld(vmax_ub[0])
                        am[1] = T.simd.vdup(0.0, "float32")
                        am[2] = T.simd.vdup(0.0, "float32")
                        am[3] = T.simd.vdup(0.0, "float32")
                        for p in range(packs):
                            pb = p * PACK_COLS
                            r0 = gelu_tanh_f32(load_bf16_f32(x_ub, pb, m16), m32)
                            r1 = gelu_tanh_f32(load_bf16_f32(x_ub, pb + 64, m16), m32)
                            r2 = gelu_tanh_f32(load_bf16_f32(x_ub, pb + 128, m16), m32)
                            r3 = gelu_tanh_f32(load_bf16_f32(x_ub, pb + 192, m16), m32)
                            store_f32_bf16(y_ub, pb, r0, m16)
                            store_f32_bf16(y_ub, pb + 64, r1, m16)
                            store_f32_bf16(y_ub, pb + 128, r2, m16)
                            store_f32_bf16(y_ub, pb + 192, r3, m16)
                            am[0] = T.simd.vmax(am[0], T.simd.vabs(r0, m32), m32)
                            am[1] = T.simd.vmax(am[1], T.simd.vabs(r1, m32), m32)
                            am[2] = T.simd.vmax(am[2], T.simd.vabs(r2, m32), m32)
                            am[3] = T.simd.vmax(am[3], T.simd.vabs(r3, m32), m32)
                        mx = T.simd.vmax(T.simd.vmax(am[0], am[1], m32), T.simd.vmax(am[2], am[3], m32), m32)
                        T.simd.vsts(vmax_ub[0], mx, m32, dist="NORM_B32")
                    T.copy(y_ub[0 : strip_cols], y[off : off + strip_cols])

            done = n_strips * strip_cols
            rem = total - done
            if rem > 0:
                rx_ub = T.alloc_shared((PACK_COLS + 128,), "bfloat16")
                ry_ub = T.alloc_shared((PACK_COLS + 128,), "bfloat16")
                n_rem = T.cast((rem + PACK_COLS - 1) // PACK_COLS, "int32")
                rsteps = T.cast((n_rem + cores - 1) // cores, "int32")
                for rstep in T.serial(rsteps):
                    rt = rstep * cores + core
                    if rt < n_rem:
                        rcol = T.cast(rt, "int64") * PACK_COLS
                        roff = done + rcol
                        rlen = rem - rcol
                        if rlen >= PACK_COLS:
                            T.copy(x[roff : roff + PACK_COLS], rx_ub[0 : PACK_COLS])
                        else:
                            with T.SimdVF():
                                z16 = T.simd.pset(16, "PAT_ALL")
                                zv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
                                for zb in range(PACK_COLS // 64):
                                    T.simd.vsts(rx_ub[zb * 64], zv, z16, dist="PK_B32")
                            for sub in range(PACK_COLS // 64):
                                if sub * 64 < rlen:
                                    T.copy(x[roff + sub * 64 : roff + sub * 64 + 64], rx_ub[sub * 64 : sub * 64 + 64])
                        with T.SimdVF():
                            rm32 = T.simd.pset(32, "PAT_ALL")
                            rm16 = T.simd.pset(16, "PAT_ALL")
                            r0 = gelu_tanh_f32(load_bf16_f32(rx_ub, 0, rm16), rm32)
                            r1 = gelu_tanh_f32(load_bf16_f32(rx_ub, 64, rm16), rm32)
                            r2 = gelu_tanh_f32(load_bf16_f32(rx_ub, 128, rm16), rm32)
                            r3 = gelu_tanh_f32(load_bf16_f32(rx_ub, 192, rm16), rm32)
                            store_f32_bf16(ry_ub, 0, r0, rm16)
                            store_f32_bf16(ry_ub, 64, r1, rm16)
                            store_f32_bf16(ry_ub, 128, r2, rm16)
                            store_f32_bf16(ry_ub, 192, r3, rm16)
                            a0 = T.simd.vmax(T.simd.vld(vmax_ub[0]), T.simd.vabs(r0, rm32), rm32)
                            mx = T.simd.vmax(
                                T.simd.vmax(a0, T.simd.vabs(r1, rm32), rm32),
                                T.simd.vmax(T.simd.vabs(r2, rm32), T.simd.vabs(r3, rm32), rm32),
                                rm32,
                            )
                            T.simd.vsts(vmax_ub[0], mx, rm32, dist="NORM_B32")
                        if rlen >= PACK_COLS:
                            T.copy(ry_ub[0 : PACK_COLS], y[roff : roff + PACK_COLS])
                        else:
                            for sub in range(PACK_COLS // 64):
                                if sub * 64 < rlen:
                                    T.copy(ry_ub[sub * 64 : sub * 64 + 64], y[roff + sub * 64 : roff + sub * 64 + 64])
            cm_out_ub = T.alloc_shared((64,), "float32")
            with T.SimdVF():
                m32 = T.simd.pset(32, "PAT_ALL")
                m_vl1 = T.simd.pset(32, "PAT_VL1")
                T.simd.vscatter(vec_amax_f32_broadcast(T.simd.vld(vmax_ub[0]), m32), cm_out_ub[0], T.simd.vdup(0, "uint32"), m_vl1)
            T.copy(cm_out_ub[0:1], core_max[core : core + 1])

    return main


def build_programs():
    yield "hf8_swiglu_dynamic_quant", hf8_swiglu_dynamic_quant()
    yield "hf8_dyn_swiglu_small", hf8_dyn_swiglu_small()
    yield "hf8_dyn_swiglu_coremax", hf8_dyn_swiglu_coremax()
    yield "hf8_gelu_tanh_dynamic_quant", hf8_gelu_tanh_dynamic_quant()
    yield "hf8_dyn_gelu_tanh_coremax", hf8_dyn_gelu_tanh_coremax()
    yield "hf8_gelu_static_quant", _make_unary_static_quant(gelu_exact_f32)
