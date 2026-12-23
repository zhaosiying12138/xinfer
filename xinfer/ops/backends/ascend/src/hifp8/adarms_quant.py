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

"""Fused TileLang AdaRMSNorm + HiFloat8 quantization kernels for Ascend 950DT.

Kernels (general runtime ``(batch_b, seq_l, d)`` with ``d % 64 == 0`` and ``d <= 4096``):
- ``hf8_modulated_rmsnorm_quant``
- ``hf8_gated_residual_modulated_rmsnorm_quant``
- ``hf8_double_adarmsnorm_gated_residual_quant``
"""

from pathlib import Path

import tilelang.ascend.language as T

from hifp8._common import (
    CORES,
    PACK_COLS,
    dyn_inv_scale_vec,
    load_bf16_f32,
    pack_hif8_256,
    rms_inv_denom,
    safe_scale_factors,
    scale_pack_hif8_256,
    store_f32_bf16,
    vdup_f32_bits,
    vec_amax_f32_broadcast,
)

_HERE = Path(__file__).resolve().parent

COMPILE_OPTIONS = (f"-I{_HERE}",)

STATIC_ASCENDC = {
    "hf8_gated_residual_modulated_rmsnorm_quant": str(
        _HERE / "hf8_gated_residual_modulated_rmsnorm_quant.asc"
    ),
    "hf8_double_adarmsnorm_gated_residual_quant": str(
        _HERE / "hf8_double_adarmsnorm_gated_residual_quant.asc"
    ),
}

MAX_D = 4096
MAX_B = 64


@T.macro
def _load_f32_chunks(src, off, dst, count, n_chunks):
    T.copy(src[off : off + count], dst[0 : count])


@T.macro
def _load_bf16_padded(src, off, dst, d, n_chunks):
    d_rem = d - (d // PACK_COLS) * PACK_COLS
    if d_rem != 0:
        last_b = (d // PACK_COLS) * PACK_COLS
        with T.SimdVF():
            z16 = T.simd.pset(16, "PAT_ALL")
            zv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
            for zb in range(PACK_COLS // 64):
                T.simd.vsts(dst[last_b + zb * 64], zv, z16, dist="PK_B32")
    T.copy(src[off : off + d], dst[0 : d])


@T.macro
def _store_chunks(src, dst, off, d, n_chunks):
    T.copy(src[0 : d], dst[off : off + d])


def hf8_modulated_rmsnorm_quant(d_max=MAX_D, cores=CORES):
    """Fused ``modulated_rms_norm`` + static/dynamic-per-token HiFloat8 quantization."""
    n_chunks = d_max // PACK_COLS
    n_mod_chunks = (3 * d_max) // PACK_COLS

    @T.prim_func
    def main(qh: T.handle, soh: T.handle, gh: T.handle, xh: T.handle, mh: T.handle,
             pmh: T.handle, prh: T.handle, sih: T.handle,
             eps_bits: T.int64, inv_d_bits: T.int64, batch_b: T.int64, seq_l: T.int64,
             cols_d: T.int64, is_static: T.int64, has_pinned: T.int64):
        total_rows = batch_b * seq_l
        q_out = T.match_buffer(qh, (total_rows * cols_d,), "uint8")
        s_out = T.match_buffer(soh, (total_rows,), "float32")
        gate_out = T.match_buffer(gh, (total_rows * cols_d,), "bfloat16")
        x_in = T.match_buffer(xh, (total_rows * cols_d,), "bfloat16")
        mod_in = T.match_buffer(mh, (batch_b * 3 * cols_d,), "float32")
        pmod_in = T.match_buffer(pmh, (batch_b * 3 * cols_d,), "float32")
        prows_in = T.match_buffer(prh, (MAX_B,), "int32")
        s_in = T.match_buffer(sih, (1,), "float32")
        eps = T.reinterpret("float32", T.cast(eps_bits, "uint32"))
        inv_d = T.reinterpret("float32", T.cast(inv_d_bits, "uint32"))

        blocks = T.max(T.int64(1), T.min(total_rows, T.int64(cores)))
        with T.Kernel(blocks) as core:
            mod_ub = T.alloc_shared((3 * d_max + 256,), "float32")
            x_ub = T.alloc_shared((d_max + 256,), "bfloat16")
            yf_ub = T.alloc_shared((d_max + 256,), "float32")
            g_ub = T.alloc_shared((d_max + 256,), "bfloat16")
            q_ub = T.alloc_shared((d_max + 256,), "uint8")
            s_ub = T.alloc_shared((64,), "float32")
            pr_ub = T.alloc_shared((MAX_B,), "int32")

            s_ub[1] = T.float32(1.0)
            s_ub[2] = T.float32(0.0)
            if is_static != 0:
                T.copy(s_in[0:1], s_ub[0:1])
                pm, iv = safe_scale_factors(s_ub[0])
                s_ub[1] = pm
                s_ub[2] = iv
            pm_val = s_ub[1]
            iv_val = s_ub[2]
            if has_pinned != 0:
                T.copy(prows_in[0 : batch_b], pr_ub[0 : batch_b])

            nc = T.cast((cols_d + PACK_COLS - 1) // PACK_COLS, "int32")
            d32 = T.cast(cols_d, "int32")
            cur_b = T.alloc_local((1,), "int64")
            cur_pin = T.alloc_local((1,), "int32")
            cur_b[0] = T.int64(-1)
            cur_pin[0] = T.int32(-1)

            for step in T.serial(T.ceildiv(total_rows, blocks)):
                r = step * blocks + core
                if r < total_rows:
                    r32 = T.cast(r, "int32")
                    l32 = T.cast(seq_l, "int32")
                    b = T.cast(r32 // l32, "int64")
                    l_idx = T.cast(r32 % l32, "int64")
                    use_pin = T.if_then_else(has_pinned != 0, T.if_then_else(l_idx < T.cast(pr_ub[b], "int64"), T.int32(1), T.int32(0)), T.int32(0))
                    if b != cur_b[0] or use_pin != cur_pin[0]:
                        m_off = b * (3 * cols_d)
                        if use_pin != 0:
                            _load_f32_chunks(pmod_in, m_off, mod_ub, 3 * cols_d, n_mod_chunks)
                        else:
                            _load_f32_chunks(mod_in, m_off, mod_ub, 3 * cols_d, n_mod_chunks)
                        cur_b[0] = b
                        cur_pin[0] = use_pin

                    row_off = r * cols_d
                    _load_bf16_padded(x_in, row_off, x_ub, cols_d, n_chunks)
                    write_gate = T.if_then_else(has_pinned != 0, T.int32(1), T.if_then_else(l_idx == 0, T.int32(1), T.int32(0)))
                    with T.SimdVF():
                        m32 = T.simd.pset(32, "PAT_ALL")
                        m16 = T.simd.pset(16, "PAT_ALL")
                        m8 = T.simd.pset(8, "PAT_ALL")
                        m_vl1 = T.simd.pset(32, "PAT_VL1")
                        vz = T.simd.vdup(0, "uint32")
                        v_one = T.simd.vdup(1.0, "float32")
                        v_eps = vdup_f32_bits(eps_bits)
                        v_invd = vdup_f32_bits(inv_d_bits)
                        acc = T.simd.alloc_local((4,), "float32")
                        am = T.simd.alloc_local((4,), "float32")
                        for j in range(4):
                            acc[j] = T.simd.vdup(0.0, "float32")
                            am[j] = T.simd.vdup(0.0, "float32")
                        for c in T.serial(nc):
                            co = c * PACK_COLS
                            v0 = load_bf16_f32(x_ub, co, m16)
                            v1 = load_bf16_f32(x_ub, co + 64, m16)
                            v2 = load_bf16_f32(x_ub, co + 128, m16)
                            v3 = load_bf16_f32(x_ub, co + 192, m16)
                            acc[0] = T.simd.vadd(acc[0], T.simd.vmul(v0, v0, m32), m32)
                            acc[1] = T.simd.vadd(acc[1], T.simd.vmul(v1, v1, m32), m32)
                            acc[2] = T.simd.vadd(acc[2], T.simd.vmul(v2, v2, m32), m32)
                            acc[3] = T.simd.vadd(acc[3], T.simd.vmul(v3, v3, m32), m32)
                        inv_rms = rms_inv_denom(acc[0], acc[1], acc[2], acc[3], m32, v_invd, v_eps, v_one)
                        if is_static != 0:
                            v_pre = T.simd.vdup(pm_val, "float32")
                            v_inv = T.simd.vdup(iv_val, "float32")
                            for c in T.serial(nc):
                                co = c * PACK_COLS
                                y0 = T.simd.vadd(T.simd.vmul(T.simd.vmul(load_bf16_f32(x_ub, co, m16), inv_rms, m32), T.simd.vadd(v_one, T.simd.vld(mod_ub[co]), m32), m32), T.simd.vld(mod_ub[d32 + co]), m32)
                                y1 = T.simd.vadd(T.simd.vmul(T.simd.vmul(load_bf16_f32(x_ub, co + 64, m16), inv_rms, m32), T.simd.vadd(v_one, T.simd.vld(mod_ub[co + 64]), m32), m32), T.simd.vld(mod_ub[d32 + co + 64]), m32)
                                y2 = T.simd.vadd(T.simd.vmul(T.simd.vmul(load_bf16_f32(x_ub, co + 128, m16), inv_rms, m32), T.simd.vadd(v_one, T.simd.vld(mod_ub[co + 128]), m32), m32), T.simd.vld(mod_ub[d32 + co + 128]), m32)
                                y3 = T.simd.vadd(T.simd.vmul(T.simd.vmul(load_bf16_f32(x_ub, co + 192, m16), inv_rms, m32), T.simd.vadd(v_one, T.simd.vld(mod_ub[co + 192]), m32), m32), T.simd.vld(mod_ub[d32 + co + 192]), m32)
                                T.simd.vsts(q_ub[co], scale_pack_hif8_256(y0, y1, y2, y3, v_pre, v_inv, m32, m8), m8, dist="NORM_B8")
                                store_f32_bf16(g_ub, co, T.simd.vld(mod_ub[2 * d32 + co]), m16)
                                store_f32_bf16(g_ub, co + 64, T.simd.vld(mod_ub[2 * d32 + co + 64]), m16)
                                store_f32_bf16(g_ub, co + 128, T.simd.vld(mod_ub[2 * d32 + co + 128]), m16)
                                store_f32_bf16(g_ub, co + 192, T.simd.vld(mod_ub[2 * d32 + co + 192]), m16)
                        else:
                            for c in T.serial(nc):
                                co = c * PACK_COLS
                                y0 = T.simd.vadd(T.simd.vmul(T.simd.vmul(load_bf16_f32(x_ub, co, m16), inv_rms, m32), T.simd.vadd(v_one, T.simd.vld(mod_ub[co]), m32), m32), T.simd.vld(mod_ub[d32 + co]), m32)
                                y1 = T.simd.vadd(T.simd.vmul(T.simd.vmul(load_bf16_f32(x_ub, co + 64, m16), inv_rms, m32), T.simd.vadd(v_one, T.simd.vld(mod_ub[co + 64]), m32), m32), T.simd.vld(mod_ub[d32 + co + 64]), m32)
                                y2 = T.simd.vadd(T.simd.vmul(T.simd.vmul(load_bf16_f32(x_ub, co + 128, m16), inv_rms, m32), T.simd.vadd(v_one, T.simd.vld(mod_ub[co + 128]), m32), m32), T.simd.vld(mod_ub[d32 + co + 128]), m32)
                                y3 = T.simd.vadd(T.simd.vmul(T.simd.vmul(load_bf16_f32(x_ub, co + 192, m16), inv_rms, m32), T.simd.vadd(v_one, T.simd.vld(mod_ub[co + 192]), m32), m32), T.simd.vld(mod_ub[d32 + co + 192]), m32)
                                T.simd.vsts(yf_ub[co], y0, m32, dist="NORM_B32")
                                T.simd.vsts(yf_ub[co + 64], y1, m32, dist="NORM_B32")
                                T.simd.vsts(yf_ub[co + 128], y2, m32, dist="NORM_B32")
                                T.simd.vsts(yf_ub[co + 192], y3, m32, dist="NORM_B32")
                                am[0] = T.simd.vmax(am[0], T.simd.vabs(y0, m32), m32)
                                am[1] = T.simd.vmax(am[1], T.simd.vabs(y1, m32), m32)
                                am[2] = T.simd.vmax(am[2], T.simd.vabs(y2, m32), m32)
                                am[3] = T.simd.vmax(am[3], T.simd.vabs(y3, m32), m32)
                                store_f32_bf16(g_ub, co, T.simd.vld(mod_ub[2 * d32 + co]), m16)
                                store_f32_bf16(g_ub, co + 64, T.simd.vld(mod_ub[2 * d32 + co + 64]), m16)
                                store_f32_bf16(g_ub, co + 128, T.simd.vld(mod_ub[2 * d32 + co + 128]), m16)
                                store_f32_bf16(g_ub, co + 192, T.simd.vld(mod_ub[2 * d32 + co + 192]), m16)
                            mx = T.simd.vmax(T.simd.vmax(am[0], am[1], m32), T.simd.vmax(am[2], am[3], m32), m32)
                            v_scale, v_inv = dyn_inv_scale_vec(vec_amax_f32_broadcast(mx, m32), m32)
                            T.simd.vscatter(v_scale, s_ub[0], vz, m_vl1)
                            for c in T.serial(nc):
                                co = c * PACK_COLS
                                r0 = T.simd.vmul(T.simd.vld(yf_ub[co]), v_inv, m32)
                                r1 = T.simd.vmul(T.simd.vld(yf_ub[co + 64]), v_inv, m32)
                                r2 = T.simd.vmul(T.simd.vld(yf_ub[co + 128]), v_inv, m32)
                                r3 = T.simd.vmul(T.simd.vld(yf_ub[co + 192]), v_inv, m32)
                                T.simd.vsts(q_ub[co], pack_hif8_256(r0, r1, r2, r3, m32, m8), m8, dist="NORM_B8")
                    if is_static == 0:
                        T.copy(s_ub[0:1], s_out[r : r + 1])
                    _store_chunks(q_ub, q_out, row_off, cols_d, n_chunks)
                    if write_gate != 0:
                        g_off = T.if_then_else(has_pinned != 0, row_off, b * cols_d)
                        _store_chunks(g_ub, gate_out, g_off, cols_d, n_chunks)

    return main


def build_programs():
    yield "hf8_modulated_rmsnorm_quant", hf8_modulated_rmsnorm_quant()
