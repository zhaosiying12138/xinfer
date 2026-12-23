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

"""Fused TileLang GDN gated-RMSNorm + HiFloat8 quantization epilogue for Ascend 950DT.

Computes per-(token, head) ``w * rmsnorm(x) * silu(z)`` and emits either static
per-tensor HiFloat8 bytes (``emit_q != 0``) or BF16 (``emit_q == 0``).
Uses a register-only 3-stage pipelined token-major fast path for ``dv == 128``
(``hv * dv <= 4096``, ``% 256 == 0``) and a general static-chunked fallback for any
``dv % 64 == 0`` (``dv <= 512``), any ``hv``, and any ``z_stride >= hv * dv``.
"""

import tilelang.ascend.language as T

from hifp8._common import (
    CORES,
    PACK_COLS,
    load_bf16_f32,
    rms_inv_denom,
    safe_scale_factors,
    scale_pack_hif8_256,
    silu_mul_f32,
    store_f32_bf16,
    vdup_f32_bits,
)

MAX_DV = 512
MAX_CDIM = 4096
FAST_CDIM = 2048


def _head128_norm_gate(tx_ub, tz_ub, co, w0, w1, v_invd, v_eps, v_one, m32, m16):
    x0 = load_bf16_f32(tx_ub, co, m16)
    x1 = load_bf16_f32(tx_ub, co + 64, m16)
    ss = T.simd.vadd(T.simd.vmul(x0, x0, m32), T.simd.vmul(x1, x1, m32), m32)
    tot = T.simd.vdupv(T.simd.vcadd(ss, m32), m32)
    inv_r = T.simd.vdiv(
        v_one,
        T.simd.vsqrt(T.simd.vadd(T.simd.vmul(tot, v_invd, m32), v_eps, m32), m32, precision="ftz_true"),
        m32,
        precision="ftz_true",
    )
    y0 = silu_mul_f32(load_bf16_f32(tz_ub, co, m16), T.simd.vmul(T.simd.vmul(x0, inv_r, m32), w0, m32), m32)
    y1 = silu_mul_f32(load_bf16_f32(tz_ub, co + 64, m16), T.simd.vmul(T.simd.vmul(x1, inv_r, m32), w1, m32), m32)
    return y0, y1


def hf8_gdr_gate_rmsnorm_quant(dv_max=MAX_DV, cores=CORES, stages=2):
    """Fused per-head GDN RMSNorm * SiLU(z) + optional static HiFloat8 quantization."""
    n_chunks = dv_max // PACK_COLS
    c_chunks = MAX_CDIM // PACK_COLS

    @T.prim_func
    def main(qh: T.handle, bfh: T.handle, xh: T.handle, zh: T.handle, wh: T.handle, sh: T.handle,
             eps_bits: T.int64, inv_dv_bits: T.int64, tokens: T.int64, hv: T.int64,
             dv: T.int64, z_stride: T.int64, emit_q: T.int64):
        c_dim = hv * dv
        q_out = T.match_buffer(qh, (tokens * c_dim,), "uint8")
        bf_out = T.match_buffer(bfh, (tokens * c_dim,), "bfloat16")
        x_in = T.match_buffer(xh, (tokens * c_dim,), "bfloat16")
        z_in = T.match_buffer(zh, (tokens * z_stride,), "bfloat16")
        w_in = T.match_buffer(wh, (dv,), "float32")
        s_in = T.match_buffer(sh, (1,), "float32")

        blocks = T.max(T.int64(1), T.min(tokens, T.int64(cores)))
        with T.Kernel(blocks) as core:
            w_ub = T.alloc_shared((dv_max + 256,), "float32")
            s_ub = T.alloc_shared((64,), "float32")
            for b in range(n_chunks):
                if b * PACK_COLS < dv:
                    if b * PACK_COLS + PACK_COLS <= dv:
                        T.copy(w_in[b * PACK_COLS : b * PACK_COLS + PACK_COLS],
                               w_ub[b * PACK_COLS : b * PACK_COLS + PACK_COLS])
                    else:
                        with T.SimdVF():
                            m32z = T.simd.pset(32, "PAT_ALL")
                            zv = T.simd.vdup(0.0, "float32")
                            for zb in range(PACK_COLS // 64):
                                T.simd.vsts(w_ub[b * PACK_COLS + zb * 64], zv, m32z, dist="NORM_B32")
                        for sub in range(PACK_COLS // 64):
                            if b * PACK_COLS + sub * 64 < dv:
                                so = b * PACK_COLS + sub * 64
                                T.copy(w_in[so : so + 64], w_ub[so : so + 64])

            s_ub[1] = T.float32(1.0)
            s_ub[2] = T.float32(0.0)
            if emit_q != 0:
                T.copy(s_in[0:1], s_ub[0:1])
                pm, iv = safe_scale_factors(s_ub[0])
                s_ub[1] = pm
                s_ub[2] = iv
            pm_val = s_ub[1]
            iv_val = s_ub[2]

            c_rem256 = c_dim - (c_dim // PACK_COLS) * PACK_COLS
            c_packs = T.cast(c_dim // PACK_COLS, "int32")

            if dv == 128 and c_dim <= MAX_CDIM and c_rem256 == 0:
                tx_ub = T.alloc_shared((MAX_CDIM + 128,), "bfloat16")
                tz_ub = T.alloc_shared((MAX_CDIM + 128,), "bfloat16")
                if emit_q != 0:
                    tq_ub = T.alloc_shared((MAX_CDIM + 256,), "uint8")
                    T.annotate_buffer_versions({tx_ub: stages, tz_ub: stages, tq_ub: stages})
                    for step in T.Pipelined(T.ceildiv(tokens, blocks), num_stages=stages):
                        tok = step * blocks + core
                        if tok < tokens:
                            x_off = tok * c_dim
                            z_off = tok * z_stride
                            if c_dim == FAST_CDIM:
                                T.copy(x_in[x_off : x_off + FAST_CDIM], tx_ub[0 : FAST_CDIM])
                                T.copy(z_in[z_off : z_off + FAST_CDIM], tz_ub[0 : FAST_CDIM])
                            else:
                                for b in range(c_chunks):
                                    bo = b * PACK_COLS
                                    if bo < c_dim:
                                        T.copy(x_in[x_off + bo : x_off + bo + PACK_COLS], tx_ub[bo : bo + PACK_COLS])
                                        T.copy(z_in[z_off + bo : z_off + bo + PACK_COLS], tz_ub[bo : bo + PACK_COLS])
                            with T.SimdVF():
                                m32 = T.simd.pset(32, "PAT_ALL")
                                m16 = T.simd.pset(16, "PAT_ALL")
                                m8 = T.simd.pset(8, "PAT_ALL")
                                v_one = T.simd.vdup(1.0, "float32")
                                v_eps = vdup_f32_bits(eps_bits)
                                v_invd = vdup_f32_bits(inv_dv_bits)
                                v_pre = T.simd.vdup(pm_val, "float32")
                                v_inv = T.simd.vdup(iv_val, "float32")
                                w0 = T.simd.vld(w_ub[0])
                                w1 = T.simd.vld(w_ub[64])
                                for c in T.serial(c_packs):
                                    co = c * PACK_COLS
                                    y0, y1 = _head128_norm_gate(tx_ub, tz_ub, co, w0, w1, v_invd, v_eps, v_one, m32, m16)
                                    y2, y3 = _head128_norm_gate(
                                        tx_ub, tz_ub, co + 128, w0, w1, v_invd, v_eps, v_one, m32, m16
                                    )
                                    qb = scale_pack_hif8_256(y0, y1, y2, y3, v_pre, v_inv, m32, m8)
                                    T.simd.vsts(tq_ub[co], qb, m8, dist="NORM_B8")
                            if c_dim == FAST_CDIM:
                                T.copy(tq_ub[0 : FAST_CDIM], q_out[x_off : x_off + FAST_CDIM])
                            else:
                                for b in range(c_chunks):
                                    bo = b * PACK_COLS
                                    if bo < c_dim:
                                        T.copy(tq_ub[bo : bo + PACK_COLS], q_out[x_off + bo : x_off + bo + PACK_COLS])
                else:
                    tbf_ub = T.alloc_shared((MAX_CDIM + 128,), "bfloat16")
                    T.annotate_buffer_versions({tx_ub: stages, tz_ub: stages, tbf_ub: stages})
                    for step in T.Pipelined(T.ceildiv(tokens, blocks), num_stages=stages):
                        tok = step * blocks + core
                        if tok < tokens:
                            x_off = tok * c_dim
                            z_off = tok * z_stride
                            if c_dim == FAST_CDIM:
                                T.copy(x_in[x_off : x_off + FAST_CDIM], tx_ub[0 : FAST_CDIM])
                                T.copy(z_in[z_off : z_off + FAST_CDIM], tz_ub[0 : FAST_CDIM])
                            else:
                                for b in range(c_chunks):
                                    bo = b * PACK_COLS
                                    if bo < c_dim:
                                        T.copy(x_in[x_off + bo : x_off + bo + PACK_COLS], tx_ub[bo : bo + PACK_COLS])
                                        T.copy(z_in[z_off + bo : z_off + bo + PACK_COLS], tz_ub[bo : bo + PACK_COLS])
                            with T.SimdVF():
                                m32 = T.simd.pset(32, "PAT_ALL")
                                m16 = T.simd.pset(16, "PAT_ALL")
                                v_one = T.simd.vdup(1.0, "float32")
                                v_eps = vdup_f32_bits(eps_bits)
                                v_invd = vdup_f32_bits(inv_dv_bits)
                                w0 = T.simd.vld(w_ub[0])
                                w1 = T.simd.vld(w_ub[64])
                                for c in T.serial(c_packs):
                                    co = c * PACK_COLS
                                    y0, y1 = _head128_norm_gate(tx_ub, tz_ub, co, w0, w1, v_invd, v_eps, v_one, m32, m16)
                                    y2, y3 = _head128_norm_gate(
                                        tx_ub, tz_ub, co + 128, w0, w1, v_invd, v_eps, v_one, m32, m16
                                    )
                                    store_f32_bf16(tbf_ub, co, y0, m16)
                                    store_f32_bf16(tbf_ub, co + 64, y1, m16)
                                    store_f32_bf16(tbf_ub, co + 128, y2, m16)
                                    store_f32_bf16(tbf_ub, co + 192, y3, m16)
                            if c_dim == FAST_CDIM:
                                T.copy(tbf_ub[0 : FAST_CDIM], bf_out[x_off : x_off + FAST_CDIM])
                            else:
                                for b in range(c_chunks):
                                    bo = b * PACK_COLS
                                    if bo < c_dim:
                                        T.copy(tbf_ub[bo : bo + PACK_COLS], bf_out[x_off + bo : x_off + bo + PACK_COLS])
            else:
                x_ub = T.alloc_shared((dv_max + 256,), "bfloat16")
                z_ub = T.alloc_shared((dv_max + 256,), "bfloat16")
                bf_ub = T.alloc_shared((dv_max + 256,), "bfloat16")
                q_ub = T.alloc_shared((dv_max + 256,), "uint8")
                total_work = tokens * hv
                hv32 = T.cast(hv, "int32")
                nc = T.cast((dv + PACK_COLS - 1) // PACK_COLS, "int32")
                for step in T.serial(T.ceildiv(total_work, blocks)):
                    wid = step * blocks + core
                    if wid < total_work:
                        w32 = T.cast(wid, "int32")
                        tok = T.cast(w32 // hv32, "int64")
                        h = T.cast(w32 % hv32, "int64")
                        x_off = tok * c_dim + h * dv
                        z_off = tok * z_stride + h * dv
                        for b in range(n_chunks):
                            bo = b * PACK_COLS
                            if bo < dv:
                                if bo + PACK_COLS <= dv:
                                    T.copy(x_in[x_off + bo : x_off + bo + PACK_COLS], x_ub[bo : bo + PACK_COLS])
                                    T.copy(z_in[z_off + bo : z_off + bo + PACK_COLS], z_ub[bo : bo + PACK_COLS])
                                else:
                                    with T.SimdVF():
                                        z16 = T.simd.pset(16, "PAT_ALL")
                                        zv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
                                        for zb in range(PACK_COLS // 64):
                                            T.simd.vsts(x_ub[bo + zb * 64], zv, z16, dist="PK_B32")
                                            T.simd.vsts(z_ub[bo + zb * 64], zv, z16, dist="PK_B32")
                                    for sub in range(PACK_COLS // 64):
                                        if bo + sub * 64 < dv:
                                            so = bo + sub * 64
                                            T.copy(x_in[x_off + so : x_off + so + 64], x_ub[so : so + 64])
                                            T.copy(z_in[z_off + so : z_off + so + 64], z_ub[so : so + 64])
                        with T.SimdVF():
                            m32 = T.simd.pset(32, "PAT_ALL")
                            m16 = T.simd.pset(16, "PAT_ALL")
                            m8 = T.simd.pset(8, "PAT_ALL")
                            v_one = T.simd.vdup(1.0, "float32")
                            v_eps = vdup_f32_bits(eps_bits)
                            v_invd = vdup_f32_bits(inv_dv_bits)
                            v_pre = T.simd.vdup(pm_val, "float32")
                            v_inv = T.simd.vdup(iv_val, "float32")
                            acc = T.simd.alloc_local((4,), "float32")
                            for j in range(4):
                                acc[j] = T.simd.vdup(0.0, "float32")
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
                            for c in T.serial(nc):
                                co = c * PACK_COLS
                                n0 = T.simd.vmul(T.simd.vmul(load_bf16_f32(x_ub, co, m16), inv_rms, m32), T.simd.vld(w_ub[co]), m32)
                                n1 = T.simd.vmul(T.simd.vmul(load_bf16_f32(x_ub, co + 64, m16), inv_rms, m32), T.simd.vld(w_ub[co + 64]), m32)
                                n2 = T.simd.vmul(T.simd.vmul(load_bf16_f32(x_ub, co + 128, m16), inv_rms, m32), T.simd.vld(w_ub[co + 128]), m32)
                                n3 = T.simd.vmul(T.simd.vmul(load_bf16_f32(x_ub, co + 192, m16), inv_rms, m32), T.simd.vld(w_ub[co + 192]), m32)
                                y0 = silu_mul_f32(load_bf16_f32(z_ub, co, m16), n0, m32)
                                y1 = silu_mul_f32(load_bf16_f32(z_ub, co + 64, m16), n1, m32)
                                y2 = silu_mul_f32(load_bf16_f32(z_ub, co + 128, m16), n2, m32)
                                y3 = silu_mul_f32(load_bf16_f32(z_ub, co + 192, m16), n3, m32)
                                if emit_q != 0:
                                    T.simd.vsts(q_ub[co], scale_pack_hif8_256(y0, y1, y2, y3, v_pre, v_inv, m32, m8), m8, dist="NORM_B8")
                                else:
                                    store_f32_bf16(bf_ub, co, y0, m16)
                                    store_f32_bf16(bf_ub, co + 64, y1, m16)
                                    store_f32_bf16(bf_ub, co + 128, y2, m16)
                                    store_f32_bf16(bf_ub, co + 192, y3, m16)
                        for b in range(n_chunks):
                            bo = b * PACK_COLS
                            if bo < dv:
                                if bo + PACK_COLS <= dv:
                                    if emit_q != 0:
                                        T.copy(q_ub[bo : bo + PACK_COLS], q_out[x_off + bo : x_off + bo + PACK_COLS])
                                    else:
                                        T.copy(bf_ub[bo : bo + PACK_COLS], bf_out[x_off + bo : x_off + bo + PACK_COLS])
                                else:
                                    for sub in range(PACK_COLS // 64):
                                        if bo + sub * 64 < dv:
                                            so = bo + sub * 64
                                            if emit_q != 0:
                                                T.copy(q_ub[so : so + 64], q_out[x_off + so : x_off + so + 64])
                                            else:
                                                T.copy(bf_ub[so : so + 64], bf_out[x_off + so : x_off + so + 64])

    return main


def build_programs():
    yield "hf8_gdr_gate_rmsnorm_quant", hf8_gdr_gate_rmsnorm_quant()
