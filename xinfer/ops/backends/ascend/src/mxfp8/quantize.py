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

"""Shared-scale 1x128 MXFP8 quantization of BF16 or FP32 rows.

Runtime contract:
- ``q`` (``uint8``): flat ``(rows * k,)`` E4M3 bytes, written only inside ``[0, rows * k)``.
- ``s`` (``uint32``): scale words at flat index ``r * n_groups + g`` where
  ``n_groups = ceildiv(k, 128)``. Each word is ``e * 0x01010101`` (scale byte ``e``
  repeated four times, matching the CANN ``[M, K/64, 2]`` byte order when ``k % 128 == 0``).
  No word outside ``[0, rows * n_groups)`` is ever written.
- ``x`` (``bfloat16`` or ``float32`` per factory): row-major rows of stride ``ldx >= k``
  elements with ``k % 32 == 0``, ``k >= 32``, ``rows >= 1``, and 32-byte-aligned row starts
  (``ldx`` a multiple of 32 elements).

Math: exact ``reference.e8m0_ceil`` per 128-column group with columns ``>= k`` treated
as ``0.0`` (partial last 128-groups compute ``amax`` over real columns only).
Contiguous group-aligned inputs (``ldx == k`` and ``k % 128 == 0``) run a flat linear
pipelined strip loop whose group indices never cross rows; arbitrary strides and
partial 128-groups run a per-row 256-column general loop. Pure helpers return vector
values only; all memory operations stay in ``main``.
"""

import tilelang.ascend.language as T

CORES = 64
GROUP = 128
PACK_COLS = 256
STRIP_COLS = 2048
STAGES_STRIP = 3


def _load_bf16_f32(buf, idx, m16):
    return T.simd.vcvt(T.simd.vld(buf[idx], dist="UNPK_B16"), "float32", m16, part=0)


def _load_x_f32(buf, idx, m16, is_bf16):
    if is_bf16:
        return _load_bf16_f32(buf, idx, m16)
    return T.simd.vld(buf[idx])


def _group_amax(v0, v1, m32):
    """Max of absolute values over two 64-lane halves (one group), broadcast to lanes."""
    u0 = T.reinterpret("uint32x64", T.simd.vabs(v0, m32))
    u1 = T.reinterpret("uint32x64", T.simd.vabs(v1, m32))
    mxu = T.simd.vmax(u0, u1, m32)
    d1 = T.simd.vcgmax(mxu, m32)
    d2 = T.simd.vcgmax(d1, m32)
    return T.simd.vdupv(d2, m32)


def _e8m0_ceil_bits(amax_u, m32):
    """Biased E8M0 exponent from FP32 bit patterns (e8m0_ceil), as uint32 lanes."""
    exp_v = T.simd.vand(T.simd.vshrs(amax_u, 23, m32), T.simd.vdup(0xFF, "uint32"), m32)
    mant_v = T.simd.vand(amax_u, T.simd.vdup(0x7FFFFF, "uint32"), m32)
    exp_i = T.reinterpret("int32x64", exp_v)
    mant_i = T.reinterpret("int32x64", mant_v)
    gt75 = T.simd.vcmp(mant_i, T.simd.vdup(0x600000, "int32"), m32, "gt")
    is_inf = T.simd.vcmp(exp_i, T.simd.vdup(255, "int32"), m32, "eq")
    b0 = T.simd.vadds(exp_i, -8, m32)
    b1 = T.simd.vadds(b0, 1, m32)
    biased = T.simd.vmaxs(T.simd.vmins(T.simd.vsel(b1, b0, gt75), 254, m32), 0, m32)
    return T.reinterpret("uint32x64", T.simd.vsel(T.simd.vdup(255, "int32"), biased, is_inf))


def _inv_and_post(e_u32, m32):
    """Reciprocal scale factor and subnormal-safe post multiplier for 2^(127 - e)."""
    ecl = T.simd.vmin(e_u32, T.simd.vdup(253, "uint32"), m32)
    inv_f = T.reinterpret("float32x64", T.simd.vshls(T.simd.vsub(T.simd.vdup(254, "uint32"), ecl, m32), 23, m32))
    post1 = T.simd.vsel(T.simd.vdup(0.5, "float32"), T.simd.vdup(1.0, "float32"),
                        T.simd.vcmp(e_u32, T.simd.vdup(254, "uint32"), m32, "eq"))
    post_f = T.simd.vsel(T.simd.vdup(0.25, "float32"), post1,
                         T.simd.vcmp(e_u32, T.simd.vdup(255, "uint32"), m32, "eq"))
    return inv_f, post_f


def _erep_word(e_u32, m32):
    """Replicate the E8M0 byte into all four bytes of a uint32 word."""
    return T.simd.vmul(e_u32, T.simd.vdup(0x01010101, "uint32"), m32)


def _scaled_clamp(v, inv, post, m32):
    qv = T.simd.vmul(T.simd.vmul(v, inv, m32), post, m32)
    isn = T.simd.vcmp(qv, qv, m32, "ne")
    c = T.simd.vmax(T.simd.vmin(qv, T.simd.vdup(448.0, "float32"), m32),
                    T.simd.vdup(-448.0, "float32"), m32)
    return T.simd.vsel(qv, c, isn)


def _pack_groups_bytes(s0, s1, s2, s3, m32, m8):
    """Quantize two 64-lane pairs to FP8 E4M3 (RNE, saturating) and pack 256 bytes."""
    pr_a = T.simd.vdintlv(s0, s1)
    pr_b = T.simd.vdintlv(s2, s3)
    e01, o01 = T.simd.pair_get(pr_a, 0), T.simd.pair_get(pr_a, 1)
    e23, o23 = T.simd.pair_get(pr_b, 0), T.simd.pair_get(pr_b, 1)
    pr_c = T.simd.vdintlv(e01, e23)
    pr_d = T.simd.vdintlv(o01, o23)
    q0, q2 = T.simd.pair_get(pr_c, 0), T.simd.pair_get(pr_c, 1)
    q1, q3 = T.simd.pair_get(pr_d, 0), T.simd.pair_get(pr_d, 1)
    fp0 = T.simd.vcvt(q0, "float8_e4m3", m32, round="ROUND_R", sat=True, part=0)
    fp1 = T.simd.vcvt(q1, "float8_e4m3", m32, round="ROUND_R", sat=True, part=1)
    fp2 = T.simd.vcvt(q2, "float8_e4m3", m32, round="ROUND_R", sat=True, part=2)
    fp3 = T.simd.vcvt(q3, "float8_e4m3", m32, round="ROUND_R", sat=True, part=3)
    o_0 = T.simd.vor(T.reinterpret("uint8x256", fp0), T.reinterpret("uint8x256", fp1), m8)
    o_1 = T.simd.vor(T.reinterpret("uint8x256", fp2), T.reinterpret("uint8x256", fp3), m8)
    return T.simd.vor(o_0, o_1, m8)


def _quant_two_groups(ra0, ra1, rb0, rb1, m32, m8):
    """Quantize two 128-element groups; return (packed_256B_bytes, erep_a, erep_b)."""
    ea = _e8m0_ceil_bits(_group_amax(ra0, ra1, m32), m32)
    eb = _e8m0_ceil_bits(_group_amax(rb0, rb1, m32), m32)
    inv_a, post_a = _inv_and_post(ea, m32)
    inv_b, post_b = _inv_and_post(eb, m32)
    q_bytes = _pack_groups_bytes(
        _scaled_clamp(ra0, inv_a, post_a, m32), _scaled_clamp(ra1, inv_a, post_a, m32),
        _scaled_clamp(rb0, inv_b, post_b, m32), _scaled_clamp(rb1, inv_b, post_b, m32),
        m32, m8,
    )
    return q_bytes, _erep_word(ea, m32), _erep_word(eb, m32)


def mx_quant(in_dtype="bfloat16", strip_cols=STRIP_COLS, cores=CORES, stages=STAGES_STRIP):
    """1x128 MXFP8 quantization of BF16 (default) or FP32 rows."""
    is_bf16 = in_dtype == "bfloat16"
    packs = strip_cols // PACK_COLS
    s_words = strip_cols // GROUP

    @T.prim_func
    def main(qh: T.handle, sh: T.handle, xh: T.handle, rows: T.int64, k: T.int64, ldx: T.int64):
        q = T.match_buffer(qh, (rows * k,), "uint8")
        s = T.match_buffer(sh, (rows * (k // 32),), "uint32")
        x = T.match_buffer(xh, (rows * ldx,), in_dtype)
        with T.Kernel(cores) as core:
            x_ub = T.alloc_shared((strip_cols + 128,), in_dtype)
            q_ub = T.alloc_shared((strip_cols + 256,), "uint8")
            s_ub = T.alloc_shared((s_words + 64,), "uint32")
            T.annotate_buffer_versions({x_ub: stages, q_ub: stages, s_ub: stages})

            flag_loc = T.alloc_local((1,), "int32")
            flag_loc[0] = 0
            k_rem128 = k - (k // GROUP) * GROUP
            if ldx == k:
                if k_rem128 == 0:
                    flag_loc[0] = 1

            if flag_loc[0] == 1:
                # Flat linear full strips: group indices never cross rows when k % 128 == 0.
                total_elems = rows * k
                n_strips = total_elems // strip_cols
                for step in T.Pipelined((n_strips + cores - 1) // cores, num_stages=stages):
                    sidx = step * cores + core
                    if sidx < n_strips:
                        off = sidx * strip_cols
                        soff = sidx * s_words
                        T.copy(x[off : off + strip_cols], x_ub[0 : strip_cols])
                        with T.SimdVF():
                            m32 = T.simd.pset(32, "PAT_ALL")
                            m16 = T.simd.pset(16, "PAT_ALL")
                            m_vl1 = T.simd.pset(32, "PAT_VL1")
                            vzero_u = T.simd.vdup(0, "uint32")
                            m8 = T.simd.pset(8, "PAT_ALL")
                            for p in range(packs):
                                p_base = p * PACK_COLS
                                ra0 = _load_x_f32(x_ub, p_base, m16, is_bf16)
                                ra1 = _load_x_f32(x_ub, p_base + 64, m16, is_bf16)
                                rb0 = _load_x_f32(x_ub, p_base + 128, m16, is_bf16)
                                rb1 = _load_x_f32(x_ub, p_base + 192, m16, is_bf16)
                                qb, ea, eb = _quant_two_groups(ra0, ra1, rb0, rb1, m32, m8)
                                T.simd.vscatter(ea, s_ub[p * 2], vzero_u, m_vl1)
                                T.simd.vscatter(eb, s_ub[p * 2 + 1], vzero_u, m_vl1)
                                T.simd.vsts(q_ub[p_base], qb, m8, dist="NORM_B8")
                        T.copy(q_ub[0 : strip_cols], q[off : off + strip_cols])
                        T.copy(s_ub[0 : s_words], s[soff : soff + s_words])

                # Flat remainder (< strip_cols elements, an exact multiple of 128).
                done_e = n_strips * strip_cols
                rem_e = total_elems - done_e
                if rem_e > 0:
                    rx_ub = T.alloc_shared((strip_cols // 4 + 128,), in_dtype)
                    rq_ub = T.alloc_shared((strip_cols // 2 + 256,), "uint8")
                    rs_ub = T.alloc_shared((strip_cols // GROUP + 64,), "uint32")
                    nrp32 = T.cast((rem_e + PACK_COLS - 1) // PACK_COLS, "int32")
                    nrsteps = T.cast(((rem_e + PACK_COLS - 1) // PACK_COLS + cores - 1) // cores, "int32")
                    for rstep in T.serial(nrsteps):
                        rt32 = rstep * cores + core
                        if rt32 < nrp32:
                            rcol = T.cast(rt32, "int64") * PACK_COLS
                            roff = done_e + rcol
                            rs_gm = (done_e // GROUP) + T.cast(rt32, "int64") * 2
                            if rcol + PACK_COLS <= rem_e:
                                T.copy(x[roff : roff + PACK_COLS], rx_ub[0 : PACK_COLS])
                            else:
                                with T.SimdVF():
                                    rz16 = T.simd.pset(16, "PAT_ALL")
                                    rz32 = T.simd.pset(32, "PAT_ALL")
                                    if is_bf16:
                                        rzv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
                                        for zb in range(PACK_COLS // 64):
                                            T.simd.vsts(rx_ub[zb * 64], rzv, rz16, dist="PK_B32")
                                    else:
                                        rzf = T.simd.vdup(0.0, "float32")
                                        for zf in range(PACK_COLS // 64):
                                            T.simd.vsts(rx_ub[zf * 64], rzf, rz32, dist="NORM_B32")
                                T.copy(x[roff : roff + GROUP], rx_ub[0 : GROUP])
                            with T.SimdVF():
                                rm32 = T.simd.pset(32, "PAT_ALL")
                                rm16 = T.simd.pset(16, "PAT_ALL")
                                rm_vl1 = T.simd.pset(32, "PAT_VL1")
                                rvz = T.simd.vdup(0, "uint32")
                                rm8 = T.simd.pset(8, "PAT_ALL")
                                rra0 = _load_x_f32(rx_ub, 0, rm16, is_bf16)
                                rra1 = _load_x_f32(rx_ub, 64, rm16, is_bf16)
                                rrb0 = _load_x_f32(rx_ub, 128, rm16, is_bf16)
                                rrb1 = _load_x_f32(rx_ub, 192, rm16, is_bf16)
                                rqb, rea, reb = _quant_two_groups(rra0, rra1, rrb0, rrb1, rm32, rm8)
                                T.simd.vscatter(rea, rs_ub[0], rvz, rm_vl1)
                                T.simd.vscatter(reb, rs_ub[1], rvz, rm_vl1)
                                T.simd.vsts(rq_ub[0], rqb, rm8, dist="NORM_B8")
                            if rcol + PACK_COLS <= rem_e:
                                T.copy(rq_ub[0 : PACK_COLS], q[roff : roff + PACK_COLS])
                                s[rs_gm] = rs_ub[0]
                                s[rs_gm + 1] = rs_ub[1]
                            else:
                                T.copy(rq_ub[0 : GROUP], q[roff : roff + GROUP])
                                s[rs_gm] = rs_ub[0]
            else:
                # General per-row loop for arbitrary ldx >= k and k % 32 == 0 (partial 128-groups).
                bx_ub = T.alloc_shared((PACK_COLS + 128,), in_dtype)
                bq_ub = T.alloc_shared((PACK_COLS + 256,), "uint8")
                bs_ub = T.alloc_shared((64,), "uint32")
                ng64 = (k + GROUP - 1) // GROUP
                ng32 = T.cast(ng64, "int32")
                np32 = T.cast((k + PACK_COLS - 1) // PACK_COLS, "int32")
                row_steps = T.cast((rows + cores - 1) // cores, "int32")
                rows32 = T.cast(rows, "int32")
                for rstep in T.serial(row_steps):
                    brow32 = rstep * cores + core
                    if brow32 < rows32:
                        brow = T.cast(brow32, "int64")
                        bx_row = brow * ldx
                        bq_row = brow * k
                        bs_row = brow * ng64
                        for bp in T.serial(np32):
                            bcol = T.cast(bp, "int64") * PACK_COLS
                            bx_off = bx_row + bcol
                            bq_off = bq_row + bcol
                            brem = k - bcol
                            if bcol + PACK_COLS <= k:
                                T.copy(x[bx_off : bx_off + PACK_COLS], bx_ub[0 : PACK_COLS])
                            else:
                                with T.SimdVF():
                                    bz16 = T.simd.pset(16, "PAT_ALL")
                                    bz32 = T.simd.pset(32, "PAT_ALL")
                                    if is_bf16:
                                        bzv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
                                        for zb in range(PACK_COLS // 64):
                                            T.simd.vsts(bx_ub[zb * 64], bzv, bz16, dist="PK_B32")
                                    else:
                                        bzf = T.simd.vdup(0.0, "float32")
                                        for zf in range(PACK_COLS // 64):
                                            T.simd.vsts(bx_ub[zf * 64], bzf, bz32, dist="NORM_B32")
                                for bs in range(PACK_COLS // 32):
                                    if bs * 32 < brem:
                                        T.copy(x[bx_off + bs * 32 : bx_off + bs * 32 + 32],
                                               bx_ub[bs * 32 : bs * 32 + 32])
                            with T.SimdVF():
                                bm32 = T.simd.pset(32, "PAT_ALL")
                                bm16 = T.simd.pset(16, "PAT_ALL")
                                bm_vl1 = T.simd.pset(32, "PAT_VL1")
                                bvz = T.simd.vdup(0, "uint32")
                                bm8 = T.simd.pset(8, "PAT_ALL")
                                bra0 = _load_x_f32(bx_ub, 0, bm16, is_bf16)
                                bra1 = _load_x_f32(bx_ub, 64, bm16, is_bf16)
                                brb0 = _load_x_f32(bx_ub, 128, bm16, is_bf16)
                                brb1 = _load_x_f32(bx_ub, 192, bm16, is_bf16)
                                bqb, bea, beb = _quant_two_groups(bra0, bra1, brb0, brb1, bm32, bm8)
                                T.simd.vscatter(bea, bs_ub[0], bvz, bm_vl1)
                                T.simd.vscatter(beb, bs_ub[1], bvz, bm_vl1)
                                T.simd.vsts(bq_ub[0], bqb, bm8, dist="NORM_B8")
                            if bcol + PACK_COLS <= k:
                                T.copy(bq_ub[0 : PACK_COLS], q[bq_off : bq_off + PACK_COLS])
                            else:
                                for bs in range(PACK_COLS // 32):
                                    if bs * 32 < brem:
                                        T.copy(bq_ub[bs * 32 : bs * 32 + 32],
                                               q[bq_off + bs * 32 : bq_off + bs * 32 + 32])
                            bp2 = bp * 2
                            if bp2 < ng32:
                                s[bs_row + T.cast(bp2, "int64")] = bs_ub[0]
                            if bp2 + 1 < ng32:
                                s[bs_row + T.cast(bp2 + 1, "int64")] = bs_ub[1]
    return main


def build_programs():
    yield "mx_quant", mx_quant("bfloat16")
    yield "mx_quant_fp32", mx_quant("float32")
