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

"""General fused MXFP8 QKV bias + partial rotate-half RoPE + BF16 split kernel.

The FP32 accumulator ``y`` is flat row-major ``[rows, 3 * num_heads * head_dim]``
(section 0 = Q, 1 = K, 2 = V, without bias).  The output ``o`` is packed
section-major ``[3, rows, num_heads, head_dim]`` in BF16, so Python's
``packed.view(3, rows, num_heads, head_dim).unbind(0)`` yields three contiguous
``(rows, num_heads, head_dim)`` BF16 tensors.  ``num_heads``, ``head_dim``,
``rot_half`` and ``rows`` are runtime scalars; ``bias`` (BF16) is read only when
``has_bias != 0``.  Head dimensions up to ``MAX_HEAD_DIM`` and section widths up
to ``MAX_SEC`` are staged in UB.
"""

import tilelang.ascend.language as T

# Round scalar FP32 products separately (no FMA contraction) to match PyTorch rope_qk_heads bit-for-bit.
COMPILE_OPTIONS = ("-ffp-contract=off",)
CORES = 64
MAX_HEAD_DIM = 512
MAX_SEC = 4096
LANES = 64
VG = 256  # left guard (floats) before logical index 0, >= max rot_half (MAX_HEAD_DIM // 2)
ROW_ELEMS = 3 * MAX_SEC
ACC_UB_FLOATS = VG + ROW_ELEMS + 2 * VG
BIAS_UB_BF16 = ROW_ELEMS + LANES
OUT_UB_BF16 = ROW_ELEMS + 2 * VG
CS_UB_FLOATS = VG + MAX_HEAD_DIM + VG
P_UB_FLOATS = MAX_SEC + LANES


def _rope_value_vec(v_a, v_prev, v_next, c_a, c_b, s_a, s_b, m_a, m_b, m32):
    """Pure VReg RoPE select: m_a -> a*c - b*s, m_b -> b*c + a*s, else v_a (products before +/-)."""
    val_a = T.simd.vsub(T.simd.vmul(v_a, c_a, m32), T.simd.vmul(v_next, s_a, m32), m32)
    val_b = T.simd.vadd(T.simd.vmul(v_a, c_b, m32), T.simd.vmul(v_prev, s_b, m32), m32)
    picked_b = T.simd.vsel(val_b, v_a, m_b)
    return T.simd.vsel(val_a, picked_b, m_a)


def qkv_rope_split(cores=CORES, stages=2):
    """Build the general ``qkv_rope_split_bf16`` program (runtime shapes, UB caps ``MAX_HEAD_DIM``, ``MAX_SEC``)."""
    acc_n = ACC_UB_FLOATS
    b_n = BIAS_UB_BF16
    o_n = OUT_UB_BF16
    cs_n = CS_UB_FLOATS
    p_n = P_UB_FLOATS

    @T.prim_func
    def main(oh: T.handle, yh: T.handle, bh: T.handle, ch: T.handle, sh: T.handle,
             rows: T.int64, num_heads: T.int64, head_dim: T.int64, rot_half: T.int64, has_bias: T.int64):
        out = T.match_buffer(oh, (3 * rows * num_heads * head_dim,), "bfloat16")
        y = T.match_buffer(yh, (rows * 3 * num_heads * head_dim,), "float32")
        bias = T.match_buffer(bh, (3 * num_heads * head_dim,), "bfloat16")
        cos = T.match_buffer(ch, (rows * rot_half,), "float32")
        sin = T.match_buffer(sh, (rows * rot_half,), "float32")
        sec = num_heads * head_dim
        three_sec = 3 * sec
        plane = rows * sec
        nhead_vec = (head_dim + LANES - 1) // LANES
        hd32 = T.cast(head_dim, "int32")
        sec32 = T.cast(sec, "int32")
        rh32 = T.cast(rot_half, "int32")
        two_rh32 = T.cast(2 * rot_half, "int32")
        num_h32 = T.cast(num_heads, "int32")
        nhead_vec64 = hd32 // LANES
        nqk_heads = 2 * num_h32

        with T.Kernel(cores) as core:
            bias_ub = T.alloc_shared((b_n,), "bfloat16")
            acc_ub = T.alloc_shared((acc_n,), "float32")
            out_ub = T.alloc_shared((o_n,), "bfloat16")
            cos_ub = T.alloc_shared((cs_n,), "float32")
            sin_ub = T.alloc_shared((cs_n,), "float32")
            pa_ub = T.alloc_shared((p_n,), "float32")
            pb_ub = T.alloc_shared((p_n,), "float32")
            T.annotate_buffer_versions({acc_ub: stages, out_ub: stages, cos_ub: 1, sin_ub: 1})

            if has_bias != 0 and head_dim % 64 == 0 and rot_half % 16 == 0:
                T.copy(bias[0 : three_sec], bias_ub[0 : three_sec])
                for step in (T.Pipelined(T.ceildiv(rows, cores), num_stages=stages)
                             if stages > 1 else T.serial(T.ceildiv(rows, cores))):
                    row = step * cores + core
                    if row < rows:
                        y_row_off = row * three_sec
                        c_row_off = row * rot_half
                        T.copy(y[y_row_off : y_row_off + three_sec], acc_ub[VG : VG + three_sec])
                        if rot_half > 0:
                            T.copy(cos[c_row_off : c_row_off + rot_half], cos_ub[VG : VG + rot_half])
                            T.copy(sin[c_row_off : c_row_off + rot_half], sin_ub[VG : VG + rot_half])
                        with T.SimdVF():
                            m32_q = T.simd.pset(32, "PAT_ALL")
                            m16_q = T.simd.pset(16, "PAT_ALL")
                            for pq in T.serial(nhead_vec64):
                                qlocal = pq * LANES
                                vi32_q = T.simd.vci(qlocal, "int32")
                                m_aq = T.simd.vcmps(vi32_q, rh32, m32_q, op="lt")
                                m_bq = T.simd.pand(T.simd.vcmps(vi32_q, rh32, m32_q, op="ge"),
                                                   T.simd.vcmps(vi32_q, two_rh32, m32_q, op="lt"), m32_q)
                                c_aq = T.simd.vld(cos_ub[VG + qlocal])
                                s_aq = T.simd.vld(sin_ub[VG + qlocal])
                                c_bq = T.simd.vld(cos_ub[VG + qlocal - rh32])
                                s_bq = T.simd.vld(sin_ub[VG + qlocal - rh32])
                                for hq in T.serial(nqk_heads):
                                    qoff = hq * hd32 + qlocal
                                    v_aq = T.simd.vadd(
                                        T.simd.vld(acc_ub[VG + qoff]),
                                        T.simd.vcvt(T.simd.vld(bias_ub[qoff], dist="UNPK_B16"),
                                                    "float32", m16_q, part=0), m32_q)
                                    v_nq = T.simd.vadd(
                                        T.simd.vld(acc_ub[VG + qoff + rh32]),
                                        T.simd.vcvt(T.simd.vld(bias_ub[qoff + rh32], dist="UNPK_B16"),
                                                    "float32", m16_q, part=0), m32_q)
                                    v_pq = T.simd.vadd(
                                        T.simd.vld(acc_ub[VG + qoff - rh32]),
                                        T.simd.vcvt(T.simd.vld(bias_ub[qoff - rh32], dist="UNPK_B16"),
                                                    "float32", m16_q, part=0), m32_q)
                                    res_q = _rope_value_vec(v_aq, v_pq, v_nq, c_aq, c_bq, s_aq, s_bq,
                                                            m_aq, m_bq, m32_q)
                                    T.simd.vsts(out_ub[qoff],
                                                T.simd.vcvt(res_q, "bfloat16", m16_q, round="ROUND_R"),
                                                m16_q, dist="PK_B32")
                            for hv in T.serial(num_h32):
                                for pv in T.serial(nhead_vec64):
                                    vv_off = 2 * sec32 + hv * hd32 + pv * LANES
                                    vv_val = T.simd.vadd(
                                        T.simd.vld(acc_ub[VG + vv_off]),
                                        T.simd.vcvt(T.simd.vld(bias_ub[vv_off], dist="UNPK_B16"),
                                                    "float32", m16_q, part=0), m32_q)
                                    T.simd.vsts(out_ub[vv_off],
                                                T.simd.vcvt(vv_val, "bfloat16", m16_q, round="ROUND_R"),
                                                m16_q, dist="PK_B32")

                        o_row_base = row * sec
                        T.copy(out_ub[0 : sec], out[o_row_base : o_row_base + sec])
                        T.copy(out_ub[sec : 2 * sec], out[plane + o_row_base : plane + o_row_base + sec])
                        T.copy(out_ub[2 * sec : 3 * sec],
                               out[2 * plane + o_row_base : 2 * plane + o_row_base + sec])

            elif has_bias == 0 and head_dim % 64 == 0 and rot_half % 8 == 0:
                for step in (T.Pipelined(T.ceildiv(rows, cores), num_stages=stages)
                             if stages > 1 else T.serial(T.ceildiv(rows, cores))):
                    row0 = step * cores + core
                    if row0 < rows:
                        y_row_off0 = row0 * three_sec
                        c_row_off0 = row0 * rot_half
                        T.copy(y[y_row_off0 : y_row_off0 + three_sec], acc_ub[VG : VG + three_sec])
                        if rot_half > 0:
                            T.copy(cos[c_row_off0 : c_row_off0 + rot_half], cos_ub[VG : VG + rot_half])
                            T.copy(sin[c_row_off0 : c_row_off0 + rot_half], sin_ub[VG : VG + rot_half])
                        with T.SimdVF():
                            m32_z = T.simd.pset(32, "PAT_ALL")
                            m16_z = T.simd.pset(16, "PAT_ALL")
                            for pz in T.serial(nhead_vec64):
                                zlocal = pz * LANES
                                vi32_z = T.simd.vci(zlocal, "int32")
                                m_az = T.simd.vcmps(vi32_z, rh32, m32_z, op="lt")
                                m_bz = T.simd.pand(T.simd.vcmps(vi32_z, rh32, m32_z, op="ge"),
                                                   T.simd.vcmps(vi32_z, two_rh32, m32_z, op="lt"), m32_z)
                                c_az = T.simd.vld(cos_ub[VG + zlocal])
                                s_az = T.simd.vld(sin_ub[VG + zlocal])
                                c_bz = T.simd.vld(cos_ub[VG + zlocal - rh32])
                                s_bz = T.simd.vld(sin_ub[VG + zlocal - rh32])
                                for hz in T.serial(nqk_heads):
                                    zoff = hz * hd32 + zlocal
                                    v_az = T.simd.vld(acc_ub[VG + zoff])
                                    v_nz = T.simd.vld(acc_ub[VG + zoff + rh32])
                                    v_pz = T.simd.vld(acc_ub[VG + zoff - rh32])
                                    res_z = _rope_value_vec(v_az, v_pz, v_nz, c_az, c_bz, s_az, s_bz,
                                                            m_az, m_bz, m32_z)
                                    T.simd.vsts(out_ub[zoff],
                                                T.simd.vcvt(res_z, "bfloat16", m16_z, round="ROUND_R"),
                                                m16_z, dist="PK_B32")
                            for hzv in T.serial(num_h32):
                                for pzv in T.serial(nhead_vec64):
                                    zvo = 2 * sec32 + hzv * hd32 + pzv * LANES
                                    zv_val = T.simd.vld(acc_ub[VG + zvo])
                                    T.simd.vsts(out_ub[zvo],
                                                T.simd.vcvt(zv_val, "bfloat16", m16_z, round="ROUND_R"),
                                                m16_z, dist="PK_B32")

                        o_row_base0 = row0 * sec
                        T.copy(out_ub[0 : sec], out[o_row_base0 : o_row_base0 + sec])
                        T.copy(out_ub[sec : 2 * sec], out[plane + o_row_base0 : plane + o_row_base0 + sec])
                        T.copy(out_ub[2 * sec : 3 * sec],
                               out[2 * plane + o_row_base0 : 2 * plane + o_row_base0 + sec])

            else:
                # General elementwise / per-section path for irregular head_dim or rot_half.
                total_sec_work = rows * 3
                nsec_vec = (sec + LANES - 1) // LANES
                for step in T.serial(T.ceildiv(total_sec_work, cores)):
                    wid = step * cores + core
                    if wid < total_sec_work:
                        row = wid // 3
                        s_idx = wid % 3
                        y_off = (row * 3 + s_idx) * sec
                        o_off = s_idx * plane + row * sec
                        c_off = row * rot_half
                        T.copy(y[y_off : y_off + sec], acc_ub[VG : VG + sec])
                        if has_bias != 0:
                            b_off = s_idx * sec
                            T.copy(bias[b_off : b_off + sec], bias_ub[0 : sec])
                            with T.SimdVF():
                                m32_b = T.simd.pset(32, "PAT_ALL")
                                m16_b = T.simd.pset(16, "PAT_ALL")
                                for bi in T.serial(nsec_vec):
                                    bv_off = bi * LANES
                                    by_v = T.simd.vld(acc_ub[VG + bv_off])
                                    bb_v = T.simd.vcvt(T.simd.vld(bias_ub[bv_off], dist="UNPK_B16"),
                                                       "float32", m16_b, part=0)
                                    T.simd.vsts(acc_ub[VG + bv_off], T.simd.vadd(by_v, bb_v, m32_b),
                                                m32_b, dist="NORM_B32")

                        if s_idx < 2 and rot_half > 0:
                            T.copy(cos[c_off : c_off + rot_half], cos_ub[VG : VG + rot_half])
                            T.copy(sin[c_off : c_off + rot_half], sin_ub[VG : VG + rot_half])
                            if head_dim % 8 == 0 and rot_half % 8 == 0:
                                with T.SimdVF():
                                    m32_s = T.simd.pset(32, "PAT_ALL")
                                    m16_s = T.simd.pset(16, "PAT_ALL")
                                    rh_s = T.cast(rot_half, "int32")
                                    two_rh_s = T.cast(2 * rot_half, "int32")
                                    for hs in T.serial(num_heads):
                                        hs_base = hs * head_dim
                                        for ps in T.serial(nhead_vec):
                                            slocal = ps * LANES
                                            soff = hs_base + slocal
                                            vi32_s = T.simd.vci(T.cast(slocal, "int32"), "int32")
                                            m_as = T.simd.vcmps(vi32_s, rh_s, m32_s, op="lt")
                                            m_bs = T.simd.pand(T.simd.vcmps(vi32_s, rh_s, m32_s, op="ge"),
                                                               T.simd.vcmps(vi32_s, two_rh_s, m32_s, op="lt"), m32_s)
                                            v_as = T.simd.vld(acc_ub[VG + soff])
                                            v_ns = T.simd.vld(acc_ub[VG + soff + rot_half])
                                            v_ps = T.simd.vld(acc_ub[VG + soff - rot_half])
                                            c_as = T.simd.vld(cos_ub[VG + slocal])
                                            s_as = T.simd.vld(sin_ub[VG + slocal])
                                            c_bs = T.simd.vld(cos_ub[VG + slocal - rot_half])
                                            s_bs = T.simd.vld(sin_ub[VG + slocal - rot_half])
                                            res_s = _rope_value_vec(v_as, v_ps, v_ns, c_as, c_bs, s_as, s_bs,
                                                                    m_as, m_bs, m32_s)
                                            T.simd.vsts(out_ub[soff],
                                                        T.simd.vcvt(res_s, "bfloat16", m16_s, round="ROUND_R"),
                                                        m16_s, dist="PK_B32")
                            else:
                                # Two single-multiply passes into UB prevent CCE FMA contraction; SIMD vadd rounds once.
                                neg_z = T.reinterpret("float32", T.uint32(0x80000000))
                                for jpa in T.serial(sec):
                                    lja = jpa % head_dim
                                    if lja < rot_half:
                                        pa_ub[jpa] = acc_ub[VG + jpa] * cos_ub[VG + lja]
                                        pb_ub[jpa] = (-acc_ub[VG + jpa + rot_half]) * sin_ub[VG + lja]
                                    elif lja < 2 * rot_half:
                                        pa_ub[jpa] = acc_ub[VG + jpa] * cos_ub[VG + lja - rot_half]
                                        pb_ub[jpa] = acc_ub[VG + jpa - rot_half] * sin_ub[VG + lja - rot_half]
                                    else:
                                        pa_ub[jpa] = acc_ub[VG + jpa]
                                        pb_ub[jpa] = neg_z
                                with T.SimdVF():
                                    m32_c = T.simd.pset(32, "PAT_ALL")
                                    m16_c = T.simd.pset(16, "PAT_ALL")
                                    for pcs in T.serial(nsec_vec):
                                        rc_off = pcs * LANES
                                        pa_v = T.simd.vld(pa_ub[rc_off])
                                        pb_v = T.simd.vld(pb_ub[rc_off])
                                        rc_v = T.simd.vadd(pa_v, pb_v, m32_c)
                                        T.simd.vsts(out_ub[rc_off],
                                                    T.simd.vcvt(rc_v, "bfloat16", m16_c, round="ROUND_R"),
                                                    m16_c, dist="PK_B32")
                        else:
                            with T.SimdVF():
                                m16_v = T.simd.pset(16, "PAT_ALL")
                                for pvv in T.serial(nsec_vec):
                                    vv_off2 = pvv * LANES
                                    vv_val2 = T.simd.vld(acc_ub[VG + vv_off2])
                                    T.simd.vsts(out_ub[vv_off2],
                                                T.simd.vcvt(vv_val2, "bfloat16", m16_v, round="ROUND_R"),
                                                m16_v, dist="PK_B32")
                        T.copy(out_ub[0 : sec], out[o_off : o_off + sec])

    return main


def build_programs():
    yield "qkv_rope_split_bf16", qkv_rope_split()
