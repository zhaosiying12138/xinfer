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

"""Zero-centered (add-)RMSNorm and 1x128 MXFP8 shared-scale quantization.

Runtime contract:
- ``x`` and ``res`` (``bfloat16``): row-major rows of stride ``ldx >= k`` elements.
- ``out_s`` (``bfloat16``): contiguous ``(rows * k,)`` sum output equal to BF16(``x + res``)
  when ``add_residual != 0`` and BF16(``x``) otherwise.
- ``gamma`` (``float32``): contiguous ``(k,)`` precomputed ``(1 + weight).float()`` vector.
- ``q`` (``uint8``): contiguous ``(rows * k,)`` E4M3 bytes of the BF16-rounded normalized stream.
- ``s`` (``uint32``): scale words at flat index ``r * n_groups + g`` where
  ``n_groups = ceildiv(k, 128)``, each ``e * 0x01010101``. No word outside
  ``[0, rows * n_groups)`` is written.
- ``eps_bits`` / ``inv_k_bits``: IEEE-754 bit patterns of FP32 ``eps`` and ``1 / k`` packed in
  int64 scalars. ``k`` is any multiple of 32 with ``32 <= k <= MAX_K`` (default 8192); partial
  256-element chunks and partial 128-groups are zero-padded inside UB.

Math (matches ``reference.zero_centered_rms_norm_quantize`` and
``reference.add_zero_centered_rms_norm_quantize`` on BF16 inputs):
``v = x_f32 + res_f32`` (or ``x_f32``), ``inv_rms = 1 / sqrt(sum(v*v) * inv_k + eps)``,
``normed_bf16 = bf16(v * inv_rms * gamma)`` (one BF16 rounding), then 1x128 ``e8m0_ceil``
quantization of the FP32-widened ``normed_bf16``.

Pure helpers return vector values only; all memory operations stay in ``main``.
"""

import tilelang.ascend.language as T

CORES = 64
GROUP = 128
PACK_COLS = 256
CHUNK = 256
MAX_K = 8192
STAGES_NORM = 2


def _load_bf16_f32(buf, idx, m16):
    return T.simd.vcvt(T.simd.vld(buf[idx], dist="UNPK_B16"), "float32", m16, part=0)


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


def _norm_bf16_f32(a, inv_rms, w, m32, m16):
    """Scale by inv_rms and gamma, round once to BF16, then widen back to FP32 for quantization."""
    prod = T.simd.vmul(T.simd.vmul(a, inv_rms, m32), w, m32)
    n = T.simd.vcvt(prod, "bfloat16", round="ROUND_R")
    return T.simd.vcvt(n, "float32", m16, part=0)


def _rms_inv_denom(acc, m32, v_invk, v_eps, v_one):
    sm01 = T.simd.vadd(acc[0], acc[1], m32)
    sm23 = T.simd.vadd(acc[2], acc[3], m32)
    smsum = T.simd.vadd(sm01, sm23, m32)
    total = T.simd.vdupv(T.simd.vcadd(smsum, m32), m32)
    denom = T.simd.vadd(T.simd.vmul(total, v_invk, m32), v_eps, m32)
    sq = T.simd.vsqrt(denom, m32, precision="ftz_true")
    return T.simd.vdiv(v_one, sq, m32, precision="ftz_true")


def zc_rmsnorm_mx_quant(k_max=MAX_K, cores=CORES, stages=STAGES_NORM):
    """Fused zero-centered (add-)RMSNorm + 1x128 MXFP8 quantization for ``32 <= k <= k_max``."""
    ub_pad_bf16 = 128
    n_chunks = k_max // CHUNK
    s_max_words = k_max // GROUP

    @T.prim_func
    def main(qh: T.handle, sh: T.handle, oh: T.handle, xh: T.handle, rh: T.handle, wh: T.handle,
             eps_bits: T.int64, inv_k_bits: T.int64, rows: T.int64, k: T.int64, ldx: T.int64,
             add_residual: T.int64):
        q = T.match_buffer(qh, (rows * k,), "uint8")
        s = T.match_buffer(sh, (rows * (k // 32),), "uint32")
        out_s = T.match_buffer(oh, (rows * k,), "bfloat16")
        x = T.match_buffer(xh, (rows * ldx,), "bfloat16")
        res = T.match_buffer(rh, (rows * ldx,), "bfloat16")
        gamma = T.match_buffer(wh, (k,), "float32")
        eps = T.reinterpret("float32", T.cast(eps_bits, "uint32"))
        inv_k = T.reinterpret("float32", T.cast(inv_k_bits, "uint32"))

        with T.Kernel(cores) as core:
            w_ub = T.alloc_shared((k_max + 64,), "float32")
            # Preload gamma (1 + weight) once per core, zero-padding its tail past k.
            for b in range(n_chunks):
                if b * CHUNK < k:
                    if b * CHUNK + CHUNK <= k:
                        T.copy(gamma[b * CHUNK : b * CHUNK + CHUNK], w_ub[b * CHUNK : b * CHUNK + CHUNK])
                    else:
                        with T.SimdVF():
                            wz_m32 = T.simd.pset(32, "PAT_ALL")
                            wz_v = T.simd.vdup(0.0, "float32")
                            for z in range(CHUNK // 64):
                                T.simd.vsts(w_ub[b * CHUNK + z * 64], wz_v, wz_m32, dist="NORM_B32")
                        for ws in range(CHUNK // 32):
                            if b * CHUNK + ws * 32 < k:
                                wg_off = b * CHUNK + ws * 32
                                T.copy(gamma[wg_off : wg_off + 32], w_ub[wg_off : wg_off + 32])

            k_rem1024 = k - (k // 1024) * 1024
            if k_rem1024 == 0:
                # Fast path for k % 1024 == 0: straight-line pipelined loop with single-site
                # inner T.serial T.copy chunks so AutoSchedule multi-buffers UB stages.
                fx_ub = T.alloc_shared((k_max + ub_pad_bf16,), "bfloat16")
                fr_ub = T.alloc_shared((k_max + ub_pad_bf16,), "bfloat16")
                fos_ub = T.alloc_shared((k_max + ub_pad_bf16,), "bfloat16")
                fq_ub = T.alloc_shared((k_max + 256,), "uint8")
                fs_ub = T.alloc_shared((s_max_words + 64,), "uint32")
                T.annotate_buffer_versions({fx_ub: stages, fr_ub: stages, fos_ub: stages, fq_ub: stages, fs_ub: stages})
                n1024 = T.cast(k // 1024, "int32")
                n_groups = k // GROUP
                rscale = T.cast(add_residual, "float32")
                for step in T.Pipelined(T.ceildiv(rows, cores), num_stages=stages):
                    row = step * cores + core
                    if row < rows:
                        row_x = row * ldx
                        row_o = row * k
                        for db in T.serial(n1024):
                            d_gm = T.cast(db, "int64") * 1024
                            d_ub = db * 1024
                            T.copy(x[row_x + d_gm : row_x + d_gm + 1024], fx_ub[d_ub : d_ub + 1024])
                            T.copy(res[row_x + d_gm : row_x + d_gm + 1024], fr_ub[d_ub : d_ub + 1024])
                        with T.SimdVF():
                            m32 = T.simd.pset(32, "PAT_ALL")
                            m16 = T.simd.pset(16, "PAT_ALL")
                            m8 = T.simd.pset(8, "PAT_ALL")
                            m_vl1 = T.simd.pset(32, "PAT_VL1")
                            v_one = T.simd.vdup(1.0, "float32")
                            v_eps = T.simd.vdup(eps, "float32")
                            v_invk = T.simd.vdup(inv_k, "float32")
                            v_rs = T.simd.vdup(rscale, "float32")
                            vzero_u = T.simd.vdup(0, "uint32")
                            acc = T.simd.alloc_local((4,), "float32")
                            acc[0] = T.simd.vdup(0.0, "float32")
                            acc[1] = T.simd.vdup(0.0, "float32")
                            acc[2] = T.simd.vdup(0.0, "float32")
                            acc[3] = T.simd.vdup(0.0, "float32")
                            n_c = T.cast(k // CHUNK, "int32")
                            for c in T.serial(n_c):
                                c_off = c * CHUNK
                                x0 = _load_bf16_f32(fx_ub, c_off, m16)
                                x1 = _load_bf16_f32(fx_ub, c_off + 64, m16)
                                x2 = _load_bf16_f32(fx_ub, c_off + 128, m16)
                                x3 = _load_bf16_f32(fx_ub, c_off + 192, m16)
                                r0 = T.simd.vmul(_load_bf16_f32(fr_ub, c_off, m16), v_rs, m32)
                                r1 = T.simd.vmul(_load_bf16_f32(fr_ub, c_off + 64, m16), v_rs, m32)
                                r2 = T.simd.vmul(_load_bf16_f32(fr_ub, c_off + 128, m16), v_rs, m32)
                                r3 = T.simd.vmul(_load_bf16_f32(fr_ub, c_off + 192, m16), v_rs, m32)
                                v0 = T.simd.vadd(x0, r0, m32)
                                v1 = T.simd.vadd(x1, r1, m32)
                                v2 = T.simd.vadd(x2, r2, m32)
                                v3 = T.simd.vadd(x3, r3, m32)
                                T.simd.vsts(fos_ub[c_off], T.simd.vcvt(v0, "bfloat16", round="ROUND_R"),
                                            m16, dist="PK_B32")
                                T.simd.vsts(fos_ub[c_off + 64], T.simd.vcvt(v1, "bfloat16", round="ROUND_R"),
                                            m16, dist="PK_B32")
                                T.simd.vsts(fos_ub[c_off + 128], T.simd.vcvt(v2, "bfloat16", round="ROUND_R"),
                                            m16, dist="PK_B32")
                                T.simd.vsts(fos_ub[c_off + 192], T.simd.vcvt(v3, "bfloat16", round="ROUND_R"),
                                            m16, dist="PK_B32")
                                acc[0] = T.simd.vadd(acc[0], T.simd.vmul(v0, v0, m32), m32)
                                acc[1] = T.simd.vadd(acc[1], T.simd.vmul(v1, v1, m32), m32)
                                acc[2] = T.simd.vadd(acc[2], T.simd.vmul(v2, v2, m32), m32)
                                acc[3] = T.simd.vadd(acc[3], T.simd.vmul(v3, v3, m32), m32)
                            inv_rms = _rms_inv_denom(acc, m32, v_invk, v_eps, v_one)
                            for g in T.serial(n_c):
                                g_base = g * CHUNK
                                gx0 = _load_bf16_f32(fx_ub, g_base, m16)
                                gx1 = _load_bf16_f32(fx_ub, g_base + 64, m16)
                                gx2 = _load_bf16_f32(fx_ub, g_base + 128, m16)
                                gx3 = _load_bf16_f32(fx_ub, g_base + 192, m16)
                                gr0 = T.simd.vmul(_load_bf16_f32(fr_ub, g_base, m16), v_rs, m32)
                                gr1 = T.simd.vmul(_load_bf16_f32(fr_ub, g_base + 64, m16), v_rs, m32)
                                gr2 = T.simd.vmul(_load_bf16_f32(fr_ub, g_base + 128, m16), v_rs, m32)
                                gr3 = T.simd.vmul(_load_bf16_f32(fr_ub, g_base + 192, m16), v_rs, m32)
                                w0 = T.simd.vld(w_ub[g_base])
                                w1 = T.simd.vld(w_ub[g_base + 64])
                                w2 = T.simd.vld(w_ub[g_base + 128])
                                w3 = T.simd.vld(w_ub[g_base + 192])
                                a0 = T.simd.vadd(gx0, gr0, m32)
                                a1 = T.simd.vadd(gx1, gr1, m32)
                                a2 = T.simd.vadd(gx2, gr2, m32)
                                a3 = T.simd.vadd(gx3, gr3, m32)
                                ra0 = _norm_bf16_f32(a0, inv_rms, w0, m32, m16)
                                ra1 = _norm_bf16_f32(a1, inv_rms, w1, m32, m16)
                                rb0 = _norm_bf16_f32(a2, inv_rms, w2, m32, m16)
                                rb1 = _norm_bf16_f32(a3, inv_rms, w3, m32, m16)
                                q_bytes, ea, eb = _quant_two_groups(ra0, ra1, rb0, rb1, m32, m8)
                                T.simd.vscatter(ea, fs_ub[g * 2], vzero_u, m_vl1)
                                T.simd.vscatter(eb, fs_ub[g * 2 + 1], vzero_u, m_vl1)
                                T.simd.vsts(fq_ub[g_base], q_bytes, m8, dist="NORM_B8")
                        for ob in T.serial(n1024):
                            o_off = T.cast(ob, "int64") * 1024
                            o_ub = ob * 1024
                            T.copy(fq_ub[o_ub : o_ub + 1024], q[row_o + o_off : row_o + o_off + 1024])
                            T.copy(fos_ub[o_ub : o_ub + 1024], out_s[row_o + o_off : row_o + o_off + 1024])
                            s_gm_w = row * n_groups + T.cast(ob, "int64") * 8
                            s_ub_w = ob * 8
                            T.copy(fs_ub[s_ub_w : s_ub_w + 8], s[s_gm_w : s_gm_w + 8])
            else:
                # General path for any k % 32 == 0 (partial 256 chunks and partial 128-groups).
                x_ub = T.alloc_shared((k_max + ub_pad_bf16,), "bfloat16")
                r_ub = T.alloc_shared((k_max + ub_pad_bf16,), "bfloat16")
                os_ub = T.alloc_shared((k_max + ub_pad_bf16,), "bfloat16")
                q_ub = T.alloc_shared((k_max + 256,), "uint8")
                s_ub = T.alloc_shared((s_max_words + 64,), "uint32")
                T.annotate_buffer_versions({x_ub: 1, r_ub: 1, os_ub: 1, q_ub: 1, s_ub: 1})
                n_groups = T.ceildiv(k, GROUP)
                n_c = T.cast(T.ceildiv(k, CHUNK), "int32")
                for step in T.Pipelined(T.ceildiv(rows, cores), num_stages=1):
                    row = step * cores + core
                    if row < rows:
                        x_gm = row * ldx
                        o_gm = row * k
                        s_gm_row = row * n_groups
                        for b in range(n_chunks):
                            if b * CHUNK < k:
                                if b * CHUNK + CHUNK <= k:
                                    T.copy(x[x_gm + b * CHUNK : x_gm + b * CHUNK + CHUNK],
                                           x_ub[b * CHUNK : b * CHUNK + CHUNK])
                                    if add_residual != 0:
                                        T.copy(res[x_gm + b * CHUNK : x_gm + b * CHUNK + CHUNK],
                                               r_ub[b * CHUNK : b * CHUNK + CHUNK])
                                else:
                                    with T.SimdVF():
                                        tz16 = T.simd.pset(16, "PAT_ALL")
                                        tzv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
                                        for zb in range(CHUNK // 64):
                                            zo = b * CHUNK + zb * 64
                                            T.simd.vsts(x_ub[zo], tzv, tz16, dist="PK_B32")
                                            if add_residual != 0:
                                                T.simd.vsts(r_ub[zo], tzv, tz16, dist="PK_B32")
                                    for sub in range(CHUNK // 32):
                                        if b * CHUNK + sub * 32 < k:
                                            sub_off = b * CHUNK + sub * 32
                                            T.copy(x[x_gm + sub_off : x_gm + sub_off + 32],
                                                   x_ub[sub_off : sub_off + 32])
                                            if add_residual != 0:
                                                T.copy(res[x_gm + sub_off : x_gm + sub_off + 32],
                                                       r_ub[sub_off : sub_off + 32])

                        with T.SimdVF():
                            m32 = T.simd.pset(32, "PAT_ALL")
                            m16 = T.simd.pset(16, "PAT_ALL")
                            m8 = T.simd.pset(8, "PAT_ALL")
                            m_vl1 = T.simd.pset(32, "PAT_VL1")
                            v_one = T.simd.vdup(1.0, "float32")
                            v_eps = T.simd.vdup(eps, "float32")
                            v_invk = T.simd.vdup(inv_k, "float32")
                            vzero_u = T.simd.vdup(0, "uint32")
                            if add_residual != 0:
                                acc_r = T.simd.alloc_local((4,), "float32")
                                acc_r[0] = T.simd.vdup(0.0, "float32")
                                acc_r[1] = T.simd.vdup(0.0, "float32")
                                acc_r[2] = T.simd.vdup(0.0, "float32")
                                acc_r[3] = T.simd.vdup(0.0, "float32")
                                for cr in T.serial(n_c):
                                    cr_off = cr * 256
                                    xr0 = _load_bf16_f32(x_ub, cr_off, m16)
                                    xr1 = _load_bf16_f32(x_ub, cr_off + 64, m16)
                                    xr2 = _load_bf16_f32(x_ub, cr_off + 128, m16)
                                    xr3 = _load_bf16_f32(x_ub, cr_off + 192, m16)
                                    rr0 = _load_bf16_f32(r_ub, cr_off, m16)
                                    rr1 = _load_bf16_f32(r_ub, cr_off + 64, m16)
                                    rr2 = _load_bf16_f32(r_ub, cr_off + 128, m16)
                                    rr3 = _load_bf16_f32(r_ub, cr_off + 192, m16)
                                    vr0 = T.simd.vadd(xr0, rr0, m32)
                                    vr1 = T.simd.vadd(xr1, rr1, m32)
                                    vr2 = T.simd.vadd(xr2, rr2, m32)
                                    vr3 = T.simd.vadd(xr3, rr3, m32)
                                    T.simd.vsts(os_ub[cr_off], T.simd.vcvt(vr0, "bfloat16", round="ROUND_R"),
                                                m16, dist="PK_B32")
                                    T.simd.vsts(os_ub[cr_off + 64], T.simd.vcvt(vr1, "bfloat16", round="ROUND_R"),
                                                m16, dist="PK_B32")
                                    T.simd.vsts(os_ub[cr_off + 128], T.simd.vcvt(vr2, "bfloat16", round="ROUND_R"),
                                                m16, dist="PK_B32")
                                    T.simd.vsts(os_ub[cr_off + 192], T.simd.vcvt(vr3, "bfloat16", round="ROUND_R"),
                                                m16, dist="PK_B32")
                                    acc_r[0] = T.simd.vadd(acc_r[0], T.simd.vmul(vr0, vr0, m32), m32)
                                    acc_r[1] = T.simd.vadd(acc_r[1], T.simd.vmul(vr1, vr1, m32), m32)
                                    acc_r[2] = T.simd.vadd(acc_r[2], T.simd.vmul(vr2, vr2, m32), m32)
                                    acc_r[3] = T.simd.vadd(acc_r[3], T.simd.vmul(vr3, vr3, m32), m32)
                                inv_rms_r = _rms_inv_denom(acc_r, m32, v_invk, v_eps, v_one)
                                for gr in T.serial(n_c):
                                    gr_base = gr * 256
                                    gxr0 = _load_bf16_f32(x_ub, gr_base, m16)
                                    gxr1 = _load_bf16_f32(x_ub, gr_base + 64, m16)
                                    gxr2 = _load_bf16_f32(x_ub, gr_base + 128, m16)
                                    gxr3 = _load_bf16_f32(x_ub, gr_base + 192, m16)
                                    grr0 = _load_bf16_f32(r_ub, gr_base, m16)
                                    grr1 = _load_bf16_f32(r_ub, gr_base + 64, m16)
                                    grr2 = _load_bf16_f32(r_ub, gr_base + 128, m16)
                                    grr3 = _load_bf16_f32(r_ub, gr_base + 192, m16)
                                    gw0 = T.simd.vld(w_ub[gr_base])
                                    gw1 = T.simd.vld(w_ub[gr_base + 64])
                                    gw2 = T.simd.vld(w_ub[gr_base + 128])
                                    gw3 = T.simd.vld(w_ub[gr_base + 192])
                                    va0 = T.simd.vadd(gxr0, grr0, m32)
                                    va1 = T.simd.vadd(gxr1, grr1, m32)
                                    va2 = T.simd.vadd(gxr2, grr2, m32)
                                    va3 = T.simd.vadd(gxr3, grr3, m32)
                                    rra0 = _norm_bf16_f32(va0, inv_rms_r, gw0, m32, m16)
                                    rra1 = _norm_bf16_f32(va1, inv_rms_r, gw1, m32, m16)
                                    rrb0 = _norm_bf16_f32(va2, inv_rms_r, gw2, m32, m16)
                                    rrb1 = _norm_bf16_f32(va3, inv_rms_r, gw3, m32, m16)
                                    qbr, ear, ebr = _quant_two_groups(rra0, rra1, rrb0, rrb1, m32, m8)
                                    T.simd.vscatter(ear, s_ub[gr * 2], vzero_u, m_vl1)
                                    T.simd.vscatter(ebr, s_ub[gr * 2 + 1], vzero_u, m_vl1)
                                    T.simd.vsts(q_ub[gr_base], qbr, m8, dist="NORM_B8")
                            else:
                                acc_n = T.simd.alloc_local((4,), "float32")
                                acc_n[0] = T.simd.vdup(0.0, "float32")
                                acc_n[1] = T.simd.vdup(0.0, "float32")
                                acc_n[2] = T.simd.vdup(0.0, "float32")
                                acc_n[3] = T.simd.vdup(0.0, "float32")
                                for cn in T.serial(n_c):
                                    cn_off = cn * 256
                                    xn0 = _load_bf16_f32(x_ub, cn_off, m16)
                                    xn1 = _load_bf16_f32(x_ub, cn_off + 64, m16)
                                    xn2 = _load_bf16_f32(x_ub, cn_off + 128, m16)
                                    xn3 = _load_bf16_f32(x_ub, cn_off + 192, m16)
                                    T.simd.vsts(os_ub[cn_off], T.simd.vcvt(xn0, "bfloat16", round="ROUND_R"),
                                                m16, dist="PK_B32")
                                    T.simd.vsts(os_ub[cn_off + 64], T.simd.vcvt(xn1, "bfloat16", round="ROUND_R"),
                                                m16, dist="PK_B32")
                                    T.simd.vsts(os_ub[cn_off + 128], T.simd.vcvt(xn2, "bfloat16", round="ROUND_R"),
                                                m16, dist="PK_B32")
                                    T.simd.vsts(os_ub[cn_off + 192], T.simd.vcvt(xn3, "bfloat16", round="ROUND_R"),
                                                m16, dist="PK_B32")
                                    acc_n[0] = T.simd.vadd(acc_n[0], T.simd.vmul(xn0, xn0, m32), m32)
                                    acc_n[1] = T.simd.vadd(acc_n[1], T.simd.vmul(xn1, xn1, m32), m32)
                                    acc_n[2] = T.simd.vadd(acc_n[2], T.simd.vmul(xn2, xn2, m32), m32)
                                    acc_n[3] = T.simd.vadd(acc_n[3], T.simd.vmul(xn3, xn3, m32), m32)
                                inv_rms_n = _rms_inv_denom(acc_n, m32, v_invk, v_eps, v_one)
                                for gn in T.serial(n_c):
                                    gn_base = gn * 256
                                    gxn0 = _load_bf16_f32(x_ub, gn_base, m16)
                                    gxn1 = _load_bf16_f32(x_ub, gn_base + 64, m16)
                                    gxn2 = _load_bf16_f32(x_ub, gn_base + 128, m16)
                                    gxn3 = _load_bf16_f32(x_ub, gn_base + 192, m16)
                                    gwn0 = T.simd.vld(w_ub[gn_base])
                                    gwn1 = T.simd.vld(w_ub[gn_base + 64])
                                    gwn2 = T.simd.vld(w_ub[gn_base + 128])
                                    gwn3 = T.simd.vld(w_ub[gn_base + 192])
                                    rn0 = _norm_bf16_f32(gxn0, inv_rms_n, gwn0, m32, m16)
                                    rn1 = _norm_bf16_f32(gxn1, inv_rms_n, gwn1, m32, m16)
                                    rn2 = _norm_bf16_f32(gxn2, inv_rms_n, gwn2, m32, m16)
                                    rn3 = _norm_bf16_f32(gxn3, inv_rms_n, gwn3, m32, m16)
                                    qbn, ean, ebn = _quant_two_groups(rn0, rn1, rn2, rn3, m32, m8)
                                    T.simd.vscatter(ean, s_ub[gn * 2], vzero_u, m_vl1)
                                    T.simd.vscatter(ebn, s_ub[gn * 2 + 1], vzero_u, m_vl1)
                                    T.simd.vsts(q_ub[gn_base], qbn, m8, dist="NORM_B8")

                        for b in range(n_chunks):
                            if b * CHUNK < k:
                                if b * CHUNK + CHUNK <= k:
                                    T.copy(os_ub[b * CHUNK : b * CHUNK + CHUNK],
                                           out_s[o_gm + b * CHUNK : o_gm + b * CHUNK + CHUNK])
                                    T.copy(q_ub[b * CHUNK : b * CHUNK + CHUNK],
                                           q[o_gm + b * CHUNK : o_gm + b * CHUNK + CHUNK])
                                else:
                                    for ob in range(CHUNK // 32):
                                        if b * CHUNK + ob * 32 < k:
                                            oo = b * CHUNK + ob * 32
                                            T.copy(os_ub[oo : oo + 32], out_s[o_gm + oo : o_gm + oo + 32])
                                            T.copy(q_ub[oo : oo + 32], q[o_gm + oo : o_gm + oo + 32])
                        for wb in range(k_max // 1024):
                            if wb * 8 < n_groups:
                                if wb * 8 + 8 <= n_groups:
                                    T.copy(s_ub[wb * 8 : wb * 8 + 8], s[s_gm_row + wb * 8 : s_gm_row + wb * 8 + 8])
                                else:
                                    for sw in range(8):
                                        if wb * 8 + sw < n_groups:
                                            s[s_gm_row + wb * 8 + sw] = s_ub[wb * 8 + sw]
    return main


def build_programs():
    yield "zc_rmsnorm_mx_quant", zc_rmsnorm_mx_quant()
