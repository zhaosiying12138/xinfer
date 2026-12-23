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

"""TileLang BF16/FP32 Gated DeltaNet beta and log-decay kernel.

Operation: for each of ``rows`` rows of stride ``ldz`` BF16 elements in ``z``,
``b_j = z[r, b_off + j]`` and ``a_j = z[r, b_off + hv + j]`` for ``j in [0, hv)`` produce
``bo[r, j] = bf16(sigmoid(b_j))`` (BF16) and ``go[r, j] = pm[j] * softplus(a_j + dt[j])`` (FP32),
where ``dt`` (FP32 ``[hv]``) is ``dt_bias.float()`` and ``pm`` (FP32 ``[hv]``) is ``-exp(A_log.float())``.

Runtime parameters: ``rows >= 1``, ``hv >= 1``, ``b_off >= 0``, ``ldz >= b_off + 2 * hv``.
Layouts: flat 1-D buffers ``bo`` (``rows*hv`` BF16), ``go`` (``rows*hv`` FP32),
``z`` (``rows*ldz`` BF16), ``dt`` and ``pm`` (``hv`` FP32). Any positive head count and
any row count are computed on device without scenario-specific shape guards.
"""

import tilelang.ascend.language as T

CORES = 64


def _load_bf16_f32(buf, idx, m16):
    return T.simd.vcvt(T.simd.vld(buf[idx], dist="UNPK_B16"), "float32", m16, part=0)


def _softplus_f32(x, m32):
    ax = T.simd.vabs(x, m32)
    nax = T.simd.vmuls(ax, -1.0, m32)
    e = T.simd.vexp(nax, m32, precision="ftz_true")
    l = T.simd.vln(T.simd.vadd(T.simd.vdup(1.0, "float32"), e, m32), m32, precision="ftz_true")
    mx = T.simd.vmax(x, T.simd.vdup(0.0, "float32"), m32)
    return T.simd.vadd(mx, l, m32)


def _sigmoid_f32(x, m32):
    nx = T.simd.vmuls(x, -1.0, m32)
    e = T.simd.vexp(nx, m32, precision="ftz_true")
    d = T.simd.vadd(T.simd.vdup(1.0, "float32"), e, m32)
    return T.simd.vdiv(T.simd.vdup(1.0, "float32"), d, m32, precision="ftz_true")


def _beta_from_bf(b_v, m32):
    return T.simd.vcvt(_sigmoid_f32(b_v, m32), "bfloat16", round="ROUND_R")


def _g_from_af(a_v, dt_v, pm_v, m32):
    x_sum = T.simd.vadd(a_v, dt_v, m32)
    sp = _softplus_f32(x_sum, m32)
    return T.simd.vmul(sp, pm_v, m32)


def gdn_beta_decay(stages=4, cores=CORES):
    """Fused sigmoid(b) and premul*softplus(a+dt) across arbitrary ``rows`` and ``hv``.

    Small rows (``hv <= 32``) load 32-element BF16 strips per row; wider rows stage 1024
    columns of ``dt``/``pm`` once per core. Partial 16-element tails are covered by an
    overlapping 16-element block aligned to the last 16 columns of each row so every
    GM ``T.copy`` slice lies strictly inside valid row/column bounds.
    """

    @T.prim_func
    def main(boh: T.handle, goh: T.handle, zh: T.handle, dth: T.handle, pmh: T.handle,
             rows: T.int64, hv: T.int64, b_off: T.int64, ldz: T.int64):
        bo = T.match_buffer(boh, (rows * hv,), "bfloat16")
        go = T.match_buffer(goh, (rows * hv,), "float32")
        z = T.match_buffer(zh, (rows * ldz,), "bfloat16")
        dt = T.match_buffer(dth, (hv,), "float32")
        pm = T.match_buffer(pmh, (hv,), "float32")

        with T.Kernel(cores) as core:
            if hv <= 32:
                dt_s = T.alloc_shared((64,), "float32")
                pm_s = T.alloc_shared((64,), "float32")
                ba_s = T.alloc_shared((160,), "bfloat16")
                bo_s = T.alloc_shared((128,), "bfloat16")
                go_s = T.alloc_shared((128,), "float32")
                dt_t = T.alloc_shared((64,), "float32")
                pm_t = T.alloc_shared((64,), "float32")
                ba_t = T.alloc_shared((160,), "bfloat16")
                bo_t = T.alloc_shared((128,), "bfloat16")
                go_t = T.alloc_shared((128,), "float32")
                T.copy(dt[0:32], dt_s[0:32])
                T.copy(pm[0:32], pm_s[0:32])
                T.annotate_buffer_versions({ba_s: stages, bo_s: stages, go_s: stages})
                for step in T.Pipelined(T.ceildiv(rows, cores), num_stages=stages):
                    row = step * cores + core
                    if row < rows:
                        gm_b = row * ldz + b_off
                        T.copy(z[gm_b:gm_b + 32], ba_s[0:32])
                        T.copy(z[gm_b + hv:gm_b + hv + 32], ba_s[64:96])
                        with T.SimdVF():
                            m32 = T.simd.pset(32, "PAT_ALL")
                            m16 = T.simd.pset(16, "PAT_ALL")
                            dt_v = T.simd.vld(dt_s[0])
                            pm_v = T.simd.vld(pm_s[0])
                            b_v = _load_bf16_f32(ba_s, 0, m16)
                            a_v = _load_bf16_f32(ba_s, 64, m16)
                            beta_bf = _beta_from_bf(b_v, m32)
                            gv = _g_from_af(a_v, dt_v, pm_v, m32)
                            T.simd.vsts(bo_s[0], beta_bf, m16, dist="PK_B32")
                            T.simd.vsts(go_s[0], gv, m32, dist="NORM_B32")
                        for c in range(2):
                            c_off = c * 16
                            if c_off + 16 <= hv:
                                T.copy(bo_s[c_off:c_off + 16], bo[row * hv + c_off:row * hv + c_off + 16])
                                T.copy(go_s[c_off:c_off + 16], go[row * hv + c_off:row * hv + c_off + 16])
                if hv >= 16:
                    if (hv % 16) != 0:
                        for st in T.serial(T.ceildiv(rows, cores)):
                            r_t = st * cores + core
                            if r_t < rows:
                                gt_b = r_t * ldz + b_off + hv - 16
                                T.copy(z[gt_b:gt_b + 16], ba_t[0:16])
                                T.copy(z[gt_b + hv:gt_b + hv + 16], ba_t[32:48])
                                T.copy(dt[hv - 16:hv], dt_t[0:16])
                                T.copy(pm[hv - 16:hv], pm_t[0:16])
                                with T.SimdVF():
                                    m32t = T.simd.pset(32, "PAT_ALL")
                                    m16t = T.simd.pset(16, "PAT_ALL")
                                    dtt_v = T.simd.vld(dt_t[0])
                                    pmt_v = T.simd.vld(pm_t[0])
                                    bt_v = _load_bf16_f32(ba_t, 0, m16t)
                                    at_v = _load_bf16_f32(ba_t, 32, m16t)
                                    btf = _beta_from_bf(bt_v, m32t)
                                    gt_v = _g_from_af(at_v, dtt_v, pmt_v, m32t)
                                    T.simd.vsts(bo_t[0], btf, m16t, dist="PK_B32")
                                    T.simd.vsts(go_t[0], gt_v, m32t, dist="NORM_B32")
                                g_out_b = r_t * hv + hv - 16
                                T.copy(bo_t[0:16], bo[g_out_b:g_out_b + 16])
                                T.copy(go_t[0:16], go[g_out_b:g_out_b + 16])
                else:
                    # 8 <= hv < 16: exact 8-element blocks (first 8 and last 8 overlap).
                    for st8 in T.serial(T.ceildiv(rows, cores)):
                        r_s = st8 * cores + core
                        if r_s < rows:
                            gs_b = r_s * ldz + b_off
                            T.copy(z[gs_b:gs_b + 16], ba_t[0:16])
                            T.copy(z[gs_b + hv:gs_b + hv + 16], ba_t[32:48])
                            T.copy(dt[0:8], dt_t[0:8])
                            T.copy(pm[0:8], pm_t[0:8])
                            with T.SimdVF():
                                m32s = T.simd.pset(32, "PAT_ALL")
                                m16s = T.simd.pset(16, "PAT_ALL")
                                ds_v = T.simd.vld(dt_t[0])
                                ps_v = T.simd.vld(pm_t[0])
                                bs_v = _load_bf16_f32(ba_t, 0, m16s)
                                as_v = _load_bf16_f32(ba_t, 32, m16s)
                                bsf = _beta_from_bf(bs_v, m32s)
                                gs_v = _g_from_af(as_v, ds_v, ps_v, m32s)
                                T.simd.vsts(bo_t[0], bsf, m16s, dist="PK_B32")
                                T.simd.vsts(go_t[0], gs_v, m32s, dist="NORM_B32")
                            T.copy(bo_t[0:8], bo[r_s * hv:r_s * hv + 8])
                            T.copy(go_t[0:8], go[r_s * hv:r_s * hv + 8])
                        if (hv % 8) != 0:
                            rs2 = st8 * cores + core
                            if rs2 < rows:
                                gb2 = rs2 * ldz + b_off + hv - 8
                                T.copy(z[gb2:gb2 + 8], ba_t[0:8])
                                T.copy(z[gb2 + hv:gb2 + hv + 8], ba_t[32:40])
                                T.copy(dt[hv - 8:hv], dt_t[0:8])
                                T.copy(pm[hv - 8:hv], pm_t[0:8])
                                with T.SimdVF():
                                    m32u = T.simd.pset(32, "PAT_ALL")
                                    m16u = T.simd.pset(16, "PAT_ALL")
                                    du_v = T.simd.vld(dt_t[0])
                                    pu_v = T.simd.vld(pm_t[0])
                                    bu_v = _load_bf16_f32(ba_t, 0, m16u)
                                    au_v = _load_bf16_f32(ba_t, 32, m16u)
                                    buf = _beta_from_bf(bu_v, m32u)
                                    gu_v = _g_from_af(au_v, du_v, pu_v, m32u)
                                    T.simd.vsts(bo_t[0], buf, m16u, dist="PK_B32")
                                    T.simd.vsts(go_t[0], gu_v, m32u, dist="NORM_B32")
                                g8_b = rs2 * hv + hv - 8
                                T.copy(bo_t[0:8], bo[g8_b:g8_b + 8])
                                T.copy(go_t[0:8], go[g8_b:g8_b + 8])
            elif hv <= 1024:
                dt_w = T.alloc_shared((1088,), "float32")
                pm_w = T.alloc_shared((1088,), "float32")
                ba_w = T.alloc_shared((2240,), "bfloat16")
                bo_w = T.alloc_shared((1088,), "bfloat16")
                go_w = T.alloc_shared((1088,), "float32")
                dt_tw = T.alloc_shared((64,), "float32")
                pm_tw = T.alloc_shared((64,), "float32")
                ba_tw = T.alloc_shared((160,), "bfloat16")
                bo_tw = T.alloc_shared((128,), "bfloat16")
                go_tw = T.alloc_shared((128,), "float32")
                for cw in range(32):
                    if cw * 32 < hv:
                        T.copy(dt[cw * 32:cw * 32 + 32], dt_w[cw * 32:cw * 32 + 32])
                        T.copy(pm[cw * 32:cw * 32 + 32], pm_w[cw * 32:cw * 32 + 32])
                T.annotate_buffer_versions({ba_w: stages, bo_w: stages, go_w: stages})
                for step_w in T.Pipelined(T.ceildiv(rows, cores), num_stages=stages):
                    row_w = step_w * cores + core
                    if row_w < rows:
                        gm_bw = row_w * ldz + b_off
                        for cw2 in range(32):
                            if cw2 * 32 < hv:
                                T.copy(z[gm_bw + cw2 * 32:gm_bw + cw2 * 32 + 32],
                                       ba_w[cw2 * 32:cw2 * 32 + 32])
                        for cw3 in range(32):
                            if cw3 * 32 < hv:
                                T.copy(z[gm_bw + hv + cw3 * 32:gm_bw + hv + cw3 * 32 + 32],
                                       ba_w[1024 + cw3 * 32:1024 + cw3 * 32 + 32])
                        with T.SimdVF():
                            m32w = T.simd.pset(32, "PAT_ALL")
                            m16w = T.simd.pset(16, "PAT_ALL")
                            for ui in range(16):
                                u = ui * 64
                                if u < hv:
                                    dtw_v = T.simd.vld(dt_w[u])
                                    pmw_v = T.simd.vld(pm_w[u])
                                    bw_v = _load_bf16_f32(ba_w, u, m16w)
                                    aw_v = _load_bf16_f32(ba_w, 1024 + u, m16w)
                                    bwf = _beta_from_bf(bw_v, m32w)
                                    gwf = _g_from_af(aw_v, dtw_v, pmw_v, m32w)
                                    T.simd.vsts(bo_w[u], bwf, m16w, dist="PK_B32")
                                    T.simd.vsts(go_w[u], gwf, m32w, dist="NORM_B32")
                        for c16 in range(64):
                            if c16 * 16 + 16 <= hv:
                                T.copy(bo_w[c16 * 16:c16 * 16 + 16],
                                       bo[row_w * hv + c16 * 16:row_w * hv + c16 * 16 + 16])
                                T.copy(go_w[c16 * 16:c16 * 16 + 16],
                                       go[row_w * hv + c16 * 16:row_w * hv + c16 * 16 + 16])
                if (hv % 16) != 0:
                    for stw in T.serial(T.ceildiv(rows, cores)):
                        rw_t = stw * cores + core
                        if rw_t < rows:
                            gw_b = rw_t * ldz + b_off + hv - 16
                            T.copy(z[gw_b:gw_b + 16], ba_tw[0:16])
                            T.copy(z[gw_b + hv:gw_b + hv + 16], ba_tw[32:48])
                            T.copy(dt[hv - 16:hv], dt_tw[0:16])
                            T.copy(pm[hv - 16:hv], pm_tw[0:16])
                            with T.SimdVF():
                                m32wt = T.simd.pset(32, "PAT_ALL")
                                m16wt = T.simd.pset(16, "PAT_ALL")
                                dtwt_v = T.simd.vld(dt_tw[0])
                                pmwt_v = T.simd.vld(pm_tw[0])
                                bwt_v = _load_bf16_f32(ba_tw, 0, m16wt)
                                awt_v = _load_bf16_f32(ba_tw, 32, m16wt)
                                bwtf = _beta_from_bf(bwt_v, m32wt)
                                gwtf = _g_from_af(awt_v, dtwt_v, pmwt_v, m32wt)
                                T.simd.vsts(bo_tw[0], bwtf, m16wt, dist="PK_B32")
                                T.simd.vsts(go_tw[0], gwtf, m32wt, dist="NORM_B32")
                            gow_b = rw_t * hv + hv - 16
                            T.copy(bo_tw[0:16], bo[gow_b:gow_b + 16])
                            T.copy(go_tw[0:16], go[gow_b:gow_b + 16])
            else:
                # hv > 1024: 1024-column panels per row, dt/pm staged per panel.
                dt_p = T.alloc_shared((1088,), "float32")
                pm_p = T.alloc_shared((1088,), "float32")
                ba_p = T.alloc_shared((2240,), "bfloat16")
                bo_p = T.alloc_shared((1088,), "bfloat16")
                go_p = T.alloc_shared((1088,), "float32")
                dt_e = T.alloc_shared((64,), "float32")
                pm_e = T.alloc_shared((64,), "float32")
                ba_e = T.alloc_shared((160,), "bfloat16")
                bo_e = T.alloc_shared((128,), "bfloat16")
                go_e = T.alloc_shared((128,), "float32")
                n_panels = T.ceildiv(hv, 1024)
                for step_p in T.Pipelined(T.ceildiv(rows, cores), num_stages=2):
                    row_p = step_p * cores + core
                    if row_p < rows:
                        for pn in T.serial(n_panels):
                            j0_p = pn * 1024
                            for cp in range(32):
                                if j0_p + cp * 32 < hv:
                                    T.copy(dt[j0_p + cp * 32:j0_p + cp * 32 + 32],
                                           dt_p[cp * 32:cp * 32 + 32])
                                    T.copy(pm[j0_p + cp * 32:j0_p + cp * 32 + 32],
                                           pm_p[cp * 32:cp * 32 + 32])
                            for cz in range(32):
                                if j0_p + cz * 32 < hv:
                                    T.copy(z[row_p * ldz + b_off + j0_p + cz * 32:
                                             row_p * ldz + b_off + j0_p + cz * 32 + 32],
                                           ba_p[cz * 32:cz * 32 + 32])
                            for cz2 in range(32):
                                if j0_p + cz2 * 32 < hv:
                                    T.copy(z[row_p * ldz + b_off + hv + j0_p + cz2 * 32:
                                             row_p * ldz + b_off + hv + j0_p + cz2 * 32 + 32],
                                           ba_p[1024 + cz2 * 32:1024 + cz2 * 32 + 32])
                            with T.SimdVF():
                                m32p = T.simd.pset(32, "PAT_ALL")
                                m16p = T.simd.pset(16, "PAT_ALL")
                                for up in range(16):
                                    uo_p = up * 64
                                    if j0_p + uo_p < hv:
                                        dtp_v = T.simd.vld(dt_p[uo_p])
                                        pmp_v = T.simd.vld(pm_p[uo_p])
                                        bp_v = _load_bf16_f32(ba_p, uo_p, m16p)
                                        ap_v = _load_bf16_f32(ba_p, 1024 + uo_p, m16p)
                                        bpf = _beta_from_bf(bp_v, m32p)
                                        gp_v = _g_from_af(ap_v, dtp_v, pmp_v, m32p)
                                        T.simd.vsts(bo_p[uo_p], bpf, m16p, dist="PK_B32")
                                        T.simd.vsts(go_p[uo_p], gp_v, m32p, dist="NORM_B32")
                            for cp16 in range(64):
                                if j0_p + cp16 * 16 + 16 <= hv:
                                    gout_p = row_p * hv + j0_p + cp16 * 16
                                    T.copy(bo_p[cp16 * 16:cp16 * 16 + 16], bo[gout_p:gout_p + 16])
                                    T.copy(go_p[cp16 * 16:cp16 * 16 + 16], go[gout_p:gout_p + 16])
                if (hv % 16) != 0:
                    for ste in T.serial(T.ceildiv(rows, cores)):
                        re = ste * cores + core
                        if re < rows:
                            ge_b = re * ldz + b_off + hv - 16
                            T.copy(z[ge_b:ge_b + 16], ba_e[0:16])
                            T.copy(z[ge_b + hv:ge_b + hv + 16], ba_e[32:48])
                            T.copy(dt[hv - 16:hv], dt_e[0:16])
                            T.copy(pm[hv - 16:hv], pm_e[0:16])
                            with T.SimdVF():
                                m32e = T.simd.pset(32, "PAT_ALL")
                                m16e = T.simd.pset(16, "PAT_ALL")
                                dte_v = T.simd.vld(dt_e[0])
                                pme_v = T.simd.vld(pm_e[0])
                                be_v = _load_bf16_f32(ba_e, 0, m16e)
                                ae_v = _load_bf16_f32(ba_e, 32, m16e)
                                bef = _beta_from_bf(be_v, m32e)
                                ge_v = _g_from_af(ae_v, dte_v, pme_v, m32e)
                                T.simd.vsts(bo_e[0], bef, m16e, dist="PK_B32")
                                T.simd.vsts(go_e[0], ge_v, m32e, dist="NORM_B32")
                            goe_b = re * hv + hv - 16
                            T.copy(bo_e[0:16], bo[goe_b:goe_b + 16])
                            T.copy(go_e[0:16], go[goe_b:goe_b + 16])
    return main


def build_programs():
    yield "gdn_beta_decay", gdn_beta_decay()
