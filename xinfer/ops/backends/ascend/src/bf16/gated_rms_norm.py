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

"""TileLang BF16 gated RMSNorm epilogue kernel for Gated DeltaNet prefill.

Operation per head ``h in [0, hv)`` of each row ``r in [0, rows)`` (head width ``dv``):
``raw_h = raw[r, h, :]`` (contiguous), ``gate_h = z[r*ldz + h*dv : r*ldz + (h+1)*dv]``,
``w`` is a shared BF16 scale vector of length ``dv``:
``rstd = 1 / sqrt(sum(raw_f32^2) / dv + eps)``, ``nb = bf16(raw_f32 * rstd)``,
``wn = bf16(w * nb)``, ``out = bf16(wn * silu(gate_f32))``.

Runtime parameters: ``rows >= 1``, ``hv >= 1``, ``dv >= 1``, ``ldz >= hv * dv``,
``eps_bits`` and ``inv_dv_bits`` (IEEE-754 FP32 bit patterns in int64 scalars, ``inv_dv = 1/dv``).
Layouts: ``out`` and ``raw`` flat BF16 of length ``rows*hv*dv`` (logical ``[rows, hv, dv]``),
``z`` flat BF16 ``[rows, ldz]`` with ``hv*dv`` gate elements per row, ``w`` BF16 ``[dv]``.
"""

import tilelang.ascend.language as T

CORES = 64
NCAP = 2048


def _load_bf16_f32(buf, idx, m16):
    return T.simd.vcvt(T.simd.vld(buf[idx], dist="UNPK_B16"), "float32", m16, part=0)


def _rbf16(v, m16):
    b = T.simd.vcvt(v, "bfloat16", round="ROUND_R")
    return T.simd.vcvt(b, "float32", m16, part=0)


def _silu_f32(x, m32):
    nx = T.simd.vmuls(x, -1.0, m32)
    e = T.simd.vexp(nx, m32, precision="ftz_true")
    d = T.simd.vadd(T.simd.vdup(1.0, "float32"), e, m32)
    sig = T.simd.vdiv(T.simd.vdup(1.0, "float32"), d, m32, precision="ftz_true")
    return T.simd.vmul(x, sig, m32)


def _gated_rmsnorm_head_bf16(raw0, raw1, z0, z1, w0, w1, eps_v, inv_dv_v, m32, m16):
    ss = T.simd.vadd(T.simd.vmul(raw0, raw0, m32), T.simd.vmul(raw1, raw1, m32), m32)
    tot = T.simd.vdupv(T.simd.vcadd(ss, m32), m32)
    denom = T.simd.vadd(T.simd.vmul(tot, inv_dv_v, m32), eps_v, m32)
    rstd = T.simd.vdiv(T.simd.vdup(1.0, "float32"),
                       T.simd.vsqrt(denom, m32, precision="ftz_true"), m32, precision="ftz_true")
    nbf0 = _rbf16(T.simd.vmul(raw0, rstd, m32), m16)
    nbf1 = _rbf16(T.simd.vmul(raw1, rstd, m32), m16)
    wn0 = _rbf16(T.simd.vmul(w0, nbf0, m32), m16)
    wn1 = _rbf16(T.simd.vmul(w1, nbf1, m32), m16)
    o0 = T.simd.vmul(wn0, _silu_f32(z0, m32), m32)
    o1 = T.simd.vmul(wn1, _silu_f32(z1, m32), m32)
    return (T.simd.vcvt(o0, "bfloat16", round="ROUND_R"),
            T.simd.vcvt(o1, "bfloat16", round="ROUND_R"))


def gdn_gated_rmsnorm(rows_per_tile=1, cores=CORES, stages=2):
    """Fused gated RMSNorm over strided ``z`` rows for general ``hv`` and ``dv`` (``dv % 32 == 0`` fast path)."""

    @T.prim_func
    def main(oh: T.handle, rawh: T.handle, zh: T.handle, wh: T.handle,
             rows: T.int64, hv: T.int64, dv: T.int64, ldz: T.int64,
             eps_bits: T.int64, inv_dv_bits: T.int64):
        out = T.match_buffer(oh, (rows * hv * dv,), "bfloat16")
        raw = T.match_buffer(rawh, (rows * hv * dv,), "bfloat16")
        z = T.match_buffer(zh, (rows * ldz,), "bfloat16")
        w = T.match_buffer(wh, (dv,), "bfloat16")
        eps = T.reinterpret("float32", T.cast(eps_bits, "uint32"))
        inv_dv = T.reinterpret("float32", T.cast(inv_dv_bits, "uint32"))

        with T.Kernel(cores) as core:
            w_ub = T.alloc_shared((NCAP + 128,), "bfloat16")
            raw_ub = T.alloc_shared((NCAP + 128,), "bfloat16")
            z_ub = T.alloc_shared((NCAP + 128,), "bfloat16")
            out_ub = T.alloc_shared((NCAP + 128,), "bfloat16")
            for cw in range(NCAP // 32):
                if cw * 32 < dv:
                    T.copy(w[cw * 32:cw * 32 + 32], w_ub[cw * 32:cw * 32 + 32])
            T.annotate_buffer_versions({raw_ub: stages, z_ub: stages})

            h_per_blk = T.max(T.int64(1), T.min(hv, T.int64(NCAP) // dv))
            n_blks = T.ceildiv(hv, h_per_blk)

            if dv == 128:
                for step in T.Pipelined(T.ceildiv(rows, cores), num_stages=stages):
                    row = step * cores + core
                    if row < rows:
                        for hb in T.serial(n_blks):
                            h0 = hb * h_per_blk
                            cur_h = T.min(h_per_blk, hv - h0)
                            cols = cur_h * dv
                            rgm = row * hv * dv + h0 * dv
                            zgm = row * ldz + h0 * dv
                            if cols == NCAP:
                                T.copy(raw[rgm:rgm + NCAP], raw_ub[0:NCAP])
                            else:
                                for c1 in range(NCAP // 32):
                                    c1_off = c1 * 32
                                    if c1_off + 32 <= cols:
                                        T.copy(raw[rgm + c1_off:rgm + c1_off + 32], raw_ub[c1_off:c1_off + 32])
                            if cols == NCAP:
                                T.copy(z[zgm:zgm + NCAP], z_ub[0:NCAP])
                            else:
                                for c2 in range(NCAP // 32):
                                    c2_off = c2 * 32
                                    if c2_off + 32 <= cols:
                                        T.copy(z[zgm + c2_off:zgm + c2_off + 32], z_ub[c2_off:c2_off + 32])
                            with T.SimdVF():
                                m32 = T.simd.pset(32, "PAT_ALL")
                                m16 = T.simd.pset(16, "PAT_ALL")
                                eps_v = T.simd.vdup(eps, "float32")
                                inv_dv_v = T.simd.vdup(inv_dv, "float32")
                                for h in T.serial(cur_h):
                                    off = h * 128
                                    raw0 = _load_bf16_f32(raw_ub, off, m16)
                                    raw1 = _load_bf16_f32(raw_ub, off + 64, m16)
                                    z0 = _load_bf16_f32(z_ub, off, m16)
                                    z1 = _load_bf16_f32(z_ub, off + 64, m16)
                                    w0 = _load_bf16_f32(w_ub, 0, m16)
                                    w1 = _load_bf16_f32(w_ub, 64, m16)
                                    o0, o1 = _gated_rmsnorm_head_bf16(raw0, raw1, z0, z1, w0, w1,
                                                                      eps_v, inv_dv_v, m32, m16)
                                    T.simd.vsts(out_ub[off], o0, m16, dist="PK_B32")
                                    T.simd.vsts(out_ub[off + 64], o1, m16, dist="PK_B32")
                            if cols == NCAP:
                                T.copy(out_ub[0:NCAP], out[rgm:rgm + NCAP])
                            else:
                                for c3 in range(NCAP // 32):
                                    c3_off = c3 * 32
                                    if c3_off + 32 <= cols:
                                        T.copy(out_ub[c3_off:c3_off + 32], out[rgm + c3_off:rgm + c3_off + 32])
            else:
                for step2 in T.Pipelined(T.ceildiv(rows, cores), num_stages=stages):
                    row2 = step2 * cores + core
                    if row2 < rows:
                        for hb2 in T.serial(n_blks):
                            h02 = hb2 * h_per_blk
                            cur_h2 = T.min(h_per_blk, hv - h02)
                            cols2 = cur_h2 * dv
                            rgm2 = row2 * hv * dv + h02 * dv
                            zgm2 = row2 * ldz + h02 * dv
                            if cols2 == NCAP:
                                T.copy(raw[rgm2:rgm2 + NCAP], raw_ub[0:NCAP])
                            else:
                                for c4 in range(NCAP // 32):
                                    c4_off = c4 * 32
                                    if c4_off + 32 <= cols2:
                                        T.copy(raw[rgm2 + c4_off:rgm2 + c4_off + 32], raw_ub[c4_off:c4_off + 32])
                            if cols2 == NCAP:
                                T.copy(z[zgm2:zgm2 + NCAP], z_ub[0:NCAP])
                            else:
                                for c5 in range(NCAP // 32):
                                    c5_off = c5 * 32
                                    if c5_off + 32 <= cols2:
                                        T.copy(z[zgm2 + c5_off:zgm2 + c5_off + 32], z_ub[c5_off:c5_off + 32])
                            with T.SimdVF():
                                m32g = T.simd.pset(32, "PAT_ALL")
                                m16g = T.simd.pset(16, "PAT_ALL")
                                eps_vg = T.simd.vdup(eps, "float32")
                                inv_dv_vg = T.simd.vdup(inv_dv, "float32")
                                zvg = T.simd.vdup(0.0, "float32", m32g)
                                vci_g = T.simd.vci(0, "float32")
                                m32_half = T.simd.vcmps(vci_g, 32.0, m32g, op="lt")
                                for hg in T.serial(cur_h2):
                                    hoff = hg * dv
                                    acc = T.simd.alloc_var("float32")
                                    acc = zvg
                                    for kc in T.serial(dv // 64):
                                        k0 = kc * 64
                                        rv = _load_bf16_f32(raw_ub, hoff + k0, m16g)
                                        acc = T.simd.vadd(acc, T.simd.vmul(rv, rv, m32g), m32g)
                                    if (dv % 64) != 0:
                                        ktail = (dv // 64) * 64
                                        rvt = _load_bf16_f32(raw_ub, hoff + ktail, m16g)
                                        sqt = T.simd.vsel(T.simd.vmul(rvt, rvt, m32g), zvg, m32_half)
                                        acc = T.simd.vadd(acc, sqt, m32g)
                                    totg = T.simd.vdupv(T.simd.vcadd(acc, m32g), m32g)
                                    deng = T.simd.vadd(T.simd.vmul(totg, inv_dv_vg, m32g), eps_vg, m32g)
                                    rstdg = T.simd.vdiv(T.simd.vdup(1.0, "float32"),
                                                        T.simd.vsqrt(deng, m32g, precision="ftz_true"),
                                                        m32g, precision="ftz_true")
                                    for kc2 in T.serial(T.ceildiv(dv, 64)):
                                        k02 = kc2 * 64
                                        rv2 = _load_bf16_f32(raw_ub, hoff + k02, m16g)
                                        zv2 = _load_bf16_f32(z_ub, hoff + k02, m16g)
                                        wv2 = _load_bf16_f32(w_ub, k02, m16g)
                                        nbf2 = _rbf16(T.simd.vmul(rv2, rstdg, m32g), m16g)
                                        wn2 = _rbf16(T.simd.vmul(wv2, nbf2, m32g), m16g)
                                        og2 = T.simd.vmul(wn2, _silu_f32(zv2, m32g), m32g)
                                        obg = T.simd.vcvt(og2, "bfloat16", round="ROUND_R")
                                        T.simd.vsts(out_ub[hoff + k02], obg, m16g, dist="PK_B32")
                            if cols2 == NCAP:
                                T.copy(out_ub[0:NCAP], out[rgm2:rgm2 + NCAP])
                            else:
                                for c6 in range(NCAP // 32):
                                    c6_off = c6 * 32
                                    if c6_off + 32 <= cols2:
                                        T.copy(out_ub[c6_off:c6_off + 32], out[rgm2 + c6_off:rgm2 + c6_off + 32])
    return main


def build_programs():
    yield "gdn_gated_rmsnorm", gdn_gated_rmsnorm()
