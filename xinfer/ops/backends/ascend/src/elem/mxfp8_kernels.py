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

"""Build-only TileLang AOT kernels for Ascend 950DT MXFP8 epilogues and RoPE."""

import tilelang.ascend.language as T

CORES = 64
LANES = 64


def rope_qk_hd64_bf16(n_cols=3072, heads=16, rows_per_tile=1, cores=CORES):
    """Apply rotate-half RoPE in FP32 on Q/K heads (D=64) and pass V through, RNE to BF16."""
    dim = 64
    half = 32
    sec = heads * dim
    span = rows_per_tile * n_cols
    cspan = rows_per_tile * 2 * half
    guard = 32

    @T.prim_func
    def main(oh: T.handle, ih: T.handle, ch: T.handle, sh: T.handle, rows: T.int64):
        out = T.match_buffer(oh, (rows * n_cols,), "bfloat16")
        inp = T.match_buffer(ih, (rows * n_cols,), "bfloat16")
        cos = T.match_buffer(ch, (rows * half,), "float32")
        sin = T.match_buffer(sh, (rows * half,), "float32")
        tiles = rows // rows_per_tile
        with T.Kernel(cores) as core:
            in_ub = T.alloc_shared((span + 4 * guard,), "bfloat16")
            out_ub = T.alloc_shared((span,), "bfloat16")
            cos_ub = T.alloc_shared((cspan,), "float32")
            sin_ub = T.alloc_shared((cspan,), "float32")
            T.annotate_buffer_versions({in_ub: 2, out_ub: 2, cos_ub: 2, sin_ub: 2})
            for step in T.Pipelined(T.ceildiv(tiles, cores), num_stages=2):
                tile = step * cores + core
                if tile < tiles:
                    base = T.cast(tile * span, "int32")
                    row0 = tile * rows_per_tile
                    T.copy(inp[base : base + span], in_ub[guard : guard + span])
                    for r in T.serial(rows_per_tile):
                        csrc = T.cast((row0 + r) * half, "int32")
                        cdst = r * 2 * half
                        T.copy(cos[csrc : csrc + half], cos_ub[cdst : cdst + half])
                        T.copy(cos[csrc : csrc + half], cos_ub[cdst + half : cdst + 2 * half])
                        T.copy(sin[csrc : csrc + half], sin_ub[cdst : cdst + half])
                        T.copy(sin[csrc : csrc + half], sin_ub[cdst + half : cdst + 2 * half])
                    with T.SimdVF():
                        m = T.simd.pset(32)
                        v = T.simd.vci(0, "float32")
                        lo = T.simd.vcmps(v, 32.0, m, op="lt")
                        hi = T.simd.vcmps(v, 32.0, m, op="ge")
                        for r in T.serial(rows_per_tile):
                            row_off = r * n_cols
                            croff = r * 2 * half
                            c2 = T.simd.vld(cos_ub[croff])
                            s2 = T.simd.vld(sin_ub[croff])
                            for s in T.serial(2):
                                for h in T.serial(heads):
                                    off = row_off + s * sec + h * dim
                                    goff = guard + off
                                    u = T.simd.vcvt(
                                        T.simd.vld(in_ub[goff], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    )
                                    w = T.simd.vcvt(
                                        T.simd.vld(in_ub[goff - half], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    )
                                    z = T.simd.vcvt(
                                        T.simd.vld(in_ub[goff + half], dist="UNPK_B16"),
                                        "float32",
                                        part=0,
                                    )
                                    t1 = T.simd.vmul(u, c2, m)
                                    res = T.simd.vsub(
                                        T.simd.vadd(t1, T.simd.vmul(w, s2, hi), m),
                                        T.simd.vmul(z, s2, lo),
                                        m,
                                    )
                                    T.simd.vsts(
                                        out_ub[off],
                                        T.simd.vcvt(res, "bfloat16", round="ROUND_R"),
                                        dist="PK_B32",
                                    )
                            for h in T.serial(heads):
                                off = row_off + 2 * sec + h * dim
                                val = T.simd.vcvt(
                                    T.simd.vld(in_ub[guard + off], dist="UNPK_B16"),
                                    "float32",
                                    part=0,
                                )
                                T.simd.vsts(
                                    out_ub[off],
                                    T.simd.vcvt(val, "bfloat16", round="ROUND_R"),
                                    dist="PK_B32",
                                )
                    T.copy(out_ub, out[base : base + span])

    return main


def rope_full_d128_qkv_bf16(q_heads=16, kv_heads=2, total_cols=2560, rows_per_tile=1, cores=CORES):
    """Rotate Q/K (D=128) directly from packed [Q|K|V] [rows, total_cols] into contiguous Q and K."""
    dim = 128
    half = 64
    q_cols = q_heads * dim
    k_cols = kv_heads * dim
    in_span = rows_per_tile * total_cols
    q_span = rows_per_tile * q_cols
    k_span = rows_per_tile * k_cols
    cspan = rows_per_tile * half

    @T.prim_func
    def main(qoh: T.handle, koh: T.handle, ih: T.handle, ch: T.handle, sh: T.handle, rows: T.int64):
        q_out = T.match_buffer(qoh, (rows * q_cols,), "bfloat16")
        k_out = T.match_buffer(koh, (rows * k_cols,), "bfloat16")
        inp = T.match_buffer(ih, (rows * total_cols,), "bfloat16")
        cos = T.match_buffer(ch, (rows * half,), "float32")
        sin = T.match_buffer(sh, (rows * half,), "float32")
        tiles = rows // rows_per_tile
        with T.Kernel(cores) as core:
            in_ub = T.alloc_shared((in_span,), "bfloat16")
            q_ub = T.alloc_shared((q_span,), "bfloat16")
            k_ub = T.alloc_shared((k_span,), "bfloat16")
            cos_ub = T.alloc_shared((cspan,), "float32")
            sin_ub = T.alloc_shared((cspan,), "float32")
            T.annotate_buffer_versions({in_ub: 2, q_ub: 2, k_ub: 2, cos_ub: 2, sin_ub: 2})
            for step in T.Pipelined(T.ceildiv(tiles, cores), num_stages=2):
                tile = step * cores + core
                if tile < tiles:
                    ibase = T.cast(tile * in_span, "int32")
                    qbase = T.cast(tile * q_span, "int32")
                    kbase = T.cast(tile * k_span, "int32")
                    cbase = T.cast(tile * cspan, "int32")
                    T.copy(inp[ibase : ibase + in_span], in_ub)
                    T.copy(cos[cbase : cbase + cspan], cos_ub)
                    T.copy(sin[cbase : cbase + cspan], sin_ub)
                    with T.SimdVF():
                        m = T.simd.pset(32)
                        for r in T.serial(rows_per_tile):
                            cv = T.simd.vld(cos_ub[r * half])
                            sv = T.simd.vld(sin_ub[r * half])
                            for h in T.serial(q_heads):
                                ioff = r * total_cols + h * dim
                                qoff = r * q_cols + h * dim
                                a = T.simd.vcvt(
                                    T.simd.vld(in_ub[ioff], dist="UNPK_B16"),
                                    "float32",
                                    part=0,
                                )
                                b = T.simd.vcvt(
                                    T.simd.vld(in_ub[ioff + half], dist="UNPK_B16"),
                                    "float32",
                                    part=0,
                                )
                                o0 = T.simd.vsub(T.simd.vmul(a, cv, m), T.simd.vmul(b, sv, m), m)
                                o1 = T.simd.vadd(T.simd.vmul(b, cv, m), T.simd.vmul(a, sv, m), m)
                                T.simd.vsts(
                                    q_ub[qoff],
                                    T.simd.vcvt(o0, "bfloat16", round="ROUND_R"),
                                    dist="PK_B32",
                                )
                                T.simd.vsts(
                                    q_ub[qoff + half],
                                    T.simd.vcvt(o1, "bfloat16", round="ROUND_R"),
                                    dist="PK_B32",
                                )
                            for h in T.serial(kv_heads):
                                ioff = r * total_cols + q_cols + h * dim
                                koff = r * k_cols + h * dim
                                a = T.simd.vcvt(
                                    T.simd.vld(in_ub[ioff], dist="UNPK_B16"),
                                    "float32",
                                    part=0,
                                )
                                b = T.simd.vcvt(
                                    T.simd.vld(in_ub[ioff + half], dist="UNPK_B16"),
                                    "float32",
                                    part=0,
                                )
                                o0 = T.simd.vsub(T.simd.vmul(a, cv, m), T.simd.vmul(b, sv, m), m)
                                o1 = T.simd.vadd(T.simd.vmul(b, cv, m), T.simd.vmul(a, sv, m), m)
                                T.simd.vsts(
                                    k_ub[koff],
                                    T.simd.vcvt(o0, "bfloat16", round="ROUND_R"),
                                    dist="PK_B32",
                                )
                                T.simd.vsts(
                                    k_ub[koff + half],
                                    T.simd.vcvt(o1, "bfloat16", round="ROUND_R"),
                                    dist="PK_B32",
                                )
                    T.copy(q_ub, q_out[qbase : qbase + q_span])
                    T.copy(k_ub, k_out[kbase : kbase + k_span])

    return main


def bf16_add_f32(span=1024, cores=CORES):
    """Exact (float32(a) + float32(b)) rounded once to BF16 over ``tiles * span`` elements."""

    @T.prim_func
    def main(oh: T.handle, ah: T.handle, bh: T.handle, tiles: T.int64):
        out = T.match_buffer(oh, (tiles * span,), "bfloat16")
        a = T.match_buffer(ah, (tiles * span,), "bfloat16")
        b = T.match_buffer(bh, (tiles * span,), "bfloat16")
        with T.Kernel(cores) as core:
            a_ub = T.alloc_shared((span,), "bfloat16")
            b_ub = T.alloc_shared((span,), "bfloat16")
            o_ub = T.alloc_shared((span,), "bfloat16")
            T.annotate_buffer_versions({a_ub: 2, b_ub: 2, o_ub: 2})
            for step in T.Pipelined(T.ceildiv(tiles, cores), num_stages=2):
                tile = step * cores + core
                if tile < tiles:
                    base = T.cast(tile * span, "int32")
                    T.copy(a[base : base + span], a_ub)
                    T.copy(b[base : base + span], b_ub)
                    with T.SimdVF():
                        m = T.simd.pset(32)
                        for i in range(span // LANES):
                            av = T.simd.vcvt(
                                T.simd.vld(a_ub[i * LANES], dist="UNPK_B16"),
                                "float32",
                                part=0,
                            )
                            bv = T.simd.vcvt(
                                T.simd.vld(b_ub[i * LANES], dist="UNPK_B16"),
                                "float32",
                                part=0,
                            )
                            T.simd.vsts(
                                o_ub[i * LANES],
                                T.simd.vcvt(T.simd.vadd(av, bv, m), "bfloat16", round="ROUND_R"),
                                dist="PK_B32",
                            )
                    T.copy(o_ub, out[base : base + span])

    return main


def build_programs():
    yield "rope_qk_hd64_bf16", rope_qk_hd64_bf16()
    yield "rope_full_d128_qkv_bf16", rope_full_d128_qkv_bf16()
    yield "bf16_add_f32", bf16_add_f32()
