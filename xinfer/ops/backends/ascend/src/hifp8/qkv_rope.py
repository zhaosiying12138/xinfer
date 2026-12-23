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

"""General runtime-shape TileLang QKV + FP32 RoPE + KV-cache epilogues for Ascend 950DT.

Zero model-hardcoded names or dimensions:
- ``hf8_qkv_bias_rope_kvcache``: optional FP32 bias + FP32 rotate-half RoPE + KV-cache
  append, emitting Q in either BNSD (``q_bnsd != 0``) or BSND (``q_bnsd == 0``) layout.
- ``hf8_qkv_norm_rope_kvcache``: packed ``[Q | K | V | Gate]`` split + QK RMSNorm (FP32
  precomputed ``gamma``) + FP32 partial rotate-half RoPE + KV-cache append; ``emit_q_gate=0``
  skips Q & Gate work on layers that only populate the prompt KV cache.
- ``hf8_qkv_norm_rope_kvcache_hf8``: optional ``quantize_attention=True`` variant emitting
  per-row HiFloat8 Q and statically scaled HiFloat8 KV cache entries.
- ``hf8_qkv_norm_rope_prefill_hf8``: optional ``quantize_attention=True`` prefill variant
  emitting per-row HiFloat8 Q and BF16 BNSD K/V.
- ``hf8_quant_prompt_kv``: optional ``quantize_attention=True`` prompt KV cache quantizer.
"""

from pathlib import Path

import tilelang.ascend.language as T

from hifp8._common import (
    CORES,
    HIF8_DYN_MAX,
    HIF8_INV_DYN_MAX,
    LANES,
    PACK_COLS,
    dyn_inv_scale_vec,
    load_bf16_f32,
    pack_hif8_256,
    safe_scale_factors,
    scale_pack_hif8_256,
    store_f32_bf16,
    vec_amax_f32_broadcast,
    vec_amax_u32_broadcast,
)

_HERE = Path(__file__).resolve().parent

COMPILE_OPTIONS = ("-ffp-contract=off", f"-I{_HERE}")

STATIC_ASCENDC = {
    "hf8_qkv_bias_rope_kvcache": str(_HERE / "hf8_qkv_bias_rope_kvcache.asc"),
    "hf8_qkv_norm_rope_kvcache_hf8": str(_HERE / "hf8_qkv_norm_rope_kvcache_hf8.asc"),
    "hf8_qkv_norm_rope_prefill_hf8": str(_HERE / "hf8_qkv_norm_rope_prefill_hf8.asc"),
    "hf8_qkv_rope_split": str(_HERE / "hf8_qkv_rope_split.asc"),
}

MAX_QKV = 8192
MAX_HD = 256
VG = 128


def _rope_vec(v_a, v_prev, v_next, c_a, c_b, s_a, s_b, m_a, m_b, m32):
    """Exact FP32 rotate-half RoPE without FMA contraction (matches ``mxfp8/qkv_rope.py``)."""
    val_a = T.simd.vsub(T.simd.vmul(v_a, c_a, m32), T.simd.vmul(v_next, s_a, m32), m32)
    val_b = T.simd.vadd(T.simd.vmul(v_a, c_b, m32), T.simd.vmul(v_prev, s_b, m32), m32)
    return T.simd.vsel(val_a, T.simd.vsel(val_b, v_a, m_b), m_a)


def hf8_qkv_norm_rope_kvcache(cores=CORES, stages=2):
    """General fused ``[Q|K|V|Gate]`` or interleaved ``[Q·gate|K|V]`` QK-RMSNorm + RoPE + KV-cache write.

    Supports ``emit_q_gate == 0`` to skip Q/Gate compute and writes on final prefill layers, and
    ``q_gate_interleaved != 0`` for ``[q_0, g_0, ..., q_{H-1}, g_{H-1}, K, V]`` prefill layout.
    """

    @T.prim_func
    def main(qh: T.handle, kh: T.handle, vh: T.handle, gh: T.handle, ph: T.handle,
             qnh: T.handle, knh: T.handle, ch: T.handle, sh: T.handle,
             eps_bits: T.int64, inv_hd_bits: T.int64,
             rows: T.int64, num_heads: T.int64, kv_heads: T.int64, head_dim: T.int64,
             rot_half: T.int64, cap: T.int64, start: T.int64, emit_q_gate: T.int64,
             q_gate_interleaved: T.int64):
        q_dim = num_heads * head_dim
        kv_dim = kv_heads * head_dim
        tot_dim = 2 * q_dim + 2 * kv_dim
        q_bnsd = T.match_buffer(qh, (num_heads * rows * head_dim,), "bfloat16")
        k_cache = T.match_buffer(kh, (kv_heads * cap * head_dim,), "bfloat16")
        v_cache = T.match_buffer(vh, (kv_heads * cap * head_dim,), "bfloat16")
        gate_out = T.match_buffer(gh, (rows * q_dim,), "bfloat16")
        packed = T.match_buffer(ph, (rows * tot_dim,), "bfloat16")
        q_gamma = T.match_buffer(qnh, (head_dim,), "float32")
        k_gamma = T.match_buffer(knh, (head_dim,), "float32")
        cos_in = T.match_buffer(ch, (rows * rot_half,), "float32")
        sin_in = T.match_buffer(sh, (rows * rot_half,), "float32")

        eps = T.reinterpret("float32", T.cast(eps_bits, "uint32"))
        inv_hd = T.reinterpret("float32", T.cast(inv_hd_bits, "uint32"))
        hd32 = T.cast(head_dim, "int32")
        rh32 = T.cast(rot_half, "int32")
        two_rh32 = T.cast(2 * rot_half, "int32")
        nhead_vec = hd32 // LANES
        nh32 = T.cast(num_heads, "int32")
        nkv32 = T.cast(kv_heads, "int32")
        qd32 = T.cast(q_dim, "int32")
        kvd32 = T.cast(kv_dim, "int32")
        k_base32 = T.if_then_else(q_gate_interleaved != 0, 2 * qd32, qd32)
        v_base32 = k_base32 + kvd32

        blocks = T.max(T.int64(1), T.min(rows, T.int64(cores)))
        with T.Kernel(blocks) as core:
            qn_ub = T.alloc_shared((MAX_HD + 64,), "float32")
            kn_ub = T.alloc_shared((MAX_HD + 64,), "float32")
            in_ub = T.alloc_shared((MAX_QKV + 256,), "bfloat16")
            hd_f32 = T.alloc_shared((VG + MAX_HD + VG,), "float32")
            q_ub = T.alloc_shared((MAX_QKV // 2 + 256,), "bfloat16")
            k_ub = T.alloc_shared((MAX_QKV // 4 + 256,), "bfloat16")
            cos_ub = T.alloc_shared((VG + MAX_HD + VG,), "float32")
            sin_ub = T.alloc_shared((VG + MAX_HD + VG,), "float32")
            T.annotate_buffer_versions({in_ub: stages, k_ub: stages, cos_ub: stages, sin_ub: stages})

            T.copy(q_gamma[0 : head_dim], qn_ub[0 : head_dim])
            T.copy(k_gamma[0 : head_dim], kn_ub[0 : head_dim])

            for step in T.Pipelined(T.ceildiv(rows, blocks), num_stages=stages):
                r = step * blocks + core
                if r < rows:
                    in_off = r * tot_dim
                    cs_off = r * rot_half
                    T.copy(packed[in_off : in_off + tot_dim], in_ub[0 : tot_dim])
                    T.copy(cos_in[cs_off : cs_off + rot_half], cos_ub[VG : VG + rot_half])
                    T.copy(sin_in[cs_off : cs_off + rot_half], sin_ub[VG : VG + rot_half])
                    with T.SimdVF():
                        m32 = T.simd.pset(32, "PAT_ALL")
                        m16 = T.simd.pset(16, "PAT_ALL")
                        v_one = T.simd.vdup(1.0, "float32")
                        v_eps = T.simd.vdup(eps, "float32")
                        v_invh = T.simd.vdup(inv_hd, "float32")
                        # Process Q heads when emit_q_gate != 0
                        acc = T.simd.alloc_local((1,), "float32")
                        if emit_q_gate != 0:
                            for hq in T.serial(nh32):
                                q_src_base = T.if_then_else(q_gate_interleaved != 0, 2 * hq * hd32, hq * hd32)
                                acc[0] = T.simd.vdup(0.0, "float32")
                                for p in T.serial(nhead_vec):
                                    vo = q_src_base + p * LANES
                                    vv = load_bf16_f32(in_ub, vo, m16)
                                    T.simd.vsts(hd_f32[VG + p * LANES], vv, m32, dist="NORM_B32")
                                    acc[0] = T.simd.vadd(acc[0], T.simd.vmul(vv, vv, m32), m32)
                                T.simd.mem_bar("VST_VLD")
                                total = T.simd.vdupv(T.simd.vcadd(acc[0], m32), m32)
                                inv_rms = T.simd.vdiv(v_one, T.simd.vsqrt(T.simd.vadd(T.simd.vmul(total, v_invh, m32), v_eps, m32), m32, precision="ftz_true"), m32, precision="ftz_true")
                                for p in T.serial(nhead_vec):
                                    lo = p * LANES
                                    nv = T.simd.vmul(T.simd.vmul(T.simd.vld(hd_f32[VG + lo]), inv_rms, m32), T.simd.vld(qn_ub[lo]), m32)
                                    T.simd.vsts(hd_f32[VG + lo], nv, m32, dist="NORM_B32")
                                T.simd.mem_bar("VST_VLD")
                                for p in T.serial(nhead_vec):
                                    local = p * LANES
                                    vi32 = T.simd.vci(local, "int32")
                                    m_a = T.simd.vcmps(vi32, rh32, m32, op="lt")
                                    m_b = T.simd.pand(T.simd.vcmps(vi32, rh32, m32, op="ge"),
                                                      T.simd.vcmps(vi32, two_rh32, m32, op="lt"), m32)
                                    res = _rope_vec(
                                        T.simd.vld(hd_f32[VG + local]),
                                        T.simd.vld(hd_f32[VG + local - rh32]),
                                        T.simd.vld(hd_f32[VG + local + rh32]),
                                        T.simd.vld(cos_ub[VG + local]),
                                        T.simd.vld(cos_ub[VG + local - rh32]),
                                        T.simd.vld(sin_ub[VG + local]),
                                        T.simd.vld(sin_ub[VG + local - rh32]),
                                        m_a, m_b, m32,
                                    )
                                    store_f32_bf16(q_ub, hq * hd32 + local, res, m16)
                                T.simd.mem_bar("VLD_VST")
                        # Process K heads
                        for hk in T.serial(nkv32):
                            acc[0] = T.simd.vdup(0.0, "float32")
                            for p in T.serial(nhead_vec):
                                vo = k_base32 + hk * hd32 + p * LANES
                                vv = load_bf16_f32(in_ub, vo, m16)
                                T.simd.vsts(hd_f32[VG + p * LANES], vv, m32, dist="NORM_B32")
                                acc[0] = T.simd.vadd(acc[0], T.simd.vmul(vv, vv, m32), m32)
                            T.simd.mem_bar("VST_VLD")
                            total = T.simd.vdupv(T.simd.vcadd(acc[0], m32), m32)
                            inv_rms = T.simd.vdiv(v_one, T.simd.vsqrt(T.simd.vadd(T.simd.vmul(total, v_invh, m32), v_eps, m32), m32, precision="ftz_true"), m32, precision="ftz_true")
                            for p in T.serial(nhead_vec):
                                lo = p * LANES
                                nv = T.simd.vmul(T.simd.vmul(T.simd.vld(hd_f32[VG + lo]), inv_rms, m32), T.simd.vld(kn_ub[lo]), m32)
                                T.simd.vsts(hd_f32[VG + lo], nv, m32, dist="NORM_B32")
                            T.simd.mem_bar("VST_VLD")
                            for p in T.serial(nhead_vec):
                                local = p * LANES
                                vi32 = T.simd.vci(local, "int32")
                                m_a = T.simd.vcmps(vi32, rh32, m32, op="lt")
                                m_b = T.simd.pand(T.simd.vcmps(vi32, rh32, m32, op="ge"),
                                                  T.simd.vcmps(vi32, two_rh32, m32, op="lt"), m32)
                                res = _rope_vec(
                                    T.simd.vld(hd_f32[VG + local]),
                                    T.simd.vld(hd_f32[VG + local - rh32]),
                                    T.simd.vld(hd_f32[VG + local + rh32]),
                                    T.simd.vld(cos_ub[VG + local]),
                                    T.simd.vld(cos_ub[VG + local - rh32]),
                                    T.simd.vld(sin_ub[VG + local]),
                                    T.simd.vld(sin_ub[VG + local - rh32]),
                                    m_a, m_b, m32,
                                )
                                store_f32_bf16(k_ub, hk * hd32 + local, res, m16)
                            T.simd.mem_bar("VLD_VST")

                    if emit_q_gate != 0:
                        for hq in T.serial(nh32):
                            hq64 = T.cast(hq, "int64")
                            T.copy(q_ub[hq * hd32 : hq * hd32 + hd32],
                                   q_bnsd[(hq64 * rows + r) * head_dim : (hq64 * rows + r) * head_dim + head_dim])
                        if q_gate_interleaved != 0:
                            for hq in T.serial(nh32):
                                hq64 = T.cast(hq, "int64")
                                T.copy(in_ub[(2 * hq + 1) * hd32 : (2 * hq + 1) * hd32 + hd32],
                                       gate_out[r * q_dim + hq64 * head_dim : r * q_dim + hq64 * head_dim + head_dim])
                        else:
                            T.copy(in_ub[qd32 + 2 * kvd32 : qd32 + 2 * kvd32 + qd32],
                                   gate_out[r * q_dim : r * q_dim + q_dim])
                    for hk in T.serial(nkv32):
                        hk64 = T.cast(hk, "int64")
                        dst_off = (hk64 * cap + start + r) * head_dim
                        T.copy(k_ub[hk * hd32 : hk * hd32 + hd32], k_cache[dst_off : dst_off + head_dim])
                        T.copy(in_ub[v_base32 + hk * hd32 : v_base32 + hk * hd32 + hd32],
                               v_cache[dst_off : dst_off + head_dim])

    return main


def hf8_quant_prompt_kv(cores=CORES):
    """Quantize BF16 ``prompt_kv[n_slots, 2, 1, kv_heads, p, head_dim]`` to padded HiFloat8 KV cache."""

    @T.prim_func
    def main(ch: T.handle, kvsh: T.handle, s5h: T.handle, pkh: T.handle,
             n_slots: T.int64, kv_heads: T.int64, p: T.int64, cap: T.int64, head_dim: T.int64):
        n_planes = n_slots * 2
        cache_hf8 = T.match_buffer(ch, (n_planes * kv_heads * cap * head_dim,), "uint8")
        kv_scales = T.match_buffer(kvsh, (n_planes,), "float32")
        scales_5 = T.match_buffer(s5h, (n_slots * 5,), "float32")
        prompt_kv = T.match_buffer(pkh, (n_planes * kv_heads * p * head_dim,), "bfloat16")
        tile_elems = 2048
        packs = tile_elems // PACK_COLS

        blocks = T.max(T.int64(1), T.min(n_planes, T.int64(cores)))
        with T.Kernel(blocks) as core:
            x_ub = T.alloc_shared((tile_elems + 256,), "bfloat16")
            q_ub = T.alloc_shared((tile_elems + 256,), "uint8")
            cm_ub = T.alloc_shared((64,), "uint32")
            s_out_ub = T.alloc_shared((64,), "float32")
            for step in T.serial(T.ceildiv(n_planes, blocks)):
                bid = step * blocks + core
                if bid < n_planes:
                    slot = bid // 2
                    kv_idx = bid % 2
                    src_plane = bid * kv_heads * p * head_dim
                    dst_plane = bid * kv_heads * cap * head_dim
                    plane_elems = kv_heads * p * head_dim
                    # Pass 1: plane amax
                    p_max = T.alloc_local((1,), "float32")
                    p_max[0] = T.float32(0.0)
                    n_tiles = T.cast((plane_elems + tile_elems - 1) // tile_elems, "int32")
                    for ti in T.serial(n_tiles):
                        off = T.cast(ti, "int64") * tile_elems
                        rem = plane_elems - off
                        if rem >= tile_elems:
                            T.copy(prompt_kv[src_plane + off : src_plane + off + tile_elems], x_ub[0 : tile_elems])
                            with T.SimdVF():
                                m32 = T.simd.pset(32, "PAT_ALL")
                                m16 = T.simd.pset(16, "PAT_ALL")
                                m_vl1 = T.simd.pset(32, "PAT_VL1")
                                vz = T.simd.vdup(0, "uint32")
                                am = T.simd.alloc_local((4,), "float32")
                                for j in range(4):
                                    am[j] = T.simd.vdup(0.0, "float32")
                                for pk in range(packs):
                                    pb = pk * PACK_COLS
                                    am[0] = T.simd.vmax(am[0], T.simd.vabs(load_bf16_f32(x_ub, pb, m16), m32), m32)
                                    am[1] = T.simd.vmax(am[1], T.simd.vabs(load_bf16_f32(x_ub, pb + 64, m16), m32), m32)
                                    am[2] = T.simd.vmax(am[2], T.simd.vabs(load_bf16_f32(x_ub, pb + 128, m16), m32), m32)
                                    am[3] = T.simd.vmax(am[3], T.simd.vabs(load_bf16_f32(x_ub, pb + 192, m16), m32), m32)
                                mx = T.simd.vmax(T.simd.vmax(am[0], am[1], m32), T.simd.vmax(am[2], am[3], m32), m32)
                                T.simd.vscatter(vec_amax_u32_broadcast(mx, m32), cm_ub[0], vz, m_vl1)
                        else:
                            with T.SimdVF():
                                z16 = T.simd.pset(16, "PAT_ALL")
                                zv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
                                for zb in range(tile_elems // 64):
                                    T.simd.vsts(x_ub[zb * 64], zv, z16, dist="PK_B32")
                            for sub in range(tile_elems // 64):
                                if sub * 64 < rem:
                                    T.copy(prompt_kv[src_plane + off + sub * 64 : src_plane + off + sub * 64 + 64],
                                           x_ub[sub * 64 : sub * 64 + 64])
                            with T.SimdVF():
                                m32 = T.simd.pset(32, "PAT_ALL")
                                m16 = T.simd.pset(16, "PAT_ALL")
                                m_vl1 = T.simd.pset(32, "PAT_VL1")
                                vz = T.simd.vdup(0, "uint32")
                                am = T.simd.alloc_local((4,), "float32")
                                for j in range(4):
                                    am[j] = T.simd.vdup(0.0, "float32")
                                for pk in range(packs):
                                    pb = pk * PACK_COLS
                                    am[0] = T.simd.vmax(am[0], T.simd.vabs(load_bf16_f32(x_ub, pb, m16), m32), m32)
                                    am[1] = T.simd.vmax(am[1], T.simd.vabs(load_bf16_f32(x_ub, pb + 64, m16), m32), m32)
                                    am[2] = T.simd.vmax(am[2], T.simd.vabs(load_bf16_f32(x_ub, pb + 128, m16), m32), m32)
                                    am[3] = T.simd.vmax(am[3], T.simd.vabs(load_bf16_f32(x_ub, pb + 192, m16), m32), m32)
                                mx = T.simd.vmax(T.simd.vmax(am[0], am[1], m32), T.simd.vmax(am[2], am[3], m32), m32)
                                T.simd.vscatter(vec_amax_u32_broadcast(mx, m32), cm_ub[0], vz, m_vl1)
                        cur = T.reinterpret("float32", cm_ub[0])
                        if cur > p_max[0]:
                            p_max[0] = cur

                    amax = p_max[0]
                    scale = amax * T.float32(HIF8_INV_DYN_MAX)
                    pm_raw, iv_raw = safe_scale_factors(scale)
                    s_out_ub[4] = pm_raw
                    s_out_ub[5] = iv_raw
                    pre_mul = s_out_ub[4]
                    inv_s = s_out_ub[5]
                    s_out_ub[0] = scale
                    T.copy(s_out_ub[0:1], kv_scales[bid : bid + 1])
                    if kv_idx == 0:
                        s_out_ub[0] = T.float32(1.0)
                        s_out_ub[1] = scale
                        s_out_ub[8] = T.float32(HIF8_INV_DYN_MAX)
                        s_out_ub[9] = T.float32(0.0)
                        T.copy(s_out_ub[0:2], scales_5[slot * 5 : slot * 5 + 2])
                        T.copy(s_out_ub[8:10], scales_5[slot * 5 + 3 : slot * 5 + 5])
                    else:
                        s_out_ub[0] = scale
                        T.copy(s_out_ub[0:1], scales_5[slot * 5 + 2 : slot * 5 + 3])

                    # Pass 2: quantize per KV head into padded cap stride
                    head_elems = p * head_dim
                    nh_tiles = T.cast((head_elems + tile_elems - 1) // tile_elems, "int32")
                    for hk in T.serial(T.cast(kv_heads, "int32")):
                        hk64 = T.cast(hk, "int64")
                        h_src = src_plane + hk64 * head_elems
                        h_dst = dst_plane + hk64 * cap * head_dim
                        for ti in T.serial(nh_tiles):
                            off = T.cast(ti, "int64") * tile_elems
                            rem = head_elems - off
                            if rem >= tile_elems:
                                T.copy(prompt_kv[h_src + off : h_src + off + tile_elems], x_ub[0 : tile_elems])
                                with T.SimdVF():
                                    m32 = T.simd.pset(32, "PAT_ALL")
                                    m16 = T.simd.pset(16, "PAT_ALL")
                                    m8 = T.simd.pset(8, "PAT_ALL")
                                    v_pre = T.simd.vdup(pre_mul, "float32")
                                    v_inv = T.simd.vdup(inv_s, "float32")
                                    for pk in range(packs):
                                        pb = pk * PACK_COLS
                                        r0 = load_bf16_f32(x_ub, pb, m16)
                                        r1 = load_bf16_f32(x_ub, pb + 64, m16)
                                        r2 = load_bf16_f32(x_ub, pb + 128, m16)
                                        r3 = load_bf16_f32(x_ub, pb + 192, m16)
                                        T.simd.vsts(q_ub[pb], scale_pack_hif8_256(r0, r1, r2, r3, v_pre, v_inv, m32, m8), m8, dist="NORM_B8")
                                T.copy(q_ub[0 : tile_elems], cache_hf8[h_dst + off : h_dst + off + tile_elems])
                            else:
                                with T.SimdVF():
                                    z16 = T.simd.pset(16, "PAT_ALL")
                                    zv = T.simd.vcvt(T.simd.vdup(0.0, "float32"), "bfloat16", round="ROUND_R")
                                    for zb in range(tile_elems // 64):
                                        T.simd.vsts(x_ub[zb * 64], zv, z16, dist="PK_B32")
                                for sub in range(tile_elems // 64):
                                    if sub * 64 < rem:
                                        T.copy(prompt_kv[h_src + off + sub * 64 : h_src + off + sub * 64 + 64],
                                               x_ub[sub * 64 : sub * 64 + 64])
                                with T.SimdVF():
                                    m32 = T.simd.pset(32, "PAT_ALL")
                                    m16 = T.simd.pset(16, "PAT_ALL")
                                    m8 = T.simd.pset(8, "PAT_ALL")
                                    v_pre = T.simd.vdup(pre_mul, "float32")
                                    v_inv = T.simd.vdup(inv_s, "float32")
                                    for pk in range(packs):
                                        pb = pk * PACK_COLS
                                        r0 = load_bf16_f32(x_ub, pb, m16)
                                        r1 = load_bf16_f32(x_ub, pb + 64, m16)
                                        r2 = load_bf16_f32(x_ub, pb + 128, m16)
                                        r3 = load_bf16_f32(x_ub, pb + 192, m16)
                                        T.simd.vsts(q_ub[pb], scale_pack_hif8_256(r0, r1, r2, r3, v_pre, v_inv, m32, m8), m8, dist="NORM_B8")
                                for sub in range(tile_elems // 64):
                                    if sub * 64 < rem:
                                        T.copy(q_ub[sub * 64 : sub * 64 + 64],
                                               cache_hf8[h_dst + off + sub * 64 : h_dst + off + sub * 64 + 64])

    return main


def build_programs():
    yield "hf8_qkv_norm_rope_kvcache", hf8_qkv_norm_rope_kvcache()
    yield "hf8_quant_prompt_kv", hf8_quant_prompt_kv()
