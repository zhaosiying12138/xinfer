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

"""Pure TileLang SIMD building blocks shared across ``src/hifp8/`` vector kernels.

Pure helpers return vector values only; all UB/GM memory transfers stay inside each
kernel's ``main``.
"""

import tilelang.ascend.language as T

CORES = 64
PACK_COLS = 256
LANES = 64
HIF8_DYN_MAX = 16.0
HIF8_INV_DYN_MAX = 0.0625


def load_bf16_f32(buf, idx, m16):
    return T.simd.vcvt(T.simd.vld(buf[idx], dist="UNPK_B16"), "float32", m16, part=0)


def load_w_f32(buf, idx, m16, w_is_f32):
    """Load 64 weight elements from a unified byte/f32/bf16 UB buffer is handled by callers."""
    return T.simd.vld(buf[idx]) if w_is_f32 else load_bf16_f32(buf, idx, m16)


def store_f32_bf16(buf, idx, v, m16):
    return T.simd.vsts(buf[idx], T.simd.vcvt(v, "bfloat16", round="ROUND_R"), m16, dist="PK_B32")


def pack_hif8_256(s0, s1, s2, s3, m32, m8):
    """Convert four 64-lane FP32 vectors to 256 contiguous HiFloat8 bytes (RNA + sat <= 32768)."""
    pr_a = T.simd.vdintlv(s0, s1)
    pr_b = T.simd.vdintlv(s2, s3)
    e01, o01 = T.simd.pair_get(pr_a, 0), T.simd.pair_get(pr_a, 1)
    e23, o23 = T.simd.pair_get(pr_b, 0), T.simd.pair_get(pr_b, 1)
    pr_c = T.simd.vdintlv(e01, e23)
    pr_d = T.simd.vdintlv(o01, o23)
    q0, q2 = T.simd.pair_get(pr_c, 0), T.simd.pair_get(pr_c, 1)
    q1, q3 = T.simd.pair_get(pr_d, 0), T.simd.pair_get(pr_d, 1)
    fp0 = T.simd.vcvt(q0, "float8_e4m3", m32, round="ROUND_H", sat=True, part=0)
    fp1 = T.simd.vcvt(q1, "float8_e4m3", m32, round="ROUND_H", sat=True, part=1)
    fp2 = T.simd.vcvt(q2, "float8_e4m3", m32, round="ROUND_H", sat=True, part=2)
    fp3 = T.simd.vcvt(q3, "float8_e4m3", m32, round="ROUND_H", sat=True, part=3)
    o0 = T.simd.vor(T.reinterpret("uint8x256", fp0), T.reinterpret("uint8x256", fp1), m8)
    o1 = T.simd.vor(T.reinterpret("uint8x256", fp2), T.reinterpret("uint8x256", fp3), m8)
    return T.simd.vor(o0, o1, m8)


def scale_pack_hif8_256(r0, r1, r2, r3, v_pre, v_inv, m32, m8):
    """Apply ``(r * v_pre) * v_inv`` and pack 256 contiguous HiFloat8 bytes."""
    s0 = T.simd.vmul(T.simd.vmul(r0, v_pre, m32), v_inv, m32)
    s1 = T.simd.vmul(T.simd.vmul(r1, v_pre, m32), v_inv, m32)
    s2 = T.simd.vmul(T.simd.vmul(r2, v_pre, m32), v_inv, m32)
    s3 = T.simd.vmul(T.simd.vmul(r3, v_pre, m32), v_inv, m32)
    return pack_hif8_256(s0, s1, s2, s3, m32, m8)


def vec_amax_f32_broadcast(amax_v, m32):
    """Reduce 64 non-negative FP32 lanes to their maximum, broadcast to all 64 lanes."""
    u = T.reinterpret("uint32x64", T.simd.vabs(amax_v, m32))
    d1 = T.simd.vcgmax(u, m32)
    d2 = T.simd.vcgmax(d1, m32)
    return T.reinterpret("float32x64", T.simd.vdupv(d2, m32))


def vec_amax_u32_broadcast(amax_v, m32):
    """Reduce 64 non-negative FP32 lanes to their maximum as uint32 bit-pattern broadcast."""
    u = T.reinterpret("uint32x64", T.simd.vabs(amax_v, m32))
    d1 = T.simd.vcgmax(u, m32)
    d2 = T.simd.vcgmax(d1, m32)
    return T.simd.vdupv(d2, m32)


def nan_safe_abs(v, m32):
    """Return ``abs(v)`` with NaN lanes mapped to ``0.0`` so amax ignores NaN elements."""
    av = T.simd.vabs(v, m32)
    not_nan = T.simd.vcmps(av, 0.0, m32, op="ge")
    return T.simd.vsel(av, T.simd.vdup(0.0, "float32"), not_nan)


def dyn_inv_scale_vec(amax_all, m32):
    """Return ``(scale_vec, inv_scale_vec)`` for NaN-safe ``amax_all`` (0 -> scale=0, inv=0)."""
    not_nan = T.simd.vcmps(amax_all, 0.0, m32, op="ge")
    amax_all = T.simd.vsel(amax_all, T.simd.vdup(0.0, "float32"), not_nan)
    v_scale = T.simd.vmul(amax_all, T.simd.vdup(HIF8_INV_DYN_MAX, "float32"), m32)
    pos = T.simd.vcmps(amax_all, 0.0, m32, op="gt")
    safe = T.simd.vmax(amax_all, T.simd.vdup(1e-30, "float32"), m32)
    inv_raw = T.simd.vdiv(T.simd.vdup(HIF8_DYN_MAX, "float32"), safe, m32, precision="ftz_true")
    v_inv = T.simd.vsel(inv_raw, T.simd.vdup(0.0, "float32"), pos)
    return v_scale, v_inv


def rms_inv_denom(acc0, acc1, acc2, acc3, m32, v_invk, v_eps, v_one):
    """Compute broadcast ``1 / sqrt(sum(acc) * inv_k + eps)`` in FP32."""
    sm = T.simd.vadd(T.simd.vadd(acc0, acc1, m32), T.simd.vadd(acc2, acc3, m32), m32)
    total = T.simd.vdupv(T.simd.vcadd(sm, m32), m32)
    denom = T.simd.vadd(T.simd.vmul(total, v_invk, m32), v_eps, m32)
    sq = T.simd.vsqrt(denom, m32, precision="ftz_true")
    return T.simd.vdiv(v_one, sq, m32, precision="ftz_true")


def silu_mul_f32(g, u, m32):
    neg_g = T.simd.vmins(T.simd.vmuls(g, -1.0, m32), 80.0, m32)
    e = T.simd.vexp(neg_g, m32, precision="ftz_true")
    sig = T.simd.vdiv(g, T.simd.vadd(T.simd.vdup(1.0, "float32"), e, m32), m32, precision="ftz_true")
    return T.simd.vmul(sig, u, m32)


def gelu_tanh_f32(x, m32):
    c_one = T.simd.vdup(1.0, "float32")
    x2 = T.simd.vmul(x, x, m32)
    poly = T.simd.vadd(c_one, T.simd.vmuls(x2, 0.044715, m32), m32)
    z = T.simd.vmuls(T.simd.vmul(x, poly, m32), 1.5957691216057308, m32)
    az = T.simd.vmins(T.simd.vabs(z, m32), 80.0, m32)
    e = T.simd.vexp(T.simd.vneg(az, m32), m32, precision="ftz_true")
    inv_d = T.simd.vdiv(c_one, T.simd.vadd(c_one, e, m32), m32, precision="ftz_true")
    neg_z = T.simd.vcmps(z, 0.0, m32, op="lt")
    num = T.simd.vsel(T.simd.vmul(x, e, m32), x, neg_z)
    return T.simd.vmul(num, inv_d, m32)


def gelu_exact_f32(x, m32):
    """Abramowitz & Stegun 7.1.26 erf approximation (< 1.5e-7 error) for exact GELU."""
    c_one = T.simd.vdup(1.0, "float32")
    z = T.simd.vmuls(T.simd.vabs(x, m32), 0.7071067811865475, m32)
    t = T.simd.vdiv(c_one, T.simd.vadd(c_one, T.simd.vmuls(z, 0.3275911, m32), m32), m32, precision="ftz_true")
    e = T.simd.vexp(T.simd.vneg(T.simd.vmins(T.simd.vmul(z, z, m32), 80.0, m32), m32), m32, precision="ftz_true")
    p = T.simd.vadds(T.simd.vmuls(t, 1.061405429, m32), -1.453152027, m32)
    p = T.simd.vadds(T.simd.vmul(p, t, m32), 1.421413741, m32)
    p = T.simd.vadds(T.simd.vmul(p, t, m32), -0.284496736, m32)
    p = T.simd.vadds(T.simd.vmul(p, t, m32), 0.254829592, m32)
    r = T.simd.vmuls(T.simd.vmul(T.simd.vmul(p, t, m32), e, m32), 0.5, m32)
    f = T.simd.vsel(r, T.simd.vsub(c_one, r, m32), T.simd.vcmps(x, 0.0, m32, op="lt"))
    return T.simd.vmul(x, f, m32)


def safe_scale_factors(s_val):
    """Return ``(pre_mul, inv_s)`` in FP32 avoiding division by zero or subnormal overflow."""
    # Evaluate cleanly as TileLang scalar conditionals inside main via helper.
    pre_mul = T.if_then_else(
        s_val <= T.float32(0.0),
        T.float32(1.0),
        T.if_then_else(s_val < T.float32(1.17549435e-38), T.float32(18446744073709551616.0), T.float32(1.0)),
    )
    inv_s = T.if_then_else(
        s_val <= T.float32(0.0),
        T.float32(0.0),
        T.if_then_else(
            s_val < T.float32(1.17549435e-38),
            T.float32(1.0) / (s_val * T.float32(18446744073709551616.0)),
            T.float32(1.0) / s_val,
        ),
    )
    return pre_mul, inv_s


def vdup_f32_bits(bits):
    """Broadcast IEEE-754 float32 bits (int64 scalar) into a 64-lane FP32 vector without scalar bitcast."""
    return T.reinterpret("float32x64", T.simd.vdup(T.cast(bits, "uint32"), "uint32"))
