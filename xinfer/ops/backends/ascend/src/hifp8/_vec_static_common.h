// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.
//
// Shared AscendC SIMD helpers for Ascend 950DT static HiFloat8 vector kernels.
#pragma once
#include <stdint.h>
#include <tl_templates/ascend/common.h>

namespace {

static constexpr int VEC_ERR_BUF_SIZE = 1024;
static thread_local char vec_err_buf[VEC_ERR_BUF_SIZE];

static inline int64_t _hf8_grid(int64_t rows, int64_t batch) {
  constexpr int64_t cap = 64;
  int64_t need = (rows + batch - 1) / batch;
  return need < 1 ? 1 : (need < cap ? need : cap);
}

static inline int64_t _hf8_flat_grid(int64_t rows, int64_t cols) {
  int64_t total_chunks = (rows * cols) >> 6;
  int64_t want = (total_chunks + 15) >> 4;
  return want < 1 ? 1 : (want < 64 ? want : 64);
}

__simd_callee__ inline vector_hifloat8_t _clamp_float2hif8(vector_f32 v, vector_bool m32) {
  vector_f32 c_hi = simd_inst::vdup<float>(32768.0f, m32, MODE_ZEROING);
  vector_f32 c_lo = simd_inst::vdup<float>(-32768.0f, m32, MODE_ZEROING);
  return asc_float2hif8_rna_sat(
      simd_inst::vmin(simd_inst::vmax(v, c_lo, m32, MODE_ZEROING), c_hi, m32, MODE_ZEROING),
      m32, ASC_DISPERSE_FIRST_QUARTER);
}

__aicore__ inline void _safe_inv_scale(float s_val, float& pre_mul, float& inv_s) {
  if (s_val <= 0.0f) {
    pre_mul = 1.0f;
    inv_s = 0.0f;
  } else if (s_val < 0x1.0p-126f) {
    pre_mul = 0x1.0p64f;
    inv_s = 1.0f / (s_val * 0x1.0p64f);
  } else {
    pre_mul = 1.0f;
    inv_s = 1.0f / s_val;
  }
}

__simd_callee__ inline vector_f32 _rsqrt_newton2_vec(vector_f32 x, vector_bool m32) {
  vector_f32 half_x = simd_inst::vmul(simd_inst::vdup<float>(0.5f, m32, MODE_ZEROING), x, m32, MODE_ZEROING);
  vector_f32 c_15 = simd_inst::vdup<float>(1.5f, m32, MODE_ZEROING);
  vector_f32 c_one = simd_inst::vdup<float>(1.0f, m32, MODE_ZEROING);
  vector_f32 y = simd_inst::vdiv(c_one, simd_inst::vsqrt(x, m32, MODE_ZEROING), m32, MODE_ZEROING);
  vector_f32 yy = simd_inst::vmul(y, y, m32, MODE_ZEROING);
  y = simd_inst::vmul(y, simd_inst::vsub(c_15, simd_inst::vmul(half_x, yy, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, MODE_ZEROING);
  yy = simd_inst::vmul(y, y, m32, MODE_ZEROING);
  y = simd_inst::vmul(y, simd_inst::vsub(c_15, simd_inst::vmul(half_x, yy, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, MODE_ZEROING);
  return y;
}

__simd_callee__ inline void _quant_f32_to_hf8_chunk(
    __ubuf__ hifloat8_t* dst, vector_f32 y, vector_f32 vinv, vector_f32 vpre, vector_bool m32) {
  vector_f32 ys = simd_inst::vmul(simd_inst::vmul(y, vinv, m32, MODE_ZEROING), vpre, m32, MODE_ZEROING);
  vector_hifloat8_t h = _clamp_float2hif8(ys, m32);
  asc_storealign_pack_quarter((__ubuf__ uint32_t*)dst, (vector_u32&)h, 0, m32);
}

__simd_callee__ inline void _quantize_f32_ub_to_hf8(
    __ubuf__ float* yf_ub, __ubuf__ hifloat8_t* q_ub, __ubuf__ float* s_ub,
    vector_f32 amax_v, int32_t chunks, vector_bool m32) {
  simd_inst::mem_bar(VST_VLD);
  vector_f32 red = simd_inst::vcmax(amax_v, m32, MODE_ZEROING);
  vector_f32 amax_all = simd_inst::vdupv(red, m32, POS_LOWEST, MODE_ZEROING);
  vector_f32 v_scale = simd_inst::vmul(amax_all, simd_inst::vdup<float>(0.0625f, m32, MODE_ZEROING), m32, MODE_ZEROING);
  simd_inst::vsts_norm<float>(v_scale, s_ub, 0, m32);
  vector_bool pos_amax = simd_inst::vcmps_gt(amax_all, 0.0f, m32);
  vector_f32 v16 = simd_inst::vdup<float>(16.0f, m32, MODE_ZEROING);
  vector_f32 safe_amax = simd_inst::vmax(amax_all, simd_inst::vdup<float>(1e-30f, m32, MODE_ZEROING), m32, MODE_ZEROING);
  vector_f32 vinv_raw = simd_inst::vdiv(v16, safe_amax, m32, MODE_ZEROING);
  vector_f32 vinv;
  asc_select(vinv, vinv_raw, simd_inst::vdup<float>(0.0f, m32, MODE_ZEROING), pos_amax);
  for (int32_t i = 0; i < chunks; ++i) {
    vector_f32 y = simd_inst::vlds_norm<float>(yf_ub + i * 64, 0);
    vector_f32 ys = simd_inst::vmul(y, vinv, m32, MODE_ZEROING);
    vector_hifloat8_t h = _clamp_float2hif8(ys, m32);
    asc_storealign_pack_quarter((__ubuf__ uint32_t*)(q_ub + i * 64), (vector_u32&)h, 0, m32);
  }
}

__simd_vf__ inline void _scale_f32_ub_inplace_vf(__ubuf__ float* dst, int32_t cols, float inv_s) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_f32 vinv = simd_inst::vdup<float>(inv_s, m32, MODE_ZEROING);
  int32_t chunks = cols >> 6;
  for (int32_t i = 0; i < chunks; ++i) {
    vector_f32 v = simd_inst::vlds_norm<float>(dst + i * 64, 0);
    simd_inst::vsts_norm<float>(simd_inst::vmul(v, vinv, m32, MODE_ZEROING), dst + i * 64, 0, m32);
  }
  simd_inst::mem_bar(VST_VLD);
}

}  // namespace
