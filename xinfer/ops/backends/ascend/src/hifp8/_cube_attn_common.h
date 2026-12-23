#pragma once
#include <stdint.h>
#include <stdio.h>
#include <tl_templates/ascend/common.h>
#include <tl_templates/ascend/gemm.h>

namespace {

__simd_callee__ inline vector_hifloat8_t _clamp_float2hif8(vector_f32 v, vector_bool m32) {
  vector_f32 c_hi = simd_inst::vdup<float>(32768.0f, m32, MODE_ZEROING);
  vector_f32 c_lo = simd_inst::vdup<float>(-32768.0f, m32, MODE_ZEROING);
  return asc_float2hif8_rna_sat(
      simd_inst::vmin(simd_inst::vmax(v, c_lo, m32, MODE_ZEROING), c_hi, m32, MODE_ZEROING),
      m32, ASC_DISPERSE_FIRST_QUARTER);
}

#define ERROR_BUF_SIZE 1024
static thread_local char attn_err_buf[ERROR_BUF_SIZE];

template <int ROWS>
__simd_vf__ inline void _init_online_state_vf(__ubuf__ float* o_acc, __ubuf__ float* m_ub, __ubuf__ float* l_ub, int32_t d_elems) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_f32 vzero = simd_inst::vdup<float>(0.0f, m32, MODE_ZEROING);
  vector_f32 vninf = simd_inst::vdup<float>(-1e30f, m32, MODE_ZEROING);
  int32_t chunks = (ROWS * d_elems) >> 6;
  for (int32_t i = 0; i < chunks; ++i) {
    simd_inst::vsts_norm<float>(vzero, o_acc + i * 64, 0, m32);
  }
  simd_inst::vsts_norm<float>(vninf, m_ub, 0, m32);
  simd_inst::vsts_norm<float>(vzero, l_ub, 0, m32);
  simd_inst::mem_bar(VST_VLD);
}

// ROWS = 16, 32, or 64; 128 key columns per chunk (s_ub stride 128, p_ub stride 128).
// Causal when is_causal != 0: row r has q_pos = q_base + (r & 15),
// visible cols < min(k_valid, q_pos - k_start + 1).
template <int ROWS>
__simd_vf__ inline void _online_softmax_p_vf(
    __ubuf__ float* s_ub, __ubuf__ hifloat8_t* p_ub, __ubuf__ float* m_ub,
    __ubuf__ float* l_ub, __ubuf__ float* alpha_ub,
    float s_scale, float inv_p_scale, int32_t q_base, int32_t k_start, int32_t k_valid, int32_t is_causal) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_bool one = asc_create_mask_b32(PAT_VL1);
  vector_f32 vzero = simd_inst::vdup<float>(0.0f, m32, MODE_ZEROING);
  vector_f32 vninf = simd_inst::vdup<float>(-1e30f, m32, MODE_ZEROING);
  vector_f32 vs = simd_inst::vdup<float>(s_scale, m32, MODE_ZEROING);
  vector_f32 vinvp = simd_inst::vdup<float>(inv_p_scale, m32, MODE_ZEROING);

  if (!is_causal && k_valid == 128) {
    for (int32_t r = 0; r < ROWS; ++r) {
      vector_f32 s0 = simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + r * 128, 0), vs, m32, MODE_ZEROING);
      vector_f32 s1 = simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + r * 128 + 64, 0), vs, m32, MODE_ZEROING);

      vector_f32 row_max_v = simd_inst::vdupv(
          simd_inst::vcmax(simd_inst::vmax(s0, s1, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
      vector_f32 m_old_v = simd_inst::vlds_brc_elem<float>(m_ub + r, 0);
      vector_f32 m_new_v = simd_inst::vmax(m_old_v, row_max_v, m32, MODE_ZEROING);
      vector_f32 alpha_v = simd_inst::vexpdif(m_old_v, m_new_v, m32);
      vector_f32 p0 = simd_inst::vexpdif(s0, m_new_v, m32);
      vector_f32 p1 = simd_inst::vexpdif(s1, m_new_v, m32);
      vector_f32 row_sum_v = simd_inst::vdupv(
          simd_inst::vcadd(simd_inst::vadd(p0, p1, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
      vector_f32 l_old_v = simd_inst::vlds_brc_elem<float>(l_ub + r, 0);
      vector_f32 l_new_v = simd_inst::vadd(simd_inst::vmul(l_old_v, alpha_v, m32, MODE_ZEROING), row_sum_v, m32, MODE_ZEROING);

      simd_inst::vsts_1st(m_new_v, m_ub + r, 0, one);
      simd_inst::vsts_1st(l_new_v, l_ub + r, 0, one);
      simd_inst::vsts_1st(alpha_v, alpha_ub + r, 0, one);

      vector_hifloat8_t h0 = _clamp_float2hif8(simd_inst::vmul(p0, vinvp, m32, MODE_ZEROING), m32);
      vector_hifloat8_t h1 = _clamp_float2hif8(simd_inst::vmul(p1, vinvp, m32, MODE_ZEROING), m32);
      asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + r * 128), (vector_u32&)h0, 0, m32);
      asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + r * 128 + 64), (vector_u32&)h1, 0, m32);
    }
    simd_inst::mem_bar(VST_VLD);
    return;
  }

  for (int32_t r = 0; r < ROWS; ++r) {
    int32_t row_vis_end = k_valid;
    if (is_causal) {
      int32_t q_pos = q_base + (r & 15);
      row_vis_end = q_pos - k_start + 1;
      if (row_vis_end > k_valid) row_vis_end = k_valid;
      if (row_vis_end < 0) row_vis_end = 0;
    }

    vector_f32 s0 = simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + r * 128, 0), vs, m32, MODE_ZEROING);
    vector_f32 s1 = simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + r * 128 + 64, 0), vs, m32, MODE_ZEROING);

    if (row_vis_end < 64) {
      uint32_t cnt0 = (uint32_t)row_vis_end;
      vector_bool keep0 = asc_update_mask_b32(cnt0);
      s0 = simd_inst::vsel(s0, vninf, keep0);
      s1 = vninf;
    } else if (row_vis_end < 128) {
      uint32_t cnt1 = (uint32_t)(row_vis_end - 64);
      vector_bool keep1 = asc_update_mask_b32(cnt1);
      s1 = simd_inst::vsel(s1, vninf, keep1);
    }

    vector_f32 row_max_v = simd_inst::vdupv(
        simd_inst::vcmax(simd_inst::vmax(s0, s1, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
    vector_f32 m_old_v = simd_inst::vlds_brc_elem<float>(m_ub + r, 0);
    vector_f32 m_new_v = simd_inst::vmax(m_old_v, row_max_v, m32, MODE_ZEROING);
    vector_f32 alpha_v = simd_inst::vexpdif(m_old_v, m_new_v, m32);
    vector_f32 p0 = simd_inst::vexpdif(s0, m_new_v, m32);
    vector_f32 p1 = simd_inst::vexpdif(s1, m_new_v, m32);
    if (row_vis_end == 0) {
      p0 = vzero;
      p1 = vzero;
      alpha_v = vzero;
    }
    vector_f32 row_sum_v = simd_inst::vdupv(
        simd_inst::vcadd(simd_inst::vadd(p0, p1, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
    vector_f32 l_old_v = simd_inst::vlds_brc_elem<float>(l_ub + r, 0);
    vector_f32 l_new_v = simd_inst::vadd(simd_inst::vmul(l_old_v, alpha_v, m32, MODE_ZEROING), row_sum_v, m32, MODE_ZEROING);

    simd_inst::vsts_1st(m_new_v, m_ub + r, 0, one);
    simd_inst::vsts_1st(l_new_v, l_ub + r, 0, one);
    simd_inst::vsts_1st(alpha_v, alpha_ub + r, 0, one);

    vector_hifloat8_t h0 = _clamp_float2hif8(simd_inst::vmul(p0, vinvp, m32, MODE_ZEROING), m32);
    vector_hifloat8_t h1 = _clamp_float2hif8(simd_inst::vmul(p1, vinvp, m32, MODE_ZEROING), m32);
    asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + r * 128), (vector_u32&)h0, 0, m32);
    asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + r * 128 + 64), (vector_u32&)h1, 0, m32);
  }
  simd_inst::mem_bar(VST_VLD);
}

template <int ROWS>
__simd_vf__ inline void _online_softmax_p_qr_vf(
    __ubuf__ float* s_ub, __ubuf__ hifloat8_t* p_ub, __ubuf__ float* m_ub,
    __ubuf__ float* l_ub, __ubuf__ float* alpha_ub, __ubuf__ float* q_s_ub,
    float k_attn_s, float inv_p_scale, int32_t q_base, int32_t k_start, int32_t k_valid, int32_t is_causal) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_bool one = asc_create_mask_b32(PAT_VL1);
  vector_f32 vzero = simd_inst::vdup<float>(0.0f, m32, MODE_ZEROING);
  vector_f32 vninf = simd_inst::vdup<float>(-1e30f, m32, MODE_ZEROING);
  vector_f32 vkattn = simd_inst::vdup<float>(k_attn_s, m32, MODE_ZEROING);
  vector_f32 vinvp = simd_inst::vdup<float>(inv_p_scale, m32, MODE_ZEROING);

  if (!is_causal && k_valid == 128) {
    for (int32_t r = 0; r < ROWS; ++r) {
      vector_f32 vs = simd_inst::vmul(simd_inst::vlds_brc_elem<float>(q_s_ub + (r & 15), 0), vkattn, m32, MODE_ZEROING);
      vector_f32 s0 = simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + r * 128, 0), vs, m32, MODE_ZEROING);
      vector_f32 s1 = simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + r * 128 + 64, 0), vs, m32, MODE_ZEROING);
      vector_f32 row_max_v = simd_inst::vdupv(
          simd_inst::vcmax(simd_inst::vmax(s0, s1, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
      vector_f32 m_old_v = simd_inst::vlds_brc_elem<float>(m_ub + r, 0);
      vector_f32 m_new_v = simd_inst::vmax(m_old_v, row_max_v, m32, MODE_ZEROING);
      vector_f32 alpha_v = simd_inst::vexpdif(m_old_v, m_new_v, m32);
      vector_f32 p0 = simd_inst::vexpdif(s0, m_new_v, m32);
      vector_f32 p1 = simd_inst::vexpdif(s1, m_new_v, m32);
      vector_f32 row_sum_v = simd_inst::vdupv(
          simd_inst::vcadd(simd_inst::vadd(p0, p1, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
      vector_f32 l_new_v = simd_inst::vadd(simd_inst::vmul(simd_inst::vlds_brc_elem<float>(l_ub + r, 0), alpha_v, m32, MODE_ZEROING), row_sum_v, m32, MODE_ZEROING);
      simd_inst::vsts_1st(m_new_v, m_ub + r, 0, one);
      simd_inst::vsts_1st(l_new_v, l_ub + r, 0, one);
      simd_inst::vsts_1st(alpha_v, alpha_ub + r, 0, one);
      vector_hifloat8_t h0 = _clamp_float2hif8(simd_inst::vmul(p0, vinvp, m32, MODE_ZEROING), m32);
      vector_hifloat8_t h1 = _clamp_float2hif8(simd_inst::vmul(p1, vinvp, m32, MODE_ZEROING), m32);
      asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + r * 128), (vector_u32&)h0, 0, m32);
      asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + r * 128 + 64), (vector_u32&)h1, 0, m32);
    }
    simd_inst::mem_bar(VST_VLD);
    return;
  }

  for (int32_t r = 0; r < ROWS; ++r) {
    int32_t row_vis_end = k_valid;
    if (is_causal) {
      int32_t q_pos = q_base + (r & 15);
      row_vis_end = q_pos - k_start + 1;
      if (row_vis_end > k_valid) row_vis_end = k_valid;
      if (row_vis_end < 0) row_vis_end = 0;
    }
    vector_f32 vs = simd_inst::vmul(simd_inst::vlds_brc_elem<float>(q_s_ub + (r & 15), 0), vkattn, m32, MODE_ZEROING);
    vector_f32 s0 = simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + r * 128, 0), vs, m32, MODE_ZEROING);
    vector_f32 s1 = simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + r * 128 + 64, 0), vs, m32, MODE_ZEROING);
    if (row_vis_end < 64) {
      uint32_t cnt0 = (uint32_t)row_vis_end;
      vector_bool keep0 = asc_update_mask_b32(cnt0);
      s0 = simd_inst::vsel(s0, vninf, keep0);
      s1 = vninf;
    } else if (row_vis_end < 128) {
      uint32_t cnt1 = (uint32_t)(row_vis_end - 64);
      vector_bool keep1 = asc_update_mask_b32(cnt1);
      s1 = simd_inst::vsel(s1, vninf, keep1);
    }
    vector_f32 row_max_v = simd_inst::vdupv(
        simd_inst::vcmax(simd_inst::vmax(s0, s1, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
    vector_f32 m_old_v = simd_inst::vlds_brc_elem<float>(m_ub + r, 0);
    vector_f32 m_new_v = simd_inst::vmax(m_old_v, row_max_v, m32, MODE_ZEROING);
    vector_f32 alpha_v = simd_inst::vexpdif(m_old_v, m_new_v, m32);
    vector_f32 p0 = simd_inst::vexpdif(s0, m_new_v, m32);
    vector_f32 p1 = simd_inst::vexpdif(s1, m_new_v, m32);
    if (row_vis_end == 0) {
      p0 = vzero;
      p1 = vzero;
      alpha_v = vzero;
    }
    vector_f32 row_sum_v = simd_inst::vdupv(
        simd_inst::vcadd(simd_inst::vadd(p0, p1, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
    vector_f32 l_new_v = simd_inst::vadd(simd_inst::vmul(simd_inst::vlds_brc_elem<float>(l_ub + r, 0), alpha_v, m32, MODE_ZEROING), row_sum_v, m32, MODE_ZEROING);
    simd_inst::vsts_1st(m_new_v, m_ub + r, 0, one);
    simd_inst::vsts_1st(l_new_v, l_ub + r, 0, one);
    simd_inst::vsts_1st(alpha_v, alpha_ub + r, 0, one);
    vector_hifloat8_t h0 = _clamp_float2hif8(simd_inst::vmul(p0, vinvp, m32, MODE_ZEROING), m32);
    vector_hifloat8_t h1 = _clamp_float2hif8(simd_inst::vmul(p1, vinvp, m32, MODE_ZEROING), m32);
    asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + r * 128), (vector_u32&)h0, 0, m32);
    asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + r * 128 + 64), (vector_u32&)h1, 0, m32);
  }
  simd_inst::mem_bar(VST_VLD);
}

// Pure SIMD flash_mask softmax for Action Decode (zero SIMT launch, zero 8KB mask_ub):
// lts_ub[128] and ute_ub[128] hold float bounds for the current 128-key chunk.
__simd_vf__ inline void _online_softmax_p_bounds_vf(
    __ubuf__ float* s_ub, __ubuf__ float* lts_ub, __ubuf__ float* ute_ub, __ubuf__ hifloat8_t* p_ub,
    __ubuf__ float* m_ub, __ubuf__ float* l_ub, __ubuf__ float* alpha_ub, __ubuf__ float* q_s_ub,
    float k_attn_s, float inv_p_scale, int32_t q_base) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_bool one = asc_create_mask_b32(PAT_VL1);
  vector_f32 vzero = simd_inst::vdup<float>(0.0f, m32, MODE_ZEROING);
  vector_f32 vninf = simd_inst::vdup<float>(-1e30f, m32, MODE_ZEROING);
  vector_f32 vkattn = simd_inst::vdup<float>(k_attn_s, m32, MODE_ZEROING);
  vector_f32 vinvp = simd_inst::vdup<float>(inv_p_scale, m32, MODE_ZEROING);

  vector_f32 lts0 = simd_inst::vlds_norm<float>(lts_ub, 0);
  vector_f32 lts1 = simd_inst::vlds_norm<float>(lts_ub + 64, 0);
  vector_f32 ute0 = simd_inst::vlds_norm<float>(ute_ub, 0);
  vector_f32 ute1 = simd_inst::vlds_norm<float>(ute_ub + 64, 0);

  vector_f32 v_one = simd_inst::vdup<float>(1.0f, m32, MODE_ZEROING);
  vector_f32 v_rf = simd_inst::vdup<float>((float)q_base, m32, MODE_ZEROING);
  for (int32_t r = 0; r < 16; ++r) {
    vector_bool k0 = simd_inst::pand(simd_inst::vcmp_gt(lts0, v_rf, m32), simd_inst::vcmp_le(ute0, v_rf, m32), m32);
    vector_bool k1 = simd_inst::pand(simd_inst::vcmp_gt(lts1, v_rf, m32), simd_inst::vcmp_le(ute1, v_rf, m32), m32);
    v_rf = simd_inst::vadd(v_rf, v_one, m32, MODE_ZEROING);

    vector_f32 vs = simd_inst::vmul(simd_inst::vlds_brc_elem<float>(q_s_ub + r, 0), vkattn, m32, MODE_ZEROING);
    vector_f32 s0 = simd_inst::vsel(simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + r * 128, 0), vs, m32, MODE_ZEROING), vninf, k0);
    vector_f32 s1 = simd_inst::vsel(simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + r * 128 + 64, 0), vs, m32, MODE_ZEROING), vninf, k1);

    vector_f32 row_max_v = simd_inst::vdupv(
        simd_inst::vcmax(simd_inst::vmax(s0, s1, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
    vector_f32 m_old_v = simd_inst::vlds_brc_elem<float>(m_ub + r, 0);
    vector_f32 m_new_v = simd_inst::vmax(m_old_v, row_max_v, m32, MODE_ZEROING);
    vector_f32 alpha_v = simd_inst::vexpdif(m_old_v, m_new_v, m32);
    vector_f32 p0 = simd_inst::vsel(simd_inst::vexpdif(s0, m_new_v, m32), vzero, k0);
    vector_f32 p1 = simd_inst::vsel(simd_inst::vexpdif(s1, m_new_v, m32), vzero, k1);
    vector_f32 row_sum_v = simd_inst::vdupv(
        simd_inst::vcadd(simd_inst::vadd(p0, p1, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
    vector_f32 l_old_v = simd_inst::vlds_brc_elem<float>(l_ub + r, 0);
    vector_f32 l_new_v = simd_inst::vadd(simd_inst::vmul(l_old_v, alpha_v, m32, MODE_ZEROING), row_sum_v, m32, MODE_ZEROING);

    simd_inst::vsts_1st(m_new_v, m_ub + r, 0, one);
    simd_inst::vsts_1st(l_new_v, l_ub + r, 0, one);
    simd_inst::vsts_1st(alpha_v, alpha_ub + r, 0, one);

    vector_hifloat8_t h0 = _clamp_float2hif8(simd_inst::vmul(p0, vinvp, m32, MODE_ZEROING), m32);
    vector_hifloat8_t h1 = _clamp_float2hif8(simd_inst::vmul(p1, vinvp, m32, MODE_ZEROING), m32);
    asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + r * 128), (vector_u32&)h0, 0, m32);
    asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + r * 128 + 64), (vector_u32&)h1, 0, m32);
  }
  simd_inst::mem_bar(VST_VLD);
}

template <int ROWS, int D_CHUNKS>
__simd_vf__ inline void _online_accum_o_vf(
    __ubuf__ float* o_acc, __ubuf__ float* o_new, __ubuf__ float* alpha_ub, float pv_scale) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_f32 vpv = simd_inst::vdup<float>(pv_scale, m32, MODE_ZEROING);
  constexpr int D = D_CHUNKS * 64;
  for (int32_t r = 0; r < ROWS; ++r) {
    vector_f32 av = simd_inst::vlds_brc_elem<float>(alpha_ub + r, 0);
    #pragma unroll
    for (int32_t c = 0; c < D_CHUNKS; ++c) {
      int32_t off = r * D + c * 64;
      vector_f32 cur = simd_inst::vlds_norm<float>(o_acc + off, 0);
      vector_f32 nw = simd_inst::vmul(simd_inst::vlds_norm<float>(o_new + off, 0), vpv, m32, MODE_ZEROING);
      vector_f32 nxt = simd_inst::vadd(simd_inst::vmul(cur, av, m32, MODE_ZEROING), nw, m32, MODE_ZEROING);
      simd_inst::vsts_norm<float>(nxt, o_acc + off, 0, m32);
    }
  }
  simd_inst::mem_bar(VST_VLD);
}

template <int ROWS>
__simd_vf__ inline void _finalize_gated_o_d256_vf(
    __ubuf__ float* o_acc, __ubuf__ float* l_ub, __ubuf__ bfloat16_t* gate_ub,
    __ubuf__ bfloat16_t* out_ub, __ubuf__ hifloat8_t* out_hf8_ub, float inv_o_s, int32_t emit_hf8) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_bool m16 = asc_create_mask_b16(PAT_ALL);
  vector_f32 c_one = simd_inst::vdup<float>(1.0f, m32, MODE_ZEROING);
  vector_f32 c_eps = simd_inst::vdup<float>(1e-30f, m32, MODE_ZEROING);
  vector_f32 c_max_g = simd_inst::vdup<float>(80.0f, m32, MODE_ZEROING);
  vector_f32 vinvo = simd_inst::vdup<float>(inv_o_s, m32, MODE_ZEROING);
  for (int32_t r = 0; r < ROWS; ++r) {
    vector_f32 lv = simd_inst::vmax(simd_inst::vlds_brc_elem<float>(l_ub + r, 0), c_eps, m32, MODE_ZEROING);
    vector_f32 inv_l = simd_inst::vdiv(c_one, lv, m32, MODE_ZEROING);
    #pragma unroll
    for (int32_t c = 0; c < 4; ++c) {
      int32_t off = r * 256 + c * 64;
      vector_f32 ov = simd_inst::vmul(simd_inst::vlds_norm<float>(o_acc + off, 0), inv_l, m32, MODE_ZEROING);
      vector_f32 gv = simd_inst::vcvt<float>(
          simd_inst::vlds_unpack<bfloat16_t>(gate_ub + off, 0), m16, PART_EVEN, MODE_ZEROING);
      vector_f32 ag = simd_inst::vmin(simd_inst::vabs(gv, m32, MODE_ZEROING), c_max_g, m32, MODE_ZEROING);
      vector_f32 e = simd_inst::vexp(simd_inst::vneg(ag, m32, MODE_ZEROING), m32, MODE_ZEROING);
      vector_f32 denom = simd_inst::vadd(c_one, e, m32, MODE_ZEROING);
      vector_f32 sig_pos = simd_inst::vdiv(c_one, denom, m32, MODE_ZEROING);
      vector_f32 sig_neg = simd_inst::vdiv(e, denom, m32, MODE_ZEROING);
      vector_bool neg_g = simd_inst::vcmps_lt(gv, 0.0f, m32);
      vector_f32 sig;
      asc_select(sig, sig_neg, sig_pos, neg_g);
      vector_f32 y = simd_inst::vmul(ov, sig, m32, MODE_ZEROING);
      if (emit_hf8) {
        vector_hifloat8_t h = _clamp_float2hif8(simd_inst::vmul(y, vinvo, m32, MODE_ZEROING), m32);
        asc_storealign_pack_quarter((__ubuf__ uint32_t*)(out_hf8_ub + off), (vector_u32&)h, 0, m32);
      } else {
        vector_bf16 yb = simd_inst::vcvt<bfloat16_t>(y, m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
        simd_inst::vsts_pack_b32(yb, out_ub + off, 0, m16);
      }
    }
  }
  simd_inst::mem_bar(VST_VLD);
}

template <int ROWS>
__simd_vf__ inline void _finalize_o_d64_vf(
    __ubuf__ float* o_acc, __ubuf__ float* l_ub,
    __ubuf__ bfloat16_t* out_ub, __ubuf__ hifloat8_t* out_hf8_ub, float inv_o_s, int32_t emit_hf8) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_bool m16 = asc_create_mask_b16(PAT_ALL);
  vector_f32 c_one = simd_inst::vdup<float>(1.0f, m32, MODE_ZEROING);
  vector_f32 c_eps = simd_inst::vdup<float>(1e-30f, m32, MODE_ZEROING);
  vector_f32 vinvo = simd_inst::vdup<float>(inv_o_s, m32, MODE_ZEROING);
  for (int32_t r = 0; r < ROWS; ++r) {
    vector_f32 lv = simd_inst::vmax(simd_inst::vlds_brc_elem<float>(l_ub + r, 0), c_eps, m32, MODE_ZEROING);
    vector_f32 inv_l = simd_inst::vdiv(c_one, lv, m32, MODE_ZEROING);
    int32_t off = r * 64;
    vector_f32 y = simd_inst::vmul(simd_inst::vlds_norm<float>(o_acc + off, 0), inv_l, m32, MODE_ZEROING);
    if (emit_hf8) {
      vector_hifloat8_t h = _clamp_float2hif8(simd_inst::vmul(y, vinvo, m32, MODE_ZEROING), m32);
      asc_storealign_pack_quarter((__ubuf__ uint32_t*)(out_hf8_ub + off), (vector_u32&)h, 0, m32);
    } else {
      vector_bf16 yb = simd_inst::vcvt<bfloat16_t>(y, m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
      simd_inst::vsts_pack_b32(yb, out_ub + off, 0, m16);
    }
  }
  simd_inst::mem_bar(VST_VLD);
}

// 4-row unrolled online softmax + accum for Vision D=64 (hides RAW pipeline latency).
__simd_vf__ inline void _online_softmax_p_d128_rows_vf(
    __ubuf__ float* s_ub, __ubuf__ hifloat8_t* p_ub, __ubuf__ float* m_ub,
    __ubuf__ float* l_ub, __ubuf__ float* alpha_ub,
    float s_scale, float inv_p_scale, int32_t k_valid, int32_t valid_rows) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_bool one = asc_create_mask_b32(PAT_VL1);
  vector_f32 vzero = simd_inst::vdup<float>(0.0f, m32, MODE_ZEROING);
  vector_f32 vninf = simd_inst::vdup<float>(-1e30f, m32, MODE_ZEROING);
  vector_f32 vs = simd_inst::vdup<float>(s_scale, m32, MODE_ZEROING);
  vector_f32 vinvp = simd_inst::vdup<float>(inv_p_scale, m32, MODE_ZEROING);

  if (k_valid == 128) {
    int32_t r = 0;
    for (; r + 4 <= valid_rows; r += 4) {
      vector_f32 s0_0 = simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + (r + 0) * 128, 0), vs, m32, MODE_ZEROING);
      vector_f32 s1_0 = simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + (r + 0) * 128 + 64, 0), vs, m32, MODE_ZEROING);
      vector_f32 s0_1 = simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + (r + 1) * 128, 0), vs, m32, MODE_ZEROING);
      vector_f32 s1_1 = simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + (r + 1) * 128 + 64, 0), vs, m32, MODE_ZEROING);
      vector_f32 s0_2 = simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + (r + 2) * 128, 0), vs, m32, MODE_ZEROING);
      vector_f32 s1_2 = simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + (r + 2) * 128 + 64, 0), vs, m32, MODE_ZEROING);
      vector_f32 s0_3 = simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + (r + 3) * 128, 0), vs, m32, MODE_ZEROING);
      vector_f32 s1_3 = simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + (r + 3) * 128 + 64, 0), vs, m32, MODE_ZEROING);

      vector_f32 mx_0 = simd_inst::vdupv(simd_inst::vcmax(simd_inst::vmax(s0_0, s1_0, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
      vector_f32 mx_1 = simd_inst::vdupv(simd_inst::vcmax(simd_inst::vmax(s0_1, s1_1, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
      vector_f32 mx_2 = simd_inst::vdupv(simd_inst::vcmax(simd_inst::vmax(s0_2, s1_2, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
      vector_f32 mx_3 = simd_inst::vdupv(simd_inst::vcmax(simd_inst::vmax(s0_3, s1_3, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);

      vector_f32 mo_0 = simd_inst::vlds_brc_elem<float>(m_ub + r + 0, 0);
      vector_f32 mo_1 = simd_inst::vlds_brc_elem<float>(m_ub + r + 1, 0);
      vector_f32 mo_2 = simd_inst::vlds_brc_elem<float>(m_ub + r + 2, 0);
      vector_f32 mo_3 = simd_inst::vlds_brc_elem<float>(m_ub + r + 3, 0);

      vector_f32 mn_0 = simd_inst::vmax(mo_0, mx_0, m32, MODE_ZEROING);
      vector_f32 mn_1 = simd_inst::vmax(mo_1, mx_1, m32, MODE_ZEROING);
      vector_f32 mn_2 = simd_inst::vmax(mo_2, mx_2, m32, MODE_ZEROING);
      vector_f32 mn_3 = simd_inst::vmax(mo_3, mx_3, m32, MODE_ZEROING);

      vector_f32 al_0 = simd_inst::vexpdif(mo_0, mn_0, m32);
      vector_f32 al_1 = simd_inst::vexpdif(mo_1, mn_1, m32);
      vector_f32 al_2 = simd_inst::vexpdif(mo_2, mn_2, m32);
      vector_f32 al_3 = simd_inst::vexpdif(mo_3, mn_3, m32);

      vector_f32 p0_0 = simd_inst::vexpdif(s0_0, mn_0, m32);
      vector_f32 p1_0 = simd_inst::vexpdif(s1_0, mn_0, m32);
      vector_f32 p0_1 = simd_inst::vexpdif(s0_1, mn_1, m32);
      vector_f32 p1_1 = simd_inst::vexpdif(s1_1, mn_1, m32);
      vector_f32 p0_2 = simd_inst::vexpdif(s0_2, mn_2, m32);
      vector_f32 p1_2 = simd_inst::vexpdif(s1_2, mn_2, m32);
      vector_f32 p0_3 = simd_inst::vexpdif(s0_3, mn_3, m32);
      vector_f32 p1_3 = simd_inst::vexpdif(s1_3, mn_3, m32);

      vector_f32 rs_0 = simd_inst::vdupv(simd_inst::vcadd(simd_inst::vadd(p0_0, p1_0, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
      vector_f32 rs_1 = simd_inst::vdupv(simd_inst::vcadd(simd_inst::vadd(p0_1, p1_1, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
      vector_f32 rs_2 = simd_inst::vdupv(simd_inst::vcadd(simd_inst::vadd(p0_2, p1_2, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
      vector_f32 rs_3 = simd_inst::vdupv(simd_inst::vcadd(simd_inst::vadd(p0_3, p1_3, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);

      vector_f32 lo_0 = simd_inst::vlds_brc_elem<float>(l_ub + r + 0, 0);
      vector_f32 lo_1 = simd_inst::vlds_brc_elem<float>(l_ub + r + 1, 0);
      vector_f32 lo_2 = simd_inst::vlds_brc_elem<float>(l_ub + r + 2, 0);
      vector_f32 lo_3 = simd_inst::vlds_brc_elem<float>(l_ub + r + 3, 0);

      vector_f32 ln_0 = simd_inst::vadd(simd_inst::vmul(lo_0, al_0, m32, MODE_ZEROING), rs_0, m32, MODE_ZEROING);
      vector_f32 ln_1 = simd_inst::vadd(simd_inst::vmul(lo_1, al_1, m32, MODE_ZEROING), rs_1, m32, MODE_ZEROING);
      vector_f32 ln_2 = simd_inst::vadd(simd_inst::vmul(lo_2, al_2, m32, MODE_ZEROING), rs_2, m32, MODE_ZEROING);
      vector_f32 ln_3 = simd_inst::vadd(simd_inst::vmul(lo_3, al_3, m32, MODE_ZEROING), rs_3, m32, MODE_ZEROING);

      simd_inst::vsts_1st(mn_0, m_ub + r + 0, 0, one);
      simd_inst::vsts_1st(mn_1, m_ub + r + 1, 0, one);
      simd_inst::vsts_1st(mn_2, m_ub + r + 2, 0, one);
      simd_inst::vsts_1st(mn_3, m_ub + r + 3, 0, one);
      simd_inst::vsts_1st(ln_0, l_ub + r + 0, 0, one);
      simd_inst::vsts_1st(ln_1, l_ub + r + 1, 0, one);
      simd_inst::vsts_1st(ln_2, l_ub + r + 2, 0, one);
      simd_inst::vsts_1st(ln_3, l_ub + r + 3, 0, one);
      simd_inst::vsts_1st(al_0, alpha_ub + r + 0, 0, one);
      simd_inst::vsts_1st(al_1, alpha_ub + r + 1, 0, one);
      simd_inst::vsts_1st(al_2, alpha_ub + r + 2, 0, one);
      simd_inst::vsts_1st(al_3, alpha_ub + r + 3, 0, one);

      vector_hifloat8_t h0_0 = _clamp_float2hif8(simd_inst::vmul(p0_0, vinvp, m32, MODE_ZEROING), m32);
      vector_hifloat8_t h1_0 = _clamp_float2hif8(simd_inst::vmul(p1_0, vinvp, m32, MODE_ZEROING), m32);
      vector_hifloat8_t h0_1 = _clamp_float2hif8(simd_inst::vmul(p0_1, vinvp, m32, MODE_ZEROING), m32);
      vector_hifloat8_t h1_1 = _clamp_float2hif8(simd_inst::vmul(p1_1, vinvp, m32, MODE_ZEROING), m32);
      vector_hifloat8_t h0_2 = _clamp_float2hif8(simd_inst::vmul(p0_2, vinvp, m32, MODE_ZEROING), m32);
      vector_hifloat8_t h1_2 = _clamp_float2hif8(simd_inst::vmul(p1_2, vinvp, m32, MODE_ZEROING), m32);
      vector_hifloat8_t h0_3 = _clamp_float2hif8(simd_inst::vmul(p0_3, vinvp, m32, MODE_ZEROING), m32);
      vector_hifloat8_t h1_3 = _clamp_float2hif8(simd_inst::vmul(p1_3, vinvp, m32, MODE_ZEROING), m32);

      asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + (r + 0) * 128), (vector_u32&)h0_0, 0, m32);
      asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + (r + 0) * 128 + 64), (vector_u32&)h1_0, 0, m32);
      asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + (r + 1) * 128), (vector_u32&)h0_1, 0, m32);
      asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + (r + 1) * 128 + 64), (vector_u32&)h1_1, 0, m32);
      asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + (r + 2) * 128), (vector_u32&)h0_2, 0, m32);
      asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + (r + 2) * 128 + 64), (vector_u32&)h1_2, 0, m32);
      asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + (r + 3) * 128), (vector_u32&)h0_3, 0, m32);
      asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + (r + 3) * 128 + 64), (vector_u32&)h1_3, 0, m32);
    }
    for (; r < valid_rows; ++r) {
      vector_f32 s0 = simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + r * 128, 0), vs, m32, MODE_ZEROING);
      vector_f32 s1 = simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + r * 128 + 64, 0), vs, m32, MODE_ZEROING);
      vector_f32 row_max_v = simd_inst::vdupv(simd_inst::vcmax(simd_inst::vmax(s0, s1, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
      vector_f32 m_old_v = simd_inst::vlds_brc_elem<float>(m_ub + r, 0);
      vector_f32 m_new_v = simd_inst::vmax(m_old_v, row_max_v, m32, MODE_ZEROING);
      vector_f32 alpha_v = simd_inst::vexpdif(m_old_v, m_new_v, m32);
      vector_f32 p0 = simd_inst::vexpdif(s0, m_new_v, m32);
      vector_f32 p1 = simd_inst::vexpdif(s1, m_new_v, m32);
      vector_f32 row_sum_v = simd_inst::vdupv(simd_inst::vcadd(simd_inst::vadd(p0, p1, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
      vector_f32 l_new_v = simd_inst::vadd(simd_inst::vmul(simd_inst::vlds_brc_elem<float>(l_ub + r, 0), alpha_v, m32, MODE_ZEROING), row_sum_v, m32, MODE_ZEROING);
      simd_inst::vsts_1st(m_new_v, m_ub + r, 0, one);
      simd_inst::vsts_1st(l_new_v, l_ub + r, 0, one);
      simd_inst::vsts_1st(alpha_v, alpha_ub + r, 0, one);
      vector_hifloat8_t h0 = _clamp_float2hif8(simd_inst::vmul(p0, vinvp, m32, MODE_ZEROING), m32);
      vector_hifloat8_t h1 = _clamp_float2hif8(simd_inst::vmul(p1, vinvp, m32, MODE_ZEROING), m32);
      asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + r * 128), (vector_u32&)h0, 0, m32);
      asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + r * 128 + 64), (vector_u32&)h1, 0, m32);
    }
    simd_inst::mem_bar(VST_VLD);
    return;
  }

  for (int32_t r = 0; r < valid_rows; ++r) {
    vector_f32 s0 = simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + r * 128, 0), vs, m32, MODE_ZEROING);
    vector_f32 s1 = simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + r * 128 + 64, 0), vs, m32, MODE_ZEROING);
    if (k_valid < 64) {
      uint32_t cnt0 = (uint32_t)k_valid;
      vector_bool keep0 = asc_update_mask_b32(cnt0);
      s0 = simd_inst::vsel(s0, vninf, keep0);
      s1 = vninf;
    } else {
      uint32_t cnt1 = (uint32_t)(k_valid - 64);
      vector_bool keep1 = asc_update_mask_b32(cnt1);
      s1 = simd_inst::vsel(s1, vninf, keep1);
    }
    vector_f32 row_max_v = simd_inst::vdupv(simd_inst::vcmax(simd_inst::vmax(s0, s1, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
    vector_f32 m_old_v = simd_inst::vlds_brc_elem<float>(m_ub + r, 0);
    vector_f32 m_new_v = simd_inst::vmax(m_old_v, row_max_v, m32, MODE_ZEROING);
    vector_f32 alpha_v = simd_inst::vexpdif(m_old_v, m_new_v, m32);
    vector_f32 p0 = simd_inst::vexpdif(s0, m_new_v, m32);
    vector_f32 p1 = simd_inst::vexpdif(s1, m_new_v, m32);
    vector_f32 row_sum_v = simd_inst::vdupv(simd_inst::vcadd(simd_inst::vadd(p0, p1, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
    vector_f32 l_new_v = simd_inst::vadd(simd_inst::vmul(simd_inst::vlds_brc_elem<float>(l_ub + r, 0), alpha_v, m32, MODE_ZEROING), row_sum_v, m32, MODE_ZEROING);
    simd_inst::vsts_1st(m_new_v, m_ub + r, 0, one);
    simd_inst::vsts_1st(l_new_v, l_ub + r, 0, one);
    simd_inst::vsts_1st(alpha_v, alpha_ub + r, 0, one);
    vector_hifloat8_t h0 = _clamp_float2hif8(simd_inst::vmul(p0, vinvp, m32, MODE_ZEROING), m32);
    vector_hifloat8_t h1 = _clamp_float2hif8(simd_inst::vmul(p1, vinvp, m32, MODE_ZEROING), m32);
    asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + r * 128), (vector_u32&)h0, 0, m32);
    asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + r * 128 + 64), (vector_u32&)h1, 0, m32);
  }
  simd_inst::mem_bar(VST_VLD);
}

__simd_vf__ inline void _online_accum_o_d64_rows_vf(
    __ubuf__ float* o_acc, __ubuf__ float* o_new, __ubuf__ float* alpha_ub, float pv_scale, int32_t valid_rows) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_f32 vpv = simd_inst::vdup<float>(pv_scale, m32, MODE_ZEROING);
  int32_t r = 0;
  for (; r + 4 <= valid_rows; r += 4) {
    vector_f32 av0 = simd_inst::vlds_brc_elem<float>(alpha_ub + r + 0, 0);
    vector_f32 av1 = simd_inst::vlds_brc_elem<float>(alpha_ub + r + 1, 0);
    vector_f32 av2 = simd_inst::vlds_brc_elem<float>(alpha_ub + r + 2, 0);
    vector_f32 av3 = simd_inst::vlds_brc_elem<float>(alpha_ub + r + 3, 0);
    vector_f32 c0 = simd_inst::vlds_norm<float>(o_acc + (r + 0) * 64, 0);
    vector_f32 c1 = simd_inst::vlds_norm<float>(o_acc + (r + 1) * 64, 0);
    vector_f32 c2 = simd_inst::vlds_norm<float>(o_acc + (r + 2) * 64, 0);
    vector_f32 c3 = simd_inst::vlds_norm<float>(o_acc + (r + 3) * 64, 0);
    vector_f32 n0 = simd_inst::vmul(simd_inst::vlds_norm<float>(o_new + (r + 0) * 64, 0), vpv, m32, MODE_ZEROING);
    vector_f32 n1 = simd_inst::vmul(simd_inst::vlds_norm<float>(o_new + (r + 1) * 64, 0), vpv, m32, MODE_ZEROING);
    vector_f32 n2 = simd_inst::vmul(simd_inst::vlds_norm<float>(o_new + (r + 2) * 64, 0), vpv, m32, MODE_ZEROING);
    vector_f32 n3 = simd_inst::vmul(simd_inst::vlds_norm<float>(o_new + (r + 3) * 64, 0), vpv, m32, MODE_ZEROING);
    simd_inst::vsts_norm<float>(simd_inst::vadd(simd_inst::vmul(c0, av0, m32, MODE_ZEROING), n0, m32, MODE_ZEROING), o_acc + (r + 0) * 64, 0, m32);
    simd_inst::vsts_norm<float>(simd_inst::vadd(simd_inst::vmul(c1, av1, m32, MODE_ZEROING), n1, m32, MODE_ZEROING), o_acc + (r + 1) * 64, 0, m32);
    simd_inst::vsts_norm<float>(simd_inst::vadd(simd_inst::vmul(c2, av2, m32, MODE_ZEROING), n2, m32, MODE_ZEROING), o_acc + (r + 2) * 64, 0, m32);
    simd_inst::vsts_norm<float>(simd_inst::vadd(simd_inst::vmul(c3, av3, m32, MODE_ZEROING), n3, m32, MODE_ZEROING), o_acc + (r + 3) * 64, 0, m32);
  }
  for (; r < valid_rows; ++r) {
    vector_f32 av = simd_inst::vlds_brc_elem<float>(alpha_ub + r, 0);
    vector_f32 c = simd_inst::vlds_norm<float>(o_acc + r * 64, 0);
    vector_f32 n = simd_inst::vmul(simd_inst::vlds_norm<float>(o_new + r * 64, 0), vpv, m32, MODE_ZEROING);
    simd_inst::vsts_norm<float>(simd_inst::vadd(simd_inst::vmul(c, av, m32, MODE_ZEROING), n, m32, MODE_ZEROING), o_acc + r * 64, 0, m32);
  }
  simd_inst::mem_bar(VST_VLD);
}

__simd_vf__ inline void _zero_p_d128_vf(__ubuf__ hifloat8_t* p_ub) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_u32 vz = simd_inst::vdup<uint32_t>(0u, m32, MODE_ZEROING);
  __ubuf__ uint32_t* pu = (__ubuf__ uint32_t*)p_ub;
  for (int32_t i = 0; i < 32; ++i) {
    simd_inst::vsts_norm<uint32_t>(vz, pu + i * 64, 0, m32);
  }
  simd_inst::mem_bar(VST_VLD);
}

// Single-chunk 64-key Action Scan softmax (1 vector of 64 floats per row).
__simd_vf__ inline void _action_scan64_softmax_vf(
    __ubuf__ float* s_ub, __ubuf__ float* lts_ub, __ubuf__ float* ute_ub,
    __ubuf__ hifloat8_t* p_ub, __ubuf__ float* m_ub, __ubuf__ float* l_ub,
    __ubuf__ float* q_s_ub, float k_attn_s, float inv_p_scale, int32_t q_base) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_bool one = asc_create_mask_b32(PAT_VL1);
  vector_f32 vzero = simd_inst::vdup<float>(0.0f, m32, MODE_ZEROING);
  vector_f32 vninf = simd_inst::vdup<float>(-1e30f, m32, MODE_ZEROING);
  vector_f32 vkattn = simd_inst::vdup<float>(k_attn_s, m32, MODE_ZEROING);
  vector_f32 vinvp = simd_inst::vdup<float>(inv_p_scale, m32, MODE_ZEROING);
  vector_f32 lts0 = simd_inst::vlds_norm<float>(lts_ub, 0);
  vector_f32 ute0 = simd_inst::vlds_norm<float>(ute_ub, 0);
  vector_f32 v_one = simd_inst::vdup<float>(1.0f, m32, MODE_ZEROING);
  vector_f32 v_rf = simd_inst::vdup<float>((float)q_base, m32, MODE_ZEROING);
  for (int32_t r = 0; r < 16; ++r) {
    vector_bool k0 = simd_inst::pand(simd_inst::vcmp_gt(lts0, v_rf, m32), simd_inst::vcmp_le(ute0, v_rf, m32), m32);
    vector_f32 vs_row = simd_inst::vmul(simd_inst::vlds_brc_elem<float>(q_s_ub + r, 0), vkattn, m32, MODE_ZEROING);
    vector_f32 s0 = simd_inst::vsel(simd_inst::vmul(simd_inst::vlds_norm<float>(s_ub + r * 64, 0), vs_row, m32, MODE_ZEROING), vninf, k0);
    vector_f32 row_max_v = simd_inst::vdupv(simd_inst::vcmax(s0, m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
    vector_f32 p0 = simd_inst::vsel(simd_inst::vexpdif(s0, row_max_v, m32), vzero, k0);
    vector_f32 row_sum_v = simd_inst::vdupv(simd_inst::vcadd(p0, m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
    simd_inst::vsts_1st(row_max_v, m_ub + r, 0, one);
    simd_inst::vsts_1st(row_sum_v, l_ub + r, 0, one);
    vector_hifloat8_t h0 = _clamp_float2hif8(simd_inst::vmul(p0, vinvp, m32, MODE_ZEROING), m32);
    asc_storealign_pack_quarter((__ubuf__ uint32_t*)(p_ub + r * 64), (vector_u32&)h0, 0, m32);
    v_rf = simd_inst::vadd(v_rf, v_one, m32, MODE_ZEROING);
  }
  simd_inst::mem_bar(VST_VLD);
}

__simd_vf__ inline void _scale_o_d256_vf(__ubuf__ float* o_ub, float pv_scale) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_f32 vpv = simd_inst::vdup<float>(pv_scale, m32, MODE_ZEROING);
  for (int32_t i = 0; i < 64; ++i) {
    vector_f32 v = simd_inst::vmul(simd_inst::vlds_norm<float>(o_ub + i * 64, 0), vpv, m32, MODE_ZEROING);
    simd_inst::vsts_norm<float>(v, o_ub + i * 64, 0, m32);
  }
  simd_inst::mem_bar(VST_VLD);
}

__simd_vf__ inline void _compute_splitkv_weights_vf(
    __ubuf__ float* m_pad_ub, __ubuf__ float* l_pad_ub, __ubuf__ float* w_ub) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_f32 vzero = simd_inst::vdup<float>(0.0f, m32, MODE_ZEROING);
  vector_f32 c_one = simd_inst::vdup<float>(1.0f, m32, MODE_ZEROING);
  vector_f32 c_eps = simd_inst::vdup<float>(1e-30f, m32, MODE_ZEROING);
  vector_f32 mv = simd_inst::vlds_norm<float>(m_pad_ub, 0);
  vector_f32 lv = simd_inst::vlds_norm<float>(l_pad_ub, 0);
  vector_bool pos_l = simd_inst::vcmps_gt(lv, 0.0f, m32);
  vector_f32 m_max = simd_inst::vdupv(simd_inst::vcmax(mv, m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
  vector_f32 exp_m = simd_inst::vsel(simd_inst::vexpdif(mv, m_max, m32), vzero, pos_l);
  vector_f32 l_tot = simd_inst::vdupv(simd_inst::vcadd(simd_inst::vmul(exp_m, lv, m32, MODE_ZEROING), m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
  vector_f32 inv_l = simd_inst::vdiv(c_one, simd_inst::vmax(l_tot, c_eps, m32, MODE_ZEROING), m32, MODE_ZEROING);
  vector_f32 w = simd_inst::vmul(exp_m, inv_l, m32, MODE_ZEROING);
  simd_inst::vsts_norm<float>(w, w_ub, 0, m32);
  simd_inst::mem_bar(VST_VLD);
}

__simd_vf__ inline void _reduce_gate_head_d256_vf(
    __ubuf__ float* o_chunks_ub, __ubuf__ float* w_ub, __ubuf__ bfloat16_t* gate_h_ub,
    __ubuf__ float* y_f32_ub, __ubuf__ bfloat16_t* out_bf16_ub, int32_t n_chunks, int32_t write_bf16) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_bool m16 = asc_create_mask_b16(PAT_ALL);
  vector_f32 c_one = simd_inst::vdup<float>(1.0f, m32, MODE_ZEROING);
  vector_f32 c_max_g = simd_inst::vdup<float>(80.0f, m32, MODE_ZEROING);
  vector_f32 vzero = simd_inst::vdup<float>(0.0f, m32, MODE_ZEROING);
  vector_f32 acc0 = vzero, acc1 = vzero, acc2 = vzero, acc3 = vzero;
  for (int32_t c = 0; c < n_chunks; ++c) {
    vector_f32 wc = simd_inst::vlds_brc_elem<float>(w_ub + c, 0);
    __ubuf__ float* oc = o_chunks_ub + c * 256;
    acc0 = simd_inst::vadd(acc0, simd_inst::vmul(simd_inst::vlds_norm<float>(oc + 0, 0), wc, m32, MODE_ZEROING), m32, MODE_ZEROING);
    acc1 = simd_inst::vadd(acc1, simd_inst::vmul(simd_inst::vlds_norm<float>(oc + 64, 0), wc, m32, MODE_ZEROING), m32, MODE_ZEROING);
    acc2 = simd_inst::vadd(acc2, simd_inst::vmul(simd_inst::vlds_norm<float>(oc + 128, 0), wc, m32, MODE_ZEROING), m32, MODE_ZEROING);
    acc3 = simd_inst::vadd(acc3, simd_inst::vmul(simd_inst::vlds_norm<float>(oc + 192, 0), wc, m32, MODE_ZEROING), m32, MODE_ZEROING);
  }
  vector_f32 accs[4] = {acc0, acc1, acc2, acc3};
  #pragma unroll
  for (int32_t k = 0; k < 4; ++k) {
    vector_f32 gv = simd_inst::vcvt<float>(
        simd_inst::vlds_unpack<bfloat16_t>(gate_h_ub + k * 64, 0), m16, PART_EVEN, MODE_ZEROING);
    vector_f32 ag = simd_inst::vmin(simd_inst::vabs(gv, m32, MODE_ZEROING), c_max_g, m32, MODE_ZEROING);
    vector_f32 e = simd_inst::vexp(simd_inst::vneg(ag, m32, MODE_ZEROING), m32, MODE_ZEROING);
    vector_f32 denom = simd_inst::vadd(c_one, e, m32, MODE_ZEROING);
    vector_f32 sig_pos = simd_inst::vdiv(c_one, denom, m32, MODE_ZEROING);
    vector_f32 sig_neg = simd_inst::vdiv(e, denom, m32, MODE_ZEROING);
    vector_bool neg_g = simd_inst::vcmps_lt(gv, 0.0f, m32);
    vector_f32 sig;
    asc_select(sig, sig_neg, sig_pos, neg_g);
    vector_f32 y = simd_inst::vmul(accs[k], sig, m32, MODE_ZEROING);
    simd_inst::vsts_norm<float>(y, y_f32_ub + k * 64, 0, m32);
    if (write_bf16) {
      vector_bf16 yb = simd_inst::vcvt<bfloat16_t>(y, m16, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING);
      simd_inst::vsts_pack_b32(yb, out_bf16_ub + k * 64, 0, m16);
    }
  }
  simd_inst::mem_bar(VST_VLD);
}

__simd_vf__ inline void _quant_row_2048_static_vf(
    __ubuf__ float* y_f32_ub, __ubuf__ hifloat8_t* out_hf8_ub, __ubuf__ float* out_scale_ub,
    float inv_o_static, float o_static) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_f32 vinv = simd_inst::vdup<float>(inv_o_static, m32, MODE_ZEROING);
  vector_f32 v_scale = simd_inst::vdup<float>(o_static, m32, MODE_ZEROING);
  simd_inst::vsts_norm<float>(v_scale, out_scale_ub, 0, m32);
  for (int32_t i = 0; i < 32; ++i) {
    vector_f32 y = simd_inst::vlds_norm<float>(y_f32_ub + i * 64, 0);
    vector_hifloat8_t h = _clamp_float2hif8(simd_inst::vmul(y, vinv, m32, MODE_ZEROING), m32);
    asc_storealign_pack_quarter((__ubuf__ uint32_t*)(out_hf8_ub + i * 64), (vector_u32&)h, 0, m32);
  }
  simd_inst::mem_bar(VST_VLD);
}

__simd_vf__ inline void _quant_row_2048_dyn_vf(
    __ubuf__ float* y_f32_ub, __ubuf__ hifloat8_t* out_hf8_ub, __ubuf__ float* out_scale_ub) {
  vector_bool m32 = asc_create_mask_b32(PAT_ALL);
  vector_f32 amax_v = simd_inst::vdup<float>(0.0f, m32, MODE_ZEROING);
  for (int32_t i = 0; i < 32; ++i) {
    vector_f32 y = simd_inst::vlds_norm<float>(y_f32_ub + i * 64, 0);
    amax_v = simd_inst::vmax(amax_v, simd_inst::vabs(y, m32, MODE_ZEROING), m32, MODE_ZEROING);
  }
  vector_f32 amax_all = simd_inst::vdupv(simd_inst::vcmax(amax_v, m32, MODE_ZEROING), m32, POS_LOWEST, MODE_ZEROING);
  simd_inst::vsts_norm<float>(simd_inst::vmul(amax_all, simd_inst::vdup<float>(0.0625f, m32, MODE_ZEROING), m32, MODE_ZEROING), out_scale_ub, 0, m32);
  vector_bool pos = simd_inst::vcmps_gt(amax_all, 0.0f, m32);
  vector_f32 v16 = simd_inst::vdup<float>(16.0f, m32, MODE_ZEROING);
  vector_f32 safe_amax = simd_inst::vmax(amax_all, simd_inst::vdup<float>(1e-30f, m32, MODE_ZEROING), m32, MODE_ZEROING);
  vector_f32 vinv;
  asc_select(vinv, simd_inst::vdiv(v16, safe_amax, m32, MODE_ZEROING), simd_inst::vdup<float>(0.0f, m32, MODE_ZEROING), pos);
  for (int32_t i = 0; i < 32; ++i) {
    vector_f32 y = simd_inst::vlds_norm<float>(y_f32_ub + i * 64, 0);
    vector_hifloat8_t h = _clamp_float2hif8(simd_inst::vmul(y, vinv, m32, MODE_ZEROING), m32);
    asc_storealign_pack_quarter((__ubuf__ uint32_t*)(out_hf8_ub + i * 64), (vector_u32&)h, 0, m32);
  }
  simd_inst::mem_bar(VST_VLD);
}

}  // namespace

// ============================================================================
// Kernel 1: Prefill Causal Gated Attention (1.0-nano, H=8, KVH=2, D=256)
//   M=64 (4 Q heads per kv_h share K,V load; grid = 2 * (S/16))
//   Double-buffered L1_K / L1_V; zero s_pad128 requirement (s_stride = s_pad128 or S).
// ============================================================================
