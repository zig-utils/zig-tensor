/* Strict C99 ABI smoke test for libzig-tensor. */
#include <math.h>
#include <string.h>

#include "zig_tensor.h"

int main(void) {
  zt_capabilities_t caps;
  memset(&caps, 0, sizeof caps);
  caps.size = sizeof caps;

  if (zt_version_v1() == 0) return 1;
  if (zt_capabilities_v1(&caps) != ZT_OK) return 2;
  if (caps.max_workers == 0) return 3;

  const uint8_t gguf_hdr[8] = {'G', 'G', 'U', 'F', 3, 0, 0, 0};
  if (zt_detect_format_v1(gguf_hdr, sizeof gguf_hdr) != 2) return 4;

  const float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  const float b[4] = {5.0f, 6.0f, 7.0f, 8.0f};
  float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (zt_sgemm_v1(2, 2, 2, 1.0f, a, b, 0.0f, c) != ZT_OK) return 5;
  if (fabsf(c[0] - 19.0f) > 1e-4f || fabsf(c[3] - 50.0f) > 1e-4f) return 6;
  if (zt_sgemm_v1(2, 2, 2, 1.0f, NULL, b, 0.0f, c) != ZT_INVALID_ARGUMENT) return 7;

  if (zt_sgemm_ex_v1(0, 1, 2, 2, 2, 1.0f, a, 2, b, 2, 0.0f, c, 2) != ZT_OK) return 8;
  if (fabsf(c[0] - 17.0f) > 1e-4f || fabsf(c[3] - 53.0f) > 1e-4f) return 9;

  float sm[3] = {1.0f, 2.0f, 3.0f};
  if (zt_softmax_inplace_v1(sm, 3) != ZT_OK) return 10;
  if (fabsf(sm[0] + sm[1] + sm[2] - 1.0f) > 1e-4f) return 11;

  const float x[4] = {3.0f, 4.0f, 0.0f, 0.0f};
  const float g[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  float y[4] = {0};
  if (zt_rms_norm_v1(x, g, y, 1, 4, 1e-6f) != ZT_OK) return 12;
  if (fabsf(y[0] - 1.2f) > 1e-3f) return 13;

  if (zt_quant_row_bytes_v1(ZT_QUANT_Q8_0, 32) != 34) return 14;
  float row[32];
  for (size_t i = 0; i < 32; ++i) row[i] = (float)i * 0.1f;
  uint8_t qbuf[34];
  float dq[32];
  if (zt_quantize_row_v1(ZT_QUANT_Q8_0, row, 32, qbuf, sizeof qbuf) != ZT_OK) return 15;
  if (zt_dequantize_row_v1(ZT_QUANT_Q8_0, qbuf, sizeof qbuf, dq, 32) != ZT_OK) return 16;
  float dot = 0.0f;
  if (zt_vec_dot_v1(ZT_QUANT_Q8_0, qbuf, sizeof qbuf, row, 32, &dot) != ZT_OK) return 17;
  if (dot < 100.0f) return 18;

  float sim = 0.0f;
  if (zt_cosine_similarity_v1(a, a, 4, &sim) != ZT_OK || fabsf(sim - 1.0f) > 1e-4f) return 19;

  float sig[4] = {0.2f, -0.5f, 0.8f, 0.1f};
  if (zt_pre_emphasis_inplace_v1(sig, 4, 0.97f) != ZT_OK) return 20;
  if (zt_de_emphasis_inplace_v1(sig, 4, 0.97f) != ZT_OK) return 21;
  if (fabsf(sig[2] - 0.8f) > 1e-4f) return 22;

  size_t idx = 0;
  if (zt_argmax_v1(sig, 4, &idx) != ZT_OK || idx != 2) return 23;

  float tr[4] = {0};
  if (zt_transpose_2d_v1(a, tr, 2, 2) != ZT_OK || fabsf(tr[1] - 3.0f) > 1e-4f) return 24;

  const float vx[2] = {1.0f, 2.0f};
  float vy[2] = {0};
  if (zt_matvec_v1(2, 2, a, vx, vy) != ZT_OK || fabsf(vy[1] - 11.0f) > 1e-4f) return 25;

  float audio[4] = {0.5f, -0.5f, 0.5f, -0.5f};
  float rms = 0.0f, zcr = 0.0f, orig_peak = 0.0f;
  if (zt_rms_energy_v1(audio, 4, &rms) != ZT_OK || fabsf(rms - 0.5f) > 1e-4f) return 26;
  if (zt_zero_crossing_rate_v1(audio, 4, &zcr) != ZT_OK || fabsf(zcr - 1.0f) > 1e-4f) return 27;
  if (zt_peak_normalize_inplace_v1(audio, 4, 1.0f, &orig_peak) != ZT_OK || fabsf(orig_peak - 0.5f) > 1e-4f) return 28;

  const uint8_t npy_hdr[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0, 0, 0};
  if (zt_detect_format_v1(npy_hdr, sizeof npy_hdr) != 4) return 29;
  if (zt_quant_row_bytes_v1(ZT_QUANT_Q5_K, 256) != 176) return 30;

  float ga[2] = {0.0f, 1.0f};
  if (zt_gelu_approx_inplace_v1(ga, 2) != ZT_OK || fabsf(ga[1] - 0.8412f) > 2e-3f) return 31;

  float fade[6] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
  if (zt_fade_in_out_inplace_v1(fade, 6, 2, 2) != ZT_OK || fabsf(fade[0]) > 1e-4f || fabsf(fade[3] - 1.0f) > 1e-4f) return 32;

  float spec[33];
  memset(spec, 0, sizeof spec);
  spec[4] = 1.0f;
  float cent = 0.0f;
  if (zt_spectral_centroid_v1(spec, 33, 16000, 64, &cent) != ZT_OK || fabsf(cent - 1000.0f) > 1e-2f) return 33;

  const float unif[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float ent = 0.0f;
  if (zt_softmax_entropy_v1(unif, 4, &ent) != ZT_OK || fabsf(ent - logf(4.0f)) > 1e-4f) return 34;

  const float bl[2] = {0.0f, 0.0f};
  const float bt[2] = {1.0f, 0.0f};
  float bg[2] = {0};
  float bloss = 0.0f;
  if (zt_bce_with_logits_loss_v1(bl, bt, bg, 2, &bloss) != ZT_OK || fabsf(bloss - logf(2.0f)) > 1e-4f) return 35;
  if (zt_conv2d_out_dim_v1(28, 3, 2, 1, 1) != 14) return 36;

  float dc[4] = {3.0f, 5.0f, 3.0f, 5.0f};
  float dc_off = 0.0f;
  if (zt_dc_offset_remove_inplace_v1(dc, 4, &dc_off) != ZT_OK || fabsf(dc_off - 4.0f) > 1e-4f) return 37;

  float cm[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  if (zt_causal_mask_inplace_v1(cm, 2, 2, 0) != ZT_OK || !isinf(cm[1]) || cm[1] > 0.0f) return 38;

  const float gv[2] = {3.0f, 4.0f};
  float gn = 0.0f;
  if (zt_grad_norm_v1(gv, 2, &gn) != ZT_OK || fabsf(gn - 5.0f) > 1e-4f) return 39;

  float fl = 0.0f;
  if (zt_focal_loss_v1(bl, bt, bg, 2, -1.0f, 0.0f, &fl) != ZT_OK || fabsf(fl - bloss) > 1e-4f) return 40;

  float slopes[4] = {0};
  if (zt_alibi_slopes_v1(4, slopes) != ZT_OK || fabsf(slopes[0] - 0.25f) > 1e-4f) return 41;

  if (zt_quant_row_bytes_v1(ZT_QUANT_Q2_K, 256) != 84) return 42;
  if (zt_quant_row_bytes_v1(ZT_QUANT_Q3_K, 256) != 110) return 43;

  float hs[3] = {-3.0f, 0.0f, 3.0f};
  if (zt_hard_swish_inplace_v1(hs, 3) != ZT_OK || fabsf(hs[2] - 3.0f) > 1e-4f) return 44;

  float el[2] = {-1.0f, 2.0f};
  if (zt_elu_inplace_v1(el, 2, 1.0f) != ZT_OK || fabsf(el[1] - 2.0f) > 1e-4f) return 45;

  float gpcm[2] = {1.0f, -0.5f};
  if (zt_apply_gain_db_inplace_v1(gpcm, 2, 6.0206f) != ZT_OK || fabsf(gpcm[0] - 2.0f) > 1e-2f) return 46;

  float rx[4] = {2.0f, 2.0f, 0.0f, 0.0f};
  const float rres[4] = {1.0f, 2.0f, 0.0f, 0.0f};
  float ry[4] = {0};
  if (zt_rms_norm_residual_v1(rx, rres, g, ry, 1, 4, 1e-6f) != ZT_OK || fabsf(ry[0] - 1.2f) > 1e-3f) return 47;

  float ceg[4] = {0};
  float celoss = 0.0f;
  if (zt_label_smoothed_ce_v1(unif, 4, 1, 0.1f, ceg, &celoss) != ZT_OK || fabsf(celoss - logf(4.0f)) > 1e-4f) return 48;

  float l2v[2] = {3.0f, 4.0f};
  if (zt_l2_normalize_rows_inplace_v1(l2v, 1, 2, 1e-12f) != ZT_OK || fabsf(l2v[0] - 0.6f) > 1e-4f) return 49;

  float ema[2] = {1.0f, 2.0f};
  const float mod[2] = {5.0f, 6.0f};
  if (zt_ema_update_inplace_v1(ema, mod, 2, 0.75f) != ZT_OK || fabsf(ema[0] - 2.0f) > 1e-4f) return 50;

  if (fabsf(zt_box_iou_v1(0, 0, 10, 10, 1, 1, 11, 11) - 81.0f / 119.0f) > 1e-3f) return 51;

  const uint8_t rgb[3] = {255, 0, 0};
  const float m3[3] = {0.5f, 0.5f, 0.5f};
  float chw[3] = {0};
  if (zt_rgb_u8_to_chw_f32_v1(rgb, 1, 1, m3, m3, chw) != ZT_OK || fabsf(chw[0] - 1.0f) > 1e-3f) return 52;

  const float ctc_lp[12] = {-5, -0.1f, -5, -5, -0.1f, -5, -0.1f, -5, -5, -5, -0.1f, -5};
  uint32_t ctc_toks[4] = {0};
  size_t ctc_len = 0;
  if (zt_ctc_greedy_decode_v1(ctc_lp, 4, 3, 0, ctc_toks, 4, &ctc_len) != ZT_OK || ctc_len != 2 || ctc_toks[0] != 1) return 53;

  return 0;
}
