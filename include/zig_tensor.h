/*
 * zig-tensor C99 ABI.
 *
 * Every exported symbol carries a _v1 version suffix. Structs begin with `size` so fields can be
 * appended cleanly without breaking binary compatibility.
 */
#ifndef ZIG_TENSOR_H
#define ZIG_TENSOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum zt_status_t {
  ZT_OK = 0,
  ZT_INVALID_ARGUMENT = 1,
  ZT_INVALID_FORMAT = 2,
  ZT_OUT_OF_MEMORY = 3
} zt_status_t;

typedef enum zt_quant_type_t {
  ZT_QUANT_F32 = 0,
  ZT_QUANT_F16 = 1,
  ZT_QUANT_Q4_0 = 2,
  ZT_QUANT_Q4_1 = 3,
  ZT_QUANT_Q5_0 = 6,
  ZT_QUANT_Q5_1 = 7,
  ZT_QUANT_Q8_0 = 8,
  ZT_QUANT_Q2_K = 10,
  ZT_QUANT_Q3_K = 11,
  ZT_QUANT_Q4_K = 12,
  ZT_QUANT_Q5_K = 13,
  ZT_QUANT_Q6_K = 14,
  ZT_QUANT_BF16 = 30
} zt_quant_type_t;

typedef struct zt_capabilities_t {
  uint32_t size;
  uint8_t use_accelerate;
  uint8_t use_metal;
  uint8_t cpu_variant;
  uint8_t _pad0;
  uint32_t max_workers;
} zt_capabilities_t;

uint32_t zt_version_v1(void);
zt_status_t zt_capabilities_v1(zt_capabilities_t *out);
uint32_t zt_detect_format_v1(const uint8_t *data, size_t len);

zt_status_t zt_sgemm_v1(
    size_t m,
    size_t n,
    size_t k,
    float alpha,
    const float *a,
    const float *b,
    float beta,
    float *c);

zt_status_t zt_sgemm_ex_v1(
    uint8_t trans_a,
    uint8_t trans_b,
    size_t m,
    size_t n,
    size_t k,
    float alpha,
    const float *a,
    size_t lda,
    const float *b,
    size_t ldb,
    float beta,
    float *c,
    size_t ldc);

zt_status_t zt_softmax_inplace_v1(float *x, size_t n);
zt_status_t zt_log_softmax_inplace_v1(float *x, size_t n);
zt_status_t zt_gelu_inplace_v1(float *x, size_t n);
zt_status_t zt_silu_inplace_v1(float *x, size_t n);
zt_status_t zt_leaky_relu_inplace_v1(float *x, size_t n, float negative_slope);

zt_status_t zt_layer_norm_v1(
    const float *x,
    const float *gamma,
    const float *beta,
    float *y,
    size_t rows,
    size_t d,
    float eps);

zt_status_t zt_rms_norm_v1(
    const float *x,
    const float *gamma,
    float *y,
    size_t rows,
    size_t d,
    float eps);

size_t zt_quant_row_bytes_v1(uint32_t ggml_type, size_t cols);
zt_status_t zt_quantize_row_v1(
    uint32_t ggml_type,
    const float *src,
    size_t cols,
    uint8_t *dst,
    size_t dst_len);
zt_status_t zt_dequantize_row_v1(
    uint32_t ggml_type,
    const uint8_t *src,
    size_t src_len,
    float *dst,
    size_t cols);
zt_status_t zt_vec_dot_v1(
    uint32_t ggml_type,
    const uint8_t *w_row,
    size_t w_len,
    const float *x,
    size_t cols,
    float *out);

zt_status_t zt_cosine_similarity_v1(const float *a, const float *b, size_t n, float *out);
zt_status_t zt_spectral_flatness_v1(const float *mag, size_t n, float *out);
zt_status_t zt_pre_emphasis_inplace_v1(float *x, size_t n, float coeff);
zt_status_t zt_de_emphasis_inplace_v1(float *x, size_t n, float coeff);

zt_status_t zt_argmax_v1(const float *x, size_t n, size_t *out_idx);
zt_status_t zt_transpose_2d_v1(const float *src, float *dst, size_t rows, size_t cols);
zt_status_t zt_matvec_v1(size_t m, size_t n, const float *a, const float *x, float *y);
zt_status_t zt_batch_norm_2d_inplace_v1(
    float *x,
    size_t channels,
    size_t spatial,
    const float *running_mean,
    const float *running_var,
    const float *gamma,
    const float *beta,
    float eps);
zt_status_t zt_rms_energy_v1(const float *pcm, size_t n, float *out);
zt_status_t zt_zero_crossing_rate_v1(const float *pcm, size_t n, float *out);
zt_status_t zt_peak_normalize_inplace_v1(float *pcm, size_t n, float target_peak, float *out_orig_peak);

zt_status_t zt_gelu_approx_inplace_v1(float *x, size_t n);
zt_status_t zt_fade_in_out_inplace_v1(float *pcm, size_t n, size_t fade_in, size_t fade_out);
zt_status_t zt_spectral_centroid_v1(
    const float *mag,
    size_t n,
    uint32_t sample_rate,
    size_t n_fft,
    float *out);
zt_status_t zt_softmax_entropy_v1(const float *logits, size_t n, float *out);
zt_status_t zt_bce_with_logits_loss_v1(
    const float *logits,
    const float *targets,
    float *grad_out,
    size_t n,
    float *out_loss);
size_t zt_conv2d_out_dim_v1(size_t in_size, size_t kernel, size_t stride, size_t pad, size_t dilation);

zt_status_t zt_dc_offset_remove_inplace_v1(float *pcm, size_t n, float *out_offset);
zt_status_t zt_causal_mask_inplace_v1(float *scores, size_t q_len, size_t k_len, size_t q_offset);
zt_status_t zt_grad_norm_v1(const float *grads, size_t n, float *out_norm);
zt_status_t zt_focal_loss_v1(
    const float *logits,
    const float *targets,
    float *grad_out,
    size_t n,
    float alpha,
    float gamma,
    float *out_loss);
zt_status_t zt_alibi_slopes_v1(size_t n_heads, float *out);

zt_status_t zt_hard_swish_inplace_v1(float *x, size_t n);
zt_status_t zt_elu_inplace_v1(float *x, size_t n, float alpha);
zt_status_t zt_apply_gain_db_inplace_v1(float *pcm, size_t n, float gain_db);
zt_status_t zt_rms_norm_residual_v1(
    float *x,
    const float *residual,
    const float *gamma,
    float *y,
    size_t rows,
    size_t d,
    float eps);
zt_status_t zt_label_smoothed_ce_v1(
    const float *logits,
    size_t n,
    size_t target_idx,
    float smoothing,
    float *grad_out,
    float *out_loss);

zt_status_t zt_l2_normalize_rows_inplace_v1(float *x, size_t rows, size_t d, float eps);
zt_status_t zt_ema_update_inplace_v1(float *ema, const float *model, size_t n, float decay);
float zt_box_iou_v1(float ax1, float ay1, float ax2, float ay2, float bx1, float by1, float bx2, float by2);
zt_status_t zt_rgb_u8_to_chw_f32_v1(
    const uint8_t *rgb,
    size_t height,
    size_t width,
    const float *mean,
    const float *std_dev,
    float *out);
zt_status_t zt_ctc_greedy_decode_v1(
    const float *log_probs,
    size_t time_steps,
    size_t vocab_size,
    uint32_t blank_id,
    uint32_t *out_tokens,
    size_t out_cap,
    size_t *out_len);

uint8_t zt_backend_kind_v1(void);
zt_status_t zt_group_norm_2d_inplace_v1(
    float *x,
    size_t channels,
    size_t spatial,
    size_t num_groups,
    const float *gamma,
    const float *beta,
    float eps);
zt_status_t zt_resize_bicubic_2d_v1(
    const float *input,
    size_t channels,
    size_t h_in,
    size_t w_in,
    size_t h_out,
    size_t w_out,
    uint8_t align_corners,
    float *out);
zt_status_t zt_global_avg_pool_2d_v1(
    const float *input,
    size_t channels,
    size_t h,
    size_t w,
    float *out);
zt_status_t zt_linear_backward_v1(
    const float *input,
    const float *weight,
    const float *grad_out,
    size_t batch,
    size_t in_features,
    size_t out_features,
    float *grad_input,
    float *grad_weight,
    float *grad_bias);

#ifdef __cplusplus
}
#endif

#endif /* ZIG_TENSOR_H */
