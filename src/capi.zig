//! Versioned C99 ABI for `zig-tensor` (`zt_*_v1`).
const std = @import("std");
const tensor = @import("tensor");

pub const Status = enum(c_int) {
    ok = 0,
    invalid_argument = 1,
    invalid_format = 2,
    out_of_memory = 3,
};

pub const Capabilities = extern struct {
    size: u32,
    use_accelerate: u8,
    use_metal: u8,
    cpu_variant: u8,
    _pad0: u8,
    max_workers: u32,
};

export fn zt_version_v1() u32 {
    const v = tensor.version;
    return @intCast(v.major * 10_000 + v.minor * 100 + v.patch);
}

export fn zt_capabilities_v1(out: ?*Capabilities) Status {
    const dst = out orelse return .invalid_argument;
    if (dst.size < @sizeOf(Capabilities)) return .invalid_argument;
    dst.* = .{
        .size = @sizeOf(Capabilities),
        .use_accelerate = if (tensor.use_accelerate) 1 else 0,
        .use_metal = if (tensor.use_metal) 1 else 0,
        .cpu_variant = @backingInt(tensor.cpu.detect()),
        ._pad0 = 0,
        .max_workers = @intCast(tensor.thread_pool.MaxWorkers),
    };
    return .ok;
}

/// Detect container format: 0=unknown, 1=safetensors, 2=gguf, 3=ggml, 4=npy.
export fn zt_detect_format_v1(data: ?[*]const u8, len: usize) u32 {
    if (len == 0 or data == null) return 0;
    return switch (tensor.formats.ggml.detectFormat(data.?[0..len])) {
        .unknown => 0,
        .safetensors => 1,
        .gguf => 2,
        .ggml => 3,
        .npy => 4,
    };
}

/// Row-major SGEMM: C[m, n] = alpha * A[m, k] @ B[k, n] + beta * C[m, n].
export fn zt_sgemm_v1(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: ?[*]const f32,
    b: ?[*]const f32,
    beta: f32,
    c: ?[*]f32,
) Status {
    return zt_sgemm_ex_v1(0, 0, m, n, k, alpha, a, k, b, n, beta, c, n);
}

/// General row-major SGEMM with optional transposes and leading dimensions.
export fn zt_sgemm_ex_v1(
    trans_a: u8,
    trans_b: u8,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: ?[*]const f32,
    lda: usize,
    b: ?[*]const f32,
    ldb: usize,
    beta: f32,
    c: ?[*]f32,
    ldc: usize,
) Status {
    if (m == 0 or n == 0) return .ok;
    const cp = c orelse return .invalid_argument;
    const ta = trans_a != 0;
    const tb = trans_b != 0;
    const a_rows = if (ta) k else m;
    const a_cols = if (ta) m else k;
    const b_rows = if (tb) n else k;
    const b_cols = if (tb) k else n;
    if (ldc < n) return .invalid_argument;
    if (k > 0 and (lda < a_cols or ldb < b_cols)) return .invalid_argument;
    const c_len = std.math.mul(usize, m, ldc) catch return .invalid_argument;
    if (k == 0) {
        tensor.gemm.sgemm(ta, tb, m, n, 0, alpha, &.{}, lda, &.{}, ldb, beta, cp[0..c_len], ldc);
        return .ok;
    }
    const ap = a orelse return .invalid_argument;
    const bp = b orelse return .invalid_argument;
    const a_len = std.math.mul(usize, a_rows, lda) catch return .invalid_argument;
    const b_len = std.math.mul(usize, b_rows, ldb) catch return .invalid_argument;
    tensor.gemm.sgemm(ta, tb, m, n, k, alpha, ap[0..a_len], lda, bp[0..b_len], ldb, beta, cp[0..c_len], ldc);
    return .ok;
}

export fn zt_softmax_inplace_v1(x: ?[*]f32, n: usize) Status {
    if (n == 0) return .ok;
    const xp = x orelse return .invalid_argument;
    tensor.ops.softmaxInplace(xp[0..n]);
    return .ok;
}

export fn zt_log_softmax_inplace_v1(x: ?[*]f32, n: usize) Status {
    if (n == 0) return .ok;
    const xp = x orelse return .invalid_argument;
    tensor.ops.logSoftmaxInplace(xp[0..n]);
    return .ok;
}

export fn zt_gelu_inplace_v1(x: ?[*]f32, n: usize) Status {
    if (n == 0) return .ok;
    const xp = x orelse return .invalid_argument;
    tensor.ops.geluInplace(xp[0..n]);
    return .ok;
}

export fn zt_silu_inplace_v1(x: ?[*]f32, n: usize) Status {
    if (n == 0) return .ok;
    const xp = x orelse return .invalid_argument;
    tensor.ops.siluInplace(xp[0..n]);
    return .ok;
}

export fn zt_leaky_relu_inplace_v1(x: ?[*]f32, n: usize, negative_slope: f32) Status {
    if (n == 0) return .ok;
    const xp = x orelse return .invalid_argument;
    tensor.tts_ops.leakyReluInplace(xp[0..n], negative_slope);
    return .ok;
}

export fn zt_layer_norm_v1(
    x: ?[*]const f32,
    gamma: ?[*]const f32,
    beta: ?[*]const f32,
    y: ?[*]f32,
    rows: usize,
    d: usize,
    eps: f32,
) Status {
    if (rows == 0 or d == 0) return .ok;
    const xp = x orelse return .invalid_argument;
    const gp = gamma orelse return .invalid_argument;
    const yp = y orelse return .invalid_argument;
    const total = std.math.mul(usize, rows, d) catch return .invalid_argument;
    const beta_slice: []const f32 = if (beta) |bp| bp[0..d] else &.{};
    tensor.ops.layerNorm(xp[0..total], gp[0..d], beta_slice, yp[0..total], rows, d, eps);
    return .ok;
}

export fn zt_rms_norm_v1(
    x: ?[*]const f32,
    gamma: ?[*]const f32,
    y: ?[*]f32,
    rows: usize,
    d: usize,
    eps: f32,
) Status {
    if (rows == 0 or d == 0) return .ok;
    const xp = x orelse return .invalid_argument;
    const gp = gamma orelse return .invalid_argument;
    const yp = y orelse return .invalid_argument;
    const total = std.math.mul(usize, rows, d) catch return .invalid_argument;
    tensor.ops.rmsNorm(xp[0..total], gp[0..d], yp[0..total], rows, d, eps);
    return .ok;
}

/// Returns the required byte size for one row of `cols` elements in `ggml_type`, or `0` if invalid.
export fn zt_quant_row_bytes_v1(ggml_type: u32, cols: usize) usize {
    const qtype = tensor.QuantType.fromGgmlType(ggml_type) catch return 0;
    if (cols % qtype.blockElements() != 0) return 0;
    return qtype.rowBytes(cols);
}

export fn zt_quantize_row_v1(
    ggml_type: u32,
    src: ?[*]const f32,
    cols: usize,
    dst: ?[*]u8,
    dst_len: usize,
) Status {
    const qtype = tensor.QuantType.fromGgmlType(ggml_type) catch return .invalid_format;
    if (cols == 0) return .ok;
    const sp = src orelse return .invalid_argument;
    const dp = dst orelse return .invalid_argument;
    tensor.quant.quantizeRow(qtype, sp[0..cols], dp[0..dst_len]) catch return .invalid_argument;
    return .ok;
}

export fn zt_dequantize_row_v1(
    ggml_type: u32,
    src: ?[*]const u8,
    src_len: usize,
    dst: ?[*]f32,
    cols: usize,
) Status {
    const qtype = tensor.QuantType.fromGgmlType(ggml_type) catch return .invalid_format;
    if (cols == 0) return .ok;
    if (cols % qtype.blockElements() != 0) return .invalid_argument;
    const need = qtype.rowBytes(cols);
    if (src_len < need) return .invalid_argument;
    const sp = src orelse return .invalid_argument;
    const dp = dst orelse return .invalid_argument;
    tensor.quant.dequantizeRow(qtype, sp[0..need], dp[0..cols]);
    return .ok;
}

export fn zt_vec_dot_v1(
    ggml_type: u32,
    w_row: ?[*]const u8,
    w_len: usize,
    x: ?[*]const f32,
    cols: usize,
    out: ?*f32,
) Status {
    const qtype = tensor.QuantType.fromGgmlType(ggml_type) catch return .invalid_format;
    const op = out orelse return .invalid_argument;
    if (cols == 0) {
        op.* = 0.0;
        return .ok;
    }
    if (cols % qtype.blockElements() != 0) return .invalid_argument;
    const need = qtype.rowBytes(cols);
    if (w_len < need) return .invalid_argument;
    const wp = w_row orelse return .invalid_argument;
    const xp = x orelse return .invalid_argument;
    op.* = tensor.quant.vecDot(qtype, wp[0..need], xp[0..cols], null);
    return .ok;
}

export fn zt_cosine_similarity_v1(a: ?[*]const f32, b: ?[*]const f32, n: usize, out: ?*f32) Status {
    const op = out orelse return .invalid_argument;
    if (n == 0) {
        op.* = 0.0;
        return .ok;
    }
    const ap = a orelse return .invalid_argument;
    const bp = b orelse return .invalid_argument;
    op.* = tensor.autograd.cosineSimilarity(ap[0..n], bp[0..n]);
    return .ok;
}

export fn zt_spectral_flatness_v1(mag: ?[*]const f32, n: usize, out: ?*f32) Status {
    const op = out orelse return .invalid_argument;
    if (n == 0) {
        op.* = 0.0;
        return .ok;
    }
    const mp = mag orelse return .invalid_argument;
    op.* = tensor.spectral.spectralFlatness(mp[0..n]);
    return .ok;
}

export fn zt_pre_emphasis_inplace_v1(x: ?[*]f32, n: usize, coeff: f32) Status {
    if (n == 0) return .ok;
    const xp = x orelse return .invalid_argument;
    tensor.spectral.preEmphasisInplace(xp[0..n], coeff);
    return .ok;
}

export fn zt_de_emphasis_inplace_v1(x: ?[*]f32, n: usize, coeff: f32) Status {
    if (n == 0) return .ok;
    const xp = x orelse return .invalid_argument;
    tensor.spectral.deEmphasisInplace(xp[0..n], coeff);
    return .ok;
}

export fn zt_argmax_v1(x: ?[*]const f32, n: usize, out_idx: ?*usize) Status {
    const op = out_idx orelse return .invalid_argument;
    if (n == 0) return .invalid_argument;
    const xp = x orelse return .invalid_argument;
    op.* = tensor.sampling.argmax(xp[0..n]);
    return .ok;
}

export fn zt_transpose_2d_v1(src: ?[*]const f32, dst: ?[*]f32, rows: usize, cols: usize) Status {
    if (rows == 0 or cols == 0) return .ok;
    const sp = src orelse return .invalid_argument;
    const dp = dst orelse return .invalid_argument;
    const total = std.math.mul(usize, rows, cols) catch return .invalid_argument;
    tensor.ops.transpose2D(sp[0..total], dp[0..total], rows, cols);
    return .ok;
}

export fn zt_matvec_v1(m: usize, n: usize, a: ?[*]const f32, x: ?[*]const f32, y: ?[*]f32) Status {
    if (m == 0) return .ok;
    const yp = y orelse return .invalid_argument;
    if (n == 0) {
        @memset(yp[0..m], 0.0);
        return .ok;
    }
    const ap = a orelse return .invalid_argument;
    const xp = x orelse return .invalid_argument;
    const a_len = std.math.mul(usize, m, n) catch return .invalid_argument;
    tensor.gemm.matvec(m, n, ap[0..a_len], xp[0..n], yp[0..m]);
    return .ok;
}

export fn zt_batch_norm_2d_inplace_v1(
    x: ?[*]f32,
    channels: usize,
    spatial: usize,
    running_mean: ?[*]const f32,
    running_var: ?[*]const f32,
    gamma: ?[*]const f32,
    beta: ?[*]const f32,
    eps: f32,
) Status {
    if (channels == 0 or spatial == 0) return .ok;
    const xp = x orelse return .invalid_argument;
    const mp = running_mean orelse return .invalid_argument;
    const vp = running_var orelse return .invalid_argument;
    const total = std.math.mul(usize, channels, spatial) catch return .invalid_argument;
    const g_opt: ?[]const f32 = if (gamma) |gp| gp[0..channels] else null;
    const b_opt: ?[]const f32 = if (beta) |bp| bp[0..channels] else null;
    tensor.conv2d.batchNorm2dInplace(xp[0..total], channels, spatial, mp[0..channels], vp[0..channels], g_opt, b_opt, eps);
    return .ok;
}

export fn zt_rms_energy_v1(pcm: ?[*]const f32, n: usize, out: ?*f32) Status {
    const op = out orelse return .invalid_argument;
    if (n == 0) {
        op.* = 0.0;
        return .ok;
    }
    const pp = pcm orelse return .invalid_argument;
    op.* = tensor.spectral.rmsEnergy(pp[0..n]);
    return .ok;
}

export fn zt_zero_crossing_rate_v1(pcm: ?[*]const f32, n: usize, out: ?*f32) Status {
    const op = out orelse return .invalid_argument;
    if (n <= 1) {
        op.* = 0.0;
        return .ok;
    }
    const pp = pcm orelse return .invalid_argument;
    op.* = tensor.spectral.zeroCrossingRate(pp[0..n]);
    return .ok;
}

export fn zt_peak_normalize_inplace_v1(pcm: ?[*]f32, n: usize, target_peak: f32, out_orig_peak: ?*f32) Status {
    if (n == 0) {
        if (out_orig_peak) |op| op.* = 0.0;
        return .ok;
    }
    const pp = pcm orelse return .invalid_argument;
    const peak = tensor.spectral.peakNormalizeInplace(pp[0..n], target_peak);
    if (out_orig_peak) |op| op.* = peak;
    return .ok;
}

export fn zt_gelu_approx_inplace_v1(x: ?[*]f32, n: usize) Status {
    if (n == 0) return .ok;
    const xp = x orelse return .invalid_argument;
    tensor.ops.geluApproxInplace(xp[0..n]);
    return .ok;
}

export fn zt_fade_in_out_inplace_v1(pcm: ?[*]f32, n: usize, fade_in: usize, fade_out: usize) Status {
    if (n == 0) return .ok;
    const pp = pcm orelse return .invalid_argument;
    tensor.spectral.fadeInOutInplace(pp[0..n], fade_in, fade_out);
    return .ok;
}

export fn zt_spectral_centroid_v1(mag: ?[*]const f32, n: usize, sample_rate: u32, n_fft: usize, out: ?*f32) Status {
    const op = out orelse return .invalid_argument;
    if (n == 0 or sample_rate == 0 or n_fft == 0) {
        op.* = 0.0;
        return .ok;
    }
    const mp = mag orelse return .invalid_argument;
    op.* = tensor.spectral.spectralCentroid(mp[0..n], sample_rate, n_fft);
    return .ok;
}

export fn zt_softmax_entropy_v1(logits: ?[*]const f32, n: usize, out: ?*f32) Status {
    const op = out orelse return .invalid_argument;
    if (n == 0) {
        op.* = 0.0;
        return .ok;
    }
    const lp = logits orelse return .invalid_argument;
    op.* = tensor.sampling.softmaxEntropy(lp[0..n]);
    return .ok;
}

export fn zt_bce_with_logits_loss_v1(
    logits: ?[*]const f32,
    targets: ?[*]const f32,
    grad_out: ?[*]f32,
    n: usize,
    out_loss: ?*f32,
) Status {
    const ol = out_loss orelse return .invalid_argument;
    if (n == 0) {
        ol.* = 0.0;
        return .ok;
    }
    const lp = logits orelse return .invalid_argument;
    const tp = targets orelse return .invalid_argument;
    const gp = grad_out orelse return .invalid_argument;
    ol.* = tensor.autograd.bceWithLogitsLossAndGrad(lp[0..n], tp[0..n], gp[0..n]);
    return .ok;
}

export fn zt_conv2d_out_dim_v1(in_size: usize, kernel: usize, stride: usize, pad: usize, dilation: usize) usize {
    return tensor.conv2d.conv2dOutDim(in_size, kernel, stride, pad, dilation);
}

export fn zt_dc_offset_remove_inplace_v1(pcm: ?[*]f32, n: usize, out_offset: ?*f32) Status {
    if (n == 0) {
        if (out_offset) |oo| oo.* = 0.0;
        return .ok;
    }
    const pp = pcm orelse return .invalid_argument;
    const off = tensor.spectral.dcOffsetRemoveInplace(pp[0..n]);
    if (out_offset) |oo| oo.* = off;
    return .ok;
}

export fn zt_causal_mask_inplace_v1(scores: ?[*]f32, q_len: usize, k_len: usize, q_offset: usize) Status {
    if (q_len == 0 or k_len == 0) return .ok;
    const sp = scores orelse return .invalid_argument;
    const total = std.math.mul(usize, q_len, k_len) catch return .invalid_argument;
    tensor.ops.causalMaskInplace(sp[0..total], q_len, k_len, q_offset);
    return .ok;
}

export fn zt_grad_norm_v1(grads: ?[*]const f32, n: usize, out_norm: ?*f32) Status {
    const on = out_norm orelse return .invalid_argument;
    if (n == 0) {
        on.* = 0.0;
        return .ok;
    }
    const gp = grads orelse return .invalid_argument;
    on.* = tensor.autograd.gradNorm(gp[0..n]);
    return .ok;
}

export fn zt_focal_loss_v1(
    logits: ?[*]const f32,
    targets: ?[*]const f32,
    grad_out: ?[*]f32,
    n: usize,
    alpha: f32,
    gamma: f32,
    out_loss: ?*f32,
) Status {
    const ol = out_loss orelse return .invalid_argument;
    if (n == 0) {
        ol.* = 0.0;
        return .ok;
    }
    const lp = logits orelse return .invalid_argument;
    const tp = targets orelse return .invalid_argument;
    const gp = grad_out orelse return .invalid_argument;
    ol.* = tensor.autograd.focalLossAndGrad(lp[0..n], tp[0..n], alpha, gamma, gp[0..n]);
    return .ok;
}

export fn zt_alibi_slopes_v1(n_heads: usize, out: ?[*]f32) Status {
    if (n_heads == 0) return .ok;
    const op = out orelse return .invalid_argument;
    tensor.tts_ops.alibiSlopes(n_heads, op[0..n_heads]);
    return .ok;
}

export fn zt_hard_swish_inplace_v1(x: ?[*]f32, n: usize) Status {
    if (n == 0) return .ok;
    const xp = x orelse return .invalid_argument;
    tensor.tts_ops.hardSwishInplace(xp[0..n]);
    return .ok;
}

export fn zt_elu_inplace_v1(x: ?[*]f32, n: usize, alpha: f32) Status {
    if (n == 0) return .ok;
    const xp = x orelse return .invalid_argument;
    tensor.tts_ops.eluInplace(xp[0..n], alpha);
    return .ok;
}

export fn zt_apply_gain_db_inplace_v1(pcm: ?[*]f32, n: usize, gain_db: f32) Status {
    if (n == 0) return .ok;
    const pp = pcm orelse return .invalid_argument;
    tensor.spectral.applyGainDbInplace(pp[0..n], gain_db);
    return .ok;
}

export fn zt_rms_norm_residual_v1(
    x: ?[*]f32,
    residual: ?[*]const f32,
    gamma: ?[*]const f32,
    y: ?[*]f32,
    rows: usize,
    d: usize,
    eps: f32,
) Status {
    if (rows == 0 or d == 0) return .ok;
    const xp = x orelse return .invalid_argument;
    const rp = residual orelse return .invalid_argument;
    const gp = gamma orelse return .invalid_argument;
    const yp = y orelse return .invalid_argument;
    const total = std.math.mul(usize, rows, d) catch return .invalid_argument;
    tensor.ops.rmsNormResidualInplace(xp[0..total], rp[0..total], gp[0..d], yp[0..total], rows, d, eps);
    return .ok;
}

export fn zt_label_smoothed_ce_v1(
    logits: ?[*]const f32,
    n: usize,
    target_idx: usize,
    smoothing: f32,
    grad_out: ?[*]f32,
    out_loss: ?*f32,
) Status {
    const ol = out_loss orelse return .invalid_argument;
    const lp = logits orelse return .invalid_argument;
    const gp = grad_out orelse return .invalid_argument;
    ol.* = tensor.autograd.labelSmoothedCrossEntropyLossAndGrad(lp[0..n], target_idx, smoothing, gp[0..n]) catch return .invalid_argument;
    return .ok;
}

export fn zt_l2_normalize_rows_inplace_v1(x: ?[*]f32, rows: usize, d: usize, eps: f32) Status {
    if (rows == 0 or d == 0) return .ok;
    const xp = x orelse return .invalid_argument;
    const total = std.math.mul(usize, rows, d) catch return .invalid_argument;
    tensor.ops.l2NormalizeRowsInplace(xp[0..total], rows, d, eps);
    return .ok;
}

export fn zt_ema_update_inplace_v1(ema: ?[*]f32, model: ?[*]const f32, n: usize, decay: f32) Status {
    if (n == 0) return .ok;
    const ep = ema orelse return .invalid_argument;
    const mp = model orelse return .invalid_argument;
    tensor.autograd.emaUpdateInplace(ep[0..n], mp[0..n], decay);
    return .ok;
}

export fn zt_box_iou_v1(ax1: f32, ay1: f32, ax2: f32, ay2: f32, bx1: f32, by1: f32, bx2: f32, by2: f32) f32 {
    return tensor.vision.boxIou(
        .{ .x1 = ax1, .y1 = ay1, .x2 = ax2, .y2 = ay2 },
        .{ .x1 = bx1, .y1 = by1, .x2 = bx2, .y2 = by2 },
    );
}

export fn zt_rgb_u8_to_chw_f32_v1(
    rgb: ?[*]const u8,
    height: usize,
    width: usize,
    mean: ?[*]const f32,
    std_dev: ?[*]const f32,
    out: ?[*]f32,
) Status {
    if (height == 0 or width == 0) return .ok;
    const rp = rgb orelse return .invalid_argument;
    const mp = mean orelse return .invalid_argument;
    const sp = std_dev orelse return .invalid_argument;
    const op = out orelse return .invalid_argument;
    const hw = std.math.mul(usize, height, width) catch return .invalid_argument;
    const total = std.math.mul(usize, hw, 3) catch return .invalid_argument;
    tensor.vision.rgbU8ToChwF32(rp[0..total], height, width, mp[0..3].*, sp[0..3].*, op[0..total]);
    return .ok;
}

export fn zt_ctc_greedy_decode_v1(
    log_probs: ?[*]const f32,
    time_steps: usize,
    vocab_size: usize,
    blank_id: u32,
    out_tokens: ?[*]u32,
    out_cap: usize,
    out_len: ?*usize,
) Status {
    const olen = out_len orelse return .invalid_argument;
    if (vocab_size == 0) return .invalid_argument;
    if (time_steps == 0) {
        olen.* = 0;
        return .ok;
    }
    const lp = log_probs orelse return .invalid_argument;
    const total = std.math.mul(usize, time_steps, vocab_size) catch return .invalid_argument;
    const slice = lp[0..total];

    var prev: ?u32 = null;
    var written: usize = 0;
    for (0..time_steps) |t| {
        const row = slice[t * vocab_size .. (t + 1) * vocab_size];
        var best_id: usize = 0;
        var best_val: f32 = -std.math.inf(f32);
        for (row, 0..) |v, i| {
            if (v > best_val) {
                best_val = v;
                best_id = i;
            }
        }
        const tok: u32 = @intCast(best_id);
        if (tok != blank_id and (prev == null or prev.? != tok)) {
            if (written < out_cap) {
                const otp = out_tokens orelse return .invalid_argument;
                otp[written] = tok;
            }
            written += 1;
        }
        prev = tok;
    }
    olen.* = written;
    return .ok;
}

/// Active compute backend kind: 0=cpu_simd, 1=accelerate, 2=metal, 3=vulkan, 4=cuda.
export fn zt_backend_kind_v1() u8 {
    return @backingInt(tensor.backend.detectBest().kind);
}

export fn zt_group_norm_2d_inplace_v1(
    x: ?[*]f32,
    channels: usize,
    spatial: usize,
    num_groups: usize,
    gamma: ?[*]const f32,
    beta: ?[*]const f32,
    eps: f32,
) Status {
    const xp = x orelse return .invalid_argument;
    const total = std.math.mul(usize, channels, spatial) catch return .invalid_argument;
    const g_slice: ?[]const f32 = if (gamma) |gp| gp[0..channels] else null;
    const b_slice: ?[]const f32 = if (beta) |bp| bp[0..channels] else null;
    tensor.conv2d.groupNorm2dInplace(xp[0..total], channels, spatial, num_groups, g_slice, b_slice, eps) catch return .invalid_argument;
    return .ok;
}

export fn zt_resize_bicubic_2d_v1(
    input: ?[*]const f32,
    channels: usize,
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    align_corners: u8,
    out: ?[*]f32,
) Status {
    const ip = input orelse return .invalid_argument;
    const op = out orelse return .invalid_argument;
    const in_sp = std.math.mul(usize, h_in, w_in) catch return .invalid_argument;
    const out_sp = std.math.mul(usize, h_out, w_out) catch return .invalid_argument;
    const in_tot = std.math.mul(usize, channels, in_sp) catch return .invalid_argument;
    const out_tot = std.math.mul(usize, channels, out_sp) catch return .invalid_argument;
    tensor.conv2d.resizeBicubic2d(ip[0..in_tot], channels, h_in, w_in, h_out, w_out, align_corners != 0, op[0..out_tot]) catch return .invalid_argument;
    return .ok;
}

export fn zt_global_avg_pool_2d_v1(
    input: ?[*]const f32,
    channels: usize,
    h: usize,
    w: usize,
    out: ?[*]f32,
) Status {
    if (channels == 0 or h == 0 or w == 0) return .invalid_argument;
    const ip = input orelse return .invalid_argument;
    const op = out orelse return .invalid_argument;
    const sp = std.math.mul(usize, h, w) catch return .invalid_argument;
    const tot = std.math.mul(usize, channels, sp) catch return .invalid_argument;
    tensor.conv2d.globalAvgPool2d(ip[0..tot], channels, h, w, op[0..channels]);
    return .ok;
}

export fn zt_linear_backward_v1(
    input: ?[*]const f32,
    weight: ?[*]const f32,
    grad_out: ?[*]const f32,
    batch: usize,
    in_features: usize,
    out_features: usize,
    grad_input: ?[*]f32,
    grad_weight: ?[*]f32,
    grad_bias: ?[*]f32,
) Status {
    if (batch == 0 or in_features == 0 or out_features == 0) return .ok;
    const ip = input orelse return .invalid_argument;
    const wp = weight orelse return .invalid_argument;
    const gop = grad_out orelse return .invalid_argument;
    const bi = std.math.mul(usize, batch, in_features) catch return .invalid_argument;
    const oi = std.math.mul(usize, out_features, in_features) catch return .invalid_argument;
    const bo = std.math.mul(usize, batch, out_features) catch return .invalid_argument;
    const gx: ?[]f32 = if (grad_input) |p| p[0..bi] else null;
    const gw: ?[]f32 = if (grad_weight) |p| p[0..oi] else null;
    const gb: ?[]f32 = if (grad_bias) |p| p[0..out_features] else null;
    tensor.conv2d.linearBackward(ip[0..bi], wp[0..oi], gop[0..bo], batch, in_features, out_features, gx, gw, gb) catch return .invalid_argument;
    return .ok;
}

test "C ABI capabilities, format detection, SGEMM, norms, quant, and DSP" {
    try std.testing.expect(zt_version_v1() >= 100);
    var caps = Capabilities{ .size = @sizeOf(Capabilities), .use_accelerate = 0, .use_metal = 0, .cpu_variant = 0, ._pad0 = 0, .max_workers = 0 };
    try std.testing.expectEqual(Status.ok, zt_capabilities_v1(&caps));
    try std.testing.expect(caps.max_workers >= 1);
    try std.testing.expectEqual(@as(u32, 2), zt_detect_format_v1("GGUF\x03\x00\x00\x00", 8));

    const a = [_]f32{ 1, 2, 3, 4 };
    const b = [_]f32{ 5, 6, 7, 8 };
    var c = [_]f32{ 0, 0, 0, 0 };
    try std.testing.expectEqual(Status.ok, zt_sgemm_v1(2, 2, 2, 1.0, &a, &b, 0.0, &c));
    try std.testing.expectApproxEqAbs(@as(f32, 19.0), c[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 22.0), c[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 43.0), c[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 50.0), c[3], 1e-5);

    // Transposed SGEMM: A @ B^T
    try std.testing.expectEqual(Status.ok, zt_sgemm_ex_v1(0, 1, 2, 2, 2, 1.0, &a, 2, &b, 2, 0.0, &c, 2));
    try std.testing.expectApproxEqAbs(@as(f32, 17.0), c[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 53.0), c[3], 1e-5);

    // Softmax, GELU, SiLU, LeakyReLU
    var sm = [_]f32{ 1.0, 2.0, 3.0 };
    try std.testing.expectEqual(Status.ok, zt_softmax_inplace_v1(&sm, sm.len));
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sm[0] + sm[1] + sm[2], 1e-5);
    var act = [_]f32{ -2.0, 0.0, 2.0 };
    try std.testing.expectEqual(Status.ok, zt_leaky_relu_inplace_v1(&act, act.len, 0.1));
    try std.testing.expectApproxEqAbs(@as(f32, -0.2), act[0], 1e-5);

    // LayerNorm & RMSNorm
    const x = [_]f32{ 3.0, 4.0, 0.0, 0.0 };
    const gamma = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    var y: [4]f32 = undefined;
    try std.testing.expectEqual(Status.ok, zt_rms_norm_v1(&x, &gamma, &y, 1, 4, 1e-6));
    try std.testing.expectApproxEqAbs(@as(f32, 1.2), y[0], 1e-4);

    // Quantize / Dequantize / VecDot (Q8_0 = 8)
    try std.testing.expectEqual(@as(usize, 34), zt_quant_row_bytes_v1(8, 32));
    var row: [32]f32 = undefined;
    for (&row, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.1;
    var qbuf: [34]u8 = undefined;
    var dq: [32]f32 = undefined;
    try std.testing.expectEqual(Status.ok, zt_quantize_row_v1(8, &row, 32, &qbuf, qbuf.len));
    try std.testing.expectEqual(Status.ok, zt_dequantize_row_v1(8, &qbuf, qbuf.len, &dq, 32));
    for (row, dq) |want, got| try std.testing.expectApproxEqAbs(want, got, 0.05);
    var dot: f32 = 0.0;
    try std.testing.expectEqual(Status.ok, zt_vec_dot_v1(8, &qbuf, qbuf.len, &row, 32, &dot));
    try std.testing.expect(dot > 100.0);

    // Cosine similarity & DSP
    var sim: f32 = 0.0;
    try std.testing.expectEqual(Status.ok, zt_cosine_similarity_v1(&a, &a, a.len, &sim));
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sim, 1e-5);
    var flat: f32 = 0.0;
    const ones = [_]f32{ 1, 1, 1, 1 };
    try std.testing.expectEqual(Status.ok, zt_spectral_flatness_v1(&ones, ones.len, &flat));
    try std.testing.expect(flat > 0.99);
    var sig = [_]f32{ 0.2, -0.5, 0.8, 0.1 };
    const orig = sig;
    try std.testing.expectEqual(Status.ok, zt_pre_emphasis_inplace_v1(&sig, sig.len, 0.97));
    try std.testing.expectEqual(Status.ok, zt_de_emphasis_inplace_v1(&sig, sig.len, 0.97));
    for (orig, sig) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-5);

    // Argmax, transpose2D, matvec, BatchNorm2d, RMS/ZCR/peakNormalize, and Q4_K quant
    var arg_i: usize = 0;
    try std.testing.expectEqual(Status.ok, zt_argmax_v1(&orig, orig.len, &arg_i));
    try std.testing.expectEqual(@as(usize, 2), arg_i);

    var tr_out: [4]f32 = undefined;
    try std.testing.expectEqual(Status.ok, zt_transpose_2d_v1(&a, &tr_out, 2, 2));
    try std.testing.expectEqualSlices(f32, &.{ 1, 3, 2, 4 }, &tr_out);

    var mv_y: [2]f32 = undefined;
    try std.testing.expectEqual(Status.ok, zt_matvec_v1(2, 2, &a, &.{ 1, 2 }, &mv_y));
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), mv_y[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 11.0), mv_y[1], 1e-5);

    var bn = [_]f32{ 1, 3, 5, 7 };
    try std.testing.expectEqual(Status.ok, zt_batch_norm_2d_inplace_v1(&bn, 1, 4, &.{4.0}, &.{4.0}, &.{2.0}, &.{0.0}, 0.0));
    try std.testing.expectApproxEqAbs(@as(f32, -3.0), bn[0], 1e-5);

    var rms_v: f32 = 0.0;
    var zcr_v: f32 = 0.0;
    var peak_v: f32 = 0.0;
    var audio = [_]f32{ 0.5, -0.5, 0.5, -0.5 };
    try std.testing.expectEqual(Status.ok, zt_rms_energy_v1(&audio, audio.len, &rms_v));
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), rms_v, 1e-5);
    try std.testing.expectEqual(Status.ok, zt_zero_crossing_rate_v1(&audio, audio.len, &zcr_v));
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), zcr_v, 1e-5);
    try std.testing.expectEqual(Status.ok, zt_peak_normalize_inplace_v1(&audio, audio.len, 1.0, &peak_v));
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), peak_v, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), audio[0], 1e-5);

    // Wave 3 exports: NPY detect, Q5_K quant, GELU approx, fade, centroid, entropy, BCE, conv2dOutDim
    try std.testing.expectEqual(@as(u32, 4), zt_detect_format_v1("\x93NUMPY\x01\x00\x00\x00", 10));
    try std.testing.expectEqual(@as(usize, 176), zt_quant_row_bytes_v1(13, 256));
    var ga = [_]f32{ 0.0, 1.0 };
    try std.testing.expectEqual(Status.ok, zt_gelu_approx_inplace_v1(&ga, ga.len));
    try std.testing.expectApproxEqAbs(@as(f32, 0.8412), ga[1], 2e-3);

    var fade = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    try std.testing.expectEqual(Status.ok, zt_fade_in_out_inplace_v1(&fade, fade.len, 2, 2));
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), fade[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), fade[3], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), fade[5], 1e-5);

    var spec: [33]f32 = @splat(0.0);
    spec[4] = 1.0;
    var cent: f32 = 0.0;
    try std.testing.expectEqual(Status.ok, zt_spectral_centroid_v1(&spec, spec.len, 16000, 64, &cent));
    try std.testing.expectApproxEqAbs(@as(f32, 1000.0), cent, 1e-3);

    const unif = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    var ent: f32 = 0.0;
    try std.testing.expectEqual(Status.ok, zt_softmax_entropy_v1(&unif, unif.len, &ent));
    try std.testing.expectApproxEqAbs(@log(@as(f32, 4.0)), ent, 1e-5);

    const bce_l = [_]f32{ 0.0, 0.0 };
    const bce_t = [_]f32{ 1.0, 0.0 };
    var bce_g: [2]f32 = undefined;
    var bce_loss: f32 = 0.0;
    try std.testing.expectEqual(Status.ok, zt_bce_with_logits_loss_v1(&bce_l, &bce_t, &bce_g, 2, &bce_loss));
    try std.testing.expectApproxEqAbs(@log(@as(f32, 2.0)), bce_loss, 1e-5);
    try std.testing.expectEqual(@as(usize, 14), zt_conv2d_out_dim_v1(28, 3, 2, 1, 1));

    // Wave 4 exports: DC offset, causal mask, grad norm, focal loss, ALiBi slopes
    var dc = [_]f32{ 3.0, 5.0, 3.0, 5.0 };
    var dc_off: f32 = 0.0;
    try std.testing.expectEqual(Status.ok, zt_dc_offset_remove_inplace_v1(&dc, dc.len, &dc_off));
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), dc_off, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), dc[0], 1e-5);

    var mask_s: [4]f32 = .{ 1, 1, 1, 1 };
    try std.testing.expectEqual(Status.ok, zt_causal_mask_inplace_v1(&mask_s, 2, 2, 0));
    try std.testing.expect(std.math.isNegativeInf(mask_s[1]));
    try std.testing.expectEqual(@as(f32, 1.0), mask_s[3]);

    var gn: f32 = 0.0;
    try std.testing.expectEqual(Status.ok, zt_grad_norm_v1(&.{ 3.0, 4.0 }, 2, &gn));
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), gn, 1e-5);

    var fl_loss: f32 = 0.0;
    try std.testing.expectEqual(Status.ok, zt_focal_loss_v1(&bce_l, &bce_t, &bce_g, 2, -1.0, 0.0, &fl_loss));
    try std.testing.expectApproxEqAbs(bce_loss, fl_loss, 1e-5);

    var slopes: [4]f32 = undefined;
    try std.testing.expectEqual(Status.ok, zt_alibi_slopes_v1(4, &slopes));
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), slopes[0], 1e-5);

    // Wave 5 exports: hardSwish, ELU, applyGainDb, rmsNormResidual, labelSmoothedCE, Q2_K/Q3_K
    try std.testing.expectEqual(@as(usize, 84), zt_quant_row_bytes_v1(10, 256));
    try std.testing.expectEqual(@as(usize, 110), zt_quant_row_bytes_v1(11, 256));
    var hs = [_]f32{ -3.0, 0.0, 3.0 };
    try std.testing.expectEqual(Status.ok, zt_hard_swish_inplace_v1(&hs, hs.len));
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), hs[2], 1e-5);
    var el = [_]f32{ -1.0, 2.0 };
    try std.testing.expectEqual(Status.ok, zt_elu_inplace_v1(&el, el.len, 1.0));
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), el[1], 1e-5);
    var gpcm = [_]f32{ 1.0, -0.5 };
    try std.testing.expectEqual(Status.ok, zt_apply_gain_db_inplace_v1(&gpcm, gpcm.len, 6.0206));
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), gpcm[0], 1e-2);

    var rx = [_]f32{ 2.0, 2.0, 0.0, 0.0 };
    const rres = [_]f32{ 1.0, 2.0, 0.0, 0.0 };
    var ry: [4]f32 = undefined;
    try std.testing.expectEqual(Status.ok, zt_rms_norm_residual_v1(&rx, &rres, &gamma, &ry, 1, 4, 1e-6));
    try std.testing.expectApproxEqAbs(@as(f32, 1.2), ry[0], 1e-4);

    const cel = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    var ceg: [4]f32 = undefined;
    var celoss: f32 = 0.0;
    try std.testing.expectEqual(Status.ok, zt_label_smoothed_ce_v1(&cel, 4, 1, 0.1, &ceg, &celoss));
    try std.testing.expectApproxEqAbs(@log(@as(f32, 4.0)), celoss, 1e-5);

    // Wave 6 exports: L2 norm, EMA, boxIou, rgbU8ToChwF32, CTC greedy decode
    var l2v = [_]f32{ 3.0, 4.0 };
    try std.testing.expectEqual(Status.ok, zt_l2_normalize_rows_inplace_v1(&l2v, 1, 2, 1e-12));
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), l2v[0], 1e-5);

    var ema = [_]f32{ 1.0, 2.0 };
    try std.testing.expectEqual(Status.ok, zt_ema_update_inplace_v1(&ema, &.{ 5.0, 6.0 }, 2, 0.75));
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), ema[0], 1e-5);

    try std.testing.expectApproxEqAbs(@as(f32, 81.0 / 119.0), zt_box_iou_v1(0, 0, 10, 10, 1, 1, 11, 11), 1e-4);

    const rgb = [_]u8{ 255, 0, 0 };
    var chw: [3]f32 = undefined;
    try std.testing.expectEqual(Status.ok, zt_rgb_u8_to_chw_f32_v1(&rgb, 1, 1, &.{ 0.5, 0.5, 0.5 }, &.{ 0.5, 0.5, 0.5 }, &chw));
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), chw[0], 1e-4);

    const ctc_lp = [_]f32{ -5, -0.1, -5, -5, -0.1, -5, -0.1, -5, -5, -5, -0.1, -5 };
    var ctc_out: [4]u32 = undefined;
    var ctc_len: usize = 0;
    try std.testing.expectEqual(Status.ok, zt_ctc_greedy_decode_v1(&ctc_lp, 4, 3, 0, &ctc_out, 4, &ctc_len));
    try std.testing.expectEqual(@as(usize, 2), ctc_len);
    try std.testing.expectEqualSlices(u32, &.{ 1, 1 }, ctc_out[0..2]);

    // Wave 7 exports: backendKind, groupNorm2d, resizeBicubic2d, globalAvgPool2d, linearBackward
    try std.testing.expect(zt_backend_kind_v1() <= 4);
    var gn2 = [_]f32{ 1, 3, 5, 7 };
    try std.testing.expectEqual(Status.ok, zt_group_norm_2d_inplace_v1(&gn2, 2, 2, 1, null, null, 1e-5));
    var bc_out: [4]f32 = undefined;
    try std.testing.expectEqual(Status.ok, zt_resize_bicubic_2d_v1(&.{ 2, 2, 2, 2 }, 1, 2, 2, 2, 2, 0, &bc_out));
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), bc_out[0], 1e-5);
    var gap_o: [1]f32 = undefined;
    try std.testing.expectEqual(Status.ok, zt_global_avg_pool_2d_v1(&.{ 1, 2, 3, 4 }, 1, 2, 2, &gap_o));
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), gap_o[0], 1e-5);
    var gb_w = [_]f32{ 0, 0 };
    try std.testing.expectEqual(Status.ok, zt_linear_backward_v1(&.{ 1, 2 }, &.{ 3, 4 }, &.{5}, 1, 2, 1, null, &gb_w, null));
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), gb_w[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), gb_w[1], 1e-5);
}
