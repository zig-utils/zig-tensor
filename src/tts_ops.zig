//! TTS-specific neural activations, normalizations, duration alignment, and relative-position
//! attention primitives complementing `ops.zig`.
const std = @import("std");
const math = std.math;
const builtin = @import("builtin");
const metal = @import("metal.zig");

const VecLen: usize = if (builtin.cpu.arch == .x86_64) 8 else 4;
const Vec = @Vector(VecLen, f32);

inline fn simdMeanAndVar(slice: []const f32) struct { mean: f64, variance: f64 } {
    if (slice.len == 0) return .{ .mean = 0.0, .variance = 0.0 };
    const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(slice.len));
    var sum_v: @Vector(4, f64) = @splat(0.0);
    var i: usize = 0;
    while (i + 4 <= slice.len) : (i += 4) {
        const fv: @Vector(4, f32) = slice[i..][0..4].*;
        sum_v += @as(@Vector(4, f64), fv);
    }
    var sum: f64 = @reduce(.Add, sum_v);
    while (i < slice.len) : (i += 1) sum += slice[i];
    const mean = sum * inv_n;

    const mean_v: @Vector(4, f64) = @splat(mean);
    var var_v: @Vector(4, f64) = @splat(0.0);
    i = 0;
    while (i + 4 <= slice.len) : (i += 4) {
        const fv: @Vector(4, f32) = slice[i..][0..4].*;
        const d = @as(@Vector(4, f64), fv) - mean_v;
        var_v = @mulAdd(@Vector(4, f64), d, d, var_v);
    }
    var var_sum: f64 = @reduce(.Add, var_v);
    while (i < slice.len) : (i += 1) {
        const d = @as(f64, slice[i]) - mean;
        var_sum += d * d;
    }
    return .{ .mean = mean, .variance = var_sum * inv_n };
}

inline fn simdMeanSq(slice: []const f32) f64 {
    if (slice.len == 0) return 0.0;
    var sq_v: @Vector(4, f64) = @splat(0.0);
    var i: usize = 0;
    while (i + 4 <= slice.len) : (i += 4) {
        const fv: @Vector(4, f32) = slice[i..][0..4].*;
        const dv: @Vector(4, f64) = fv;
        sq_v = @mulAdd(@Vector(4, f64), dv, dv, sq_v);
    }
    var sq: f64 = @reduce(.Add, sq_v);
    while (i < slice.len) : (i += 1) {
        const d: f64 = slice[i];
        sq += d * d;
    }
    return sq / @as(f64, @floatFromInt(slice.len));
}

inline fn simdDot(a: []const f32, b: []const f32) f32 {
    var acc: Vec = @splat(0.0);
    var i: usize = 0;
    while (i + VecLen <= a.len) : (i += VecLen) {
        acc = @mulAdd(Vec, a[i..][0..VecLen].*, b[i..][0..VecLen].*, acc);
    }
    var sum = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) sum += a[i] * b[i];
    return sum;
}

inline fn simdAxpy(dst: []f32, scale: f32, src: []const f32) void {
    const sv: Vec = @splat(scale);
    var i: usize = 0;
    while (i + VecLen <= dst.len) : (i += VecLen) {
        dst[i..][0..VecLen].* = @mulAdd(Vec, sv, src[i..][0..VecLen].*, dst[i..][0..VecLen].*);
    }
    while (i < dst.len) : (i += 1) dst[i] += scale * src[i];
}

inline fn tanhVec(x: Vec) Vec {
    const one: Vec = @splat(1.0);
    const neg_one: Vec = @splat(-1.0);
    const zero: Vec = @splat(0.0);
    const neg_two: Vec = @splat(-2.0);
    const max_ax: Vec = @splat(20.0);
    const ax = @min(max_ax, @abs(x));
    const e = @exp(neg_two * ax);
    const mag = (one - e) / (one + e);
    return @select(f32, x < zero, neg_one * mag, mag);
}

inline fn sigmoidVec(x: Vec) Vec {
    const lo: Vec = @splat(-80.0);
    const hi: Vec = @splat(80.0);
    const one: Vec = @splat(1.0);
    return one / (one + @exp(-@min(hi, @max(lo, x))));
}

inline fn softplusVec(x: Vec) Vec {
    const thresh: Vec = @splat(20.0);
    const one: Vec = @splat(1.0);
    const clamped = @min(thresh, x);
    return @select(f32, x > thresh, x, @log(one + @exp(clamped)));
}

/// InstanceNorm1d in-place on channels-first `[channels, time]` (SIMD-accelerated).
pub fn instanceNorm1d(
    x: []f32,
    channels: usize,
    time: usize,
    weight: ?[]const f32,
    bias: ?[]const f32,
    eps: f32,
) void {
    if (time == 0) return;
    for (0..channels) |c| {
        const row = x[c * time .. (c + 1) * time];
        const mv = simdMeanAndVar(row);
        const inv_std: f32 = @floatCast(1.0 / @sqrt(mv.variance + @as(f64, eps)));
        const mean_f: f32 = @floatCast(mv.mean);
        const w: f32 = if (weight) |ww| ww[c] else 1.0;
        const b: f32 = if (bias) |bb| bb[c] else 0.0;
        const scale_v: Vec = @splat(inv_std * w);
        const mean_v: Vec = @splat(mean_f);
        const bias_v: Vec = @splat(b);
        var i: usize = 0;
        while (i + VecLen <= time) : (i += VecLen) {
            const xv: Vec = row[i..][0..VecLen].*;
            row[i..][0..VecLen].* = @mulAdd(Vec, xv - mean_v, scale_v, bias_v);
        }
        while (i < time) : (i += 1) {
            row[i] = ((row[i] - mean_f) * inv_std) * w + b;
        }
    }
}

/// Adaptive Instance Normalization 1D (StyleTTS2 / Kokoro-82M, SIMD-accelerated):
///   `y[c, t] = (1 + gamma[c]) * ((x[c, t] - mean[c]) / sqrt(var[c] + eps)) + beta[c]`
pub fn adaIN1d(
    x: []f32,
    channels: usize,
    time: usize,
    gamma: []const f32,
    beta: []const f32,
    eps: f32,
) void {
    if (time == 0) return;
    std.debug.assert(gamma.len >= channels and beta.len >= channels);
    if (metal.adaIN1d(x, gamma, beta, channels, time, eps)) return;
    for (0..channels) |c| {
        const row = x[c * time .. (c + 1) * time];
        const mv = simdMeanAndVar(row);
        const inv_std: f32 = @floatCast(1.0 / @sqrt(mv.variance + @as(f64, eps)));
        const mean_f: f32 = @floatCast(mv.mean);
        const scale = (1.0 + gamma[c]) * inv_std;
        const shift = beta[c];
        const scale_v: Vec = @splat(scale);
        const mean_v: Vec = @splat(mean_f);
        const shift_v: Vec = @splat(shift);
        var i: usize = 0;
        while (i + VecLen <= time) : (i += VecLen) {
            const xv: Vec = row[i..][0..VecLen].*;
            row[i..][0..VecLen].* = @mulAdd(Vec, xv - mean_v, scale_v, shift_v);
        }
        while (i < time) : (i += 1) {
            row[i] = scale * (row[i] - mean_f) + shift;
        }
    }
}

/// Adaptive LayerNorm over `[seq_len, channels]` (Kokoro-82M Prosody DurationEncoder):
///   `y[t, c] = (1 + gamma[c]) * LN(x[t])[c] + beta[c]`
pub fn adaLayerNorm(
    x: []f32,
    seq_len: usize,
    channels: usize,
    gamma: []const f32,
    beta: []const f32,
    eps: f32,
) void {
    if (channels == 0) return;
    for (0..seq_len) |t| {
        const row = x[t * channels .. (t + 1) * channels];
        const mv = simdMeanAndVar(row);
        const inv_std: f32 = @floatCast(1.0 / @sqrt(mv.variance + @as(f64, eps)));
        const mean_f: f32 = @floatCast(mv.mean);
        const mean_v: Vec = @splat(mean_f);
        const inv_v: Vec = @splat(inv_std);
        const one_v: Vec = @splat(1.0);
        var c: usize = 0;
        while (c + VecLen <= channels) : (c += VecLen) {
            const xv: Vec = row[c..][0..VecLen].*;
            const gv: Vec = gamma[c..][0..VecLen].*;
            const bv: Vec = beta[c..][0..VecLen].*;
            row[c..][0..VecLen].* = @mulAdd(Vec, (one_v + gv), (xv - mean_v) * inv_v, bv);
        }
        while (c < channels) : (c += 1) {
            row[c] = (1.0 + gamma[c]) * ((row[c] - mean_f) * inv_std) + beta[c];
        }
    }
}

/// SIMD RMSNorm in-place over `[seq_len, channels]` (`y[t, c] = w[c] * x[t, c] / sqrt(mean(x^2) + eps)`).
pub fn rmsNormInplace(
    x: []f32,
    seq_len: usize,
    channels: usize,
    weight: ?[]const f32,
    eps: f32,
) void {
    if (channels == 0) return;
    for (0..seq_len) |t| {
        const row = x[t * channels .. (t + 1) * channels];
        const inv_rms: f32 = @floatCast(1.0 / @sqrt(simdMeanSq(row) + @as(f64, eps)));
        const inv_v: Vec = @splat(inv_rms);
        var c: usize = 0;
        if (weight) |w| {
            while (c + VecLen <= channels) : (c += VecLen) {
                const xv: Vec = row[c..][0..VecLen].*;
                const wv: Vec = w[c..][0..VecLen].*;
                row[c..][0..VecLen].* = xv * inv_v * wv;
            }
            while (c < channels) : (c += 1) row[c] *= inv_rms * w[c];
        } else {
            while (c + VecLen <= channels) : (c += VecLen) {
                const xv: Vec = row[c..][0..VecLen].*;
                row[c..][0..VecLen].* = xv * inv_v;
            }
            while (c < channels) : (c += 1) row[c] *= inv_rms;
        }
    }
}

/// SIMD GroupNorm1d in-place on channels-first `[channels, time]` (HiFi-GAN / diffusion / speech models).
pub fn groupNorm1d(
    x: []f32,
    channels: usize,
    time: usize,
    num_groups: usize,
    weight: ?[]const f32,
    bias: ?[]const f32,
    eps: f32,
) !void {
    if (time == 0 or num_groups == 0 or channels == 0 or channels % num_groups != 0) return error.InvalidArgument;
    const c_per_g = channels / num_groups;

    for (0..num_groups) |g| {
        const c0 = g * c_per_g;
        const slice = x[c0 * time .. (c0 + c_per_g) * time];
        const mv = simdMeanAndVar(slice);
        const inv_std: f32 = @floatCast(1.0 / @sqrt(mv.variance + @as(f64, eps)));
        const mean_f: f32 = @floatCast(mv.mean);
        const mean_v: Vec = @splat(mean_f);

        for (0..c_per_g) |dc| {
            const ch = c0 + dc;
            const row = x[ch * time .. (ch + 1) * time];
            const w: f32 = if (weight) |ww| ww[ch] else 1.0;
            const b: f32 = if (bias) |bb| bb[ch] else 0.0;
            const scale_v: Vec = @splat(inv_std * w);
            const bias_v: Vec = @splat(b);
            var i: usize = 0;
            while (i + VecLen <= time) : (i += VecLen) {
                const xv: Vec = row[i..][0..VecLen].*;
                row[i..][0..VecLen].* = @mulAdd(Vec, xv - mean_v, scale_v, bias_v);
            }
            while (i < time) : (i += 1) {
                row[i] = ((row[i] - mean_f) * inv_std) * w + b;
            }
        }
    }
}

/// SIMD LeakyReLU in-place (with automatic Metal GPU dispatch on large tensors).
pub fn leakyReluInplace(x: []f32, negative_slope: f32) void {
    if (metal.leakyReluInplace(x, negative_slope)) return;
    const zero: Vec = @splat(0.0);
    const slope: Vec = @splat(negative_slope);
    var i: usize = 0;
    while (i + VecLen <= x.len) : (i += VecLen) {
        const v: Vec = x[i..][0..VecLen].*;
        x[i..][0..VecLen].* = @select(f32, v >= zero, v, v * slope);
    }
    while (i < x.len) : (i += 1) {
        if (x[i] < 0.0) x[i] *= negative_slope;
    }
}

/// Snake / SnakeBeta activation on channels-first `[channels, time]` (SIMD-accelerated):
///   `y = x + (1 / beta) * sin^2(alpha * x)` (when `beta_opt == null`, `beta = alpha`).
/// If `log_scale` is true (BigVGAN/Kokoro), applies `exp` to `alpha`/`beta`.
pub fn snakeInplace(
    x: []f32,
    channels: usize,
    time: usize,
    alpha: []const f32,
    beta_opt: ?[]const f32,
    log_scale: bool,
) void {
    if (!log_scale and beta_opt == null and metal.snakeInplace(x, alpha, channels, time)) return;
    for (0..channels) |c| {
        const a_raw = alpha[c];
        const a = if (log_scale) @exp(a_raw) else a_raw;
        const b_raw = if (beta_opt) |b| b[c] else a_raw;
        const b = if (log_scale) @exp(b_raw) else b_raw;
        const inv_b = 1.0 / @max(@abs(b), 1e-9);
        const av: Vec = @splat(a);
        const inv_bv: Vec = @splat(inv_b);
        const row = x[c * time .. (c + 1) * time];
        var i: usize = 0;
        while (i + VecLen <= time) : (i += VecLen) {
            const xv: Vec = row[i..][0..VecLen].*;
            const s = @sin(av * xv);
            row[i..][0..VecLen].* = @mulAdd(Vec, s * s, inv_bv, xv);
        }
        while (i < time) : (i += 1) {
            const s = @sin(a * row[i]);
            row[i] = row[i] + inv_b * s * s;
        }
    }
}

pub fn tanhInplace(x: []f32) void {
    var i: usize = 0;
    while (i + VecLen <= x.len) : (i += VecLen) {
        x[i..][0..VecLen].* = tanhVec(x[i..][0..VecLen].*);
    }
    while (i < x.len) : (i += 1) x[i] = math.tanh(x[i]);
}

pub fn sigmoidInplace(x: []f32) void {
    var i: usize = 0;
    while (i + VecLen <= x.len) : (i += VecLen) {
        x[i..][0..VecLen].* = sigmoidVec(x[i..][0..VecLen].*);
    }
    while (i < x.len) : (i += 1) x[i] = 1.0 / (1.0 + @exp(-math.clamp(x[i], -80.0, 80.0)));
}

pub fn softplusInplace(x: []f32) void {
    var i: usize = 0;
    while (i + VecLen <= x.len) : (i += VecLen) {
        x[i..][0..VecLen].* = softplusVec(x[i..][0..VecLen].*);
    }
    while (i < x.len) : (i += 1) {
        x[i] = if (x[i] > 20.0) x[i] else @log(1.0 + @exp(x[i]));
    }
}

pub fn mishInplace(x: []f32) void {
    var i: usize = 0;
    while (i + VecLen <= x.len) : (i += VecLen) {
        const xv: Vec = x[i..][0..VecLen].*;
        x[i..][0..VecLen].* = xv * tanhVec(softplusVec(xv));
    }
    while (i < x.len) : (i += 1) {
        const sp = if (x[i] > 20.0) x[i] else @log(1.0 + @exp(x[i]));
        x[i] = x[i] * math.tanh(sp);
    }
}

pub fn siluInplace(x: []f32) void {
    var i: usize = 0;
    while (i + VecLen <= x.len) : (i += VecLen) {
        const xv: Vec = x[i..][0..VecLen].*;
        x[i..][0..VecLen].* = xv * sigmoidVec(xv);
    }
    while (i < x.len) : (i += 1) {
        const sig = 1.0 / (1.0 + @exp(-math.clamp(x[i], -80.0, 80.0)));
        x[i] = x[i] * sig;
    }
}

/// SIMD HardSigmoid in-place (MobileNetV3 / PaddleOCR PP-OCRv4): `clamp(x + 3, 0, 6) / 6`.
pub fn hardSigmoidInplace(x: []f32) void {
    const zero: Vec = @splat(0.0);
    const three: Vec = @splat(3.0);
    const six: Vec = @splat(6.0);
    const inv6: Vec = @splat(1.0 / 6.0);
    var i: usize = 0;
    while (i + VecLen <= x.len) : (i += VecLen) {
        const xv: Vec = x[i..][0..VecLen].*;
        x[i..][0..VecLen].* = @min(six, @max(zero, xv + three)) * inv6;
    }
    while (i < x.len) : (i += 1) {
        x[i] = math.clamp(x[i] + 3.0, 0.0, 6.0) * (1.0 / 6.0);
    }
}

/// SIMD HardSwish in-place (MobileNetV3 / PaddleOCR PP-OCRv4): `x * clamp(x + 3, 0, 6) / 6`.
pub fn hardSwishInplace(x: []f32) void {
    const zero: Vec = @splat(0.0);
    const three: Vec = @splat(3.0);
    const six: Vec = @splat(6.0);
    const inv6: Vec = @splat(1.0 / 6.0);
    var i: usize = 0;
    while (i + VecLen <= x.len) : (i += VecLen) {
        const xv: Vec = x[i..][0..VecLen].*;
        x[i..][0..VecLen].* = xv * @min(six, @max(zero, xv + three)) * inv6;
    }
    while (i < x.len) : (i += 1) {
        x[i] = x[i] * math.clamp(x[i] + 3.0, 0.0, 6.0) * (1.0 / 6.0);
    }
}

/// SIMD Exponential Linear Unit (ELU) in-place: `x >= 0 ? x : alpha * (exp(x) - 1)`.
pub fn eluInplace(x: []f32, alpha: f32) void {
    const zero: Vec = @splat(0.0);
    const one: Vec = @splat(1.0);
    const lo: Vec = @splat(-80.0);
    const av: Vec = @splat(alpha);
    var i: usize = 0;
    while (i + VecLen <= x.len) : (i += VecLen) {
        const xv: Vec = x[i..][0..VecLen].*;
        const neg = av * (@exp(@min(zero, @max(lo, xv))) - one);
        x[i..][0..VecLen].* = @select(f32, xv >= zero, xv, neg);
    }
    while (i < x.len) : (i += 1) {
        if (x[i] < 0.0) x[i] = alpha * (@exp(@max(x[i], -80.0)) - 1.0);
    }
}

/// SIMD QuickGELU in-place (CLIP / OpenAI): `x * sigmoid(1.702 * x)`.
pub fn geluQuickInplace(x: []f32) void {
    const k: Vec = @splat(1.702);
    var i: usize = 0;
    while (i + VecLen <= x.len) : (i += VecLen) {
        const xv: Vec = x[i..][0..VecLen].*;
        x[i..][0..VecLen].* = xv * sigmoidVec(xv * k);
    }
    while (i < x.len) : (i += 1) {
        const sig = 1.0 / (1.0 + @exp(-math.clamp(1.702 * x[i], -80.0, 80.0)));
        x[i] = x[i] * sig;
    }
}

/// Monotonic duration expansion (channels-first `[dim, t_phon]` -> `[dim, t_frame]`).
/// Returns total `t_frame`.
pub fn lengthRegulate(
    hidden: []const f32,
    dim: usize,
    durations: []const u32,
    out: []f32,
) usize {
    var total_frames: usize = 0;
    for (durations) |d| total_frames += d;
    if (total_frames == 0) return 0;
    const t_phon = durations.len;
    std.debug.assert(hidden.len >= dim * t_phon);
    std.debug.assert(out.len >= dim * total_frames);

    for (0..dim) |c| {
        const src = hidden[c * t_phon .. (c + 1) * t_phon];
        const dst = out[c * total_frames .. (c + 1) * total_frames];
        var pos: usize = 0;
        for (0..t_phon) |p| {
            const d = durations[p];
            if (d == 0) continue;
            @memset(dst[pos .. pos + d], src[p]);
            pos += d;
        }
    }
    return total_frames;
}

/// Relative-position multi-head self-attention (Shaw et al. / VITS TextEncoder).
/// `q`, `k`, `v`, `out`: `[seq_len, d_model]`.
/// `rel_k`: `[2 * window_size + 1, head_dim]` (shared across heads, VITS default) or `[n_heads, 2*W+1, head_dim]`.
pub fn relativeAttentionForward(
    allocator: std.mem.Allocator,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    rel_k: ?[]const f32,
    rel_v: ?[]const f32,
    seq_len: usize,
    d_model: usize,
    n_heads: usize,
    window_size: usize,
    out: []f32,
) !void {
    if (seq_len == 0 or n_heads == 0 or d_model % n_heads != 0) return error.InvalidArgument;
    const hd = d_model / n_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const rel_len = 2 * window_size + 1;
    const win_i: isize = @intCast(window_size);

    const scores = try allocator.alloc(f32, seq_len);
    defer allocator.free(scores);

    @memset(out[0 .. seq_len * d_model], 0.0);

    const rel_stride = rel_len * hd;
    const rel_k_per_head = if (rel_k) |rk| (rk.len >= n_heads * rel_stride) else false;
    const rel_v_per_head = if (rel_v) |rv| (rv.len >= n_heads * rel_stride) else false;

    for (0..n_heads) |h| {
        const h_off = h * hd;
        const rk_head: ?[]const f32 = if (rel_k) |rk|
            if (rel_k_per_head) rk[h * rel_stride .. (h + 1) * rel_stride] else rk
        else
            null;
        const rv_head: ?[]const f32 = if (rel_v) |rv|
            if (rel_v_per_head) rv[h * rel_stride .. (h + 1) * rel_stride] else rv
        else
            null;

        for (0..seq_len) |i| {
            const qi = q[i * d_model + h_off .. i * d_model + h_off + hd];
            var max_s: f32 = -math.inf(f32);
            for (0..seq_len) |j| {
                const kj = k[j * d_model + h_off .. j * d_model + h_off + hd];
                var dot = simdDot(qi, kj);
                if (rk_head) |rk| {
                    const rel_idx_i = math.clamp(@as(isize, @intCast(j)) - @as(isize, @intCast(i)), -win_i, win_i) + win_i;
                    const r_off = @as(usize, @intCast(rel_idx_i)) * hd;
                    if (r_off + hd <= rk.len) {
                        dot += simdDot(qi, rk[r_off .. r_off + hd]);
                    }
                }
                const s = dot * scale;
                scores[j] = s;
                if (s > max_s) max_s = s;
            }
            var sum_exp: f32 = 0.0;
            for (0..seq_len) |j| {
                const e = @exp(scores[j] - max_s);
                scores[j] = e;
                sum_exp += e;
            }
            const inv_sum = 1.0 / @max(sum_exp, 1e-12);
            const oi = out[i * d_model + h_off .. i * d_model + h_off + hd];
            for (0..seq_len) |j| {
                const p = scores[j] * inv_sum;
                const vj = v[j * d_model + h_off .. j * d_model + h_off + hd];
                simdAxpy(oi, p, vj);
                if (rv_head) |rv| {
                    const rel_idx_i = math.clamp(@as(isize, @intCast(j)) - @as(isize, @intCast(i)), -win_i, win_i) + win_i;
                    const r_off = @as(usize, @intCast(rel_idx_i)) * hd;
                    if (r_off + hd <= rv.len) {
                        simdAxpy(oi, p, rv[r_off .. r_off + hd]);
                    }
                }
            }
        }
    }
}

/// Monotonic Alignment Search (Glow-TTS / VITS / Matcha-TTS Viterbi DP).
/// Given log-likelihood matrix `log_probs[t_text, t_mel]`, finds the maximum-likelihood
/// monotonic alignment path and writes integer frame durations into `durations_out[0..t_text]`
/// such that every phoneme has duration >= 1 and `sum(durations_out) == t_mel`.
pub fn monotonicAlignmentSearch(
    allocator: std.mem.Allocator,
    log_probs: []const f32,
    t_text: usize,
    t_mel: usize,
    durations_out: []u32,
) !void {
    if (t_text == 0 or t_mel < t_text or durations_out.len < t_text) return error.InvalidArgument;
    const total = std.math.mul(usize, t_text, t_mel) catch return error.Overflow;
    if (log_probs.len < total) return error.InvalidArgument;

    const q = try allocator.alloc(f32, total);
    defer allocator.free(q);
    const ninf = -math.inf(f32);
    @memset(q, ninf);

    for (0..t_mel) |j| {
        const i_max = @min(t_text, j + 1);
        for (0..i_max) |i| {
            const val = log_probs[i * t_mel + j];
            if (j == 0) {
                q[i * t_mel + j] = if (i == 0) val else ninf;
            } else {
                const stay = q[i * t_mel + (j - 1)];
                const step = if (i > 0) q[(i - 1) * t_mel + (j - 1)] else ninf;
                q[i * t_mel + j] = @max(stay, step) + val;
            }
        }
    }

    @memset(durations_out[0..t_text], 0);
    var idx: usize = t_text - 1;
    var j: usize = t_mel;
    while (j > 0) {
        j -= 1;
        durations_out[idx] += 1;
        if (idx > 0 and j > 0) {
            if (idx == j or q[(idx - 1) * t_mel + (j - 1)] >= q[idx * t_mel + (j - 1)]) {
                idx -= 1;
            }
        }
    }
}

/// Compute Press et al. ALiBi attention head slopes for `n_heads` (both power-of-2 and
/// non-power-of-2 head counts, matching HuggingFace Transformers exactly).
pub fn alibiSlopes(n_heads: usize, out: []f32) void {
    const n = @min(n_heads, out.len);
    if (n == 0) return;
    // Largest power of 2 <= n_heads
    var pow2: usize = 1;
    while (pow2 * 2 <= n_heads) : (pow2 *= 2) {}
    const ratio1 = math.pow(f64, 2.0, -8.0 / @as(f64, @floatFromInt(pow2)));
    var p = ratio1;
    const first_n = @min(pow2, n);
    for (0..first_n) |i| {
        out[i] = @floatCast(p);
        p *= ratio1;
    }
    if (first_n < n) {
        const ratio2 = math.pow(f64, 2.0, -8.0 / @as(f64, @floatFromInt(pow2 * 2)));
        var p2 = ratio2;
        for (first_n..n) |i| {
            out[i] = @floatCast(p2);
            p2 *= ratio2 * ratio2;
        }
    }
}

/// Interleaved Vaswani/FastSpeech2/Conformer sinusoidal positional encoding `[seq_len, d_model]`:
/// `PE[t, 2k] = sin((pos_offset + t) / 10000^(2k / d_model))`, `PE[t, 2k+1] = cos(...)`.
pub fn sinusoidalPositionalEncoding(out: []f32, seq_len: usize, d_model: usize, pos_offset: usize) void {
    if (seq_len == 0 or d_model == 0) return;
    std.debug.assert(out.len >= seq_len * d_model);
    const inv_d = 1.0 / @as(f64, @floatFromInt(d_model));
    const pairs = d_model / 2;
    for (0..seq_len) |t| {
        const pos: f64 = @floatFromInt(pos_offset + t);
        const row = out[t * d_model .. (t + 1) * d_model];
        for (0..pairs) |k| {
            const freq = pos / math.pow(f64, 10000.0, @as(f64, @floatFromInt(2 * k)) * inv_d);
            row[2 * k] = @floatCast(@sin(freq));
            row[2 * k + 1] = @floatCast(@cos(freq));
        }
        if ((d_model & 1) != 0) {
            const freq = pos / math.pow(f64, 10000.0, @as(f64, @floatFromInt(d_model - 1)) * inv_d);
            row[d_model - 1] = @floatCast(@sin(freq));
        }
    }
}

test "adaIN1d normalizes and applies style modulation" {
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0, 10.0, 10.0, 10.0, 10.0 }; // [2, 4]
    const gamma = [_]f32{ 1.0, 0.5 };
    const beta = [_]f32{ 0.5, -2.0 };
    adaIN1d(&x, 2, 4, &gamma, &beta, 1e-5);
    // Row 0 mean should be beta[0]=0.5
    const m0 = (x[0] + x[1] + x[2] + x[3]) / 4.0;
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), m0, 1e-4);
    // Row 1 constant input -> zero after norm -> beta[1]=-2.0
    try std.testing.expectApproxEqAbs(@as(f32, -2.0), x[4], 1e-4);
}

test "lengthRegulate expands durations" {
    const h = [_]f32{ 1.0, 2.0, 3.0, 10.0, 20.0, 30.0 }; // [dim=2, t_phon=3]
    const dur = [_]u32{ 2, 1, 3 };
    var out: [12]f32 = undefined;
    const tf = lengthRegulate(&h, 2, &dur, &out);
    try std.testing.expectEqual(@as(usize, 6), tf);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1, 1, 2, 3, 3, 3 }, out[0..6]);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 10, 10, 20, 30, 30, 30 }, out[6..12]);
}

test "rmsNormInplace and groupNorm1d normalize accurately" {
    var r = [_]f32{ 3.0, 4.0, 0.0, 0.0 }; // [1, 4], rms = sqrt(25/4) = 2.5
    const w = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    rmsNormInplace(&r, 1, 4, &w, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.2), r[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.6), r[1], 1e-4);

    var g = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 }; // [4, 2] with 2 groups -> group 0 = {1,2,3,4}, group 1 = {5,6,7,8}
    const gw = [_]f32{ 1, 1, 1, 1 };
    const gb = [_]f32{ 0, 0, 2, 2 };
    try groupNorm1d(&g, 4, 2, 2, &gw, &gb, 1e-5);
    const mean0 = (g[0] + g[1] + g[2] + g[3]) / 4.0;
    const mean1 = (g[4] + g[5] + g[6] + g[7]) / 4.0;
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), mean0, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), mean1, 1e-4);
}

test "SIMD TTS activations match scalar definitions across vector + tail lanes" {
    const base = [_]f32{ -3.5, -1.0, -0.25, 0.0, 0.25, 1.0, 3.5, 25.0, -100.0 };

    var t = base;
    tanhInplace(&t);
    for (base, t) |x, y| try std.testing.expectApproxEqAbs(math.tanh(x), y, 1e-5);

    var s = base;
    sigmoidInplace(&s);
    for (base, s) |x, y| {
        const exp_y = 1.0 / (1.0 + @exp(-math.clamp(x, -80.0, 80.0)));
        try std.testing.expectApproxEqAbs(exp_y, y, 1e-5);
    }

    var sp = base;
    softplusInplace(&sp);
    for (base, sp) |x, y| {
        const exp_y = if (x > 20.0) x else @log(1.0 + @exp(x));
        try std.testing.expectApproxEqAbs(exp_y, y, 1e-5);
    }

    var m = base;
    mishInplace(&m);
    for (base, m) |x, y| {
        const sv = if (x > 20.0) x else @log(1.0 + @exp(x));
        try std.testing.expectApproxEqAbs(x * math.tanh(sv), y, 1e-5);
    }

    var si = base;
    siluInplace(&si);
    for (base, si) |x, y| {
        const exp_y = x / (1.0 + @exp(-math.clamp(x, -80.0, 80.0)));
        try std.testing.expectApproxEqAbs(exp_y, y, 1e-5);
    }

    var sn = [_]f32{ -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0 };
    const alpha = [_]f32{2.0};
    const beta = [_]f32{4.0};
    const sn_orig = sn;
    snakeInplace(&sn, 1, sn.len, &alpha, &beta, false);
    for (sn_orig, sn) |x, y| {
        const sv = @sin(2.0 * x);
        try std.testing.expectApproxEqAbs(x + 0.25 * sv * sv, y, 1e-5);
    }
}

test "relativeAttentionForward supports both shared and per-head relative embeddings" {
    const a = std.testing.allocator;
    const seq_len: usize = 4;
    const n_heads: usize = 2;
    const hd: usize = 8;
    const d_model = n_heads * hd;
    const window: usize = 2;
    const rel_len = 2 * window + 1;

    var prng = std.Random.DefaultPrng.init(515);
    const rng = prng.random();
    var q: [seq_len * d_model]f32 = undefined;
    var k: [seq_len * d_model]f32 = undefined;
    var v: [seq_len * d_model]f32 = undefined;
    for (&q) |*x| x.* = rng.float(f32) - 0.5;
    for (&k) |*x| x.* = rng.float(f32) - 0.5;
    for (&v) |*x| x.* = rng.float(f32) - 0.5;

    var rel_k_shared: [rel_len * hd]f32 = undefined;
    for (&rel_k_shared) |*x| x.* = rng.float(f32) * 0.2;
    var rel_k_per_head: [n_heads * rel_len * hd]f32 = undefined;
    @memcpy(rel_k_per_head[0 .. rel_len * hd], &rel_k_shared);
    @memcpy(rel_k_per_head[rel_len * hd ..], &rel_k_shared);

    var out_shared: [seq_len * d_model]f32 = undefined;
    var out_per_head: [seq_len * d_model]f32 = undefined;
    try relativeAttentionForward(a, &q, &k, &v, &rel_k_shared, null, seq_len, d_model, n_heads, window, &out_shared);
    try relativeAttentionForward(a, &q, &k, &v, &rel_k_per_head, null, seq_len, d_model, n_heads, window, &out_per_head);
    for (out_shared, out_per_head) |s, p| try std.testing.expectApproxEqAbs(s, p, 1e-5);
}

test "monotonicAlignmentSearch, alibiSlopes, and sinusoidalPositionalEncoding" {
    const a = std.testing.allocator;

    // 3 phonemes aligned to 6 mel frames: phoneme 0 favors [0,1], phoneme 1 favors [2,3,4], phoneme 2 favors [5]
    const lp = [_]f32{
        0.0,  0.0,  -5.0, -5.0, -5.0, -5.0,
        -5.0, -5.0, 0.0,  0.0,  0.0,  -5.0,
        -5.0, -5.0, -5.0, -5.0, -5.0, 0.0,
    };
    var durs: [3]u32 = undefined;
    try monotonicAlignmentSearch(a, &lp, 3, 6, &durs);
    try std.testing.expectEqualSlices(u32, &.{ 2, 3, 1 }, &durs);
    try std.testing.expectError(error.InvalidArgument, monotonicAlignmentSearch(a, &lp, 5, 3, &durs));

    // ALiBi slopes: power-of-2 (n=8 -> 1/2, 1/4, ..., 1/256) and non-power-of-2 (n=12)
    var s8: [8]f32 = undefined;
    alibiSlopes(8, &s8);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), s8[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0 / 256.0), s8[7], 1e-6);

    var s12: [12]f32 = undefined;
    alibiSlopes(12, &s12);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), s12[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(math.pow(f64, 2.0, -0.5))), s12[8], 1e-5);
    try std.testing.expect(s12[8] > s12[9] and s12[9] > s12[10] and s12[10] > s12[11]);

    // Interleaved sinusoidal PE: pos=0 -> [0, 1, 0, 1, ...]
    var pe: [2 * 6]f32 = undefined;
    sinusoidalPositionalEncoding(&pe, 2, 6, 0);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), pe[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), pe[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, @sin(@as(f32, 1.0))), pe[6], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, @cos(@as(f32, 1.0))), pe[7], 1e-5);

    // HardSigmoid, HardSwish, ELU, QuickGELU across SIMD + tail lanes
    const base = [_]f32{ -4.0, -3.0, -1.5, 0.0, 1.5, 3.0, 4.0, -0.5, 2.0 };
    var hs = base;
    hardSigmoidInplace(&hs);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), hs[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), hs[3], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), hs[6], 1e-6);

    var hsw = base;
    hardSwishInplace(&hsw);
    for (base, hs, hsw) |x, s, y| try std.testing.expectApproxEqAbs(x * s, y, 1e-5);

    var el = base;
    eluInplace(&el, 1.0);
    try std.testing.expectApproxEqAbs(@exp(@as(f32, -1.5)) - 1.0, el[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), el[6], 1e-6);

    var gq = base;
    geluQuickInplace(&gq);
    for (base, gq) |x, y| {
        const want = x / (1.0 + @exp(-math.clamp(1.702 * x, -80.0, 80.0)));
        try std.testing.expectApproxEqAbs(want, y, 1e-5);
    }
}
