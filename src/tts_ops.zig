//! TTS-specific neural activations, normalizations, duration alignment, and relative-position
//! attention primitives complementing `ops.zig`.
const std = @import("std");
const math = std.math;
const builtin = @import("builtin");
const metal = @import("metal.zig");

const VecLen: usize = if (builtin.cpu.arch == .x86_64) 8 else 4;
const Vec = @Vector(VecLen, f32);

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
    const inv_t: f64 = 1.0 / @as(f64, @floatFromInt(time));
    for (0..channels) |c| {
        const row = x[c * time .. (c + 1) * time];
        var sum: f64 = 0.0;
        for (row) |v| sum += v;
        const mean = sum * inv_t;
        var var_sum: f64 = 0.0;
        for (row) |v| {
            const d = @as(f64, v) - mean;
            var_sum += d * d;
        }
        const inv_std: f32 = @floatCast(1.0 / @sqrt(var_sum * inv_t + @as(f64, eps)));
        const mean_f: f32 = @floatCast(mean);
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
    const inv_t: f64 = 1.0 / @as(f64, @floatFromInt(time));
    for (0..channels) |c| {
        const row = x[c * time .. (c + 1) * time];
        var sum: f64 = 0.0;
        for (row) |v| sum += v;
        const mean = sum * inv_t;
        var var_sum: f64 = 0.0;
        for (row) |v| {
            const d = @as(f64, v) - mean;
            var_sum += d * d;
        }
        const inv_std: f32 = @floatCast(1.0 / @sqrt(var_sum * inv_t + @as(f64, eps)));
        const mean_f: f32 = @floatCast(mean);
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
    const inv_c: f64 = 1.0 / @as(f64, @floatFromInt(channels));
    for (0..seq_len) |t| {
        const row = x[t * channels .. (t + 1) * channels];
        var sum: f64 = 0.0;
        for (row) |v| sum += v;
        const mean = sum * inv_c;
        var var_sum: f64 = 0.0;
        for (row) |v| {
            const d = @as(f64, v) - mean;
            var_sum += d * d;
        }
        const inv_std: f32 = @floatCast(1.0 / @sqrt(var_sum * inv_c + @as(f64, eps)));
        const mean_f: f32 = @floatCast(mean);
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
    const inv_c: f64 = 1.0 / @as(f64, @floatFromInt(channels));
    for (0..seq_len) |t| {
        const row = x[t * channels .. (t + 1) * channels];
        var sq: f64 = 0.0;
        for (row) |v| sq += @as(f64, v) * @as(f64, v);
        const inv_rms: f32 = @floatCast(1.0 / @sqrt(sq * inv_c + @as(f64, eps)));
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
    const group_n = c_per_g * time;
    const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(group_n));

    for (0..num_groups) |g| {
        const c0 = g * c_per_g;
        const slice = x[c0 * time .. (c0 + c_per_g) * time];
        var sum: f64 = 0.0;
        for (slice) |v| sum += v;
        const mean = sum * inv_n;
        var var_sum: f64 = 0.0;
        for (slice) |v| {
            const d = @as(f64, v) - mean;
            var_sum += d * d;
        }
        const inv_std: f32 = @floatCast(1.0 / @sqrt(var_sum * inv_n + @as(f64, eps)));
        const mean_f: f32 = @floatCast(mean);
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

/// Snake / SnakeBeta activation on channels-first `[channels, time]`:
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
        const row = x[c * time .. (c + 1) * time];
        for (row) |*v| {
            const s = @sin(a * v.*);
            v.* = v.* + inv_b * s * s;
        }
    }
}

pub fn tanhInplace(x: []f32) void {
    for (x) |*v| v.* = math.tanh(v.*);
}

pub fn sigmoidInplace(x: []f32) void {
    for (x) |*v| v.* = 1.0 / (1.0 + @exp(-math.clamp(v.*, -80.0, 80.0)));
}

pub fn softplusInplace(x: []f32) void {
    for (x) |*v| {
        v.* = if (v.* > 20.0) v.* else @log(1.0 + @exp(v.*));
    }
}

pub fn mishInplace(x: []f32) void {
    for (x) |*v| {
        const sp = if (v.* > 20.0) v.* else @log(1.0 + @exp(v.*));
        v.* = v.* * math.tanh(sp);
    }
}

pub fn siluInplace(x: []f32) void {
    for (x) |*v| {
        const sig = 1.0 / (1.0 + @exp(-math.clamp(v.*, -80.0, 80.0)));
        v.* = v.* * sig;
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

    for (0..n_heads) |h| {
        const h_off = h * hd;
        for (0..seq_len) |i| {
            const qi = q[i * d_model + h_off .. i * d_model + h_off + hd];
            var max_s: f32 = -math.inf(f32);
            for (0..seq_len) |j| {
                const kj = k[j * d_model + h_off .. j * d_model + h_off + hd];
                var dot: f32 = 0.0;
                for (0..hd) |d| dot += qi[d] * kj[d];
                if (rel_k) |rk| {
                    const rel_idx_i = math.clamp(@as(isize, @intCast(j)) - @as(isize, @intCast(i)), -win_i, win_i) + win_i;
                    const r_off = @as(usize, @intCast(rel_idx_i)) * hd;
                    if (r_off + hd <= rk.len) {
                        for (0..hd) |d| dot += qi[d] * rk[r_off + d];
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
                for (0..hd) |d| oi[d] += p * vj[d];
                if (rel_v) |rv| {
                    const rel_idx_i = math.clamp(@as(isize, @intCast(j)) - @as(isize, @intCast(i)), -win_i, win_i) + win_i;
                    const r_off = @as(usize, @intCast(rel_idx_i)) * hd;
                    if (r_off + hd <= rv.len) {
                        for (0..hd) |d| oi[d] += p * rv[r_off + d];
                    }
                }
            }
        }
    }
    _ = rel_len;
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
