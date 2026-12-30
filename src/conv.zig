//! 1D Convolution primitives for neural TTS (Kokoro-82M, StyleTTS2, VITS, HiFi-GAN, iSTFTNet,
//! ECAPA-TDNN): WeightNorm folding, dilated/grouped/reflected Conv1d, ConvTranspose1d, and
//! WaveNet gated residual convolution blocks.
const std = @import("std");
const math = std.math;
const builtin = @import("builtin");
const gemm = @import("gemm.zig");
const tensor_mod = @import("Tensor.zig");
const thread_pool = @import("thread_pool.zig");

pub const WeightMatrix = tensor_mod.WeightMatrix;

const VecLen: usize = if (builtin.cpu.arch == .x86_64) 8 else 4;
const Vec = @Vector(VecLen, f32);

pub const PadMode = enum {
    zero,
    reflect,
    replicate,
};

pub const Conv1dParams = struct {
    stride: usize = 1,
    padding: usize = 0,
    dilation: usize = 1,
    groups: usize = 1,
    pad_mode: PadMode = .zero,
};

/// Fold PyTorch `weight_norm` parameters at model load time:
///   `W[o, k] = g[o] * v[o, k] / max(||v[o]||_2, eps)`
/// Eliminates runtime norm overhead and enables direct `Q8_0` quantization.
pub fn foldWeightNorm(
    weight_g: []const f32,
    weight_v: []const f32,
    c_out: usize,
    fan_in: usize,
    out_w: []f32,
) void {
    std.debug.assert(weight_g.len >= c_out);
    std.debug.assert(weight_v.len >= c_out * fan_in);
    std.debug.assert(out_w.len >= c_out * fan_in);
    const eps: f32 = 1e-12;
    for (0..c_out) |o| {
        const v_row = weight_v[o * fan_in .. (o + 1) * fan_in];
        const dst_row = out_w[o * fan_in .. (o + 1) * fan_in];
        var sq_v: @Vector(4, f64) = @splat(0.0);
        var k: usize = 0;
        while (k + 4 <= fan_in) : (k += 4) {
            const vf: @Vector(4, f32) = v_row[k..][0..4].*;
            const vd: @Vector(4, f64) = vf;
            sq_v = @mulAdd(@Vector(4, f64), vd, vd, sq_v);
        }
        var sq: f64 = @reduce(.Add, sq_v);
        while (k < fan_in) : (k += 1) {
            const vd: f64 = v_row[k];
            sq += vd * vd;
        }
        const norm: f32 = @max(@as(f32, @floatCast(@sqrt(sq))), eps);
        const scale: f32 = weight_g[o] / norm;
        const scale_v: Vec = @splat(scale);
        k = 0;
        while (k + VecLen <= fan_in) : (k += VecLen) {
            const vv: Vec = v_row[k..][0..VecLen].*;
            dst_row[k..][0..VecLen].* = vv * scale_v;
        }
        while (k < fan_in) : (k += 1) dst_row[k] = v_row[k] * scale;
    }
}

pub fn conv1dOutLen(len_in: usize, kernel: usize, params: Conv1dParams) usize {
    const eff_k = params.dilation * (kernel - 1) + 1;
    const padded = len_in + 2 * params.padding;
    if (padded < eff_k) return 0;
    return (padded - eff_k) / params.stride + 1;
}

pub fn convTranspose1dOutLen(
    len_in: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    output_padding: usize,
) usize {
    if (len_in == 0) return 0;
    const base = (len_in - 1) * stride + dilation * (kernel - 1) + output_padding + 1;
    return if (base > 2 * padding) base - 2 * padding else 0;
}

inline fn samplePadded(channel: []const f32, idx_signed: isize, mode: PadMode) f32 {
    const n: isize = @intCast(channel.len);
    if (n == 0) return 0.0;
    if (idx_signed >= 0 and idx_signed < n) return channel[@intCast(idx_signed)];
    return switch (mode) {
        .zero => 0.0,
        .replicate => if (idx_signed < 0) channel[0] else channel[channel.len - 1],
        .reflect => blk: {
            if (n == 1) break :blk channel[0];
            var i = idx_signed;
            while (i < 0 or i >= n) {
                if (i < 0) i = -i;
                if (i >= n) i = 2 * (n - 1) - i;
            }
            break :blk channel[@intCast(i)];
        },
    };
}

/// General 1D convolution over channels-first tensors `[c_in, len_in] -> [c_out, len_out]`.
/// Weight layout: `[c_out, (c_in / groups) * kernel]` (standard PyTorch `[C_out, C_in/G, K]` row-major).
/// Uses bounded im2col lowered onto `gemm.sgemm` (inheriting SIMD/Accelerate/Metal) for `groups == 1`
/// and F32 weights, or direct multi-threaded quantized evaluation for quantized `WeightMatrix`.
pub fn conv1d(
    allocator: std.mem.Allocator,
    input: []const f32,
    c_in: usize,
    len_in: usize,
    weight: *const WeightMatrix,
    bias: ?[]const f32,
    kernel: usize,
    params: Conv1dParams,
    out: []f32,
    n_threads: usize,
) !void {
    if (params.stride == 0 or params.dilation == 0 or params.groups == 0 or kernel == 0) return error.InvalidArgument;
    if (c_in % params.groups != 0 or weight.rows % params.groups != 0) return error.InvalidArgument;
    const c_out = weight.rows;
    const c_in_g = c_in / params.groups;
    const c_out_g = c_out / params.groups;
    const fan_in = c_in_g * kernel;
    if (weight.cols != fan_in) return error.InvalidArgument;

    const len_out = conv1dOutLen(len_in, kernel, params);
    if (len_out == 0) return;
    std.debug.assert(input.len >= c_in * len_in);
    std.debug.assert(out.len >= c_out * len_out);

    // Tile across time so im2col scratch stays bounded (< 8 MiB even on long sequences).
    const max_tile_t: usize = @max(1, @min(len_out, (1024 * 1024) / @max(fan_in, 1)));
    const col_buf = try allocator.alloc(f32, max_tile_t * fan_in);
    defer allocator.free(col_buf);

    const w_f32_opt = weight.asF32();
    const use_dense_sgemm = (params.groups == 1 and w_f32_opt != null and weight.lora == null);

    var out_tile_buf: []f32 = &.{};
    defer if (out_tile_buf.len > 0) allocator.free(out_tile_buf);
    if (!use_dense_sgemm) {
        out_tile_buf = try allocator.alloc(f32, max_tile_t * c_out_g);
    }

    const pad_i: isize = @intCast(params.padding);
    const stride_i: isize = @intCast(params.stride);
    const dil_i: isize = @intCast(params.dilation);

    for (0..params.groups) |g| {
        const in_c_base = g * c_in_g;
        const out_c_base = g * c_out_g;

        var t0: usize = 0;
        while (t0 < len_out) : (t0 += max_tile_t) {
            const tile_t = @min(max_tile_t, len_out - t0);

            if (use_dense_sgemm) {
                // Build col_mat[fan_in, tile_t] so C[c_out, tile_t] = W[c_out, fan_in] @ col_mat[fan_in, tile_t]
                const len_in_i: isize = @intCast(len_in);
                for (0..c_in_g) |ic| {
                    const src_ch = input[(in_c_base + ic) * len_in .. (in_c_base + ic + 1) * len_in];
                    for (0..kernel) |k| {
                        const row_idx = ic * kernel + k;
                        const dst = col_buf[row_idx * tile_t .. (row_idx + 1) * tile_t];
                        const k_off: isize = @as(isize, @intCast(k)) * dil_i - pad_i;
                        if (params.stride == 1) {
                            const start_idx = @as(isize, @intCast(t0)) + k_off;
                            const end_idx_excl = start_idx + @as(isize, @intCast(tile_t));
                            const mid_start: usize = if (start_idx < 0)
                                @min(tile_t, @as(usize, @intCast(-start_idx)))
                            else
                                0;
                            const mid_end: usize = if (end_idx_excl > len_in_i)
                                if (start_idx >= len_in_i) 0 else @min(tile_t, @as(usize, @intCast(len_in_i - start_idx)))
                            else
                                tile_t;
                            for (0..mid_start) |dt| {
                                dst[dt] = samplePadded(src_ch, start_idx + @as(isize, @intCast(dt)), params.pad_mode);
                            }
                            if (mid_end > mid_start) {
                                const s0: usize = @intCast(start_idx + @as(isize, @intCast(mid_start)));
                                const mid_len = mid_end - mid_start;
                                @memcpy(dst[mid_start..mid_end], src_ch[s0 .. s0 + mid_len]);
                            }
                            const tail_start = @max(mid_start, mid_end);
                            for (tail_start..tile_t) |dt| {
                                dst[dt] = samplePadded(src_ch, start_idx + @as(isize, @intCast(dt)), params.pad_mode);
                            }
                        } else {
                            for (0..tile_t) |dt| {
                                const idx = @as(isize, @intCast(t0 + dt)) * stride_i + k_off;
                                dst[dt] = samplePadded(src_ch, idx, params.pad_mode);
                            }
                        }
                    }
                }
                const w_f32 = w_f32_opt.?;
                // Write directly into strided out[c_out, len_out] with ldc = len_out!
                gemm.sgemm(
                    false,
                    false,
                    c_out,
                    tile_t,
                    fan_in,
                    1.0,
                    w_f32,
                    fan_in,
                    col_buf[0 .. fan_in * tile_t],
                    tile_t,
                    0.0,
                    out[t0..],
                    len_out,
                );
                if (bias) |b| {
                    for (0..c_out) |oc| {
                        const bv = b[oc];
                        const bv_v: Vec = @splat(bv);
                        const dst = out[oc * len_out + t0 .. oc * len_out + t0 + tile_t];
                        var i: usize = 0;
                        while (i + VecLen <= tile_t) : (i += VecLen) {
                            const xv: Vec = dst[i..][0..VecLen].*;
                            dst[i..][0..VecLen].* = xv + bv_v;
                        }
                        while (i < tile_t) : (i += 1) dst[i] += bv;
                    }
                }
            } else {
                // Build row-major patch matrix [tile_t, fan_in] for linearForward / grouped conv
                for (0..tile_t) |dt| {
                    const patch = col_buf[dt * fan_in .. (dt + 1) * fan_in];
                    const t_base: isize = @as(isize, @intCast(t0 + dt)) * stride_i - pad_i;
                    for (0..c_in_g) |ic| {
                        const src_ch = input[(in_c_base + ic) * len_in .. (in_c_base + ic + 1) * len_in];
                        for (0..kernel) |k| {
                            const idx = t_base + @as(isize, @intCast(k)) * dil_i;
                            patch[ic * kernel + k] = samplePadded(src_ch, idx, params.pad_mode);
                        }
                    }
                }
                // Slice group rows from WeightMatrix
                const rb = weight.rowBytes();
                const group_w = WeightMatrix{
                    .rows = c_out_g,
                    .cols = fan_in,
                    .qtype = weight.qtype,
                    .bytes = weight.bytes[out_c_base * rb .. (out_c_base + c_out_g) * rb],
                    .owned = false,
                };
                const group_bias = if (bias) |b| b[out_c_base .. out_c_base + c_out_g] else null;
                gemm.linearForward(
                    tile_t,
                    &group_w,
                    col_buf[0 .. tile_t * fan_in],
                    group_bias,
                    out_tile_buf[0 .. tile_t * c_out_g],
                    n_threads,
                );
                // Transpose [tile_t, c_out_g] -> channels-first out[out_c_base..][t0..]
                for (0..c_out_g) |oc| {
                    const dst = out[(out_c_base + oc) * len_out + t0 ..];
                    for (0..tile_t) |dt| {
                        dst[dt] = out_tile_buf[dt * c_out_g + oc];
                    }
                }
            }
        }
    }
}

/// 1D Transposed Convolution (`nn.ConvTranspose1d`) over `[c_in, len_in] -> [c_out, len_out]`.
/// Weight layout (PyTorch standard): `[c_in, c_out * kernel]` row-major (`[C_in, C_out, K]`).
/// Lowers to batched SGEMM (`W^T @ X`) followed by overlap-add col2im scatter.
pub fn convTranspose1d(
    allocator: std.mem.Allocator,
    input: []const f32,
    c_in: usize,
    len_in: usize,
    weight: *const WeightMatrix,
    bias: ?[]const f32,
    c_out: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    output_padding: usize,
    out: []f32,
    n_threads: usize,
) !void {
    if (stride == 0 or dilation == 0 or kernel == 0 or c_out == 0) return error.InvalidArgument;
    const len_out = convTranspose1dOutLen(len_in, kernel, stride, padding, dilation, output_padding);
    if (len_out == 0) return;
    const ck = c_out * kernel;
    if (weight.rows != c_in or weight.cols != ck) return error.InvalidArgument;
    std.debug.assert(input.len >= c_in * len_in);
    std.debug.assert(out.len >= c_out * len_out);

    // Initialize output with bias (or 0)
    for (0..c_out) |oc| {
        const init_v: f32 = if (bias) |b| b[oc] else 0.0;
        @memset(out[oc * len_out .. (oc + 1) * len_out], init_v);
    }

    // Ensure dense f32 view of weights (dequantize once if quantized)
    const owned_w_f32: ?[]f32 = if (weight.asF32() == null) try weight.toF32Alloc(allocator) else null;
    defer if (owned_w_f32) |wf| allocator.free(wf);
    const w_f32 = weight.asF32() orelse owned_w_f32.?;

    // Tile across input timesteps so col buffer stays bounded (< 8 MiB)
    const max_tile_t: usize = @max(1, @min(len_in, (1024 * 1024) / @max(ck, 1)));
    const col_buf = try allocator.alloc(f32, ck * max_tile_t);
    defer allocator.free(col_buf);

    _ = n_threads;
    const pad_i: isize = @intCast(padding);
    const stride_i: isize = @intCast(stride);
    const dil_i: isize = @intCast(dilation);
    const len_out_i: isize = @intCast(len_out);

    var t0: usize = 0;
    while (t0 < len_in) : (t0 += max_tile_t) {
        const tile_t = @min(max_tile_t, len_in - t0);
        // col_buf[ck, tile_t] = W[c_in, ck]^T @ input[c_in, t0..t0+tile_t] (strided by len_in)
        gemm.sgemm(
            true,
            false,
            ck,
            tile_t,
            c_in,
            1.0,
            w_f32,
            ck,
            input[t0..],
            len_in,
            0.0,
            col_buf[0 .. ck * tile_t],
            tile_t,
        );

        // Col2im scatter-add (SIMD fast path for stride == 1)
        for (0..c_out) |oc| {
            const dst_ch = out[oc * len_out .. (oc + 1) * len_out];
            for (0..kernel) |k| {
                const row = col_buf[(oc * kernel + k) * tile_t .. (oc * kernel + k + 1) * tile_t];
                const k_off: isize = @as(isize, @intCast(k)) * dil_i - pad_i;
                if (stride == 1) {
                    const start_idx = @as(isize, @intCast(t0)) + k_off;
                    const end_idx_excl = start_idx + @as(isize, @intCast(tile_t));
                    if (end_idx_excl <= 0 or start_idx >= len_out_i) continue;
                    const dt_start: usize = if (start_idx < 0) @intCast(-start_idx) else 0;
                    const dt_end: usize = if (end_idx_excl > len_out_i) @intCast(len_out_i - start_idx) else tile_t;
                    const dst_start: usize = @intCast(start_idx + @as(isize, @intCast(dt_start)));
                    const count = dt_end - dt_start;
                    const d_slice = dst_ch[dst_start .. dst_start + count];
                    const r_slice = row[dt_start..dt_end];
                    var i: usize = 0;
                    while (i + VecLen <= count) : (i += VecLen) {
                        const dv: Vec = d_slice[i..][0..VecLen].*;
                        const rv: Vec = r_slice[i..][0..VecLen].*;
                        d_slice[i..][0..VecLen].* = dv + rv;
                    }
                    while (i < count) : (i += 1) d_slice[i] += r_slice[i];
                } else {
                    for (0..tile_t) |dt| {
                        const out_idx = @as(isize, @intCast(t0 + dt)) * stride_i + k_off;
                        if (out_idx >= 0 and out_idx < len_out_i) {
                            dst_ch[@intCast(out_idx)] += row[dt];
                        }
                    }
                }
            }
        }
    }
}

/// WaveNet gated residual convolution layer (used by VITS posterior encoder & normalizing flow):
///   `h = Conv1d_in(x) [+ cond_layer(g)]` (channels = `2 * hidden`)
///   `acts = tanh(h[0..hidden]) * sigmoid(h[hidden..2*hidden])`
///   `res_skip = Conv1d_res_skip(acts)` -> adds residual to `x_inout`, accumulates skip into `skip_accum`.
pub fn wavenetGatedLayer(
    allocator: std.mem.Allocator,
    x_inout: []f32, // [hidden, T]
    cond_in: ?[]const f32, // optional pre-projected [2 * hidden, T] or [2 * hidden, 1] broadcast
    cond_broadcast: bool,
    hidden: usize,
    time: usize,
    in_w: *const WeightMatrix,
    in_b: ?[]const f32,
    kernel: usize,
    dilation: usize,
    res_skip_w: *const WeightMatrix,
    res_skip_b: ?[]const f32,
    is_last: bool,
    skip_accum: []f32, // [hidden, T]
    n_threads: usize,
) !void {
    const pad = (kernel * dilation - dilation) / 2;
    const h = try allocator.alloc(f32, 2 * hidden * time);
    defer allocator.free(h);

    try conv1d(allocator, x_inout, hidden, time, in_w, in_b, kernel, .{
        .padding = pad,
        .dilation = dilation,
    }, h, n_threads);

    if (cond_in) |c| {
        if (cond_broadcast) {
            for (0..2 * hidden) |ch| {
                const cv = c[ch];
                const cv_v: Vec = @splat(cv);
                const row = h[ch * time .. (ch + 1) * time];
                var i: usize = 0;
                while (i + VecLen <= time) : (i += VecLen) {
                    row[i..][0..VecLen].* = @as(Vec, row[i..][0..VecLen].*) + cv_v;
                }
                while (i < time) : (i += 1) row[i] += cv;
            }
        } else {
            const total = 2 * hidden * time;
            var i: usize = 0;
            while (i + VecLen <= total) : (i += VecLen) {
                h[i..][0..VecLen].* = @as(Vec, h[i..][0..VecLen].*) + @as(Vec, c[i..][0..VecLen].*);
            }
            while (i < total) : (i += 1) h[i] += c[i];
        }
    }

    // Gated activation: tanh(first half) * sigmoid(second half)
    const acts = try allocator.alloc(f32, hidden * time);
    defer allocator.free(acts);
    const half = hidden * time;
    for (0..half) |i| {
        const t_val = math.tanh(h[i]);
        const s_val = 1.0 / (1.0 + @exp(-math.clamp(h[half + i], -80.0, 80.0)));
        acts[i] = t_val * s_val;
    }

    const out_channels = if (is_last) hidden else 2 * hidden;
    const rs = try allocator.alloc(f32, out_channels * time);
    defer allocator.free(rs);

    try conv1d(allocator, acts, hidden, time, res_skip_w, res_skip_b, 1, .{}, rs, n_threads);

    if (is_last) {
        var i: usize = 0;
        while (i + VecLen <= half) : (i += VecLen) {
            skip_accum[i..][0..VecLen].* = @as(Vec, skip_accum[i..][0..VecLen].*) + @as(Vec, rs[i..][0..VecLen].*);
        }
        while (i < half) : (i += 1) skip_accum[i] += rs[i];
    } else {
        var i: usize = 0;
        while (i + VecLen <= half) : (i += VecLen) {
            x_inout[i..][0..VecLen].* = @as(Vec, x_inout[i..][0..VecLen].*) + @as(Vec, rs[i..][0..VecLen].*);
            skip_accum[i..][0..VecLen].* = @as(Vec, skip_accum[i..][0..VecLen].*) + @as(Vec, rs[half + i ..][0..VecLen].*);
        }
        while (i < half) : (i += 1) {
            x_inout[i] += rs[i];
            skip_accum[i] += rs[half + i];
        }
    }
}

test "foldWeightNorm matches analytical formula" {
    const g = [_]f32{ 2.0, 5.0 };
    const v = [_]f32{ 3.0, 4.0, 0.0, 1.0 }; // norms = 5.0 and 1.0
    var out: [4]f32 = undefined;
    foldWeightNorm(&g, &v, 2, 2, &out);
    try std.testing.expectApproxEqAbs(@as(f32, 1.2), out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.6), out[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), out[2], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), out[3], 1e-6);
}

test "conv1d reflect padding and dilation match naive reference" {
    const a = std.testing.allocator;
    const input = [_]f32{ 1, 2, 3, 4, 5 }; // [1, 5]
    const w_data = [_]f32{ 1, -1, 2 }; // [1, 3]
    var w = try WeightMatrix.fromF32(a, 1, 3, &w_data);
    defer w.deinit(a);
    const bias = [_]f32{0.5};
    var out: [5]f32 = undefined;
    try conv1d(a, &input, 1, 5, &w, &bias, 3, .{ .padding = 2, .dilation = 2, .pad_mode = .reflect }, &out, 1);
    // For t=0: reflect indices (-2, 0, 2) -> (2, 0, 2) -> values (3, 1, 3) -> 1*3 - 1*1 + 2*3 + 0.5 = 8.5
    try std.testing.expectApproxEqAbs(@as(f32, 8.5), out[0], 1e-5);
    // For t=2: indices (0, 2, 4) -> values (1, 3, 5) -> 1*1 - 1*3 + 2*5 + 0.5 = 8.5
    try std.testing.expectApproxEqAbs(@as(f32, 8.5), out[2], 1e-5);
}

test "convTranspose1d exact upsampling matches analytical values" {
    const a = std.testing.allocator;
    const input = [_]f32{ 2.0, 3.0 }; // [c_in=1, T=2]
    const w_data = [_]f32{ 1.0, 2.0, 3.0, 4.0 }; // [c_in=1, c_out=1 * k=4]
    var w = try WeightMatrix.fromF32(a, 1, 4, &w_data);
    defer w.deinit(a);
    const out_len = convTranspose1dOutLen(2, 4, 2, 1, 1, 0);
    try std.testing.expectEqual(@as(usize, 4), out_len);
    var out: [4]f32 = undefined;
    try convTranspose1d(a, &input, 1, 2, &w, null, 1, 4, 2, 1, 1, 0, &out, 1);
    // Raw unpadded (len 6): t=0 adds 2*[1,2,3,4] at 0..4; t=1 adds 3*[1,2,3,4] at 2..6
    // => [2, 4, 6+3=9, 8+6=14, 9, 12]; slice [1..5] => [4, 9, 14, 9]
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), out[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 9.0), out[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 14.0), out[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 9.0), out[3], 1e-5);
}

test "conv1d grouped, replicate padding, and padded stride-1 interior memcpy match reference" {
    const a = std.testing.allocator;
    // Depthwise grouped conv1d: c_in=2, c_out=2, groups=2, kernel=3, pad=1, replicate
    const input = [_]f32{ 1, 2, 3, 4, 10, 20, 30, 40 }; // [2, 4]
    const w_data = [_]f32{ 1, 0, -1, 0.5, 0.5, 0.0 }; // [2, 3]
    var w = try WeightMatrix.fromF32(a, 2, 3, &w_data);
    defer w.deinit(a);
    var out: [8]f32 = undefined;
    try conv1d(a, &input, 2, 4, &w, null, 3, .{ .padding = 1, .groups = 2, .pad_mode = .replicate }, &out, 1);
    // ch0 t=0: rep(-1)=1, x(0)=1, x(1)=2 => 1*1 + 0*1 - 1*2 = -1
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), out[0], 1e-5);
    // ch0 t=3: x(2)=3, x(3)=4, rep(4)=4 => 3 - 4 = -1
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), out[3], 1e-5);
    // ch1 t=0: 0.5*10 + 0.5*10 = 10
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), out[4], 1e-5);
    // ch1 t=2: 0.5*20 + 0.5*30 = 25
    try std.testing.expectApproxEqAbs(@as(f32, 25.0), out[6], 1e-5);
}

test "wavenetGatedLayer updates residual and skip accumulators" {
    const a = std.testing.allocator;
    var x = [_]f32{ 1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 1.5, -0.5 }; // [hidden=2, T=4]
    var skip: [8]f32 = @splat(0.0);
    const cond = [_]f32{ 0.1, -0.1, 0.2, -0.2 }; // [2*hidden=4] broadcast
    const in_w_data = [_]f32{ 0.2, 0.1, -0.1, 0.3, 0.1, 0.2, 0.2, -0.1, 0.3, -0.2, 0.1, 0.1, -0.1, 0.2, 0.3, 0.0, 0.1, 0.1, -0.2, 0.2, 0.2, 0.1, 0.0, -0.1 }; // [4, 2*3]
    var in_w = try WeightMatrix.fromF32(a, 4, 6, &in_w_data);
    defer in_w.deinit(a);
    const rs_w_data = [_]f32{ 0.5, -0.2, 0.1, 0.4, -0.3, 0.6, 0.2, 0.3 }; // [4, 2*1]
    var rs_w = try WeightMatrix.fromF32(a, 4, 2, &rs_w_data);
    defer rs_w.deinit(a);

    const orig_x = x;
    try wavenetGatedLayer(a, &x, &cond, true, 2, 4, &in_w, null, 3, 1, &rs_w, null, false, &skip, 1);
    var changed = false;
    var skip_nonzero = false;
    for (0..8) |i| {
        try std.testing.expect(math.isFinite(x[i]) and math.isFinite(skip[i]));
        if (@abs(x[i] - orig_x[i]) > 1e-6) changed = true;
        if (@abs(skip[i]) > 1e-6) skip_nonzero = true;
    }
    try std.testing.expect(changed and skip_nonzero);
}

/// Zero-allocation direct depthwise 1D convolution (`groups == channels`, weight `[channels, kernel]`).
/// Uses SIMD FMA across output time for stride-1 zero-padded convolutions (Conformer / ConvNeXt-1D / Vocos).
pub fn depthwiseConv1d(
    input: []const f32,
    channels: usize,
    len_in: usize,
    weight: []const f32,
    bias: ?[]const f32,
    kernel: usize,
    params: Conv1dParams,
    out: []f32,
) !void {
    if (params.stride == 0 or params.dilation == 0 or kernel == 0) return error.InvalidArgument;
    const len_out = conv1dOutLen(len_in, kernel, params);
    if (channels == 0 or len_out == 0) return;
    std.debug.assert(input.len >= channels * len_in and weight.len >= channels * kernel and out.len >= channels * len_out);

    const len_in_i: isize = @intCast(len_in);
    const pad_i: isize = @intCast(params.padding);
    const stride_i: isize = @intCast(params.stride);
    const dil_i: isize = @intCast(params.dilation);

    for (0..channels) |c| {
        const src = input[c * len_in .. (c + 1) * len_in];
        const dst = out[c * len_out .. (c + 1) * len_out];
        const w_c = weight[c * kernel .. (c + 1) * kernel];
        const b_val: f32 = if (bias) |b| b[c] else 0.0;
        @memset(dst, b_val);

        for (0..kernel) |ki| {
            const w_s = w_c[ki];
            if (w_s == 0.0) continue;
            const k_off: isize = @as(isize, @intCast(ki)) * dil_i - pad_i;
            if (params.stride == 1 and params.pad_mode == .zero) {
                const ot_start_i = @max(@as(isize, 0), -k_off);
                const ot_end_i = @min(@as(isize, @intCast(len_out)), len_in_i - k_off);
                if (ot_start_i >= ot_end_i) continue;
                const ot_start: usize = @intCast(ot_start_i);
                const ot_end: usize = @intCast(ot_end_i);
                const it_start: usize = @intCast(ot_start_i + k_off);
                const wv: Vec = @splat(w_s);
                var ot = ot_start;
                var it = it_start;
                while (ot + VecLen <= ot_end) : ({
                    ot += VecLen;
                    it += VecLen;
                }) {
                    const dv: Vec = dst[ot..][0..VecLen].*;
                    const sv: Vec = src[it..][0..VecLen].*;
                    dst[ot..][0..VecLen].* = @mulAdd(Vec, wv, sv, dv);
                }
                while (ot < ot_end) : ({
                    ot += 1;
                    it += 1;
                }) dst[ot] += w_s * src[it];
            } else {
                for (0..len_out) |ot| {
                    const idx = @as(isize, @intCast(ot)) * stride_i + k_off;
                    dst[ot] += w_s * samplePadded(src, idx, params.pad_mode);
                }
            }
        }
    }
}

/// SIMD Gated Linear Unit on channels-first `[2 * channels, time] -> [channels, time]`
/// (Conformer / WaveNet): `out[c, t] = input[c, t] * sigmoid(input[channels + c, t])`.
pub fn glu1d(input: []const f32, channels: usize, time: usize, out: []f32) void {
    const half = channels * time;
    if (half == 0) return;
    std.debug.assert(input.len >= 2 * half and out.len >= half);
    const a_part = input[0..half];
    const b_part = input[half .. 2 * half];
    const lo: Vec = @splat(-80.0);
    const hi: Vec = @splat(80.0);
    const one: Vec = @splat(1.0);
    var i: usize = 0;
    while (i + VecLen <= half) : (i += VecLen) {
        const av: Vec = a_part[i..][0..VecLen].*;
        const bv: Vec = b_part[i..][0..VecLen].*;
        const sig = one / (one + @exp(-@min(hi, @max(lo, bv))));
        out[i..][0..VecLen].* = av * sig;
    }
    while (i < half) : (i += 1) {
        const sig = 1.0 / (1.0 + @exp(-math.clamp(b_part[i], -80.0, 80.0)));
        out[i] = a_part[i] * sig;
    }
}

test "depthwiseConv1d matches grouped conv1d and glu1d matches scalar reference" {
    const a = std.testing.allocator;
    const C: usize = 4;
    const T: usize = 19;
    const K: usize = 5;
    var in: [C * T]f32 = undefined;
    var w: [C * K]f32 = undefined;
    const bias = [_]f32{ 0.1, -0.2, 0.3, -0.4 };
    for (&in, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.25;
    for (&w, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.2;

    var wm = try WeightMatrix.fromF32(a, C, K, &w);
    defer wm.deinit(a);
    var ref: [C * T]f32 = undefined;
    var dw: [C * T]f32 = undefined;
    try conv1d(a, &in, C, T, &wm, &bias, K, .{ .padding = 2, .groups = C }, &ref, 1);
    try depthwiseConv1d(&in, C, T, &w, &bias, K, .{ .padding = 2 }, &dw);
    for (ref, dw) |r, d| try std.testing.expectApproxEqAbs(r, d, 1e-5);

    // GLU1d on [2*2, 5] -> [2, 5]
    const glu_in = [_]f32{ 2, -1, 0, 4, 1, 3, -2, 5, 0, -4, 0, 0, 10, -10, 1, 0, 2, -2, 0, 0 };
    var glu_out: [10]f32 = undefined;
    glu1d(&glu_in, 2, 5, &glu_out);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), glu_out[0], 1e-5); // 2 * sig(0) = 1.0
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), glu_out[3], 1e-3); // 4 * sig(-10) ~= 0
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), glu_out[5], 1e-5); // 3 * sig(0) = 1.5
}
