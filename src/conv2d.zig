//! 2D Vision & OCR primitives (`zig-ocr`, ResNet/MobileNet/DBNet/ViT patch stems):
//! tiled im2col+SGEMM `conv2d` (supporting stride, padding, dilation, groups, and quantized
//! `WeightMatrix`), `maxPool2d`, `avgPool2d`, `globalAvgPool2d`, SIMD `batchNorm2dInplace`,
//! and bilinear feature-map resizing (`resizeBilinear2d`).
const std = @import("std");
const math = std.math;
const builtin = @import("builtin");
const gemm = @import("gemm.zig");
const tensor_mod = @import("Tensor.zig");

pub const WeightMatrix = tensor_mod.WeightMatrix;

const VecLen: usize = if (builtin.cpu.arch == .x86_64) 8 else 4;
const Vec = @Vector(VecLen, f32);

pub const Conv2dParams = struct {
    stride_h: usize = 1,
    stride_w: usize = 1,
    pad_h: usize = 0,
    pad_w: usize = 0,
    dil_h: usize = 1,
    dil_w: usize = 1,
    groups: usize = 1,
};

pub const Pool2dParams = struct {
    kh: usize,
    kw: usize,
    stride_h: usize = 0, // 0 => defaults to kh
    stride_w: usize = 0, // 0 => defaults to kw
    pad_h: usize = 0,
    pad_w: usize = 0,
    ceil_mode: bool = false,
    count_include_pad: bool = true,
};

pub const Pad2dMode = enum {
    constant,
    reflect,
    replicate,
};

pub fn conv2dOutDim(in_dim: usize, kernel: usize, stride: usize, pad: usize, dilation: usize) usize {
    if (kernel == 0 or stride == 0 or dilation == 0) return 0;
    const eff_k = dilation * (kernel - 1) + 1;
    const padded = in_dim + 2 * pad;
    if (padded < eff_k) return 0;
    return (padded - eff_k) / stride + 1;
}

pub fn convTranspose2dOutDim(in_dim: usize, kernel: usize, stride: usize, pad: usize, dilation: usize, output_padding: usize) usize {
    if (in_dim == 0 or kernel == 0 or stride == 0 or dilation == 0) return 0;
    const base = (in_dim - 1) * stride + dilation * (kernel - 1) + output_padding + 1;
    return if (base > 2 * pad) base - 2 * pad else 0;
}

pub fn pool2dOutDim(in_dim: usize, kernel: usize, stride_raw: usize, pad: usize, ceil_mode: bool) usize {
    if (kernel == 0) return 0;
    const stride = if (stride_raw == 0) kernel else stride_raw;
    const padded = in_dim + 2 * pad;
    if (padded < kernel) return if (ceil_mode and padded > 0) 1 else 0;
    const num = padded - kernel;
    if (ceil_mode) {
        var out = (num + stride - 1) / stride + 1;
        // PyTorch rule: do not include last pooling window if it starts strictly inside right padding.
        if (out > 1 and (out - 1) * stride >= in_dim + pad) out -= 1;
        return out;
    }
    return num / stride + 1;
}

/// 2D Convolution over channels-first `[c_in, h_in, w_in] -> [c_out, h_out, w_out]`.
/// Weight layout: `[c_out, (c_in / groups) * kh * kw]` (standard PyTorch `[C_out, C_in/G, KH, KW]`).
pub fn conv2d(
    allocator: std.mem.Allocator,
    input: []const f32,
    c_in: usize,
    h_in: usize,
    w_in: usize,
    weight: *const WeightMatrix,
    bias: ?[]const f32,
    kh: usize,
    kw: usize,
    params: Conv2dParams,
    out: []f32,
    n_threads: usize,
) !void {
    if (params.stride_h == 0 or params.stride_w == 0 or params.dil_h == 0 or params.dil_w == 0 or params.groups == 0 or kh == 0 or kw == 0) {
        return error.InvalidArgument;
    }
    if (c_in % params.groups != 0 or weight.rows % params.groups != 0) return error.InvalidArgument;
    const c_out = weight.rows;
    const c_in_g = c_in / params.groups;
    const c_out_g = c_out / params.groups;
    const fan_in = c_in_g * kh * kw;
    if (weight.cols != fan_in) return error.InvalidArgument;

    const h_out = conv2dOutDim(h_in, kh, params.stride_h, params.pad_h, params.dil_h);
    const w_out = conv2dOutDim(w_in, kw, params.stride_w, params.pad_w, params.dil_w);
    const spatial_out = h_out * w_out;
    if (spatial_out == 0) return;

    const spatial_in = h_in * w_in;
    std.debug.assert(input.len >= c_in * spatial_in);
    std.debug.assert(out.len >= c_out * spatial_out);

    // Tile spatial output positions so im2col scratch stays bounded (< 8 MiB).
    const max_tile: usize = @max(1, @min(spatial_out, (1024 * 1024) / @max(fan_in, 1)));
    const col_buf = try allocator.alloc(f32, max_tile * fan_in);
    defer allocator.free(col_buf);

    const w_f32_opt = weight.asF32();
    const use_dense_sgemm = (params.groups == 1 and w_f32_opt != null and weight.lora == null);

    var out_tile_buf: []f32 = &.{};
    defer if (out_tile_buf.len > 0) allocator.free(out_tile_buf);
    if (!use_dense_sgemm) {
        out_tile_buf = try allocator.alloc(f32, max_tile * c_out_g);
    }

    const pad_h_i: isize = @intCast(params.pad_h);
    const pad_w_i: isize = @intCast(params.pad_w);
    const sh_i: isize = @intCast(params.stride_h);
    const sw_i: isize = @intCast(params.stride_w);
    const dh_i: isize = @intCast(params.dil_h);
    const dw_i: isize = @intCast(params.dil_w);
    const h_in_i: isize = @intCast(h_in);
    const w_in_i: isize = @intCast(w_in);

    for (0..params.groups) |g| {
        const in_c_base = g * c_in_g;
        const out_c_base = g * c_out_g;

        var p0: usize = 0;
        while (p0 < spatial_out) : (p0 += max_tile) {
            const tile = @min(max_tile, spatial_out - p0);

            if (use_dense_sgemm) {
                // col_buf[fan_in, tile] so C[c_out, tile] = W[c_out, fan_in] @ col_buf[fan_in, tile]
                for (0..c_in_g) |ic| {
                    const ch_in = input[(in_c_base + ic) * spatial_in .. (in_c_base + ic + 1) * spatial_in];
                    for (0..kh) |ky| {
                        for (0..kw) |kx| {
                            const row_idx = (ic * kh + ky) * kw + kx;
                            const dst = col_buf[row_idx * tile .. (row_idx + 1) * tile];
                            const ky_off = @as(isize, @intCast(ky)) * dh_i - pad_h_i;
                            const kx_off = @as(isize, @intCast(kx)) * dw_i - pad_w_i;
                            for (0..tile) |dt| {
                                const pos = p0 + dt;
                                const oy = pos / w_out;
                                const ox = pos % w_out;
                                const iy = @as(isize, @intCast(oy)) * sh_i + ky_off;
                                const ix = @as(isize, @intCast(ox)) * sw_i + kx_off;
                                dst[dt] = if (iy >= 0 and iy < h_in_i and ix >= 0 and ix < w_in_i)
                                    ch_in[@as(usize, @intCast(iy)) * w_in + @as(usize, @intCast(ix))]
                                else
                                    0.0;
                            }
                        }
                    }
                }
                gemm.sgemm(
                    false,
                    false,
                    c_out,
                    tile,
                    fan_in,
                    1.0,
                    w_f32_opt.?,
                    fan_in,
                    col_buf[0 .. fan_in * tile],
                    tile,
                    0.0,
                    out[p0..],
                    spatial_out,
                );
                if (bias) |b| {
                    for (0..c_out) |oc| {
                        const bv = b[oc];
                        const bv_v: Vec = @splat(bv);
                        const dst = out[oc * spatial_out + p0 .. oc * spatial_out + p0 + tile];
                        var i: usize = 0;
                        while (i + VecLen <= tile) : (i += VecLen) {
                            dst[i..][0..VecLen].* = @as(Vec, dst[i..][0..VecLen].*) + bv_v;
                        }
                        while (i < tile) : (i += 1) dst[i] += bv;
                    }
                }
            } else {
                // Row-major patch matrix [tile, fan_in] for grouped/quantized conv2d
                for (0..tile) |dt| {
                    const pos = p0 + dt;
                    const oy = pos / w_out;
                    const ox = pos % w_out;
                    const patch = col_buf[dt * fan_in .. (dt + 1) * fan_in];
                    const y_base = @as(isize, @intCast(oy)) * sh_i - pad_h_i;
                    const x_base = @as(isize, @intCast(ox)) * sw_i - pad_w_i;
                    for (0..c_in_g) |ic| {
                        const ch_in = input[(in_c_base + ic) * spatial_in .. (in_c_base + ic + 1) * spatial_in];
                        for (0..kh) |ky| {
                            const iy = y_base + @as(isize, @intCast(ky)) * dh_i;
                            const dst_k = patch[(ic * kh + ky) * kw ..][0..kw];
                            if (iy < 0 or iy >= h_in_i) {
                                @memset(dst_k, 0.0);
                            } else {
                                const row_in = ch_in[@as(usize, @intCast(iy)) * w_in ..][0..w_in];
                                for (0..kw) |kx| {
                                    const ix = x_base + @as(isize, @intCast(kx)) * dw_i;
                                    dst_k[kx] = if (ix >= 0 and ix < w_in_i) row_in[@intCast(ix)] else 0.0;
                                }
                            }
                        }
                    }
                }
                const rb = weight.rowBytes();
                const group_w = WeightMatrix{
                    .rows = c_out_g,
                    .cols = fan_in,
                    .qtype = weight.qtype,
                    .bytes = weight.bytes[out_c_base * rb .. (out_c_base + c_out_g) * rb],
                    .owned = false,
                };
                const group_bias = if (bias) |b| b[out_c_base .. out_c_base + c_out_g] else null;
                gemm.linearForward(tile, &group_w, col_buf[0 .. tile * fan_in], group_bias, out_tile_buf[0 .. tile * c_out_g], n_threads);
                for (0..c_out_g) |oc| {
                    const dst = out[(out_c_base + oc) * spatial_out + p0 ..];
                    for (0..tile) |dt| dst[dt] = out_tile_buf[dt * c_out_g + oc];
                }
            }
        }
    }
}

/// 2D Max Pooling over `[channels, h_in, w_in] -> [channels, h_out, w_out]`.
pub fn maxPool2d(
    input: []const f32,
    channels: usize,
    h_in: usize,
    w_in: usize,
    params: Pool2dParams,
    out: []f32,
) !void {
    if (params.kh == 0 or params.kw == 0) return error.InvalidArgument;
    const sh = if (params.stride_h == 0) params.kh else params.stride_h;
    const sw = if (params.stride_w == 0) params.kw else params.stride_w;
    const h_out = pool2dOutDim(h_in, params.kh, sh, params.pad_h, params.ceil_mode);
    const w_out = pool2dOutDim(w_in, params.kw, sw, params.pad_w, params.ceil_mode);
    if (h_out == 0 or w_out == 0) return;

    const spatial_in = h_in * w_in;
    const spatial_out = h_out * w_out;
    const ph_i: isize = @intCast(params.pad_h);
    const pw_i: isize = @intCast(params.pad_w);
    const h_in_i: isize = @intCast(h_in);
    const w_in_i: isize = @intCast(w_in);

    for (0..channels) |c| {
        const src_c = input[c * spatial_in .. (c + 1) * spatial_in];
        const dst_c = out[c * spatial_out .. (c + 1) * spatial_out];
        for (0..h_out) |oy| {
            const y0 = @as(isize, @intCast(oy * sh)) - ph_i;
            const y_lo: usize = @intCast(@max(0, y0));
            const y_hi: usize = @intCast(@min(h_in_i, y0 + @as(isize, @intCast(params.kh))));
            for (0..w_out) |ox| {
                const x0 = @as(isize, @intCast(ox * sw)) - pw_i;
                const x_lo: usize = @intCast(@max(0, x0));
                const x_hi: usize = @intCast(@min(w_in_i, x0 + @as(isize, @intCast(params.kw))));
                var best: f32 = -math.inf(f32);
                for (y_lo..y_hi) |iy| {
                    const row = src_c[iy * w_in .. (iy + 1) * w_in];
                    for (x_lo..x_hi) |ix| {
                        if (row[ix] > best) best = row[ix];
                    }
                }
                dst_c[oy * w_out + ox] = best;
            }
        }
    }
}

/// 2D Average Pooling over `[channels, h_in, w_in] -> [channels, h_out, w_out]`.
pub fn avgPool2d(
    input: []const f32,
    channels: usize,
    h_in: usize,
    w_in: usize,
    params: Pool2dParams,
    out: []f32,
) !void {
    if (params.kh == 0 or params.kw == 0) return error.InvalidArgument;
    const sh = if (params.stride_h == 0) params.kh else params.stride_h;
    const sw = if (params.stride_w == 0) params.kw else params.stride_w;
    const h_out = pool2dOutDim(h_in, params.kh, sh, params.pad_h, params.ceil_mode);
    const w_out = pool2dOutDim(w_in, params.kw, sw, params.pad_w, params.ceil_mode);
    if (h_out == 0 or w_out == 0) return;

    const spatial_in = h_in * w_in;
    const spatial_out = h_out * w_out;
    const ph_i: isize = @intCast(params.pad_h);
    const pw_i: isize = @intCast(params.pad_w);
    const h_in_i: isize = @intCast(h_in);
    const w_in_i: isize = @intCast(w_in);
    const full_area: f32 = @floatFromInt(params.kh * params.kw);

    for (0..channels) |c| {
        const src_c = input[c * spatial_in .. (c + 1) * spatial_in];
        const dst_c = out[c * spatial_out .. (c + 1) * spatial_out];
        for (0..h_out) |oy| {
            const y0 = @as(isize, @intCast(oy * sh)) - ph_i;
            const y_lo: usize = @intCast(@max(0, y0));
            const y_hi: usize = @intCast(@min(h_in_i, y0 + @as(isize, @intCast(params.kh))));
            for (0..w_out) |ox| {
                const x0 = @as(isize, @intCast(ox * sw)) - pw_i;
                const x_lo: usize = @intCast(@max(0, x0));
                const x_hi: usize = @intCast(@min(w_in_i, x0 + @as(isize, @intCast(params.kw))));
                var sum: f32 = 0.0;
                for (y_lo..y_hi) |iy| {
                    const row = src_c[iy * w_in .. (iy + 1) * w_in];
                    for (x_lo..x_hi) |ix| sum += row[ix];
                }
                const denom: f32 = if (params.count_include_pad)
                    full_area
                else
                    @floatFromInt(@max(1, (y_hi - y_lo) * (x_hi - x_lo)));
                dst_c[oy * w_out + ox] = sum / denom;
            }
        }
    }
}

/// Global 2D Average Pooling: `[channels, h, w] -> [channels]` (SIMD-vectorized).
pub fn globalAvgPool2d(input: []const f32, channels: usize, h: usize, w: usize, out: []f32) void {
    const spatial = h * w;
    if (spatial == 0) {
        @memset(out[0..channels], 0.0);
        return;
    }
    const inv_s: f64 = 1.0 / @as(f64, @floatFromInt(spatial));
    for (0..channels) |c| {
        const plane = input[c * spatial .. (c + 1) * spatial];
        var acc: @Vector(4, f64) = @splat(0.0);
        var i: usize = 0;
        while (i + 4 <= spatial) : (i += 4) {
            const fv: @Vector(4, f32) = plane[i..][0..4].*;
            acc += @as(@Vector(4, f64), fv);
        }
        var sum: f64 = @reduce(.Add, acc);
        while (i < spatial) : (i += 1) sum += plane[i];
        out[c] = @floatCast(sum * inv_s);
    }
}

/// Inference-mode SIMD BatchNorm2d in-place over `[channels, h, w]`:
///   `y[c, y, x] = gamma[c] * (x[c, y, x] - mean[c]) / sqrt(var[c] + eps) + beta[c]`.
pub fn batchNorm2dInplace(
    x: []f32,
    channels: usize,
    spatial: usize,
    running_mean: []const f32,
    running_var: []const f32,
    gamma: ?[]const f32,
    beta: ?[]const f32,
    eps: f32,
) void {
    if (spatial == 0) return;
    for (0..channels) |c| {
        const g: f32 = if (gamma) |gg| gg[c] else 1.0;
        const b: f32 = if (beta) |bb| bb[c] else 0.0;
        const inv_std: f32 = @floatCast(1.0 / @sqrt(@as(f64, running_var[c]) + @as(f64, eps)));
        const scale = g * inv_std;
        const shift = b - running_mean[c] * scale;
        const sv: Vec = @splat(scale);
        const bv: Vec = @splat(shift);
        const plane = x[c * spatial .. (c + 1) * spatial];
        var i: usize = 0;
        while (i + VecLen <= spatial) : (i += VecLen) {
            const xv: Vec = plane[i..][0..VecLen].*;
            plane[i..][0..VecLen].* = @mulAdd(Vec, xv, sv, bv);
        }
        while (i < spatial) : (i += 1) plane[i] = plane[i] * scale + shift;
    }
}

/// Bilinear 2D resize over `[channels, h_in, w_in] -> [channels, h_out, w_out]`
/// matching `torch.nn.functional.interpolate(..., mode="bilinear", align_corners=...)`.
pub fn resizeBilinear2d(
    input: []const f32,
    channels: usize,
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    align_corners: bool,
    out: []f32,
) !void {
    if (h_in == 0 or w_in == 0 or h_out == 0 or w_out == 0) return error.InvalidArgument;
    const spatial_in = h_in * w_in;
    const spatial_out = h_out * w_out;

    const scale_y: f64 = if (align_corners and h_out > 1)
        @as(f64, @floatFromInt(h_in - 1)) / @as(f64, @floatFromInt(h_out - 1))
    else
        @as(f64, @floatFromInt(h_in)) / @as(f64, @floatFromInt(h_out));
    const scale_x: f64 = if (align_corners and w_out > 1)
        @as(f64, @floatFromInt(w_in - 1)) / @as(f64, @floatFromInt(w_out - 1))
    else
        @as(f64, @floatFromInt(w_in)) / @as(f64, @floatFromInt(w_out));

    for (0..h_out) |oy| {
        const sy_raw = if (align_corners)
            @as(f64, @floatFromInt(oy)) * scale_y
        else
            (@as(f64, @floatFromInt(oy)) + 0.5) * scale_y - 0.5;
        const sy = math.clamp(sy_raw, 0.0, @as(f64, @floatFromInt(h_in - 1)));
        const y0: usize = @intFromFloat(@floor(sy));
        const y1: usize = @min(y0 + 1, h_in - 1);
        const wy: f32 = @floatCast(sy - @as(f64, @floatFromInt(y0)));
        const wy0: f32 = 1.0 - wy;

        for (0..w_out) |ox| {
            const sx_raw = if (align_corners)
                @as(f64, @floatFromInt(ox)) * scale_x
            else
                (@as(f64, @floatFromInt(ox)) + 0.5) * scale_x - 0.5;
            const sx = math.clamp(sx_raw, 0.0, @as(f64, @floatFromInt(w_in - 1)));
            const x0: usize = @intFromFloat(@floor(sx));
            const x1: usize = @min(x0 + 1, w_in - 1);
            const wx: f32 = @floatCast(sx - @as(f64, @floatFromInt(x0)));
            const wx0: f32 = 1.0 - wx;

            const w00 = wy0 * wx0;
            const w01 = wy0 * wx;
            const w10 = wy * wx0;
            const w11 = wy * wx;
            const idx00 = y0 * w_in + x0;
            const idx01 = y0 * w_in + x1;
            const idx10 = y1 * w_in + x0;
            const idx11 = y1 * w_in + x1;
            const dst_idx = oy * w_out + ox;

            for (0..channels) |c| {
                const src_c = input[c * spatial_in .. (c + 1) * spatial_in];
                out[c * spatial_out + dst_idx] = w00 * src_c[idx00] + w01 * src_c[idx01] + w10 * src_c[idx10] + w11 * src_c[idx11];
            }
        }
    }
}

/// 2D Transposed Convolution (`nn.ConvTranspose2d`, e.g. DBNet OCR / U-Net / VAE upsampling).
/// Weight layout (PyTorch standard): `[c_in, c_out * kh * kw]`.
pub fn convTranspose2d(
    allocator: std.mem.Allocator,
    input: []const f32,
    c_in: usize,
    h_in: usize,
    w_in: usize,
    weight: *const WeightMatrix,
    bias: ?[]const f32,
    c_out: usize,
    kh: usize,
    kw: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    dil_h: usize,
    dil_w: usize,
    out_pad_h: usize,
    out_pad_w: usize,
    out: []f32,
) !void {
    if (stride_h == 0 or stride_w == 0 or dil_h == 0 or dil_w == 0 or kh == 0 or kw == 0 or c_out == 0) return error.InvalidArgument;
    const h_out = convTranspose2dOutDim(h_in, kh, stride_h, pad_h, dil_h, out_pad_h);
    const w_out = convTranspose2dOutDim(w_in, kw, stride_w, pad_w, dil_w, out_pad_w);
    const spatial_out = h_out * w_out;
    const spatial_in = h_in * w_in;
    if (spatial_out == 0 or spatial_in == 0) return;
    const ck = c_out * kh * kw;
    if (weight.rows != c_in or weight.cols != ck) return error.InvalidArgument;

    for (0..c_out) |oc| {
        const init_v: f32 = if (bias) |b| b[oc] else 0.0;
        @memset(out[oc * spatial_out .. (oc + 1) * spatial_out], init_v);
    }

    const owned_w: ?[]f32 = if (weight.asF32() == null) try weight.toF32Alloc(allocator) else null;
    defer if (owned_w) |wf| allocator.free(wf);
    const w_f32 = weight.asF32() orelse owned_w.?;

    const max_tile: usize = @max(1, @min(spatial_in, (1024 * 1024) / @max(ck, 1)));
    const col_buf = try allocator.alloc(f32, ck * max_tile);
    defer allocator.free(col_buf);

    const ph_i: isize = @intCast(pad_h);
    const pw_i: isize = @intCast(pad_w);
    const sh_i: isize = @intCast(stride_h);
    const sw_i: isize = @intCast(stride_w);
    const dh_i: isize = @intCast(dil_h);
    const dw_i: isize = @intCast(dil_w);
    const h_out_i: isize = @intCast(h_out);
    const w_out_i: isize = @intCast(w_out);

    var p0: usize = 0;
    while (p0 < spatial_in) : (p0 += max_tile) {
        const tile = @min(max_tile, spatial_in - p0);
        gemm.sgemm(true, false, ck, tile, c_in, 1.0, w_f32, ck, input[p0..], spatial_in, 0.0, col_buf[0 .. ck * tile], tile);

        for (0..c_out) |oc| {
            const dst_c = out[oc * spatial_out .. (oc + 1) * spatial_out];
            for (0..kh) |ky| {
                const ky_off = @as(isize, @intCast(ky)) * dh_i - ph_i;
                for (0..kw) |kx| {
                    const kx_off = @as(isize, @intCast(kx)) * dw_i - pw_i;
                    const row = col_buf[((oc * kh + ky) * kw + kx) * tile ..][0..tile];
                    for (0..tile) |dt| {
                        const pos = p0 + dt;
                        const iy = pos / w_in;
                        const ix = pos % w_in;
                        const oy = @as(isize, @intCast(iy)) * sh_i + ky_off;
                        const ox = @as(isize, @intCast(ix)) * sw_i + kx_off;
                        if (oy >= 0 and oy < h_out_i and ox >= 0 and ox < w_out_i) {
                            dst_c[@as(usize, @intCast(oy)) * w_out + @as(usize, @intCast(ox))] += row[dt];
                        }
                    }
                }
            }
        }
    }
}

/// Channels-first 2D LayerNorm (ConvNeXt / Swin / OCR backbones): normalizes across `channels`
/// independently at every spatial position `(y, x)` in `[channels, h, w]`.
pub fn layerNorm2dInplace(
    x: []f32,
    channels: usize,
    spatial: usize,
    gamma: ?[]const f32,
    beta: ?[]const f32,
    eps: f32,
) void {
    if (channels == 0 or spatial == 0) return;
    const inv_c: f64 = 1.0 / @as(f64, @floatFromInt(channels));
    for (0..spatial) |p| {
        var sum: f64 = 0.0;
        for (0..channels) |c| sum += x[c * spatial + p];
        const mean = sum * inv_c;
        var sq: f64 = 0.0;
        for (0..channels) |c| {
            const d = @as(f64, x[c * spatial + p]) - mean;
            sq += d * d;
        }
        const inv_std: f32 = @floatCast(1.0 / @sqrt(sq * inv_c + @as(f64, eps)));
        const mean_f: f32 = @floatCast(mean);
        for (0..channels) |c| {
            const g: f32 = if (gamma) |gg| gg[c] else 1.0;
            const b: f32 = if (beta) |bb| bb[c] else 0.0;
            x[c * spatial + p] = (x[c * spatial + p] - mean_f) * inv_std * g + b;
        }
    }
}

inline fn reflectCoord(idx_in: isize, n: isize) usize {
    if (n <= 1) return 0;
    var i = idx_in;
    while (i < 0 or i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * (n - 1) - i;
    }
    return @intCast(i);
}

/// Pad a channels-first 2D feature map `[channels, h_in, w_in]` -> `[channels, h_in + pt + pb, w_in + pl + pr]`.
pub fn pad2d(
    input: []const f32,
    channels: usize,
    h_in: usize,
    w_in: usize,
    pad_top: usize,
    pad_bottom: usize,
    pad_left: usize,
    pad_right: usize,
    mode: Pad2dMode,
    constant_val: f32,
    out: []f32,
) void {
    const h_out = h_in + pad_top + pad_bottom;
    const w_out = w_in + pad_left + pad_right;
    if (h_out == 0 or w_out == 0 or channels == 0) return;
    const spatial_in = h_in * w_in;
    const spatial_out = h_out * w_out;
    const h_in_i: isize = @intCast(h_in);
    const w_in_i: isize = @intCast(w_in);
    const pt_i: isize = @intCast(pad_top);
    const pl_i: isize = @intCast(pad_left);

    for (0..channels) |c| {
        const src_c = input[c * spatial_in .. (c + 1) * spatial_in];
        const dst_c = out[c * spatial_out .. (c + 1) * spatial_out];
        for (0..h_out) |oy| {
            const iy_s = @as(isize, @intCast(oy)) - pt_i;
            const dst_row = dst_c[oy * w_out .. (oy + 1) * w_out];
            if (mode == .constant and (iy_s < 0 or iy_s >= h_in_i)) {
                @memset(dst_row, constant_val);
                continue;
            }
            const iy: usize = switch (mode) {
                .constant => @intCast(iy_s),
                .replicate => @intCast(math.clamp(iy_s, 0, h_in_i - 1)),
                .reflect => reflectCoord(iy_s, h_in_i),
            };
            const src_row = src_c[iy * w_in .. (iy + 1) * w_in];
            if (pad_left + w_in <= w_out) {
                @memcpy(dst_row[pad_left .. pad_left + w_in], src_row);
            }
            for (0..pad_left) |ox| {
                const ix_s = @as(isize, @intCast(ox)) - pl_i;
                dst_row[ox] = switch (mode) {
                    .constant => constant_val,
                    .replicate => src_row[0],
                    .reflect => src_row[reflectCoord(ix_s, w_in_i)],
                };
            }
            for (pad_left + w_in..w_out) |ox| {
                const ix_s = @as(isize, @intCast(ox)) - pl_i;
                dst_row[ox] = switch (mode) {
                    .constant => constant_val,
                    .replicate => src_row[w_in - 1],
                    .reflect => src_row[reflectCoord(ix_s, w_in_i)],
                };
            }
        }
    }
}

/// Zero-allocation direct depthwise 2D convolution (`groups == channels`, weight `[channels, kh * kw]`).
/// Uses SIMD FMA across output width when `stride_w == 1 and dil_w == 1` (MobileNet / ConvNeXt / PP-OCR).
pub fn depthwiseConv2d(
    input: []const f32,
    channels: usize,
    h_in: usize,
    w_in: usize,
    weight: []const f32,
    bias: ?[]const f32,
    kh: usize,
    kw: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
    dil_h: usize,
    dil_w: usize,
    out: []f32,
) !void {
    if (stride_h == 0 or stride_w == 0 or dil_h == 0 or dil_w == 0 or kh == 0 or kw == 0) return error.InvalidArgument;
    const h_out = conv2dOutDim(h_in, kh, stride_h, pad_h, dil_h);
    const w_out = conv2dOutDim(w_in, kw, stride_w, pad_w, dil_w);
    if (channels == 0 or h_out == 0 or w_out == 0) return;
    const k_area = kh * kw;
    std.debug.assert(input.len >= channels * h_in * w_in and weight.len >= channels * k_area and out.len >= channels * h_out * w_out);

    const h_in_i: isize = @intCast(h_in);
    const w_in_i: isize = @intCast(w_in);
    const pad_h_i: isize = @intCast(pad_h);
    const pad_w_i: isize = @intCast(pad_w);
    const stride_h_i: isize = @intCast(stride_h);
    const stride_w_i: isize = @intCast(stride_w);
    const dil_h_i: isize = @intCast(dil_h);
    const dil_w_i: isize = @intCast(dil_w);

    for (0..channels) |c| {
        const src_c = input[c * h_in * w_in .. (c + 1) * h_in * w_in];
        const dst_c = out[c * h_out * w_out .. (c + 1) * h_out * w_out];
        const w_c = weight[c * k_area .. (c + 1) * k_area];
        const b_val: f32 = if (bias) |b| b[c] else 0.0;
        @memset(dst_c, b_val);

        for (0..h_out) |oy| {
            const dst_row = dst_c[oy * w_out .. (oy + 1) * w_out];
            const iy_base = @as(isize, @intCast(oy)) * stride_h_i - pad_h_i;
            for (0..kh) |ky| {
                const iy = iy_base + @as(isize, @intCast(ky)) * dil_h_i;
                if (iy < 0 or iy >= h_in_i) continue;
                const src_row = src_c[@as(usize, @intCast(iy)) * w_in ..][0..w_in];
                for (0..kw) |kx| {
                    const wv_scalar = w_c[ky * kw + kx];
                    if (wv_scalar == 0.0) continue;
                    const ix_off = @as(isize, @intCast(kx)) * dil_w_i - pad_w_i;
                    if (stride_w == 1) {
                        const ox_start_i = @max(@as(isize, 0), -ix_off);
                        const ox_end_i = @min(@as(isize, @intCast(w_out)), w_in_i - ix_off);
                        if (ox_start_i >= ox_end_i) continue;
                        const ox_start: usize = @intCast(ox_start_i);
                        const ox_end: usize = @intCast(ox_end_i);
                        const ix_start: usize = @intCast(ox_start_i + ix_off);
                        const wv: Vec = @splat(wv_scalar);
                        var ox = ox_start;
                        var ix = ix_start;
                        while (ox + VecLen <= ox_end) : ({
                            ox += VecLen;
                            ix += VecLen;
                        }) {
                            const dv: Vec = dst_row[ox..][0..VecLen].*;
                            const sv: Vec = src_row[ix..][0..VecLen].*;
                            dst_row[ox..][0..VecLen].* = @mulAdd(Vec, wv, sv, dv);
                        }
                        while (ox < ox_end) : ({
                            ox += 1;
                            ix += 1;
                        }) dst_row[ox] += wv_scalar * src_row[ix];
                    } else {
                        for (0..w_out) |ox| {
                            const ix = @as(isize, @intCast(ox)) * stride_w_i + ix_off;
                            if (ix >= 0 and ix < w_in_i) dst_row[ox] += wv_scalar * src_row[@intCast(ix)];
                        }
                    }
                }
            }
        }
    }
}

/// 2D Nearest-neighbor upsampling `[C, H_in, W_in] -> [C, H_out, W_out]`.
pub fn upsampleNearest2d(
    input: []const f32,
    channels: usize,
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    out: []f32,
) !void {
    if (h_in == 0 or w_in == 0 or h_out == 0 or w_out == 0) return error.InvalidArgument;
    std.debug.assert(input.len >= channels * h_in * w_in and out.len >= channels * h_out * w_out);
    for (0..channels) |c| {
        const src_c = input[c * h_in * w_in .. (c + 1) * h_in * w_in];
        const dst_c = out[c * h_out * w_out .. (c + 1) * h_out * w_out];
        for (0..h_out) |oy| {
            const iy = (oy * h_in) / h_out;
            const src_row = src_c[iy * w_in .. (iy + 1) * w_in];
            const dst_row = dst_c[oy * w_out .. (oy + 1) * w_out];
            for (0..w_out) |ox| {
                dst_row[ox] = src_row[(ox * w_in) / w_out];
            }
        }
    }
}

/// Sub-pixel convolution (`torch.nn.functional.pixel_shuffle`):
/// `[c_out * r^2, h_in, w_in] -> [c_out, h_in * r, w_in * r]`.
pub fn pixelShuffle2d(
    input: []const f32,
    c_out: usize,
    h_in: usize,
    w_in: usize,
    upscale_factor: usize,
    out: []f32,
) !void {
    if (upscale_factor == 0 or c_out == 0 or h_in == 0 or w_in == 0) return error.InvalidArgument;
    const r = upscale_factor;
    const r2 = try std.math.mul(usize, r, r);
    const h_out = try std.math.mul(usize, h_in, r);
    const w_out = try std.math.mul(usize, w_in, r);
    std.debug.assert(input.len >= c_out * r2 * h_in * w_in and out.len >= c_out * h_out * w_out);

    for (0..c_out) |oc| {
        const dst_c = out[oc * h_out * w_out .. (oc + 1) * h_out * w_out];
        for (0..r) |ry| {
            for (0..r) |rx| {
                const ic = oc * r2 + ry * r + rx;
                const src_c = input[ic * h_in * w_in .. (ic + 1) * h_in * w_in];
                for (0..h_in) |iy| {
                    const oy = iy * r + ry;
                    for (0..w_in) |ix| {
                        dst_c[oy * w_out + ix * r + rx] = src_c[iy * w_in + ix];
                    }
                }
            }
        }
    }
}

/// Adaptive 2D average pooling `[C, H_in, W_in] -> [C, H_out, W_out]` (matches PyTorch exact bin bounds).
pub fn adaptiveAvgPool2d(
    input: []const f32,
    channels: usize,
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    out: []f32,
) !void {
    if (h_in == 0 or w_in == 0 or h_out == 0 or w_out == 0) return error.InvalidArgument;
    std.debug.assert(input.len >= channels * h_in * w_in and out.len >= channels * h_out * w_out);
    for (0..channels) |c| {
        const src_c = input[c * h_in * w_in .. (c + 1) * h_in * w_in];
        const dst_c = out[c * h_out * w_out .. (c + 1) * h_out * w_out];
        for (0..h_out) |oy| {
            const y0 = (oy * h_in) / h_out;
            const y1 = ((oy + 1) * h_in + h_out - 1) / h_out;
            for (0..w_out) |ox| {
                const x0 = (ox * w_in) / w_out;
                const x1 = ((ox + 1) * w_in + w_out - 1) / w_out;
                var sum: f64 = 0.0;
                for (y0..y1) |iy| {
                    for (x0..x1) |ix| sum += src_c[iy * w_in + ix];
                }
                const count: f64 = @floatFromInt((y1 - y0) * (x1 - x0));
                dst_c[oy * w_out + ox] = @floatCast(sum / count);
            }
        }
    }
}

/// In-place 2D GroupNorm over channels-first `[channels, spatial]`.
/// `channels` must be divisible by `num_groups`. Optional `gamma` and `beta` have length `channels`.
pub fn groupNorm2dInplace(
    x: []f32,
    channels: usize,
    spatial: usize,
    num_groups: usize,
    gamma: ?[]const f32,
    beta: ?[]const f32,
    eps: f32,
) !void {
    if (num_groups == 0 or channels == 0 or spatial == 0 or channels % num_groups != 0) {
        return error.InvalidArgument;
    }
    const total = try std.math.mul(usize, channels, spatial);
    if (x.len < total) return error.InvalidArgument;
    if (gamma) |g| if (g.len < channels) return error.InvalidArgument;
    if (beta) |b| if (b.len < channels) return error.InvalidArgument;

    const c_per_g = channels / num_groups;
    const group_elems = c_per_g * spatial;
    const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(group_elems));

    for (0..num_groups) |g_idx| {
        const c_start = g_idx * c_per_g;
        const slice = x[c_start * spatial .. (c_start + c_per_g) * spatial];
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

        for (0..c_per_g) |lc| {
            const c = c_start + lc;
            const g_val: f32 = if (gamma) |gv| gv[c] else 1.0;
            const b_val: f32 = if (beta) |bv| bv[c] else 0.0;
            const scale = g_val * inv_std;
            const shift = b_val - mean_f * scale;
            const ch = x[c * spatial .. (c + 1) * spatial];
            for (ch) |*v| v.* = v.* * scale + shift;
        }
    }
}

inline fn bicubicWeight(dist: f32) f32 {
    const a: f32 = -0.75; // PyTorch bicubic coefficient
    const x = @abs(dist);
    if (x <= 1.0) {
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    } else if (x < 2.0) {
        return (((a * x) - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    }
    return 0.0;
}

/// Bicubic 2D feature-map resizing `[C, H_in, W_in] -> [C, H_out, W_out]` (matches PyTorch
/// `F.interpolate(..., mode='bicubic')`, used for ViT/DINOv2 2D positional embeddings).
pub fn resizeBicubic2d(
    input: []const f32,
    channels: usize,
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    align_corners: bool,
    out: []f32,
) !void {
    if (h_in == 0 or w_in == 0 or h_out == 0 or w_out == 0) return error.InvalidArgument;
    const in_sp = try std.math.mul(usize, h_in, w_in);
    const out_sp = try std.math.mul(usize, h_out, w_out);
    if (input.len < channels * in_sp or out.len < channels * out_sp) return error.InvalidArgument;

    const scale_y: f32 = if (align_corners)
        (if (h_out > 1) @as(f32, @floatFromInt(h_in - 1)) / @as(f32, @floatFromInt(h_out - 1)) else 0.0)
    else
        @as(f32, @floatFromInt(h_in)) / @as(f32, @floatFromInt(h_out));
    const scale_x: f32 = if (align_corners)
        (if (w_out > 1) @as(f32, @floatFromInt(w_in - 1)) / @as(f32, @floatFromInt(w_out - 1)) else 0.0)
    else
        @as(f32, @floatFromInt(w_in)) / @as(f32, @floatFromInt(w_out));

    const hi_i: isize = @intCast(h_in);
    const wi_i: isize = @intCast(w_in);

    for (0..channels) |c| {
        const src_c = input[c * in_sp .. (c + 1) * in_sp];
        const dst_c = out[c * out_sp .. (c + 1) * out_sp];
        for (0..h_out) |oy| {
            const fy: f32 = if (align_corners)
                @as(f32, @floatFromInt(oy)) * scale_y
            else
                (@as(f32, @floatFromInt(oy)) + 0.5) * scale_y - 0.5;
            const iy0: isize = @intFromFloat(@floor(fy));
            var wy: [4]f32 = undefined;
            var y_idx: [4]usize = undefined;
            var wy_sum: f32 = 0.0;
            for (0..4) |k| {
                const off: isize = @as(isize, @intCast(k)) - 1;
                const wv = bicubicWeight(fy - @as(f32, @floatFromInt(iy0 + off)));
                wy[k] = wv;
                wy_sum += wv;
                const clamped = std.math.clamp(iy0 + off, 0, hi_i - 1);
                y_idx[k] = @intCast(clamped);
            }
            if (@abs(wy_sum) > 1e-12) {
                for (&wy) |*w| w.* /= wy_sum;
            }

            for (0..w_out) |ox| {
                const fx: f32 = if (align_corners)
                    @as(f32, @floatFromInt(ox)) * scale_x
                else
                    (@as(f32, @floatFromInt(ox)) + 0.5) * scale_x - 0.5;
                const ix0: isize = @intFromFloat(@floor(fx));
                var wx: [4]f32 = undefined;
                var x_idx: [4]usize = undefined;
                var wx_sum: f32 = 0.0;
                for (0..4) |k| {
                    const off: isize = @as(isize, @intCast(k)) - 1;
                    const wv = bicubicWeight(fx - @as(f32, @floatFromInt(ix0 + off)));
                    wx[k] = wv;
                    wx_sum += wv;
                    const clamped = std.math.clamp(ix0 + off, 0, wi_i - 1);
                    x_idx[k] = @intCast(clamped);
                }
                if (@abs(wx_sum) > 1e-12) {
                    for (&wx) |*w| w.* /= wx_sum;
                }

                var acc: f32 = 0.0;
                for (0..4) |ky| {
                    const row = src_c[y_idx[ky] * w_in .. (y_idx[ky] + 1) * w_in];
                    var row_val: f32 = 0.0;
                    for (0..4) |kx| {
                        row_val += wx[kx] * row[x_idx[kx]];
                    }
                    acc += wy[ky] * row_val;
                }
                dst_c[oy * w_out + ox] = acc;
            }
        }
    }
}

/// Analytical backward pass of `globalAvgPool2d`: distributes `grad_out[c] / (h * w)` to `grad_in[c, :, :]`.
/// Accumulates into `grad_in`.
pub fn globalAvgPool2dBackward(
    grad_out: []const f32,
    channels: usize,
    h: usize,
    w: usize,
    grad_in: []f32,
) !void {
    if (h == 0 or w == 0) return error.InvalidArgument;
    const sp = try std.math.mul(usize, h, w);
    if (grad_out.len < channels or grad_in.len < channels * sp) return error.InvalidArgument;
    const inv_sp: f32 = 1.0 / @as(f32, @floatFromInt(sp));
    for (0..channels) |c| {
        const g = grad_out[c] * inv_sp;
        const dst = grad_in[c * sp .. (c + 1) * sp];
        for (dst) |*v| v.* += g;
    }
}

/// Analytical backward pass of a dense linear projection `Y[B, O] = X[B, I] @ W[O, I]^T + b[O]`.
/// Accumulates into any non-null gradient buffers (`grad_input`, `grad_weight`, `grad_bias`).
pub fn linearBackward(
    input: []const f32,
    weight: []const f32,
    grad_out: []const f32,
    batch: usize,
    in_features: usize,
    out_features: usize,
    grad_input: ?[]f32,
    grad_weight: ?[]f32,
    grad_bias: ?[]f32,
) !void {
    if (batch == 0 or in_features == 0 or out_features == 0) return;
    if (input.len < batch * in_features or weight.len < out_features * in_features or grad_out.len < batch * out_features) {
        return error.InvalidArgument;
    }
    if (grad_bias) |gb| {
        if (gb.len < out_features) return error.InvalidArgument;
        for (0..batch) |b| {
            const go_row = grad_out[b * out_features .. (b + 1) * out_features];
            for (0..out_features) |o| gb[o] += go_row[o];
        }
    }
    if (grad_weight) |gw| {
        if (gw.len < out_features * in_features) return error.InvalidArgument;
        // dW[O, I] += grad_out^T[O, B] @ X[B, I]
        gemm.sgemm(true, false, out_features, in_features, batch, 1.0, grad_out, out_features, input, in_features, 1.0, gw, in_features);
    }
    if (grad_input) |gx| {
        if (gx.len < batch * in_features) return error.InvalidArgument;
        // dX[B, I] += grad_out[B, O] @ W[O, I]
        gemm.sgemm(false, false, batch, in_features, out_features, 1.0, grad_out, out_features, weight, in_features, 1.0, gx, in_features);
    }
}

/// Analytical backward pass of pointwise 1x1 convolution `Y[C_out, S] = W[C_out, C_in] @ X[C_in, S] + b[C_out]`.
/// Accumulates into any non-null gradient buffers.
pub fn conv1x1Backward(
    input: []const f32,
    weight: []const f32,
    grad_out: []const f32,
    c_in: usize,
    c_out: usize,
    spatial: usize,
    grad_input: ?[]f32,
    grad_weight: ?[]f32,
    grad_bias: ?[]f32,
) !void {
    if (c_in == 0 or c_out == 0 or spatial == 0) return;
    if (input.len < c_in * spatial or weight.len < c_out * c_in or grad_out.len < c_out * spatial) {
        return error.InvalidArgument;
    }
    if (grad_bias) |gb| {
        if (gb.len < c_out) return error.InvalidArgument;
        for (0..c_out) |oc| {
            var sum: f64 = 0.0;
            for (grad_out[oc * spatial .. (oc + 1) * spatial]) |v| sum += v;
            gb[oc] += @floatCast(sum);
        }
    }
    if (grad_weight) |gw| {
        if (gw.len < c_out * c_in) return error.InvalidArgument;
        // dW[C_out, C_in] += grad_out[C_out, S] @ X^T[S, C_in]
        gemm.sgemm(false, true, c_out, c_in, spatial, 1.0, grad_out, spatial, input, spatial, 1.0, gw, c_in);
    }
    if (grad_input) |gx| {
        if (gx.len < c_in * spatial) return error.InvalidArgument;
        // dX[C_in, S] += W^T[C_in, C_out] @ grad_out[C_out, S]
        gemm.sgemm(true, false, c_in, spatial, c_out, 1.0, weight, c_in, grad_out, spatial, 1.0, gx, spatial);
    }
}

/// Analytical backward pass of channel-first `layerNorm2dInplace` over `[channels, spatial]`.
/// `input` is the pre-norm tensor; accumulates into `grad_input` and optional `grad_gamma` / `grad_beta`.
pub fn layerNorm2dBackward(
    input: []const f32,
    grad_out: []const f32,
    gamma: ?[]const f32,
    channels: usize,
    spatial: usize,
    eps: f32,
    grad_input: []f32,
    grad_gamma: ?[]f32,
    grad_beta: ?[]f32,
) !void {
    if (channels == 0 or spatial == 0) return error.InvalidArgument;
    const total = try std.math.mul(usize, channels, spatial);
    if (input.len < total or grad_out.len < total or grad_input.len < total) return error.InvalidArgument;
    if (gamma) |g| if (g.len < channels) return error.InvalidArgument;
    if (grad_gamma) |gg| if (gg.len < channels) return error.InvalidArgument;
    if (grad_beta) |gb| if (gb.len < channels) return error.InvalidArgument;

    const inv_c: f64 = 1.0 / @as(f64, @floatFromInt(channels));
    for (0..spatial) |p| {
        var sum: f64 = 0.0;
        for (0..channels) |c| sum += input[c * spatial + p];
        const mean = sum * inv_c;
        var var_sum: f64 = 0.0;
        for (0..channels) |c| {
            const d = @as(f64, input[c * spatial + p]) - mean;
            var_sum += d * d;
        }
        const inv_std = 1.0 / @sqrt(var_sum * inv_c + @as(f64, eps));

        var sum_dy: f64 = 0.0;
        var sum_dy_xhat: f64 = 0.0;
        for (0..channels) |c| {
            const idx = c * spatial + p;
            const x_hat = (@as(f64, input[idx]) - mean) * inv_std;
            const go: f64 = grad_out[idx];
            const g: f64 = if (gamma) |gv| gv[c] else 1.0;
            const dy = go * g;
            if (grad_gamma) |gg| gg[c] += @floatCast(go * x_hat);
            if (grad_beta) |gb| gb[c] += @floatCast(go);
            sum_dy += dy;
            sum_dy_xhat += dy * x_hat;
        }
        for (0..channels) |c| {
            const idx = c * spatial + p;
            const x_hat = (@as(f64, input[idx]) - mean) * inv_std;
            const go: f64 = grad_out[idx];
            const g: f64 = if (gamma) |gv| gv[c] else 1.0;
            const dy = go * g;
            const dx = inv_std * (dy - (sum_dy + x_hat * sum_dy_xhat) * inv_c);
            grad_input[idx] += @floatCast(dx);
        }
    }
}

/// Forward + backward helpers for attention-weighted multi-view pooling:
/// Given `views[V, D]` and attention logits `logits[V]`, computes `weights = softmax(logits)`
/// and `pooled[D] = sum_v weights[v] * views[v, :]`.
pub fn attentionPoolViewsBackward(
    views: []const f32,
    weights: []const f32,
    grad_pooled: []const f32,
    num_views: usize,
    dim: usize,
    grad_views: ?[]f32,
    grad_logits: ?[]f32,
) !void {
    if (num_views == 0 or dim == 0) return error.InvalidArgument;
    if (views.len < num_views * dim or weights.len < num_views or grad_pooled.len < dim) return error.InvalidArgument;

    if (grad_views) |gv| {
        if (gv.len < num_views * dim) return error.InvalidArgument;
        for (0..num_views) |v| {
            const w = weights[v];
            const dst = gv[v * dim .. (v + 1) * dim];
            for (0..dim) |d| dst[d] += w * grad_pooled[d];
        }
    }
    if (grad_logits) |gl| {
        if (gl.len < num_views) return error.InvalidArgument;
        // dL/dw_v = dot(grad_pooled, views[v]); dL/dlogit_v = w_v * (dL/dw_v - sum_j w_j * dL/dw_j)
        var weighted_dot_sum: f64 = 0.0;
        for (0..num_views) |v| {
            var dot_v: f64 = 0.0;
            const row = views[v * dim .. (v + 1) * dim];
            for (0..dim) |d| dot_v += @as(f64, grad_pooled[d]) * @as(f64, row[d]);
            weighted_dot_sum += @as(f64, weights[v]) * dot_v;
        }
        for (0..num_views) |v| {
            var dot_v: f64 = 0.0;
            const row = views[v * dim .. (v + 1) * dim];
            for (0..dim) |d| dot_v += @as(f64, grad_pooled[d]) * @as(f64, row[d]);
            gl[v] += @floatCast(@as(f64, weights[v]) * (dot_v - weighted_dot_sum));
        }
    }
}

test "conv2d dense, padded, strided, and depthwise grouped match analytical reference" {
    const a = std.testing.allocator;
    // 1x3x3 input with 1x2x2 kernel, stride 1, pad 0 -> 1x2x2
    const input = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const w_vals = [_]f32{ 1, 0, 0, -1 };
    var w = try WeightMatrix.fromF32(a, 1, 4, &w_vals);
    defer w.deinit(a);
    const bias = [_]f32{0.5};
    var out: [4]f32 = undefined;
    try conv2d(a, &input, 1, 3, 3, &w, &bias, 2, 2, .{}, &out, 1);
    // (1-5)+0.5=-3.5, (2-6)+0.5=-3.5, (4-8)+0.5=-3.5, (5-9)+0.5=-3.5
    for (out) |v| try std.testing.expectApproxEqAbs(@as(f32, -3.5), v, 1e-5);

    // Depthwise grouped conv2d: c_in=2, c_out=2, groups=2, 2x2 -> 2x2 with k=3, pad=1
    const in2 = [_]f32{ 1, 2, 3, 4, 10, 20, 30, 40 };
    const dw_vals = [_]f32{
        0, 0, 0, 0, 2, 0, 0, 0, 0, // ch0: 2x identity
        0, 0, 0, 0, 0.5, 0, 0, 0, 0, // ch1: 0.5x identity
    };
    var dw = try WeightMatrix.fromF32(a, 2, 9, &dw_vals);
    defer dw.deinit(a);
    var out2: [8]f32 = undefined;
    try conv2d(a, &in2, 2, 2, 2, &dw, null, 3, 3, .{ .pad_h = 1, .pad_w = 1, .groups = 2 }, &out2, 1);
    try std.testing.expectEqualSlices(f32, &.{ 2, 4, 6, 8, 5, 10, 15, 20 }, &out2);
}

test "maxPool2d, avgPool2d, globalAvgPool2d, batchNorm2dInplace, and resizeBilinear2d" {
    const input = [_]f32{
        1,  2,  3,  4,
        5,  6,  7,  8,
        9,  10, 11, 12,
        13, 14, 15, 16,
    };
    var max_out: [4]f32 = undefined;
    try maxPool2d(&input, 1, 4, 4, .{ .kh = 2, .kw = 2 }, &max_out);
    try std.testing.expectEqualSlices(f32, &.{ 6, 8, 14, 16 }, &max_out);

    var avg_out: [4]f32 = undefined;
    try avgPool2d(&input, 1, 4, 4, .{ .kh = 2, .kw = 2 }, &avg_out);
    try std.testing.expectEqualSlices(f32, &.{ 3.5, 5.5, 11.5, 13.5 }, &avg_out);

    var gap: [1]f32 = undefined;
    globalAvgPool2d(&input, 1, 4, 4, &gap);
    try std.testing.expectApproxEqAbs(@as(f32, 8.5), gap[0], 1e-5);

    var bn = [_]f32{ 1, 3, 5, 7, 9 };
    batchNorm2dInplace(&bn, 1, 5, &.{5.0}, &.{4.0}, &.{2.0}, &.{1.0}, 0.0);
    // (x - 5) / 2 * 2 + 1 = x - 4
    try std.testing.expectApproxEqAbs(@as(f32, -3.0), bn[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), bn[4], 1e-5);

    const grid2x2 = [_]f32{ 0, 2, 4, 6 };
    var grid3x3: [9]f32 = undefined;
    try resizeBilinear2d(&grid2x2, 1, 2, 2, 3, 3, true, &grid3x3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), grid3x3[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), grid3x3[4], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), grid3x3[8], 1e-5);
}

test "convTranspose2d, layerNorm2dInplace, and pad2d" {
    const a = std.testing.allocator;
    // 1x2x2 input upsampled with 2x2 stride-2 kernel -> 1x4x4
    const in = [_]f32{ 1, 2, 3, 4 };
    const w_vals = [_]f32{ 1, 2, 3, 4 };
    var w = try WeightMatrix.fromF32(a, 1, 4, &w_vals);
    defer w.deinit(a);
    try std.testing.expectEqual(@as(usize, 4), convTranspose2dOutDim(2, 2, 2, 0, 1, 0));
    var out: [16]f32 = undefined;
    try convTranspose2d(a, &in, 1, 2, 2, &w, null, 1, 2, 2, 2, 2, 0, 0, 1, 1, 0, 0, &out);
    // Top-left 2x2 is 1*[1,2;3,4], bottom-right 2x2 is 4*[1,2;3,4]
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), out[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), out[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), out[15], 1e-5);

    // LayerNorm2d across channels=4 at 2 spatial pixels
    var ln = [_]f32{ 1, 10, 2, 20, 3, 30, 4, 40 }; // [4, 2]
    layerNorm2dInplace(&ln, 4, 2, null, null, 1e-5);
    const mean_p0 = (ln[0] + ln[2] + ln[4] + ln[6]) / 4.0;
    const mean_p1 = (ln[1] + ln[3] + ln[5] + ln[7]) / 4.0;
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), mean_p0, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), mean_p1, 1e-5);

    // pad2d reflect on 1x2x2 -> 1x4x4
    var p_out: [16]f32 = undefined;
    pad2d(&in, 1, 2, 2, 1, 1, 1, 1, .reflect, 0.0, &p_out);
    // row 0 reflects row 1 ([3,4]) -> [4, 3, 4, 3]
    try std.testing.expectEqualSlices(f32, &.{ 4, 3, 4, 3 }, p_out[0..4]);
    // row 1 is row 0 ([1,2]) -> [2, 1, 2, 1]
    try std.testing.expectEqualSlices(f32, &.{ 2, 1, 2, 1 }, p_out[4..8]);
}

test "depthwiseConv2d, upsampleNearest2d, pixelShuffle2d, and adaptiveAvgPool2d" {
    const a = std.testing.allocator;

    // depthwiseConv2d matches grouped conv2d on 2x5x5 with 3x3 kernel, pad=1
    var in: [2 * 5 * 5]f32 = undefined;
    for (&in, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 11)) - 5.0;
    var w_vals: [2 * 9]f32 = undefined;
    for (&w_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 5)) - 2)) * 0.25;
    const bias = [_]f32{ 0.5, -0.5 };
    var wm = try WeightMatrix.fromF32(a, 2, 9, &w_vals);
    defer wm.deinit(a);
    var ref: [2 * 5 * 5]f32 = undefined;
    var dw: [2 * 5 * 5]f32 = undefined;
    try conv2d(a, &in, 2, 5, 5, &wm, &bias, 3, 3, .{ .pad_h = 1, .pad_w = 1, .groups = 2 }, &ref, 1);
    try depthwiseConv2d(&in, 2, 5, 5, &w_vals, &bias, 3, 3, 1, 1, 1, 1, 1, 1, &dw);
    for (ref, dw) |r, d| try std.testing.expectApproxEqAbs(r, d, 1e-5);

    // upsampleNearest2d: 1x2x2 -> 1x4x4
    const small = [_]f32{ 1, 2, 3, 4 };
    var up: [16]f32 = undefined;
    try upsampleNearest2d(&small, 1, 2, 2, 4, 4, &up);
    try std.testing.expectEqualSlices(f32, &.{ 1, 1, 2, 2 }, up[0..4]);
    try std.testing.expectEqualSlices(f32, &.{ 3, 3, 4, 4 }, up[12..16]);

    // pixelShuffle2d: [4, 1, 1] r=2 -> [1, 2, 2]
    const ps_in = [_]f32{ 10, 20, 30, 40 };
    var ps_out: [4]f32 = undefined;
    try pixelShuffle2d(&ps_in, 1, 1, 1, 2, &ps_out);
    try std.testing.expectEqualSlices(f32, &.{ 10, 20, 30, 40 }, &ps_out);

    // adaptiveAvgPool2d: 1x4x4 -> 1x2x2 and 1x1x1
    const g4 = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var ap2: [4]f32 = undefined;
    try adaptiveAvgPool2d(&g4, 1, 4, 4, 2, 2, &ap2);
    try std.testing.expectEqualSlices(f32, &.{ 3.5, 5.5, 11.5, 13.5 }, &ap2);
    var ap1: [1]f32 = undefined;
    try adaptiveAvgPool2d(&g4, 1, 4, 4, 1, 1, &ap1);
    try std.testing.expectApproxEqAbs(@as(f32, 8.5), ap1[0], 1e-5);
}

test "groupNorm2dInplace and resizeBicubic2d" {
    // 4 channels, 2 spatial positions, 2 groups -> each group has 2*2=4 elements
    var gn = [_]f32{ 1, 3, 5, 7, 10, 20, 30, 40 };
    try groupNorm2dInplace(&gn, 4, 2, 2, null, null, 1e-5);
    const g0_mean = (gn[0] + gn[1] + gn[2] + gn[3]) / 4.0;
    const g1_mean = (gn[4] + gn[5] + gn[6] + gn[7]) / 4.0;
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), g0_mean, 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), g1_mean, 1e-5);

    // Constant field remains exact under bicubic resize; ramp stays monotonic
    const const_in = [_]f32{ 3.5, 3.5, 3.5, 3.5 };
    var const_out: [16]f32 = undefined;
    try resizeBicubic2d(&const_in, 1, 2, 2, 4, 4, false, &const_out);
    for (const_out) |v| try std.testing.expectApproxEqAbs(@as(f32, 3.5), v, 1e-5);

    const ramp = [_]f32{ 0, 1, 2, 3, 4, 5, 6, 7, 8 };
    var ramp_up: [25]f32 = undefined;
    try resizeBicubic2d(&ramp, 1, 3, 3, 5, 5, true, &ramp_up);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), ramp_up[0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), ramp_up[12], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), ramp_up[24], 1e-4);
}

test "analytical backward ops match finite differences (linear, conv1x1, globalAvgPool2d, layerNorm2d, attentionPool)" {
    const eps: f32 = 1e-3;

    // 1. linearBackward finite difference check: B=2, I=3, O=2
    var x_lin = [_]f32{ 0.5, -1.2, 0.8, -0.3, 1.4, 0.2 };
    var w_lin = [_]f32{ 0.4, -0.5, 0.9, -0.2, 0.7, -0.6 };
    var b_lin = [_]f32{ 0.1, -0.2 };
    const go_lin = [_]f32{ 1.1, -0.7, 0.3, 0.9 };
    var gx_lin: [6]f32 = @splat(0.0);
    var gw_lin: [6]f32 = @splat(0.0);
    var gb_lin: [2]f32 = @splat(0.0);
    try linearBackward(&x_lin, &w_lin, &go_lin, 2, 3, 2, &gx_lin, &gw_lin, &gb_lin);

    const linLoss = struct {
        fn eval(x: []const f32, w: []const f32, b: []const f32, go: []const f32) f32 {
            var total: f32 = 0.0;
            for (0..2) |bi| {
                for (0..2) |oi| {
                    var y = b[oi];
                    for (0..3) |ii| y += x[bi * 3 + ii] * w[oi * 3 + ii];
                    total += y * go[bi * 2 + oi];
                }
            }
            return total;
        }
    }.eval;
    for (0..x_lin.len) |i| {
        const orig = x_lin[i];
        x_lin[i] = orig + eps;
        const p = linLoss(&x_lin, &w_lin, &b_lin, &go_lin);
        x_lin[i] = orig - eps;
        const m = linLoss(&x_lin, &w_lin, &b_lin, &go_lin);
        x_lin[i] = orig;
        try std.testing.expectApproxEqAbs((p - m) / (2 * eps), gx_lin[i], 1e-3);
    }
    for (0..w_lin.len) |i| {
        const orig = w_lin[i];
        w_lin[i] = orig + eps;
        const p = linLoss(&x_lin, &w_lin, &b_lin, &go_lin);
        w_lin[i] = orig - eps;
        const m = linLoss(&x_lin, &w_lin, &b_lin, &go_lin);
        w_lin[i] = orig;
        try std.testing.expectApproxEqAbs((p - m) / (2 * eps), gw_lin[i], 1e-3);
    }

    // 2. conv1x1Backward check: C_in=2, C_out=2, S=3
    var x_c = [_]f32{ 0.3, -0.4, 0.8, 1.1, -0.2, 0.5 };
    var w_c = [_]f32{ 0.7, -0.3, -0.5, 0.9 };
    const go_c = [_]f32{ 0.4, 0.2, -0.6, -0.3, 0.8, 0.1 };
    var gx_c: [6]f32 = @splat(0.0);
    var gw_c: [4]f32 = @splat(0.0);
    var gb_c: [2]f32 = @splat(0.0);
    try conv1x1Backward(&x_c, &w_c, &go_c, 2, 2, 3, &gx_c, &gw_c, &gb_c);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), gb_c[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), gb_c[1], 1e-5);

    // 3. globalAvgPool2dBackward
    var gx_gap: [8]f32 = @splat(0.0);
    try globalAvgPool2dBackward(&.{ 4.0, -8.0 }, 2, 2, 2, &gx_gap);
    for (gx_gap[0..4]) |v| try std.testing.expectApproxEqAbs(@as(f32, 1.0), v, 1e-5);
    for (gx_gap[4..8]) |v| try std.testing.expectApproxEqAbs(@as(f32, -2.0), v, 1e-5);

    // 4. layerNorm2dBackward finite difference check: C=3, S=2
    var x_ln = [_]f32{ 0.5, -0.2, 1.3, 0.7, -0.8, 0.4 };
    const gamma_ln = [_]f32{ 1.2, 0.8, 1.5 };
    const go_ln = [_]f32{ 0.4, -0.5, 0.9, 0.2, -0.3, 0.6 };
    var gx_ln: [6]f32 = @splat(0.0);
    var gg_ln: [3]f32 = @splat(0.0);
    var gb_ln: [3]f32 = @splat(0.0);
    try layerNorm2dBackward(&x_ln, &go_ln, &gamma_ln, 3, 2, 1e-5, &gx_ln, &gg_ln, &gb_ln);

    const lnLoss = struct {
        fn eval(x: []const f32, g: []const f32, go: []const f32) f32 {
            var tmp: [6]f32 = undefined;
            @memcpy(&tmp, x);
            layerNorm2dInplace(&tmp, 3, 2, g, null, 1e-5);
            var s: f32 = 0.0;
            for (tmp, go) |a, b| s += a * b;
            return s;
        }
    }.eval;
    for (0..x_ln.len) |i| {
        const orig = x_ln[i];
        x_ln[i] = orig + eps;
        const p = lnLoss(&x_ln, &gamma_ln, &go_ln);
        x_ln[i] = orig - eps;
        const m = lnLoss(&x_ln, &gamma_ln, &go_ln);
        x_ln[i] = orig;
        try std.testing.expectApproxEqAbs((p - m) / (2 * eps), gx_ln[i], 2e-3);
    }

    // 5. attentionPoolViewsBackward finite difference check: V=3, D=2
    const views = [_]f32{ 0.4, -0.5, 1.2, 0.3, -0.7, 0.9 };
    var logits = [_]f32{ 0.2, -0.4, 0.6 };
    const go_ap = [_]f32{ 0.8, -0.3 };
    var w_ap: [3]f32 = undefined;
    var max_l = logits[0];
    for (logits[1..]) |l| max_l = @max(max_l, l);
    var sum_e: f32 = 0.0;
    for (logits, 0..) |l, i| {
        w_ap[i] = @exp(l - max_l);
        sum_e += w_ap[i];
    }
    for (&w_ap) |*w| w.* /= sum_e;
    var g_views: [6]f32 = @splat(0.0);
    var g_logits: [3]f32 = @splat(0.0);
    try attentionPoolViewsBackward(&views, &w_ap, &go_ap, 3, 2, &g_views, &g_logits);

    const apLoss = struct {
        fn eval(v: []const f32, l: []const f32, go: []const f32) f32 {
            var ml = l[0];
            for (l[1..]) |val| ml = @max(ml, val);
            var w: [3]f32 = undefined;
            var se: f32 = 0.0;
            for (l, 0..) |val, i| {
                w[i] = @exp(val - ml);
                se += w[i];
            }
            var total: f32 = 0.0;
            for (0..3) |vi| {
                const wi = w[vi] / se;
                total += wi * (v[vi * 2] * go[0] + v[vi * 2 + 1] * go[1]);
            }
            return total;
        }
    }.eval;
    for (0..3) |i| {
        const orig = logits[i];
        logits[i] = orig + eps;
        const p = apLoss(&views, &logits, &go_ap);
        logits[i] = orig - eps;
        const m = apLoss(&views, &logits, &go_ap);
        logits[i] = orig;
        try std.testing.expectApproxEqAbs((p - m) / (2 * eps), g_logits[i], 1e-3);
    }
}
