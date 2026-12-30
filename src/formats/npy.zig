//! Zero-dependency NumPy `.npy` v1.0 / v2.0 / v3.0 container parser & writer
//! (e.g. Kokoro speaker style packs, Whisper Mel filterbanks, calibration fixtures).
const std = @import("std");
const builtin = @import("builtin");
const quant = @import("../quant.zig");

pub const NPY_MAGIC = "\x93NUMPY".*;
pub const max_header_bytes: usize = 1024 * 1024;
pub const max_file_bytes: usize = 4 * 1024 * 1024 * 1024;

pub fn isNpy(bytes: []const u8) bool {
    return bytes.len >= 10 and std.mem.eql(u8, bytes[0..6], &NPY_MAGIC);
}

pub const NpyDtype = enum {
    f16,
    f32,
    f64,
    i8,
    u8,
    i16,
    u16,
    i32,
    u32,
    i64,

    pub fn elemBytes(self: NpyDtype) usize {
        return switch (self) {
            .i8, .u8 => 1,
            .f16, .i16, .u16 => 2,
            .f32, .i32, .u32 => 4,
            .f64, .i64 => 8,
        };
    }
};

pub const ParsedNpy = struct {
    major: u8,
    minor: u8,
    dtype: NpyDtype,
    endian: std.builtin.Endian,
    fortran_order: bool,
    ndim: usize,
    shape: [8]usize,
    data: []const u8,

    pub fn shapeSlice(self: *const ParsedNpy) []const usize {
        return self.shape[0..self.ndim];
    }

    pub fn numel(self: *const ParsedNpy) usize {
        var n: usize = 1;
        for (0..self.ndim) |i| n *= self.shape[i];
        return n;
    }

    /// Decode any supported numeric `.npy` payload into an owned FP32 slice.
    pub fn readF32Alloc(self: *const ParsedNpy, allocator: std.mem.Allocator) ![]f32 {
        const n = self.numel();
        const need = std.math.mul(usize, n, self.dtype.elemBytes()) catch return error.InvalidModel;
        if (self.data.len < need) return error.InvalidModel;
        const out = try allocator.alloc(f32, n);
        errdefer allocator.free(out);

        const e = self.endian;
        switch (self.dtype) {
            .f32 => {
                if (e == builtin.cpu.arch.endian()) {
                    @memcpy(std.mem.sliceAsBytes(out), self.data[0 .. n * 4]);
                } else {
                    for (0..n) |i| out[i] = @bitCast(std.mem.readInt(u32, self.data[i * 4 ..][0..4], e));
                }
            },
            .f16 => {
                if (e == .little) {
                    quant.dequantizeRow(.f16, self.data[0 .. n * 2], out);
                } else {
                    for (0..n) |i| {
                        const bits = std.mem.readInt(u16, self.data[i * 2 ..][0..2], .big);
                        out[i] = @floatCast(@as(f16, @bitCast(bits)));
                    }
                }
            },
            .f64 => {
                for (0..n) |i| {
                    const bits = std.mem.readInt(u64, self.data[i * 8 ..][0..8], e);
                    out[i] = @floatCast(@as(f64, @bitCast(bits)));
                }
            },
            .i8 => for (0..n) |i| {
                out[i] = @floatFromInt(@as(i8, @bitCast(self.data[i])));
            },
            .u8 => for (0..n) |i| {
                out[i] = @floatFromInt(self.data[i]);
            },
            .i16 => for (0..n) |i| {
                out[i] = @floatFromInt(std.mem.readInt(i16, self.data[i * 2 ..][0..2], e));
            },
            .u16 => for (0..n) |i| {
                out[i] = @floatFromInt(std.mem.readInt(u16, self.data[i * 2 ..][0..2], e));
            },
            .i32 => for (0..n) |i| {
                out[i] = @floatFromInt(std.mem.readInt(i32, self.data[i * 4 ..][0..4], e));
            },
            .u32 => for (0..n) |i| {
                out[i] = @floatFromInt(std.mem.readInt(u32, self.data[i * 4 ..][0..4], e));
            },
            .i64 => for (0..n) |i| {
                out[i] = @floatFromInt(std.mem.readInt(i64, self.data[i * 8 ..][0..8], e));
            },
        }
        if (self.fortran_order and self.ndim >= 2 and n > 1) {
            const reordered = try allocator.alloc(f32, n);
            defer allocator.free(out);
            var f_stride: [8]usize = @splat(1);
            for (1..self.ndim) |d| f_stride[d] = f_stride[d - 1] * self.shape[d - 1];
            var coords: [8]usize = @splat(0);
            for (0..n) |c_idx| {
                var f_idx: usize = 0;
                for (0..self.ndim) |d| f_idx += coords[d] * f_stride[d];
                reordered[c_idx] = out[f_idx];
                // Increment multi-index in C (row-major) order
                var d = self.ndim;
                while (d > 0) {
                    d -= 1;
                    coords[d] += 1;
                    if (coords[d] < self.shape[d]) break;
                    coords[d] = 0;
                }
            }
            return reordered;
        }
        return out;
    }
};

fn parseDescr(s: []const u8) !struct { dtype: NpyDtype, endian: std.builtin.Endian } {
    if (s.len < 2 or s.len > 4) return error.UnsupportedDtype;
    var endian: std.builtin.Endian = builtin.cpu.arch.endian();
    var body = s;
    switch (s[0]) {
        '<' => {
            endian = .little;
            body = s[1..];
        },
        '>' => {
            endian = .big;
            body = s[1..];
        },
        '|', '=' => {
            body = s[1..];
        },
        else => {},
    }
    const dtype: NpyDtype = if (std.mem.eql(u8, body, "f4"))
        .f32
    else if (std.mem.eql(u8, body, "f2"))
        .f16
    else if (std.mem.eql(u8, body, "f8"))
        .f64
    else if (std.mem.eql(u8, body, "i1"))
        .i8
    else if (std.mem.eql(u8, body, "u1"))
        .u8
    else if (std.mem.eql(u8, body, "i2"))
        .i16
    else if (std.mem.eql(u8, body, "u2"))
        .u16
    else if (std.mem.eql(u8, body, "i4"))
        .i32
    else if (std.mem.eql(u8, body, "u4"))
        .u32
    else if (std.mem.eql(u8, body, "i8"))
        .i64
    else
        return error.UnsupportedDtype;
    return .{ .dtype = dtype, .endian = endian };
}

fn findKey(hdr: []const u8, key: []const u8) ?usize {
    var i: usize = 0;
    while (i + key.len + 2 <= hdr.len) : (i += 1) {
        const q = hdr[i];
        if ((q == '\'' or q == '"') and std.mem.eql(u8, hdr[i + 1 .. i + 1 + key.len], key) and hdr[i + 1 + key.len] == q) {
            var pos = i + 2 + key.len;
            while (pos < hdr.len and (hdr[pos] == ' ' or hdr[pos] == '\t')) : (pos += 1) {}
            if (pos < hdr.len and hdr[pos] == ':') {
                pos += 1;
                while (pos < hdr.len and (hdr[pos] == ' ' or hdr[pos] == '\t')) : (pos += 1) {}
                return pos;
            }
        }
    }
    return null;
}

/// Zero-copy parse of a `.npy` v1.0 / v2.0 / v3.0 byte slice.
pub fn parse(bytes: []const u8) !ParsedNpy {
    if (!isNpy(bytes) or bytes.len > max_file_bytes) return error.InvalidModel;
    const major = bytes[6];
    const minor = bytes[7];
    var hdr_start: usize = 0;
    var hdr_len: usize = 0;
    if (major == 1) {
        if (bytes.len < 10) return error.InvalidModel;
        hdr_len = std.mem.readInt(u16, bytes[8..10], .little);
        hdr_start = 10;
    } else if (major == 2 or major == 3) {
        if (bytes.len < 12) return error.InvalidModel;
        hdr_len = std.mem.readInt(u32, bytes[8..12], .little);
        hdr_start = 12;
    } else {
        return error.UnsupportedFormat;
    }
    if (hdr_len == 0 or hdr_len > max_header_bytes or hdr_start + hdr_len > bytes.len) return error.InvalidModel;
    const hdr = bytes[hdr_start .. hdr_start + hdr_len];

    // Parse 'descr'
    const descr_pos = findKey(hdr, "descr") orelse return error.InvalidModel;
    if (descr_pos >= hdr.len or (hdr[descr_pos] != '\'' and hdr[descr_pos] != '"')) return error.InvalidModel;
    const dq = hdr[descr_pos];
    const descr_end = std.mem.indexOfScalarPos(u8, hdr, descr_pos + 1, dq) orelse return error.InvalidModel;
    const dt_info = try parseDescr(hdr[descr_pos + 1 .. descr_end]);

    // Parse 'fortran_order'
    const fo_pos = findKey(hdr, "fortran_order") orelse return error.InvalidModel;
    const fortran_order = if (std.mem.startsWith(u8, hdr[fo_pos..], "True"))
        true
    else if (std.mem.startsWith(u8, hdr[fo_pos..], "False"))
        false
    else
        return error.InvalidModel;

    // Parse 'shape': tuple `(d0, d1, ...)`
    const sh_pos = findKey(hdr, "shape") orelse return error.InvalidModel;
    if (sh_pos >= hdr.len or hdr[sh_pos] != '(') return error.InvalidModel;
    const sh_end = std.mem.indexOfScalarPos(u8, hdr, sh_pos + 1, ')') orelse return error.InvalidModel;
    const tuple_body = hdr[sh_pos + 1 .. sh_end];

    var shape = [8]usize{ 0, 0, 0, 0, 0, 0, 0, 0 };
    var ndim: usize = 0;
    var numel: u64 = 1;
    var tok_it = std.mem.splitScalar(u8, tuple_body, ',');
    while (tok_it.next()) |raw_tok| {
        const tok = std.mem.trim(u8, raw_tok, " \t\r\n");
        if (tok.len == 0) continue;
        if (ndim >= 8) return error.InvalidModel;
        const dim_u64 = std.fmt.parseInt(u64, tok, 10) catch return error.InvalidModel;
        if (dim_u64 > 1_000_000_000) return error.InvalidModel;
        shape[ndim] = @intCast(dim_u64);
        const mul = @mulWithOverflow(numel, dim_u64);
        if (mul[1] != 0) return error.InvalidModel;
        numel = mul[0];
        ndim += 1;
    }

    const expected_bytes = @mulWithOverflow(numel, @as(u64, dt_info.dtype.elemBytes()));
    const payload = bytes[hdr_start + hdr_len ..];
    if (expected_bytes[1] != 0 or expected_bytes[0] > payload.len) return error.InvalidModel;

    return .{
        .major = major,
        .minor = minor,
        .dtype = dt_info.dtype,
        .endian = dt_info.endian,
        .fortran_order = fortran_order,
        .ndim = ndim,
        .shape = shape,
        .data = payload[0..@intCast(expected_bytes[0])],
    };
}

fn buildNpyPrefix(allocator: std.mem.Allocator, descr: []const u8, shape: []const usize, payload_bytes: usize) !struct { buf: []u8, data_off: usize } {
    if (shape.len > 8) return error.InvalidArgument;
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(allocator);
    try hdr.appendSlice(allocator, "{'descr': '");
    try hdr.appendSlice(allocator, descr);
    try hdr.appendSlice(allocator, "', 'fortran_order': False, 'shape': (");
    for (shape, 0..) |d, i| {
        if (i > 0) try hdr.appendSlice(allocator, ", ");
        var nb: [32]u8 = undefined;
        try hdr.appendSlice(allocator, try std.fmt.bufPrint(&nb, "{d}", .{d}));
    }
    if (shape.len == 1) try hdr.append(allocator, ',');
    try hdr.appendSlice(allocator, "), }");

    // Pad header (including 10-byte prefix + trailing '\n') to 64-byte boundary per NPY spec
    const total_unpadded = 10 + hdr.items.len + 1;
    const aligned = std.mem.alignForward(usize, total_unpadded, 64);
    for (0..aligned - total_unpadded) |_| try hdr.append(allocator, ' ');
    try hdr.append(allocator, '\n');
    if (hdr.items.len > std.math.maxInt(u16)) return error.InvalidArgument;

    const data_off = 10 + hdr.items.len;
    const out = try allocator.alloc(u8, data_off + payload_bytes);
    @memcpy(out[0..6], &NPY_MAGIC);
    out[6] = 1;
    out[7] = 0;
    std.mem.writeInt(u16, out[8..10], @intCast(hdr.items.len), .little);
    @memcpy(out[10..data_off], hdr.items);
    return .{ .buf = out, .data_off = data_off };
}

/// Serialize a float32 tensor into a 64-byte-aligned NumPy `.npy` v1.0 byte buffer (`<f4`).
pub fn writeF32ToBytes(allocator: std.mem.Allocator, shape: []const usize, values: []const f32) ![]u8 {
    var numel: usize = 1;
    for (shape) |d| numel = try std.math.mul(usize, numel, d);
    if (values.len != numel) return error.InvalidArgument;
    const payload_bytes = try std.math.mul(usize, numel, 4);
    const res = try buildNpyPrefix(allocator, "<f4", shape, payload_bytes);
    if (comptime builtin.cpu.arch.endian() == .little) {
        @memcpy(res.buf[res.data_off..], std.mem.sliceAsBytes(values));
    } else {
        for (values, 0..) |v, i| {
            std.mem.writeInt(u32, res.buf[res.data_off + i * 4 ..][0..4], @bitCast(v), .little);
        }
    }
    return res.buf;
}

/// Serialize a float32 tensor quantized to IEEE float16 (`<f2`) into a `.npy` v1.0 buffer.
pub fn writeF16ToBytes(allocator: std.mem.Allocator, shape: []const usize, values: []const f32) ![]u8 {
    var numel: usize = 1;
    for (shape) |d| numel = try std.math.mul(usize, numel, d);
    if (values.len != numel) return error.InvalidArgument;
    const payload_bytes = try std.math.mul(usize, numel, 2);
    const res = try buildNpyPrefix(allocator, "<f2", shape, payload_bytes);
    quant.quantizeRowF16(values, res.buf[res.data_off..]);
    return res.buf;
}

/// Serialize an int32 tensor (`<i4`, e.g. token IDs or phoneme durations) into a `.npy` v1.0 buffer.
pub fn writeI32ToBytes(allocator: std.mem.Allocator, shape: []const usize, values: []const i32) ![]u8 {
    var numel: usize = 1;
    for (shape) |d| numel = try std.math.mul(usize, numel, d);
    if (values.len != numel) return error.InvalidArgument;
    const payload_bytes = try std.math.mul(usize, numel, 4);
    const res = try buildNpyPrefix(allocator, "<i4", shape, payload_bytes);
    for (values, 0..) |v, i| {
        std.mem.writeInt(i32, res.buf[res.data_off + i * 4 ..][0..4], v, .little);
    }
    return res.buf;
}

test "npy writeF32/F16/I32 -> parse -> readF32Alloc and Fortran-order transpose" {
    const a = std.testing.allocator;
    const vals = [_]f32{ 1.5, -2.25, 0.0, 3.75, -0.5, 4.0 };

    const bytes = try writeF32ToBytes(a, &.{ 2, 3 }, &vals);
    defer a.free(bytes);
    try std.testing.expect(isNpy(bytes));

    const parsed = try parse(bytes);
    try std.testing.expectEqual(NpyDtype.f32, parsed.dtype);
    try std.testing.expect(!parsed.fortran_order);
    try std.testing.expectEqualSlices(usize, &.{ 2, 3 }, parsed.shapeSlice());
    const out = try parsed.readF32Alloc(a);
    defer a.free(out);
    try std.testing.expectEqualSlices(f32, &vals, out);

    // F16 & I32 round-trips
    const f16_bytes = try writeF16ToBytes(a, &.{ 2, 3 }, &vals);
    defer a.free(f16_bytes);
    const pf16 = try parse(f16_bytes);
    try std.testing.expectEqual(NpyDtype.f16, pf16.dtype);
    const out_f16 = try pf16.readF32Alloc(a);
    defer a.free(out_f16);
    for (vals, out_f16) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-2);

    const ints = [_]i32{ 10, -20, 30, 40 };
    const i32_bytes = try writeI32ToBytes(a, &.{ 2, 2 }, &ints);
    defer a.free(i32_bytes);
    const pi32 = try parse(i32_bytes);
    try std.testing.expectEqual(NpyDtype.i32, pi32.dtype);
    const out_i32 = try pi32.readF32Alloc(a);
    defer a.free(out_i32);
    try std.testing.expectEqualSlices(f32, &.{ 10, -20, 30, 40 }, out_i32);

    // Fortran-order 2x3 matrix [[1,2,3],[4,5,6]] stored column-major [1,4,2,5,3,6] -> C-order [1,2,3,4,5,6]
    const f_hdr = "{'descr': '<f4', 'fortran_order': True, 'shape': (2, 3), }\n";
    const col_major = [_]f32{ 1, 4, 2, 5, 3, 6 };
    var f_buf: [10 + f_hdr.len + 24]u8 = undefined;
    @memcpy(f_buf[0..6], &NPY_MAGIC);
    f_buf[6] = 1;
    f_buf[7] = 0;
    std.mem.writeInt(u16, f_buf[8..10], @intCast(f_hdr.len), .little);
    @memcpy(f_buf[10 .. 10 + f_hdr.len], f_hdr);
    @memcpy(f_buf[10 + f_hdr.len ..], std.mem.sliceAsBytes(&col_major));
    const pf = try parse(&f_buf);
    try std.testing.expect(pf.fortran_order);
    const out_f = try pf.readF32Alloc(a);
    defer a.free(out_f);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4, 5, 6 }, out_f);

    // 1D tuple `(6,)` & mismatched length rejected
    const bytes1d = try writeF32ToBytes(a, &.{6}, &vals);
    defer a.free(bytes1d);
    const p1 = try parse(bytes1d);
    try std.testing.expectEqualSlices(usize, &.{6}, p1.shapeSlice());
    try std.testing.expectError(error.InvalidArgument, writeF32ToBytes(a, &.{ 2, 2 }, &vals));
}
