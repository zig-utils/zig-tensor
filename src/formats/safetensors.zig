//! Generic zero-copy HuggingFace `.safetensors` reader & writer (F32, F16, BF16).
//! Completely model-agnostic: shared across `zig-asr`, `zig-tts`, and `zig-ocr`.
const std = @import("std");
const builtin = @import("builtin");
const quant = @import("../quant.zig");
const tensor_mod = @import("../Tensor.zig");

pub const max_header_bytes: usize = 32 * 1024 * 1024;
pub const max_file_bytes: usize = 4 * 1024 * 1024 * 1024;

pub const TensorEntry = struct {
    name: []const u8,
    dtype: quant.QuantType,
    shape: []usize,
    data_start: usize,
    data_end: usize,

    pub fn numel(self: TensorEntry) usize {
        var n: usize = 1;
        for (self.shape) |d| n *= d;
        return n;
    }

    pub fn byteLen(self: TensorEntry) usize {
        return self.data_end - self.data_start;
    }
};

pub const ParsedSafetensors = struct {
    data_base: usize,
    bytes: []const u8,
    entries: std.StringHashMap(TensorEntry),
    metadata: std.StringHashMap([]const u8),
    doc: std.json.Parsed(std.json.Value),

    pub fn deinit(self: *ParsedSafetensors, allocator: std.mem.Allocator) void {
        var it = self.entries.valueIterator();
        while (it.next()) |e| allocator.free(e.shape);
        self.entries.deinit();
        self.metadata.deinit();
        self.doc.deinit();
    }

    pub fn get(self: *const ParsedSafetensors, name: []const u8) ?TensorEntry {
        return self.entries.get(name);
    }

    pub fn hasTensor(self: *const ParsedSafetensors, name: []const u8) bool {
        return self.entries.contains(name);
    }

    pub fn tensorCount(self: *const ParsedSafetensors) usize {
        return self.entries.count();
    }

    pub fn totalParams(self: *const ParsedSafetensors) u64 {
        var total: u64 = 0;
        var it = self.entries.valueIterator();
        while (it.next()) |e| total += e.numel();
        return total;
    }

    pub fn rawSlice(self: *const ParsedSafetensors, entry: TensorEntry) []const u8 {
        return self.bytes[self.data_base + entry.data_start .. self.data_base + entry.data_end];
    }

    /// Zero-allocation decode of any F32/F16/BF16 tensor directly into caller-provided `dst`.
    /// Returns the number of elements written.
    pub fn readIntoF32(self: *const ParsedSafetensors, name: []const u8, dst: []f32) !usize {
        const entry = self.entries.get(name) orelse return error.TensorNotFound;
        const n = entry.numel();
        if (dst.len < n) return error.BufferTooSmall;
        const raw = self.rawSlice(entry);
        switch (entry.dtype) {
            .f32 => {
                if (raw.len < n * 4) return error.InvalidModel;
                if (comptime builtin.cpu.arch.endian() == .little) {
                    @memcpy(std.mem.sliceAsBytes(dst[0..n]), raw[0 .. n * 4]);
                } else {
                    for (0..n) |i| {
                        dst[i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
                    }
                }
            },
            .f16, .bf16 => {
                if (raw.len < n * 2) return error.InvalidModel;
                quant.dequantizeRow(entry.dtype, raw[0 .. n * 2], dst[0..n]);
            },
            else => return error.UnsupportedDtype,
        }
        return n;
    }

    /// Read any F32/F16/BF16 tensor as an owned FP32 slice (SIMD-accelerated).
    pub fn readF32Alloc(self: *const ParsedSafetensors, allocator: std.mem.Allocator, name: []const u8) ![]f32 {
        const entry = self.entries.get(name) orelse return error.TensorNotFound;
        const out = try allocator.alloc(f32, entry.numel());
        errdefer allocator.free(out);
        _ = try self.readIntoF32(name, out);
        return out;
    }

    /// Load a 2D (or reshaped `[rows, cols]`) tensor directly into a `WeightMatrix` without upcasting.
    pub fn readWeightMatrix(
        self: *const ParsedSafetensors,
        allocator: std.mem.Allocator,
        name: []const u8,
        rows: usize,
        cols: usize,
        borrow: bool,
    ) !tensor_mod.WeightMatrix {
        const entry = self.entries.get(name) orelse return error.TensorNotFound;
        const raw = self.rawSlice(entry);
        const expected = rows * entry.dtype.rowBytes(cols);
        if (raw.len != expected) return error.InvalidModel;
        if (borrow) {
            return .{
                .rows = rows,
                .cols = cols,
                .qtype = entry.dtype,
                .bytes = raw,
                .owned = false,
            };
        }
        const dup = try allocator.dupe(u8, raw);
        return .{
            .rows = rows,
            .cols = cols,
            .qtype = entry.dtype,
            .bytes = dup,
            .owned = true,
        };
    }
};

pub fn isSafetensors(bytes: []const u8) bool {
    if (bytes.len < 10) return false;
    const hdr_len = std.mem.readInt(u64, bytes[0..8], .little);
    return hdr_len >= 2 and hdr_len <= max_header_bytes and 8 + hdr_len <= bytes.len and bytes[8] == '{';
}

pub fn parseDtype(s: []const u8) !quant.QuantType {
    if (std.mem.eql(u8, s, "F32")) return .f32;
    if (std.mem.eql(u8, s, "F16")) return .f16;
    if (std.mem.eql(u8, s, "BF16")) return .bf16;
    return error.UnsupportedDtype;
}

pub fn dtypeName(q: quant.QuantType) ![]const u8 {
    return switch (q) {
        .f32 => "F32",
        .f16 => "F16",
        .bf16 => "BF16",
        else => error.UnsupportedDtype,
    };
}

pub fn parseHeader(allocator: std.mem.Allocator, bytes: []const u8) !ParsedSafetensors {
    if (!isSafetensors(bytes) or bytes.len > max_file_bytes) return error.InvalidModel;
    const hdr_len: usize = @intCast(std.mem.readInt(u64, bytes[0..8], .little));
    const json_slice = bytes[8 .. 8 + hdr_len];
    const data_base = 8 + hdr_len;
    const payload_len = bytes.len - data_base;

    const doc = std.json.parseFromSlice(std.json.Value, allocator, json_slice, .{}) catch return error.InvalidModel;
    errdefer doc.deinit();
    if (doc.value != .object) return error.InvalidModel;

    var entries = std.StringHashMap(TensorEntry).init(allocator);
    errdefer {
        var vit = entries.valueIterator();
        while (vit.next()) |e| allocator.free(e.shape);
        entries.deinit();
    }
    var metadata = std.StringHashMap([]const u8).init(allocator);
    errdefer metadata.deinit();

    var it = doc.value.object.iterator();
    while (it.next()) |kv| {
        if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) {
            if (kv.value_ptr.* == .object) {
                var mit = kv.value_ptr.object.iterator();
                while (mit.next()) |mkv| {
                    if (mkv.value_ptr.* == .string) {
                        try metadata.put(mkv.key_ptr.*, mkv.value_ptr.string);
                    }
                }
            }
            continue;
        }
        if (kv.value_ptr.* != .object) return error.InvalidModel;
        const obj = kv.value_ptr.object;
        const dtype_v = obj.get("dtype") orelse return error.InvalidModel;
        const shape_v = obj.get("shape") orelse return error.InvalidModel;
        const off_v = obj.get("data_offsets") orelse return error.InvalidModel;
        if (dtype_v != .string or shape_v != .array or off_v != .array or off_v.array.items.len != 2) return error.InvalidModel;
        if (off_v.array.items[0] != .integer or off_v.array.items[1] != .integer) return error.InvalidModel;
        const s_i = off_v.array.items[0].integer;
        const e_i = off_v.array.items[1].integer;
        if (s_i < 0 or e_i < s_i) return error.InvalidModel;
        const s_off: usize = @intCast(s_i);
        const e_off: usize = @intCast(e_i);
        if (e_off > payload_len) return error.InvalidModel;

        const qtype = parseDtype(dtype_v.string) catch return error.UnsupportedDtype;
        if (shape_v.array.items.len > 8) return error.InvalidModel;
        const shape = try allocator.alloc(usize, shape_v.array.items.len);
        errdefer allocator.free(shape);

        var numel: u64 = 1;
        for (shape_v.array.items, 0..) |dim_v, i| {
            if (dim_v != .integer or dim_v.integer < 0) return error.InvalidModel;
            const d: usize = @intCast(dim_v.integer);
            shape[i] = d;
            const mul = @mulWithOverflow(numel, @as(u64, d));
            if (mul[1] != 0) return error.InvalidModel;
            numel = mul[0];
        }
        const elem_bytes: u64 = qtype.blockBytes();
        const expected = @mulWithOverflow(numel, elem_bytes);
        if (expected[1] != 0 or expected[0] != @as(u64, e_off - s_off)) return error.InvalidModel;

        try entries.put(kv.key_ptr.*, .{
            .name = kv.key_ptr.*,
            .dtype = qtype,
            .shape = shape,
            .data_start = s_off,
            .data_end = e_off,
        });
    }

    return .{
        .data_base = data_base,
        .bytes = bytes,
        .entries = entries,
        .metadata = metadata,
        .doc = doc,
    };
}

pub const WriteTensor = struct {
    name: []const u8,
    dtype: quant.QuantType = .f32,
    shape: []const usize,
    data: []const u8,
};

pub const MetaKV = struct {
    key: []const u8,
    value: []const u8,
};

/// Serialize tensors and optional `__metadata__` into an owned `.safetensors` byte buffer.
pub fn writeToBytes(
    allocator: std.mem.Allocator,
    tensors: []const WriteTensor,
    metadata: []const MetaKV,
) ![]u8 {
    var header_buf: std.ArrayList(u8) = .empty;
    defer header_buf.deinit(allocator);

    try header_buf.append(allocator, '{');
    var first = true;
    if (metadata.len > 0) {
        try header_buf.appendSlice(allocator, "\"__metadata__\":{");
        for (metadata, 0..) |kv, i| {
            if (i > 0) try header_buf.append(allocator, ',');
            try appendJsonStr(&header_buf, allocator, kv.key);
            try header_buf.append(allocator, ':');
            try appendJsonStr(&header_buf, allocator, kv.value);
        }
        try header_buf.append(allocator, '}');
        first = false;
    }

    var offset: usize = 0;
    for (tensors) |t| {
        if (t.shape.len > 8) return error.InvalidArgument;
        var numel: u64 = 1;
        for (t.shape) |d| {
            const mul = @mulWithOverflow(numel, @as(u64, d));
            if (mul[1] != 0) return error.InvalidArgument;
            numel = mul[0];
        }
        const expected = @mulWithOverflow(numel, @as(u64, t.dtype.blockBytes()));
        if (expected[1] != 0 or expected[0] != @as(u64, t.data.len)) return error.InvalidArgument;

        if (!first) try header_buf.append(allocator, ',');
        first = false;
        try appendJsonStr(&header_buf, allocator, t.name);
        try header_buf.appendSlice(allocator, ":{\"dtype\":\"");
        try header_buf.appendSlice(allocator, try dtypeName(t.dtype));
        try header_buf.appendSlice(allocator, "\",\"shape\":[");
        for (t.shape, 0..) |d, i| {
            if (i > 0) try header_buf.append(allocator, ',');
            var num_buf: [32]u8 = undefined;
            const s = try std.fmt.bufPrint(&num_buf, "{d}", .{d});
            try header_buf.appendSlice(allocator, s);
        }
        const end = offset + t.data.len;
        var off_buf: [64]u8 = undefined;
        const off_s = try std.fmt.bufPrint(&off_buf, "],\"data_offsets\":[{d},{d}]}}", .{ offset, end });
        try header_buf.appendSlice(allocator, off_s);
        offset = end;
    }
    try header_buf.append(allocator, '}');

    // Align payload to 8 bytes with JSON trailing spaces
    while ((header_buf.items.len % 8) != 0) try header_buf.append(allocator, ' ');

    const total = 8 + header_buf.items.len + offset;
    const out = try allocator.alloc(u8, total);
    std.mem.writeInt(u64, out[0..8], header_buf.items.len, .little);
    @memcpy(out[8 .. 8 + header_buf.items.len], header_buf.items);
    var pos = 8 + header_buf.items.len;
    for (tensors) |t| {
        @memcpy(out[pos .. pos + t.data.len], t.data);
        pos += t.data.len;
    }
    return out;
}

fn appendJsonStr(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, s: []const u8) !void {
    try buf.append(allocator, '"');
    for (s) |c| switch (c) {
        '"' => try buf.appendSlice(allocator, "\\\""),
        '\\' => try buf.appendSlice(allocator, "\\\\"),
        '\x08' => try buf.appendSlice(allocator, "\\b"),
        '\x0c' => try buf.appendSlice(allocator, "\\f"),
        '\n' => try buf.appendSlice(allocator, "\\n"),
        '\r' => try buf.appendSlice(allocator, "\\r"),
        '\t' => try buf.appendSlice(allocator, "\\t"),
        0x00...0x07, 0x0b, 0x0e...0x1f => {
            var esc: [6]u8 = undefined;
            const hex = "0123456789abcdef";
            esc = .{ '\\', 'u', '0', '0', hex[c >> 4], hex[c & 0x0f] };
            try buf.appendSlice(allocator, &esc);
        },
        else => try buf.append(allocator, c),
    };
    try buf.append(allocator, '"');
}

test "safetensors writeToBytes -> parseHeader round-trip" {
    const a = std.testing.allocator;
    const vals = [_]f32{ 1.5, -2.25, 3.75, 0.5 };
    const shape = [_]usize{ 2, 2 };
    const bytes = try writeToBytes(a, &.{.{
        .name = "w.weight",
        .dtype = .f32,
        .shape = &shape,
        .data = std.mem.sliceAsBytes(&vals),
    }}, &.{.{ .key = "format", .value = "zig-tensor" }});
    defer a.free(bytes);

    var parsed = try parseHeader(a, bytes);
    defer parsed.deinit(a);
    try std.testing.expectEqualStrings("zig-tensor", parsed.metadata.get("format").?);
    const read_back = try parsed.readF32Alloc(a, "w.weight");
    defer a.free(read_back);
    try std.testing.expectEqualSlices(f32, &vals, read_back);
}

test "safetensors F16/BF16 round-trip, control-char escaping, and length validation" {
    const a = std.testing.allocator;
    var vals: [16]f32 = undefined;
    for (&vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 8)) * 0.5;
    var f16_buf: [32]u8 = undefined;
    var bf16_buf: [32]u8 = undefined;
    quant.quantizeRowF16(&vals, &f16_buf);
    quant.quantizeRowBF16(&vals, &bf16_buf);
    const shape = [_]usize{ 2, 8 };

    try std.testing.expectError(error.InvalidArgument, writeToBytes(a, &.{.{
        .name = "bad",
        .dtype = .f16,
        .shape = &shape,
        .data = f16_buf[0..10],
    }}, &.{}));

    const bytes = try writeToBytes(a, &.{
        .{ .name = "w_f16", .dtype = .f16, .shape = &shape, .data = &f16_buf },
        .{ .name = "w_bf16", .dtype = .bf16, .shape = &shape, .data = &bf16_buf },
    }, &.{
        .{ .key = "note", .value = "a\x00b\x08c\x0cd\x1be\"\\" },
    });
    defer a.free(bytes);

    var parsed = try parseHeader(a, bytes);
    defer parsed.deinit(a);
    try std.testing.expectEqualStrings("a\x00b\x08c\x0cd\x1be\"\\", parsed.metadata.get("note").?);
    const r_f16 = try parsed.readF32Alloc(a, "w_f16");
    defer a.free(r_f16);
    const r_bf16 = try parsed.readF32Alloc(a, "w_bf16");
    defer a.free(r_bf16);
    for (vals, r_f16, r_bf16) |want, got16, gotbf| {
        try std.testing.expectApproxEqAbs(want, got16, 1e-3);
        try std.testing.expectApproxEqAbs(want, gotbf, 2e-2);
    }
    try std.testing.expect(parsed.hasTensor("w_f16"));
    try std.testing.expectEqual(@as(usize, 2), parsed.tensorCount());
    try std.testing.expectEqual(@as(u64, 32), parsed.totalParams());
    var stack_dst: [16]f32 = undefined;
    try std.testing.expectEqual(@as(usize, 16), try parsed.readIntoF32("w_f16", &stack_dst));
    try std.testing.expectError(error.BufferTooSmall, parsed.readIntoF32("w_f16", stack_dst[0..4]));
}
