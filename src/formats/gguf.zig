//! Generic GGUF v2/v3 (`GGUF` magic) container parser & writer supporting arbitrary metadata
//! KV pairs and aligned quantized tensor payloads (`F32`, `F16`, `BF16`, `Q4_0`..`Q8_0`,
//! `Q2_K`..`Q6_K`). Shared across `zig-asr` and `zig-tts`.
const std = @import("std");
const quant = @import("../quant.zig");
const tensor_mod = @import("../Tensor.zig");

pub const GGUF_MAGIC = "GGUF".*;
pub const max_file_bytes: usize = 4 * 1024 * 1024 * 1024;
pub const default_alignment: usize = 32;

pub fn isGguf(bytes: []const u8) bool {
    return bytes.len >= 4 and std.mem.eql(u8, bytes[0..4], &GGUF_MAGIC);
}

/// Zero-copy view of a parsed GGUF array metadata payload (`vtype == 9`).
pub const ArrayMeta = struct {
    elem_type: u32,
    count: usize,
    /// Raw little-endian bytes of all `count` elements (without the `elem_type`/`count` prefix).
    raw: []const u8,

    pub fn readStringsAlloc(self: ArrayMeta, allocator: std.mem.Allocator) ![][]const u8 {
        if (self.elem_type != 8) return error.InvalidModel;
        const out = try allocator.alloc([]const u8, self.count);
        errdefer allocator.free(out);
        var r = Reader{ .data = self.raw, .pos = 0 };
        for (0..self.count) |i| out[i] = try r.readStr();
        return out;
    }

    pub fn readF32Alloc(self: ArrayMeta, allocator: std.mem.Allocator) ![]f32 {
        if (self.elem_type != 6) return error.InvalidModel;
        const out = try allocator.alloc(f32, self.count);
        errdefer allocator.free(out);
        var r = Reader{ .data = self.raw, .pos = 0 };
        for (0..self.count) |i| out[i] = @bitCast(try r.readU32());
        return out;
    }

    pub fn readI32Alloc(self: ArrayMeta, allocator: std.mem.Allocator) ![]i32 {
        if (self.elem_type != 5) return error.InvalidModel;
        const out = try allocator.alloc(i32, self.count);
        errdefer allocator.free(out);
        var r = Reader{ .data = self.raw, .pos = 0 };
        for (0..self.count) |i| out[i] = @bitCast(try r.readU32());
        return out;
    }

    pub fn readU32Alloc(self: ArrayMeta, allocator: std.mem.Allocator) ![]u32 {
        if (self.elem_type != 4) return error.InvalidModel;
        const out = try allocator.alloc(u32, self.count);
        errdefer allocator.free(out);
        var r = Reader{ .data = self.raw, .pos = 0 };
        for (0..self.count) |i| out[i] = try r.readU32();
        return out;
    }
};

pub const MetaValue = union(enum) {
    u8: u8,
    i8: i8,
    u16: u16,
    i16: i16,
    u32: u32,
    i32: i32,
    f32: f32,
    bool: bool,
    string: []const u8,
    u64: u64,
    i64: i64,
    f64: f64,
    array: ArrayMeta,
    string_array: []const []const u8,
    f32_array: []const f32,
    i32_array: []const i32,
    u32_array: []const u32,
};

pub const TensorInfo = struct {
    name: []const u8,
    n_dims: usize,
    ne: [4]usize,
    qtype: quant.QuantType,
    offset: usize,
    byte_len: usize,

    pub fn numel(self: TensorInfo) usize {
        var n: usize = 1;
        for (0..self.n_dims) |i| n *= self.ne[i];
        return n;
    }
};

pub const ParsedGguf = struct {
    version: u32,
    alignment: usize,
    data_base: usize,
    bytes: []const u8,
    metadata: std.StringHashMap(MetaValue),
    tensors: std.StringHashMap(TensorInfo),

    pub fn deinit(self: *ParsedGguf) void {
        self.metadata.deinit();
        self.tensors.deinit();
    }

    pub fn getString(self: *const ParsedGguf, key: []const u8) ?[]const u8 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .string => |s| s,
            else => null,
        };
    }

    pub fn getU32(self: *const ParsedGguf, key: []const u8) ?u32 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .u32 => |v| v,
            else => null,
        };
    }

    pub fn getU64(self: *const ParsedGguf, key: []const u8) ?u64 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .u64 => |v| v,
            .u32 => |v| v,
            else => null,
        };
    }

    pub fn getI32(self: *const ParsedGguf, key: []const u8) ?i32 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .i32 => |v| v,
            else => null,
        };
    }

    pub fn getF32(self: *const ParsedGguf, key: []const u8) ?f32 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .f32 => |v| v,
            else => null,
        };
    }

    pub fn getBool(self: *const ParsedGguf, key: []const u8) ?bool {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .bool => |v| v,
            else => null,
        };
    }

    pub fn getArray(self: *const ParsedGguf, key: []const u8) ?ArrayMeta {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .array => |a| a,
            else => null,
        };
    }

    pub fn getI64(self: *const ParsedGguf, key: []const u8) ?i64 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .i64 => |v| v,
            .i32 => |v| v,
            else => null,
        };
    }

    pub fn getF64(self: *const ParsedGguf, key: []const u8) ?f64 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .f64 => |v| v,
            .f32 => |v| v,
            else => null,
        };
    }

    pub fn hasTensor(self: *const ParsedGguf, name: []const u8) bool {
        return self.tensors.contains(name);
    }

    pub fn tensorCount(self: *const ParsedGguf) usize {
        return self.tensors.count();
    }

    pub fn totalParams(self: *const ParsedGguf) u64 {
        var total: u64 = 0;
        var it = self.tensors.valueIterator();
        while (it.next()) |t| total += t.numel();
        return total;
    }

    pub fn rawSlice(self: *const ParsedGguf, info: TensorInfo) []const u8 {
        return self.bytes[self.data_base + info.offset .. self.data_base + info.offset + info.byte_len];
    }

    /// Zero-allocation dequantization of any GGUF tensor directly into caller-provided `dst`.
    /// Returns the number of elements written.
    pub fn readIntoF32(self: *const ParsedGguf, name: []const u8, dst: []f32) !usize {
        const info = self.tensors.get(name) orelse return error.TensorNotFound;
        const n = info.numel();
        if (dst.len < n) return error.BufferTooSmall;
        const cols = if (info.n_dims >= 1) info.ne[0] else 1;
        if (cols % info.qtype.blockElements() != 0) return error.InvalidModel;
        const rows = if (cols > 0) n / cols else 0;
        const raw = self.rawSlice(info);
        const rb = info.qtype.rowBytes(cols);
        const need = std.math.mul(usize, rows, rb) catch return error.InvalidModel;
        if (raw.len < need) return error.InvalidModel;
        for (0..rows) |r| {
            quant.dequantizeRow(info.qtype, raw[r * rb .. (r + 1) * rb], dst[r * cols .. (r + 1) * cols]);
        }
        return n;
    }

    pub fn readF32Alloc(self: *const ParsedGguf, allocator: std.mem.Allocator, name: []const u8) ![]f32 {
        const info = self.tensors.get(name) orelse return error.TensorNotFound;
        const out = try allocator.alloc(f32, info.numel());
        errdefer allocator.free(out);
        _ = try self.readIntoF32(name, out);
        return out;
    }

    pub fn readWeightMatrix(
        self: *const ParsedGguf,
        allocator: std.mem.Allocator,
        name: []const u8,
        rows: usize,
        cols: usize,
        borrow: bool,
    ) !tensor_mod.WeightMatrix {
        const info = self.tensors.get(name) orelse return error.TensorNotFound;
        if (cols % info.qtype.blockElements() != 0) return error.InvalidModel;
        const raw = self.rawSlice(info);
        const expected = std.math.mul(usize, rows, info.qtype.rowBytes(cols)) catch return error.InvalidModel;
        if (raw.len < expected) return error.InvalidModel;
        if (borrow) {
            return .{ .rows = rows, .cols = cols, .qtype = info.qtype, .bytes = raw[0..expected], .owned = false };
        }
        const dup = try allocator.dupe(u8, raw[0..expected]);
        return .{ .rows = rows, .cols = cols, .qtype = info.qtype, .bytes = dup, .owned = true };
    }
};

const Reader = struct {
    data: []const u8,
    pos: usize = 0,

    fn readU8(self: *Reader) !u8 {
        if (self.pos + 1 > self.data.len) return error.InvalidModel;
        const v = self.data[self.pos];
        self.pos += 1;
        return v;
    }
    fn readU16(self: *Reader) !u16 {
        if (self.pos + 2 > self.data.len) return error.InvalidModel;
        const v = std.mem.readInt(u16, self.data[self.pos..][0..2], .little);
        self.pos += 2;
        return v;
    }
    fn readU32(self: *Reader) !u32 {
        if (self.pos + 4 > self.data.len) return error.InvalidModel;
        const v = std.mem.readInt(u32, self.data[self.pos..][0..4], .little);
        self.pos += 4;
        return v;
    }
    fn readU64(self: *Reader) !u64 {
        if (self.pos + 8 > self.data.len) return error.InvalidModel;
        const v = std.mem.readInt(u64, self.data[self.pos..][0..8], .little);
        self.pos += 8;
        return v;
    }
    fn readStr(self: *Reader) ![]const u8 {
        const len_u64 = try self.readU64();
        if (len_u64 > 16 * 1024 * 1024) return error.InvalidModel;
        const len: usize = @intCast(len_u64);
        if (len > self.data.len - self.pos) return error.InvalidModel;
        const s = self.data[self.pos .. self.pos + len];
        self.pos += len;
        return s;
    }
    fn skipValue(self: *Reader, vtype: u32) !void {
        switch (vtype) {
            0, 1, 7 => _ = try self.readU8(),
            2, 3 => _ = try self.readU16(),
            4, 5, 6 => _ = try self.readU32(),
            8 => _ = try self.readStr(),
            9 => {
                const elem_type = try self.readU32();
                const count = try self.readU64();
                if (count > 1_000_000) return error.InvalidModel;
                for (0..@intCast(count)) |_| try self.skipValue(elem_type);
            },
            10, 11, 12 => _ = try self.readU64(),
            else => return error.InvalidModel,
        }
    }
};

pub fn parse(allocator: std.mem.Allocator, bytes: []const u8) !ParsedGguf {
    if (!isGguf(bytes) or bytes.len < 24 or bytes.len > max_file_bytes) return error.InvalidModel;
    var r = Reader{ .data = bytes, .pos = 4 };
    const version = try r.readU32();
    if (version < 2 or version > 3) return error.UnsupportedFormat;
    const tensor_count_u64 = try r.readU64();
    const kv_count_u64 = try r.readU64();
    if (tensor_count_u64 > 32_768 or kv_count_u64 > 32_768) return error.InvalidModel;

    var metadata = std.StringHashMap(MetaValue).init(allocator);
    errdefer metadata.deinit();
    var tensors = std.StringHashMap(TensorInfo).init(allocator);
    errdefer tensors.deinit();

    var alignment: usize = default_alignment;

    for (0..@intCast(kv_count_u64)) |_| {
        const key = try r.readStr();
        const vtype = try r.readU32();
        const val: MetaValue = switch (vtype) {
            0 => .{ .u8 = try r.readU8() },
            1 => .{ .i8 = @bitCast(try r.readU8()) },
            2 => .{ .u16 = try r.readU16() },
            3 => .{ .i16 = @bitCast(try r.readU16()) },
            4 => .{ .u32 = try r.readU32() },
            5 => .{ .i32 = @bitCast(try r.readU32()) },
            6 => .{ .f32 = @bitCast(try r.readU32()) },
            7 => .{ .bool = (try r.readU8()) != 0 },
            8 => .{ .string = try r.readStr() },
            9 => blk: {
                const elem_type = try r.readU32();
                const count = try r.readU64();
                if (count > 1_000_000) return error.InvalidModel;
                const raw_start = r.pos;
                for (0..@intCast(count)) |_| try r.skipValue(elem_type);
                break :blk .{ .array = .{
                    .elem_type = elem_type,
                    .count = @intCast(count),
                    .raw = r.data[raw_start..r.pos],
                } };
            },
            10 => .{ .u64 = try r.readU64() },
            11 => .{ .i64 = @bitCast(try r.readU64()) },
            12 => .{ .f64 = @bitCast(try r.readU64()) },
            else => return error.InvalidModel,
        };
        if (std.mem.eql(u8, key, "general.alignment")) {
            const a_u64: u64 = switch (val) {
                .u32 => |v| v,
                .u64 => |v| v,
                else => default_alignment,
            };
            if (a_u64 == 0 or (a_u64 & (a_u64 - 1)) != 0 or a_u64 > 4096) return error.InvalidModel;
            alignment = @intCast(a_u64);
        }
        try metadata.put(key, val);
    }

    const tensor_count: usize = @intCast(tensor_count_u64);
    var infos = try allocator.alloc(TensorInfo, tensor_count);
    defer allocator.free(infos);

    for (0..tensor_count) |i| {
        const name = try r.readStr();
        const n_dims_u32 = try r.readU32();
        if (n_dims_u32 == 0 or n_dims_u32 > 4) return error.InvalidModel;
        const n_dims: usize = @intCast(n_dims_u32);
        var ne = [4]usize{ 1, 1, 1, 1 };
        var numel: u64 = 1;
        for (0..n_dims) |d| {
            const dim_u64 = try r.readU64();
            if (dim_u64 == 0 or dim_u64 > 1_000_000_000) return error.InvalidModel;
            ne[d] = @intCast(dim_u64);
            const mul = @mulWithOverflow(numel, dim_u64);
            if (mul[1] != 0) return error.InvalidModel;
            numel = mul[0];
        }
        const qtype = try quant.QuantType.fromGgmlType(try r.readU32());
        const offset_u64 = try r.readU64();
        const cols = ne[0];
        if (cols % qtype.blockElements() != 0) return error.InvalidModel;
        const rows: usize = @intCast(numel / cols);
        const byte_len_mul = @mulWithOverflow(@as(u64, rows), @as(u64, qtype.rowBytes(cols)));
        if (byte_len_mul[1] != 0 or offset_u64 > bytes.len or byte_len_mul[0] > bytes.len) return error.InvalidModel;
        infos[i] = .{
            .name = name,
            .n_dims = n_dims,
            .ne = ne,
            .qtype = qtype,
            .offset = @intCast(offset_u64),
            .byte_len = @intCast(byte_len_mul[0]),
        };
    }

    const data_base = std.mem.alignForward(usize, r.pos, alignment);
    if (data_base > bytes.len) return error.InvalidModel;
    const payload_len = bytes.len - data_base;

    for (infos) |info| {
        if (info.offset > payload_len or info.byte_len > payload_len - info.offset) return error.InvalidModel;
        try tensors.put(info.name, info);
    }

    return .{
        .version = version,
        .alignment = alignment,
        .data_base = data_base,
        .bytes = bytes,
        .metadata = metadata,
        .tensors = tensors,
    };
}

pub const WriteMeta = struct {
    key: []const u8,
    value: MetaValue,
};

pub const WriteTensor = struct {
    name: []const u8,
    ne: []const usize, // GGML dimension order: ne[0] = innermost (cols), ne[1] = rows, ...
    qtype: quant.QuantType,
    data: []const u8,
};

pub fn writeToBytes(
    allocator: std.mem.Allocator,
    meta: []const WriteMeta,
    tensors: []const WriteTensor,
) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);

    try buf.appendSlice(allocator, &GGUF_MAGIC);
    try appendInt(&buf, allocator, u32, 3);
    try appendInt(&buf, allocator, u64, tensors.len);
    try appendInt(&buf, allocator, u64, meta.len);

    for (meta) |kv| {
        try appendStr(&buf, allocator, kv.key);
        switch (kv.value) {
            .u8 => |v| {
                try appendInt(&buf, allocator, u32, 0);
                try buf.append(allocator, v);
            },
            .i8 => |v| {
                try appendInt(&buf, allocator, u32, 1);
                try buf.append(allocator, @bitCast(v));
            },
            .u16 => |v| {
                try appendInt(&buf, allocator, u32, 2);
                try appendInt(&buf, allocator, u16, v);
            },
            .i16 => |v| {
                try appendInt(&buf, allocator, u32, 3);
                try appendInt(&buf, allocator, i16, v);
            },
            .u32 => |v| {
                try appendInt(&buf, allocator, u32, 4);
                try appendInt(&buf, allocator, u32, v);
            },
            .i32 => |v| {
                try appendInt(&buf, allocator, u32, 5);
                try appendInt(&buf, allocator, i32, v);
            },
            .f32 => |v| {
                try appendInt(&buf, allocator, u32, 6);
                try appendInt(&buf, allocator, u32, @bitCast(v));
            },
            .bool => |v| {
                try appendInt(&buf, allocator, u32, 7);
                try buf.append(allocator, if (v) 1 else 0);
            },
            .string => |s| {
                try appendInt(&buf, allocator, u32, 8);
                try appendStr(&buf, allocator, s);
            },
            .u64 => |v| {
                try appendInt(&buf, allocator, u32, 10);
                try appendInt(&buf, allocator, u64, v);
            },
            .i64 => |v| {
                try appendInt(&buf, allocator, u32, 11);
                try appendInt(&buf, allocator, i64, v);
            },
            .f64 => |v| {
                try appendInt(&buf, allocator, u32, 12);
                try appendInt(&buf, allocator, u64, @bitCast(v));
            },
            .array => |arr| {
                try appendInt(&buf, allocator, u32, 9);
                try appendInt(&buf, allocator, u32, arr.elem_type);
                try appendInt(&buf, allocator, u64, arr.count);
                try buf.appendSlice(allocator, arr.raw);
            },
            .string_array => |items| {
                try appendInt(&buf, allocator, u32, 9);
                try appendInt(&buf, allocator, u32, 8);
                try appendInt(&buf, allocator, u64, items.len);
                for (items) |s| try appendStr(&buf, allocator, s);
            },
            .f32_array => |items| {
                try appendInt(&buf, allocator, u32, 9);
                try appendInt(&buf, allocator, u32, 6);
                try appendInt(&buf, allocator, u64, items.len);
                for (items) |v| try appendInt(&buf, allocator, u32, @bitCast(v));
            },
            .i32_array => |items| {
                try appendInt(&buf, allocator, u32, 9);
                try appendInt(&buf, allocator, u32, 5);
                try appendInt(&buf, allocator, u64, items.len);
                for (items) |v| try appendInt(&buf, allocator, i32, v);
            },
            .u32_array => |items| {
                try appendInt(&buf, allocator, u32, 9);
                try appendInt(&buf, allocator, u32, 4);
                try appendInt(&buf, allocator, u64, items.len);
                for (items) |v| try appendInt(&buf, allocator, u32, v);
            },
        }
    }

    var rel_off: usize = 0;
    for (tensors) |t| {
        if (t.ne.len == 0 or t.ne.len > 4) return error.InvalidArgument;
        var numel: u64 = 1;
        for (t.ne) |d| {
            if (d == 0) return error.InvalidArgument;
            const mul = @mulWithOverflow(numel, @as(u64, d));
            if (mul[1] != 0) return error.InvalidArgument;
            numel = mul[0];
        }
        const cols = t.ne[0];
        if (cols % t.qtype.blockElements() != 0) return error.InvalidArgument;
        const rows: u64 = numel / cols;
        const expected = @mulWithOverflow(rows, @as(u64, t.qtype.rowBytes(cols)));
        if (expected[1] != 0 or expected[0] != @as(u64, t.data.len)) return error.InvalidArgument;

        try appendStr(&buf, allocator, t.name);
        try appendInt(&buf, allocator, u32, @intCast(t.ne.len));
        for (t.ne) |d| try appendInt(&buf, allocator, u64, d);
        try appendInt(&buf, allocator, u32, @backingInt(t.qtype));
        try appendInt(&buf, allocator, u64, rel_off);
        rel_off = std.mem.alignForward(usize, rel_off + t.data.len, default_alignment);
    }

    // Pad header to alignment
    const aligned_hdr = std.mem.alignForward(usize, buf.items.len, default_alignment);
    while (buf.items.len < aligned_hdr) try buf.append(allocator, 0);

    for (tensors) |t| {
        try buf.appendSlice(allocator, t.data);
        const next_aligned = std.mem.alignForward(usize, buf.items.len - aligned_hdr, default_alignment);
        while (buf.items.len - aligned_hdr < next_aligned) try buf.append(allocator, 0);
    }

    return buf.toOwnedSlice(allocator);
}

fn appendInt(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, comptime T: type, v: T) !void {
    var b: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &b, v, .little);
    try buf.appendSlice(allocator, &b);
}

fn appendStr(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, s: []const u8) !void {
    try appendInt(buf, allocator, u64, s.len);
    try buf.appendSlice(allocator, s);
}

test "GGUF writeToBytes -> parse round-trip with Q8_0 weights" {
    const a = std.testing.allocator;
    var row_f32: [32]f32 = undefined;
    for (0..32) |i| row_f32[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 16)) * 0.25;
    var q8_buf: [34]u8 = undefined;
    quant.quantizeRowQ8_0(&row_f32, &q8_buf);

    const bytes = try writeToBytes(a, &.{
        .{ .key = "general.architecture", .value = .{ .string = "kokoro" } },
        .{ .key = "kokoro.sample_rate", .value = .{ .u32 = 24000 } },
        .{ .key = "tokenizer.ggml.tokens", .value = .{ .string_array = &.{ "<pad>", "hello", "world" } } },
        .{ .key = "tokenizer.ggml.scores", .value = .{ .f32_array = &.{ 0.0, -1.5, -2.25 } } },
    }, &.{
        .{ .name = "test.q8", .ne = &.{ 32, 1 }, .qtype = .q8_0, .data = &q8_buf },
    });
    defer a.free(bytes);

    var parsed = try parse(a, bytes);
    defer parsed.deinit();
    try std.testing.expectEqualStrings("kokoro", parsed.getString("general.architecture").?);
    try std.testing.expectEqual(@as(u32, 24000), parsed.getU32("kokoro.sample_rate").?);
    try std.testing.expectEqual(@as(u64, 24000), parsed.getU64("kokoro.sample_rate").?);
    try std.testing.expect(parsed.getF32("kokoro.sample_rate") == null);
    const toks = try parsed.getArray("tokenizer.ggml.tokens").?.readStringsAlloc(a);
    defer a.free(toks);
    try std.testing.expectEqual(@as(usize, 3), toks.len);
    try std.testing.expectEqualStrings("hello", toks[1]);
    const scores = try parsed.getArray("tokenizer.ggml.scores").?.readF32Alloc(a);
    defer a.free(scores);
    try std.testing.expectApproxEqAbs(@as(f32, -2.25), scores[2], 1e-6);

    // Zero-copy array passthrough round-trip (preserves tokenizer arrays on re-quantize!)
    const bytes2 = try writeToBytes(a, &.{
        .{ .key = "tokenizer.ggml.tokens", .value = parsed.metadata.get("tokenizer.ggml.tokens").? },
    }, &.{
        .{ .name = "test.q8", .ne = &.{ 32, 1 }, .qtype = .q8_0, .data = &q8_buf },
    });
    defer a.free(bytes2);
    var parsed2 = try parse(a, bytes2);
    defer parsed2.deinit();
    const toks2 = try parsed2.getArray("tokenizer.ggml.tokens").?.readStringsAlloc(a);
    defer a.free(toks2);
    try std.testing.expectEqualStrings("world", toks2[2]);

    const out = try parsed.readF32Alloc(a, "test.q8");
    defer a.free(out);
    for (0..32) |i| try std.testing.expectApproxEqAbs(row_f32[i], out[i], 0.05);

    try std.testing.expect(parsed.hasTensor("test.q8"));
    try std.testing.expectEqual(@as(usize, 1), parsed.tensorCount());
    try std.testing.expectEqual(@as(u64, 32), parsed.totalParams());
    var stack_q8: [32]f32 = undefined;
    try std.testing.expectEqual(@as(usize, 32), try parsed.readIntoF32("test.q8", &stack_q8));
    try std.testing.expectError(error.BufferTooSmall, parsed.readIntoF32("test.q8", stack_q8[0..8]));

    // Invalid unaligned block size and mismatched payload length are rejected on write.
    try std.testing.expectError(error.InvalidArgument, writeToBytes(a, &.{}, &.{
        .{ .name = "bad.align", .ne = &.{ 30, 1 }, .qtype = .q8_0, .data = &q8_buf },
    }));
    try std.testing.expectError(error.InvalidArgument, writeToBytes(a, &.{}, &.{
        .{ .name = "bad.len", .ne = &.{ 32, 1 }, .qtype = .q8_0, .data = q8_buf[0..10] },
    }));
}
