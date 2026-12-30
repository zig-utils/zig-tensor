//! Preallocated Cross-Attention & Self-Attention KV-Caches for O(1)-per-step Whisper/Moonshine
//! autoregressive decoding, with beam-fork cloning and speculative-decoding rollback!
const std = @import("std");
const builtin = @import("builtin");

const VecLen: usize = if (builtin.cpu.arch == .x86_64) 8 else 4;

fn checkedTotal(n_layers: usize, cap: usize, d_model: usize) !usize {
    const lc = std.math.mul(usize, n_layers, cap) catch return error.Overflow;
    return std.math.mul(usize, lc, d_model) catch return error.Overflow;
}

/// Precomputed encoder cross-attention Keys and Values for all decoder layers.
/// Computed ONCE per audio chunk, reused across all decode steps and all beams.
/// Layout: `[layer][t_enc][d_model]`
pub const CrossKVCache = struct {
    n_layers: usize,
    max_enc_len: usize,
    d_model: usize,
    enc_len: usize = 0,
    k: []f32,
    v: []f32,

    pub fn init(allocator: std.mem.Allocator, n_layers: usize, max_enc_len: usize, d_model: usize) !CrossKVCache {
        const total = try checkedTotal(n_layers, max_enc_len, d_model);
        const k = try allocator.alloc(f32, total);
        errdefer allocator.free(k);
        const v = try allocator.alloc(f32, total);
        // Only the projected prefix is readable. Unused capacity is never cleared.
        return .{
            .n_layers = n_layers,
            .max_enc_len = max_enc_len,
            .d_model = d_model,
            .k = k,
            .v = v,
        };
    }

    pub fn deinit(self: *CrossKVCache, allocator: std.mem.Allocator) void {
        allocator.free(self.k);
        allocator.free(self.v);
        self.* = undefined;
    }

    pub fn reset(self: *CrossKVCache) void {
        self.enc_len = 0;
    }

    pub fn setEncLen(self: *CrossKVCache, new_len: usize) !void {
        if (new_len > self.max_enc_len) return error.CapacityExceeded;
        self.enc_len = new_len;
    }

    pub fn layerK(self: *const CrossKVCache, layer: usize) []f32 {
        const stride = self.max_enc_len * self.d_model;
        return self.k[layer * stride .. layer * stride + self.enc_len * self.d_model];
    }

    pub fn layerV(self: *const CrossKVCache, layer: usize) []f32 {
        const stride = self.max_enc_len * self.d_model;
        return self.v[layer * stride .. layer * stride + self.enc_len * self.d_model];
    }

    pub fn layerKFull(self: *const CrossKVCache, layer: usize) []f32 {
        const stride = self.max_enc_len * self.d_model;
        return self.k[layer * stride .. (layer + 1) * stride];
    }

    pub fn layerVFull(self: *const CrossKVCache, layer: usize) []f32 {
        const stride = self.max_enc_len * self.d_model;
        return self.v[layer * stride .. (layer + 1) * stride];
    }
};

/// Preallocated decoder self-attention Keys and Values across all decoder layers.
/// Layout: `[layer][pos][d_model]`
pub const SelfKVCache = struct {
    n_layers: usize,
    max_ctx: usize,
    d_model: usize,
    len: usize = 0,
    k: []f32,
    v: []f32,

    pub fn init(allocator: std.mem.Allocator, n_layers: usize, max_ctx: usize, d_model: usize) !SelfKVCache {
        const total = try checkedTotal(n_layers, max_ctx, d_model);
        const k = try allocator.alloc(f32, total);
        errdefer allocator.free(k);
        const v = try allocator.alloc(f32, total);
        // Only the projected prefix is readable. Unused capacity is never cleared.
        return .{
            .n_layers = n_layers,
            .max_ctx = max_ctx,
            .d_model = d_model,
            .k = k,
            .v = v,
        };
    }

    pub fn deinit(self: *SelfKVCache, allocator: std.mem.Allocator) void {
        allocator.free(self.k);
        allocator.free(self.v);
        self.* = undefined;
    }

    pub fn reset(self: *SelfKVCache) void {
        self.len = 0;
    }

    pub fn remaining(self: *const SelfKVCache) usize {
        return self.max_ctx - @min(self.len, self.max_ctx);
    }

    pub fn isFull(self: *const SelfKVCache) bool {
        return self.len >= self.max_ctx;
    }

    pub fn advance(self: *SelfKVCache, count: usize) !void {
        if (count > self.remaining()) return error.CapacityExceeded;
        self.len += count;
    }

    /// Instant O(1) rollback for speculative decoding draft rejection!
    pub fn truncate(self: *SelfKVCache, new_len: usize) void {
        self.len = @min(self.len, new_len);
    }

    /// Evict the oldest `drop_count` positions from the front of the cache across all layers,
    /// shifting `[drop_count..len)` left to `[0..len - drop_count)` for sliding-window streaming.
    pub fn shiftLeft(self: *SelfKVCache, drop_count: usize) void {
        if (drop_count == 0) return;
        if (drop_count >= self.len) {
            self.len = 0;
            return;
        }
        const keep = self.len - drop_count;
        const keep_elems = keep * self.d_model;
        const drop_elems = drop_count * self.d_model;
        const stride = self.max_ctx * self.d_model;
        for (0..self.n_layers) |l| {
            const base = l * stride;
            std.mem.copyForwards(f32, self.k[base .. base + keep_elems], self.k[base + drop_elems .. base + drop_elems + keep_elems]);
            std.mem.copyForwards(f32, self.v[base .. base + keep_elems], self.v[base + drop_elems .. base + drop_elems + keep_elems]);
        }
        self.len = keep;
    }

    pub fn memoryBytes(self: *const SelfKVCache) usize {
        return (self.k.len + self.v.len) * @sizeOf(f32);
    }

    /// Copy active prefix `[0..src.len)` into `self` for beam search branching.
    pub fn copyPrefixFrom(self: *SelfKVCache, src: *const SelfKVCache) void {
        std.debug.assert(self.n_layers == src.n_layers and self.d_model == src.d_model and src.len <= self.max_ctx);
        const active_floats = src.len * self.d_model;
        const dst_stride = self.max_ctx * self.d_model;
        const src_stride = src.max_ctx * src.d_model;
        for (0..self.n_layers) |l| {
            @memcpy(self.k[l * dst_stride .. l * dst_stride + active_floats], src.k[l * src_stride .. l * src_stride + active_floats]);
            @memcpy(self.v[l * dst_stride .. l * dst_stride + active_floats], src.v[l * src_stride .. l * src_stride + active_floats]);
        }
        self.len = src.len;
    }

    pub fn slotK(self: *SelfKVCache, layer: usize, pos: usize) []f32 {
        const off = (layer * self.max_ctx + pos) * self.d_model;
        return self.k[off .. off + self.d_model];
    }

    pub fn slotV(self: *SelfKVCache, layer: usize, pos: usize) []f32 {
        const off = (layer * self.max_ctx + pos) * self.d_model;
        return self.v[off .. off + self.d_model];
    }

    pub fn slotKRange(self: *SelfKVCache, layer: usize, pos: usize, count: usize) []f32 {
        const off = (layer * self.max_ctx + pos) * self.d_model;
        return self.k[off .. off + count * self.d_model];
    }

    pub fn slotVRange(self: *SelfKVCache, layer: usize, pos: usize, count: usize) []f32 {
        const off = (layer * self.max_ctx + pos) * self.d_model;
        return self.v[off .. off + count * self.d_model];
    }

    pub fn layerKPrefix(self: *const SelfKVCache, layer: usize, seq_len: usize) []const f32 {
        const base = layer * self.max_ctx * self.d_model;
        return self.k[base .. base + seq_len * self.d_model];
    }

    pub fn layerVPrefix(self: *const SelfKVCache, layer: usize, seq_len: usize) []const f32 {
        const base = layer * self.max_ctx * self.d_model;
        return self.v[base .. base + seq_len * self.d_model];
    }
};

fn convertF32ToF16(src: []const f32, dst: []f16) void {
    std.debug.assert(src.len == dst.len);
    var i: usize = 0;
    while (i + VecLen <= src.len) : (i += VecLen) {
        const vf: @Vector(VecLen, f32) = src[i..][0..VecLen].*;
        const vh: @Vector(VecLen, f16) = @floatCast(vf);
        dst[i..][0..VecLen].* = vh;
    }
    while (i < src.len) : (i += 1) dst[i] = @floatCast(src[i]);
}

fn convertF16ToF32(src: []const f16, dst: []f32) void {
    std.debug.assert(src.len == dst.len);
    var i: usize = 0;
    while (i + VecLen <= src.len) : (i += VecLen) {
        const vh: @Vector(VecLen, f16) = src[i..][0..VecLen].*;
        const vf: @Vector(VecLen, f32) = @floatCast(vh);
        dst[i..][0..VecLen].* = vf;
    }
    while (i < src.len) : (i += 1) dst[i] = @floatCast(src[i]);
}

/// Memory-efficient FP16 decoder self-attention KV-cache (2x lower RAM & bandwidth than `SelfKVCache`).
/// Layout: `[layer][pos][d_model]`
pub const SelfKVCacheF16 = struct {
    n_layers: usize,
    max_ctx: usize,
    d_model: usize,
    len: usize = 0,
    k: []f16,
    v: []f16,

    pub fn init(allocator: std.mem.Allocator, n_layers: usize, max_ctx: usize, d_model: usize) !SelfKVCacheF16 {
        const total = try checkedTotal(n_layers, max_ctx, d_model);
        const k = try allocator.alloc(f16, total);
        errdefer allocator.free(k);
        const v = try allocator.alloc(f16, total);
        return .{
            .n_layers = n_layers,
            .max_ctx = max_ctx,
            .d_model = d_model,
            .k = k,
            .v = v,
        };
    }

    pub fn deinit(self: *SelfKVCacheF16, allocator: std.mem.Allocator) void {
        allocator.free(self.k);
        allocator.free(self.v);
        self.* = undefined;
    }

    pub fn reset(self: *SelfKVCacheF16) void {
        self.len = 0;
    }

    pub fn remaining(self: *const SelfKVCacheF16) usize {
        return self.max_ctx - @min(self.len, self.max_ctx);
    }

    pub fn isFull(self: *const SelfKVCacheF16) bool {
        return self.len >= self.max_ctx;
    }

    pub fn advance(self: *SelfKVCacheF16, count: usize) !void {
        if (count > self.remaining()) return error.CapacityExceeded;
        self.len += count;
    }

    pub fn truncate(self: *SelfKVCacheF16, new_len: usize) void {
        self.len = @min(self.len, new_len);
    }

    pub fn shiftLeft(self: *SelfKVCacheF16, drop_count: usize) void {
        if (drop_count == 0) return;
        if (drop_count >= self.len) {
            self.len = 0;
            return;
        }
        const keep = self.len - drop_count;
        const keep_elems = keep * self.d_model;
        const drop_elems = drop_count * self.d_model;
        const stride = self.max_ctx * self.d_model;
        for (0..self.n_layers) |l| {
            const base = l * stride;
            std.mem.copyForwards(f16, self.k[base .. base + keep_elems], self.k[base + drop_elems .. base + drop_elems + keep_elems]);
            std.mem.copyForwards(f16, self.v[base .. base + keep_elems], self.v[base + drop_elems .. base + drop_elems + keep_elems]);
        }
        self.len = keep;
    }

    pub fn copyPrefixFrom(self: *SelfKVCacheF16, src: *const SelfKVCacheF16) void {
        std.debug.assert(self.n_layers == src.n_layers and self.d_model == src.d_model and src.len <= self.max_ctx);
        const active_elems = src.len * self.d_model;
        const dst_stride = self.max_ctx * self.d_model;
        const src_stride = src.max_ctx * src.d_model;
        for (0..self.n_layers) |l| {
            @memcpy(self.k[l * dst_stride .. l * dst_stride + active_elems], src.k[l * src_stride .. l * src_stride + active_elems]);
            @memcpy(self.v[l * dst_stride .. l * dst_stride + active_elems], src.v[l * src_stride .. l * src_stride + active_elems]);
        }
        self.len = src.len;
    }

    pub fn memoryBytes(self: *const SelfKVCacheF16) usize {
        return (self.k.len + self.v.len) * @sizeOf(f16);
    }

    pub fn slotK(self: *SelfKVCacheF16, layer: usize, pos: usize) []f16 {
        const off = (layer * self.max_ctx + pos) * self.d_model;
        return self.k[off .. off + self.d_model];
    }

    pub fn slotV(self: *SelfKVCacheF16, layer: usize, pos: usize) []f16 {
        const off = (layer * self.max_ctx + pos) * self.d_model;
        return self.v[off .. off + self.d_model];
    }

    pub fn layerKPrefix(self: *const SelfKVCacheF16, layer: usize, seq_len: usize) []const f16 {
        const base = layer * self.max_ctx * self.d_model;
        return self.k[base .. base + seq_len * self.d_model];
    }

    pub fn layerVPrefix(self: *const SelfKVCacheF16, layer: usize, seq_len: usize) []const f16 {
        const base = layer * self.max_ctx * self.d_model;
        return self.v[base .. base + seq_len * self.d_model];
    }

    /// Quantize and write one FP32 K/V step `[d_model]` into FP16 storage using SIMD.
    pub fn writeStepF32(self: *SelfKVCacheF16, layer: usize, pos: usize, k_f32: []const f32, v_f32: []const f32) void {
        convertF32ToF16(k_f32, self.slotK(layer, pos));
        convertF32ToF16(v_f32, self.slotV(layer, pos));
    }

    /// Dequantize prefix `[0..seq_len)` of `layer` from FP16 into caller FP32 scratch `[seq_len * d_model]`.
    pub fn readPrefixF32(self: *const SelfKVCacheF16, layer: usize, seq_len: usize, k_out: []f32, v_out: []f32) void {
        convertF16ToF32(self.layerKPrefix(layer, seq_len), k_out[0 .. seq_len * self.d_model]);
        convertF16ToF32(self.layerVPrefix(layer, seq_len), v_out[0 .. seq_len * self.d_model]);
    }
};

test "SelfKVCache copyPrefixFrom and truncate" {
    const a = std.testing.allocator;
    var c1 = try SelfKVCache.init(a, 2, 16, 4);
    defer c1.deinit(a);
    var c2 = try SelfKVCache.init(a, 2, 16, 4);
    defer c2.deinit(a);

    c1.slotK(0, 0)[0] = 3.5;
    c1.slotV(1, 2)[3] = -2.25;
    c1.len = 3;

    c2.copyPrefixFrom(&c1);
    try std.testing.expectEqual(@as(usize, 3), c2.len);
    try std.testing.expectEqual(@as(f32, 3.5), c2.slotK(0, 0)[0]);
    try std.testing.expectEqual(@as(f32, -2.25), c2.slotV(1, 2)[3]);

    c2.truncate(1);
    try std.testing.expectEqual(@as(usize, 1), c2.len);
    try std.testing.expectEqual(@as(usize, 15), c2.remaining());
    try std.testing.expect(!c2.isFull());
    try c2.advance(15);
    try std.testing.expect(c2.isFull());
    try std.testing.expectError(error.CapacityExceeded, c2.advance(1));

    var cross = try CrossKVCache.init(a, 2, 8, 4);
    defer cross.deinit(a);
    try cross.setEncLen(5);
    try std.testing.expectEqual(@as(usize, 20), cross.layerK(0).len);
    try std.testing.expectError(error.CapacityExceeded, cross.setEncLen(9));
    cross.reset();
    try std.testing.expectEqual(@as(usize, 0), cross.enc_len);
}

test "SelfKVCache shiftLeft and SelfKVCacheF16 round-trip" {
    const a = std.testing.allocator;
    var c = try SelfKVCache.init(a, 2, 8, 5);
    defer c.deinit(a);

    for (0..5) |pos| {
        for (0..2) |l| {
            for (0..5) |d| {
                c.slotK(l, pos)[d] = @as(f32, @floatFromInt(l * 100 + pos * 10 + d));
                c.slotV(l, pos)[d] = -@as(f32, @floatFromInt(l * 100 + pos * 10 + d));
            }
        }
    }
    try c.advance(5);
    c.shiftLeft(2);
    try std.testing.expectEqual(@as(usize, 3), c.len);
    for (0..3) |pos| {
        for (0..2) |l| {
            for (0..5) |d| {
                const want = @as(f32, @floatFromInt(l * 100 + (pos + 2) * 10 + d));
                try std.testing.expectEqual(want, c.slotK(l, pos)[d]);
                try std.testing.expectEqual(-want, c.slotV(l, pos)[d]);
            }
        }
    }
    c.shiftLeft(10);
    try std.testing.expectEqual(@as(usize, 0), c.len);

    // FP16 KV-cache uses exactly half the bytes and round-trips SIMD f32 <-> f16
    var f16c = try SelfKVCacheF16.init(a, 2, 8, 9);
    defer f16c.deinit(a);
    try std.testing.expectEqual(@as(usize, 2 * 8 * 9 * 2 * @sizeOf(f16)), f16c.memoryBytes());

    const k0 = [_]f32{ 0.5, -1.25, 2.0, 0.125, -0.75, 3.5, 0.0, 1.0, -4.0 };
    const v0 = [_]f32{ -0.5, 1.25, -2.0, -0.125, 0.75, -3.5, 0.25, -1.0, 4.0 };
    const k1 = [_]f32{ 1.5, 2.5, -0.5, 0.25, 0.5, -1.5, 2.25, -3.0, 0.75 };
    const v1 = [_]f32{ -1.5, -2.5, 0.5, -0.25, -0.5, 1.5, -2.25, 3.0, -0.75 };
    f16c.writeStepF32(1, 0, &k0, &v0);
    f16c.writeStepF32(1, 1, &k1, &v1);
    try f16c.advance(2);

    var f16_copy = try SelfKVCacheF16.init(a, 2, 8, 9);
    defer f16_copy.deinit(a);
    f16_copy.copyPrefixFrom(&f16c);
    try std.testing.expectEqual(@as(usize, 2), f16_copy.len);

    var k_out: [18]f32 = undefined;
    var v_out: [18]f32 = undefined;
    f16_copy.readPrefixF32(1, 2, &k_out, &v_out);
    for (0..9) |i| {
        try std.testing.expectApproxEqAbs(k0[i], k_out[i], 1e-3);
        try std.testing.expectApproxEqAbs(v0[i], v_out[i], 1e-3);
        try std.testing.expectApproxEqAbs(k1[i], k_out[9 + i], 1e-3);
        try std.testing.expectApproxEqAbs(v1[i], v_out[9 + i], 1e-3);
    }

    f16_copy.shiftLeft(1);
    try std.testing.expectEqual(@as(usize, 1), f16_copy.len);
    f16_copy.readPrefixF32(1, 1, k_out[0..9], v_out[0..9]);
    for (0..9) |i| {
        try std.testing.expectApproxEqAbs(k1[i], k_out[i], 1e-3);
        try std.testing.expectApproxEqAbs(v1[i], v_out[i], 1e-3);
    }

    try std.testing.expectError(error.Overflow, SelfKVCacheF16.init(a, std.math.maxInt(usize), 2, 2));
}

fn quantizeVecQ8(src: []const f32, dst: []i8) f32 {
    std.debug.assert(src.len == dst.len);
    if (src.len == 0) return 0.0;
    var amax_v: @Vector(VecLen, f32) = @splat(0.0);
    var i: usize = 0;
    while (i + VecLen <= src.len) : (i += VecLen) {
        const vf: @Vector(VecLen, f32) = src[i..][0..VecLen].*;
        amax_v = @max(amax_v, @abs(vf));
    }
    var amax: f32 = @reduce(.Max, amax_v);
    while (i < src.len) : (i += 1) amax = @max(amax, @abs(src[i]));
    if (amax == 0.0 or !std.math.isFinite(amax)) {
        @memset(dst, 0);
        return 0.0;
    }
    const scale = amax / 127.0;
    const inv_scale = 127.0 / amax;
    const isv: @Vector(VecLen, f32) = @splat(inv_scale);
    const lo: @Vector(VecLen, f32) = @splat(-127.0);
    const hi: @Vector(VecLen, f32) = @splat(127.0);
    i = 0;
    while (i + VecLen <= src.len) : (i += VecLen) {
        const vf: @Vector(VecLen, f32) = src[i..][0..VecLen].*;
        const qf = @min(hi, @max(lo, @round(vf * isv)));
        const qi: @Vector(VecLen, i8) = @intFromFloat(qf);
        dst[i..][0..VecLen].* = qi;
    }
    while (i < src.len) : (i += 1) {
        dst[i] = @intFromFloat(std.math.clamp(@round(src[i] * inv_scale), -127.0, 127.0));
    }
    return scale;
}

fn dequantizeVecQ8(src: []const i8, scale: f32, dst: []f32) void {
    std.debug.assert(src.len == dst.len);
    const sv: @Vector(VecLen, f32) = @splat(scale);
    var i: usize = 0;
    while (i + VecLen <= src.len) : (i += VecLen) {
        const qi: @Vector(VecLen, i8) = src[i..][0..VecLen].*;
        const qf: @Vector(VecLen, f32) = @floatFromInt(qi);
        dst[i..][0..VecLen].* = qf * sv;
    }
    while (i < src.len) : (i += 1) dst[i] = @as(f32, @floatFromInt(src[i])) * scale;
}

/// Ultra-compact INT8 per-token symmetric quantized self-attention KV-cache (~4x lower RAM than FP32,
/// ~2x lower than FP16) for long-context decoding on memory-constrained hosts.
pub const SelfKVCacheQ8 = struct {
    n_layers: usize,
    max_ctx: usize,
    d_model: usize,
    len: usize = 0,
    k_q: []i8,
    v_q: []i8,
    k_scale: []f32,
    v_scale: []f32,

    pub fn init(allocator: std.mem.Allocator, n_layers: usize, max_ctx: usize, d_model: usize) !SelfKVCacheQ8 {
        const total = try checkedTotal(n_layers, max_ctx, d_model);
        const total_slots = std.math.mul(usize, n_layers, max_ctx) catch return error.Overflow;
        const k_q = try allocator.alloc(i8, total);
        errdefer allocator.free(k_q);
        const v_q = try allocator.alloc(i8, total);
        errdefer allocator.free(v_q);
        const k_scale = try allocator.alloc(f32, total_slots);
        errdefer allocator.free(k_scale);
        const v_scale = try allocator.alloc(f32, total_slots);
        return .{
            .n_layers = n_layers,
            .max_ctx = max_ctx,
            .d_model = d_model,
            .k_q = k_q,
            .v_q = v_q,
            .k_scale = k_scale,
            .v_scale = v_scale,
        };
    }

    pub fn deinit(self: *SelfKVCacheQ8, allocator: std.mem.Allocator) void {
        allocator.free(self.k_q);
        allocator.free(self.v_q);
        allocator.free(self.k_scale);
        allocator.free(self.v_scale);
        self.* = undefined;
    }

    pub fn reset(self: *SelfKVCacheQ8) void {
        self.len = 0;
    }

    pub fn remaining(self: *const SelfKVCacheQ8) usize {
        return self.max_ctx - @min(self.len, self.max_ctx);
    }

    pub fn isFull(self: *const SelfKVCacheQ8) bool {
        return self.len >= self.max_ctx;
    }

    pub fn advance(self: *SelfKVCacheQ8, count: usize) !void {
        if (count > self.remaining()) return error.CapacityExceeded;
        self.len += count;
    }

    pub fn truncate(self: *SelfKVCacheQ8, new_len: usize) void {
        self.len = @min(self.len, new_len);
    }

    pub fn shiftLeft(self: *SelfKVCacheQ8, drop_count: usize) void {
        if (drop_count == 0) return;
        if (drop_count >= self.len) {
            self.len = 0;
            return;
        }
        const keep = self.len - drop_count;
        const keep_elems = keep * self.d_model;
        const drop_elems = drop_count * self.d_model;
        const stride = self.max_ctx * self.d_model;
        for (0..self.n_layers) |l| {
            const base = l * stride;
            std.mem.copyForwards(i8, self.k_q[base .. base + keep_elems], self.k_q[base + drop_elems .. base + drop_elems + keep_elems]);
            std.mem.copyForwards(i8, self.v_q[base .. base + keep_elems], self.v_q[base + drop_elems .. base + drop_elems + keep_elems]);
            const sbase = l * self.max_ctx;
            std.mem.copyForwards(f32, self.k_scale[sbase .. sbase + keep], self.k_scale[sbase + drop_count .. sbase + drop_count + keep]);
            std.mem.copyForwards(f32, self.v_scale[sbase .. sbase + keep], self.v_scale[sbase + drop_count .. sbase + drop_count + keep]);
        }
        self.len = keep;
    }

    pub fn copyPrefixFrom(self: *SelfKVCacheQ8, src: *const SelfKVCacheQ8) void {
        std.debug.assert(self.n_layers == src.n_layers and self.d_model == src.d_model and src.len <= self.max_ctx);
        const active_elems = src.len * self.d_model;
        const dst_stride = self.max_ctx * self.d_model;
        const src_stride = src.max_ctx * src.d_model;
        for (0..self.n_layers) |l| {
            @memcpy(self.k_q[l * dst_stride .. l * dst_stride + active_elems], src.k_q[l * src_stride .. l * src_stride + active_elems]);
            @memcpy(self.v_q[l * dst_stride .. l * dst_stride + active_elems], src.v_q[l * src_stride .. l * src_stride + active_elems]);
            @memcpy(self.k_scale[l * self.max_ctx .. l * self.max_ctx + src.len], src.k_scale[l * src.max_ctx .. l * src.max_ctx + src.len]);
            @memcpy(self.v_scale[l * self.max_ctx .. l * self.max_ctx + src.len], src.v_scale[l * src.max_ctx .. l * src.max_ctx + src.len]);
        }
        self.len = src.len;
    }

    pub fn memoryBytes(self: *const SelfKVCacheQ8) usize {
        return self.k_q.len + self.v_q.len + (self.k_scale.len + self.v_scale.len) * @sizeOf(f32);
    }

    pub fn writeStepF32(self: *SelfKVCacheQ8, layer: usize, pos: usize, k_f32: []const f32, v_f32: []const f32) void {
        const slot = layer * self.max_ctx + pos;
        const off = slot * self.d_model;
        self.k_scale[slot] = quantizeVecQ8(k_f32[0..self.d_model], self.k_q[off .. off + self.d_model]);
        self.v_scale[slot] = quantizeVecQ8(v_f32[0..self.d_model], self.v_q[off .. off + self.d_model]);
    }

    pub fn readPrefixF32(self: *const SelfKVCacheQ8, layer: usize, seq_len: usize, k_out: []f32, v_out: []f32) void {
        const slot_base = layer * self.max_ctx;
        for (0..seq_len) |pos| {
            const slot = slot_base + pos;
            const src_off = slot * self.d_model;
            const dst_off = pos * self.d_model;
            dequantizeVecQ8(self.k_q[src_off .. src_off + self.d_model], self.k_scale[slot], k_out[dst_off .. dst_off + self.d_model]);
            dequantizeVecQ8(self.v_q[src_off .. src_off + self.d_model], self.v_scale[slot], v_out[dst_off .. dst_off + self.d_model]);
        }
    }
};

test "SelfKVCacheQ8 quantize/dequantize, shiftLeft, copyPrefixFrom, and memory savings" {
    const a = std.testing.allocator;
    var q8c = try SelfKVCacheQ8.init(a, 2, 16, 64);
    defer q8c.deinit(a);
    var f32c = try SelfKVCache.init(a, 2, 16, 64);
    defer f32c.deinit(a);
    try std.testing.expect(q8c.memoryBytes() * 3 < f32c.memoryBytes());

    var k0: [64]f32 = undefined;
    var v0: [64]f32 = undefined;
    var k1: [64]f32 = undefined;
    var v1: [64]f32 = undefined;
    for (0..64) |i| {
        const x = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 32)) * 0.05;
        k0[i] = x;
        v0[i] = -x * 0.5;
        k1[i] = x * 1.2 + 0.3;
        v1[i] = x * 0.25 - 0.8;
    }
    q8c.writeStepF32(1, 0, &k0, &v0);
    q8c.writeStepF32(1, 1, &k1, &v1);
    try q8c.advance(2);

    var copy = try SelfKVCacheQ8.init(a, 2, 16, 64);
    defer copy.deinit(a);
    copy.copyPrefixFrom(&q8c);

    var ko: [128]f32 = undefined;
    var vo: [128]f32 = undefined;
    copy.readPrefixF32(1, 2, &ko, &vo);
    for (0..64) |i| {
        try std.testing.expectApproxEqAbs(k0[i], ko[i], 0.02);
        try std.testing.expectApproxEqAbs(v0[i], vo[i], 0.02);
        try std.testing.expectApproxEqAbs(k1[i], ko[64 + i], 0.03);
        try std.testing.expectApproxEqAbs(v1[i], vo[64 + i], 0.02);
    }

    copy.shiftLeft(1);
    try std.testing.expectEqual(@as(usize, 1), copy.len);
    copy.readPrefixF32(1, 1, ko[0..64], vo[0..64]);
    for (0..64) |i| try std.testing.expectApproxEqAbs(k1[i], ko[i], 0.03);
}
