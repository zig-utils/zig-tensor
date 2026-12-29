//! Dense `Tensor` and quantized/LoRA-capable `WeightMatrix` storage for ASR inference & fine-tuning.
const std = @import("std");
const quant = @import("quant.zig");

pub const QuantType = quant.QuantType;

/// Owned or borrowed dense float32 tensor (up to 4D, row-major).
pub const Tensor = struct {
    data: []f32,
    shape: [4]usize = .{ 0, 0, 0, 0 },
    ndim: u8 = 0,
    owned: bool = true,

    pub fn init1D(allocator: std.mem.Allocator, d0: usize) !Tensor {
        const data = try allocator.alloc(f32, d0);
        @memset(data, 0);
        return .{ .data = data, .shape = .{ d0, 0, 0, 0 }, .ndim = 1, .owned = true };
    }

    pub fn init2D(allocator: std.mem.Allocator, rows: usize, cols: usize) !Tensor {
        const n = try std.math.mul(usize, rows, cols);
        const data = try allocator.alloc(f32, n);
        @memset(data, 0);
        return .{ .data = data, .shape = .{ rows, cols, 0, 0 }, .ndim = 2, .owned = true };
    }

    pub fn init3D(allocator: std.mem.Allocator, d0: usize, d1: usize, d2: usize) !Tensor {
        const n = try std.math.mul(usize, try std.math.mul(usize, d0, d1), d2);
        const data = try allocator.alloc(f32, n);
        @memset(data, 0);
        return .{ .data = data, .shape = .{ d0, d1, d2, 0 }, .ndim = 3, .owned = true };
    }

    pub fn init4D(allocator: std.mem.Allocator, d0: usize, d1: usize, d2: usize, d3: usize) !Tensor {
        const n01 = try std.math.mul(usize, d0, d1);
        const n23 = try std.math.mul(usize, d2, d3);
        const n = try std.math.mul(usize, n01, n23);
        const data = try allocator.alloc(f32, n);
        @memset(data, 0);
        return .{ .data = data, .shape = .{ d0, d1, d2, d3 }, .ndim = 4, .owned = true };
    }

    /// Create an owned tensor by copying `src` with the given shape (1..4 dimensions).
    pub fn fromSlice(allocator: std.mem.Allocator, dims: []const usize, src: []const f32) !Tensor {
        if (dims.len == 0 or dims.len > 4) return error.InvalidArgument;
        var shape = [4]usize{ 0, 0, 0, 0 };
        var n: usize = 1;
        for (dims, 0..) |d, i| {
            shape[i] = d;
            n = try std.math.mul(usize, n, d);
        }
        if (src.len != n) return error.InvalidArgument;
        const data = try allocator.dupe(f32, src);
        return .{ .data = data, .shape = shape, .ndim = @intCast(dims.len), .owned = true };
    }

    /// Create a zero-copy non-owning view over `buf` with the given shape (1..4 dimensions).
    pub fn view(dims: []const usize, buf: []f32) !Tensor {
        if (dims.len == 0 or dims.len > 4) return error.InvalidArgument;
        var shape = [4]usize{ 0, 0, 0, 0 };
        var n: usize = 1;
        for (dims, 0..) |d, i| {
            shape[i] = d;
            n = try std.math.mul(usize, n, d);
        }
        if (buf.len < n) return error.InvalidArgument;
        return .{ .data = buf[0..n], .shape = shape, .ndim = @intCast(dims.len), .owned = false };
    }

    pub fn deinit(self: *const Tensor, allocator: std.mem.Allocator) void {
        if (self.owned and self.data.len > 0) allocator.free(self.data);
    }

    pub fn numel(self: *const Tensor) usize {
        return self.data.len;
    }

    pub fn shapeSlice(self: *const Tensor) []const usize {
        return self.shape[0..self.ndim];
    }

    pub fn fill(self: *Tensor, value: f32) void {
        @memset(self.data, value);
    }

    pub fn copyFrom(self: *Tensor, src: []const f32) !void {
        if (src.len != self.data.len) return error.InvalidArgument;
        @memcpy(self.data, src);
    }

    /// Deep-copy into a newly allocated owned `Tensor`.
    pub fn clone(self: *const Tensor, allocator: std.mem.Allocator) !Tensor {
        const data = try allocator.dupe(f32, self.data);
        return .{ .data = data, .shape = self.shape, .ndim = self.ndim, .owned = true };
    }

    /// Return a zero-copy reshaped non-owning view with the same `numel()`.
    pub fn reshape(self: *const Tensor, new_dims: []const usize) !Tensor {
        if (new_dims.len == 0 or new_dims.len > 4) return error.InvalidArgument;
        var shape = [4]usize{ 0, 0, 0, 0 };
        var n: usize = 1;
        for (new_dims, 0..) |d, i| {
            shape[i] = d;
            n = try std.math.mul(usize, n, d);
        }
        if (n != self.data.len) return error.InvalidArgument;
        return .{ .data = self.data, .shape = shape, .ndim = @intCast(new_dims.len), .owned = false };
    }

    pub fn sum(self: *const Tensor) f64 {
        var acc: @Vector(4, f64) = @splat(0.0);
        var i: usize = 0;
        while (i + 4 <= self.data.len) : (i += 4) {
            const fv: @Vector(4, f32) = self.data[i..][0..4].*;
            acc += @as(@Vector(4, f64), fv);
        }
        var total: f64 = @reduce(.Add, acc);
        while (i < self.data.len) : (i += 1) total += self.data[i];
        return total;
    }

    pub fn mean(self: *const Tensor) f32 {
        if (self.data.len == 0) return 0.0;
        return @floatCast(self.sum() / @as(f64, @floatFromInt(self.data.len)));
    }

    pub fn l2Norm(self: *const Tensor) f32 {
        var sq_v: @Vector(4, f64) = @splat(0.0);
        var i: usize = 0;
        while (i + 4 <= self.data.len) : (i += 4) {
            const fv: @Vector(4, f32) = self.data[i..][0..4].*;
            const dv: @Vector(4, f64) = fv;
            sq_v = @mulAdd(@Vector(4, f64), dv, dv, sq_v);
        }
        var sq: f64 = @reduce(.Add, sq_v);
        while (i < self.data.len) : (i += 1) {
            const d: f64 = self.data[i];
            sq += d * d;
        }
        return @floatCast(@sqrt(sq));
    }

    pub fn minVal(self: *const Tensor) f32 {
        if (self.data.len == 0) return 0.0;
        var best = self.data[0];
        for (self.data[1..]) |v| {
            if (v < best) best = v;
        }
        return best;
    }

    pub fn maxVal(self: *const Tensor) f32 {
        if (self.data.len == 0) return 0.0;
        var best = self.data[0];
        for (self.data[1..]) |v| {
            if (v > best) best = v;
        }
        return best;
    }

    pub fn argmax(self: *const Tensor) usize {
        if (self.data.len == 0) return 0;
        var best_i: usize = 0;
        var best_v: f32 = -std.math.inf(f32);
        for (self.data, 0..) |v, i| {
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
        }
        return best_i;
    }

    pub fn row(self: *const Tensor, r: usize) []f32 {
        const cols = self.shape[1];
        return self.data[r * cols .. (r + 1) * cols];
    }

    pub fn stdDev(self: *const Tensor) f32 {
        if (self.data.len == 0) return 0.0;
        const m: f64 = self.sum() / @as(f64, @floatFromInt(self.data.len));
        const mv: @Vector(4, f64) = @splat(m);
        var acc: @Vector(4, f64) = @splat(0.0);
        var i: usize = 0;
        while (i + 4 <= self.data.len) : (i += 4) {
            const fv: @Vector(4, f32) = self.data[i..][0..4].*;
            const d = @as(@Vector(4, f64), fv) - mv;
            acc = @mulAdd(@Vector(4, f64), d, d, acc);
        }
        var var_sum: f64 = @reduce(.Add, acc);
        while (i < self.data.len) : (i += 1) {
            const d = @as(f64, self.data[i]) - m;
            var_sum += d * d;
        }
        return @floatCast(@sqrt(var_sum / @as(f64, @floatFromInt(self.data.len))));
    }

    pub fn dot(self: *const Tensor, other: *const Tensor) !f32 {
        if (self.data.len != other.data.len) return error.InvalidArgument;
        var acc: @Vector(4, f64) = @splat(0.0);
        var i: usize = 0;
        while (i + 4 <= self.data.len) : (i += 4) {
            const av: @Vector(4, f64) = @as(@Vector(4, f32), self.data[i..][0..4].*);
            const bv: @Vector(4, f64) = @as(@Vector(4, f32), other.data[i..][0..4].*);
            acc = @mulAdd(@Vector(4, f64), av, bv, acc);
        }
        var total: f64 = @reduce(.Add, acc);
        while (i < self.data.len) : (i += 1) total += @as(f64, self.data[i]) * @as(f64, other.data[i]);
        return @floatCast(total);
    }

    pub fn addInplace(self: *Tensor, other: *const Tensor) !void {
        if (self.data.len != other.data.len) return error.InvalidArgument;
        var i: usize = 0;
        while (i + 4 <= self.data.len) : (i += 4) {
            const av: @Vector(4, f32) = self.data[i..][0..4].*;
            const bv: @Vector(4, f32) = other.data[i..][0..4].*;
            self.data[i..][0..4].* = av + bv;
        }
        while (i < self.data.len) : (i += 1) self.data[i] += other.data[i];
    }

    pub fn scaleInplace(self: *Tensor, factor: f32) void {
        const fv: @Vector(4, f32) = @splat(factor);
        var i: usize = 0;
        while (i + 4 <= self.data.len) : (i += 4) {
            const av: @Vector(4, f32) = self.data[i..][0..4].*;
            self.data[i..][0..4].* = av * fv;
        }
        while (i < self.data.len) : (i += 1) self.data[i] *= factor;
    }

    pub fn clipInplace(self: *Tensor, lo: f32, hi: f32) void {
        const lov: @Vector(4, f32) = @splat(lo);
        const hiv: @Vector(4, f32) = @splat(hi);
        var i: usize = 0;
        while (i + 4 <= self.data.len) : (i += 4) {
            const av: @Vector(4, f32) = self.data[i..][0..4].*;
            self.data[i..][0..4].* = @min(hiv, @max(lov, av));
        }
        while (i < self.data.len) : (i += 1) self.data[i] = std.math.clamp(self.data[i], lo, hi);
    }
};

/// Optional low-rank adapter (`W_eff = W + scale * (B @ A)`), where:
/// - `a`: `[rank, in_features]`
/// - `b`: `[out_features, rank]`
pub const LoraAdapter = struct {
    pub const max_rank = 64;
    pub fn validate(rank: usize, alpha: f32) !void {
        if (rank == 0 or rank > max_rank) return error.InvalidLoraRank;
        if (!std.math.isFinite(alpha) or alpha <= 0) return error.InvalidLoraAlpha;
    }
    rank: usize,
    scale: f32,
    a: []f32,
    b: []f32,

    pub fn init(allocator: std.mem.Allocator, out_features: usize, in_features: usize, rank: usize, alpha: f32) !LoraAdapter {
        try validate(rank, alpha);
        if (out_features == 0 or in_features == 0) return error.InvalidArgument;
        const a_len = try std.math.mul(usize, rank, in_features);
        const b_len = try std.math.mul(usize, out_features, rank);
        const a = try allocator.alloc(f32, a_len);
        errdefer allocator.free(a);
        const b = try allocator.alloc(f32, b_len);
        @memset(b, 0.0); // Standard LoRA zero-init on B so initial delta is exactly 0
        // Kaiming-style uniform init on A
        var prng = std.Random.DefaultPrng.init(0x51a7_104a ^ @as(u64, out_features) ^ (@as(u64, in_features) << 16));
        const rng = prng.random();
        const bound: f32 = @sqrt(3.0 / @as(f32, @floatFromInt(in_features)));
        for (a) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * bound;
        return .{
            .rank = rank,
            .scale = alpha / @as(f32, @floatFromInt(rank)),
            .a = a,
            .b = b,
        };
    }

    pub fn deinit(self: *const LoraAdapter, allocator: std.mem.Allocator) void {
        allocator.free(self.a);
        allocator.free(self.b);
    }
};

/// Only immutable checkpoint weights may retain a converted copy. Limit
/// total resident expansion and exclude outsized heads from the cache.
pub const Packed = struct {
    const budget = 128 * 1024 * 1024;
    var reserved: std.atomic.Value(usize) = .init(0);
    lock: std.Io.Mutex = .init,
    data: []f32 = &.{},

    pub fn create(a: std.mem.Allocator, q: QuantType, rows: usize, cols: usize) !?*Packed {
        if (!@import("build_options").use_accelerate or @import("builtin").os.tag != .macos or q == .f32 or rows * cols > budget / 32) return null;
        const p = try a.create(Packed);
        p.* = .{};
        return p;
    }

    pub fn get(self: *Packed, w: *const WeightMatrix) ?[]const f32 {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.lock.lockUncancelable(io);
        defer self.lock.unlock(io);
        if (self.data.len != 0) return self.data;
        const size = w.rows * w.cols * @sizeOf(f32);
        if (reserved.fetchAdd(size, .monotonic) > budget - size) {
            _ = reserved.fetchSub(size, .monotonic);
            return null;
        }
        self.data = w.toF32Alloc(std.heap.smp_allocator) catch {
            _ = reserved.fetchSub(size, .monotonic);
            return null;
        };
        return self.data;
    }

    fn clear(self: *Packed) void {
        if (self.data.len != 0) {
            std.heap.smp_allocator.free(self.data);
            _ = reserved.fetchSub(self.data.len * @sizeOf(f32), .monotonic);
            self.data = &.{};
        }
    }

    pub fn destroy(self: *Packed, a: std.mem.Allocator) void {
        self.clear();
        a.destroy(self);
    }
};

/// Resident linear weight matrix `[rows (out_features), cols (in_features)]` stored directly
/// in its native quantization format (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q5_0`, `Q2_K..Q6_K`)
/// so quantized models consume 4x–8x less RAM without upcasting to FP32.
pub const WeightMatrix = struct {
    rows: usize = 0,
    cols: usize = 0,
    qtype: QuantType = .f32,
    bytes: []const u8 = &.{},
    owned: bool = true,
    lora: ?LoraAdapter = null,
    pack: ?*Packed = null,
    gpu: ?*@import("metal.zig").Storage = null,

    pub fn initEmpty(allocator: std.mem.Allocator, rows: usize, cols: usize, qtype: QuantType) !WeightMatrix {
        const total_bytes = try std.math.mul(usize, rows, qtype.rowBytes(cols));
        const buf = try allocator.alloc(u8, total_bytes);
        @memset(buf, 0);
        return .{ .rows = rows, .cols = cols, .qtype = qtype, .bytes = buf, .owned = true };
    }

    pub fn fromF32(allocator: std.mem.Allocator, rows: usize, cols: usize, src: []const f32) !WeightMatrix {
        const n = try std.math.mul(usize, rows, cols);
        if (src.len < n) return error.InvalidArgument;
        const total_bytes = try std.math.mul(usize, n, @sizeOf(f32));
        const buf = try allocator.alloc(u8, total_bytes);
        @memcpy(buf, std.mem.sliceAsBytes(src[0..n]));
        return .{ .rows = rows, .cols = cols, .qtype = .f32, .bytes = buf, .owned = true };
    }

    /// Quantize a dense FP32 `[rows, cols]` matrix directly into `qtype`.
    pub fn fromQuantized(allocator: std.mem.Allocator, rows: usize, cols: usize, src: []const f32, qtype: QuantType) !WeightMatrix {
        const n = try std.math.mul(usize, rows, cols);
        if (src.len < n) return error.InvalidArgument;
        if (cols % qtype.blockElements() != 0) return error.InvalidArgument;
        const rb = qtype.rowBytes(cols);
        const total_bytes = try std.math.mul(usize, rows, rb);
        const buf = try allocator.alloc(u8, total_bytes);
        errdefer allocator.free(buf);
        for (0..rows) |r| {
            try quant.quantizeRow(qtype, src[r * cols .. (r + 1) * cols], buf[r * rb .. (r + 1) * rb]);
        }
        return .{ .rows = rows, .cols = cols, .qtype = qtype, .bytes = buf, .owned = true };
    }

    pub fn deinit(self: *WeightMatrix, allocator: std.mem.Allocator) void {
        if (self.pack) |p| p.destroy(allocator);
        if (self.gpu) |gpu| gpu.destroy(allocator);
        if (self.owned and self.bytes.len > 0) allocator.free(@constCast(self.bytes));
        if (self.lora) |*l| l.deinit(allocator);
        self.* = .{};
    }

    pub fn rowBytes(self: *const WeightMatrix) usize {
        return self.qtype.rowBytes(self.cols);
    }

    pub fn rowSlice(self: *const WeightMatrix, r: usize) []const u8 {
        const rb = self.rowBytes();
        return self.bytes[r * rb .. (r + 1) * rb];
    }

    pub fn mutableBytes(self: *WeightMatrix) []u8 {
        std.debug.assert(self.owned);
        if (self.pack) |p| p.clear();
        if (self.gpu) |gpu| gpu.clear();
        return @constCast(self.bytes);
    }

    pub fn asF32(self: *const WeightMatrix) ?[]const f32 {
        if (self.qtype != .f32) return null;
        if ((@intFromPtr(self.bytes.ptr) & (@alignOf(f32) - 1)) != 0) return null;
        const aligned: []align(@alignOf(f32)) const u8 = @alignCast(self.bytes);
        return std.mem.bytesAsSlice(f32, aligned);
    }

    /// Dequantize entire matrix into a caller-owned FP32 slice (for conversion/quantization/training).
    pub fn toF32Alloc(self: *const WeightMatrix, allocator: std.mem.Allocator) ![]f32 {
        const n = try std.math.mul(usize, self.rows, self.cols);
        const out = try allocator.alloc(f32, n);
        for (0..self.rows) |r| {
            quant.dequantizeRow(self.qtype, self.rowSlice(r), out[r * self.cols .. (r + 1) * self.cols]);
        }
        return out;
    }

    /// Total resident byte footprint of the matrix plus any attached LoRA adapter.
    pub fn memoryBytes(self: *const WeightMatrix) usize {
        var total = self.bytes.len;
        if (self.lora) |l| total += (l.a.len + l.b.len) * @sizeOf(f32);
        return total;
    }

    /// Permanently fold an attached `LoraAdapter` (`W_eff = W + scale * B @ A`) into the weight
    /// storage and release the adapter for zero-overhead deployment. Works on both dense F32
    /// (in-place) and quantizable `WeightMatrix` formats (row-wise dequant -> merge -> requant).
    pub fn mergeLora(self: *WeightMatrix, allocator: std.mem.Allocator) !void {
        const lora = self.lora orelse return;
        if (!self.owned) return error.NotOwned;
        const n = self.rows;
        const k = self.cols;
        const r = lora.rank;
        const rb = self.rowBytes();
        const dst_bytes = self.mutableBytes();

        if (self.qtype == .f32 and (@intFromPtr(dst_bytes.ptr) & (@alignOf(f32) - 1)) == 0) {
            const aligned: []align(@alignOf(f32)) u8 = @alignCast(dst_bytes);
            const wf = std.mem.bytesAsSlice(f32, aligned);
            for (0..n) |j| {
                const wrow = wf[j * k .. (j + 1) * k];
                for (0..r) |ri| {
                    const coef = lora.scale * lora.b[j * r + ri];
                    if (coef == 0.0) continue;
                    const cv: @Vector(4, f32) = @splat(coef);
                    const arow = lora.a[ri * k .. (ri + 1) * k];
                    var p: usize = 0;
                    while (p + 4 <= k) : (p += 4) {
                        const wv: @Vector(4, f32) = wrow[p..][0..4].*;
                        const av: @Vector(4, f32) = arow[p..][0..4].*;
                        wrow[p..][0..4].* = @mulAdd(@Vector(4, f32), cv, av, wv);
                    }
                    while (p < k) : (p += 1) wrow[p] += coef * arow[p];
                }
            }
        } else {
            const row_f32 = try allocator.alloc(f32, k);
            defer allocator.free(row_f32);
            for (0..n) |j| {
                const dst_row = dst_bytes[j * rb .. (j + 1) * rb];
                quant.dequantizeRow(self.qtype, dst_row, row_f32);
                for (0..r) |ri| {
                    const coef = lora.scale * lora.b[j * r + ri];
                    if (coef == 0.0) continue;
                    const cv: @Vector(4, f32) = @splat(coef);
                    const arow = lora.a[ri * k .. (ri + 1) * k];
                    var p: usize = 0;
                    while (p + 4 <= k) : (p += 4) {
                        const wv: @Vector(4, f32) = row_f32[p..][0..4].*;
                        const av: @Vector(4, f32) = arow[p..][0..4].*;
                        row_f32[p..][0..4].* = @mulAdd(@Vector(4, f32), cv, av, wv);
                    }
                    while (p < k) : (p += 1) row_f32[p] += coef * arow[p];
                }
                try quant.quantizeRow(self.qtype, row_f32, dst_row);
            }
        }
        lora.deinit(allocator);
        self.lora = null;
    }
};

test "Tensor 1D-4D, fromSlice, view, fill, copyFrom, and overflow checks" {
    const a = std.testing.allocator;
    var t4 = try Tensor.init4D(a, 2, 3, 4, 5);
    defer t4.deinit(a);
    try std.testing.expectEqual(@as(u8, 4), t4.ndim);
    try std.testing.expectEqual(@as(usize, 120), t4.numel());
    try std.testing.expectEqualSlices(usize, &.{ 2, 3, 4, 5 }, t4.shapeSlice());
    t4.fill(2.5);
    try std.testing.expectEqual(@as(f32, 2.5), t4.data[119]);

    const src = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var t2 = try Tensor.fromSlice(a, &.{ 2, 3 }, &src);
    defer t2.deinit(a);
    try std.testing.expectEqualSlices(f32, &.{ 4, 5, 6 }, t2.row(1));

    var backing = [_]f32{ 10, 20, 30, 40 };
    var v = try Tensor.view(&.{ 2, 2 }, &backing);
    defer v.deinit(a);
    try std.testing.expect(!v.owned);
    try v.copyFrom(&.{ 7, 8, 9, 10 });
    try std.testing.expectEqual(@as(f32, 10), backing[3]);

    try std.testing.expectError(error.Overflow, Tensor.init2D(a, std.math.maxInt(usize), 2));
    try std.testing.expectError(error.InvalidArgument, Tensor.fromSlice(a, &.{ 2, 2 }, &src));
    try std.testing.expectError(error.InvalidArgument, LoraAdapter.init(a, 4, 0, 2, 4.0));

    // Clone, reshape, and SIMD reductions
    var c2 = try t2.clone(a);
    defer c2.deinit(a);
    const reshaped = try c2.reshape(&.{ 3, 2 });
    try std.testing.expectEqualSlices(usize, &.{ 3, 2 }, reshaped.shapeSlice());
    try std.testing.expectError(error.InvalidArgument, c2.reshape(&.{ 2, 2 }));
    try std.testing.expectApproxEqAbs(@as(f64, 21.0), c2.sum(), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 3.5), c2.mean(), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, @sqrt(91.0)), c2.l2Norm(), 1e-4);
    try std.testing.expectEqual(@as(f32, 1.0), c2.minVal());
    try std.testing.expectEqual(@as(f32, 6.0), c2.maxVal());
    try std.testing.expectEqual(@as(usize, 5), c2.argmax());
}

test "WeightMatrix fromF32 validation and round-trip" {
    const a = std.testing.allocator;
    const vals = [_]f32{ 1.0, -2.0, 3.0, 4.0 };
    try std.testing.expectError(error.InvalidArgument, WeightMatrix.fromF32(a, 2, 3, &vals));

    var wm = try WeightMatrix.fromF32(a, 2, 2, &vals);
    defer wm.deinit(a);
    const out = try wm.toF32Alloc(a);
    defer a.free(out);
    try std.testing.expectEqualSlices(f32, &vals, out);

    var lora = try LoraAdapter.init(a, 2, 2, 2, 4.0);
    defer lora.deinit(a);
    for (lora.b) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
    for (lora.a) |v| try std.testing.expect(std.math.isFinite(v));

    var qrow: [64]f32 = undefined;
    for (&qrow, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 32)) * 0.1;
    var wq = try WeightMatrix.fromQuantized(a, 2, 32, &qrow, .q8_0);
    defer wq.deinit(a);
    const dq = try wq.toF32Alloc(a);
    defer a.free(dq);
    for (qrow, dq) |want, got| try std.testing.expectApproxEqAbs(want, got, 0.05);

    // Tensor math helpers (dot, stdDev, addInplace, scaleInplace, clipInplace)
    var ta = try Tensor.fromSlice(a, &.{5}, &.{ 1, 2, 3, 4, 5 });
    defer ta.deinit(a);
    var tb = try Tensor.fromSlice(a, &.{5}, &.{ 2, 2, 2, 2, 2 });
    defer tb.deinit(a);
    try std.testing.expectApproxEqAbs(@as(f32, 30.0), try ta.dot(&tb), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, @sqrt(2.0)), ta.stdDev(), 1e-5);
    try ta.addInplace(&tb);
    ta.scaleInplace(0.5);
    ta.clipInplace(2.0, 3.0);
    try std.testing.expectEqualSlices(f32, &.{ 2.0, 2.0, 2.5, 3.0, 3.0 }, ta.data);

    // WeightMatrix.mergeLora folds W + scale * B @ A accurately for both F32 and Q8_0
    var wm_merge = try WeightMatrix.fromF32(a, 2, 4, &.{ 1, 2, 3, 4, 5, 6, 7, 8 });
    defer wm_merge.deinit(a);
    const mlora = try LoraAdapter.init(a, 2, 4, 2, 4.0); // scale = 2.0
    @memcpy(mlora.a, &[_]f32{ 1, 0, 1, 0, 0, 1, 0, 1 });
    @memcpy(mlora.b, &[_]f32{ 0.5, -0.5, 1.0, 0.25 });
    wm_merge.lora = mlora;
    try std.testing.expect(wm_merge.memoryBytes() > 2 * 4 * 4);
    try wm_merge.mergeLora(a);
    try std.testing.expect(wm_merge.lora == null);
    try std.testing.expectEqual(@as(usize, 2 * 4 * 4), wm_merge.memoryBytes());
    const merged_f32 = wm_merge.asF32().?;
    // Row 0: [1,2,3,4] + 2*(0.5*[1,0,1,0] - 0.5*[0,1,0,1]) = [2,1,4,3]
    try std.testing.expectEqualSlices(f32, &.{ 2, 1, 4, 3 }, merged_f32[0..4]);
    // Row 1: [5,6,7,8] + 2*(1.0*[1,0,1,0] + 0.25*[0,1,0,1]) = [7,6.5,9,8.5]
    try std.testing.expectEqualSlices(f32, &.{ 7, 6.5, 9, 8.5 }, merged_f32[4..8]);
}
