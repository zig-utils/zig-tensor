//! Fused SIMD LSTM / BiLSTM & GRU / BiGRU in PyTorch gate order (`[i, f, g, o]` for LSTM,
//! `[r, z, n]` for GRU), supporting both dense FP32 and quantized `WeightMatrix` weights.
//!
//! Architecture:
//! 1. All `T` timesteps' input projection `X @ W_ih^T + b_ih + b_hh` runs in ONE batched
//!    `gemm.linearForward` call (automatically utilizing AVX2/NEON/Accelerate/Metal + Q8_0!).
//! 2. The recurrent step `h_{t-1} @ W_hh^T` + fused gate activations runs per timestep in L1.
const std = @import("std");
const math = std.math;
const builtin = @import("builtin");
const gemm = @import("gemm.zig");
const tensor_mod = @import("Tensor.zig");

pub const WeightMatrix = tensor_mod.WeightMatrix;

const VecLen: usize = if (builtin.cpu.arch == .x86_64) 8 else 4;
const Vec = @Vector(VecLen, f32);

pub const LstmLayer = struct {
    input_size: usize,
    hidden_size: usize,
    /// `[4 * H, I]` in PyTorch gate order `[i, f, g, o]`
    w_ih: WeightMatrix = .{},
    /// `[4 * H, H]`
    w_hh: WeightMatrix = .{},
    /// `[4 * H]`
    b_ih: []f32 = &.{},
    /// `[4 * H]`
    b_hh: []f32 = &.{},

    pub fn deinit(self: *LstmLayer, allocator: std.mem.Allocator) void {
        self.w_ih.deinit(allocator);
        self.w_hh.deinit(allocator);
        if (self.b_ih.len > 0) allocator.free(self.b_ih);
        if (self.b_hh.len > 0) allocator.free(self.b_hh);
        self.* = .{ .input_size = 0, .hidden_size = 0 };
    }
};

pub const BiLstmLayer = struct {
    fwd: LstmLayer,
    rev: LstmLayer,

    pub fn deinit(self: *BiLstmLayer, allocator: std.mem.Allocator) void {
        self.fwd.deinit(allocator);
        self.rev.deinit(allocator);
    }
};

pub const GruLayer = struct {
    input_size: usize,
    hidden_size: usize,
    /// `[3 * H, I]` in PyTorch gate order `[r, z, n]`
    w_ih: WeightMatrix = .{},
    /// `[3 * H, H]`
    w_hh: WeightMatrix = .{},
    /// `[3 * H]`
    b_ih: []f32 = &.{},
    /// `[3 * H]`
    b_hh: []f32 = &.{},

    pub fn deinit(self: *GruLayer, allocator: std.mem.Allocator) void {
        self.w_ih.deinit(allocator);
        self.w_hh.deinit(allocator);
        if (self.b_ih.len > 0) allocator.free(self.b_ih);
        if (self.b_hh.len > 0) allocator.free(self.b_hh);
        self.* = .{ .input_size = 0, .hidden_size = 0 };
    }
};

pub const BiGruLayer = struct {
    fwd: GruLayer,
    rev: GruLayer,

    pub fn deinit(self: *BiGruLayer, allocator: std.mem.Allocator) void {
        self.fwd.deinit(allocator);
        self.rev.deinit(allocator);
    }
};

inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-math.clamp(x, -80.0, 80.0)));
}

inline fn sigmoidVec(x: Vec) Vec {
    const lo: Vec = @splat(-80.0);
    const hi: Vec = @splat(80.0);
    const one: Vec = @splat(1.0);
    const clamped = @min(hi, @max(lo, x));
    return one / (one + @exp(-clamped));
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

/// Unidirectional LSTM forward pass.
/// `input`: `[seq_len, input_size]` row-major.
/// `out`: `[seq_len, out_stride]` where `out_stride >= hidden_size` (allows direct interleaving for BiLSTM!).
/// `out_col_offset`: column offset within `out_stride` (0 for forward, `hidden_size` for reverse).
pub fn lstmForward(
    allocator: std.mem.Allocator,
    layer: *const LstmLayer,
    input: []const f32,
    seq_len: usize,
    reverse: bool,
    out: []f32,
    out_stride: usize,
    out_col_offset: usize,
    n_threads: usize,
) !void {
    if (seq_len == 0) return;
    const H = layer.hidden_size;
    const g4 = 4 * H;
    std.debug.assert(input.len >= seq_len * layer.input_size);
    std.debug.assert(out_stride >= out_col_offset + H);

    // Precompute all timesteps' input projection X @ W_ih^T + (b_ih + b_hh) in ONE pass!
    const x_proj = try allocator.alloc(f32, seq_len * g4);
    defer allocator.free(x_proj);
    var combined_bias: ?[]f32 = null;
    defer if (combined_bias) |cb| allocator.free(cb);
    const fused_bias: ?[]const f32 = if (layer.b_ih.len == g4 and layer.b_hh.len == g4) blk: {
        const cb = try allocator.alloc(f32, g4);
        combined_bias = cb;
        var j: usize = 0;
        while (j + VecLen <= g4) : (j += VecLen) {
            cb[j..][0..VecLen].* = @as(Vec, layer.b_ih[j..][0..VecLen].*) + @as(Vec, layer.b_hh[j..][0..VecLen].*);
        }
        while (j < g4) : (j += 1) cb[j] = layer.b_ih[j] + layer.b_hh[j];
        break :blk cb;
    } else if (layer.b_ih.len == g4)
        layer.b_ih
    else if (layer.b_hh.len == g4)
        layer.b_hh
    else
        null;
    gemm.linearForward(seq_len, &layer.w_ih, input[0 .. seq_len * layer.input_size], fused_bias, x_proj, n_threads);

    const h_state = try allocator.alloc(f32, H);
    defer allocator.free(h_state);
    @memset(h_state, 0.0);

    const c_state = try allocator.alloc(f32, H);
    defer allocator.free(c_state);
    @memset(c_state, 0.0);

    const h_proj = try allocator.alloc(f32, g4);
    defer allocator.free(h_proj);

    for (0..seq_len) |step| {
        const t = if (reverse) (seq_len - 1 - step) else step;
        const gx = x_proj[t * g4 .. (t + 1) * g4];

        if (step > 0) {
            gemm.linearForward(1, &layer.w_hh, h_state, null, h_proj, 1);
            var j: usize = 0;
            while (j + VecLen <= H) : (j += VecLen) {
                const ig = sigmoidVec(@as(Vec, gx[j..][0..VecLen].*) + @as(Vec, h_proj[j..][0..VecLen].*));
                const fg = sigmoidVec(@as(Vec, gx[H + j ..][0..VecLen].*) + @as(Vec, h_proj[H + j ..][0..VecLen].*));
                const gg = tanhVec(@as(Vec, gx[2 * H + j ..][0..VecLen].*) + @as(Vec, h_proj[2 * H + j ..][0..VecLen].*));
                const og = sigmoidVec(@as(Vec, gx[3 * H + j ..][0..VecLen].*) + @as(Vec, h_proj[3 * H + j ..][0..VecLen].*));
                const c_old: Vec = c_state[j..][0..VecLen].*;
                const c_new = @mulAdd(Vec, fg, c_old, ig * gg);
                c_state[j..][0..VecLen].* = c_new;
                h_state[j..][0..VecLen].* = og * tanhVec(c_new);
            }
            while (j < H) : (j += 1) {
                const ig = sigmoid(gx[j] + h_proj[j]);
                const fg = sigmoid(gx[H + j] + h_proj[H + j]);
                const gg = math.tanh(gx[2 * H + j] + h_proj[2 * H + j]);
                const og = sigmoid(gx[3 * H + j] + h_proj[3 * H + j]);
                const c_new = fg * c_state[j] + ig * gg;
                c_state[j] = c_new;
                h_state[j] = og * math.tanh(c_new);
            }
        } else {
            var j: usize = 0;
            while (j + VecLen <= H) : (j += VecLen) {
                const ig = sigmoidVec(gx[j..][0..VecLen].*);
                const gg = tanhVec(gx[2 * H + j ..][0..VecLen].*);
                const og = sigmoidVec(gx[3 * H + j ..][0..VecLen].*);
                const c_new = ig * gg;
                c_state[j..][0..VecLen].* = c_new;
                h_state[j..][0..VecLen].* = og * tanhVec(c_new);
            }
            while (j < H) : (j += 1) {
                const ig = sigmoid(gx[j]);
                const gg = math.tanh(gx[2 * H + j]);
                const og = sigmoid(gx[3 * H + j]);
                const c_new = ig * gg;
                c_state[j] = c_new;
                h_state[j] = og * math.tanh(c_new);
            }
        }

        const dst = out[t * out_stride + out_col_offset .. t * out_stride + out_col_offset + H];
        @memcpy(dst, h_state);
    }
}

/// Bidirectional LSTM forward pass: `[seq_len, I] -> [seq_len, 2 * H]` (`[h_fwd, h_rev]` concatenated).
pub fn bilstmForward(
    allocator: std.mem.Allocator,
    layer: *const BiLstmLayer,
    input: []const f32,
    seq_len: usize,
    out: []f32,
    n_threads: usize,
) !void {
    const H = layer.fwd.hidden_size;
    std.debug.assert(layer.rev.hidden_size == H);
    std.debug.assert(out.len >= seq_len * 2 * H);
    try lstmForward(allocator, &layer.fwd, input, seq_len, false, out, 2 * H, 0, n_threads);
    try lstmForward(allocator, &layer.rev, input, seq_len, true, out, 2 * H, H, n_threads);
}

/// Unidirectional GRU forward pass (PyTorch `[r, z, n]` gate order):
///   `r_t = sigmoid(x_r + h_r)`
///   `z_t = sigmoid(x_z + h_z)`
///   `n_t = tanh(x_n + r_t * h_n)`
///   `h_t = (1 - z_t) * n_t + z_t * h_{t-1}`
pub fn gruForward(
    allocator: std.mem.Allocator,
    layer: *const GruLayer,
    input: []const f32,
    seq_len: usize,
    reverse: bool,
    out: []f32,
    out_stride: usize,
    out_col_offset: usize,
    n_threads: usize,
) !void {
    if (seq_len == 0) return;
    const H = layer.hidden_size;
    const g3 = 3 * H;

    const x_proj = try allocator.alloc(f32, seq_len * g3);
    defer allocator.free(x_proj);
    const b_ih_opt: ?[]const f32 = if (layer.b_ih.len == g3) layer.b_ih else null;
    gemm.linearForward(seq_len, &layer.w_ih, input[0 .. seq_len * layer.input_size], b_ih_opt, x_proj, n_threads);

    const h_state = try allocator.alloc(f32, H);
    defer allocator.free(h_state);
    @memset(h_state, 0.0);

    const h_proj = try allocator.alloc(f32, g3);
    defer allocator.free(h_proj);
    const b_hh_opt: ?[]const f32 = if (layer.b_hh.len == g3) layer.b_hh else null;

    const one_v: Vec = @splat(1.0);
    for (0..seq_len) |step| {
        const t = if (reverse) (seq_len - 1 - step) else step;
        const gx = x_proj[t * g3 .. (t + 1) * g3];
        if (step > 0) {
            gemm.linearForward(1, &layer.w_hh, h_state, b_hh_opt, h_proj, 1);
        } else if (b_hh_opt) |bhh| {
            @memcpy(h_proj, bhh);
        } else {
            @memset(h_proj, 0.0);
        }

        var j: usize = 0;
        while (j + VecLen <= H) : (j += VecLen) {
            const r = sigmoidVec(@as(Vec, gx[j..][0..VecLen].*) + @as(Vec, h_proj[j..][0..VecLen].*));
            const z = sigmoidVec(@as(Vec, gx[H + j ..][0..VecLen].*) + @as(Vec, h_proj[H + j ..][0..VecLen].*));
            const n = tanhVec(@mulAdd(Vec, r, h_proj[2 * H + j ..][0..VecLen].*, gx[2 * H + j ..][0..VecLen].*));
            const h_old: Vec = h_state[j..][0..VecLen].*;
            h_state[j..][0..VecLen].* = @mulAdd(Vec, one_v - z, n, z * h_old);
        }
        while (j < H) : (j += 1) {
            const r = sigmoid(gx[j] + h_proj[j]);
            const z = sigmoid(gx[H + j] + h_proj[H + j]);
            const n = math.tanh(gx[2 * H + j] + r * h_proj[2 * H + j]);
            h_state[j] = (1.0 - z) * n + z * h_state[j];
        }

        const dst = out[t * out_stride + out_col_offset .. t * out_stride + out_col_offset + H];
        @memcpy(dst, h_state);
    }
}

/// Bidirectional GRU forward pass: `[seq_len, I] -> [seq_len, 2 * H]` (`[h_fwd, h_rev]` concatenated).
pub fn bigruForward(
    allocator: std.mem.Allocator,
    layer: *const BiGruLayer,
    input: []const f32,
    seq_len: usize,
    out: []f32,
    n_threads: usize,
) !void {
    const H = layer.fwd.hidden_size;
    std.debug.assert(layer.rev.hidden_size == H);
    std.debug.assert(out.len >= seq_len * 2 * H);
    try gruForward(allocator, &layer.fwd, input, seq_len, false, out, 2 * H, 0, n_threads);
    try gruForward(allocator, &layer.rev, input, seq_len, true, out, 2 * H, H, n_threads);
}

/// Single-step streaming LSTM cell update (e.g. Silero VAD v5 / streaming ASR / autoregressive TTS).
/// Updates `h_state[0..H]` and `c_state[0..H]` in-place from input frame `x_t[0..I]`.
/// Zero heap allocation for `hidden_size <= 512` (uses stack scratch).
pub fn lstmCellStep(
    allocator: std.mem.Allocator,
    layer: *const LstmLayer,
    x_t: []const f32,
    h_state: []f32,
    c_state: []f32,
) !void {
    const H = layer.hidden_size;
    const g4 = 4 * H;
    std.debug.assert(x_t.len >= layer.input_size and h_state.len >= H and c_state.len >= H);

    var stack_buf: [4096]f32 = undefined;
    const need = 2 * g4;
    const heap_buf: ?[]f32 = if (need > stack_buf.len) try allocator.alloc(f32, need) else null;
    defer if (heap_buf) |hb| allocator.free(hb);
    const scratch = heap_buf orelse stack_buf[0..need];
    const gx = scratch[0..g4];
    const gh = scratch[g4..need];

    const b_ih_opt: ?[]const f32 = if (layer.b_ih.len == g4) layer.b_ih else null;
    const b_hh_opt: ?[]const f32 = if (layer.b_hh.len == g4) layer.b_hh else null;
    gemm.linearForward(1, &layer.w_ih, x_t[0..layer.input_size], b_ih_opt, gx, 1);
    gemm.linearForward(1, &layer.w_hh, h_state[0..H], b_hh_opt, gh, 1);

    var j: usize = 0;
    while (j + VecLen <= H) : (j += VecLen) {
        const ig = sigmoidVec(@as(Vec, gx[j..][0..VecLen].*) + @as(Vec, gh[j..][0..VecLen].*));
        const fg = sigmoidVec(@as(Vec, gx[H + j ..][0..VecLen].*) + @as(Vec, gh[H + j ..][0..VecLen].*));
        const gg = tanhVec(@as(Vec, gx[2 * H + j ..][0..VecLen].*) + @as(Vec, gh[2 * H + j ..][0..VecLen].*));
        const og = sigmoidVec(@as(Vec, gx[3 * H + j ..][0..VecLen].*) + @as(Vec, gh[3 * H + j ..][0..VecLen].*));
        const c_old: Vec = c_state[j..][0..VecLen].*;
        const c_new = @mulAdd(Vec, fg, c_old, ig * gg);
        c_state[j..][0..VecLen].* = c_new;
        h_state[j..][0..VecLen].* = og * tanhVec(c_new);
    }
    while (j < H) : (j += 1) {
        const ig = sigmoid(gx[j] + gh[j]);
        const fg = sigmoid(gx[H + j] + gh[H + j]);
        const gg = math.tanh(gx[2 * H + j] + gh[2 * H + j]);
        const og = sigmoid(gx[3 * H + j] + gh[3 * H + j]);
        const c_new = fg * c_state[j] + ig * gg;
        c_state[j] = c_new;
        h_state[j] = og * math.tanh(c_new);
    }
}

/// Single-step streaming GRU cell update (PyTorch `[r, z, n]` gate order).
/// Updates `h_state[0..H]` in-place from input frame `x_t[0..I]`.
/// Zero heap allocation for `hidden_size <= 682` (uses stack scratch).
pub fn gruCellStep(
    allocator: std.mem.Allocator,
    layer: *const GruLayer,
    x_t: []const f32,
    h_state: []f32,
) !void {
    const H = layer.hidden_size;
    const g3 = 3 * H;
    std.debug.assert(x_t.len >= layer.input_size and h_state.len >= H);

    var stack_buf: [4096]f32 = undefined;
    const need = 2 * g3;
    const heap_buf: ?[]f32 = if (need > stack_buf.len) try allocator.alloc(f32, need) else null;
    defer if (heap_buf) |hb| allocator.free(hb);
    const scratch = heap_buf orelse stack_buf[0..need];
    const gx = scratch[0..g3];
    const gh = scratch[g3..need];

    const b_ih_opt: ?[]const f32 = if (layer.b_ih.len == g3) layer.b_ih else null;
    const b_hh_opt: ?[]const f32 = if (layer.b_hh.len == g3) layer.b_hh else null;
    gemm.linearForward(1, &layer.w_ih, x_t[0..layer.input_size], b_ih_opt, gx, 1);
    gemm.linearForward(1, &layer.w_hh, h_state[0..H], b_hh_opt, gh, 1);

    const one_v: Vec = @splat(1.0);
    var j: usize = 0;
    while (j + VecLen <= H) : (j += VecLen) {
        const r = sigmoidVec(@as(Vec, gx[j..][0..VecLen].*) + @as(Vec, gh[j..][0..VecLen].*));
        const z = sigmoidVec(@as(Vec, gx[H + j ..][0..VecLen].*) + @as(Vec, gh[H + j ..][0..VecLen].*));
        const n = tanhVec(@mulAdd(Vec, r, gh[2 * H + j ..][0..VecLen].*, gx[2 * H + j ..][0..VecLen].*));
        const h_old: Vec = h_state[j..][0..VecLen].*;
        h_state[j..][0..VecLen].* = @mulAdd(Vec, one_v - z, n, z * h_old);
    }
    while (j < H) : (j += 1) {
        const r = sigmoid(gx[j] + gh[j]);
        const z = sigmoid(gx[H + j] + gh[H + j]);
        const n = math.tanh(gx[2 * H + j] + r * gh[2 * H + j]);
        h_state[j] = (1.0 - z) * n + z * h_state[j];
    }
}

test "BiLSTM forward produces expected dimensions and matches manual step" {
    const a = std.testing.allocator;
    // 1-dim input, 1-dim hidden -> 4 gates = [i, f, g, o]
    const w_ih_vals = [_]f32{ 1.0, 0.5, 1.0, 0.0 };
    const w_hh_vals = [_]f32{ 0.0, 0.0, 0.5, 0.0 };
    var fwd = LstmLayer{
        .input_size = 1,
        .hidden_size = 1,
        .w_ih = try WeightMatrix.fromF32(a, 4, 1, &w_ih_vals),
        .w_hh = try WeightMatrix.fromF32(a, 4, 1, &w_hh_vals),
        .b_ih = try a.dupe(f32, &[_]f32{ 0, 0, 0, 0 }),
        .b_hh = try a.dupe(f32, &[_]f32{ 0, 0, 0, 0 }),
    };
    var rev = LstmLayer{
        .input_size = 1,
        .hidden_size = 1,
        .w_ih = try WeightMatrix.fromF32(a, 4, 1, &w_ih_vals),
        .w_hh = try WeightMatrix.fromF32(a, 4, 1, &w_hh_vals),
        .b_ih = try a.dupe(f32, &[_]f32{ 0, 0, 0, 0 }),
        .b_hh = try a.dupe(f32, &[_]f32{ 0, 0, 0, 0 }),
    };
    var bi = BiLstmLayer{ .fwd = fwd, .rev = rev };
    defer bi.deinit(a);
    _ = &fwd;
    _ = &rev;

    const x = [_]f32{ 1.0, 2.0 };
    var out: [4]f32 = undefined;
    try bilstmForward(a, &bi, &x, 2, &out, 1);

    // Step 0 forward with x=1.0: i=sig(1), g=tanh(1), o=sig(0)=0.5, c=i*g, h=0.5*tanh(c)
    const in_gate0 = sigmoid(1.0);
    const c0 = in_gate0 * math.tanh(@as(f32, 1.0));
    const h0 = 0.5 * math.tanh(c0);
    try std.testing.expectApproxEqAbs(h0, out[0], 1e-5);
    try std.testing.expect(math.isFinite(out[1]) and math.isFinite(out[2]) and math.isFinite(out[3]));
}

test "GRU and BiGRU forward match analytical recurrence and exercise SIMD path" {
    const a = std.testing.allocator;
    // H=8 exercises SIMD gate path on both 4-wide NEON and 8-wide AVX2.
    const H: usize = 8;
    const I: usize = 4;
    var w_ih_vals: [3 * H * I]f32 = undefined;
    var w_hh_vals: [3 * H * H]f32 = undefined;
    var b_ih_vals: [3 * H]f32 = undefined;
    var b_hh_vals: [3 * H]f32 = undefined;
    for (&w_ih_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.1;
    for (&w_hh_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 5)) - 2)) * 0.05;
    for (&b_ih_vals, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 3)) * 0.05;
    for (&b_hh_vals, 0..) |*v, i| v.* = -@as(f32, @floatFromInt(i % 4)) * 0.02;

    var bi = BiGruLayer{
        .fwd = .{
            .input_size = I,
            .hidden_size = H,
            .w_ih = try WeightMatrix.fromF32(a, 3 * H, I, &w_ih_vals),
            .w_hh = try WeightMatrix.fromF32(a, 3 * H, H, &w_hh_vals),
            .b_ih = try a.dupe(f32, &b_ih_vals),
            .b_hh = try a.dupe(f32, &b_hh_vals),
        },
        .rev = .{
            .input_size = I,
            .hidden_size = H,
            .w_ih = try WeightMatrix.fromF32(a, 3 * H, I, &w_ih_vals),
            .w_hh = try WeightMatrix.fromF32(a, 3 * H, H, &w_hh_vals),
            .b_ih = try a.dupe(f32, &b_ih_vals),
            .b_hh = try a.dupe(f32, &b_hh_vals),
        },
    };
    defer bi.deinit(a);

    const x = [_]f32{ 0.5, -0.3, 0.8, 0.1, -0.2, 0.4, -0.6, 0.9 }; // [seq_len=2, I=4]
    var out: [2 * 2 * H]f32 = undefined;
    try bigruForward(a, &bi, &x, 2, &out, 1);

    // Manually verify step 0 forward lane j=0: h_prev = 0 -> h_proj = b_hh
    var gx_r: f32 = b_ih_vals[0];
    var gx_z: f32 = b_ih_vals[H];
    var gx_n: f32 = b_ih_vals[2 * H];
    for (0..I) |k| {
        gx_r += x[k] * w_ih_vals[k];
        gx_z += x[k] * w_ih_vals[H * I + k];
        gx_n += x[k] * w_ih_vals[2 * H * I + k];
    }
    const r0 = sigmoid(gx_r + b_hh_vals[0]);
    const z0 = sigmoid(gx_z + b_hh_vals[H]);
    const n0 = math.tanh(gx_n + r0 * b_hh_vals[2 * H]);
    const h0_expected = (1.0 - z0) * n0;
    try std.testing.expectApproxEqAbs(h0_expected, out[0], 1e-5);
    for (out) |v| try std.testing.expect(math.isFinite(v));

    // Streaming gruCellStep matches multi-step gruForward across all timesteps
    var h_gru: [H]f32 = @splat(0.0);
    for (0..2) |t| {
        try gruCellStep(a, &bi.fwd, x[t * I .. (t + 1) * I], &h_gru);
        for (0..H) |j| try std.testing.expectApproxEqAbs(out[t * 2 * H + j], h_gru[j], 1e-5);
    }

    // Streaming lstmCellStep matches multi-step lstmForward across all timesteps
    var w_l_ih: [4 * H * I]f32 = undefined;
    var w_l_hh: [4 * H * H]f32 = undefined;
    var b_l_ih: [4 * H]f32 = undefined;
    var b_l_hh: [4 * H]f32 = undefined;
    for (&w_l_ih, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)) * 0.08;
    for (&w_l_hh, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.06;
    for (&b_l_ih, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 5)) * 0.03;
    for (&b_l_hh, 0..) |*v, i| v.* = -@as(f32, @floatFromInt(i % 3)) * 0.04;
    var lstm_layer = LstmLayer{
        .input_size = I,
        .hidden_size = H,
        .w_ih = try WeightMatrix.fromF32(a, 4 * H, I, &w_l_ih),
        .w_hh = try WeightMatrix.fromF32(a, 4 * H, H, &w_l_hh),
        .b_ih = try a.dupe(f32, &b_l_ih),
        .b_hh = try a.dupe(f32, &b_l_hh),
    };
    defer lstm_layer.deinit(a);

    var lstm_seq: [2 * H]f32 = undefined;
    try lstmForward(a, &lstm_layer, &x, 2, false, &lstm_seq, H, 0, 1);
    var h_l: [H]f32 = @splat(0.0);
    var c_l: [H]f32 = @splat(0.0);
    for (0..2) |t| {
        try lstmCellStep(a, &lstm_layer, x[t * I .. (t + 1) * I], &h_l, &c_l);
        for (0..H) |j| try std.testing.expectApproxEqAbs(lstm_seq[t * H + j], h_l[j], 1e-5);
    }
}
