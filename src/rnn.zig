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

inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-math.clamp(x, -80.0, 80.0)));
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

    // Precompute all timesteps' input projection X @ W_ih^T + b_ih
    const x_proj = try allocator.alloc(f32, seq_len * g4);
    defer allocator.free(x_proj);
    const b_ih_opt: ?[]const f32 = if (layer.b_ih.len == g4) layer.b_ih else null;
    gemm.linearForward(seq_len, &layer.w_ih, input[0 .. seq_len * layer.input_size], b_ih_opt, x_proj, n_threads);

    // Add b_hh into x_proj up front so recurrence only needs W_hh @ h_{t-1}
    if (layer.b_hh.len == g4) {
        for (0..seq_len) |t| {
            const row = x_proj[t * g4 .. (t + 1) * g4];
            for (0..g4) |j| row[j] += layer.b_hh[j];
        }
    }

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
            for (0..H) |j| {
                const ig = sigmoid(gx[j] + h_proj[j]);
                const fg = sigmoid(gx[H + j] + h_proj[H + j]);
                const gg = math.tanh(gx[2 * H + j] + h_proj[2 * H + j]);
                const og = sigmoid(gx[3 * H + j] + h_proj[3 * H + j]);
                const c_new = fg * c_state[j] + ig * gg;
                c_state[j] = c_new;
                h_state[j] = og * math.tanh(c_new);
            }
        } else {
            for (0..H) |j| {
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

    for (0..seq_len) |step| {
        const t = if (reverse) (seq_len - 1 - step) else step;
        const gx = x_proj[t * g3 .. (t + 1) * g3];
        gemm.linearForward(1, &layer.w_hh, h_state, b_hh_opt, h_proj, 1);

        for (0..H) |j| {
            const r = sigmoid(gx[j] + h_proj[j]);
            const z = sigmoid(gx[H + j] + h_proj[H + j]);
            const n = math.tanh(gx[2 * H + j] + r * h_proj[2 * H + j]);
            h_state[j] = (1.0 - z) * n + z * h_state[j];
        }

        const dst = out[t * out_stride + out_col_offset .. t * out_stride + out_col_offset + H];
        @memcpy(dst, h_state);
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
