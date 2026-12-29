//! Lightweight reverse-mode / optimization primitives for LoRA fine-tuning and few-shot
//! voice style-vector optimization (`AdamW`, L1/MSE loss + gradients, cosine similarity,
//! and gradient norm clipping).
const std = @import("std");
const math = std.math;
const builtin = @import("builtin");

const VecLen: usize = if (builtin.cpu.arch == .x86_64) 8 else 4;
const Vec = @Vector(VecLen, f32);

pub const AdamWConfig = struct {
    lr: f32 = 1e-2,
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    eps: f32 = 1e-8,
    weight_decay: f32 = 0.01,
    grad_clip: f32 = 1.0,
};

pub const AdamW = struct {
    m: []f32,
    v: []f32,
    step_count: usize = 0,
    cfg: AdamWConfig,

    pub fn init(allocator: std.mem.Allocator, num_params: usize, cfg: AdamWConfig) !AdamW {
        const m = try allocator.alloc(f32, num_params);
        errdefer allocator.free(m);
        const v = try allocator.alloc(f32, num_params);
        @memset(m, 0.0);
        @memset(v, 0.0);
        return .{ .m = m, .v = v, .step_count = 0, .cfg = cfg };
    }

    pub fn deinit(self: *AdamW, allocator: std.mem.Allocator) void {
        allocator.free(self.m);
        allocator.free(self.v);
        self.* = undefined;
    }

    pub fn reset(self: *AdamW) void {
        @memset(self.m, 0.0);
        @memset(self.v, 0.0);
        self.step_count = 0;
    }

    pub fn step(self: *AdamW, params: []f32, grads: []f32) void {
        std.debug.assert(params.len == self.m.len and grads.len == params.len);
        if (self.cfg.grad_clip > 0.0) {
            clipGradNorm(grads, self.cfg.grad_clip);
        }
        self.step_count += 1;
        const t: f64 = @floatFromInt(self.step_count);
        const bc1: f32 = @floatCast(1.0 - math.pow(f64, self.cfg.beta1, t));
        const bc2: f32 = @floatCast(1.0 - math.pow(f64, self.cfg.beta2, t));
        const b1 = self.cfg.beta1;
        const b2 = self.cfg.beta2;
        const lr = self.cfg.lr;
        const wd = self.cfg.weight_decay;

        for (0..params.len) |i| {
            const g = grads[i];
            if (!math.isFinite(g)) continue;
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            const m_hat = self.m[i] / bc1;
            const v_hat = self.v[i] / bc2;
            params[i] -= lr * (m_hat / (@sqrt(v_hat) + self.cfg.eps) + wd * params[i]);
        }
    }
};

pub const SgdConfig = struct {
    lr: f32 = 1e-2,
    momentum: f32 = 0.9,
    weight_decay: f32 = 0.0,
    grad_clip: f32 = 0.0,
};

pub const Sgd = struct {
    velocity: []f32,
    cfg: SgdConfig,

    pub fn init(allocator: std.mem.Allocator, num_params: usize, cfg: SgdConfig) !Sgd {
        const velocity = try allocator.alloc(f32, num_params);
        @memset(velocity, 0.0);
        return .{ .velocity = velocity, .cfg = cfg };
    }

    pub fn deinit(self: *Sgd, allocator: std.mem.Allocator) void {
        allocator.free(self.velocity);
        self.* = undefined;
    }

    pub fn reset(self: *Sgd) void {
        @memset(self.velocity, 0.0);
    }

    pub fn step(self: *Sgd, params: []f32, grads: []f32) void {
        std.debug.assert(params.len == self.velocity.len and grads.len == params.len);
        if (self.cfg.grad_clip > 0.0) clipGradNorm(grads, self.cfg.grad_clip);
        const lr = self.cfg.lr;
        const mom = self.cfg.momentum;
        const wd = self.cfg.weight_decay;
        for (0..params.len) |i| {
            const g = grads[i];
            if (!math.isFinite(g)) continue;
            const d = g + wd * params[i];
            self.velocity[i] = mom * self.velocity[i] + d;
            params[i] -= lr * self.velocity[i];
        }
    }
};

/// Linear warmup followed by cosine annealing learning-rate schedule.
pub fn cosineLrSchedule(step_idx: usize, warmup_steps: usize, total_steps: usize, max_lr: f32, min_lr: f32) f32 {
    if (total_steps == 0) return max_lr;
    if (warmup_steps > 0 and step_idx < warmup_steps) {
        return max_lr * (@as(f32, @floatFromInt(step_idx + 1)) / @as(f32, @floatFromInt(warmup_steps)));
    }
    if (step_idx >= total_steps) return min_lr;
    const decay_steps = total_steps - @min(warmup_steps, total_steps);
    if (decay_steps == 0) return min_lr;
    const progress: f64 = @as(f64, @floatFromInt(step_idx - warmup_steps)) / @as(f64, @floatFromInt(decay_steps));
    const cos_decay: f64 = 0.5 * (1.0 + @cos(math.pi * progress));
    return @floatCast(@as(f64, min_lr) + (@as(f64, max_lr) - @as(f64, min_lr)) * cos_decay);
}

pub fn clipGradNorm(grads: []f32, max_norm: f32) void {
    if (max_norm <= 0.0 or grads.len == 0) return;
    var sq_v: @Vector(4, f64) = @splat(0.0);
    var i: usize = 0;
    while (i + 4 <= grads.len) : (i += 4) {
        const gv: @Vector(4, f32) = grads[i..][0..4].*;
        const gd: @Vector(4, f64) = gv;
        sq_v = @mulAdd(@Vector(4, f64), gd, gd, sq_v);
    }
    var sq: f64 = @reduce(.Add, sq_v);
    while (i < grads.len) : (i += 1) {
        const gd: f64 = grads[i];
        sq += gd * gd;
    }
    if (!math.isFinite(sq)) return;
    const norm: f32 = @floatCast(@sqrt(sq));
    if (norm > max_norm and norm > 0.0) {
        const scale = max_norm / norm;
        const sv: Vec = @splat(scale);
        i = 0;
        while (i + VecLen <= grads.len) : (i += VecLen) {
            const gv: Vec = grads[i..][0..VecLen].*;
            grads[i..][0..VecLen].* = gv * sv;
        }
        while (i < grads.len) : (i += 1) grads[i] *= scale;
    }
}

pub fn mseLossAndGrad(pred: []const f32, target: []const f32, grad_out: []f32) f32 {
    std.debug.assert(pred.len == target.len and grad_out.len == pred.len);
    if (pred.len == 0) return 0.0;
    const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(pred.len));
    const two_inv_n: Vec = @splat(2.0 * inv_n);
    var loss_v: @Vector(4, f64) = @splat(0.0);
    var i: usize = 0;
    while (i + VecLen <= pred.len) : (i += VecLen) {
        const pv: Vec = pred[i..][0..VecLen].*;
        const tv: Vec = target[i..][0..VecLen].*;
        const dv = pv - tv;
        grad_out[i..][0..VecLen].* = dv * two_inv_n;
        const d_arr: [VecLen]f32 = dv;
        inline for (0..VecLen / 4) |g| {
            const dd: @Vector(4, f64) = @as(@Vector(4, f32), d_arr[g * 4 ..][0..4].*);
            loss_v = @mulAdd(@Vector(4, f64), dd, dd, loss_v);
        }
    }
    var loss: f64 = @reduce(.Add, loss_v);
    while (i < pred.len) : (i += 1) {
        const d = pred[i] - target[i];
        loss += @as(f64, d) * @as(f64, d);
        grad_out[i] = 2.0 * d * inv_n;
    }
    return @floatCast(loss * @as(f64, inv_n));
}

pub fn l1LossAndGrad(pred: []const f32, target: []const f32, grad_out: []f32) f32 {
    std.debug.assert(pred.len == target.len and grad_out.len == pred.len);
    if (pred.len == 0) return 0.0;
    const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(pred.len));
    const pos_v: Vec = @splat(inv_n);
    const neg_v: Vec = @splat(-inv_n);
    const zero_v: Vec = @splat(0.0);
    var loss_v: @Vector(4, f64) = @splat(0.0);
    var i: usize = 0;
    while (i + VecLen <= pred.len) : (i += VecLen) {
        const pv: Vec = pred[i..][0..VecLen].*;
        const tv: Vec = target[i..][0..VecLen].*;
        const dv = pv - tv;
        const g_pos = @select(f32, dv > zero_v, pos_v, zero_v);
        grad_out[i..][0..VecLen].* = @select(f32, dv < zero_v, neg_v, g_pos);
        const abs_arr: [VecLen]f32 = @abs(dv);
        inline for (0..VecLen / 4) |g| {
            loss_v += @as(@Vector(4, f64), @as(@Vector(4, f32), abs_arr[g * 4 ..][0..4].*));
        }
    }
    var loss: f64 = @reduce(.Add, loss_v);
    while (i < pred.len) : (i += 1) {
        const d = pred[i] - target[i];
        loss += @abs(d);
        grad_out[i] = if (d > 0) inv_n else if (d < 0) -inv_n else 0.0;
    }
    return @floatCast(loss * @as(f64, inv_n));
}

/// Huber (Smooth L1) loss and gradient with threshold `delta > 0`.
pub fn huberLossAndGrad(pred: []const f32, target: []const f32, delta: f32, grad_out: []f32) f32 {
    std.debug.assert(pred.len == target.len and grad_out.len == pred.len and delta > 0.0);
    if (pred.len == 0) return 0.0;
    const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(pred.len));
    const delta_f64: f64 = delta;
    var loss: f64 = 0.0;
    for (0..pred.len) |i| {
        const d = pred[i] - target[i];
        const ad = @abs(d);
        if (ad <= delta) {
            loss += 0.5 * @as(f64, d) * @as(f64, d);
            grad_out[i] = d * inv_n;
        } else {
            loss += delta_f64 * (@as(f64, ad) - 0.5 * delta_f64);
            grad_out[i] = (if (d > 0) delta else -delta) * inv_n;
        }
    }
    return @floatCast(loss * @as(f64, inv_n));
}

/// Numerically-stable cross-entropy loss and gradient with respect to `logits` for class `target_idx`.
pub fn crossEntropyLossAndGrad(logits: []const f32, target_idx: usize, grad_out: []f32) !f32 {
    if (logits.len == 0 or target_idx >= logits.len or grad_out.len != logits.len) return error.InvalidArgument;
    var max_v: f32 = -math.inf(f32);
    for (logits) |v| {
        if (v > max_v) max_v = v;
    }
    var sum_exp: f64 = 0.0;
    for (logits, 0..) |v, i| {
        const e = @exp(@as(f64, v - max_v));
        grad_out[i] = @floatCast(e);
        sum_exp += e;
    }
    const inv_sum: f32 = @floatCast(1.0 / sum_exp);
    for (grad_out) |*g| g.* *= inv_sum;
    grad_out[target_idx] -= 1.0;
    const loss = @as(f64, max_v - logits[target_idx]) + @log(sum_exp);
    return @floatCast(loss);
}

pub fn cosineSimilarity(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var dot_v: @Vector(4, f64) = @splat(0.0);
    var na_v: @Vector(4, f64) = @splat(0.0);
    var nb_v: @Vector(4, f64) = @splat(0.0);
    var i: usize = 0;
    while (i + 4 <= a.len) : (i += 4) {
        const av: @Vector(4, f64) = @as(@Vector(4, f32), a[i..][0..4].*);
        const bv: @Vector(4, f64) = @as(@Vector(4, f32), b[i..][0..4].*);
        dot_v = @mulAdd(@Vector(4, f64), av, bv, dot_v);
        na_v = @mulAdd(@Vector(4, f64), av, av, na_v);
        nb_v = @mulAdd(@Vector(4, f64), bv, bv, nb_v);
    }
    var dot: f64 = @reduce(.Add, dot_v);
    var na: f64 = @reduce(.Add, na_v);
    var nb: f64 = @reduce(.Add, nb_v);
    while (i < a.len) : (i += 1) {
        const av: f64 = a[i];
        const bv: f64 = b[i];
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    if (denom <= 1e-12) return 0.0;
    return @floatCast(dot / denom);
}

test "AdamW converges on quadratic target" {
    const a = std.testing.allocator;
    var params = [_]f32{ 5.0, -3.0, 2.0 };
    const target = [_]f32{ 1.0, 2.0, -1.0 };
    var grads: [3]f32 = undefined;
    var opt = try AdamW.init(a, 3, .{ .lr = 0.2, .weight_decay = 0.0, .grad_clip = 10.0 });
    defer opt.deinit(a);

    var loss: f32 = 999.0;
    for (0..200) |_| {
        loss = mseLossAndGrad(&params, &target, &grads);
        opt.step(&params, &grads);
    }
    try std.testing.expect(loss < 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), params[0], 1e-2);
    opt.reset();
    try std.testing.expectEqual(@as(usize, 0), opt.step_count);
}

test "Huber, CrossEntropy, L1, cosineSimilarity, Sgd, and cosineLrSchedule" {
    const a = std.testing.allocator;

    // Cross-entropy gradient matches finite difference
    const logits = [_]f32{ 1.2, -0.5, 2.3, 0.1 };
    var grads: [4]f32 = undefined;
    const ce = try crossEntropyLossAndGrad(&logits, 2, &grads);
    try std.testing.expect(ce > 0.0 and math.isFinite(ce));
    const eps: f32 = 1e-4;
    for (0..4) |k| {
        var lp = logits;
        var lm = logits;
        lp[k] += eps;
        lm[k] -= eps;
        var tmp: [4]f32 = undefined;
        const fp = try crossEntropyLossAndGrad(&lp, 2, &tmp);
        const fm = try crossEntropyLossAndGrad(&lm, 2, &tmp);
        try std.testing.expectApproxEqAbs((fp - fm) / (2.0 * eps), grads[k], 5e-3);
    }

    // Huber & L1 on SIMD + tail length
    const pred = [_]f32{ 2.0, -3.0, 0.5, 0.0, 1.5, -0.25, 4.0, -1.0, 0.1 };
    const tgt = [_]f32{ 1.0, 0.0, 0.25, 0.0, 1.0, 0.25, 1.0, -1.0, 0.1 };
    var g_l1: [9]f32 = undefined;
    var g_hub: [9]f32 = undefined;
    const l1 = l1LossAndGrad(&pred, &tgt, &g_l1);
    const hub = huberLossAndGrad(&pred, &tgt, 1.0, &g_hub);
    try std.testing.expect(l1 > 0.0 and hub > 0.0 and hub <= l1);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), g_l1[3], 1e-6);

    // Cosine similarity
    const va = [_]f32{ 1, 2, 3, 4, 5 };
    const vb = [_]f32{ -1, -2, -3, -4, -5 };
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), cosineSimilarity(&va, &va), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), cosineSimilarity(&va, &vb), 1e-5);

    // Cosine LR schedule warmup + decay
    try std.testing.expectApproxEqAbs(@as(f32, 0.05), cosineLrSchedule(0, 2, 10, 0.1, 0.01), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.1), cosineLrSchedule(2, 2, 10, 0.1, 0.01), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.01), cosineLrSchedule(10, 2, 10, 0.1, 0.01), 1e-6);

    // SGD convergence
    var p = [_]f32{ 4.0, -2.0 };
    const t = [_]f32{ 0.5, 1.5 };
    var g: [2]f32 = undefined;
    var sgd = try Sgd.init(a, 2, .{ .lr = 0.1, .momentum = 0.8 });
    defer sgd.deinit(a);
    for (0..100) |_| {
        _ = mseLossAndGrad(&p, &t, &g);
        sgd.step(&p, &g);
    }
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), p[0], 1e-2);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), p[1], 1e-2);
}
