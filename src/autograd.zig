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

/// Step-decay learning-rate schedule: `base_lr * gamma^(step_idx / step_size)`.
pub fn stepDecayLr(step_idx: usize, step_size: usize, gamma: f32, base_lr: f32) f32 {
    if (step_size == 0) return base_lr;
    const drops: f64 = @floatFromInt(step_idx / step_size);
    return @floatCast(@as(f64, base_lr) * math.pow(f64, @as(f64, gamma), drops));
}

/// Linear warmup followed by linear decay to `min_lr` (HuggingFace default schedule).
pub fn linearWarmupDecayLr(step_idx: usize, warmup_steps: usize, total_steps: usize, max_lr: f32, min_lr: f32) f32 {
    if (total_steps == 0) return max_lr;
    if (warmup_steps > 0 and step_idx < warmup_steps) {
        return max_lr * (@as(f32, @floatFromInt(step_idx + 1)) / @as(f32, @floatFromInt(warmup_steps)));
    }
    if (step_idx >= total_steps) return min_lr;
    const decay_steps = total_steps - @min(warmup_steps, total_steps);
    if (decay_steps == 0) return min_lr;
    const progress: f64 = @as(f64, @floatFromInt(step_idx - warmup_steps)) / @as(f64, @floatFromInt(decay_steps));
    return @floatCast(@as(f64, max_lr) + (@as(f64, min_lr) - @as(f64, max_lr)) * progress);
}

pub const RmsPropConfig = struct {
    lr: f32 = 1e-2,
    alpha: f32 = 0.99,
    eps: f32 = 1e-8,
    momentum: f32 = 0.0,
    weight_decay: f32 = 0.0,
    grad_clip: f32 = 0.0,
};

pub const RmsProp = struct {
    sq_avg: []f32,
    buf: []f32,
    cfg: RmsPropConfig,

    pub fn init(allocator: std.mem.Allocator, num_params: usize, cfg: RmsPropConfig) !RmsProp {
        const sq_avg = try allocator.alloc(f32, num_params);
        errdefer allocator.free(sq_avg);
        const buf = try allocator.alloc(f32, num_params);
        @memset(sq_avg, 0.0);
        @memset(buf, 0.0);
        return .{ .sq_avg = sq_avg, .buf = buf, .cfg = cfg };
    }

    pub fn deinit(self: *RmsProp, allocator: std.mem.Allocator) void {
        allocator.free(self.sq_avg);
        allocator.free(self.buf);
        self.* = undefined;
    }

    pub fn reset(self: *RmsProp) void {
        @memset(self.sq_avg, 0.0);
        @memset(self.buf, 0.0);
    }

    pub fn step(self: *RmsProp, params: []f32, grads: []f32) void {
        std.debug.assert(params.len == self.sq_avg.len and grads.len == params.len);
        if (self.cfg.grad_clip > 0.0) clipGradNorm(grads, self.cfg.grad_clip);
        const a = self.cfg.alpha;
        const lr = self.cfg.lr;
        const eps = self.cfg.eps;
        const mom = self.cfg.momentum;
        const wd = self.cfg.weight_decay;
        for (0..params.len) |i| {
            const g_raw = grads[i];
            if (!math.isFinite(g_raw)) continue;
            const g = g_raw + wd * params[i];
            self.sq_avg[i] = a * self.sq_avg[i] + (1.0 - a) * g * g;
            const avg = @sqrt(self.sq_avg[i]) + eps;
            if (mom > 0.0) {
                self.buf[i] = mom * self.buf[i] + g / avg;
                params[i] -= lr * self.buf[i];
            } else {
                params[i] -= lr * (g / avg);
            }
        }
    }
};

/// Compute the L2 norm of `grads` without mutating it (SIMD `f64` reduction).
pub fn gradNorm(grads: []const f32) f32 {
    if (grads.len == 0) return 0.0;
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
    return @floatCast(@sqrt(sq));
}

pub fn zeroGrad(grads: []f32) void {
    @memset(grads, 0.0);
}

/// SIMD in-place gradient scaling: `grads[i] *= scale`.
pub fn scaleGrad(grads: []f32, scale: f32) void {
    const sv: Vec = @splat(scale);
    var i: usize = 0;
    while (i + VecLen <= grads.len) : (i += VecLen) {
        const gv: Vec = grads[i..][0..VecLen].*;
        grads[i..][0..VecLen].* = gv * sv;
    }
    while (i < grads.len) : (i += 1) grads[i] *= scale;
}

/// SIMD in-place gradient accumulation across micro-batches: `dst[i] += src[i]`.
pub fn addGrad(dst: []f32, src: []const f32) void {
    std.debug.assert(dst.len == src.len);
    var i: usize = 0;
    while (i + VecLen <= dst.len) : (i += VecLen) {
        const dv: Vec = dst[i..][0..VecLen].*;
        const sv: Vec = src[i..][0..VecLen].*;
        dst[i..][0..VecLen].* = dv + sv;
    }
    while (i < dst.len) : (i += 1) dst[i] += src[i];
}

/// SIMD L2 regularization gradient term: `grads[i] += weight_decay * params[i]`.
pub fn l2RegularizeGrad(params: []const f32, grads: []f32, weight_decay: f32) void {
    std.debug.assert(params.len == grads.len);
    if (weight_decay == 0.0) return;
    const wv: Vec = @splat(weight_decay);
    var i: usize = 0;
    while (i + VecLen <= params.len) : (i += VecLen) {
        const pv: Vec = params[i..][0..VecLen].*;
        const gv: Vec = grads[i..][0..VecLen].*;
        grads[i..][0..VecLen].* = @mulAdd(Vec, wv, pv, gv);
    }
    while (i < params.len) : (i += 1) grads[i] += weight_decay * params[i];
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

/// Numerically-stable binary cross-entropy with logits (mean over elements) and gradient
/// `dL/dx_i = (sigmoid(x_i) - t_i) / N`. Safe for arbitrarily large `|logits|`.
pub fn bceWithLogitsLossAndGrad(logits: []const f32, targets: []const f32, grad_out: []f32) f32 {
    std.debug.assert(logits.len == targets.len and grad_out.len == logits.len);
    if (logits.len == 0) return 0.0;
    const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(logits.len));
    var loss: f64 = 0.0;
    for (logits, targets, grad_out) |x_f32, t_f32, *g| {
        const x: f64 = x_f32;
        const t: f64 = t_f32;
        const max_x = @max(x, 0.0);
        loss += max_x - x * t + math.log1p(@exp(-@abs(x)));
        const sig: f64 = if (x >= 0.0)
            1.0 / (1.0 + @exp(-x))
        else blk: {
            const ex = @exp(x);
            break :blk ex / (1.0 + ex);
        };
        g.* = @floatCast((sig - t) * inv_n);
    }
    return @floatCast(loss * inv_n);
}

/// Kullback-Leibler divergence `D_KL(target_probs || exp(log_p))` in nats:
/// `sum_i target_probs[i] * (log(target_probs[i]) - log_p[i])`, with gradient
/// `dL/d(log_p[i]) = -target_probs[i]` (0 where `target_probs[i] <= 0`).
pub fn klDivergenceLossAndGrad(log_p: []const f32, target_probs: []const f32, grad_out: []f32) f32 {
    std.debug.assert(log_p.len == target_probs.len and grad_out.len == log_p.len);
    var loss: f64 = 0.0;
    for (log_p, target_probs, grad_out) |lp, q, *g| {
        if (q > 0.0) {
            const qd: f64 = q;
            loss += qd * (@log(qd) - @as(f64, lp));
            g.* = -q;
        } else {
            g.* = 0.0;
        }
    }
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

test "bceWithLogits, klDivergence, stepDecayLr, and SIMD grad utilities" {
    // BCE-with-logits finite difference + extreme value stability
    const logits = [_]f32{ -35.0, -1.2, 0.0, 1.5, 35.0 };
    const targets = [_]f32{ 0.0, 1.0, 0.5, 1.0, 1.0 };
    var grad: [5]f32 = undefined;
    const bce = bceWithLogitsLossAndGrad(&logits, &targets, &grad);
    try std.testing.expect(bce > 0.0 and math.isFinite(bce));
    for (grad) |g| try std.testing.expect(math.isFinite(g));

    const eps: f32 = 1e-3;
    for ([_]usize{ 1, 2, 3 }) |idx| {
        var lp = logits;
        var lm = logits;
        lp[idx] += eps;
        lm[idx] -= eps;
        var tmp: [5]f32 = undefined;
        const fp = bceWithLogitsLossAndGrad(&lp, &targets, &tmp);
        const fm = bceWithLogitsLossAndGrad(&lm, &targets, &tmp);
        try std.testing.expectApproxEqAbs((fp - fm) / (2.0 * eps), grad[idx], 5e-3);
    }

    // KL divergence: identical distribution -> ~0; finite-difference gradient matches
    const q = [_]f32{ 0.25, 0.5, 0.0, 0.25 };
    const log_q = [_]f32{ @log(@as(f32, 0.25)), @log(@as(f32, 0.5)), -10.0, @log(@as(f32, 0.25)) };
    var g_kl: [4]f32 = undefined;
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), klDivergenceLossAndGrad(&log_q, &q, &g_kl), 1e-5);
    const log_p = [_]f32{ @log(@as(f32, 0.1)), @log(@as(f32, 0.6)), @log(@as(f32, 0.1)), @log(@as(f32, 0.2)) };
    const kl = klDivergenceLossAndGrad(&log_p, &q, &g_kl);
    try std.testing.expect(kl > 0.0);
    try std.testing.expectApproxEqAbs(@as(f32, -0.25), g_kl[0], 1e-6);
    try std.testing.expectEqual(@as(f32, 0.0), g_kl[2]);

    // Step-decay schedule & SIMD grad ops
    try std.testing.expectApproxEqAbs(@as(f32, 0.1), stepDecayLr(0, 10, 0.5, 0.1), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.05), stepDecayLr(10, 10, 0.5, 0.1), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.025), stepDecayLr(25, 10, 0.5, 0.1), 1e-6);

    var g1 = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    const g2 = [_]f32{ 1, 1, 1, 1, 1, 1, 1, 1, 1 };
    const params = [_]f32{ 2, 2, 2, 2, 2, 2, 2, 2, 2 };
    scaleGrad(&g1, 0.5);
    addGrad(&g1, &g2);
    l2RegularizeGrad(&params, &g1, 0.25);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), g1[0], 1e-6); // 1*0.5 + 1 + 0.25*2 = 2.0
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), g1[8], 1e-6); // 9*0.5 + 1 + 0.25*2 = 6.0
    zeroGrad(&g1);
    for (g1) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
}

/// Binary Focal Loss with logits (Lin et al. 2017 — DBNet OCR / imbalanced VAD) and exact gradient.
/// Pass `alpha < 0.0` to disable class balancing (uses `alpha_t = 1.0`).
pub fn focalLossAndGrad(
    logits: []const f32,
    targets: []const f32,
    alpha: f32,
    gamma: f32,
    grad_out: []f32,
) f32 {
    std.debug.assert(logits.len == targets.len and grad_out.len == logits.len);
    if (logits.len == 0) return 0.0;
    const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(logits.len));
    const g_f: f64 = gamma;
    const a_f: f64 = alpha;
    var loss: f64 = 0.0;
    for (logits, targets, grad_out) |x_f32, t_f32, *go| {
        const x: f64 = x_f32;
        const t: f64 = t_f32;
        const max_x = @max(x, 0.0);
        const bce = max_x - x * t + math.log1p(@exp(-@abs(x)));
        const p: f64 = if (x >= 0.0)
            1.0 / (1.0 + @exp(-x))
        else blk: {
            const ex = @exp(x);
            break :blk ex / (1.0 + ex);
        };
        const p_t = t * p + (1.0 - t) * (1.0 - p);
        const one_m_pt = @max(0.0, 1.0 - p_t);
        const alpha_t: f64 = if (a_f >= 0.0) (t * a_f + (1.0 - t) * (1.0 - a_f)) else 1.0;

        const mod: f64 = if (g_f == 0.0) 1.0 else math.pow(f64, one_m_pt, g_f);
        loss += alpha_t * mod * bce;

        const d_bce = p - t;
        var d_loss = mod * d_bce;
        if (g_f != 0.0 and one_m_pt > 0.0) {
            const d_mod = g_f * math.pow(f64, one_m_pt, g_f - 1.0) * (-(2.0 * t - 1.0) * p * (1.0 - p));
            d_loss += d_mod * bce;
        }
        go.* = @floatCast(alpha_t * d_loss * inv_n);
    }
    return @floatCast(loss * inv_n);
}

test "RmsProp, focalLossAndGrad finite difference, gradNorm, and linearWarmupDecayLr" {
    const a = std.testing.allocator;

    // Focal loss gradient matches central finite differences
    const logits = [_]f32{ -1.5, -0.3, 0.2, 1.4 };
    const targets = [_]f32{ 0.0, 1.0, 0.0, 1.0 };
    var fg: [4]f32 = undefined;
    const fl = focalLossAndGrad(&logits, &targets, 0.25, 2.0, &fg);
    try std.testing.expect(fl > 0.0 and math.isFinite(fl));
    const eps: f32 = 1e-3;
    for (0..4) |idx| {
        var lp = logits;
        var lm = logits;
        lp[idx] += eps;
        lm[idx] -= eps;
        var tmp: [4]f32 = undefined;
        const fp = focalLossAndGrad(&lp, &targets, 0.25, 2.0, &tmp);
        const fm = focalLossAndGrad(&lm, &targets, 0.25, 2.0, &tmp);
        try std.testing.expectApproxEqAbs((fp - fm) / (2.0 * eps), fg[idx], 5e-3);
    }

    // gradNorm (non-mutating) and linearWarmupDecayLr
    const gv = [_]f32{ 3.0, 4.0, 0.0, 0.0, 0.0 };
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), gradNorm(&gv), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.05), linearWarmupDecayLr(0, 2, 10, 0.1, 0.02), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.1), linearWarmupDecayLr(2, 2, 10, 0.1, 0.02), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.06), linearWarmupDecayLr(6, 2, 10, 0.1, 0.02), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.02), linearWarmupDecayLr(10, 2, 10, 0.1, 0.02), 1e-6);

    // RmsProp convergence on quadratic target
    var p = [_]f32{ 4.0, -3.0 };
    const t = [_]f32{ 1.0, 2.0 };
    var g: [2]f32 = undefined;
    var opt = try RmsProp.init(a, 2, .{ .lr = 0.1, .momentum = 0.5 });
    defer opt.deinit(a);
    for (0..120) |_| {
        _ = mseLossAndGrad(&p, &t, &g);
        opt.step(&p, &g);
    }
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), p[0], 1e-2);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), p[1], 1e-2);
    opt.reset();
}

/// Polynomial learning-rate decay schedule: `min_lr + (max_lr - min_lr) * (1 - step / total)^power`.
pub fn polyLrSchedule(step_idx: usize, total_steps: usize, power: f32, max_lr: f32, min_lr: f32) f32 {
    if (total_steps == 0 or step_idx == 0) return max_lr;
    if (step_idx >= total_steps) return min_lr;
    const rem = 1.0 - (@as(f64, @floatFromInt(step_idx)) / @as(f64, @floatFromInt(total_steps)));
    return @floatCast(@as(f64, min_lr) + (@as(f64, max_lr) - @as(f64, min_lr)) * math.pow(f64, rem, @as(f64, power)));
}

/// Numerically-stable label-smoothed cross-entropy loss and gradient w.r.t. `logits`.
/// `smoothing` in `[0, 1]` distributes `smoothing / V` probability mass uniformly across classes.
pub fn labelSmoothedCrossEntropyLossAndGrad(
    logits: []const f32,
    target_idx: usize,
    smoothing: f32,
    grad_out: []f32,
) !f32 {
    if (logits.len == 0 or target_idx >= logits.len or grad_out.len != logits.len) return error.InvalidArgument;
    const eps: f64 = math.clamp(@as(f64, smoothing), 0.0, 1.0);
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
    const log_z = @log(sum_exp);
    const inv_sum: f32 = @floatCast(1.0 / sum_exp);
    const unif_q: f32 = @floatCast(eps / @as(f64, @floatFromInt(logits.len)));
    const main_q: f32 = @floatCast(1.0 - eps);

    var mean_log_p: f64 = 0.0;
    for (logits, grad_out) |v, *g| {
        g.* = g.* * inv_sum - unif_q;
        mean_log_p += (@as(f64, v - max_v) - log_z);
    }
    grad_out[target_idx] -= main_q;
    mean_log_p /= @as(f64, @floatFromInt(logits.len));
    const nll_target = @as(f64, max_v - logits[target_idx]) + log_z;
    return @floatCast((1.0 - eps) * nll_target - eps * mean_log_p);
}

/// Cosine embedding loss and exact gradients w.r.t. `a` and `b` (speaker verification / voice cloning).
/// - `target_sign >= 0` (`+1`): `loss = 1 - cos(a, b)`
/// - `target_sign < 0` (`-1`): `loss = max(0, cos(a, b) - margin)`
pub fn cosineEmbeddingLossAndGrad(
    a: []const f32,
    b: []const f32,
    target_sign: f32,
    margin: f32,
    grad_a: []f32,
    grad_b: []f32,
) f32 {
    std.debug.assert(a.len == b.len and grad_a.len == a.len and grad_b.len == b.len);
    if (a.len == 0) return 0.0;
    var dot: f64 = 0.0;
    var na_sq: f64 = 0.0;
    var nb_sq: f64 = 0.0;
    for (a, b) |av, bv| {
        const ad: f64 = av;
        const bd: f64 = bv;
        dot += ad * bd;
        na_sq += ad * ad;
        nb_sq += bd * bd;
    }
    const na = @sqrt(na_sq);
    const nb = @sqrt(nb_sq);
    const denom = na * nb;
    if (denom <= 1e-12) {
        @memset(grad_a, 0.0);
        @memset(grad_b, 0.0);
        return if (target_sign >= 0.0) 1.0 else 0.0;
    }
    const cos_v = dot / denom;
    var dloss_dcos: f64 = 0.0;
    var loss: f64 = 0.0;
    if (target_sign >= 0.0) {
        loss = 1.0 - cos_v;
        dloss_dcos = -1.0;
    } else if (cos_v > @as(f64, margin)) {
        loss = cos_v - @as(f64, margin);
        dloss_dcos = 1.0;
    } else {
        @memset(grad_a, 0.0);
        @memset(grad_b, 0.0);
        return 0.0;
    }
    const inv_denom = 1.0 / denom;
    const inv_na_sq = 1.0 / na_sq;
    const inv_nb_sq = 1.0 / nb_sq;
    for (0..a.len) |i| {
        const ad: f64 = a[i];
        const bd: f64 = b[i];
        grad_a[i] = @floatCast(dloss_dcos * (bd * inv_denom - cos_v * ad * inv_na_sq));
        grad_b[i] = @floatCast(dloss_dcos * (ad * inv_denom - cos_v * bd * inv_nb_sq));
    }
    return @floatCast(loss);
}

test "labelSmoothedCrossEntropy, cosineEmbeddingLoss finite differences, and polyLrSchedule" {
    // Label-smoothed CE finite difference
    const logits = [_]f32{ 1.5, -0.4, 2.1, 0.3 };
    var grad: [4]f32 = undefined;
    const ls_ce = try labelSmoothedCrossEntropyLossAndGrad(&logits, 2, 0.1, &grad);
    try std.testing.expect(ls_ce > 0.0 and math.isFinite(ls_ce));
    const eps: f32 = 1e-3;
    for (0..4) |k| {
        var lp = logits;
        var lm = logits;
        lp[k] += eps;
        lm[k] -= eps;
        var tmp: [4]f32 = undefined;
        const fp = try labelSmoothedCrossEntropyLossAndGrad(&lp, 2, 0.1, &tmp);
        const fm = try labelSmoothedCrossEntropyLossAndGrad(&lm, 2, 0.1, &tmp);
        try std.testing.expectApproxEqAbs((fp - fm) / (2.0 * eps), grad[k], 5e-3);
    }

    // Cosine embedding loss finite difference (both positive and negative target pairs)
    const va = [_]f32{ 1.0, 2.0, -1.5, 0.5 };
    const vb = [_]f32{ 0.5, 1.5, 0.5, -1.0 };
    var ga: [4]f32 = undefined;
    var gb: [4]f32 = undefined;
    _ = cosineEmbeddingLossAndGrad(&va, &vb, 1.0, 0.0, &ga, &gb);
    for (0..4) |k| {
        var ap = va;
        var am = va;
        ap[k] += eps;
        am[k] -= eps;
        var ta: [4]f32 = undefined;
        var tb: [4]f32 = undefined;
        const fp = cosineEmbeddingLossAndGrad(&ap, &vb, 1.0, 0.0, &ta, &tb);
        const fm = cosineEmbeddingLossAndGrad(&am, &vb, 1.0, 0.0, &ta, &tb);
        try std.testing.expectApproxEqAbs((fp - fm) / (2.0 * eps), ga[k], 5e-3);
    }
    try std.testing.expectEqual(@as(f32, 0.0), cosineEmbeddingLossAndGrad(&va, &vb, -1.0, 0.9, &ga, &gb));

    // Polynomial LR schedule
    try std.testing.expectApproxEqAbs(@as(f32, 0.1), polyLrSchedule(0, 10, 2.0, 0.1, 0.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.025), polyLrSchedule(5, 10, 2.0, 0.1, 0.0), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), polyLrSchedule(10, 10, 2.0, 0.1, 0.0), 1e-6);
}

pub const AdaGradConfig = struct {
    lr: f32 = 1e-2,
    eps: f32 = 1e-10,
    weight_decay: f32 = 0.0,
    grad_clip: f32 = 0.0,
};

pub const AdaGrad = struct {
    sum_sq: []f32,
    cfg: AdaGradConfig,

    pub fn init(allocator: std.mem.Allocator, num_params: usize, cfg: AdaGradConfig) !AdaGrad {
        const sum_sq = try allocator.alloc(f32, num_params);
        @memset(sum_sq, 0.0);
        return .{ .sum_sq = sum_sq, .cfg = cfg };
    }

    pub fn deinit(self: *AdaGrad, allocator: std.mem.Allocator) void {
        allocator.free(self.sum_sq);
        self.* = undefined;
    }

    pub fn reset(self: *AdaGrad) void {
        @memset(self.sum_sq, 0.0);
    }

    pub fn step(self: *AdaGrad, params: []f32, grads: []f32) void {
        std.debug.assert(params.len == self.sum_sq.len and grads.len == params.len);
        if (self.cfg.grad_clip > 0.0) clipGradNorm(grads, self.cfg.grad_clip);
        const lr = self.cfg.lr;
        const eps = self.cfg.eps;
        const wd = self.cfg.weight_decay;
        for (0..params.len) |i| {
            const g_raw = grads[i];
            if (!math.isFinite(g_raw)) continue;
            const g = g_raw + wd * params[i];
            self.sum_sq[i] += g * g;
            params[i] -= lr * g / (@sqrt(self.sum_sq[i]) + eps);
        }
    }
};

/// SIMD Exponential Moving Average weight update (diffusion / flow-matching / TTS checkpoints):
/// `ema_params[i] = decay * ema_params[i] + (1 - decay) * model_params[i]`.
pub fn emaUpdateInplace(ema_params: []f32, model_params: []const f32, decay: f32) void {
    std.debug.assert(ema_params.len == model_params.len);
    const d_v: Vec = @splat(decay);
    const om_d: f32 = 1.0 - decay;
    const omd_v: Vec = @splat(om_d);
    var i: usize = 0;
    while (i + VecLen <= ema_params.len) : (i += VecLen) {
        const ev: Vec = ema_params[i..][0..VecLen].*;
        const mv: Vec = model_params[i..][0..VecLen].*;
        ema_params[i..][0..VecLen].* = @mulAdd(Vec, d_v, ev, omd_v * mv);
    }
    while (i < ema_params.len) : (i += 1) {
        ema_params[i] = decay * ema_params[i] + om_d * model_params[i];
    }
}

test "AdaGrad convergence and emaUpdateInplace" {
    const a = std.testing.allocator;
    var p = [_]f32{ 3.0, -2.0 };
    const t = [_]f32{ 0.5, 1.5 };
    var g: [2]f32 = undefined;
    var opt = try AdaGrad.init(a, 2, .{ .lr = 0.5 });
    defer opt.deinit(a);
    for (0..120) |_| {
        _ = mseLossAndGrad(&p, &t, &g);
        opt.step(&p, &g);
    }
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), p[0], 1e-2);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), p[1], 1e-2);
    opt.reset();

    var ema = [_]f32{ 1, 2, 3, 4, 5 };
    const model = [_]f32{ 5, 6, 7, 8, 9 };
    emaUpdateInplace(&ema, &model, 0.75);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), ema[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), ema[4], 1e-5);
}
