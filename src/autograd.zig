//! Lightweight reverse-mode / optimization primitives for LoRA fine-tuning and few-shot
//! voice style-vector optimization (`AdamW`, L1/MSE loss + gradients, cosine similarity,
//! and gradient norm clipping).
const std = @import("std");
const math = std.math;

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

pub fn clipGradNorm(grads: []f32, max_norm: f32) void {
    var sq: f64 = 0.0;
    for (grads) |g| sq += @as(f64, g) * @as(f64, g);
    const norm: f32 = @floatCast(@sqrt(sq));
    if (norm > max_norm and norm > 0.0) {
        const scale = max_norm / norm;
        for (grads) |*g| g.* *= scale;
    }
}

pub fn mseLossAndGrad(pred: []const f32, target: []const f32, grad_out: []f32) f32 {
    std.debug.assert(pred.len == target.len and grad_out.len == pred.len);
    if (pred.len == 0) return 0.0;
    const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(pred.len));
    var loss: f64 = 0.0;
    for (0..pred.len) |i| {
        const d = pred[i] - target[i];
        loss += @as(f64, d) * @as(f64, d);
        grad_out[i] = 2.0 * d * inv_n;
    }
    return @floatCast(loss * inv_n);
}

pub fn l1LossAndGrad(pred: []const f32, target: []const f32, grad_out: []f32) f32 {
    std.debug.assert(pred.len == target.len and grad_out.len == pred.len);
    if (pred.len == 0) return 0.0;
    const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(pred.len));
    var loss: f64 = 0.0;
    for (0..pred.len) |i| {
        const d = pred[i] - target[i];
        loss += @abs(d);
        grad_out[i] = if (d > 0) inv_n else if (d < 0) -inv_n else 0.0;
    }
    return @floatCast(loss * inv_n);
}

pub fn cosineSimilarity(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (0..a.len) |i| {
        dot += @as(f64, a[i]) * @as(f64, b[i]);
        na += @as(f64, a[i]) * @as(f64, a[i]);
        nb += @as(f64, b[i]) * @as(f64, b[i]);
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
}
