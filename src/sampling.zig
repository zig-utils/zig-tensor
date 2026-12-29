//! Autoregressive token sampling & decoding primitives:
//! greedy `argmax`, `topKIndices`, CTRL/HF `applyRepetitionPenalty`, temperature scaling,
//! and combined `top_k` / `top_p` (nucleus) / `min_p` categorical sampling.
const std = @import("std");
const math = std.math;
const builtin = @import("builtin");

const VecLen: usize = if (builtin.cpu.arch == .x86_64) 8 else 4;
const Vec = @Vector(VecLen, f32);

pub const SamplingConfig = struct {
    /// Sampling temperature (`<= 0.0` performs deterministic greedy `argmax`).
    temperature: f32 = 1.0,
    /// Keep only the `top_k` highest-logit tokens (`0` disables top-k filtering).
    top_k: usize = 0,
    /// Nucleus sampling cumulative probability threshold in `(0, 1]` (`>= 1.0` disables).
    top_p: f32 = 1.0,
    /// Minimum probability relative to the top token (`p >= min_p * p_max`, `<= 0.0` disables).
    min_p: f32 = 0.0,
    /// Repetition penalty (`> 1.0` discourages repeats; `1.0` disables).
    repetition_penalty: f32 = 1.0,
};

/// Return the index of the maximum finite value in `logits` (or `0` if empty/all-NaN).
pub fn argmax(logits: []const f32) usize {
    if (logits.len == 0) return 0;
    var best_idx: usize = 0;
    var best_val: f32 = -math.inf(f32);
    for (logits, 0..) |v, i| {
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    return best_idx;
}

/// Apply HuggingFace/CTRL repetition penalty in-place for every unique token in `recent_tokens`.
pub fn applyRepetitionPenalty(logits: []f32, recent_tokens: []const u32, penalty: f32) void {
    if (penalty == 1.0 or penalty <= 0.0 or recent_tokens.len == 0) return;
    const inv_pen = 1.0 / penalty;
    for (recent_tokens, 0..) |tok, idx| {
        if (tok >= logits.len) continue;
        // Avoid penalizing the same token ID multiple times if it appears repeatedly in history.
        var dup = false;
        for (recent_tokens[0..idx]) |prev| {
            if (prev == tok) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        const v = logits[tok];
        logits[tok] = if (v > 0.0) v * inv_pen else v * penalty;
    }
}

/// Scale `logits` in-place by `1 / temperature` (SIMD-accelerated).
pub fn applyTemperature(logits: []f32, temperature: f32) void {
    if (temperature <= 0.0 or temperature == 1.0) return;
    const inv_t: f32 = 1.0 / temperature;
    const iv: Vec = @splat(inv_t);
    var i: usize = 0;
    while (i + VecLen <= logits.len) : (i += VecLen) {
        logits[i..][0..VecLen].* = @as(Vec, logits[i..][0..VecLen].*) * iv;
    }
    while (i < logits.len) : (i += 1) logits[i] *= inv_t;
}

const ScoredToken = struct {
    id: usize,
    val: f32,

    fn greaterThan(_: void, a: ScoredToken, b: ScoredToken) bool {
        return a.val > b.val;
    }
};

/// Write the indices of the `min(k, scores.len)` highest values in descending order into `out`.
/// Returns the number of indices written.
pub fn topKIndices(
    allocator: std.mem.Allocator,
    scores: []const f32,
    k: usize,
    out: []usize,
) !usize {
    const take = @min(k, @min(scores.len, out.len));
    if (take == 0) return 0;
    const items = try allocator.alloc(ScoredToken, scores.len);
    defer allocator.free(items);
    for (scores, 0..) |v, i| items[i] = .{ .id = i, .val = if (math.isNan(v)) -math.inf(f32) else v };
    std.mem.sort(ScoredToken, items, {}, ScoredToken.greaterThan);
    for (0..take) |i| out[i] = items[i].id;
    return take;
}

/// Sample a token ID from mutable `logits` using `cfg` (repetition penalty, temperature,
/// top-k, min-p, and top-p nucleus filtering). Modifies `logits` in-place.
pub fn sampleToken(
    allocator: std.mem.Allocator,
    logits: []f32,
    cfg: SamplingConfig,
    recent_tokens: []const u32,
    rng: std.Random,
) !usize {
    if (logits.len == 0) return error.InvalidArgument;
    applyRepetitionPenalty(logits, recent_tokens, cfg.repetition_penalty);

    // Greedy fast path (zero heap allocation!)
    if (cfg.temperature <= 0.0 or cfg.top_k == 1) {
        return argmax(logits);
    }

    applyTemperature(logits, cfg.temperature);

    const items = try allocator.alloc(ScoredToken, logits.len);
    defer allocator.free(items);
    for (logits, 0..) |v, i| {
        items[i] = .{ .id = i, .val = if (math.isNan(v)) -math.inf(f32) else v };
    }
    std.mem.sort(ScoredToken, items, {}, ScoredToken.greaterThan);

    var n_active = items.len;
    if (cfg.top_k > 0 and cfg.top_k < n_active) n_active = cfg.top_k;
    const max_logit = items[0].val;
    if (!math.isFinite(max_logit)) return items[0].id;

    // Softmax over active candidates
    var sum_exp: f64 = 0.0;
    for (items[0..n_active]) |*it| {
        const e = @exp(@as(f64, it.val - max_logit));
        it.val = @floatCast(e);
        sum_exp += e;
    }
    if (sum_exp <= 0.0 or !math.isFinite(sum_exp)) return items[0].id;
    const inv_sum: f32 = @floatCast(1.0 / sum_exp);
    for (items[0..n_active]) |*it| it.val *= inv_sum;

    // min_p filtering relative to highest probability token
    if (cfg.min_p > 0.0 and cfg.min_p < 1.0) {
        const threshold = cfg.min_p * items[0].val;
        var keep: usize = 1;
        while (keep < n_active and items[keep].val >= threshold) : (keep += 1) {}
        n_active = keep;
    }

    // top_p (nucleus) filtering (always keeps at least 1 token)
    if (cfg.top_p > 0.0 and cfg.top_p < 1.0) {
        var cum: f32 = 0.0;
        var keep: usize = 0;
        while (keep < n_active) : (keep += 1) {
            cum += items[keep].val;
            if (cum >= cfg.top_p) {
                keep += 1;
                break;
            }
        }
        n_active = @max(1, @min(keep, n_active));
    }

    // Renormalize filtered distribution and sample
    var total_p: f64 = 0.0;
    for (items[0..n_active]) |it| total_p += it.val;
    const draw = rng.float(f64) * total_p;
    var acc: f64 = 0.0;
    for (items[0..n_active]) |it| {
        acc += it.val;
        if (draw <= acc) return it.id;
    }
    return items[n_active - 1].id;
}

test "argmax, topKIndices, repetition penalty, and top-k/top-p/min-p sampling" {
    const a = std.testing.allocator;
    const scores = [_]f32{ -1.0, 3.5, 2.0, 5.0, 0.5 };
    try std.testing.expectEqual(@as(usize, 3), argmax(&scores));

    var top3: [3]usize = undefined;
    try std.testing.expectEqual(@as(usize, 3), try topKIndices(a, &scores, 3, &top3));
    try std.testing.expectEqualSlices(usize, &.{ 3, 1, 2 }, &top3);

    // Repetition penalty divides positive logits and multiplies negative logits once per unique token
    var rep = [_]f32{ 2.0, -2.0, 1.0 };
    applyRepetitionPenalty(&rep, &.{ 0, 0, 1 }, 2.0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), rep[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, -4.0), rep[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), rep[2], 1e-6);

    // Greedy sampling via temperature=0
    var prng = std.Random.DefaultPrng.init(7);
    var l_greedy = scores;
    const g_id = try sampleToken(a, &l_greedy, .{ .temperature = 0.0 }, &.{}, prng.random());
    try std.testing.expectEqual(@as(usize, 3), g_id);

    // Top-k = 2 restricts samples exclusively to {3, 1}
    for (0..32) |_| {
        var l_tk = scores;
        const id = try sampleToken(a, &l_tk, .{ .temperature = 1.0, .top_k = 2, .top_p = 0.95, .min_p = 0.05 }, &.{}, prng.random());
        try std.testing.expect(id == 3 or id == 1);
    }
}
