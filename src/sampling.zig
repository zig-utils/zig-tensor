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
    /// OpenAI-style presence penalty subtracted once per unique recent token (`0.0` disables).
    presence_penalty: f32 = 0.0,
    /// OpenAI-style frequency penalty subtracted per occurrence in recent tokens (`0.0` disables).
    frequency_penalty: f32 = 0.0,
};

pub const LogitBias = struct {
    token_id: u32,
    bias: f32,
};

/// Add per-token biases to `logits` in-place (e.g. ban EOS or suppress special tokens).
pub fn applyLogitBias(logits: []f32, biases: []const LogitBias) void {
    for (biases) |b| {
        if (b.token_id < logits.len) logits[b.token_id] += b.bias;
    }
}

/// Apply OpenAI-style presence and frequency penalties in-place for tokens in `recent_tokens`:
/// `logits[t] -= presence_penalty + frequency_penalty * count(t)`.
pub fn applyPresenceFrequencyPenalty(
    logits: []f32,
    recent_tokens: []const u32,
    presence_penalty: f32,
    frequency_penalty: f32,
) void {
    if ((presence_penalty == 0.0 and frequency_penalty == 0.0) or recent_tokens.len == 0) return;
    for (recent_tokens, 0..) |tok, idx| {
        if (tok >= logits.len) continue;
        var seen = false;
        for (recent_tokens[0..idx]) |prev| {
            if (prev == tok) {
                seen = true;
                break;
            }
        }
        if (seen) continue;
        var count: usize = 1;
        for (recent_tokens[idx + 1 ..]) |nxt| {
            if (nxt == tok) count += 1;
        }
        logits[tok] -= presence_penalty + frequency_penalty * @as(f32, @floatFromInt(count));
    }
}

/// Numerically-stable, zero-allocation Shannon entropy `H(softmax(logits))` in nats.
/// Returns `0.0` for deterministic / empty distributions and `ln(V)` for uniform distributions.
pub fn softmaxEntropy(logits: []const f32) f32 {
    if (logits.len <= 1) return 0.0;
    var max_v: f32 = -math.inf(f32);
    for (logits) |v| {
        if (math.isFinite(v) and v > max_v) max_v = v;
    }
    if (!math.isFinite(max_v)) return 0.0;
    var sum_exp: f64 = 0.0;
    var weighted: f64 = 0.0;
    for (logits) |v| {
        if (!math.isFinite(v)) continue;
        const d: f64 = @as(f64, v) - @as(f64, max_v);
        const e = @exp(d);
        sum_exp += e;
        weighted += e * d;
    }
    if (sum_exp <= 0.0 or !math.isFinite(sum_exp)) return 0.0;
    const h = @log(sum_exp) - weighted / sum_exp;
    return @floatCast(@max(0.0, h));
}

/// Perplexity `exp(-mean(log_probs))` from natural-log token probabilities.
pub fn perplexityFromLogProbs(log_probs: []const f32) f32 {
    if (log_probs.len == 0) return 1.0;
    var sum: f64 = 0.0;
    for (log_probs) |lp| sum += lp;
    const mean_nll = -sum / @as(f64, @floatFromInt(log_probs.len));
    return @floatCast(@exp(mean_nll));
}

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
    applyPresenceFrequencyPenalty(logits, recent_tokens, cfg.presence_penalty, cfg.frequency_penalty);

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

test "applyLogitBias, presence/frequency penalty, softmaxEntropy, and perplexity" {
    // Logit bias
    var l = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    applyLogitBias(&l, &.{ .{ .token_id = 0, .bias = 10.0 }, .{ .token_id = 3, .bias = -100.0 }, .{ .token_id = 99, .bias = 5.0 } });
    try std.testing.expectEqual(@as(usize, 0), argmax(&l));
    try std.testing.expectApproxEqAbs(@as(f32, -96.0), l[3], 1e-6);

    // Presence + frequency penalty
    var pf = [_]f32{ 5.0, 5.0, 5.0 };
    applyPresenceFrequencyPenalty(&pf, &.{ 0, 1, 0, 0 }, 0.5, 0.25);
    // token 0: -(0.5 + 3*0.25) = -1.25 -> 3.75; token 1: -(0.5 + 1*0.25) = -0.75 -> 4.25; token 2: unchanged
    try std.testing.expectApproxEqAbs(@as(f32, 3.75), pf[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.25), pf[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), pf[2], 1e-6);

    // Softmax entropy: uniform over 4 tokens = ln(4); peaked = ~0
    const unif = [_]f32{ 100.0, 100.0, 100.0, 100.0 };
    try std.testing.expectApproxEqAbs(@log(@as(f32, 4.0)), softmaxEntropy(&unif), 1e-5);
    const peaked = [_]f32{ 50.0, -50.0, -50.0, -50.0 };
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), softmaxEntropy(&peaked), 1e-5);

    // Perplexity: uniform 1/4 prob (log_prob = -ln(4)) -> perplexity = 4.0
    const lps = [_]f32{ -@log(@as(f32, 4.0)), -@log(@as(f32, 4.0)), -@log(@as(f32, 4.0)) };
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), perplexityFromLogProbs(&lps), 1e-4);
}

/// Mask out disallowed token IDs in-place by setting `logits[id] = -inf` (e.g. suppressing
/// special/timestamp tokens or enforcing minimum sequence length).
pub fn banTokens(logits: []f32, banned_ids: []const u32) void {
    const ninf = -math.inf(f32);
    for (banned_ids) |id| {
        if (id < logits.len) logits[id] = ninf;
    }
}

/// Adaptive perplexity sampling state for Mirostat v2 (Basu et al. 2020 / llama.cpp).
pub const MirostatV2State = struct {
    /// Target cross-entropy / surprise in bits (typically `3.0`–`5.0`).
    tau: f32 = 5.0,
    /// Learning rate for `mu` updates (typically `0.1`).
    eta: f32 = 0.1,
    /// Current maximum surprise threshold (initialized to `2 * tau`).
    mu: f32 = 10.0,

    pub fn init(tau: f32, eta: f32) MirostatV2State {
        return .{ .tau = tau, .eta = eta, .mu = 2.0 * tau };
    }

    pub fn reset(self: *MirostatV2State) void {
        self.mu = 2.0 * self.tau;
    }
};

/// Sample a token ID using Mirostat v2 adaptive surprise truncation and update `state.mu`.
pub fn sampleMirostatV2(
    allocator: std.mem.Allocator,
    logits: []f32,
    state: *MirostatV2State,
    temperature: f32,
    rng: std.Random,
) !usize {
    if (logits.len == 0) return error.InvalidArgument;
    if (temperature <= 0.0) return argmax(logits);
    applyTemperature(logits, temperature);

    const items = try allocator.alloc(ScoredToken, logits.len);
    defer allocator.free(items);
    for (logits, 0..) |v, i| {
        items[i] = .{ .id = i, .val = if (math.isNan(v)) -math.inf(f32) else v };
    }
    std.mem.sort(ScoredToken, items, {}, ScoredToken.greaterThan);

    const max_logit = items[0].val;
    if (!math.isFinite(max_logit)) return items[0].id;

    var sum_exp: f64 = 0.0;
    for (items) |*it| {
        const e = @exp(@as(f64, it.val - max_logit));
        it.val = @floatCast(e);
        sum_exp += e;
    }
    if (sum_exp <= 0.0 or !math.isFinite(sum_exp)) return items[0].id;
    const inv_sum: f32 = @floatCast(1.0 / sum_exp);
    for (items) |*it| it.val *= inv_sum;

    // Truncate candidates with surprise -log2(p) > state.mu (always keep top-1)
    var n_active: usize = 1;
    while (n_active < items.len) : (n_active += 1) {
        const p = items[n_active].val;
        if (p <= 0.0 or -math.log2(p) > state.mu) break;
    }

    var total_p: f64 = 0.0;
    for (items[0..n_active]) |it| total_p += it.val;
    const draw = rng.float(f64) * total_p;
    var acc: f64 = 0.0;
    var chosen = items[n_active - 1];
    for (items[0..n_active]) |it| {
        acc += it.val;
        if (draw <= acc) {
            chosen = it;
            break;
        }
    }

    const p_sel = @max(chosen.val, 1e-12);
    const observed_surprise = -math.log2(p_sel);
    const err = observed_surprise - state.tau;
    state.mu -= state.eta * err;
    return chosen.id;
}

test "banTokens and MirostatV2 adaptive sampling" {
    const a = std.testing.allocator;
    var l = [_]f32{ 1.0, 5.0, 3.0, 2.0 };
    banTokens(&l, &.{ 1, 99 });
    try std.testing.expectEqual(@as(usize, 2), argmax(&l));
    try std.testing.expect(math.isNegativeInf(l[1]));

    var state = MirostatV2State.init(2.0, 0.2);
    const init_mu = state.mu;
    var prng = std.Random.DefaultPrng.init(123);
    const peaked = [_]f32{ 10.0, 0.0, 0.0, 0.0, 0.0 };
    for (0..8) |_| {
        var buf = peaked;
        const tok = try sampleMirostatV2(a, &buf, &state, 1.0, prng.random());
        try std.testing.expect(tok < peaked.len);
    }
    // Peaked distribution has surprise ~0 < tau=2.0 -> mu should increase to encourage diversity!
    try std.testing.expect(state.mu > init_mu);
    state.reset();
    try std.testing.expectApproxEqAbs(init_mu, state.mu, 1e-6);
}

/// Zero-allocation HuggingFace/Whisper no-repeat n-gram blocker:
/// sets `logits[tok] = -inf` for any token `tok` that would form an n-gram of length `ngram_size`
/// already present in `history`.
pub fn applyNoRepeatNgram(logits: []f32, history: []const u32, ngram_size: usize) void {
    if (ngram_size == 0 or history.len == 0 or logits.len == 0) return;
    if (ngram_size == 1) {
        banTokens(logits, history);
        return;
    }
    const prefix_len = ngram_size - 1;
    if (history.len < prefix_len) return;
    const suffix = history[history.len - prefix_len ..];
    const ninf = -math.inf(f32);
    var i: usize = 0;
    while (i + prefix_len < history.len) : (i += 1) {
        if (std.mem.eql(u32, history[i .. i + prefix_len], suffix)) {
            const next_tok = history[i + prefix_len];
            if (next_tok < logits.len) logits[next_tok] = ninf;
        }
    }
}

/// Google NMT / Whisper length normalization factor: `((5 + seq_len) / 6)^alpha`.
pub fn lengthPenalty(seq_len: usize, alpha: f32) f32 {
    if (alpha == 0.0) return 1.0;
    return @floatCast(math.pow(f64, (5.0 + @as(f64, @floatFromInt(seq_len))) / 6.0, @as(f64, alpha)));
}

pub const BeamCandidate = struct {
    beam_idx: usize,
    token_id: u32,
    score: f32,

    fn greaterThan(_: void, a: BeamCandidate, b: BeamCandidate) bool {
        return a.score > b.score;
    }
};

/// Expand `beam_scores.len` active beams across their per-beam vocabulary log-probabilities
/// `beam_log_probs[b]` and write the globally highest `min(beam_width, out.len)` candidates
/// (sorted descending by total score) into `out`.
pub fn beamTopK(
    allocator: std.mem.Allocator,
    beam_scores: []const f32,
    beam_log_probs: []const []const f32,
    beam_width: usize,
    out: []BeamCandidate,
) !usize {
    const k = @min(beam_width, out.len);
    if (k == 0 or beam_scores.len == 0 or beam_log_probs.len != beam_scores.len) return 0;

    // Keep top-k per beam first in O(B * V * log k) / linear insertion, then merge B*k candidates.
    var pool: std.ArrayList(BeamCandidate) = .empty;
    defer pool.deinit(allocator);
    const local_buf = try allocator.alloc(BeamCandidate, k);
    defer allocator.free(local_buf);

    for (beam_scores, beam_log_probs, 0..) |base_score, lps, b_idx| {
        if (!math.isFinite(base_score)) continue;
        var local_n: usize = 0;
        for (lps, 0..) |lp, tok| {
            if (math.isNan(lp) or math.isNegativeInf(lp)) continue;
            const total = base_score + lp;
            if (local_n < k) {
                var pos = local_n;
                while (pos > 0 and total > local_buf[pos - 1].score) : (pos -= 1) {
                    local_buf[pos] = local_buf[pos - 1];
                }
                local_buf[pos] = .{ .beam_idx = b_idx, .token_id = @intCast(tok), .score = total };
                local_n += 1;
            } else if (total > local_buf[k - 1].score) {
                var pos = k - 1;
                while (pos > 0 and total > local_buf[pos - 1].score) : (pos -= 1) {
                    local_buf[pos] = local_buf[pos - 1];
                }
                local_buf[pos] = .{ .beam_idx = b_idx, .token_id = @intCast(tok), .score = total };
            }
        }
        try pool.appendSlice(allocator, local_buf[0..local_n]);
    }

    std.mem.sort(BeamCandidate, pool.items, {}, BeamCandidate.greaterThan);
    const take = @min(k, pool.items.len);
    @memcpy(out[0..take], pool.items[0..take]);
    return take;
}

test "applyNoRepeatNgram, lengthPenalty, and beamTopK" {
    const a = std.testing.allocator;

    // History [1, 2, 3, 1, 2] with ngram_size=3 -> suffix [1, 2] previously followed by 3 -> ban 3!
    var logits = [_]f32{ 1.0, 2.0, 3.0, 10.0, 4.0 };
    applyNoRepeatNgram(&logits, &.{ 1, 2, 3, 1, 2 }, 3);
    try std.testing.expect(math.isNegativeInf(logits[3]));
    try std.testing.expectEqual(@as(usize, 4), argmax(&logits));

    // lengthPenalty
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), lengthPenalty(1, 0.6), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), lengthPenalty(7, 1.0), 1e-5);

    // Beam search expansion over 2 beams x 4 vocab tokens
    const b0 = [_]f32{ -0.2, -1.5, -2.0, -3.0 };
    const b1 = [_]f32{ -0.1, -0.3, -4.0, -5.0 };
    const scores = [_]f32{ -1.0, -0.5 };
    const lps = [_][]const f32{ &b0, &b1 };
    var top: [3]BeamCandidate = undefined;
    const got = try beamTopK(a, &scores, &lps, 3, &top);
    try std.testing.expectEqual(@as(usize, 3), got);
    // Expected order: (beam 1, tok 0, -0.6), (beam 1, tok 1, -0.8), (beam 0, tok 0, -1.2)
    try std.testing.expectEqual(@as(usize, 1), top[0].beam_idx);
    try std.testing.expectEqual(@as(u32, 0), top[0].token_id);
    try std.testing.expectApproxEqAbs(@as(f32, -0.6), top[0].score, 1e-5);
    try std.testing.expectEqual(@as(u32, 1), top[1].token_id);
    try std.testing.expectEqual(@as(usize, 0), top[2].beam_idx);
    try std.testing.expectEqual(@as(u32, 0), top[2].token_id);
}
